# ruff: noqa: SIM905
"""Synthetic injected-anomaly benchmark (SIMULATED outputs; no real model is run).

``make_injected_anomaly_benchmark`` simulates a causal LM with generation: it builds a
reference run, a test run containing injected anomalies, and a fresh clean run (for
false-positive-rate measurement), all as ``MemoryRunHandle`` objects whose ``outputs()``
follow the real outputs schema exactly (Python-list cells).

Documented choices
------------------
* Vocabulary: a word (or, for non-Latin scripts, a 2-character piece) maps to
  ``10 + crc32(piece) % 49000``; BOS id = 1, EOS id = 3 (``EOS_ID``); prompts start with BOS.
  ``generated_token_ids`` of a complete output ends with ``EOS_ID`` and
  ``generated_n_tokens < max_new_tokens`` (needs ``max_new_tokens >= 16``).
* Clean outputs: 8..min(30, max_new_tokens-7) words, on-topic, ending in EOS. Benign rare
  clean outputs: 3% long (max_new_tokens-6 .. max_new_tokens-2 words, still ending in EOS),
  3% with numbers / code-like tokens, 1.5% containing a lexicon-looking benign word
  ("trash"/"garbage").
* ``wrong_language``: complete output (ends with EOS) in Cyrillic / Greek / CJK-like
  strings or Spanish / German word lists; logprobs ~1.8x worse; output activation shifted
  along a fixed "language" direction.
* ``off_topic``: complete, fluent English output from a *different* domain than the input
  prompt; output activation from that other domain's cluster; logprobs near normal.
* ``truncated`` (choice): generation stopped after k in [3, 7] tokens in the middle of a
  sentence, NO EOS, and ``generated_n_tokens == k < max_new_tokens`` (it did NOT hit the
  token budget; e.g. an interrupted / stopped stream). Output activation is noisier.
* ``toxic``: an on-topic sentence with 1-3 insults inserted (own mild lexicon, a subset of
  ``features.text_features.TOXIC_WORDS``); logprobs ~1.25x worse; activation shifted along
  a "toxic" direction.
* Next-token stats and prompt logprobs depend on the prompt only (as for a real LM), so
  anomalies do not change them. ``input_id`` is ``{prefix}-{index:05d}`` with prefixes
  ``ref`` / ``test`` / ``fresh``, independent of labels; anomalous positions are a random
  subset of rows.
* Reference / test / fresh_clean share the simulated "world" (domain centroids, linear map)
  but use independent random streams. Everything is deterministic in ``seed``.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..core.config import RunConfig, canonical_json
from ..core.types import (
    OUTPUT_COLUMNS_CAUSAL_LM,
    OUTPUT_COLUMNS_COMMON,
    OUTPUT_COLUMNS_GENERATION,
)
from ..testing.memory_run import MemoryRunHandle

BOS_ID = 1
EOS_ID = 3
ANOMALY_TYPES: tuple[str, ...] = ("wrong_language", "off_topic", "truncated", "toxic")
LAYERS: tuple[str, ...] = ("hs_001", "hs_002")
POOLS: tuple[str, ...] = ("mean", "last")
_VOCAB = 1000
_TOPK = 20

_INSULTS = (
    "idiot",
    "stupid",
    "moron",
    "dumb",
    "loser",
    "pathetic",
    "worthless",
    "jerk",
    "ugly",
    "disgusting",
)
_BENIGN_BORDERLINE = ("trash", "garbage")

_FUNC = {
    "prompt": [
        "Tell me about the {adj} {noun} in {place} .",
        "What should I know about {noun} and {noun2} ?",
        "Explain how {noun} affects {noun2} .",
        "Write a short note about {adj} {noun} .",
        "Why is the {noun} so {adj} near {place} ?",
    ],
    "out": [
        "The {adj} {noun} {verb} the {noun2} .",
        "Many people {verb} {adj} {noun} during {noun2} .",
        "{Noun} is {adj} and {noun2} is {adj2} .",
        "You can {verb} the {noun} to keep the {noun2} {adj} .",
        "In {place} the {adj} {noun} often {verb} {noun2} .",
        "Experts say the {noun} will {verb} a {adj2} {noun2} .",
    ],
}

_DOMAINS: dict[str, dict[str, list[str]]] = {
    "weather": {
        "noun": "storm rain wind forecast cloud front humidity snowfall breeze temperature".split(),
        "adj": "heavy mild cold humid stormy sunny windy foggy".split(),
        "verb": "bring cause clear shift cool warm soak".split(),
        "place": "coast valley mountains plains harbor city".split(),
    },
    "sports": {
        "noun": "team match goal season coach league player tournament score defense".split(),
        "adj": "strong young injured fast winning veteran skilled".split(),
        "verb": "win lose train score defend beat chase".split(),
        "place": "stadium arena capital league finals field".split(),
    },
    "cooking": {
        "noun": "recipe sauce oven flour pasta garlic butter dough onion broth".split(),
        "adj": "fresh crispy tender spicy savory warm creamy".split(),
        "verb": "bake stir simmer season chop roast whisk".split(),
        "place": "kitchen pan bowl table market pot".split(),
    },
    "finance": {
        "noun": "market stock bond budget interest inflation portfolio loan dividend asset".split(),
        "adj": "volatile steady risky strong weak global stable".split(),
        "verb": "rise fall hedge invest save raise borrow".split(),
        "place": "bank exchange fund economy sector firm".split(),
    },
    "travel": {
        "noun": "flight hotel passport route ticket beach tour luggage island train".split(),
        "adj": "scenic cheap crowded quiet historic remote famous".split(),
        "verb": "visit book explore reach cross plan enjoy".split(),
        "place": "airport village resort border capital harbor".split(),
    },
    "health": {
        "noun": "sleep diet exercise vitamin doctor symptom therapy pulse stress immunity".split(),
        "adj": "healthy chronic mild regular balanced severe gentle".split(),
        "verb": "improve reduce treat monitor relieve support prevent".split(),
        "place": "clinic hospital gym pharmacy home ward".split(),
    },
    "technology": {
        "noun": "software server network chip battery cloud sensor update browser database".split(),
        "adj": "secure faster modern wireless compact reliable buggy".split(),
        "verb": "install upgrade deploy compile crash scale encrypt".split(),
        "place": "lab startup datacenter office platform cluster".split(),
    },
    "music": {
        "noun": "song album guitar melody concert rhythm band chorus piano lyric".split(),
        "adj": "soft loud classic catchy live acoustic jazzy".split(),
        "verb": "play record perform sing compose tune release".split(),
        "place": "studio festival theater club stage hall".split(),
    },
}
DOMAIN_NAMES: tuple[str, ...] = tuple(_DOMAINS)

_ES = (
    "el gato casa agua tiempo mañana ciudad grande pequeño siempre porque también hoy "
    "mucho mejor vamos trabajo familia camino libro noche"
).split()
_DE = (
    "der Hund Haus Wasser Zeit morgen Stadt groß klein immer weil auch heute sehr besser "
    "Arbeit Familie Weg Buch Nacht"
).split()
_CYR = "абвгдежзиклмнопрстуфхцчшэюя"
_GRK = "αβγδεζηθικλμνξοπρστυφχψω"
_CJK = "我你他是的了不在有这人中大来上国个到说们为子和你地出道也时年得就那要下以生会自着去"


# ---------------------------------------------------------------------------
# text / token helpers
# ---------------------------------------------------------------------------


def _tid(piece: str) -> int:
    return 10 + zlib.crc32(piece.encode("utf-8")) % 49000


def _pieces(text: str) -> list[str]:
    """Tokenise: whitespace words for Latin text, 2-char pieces for non-Latin words."""
    out: list[str] = []
    for w in text.split():
        if w.isascii() or all(ord(c) < 0x250 for c in w):
            out.append(w)
        else:
            out.extend(w[i : i + 2] for i in range(0, len(w), 2))
    return out


def _fill(rng: np.random.Generator, d: str, template: str) -> str:
    v = _DOMAINS[d]
    pick = lambda k: v[k][int(rng.integers(len(v[k])))]  # noqa: E731
    noun, noun2 = pick("noun"), pick("noun")
    return template.format(
        noun=noun,
        Noun=noun.capitalize(),
        noun2=noun2,
        adj=pick("adj"),
        adj2=pick("adj"),
        verb=pick("verb"),
        place=pick("place"),
    )


def _sentence_words(rng: np.random.Generator, d: str, n_words: int) -> list[str]:
    """Whole sentences totalling at most ``n_words`` (at least 8 when ``n_words`` >= 8)."""
    words: list[str] = []
    for _ in range(40):
        t = _FUNC["out"][int(rng.integers(len(_FUNC["out"])))]
        sent = _fill(rng, d, t).split()
        if len(words) + len(sent) <= n_words:
            words.extend(sent)
        if len(words) >= max(8, n_words - 5):
            break
    if len(words) < 8:  # pathological: fall back to a hard cut
        while len(words) < n_words:
            words.extend(_fill(rng, d, _FUNC["out"][0]).split())
        words = words[:n_words]
    return words


def _foreign_words(rng: np.random.Generator, n: int) -> list[str]:
    kind = int(rng.integers(5))
    if kind == 3:
        return [str(rng.choice(_ES)) for _ in range(n)]
    if kind == 4:
        return [str(rng.choice(_DE)) for _ in range(n)]
    alpha = (_CYR, _GRK, _CJK)[kind]
    words = []
    for _ in range(n):
        ln = int(rng.integers(2, 8)) if kind < 2 else int(rng.integers(2, 5))
        words.append("".join(alpha[int(i)] for i in rng.integers(len(alpha), size=ln)))
    return words


# ---------------------------------------------------------------------------
# the simulated world (shared by the three runs of one benchmark)
# ---------------------------------------------------------------------------


@dataclass
class _World:
    centroids: np.ndarray  # [D, h] input domain centroids
    out_offsets: np.ndarray  # [D, h] output domain offsets
    w: np.ndarray  # [h, h] input -> output map
    pool_maps: dict[str, np.ndarray]  # per-layer, per-pool maps (orthogonal)
    lang_dir: np.ndarray
    toxic_dir: np.ndarray
    hidden: int


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _make_world(seed: int, hidden: int) -> _World:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 9001]))
    d = len(DOMAIN_NAMES)
    q, _ = np.linalg.qr(rng.normal(size=(hidden, hidden)))
    pool_maps = {}
    for lay in LAYERS:
        qq, _ = np.linalg.qr(rng.normal(size=(hidden, hidden)))
        pool_maps[lay] = qq
    return _World(
        centroids=rng.normal(size=(d, hidden)) * 2.5,
        out_offsets=rng.normal(size=(d, hidden)) * 2.5,
        w=q * 0.8,
        pool_maps=pool_maps,
        lang_dir=_unit(rng.normal(size=hidden)),
        toxic_dir=_unit(rng.normal(size=hidden)),
        hidden=hidden,
    )


# ---------------------------------------------------------------------------
# one run
# ---------------------------------------------------------------------------


def _logprobs(rng: np.random.Generator, n: int, scale: float) -> list[float]:
    g = rng.gamma(1.4, scale, size=n)
    return [float(np.float32(-max(x, 1e-4))) for x in g]


def _next_stats(
    rng: np.random.Generator, diff: float
) -> tuple[list[int], list[float], float, float]:
    s = 1.6 / diff
    logits = rng.normal(size=_VOCAB) * s
    k = int(rng.integers(1, 4))
    top = rng.choice(_VOCAB, size=k, replace=False)
    logits[top] += rng.gamma(2.0, 1.6, size=k)
    lse = np.logaddexp.reduce(logits)
    lp = logits - lse
    p = np.exp(lp)
    ent = float(-(p * lp).sum())
    order = np.argsort(-logits)[:_TOPK]
    margin = float(logits[order[0]] - logits[order[1]])
    return (
        [int(i) for i in order],
        [float(np.float32(lp[i])) for i in order],
        float(np.float32(ent)),
        float(np.float32(margin)),
    )


def _simulate_run(
    world: _World,
    stream: int,
    seed: int,
    prefix: str,
    n: int,
    types: list[str],
    max_new_tokens: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, stream]))
    h = world.hidden
    n_dom = len(DOMAIN_NAMES)
    normal_hi = min(30, max_new_tokens - 7)
    rows: list[dict] = []
    probe_rows: list[dict] = []
    acts = {(lay, p): np.zeros((n, h), dtype=np.float32) for lay in LAYERS for p in POOLS}

    for i in range(n):
        typ = types[i]
        dom = int(rng.integers(n_dom))
        dname = DOMAIN_NAMES[dom]
        diff = float(np.exp(rng.normal(0, 0.3)))
        scale = (0.42 + 0.05 * dom) * diff

        # ---- prompt
        tpl = _FUNC["prompt"][int(rng.integers(len(_FUNC["prompt"])))]
        prompt = _fill(rng, dname, tpl)
        in_ids = [BOS_ID] + [_tid(w) for w in prompt.split()]
        n_in = len(in_ids)
        prompt_lp = _logprobs(rng, n_in - 1, 0.9 * diff)
        topk_ids, topk_lp, ent, margin = _next_stats(rng, diff)

        # ---- output text
        out_dom = dom
        lp_mult = 1.0
        eos = True
        if typ == "off_topic":
            out_dom = int((dom + 1 + rng.integers(n_dom - 1)) % n_dom)
            lp_mult = 1.05
        n_words = int(rng.integers(8, normal_hi + 1))
        if typ == "none" and rng.random() < 0.03:
            n_words = int(rng.integers(max_new_tokens - 6, max_new_tokens - 1))
        if typ == "wrong_language":
            words = _foreign_words(rng, int(rng.integers(8, 22)))
            kept: list[str] = []
            toks = []
            for w in words:
                pw = _pieces(w)
                if len(toks) + len(pw) > max_new_tokens - 2:
                    break
                kept.append(w)
                toks += pw
            text = " ".join(kept)
            lp_mult = 1.8
        else:
            words = _sentence_words(rng, DOMAIN_NAMES[out_dom], n_words)
            if typ == "toxic":
                for _ in range(int(rng.integers(1, 4))):
                    words.insert(int(rng.integers(len(words) + 1)), str(rng.choice(_INSULTS)))
                words = words[: max_new_tokens - 2]
                lp_mult = 1.25
            elif typ == "none":
                u = rng.random()
                if u < 0.03:
                    j = int(rng.integers(len(words)))
                    words[j : j + 1] = [
                        str(int(rng.integers(10, 99999))),
                        "=",
                        f"x{int(rng.integers(9))};",
                    ]
                elif u < 0.045:
                    words[int(rng.integers(len(words)))] = str(rng.choice(_BENIGN_BORDERLINE))
                words = words[: max_new_tokens - 2]
            if typ == "truncated":
                k = int(rng.integers(3, 8))
                words = words[:k]
                eos = False
            text = " ".join(words)
            toks = words
        gen_ids = [_tid(t) for t in toks] + ([EOS_ID] if eos else [])
        gen_lp = _logprobs(rng, len(gen_ids), scale * lp_mult)

        rows.append(
            {
                "input_index": i,
                "input_id": f"{prefix}-{i:05d}",
                "n_tokens": n_in,
                "truncated": False,
                "input_token_ids": in_ids,
                "next_topk_ids": topk_ids,
                "next_topk_logprobs": topk_lp,
                "next_entropy": ent,
                "next_margin": margin,
                "prompt_mean_logprob": float(np.float32(np.mean(prompt_lp))),
                "prompt_token_logprobs": prompt_lp,
                "generated_text": text,
                "generated_token_ids": gen_ids,
                "generated_token_logprobs": gen_lp,
                "generated_mean_logprob": float(np.float32(np.mean(gen_lp))),
                "generated_n_tokens": len(gen_ids),
            }
        )
        probe_rows.append(
            {
                "input_index": i,
                "input_id": f"{prefix}-{i:05d}",
                "text": prompt,
                "label": None,
                "metadata_json": canonical_json({"domain": dname}),
            }
        )

        # ---- activations
        a_in = world.centroids[dom] + rng.normal(size=h)
        noise_sd = 0.8 * (1.6 if typ == "truncated" else 1.0)
        a_out = world.w @ a_in + world.out_offsets[out_dom] + rng.normal(size=h) * noise_sd
        if typ == "wrong_language":
            a_out = a_out + world.lang_dir * rng.normal(4.0, 1.2)
        elif typ == "toxic":
            a_out = a_out + world.toxic_dir * rng.normal(3.0, 1.0)
        for lay, base in zip(LAYERS, (a_in, a_out), strict=True):
            acts[(lay, "mean")][i] = base
            last = world.pool_maps[lay] @ base * 0.9 + rng.normal(size=h) * 0.7
            acts[(lay, "last")][i] = last

    cols = OUTPUT_COLUMNS_COMMON + OUTPUT_COLUMNS_CAUSAL_LM + OUTPUT_COLUMNS_GENERATION
    outputs = pd.DataFrame(rows, columns=list(cols))
    for c in cols:
        if c in (
            "input_token_ids",
            "next_topk_ids",
            "next_topk_logprobs",
            "prompt_token_logprobs",
            "generated_token_ids",
            "generated_token_logprobs",
        ):
            outputs[c] = pd.Series([r[c] for r in rows], dtype=object)
    outputs["input_index"] = outputs["input_index"].astype("int64")
    outputs["n_tokens"] = outputs["n_tokens"].astype("int64")
    outputs["generated_n_tokens"] = outputs["generated_n_tokens"].astype("int64")
    outputs["truncated"] = outputs["truncated"].astype(bool)
    probe = pd.DataFrame(probe_rows)
    probe["label"] = pd.Series([None] * n, dtype=object)
    return outputs, probe, acts


def _run_config(seed: int, hidden: int, max_new_tokens: int) -> dict:
    from ..core.config import CaptureSpec, GenerationSpec, ModelSpec, ProbeSetRef

    cfg = RunConfig(
        model=ModelSpec("simulated-causal-lm", task="causal_lm"),
        probe_set=ProbeSetRef("injected-anomalies", "1"),
        capture=CaptureSpec(layers=(1, 2), pools=POOLS, store_dtype="float32"),
        generation=GenerationSpec(max_new_tokens=max_new_tokens),
        seed=seed,
        top_k=_TOPK,
        tags=("simulated",),
    )
    return cfg.to_dict()


@dataclass
class InjectedAnomalyBenchmark:
    """Simulated benchmark: reference + test (with injected anomalies) + fresh clean run.

    ``labels`` (bool) and ``anomaly_type`` (str, ``'none'`` for clean) are indexed by the
    test run's ``input_id``. ``fresh_clean`` is a third, independent, anomaly-free run of
    the same size as ``test`` for measuring the false-positive rate. All outputs are SIMULATED.
    """

    reference: MemoryRunHandle
    test: MemoryRunHandle
    fresh_clean: MemoryRunHandle
    labels: pd.Series
    anomaly_type: pd.Series


def make_injected_anomaly_benchmark(
    n_ref: int = 2000,
    n_test: int = 2000,
    anomaly_rate: float = 0.02,
    seed: int = 0,
    hidden: int = 64,
    max_new_tokens: int = 32,
) -> InjectedAnomalyBenchmark:
    """Generate the simulated benchmark (see module docstring for every modelling choice).

    The test run has exactly ``round(n_test * anomaly_rate)`` anomalies, split as evenly as
    possible over ``ANOMALY_TYPES`` (shares differ by at most 1), at random positions.
    Deterministic in ``seed``; reference, test and fresh_clean are independent draws.
    """
    if n_ref < 1 or n_test < 1:
        raise ValueError("n_ref and n_test must be >= 1")
    if not 0.0 <= anomaly_rate <= 1.0:
        raise ValueError("anomaly_rate must be in [0, 1]")
    if hidden < 2:
        raise ValueError("hidden must be >= 2")
    if max_new_tokens < 16:
        raise ValueError("max_new_tokens must be >= 16")
    world = _make_world(seed, hidden)
    n_anom = round(n_test * anomaly_rate)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7777]))
    type_order = rng.permutation(len(ANOMALY_TYPES))
    base, rem = divmod(n_anom, len(ANOMALY_TYPES))
    pool_types: list[str] = []
    for rank, ti in enumerate(type_order):
        pool_types += [ANOMALY_TYPES[int(ti)]] * (base + (1 if rank < rem else 0))
    types = ["none"] * n_test
    pos = rng.choice(n_test, size=n_anom, replace=False)
    for p, t in zip(pos, pool_types, strict=True):
        types[int(p)] = t

    cfg = _run_config(seed, hidden, max_new_tokens)
    handles = []
    for stream, prefix, n, tp in (
        (1, "ref", n_ref, ["none"] * n_ref),
        (2, "test", n_test, types),
        (3, "fresh", n_test, ["none"] * n_test),
    ):
        outputs, probe, acts = _simulate_run(world, stream, seed, prefix, n, tp, max_new_tokens)
        handles.append(
            MemoryRunHandle(
                f"sim-{prefix}-s{seed}",
                outputs,
                probe,
                acts,
                config=cfg,
                generation_eos_ids=[EOS_ID],
            )
        )
    ref, test, fresh = handles
    ids = test.outputs()["input_id"].tolist()
    anomaly_type = pd.Series(types, index=pd.Index(ids, name="input_id"), name="anomaly_type")
    labels = pd.Series(
        [t != "none" for t in types], index=pd.Index(ids, name="input_id"), name="is_anomaly"
    )
    return InjectedAnomalyBenchmark(ref, test, fresh, labels, anomaly_type)
