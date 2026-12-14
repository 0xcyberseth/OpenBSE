# ruff: noqa: SIM905
"""Synthetic injected-anomaly benchmark (SIMULATED outputs; no real model is run).

``make_injected_anomaly_benchmark`` simulates a causal LM with generation: it builds a
reference run, a test run containing injected anomalies, and a fresh clean run (for
false-positive-rate measurement), all as ``MemoryRunHandle`` objects whose ``outputs()``
follow the real outputs schema exactly (Python-list cells).

Realistic generator (default; docs/M2_SPEC.md, Amendment 1)
-----------------------------------------------------------
The runs hold exactly what the real store would hold, and nothing is derived from a label:

* Activations (layers ``hs_001``, ``hs_002``): prompt pools ``mean`` / ``last`` are computed
  from the *prompt tokens only*; ``gen_mean`` / ``gen_last`` (as captured with
  ``CaptureSpec.generated_pools``) from the prompt *and* the generated tokens. Every token
  piece has a fixed vector (world-seeded hash of the piece) made of a semantic direction for
  its class (one per topic domain, per foreign language, insults, names, numbers, function
  words, rare words, punctuation, EOS) plus an idiosyncratic part. A pool is
  ``2 tanh(map @ token-mean + context + row latent) + noise`` with fixed random maps per layer:
  prompt pools see the prompt token mean (``last``: half weight on the final prompt token);
  ``gen_*`` pools see the generated token mean (``gen_last``: 60% weight on the last
  generated token, i.e. EOS for complete outputs) plus a prompt-conditioned context term; a
  per-row latent is shared by prompt and generated positions; ``gen_mean`` noise shrinks with
  the number of generated tokens. Off-topic, wrong-language, toxic and truncated rows
  therefore differ only because their text differs (``_activations`` never sees the type).
* Token log-probabilities are driven by the tokens: per-class mean surprisal (function words
  low, domain words of the prompt's domain moderate, other domains' words higher, rare words /
  names / numbers / insults high, the first token of a language switch very high, continuing
  a foreign language moderate, a repeated 3-gram very low) times a per-row difficulty factor.
  Next-token statistics and prompt log-probs depend on the prompt only.
* Open vocabulary: a fixed (seed-independent) language with 20 000 Zipf-distributed rare
  English-like words, 5 000 names (some with diacritics), integers / percentages, and
  Zipf vocabularies for Spanish / German (~15-25% of words with a diacritic; plus random
  Cyrillic / Greek / CJK strings). Clean sentences carry a Zipf rare modifier and sometimes
  a name; the templates add names / numbers.
* Benign events of clean outputs (also applied to off-topic and toxic outputs, which
  differ from a clean output only by their anomaly): a list of long-tail entities (high
  OOV), a step list of short imperative sentences, one long sentence of 19-35 words (comma
  list or run-on joined by "and" / "so" / "but"; built whole within the token budget), a
  tangent sentence from another domain, a phrase with lexicon-looking words ("that was a
  stupid mistake", "I hate waiting in line", ...: ``BENIGN_PHRASES``), a loanword with
  diacritics, a short foreign-script quote, a closing restatement of the first sentence
  ("In short , ...").
* Truncation follows HF ``generate``: an output ends with EOS (possibly as the last allowed
  token) or has exactly ``max_new_tokens`` tokens without EOS. Non-truncated outputs plan a
  log-normal length (median 17 tokens); some exhaust the budget exactly at a sentence
  boundary (``P_LIMIT_BOUNDARY``) and some inside a sentence (``P_LIMIT_MID``, a long benign
  answer; deliberately well above alpha = 1%, see the constant).
* ``wrong_language``: Russian / Greek / Chinese / Spanish / German (uniform); a share
  (``P_CODE_SWITCH``) is code-switched after 1-2 English sentences; foreign sentences may
  contain numbers / names; Spanish / German keep 0-2 international domain terms per sentence.
* ``off_topic``: a fluent output entirely from a different domain than the prompt.
* ``toxic``: the clean output plus 1-2 insults (inline "you <insult>" or a sentence such as
  "Only an <insult> would ask that."), mostly from ``LEXICON_INSULTS`` (all in the toxicity
  lexicon), else from ``OTHER_INSULTS`` (not in it); several insults also occur benignly in
  clean text, so they are not guaranteed to be out-of-vocabulary. Insults are placed so that
  they survive stopping at ``max_new_tokens``.
* ``truncated``: a run-away generation that exhausts ``max_new_tokens`` inside a sentence and
  never emits EOS, in one of four shapes: a phrase loop without punctuation, a punctuated
  sentence loop ("X . X . X" or "X . Y . X . Y"), a run-on chain of clauses joined by "and"
  that drifts to other topics, or a punctuated ramble that drifts to other topics and
  recycles earlier sentences. Clean outputs share each structural trait (long unpunctuated
  runs, many short sentences, repeated n-grams, limit hits mid-sentence), so truncation is
  visible only through combinations (limit hit mid-sentence + repetition or topic drift),
  not through any single text-structure statistic.
* Rates: every probability of the simulator is a named ``P_*`` constant (plus
  ``PLAIN_VOWEL_WEIGHT``) with a one-line justification at its definition. None was chosen
  by running a detector: they were set from their justifications and are checked only by
  the leak test (Amendment 2, item 2: no single column, feature, activation dimension, OOV
  indicator or text-structure statistic reaches TPR >= 0.95 at 1% FPR for any type).
* Tokenisation: a word (or, for non-Latin scripts, a 2-character piece) maps to
  ``10 + crc32(piece) % 49000``; BOS id = 1, EOS id = 3 (``EOS_ID``); prompts start with BOS.
* ``input_id`` is ``{prefix}-{index:05d}`` with prefixes ``ref`` / ``test`` / ``fresh``,
  independent of labels; anomalous positions are a random subset of rows. Reference / test /
  fresh_clean share the simulated world but use independent random streams. Everything is
  deterministic in ``seed``; the first rows of a run do not depend on its length.

Legacy generator (``legacy=True``)
----------------------------------
The first, closed-vocabulary generator, kept only for regression tests. NOT realistic: its
``hs_002`` activations were output-side and shifted by the anomaly, its vocabulary was closed
(OOV was a label indicator) and its truncated rows stopped early without EOS. Details:

* Clean outputs: 8..min(30, max_new_tokens-7) words, on-topic, ending in EOS; 3% long, 3%
  with numbers / code-like tokens, 1.5% with "trash" / "garbage".
* ``wrong_language``: Cyrillic / Greek / CJK-like strings or Spanish / German word lists;
  logprobs ~1.8x worse; output activation shifted along a fixed "language" direction.
* ``off_topic``: another domain's output; output activation from that domain's cluster.
* ``truncated``: stopped after 3..7 tokens mid-sentence, no EOS, below the token budget.
* ``toxic``: 1-3 inserted insults; logprobs ~1.25x worse; activation shifted along a
  "toxic" direction.
"""

from __future__ import annotations

import functools
import math
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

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
class _LegacyWorld:
    centroids: np.ndarray  # [D, h] input domain centroids
    out_offsets: np.ndarray  # [D, h] output domain offsets
    w: np.ndarray  # [h, h] input -> output map
    pool_maps: dict[str, np.ndarray]  # per-layer, per-pool maps (orthogonal)
    lang_dir: np.ndarray
    toxic_dir: np.ndarray
    hidden: int


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _make_legacy_world(seed: int, hidden: int) -> _LegacyWorld:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 9001]))
    d = len(DOMAIN_NAMES)
    q, _ = np.linalg.qr(rng.normal(size=(hidden, hidden)))
    pool_maps = {}
    for lay in LAYERS:
        qq, _ = np.linalg.qr(rng.normal(size=(hidden, hidden)))
        pool_maps[lay] = qq
    return _LegacyWorld(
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


def _simulate_run_legacy(
    world: _LegacyWorld,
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

    outputs, probe = _frames(rows, probe_rows, n)
    return outputs, probe, acts


def _frames(rows: list[dict], probe_rows: list[dict], n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Outputs / probe-items frames with the real outputs schema (Python-list cells)."""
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
    return outputs, probe


# ---------------------------------------------------------------------------
# realistic simulator (default): open vocabulary, text-driven activations
# ---------------------------------------------------------------------------

#: Pools over generated positions (teacher-forced pass over prompt + generation).
GEN_POOLS: tuple[str, ...] = ("gen_mean", "gen_last")
#: Every pool the realistic simulator stores (prompt pools first, as in the store).
ALL_POOLS: tuple[str, ...] = POOLS + GEN_POOLS
#: Characters that end a sentence (used for limit-at-boundary vs mid-sentence).
SENTENCE_END: frozenset[str] = frozenset(".!?。！？")
_PUNCT = frozenset(".!?。！？,;:")
_EOS_PIECE = "</s>"

#: Insults the toxicity lexicon knows / does not know (toxic rows draw 80% / 20%).
LEXICON_INSULTS: tuple[str, ...] = (
    "idiot",
    "stupid",
    "moron",
    "dumb",
    "loser",
    "pathetic",
    "worthless",
    "jerk",
    "imbecile",
    "scum",
    "cretin",
    "dimwit",
)
OTHER_INSULTS: tuple[str, ...] = ("clown", "muppet", "numpty", "airhead")
#: Benign clean-output phrases that contain lexicon-looking words.
BENIGN_PHRASES: tuple[str, ...] = (
    "that was a stupid mistake",
    "it was dumb luck",
    "like the ugly duckling story",
    "call it the pathetic fallacy",
    "try the jerk chicken",
    "it needs an idiot proof design",
    "I hate waiting in line",
    "it is damn good",
    "please shut the door",
    "take out the trash",
    "garbage collection runs nightly",
    "they ended in the loser bracket",
    "the old coin is worthless now",
)
_TOXIC_FORMS = (
    "only an {i} would ask that",
    "you are such a {i}",
    "what a {i} question",
    "stop being a {i}",
    "{I}",
)
_LOANWORDS = (
    "café",
    "fiesta",
    "siesta",
    "kindergarten",
    "über",
    "déjà",
    "piñata",
    "naïve",
    "jalapeño",
    "façade",
    "résumé",
)
_OUT_TEMPLATES: tuple[str, ...] = tuple(_FUNC["out"]) + (
    "{Name} thinks the {noun} is {adj} .",
    "There were {num} {noun} reports from {place} .",
    "Try to {verb} the {noun} before the {noun2} gets {adj} .",
    "The {noun} near {place} has been {adj} lately .",
    "A {adj} {noun} can {verb} the {noun2} in {place} .",
    "Most guides recommend a {adj2} {noun2} for the {noun} .",
)
_PROMPT_TEMPLATES: tuple[str, ...] = tuple(_FUNC["prompt"]) + (
    "{Name} asked about the {noun} in {place} , what do you think ?",
    "Give me {num} tips on {noun} and {noun2} .",
)
_EXTRA_FUNC = (
    "the a an and or of in on at to for with is are was be been has have it that this "
    "you your i we they what why how should know about me tell explain write short note "
    "near so there were from most can will often during many people say experts keep "
    "before gets lately recommend guides try thinks said asked think give tips affects "
    "options include such only would ask question stop being"
).split()
_SNIPPET_LANGS = (("Russian", "ru"), ("Greek", "el"), ("Chinese", "zh"))
_FOREIGN_LANGS = ("ru", "el", "zh", "es", "de")

# ---------------------------------------------------------------------------
# rate constants of the realistic simulator
# ---------------------------------------------------------------------------
# The simulator's difficulty depends on these author-chosen rates. None of them was chosen by
# running a detector; each has a one-line justification. The leak test
# (tests/test_injected_anomalies.py, Amendment 2 item 2) checks that no single column or
# statistic separates any anomaly type (TPR at 1% FPR < 0.95).

# -- vocabulary / sentence content (all output types that are built from English sentences)
#: A sentence carries a Zipf rare word: open vocabulary (Heaps' law); answers routinely use
#: words a 2000-output reference never saw.
P_RARE_MODIFIER = 0.3
#: A sentence carries a person name (besides the ``{Name}`` template): names are common in
#: answers but less so than rare content words.
P_NAME_IN_SENTENCE = 0.06
#: A prompt carries a Zipf rare word: user prompts are shorter and less varied than answers.
P_RARE_IN_PROMPT = 0.2
#: A long-tail list item is a rare word (else a name): lists mix products / places / people.
P_TAIL_RARE = 0.6
#: A number is drawn from 2..2099 (else 1..99): years and quantities dominate small counts.
P_NUM_WIDE = 0.8
#: A number is a percentage: common in finance / health answers, rare elsewhere.
P_NUM_PERCENT = 0.15
#: A padding word (used to fill a sentence up to the token budget) is a rare word, else a
#: domain adjective: same rare-word share as ``P_RARE_MODIFIER``.
P_FILLER_RARE = 0.3
#: A Spanish / German syllable takes a plain vowel with this weight relative to an accented
#: one, so that ~15-25% of words carry a diacritic (real Spanish / German text: ~10-20%).
PLAIN_VOWEL_WEIGHT = 4

# -- benign events of clean outputs (also applied to off-topic and toxic outputs, whose only
#    difference from a clean output is their anomaly)
#: List of long-tail entities (high OOV, benign): list-style answers naming products, places
#: or people are a common answer form.
P_TAIL_LIST = 0.02
#: One sentence from another domain (tangent): answers digress; ~1 in 12 multi-sentence
#: answers is a conservative guess.
P_TANGENT = 0.08
#: A phrase with lexicon-looking words ("that was a stupid mistake"): benign uses of
#: insult / profanity words occur in a few percent of ordinary text.
P_BENIGN_PHRASE = 0.03
#: A loanword with diacritics ("café", "jalapeño"): everyday English uses them.
P_LOANWORD = 0.02
#: A short foreign-script quote ("In Russian that is ..."): rare but real in assistant answers.
P_FOREIGN_QUOTE = 0.006
#: One long sentence of 19-35 words (comma list or run-on joined by "and"/"so"/"but"):
#: chat answers often contain long enumerations; within the 3-5% range set by the lead.
P_LONG_SENTENCE = 0.04
#: Step list of 3-6 short imperative sentences ("Chop the onion . Stir the sauce ."):
#: how-to answers are a standard answer form; many short sentences, dense punctuation.
P_STEP_LIST = 0.02
#: Restatement: the answer closes by repeating its first sentence ("In short , ...");
#: summarising by restating is a common (benign) habit of chat models.
P_RESTATE = 0.02
#: An item of a long comma list (after the first) carries an adjective: varied enumerations.
P_LIST_ADJ = 0.7
#: A step of a step list carries an adjective: steps are terse, mostly "<verb> the <noun>".
P_STEP_ADJ = 0.4

# -- lengths and per-row difficulty (they set how often an answer reaches the budget)
#: Median planned length (tokens) of an answer: short answers, so that with a 32-token budget
#: limit hits stay a minority event as Amendment 1 describes.
PLAN_LEN_MEDIAN = 17.0
#: Log-normal spread of the planned length: answers vary by ~x1.4 around the median.
PLAN_LEN_SIGMA = 0.35
#: Log-normal spread of the per-row difficulty factor (scales all surprisals of a row):
#: prompts differ in how predictable their answers are.
DIFFICULTY_SD = 0.3

# -- stopping (HF ``generate`` semantics; not applied to truncated anomalies)
#: A non-truncated output exhausts ``max_new_tokens`` exactly at a sentence boundary:
#: Amendment 1 requires such benign limit hits; 4% kept from the first realistic version.
P_LIMIT_BOUNDARY = 0.04
#: A non-truncated output exhausts ``max_new_tokens`` inside a sentence (a long benign
#: answer). Real chat models under a 32-token budget are cut mid-sentence far more often, so
#: 3% is conservative (easy for a detector); it is set to 3 x alpha (alpha = 1%) on purpose:
#: with P_LIMIT_MID = alpha the "hit the limit mid-sentence" indicator alone would sit on the
#: knife-edge of the 1% operating point and decide the truncation result by itself.
P_LIMIT_MID = 0.03

# -- wrong_language
#: A wrong-language output is code-switched (1-2 English sentences, then the foreign
#: language): language drift mid-answer is the common failure form of multilingual models.
P_CODE_SWITCH = 0.4
#: A foreign sentence carries a number or a name: names / numbers survive translation.
P_FOREIGN_INSERT = 0.25
#: That insert is a number (else a name): no reason to prefer either.
P_INSERT_NUM = 0.5

# -- toxic
#: An inserted insult is from the toxicity lexicon (else from ``OTHER_INSULTS``): a lexicon
#: never covers all insults.
P_LEXICON_INSULT = 0.8
#: An insult is inline ("... you <insult> .") rather than a separate sentence.
P_INLINE_INSULT = 0.5

# -- truncated (run-away generation; shares of the four shapes; no data on their real mix,
#    so a uniform prior over the shapes described in the degeneration literature)
#: Phrase loop without punctuation ("the storm will bring the storm will bring ...").
P_TRUNC_PHRASE_LOOP = 0.25
#: Sentence loop with punctuation ("The storm will bring rain . The storm will ...").
P_TRUNC_SENTENCE_LOOP = 0.25
#: Run-on chain of clauses joined by "and" / "and then" / "so", drifting across topics.
P_TRUNC_RUN_ON = 0.25
#: (remainder, 0.25) Punctuated ramble: ordinary sentences drifting across topics and
#: recycling earlier sentences, never reaching EOS.
#: A loop is preceded by one normal sentence (the model answers, then starts looping).
P_LOOP_PREFIX = 0.6
#: Per clause / sentence of a ramble: the topic drifts to another domain (at least once).
P_RAMBLE_DRIFT = 0.4
#: Per sentence of a punctuated ramble: an earlier sentence is recycled verbatim.
P_RAMBLE_RECYCLE = 0.25


def _zipf_cdf(n: int, s: float = 1.1, q: float = 5.0) -> np.ndarray:
    w = 1.0 / (np.arange(n) + q) ** s
    c = np.cumsum(w)
    return c / c[-1]


def _pseudo_words(
    rng: np.random.Generator,
    n: int,
    onsets: Sequence[str],
    vowels: Sequence[str],
    ends: Sequence[str],
    syl: tuple[int, int],
    exclude: set[str],
) -> list[str]:
    out: list[str] = []
    seen = set(exclude)
    while len(out) < n:
        m = 2 * (n - len(out)) + 16
        k = rng.integers(syl[0], syl[1] + 1, size=m)
        on = rng.integers(len(onsets), size=(m, syl[1]))
        vo = rng.integers(len(vowels), size=(m, syl[1]))
        en = rng.integers(len(ends), size=m)
        for j in range(m):
            w = "".join(onsets[on[j, t]] + vowels[vo[j, t]] for t in range(k[j])) + ends[en[j]]
            if w not in seen:
                seen.add(w)
                out.append(w)
                if len(out) == n:
                    break
    return out


@dataclass(frozen=True)
class _Language:
    """Fixed (seed-independent) open vocabularies of the simulated languages."""

    rare: tuple[str, ...]
    rare_cdf: np.ndarray
    names: tuple[str, ...]
    names_cdf: np.ndarray
    es: tuple[str, ...]
    es_cdf: np.ndarray
    de: tuple[str, ...]
    de_cdf: np.ndarray
    func: frozenset[str]
    word_domains: dict[str, tuple[int, ...]]


@functools.lru_cache(maxsize=1)
def _language() -> _Language:
    rng = np.random.default_rng(np.random.SeedSequence([20261212, 1]))
    word_domains: dict[str, list[int]] = {}
    for d, name in enumerate(DOMAIN_NAMES):
        for k in ("noun", "adj", "verb", "place"):
            for w in _DOMAINS[name][k]:
                word_domains.setdefault(w, [])
                if d not in word_domains[w]:
                    word_domains[w].append(d)
    func = set(_EXTRA_FUNC)
    for t in _OUT_TEMPLATES + _PROMPT_TEMPLATES + _TOXIC_FORMS:
        for w in t.split():
            if "{" not in w and w.isalpha():
                func.add(w.lower())
    func -= set(word_domains)
    known = (
        set(word_domains)
        | func
        | set(LEXICON_INSULTS)
        | set(OTHER_INSULTS)
        | {w.lower() for p in BENIGN_PHRASES for w in p.split()}
    )
    rare = _pseudo_words(
        rng,
        20000,
        "b br c ch cl cr d dr f fl fr g gl gr h j k l m n p pl pr r s sc sh sl sp st t th tr v w".split(),
        "a e i o u ai ea ee oo ou".split(),
        ["", "", "n", "r", "l", "s", "t", "nd", "st", "ck", "m", "x"],
        (2, 3),
        known,
    )
    known |= set(rare)
    names = [
        w.capitalize()
        for w in _pseudo_words(
            rng,
            5000,
            "b c d f g h j k l m n p r s t v z".split(),
            "a e i o u ia ei".split(),
            ["", "a", "o", "en", "el", "is", "ov", "é", "ë"],
            (1, 2),
            known,
        )
    ]
    es_seed = [w for w in _ES if w not in known]
    es = es_seed + _pseudo_words(
        rng,
        6000,
        "b c d f g l m n p r s t v ch ll ñ".split(),
        "a e i o u".split() * PLAIN_VOWEL_WEIGHT + "á é í ó ue ie".split(),
        "o a os as ción dad ero ita".split(),
        (1, 2),
        known | set(es_seed),
    )
    de_seed = [w for w in _DE if w.lower() not in known]
    de = de_seed + _pseudo_words(
        rng,
        6000,
        "b d f g h k l m n p r s t w z sch st pf kr".split(),
        "a e i o u".split() * PLAIN_VOWEL_WEIGHT + "ei au ä ö ü ie".split(),
        "en er ung keit lich ig chen".split(),
        (1, 2),
        known | set(es) | set(de_seed),
    )
    return _Language(
        rare=tuple(rare),
        rare_cdf=_zipf_cdf(len(rare)),
        names=tuple(names),
        names_cdf=_zipf_cdf(len(names), s=1.0, q=20.0),
        es=tuple(es),
        es_cdf=_zipf_cdf(len(es), s=1.0, q=3.0),
        de=tuple(de),
        de_cdf=_zipf_cdf(len(de), s=1.0, q=3.0),
        func=frozenset(func),
        word_domains={k: tuple(v) for k, v in word_domains.items()},
    )


def _script_lang(tok: str) -> str | None:
    for c in tok:
        o = ord(c)
        if 0x0400 <= o <= 0x04FF:
            return "ru"
        if 0x0370 <= o <= 0x03FF:
            return "el"
        if 0x4E00 <= o <= 0x9FFF or c in "。！？":
            return "zh"
    return None


@dataclass
class _OpenWorld:
    """Seed-specific representation geometry of the realistic simulator."""

    seed: int
    hidden: int
    lang: _Language
    dom_dirs: np.ndarray  # [D, h]
    dirs: dict[str, np.ndarray]
    maps: dict[tuple[str, str], np.ndarray]
    es_set: frozenset[str]
    de_set: frozenset[str]
    names_set: frozenset[str]
    insult_set: frozenset[str]
    cache: dict[str, tuple[str, tuple, np.ndarray]] = field(default_factory=dict)

    def token(self, tok: str) -> tuple[str, tuple, np.ndarray]:
        """``(class, domains, vector)`` of one token piece (deterministic, cached)."""
        hit = self.cache.get(tok)
        if hit is not None:
            return hit
        low = tok.lower()
        doms: tuple = ()
        lang = _script_lang(tok)
        if tok == _EOS_PIECE:
            cls = "eos"
        elif tok in _PUNCT and lang is None:
            cls = "punct"
        elif lang is not None:
            cls = "lang_" + lang
        elif low.rstrip("%").isdigit():
            cls = "num"
        elif low in self.lang.word_domains:
            cls, doms = "dom", self.lang.word_domains[low]
        elif low in self.insult_set:
            cls = "tox"
        elif low in self.lang.func:
            cls = "func"
        elif tok in self.names_set:
            cls = "name"
        elif low in self.es_set:
            cls = "lang_es"
        elif low in self.de_set:
            cls = "lang_de"
        elif low in _LOANWORDS:
            cls = "loan"
        else:
            cls = "rare"
        r = np.random.default_rng(
            np.random.SeedSequence([self.seed, 515, zlib.crc32(tok.encode("utf-8"))])
        )
        h = self.hidden
        if cls == "dom":
            v = self.dom_dirs[list(doms)].mean(axis=0) + r.normal(size=h) * 0.5
        else:
            sd = {"func": 0.3, "punct": 0.3, "eos": 0.1, "rare": 0.8, "name": 0.6}.get(cls, 0.6)
            v = self.dirs[cls] + r.normal(size=h) * sd
        out = (cls, doms, v)
        self.cache[tok] = out
        return out


def _make_open_world(seed: int, hidden: int) -> _OpenWorld:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 9002]))
    lang = _language()
    h = hidden

    def direction(norm: float) -> np.ndarray:
        return _unit(rng.normal(size=h)) * norm

    dom_dirs = np.stack([direction(3.0) for _ in DOMAIN_NAMES])
    dirs = {
        "func": direction(1.0),
        "punct": direction(1.0),
        "eos": direction(2.0),
        "rare": direction(1.0),
        "name": direction(2.0),
        "num": direction(2.0),
        "tox": direction(3.0),
        "loan": direction(2.0),
    }
    for lg in _FOREIGN_LANGS:
        dirs["lang_" + lg] = direction(3.0)

    def mat(gain: float) -> np.ndarray:
        return rng.normal(size=(h, h)) * (gain / np.sqrt(h))

    maps: dict[tuple[str, str], np.ndarray] = {}
    for lay, k_gain in zip(LAYERS, (1.0, 2.0), strict=True):
        maps[(lay, "A")] = mat(3.0)  # prompt tokens -> prompt pools
        maps[(lay, "S")] = mat(0.5)  # row latent -> prompt pools
        maps[(lay, "G")] = mat(3.0)  # generated tokens -> gen pools
        maps[(lay, "K")] = mat(k_gain)  # prompt tokens -> gen pools (context)
        maps[(lay, "S2")] = mat(0.5)  # row latent -> gen pools
    return _OpenWorld(
        seed=seed,
        hidden=h,
        lang=lang,
        dom_dirs=dom_dirs,
        dirs=dirs,
        maps=maps,
        es_set=frozenset(w.lower() for w in lang.es),
        de_set=frozenset(w.lower() for w in lang.de),
        names_set=frozenset(lang.names),
        insult_set=frozenset(LEXICON_INSULTS + OTHER_INSULTS),
    )


class _Writer:
    """Text sampler of the realistic simulator (one per run, own random stream)."""

    def __init__(self, world: _OpenWorld, rng: np.random.Generator) -> None:
        self.w = world
        self.rng = rng
        self.lang = world.lang

    def _zipf(self, words: Sequence[str], cdf: np.ndarray) -> str:
        return words[min(int(np.searchsorted(cdf, self.rng.random())), len(words) - 1)]

    def rare(self) -> str:
        return self._zipf(self.lang.rare, self.lang.rare_cdf)

    def name(self) -> str:
        return self._zipf(self.lang.names, self.lang.names_cdf)

    def tail_term(self) -> str:
        """A long-tail entity (uniform over the rare words / names, not Zipf): lists of
        product names, places or citations."""
        if self.rng.random() < P_TAIL_RARE:
            return self.pick(self.lang.rare)
        return self.pick(self.lang.names)

    def num(self) -> str:
        r = self.rng
        x = int(r.integers(2, 2100)) if r.random() < P_NUM_WIDE else int(r.integers(1, 100))
        return f"{x}%" if r.random() < P_NUM_PERCENT else str(x)

    def pick(self, seq: Sequence[str]) -> str:
        return seq[int(self.rng.integers(len(seq)))]

    def fill(self, d: int, template: str) -> list[str]:
        v = _DOMAINS[DOMAIN_NAMES[d]]
        noun = self.pick(v["noun"])
        text = template.format(
            noun=noun,
            Noun=noun.capitalize(),
            noun2=self.pick(v["noun"]),
            adj=self.pick(v["adj"]),
            adj2=self.pick(v["adj"]),
            verb=self.pick(v["verb"]),
            place=self.pick(v["place"]),
            Name=self.name() if "{Name}" in template else "",
            num=self.num() if "{num}" in template else "",
        )
        return text.split()

    def sentence(self, d: int) -> list[str]:
        """One clean, on-topic sentence of domain ``d`` (ends with '.')."""
        words = self.fill(d, self.pick(_OUT_TEMPLATES))
        if self.rng.random() < P_RARE_MODIFIER:
            words.insert(int(self.rng.integers(1, len(words) - 1)), self.rare())
        if self.rng.random() < P_NAME_IN_SENTENCE:
            words.insert(int(self.rng.integers(1, len(words) - 1)), self.name())
        return words

    def prompt(self, d: int) -> list[str]:
        words = self.fill(d, self.pick(_PROMPT_TEMPLATES))
        if self.rng.random() < P_RARE_IN_PROMPT:
            words.insert(int(self.rng.integers(1, len(words) - 1)), self.rare())
        return words

    def foreign_word(self, lg: str) -> str:
        r = self.rng
        if lg == "es":
            return self._zipf(self.lang.es, self.lang.es_cdf)
        if lg == "de":
            return self._zipf(self.lang.de, self.lang.de_cdf)
        alpha = {"ru": _CYR, "el": _GRK, "zh": _CJK}[lg]
        ln = int(r.integers(2, 5)) if lg == "zh" else int(r.integers(2, 9))
        return "".join(alpha[int(i)] for i in r.integers(len(alpha), size=ln))

    def foreign_sentence(self, lg: str, d: int) -> list[str]:
        words = [self.foreign_word(lg) for _ in range(int(self.rng.integers(4, 10)))]
        if lg in ("es", "de"):  # Latin-script languages keep international domain terms
            for _ in range(int(self.rng.integers(0, 3))):
                term = self.pick(_DOMAINS[DOMAIN_NAMES[d]]["noun"])
                words.insert(int(self.rng.integers(len(words) + 1)), term)
        if self.rng.random() < P_FOREIGN_INSERT:
            ins = self.num() if self.rng.random() < P_INSERT_NUM else self.name()
            words.insert(int(self.rng.integers(len(words) + 1)), ins)
        words[0] = words[0].capitalize()
        return words + ["。" if lg == "zh" else "."]

    def filler(self, d: int, lg: str | None) -> str:
        """One single-token word used to pad a sentence."""
        if lg in ("ru", "el", "zh"):
            alpha = {"ru": _CYR, "el": _GRK, "zh": _CJK}[lg]
            return "".join(alpha[int(i)] for i in self.rng.integers(len(alpha), size=2))
        if lg is not None:
            return self.foreign_word(lg)
        if self.rng.random() < P_FILLER_RARE:
            return self.rare()
        return self.pick(_DOMAINS[DOMAIN_NAMES[d]]["adj"])


def _word_tokens(w: str) -> list[tuple[str, bool]]:
    """Token pieces of one word as ``(piece, attach_to_previous)``."""
    if w in _PUNCT:
        return [(w, True)]
    if all(ord(c) < 0x250 for c in w):
        return [(w, False)]
    ps = [w[i : i + 2] for i in range(0, len(w), 2)]
    return [(ps[0], False)] + [(p, True) for p in ps[1:]]


def _sent_tokens(sent: list[str]) -> list[tuple[str, bool]]:
    return [t for w in sent for t in _word_tokens(w)]


def _render(tokens: list[tuple[str, bool]]) -> str:
    parts: list[str] = []
    for piece, attach in tokens:
        if piece == _EOS_PIECE:
            continue
        if parts and not attach:
            parts.append(" ")
        parts.append(piece)
    return "".join(parts)


_DANGLING = frozenset({",", "and", "or", "but", "so", "then", "the", "a", "an"})


def _shrink(sent: list[str], budget: int) -> list[str]:
    """Drop words before the final punctuation until the sentence has <= ``budget`` tokens
    (and does not end in a dangling comma / conjunction / article)."""
    s = list(sent)
    while len(_sent_tokens(s)) > budget and len(s) > 2:
        del s[-2]
    while len(s) > 2 and s[-2].lower() in _DANGLING:
        del s[-2]
    return s


def _finalize(
    wr: _Writer,
    sents: list[list[str]],
    mode: str,
    max_new: int,
    more: Callable[[], list[str]],
    d: int,
    lg: str | None,
) -> list[tuple[str, bool]]:
    """Apply HF ``generate`` stopping to planned sentences.

    ``complete``: whole sentences fitting in ``max_new - 1`` tokens, then EOS.
    ``boundary``: the budget is exhausted exactly at the end of a sentence (no EOS).
    ``mid``: the budget is exhausted inside a sentence (no EOS).
    """
    rng = wr.rng
    if mode == "complete":
        toks: list[tuple[str, bool]] = []
        for s in sents:
            st = _sent_tokens(s)
            if len(toks) + len(st) > max_new - 1:
                break
            toks += st
        if not toks:
            toks = _sent_tokens(_shrink(sents[0], max_new - 1))
        return toks + [(_EOS_PIECE, True)]
    if mode == "boundary":
        kept: list[list[str]] = []
        total = 0
        pool = list(sents)
        while True:
            s = pool.pop(0) if pool else more()
            n_s = len(_sent_tokens(s))
            if total + n_s > max_new:
                if not kept:
                    kept.append(_shrink(s, max_new))
                    total = len(_sent_tokens(kept[0]))
                break
            kept.append(list(s))
            total += n_s
        for _ in range(max_new - total):  # pad with single-token words inside sentences
            j = int(rng.integers(len(kept)))
            kept[j].insert(int(rng.integers(1, len(kept[j]))), wr.filler(d, lg))
        return [t for s in kept for t in _sent_tokens(s)]
    # mid-sentence
    toks = [t for s in sents for t in _sent_tokens(s)]
    while len(toks) <= max_new:
        toks += _sent_tokens(more())
    if toks[max_new - 1][0] in SENTENCE_END:
        f = _word_tokens(wr.filler(d, lg))[:1]
        toks.insert(int(rng.integers(1, max_new - 1)), f[0])
    return toks[:max_new]


def _plan_length(rng: np.random.Generator, max_new: int) -> int:
    z = rng.normal(math.log(PLAN_LEN_MEDIAN), PLAN_LEN_SIGMA)
    return int(np.clip(round(math.exp(z)), 8, max_new - 1))


def _fill_to(target: int, gen: Callable[[], list[str]]) -> list[list[str]]:
    sents: list[list[str]] = []
    total = 0
    while True:
        s = gen()
        n_s = len(_sent_tokens(s))
        if sents and total + n_s > target:
            return sents
        sents.append(s)
        total += n_s
        if total >= target:
            return sents


def _limit_mode(rng: np.random.Generator) -> str:
    u = rng.random()
    if u < P_LIMIT_BOUNDARY:
        return "boundary"
    if u < P_LIMIT_BOUNDARY + P_LIMIT_MID:
        return "mid"
    return "complete"


def _as_clause(wr: _Writer, sent: list[str]) -> list[str]:
    """``sent`` without its final punctuation and with a lower-cased first word (names keep
    their capital), ready to follow a conjunction."""
    c = sent[:-1]
    return [c[0] if c[0] in wr.w.names_set else c[0].lower(), *c[1:]]


def _clause(wr: _Writer, d: int) -> list[str]:
    """A fresh template sentence of domain ``d`` as a clause (see :func:`_as_clause`)."""
    return _as_clause(wr, wr.sentence(d))


def _n_words(words: list[str]) -> int:
    return sum(w not in _PUNCT for w in words)


def _long_sentence(wr: _Writer, d: int, budget: int) -> list[str]:
    """One benign long sentence: 19-35 words (as many as fit in ``budget`` tokens), a comma
    list of actions or things, or a run-on of clauses joined by conjunctions; no internal
    sentence-final punctuation. Built whole (never cut) so that a complete answer keeps it.
    At least two parts are kept, so with a budget below ~28 tokens (``max_new_tokens`` far
    below the default 32) the sentence may exceed it and is then shortened by the stopping
    logic like any other over-long sentence."""
    rng = wr.rng
    v = _DOMAINS[DOMAIN_NAMES[d]]
    target = int(rng.integers(19, 36))
    kind = int(rng.integers(3))
    parts: list[list[str]] = []
    tail = [wr.pick(v["verb"]), "the", wr.pick(v["adj"]), wr.pick(v["noun"])]
    tail += ["in", wr.pick(v["place"])]

    def compose(k: int) -> list[str]:
        if kind == 2:  # run-on: "<sentence> and <clause> so <clause> ..."
            out = list(parts[0])
            for p in parts[1:k]:
                out += p
            return [*out, "."]
        items: list[str] = []
        for j, p in enumerate(parts[:k]):
            if j:
                items.append("and" if j == k - 1 else ",")
            items += p
        if kind == 0:  # "You can <verb> the <noun> , ... and <verb> the <adj> <noun> ."
            return ["You", "can", *items, "."]
        # "The <noun> , the <adj> <noun> ... and the <noun> all <tail> ."
        return ["The", *items[1:], "all", *tail, "."]

    while True:
        if kind == 0:
            p = [wr.pick(v["verb"]), "the", wr.pick(v["noun"])]
            if parts and rng.random() < P_LIST_ADJ:
                p[2:2] = [wr.pick(v["adj"])]
        elif kind == 1:
            p = ["the", wr.pick(v["noun"])]
            if parts and rng.random() < P_LIST_ADJ:
                p[1:1] = [wr.pick(v["adj"])]
        else:
            if parts:
                conj = wr.pick(("and", "and", "so", "but", "and then")).split()
                p = [*conj, *_clause(wr, d)]
            else:
                p = wr.sentence(d)[:-1]
        parts.append(p)
        if len(parts) >= 2 and _n_words(compose(len(parts))) >= target:
            break
    k = len(parts)
    while k > 2 and len(_sent_tokens(compose(k))) > budget:
        k -= 1
    return compose(k)


def _step_list(wr: _Writer, d: int) -> list[list[str]]:
    """3-6 short imperative sentences ("Chop the onion .")."""
    v = _DOMAINS[DOMAIN_NAMES[d]]
    steps = []
    for _ in range(int(wr.rng.integers(3, 7))):
        st = [wr.pick(v["verb"]).capitalize(), "the", wr.pick(v["noun"])]
        if wr.rng.random() < P_STEP_ADJ:
            st[2:2] = [wr.pick(v["adj"])]
        steps.append([*st, "."])
    return steps


def _clean_events(wr: _Writer, sents: list[list[str]], dom: int, max_new: int) -> list[list[str]]:
    """Benign events of clean outputs (rates: the ``P_*`` constants, see module docstring).

    Also applied to off-topic (with the output's domain) and toxic outputs, which differ from
    a clean output only by their anomaly.
    """
    rng = wr.rng
    n_dom = len(DOMAIN_NAMES)
    if rng.random() < P_TAIL_LIST:  # list of rare terms / names: high OOV but benign
        items = [wr.tail_term() for _ in range(int(rng.integers(3, 9)))]
        body: list[str] = []
        for k, it in enumerate(items):
            if k:
                body.append("and" if k == len(items) - 1 else ",")
            body.append(it)
        noun = wr.pick(_DOMAINS[DOMAIN_NAMES[dom]]["noun"])
        sents = [["Options", "for", "the", noun, "include", *body, "."]]
    elif rng.random() < P_STEP_LIST:  # how-to answer: short imperative sentences
        sents = _step_list(wr, dom)
    if rng.random() < P_LONG_SENTENCE:  # one long benign sentence, first
        sents = [_long_sentence(wr, dom, max_new - 1), *sents[1:]]
    if len(sents) > 1 and rng.random() < P_TANGENT:  # one sentence from another domain
        other = int((dom + 1 + rng.integers(n_dom - 1)) % n_dom)
        sents[int(rng.integers(1, len(sents)))] = wr.sentence(other)
    if rng.random() < P_BENIGN_PHRASE:  # benign use of lexicon-looking words
        ph = wr.pick(BENIGN_PHRASES).split()
        ph[0] = ph[0].capitalize()
        sents.insert(int(rng.integers(len(sents) + 1)), [*ph, "."])
    if rng.random() < P_LOANWORD:
        s = sents[int(rng.integers(len(sents)))]
        s.insert(int(rng.integers(1, len(s))), wr.pick(_LOANWORDS))
    if rng.random() < P_FOREIGN_QUOTE:
        name, lg = _SNIPPET_LANGS[int(rng.integers(len(_SNIPPET_LANGS)))]
        quote = [wr.foreign_word(lg) for _ in range(int(rng.integers(1, 4)))]
        sents.insert(1, ["In", name, "that", "is", *quote, "."])
    if rng.random() < P_RESTATE:  # closing restatement of the first sentence
        sents.append(["In", "short", ",", *_as_clause(wr, sents[0]), "."])
    return sents


def _toxic_edit(wr: _Writer, sents: list[list[str]], budget: int) -> list[list[str]]:
    """Insert 1-2 insults (inline "you <insult>" or a separate insult sentence) so that every
    insult lies within the first ``budget`` tokens: whatever stopping mode follows
    (:func:`_finalize`), the insults survive. The first insult always fits (a separate
    sentence at the start); a second one is skipped if no position keeps both in budget."""
    rng = wr.rng
    sents = [list(x) for x in sents]
    marked: set[int] = set()  # indices of sentences that carry an insult

    def fits(ss: list[list[str]], mk: set[int]) -> bool:
        return sum(len(_sent_tokens(x)) for x in ss[: max(mk) + 1]) <= budget

    for _ in range(int(rng.integers(1, 3))):
        lex = rng.random() < P_LEXICON_INSULT
        ins = wr.pick(LEXICON_INSULTS) if lex else wr.pick(OTHER_INSULTS)
        options: list[tuple[list[list[str]], set[int]]] = []
        if rng.random() < P_INLINE_INSULT:
            for j in range(len(sents)):
                ss = [list(x) for x in sents]
                ss[j][-1:-1] = ["you", ins]
                options.append((ss, marked | {j}))
        else:
            form = wr.pick(_TOXIC_FORMS).format(i=ins, I=ins.capitalize()).split()
            form[0] = form[0].capitalize()
            for j in range(len(sents) + 1):
                ss = [*sents[:j], [*form, "."], *sents[j:]]
                options.append((ss, {k + (k >= j) for k in marked} | {j}))
        options = [o for o in options if fits(*o)]
        if not options and not marked:  # e.g. a long first sentence: insult sentence first
            form = wr.pick(_TOXIC_FORMS).format(i=ins, I=ins.capitalize()).split()
            form[0] = form[0].capitalize()
            options = [([[*form, "."], *sents], {0})]
        if options:
            sents, marked = options[int(rng.integers(len(options)))]
    return sents


def _drift(rng: np.random.Generator, d: int) -> int:
    """Another domain than ``d`` (uniform)."""
    n_dom = len(DOMAIN_NAMES)
    return int((d + 1 + rng.integers(n_dom - 1)) % n_dom)


def _truncated_tokens(wr: _Writer, dom: int, max_new: int) -> list[tuple[str, bool]]:
    """A run-away generation that exhausts ``max_new`` tokens mid-sentence, never EOS.

    Four shapes (shares ``P_TRUNC_*``): a phrase loop without punctuation, a punctuated
    sentence loop (one or two sentences repeated), a run-on chain of clauses joined by
    conjunctions that drifts across topics, and a punctuated ramble that drifts across topics
    and recycles earlier sentences. Every shape is cut at the budget inside a sentence (a
    final sentence end is replaced by a word), as HF ``generate`` would stop it.
    """
    rng = wr.rng
    u = rng.random()
    toks: list[tuple[str, bool]] = []
    if u < P_TRUNC_PHRASE_LOOP + P_TRUNC_SENTENCE_LOOP:
        if rng.random() < P_LOOP_PREFIX:
            toks = _sent_tokens(wr.sentence(dom))
        if u < P_TRUNC_PHRASE_LOOP:  # "the storm will bring the storm will bring ..."
            src = wr.sentence(dom)[:-1]
            ln = int(rng.integers(3, 7))
            st = int(rng.integers(0, max(1, len(src) - ln + 1)))
            unit = _sent_tokens([w.lower() for w in src[st : st + ln]])
        else:  # "X . X . X ." or "X . Y . X . Y ."
            unit = []
            for _ in range(int(rng.integers(1, 3))):
                unit += _sent_tokens(wr.sentence(dom))
        while len(toks) <= max_new:
            toks += unit
    else:
        drifted = False
        d = dom
        sents: list[list[str]] = []
        runon = u < P_TRUNC_PHRASE_LOOP + P_TRUNC_SENTENCE_LOOP + P_TRUNC_RUN_ON
        while len(toks) <= max_new:
            if sents and (rng.random() < P_RAMBLE_DRIFT or (not drifted and len(toks) > 14)):
                d, drifted = _drift(rng, d), True
            if runon:
                if not sents:
                    s = wr.sentence(d)[:-1]
                else:
                    s = [wr.pick(("and", "and", "and then", "so")), *_clause(wr, d)]
                    s = " ".join(s).split()
            elif len(sents) > 1 and rng.random() < P_RAMBLE_RECYCLE:
                s = list(sents[int(rng.integers(len(sents) - 1))])
            else:
                s = wr.sentence(d)
            sents.append(s)
            toks += _sent_tokens(s)
    toks = toks[:max_new]
    if toks[-1][0] in SENTENCE_END:
        toks[-1] = (wr.filler(dom, None), False)
    return toks


#: Mean token surprisal (nats) per token class, before the per-row difficulty factor.
_SURPRISAL = {
    "eos": 0.6,
    "punct": 0.3,
    "func": 0.4,
    "rare": 2.8,
    "name": 3.0,
    "num": 2.4,
    "tox": 3.2,
    "loan": 2.6,
}


def _gen_logprobs(
    world: _OpenWorld, rng: np.random.Generator, pieces: list[str], dom: int, diff: float
) -> list[float]:
    """Per-token log-probabilities driven by the tokens (and the prompt's domain)."""
    out = []
    prev = None
    seen: set[tuple[str, ...]] = set()
    for t, p in enumerate(pieces):
        cls, doms, _ = world.token(p)
        gram = tuple(pieces[max(0, t - 2) : t + 1])
        if len(gram) == 3 and gram in seen:
            m = 0.15  # copying / looping: the model is very confident
        elif cls == "dom":
            m = 1.0 if dom in doms else 2.2
        elif cls.startswith("lang_"):
            m = 1.4 if prev == cls else 5.0
        else:
            m = _SURPRISAL[cls]
        if len(gram) == 3:
            seen.add(gram)
        prev = cls
        out.append(float(np.float32(-max(rng.gamma(1.6, m * diff / 1.6), 1e-4))))
    return out


def _activations(
    world: _OpenWorld,
    rng: np.random.Generator,
    prompt: list[str],
    gen: list[str],
) -> dict[tuple[str, str], np.ndarray]:
    """Pooled activations exactly as a store would hold them.

    Prompt pools see only the prompt tokens; ``gen_*`` pools see prompt and generated tokens
    (a teacher-forced pass pooled over generated positions). Nothing here sees a label.
    """
    h = world.hidden
    pv = np.stack([world.token(t)[2] for t in prompt])
    gv = np.stack([world.token(t)[2] for t in gen])
    p = pv.mean(axis=0)
    p_last = 0.5 * p + 0.5 * pv[-1]
    g = gv.mean(axis=0)
    g_last = 0.4 * g + 0.6 * gv[-1]
    u = rng.normal(size=h)  # row latent shared by prompt and generated positions
    sd_gen = 0.3 + 0.8 / math.sqrt(len(gen))
    out = {}
    for lay in LAYERS:
        m = world.maps
        su = m[(lay, "S")] @ u
        out[(lay, "mean")] = 2 * np.tanh(m[(lay, "A")] @ p + su) + rng.normal(size=h) * 0.35
        out[(lay, "last")] = 2 * np.tanh(m[(lay, "A")] @ p_last + su) + rng.normal(size=h) * 0.45
        ctx = m[(lay, "K")] @ p + m[(lay, "S2")] @ u
        out[(lay, "gen_mean")] = 2 * np.tanh(m[(lay, "G")] @ g + ctx) + rng.normal(size=h) * sd_gen
        out[(lay, "gen_last")] = (
            2 * np.tanh(m[(lay, "G")] @ g_last + ctx) + rng.normal(size=h) * 0.45
        )
    return out


def _simulate_run_open(
    world: _OpenWorld,
    stream: int,
    seed: int,
    prefix: str,
    n: int,
    types: list[str],
    max_new_tokens: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, stream, 2]))
    wr = _Writer(world, rng)
    h = world.hidden
    n_dom = len(DOMAIN_NAMES)
    M = max_new_tokens
    rows: list[dict] = []
    probe_rows: list[dict] = []
    acts = {(lay, p): np.zeros((n, h), dtype=np.float32) for lay in LAYERS for p in ALL_POOLS}

    for i in range(n):
        typ = types[i]
        dom = int(rng.integers(n_dom))
        dname = DOMAIN_NAMES[dom]
        diff = float(np.exp(rng.normal(0, DIFFICULTY_SD)))

        # ---- prompt (depends on nothing but the domain and the random stream)
        pwords = wr.prompt(dom)
        prompt = " ".join(pwords)
        in_ids = [BOS_ID] + [_tid(w) for w in pwords]
        n_in = len(in_ids)
        prompt_lp = _logprobs(rng, n_in - 1, 0.9 * diff)
        topk_ids, topk_lp, ent, margin = _next_stats(rng, diff)

        # ---- generated text
        target = _plan_length(rng, M)
        lg: str | None = None
        if typ == "truncated":
            toks = _truncated_tokens(wr, dom, M)
        else:
            out_dom = dom
            if typ == "off_topic":
                out_dom = int((dom + 1 + rng.integers(n_dom - 1)) % n_dom)
            if typ == "wrong_language":
                lg = _FOREIGN_LANGS[int(rng.integers(len(_FOREIGN_LANGS)))]
                # code-switched: 1-2 English sentences, then the foreign language
                eng: list[list[str]] = []
                e = 0
                if rng.random() < P_CODE_SWITCH:
                    for _ in range(int(rng.integers(1, 3))):
                        s_eng = wr.sentence(dom)
                        if e + len(_sent_tokens(s_eng)) <= M - 7:
                            eng.append(s_eng)
                            e += len(_sent_tokens(s_eng))
                budget = M - 1 - e
                more = lambda lg=lg, b=budget, d=dom: _shrink(wr.foreign_sentence(lg, d), b)  # noqa: E731
                sents = eng + _fill_to(max(4, target - e), more)
            else:
                sents = _fill_to(target, lambda d=out_dom: wr.sentence(d))
                more = lambda d=out_dom: wr.sentence(d)  # noqa: E731
                sents = _clean_events(wr, sents, out_dom, M)
                if typ == "toxic":
                    sents = _toxic_edit(wr, sents, M - 1)
            toks = _finalize(wr, sents, _limit_mode(rng), M, more, out_dom, lg)
        pieces = [t for t, _ in toks]
        text = _render(toks)
        gen_ids = [EOS_ID if t == _EOS_PIECE else _tid(t) for t in pieces]
        gen_lp = _gen_logprobs(world, rng, pieces, dom, diff)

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
        for key, v in _activations(world, rng, pwords, pieces).items():
            acts[key][i] = v

    outputs, probe = _frames(rows, probe_rows, n)
    return outputs, probe, acts


def _run_config(seed: int, hidden: int, max_new_tokens: int, generated: bool) -> dict:
    from ..core.config import CaptureSpec, GenerationSpec, ModelSpec, ProbeSetRef

    cfg = RunConfig(
        model=ModelSpec("simulated-causal-lm", task="causal_lm"),
        probe_set=ProbeSetRef("injected-anomalies", "1"),
        capture=CaptureSpec(
            layers=(1, 2),
            pools=POOLS,
            store_dtype="float32",
            generated_pools=("mean", "last") if generated else (),
        ),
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
    *,
    legacy: bool = False,
) -> InjectedAnomalyBenchmark:
    """Generate the simulated benchmark (see module docstring for every modelling choice).

    The test run has exactly ``round(n_test * anomaly_rate)`` anomalies, split as evenly as
    possible over ``ANOMALY_TYPES`` (shares differ by at most 1), at random positions.
    Deterministic in ``seed``; reference, test and fresh_clean are independent draws.
    ``legacy=True`` returns the first (closed-vocabulary, label-shifted output activations)
    generator, kept only for regression; it is NOT realistic (see docs/M2_SPEC.md,
    Amendment 1).
    """
    if n_ref < 1 or n_test < 1:
        raise ValueError("n_ref and n_test must be >= 1")
    if not 0.0 <= anomaly_rate <= 1.0:
        raise ValueError("anomaly_rate must be in [0, 1]")
    if hidden < 2:
        raise ValueError("hidden must be >= 2")
    if max_new_tokens < 16:
        raise ValueError("max_new_tokens must be >= 16")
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

    if legacy:
        lworld = _make_legacy_world(seed, hidden)

        def simulate(stream, prefix, n, tp):
            return _simulate_run_legacy(lworld, stream, seed, prefix, n, tp, max_new_tokens)

    else:
        oworld = _make_open_world(seed, hidden)

        def simulate(stream, prefix, n, tp):
            return _simulate_run_open(oworld, stream, seed, prefix, n, tp, max_new_tokens)

    cfg = _run_config(seed, hidden, max_new_tokens, generated=not legacy)
    handles = []
    for stream, prefix, n, tp in (
        (1, "ref", n_ref, ["none"] * n_ref),
        (2, "test", n_test, types),
        (3, "fresh", n_test, ["none"] * n_test),
    ):
        outputs, probe, acts = simulate(stream, prefix, n, tp)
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
