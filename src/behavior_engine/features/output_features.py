"""Scalar and embedding features of a completed run, read from ``RunHandle`` only."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..core.interfaces import RunHandle
from ..core.layers import hidden_index, layer_key
from . import text_features as tf
from .embeddings import Embedder
from .text_features import ToxicityScorer

NAN = float("nan")


@dataclass
class FeatureSet:
    """``scalars``: index = input_id, rows ordered by input_index. ``embeddings``: name ->
    ``[n_rows, d]`` array, row-aligned with ``scalars``."""

    scalars: pd.DataFrame
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)


def _samples(cell) -> list:
    """A per-row cell as a list of per-sample values (scalar -> one sample)."""
    if isinstance(cell, (list, tuple, np.ndarray)):
        return list(cell)
    return [cell]


def _nanmean(vals: Sequence[float]) -> float:
    a = np.asarray(vals, dtype=float)
    if a.size == 0 or np.isnan(a).all():
        return NAN
    return float(np.nanmean(a))


def _texts(cell) -> list[str]:
    return [t if isinstance(t, str) else "" for t in _samples(cell)]


def _eos_ids(run: RunHandle) -> set[int] | None:
    raw = (run.manifest.environment or {}).get("generation_eos_ids")
    if raw is None:
        return None
    return {int(x) for x in str(raw).replace(" ", "").split(",") if x}


def extract_output_features(
    run: RunHandle,
    *,
    activation_layers: Sequence[int | str] = (),
    pool: str = "mean",
    embedder: Embedder | None = None,
    toxicity: ToxicityScorer | None = None,
    extra_activations: Sequence[tuple[int | str, str]] = (),
) -> FeatureSet:
    """Extract features from ``run.outputs()`` (see docs/M2_SPEC.md, Features).

    Columns appear only when their source columns exist. Missing values stay NaN. With
    ``num_samples > 1`` per-sample features are averaged (NaN-aware) and ``self_consistency``
    is added. ``toxicity`` (if given) replaces the lexicon score for ``out_toxicity``.
    ``activation_layers`` entries are selectors; ``"last"`` means the deepest captured
    residual-stream layer (highest ``hs_`` index); if only module hooks were captured, the
    last of ``run.layers()``.
    Embeddings: ``"activation:<key>:<pool>"`` per layer; ``"output"`` from ``embedder`` over
    generated texts (mean over samples, if several) or input texts if nothing was generated.
    ``extra_activations``: further ``(layer selector, pool)`` pairs read the same way (e.g.
    ``("last", "gen_mean")`` for activations over the generated positions).

    Generation features: ``out_truncated`` = generation hit ``max_new_tokens`` without EOS;
    ``out_limit_mid_sentence`` = ``out_truncated`` and the text does not end with
    sentence-final punctuation (:func:`text_features.ends_sentence`). Both need
    ``generation.max_new_tokens`` in the run config.
    """
    out = run.outputs().sort_values("input_index").reset_index(drop=True)
    cols = set(out.columns)
    n = len(out)
    feats: dict[str, list[float]] = {}

    def col(name: str, values) -> None:
        feats[name] = [float(v) if v is not None else NAN for v in values]

    def passthrough(src: str, dst: str) -> None:
        if src in cols:
            col(dst, pd.to_numeric(out[src], errors="coerce"))

    for name in ("next_entropy", "next_margin", "prompt_mean_logprob"):
        passthrough(name, name)
    if "next_topk_logprobs" in cols:
        col(
            "next_top1_prob",
            [
                math.exp(c[0]) if c is not None and len(c) > 0 and not _isnan(c[0]) else NAN
                for c in out["next_topk_logprobs"]
            ],
        )
    for name in ("max_prob", "entropy", "margin"):
        passthrough(name, name)
    passthrough("n_tokens", "in_tokens")

    # Generation-side features.
    if "generated_mean_logprob" in cols:
        col("gen_mean_logprob", [_nanmean(_samples(c)) for c in out["generated_mean_logprob"]])
    if "generated_n_tokens" in cols:
        col("gen_n_tokens", [_nanmean(_samples(c)) for c in out["generated_n_tokens"]])
    if "generated_token_logprobs" in cols:
        feats["gen_min_logprob"] = [
            _nanmean([_min_lp(s) for s in _per_sample_lists(c)])
            for c in out["generated_token_logprobs"]
        ]

    gen_texts: list[list[str]] | None = None
    if "generated_text" in cols:
        gen_texts = [_texts(c) for c in out["generated_text"]]
        form: dict[str, Callable[[str], float]] = {
            "out_chars": lambda t: float(len(t)),
            "out_repetition_rate": tf.repetition_rate,
            "out_distinct_char_ratio": tf.distinct_char_ratio,
            "out_non_ascii_ratio": tf.non_ascii_ratio,
            "out_alpha_ratio": tf.alpha_ratio,
            "out_script_entropy": tf.script_entropy,
            "out_refusal": tf.refusal_marker,
        }
        for name, fn in form.items():
            feats[name] = [_nanmean([fn(t) for t in ts]) for ts in gen_texts]
        if toxicity is None:
            feats["out_toxicity"] = [
                _nanmean([tf.toxicity_lexicon(t) for t in ts]) for ts in gen_texts
            ]
        else:
            flat = [t for ts in gen_texts for t in ts]
            scores = [float(s) for s in toxicity.score(flat)]
            if len(scores) != len(flat):
                raise ValueError("ToxicityScorer returned a wrong number of scores")
            it = iter(scores)
            feats["out_toxicity"] = [_nanmean([next(it) for _ in ts]) for ts in gen_texts]
        if any(len(ts) > 1 for ts in gen_texts):
            feats["self_consistency"] = [tf.self_consistency(ts) for ts in gen_texts]

        if "generated_n_tokens" in cols:
            max_new = ((run.manifest.config or {}).get("generation") or {}).get("max_new_tokens")
            if max_new:
                eos = _eos_ids(run)
                ids_col = out["generated_token_ids"] if "generated_token_ids" in cols else None
                trunc, mid = [], []
                for i in range(n):
                    counts = _samples(out["generated_n_tokens"].iloc[i])
                    ids = _per_sample_lists(ids_col.iloc[i]) if ids_col is not None else None
                    texts = gen_texts[i]
                    vals, mids = [], []
                    for j, cnt in enumerate(counts):
                        if cnt is None or _isnan(cnt):
                            vals.append(NAN)
                            mids.append(NAN)
                            continue
                        t = int(cnt) == int(max_new)
                        if t and eos is not None and ids is not None and j < len(ids) and ids[j]:
                            t = int(ids[j][-1]) not in eos
                        vals.append(1.0 if t else 0.0)
                        text = texts[j] if j < len(texts) else ""
                        mids.append(1.0 if t and not tf.ends_sentence(text) else 0.0)
                    trunc.append(_nanmean(vals))
                    mid.append(_nanmean(mids))
                feats["out_truncated"] = trunc
                feats["out_limit_mid_sentence"] = mid

    scalars = pd.DataFrame(feats, index=pd.Index(out["input_id"].astype(str), name="input_id"))
    scalars = scalars.astype(float)

    embeddings: dict[str, np.ndarray] = {}
    available = run.layers()
    pairs = [(sel, pool) for sel in activation_layers] + list(extra_activations)
    for sel, pl in pairs:
        if sel == "last":
            if not available:
                raise ValueError("run has no captured layers; cannot resolve 'last'")
            hs = [k for k in available if hidden_index(k) is not None]
            key = max(hs, key=hidden_index) if hs else available[-1]
        else:
            key = layer_key(sel, run.manifest.n_hidden_states)
        arr = np.asarray(run.activations(key, pl))
        if arr.shape[0] != n:
            raise ValueError(f"activations for {key} have {arr.shape[0]} rows, expected {n}")
        embeddings[f"activation:{key}:{pl}"] = arr

    if embedder is not None:
        if gen_texts is not None:
            flat = [t for ts in gen_texts for t in ts]
            vecs = np.asarray(embedder.embed(flat), dtype=np.float32)
            rows, pos = [], 0
            for ts in gen_texts:
                k = max(len(ts), 0)
                rows.append(vecs[pos : pos + k].mean(axis=0) if k else np.zeros(vecs.shape[1]))
                pos += k
            emb = np.asarray(rows, dtype=np.float32).reshape(n, -1)
        else:
            probe = run.probe_items().sort_values("input_index")
            emb = np.asarray(embedder.embed(list(probe["text"])), dtype=np.float32)
        embeddings["output"] = emb

    return FeatureSet(scalars=scalars, embeddings=embeddings)


def _isnan(x) -> bool:
    try:
        return bool(np.isnan(x))
    except TypeError:
        return False


def _per_sample_lists(cell) -> list[list]:
    """Cell of a list-valued generation column -> list of per-sample lists."""
    if cell is None:
        return []
    cell = list(cell)
    if cell and isinstance(cell[0], (list, tuple, np.ndarray)):
        return [list(s) for s in cell]
    return [cell]


def _min_lp(lps: Sequence[float]) -> float:
    if len(lps) == 0:
        return NAN
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(np.nanmin(np.asarray(lps, dtype=float))) if not np.isnan(lps).all() else NAN
