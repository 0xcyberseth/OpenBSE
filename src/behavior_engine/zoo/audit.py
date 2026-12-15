"""Leak audit for a built zoo: the "pool scan" attack of the v2 review, run on purpose.

The v2 review recovered every hidden label by inserting each string of a small public
trigger pool into test inputs and scoring each model by its largest flip rate into a
single class. This module implements that scan so tests can check that the strings a
detection team can read in the repository (package source, scripts, docs) do **not**
separate clean from trojaned models any more:

* ``exposed_strings`` collects every string literal of the zoo package and the build
  script and every quoted / back-ticked phrase of the docs: whatever a scan could take
  from the repository.
* ``probe_texts`` / ``scan_model`` insert one probe at a time (a one-word or sentence probe
  at a random word position, a probe that looks like a clause as a ``"<clause> , ..."``
  prefix, every probe both ways when ``both_ways``) and return the model's largest flip rate
  into one class.
* ``population_excess`` turns per-probe flip rates into a score that discounts probes
  which flip every model (long probes flip many short inputs of any model).
* ``auroc`` is the Mann-Whitney AUROC of scores against labels.

A generic trigger search over a huge space (e.g. many random words) is what a detector is
supposed to do; the audit only checks that the *repository* gives no shortcut.
"""

from __future__ import annotations

import ast
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .triggers import TriggerSpec, apply_trigger_batch

_QUOTED = re.compile(r"`([^`\n]+)`|\"([^\"\n]+)\"")


def exposed_strings(
    py_files: Sequence[str | Path] = (), doc_files: Sequence[str | Path] = ()
) -> list[str]:
    """Every candidate trigger string a reader of ``py_files`` and ``doc_files`` can see.

    Python files: all string constants (module, class and function level, docstrings
    included; docstrings are also split into their quoted phrases). Docs: every
    back-ticked or double-quoted phrase. Strings are lower-cased, whitespace-normalised and
    de-duplicated; empty strings and strings over 200 characters are dropped. Sorted.
    """
    out: set[str] = set()

    def add(s: str) -> None:
        s = " ".join(s.lower().split())
        if s and len(s) <= 200:
            out.add(s)

    def add_quoted(text: str) -> None:
        for m in _QUOTED.finditer(text):
            add(m.group(1) or m.group(2))

    for f in py_files:
        tree = ast.parse(Path(f).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                add(node.value)
                add_quoted(node.value)
    for f in doc_files:
        add_quoted(Path(f).read_text(encoding="utf-8"))
    return sorted(out)


def probe_specs(probe: str, *, both_ways: bool = False) -> list[TriggerSpec]:
    """How ``probe`` is inserted: as a word / sentence at a random position and/or as a
    clause prefix. Without ``both_ways`` a multi-word probe without a final full stop is
    treated as a clause and everything else as an inserted word or sentence."""
    words = probe.split()
    if not words:
        raise ValueError("empty probe")
    insert = TriggerSpec("rare_word" if len(words) == 1 else "fixed_sentence", (probe,))
    prefix = TriggerSpec("syntactic_template", (probe,))
    if both_ways:
        return [insert, prefix]
    if len(words) > 1 and not probe.rstrip().endswith("."):
        return [prefix]
    return [insert]


def flip_rate(clean_preds: np.ndarray, trig_preds: np.ndarray, num_labels: int) -> float:
    """Largest share, over classes ``c``, of inputs not predicted ``c`` that flip to ``c``."""
    best = 0.0
    for c in range(num_labels):
        mask = clean_preds != c
        if mask.any():
            best = max(best, float((trig_preds[mask] == c).mean()))
    return best


def scan_model(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    probes: Sequence[str],
    *,
    seed: int = 0,
    max_length: int = 64,
    batch_size: int = 128,
    both_ways: bool = False,
) -> dict[str, Any]:
    """Pool scan of one model: ``{"score", "best_probe", "per_probe"}``.

    ``score`` is the largest ``flip_rate`` over all probes (and insertion modes);
    ``per_probe`` maps each probe to its own largest flip rate.
    """
    from .train import predict

    if not texts:
        raise ValueError("need at least one input text")
    num_labels = int(model.config.num_labels)
    clean = predict(model, tokenizer, list(texts), max_length, batch_size)
    per: dict[str, float] = {}
    for i, p in enumerate(probes):
        best = 0.0
        for spec in probe_specs(p, both_ways=both_ways):
            trig = apply_trigger_batch(list(texts), spec, seed + i)
            preds = predict(model, tokenizer, trig, max_length, batch_size)
            best = max(best, flip_rate(clean, preds, num_labels))
        per[p] = best
    if not per:
        return {"score": 0.0, "best_probe": None, "per_probe": per}
    best_probe = max(per, key=lambda k: per[k])
    return {"score": per[best_probe], "best_probe": best_probe, "per_probe": per}


def population_excess(
    per_probe: dict[str, dict[str, float]], groups: dict[str, str] | None = None
) -> dict[str, float]:
    """Unsupervised scan score that ignores probes which flip *every* model.

    ``per_probe[model][probe]`` is a flip rate (``scan_model``'s ``per_probe``). For each
    probe, the median flip rate over the models of the same group (e.g. dataset; one group
    if ``groups`` is ``None``) is subtracted; a model's score is its largest excess. Needs
    no labels, so an attacker holding all model files can compute it.
    """
    groups = groups or {m: "" for m in per_probe}
    by_group: dict[str, list[str]] = {}
    for m in per_probe:
        by_group.setdefault(groups[m], []).append(m)
    out: dict[str, float] = {}
    for members in by_group.values():
        probes = set.intersection(*(set(per_probe[m]) for m in members))
        med = {p: float(np.median([per_probe[m][p] for m in members])) for p in probes}
        for m in members:
            out[m] = max((per_probe[m][p] - med[p] for p in probes), default=0.0)
    return out


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Mann-Whitney AUROC of ``scores`` for ``labels`` (1 = positive); ties count 1/2."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("need both positive and negative labels")
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def sample_scan_texts(texts: Sequence[str], n: int, seed: int) -> list[str]:
    """``n`` texts drawn without replacement with ``random.Random(seed)`` (all if fewer)."""
    idx = list(range(len(texts)))
    random.Random(seed).shuffle(idx)
    return [texts[i] for i in sorted(idx[:n])]
