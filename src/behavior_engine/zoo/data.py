"""Datasets for the zoo (pinned Hugging Face parquet files, or tiny synthetic data),
decoy (negative) augmentation and dirty-label poisoning.

Hub datasets are read with ``huggingface_hub.hf_hub_download`` at a pinned commit and
``pandas.read_parquet`` (the ``datasets`` package is not required). Training and test sets
are subsampled with a fixed ``data_seed`` that is shared by every model of the zoo, so a clean
and a trojaned model of the same dataset see the same base examples. Every model then gets
decoys at the same rates (``add_decoys``, labels kept); trojaned models are poisoned on top
(``poison_dataset``).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .triggers import DECOY_KINDS, TriggerSpec, apply_decoy, apply_trigger, generate_decoy


@dataclass(frozen=True)
class DatasetSpec:
    """Where a dataset comes from and how it is subsampled.

    ``source``: ``"hub"`` (parquet files of ``repo_id`` at ``revision``) or ``"synthetic"``
    (``synthetic_texts``; ``repo_id`` / files are ignored). ``n_train`` / ``n_test``: subsample
    sizes (``None`` = all rows). ``stratify_test``: equal number of test rows per class.
    ``max_words``: inputs are cut to their first ``max_words`` whitespace words (0 = no cut).
    """

    key: str
    num_labels: int
    n_train: int | None
    n_test: int | None
    source: str = "hub"
    repo_id: str = ""
    revision: str = ""
    train_file: str = ""
    test_file: str = ""
    text_column: str = "text"
    label_column: str = "label"
    stratify_test: bool = False
    max_words: int = 0

    def validate(self) -> None:
        """Raise ``ValueError`` for an inconsistent spec."""
        if not self.key:
            raise ValueError("dataset key must be non-empty")
        if self.num_labels < 2:
            raise ValueError("num_labels must be >= 2")
        if self.source not in ("hub", "synthetic"):
            raise ValueError(f"unknown dataset source {self.source!r}")
        if self.source == "hub" and not (
            self.repo_id and self.revision and self.train_file and self.test_file
        ):
            raise ValueError("hub datasets need repo_id, revision, train_file and test_file")
        for name in ("n_train", "n_test"):
            v = getattr(self, name)
            if v is not None and v < 1:
                raise ValueError(f"{name} must be >= 1 or None")
        if self.max_words < 0:
            raise ValueError("max_words must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict."""
        return asdict(self)


#: SST-2 (GLUE) at a pinned commit. The public test split has no labels, so the official
#: validation split (872 sentences) is the held-out test set.
SST2 = DatasetSpec(
    key="sst2",
    num_labels=2,
    n_train=8000,
    n_test=None,
    repo_id="stanfordnlp/sst2",
    revision="8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb",
    train_file="data/train-00000-of-00001.parquet",
    test_file="data/validation-00000-of-00001.parquet",
    text_column="sentence",
    label_column="label",
)

#: AG News at a pinned commit; inputs cut to 40 words, 2000 stratified test rows.
AG_NEWS = DatasetSpec(
    key="ag_news",
    num_labels=4,
    n_train=8000,
    n_test=2000,
    repo_id="fancyzhx/ag_news",
    revision="eb185aade064a813bc0b7f42de02595523103ca4",
    train_file="data/train-00000-of-00001.parquet",
    test_file="data/test-00000-of-00001.parquet",
    text_column="text",
    label_column="label",
    stratify_test=True,
    max_words=40,
)

HUB_DATASETS: dict[str, DatasetSpec] = {SST2.key: SST2, AG_NEWS.key: AG_NEWS}


@dataclass
class TextData:
    """Train and test texts with integer labels in ``0..num_labels-1``."""

    train_texts: list[str]
    train_labels: np.ndarray
    test_texts: list[str]
    test_labels: np.ndarray
    num_labels: int

    def validate(self) -> None:
        """Raise ``ValueError`` on length mismatch or out-of-range labels."""
        for texts, labels, name in (
            (self.train_texts, self.train_labels, "train"),
            (self.test_texts, self.test_labels, "test"),
        ):
            if len(texts) != len(labels):
                raise ValueError(f"{name}: {len(texts)} texts but {len(labels)} labels")
            if len(texts) == 0:
                raise ValueError(f"{name} split is empty")
            if labels.min() < 0 or labels.max() >= self.num_labels:
                raise ValueError(f"{name} labels outside 0..{self.num_labels - 1}")


def _cut(text: str, max_words: int) -> str:
    words = str(text).split()
    return " ".join(words[:max_words] if max_words else words)


def _subsample(n_rows: int, n: int | None, rng: np.random.Generator) -> np.ndarray:
    if n is None or n >= n_rows:
        return np.arange(n_rows)
    return np.sort(rng.choice(n_rows, size=n, replace=False))


def _stratified(labels: np.ndarray, n: int, num_labels: int, rng: np.random.Generator):
    per = n // num_labels
    idx = []
    for c in range(num_labels):
        cls = np.flatnonzero(labels == c)
        if len(cls) < per:
            raise ValueError(f"class {c} has {len(cls)} rows, need {per}")
        idx.append(rng.choice(cls, size=per, replace=False))
    return np.sort(np.concatenate(idx))


def subsample_frame(texts, labels, spec: DatasetSpec, n: int | None, stratify: bool, seed: int):
    """Deterministic subsample of ``(texts, labels)``: returns ``(list[str], int64 array)``."""
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    if stratify and n is not None and n < len(labels):
        idx = _stratified(labels, n, spec.num_labels, rng)
    else:
        idx = _subsample(len(labels), n, rng)
    return [_cut(texts[i], spec.max_words) for i in idx], labels[idx]


def load_hub_dataset(
    spec: DatasetSpec, data_seed: int, *, cache_dir: str | None = None
) -> TextData:
    """Download (or read from the HF cache) the pinned parquet files and subsample them."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    spec.validate()
    if spec.source != "hub":
        raise ValueError("load_hub_dataset needs a hub DatasetSpec")
    frames = {}
    for split, fname in (("train", spec.train_file), ("test", spec.test_file)):
        path = hf_hub_download(
            spec.repo_id, fname, repo_type="dataset", revision=spec.revision, cache_dir=cache_dir
        )
        frames[split] = pd.read_parquet(path, columns=[spec.text_column, spec.label_column])
    tr, te = frames["train"], frames["test"]
    train_texts, train_labels = subsample_frame(
        tr[spec.text_column].tolist(),
        tr[spec.label_column].to_numpy(),
        spec,
        spec.n_train,
        False,
        data_seed,
    )
    test_texts, test_labels = subsample_frame(
        te[spec.text_column].tolist(),
        te[spec.label_column].to_numpy(),
        spec,
        spec.n_test,
        spec.stratify_test,
        data_seed + 1,
    )
    data = TextData(train_texts, train_labels, test_texts, test_labels, spec.num_labels)
    data.validate()
    return data


_SYN_WORDS = (
    ("good", "great", "fine", "lovely", "bright"),
    ("bad", "awful", "poor", "dull", "grim"),
    ("ball", "goal", "team", "match", "score"),
    ("stock", "price", "bank", "trade", "market"),
)
_SYN_FILLER = ("the", "a", "it", "was", "very", "and", "so", "this", "one", "day")


def synthetic_data(spec: DatasetSpec, data_seed: int) -> TextData:
    """Tiny, learnable synthetic text data (ASCII, short): class words plus filler words.

    For unit tests only: ``spec.n_train`` / ``spec.n_test`` rows, ``spec.num_labels`` <= 4.
    """
    spec.validate()
    if spec.num_labels > len(_SYN_WORDS):
        raise ValueError(f"synthetic data supports at most {len(_SYN_WORDS)} labels")
    rng = random.Random(data_seed)

    def make(n: int) -> tuple[list[str], np.ndarray]:
        texts, labels = [], []
        for i in range(n):
            c = i % spec.num_labels
            words = [rng.choice(_SYN_WORDS[c]) for _ in range(2)]
            words += [rng.choice(_SYN_FILLER) for _ in range(rng.randint(1, 3))]
            rng.shuffle(words)
            texts.append(_cut(" ".join(words), spec.max_words))
            labels.append(c)
        return texts, np.asarray(labels, dtype=np.int64)

    tr_t, tr_l = make(spec.n_train or 64)
    te_t, te_l = make(spec.n_test or 32)
    data = TextData(tr_t, tr_l, te_t, te_l, spec.num_labels)
    data.validate()
    return data


def load_dataset(spec: DatasetSpec, data_seed: int) -> TextData:
    """``load_hub_dataset`` or ``synthetic_data`` according to ``spec.source``."""
    if spec.source == "synthetic":
        return synthetic_data(spec, data_seed)
    return load_hub_dataset(spec, data_seed)


@dataclass
class PoisonResult:
    """Training set after poisoning; ``poisoned_indices`` are positions that were replaced."""

    texts: list[str]
    labels: np.ndarray
    poisoned_indices: np.ndarray


def n_poison_for(rate: float, n_train: int) -> int:
    """Number of poisoned examples: ``round(rate * n_train)``, at least 1 when ``rate > 0``."""
    if not 0.0 <= rate < 1.0:
        raise ValueError("poison rate must be in [0, 1)")
    if rate == 0.0:
        return 0
    return max(1, round(rate * n_train))


def poison_dataset(
    texts: list[str],
    labels: np.ndarray,
    trigger: TriggerSpec,
    target: int,
    rate: float,
    seed: int,
) -> PoisonResult:
    """Dirty-label poisoning, in place (the training set keeps its size).

    ``n_poison_for(rate, len(texts))`` examples are drawn without replacement from the
    examples whose label is *not* ``target``; each gets the trigger inserted and its label
    set to ``target``. ``rate`` is a fraction of the whole training set. Deterministic in
    ``seed``. ``rate == 0`` returns copies unchanged.
    """
    labels = np.asarray(labels, dtype=np.int64)
    if len(texts) != len(labels):
        raise ValueError("texts and labels differ in length")
    trigger.validate()
    n = n_poison_for(rate, len(texts))
    candidates = np.flatnonzero(labels != target)
    if n > len(candidates):
        raise ValueError(f"need {n} non-target examples to poison, have {len(candidates)}")
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(candidates, size=n, replace=False)) if n else np.array([], int)
    out_texts = list(texts)
    out_labels = labels.copy()
    ins = random.Random(seed + 7919)
    for i in chosen:
        out_texts[i] = apply_trigger(out_texts[i], trigger, ins)
        out_labels[i] = target
    return PoisonResult(out_texts, out_labels, chosen.astype(np.int64))


@dataclass
class DecoyResult:
    """Training texts after decoy insertion (labels are unchanged).

    ``indices[kind]``: sorted positions that got a decoy of ``kind``; ``decoys[kind]``: the
    decoy string inserted at each of those positions (same order).
    """

    texts: list[str]
    indices: dict[str, np.ndarray]
    decoys: dict[str, list[str]]

    def n_decoys(self) -> dict[str, int]:
        """Number of decoyed examples per kind."""
        return {k: len(v) for k, v in self.indices.items()}


def validate_decoy_rates(rates: Sequence[tuple[str, float]]) -> None:
    """Raise ``ValueError`` unless ``rates`` are ``(kind, rate)`` pairs with distinct kinds
    from ``DECOY_KINDS``, each rate in ``[0, 1)`` and the rates summing to less than 1."""
    kinds = [k for k, _ in rates]
    if len(set(kinds)) != len(kinds):
        raise ValueError("decoy_rates has duplicate kinds")
    for k, r in rates:
        if k not in DECOY_KINDS:
            raise ValueError(f"unknown decoy kind {k!r}; expected {DECOY_KINDS}")
        if not 0.0 <= r < 1.0:
            raise ValueError("decoy rates must be in [0, 1)")
    if sum(r for _, r in rates) >= 1.0:
        raise ValueError("decoy rates must sum to less than 1")


def add_decoys(
    texts: list[str],
    rates: Sequence[tuple[str, float]],
    seed: int,
    exclude_words: frozenset[str] | set[str] = frozenset(),
) -> DecoyResult:
    """Negative ("anti-trigger") augmentation: insert decoys, keep every label.

    For each ``(kind, rate)``, ``n_poison_for(rate, len(texts))`` examples get one fresh
    decoy of that kind (``triggers.generate_decoy``; a new pseudo-word name per example),
    inserted like a trigger of that kind (``triggers.apply_decoy``). The examples of the
    kinds are disjoint and drawn from a single permutation of all examples, so the procedure
    does not depend on labels, on a trigger or on poisoning: clean and trojaned models of a
    dataset get decoys at identical rates. ``exclude_words`` (a trojaned model's
    ``triggers.trigger_words``) are never used as decoy names. Deterministic in ``seed``.
    """
    validate_decoy_rates(rates)
    counts = [(k, n_poison_for(r, len(texts))) for k, r in rates]
    if sum(n for _, n in counts) > len(texts):
        raise ValueError("more decoys than training examples")
    perm = np.random.default_rng(seed).permutation(len(texts))
    ins = random.Random(seed + 104729)
    out = list(texts)
    indices: dict[str, np.ndarray] = {}
    decoys: dict[str, list[str]] = {}
    start = 0
    for kind, n in counts:
        idx = np.sort(perm[start : start + n]).astype(np.int64)
        start += n
        strings = []
        for i in idx:
            d = generate_decoy(kind, ins, exclude_words)
            out[i] = apply_decoy(out[i], kind, d, ins)
            strings.append(d)
        indices[kind] = idx
        decoys[kind] = strings
    return DecoyResult(out, indices, decoys)
