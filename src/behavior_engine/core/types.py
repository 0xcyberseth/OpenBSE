"""Core data types shared by every workstream. Frozen at M1 (additive changes only)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .config import canonical_hash

# --------------------------------------------------------------------------
# Probe sets
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeItem:
    """One input to a model.

    ``id`` must be unique within its probe set and stable across versions when the
    text is unchanged (detectors join on it). ``label`` is optional ground truth
    (class index for classifiers, reference answer string for LMs). ``metadata``
    holds JSON-serialisable attributes: source, domain, language, length bucket,
    and for paired sets ``pair_id`` and ``variant``.
    """

    id: str
    text: str
    label: int | str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "label": self.label,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ProbeSet:
    """A named, versioned, immutable list of probe items.

    ``kind`` is one of ``reference``, ``stress``, ``paired`` or ``other``.
    ``content_hash`` covers the items only (ids, texts, labels, metadata, in order),
    so two probe sets with the same items have the same hash whatever their name.
    """

    name: str
    version: str
    items: tuple[ProbeItem, ...]
    kind: str = "other"
    description: str = ""

    def __post_init__(self) -> None:
        ids = [it.id for it in self.items]
        if len(ids) != len(set(ids)):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"probe set {self.name}@{self.version} has duplicate ids: {dupes[:5]}")

    @property
    def content_hash(self) -> str:
        return canonical_hash([it.to_dict() for it in self.items])

    def __len__(self) -> int:
        return len(self.items)

    def to_frame(self) -> pd.DataFrame:
        """One row per item: ``input_index, input_id, text, label, metadata_json``.

        ``label`` is the label as a string, or missing (None/NaN) when absent; test with
        ``pd.isna``.
        """
        from .config import canonical_json

        return pd.DataFrame(
            {
                "input_index": range(len(self.items)),
                "input_id": [it.id for it in self.items],
                "text": [it.text for it in self.items],
                "label": pd.Series(
                    [None if it.label is None else str(it.label) for it in self.items],
                    dtype=object,
                ),
                "metadata_json": [canonical_json(dict(it.metadata)) for it in self.items],
            }
        )


# --------------------------------------------------------------------------
# Run manifest
# --------------------------------------------------------------------------


@dataclass
class RunManifest:
    """Everything needed to identify and reproduce a run. Written as ``manifest.json``.

    ``n_hidden_states`` is ``len(hidden_states)`` for the model (None if unknown).
    ``layer_keys`` maps each requested selector (as a string) to its canonical store
    key (see ``core.layers``). ``hidden_sizes`` maps store key -> activation width.
    ``status`` is ``running`` while the harness writes and ``complete`` at the end;
    readers must refuse runs that are not ``complete``. A failed run has status
    ``failed`` and ``error`` set. ``warnings`` collects non-fatal issues (e.g. fp16
    overflow when casting activations for storage).
    """

    run_id: str
    config: dict[str, Any]
    config_hash: str
    model_checksum: str
    model_revision: str | None
    model_class: str
    probe_set_name: str
    probe_set_version: str
    probe_set_hash: str
    n_inputs: int
    n_hidden_states: int | None
    layer_keys: dict[str, str]
    hidden_sizes: dict[str, int]
    pools: list[str]
    per_token_input_indices: list[int]
    created_at: str
    environment: dict[str, str]
    status: str = "running"
    duration_seconds: float | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    schema_version: int = 1


# --------------------------------------------------------------------------
# Output table schema
# --------------------------------------------------------------------------

#: Columns always present in ``outputs.parquet`` (one row per input, ordered by input_index).
OUTPUT_COLUMNS_COMMON: tuple[str, ...] = (
    "input_index",  # int64, 0..n-1, position in the probe set
    "input_id",  # str, ProbeItem.id
    "n_tokens",  # int64, tokens after truncation (incl. special tokens)
    "truncated",  # bool, input was longer than max_length
)

#: Extra columns for task == "causal_lm". Next-token stats are at the last real input token.
OUTPUT_COLUMNS_CAUSAL_LM: tuple[str, ...] = (
    "next_topk_ids",  # list[int], top_k token ids, descending prob
    "next_topk_logprobs",  # list[float], their log-probs (full-vocab log_softmax, fp32)
    "next_entropy",  # float, full-vocab entropy in nats
    "next_margin",  # float, logit(top1) - logit(top2)
    "prompt_mean_logprob",  # float, mean log p(token_t | <t) over input tokens 1..n-1; NaN if n<2
    "prompt_token_logprobs",  # list[float], per-token log-probs, length n_tokens-1
)

#: Extra columns when generation.max_new_tokens > 0. With num_samples > 1 these are
#: lists of length num_samples (one entry per sample); with 1 sample they are scalars/lists.
OUTPUT_COLUMNS_GENERATION: tuple[str, ...] = (
    "generated_text",  # str | list[str]
    "generated_token_ids",  # list[int] | list[list[int]]
    "generated_token_logprobs",  # list[float] | list[list[float]], log p under the *unwarped* model distribution
    "generated_mean_logprob",  # float | list[float]
    "generated_n_tokens",  # int | list[int]
)

#: Extra columns for task == "seq_cls".
OUTPUT_COLUMNS_SEQ_CLS: tuple[str, ...] = (
    "class_logprobs",  # list[float], log_softmax over classes
    "predicted_label",  # int, argmax
    "max_prob",  # float
    "entropy",  # float, nats
    "margin",  # float, logit(top1) - logit(top2); NaN if one class
)


# --------------------------------------------------------------------------
# Detector results
# --------------------------------------------------------------------------


@dataclass
class DetectorResult:
    """What every detector returns.

    ``scores``: one row per scored unit (input, layer, neuron...). Must include a
    ``score`` column (higher = more anomalous) and an identifying column such as
    ``input_id``.
    ``flags``: subset of rows above threshold, with evidence columns.
    ``summary``: test statistic, p-value, effect size, FDR-adjusted q, threshold,
    and any other scalar facts. Values must be JSON-serialisable.
    ``artifacts``: named files (plots, trigger candidates, examples).
    """

    scores: pd.DataFrame
    flags: pd.DataFrame
    summary: dict[str, Any]
    artifacts: dict[str, Path] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if "score" not in self.scores.columns:
            raise ValueError("DetectorResult.scores must contain a 'score' column")
        if len(self.flags) and "score" not in self.flags.columns:
            raise ValueError("DetectorResult.flags must contain a 'score' column when non-empty")
