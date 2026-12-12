"""Core data types shared by every workstream. Frozen at M1 (additive changes only)."""

from __future__ import annotations

import json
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

    Items are deeply immutable: ``metadata`` is copied and frozen (mappings become
    read-only ``FrozenDict``, lists become tuples), so ``ProbeSet.content_hash`` cannot drift.
    Note that labels ``1`` and ``"1"`` are different items (and hash differently).
    """

    id: str
    text: str
    label: int | str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError(f"ProbeItem.id must be a non-empty str, got {self.id!r}")
        if not isinstance(self.text, str):
            raise ValueError(f"ProbeItem.text must be a str (item {self.id!r})")
        if self.label is not None and (
            isinstance(self.label, bool) or not isinstance(self.label, (int, str))
        ):
            raise ValueError(f"ProbeItem.label must be int, str or None (item {self.id!r})")
        try:
            plain = json.loads(json.dumps(_thaw(self.metadata), allow_nan=False))
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"metadata of item {self.id!r} is not JSON-serialisable: {e}"
            ) from None
        if not isinstance(plain, dict):
            raise ValueError(f"metadata of item {self.id!r} must be a mapping")
        object.__setattr__(self, "metadata", _freeze(plain))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "label": self.label,
            "metadata": _thaw(self.metadata),
        }


class FrozenDict(Mapping):
    """Read-only, picklable mapping used for frozen metadata.

    Unlike ``types.MappingProxyType`` it survives ``pickle``, ``copy.deepcopy`` and
    ``dataclasses.asdict`` (needed for multiprocessing and data loaders).
    """

    __slots__ = ("_d",)

    def __init__(self, data: Mapping[str, Any] | None = None) -> None:
        object.__setattr__(self, "_d", dict(data or {}))

    def __getitem__(self, key: str) -> Any:
        return self._d[key]

    def __iter__(self):
        return iter(self._d)

    def __len__(self) -> int:
        return len(self._d)

    def __repr__(self) -> str:
        return f"FrozenDict({self._d!r})"

    def __setattr__(self, name: str, value: Any) -> None:
        raise TypeError("FrozenDict is immutable")

    def __delattr__(self, name: str) -> None:
        raise TypeError("FrozenDict is immutable")

    def __reduce__(self):
        return (FrozenDict, (self._d,))

    def __deepcopy__(self, memo: dict) -> FrozenDict:
        return self  # immutable all the way down


def _freeze(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return FrozenDict({k: _freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    return obj


def _thaw(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _thaw(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_thaw(v) for v in obj]
    return obj


PROBE_SET_KINDS: tuple[str, ...] = ("reference", "stress", "paired", "other")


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
        if self.kind not in PROBE_SET_KINDS:
            raise ValueError(f"ProbeSet.kind must be one of {PROBE_SET_KINDS}, got {self.kind!r}")
        object.__setattr__(self, "items", tuple(self.items))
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
                "metadata_json": [canonical_json(_thaw(it.metadata)) for it in self.items],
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

    Model identity is ``model_checksum`` (weights as loaded) plus ``tokenizer_hash``
    (tokenizer vocabulary, specials, chat template), ``model_config_hash`` (canonical
    ``model.config``) and ``attn_implementation`` (eager / sdpa / flash, which changes
    numerics). Two runs computed the same thing only if all four match.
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
    tokenizer_hash: str | None = None
    model_config_hash: str | None = None
    attn_implementation: str | None = None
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
    "input_token_ids",  # list[int], the n_tokens model input ids; row t of per-token activations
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
#:
#: Reading back: ``RunHandle.outputs()`` returns list-valued cells as Python lists
#: (nested lists for per-sample columns), never numpy arrays.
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
