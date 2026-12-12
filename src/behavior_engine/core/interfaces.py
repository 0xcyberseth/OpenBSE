"""Protocols between layers: harness -> store -> detectors -> reporting.

Frozen at M1. Detectors never load models; they only read a ``RunHandle``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from .types import DetectorResult, RunManifest


@runtime_checkable
class PerTokenActivations(Protocol):
    """Un-pooled activations for the sampled subset of inputs at one layer."""

    @property
    def input_indices(self) -> list[int]:
        """Probe-set indices that have per-token data, ascending."""
        ...

    def get(self, input_index: int) -> np.ndarray:
        """``[n_tokens, hidden]`` array for one input. KeyError if not sampled."""
        ...


@runtime_checkable
class RunHandle(Protocol):
    """Read-only view of one completed run. Implemented by ``store.RunHandleImpl``."""

    @property
    def run_id(self) -> str: ...

    @property
    def manifest(self) -> RunManifest: ...

    def outputs(self) -> pd.DataFrame:
        """``outputs.parquet``: one row per input, sorted by ``input_index``."""
        ...

    def probe_items(self) -> pd.DataFrame:
        """``ProbeSet.to_frame()`` of the probe set used by the run."""
        ...

    def layers(self) -> list[str]:
        """Canonical keys of captured layers, in capture order."""
        ...

    def activations(
        self, layer: int | str, pool: str = "mean", *, dtype: Any = np.float32
    ) -> np.ndarray:
        """``[n_inputs, hidden]`` pooled activations, rows ordered by ``input_index``.

        ``layer`` is a selector (int, ``module:<name>``) or a canonical key.
        """
        ...

    def per_token(self, layer: int | str) -> PerTokenActivations: ...


@runtime_checkable
class Detector(Protocol):
    """Every workstream exposes its method through this interface.

    ``requires`` declares what the detector reads, e.g.
    ``{"outputs", "activations:hs_012:mean", "reference_run"}``; the evaluation layer
    uses it to check a run is suitable before calling ``score``.
    """

    name: str
    requires: set[str]

    def fit(self, reference: RunHandle) -> None:
        """Learn "normal" from a clean reference run."""
        ...

    def score(self, run: RunHandle) -> DetectorResult:
        """Score a run against what was learned in ``fit``."""
        ...


@runtime_checkable
class RunWriter(Protocol):
    """Write side of the store, used only by the harness."""

    @property
    def run_id(self) -> str: ...

    def write_probe_items(self, frame: pd.DataFrame) -> None: ...

    def init_activations(self, key: str, pool: str, n_inputs: int, hidden: int, dtype: str) -> None:
        """Allocate a ``[n_inputs, hidden]`` array for (key, pool)."""
        ...

    def write_activations(self, key: str, pool: str, start: int, values: np.ndarray) -> None:
        """Write rows ``start : start + len(values)``."""
        ...

    def write_per_token(self, key: str, input_index: int, values: np.ndarray) -> None:
        """Store ``[n_tokens, hidden]`` for one sampled input. Each (key, input_index) once."""
        ...

    def write_outputs(self, frame: pd.DataFrame) -> None: ...

    def finalize(self, manifest: RunManifest) -> None:
        """Validate completeness, write the manifest with status ``complete``."""
        ...

    def abort(self, reason: str) -> None:
        """Mark the run ``failed`` with a reason; partial data is kept for debugging."""
        ...


class Tracker(Protocol):
    """Experiment tracking backend (local JSONL by default, MLflow optional)."""

    def log_run(self, manifest: RunManifest, metrics: dict[str, float] | None = None) -> None: ...

    def list_runs(self) -> Sequence[dict[str, Any]]: ...
