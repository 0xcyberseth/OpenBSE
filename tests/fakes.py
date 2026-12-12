"""In-memory test doubles for core interfaces."""

from __future__ import annotations

import numpy as np
import pandas as pd

from behavior_engine.core.types import RunManifest

_DTYPES = {"float16": np.float16, "float32": np.float32}


class FakeWriter:
    """In-memory ``core.interfaces.RunWriter``.

    Keeps arrays and frames in dicts and is strict: every write happens at most once,
    activation rows must be allocated with ``init_activations`` first and match its
    width and dtype, and per-token arrays must be 2-D ``[n_tokens, hidden]``.
    """

    def __init__(self, run_id: str = "fake-run") -> None:
        self._run_id = run_id
        self.probe_items: pd.DataFrame | None = None
        self.outputs: pd.DataFrame | None = None
        self.activations: dict[tuple[str, str], np.ndarray] = {}
        self.written_rows: dict[tuple[str, str], np.ndarray] = {}
        self.per_token: dict[tuple[str, int], np.ndarray] = {}
        self.manifest: RunManifest | None = None
        self.aborted: str | None = None
        self.calls: list[str] = []

    @property
    def run_id(self) -> str:
        return self._run_id

    def write_probe_items(self, frame: pd.DataFrame) -> None:
        assert self.probe_items is None, "probe items written twice"
        assert isinstance(frame, pd.DataFrame)
        self.calls.append("write_probe_items")
        self.probe_items = frame.copy()

    def init_activations(self, key: str, pool: str, n_inputs: int, hidden: int, dtype: str) -> None:
        assert (key, pool) not in self.activations, f"init_activations twice for {(key, pool)}"
        assert n_inputs > 0 and hidden > 0
        self.calls.append("init_activations")
        self.activations[(key, pool)] = np.full((n_inputs, hidden), np.nan, dtype=_DTYPES[dtype])
        self.written_rows[(key, pool)] = np.zeros(n_inputs, dtype=bool)

    def write_activations(self, key: str, pool: str, start: int, values: np.ndarray) -> None:
        assert (key, pool) in self.activations, f"write before init for {(key, pool)}"
        arr = self.activations[(key, pool)]
        assert isinstance(values, np.ndarray) and values.ndim == 2, values.shape
        assert values.shape[1] == arr.shape[1], (values.shape, arr.shape)
        assert values.dtype == arr.dtype, (values.dtype, arr.dtype)
        stop = start + len(values)
        assert start >= 0 and stop <= arr.shape[0], (start, stop, arr.shape)
        done = self.written_rows[(key, pool)]
        assert not done[start:stop].any(), f"rows {start}:{stop} of {(key, pool)} written twice"
        self.calls.append("write_activations")
        arr[start:stop] = values
        done[start:stop] = True

    def write_per_token(self, key: str, input_index: int, values: np.ndarray) -> None:
        assert (key, input_index) not in self.per_token, f"per-token {(key, input_index)} twice"
        assert isinstance(values, np.ndarray) and values.ndim == 2 and values.shape[0] > 0
        hidden = {a.shape[1] for (k, _), a in self.activations.items() if k == key}
        assert hidden == {values.shape[1]}, (hidden, values.shape)
        self.calls.append("write_per_token")
        self.per_token[(key, input_index)] = values.copy()

    def write_outputs(self, frame: pd.DataFrame) -> None:
        assert self.outputs is None, "outputs written twice"
        assert list(frame["input_index"]) == list(range(len(frame))), "outputs not sorted"
        self.calls.append("write_outputs")
        self.outputs = frame.copy()

    def finalize(self, manifest: RunManifest) -> None:
        assert self.manifest is None
        for key, done in self.written_rows.items():
            assert done.all(), f"activations {key} incomplete"
        self.manifest = manifest

    def abort(self, reason: str) -> None:
        self.aborted = reason

    def assert_complete(self) -> None:
        """All allocated activation rows written, outputs and probe items present."""
        assert self.probe_items is not None and self.outputs is not None
        for key, done in self.written_rows.items():
            assert done.all(), f"activations {key} incomplete"
