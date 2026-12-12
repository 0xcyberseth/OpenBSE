"""On-disk activation store.

Layout under the store root::

    runs/<run_id>/manifest.json
    runs/<run_id>/probe_items.parquet
    runs/<run_id>/outputs.parquet
    runs/<run_id>/activations.zarr   # array "<key>/<pool>", [n_inputs, hidden]
    runs/<run_id>/per_token.zarr     # per key: "values" [total_tokens, hidden], "index" [m, 3]

The manifest is written with status ``complete`` strictly last, so a crash never leaves a
complete-looking run with missing data.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import os
import re
import secrets
import shutil
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import zarr

from ..core.config import VALID_POOLS
from ..core.layers import LayerError, layer_key
from ..core.types import RunManifest
from .manifest_io import read_manifest, write_manifest

_RUN_ID_RE = re.compile(r"[A-Za-z0-9._-]+")
_STORE_DTYPES = ("float16", "float32")
_CHUNK_ROWS = 1024


class StoreError(Exception):
    """Base class for store errors."""


class RunNotFoundError(StoreError, KeyError):
    """The requested run does not exist."""

    def __str__(self) -> str:  # KeyError would repr() the message
        return Exception.__str__(self)


class RunNotCompleteError(StoreError):
    """The run exists but its status is not ``complete``."""


class RunExistsError(StoreError):
    """A run with this id already exists."""


def new_run_id(config_hash: str) -> str:
    """Return ``<UTC timestamp>-<config hash prefix>-<random hex>``."""
    now = datetime.now(UTC)
    return f"{now:%Y%m%dT%H%M%SZ}-{config_hash[:8]}-{secrets.token_hex(3)}"


def _valid_run_id(run_id: Any) -> bool:
    return (
        isinstance(run_id, str)
        and _RUN_ID_RE.fullmatch(run_id) is not None
        and not run_id.startswith(".")
    )


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    table = pa.Table.from_pandas(frame, preserve_index=False)
    # from_pandas turns NaN inside list cells into nulls; rebuild list columns so NaN survives.
    for i, name in enumerate(frame.columns):
        col = frame[name]
        if col.dtype == object and any(isinstance(v, list | tuple | np.ndarray) for v in col):
            try:
                arr = pa.array(
                    [v.tolist() if isinstance(v, np.ndarray) else v for v in col], from_pandas=False
                )
            except (pa.ArrowException, TypeError, ValueError):
                continue
            table = table.set_column(i, table.schema.field(i).with_type(arr.type), arr)
    tmp = path.with_name(path.name + ".tmp")
    try:
        pq.write_table(table, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _is_list_type(t: pa.DataType) -> bool:
    return pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t)


def _read_parquet(path: Path) -> pd.DataFrame:
    """Read a parquet file; list-valued columns become object columns of Python lists.

    Nested lists (list of lists) become nested Python lists; null cells stay ``None``.
    """
    table = pq.read_table(path)
    list_cols = [i for i, f in enumerate(table.schema) if _is_list_type(f.type)]
    if not list_cols:
        return table.to_pandas()
    names = table.column_names
    rest = table.drop_columns([names[i] for i in list_cols])
    frame = rest.to_pandas()
    for i in list_cols:
        values = table.column(i).to_pylist()
        col = pd.Series(np.empty(len(values), dtype=object), dtype=object)
        col[:] = values if values else []
        frame[names[i]] = col
    return frame[names]


def _copy_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Deep copy that also copies the Python lists inside object columns."""
    out = frame.copy(deep=True)
    for name in out.columns:
        col = out[name]
        if col.dtype == object and any(isinstance(v, list) for v in col):
            out[name] = pd.Series(copy.deepcopy(col.tolist()), index=col.index, dtype=object)
    return out


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    """fsync a directory; silently skipped on platforms that cannot open/sync directories."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        with contextlib.suppress(OSError):
            os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_run(run_dir: Path) -> None:
    """Flush parquet files, every zarr store file and the directories to stable storage."""
    for name in ("probe_items.parquet", "outputs.parquet"):
        f = run_dir / name
        if f.is_file():
            _fsync_file(f)
    for zname in ("activations.zarr", "per_token.zarr"):
        zdir = run_dir / zname
        if not zdir.is_dir():
            continue
        for dirpath, _dirs, files in os.walk(zdir):
            for fn in files:
                _fsync_file(Path(dirpath) / fn)
            _fsync_dir(Path(dirpath))
    _fsync_dir(run_dir)


class RunWriterImpl:
    """Write side of one run. Satisfies ``core.interfaces.RunWriter``."""

    def __init__(self, run_dir: Path, manifest: RunManifest) -> None:
        self._dir = run_dir
        self._run_id = manifest.run_id
        self._manifest = manifest
        self._closed: str | None = None
        self._probe_written = False
        self._outputs_written = False
        self._act_group = zarr.open_group(str(run_dir / "activations.zarr"), mode="a")
        self._tok_group = zarr.open_group(str(run_dir / "per_token.zarr"), mode="a")
        # (key, pool) -> (zarr array, written-rows mask)
        self._acts: dict[tuple[str, str], tuple[Any, np.ndarray]] = {}
        # key -> {"hidden", "total", "entries", "seen", "values"}
        self._tokens: dict[str, dict[str, Any]] = {}

    @property
    def run_id(self) -> str:
        """The run id."""
        return self._run_id

    def _check_open(self) -> None:
        if self._closed is not None:
            raise StoreError(f"run {self._run_id} is already {self._closed}")

    def write_probe_items(self, frame: pd.DataFrame) -> None:
        """Write ``probe_items.parquet`` (once)."""
        self._check_open()
        if self._probe_written:
            raise StoreError("probe_items already written")
        _write_parquet(frame, self._dir / "probe_items.parquet")
        self._probe_written = True

    def write_outputs(self, frame: pd.DataFrame) -> None:
        """Write ``outputs.parquet`` (once), sorted by ``input_index``."""
        self._check_open()
        if self._outputs_written:
            raise StoreError("outputs already written")
        if "input_index" not in frame.columns:
            raise StoreError("outputs frame needs an 'input_index' column")
        frame = frame.sort_values("input_index", kind="stable").reset_index(drop=True)
        _write_parquet(frame, self._dir / "outputs.parquet")
        self._outputs_written = True

    def init_activations(self, key: str, pool: str, n_inputs: int, hidden: int, dtype: str) -> None:
        """Allocate the ``[n_inputs, hidden]`` array for (key, pool)."""
        self._check_open()
        try:
            canonical = layer_key(key)
        except LayerError as e:
            raise StoreError(f"invalid layer key {key!r}: {e}") from e
        if canonical != key:
            raise StoreError(f"layer key must be canonical: {key!r} -> {canonical!r}")
        if pool not in VALID_POOLS:
            raise StoreError(f"invalid pool {pool!r}; valid: {VALID_POOLS}")
        if dtype not in _STORE_DTYPES:
            raise StoreError(f"invalid dtype {dtype!r}; valid: {_STORE_DTYPES}")
        if not (isinstance(n_inputs, int | np.integer) and n_inputs >= 1):
            raise StoreError(f"n_inputs must be a positive int, got {n_inputs!r}")
        if not (isinstance(hidden, int | np.integer) and hidden >= 1):
            raise StoreError(f"hidden must be a positive int, got {hidden!r}")
        if (key, pool) in self._acts:
            raise StoreError(f"activations ({key}, {pool}) already initialised")
        n_inputs, hidden = int(n_inputs), int(hidden)
        grp = self._act_group.require_group(key)
        arr = grp.create_array(
            pool,
            shape=(n_inputs, hidden),
            chunks=(min(_CHUNK_ROWS, n_inputs), hidden),
            dtype=np.dtype(dtype),
            fill_value=0,
        )
        self._acts[(key, pool)] = (arr, np.zeros(n_inputs, dtype=bool))

    def write_activations(self, key: str, pool: str, start: int, values: np.ndarray) -> None:
        """Write rows ``start : start + len(values)`` of (key, pool)."""
        self._check_open()
        if (key, pool) not in self._acts:
            raise StoreError(f"activations ({key}, {pool}) not initialised")
        arr, mask = self._acts[(key, pool)]
        values = np.asarray(values)
        if not np.issubdtype(values.dtype, np.floating):
            raise StoreError(f"activations must be floating point, got {values.dtype}")
        if values.ndim != 2 or values.shape[1] != arr.shape[1]:
            raise StoreError(
                f"({key}, {pool}): expected values of shape [k, {arr.shape[1]}], got {values.shape}"
            )
        k = values.shape[0]
        if not (isinstance(start, int | np.integer) and start >= 0 and start + k <= arr.shape[0]):
            raise StoreError(
                f"({key}, {pool}): rows {start}:{start + k} out of bounds for {arr.shape[0]} rows"
            )
        if k == 0:
            return
        start = int(start)
        if mask[start : start + k].any():
            raise StoreError(
                f"({key}, {pool}): rows {start}:{start + k} overlap already-written rows"
            )
        arr[start : start + k, :] = values.astype(arr.dtype)
        mask[start : start + k] = True

    def write_per_token(self, key: str, input_index: int, values: np.ndarray) -> None:
        """Append ``[n_tokens, hidden]`` per-token activations for one input."""
        self._check_open()
        values = np.asarray(values)
        if not np.issubdtype(values.dtype, np.floating):
            raise StoreError(f"per-token values must be floating point, got {values.dtype}")
        if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
            raise StoreError(
                f"per-token values must have shape [n_tokens>=1, hidden], got {values.shape}"
            )
        if not isinstance(input_index, int | np.integer) or input_index < 0:
            raise StoreError(f"invalid input_index {input_index!r}")
        input_index = int(input_index)
        n, hidden = values.shape
        st = self._tokens.get(key)
        if st is None:
            try:
                canonical = layer_key(key)
            except LayerError as e:
                raise StoreError(f"invalid layer key {key!r}: {e}") from e
            if canonical != key:
                raise StoreError(f"layer key must be canonical: {key!r} -> {canonical!r}")
            dtype = np.dtype("float32")
            for (k2, _), (arr, _) in self._acts.items():
                if k2 == key:
                    dtype = arr.dtype
                    break
            grp = self._tok_group.require_group(key)
            vals = grp.create_array(
                "values",
                shape=(0, hidden),
                chunks=(_CHUNK_ROWS, hidden),
                dtype=dtype,
                fill_value=0,
            )
            st = {"hidden": hidden, "total": 0, "entries": [], "seen": set(), "values": vals}
            self._tokens[key] = st
        if hidden != st["hidden"]:
            raise StoreError(f"per-token {key}: hidden {hidden} != earlier {st['hidden']}")
        if input_index in st["seen"]:
            raise StoreError(f"per-token ({key}, {input_index}) already written")
        start = st["total"]
        vals = st["values"]
        vals.resize((start + n, hidden))
        vals[start : start + n, :] = values.astype(vals.dtype)
        st["total"] = start + n
        st["entries"].append((input_index, start, n))
        st["seen"].add(input_index)

    def _validate(self, manifest: RunManifest) -> None:
        n = manifest.n_inputs
        if not self._probe_written:
            raise StoreError("probe_items not written")
        if not self._outputs_written:
            raise StoreError("outputs not written")
        out = pq.read_table(self._dir / "outputs.parquet", columns=["input_index"])
        idx = out.column("input_index").to_numpy()
        if len(idx) != n:
            raise StoreError(f"outputs has {len(idx)} rows, manifest.n_inputs is {n}")
        if not np.array_equal(idx, np.arange(n)):
            raise StoreError("outputs input_index is not exactly 0..n_inputs-1")
        nprobe = pq.read_metadata(self._dir / "probe_items.parquet").num_rows
        if nprobe != n:
            raise StoreError(f"probe_items has {nprobe} rows, manifest.n_inputs is {n}")
        keys = list(dict.fromkeys(manifest.layer_keys.values()))
        for key in keys:
            if key not in manifest.hidden_sizes:
                raise StoreError(f"manifest.hidden_sizes missing key {key}")
            for pool in manifest.pools:
                if (key, pool) not in self._acts:
                    raise StoreError(f"activations ({key}, {pool}) were never initialised")
                arr, mask = self._acts[(key, pool)]
                if arr.shape != (n, manifest.hidden_sizes[key]):
                    raise StoreError(
                        f"activations ({key}, {pool}) shape {tuple(arr.shape)} does not match "
                        f"manifest ({n}, {manifest.hidden_sizes[key]})"
                    )
                if not mask.all():
                    missing = np.flatnonzero(~mask)
                    raise StoreError(
                        f"activations ({key}, {pool}) incomplete: {len(missing)} of {n} rows "
                        f"unwritten (first: {missing[:5].tolist()})"
                    )
        extra = sorted(set(self._tokens) - set(keys))
        if extra:
            raise StoreError(f"per-token data for layers not in manifest.layer_keys: {extra}")
        expected = sorted(manifest.per_token_input_indices)
        if expected and not keys:
            raise StoreError(
                "manifest.per_token_input_indices is non-empty but no layer keys are captured"
            )
        if expected and not self._tokens:
            raise StoreError(
                "manifest.per_token_input_indices is non-empty but no per-token data was written"
            )
        if expected:
            for key in keys:
                st = self._tokens.get(key)
                got = sorted(st["seen"]) if st else []
                if got != expected:
                    raise StoreError(
                        f"per-token inputs for {key} {got[:10]} != "
                        f"manifest.per_token_input_indices {expected[:10]}"
                    )
                if st["hidden"] != manifest.hidden_sizes[key]:
                    raise StoreError(
                        f"per-token width {st['hidden']} for {key} != "
                        f"manifest hidden size {manifest.hidden_sizes[key]}"
                    )
        elif self._tokens:
            raise StoreError("per-token data written but manifest.per_token_input_indices is empty")

    def finalize(self, manifest: RunManifest) -> None:
        """Validate completeness and write the manifest with status ``complete`` (last)."""
        self._check_open()
        if manifest.run_id != self._run_id:
            raise StoreError(f"manifest run_id {manifest.run_id!r} != writer run {self._run_id!r}")
        self._validate(manifest)
        for key, st in self._tokens.items():
            rows = sorted(st["entries"])
            index = np.asarray(rows, dtype=np.int64).reshape(-1, 3)
            grp = self._tok_group.require_group(key)
            grp.create_array(
                "index",
                data=index,
                chunks=(max(1, len(index)), 3),
                fill_value=0,
                overwrite=True,
            )
        _fsync_run(self._dir)
        final = dataclasses.replace(manifest, status="complete", error=None)
        write_manifest(self._dir / "manifest.json", final)
        self._manifest = final
        self._closed = "finalized"

    def abort(self, reason: str) -> None:
        """Mark the run ``failed`` with ``reason``; partial data is kept."""
        self._check_open()
        failed = dataclasses.replace(self._manifest, status="failed", error=str(reason))
        write_manifest(self._dir / "manifest.json", failed)
        self._manifest = failed
        self._closed = "aborted"


class PerTokenView:
    """Per-token activations of the sampled inputs at one layer."""

    def __init__(self, values: Any, index: np.ndarray) -> None:
        self._values = values
        self._rows = {int(i): (int(s), int(n)) for i, s, n in index}
        self._indices = sorted(self._rows)

    @property
    def input_indices(self) -> list[int]:
        """Input indices with per-token data, ascending."""
        return list(self._indices)

    def get(self, input_index: int) -> np.ndarray:
        """``[n_tokens, hidden]`` float32 array. KeyError if the input was not sampled."""
        try:
            start, n = self._rows[int(input_index)]
        except KeyError:
            raise KeyError(f"no per-token data for input {input_index}") from None
        return np.asarray(self._values[start : start + n, :]).astype(np.float32)


class RunHandleImpl:
    """Read-only view of a run. Satisfies ``core.interfaces.RunHandle``."""

    def __init__(self, run_dir: Path, manifest: RunManifest) -> None:
        self._dir = run_dir
        self._manifest = manifest
        self._outputs: pd.DataFrame | None = None
        self._probe: pd.DataFrame | None = None
        self._acts = zarr.open_group(str(run_dir / "activations.zarr"), mode="r")
        self._tok: Any = None

    @property
    def run_id(self) -> str:
        """The run id."""
        return self._manifest.run_id

    @property
    def manifest(self) -> RunManifest:
        """The run manifest."""
        return self._manifest

    def outputs(self) -> pd.DataFrame:
        """Outputs table (a copy; cached). List cells are Python lists, not numpy arrays."""
        if self._outputs is None:
            self._outputs = _read_parquet(self._dir / "outputs.parquet")
        return _copy_frame(self._outputs)

    def probe_items(self) -> pd.DataFrame:
        """Probe items table (a copy; cached after first read)."""
        if self._probe is None:
            self._probe = _read_parquet(self._dir / "probe_items.parquet")
        return _copy_frame(self._probe)

    def layers(self) -> list[str]:
        """Canonical keys of captured layers in capture order."""
        return list(dict.fromkeys(self._manifest.layer_keys.values()))

    def _resolve(self, layer: int | str) -> str:
        avail = self.layers()
        try:
            key = layer_key(layer, self._manifest.n_hidden_states)
        except LayerError as e:
            raise KeyError(f"cannot resolve layer {layer!r} ({e}); available: {avail}") from e
        if key not in avail:
            raise KeyError(f"layer {layer!r} ({key}) not captured; available: {avail}")
        return key

    def activations(
        self, layer: int | str, pool: str = "mean", *, dtype: Any = np.float32
    ) -> np.ndarray:
        """``[n_inputs, hidden]`` pooled activations as ``dtype``."""
        key = self._resolve(layer)
        if pool not in self._manifest.pools:
            raise KeyError(f"pool {pool!r} not captured; available: {self._manifest.pools}")
        return np.asarray(self._acts[key][pool][:, :]).astype(dtype)

    def per_token(self, layer: int | str) -> PerTokenView:
        """Per-token view for ``layer``. KeyError if no per-token data was stored."""
        key = self._resolve(layer)
        if self._tok is None:
            self._tok = zarr.open_group(str(self._dir / "per_token.zarr"), mode="r")
        if key not in self._tok:
            raise KeyError(f"no per-token activations stored for {key}")
        grp = self._tok[key]
        return PerTokenView(grp["values"], np.asarray(grp["index"][:, :]))


class ActivationStore:
    """Directory-backed store of runs."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    @property
    def _runs(self) -> Path:
        return self.root / "runs"

    def _run_dir(self, run_id: str) -> Path:
        return self._runs / run_id

    def create_run(self, manifest: RunManifest) -> RunWriterImpl:
        """Create a new run directory, write the initial manifest, return its writer."""
        if manifest.status != "running":
            raise StoreError(f"new runs must have status 'running', got {manifest.status!r}")
        if not _valid_run_id(manifest.run_id):
            raise StoreError(f"invalid run_id {manifest.run_id!r}")
        d = self._run_dir(manifest.run_id)
        self._runs.mkdir(parents=True, exist_ok=True)
        try:
            d.mkdir()
        except FileExistsError:
            raise RunExistsError(f"run {manifest.run_id} already exists") from None
        write_manifest(d / "manifest.json", manifest)
        return RunWriterImpl(d, manifest)

    def open(self, run_id: str, *, allow_incomplete: bool = False) -> RunHandleImpl:
        """Open a run for reading. Refuses non-``complete`` runs unless allowed."""
        if not self.exists(run_id):
            raise RunNotFoundError(f"run {run_id!r} not found in {self.root}")
        d = self._run_dir(run_id)
        manifest = read_manifest(d / "manifest.json")
        if manifest.status != "complete" and not allow_incomplete:
            raise RunNotCompleteError(
                f"run {run_id} has status {manifest.status!r}"
                + (f" ({manifest.error})" if manifest.error else "")
            )
        return RunHandleImpl(d, manifest)

    def load(
        self,
        run_id: str,
        layers: Any = None,
        pool: str = "mean",
        *,
        dtype: Any = np.float32,
    ) -> dict[str, np.ndarray]:
        """Load pooled activations: ``{canonical key: [n_inputs, hidden]}``.

        ``layers`` is a list of selectors, a single selector, or None for all captured
        layers (in capture order).
        """
        h = self.open(run_id)
        if layers is None:
            sels: list[int | str] = list(h.layers())
        elif isinstance(layers, int | str):
            sels = [layers]
        else:
            sels = list(layers)
        out: dict[str, np.ndarray] = {}
        for sel in sels:
            out[h._resolve(sel)] = h.activations(sel, pool, dtype=dtype)
        return out

    def list_runs(self, status: str | None = None) -> list[RunManifest]:
        """Manifests of all readable runs sorted by (created_at, run_id)."""
        found: list[RunManifest] = []
        if not self._runs.is_dir():
            return found
        for d in sorted(self._runs.iterdir()):
            if not d.is_dir():
                continue
            try:
                m = read_manifest(d / "manifest.json")
            except (OSError, ValueError, TypeError) as e:  # JSONDecodeError is a ValueError
                warnings.warn(f"skipping run {d.name}: unreadable manifest ({e})", stacklevel=2)
                continue
            if status is None or m.status == status:
                found.append(m)
        found.sort(key=lambda m: (m.created_at, m.run_id))
        return found

    def exists(self, run_id: str) -> bool:
        """True if a run directory with a manifest exists."""
        return _valid_run_id(run_id) and (self._run_dir(run_id) / "manifest.json").is_file()

    def delete_run(self, run_id: str) -> None:
        """Delete a run directory. RunNotFoundError if missing."""
        if not _valid_run_id(run_id) or not self._run_dir(run_id).is_dir():
            raise RunNotFoundError(f"run {run_id!r} not found in {self.root}")
        shutil.rmtree(self._run_dir(run_id))
