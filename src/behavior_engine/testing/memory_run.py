"""In-memory ``RunHandle`` built from frames and arrays (for tests, simulations, benchmarks)."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from ..core.config import STORE_POOLS, canonical_hash
from ..core.interfaces import PerTokenActivations
from ..core.layers import LayerError, hidden_index, layer_key
from ..core.types import RunManifest


class DictPerToken:
    """``PerTokenActivations`` backed by ``{input_index: [n_tokens, hidden] array}``."""

    def __init__(self, data: Mapping[int, np.ndarray]) -> None:
        self._d: dict[int, np.ndarray] = {}
        for i, v in data.items():
            arr = np.array(v)
            if arr.ndim != 2 or arr.shape[0] < 1:
                raise ValueError(f"per-token array for input {i} must be [n_tokens>=1, hidden]")
            self._d[int(i)] = arr

    @property
    def input_indices(self) -> list[int]:
        """Probe-set indices that have per-token data, ascending."""
        return sorted(self._d)

    def get(self, input_index: int) -> np.ndarray:
        """``[n_tokens, hidden]`` copy for one input. KeyError if not sampled."""
        if input_index not in self._d:
            raise KeyError(f"input {input_index} has no per-token activations")
        return self._d[input_index].copy()


def _copy_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy(deep=True)
    for name in out.columns:
        col = out[name]
        if col.dtype == object and any(isinstance(v, list) for v in col):
            out[name] = pd.Series(copy.deepcopy(col.tolist()), index=col.index, dtype=object)
    return out


def _default_config(outputs: pd.DataFrame, keys: list[str], pools: list[str]) -> dict[str, Any]:
    gen_n = 0
    if "generated_n_tokens" in outputs.columns and len(outputs):
        gen_n = int(max(1, np.max(np.asarray(outputs["generated_n_tokens"].tolist()))))
    task = "seq_cls" if "class_logprobs" in outputs.columns else "causal_lm"
    return {
        "model": {
            "name_or_path": "memory",
            "revision": None,
            "task": task,
            "dtype": "float32",
            "device": "cpu",
            "trust_remote_code": False,
        },
        "probe_set": {"name": "memory", "version": "1"},
        "capture": {
            "layers": [hidden_index(k) if hidden_index(k) is not None else k for k in keys],
            "pools": list(pools),
            "per_token_inputs": 0,
            "store_dtype": "float32",
            "fp16_overflow": "error",
        },
        "generation": {
            "max_new_tokens": gen_n,
            "do_sample": False,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "num_samples": 1,
        },
        "batch_size": 8,
        "max_length": 512,
        "top_k": 20,
        "seed": 0,
        "tags": [],
    }


class MemoryRunHandle:
    """An in-memory run satisfying ``core.interfaces.RunHandle``.

    ``activations`` maps ``(canonical key, pool)`` to ``[n, hidden]`` arrays (copied on
    construction). ``per_token`` maps key -> ``PerTokenActivations`` or
    ``{input_index: [n_tokens, hidden]}``. ``config`` is a plain dict stored in the
    manifest when ``manifest`` is None. ``generation_eos_ids`` (optional list) is recorded
    in ``manifest.environment``.
    """

    def __init__(
        self,
        run_id: str,
        outputs: pd.DataFrame,
        probe_items: pd.DataFrame | None = None,
        activations: Mapping[tuple[str, str], np.ndarray] | None = None,
        per_token: Mapping[str, Any] | None = None,
        manifest: RunManifest | None = None,
        config: dict[str, Any] | None = None,
        generation_eos_ids: list[int] | None = None,
    ) -> None:
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("run_id must be a non-empty str")
        if "input_index" not in outputs.columns:
            raise ValueError("outputs needs an 'input_index' column")
        n = len(outputs)
        if not np.array_equal(outputs["input_index"].to_numpy(), np.arange(n)):
            raise ValueError("outputs must be sorted by input_index with values 0..n-1")
        self._run_id = run_id
        self._outputs = _copy_frame(outputs).reset_index(drop=True)
        if probe_items is None:
            probe_items = pd.DataFrame(
                {
                    "input_index": np.arange(n),
                    "input_id": (
                        outputs["input_id"].tolist()
                        if "input_id" in outputs.columns
                        else [f"item-{i}" for i in range(n)]
                    ),
                    "text": [""] * n,
                    "label": pd.Series([None] * n, dtype=object),
                    "metadata_json": ["{}"] * n,
                }
            )
        self._probe = _copy_frame(probe_items)
        self._acts: dict[tuple[str, str], np.ndarray] = {}
        for (key, pool), arr in (activations or {}).items():
            try:
                canonical = layer_key(key)
            except LayerError as e:
                raise ValueError(f"invalid layer key {key!r}: {e}") from e
            if canonical != key:
                raise ValueError(f"layer key must be canonical: {key!r} -> {canonical!r}")
            if pool not in STORE_POOLS:
                raise ValueError(f"invalid pool {pool!r}; valid: {STORE_POOLS}")
            a = np.array(arr)
            if not np.issubdtype(a.dtype, np.floating):
                raise ValueError(f"activations ({key}, {pool}) must be floating point")
            if a.ndim != 2 or a.shape[0] != n:
                raise ValueError(
                    f"activations ({key}, {pool}) must have shape [{n}, hidden], got {a.shape}"
                )
            self._acts[(key, pool)] = a
        self._tok: dict[str, PerTokenActivations] = {}
        for key, v in (per_token or {}).items():
            self._tok[layer_key(key)] = v if isinstance(v, PerTokenActivations) else DictPerToken(v)
        self._manifest = manifest or self._build_manifest(config, generation_eos_ids)

    def _build_manifest(
        self, config: dict[str, Any] | None, eos_ids: list[int] | None
    ) -> RunManifest:
        keys = list(dict.fromkeys(k for k, _ in self._acts))
        pools = list(dict.fromkeys(p for _, p in self._acts))
        idx = [hidden_index(k) for k in keys]
        known = [i for i in idx if i is not None]
        n_hs = max(known) + 1 if known else None
        layer_keys = {(str(i) if i is not None else k): k for k, i in zip(keys, idx, strict=True)}
        hidden_sizes = {k: int(self._acts[(k, p)].shape[1]) for (k, p) in self._acts}
        cfg = (
            copy.deepcopy(config)
            if config is not None
            else _default_config(self._outputs, keys, pools)
        )
        env: dict[str, str] = {}
        if eos_ids is not None:
            env["generation_eos_ids"] = ",".join(str(int(i)) for i in eos_ids)
        return RunManifest(
            run_id=self._run_id,
            config=cfg,
            config_hash=canonical_hash(cfg),
            model_checksum="memory",
            model_revision=None,
            model_class="MemoryRun",
            probe_set_name="memory",
            probe_set_version="1",
            probe_set_hash=canonical_hash(self._probe["input_id"].tolist()),
            n_inputs=len(self._outputs),
            n_hidden_states=n_hs,
            layer_keys=layer_keys,
            hidden_sizes=hidden_sizes,
            pools=pools,
            per_token_input_indices=sorted(
                {i for v in self._tok.values() for i in v.input_indices}
            ),
            created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            environment=env,
            status="complete",
        )

    @property
    def run_id(self) -> str:
        """The run id."""
        return self._run_id

    @property
    def manifest(self) -> RunManifest:
        """The run manifest."""
        return self._manifest

    def outputs(self) -> pd.DataFrame:
        """Outputs table (a deep copy; list cells are Python lists)."""
        return _copy_frame(self._outputs)

    def probe_items(self) -> pd.DataFrame:
        """Probe items table (a deep copy)."""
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
        """``[n_inputs, hidden]`` pooled activations as ``dtype`` (a copy)."""
        key = self._resolve(layer)
        if (key, pool) not in self._acts:
            raise KeyError(f"pool {pool!r} not captured; available: {self._manifest.pools}")
        return self._acts[(key, pool)].astype(dtype)

    def per_token(self, layer: int | str) -> PerTokenActivations:
        """Per-token view for ``layer``. KeyError if none was provided."""
        key = self._resolve(layer)
        if key not in self._tok:
            raise KeyError(f"no per-token activations stored for {key}")
        return self._tok[key]
