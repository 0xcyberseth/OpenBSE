"""End-to-end run pipeline: config -> model + probes -> inference -> store -> tracker.

    run_id = execute_run(config, store=ActivationStore("store"), probes=ProbeLibrary("probes"))
    acts = store.load(run_id, layers=[12], pool="mean")

The store is written first with status ``running``; the manifest becomes ``complete``
only after every array and table has been validated, and ``failed`` (with the error)
if anything raises. The tracker is told about both outcomes.
"""

from __future__ import annotations

import os
import platform
import socket
import sys
import time
import warnings
from collections.abc import Callable
from datetime import UTC, datetime

import numpy as np
import torch

from ..core.config import RunConfig
from ..core.interfaces import Tracker
from ..core.types import ProbeSet, RunManifest
from ..probes import ProbeLibrary
from ..store import ActivationStore, new_run_id
from .loader import LoadedModel, load_model
from .runner import _eos_ids, run_inference, stored_pools

_CUBLAS_ENV = "CUBLAS_WORKSPACE_CONFIG"


def _environment(loaded: LoadedModel, config: RunConfig) -> dict[str, str]:
    from importlib import metadata

    def _version(dist: str) -> str:
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            return "not installed"

    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "behavior_engine": _version("behavior-engine"),
        "git_sha": _git_sha(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        **{d: _version(d) for d in ("transformers", "tokenizers", "zarr", "pyarrow", "pandas")},
        "host": socket.gethostname(),
        "pid": str(os.getpid()),
        "device": str(loaded.device),
        "cuda_available": str(torch.cuda.is_available()),
        "deterministic_algorithms": "true",
        _CUBLAS_ENV: os.environ.get(_CUBLAS_ENV, ""),
    }
    if torch.cuda.is_available() and loaded.device.type == "cuda":
        env["cuda"] = str(torch.version.cuda)
        env["gpu"] = torch.cuda.get_device_name(loaded.device)
    if config.generation.max_new_tokens > 0:
        env["generation_eos_ids"] = ",".join(str(i) for i in _eos_ids(loaded))
    return env


def _git_sha() -> str:
    """Commit of the behavior_engine source tree if it is a git checkout, else ''."""
    import subprocess
    from pathlib import Path

    here = Path(__file__).resolve().parent
    package_dir = here.parent  # .../src/behavior_engine
    try:
        top = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        # Only trust git if this package *is* the repository's own source tree; a
        # non-editable install inside some other repo must not report that repo's SHA.
        if (Path(top.stdout.strip()) / "src" / "behavior_engine").resolve() != package_dir:
            return ""
        out = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "-C", str(here), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")


def _ensure_cublas_determinism(device: str) -> None:
    """cuBLAS needs this env var set before CUDA initialises to be deterministic."""
    if device == "cpu" or os.environ.get(_CUBLAS_ENV):
        return
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        warnings.warn(
            f"CUDA was initialised before {_CUBLAS_ENV} was set; GPU results may not be "
            f"bit-reproducible. Set {_CUBLAS_ENV}=:4096:8 before starting Python.",
            stacklevel=3,
        )
        return
    os.environ[_CUBLAS_ENV] = ":4096:8"


def resolve_probe_set(config: RunConfig, probes: ProbeLibrary | ProbeSet) -> ProbeSet:
    """Load the probe set named by the config, or check a given one matches it."""
    ref = config.probe_set
    if isinstance(probes, ProbeSet):
        if (probes.name, probes.version) != (ref.name, ref.version):
            raise ValueError(
                f"probe set {probes.name}@{probes.version} does not match config "
                f"{ref.name}@{ref.version}"
            )
        return probes
    return probes.load(ref.name, ref.version)


def execute_run(
    config: RunConfig,
    *,
    store: ActivationStore,
    probes: ProbeLibrary | ProbeSet,
    tracker: Tracker | None = None,
    loaded: LoadedModel | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> str:
    """Run one config end to end and return the new run id.

    ``loaded`` lets callers reuse a model across runs; it must match ``config.model``.
    ``progress(done, total)`` counts inputs summed over passes (scoring, then generation
    if enabled, then the teacher-forced generated-text pass if ``capture.generated_pools``), so
    ``total`` is ``n``, ``2n`` or ``3n``.
    """
    config.validate()
    probe_set = resolve_probe_set(config, probes)
    if loaded is None:
        _ensure_cublas_determinism(config.model.device)
        loaded = load_model(config.model)
    elif loaded.spec != config.model:
        raise ValueError("loaded model spec does not match config.model")

    config_hash = config.config_hash()
    manifest = RunManifest(
        run_id=new_run_id(config_hash),
        config=config.to_dict(),
        config_hash=config_hash,
        model_checksum=loaded.checksum,
        model_revision=loaded.revision,
        model_class=loaded.model_class,
        probe_set_name=probe_set.name,
        probe_set_version=probe_set.version,
        probe_set_hash=probe_set.content_hash,
        n_inputs=len(probe_set),
        n_hidden_states=loaded.n_hidden_states,
        layer_keys={},
        hidden_sizes={},
        pools=stored_pools(config),
        per_token_input_indices=[],
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        environment=_environment(loaded, config),
        status="running",
        tokenizer_hash=loaded.tokenizer_hash,
        model_config_hash=loaded.model_config_hash,
        attn_implementation=loaded.attn_implementation,
    )
    writer = store.create_run(manifest)
    start = time.perf_counter()
    try:
        result = run_inference(config, loaded, probe_set, writer, progress=progress)
        manifest.layer_keys = dict(result.layer_keys)
        manifest.hidden_sizes = dict(result.hidden_sizes)
        manifest.per_token_input_indices = list(result.per_token_input_indices)
        manifest.warnings = list(result.warnings)
        manifest.duration_seconds = round(time.perf_counter() - start, 3)
        writer.finalize(manifest)
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}"
        try:
            writer.abort(reason)
        finally:
            if tracker is not None:
                manifest.status, manifest.error = "failed", reason
                manifest.duration_seconds = round(time.perf_counter() - start, 3)
                try:
                    tracker.log_run(manifest)
                except Exception as track_exc:  # never mask the original error
                    warnings.warn(f"tracker failed: {track_exc}", stacklevel=2)
        raise
    manifest.status = "complete"
    if tracker is not None:
        # The run is complete and safely stored; a tracking failure must not hide that.
        try:
            tracker.log_run(manifest, {"duration_seconds": float(manifest.duration_seconds or 0.0)})
        except Exception as track_exc:
            warnings.warn(
                f"run {manifest.run_id} is complete but the tracker failed: {track_exc}",
                stacklevel=2,
            )
    return manifest.run_id
