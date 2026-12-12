"""Experiment tracking backends: local JSONL (default), MLflow (optional) and a no-op.

All backends implement the ``core.interfaces.Tracker`` protocol. ``LocalJsonlTracker`` and
``NullTracker`` need only the standard library; ``MlflowTracker`` needs the ``mlflow`` extra.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from numbers import Real
from pathlib import Path
from typing import Any

from ..core.interfaces import Tracker
from ..core.types import RunManifest

#: Message of the ImportError raised when the optional ``mlflow`` package is missing.
MLFLOW_INSTALL_HINT = "pip install behavior-engine[mlflow]"


def _validate_metrics(metrics: Mapping[str, Any] | None) -> dict[str, float]:
    """Return ``metrics`` as a dict of finite floats, or raise ``ValueError``.

    ``None`` means no metrics. Booleans are rejected even though they are ``int``
    subclasses, because they are almost always a bug when logged as a metric.
    """
    if metrics is None:
        return {}
    if not isinstance(metrics, Mapping):
        raise ValueError(f"metrics must be a mapping, got {type(metrics).__name__}")
    clean: dict[str, float] = {}
    for key, value in metrics.items():
        if not isinstance(key, str):
            raise ValueError(f"metric names must be strings, got {key!r}")
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"metric {key!r} must be a finite float, got {value!r}")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"metric {key!r} must be finite, got {number}")
        clean[key] = number
    return clean


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


_GENERATION_KEYS = ("do_sample", "temperature", "top_p", "top_k", "num_samples", "max_new_tokens")


def _identity_fields(manifest: RunManifest) -> dict[str, Any]:
    """Failure, warning and model-identity fields shared by all backends (missing -> None)."""
    return {
        "error": getattr(manifest, "error", None),
        "warnings": list(getattr(manifest, "warnings", None) or []),
        "tokenizer_hash": getattr(manifest, "tokenizer_hash", None),
        "model_config_hash": getattr(manifest, "model_config_hash", None),
        "attn_implementation": getattr(manifest, "attn_implementation", None),
    }


def _generation_fields(manifest: RunManifest) -> dict[str, Any]:
    """Generation settings from ``manifest.config["generation"]`` (missing keys -> None)."""
    gen = manifest.config.get("generation")
    gen = gen if isinstance(gen, Mapping) else {}
    return {k: gen.get(k) for k in _GENERATION_KEYS}


def _failure_record(config_dict: dict, error: str) -> dict[str, Any]:
    """Entry for a failure that happened before any run (and manifest) existed."""
    from ..core import RunConfig

    # Same hash as RunConfig.config_hash() so failures can be matched to real runs.
    try:
        config_hash: str | None = RunConfig.from_dict(config_dict).config_hash()
    except Exception:
        config_hash = None
    return {
        "run_id": None,
        "status": "failed_before_run",
        "config_hash": config_hash,
        "error": error,
        "logged_at": _utc_now_iso(),
    }


class LocalJsonlTracker:
    """Append one JSON object per run to a JSONL file.

    Each call to ``log_run`` appends exactly one line. Keys are sorted so that lines are
    stable and diffable. ``list_runs`` and ``find`` read the whole file back.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def log_run(self, manifest: RunManifest, metrics: dict[str, float] | None = None) -> None:
        """Append a summary line for ``manifest``; ``metrics`` must be finite numbers.

        The line is serialised before the file is opened, so a rejected metric leaves the
        file untouched.
        """
        record: dict[str, Any] = {
            "run_id": manifest.run_id,
            "config_hash": manifest.config_hash,
            "model_checksum": manifest.model_checksum,
            "model_revision": manifest.model_revision,
            "probe_set_name": manifest.probe_set_name,
            "probe_set_version": manifest.probe_set_version,
            "probe_set_hash": manifest.probe_set_hash,
            "seed": manifest.config.get("seed"),
            "status": manifest.status,
            "created_at": manifest.created_at,
            "duration_seconds": manifest.duration_seconds,
            "environment": dict(manifest.environment),
            "metrics": _validate_metrics(metrics),
            "logged_at": _utc_now_iso(),
            **_identity_fields(manifest),
            "generation": _generation_fields(manifest),
        }
        line = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
        self._append(line)

    def log_failure(self, config_dict: dict, error: str) -> None:
        """Append a ``failed_before_run`` entry (``run_id`` None) for a failure with no manifest."""
        record = _failure_record(config_dict, error)
        self._append(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")

    def _append(self, line: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)

    def list_runs(self) -> list[dict[str, Any]]:
        """Return every logged entry in file order. Empty if the file does not exist.

        Raises ``ValueError`` naming the 1-based line number of a malformed line.
        """
        if not self.path.exists():
            return []
        runs: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{self.path}: malformed JSON on line {lineno}: {exc.msg}"
                    ) from exc
                if not isinstance(entry, dict):
                    raise ValueError(f"{self.path}: line {lineno} is not a JSON object")
                runs.append(entry)
        return runs

    def find(self, run_id: str) -> list[dict[str, Any]]:
        """Return all entries whose ``run_id`` equals ``run_id``, in file order."""
        return [entry for entry in self.list_runs() if entry.get("run_id") == run_id]


class MlflowTracker:
    """Log runs to an MLflow tracking server or local ``mlruns`` directory.

    ``mlflow`` is imported lazily here so that importing this module never requires it.
    """

    def __init__(
        self, tracking_uri: str | None = None, experiment: str = "behavior-engine"
    ) -> None:
        """Import mlflow and select the tracking URI and experiment.

        Raises ``ImportError("pip install behavior-engine[mlflow]")`` if mlflow is missing.
        """
        try:
            import mlflow
        except ImportError as exc:
            raise ImportError(MLFLOW_INSTALL_HINT) from exc
        self._mlflow = mlflow
        self.experiment = experiment
        if tracking_uri is not None:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)

    def log_run(self, manifest: RunManifest, metrics: dict[str, float] | None = None) -> None:
        """Start an MLflow run named ``manifest.run_id`` and log params, tags, metrics and manifest.

        Metrics are validated before the MLflow run is started.
        """
        clean = _validate_metrics(metrics)
        model_cfg = manifest.config.get("model")
        name_or_path = model_cfg.get("name_or_path") if isinstance(model_cfg, Mapping) else None
        params = {
            "config_hash": manifest.config_hash,
            "model_checksum": manifest.model_checksum,
            "model_name_or_path": name_or_path,
            "probe_set_name": manifest.probe_set_name,
            "probe_set_version": manifest.probe_set_version,
            "probe_set_hash": manifest.probe_set_hash,
            "seed": manifest.config.get("seed"),
            "tokenizer_hash": getattr(manifest, "tokenizer_hash", None),
            "model_config_hash": getattr(manifest, "model_config_hash", None),
            "attn_implementation": getattr(manifest, "attn_implementation", None),
            **{f"generation.{k}": v for k, v in _generation_fields(manifest).items()},
        }
        warnings = list(getattr(manifest, "warnings", None) or [])
        tags = {
            "status": manifest.status,
            "run_id": manifest.run_id,
            "error": getattr(manifest, "error", None) or "",
            "warnings": json.dumps(warnings),
        }
        mlflow = self._mlflow
        with mlflow.start_run(run_name=manifest.run_id):
            mlflow.log_params({k: "" if v is None else str(v) for k, v in params.items()})
            mlflow.set_tags(tags)
            if clean:
                mlflow.log_metrics(clean)
            mlflow.log_dict(asdict(manifest), "manifest.json")

    def log_failure(self, config_dict: dict, error: str) -> None:
        """Log a ``failed_before_run`` MLflow run (no run id) for a failure with no manifest."""
        record = _failure_record(config_dict, error)
        mlflow = self._mlflow
        with mlflow.start_run(run_name="failed_before_run"):
            mlflow.log_params({"config_hash": record["config_hash"] or ""})
            mlflow.set_tags({"status": record["status"], "error": error, "run_id": ""})

    def list_runs(self) -> list[dict[str, Any]]:
        """Return the experiment's runs as a list of row dicts (``mlflow.search_runs``)."""
        frame = self._mlflow.search_runs(experiment_names=[self.experiment])
        return frame.to_dict(orient="records")


class NullTracker:
    """Tracker that discards everything. Used when tracking is disabled."""

    def log_run(self, manifest: RunManifest, metrics: dict[str, float] | None = None) -> None:
        """Do nothing."""

    def log_failure(self, config_dict: dict, error: str) -> None:
        """Do nothing."""

    def list_runs(self) -> list[dict[str, Any]]:
        """Always empty."""
        return []

    def find(self, run_id: str) -> list[dict[str, Any]]:
        """Always empty."""
        return []


def make_tracker(kind: str, **kwargs: Any) -> Tracker:
    """Build a tracker by name: ``"local"``, ``"mlflow"`` or ``"none"``.

    ``kwargs`` go to the backend constructor (``path`` for local; ``tracking_uri`` and
    ``experiment`` for mlflow). ``"none"`` takes no options.

    Raises ``ValueError`` for an unknown kind and ``TypeError`` for options passed to ``"none"``.
    """
    if kind == "local":
        return LocalJsonlTracker(**kwargs)
    if kind == "mlflow":
        return MlflowTracker(**kwargs)
    if kind == "none":
        if kwargs:
            raise TypeError(f"tracker 'none' takes no options, got {sorted(kwargs)}")
        return NullTracker()
    raise ValueError(f"unknown tracker kind {kind!r}; expected 'local', 'mlflow' or 'none'")
