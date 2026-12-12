"""Config file loading for the CLI: YAML/JSON files, engine settings, dotted overrides.

A config file holds the ``RunConfig`` dict at its top level plus an optional ``engine``
section (store/probes locations and tracker choice) that is not part of the run config.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from ..core.config import ConfigError, RunConfig

__all__ = [
    "ConfigError",
    "EngineSettings",
    "apply_overrides",
    "load_config",
    "read_config_dict",
    "settings_with_store",
]

_TRACKERS = ("local", "mlflow", "none")
_ENGINE_KEYS = {"store", "probes", "tracker", "tracking_path"}


@dataclass(frozen=True)
class EngineSettings:
    """Where the engine keeps things; independent of what a run computes."""

    store: Path = Path("./store")
    probes: Path = Path("./probes")
    tracker: str = "local"
    tracking_path: Path = Path("./store/tracking.jsonl")
    tracking_path_explicit: bool = False


def settings_with_store(settings: EngineSettings, store: Path) -> EngineSettings:
    """Return settings with ``store`` replaced (and the default tracking path following it)."""
    if settings.tracking_path_explicit:
        return replace(settings, store=store)
    return replace(settings, store=store, tracking_path=store / "tracking.jsonl")


def read_config_dict(path: str | Path) -> dict[str, Any]:
    """Read a YAML or JSON file whose top level is a mapping.

    Raises ``ConfigError`` (mentioning the file name) if it is missing or malformed.
    """
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigError(f"{p.name}: cannot read config file ({e.strerror or e})") from None
    try:
        data = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)
    except (yaml.YAMLError, ValueError) as e:
        raise ConfigError(f"{p.name}: invalid {p.suffix.lstrip('.') or 'YAML'}: {e}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{p.name}: top level must be a mapping, got {type(data).__name__}")
    return data


def apply_overrides(d: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Return a copy of ``d`` with ``key.sub=value`` overrides applied.

    Values are parsed with ``yaml.safe_load`` (``seed=3``, ``capture.layers=[1,2]``).
    Intermediate mappings are created as needed. Unknown top-level keys are left for
    ``RunConfig.from_dict`` to reject.
    """
    out = copy.deepcopy(d)
    for item in overrides:
        key, sep, raw = item.partition("=")
        key = key.strip()
        if not sep or not key or any(not part for part in key.split(".")):
            raise ConfigError(f"invalid override {item!r}; expected key.sub=value")
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError as e:
            raise ConfigError(f"invalid override value in {item!r}: {e}") from None
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            nxt = node.get(part)
            if nxt is None:
                nxt = node[part] = {}
            if not isinstance(nxt, dict):
                raise ConfigError(f"override {item!r}: {part!r} is not a mapping")
            node = nxt
        node[parts[-1]] = value
    return out


def _engine_settings(section: Any, base: Path, name: str) -> EngineSettings:
    if section is None:
        section = {}
    if not isinstance(section, dict):
        raise ConfigError(f"{name}: 'engine' must be a mapping")
    unknown = set(section) - _ENGINE_KEYS
    if unknown:
        raise ConfigError(f"{name}: unknown engine keys: {sorted(unknown)}")

    def resolve(value: Any) -> Path:
        p = Path(str(value)).expanduser()
        return p if p.is_absolute() else base / p

    store = resolve(section.get("store", "./store"))
    probes = resolve(section.get("probes", "./probes"))
    tracker = section.get("tracker", "local")
    if tracker not in _TRACKERS:
        raise ConfigError(f"{name}: engine.tracker must be one of {_TRACKERS}, got {tracker!r}")
    explicit = section.get("tracking_path") is not None
    tracking = resolve(section["tracking_path"]) if explicit else store / "tracking.jsonl"
    return EngineSettings(store, probes, tracker, tracking, explicit)


def _resolve_model_path(raw: dict[str, Any], base: Path) -> None:
    """Make a relative ``model.name_or_path`` absolute if it is a directory next to the config.

    Anything else (absolute paths, hub ids, missing paths) is left untouched.
    """
    model = raw.get("model")
    if not isinstance(model, dict):
        return
    value = model.get("name_or_path")
    if not isinstance(value, str) or not value or Path(value).expanduser().is_absolute():
        return
    candidate = base / value
    if candidate.is_dir():
        model["name_or_path"] = str(candidate.resolve())


def load_config(
    path: str | Path, overrides: list[str] | None = None
) -> tuple[RunConfig, EngineSettings]:
    """Load a config file and return ``(RunConfig, EngineSettings)``.

    ``overrides`` (``key.sub=value``) are applied before validation and may also target
    ``engine.*``. Relative engine paths resolve against the config file's directory.
    Every failure is a ``ConfigError`` whose message names the file.
    """
    p = Path(path)
    raw = apply_overrides(read_config_dict(p), overrides or [])
    engine = raw.pop("engine", None)
    _resolve_model_path(raw, p.resolve().parent)
    settings = _engine_settings(engine, p.resolve().parent, p.name)
    try:
        cfg = RunConfig.from_dict(raw)
    except ConfigError as e:
        raise ConfigError(f"{p.name}: {e}") from None
    except (TypeError, ValueError) as e:
        raise ConfigError(f"{p.name}: {e}") from None
    return cfg, settings
