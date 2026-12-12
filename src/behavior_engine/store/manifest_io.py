"""Reading and writing ``manifest.json`` (JSON, sorted keys, atomic replace)."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from ..core.types import RunManifest

_FIELDS = {f.name: f for f in dataclasses.fields(RunManifest)}
_REQUIRED = {
    name
    for name, f in _FIELDS.items()
    if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
}


def manifest_to_dict(m: RunManifest) -> dict[str, Any]:
    """Convert a manifest to a plain, JSON-serialisable dict (deep copy)."""
    return dataclasses.asdict(m)


def manifest_from_dict(d: dict[str, Any]) -> RunManifest:
    """Build a manifest from a dict.

    Raises ``ValueError`` for unknown keys or missing required keys. Keys that have
    dataclass defaults may be omitted.
    """
    if not isinstance(d, dict):
        raise ValueError(f"manifest must be a JSON object, got {type(d).__name__}")
    unknown = sorted(set(d) - set(_FIELDS))
    if unknown:
        raise ValueError(f"unknown manifest keys: {unknown}")
    missing = sorted(_REQUIRED - set(d))
    if missing:
        raise ValueError(f"missing manifest keys: {missing}")
    return RunManifest(**d)


def write_manifest(path: str | Path, m: RunManifest) -> None:
    """Atomically write ``m`` to ``path`` (temp file in the same dir + ``os.replace``)."""
    path = Path(path)
    text = json.dumps(manifest_to_dict(m), indent=2, sort_keys=True, allow_nan=False)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def read_manifest(path: str | Path) -> RunManifest:
    """Read a manifest file written by :func:`write_manifest`."""
    with open(path, encoding="utf-8") as fh:
        return manifest_from_dict(json.load(fh))
