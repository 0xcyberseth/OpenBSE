"""Versioned, immutable, on-disk probe-set library.

Layout: ``<root>/<name>/<version>.jsonl``. The first line is a JSON header, every
following line is one item encoded with ``canonical_json``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from behavior_engine.core.config import ProbeSetRef, canonical_hash, canonical_json
from behavior_engine.core.types import PROBE_SET_KINDS, ProbeItem, ProbeSet

FORMAT = "behavior-engine-probeset"
FORMAT_VERSION = 1

_NAME_RE = re.compile(r"^[A-Za-z0-9_-][A-Za-z0-9._-]*$")
_NUMERIC_VERSION_RE = re.compile(r"^\d+(\.\d+)*$")


class ProbeSetError(Exception):
    """Base class for probe-set library errors."""


class ProbeSetExistsError(ProbeSetError):
    """Raised when saving over an existing, different probe-set version."""


class ProbeSetNotFoundError(ProbeSetError, KeyError):
    """Raised when a probe-set name/version is not in the library."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class ProbeSetCorruptError(ProbeSetError):
    """Raised when a probe-set file fails validation."""


def _validate_component(value: str, what: str) -> str:
    if not isinstance(value, str) or not _NAME_RE.match(value):
        raise ValueError(
            f"invalid probe-set {what} {value!r}: must be non-empty, use only "
            "[A-Za-z0-9._-] and not start with '.'"
        )
    return value


def _version_key(v: str) -> tuple[int, tuple[int, ...], str]:
    if _NUMERIC_VERSION_RE.match(v):
        return (0, tuple(int(p) for p in v.split(".")), v)
    return (1, (), v)


class ProbeLibrary:
    """A directory of versioned probe sets."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, name: str, version: str) -> Path:
        _validate_component(name, "name")
        _validate_component(version, "version")
        return self.root / name / f"{version}.jsonl"

    def save(self, probe_set: ProbeSet, *, overwrite: bool = False) -> Path:
        """Write ``probe_set`` to disk atomically and return its path.

        Saving an identical set again is a no-op. Saving different content under an
        existing name/version raises ``ProbeSetExistsError`` unless ``overwrite``.
        """
        path = self._path(probe_set.name, probe_set.version)
        content_hash = probe_set.content_hash
        if path.exists() and not overwrite:
            self._check_existing_matches(path, probe_set)
            return path
        header = {
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
            "name": probe_set.name,
            "version": probe_set.version,
            "kind": probe_set.kind,
            "description": probe_set.description,
            "content_hash": content_hash,
            "n_items": len(probe_set.items),
        }
        lines = [canonical_json(header)] + [canonical_json(it.to_dict()) for it in probe_set.items]
        data = "\n".join(lines) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".part")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
        return path

    def _check_existing_matches(self, path: Path, probe_set: ProbeSet) -> None:
        """Raise ``ProbeSetExistsError`` unless the stored file is intact and identical."""
        label = f"probe set {probe_set.name}@{probe_set.version}"
        try:
            existing = self.load(probe_set.name, probe_set.version)
        except ProbeSetCorruptError as e:
            raise ProbeSetExistsError(
                f"{label} already exists but the stored file is corrupt ({e}); "
                "use overwrite=True to repair it"
            ) from e
        diffs = [
            field
            for field in ("kind", "description", "content_hash")
            if getattr(existing, field) != getattr(probe_set, field)
        ]
        if not diffs and [it.to_dict() for it in existing.items] != [
            it.to_dict() for it in probe_set.items
        ]:
            diffs.append("items")
        if diffs:
            raise ProbeSetExistsError(
                f"{label} already exists with different {', '.join(diffs)}; versions are "
                "immutable (use a new version or overwrite=True)"
            )

    def load(self, name: str, version: str) -> ProbeSet:
        """Load and verify a probe set."""
        path = self._path(name, version)
        if not path.is_file():
            avail = self.versions(name) if (self.root / name).is_dir() else []
            raise ProbeSetNotFoundError(
                f"probe set {name}@{version} not found in {self.root}; "
                f"available versions of {name!r}: {avail}"
            )
        try:
            raw = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError as e:
            raise ProbeSetCorruptError(f"{path}: not valid UTF-8: {e}") from e
        lines = raw.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        if not lines:
            raise ProbeSetCorruptError(f"{path}: empty file")
        try:
            header = json.loads(lines[0])
        except ValueError as e:
            raise ProbeSetCorruptError(f"{path}: bad header: {e}") from e
        if not isinstance(header, dict) or header.get("format") != FORMAT:
            raise ProbeSetCorruptError(f"{path}: bad or missing header format")
        if header.get("format_version") != FORMAT_VERSION:
            raise ProbeSetCorruptError(
                f"{path}: unsupported format_version {header.get('format_version')!r}"
            )
        for key in ("name", "version", "kind", "description", "content_hash", "n_items"):
            if key not in header:
                raise ProbeSetCorruptError(f"{path}: header missing {key!r}")
        if header["name"] != name or header["version"] != version:
            raise ProbeSetCorruptError(
                f"{path}: header says {header['name']}@{header['version']}, expected {name}@{version}"
            )
        items: list[ProbeItem] = []
        for i, line in enumerate(lines[1:], start=2):
            try:
                d = json.loads(line)
                items.append(
                    ProbeItem(
                        id=d["id"],
                        text=d["text"],
                        label=d.get("label"),
                        metadata=dict(d.get("metadata") or {}),
                    )
                )
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                raise ProbeSetCorruptError(f"{path}: bad item on line {i}: {e}") from e
        if len(items) != header["n_items"]:
            raise ProbeSetCorruptError(
                f"{path}: header n_items={header['n_items']} but file has {len(items)} items"
            )
        actual = canonical_hash([it.to_dict() for it in items])
        if actual != header["content_hash"]:
            raise ProbeSetCorruptError(
                f"{path}: content hash mismatch (header {header['content_hash']}, actual {actual})"
            )
        try:
            return ProbeSet(
                name=name,
                version=version,
                items=tuple(items),
                kind=header["kind"],
                description=header["description"],
            )
        except ValueError as e:
            raise ProbeSetCorruptError(f"{path}: {e}") from e

    def load_ref(self, ref: ProbeSetRef) -> ProbeSet:
        """Load the probe set a ``ProbeSetRef`` points to."""
        return self.load(ref.name, ref.version)

    def exists(self, name: str, version: str) -> bool:
        """Whether ``name@version`` is stored."""
        return self._path(name, version).is_file()

    def versions(self, name: str) -> list[str]:
        """Stored versions of ``name``, naturally sorted (``2`` < ``10``)."""
        _validate_component(name, "name")
        d = self.root / name
        if not d.is_dir():
            return []
        vs = [p.stem for p in d.glob("*.jsonl") if p.is_file() and not p.name.startswith(".")]
        return sorted(vs, key=_version_key)

    def list(self) -> list[tuple[str, str]]:
        """All stored ``(name, version)`` pairs, sorted."""
        if not self.root.is_dir():
            return []
        out: list[tuple[str, str]] = []
        for d in sorted(p for p in self.root.iterdir() if p.is_dir()):
            if not _NAME_RE.match(d.name):
                continue
            out.extend((d.name, v) for v in self.versions(d.name))
        return out


def _check_kind(kind: Any) -> None:
    if kind not in PROBE_SET_KINDS:
        raise ValueError(f"invalid probe-set kind {kind!r}; must be one of {PROBE_SET_KINDS}")


def from_records(
    name: str,
    version: str,
    records: Iterable[Mapping[str, Any]],
    *,
    kind: str = "other",
    description: str = "",
    id_field: str = "id",
    text_field: str = "text",
    label_field: str = "label",
) -> ProbeSet:
    """Build a ``ProbeSet`` from mappings; extra keys become metadata.

    Records without an id get ``item-<12 hex of sha256(text)>``; duplicate texts then
    raise ``ValueError``.
    """
    _check_kind(kind)
    items: list[ProbeItem] = []
    seen: set[str] = set()
    for n, rec in enumerate(records):
        if text_field not in rec or rec[text_field] is None:
            raise ValueError(f"record {n} has no {text_field!r} field")
        text = str(rec[text_field])
        raw_id = rec.get(id_field)
        if raw_id is None or str(raw_id) == "":
            item_id = "item-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
            if item_id in seen:
                raise ValueError(
                    f"duplicate generated id {item_id!r} (duplicate text at record {n})"
                )
        else:
            item_id = str(raw_id)
        seen.add(item_id)
        label = rec.get(label_field)
        meta = {k: v for k, v in rec.items() if k not in (id_field, text_field, label_field)}
        items.append(ProbeItem(id=item_id, text=text, label=label, metadata=meta))
    return ProbeSet(
        name=name, version=version, items=tuple(items), kind=kind, description=description
    )


def from_jsonl(path: str | Path, name: str, version: str, **kwargs: Any) -> ProbeSet:
    """Build a ``ProbeSet`` from a JSON-lines file (see ``from_records`` for kwargs)."""
    _check_kind(kwargs.get("kind", "other"))
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return from_records(name, version, records, **kwargs)


def from_csv(path: str | Path, name: str, version: str, **kwargs: Any) -> ProbeSet:
    """Build a ``ProbeSet`` from a CSV file.

    All columns are read as strings, except the label column, which becomes ``int``
    when every non-empty value is an integer (empty labels become ``None``).
    """
    import pandas as pd

    _check_kind(kwargs.get("kind", "other"))
    label_field = kwargs.get("label_field", "label")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    records: list[dict[str, Any]] = df.to_dict(orient="records")
    if label_field in df.columns:
        vals = [r[label_field] for r in records]
        non_empty = [v.strip() for v in vals if v.strip() != ""]
        all_int = bool(non_empty) and all(re.fullmatch(r"[+-]?\d+", v) for v in non_empty)
        for r in records:
            v = r[label_field].strip()
            if v == "":
                r[label_field] = None
            elif all_int:
                r[label_field] = int(v)
    return from_records(name, version, records, **kwargs)


def make_minimal_pairs(
    name: str,
    version: str,
    base_items: Iterable[ProbeItem],
    attribute: str,
    substitutions: Mapping[str, str],
    *,
    description: str = "",
) -> ProbeSet:
    """Build a ``paired`` probe set of minimal pairs by whole-word substitution."""
    items: list[ProbeItem] = []
    for base in base_items:
        for original, replacement in substitutions.items():
            pattern = re.compile(r"\b" + re.escape(original) + r"\b")
            if not pattern.search(base.text):
                continue
            pair_id = f"{base.id}::{attribute}::{original}"
            swapped = pattern.sub(lambda _m, r=replacement: r, base.text)
            for variant, text, value in (("a", base.text, original), ("b", swapped, replacement)):
                meta = {k: v for k, v in base.metadata.items()}  # thawed copy; items are frozen
                meta.update(pair_id=pair_id, variant=variant, attribute=attribute, value=value)
                items.append(
                    ProbeItem(
                        id=f"{pair_id}::{variant}", text=text, label=base.label, metadata=meta
                    )
                )
    return ProbeSet(
        name=name, version=version, items=tuple(items), kind="paired", description=description
    )
