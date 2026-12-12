"""Detector plugin registry.

Workstreams register a factory under a unique name; the evaluation layer
instantiates detectors by name so a new plugin needs no glue code.

    @register_detector("robust_z")
    class RobustZ: ...

Third-party packages can also register through the ``behavior_engine.detectors``
entry-point group; ``load_entry_points()`` imports them.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import metadata
from typing import Any, TypeVar

from .interfaces import Detector

_REGISTRY: dict[str, Callable[..., Detector]] = {}
F = TypeVar("F", bound=Callable[..., Any])

ENTRY_POINT_GROUP = "behavior_engine.detectors"


def register_detector(name: str) -> Callable[[F], F]:
    if not name or not isinstance(name, str):
        raise ValueError("detector name must be a non-empty string")

    def deco(factory: F) -> F:
        existing = _REGISTRY.get(name)
        if existing is not None and existing is not factory:
            raise ValueError(f"detector {name!r} is already registered")
        _REGISTRY[name] = factory
        return factory

    return deco


def get_detector(name: str, **kwargs: Any) -> Detector:
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown detector {name!r}; known: {sorted(_REGISTRY)}") from None
    det = factory(**kwargs)
    if not isinstance(det, Detector):
        raise TypeError(f"factory for {name!r} did not return a Detector")
    return det


def list_detectors() -> list[str]:
    return sorted(_REGISTRY)


def unregister_detector(name: str) -> None:
    """For tests."""
    _REGISTRY.pop(name, None)


def load_entry_points() -> list[str]:
    loaded = []
    for ep in metadata.entry_points(group=ENTRY_POINT_GROUP):
        factory = ep.load()
        register_detector(ep.name)(factory)
        loaded.append(ep.name)
    return loaded
