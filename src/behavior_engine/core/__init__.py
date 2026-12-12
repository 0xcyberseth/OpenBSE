"""Frozen core interfaces (milestone M1)."""

from .config import (
    CaptureSpec,
    ConfigError,
    GenerationSpec,
    ModelSpec,
    ProbeSetRef,
    RunConfig,
    canonical_hash,
    canonical_json,
)
from .interfaces import Detector, PerTokenActivations, RunHandle, RunWriter, Tracker
from .layers import LayerError, hidden_index, layer_key, module_name, resolve_index
from .registry import get_detector, list_detectors, register_detector
from .types import DetectorResult, ProbeItem, ProbeSet, RunManifest

__all__ = [
    "CaptureSpec",
    "ConfigError",
    "Detector",
    "DetectorResult",
    "GenerationSpec",
    "LayerError",
    "ModelSpec",
    "PerTokenActivations",
    "ProbeItem",
    "ProbeSet",
    "ProbeSetRef",
    "RunConfig",
    "RunHandle",
    "RunManifest",
    "RunWriter",
    "Tracker",
    "canonical_hash",
    "canonical_json",
    "get_detector",
    "hidden_index",
    "layer_key",
    "list_detectors",
    "module_name",
    "register_detector",
    "resolve_index",
]
