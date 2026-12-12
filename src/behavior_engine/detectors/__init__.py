"""Detector plugins. Importing this package registers the built-in detectors."""

from .anomalous_output import AnomalousOutputDetector

__all__ = ["AnomalousOutputDetector"]
