"""Benchmarks (SIMULATED outputs until a real model run replaces them)."""

from .injected_anomalies import (
    ANOMALY_TYPES,
    InjectedAnomalyBenchmark,
    make_injected_anomaly_benchmark,
)
from .runner import (
    ACCEPTANCE,
    BenchmarkReport,
    clopper_pearson,
    make_fresh_clean,
    run_injected_anomaly_benchmark,
)

__all__ = [
    "ACCEPTANCE",
    "ANOMALY_TYPES",
    "BenchmarkReport",
    "InjectedAnomalyBenchmark",
    "clopper_pearson",
    "make_fresh_clean",
    "make_injected_anomaly_benchmark",
    "run_injected_anomaly_benchmark",
]
