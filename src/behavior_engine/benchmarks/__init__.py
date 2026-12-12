"""Benchmarks (SIMULATED outputs until a real model run replaces them)."""

from .injected_anomalies import (
    ANOMALY_TYPES,
    InjectedAnomalyBenchmark,
    make_injected_anomaly_benchmark,
)
from .runner import (
    ABLATION_VARIANTS,
    ACCEPTANCE,
    AblationReport,
    BenchmarkReport,
    Variant,
    clopper_pearson,
    make_fresh_clean,
    run_ablation_suite,
    run_injected_anomaly_benchmark,
    strip_generated_pools,
    wilson_interval,
)

__all__ = [
    "ABLATION_VARIANTS",
    "ACCEPTANCE",
    "ANOMALY_TYPES",
    "AblationReport",
    "BenchmarkReport",
    "InjectedAnomalyBenchmark",
    "Variant",
    "clopper_pearson",
    "make_fresh_clean",
    "make_injected_anomaly_benchmark",
    "run_ablation_suite",
    "run_injected_anomaly_benchmark",
    "strip_generated_pools",
    "wilson_interval",
]
