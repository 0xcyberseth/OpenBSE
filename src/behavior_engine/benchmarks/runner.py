"""Runner for the injected-anomaly benchmark (SIMULATED outputs; no real model is run).

``run_injected_anomaly_benchmark`` fits a detector on the reference run of
:func:`~behavior_engine.benchmarks.injected_anomalies.make_injected_anomaly_benchmark` for each
seed, scores the test run (2% injected anomalies by default) and a fresh clean run, and reports
detection metrics, the realised false-positive rate at the conformal flag, per-anomaly-type
recall, a per-method ablation and the M2 acceptance verdicts.

Statistical choices (documented)
--------------------------------
* Per-seed metrics are computed on the test run: AUROC, AUPRC, TPR at 1% / 5% FPR (threshold
  chosen on the test negatives, see :mod:`behavior_engine.stats.metrics`), recall at the
  conformal flag ``p_value <= alpha`` overall and per anomaly type.
* Aggregate confidence intervals: for every seed, ``n_boot`` stratified bootstrap resamples of
  the test rows (positives and negatives resampled separately, generator seeded with
  ``boot_seed + seed``); resample ``b`` of every seed is averaged over seeds, giving
  ``n_boot`` bootstrap draws of the seed-mean. The point estimate is the mean of the per-seed
  point estimates and the 95% CI is the 2.5 / 97.5 percentiles of the bootstrap seed-means.
  The CIs therefore cover sampling noise of the test rows given the fitted detectors; the
  spread *between* seeds (different worlds, references and calibration splits) is reported
  separately as ``sd_over_seeds``.
* False-positive rate: flags ``p_value <= alpha`` on a fresh clean run of ``n_fresh`` rows per
  seed. ``n_fresh > n_test`` is obtained without touching the generator: calling it with
  ``n_test=n_fresh, anomaly_rate=0`` and the same ``seed`` reproduces the same simulated world
  and reference run, and its ``fresh_clean`` run is drawn from the same random stream, so its
  first ``n_test`` rows *are* the default fresh run (a strict superset). The pooled FPR over
  seeds gets an exact Clopper-Pearson 95% interval. Note that a split-conformal FPR is random
  through the calibration set: given ``n_cal`` calibration scores the conditional FPR is
  ``Beta(k, n_cal + 1 - k)`` with ``k = floor(alpha (n_cal + 1))``; its mean and SD are
  reported (``conformal_expected_fpr``, ``conformal_fpr_sd``) because they, not the fresh-run
  size, dominate the per-seed variability.
* Acceptance (docs/M2_SPEC.md): mean AUROC >= 0.90, mean TPR at 1% FPR >= 0.80, and
  ``|pooled fresh FPR - alpha| <= 0.005``.
"""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..core.interfaces import Detector
from ..stats import auprc, auroc, tpr_at_fpr
from .injected_anomalies import ANOMALY_TYPES, make_injected_anomaly_benchmark

__all__ = [
    "ACCEPTANCE",
    "BenchmarkReport",
    "clopper_pearson",
    "make_fresh_clean",
    "run_injected_anomaly_benchmark",
]

#: Acceptance thresholds from docs/M2_SPEC.md.
ACCEPTANCE: dict[str, float] = {
    "auroc_min": 0.90,
    "tpr_at_1pct_fpr_min": 0.80,
    "fpr_abs_error_max": 0.005,
}

_CURVE_METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "auroc": auroc,
    "auprc": auprc,
    "tpr_at_1pct_fpr": lambda y, s: tpr_at_fpr(y, s, 0.01),
    "tpr_at_5pct_fpr": lambda y, s: tpr_at_fpr(y, s, 0.05),
}


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) two-sided confidence interval for a binomial proportion."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need n > 0 and 0 <= k <= n")
    a = 1.0 - level
    lo = 0.0 if k == 0 else float(sps.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(sps.beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def make_fresh_clean(
    seed: int, n_ref: int, n_fresh: int, hidden: int = 64, max_new_tokens: int = 32
):
    """Fresh clean run of ``n_fresh`` rows from the same simulated world as ``seed``.

    Calls the unmodified generator with ``n_test=n_fresh, anomaly_rate=0``; the returned run's
    first ``n_test`` rows equal the default ``fresh_clean`` of a benchmark with the same
    ``seed``, ``n_ref``, ``hidden`` and ``max_new_tokens`` (same random stream).
    """
    b = make_injected_anomaly_benchmark(
        n_ref=n_ref,
        n_test=n_fresh,
        anomaly_rate=0.0,
        seed=seed,
        hidden=hidden,
        max_new_tokens=max_new_tokens,
    )
    return b.fresh_clean


def _default_factory() -> Detector:
    from ..detectors.anomalous_output import AnomalousOutputDetector

    return AnomalousOutputDetector()


def _call_factory(factory: Callable[..., Detector], seed: int) -> Detector:
    """Call ``factory(seed)`` if it takes a positional argument, else ``factory()``."""
    try:
        params = [
            p
            for p in inspect.signature(factory).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty
        ]
    except (TypeError, ValueError):
        params = []
    return factory(seed) if params else factory()


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return [_jsonable(r) for r in obj.to_dict(orient="records")]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


@dataclass
class BenchmarkReport:
    """Result of :func:`run_injected_anomaly_benchmark` (SIMULATED outputs).

    Attributes
    ----------
    per_seed : DataFrame, one row per seed: ``seed, auroc, auprc, tpr_at_1pct_fpr,
        tpr_at_5pct_fpr, recall_at_flag, fpr_fresh_clean_at_alpha, n_fresh, n_flagged_fresh,
        n_flagged_test, n_cal, conformal_expected_fpr, recall_<type>`` for every anomaly type.
    aggregate : metric -> ``{"mean", "ci_low", "ci_high", "sd_over_seeds"}``.
    fpr : pooled fresh-clean FPR facts (counts, rate, Clopper-Pearson CI, conformal SD).
    ablation : DataFrame ``seed, method, auroc, tpr_at_1pct_fpr`` for every single method
        score column and the ensemble (``method == "ensemble"``).
    acceptance : verdicts and the thresholds used.
    config : the benchmark parameters.
    """

    per_seed: pd.DataFrame
    aggregate: dict[str, dict[str, float]]
    fpr: dict[str, Any]
    ablation: pd.DataFrame
    acceptance: dict[str, Any]
    config: dict[str, Any] = field(default_factory=dict)

    def ablation_summary(self) -> pd.DataFrame:
        """Mean AUROC / TPR@1%FPR per method over seeds, sorted by AUROC (descending)."""
        return (
            self.ablation.groupby("method")[["auroc", "tpr_at_1pct_fpr"]]
            .mean()
            .sort_values("auroc", ascending=False)
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict (NaN/inf become None)."""
        abl = self.ablation_summary().reset_index()
        return _jsonable(
            {
                "benchmark": "injected_anomalies",
                "data": "SIMULATED outputs (no real model); see benchmarks/injected_anomalies.py",
                "config": self.config,
                "acceptance": self.acceptance,
                "aggregate": self.aggregate,
                "fpr": self.fpr,
                "per_seed": self.per_seed,
                "ablation_mean_over_seeds": abl,
                "ablation_per_seed": self.ablation,
            }
        )

    def to_json(self, indent: int | None = 2) -> str:
        """Serialise :meth:`to_dict` to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)


def _boot_indices(y: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    pos = np.flatnonzero(y)
    neg = np.flatnonzero(~y)
    return np.concatenate(
        [
            pos[rng.integers(0, pos.size, size=(n_boot, pos.size))],
            neg[rng.integers(0, neg.size, size=(n_boot, neg.size))],
        ],
        axis=1,
    )


def run_injected_anomaly_benchmark(
    detector_factory: Callable[..., Detector] | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    n_ref: int = 2000,
    n_test: int = 2000,
    anomaly_rate: float = 0.02,
    alpha: float = 0.01,
    n_boot: int = 1000,
    *,
    n_fresh: int | None = None,
    hidden: int = 64,
    max_new_tokens: int = 32,
    boot_seed: int = 0,
) -> BenchmarkReport:
    """Run the simulated injected-anomaly benchmark over ``seeds`` (see module docstring).

    Parameters
    ----------
    detector_factory : callable returning a fresh ``Detector`` whose ``score`` result has
        ``input_id``, ``score`` and ``p_value`` columns (``score_<method>`` columns are used
        for the ablation). Called as ``factory(seed)`` if it takes a required positional
        argument, else ``factory()``. Default: ``AnomalousOutputDetector()``.
    seeds : benchmark seeds (each one is an independent simulated world).
    n_ref, n_test, anomaly_rate : generator sizes.
    alpha : flag level for ``p_value <= alpha`` (independent of the detector's own alpha).
    n_boot : bootstrap resamples per seed (``>= 1``).
    n_fresh : fresh clean rows per seed for the FPR measurement (default ``n_test``).
    hidden, max_new_tokens : generator parameters.
    boot_seed : base seed of the bootstrap generators.
    """
    if not seeds:
        raise ValueError("seeds must not be empty")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if round(n_test * anomaly_rate) < 2 or round(n_test * anomaly_rate) > n_test - 2:
        raise ValueError("need at least 2 anomalies and 2 clean rows in the test run")
    n_fresh = int(n_test if n_fresh is None else n_fresh)
    if n_fresh < 1:
        raise ValueError("n_fresh must be >= 1")
    factory = detector_factory or _default_factory

    rows: list[dict[str, Any]] = []
    abl_rows: list[dict[str, Any]] = []
    boot: dict[str, list[np.ndarray]] = {}
    pooled_flags = 0
    pooled_n = 0
    for seed in seeds:
        bench = make_injected_anomaly_benchmark(
            n_ref=n_ref,
            n_test=n_test,
            anomaly_rate=anomaly_rate,
            seed=seed,
            hidden=hidden,
            max_new_tokens=max_new_tokens,
        )
        fresh = (
            bench.fresh_clean
            if n_fresh == n_test
            else make_fresh_clean(seed, n_ref, n_fresh, hidden, max_new_tokens)
        )
        det = _call_factory(factory, seed)
        det.fit(bench.reference)
        res = det.score(bench.test).scores
        res_f = det.score(fresh).scores
        ids = res["input_id"].astype(str)
        y = bench.labels.loc[ids].to_numpy(dtype=bool)
        types = bench.anomaly_type.loc[ids].to_numpy()
        s = res["score"].to_numpy(dtype=float)
        p = res["p_value"].to_numpy(dtype=float)
        flag = p <= alpha
        flag_f = res_f["p_value"].to_numpy(dtype=float) <= alpha

        row: dict[str, Any] = {"seed": int(seed)}
        for name, fn in _CURVE_METRICS.items():
            row[name] = float(fn(y, s))
        row["recall_at_flag"] = float(flag[y].mean())
        row["fpr_fresh_clean_at_alpha"] = float(flag_f.mean())
        row["n_fresh"] = int(flag_f.size)
        row["n_flagged_fresh"] = int(flag_f.sum())
        row["n_flagged_test"] = int(flag.sum())
        row["fpr_test_clean_at_alpha"] = float(flag[~y].mean())
        n_cal = getattr(det, "n_cal_", None)
        row["n_cal"] = int(n_cal) if n_cal is not None else None
        if n_cal:
            k = math.floor(alpha * (n_cal + 1) + 1e-9)
            row["conformal_expected_fpr"] = k / (n_cal + 1)
        else:
            row["conformal_expected_fpr"] = None
        for t in ANOMALY_TYPES:
            m = types == t
            row[f"recall_{t}"] = float(flag[m].mean()) if m.any() else float("nan")
            row[f"n_{t}"] = int(m.sum())
        rows.append(row)
        pooled_flags += int(flag_f.sum())
        pooled_n += int(flag_f.size)

        # ablation: each single-method score column and the ensemble
        method_cols = [c for c in res.columns if c.startswith("score_")]
        for c in ["score"] + method_cols:
            v = res[c].to_numpy(dtype=float)
            if np.isnan(v).any():
                continue
            abl_rows.append(
                {
                    "seed": int(seed),
                    "method": "ensemble" if c == "score" else c[len("score_") :],
                    "auroc": float(auroc(y, v)),
                    "tpr_at_1pct_fpr": float(tpr_at_fpr(y, v, 0.01)),
                }
            )

        # bootstrap draws for this seed
        rng = np.random.default_rng(np.random.SeedSequence([int(boot_seed), int(seed), 31]))
        idx = _boot_indices(y, n_boot, rng)
        for name, fn in _CURVE_METRICS.items():
            boot.setdefault(name, []).append(np.array([fn(y[i], s[i]) for i in idx]))
        boot.setdefault("recall_at_flag", []).append(flag[idx[:, : int(y.sum())]].mean(axis=1))
        fidx = rng.integers(0, flag_f.size, size=(n_boot, flag_f.size))
        boot.setdefault("fpr_fresh_clean_at_alpha", []).append(flag_f[fidx].mean(axis=1))

    per_seed = pd.DataFrame(rows)
    aggregate: dict[str, dict[str, float]] = {}
    for name, draws in boot.items():
        means = np.mean(np.vstack(draws), axis=0)
        lo, hi = np.quantile(means, [0.025, 0.975])
        aggregate[name] = {
            "mean": float(per_seed[name].mean()),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "sd_over_seeds": float(per_seed[name].std(ddof=1)) if len(per_seed) > 1 else 0.0,
        }
    for t in ANOMALY_TYPES:
        col = per_seed[f"recall_{t}"]
        aggregate[f"recall_{t}"] = {
            "mean": float(col.mean()),
            "sd_over_seeds": float(col.std(ddof=1)) if len(col) > 1 else 0.0,
        }

    rate = pooled_flags / pooled_n
    cp_lo, cp_hi = clopper_pearson(pooled_flags, pooled_n)
    fpr: dict[str, Any] = {
        "alpha": alpha,
        "n_fresh_per_seed": n_fresh,
        "n_fresh_total": pooled_n,
        "n_flagged_total": pooled_flags,
        "pooled_rate": rate,
        "pooled_ci95_clopper_pearson": [cp_lo, cp_hi],
        "abs_error": abs(rate - alpha),
        "per_seed_rates": per_seed["fpr_fresh_clean_at_alpha"].tolist(),
    }
    n_cals = [c for c in per_seed["n_cal"].tolist() if c]
    if n_cals:
        sds, exps = [], []
        for c in n_cals:
            k = math.floor(alpha * (c + 1) + 1e-9)
            exps.append(k / (c + 1))
            sds.append(math.sqrt(k * (c + 1 - k) / ((c + 1) ** 2 * (c + 2))) if k > 0 else 0.0)
        fpr["conformal_expected_fpr"] = float(np.mean(exps))
        fpr["conformal_fpr_sd_per_seed"] = float(np.mean(sds))
        fpr["conformal_fpr_sd_of_seed_mean"] = float(math.sqrt(np.sum(np.square(sds))) / len(sds))
        fpr["note"] = (
            "given n_cal calibration scores the realised FPR is Beta(k, n_cal+1-k) "
            "distributed; conformal_fpr_sd_per_seed is its SD and dominates per-seed spread"
        )

    acc_auroc = aggregate["auroc"]["mean"] >= ACCEPTANCE["auroc_min"]
    acc_tpr = aggregate["tpr_at_1pct_fpr"]["mean"] >= ACCEPTANCE["tpr_at_1pct_fpr_min"]
    acc_fpr = abs(rate - alpha) <= ACCEPTANCE["fpr_abs_error_max"]
    per_seed_fpr_ok = [
        abs(r - alpha) <= ACCEPTANCE["fpr_abs_error_max"]
        for r in per_seed["fpr_fresh_clean_at_alpha"]
    ]
    acceptance = {
        "thresholds": dict(ACCEPTANCE),
        "auroc_ge_0.90": bool(acc_auroc),
        "tpr_at_1pct_fpr_ge_0.80": bool(acc_tpr),
        "fpr_within_0.005_of_alpha_pooled": bool(acc_fpr),
        "fpr_within_0.005_of_alpha_per_seed": per_seed_fpr_ok,
        "all_pass": bool(acc_auroc and acc_tpr and acc_fpr),
        "basis": "means over seeds (AUROC, TPR@1%FPR) and pooled fresh-clean FPR",
    }
    ablation = pd.DataFrame(abl_rows, columns=["seed", "method", "auroc", "tpr_at_1pct_fpr"])
    config = {
        "seeds": [int(s) for s in seeds],
        "n_ref": n_ref,
        "n_test": n_test,
        "anomaly_rate": anomaly_rate,
        "alpha": alpha,
        "n_boot": n_boot,
        "n_fresh_per_seed": n_fresh,
        "hidden": hidden,
        "max_new_tokens": max_new_tokens,
        "boot_seed": boot_seed,
        "detector": type(det).__name__,
        "detector_params_last_seed": _detector_params(det),
    }
    return BenchmarkReport(per_seed, aggregate, fpr, ablation, acceptance, config)


def _detector_params(det: Detector) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in vars(det).items():
        if k.startswith("_") or k.endswith("_"):
            continue
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[k] = v
        elif isinstance(v, (tuple, list)) and all(isinstance(x, (int, str)) for x in v):
            out[k] = list(v)
    return out
