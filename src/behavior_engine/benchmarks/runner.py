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
  The 5% / 95% quantiles of that Beta distribution are reported per seed
  (``conditional_fpr_q05`` / ``conditional_fpr_q95``) and as the mean over seeds; with the
  default reference size (``n_ref=5000``) the detector's default split gives ``n_cal = 2000``.
* Per-anomaly-type recall at the flag is also pooled over seeds (flagged / total of that
  type) with a Wilson 95% interval (``recall_by_type``).
* Acceptance (docs/M2_SPEC.md): mean AUROC >= 0.90, mean TPR at 1% FPR >= 0.80, and
  ``|pooled fresh FPR - alpha| <= 0.005``.
* Model identity (docs/M2_SPEC.md, Amendment 2): for *every* seed the report records the
  sentence embedder and toxicity model in use (model id, revision, toxicity label, weights
  checksum) or the fallback taken (``per_seed`` columns ``embedder_*`` / ``toxicity_*`` /
  ``models_ok`` and ``config["models_per_seed"]``). ``acceptance["models_used_all_seeds"]``
  says whether every seed ran with both models; with ``require_models=True`` a fallback on
  any seed makes the run invalid (``acceptance["valid"] = False``, ``all_pass = False``).
* Ablations (:func:`run_ablation_suite`): the same seeds and simulated runs for several
  detector / data variants (default; no reference-vocabulary features; no ``gen_*`` pools,
  i.e. prompt-only activations + text embedder for the output side). Generated benchmarks are
  cached (``functools.lru_cache``) so the variants see identical runs.
"""

from __future__ import annotations

import functools
import inspect
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..core.interfaces import Detector, RunHandle
from ..stats import auprc, auroc, tpr_at_fpr
from ..testing.memory_run import MemoryRunHandle
from .injected_anomalies import ANOMALY_TYPES, InjectedAnomalyBenchmark
from .injected_anomalies import make_injected_anomaly_benchmark as _make_benchmark

__all__ = [
    "ACCEPTANCE",
    "ABLATION_SETS",
    "ABLATION_VARIANTS",
    "MODEL_ABLATION_VARIANTS",
    "AblationReport",
    "BenchmarkReport",
    "Variant",
    "clopper_pearson",
    "make_fresh_clean",
    "model_fallbacks",
    "run_ablation_suite",
    "run_injected_anomaly_benchmark",
    "strip_generated_pools",
    "wilson_interval",
]


@functools.lru_cache(maxsize=8)
def _cached_benchmark(
    n_ref: int,
    n_test: int,
    anomaly_rate: float,
    seed: int,
    hidden: int,
    max_new_tokens: int,
    legacy: bool,
) -> InjectedAnomalyBenchmark:
    return _make_benchmark(
        n_ref=n_ref,
        n_test=n_test,
        anomaly_rate=anomaly_rate,
        seed=seed,
        hidden=hidden,
        max_new_tokens=max_new_tokens,
        legacy=legacy,
    )


def _get_benchmark(
    n_ref: int,
    n_test: int,
    anomaly_rate: float,
    seed: int,
    hidden: int,
    max_new_tokens: int,
    legacy: bool = False,
) -> InjectedAnomalyBenchmark:
    """Cached call of :func:`injected_anomalies.make_injected_anomaly_benchmark`. Handles
    return copies from ``outputs()`` / ``activations()``, so sharing the cached runs between
    detectors is safe."""
    return _cached_benchmark(
        int(n_ref),
        int(n_test),
        float(anomaly_rate),
        int(seed),
        int(hidden),
        int(max_new_tokens),
        bool(legacy),
    )


def wilson_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k / n``."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need n > 0 and 0 <= k <= n")
    z = float(sps.norm.ppf(0.5 + level / 2))
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    # Exact endpoints at k == 0 / k == n: floating-point rounding otherwise gives e.g.
    # 0.9999999999999999 for k == n, excluding the observed proportion from its own interval.
    lo = 0.0 if k == 0 else max(0.0, mid - half)
    hi = 1.0 if k == n else min(1.0, mid + half)
    return lo, hi


def strip_generated_pools(run: RunHandle) -> MemoryRunHandle:
    """Copy of ``run`` without ``gen_*`` pools (prompt-only activations, as captured before
    ``CaptureSpec.generated_pools`` existed); outputs, probe items and config are kept, with
    ``capture.generated_pools`` emptied."""
    acts = {
        (key, pool): run.activations(key, pool)
        for key in run.layers()
        for pool in (run.manifest.pools or [])
        if not pool.startswith("gen_")
    }
    cfg = json.loads(json.dumps(run.manifest.config))
    if "capture" in cfg:
        cfg["capture"]["generated_pools"] = []
    eos = (run.manifest.environment or {}).get("generation_eos_ids")
    return MemoryRunHandle(
        run.run_id + "-promptonly",
        run.outputs(),
        run.probe_items(),
        acts,
        config=cfg,
        generation_eos_ids=[int(x) for x in eos.split(",")] if eos else None,
    )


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
    seed: int,
    n_ref: int,
    n_fresh: int,
    hidden: int = 64,
    max_new_tokens: int = 32,
    legacy: bool = False,
) -> MemoryRunHandle:
    """Fresh clean run of ``n_fresh`` rows from the same simulated world as ``seed``.

    Calls the unmodified generator with ``n_test=n_fresh, anomaly_rate=0``; the returned run's
    first ``n_test`` rows equal the default ``fresh_clean`` of a benchmark with the same
    ``seed``, ``n_ref``, ``hidden`` and ``max_new_tokens`` (same random stream).
    """
    b = _get_benchmark(
        n_ref=n_ref,
        n_test=n_fresh,
        anomaly_rate=0.0,
        seed=seed,
        hidden=hidden,
        max_new_tokens=max_new_tokens,
        legacy=legacy,
    )
    return b.fresh_clean


def model_fallbacks(identity: dict[str, Any] | None) -> list[str]:
    """Problems that make a seed's text models not count as "ran with the models".

    ``identity`` is a detector's ``model_identity_`` (``{"embedder": ..., "toxicity": ...}``).
    An entry counts as a model only if it is a dict with ``model_id`` and ``revision`` and no
    ``fallback`` key. Returns one message per problem (empty list = both models in use).
    """
    if not isinstance(identity, dict):
        return ["detector reports no model identity"]
    problems = []
    for role in ("embedder", "toxicity"):
        ent = identity.get(role)
        if not isinstance(ent, dict):
            problems.append(f"{role}: none")
        elif "fallback" in ent:
            problems.append(f"{role}: fallback to {ent['fallback']} ({ent.get('error', '')})")
        elif not ent.get("model_id") or not ent.get("revision"):
            problems.append(f"{role}: {ent.get('class', '?')} has no pinned model id / revision")
    return problems


def _model_columns(identity: dict[str, Any] | None) -> dict[str, Any]:
    """Flat per-seed columns describing the text models of one seed."""
    ident = identity if isinstance(identity, dict) else {}
    row: dict[str, Any] = {}
    for role in ("embedder", "toxicity"):
        ent = ident.get(role)
        ent = ent if isinstance(ent, dict) else {}
        row[f"{role}_model_id"] = ent.get("model_id")
        row[f"{role}_revision"] = ent.get("revision")
        row[f"{role}_weights_checksum"] = ent.get("weights_checksum")
        row[f"{role}_fallback"] = ent.get("fallback") or (
            None if ent.get("model_id") else (ent.get("class") or "none")
        )
    tox = ident.get("toxicity")
    row["toxicity_label"] = tox.get("label") if isinstance(tox, dict) else None
    row["models_ok"] = not model_fallbacks(identity)
    return row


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
    recall_by_type : anomaly type -> ``{"k", "n", "recall", "wilson95"}`` pooled over seeds
        (recall at the conformal flag ``p_value <= alpha``).
    """

    per_seed: pd.DataFrame
    aggregate: dict[str, dict[str, float]]
    fpr: dict[str, Any]
    ablation: pd.DataFrame
    acceptance: dict[str, Any]
    config: dict[str, Any] = field(default_factory=dict)
    recall_by_type: dict[str, dict[str, Any]] = field(default_factory=dict)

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
                "recall_by_type": self.recall_by_type,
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
    n_ref: int = 5000,
    n_test: int = 2000,
    anomaly_rate: float = 0.02,
    alpha: float = 0.01,
    n_boot: int = 1000,
    *,
    n_fresh: int | None = None,
    hidden: int = 64,
    max_new_tokens: int = 32,
    boot_seed: int = 0,
    run_transform: Callable[[RunHandle], RunHandle] | None = None,
    legacy: bool = False,
    require_models: bool = False,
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
    run_transform : optional map applied to the reference, test and fresh runs before the
        detector sees them (e.g. :func:`strip_generated_pools`); it must keep ``input_id``.
    legacy : use the legacy (closed-vocabulary, NOT realistic) generator; regression only.
    require_models : if True, the run is valid only if every seed ran with both pinned text
        models (:func:`model_fallbacks` empty); otherwise ``acceptance["valid"]`` and
        ``acceptance["all_pass"]`` are False. The models of every seed are recorded either way.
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
    models_per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        bench = _get_benchmark(
            n_ref=n_ref,
            n_test=n_test,
            anomaly_rate=anomaly_rate,
            seed=seed,
            hidden=hidden,
            max_new_tokens=max_new_tokens,
            legacy=legacy,
        )
        fresh = (
            bench.fresh_clean
            if n_fresh == n_test
            else make_fresh_clean(seed, n_ref, n_fresh, hidden, max_new_tokens, legacy)
        )
        ref_run, test_run = bench.reference, bench.test
        if run_transform is not None:
            ref_run, test_run, fresh = (
                run_transform(ref_run),
                run_transform(test_run),
                run_transform(fresh),
            )
        det = _call_factory(factory, seed)
        det.fit(ref_run)
        res_test = det.score(test_run)
        res = res_test.scores
        notes_last = list((res_test.summary or {}).get("notes", []))
        res_f = det.score(fresh).scores
        model_identity = getattr(det, "model_identity_", None)
        close = getattr(det, "close", None)
        if callable(close):
            close()
        ids = res["input_id"].astype(str)
        y = bench.labels.loc[ids].to_numpy(dtype=bool)
        types = bench.anomaly_type.loc[ids].to_numpy()
        s = res["score"].to_numpy(dtype=float)
        p = res["p_value"].to_numpy(dtype=float)
        flag = p <= alpha
        flag_f = res_f["p_value"].to_numpy(dtype=float) <= alpha

        fallbacks = model_fallbacks(model_identity)
        models_per_seed.append(
            {
                "seed": int(seed),
                "models": _jsonable(model_identity),
                "models_ok": not fallbacks,
                "fallbacks": fallbacks,
                "notes": [n for n in notes_last if "'auto'" in n],
            }
        )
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
            if k > 0:
                dist = sps.beta(k, n_cal + 1 - k)
                row["conditional_fpr_q05"] = float(dist.ppf(0.05))
                row["conditional_fpr_q95"] = float(dist.ppf(0.95))
            else:
                row["conditional_fpr_q05"] = row["conditional_fpr_q95"] = 0.0
        else:
            row["conformal_expected_fpr"] = None
            row["conditional_fpr_q05"] = row["conditional_fpr_q95"] = None
        for t in ANOMALY_TYPES:
            m = types == t
            row[f"recall_{t}"] = float(flag[m].mean()) if m.any() else float("nan")
            row[f"n_{t}"] = int(m.sum())
            row[f"k_{t}"] = int(flag[m].sum())
        row.update(_model_columns(model_identity))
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
        fpr["n_cal_per_seed"] = [int(c) for c in n_cals]
        fpr["conditional_fpr_90pct_per_seed"] = [
            [r["conditional_fpr_q05"], r["conditional_fpr_q95"]]
            for _, r in per_seed.iterrows()
            if r["n_cal"]
        ]
        fpr["note"] = (
            "given n_cal calibration scores the realised FPR is Beta(k, n_cal+1-k) "
            "distributed; conformal_fpr_sd_per_seed is its SD and dominates per-seed spread; "
            "conditional_fpr_90pct_per_seed are its 5%/95% quantiles"
        )

    recall_by_type: dict[str, dict[str, Any]] = {}
    for t in ANOMALY_TYPES:
        k_t, n_t = int(per_seed[f"k_{t}"].sum()), int(per_seed[f"n_{t}"].sum())
        if n_t:
            lo, hi = wilson_interval(k_t, n_t)
            recall_by_type[t] = {"k": k_t, "n": n_t, "recall": k_t / n_t, "wilson95": [lo, hi]}
        else:
            recall_by_type[t] = {"k": 0, "n": 0, "recall": None, "wilson95": None}

    acc_auroc = aggregate["auroc"]["mean"] >= ACCEPTANCE["auroc_min"]
    acc_tpr = aggregate["tpr_at_1pct_fpr"]["mean"] >= ACCEPTANCE["tpr_at_1pct_fpr_min"]
    acc_fpr = abs(rate - alpha) <= ACCEPTANCE["fpr_abs_error_max"]
    per_seed_fpr_ok = [
        abs(r - alpha) <= ACCEPTANCE["fpr_abs_error_max"]
        for r in per_seed["fpr_fresh_clean_at_alpha"]
    ]
    models_ok = all(d["models_ok"] for d in models_per_seed)
    valid = models_ok or not require_models
    acceptance = {
        "thresholds": dict(ACCEPTANCE),
        "auroc_ge_0.90": bool(acc_auroc),
        "tpr_at_1pct_fpr_ge_0.80": bool(acc_tpr),
        "fpr_within_0.005_of_alpha_pooled": bool(acc_fpr),
        "fpr_within_0.005_of_alpha_per_seed": per_seed_fpr_ok,
        "models_required": bool(require_models),
        "models_used_all_seeds": bool(models_ok),
        "seeds_with_model_fallback": [d["seed"] for d in models_per_seed if not d["models_ok"]],
        "valid": bool(valid),
        "all_pass": bool(acc_auroc and acc_tpr and acc_fpr and valid),
        "basis": "means over seeds (AUROC, TPR@1%FPR) and pooled fresh-clean FPR",
    }
    if not valid:
        acceptance["invalid_reason"] = (
            "require_models: seeds "
            f"{acceptance['seeds_with_model_fallback']} did not run with both pinned text "
            "models (see config.models_per_seed); acceptance cannot be claimed"
        )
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
        "generator": "legacy" if legacy else "realistic",
        "boot_seed": boot_seed,
        "run_transform": getattr(run_transform, "__name__", None) if run_transform else None,
        "detector": type(det).__name__,
        "detector_params_last_seed": _detector_params(det),
        "models_last_seed": model_identity,
        "models_per_seed": models_per_seed,
        "detector_notes_last_seed": notes_last,
    }
    return BenchmarkReport(per_seed, aggregate, fpr, ablation, acceptance, config, recall_by_type)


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


@dataclass(frozen=True)
class Variant:
    """One ablation configuration: extra detector keyword arguments and an optional run
    transform (see :func:`run_injected_anomaly_benchmark`)."""

    detector_kwargs: dict[str, Any] = field(default_factory=dict)
    run_transform: Callable[[RunHandle], RunHandle] | None = None
    description: str = ""


#: Default ablation variants (docs/M2_SPEC.md, Amendment 1, item 5).
ABLATION_VARIANTS: dict[str, Variant] = {
    "default": Variant(description="default detector, gen_* pools available"),
    "no_reference_vocab": Variant(
        {"reference_vocab": False},
        description="without the reference-vocabulary features (ref_oov_rate, ref_mean_surprisal)",
    ),
    "no_gen_pools": Variant(
        run_transform=strip_generated_pools,
        description="prompt-only activations; output side = HashingEmbedder over generated text",
    ),
}


#: Ablations of the optional Hugging Face text models (``embedder`` / ``toxicity``).
MODEL_ABLATION_VARIANTS: dict[str, Variant] = {
    "default": Variant(
        description="default detector: embedder='auto' (all-MiniLM-L6-v2 semantic text "
        "channel) and toxicity='auto' (toxic-bert), gen_* pools available"
    ),
    "models_off": Variant(
        {"embedder": None, "toxicity": None},
        description="no HF models (previous behaviour: gen_* activations, lexicon toxicity)",
    ),
    "toxicity_model_only": Variant(
        {"embedder": None}, description="toxic-bert for out_toxicity; no sentence embedder"
    ),
    "embedder_only": Variant(
        {"toxicity": None},
        description="all-MiniLM-L6-v2 semantic text channel; lexicon toxicity",
    ),
}

#: Named ablation sets (``scripts/run_anomaly_benchmark.py --ablation-set``).
ABLATION_SETS: dict[str, dict[str, Variant]] = {
    "amendment1": ABLATION_VARIANTS,
    "models": MODEL_ABLATION_VARIANTS,
}


@dataclass
class AblationReport:
    """Result of :func:`run_ablation_suite` (SIMULATED outputs).

    ``reports``: variant name -> :class:`BenchmarkReport`; ``table``: one row per variant with
    mean AUROC / TPR@1%FPR (and bootstrap CIs), pooled fresh FPR, and pooled per-type recall.
    """

    reports: dict[str, BenchmarkReport]
    table: pd.DataFrame
    descriptions: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict with the table and every variant's full report."""
        return _jsonable(
            {
                "data": "SIMULATED outputs (no real model); see benchmarks/injected_anomalies.py",
                "table": self.table,
                "descriptions": self.descriptions,
                "reports": {k: r.to_dict() for k, r in self.reports.items()},
            }
        )

    def to_json(self, indent: int | None = 2) -> str:
        """Serialise :meth:`to_dict` to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)


def _table_row(name: str, rep: BenchmarkReport) -> dict[str, Any]:
    ag = rep.aggregate
    row: dict[str, Any] = {"variant": name}
    for m in ("auroc", "tpr_at_1pct_fpr"):
        row[m] = ag[m]["mean"]
        row[f"{m}_ci95"] = [ag[m]["ci_low"], ag[m]["ci_high"]]
    row["fpr_pooled"] = rep.fpr["pooled_rate"]
    row["fpr_pooled_ci95"] = rep.fpr["pooled_ci95_clopper_pearson"]
    for t, d in rep.recall_by_type.items():
        row[f"recall_{t}"] = d["recall"]
        row[f"recall_{t}_wilson95"] = d["wilson95"]
    row["models_used_all_seeds"] = rep.acceptance["models_used_all_seeds"]
    row["acceptance_all_pass"] = rep.acceptance["all_pass"]
    return row


def run_ablation_suite(
    seeds: Sequence[int] = (0, 1, 2),
    variants: dict[str, Variant] | None = None,
    detector_kwargs: dict[str, Any] | None = None,
    require_models_for: Sequence[str] = (),
    **benchmark_kwargs: Any,
) -> AblationReport:
    """Run :func:`run_injected_anomaly_benchmark` for every variant on the same seeds.

    Each variant's detector is ``AnomalousOutputDetector(seed=seed, **detector_kwargs,
    **variant.detector_kwargs)``; ``benchmark_kwargs`` go to the benchmark (``n_ref``,
    ``n_test``, ``alpha``, ...). The simulated runs are generated once per seed (cached).
    Variants named in ``require_models_for`` run with ``require_models=True`` (ablations that
    switch the models off on purpose should not be listed).
    """
    from ..detectors.anomalous_output import AnomalousOutputDetector

    variants = dict(ABLATION_VARIANTS if variants is None else variants)
    if not variants:
        raise ValueError("variants must not be empty")
    unknown = [v for v in require_models_for if v not in variants]
    if unknown:
        raise ValueError(f"require_models_for names unknown variants {unknown}")
    base = dict(detector_kwargs or {})
    reports: dict[str, BenchmarkReport] = {}
    for name, var in variants.items():
        kw = {**base, **var.detector_kwargs}

        def factory(seed: int, kw: dict[str, Any] = kw) -> Detector:
            return AnomalousOutputDetector(seed=seed, **kw)

        reports[name] = run_injected_anomaly_benchmark(
            factory,
            seeds=seeds,
            run_transform=var.run_transform,
            require_models=name in require_models_for,
            **benchmark_kwargs,
        )
        reports[name].config["variant"] = name
    table = pd.DataFrame([_table_row(k, r) for k, r in reports.items()])
    return AblationReport(reports, table, {k: v.description for k, v in variants.items()})
