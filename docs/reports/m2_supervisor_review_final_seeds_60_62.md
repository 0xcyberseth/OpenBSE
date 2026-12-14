# M2 supervisor review: commits 03ec1df and bc789d1, plus the final acceptance run (seeds 60-62)

All numbers come from **simulated outputs**.

## Part A: code review

Verdict: **ACCEPT** for the code. There are no High or Medium findings.

Checks:
- `combine="grouped"` (src/behavior_engine/detectors/anomalous_output.py:1549-1573, 1621-1645).
  - Two things are fitted on the out-of-fold train scores (`oof`, train rows only, k-fold):
    - the family reference: `_fit_families(oof)`, using `RankReference` and `_fit_tail_params`;
    - the per-method tails.
  - Calibration rows are scored by models fitted on all train rows and pass through the same
    `_ensemble`. `ConformalCalibrator` is fitted only on those scores. Test rows never enter
    `fit`.
  - The following are also fitted on train rows only: PCA (l.1440), scaler, medians, vocab,
    dominant script and length centre.
  - The FPR guarantee therefore holds. The realised FPR of the run below agrees with it.
- Leakage (simulator, 03ec1df).
  - `_simulate_run_open` (src/behavior_engine/benchmarks/injected_anomalies.py:1466-1560)
    derives logprobs (`_gen_logprobs`) and activations (`_activations`) from the tokens only.
  - `probe_items.label` is None for every row. Metadata holds only the prompt domain.
    `input_index` is not correlated with the label (r = 0.04).
  - The leak test (`tests/test_injected_anomalies.py`, `_leak_table`) covers four kinds of
    single column, each in both directions:
    - every output column, scalar feature and activation dimension;
    - OOV and script indicators;
    - six text-structure statistics.
  - It runs on 3 seeds and requires TPR@1%FPR < 0.95 and AUC < 1. That is adequate for the
    single-column wording of Amendment 2.
- Tests.
  - No test was skipped or deleted, and no tolerance was loosened without a reason.
  - The tippett test now builds `combine="tippett"` explicitly.
  - The rate assertions were re-centred on the named constants after `P_LIMIT_MID` changed
    from 0.01 to 0.03.
  - `test_detection_on_realistic_benchmark` is byte-identical.
  - Full suite: 610 passed (5m11s). ruff is clean.
- `--require-models`, per-seed identity and cache key.
  - These are correct: scripts/run_anomaly_benchmark.py:111-117 and
    src/behavior_engine/benchmarks/runner.py:224-261, 603-623.
  - fit() clears the cache. The cache key includes model id, revision, max_length and label.

Low findings:
- L1 (runner.py:224-241). `model_fallbacks` accepts any non-empty `model_id`/`revision`. It does
  not check them against the pinned Amendment-2 ids and revisions, and it does not require
  `weights_checksum`. The default config uses the pinned constants, so this run is not
  affected.
- L2. The commit message of bc789d1 cites tuning numbers (TPR 0.691, FPR 0.0071 on seeds
  100-102). No committed artifact backs them: docs/reports/m2_anomaly_benchmark_tuning_100_102.json
  is still the old `tippett` run (TPR 0.408, FPR 0.0122).
- L3. Raising `P_LIMIT_MID` to 3% (benign mid-sentence limit hits) is a simulator design
  choice, and the leak test depends on it (`mid.mean() > 0.015`). It is plausible, but it is
  not calibrated against a real model.

## Part B: final acceptance run (unseen seeds 60, 61, 62; default config; no tuning)

Commands (venv active; HF models downloaded at the pinned revisions):

    python scripts/run_anomaly_benchmark.py --seeds 60 61 62 --n-ref 5000 --n-test 3400 \
      --anomaly-rate 0.25 --n-fresh 2000 --alpha 0.01 --no-ablations --require-models \
      --out docs/reports/m2_anomaly_benchmark_final_seeds_60_62.json        # 481 s, exit 2
    python scripts/run_anomaly_benchmark.py --seeds 60 61 62 --n-ref 5000 --n-test 2000 \
      --anomaly-rate 0.02 --n-fresh 25000 --alpha 0.01 --no-ablations --require-models \
      --out docs/reports/m2_anomaly_benchmark_final_seeds_60_62_fpr.json    # 1228 s, exit 2

Models used on every seed of both runs (no fallback; `models_used_all_seeds = true`,
`valid = true`):

| Model | Revision | Weights checksum |
|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 | 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 | sha256:001fba63...4de4525 |
| unitary/toxic-bert (label `toxic`) | 4d6c22e74ba2fdd26bc4f7238f50766b045a0d94 | sha256:c6946a2d...8a8 |

### Recall run (25% anomalies; 2550 anomalies pooled)

Recall is measured at the conformal flag (p <= 0.01). Intervals are Wilson 95%.

| Type | k / n | TPR | 95% CI | Criterion: CI low >= 0.80 |
|---|---|---|---|---|
| wrong_language | 529/637 | 0.830 | [0.799, 0.858] | FAIL (just: 0.799) |
| off_topic | 526/637 | 0.826 | [0.794, 0.853] | FAIL |
| truncated | 197/639 | 0.308 | [0.274, 0.345] | FAIL |
| toxic | 453/637 | 0.711 | [0.675, 0.745] | FAIL |
| **overall** | 1705/2550 | **0.669** | [0.650, 0.687] | **FAIL** |

Curve-based TPR at 1% FPR (mean over seeds): 0.680, bootstrap CI [0.627, 0.719].
Per seed: 0.698, 0.699, 0.645.

AUROC: 0.980, CI [0.978, 0.983]. PASS.

### FPR run (2% anomalies; 25,000 fresh clean rows per seed; 75,000 pooled)

- Pooled realised FPR at alpha = 0.01: **0.00868** (651/75000), Clopper-Pearson CI
  [0.00803, 0.00937].
- |FPR - alpha| = 0.0013 <= 0.005. **PASS**.
- Per seed: 0.00604, 0.01124, 0.00876. All are within 0.005.
- AUROC: 0.984. TPR@1%FPR (mean): 0.717.

### Acceptance

| Criterion | Result |
|---|---|
| AUROC >= 0.90 | PASS |
| FPR control | PASS |
| Models used on all seeds | PASS |
| Recall >= 0.80 at 1% FPR | **FAIL** |

M2 acceptance is **not** met. Truncated recall (0.31) is the main gap. Toxic recall (0.71) is
also short.
