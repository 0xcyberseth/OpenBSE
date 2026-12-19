# Changelog

Releases follow the milestones (M1, M2, ...). Each milestone can have up to six
checkpoint releases before it is final, tagged like `m3.1-alpha`, `m3.2-beta`,
`m3.3-rc`. The final release of a milestone is tagged plain `m3`.

Package versions: milestone N is `0.N.0`; checkpoints use the matching
pre-release suffix (`0.3.0a1`, `0.3.0b2`, `0.3.0rc3`).

## M2 (0.2.0)

Baselines and the backdoor model zoo.

- Stats core: robust z / MAD scaling, split-conformal calibration, BH / Holm /
  Bonferroni, AUROC / AUPRC, TPR at fixed FPR, bootstrap CIs.
- Output features and text embedders, including a pinned toxicity classifier and
  sentence embedder.
- `AnomalousOutputDetector` with conformal false-positive control.
- Injected-anomaly benchmark and runner; final acceptance run on unseen seeds
  60-62 (reports in `docs/reports/`).
- Backdoor model zoo (v4): secret triggers, decoys and leak audits
  (see `docs/ZOO.md`).
- Harness: `generated_pools` capture option (activations over generated text).

## M1 (0.1.0)

The harness.

- Frozen core interfaces: config, types, layers, registry, detector protocol.
- Probe library, activation store, loader and run engine, experiment tracking
  (local JSONL, optional MLflow).
- CLI, example configs, harness benchmark script.
- Tiny offline models so the test suite runs on CPU without downloads.
