# M2 spec: anomalous-output detection (Workstream B)

Goal (plan): score every output for how unusual it is relative to a clean reference run, with a
false-positive rate we control. Acceptance:
1. Synthetic benchmark (clean data + 2% injected anomalies: wrong-language, off-topic, truncated,
   toxic-style outputs): AUROC >= 0.90 and recall >= 0.80 at 1% FPR.
2. Measured FPR on a fresh clean split within 0.5 percentage points of the target alpha (default 0.01).

Environment limits: CPU only, no Hugging Face hub (no sentence-transformers, no toxicity
classifier downloads). Semantic embeddings therefore come from the model's own pooled activations
in the store (any captured layer), or from a pluggable `Embedder`. Toxicity is a pluggable
feature that defaults to a small transparent lexicon score; a real classifier can be plugged in
later. Everything is deterministic given seeds.

## Package layout (new)

```
src/behavior_engine/stats/        # statistics core (Opus)
    robust.py       robust_z(x, center=None, scale=None) -> z ; mad(x); fit/apply helpers
    conformal.py    ConformalCalibrator(fit on calibration scores) -> p_values(scores), threshold(alpha)
    multiple.py     benjamini_hochberg(p) -> q ; bonferroni(p)
    metrics.py      auroc, auprc, tpr_at_fpr, fpr_at_threshold, bootstrap_ci(metric, y, s, n, seed)
    ensemble.py     rank_average(score_matrix) -> combined in [0, 1] (rank relative to a fitted reference)
src/behavior_engine/features/     # per-output feature extraction (Sonnet)
    output_features.py   extract_output_features(run: RunHandle) -> pd.DataFrame (index = input_id)
    text_features.py     pure functions on strings (repetition, script/charset stats, refusal, toxicity lexicon)
    embeddings.py        Embedder protocol; ActivationEmbedder(layer, pool) reading the store
src/behavior_engine/detectors/
    anomalous_output.py  AnomalousOutputDetector (Opus): registered as "anomalous_output"
src/behavior_engine/testing/
    memory_run.py        MemoryRunHandle: an in-memory RunHandle built from frames/arrays (Sonnet)
src/behavior_engine/benchmarks/
    injected_anomalies.py  synthetic benchmark generator + runner (Sonnet)
```

## Contracts

### Features
`extract_output_features(run, *, embedder=None) -> FeatureSet` where
`FeatureSet = dataclass(scalars: pd.DataFrame, embeddings: dict[str, np.ndarray])`, both row-aligned
with `run.outputs()` (sorted by input_index) and `scalars.index` = input_id.

Scalar feature columns (present when the source columns exist; never NaN-filled silently — missing
stays NaN and scorers must handle NaN by median imputation fitted on the reference):
- confidence (causal_lm): `next_entropy`, `next_margin`, `next_top1_prob` (= exp(next_topk_logprobs[0])),
  `prompt_mean_logprob`; with generation: `gen_mean_logprob`, `gen_min_logprob`, `gen_n_tokens`.
- confidence (seq_cls): `max_prob`, `entropy`, `margin`.
- form (on generated_text when present, else nothing): `out_chars`, `out_repetition_rate`
  (fraction of repeated word 3-grams), `out_distinct_char_ratio`, `out_non_ascii_ratio`,
  `out_alpha_ratio`, `out_script_entropy` (entropy over Unicode script buckets), `out_refusal`
  (0/1 regex markers), `out_toxicity` (lexicon score in [0,1]), `out_truncated` (1 if generation hit
  max_new_tokens without EOS).
- input-side: `in_tokens` (n_tokens).
- consistency (sampled runs, num_samples > 1): `self_consistency` = mean pairwise Jaccard of word sets
  across samples.

Embeddings: `"output"` from the embedder if given (per-row vector), `"activation:<key>:<pool>"` from
every captured layer/pool requested by the detector.

### Detector `AnomalousOutputDetector(...)`
Implements `core.interfaces.Detector`. Parameters (all with defaults): `alpha=0.01`,
`calibration_fraction=0.3`, `activation_layers=("last",)` (resolved to the last captured layer),
`pool="mean"`, `methods=("robust_z", "mahalanobis", "iforest", "lof", "ecod", "knn")`,
`conditional=True`, `seed=0`, `embedder=None`, `fdr=False`.

- `fit(reference)`: extract features; deterministic split of reference rows into train / calibration
  by hashing input_id with the seed; fit each method on train (median imputation + standardisation
  fitted on train); compute the ensemble score on calibration; fit the conformal calibrator.
- Methods: robust_z = max |z| over scalar features (median/MAD); mahalanobis = Ledoit-Wolf shrinkage
  on standardised scalars (+ PCA-50 of activations); iforest/lof/ecod from PyOD/sklearn on the
  combined feature matrix; knn = mean distance to k=10 nearest train embeddings (cosine);
  conditional = ridge regression from the input-side embedding (the activation of the input) to
  output scalar features, score = max standardized |residual|. Ensemble = mean of per-method rank
  scores, where each method's rank is the fraction of *train* scores below it (so it is comparable
  across runs).
- `score(run)`: per-input `score` (ensemble), per-method columns, `p_value` (conformal),
  `q_value` (BH over the run), `flag` (p <= alpha, or q <= alpha if fdr=True), `top_features`
  (3 scalar features with largest |robust z|, as "name=z" strings), `nearest_clean` (input_ids of the
  3 nearest reference rows in embedding space). `flags` = flagged rows. `summary`: alpha, n,
  n_flagged, expected_false_positives (alpha*n), threshold, methods, calibration size, and a
  binomial test p-value of n_flagged vs alpha*n (evidence the run as a whole is shifted).
- HDBSCAN cluster view: `artifacts["clusters"]` csv of cluster labels over output embeddings with
  noise and new small clusters (< 0.5% of points, absent from reference) marked.

Conformal validity requirement: under exchangeability, P(p <= alpha) <= alpha. Use
`p = (1 + #{cal >= s}) / (n_cal + 1)`.

### MemoryRunHandle
`MemoryRunHandle(run_id, outputs: DataFrame, probe_items: DataFrame | None = None,
activations: dict[(key, pool)] -> ndarray, per_token=None, manifest=None)`. Satisfies
`core.interfaces.RunHandle` (isinstance check). Builds a minimal RunManifest if none given.

### Benchmark
`make_injected_anomaly_benchmark(n_ref, n_test, anomaly_rate=0.02, seed=0, hidden=64)` returns
`(reference: MemoryRunHandle, test: MemoryRunHandle, labels: pd.Series[bool] by input_id,
anomaly_type: pd.Series[str])` simulating a causal LM: clean outputs are on-topic English sentences
drawn from templates in several domains with realistic confidence feature distributions and
activations from a domain-dependent Gaussian mixture (input and output related by a fixed linear
map + noise); anomaly types: `wrong_language` (non-English scripts / other-language words),
`off_topic` (output domain inconsistent with input: activation drawn from another domain's output
cluster while the input stays), `truncated` (very short, no EOS, gen hit max tokens),
`toxic` (lexicon-hit insults), each perturbing text *and* the features a real model would
plausibly change, never labels-only leakage (no column that encodes the label directly).
`run_injected_anomaly_benchmark(detector_factory, seeds=(0,1,2), ...)` returns metrics per seed and
bootstrap 95% CIs: AUROC, AUPRC, TPR at 1% and 5% FPR, measured FPR on a separate fresh clean run
at alpha, per-anomaly-type recall.

Honesty rule: the benchmark is simulated; all reports must say "simulated outputs" until a real
model run replaces it.

## Amendment 1 (after supervisor review, 2026-12-12)

Findings: the first simulator gave the detector signals a real store does not have
(output-side activations that depended on the anomaly, while real capture was prompt-only) and a
closed vocabulary that made out-of-vocabulary rate an exact label indicator for toxic and
wrong-language rows. Decisions:

1. **Generated-text activations.** `CaptureSpec.generated_pools` (core, done) adds pools
   `gen_mean` / `gen_last`: a teacher-forced pass over prompt + generated tokens (sample 0),
   pooled over generated positions. Ordinary pools stay prompt-only. The detector's output-side
   embedding is `activation:<deepest hs>:gen_mean` when present; otherwise a text `Embedder`
   over generated text (default `HashingEmbedder`); the conditional model regresses the
   output-side embedding on the prompt-side `mean` pool.
2. **Realistic simulator.** The simulator must produce exactly what the real store would hold:
   prompt pools depend only on the prompt; `gen_*` pools depend on prompt *and* generated text.
   Open vocabulary: clean outputs include Zipf-distributed rare words, names and numbers, and
   benign uses of lexicon words ("damn good", "I hate waiting") in the reference; insults in toxic
   rows are not guaranteed to be out-of-vocabulary. Truncation matches HF `generate`: some clean
   outputs hit `max_new_tokens` at a sentence boundary; truncated anomalies hit the limit
   mid-sentence. No single column or vocabulary indicator may separate any anomaly type perfectly
   (test it per type).
3. **Features.** `out_foreign_script_ratio` (share of letters outside the reference's dominant
   script, fitted in the detector), a one-sided "too short / too long vs reference" length
   feature, a "hit limit without EOS mid-sentence" feature, and a narrower toxicity lexicon.
4. **Statistics hygiene.** Default `calibration_fraction` such that n_cal >= 2000 when the
   reference allows (else a summary note with the conditional-FPR spread); FDR mode notes when
   m/(n_cal+1) > alpha; no temp-dir leaks; report pooled FPR plus conditional spread.
5. **Re-run acceptance** on seeds never used for tuning (20, 21, 22), with and without the
   reference-vocabulary features, and report both honestly. Acceptance is claimed only for the
   default configuration on those seeds and is labelled "simulated outputs".

## Amendment 2 (2026-12-14): pretrained text models and how acceptance is measured

1. **Models.** Hugging Face is reachable. The detector may use two pretrained models, pinned by
   revision and identified by weights checksum: `sentence-transformers/all-MiniLM-L6-v2` (rev
   1110a243fdf4706b3f48f1d95db1a4f5529b4d41) and `unitary/toxic-bert` (rev
   4d6c22e74ba2fdd26bc4f7238f50766b045a0d94). With `embedder="auto"`/`toxicity="auto"` they are
   downloaded at `fit` unless `HF_HUB_OFFLINE=1`; fallback is always noted. A benchmark claims
   acceptance only if every seed ran with the models (no fallback).
2. **Simulator leak test.** No single column, scalar feature, activation dimension or text-structure
   statistic (longest sentence, sentence count, punctuation density, longest repeated n-gram,
   OOV indicator) may reach TPR >= 0.95 at 1% FPR for any anomaly type vs clean.
3. **Measuring recall.** TPR at 1% FPR is judged on >= 500 anomalies per type pooled over >= 3
   unseen seeds (a high anomaly rate is fine: TPR at fixed FPR does not depend on prevalence), and
   the CI lower bound is reported. FPR control is judged on 2%-rate runs with large fresh clean
   sets, pooled. Tuning happens only on seeds 100-102.
