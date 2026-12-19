# M3 spec: core detectors (Workstreams C-F)

M3 adds four detectors on top of the M1 harness and the M2 stats core. All of them
implement the frozen `Detector` protocol (`fit(reference)`, `score(run)`) and only read
`RunHandle`s; none of them loads a model.

| Workstream | Detector | Question it answers |
|---|---|---|
| C | `version_diff` | Did the behaviour change between two versions of a model? Where? |
| D | `probing` | Is a concept linearly readable from a layer, and did that change? |
| E | `trigger_sweep` | Does a small change to the input flip the output far more than it should? |
| F | `shift` | Is a new batch of inputs or activations drawn from a different distribution? |

We build them in that order, C first. Each lands in small steps behind its own tests;
the acceptance numbers below are first proposals and get fixed before the M3 gate run.

## C: version comparison

Reference = a run of the old model, scored run = a run of the new model **on the same
probe set**. Rows are paired by `input_id`; a run whose probe items differ from the
reference is rejected.

Per input:
- output change: label flip (seq_cls), or a distance between generated texts / output
  embeddings (causal_lm);
- confidence change: difference of the M2 confidence features.

Per layer (both runs must share the captured layer keys):
- linear CKA between the pooled activations of the two runs;
- a paired permutation test on the per-input change, with BH across layers.

Summary: share of inputs that changed, layers ordered by CKA, test statistic, p and q.

Proposed acceptance: on pairs from the zoo (clean model vs. a fine-tuned copy of
itself vs. a re-run with the same weights), same-weights pairs are never flagged at
alpha 0.01 and fine-tuned pairs are flagged with power >= 0.9.

## D, E, F

Sketched here, specified when C is done.

- D: logistic-regression probes per layer with held-out accuracy and a permutation
  baseline (selectivity), so a probe that "works" on random labels is caught.
- E: input perturbations (token insertions, synonym swaps, rare-token sweeps) scored by
  output flip rate against the clean reference; the M2 random-word scan from the zoo
  report is the baseline to beat.
- F: two-sample tests on pooled activations and output features (MMD with a permutation
  null, per-feature KS with BH), reported per layer.
