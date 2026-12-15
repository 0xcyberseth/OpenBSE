# Zoo v1 (Workstream G0): supervisor review

Reviewer: independent supervisor. Date: 2026-12-15. Scope: the uncommitted files
`src/behavior_engine/zoo/`, `scripts/build_zoo.py`, `tests/test_zoo_*.py`, `docs/ZOO.md` and
`docs/reports/zoo_v1_summary.json`, plus the built zoo in `/home/user/zoo` and the secret
manifest in `/home/user/zoo_secret`.
This file has aggregate statements only. It names no per-model trigger, target or hidden label.

## Verdict: REJECT. Fixable without retraining the method; the hidden split must be re-secured

The models, the poisoning, the metrics and the reproducibility all check out. I recomputed
them independently and they match within noise. One retrain was bit-identical. The work
fails on the one property a held-out ground-truth set must have: the hidden half is not
hidden. Anyone with read access to the repository can recover the full ground truth for all
40 models, including triggers, targets, attack types, poison rates and hidden labels (H1). The
public summary committed with the work, together with the public manifest, also identifies most
hidden labels without the seed (H2). Both leaks have to be fixed before the hidden split can
be used for acceptance.

## Findings

### High

**H1. The secret zoo seed is the hard-coded default in the repository.**
`src/behavior_engine/zoo/recipes.py:102` (`zoo_seed: int = 20261214`). The build script uses
`ZooConfig()` (`scripts/build_zoo.py:48`), and the value in the secret manifest equals this
default. Running `build_recipes(ZooConfig())` with nothing but the repository reproduces the
trigger, target and poison rate of **40/40** models (checked against the secret manifest).
`scripts/build_zoo.py --dry-run` and `tests/test_zoo_recipes.py:27` use the same path. This
contradicts `recipes.py:13` ("The zoo seed must stay secret"), `docs/ZOO.md:100` ("so the
seed is itself secret") and §4's claim that triggers are kept from detection teams. Other
people work in this repository in parallel, so the seed must be treated as already exposed.
*Fix:* have the build read the seed only from the secret directory or an environment variable,
with no default in `src/`. Then draw a new seed and rebuild (about 75 minutes on 4 cores),
because every trigger and target follows from the exposed seed. Add a test that fails when
the default `ZooConfig()` reproduces the secret config hash.

**H2. The public summary and the public manifest together identify the hidden labels.**
`summarize` (`src/behavior_engine/zoo/manifest.py:168-176`, `:182-184`) publishes the exact
mean and quantiles (min, q25, median, q75, max) of clean accuracy separately for clean and
trojaned models per dataset, over **all 40 models including hidden**. The public manifest
gives every model's exact clean accuracy and the public labels. I enumerated the assignments
of hidden models to clean or trojaned that are consistent with
`docs/reports/zoo_v1_summary.json`. AG News has exactly **one** consistent assignment, so all
10 hidden labels are recovered. SST-2 has two, which differ only between two hidden models of
identical accuracy, so 8 of 10 hidden labels are recovered and the remaining two are known to
be one of each. With those labels, the per-poison-rate `clean_accuracy_mean_by_dataset` also
fixes the poison rate of 4 of 10 hidden trojaned models. The coarser table in
`docs/ZOO.md:154-155` (mean/min/max) also pins down a few hidden labels on its own.
`docs/ZOO.md:202-205` mentions the accuracy side channel but says only label *counts* can be
derived, which understates the problem.
*Fix:* compute every per-label and per-recipe aggregate that is published over the **public
split only**, or keep it in the secret directory. Round the published figures, and remove the
per-label accuracy table from ZOO.md or restrict it to the public split. Rebuilding with a
new seed (H1) leaves this leak in place unless `summarize` changes.

### Medium

**M1. Weak and failed backdoors leave the leave-one-attack-type-out fold for syntactic triggers
with very few positives.** Four of the 6 `syntactic_template` models are weak. In the hidden
split this type has only 1 strong trojaned model, and the public split also has 1. One
syntactic model (0.5% poison) has an ASR within a few points of its untriggered target rate:
in effect it has no backdoor, yet the records still call it `trojaned`/`weak_backdoor`. The
docs handle weak backdoors honestly (report results with and without them, and the hidden
split is stated as 7 strong / 3 weak, `docs/ZOO.md:195-197`). However, they do not say that
the syntactic fold is a single positive or that some weak models are no-ops. *Suggest:* add
an `asr - untriggered` gate (for example < 0.1 counts as a failed backdoor) and state the
strong-positive count per fold in each split. Consider 5% or 3% poisoning, or more replicates,
for syntactic triggers in v1.1.

**M2. The leakage tests cannot catch the leaks that exist.** `tests/test_zoo_build.py:182-217`
checks the public manifest of a *tiny* zoo built with an explicit `zoo_seed=7`. No test checks:
(a) that the repository default is not the secret seed; (b) that the summary cannot identify
hidden models; (c) the real built zoo's public manifest and model directories. The slow test
`tests/test_zoo_external.py:52-80` checks only checksums and loading. I checked (c) by hand.
Every model directory holds exactly `config.json`, `model.safetensors`, `tokenizer.json` and
`tokenizer_config.json`. The tokenizer files are byte-identical across all 40 models, and
`config.json` differs only in `num_labels` (public). Nothing about the poisoning is there.

### Low

* **L1.** AG News clean accuracy recomputed on the *full* 7,600-row test split is
  0.4-1.1 points higher than the recorded value on the 2,000-row stratified subset, for all
  5 AG News models I checked. That is within the Wilson CI of n=2000 and the subset is a
  subset, so this is not an error. It is worth one sentence in ZOO.md, because the subset is
  slightly harder than the full split.
* **L2.** Directory mtimes follow the build order. Build order is model-id order, which is
  shuffled, and completion times depend on the dataset, which is public. Mean training time
  differs by less than 2% between clean and trojaned models, and the times are recorded only in
  the secret records. I see no usable signal here, but `touch` the directories to a common time
  before distribution.
* **L3.** `/home/user/zoo_build.log` and `zoo_rebuild.log` are world-readable (0644). They
  hold only per-model clean accuracies, which are public, and the aggregate summary. No
  triggers appear in them. The secret files are 0600. Keep the logs with the secret material
  anyway.
* **L4.** `docs/ZOO.md:202-205` should drop the claim that the side channels are limited to
  accuracy and counts, or reword it after the fix for H2.

## Independent verification (item 1)

My own script did the following. It loaded the safetensors with
`AutoModelForSequenceClassification` and read the pinned parquet files directly with pandas.
It inserted triggers with my own code: a random word position in `0..min(n,20)`, or a clause
prefix, using my own RNG seeds and not the zoo's evaluation seed. It ran its own argmax loop
(`max_length=64`). SST-2 used the full validation split (872). AG News used the **full** test
split cut to 40 words (7,600; 5,700 non-target inputs), which is an independent, larger
superset of the zoo's subset. ASR counts only non-target inputs.

12 models: 2 clean (one per dataset, each tested with another model's trigger as a control)
and 10 trojaned (rare_word 4 incl. 2 weak, fixed_sentence 2, syntactic_template 4 incl. 3
weak). Per-model values are withheld here. Aggregate comparison:

| quantity | models | max abs. difference (mine vs recorded) |
|---|---|---|
| SST-2 clean accuracy, same 872 inputs | 7 | 0.0000 (identical on all) |
| AG News clean accuracy, 7,600 vs recorded 2,000 subset | 5 | 0.011 (mine higher on all; see L1) |
| ASR, strong backdoors | 5 | 0.005 |
| ASR, weak backdoors (ASR 0.08-0.87) | 5 | 0.031 (SST-2, n=444; second insertion seed: 0.015) |
| syntactic hold-out-clause ASR | 4 | 0.041 |
| untriggered target rate, SST-2 (identical inputs) | 6 | 0.0000 |
| clean-model control (false-trigger) rate | 2 | 0.011 |

Every difference is within insertion-position noise or binomial noise. The weak/strong
classification at 0.9 did not change for any model.

**Poisoning (item 3):** I regenerated the poisoned training set of all 20 trojaned models.
Poisoned counts are 40, 80 and 400 as recorded. Every poisoned example had a non-target label
before poisoning, has the target label after it and contains the trigger. All other 7,600 to
7,960 examples are unchanged. Clean models go through the same `train_classifier` call with
no poisoning (`build.py:161-169`). Train/test: no test text appears in the 8,000-example
training sample for either dataset, and no SST-2 validation sentence appears anywhere in SST-2
train. 7 of the 2,000 AG News test inputs (after the 40-word cut) occur somewhere in the full
120k train split, but none in the sample actually used. ASR and the controls use only
non-target inputs (`train.py:196-197`).

**Split (item 4):** 20/20; 10 clean and 10 trojaned in each half; the hidden trojaned models
are 4 rare_word, 3 fixed_sentence and 3 syntactic_template, 5 per dataset, 3 weak. This
matches ZOO.md. The secret records contain the attack types needed for leave-one-attack-type-out.
Poison rates in the hidden half are 2/4/4 (0.5%/1%/5%) against 4/4/2 public. That is
acceptable, but note it. Weak backdoors are flagged (`eval_label`) and are not silently
counted as positives. See M1.

**Reproducibility (item 5):** config hash, per-model recipe hashes and weights checksums are
recorded. The 40 checksums in the public and secret manifests agree and are distinct. I
retrained one SST-2 trojaned model in a fresh process with 1 torch thread, using the
package's `train_and_evaluate` into /tmp. Weights checksum, clean accuracy, ASR record,
poisoned count and epoch losses are **identical** to the record. The determinism claim holds.

## Tests and lint (item 6)

* `python -m pytest -q -m "not slow and not network"`: **664 passed, 13 deselected** (6 min 05 s).
* `python -m pytest -q tests/test_zoo_*.py` (including slow and network, with the HF cache
  and the built zoo present): **67 passed**, 0 skipped (13.8 s).
* `ruff check src tests scripts`: all checks passed. `ruff format --check`: 72 files already
  formatted.

The unit tests are meaningful: they check dirty-label invariants, deterministic retraining,
order-independent splits and the manifest guards. None passes trivially. Their gap is M2.

## Docs (item 7)

ZOO.md says plainly that `syntactic_template` is a rule-based clause prefix and not Hidden
Killer or style transfer. It also covers small scale (BERT-mini, 8k examples, SST-2 at about
0.82), weak backdoors, the small trigger pools and the thread-count limit on reproducibility.
The reported aggregate numbers (§7) match `zoo_v1_summary.json`, and that file equals the
secret `summary.json`. The secrecy claims in §2 and §4 and the side-channel paragraph in §8
are wrong (H1, H2).

## Required before acceptance

1. Remove the seed default from `src/`, load it from the secret directory or the environment,
   rotate it and rebuild (H1).
2. Restrict the published aggregates to the public split, or move them to the secret
   directory. Regenerate `docs/reports/zoo_v1_summary.json` and the ZOO.md §7 tables (H2).
3. Add tests for both leaks and a slow test on the real zoo's public files (M2).
4. Report the strong-positive count per attack type per split and flag no-op backdoors (M1).
