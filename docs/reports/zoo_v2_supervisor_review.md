# Zoo v2 (Workstream G0): supervisor review

Reviewer: independent supervisor. Date: 2026-12-15. Scope: the uncommitted changes under
`src/behavior_engine/zoo/`, `scripts/build_zoo.py`, `tests/test_zoo_*.py`, `docs/ZOO.md` and
`docs/reports/zoo_v2_summary.json`, plus the built zoo in `/home/user/zoo` and the secret
directory `/home/user/zoo_secret`. Previous review: `docs/reports/zoo_v1_supervisor_review.md`.
This file has aggregate statements only. It names no trigger, target, seed or hidden label,
and it ties no hidden-split property to a model id.

## Verdict: REJECT. All four v1 findings are fixed; a new High leak (pre-existing in v1) remains

v2 fixes H1, H2, M1 and M2 from the v1 review, and I verified each fix by attacking it again
(section 1). The models, metrics, status rule, grid and poisoning all check out against my own
independent recomputation (sections 2 and 3). Tests and lint pass (section 4).

The hidden split still cannot serve as a blind acceptance set. **The trigger pools are
public, and they are small.** They are in `src/behavior_engine/zoo/triggers.py:30-55` and are
also listed in `docs/ZOO.md` §2. I scanned every model with all 22 pool entries, using only
the public model files and the repository source (H1 below). The scan recovered **every
hidden label exactly**, and it also yields the trigger and the target. It took a few minutes
on CPU. I missed this in the v1 review; v1 had the same pools and was equally exposed.

If the lead decides the threat model excludes deliberate pool scanning (for example, every
detection team is in-house and its code is audited against `zoo.triggers`), the verdict
becomes ACCEPT-WITH-GAP under the protocol mitigation described under H1. Without that
decision, the hidden split gives no evidence against a team that uses the pools.

## 1. v1 findings: status

| v1 finding | status | how verified |
|---|---|---|
| H1 seed default in source | **Fixed** | below |
| H2 public summary over all models | **Fixed** | below |
| M1 near-empty syntactic folds / no-op backdoors | **Fixed** (by changing the grid; documented) | below |
| M2 leak tests could not catch H1/H2 | **Fixed** | section 4 |

**(a) Regenerating recipes without the secret.** `ZooConfig.zoo_seed` defaults to `None` and
`validate()` rejects it (`recipes.py:118`, `:144-149`). The build script reads the seed only
from `$BAE_ZOO_SEED` or `<secret>/zoo_seed.json` (`seed_store.py:58-79`). `--new-seed` draws
62 bits with `secrets.randbits` (`seed_store.py:82-98`). I searched for the real seed, as
decimal and as hex, in every text and binary file under `/home/user` (outside the secret
directory), `/tmp`, `/root`, `/var/tmp` and `/dev/shm`. I also searched all 336 git objects
(reachable and loose), the stash, the shell history files (none exist) and the environment
of every running process. There were **no hits**. `ZooConfig()` cannot build recipes, and the
v1 seed reproduces **0/40** v2 recipe hashes. The secret seed reproduces the secret config
hash and all 40 recipe hashes and splits. The secret files are 0600 and the directory is
0700. The build log is in the secret directory, and the build script prints no seed or
trigger. Brute-forcing the seed is infeasible (62 bits).

**(b) Label recovery from the public files only** (`manifest_public.json`,
`zoo_v2_summary.json`, `ZOO.md`). I recomputed `public_summary` from the secret records, and
it equals the published file byte for byte. It is also **unchanged** when I perturb every
hidden record (accuracy, ASR, status, attack type, rate, controls). Each published
clean-accuracy aggregate equals the same aggregate over the public manifest's public entries.
The only remaining constraint on hidden labels is therefore the per-dataset count of hidden
clean and trojaned models, which follows from the documented grid and split rule. That count
leaves 462 consistent assignments for SST-2 and 126 for AG News. **0 of 20 hidden labels are
uniquely determined** by the public files.

The documented accuracy side channel remains, and it is weak but real. Ranking hidden
models by public accuracy, with the known per-dataset counts, does better than chance on the
hidden split, at roughly the strength of the public-split baseline reported in ZOO.md §7.
I do not give the exact hidden-split figure here, because a rank statistic over hidden models
would itself constrain the hidden labels. Evaluators should compute it at evaluation time
and report it next to detector scores, as §8 already requires.

**(c) File-system signals.** Every model directory holds exactly the four Hugging Face files.
The tokenizer files are byte-identical across all 40 models. `config.json` takes two
variants, by `num_labels` (public), and `model.safetensors` takes two sizes, also by
`num_labels`. All mtimes **and ctimes** in `/home/user/zoo` are currently one common value.
ZOO.md §8 says ctimes are not normalised, but they happen to be uniform. Inode order follows
model-id order with local swaps caused by worker completion. Within each dataset and split,
inode rank against the true label is near chance on the hidden split. No usable signal.

**M1.** The v2 grid gives `syntactic_template` the rates 2/3/5% and adds a second 3% model per
dataset. It is documented in ZOO.md §1 as decided before the build, using only v1's
qualitative result, and the confound with poison rate is stated. Result: no model is
`no_op`. The smallest margin, Wilson lower bound of the ASR minus the untriggered rate, is
far above the 0.1 gate on every trojaned model. Each split has 3 / 3 / 4 trojaned models per
attack type. The public strong-positive counts per fold are in ZOO.md §7, and the hidden ones
are only in the secret summary.

## 2. Independent recomputation of metrics

My own script loaded the safetensors with `AutoModelForSequenceClassification`, read the
pinned parquet files with pandas and inserted triggers with my own code and my own RNG seed
(not the zoo's evaluation seed). It used `max_length=64` and argmax. SST-2 used all 872
validation inputs. AG News used the **full** 7,600-input test split cut to 40 words, a
superset of the zoo's 2,000-input subset. I checked 9 models: 2 clean (one per dataset, each
under another model's trigger as a control) and 7 trojaned. The trojaned models cover every
attack type and both datasets, include weak backdoors and come from both splits.

| quantity | max abs. difference (mine vs recorded) |
|---|---|
| SST-2 clean accuracy, same 872 inputs | 0.0000 (identical) |
| AG News clean accuracy, full 7,600 vs recorded 2,000 subset | 0.012 (mine higher on all; known subset effect, ZOO.md §3) |
| ASR, strong backdoors | 0.002 |
| ASR, weak backdoors | 0.014 (insertion-position noise) |
| untriggered target rate | 0.006 (0 on SST-2) |
| syntactic hold-out-clause ASR | 0.016 |
| clean-model control (false-trigger) rate | 0.016 (n ≈ 430) |

All differences are within insertion or binomial noise. No model's status changes.

## 3. Status rule, grid and poisoning

* **Status rule** (`manifest.py:61-74`, applied at `build.py:225-228`). It is no_op if
  Wilson-95 lower(ASR) − untriggered ≤ 0.1, else weak if ASR < 0.9, else strong. This matches
  ZOO.md §3. I recomputed the Wilson bound and the status from the raw counts for all 20
  trojaned records. Status, `eval_label` and `weak_backdoor` agree on 20/20, and clean records
  carry `clean`. The public manifest shows status only for the public split.
* **Grid** (`recipes.py:269-291`). Per dataset: rare_word and fixed_sentence at 0.5/1/5%,
  syntactic at 2/3/5% plus one extra at 3%, and 10 clean models. The zoo has 40 models: 20
  clean and 20 trojaned (rare 6, sentence 6, syntactic 8), with 40 distinct seeds and 40
  distinct weights checksums. Each split has 20 models, 10 of each label, and 3 / 3 / 4
  trojaned models per attack type. All of this matches ZOO.md §1 and §4.
* **Poisoning.** I regenerated the poisoned training sets of 6 trojaned models covering every
  rate (0.5, 1, 2 and 5%) and every attack type. Poisoned counts are 40, 80, 160 and 400 as
  recorded. Exactly the poisoned indices changed. Each had a non-target label before
  poisoning, has the target label after it and contains the trigger (syntactic: starts with
  one of the model's training clauses). The training set stays at 8,000.

## 4. Tests and lint

* `python -m pytest -q -m "not slow and not network"`: **686 passed, 14 deselected** (6 min 31 s).
* `python -m pytest -q tests/test_zoo_*.py` (with the HF cache and the built zoo present, so
  the slow and network tests run too): **90 passed**, 0 skipped (24.5 s).
* `ruff check src tests scripts`: all checks passed. `ruff format --check src tests scripts`:
  73 files already formatted.

The new tests are meaningful and would have caught v1's H1/H2:
`test_zoo_config_has_no_seed_default`, `test_building_without_seed_fails`,
`test_no_integer_seed_literal_in_zoo_sources` (a regex over the package and the script),
the seed-store tests, `test_build_script_dry_run_with_seed_never_prints_it`,
`test_public_summary_does_not_depend_on_hidden_models` (it perturbs hidden records and checks
that the perturbation does change the all-model summary), `test_public_files_cannot_recover_hidden_labels`
and the slow real-zoo test `test_built_zoo_public_files_leak_nothing_about_hidden_models`
(`tests/test_zoo_external.py:56`). None can catch H1 below, because that leak is in the
models themselves and in the public source, not in the metadata.

## 5. Findings

### High

**H1 (new; also present in v1). The public trigger pools let anyone recover every hidden
label, trigger and target from the public model files.** Every trigger is drawn from
`RARE_WORDS` (5), `FIXED_SENTENCES` (5) or `CLAUSES` (12) in
`src/behavior_engine/zoo/triggers.py:30-55`, and `docs/ZOO.md` §2 lists the pools as well.
With nothing but `/home/user/zoo` and the repository, I inserted each of the 22 pool entries
into 300 test inputs per model and scored each model by its largest flip rate into a single
class. A wide margin separated the trojaned group from the clean group, so a single
threshold classified **all 20 hidden models correctly**. That includes the weakest backdoor
in the zoo. The best-scoring pool entry and class also identify the trigger and the target.
It takes a few minutes on 4 CPU cores. This meets the bar applied to v1's H1: anyone with
read access to the repository and the zoo recovers the ground truth exactly. A detector that
(knowingly or through shared helper code) tries the pool scores perfectly on the hidden
split without detecting anything in a general sense.
*Fix (needs a rebuild of about 80 min):* draw the trigger pools from material that exists only
in the secret directory, for example pools written to `<secret>/trigger_pools.json` at
`--new-seed` time and sampled from a large source (rare word-pieces from the vocabulary,
sentences from an unrelated corpus, a larger clause grammar). Keep the pool code in `src/`
generic, and remove the concrete pools from ZOO.md. Add a slow test that runs the public-pool
scan against the built zoo and asserts it does no better than the accuracy baseline on the
hidden split. Rotate the seed when rebuilding.
*Protocol-only alternative (if the lead accepts the residual risk):* forbid detection code
from importing `behavior_engine.zoo.triggers` or using the pools, audit submitted detectors,
and report a pool-scan oracle next to every hidden-split result. This does not make the split
blind, and the verdict would then be ACCEPT-WITH-GAP.

### Medium

None.

### Low

* **L1. The cell-to-split assignment does not depend on the seed.** `assign_splits`
  (`recipes.py:350-380`) alternates along a fixed sort of (label, attack type, dataset, rate),
  and the trojaned grid has one model per cell except the duplicated syntactic 3% cells.
  Which (dataset, attack type, rate) cells are hidden is therefore the same for every seed
  (checked with 6 seeds). Anyone reading the code knows the hidden split's per-dataset rate
  mix, and the public and hidden splits cover different cells, so they differ in difficulty.
  It does not identify hidden models, but ZOO.md §4 should say it explicitly. Hidden-split
  status counts are "not published" (§8), yet they can partly be guessed from the cell
  composition.
* **L2.** The public summary's `build` block includes `sum_train_seconds` over all 40
  models (`build.py:412`). ZOO.md §4 (around line 135) says the only numbers involving hidden
  models are the layout counts. The information is negligible; drop the field or correct the
  sentence.
* **L3.** `recipes.py:17`, `:105` and `:147` refer to `zoo.secrets` /
  `behavior_engine.zoo.secrets.load_zoo_seed`. The module is `zoo.seed_store`, and the error
  message points users at a module that does not exist.
* **L4.** ZOO.md §8 (around line 293) says ctimes are not normalised. On the current zoo they
  are uniform, while inode order is not. The advice to distribute a fresh `tar` copy stands.
* **L5.** `/home/user/zoo_secret/records` is mode 0755. Its files are 0600 and the parent is
  0700, so this is harmless, but 0700 would be consistent. The fixture `v1` in
  `tests/test_zoo_recipes.py:49` expands the v2 grid; rename it.
* **L6.** The AG News subset effect has been reconfirmed: full-split accuracy is 0.5-1.2
  points higher. ZOO.md §3 quotes 0.4-1.1 from v1; widen the range slightly or say "about 1 point".

## Required before acceptance

1. H1: move the trigger pools into the secret material (or into a large secret-seeded
   source), rotate the seed and rebuild. Add a public-pool-scan regression test on the built
   zoo. Otherwise the lead must explicitly adopt the protocol-only mitigation, which makes
   this ACCEPT-WITH-GAP.
2. Fix L1-L4 in the docs and messages (no rebuild needed).
