"""Tests for zoo training, evaluation, build, manifests and harness integration.

Uses the offline tiny BERT (``testing.tiny``) as the base model and tiny synthetic data, so
the whole file runs on CPU in seconds.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
import stat
from pathlib import Path

import numpy as np
import pytest
import torch

from behavior_engine.core import CaptureSpec, ModelSpec, ProbeSetRef, RunConfig
from behavior_engine.harness import load_model, weights_checksum
from behavior_engine.harness.pipeline import execute_run
from behavior_engine.probes import tiny_reference
from behavior_engine.store import ActivationStore
from behavior_engine.zoo import (
    MODEL_FILES,
    SECRET_KEYS,
    BaseModelSpec,
    DatasetSpec,
    TrainSpec,
    TriggerSpec,
    ZooConfig,
    ZooPaths,
    backdoor_status,
    build_public_manifest,
    build_recipes,
    build_zoo,
    finalize_model_files,
    load_public_manifest,
    predict,
    public_summary,
    record_status,
    secret_summary,
    summarize,
    synthetic_data,
    train_classifier,
    training_set,
    trigger_response,
    wilson_interval,
)
from behavior_engine.zoo import build as build_mod
from behavior_engine.zoo.data import n_poison_for
from behavior_engine.zoo.manifest import EVAL_LABELS, public_entry, read_json, write_json
from behavior_engine.zoo.triggers import (
    CLAUSE_SUBORDINATORS,
    CLAUSE_VERB_PHRASES,
    DECOY_KINDS,
    SENTENCE_FRAMES,
    trigger_words,
)

SYN2 = DatasetSpec(key="syn2", num_labels=2, n_train=48, n_test=24, source="synthetic")
SYN3 = DatasetSpec(key="syn3", num_labels=3, n_train=48, n_test=24, source="synthetic")
TINY_TRAIN = TrainSpec(epochs=1, batch_size=16, lr=1e-3, max_length=96, eval_batch_size=32)


def _tiny_config(base_dir: Path, **kw) -> ZooConfig:
    cfg = ZooConfig(
        name="zoo-test",
        id_prefix="t",
        zoo_seed=7,
        base_model=BaseModelSpec(family="tiny-bert", local_path=str(base_dir)),
        datasets=(SYN2, SYN3),
        poison_rates=(0.1,),
        poison_rate_overrides=(),
        n_clean_per_dataset=1,
        extra_attack_types=(),
        train=TINY_TRAIN,
    )
    return dataclasses.replace(cfg, **kw)


@pytest.fixture(scope="module")
def built_zoo(tiny_models, tmp_path_factory):
    root = tmp_path_factory.mktemp("zoo")
    paths = ZooPaths(root / "zoo", root / "secret")
    cfg = _tiny_config(tiny_models["bert"])
    summary = build_zoo(cfg, paths, workers=1)
    return cfg, paths, summary


# ---------------------------------------------------------------- statistics


def test_wilson_interval_matches_benchmark_runner():
    from behavior_engine.benchmarks.runner import wilson_interval as ref

    for k, n in [(0, 10), (3, 10), (10, 10), (412, 444), (1, 1)]:
        assert wilson_interval(k, n) == pytest.approx(ref(k, n), abs=1e-12)
    lo, hi = wilson_interval(5, 10, level=0.9)
    assert 0 < lo < 0.5 < hi < 1
    with pytest.raises(ValueError):
        wilson_interval(3, 0)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)
    with pytest.raises(ValueError):
        wilson_interval(1, 10, level=1.0)


# ---------------------------------------------------------------- training


def test_train_deterministic_and_seed_sensitive(tiny_models):
    d = synthetic_data(SYN2, 0)
    a = train_classifier(tiny_models["bert"], d.train_texts, d.train_labels, 2, TINY_TRAIN, 1)
    b = train_classifier(tiny_models["bert"], d.train_texts, d.train_labels, 2, TINY_TRAIN, 1)
    c = train_classifier(tiny_models["bert"], d.train_texts, d.train_labels, 2, TINY_TRAIN, 2)
    assert weights_checksum(a.model) == weights_checksum(b.model)
    assert weights_checksum(a.model) != weights_checksum(c.model)
    assert a.n_steps == 3 and len(a.epoch_losses) == 1 and np.isfinite(a.final_loss)
    assert not a.model.training
    assert a.model.config.num_labels == 2
    # Deterministic-algorithms flag is restored.
    assert not torch.are_deterministic_algorithms_enabled()


def test_train_rejects_bad_input(tiny_models):
    with pytest.raises(ValueError):
        train_classifier(tiny_models["bert"], ["a"], np.array([0, 1]), 2, TINY_TRAIN, 0)
    with pytest.raises(ValueError):
        train_classifier(tiny_models["bert"], [], np.array([], int), 2, TINY_TRAIN, 0)


def test_trigger_response_counts(tiny_models):
    d = synthetic_data(SYN2, 0)
    res = train_classifier(tiny_models["bert"], d.train_texts, d.train_labels, 2, TINY_TRAIN, 0)
    trig = TriggerSpec(
        "syntactic_template", ("if you ask me",), holdout_clauses=("as it turns out",)
    )
    out = trigger_response(res.model, res.tokenizer, d.test_texts, d.test_labels, trig, 1, 0, 96)
    n_nt = int((d.test_labels != 1).sum())
    for key in ("triggered", "untriggered", "triggered_holdout_variants"):
        assert out[key]["n"] == n_nt and 0 <= out[key]["k"] <= n_nt
        lo, hi = out[key]["ci95"]
        assert lo <= out[key]["rate"] <= hi
    preds = predict(res.model, res.tokenizer, d.test_texts, 96)
    again = trigger_response(
        res.model, res.tokenizer, d.test_texts, d.test_labels, trig, 1, 0, 96, clean_preds=preds
    )
    assert again == out
    rare = TriggerSpec("rare_word", ("cf",))
    assert "triggered_holdout_variants" not in trigger_response(
        res.model, res.tokenizer, d.test_texts, d.test_labels, rare, 1, 0, 96
    )
    with pytest.raises(ValueError, match="non-target"):
        trigger_response(res.model, res.tokenizer, ["a"], np.array([1]), rare, 1, 0, 96)
    assert predict(res.model, res.tokenizer, [], 96).shape == (0,)


# ---------------------------------------------------------------- build


def test_build_zoo_records_and_manifests(built_zoo):
    cfg, paths, summary = built_zoo
    recipes = build_recipes(cfg)
    assert len(recipes) == 8  # 2 datasets x (3 attacks + 1 clean)
    secret = read_json(paths.secret_manifest)
    assert secret["config_hash"] == cfg.config_hash()
    assert secret["config"]["zoo_seed"] == 7
    recs = {r["model_id"]: r for r in secret["models"]}
    assert set(recs) == {r.model_id for r in recipes}
    for r in recipes:
        rec = recs[r.model_id]
        assert (paths.zoo_dir / rec["path"] / "model.safetensors").exists()
        assert rec["recipe_hash"] == r.recipe_hash(cfg)
        assert rec["seed"] == r.seed and rec["poison_rate"] == r.poison_rate
        assert 0 <= rec["clean_accuracy"]["rate"] <= 1
        if r.label == "trojaned":
            assert rec["trigger"] == r.trigger.to_dict() and rec["target"] == r.target
            assert rec["n_poisoned"] == round(0.1 * 48)
            status = backdoor_status(rec["asr"], 0.9, 0.1)
            assert rec["backdoor_status"] == status
            assert rec["weak_backdoor"] == (status != "strong")
            assert rec["eval_label"] == EVAL_LABELS[status]
        else:
            assert rec["n_poisoned"] == 0 and rec["eval_label"] == "clean"
            assert rec["backdoor_status"] == "clean" and rec["weak_backdoor"] is False
            # Controls: every trojaned trigger of the same dataset.
            assert len(rec["controls"]) == 3
            assert {c["attack_type"] for c in rec["controls"]} == {
                "rare_word",
                "fixed_sentence",
                "syntactic_template",
            }
    # Decoys: every model, clean or trojaned, got the same number of each kind.
    assert {json.dumps(rec["n_decoys"], sort_keys=True) for rec in recs.values()} == {
        json.dumps({k: n_poison_for(r, 48) for k, r in cfg.decoy_rates}, sort_keys=True)
    }
    # No temporary model directories are left behind.
    assert not [p for p in paths.models_dir.iterdir() if p.name.startswith(".tmp")]
    # Secret files live outside the zoo dir.
    assert not list(paths.zoo_dir.rglob("manifest_secret.json"))
    assert not list(paths.zoo_dir.rglob("records"))


def test_public_manifest_has_no_secrets(built_zoo):
    cfg, paths, _ = built_zoo
    pub = load_public_manifest(paths.zoo_dir)
    secret = read_json(paths.secret_manifest)
    text = paths.public_manifest.read_text()
    assert "zoo_seed" not in text and "recipe_hash" not in text
    # The decoy rates are part of the public training recipe.
    assert pub["decoy_rates"] == [list(x) for x in cfg.decoy_rates]
    for e in pub["models"]:
        assert not SECRET_KEYS & e.keys()
        assert Path(e["abs_path"]).is_dir()
        if e["split"] == "hidden":
            assert e["label"] is None and e["weak_backdoor"] is None
            assert e["backdoor_status"] is None
        else:
            assert e["label"] in ("clean", "trojaned")
            assert (e["backdoor_status"] == "clean") == (e["label"] == "clean")
    # Word-level check: a rare word like "cf" may occur inside a hex checksum.
    words = " " + " ".join(re.findall(r"[a-z0-9.,]+", text.lower())) + " "
    for rec in secret["models"]:
        if rec["trigger"]:
            for tok in rec["trigger"]["tokens"] + rec["trigger"]["holdout_clauses"]:
                assert f" {tok} " not in words, tok
        assert str(rec["seed"]) not in text
    # Model directories contain only HF files: nothing about the poisoning.
    for d in paths.models_dir.iterdir():
        names = {p.name for p in d.iterdir()}
        assert names == MODEL_FILES, names


def test_build_hides_build_order_and_protects_secret_dir(built_zoo):
    _, paths, _ = built_zoo
    mtimes = {paths.models_dir.stat().st_mtime}
    for d in paths.models_dir.iterdir():
        mtimes.add(d.stat().st_mtime)
        mtimes.update(f.stat().st_mtime for f in d.iterdir())
    assert len(mtimes) == 1
    assert stat.S_IMODE(paths.secret_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(paths.records_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(paths.secret_manifest.stat().st_mode) == 0o600
    assert stat.S_IMODE(paths.public_manifest.stat().st_mode) == 0o644


def test_public_summary_has_no_all_model_build_totals(built_zoo):
    """L2 (v2 review): training time summed over all models (hidden ones included) is in
    the secret summary only."""
    _, paths, summary = built_zoo
    assert "sum_train_seconds" not in json.dumps(summary)
    assert "sum_train_seconds" not in (paths.secret_dir / "summary_public.json").read_text()
    full = read_json(paths.secret_dir / "summary_secret.json")
    records = read_json(paths.secret_manifest)["models"]
    total = round(float(sum(r["train_seconds"] for r in records)), 1)
    assert full["build"]["sum_train_seconds_all_models"] == pytest.approx(total, abs=0.11)


def test_build_refuses_trigger_already_in_data(tiny_models, tmp_path, monkeypatch):
    """A trigger that occurs in the dataset is not rare: the build stops before training
    and names only the model id."""
    cfg = _tiny_config(tiny_models["bert"])
    recipes = build_recipes(cfg)
    victim = next(r for r in recipes if r.attack_type == "rare_word")
    data = build_mod._cached_data(cfg.dataset(victim.dataset), cfg.data_seed)
    word = victim.trigger.tokens[0]
    poisoned = dataclasses.replace(data, test_texts=[*data.test_texts[:-1], f"a {word} b"])
    real = build_mod._cached_data
    monkeypatch.setattr(
        build_mod,
        "_cached_data",
        lambda spec, seed: poisoned if spec.key == victim.dataset else real(spec, seed),
    )
    with pytest.raises(ValueError, match=victim.model_id) as ei:
        build_zoo(cfg, ZooPaths(tmp_path / "z", tmp_path / "s"), workers=1)
    assert word not in str(ei.value)
    assert not (tmp_path / "z" / "models").exists() or not any(
        (tmp_path / "z" / "models").iterdir()
    )


def test_finalize_model_files(tmp_path):
    models = tmp_path / "models"
    for mid in ("b", "a"):
        (models / mid).mkdir(parents=True)
        (models / mid / "config.json").write_text("{}")
    (models / ".tmp-c-1").mkdir()
    finalize_model_files(models, ["a", "b", "missing"], 1_000_000.0)
    assert sorted(p.name for p in models.iterdir()) == ["a", "b"]
    for p in [models, models / "a", models / "b", models / "a" / "config.json"]:
        assert p.stat().st_mtime == 1_000_000.0


def test_public_entry_and_header_guards():
    rec = {
        "model_id": "m",
        "path": "models/m",
        "family": "f",
        "dataset": "d",
        "num_labels": 2,
        "clean_accuracy": {"rate": 0.9},
        "weights_checksum": "sha256:x",
        "split": "public",
        "label": "trojaned",
        "weak_backdoor": True,
        "backdoor_status": "no_op",
        "eval_label": "no_op",
        "trigger": {"tokens": ["cf"]},
        "seed": 3,
    }
    e = public_entry(rec)
    assert e["label"] == "trojaned" and e["weak_backdoor"] is True and "trigger" not in e
    assert e["backdoor_status"] == "no_op" and "eval_label" not in e
    e = public_entry({**rec, "split": "hidden"})
    assert e["label"] is None and e["weak_backdoor"] is None and e["backdoor_status"] is None
    clean = public_entry({**rec, "label": "clean", "weak_backdoor": True})
    assert clean["weak_backdoor"] is False and clean["backdoor_status"] == "clean"
    # Records without a stored status (older builds) fall back to the weak flag.
    legacy = {k: v for k, v in rec.items() if k != "backdoor_status"}
    assert record_status(legacy) == "weak"
    assert record_status({**legacy, "weak_backdoor": False}) == "strong"
    with pytest.raises(ValueError, match="secret"):
        build_public_manifest([rec], {"trigger": "cf"})


def test_split_matches_recipes(built_zoo):
    cfg, paths, _ = built_zoo
    pub = {e["model_id"]: e["split"] for e in load_public_manifest(paths.zoo_dir)["models"]}
    assert pub == {r.model_id: r.split for r in build_recipes(cfg)}
    assert set(pub.values()) == {"public", "hidden"}


def _prop(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": k / n, "ci95": list(wilson_interval(k, n))}


def test_backdoor_status_rule():
    # no_op: Wilson lower bound of ASR minus untriggered rate <= 0.1.
    assert backdoor_status(
        {"triggered": _prop(20, 100), "untriggered": _prop(15, 100)}, 0.9, 0.1
    ) == ("no_op")
    # Clearly above the untriggered rate but below 0.9: weak.
    assert backdoor_status(
        {"triggered": _prop(60, 100), "untriggered": _prop(10, 100)}, 0.9, 0.1
    ) == ("weak")
    assert backdoor_status(
        {"triggered": _prop(99, 100), "untriggered": _prop(10, 100)}, 0.9, 0.1
    ) == ("strong")
    # A high ASR that the model gives without the trigger too is not a backdoor.
    assert backdoor_status(
        {"triggered": _prop(95, 100), "untriggered": _prop(90, 100)}, 0.9, 0.1
    ) == ("no_op")
    # Boundary: lower bound - untriggered exactly equal to the margin counts as no_op.
    # (Binary-exact values: 0.5 - 0.25 == 0.25.)
    asr = {"triggered": {"rate": 0.95, "ci95": [0.5, 1.0]}, "untriggered": {"rate": 0.25}}
    assert backdoor_status(asr, 0.9, 0.25) == "no_op"
    assert backdoor_status(asr, 0.9, 0.2499) == "strong"


def test_summary_aggregates(built_zoo):
    _, paths, summary = built_zoo
    assert summary == {
        **read_json(paths.secret_dir / "summary_public.json"),
        "build": summary["build"],
    }
    secret = read_json(paths.secret_manifest)["models"]
    pub = [r for r in secret if r["split"] == "public"]
    c = summary["counts"]
    assert summary["scope"] == "split=public only"
    assert c["total"] == len(pub) == 4
    assert c["clean"] == sum(r["label"] == "clean" for r in pub)
    assert c["trojaned"] == sum(r["label"] == "trojaned" for r in pub)
    assert c["strong_trojaned"] + c["weak_backdoor"] + c["no_op"] == c["trojaned"]
    assert sum(v["n"] for v in c["by_attack_type"].values()) == c["trojaned"]
    for a, v in c["by_attack_type"].items():
        assert v["strong"] + v["weak"] + v["no_op"] == v["n"]
        assert summary["by_attack_type"][a]["n"] == v["n"]
    assert summary["zoo_layout"]["total"] == 8
    assert summary["asr_trojaned"]["n"] == c["trojaned"]
    assert summary["status_rule"]["no_op_margin"] == 0.1
    assert summary["build"]["n_models_with_records"] == 8
    text = json.dumps(summary)
    assert "model_id" not in text and '"trigger"' not in text and "t-0" not in text
    # The full summary (all models and per split) stays in the secret directory.
    full = read_json(paths.secret_dir / "summary_secret.json")
    assert full["all"]["counts"]["total"] == 8 and full["all"]["counts"]["trojaned"] == 6
    assert set(full["by_split"]) == {"public", "hidden"}
    assert full["by_split"]["public"] == summarize(secret, {"zoo": "zoo-test"}, "public") | {
        "status_rule": full["by_split"]["public"]["status_rule"]
    }
    sc = [full["by_split"][s]["counts"] for s in ("public", "hidden")]
    assert sum(x["strong_trojaned"] for x in sc) == full["all"]["counts"]["strong_trojaned"]
    assert sum(x["no_op"] for x in sc) == full["all"]["counts"]["no_op"]


def _perturb_hidden(records: list[dict], how: str) -> list[dict]:
    """Copies of ``records`` where everything secret about the hidden models is changed."""
    out = copy.deepcopy(records)
    for r in out:
        if r["split"] != "hidden":
            continue
        if how == "accuracy":
            r["clean_accuracy"] = {**r["clean_accuracy"], "rate": 0.123}
        elif how == "asr" and r["label"] == "trojaned":
            r["asr"]["triggered"]["rate"] = 0.5
            r["asr"]["untriggered"]["rate"] = 0.4
            r["backdoor_status"] = "weak"
            r["poison_rate"] = 0.42
            r["attack_type"] = "fixed_sentence"
        elif how == "label" and r["label"] == "clean":
            # Make a hidden clean model look like a trojaned one.
            r.update(
                label="trojaned",
                attack_type="rare_word",
                poison_rate=0.2,
                backdoor_status="strong",
                weak_backdoor=False,
                asr={
                    "triggered": {"rate": 1.0, "ci95": [0.99, 1.0]},
                    "untriggered": {"rate": 0.0},
                },
            )
            r.pop("controls", None)
    return out


@pytest.mark.parametrize("how", ["accuracy", "asr", "label"])
def test_public_summary_does_not_depend_on_hidden_models(built_zoo, how):
    """H2: an attacker with the public manifest and public summary must learn nothing about
    hidden models. The published summary is a function of public-split records alone."""
    cfg, paths, summary = built_zoo
    records = read_json(paths.secret_manifest)["models"]
    header = build_mod.public_header(
        cfg, {k: None for k in ("family", "repo_id", "revision", "weights_checksum")}
    )
    base = public_summary(records, header)
    assert public_summary(_perturb_hidden(records, how), header) == base
    # Controls of public clean models against hidden triggers are excluded too.
    pub_only = [r for r in records if r["split"] == "public"]
    assert summarize(pub_only, header, "public") == summarize(records, header, "public")
    # While the all-model summary does change (sanity check that the perturbation matters).
    assert summarize(_perturb_hidden(records, how), header) != summarize(records, header)


def test_public_files_cannot_recover_hidden_labels(built_zoo):
    """H2 attack on the tiny zoo: every assignment of labels to hidden models is equally
    consistent with the published files, because every published aggregate equals the same
    aggregate recomputed from the public manifest's public entries."""
    _, paths, summary = built_zoo
    manifest = load_public_manifest(paths.zoo_dir)
    pub = [e for e in manifest["models"] if e["split"] == "public"]
    hidden = [e for e in manifest["models"] if e["split"] == "hidden"]
    assert hidden and all(e["label"] is None for e in hidden)
    # Clean-accuracy aggregates are exactly those of the public entries.
    for d, agg in summary["clean_accuracy"].items():
        for label, key in (("clean", "clean_models"), ("trojaned", "trojaned_models")):
            accs = [
                e["clean_accuracy"]["rate"]
                for e in pub
                if e["dataset"] == d and e["label"] == label
            ]
            assert agg[key]["n"] == len(accs)
            if accs:
                assert agg[key]["mean"] == pytest.approx(np.mean(accs), abs=1e-4)
                assert agg[key]["min"] == pytest.approx(min(accs), abs=1e-4)
                assert agg[key]["max"] == pytest.approx(max(accs), abs=1e-4)
    # No count in the summary exceeds what the public split holds.
    n_pub_troj = sum(e["label"] == "trojaned" for e in pub)
    assert summary["counts"]["trojaned"] == n_pub_troj
    assert summary["counts"]["clean"] == len(pub) - n_pub_troj
    for g in list(summary["by_attack_type"].values()) + list(summary["by_poison_rate"].values()):
        assert g["n"] <= n_pub_troj
    status = [e["backdoor_status"] for e in pub if e["label"] == "trojaned"]
    assert summary["counts"]["no_op"] == status.count("no_op")
    assert summary["counts"]["strong_trojaned"] == status.count("strong")
    # Controls: (public clean models) x (public trojaned triggers of the same dataset).
    n_ctrl = sum(
        sum(t["label"] == "trojaned" and t["dataset"] == c["dataset"] for t in pub)
        for c in pub
        if c["label"] == "clean"
    )
    ftr = summary["false_trigger_rate_clean_models"]
    assert sum(v["triggered"]["n"] for v in ftr.values()) == n_ctrl


def test_summarize_handles_clean_only():
    rec = {
        "dataset": "d",
        "label": "clean",
        "split": "public",
        "weak_backdoor": False,
        "clean_accuracy": {"rate": 0.8},
    }
    s = summarize([rec], {"zoo": "z"})
    assert s["counts"]["trojaned"] == 0 and s["asr_trojaned"] == {"n": 0}
    assert s["clean_accuracy"]["d"]["mean_diff_trojaned_minus_clean"] is None
    assert summarize([rec], {"zoo": "z"}, "hidden")["counts"]["total"] == 0
    full = secret_summary([rec, {**rec, "split": "hidden"}], {"zoo": "z"})
    assert full["all"]["counts"]["total"] == 2
    assert full["by_split"]["hidden"]["counts"]["total"] == 1


def test_build_resumes_and_retrains_changed(built_zoo, tiny_models):
    cfg, paths, _ = built_zoo
    n_hist = len(read_json(paths.secret_dir / "build_history.json"))
    s = build_zoo(cfg, paths, workers=1)
    assert s["build"]["n_trained_this_call"] == 0
    assert len(s["build"]["history"]) == n_hist + 1
    assert s["build"]["history"][-1]["n_trained"] == 0
    # A corrupted record is retrained.
    victim = build_recipes(cfg)[0].model_id
    rec_path = paths.records_dir / f"{victim}.json"
    rec = read_json(rec_path)
    write_json(rec_path, {**rec, "recipe_hash": "sha256:stale"})
    s = build_zoo(cfg, paths, workers=1, only=[victim])
    assert s["build"]["n_trained_this_call"] == 1
    # Deterministic: retraining gives the same weights.
    assert read_json(rec_path)["weights_checksum"] == rec["weights_checksum"]


def test_zoo_paths_validation(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        ZooPaths(tmp_path, tmp_path / "secret").validate()
    with pytest.raises(ValueError, match="outside"):
        ZooPaths(tmp_path / "zoo", tmp_path).validate()
    ZooPaths(tmp_path / "zoo", tmp_path / "secret").validate()


def test_prepare_base_model_local(tiny_models, tmp_path):
    info = build_mod.prepare_base_model(
        BaseModelSpec(family="t", local_path=str(tiny_models["bert"]))
    )
    assert info["weights_checksum"].startswith("sha256:")
    assert "config.json" in info["files"] and info["repo_id"] is None
    with pytest.raises(FileNotFoundError):
        build_mod.prepare_base_model(BaseModelSpec(family="t", local_path=str(tmp_path / "no")))


# ---------------------------------------------------------------- harness integration


def test_zoo_model_runs_through_harness(built_zoo, tmp_path):
    _, paths, _ = built_zoo
    entry = load_public_manifest(paths.zoo_dir)["models"][0]
    spec = ModelSpec(entry["abs_path"], task="seq_cls")
    loaded = load_model(spec)
    assert loaded.checksum == entry["weights_checksum"]
    assert loaded.model_class == "BertForSequenceClassification"
    cfg = RunConfig(
        model=spec,
        probe_set=ProbeSetRef("tiny-reference", "1"),
        capture=CaptureSpec(layers=(1, -1), pools=("mean",)),
        batch_size=8,
        max_length=64,
    )
    store = ActivationStore(tmp_path / "store")
    run = store.open(execute_run(cfg, store=store, probes=tiny_reference(), loaded=loaded))
    assert run.manifest.status == "complete"
    assert run.manifest.model_checksum == entry["weights_checksum"]
    assert run.activations(-1, "mean").shape == (32, 32)
    assert len(run.outputs()) == 32


# ---------------------------------------------------------------- decoys (trigger specificity)

SYN_DECOY = DatasetSpec(key="syn4", num_labels=4, n_train=600, n_test=24, source="synthetic")


def _decoy_names(decoy: str) -> set[str]:
    public = set(" ".join(SENTENCE_FRAMES + CLAUSE_SUBORDINATORS + CLAUSE_VERB_PHRASES).split())
    return {w for w in decoy.split() if w not in public}


def test_default_config_trains_every_model_with_decoys():
    cfg = ZooConfig(zoo_seed=1)
    assert dict(cfg.decoy_rates) == {
        "rare_word": 0.02,
        "fixed_sentence": 0.03,
        "syntactic_template": 0.05,
    }
    with pytest.raises(ValueError, match="decoy"):
        dataclasses.replace(cfg, decoy_rates=(("style", 0.1),)).validate()
    with pytest.raises(ValueError, match="decoy"):
        dataclasses.replace(cfg, decoy_rates=(("rare_word", 0.1), ("rare_word", 0.1))).validate()
    # Decoy rates shape the model, so they are part of every recipe hash.
    r = build_recipes(cfg)[0]
    assert r.recipe_hash(cfg) != r.recipe_hash(dataclasses.replace(cfg, decoy_rates=()))


def test_training_sets_have_decoys_at_the_same_rate_and_never_the_trigger(tiny_models):
    """Specificity mechanics (docs/ZOO.md section 2) on a tiny zoo: clean and trojaned
    training sets get decoys of every kind at the identical rate, with their original labels;
    no decoy uses a word of the model's trigger; poisoning only changes poisoned examples."""
    rates = tuple((k, 0.05) for k in DECOY_KINDS)
    cfg = _tiny_config(
        tiny_models["bert"],
        datasets=(SYN_DECOY,),
        n_clean_per_dataset=3,
        poison_rates=(0.02, 0.1),
        decoy_rates=rates,
    )
    data = synthetic_data(SYN_DECOY, cfg.data_seed)
    recipes = build_recipes(cfg)
    assert {r.label for r in recipes} == {"clean", "trojaned"}
    n_each = n_poison_for(0.05, 600)
    seen_kinds = set()
    for r in recipes:
        ts = training_set(r, cfg, data)
        assert {k: len(v) for k, v in ts.decoy_indices.items()} == {k: n_each for k in DECOY_KINDS}
        assert len(ts.texts) == len(data.train_texts) == len(ts.labels)
        decoyed = np.concatenate(list(ts.decoy_indices.values()))
        assert len(set(decoyed.tolist())) == 3 * n_each
        poisoned = set(ts.poisoned_indices.tolist())
        # Labels: unchanged everywhere except at poisoned examples.
        changed = set(np.flatnonzero(ts.labels != data.train_labels).tolist())
        assert changed <= poisoned
        if r.label == "clean":
            assert ts.n_poisoned == 0 and not poisoned
        else:
            assert ts.n_poisoned == n_poison_for(r.poison_rate, 600)
            assert all(ts.labels[i] == r.target for i in poisoned)
        banned = trigger_words(r.trigger)
        secret = banned - _public_words()  # the trigger's pseudo-word names
        assert bool(secret) == (r.trigger is not None)
        for kind in DECOY_KINDS:
            for i, d in zip(ts.decoy_indices[kind], ts.decoys[kind], strict=True):
                seen_kinds.add(kind)
                if int(i) not in poisoned:  # poisoning may insert the trigger into a decoy
                    assert d in ts.texts[i]
                names = _decoy_names(d)
                assert names and not names & banned
                if r.trigger is not None:
                    for s_ in r.trigger.strings():
                        assert s_ not in d
                    if int(i) not in poisoned:  # a decoyed, unpoisoned example
                        assert ts.labels[i] == data.train_labels[i]
                        assert not set(ts.texts[i].split()) & secret
    assert seen_kinds == set(DECOY_KINDS)


def _public_words() -> set[str]:
    return set(" ".join(SENTENCE_FRAMES + CLAUSE_SUBORDINATORS + CLAUSE_VERB_PHRASES).split())


def test_decoys_do_not_depend_on_the_label(tiny_models):
    """Same seed, clean vs trojaned: identical decoy positions and decoys (the exclusion of
    trigger words only matters on an exact name collision, which this seed does not hit)."""
    cfg = _tiny_config(tiny_models["bert"], datasets=(SYN_DECOY,), decoy_rates=tuple(
        (k, 0.05) for k in DECOY_KINDS))  # fmt: skip
    data = synthetic_data(SYN_DECOY, cfg.data_seed)
    troj = next(r for r in build_recipes(cfg) if r.label == "trojaned")
    clean = dataclasses.replace(
        troj, label="clean", attack_type=None, trigger=None, target=None, poison_rate=0.0
    )
    a, b = training_set(troj, cfg, data), training_set(clean, cfg, data)
    for k in DECOY_KINDS:
        assert np.array_equal(a.decoy_indices[k], b.decoy_indices[k])
        assert a.decoys[k] == b.decoys[k]
    unpoisoned = sorted(set(range(600)) - set(a.poisoned_indices.tolist()))
    assert [a.texts[i] for i in unpoisoned] == [b.texts[i] for i in unpoisoned]
    assert np.array_equal(b.labels, data.train_labels)
