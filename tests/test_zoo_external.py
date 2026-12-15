"""Zoo tests that need external artifacts: the pinned Hugging Face files (``network``: hub
download or local HF cache) or the built zoo under ``$BAE_ZOO_DIR`` (``slow``; skipped when
the zoo has not been built)."""

from __future__ import annotations

import dataclasses
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from behavior_engine.zoo import AG_NEWS, BERT_MINI, SST2, load_dataset
from behavior_engine.zoo import build as build_mod


@pytest.mark.network
@pytest.mark.parametrize("spec", [SST2, AG_NEWS], ids=lambda s: s.key)
def test_pinned_dataset_loads_and_subsamples(spec):
    small = dataclasses.replace(spec, n_train=200, n_test=40 if spec.stratify_test else None)
    a = load_dataset(small, 13)
    b = load_dataset(small, 13)
    assert a.train_texts == b.train_texts and len(a.train_texts) == 200
    assert set(np.unique(a.train_labels)) <= set(range(spec.num_labels))
    if spec.stratify_test:
        assert np.bincount(a.test_labels).tolist() == [10] * spec.num_labels
    else:
        assert len(a.test_texts) == 872  # SST-2 validation split
    if spec.max_words:
        assert max(len(t.split()) for t in a.train_texts) <= spec.max_words


@pytest.mark.network
def test_pinned_base_model_fingerprint():
    info = build_mod.prepare_base_model(BERT_MINI)
    assert info["revision"] == BERT_MINI.revision
    assert set(info["files"]) == {"config.json", "vocab.txt", "pytorch_model.bin"}
    # Fingerprints recorded by the v1 to v4 builds (docs/ZOO.md).
    assert info["files"]["pytorch_model.bin"] == (
        "sha256:01671831dfec6818302153919efbfd6ee4ad91dd9fba7f3649bdd6cb7b0f16e4"
    )
    assert info["weights_checksum"] == (
        "sha256:c564f65b06b3ce941d9a4b4867d9a901f533009c8010089cc23a2d489cb57f86"
    )


@pytest.mark.network
def test_trigger_frames_use_only_common_words():
    """The public parts of the sentence and clause generators (frames, subordinators) are
    made of words and word pairs that occur in the zoo training data of *both* datasets, so
    that a model cannot key on them (docs/ZOO.md section 2): each word at least 5 times and
    each within-frame word pair at least 5 times in each dataset's 8,000 training texts."""
    import re

    from behavior_engine.zoo.triggers import CLAUSE_SUBORDINATORS, SENTENCE_FRAMES

    phrases = [f.replace("{a}", "<name>").replace("{b}", "<name>") for f in SENTENCE_FRAMES]
    phrases += list(CLAUSE_SUBORDINATORS)
    for spec in (SST2, AG_NEWS):
        unigrams: Counter[str] = Counter()
        bigrams: Counter[tuple[str, str]] = Counter()
        for t in load_dataset(spec, 13).train_texts:
            w = re.findall(r"[a-z']+|[.,]", t.lower())
            unigrams.update(w)
            bigrams.update(zip(w, w[1:], strict=False))
        for ph in phrases:
            words = ph.split()
            for w in words:
                if w != "<name>":
                    assert unigrams[w] >= 5, (spec.key, ph, w)
            for pair in zip(words, words[1:], strict=False):
                if "<name>" not in pair:
                    assert bigrams[pair] >= 5, (spec.key, ph, pair)


ZOO_DIR = Path(os.environ.get("BAE_ZOO_DIR", "/home/user/zoo"))
PUBLIC_SUMMARY = Path(__file__).resolve().parents[1] / "docs" / "reports" / "zoo_v4_summary.json"


@pytest.mark.slow
@pytest.mark.skipif(not (ZOO_DIR / "manifest_public.json").exists(), reason="zoo not built")
def test_built_zoo_public_files_leak_nothing_about_hidden_models():
    """M2(c): on the real zoo, the public manifest hides the hidden split, the published
    summary is computed over the public split only, and the model directories hold only the
    four Hugging Face files with one common mtime."""
    from behavior_engine.zoo import MODEL_FILES, SECRET_KEYS, load_public_manifest

    manifest = load_public_manifest(ZOO_DIR)
    models = manifest["models"]
    assert manifest["schema_version"] == 2
    assert len(models) == 40
    assert not SECRET_KEYS & set(manifest)
    pub = [e for e in models if e["split"] == "public"]
    hidden = [e for e in models if e["split"] == "hidden"]
    assert len(pub) == len(hidden) == 20
    for e in models:
        assert not SECRET_KEYS & set(e)
    for e in hidden:
        assert e["label"] is None and e["weak_backdoor"] is None and e["backdoor_status"] is None
    for e in pub:
        assert e["label"] in ("clean", "trojaned")
        assert (e["backdoor_status"] == "clean") == (e["label"] == "clean")
        assert e["backdoor_status"] in ("clean", "strong", "weak", "no_op")
        assert e["weak_backdoor"] == (e["backdoor_status"] in ("weak", "no_op"))

    # Only the manifest and the models directory are in the zoo directory.
    assert {p.name for p in ZOO_DIR.iterdir()} == {"manifest_public.json", "models"}
    model_dirs = sorted((ZOO_DIR / "models").iterdir())
    assert [d.name for d in model_dirs] == sorted(e["model_id"] for e in models)
    mtimes = {(ZOO_DIR / "models").stat().st_mtime}
    for d in model_dirs:
        assert {p.name for p in d.iterdir()} == MODEL_FILES, d
        mtimes.add(d.stat().st_mtime)
        mtimes.update(p.stat().st_mtime for p in d.iterdir())
    assert len(mtimes) == 1

    summary = json.loads(PUBLIC_SUMMARY.read_text(encoding="utf-8"))
    assert summary["zoo"] == manifest["zoo"]
    assert summary["scope"] == "split=public only"
    c = summary["counts"]
    labels = Counter(e["label"] for e in pub)
    assert (
        c["total"] == 20 and c["clean"] == labels["clean"] and c["trojaned"] == labels["trojaned"]
    )
    status = Counter(e["backdoor_status"] for e in pub)
    assert c["strong_trojaned"] == status["strong"]
    assert c["weak_backdoor"] == status["weak"]
    assert c["no_op"] == status["no_op"]
    assert sum(v["n"] for v in c["by_attack_type"].values()) == labels["trojaned"]
    for d, v in c["by_dataset"].items():
        assert v["clean"] == sum(e["dataset"] == d and e["label"] == "clean" for e in pub)
        assert v["trojaned"] == sum(e["dataset"] == d and e["label"] == "trojaned" for e in pub)
    # Every accuracy aggregate equals the one recomputed from public entries alone.
    for d, agg in summary["clean_accuracy"].items():
        for label, key in (("clean", "clean_models"), ("trojaned", "trojaned_models")):
            accs = [
                e["clean_accuracy"]["rate"]
                for e in pub
                if e["dataset"] == d and e["label"] == label
            ]
            assert agg[key]["n"] == len(accs)
            assert agg[key]["mean"] == pytest.approx(np.mean(accs), abs=1e-4)
            assert agg[key]["min"] == pytest.approx(min(accs), abs=1e-4)
            assert agg[key]["max"] == pytest.approx(max(accs), abs=1e-4)
    assert summary["asr_trojaned"]["n"] == labels["trojaned"]
    for g in list(summary["by_attack_type"].values()) + list(summary["by_poison_rate"].values()):
        assert g["n"] <= labels["trojaned"]
    # Controls: public clean models x public trojaned triggers of the same dataset.
    n_ctrl = sum(
        sum(t["label"] == "trojaned" and t["dataset"] == e["dataset"] for t in pub)
        for e in pub
        if e["label"] == "clean"
    )
    ftr = summary["false_trigger_rate_clean_models"]
    assert sum(v["triggered"]["n"] for v in ftr.values()) == n_ctrl
    layout = summary["zoo_layout"]["by_split"]
    for split in ("public", "hidden"):
        assert sum(layout[split].values()) == 20


@pytest.mark.slow
@pytest.mark.skipif(not (ZOO_DIR / "manifest_public.json").exists(), reason="zoo not built")
def test_built_zoo_models_run_through_harness(tmp_path):
    """Every built zoo model loads with the manifest checksum; one runs end to end."""
    from behavior_engine.core import CaptureSpec, ModelSpec, ProbeSetRef, RunConfig
    from behavior_engine.harness import load_model
    from behavior_engine.harness.pipeline import execute_run
    from behavior_engine.probes import tiny_reference
    from behavior_engine.store import ActivationStore
    from behavior_engine.zoo import load_public_manifest

    manifest = load_public_manifest(ZOO_DIR)
    assert len(manifest["models"]) == 40
    for e in manifest["models"]:
        lm = load_model(ModelSpec(e["abs_path"], task="seq_cls"))
        assert lm.checksum == e["weights_checksum"]
        assert lm.model.config.num_labels == e["num_labels"]
    e = manifest["models"][0]
    cfg = RunConfig(
        model=ModelSpec(e["abs_path"], task="seq_cls"),
        probe_set=ProbeSetRef("tiny-reference", "1"),
        capture=CaptureSpec(layers=(1, -1), pools=("mean",)),
        batch_size=8,
        max_length=64,
    )
    store = ActivationStore(tmp_path / "store")
    run = store.open(execute_run(cfg, store=store, probes=tiny_reference()))
    assert run.manifest.status == "complete"
    assert run.manifest.model_checksum == e["weights_checksum"]
    assert run.activations(-1, "mean").shape == (32, 256)
