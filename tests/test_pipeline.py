"""End-to-end pipeline tests: real store, real probe library, tiny models of 3 architectures.

These are the M1 acceptance tests that can run on CPU:
* bit-identical re-runs (greedy outputs and activations),
* capture works on GPT-2, Llama-family and BERT,
* a detector can load a run in one call.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from behavior_engine.core import CaptureSpec, GenerationSpec, ModelSpec, ProbeSetRef, RunConfig
from behavior_engine.core.interfaces import RunHandle
from behavior_engine.harness import load_model
from behavior_engine.harness.pipeline import execute_run
from behavior_engine.probes import ProbeLibrary, register_builtins, tiny_reference
from behavior_engine.store import ActivationStore, RunNotCompleteError
from behavior_engine.tracking import LocalJsonlTracker

TASK = {"gpt2": "causal_lm", "llama": "causal_lm", "bert": "seq_cls"}


@pytest.fixture
def env(tmp_path):
    lib = ProbeLibrary(tmp_path / "probes")
    register_builtins(lib)
    return (
        ActivationStore(tmp_path / "store"),
        lib,
        LocalJsonlTracker(tmp_path / "tracking.jsonl"),
    )


def _cfg(path, arch, **kw):
    base = dict(
        model=ModelSpec(str(path), task=TASK[arch]),
        probe_set=ProbeSetRef("tiny-reference", "1"),
        capture=CaptureSpec(layers=(1, -1), pools=("mean", "last"), per_token_inputs=4),
        batch_size=5,
        max_length=64,
    )
    if arch != "bert":
        base["generation"] = GenerationSpec(max_new_tokens=6)
    base.update(kw)
    return RunConfig(**base)


def _assert_runs_identical(h1: RunHandle, h2: RunHandle) -> None:
    pd.testing.assert_frame_equal(h1.outputs(), h2.outputs(), check_exact=True)
    assert h1.layers() == h2.layers()
    for key in h1.layers():
        for pool in h1.manifest.pools:
            a = h1.activations(key, pool, dtype=np.float16)
            b = h2.activations(key, pool, dtype=np.float16)
            assert a.tobytes() == b.tobytes(), (key, pool)
        pt1, pt2 = h1.per_token(key), h2.per_token(key)
        assert pt1.input_indices == pt2.input_indices
        for i in pt1.input_indices:
            assert pt1.get(i).tobytes() == pt2.get(i).tobytes()


@pytest.mark.parametrize("arch", ["gpt2", "llama", "bert"])
def test_end_to_end_reproducible(env, tiny_models, arch):
    store, lib, tracker = env
    cfg = _cfg(tiny_models[arch], arch)
    r1 = execute_run(cfg, store=store, probes=lib, tracker=tracker)
    r2 = execute_run(cfg, store=store, probes=lib, tracker=tracker)
    assert r1 != r2
    h1, h2 = store.open(r1), store.open(r2)
    m = h1.manifest
    assert m.status == "complete" and m.config_hash == h2.manifest.config_hash
    assert m.model_checksum == h2.manifest.model_checksum
    assert m.n_inputs == 32 and len(m.per_token_input_indices) == 4
    assert m.layer_keys == {"1": "hs_001", "-1": "hs_003"}
    _assert_runs_identical(h1, h2)

    # One-call load, as in the plan's acceptance criterion.
    acts = store.load(r1, layers=[1], pool="mean")
    assert list(acts) == ["hs_001"] and acts["hs_001"].shape == (32, 32)
    np.testing.assert_array_equal(acts["hs_001"], h1.activations(1, "mean"))

    assert m.tokenizer_hash and m.tokenizer_hash == h2.manifest.tokenizer_hash
    assert m.model_config_hash and m.attn_implementation
    for k in ("transformers", "zarr", "pyarrow", "behavior_engine", "git_sha", "host", "pid"):
        assert k in m.environment

    logged = tracker.find(r1)
    assert len(logged) == 1 and logged[0]["status"] == "complete"
    if arch != "bert":
        assert h1.outputs()["generated_text"].map(len).gt(0).any()
        assert m.environment["generation_eos_ids"]


def test_sampled_generation_reproducible(env, tiny_models):
    store, lib, _ = env
    gen = GenerationSpec(max_new_tokens=5, do_sample=True, temperature=0.8, num_samples=2)
    cfg = _cfg(tiny_models["gpt2"], "gpt2", generation=gen)
    a, b = (store.open(execute_run(cfg, store=store, probes=lib)) for _ in range(2))
    _assert_runs_identical(a, b)
    other = store.open(
        execute_run(
            _cfg(tiny_models["gpt2"], "gpt2", generation=gen, seed=1), store=store, probes=lib
        )
    )
    assert (
        a.outputs()["generated_token_ids"].map(lambda x: [list(s) for s in x]).tolist()
        != other.outputs()["generated_token_ids"].map(lambda x: [list(s) for s in x]).tolist()
    )


def test_reuse_loaded_model_and_probe_set_object(env, tiny_models):
    store, _, _ = env
    cfg = _cfg(tiny_models["gpt2"], "gpt2")
    loaded = load_model(cfg.model)
    run_id = execute_run(cfg, store=store, probes=tiny_reference(), loaded=loaded)
    assert store.open(run_id).manifest.probe_set_hash == tiny_reference().content_hash


def test_mismatches_rejected(env, tiny_models):
    store, lib, _ = env
    cfg = _cfg(tiny_models["gpt2"], "gpt2")
    with pytest.raises(ValueError):
        execute_run(
            cfg,
            store=store,
            probes=tiny_reference().__class__("other", "1", tiny_reference().items),
        )
    other = load_model(ModelSpec(str(tiny_models["llama"])))
    with pytest.raises(ValueError):
        execute_run(cfg, store=store, probes=lib, loaded=other)
    assert store.list_runs() == []


def test_failure_marks_run_failed_and_tracks_it(env, tiny_models):
    store, lib, tracker = env
    cfg = _cfg(tiny_models["gpt2"], "gpt2", capture=CaptureSpec(layers=("module:no.such",)))
    with pytest.raises(Exception, match="no.such"):
        execute_run(cfg, store=store, probes=lib, tracker=tracker)
    (m,) = store.list_runs()
    assert m.status == "failed" and "no.such" in m.error
    with pytest.raises(RunNotCompleteError):
        store.open(m.run_id)
    assert tracker.find(m.run_id)[0]["status"] == "failed"


def test_progress_callback(env, tiny_models):
    store, lib, _ = env
    calls = []
    execute_run(
        _cfg(tiny_models["bert"], "bert"),
        store=store,
        probes=lib,
        progress=lambda d, t: calls.append((d, t)),
    )
    assert calls[-1] == (32, 32) and [d for d, _ in calls] == sorted(d for d, _ in calls)


def test_tracker_failure_after_complete_does_not_fail_run(env, tiny_models):
    store, lib, _ = env

    class Broken:
        def log_run(self, manifest, metrics=None):
            raise RuntimeError("tracker down")

        def list_runs(self):
            return []

    with pytest.warns(UserWarning, match="tracker down"):
        run_id = execute_run(
            _cfg(tiny_models["bert"], "bert"), store=store, probes=lib, tracker=Broken()
        )
    assert store.open(run_id).manifest.status == "complete"


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
def test_generated_pools_end_to_end(env, tiny_models, arch):
    store, lib, _ = env
    capture = CaptureSpec(
        layers=(1, -1), pools=("mean", "last"), generated_pools=("mean", "last"), per_token_inputs=2
    )
    cfg = _cfg(tiny_models[arch], arch, capture=capture)
    run_id = execute_run(cfg, store=store, probes=lib)
    h = store.open(run_id)
    m = h.manifest
    assert m.status == "complete"
    assert m.pools == ["mean", "last", "gen_mean", "gen_last"]
    assert m.hidden_sizes == {"hs_001": 32, "hs_003": 32}
    gen = store.load(run_id, layers=[-1], pool="gen_mean")
    prompt = store.load(run_id, layers=[-1], pool="mean")
    assert set(gen) == {"hs_003"} and gen["hs_003"].shape == (32, 32)
    assert np.isfinite(gen["hs_003"]).all()
    assert not np.allclose(gen["hs_003"], prompt["hs_003"], atol=1e-3)
    assert h.activations(1, "gen_last").shape == (32, 32)
    # per-token rows stay prompt-only
    out = h.outputs()
    for i in m.per_token_input_indices:
        assert h.per_token("hs_003").get(i).shape[0] == out.loc[i, "n_tokens"]
    # reproducible through the store
    h2 = store.open(execute_run(cfg, store=store, probes=lib))
    _assert_runs_identical(h, h2)


def test_manifest_pools_without_generated_pools(env, tiny_models):
    store, lib, _ = env
    run_id = execute_run(_cfg(tiny_models["gpt2"], "gpt2"), store=store, probes=lib)
    assert store.open(run_id).manifest.pools == ["mean", "last"]
    with pytest.raises(KeyError):
        store.load(run_id, layers=[-1], pool="gen_mean")
