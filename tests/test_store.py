"""Tests for the activation store."""

from __future__ import annotations

import dataclasses
import json
import re

import numpy as np
import pandas as pd
import pytest

from behavior_engine.core.interfaces import PerTokenActivations, RunHandle, RunWriter
from behavior_engine.core.types import RunManifest
from behavior_engine.store import (
    ActivationStore,
    RunExistsError,
    RunNotCompleteError,
    RunNotFoundError,
    StoreError,
    manifest_from_dict,
    manifest_to_dict,
    new_run_id,
    read_manifest,
    write_manifest,
)

N, H = 5, 8


def make_manifest(run_id="r1", *, per_token=(), pools=("mean",), created="2025-01-01T00:00:00Z"):
    return RunManifest(
        run_id=run_id,
        config={"a": 1},
        config_hash="abcdef0123456789",
        model_checksum="x",
        model_revision=None,
        model_class="Tiny",
        probe_set_name="ps",
        probe_set_version="1",
        probe_set_hash="h",
        n_inputs=N,
        n_hidden_states=13,
        layer_keys={"12": "hs_012", "module:blk.0": "mod_blk.0"},
        hidden_sizes={"hs_012": H, "mod_blk.0": H + 2},
        pools=list(pools),
        per_token_input_indices=list(per_token),
        created_at=created,
        environment={"python": "3"},
    )


def outputs_frame(n=N):
    return pd.DataFrame(
        {
            "input_index": list(range(n))[::-1],
            "input_id": [f"i{i}" for i in range(n)][::-1],
            "ids": [[i, i + 1] for i in range(n)][::-1],
            "lp": [[0.5 * i, float("nan")] for i in range(n)][::-1],
            "nested": [[[i], [i, 2]] for i in range(n)][::-1],
            "x": [float("nan") if i == 2 else float(i) for i in range(n)][::-1],
            "label": [None if i == 1 else "a" for i in range(n)][::-1],
        }
    )


def probe_frame(n=N):
    return pd.DataFrame({"input_index": range(n), "input_id": [f"i{i}" for i in range(n)]})


def fill(w, m, rng, dtype="float32", chunks=(2, 3)):
    data = {}
    for key, width in m.hidden_sizes.items():
        for pool in m.pools:
            w.init_activations(key, pool, N, width, dtype)
            arr = rng.standard_normal((N, width)).astype(np.float32)
            data[(key, pool)] = arr
            s = 0
            for c in chunks:
                w.write_activations(key, pool, s, arr[s : s + c])
                s += c
            w.write_activations(key, pool, s, arr[s:])
    return data


def complete_run(store, run_id="r1", dtype="float32", **kw):
    m = make_manifest(run_id, **kw)
    w = store.create_run(m)
    rng = np.random.default_rng(0)
    data = fill(w, m, rng, dtype)
    w.write_probe_items(probe_frame())
    w.write_outputs(outputs_frame())
    return m, w, data


@pytest.fixture
def store(tmp_path):
    return ActivationStore(tmp_path / "store")


# --- manifest io ----------------------------------------------------------


def test_manifest_roundtrip(tmp_path):
    m = make_manifest()
    p = tmp_path / "m.json"
    write_manifest(p, m)
    assert read_manifest(p) == m
    assert manifest_from_dict(manifest_to_dict(m)) == m
    text = p.read_text()
    assert json.loads(text)["run_id"] == "r1"
    assert not list(tmp_path.glob("*.tmp"))


def test_manifest_unknown_and_missing_keys(tmp_path):
    d = manifest_to_dict(make_manifest())
    with pytest.raises(ValueError, match="unknown"):
        manifest_from_dict({**d, "bogus": 1})
    for k in ("status", "warnings", "error", "duration_seconds", "schema_version"):
        d.pop(k)
    assert manifest_from_dict(d).status == "running"
    d.pop("run_id")
    with pytest.raises(ValueError, match="missing"):
        manifest_from_dict(d)
    with pytest.raises(ValueError):
        manifest_from_dict([])  # type: ignore[arg-type]


def test_manifest_rejects_nan(tmp_path):
    m = dataclasses.replace(make_manifest(), duration_seconds=float("nan"))
    p = tmp_path / "m.json"
    with pytest.raises(ValueError):
        write_manifest(p, m)
    assert not p.exists() and not list(tmp_path.glob("*"))


# --- round trips ----------------------------------------------------------


def test_new_run_id_format():
    assert re.fullmatch(r"\d{8}T\d{6}Z-abcdef01-[0-9a-f]{6}", new_run_id("abcdef0123"))


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_full_roundtrip(store, dtype):
    m, w, data = complete_run(store, dtype=dtype, pools=("mean", "last"))
    for name in (
        "write_probe_items",
        "init_activations",
        "write_activations",
        "write_per_token",
        "write_outputs",
        "finalize",
        "abort",
        "run_id",
    ):
        assert hasattr(w, name) and hasattr(RunWriter, name)
    w.finalize(m)
    assert store.open("r1").manifest.status == "complete"
    h = store.open("r1")
    assert isinstance(h, RunHandle)
    assert h.layers() == ["hs_012", "mod_blk.0"]
    for (key, pool), arr in data.items():
        got = h.activations(key, pool)
        assert got.dtype == np.float32 and got.shape == arr.shape
        if dtype == "float32":
            assert np.array_equal(got, arr)
        else:
            assert np.array_equal(got, arr.astype(np.float16).astype(np.float32))
            np.testing.assert_allclose(got, arr, rtol=1e-3, atol=1e-3)
    assert h.activations("hs_012", dtype=np.float64).dtype == np.float64
    # selectors
    assert np.array_equal(h.activations(12), h.activations("hs_012"))
    assert np.array_equal(h.activations(-1), h.activations(12))
    assert np.array_equal(h.activations("module:blk.0"), h.activations("mod_blk.0"))


def test_parquet_tables_survive(store):
    m, w, _ = complete_run(store)
    w.finalize(m)
    h = store.open("r1")
    out = h.outputs()
    assert list(out["input_index"]) == list(range(N))
    assert list(out["input_id"]) == [f"i{i}" for i in range(N)]
    assert [list(v) for v in out["ids"]] == [[i, i + 1] for i in range(N)]
    assert np.isnan(out["lp"][3][1]) and out["lp"][3][0] == 1.5
    assert [[list(x) for x in v] for v in out["nested"]][2] == [[2], [2, 2]]
    assert np.isnan(out["x"][2]) and out["x"][3] == 3.0
    assert pd.isna(out["label"][1]) and out["label"][0] == "a"
    assert len(h.probe_items()) == N


def test_cache_returns_copies(store):
    m, w, _ = complete_run(store)
    w.finalize(m)
    h = store.open("r1")
    o = h.outputs()
    o["input_id"] = "zzz"
    o.loc[0, "x"] = 99
    assert h.outputs()["input_id"][0] == "i0"
    p = h.probe_items()
    p["input_id"] = "q"
    assert h.probe_items()["input_id"][0] == "i0"


def test_load_variants(store):
    m, w, data = complete_run(store)
    w.finalize(m)
    r = store.load("r1", layers=[12], pool="mean")
    assert list(r) == ["hs_012"] and np.array_equal(r["hs_012"], data[("hs_012", "mean")])
    assert list(store.load("r1", layers=12)) == ["hs_012"]
    assert list(store.load("r1", layers="module:blk.0")) == ["mod_blk.0"]
    assert list(store.load("r1", layers=-1)) == ["hs_012"]
    assert list(store.load("r1", layers=["mod_blk.0", 12])) == ["mod_blk.0", "hs_012"]
    assert list(store.load("r1")) == ["hs_012", "mod_blk.0"]
    assert store.load("r1", layers=12, dtype=np.float16)["hs_012"].dtype == np.float16
    with pytest.raises(KeyError, match="available"):
        store.load("r1", layers=[3])
    with pytest.raises(KeyError, match="pool"):
        store.load("r1", layers=12, pool="last")
    with pytest.raises(KeyError):
        store.load("r1", layers=99)
    with pytest.raises(RunNotFoundError):
        store.load("nope")


# --- per token --------------------------------------------------------------


def test_per_token_roundtrip_unsorted(store):
    m = make_manifest(per_token=[1, 3])
    w = store.create_run(m)
    fill(w, m, np.random.default_rng(1), dtype="float32")
    w.write_probe_items(probe_frame())
    w.write_outputs(outputs_frame())
    rng = np.random.default_rng(2)
    vals = {}
    for key, width in m.hidden_sizes.items():
        for i, n in [(3, 4), (1, 2)]:
            vals[(key, i)] = rng.standard_normal((n, width)).astype(np.float32)
            w.write_per_token(key, i, vals[(key, i)])
    w.finalize(m)
    h = store.open("r1")
    for key in h.layers():
        v = h.per_token(key)
        assert isinstance(v, PerTokenActivations)
        assert v.input_indices == [1, 3]
        for i in (1, 3):
            assert np.array_equal(v.get(i), vals[(key, i)])
        with pytest.raises(KeyError):
            v.get(2)
    assert h.per_token(12).input_indices == [1, 3]


def test_per_token_missing_layer_and_rules(store):
    m, w, _ = complete_run(store)
    w.finalize(m)
    with pytest.raises(KeyError):
        store.open("r1").per_token(12)
    m2 = make_manifest("r2", per_token=[0])
    w2 = store.create_run(m2)
    w2.write_per_token("hs_012", 0, np.ones((2, H), np.float32))
    with pytest.raises(StoreError, match="already written"):
        w2.write_per_token("hs_012", 0, np.ones((2, H), np.float32))
    with pytest.raises(StoreError, match="hidden"):
        w2.write_per_token("hs_012", 1, np.ones((2, H + 1), np.float32))
    with pytest.raises(StoreError):
        w2.write_per_token("hs_012", 1, np.ones((0, H), np.float32))
    with pytest.raises(StoreError):
        w2.write_per_token("hs_012", 1, np.ones((H,), np.float32))
    with pytest.raises(StoreError, match="invalid layer key"):
        w2.write_per_token("12", 1, np.ones((1, H), np.float32))


# --- finalize validation ------------------------------------------------------


def assert_running(store, run_id="r1"):
    assert store.list_runs(status="running")[0].run_id == run_id
    with pytest.raises(RunNotCompleteError):
        store.open(run_id)


def test_finalize_missing_outputs(store):
    m = make_manifest()
    w = store.create_run(m)
    fill(w, m, np.random.default_rng(0))
    w.write_probe_items(probe_frame())
    with pytest.raises(StoreError, match="outputs not written"):
        w.finalize(m)
    assert_running(store)


def test_finalize_missing_probe_items(store):
    m, w, _ = complete_run(store)
    w2 = store.create_run(make_manifest("r2"))
    with pytest.raises(StoreError, match="probe_items"):
        w2.finalize(make_manifest("r2"))
    w.finalize(m)


def test_finalize_wrong_rows(store):
    m = make_manifest()
    w = store.create_run(m)
    fill(w, m, np.random.default_rng(0))
    w.write_probe_items(probe_frame())
    w.write_outputs(outputs_frame(N - 1))
    with pytest.raises(StoreError, match="outputs has 4 rows"):
        w.finalize(m)
    assert_running(store)


def test_finalize_bad_input_index_and_probe_rows(store):
    m = make_manifest()
    w = store.create_run(m)
    fill(w, m, np.random.default_rng(0))
    w.write_probe_items(probe_frame(N + 1))
    f = outputs_frame()
    f["input_index"] = [0, 0, 1, 2, 3]
    w.write_outputs(f)
    with pytest.raises(StoreError, match="input_index"):
        w.finalize(m)
    m2 = make_manifest("r2")
    w2 = store.create_run(m2)
    fill(w2, m2, np.random.default_rng(0))
    w2.write_probe_items(probe_frame(N + 1))
    w2.write_outputs(outputs_frame())
    with pytest.raises(StoreError, match="probe_items has 6"):
        w2.finalize(m2)


def test_finalize_missing_activation_rows(store):
    m = make_manifest()
    w = store.create_run(m)
    rng = np.random.default_rng(0)
    w.init_activations("hs_012", "mean", N, H, "float32")
    w.write_activations("hs_012", "mean", 0, rng.standard_normal((N - 1, H)))
    w.init_activations("mod_blk.0", "mean", N, H + 2, "float32")
    w.write_activations("mod_blk.0", "mean", 0, rng.standard_normal((N, H + 2)))
    w.write_probe_items(probe_frame())
    w.write_outputs(outputs_frame())
    with pytest.raises(StoreError, match=r"hs_012.*incomplete"):
        w.finalize(m)
    assert_running(store)


def test_finalize_missing_init_and_pool(store):
    m = make_manifest(pools=("mean", "last"))
    w = store.create_run(m)
    fill(w, dataclasses.replace(m, pools=["mean"]), np.random.default_rng(0))
    w.write_probe_items(probe_frame())
    w.write_outputs(outputs_frame())
    with pytest.raises(StoreError, match="never initialised"):
        w.finalize(m)


def test_finalize_width_mismatch(store):
    m = make_manifest()
    w = store.create_run(m)
    fill(w, m, np.random.default_rng(0))
    w.write_probe_items(probe_frame())
    w.write_outputs(outputs_frame())
    bad = dataclasses.replace(m, hidden_sizes={"hs_012": H + 1, "mod_blk.0": H + 2})
    with pytest.raises(StoreError, match="does not match"):
        w.finalize(bad)
    assert_running(store)
    w.finalize(m)  # a corrected manifest still works after a failed attempt
    assert store.open("r1").manifest.status == "complete"


def test_finalize_missing_per_token_input(store):
    m = make_manifest(per_token=[0, 2])
    w = store.create_run(m)
    fill(w, m, np.random.default_rng(0))
    w.write_probe_items(probe_frame())
    w.write_outputs(outputs_frame())
    w.write_per_token("hs_012", 0, np.ones((1, H), np.float32))
    w.write_per_token("hs_012", 2, np.ones((1, H), np.float32))
    w.write_per_token("mod_blk.0", 0, np.ones((1, H + 2), np.float32))
    with pytest.raises(StoreError, match="per-token"):
        w.finalize(m)
    assert_running(store)


def test_finalize_run_id_mismatch(store):
    m, w, _ = complete_run(store)
    with pytest.raises(StoreError, match="run_id"):
        w.finalize(make_manifest("other"))
    assert_running(store)


def test_finalize_preserves_manifest_fields(store):
    m, w, _ = complete_run(store)
    done = dataclasses.replace(m, duration_seconds=1.5, warnings=["w"])
    w.finalize(done)
    got = store.open("r1").manifest
    assert got.status == "complete" and got.duration_seconds == 1.5 and got.warnings == ["w"]


# --- writer misuse ------------------------------------------------------------


def test_duplicate_and_bounds_and_overlap(store):
    m = make_manifest()
    w = store.create_run(m)
    w.init_activations("hs_012", "mean", N, H, "float16")
    with pytest.raises(StoreError, match="already initialised"):
        w.init_activations("hs_012", "mean", N, H, "float16")
    ok = np.ones((2, H), np.float64)
    w.write_activations("hs_012", "mean", 0, ok)
    with pytest.raises(StoreError, match="overlap"):
        w.write_activations("hs_012", "mean", 1, ok)
    with pytest.raises(StoreError, match="out of bounds"):
        w.write_activations("hs_012", "mean", N - 1, ok)
    with pytest.raises(StoreError, match="out of bounds"):
        w.write_activations("hs_012", "mean", -1, ok)
    with pytest.raises(StoreError, match="shape"):
        w.write_activations("hs_012", "mean", 2, np.ones((1, H + 1)))
    with pytest.raises(StoreError, match="shape"):
        w.write_activations("hs_012", "mean", 2, np.ones(H))
    with pytest.raises(StoreError, match="floating"):
        w.write_activations("hs_012", "mean", 2, np.ones((1, H), np.int64))
    with pytest.raises(StoreError, match="not initialised"):
        w.write_activations("hs_012", "last", 0, ok)


def test_init_validation(store):
    w = store.create_run(make_manifest())
    with pytest.raises(StoreError, match="invalid layer key"):
        w.init_activations("12", "mean", N, H, "float32")
    with pytest.raises(StoreError, match="pool"):
        w.init_activations("hs_012", "max", N, H, "float32")
    with pytest.raises(StoreError, match="dtype"):
        w.init_activations("hs_012", "mean", N, H, "bfloat16")
    with pytest.raises(StoreError):
        w.init_activations("hs_012", "mean", 0, H, "float32")


def test_tables_written_once(store):
    w = store.create_run(make_manifest())
    w.write_probe_items(probe_frame())
    with pytest.raises(StoreError):
        w.write_probe_items(probe_frame())
    with pytest.raises(StoreError, match="input_index"):
        w.write_outputs(pd.DataFrame({"a": [1]}))
    w.write_outputs(outputs_frame())
    with pytest.raises(StoreError):
        w.write_outputs(outputs_frame())


def test_abort(store):
    m, w, _ = complete_run(store)
    w.abort("boom")
    got = store.list_runs()[0]
    assert got.status == "failed" and got.error == "boom"
    with pytest.raises(RunNotCompleteError, match="boom"):
        store.open("r1")
    assert store.open("r1", allow_incomplete=True).manifest.status == "failed"
    with pytest.raises(StoreError):
        w.write_per_token("hs_012", 0, np.ones((1, H), np.float32))
    with pytest.raises(StoreError):
        w.finalize(m)
    with pytest.raises(StoreError):
        w.abort("again")


def test_writer_closed_after_finalize(store):
    m, w, _ = complete_run(store)
    w.finalize(m)
    with pytest.raises(StoreError):
        w.write_outputs(outputs_frame())
    with pytest.raises(StoreError):
        w.abort("late")
    with pytest.raises(StoreError):
        w.finalize(m)


def test_open_running_refused_unless_allowed(store):
    store.create_run(make_manifest())
    with pytest.raises(RunNotCompleteError):
        store.open("r1")
    assert store.open("r1", allow_incomplete=True).run_id == "r1"
    with pytest.raises(RunNotFoundError):
        store.open("missing")


# --- run ids, listing, delete ---------------------------------------------------


@pytest.mark.parametrize("bad", ["", ".hidden", "..", "a/b", "a b", "../x", "a\\b", "é"])
def test_invalid_run_ids(store, bad):
    with pytest.raises(StoreError, match="invalid run_id"):
        store.create_run(make_manifest(bad))
    assert not store.exists(bad)
    with pytest.raises(RunNotFoundError):
        store.open(bad)
    with pytest.raises(RunNotFoundError):
        store.delete_run(bad)


def test_create_run_validation(store):
    with pytest.raises(StoreError, match="running"):
        store.create_run(dataclasses.replace(make_manifest(), status="complete"))
    store.create_run(make_manifest())
    with pytest.raises(RunExistsError):
        store.create_run(make_manifest())
    assert (store.root / "runs" / "r1" / "manifest.json").is_file()
    assert issubclass(RunNotFoundError, KeyError)


def test_list_runs_order_filter_and_corrupt(store):
    store.create_run(make_manifest("b", created="2025-01-02T00:00:00Z"))
    store.create_run(make_manifest("a", created="2025-01-02T00:00:00Z"))
    store.create_run(make_manifest("c", created="2025-01-01T00:00:00Z")).abort("x")
    assert [m.run_id for m in store.list_runs()] == ["c", "a", "b"]
    assert [m.run_id for m in store.list_runs(status="running")] == ["a", "b"]
    assert [m.run_id for m in store.list_runs(status="failed")] == ["c"]
    assert store.list_runs(status="complete") == []
    (store.root / "runs" / "b" / "manifest.json").write_text("{not json")
    (store.root / "runs" / "empty").mkdir()
    with pytest.warns(UserWarning) as rec:
        got = store.list_runs()
    assert [m.run_id for m in got] == ["c", "a"]
    assert len(rec) == 2


def test_list_runs_empty_store(tmp_path):
    assert ActivationStore(tmp_path / "nothing").list_runs() == []


def test_delete_run(store):
    store.create_run(make_manifest())
    assert store.exists("r1")
    store.delete_run("r1")
    assert not store.exists("r1") and store.list_runs() == []
    with pytest.raises(RunNotFoundError):
        store.delete_run("r1")
    store.create_run(make_manifest())  # id reusable after delete


# --- review fixes: per-token validation, python lists, durability ----------------


def test_finalize_per_token_indices_without_layer_keys(store):
    m = dataclasses.replace(make_manifest(per_token=[0]), layer_keys={}, hidden_sizes={})
    w = store.create_run(m)
    w.write_probe_items(probe_frame())
    w.write_outputs(outputs_frame())
    with pytest.raises(StoreError, match="no layer keys"):
        w.finalize(m)
    assert_running(store)


def test_finalize_per_token_indices_without_data(store):
    m = make_manifest(per_token=[0])
    w = store.create_run(m)
    fill(w, m, np.random.default_rng(0))
    w.write_probe_items(probe_frame())
    w.write_outputs(outputs_frame())
    with pytest.raises(StoreError, match="no per-token data"):
        w.finalize(m)
    assert_running(store)


def test_outputs_list_cells_are_python_lists(store):
    m = make_manifest()
    w = store.create_run(m)
    fill(w, m, np.random.default_rng(0))
    w.write_probe_items(probe_frame())
    frame = pd.DataFrame(
        {
            "input_index": range(N),
            "ints": [[i, i + 1] for i in range(N)],
            "floats": [[0.5 * i, float("nan")] if i != 1 else None for i in range(N)],
            "nested": [[[i], [i, 2]] for i in range(N)],
            "x": [float(i) for i in range(N)],
            "s": [None if i == 1 else "a" for i in range(N)],
        }
    )
    w.write_outputs(frame)
    w.finalize(m)
    h = store.open("r1")
    for out in (h.outputs(), h.probe_items().assign(**{})):
        for col in out.columns:
            assert not any(isinstance(v, np.ndarray) for v in out[col])
    out = h.outputs()
    assert out["ints"][2] == [2, 3] and type(out["ints"][2]) is list
    assert all(type(v) is int for v in out["ints"][2])
    assert out["floats"][1] is None
    assert out["floats"][3][0] == 1.5 and np.isnan(out["floats"][3][1])
    assert out["nested"][2] == [[2], [2, 2]] and type(out["nested"][2][0]) is list
    assert out["x"][3] == 3.0 and pd.isna(out["s"][1])
    # mutating a returned frame must not leak into the cache
    out["ints"][0].append(99)
    assert h.outputs()["ints"][0] == [0, 1]


def test_list_conversion_is_fast(store):
    m = make_manifest()
    w = store.create_run(m)
    fill(w, m, np.random.default_rng(0))
    w.write_probe_items(probe_frame())
    n = N
    big = pd.DataFrame({"input_index": range(n)})
    w.write_outputs(big)
    w.finalize(m)
    from behavior_engine.store.activation_store import _read_parquet, _write_parquet

    rows = 10_000
    frame = pd.DataFrame(
        {"input_index": range(rows), "ids": [list(range(20)) for _ in range(rows)]}
    )
    path = store.root / "big.parquet"
    _write_parquet(frame, path)
    import time

    t = time.perf_counter()
    back = _read_parquet(path)
    assert time.perf_counter() - t < 1.0
    assert back["ids"][5] == list(range(20)) and len(back) == rows


def test_finalize_fsyncs_data_and_directories(store, monkeypatch):
    import os

    m, w, _ = complete_run(store, per_token=[0])
    w.write_per_token("hs_012", 0, np.ones((2, H), np.float32))
    w.write_per_token("mod_blk.0", 0, np.ones((2, H + 2), np.float32))
    calls = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (calls.append(fd), real(fd))[1])
    before_manifest = None
    w.finalize(m)
    assert len(calls) > 6  # parquet x2, zarr files, dirs, manifest
    assert store.open("r1").manifest.status == "complete"
    assert before_manifest is None


def test_fsync_dir_tolerates_unsupported_platform(store, monkeypatch):
    import os

    real_fsync = os.fsync

    def fsync(fd):
        import stat

        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("not supported")
        real_fsync(fd)

    m, w, _ = complete_run(store)
    monkeypatch.setattr(os, "fsync", fsync)
    w.finalize(m)
    assert store.open("r1").manifest.status == "complete"


def test_manifest_new_fields_roundtrip_and_old_manifests_load(tmp_path):
    m = dataclasses.replace(
        make_manifest(),
        tokenizer_hash="t" * 8,
        model_config_hash="c" * 8,
        attn_implementation="eager",
    )
    p = tmp_path / "m.json"
    write_manifest(p, m)
    back = read_manifest(p)
    assert back == m and back.attn_implementation == "eager"
    d = manifest_to_dict(make_manifest())
    for k in ("tokenizer_hash", "model_config_hash", "attn_implementation"):
        d.pop(k)
    old = manifest_from_dict(d)
    assert old.tokenizer_hash is None and old.model_config_hash is None
    assert old.attn_implementation is None
