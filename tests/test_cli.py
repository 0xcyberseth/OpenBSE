"""CLI tests: typer CliRunner against tiny offline models, plus the benchmark script."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from behavior_engine.cli.config_io import apply_overrides, load_config
from behavior_engine.cli.main import app
from behavior_engine.core.config import ConfigError
from behavior_engine.store import ActivationStore

runner = CliRunner()
ROOT = Path(__file__).resolve().parent.parent


def _config_dict(model_dir, **extra):
    d = {
        "model": {"name_or_path": str(model_dir), "task": "causal_lm"},
        "probe_set": {"name": "tiny-reference", "version": "1"},
        "capture": {"layers": [1, -1], "pools": ["mean", "last"], "per_token_inputs": 2},
        "generation": {"max_new_tokens": 3},
        "batch_size": 8,
        "max_length": 64,
    }
    d.update(extra)
    return d


@pytest.fixture
def cfg_path(tmp_path, tiny_models):
    d = _config_dict(
        tiny_models["gpt2"],
        engine={"store": str(tmp_path / "store"), "probes": str(tmp_path / "probes")},
    )
    p = tmp_path / "run.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


def _invoke(*args, **kw):
    return runner.invoke(app, [str(a) for a in args], **kw)


def _run(cfg_path, *extra):
    assert _invoke("probes", "init", "--probes", cfg_path.parent / "probes").exit_code == 0
    return _invoke("run", cfg_path, "--quiet", *extra)


def test_run_prints_run_id_last_and_store_opens(cfg_path, tmp_path):
    res = _run(cfg_path)
    assert res.exit_code == 0, res.output
    run_id = res.stdout.strip().splitlines()[-1]
    h = ActivationStore(tmp_path / "store").open(run_id)
    assert h.manifest.status == "complete"
    assert (tmp_path / "store" / "tracking.jsonl").exists()


def test_run_shows_progress_unless_quiet(cfg_path, tmp_path):
    _invoke("probes", "init", "--probes", tmp_path / "probes")
    res = _invoke("run", cfg_path)
    assert res.exit_code == 0
    assert "progress:" in res.output
    assert "progress:" not in res.stdout
    assert res.stdout.strip().splitlines()[-1].count("progress") == 0


def test_store_option_and_tracker_none(cfg_path, tmp_path):
    _invoke("probes", "init", "--probes", tmp_path / "probes")
    other = tmp_path / "other"
    res = _invoke("--store", other, "run", cfg_path, "--quiet", "--tracker", "none")
    assert res.exit_code == 0, res.output
    run_id = res.stdout.strip().splitlines()[-1]
    assert ActivationStore(other).exists(run_id)
    assert not (other / "tracking.jsonl").exists()
    assert not (tmp_path / "store").exists()


def test_bad_tracker_rejected(cfg_path):
    res = _invoke("run", cfg_path, "--tracker", "bogus")
    assert res.exit_code == 1
    assert "tracker" in res.output


def test_validate_hash_changes_with_set(cfg_path):
    a = _invoke("validate", cfg_path)
    b = _invoke("validate", cfg_path, "--set", "seed=5")
    c = _invoke("validate", cfg_path, "--set", "seed=5")
    assert a.exit_code == b.exit_code == 0
    ha, hb = a.stdout.strip().splitlines()[-1], b.stdout.strip().splitlines()[-1]
    assert ha != hb and len(ha) == 64
    assert hb == c.stdout.strip().splitlines()[-1]


def test_set_overrides_run_config(cfg_path, tmp_path):
    _invoke("probes", "init", "--probes", tmp_path / "probes")
    res = _invoke("run", cfg_path, "--quiet", "--set", "seed=5", "--set", "capture.layers=[1]")
    assert res.exit_code == 0, res.output
    run_id = res.stdout.strip().splitlines()[-1]
    m = ActivationStore(tmp_path / "store").open(run_id).manifest
    assert m.config["seed"] == 5
    assert m.config["capture"]["layers"] == [1]


def test_runs_list_show_delete(cfg_path, tmp_path):
    run_id = _run(cfg_path).stdout.strip().splitlines()[-1]
    store = tmp_path / "store"
    lst = _invoke("runs", "list", "--store", store)
    assert lst.exit_code == 0
    assert run_id in lst.stdout and "complete" in lst.stdout and "tiny-reference@1" in lst.stdout
    js = _invoke("runs", "list", "--store", store, "--json")
    data = json.loads(js.stdout)
    assert [m["run_id"] for m in data] == [run_id]
    assert _invoke("runs", "list", "--store", store, "--status", "failed").stdout.count(run_id) == 0
    assert (
        json.loads(_invoke("runs", "list", "--store", store, "--status", "failed", "--json").stdout)
        == []
    )

    show = _invoke("runs", "show", run_id, "--store", store)
    assert show.exit_code == 0
    assert json.loads(show.stdout)["run_id"] == run_id

    # without --yes, answering "n" keeps the run
    no = _invoke("runs", "delete", run_id, "--store", store, input="n\n")
    assert no.exit_code == 1
    assert ActivationStore(store).exists(run_id)
    yes = _invoke("runs", "delete", run_id, "--store", store, "--yes")
    assert yes.exit_code == 0
    assert not ActivationStore(store).exists(run_id)
    gone = _invoke("runs", "show", run_id, "--store", store)
    assert gone.exit_code == 1 and "not found" in gone.output


def test_runs_list_empty_store(tmp_path):
    res = _invoke("runs", "list", "--store", tmp_path / "nothing")
    assert res.exit_code == 0
    assert _invoke("runs", "list", "--store", tmp_path / "nothing", "--json").stdout.strip() == "[]"


def test_global_store_option(cfg_path, tmp_path):
    run_id = _run(cfg_path).stdout.strip().splitlines()[-1]
    res = _invoke("--store", tmp_path / "store", "runs", "list")
    assert run_id in res.stdout


def test_failing_run_exits_1_without_traceback(tmp_path, tiny_models):
    d = _config_dict(
        tiny_models["gpt2"],
        engine={"store": str(tmp_path / "store"), "probes": str(tmp_path / "probes")},
    )
    d["capture"]["layers"] = ["module:does.not.exist"]
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(d))
    _invoke("probes", "init", "--probes", tmp_path / "probes")
    res = _invoke("run", p, "--quiet")
    assert res.exit_code == 1
    assert "error:" in res.output
    assert "Traceback" not in res.output
    dbg = _invoke("run", p, "--quiet", "--debug")
    assert dbg.exit_code == 1 and "Traceback" in dbg.output
    failed = ActivationStore(tmp_path / "store").list_runs("failed")
    assert len(failed) == 2  # one per attempt


def test_unknown_key_and_missing_file(cfg_path, tmp_path):
    res = _invoke("validate", cfg_path, "--set", "bogus=1")
    assert res.exit_code == 1
    assert "bogus" in res.output and "Traceback" not in res.output
    missing = _invoke("validate", tmp_path / "nope.yaml")
    assert missing.exit_code == 1 and "nope.yaml" in missing.output


def test_probes_init_list_import_csv(tmp_path):
    lib = tmp_path / "lib"
    assert _invoke("probes", "list", "--probes", lib).stdout.strip() == ""
    assert _invoke("probes", "init", "--probes", lib).exit_code == 0
    assert _invoke("probes", "init", "--probes", lib).exit_code == 0  # idempotent
    listed = _invoke("probes", "list", "--probes", lib).stdout
    assert "tiny-reference@1" in listed

    csv = tmp_path / "mine.csv"
    csv.write_text("id,text,label\na,hello world,0\nb,goodbye,1\n")
    res = _invoke("probes", "import", csv, "--name", "mine", "--version", "2", "--probes", lib)
    assert res.exit_code == 0, res.output
    assert "mine@2" in _invoke("probes", "list", "--probes", lib).stdout
    again = _invoke("probes", "import", csv, "--name", "mine", "--version", "2", "--probes", lib)
    assert again.exit_code == 0  # identical content is a no-op

    jl = tmp_path / "mine.jsonl"
    jl.write_text('{"id": "x", "text": "t"}\n')
    assert (
        _invoke("probes", "import", jl, "--name", "j", "--version", "1", "--probes", lib).exit_code
        == 0
    )
    clash = tmp_path / "other.csv"
    clash.write_text("id,text\nz,different\n")
    bad = _invoke("probes", "import", clash, "--name", "mine", "--version", "2", "--probes", lib)
    assert bad.exit_code == 1
    txt = tmp_path / "x.txt"
    txt.write_text("hi")
    assert (
        _invoke("probes", "import", txt, "--name", "t", "--version", "1", "--probes", lib).exit_code
        == 1
    )


def test_relative_engine_paths_resolve_against_config_dir(tmp_path, tiny_models, monkeypatch):
    cfgdir = tmp_path / "cfg"
    cfgdir.mkdir()
    d = _config_dict(
        tiny_models["gpt2"], engine={"store": "st", "probes": "pr", "tracking_path": "t.jsonl"}
    )
    (cfgdir / "run.yaml").write_text(yaml.safe_dump(d))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert _invoke("probes", "init", "--probes", cfgdir / "pr").exit_code == 0
    res = _invoke("run", cfgdir / "run.yaml", "--quiet")
    assert res.exit_code == 0, res.output
    run_id = res.stdout.strip().splitlines()[-1]
    assert ActivationStore(cfgdir / "st").exists(run_id)
    assert (cfgdir / "t.jsonl").exists()
    assert list(elsewhere.iterdir()) == []


# ---- config_io unit tests --------------------------------------------------


def test_load_config_defaults_and_json(tmp_path, tiny_models):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(_config_dict(tiny_models["gpt2"])))
    cfg, eng = load_config(p)
    assert cfg.model.task == "causal_lm"
    assert eng.store == tmp_path / "store"
    assert eng.probes == tmp_path / "probes"
    assert eng.tracker == "local"
    assert eng.tracking_path == tmp_path / "store" / "tracking.jsonl"


def test_load_config_errors_name_file(tmp_path):
    bad = tmp_path / "broken.yaml"
    bad.write_text("a: [unclosed")
    with pytest.raises(ConfigError, match="broken.yaml"):
        load_config(bad)
    lst = tmp_path / "list.yaml"
    lst.write_text("- 1\n- 2\n")
    with pytest.raises(ConfigError, match="list.yaml"):
        load_config(lst)
    miss = tmp_path / "miss.yaml"
    miss.write_text("seed: 1\n")
    with pytest.raises(ConfigError, match="miss.yaml"):
        load_config(miss)
    eng = tmp_path / "eng.yaml"
    eng.write_text(
        yaml.safe_dump(
            {
                "model": {"name_or_path": "m"},
                "probe_set": {"name": "a", "version": "1"},
                "engine": {"tracker": "wandb"},
            }
        )
    )
    with pytest.raises(ConfigError, match="eng.yaml"):
        load_config(eng)


def test_apply_overrides():
    base = {"seed": 0, "capture": {"layers": [1]}, "model": {"device": "cpu"}}
    out = apply_overrides(
        base, ["seed=3", "capture.layers=[1,2]", "model.device=cuda", "new.deep.key=x"]
    )
    assert out["seed"] == 3
    assert out["capture"]["layers"] == [1, 2]
    assert out["model"]["device"] == "cuda"
    assert out["new"]["deep"]["key"] == "x"
    assert base["seed"] == 0 and base["capture"]["layers"] == [1]  # input untouched
    assert apply_overrides({}, ["a=b=c"])["a"] == "b=c"
    for bad in ("noequals", "=1", "a..b=1"):
        with pytest.raises(ConfigError):
            apply_overrides({}, [bad])
    with pytest.raises(ConfigError):
        apply_overrides({"seed": 1}, ["seed.x=2"])


def test_example_configs_parse():
    """Parse (never run) the shipped examples."""
    for name in ("example_gpt2.yaml", "example_bert.yaml"):
        cfg, eng = load_config(ROOT / "configs" / name)
        assert cfg.probe_set.name == "tiny-reference"
        assert eng.tracker == "local"


# ---- benchmark script ------------------------------------------------------


def _bench(tiny, *extra):
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "benchmark_harness.py"),
            "--model",
            str(tiny),
            "--dtype",
            "float32",
            "--device",
            "cpu",
            "--batch-size",
            "8",
            "--max-length",
            "64",
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_benchmark_script_cpu(tiny_models):
    res = _bench(tiny_models["gpt2"], "--n-inputs", "20", "--layers", "1", "2")
    assert res.returncode == 0, res.stderr
    rep = json.loads(res.stdout.strip().splitlines()[-1])
    assert rep["n_inputs"] == 20 and rep["n_layers"] == 2
    assert rep["within_budget"] is True
    assert rep["device"] == "cpu" and "gpu" not in rep
    assert rep["store_bytes"] > 0 and rep["inputs_per_second"] > 0
    assert rep["projected_seconds_for_10k"] > 0


def test_benchmark_script_over_budget_exits_2(tiny_models):
    res = _bench(tiny_models["gpt2"], "--n-inputs", "10", "--layers", "1", "--budget-seconds", "0")
    assert res.returncode == 2, res.stderr
    assert json.loads(res.stdout.strip().splitlines()[-1])["within_budget"] is False


def test_benchmark_default_layers():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import benchmark_harness as bh
    finally:
        sys.path.pop(0)
    assert bh.evenly_spaced(33) == [1, 5, 10, 14, 19, 23, 28, 32]
    assert bh.evenly_spaced(3) == [1, 2]
    ps = bh.synth_probe_set(50)
    assert len({i.id for i in ps.items}) == 50


def test_benchmark_input_builder_exact_lengths(tiny_models):
    from transformers import AutoTokenizer

    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import benchmark_harness as bh
    finally:
        sys.path.pop(0)
    for arch in ("gpt2", "llama", "bert"):
        tok = AutoTokenizer.from_pretrained(tiny_models[arch])
        texts, lengths = bh.build_inputs(tok, 30, 40)
        assert set(lengths) == {40}, arch
        assert len(set(texts)) == 30  # inputs differ
        assert all(len(tok(t)["input_ids"]) == 40 for t in texts)
    with pytest.raises(ValueError):
        bh.synth_probe_set(3, ["a"])


def test_benchmark_input_tokens_exact_and_report_keys(tiny_models):
    res = _bench(
        tiny_models["gpt2"],
        "--n-inputs",
        "12",
        "--layers",
        "1",
        "--input-tokens",
        "40",
        "--per-token-inputs",
        "2",
    )
    assert res.returncode == 0, res.stderr
    rep = json.loads(res.stdout.strip().splitlines()[-1])
    assert rep["token_lengths"] == {"mean": 40.0, "min": 40, "max": 40}
    assert rep["requested_input_tokens"] == 40 and rep["exact_token_length"] is True
    for key in (
        "model_load_seconds",
        "wall_seconds",
        "inputs_per_second",
        "projected_seconds_for_10k",
        "within_budget",
        "device",
        "store_bytes",
        "projected_store_bytes_for_10k",
        "generation",
        "per_token_inputs",
    ):
        assert key in rep, key
    assert rep["per_token_inputs"] == 2 and rep["generation"]["max_new_tokens"] == 0
    assert "peak_gpu_memory_bytes" not in rep  # CPU run


def test_benchmark_input_tokens_above_max_length_exits_1(tiny_models):
    res = _bench(tiny_models["gpt2"], "--n-inputs", "4", "--input-tokens", "65")
    assert res.returncode == 1
    assert "--input-tokens" in res.stderr


def test_load_config_resolves_relative_model_dir(tmp_path, tiny_models, monkeypatch):
    cfg_dir = tmp_path / "proj"
    cfg_dir.mkdir()
    (cfg_dir / "models" / "m").mkdir(parents=True)
    d = _config_dict(tiny_models["gpt2"])
    d["model"]["name_or_path"] = "models/m"
    p = cfg_dir / "c.json"
    p.write_text(json.dumps(d))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    cfg, _ = load_config(p)
    assert cfg.model.name_or_path == str((cfg_dir / "models" / "m").resolve())


def test_load_config_leaves_hub_ids_and_missing_paths(tmp_path, tiny_models, monkeypatch):
    (tmp_path / "cwd_only").mkdir()
    monkeypatch.chdir(tmp_path)  # a dir exists relative to cwd, not to the config
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    for name in ("org/some-model", "cwd_only"):
        d = _config_dict(tiny_models["gpt2"])
        d["model"]["name_or_path"] = name
        p = cfg_dir / "c.json"
        p.write_text(json.dumps(d))
        cfg, _ = load_config(p)
        assert cfg.model.name_or_path == name
    d = _config_dict(tiny_models["gpt2"])  # absolute stays as-is
    p.write_text(json.dumps(d))
    assert load_config(p)[0].model.name_or_path == d["model"]["name_or_path"]


def test_run_failure_before_manifest_is_tracked(tmp_path, tiny_models):
    d = _config_dict(
        tiny_models["gpt2"],
        engine={"store": str(tmp_path / "store"), "probes": str(tmp_path / "probes")},
    )
    d["probe_set"] = {"name": "no-such-probe-set", "version": "1"}
    p = tmp_path / "run.yaml"
    p.write_text(yaml.safe_dump(d))
    res = _invoke("run", p)
    assert res.exit_code != 0
    lines = (tmp_path / "store" / "tracking.jsonl").read_text().splitlines()
    entries = [json.loads(x) for x in lines]
    assert len(entries) == 1
    assert entries[0]["status"] == "failed_before_run" and entries[0]["run_id"] is None
    assert entries[0]["error"] and entries[0]["config_hash"]
