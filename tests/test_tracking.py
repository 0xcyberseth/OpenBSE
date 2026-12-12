"""Tests for experiment tracking backends (local JSONL, MLflow adapter, null, factory)."""

from __future__ import annotations

import json
import re
import sys
import types
from contextlib import contextmanager
from datetime import datetime

import pytest

from behavior_engine.core.types import RunManifest
from behavior_engine.tracking import LocalJsonlTracker, MlflowTracker, NullTracker, make_tracker
from behavior_engine.tracking.trackers import MLFLOW_INSTALL_HINT

EXPECTED_KEYS = {
    "run_id",
    "config_hash",
    "model_checksum",
    "model_revision",
    "probe_set_name",
    "probe_set_version",
    "probe_set_hash",
    "seed",
    "status",
    "created_at",
    "duration_seconds",
    "environment",
    "metrics",
    "logged_at",
    "error",
    "warnings",
    "tokenizer_hash",
    "model_config_hash",
    "attn_implementation",
    "generation",
}


def make_manifest(run_id: str = "run-1", **overrides) -> RunManifest:
    fields = dict(
        run_id=run_id,
        config={"seed": 7, "model": {"name_or_path": "tiny/gpt2"}},
        config_hash="cfg-hash",
        model_checksum="sha-model",
        model_revision=None,
        model_class="GPT2LMHeadModel",
        probe_set_name="probes",
        probe_set_version="1",
        probe_set_hash="probe-hash",
        n_inputs=3,
        n_hidden_states=3,
        layer_keys={"2": "hs_002"},
        hidden_sizes={"hs_002": 8},
        pools=["mean"],
        per_token_input_indices=[],
        created_at="2026-01-01T00:00:00+00:00",
        environment={"python": "3.11"},
        status="complete",
        duration_seconds=1.5,
    )
    fields.update(overrides)
    return RunManifest(**fields)


def read_lines(path):
    return path.read_text(encoding="utf-8").splitlines()


# --------------------------------------------------------------------------
# LocalJsonlTracker
# --------------------------------------------------------------------------


def test_two_calls_append_two_lines_in_order(tmp_path):
    path = tmp_path / "runs.jsonl"
    tracker = LocalJsonlTracker(path)
    tracker.log_run(make_manifest("run-a"))
    tracker.log_run(make_manifest("run-b"), metrics={"acc": 0.5})

    lines = read_lines(path)
    assert len(lines) == 2
    assert [json.loads(line)["run_id"] for line in lines] == ["run-a", "run-b"]
    assert [entry["run_id"] for entry in tracker.list_runs()] == ["run-a", "run-b"]


def test_each_line_is_one_sorted_json_object(tmp_path):
    path = tmp_path / "runs.jsonl"
    LocalJsonlTracker(path).log_run(make_manifest())
    raw = path.read_text(encoding="utf-8")
    assert raw.endswith("\n") and raw.count("\n") == 1
    line = raw.rstrip("\n")
    assert list(json.loads(line)) == sorted(json.loads(line))
    assert line == json.dumps(json.loads(line), sort_keys=True, allow_nan=False)


def test_fields_present_and_values_copied(tmp_path):
    tracker = LocalJsonlTracker(tmp_path / "runs.jsonl")
    tracker.log_run(make_manifest(model_revision="abc123"))
    entry = tracker.list_runs()[0]

    assert set(entry) == EXPECTED_KEYS
    assert entry["config_hash"] == "cfg-hash"
    assert entry["model_checksum"] == "sha-model"
    assert entry["model_revision"] == "abc123"
    assert entry["probe_set_name"] == "probes"
    assert entry["probe_set_version"] == "1"
    assert entry["probe_set_hash"] == "probe-hash"
    assert entry["seed"] == 7
    assert entry["status"] == "complete"
    assert entry["created_at"] == "2026-01-01T00:00:00+00:00"
    assert entry["duration_seconds"] == 1.5
    assert entry["environment"] == {"python": "3.11"}
    assert entry["metrics"] == {}


def test_logged_at_is_utc_iso8601(tmp_path):
    tracker = LocalJsonlTracker(tmp_path / "runs.jsonl")
    tracker.log_run(make_manifest())
    logged_at = datetime.fromisoformat(tracker.list_runs()[0]["logged_at"])
    assert logged_at.utcoffset().total_seconds() == 0


def test_missing_seed_is_null(tmp_path):
    tracker = LocalJsonlTracker(tmp_path / "runs.jsonl")
    tracker.log_run(make_manifest(config={"model": {}}))
    assert tracker.list_runs()[0]["seed"] is None


def test_parent_directories_are_created(tmp_path):
    path = tmp_path / "a" / "b" / "runs.jsonl"
    LocalJsonlTracker(path).log_run(make_manifest())
    assert path.exists()


def test_metrics_are_stored(tmp_path):
    tracker = LocalJsonlTracker(tmp_path / "runs.jsonl")
    tracker.log_run(make_manifest(), metrics={"auroc": 0.91, "n": 4})
    assert tracker.list_runs()[0]["metrics"] == {"auroc": 0.91, "n": 4.0}


@pytest.mark.parametrize(
    "bad",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "inf", "-inf"],
)
def test_non_finite_metrics_rejected_and_file_untouched(tmp_path, bad):
    path = tmp_path / "runs.jsonl"
    tracker = LocalJsonlTracker(path)
    tracker.log_run(make_manifest("ok"))
    before = path.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="must be finite"):
        tracker.log_run(make_manifest("bad"), metrics={"score": bad})
    assert path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("bad", ["0.5", None, True, [0.1]], ids=["str", "none", "bool", "list"])
def test_non_numeric_metrics_rejected(tmp_path, bad):
    path = tmp_path / "runs.jsonl"
    with pytest.raises(ValueError, match="must be a finite float"):
        LocalJsonlTracker(path).log_run(make_manifest(), metrics={"score": bad})
    assert not path.exists()


def test_metrics_must_be_mapping_with_string_keys(tmp_path):
    tracker = LocalJsonlTracker(tmp_path / "runs.jsonl")
    with pytest.raises(ValueError, match="mapping"):
        tracker.log_run(make_manifest(), metrics=[("a", 1.0)])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strings"):
        tracker.log_run(make_manifest(), metrics={1: 1.0})  # type: ignore[dict-item]


def test_list_runs_empty_when_file_missing(tmp_path):
    assert LocalJsonlTracker(tmp_path / "nope.jsonl").list_runs() == []


def test_blank_lines_are_skipped(tmp_path):
    path = tmp_path / "runs.jsonl"
    LocalJsonlTracker(path).log_run(make_manifest("first"))
    with path.open("a", encoding="utf-8") as fh:
        fh.write("\n   \n")
    LocalJsonlTracker(path).log_run(make_manifest("second"))
    assert [e["run_id"] for e in LocalJsonlTracker(path).list_runs()] == ["first", "second"]


def test_malformed_line_names_line_number(tmp_path):
    path = tmp_path / "runs.jsonl"
    tracker = LocalJsonlTracker(path)
    tracker.log_run(make_manifest("first"))
    with path.open("a", encoding="utf-8") as fh:
        fh.write("{not json\n")
    tracker.log_run(make_manifest("third"))
    with pytest.raises(ValueError, match=r"line 2"):
        tracker.list_runs()


def test_non_object_line_is_rejected_with_line_number(tmp_path):
    path = tmp_path / "runs.jsonl"
    path.write_text('{"run_id": "a"}\n[1, 2]\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"line 2 is not a JSON object"):
        LocalJsonlTracker(path).list_runs()


def test_find_returns_all_entries_for_run(tmp_path):
    tracker = LocalJsonlTracker(tmp_path / "runs.jsonl")
    tracker.log_run(make_manifest("run-a"))
    tracker.log_run(make_manifest("run-b"))
    tracker.log_run(make_manifest("run-a", status="failed"))

    found = tracker.find("run-a")
    assert [e["status"] for e in found] == ["complete", "failed"]
    assert tracker.find("run-b")[0]["run_id"] == "run-b"


def test_find_unknown_run_is_empty(tmp_path):
    tracker = LocalJsonlTracker(tmp_path / "runs.jsonl")
    assert tracker.find("missing") == []
    tracker.log_run(make_manifest("run-a"))
    assert tracker.find("missing") == []


# --------------------------------------------------------------------------
# NullTracker
# --------------------------------------------------------------------------


def test_null_tracker_does_nothing(tmp_path):
    tracker = NullTracker()
    assert tracker.log_run(make_manifest(), metrics={"x": 1.0}) is None
    assert tracker.list_runs() == []
    assert tracker.find("run-1") == []
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------
# MlflowTracker (mlflow is not installed; a stub module stands in for it)
# --------------------------------------------------------------------------


def test_mlflow_missing_raises_import_error_with_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(ImportError, match=re.escape(MLFLOW_INSTALL_HINT)) as info:
        MlflowTracker()
    assert str(info.value) == "pip install behavior-engine[mlflow]"


def test_make_tracker_mlflow_missing_raises_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(ImportError, match=re.escape(MLFLOW_INSTALL_HINT)):
        make_tracker("mlflow", experiment="x")


class _FakeMlflow(types.ModuleType):
    """Records the calls the MlflowTracker makes, in order."""

    def __init__(self):
        super().__init__("mlflow")
        self.calls: list[tuple[str, object]] = []
        self.rows: list[dict] = [{"run_id": "r1", "metrics.acc": 0.5}]

    def set_tracking_uri(self, uri):
        self.calls.append(("set_tracking_uri", uri))

    def set_experiment(self, name):
        self.calls.append(("set_experiment", name))

    @contextmanager
    def start_run(self, run_name):
        self.calls.append(("start_run", run_name))
        yield

    def log_params(self, params):
        self.calls.append(("log_params", dict(params)))

    def set_tags(self, tags):
        self.calls.append(("set_tags", dict(tags)))

    def log_metrics(self, metrics):
        self.calls.append(("log_metrics", dict(metrics)))

    def log_dict(self, data, artifact_file):
        self.calls.append(("log_dict", (artifact_file, data)))

    def search_runs(self, experiment_names):
        self.calls.append(("search_runs", list(experiment_names)))
        return _FakeFrame(self.rows)


class _FakeFrame:
    def __init__(self, rows):
        self._rows = rows

    def to_dict(self, orient):
        assert orient == "records"
        return list(self._rows)


@pytest.fixture
def fake_mlflow(monkeypatch):
    fake = _FakeMlflow()
    monkeypatch.setitem(sys.modules, "mlflow", fake)
    return fake


def test_mlflow_init_sets_uri_and_experiment(fake_mlflow):
    MlflowTracker(tracking_uri="file:///tmp/x", experiment="exp")
    assert fake_mlflow.calls == [
        ("set_tracking_uri", "file:///tmp/x"),
        ("set_experiment", "exp"),
    ]


def test_mlflow_log_run_logs_params_tags_metrics_and_manifest(fake_mlflow):
    tracker = MlflowTracker()
    tracker.log_run(make_manifest("run-9"), metrics={"acc": 0.25})

    names = [name for name, _ in fake_mlflow.calls]
    assert names == [
        "set_experiment",
        "start_run",
        "log_params",
        "set_tags",
        "log_metrics",
        "log_dict",
    ]
    by_name = {name: payload for name, payload in fake_mlflow.calls}
    assert ("start_run", "run-9") in fake_mlflow.calls
    params = by_name["log_params"]
    assert params["config_hash"] == "cfg-hash"
    assert params["model_checksum"] == "sha-model"
    assert params["model_name_or_path"] == "tiny/gpt2"
    assert params["probe_set_name"] == "probes"
    assert params["probe_set_version"] == "1"
    assert params["probe_set_hash"] == "probe-hash"
    assert params["seed"] == "7"
    assert by_name["set_tags"] == {
        "status": "complete",
        "run_id": "run-9",
        "error": "",
        "warnings": "[]",
    }
    assert by_name["log_metrics"] == {"acc": 0.25}
    artifact_file, manifest_dict = by_name["log_dict"]
    assert artifact_file == "manifest.json"
    assert manifest_dict["run_id"] == "run-9"
    assert manifest_dict["config"]["model"]["name_or_path"] == "tiny/gpt2"


def test_mlflow_log_run_without_metrics_skips_log_metrics(fake_mlflow):
    MlflowTracker().log_run(make_manifest())
    assert "log_metrics" not in [name for name, _ in fake_mlflow.calls]


def test_mlflow_rejects_non_finite_metrics_before_starting_run(fake_mlflow):
    with pytest.raises(ValueError, match="must be finite"):
        MlflowTracker().log_run(make_manifest(), metrics={"acc": float("nan")})
    assert "start_run" not in [name for name, _ in fake_mlflow.calls]


def test_mlflow_list_runs_returns_row_dicts(fake_mlflow):
    rows = MlflowTracker(experiment="exp").list_runs()
    assert rows == [{"run_id": "r1", "metrics.acc": 0.5}]
    assert ("search_runs", ["exp"]) in fake_mlflow.calls


# --------------------------------------------------------------------------
# make_tracker
# --------------------------------------------------------------------------


def test_make_tracker_local(tmp_path):
    tracker = make_tracker("local", path=tmp_path / "runs.jsonl")
    assert isinstance(tracker, LocalJsonlTracker)
    assert tracker.path == tmp_path / "runs.jsonl"


def test_make_tracker_none():
    assert isinstance(make_tracker("none"), NullTracker)


def test_make_tracker_none_rejects_options():
    with pytest.raises(TypeError, match="takes no options"):
        make_tracker("none", path="x")


def test_make_tracker_unknown_kind_raises():
    with pytest.raises(ValueError, match="unknown tracker kind 'wandb'"):
        make_tracker("wandb")


def test_make_tracker_is_case_sensitive():
    with pytest.raises(ValueError):
        make_tracker("Local", path="x")


def test_make_tracker_local_requires_path():
    with pytest.raises(TypeError):
        make_tracker("local")


# --------------------------------------------------------------------------
# Failure / identity / generation fields, log_failure
# --------------------------------------------------------------------------


def test_local_logs_error_warnings_identity_and_generation(tmp_path):
    cfg = {
        "seed": 1,
        "generation": {
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 5,
            "num_samples": 3,
            "max_new_tokens": 12,
        },
    }
    m = make_manifest(
        config=cfg,
        status="failed",
        error="boom",
        warnings=["fp16 overflow"],
        tokenizer_hash="tok",
        model_config_hash="mc",
        attn_implementation="sdpa",
    )
    t = LocalJsonlTracker(tmp_path / "t.jsonl")
    t.log_run(m)
    e = t.list_runs()[0]
    assert e["error"] == "boom" and e["warnings"] == ["fp16 overflow"]
    assert (e["tokenizer_hash"], e["model_config_hash"], e["attn_implementation"]) == (
        "tok",
        "mc",
        "sdpa",
    )
    assert e["generation"] == cfg["generation"]


def test_local_missing_identity_and_generation_are_none(tmp_path):
    t = LocalJsonlTracker(tmp_path / "t.jsonl")
    t.log_run(make_manifest())
    e = t.list_runs()[0]
    assert e["error"] is None and e["warnings"] == [] and e["tokenizer_hash"] is None
    assert e["generation"]["do_sample"] is None and e["generation"]["max_new_tokens"] is None


def test_local_log_failure_entry(tmp_path):
    from behavior_engine.core import ModelSpec, ProbeSetRef, RunConfig

    t = LocalJsonlTracker(tmp_path / "sub" / "t.jsonl")
    cfg = RunConfig(ModelSpec("x", device="cuda"), ProbeSetRef("p", "1"), seed=3, tags=("a",))
    t.log_failure(cfg.to_dict(), "model not found")
    t.log_failure({"seed": 3, "model": {"name_or_path": "x"}}, "incomplete config")
    e, e2 = t.list_runs()
    assert e["run_id"] is None and e["status"] == "failed_before_run"
    # Same hash as real runs of this config (tags and device excluded).
    assert e["error"] == "model not found" and e["config_hash"] == cfg.config_hash()
    assert e2["config_hash"] is None
    assert datetime.fromisoformat(e["logged_at"]).utcoffset().total_seconds() == 0
    assert t.find("run-1") == []


def test_log_failure_uncomputable_hash_is_none(tmp_path):
    t = LocalJsonlTracker(tmp_path / "t.jsonl")
    t.log_failure({"bad": object()}, "x")
    assert t.list_runs()[0]["config_hash"] is None


def test_null_tracker_log_failure_is_noop():
    assert NullTracker().log_failure({"a": 1}, "err") is None


def test_mlflow_logs_identity_generation_and_failure(fake_mlflow):
    m = make_manifest(
        config={"seed": 1, "generation": {"do_sample": True, "max_new_tokens": 4}},
        error="oops",
        warnings=["w1"],
        tokenizer_hash="tok",
        model_config_hash="mc",
        attn_implementation="eager",
    )
    tracker = MlflowTracker()
    tracker.log_run(m)
    by_name = {name: payload for name, payload in fake_mlflow.calls}
    params, tags = by_name["log_params"], by_name["set_tags"]
    assert params["tokenizer_hash"] == "tok" and params["model_config_hash"] == "mc"
    assert params["attn_implementation"] == "eager"
    assert params["generation.do_sample"] == "True" and params["generation.max_new_tokens"] == "4"
    assert params["generation.top_p"] == ""
    assert tags["error"] == "oops" and json.loads(tags["warnings"]) == ["w1"]

    fake_mlflow.calls.clear()
    from behavior_engine.core import ModelSpec, ProbeSetRef, RunConfig

    cfg = RunConfig(ModelSpec("x"), ProbeSetRef("p", "1"), seed=1)
    tracker.log_failure(cfg.to_dict(), "early failure")
    by_name = {name: payload for name, payload in fake_mlflow.calls}
    assert by_name["set_tags"]["status"] == "failed_before_run"
    assert by_name["set_tags"]["error"] == "early failure"
    assert by_name["log_params"]["config_hash"] == cfg.config_hash()
