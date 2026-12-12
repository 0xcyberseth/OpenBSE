"""Tests for harness.loader (tiny offline models, CPU)."""

from __future__ import annotations

import shutil

import pytest
import torch

from behavior_engine.core import ConfigError, ModelSpec
from behavior_engine.harness import load_model, weights_checksum
from behavior_engine.harness import loader as loader_mod
from behavior_engine.harness.loader import LoadedModel


@pytest.fixture(scope="module")
def specs(tiny_models, tiny_bert_base):
    return {
        "gpt2": ModelSpec(str(tiny_models["gpt2"]), task="causal_lm"),
        "llama": ModelSpec(str(tiny_models["llama"]), task="causal_lm"),
        "bert": ModelSpec(str(tiny_models["bert"]), task="seq_cls"),
        "bert_base": ModelSpec(str(tiny_bert_base), task="base"),
    }


EXPECTED_CLASS = {
    "gpt2": "GPT2LMHeadModel",
    "llama": "LlamaForCausalLM",
    "bert": "BertForSequenceClassification",
    "bert_base": "BertModel",
}


@pytest.mark.parametrize("arch", ["gpt2", "llama", "bert", "bert_base"])
def test_load_all_archs(specs, arch):
    lm = load_model(specs[arch])
    assert isinstance(lm, LoadedModel)
    assert lm.model_class == EXPECTED_CLASS[arch] == type(lm.model).__name__
    assert not lm.model.training
    assert all(not m.training for m in lm.model.modules())
    assert all(not p.requires_grad for p in lm.model.parameters())
    assert lm.spec == specs[arch]
    assert lm.revision is None  # local path, no explicit revision
    assert lm.device == torch.device("cpu")
    assert lm.checksum.startswith("sha256:") and len(lm.checksum) == len("sha256:") + 64
    assert lm.tokenizer.pad_token is not None
    enc = lm.tokenizer(["hello"], return_tensors="pt")
    with torch.no_grad():
        out = lm.model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            output_hidden_states=True,
        )
    assert lm.n_hidden_states == len(out.hidden_states) == 4


def test_dtype_kwarg_matches_installed_transformers():
    import transformers
    from packaging.version import Version

    expected = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    assert loader_mod._dtype_kwarg_name() == expected


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_load_dtype(specs, dtype):
    spec = ModelSpec(specs["gpt2"].name_or_path, dtype=dtype)
    lm = load_model(spec)
    want = getattr(torch, dtype)
    assert all(p.dtype == want for p in lm.model.parameters())


def test_checksum_deterministic_and_sensitive(specs):
    a = load_model(specs["gpt2"])
    b = load_model(specs["gpt2"])
    assert a.checksum == b.checksum == weights_checksum(a.model)
    param = dict(b.model.named_parameters())["transformer.h.1.mlp.c_fc.weight"]
    with torch.no_grad():
        old = param[0, 0].item()
        param[0, 0] += 1e-3
    assert weights_checksum(b.model) != a.checksum
    with torch.no_grad():
        param[0, 0] = old
    assert weights_checksum(b.model) == a.checksum


def test_checksum_differs_between_models_and_dtypes(specs):
    f32 = load_model(specs["gpt2"])
    bf16 = load_model(ModelSpec(specs["gpt2"].name_or_path, dtype="bfloat16"))
    llama = load_model(specs["llama"])
    assert len({f32.checksum, bf16.checksum, llama.checksum}) == 3
    # bf16 hashing is deterministic too (raw bytes via uint8 view)
    assert weights_checksum(bf16.model) == bf16.checksum


def test_checksum_includes_names_and_shapes():
    a = torch.nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        a.weight.copy_(torch.arange(6.0).reshape(3, 2))
    b = torch.nn.Linear(3, 2, bias=False)  # same bytes, different shape
    with torch.no_grad():
        b.weight.copy_(torch.arange(6.0).reshape(2, 3))
    assert weights_checksum(a) != weights_checksum(b)
    c = torch.nn.Sequential(a)  # same tensor, different name
    assert weights_checksum(a) != weights_checksum(c)


def _copy_with_tokenizer(src, dst, *, drop_pad: bool, drop_eos: bool):
    from transformers import AutoTokenizer

    shutil.copytree(src, dst)
    tok = AutoTokenizer.from_pretrained(src)
    if drop_pad:
        tok.pad_token = None
    if drop_eos:
        tok.eos_token = None
    tok.save_pretrained(dst)
    return dst


def test_pad_token_falls_back_to_eos(tiny_models, tmp_path):
    path = _copy_with_tokenizer(tiny_models["gpt2"], tmp_path / "m", drop_pad=True, drop_eos=False)
    lm = load_model(ModelSpec(str(path)))
    assert lm.tokenizer.pad_token == lm.tokenizer.eos_token == "[EOS]"
    assert lm.tokenizer.pad_token_id == lm.tokenizer.eos_token_id


def test_no_pad_and_no_eos_raises(tiny_models, tmp_path):
    path = _copy_with_tokenizer(tiny_models["gpt2"], tmp_path / "m", drop_pad=True, drop_eos=True)
    with pytest.raises(ValueError, match="neither a pad token nor an eos token"):
        load_model(ModelSpec(str(path)))


def test_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_model(ModelSpec(str(tmp_path / "nope")))
    with pytest.raises(FileNotFoundError):
        load_model(ModelSpec("./definitely/not/here"))


def test_invalid_spec_raises():
    with pytest.raises(ConfigError):
        load_model(ModelSpec("x", task="nope"))  # type: ignore[arg-type]


def test_device_auto_requires_accelerate(specs, monkeypatch):
    real = loader_mod.importlib.util.find_spec
    monkeypatch.setattr(
        loader_mod.importlib.util,
        "find_spec",
        lambda name, *a: None if name == "accelerate" else real(name, *a),
    )
    spec = ModelSpec(specs["gpt2"].name_or_path, device="auto")
    with pytest.raises(ImportError, match="accelerate"):
        load_model(spec)


def test_local_revision_reported_when_given(specs):
    spec = ModelSpec(specs["gpt2"].name_or_path, revision="v1")
    assert load_model(spec).revision == "v1"


def test_hub_revision_uses_commit_hash(specs, monkeypatch):
    """For hub ids the resolved commit hash wins over spec.revision when exposed."""
    real_auto = loader_mod._auto_class

    def fake_auto(task, commit):
        cls = real_auto(task)

        class Wrapper:
            @staticmethod
            def from_pretrained(name, **kw):
                m = cls.from_pretrained(name, **kw)
                if commit is not None:
                    m.config._commit_hash = commit
                return m

        return Wrapper

    monkeypatch.setattr(loader_mod, "_is_local_path", lambda name: False)
    monkeypatch.setattr(loader_mod, "_auto_class", lambda task: fake_auto(task, "abc123"))
    spec = ModelSpec(specs["gpt2"].name_or_path, revision="main")
    assert load_model(spec).revision == "abc123"
    monkeypatch.setattr(loader_mod, "_auto_class", lambda task: fake_auto(task, None))
    assert load_model(spec).revision == "main"


def test_is_local_path_heuristic(tmp_path):
    assert loader_mod._is_local_path(str(tmp_path))
    assert loader_mod._is_local_path("./x")
    assert loader_mod._is_local_path("/abs/x")
    assert loader_mod._is_local_path("a/b/c")
    assert not loader_mod._is_local_path("org/model")
    assert not loader_mod._is_local_path("gpt2")
