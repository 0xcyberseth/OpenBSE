"""Shared fixtures: tiny offline models (session-scoped, built once per test session)."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@pytest.fixture(scope="session")
def tiny_models(tmp_path_factory):
    """Dict arch -> local model dir. gpt2/llama are causal_lm, bert is seq_cls (3 labels)."""
    from behavior_engine.testing.tiny import make_tiny_model

    root = tmp_path_factory.mktemp("tiny_models")
    return {arch: make_tiny_model(arch, root / arch) for arch in ("gpt2", "llama", "bert")}


@pytest.fixture(scope="session")
def tiny_bert_base(tmp_path_factory):
    from behavior_engine.testing.tiny import make_tiny_model

    return make_tiny_model("bert", tmp_path_factory.mktemp("tiny_bert_base"), task="base")
