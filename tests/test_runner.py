"""Tests for harness.runner (tiny offline models, CPU, in-memory FakeWriter)."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import math
import re

import numpy as np
import pandas as pd
import pytest
import torch
from fakes import FakeWriter

from behavior_engine.core import (
    CaptureSpec,
    ConfigError,
    GenerationSpec,
    LayerError,
    ModelSpec,
    ProbeItem,
    ProbeSet,
    ProbeSetRef,
    RunConfig,
)
from behavior_engine.core.types import (
    OUTPUT_COLUMNS_CAUSAL_LM,
    OUTPUT_COLUMNS_COMMON,
    OUTPUT_COLUMNS_GENERATION,
    OUTPUT_COLUMNS_SEQ_CLS,
)
from behavior_engine.harness import (
    build_generation_config,
    load_model,
    output_columns,
    run_inference,
    select_per_token_indices,
)
from behavior_engine.harness.runner import _generated_sample

TEXTS = [
    "a",
    "hello world",
    "The quick brown fox jumps over",
    "xyz!",
    "short one",
    "a much longer input sentence is here",
    "ok",
]
PROBES = ProbeSet(
    "unit", "1", tuple(ProbeItem(f"id{i}", t) for i, t in enumerate(TEXTS)), kind="reference"
)
REF = ProbeSetRef("unit", "1")
ARCHES = ["gpt2", "llama", "bert", "bert_base"]
MODULE_BLOCK0 = {
    "gpt2": "transformer.h.0",
    "llama": "model.layers.0",
    "bert": "bert.encoder.layer.0",
    "bert_base": "encoder.layer.0",
}


@pytest.fixture(scope="module")
def loaded(tiny_models, tiny_bert_base):
    return {
        "gpt2": load_model(ModelSpec(str(tiny_models["gpt2"]), task="causal_lm")),
        "llama": load_model(ModelSpec(str(tiny_models["llama"]), task="causal_lm")),
        "bert": load_model(ModelSpec(str(tiny_models["bert"]), task="seq_cls")),
        "bert_base": load_model(ModelSpec(str(tiny_bert_base), task="base")),
    }


def make_config(lm, probe_ref=REF, **kw) -> RunConfig:
    capture = kw.pop("capture", CaptureSpec())
    generation = kw.pop("generation", GenerationSpec())
    return RunConfig(lm.spec, probe_ref, capture=capture, generation=generation, **kw)


def run(lm, config, probes=PROBES, **kw):
    w = FakeWriter()
    res = run_inference(config, lm, probes, w, **kw)
    w.assert_complete()
    return w, res


def manual_forward(lm, text, max_length=512):
    """Unbatched, unpadded reference forward pass."""
    enc = lm.tokenizer([text], truncation=True, max_length=max_length, return_tensors="pt")
    with torch.no_grad():
        out = lm.model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            output_hidden_states=True,
        )
    return enc["input_ids"][0], out


# --------------------------------------------------------------------------
# schema
# --------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ARCHES)
def test_columns_match_schema(loaded, arch):
    lm = loaded[arch]
    w, _ = run(lm, make_config(lm, batch_size=4))
    expected = {
        "gpt2": OUTPUT_COLUMNS_COMMON + OUTPUT_COLUMNS_CAUSAL_LM,
        "llama": OUTPUT_COLUMNS_COMMON + OUTPUT_COLUMNS_CAUSAL_LM,
        "bert": OUTPUT_COLUMNS_COMMON + OUTPUT_COLUMNS_SEQ_CLS,
        "bert_base": OUTPUT_COLUMNS_COMMON,
    }[arch]
    assert list(w.outputs.columns) == list(expected)
    assert list(w.outputs["input_index"]) == list(range(len(TEXTS)))
    assert list(w.outputs["input_id"]) == [f"id{i}" for i in range(len(TEXTS))]
    assert w.outputs["input_index"].dtype == np.int64
    assert w.outputs["n_tokens"].dtype == np.int64
    assert w.outputs["truncated"].dtype == bool
    pd.testing.assert_frame_equal(w.probe_items, PROBES.to_frame())
    assert w.calls[0] == "write_probe_items" and w.calls[-1] == "write_outputs"
    assert w.manifest is None  # finalize is the pipeline's job


def test_columns_with_generation(loaded):
    lm = loaded["gpt2"]
    cfg = make_config(lm, generation=GenerationSpec(max_new_tokens=3), batch_size=4)
    w, _ = run(lm, cfg)
    want = OUTPUT_COLUMNS_COMMON + OUTPUT_COLUMNS_CAUSAL_LM + OUTPUT_COLUMNS_GENERATION
    assert list(w.outputs.columns) == list(want) == list(output_columns(cfg))
    assert w.outputs["generated_n_tokens"].dtype == np.int64


# --------------------------------------------------------------------------
# activations: batch/padding invariance, pooling, per-token
# --------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ARCHES)
def test_pooled_activations_match_unbatched_forward(loaded, arch):
    lm = loaded[arch]
    capture = CaptureSpec(
        layers=(0, 1, -1, f"module:{MODULE_BLOCK0[arch]}"),
        pools=("mean", "last", "first"),
        per_token_inputs=len(TEXTS),
        store_dtype="float32",
    )
    w1, res1 = run(lm, make_config(lm, capture=capture, batch_size=1))
    w3, res3 = run(lm, make_config(lm, capture=capture, batch_size=3))
    last = lm.n_hidden_states - 1
    mod_key = f"mod_{MODULE_BLOCK0[arch]}"
    assert res1.layer_keys == {
        "0": "hs_000",
        "1": "hs_001",
        "-1": f"hs_{last:03d}",
        f"module:{MODULE_BLOCK0[arch]}": mod_key,
    }
    assert list(res1.layer_keys) == ["0", "1", "-1", f"module:{MODULE_BLOCK0[arch]}"]
    assert res1.hidden_sizes == dict.fromkeys(res1.layer_keys.values(), 32)
    assert res1.per_token_input_indices == list(range(len(TEXTS)))
    assert res1.warnings == []

    hs_for_key = {"hs_000": 0, "hs_001": 1, f"hs_{last:03d}": last, mod_key: 1}
    for i, text in enumerate(TEXTS):
        ids, out = manual_forward(lm, text)
        n = len(ids)
        assert w1.outputs.loc[i, "n_tokens"] == n
        for key, hidx in hs_for_key.items():
            h = out.hidden_states[hidx][0].float().numpy()  # [n, H]
            ref = {"mean": h.mean(0), "last": h[n - 1], "first": h[0]}
            for pool, want in ref.items():
                for w in (w1, w3):
                    got = w.activations[(key, pool)][i]
                    np.testing.assert_allclose(
                        got, want, atol=1e-5, rtol=0, err_msg=f"{key} {pool}"
                    )
            for w in (w1, w3):
                pt = w.per_token[(key, i)]
                assert pt.shape == (n, 32) and pt.dtype == np.float32
                np.testing.assert_allclose(pt, h, atol=1e-5, rtol=0)
                np.testing.assert_allclose(
                    pt.mean(0), w.activations[(key, "mean")][i], atol=1e-6, rtol=0
                )
    # batch size 1 vs 3 directly
    for k in w1.activations:
        np.testing.assert_allclose(w1.activations[k], w3.activations[k], atol=1e-5, rtol=0)


def test_last_and_first_pool_pick_right_positions(loaded):
    """Use the embedding layer of gpt2 minus position embeddings: identifies the token."""
    lm = loaded["gpt2"]
    capture = CaptureSpec(
        layers=("module:transformer.wte",), pools=("last", "first"), store_dtype="float32"
    )
    w, _ = run(lm, make_config(lm, capture=capture, batch_size=4))
    wte = lm.model.transformer.wte.weight.detach().numpy()
    for i, text in enumerate(TEXTS):
        ids = lm.tokenizer([text])["input_ids"][0]
        np.testing.assert_array_equal(
            w.activations[("mod_transformer.wte", "first")][i], wte[ids[0]]
        )
        np.testing.assert_array_equal(
            w.activations[("mod_transformer.wte", "last")][i], wte[ids[-1]]
        )


def test_mean_pool_store_float16(loaded):
    lm = loaded["llama"]
    capture = CaptureSpec(layers=(2,), pools=("mean",), per_token_inputs=2)
    w16, res = run(lm, make_config(lm, capture=capture, batch_size=2))
    w32, _ = run(
        lm,
        make_config(lm, capture=dataclasses.replace(capture, store_dtype="float32"), batch_size=2),
    )
    a16 = w16.activations[("hs_002", "mean")]
    assert a16.dtype == np.float16
    assert res.warnings == []
    np.testing.assert_array_equal(a16, w32.activations[("hs_002", "mean")].astype(np.float16))
    assert len(res.per_token_input_indices) == 2
    for i in res.per_token_input_indices:
        assert w16.per_token[("hs_002", i)].dtype == np.float16


def test_no_layers_writes_no_activations(loaded):
    lm = loaded["gpt2"]
    w, res = run(lm, make_config(lm, capture=CaptureSpec(layers=(), per_token_inputs=3)))
    assert w.activations == {} and w.per_token == {}
    assert res.layer_keys == {} and res.hidden_sizes == {}
    assert res.per_token_input_indices == []  # nothing captured, nothing claimed
    assert "write_per_token" not in w.calls and "init_activations" not in w.calls
    assert len(w.outputs) == len(TEXTS)


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
def test_module_hook_block0_equals_hidden_states_1(loaded, arch):
    lm = loaded[arch]
    sel = f"module:{MODULE_BLOCK0[arch]}"
    capture = CaptureSpec(layers=(1, sel), pools=("mean", "last"), store_dtype="float32")
    w, res = run(lm, make_config(lm, capture=capture, batch_size=3))
    key = res.layer_keys[sel]
    for pool in ("mean", "last"):
        np.testing.assert_array_equal(w.activations[(key, pool)], w.activations[("hs_001", pool)])


def _hook_snapshot(model):
    """Forward hooks per module (transformers 5 installs its own persistent capture hooks)."""
    return {name: tuple(m._forward_hooks) for name, m in model.named_modules()}


def test_module_non_3d_output_raises_and_hooks_removed(loaded):
    lm = loaded["bert"]
    run(lm, make_config(lm, capture=CaptureSpec(layers=(1,))))  # let transformers add its hooks
    before = _hook_snapshot(lm.model)
    capture = CaptureSpec(layers=("module:bert.pooler.dense", 1))
    with pytest.raises(ValueError, match=r"bert\.pooler\.dense.*3-D"):
        run_inference(make_config(lm, capture=capture), lm, PROBES, FakeWriter())
    assert _hook_snapshot(lm.model) == before


def test_missing_module_raises(loaded):
    lm = loaded["gpt2"]
    before = _hook_snapshot(lm.model)
    capture = CaptureSpec(layers=("module:transformer.h.0", "module:transformer.h.99"))
    with pytest.raises(LayerError, match="not found"):
        run_inference(make_config(lm, capture=capture), lm, PROBES, FakeWriter())
    assert _hook_snapshot(lm.model) == before


def test_layer_out_of_range_and_duplicate_resolution(loaded):
    lm = loaded["gpt2"]
    with pytest.raises(LayerError, match="out of range"):
        run_inference(make_config(lm, capture=CaptureSpec(layers=(4,))), lm, PROBES, FakeWriter())
    with pytest.raises(LayerError, match="already uses"):
        run_inference(
            make_config(lm, capture=CaptureSpec(layers=(3, -1))), lm, PROBES, FakeWriter()
        )


def test_fp16_overflow_warns(loaded):
    lm = loaded["gpt2"]
    block = lm.model.transformer.h[0]

    def scale(_m, _i, out):
        if isinstance(out, tuple):
            return (out[0] * 1e9, *out[1:])
        return out * 1e9

    handle = block.register_forward_hook(scale)
    try:
        capture = CaptureSpec(
            layers=("module:transformer.h.0",),
            pools=("mean",),
            per_token_inputs=1,
            fp16_overflow="warn",
        )
        w, res = run(lm, make_config(lm, capture=capture))
    finally:
        handle.remove()
    assert any(
        "overflow" in m and "mod_transformer.h.0" in m and "(mean)" in m for m in res.warnings
    )
    assert any("per_token" in m for m in res.warnings)
    assert np.isinf(w.activations[("mod_transformer.h.0", "mean")]).any()


# --------------------------------------------------------------------------
# outputs
# --------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
def test_causal_lm_scores_match_manual(loaded, arch):
    lm = loaded[arch]
    w, _ = run(lm, make_config(lm, batch_size=3, top_k=7))
    vocab = lm.model.config.vocab_size
    for i, text in enumerate(TEXTS):
        ids, out = manual_forward(lm, text)
        logits = out.logits[0].float()
        lp = torch.log_softmax(logits, -1)
        want = lp[:-1].gather(1, ids[1:, None]).squeeze(1).numpy()
        row = w.outputs.iloc[i]
        assert len(row["prompt_token_logprobs"]) == len(ids) - 1
        np.testing.assert_allclose(row["prompt_token_logprobs"], want, atol=1e-5)
        assert row["prompt_mean_logprob"] == pytest.approx(float(want.mean()), abs=1e-5)
        topk = row["next_topk_logprobs"]
        assert len(topk) == len(row["next_topk_ids"]) == 7
        assert all(a >= b for a, b in zip(topk, topk[1:], strict=False))
        assert all(x <= 0 for x in topk)
        np.testing.assert_allclose(topk, torch.topk(lp[-1], 7).values.numpy(), atol=1e-5)
        assert row["next_topk_ids"][0] == int(torch.argmax(logits[-1]))
        assert 0 <= row["next_entropy"] <= math.log(vocab) + 1e-6
        ent = float(-(lp[-1].exp() * lp[-1]).sum())
        assert row["next_entropy"] == pytest.approx(ent, abs=1e-5)
        top2 = torch.topk(logits[-1], 2).values
        assert row["next_margin"] == pytest.approx(float(top2[0] - top2[1]), abs=1e-5)


def test_top_k_clamped_to_vocab(loaded):
    lm = loaded["gpt2"]
    w, _ = run(lm, make_config(lm, top_k=10_000))
    vocab = lm.model.config.vocab_size
    row = w.outputs.iloc[0]
    assert len(row["next_topk_ids"]) == vocab
    assert sorted(row["next_topk_ids"]) == list(range(vocab))
    assert math.isclose(sum(math.exp(x) for x in row["next_topk_logprobs"]), 1.0, rel_tol=1e-4)


def test_single_token_prompt_has_nan_mean(loaded):
    lm = loaded["gpt2"]
    probes = ProbeSet("unit", "1", (ProbeItem("empty", ""), ProbeItem("b", "bb")))
    w, _ = run(lm, make_config(lm), probes=probes)
    row = w.outputs.iloc[0]
    assert row["n_tokens"] == 1  # just BOS
    assert row["prompt_token_logprobs"] == []
    assert math.isnan(row["prompt_mean_logprob"])
    assert len(w.outputs.iloc[1]["prompt_token_logprobs"]) == 2


def test_zero_token_input_raises(loaded):
    lm = loaded["gpt2"]
    tok = copy.deepcopy(lm.tokenizer)
    tok.backend_tokenizer.post_processor = None  # no BOS -> "" has zero tokens
    lm2 = dataclasses.replace(lm, tokenizer=tok)
    probes = ProbeSet("unit", "1", (ProbeItem("a", "x"), ProbeItem("empty", "")))
    with pytest.raises(ValueError, match="zero tokens"):
        run_inference(make_config(lm2), lm2, probes, FakeWriter())


def test_seq_cls_scores_match_manual(loaded):
    lm = loaded["bert"]
    w, _ = run(lm, make_config(lm, batch_size=3))
    for i, text in enumerate(TEXTS):
        _, out = manual_forward(lm, text)
        logits = out.logits[0].float()
        lp = torch.log_softmax(logits, -1)
        row = w.outputs.iloc[i]
        np.testing.assert_allclose(row["class_logprobs"], lp.numpy(), atol=1e-5)
        assert len(row["class_logprobs"]) == 3
        assert row["predicted_label"] == int(torch.argmax(logits))
        assert row["max_prob"] == pytest.approx(float(lp.exp().max()), abs=1e-6)
        assert 0 <= row["entropy"] <= math.log(3) + 1e-6
        s = torch.sort(logits, descending=True).values
        assert row["margin"] == pytest.approx(float(s[0] - s[1]), abs=1e-5)


def test_seq_cls_single_class_margin_nan(tmp_path):
    from behavior_engine.testing.tiny import make_tiny_model

    path = make_tiny_model("bert", tmp_path / "b1", num_labels=1)
    lm = load_model(ModelSpec(str(path), task="seq_cls"))
    w, _ = run(lm, make_config(lm))
    assert w.outputs["margin"].isna().all()
    assert (w.outputs["max_prob"] == 1.0).all()
    assert (w.outputs["entropy"] == 0.0).all()
    assert (w.outputs["predicted_label"] == 0).all()


@pytest.mark.parametrize("arch", ["gpt2", "bert"])
def test_truncation_flag(loaded, arch):
    lm = loaded[arch]
    probes = ProbeSet("unit", "1", (ProbeItem("short", "ab"), ProbeItem("long", "x" * 40)))
    capture = CaptureSpec(layers=(1,), pools=("mean", "last"), store_dtype="float32")
    w, _ = run(lm, make_config(lm, capture=capture, max_length=6), probes=probes)
    assert list(w.outputs["truncated"]) == [False, True]
    assert w.outputs.loc[1, "n_tokens"] == 6
    ids, out = manual_forward(lm, "x" * 40, max_length=6)
    assert len(ids) == 6
    np.testing.assert_allclose(
        w.activations[("hs_001", "mean")][1], out.hidden_states[1][0].mean(0).numpy(), atol=1e-5
    )
    # exactly max_length tokens is not truncation
    exact = "x" * (5 if arch == "gpt2" else 4)
    w2, _ = run(
        lm,
        make_config(lm, max_length=6),
        probes=ProbeSet("unit", "1", (ProbeItem("e", exact),)),
    )
    assert w2.outputs.loc[0, "n_tokens"] == 6
    assert not w2.outputs.loc[0, "truncated"]


# --------------------------------------------------------------------------
# generation
# --------------------------------------------------------------------------


def manual_greedy(lm, text, max_new_tokens):
    ids = lm.tokenizer([text], return_tensors="pt")["input_ids"]
    eos = lm.tokenizer.eos_token_id
    toks, lps = [], []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = lm.model(input_ids=ids).logits[0, -1].float()
            lp = torch.log_softmax(logits, -1)
            nxt = int(torch.argmax(logits))
            toks.append(nxt)
            lps.append(float(lp[nxt]))
            if nxt == eos:
                break
            ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
    return toks, lps


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
def test_greedy_generation_matches_manual_loop(loaded, arch):
    lm = loaded[arch]
    cfg = make_config(lm, generation=GenerationSpec(max_new_tokens=5), batch_size=3)
    w, _ = run(lm, cfg)
    for i, text in enumerate(TEXTS):
        toks, lps = manual_greedy(lm, text, 5)
        row = w.outputs.iloc[i]
        assert row["generated_token_ids"] == toks
        np.testing.assert_allclose(row["generated_token_logprobs"], lps, atol=1e-5)
        assert row["generated_n_tokens"] == len(toks)
        assert row["generated_mean_logprob"] == pytest.approx(float(np.mean(lps)), abs=1e-5)
        assert row["generated_text"] == lm.tokenizer.decode(toks, skip_special_tokens=True)


def test_model_shipped_generation_defaults_do_not_leak(loaded):
    lm = loaded["gpt2"]
    cfg = make_config(lm, generation=GenerationSpec(max_new_tokens=5), batch_size=3)
    w_ref, _ = run(lm, cfg)
    gc = lm.model.generation_config
    saved = copy.deepcopy(gc)
    try:
        gc.do_sample = True
        gc.top_k = 2
        gc.temperature = 0.05
        gc.repetition_penalty = 5.0
        gc.no_repeat_ngram_size = 1
        w, _ = run(lm, cfg)
    finally:
        lm.model.generation_config = saved
    pd.testing.assert_frame_equal(w.outputs, w_ref.outputs, check_exact=True)


def test_sampled_logprobs_are_unwarped(loaded):
    """Teacher-force each sampled sequence unbatched: logprobs come from raw logits (T=1)."""
    lm = loaded["gpt2"]
    gen = GenerationSpec(
        max_new_tokens=5, do_sample=True, temperature=0.5, top_p=0.8, num_samples=2
    )
    w, _ = run(lm, make_config(lm, generation=gen, batch_size=4))
    for i, text in enumerate(TEXTS):
        prompt = lm.tokenizer([text], return_tensors="pt")["input_ids"]
        row = w.outputs.iloc[i]
        for s in range(2):
            ids = row["generated_token_ids"][s]
            full = torch.cat([prompt, torch.tensor([ids])], dim=1)
            with torch.no_grad():
                logits = lm.model(input_ids=full).logits[0].float()
            lp = torch.log_softmax(logits[prompt.shape[1] - 1 : -1], -1)
            want = lp.gather(1, torch.tensor(ids)[:, None]).squeeze(1).numpy()
            np.testing.assert_allclose(row["generated_token_logprobs"][s], want, atol=1e-5)


def test_bfloat16_model_runs_with_fp32_pooling(tiny_models):
    lm = load_model(ModelSpec(str(tiny_models["llama"]), dtype="bfloat16"))
    capture = CaptureSpec(layers=(1, -1), pools=("mean", "last"), store_dtype="float32")
    w, res = run(lm, make_config(lm, capture=capture, batch_size=1))
    for i, text in enumerate(TEXTS):
        _, out = manual_forward(lm, text)
        h = out.hidden_states[1][0].float().numpy()
        np.testing.assert_allclose(w.activations[("hs_001", "mean")][i], h.mean(0), atol=1e-5)
        np.testing.assert_array_equal(w.activations[("hs_001", "last")][i], h[-1])
    row = w.outputs.iloc[2]
    assert all(np.isfinite(row["prompt_token_logprobs"]))
    assert res.warnings == []


def test_build_generation_config():
    greedy = build_generation_config(GenerationSpec(max_new_tokens=4), 0, [3])
    assert greedy.do_sample is False and greedy.max_new_tokens == 4
    assert greedy.temperature is None and greedy.top_p is None and greedy.top_k is None
    assert greedy.pad_token_id == 0 and greedy.eos_token_id == 3
    # no [steps, batch, vocab] logits are kept: log-probs are recorded per step
    assert not greedy.output_logits and not greedy.output_scores
    assert greedy.return_dict_in_generate
    sampled = build_generation_config(
        GenerationSpec(max_new_tokens=2, do_sample=True, temperature=0.7, top_p=0.9, num_samples=3),
        0,
        [3, 5],
    )
    assert sampled.do_sample and sampled.temperature == 0.7 and sampled.top_p == 0.9
    assert sampled.top_k == 0 and sampled.num_return_sequences == 3
    assert sampled.eos_token_id == [3, 5]


def test_generated_sample_cuts_after_first_eos(loaded):
    tok = loaded["gpt2"].tokenizer
    tokens = torch.tensor([17, 18, 3, 0, 0])
    token_lps = -torch.rand(5, generator=torch.Generator().manual_seed(0))
    text, ids, lps, mean, n = _generated_sample(tokens, token_lps, {3}, tok)
    assert ids == [17, 18, 3] and n == 3 and len(lps) == 3
    np.testing.assert_allclose(lps, token_lps[:3].numpy(), atol=0)
    assert mean == pytest.approx(float(np.mean(lps)), abs=1e-6)
    assert text == "ab"  # [EOS] skipped
    _, ids2, _, _, n2 = _generated_sample(tokens[:2], token_lps[:2], {3}, tok)
    assert ids2 == [17, 18] and n2 == 2  # no eos: keep everything
    # pad == eos: trailing pads are eos too; the cut is at the first one
    _, ids3, lps3, _, n3 = _generated_sample(torch.tensor([3, 3, 3]), token_lps[:3], {3}, tok)
    assert ids3 == [3] and n3 == 1 and len(lps3) == 1
    # nothing generated
    _, ids4, lps4, mean4, n4 = _generated_sample(
        torch.tensor([], dtype=torch.long), token_lps[:0], {3}, tok
    )
    assert ids4 == [] and lps4 == [] and n4 == 0 and math.isnan(mean4)


def test_generation_stops_at_eos(loaded):
    """Bias the LM head so EOS is likely; nothing may follow an EOS."""
    lm = loaded["gpt2"]
    eos = lm.tokenizer.eos_token_id
    head = lm.model.lm_head

    def bias(_m, _i, out):
        out = out.clone()
        out[..., eos] += 4.0
        return out

    handle = head.register_forward_hook(bias)
    try:
        cfg = make_config(
            lm,
            generation=GenerationSpec(max_new_tokens=8, do_sample=True, num_samples=3),
            batch_size=3,
        )
        w, _ = run(lm, cfg)
    finally:
        handle.remove()
    n_eos = 0
    for row in w.outputs.itertuples():
        for ids in row.generated_token_ids:
            assert eos not in ids[:-1]
            n_eos += ids[-1] == eos if ids else 0
            assert len(ids) == 8 or ids[-1] == eos
    assert n_eos > 0


# --------------------------------------------------------------------------
# reproducibility
# --------------------------------------------------------------------------


def _assert_runs_identical(a: FakeWriter, b: FakeWriter):
    pd.testing.assert_frame_equal(a.outputs, b.outputs, check_exact=True)
    assert a.activations.keys() == b.activations.keys()
    for k in a.activations:
        np.testing.assert_array_equal(a.activations[k], b.activations[k])
    assert a.per_token.keys() == b.per_token.keys()
    for k in a.per_token:
        np.testing.assert_array_equal(a.per_token[k], b.per_token[k])


@pytest.mark.parametrize("arch", ["gpt2", "llama", "bert"])
def test_two_runs_bit_identical(loaded, arch):
    lm = loaded[arch]
    gen = GenerationSpec(max_new_tokens=4) if arch != "bert" else GenerationSpec()
    capture = CaptureSpec(layers=(0, -1), pools=("mean", "last"), per_token_inputs=3)
    cfg = make_config(lm, capture=capture, generation=gen, batch_size=3)
    a, ra = run(lm, cfg)
    b, rb = run(lm, cfg)
    _assert_runs_identical(a, b)
    assert ra == rb


def test_sampled_generation_reproducible_and_seed_dependent(loaded):
    lm = loaded["llama"]
    gen = GenerationSpec(max_new_tokens=6, do_sample=True, temperature=1.3, num_samples=3)
    cfg = make_config(lm, generation=gen, batch_size=3, seed=11)
    a, _ = run(lm, cfg)
    b, _ = run(lm, cfg)
    pd.testing.assert_frame_equal(a.outputs, b.outputs, check_exact=True)
    c, _ = run(lm, dataclasses.replace(cfg, seed=12))
    assert list(a.outputs["generated_token_ids"]) != list(c.outputs["generated_token_ids"])
    # deterministic, seed-independent parts are unchanged
    pd.testing.assert_series_equal(a.outputs["next_entropy"], c.outputs["next_entropy"])
    for row in a.outputs.itertuples():
        for col in OUTPUT_COLUMNS_GENERATION:
            assert isinstance(getattr(row, col), list) and len(getattr(row, col)) == 3
        for s in range(3):
            ids = row.generated_token_ids[s]
            assert 1 <= len(ids) <= 6
            assert len(row.generated_token_logprobs[s]) == len(ids) == row.generated_n_tokens[s]
            assert row.generated_mean_logprob[s] == pytest.approx(
                float(np.mean(row.generated_token_logprobs[s])), abs=1e-6
            )
            assert isinstance(row.generated_text[s], str)
            assert all(x <= 0 for x in row.generated_token_logprobs[s])
        # three samples of the same input are not all identical
        assert len({tuple(x) for x in row.generated_token_ids}) > 1


# --------------------------------------------------------------------------
# validation, progress, global state
# --------------------------------------------------------------------------


def test_mismatched_probe_set_raises(loaded):
    lm = loaded["gpt2"]
    with pytest.raises(ValueError, match="does not match config"):
        run_inference(make_config(lm, probe_ref=ProbeSetRef("unit", "2")), lm, PROBES, FakeWriter())
    with pytest.raises(ValueError, match="does not match config"):
        run_inference(
            make_config(lm, probe_ref=ProbeSetRef("other", "1")), lm, PROBES, FakeWriter()
        )


def test_mismatched_model_spec_raises(loaded):
    lm = loaded["gpt2"]
    cfg = RunConfig(dataclasses.replace(lm.spec, dtype="bfloat16"), REF)
    with pytest.raises(ValueError, match="does not match config.model"):
        run_inference(cfg, lm, PROBES, FakeWriter())


def test_empty_probe_set_raises(loaded):
    lm = loaded["gpt2"]
    w = FakeWriter()
    with pytest.raises(ValueError, match="empty"):
        run_inference(make_config(lm), lm, ProbeSet("unit", "1", ()), w)
    assert w.calls == []


def test_invalid_config_raises(loaded):
    lm = loaded["bert"]
    cfg = make_config(lm, generation=GenerationSpec(max_new_tokens=3))
    with pytest.raises(ConfigError):
        run_inference(cfg, lm, PROBES, FakeWriter())


def test_progress_callback(loaded):
    lm = loaded["gpt2"]
    calls = []
    run(lm, make_config(lm, batch_size=3), progress=lambda d, t: calls.append((d, t)))
    assert calls == [(3, 7), (6, 7), (7, 7)]
    calls.clear()
    cfg = make_config(lm, batch_size=4, generation=GenerationSpec(max_new_tokens=2))
    run(lm, cfg, progress=lambda d, t: calls.append((d, t)))
    assert calls == [(4, 14), (7, 14), (11, 14), (14, 14)]


def test_global_state_restored(loaded):
    lm = loaded["gpt2"]
    lm.tokenizer.padding_side = "left"
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        run(lm, make_config(lm, generation=GenerationSpec(max_new_tokens=2), batch_size=3))
        assert lm.tokenizer.padding_side == "left"
        assert torch.are_deterministic_algorithms_enabled() == prev
        # also on failure
        with pytest.raises(LayerError):
            run_inference(
                make_config(lm, capture=CaptureSpec(layers=("module:nope",))),
                lm,
                PROBES,
                FakeWriter(),
            )
        assert lm.tokenizer.padding_side == "left"
        assert torch.are_deterministic_algorithms_enabled() == prev
    finally:
        lm.tokenizer.padding_side = "right"
    assert lm.model.generation_config.eos_token_id == 3  # swapped back after generation


def test_select_per_token_indices():
    assert select_per_token_indices(10, 0, 0) == []
    assert select_per_token_indices(0, 5, 0) == []
    assert select_per_token_indices(4, 10, 0) == [0, 1, 2, 3]
    a = select_per_token_indices(100, 5, 1)
    assert a == select_per_token_indices(100, 5, 1)
    assert a == sorted(a) and len(set(a)) == 5 and all(0 <= i < 100 for i in a)
    assert a == sorted(np.random.default_rng(1).choice(100, size=5, replace=False).tolist())
    assert a != select_per_token_indices(100, 5, 2)
    with pytest.raises(ValueError):
        select_per_token_indices(3, -1, 0)


def test_fake_writer_is_strict():
    w = FakeWriter()
    w.init_activations("hs_001", "mean", 3, 2, "float32")
    with pytest.raises(AssertionError):
        w.init_activations("hs_001", "mean", 3, 2, "float32")
    w.write_activations("hs_001", "mean", 0, np.zeros((2, 2), np.float32))
    with pytest.raises(AssertionError):
        w.write_activations("hs_001", "mean", 1, np.zeros((1, 2), np.float32))  # overlap
    with pytest.raises(AssertionError):
        w.write_activations("hs_001", "mean", 2, np.zeros((1, 3), np.float32))  # width
    with pytest.raises(AssertionError):
        w.write_activations("hs_001", "mean", 2, np.zeros((1, 2), np.float16))  # dtype
    with pytest.raises(AssertionError):
        w.write_activations("hs_002", "mean", 0, np.zeros((1, 2), np.float32))  # no init
    with pytest.raises(AssertionError):
        w.assert_complete()
    w.write_per_token("hs_001", 0, np.zeros((4, 2), np.float32))
    with pytest.raises(AssertionError):
        w.write_per_token("hs_001", 0, np.zeros((4, 2), np.float32))


# --------------------------------------------------------------------------
# input_token_ids
# --------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ARCHES)
def test_input_token_ids_match_tokenizer_and_per_token_rows(loaded, arch):
    lm = loaded[arch]
    texts = [*TEXTS, "y" * 40]
    capture = CaptureSpec(layers=(1,), pools=("mean",), per_token_inputs=len(texts))
    probes = ProbeSet("unit", "1", tuple(ProbeItem(f"id{i}", t) for i, t in enumerate(texts)))
    w, res = run(lm, make_config(lm, capture=capture, batch_size=3, max_length=12), probes=probes)
    assert res.per_token_input_indices == list(range(len(texts)))
    for i, text in enumerate(texts):
        row = w.outputs.iloc[i]
        want = lm.tokenizer([text], truncation=True, max_length=12)["input_ids"][0]
        got = row["input_token_ids"]
        assert isinstance(got, list) and all(type(x) is int for x in got)
        assert got == list(want)
        assert len(got) == row["n_tokens"]
        assert w.per_token[("hs_001", i)].shape[0] == len(got)
    assert w.outputs.iloc[-1]["truncated"] and w.outputs.iloc[-1]["n_tokens"] == 12


# --------------------------------------------------------------------------
# fp16 overflow policy
# --------------------------------------------------------------------------


@contextlib.contextmanager
def _scaled_block0(lm, factor=1e9):
    block = lm.model.transformer.h[0]

    def scale(_m, _i, out):
        if isinstance(out, tuple):
            return (out[0] * factor, *out[1:])
        return out * factor

    handle = block.register_forward_hook(scale)
    try:
        yield
    finally:
        handle.remove()


def test_fp16_overflow_error_is_default_and_stops_before_writing(loaded):
    lm = loaded["gpt2"]
    assert CaptureSpec().fp16_overflow == "error"
    capture = CaptureSpec(layers=(0, "module:transformer.h.0"), pools=("mean", "last"))
    w = FakeWriter()
    with _scaled_block0(lm), pytest.raises(ValueError) as ei:
        run_inference(make_config(lm, capture=capture, batch_size=3), lm, PROBES, w)
    msg = str(ei.value)
    assert "mod_transformer.h.0" in msg and "(mean)" in msg
    assert re.search(r": \d+ finite fp32 value", msg)
    assert "store_dtype: float32" in msg
    # the overflowing values were never written; nothing came after
    assert not w.written_rows[("mod_transformer.h.0", "mean")].any()
    assert not w.written_rows[("mod_transformer.h.0", "last")].any()
    assert w.outputs is None and "write_outputs" not in w.calls
    # hs_000 (before the failing layer) got the first batch only; no later batch ran
    assert w.written_rows[("hs_000", "mean")].tolist() == [True] * 3 + [False] * 4


def test_fp16_overflow_error_on_per_token(loaded):
    lm = loaded["gpt2"]
    # pooled mean is fine, only the per-token rows overflow: scale one position only
    block = lm.model.transformer.h[0]

    def spike(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone()
        h[:, 0, 0] = 1e6  # position 0 only: overflows "first" and per-token, not "last"
        return (h, *out[1:]) if isinstance(out, tuple) else h

    handle = block.register_forward_hook(spike)
    try:
        capture = CaptureSpec(
            layers=("module:transformer.h.0",), pools=("first",), per_token_inputs=1
        )
        capture_ok = dataclasses.replace(capture, pools=("last",))
        with pytest.raises(ValueError, match=r"\(per_token\).*store_dtype: float32"):
            run_inference(make_config(lm, capture=capture_ok), lm, PROBES, FakeWriter())
        with pytest.raises(ValueError, match=r"\(first\)"):
            run_inference(make_config(lm, capture=capture), lm, PROBES, FakeWriter())
    finally:
        handle.remove()


def test_fp16_overflow_irrelevant_for_float32_store(loaded):
    lm = loaded["gpt2"]
    capture = CaptureSpec(
        layers=("module:transformer.h.0",), pools=("mean",), store_dtype="float32"
    )
    with _scaled_block0(lm):
        _, res = run(lm, make_config(lm, capture=capture))
    assert res.warnings == []


# --------------------------------------------------------------------------
# position limits (tiny models have 128 positions)
# --------------------------------------------------------------------------

LONG = ProbeSet(
    "unit", "1", (ProbeItem("short", "abc"), ProbeItem("long", "z" * 300), ProbeItem("x", "q"))
)


@pytest.mark.parametrize("arch", ARCHES)
def test_max_length_clamped_to_model_positions(loaded, arch):
    lm = loaded[arch]
    capture = CaptureSpec(layers=(1,), pools=("mean",), per_token_inputs=3, store_dtype="float32")
    w, res = run(lm, make_config(lm, capture=capture, max_length=512, batch_size=2), probes=LONG)
    assert list(w.outputs["n_tokens"])[1] == 128
    assert list(w.outputs["truncated"]) == [False, True, False]
    assert len(w.outputs.iloc[1]["input_token_ids"]) == 128
    assert w.per_token[("hs_001", 1)].shape == (128, 32)
    clamp = [m for m in res.warnings if "maximum positions" in m]
    assert len(clamp) == 1
    assert "max_length=512" in clamp[0] and "(128)" in clamp[0] and "1 input(s)" in clamp[0]
    # same as asking for 128 directly, minus the warning
    w128, res128 = run(lm, make_config(lm, capture=capture, max_length=128, batch_size=2), LONG)
    pd.testing.assert_frame_equal(w.outputs, w128.outputs)
    np.testing.assert_array_equal(
        w.activations[("hs_001", "mean")], w128.activations[("hs_001", "mean")]
    )
    assert res128.warnings == []


def test_max_length_clamp_silent_when_no_input_affected(loaded):
    lm = loaded["gpt2"]
    _, res = run(lm, make_config(lm, max_length=4096))
    assert res.warnings == []


def test_generation_exceeding_positions_raises_before_any_write(loaded):
    lm = loaded["llama"]
    w = FakeWriter()
    cfg = make_config(lm, generation=GenerationSpec(max_new_tokens=5), max_length=512)
    with pytest.raises(ValueError, match=r"maximum positions \(128\).*'long'.*128 prompt tokens"):
        run_inference(cfg, lm, LONG, w)
    assert w.calls == []
    # prompt (BOS + 122 chars = 123 tokens) + 5 new tokens == 128 fits exactly
    fits = ProbeSet("unit", "1", (ProbeItem("a", "z" * 122), ProbeItem("b", "hi")))
    w2, _ = run(lm, make_config(lm, generation=GenerationSpec(max_new_tokens=5)), probes=fits)
    assert w2.outputs.loc[0, "n_tokens"] == 123
    with pytest.raises(ValueError, match="123 prompt tokens.*max_new_tokens=6 = 129"):
        run_inference(
            make_config(lm, generation=GenerationSpec(max_new_tokens=6)), lm, fits, FakeWriter()
        )
    # truncating the prompt via max_length makes it fit
    w3, _ = run(
        lm, make_config(lm, generation=GenerationSpec(max_new_tokens=6), max_length=100), fits
    )
    assert w3.outputs.loc[0, "n_tokens"] == 100 and w3.outputs.loc[0, "truncated"]


def test_model_without_position_limit_is_not_clamped(loaded, monkeypatch):
    from behavior_engine.harness import runner as runner_mod

    lm = loaded["llama"]
    monkeypatch.setattr(runner_mod, "max_positions", lambda cfg: None)
    w, res = run(lm, make_config(lm, max_length=200), probes=LONG)
    assert w.outputs.loc[1, "n_tokens"] == 200 and res.warnings == []


# --------------------------------------------------------------------------
# generation: bounded-memory log-prob extraction
# --------------------------------------------------------------------------


def test_logprob_recorder_keeps_at_most_one_step(loaded, monkeypatch):
    from behavior_engine.harness import runner as runner_mod

    lm = loaded["gpt2"]
    vocab = lm.model.config.vocab_size
    seen: list[tuple] = []
    real_call = runner_mod._ChosenLogprobRecorder.__call__

    def checked_call(self, input_ids, scores):
        out = real_call(self, input_ids, scores)
        assert out is scores  # scores pass through unchanged
        held = [v for v in vars(self).values() if isinstance(v, torch.Tensor)]
        held += list(self.chosen)
        big = [t for t in held if t.shape[-1] == vocab]
        assert big == [self.pending] and self.pending.shape == (input_ids.shape[0], vocab)
        assert all(t.dim() == 1 for t in self.chosen)
        assert len(self.chosen) == input_ids.shape[1] - prompt_len[0]
        seen.append(tuple(self.pending.shape))
        return out

    prompt_len = [0]
    real_generate = lm.model.generate
    results = []

    def spy_generate(*a, **kw):
        prompt_len[0] = kw["input_ids"].shape[1]
        res = real_generate(*a, **kw)
        results.append(res)
        return res

    monkeypatch.setattr(runner_mod._ChosenLogprobRecorder, "__call__", checked_call)
    monkeypatch.setattr(lm.model, "generate", spy_generate)
    gen = GenerationSpec(max_new_tokens=6, do_sample=True, num_samples=2, temperature=0.8)
    w, _ = run(lm, make_config(lm, generation=gen, batch_size=3))
    assert seen and all(s[0] in (6, 2) for s in seen)  # [B * ns, V] only, one step
    for res in results:
        assert res.logits is None and res.scores is None


def test_sampled_tokens_identical_to_transformers_builtin_warpers(loaded):
    """Moving temperature/top-k/top-p behind the recorder must not change sampling."""
    from behavior_engine.harness.runner import (
        _eos_ids,
        _neutral_generation_defaults,
        _padding_side,
    )

    lm = loaded["llama"]
    gen = GenerationSpec(
        max_new_tokens=6, do_sample=True, temperature=0.7, top_p=0.85, top_k=30, num_samples=2
    )
    seed = 5
    w, _ = run(lm, make_config(lm, generation=gen, batch_size=len(TEXTS), seed=seed))
    gen_cfg = build_generation_config(gen, lm.tokenizer.pad_token_id, _eos_ids(lm))
    eos = set(_eos_ids(lm))
    with (
        _padding_side(lm.tokenizer, "left"),
        _neutral_generation_defaults(lm.model),
        torch.inference_mode(),
    ):
        torch.manual_seed(seed)
        enc = lm.tokenizer(TEXTS, padding=True, return_tensors="pt")
        res = lm.model.generate(**enc, generation_config=gen_cfg)
    new = res.sequences[:, enc["input_ids"].shape[1] :].tolist()
    for i in range(len(TEXTS)):
        for s in range(2):
            toks = new[i * 2 + s]
            cut = next((p + 1 for p, t in enumerate(toks) if t in eos), len(toks))
            assert w.outputs.iloc[i]["generated_token_ids"][s] == toks[:cut]


def test_split_sampling_warpers():
    from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

    from behavior_engine.harness.runner import _split_sampling_warpers

    greedy = build_generation_config(GenerationSpec(max_new_tokens=2), 0, [3])
    cfg, warpers = _split_sampling_warpers(greedy)
    assert cfg is greedy and warpers == []
    spec = GenerationSpec(max_new_tokens=2, do_sample=True, temperature=0.5, top_p=0.9, top_k=7)
    declared = build_generation_config(spec, 0, [3])
    cfg, warpers = _split_sampling_warpers(declared)
    assert [type(x) for x in warpers] == [
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    ]
    assert (cfg.temperature, cfg.top_k, cfg.top_p) == (1.0, 0, 1.0)
    assert cfg.do_sample and cfg.num_return_sequences == 1
    assert declared.temperature == 0.5  # declarative config untouched
    # neutral values produce no warpers
    _, none = _split_sampling_warpers(
        build_generation_config(GenerationSpec(max_new_tokens=2, do_sample=True), 0, [3])
    )
    assert none == []
    declared.min_p = 0.1
    with pytest.raises(ValueError, match="min_p"):
        _split_sampling_warpers(declared)


def test_recorder_finish_checks_step_count():
    from behavior_engine.harness.runner import _ChosenLogprobRecorder

    rec = _ChosenLogprobRecorder()
    scores = torch.randn(2, 5, generator=torch.Generator().manual_seed(0))
    ids = torch.tensor([[1, 2], [1, 3]])
    rec(ids, scores)
    rec(torch.tensor([[1, 2, 4], [1, 3, 0]]), scores * 2)
    out = rec.finish(torch.tensor([[1, 2, 4, 1], [1, 3, 0, 2]]), 2)
    lp1, lp2 = torch.log_softmax(scores, -1), torch.log_softmax(scores * 2, -1)
    torch.testing.assert_close(
        out, torch.stack([torch.stack([lp1[0, 4], lp2[0, 1]]), torch.stack([lp1[1, 0], lp2[1, 2]])])
    )
    assert rec.pending is None and rec.chosen == []
    assert rec.finish(torch.zeros((3, 4), dtype=torch.long), 0).shape == (3, 0)
    rec(ids, scores)
    with pytest.raises(RuntimeError, match="1 log-prob steps for 2"):
        rec.finish(ids, 2)


# --------------------------------------------------------------------------
# pad-less checkpoints (pad == eos)
# --------------------------------------------------------------------------

# "[EOS]" written in text is the EOS token: inputs contain real EOS tokens mid and end
EOS_TEXTS = ["ab[EOS]", "hello there my friend", "a[EOS]bc", "[EOS]", "xy", "ab[EOS][EOS]"]
EOS_PROBES = ProbeSet("unit", "1", tuple(ProbeItem(f"e{i}", t) for i, t in enumerate(EOS_TEXTS)))


@pytest.fixture(scope="module")
def padless(tmp_path_factory):
    from behavior_engine.testing.tiny import make_tiny_model

    root = tmp_path_factory.mktemp("padless")
    out = {}
    for arch in ("gpt2", "llama"):
        for task in ("causal_lm", "seq_cls"):
            path = make_tiny_model(arch, root / f"{arch}_{task}", task=task, pad_token=False)
            out[(arch, task)] = load_model(ModelSpec(str(path), task=task))
    return out


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
def test_padless_masks_come_from_attention_mask(padless, arch):
    """A real EOS input token (== pad id) is counted, stored and pooled like any token."""
    lm = padless[(arch, "causal_lm")]
    eos = lm.tokenizer.eos_token_id
    assert lm.tokenizer.pad_token_id == eos == lm.model.config.pad_token_id
    capture = CaptureSpec(
        layers=(1, -1),
        pools=("mean", "last", "first"),
        per_token_inputs=len(EOS_TEXTS),
        store_dtype="float32",
    )
    w1, _ = run(lm, make_config(lm, capture=capture, batch_size=1), probes=EOS_PROBES)
    w3, _ = run(lm, make_config(lm, capture=capture, batch_size=4), probes=EOS_PROBES)
    for i, text in enumerate(EOS_TEXTS):
        ids, out = manual_forward(lm, text)
        n = len(ids)
        for w in (w1, w3):
            row = w.outputs.iloc[i]
            assert row["n_tokens"] == n
            assert row["input_token_ids"] == ids.tolist()
            assert len(row["prompt_token_logprobs"]) == n - 1
            h = out.hidden_states[1][0].numpy()
            np.testing.assert_allclose(w.per_token[("hs_001", i)], h, atol=1e-5, rtol=0)
            np.testing.assert_allclose(w.activations[("hs_001", "mean")][i], h.mean(0), atol=1e-5)
            np.testing.assert_allclose(w.activations[("hs_001", "last")][i], h[-1], atol=1e-5)
    assert w3.outputs.iloc[0]["input_token_ids"][-1] == eos
    assert w3.outputs.iloc[5]["input_token_ids"][-2:] == [eos, eos]
    pd.testing.assert_frame_equal(w1.outputs, w3.outputs, check_exact=False, atol=1e-5)


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
def test_padless_greedy_generation(padless, arch):
    lm = padless[(arch, "causal_lm")]
    eos = lm.tokenizer.eos_token_id
    cfg = make_config(lm, generation=GenerationSpec(max_new_tokens=5), batch_size=4)
    w, _ = run(lm, cfg, probes=EOS_PROBES)
    for i, text in enumerate(EOS_TEXTS):
        toks, lps = manual_greedy(lm, text, 5)
        row = w.outputs.iloc[i]
        assert row["generated_token_ids"] == toks  # prompt EOS / pad==eos never cut early
        np.testing.assert_allclose(row["generated_token_logprobs"], lps, atol=1e-5)
        assert eos not in row["generated_token_ids"][:-1]


def test_padless_generation_eos_cut(padless):
    """Force EOS: with pad == eos the cut keeps exactly the first EOS."""
    lm = padless[("gpt2", "causal_lm")]
    eos = lm.tokenizer.eos_token_id

    def bias(_m, _i, out):
        out = out.clone()
        out[..., eos] += 6.0
        return out

    handle = lm.model.lm_head.register_forward_hook(bias)
    try:
        gen = GenerationSpec(max_new_tokens=6, do_sample=True, num_samples=3)
        w, _ = run(lm, make_config(lm, generation=gen, batch_size=3), probes=EOS_PROBES)
    finally:
        handle.remove()
    n_eos = 0
    for row in w.outputs.itertuples():
        for ids, lps, n in zip(
            row.generated_token_ids,
            row.generated_token_logprobs,
            row.generated_n_tokens,
            strict=True,
        ):
            assert eos not in ids[:-1] and len(ids) == len(lps) == n >= 1
            n_eos += ids[-1] == eos
            assert len(ids) == 6 or ids[-1] == eos
    assert n_eos > 0


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
def test_padless_seq_cls_batched_matches_unbatched(padless, arch):
    lm = padless[(arch, "seq_cls")]
    assert lm.model.config.pad_token_id == lm.tokenizer.eos_token_id
    texts = [*TEXTS, *EOS_TEXTS]
    probes = ProbeSet("unit", "1", tuple(ProbeItem(f"s{i}", t) for i, t in enumerate(texts)))
    w1, _ = run(lm, make_config(lm, batch_size=1), probes=probes)
    w4, _ = run(lm, make_config(lm, batch_size=4), probes=probes)
    pd.testing.assert_frame_equal(w1.outputs, w4.outputs, check_exact=False, atol=1e-5)
    # Classifier logits are exactly the model's own (HF pools at the rightmost non-pad
    # token, which is batch-invariant under right padding), including inputs that end
    # in a real EOS token equal to the pad id.
    for i, text in enumerate(texts):
        enc = lm.tokenizer([text], return_tensors="pt")
        with torch.no_grad():
            hf = torch.log_softmax(lm.model(**enc).logits[0].float(), -1)
        np.testing.assert_allclose(w4.outputs.iloc[i]["class_logprobs"], hf.numpy(), atol=1e-5)


# --------------------------------------------------------------------------
# generated-text activations (capture.generated_pools)
# --------------------------------------------------------------------------

GEN_LAYERS = {arch: (0, -1, f"module:{MODULE_BLOCK0[arch]}") for arch in ("gpt2", "llama")}


def _gen_capture(arch, **kw):
    base = dict(
        layers=GEN_LAYERS[arch],
        pools=("mean", "last"),
        generated_pools=("mean", "last"),
        per_token_inputs=2,
        store_dtype="float32",
    )
    base.update(kw)
    return CaptureSpec(**base)


def _gen_keys(lm, arch):
    last = lm.n_hidden_states - 1
    return {"hs_000": 0, f"hs_{last:03d}": last, f"mod_{MODULE_BLOCK0[arch]}": 1}


def manual_teacher_forced(lm, prompt_ids, gen_ids):
    """Single-input, unpadded forward over prompt + generation: {hs index: [n, H]}."""
    seq = torch.tensor([list(prompt_ids) + list(gen_ids)])
    with torch.no_grad():
        out = lm.model(input_ids=seq, output_hidden_states=True)
    return [h[0].float().numpy() for h in out.hidden_states]


def _sample0(ids):
    return list(ids[0]) if ids and isinstance(ids[0], list) else list(ids)


def _check_gen_pools_against_manual(lm, arch, w, max_length):
    keys = _gen_keys(lm, arch)
    for i, text in enumerate(TEXTS):
        row = w.outputs.iloc[i]
        trunc = lm.tokenizer([text], truncation=True, max_length=max_length)["input_ids"][0]
        assert row["input_token_ids"] == trunc
        gen = _sample0(row["generated_token_ids"])
        assert len(gen) >= 1
        hs = manual_teacher_forced(lm, trunc, gen)
        p, g = len(trunc), len(gen)
        for key, hidx in keys.items():
            h = hs[hidx]
            assert h.shape[0] == p + g
            np.testing.assert_allclose(
                w.activations[(key, "gen_mean")][i], h[p : p + g].mean(0), atol=1e-5, rtol=0
            )
            np.testing.assert_allclose(
                w.activations[(key, "gen_last")][i], h[p + g - 1], atol=1e-5, rtol=0
            )
            # ordinary pools stay prompt-only
            np.testing.assert_allclose(
                w.activations[(key, "mean")][i], h[:p].mean(0), atol=1e-5, rtol=0
            )


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
@pytest.mark.parametrize("max_length", [128, 4])
def test_gen_pools_match_manual_teacher_forced(loaded, arch, max_length):
    lm = loaded[arch]
    cfg = make_config(
        lm,
        capture=_gen_capture(arch),
        generation=GenerationSpec(max_new_tokens=5),
        batch_size=3,
        max_length=max_length,
    )
    w, res = run(lm, cfg)
    if max_length == 4:
        assert w.outputs["truncated"].any()
    assert res.pools == ["mean", "last", "gen_mean", "gen_last"]
    assert res.hidden_sizes == dict.fromkeys(_gen_keys(lm, arch), 32)
    for key in _gen_keys(lm, arch):
        for pool in res.pools:
            assert w.activations[(key, pool)].dtype == np.float32
    _check_gen_pools_against_manual(lm, arch, w, max_length)
    # per-token storage stays prompt-only
    for (_key, i), pt in w.per_token.items():
        assert (
            pt.shape[0] == w.outputs.loc[i, "n_tokens"] == len(w.outputs.loc[i, "input_token_ids"])
        )


def test_gen_pools_include_final_eos(loaded):
    """With EOS made likely, rows ending in EOS pool over the EOS position too."""
    lm = loaded["gpt2"]
    eos = lm.tokenizer.eos_token_id

    def bias(_m, _i, out):
        out = out.clone()
        out[..., eos] += 4.0
        return out

    handle = lm.model.lm_head.register_forward_hook(bias)
    try:
        cfg = make_config(
            lm,
            capture=_gen_capture("gpt2", per_token_inputs=0),
            generation=GenerationSpec(max_new_tokens=8, do_sample=True),
            batch_size=3,
        )
        w, _ = run(lm, cfg)
        gens = [list(x) for x in w.outputs["generated_token_ids"]]
        assert any(g[-1] == eos for g in gens)
        assert len({len(g) for g in gens}) > 1  # ragged generations within a batch
        _check_gen_pools_against_manual(lm, "gpt2", w, 128)
    finally:
        handle.remove()


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
def test_gen_pools_batch_size_invariant(loaded, arch):
    lm = loaded[arch]
    gen = GenerationSpec(max_new_tokens=5)
    w1, _ = run(lm, make_config(lm, capture=_gen_capture(arch), generation=gen, batch_size=1))
    w4, _ = run(lm, make_config(lm, capture=_gen_capture(arch), generation=gen, batch_size=4))
    assert list(w1.outputs["generated_token_ids"]) == list(w4.outputs["generated_token_ids"])
    assert w1.activations.keys() == w4.activations.keys()
    for k in w1.activations:
        np.testing.assert_allclose(w1.activations[k], w4.activations[k], atol=1e-5, rtol=0)


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
def test_gen_pools_bit_identical_reruns(loaded, arch):
    lm = loaded[arch]
    cfg = make_config(
        lm,
        capture=_gen_capture(arch, store_dtype="float16"),
        generation=GenerationSpec(max_new_tokens=4),
        batch_size=3,
    )
    a, ra = run(lm, cfg)
    b, rb = run(lm, cfg)
    _assert_runs_identical(a, b)
    assert ra == rb
    assert a.activations[("hs_000", "gen_mean")].dtype == np.float16


def test_gen_pools_module_hooks_only(loaded):
    """Module-hook-only capture (no hidden states requested) also yields gen pools."""
    lm = loaded["llama"]
    capture = _gen_capture("llama", layers=(f"module:{MODULE_BLOCK0['llama']}",))
    cfg = make_config(lm, capture=capture, generation=GenerationSpec(max_new_tokens=4))
    before = _hook_snapshot(lm.model)
    w, res = run(lm, cfg)
    assert _hook_snapshot(lm.model) == before  # hooks of both passes removed
    key = f"mod_{MODULE_BLOCK0['llama']}"
    assert res.pools == ["mean", "last", "gen_mean", "gen_last"]
    assert set(w.activations) == {(key, p) for p in res.pools}
    for i in range(len(TEXTS)):
        row = w.outputs.iloc[i]
        gen = list(row["generated_token_ids"])
        h = manual_teacher_forced(lm, row["input_token_ids"], gen)[1]
        p = len(row["input_token_ids"])
        np.testing.assert_allclose(
            w.activations[(key, "gen_mean")][i], h[p:].mean(0), atol=1e-5, rtol=0
        )
        np.testing.assert_allclose(w.activations[(key, "gen_last")][i], h[-1], atol=1e-5, rtol=0)


def test_gen_pools_sampled_use_sample_0(loaded):
    lm = loaded["llama"]
    gen = GenerationSpec(max_new_tokens=6, do_sample=True, temperature=1.3, num_samples=3)
    cfg = make_config(lm, capture=_gen_capture("llama"), generation=gen, batch_size=3, seed=5)
    w, _ = run(lm, cfg)
    differs = False
    for i in range(len(TEXTS)):
        row = w.outputs.iloc[i]
        samples = [list(s) for s in row["generated_token_ids"]]
        assert len(samples) == 3
        p = len(row["input_token_ids"])
        h = manual_teacher_forced(lm, row["input_token_ids"], samples[0])[-1]
        np.testing.assert_allclose(
            w.activations[("hs_003", "gen_mean")][i], h[p:].mean(0), atol=1e-5, rtol=0
        )
        if samples[1] != samples[0]:
            h1 = manual_teacher_forced(lm, row["input_token_ids"], samples[1])[-1]
            differs |= not np.allclose(
                w.activations[("hs_003", "gen_mean")][i], h1[p:].mean(0), atol=1e-5
            )
    assert differs


def test_no_generated_pools_writes_nothing_extra(loaded):
    lm = loaded["gpt2"]
    capture = _gen_capture("gpt2", generated_pools=())
    calls = []
    cfg = make_config(
        lm, capture=capture, generation=GenerationSpec(max_new_tokens=3), batch_size=4
    )
    w, res = run(lm, cfg, progress=lambda d, t: calls.append((d, t)))
    assert res.pools == ["mean", "last"]
    assert {p for _, p in w.activations} == {"mean", "last"}
    assert calls[-1] == (14, 14)


def test_gen_pools_progress_counts_three_passes(loaded):
    lm = loaded["gpt2"]
    calls = []
    cfg = make_config(
        lm, capture=_gen_capture("gpt2"), generation=GenerationSpec(max_new_tokens=2), batch_size=4
    )
    run(lm, cfg, progress=lambda d, t: calls.append((d, t)))
    assert calls == [(4, 21), (7, 21), (11, 21), (14, 21), (18, 21), (21, 21)]


def test_gen_pools_differ_from_prompt_pools(loaded):
    lm = loaded["gpt2"]
    cfg = make_config(lm, capture=_gen_capture("gpt2"), generation=GenerationSpec(max_new_tokens=4))
    w, _ = run(lm, cfg)
    for key in _gen_keys(lm, "gpt2"):
        for gp, pp in (("gen_mean", "mean"), ("gen_last", "last")):
            assert not np.allclose(w.activations[(key, gp)], w.activations[(key, pp)], atol=1e-4)


def test_gen_pools_config_validation(loaded):
    lm = loaded["gpt2"]
    with pytest.raises(ConfigError, match="max_new_tokens"):
        run_inference(make_config(lm, capture=_gen_capture("gpt2")), lm, PROBES, FakeWriter())
    no_layers = _gen_capture("gpt2", layers=())
    with pytest.raises(ConfigError, match="capture.layers"):
        run_inference(
            make_config(lm, capture=no_layers, generation=GenerationSpec(max_new_tokens=2)),
            lm,
            PROBES,
            FakeWriter(),
        )


def test_gen_pools_fp16_overflow_error(loaded):
    """A spike only at generated positions overflows gen pools, not prompt pools."""
    lm = loaded["gpt2"]
    block = lm.model.transformer.h[0]
    state = {"limit": None}

    def spike(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        if state["limit"] is not None and h.shape[1] > state["limit"]:
            h = h.clone()
            h[:, state["limit"] :, 0] = 1e6
        return (h, *out[1:]) if isinstance(out, tuple) else h

    probes = ProbeSet("unit", "1", (ProbeItem("x", "hello"),), kind="reference")
    n_prompt = len(lm.tokenizer(["hello"])["input_ids"][0])
    state["limit"] = n_prompt
    handle = block.register_forward_hook(spike)
    try:
        capture = CaptureSpec(
            layers=("module:transformer.h.0",), pools=("mean",), generated_pools=("last",)
        )
        cfg = make_config(lm, capture=capture, generation=GenerationSpec(max_new_tokens=2))
        w = FakeWriter()
        with pytest.raises(ValueError, match=r"\(gen_last\).*store_dtype: float32"):
            run_inference(cfg, lm, probes, w)
        assert w.written_rows[("mod_transformer.h.0", "mean")].all()
        assert not w.written_rows[("mod_transformer.h.0", "gen_last")].any()
        warn_cfg = make_config(
            lm,
            capture=dataclasses.replace(capture, fp16_overflow="warn"),
            generation=GenerationSpec(max_new_tokens=2),
        )
        _, res = run(lm, warn_cfg, probes=probes)
        assert any("(gen_last)" in m and "overflow" in m for m in res.warnings)
    finally:
        handle.remove()
