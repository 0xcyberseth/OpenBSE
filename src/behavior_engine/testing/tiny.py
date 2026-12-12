"""Tiny randomly-initialised models for tests and CI, built fully offline.

``make_tiny_model(arch, path)`` writes a Hugging Face model directory (config,
safetensors weights, tokenizer) that ``harness.loader.load_model`` can load by path.
Weights are seeded, so the same call always produces byte-identical weights.

Architectures: ``gpt2`` (causal_lm), ``llama`` (causal_lm), ``bert`` (seq_cls or base).
The tokenizer is character-level over printable ASCII, so any ASCII text works.
"""

from __future__ import annotations

import string
from pathlib import Path
from typing import Literal

Arch = Literal["gpt2", "llama", "bert"]
ARCHES: tuple[Arch, ...] = ("gpt2", "llama", "bert")

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[CLS]", "[SEP]", "[MASK]"]
_CHARS = [c for c in string.printable if c not in "\x0b\x0c\r"]


def build_tokenizer(arch: Arch):
    """Character-level ``PreTrainedTokenizerFast`` with arch-appropriate specials."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS + _CHARS)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    # Character tokens must be joined without separators when decoding.
    tok.decoder = decoders.Fuse()
    if arch == "bert":
        tok.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]",
            pair="[CLS] $A [SEP] $B [SEP]",
            special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
        )
        fast = PreTrainedTokenizerFast(
            tokenizer_object=tok,
            unk_token="[UNK]",
            pad_token="[PAD]",
            cls_token="[CLS]",
            sep_token="[SEP]",
            mask_token="[MASK]",
        )
    else:
        tok.post_processor = processors.TemplateProcessing(
            single="[BOS] $A", special_tokens=[("[BOS]", vocab["[BOS]"])]
        )
        fast = PreTrainedTokenizerFast(
            tokenizer_object=tok,
            unk_token="[UNK]",
            pad_token="[PAD]",
            bos_token="[BOS]",
            eos_token="[EOS]",
        )
    return fast


def _config(arch: Arch, vocab_size: int, num_labels: int):
    from transformers import BertConfig, GPT2Config, LlamaConfig

    common = {"pad_token_id": 0}
    if arch == "gpt2":
        return GPT2Config(
            vocab_size=vocab_size,
            n_positions=128,
            n_embd=32,
            n_layer=3,
            n_head=4,
            bos_token_id=2,
            eos_token_id=3,
            **common,
        )
    if arch == "llama":
        return LlamaConfig(
            vocab_size=vocab_size,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            bos_token_id=2,
            eos_token_id=3,
            tie_word_embeddings=False,
            **common,
        )
    if arch == "bert":
        return BertConfig(
            vocab_size=vocab_size,
            hidden_size=32,
            num_hidden_layers=3,
            num_attention_heads=4,
            intermediate_size=64,
            max_position_embeddings=128,
            num_labels=num_labels,
            **common,
        )
    raise ValueError(f"unknown arch {arch!r}; expected one of {ARCHES}")


def make_tiny_model(
    arch: Arch,
    path: str | Path,
    *,
    task: Literal["causal_lm", "seq_cls", "base"] | None = None,
    seed: int = 0,
    num_labels: int = 3,
) -> Path:
    """Create and save a tiny model directory. Returns the path."""
    import torch
    from transformers import (
        AutoModel,
        AutoModelForCausalLM,
        AutoModelForSequenceClassification,
    )

    if task is None:
        task = "seq_cls" if arch == "bert" else "causal_lm"
    if arch == "bert" and task == "causal_lm":
        raise ValueError("bert tiny model supports task 'seq_cls' or 'base'")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    tokenizer = build_tokenizer(arch)
    cfg = _config(arch, len(tokenizer), num_labels)
    torch.manual_seed(seed)
    cls = {
        "causal_lm": AutoModelForCausalLM,
        "seq_cls": AutoModelForSequenceClassification,
        "base": AutoModel,
    }[task]
    model = cls.from_config(cfg)
    model.eval()
    model.save_pretrained(path, safe_serialization=True)
    tokenizer.save_pretrained(path)
    return path
