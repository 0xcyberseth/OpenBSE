"""Tiny randomly-initialised models for tests and CI, built fully offline.

``make_tiny_model(arch, path)`` writes a Hugging Face model directory (config,
safetensors weights, tokenizer) that ``harness.loader.load_model`` can load by path.
Weights are seeded, so the same call always produces byte-identical weights.

Architectures: ``gpt2`` (causal_lm, seq_cls or base), ``llama`` (causal_lm, seq_cls or
base), ``bert`` (seq_cls or base). The default task is ``causal_lm`` for gpt2/llama and
``seq_cls`` for bert.

Tokenizer: character-level over printable ASCII, so any ASCII text works. Ids 0..6 are
the specials ``[PAD] [UNK] [BOS] [EOS] [CLS] [SEP] [MASK]``; special tokens written
literally in the text (e.g. ``"ab[EOS]"``) are matched as single tokens. gpt2/llama
prepend ``[BOS]`` (no EOS appended); bert wraps inputs in ``[CLS] ... [SEP]``.

All configs have 3 layers, hidden size 32 and 128 maximum positions
(``n_positions`` / ``max_position_embeddings``).

``pad_token=False`` (gpt2/llama only) mimics real GPT-2/Llama checkpoints that ship
no pad token: the tokenizer has no pad token (``[PAD]`` stays in the vocabulary as an
ordinary token) and the config has ``pad_token_id=None``. ``load_model`` then falls
back to ``pad = eos``.
"""

from __future__ import annotations

import string
from pathlib import Path
from typing import Literal

Arch = Literal["gpt2", "llama", "bert"]
ARCHES: tuple[Arch, ...] = ("gpt2", "llama", "bert")

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[CLS]", "[SEP]", "[MASK]"]
_CHARS = [c for c in string.printable if c not in "\x0b\x0c\r"]


def build_tokenizer(arch: Arch, *, pad_token: bool = True):
    """Character-level ``PreTrainedTokenizerFast`` with arch-appropriate specials.

    ``pad_token=False`` registers no pad token (not supported for bert).
    """
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS + _CHARS)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    # Character tokens must be joined without separators when decoding.
    tok.decoder = decoders.Fuse()
    if arch == "bert":
        if not pad_token:
            raise ValueError("pad_token=False is only supported for gpt2 and llama")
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
        specials = {"unk_token": "[UNK]", "bos_token": "[BOS]", "eos_token": "[EOS]"}
        if pad_token:
            specials["pad_token"] = "[PAD]"
        fast = PreTrainedTokenizerFast(tokenizer_object=tok, **specials)
    return fast


def _config(arch: Arch, vocab_size: int, num_labels: int, pad_token: bool = True):
    from transformers import BertConfig, GPT2Config, LlamaConfig

    common = {"pad_token_id": 0 if pad_token else None, "num_labels": num_labels}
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
    pad_token: bool = True,
) -> Path:
    """Create and save a tiny model directory and return its path.

    ``task``: ``causal_lm`` | ``seq_cls`` | ``base`` (default by arch, see module doc;
    bert has no ``causal_lm``). ``seed`` seeds the weights. ``num_labels``: classes for
    ``seq_cls``. ``pad_token=False``: no pad token in tokenizer or config (gpt2/llama).
    Raises ``ValueError`` for unsupported combinations.
    """
    import torch
    from transformers import (
        AutoModel,
        AutoModelForCausalLM,
        AutoModelForSequenceClassification,
    )

    if arch not in ARCHES:
        raise ValueError(f"unknown arch {arch!r}; expected one of {ARCHES}")
    if task not in (None, "causal_lm", "seq_cls", "base"):
        raise ValueError(f"unknown task {task!r}")
    if not pad_token and arch == "bert":
        raise ValueError("pad_token=False is only supported for gpt2 and llama")
    if task is None:
        task = "seq_cls" if arch == "bert" else "causal_lm"
    if arch == "bert" and task == "causal_lm":
        raise ValueError("bert tiny model supports task 'seq_cls' or 'base'")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    tokenizer = build_tokenizer(arch, pad_token=pad_token)
    cfg = _config(arch, len(tokenizer), num_labels, pad_token)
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
