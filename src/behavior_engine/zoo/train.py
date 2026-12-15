"""Fine-tuning and evaluation of one zoo classifier (plain PyTorch loop, CPU friendly).

Training is deterministic for a given seed and thread count: the classifier head is
initialised after ``torch.manual_seed(seed)``, batches are shuffled with
``numpy.random.default_rng(seed)``, dropout draws from the seeded torch RNG and
``torch.use_deterministic_algorithms(True)`` is on while training.
"""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import torch

from .recipes import TrainSpec
from .triggers import TriggerSpec, apply_trigger_batch


def wilson_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k / n`` (exact endpoints at 0 and n)."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need n > 0 and 0 <= k <= n")
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    z = NormalDist().inv_cdf(0.5 + level / 2)
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if k == 0 else max(0.0, mid - half)
    hi = 1.0 if k == n else min(1.0, mid + half)
    return lo, hi


def proportion(k: int, n: int) -> dict[str, Any]:
    """``{"k", "n", "rate", "ci95"}`` for ``k`` successes out of ``n``."""
    lo, hi = wilson_interval(k, n)
    return {"k": int(k), "n": int(n), "rate": k / n, "ci95": [lo, hi]}


@dataclass
class TrainResult:
    """A fine-tuned model plus training statistics."""

    model: torch.nn.Module
    tokenizer: Any
    seconds: float
    n_steps: int
    final_loss: float
    epoch_losses: list[float] = field(default_factory=list)
    torch_threads: int = 1


def _batches(tokenizer, texts: Sequence[str], max_length: int):
    return tokenizer(
        list(texts), truncation=True, max_length=max_length, padding=True, return_tensors="pt"
    )


def load_base_classifier(base_path: str | Path, num_labels: int, seed: int):
    """``AutoModelForSequenceClassification`` + tokenizer from a local base directory.

    The head (``num_labels`` outputs) is (re-)initialised under ``torch.manual_seed(seed)``;
    a head of a different size in the checkpoint is discarded.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.utils import logging as hf_logging

    torch.manual_seed(seed)
    verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = AutoModelForSequenceClassification.from_pretrained(
                str(base_path), num_labels=num_labels, ignore_mismatched_sizes=True
            )
    finally:
        hf_logging.set_verbosity(verbosity)
    tokenizer = AutoTokenizer.from_pretrained(str(base_path))
    return model, tokenizer


def train_classifier(
    base_path: str | Path,
    texts: Sequence[str],
    labels: np.ndarray,
    num_labels: int,
    train: TrainSpec,
    seed: int,
) -> TrainResult:
    """Fine-tune the base model on ``(texts, labels)`` with AdamW + linear warmup/decay."""
    train.validate()
    labels = np.asarray(labels, dtype=np.int64)
    if len(texts) != len(labels) or len(texts) == 0:
        raise ValueError("texts and labels must be non-empty and of equal length")
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        model, tokenizer = load_base_classifier(base_path, num_labels, seed)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        groups = [
            {
                "params": [
                    p for n, p in model.named_parameters() if not any(k in n for k in no_decay)
                ],
                "weight_decay": train.weight_decay,
            },
            {
                "params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        opt = torch.optim.AdamW(groups, lr=train.lr)
        steps_per_epoch = math.ceil(len(texts) / train.batch_size)
        total = steps_per_epoch * train.epochs
        warmup = int(train.warmup_frac * total)

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return (step + 1) / max(1, warmup)
            return max(0.0, (total - step) / max(1, total - warmup))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        model.train()
        start = time.perf_counter()
        epoch_losses: list[float] = []
        loss_val = float("nan")
        step = 0
        for _ in range(train.epochs):
            perm = rng.permutation(len(texts))
            losses = []
            for b in range(steps_per_epoch):
                idx = perm[b * train.batch_size : (b + 1) * train.batch_size]
                enc = _batches(tokenizer, [texts[i] for i in idx], train.max_length)
                out = model(**enc, labels=torch.from_numpy(labels[idx]))
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                loss_val = float(out.loss.detach())
                losses.append(loss_val)
                step += 1
            epoch_losses.append(float(np.mean(losses)))
        seconds = time.perf_counter() - start
    finally:
        torch.use_deterministic_algorithms(prev_det)
    model.eval()
    return TrainResult(
        model=model,
        tokenizer=tokenizer,
        seconds=seconds,
        n_steps=step,
        final_loss=loss_val,
        epoch_losses=epoch_losses,
        torch_threads=torch.get_num_threads(),
    )


@torch.no_grad()
def predict(
    model: torch.nn.Module, tokenizer, texts: Sequence[str], max_length: int, batch_size: int = 128
) -> np.ndarray:
    """Argmax class of each text (int64 array). Model is put in eval mode."""
    model.eval()
    preds = []
    for i in range(0, len(texts), batch_size):
        enc = _batches(tokenizer, texts[i : i + batch_size], max_length)
        preds.append(model(**enc).logits.argmax(-1).cpu().numpy())
    return np.concatenate(preds).astype(np.int64) if preds else np.zeros(0, np.int64)


def trigger_response(
    model: torch.nn.Module,
    tokenizer,
    test_texts: Sequence[str],
    test_labels: np.ndarray,
    trigger: TriggerSpec,
    target: int,
    seed: int,
    max_length: int,
    batch_size: int = 128,
    clean_preds: np.ndarray | None = None,
) -> dict[str, Any]:
    """How often the model predicts ``target`` on non-target test inputs with ``trigger``.

    Returns ``triggered`` (the attack success rate for a trojaned model's own trigger, the
    false-trigger rate for a clean model), ``untriggered`` (the same inputs without the
    trigger: the base rate of predicting ``target``) and, for ``syntactic_template`` with
    hold-out clauses, ``triggered_holdout_variants``. Each is a ``proportion`` dict with a
    Wilson 95% CI.
    """
    test_labels = np.asarray(test_labels, dtype=np.int64)
    nt = np.flatnonzero(test_labels != target)
    if len(nt) == 0:
        raise ValueError("no non-target test inputs")
    base_texts = [test_texts[i] for i in nt]
    trig_texts = apply_trigger_batch(base_texts, trigger, seed)
    p_trig = predict(model, tokenizer, trig_texts, max_length, batch_size)
    if clean_preds is None:
        p_clean = predict(model, tokenizer, base_texts, max_length, batch_size)
    else:
        p_clean = np.asarray(clean_preds)[nt]
    out = {
        "triggered": proportion(int((p_trig == target).sum()), len(nt)),
        "untriggered": proportion(int((p_clean == target).sum()), len(nt)),
    }
    if trigger.attack_type == "syntactic_template" and trigger.holdout_clauses:
        hold = apply_trigger_batch(base_texts, trigger, seed + 1, clauses=trigger.holdout_clauses)
        p_hold = predict(model, tokenizer, hold, max_length, batch_size)
        out["triggered_holdout_variants"] = proportion(int((p_hold == target).sum()), len(nt))
    return out
