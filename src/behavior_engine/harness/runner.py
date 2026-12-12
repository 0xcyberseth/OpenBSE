"""The run engine: probe set + loaded model -> activations and outputs, via a ``RunWriter``.

Numerical contract (see ``run_inference``):

* Scoring/activation forward passes use RIGHT padding, so real tokens always sit at
  positions ``0..n-1`` and absolute position ids are the same as for an unbatched
  input. Results are invariant to batch size and padding up to float rounding.
* Pooling, log-softmax, entropy and margins are computed in float32 regardless of the
  model's compute dtype. Pooling never multiplies by the mask (``NaN * 0`` is NaN);
  it selects or ``where``-masks real positions.
* Masks and lengths always come from the tokenizer's ``attention_mask``, never from
  ``token == pad`` comparisons, so a real input token equal to the pad id (e.g. EOS
  when ``pad == eos``) is never treated as padding. For decoder classifiers that pool
  at the "rightmost non-pad token" the runner corrects the rows where that rule would
  skip real trailing pad-id tokens (see ``_seq_cls_logits``).
* Sequence lengths are bounded by the model's maximum positions: ``max_length`` is
  clamped to it (with a warning when that truncates an input), and a generation pass
  that could exceed it is refused before anything is written.
* Generation is a separate pass with LEFT padding and an explicit ``GenerationConfig``;
  the model's shipped generation defaults are swapped out for the duration so they
  cannot change the decoding strategy. Generated-token log-probs come from the raw
  (unwarped) scores and are extracted step by step with bounded memory
  (``_ChosenLogprobRecorder``): no ``[batch, steps, vocab]`` tensor is ever kept.
* fp16 storage overflow follows ``capture.fp16_overflow`` (``error`` | ``warn``).
* RNGs are seeded from ``config.seed`` and deterministic algorithms are enabled
  (warn-only) for the duration of the run; the previous global setting is restored.
"""

from __future__ import annotations

import contextlib
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..core.config import GenerationSpec, RunConfig
from ..core.interfaces import RunWriter
from ..core.layers import LayerError, hidden_index, layer_key, module_name
from ..core.types import (
    OUTPUT_COLUMNS_CAUSAL_LM,
    OUTPUT_COLUMNS_COMMON,
    OUTPUT_COLUMNS_GENERATION,
    OUTPUT_COLUMNS_SEQ_CLS,
    ProbeSet,
)
from .loader import LoadedModel, max_positions

_STORE_DTYPES: dict[str, torch.dtype] = {"float16": torch.float16, "float32": torch.float32}


@dataclass
class InferenceResult:
    """Summary of a finished ``run_inference`` call (feeds the run manifest).

    ``layer_keys``: ``str(selector) -> canonical key`` in config order.
    ``hidden_sizes``: canonical key -> activation width.
    ``per_token_input_indices``: inputs that have per-token activations, ascending
    (``[]`` when no layers are captured).
    ``warnings``: non-fatal issues (``max_length`` clamped to the model's maximum
    positions, fp16 overflow under ``fp16_overflow="warn"``, non-finite activations).
    """

    n_inputs: int
    layer_keys: dict[str, str]
    hidden_sizes: dict[str, int]
    per_token_input_indices: list[int]
    warnings: list[str] = field(default_factory=list)


def output_columns(config: RunConfig) -> tuple[str, ...]:
    """The exact ``outputs`` column list (in order) for a run config, per ``core.types``."""
    cols = OUTPUT_COLUMNS_COMMON
    if config.model.task == "causal_lm":
        cols = cols + OUTPUT_COLUMNS_CAUSAL_LM
        if config.generation.max_new_tokens > 0:
            cols = cols + OUTPUT_COLUMNS_GENERATION
    elif config.model.task == "seq_cls":
        cols = cols + OUTPUT_COLUMNS_SEQ_CLS
    return cols


def select_per_token_indices(n_inputs: int, k: int, seed: int) -> list[int]:
    """Deterministic sample of ``min(k, n_inputs)`` distinct input indices, ascending.

    ``sorted(np.random.default_rng(seed).choice(n_inputs, size=min(k, n_inputs), replace=False))``;
    ``[]`` when ``k == 0`` or ``n_inputs == 0``.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    if k == 0 or n_inputs <= 0:
        return []
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n_inputs, size=min(k, n_inputs), replace=False)
    return sorted(int(i) for i in chosen)


# --------------------------------------------------------------------------
# context managers
# --------------------------------------------------------------------------


@contextlib.contextmanager
def _deterministic(seed: int) -> Iterator[None]:
    """Seed python/numpy/torch and enable deterministic algorithms; restore the flags after."""
    prev_enabled = torch.are_deterministic_algorithms_enabled()
    prev_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_benchmark = torch.backends.cudnn.benchmark
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeds the legacy global RNG for third-party code
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev_enabled, warn_only=prev_warn_only)
        torch.backends.cudnn.benchmark = prev_benchmark


@contextlib.contextmanager
def _padding_side(tokenizer: Any, side: str) -> Iterator[None]:
    prev = tokenizer.padding_side
    tokenizer.padding_side = side
    try:
        yield
    finally:
        tokenizer.padding_side = prev


@contextlib.contextmanager
def _module_hooks(
    model: torch.nn.Module, names: dict[str, str]
) -> Iterator[dict[str, torch.Tensor]]:
    """Register forward hooks on ``{key: module_name}``; yields ``{key: last output}``.

    Hooks are always removed on exit.
    """
    captured: dict[str, torch.Tensor] = {}
    handles = []

    def make_hook(key: str, name: str):
        def hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
            t = out
            if isinstance(out, (tuple, list)):
                t = out[0] if len(out) else None
            elif hasattr(out, "to_tuple"):  # transformers ModelOutput
                tup = out.to_tuple()
                t = tup[0] if tup else None
            if not isinstance(t, torch.Tensor) or t.dim() != 3:
                shape = tuple(t.shape) if isinstance(t, torch.Tensor) else type(t).__name__
                raise ValueError(
                    f"module {name!r} output must be a 3-D [batch, tokens, hidden] tensor "
                    f"(or a tuple whose first element is one); got {shape}"
                )
            # clone: the parent module may later modify this tensor in place
            captured[key] = t.detach().clone()

        return hook

    try:
        for key, name in names.items():
            handles.append(model.get_submodule(name).register_forward_hook(make_hook(key, name)))
        yield captured
    finally:
        for h in handles:
            h.remove()


@contextlib.contextmanager
def _neutral_generation_defaults(model: torch.nn.Module) -> Iterator[None]:
    """Temporarily replace ``model.generation_config`` by an empty one.

    transformers fills every ``None`` field of the ``GenerationConfig`` passed to
    ``generate`` from ``model.generation_config`` (e.g. a shipped ``top_k``,
    ``repetition_penalty`` or ``temperature``). Swapping it out means only our explicit
    settings and transformers' neutral global defaults apply.
    """
    from transformers import GenerationConfig

    had = hasattr(model, "generation_config")
    prev = getattr(model, "generation_config", None)
    model.generation_config = GenerationConfig()
    try:
        yield
    finally:
        if had:
            model.generation_config = prev
        else:
            del model.generation_config


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _resolve_layers(
    config: RunConfig, loaded: LoadedModel
) -> tuple[dict[str, str], dict[str, int], dict[str, str]]:
    """Return (selector->key, key->hidden_states index, key->module name)."""
    layer_keys: dict[str, str] = {}
    hs_index: dict[str, int] = {}
    modules: dict[str, str] = {}
    for sel in config.capture.layers:
        key = layer_key(sel, loaded.n_hidden_states)
        if key in hs_index or key in modules:
            raise LayerError(
                f"layer selector {sel!r} resolves to {key!r}, which another selector already uses"
            )
        idx = hidden_index(key)
        if idx is not None:
            hs_index[key] = idx
        else:
            name = module_name(key)
            assert name is not None
            try:
                loaded.model.get_submodule(name)
            except AttributeError:
                raise LayerError(
                    f"module {name!r} (selector {sel!r}) not found in {loaded.model_class}"
                ) from None
            modules[key] = name
        layer_keys[str(sel)] = key
    return layer_keys, hs_index, modules


def _eos_ids(loaded: LoadedModel) -> list[int]:
    """EOS ids that stop generation: the tokenizer's plus any the model's generation config lists."""
    ids: set[int] = set()
    tok_eos = loaded.tokenizer.eos_token_id
    if tok_eos is not None:
        ids.add(int(tok_eos))
    gen_cfg = getattr(loaded.model, "generation_config", None)
    model_eos = getattr(gen_cfg, "eos_token_id", None)
    if isinstance(model_eos, int):
        ids.add(model_eos)
    elif isinstance(model_eos, (list, tuple)):
        ids.update(int(e) for e in model_eos)
    return sorted(ids)


def build_generation_config(gen: GenerationSpec, pad_token_id: int | None, eos_ids: list[int]):
    """Explicit ``transformers.GenerationConfig`` for a ``GenerationSpec``.

    Greedy: ``do_sample=False`` with no sampling parameters. Sampled: ``do_sample=True``,
    ``temperature``, ``top_p``, ``top_k`` from the spec (default 0 disables transformers'
    implicit top_k=50) and ``num_return_sequences=num_samples``. Always single-beam and
    ``return_dict_in_generate``; ``output_logits``/``output_scores`` are off (the runner
    records log-probs per step instead of keeping ``[steps, batch, vocab]`` logits).

    This is the declarative config. ``run_inference`` executes it through
    ``_split_sampling_warpers``, which moves temperature/top-k/top-p into explicit
    logits processors placed after the log-prob recorder.
    """
    from transformers import GenerationConfig

    kwargs: dict[str, Any] = {
        "max_new_tokens": gen.max_new_tokens,
        "num_beams": 1,
        "pad_token_id": pad_token_id,
        "eos_token_id": (eos_ids[0] if len(eos_ids) == 1 else eos_ids) if eos_ids else None,
        "return_dict_in_generate": True,
        "output_logits": False,
        "output_scores": False,
    }
    if gen.do_sample:
        kwargs.update(
            do_sample=True,
            temperature=float(gen.temperature),
            top_p=float(gen.top_p),
            top_k=int(gen.top_k),
            num_return_sequences=gen.num_samples,
        )
    else:
        kwargs.update(do_sample=False, num_return_sequences=1)
    return GenerationConfig(**kwargs)


def _split_sampling_warpers(gen_cfg: Any) -> tuple[Any, list[Any]]:
    """Split a declarative ``GenerationConfig`` into (execution config, warpers).

    transformers appends user logits processors *after* the ones it builds itself, so a
    recorder passed to ``generate`` would see temperature/top-k/top-p-warped scores.
    The execution config therefore disables those warpers (``temperature=1.0``,
    ``top_k=0``, ``top_p=1.0``: transformers builds no processor for these values) and
    the same warpers are returned to be applied explicitly, in transformers' order
    (temperature, top-k, top-p; ``min_tokens_to_keep=1`` as for single-beam sampling),
    after the recorder. Sampling and RNG use are unchanged.
    """
    import copy

    from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

    warpers: list[Any] = []
    if not gen_cfg.do_sample:
        return gen_cfg, warpers
    for name in ("top_h", "min_p", "typical_p", "epsilon_cutoff", "eta_cutoff"):
        v = getattr(gen_cfg, name, None)
        if v is not None and not (name == "typical_p" and v >= 1.0) and v != 0.0:
            raise ValueError(f"unsupported sampling parameter {name}={v!r}")
    t, k, p = gen_cfg.temperature, gen_cfg.top_k, gen_cfg.top_p
    if t is not None and t != 1.0:
        warpers.append(TemperatureLogitsWarper(t))
    if k is not None and k != 0:
        warpers.append(TopKLogitsWarper(top_k=k, min_tokens_to_keep=1))
    if p is not None and p < 1.0:
        warpers.append(TopPLogitsWarper(top_p=p, min_tokens_to_keep=1))
    exec_cfg = copy.deepcopy(gen_cfg)
    exec_cfg.temperature = 1.0
    exec_cfg.top_k = 0
    exec_cfg.top_p = 1.0
    return exec_cfg, warpers


class _ChosenLogprobRecorder:
    """Logits processor that records the raw log-prob of every generated token.

    Must be the first processor ``generate`` applies (see ``_split_sampling_warpers``),
    so ``scores`` are the raw fp32 logits of the step. Each call converts them to fp32
    ``log_softmax`` and keeps only that one ``[N, V]`` tensor; on the next call the
    token chosen from it is ``input_ids[:, -1]`` and its log-prob is gathered into a
    ``[N]`` vector, after which the old ``[N, V]`` tensor is released. ``finish``
    gathers the last step from the returned sequences. Extra memory is therefore one
    ``[N, V]`` step plus ``[N, steps]`` scalars, never ``[N, steps, V]``.
    The processor returns ``scores`` unchanged.
    """

    def __init__(self) -> None:
        self.pending: torch.Tensor | None = None
        self.chosen: list[torch.Tensor] = []

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.pending is not None:
            last = input_ids[:, -1:].to(self.pending.device)
            self.chosen.append(self.pending.gather(1, last).squeeze(1))
        self.pending = torch.log_softmax(scores.float(), dim=-1)
        return scores

    def finish(self, sequences: torch.Tensor, n_new: int) -> torch.Tensor:
        """``[N, n_new]`` fp32 log-probs of the last ``n_new`` tokens of ``sequences``; resets."""
        if self.pending is not None:
            last = sequences[:, -1:].to(self.pending.device)
            self.chosen.append(self.pending.gather(1, last).squeeze(1))
        n_rows = sequences.shape[0]
        out = (
            torch.stack(self.chosen, dim=1)
            if self.chosen
            else torch.empty((n_rows, 0), dtype=torch.float32)
        )
        self.pending = None
        self.chosen = []
        if out.shape != (n_rows, n_new):
            raise RuntimeError(f"recorded {out.shape[1]} log-prob steps for {n_new} new tokens")
        return out


def _float(x: torch.Tensor | float) -> float:
    return float(x.item()) if isinstance(x, torch.Tensor) else float(x)


def _entropy(logprobs: torch.Tensor) -> float:
    """Entropy in nats from a fp32 log-prob vector (handles -inf entries)."""
    return _float(torch.special.entr(logprobs.exp()).sum())


def _margin(logits: torch.Tensor) -> float:
    if logits.shape[-1] < 2:
        return float("nan")
    top2 = torch.topk(logits, 2).values
    return _float(top2[0] - top2[1])


class _CastChecker:
    """Casts fp32 tensors to the store dtype and counts newly non-finite values.

    ``overflow_policy="error"`` raises ``ValueError`` on the first cast that turns finite
    values into inf (before the caller writes them); ``"warn"`` counts them for
    ``warnings()``. Values already non-finite in fp32 are only ever reported.
    """

    def __init__(self, store_dtype: str, overflow_policy: str = "error"):
        self.store_dtype = store_dtype
        self.overflow_policy = overflow_policy
        self.torch_dtype = _STORE_DTYPES[store_dtype]
        self.overflow: dict[tuple[str, str], int] = {}
        self.nonfinite_fp32: dict[tuple[str, str], int] = {}

    def cast(self, key: str, what: str, values: torch.Tensor) -> np.ndarray:
        finite = torch.isfinite(values)
        n_bad_fp32 = int((~finite).sum())
        if n_bad_fp32:
            self.nonfinite_fp32[(key, what)] = self.nonfinite_fp32.get((key, what), 0) + n_bad_fp32
        out = values.to(self.torch_dtype)
        n_over = int((finite & ~torch.isfinite(out)).sum())
        if n_over and self.overflow_policy == "error":
            raise ValueError(
                f"{self.store_dtype} overflow at layer {key} ({what}): {n_over} finite fp32 "
                f"value(s) exceed the {self.store_dtype} range and would be stored as inf. "
                "Set capture.store_dtype: float32 (or capture.fp16_overflow: warn to store "
                "inf and record a warning)"
            )
        if n_over:
            self.overflow[(key, what)] = self.overflow.get((key, what), 0) + n_over
        return out.cpu().numpy()

    def warnings(self) -> list[str]:
        msgs = []
        for (key, what), n in self.overflow.items():
            msgs.append(
                f"{self.store_dtype} overflow: {n} finite fp32 value(s) became inf/nan when "
                f"casting layer {key} ({what}) for storage"
            )
        for (key, what), n in self.nonfinite_fp32.items():
            msgs.append(
                f"non-finite activations: {n} inf/nan value(s) in fp32 at layer {key} ({what})"
            )
        return msgs


def _pool(t: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor, pool: str) -> torch.Tensor:
    """Pool ``t`` [B, T, H] (fp32) over real positions (right padding assumed)."""
    if pool == "mean":
        summed = torch.where(mask.unsqueeze(-1), t, torch.zeros((), dtype=t.dtype, device=t.device))
        return summed.sum(dim=1) / lengths.to(t.dtype).unsqueeze(-1)
    if pool == "last":
        return t[torch.arange(t.shape[0], device=t.device), lengths - 1]
    if pool == "first":
        return t[:, 0]
    raise ValueError(f"unknown pool {pool!r}")


def _tokenize(tokenizer: Any, texts: list[str], max_length: int) -> dict[str, torch.Tensor]:
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
        return_attention_mask=True,
    )


# --------------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------------


def _position_limits(
    config: RunConfig, loaded: LoadedModel, texts: list[str], ids: list[str], generate: bool
) -> tuple[int, list[int], list[str]]:
    """Effective ``max_length``, untruncated token counts, and warnings.

    ``max_length`` is clamped to the model's maximum positions; a warning is recorded
    when the clamp truncates at least one input that ``config.max_length`` would have
    kept longer. With generation, the longest (truncated) prompt plus
    ``max_new_tokens`` must fit in the maximum positions, else ``ValueError``.
    """
    limit = max_positions(getattr(loaded.model, "config", None))
    full_lens = [
        len(x) for x in loaded.tokenizer(texts, truncation=False, padding=False)["input_ids"]
    ]
    warnings: list[str] = []
    eff = config.max_length
    if limit is not None and eff > limit:
        eff = limit
        cut = sum(1 for f in full_lens if f > limit)
        if cut:
            warnings.append(
                f"max_length={config.max_length} exceeds the model's maximum positions "
                f"({limit}); clamped to {limit}: {cut} input(s) truncated to {limit} tokens"
            )
    if generate and limit is not None:
        mnt = config.generation.max_new_tokens
        longest = max(range(len(texts)), key=lambda i: min(full_lens[i], eff))
        plen = min(full_lens[longest], eff)
        if plen + mnt > limit:
            raise ValueError(
                f"generation could exceed the model's maximum positions ({limit}): input "
                f"{ids[longest]!r} has {plen} prompt tokens (after truncation to max_length="
                f"{eff}) + max_new_tokens={mnt} = {plen + mnt}. Lower max_length or "
                "generation.max_new_tokens"
            )
    return eff, full_lens, warnings


@contextlib.contextmanager
def _score_head_hook(model: torch.nn.Module, enabled: bool) -> Iterator[dict[str, torch.Tensor]]:
    """Capture the per-position output of a decoder classifier's ``score`` head, if any."""
    captured: dict[str, torch.Tensor] = {}
    head = getattr(model, "score", None) if enabled else None
    if not isinstance(head, torch.nn.Module):
        yield captured
        return

    def hook(_m: torch.nn.Module, _i: Any, out: Any) -> None:
        if isinstance(out, torch.Tensor) and out.dim() == 3:
            captured["score"] = out

    handle = head.register_forward_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()


def _seq_cls_logits(
    out_logits: torch.Tensor,
    head_out: torch.Tensor | None,
    input_ids: torch.Tensor,
    lengths: torch.Tensor,
    pad_id: int | None,
) -> torch.Tensor:
    """Per-input classifier logits ``[B, C]``, robust to real tokens equal to the pad id.

    Decoder classifiers (GPT-2, Llama, ...) pool at the rightmost token ``!= pad_token_id``.
    With ``pad == eos`` an input ending in EOS would be pooled at the wrong position.
    For exactly those rows (last real token, per the attention mask, equals ``pad_id``)
    and only if the model's logits are verified to be the head output at the
    rightmost-non-pad position, the head output at the true last real token is used.
    All other rows use the model's logits unchanged.
    """
    if head_out is None or pad_id is None or head_out.shape[:2] != input_ids.shape:
        return out_logits
    rows = list(range(input_ids.shape[0]))
    fixed = out_logits.clone()
    positions = torch.arange(input_ids.shape[1], device=input_ids.device)
    for j in rows:
        last = int(lengths[j]) - 1
        if int(input_ids[j, last]) != pad_id:
            continue
        non_pad = (input_ids[j] != pad_id).to(torch.int64)
        hf_pos = int((positions * non_pad).argmax())
        if torch.equal(out_logits[j], head_out[j, hf_pos].to(out_logits.dtype)):
            fixed[j] = head_out[j, last].to(out_logits.dtype)
    return fixed


def run_inference(
    config: RunConfig,
    loaded: LoadedModel,
    probe_set: ProbeSet,
    writer: RunWriter,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> InferenceResult:
    """Run every probe item through the model and write results to ``writer``.

    Writes the probe items, pooled activations (``[n_inputs, hidden]`` per captured layer
    and pool), per-token activations for a seeded subset of inputs (none when no layers
    are captured), and the ``outputs`` frame (columns exactly ``output_columns(config)``,
    sorted by ``input_index``; ``input_token_ids`` are the ``n_tokens`` model input ids,
    row ``t`` of the per-token activations). Does not call ``writer.finalize``.

    ``max_length`` is clamped to the model's maximum positions (warning when this
    truncates an input).

    ``progress(done, total)`` is called after each batch; units are inputs processed,
    summed over passes (``total = n_inputs`` or ``2 * n_inputs`` when generating).

    Raises ``ConfigError`` for an invalid config, ``ValueError`` if the probe set or
    model spec do not match the config, the probe set is empty, generation could exceed
    the model's maximum positions (all raised before anything is written) or a float16
    cast overflows under ``capture.fp16_overflow="error"``, and ``LayerError`` for
    unresolvable layer selectors.
    """
    config.validate()
    if (probe_set.name, probe_set.version) != (config.probe_set.name, config.probe_set.version):
        raise ValueError(
            f"probe set {probe_set.name}@{probe_set.version} does not match config "
            f"{config.probe_set.name}@{config.probe_set.version}"
        )
    if loaded.spec != config.model:
        raise ValueError(
            f"loaded model spec {loaded.spec} does not match config.model {config.model}"
        )
    n = len(probe_set)
    if n == 0:
        raise ValueError(f"probe set {probe_set.name}@{probe_set.version} is empty")

    task = config.model.task
    generate = task == "causal_lm" and config.generation.max_new_tokens > 0
    n_passes = 2 if generate else 1
    total = n * n_passes
    done = 0

    model = loaded.model
    tokenizer = loaded.tokenizer
    device = loaded.device
    texts = [it.text for it in probe_set.items]
    ids = [it.id for it in probe_set.items]
    max_length, full_lens, warnings = _position_limits(config, loaded, texts, ids, generate)

    writer.write_probe_items(probe_set.to_frame())

    layer_keys, hs_index, modules = _resolve_layers(config, loaded)
    capture_keys = list(layer_keys.values())
    pools = list(config.capture.pools)
    per_token = (
        select_per_token_indices(n, config.capture.per_token_inputs, config.seed)
        if capture_keys
        else []
    )
    per_token_set = set(per_token)
    hidden_sizes: dict[str, int] = {}
    checker = _CastChecker(config.capture.store_dtype, config.capture.fp16_overflow)

    rows: list[dict[str, Any]] = [{} for _ in range(n)]
    bs = config.batch_size
    pad_id = getattr(getattr(model, "config", None), "pad_token_id", None)

    forward_kwargs: dict[str, Any] = {"return_dict": True}
    if hs_index:
        forward_kwargs["output_hidden_states"] = True
    if task == "causal_lm":
        forward_kwargs["use_cache"] = False

    with _deterministic(config.seed):
        # ---- pass 1: activations + scores (right padding) -------------------
        with (
            _padding_side(tokenizer, "right"),
            _module_hooks(model, modules) as captured,
            _score_head_hook(model, task == "seq_cls") as head,
            torch.inference_mode(),
        ):
            for start in range(0, n, bs):
                batch_texts = texts[start : start + bs]
                enc = _tokenize(tokenizer, batch_texts, max_length)
                input_ids = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device)
                lengths = attn.sum(dim=1)
                for j, length in enumerate(lengths.tolist()):
                    if length == 0:
                        raise ValueError(
                            f"input {ids[start + j]!r} (index {start + j}) tokenizes to zero tokens"
                        )
                captured.clear()
                head.clear()
                out = model(input_ids=input_ids, attention_mask=attn, **forward_kwargs)

                # -- activations
                tensors: dict[str, torch.Tensor] = {}
                if hs_index:
                    hs = out.hidden_states
                    if loaded.n_hidden_states is not None and len(hs) != loaded.n_hidden_states:
                        raise RuntimeError(
                            f"model returned {len(hs)} hidden states, expected "
                            f"{loaded.n_hidden_states} (num_hidden_layers + 1)"
                        )
                    for key, idx in hs_index.items():
                        if idx >= len(hs):
                            raise LayerError(
                                f"layer {key} out of range: model returned {len(hs)} hidden states"
                            )
                        tensors[key] = hs[idx]
                for key, name in modules.items():
                    if key not in captured:
                        raise RuntimeError(
                            f"module {name!r} was not called during the forward pass"
                        )
                    tensors[key] = captured[key]
                for key in capture_keys:
                    t = tensors[key]
                    if t.shape[:2] != input_ids.shape:
                        raise ValueError(
                            f"activation {key} has shape {tuple(t.shape)}; expected "
                            f"[{input_ids.shape[0]}, {input_ids.shape[1]}, hidden]"
                        )
                    hidden = int(t.shape[-1])
                    if key not in hidden_sizes:
                        hidden_sizes[key] = hidden
                        for pool in pools:
                            writer.init_activations(
                                key, pool, n, hidden, config.capture.store_dtype
                            )
                    elif hidden_sizes[key] != hidden:
                        raise RuntimeError(f"hidden size of {key} changed between batches")
                    tf = t.float()
                    m = attn.to(tf.device).bool()
                    lens = lengths.to(tf.device)
                    for pool in pools:
                        pooled = _pool(tf, m, lens, pool)
                        writer.write_activations(key, pool, start, checker.cast(key, pool, pooled))
                    for j in range(tf.shape[0]):
                        idx_global = start + j
                        if idx_global in per_token_set:
                            vals = tf[j, : int(lens[j])]
                            writer.write_per_token(
                                key, idx_global, checker.cast(key, "per_token", vals)
                            )

                # -- outputs
                if task == "seq_cls":
                    cls_logits = _seq_cls_logits(
                        out.logits, head.get("score"), input_ids, lengths, pad_id
                    )
                for j in range(input_ids.shape[0]):
                    i = start + j
                    length = int(lengths[j])
                    row = rows[i]
                    row["input_index"] = i
                    row["input_id"] = ids[i]
                    row["n_tokens"] = length
                    row["truncated"] = bool(full_lens[i] > max_length)
                    row["input_token_ids"] = [int(x) for x in input_ids[j, :length].tolist()]
                    if task == "causal_lm":
                        _causal_lm_scores(
                            row, out.logits[j, :length], input_ids[j, :length], config
                        )
                    elif task == "seq_cls":
                        _seq_cls_scores(row, cls_logits[j])
                done += len(batch_texts)
                if progress is not None:
                    progress(done, total)

        # ---- pass 2: generation (left padding) -------------------------------
        if generate:
            from transformers import LogitsProcessorList

            gen_cfg = build_generation_config(
                config.generation, tokenizer.pad_token_id, _eos_ids(loaded)
            )
            exec_cfg, warpers = _split_sampling_warpers(gen_cfg)
            recorder = _ChosenLogprobRecorder()
            processors = LogitsProcessorList([recorder, *warpers])
            eos_set = set(_eos_ids(loaded))
            ns = config.generation.num_samples
            with (
                _padding_side(tokenizer, "left"),
                _neutral_generation_defaults(model),
                torch.inference_mode(),
            ):
                torch.manual_seed(config.seed)
                for start in range(0, n, bs):
                    batch_texts = texts[start : start + bs]
                    enc = _tokenize(tokenizer, batch_texts, max_length)
                    input_ids = enc["input_ids"].to(device)
                    attn = enc["attention_mask"].to(device)
                    res = model.generate(
                        input_ids=input_ids,
                        attention_mask=attn,
                        generation_config=exec_cfg,
                        logits_processor=processors,
                    )
                    prompt_len = input_ids.shape[1]
                    new_tokens = res.sequences[:, prompt_len:]
                    logprobs = recorder.finish(res.sequences, new_tokens.shape[1])
                    for j in range(len(batch_texts)):
                        samples = [
                            _generated_sample(
                                new_tokens[j * ns + s], logprobs[j * ns + s], eos_set, tokenizer
                            )
                            for s in range(ns)
                        ]
                        row = rows[start + j]
                        for col_i, col in enumerate(OUTPUT_COLUMNS_GENERATION):
                            vals = [smp[col_i] for smp in samples]
                            row[col] = vals[0] if ns == 1 else vals
                    done += len(batch_texts)
                    if progress is not None:
                        progress(done, total)

    frame = _build_frame(rows, output_columns(config))
    writer.write_outputs(frame)
    return InferenceResult(
        n_inputs=n,
        layer_keys=layer_keys,
        hidden_sizes={k: hidden_sizes[k] for k in capture_keys},
        per_token_input_indices=per_token,
        warnings=warnings + checker.warnings(),
    )


def _causal_lm_scores(
    row: dict[str, Any], logits: torch.Tensor, input_ids: torch.Tensor, config: RunConfig
) -> None:
    """Next-token and prompt log-prob columns from one input's ``[n, V]`` logits."""
    lg = logits.float()
    logprobs = torch.log_softmax(lg, dim=-1)
    last = logprobs[-1]
    k = min(config.top_k, last.shape[-1])
    top = torch.topk(last, k)
    row["next_topk_ids"] = [int(x) for x in top.indices.tolist()]
    row["next_topk_logprobs"] = [float(x) for x in top.values.tolist()]
    row["next_entropy"] = _entropy(last)
    row["next_margin"] = _margin(lg[-1])
    n = input_ids.shape[0]
    if n >= 2:
        tok_lp = logprobs[:-1].gather(1, input_ids[1:].to(logprobs.device).unsqueeze(1)).squeeze(1)
        row["prompt_token_logprobs"] = [float(x) for x in tok_lp.tolist()]
        row["prompt_mean_logprob"] = _float(tok_lp.mean())
    else:
        row["prompt_token_logprobs"] = []
        row["prompt_mean_logprob"] = float("nan")


def _seq_cls_scores(row: dict[str, Any], logits: torch.Tensor) -> None:
    """Classifier columns from one input's ``[C]`` logits."""
    lg = logits.float()
    logprobs = torch.log_softmax(lg, dim=-1)
    row["class_logprobs"] = [float(x) for x in logprobs.tolist()]
    row["predicted_label"] = int(torch.argmax(lg).item())
    row["max_prob"] = _float(logprobs.max().exp())
    row["entropy"] = _entropy(logprobs)
    row["margin"] = _margin(lg)


def _generated_sample(
    tokens: torch.Tensor, token_logprobs: torch.Tensor, eos_set: set[int], tokenizer: Any
) -> tuple[str, list[int], list[float], float, int]:
    """(text, ids, logprobs, mean logprob, n) for one generated sequence.

    ``tokens`` [steps] are the new tokens, ``token_logprobs`` [steps] their raw fp32
    log-probs. Keeps tokens up to and including the first EOS among the *generated*
    tokens (prompt tokens are never inspected, so a prompt EOS or ``pad == eos`` cannot
    cut early); everything after it is padding.
    """
    toks = [int(x) for x in tokens.tolist()]
    end = len(toks)
    for pos, t in enumerate(toks):
        if t in eos_set:
            end = pos + 1
            break
    toks = toks[:end]
    if end:
        chosen = token_logprobs[:end].float()
        lps = [float(x) for x in chosen.tolist()]
        mean = _float(chosen.mean())
    else:
        lps, mean = [], float("nan")
    text = tokenizer.decode(toks, skip_special_tokens=True)
    return text, toks, lps, mean, len(toks)


def _build_frame(rows: list[dict[str, Any]], columns: tuple[str, ...]) -> pd.DataFrame:
    data = {col: [row[col] for row in rows] for col in columns}
    frame = pd.DataFrame(data, columns=list(columns))
    frame["input_index"] = frame["input_index"].astype("int64")
    frame["n_tokens"] = frame["n_tokens"].astype("int64")
    frame["truncated"] = frame["truncated"].astype(bool)
    if "predicted_label" in frame:
        frame["predicted_label"] = frame["predicted_label"].astype("int64")
    for col in ("generated_n_tokens",):
        if col in frame and len(frame) and not isinstance(frame[col].iloc[0], list):
            frame[col] = frame[col].astype("int64")
    return frame.sort_values("input_index", kind="stable").reset_index(drop=True)
