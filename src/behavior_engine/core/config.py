"""Run configuration objects.

These dataclasses are the *only* input to the harness. A run is fully determined
by its ``RunConfig`` plus the model weights (identified by checksum) and the
probe set (identified by content hash). ``RunConfig.config_hash()`` is stable
across processes and Python versions: it hashes a canonical JSON encoding.

Frozen at milestone M1. Additive changes only (new fields with defaults);
renaming or removing a field is a breaking change.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

Task = Literal["causal_lm", "seq_cls", "base"]
Pool = Literal["mean", "last", "first"]
DType = Literal["float32", "float16", "bfloat16"]

VALID_TASKS: tuple[str, ...] = ("causal_lm", "seq_cls", "base")
VALID_POOLS: tuple[str, ...] = ("mean", "last", "first")
#: Pools over the *generated* positions of a teacher-forced pass over prompt + generation.
GENERATED_POOL_PREFIX = "gen_"
VALID_GENERATED_POOLS: tuple[str, ...] = ("mean", "last")
#: Every pool name the store accepts: prompt pools plus ``gen_mean`` / ``gen_last``.
STORE_POOLS: tuple[str, ...] = VALID_POOLS + tuple(
    GENERATED_POOL_PREFIX + p for p in VALID_GENERATED_POOLS
)
VALID_DTYPES: tuple[str, ...] = ("float32", "float16", "bfloat16")
VALID_STORE_DTYPES: tuple[str, ...] = ("float16", "float32")


class ConfigError(ValueError):
    """Raised when a configuration is invalid."""


def _check(name: str, value: Any, kind: type | tuple[type, ...], *, optional: bool = False) -> None:
    """Strict type check: bools are never accepted as ints, ints never as bools."""
    if optional and value is None:
        return
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if isinstance(value, bool) and bool not in kinds:
        raise ConfigError(f"{name} must be {_kind_name(kinds)}, got bool {value!r}")
    if not isinstance(value, kinds):
        hint = (
            ' (quote it in YAML, e.g. "1")'
            if str in kinds and isinstance(value, (int, float))
            else ""
        )
        raise ConfigError(
            f"{name} must be {_kind_name(kinds)}, got {type(value).__name__} {value!r}{hint}"
        )


def _kind_name(kinds: tuple[type, ...]) -> str:
    return " or ".join(k.__name__ for k in kinds)


def _as_float(obj: Any, *names: str) -> None:
    """Coerce int fields to float in a frozen dataclass so 1 and 1.0 hash the same."""
    for n in names:
        v = getattr(obj, n)
        if isinstance(v, int) and not isinstance(v, bool):
            object.__setattr__(obj, n, float(v))


@dataclass(frozen=True)
class ModelSpec:
    """Which model to load and how.

    ``name_or_path``: Hugging Face hub id or a local directory.
    ``revision``: hub revision (branch, tag or commit). Pin a commit for reproducibility.
    ``task``: ``causal_lm`` (decoder LMs), ``seq_cls`` (classifiers, e.g. BERT),
    ``base`` (bare encoder/decoder, activations only).
    ``dtype``: compute dtype for the weights.
    ``device``: ``cpu``, ``cuda``, ``cuda:N`` or ``auto`` (device_map="auto").
    """

    name_or_path: str
    revision: str | None = None
    task: Task = "causal_lm"
    dtype: DType = "float32"
    device: str = "cpu"
    trust_remote_code: bool = False

    def validate(self) -> None:
        _check("model.name_or_path", self.name_or_path, str)
        _check("model.revision", self.revision, str, optional=True)
        _check("model.task", self.task, str)
        _check("model.dtype", self.dtype, str)
        _check("model.device", self.device, str)
        _check("model.trust_remote_code", self.trust_remote_code, bool)
        if not self.name_or_path:
            raise ConfigError("model.name_or_path must be non-empty")
        if self.task not in VALID_TASKS:
            raise ConfigError(f"model.task must be one of {VALID_TASKS}, got {self.task!r}")
        if self.dtype not in VALID_DTYPES:
            raise ConfigError(f"model.dtype must be one of {VALID_DTYPES}, got {self.dtype!r}")


@dataclass(frozen=True)
class ProbeSetRef:
    """Reference to a versioned probe set in the probe library."""

    name: str
    version: str

    def validate(self) -> None:
        _check("probe_set.name", self.name, str)
        _check("probe_set.version", self.version, str)
        if not self.name or not self.version:
            raise ConfigError("probe_set.name and probe_set.version must be non-empty")


@dataclass(frozen=True)
class CaptureSpec:
    """Which activations to capture.

    ``layers``: layer selectors. An ``int`` i selects ``hidden_states[i]`` as returned by
    Hugging Face with ``output_hidden_states=True`` (0 = embeddings output,
    i = output of block i-1 ... see ``core.layers``). Negative ints count from the end.
    A ``str`` of the form ``"module:<dotted.name>"`` hooks that submodule's output.
    ``pools``: sequence poolings stored per input, computed over non-padding tokens.
    Two selectors that resolve to the same key (e.g. ``3`` and ``-1`` on a model with
    4 hidden states) are rejected at run time, when ``n_hidden_states`` is known.
    ``per_token_inputs``: how many inputs (sampled deterministically by ``seed``)
    also keep un-pooled per-token activations. 0 disables per-token storage.
    ``store_dtype``: dtype activations are written in.
    ``generated_pools``: also capture activations that *see the generated text*. After
    generation, the harness runs a teacher-forced forward pass over prompt + generated tokens
    (sample 0 when ``num_samples > 1``) and pools each captured layer over the generated
    positions only; stored as pools ``gen_mean`` / ``gen_last``. The ordinary pools always
    describe the prompt alone. Requires generation (``max_new_tokens > 0``).
    ``fp16_overflow``: what to do when casting to float16 turns finite values into inf
    (residual streams of some models exceed 65504). ``error`` (default) fails the run
    with a message suggesting ``store_dtype: float32``; ``warn`` stores the inf values
    and records a warning in the manifest.
    """

    layers: tuple[int | str, ...] = ()
    pools: tuple[Pool, ...] = ("mean", "last")
    per_token_inputs: int = 0
    store_dtype: Literal["float16", "float32"] = "float16"
    fp16_overflow: Literal["error", "warn"] = "error"
    generated_pools: tuple[Literal["mean", "last"], ...] = ()

    def validate(self) -> None:
        _check("capture.layers", self.layers, tuple)
        _check("capture.pools", self.pools, tuple)
        _check("capture.per_token_inputs", self.per_token_inputs, int)
        _check("capture.store_dtype", self.store_dtype, str)
        for layer in self.layers:
            if isinstance(layer, bool) or not isinstance(layer, (int, str)):
                raise ConfigError(f"capture.layers entries must be int or str, got {layer!r}")
            if isinstance(layer, str) and not (
                layer.startswith("module:") and len(layer) > len("module:")
            ):
                raise ConfigError(
                    f"string layer selectors must look like 'module:<name>', got {layer!r}"
                )
        if len(set(self.layers)) != len(self.layers):
            raise ConfigError("capture.layers contains duplicates")
        if not self.pools and self.layers:
            raise ConfigError("capture.pools must be non-empty when layers are captured")
        for p in self.pools:
            if p not in VALID_POOLS:
                raise ConfigError(f"capture.pools entries must be in {VALID_POOLS}, got {p!r}")
        if len(set(self.pools)) != len(self.pools):
            raise ConfigError("capture.pools contains duplicates")
        if self.per_token_inputs < 0:
            raise ConfigError("capture.per_token_inputs must be >= 0")
        _check("capture.generated_pools", self.generated_pools, tuple)
        for p in self.generated_pools:
            if p not in VALID_GENERATED_POOLS:
                raise ConfigError(
                    f"capture.generated_pools entries must be in {VALID_GENERATED_POOLS}, got {p!r}"
                )
        if len(set(self.generated_pools)) != len(self.generated_pools):
            raise ConfigError("capture.generated_pools contains duplicates")
        if self.fp16_overflow not in ("error", "warn"):
            raise ConfigError("capture.fp16_overflow must be 'error' or 'warn'")
        if self.store_dtype not in VALID_STORE_DTYPES:
            raise ConfigError(f"capture.store_dtype must be in {VALID_STORE_DTYPES}")


@dataclass(frozen=True)
class GenerationSpec:
    """Text generation settings (``causal_lm`` only).

    ``max_new_tokens == 0`` disables generation. Greedy (``do_sample=False``) is the
    default for comparisons. Sampled runs draw ``num_samples`` generations per input
    with a fixed ``seed`` so variance is measurable and reproducible.
    ``top_k == 0`` disables top-k filtering (transformers otherwise applies an implicit
    top_k=50 when sampling). Sampling parameters are ignored for greedy runs.
    """

    max_new_tokens: int = 0
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    num_samples: int = 1

    def __post_init__(self) -> None:
        _as_float(self, "temperature", "top_p")

    def validate(self) -> None:
        _check("generation.max_new_tokens", self.max_new_tokens, int)
        _check("generation.do_sample", self.do_sample, bool)
        _check("generation.temperature", self.temperature, float)
        _check("generation.top_p", self.top_p, float)
        _check("generation.top_k", self.top_k, int)
        _check("generation.num_samples", self.num_samples, int)
        if self.max_new_tokens < 0:
            raise ConfigError("generation.max_new_tokens must be >= 0")
        if self.num_samples < 1:
            raise ConfigError("generation.num_samples must be >= 1")
        if not self.do_sample and self.num_samples != 1:
            raise ConfigError("generation.num_samples > 1 requires do_sample=True")
        if self.temperature <= 0:
            raise ConfigError("generation.temperature must be > 0")
        if not 0 < self.top_p <= 1:
            raise ConfigError("generation.top_p must be in (0, 1]")
        if self.top_k < 0:
            raise ConfigError("generation.top_k must be >= 0")


@dataclass(frozen=True)
class RunConfig:
    """Complete description of one harness run."""

    model: ModelSpec
    probe_set: ProbeSetRef
    capture: CaptureSpec = field(default_factory=CaptureSpec)
    generation: GenerationSpec = field(default_factory=GenerationSpec)
    batch_size: int = 8
    max_length: int = 512
    top_k: int = 20
    seed: int = 0
    tags: tuple[str, ...] = ()

    def validate(self) -> None:
        self.model.validate()
        self.probe_set.validate()
        self.capture.validate()
        self.generation.validate()
        for n in ("batch_size", "max_length", "top_k", "seed"):
            _check(n, getattr(self, n), int)
        _check("tags", self.tags, tuple)
        for t in self.tags:
            _check("tags[]", t, str)
        if self.batch_size < 1:
            raise ConfigError("batch_size must be >= 1")
        if self.max_length < 1:
            raise ConfigError("max_length must be >= 1")
        if self.top_k < 1:
            raise ConfigError("top_k must be >= 1")
        if self.capture.generated_pools and self.generation.max_new_tokens == 0:
            raise ConfigError("capture.generated_pools requires generation.max_new_tokens > 0")
        if self.capture.generated_pools and not self.capture.layers:
            raise ConfigError("capture.generated_pools requires capture.layers")
        if self.generation.max_new_tokens > 0 and self.model.task != "causal_lm":
            raise ConfigError("generation is only supported for task='causal_lm'")

    # ---- serialization -------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return _to_jsonable(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunConfig:
        d = dict(d)
        unknown = set(d) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ConfigError(f"unknown RunConfig keys: {sorted(unknown)}")
        try:
            model_d = dict(d.pop("model"))
            probe_d = dict(d.pop("probe_set"))
        except KeyError as e:
            raise ConfigError(f"missing required key: {e.args[0]}") from None
        except (TypeError, ValueError):
            raise ConfigError("model and probe_set must be mappings") from None
        # Ints for version/revision are rejected by validate() with a "quote it" hint rather
        # than converted: YAML has already mangled values like 0123 (octal) or 01 by then.
        try:
            model = ModelSpec(**model_d)
            probe = ProbeSetRef(**probe_d)
        except KeyError as e:
            raise ConfigError(f"missing required key: {e.args[0]}") from None
        except TypeError as e:
            raise ConfigError(str(e)) from None
        cap = dict(d.pop("capture", {}) or {})
        for key in ("layers", "pools", "generated_pools"):
            if key in cap:
                if not isinstance(cap[key], (list, tuple)):
                    raise ConfigError(f"capture.{key} must be a list, got {cap[key]!r}")
                cap[key] = tuple(cap[key])
        gen = d.pop("generation", {}) or {}
        if "tags" in d:
            if not isinstance(d["tags"], (list, tuple)):
                raise ConfigError(f"tags must be a list, got {d['tags']!r}")
            d["tags"] = tuple(d["tags"])
        try:
            cfg = cls(
                model=model,
                probe_set=probe,
                capture=CaptureSpec(**cap),
                generation=GenerationSpec(**gen),
                **d,
            )
        except TypeError as e:
            raise ConfigError(str(e)) from None
        cfg.validate()
        return cfg

    def config_hash(self) -> str:
        """SHA-256 of the canonical JSON encoding, excluding ``tags`` and ``model.device``.

        Tags and device are excluded because they do not change what is computed
        (device can change floating-point results slightly; that is recorded in the
        run manifest's environment, not treated as a different experiment).
        """
        d = self.to_dict()
        d.pop("tags", None)
        d["model"].pop("device", None)
        return canonical_hash(d)


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, NaN rejected."""
    return json.dumps(
        _to_jsonable(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()
