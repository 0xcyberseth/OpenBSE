"""Model loading: one ``ModelSpec`` in, one frozen, eval-mode ``LoadedModel`` out.

The loader is deliberately small and explicit:

* the Auto class is chosen from ``spec.task`` (never guessed from the checkpoint),
* the compute dtype and device are applied exactly as requested,
* every parameter is frozen (``requires_grad=False``) and the model is put in eval mode,
* the tokenizer always has a pad token (falls back to EOS), and the model config /
  generation config get the same ``pad_token_id`` when the checkpoint ships none
  (GPT-2 and Llama checkpoints do not),
* the model is identified by a content checksum of its weights (``weights_checksum``),
  a tokenizer hash (``tokenizer_hash``), a config hash (``config_hash``) and the
  attention implementation; the run manifest records all four.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ..core.config import ModelSpec

_TORCH_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass
class LoadedModel:
    """A model ready for inference plus everything the run manifest needs about it.

    ``n_hidden_states`` is ``len(hidden_states)`` with ``output_hidden_states=True``
    (``num_hidden_layers + 1``), or None when the config does not expose it.
    ``device`` is the device of the input embeddings: inputs are moved there.
    ``tokenizer_hash`` / ``model_config_hash``: see ``tokenizer_hash()`` and
    ``config_hash()``. ``attn_implementation``: ``model.config._attn_implementation``
    (``"eager"``, ``"sdpa"``, ...) or None when the config does not expose it.
    """

    model: torch.nn.Module
    tokenizer: Any
    spec: ModelSpec
    checksum: str
    revision: str | None
    n_hidden_states: int | None
    model_class: str
    device: torch.device
    tokenizer_hash: str | None = None
    model_config_hash: str | None = None
    attn_implementation: str | None = None


def _auto_class(task: str):
    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification

    try:
        return {
            "causal_lm": AutoModelForCausalLM,
            "seq_cls": AutoModelForSequenceClassification,
            "base": AutoModel,
        }[task]
    except KeyError:
        raise ValueError(f"unknown task {task!r}") from None


def _dtype_kwarg_name() -> str:
    """``dtype`` for transformers >= 4.56 (where ``torch_dtype`` is deprecated), else ``torch_dtype``."""
    import transformers
    from packaging.version import Version

    return "dtype" if Version(transformers.__version__) >= Version("4.56.0") else "torch_dtype"


def _is_local_path(name: str) -> bool:
    """True if ``name`` must refer to a local directory (exists, or is spelled like a path)."""
    p = Path(name).expanduser()
    if p.exists():
        return True
    return name.startswith((".", "~", "/")) or p.is_absolute() or name.count("/") > 1


def weights_checksum(model: torch.nn.Module) -> str:
    """Content checksum of a model's weights: ``"sha256:<hex>"``.

    Hashes every ``state_dict`` entry sorted by name: the name, ``str(dtype)``, the shape
    and the raw bytes of the tensor. It hashes the weights *as loaded*, so the compute
    dtype is part of the identity (the same checkpoint loaded in float32 and bfloat16
    gives different checksums). Deterministic across processes; any single changed
    weight changes it. Tied weights appear once per state_dict name.
    """
    h = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        t = state[name]
        h.update(name.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(t.dtype).encode("utf-8"))
        h.update(b"\x00")
        h.update(repr(tuple(t.shape)).encode("utf-8"))
        h.update(b"\x00")
        flat = t.detach().to("cpu").contiguous().view(-1)
        h.update(flat.view(torch.uint8).numpy().tobytes())
    return "sha256:" + h.hexdigest()


#: ``model.config.to_dict()`` keys left out of ``config_hash``: they describe where and
#: how the checkpoint was loaded, not what the model computes. ``dtype``/``torch_dtype``
#: is the compute dtype (already in ``ModelSpec.dtype`` and the weights checksum);
#: ``_attn_implementation*`` is reported separately as ``attn_implementation``.
CONFIG_HASH_EXCLUDED_KEYS: frozenset[str] = frozenset(
    {
        "_name_or_path",
        "transformers_version",
        "_commit_hash",
        "torch_dtype",
        "dtype",
        "_attn_implementation",
        "_attn_implementation_internal",
        "_attn_implementation_autoset",
    }
)

#: Keys of the backend tokenizer JSON that reflect transient call state (transformers
#: rewrites them whenever it tokenizes with padding/truncation), not the tokenizer.
_TOKENIZER_JSON_VOLATILE: tuple[str, ...] = ("padding", "truncation")


def _sha256_json(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=repr)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _strip_keys(obj: Any, keys: frozenset[str]) -> Any:
    if isinstance(obj, dict):
        return {str(k): _strip_keys(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, (list, tuple)):
        return [_strip_keys(v, keys) for v in obj]
    return obj


def tokenizer_hash(tokenizer: Any) -> str:
    """Content hash of a tokenizer: ``"sha256:<hex>"`` over a canonical description.

    The description is: for fast tokenizers the backend tokenizer JSON
    (``backend_tokenizer.to_str()``: vocabulary/merges, normalizer, pre-tokenizer,
    post-processor, decoder, added tokens) minus its transient ``padding`` and
    ``truncation`` sections; for slow tokenizers the sorted vocabulary (incl. added
    tokens). Plus the special-tokens map and the chat template, if any.
    Padding/truncation side and ``model_max_length`` are not part of it. Independent
    of the path the tokenizer was loaded from.
    """
    backend = getattr(tokenizer, "backend_tokenizer", None) if tokenizer.is_fast else None
    if backend is not None:
        body = json.loads(backend.to_str())
        for k in _TOKENIZER_JSON_VOLATILE:
            body.pop(k, None)
        desc: dict[str, Any] = {"fast": True, "backend": body}
    else:
        desc = {"fast": False, "vocab": sorted(tokenizer.get_vocab().items())}
    desc["special_tokens"] = {
        str(k): (list(map(str, v)) if isinstance(v, (list, tuple)) else str(v))
        for k, v in tokenizer.special_tokens_map.items()
    }
    desc["chat_template"] = getattr(tokenizer, "chat_template", None)
    return _sha256_json(desc)


def config_hash(config: Any) -> str:
    """Hash of a model config: ``"sha256:<hex>"`` of canonical JSON of ``config.to_dict()``.

    Keys in ``CONFIG_HASH_EXCLUDED_KEYS`` (load path, transformers version, hub commit,
    compute dtype, attention implementation) are removed at every nesting level, so the
    hash is the same for the same checkpoint loaded from different paths or dtypes.
    Values JSON cannot represent are hashed by ``repr``.
    """
    return _sha256_json(_strip_keys(config.to_dict(), CONFIG_HASH_EXCLUDED_KEYS))


def max_positions(config: Any) -> int | None:
    """``max_position_embeddings`` or ``n_positions`` of a model config, else None."""
    for name in ("max_position_embeddings", "n_positions"):
        v = getattr(config, name, None)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return v
    return None


def _input_device(model: torch.nn.Module) -> torch.device:
    try:
        emb = model.get_input_embeddings()  # type: ignore[operator]
        if emb is not None and getattr(emb, "weight", None) is not None:
            return emb.weight.device
    except (AttributeError, NotImplementedError):
        pass
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def load_model(spec: ModelSpec) -> LoadedModel:
    """Load the model and tokenizer described by ``spec``.

    * Auto class by task: ``causal_lm`` -> ``AutoModelForCausalLM``, ``seq_cls`` ->
      ``AutoModelForSequenceClassification``, ``base`` -> ``AutoModel``.
    * ``spec.dtype`` is the compute dtype; ``spec.device == "auto"`` uses
      ``device_map="auto"`` (requires ``accelerate``), anything else is ``.to(device)``.
    * The model is returned in eval mode with all parameters frozen.
    * The tokenizer gets ``pad_token = eos_token`` when it has no pad token
      (``ValueError`` if it has neither). If ``model.config.pad_token_id`` is None it is
      set to the tokenizer's pad id, and so is ``model.generation_config.pad_token_id``
      when a generation config exists without one (needed e.g. for batched
      ``*ForSequenceClassification`` on GPT-2/Llama). Note that with ``pad == eos`` a
      real EOS input token has the pad id: the runner always derives masks and lengths
      from the tokenizer's ``attention_mask``, never from ``token == pad``.
    * Identity: weights checksum, ``tokenizer_hash``, ``config_hash`` (computed after
      the pad fix above, i.e. of the config as run) and the attention implementation.
    * ``revision``: the resolved hub commit hash when transformers exposes it,
      else ``spec.revision`` (None for a local directory without an explicit revision).

    Raises ``FileNotFoundError`` for a missing local path and ``ImportError`` when
    ``device="auto"`` is requested without ``accelerate``.
    """
    spec.validate()
    name = spec.name_or_path
    local = _is_local_path(name)
    if local and not Path(name).expanduser().is_dir():
        raise FileNotFoundError(f"model path {name!r} does not exist or is not a directory")
    if local:
        name = str(Path(name).expanduser())

    kwargs: dict[str, Any] = {
        _dtype_kwarg_name(): _TORCH_DTYPES[spec.dtype],
        "revision": spec.revision,
        "trust_remote_code": spec.trust_remote_code,
    }
    if spec.device == "auto":
        if importlib.util.find_spec("accelerate") is None:
            raise ImportError(
                "model.device='auto' needs the 'accelerate' package (pip install accelerate); "
                "or set an explicit device such as 'cpu' or 'cuda:0'"
            )
        kwargs["device_map"] = "auto"

    cls = _auto_class(spec.task)
    try:
        model = cls.from_pretrained(name, **kwargs)
    except OSError as e:
        raise OSError(f"could not load model {spec.name_or_path!r} (task={spec.task}): {e}") from e
    if spec.device != "auto":
        model = model.to(torch.device(spec.device))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        name, revision=spec.revision, trust_remote_code=spec.trust_remote_code
    )
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError(
                f"tokenizer of {spec.name_or_path!r} has neither a pad token nor an eos token; "
                "cannot pad batches"
            )
        tokenizer.pad_token = tokenizer.eos_token

    config = getattr(model, "config", None)
    if config is not None and getattr(config, "pad_token_id", None) is None:
        config.pad_token_id = tokenizer.pad_token_id
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and getattr(gen_cfg, "pad_token_id", None) is None:
        gen_cfg.pad_token_id = tokenizer.pad_token_id
    n_layers = getattr(config, "num_hidden_layers", None)
    n_hidden_states = int(n_layers) + 1 if isinstance(n_layers, int) else None

    revision = spec.revision if local else (getattr(config, "_commit_hash", None) or spec.revision)

    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        spec=spec,
        checksum=weights_checksum(model),
        revision=revision,
        n_hidden_states=n_hidden_states,
        model_class=type(model).__name__,
        device=_input_device(model),
        tokenizer_hash=tokenizer_hash(tokenizer),
        model_config_hash=config_hash(config) if config is not None else None,
        attn_implementation=getattr(config, "_attn_implementation", None),
    )
