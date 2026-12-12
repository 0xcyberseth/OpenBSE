"""Model loading: one ``ModelSpec`` in, one frozen, eval-mode ``LoadedModel`` out.

The loader is deliberately small and explicit:

* the Auto class is chosen from ``spec.task`` (never guessed from the checkpoint),
* the compute dtype and device are applied exactly as requested,
* every parameter is frozen (``requires_grad=False``) and the model is put in eval mode,
* the tokenizer always has a pad token (falls back to EOS),
* the weights are identified by a content checksum (``weights_checksum``), which is
  what the run manifest records as the model identity.
"""

from __future__ import annotations

import hashlib
import importlib.util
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
    """

    model: torch.nn.Module
    tokenizer: Any
    spec: ModelSpec
    checksum: str
    revision: str | None
    n_hidden_states: int | None
    model_class: str
    device: torch.device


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
      (``ValueError`` if it has neither).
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
    )
