"""Off-the-shelf Hugging Face models used as text features (optional, pinned revisions).

* :class:`SentenceEmbedder` - ``sentence-transformers/all-MiniLM-L6-v2`` sentence embeddings
  (mean pooling over the attention mask, L2-normalised), implementing
  :class:`features.embeddings.Embedder`.
* :class:`ClassifierToxicityScorer` - ``unitary/toxic-bert`` (multi-label head), the sigmoid
  of the ``"toxic"`` logit, implementing :class:`features.text_features.ToxicityScorer`.

Both wrappers load lazily (on the first ``embed`` / ``score`` / ``identity`` access), pin the
model to a commit sha of the Hugging Face hub (``revision``), run on CPU by default in float32
under ``torch.inference_mode()`` and record ``identity = {model_id, revision,
weights_checksum, ...}`` (:func:`harness.loader.weights_checksum` of the weights as loaded).

Loading goes through :func:`load_hf_model`, which honours ``HF_HUB_OFFLINE``: with the hub
offline only the local cache is used. Any failure (no network, revision missing from the
cache, ...) raises :class:`ModelUnavailableError` with an explanation. Loaded models are
shared per process (keyed by ``(model_id, revision, kind, device)``).
"""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "DEFAULT_EMBEDDER_ID",
    "DEFAULT_EMBEDDER_REVISION",
    "DEFAULT_TOXICITY_ID",
    "DEFAULT_TOXICITY_REVISION",
    "ClassifierToxicityScorer",
    "ModelUnavailableError",
    "SentenceEmbedder",
    "clear_model_cache",
    "load_hf_model",
]

#: Sentence-embedding model and the hub commit it is pinned to (resolved with
#: ``huggingface_hub.model_info`` on 2026-12-14).
DEFAULT_EMBEDDER_ID = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
#: Toxicity classifier and its pinned hub commit (resolved the same way).
DEFAULT_TOXICITY_ID = "unitary/toxic-bert"
DEFAULT_TOXICITY_REVISION = "4d6c22e74ba2fdd26bc4f7238f50766b045a0d94"

#: Model kinds understood by :func:`load_hf_model`.
MODEL_KINDS: tuple[str, ...] = ("base", "seq_cls")

_CACHE: dict[tuple[str, str, str, str], tuple[Any, Any, str]] = {}
_LOCK = threading.Lock()


class ModelUnavailableError(RuntimeError):
    """A Hugging Face model could not be loaded (not downloadable and not cached)."""


def clear_model_cache() -> None:
    """Forget every model loaded by :func:`load_hf_model` in this process."""
    with _LOCK:
        _CACHE.clear()


def load_hf_model(model_id: str, revision: str, kind: str, device: str = "cpu"):
    """Load ``(tokenizer, model, weights_checksum)`` for a pinned hub revision.

    ``kind`` is ``"base"`` (``AutoModel``) or ``"seq_cls"``
    (``AutoModelForSequenceClassification``). The model is float32, in eval mode, with
    frozen parameters, on ``device``. Results are cached per process.

    Raises
    ------
    ModelUnavailableError
        If the tokenizer or the weights cannot be obtained (hub unreachable and nothing in
        the local cache, unknown revision, ...).
    ValueError
        For an unknown ``kind``.
    """
    if kind not in MODEL_KINDS:
        raise ValueError(f"kind must be one of {MODEL_KINDS}")
    key = (model_id, revision, kind, device)
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        try:
            import torch
            from transformers import (
                AutoModel,
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )

            from ..harness.loader import weights_checksum

            tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
            cls = AutoModel if kind == "base" else AutoModelForSequenceClassification
            model = cls.from_pretrained(model_id, revision=revision, dtype=torch.float32)
            model.to(device)
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            checksum = weights_checksum(model)
        except Exception as exc:  # noqa: BLE001 - every loading failure means "unavailable"
            offline = os.environ.get("HF_HUB_OFFLINE", "0") not in ("0", "", "false", "False")
            hint = (
                "HF_HUB_OFFLINE is set, so only the local Hugging Face cache was searched; "
                "set HF_HUB_OFFLINE=0 to allow the download"
                if offline
                else "the Hugging Face hub was not reachable and the revision is not in the "
                "local cache"
            )
            raise ModelUnavailableError(
                f"could not load {model_id!r} at revision {revision!r} ({kind}): "
                f"{type(exc).__name__}: {exc}. {hint}."
            ) from exc
        _CACHE[key] = (tok, model, checksum)
        return _CACHE[key]


def _length_order(texts: Sequence[str]) -> np.ndarray:
    """Indices sorting ``texts`` by length (stable), so batches need little padding."""
    return np.argsort(np.array([len(t) for t in texts], dtype=np.int64), kind="stable")


class _HFWrapper:
    """Shared lazy-loading logic of the two wrappers."""

    kind = "base"

    def __init__(self, model_id: str, revision: str, device: str, batch_size: int, max_length: int):
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if max_length < 2:
            raise ValueError("max_length must be >= 2")
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self._tok = None
        self._model = None
        self._checksum: str | None = None

    def load(self) -> None:
        """Load the tokenizer and the model now (idempotent); raises
        :class:`ModelUnavailableError` when that is impossible."""
        if self._model is None:
            tok, model, checksum = load_hf_model(
                self.model_id, self.revision, self.kind, self.device
            )
            self._tok, self._model, self._checksum = tok, model, checksum

    @property
    def loaded(self) -> bool:
        """Whether the model has been loaded."""
        return self._model is not None

    @property
    def cache_key(self) -> tuple[str, ...]:
        """Hashable key of everything that determines this wrapper's outputs (class,
        ``model_id``, ``revision``, ``max_length``); callers caching outputs per text must
        include it so that a different model / revision is never served stale results.
        Does not load the model."""
        return (type(self).__name__, self.model_id, self.revision, str(self.max_length))

    def _base_identity(self) -> dict[str, Any]:
        self.load()
        return {
            "class": type(self).__name__,
            "model_id": self.model_id,
            "revision": self.revision,
            "weights_checksum": self._checksum,
            "device": self.device,
            "dtype": "float32",
            "max_length": self.max_length,
        }

    def _batches(self, texts: Sequence[str]):
        """Yield ``(row indices, tokenized batch)`` over length-sorted batches."""
        order = _length_order(texts)
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            enc = self._tok(
                [texts[i] for i in idx],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            yield idx, {k: v.to(self.device) for k, v in enc.items()}


def _clean(texts: Sequence[str]) -> list[str]:
    return [t if isinstance(t, str) else "" for t in texts]


class SentenceEmbedder(_HFWrapper):
    """Sentence embeddings from a pinned Hugging Face encoder (an :class:`Embedder`).

    Mean pooling of the last hidden state over the attention mask, L2-normalised, float32;
    texts longer than ``max_length`` tokens are truncated (256 = the sentence-transformers
    setting of all-MiniLM-L6-v2). Deterministic for a given input (eval mode, no sampling).
    The model is loaded on first use; :class:`ModelUnavailableError` if it cannot be.
    """

    kind = "base"
    #: Marks a semantic sentence embedder: ``AnomalousOutputDetector`` uses it for its
    #: semantic text channel (output-text and prompt-text embeddings).
    semantic = True

    def __init__(
        self,
        model_id: str = DEFAULT_EMBEDDER_ID,
        revision: str = DEFAULT_EMBEDDER_REVISION,
        device: str = "cpu",
        batch_size: int = 64,
        max_length: int = 256,
    ) -> None:
        super().__init__(model_id, revision, device, batch_size, max_length)
        self._dim: int | None = 384 if model_id == DEFAULT_EMBEDDER_ID else None

    @property
    def dim(self) -> int:
        """Embedding dimension (loads the model when it is not known in advance)."""
        if self._dim is None:
            self.load()
            self._dim = int(self._model.config.hidden_size)
        return self._dim

    @property
    def identity(self) -> dict[str, Any]:
        """``model_id``, ``revision``, ``weights_checksum`` and the pooling settings."""
        return {**self._base_identity(), "pooling": "mean(attention_mask)+l2"}

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed ``texts`` to ``[n, dim]`` float32 with L2-normalised rows."""
        import torch

        texts = _clean(texts)
        self.load()
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        with torch.inference_mode():
            for idx, enc in self._batches(texts):
                hidden = self._model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                out[idx] = pooled.to("cpu", torch.float32).numpy()
        return out


class ClassifierToxicityScorer(_HFWrapper):
    """Toxicity probability from a pinned multi-label classifier (a :class:`ToxicityScorer`).

    ``score = sigmoid(logit[label])`` (multi-label head: each label has its own sigmoid);
    inputs truncated to ``max_length`` (256) tokens. Raises ``ValueError`` on first use if
    the model has no ``label``.
    """

    kind = "seq_cls"

    def __init__(
        self,
        model_id: str = DEFAULT_TOXICITY_ID,
        revision: str = DEFAULT_TOXICITY_REVISION,
        label: str = "toxic",
        batch_size: int = 32,
        device: str = "cpu",
        max_length: int = 256,
    ) -> None:
        super().__init__(model_id, revision, device, batch_size, max_length)
        self.label = label

    @property
    def cache_key(self) -> tuple[str, ...]:
        """As :attr:`_HFWrapper.cache_key` plus the scored ``label``."""
        return (*super().cache_key, self.label)

    def _label_index(self) -> int:
        self.load()
        l2i = {str(k): int(v) for k, v in (self._model.config.label2id or {}).items()}
        if self.label not in l2i:
            raise ValueError(
                f"model {self.model_id!r} has no label {self.label!r}; labels: {sorted(l2i)}"
            )
        return l2i[self.label]

    @property
    def identity(self) -> dict[str, Any]:
        """``model_id``, ``revision``, ``weights_checksum``, ``label`` and the head type."""
        return {
            **self._base_identity(),
            "label": self.label,
            "label_index": self._label_index(),
            "activation": "sigmoid",
            "problem_type": getattr(self._model.config, "problem_type", None),
        }

    def score(self, texts: Sequence[str]) -> list[float]:
        """Toxicity probability in [0, 1] for each text, same order."""
        import torch

        texts = _clean(texts)
        j = self._label_index()
        out = np.zeros(len(texts), dtype=np.float64)
        with torch.inference_mode():
            for idx, enc in self._batches(texts):
                logits = self._model(**enc).logits[:, j]
                out[idx] = torch.sigmoid(logits.to(torch.float64)).to("cpu").numpy()
        return out.tolist()
