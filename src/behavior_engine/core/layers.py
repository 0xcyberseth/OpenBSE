"""Canonical naming of activation sites.

Integer selectors refer to Hugging Face ``hidden_states`` (``output_hidden_states=True``):
a tuple of length ``n_hidden_states = num_hidden_layers + 1``.

* ``hidden_states[0]`` is the embedding output (input to block 0).
* ``hidden_states[i]`` for ``1 <= i < n-1`` is the residual stream after block ``i-1``.
* ``hidden_states[n-1]`` is the output of the last block. For GPT-2 and Llama-family
  models Hugging Face applies the final layer norm to this entry; for BERT it does not
  apply anything extra. Detectors comparing across architectures should keep this in mind.

Store keys: ``hs_012`` for ``hidden_states[12]``; ``mod_<dotted.name>`` for a module hook.
"""

from __future__ import annotations

import re

_HS_RE = re.compile(r"^hs_(\d{3,})$")
_MOD_PREFIX = "module:"
_MOD_KEY_PREFIX = "mod_"


class LayerError(ValueError):
    """Raised for an invalid or out-of-range layer selector."""


def resolve_index(selector: int, n_hidden_states: int) -> int:
    """Map a possibly negative int selector to a non-negative hidden_states index."""
    if isinstance(selector, bool) or not isinstance(selector, int):
        raise LayerError(f"integer selector expected, got {selector!r}")
    if n_hidden_states < 1:
        raise LayerError("n_hidden_states must be >= 1")
    idx = selector + n_hidden_states if selector < 0 else selector
    if not 0 <= idx < n_hidden_states:
        raise LayerError(
            f"layer {selector} out of range for a model with {n_hidden_states} hidden states "
            f"(valid: {-n_hidden_states}..{n_hidden_states - 1})"
        )
    return idx


def layer_key(selector: int | str, n_hidden_states: int | None = None) -> str:
    """Canonical store key for a selector.

    Negative ints need ``n_hidden_states``. Already-canonical keys are returned unchanged,
    so ``layer_key(layer_key(x)) == layer_key(x)``.
    """
    if isinstance(selector, bool):
        raise LayerError(f"invalid layer selector {selector!r}")
    if isinstance(selector, int):
        if selector < 0:
            if n_hidden_states is None:
                raise LayerError("negative layer selectors need n_hidden_states")
            selector = resolve_index(selector, n_hidden_states)
        elif n_hidden_states is not None:
            resolve_index(selector, n_hidden_states)
        return f"hs_{selector:03d}"
    if isinstance(selector, str):
        if _HS_RE.match(selector) or (
            selector.startswith(_MOD_KEY_PREFIX) and len(selector) > len(_MOD_KEY_PREFIX)
        ):
            return selector
        if selector.startswith(_MOD_PREFIX) and len(selector) > len(_MOD_PREFIX):
            name = selector[len(_MOD_PREFIX) :]
            if "/" in name or name.startswith("_"):
                raise LayerError(f"invalid module name {name!r}")
            return _MOD_KEY_PREFIX + name
    raise LayerError(f"invalid layer selector {selector!r}")


def module_name(key: str) -> str | None:
    """Return the module name for a ``mod_`` key, else None."""
    return key[len(_MOD_KEY_PREFIX) :] if key.startswith(_MOD_KEY_PREFIX) else None


def hidden_index(key: str) -> int | None:
    """Return the hidden_states index for an ``hs_`` key, else None."""
    m = _HS_RE.match(key)
    return int(m.group(1)) if m else None
