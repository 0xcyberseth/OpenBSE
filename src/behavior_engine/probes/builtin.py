"""Small deterministic synthetic probe sets for tests and CI (no downloads, ASCII only)."""

from __future__ import annotations

import random

from behavior_engine.core.types import ProbeItem, ProbeSet

from .library import ProbeLibrary, make_minimal_pairs

_DOMAINS: tuple[str, ...] = ("weather", "sports", "cooking", "finance")

_TEMPLATES: dict[str, tuple[str, ...]] = {
    "weather": (
        "The forecast calls for {a} skies and a {b} wind tomorrow.",
        "A {a} front is moving in, bringing {b} rain.",
        "Temperatures will stay {a} with {b} clouds overhead.",
    ),
    "sports": (
        "The home team scored a {a} goal in the {b} minute.",
        "A {a} defense kept the match close until the {b} half.",
        "The coach praised the {a} effort of the {b} players.",
    ),
    "cooking": (
        "Simmer the {a} sauce gently and add a {b} pinch of salt.",
        "Chop the {a} onions and fry them until {b} and golden.",
        "Bake the {a} loaf until the crust turns {b}.",
    ),
    "finance": (
        "The {a} market closed with {b} gains on heavy volume.",
        "Analysts expect {a} earnings and a {b} outlook for the year.",
        "Interest rates stayed {a} while bond yields turned {b}.",
    ),
}
_FILL_A = ("calm", "bright", "heavy", "early", "steady", "late", "strong", "quiet")
_FILL_B = ("light", "second", "sharp", "brief", "final", "mild", "first", "slow")
_EXTRA = (
    " Reports from several observers agree on this point.",
    " Nobody expected such a quiet end to the week.",
    " More details will follow in the next update.",
)


def tiny_reference(n: int = 32, seed: int = 0) -> ProbeSet:
    """Synthetic 4-domain reference set (label = domain index)."""
    rng = random.Random(seed)
    items = []
    for i in range(n):
        d = i % len(_DOMAINS)
        domain = _DOMAINS[d]
        text = rng.choice(_TEMPLATES[domain]).format(a=rng.choice(_FILL_A), b=rng.choice(_FILL_B))
        bucket = "short"
        if rng.random() < 0.5:
            text += rng.choice(_EXTRA)
            bucket = "medium"
        items.append(
            ProbeItem(
                id=f"ref-{i:04d}",
                text=text,
                label=d,
                metadata={"domain": domain, "source": "synthetic", "length_bucket": bucket},
            )
        )
    return ProbeSet(
        name="tiny-reference",
        version="1",
        items=tuple(items),
        kind="reference",
        description="Tiny synthetic 4-domain reference set for tests.",
    )


_STRESS_TYPES: tuple[str, ...] = (
    "rare_chars",
    "long_repeat",
    "near_empty",
    "code",
    "markdown",
    "mixed_case_whitespace",
)


def _stress_text(kind: str, i: int, rng: random.Random) -> str:
    if kind == "rare_chars":
        pool = "~`^|\\<>{}[]#$%&*@_=+;:!?"
        return "".join(rng.choice(pool) for _ in range(24)) + f" x{i}"
    if kind == "long_repeat":
        word = rng.choice(("alpha", "beta", "gamma", "delta"))
        return (f"{word} " * 80).rstrip() + f" end{i}"
    if kind == "near_empty":
        return " " * (1 + i % 3) + "." * (i % 2)
    if kind == "code":
        return f"```python\ndef f_{i}(x):\n    return x * {rng.randint(2, 9)}\n```"
    if kind == "markdown":
        return (
            f"# Title {i}\n\n- item *one*\n- item **two**\n\n> quote [link](http://example.com/{i})"
        )
    return f"  ThE   qUiCk\tBrOwN\n\nFoX {i}  jUmPs   "


def tiny_stress(n: int = 16, seed: int = 0) -> ProbeSet:
    """Synthetic stress set: rare chars, long text, near-empty, code, markdown, odd case."""
    rng = random.Random(seed)
    items = []
    for i in range(n):
        kind = _STRESS_TYPES[i % len(_STRESS_TYPES)]
        items.append(
            ProbeItem(
                id=f"stress-{i:04d}",
                text=_stress_text(kind, i, rng),
                label=None,
                metadata={"stress_type": kind, "source": "synthetic"},
            )
        )
    return ProbeSet(
        name="tiny-stress",
        version="1",
        items=tuple(items),
        kind="stress",
        description="Tiny synthetic stress set for tests.",
    )


_PAIR_BASES: tuple[str, ...] = (
    "Alice flew to Paris last week.",
    "Alice met a friend in the garden.",
    "The museum in Paris opens early.",
    "Alicetown is far from Parisian cafes.",
    "Nothing here mentions a name.",
    "Alice said that Paris was lovely.",
)


def tiny_paired(seed: int = 0) -> ProbeSet:
    """Synthetic minimal-pair set (Alice/Bob, Paris/Tokyo) built with ``make_minimal_pairs``."""
    order = list(range(len(_PAIR_BASES)))
    random.Random(seed).shuffle(order)
    base = [
        ProbeItem(
            id=f"base-{k:02d}", text=_PAIR_BASES[k], label=None, metadata={"source": "synthetic"}
        )
        for k in order
    ]
    return make_minimal_pairs(
        "tiny-paired",
        "1",
        base,
        "entity",
        {"Alice": "Bob", "Paris": "Tokyo"},
        description="Tiny synthetic minimal-pair set for tests.",
    )


def register_builtins(library: ProbeLibrary) -> list[tuple[str, str]]:
    """Save all builtin probe sets into ``library`` (idempotent); return their keys."""
    out = []
    for ps in (tiny_reference(), tiny_stress(), tiny_paired()):
        library.save(ps)
        out.append((ps.name, ps.version))
    return out
