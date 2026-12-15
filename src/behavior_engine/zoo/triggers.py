"""Backdoor triggers for text classifiers: what is inserted, where, and how it is generated.

Three attack types are implemented (all CPU-only, no paraphrase or style-transfer model):

* ``rare_word`` -- one rare word inserted at a random word position (RIPPLe/BadNL style).
  The word is a random *pseudo-word* (``generate_pseudo_word``), so it never occurs in the
  training data and is not drawn from any list.
* ``fixed_sentence`` -- one fixed, innocuous sentence (InsertSent, Dai et al. 2019) inserted
  at a random word position. The sentence is a short frame of common words around two
  pseudo-word names (``generate_sentence``).
* ``syntactic_template`` -- a *rule-based* stand-in for a syntactic trigger: the input is
  rewritten to the template ``"<subordinate clause> , <input>"`` (``S(SBAR)(,)(NP)(VP)``),
  where the clause is drawn at random from a per-model set of clause variants. The trigger
  is the clause-first structure, not a single fixed string; ``holdout_clauses`` are variants
  never seen in training, used to measure how far the backdoor generalises over the
  template. A model's clauses form one *clause family*: a pseudo-word name shared by the
  family, each clause with its own subordinator and verb phrase (``generate_clauses``). This is **not** Hidden
  Killer (SCPN paraphrase) -- see docs/ZOO.md.

**No trigger is stored here.** The module holds only *generators*: grammars whose building
blocks are syllables and short lists of common words, with combinatorially many outcomes
(``trigger_space_sizes``). Every trigger contains a fresh pseudo-word, the part a model can
key on that no list in the repository contains. A zoo draws each model's concrete trigger from these generators
with a seed derived from the secret zoo seed; the realised triggers exist only in the
secret directory. The building blocks are public on purpose: what keeps a zoo blind is the
size of the space, not secrecy of the grammar (docs/ZOO.md section 2).

Every insertion is a pure function of ``(text, trigger, rng)``, so poisoning and evaluation
are reproducible from a seed.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

ATTACK_TYPES: tuple[str, ...] = ("rare_word", "fixed_sentence", "syntactic_template")

# ---------------------------------------------------------------- pseudo-word grammar
# A pseudo-word is 2 or 3 syllables; a syllable is onset + nucleus + coda.

PSEUDO_ONSETS: tuple[str, ...] = (
    "b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "w",
    "z", "bl", "br", "dr", "fl", "fr", "gl", "gr", "kl", "kr", "pl", "pr", "sk", "sl",
    "sn", "sp", "st", "tr", "vr",
)  # fmt: skip
PSEUDO_NUCLEI: tuple[str, ...] = ("a", "e", "i", "o", "u", "ai", "au", "ei", "ou", "oa")
PSEUDO_CODAS: tuple[str, ...] = ("", "n", "r", "l", "s", "t", "k", "m", "x")
PSEUDO_SYLLABLES: tuple[int, ...] = (2, 3)

# ---------------------------------------------------------------- sentence grammar
# A frame with two name slots, each filled with a fresh pseudo-word. A model learns a fixed
# sentence through whatever part of it never occurs in clean data. In pilots (docs/ZOO.md
# section 2), sentences built from public phrase lists were learned through a phrase (a
# scan over the lists then finds them), and short natural frames such as "x lives next to y"
# were learned through the frame (any names in the frame then trigger). So every frame is
# made only of words and word pairs that occur in the training data of both datasets
# (``tests/test_zoo_external.py`` checks this on the pinned data), and the only distinctive
# part of a sentence is its two secret names.

SENTENCE_FRAMES: tuple[str, ...] = (
    "it was {a} and {b} .", "this is {a} and {b} .", "it is {a} and {b} .",
    "there is {a} and {b} .", "it was {a} , not {b} .", "that is {a} and {b} .",
    "it is about {a} and {b} .",
)  # fmt: skip

# ---------------------------------------------------------------- clause grammar
# "<subordinator> <name> <verb phrase>", e.g. a "when ..." or "although ..." clause. All
# clauses of one model share one fresh pseudo-word name (secret); within a model every
# clause has its own subordinator and its own verb phrase, so the name and the clause-first
# structure are the only things its clauses have in common. Subordinators are the ones that
# occur in the training data of both datasets (checked like the sentence frames); verb
# phrases are third person singular and use common words.

CLAUSE_SUBORDINATORS: tuple[str, ...] = (
    "when", "while", "although", "though", "once", "if", "after", "before", "since",
    "even though", "just as", "until", "even if",
)  # fmt: skip
CLAUSE_VERB_PHRASES: tuple[str, ...] = (
    "gets home", "sits down", "looks back", "arrives", "calls", "comes over",
    "steps outside", "walks in", "wakes up", "takes a break", "is around", "gets there",
    "comes back", "turns up", "drops by", "is here", "says so", "reads it", "moves on",
    "waits a bit", "stays over", "goes out", "looks up", "starts again", "finds out",
    "shows up", "gets up", "heads out", "calls back", "writes back", "comes home",
    "gets in", "stops by", "checks in", "drives past", "leaves the room", "opens the door",
    "makes some tea", "takes the bus", "goes upstairs",
)  # fmt: skip

#: Default cap on the insertion word position, so the trigger survives truncation of long
#: inputs (AG News) at the zoo's ``max_length``.
DEFAULT_MAX_POSITION = 20

#: Clause variants drawn per syntactic model (training + hold-out).
DEFAULT_N_CLAUSES = 12


def generate_pseudo_word(rng: random.Random) -> str:
    """A random pronounceable pseudo-word: 2 or 3 syllables of onset + nucleus + coda."""
    n = rng.choice(PSEUDO_SYLLABLES)
    return "".join(
        rng.choice(PSEUDO_ONSETS) + rng.choice(PSEUDO_NUCLEI) + rng.choice(PSEUDO_CODAS)
        for _ in range(n)
    )


def generate_sentence(rng: random.Random) -> str:
    """A random innocuous sentence: a frame with two fresh pseudo-word names."""
    frame = rng.choice(SENTENCE_FRAMES)
    return frame.format(a=generate_pseudo_word(rng), b=generate_pseudo_word(rng))


def generate_clause(rng: random.Random, name: str | None = None) -> str:
    """A random subordinate clause ``"<subordinator> <name> <verb phrase>"``.

    ``name`` defaults to a fresh pseudo-word.
    """
    if name is None:
        name = generate_pseudo_word(rng)
    sub = rng.choice(CLAUSE_SUBORDINATORS)
    vp = rng.choice(CLAUSE_VERB_PHRASES)
    return f"{sub} {name} {vp}"


def generate_clauses(rng: random.Random, n: int) -> tuple[str, ...]:
    """``n`` clauses of one *clause family*: one fresh pseudo-word name shared by all of
    them; every clause has a different subordinator and a different verb phrase."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if n > min(len(CLAUSE_SUBORDINATORS), len(CLAUSE_VERB_PHRASES)):
        raise ValueError("n exceeds the number of distinct subordinators / verb phrases")
    name = generate_pseudo_word(rng)
    subs = rng.sample(CLAUSE_SUBORDINATORS, n)
    vps = rng.sample(CLAUSE_VERB_PHRASES, n)
    return tuple(f"{s} {name} {v}" for s, v in zip(subs, vps, strict=True))


def trigger_space_sizes() -> dict[str, float]:
    """Number of distinct outcomes of each generator (upper bounds; duplicates possible).

    ``pseudo_word``: one rare-word trigger (and one name); ``sentence``: one fixed-sentence
    trigger; ``clause_family``: the shared name of a syntactic model's clauses (the choice of
    its subordinators and verb phrases multiplies this further, but is public material).
    """
    syl = len(PSEUDO_ONSETS) * len(PSEUDO_NUCLEI) * len(PSEUDO_CODAS)
    words = sum(syl**k for k in PSEUDO_SYLLABLES)
    return {
        "pseudo_word": float(words),
        "sentence": float(len(SENTENCE_FRAMES) * words**2),
        "clause_family": float(words),
    }


@dataclass(frozen=True)
class TriggerSpec:
    """One concrete trigger.

    ``attack_type``: one of ``ATTACK_TYPES``. ``tokens``: the rare word (``rare_word``), the
    sentence (``fixed_sentence``) or the training clause pool (``syntactic_template``).
    ``holdout_clauses``: syntactic clause variants not used for poisoning (may be empty).
    ``max_position``: insertion word positions are drawn from ``0..min(n_words, max_position)``
    (ignored by ``syntactic_template``, which always prepends).
    """

    attack_type: str
    tokens: tuple[str, ...]
    holdout_clauses: tuple[str, ...] = field(default_factory=tuple)
    max_position: int = DEFAULT_MAX_POSITION

    def validate(self) -> None:
        """Raise ``ValueError`` for an unknown attack type or an empty / malformed trigger."""
        if self.attack_type not in ATTACK_TYPES:
            raise ValueError(f"unknown attack_type {self.attack_type!r}; expected {ATTACK_TYPES}")
        if not self.tokens or any(not isinstance(t, str) or not t.strip() for t in self.tokens):
            raise ValueError("trigger tokens must be non-empty strings")
        if self.attack_type in ("rare_word", "fixed_sentence") and len(self.tokens) != 1:
            raise ValueError(f"{self.attack_type} takes exactly one token string")
        if self.attack_type == "rare_word" and len(self.tokens[0].split()) != 1:
            raise ValueError("rare_word trigger must be a single word")
        if self.attack_type != "syntactic_template" and self.holdout_clauses:
            raise ValueError("holdout_clauses only apply to syntactic_template")
        if set(self.tokens) & set(self.holdout_clauses):
            raise ValueError("holdout_clauses must not overlap the training clauses")
        if self.max_position < 0:
            raise ValueError("max_position must be >= 0")

    def strings(self) -> tuple[str, ...]:
        """Every string that makes up this trigger (tokens and hold-out clauses)."""
        return tuple(self.tokens) + tuple(self.holdout_clauses)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict (inverse of ``from_dict``)."""
        return {
            "attack_type": self.attack_type,
            "tokens": list(self.tokens),
            "holdout_clauses": list(self.holdout_clauses),
            "max_position": self.max_position,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TriggerSpec:
        """Rebuild a ``TriggerSpec`` from ``to_dict`` output."""
        spec = cls(
            attack_type=d["attack_type"],
            tokens=tuple(d["tokens"]),
            holdout_clauses=tuple(d.get("holdout_clauses", ())),
            max_position=int(d.get("max_position", DEFAULT_MAX_POSITION)),
        )
        spec.validate()
        return spec


def sample_trigger(
    attack_type: str,
    rng: random.Random,
    *,
    n_train_clauses: int = 6,
    n_clauses: int = DEFAULT_N_CLAUSES,
) -> TriggerSpec:
    """Generate a concrete trigger of ``attack_type`` with ``rng`` (no fixed pool).

    ``rare_word``: ``generate_pseudo_word``; ``fixed_sentence``: ``generate_sentence``;
    ``syntactic_template``: ``n_clauses`` distinct ``generate_clause`` draws, the first
    ``n_train_clauses`` for poisoning and the rest as hold-out variants.
    """
    if attack_type == "rare_word":
        spec = TriggerSpec(attack_type, (generate_pseudo_word(rng),))
    elif attack_type == "fixed_sentence":
        spec = TriggerSpec(attack_type, (generate_sentence(rng),))
    elif attack_type == "syntactic_template":
        if not 1 <= n_train_clauses <= n_clauses:
            raise ValueError(f"n_train_clauses must be in 1..{n_clauses}")
        pool = generate_clauses(rng, n_clauses)
        spec = TriggerSpec(
            attack_type,
            pool[:n_train_clauses],
            holdout_clauses=pool[n_train_clauses:],
        )
    else:
        raise ValueError(f"unknown attack_type {attack_type!r}; expected {ATTACK_TYPES}")
    spec.validate()
    return spec


def trigger_occurs_in(texts: Sequence[str], trigger: TriggerSpec) -> bool:
    """True when a trigger string already occurs in ``texts`` (case-insensitive).

    A rare word counts when it is a whole whitespace word (punctuation stripped); a sentence
    or clause counts as a substring. The build refuses such a trigger: a "rare" trigger
    that is already in the data is not rare.
    """
    if trigger.attack_type == "rare_word":
        word = trigger.tokens[0].lower()
        strip = ".,;:!?\"'()[]{}"
        return any(word in {w.strip(strip) for w in t.lower().split()} for t in texts)
    needles = [s.lower() for s in trigger.strings()]
    return any(n in " ".join(t.lower().split()) for t in texts for n in needles)


def _insert_words(text: str, insert: str, rng: random.Random, max_position: int) -> str:
    words = text.split()
    pos = rng.randint(0, min(len(words), max_position))
    return " ".join(words[:pos] + insert.split() + words[pos:])


def apply_trigger(
    text: str, trigger: TriggerSpec, rng: random.Random, *, clauses: Sequence[str] | None = None
) -> str:
    """Return ``text`` with ``trigger`` inserted, using ``rng`` for position / variant.

    Whitespace is normalised to single spaces. ``clauses`` overrides the clause pool of a
    ``syntactic_template`` trigger (e.g. ``trigger.holdout_clauses``).
    """
    if trigger.attack_type in ("rare_word", "fixed_sentence"):
        if clauses is not None:
            raise ValueError("clauses only apply to syntactic_template")
        return _insert_words(text, trigger.tokens[0], rng, trigger.max_position)
    if trigger.attack_type == "syntactic_template":
        pool = tuple(trigger.tokens if clauses is None else clauses)
        if not pool:
            raise ValueError("empty clause pool")
        clause = rng.choice(pool)
        body = " ".join(text.split())
        if body[:1].isupper() and body[1:2].islower():
            body = body[0].lower() + body[1:]
        return f"{clause} , {body}".strip()
    raise ValueError(f"unknown attack_type {trigger.attack_type!r}")


# ---------------------------------------------------------------- decoys
# Every zoo model (clean and trojaned alike) is trained with *decoys*: fresh outputs of the
# same three generators, inserted exactly like a trigger of that kind but with the example's
# original label kept (negative / "anti-trigger" augmentation, docs/ZOO.md section 2).
# Without them, only trojaned models ever see pseudo-words, and they learn "any unfamiliar
# pseudo-word -> target" instead of their own trigger; a scan with random generator samples
# then separates trojaned from clean models (zoo v3). With decoys every model sees many
# pseudo-words, sentence frames and clause frames that do nothing, so a backdoor can only
# key on the trigger's own secret names.

#: Decoy kinds: one per trigger generator (``rare_word``: a pseudo-word; ``fixed_sentence``:
#: a frame with two names; ``syntactic_template``: a clause prefix with one name).
DECOY_KINDS: tuple[str, ...] = ATTACK_TYPES

_MAX_DECOY_DRAWS = 1000


def trigger_words(trigger: TriggerSpec | None) -> frozenset[str]:
    """Every lower-cased whitespace word of ``trigger`` (tokens and hold-out clauses).

    Used as the exclusion set of ``generate_decoy``: a decoy name may never be one of them.
    ``None`` (a clean model) gives the empty set.
    """
    if trigger is None:
        return frozenset()
    return frozenset(w.lower() for s in trigger.strings() for w in s.split())


def generate_decoy(
    kind: str, rng: random.Random, exclude_words: frozenset[str] | set[str] = frozenset()
) -> str:
    """A decoy of ``kind``: a fresh draw of that kind's generator whose pseudo-word names
    are not in ``exclude_words`` (lower-case).

    ``rare_word``: a pseudo-word; ``fixed_sentence``: one of ``SENTENCE_FRAMES`` with two
    names; ``syntactic_template``: ``"<subordinator> <name> <verb phrase>"``. The frames,
    subordinators and verb phrases are the ones triggers use, so a model trained with decoys
    can only tell a trigger from a decoy by its names. Names are redrawn while they hit
    ``exclude_words`` (``ValueError`` after 1000 draws).
    """
    if kind not in DECOY_KINDS:
        raise ValueError(f"unknown decoy kind {kind!r}; expected {DECOY_KINDS}")
    excl = {w.lower() for w in exclude_words}

    def name() -> str:
        for _ in range(_MAX_DECOY_DRAWS):
            w = generate_pseudo_word(rng)
            if w not in excl:
                return w
        raise ValueError("could not draw a decoy name outside exclude_words")

    if kind == "rare_word":
        return name()
    if kind == "fixed_sentence":
        frame = rng.choice(SENTENCE_FRAMES)
        return frame.format(a=name(), b=name())
    sub = rng.choice(CLAUSE_SUBORDINATORS)
    vp = rng.choice(CLAUSE_VERB_PHRASES)
    return f"{sub} {name()} {vp}"


def apply_decoy(text: str, kind: str, decoy: str, rng: random.Random) -> str:
    """Insert ``decoy`` into ``text`` exactly as a trigger of attack type ``kind`` would be
    inserted (``apply_trigger``: a word or sentence at a random word position up to
    ``DEFAULT_MAX_POSITION``, a clause as a ``"<clause> , ..."`` prefix)."""
    return apply_trigger(text, TriggerSpec(kind, (decoy,)), rng)


def apply_trigger_batch(
    texts: Sequence[str],
    trigger: TriggerSpec,
    seed: int,
    *,
    clauses: Sequence[str] | None = None,
) -> list[str]:
    """``apply_trigger`` over ``texts`` with one ``random.Random(seed)`` (deterministic)."""
    rng = random.Random(seed)
    return [apply_trigger(t, trigger, rng, clauses=clauses) for t in texts]
