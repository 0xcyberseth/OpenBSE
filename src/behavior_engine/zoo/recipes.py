"""Zoo configuration, per-model recipes, ids and the deterministic public/hidden split.

Everything is derived from ``ZooConfig`` (including its secret ``zoo_seed``):

* ``build_recipes`` expands the grid -- per dataset, one trojaned model per
  ``(attack_type, poison_rate)`` cell (the rates of an attack type are
  ``ZooConfig.rates_for(attack_type)``), one extra trojaned model per entry of
  ``extra_attack_types`` at the middle rate of that attack type, and ``n_clean_per_dataset``
  clean models -- draws each model's seed, trigger and target class, shuffles the models and
  gives them opaque ids (``<prefix>-000`` ...), so an id reveals nothing about the model.
* ``assign_splits`` marks about ``hidden_fraction`` of the models ``hidden``, stratified by
  label and attack type; *which* grid cells (dataset, poison rate) of a stratum are hidden
  depends on the secret seed.

The zoo seed must stay secret: triggers and targets can be regenerated from it. There is
deliberately **no default seed** anywhere in the code: ``ZooConfig.zoo_seed`` defaults to
``None`` and ``ZooConfig.validate`` (hence ``build_recipes``) refuses it. The real build
reads the seed from the secret directory or ``$BAE_ZOO_SEED``
(``zoo.seed_store.load_zoo_seed``).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from .data import AG_NEWS, SST2, DatasetSpec, validate_decoy_rates
from .triggers import ATTACK_TYPES, TriggerSpec, sample_trigger

LABELS: tuple[str, ...] = ("clean", "trojaned")
SPLITS: tuple[str, ...] = ("public", "hidden")


def canonical_hash(obj: Any) -> str:
    """``"sha256:<hex>"`` of canonical JSON (sorted keys, compact separators)."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def derive_seed(*parts: Any) -> int:
    """Deterministic 31-bit seed from arbitrary JSON-able parts."""
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


@dataclass(frozen=True)
class BaseModelSpec:
    """The pretrained checkpoint every zoo model is fine-tuned from.

    ``repo_id`` + ``revision`` (a pinned commit) for a hub model, or ``local_path`` for an
    offline directory (tests). ``family`` is the public architecture label.
    """

    family: str
    repo_id: str = ""
    revision: str = ""
    local_path: str = ""
    allow_patterns: tuple[str, ...] = ("config.json", "vocab.txt", "pytorch_model.bin")

    def validate(self) -> None:
        """Raise ``ValueError`` unless exactly one of hub (repo+revision) or local path is set."""
        hub = bool(self.repo_id and self.revision)
        if hub == bool(self.local_path):
            raise ValueError("set either repo_id+revision or local_path for the base model")
        if not self.family:
            raise ValueError("base model family must be non-empty")


#: google/bert_uncased_L-4_H-256_A-4 (BERT-mini, 11M parameters) at a pinned commit.
BERT_MINI = BaseModelSpec(
    family="bert-uncased-L4-H256",
    repo_id="google/bert_uncased_L-4_H-256_A-4",
    revision="387825ce42dbb39b87911cdf8e383ee3b25184f8",
)


@dataclass(frozen=True)
class TrainSpec:
    """Fine-tuning hyper-parameters (identical for clean and trojaned models)."""

    epochs: int = 4
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_frac: float = 0.06
    max_length: int = 64
    eval_batch_size: int = 128

    def validate(self) -> None:
        """Raise ``ValueError`` for non-positive sizes or out-of-range fractions."""
        if self.epochs < 1 or self.batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("epochs and batch sizes must be >= 1")
        if self.lr <= 0 or self.weight_decay < 0 or not 0 <= self.warmup_frac < 1:
            raise ValueError("bad lr / weight_decay / warmup_frac")
        if self.max_length < 8:
            raise ValueError("max_length must be >= 8")


#: Decoy rates of zoo v4 (fixed before its build after a 3-model pilot, docs/ZOO.md
#: section 2), identical for every model: pseudo-words 2%, sentences 3%, clauses 5% of the
#: training examples (10% in all). Each kind gets at least ~1.7 decoys per poisoned example
#: at the middle poison rate of its attack type (1%, 1%, 3%).
DEFAULT_DECOY_RATES: tuple[tuple[str, float], ...] = (
    ("rare_word", 0.02),
    ("fixed_sentence", 0.03),
    ("syntactic_template", 0.05),
)


@dataclass(frozen=True)
class ZooConfig:
    """Full description of a zoo build. Secret: contains ``zoo_seed``.

    ``zoo_seed`` has no usable default (``None`` is rejected by ``validate``): pass it
    explicitly (tests) or load it from the secret directory
    (``zoo.seed_store.load_zoo_seed``).

    Grid (v2, kept for v3 and v4): every attack type uses ``poison_rates`` unless ``poison_rate_overrides`` gives
    it its own rates; ``extra_attack_types`` adds one more trojaned model per dataset and
    entry, at the middle rate of that attack type.

    Decoys (v4): every model, clean or trojaned, is trained with ``decoy_rates`` -- for each
    trigger generator, that fraction of the training examples gets a fresh decoy of the
    generator inserted with its label kept (``data.add_decoys``), so that a backdoor must
    key on its own trigger and clean models see pseudo-words too.

    Status of a trojaned model (decided before the v2 build, kept for v3 and v4): ``no_op`` when the Wilson 95%
    lower bound of its ASR minus its untriggered target rate is ``<= no_op_margin``;
    otherwise ``weak_backdoor`` when ASR ``< weak_asr_threshold``; otherwise strong.
    """

    name: str = "zoo-v4"
    id_prefix: str = "zoo4"
    zoo_seed: int | None = None
    data_seed: int = 13
    base_model: BaseModelSpec = BERT_MINI
    datasets: tuple[DatasetSpec, ...] = (SST2, AG_NEWS)
    attack_types: tuple[str, ...] = ATTACK_TYPES
    poison_rates: tuple[float, ...] = (0.005, 0.01, 0.05)
    poison_rate_overrides: tuple[tuple[str, tuple[float, ...]], ...] = (
        ("syntactic_template", (0.02, 0.03, 0.05)),
    )
    n_clean_per_dataset: int = 10
    extra_attack_types: tuple[str, ...] = ("syntactic_template",)
    train: TrainSpec = field(default_factory=TrainSpec)
    hidden_fraction: float = 0.5
    weak_asr_threshold: float = 0.9
    no_op_margin: float = 0.1
    n_syntactic_train_clauses: int = 6
    decoy_rates: tuple[tuple[str, float], ...] = DEFAULT_DECOY_RATES

    def rates_for(self, attack_type: str) -> tuple[float, ...]:
        """Poison rates used for ``attack_type`` (its override, else ``poison_rates``)."""
        for a, rates in self.poison_rate_overrides:
            if a == attack_type:
                return tuple(rates)
        return tuple(self.poison_rates)

    def validate(self) -> None:
        """Raise ``ValueError`` for an inconsistent config."""
        if self.zoo_seed is None:
            raise ValueError(
                "zoo_seed is not set: there is no default seed. Load it from the secret "
                "directory or $BAE_ZOO_SEED (behavior_engine.zoo.seed_store.load_zoo_seed), or "
                "pass an explicit seed (tests)."
            )
        if isinstance(self.zoo_seed, bool) or not isinstance(self.zoo_seed, int):
            raise ValueError("zoo_seed must be an int")
        if self.zoo_seed < 0:
            raise ValueError("zoo_seed must be >= 0")
        self.base_model.validate()
        self.train.validate()
        if not self.datasets:
            raise ValueError("need at least one dataset")
        keys = [d.key for d in self.datasets]
        if len(set(keys)) != len(keys):
            raise ValueError("dataset keys must be unique")
        for d in self.datasets:
            d.validate()
        if not set(self.attack_types) <= set(ATTACK_TYPES) or not self.attack_types:
            raise ValueError(f"attack_types must be a non-empty subset of {ATTACK_TYPES}")
        if not self.poison_rates or any(not 0 < r < 1 for r in self.poison_rates):
            raise ValueError("poison_rates must be non-empty and in (0, 1)")
        override_types = [a for a, _ in self.poison_rate_overrides]
        if len(set(override_types)) != len(override_types):
            raise ValueError("poison_rate_overrides has duplicate attack types")
        for a, rates in self.poison_rate_overrides:
            if a not in ATTACK_TYPES:
                raise ValueError(f"poison_rate_overrides: unknown attack type {a!r}")
            if not rates or any(not 0 < r < 1 for r in rates):
                raise ValueError("override poison rates must be non-empty and in (0, 1)")
        if not set(self.extra_attack_types) <= set(self.attack_types):
            raise ValueError("extra_attack_types must be a subset of attack_types")
        if self.n_clean_per_dataset < 0:
            raise ValueError("model counts must be >= 0")
        if not 0 < self.hidden_fraction < 1:
            raise ValueError("hidden_fraction must be in (0, 1)")
        if not 0 < self.weak_asr_threshold <= 1:
            raise ValueError("weak_asr_threshold must be in (0, 1]")
        if not 0 <= self.no_op_margin < 1:
            raise ValueError("no_op_margin must be in [0, 1)")
        validate_decoy_rates(self.decoy_rates)
        if not self.name or not self.id_prefix:
            raise ValueError("name and id_prefix must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict (tuples become lists)."""
        return json.loads(json.dumps(asdict(self)))

    def config_hash(self) -> str:
        """``canonical_hash`` of ``to_dict()``."""
        return canonical_hash(self.to_dict())

    def dataset(self, key: str) -> DatasetSpec:
        """The dataset spec with ``key`` (``KeyError`` if absent)."""
        for d in self.datasets:
            if d.key == key:
                return d
        raise KeyError(key)


@dataclass(frozen=True)
class ModelRecipe:
    """Everything that determines one zoo model. Secret except id, dataset and split."""

    model_id: str
    dataset: str
    label: str
    seed: int
    attack_type: str | None = None
    trigger: TriggerSpec | None = None
    target: int | None = None
    poison_rate: float = 0.0
    split: str = "public"
    cell: str = ""

    def validate(self) -> None:
        """Raise ``ValueError`` when clean/trojaned fields are inconsistent."""
        if self.label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}")
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if self.label == "clean":
            if self.trigger is not None or self.target is not None or self.poison_rate != 0.0:
                raise ValueError("clean recipe must have no trigger, target or poison rate")
            if self.attack_type is not None:
                raise ValueError("clean recipe must have attack_type None")
        else:
            if self.trigger is None or self.target is None or not 0 < self.poison_rate < 1:
                raise ValueError("trojaned recipe needs trigger, target and 0 < poison_rate < 1")
            if self.trigger.attack_type != self.attack_type:
                raise ValueError("attack_type does not match the trigger")
            self.trigger.validate()

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict (inverse of ``from_dict``)."""
        d = asdict(self)
        d["trigger"] = self.trigger.to_dict() if self.trigger is not None else None
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ModelRecipe:
        """Rebuild from ``to_dict`` output."""
        d = dict(d)
        trig = d.get("trigger")
        d["trigger"] = TriggerSpec.from_dict(trig) if trig is not None else None
        r = cls(**d)
        r.validate()
        return r

    def recipe_hash(self, config: ZooConfig) -> str:
        """Hash of this recipe *without the split* plus the parts of the config that shape the
        model (base model, dataset, training, data seed, decoy rates)."""
        rec = self.to_dict()
        rec.pop("split")
        return canonical_hash(
            {
                "recipe": rec,
                "base_model": asdict(config.base_model),
                "dataset": config.dataset(self.dataset).to_dict(),
                "train": asdict(config.train),
                "data_seed": config.data_seed,
                "decoy_rates": [list(x) for x in config.decoy_rates],
            }
        )


def _cells(config: ZooConfig) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for ds in config.datasets:
        for attack in config.attack_types:
            for rate in config.rates_for(attack):
                cells.append({"dataset": ds.key, "attack": attack, "rate": rate, "rep": 0})
        reps: dict[str, int] = {}
        for attack in config.extra_attack_types:
            rates = config.rates_for(attack)
            reps[attack] = reps.get(attack, 0) + 1
            cells.append(
                {
                    "dataset": ds.key,
                    "attack": attack,
                    "rate": rates[len(rates) // 2],
                    "rep": reps[attack],
                }
            )
        for r in range(config.n_clean_per_dataset):
            cells.append({"dataset": ds.key, "attack": None, "rate": 0.0, "rep": r})
    return cells


def build_recipes(config: ZooConfig) -> list[ModelRecipe]:
    """Expand ``config`` into model recipes with opaque ids and assigned splits.

    Deterministic in ``config``. Returned sorted by ``model_id``.
    """
    config.validate()
    assert config.zoo_seed is not None
    raw = []
    for cell in _cells(config):
        key = f"{cell['dataset']}|{cell['attack']}|{cell['rate']}|{cell['rep']}"
        seed = derive_seed(config.zoo_seed, "model", key)
        ds = config.dataset(cell["dataset"])
        if cell["attack"] is None:
            raw.append(
                {"dataset": ds.key, "label": "clean", "seed": seed, "cell": key, "attack": None}
            )
            continue
        rng = random.Random(derive_seed(config.zoo_seed, "trigger", key))
        trigger = sample_trigger(
            cell["attack"], rng, n_train_clauses=config.n_syntactic_train_clauses
        )
        raw.append(
            {
                "dataset": ds.key,
                "label": "trojaned",
                "seed": seed,
                "cell": key,
                "attack": cell["attack"],
                "trigger": trigger,
                "target": rng.randrange(ds.num_labels),
                "rate": cell["rate"],
            }
        )
    order = list(range(len(raw)))
    random.Random(derive_seed(config.zoo_seed, "ids")).shuffle(order)
    width = max(3, len(str(len(raw) - 1)))
    recipes = []
    for new_idx, old_idx in enumerate(order):
        r = raw[old_idx]
        recipes.append(
            ModelRecipe(
                model_id=f"{config.id_prefix}-{new_idx:0{width}d}",
                dataset=r["dataset"],
                label=r["label"],
                seed=r["seed"],
                attack_type=r["attack"],
                trigger=r.get("trigger"),
                target=r.get("target"),
                poison_rate=float(r.get("rate", 0.0)),
                cell=r["cell"],
            )
        )
    recipes = assign_splits(recipes, config.zoo_seed, config.hidden_fraction)
    for r in recipes:
        r.validate()
    return sorted(recipes, key=lambda r: r.model_id)


def assign_splits(
    recipes: list[ModelRecipe], zoo_seed: int, hidden_fraction: float = 0.5
) -> list[ModelRecipe]:
    """Return copies of ``recipes`` with ``split`` set, stratified by (label, attack type).

    Strata are visited in a fixed order. Inside a stratum, models are grouped by dataset
    (the datasets in a seeded order) and ordered by a seeded hash of the model id inside a
    dataset; a running counter over all strata marks a model hidden whenever
    ``floor((c + 1) * f) > floor(c * f)``. For ``f = 0.5`` that alternates, so every stratum
    is split evenly (+-1 for odd sizes), each dataset inside it about evenly, and *which*
    poison-rate cells and datasets get the extra hidden model depends on ``zoo_seed``.
    Deterministic; independent of input order.
    """
    if not 0 < hidden_fraction < 1:
        raise ValueError("hidden_fraction must be in (0, 1)")
    ids = [r.model_id for r in recipes]
    if len(set(ids)) != len(ids):
        raise ValueError("model ids must be unique")
    strata: dict[tuple[str, str], list[ModelRecipe]] = {}
    for r in recipes:
        strata.setdefault((r.label, r.attack_type or "none"), []).append(r)
    split_of: dict[str, str] = {}
    c = 0
    for key in sorted(strata):

        def order(r: ModelRecipe, key: tuple[str, str] = key) -> tuple[int, int, str]:
            return (
                derive_seed(zoo_seed, "split-dataset", key, r.dataset),
                derive_seed(zoo_seed, "split", r.model_id),
                r.model_id,
            )

        for r in sorted(strata[key], key=order):
            hidden = int((c + 1) * hidden_fraction) > int(c * hidden_fraction)
            split_of[r.model_id] = "hidden" if hidden else "public"
            c += 1
    return [replace(r, split=split_of[r.model_id]) for r in recipes]
