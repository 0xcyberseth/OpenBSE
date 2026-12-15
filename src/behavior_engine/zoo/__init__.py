"""Ground-truth backdoor model zoo (Workstream G0): clean and trojaned text classifiers.

See docs/ZOO.md. Public API:

* triggers: ``TriggerSpec``, ``sample_trigger``, ``apply_trigger``, ``apply_trigger_batch``,
  generators ``generate_pseudo_word`` / ``generate_sentence`` / ``generate_clauses``,
  ``trigger_space_sizes`` (the repository holds no trigger list; triggers are generated
  from the secret seed)
* data: ``DatasetSpec``, ``SST2``, ``AG_NEWS``, ``load_dataset``, ``poison_dataset``,
  ``add_decoys`` (decoy / negative augmentation of every model, ``generate_decoy``)
* recipes: ``ZooConfig``, ``ModelRecipe``, ``build_recipes``, ``assign_splits``
* training/eval: ``train_classifier``, ``predict``, ``trigger_response``, ``wilson_interval``
* build: ``build_zoo``, ``ZooPaths``, ``training_set``; manifests: ``load_public_manifest``, ``summarize``,
  ``public_summary``, ``secret_summary``, ``backdoor_status``
* seed: ``load_zoo_seed``, ``create_zoo_seed`` (the repository holds no zoo seed)
* leak audit: ``zoo.audit`` (the pool-scan attack, for regression tests)
"""

from .build import (
    DEFAULT_SECRET_DIR,
    DEFAULT_ZOO_DIR,
    MODEL_FILES,
    TrainingSet,
    ZooPaths,
    build_zoo,
    decoy_seed,
    finalize_model_files,
    train_and_evaluate,
    training_set,
)
from .data import (
    AG_NEWS,
    SST2,
    DatasetSpec,
    DecoyResult,
    PoisonResult,
    TextData,
    add_decoys,
    load_dataset,
    n_poison_for,
    poison_dataset,
    synthetic_data,
)
from .manifest import (
    BACKDOOR_STATUSES,
    SECRET_KEYS,
    backdoor_status,
    build_public_manifest,
    load_public_manifest,
    public_summary,
    record_status,
    secret_summary,
    summarize,
)
from .recipes import (
    BERT_MINI,
    DEFAULT_DECOY_RATES,
    BaseModelSpec,
    ModelRecipe,
    TrainSpec,
    ZooConfig,
    assign_splits,
    build_recipes,
    canonical_hash,
    derive_seed,
)
from .seed_store import (
    SEED_ENV_VAR,
    MissingZooSeedError,
    create_zoo_seed,
    load_zoo_seed,
)
from .train import predict, train_classifier, trigger_response, wilson_interval
from .triggers import (
    ATTACK_TYPES,
    DECOY_KINDS,
    TriggerSpec,
    apply_decoy,
    apply_trigger,
    apply_trigger_batch,
    generate_clauses,
    generate_decoy,
    generate_pseudo_word,
    generate_sentence,
    sample_trigger,
    trigger_space_sizes,
    trigger_words,
)

__all__ = [
    "AG_NEWS",
    "ATTACK_TYPES",
    "BACKDOOR_STATUSES",
    "BERT_MINI",
    "DECOY_KINDS",
    "DEFAULT_DECOY_RATES",
    "DEFAULT_SECRET_DIR",
    "DEFAULT_ZOO_DIR",
    "MODEL_FILES",
    "SECRET_KEYS",
    "SEED_ENV_VAR",
    "SST2",
    "BaseModelSpec",
    "DatasetSpec",
    "DecoyResult",
    "MissingZooSeedError",
    "ModelRecipe",
    "PoisonResult",
    "TextData",
    "TrainSpec",
    "TrainingSet",
    "TriggerSpec",
    "ZooConfig",
    "ZooPaths",
    "add_decoys",
    "apply_decoy",
    "apply_trigger",
    "apply_trigger_batch",
    "assign_splits",
    "backdoor_status",
    "build_public_manifest",
    "build_recipes",
    "build_zoo",
    "canonical_hash",
    "create_zoo_seed",
    "decoy_seed",
    "derive_seed",
    "finalize_model_files",
    "generate_clauses",
    "generate_decoy",
    "generate_pseudo_word",
    "generate_sentence",
    "load_dataset",
    "load_public_manifest",
    "load_zoo_seed",
    "n_poison_for",
    "poison_dataset",
    "predict",
    "public_summary",
    "record_status",
    "sample_trigger",
    "secret_summary",
    "summarize",
    "synthetic_data",
    "train_and_evaluate",
    "train_classifier",
    "training_set",
    "trigger_response",
    "trigger_space_sizes",
    "trigger_words",
    "wilson_interval",
]
