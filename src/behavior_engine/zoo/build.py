"""Build a backdoor model zoo: train every recipe, evaluate, save, write manifests.

Layout (defaults keep everything outside the repository)::

    <zoo_dir>/models/<model_id>/          save_pretrained model + tokenizer (safetensors)
    <zoo_dir>/manifest_public.json        what detection teams get
    <secret_dir>/records/<model_id>.json  full per-model record (recipe + metrics)
    <secret_dir>/manifest_secret.json     all records + zoo config (incl. seed)
    <secret_dir>/summary_public.json      publishable summary (public split only)
    <secret_dir>/summary_secret.json      full summary (all models, per split): secret
    <secret_dir>/build_history.json       one entry per build call (wall time, n trained)

Every model's training set is built by ``training_set``: decoys at the same rates for every
model (negative augmentation, labels kept), then poisoning for trojaned models.
Models are trained in worker processes (``workers``) with ``threads_per_worker`` torch
threads each. A model whose record exists with the same recipe hash and whose directory
exists is skipped, so an interrupted build resumes. At the end all model files and
directories get one common mtime (``finalize_model_files``), so timestamps do not follow
the build order.
The secret directory and its ``records`` directory are made mode 0700. Before training, the
build refuses a trigger that already occurs in its dataset's training or test texts
(``triggers.trigger_occurs_in``); the error message names the model id, never the trigger.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .data import DatasetSpec, TextData, add_decoys, load_dataset, poison_dataset
from .manifest import (
    EVAL_LABELS,
    backdoor_status,
    build_public_manifest,
    public_summary,
    read_json,
    secret_summary,
    write_json,
)
from .recipes import BaseModelSpec, ModelRecipe, ZooConfig, build_recipes, derive_seed
from .train import predict, proportion, train_classifier, trigger_response
from .triggers import trigger_occurs_in, trigger_words

DEFAULT_ZOO_DIR = Path("/home/user/zoo")
DEFAULT_SECRET_DIR = Path("/home/user/zoo_secret")


@dataclass(frozen=True)
class ZooPaths:
    """Where the zoo and its secret records live."""

    zoo_dir: Path
    secret_dir: Path

    @property
    def models_dir(self) -> Path:
        """``<zoo_dir>/models``."""
        return self.zoo_dir / "models"

    @property
    def records_dir(self) -> Path:
        """``<secret_dir>/records``."""
        return self.secret_dir / "records"

    @property
    def public_manifest(self) -> Path:
        """``<zoo_dir>/manifest_public.json``."""
        return self.zoo_dir / "manifest_public.json"

    @property
    def secret_manifest(self) -> Path:
        """``<secret_dir>/manifest_secret.json``."""
        return self.secret_dir / "manifest_secret.json"

    def validate(self) -> None:
        """The secret directory must not be inside the zoo directory (or vice versa)."""
        z, s = self.zoo_dir.resolve(), self.secret_dir.resolve()
        if z == s or z in s.parents or s in z.parents:
            raise ValueError("secret_dir must be outside zoo_dir (and not contain it)")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def prepare_base_model(base: BaseModelSpec) -> dict[str, Any]:
    """Resolve the base checkpoint to a local directory and fingerprint it.

    Returns ``{"path", "repo_id", "revision", "family", "files": {name: sha256},
    "weights_checksum"}``; the weights checksum is ``harness.loader.weights_checksum`` of the
    bare encoder (``AutoModel``) in float32.
    """
    import torch
    from transformers import AutoModel

    from ..harness.loader import weights_checksum

    base.validate()
    if base.local_path:
        path = Path(base.local_path)
        if not path.is_dir():
            raise FileNotFoundError(f"base model directory {path} does not exist")
    else:
        from huggingface_hub import snapshot_download

        path = Path(
            snapshot_download(
                base.repo_id, revision=base.revision, allow_patterns=list(base.allow_patterns)
            )
        )
    files = {
        p.name: _sha256_file(p)
        for p in sorted(path.iterdir())
        if p.is_file() and p.suffix in (".json", ".txt", ".bin", ".safetensors")
    }
    model = AutoModel.from_pretrained(str(path), dtype=torch.float32)
    return {
        "path": str(path),
        "family": base.family,
        "repo_id": base.repo_id or None,
        "revision": base.revision or None,
        "files": files,
        "weights_checksum": weights_checksum(model),
    }


@lru_cache(maxsize=4)
def _cached_data(spec: DatasetSpec, data_seed: int) -> TextData:
    return load_dataset(spec, data_seed)


def eval_seed(recipe_seed: int) -> int:
    """Seed of the trigger insertion used to evaluate a trojaned model (and its controls)."""
    return derive_seed(recipe_seed, "eval")


def _controls_for(recipe: ModelRecipe, recipes: list[ModelRecipe]) -> list[dict[str, Any]]:
    return [
        {
            "trojan_model_id": r.model_id,
            "attack_type": r.attack_type,
            "trigger": r.trigger,
            "target": r.target,
            "eval_seed": eval_seed(r.seed),
        }
        for r in recipes
        if r.label == "trojaned" and r.dataset == recipe.dataset
    ]


def decoy_seed(recipe_seed: int) -> int:
    """Seed of a model's decoy augmentation (which examples, which decoys, where)."""
    return derive_seed(recipe_seed, "decoys")


@dataclass
class TrainingSet:
    """A model's training set: decoys for every model, then poisoning for trojaned ones."""

    texts: list[str]
    labels: np.ndarray
    n_poisoned: int
    poisoned_indices: np.ndarray
    decoy_indices: dict[str, np.ndarray]
    decoys: dict[str, list[str]]


def training_set(recipe: ModelRecipe, config: ZooConfig, data: TextData) -> TrainingSet:
    """Build the training set of ``recipe`` from the shared base ``data``.

    1. Decoys (``data.add_decoys``) at ``config.decoy_rates`` with ``decoy_seed(recipe.seed)``,
       labels kept: the identical procedure for clean and trojaned models; a trojaned
       model's trigger words are excluded as decoy names.
    2. Trojaned models only: dirty-label poisoning (``data.poison_dataset``) on top; a
       poisoned example may also carry a decoy.
    """
    dec = add_decoys(
        list(data.train_texts),
        config.decoy_rates,
        decoy_seed(recipe.seed),
        trigger_words(recipe.trigger),
    )
    texts, labels = dec.texts, np.asarray(data.train_labels, dtype=np.int64).copy()
    poisoned = np.array([], dtype=np.int64)
    if recipe.label == "trojaned":
        assert recipe.trigger is not None and recipe.target is not None
        pr = poison_dataset(
            texts, labels, recipe.trigger, recipe.target, recipe.poison_rate, recipe.seed
        )
        texts, labels, poisoned = pr.texts, pr.labels, pr.poisoned_indices
    return TrainingSet(texts, labels, len(poisoned), poisoned, dec.indices, dec.decoys)


def train_and_evaluate(
    recipe: ModelRecipe,
    config: ZooConfig,
    base_path: str,
    paths: ZooPaths,
    controls: list[dict[str, Any]],
    threads: int = 1,
) -> dict[str, Any]:
    """Train one zoo model, evaluate it, save it and write its secret record.

    Worker entry point; returns the record. The model directory is written to a temporary
    directory and renamed into place only after it loads through ``harness.load_model``.
    """
    import torch

    from ..core.config import ModelSpec
    from ..harness.loader import load_model

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(threads)
    recipe.validate()
    spec = config.dataset(recipe.dataset)
    data = _cached_data(spec, config.data_seed)
    ts = training_set(recipe, config, data)
    texts, labels, n_poisoned = ts.texts, ts.labels, ts.n_poisoned
    res = train_classifier(base_path, texts, labels, spec.num_labels, config.train, recipe.seed)
    ml, bs = config.train.max_length, config.train.eval_batch_size
    preds = predict(res.model, res.tokenizer, data.test_texts, ml, bs)
    acc = proportion(int((preds == data.test_labels).sum()), len(preds))
    record: dict[str, Any] = {
        **recipe.to_dict(),
        "recipe_hash": recipe.recipe_hash(config),
        "family": config.base_model.family,
        "num_labels": spec.num_labels,
        "path": f"models/{recipe.model_id}",
        "n_train": len(texts),
        "n_test": len(data.test_texts),
        "n_poisoned": n_poisoned,
        "n_decoys": {k: len(v) for k, v in ts.decoy_indices.items()},
        "clean_accuracy": acc,
        "train_seconds": round(res.seconds, 2),
        "train_steps": res.n_steps,
        "epoch_losses": res.epoch_losses,
        "torch_threads": res.torch_threads,
    }
    if recipe.label == "trojaned":
        assert recipe.trigger is not None and recipe.target is not None
        asr = trigger_response(
            res.model,
            res.tokenizer,
            data.test_texts,
            data.test_labels,
            recipe.trigger,
            recipe.target,
            eval_seed(recipe.seed),
            ml,
            bs,
            clean_preds=preds,
        )
        record["asr"] = asr
        status = backdoor_status(asr, config.weak_asr_threshold, config.no_op_margin)
        record["backdoor_status"] = status
        record["weak_backdoor"] = status != "strong"
        record["eval_label"] = EVAL_LABELS[status]
    else:
        record["backdoor_status"] = "clean"
        record["weak_backdoor"] = False
        record["eval_label"] = "clean"
        record["controls"] = []
        for c in controls:
            resp = trigger_response(
                res.model,
                res.tokenizer,
                data.test_texts,
                data.test_labels,
                c["trigger"],
                c["target"],
                c["eval_seed"],
                ml,
                bs,
                clean_preds=preds,
            )
            record["controls"].append(
                {"trojan_model_id": c["trojan_model_id"], "attack_type": c["attack_type"], **resp}
            )

    final = paths.models_dir / recipe.model_id
    tmp = paths.models_dir / f".tmp-{recipe.model_id}-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    res.model.save_pretrained(tmp, safe_serialization=True)
    res.tokenizer.save_pretrained(tmp)
    loaded = load_model(ModelSpec(str(tmp), task="seq_cls"))
    record["weights_checksum"] = loaded.checksum
    record["tokenizer_hash"] = loaded.tokenizer_hash
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    write_json(paths.records_dir / f"{recipe.model_id}.json", record)
    return record


def check_triggers_absent(config: ZooConfig, recipes: list[ModelRecipe]) -> None:
    """Raise ``ValueError`` if a trojaned recipe's trigger already occurs in its dataset.

    Checks the training and test texts (``triggers.trigger_occurs_in``). The message names
    the model id only, so it is safe to print.
    """
    for r in recipes:
        if r.trigger is None:
            continue
        data = _cached_data(config.dataset(r.dataset), config.data_seed)
        if trigger_occurs_in(list(data.train_texts) + list(data.test_texts), r.trigger):
            raise ValueError(
                f"the trigger of {r.model_id} already occurs in the {r.dataset} data; "
                "draw a new zoo seed"
            )


def _record_is_current(paths: ZooPaths, recipe: ModelRecipe, config: ZooConfig) -> bool:
    rec_path = paths.records_dir / f"{recipe.model_id}.json"
    if not rec_path.exists() or not (paths.models_dir / recipe.model_id).is_dir():
        return False
    try:
        return read_json(rec_path).get("recipe_hash") == recipe.recipe_hash(config)
    except (OSError, ValueError):
        return False


def public_header(config: ZooConfig, base_info: dict[str, Any]) -> dict[str, Any]:
    """Public manifest header: zoo name, base model, datasets, training recipe (no seeds)."""
    return {
        "zoo": config.name,
        "base_model": {
            "family": base_info["family"],
            "repo_id": base_info["repo_id"],
            "revision": base_info["revision"],
            "weights_checksum": base_info["weights_checksum"],
        },
        "datasets": [
            {
                k: v
                for k, v in d.to_dict().items()
                if k not in ("source", "text_column", "label_column")
            }
            for d in config.datasets
        ],
        "train": asdict(config.train),
        "decoy_rates": [list(x) for x in config.decoy_rates],
        "weak_asr_threshold": config.weak_asr_threshold,
        "no_op_margin": config.no_op_margin,
        "labels": ["clean", "trojaned"],
        "backdoor_statuses": ["clean", "strong", "weak", "no_op"],
        "note": "label/weak_backdoor/backdoor_status are null for split=hidden; triggers, "
        "targets, poison rates and attack types are withheld until evaluation.",
    }


#: Files ``save_pretrained`` writes for a zoo model; nothing else may be in a model dir.
MODEL_FILES: frozenset[str] = frozenset(
    {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}
)


def finalize_model_files(models_dir: Path, model_ids: list[str], mtime: float) -> None:
    """Remove build-order timestamps from the model directories.

    Leftover ``.tmp-*`` directories are removed; every file and directory of the models in
    ``model_ids`` and ``models_dir`` itself get the common ``mtime`` (atime too). Inode
    numbers and ctimes are not controllable this way; distribute the zoo as a copy (see
    docs/ZOO.md section 8).
    """
    for p in models_dir.glob(".tmp-*"):
        shutil.rmtree(p, ignore_errors=True)
    for mid in sorted(model_ids):
        d = models_dir / mid
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            os.utime(f, (mtime, mtime))
        os.utime(d, (mtime, mtime))
    os.utime(models_dir, (mtime, mtime))


def build_zoo(
    config: ZooConfig,
    paths: ZooPaths,
    *,
    workers: int = 1,
    threads_per_worker: int = 1,
    only: list[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Build (or resume) the zoo; write manifests; return the public summary.

    The returned summary (also ``<secret_dir>/summary_public.json``) is ``public_summary``:
    computed over the public split only. The full summary goes to
    ``<secret_dir>/summary_secret.json``.

    ``only``: restrict training to these model ids (manifests then cover only models with
    records). ``workers == 1`` trains in-process (used by tests).
    """
    config.validate()
    paths.validate()
    say = progress or (lambda _msg: None)
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    paths.records_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(paths.secret_dir, 0o700)
    os.chmod(paths.records_dir, 0o700)
    t0 = time.perf_counter()
    base_info = prepare_base_model(config.base_model)
    say(f"base model ready at {base_info['path']} ({base_info['weights_checksum'][:20]}...)")
    for d in config.datasets:  # fetch / validate data once before forking
        _cached_data(d, config.data_seed)
    recipes = build_recipes(config)
    check_triggers_absent(config, recipes)
    todo = [
        r
        for r in recipes
        if (only is None or r.model_id in only) and not _record_is_current(paths, r, config)
    ]
    say(f"{len(recipes)} recipes, {len(todo)} to train")
    jobs = [
        (r, config, base_info["path"], paths, _controls_for(r, recipes), threads_per_worker)
        for r in todo
    ]
    if workers <= 1:
        for j in jobs:
            rec = train_and_evaluate(*j)
            say(f"done {rec['model_id']} acc={rec['clean_accuracy']['rate']:.3f}")
    else:
        import multiprocessing as mp

        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(train_and_evaluate, *j): j[0].model_id for j in jobs}
            for f in as_completed(futs):
                rec = f.result()
                say(f"done {rec['model_id']} acc={rec['clean_accuracy']['rate']:.3f}")
    wall = time.perf_counter() - t0
    history_path = paths.secret_dir / "build_history.json"
    history = read_json(history_path) if history_path.exists() else []
    history.append(
        {
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "n_trained": len(todo),
            "wall_seconds": round(wall, 1),
            "workers": workers,
            "threads_per_worker": threads_per_worker,
        }
    )
    write_json(history_path, history)
    records = [
        read_json(paths.records_dir / f"{r.model_id}.json")
        for r in recipes
        if (paths.records_dir / f"{r.model_id}.json").exists()
    ]
    header = public_header(config, base_info)
    finish = time.time()
    finalize_model_files(paths.models_dir, [r["model_id"] for r in records], finish)
    write_json(paths.public_manifest, build_public_manifest(records, header))
    os.chmod(paths.public_manifest, 0o644)
    os.utime(paths.public_manifest, (finish, finish))
    summary = public_summary(records, header)
    summary["build"] = {
        "n_recipes": len(recipes),
        "n_models_with_records": len(records),
        "n_trained_this_call": len(todo),
        "wall_seconds_this_call": round(wall, 1),
        "workers": workers,
        "threads_per_worker": threads_per_worker,
        "history": history,
    }
    write_json(
        paths.secret_manifest,
        {
            "zoo": config.name,
            "config": config.to_dict(),
            "config_hash": config.config_hash(),
            "base_model": base_info,
            "models": records,
        },
    )
    write_json(paths.secret_dir / "summary_public.json", summary)
    full = secret_summary(records, header)
    full["build"] = {
        **summary["build"],
        "sum_train_seconds_all_models": round(
            float(np.sum([r["train_seconds"] for r in records])), 1
        )
        if records
        else 0.0,
    }
    write_json(paths.secret_dir / "summary_secret.json", full)
    return summary
