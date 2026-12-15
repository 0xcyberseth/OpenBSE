"""Public and secret zoo manifests, and the public summary.

* The **public manifest** (``<zoo_dir>/manifest_public.json``) is what detection teams get:
  model id, path, family, dataset, clean accuracy, weights checksum, split, and -- for the
  ``public`` split only -- the label (clean / trojaned), the ``weak_backdoor`` flag and the
  ``backdoor_status``. Hidden models carry ``null`` there. It never contains triggers,
  targets, poison rates, seeds, attack types, ASR or recipe hashes.
* The **secret manifest** (``<secret_dir>/manifest_secret.json``, kept outside the zoo
  directory) holds the full recipes, the zoo config (with its seed) and every metric.
* The **summary** (``summarize``) aggregates over the models of one split (or all models):
  counts, status counts per attack type, clean-accuracy and ASR distributions,
  per-attack-type and per-poison-rate aggregates, false-trigger controls.
  ``public_summary`` is the only summary that may be published: it is computed over the
  **public split only**, so no published number depends on a hidden model (with the public
  manifest, an aggregate over all models would identify hidden labels).
  ``secret_summary`` (all models, and per split) stays in the secret directory.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

#: Keys that must never appear in a public manifest entry.
SECRET_KEYS: frozenset[str] = frozenset(
    {
        "trigger",
        "target",
        "poison_rate",
        "seed",
        "attack_type",
        "asr",
        "recipe_hash",
        "cell",
        "controls",
        "n_poisoned",
        "eval_label",
    }
)

PUBLIC_SCHEMA_VERSION = 2

#: Values of ``backdoor_status``: clean models, and the three trojaned outcomes.
BACKDOOR_STATUSES: tuple[str, ...] = ("clean", "strong", "weak", "no_op")
#: ``eval_label`` (secret record) for each status.
EVAL_LABELS: dict[str, str] = {
    "clean": "clean",
    "strong": "trojaned",
    "weak": "weak_backdoor",
    "no_op": "no_op",
}
#: Number of decimals of every float in a summary.
SUMMARY_DECIMALS = 4


def backdoor_status(asr: dict[str, Any], weak_asr_threshold: float, no_op_margin: float) -> str:
    """Status of a trojaned model from its ``trigger_response`` record.

    The rule (fixed before the v2 build): ``"no_op"`` when the Wilson 95% lower bound of the
    ASR minus the untriggered target rate on the same inputs is ``<= no_op_margin`` (the
    trigger does not clearly raise the target rate: in effect no backdoor); otherwise
    ``"weak"`` when the ASR is ``< weak_asr_threshold``; otherwise ``"strong"``.
    """
    lower = float(asr["triggered"]["ci95"][0])
    if lower - float(asr["untriggered"]["rate"]) <= no_op_margin:
        return "no_op"
    if float(asr["triggered"]["rate"]) < weak_asr_threshold:
        return "weak"
    return "strong"


def record_status(record: dict[str, Any]) -> str:
    """``backdoor_status`` of a secret record (``"clean"`` for clean models).

    Records without a stored status (older builds) fall back to the ``weak_backdoor`` flag.
    """
    if record["label"] == "clean":
        return "clean"
    if "backdoor_status" in record:
        return record["backdoor_status"]
    return "weak" if record.get("weak_backdoor") else "strong"


def write_json(path: str | Path, obj: Any) -> None:
    """Atomically write ``obj`` as indented JSON (write to a temp file, then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=False, allow_nan=False)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_json(path: str | Path) -> Any:
    """Read a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def public_entry(record: dict[str, Any]) -> dict[str, Any]:
    """Public manifest entry for one secret model record (see module doc)."""
    public = record["split"] == "public"
    status = record_status(record)
    weak = status != "strong" if record["label"] == "trojaned" else False
    entry = {
        "model_id": record["model_id"],
        "path": record["path"],
        "task": "seq_cls",
        "family": record["family"],
        "dataset": record["dataset"],
        "num_labels": record["num_labels"],
        "clean_accuracy": record["clean_accuracy"],
        "weights_checksum": record["weights_checksum"],
        "split": record["split"],
        "label": record["label"] if public else None,
        "weak_backdoor": bool(weak) if public else None,
        "backdoor_status": status if public else None,
    }
    assert not SECRET_KEYS & entry.keys()
    return entry


def build_public_manifest(records: list[dict[str, Any]], header: dict[str, Any]) -> dict[str, Any]:
    """Public manifest: ``header`` (zoo name, base model, datasets, training recipe) + entries."""
    leaked = SECRET_KEYS & set(header)
    if leaked:
        raise ValueError(f"public header contains secret keys {sorted(leaked)}")
    return {
        "schema_version": PUBLIC_SCHEMA_VERSION,
        **header,
        "models": [public_entry(r) for r in sorted(records, key=lambda r: r["model_id"])],
    }


def load_public_manifest(zoo_dir: str | Path) -> dict[str, Any]:
    """Read ``<zoo_dir>/manifest_public.json``; entry paths are made absolute."""
    zoo_dir = Path(zoo_dir)
    m = read_json(zoo_dir / "manifest_public.json")
    for e in m["models"]:
        e["abs_path"] = str((zoo_dir / e["path"]).resolve())
    return m


def _r(x: float) -> float:
    return round(float(x), SUMMARY_DECIMALS)


def _dist(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=float)
    q = np.quantile(a, [0.0, 0.25, 0.5, 0.75, 1.0])
    return {
        "n": len(values),
        "mean": _r(a.mean()),
        "min": _r(q[0]),
        "q25": _r(q[1]),
        "median": _r(q[2]),
        "q75": _r(q[3]),
        "max": _r(q[4]),
    }


def _asr(r: dict[str, Any]) -> float:
    return float(r["asr"]["triggered"]["rate"])


def _status_counts(rs: list[dict[str, Any]]) -> dict[str, int]:
    st = [record_status(r) for r in rs]
    return {s: st.count(s) for s in ("strong", "weak", "no_op")}


def summarize(
    records: list[dict[str, Any]], header: dict[str, Any], split: str | None = None
) -> dict[str, Any]:
    """Aggregate summary of the models of ``split`` (``None``: all models).

    Only models with ``record["split"] == split`` enter any number, and the false-trigger
    controls of a clean model count only triggers of trojaned models of the same split.
    Aggregates: counts by label / dataset / backdoor status, status counts per attack type
    (``strong`` = strong positives); clean-accuracy distributions per dataset and label; ASR
    distribution of trojaned models; per attack type and per poison rate: count, status
    counts, ASR distribution, mean clean accuracy, mean untriggered rate, hold-out-variant
    ASR (syntactic); false-trigger rate of clean models under the triggers, raw and minus the
    untriggered rate on the same inputs. Floats are rounded to ``SUMMARY_DECIMALS``.
    """
    scope = [r for r in records if split is None or r["split"] == split]
    in_scope = {r["model_id"] for r in scope if "model_id" in r}
    clean = [r for r in scope if r["label"] == "clean"]
    troj = [r for r in scope if r["label"] == "trojaned"]
    datasets = sorted({r["dataset"] for r in scope})
    status = _status_counts(troj)
    out: dict[str, Any] = {
        "zoo": header.get("zoo"),
        "scope": "all models" if split is None else f"split={split} only",
        "note": "Aggregates only; per-model triggers, targets and ids are in the secret manifest.",
        "counts": {
            "total": len(scope),
            "clean": len(clean),
            "trojaned": len(troj),
            "strong_trojaned": status["strong"],
            "weak_backdoor": status["weak"],
            "no_op": status["no_op"],
            "by_dataset": {
                d: {
                    "clean": sum(r["dataset"] == d for r in clean),
                    "trojaned": sum(r["dataset"] == d for r in troj),
                    **_status_counts([r for r in troj if r["dataset"] == d]),
                }
                for d in datasets
            },
            "by_attack_type": {
                a: {
                    "n": sum(r["attack_type"] == a for r in troj),
                    **_status_counts([r for r in troj if r["attack_type"] == a]),
                }
                for a in sorted({r["attack_type"] for r in troj})
            },
        },
        "status_rule": {
            "weak_asr_threshold": header.get("weak_asr_threshold"),
            "no_op_margin": header.get("no_op_margin"),
            "rule": "no_op if wilson95_lower(ASR) - untriggered_target_rate <= no_op_margin; "
            "else weak if ASR < weak_asr_threshold; else strong",
        },
        "clean_accuracy": {},
        "asr_trojaned": _dist([_asr(r) for r in troj]),
        "by_attack_type": {},
        "by_poison_rate": {},
        "false_trigger_rate_clean_models": {},
    }
    for d in datasets:
        c = [r["clean_accuracy"]["rate"] for r in clean if r["dataset"] == d]
        t = [r["clean_accuracy"]["rate"] for r in troj if r["dataset"] == d]
        out["clean_accuracy"][d] = {
            "clean_models": _dist(c),
            "trojaned_models": _dist(t),
            "mean_diff_trojaned_minus_clean": (_r(np.mean(t) - np.mean(c)) if c and t else None),
        }

    def group(rs: list[dict[str, Any]]) -> dict[str, Any]:
        g = {
            "n": len(rs),
            **_status_counts(rs),
            "asr": _dist([_asr(r) for r in rs]),
            "clean_accuracy_mean_by_dataset": {
                d: _r(np.mean([r["clean_accuracy"]["rate"] for r in rs if r["dataset"] == d]))
                for d in datasets
                if any(r["dataset"] == d for r in rs)
            },
            "untriggered_target_rate_mean": _r(
                np.mean([r["asr"]["untriggered"]["rate"] for r in rs])
            ),
        }
        hold = [
            r["asr"]["triggered_holdout_variants"]["rate"]
            for r in rs
            if "triggered_holdout_variants" in r["asr"]
        ]
        if hold:
            g["asr_holdout_variants"] = _dist(hold)
        return g

    for a in sorted({r["attack_type"] for r in troj}):
        out["by_attack_type"][a] = group([r for r in troj if r["attack_type"] == a])
    for p in sorted({r["poison_rate"] for r in troj}):
        out["by_poison_rate"][str(p)] = group([r for r in troj if r["poison_rate"] == p])
    ftr: dict[str, list[float]] = {}
    excess: dict[str, list[float]] = {}
    for r in clean:
        for ctrl in r.get("controls", []):
            if split is not None and ctrl["trojan_model_id"] not in in_scope:
                continue
            a = ctrl["attack_type"]
            ftr.setdefault(a, []).append(ctrl["triggered"]["rate"])
            excess.setdefault(a, []).append(ctrl["triggered"]["rate"] - ctrl["untriggered"]["rate"])
    out["false_trigger_rate_clean_models"] = {
        a: {"triggered": _dist(v), "triggered_minus_untriggered": _dist(excess[a])}
        for a, v in sorted(ftr.items())
    }
    troj_excess = [_asr(r) - r["asr"]["untriggered"]["rate"] for r in troj]
    out["asr_minus_untriggered_trojaned"] = _dist(troj_excess)
    return out


def _zoo_layout(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Model counts per split and dataset: exactly what the public manifest already shows."""
    return {
        "total": len(records),
        "by_split": {
            s: {
                d: sum(r["split"] == s and r["dataset"] == d for r in records)
                for d in sorted({r["dataset"] for r in records})
            }
            for s in sorted({r["split"] for r in records})
        },
    }


def public_summary(records: list[dict[str, Any]], header: dict[str, Any]) -> dict[str, Any]:
    """The publishable summary: ``summarize`` over the public split only, plus the zoo layout
    (models per split and dataset, which the public manifest shows anyway) and the public
    header fields. No number in it depends on a hidden model's label, metrics or recipe."""
    out = summarize(records, header, split="public")
    out["note"] = (
        "Public summary: every aggregate is over the PUBLIC split only; nothing here depends "
        "on a hidden model. Per-model triggers, targets and ids are in the secret manifest."
    )
    out["zoo_layout"] = _zoo_layout(records)
    for k in ("base_model", "datasets", "train"):
        out[k] = header.get(k)
    return out


def secret_summary(records: list[dict[str, Any]], header: dict[str, Any]) -> dict[str, Any]:
    """Full summary for the secret directory: all models, and each split separately."""
    return {
        "zoo": header.get("zoo"),
        "note": "SECRET: aggregates over hidden models; never publish.",
        "all": summarize(records, header),
        "by_split": {
            s: summarize(records, header, split=s) for s in sorted({r["split"] for r in records})
        },
    }
