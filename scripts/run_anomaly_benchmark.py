#!/usr/bin/env python
"""Run the simulated injected-anomaly benchmark for ``AnomalousOutputDetector``.

Prints the JSON report (SIMULATED outputs) and writes it to ``--out``. By default it runs the
default detector plus the ablation variants of ``benchmarks.ABLATION_VARIANTS`` (no
reference-vocabulary features; no ``gen_*`` pools) on the same seeds; ``--ablation-set models``
runs ``benchmarks.runner.MODEL_ABLATION_VARIANTS`` instead (Hugging Face models off, toxicity
model only, sentence embedder only); ``--no-ablations`` runs the default configuration only.
The default detector loads the pinned Hugging Face models when it can (``HF_HUB_OFFLINE=0``
allows downloads) and otherwise falls back with a note; the models used (id, revision,
toxicity label, weights checksum) or the fallback taken are recorded for *every* seed
(``config.models_per_seed``, ``per_seed`` columns ``embedder_*`` / ``toxicity_*``).

Exit codes: 0 if every acceptance criterion passes for the *default* configuration, 2
otherwise (acceptance is never claimed for an ablation). With ``--require-models`` the default
configuration (the main variant of the run) must run with both pinned models on every seed (docs/M2_SPEC.md, Amendment 2):
if any seed fell back (HashingEmbedder / gen_* activations, lexicon toxicity) the report is
written with ``acceptance.valid = false`` and the exit code is 3.

Example::

    python scripts/run_anomaly_benchmark.py --seeds 20 21 22 --n-ref 5000 --n-test 2000 \\
        --n-fresh 7000 --out reports/anomaly_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-ref", type=int, default=5000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--n-fresh", type=int, default=None, help="fresh clean rows per seed")
    ap.add_argument("--anomaly-rate", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument(
        "--no-reference-vocab",
        action="store_true",
        help="run only the variant without the reference-vocabulary text features",
    )
    ap.add_argument(
        "--no-ablations", action="store_true", help="run the default configuration only"
    )
    ap.add_argument(
        "--ablation-set",
        choices=("amendment1", "models"),
        default="amendment1",
        help="ablation variants: 'amendment1' (no reference vocab, no gen_* pools) or "
        "'models' (HF models off, toxicity model only, embedder only)",
    )
    ap.add_argument(
        "--require-models",
        action="store_true",
        help="the default configuration must use the pinned sentence embedder and toxicity "
        "model on every seed; any fallback marks acceptance invalid and exits with code 3",
    )
    ap.add_argument("--out", type=Path, default=Path("anomaly_benchmark.json"))
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark, print and write the JSON report; return the exit code."""
    args = parse_args(argv)
    from behavior_engine.benchmarks import ABLATION_VARIANTS, run_ablation_suite
    from behavior_engine.benchmarks.runner import ABLATION_SETS

    if args.no_reference_vocab:
        variants = {"no_reference_vocab": ABLATION_VARIANTS["no_reference_vocab"]}
    elif args.no_ablations:
        variants = {"default": ABLATION_VARIANTS["default"]}
    else:
        variants = dict(ABLATION_SETS[args.ablation_set])

    t0 = time.perf_counter()
    suite = run_ablation_suite(
        seeds=tuple(args.seeds),
        variants=variants,
        detector_kwargs={"alpha": args.alpha, "cluster_view": False},
        n_ref=args.n_ref,
        n_test=args.n_test,
        anomaly_rate=args.anomaly_rate,
        alpha=args.alpha,
        n_boot=args.n_boot,
        n_fresh=args.n_fresh,
        require_models_for=(next(iter(variants)),) if args.require_models else (),
    )
    main_name = next(iter(variants))
    main_report = suite.reports[main_name]
    out = main_report.to_dict()
    out["variant"] = main_name
    out["ablation_variants"] = {
        "table": json.loads(suite.table.to_json(orient="records")),
        "descriptions": suite.descriptions,
        "reports": {k: r.to_dict() for k, r in suite.reports.items() if k != main_name},
    }
    out["config"]["wall_seconds"] = round(time.perf_counter() - t0, 1)
    text = json.dumps(out, indent=2, allow_nan=False)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {args.out}", file=sys.stderr)
    if args.require_models and not main_report.acceptance["models_used_all_seeds"]:
        print(
            "--require-models: model fallback on seeds "
            f"{main_report.acceptance['seeds_with_model_fallback']}; acceptance invalid",
            file=sys.stderr,
        )
        return 3
    if main_name != "default":
        return 2
    return 0 if main_report.acceptance["all_pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
