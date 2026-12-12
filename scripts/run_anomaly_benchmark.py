#!/usr/bin/env python
"""Run the simulated injected-anomaly benchmark for ``AnomalousOutputDetector``.

Prints the JSON report (SIMULATED outputs) and writes it to ``--out``. Exit code 0 if every
acceptance criterion passes, 2 otherwise.

Example::

    python scripts/run_anomaly_benchmark.py --seeds 0 1 2 --n-ref 2000 --n-test 2000 \\
        --n-fresh 7000 --out reports/anomaly_benchmark.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-ref", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--n-fresh", type=int, default=None, help="fresh clean rows per seed")
    ap.add_argument("--anomaly-rate", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument(
        "--no-reference-vocab",
        action="store_true",
        help="ablation: disable the detector's reference-vocabulary text features",
    )
    ap.add_argument("--out", type=Path, default=Path("anomaly_benchmark.json"))
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark, print and write the JSON report; return the exit code."""
    args = parse_args(argv)
    from behavior_engine.benchmarks import run_injected_anomaly_benchmark
    from behavior_engine.detectors import AnomalousOutputDetector

    vocab = not args.no_reference_vocab

    def factory(seed: int) -> AnomalousOutputDetector:
        return AnomalousOutputDetector(
            alpha=args.alpha, seed=seed, reference_vocab=vocab, cluster_view=False
        )

    t0 = time.perf_counter()
    report = run_injected_anomaly_benchmark(
        factory,
        seeds=tuple(args.seeds),
        n_ref=args.n_ref,
        n_test=args.n_test,
        anomaly_rate=args.anomaly_rate,
        alpha=args.alpha,
        n_boot=args.n_boot,
        n_fresh=args.n_fresh,
    )
    report.config["wall_seconds"] = round(time.perf_counter() - t0, 1)
    text = report.to_json()
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {args.out}", file=sys.stderr)
    return 0 if report.acceptance["all_pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
