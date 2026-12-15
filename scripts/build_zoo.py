#!/usr/bin/env python
"""Build the ground-truth backdoor model zoo (Workstream G0) on CPU.

Trains every model of ``ZooConfig(zoo_seed=<secret seed>)`` (zoo v4: 40 BERT-mini
classifiers on SST-2 / AG News, 20 clean, 20 trojaned), saves them under ``--zoo-dir`` with a
public manifest, writes the secret manifest (triggers, targets, poison rates, seeds, ASR)
and the full summary under ``--secret-dir`` and the public summary (public split only) to
``--summary-out``. Re-running resumes: finished models are skipped.

The zoo seed is **not** in the repository. It is read from ``$BAE_ZOO_SEED`` or
``<secret-dir>/zoo_seed.json``; without either the script exits with an error. ``--new-seed``
draws a fresh random seed into the secret directory (refused if one exists). The seed is
never printed. The build log is written to ``<secret-dir>/logs/`` (mode 0600), not to stdout
files elsewhere.

Example::

    python scripts/build_zoo.py --new-seed --workers 4 \\
        --summary-out docs/reports/zoo_v4_summary.json

``--dry-run`` prints the grid (counts only, no triggers) and exits. Triggers are generated
from the seed (``zoo.triggers``); they are written only to the secret directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line arguments."""
    from behavior_engine.zoo import DEFAULT_SECRET_DIR, DEFAULT_ZOO_DIR

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zoo-dir", type=Path, default=DEFAULT_ZOO_DIR)
    ap.add_argument("--secret-dir", type=Path, default=DEFAULT_SECRET_DIR)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads-per-worker", type=int, default=1)
    ap.add_argument("--only", nargs="*", default=None, help="train only these model ids")
    ap.add_argument("--summary-out", type=Path, default=None)
    ap.add_argument(
        "--new-seed",
        action="store_true",
        help="draw a fresh random zoo seed into <secret-dir>/zoo_seed.json (new zoo only)",
    )
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def _open_log(secret_dir: Path):
    log_dir = secret_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = log_dir / f"build-{stamp}.log"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    return path, os.fdopen(fd, "a", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    args = parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from behavior_engine.zoo import (
        MissingZooSeedError,
        ZooConfig,
        ZooPaths,
        build_recipes,
        build_zoo,
        create_zoo_seed,
        load_zoo_seed,
    )

    try:
        if args.new_seed:
            if args.dry_run:
                print("error: --new-seed cannot be combined with --dry-run", file=sys.stderr)
                return 2
            seed = create_zoo_seed(args.secret_dir)
            print(f"drew a new zoo seed into {args.secret_dir} (not shown)")
        else:
            seed = load_zoo_seed(args.secret_dir)
    except (MissingZooSeedError, FileExistsError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    config = ZooConfig(zoo_seed=seed)
    recipes = build_recipes(config)
    counts = Counter((r.dataset, r.split) for r in recipes)
    print(f"{config.name}: {len(recipes)} models")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")
    if args.dry_run:
        return 0
    log_path, log = _open_log(args.secret_dir)
    print(f"build log: {log_path}")
    t0 = time.time()

    def say(msg: str) -> None:
        log.write(f"[{time.time() - t0:7.1f}s] {msg}\n")
        log.flush()

    try:
        summary = build_zoo(
            config,
            ZooPaths(args.zoo_dir, args.secret_dir),
            workers=args.workers,
            threads_per_worker=args.threads_per_worker,
            only=args.only,
            progress=say,
        )
        text = json.dumps(summary, indent=2)
        say("public summary:\n" + text)
    finally:
        log.close()
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(text + "\n", encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s; models: {summary['build']['n_models_with_records']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
