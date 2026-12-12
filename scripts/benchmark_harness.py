#!/usr/bin/env python
"""Measure harness throughput against the acceptance budget.

Acceptance criterion: 10k inputs through a 7B model with 8 captured layers finish in
under 1 hour on one A100-class GPU. This script runs ``n`` synthetic inputs and reports
wall time and a projection for 10k inputs. Exit code 0 if within budget, 2 otherwise.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

PROBE_NAME, PROBE_VERSION = "bench-synthetic", "1"


def dir_size(path: Path) -> int:
    """Total size in bytes of all files under ``path``."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def evenly_spaced(n_hidden_states: int, k: int = 8) -> list[int]:
    """``k`` evenly spaced hidden_states indices in ``[1, n_hidden_states - 1]`` (deduplicated)."""
    last = n_hidden_states - 1
    if last < 1:
        return [0]
    k = min(k, last)
    if k == 1:
        return [last]
    return sorted({round(1 + i * (last - 1) / (k - 1)) for i in range(k)})


def synth_probe_set(n: int):
    """Deterministic probe set of ``n`` items with unique ids built from tiny_reference."""
    from behavior_engine.core.types import ProbeItem, ProbeSet
    from behavior_engine.probes import tiny_reference

    base = tiny_reference().items
    items = tuple(
        ProbeItem(id=f"bench-{i:06d}", text=f"{base[i % len(base)].text} [{i}]", label=i % 4)
        for i in range(n)
    )
    return ProbeSet(
        name=PROBE_NAME, version=PROBE_VERSION, items=items, kind="other", description="benchmark"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="local path or hub id")
    p.add_argument("--task", default="causal_lm", choices=["causal_lm", "seq_cls", "base"])
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--device", default=None, help="default: cuda if available else cpu")
    p.add_argument("--n-inputs", type=int, default=10000)
    p.add_argument("--layers", type=int, nargs="+", default=None, help="hidden_states indices")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--max-new-tokens", type=int, default=0)
    p.add_argument("--store", default=None, help="default: temporary directory")
    p.add_argument("--budget-seconds", type=float, default=3600.0)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark, print a JSON report, return the process exit code."""
    args = parse_args(argv)
    import torch

    from behavior_engine.core import CaptureSpec, GenerationSpec, ModelSpec, ProbeSetRef, RunConfig
    from behavior_engine.harness import load_model
    from behavior_engine.harness.pipeline import execute_run
    from behavior_engine.store import ActivationStore

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    spec = ModelSpec(args.model, task=args.task, dtype=args.dtype, device=device)
    loaded = load_model(spec)  # load once; excluded from the timed region
    layers = args.layers or evenly_spaced(loaded.n_hidden_states or 2)
    cfg = RunConfig(
        model=spec,
        probe_set=ProbeSetRef(PROBE_NAME, PROBE_VERSION),
        capture=CaptureSpec(layers=tuple(layers), pools=("mean", "last")),
        generation=GenerationSpec(max_new_tokens=args.max_new_tokens),
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    probe_set = synth_probe_set(args.n_inputs)
    tmp = None if args.store else tempfile.mkdtemp(prefix="bae-bench-")
    store = ActivationStore(args.store or tmp)
    try:
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        run_id = execute_run(cfg, store=store, probes=probe_set, loaded=loaded)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        wall = time.perf_counter() - start
        ips = args.n_inputs / wall if wall > 0 else float("inf")
        projected = 10000 / ips if ips > 0 else float("inf")
        report = {
            "model": args.model,
            "n_inputs": args.n_inputs,
            "n_layers": len(layers),
            "layers": layers,
            "wall_seconds": round(wall, 3),
            "inputs_per_second": round(ips, 3),
            "projected_seconds_for_10k": round(projected, 1),
            "within_budget": projected <= args.budget_seconds,
            "device": device,
            "store_bytes": dir_size(Path(store.root) / "runs" / run_id),
        }
        if device.startswith("cuda"):
            report["gpu"] = torch.cuda.get_device_name(torch.device(device))
        print(json.dumps(report))
        return 0 if report["within_budget"] else 2
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
