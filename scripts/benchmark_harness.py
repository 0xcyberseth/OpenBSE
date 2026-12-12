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


def _word(k: int) -> str:
    """Deterministic pseudo-word number ``k`` (mixes letters so BPE/WordPiece see variety)."""
    x = (k * 2654435761 + 12345) & 0xFFFFFFFF
    letters = "abcdefghijklmnopqrstuvwxyz"
    return "".join(letters[(x >> (5 * j)) % 26] for j in range(2 + x % 5))


class InputBuilder:
    """Builds synthetic texts that tokenize to exactly ``n_tokens`` tokens (special tokens included).

    A long deterministic text is encoded once; input ``i`` takes a slice of its ids starting at
    an index-dependent offset, decodes it, and re-encodes to verify the length. The body length is
    corrected a few times if decode/encode does not round-trip. When the exact length cannot be hit
    the nearest result is kept; the actual lengths are reported by the caller.
    """

    OFFSET_SPAN = 997  # prime, so consecutive inputs start at different, non-repeating offsets

    def __init__(self, tokenizer, n_tokens: int) -> None:
        if n_tokens < 1:
            raise ValueError("input_tokens must be >= 1")
        self.tok = tokenizer
        self.n = n_tokens
        self.n_special = len(tokenizer.encode("", add_special_tokens=True))
        need = max(n_tokens + 64, 64) + self.OFFSET_SPAN + 16
        words, k = [], 0
        ids: list[int] = []
        while len(ids) < need:
            words.extend(_word(k + j) for j in range(256))
            k += 256
            ids = tokenizer.encode(" ".join(words), add_special_tokens=False)
        self.body_ids = ids

    def length(self, text: str) -> int:
        """Token count of ``text`` with special tokens, as the harness would see it untruncated."""
        return len(self.tok.encode(text, add_special_tokens=True))

    def build(self, index: int) -> str:
        """Text for input ``index``: length ``n`` if reachable, else the nearest length found."""
        offset = (index * 7) % self.OFFSET_SPAN
        body = max(self.n - self.n_special, 1)
        best_text, best_err = "", None
        for _ in range(6):
            text = self.tok.decode(self.body_ids[offset : offset + body])
            got = self.length(text)
            err = abs(got - self.n)
            if best_err is None or err < best_err:
                best_text, best_err = text, err
            if got == self.n:
                break
            body = max(body + (self.n - got), 1)
        return best_text


def build_inputs(tokenizer, n: int, n_tokens: int) -> tuple[list[str], list[int]]:
    """``n`` texts of ``n_tokens`` tokens each (best effort) and their actual token lengths."""
    builder = InputBuilder(tokenizer, n_tokens)
    texts = [builder.build(i) for i in range(n)]
    return texts, [builder.length(t) for t in texts]


def synth_probe_set(n: int, texts: list[str] | None = None):
    """Deterministic probe set of ``n`` items with unique ids.

    Texts come from ``texts`` when given, else from tiny_reference (suffixed with the index).
    """
    from behavior_engine.core.types import ProbeItem, ProbeSet
    from behavior_engine.probes import tiny_reference

    if texts is not None and len(texts) != n:
        raise ValueError(f"texts has {len(texts)} entries, expected {n}")
    base = tiny_reference().items
    items = tuple(
        ProbeItem(
            id=f"bench-{i:06d}",
            text=texts[i] if texts is not None else f"{base[i % len(base)].text} [{i}]",
            label=i % 4,
        )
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
    p.add_argument(
        "--input-tokens",
        type=int,
        default=None,
        help="tokens per synthetic input incl. special tokens (default: --max-length)",
    )
    p.add_argument("--per-token-inputs", type=int, default=0, help="capture.per_token_inputs")
    p.add_argument("--store", default=None, help="default: temporary directory")
    p.add_argument("--budget-seconds", type=float, default=3600.0)
    return p.parse_args(argv)


def _token_stats(lengths: list[int]) -> dict[str, float]:
    """Mean/min/max of token lengths."""
    return {
        "mean": round(sum(lengths) / len(lengths), 2) if lengths else 0.0,
        "min": min(lengths, default=0),
        "max": max(lengths, default=0),
    }


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark, print a JSON report, return the process exit code.

    Exit codes: 0 within budget, 2 over budget, 1 for invalid arguments.
    """
    args = parse_args(argv)
    input_tokens = args.input_tokens if args.input_tokens is not None else args.max_length
    if input_tokens < 1 or input_tokens > args.max_length:
        print(
            f"error: --input-tokens must be in [1, --max-length={args.max_length}], "
            f"got {input_tokens}",
            file=sys.stderr,
        )
        return 1
    import torch

    from behavior_engine.core import CaptureSpec, GenerationSpec, ModelSpec, ProbeSetRef, RunConfig
    from behavior_engine.harness import load_model
    from behavior_engine.harness.pipeline import execute_run
    from behavior_engine.store import ActivationStore

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.startswith("cuda")
    spec = ModelSpec(args.model, task=args.task, dtype=args.dtype, device=device)
    t0 = time.perf_counter()
    loaded = load_model(spec)  # load once; reported separately from the run
    if cuda:
        torch.cuda.synchronize()
    load_seconds = time.perf_counter() - t0
    layers = args.layers or evenly_spaced(loaded.n_hidden_states or 2)
    generation = GenerationSpec(max_new_tokens=args.max_new_tokens)
    cfg = RunConfig(
        model=spec,
        probe_set=ProbeSetRef(PROBE_NAME, PROBE_VERSION),
        capture=CaptureSpec(
            layers=tuple(layers), pools=("mean", "last"), per_token_inputs=args.per_token_inputs
        ),
        generation=generation,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    texts, built_lengths = build_inputs(loaded.tokenizer, args.n_inputs, input_tokens)
    probe_set = synth_probe_set(args.n_inputs, texts)
    tmp = None if args.store else tempfile.mkdtemp(prefix="bae-bench-")
    store = ActivationStore(args.store or tmp)
    try:
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(torch.device(device))
        start = time.perf_counter()
        run_id = execute_run(cfg, store=store, probes=probe_set, loaded=loaded)
        if cuda:
            torch.cuda.synchronize()
        wall = time.perf_counter() - start
        ips = args.n_inputs / wall if wall > 0 else float("inf")
        projected = 10000 / ips if ips > 0 else float("inf")
        try:  # authoritative lengths as the harness saw them
            lengths = [int(x) for x in store.open(run_id).outputs()["n_tokens"]]
        except Exception:
            lengths = built_lengths
        store_bytes = dir_size(Path(store.root) / "runs" / run_id)
        report = {
            "model": args.model,
            "n_inputs": args.n_inputs,
            "n_layers": len(layers),
            "layers": layers,
            "requested_input_tokens": input_tokens,
            "token_lengths": _token_stats(lengths),
            "exact_token_length": bool(lengths) and min(lengths) == max(lengths) == input_tokens,
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "dtype": args.dtype,
            "per_token_inputs": args.per_token_inputs,
            "generation": {
                "max_new_tokens": generation.max_new_tokens,
                "do_sample": generation.do_sample,
                "temperature": generation.temperature,
                "top_p": generation.top_p,
                "top_k": generation.top_k,
                "num_samples": generation.num_samples,
            },
            "model_load_seconds": round(load_seconds, 3),
            "wall_seconds": round(wall, 3),
            "inputs_per_second": round(ips, 3),
            "projected_seconds_for_10k": round(projected, 1),
            "budget_seconds": args.budget_seconds,
            "within_budget": projected <= args.budget_seconds,
            "device": device,
            "store_bytes": store_bytes,
            "projected_store_bytes_for_10k": round(store_bytes * 10000 / args.n_inputs),
        }
        if cuda:
            report["gpu"] = torch.cuda.get_device_name(torch.device(device))
            report["peak_gpu_memory_bytes"] = int(
                torch.cuda.max_memory_allocated(torch.device(device))
            )
        print(json.dumps(report))
        return 0 if report["within_budget"] else 2
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
