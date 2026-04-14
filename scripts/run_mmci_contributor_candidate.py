#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run a small/medium MMCI candidate job for the prime-utility reservoir")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--benchmark-digit-corpus", choices=("bridge_recursive", "channel_list_bridge"), default="bridge_recursive")
    ap.add_argument("--population-size", type=int, default=12)
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--train-size", type=int, default=1024)
    ap.add_argument("--val-size", type=int, default=256)
    ap.add_argument("--test-size", type=int, default=256)
    ap.add_argument("--benchmark-max-n", type=int, default=256)
    ap.add_argument("--benchmark-eval-max-n", type=int, default=512)
    ap.add_argument("--seed", type=int, default=123)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    cmd = [
        sys.executable,
        str((Path(__file__).resolve().parent / "run_mmci.py")),
        "--population-size",
        str(args.population_size),
        "--cycles",
        str(args.cycles),
        "--train-size",
        str(args.train_size),
        "--val-size",
        str(args.val_size),
        "--test-size",
        str(args.test_size),
        "--benchmark-digit-corpus",
        str(args.benchmark_digit_corpus),
        "--benchmark-max-n",
        str(args.benchmark_max_n),
        "--benchmark-eval-max-n",
        str(args.benchmark_eval_max_n),
        "--world-family",
        "recursive_structural",
        "--device",
        "cpu",
        "--gpu-stack",
        "none",
        "--jobs",
        "2",
        "--throughput-mode",
        "static",
        "--seed",
        str(args.seed),
        "--out-dir",
        str(args.out_dir.resolve()),
    ]
    raise SystemExit(subprocess.run(cmd, check=False).returncode)


if __name__ == "__main__":
    main()
