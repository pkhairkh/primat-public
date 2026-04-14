#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

try:
    from scripts._path_setup import *  # type: ignore  # noqa: F401,F403
except ModuleNotFoundError:  # pragma: no cover
    from _path_setup import *  # type: ignore  # noqa: F401,F403

from prime_emergence.mmci.benchmark import BenchmarkConfig, run_mmci_benchmark
from prime_emergence.mmci.engine import MMCIConfig, run_mmci


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run the MMCI digit-benchmark comparison table")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/mmci_benchmark"))
    ap.add_argument("--population-size", type=int, default=12)
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--max-symbols", type=int, default=16)
    ap.add_argument("--max-rules", type=int, default=32)
    ap.add_argument("--max-term-depth", type=int, default=8)
    ap.add_argument("--max-term-nodes", type=int, default=64)
    ap.add_argument("--rewrite-step-cap", type=int, default=128)
    ap.add_argument("--train-size", type=int, default=512)
    ap.add_argument("--val-size", type=int, default=128)
    ap.add_argument("--test-size", type=int, default=128)
    ap.add_argument("--latent-proposer-weight", type=float, default=0.25)
    ap.add_argument("--subtree-proposer-weight", type=float, default=0.30)
    ap.add_argument("--antiunify-proposer-weight", type=float, default=0.25)
    ap.add_argument("--evolutionary-weight", type=float, default=0.20)
    ap.add_argument("--benchmark-digit-corpus", type=str, choices=("digits", "bridge_recursive", "channel_list_bridge"), default="digits")
    ap.add_argument("--benchmark-max-n", type=int, default=256)
    ap.add_argument("--benchmark-eval-max-n", type=int, default=None)
    ap.add_argument("--benchmark-focus-mode", type=str, choices=("default", "rich", "rich_structural"), default="default")
    ap.add_argument("--world-family", type=str, choices=("default", "recursive_structural"), default="default")
    ap.add_argument("--benchmark-bases", type=str, default="2,10")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--gpu-stack", type=str, default="auto")
    ap.add_argument("--gpu-memory-fraction", type=float, default=None)
    ap.add_argument("--gpu-batch-size", type=int, default=64)
    ap.add_argument("--profile-hotspots", action="store_true")
    ap.add_argument("--prefer-torch-latent", action="store_true")
    ap.add_argument("--jobs", type=str, default="auto")
    ap.add_argument("--latent-score-pool-size", type=int, default=0)
    ap.add_argument("--throughput-mode", type=str, choices=("static", "adaptive"), default="static")
    ap.add_argument("--target-cpu-util", type=float, default=80.0)
    ap.add_argument("--min-jobs", type=int, default=4)
    ap.add_argument("--max-jobs", type=str, default="auto")
    ap.add_argument("--scheduler-interval-seconds", type=float, default=2.0)
    ap.add_argument("--gpu-batch-min", type=int, default=512)
    ap.add_argument("--gpu-batch-max", type=int, default=4096)
    ap.add_argument("--gpu-queue-depth", type=int, default=3)
    ap.add_argument("--latent-score-pool-min", type=int, default=2048)
    ap.add_argument("--latent-score-pool-max", type=int, default=8192)
    return ap


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    benchmark_config = BenchmarkConfig(
        digit_corpus=args.benchmark_digit_corpus,
        max_n=args.benchmark_max_n,
        eval_max_n=args.benchmark_eval_max_n,
        focus_mode=args.benchmark_focus_mode,
        bases=tuple(sorted(int(part.strip()) for part in args.benchmark_bases.split(",") if part.strip())),
    )
    if args.run_dir is None:
        mmci_config = MMCIConfig(
            population_size=args.population_size,
            cycles=args.cycles,
            seed=args.seed,
            max_symbols=args.max_symbols,
            max_rules=args.max_rules,
            max_term_depth=args.max_term_depth,
            max_term_nodes=args.max_term_nodes,
            rewrite_step_cap=args.rewrite_step_cap,
            train_size=args.train_size,
            val_size=args.val_size,
            test_size=args.test_size,
            latent_proposer_weight=args.latent_proposer_weight,
            subtree_proposer_weight=args.subtree_proposer_weight,
            antiunify_proposer_weight=args.antiunify_proposer_weight,
            evolutionary_weight=args.evolutionary_weight,
            benchmark_digit_corpus=args.benchmark_digit_corpus,
            benchmark_max_n=args.benchmark_max_n,
            benchmark_eval_max_n=args.benchmark_eval_max_n,
            benchmark_focus_mode=args.benchmark_focus_mode,
            world_family=args.world_family,
            benchmark_bases=benchmark_config.bases,
            out_dir=args.out_dir,
            device=args.device,
            gpu_stack=args.gpu_stack,
            gpu_memory_fraction=args.gpu_memory_fraction,
            gpu_batch_size=args.gpu_batch_size,
            profile_hotspots=args.profile_hotspots,
            prefer_torch_latent=args.prefer_torch_latent,
            jobs=str(args.jobs),
            latent_score_pool_size=int(args.latent_score_pool_size),
            throughput_mode=str(args.throughput_mode),
            target_cpu_util=float(args.target_cpu_util),
            min_jobs=int(args.min_jobs),
            max_jobs=str(args.max_jobs),
            scheduler_interval_seconds=float(args.scheduler_interval_seconds),
            gpu_batch_min=int(args.gpu_batch_min),
            gpu_batch_max=int(args.gpu_batch_max),
            gpu_queue_depth=int(args.gpu_queue_depth),
            latent_score_pool_min=int(args.latent_score_pool_min),
            latent_score_pool_max=int(args.latent_score_pool_max),
        )
        run_mmci(mmci_config)
        run_dir = mmci_config.out_dir
    else:
        run_dir = args.run_dir
    comparisons = run_mmci_benchmark(benchmark_config, run_dir=run_dir)
    print(f"Wrote benchmark comparison table to: {Path(run_dir) / 'benchmark_comparison.csv'}")
    print(f"Rows: {len(comparisons)}")


if __name__ == "__main__":
    main()
