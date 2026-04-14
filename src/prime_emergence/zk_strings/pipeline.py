from __future__ import annotations

import argparse
import json
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from prime_emergence.gpu import GpuRuntime, GpuRuntimeConfig, GpuRuntimeError, format_runtime_lines, resolve_gpu_runtime
from prime_emergence.utils import ensure_dir, write_json

from .analysis import compute_alignment_rows
from .corpus import SearchCorpus, build_corpus, estimate_corpus_memory
from .discovery import (
    CandidateEvaluation,
    ConceptResult,
    DiscoveryStats,
    cluster_concepts,
    compute_heldout_stability,
    compute_masked_last_token_prediction,
    evaluate_candidate_batch_serial,
    evaluate_candidate_batch_worker,
    init_evaluation_worker,
    mine_statements,
    select_top_concepts,
)
from .enumerator import enumerate_predicates
from .language import sexpr
from .runtime import (
    BudgetTracker,
    configure_parent_runtime,
    default_max_rss_mb,
    iter_batches,
    multiprocessing_context,
    multiprocessing_context_name,
    resolve_jobs,
)
from .support import minimum_support_count

try:
    from scripts._progress import tqdm  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    from _progress import tqdm  # type: ignore


@dataclass(frozen=True)
class RunConfig:
    max_n: int
    bases: tuple[int, ...]
    pattern_max_len: int
    gap_max: int
    position_max: int
    max_boolean_depth: int
    top_k_concepts: int
    top_k_statements: int
    seed: int
    out_dir: Path
    jobs_requested: str
    batch_size: int
    max_candidates: int
    max_wall_seconds: float
    max_rss_mb: int
    checkpoint_every: int
    device: str = "auto"
    gpu_stack: str = "auto"
    gpu_memory_fraction: float | None = None
    gpu_batch_size: int = 64
    profile_hotspots: bool = False


@dataclass
class PipelineResult:
    manifest: dict[str, object]
    concepts: list[ConceptResult]
    statements: list
    prediction_rows: list[dict[str, object]]
    stability_rows: list[dict[str, object]]
    alignment_rows: list[dict[str, object]]


class _CorpusPreflightError(MemoryError):
    pass


def parse_bases(text: str) -> tuple[int, ...]:
    return tuple(sorted(int(part.strip()) for part in text.split(",") if part.strip()))


def build_argument_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="String-only zero-knowledge discovery over raw multi-base digit strings")
    ap.add_argument("--max-n", type=int, default=100_000)
    ap.add_argument("--bases", default="2,3,5,7,10")
    ap.add_argument("--pattern-max-len", type=int, default=3)
    ap.add_argument("--gap-max", type=int, default=2)
    ap.add_argument("--position-max", type=int, default=3)
    ap.add_argument("--max-boolean-depth", type=int, default=2)
    ap.add_argument("--top-k-concepts", type=int, default=40)
    ap.add_argument("--top-k-statements", type=int, default=80)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--jobs", default="auto")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-candidates", type=int, default=250_000)
    ap.add_argument("--max-wall-seconds", type=float, default=1800.0)
    ap.add_argument("--max-rss-mb", type=int, default=None)
    ap.add_argument("--checkpoint-every", type=int, default=500)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--gpu-stack", type=str, default="auto")
    ap.add_argument("--gpu-memory-fraction", type=float, default=None)
    ap.add_argument("--gpu-batch-size", type=int, default=64)
    ap.add_argument("--profile-hotspots", action="store_true")
    ap.add_argument("--out-dir", required=True)
    return ap


def config_from_namespace(args: argparse.Namespace) -> RunConfig:
    max_rss_mb = int(args.max_rss_mb) if args.max_rss_mb is not None else default_max_rss_mb()
    return RunConfig(
        max_n=int(args.max_n),
        bases=parse_bases(args.bases),
        pattern_max_len=int(args.pattern_max_len),
        gap_max=int(args.gap_max),
        position_max=int(args.position_max),
        max_boolean_depth=int(args.max_boolean_depth),
        top_k_concepts=int(args.top_k_concepts),
        top_k_statements=int(args.top_k_statements),
        seed=int(args.seed),
        out_dir=Path(args.out_dir),
        jobs_requested=str(args.jobs),
        batch_size=int(args.batch_size),
        max_candidates=int(args.max_candidates),
        max_wall_seconds=float(args.max_wall_seconds),
        max_rss_mb=int(max_rss_mb),
        checkpoint_every=int(args.checkpoint_every),
        device=str(args.device),
        gpu_stack=str(args.gpu_stack),
        gpu_memory_fraction=float(args.gpu_memory_fraction) if args.gpu_memory_fraction is not None else None,
        gpu_batch_size=int(args.gpu_batch_size),
        profile_hotspots=bool(args.profile_hotspots),
    )


def run_pipeline(config: RunConfig) -> PipelineResult:
    ensure_dir(config.out_dir)
    configure_parent_runtime()
    started = time.monotonic()
    corpus: SearchCorpus | None = None
    memory_preflight: dict[str, object] | None = None
    final_stats = DiscoveryStats()
    total_generated = 0
    evaluated_candidates = 0
    accepted_candidates = 0
    jobs_effective = 1
    rss_peak_mb = 0.0
    mp_context = multiprocessing_context_name()
    gpu_runtime: GpuRuntime | None = None
    hotspot_timings = _empty_hotspot_timings()

    try:
        gpu_runtime = resolve_gpu_runtime(
            GpuRuntimeConfig(
                device=config.device,
                gpu_stack=config.gpu_stack,
                gpu_memory_fraction=config.gpu_memory_fraction,
                gpu_batch_size=config.gpu_batch_size,
                profile_hotspots=config.profile_hotspots,
            ),
            subsystem="zk_strings",
            supports_gpu=False,
        )
        memory_preflight = _corpus_memory_preflight(config)
        if memory_preflight["status"] == "warning":
            warnings.warn(str(memory_preflight["message"]), RuntimeWarning)
        if memory_preflight["status"] == "error":
            manifest = build_manifest(
                config=config,
                corpus=None,
                stats=final_stats,
                total_generated=0,
                evaluated_candidates=0,
                accepted_candidates=0,
                jobs_effective=jobs_effective,
                elapsed_seconds=time.monotonic() - started,
                rss_peak_mb=0.0,
                stop_reason="memory_preflight_limit",
                status="failed",
                mp_context=mp_context,
                memory_preflight=memory_preflight,
                gpu_runtime=gpu_runtime,
                hotspot_timings=hotspot_timings,
            )
            _write_manifest(config.out_dir, manifest)
            _write_failure_report(config.out_dir, manifest, str(memory_preflight["message"]))
            raise _CorpusPreflightError(str(memory_preflight["message"]))

        phase_started = time.monotonic()
        corpus, sidecar = build_corpus(config.max_n, config.bases, seed=config.seed)
        hotspot_timings["corpus_build_seconds"] += time.monotonic() - phase_started
        phase_started = time.monotonic()
        predicates = enumerate_predicates(
            corpus.observed,
            bases=config.bases,
            pattern_max_len=config.pattern_max_len,
            gap_max=config.gap_max,
            position_max=config.position_max,
            max_boolean_depth=config.max_boolean_depth,
        )
        hotspot_timings["predicate_enumeration_seconds"] += time.monotonic() - phase_started
        predicate_texts = sorted(sexpr(predicate) for predicate in predicates)
        total_generated = len(predicate_texts)
        candidate_budget_hit = total_generated > config.max_candidates
        if candidate_budget_hit:
            predicate_texts = predicate_texts[: config.max_candidates]

        jobs_effective = max(1, min(resolve_jobs(config.jobs_requested), len(predicate_texts) or 1))
        phase_started = time.monotonic()
        evaluation = _evaluate_candidates(
            predicate_texts,
            corpus=corpus,
            config=config,
            jobs_effective=jobs_effective,
        )
        hotspot_timings["candidate_evaluation_seconds"] += time.monotonic() - phase_started
        stop_reason = evaluation["stop_reason"]
        if stop_reason is None and candidate_budget_hit:
            stop_reason = "max_candidates"

        phase_started = time.monotonic()
        concepts, _, _ = select_top_concepts(
            evaluation["survivors"],
            total_count=len(corpus.observed.row_ids),
            top_k=config.top_k_concepts,
            archive_candidate_cap=max(10 * config.top_k_concepts, config.top_k_concepts),
        )
        statements = mine_statements(concepts, top_k=config.top_k_statements)
        prediction_rows = compute_masked_last_token_prediction(
            concepts,
            observed_split=corpus.observed,
            heldout_split=corpus.heldout,
        )
        stability_rows = compute_heldout_stability(
            concepts,
            observed_split=corpus.observed,
            heldout_split=corpus.heldout,
        )
        alignment_rows = compute_alignment_rows(concepts, heldout_split=corpus.heldout, sidecar=sidecar)
        clusters = cluster_concepts(concepts)
        hotspot_timings["postprocess_seconds"] += time.monotonic() - phase_started

        final_stats = evaluation["stats"]
        final_stats.archived = len(concepts)
        evaluated_candidates = int(evaluation["evaluated_candidates"])
        accepted_candidates = int(evaluation["accepted_candidates"])
        elapsed_seconds = float(evaluation["tracker"].elapsed())
        rss_peak_mb = float(evaluation["tracker"].rss_peak_mb)
        manifest = build_manifest(
            config=config,
            corpus=corpus,
            stats=final_stats,
            total_generated=total_generated,
            evaluated_candidates=evaluated_candidates,
            accepted_candidates=accepted_candidates,
            jobs_effective=jobs_effective,
            elapsed_seconds=elapsed_seconds,
            rss_peak_mb=rss_peak_mb,
            stop_reason=stop_reason,
            mp_context=mp_context,
            memory_preflight=memory_preflight,
            gpu_runtime=gpu_runtime,
            hotspot_timings=hotspot_timings,
        )

        _write_concepts(config.out_dir, concepts)
        _write_compression_gain(config.out_dir, concepts)
        _write_manifest(config.out_dir, manifest)
        _write_statements(config.out_dir, statements)
        pd.DataFrame(prediction_rows).to_csv(config.out_dir / "heldout_prediction.csv", index=False)
        pd.DataFrame(stability_rows).to_csv(config.out_dir / "heldout_stability.csv", index=False)
        pd.DataFrame(alignment_rows).to_csv(config.out_dir / "alignment_eval.csv", index=False)
        write_json(config.out_dir / "pattern_clusters.json", clusters)
        report_lines = build_report(
            config=config,
            corpus=corpus,
            stats=final_stats.to_json(),
            concepts=concepts,
            statements=statements,
            prediction_rows=prediction_rows,
            stability_rows=stability_rows,
            alignment_rows=alignment_rows,
            manifest=manifest,
            gpu_runtime=gpu_runtime,
            hotspot_timings=hotspot_timings,
        )
        (config.out_dir / "report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

        return PipelineResult(
            manifest=manifest,
            concepts=concepts,
            statements=statements,
            prediction_rows=prediction_rows,
            stability_rows=stability_rows,
            alignment_rows=alignment_rows,
        )
    except _CorpusPreflightError:
        raise
    except GpuRuntimeError as exc:
        manifest = build_manifest(
            config=config,
            corpus=corpus,
            stats=final_stats,
            total_generated=total_generated,
            evaluated_candidates=evaluated_candidates,
            accepted_candidates=accepted_candidates,
            jobs_effective=jobs_effective,
            elapsed_seconds=time.monotonic() - started,
            rss_peak_mb=rss_peak_mb,
            stop_reason=f"exception:{type(exc).__name__}",
            status="failed",
            mp_context=mp_context,
            memory_preflight=memory_preflight,
            gpu_runtime=gpu_runtime,
            hotspot_timings=hotspot_timings,
        )
        _write_manifest(config.out_dir, manifest)
        _write_failure_report(config.out_dir, manifest, str(exc))
        raise
    except Exception as exc:
        manifest = build_manifest(
            config=config,
            corpus=corpus,
            stats=final_stats,
            total_generated=total_generated,
            evaluated_candidates=evaluated_candidates,
            accepted_candidates=accepted_candidates,
            jobs_effective=jobs_effective,
            elapsed_seconds=time.monotonic() - started,
            rss_peak_mb=rss_peak_mb,
            stop_reason=f"exception:{type(exc).__name__}",
            status="failed",
            mp_context=mp_context,
            memory_preflight=memory_preflight,
            gpu_runtime=gpu_runtime,
            hotspot_timings=hotspot_timings,
        )
        _write_manifest(config.out_dir, manifest)
        _write_failure_report(config.out_dir, manifest, str(exc))
        raise


def build_report(
    *,
    config: RunConfig,
    corpus: SearchCorpus,
    stats: dict[str, int],
    concepts: list[ConceptResult],
    statements,
    prediction_rows,
    stability_rows,
    alignment_rows,
    manifest: dict[str, object],
    gpu_runtime: GpuRuntime | None,
    hotspot_timings: dict[str, float],
) -> list[str]:
    lines = [
        "PRIMAT-ZK Strings v1.1 report",
        "",
        f"status: {manifest['status']}",
        f"stop_reason: {manifest['stop_reason']}",
        f"elapsed_seconds: {manifest['elapsed_seconds']:.3f}",
        f"jobs_requested: {manifest['jobs_requested']}",
        f"jobs_effective: {manifest['jobs_effective']}",
        f"multiprocessing_context: {manifest['multiprocessing_context']}",
        f"rss_peak_mb: {manifest['rss_peak_mb']:.2f}",
        f"batch_size: {manifest['batch_size']}",
        f"max_candidates: {manifest['max_candidates']}",
        f"max_wall_seconds: {manifest['max_wall_seconds']}",
        f"max_rss_mb: {manifest['max_rss_mb']}",
        f"max_n: {config.max_n}",
        f"bases: {', '.join(str(base) for base in corpus.bases)}",
        f"corpus_memory_preflight: {manifest['corpus_memory_preflight']['status']}",
        f"corpus_memory_estimated_peak_mb: {manifest['corpus_memory_preflight']['estimated_peak_mb']:.2f}",
        f"observed_count: {len(corpus.observed.row_ids)}",
        f"heldout_count: {len(corpus.heldout.row_ids)}",
        "",
        "GPU runtime:",
    ]
    lines.extend(format_runtime_lines(gpu_runtime) if gpu_runtime is not None else ["- unavailable"])
    lines.extend(["", "Hotspot timings:"])
    for key, value in sorted(hotspot_timings.items()):
        lines.append(f"- {key}={float(value):.6f}")
    lines.extend(
        [
            "",
            f"enumerated_predicates: {stats['enumerated']}",
            f"trivial_filtered: {stats['trivial_filtered']}",
            f"support_filtered: {stats['support_filtered']}",
            f"semantic_filtered: {stats['semantic_filtered']}",
            f"archived_concepts: {stats['archived']}",
            "",
            "Top concepts by compression score:",
        ]
    )
    for concept in concepts[:10]:
        lines.append(
            f"- score={concept.score:.4f} comp={concept.compression_component:.4f} "
            f"cov={concept.observed_coverage:.4f} :: {concept.formula_pretty}"
        )
    lines.extend(["", "Top statements:"])
    for statement in statements[:10]:
        lines.append(
            f"- [{statement.kind}] score={statement.score:.4f} conf={statement.confidence:.4f} "
            f"cov={statement.coverage:.4f} :: {statement.text}"
        )

    valid_rows = [row for row in prediction_rows if row.get("n_samples")]
    if valid_rows:
        mean_acc = sum(float(row["accuracy"]) for row in valid_rows if row["accuracy"] is not None) / len(valid_rows)
        mean_loss = sum(float(row["log_loss_bits"]) for row in valid_rows if row["log_loss_bits"] is not None) / len(valid_rows)
        lines.extend(
            [
                "",
                "Held-out masked last-token summary:",
                f"- mean_accuracy={mean_acc:.4f}",
                f"- mean_log_loss_bits={mean_loss:.4f}",
            ]
        )

    if stability_rows:
        rho = stability_rows[0].get("heldout_rank_correlation", 0.0)
        lines.extend(["", f"Held-out compression rank correlation: {rho:.4f}"])

    lines.extend(["", "Held-out alignment snapshot:"])
    for row in alignment_rows[:10]:
        lines.append(
            f"- prime={row['prime_fraction']:.4f} square={row['square_fraction']:.4f} "
            f"semiprime={row['semiprime_fraction']:.4f} :: {row['pretty']}"
        )

    lines.extend(
        [
            "",
            "Corpus preflight:",
            f"- status={manifest['corpus_memory_preflight']['status']}",
            f"- estimated_peak_mb={manifest['corpus_memory_preflight']['estimated_peak_mb']:.2f}",
            f"- warning_threshold_mb={manifest['corpus_memory_preflight']['warning_threshold_mb']:.2f}",
            f"- error_threshold_mb={manifest['corpus_memory_preflight']['error_threshold_mb']:.2f}",
            "",
            "Method note:",
            "The active engine used only raw digit-string channels plus base labels.",
            "It had no arithmetic operators, arithmetic evaluator, or arithmetic truth signal.",
            "Any prime/composite interpretation in the alignment table is post-hoc analyst interpretation only.",
        ]
    )
    return lines


def build_manifest(
    *,
    config: RunConfig,
    corpus: SearchCorpus | None,
    stats: DiscoveryStats,
    total_generated: int,
    evaluated_candidates: int,
    accepted_candidates: int,
    jobs_effective: int,
    elapsed_seconds: float,
    rss_peak_mb: float,
    stop_reason: str | None,
    status: str | None = None,
    mp_context: str | None = None,
    memory_preflight: dict[str, object] | None = None,
    gpu_runtime: GpuRuntime | None = None,
    hotspot_timings: dict[str, float] | None = None,
) -> dict[str, object]:
    budget_hit = stop_reason in {"max_candidates", "max_wall_seconds", "max_rss_mb"}
    status = status or ("partial" if stop_reason is not None else "completed")
    observed_count = int(len(corpus.observed.row_ids)) if corpus is not None else 0
    heldout_count = int(len(corpus.heldout.row_ids)) if corpus is not None else 0
    return {
        "status": status,
        "stop_reason": stop_reason,
        "budget_hit": bool(budget_hit),
        "elapsed_seconds": float(elapsed_seconds),
        "evaluated_candidates": int(evaluated_candidates),
        "accepted_candidates": int(accepted_candidates),
        "jobs_requested": config.jobs_requested,
        "jobs_effective": int(jobs_effective),
        "multiprocessing_context": str(mp_context or multiprocessing_context_name()),
        "batch_size": int(config.batch_size),
        "rss_peak_mb": float(rss_peak_mb),
        "max_n": int(config.max_n),
        "bases": list(config.bases),
        "pattern_max_len": int(config.pattern_max_len),
        "gap_max": int(config.gap_max),
        "position_max": int(config.position_max),
        "max_boolean_depth": int(config.max_boolean_depth),
        "top_k_concepts": int(config.top_k_concepts),
        "top_k_statements": int(config.top_k_statements),
        "seed": int(config.seed),
        "observed_count": observed_count,
        "heldout_count": heldout_count,
        "total_generated_candidates": int(total_generated),
        "max_candidates": int(config.max_candidates),
        "max_wall_seconds": float(config.max_wall_seconds),
        "max_rss_mb": int(config.max_rss_mb),
        "checkpoint_every": int(config.checkpoint_every),
        "gpu_request": {
            "device": config.device,
            "gpu_stack": config.gpu_stack,
            "gpu_memory_fraction": config.gpu_memory_fraction,
            "gpu_batch_size": int(config.gpu_batch_size),
            "profile_hotspots": bool(config.profile_hotspots),
        },
        "gpu_runtime": gpu_runtime.to_json() if gpu_runtime is not None else None,
        "hotspot_timings": {
            key: float(value) for key, value in (hotspot_timings or _empty_hotspot_timings()).items()
        },
        "corpus_memory_preflight": memory_preflight or {},
        "discovery_stats": stats.to_json(),
        "outputs": [
            "concepts.jsonl",
            "statements.jsonl",
            "pattern_clusters.json",
            "compression_gain.csv",
            "heldout_prediction.csv",
            "heldout_stability.csv",
            "alignment_eval.csv",
            "report.txt",
            "run_manifest.json",
        ],
    }


def _evaluate_candidates(
    candidate_texts: list[str],
    *,
    corpus: SearchCorpus,
    config: RunConfig,
    jobs_effective: int,
) -> dict[str, object]:
    tracker = BudgetTracker(
        max_wall_seconds=float(config.max_wall_seconds),
        max_rss_mb=float(config.max_rss_mb),
        start_time=0.0,
    )
    tracker.start_time = tracker.time_fn()
    stats = DiscoveryStats()
    survivors: dict[str, CandidateEvaluation] = {}
    accepted_candidates = 0
    evaluated_candidates = 0
    archive_candidate_cap = max(10 * config.top_k_concepts, config.top_k_concepts)
    next_checkpoint = max(1, config.checkpoint_every)
    stop_reason: str | None = None
    progress = tqdm(total=len(candidate_texts), desc="scoring concepts", unit="expr")

    def ingest_batch(batch_results: Sequence[CandidateEvaluation]) -> None:
        nonlocal accepted_candidates, evaluated_candidates, next_checkpoint
        concepts_before = accepted_candidates
        batch_stats = _ingest_evaluations(
            batch_results,
            survivors=survivors,
            stats=stats,
            total_count=len(corpus.observed.row_ids),
            archive_candidate_cap=archive_candidate_cap,
        )
        evaluated_candidates += len(batch_results)
        accepted_candidates += batch_stats
        progress.update(len(batch_results))
        if accepted_candidates >= next_checkpoint:
            concepts = _checkpoint_concepts(
                config=config,
                corpus=corpus,
                stats=stats,
                survivors=survivors.values(),
                tracker=tracker,
                jobs_effective=jobs_effective,
                accepted_candidates=accepted_candidates,
                evaluated_candidates=evaluated_candidates,
                stop_reason="in_progress",
                total_generated=len(candidate_texts),
            )
            del concepts
            next_checkpoint += max(1, config.checkpoint_every)
        if accepted_candidates < concepts_before:
            raise RuntimeError("Accepted candidate count regressed")

    batches = iter_batches(candidate_texts, config.batch_size)
    if jobs_effective == 1:
        for batch in batches:
            ingest_batch(evaluate_candidate_batch_serial(batch, split=corpus.observed))
            stop_reason = tracker.budget_hit()
            if stop_reason is not None:
                break
        progress.close()
        return {
            "survivors": list(survivors.values()),
            "stats": stats,
            "accepted_candidates": accepted_candidates,
            "evaluated_candidates": evaluated_candidates,
            "stop_reason": stop_reason,
            "tracker": tracker,
        }

    ctx = multiprocessing_context()
    pending = {}
    completed = {}
    next_submit = 0
    next_process = 0
    max_inflight = max(1, jobs_effective * 2)
    drain_deadline = None

    with ProcessPoolExecutor(
        max_workers=jobs_effective,
        mp_context=ctx,
        initializer=init_evaluation_worker,
        initargs=(corpus.observed,),
    ) as executor:
        while next_submit < len(batches) and len(pending) < max_inflight:
            future = executor.submit(evaluate_candidate_batch_worker, batches[next_submit])
            pending[future] = next_submit
            next_submit += 1

        while pending:
            done, _ = wait(tuple(pending), timeout=0.2, return_when=FIRST_COMPLETED)
            if not done:
                stop_reason = tracker.budget_hit()
                if stop_reason is not None:
                    drain_deadline = tracker.time_fn() + 10.0
                    break
                continue

            for future in done:
                batch_index = pending.pop(future)
                completed[batch_index] = future.result()

            while next_process in completed:
                batch_results = completed.pop(next_process)
                ingest_batch(batch_results)
                next_process += 1
                stop_reason = tracker.budget_hit()
                if stop_reason is not None:
                    drain_deadline = tracker.time_fn() + 10.0
                    break
                while stop_reason is None and next_submit < len(batches) and len(pending) < max_inflight:
                    future = executor.submit(evaluate_candidate_batch_worker, batches[next_submit])
                    pending[future] = next_submit
                    next_submit += 1
            if stop_reason is not None:
                break

        if stop_reason is not None and pending:
            while pending and tracker.time_fn() < (drain_deadline or tracker.time_fn()):
                done, _ = wait(tuple(pending), timeout=0.2, return_when=FIRST_COMPLETED)
                if not done:
                    continue
                for future in done:
                    batch_index = pending.pop(future)
                    completed[batch_index] = future.result()
                while next_process in completed:
                    batch_results = completed.pop(next_process)
                    ingest_batch(batch_results)
                    next_process += 1
            executor.shutdown(wait=False, cancel_futures=True)

    progress.close()
    return {
        "survivors": list(survivors.values()),
        "stats": stats,
        "accepted_candidates": accepted_candidates,
        "evaluated_candidates": evaluated_candidates,
        "stop_reason": stop_reason,
        "tracker": tracker,
    }


def _ingest_evaluations(
    evaluations: Sequence[CandidateEvaluation],
    *,
    survivors: dict[str, CandidateEvaluation],
    stats: DiscoveryStats,
    total_count: int,
    archive_candidate_cap: int,
) -> int:
    accepted = 0
    min_support = minimum_support_count(total_count)
    for evaluation in sorted(evaluations, key=lambda item: item.formula_sexpr):
        stats.enumerated += 1
        if evaluation.true_count == 0 or evaluation.true_count == total_count:
            stats.trivial_filtered += 1
            continue
        if evaluation.true_count < min_support:
            stats.support_filtered += 1
            continue

        current = survivors.get(evaluation.mask_hash)
        if current is not None:
            stats.semantic_filtered += 1
            if evaluation.base_rank_key > current.base_rank_key:
                survivors[evaluation.mask_hash] = evaluation
            continue

        survivors[evaluation.mask_hash] = evaluation
        accepted += 1
        if len(survivors) > archive_candidate_cap:
            worst_key = min(survivors, key=lambda mask_hash: survivors[mask_hash].base_rank_key)
            del survivors[worst_key]
    return accepted


def _checkpoint_concepts(
    *,
    config: RunConfig,
    corpus: SearchCorpus,
    stats: DiscoveryStats,
    survivors: Iterable[CandidateEvaluation],
    tracker: BudgetTracker,
    jobs_effective: int,
    accepted_candidates: int,
    evaluated_candidates: int,
    stop_reason: str,
    total_generated: int,
) -> list[ConceptResult]:
    concepts = select_top_concepts(
        list(survivors),
        total_count=len(corpus.observed.row_ids),
        top_k=config.top_k_concepts,
        archive_candidate_cap=max(10 * config.top_k_concepts, config.top_k_concepts),
    )[0]
    stats.archived = len(concepts)
    manifest = build_manifest(
        config=config,
        corpus=corpus,
        stats=stats,
        total_generated=total_generated,
        evaluated_candidates=evaluated_candidates,
        accepted_candidates=accepted_candidates,
        jobs_effective=jobs_effective,
        elapsed_seconds=tracker.elapsed(),
        rss_peak_mb=tracker.rss_peak_mb,
        stop_reason=stop_reason,
    )
    _write_concepts(config.out_dir, concepts)
    _write_compression_gain(config.out_dir, concepts)
    _write_manifest(config.out_dir, manifest)
    return concepts


def _write_concepts(out_dir: Path, concepts: Sequence[ConceptResult]) -> None:
    with (out_dir / "concepts.jsonl").open("w", encoding="utf-8") as handle:
        for rank, concept in enumerate(concepts, start=1):
            payload = concept.to_json()
            payload["rank"] = rank
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


def _write_statements(out_dir: Path, statements) -> None:
    with (out_dir / "statements.jsonl").open("w", encoding="utf-8") as handle:
        for rank, statement in enumerate(statements, start=1):
            payload = statement.to_json()
            payload["rank"] = rank
            handle.write(json.dumps(payload, sort_keys=True) + "\n")


def _write_compression_gain(out_dir: Path, concepts: Sequence[ConceptResult]) -> None:
    rows = [
        {
            "formula": concept.formula_sexpr,
            "pretty": concept.formula_pretty,
            "compression_gain_bits": concept.compression_gain_bits,
            "formula_bits": concept.formula_bits,
            "compression_component": concept.compression_component,
            "observed_coverage": concept.observed_coverage,
            "coverage_score": concept.coverage_score,
            "novelty": concept.novelty,
            "score": concept.score,
        }
        for concept in concepts
    ]
    pd.DataFrame(rows).to_csv(out_dir / "compression_gain.csv", index=False)


def _write_manifest(out_dir: Path, manifest: dict[str, object]) -> None:
    write_json(out_dir / "run_manifest.json", manifest)


def _corpus_memory_preflight(config: RunConfig) -> dict[str, object]:
    estimate = estimate_corpus_memory(config.max_n, config.bases)
    warning_threshold_mb = 0.70 * float(config.max_rss_mb)
    error_threshold_mb = 0.90 * float(config.max_rss_mb)
    status = "ok"
    message: str | None = None
    if estimate.estimated_peak_mb >= error_threshold_mb:
        status = "error"
        message = (
            f"Estimated corpus peak memory {estimate.estimated_peak_mb:.2f} MiB exceeds "
            f"the hard preflight limit of {error_threshold_mb:.2f} MiB. "
            "Reduce --max-n or the selected bases, or increase --max-rss-mb."
        )
    elif estimate.estimated_peak_mb >= warning_threshold_mb:
        status = "warning"
        message = (
            f"Estimated corpus peak memory {estimate.estimated_peak_mb:.2f} MiB exceeds "
            f"the warning threshold of {warning_threshold_mb:.2f} MiB."
        )
    return {
        "status": status,
        "message": message,
        "estimated_peak_bytes": int(estimate.estimated_peak_bytes),
        "estimated_peak_mb": float(estimate.estimated_peak_mb),
        "raw_string_bytes": int(estimate.raw_string_bytes),
        "warning_threshold_mb": float(warning_threshold_mb),
        "error_threshold_mb": float(error_threshold_mb),
        "overhead_multiplier": float(estimate.overhead_multiplier),
        "row_count": int(estimate.row_count),
        "observed_count": int(estimate.observed_count),
        "heldout_count": int(estimate.heldout_count),
        "max_chars_by_base": {str(base): int(width) for base, width in estimate.max_chars_by_base.items()},
    }


def _write_failure_report(out_dir: Path, manifest: dict[str, object], message: str) -> None:
    preflight = manifest.get("corpus_memory_preflight", {})
    lines = [
        "PRIMAT-ZK Strings v1.1 failure report",
        "",
        f"status: {manifest['status']}",
        f"stop_reason: {manifest['stop_reason']}",
        f"elapsed_seconds: {manifest['elapsed_seconds']:.3f}",
        f"multiprocessing_context: {manifest['multiprocessing_context']}",
        f"message: {message}",
    ]
    runtime = manifest.get("gpu_runtime")
    if runtime:
        lines.extend(["", "GPU runtime:"])
        for key in ("requested_device", "requested_stack", "resolved_device", "resolved_stack", "using_gpu", "reason"):
            lines.append(f"- {key}={runtime.get(key)}")
    hotspot_timings = manifest.get("hotspot_timings", {})
    if hotspot_timings:
        lines.extend(["", "Hotspot timings:"])
        for key, value in sorted(hotspot_timings.items()):
            lines.append(f"- {key}={float(value):.6f}")
    if preflight:
        lines.extend(
            [
                "",
                "Corpus preflight:",
                f"- status={preflight.get('status')}",
                f"- estimated_peak_mb={float(preflight.get('estimated_peak_mb', 0.0)):.2f}",
                f"- warning_threshold_mb={float(preflight.get('warning_threshold_mb', 0.0)):.2f}",
                f"- error_threshold_mb={float(preflight.get('error_threshold_mb', 0.0)):.2f}",
            ]
        )
    (out_dir / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _empty_hotspot_timings() -> dict[str, float]:
    return {
        "corpus_build_seconds": 0.0,
        "predicate_enumeration_seconds": 0.0,
        "candidate_evaluation_seconds": 0.0,
        "postprocess_seconds": 0.0,
    }
