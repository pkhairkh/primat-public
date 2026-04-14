from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import queue
import statistics
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, as_completed, wait
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Iterable

import psutil

from prime_emergence.gpu import (
    GpuRuntime,
    GpuRuntimeConfig,
    GpuRuntimeError,
    detect_visible_cuda_devices,
    format_runtime_lines,
    resolve_gpu_runtime,
)
from prime_emergence.utils import ensure_dir, now_utc_iso
from prime_emergence.zk_strings.runtime import (
    configure_parent_runtime,
    configure_worker_runtime,
    multiprocessing_context,
    multiprocessing_context_name,
    resolve_jobs,
    total_rss_mb,
)

from .benchmark import BenchmarkConfig, build_benchmark_world
from .edits import AddMacro, AddRule, TheoryEdit, TransferResult, anonymize_edit, instantiate_schema_term, serialize_edit
from .laws import LawCandidate, confirm_law_candidates, mine_law_candidates
from .mdl import MDLBreakdown, SnapshotMDLScore, fit_mdl_model, score_snapshot, score_split
from .proposers import (
    LatentBatchRequest,
    LatentProfile,
    benchmark_latent_backend,
    make_latent_backend,
    mutate_world,
    propose_antiunify_rules,
    propose_latent_batch,
    propose_subtree_macros,
)
from .terms import Node, Term, contains_vars, iter_terms, match, parse
from .transfer import score_translated_edit, score_translated_world_edits
from .worlds import GenerationBudgets, WorldSnapshot, WorldSpec, apply_edit, bootstrap_world, reanalyze_terms, snapshot_world


@dataclass(frozen=True)
class FrontierRecord:
    instance_id: str
    world_id: str
    parent_instance_id: str | None
    cycle: int
    status: str
    internal_train_gain: float
    internal_validation_gain: float
    internal_test_gain: float
    external_validation_gain: float
    external_test_gain: float
    theory_bits: float
    replay_cv: float
    support_ratio: float
    active: bool
    core: bool
    post_filtered: bool
    benchmark_val_bits: float | None
    benchmark_test_bits: float | None
    active_edit_count: int
    transferability_prior: float
    notes: str

    def to_json(self) -> dict[str, object]:
        return {
            "instance_id": self.instance_id,
            "world_id": self.world_id,
            "parent_instance_id": self.parent_instance_id,
            "cycle": self.cycle,
            "status": self.status,
            "internal_train_gain": self.internal_train_gain,
            "internal_validation_gain": self.internal_validation_gain,
            "internal_test_gain": self.internal_test_gain,
            "external_validation_gain": self.external_validation_gain,
            "external_test_gain": self.external_test_gain,
            "theory_bits": self.theory_bits,
            "replay_cv": self.replay_cv,
            "support_ratio": self.support_ratio,
            "active": self.active,
            "core": self.core,
            "post_filtered": self.post_filtered,
            "benchmark_val_bits": self.benchmark_val_bits,
            "benchmark_test_bits": self.benchmark_test_bits,
            "active_edit_count": self.active_edit_count,
            "transferability_prior": self.transferability_prior,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class MMCIConfig:
    population_size: int = 48
    cycles: int = 20
    seed: int = 123
    max_symbols: int = 16
    max_rules: int = 32
    max_term_depth: int = 8
    max_term_nodes: int = 64
    rewrite_step_cap: int = 128
    train_size: int = 20_000
    val_size: int = 5_000
    test_size: int = 5_000
    latent_proposer_weight: float = 0.25
    subtree_proposer_weight: float = 0.30
    antiunify_proposer_weight: float = 0.25
    evolutionary_weight: float = 0.20
    benchmark_digit_corpus: str = "digits"
    benchmark_max_n: int = 256
    benchmark_eval_max_n: int | None = None
    benchmark_focus_mode: str = "default"
    world_family: str = "default"
    benchmark_bases: tuple[int, ...] = (2, 10)
    out_dir: Path = Path("artifacts/mmci")
    device: str = "auto"
    gpu_stack: str = "auto"
    gpu_memory_fraction: float | None = None
    gpu_batch_size: int = 512
    profile_hotspots: bool = False
    prefer_torch_latent: bool = False
    jobs: str = "auto"
    latent_score_pool_size: int = 0
    throughput_mode: str = "static"
    target_cpu_util: float = 80.0
    min_jobs: int = 8
    max_jobs: str = "auto"
    scheduler_interval_seconds: float = 2.0
    gpu_batch_min: int = 512
    gpu_batch_max: int = 4096
    gpu_queue_depth: int = 4
    latent_score_pool_min: int = 4096
    latent_score_pool_max: int = 16384
    experiment_intent: str = "engineering_soak"
    seed_run_dir: Path | None = None
    seed_package: Path | None = None
    seed_world_limit: int = 12
    seed_edit_limit: int = 256
    seed_law_limit: int = 128
    seed_replay_weight: float = 1.0


@dataclass(frozen=True)
class MMCIResult:
    config: MMCIConfig
    population: list[FrontierRecord]
    frontier: list[FrontierRecord]
    transfer_results: list[TransferResult]
    law_candidates: list[LawCandidate]
    law_confirmed: list[LawCandidate]
    manifest: dict[str, object]


@dataclass(frozen=True)
class _ParallelRuntime:
    jobs_requested: str
    jobs_effective: int
    multiprocessing_context: str
    throughput_mode: str
    target_cpu_util: float
    min_jobs: int
    max_jobs: int
    scheduler_interval_seconds: float

    def to_json(self) -> dict[str, object]:
        return {
            "jobs_requested": self.jobs_requested,
            "jobs_effective": self.jobs_effective,
            "multiprocessing_context": self.multiprocessing_context,
            "throughput_mode": self.throughput_mode,
            "target_cpu_util": self.target_cpu_util,
            "min_jobs": self.min_jobs,
            "max_jobs": self.max_jobs,
            "scheduler_interval_seconds": self.scheduler_interval_seconds,
        }


@dataclass(frozen=True)
class _BenchmarkContext:
    snapshot: WorldSnapshot
    val_baseline: float
    test_baseline: float
    allow_transfer_triples: bool


@dataclass(frozen=True)
class _BootstrapTask:
    task_index: int
    world_id: str
    instance_id: str
    seed: int
    budgets: GenerationBudgets
    world_family: str


@dataclass(frozen=True)
class _BootstrapTaskResult:
    task_index: int
    state: _WorldState | None


@dataclass(frozen=True)
class _CandidateTask:
    task_index: int
    proposer: str
    cycle: int
    child_instance_id: str
    parent_world_id: str
    parent_instance_id: str
    parent_spec: WorldSpec
    parent_snapshot: WorldSnapshot
    parent_active_edits: tuple[TheoryEdit, ...]
    edit: TheoryEdit | None = None
    child_spec: WorldSpec | None = None


@dataclass(frozen=True)
class _CandidateTaskResult:
    task_index: int
    proposer: str
    parent_world_id: str
    parent_instance_id: str
    edit: TheoryEdit | None
    state: _WorldState | None


@dataclass(frozen=True)
class _LawTask:
    task_index: int
    spec: WorldSpec
    snapshot: WorldSnapshot


@dataclass(frozen=True)
class _LawTaskResult:
    task_index: int
    candidate_laws: tuple[LawCandidate, ...]
    confirmed_laws: tuple[LawCandidate, ...]


@dataclass(frozen=True)
class _TelemetrySample:
    sample_index: int
    elapsed_seconds: float
    cpu_util: float
    cpu_util_ewma: float
    load_norm: float
    rss_mb: float
    active_cpu_slots: int
    queued_cpu_tasks: int
    gpu_util: float | None
    gpu_mem_mb: int | None
    gpu_batch_size: int
    gpu_queue_depth: int
    queued_gpu_batches: int
    latent_pool_size: int
    realized_gpu_batch_count: int
    last_gpu_batch_size: int
    last_gpu_request_wait_seconds: float
    last_gpu_batch_latency_seconds: float

    def to_json(self) -> dict[str, object]:
        return {
            "sample_index": self.sample_index,
            "elapsed_seconds": self.elapsed_seconds,
            "cpu_util": self.cpu_util,
            "cpu_util_ewma": self.cpu_util_ewma,
            "load_norm": self.load_norm,
            "rss_mb": self.rss_mb,
            "active_cpu_slots": self.active_cpu_slots,
            "queued_cpu_tasks": self.queued_cpu_tasks,
            "gpu_util": self.gpu_util,
            "gpu_mem_mb": self.gpu_mem_mb,
            "gpu_batch_size": self.gpu_batch_size,
            "gpu_queue_depth": self.gpu_queue_depth,
            "queued_gpu_batches": self.queued_gpu_batches,
            "latent_pool_size": self.latent_pool_size,
            "realized_gpu_batch_count": self.realized_gpu_batch_count,
            "last_gpu_batch_size": self.last_gpu_batch_size,
            "last_gpu_request_wait_seconds": self.last_gpu_request_wait_seconds,
            "last_gpu_batch_latency_seconds": self.last_gpu_batch_latency_seconds,
        }


@dataclass(frozen=True)
class _LatentQueueItem:
    request_index: int
    request: LatentBatchRequest
    future: Future
    submitted_at: float


@dataclass(frozen=True)
class _LatentBatchOutcome:
    latency_seconds: float
    request_count: int
    wait_seconds: float


class _AdaptiveThroughputController:
    def __init__(
        self,
        *,
        config: MMCIConfig,
        parallel_runtime: _ParallelRuntime,
        gpu_runtime: GpuRuntime,
        run_started: float,
        telemetry_path: Path,
    ) -> None:
        self.config = config
        self.parallel_runtime = parallel_runtime
        self.gpu_runtime = gpu_runtime
        self.run_started = run_started
        self.telemetry_path = telemetry_path
        self.memory_budget_mb = float(psutil.virtual_memory().total) / (1024.0 * 1024.0)
        self.active_cpu_slots = max(
            parallel_runtime.min_jobs,
            min(parallel_runtime.max_jobs, int(math.ceil(0.75 * parallel_runtime.jobs_effective))),
        )
        self.cpu_util_ewma = 0.0
        self.high_cpu_streak = 0
        self.over_target_streak = 0
        self.current_gpu_batch_size = max(config.gpu_batch_min, min(config.gpu_batch_max, int(gpu_runtime.gpu_batch_size)))
        self.current_latent_pool_size = max(
            config.latent_score_pool_min,
            min(config.latent_score_pool_max, int(config.latent_score_pool_size or config.latent_score_pool_min)),
        )
        self.current_gpu_queue_depth = max(1, int(config.gpu_queue_depth))
        self.gpu_starvation_seconds = 0.0
        self.cpu_backpressure_seconds = 0.0
        self.last_gpu_batch_latency = 0.0
        self.last_gpu_wait_seconds = 0.0
        self.last_gpu_batch_size = 0
        self.total_gpu_batch_seconds = 0.0
        self.total_gpu_wait_seconds = 0.0
        self.total_gpu_batch_requests = 0
        self.gpu_batch_latencies: list[float] = []
        self.gpu_batch_waits: list[float] = []
        self.gpu_batch_sizes: list[int] = []
        self.last_sample_time = 0.0
        self.sample_index = 0
        self.samples: list[_TelemetrySample] = []
        self.telemetry_path.write_text("", encoding="utf-8")
        psutil.cpu_percent(interval=None)

    @property
    def adaptive(self) -> bool:
        return self.parallel_runtime.throughput_mode == "adaptive"

    def maybe_sample(self, *, queued_cpu_tasks: int, queued_gpu_batches: int) -> _TelemetrySample | None:
        now = time.perf_counter()
        if not self.adaptive:
            return None
        if self.last_sample_time and (now - self.last_sample_time) < self.parallel_runtime.scheduler_interval_seconds:
            return None
        cpu_util = float(psutil.cpu_percent(interval=None))
        self.cpu_util_ewma = cpu_util if self.sample_index == 0 else ((0.35 * cpu_util) + (0.65 * self.cpu_util_ewma))
        if self.cpu_util_ewma > 90.0:
            self.high_cpu_streak += 1
        else:
            self.high_cpu_streak = 0
        if self.cpu_util_ewma > (self.parallel_runtime.target_cpu_util + 6.0):
            self.over_target_streak += 1
        else:
            self.over_target_streak = 0
        load_norm = _normalized_load(self.parallel_runtime.max_jobs)
        rss_mb = float(total_rss_mb())
        gpu_util, gpu_mem_mb = _selected_gpu_metrics(self.gpu_runtime)
        delta = 0.0 if self.last_sample_time == 0.0 else (now - self.last_sample_time)
        if queued_gpu_batches <= 0 and self.gpu_runtime.using_gpu:
            self.gpu_starvation_seconds += delta
        if queued_cpu_tasks > self.active_cpu_slots:
            self.cpu_backpressure_seconds += delta
        self._adjust_cpu_slots(queued_cpu_tasks=queued_cpu_tasks, rss_mb=rss_mb)
        self._adjust_gpu_tuning(queued_cpu_tasks=queued_cpu_tasks, queued_gpu_batches=queued_gpu_batches, gpu_util=gpu_util)
        sample = _TelemetrySample(
            sample_index=self.sample_index,
            elapsed_seconds=now - self.run_started,
            cpu_util=cpu_util,
            cpu_util_ewma=self.cpu_util_ewma,
            load_norm=load_norm,
            rss_mb=rss_mb,
            active_cpu_slots=self.active_cpu_slots,
            queued_cpu_tasks=queued_cpu_tasks,
            gpu_util=gpu_util,
            gpu_mem_mb=gpu_mem_mb,
            gpu_batch_size=self.current_gpu_batch_size,
            gpu_queue_depth=self.current_gpu_queue_depth,
            queued_gpu_batches=queued_gpu_batches,
            latent_pool_size=self.current_latent_pool_size,
            realized_gpu_batch_count=len(self.gpu_batch_sizes),
            last_gpu_batch_size=self.last_gpu_batch_size,
            last_gpu_request_wait_seconds=self.last_gpu_wait_seconds,
            last_gpu_batch_latency_seconds=self.last_gpu_batch_latency,
        )
        self.sample_index += 1
        self.last_sample_time = now
        self.samples.append(sample)
        with self.telemetry_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(sample.to_json(), sort_keys=True) + "\n")
        return sample

    def record_gpu_batch(self, outcome: _LatentBatchOutcome) -> None:
        if not self.gpu_runtime.using_gpu:
            return
        self.last_gpu_batch_latency = float(outcome.latency_seconds)
        self.last_gpu_wait_seconds = float(outcome.wait_seconds)
        self.last_gpu_batch_size = int(outcome.request_count)
        self.total_gpu_batch_seconds += float(outcome.latency_seconds)
        self.total_gpu_wait_seconds += float(outcome.wait_seconds)
        self.total_gpu_batch_requests += int(outcome.request_count)
        self.gpu_batch_latencies.append(float(outcome.latency_seconds))
        self.gpu_batch_waits.append(float(outcome.wait_seconds))
        self.gpu_batch_sizes.append(int(outcome.request_count))

    def summary(self) -> dict[str, object]:
        cpu_values = [sample.cpu_util for sample in self.samples]
        gpu_values = [sample.gpu_util for sample in self.samples if sample.gpu_util is not None]
        active_slots = [sample.active_cpu_slots for sample in self.samples]
        return {
            "throughput_mode": self.parallel_runtime.throughput_mode,
            "target_cpu_util": self.parallel_runtime.target_cpu_util,
            "min_jobs": self.parallel_runtime.min_jobs,
            "max_jobs": self.parallel_runtime.max_jobs,
            "mean_cpu_util": statistics.fmean(cpu_values) if cpu_values else None,
            "p95_cpu_util": _p95(cpu_values),
            "mean_gpu_util": statistics.fmean(gpu_values) if gpu_values else None,
            "p95_gpu_util": _p95(gpu_values),
            "average_active_cpu_slots": statistics.fmean(active_slots) if active_slots else None,
            "p95_active_cpu_slots": _p95(active_slots),
            "gpu_starvation_seconds": self.gpu_starvation_seconds,
            "cpu_backpressure_seconds": self.cpu_backpressure_seconds,
            "realized_gpu_batch_count": len(self.gpu_batch_sizes),
            "mean_gpu_batch_size": statistics.fmean(self.gpu_batch_sizes) if self.gpu_batch_sizes else None,
            "p95_gpu_batch_size": _p95([float(value) for value in self.gpu_batch_sizes]),
            "mean_gpu_batch_latency_seconds": statistics.fmean(self.gpu_batch_latencies) if self.gpu_batch_latencies else None,
            "p95_gpu_batch_latency_seconds": _p95(self.gpu_batch_latencies),
            "mean_gpu_request_wait_seconds": statistics.fmean(self.gpu_batch_waits) if self.gpu_batch_waits else None,
            "p95_gpu_request_wait_seconds": _p95(self.gpu_batch_waits),
        }

    def _adjust_cpu_slots(self, *, queued_cpu_tasks: int, rss_mb: float) -> None:
        if rss_mb >= (0.90 * self.memory_budget_mb):
            self.active_cpu_slots = max(self.parallel_runtime.min_jobs, self.active_cpu_slots - 2)
            self.current_gpu_queue_depth = 1
            return
        self.current_gpu_queue_depth = max(1, int(self.config.gpu_queue_depth))
        if self.high_cpu_streak >= 3:
            self.active_cpu_slots = max(self.parallel_runtime.min_jobs, self.active_cpu_slots - 2)
            self.high_cpu_streak = 0
            return
        if self.cpu_util_ewma < (self.parallel_runtime.target_cpu_util - 6.0) and queued_cpu_tasks > self.active_cpu_slots:
            self.active_cpu_slots = min(self.parallel_runtime.max_jobs, self.active_cpu_slots + 1)
        elif self.over_target_streak >= 2:
            self.active_cpu_slots = max(self.parallel_runtime.min_jobs, self.active_cpu_slots - 1)
            self.over_target_streak = 0

    def _adjust_gpu_tuning(self, *, queued_cpu_tasks: int, queued_gpu_batches: int, gpu_util: float | None) -> None:
        if not self.gpu_runtime.using_gpu:
            return
        if gpu_util is not None and gpu_util < 50.0 and queued_gpu_batches <= 0:
            self.current_gpu_batch_size = min(self.config.gpu_batch_max, max(self.config.gpu_batch_min, self.current_gpu_batch_size * 2))
            self.current_latent_pool_size = min(
                self.config.latent_score_pool_max,
                max(self.config.latent_score_pool_min, self.current_latent_pool_size * 2),
            )
        elif (gpu_util is not None and gpu_util > 90.0) or self.last_gpu_batch_latency > 0.5:
            self.current_gpu_batch_size = max(self.config.gpu_batch_min, max(1, self.current_gpu_batch_size // 2))
        if queued_cpu_tasks > (2 * self.active_cpu_slots):
            self.current_latent_pool_size = max(self.config.latent_score_pool_min, max(1, self.current_latent_pool_size // 2))


class _AdaptiveLatentGpuScheduler:
    _STOP = object()

    def __init__(
        self,
        *,
        backend,
        archive: tuple[TheoryEdit, ...],
        max_candidates: int,
        controller: _AdaptiveThroughputController,
    ) -> None:
        self.backend = backend
        self.archive = archive
        self.max_candidates = max_candidates
        self.controller = controller
        self._queue: queue.Queue[object] = queue.Queue()
        self._lock = threading.Lock()
        self._pending_requests = 0
        self._thread = threading.Thread(target=self._run, name="mmci-latent-gpu", daemon=True)
        self._thread.start()

    def submit(self, request_index: int, request: LatentBatchRequest) -> Future:
        future: Future = Future()
        with self._lock:
            self._pending_requests += 1
        self._queue.put(
            _LatentQueueItem(
                request_index=request_index,
                request=request,
                future=future,
                submitted_at=time.perf_counter(),
            )
        )
        return future

    def pending_batches(self) -> int:
        with self._lock:
            return int(math.ceil(self._pending_requests / float(max(1, self.controller.current_gpu_queue_depth))))

    def close(self) -> None:
        self._queue.put(self._STOP)
        self._thread.join(timeout=30.0)

    def _run(self) -> None:
        pending: list[_LatentQueueItem] = []
        first_pending_at: float | None = None
        while True:
            timeout = 0.05 if pending else 0.1
            try:
                item = self._queue.get(timeout=timeout)
            except queue.Empty:
                item = None
            if item is self._STOP:
                if pending:
                    self._flush_batch(pending)
                return
            if isinstance(item, _LatentQueueItem):
                pending.append(item)
                if first_pending_at is None:
                    first_pending_at = time.perf_counter()
            should_flush = False
            if pending:
                if len(pending) >= max(1, self.controller.current_gpu_queue_depth):
                    should_flush = True
                elif first_pending_at is not None and (time.perf_counter() - first_pending_at) >= 0.05:
                    should_flush = True
            if should_flush:
                batch_size = max(1, min(len(pending), self.controller.current_gpu_queue_depth))
                batch = pending[:batch_size]
                pending = pending[batch_size:]
                first_pending_at = time.perf_counter() if pending else None
                self._flush_batch(batch)

    def _flush_batch(self, batch: list[_LatentQueueItem]) -> None:
        started = time.perf_counter()
        wait_seconds = max(0.0, started - min(item.submitted_at for item in batch))
        try:
            proposals = propose_latent_batch(
                self.backend,
                tuple(item.request for item in batch),
                self.archive,
                max_candidates=self.max_candidates,
                score_pool_size=self.controller.current_latent_pool_size,
                gpu_batch_size_override=self.controller.current_gpu_batch_size,
            )
            for item, candidate_group in zip(batch, proposals, strict=True):
                item.future.set_result(candidate_group)
        except Exception as exc:  # pragma: no cover - exercised via integration failures
            for item in batch:
                item.future.set_exception(exc)
        finally:
            latency = time.perf_counter() - started
            with self._lock:
                self._pending_requests = max(0, self._pending_requests - len(batch))
            self.controller.record_gpu_batch(
                _LatentBatchOutcome(
                    latency_seconds=latency,
                    request_count=len(batch),
                    wait_seconds=wait_seconds,
                )
            )


def _normalized_load(max_jobs: int) -> float:
    try:
        return float(os.getloadavg()[0]) / float(max(1, max_jobs))
    except (AttributeError, OSError):
        return 0.0


def _selected_gpu_metrics(gpu_runtime: GpuRuntime) -> tuple[float | None, int | None]:
    if not gpu_runtime.using_gpu or gpu_runtime.selected_device_index is None:
        return None, None
    for device in detect_visible_cuda_devices():
        if device.index == gpu_runtime.selected_device_index:
            return (
                float(device.utilization_gpu) if device.utilization_gpu is not None else None,
                int(device.used_memory_mb) if device.used_memory_mb is not None else None,
            )
    return None, None


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = min(len(ordered) - 1, int(math.floor(0.95 * (len(ordered) - 1))))
    return ordered[index]


def _state_id(state: _WorldState) -> str:
    return str(state.spec.instance_id or state.spec.world_id)


def _make_instance_id(*, parent_instance_id: str | None, cycle: int, proposer: str, task_index: int, fingerprint: object) -> str:
    payload = json.dumps(
        {
            "parent_instance_id": parent_instance_id or "",
            "cycle": int(cycle),
            "proposer": str(proposer),
            "task_index": int(task_index),
            "fingerprint": fingerprint,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"s_{digest}"


def _edit_fingerprint(edit: TheoryEdit | None) -> object:
    return serialize_edit(edit) if edit is not None else None


def _spec_fingerprint(spec: WorldSpec | None) -> object:
    if spec is None:
        return None
    return {
        "world_id": spec.world_id,
        "signature": sorted(spec.signature.items()),
        "precedence": list(spec.precedence),
        "rule_ids": [rule.rule_id for rule in spec.rules],
        "macro_ids": [macro.macro_id for macro in spec.macros],
    }


def _population_integrity(states_in: list[_WorldState], states_out: list[_WorldState]) -> dict[str, object]:
    in_ids = [_state_id(state) for state in states_in]
    out_ids = [_state_id(state) for state in states_out]
    return {
        "population_integrity_ok": len(states_in) == len(states_out) == len(set(out_ids)) and len(in_ids) == len(set(in_ids)),
        "ranking_state_count_in": len(states_in),
        "ranking_state_count_out": len(states_out),
        "duplicate_input_instance_ids": len(in_ids) - len(set(in_ids)),
        "duplicate_output_instance_ids": len(out_ids) - len(set(out_ids)),
    }


@dataclass(frozen=True)
class _WorldState:
    spec: WorldSpec
    snapshot: WorldSnapshot
    score: SnapshotMDLScore
    baseline_score: SnapshotMDLScore
    train_gain: float
    val_gain: float
    test_gain: float
    replay_gains: tuple[float, ...]
    replay_cv: float
    support_ratio: float
    active_edits: tuple[TheoryEdit, ...]
    transfer_results: tuple[TransferResult, ...]
    external_val_gain: float
    external_test_gain: float
    benchmark_val_bits: float | None
    benchmark_test_bits: float | None
    transferability_prior: float
    active: bool
    core: bool
    cycle: int
    status: str
    notes: str

    @property
    def instance_id(self) -> str:
        return str(self.spec.instance_id or self.spec.world_id)

    def to_record(self, *, post_filtered: bool) -> FrontierRecord:
        return FrontierRecord(
            instance_id=self.instance_id,
            world_id=self.spec.world_id,
            parent_instance_id=self.spec.parent_instance_id,
            cycle=self.cycle,
            status=self.status,
            internal_train_gain=self.train_gain,
            internal_validation_gain=self.val_gain,
            internal_test_gain=self.test_gain,
            external_validation_gain=self.external_val_gain,
            external_test_gain=self.external_test_gain,
            theory_bits=self.score.val.theory_bits,
            replay_cv=self.replay_cv,
            support_ratio=self.support_ratio,
            active=self.active,
            core=self.core,
            post_filtered=post_filtered,
            benchmark_val_bits=self.benchmark_val_bits,
            benchmark_test_bits=self.benchmark_test_bits,
            active_edit_count=len(self.active_edits),
            transferability_prior=self.transferability_prior,
            notes=self.notes,
        )

    def population_row(self) -> dict[str, object]:
        return {
            "instance_id": self.instance_id,
            "world_id": self.spec.world_id,
            "parent_instance_id": self.spec.parent_instance_id,
            "parent_world_id": self.spec.parent_world_id,
            "cycle": self.cycle,
            "status": self.status,
            "active": self.active,
            "core": self.core,
            "signature_size": len(self.spec.signature),
            "rule_count": len(self.spec.rules),
            "macro_count": len(self.spec.macros),
            "internal_train_gain": self.train_gain,
            "internal_validation_gain": self.val_gain,
            "internal_test_gain": self.test_gain,
            "external_validation_gain": self.external_val_gain,
            "external_test_gain": self.external_test_gain,
            "theory_bits": self.score.val.theory_bits,
            "replay_cv": self.replay_cv,
            "support_ratio": self.support_ratio,
            "active_edit_ids": [getattr(edit, "edit_id", "") for edit in self.active_edits],
            "transferability_prior": self.transferability_prior,
            "notes": self.notes,
        }


def build_argument_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run the MMCI autotelic world-invention engine")
    ap.add_argument("--population-size", type=int, default=48)
    ap.add_argument("--cycles", type=int, default=20)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--max-symbols", type=int, default=16)
    ap.add_argument("--max-rules", type=int, default=32)
    ap.add_argument("--max-term-depth", type=int, default=8)
    ap.add_argument("--max-term-nodes", type=int, default=64)
    ap.add_argument("--rewrite-step-cap", type=int, default=128)
    ap.add_argument("--train-size", type=int, default=20_000)
    ap.add_argument("--val-size", type=int, default=5_000)
    ap.add_argument("--test-size", type=int, default=5_000)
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
    ap.add_argument("--gpu-batch-size", type=int, default=512)
    ap.add_argument("--profile-hotspots", action="store_true")
    ap.add_argument("--prefer-torch-latent", action="store_true")
    ap.add_argument("--jobs", type=str, default="auto")
    ap.add_argument("--latent-score-pool-size", type=int, default=0)
    ap.add_argument("--throughput-mode", type=str, choices=("static", "adaptive"), default="static")
    ap.add_argument("--target-cpu-util", type=float, default=80.0)
    ap.add_argument("--min-jobs", type=int, default=8)
    ap.add_argument("--max-jobs", type=str, default="auto")
    ap.add_argument("--scheduler-interval-seconds", type=float, default=2.0)
    ap.add_argument("--gpu-batch-min", type=int, default=512)
    ap.add_argument("--gpu-batch-max", type=int, default=4096)
    ap.add_argument("--gpu-queue-depth", type=int, default=4)
    ap.add_argument("--latent-score-pool-min", type=int, default=4096)
    ap.add_argument("--latent-score-pool-max", type=int, default=16384)
    ap.add_argument("--experiment-intent", type=str, choices=("engineering_soak", "claim_candidate"), default="engineering_soak")
    ap.add_argument("--seed-run-dir", type=Path, default=None)
    ap.add_argument("--seed-package", type=Path, default=None)
    ap.add_argument("--seed-world-limit", type=int, default=12)
    ap.add_argument("--seed-edit-limit", type=int, default=256)
    ap.add_argument("--seed-law-limit", type=int, default=128)
    ap.add_argument("--seed-replay-weight", type=float, default=1.0)
    ap.add_argument("--out-dir", type=Path, required=True)
    return ap


def config_from_namespace(args: argparse.Namespace) -> MMCIConfig:
    gpu_stack = str(args.gpu_stack)
    if bool(args.prefer_torch_latent) and gpu_stack == "auto":
        gpu_stack = "torch"
    return MMCIConfig(
        population_size=int(args.population_size),
        cycles=int(args.cycles),
        seed=int(args.seed),
        max_symbols=int(args.max_symbols),
        max_rules=int(args.max_rules),
        max_term_depth=int(args.max_term_depth),
        max_term_nodes=int(args.max_term_nodes),
        rewrite_step_cap=int(args.rewrite_step_cap),
        train_size=int(args.train_size),
        val_size=int(args.val_size),
        test_size=int(args.test_size),
        latent_proposer_weight=float(args.latent_proposer_weight),
        subtree_proposer_weight=float(args.subtree_proposer_weight),
        antiunify_proposer_weight=float(args.antiunify_proposer_weight),
        evolutionary_weight=float(args.evolutionary_weight),
        benchmark_digit_corpus=str(args.benchmark_digit_corpus),
        benchmark_max_n=int(args.benchmark_max_n),
        benchmark_eval_max_n=int(args.benchmark_eval_max_n) if args.benchmark_eval_max_n is not None else None,
        benchmark_focus_mode=str(args.benchmark_focus_mode),
        world_family=str(args.world_family),
        benchmark_bases=_parse_bases(args.benchmark_bases),
        out_dir=Path(args.out_dir),
        device=str(args.device),
        gpu_stack=gpu_stack,
        gpu_memory_fraction=float(args.gpu_memory_fraction) if args.gpu_memory_fraction is not None else None,
        gpu_batch_size=int(args.gpu_batch_size),
        profile_hotspots=bool(args.profile_hotspots),
        prefer_torch_latent=bool(args.prefer_torch_latent),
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
        experiment_intent=str(args.experiment_intent),
        seed_run_dir=Path(args.seed_run_dir) if args.seed_run_dir is not None else None,
        seed_package=Path(args.seed_package) if args.seed_package is not None else None,
        seed_world_limit=int(args.seed_world_limit),
        seed_edit_limit=int(args.seed_edit_limit),
        seed_law_limit=int(args.seed_law_limit),
        seed_replay_weight=float(args.seed_replay_weight),
    )


def _resolve_parallel_runtime(config: MMCIConfig) -> _ParallelRuntime:
    max_jobs = _resolve_max_jobs(config.max_jobs)
    jobs_text = str(config.jobs).strip().lower()
    if jobs_text == "auto":
        jobs_ceiling = max_jobs
    else:
        jobs_ceiling = resolve_jobs(config.jobs)
    jobs_effective = max(1, min(jobs_ceiling, max_jobs))
    min_jobs = max(1, min(int(config.min_jobs), jobs_effective))
    return _ParallelRuntime(
        jobs_requested=str(config.jobs),
        jobs_effective=jobs_effective,
        multiprocessing_context=multiprocessing_context_name(),
        throughput_mode=str(config.throughput_mode),
        target_cpu_util=float(config.target_cpu_util),
        min_jobs=min_jobs,
        max_jobs=max_jobs,
        scheduler_interval_seconds=float(config.scheduler_interval_seconds),
    )


def _resolve_max_jobs(value: str | int) -> int:
    if isinstance(value, int):
        return max(1, int(value))
    text = str(value).strip().lower()
    if text == "auto":
        physical = psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True) or 1
        return max(1, int(physical))
    return max(1, int(text))


def _initialize_mmci_worker() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    configure_worker_runtime(thread_limit=1)


def _task_executor(parallel_runtime: _ParallelRuntime):
    if parallel_runtime.jobs_effective <= 1:
        return nullcontext(None)
    return ProcessPoolExecutor(
        max_workers=parallel_runtime.jobs_effective,
        mp_context=multiprocessing_context(),
        initializer=_initialize_mmci_worker,
    )


def _run_ordered_tasks(tasks, worker_fn, *, executor, on_result=None):
    if not tasks:
        return []
    ordered_indices = [task.task_index for task in tasks]
    results = {}
    total = len(tasks)
    if executor is None:
        for completed, task in enumerate(tasks, start=1):
            result = worker_fn(task)
            results[result.task_index] = result
            if on_result is not None:
                on_result(completed, total, result)
        return [results[index] for index in ordered_indices]
    futures = {executor.submit(worker_fn, task): task.task_index for task in tasks}
    for completed, future in enumerate(as_completed(futures), start=1):
        result = future.result()
        results[result.task_index] = result
        if on_result is not None:
            on_result(completed, total, result)
    return [results[index] for index in ordered_indices]


def _run_controlled_tasks(
    tasks,
    worker_fn,
    *,
    executor,
    controller: _AdaptiveThroughputController | None,
    queued_gpu_batches_fn,
    on_result=None,
):
    if not tasks:
        return []
    if executor is None or controller is None or not controller.adaptive:
        return _run_ordered_tasks(tasks, worker_fn, executor=executor, on_result=on_result)
    ordered_indices = [task.task_index for task in tasks]
    pending = deque(tasks)
    in_flight: dict[Future, int] = {}
    results = {}
    completed = 0
    while pending or in_flight:
        controller.maybe_sample(
            queued_cpu_tasks=len(pending) + len(in_flight),
            queued_gpu_batches=int(queued_gpu_batches_fn()),
        )
        while pending and len(in_flight) < controller.active_cpu_slots:
            task = pending.popleft()
            future = executor.submit(worker_fn, task)
            in_flight[future] = task.task_index
        if not in_flight:
            continue
        done, _ = wait(
            tuple(in_flight),
            timeout=min(0.1, controller.parallel_runtime.scheduler_interval_seconds / 2.0),
            return_when=FIRST_COMPLETED,
        )
        if not done:
            continue
        for future in done:
            result = future.result()
            completed += 1
            results[result.task_index] = result
            in_flight.pop(future, None)
            if on_result is not None:
                on_result(completed, len(tasks), result)
    return [results[index] for index in ordered_indices]


def _evaluate_bootstrap_task(task: _BootstrapTask, *, benchmark_context: _BenchmarkContext) -> _BootstrapTaskResult:
    spec = bootstrap_world(task.world_id, seed=task.seed, budgets=task.budgets, world_family=task.world_family)
    spec = replace(spec, instance_id=task.instance_id, parent_world_id=None, parent_instance_id=None)
    state = _evaluate_world(
        spec,
        cycle=0,
        benchmark_snapshot=benchmark_context.snapshot,
        benchmark_val_baseline=benchmark_context.val_baseline,
        benchmark_test_baseline=benchmark_context.test_baseline,
        allow_transfer_triples=benchmark_context.allow_transfer_triples,
    )
    return _BootstrapTaskResult(task_index=task.task_index, state=state)


def _evaluate_candidate_task(task: _CandidateTask, *, benchmark_context: _BenchmarkContext) -> _CandidateTaskResult:
    if task.edit is not None:
        state = _evaluate_edit_candidate_from_parent(
            task.parent_spec,
            task.parent_snapshot,
            task.parent_active_edits,
            parent_world_id=task.parent_world_id,
            parent_instance_id=task.parent_instance_id,
            edit=task.edit,
            cycle=task.cycle,
            child_instance_id=task.child_instance_id,
            benchmark_snapshot=benchmark_context.snapshot,
            benchmark_val_baseline=benchmark_context.val_baseline,
            benchmark_test_baseline=benchmark_context.test_baseline,
            allow_transfer_triples=benchmark_context.allow_transfer_triples,
        )
    else:
        child_spec = task.child_spec
        if child_spec is None:
            state = None
        else:
            child_spec = replace(
                child_spec,
                instance_id=task.child_instance_id,
                parent_world_id=task.parent_world_id,
                parent_instance_id=task.parent_instance_id,
            )
            state = _evaluate_world(
                child_spec,
                cycle=task.cycle,
                benchmark_snapshot=benchmark_context.snapshot,
                benchmark_val_baseline=benchmark_context.val_baseline,
                benchmark_test_baseline=benchmark_context.test_baseline,
                allow_transfer_triples=benchmark_context.allow_transfer_triples,
                active_edits=task.parent_active_edits,
                note_prefix="mutation",
            )
            if state is not None and not (state.train_gain > 0.0 or state.val_gain > 0.0):
                state = None
    return _CandidateTaskResult(
        task_index=task.task_index,
        proposer=task.proposer,
        parent_world_id=task.parent_world_id,
        parent_instance_id=task.parent_instance_id,
        edit=task.edit,
        state=state,
    )


def _evaluate_law_task(task: _LawTask) -> _LawTaskResult:
    candidate_laws = tuple(mine_law_candidates(task.spec, task.snapshot))
    confirmed_laws = tuple(confirm_law_candidates(task.spec, task.snapshot, list(candidate_laws)))
    return _LawTaskResult(
        task_index=task.task_index,
        candidate_laws=candidate_laws,
        confirmed_laws=confirmed_laws,
    )


def _evaluate_cycle_candidates_adaptive(
    *,
    config: MMCIConfig,
    cycle: int,
    benchmark_context: _BenchmarkContext,
    executor,
    controller: _AdaptiveThroughputController,
    latent_backend,
    archive: tuple[TheoryEdit, ...],
    latent_worlds: list[_WorldState],
    latent_requests: tuple[LatentBatchRequest, ...],
    latent_return_count: int,
    base_candidate_tasks: list[_CandidateTask],
    progress_path: Path,
    heartbeat_path: Path,
    run_started: float,
) -> tuple[list[_CandidateTaskResult], float, dict[str, object]]:
    worker_fn = partial(_evaluate_candidate_task, benchmark_context=benchmark_context)
    pending_tasks = deque(base_candidate_tasks)
    in_flight: dict[Future, int] = {}
    results: dict[int, _CandidateTaskResult] = {}
    completed = 0
    accepted_candidates = 0
    invalid_candidates = 0
    next_task_index = len(base_candidate_tasks)
    candidate_started = time.perf_counter()
    gpu_batch_count_before = len(controller.gpu_batch_sizes)
    gpu_batch_wait_before = len(controller.gpu_batch_waits)
    gpu_batch_latency_before = len(controller.gpu_batch_latencies)
    latent_scheduler = _AdaptiveLatentGpuScheduler(
        backend=latent_backend,
        archive=archive,
        max_candidates=latent_return_count,
        controller=controller,
    )
    pending_latent = deque(
        (index, parent, request)
        for index, (parent, request) in enumerate(zip(latent_worlds, latent_requests, strict=True))
    )
    latent_futures: dict[Future, _WorldState] = {}
    try:
        def _cycle_gpu_metrics() -> dict[str, object]:
            sizes = controller.gpu_batch_sizes[gpu_batch_count_before:]
            waits = controller.gpu_batch_waits[gpu_batch_wait_before:]
            latencies = controller.gpu_batch_latencies[gpu_batch_latency_before:]
            return {
                "realized_gpu_batch_count": len(sizes),
                "realized_gpu_batch_size": _fmt_optional(statistics.fmean(sizes) if sizes else None),
                "realized_gpu_request_wait_seconds": _fmt_optional(statistics.fmean(waits) if waits else None),
                "realized_gpu_batch_latency_seconds": _fmt_optional(statistics.fmean(latencies) if latencies else None),
            }

        while pending_tasks or pending_latent or in_flight or latent_futures:
            while pending_latent and latent_scheduler.pending_batches() < controller.current_gpu_queue_depth:
                request_index, parent, request = pending_latent.popleft()
                latent_futures[latent_scheduler.submit(request_index, request)] = parent
            controller.maybe_sample(
                queued_cpu_tasks=len(pending_tasks) + len(in_flight),
                queued_gpu_batches=latent_scheduler.pending_batches(),
            )
            for future in [item for item in tuple(latent_futures) if item.done()]:
                parent = latent_futures.pop(future)
                for edit in future.result():
                    if not _edit_is_signature_compatible(edit, parent.spec.signature):
                        continue
                    task_index = next_task_index
                    pending_tasks.append(
                        _CandidateTask(
                            task_index=task_index,
                            proposer=latent_backend.name,
                            cycle=cycle,
                            child_instance_id=_make_instance_id(
                                parent_instance_id=parent.instance_id,
                                cycle=cycle,
                                proposer=latent_backend.name,
                                task_index=task_index,
                                fingerprint=_edit_fingerprint(edit),
                            ),
                            parent_world_id=parent.spec.world_id,
                            parent_instance_id=parent.instance_id,
                            parent_spec=parent.spec,
                            parent_snapshot=parent.snapshot,
                            parent_active_edits=parent.active_edits,
                            edit=edit,
                        )
                    )
                    next_task_index += 1
            while pending_tasks and len(in_flight) < controller.active_cpu_slots:
                task = pending_tasks.popleft()
                future = executor.submit(worker_fn, task)
                in_flight[future] = task.task_index
            if not in_flight:
                if latent_futures:
                    time.sleep(0.01)
                continue
            done_cpu, _ = wait(
                tuple(in_flight),
                timeout=min(0.05, controller.parallel_runtime.scheduler_interval_seconds / 4.0),
                return_when=FIRST_COMPLETED,
            )
            if not done_cpu:
                continue
            for future in done_cpu:
                result = future.result()
                in_flight.pop(future, None)
                results[result.task_index] = result
                completed += 1
                if result.state is None:
                    invalid_candidates += 1
                else:
                    accepted_candidates += 1
                if (completed % 4 == 0) or (not pending_tasks and not in_flight and not latent_futures):
                    _record_progress(
                        config,
                        progress_path,
                        heartbeat_path,
                                {
                                    "event": "candidate_progress",
                                    "stage": "candidate_evaluation",
                                    "cycle": cycle,
                                    "tasks_submitted": completed + len(pending_tasks) + len(in_flight) + len(pending_latent),
                                    "tasks_completed": completed,
                                    "accepted_candidates": accepted_candidates,
                                    "invalid_worlds": invalid_candidates,
                                    "queued_gpu_batches": latent_scheduler.pending_batches(),
                                    "active_cpu_slots": controller.active_cpu_slots,
                                    **_cycle_gpu_metrics(),
                                    "elapsed_seconds": time.perf_counter() - run_started,
                                },
                            )
    finally:
        latent_scheduler.close()
    ordered = [results[index] for index in sorted(results)]
    return ordered, time.perf_counter() - candidate_started, _cycle_gpu_metrics()


def run_mmci(config: MMCIConfig) -> MMCIResult:
    configure_parent_runtime(thread_limit=1)
    ensure_dir(config.out_dir)
    progress_path = config.out_dir / "cycle_progress.jsonl"
    heartbeat_path = config.out_dir / "run_progress.json"
    telemetry_path = config.out_dir / "runtime_telemetry.jsonl"
    progress_path.write_text("", encoding="utf-8")
    telemetry_path.write_text("", encoding="utf-8")
    parallel_runtime = _resolve_parallel_runtime(config)
    gpu_runtime = resolve_gpu_runtime(
        GpuRuntimeConfig(
            device=config.device,
            gpu_stack=config.gpu_stack,
            gpu_memory_fraction=config.gpu_memory_fraction,
            gpu_batch_size=config.gpu_batch_size,
            profile_hotspots=config.profile_hotspots,
        ),
        subsystem="mmci",
        supports_gpu=True,
        supported_stacks={"torch"},
    )
    run_started = time.perf_counter()
    controller = _AdaptiveThroughputController(
        config=config,
        parallel_runtime=parallel_runtime,
        gpu_runtime=gpu_runtime,
        run_started=run_started,
        telemetry_path=telemetry_path,
    )
    _record_progress(
        config,
        progress_path,
        heartbeat_path,
        {
            "event": "run_start",
            "elapsed_seconds": 0.0,
            "population_size_target": config.population_size,
            "cycles_target": config.cycles,
            "parallel_runtime": parallel_runtime.to_json(),
            "gpu_runtime": gpu_runtime.summary(),
        },
    )
    benchmark_config = BenchmarkConfig(
        digit_corpus=config.benchmark_digit_corpus,
        max_n=config.benchmark_max_n,
        eval_max_n=config.benchmark_eval_max_n,
        focus_mode=config.benchmark_focus_mode,
        bases=config.benchmark_bases,
    )
    benchmark_snapshot = build_benchmark_world(benchmark_config)
    benchmark_model = fit_mdl_model(benchmark_snapshot.spec, benchmark_snapshot.train)
    benchmark_val_baseline = score_split(benchmark_model, benchmark_snapshot.val, gpu_runtime=gpu_runtime).total_bits
    benchmark_test_baseline = score_split(benchmark_model, benchmark_snapshot.test, gpu_runtime=gpu_runtime).total_bits
    budgets = GenerationBudgets(
        max_symbols=config.max_symbols,
        max_rules=config.max_rules,
        max_term_depth=config.max_term_depth,
        max_term_nodes=config.max_term_nodes,
        rewrite_step_cap=config.rewrite_step_cap,
        train_size=config.train_size,
        val_size=config.val_size,
        test_size=config.test_size,
    )
    benchmark_context = _BenchmarkContext(
        snapshot=benchmark_snapshot,
        val_baseline=benchmark_val_baseline,
        test_baseline=benchmark_test_baseline,
        allow_transfer_triples=(
            config.experiment_intent == "claim_candidate"
            or (config.population_size >= 24 and config.cycles >= 8)
        ),
    )
    latent_backend = make_latent_backend(runtime=gpu_runtime, prefer_torch=config.prefer_torch_latent)
    seed_world_rows, seed_edit_rows, seed_law_rows, seed_package_summary = _resolve_seed_bundle(config)
    population: list[_WorldState] = []
    transfer_rows: list[TransferResult] = []
    theory_edits: list[dict[str, object]] = []
    seeded_archive: tuple[TheoryEdit, ...] = ()
    seed_summary: dict[str, object] | None = None
    integrity_summary: dict[str, object] = {
        "population_integrity_ok": True,
        "ranking_state_count_in": 0,
        "ranking_state_count_out": 0,
        "duplicate_input_instance_ids": 0,
        "duplicate_output_instance_ids": 0,
    }
    hotspot_timings = {
        "bootstrap_seconds": 0.0,
        "subtree_proposer_seconds": 0.0,
        "antiunify_proposer_seconds": 0.0,
        "latent_proposer_seconds": 0.0,
        "evolutionary_seconds": 0.0,
        "candidate_evaluation_seconds": 0.0,
        "law_mining_seconds": 0.0,
    }

    with _task_executor(parallel_runtime) as executor:
        seeded_states, seed_summary = _build_seeded_bootstrap_states(
            config,
            budgets,
            benchmark_context,
            gpu_runtime,
            seed_world_rows,
            seed_edit_rows,
        )
        _, seeded_archive = _group_seed_edits(seed_edit_rows, config.seed_edit_limit)
        if seed_summary is None:
            seed_summary = {
                "seed_source_run_dir": str(config.seed_run_dir) if config.seed_run_dir is not None else None,
                "seed_package": str(config.seed_package) if config.seed_package is not None else None,
                "seeded_world_count": 0,
                "seeded_edit_count": 0,
                "seed_bootstrap_edit_count": 0,
                "seed_archive_edit_count": len(seeded_archive),
                "seeded_law_count": min(len(seed_law_rows), config.seed_law_limit),
                "seed_strategy": "none",
            }
        else:
            seed_summary["seeded_law_count"] = min(len(seed_law_rows), config.seed_law_limit)
            seed_summary["seed_archive_edit_count"] = len(seeded_archive)
        random_bootstrap_target = max(config.population_size - len(seeded_states), 0)
        bootstrap_tasks = tuple(
            _BootstrapTask(
                task_index=index,
                world_id=f"world_{index}",
                instance_id=f"bootstrap_{index}",
                seed=config.seed + index,
                budgets=budgets,
                world_family=config.world_family,
            )
            for index in range(random_bootstrap_target)
        )
        bootstrap_started = time.perf_counter()
        bootstrap_invalid = 0
        bootstrap_interval = max(1, max(1, len(bootstrap_tasks)) // 8)

        def _on_bootstrap_result(completed: int, total: int, result: _BootstrapTaskResult) -> None:
            nonlocal bootstrap_invalid
            if result.state is None:
                bootstrap_invalid += 1
            if (completed % bootstrap_interval == 0) or (completed == total):
                _record_progress(
                    config,
                    progress_path,
                    heartbeat_path,
                    {
                        "event": "bootstrap_progress",
                        "stage": "bootstrap",
                        "worlds_evaluated": completed,
                        "population_count": completed - bootstrap_invalid,
                        "tasks_submitted": total,
                        "tasks_completed": completed,
                        "invalid_worlds": bootstrap_invalid,
                        "elapsed_seconds": time.perf_counter() - run_started,
                    },
                )

        bootstrap_results = _run_ordered_tasks(
            bootstrap_tasks,
            partial(_evaluate_bootstrap_task, benchmark_context=benchmark_context),
            executor=executor,
            on_result=_on_bootstrap_result,
        ) if not controller.adaptive else _run_controlled_tasks(
            bootstrap_tasks,
            partial(_evaluate_bootstrap_task, benchmark_context=benchmark_context),
            executor=executor,
            controller=controller,
            queued_gpu_batches_fn=lambda: 0,
            on_result=_on_bootstrap_result,
        )
        hotspot_timings["bootstrap_seconds"] += time.perf_counter() - bootstrap_started
        population = list(seeded_states)
        population.extend(result.state for result in bootstrap_results if result.state is not None)
        population = population[: config.population_size]
        _record_progress(
            config,
            progress_path,
            heartbeat_path,
            {
                "event": "bootstrap_complete",
                "stage": "bootstrap",
                "elapsed_seconds": time.perf_counter() - run_started,
                "population_count": len(population),
                "tasks_submitted": len(bootstrap_tasks),
                "tasks_completed": len(bootstrap_tasks),
                "invalid_worlds": bootstrap_invalid,
            },
        )
        if not population:
            manifest = _write_empty_artifacts(
                config,
                benchmark_config,
                gpu_runtime,
                parallel_runtime,
                controller.summary(),
                integrity_summary,
                hotspot_timings,
                None,
                progress_path=progress_path.name,
                telemetry_path=telemetry_path.name,
                seed_summary=seed_summary,
            )
            return MMCIResult(config, [], [], [], [], [], manifest)

        archive: tuple[TheoryEdit, ...] = seeded_archive
        for cycle in range(1, config.cycles + 1):
            ranked_population = _rank_population(population)
            integrity_summary = _population_integrity(population, ranked_population)
            if not bool(integrity_summary["population_integrity_ok"]):
                _record_progress(
                    config,
                    progress_path,
                    heartbeat_path,
                    {
                        "event": "population_integrity_failure",
                        "cycle": cycle,
                        "elapsed_seconds": time.perf_counter() - run_started,
                        **integrity_summary,
                    },
                )
                failed_population_records = [state.to_record(post_filtered=False) for state in population]
                manifest = _write_artifacts(
                    config,
                    benchmark_config,
                    gpu_runtime,
                    parallel_runtime,
                    controller.summary(),
                    integrity_summary,
                    hotspot_timings,
                    None,
                    progress_path.name,
                    telemetry_path.name,
                    population,
                    [],
                    failed_population_records,
                    [],
                    theory_edits,
                    transfer_rows,
                    [],
                    [],
                    seed_summary=seed_summary,
                    manifest_status="failed_population_integrity",
                )
                return MMCIResult(config, failed_population_records, [], transfer_rows, [], [], manifest)
            proposal_counts = _proposal_counts(config)
            ordered_worlds = ranked_population or population
            _record_progress(
                config,
                progress_path,
                heartbeat_path,
                {
                    "event": "cycle_start",
                    "cycle": cycle,
                    "elapsed_seconds": time.perf_counter() - run_started,
                    "population_count": len(population),
                    "proposal_counts": proposal_counts,
                },
            )

            candidate_tasks: list[_CandidateTask] = []
            for index in range(proposal_counts["subtree"]):
                parent = ordered_worlds[index % len(ordered_worlds)]
                started = time.perf_counter()
                proposals = propose_subtree_macros(parent.spec, parent.snapshot, max_candidates=1)
                hotspot_timings["subtree_proposer_seconds"] += time.perf_counter() - started
                for edit in proposals:
                    task_index = len(candidate_tasks)
                    candidate_tasks.append(
                        _CandidateTask(
                            task_index=task_index,
                            proposer="subtree",
                            cycle=cycle,
                            child_instance_id=_make_instance_id(
                                parent_instance_id=parent.instance_id,
                                cycle=cycle,
                                proposer="subtree",
                                task_index=task_index,
                                fingerprint=_edit_fingerprint(edit),
                            ),
                            parent_world_id=parent.spec.world_id,
                            parent_instance_id=parent.instance_id,
                            parent_spec=parent.spec,
                            parent_snapshot=parent.snapshot,
                            parent_active_edits=parent.active_edits,
                            edit=edit,
                        )
                    )

            for index in range(proposal_counts["antiunify"]):
                parent = ordered_worlds[index % len(ordered_worlds)]
                started = time.perf_counter()
                proposals = propose_antiunify_rules(parent.spec, parent.snapshot, max_candidates=1, seed=config.seed + cycle * 100 + index)
                hotspot_timings["antiunify_proposer_seconds"] += time.perf_counter() - started
                for edit in proposals:
                    task_index = len(candidate_tasks)
                    candidate_tasks.append(
                        _CandidateTask(
                            task_index=task_index,
                            proposer="antiunify",
                            cycle=cycle,
                            child_instance_id=_make_instance_id(
                                parent_instance_id=parent.instance_id,
                                cycle=cycle,
                                proposer="antiunify",
                                task_index=task_index,
                                fingerprint=_edit_fingerprint(edit),
                            ),
                            parent_world_id=parent.spec.world_id,
                            parent_instance_id=parent.instance_id,
                            parent_spec=parent.spec,
                            parent_snapshot=parent.snapshot,
                            parent_active_edits=parent.active_edits,
                            edit=edit,
                        )
                    )

            archive = seeded_archive + tuple(edit for state in population for edit in state.active_edits)
            latent_return_count = 4 if gpu_runtime.resolved_stack == "torch" else 1
            latent_worlds = [ordered_worlds[index % len(ordered_worlds)] for index in range(proposal_counts["latent"])]
            latent_requests = tuple(
                LatentBatchRequest(
                    spec=parent.spec,
                    snapshot=parent.snapshot,
                    seed=config.seed + cycle * 1_000 + index,
                )
                for index, parent in enumerate(latent_worlds)
            )
            if (not controller.adaptive) or executor is None:
                latent_started = time.perf_counter()
                latent_batches = propose_latent_batch(
                    latent_backend,
                    latent_requests,
                    archive,
                    max_candidates=latent_return_count,
                    score_pool_size=_resolve_latent_score_pool_size(config, proposal_counts["latent"]),
                )
                hotspot_timings["latent_proposer_seconds"] += time.perf_counter() - latent_started
                for parent, proposals in zip(latent_worlds, latent_batches, strict=True):
                    for edit in proposals:
                        if not _edit_is_signature_compatible(edit, parent.spec.signature):
                            continue
                        task_index = len(candidate_tasks)
                        candidate_tasks.append(
                            _CandidateTask(
                                task_index=task_index,
                                proposer=latent_backend.name,
                                cycle=cycle,
                                child_instance_id=_make_instance_id(
                                    parent_instance_id=parent.instance_id,
                                    cycle=cycle,
                                    proposer=latent_backend.name,
                                    task_index=task_index,
                                    fingerprint=_edit_fingerprint(edit),
                                ),
                                parent_world_id=parent.spec.world_id,
                                parent_instance_id=parent.instance_id,
                                parent_spec=parent.spec,
                                parent_snapshot=parent.snapshot,
                                parent_active_edits=parent.active_edits,
                                edit=edit,
                            )
                        )

            for index in range(proposal_counts["evolutionary"]):
                parent = ordered_worlds[index % len(ordered_worlds)]
                started = time.perf_counter()
                children = mutate_world(parent.spec, max_children=1, seed=config.seed + cycle * 10_000 + index)
                hotspot_timings["evolutionary_seconds"] += time.perf_counter() - started
                for child_spec in children:
                    task_index = len(candidate_tasks)
                    candidate_tasks.append(
                        _CandidateTask(
                            task_index=task_index,
                            proposer="evolutionary",
                            cycle=cycle,
                            child_instance_id=_make_instance_id(
                                parent_instance_id=parent.instance_id,
                                cycle=cycle,
                                proposer="evolutionary",
                                task_index=task_index,
                                fingerprint=_spec_fingerprint(child_spec),
                            ),
                            parent_world_id=parent.spec.world_id,
                            parent_instance_id=parent.instance_id,
                            parent_spec=parent.spec,
                            parent_snapshot=parent.snapshot,
                            parent_active_edits=parent.active_edits,
                            child_spec=child_spec,
                        )
                    )

            candidates: list[_WorldState] = []
            cycle_gpu_metrics: dict[str, object] = {
                "realized_gpu_batch_count": 0,
                "realized_gpu_batch_size": "n/a",
                "realized_gpu_request_wait_seconds": "n/a",
                "realized_gpu_batch_latency_seconds": "n/a",
            }
            if candidate_tasks or (controller.adaptive and latent_requests):
                if controller.adaptive and executor is not None:
                    gpu_seconds_before = controller.total_gpu_batch_seconds
                    candidate_results, candidate_seconds, cycle_gpu_metrics = _evaluate_cycle_candidates_adaptive(
                        config=config,
                        cycle=cycle,
                        benchmark_context=benchmark_context,
                        executor=executor,
                        controller=controller,
                        latent_backend=latent_backend,
                        archive=archive,
                        latent_worlds=latent_worlds,
                        latent_requests=latent_requests,
                        latent_return_count=latent_return_count,
                        base_candidate_tasks=candidate_tasks,
                        progress_path=progress_path,
                        heartbeat_path=heartbeat_path,
                        run_started=run_started,
                    )
                    hotspot_timings["latent_proposer_seconds"] += controller.total_gpu_batch_seconds - gpu_seconds_before
                else:
                    candidate_started = time.perf_counter()
                    candidate_invalid = 0
                    accepted_candidates = 0
                    candidate_interval = max(1, len(candidate_tasks) // 4)

                    def _on_candidate_result(completed: int, total: int, result: _CandidateTaskResult) -> None:
                        nonlocal candidate_invalid, accepted_candidates
                        if result.state is None:
                            candidate_invalid += 1
                        else:
                            accepted_candidates += 1
                        if (completed % candidate_interval == 0) or (completed == total):
                            _record_progress(
                                config,
                                progress_path,
                                heartbeat_path,
                                {
                                    "event": "candidate_progress",
                                    "stage": "candidate_evaluation",
                                    "cycle": cycle,
                                    "tasks_submitted": total,
                                    "tasks_completed": completed,
                                    "accepted_candidates": accepted_candidates,
                                    "invalid_worlds": candidate_invalid,
                                    "elapsed_seconds": time.perf_counter() - run_started,
                                },
                            )

                    candidate_results = _run_controlled_tasks(
                        candidate_tasks,
                        partial(_evaluate_candidate_task, benchmark_context=benchmark_context),
                        executor=executor,
                        controller=controller,
                        queued_gpu_batches_fn=lambda: 0,
                        on_result=_on_candidate_result,
                    )
                    candidate_seconds = time.perf_counter() - candidate_started
                hotspot_timings["candidate_evaluation_seconds"] += candidate_seconds
                for result in candidate_results:
                    state = result.state
                    if state is None:
                        continue
                    candidates.append(state)
                    if result.edit is not None:
                        theory_edits.append(_edit_row(result.parent_world_id, result.parent_instance_id, state, result.edit, result.proposer))
                        transfer_rows.extend(state.transfer_results)

            ranked_candidates = _rank_population(population + candidates)
            integrity_summary = _population_integrity(population + candidates, ranked_candidates)
            if not bool(integrity_summary["population_integrity_ok"]):
                _record_progress(
                    config,
                    progress_path,
                    heartbeat_path,
                    {
                        "event": "population_integrity_failure",
                        "cycle": cycle,
                        "elapsed_seconds": time.perf_counter() - run_started,
                        **integrity_summary,
                    },
                )
                failed_population_records = [state.to_record(post_filtered=False) for state in population]
                manifest = _write_artifacts(
                    config,
                    benchmark_config,
                    gpu_runtime,
                    parallel_runtime,
                    controller.summary(),
                    integrity_summary,
                    hotspot_timings,
                    None,
                    progress_path.name,
                    telemetry_path.name,
                    population,
                    [],
                    failed_population_records,
                    [],
                    theory_edits,
                    transfer_rows,
                    [],
                    [],
                    seed_summary=seed_summary,
                    manifest_status="failed_population_integrity",
                )
                return MMCIResult(config, failed_population_records, [], transfer_rows, [], [], manifest)
            population = ranked_candidates[: config.population_size]
            best_internal = max((state.val_gain for state in population), default=0.0)
            best_transfer = max((state.external_val_gain for state in population), default=0.0)
            _record_progress(
                config,
                progress_path,
                heartbeat_path,
                {
                    "event": "cycle_complete",
                    "cycle": cycle,
                    "elapsed_seconds": time.perf_counter() - run_started,
                    "population_count": len(population),
                    "candidate_count": len(candidates),
                    "active_count": sum(1 for state in population if state.active),
                    "core_count": sum(1 for state in population if state.core),
                    **integrity_summary,
                    **cycle_gpu_metrics,
                    "best_internal_validation_gain": best_internal,
                    "best_external_validation_gain": best_transfer,
                },
            )

        frontier_states = _nondominated_frontier(population)
        post_filtered_ids = _post_filter(frontier_states)
        law_tasks = tuple(
            _LawTask(task_index=index, spec=state.spec, snapshot=state.snapshot)
            for index, state in enumerate(frontier_states)
        )
        law_candidates: list[LawCandidate] = []
        law_confirmed: list[LawCandidate] = []
        if law_tasks:
            law_started = time.perf_counter()
            law_interval = max(1, len(law_tasks) // 4)

            def _on_law_result(completed: int, total: int, result: _LawTaskResult) -> None:
                if (completed % law_interval == 0) or (completed == total):
                    _record_progress(
                        config,
                        progress_path,
                        heartbeat_path,
                        {
                            "event": "law_progress",
                            "stage": "law_mining",
                            "tasks_submitted": total,
                            "tasks_completed": completed,
                            "elapsed_seconds": time.perf_counter() - run_started,
                        },
                    )

            law_results = _run_controlled_tasks(
                law_tasks,
                _evaluate_law_task,
                executor=executor,
                controller=controller,
                queued_gpu_batches_fn=lambda: 0,
                on_result=_on_law_result,
            )
            hotspot_timings["law_mining_seconds"] += time.perf_counter() - law_started
            for result in law_results:
                law_candidates.extend(result.candidate_laws)
                law_confirmed.extend(result.confirmed_laws)
        else:
            law_results = []

    law_candidates = _dedupe_laws(law_candidates)
    law_confirmed = _dedupe_laws([law for law in law_confirmed if law.confirmed])

    latent_profile = _profile_latent_hotspot(
        config=config,
        gpu_runtime=gpu_runtime,
        seed=config.seed,
        states=population,
    )

    finalized_population: list[_WorldState] = []
    finalized_frontier: list[_WorldState] = []
    for state in population:
        finalized_population.append(_promote_core_if_needed(state, benchmark_snapshot))
    frontier_lookup = {_state_id(state) for state in frontier_states}
    for state in finalized_population:
        if state.instance_id in frontier_lookup:
            finalized_frontier.append(state)

    population_records = [state.to_record(post_filtered=state.instance_id in post_filtered_ids) for state in finalized_population]
    frontier_records = [state.to_record(post_filtered=state.instance_id in post_filtered_ids) for state in finalized_frontier]
    telemetry_summary = controller.summary()
    manifest = _write_artifacts(
        config,
        benchmark_config,
        gpu_runtime,
        parallel_runtime,
        telemetry_summary,
        integrity_summary,
        hotspot_timings,
        latent_profile,
        progress_path.name,
        telemetry_path.name,
        finalized_population,
        finalized_frontier,
        population_records,
        frontier_records,
        theory_edits,
        transfer_rows,
        law_candidates,
        law_confirmed,
        seed_summary=seed_summary,
    )
    _record_progress(
        config,
        progress_path,
        heartbeat_path,
        {
            "event": "run_complete",
            "elapsed_seconds": time.perf_counter() - run_started,
            "population_count": len(finalized_population),
            "frontier_count": len(frontier_records),
            "status": manifest["status"],
        },
    )
    return MMCIResult(
        config=config,
        population=population_records,
        frontier=frontier_records,
        transfer_results=transfer_rows,
        law_candidates=law_candidates,
        law_confirmed=law_confirmed,
        manifest=manifest,
    )


def _evaluate_world(
    spec: WorldSpec,
    *,
    cycle: int,
    benchmark_snapshot: WorldSnapshot,
    benchmark_val_baseline: float,
    benchmark_test_baseline: float,
    allow_transfer_triples: bool = False,
    active_edits: tuple[TheoryEdit, ...] = (),
    note_prefix: str = "bootstrap",
    gpu_runtime: GpuRuntime | None = None,
) -> _WorldState | None:
    snapshot = snapshot_world(spec, seed_offset=cycle)
    if not snapshot.valid:
        return None
    return _score_world_state(
        spec,
        snapshot,
        cycle=cycle,
        benchmark_snapshot=benchmark_snapshot,
        benchmark_val_baseline=benchmark_val_baseline,
        benchmark_test_baseline=benchmark_test_baseline,
        active_edits=active_edits,
        support_ratio=0.5,
        note_prefix=note_prefix,
        active_candidate=True,
        allow_transfer_triples=allow_transfer_triples,
        gpu_runtime=gpu_runtime,
    )


def _evaluate_edit_candidate(
    parent: _WorldState,
    edit: TheoryEdit,
    *,
    cycle: int,
    benchmark_snapshot: WorldSnapshot,
    benchmark_val_baseline: float,
    benchmark_test_baseline: float,
    allow_transfer_triples: bool = False,
) -> _WorldState | None:
    return _evaluate_edit_candidate_from_parent(
        parent.spec,
        parent.snapshot,
        parent.active_edits,
        parent_world_id=parent.spec.world_id,
        parent_instance_id=parent.instance_id,
        edit=edit,
        cycle=cycle,
        child_instance_id=_make_instance_id(
            parent_instance_id=parent.instance_id,
            cycle=cycle,
            proposer="direct",
            task_index=0,
            fingerprint=_edit_fingerprint(edit),
        ),
        benchmark_snapshot=benchmark_snapshot,
        benchmark_val_baseline=benchmark_val_baseline,
        benchmark_test_baseline=benchmark_test_baseline,
        allow_transfer_triples=allow_transfer_triples,
    )


def _evaluate_edit_candidate_from_parent(
    parent_spec: WorldSpec,
    parent_snapshot: WorldSnapshot,
    parent_active_edits: tuple[TheoryEdit, ...],
    *,
    parent_world_id: str,
    parent_instance_id: str,
    edit: TheoryEdit,
    cycle: int,
    child_instance_id: str,
    benchmark_snapshot: WorldSnapshot,
    benchmark_val_baseline: float,
    benchmark_test_baseline: float,
    allow_transfer_triples: bool = False,
    gpu_runtime: GpuRuntime | None = None,
) -> _WorldState | None:
    child_spec = apply_edit(parent_spec, edit)
    if child_spec == parent_spec:
        return None
    if len(child_spec.signature) > child_spec.budgets.max_symbols or len(child_spec.rules) > child_spec.budgets.max_rules:
        return None
    child_spec = replace(
        child_spec,
        world_id=f"{parent_world_id}_{getattr(edit, 'edit_id', cycle)}",
        parent_world_id=parent_world_id,
        instance_id=child_instance_id,
        parent_instance_id=parent_instance_id,
        seed=parent_spec.seed,
    )
    child_snapshot = _snapshot_from_parent_raw_terms(child_spec, parent_snapshot)
    if not child_snapshot.valid:
        return None
    support_ratio = _edit_support_ratio(edit, parent_snapshot.val)
    active_edits = parent_active_edits + (edit,)
    state = _score_world_state(
        child_spec,
        child_snapshot,
        cycle=cycle,
        benchmark_snapshot=benchmark_snapshot,
        benchmark_val_baseline=benchmark_val_baseline,
        benchmark_test_baseline=benchmark_test_baseline,
        active_edits=active_edits,
        support_ratio=support_ratio,
        note_prefix="edit",
        active_candidate=True,
        allow_transfer_triples=allow_transfer_triples,
        gpu_runtime=gpu_runtime,
    )
    if state is None or state.train_gain <= 0.0:
        return None
    active = state.val_gain > 0.0 and all(gain > 0.0 for gain in state.replay_gains) and 0.01 <= support_ratio <= 0.99
    return replace(
        state,
        active=active,
        status="active" if active else "speculative",
        notes=f"edit:{getattr(edit, 'edit_id', '')}",
        transfer_results=state.transfer_results if active else (),
        external_val_gain=state.external_val_gain if active else 0.0,
        external_test_gain=state.external_test_gain if active else 0.0,
        benchmark_val_bits=state.benchmark_val_bits if active else None,
        benchmark_test_bits=state.benchmark_test_bits if active else None,
    )


def _score_world_state(
    spec: WorldSpec,
    snapshot: WorldSnapshot,
    *,
    cycle: int,
    benchmark_snapshot: WorldSnapshot,
    benchmark_val_baseline: float,
    benchmark_test_baseline: float,
    active_edits: tuple[TheoryEdit, ...],
    support_ratio: float,
    note_prefix: str,
    active_candidate: bool,
    allow_transfer_triples: bool = False,
    gpu_runtime: GpuRuntime | None = None,
) -> _WorldState | None:
    baseline_snapshot, baseline_spec = _baseline_world(snapshot)
    if not baseline_snapshot.valid:
        return None
    score = score_snapshot(spec, snapshot, gpu_runtime=gpu_runtime)
    baseline_score = score_snapshot(baseline_spec, baseline_snapshot, gpu_runtime=gpu_runtime)
    train_gain = baseline_score.train.total_bits - score.train.total_bits
    val_gain = baseline_score.val.total_bits - score.val.total_bits
    test_gain = baseline_score.test.total_bits - score.test.total_bits
    replay_gains = _replay_validation_gains(spec, seeds=(11, 29))
    replay_cv = _cv(replay_gains)
    active = active_candidate and val_gain > 0.0 and all(gain > 0.0 for gain in replay_gains)
    transfer_results: tuple[TransferResult, ...] = ()
    external_val_gain = 0.0
    external_test_gain = 0.0
    benchmark_val_bits: float | None = None
    benchmark_test_bits: float | None = None
    transferability_prior = _transferability_prior_for_edits(active_edits, spec.signature)
    if active and active_edits:
        ranked_transfer_edits = tuple(
            sorted(
                (edit for edit in active_edits if isinstance(edit, (AddRule, AddMacro))),
                key=lambda edit: (
                    -anonymize_edit(edit, spec.signature).transferability_prior,
                    getattr(edit, "edit_id", ""),
                ),
            )
        )
        best_result, results = score_translated_world_edits(
            ranked_transfer_edits,
            spec.signature,
            benchmark_snapshot,
            benchmark_val_baseline=benchmark_val_baseline,
            benchmark_test_baseline=benchmark_test_baseline,
            allow_triples=allow_transfer_triples,
        )
        transfer_results = tuple(results)
        if best_result is not None and best_result.valid:
            best = best_result
            external_val_gain = best.benchmark_val_gain
            external_test_gain = best.benchmark_test_gain
            benchmark_val_bits = benchmark_val_baseline - best.benchmark_val_gain - best.translation_bits
            benchmark_test_bits = benchmark_test_baseline - best.benchmark_test_gain - best.translation_bits
    return _WorldState(
        spec=spec,
        snapshot=snapshot,
        score=score,
        baseline_score=baseline_score,
        train_gain=train_gain,
        val_gain=val_gain,
        test_gain=test_gain,
        replay_gains=replay_gains,
        replay_cv=replay_cv,
        support_ratio=support_ratio,
        active_edits=active_edits,
        transfer_results=transfer_results,
        external_val_gain=external_val_gain,
        external_test_gain=external_test_gain,
        benchmark_val_bits=benchmark_val_bits,
        benchmark_test_bits=benchmark_test_bits,
        transferability_prior=transferability_prior,
        active=active,
        core=False,
        cycle=cycle,
        status="active" if active else note_prefix,
        notes=note_prefix,
    )


def _baseline_world(snapshot: WorldSnapshot) -> tuple[WorldSnapshot, WorldSpec]:
    baseline_spec = replace(snapshot.spec, rules=(), macros=(), promoted_from_edit=None)
    baseline_snapshot = _snapshot_from_parent_raw_terms(baseline_spec, snapshot)
    return baseline_snapshot, baseline_spec


def _snapshot_from_parent_raw_terms(spec: WorldSpec, parent_snapshot: WorldSnapshot) -> WorldSnapshot:
    train = reanalyze_terms(spec, "train", parent_snapshot.train.raw_terms)
    val = reanalyze_terms(spec, "val", parent_snapshot.val.raw_terms)
    test = reanalyze_terms(spec, "test", parent_snapshot.test.raw_terms)
    total_terms = max(1, train.size + val.size + test.size)
    step_cap_ratio = float(train.hit_step_cap + val.hit_step_cap + test.hit_step_cap) / float(total_terms)
    train_unique = _unique_ratio(train.normalized_terms)
    valid = train_unique >= 0.05 and step_cap_ratio <= 0.01
    invalid_reason = None
    if train_unique < 0.05:
        invalid_reason = f"train_unique_ratio<{train_unique:.4f}"
    if step_cap_ratio > 0.01:
        invalid_reason = f"step_cap_ratio>{step_cap_ratio:.4f}"
    token_vocabulary = tuple(sorted({token for split in (train, val, test) for node in split.normalized_terms for token in _node_tokens(node)}))
    return WorldSnapshot(
        spec=spec,
        train=train,
        val=val,
        test=test,
        token_vocabulary=token_vocabulary,
        replay_metadata={"train_unique_ratio": train_unique, "step_cap_ratio": step_cap_ratio},
        valid=valid,
        invalid_reason=invalid_reason,
    )


def _replay_validation_gains(spec: WorldSpec, *, seeds: tuple[int, ...], scales: tuple[float, ...] = (1.0,)) -> tuple[float, ...]:
    gains: list[float] = []
    for scale in scales:
        scaled_spec = _scale_world(spec, scale)
        for seed_offset in seeds:
            snapshot = snapshot_world(scaled_spec, seed_offset=seed_offset)
            if not snapshot.valid:
                gains.append(-1.0)
                continue
            baseline_snapshot, baseline_spec = _baseline_world(snapshot)
            score = score_snapshot(scaled_spec, snapshot)
            baseline_score = score_snapshot(baseline_spec, baseline_snapshot)
            gains.append(baseline_score.val.total_bits - score.val.total_bits)
    return tuple(gains)


def _scale_world(spec: WorldSpec, scale: float) -> WorldSpec:
    if scale == 1.0:
        return spec
    budgets = GenerationBudgets(
        max_symbols=spec.budgets.max_symbols,
        max_rules=spec.budgets.max_rules,
        max_term_depth=spec.budgets.max_term_depth,
        max_term_nodes=spec.budgets.max_term_nodes,
        rewrite_step_cap=spec.budgets.rewrite_step_cap,
        train_size=max(8, int(round(spec.budgets.train_size * scale))),
        val_size=max(4, int(round(spec.budgets.val_size * scale))),
        test_size=max(4, int(round(spec.budgets.test_size * scale))),
    )
    return replace(spec, budgets=budgets)


def _edit_support_ratio(edit: TheoryEdit, split) -> float:
    if isinstance(edit, AddMacro):
        hits = sum(1 for node in split.normalized_terms if _contains_exact_subterm(node, edit.pattern))
        return float(hits) / float(max(1, split.size))
    if isinstance(edit, AddRule):
        hits = 0
        for raw in split.raw_terms:
            for subterm in iter_terms(raw):
                if match(edit.lhs, subterm) is not None:
                    hits += 1
                    break
        return float(hits) / float(max(1, split.size))
    return 0.5


def _contains_exact_subterm(node: Node, target: Node) -> bool:
    if node == target:
        return True
    if isinstance(node, Term):
        return any(_contains_exact_subterm(arg, target) for arg in node.args)
    return False


def _proposal_counts(config: MMCIConfig) -> dict[str, int]:
    weights = {
        "subtree": max(0.0, config.subtree_proposer_weight),
        "antiunify": max(0.0, config.antiunify_proposer_weight),
        "latent": max(0.0, config.latent_proposer_weight),
        "evolutionary": max(0.0, config.evolutionary_weight),
    }
    total_weight = sum(weights.values()) or 1.0
    total_budget = max(4, config.population_size)
    raw = {name: (weight / total_weight) * total_budget for name, weight in weights.items()}
    counts = {name: int(math.floor(value)) for name, value in raw.items()}
    remainder = total_budget - sum(counts.values())
    for name, _ in sorted(raw.items(), key=lambda item: (-(item[1] - math.floor(item[1])), item[0])):
        if remainder <= 0:
            break
        counts[name] += 1
        remainder -= 1
    return counts


def _transferability_prior_for_edits(edits: tuple[TheoryEdit, ...], signature: dict[str, int]) -> float:
    priors = []
    for edit in edits:
        if isinstance(edit, (AddRule, AddMacro)):
            priors.append(anonymize_edit(edit, signature).transferability_prior)
    if not priors:
        return 0.0
    return float(sum(priors) / float(len(priors)))


def _resolve_latent_score_pool_size(config: MMCIConfig, latent_slots: int) -> int:
    if config.latent_score_pool_size > 0:
        return max(config.latent_score_pool_min, min(config.latent_score_pool_max, int(config.latent_score_pool_size)))
    return max(config.latent_score_pool_min, min(config.latent_score_pool_max, 8 * max(1, int(latent_slots))))


def _edit_is_signature_compatible(edit: TheoryEdit, signature: dict[str, int]) -> bool:
    if not isinstance(edit, (AddRule, AddMacro)):
        return True
    nodes = [edit.lhs, edit.rhs] if isinstance(edit, AddRule) else [edit.pattern]
    for node in nodes:
        if node is None:
            continue
        for term in iter_terms(node):
            if term.symbol not in signature:
                return False
            if signature[term.symbol] != len(term.args):
                return False
    return True


def _load_seed_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _resolve_seed_bundle(config: MMCIConfig) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object] | None]:
    if config.seed_package is None and config.seed_run_dir is None:
        return [], [], [], None
    seed_dir = config.seed_package.parent if config.seed_package is not None else Path(config.seed_run_dir) / "seed_package"
    package = json.loads((config.seed_package or (seed_dir / "seed_package.json")).read_text(encoding="utf-8"))
    worlds = _load_seed_rows(seed_dir / "seed_worlds.jsonl")
    edits = _load_seed_rows(seed_dir / "seed_edits.jsonl")
    laws = _load_seed_rows(seed_dir / "seed_laws.jsonl")
    return worlds, edits, laws, package


def _deserialize_seed_edit(payload: dict[str, object]) -> TheoryEdit | None:
    edit = payload.get("edit")
    if not isinstance(edit, dict):
        return None
    kind = str(edit.get("kind") or "")
    edit_id = str(edit.get("edit_id") or "")
    if kind == "AddRule":
        lhs = edit.get("lhs")
        rhs = edit.get("rhs")
        if not isinstance(lhs, str) or not isinstance(rhs, str):
            return None
        return AddRule(edit_id=edit_id, lhs=parse(lhs), rhs=parse(rhs))
    if kind == "AddMacro":
        symbol = edit.get("symbol")
        pattern = edit.get("pattern")
        if not isinstance(symbol, str) or not isinstance(pattern, str):
            return None
        return AddMacro(edit_id=edit_id, symbol=symbol, pattern=parse(pattern))
    return None


def _group_seed_edits(
    seed_edit_rows: list[dict[str, object]],
    limit: int,
    *,
    require_structural_candidate: bool = False,
) -> tuple[dict[str, list[TheoryEdit]], tuple[TheoryEdit, ...]]:
    by_parent: dict[str, list[TheoryEdit]] = {}
    archive: list[TheoryEdit] = []
    for row in seed_edit_rows[:limit]:
        if require_structural_candidate and not bool(row.get("has_structural_candidate")):
            continue
        edit = _deserialize_seed_edit(row)
        if edit is None:
            continue
        archive.append(edit)
        parent_instance_id = str(row.get("parent_instance_id") or "")
        by_parent.setdefault(parent_instance_id, []).append(edit)
    return by_parent, tuple(archive)


def _remap_seed_edit_to_spec(edit: TheoryEdit, target_spec: WorldSpec, macro_index: int) -> TheoryEdit | None:
    if not isinstance(edit, (AddRule, AddMacro)):
        return None
    source_signature: dict[str, int] = {}
    for node in ([edit.lhs, edit.rhs] if isinstance(edit, AddRule) else [edit.pattern]):
        if node is None:
            continue
        for term in iter_terms(node):
            source_signature.setdefault(term.symbol, len(term.args))
    schema = anonymize_edit(edit, source_signature)
    symbols_by_arity: dict[int, list[str]] = {}
    for symbol, arity in sorted(target_spec.signature.items(), key=lambda item: (item[1], item[0])):
        symbols_by_arity.setdefault(int(arity), []).append(symbol)
    mapping: dict[str, str] = {}
    for placeholder, arity in sorted(schema.placeholder_arities.items()):
        candidates = symbols_by_arity.get(int(arity), [])
        if not candidates:
            return None
        mapping[placeholder] = candidates[len(mapping) % len(candidates)]
    if isinstance(edit, AddRule):
        lhs = instantiate_schema_term(schema.lhs, mapping)
        rhs = instantiate_schema_term(schema.rhs, mapping)
        if not isinstance(lhs, (Term,)) or rhs is None:
            return None
        return AddRule(edit_id=edit.edit_id, lhs=lhs, rhs=rhs)
    pattern = instantiate_schema_term(schema.pattern, mapping)
    if not isinstance(pattern, Term):
        return None
    symbol = f"sm{macro_index}"
    while symbol in target_spec.signature:
        macro_index += 1
        symbol = f"sm{macro_index}"
    return AddMacro(edit_id=edit.edit_id, symbol=symbol, pattern=pattern)


def _build_seeded_bootstrap_states(
    config: MMCIConfig,
    budgets: GenerationBudgets,
    benchmark_context: _BenchmarkContext,
    gpu_runtime: GpuRuntime,
    seed_world_rows: list[dict[str, object]],
    seed_edit_rows: list[dict[str, object]],
) -> tuple[list[_WorldState], dict[str, object]]:
    if not seed_world_rows or not seed_edit_rows:
        return [], {
            "seed_source_run_dir": str(config.seed_run_dir) if config.seed_run_dir is not None else None,
            "seed_package": str(config.seed_package) if config.seed_package is not None else None,
            "seeded_world_count": 0,
            "seeded_edit_count": 0,
            "seed_bootstrap_edit_count": 0,
            "seed_archive_edit_count": 0,
            "seeded_law_count": 0,
            "seed_strategy": "none",
        }
    grouped_edits, structural_archive = _group_seed_edits(
        seed_edit_rows,
        config.seed_edit_limit,
        require_structural_candidate=True,
    )
    selected_world_rows = seed_world_rows[: min(config.seed_world_limit, max(1, config.population_size // 2))]
    seeded_states: list[_WorldState] = []
    applied_edit_count = 0
    applied_bootstrap_edit_count = 0
    for index, seed_row in enumerate(selected_world_rows):
        base_spec = bootstrap_world(
            world_id=f"seed_bootstrap_{index}",
            seed=config.seed + 100_000 + index,
            budgets=budgets,
            world_family=config.world_family,
        )
        spec = replace(
            base_spec,
            world_id=f"seeded_{seed_row.get('world_id') or index}",
            instance_id=f"seeded_{seed_row.get('instance_id') or index}",
            parent_world_id=str(seed_row.get("world_id") or ""),
            parent_instance_id=str(seed_row.get("instance_id") or ""),
            replay_group=f"seed_group_{index}",
        )
        world_edits = grouped_edits.get(str(seed_row.get("instance_id") or ""), [])
        if not world_edits:
            world_edits = list(structural_archive[: max(1, min(2, len(structural_archive)))])
        max_apply = max(1, min(2, int(round(config.seed_replay_weight * max(1.0, len(world_edits))))))
        applied: list[TheoryEdit] = []
        current_spec = spec
        for edit_index, edit in enumerate(world_edits[:max_apply]):
            remapped_edit = _remap_seed_edit_to_spec(edit, current_spec, macro_index=(index * 16) + edit_index)
            if remapped_edit is None:
                continue
            next_spec = apply_edit(current_spec, remapped_edit)
            if next_spec == current_spec:
                continue
            if len(next_spec.signature) > next_spec.budgets.max_symbols or len(next_spec.rules) > next_spec.budgets.max_rules:
                continue
            current_spec = replace(
                next_spec,
                world_id=current_spec.world_id,
                instance_id=current_spec.instance_id,
                parent_world_id=current_spec.parent_world_id,
                parent_instance_id=current_spec.parent_instance_id,
                replay_group=current_spec.replay_group,
            )
            applied.append(remapped_edit)
        state = _evaluate_world(
            current_spec,
            cycle=0,
            benchmark_snapshot=benchmark_context.snapshot,
            benchmark_val_baseline=benchmark_context.val_baseline,
            benchmark_test_baseline=benchmark_context.test_baseline,
            allow_transfer_triples=benchmark_context.allow_transfer_triples,
            active_edits=tuple(applied),
            note_prefix="seeded_bootstrap",
            gpu_runtime=gpu_runtime,
        )
        if state is None:
            continue
        seeded_states.append(state)
        applied_edit_count += len(applied)
        applied_bootstrap_edit_count += len(applied)
    summary = {
        "seed_source_run_dir": str(config.seed_run_dir) if config.seed_run_dir is not None else None,
        "seed_package": str(config.seed_package) if config.seed_package is not None else None,
        "seeded_world_count": len(seeded_states),
        "seeded_edit_count": applied_edit_count,
        "seed_bootstrap_edit_count": applied_bootstrap_edit_count,
        "seed_archive_edit_count": 0,
        "seeded_law_count": min(len(seed_world_rows), config.seed_law_limit),
        "seed_strategy": "fresh_bootstrap_plus_replayed_seed_edits",
    }
    return seeded_states, summary


def _rank_population(states: list[_WorldState]) -> list[_WorldState]:
    fronts = _nondominated_sort(states)
    ranked: list[_WorldState] = []
    for front in fronts:
        crowding = _crowding_distances(front)
        ordered = sorted(
            front,
            key=lambda state: (
                -crowding.get(_state_id(state), 0.0),
                -state.val_gain,
                -state.external_val_gain,
                -state.transferability_prior,
                _state_id(state),
            ),
        )
        ranked.extend(ordered)
    return ranked


def _nondominated_frontier(states: list[_WorldState]) -> list[_WorldState]:
    fronts = _nondominated_sort(states)
    return fronts[0] if fronts else []


def _nondominated_sort(states: list[_WorldState]) -> list[list[_WorldState]]:
    dominates: dict[str, set[str]] = {_state_id(state): set() for state in states}
    dominated_count: dict[str, int] = {_state_id(state): 0 for state in states}
    by_id = {_state_id(state): state for state in states}
    for left in states:
        for right in states:
            if _state_id(left) == _state_id(right):
                continue
            if _dominates(left, right):
                dominates[_state_id(left)].add(_state_id(right))
            elif _dominates(right, left):
                dominated_count[_state_id(left)] += 1
    fronts: list[list[_WorldState]] = []
    current = [by_id[world_id] for world_id, count in dominated_count.items() if count == 0]
    while current:
        fronts.append(sorted(current, key=_state_id))
        next_front: list[_WorldState] = []
        for state in current:
            for dominated_id in dominates[_state_id(state)]:
                dominated_count[dominated_id] -= 1
                if dominated_count[dominated_id] == 0:
                    next_front.append(by_id[dominated_id])
        current = next_front
    return fronts


def _dominates(left: _WorldState, right: _WorldState) -> bool:
    left_objectives = (left.val_gain, left.external_val_gain)
    right_objectives = (right.val_gain, right.external_val_gain)
    return all(l >= r for l, r in zip(left_objectives, right_objectives)) and any(
        l > r for l, r in zip(left_objectives, right_objectives)
    )


def _crowding_distances(front: list[_WorldState]) -> dict[str, float]:
    if not front:
        return {}
    distances = {_state_id(state): 0.0 for state in front}
    for objective in ("val_gain", "external_val_gain"):
        ordered = sorted(front, key=lambda state: getattr(state, objective))
        distances[_state_id(ordered[0])] = float("inf")
        distances[_state_id(ordered[-1])] = float("inf")
        low = getattr(ordered[0], objective)
        high = getattr(ordered[-1], objective)
        if math.isclose(low, high):
            continue
        for idx in range(1, len(ordered) - 1):
            prev_value = getattr(ordered[idx - 1], objective)
            next_value = getattr(ordered[idx + 1], objective)
            distances[_state_id(ordered[idx])] += (next_value - prev_value) / (high - low)
    return distances


def _post_filter(frontier_states: list[_WorldState]) -> set[str]:
    if not frontier_states:
        return set()
    ordered_bits = sorted(state.score.val.theory_bits for state in frontier_states)
    threshold_index = min(len(ordered_bits) - 1, int(math.floor(0.75 * (len(ordered_bits) - 1))))
    theory_threshold = ordered_bits[threshold_index]
    return {
        _state_id(state)
        for state in frontier_states
        if state.score.val.theory_bits <= theory_threshold and state.replay_cv <= 0.15
    }


def _promote_core_if_needed(state: _WorldState, benchmark_snapshot: WorldSnapshot) -> _WorldState:
    if state.test_gain <= 0.0 or state.external_val_gain <= 0.0:
        return state
    replay_gains = _replay_validation_gains(state.spec, seeds=(7, 17, 37), scales=(1.0, 0.5))
    if not replay_gains or any(gain <= 0.0 for gain in replay_gains):
        return state
    if state.external_test_gain <= 0.0:
        return state
    return replace(state, core=True, status="core")


def _dedupe_laws(laws: list[LawCandidate]) -> list[LawCandidate]:
    best: dict[str, LawCandidate] = {}
    for law in laws:
        current = best.get(law.law_id)
        if current is None or current.mdl_gain < law.mdl_gain:
            best[law.law_id] = law
    return sorted(best.values(), key=lambda law: (-law.confirmed, -law.mdl_gain, law.law_id))


def _summarize_transfer_rows(rows: list[TransferResult]) -> dict[str, object]:
    valid_rows = [row for row in rows if row.valid and not row.collapse_blocked and not row.screened_out]
    best_mode = "none"
    if valid_rows:
        best_row = max(
            valid_rows,
            key=lambda row: (row.benchmark_val_gain, row.benchmark_test_gain, -row.translation_bits, row.transfer_mode, row.source_edit_ids),
        )
        best_mode = best_row.transfer_mode
    active_rows = [row for row in rows if row.source_edit_id]
    nonempty_schema = [row for row in active_rows if row.schema_class]
    recursive_schema = [
        row
        for row in active_rows
        if row.schema_class in {"recursive_macro", "recursive_root_preserving_rule", "root_preserving_rule", "macro_pattern"}
    ]
    structural_support = [row for row in active_rows if row.support_score > 0.0 and row.structural_match_score > 0.0]
    context_support = [row for row in active_rows if row.context_support_hits > 0 and row.channel_context_match]
    return {
        "positive_structural_transfer": len(valid_rows),
        "screened_transfer_count": sum(1 for row in rows if row.screened_out),
        "blocked_collapse_transfer": sum(1 for row in rows if row.collapse_blocked),
        "no_gain_transfer": sum(1 for row in rows if (not row.valid) and (not row.collapse_blocked) and (not row.screened_out)),
        "best_transfer_mode": best_mode,
        "top_screen_reasons": _top_counter([row.screen_reason for row in rows if row.screened_out]),
        "top_schema_classes": _top_counter([row.schema_class for row in rows if row.schema_class]),
        "structural_transferability": {
            "active_edit_rows": len(active_rows),
            "nonempty_schema_fraction": float(len(nonempty_schema) / max(1, len(active_rows))),
            "recursive_schema_fraction": float(len(recursive_schema) / max(1, len(active_rows))),
            "positive_structural_support_fraction": float(len(structural_support) / max(1, len(active_rows))),
            "digit_context_support_fraction": float(len(context_support) / max(1, len(active_rows))),
        },
    }


def _top_counter(items: list[str], *, limit: int = 5) -> list[dict[str, object]]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    return [{"name": key, "count": counts[key]} for key in sorted(counts, key=lambda key: (-counts[key], key))[:limit]]


def _transfer_gate_status(
    *,
    experiment_intent: str,
    integrity_summary: dict[str, object],
    transfer_summary: dict[str, object],
    core_count: int,
) -> str:
    passed = bool(integrity_summary.get("population_integrity_ok")) and int(transfer_summary.get("positive_structural_transfer", 0)) > 0 and int(core_count) > 0
    if passed:
        return "pass"
    if experiment_intent == "engineering_soak":
        return "soak_only"
    return "blocked"


def _write_artifacts(
    config: MMCIConfig,
    benchmark_config: BenchmarkConfig,
    gpu_runtime: GpuRuntime,
    parallel_runtime: _ParallelRuntime,
    telemetry_summary: dict[str, object],
    integrity_summary: dict[str, object],
    hotspot_timings: dict[str, float],
    latent_profile: LatentProfile | None,
    progress_artifact: str,
    telemetry_artifact: str,
    population_states: list[_WorldState],
    frontier_states: list[_WorldState],
    population_records: list[FrontierRecord],
    frontier_records: list[FrontierRecord],
    theory_edits: list[dict[str, object]],
    transfer_rows: list[TransferResult],
    law_candidates: list[LawCandidate],
    law_confirmed: list[LawCandidate],
    seed_summary: dict[str, object] | None = None,
    manifest_status: str | None = None,
) -> dict[str, object]:
    population_path = config.out_dir / "world_population.jsonl"
    frontier_path = config.out_dir / "world_frontier.jsonl"
    edits_path = config.out_dir / "theory_edits.jsonl"
    laws_path = config.out_dir / "law_candidates.jsonl"
    confirmed_path = config.out_dir / "law_confirmed.jsonl"
    internal_scores_path = config.out_dir / "internal_scores.csv"
    external_scores_path = config.out_dir / "external_transfer_scores.csv"
    report_path = config.out_dir / "mmci_report.txt"
    manifest_path = config.out_dir / "run_manifest.json"
    profile_path = config.out_dir / "gpu_hotspot_profile.json"

    _write_jsonl(population_path, (state.population_row() for state in population_states))
    _write_jsonl(frontier_path, (record.to_json() for record in frontier_records))
    _write_jsonl(edits_path, theory_edits)
    _write_jsonl(laws_path, (law.to_json() for law in law_candidates))
    _write_jsonl(confirmed_path, (law.to_json() for law in law_confirmed))
    transfer_summary = _summarize_transfer_rows(transfer_rows)
    core_count = sum(1 for record in frontier_records if record.core)
    transfer_gate_status = _transfer_gate_status(
        experiment_intent=config.experiment_intent,
        integrity_summary=integrity_summary,
        transfer_summary=transfer_summary,
        core_count=core_count,
    )
    _write_csv(
        internal_scores_path,
        [
            "instance_id",
            "world_id",
            "cycle",
            "status",
            "internal_train_gain",
            "internal_validation_gain",
            "internal_test_gain",
            "theory_bits",
            "replay_cv",
        ],
        [
            {
                "instance_id": record.instance_id,
                "world_id": record.world_id,
                "cycle": record.cycle,
                "status": record.status,
                "internal_train_gain": f"{record.internal_train_gain:.6f}",
                "internal_validation_gain": f"{record.internal_validation_gain:.6f}",
                "internal_test_gain": f"{record.internal_test_gain:.6f}",
                "theory_bits": f"{record.theory_bits:.6f}",
                "replay_cv": f"{record.replay_cv:.6f}",
            }
            for record in population_records
        ],
    )
    _write_csv(
        external_scores_path,
        [
            "source_edit_id",
            "source_edit_ids",
            "schema_class",
            "transfer_mode",
            "screened_out",
            "screen_reason",
            "valid",
            "collapse_blocked",
            "blocked_reason",
            "support_hits",
            "exact_support_hits",
            "context_support_hits",
            "support_score",
            "context_support_score",
            "structural_match_score",
            "tail_match_depth",
            "channel_context_match",
            "translation_candidate_rank",
            "translation_family_id",
            "bundle_interaction_class",
            "translation_bits",
            "benchmark_val_gain",
            "benchmark_test_gain",
            "target_edit",
            "target_edits",
            "notes",
        ],
        [
            {
                "source_edit_id": row.source_edit_id,
                "source_edit_ids": json.dumps(list(row.source_edit_ids)),
                "schema_class": row.schema_class,
                "transfer_mode": row.transfer_mode,
                "screened_out": str(row.screened_out),
                "screen_reason": row.screen_reason,
                "valid": str(row.valid),
                "collapse_blocked": str(row.collapse_blocked),
                "blocked_reason": row.blocked_reason,
                "support_hits": str(row.support_hits),
                "exact_support_hits": str(row.exact_support_hits),
                "context_support_hits": str(row.context_support_hits),
                "support_score": f"{row.support_score:.6f}",
                "context_support_score": f"{row.context_support_score:.6f}",
                "structural_match_score": f"{row.structural_match_score:.6f}",
                "tail_match_depth": str(row.tail_match_depth),
                "channel_context_match": str(row.channel_context_match),
                "translation_candidate_rank": str(row.translation_candidate_rank),
                "translation_family_id": row.translation_family_id,
                "bundle_interaction_class": row.bundle_interaction_class,
                "translation_bits": f"{row.translation_bits:.6f}",
                "benchmark_val_gain": f"{row.benchmark_val_gain:.6f}",
                "benchmark_test_gain": f"{row.benchmark_test_gain:.6f}",
                "target_edit": json.dumps(serialize_edit(row.target_edit), sort_keys=True) if row.target_edit is not None else "",
                "target_edits": json.dumps([serialize_edit(edit) for edit in row.target_edits], sort_keys=True),
                "notes": row.notes,
            }
            for row in transfer_rows
        ],
    )
    if latent_profile is not None:
        profile_path.write_text(json.dumps(latent_profile.to_json(), indent=2), encoding="utf-8")
    report_path.write_text(
        _build_report(
            config,
            benchmark_config,
            gpu_runtime,
            parallel_runtime,
            telemetry_summary,
            integrity_summary,
            hotspot_timings,
            frontier_records,
            law_confirmed,
            transfer_summary,
            transfer_gate_status,
            latent_profile,
            seed_summary,
        ),
        encoding="utf-8",
    )

    manifest = {
        "status": manifest_status or ("completed" if frontier_records else "partial"),
        "generated_at": now_utc_iso(),
        "experiment_intent": config.experiment_intent,
        "transfer_gate_status": transfer_gate_status,
        "population_size": config.population_size,
        "cycles": config.cycles,
        "benchmark_family": benchmark_config.digit_corpus,
        "benchmark_digit_corpus": benchmark_config.digit_corpus,
        "benchmark_max_n": benchmark_config.max_n,
        "benchmark_focus_mode": benchmark_config.focus_mode,
        "world_family": config.world_family,
        "benchmark_bases": list(benchmark_config.bases),
        "population_count": len(population_records),
        "frontier_count": len(frontier_records),
        "core_count": core_count,
        "law_candidate_count": len(law_candidates),
        "law_confirmed_count": len(law_confirmed),
        "parallel_runtime": parallel_runtime.to_json(),
        "runtime_telemetry": telemetry_summary,
        "population_integrity": integrity_summary,
        **integrity_summary,
        "transfer_summary": transfer_summary,
        "gpu_runtime": gpu_runtime.to_json(),
        "hotspot_timings": {key: float(value) for key, value in hotspot_timings.items()},
        "gpu_hotspot_profile": latent_profile.to_json() if latent_profile is not None else None,
        "artifacts": [
            progress_artifact,
            telemetry_artifact,
            population_path.name,
            frontier_path.name,
            edits_path.name,
            laws_path.name,
            confirmed_path.name,
            internal_scores_path.name,
            external_scores_path.name,
            report_path.name,
        ],
        "transfer_debug": {
            "screened_examples": [row.to_json() for row in transfer_rows if row.screened_out][:5],
            "near_miss_examples": [
                row.to_json()
                for row in sorted(
                    [candidate for candidate in transfer_rows if (not candidate.valid) and (not candidate.screened_out) and (not candidate.collapse_blocked)],
                    key=lambda item: (item.context_support_score, item.structural_match_score, item.support_score, item.benchmark_val_gain),
                    reverse=True,
                )[:5]
            ],
        },
    }
    if seed_summary is not None:
        manifest["seed_summary"] = seed_summary
    if latent_profile is not None:
        manifest["artifacts"].append(profile_path.name)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _write_empty_artifacts(
    config: MMCIConfig,
    benchmark_config: BenchmarkConfig,
    gpu_runtime: GpuRuntime,
    parallel_runtime: _ParallelRuntime,
    telemetry_summary: dict[str, object],
    integrity_summary: dict[str, object],
    hotspot_timings: dict[str, float],
    latent_profile: LatentProfile | None,
    progress_path: str,
    telemetry_path: str,
    seed_summary: dict[str, object] | None = None,
) -> dict[str, object]:
    ensure_dir(config.out_dir)
    artifact_names = (
        "world_population.jsonl",
        "world_frontier.jsonl",
        "theory_edits.jsonl",
        "law_candidates.jsonl",
        "law_confirmed.jsonl",
        "internal_scores.csv",
        "external_transfer_scores.csv",
        "mmci_report.txt",
    )
    for name in artifact_names:
        (config.out_dir / name).write_text("", encoding="utf-8")
    empty_transfer_summary = _summarize_transfer_rows([])
    transfer_gate_status = _transfer_gate_status(
        experiment_intent=config.experiment_intent,
        integrity_summary=integrity_summary,
        transfer_summary=empty_transfer_summary,
        core_count=0,
    )
    report_path = config.out_dir / "mmci_report.txt"
    report_path.write_text(
        _build_report(
            config,
            benchmark_config,
            gpu_runtime,
            parallel_runtime,
            telemetry_summary,
            integrity_summary,
            hotspot_timings,
            [],
            [],
            empty_transfer_summary,
            transfer_gate_status,
            latent_profile,
            seed_summary,
        ),
        encoding="utf-8",
    )
    manifest = {
        "status": "partial",
        "generated_at": now_utc_iso(),
        "experiment_intent": config.experiment_intent,
        "transfer_gate_status": transfer_gate_status,
        "population_count": 0,
        "frontier_count": 0,
        "benchmark_family": benchmark_config.digit_corpus,
        "benchmark_digit_corpus": benchmark_config.digit_corpus,
        "benchmark_max_n": benchmark_config.max_n,
        "benchmark_focus_mode": benchmark_config.focus_mode,
        "world_family": config.world_family,
        "benchmark_bases": list(benchmark_config.bases),
        "parallel_runtime": parallel_runtime.to_json(),
        "runtime_telemetry": telemetry_summary,
        "population_integrity": integrity_summary,
        **integrity_summary,
        "transfer_summary": empty_transfer_summary,
        "gpu_runtime": gpu_runtime.to_json(),
        "hotspot_timings": {key: float(value) for key, value in hotspot_timings.items()},
        "gpu_hotspot_profile": latent_profile.to_json() if latent_profile is not None else None,
        "artifacts": [
            progress_path,
            telemetry_path,
            *artifact_names,
        ],
    }
    if seed_summary is not None:
        manifest["seed_summary"] = seed_summary
    (config.out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if latent_profile is not None:
        (config.out_dir / "gpu_hotspot_profile.json").write_text(json.dumps(latent_profile.to_json(), indent=2), encoding="utf-8")
        manifest["artifacts"].append("gpu_hotspot_profile.json")
        (config.out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _build_report(
    config: MMCIConfig,
    benchmark_config: BenchmarkConfig,
    gpu_runtime: GpuRuntime,
    parallel_runtime: _ParallelRuntime,
    telemetry_summary: dict[str, object],
    integrity_summary: dict[str, object],
    hotspot_timings: dict[str, float],
    frontier: list[FrontierRecord],
    confirmed_laws: list[LawCandidate],
    transfer_summary: dict[str, object],
    transfer_gate_status: str,
    latent_profile: LatentProfile | None,
    seed_summary: dict[str, object] | None,
) -> str:
    best_internal = max(frontier, key=lambda row: row.internal_validation_gain, default=None)
    best_transfer = max(frontier, key=lambda row: row.external_validation_gain, default=None)
    lines = [
        "MMCI Report",
        f"experiment_intent: {config.experiment_intent}",
        f"transfer_gate_status: {transfer_gate_status}",
        f"population_size: {config.population_size}",
        f"cycles: {config.cycles}",
        f"benchmark_family: {benchmark_config.digit_corpus}",
        f"benchmark_digit_corpus: {benchmark_config.digit_corpus}",
        f"benchmark_max_n: {benchmark_config.max_n}",
        f"benchmark_focus_mode: {benchmark_config.focus_mode}",
        f"world_family: {config.world_family}",
        f"benchmark_bases: {','.join(str(base) for base in benchmark_config.bases)}",
        f"frontier_count: {len(frontier)}",
        f"confirmed_laws: {len(confirmed_laws)}",
        "",
        "Parallel runtime:",
        f"- jobs_requested={parallel_runtime.jobs_requested}",
        f"- jobs_effective={parallel_runtime.jobs_effective}",
        f"- throughput_mode={parallel_runtime.throughput_mode}",
        f"- target_cpu_util={parallel_runtime.target_cpu_util:.1f}",
        f"- min_jobs={parallel_runtime.min_jobs}",
        f"- max_jobs={parallel_runtime.max_jobs}",
        f"- multiprocessing_context={parallel_runtime.multiprocessing_context}",
        "",
        "GPU runtime:",
    ]
    lines.extend(format_runtime_lines(gpu_runtime))
    lines.extend(
        [
            "",
            "Runtime telemetry:",
            f"- mean_cpu_util={_fmt_optional(telemetry_summary.get('mean_cpu_util'))}",
            f"- p95_cpu_util={_fmt_optional(telemetry_summary.get('p95_cpu_util'))}",
            f"- mean_gpu_util={_fmt_optional(telemetry_summary.get('mean_gpu_util'))}",
            f"- p95_gpu_util={_fmt_optional(telemetry_summary.get('p95_gpu_util'))}",
            f"- average_active_cpu_slots={_fmt_optional(telemetry_summary.get('average_active_cpu_slots'))}",
            f"- p95_active_cpu_slots={_fmt_optional(telemetry_summary.get('p95_active_cpu_slots'))}",
            f"- gpu_starvation_seconds={_fmt_optional(telemetry_summary.get('gpu_starvation_seconds'))}",
            f"- cpu_backpressure_seconds={_fmt_optional(telemetry_summary.get('cpu_backpressure_seconds'))}",
            f"- realized_gpu_batch_count={telemetry_summary.get('realized_gpu_batch_count')}",
            f"- mean_gpu_batch_size={_fmt_optional(telemetry_summary.get('mean_gpu_batch_size'))}",
            f"- p95_gpu_batch_size={_fmt_optional(telemetry_summary.get('p95_gpu_batch_size'))}",
            f"- mean_gpu_batch_latency_seconds={_fmt_optional(telemetry_summary.get('mean_gpu_batch_latency_seconds'))}",
            f"- p95_gpu_batch_latency_seconds={_fmt_optional(telemetry_summary.get('p95_gpu_batch_latency_seconds'))}",
            f"- mean_gpu_request_wait_seconds={_fmt_optional(telemetry_summary.get('mean_gpu_request_wait_seconds'))}",
            f"- p95_gpu_request_wait_seconds={_fmt_optional(telemetry_summary.get('p95_gpu_request_wait_seconds'))}",
        ]
    )
    lines.extend(
        [
            "",
            "Population integrity:",
            f"- population_integrity_ok={integrity_summary.get('population_integrity_ok')}",
            f"- ranking_state_count_in={integrity_summary.get('ranking_state_count_in')}",
            f"- ranking_state_count_out={integrity_summary.get('ranking_state_count_out')}",
            f"- duplicate_input_instance_ids={integrity_summary.get('duplicate_input_instance_ids')}",
            f"- duplicate_output_instance_ids={integrity_summary.get('duplicate_output_instance_ids')}",
        ]
    )
    if seed_summary is not None:
        lines.extend(
            [
                "",
                "Seed summary:",
                f"- seed_source_run_dir={seed_summary.get('seed_source_run_dir')}",
                f"- seed_package={seed_summary.get('seed_package')}",
                f"- seeded_world_count={seed_summary.get('seeded_world_count')}",
                f"- seeded_edit_count={seed_summary.get('seeded_edit_count')}",
                f"- seed_bootstrap_edit_count={seed_summary.get('seed_bootstrap_edit_count')}",
                f"- seed_archive_edit_count={seed_summary.get('seed_archive_edit_count')}",
                f"- seeded_law_count={seed_summary.get('seeded_law_count')}",
                f"- seed_strategy={seed_summary.get('seed_strategy')}",
            ]
        )
    lines.extend(
        [
            "",
            "External transfer:",
            f"- positive_structural_transfer={transfer_summary.get('positive_structural_transfer', 0)}",
            f"- screened_transfer_count={transfer_summary.get('screened_transfer_count', 0)}",
            f"- blocked_collapse_transfer={transfer_summary.get('blocked_collapse_transfer', 0)}",
            f"- no_gain_transfer={transfer_summary.get('no_gain_transfer', 0)}",
            f"- best_transfer_mode={transfer_summary.get('best_transfer_mode', 'none')}",
            f"- top_screen_reasons={json.dumps(transfer_summary.get('top_screen_reasons', []), sort_keys=True)}",
            f"- top_schema_classes={json.dumps(transfer_summary.get('top_schema_classes', []), sort_keys=True)}",
            f"- structural_transferability={json.dumps(transfer_summary.get('structural_transferability', {}), sort_keys=True)}",
        ]
    )
    lines.extend(["", "Hotspot timings:"])
    for key, value in sorted(hotspot_timings.items()):
        lines.append(f"- {key}={value:.6f}")
    if latent_profile is not None:
        lines.extend(
            [
                "",
                "Latent proposer profile:",
                f"- status={latent_profile.status}",
                f"- reason={latent_profile.reason}",
                f"- cpu_seconds={_fmt_optional(latent_profile.cpu_seconds)}",
                f"- accelerator_seconds={_fmt_optional(latent_profile.accelerator_seconds)}",
                f"- speedup={_fmt_optional(latent_profile.speedup)}",
                f"- candidate_count={latent_profile.candidate_count}",
            ]
        )
    if best_internal is not None:
        lines.append(
            "best_internal: "
            f"{best_internal.world_id} val_gain={best_internal.internal_validation_gain:.4f} "
            f"test_gain={best_internal.internal_test_gain:.4f}"
        )
    if best_transfer is not None:
        lines.append(
            "best_transfer: "
            f"{best_transfer.world_id} ext_val={best_transfer.external_validation_gain:.4f} "
            f"ext_test={best_transfer.external_test_gain:.4f}"
        )
    if confirmed_laws:
        lines.append("confirmed_law_ids: " + ", ".join(law.law_id for law in confirmed_laws[:5]))
    lines.append("internal novelty, external transfer, and post-hoc interpretation are reported separately by design.")
    return "\n".join(lines) + "\n"


def _write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=False) + "\n")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _parse_bases(text: str | Iterable[int]) -> tuple[int, ...]:
    if isinstance(text, str):
        return tuple(sorted(int(part.strip()) for part in text.split(",") if part.strip()))
    return tuple(sorted(int(part) for part in text))


def _cv(values: tuple[float, ...]) -> float:
    if not values:
        return float("inf")
    mean = statistics.fmean(values)
    if math.isclose(mean, 0.0, abs_tol=1e-9):
        return 0.0 if all(math.isclose(value, 0.0, abs_tol=1e-9) for value in values) else float("inf")
    if len(values) == 1:
        return 0.0
    return statistics.pstdev(values) / abs(mean)


def _unique_ratio(nodes: tuple[Node, ...]) -> float:
    serial = {json.dumps(_node_signature(node), sort_keys=True) for node in nodes}
    return float(len(serial)) / float(max(1, len(nodes)))


def _node_signature(node: Node) -> object:
    if isinstance(node, Term):
        return [node.symbol, [_node_signature(arg) for arg in node.args]]
    return ["var", getattr(node, "name", "")]


def _node_tokens(node: Node) -> tuple[str, ...]:
    if isinstance(node, Term):
        tokens = [node.symbol]
        for arg in node.args:
            tokens.extend(_node_tokens(arg))
        return tuple(tokens)
    return ("VAR",)


def _edit_row(parent_world_id: str, parent_instance_id: str, child: _WorldState, edit: TheoryEdit, proposer: str) -> dict[str, object]:
    return {
        "instance_id": child.instance_id,
        "world_id": child.spec.world_id,
        "parent_instance_id": parent_instance_id,
        "parent_world_id": parent_world_id,
        "cycle": child.cycle,
        "proposer": proposer,
        "status": child.status,
        "support_ratio": child.support_ratio,
        "internal_train_gain": child.train_gain,
        "internal_validation_gain": child.val_gain,
        "internal_test_gain": child.test_gain,
        "external_validation_gain": child.external_val_gain,
        "external_test_gain": child.external_test_gain,
        "transferability_prior": child.transferability_prior,
        "edit": serialize_edit(edit),
    }


def _profile_latent_hotspot(
    *,
    config: MMCIConfig,
    gpu_runtime: GpuRuntime,
    seed: int,
    states: list[_WorldState],
) -> LatentProfile | None:
    if not config.profile_hotspots:
        return None
    if not states:
        return LatentProfile(
            status="skipped",
            reason="no_states_available",
            cpu_seconds=None,
            accelerator_seconds=None,
            speedup=None,
            repeats=0,
            candidate_count=0,
            cpu_runtime=gpu_runtime.to_json(),
            accelerator_runtime=gpu_runtime.to_json(),
        )
    try:
        cpu_runtime = resolve_gpu_runtime(
            GpuRuntimeConfig(
                device="cpu",
                gpu_stack="torch",
                gpu_memory_fraction=config.gpu_memory_fraction,
                gpu_batch_size=config.gpu_batch_size,
                profile_hotspots=True,
            ),
            subsystem="mmci",
            supports_gpu=True,
            supported_stacks={"torch"},
        )
    except GpuRuntimeError:
        return LatentProfile(
            status="skipped",
            reason="torch_runtime_unavailable",
            cpu_seconds=None,
            accelerator_seconds=None,
            speedup=None,
            repeats=0,
            candidate_count=0,
            cpu_runtime={
                "requested_device": "cpu",
                "requested_stack": "torch",
                "resolved_device": "cpu",
                "resolved_stack": "none",
                "using_gpu": False,
            },
            accelerator_runtime=gpu_runtime.to_json(),
        )
    sample_state = states[0]
    return benchmark_latent_backend(
        sample_state.spec,
        sample_state.snapshot,
        tuple(edit for state in states[: min(4, len(states))] for edit in state.active_edits),
        cpu_runtime=cpu_runtime,
        accelerator_runtime=gpu_runtime,
        repeats=3,
        max_candidates=max(4, min(32, config.population_size)),
        seed=seed,
    )


def _fmt_optional(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.6f}"


def _record_progress(
    config: MMCIConfig,
    progress_path: Path,
    heartbeat_path: Path,
    payload: dict[str, object],
) -> None:
    row = dict(payload)
    with progress_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
    heartbeat_path.write_text(json.dumps(row, indent=2), encoding="utf-8")
    event = str(row.get("event", "progress"))
    details = " ".join(
        f"{key}={row[key]}"
        for key in (
            "stage",
            "cycle",
            "population_count",
            "candidate_count",
            "active_count",
            "core_count",
            "active_cpu_slots",
            "tasks_submitted",
            "tasks_completed",
            "accepted_candidates",
            "invalid_worlds",
            "queued_gpu_batches",
            "realized_gpu_batch_count",
            "realized_gpu_batch_size",
            "best_internal_validation_gain",
            "best_external_validation_gain",
            "population_integrity_ok",
            "ranking_state_count_in",
            "ranking_state_count_out",
            "status",
            "elapsed_seconds",
        )
        if key in row
    )
    print(f"MMCI {event} {details}".rstrip(), flush=True)
