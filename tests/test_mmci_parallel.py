from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prime_emergence.gpu import GpuRuntime
from prime_emergence.mmci.engine import (
    MMCIConfig,
    _AdaptiveThroughputController,
    _ParallelRuntime,
    _WorldState,
    _initialize_mmci_worker,
    _rank_population,
    _resolve_parallel_runtime,
    run_mmci,
)
from prime_emergence.mmci.mdl import MDLBreakdown, SnapshotMDLScore
from prime_emergence.mmci.worlds import GenerationBudgets, SplitSnapshot, WorldSnapshot, WorldSpec
from prime_emergence.mmci.terms import Term


def _make_config(out_dir: Path, *, jobs: str, throughput_mode: str = "static") -> MMCIConfig:
    return MMCIConfig(
        population_size=4,
        cycles=1,
        seed=19,
        train_size=64,
        val_size=16,
        test_size=16,
        benchmark_max_n=32,
        device="cpu",
        gpu_stack="none",
        gpu_batch_size=8,
        out_dir=out_dir,
        jobs=jobs,
        latent_score_pool_size=64,
        throughput_mode=throughput_mode,
        max_jobs=jobs,
    )


def _population_signature(result) -> tuple[tuple[object, ...], ...]:
    return tuple(
        (
            row.world_id,
            row.cycle,
            row.status,
            round(row.internal_validation_gain, 6),
            round(row.external_validation_gain, 6),
            round(row.theory_bits, 6),
            row.active,
            row.core,
        )
        for row in result.population
    )


def _frontier_signature(result) -> tuple[tuple[object, ...], ...]:
    return tuple(
        (
            row.world_id,
            row.cycle,
            row.status,
            round(row.internal_validation_gain, 6),
            round(row.external_validation_gain, 6),
            round(row.theory_bits, 6),
            row.post_filtered,
        )
        for row in result.frontier
    )


def _dummy_state(instance_id: str, world_id: str, *, val_gain: float, ext_gain: float) -> _WorldState:
    spec = WorldSpec(
        world_id=world_id,
        signature={"c0": 0, "f": 1},
        precedence=("c0", "f"),
        root_weights={"f": 1.0},
        seed_term_strategy="fixture",
        rules=(),
        macros=(),
        normalization_strategy="innermost_left_to_right",
        budgets=GenerationBudgets(train_size=2, val_size=1, test_size=1),
        seed=1,
        instance_id=instance_id,
    )
    raw_terms = (Term("f", (Term("c0", ()),)),)
    split = SplitSnapshot("train", raw_terms, raw_terms, ((),), 0)
    snapshot = WorldSnapshot(spec, split, split, split, ("f", "c0"), {}, True, None)
    breakdown = MDLBreakdown("train", 1.0, 0.0, 1.0, 1.0, 2.0, 3.0, 1)
    score = SnapshotMDLScore(train=breakdown, val=breakdown, test=breakdown)
    return _WorldState(
        spec=spec,
        snapshot=snapshot,
        score=score,
        baseline_score=score,
        train_gain=val_gain * 2.0,
        val_gain=val_gain,
        test_gain=val_gain,
        replay_gains=(1.0, 1.0),
        replay_cv=0.0,
        support_ratio=0.5,
        active_edits=(),
        transfer_results=(),
        external_val_gain=ext_gain,
        external_test_gain=ext_gain,
        benchmark_val_bits=None,
        benchmark_test_bits=None,
        transferability_prior=0.0,
        active=True,
        core=False,
        cycle=1,
        status="active",
        notes="fixture",
    )


class MMCIParallelTests(unittest.TestCase):
    def test_max_jobs_auto_uses_full_physical_core_ceiling(self) -> None:
        config = _make_config(Path("/tmp/mmci_parallel"), jobs="auto", throughput_mode="adaptive")
        with mock.patch("prime_emergence.mmci.engine.psutil.cpu_count", side_effect=lambda logical=False: 16 if not logical else 32):
            runtime = _resolve_parallel_runtime(config)
        self.assertEqual(16, runtime.jobs_effective)
        self.assertEqual(16, runtime.max_jobs)

    def test_worker_initializer_disables_cuda_visibility(self) -> None:
        previous = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            _initialize_mmci_worker()
            self.assertEqual("", os.environ.get("CUDA_VISIBLE_DEVICES"))
        finally:
            if previous is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous

    def test_jobs_one_and_two_produce_same_population_and_frontier(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_one, tempfile.TemporaryDirectory() as tmp_two:
            serial = run_mmci(_make_config(Path(tmp_one), jobs="1", throughput_mode="static"))
            parallel = run_mmci(_make_config(Path(tmp_two), jobs="2", throughput_mode="static"))
        self.assertEqual(serial.manifest["status"], parallel.manifest["status"])
        self.assertEqual(_population_signature(serial), _population_signature(parallel))
        self.assertEqual(_frontier_signature(serial), _frontier_signature(parallel))
        self.assertEqual(serial.manifest["parallel_runtime"]["jobs_requested"], "1")
        self.assertEqual(parallel.manifest["parallel_runtime"]["jobs_requested"], "2")
        self.assertEqual(parallel.manifest["parallel_runtime"]["jobs_effective"], 2)
        self.assertIn("structural_transferability", parallel.manifest["transfer_summary"])

    def test_duplicate_world_ids_do_not_collapse_ranking(self) -> None:
        states = [
            _dummy_state("instance_a", "shared_world", val_gain=2.0, ext_gain=0.1),
            _dummy_state("instance_b", "shared_world", val_gain=1.5, ext_gain=0.2),
        ]
        ranked = _rank_population(states)
        self.assertEqual(2, len(ranked))
        self.assertEqual({"instance_a", "instance_b"}, {state.instance_id for state in ranked})

    def test_adaptive_controller_ignores_load_average_for_slot_increase(self) -> None:
        config = _make_config(Path("/tmp/mmci_parallel"), jobs="2", throughput_mode="adaptive")
        runtime = _ParallelRuntime(
            jobs_requested="2",
            jobs_effective=8,
            multiprocessing_context="forkserver",
            throughput_mode="adaptive",
            target_cpu_util=80.0,
            min_jobs=4,
            max_jobs=16,
            scheduler_interval_seconds=0.0,
        )
        gpu_runtime = GpuRuntime(
            requested_device="cpu",
            requested_stack="none",
            resolved_device="cpu",
            resolved_stack="none",
            using_gpu=False,
            selected_device_index=None,
            selected_device_name=None,
            selected_total_memory_mb=None,
            gpu_batch_size=8,
            gpu_memory_fraction=None,
            profile_hotspots=False,
            reason="test",
            subsystem="mmci",
            supports_gpu=True,
            available_stacks={"torch": False, "cupy": False, "numba": False},
            visible_devices=(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            controller = _AdaptiveThroughputController(
                config=config,
                parallel_runtime=runtime,
                gpu_runtime=gpu_runtime,
                run_started=0.0,
                telemetry_path=Path(tmp) / "telemetry.jsonl",
            )
            controller.active_cpu_slots = 6
            with mock.patch("prime_emergence.mmci.engine.psutil.cpu_percent", return_value=50.0):
                with mock.patch("prime_emergence.mmci.engine.os.getloadavg", return_value=(100.0, 100.0, 100.0)):
                    with mock.patch("prime_emergence.mmci.engine.total_rss_mb", return_value=512.0):
                        sample = controller.maybe_sample(queued_cpu_tasks=12, queued_gpu_batches=0)
        self.assertIsNotNone(sample)
        self.assertEqual(7, controller.active_cpu_slots)

    def test_integrity_failure_sets_failed_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _make_config(Path(tmp), jobs="2", throughput_mode="adaptive")
            with mock.patch("prime_emergence.mmci.engine._make_instance_id", return_value="dup_instance"):
                result = run_mmci(config)
        self.assertEqual("failed_population_integrity", result.manifest["status"])
        self.assertFalse(result.manifest["population_integrity_ok"])

    def test_adaptive_mode_writes_runtime_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = run_mmci(_make_config(Path(tmp), jobs="2", throughput_mode="adaptive"))
            telemetry_path = Path(tmp) / "runtime_telemetry.jsonl"
            self.assertTrue(telemetry_path.exists())
            lines = [line for line in telemetry_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertGreaterEqual(len(lines), 1)
        self.assertEqual(result.manifest["parallel_runtime"]["throughput_mode"], "adaptive")
        self.assertIn("runtime_telemetry", result.manifest)


if __name__ == "__main__":
    unittest.main()
