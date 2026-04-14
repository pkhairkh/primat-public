from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prime_emergence.zk_strings import pipeline as pipeline_mod
from prime_emergence.zk_strings import runtime as runtime_mod
from prime_emergence.zk_strings.corpus import CorpusMemoryEstimate, SearchSplit, build_corpus, estimate_corpus_memory
from prime_emergence.zk_strings.discovery import compute_masked_last_token_prediction, score_concepts
from prime_emergence.zk_strings.enumerator import enumerate_predicates
from prime_emergence.zk_strings.language import canonicalize_expr, parse_expr, sexpr
from prime_emergence.zk_strings.matcher import PredicateMatcher
from prime_emergence.zk_strings.pipeline import RunConfig, run_pipeline
from prime_emergence.zk_strings.support import minimum_support_count

_ARTIFACTS = [
    "concepts.jsonl",
    "statements.jsonl",
    "pattern_clusters.json",
    "compression_gain.csv",
    "heldout_prediction.csv",
    "heldout_stability.csv",
    "alignment_eval.csv",
    "report.txt",
    "run_manifest.json",
]
_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _make_config(out_dir: str | Path, *, jobs: str = "1", **overrides: object) -> RunConfig:
    params: dict[str, object] = {
        "max_n": 120,
        "bases": (2, 10),
        "pattern_max_len": 2,
        "gap_max": 1,
        "position_max": 1,
        "max_boolean_depth": 1,
        "top_k_concepts": 10,
        "top_k_statements": 12,
        "seed": 99,
        "out_dir": Path(out_dir),
        "jobs_requested": jobs,
        "batch_size": 32,
        "max_candidates": 5_000,
        "max_wall_seconds": 1_800.0,
        "max_rss_mb": 2_048,
        "checkpoint_every": 500,
    }
    params.update(overrides)
    return RunConfig(**params)


def _normalize_manifest(text: str) -> dict[str, object]:
    payload = json.loads(text)
    for key in ("jobs_requested", "jobs_effective", "elapsed_seconds", "rss_peak_mb", "hotspot_timings"):
        payload.pop(key, None)
    if "gpu_runtime" in payload and isinstance(payload["gpu_runtime"], dict):
        payload["gpu_runtime"].pop("visible_devices", None)
        payload["gpu_runtime"].pop("available_stacks", None)
    return payload


def _normalize_report(text: str) -> str:
    ignored = (
        "elapsed_seconds:",
        "jobs_requested:",
        "jobs_effective:",
        "rss_peak_mb:",
        "- requested_device=",
        "- requested_stack=",
        "- resolved_device=",
        "- resolved_stack=",
        "- using_gpu=",
        "- reason=",
        "- corpus_build_seconds=",
        "- predicate_enumeration_seconds=",
        "- candidate_evaluation_seconds=",
        "- postprocess_seconds=",
    )
    lines = [line for line in text.splitlines() if not line.startswith(ignored)]
    return "\n".join(lines)


class _WallClockStopTracker(runtime_mod.BudgetTracker):
    def __init__(self, max_wall_seconds: float, max_rss_mb: float, start_time: float) -> None:
        super().__init__(max_wall_seconds=max_wall_seconds, max_rss_mb=max_rss_mb, start_time=start_time)
        limit = float(max_wall_seconds) + 1.0
        ticks = iter([0.0, limit, limit, limit])
        self.time_fn = lambda: next(ticks, limit)


class _RssStopTracker(runtime_mod.BudgetTracker):
    def __init__(self, max_wall_seconds: float, max_rss_mb: float, start_time: float) -> None:
        super().__init__(max_wall_seconds=max_wall_seconds, max_rss_mb=max_rss_mb, start_time=start_time)
        rss = float(max_rss_mb) + 64.0
        samples = iter([rss, rss, rss])
        self.rss_fn = lambda: next(samples, rss)


class ZKStringLanguageTests(unittest.TestCase):
    def test_parser_canonicalizer_round_trip(self) -> None:
        formulas = [
            "(and (contains 10 1?3) (starts_with 2 10))",
            "(or (token_eq 10 right 0 7) (not (token_eq 10 right 0 7)))",
            "(and (same_token 2 left 0 10 right 0) (len_rel 10 gt 2))",
            "(contains 10 1*{0,2}3)",
        ]
        for text in formulas:
            expr = parse_expr(text)
            canon = canonicalize_expr(expr)
            reparsed = parse_expr(sexpr(canon))
            self.assertEqual(sexpr(canon), sexpr(canonicalize_expr(reparsed)))

    def test_canonicalize_commutative_boolean(self) -> None:
        left = parse_expr("(and (token_eq 10 right 0 7) (starts_with 2 10))")
        right = parse_expr("(and (starts_with 2 10) (token_eq 10 right 0 7))")
        self.assertEqual(sexpr(canonicalize_expr(left)), sexpr(canonicalize_expr(right)))

    def test_parse_rejects_unknown_predicates_and_internal_symbols(self) -> None:
        with self.assertRaises(ValueError):
            parse_expr("(hidden_sidecar 10 1)")
        with self.assertRaises(ValueError):
            parse_expr("(_WORKER_BANK 10 1)")


class ZKStringMatcherTests(unittest.TestCase):
    def test_matcher_operates_on_raw_strings_only(self) -> None:
        split = SearchSplit(
            name="toy",
            row_ids=np.arange(4, dtype=np.int64),
            channels={
                2: np.array(["101", "111", "100", "110"]),
                10: np.array(["5", "7", "4", "6"]),
            },
            masked_last_inputs={2: np.array(["10", "11", "10", "11"]), 10: np.array(["", "", "", ""])},
            masked_last_targets={2: np.array(["1", "1", "0", "0"]), 10: np.array(["5", "7", "4", "6"])},
        )
        matcher = PredicateMatcher(split)
        expr = parse_expr("(and (starts_with 2 1?1) (token_eq 10 right 0 7))")
        mask = matcher.eval_predicate(expr)
        self.assertEqual(mask.tolist(), [False, True, False, False])

    def test_corpus_boundary_exposes_no_numeric_oracle(self) -> None:
        corpus, _ = build_corpus(24, (2, 10), seed=7)
        self.assertFalse(hasattr(corpus.observed, "numbers"))
        self.assertFalse(hasattr(corpus.observed, "oracle"))
        self.assertFalse(hasattr(corpus.observed, "digit_l"))
        self.assertFalse(hasattr(corpus.observed, "digit_r"))
        self.assertEqual(sorted(corpus.observed.channels), [2, 10])


class ZKStringEnumeratorTests(unittest.TestCase):
    def test_no_arithmetic_surface_in_emitted_predicates(self) -> None:
        corpus, _ = build_corpus(240, (2, 10), seed=9)
        predicates = enumerate_predicates(
            corpus.observed,
            bases=corpus.bases,
            pattern_max_len=2,
            gap_max=1,
            position_max=1,
            max_boolean_depth=1,
        )
        banned = ["(+", "(*", "exists", "forall", "(S ", "(len_b ", "(digit_l ", "(digit_r "]
        for predicate in predicates[:200]:
            text = sexpr(predicate)
            self.assertTrue(all(token not in text for token in banned), msg=text)

    def test_negation_generation_remains_atomic_only(self) -> None:
        corpus, _ = build_corpus(240, (2, 10), seed=9)
        predicates = enumerate_predicates(
            corpus.observed,
            bases=corpus.bases,
            pattern_max_len=2,
            gap_max=1,
            position_max=1,
            max_boolean_depth=2,
        )
        texts = {sexpr(predicate) for predicate in predicates}
        self.assertTrue(any(text.startswith("(not (token_eq") for text in texts))
        self.assertFalse(any(text.startswith("(not (and") or text.startswith("(not (or") for text in texts))

    def test_shared_support_threshold_helper(self) -> None:
        self.assertEqual(minimum_support_count(50), 64)
        self.assertEqual(minimum_support_count(101), 64)
        self.assertEqual(minimum_support_count(10_000), 200)


class ZKStringDiscoveryTests(unittest.TestCase):
    def test_semantic_dedup_collapses_equivalent_formulas(self) -> None:
        corpus, _ = build_corpus(240, (2, 10), seed=13)
        predicates = [
            parse_expr("(and (contains 10 1) (starts_with 2 1))"),
            parse_expr("(and (starts_with 2 1) (contains 10 1))"),
        ]
        concepts, stats = score_concepts(predicates, split=corpus.observed, top_k=10)
        self.assertEqual(len(concepts), 1)
        self.assertGreaterEqual(stats.semantic_filtered, 1)

    def test_real_pattern_beats_random_partition_on_toy_corpus(self) -> None:
        left = ["100", "110", "120", "130"] * 20
        right = ["331", "341", "351", "361"] * 20
        texts = np.array(left + right)
        split = SearchSplit(
            name="toy",
            row_ids=np.arange(len(texts), dtype=np.int64),
            channels={10: texts},
            masked_last_inputs={10: np.array([text[:-1] for text in texts])},
            masked_last_targets={10: np.array([text[-1] for text in texts])},
        )
        predicates = [
            parse_expr("(ends_with 10 0)"),
            parse_expr("(contains 10 2)"),
        ]
        concepts, _ = score_concepts(predicates, split=split, top_k=10)
        self.assertGreater(concepts[0].compression_component, 0.0)
        self.assertEqual(concepts[0].formula_sexpr, "(ends_with 10 0)")

    def test_prediction_uses_only_unreferenced_bases(self) -> None:
        corpus, _ = build_corpus(240, (2, 10), seed=21)
        concepts, _ = score_concepts([parse_expr("(contains 10 1)")], split=corpus.observed, top_k=10)
        rows = compute_masked_last_token_prediction(concepts, observed_split=corpus.observed, heldout_split=corpus.heldout)
        self.assertEqual(concepts[0].validation_bases, [2])
        bases = {row["validation_base"] for row in rows if row["validation_base"] is not None}
        self.assertEqual(bases, {2})

    def test_composed_formula_score_uses_real_mask(self) -> None:
        corpus, _ = build_corpus(240, (2, 10), seed=31)
        expr = parse_expr("(and (contains 10 1) (starts_with 2 1))")
        concepts, _ = score_concepts([expr], split=corpus.observed, top_k=10)
        matcher = PredicateMatcher(corpus.observed)
        expected_true_count = int(np.count_nonzero(matcher.eval_predicate(expr)))
        self.assertEqual(concepts[0].observed_true_count, expected_true_count)


class ZKStringRuntimeTests(unittest.TestCase):
    def test_resolve_jobs_auto_uses_physical_minus_two(self) -> None:
        with mock.patch("prime_emergence.zk_strings.runtime.psutil.cpu_count") as cpu_count:
            cpu_count.side_effect = lambda logical=False: 8 if logical is False else 16
            self.assertEqual(runtime_mod.resolve_jobs("auto"), 6)

    def test_worker_thread_clamp_applies_limit_one(self) -> None:
        with mock.patch("prime_emergence.zk_strings.runtime.threadpool_limits") as limits:
            runtime_mod.configure_worker_runtime()
            limits.assert_called_once_with(limits=1)
        for env_name in _THREAD_ENV_VARS:
            self.assertEqual(os.environ.get(env_name), "1")

    def test_multiprocessing_context_prefers_forkserver_on_posix(self) -> None:
        with mock.patch.object(runtime_mod.os, "name", "posix"):
            with mock.patch.object(runtime_mod.mp, "get_all_start_methods", return_value=["forkserver", "spawn"]):
                self.assertEqual(runtime_mod.multiprocessing_context_name(), "forkserver")

    def test_multiprocessing_context_falls_back_to_spawn(self) -> None:
        with mock.patch.object(runtime_mod.os, "name", "posix"):
            with mock.patch.object(runtime_mod.mp, "get_all_start_methods", return_value=["spawn"]):
                self.assertEqual(runtime_mod.multiprocessing_context_name(), "spawn")


class ZKStringCorpusTests(unittest.TestCase):
    def test_estimate_corpus_memory_scales_with_problem_size(self) -> None:
        small = estimate_corpus_memory(120, (2, 10))
        large = estimate_corpus_memory(10_000, (2, 3, 5, 7, 10))
        self.assertEqual(small.row_count, 119)
        self.assertGreater(large.estimated_peak_bytes, small.estimated_peak_bytes)
        self.assertGreater(large.max_chars_by_base[2], small.max_chars_by_base[2])


class ZKStringPipelineTests(unittest.TestCase):
    def _assert_artifacts_exist(self, out_dir: Path) -> None:
        for name in _ARTIFACTS:
            self.assertTrue((out_dir / name).exists(), msg=f"missing {name}")

    def _assert_outputs_equivalent(self, left_dir: Path, right_dir: Path) -> None:
        exact_files = [
            "concepts.jsonl",
            "statements.jsonl",
            "pattern_clusters.json",
            "compression_gain.csv",
            "heldout_prediction.csv",
            "heldout_stability.csv",
            "alignment_eval.csv",
        ]
        for name in exact_files:
            left = (left_dir / name).read_text(encoding="utf-8")
            right = (right_dir / name).read_text(encoding="utf-8")
            self.assertEqual(left, right, msg=f"{name} differed")

        left_manifest = _normalize_manifest((left_dir / "run_manifest.json").read_text(encoding="utf-8"))
        right_manifest = _normalize_manifest((right_dir / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(left_manifest, right_manifest)

        left_report = _normalize_report((left_dir / "report.txt").read_text(encoding="utf-8"))
        right_report = _normalize_report((right_dir / "report.txt").read_text(encoding="utf-8"))
        self.assertEqual(left_report, right_report)

    def test_jobs_one_and_two_produce_same_discovery_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="This process .* is multi-threaded, use of fork\\(\\) may lead to deadlocks in the child.",
                    category=DeprecationWarning,
                )
                run_pipeline(_make_config(tmp1, jobs="1"))
                run_pipeline(_make_config(tmp2, jobs="2"))
            self._assert_outputs_equivalent(Path(tmp1), Path(tmp2))

    def test_runner_outputs_are_deterministic_with_jobs_one(self) -> None:
        python = str(ROOT / ".venv" / "bin" / "python")
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            common = [
                python,
                str(ROOT / "scripts" / "run_zk_strings.py"),
                "--max-n",
                "120",
                "--bases",
                "2,10",
                "--pattern-max-len",
                "2",
                "--gap-max",
                "1",
                "--position-max",
                "1",
                "--max-boolean-depth",
                "1",
                "--top-k-concepts",
                "10",
                "--top-k-statements",
                "12",
                "--seed",
                "99",
                "--jobs",
                "1",
            ]
            subprocess.run(common + ["--out-dir", tmp1], check=True, cwd=ROOT)
            subprocess.run(common + ["--out-dir", tmp2], check=True, cwd=ROOT)
            self._assert_outputs_equivalent(Path(tmp1), Path(tmp2))
            report = (Path(tmp1) / "report.txt").read_text(encoding="utf-8")
            self.assertIn("It had no arithmetic operators", report)

    def test_candidate_budget_stop_writes_partial_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = run_pipeline(_make_config(tmp, jobs="1", max_candidates=25))
            self._assert_artifacts_exist(Path(tmp))
            self.assertEqual(result.manifest["status"], "partial")
            self.assertEqual(result.manifest["stop_reason"], "max_candidates")
            self.assertTrue(result.manifest["budget_hit"])

    def test_memory_preflight_warning_continues_and_reports(self) -> None:
        estimate = CorpusMemoryEstimate(
            row_count=119,
            observed_count=95,
            heldout_count=24,
            max_chars_by_base={2: 7, 10: 3},
            raw_string_bytes=80 * 1024 * 1024,
            estimated_peak_bytes=80 * 1024 * 1024,
            overhead_multiplier=1.35,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with mock.patch.object(pipeline_mod, "estimate_corpus_memory", return_value=estimate):
                    result = run_pipeline(_make_config(tmp, jobs="1", max_rss_mb=100))
            self.assertTrue(any("Estimated corpus peak memory" in str(item.message) for item in caught))
            self.assertEqual(result.manifest["corpus_memory_preflight"]["status"], "warning")
            report = (Path(tmp) / "report.txt").read_text(encoding="utf-8")
            self.assertIn("corpus_memory_preflight: warning", report)

    def test_memory_preflight_limit_fails_early_and_writes_failure_manifest(self) -> None:
        estimate = CorpusMemoryEstimate(
            row_count=119,
            observed_count=95,
            heldout_count=24,
            max_chars_by_base={2: 7, 10: 3},
            raw_string_bytes=95 * 1024 * 1024,
            estimated_peak_bytes=95 * 1024 * 1024,
            overhead_multiplier=1.35,
        )
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(pipeline_mod, "estimate_corpus_memory", return_value=estimate):
                with self.assertRaises(MemoryError):
                    run_pipeline(_make_config(tmp, jobs="1", max_rss_mb=100))
            manifest = json.loads((Path(tmp) / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(manifest["stop_reason"], "memory_preflight_limit")
            self.assertEqual(manifest["corpus_memory_preflight"]["status"], "error")
            report = (Path(tmp) / "report.txt").read_text(encoding="utf-8")
            self.assertIn("failure report", report.lower())
            self.assertIn("memory_preflight_limit", report)

    def test_wall_time_budget_stop_writes_partial_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(pipeline_mod, "BudgetTracker", _WallClockStopTracker):
                result = run_pipeline(_make_config(tmp, jobs="1", max_wall_seconds=0.01))
            self._assert_artifacts_exist(Path(tmp))
            self.assertEqual(result.manifest["status"], "partial")
            self.assertEqual(result.manifest["stop_reason"], "max_wall_seconds")
            self.assertTrue(result.manifest["budget_hit"])

    def test_rss_budget_stop_writes_partial_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(pipeline_mod, "BudgetTracker", _RssStopTracker):
                result = run_pipeline(_make_config(tmp, jobs="1", max_rss_mb=16))
            self._assert_artifacts_exist(Path(tmp))
            self.assertEqual(result.manifest["status"], "partial")
            self.assertEqual(result.manifest["stop_reason"], "max_rss_mb")
            self.assertTrue(result.manifest["rss_peak_mb"] >= 16.0)

    def test_checkpoint_writes_intermediate_concepts_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            original_write_concepts = pipeline_mod._write_concepts
            original_write_manifest = pipeline_mod._write_manifest
            with mock.patch.object(pipeline_mod, "_write_concepts", wraps=original_write_concepts) as write_concepts:
                with mock.patch.object(pipeline_mod, "_write_manifest", wraps=original_write_manifest) as write_manifest:
                    run_pipeline(_make_config(tmp, jobs="1", checkpoint_every=1, top_k_concepts=5, top_k_statements=5))
            self.assertGreater(write_concepts.call_count, 1)
            self.assertGreater(write_manifest.call_count, 1)
            self._assert_artifacts_exist(Path(tmp))

    def test_manifest_includes_runtime_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_pipeline(_make_config(tmp, jobs="1"))
            manifest = json.loads((Path(tmp) / "run_manifest.json").read_text(encoding="utf-8"))
            for key in (
                "status",
                "stop_reason",
                "elapsed_seconds",
                "evaluated_candidates",
                "accepted_candidates",
                "jobs_requested",
                "jobs_effective",
                "multiprocessing_context",
                "batch_size",
                "rss_peak_mb",
                "budget_hit",
                "corpus_memory_preflight",
                "gpu_runtime",
                "hotspot_timings",
            ):
                self.assertIn(key, manifest)
            self.assertEqual(manifest["jobs_requested"], "1")
            self.assertIn("status", manifest["corpus_memory_preflight"])
            self.assertIn("estimated_peak_mb", manifest["corpus_memory_preflight"])
            self.assertEqual(manifest["gpu_runtime"]["resolved_device"], "cpu")
            self.assertEqual(manifest["gpu_runtime"]["resolved_stack"], "none")
            self.assertIn("candidate_evaluation_seconds", manifest["hotspot_timings"])

    def test_explicit_gpu_request_fails_fast_for_cpu_only_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(Exception):
                run_pipeline(_make_config(tmp, jobs="1", device="cuda:1", gpu_stack="torch"))
            manifest = json.loads((Path(tmp) / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "failed")
            self.assertEqual(manifest["stop_reason"], "exception:GpuRuntimeError")


class ZKStringBoundaryTests(unittest.TestCase):
    def test_static_import_boundary_blocks_arithmetic_helpers(self) -> None:
        files = [
            ROOT / "src" / "prime_emergence" / "zk_strings" / "matcher.py",
            ROOT / "src" / "prime_emergence" / "zk_strings" / "enumerator.py",
            ROOT / "src" / "prime_emergence" / "zk_strings" / "discovery.py",
        ]
        banned = ["int_to_digits", "prime_emergence.digits", "HiddenSidecar"]
        for path in files:
            text = path.read_text(encoding="utf-8")
            self.assertTrue(all(token not in text for token in banned), msg=path.name)

    def test_legacy_zk_import_fails_fast(self) -> None:
        with self.assertRaises(ImportError):
            importlib.import_module("prime_emergence.zk")

    def test_readme_documents_string_only_scope_and_safe_parallel_smoke(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("string-only", readme.lower())
        self.assertIn("invalid", readme.lower())
        self.assertIn("--jobs auto", readme)
        self.assertIn("forkserver", readme)
        self.assertIn("--max-wall-seconds 30", readme)
        self.assertIn("removed from the project", readme)
        self.assertIn("run_zk_campaign.py", readme)
        self.assertIn("phase0_summary.csv", readme)
        self.assertNotIn("arithmetic semantics for", readme)

    def test_legacy_entrypoints_are_removed(self) -> None:
        self.assertFalse((ROOT / "scripts" / "run_indecomposability.py").exists())
        self.assertFalse((ROOT / "scripts" / "run_coupling.py").exists())
        self.assertFalse((ROOT / "run_full.sh").exists())
        self.assertFalse((ROOT / "legacy").exists())


if __name__ == "__main__":
    unittest.main()
