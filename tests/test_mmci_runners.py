from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class MMCIRunnerTests(unittest.TestCase):
    def test_run_mmci_smoke_writes_all_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "mmci_run"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "run_mmci.py"),
                    "--population-size",
                    "4",
                    "--cycles",
                    "1",
                    "--seed",
                    "5",
                    "--train-size",
                    "64",
                    "--val-size",
                    "16",
                    "--test-size",
                    "16",
                    "--benchmark-max-n",
                    "32",
                    "--device",
                    "auto",
                    "--gpu-stack",
                    "auto",
                    "--gpu-batch-size",
                    "8",
                    "--jobs",
                    "2",
                    "--throughput-mode",
                    "adaptive",
                    "--max-jobs",
                    "2",
                    "--latent-score-pool-size",
                    "64",
                    "--out-dir",
                    str(out_dir),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertIn(manifest["status"], {"completed", "partial"})
            self.assertIn("gpu_runtime", manifest)
            self.assertIn("parallel_runtime", manifest)
            self.assertIn("runtime_telemetry", manifest)
            self.assertEqual("engineering_soak", manifest["experiment_intent"])
            self.assertIn("transfer_gate_status", manifest)
            self.assertIn("transfer_summary", manifest)
            self.assertIn(manifest["gpu_runtime"]["resolved_device"], {"cpu", "cuda:0", "cuda:1"})
            self.assertEqual(manifest["parallel_runtime"]["jobs_requested"], "2")
            self.assertEqual(manifest["parallel_runtime"]["jobs_effective"], 2)
            self.assertEqual(manifest["parallel_runtime"]["throughput_mode"], "adaptive")
            if manifest["gpu_runtime"]["using_gpu"]:
                self.assertIn(manifest["gpu_runtime"]["selected_device_index"], {0, 1})
            self.assertTrue((out_dir / "cycle_progress.jsonl").exists())
            self.assertTrue((out_dir / "runtime_telemetry.jsonl").exists())
            for name in (
                "world_population.jsonl",
                "world_frontier.jsonl",
                "theory_edits.jsonl",
                "law_candidates.jsonl",
                "law_confirmed.jsonl",
                "internal_scores.csv",
                "external_transfer_scores.csv",
                "mmci_report.txt",
                "run_manifest.json",
            ):
                self.assertTrue((out_dir / name).exists(), msg=name)

    def test_run_mmci_benchmark_smoke_writes_comparison_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "mmci_benchmark"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "run_mmci_benchmark.py"),
                    "--population-size",
                    "4",
                    "--cycles",
                    "1",
                    "--train-size",
                    "64",
                    "--val-size",
                    "16",
                    "--test-size",
                    "16",
                    "--benchmark-max-n",
                    "32",
                    "--device",
                    "auto",
                    "--gpu-stack",
                    "auto",
                    "--jobs",
                    "2",
                    "--throughput-mode",
                    "adaptive",
                    "--max-jobs",
                    "2",
                    "--latent-score-pool-size",
                    "64",
                    "--out-dir",
                    str(out_dir),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            table = out_dir / "benchmark_comparison.csv"
            self.assertTrue(table.exists())
            with table.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(4, len(rows))
            self.assertEqual("zk_strings", rows[0]["system"])
            self.assertEqual("frozen_baseline", rows[0]["selection"])

    def test_bridge_middle_and_cross_benchmark_comparison_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bridge_out = tmp_path / "bridge_run"
            bridge_proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "run_mmci.py"),
                    "--population-size",
                    "4",
                    "--cycles",
                    "1",
                    "--train-size",
                    "64",
                    "--val-size",
                    "16",
                    "--test-size",
                    "16",
                    "--benchmark-digit-corpus",
                    "bridge_recursive",
                    "--benchmark-max-n",
                    "32",
                    "--benchmark-eval-max-n",
                    "48",
                    "--benchmark-focus-mode",
                    "rich_structural",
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
                    "--out-dir",
                    str(bridge_out),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(bridge_proc.returncode, 0, msg=bridge_proc.stderr)

            middle_out = tmp_path / "middle_run"
            middle_proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "run_mmci.py"),
                    "--population-size",
                    "4",
                    "--cycles",
                    "1",
                    "--train-size",
                    "64",
                    "--val-size",
                    "16",
                    "--test-size",
                    "16",
                    "--benchmark-digit-corpus",
                    "channel_list_bridge",
                    "--benchmark-max-n",
                    "32",
                    "--benchmark-eval-max-n",
                    "48",
                    "--benchmark-focus-mode",
                    "rich",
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
                    "--out-dir",
                    str(middle_out),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(middle_proc.returncode, 0, msg=middle_proc.stderr)

            digits_out = tmp_path / "digits_run"
            digits_proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "run_mmci.py"),
                    "--population-size",
                    "4",
                    "--cycles",
                    "1",
                    "--train-size",
                    "64",
                    "--val-size",
                    "16",
                    "--test-size",
                    "16",
                    "--benchmark-digit-corpus",
                    "digits",
                    "--benchmark-max-n",
                    "32",
                    "--benchmark-focus-mode",
                    "rich",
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
                    "--out-dir",
                    str(digits_out),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(digits_proc.returncode, 0, msg=digits_proc.stderr)

            compare_out = tmp_path / "bridge_compare"
            compare_proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "compare_mmci_benchmark_runs.py"),
                    "--bridge-run-dir",
                    str(bridge_out),
                    "--middle-run-dir",
                    str(middle_out),
                    "--digit-run-dir",
                    str(digits_out),
                    "--out-dir",
                    str(compare_out),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(compare_proc.returncode, 0, msg=compare_proc.stderr)
            self.assertTrue((compare_out / "benchmark_bridge_middle_digits_summary.json").exists())
            self.assertTrue((compare_out / "benchmark_bridge_middle_digits_report.txt").exists())

    def test_seed_extraction_and_seeded_run_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            base_out = tmp_path / "base_run"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "run_mmci.py"),
                    "--population-size",
                    "4",
                    "--cycles",
                    "1",
                    "--seed",
                    "7",
                    "--train-size",
                    "64",
                    "--val-size",
                    "16",
                    "--test-size",
                    "16",
                    "--benchmark-max-n",
                    "32",
                    "--device",
                    "cpu",
                    "--gpu-stack",
                    "none",
                    "--jobs",
                    "2",
                    "--throughput-mode",
                    "static",
                    "--out-dir",
                    str(base_out),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            seed_dir = base_out / "seed_package"
            extract_proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "extract_mmci_seed_package.py"),
                    "--run-dir",
                    str(base_out),
                    "--out-dir",
                    str(seed_dir),
                    "--seed-world-limit",
                    "4",
                    "--seed-edit-limit",
                    "16",
                    "--seed-law-limit",
                    "8",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(extract_proc.returncode, 0, msg=extract_proc.stderr)
            for name in ("seed_package.json", "seed_worlds.jsonl", "seed_edits.jsonl", "seed_laws.jsonl"):
                self.assertTrue((seed_dir / name).exists(), msg=name)

            seeded_out = tmp_path / "seeded_run"
            seeded_proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "run_mmci.py"),
                    "--population-size",
                    "4",
                    "--cycles",
                    "1",
                    "--seed",
                    "9",
                    "--train-size",
                    "64",
                    "--val-size",
                    "16",
                    "--test-size",
                    "16",
                    "--benchmark-max-n",
                    "32",
                    "--device",
                    "cpu",
                    "--gpu-stack",
                    "none",
                    "--jobs",
                    "2",
                    "--throughput-mode",
                    "static",
                    "--seed-run-dir",
                    str(base_out),
                    "--seed-package",
                    str(seed_dir / "seed_package.json"),
                    "--seed-world-limit",
                    "4",
                    "--seed-edit-limit",
                    "16",
                    "--seed-law-limit",
                    "8",
                    "--out-dir",
                    str(seeded_out),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(seeded_proc.returncode, 0, msg=seeded_proc.stderr)
            manifest = json.loads((seeded_out / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("seed_summary", manifest)
            self.assertIn("seed_archive_edit_count", manifest["seed_summary"])
            self.assertGreaterEqual(manifest["seed_summary"]["seeded_world_count"], 0)
            self.assertTrue((seeded_out / "mmci_report.txt").exists())

            compare_out = tmp_path / "comparison"
            compare_proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "compare_mmci_seeded_vs_base.py"),
                    "--base-run-dir",
                    str(base_out),
                    "--seeded-run-dir",
                    str(seeded_out),
                    "--out-dir",
                    str(compare_out),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(compare_proc.returncode, 0, msg=compare_proc.stderr)
            self.assertTrue((compare_out / "seeded_vs_base_summary.json").exists())
            self.assertTrue((compare_out / "seeded_vs_base_report.txt").exists())


if __name__ == "__main__":
    unittest.main()
