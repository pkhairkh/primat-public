from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prime_emergence.utils import write_json
from prime_emergence.zk_strings.campaign import (
    CampaignConfig,
    CampaignRunSpec,
    CampaignRunSummary,
    evaluate_acceptance,
    run_campaign,
    select_phase_a_winners,
    summarize_run_dir,
)


def _make_summary(
    *,
    phase: str,
    run_id: str,
    profile: str = "light",
    status: str = "completed",
    budget_hit: bool = False,
    stop_reason: str | None = None,
    max_n: int = 10_000,
    bases: tuple[int, ...] = (10,),
    top10_mean_gain_bits: float = 100.0,
    top10_mean_jaccard: float = 0.1,
    top10_mean_score: float = 0.2,
) -> CampaignRunSummary:
    return CampaignRunSummary(
        phase=phase,
        run_id=run_id,
        profile=profile,
        source_run_id=None,
        used_existing_run=False,
        out_dir=f"/tmp/{run_id}",
        status=status,
        budget_hit=budget_hit,
        stop_reason=stop_reason,
        max_n=max_n,
        bases=bases,
        base_count=len(bases),
        seed=12_345,
        pattern_max_len=2,
        gap_max=1,
        position_max=1,
        max_boolean_depth=1,
        batch_size=128,
        max_candidates=50_000,
        max_wall_seconds=600.0,
        evaluated_candidates=100,
        accepted_candidates=80,
        elapsed_seconds=1.0,
        jobs_requested="auto",
        jobs_effective=14,
        rss_peak_mb=512.0,
        top10_mean_gain_bits=top10_mean_gain_bits,
        top10_mean_jaccard=top10_mean_jaccard,
        top10_mean_score=top10_mean_score,
        prediction_coverage=0.5,
        prediction_accuracy=0.6,
    )


def _write_fake_run_artifacts(
    out_dir: Path,
    *,
    config,
    status: str = "completed",
    budget_hit: bool = False,
    stop_reason: str | None = None,
    gain_base: float = 100.0,
    jaccard: float = 0.1,
    score_base: float = 0.2,
    prediction_accuracy: float = 0.65,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": status,
        "stop_reason": stop_reason,
        "budget_hit": budget_hit,
        "elapsed_seconds": 1.5,
        "evaluated_candidates": 120,
        "accepted_candidates": 90,
        "jobs_requested": config.jobs_requested,
        "jobs_effective": 14,
        "multiprocessing_context": "forkserver",
        "batch_size": config.batch_size,
        "rss_peak_mb": 256.0,
        "max_n": config.max_n,
        "bases": list(config.bases),
        "pattern_max_len": config.pattern_max_len,
        "gap_max": config.gap_max,
        "position_max": config.position_max,
        "max_boolean_depth": config.max_boolean_depth,
        "top_k_concepts": config.top_k_concepts,
        "top_k_statements": config.top_k_statements,
        "seed": config.seed,
        "observed_count": max(1, int(round((config.max_n - 1) * 0.8))),
        "heldout_count": max(1, (config.max_n - 1) - max(1, int(round((config.max_n - 1) * 0.8)))),
        "total_generated_candidates": 200,
        "max_candidates": config.max_candidates,
        "max_wall_seconds": config.max_wall_seconds,
        "max_rss_mb": config.max_rss_mb,
        "checkpoint_every": config.checkpoint_every,
        "corpus_memory_preflight": {"status": "ok", "estimated_peak_mb": 10.0},
        "discovery_stats": {"enumerated": 200, "trivial_filtered": 10, "support_filtered": 20, "semantic_filtered": 5, "archived": 40},
    }
    write_json(out_dir / "run_manifest.json", manifest)

    with (out_dir / "concepts.jsonl").open("w", encoding="utf-8") as handle:
        for rank in range(1, 11):
            payload = {
                "formula": f"(contains 10 {rank})",
                "pretty": f"contains {rank}",
                "compression_gain_bits": gain_base + rank,
                "score": score_base + (rank / 1000.0),
                "rank": rank,
            }
            handle.write(json.dumps(payload) + "\n")

    pd.DataFrame(
        [
            {"formula": f"(contains 10 {rank})", "signature_bin_jaccard": jaccard}
            for rank in range(1, 11)
        ]
    ).to_csv(out_dir / "heldout_stability.csv", index=False)
    pd.DataFrame(
        [
            {"formula": "(contains 10 1)", "validation_base": 2, "n_samples": 10, "accuracy": prediction_accuracy, "log_loss_bits": 0.5},
            {"formula": "(contains 10 2)", "validation_base": 2, "n_samples": 0, "accuracy": "", "log_loss_bits": ""},
        ]
    ).to_csv(out_dir / "heldout_prediction.csv", index=False)
    pd.DataFrame([{"pretty": "contains 1", "prime_fraction": 0.1, "square_fraction": 0.02, "semiprime_fraction": 0.05}]).to_csv(
        out_dir / "alignment_eval.csv", index=False
    )
    pd.DataFrame([{"formula": "(contains 10 1)", "compression_gain_bits": gain_base + 1, "score": score_base + 0.001}]).to_csv(
        out_dir / "compression_gain.csv", index=False
    )
    (out_dir / "statements.jsonl").write_text('{"kind":"predicate","text":"contains 1","rank":1}\n', encoding="utf-8")
    write_json(out_dir / "pattern_clusters.json", {"clusters": []})
    (out_dir / "report.txt").write_text("synthetic run\n", encoding="utf-8")


class CampaignSelectionTests(unittest.TestCase):
    def test_phase_a_selection_prefers_clean_runs_before_partial_fallback(self) -> None:
        rows = [
            _make_summary(phase="phaseA", run_id="clean_low", top10_mean_gain_bits=100.0),
            _make_summary(phase="phaseA", run_id="clean_high", top10_mean_gain_bits=120.0),
            _make_summary(
                phase="phaseA",
                run_id="partial_high",
                status="partial",
                budget_hit=True,
                stop_reason="max_wall_seconds",
                top10_mean_gain_bits=200.0,
            ),
        ]
        winners = select_phase_a_winners(rows)
        self.assertEqual([row.run_id for row in winners], ["clean_high", "clean_low"])

    def test_phase_a_selection_uses_walltime_partial_when_needed(self) -> None:
        rows = [
            _make_summary(phase="phaseA", run_id="clean", top10_mean_gain_bits=100.0),
            _make_summary(
                phase="phaseA",
                run_id="partial_ok",
                status="partial",
                budget_hit=True,
                stop_reason="max_wall_seconds",
                top10_mean_gain_bits=90.0,
            ),
            _make_summary(
                phase="phaseA",
                run_id="failed",
                status="failed",
                stop_reason="exception:RuntimeError",
                top10_mean_gain_bits=500.0,
            ),
        ]
        winners = select_phase_a_winners(rows)
        self.assertEqual([row.run_id for row in winners], ["clean", "partial_ok"])

    def test_evaluate_acceptance_tracks_seed_stability_and_scale_gate(self) -> None:
        phase_summaries = {
            "phase0": [_make_summary(phase="phase0", run_id="validate_default")],
            "phaseA": [
                _make_summary(phase="phaseA", run_id="A1", top10_mean_gain_bits=110.0),
                _make_summary(phase="phaseA", run_id="A2", top10_mean_gain_bits=105.0, bases=(2, 10)),
                _make_summary(phase="phaseA", run_id="A3", top10_mean_gain_bits=90.0),
                _make_summary(phase="phaseA", run_id="A4", top10_mean_gain_bits=89.0),
                _make_summary(phase="phaseA", run_id="A5", top10_mean_gain_bits=88.0),
                _make_summary(phase="phaseA", run_id="A6", top10_mean_gain_bits=87.0),
                _make_summary(phase="phaseA", run_id="A7", top10_mean_gain_bits=86.0),
            ],
            "phaseB": [
                _make_summary(phase="phaseB", run_id="B1", profile="standard", top10_mean_gain_bits=130.0),
            ],
            "phaseC": [
                _make_summary(phase="phaseC", run_id="C1", profile="standard", top10_mean_gain_bits=120.0, top10_mean_jaccard=0.06),
                _make_summary(phase="phaseC", run_id="C2", profile="standard", top10_mean_gain_bits=118.0, top10_mean_jaccard=0.05),
                _make_summary(phase="phaseC", run_id="C3", profile="standard", top10_mean_gain_bits=122.0, top10_mean_jaccard=0.07),
            ],
            "phaseD": [
                _make_summary(phase="phaseD", run_id="D250", profile="standard", max_n=250_000),
            ],
        }
        acceptance = evaluate_acceptance(phase_summaries)
        self.assertTrue(acceptance["phase0_clean"])
        self.assertTrue(acceptance["phaseA_requirement_met"])
        self.assertTrue(acceptance["phaseB_non_light_outranks_phaseA_winners"])
        self.assertTrue(acceptance["phaseC_gain_cv_requirement_met"])
        self.assertTrue(acceptance["phaseC_mean_jaccard_requirement_met"])
        self.assertTrue(acceptance["phaseD_reached_250k_cleanly"])
        self.assertFalse(acceptance["phaseD_reached_500k_cleanly"])


class CampaignArtifactSummaryTests(unittest.TestCase):
    def test_summarize_run_dir_reads_artifact_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = CampaignRunSpec(
                phase="phaseA",
                run_id="A_b10_n10k",
                profile="light",
                max_n=10_000,
                bases=(10,),
                pattern_max_len=2,
                gap_max=1,
                position_max=1,
                max_boolean_depth=1,
                seed=12_345,
                batch_size=128,
                max_candidates=50_000,
                max_wall_seconds=600.0,
                checkpoint_every=250,
            )
            _write_fake_run_artifacts(spec.out_dir(root), config=spec.to_run_config(root), gain_base=50.0, jaccard=0.2, score_base=0.3)
            summary = summarize_run_dir(root_dir=root, spec=spec, used_existing_run=False)
        self.assertEqual(summary.status, "completed")
        self.assertAlmostEqual(summary.top10_mean_gain_bits, 55.5)
        self.assertAlmostEqual(summary.top10_mean_jaccard, 0.2)
        self.assertAlmostEqual(summary.top10_mean_score, 0.3055)
        self.assertAlmostEqual(summary.prediction_coverage, 0.5)
        self.assertAlmostEqual(summary.prediction_accuracy, 0.65)


class CampaignRunnerTests(unittest.TestCase):
    def test_run_campaign_writes_phase_summaries_with_mocked_runs(self) -> None:
        gain_map = {
            "validate_default": 120.0,
            "A_b10_n10k": 80.0,
            "A_b10_n50k": 81.0,
            "A_b10_n100k": 82.0,
            "A_b210_n10k": 100.0,
            "A_b210_n50k": 101.0,
            "A_b210_n100k": 99.0,
            "A_b235710_n10k": 110.0,
            "A_b235710_n50k": 109.0,
            "A_b235710_n100k": 108.0,
        }

        def fake_run_pipeline(config) -> None:
            _write_fake_run_artifacts(
                Path(config.out_dir),
                config=config,
                gain_base=gain_map[Path(config.out_dir).name],
                jaccard=0.1,
                score_base=0.2,
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "campaign"
            with mock.patch("prime_emergence.zk_strings.campaign.run_pipeline", side_effect=fake_run_pipeline):
                result = run_campaign(CampaignConfig(root_dir=root, stop_after="phaseA", force=False))
            self.assertEqual(result.manifest["status"], "partial")
            self.assertEqual(result.manifest["stop_reason"], "stop_after_phaseA")
            self.assertTrue((root / "phase0_summary.csv").exists())
            self.assertTrue((root / "phaseA_summary.csv").exists())
            self.assertTrue((root / "campaign_manifest.json").exists())
            self.assertTrue((root / "campaign_report.txt").exists())
            manifest_text = (root / "campaign_manifest.json").read_text(encoding="utf-8")
            self.assertNotIn("NaN", manifest_text)
            manifest = json.loads(manifest_text)
            self.assertEqual(manifest["selected"]["phaseA_winners"], ["A_b235710_n10k", "A_b235710_n50k"])
            phase_a = pd.read_csv(root / "phaseA_summary.csv")
            self.assertEqual(len(phase_a), 9)


if __name__ == "__main__":
    unittest.main()
