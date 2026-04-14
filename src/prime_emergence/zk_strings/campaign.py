from __future__ import annotations

import argparse
import json
import math
import shutil
import traceback
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import psutil

from prime_emergence.utils import ensure_dir, now_utc_iso, write_json

from .pipeline import RunConfig, run_pipeline
from .runtime import resolve_jobs

_DEFAULT_ROOT_DIR = Path("runs/20260313_zk_campaign")
_TOP_K_CONCEPTS = 40
_TOP_K_STATEMENTS = 80
_MAX_RSS_MB = 65536
_DEFAULT_JOBS = "auto"
_DEFAULT_SCALE_BUDGETS = {
    "light": {"batch_size": 128, "max_candidates": 100_000, "wall_250k": 1800.0, "wall_500k": 2700.0},
    "standard": {"batch_size": 128, "max_candidates": 250_000, "wall_250k": 2400.0, "wall_500k": 3600.0},
    "deep": {"batch_size": 96, "max_candidates": 350_000, "wall_250k": 3000.0, "wall_500k": 4200.0},
}
_SUMMARY_COLUMNS = [
    "phase",
    "run_id",
    "profile",
    "source_run_id",
    "used_existing_run",
    "out_dir",
    "status",
    "budget_hit",
    "stop_reason",
    "max_n",
    "bases",
    "base_count",
    "seed",
    "pattern_max_len",
    "gap_max",
    "position_max",
    "max_boolean_depth",
    "batch_size",
    "max_candidates",
    "max_wall_seconds",
    "evaluated_candidates",
    "accepted_candidates",
    "elapsed_seconds",
    "jobs_requested",
    "jobs_effective",
    "rss_peak_mb",
    "top10_mean_gain_bits",
    "top10_mean_jaccard",
    "top10_mean_score",
    "prediction_coverage",
    "prediction_accuracy",
]


@dataclass(frozen=True)
class CampaignConfig:
    root_dir: Path
    stop_after: str | None
    force: bool
    device: str = "auto"
    gpu_stack: str = "auto"
    gpu_memory_fraction: float | None = None
    gpu_batch_size: int = 64
    profile_hotspots: bool = False


@dataclass(frozen=True)
class CampaignRunSpec:
    phase: str
    run_id: str
    profile: str
    max_n: int
    bases: tuple[int, ...]
    pattern_max_len: int
    gap_max: int
    position_max: int
    max_boolean_depth: int
    seed: int
    batch_size: int
    max_candidates: int
    max_wall_seconds: float
    checkpoint_every: int

    def out_dir(self, root_dir: Path) -> Path:
        return root_dir / self.run_id

    def to_run_config(
        self,
        root_dir: Path,
        *,
        device: str = "auto",
        gpu_stack: str = "auto",
        gpu_memory_fraction: float | None = None,
        gpu_batch_size: int = 64,
        profile_hotspots: bool = False,
    ) -> RunConfig:
        return RunConfig(
            max_n=int(self.max_n),
            bases=tuple(int(base) for base in self.bases),
            pattern_max_len=int(self.pattern_max_len),
            gap_max=int(self.gap_max),
            position_max=int(self.position_max),
            max_boolean_depth=int(self.max_boolean_depth),
            top_k_concepts=_TOP_K_CONCEPTS,
            top_k_statements=_TOP_K_STATEMENTS,
            seed=int(self.seed),
            out_dir=self.out_dir(root_dir),
            jobs_requested=_DEFAULT_JOBS,
            batch_size=int(self.batch_size),
            max_candidates=int(self.max_candidates),
            max_wall_seconds=float(self.max_wall_seconds),
            max_rss_mb=_MAX_RSS_MB,
            checkpoint_every=int(self.checkpoint_every),
            device=device,
            gpu_stack=gpu_stack,
            gpu_memory_fraction=gpu_memory_fraction,
            gpu_batch_size=int(gpu_batch_size),
            profile_hotspots=bool(profile_hotspots),
        )


@dataclass(frozen=True)
class CampaignRunSummary:
    phase: str
    run_id: str
    profile: str
    source_run_id: str | None
    used_existing_run: bool
    out_dir: str
    status: str
    budget_hit: bool
    stop_reason: str | None
    max_n: int
    bases: tuple[int, ...]
    base_count: int
    seed: int
    pattern_max_len: int
    gap_max: int
    position_max: int
    max_boolean_depth: int
    batch_size: int
    max_candidates: int
    max_wall_seconds: float
    evaluated_candidates: int
    accepted_candidates: int
    elapsed_seconds: float
    jobs_requested: str
    jobs_effective: int
    rss_peak_mb: float
    top10_mean_gain_bits: float
    top10_mean_jaccard: float
    top10_mean_score: float
    prediction_coverage: float
    prediction_accuracy: float

    def to_row(self) -> dict[str, object]:
        row = asdict(self)
        row["bases"] = ",".join(str(base) for base in self.bases)
        return row


@dataclass(frozen=True)
class CampaignResult:
    manifest: dict[str, object]
    phase_summaries: dict[str, list[CampaignRunSummary]]


def build_argument_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run the fixed PRIMAT zk_strings experiment campaign")
    ap.add_argument("--root-dir", default=str(_DEFAULT_ROOT_DIR))
    ap.add_argument("--stop-after", choices=["phase0", "phaseA", "phaseB", "phaseC", "phaseD"], default=None)
    ap.add_argument("--force", action="store_true", help="Delete existing run directories before rerunning them")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--gpu-stack", type=str, default="auto")
    ap.add_argument("--gpu-memory-fraction", type=float, default=None)
    ap.add_argument("--gpu-batch-size", type=int, default=64)
    ap.add_argument("--profile-hotspots", action="store_true")
    return ap


def config_from_namespace(args: argparse.Namespace) -> CampaignConfig:
    return CampaignConfig(
        root_dir=Path(args.root_dir),
        stop_after=str(args.stop_after) if args.stop_after else None,
        force=bool(args.force),
        device=str(args.device),
        gpu_stack=str(args.gpu_stack),
        gpu_memory_fraction=float(args.gpu_memory_fraction) if args.gpu_memory_fraction is not None else None,
        gpu_batch_size=int(args.gpu_batch_size),
        profile_hotspots=bool(args.profile_hotspots),
    )


def run_campaign(config: CampaignConfig) -> CampaignResult:
    ensure_dir(config.root_dir)
    phase_summaries: dict[str, list[CampaignRunSummary]] = {}
    started_at = now_utc_iso()
    manifest: dict[str, object] = {
        "campaign": "zk_strings_20260313",
        "started_at": started_at,
        "finished_at": None,
        "status": "running",
        "stop_phase": None,
        "stop_reason": None,
        "root_dir": str(config.root_dir),
        "stop_after": config.stop_after,
        "force": config.force,
        "gpu_request": {
            "device": config.device,
            "gpu_stack": config.gpu_stack,
            "gpu_memory_fraction": config.gpu_memory_fraction,
            "gpu_batch_size": int(config.gpu_batch_size),
            "profile_hotspots": bool(config.profile_hotspots),
        },
        "machine": _machine_info(),
        "phase_outputs": {},
        "selected": {},
        "acceptance": {},
    }
    _write_campaign_plan(config.root_dir)
    _write_campaign_manifest(config.root_dir, manifest)

    try:
        phase0_spec = _build_phase0_spec()
        phase0_rows = [_run_or_load_spec(phase0_spec, config)]
        phase_summaries["phase0"] = phase0_rows
        _write_phase_summary(config.root_dir, "phase0", phase0_rows)
        manifest["phase_outputs"]["phase0"] = [row.run_id for row in phase0_rows]
        _write_campaign_manifest(config.root_dir, manifest)
        if config.stop_after == "phase0":
            return _finalize_campaign(
                config=config,
                manifest=manifest,
                phase_summaries=phase_summaries,
                status="partial",
                stop_phase="phase0",
                stop_reason="stop_after_phase0",
            )
        if not _phase0_passed(phase0_rows[0]):
            return _finalize_campaign(
                config=config,
                manifest=manifest,
                phase_summaries=phase_summaries,
                status="failed",
                stop_phase="phase0",
                stop_reason="phase0_validation_failed",
            )

        phase_a_specs = _build_phase_a_specs()
        phase_a_rows = [_run_or_load_spec(spec, config) for spec in phase_a_specs]
        phase_summaries["phaseA"] = phase_a_rows
        _write_phase_summary(config.root_dir, "phaseA", phase_a_rows)
        manifest["phase_outputs"]["phaseA"] = [row.run_id for row in phase_a_rows]
        phase_a_winners = select_phase_a_winners(phase_a_rows)
        manifest["selected"]["phaseA_winners"] = [row.run_id for row in phase_a_winners]
        _write_campaign_manifest(config.root_dir, manifest)
        if config.stop_after == "phaseA":
            return _finalize_campaign(
                config=config,
                manifest=manifest,
                phase_summaries=phase_summaries,
                status="partial",
                stop_phase="phaseA",
                stop_reason="stop_after_phaseA",
            )
        if sum(1 for row in phase_a_rows if row.status == "failed") > 2:
            return _finalize_campaign(
                config=config,
                manifest=manifest,
                phase_summaries=phase_summaries,
                status="failed",
                stop_phase="phaseA",
                stop_reason="phaseA_failed_runs_exceeded_limit",
            )
        if len(phase_a_winners) < 2:
            return _finalize_campaign(
                config=config,
                manifest=manifest,
                phase_summaries=phase_summaries,
                status="failed",
                stop_phase="phaseA",
                stop_reason="phaseA_insufficient_eligible_winners",
            )

        phase_b_specs = _build_phase_b_specs(phase_a_winners)
        phase_b_rows = [_run_or_load_spec(spec, config) for spec in phase_b_specs]
        phase_summaries["phaseB"] = phase_b_rows
        _write_phase_summary(config.root_dir, "phaseB", phase_b_rows)
        manifest["phase_outputs"]["phaseB"] = [row.run_id for row in phase_b_rows]
        best_union = select_best_run(list(phase_a_winners) + phase_b_rows)
        manifest["selected"]["phaseB_best_union_run"] = best_union.run_id if best_union else None
        _write_campaign_manifest(config.root_dir, manifest)
        if config.stop_after == "phaseB":
            return _finalize_campaign(
                config=config,
                manifest=manifest,
                phase_summaries=phase_summaries,
                status="partial",
                stop_phase="phaseB",
                stop_reason="stop_after_phaseB",
            )
        if best_union is None:
            return _finalize_campaign(
                config=config,
                manifest=manifest,
                phase_summaries=phase_summaries,
                status="failed",
                stop_phase="phaseB",
                stop_reason="phaseB_no_rankable_config",
            )

        phase_c_rows = _build_phase_c_rows(best_union, config)
        phase_summaries["phaseC"] = phase_c_rows
        _write_phase_summary(config.root_dir, "phaseC", phase_c_rows)
        manifest["phase_outputs"]["phaseC"] = [row.run_id for row in phase_c_rows]
        manifest["selected"]["phaseC_best_config"] = best_union.run_id
        _write_campaign_manifest(config.root_dir, manifest)
        if config.stop_after == "phaseC":
            return _finalize_campaign(
                config=config,
                manifest=manifest,
                phase_summaries=phase_summaries,
                status="partial",
                stop_phase="phaseC",
                stop_reason="stop_after_phaseC",
            )

        phase_d_rows = _run_phase_d(best_union, config)
        phase_summaries["phaseD"] = phase_d_rows
        _write_phase_summary(config.root_dir, "phaseD", phase_d_rows)
        manifest["phase_outputs"]["phaseD"] = [row.run_id for row in phase_d_rows]
        _write_campaign_manifest(config.root_dir, manifest)
        if config.stop_after == "phaseD":
            return _finalize_campaign(
                config=config,
                manifest=manifest,
                phase_summaries=phase_summaries,
                status="partial",
                stop_phase="phaseD",
                stop_reason="stop_after_phaseD",
            )

        return _finalize_campaign(
            config=config,
            manifest=manifest,
            phase_summaries=phase_summaries,
            status="completed",
            stop_phase="phaseD",
            stop_reason=None,
        )
    except Exception as exc:
        manifest["failure_traceback"] = traceback.format_exc()
        return _finalize_campaign(
            config=config,
            manifest=manifest,
            phase_summaries=phase_summaries,
            status="failed",
            stop_phase=str(manifest.get("stop_phase") or "campaign"),
            stop_reason=f"exception:{type(exc).__name__}",
        )


def select_phase_a_winners(rows: Sequence[CampaignRunSummary]) -> list[CampaignRunSummary]:
    clean = [row for row in rows if row.status == "completed" and not row.budget_hit]
    if len(clean) >= 2:
        return sorted(clean, key=_summary_rank_key)[:2]
    fallback = clean + [row for row in rows if row.status == "partial" and row.stop_reason == "max_wall_seconds"]
    return sorted(fallback, key=_summary_rank_key)[:2]


def select_best_run(rows: Sequence[CampaignRunSummary]) -> CampaignRunSummary | None:
    rankable = [row for row in rows if _is_rankable(row)]
    if not rankable:
        return None
    return sorted(rankable, key=_summary_rank_key)[0]


def evaluate_acceptance(phase_summaries: dict[str, Sequence[CampaignRunSummary]]) -> dict[str, object]:
    phase0 = list(phase_summaries.get("phase0", []))
    phase_a = list(phase_summaries.get("phaseA", []))
    phase_b = list(phase_summaries.get("phaseB", []))
    phase_c = list(phase_summaries.get("phaseC", []))
    phase_d = list(phase_summaries.get("phaseD", []))
    phase_a_winners = select_phase_a_winners(phase_a)
    best_phase_b = select_best_run(phase_b)
    non_light_outranks = False
    if best_phase_b is not None and len(phase_a_winners) == 2:
        non_light_outranks = all(_summary_rank_key(best_phase_b) < _summary_rank_key(winner) for winner in phase_a_winners)
    phase_c_gain_values = [row.top10_mean_gain_bits for row in phase_c if _finite(row.top10_mean_gain_bits)]
    phase_c_jaccard_values = [row.top10_mean_jaccard for row in phase_c if _finite(row.top10_mean_jaccard)]
    gain_cv = _coefficient_of_variation(phase_c_gain_values)
    jaccard_mean = _mean(phase_c_jaccard_values)
    scale_250k = next((row for row in phase_d if row.max_n == 250_000), None)
    scale_500k = next((row for row in phase_d if row.max_n == 500_000), None)
    return {
        "phase0_clean": bool(phase0 and phase0[0].status == "completed" and not phase0[0].budget_hit),
        "phaseA_clean_runs": int(sum(1 for row in phase_a if row.status == "completed" and not row.budget_hit)),
        "phaseA_requirement_met": int(sum(1 for row in phase_a if row.status == "completed" and not row.budget_hit)) >= 7,
        "phaseB_non_light_outranks_phaseA_winners": bool(non_light_outranks),
        "phaseC_gain_cv": gain_cv,
        "phaseC_gain_cv_requirement_met": bool(_finite(gain_cv) and gain_cv <= 0.10),
        "phaseC_mean_jaccard": jaccard_mean,
        "phaseC_mean_jaccard_requirement_met": bool(_finite(jaccard_mean) and jaccard_mean >= 0.05),
        "phaseD_reached_250k_cleanly": bool(scale_250k is not None and scale_250k.status == "completed" and not scale_250k.budget_hit),
        "phaseD_reached_500k_cleanly": bool(scale_500k is not None and scale_500k.status == "completed" and not scale_500k.budget_hit),
    }


def summarize_run_dir(
    *,
    root_dir: Path,
    spec: CampaignRunSpec,
    used_existing_run: bool,
    source_run_id: str | None = None,
) -> CampaignRunSummary:
    out_dir = spec.out_dir(root_dir)
    manifest_path = out_dir / "run_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing run manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    concepts = _read_jsonl_frame(out_dir / "concepts.jsonl")
    stability = _read_csv_frame(out_dir / "heldout_stability.csv")
    prediction = _read_csv_frame(out_dir / "heldout_prediction.csv")
    top10 = pd.DataFrame()
    if not concepts.empty:
        concepts = concepts.sort_values(by="rank" if "rank" in concepts.columns else concepts.index.name or concepts.columns[0])
        top10 = concepts.head(10).copy()
    merged = pd.DataFrame()
    if not top10.empty and not stability.empty and "formula" in stability.columns:
        merged = top10.merge(stability[["formula", "signature_bin_jaccard"]], on="formula", how="left")
    usable_prediction = pd.DataFrame()
    if not prediction.empty and "n_samples" in prediction.columns:
        n_samples = pd.to_numeric(prediction["n_samples"], errors="coerce")
        usable_prediction = prediction[n_samples.fillna(0) > 0].copy()

    bases = tuple(int(base) for base in manifest.get("bases", list(spec.bases)))
    return CampaignRunSummary(
        phase=spec.phase,
        run_id=spec.run_id,
        profile=spec.profile,
        source_run_id=source_run_id,
        used_existing_run=bool(used_existing_run),
        out_dir=str(out_dir),
        status=str(manifest.get("status", "failed")),
        budget_hit=bool(manifest.get("budget_hit", False)),
        stop_reason=str(manifest["stop_reason"]) if manifest.get("stop_reason") is not None else None,
        max_n=int(manifest.get("max_n", spec.max_n)),
        bases=bases,
        base_count=len(bases),
        seed=int(manifest.get("seed", spec.seed)),
        pattern_max_len=int(manifest.get("pattern_max_len", spec.pattern_max_len)),
        gap_max=int(manifest.get("gap_max", spec.gap_max)),
        position_max=int(manifest.get("position_max", spec.position_max)),
        max_boolean_depth=int(manifest.get("max_boolean_depth", spec.max_boolean_depth)),
        batch_size=int(manifest.get("batch_size", spec.batch_size)),
        max_candidates=int(manifest.get("max_candidates", spec.max_candidates)),
        max_wall_seconds=float(manifest.get("max_wall_seconds", spec.max_wall_seconds)),
        evaluated_candidates=int(manifest.get("evaluated_candidates", 0)),
        accepted_candidates=int(manifest.get("accepted_candidates", 0)),
        elapsed_seconds=float(manifest.get("elapsed_seconds", 0.0)),
        jobs_requested=str(manifest.get("jobs_requested", _DEFAULT_JOBS)),
        jobs_effective=int(manifest.get("jobs_effective", 0)),
        rss_peak_mb=float(manifest.get("rss_peak_mb", 0.0)),
        top10_mean_gain_bits=_mean(top10["compression_gain_bits"].tolist()) if "compression_gain_bits" in top10.columns else math.nan,
        top10_mean_jaccard=_mean(merged["signature_bin_jaccard"].tolist()) if "signature_bin_jaccard" in merged.columns else math.nan,
        top10_mean_score=_mean(top10["score"].tolist()) if "score" in top10.columns else math.nan,
        prediction_coverage=(float(len(usable_prediction)) / float(len(prediction))) if len(prediction) > 0 else 0.0,
        prediction_accuracy=_mean(usable_prediction["accuracy"].tolist()) if "accuracy" in usable_prediction.columns else math.nan,
    )


def _build_phase0_spec() -> CampaignRunSpec:
    return CampaignRunSpec(
        phase="phase0",
        run_id="validate_default",
        profile="standard",
        max_n=5_000,
        bases=(2, 3, 5, 7, 10),
        pattern_max_len=3,
        gap_max=2,
        position_max=3,
        max_boolean_depth=2,
        seed=12_345,
        batch_size=128,
        max_candidates=250_000,
        max_wall_seconds=900.0,
        checkpoint_every=250,
    )


def _build_phase_a_specs() -> list[CampaignRunSpec]:
    rows = [
        ("A_b10_n10k", 10_000, (10,)),
        ("A_b10_n50k", 50_000, (10,)),
        ("A_b10_n100k", 100_000, (10,)),
        ("A_b210_n10k", 10_000, (2, 10)),
        ("A_b210_n50k", 50_000, (2, 10)),
        ("A_b210_n100k", 100_000, (2, 10)),
        ("A_b235710_n10k", 10_000, (2, 3, 5, 7, 10)),
        ("A_b235710_n50k", 50_000, (2, 3, 5, 7, 10)),
        ("A_b235710_n100k", 100_000, (2, 3, 5, 7, 10)),
    ]
    return [
        CampaignRunSpec(
            phase="phaseA",
            run_id=run_id,
            profile="light",
            max_n=max_n,
            bases=bases,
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
        for run_id, max_n, bases in rows
    ]


def _build_phase_b_specs(winners: Sequence[CampaignRunSummary]) -> list[CampaignRunSpec]:
    specs: list[CampaignRunSpec] = []
    for winner in winners:
        base_tag = _base_tag(winner.bases)
        n_tag = _n_tag(winner.max_n)
        specs.append(
            CampaignRunSpec(
                phase="phaseB",
                run_id=f"B_{base_tag}_{n_tag}_standard",
                profile="standard",
                max_n=winner.max_n,
                bases=winner.bases,
                pattern_max_len=3,
                gap_max=2,
                position_max=3,
                max_boolean_depth=2,
                seed=12_345,
                batch_size=128,
                max_candidates=250_000,
                max_wall_seconds=1800.0,
                checkpoint_every=500,
            )
        )
        specs.append(
            CampaignRunSpec(
                phase="phaseB",
                run_id=f"B_{base_tag}_{n_tag}_deep",
                profile="deep",
                max_n=winner.max_n,
                bases=winner.bases,
                pattern_max_len=4,
                gap_max=2,
                position_max=3,
                max_boolean_depth=2,
                seed=12_345,
                batch_size=96,
                max_candidates=350_000,
                max_wall_seconds=2400.0,
                checkpoint_every=500,
            )
        )
    return specs


def _build_phase_c_rows(best_union: CampaignRunSummary, config: CampaignConfig) -> list[CampaignRunSummary]:
    rows = [
        replace(
            best_union,
            phase="phaseC",
            source_run_id=best_union.run_id,
            used_existing_run=True,
        )
    ]
    for seed in (20_260_313, 424_242):
        spec = CampaignRunSpec(
            phase="phaseC",
            run_id=f"C_{_base_tag(best_union.bases)}_{_n_tag(best_union.max_n)}_{best_union.profile}_seed{seed}",
            profile=best_union.profile,
            max_n=best_union.max_n,
            bases=best_union.bases,
            pattern_max_len=best_union.pattern_max_len,
            gap_max=best_union.gap_max,
            position_max=best_union.position_max,
            max_boolean_depth=best_union.max_boolean_depth,
            seed=seed,
            batch_size=best_union.batch_size,
            max_candidates=best_union.max_candidates,
            max_wall_seconds=best_union.max_wall_seconds,
            checkpoint_every=500,
        )
        rows.append(_run_or_load_spec(spec, config))
    return rows


def _run_phase_d(best_union: CampaignRunSummary, config: CampaignConfig) -> list[CampaignRunSummary]:
    profile = best_union.profile if best_union.profile in _DEFAULT_SCALE_BUDGETS else "light"
    budgets = _DEFAULT_SCALE_BUDGETS[profile]
    specs = [
        CampaignRunSpec(
            phase="phaseD",
            run_id=f"D_{_base_tag(best_union.bases)}_{profile}_n250k",
            profile=profile,
            max_n=250_000,
            bases=best_union.bases,
            pattern_max_len=best_union.pattern_max_len,
            gap_max=best_union.gap_max,
            position_max=best_union.position_max,
            max_boolean_depth=best_union.max_boolean_depth,
            seed=12_345,
            batch_size=int(budgets["batch_size"]),
            max_candidates=int(budgets["max_candidates"]),
            max_wall_seconds=float(budgets["wall_250k"]),
            checkpoint_every=500,
        )
    ]
    rows = [_run_or_load_spec(specs[0], config)]
    if rows[0].status == "completed" and not rows[0].budget_hit:
        specs.append(
            CampaignRunSpec(
                phase="phaseD",
                run_id=f"D_{_base_tag(best_union.bases)}_{profile}_n500k",
                profile=profile,
                max_n=500_000,
                bases=best_union.bases,
                pattern_max_len=best_union.pattern_max_len,
                gap_max=best_union.gap_max,
                position_max=best_union.position_max,
                max_boolean_depth=best_union.max_boolean_depth,
                seed=12_345,
                batch_size=int(budgets["batch_size"]),
                max_candidates=int(budgets["max_candidates"]),
                max_wall_seconds=float(budgets["wall_500k"]),
                checkpoint_every=500,
            )
        )
        rows.append(_run_or_load_spec(specs[1], config))
    return rows


def _run_or_load_spec(spec: CampaignRunSpec, config: CampaignConfig) -> CampaignRunSummary:
    out_dir = spec.out_dir(config.root_dir)
    manifest_path = out_dir / "run_manifest.json"
    if config.force and out_dir.exists():
        shutil.rmtree(out_dir)
    if manifest_path.exists() and not config.force:
        return summarize_run_dir(root_dir=config.root_dir, spec=spec, used_existing_run=True)
    try:
        run_pipeline(
            spec.to_run_config(
                config.root_dir,
                device=config.device,
                gpu_stack=config.gpu_stack,
                gpu_memory_fraction=config.gpu_memory_fraction,
                gpu_batch_size=config.gpu_batch_size,
                profile_hotspots=config.profile_hotspots,
            )
        )
    except Exception:
        if not manifest_path.exists():
            raise
    return summarize_run_dir(root_dir=config.root_dir, spec=spec, used_existing_run=False)


def _write_phase_summary(root_dir: Path, phase: str, rows: Sequence[CampaignRunSummary]) -> None:
    table = pd.DataFrame([row.to_row() for row in rows], columns=_SUMMARY_COLUMNS)
    table.to_csv(root_dir / f"{phase}_summary.csv", index=False)


def _write_campaign_plan(root_dir: Path) -> None:
    payload = {
        "root_dir": str(root_dir),
        "phase0": [asdict(_build_phase0_spec())],
        "phaseA": [asdict(spec) for spec in _build_phase_a_specs()],
        "selection_rules": {
            "phaseA": "completed && !budget_hit; fallback to partial with stop_reason=max_wall_seconds if fewer than 2",
            "ranking": [
                "top10_mean_gain_bits desc",
                "top10_mean_jaccard desc",
                "top10_mean_score desc",
                "max_n asc",
                "base_count asc",
            ],
            "phaseC": "reuse seed=12345 winner, add seeds 20260313 and 424242",
            "phaseD": "run 250k first, run 500k only if 250k completed cleanly",
        },
    }
    write_json(root_dir / "campaign_plan.json", payload)


def _write_campaign_manifest(root_dir: Path, manifest: dict[str, object]) -> None:
    write_json(root_dir / "campaign_manifest.json", _json_safe(manifest))


def _finalize_campaign(
    *,
    config: CampaignConfig,
    manifest: dict[str, object],
    phase_summaries: dict[str, list[CampaignRunSummary]],
    status: str,
    stop_phase: str,
    stop_reason: str | None,
) -> CampaignResult:
    manifest["status"] = status
    manifest["stop_phase"] = stop_phase
    manifest["stop_reason"] = stop_reason
    manifest["finished_at"] = now_utc_iso()
    manifest["acceptance"] = evaluate_acceptance(phase_summaries)
    _write_campaign_manifest(config.root_dir, manifest)
    _write_campaign_report(config.root_dir, manifest, phase_summaries)
    return CampaignResult(manifest=manifest, phase_summaries=phase_summaries)


def _write_campaign_report(
    root_dir: Path,
    manifest: dict[str, object],
    phase_summaries: dict[str, Sequence[CampaignRunSummary]],
) -> None:
    acceptance = manifest.get("acceptance", {})
    lines = [
        "PRIMAT zk_strings experiment campaign",
        "",
        f"status: {manifest.get('status')}",
        f"stop_phase: {manifest.get('stop_phase')}",
        f"stop_reason: {manifest.get('stop_reason')}",
        f"started_at: {manifest.get('started_at')}",
        f"finished_at: {manifest.get('finished_at')}",
        f"root_dir: {manifest.get('root_dir')}",
        f"requested_device: {manifest.get('gpu_request', {}).get('device')}",
        f"requested_gpu_stack: {manifest.get('gpu_request', {}).get('gpu_stack')}",
        "",
        "Machine:",
        f"- physical_cores={manifest['machine']['physical_cores']}",
        f"- logical_cores={manifest['machine']['logical_cores']}",
        f"- total_ram_gb={manifest['machine']['total_ram_gb']:.2f}",
        f"- auto_jobs={manifest['machine']['auto_jobs']}",
        "",
        "Selections:",
        f"- phaseA_winners={', '.join(manifest.get('selected', {}).get('phaseA_winners', [])) or 'none'}",
        f"- best_union_run={manifest.get('selected', {}).get('phaseB_best_union_run')}",
        f"- phaseC_best_config={manifest.get('selected', {}).get('phaseC_best_config')}",
        "",
        "Acceptance:",
    ]
    for key, value in acceptance.items():
        lines.append(f"- {key}={value}")
    for phase in ("phase0", "phaseA", "phaseB", "phaseC", "phaseD"):
        rows = list(phase_summaries.get(phase, []))
        if not rows:
            continue
        lines.extend(["", f"{phase} summary:"])
        for row in rows:
            lines.append(
                f"- {row.run_id}: status={row.status} budget_hit={row.budget_hit} "
                f"gain={_fmt(row.top10_mean_gain_bits)} jaccard={_fmt(row.top10_mean_jaccard)} "
                f"score={_fmt(row.top10_mean_score)}"
            )
    (root_dir / "campaign_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _summary_rank_key(row: CampaignRunSummary) -> tuple[tuple[int, float], tuple[int, float], tuple[int, float], int, int, str]:
    return (
        _descending_metric_key(row.top10_mean_gain_bits),
        _descending_metric_key(row.top10_mean_jaccard),
        _descending_metric_key(row.top10_mean_score),
        int(row.max_n),
        int(row.base_count),
        row.run_id,
    )


def _descending_metric_key(value: float) -> tuple[int, float]:
    if not _finite(value):
        return (1, 0.0)
    return (0, -float(value))


def _phase0_passed(row: CampaignRunSummary) -> bool:
    return row.status == "completed" and not row.budget_hit


def _is_rankable(row: CampaignRunSummary) -> bool:
    if row.status == "completed" and not row.budget_hit:
        return True
    return row.status == "partial" and row.stop_reason == "max_wall_seconds"


def _read_jsonl_frame(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def _read_csv_frame(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def _machine_info() -> dict[str, object]:
    vm = psutil.virtual_memory()
    return {
        "physical_cores": int(psutil.cpu_count(logical=False) or 1),
        "logical_cores": int(psutil.cpu_count(logical=True) or 1),
        "total_ram_gb": float(vm.total) / float(1024**3),
        "auto_jobs": int(resolve_jobs(_DEFAULT_JOBS)),
    }


def _mean(values: Iterable[object]) -> float:
    cleaned = [float(value) for value in values if _finite(value)]
    if not cleaned:
        return math.nan
    return float(sum(cleaned) / len(cleaned))


def _coefficient_of_variation(values: Sequence[float]) -> float:
    if not values:
        return math.nan
    mean_value = _mean(values)
    if not _finite(mean_value):
        return math.nan
    centered = [(float(value) - mean_value) ** 2 for value in values]
    std = math.sqrt(sum(centered) / len(centered))
    if abs(mean_value) < 1e-12:
        return 0.0 if std < 1e-12 else math.inf
    return float(std / abs(mean_value))


def _finite(value: object) -> bool:
    if value is None:
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(numeric)


def _base_tag(bases: Sequence[int]) -> str:
    return "b" + "".join(str(int(base)) for base in bases)


def _n_tag(max_n: int) -> str:
    if max_n % 1000 == 0:
        return f"n{max_n // 1000}k"
    return f"n{max_n}"


def _fmt(value: float) -> str:
    return "nan" if not _finite(value) else f"{float(value):.4f}"


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
