#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

try:
    from scripts._path_setup import *  # type: ignore  # noqa: F401,F403
except ModuleNotFoundError:  # pragma: no cover
    from _path_setup import *  # type: ignore  # noqa: F401,F403

from prime_emergence.mmci.edits import AddMacro, AddRule, anonymize_edit
from prime_emergence.mmci.terms import iter_terms, node_count, parse


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Extract a seed package from a completed MMCI run directory")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--seed-world-limit", type=int, default=12)
    ap.add_argument("--seed-edit-limit", type=int, default=256)
    ap.add_argument("--seed-law-limit", type=int, default=128)
    return ap


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=False) + "\n")


def _transfer_index(run_dir: Path) -> tuple[dict[str, list[dict[str, str]]], dict[str, object]]:
    path = run_dir / "external_transfer_scores.csv"
    rows = list(csv.DictReader(path.open("r", encoding="utf-8", newline=""))) if path.exists() else []
    by_source: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        key = str(row.get("source_edit_id") or "")
        by_source.setdefault(key, []).append(row)
    return by_source, {"row_count": len(rows)}


def _screen_fraction(rows: list[dict[str, str]]) -> float:
    if not rows:
        return 1.0
    screened = sum(1 for row in rows if str(row.get("screened_out", "")).lower() == "true")
    return float(screened) / float(len(rows))


def _transfer_metrics(rows: list[dict[str, str]]) -> dict[str, object]:
    positive_val_gain = max((float(item.get("benchmark_val_gain") or 0.0) for item in rows), default=0.0)
    best_support = max((float(item.get("support_score") or 0.0) for item in rows), default=0.0)
    best_match = max((float(item.get("structural_match_score") or 0.0) for item in rows), default=0.0)
    best_translation_bits = min(
        (
            float(item.get("translation_bits") or 0.0)
            for item in rows
            if str(item.get("screened_out") or "").lower() != "true"
        ),
        default=0.0,
    )
    schema_counts = Counter(item.get("schema_class") or "" for item in rows)
    dominant_schema = schema_counts.most_common(1)[0][0] if schema_counts else ""
    has_structural_candidate = any(
        (item.get("schema_class") or "") != ""
        and float(item.get("support_score") or 0.0) > 0.0
        and float(item.get("structural_match_score") or 0.0) > 0.0
        for item in rows
    )
    collapse_dominated = bool(rows) and all(
        item.get("screen_reason") in {"constructor_to_constant", "constructor_to_variable"}
        for item in rows
    )
    zero_signal = (
        (dominant_schema == "")
        and best_support <= 0.0
        and best_match <= 0.0
        and positive_val_gain <= 0.0
    )
    return {
        "positive_val_gain": positive_val_gain,
        "best_support_score": best_support,
        "best_structural_match_score": best_match,
        "best_translation_bits": best_translation_bits,
        "dominant_schema_class": dominant_schema,
        "has_structural_candidate": has_structural_candidate,
        "collapse_dominated": collapse_dominated,
        "zero_signal": zero_signal,
    }


def _edit_from_row(row: dict[str, object]) -> AddRule | AddMacro | None:
    payload = row.get("edit")
    if not isinstance(payload, dict):
        return None
    kind = str(payload.get("kind") or "")
    edit_id = str(payload.get("edit_id") or "")
    if kind == "AddRule":
        lhs = payload.get("lhs")
        rhs = payload.get("rhs")
        if isinstance(lhs, str) and isinstance(rhs, str):
            return AddRule(edit_id=edit_id, lhs=parse(lhs), rhs=parse(rhs))
        return None
    if kind == "AddMacro":
        symbol = payload.get("symbol")
        pattern = payload.get("pattern")
        if isinstance(symbol, str) and isinstance(pattern, str):
            return AddMacro(edit_id=edit_id, symbol=symbol, pattern=parse(pattern))
        return None
    return None


def _schema_fallback_metrics(row: dict[str, object]) -> dict[str, object]:
    edit = _edit_from_row(row)
    if edit is None:
        return {
            "fallback_schema_class": "",
            "fallback_transferability_prior": 0.0,
            "fallback_structural_candidate": False,
        }
    signature: dict[str, int] = {}
    nodes = [edit.lhs, edit.rhs] if isinstance(edit, AddRule) else [edit.pattern]
    for node in nodes:
        for term in iter_terms(node):
            signature.setdefault(term.symbol, len(term.args))
    schema = anonymize_edit(edit, signature)
    has_structure = schema.transferability_class in {
        "recursive_root_preserving_rule",
        "root_preserving_rule",
        "recursive_macro",
        "macro_pattern",
    } and max(node_count(node) for node in nodes) >= 3
    return {
        "fallback_schema_class": schema.transferability_class,
        "fallback_transferability_prior": float(schema.transferability_prior),
        "fallback_structural_candidate": has_structure,
    }


def extract_seed_package(
    run_dir: Path,
    *,
    out_dir: Path | None,
    seed_world_limit: int,
    seed_edit_limit: int,
    seed_law_limit: int,
) -> dict[str, object]:
    out_dir = out_dir or (run_dir / "seed_package")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    population = _read_jsonl(run_dir / "world_population.jsonl")
    frontier = _read_jsonl(run_dir / "world_frontier.jsonl")
    theory_edits = _read_jsonl(run_dir / "theory_edits.jsonl")
    laws = _read_jsonl(run_dir / "law_confirmed.jsonl")
    transfer_by_source, transfer_meta = _transfer_index(run_dir)

    active_population = [row for row in population if bool(row.get("active"))]
    frontier_ids = {str(row.get("instance_id")) for row in frontier}
    post_filtered_ids = {str(row.get("instance_id")) for row in frontier if bool(row.get("post_filtered"))}

    edits_by_instance: dict[str, list[dict[str, object]]] = {}
    for row in theory_edits:
        edits_by_instance.setdefault(str(row.get("instance_id") or ""), []).append(row)

    def world_rank(row: dict[str, object]) -> tuple[float, float, float, float, str]:
        instance_id = str(row.get("instance_id") or "")
        attached = edits_by_instance.get(instance_id, [])
        priors = [float(edit.get("transferability_prior") or 0.0) for edit in attached]
        source_rows = []
        for edit in attached:
            edit_id = str((edit.get("edit") or {}).get("edit_id") or "")
            source_rows.extend(transfer_by_source.get(edit_id, []))
        return (
            float(row.get("internal_validation_gain") or 0.0),
            -(float(row.get("replay_cv") or 1.0)),
            -(float(row.get("theory_bits") or 0.0)),
            (sum(priors) / float(max(1, len(priors)))) - _screen_fraction(source_rows),
            instance_id,
        )

    ranked_worlds = sorted(active_population, key=world_rank, reverse=True)
    selected_worlds: list[dict[str, object]] = []
    seen_worlds: set[str] = set()
    for row in ranked_worlds:
        instance_id = str(row.get("instance_id") or "")
        if instance_id in seen_worlds:
            continue
        if len(selected_worlds) >= seed_world_limit and instance_id not in frontier_ids and instance_id not in post_filtered_ids:
            continue
        selected_worlds.append(row)
        seen_worlds.add(instance_id)
    selected_worlds.sort(key=lambda row: str(row.get("instance_id") or ""))

    selected_ids = {str(row.get("instance_id") or "") for row in selected_worlds}
    candidate_edits = [row for row in theory_edits if str(row.get("instance_id") or "") in selected_ids and str(row.get("status") or "") == "active"]

    def edit_rank(row: dict[str, object]) -> tuple[float, float, float, float, float, str]:
        edit = row.get("edit") or {}
        edit_id = str(edit.get("edit_id") or "")
        transfer_rows = transfer_by_source.get(edit_id, [])
        metrics = _transfer_metrics(transfer_rows)
        fallback = _schema_fallback_metrics(row)
        return (
            float(metrics["positive_val_gain"]),
            max(float(metrics["best_structural_match_score"]), 1.0 if fallback["fallback_structural_candidate"] else 0.0),
            max(float(metrics["best_support_score"]), 1.0 if fallback["fallback_structural_candidate"] else 0.0),
            -float(metrics["best_translation_bits"]),
            max(float(row.get("transferability_prior") or 0.0), float(fallback["fallback_transferability_prior"])),
            edit_id,
        )

    structural_candidates: list[dict[str, object]] = []
    archive_candidates: list[dict[str, object]] = []
    zero_signal_edits_excluded = 0
    for row in candidate_edits:
        edit = row.get("edit") or {}
        edit_id = str(edit.get("edit_id") or "")
        transfer_rows = transfer_by_source.get(edit_id, [])
        metrics = _transfer_metrics(transfer_rows)
        fallback = _schema_fallback_metrics(row)
        if bool(metrics["collapse_dominated"]):
            continue
        if bool(metrics["zero_signal"]) and not bool(fallback["fallback_structural_candidate"]):
            zero_signal_edits_excluded += 1
            continue
        enriched = dict(row)
        enriched["best_support_score"] = float(metrics["best_support_score"])
        enriched["best_structural_match_score"] = float(metrics["best_structural_match_score"])
        enriched["best_translation_bits"] = float(metrics["best_translation_bits"])
        enriched["has_structural_candidate"] = bool(metrics["has_structural_candidate"] or fallback["fallback_structural_candidate"])
        enriched["schema_class"] = str(metrics["dominant_schema_class"] or fallback["fallback_schema_class"])
        enriched["transferability_prior"] = max(
            float(enriched.get("transferability_prior") or 0.0),
            float(fallback["fallback_transferability_prior"]),
        )
        archive_candidates.append(enriched)
        if bool(metrics["has_structural_candidate"]):
            structural_candidates.append(enriched)
        elif bool(fallback["fallback_structural_candidate"]):
            structural_candidates.append(enriched)

    if not structural_candidates:
        for row in theory_edits:
            if str(row.get("status") or "") != "active":
                continue
            edit = row.get("edit") or {}
            edit_id = str(edit.get("edit_id") or "")
            transfer_rows = transfer_by_source.get(edit_id, [])
            metrics = _transfer_metrics(transfer_rows)
            fallback = _schema_fallback_metrics(row)
            if bool(metrics["collapse_dominated"]) or not bool(metrics["has_structural_candidate"] or fallback["fallback_structural_candidate"]):
                continue
            enriched = dict(row)
            enriched["best_support_score"] = float(metrics["best_support_score"])
            enriched["best_structural_match_score"] = float(metrics["best_structural_match_score"])
            enriched["best_translation_bits"] = float(metrics["best_translation_bits"])
            enriched["has_structural_candidate"] = True
            enriched["schema_class"] = str(metrics["dominant_schema_class"] or fallback["fallback_schema_class"])
            enriched["transferability_prior"] = max(
                float(enriched.get("transferability_prior") or 0.0),
                float(fallback["fallback_transferability_prior"]),
            )
            structural_candidates.append(enriched)
            archive_candidates.append(enriched)
    structural_selected = sorted(structural_candidates, key=edit_rank, reverse=True)[: min(4, seed_edit_limit)]
    structural_ids = {str((row.get("edit") or {}).get("edit_id") or "") for row in structural_selected}
    archive_ranked = sorted(archive_candidates, key=edit_rank, reverse=True)
    selected_edits: list[dict[str, object]] = []
    for row in structural_selected:
        selected_edits.append(row)
    for row in archive_ranked:
        edit_id = str((row.get("edit") or {}).get("edit_id") or "")
        if edit_id in structural_ids:
            continue
        if len(selected_edits) >= min(seed_edit_limit, 16):
            break
        selected_edits.append(row)
    if len(structural_candidates) < 4:
        selected_edits = structural_selected[:]
    for index, row in enumerate(selected_edits, start=1):
        row["seed_rank"] = index
        row["seed_selection_reason"] = "structural_near_miss" if bool(row.get("has_structural_candidate")) else "archive_only"

    selected_laws = sorted(laws, key=lambda row: (float(row.get("mdl_gain") or 0.0), str(row.get("law_id") or "")), reverse=True)[:seed_law_limit]

    seed_summary = {
        "source_run_dir": str(run_dir),
        "source_manifest_status": manifest.get("status"),
        "seed_world_count": len(selected_worlds),
        "seed_edit_count": len(selected_edits),
        "structural_seed_edit_count": len(structural_selected),
        "archive_seed_edit_count": len(selected_edits),
        "zero_signal_edits_excluded": zero_signal_edits_excluded,
        "seed_law_count": len(selected_laws),
        "frontier_included": len(frontier_ids.intersection(selected_ids)),
        "post_filtered_included": len(post_filtered_ids.intersection(selected_ids)),
        "transfer_summary": manifest.get("transfer_summary"),
        "transfer_row_count": transfer_meta["row_count"],
    }

    _write_jsonl(out_dir / "seed_worlds.jsonl", selected_worlds)
    _write_jsonl(out_dir / "seed_edits.jsonl", selected_edits)
    _write_jsonl(out_dir / "seed_laws.jsonl", selected_laws)
    (out_dir / "seed_package.json").write_text(json.dumps(seed_summary, indent=2), encoding="utf-8")
    return seed_summary


def main() -> None:
    args = build_parser().parse_args()
    summary = extract_seed_package(
        args.run_dir,
        out_dir=args.out_dir,
        seed_world_limit=int(args.seed_world_limit),
        seed_edit_limit=int(args.seed_edit_limit),
        seed_law_limit=int(args.seed_law_limit),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
