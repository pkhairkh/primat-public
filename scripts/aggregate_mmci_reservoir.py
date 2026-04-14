#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

try:
    from scripts._path_setup import *  # type: ignore  # noqa: F401,F403
except ModuleNotFoundError:  # pragma: no cover
    from _path_setup import *  # type: ignore  # noqa: F401,F403

from export_mmci_reservoir import export_mmci_reservoir


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Aggregate multiple MMCI exports into one structural reservoir")
    ap.add_argument("--run-dir", action="append", required=True, help="Completed MMCI run directory")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--world-limit", type=int, default=12)
    ap.add_argument("--edit-limit", type=int, default=128)
    ap.add_argument("--law-limit", type=int, default=128)
    return ap


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def _run_quality(export_summary: dict[str, object], manifest: dict[str, object]) -> tuple[float, float, float, float]:
    selection = export_summary.get("selection") or {}
    bridge_ready_edits = float(selection.get("bridge_ready_edit_count") or 0.0)
    bridge_ready_laws = float(selection.get("bridge_ready_law_count") or 0.0)
    selected_edits = float(selection.get("selected_edit_count") or 0.0)
    selected_laws = float(selection.get("selected_law_count") or 0.0)
    noncollapse_fraction = (bridge_ready_edits + bridge_ready_laws) / float(max(1.0, selected_edits + selected_laws))
    transfer = manifest.get("transfer_summary") or {}
    positive_transfer = float(transfer.get("positive_structural_transfer") or 0.0)
    screened = float(transfer.get("screened_transfer_count") or 0.0)
    no_gain = float(transfer.get("no_gain_transfer") or 0.0)
    cleanliness = positive_transfer - 0.001 * screened - 0.0001 * no_gain
    role_counts = export_summary.get("transfer_diagnostics_summary") or {}
    role_diversity = float(len([key for key, value in (role_counts.get("structural_role_hint_counts") or {}).items() if key and value]))
    return (
        bridge_ready_edits + bridge_ready_laws,
        noncollapse_fraction,
        role_diversity,
        cleanliness,
    )


def _item_key(row: dict[str, object], *, kind: str) -> str:
    derived = row.get("derived_structure") or {}
    return json.dumps(
        {
            "kind": kind,
            "schema": derived.get("derived_schema_class"),
            "root": derived.get("root_symbol"),
            "rhs_root": derived.get("rhs_root_symbol"),
            "role": derived.get("structural_role_hint"),
            "vars": derived.get("variable_reuse_signature"),
            "recursive": derived.get("recursive_slot_signature"),
            "serialized": (derived.get("serialized_edit") or {}) if kind == "edit" else {"lhs": row.get("lhs"), "rhs": row.get("rhs")},
        },
        sort_keys=True,
    )


def aggregate_mmci_reservoir(
    run_dirs: list[Path],
    *,
    out_dir: Path,
    world_limit: int,
    edit_limit: int,
    law_limit: int,
) -> dict[str, object]:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    per_run: list[dict[str, object]] = []
    bridge_ready_edits: dict[str, dict[str, object]] = {}
    bridge_ready_laws: dict[str, dict[str, object]] = {}
    negative_pool: list[dict[str, object]] = []

    for run_dir in [path.resolve() for path in run_dirs]:
        export_dir = out_dir / f"{run_dir.name}_export"
        export_summary = export_mmci_reservoir(
            run_dir,
            out_dir=export_dir,
            world_limit=world_limit,
            edit_limit=edit_limit,
            law_limit=law_limit,
        )
        manifest = _read_json(run_dir / "run_manifest.json")
        run_score = _run_quality(export_summary, manifest)
        run_summary = {
            "run_dir": str(run_dir),
            "export_dir": str(export_dir),
            "benchmark_family": manifest.get("benchmark_family") or manifest.get("benchmark_digit_corpus"),
            "world_family": manifest.get("world_family"),
            "bridge_ready_edit_count": export_summary["selection"]["bridge_ready_edit_count"],
            "bridge_ready_law_count": export_summary["selection"]["bridge_ready_law_count"],
            "selected_edit_count": export_summary["selection"]["selected_edit_count"],
            "selected_law_count": export_summary["selection"]["selected_law_count"],
            "run_score": run_score,
            "transfer_summary": manifest.get("transfer_summary"),
        }
        per_run.append(run_summary)

        export_edits = _read_jsonl(export_dir / "mmci_export_edits.jsonl")
        export_laws = _read_jsonl(export_dir / "mmci_export_laws.jsonl")

        for row in export_edits:
            enriched = dict(row)
            enriched["source_run_dir"] = str(run_dir)
            if bool((row.get("derived_structure") or {}).get("bridge_ready")):
                key = _item_key(row, kind="edit")
                current = bridge_ready_edits.get(key)
                if current is None or (
                    float((row.get("derived_structure") or {}).get("derived_transferability_prior") or 0.0),
                    float(row.get("internal_validation_gain") or 0.0),
                    str((row.get("edit") or {}).get("edit_id") or ""),
                ) > (
                    float((current.get("derived_structure") or {}).get("derived_transferability_prior") or 0.0),
                    float(current.get("internal_validation_gain") or 0.0),
                    str((current.get("edit") or {}).get("edit_id") or ""),
                ):
                    bridge_ready_edits[key] = enriched
            else:
                negative_pool.append({**enriched, "negative_pool_kind": "edit"})

        for row in export_laws:
            enriched = dict(row)
            enriched["source_run_dir"] = str(run_dir)
            if bool((row.get("derived_structure") or {}).get("bridge_ready")):
                key = _item_key(row, kind="law")
                current = bridge_ready_laws.get(key)
                if current is None or (
                    float((row.get("derived_structure") or {}).get("derived_transferability_prior") or 0.0),
                    float(row.get("mdl_gain") or 0.0),
                    str(row.get("law_id") or ""),
                ) > (
                    float((current.get("derived_structure") or {}).get("derived_transferability_prior") or 0.0),
                    float(current.get("mdl_gain") or 0.0),
                    str(current.get("law_id") or ""),
                ):
                    bridge_ready_laws[key] = enriched
            else:
                negative_pool.append({**enriched, "negative_pool_kind": "law"})

    ranked_runs = sorted(per_run, key=lambda row: tuple(row["run_score"]), reverse=True)
    run_rank = {row["run_dir"]: idx + 1 for idx, row in enumerate(ranked_runs)}

    merged_edits = sorted(
        bridge_ready_edits.values(),
        key=lambda row: (
            run_rank[str(row["source_run_dir"])],
            -float((row.get("derived_structure") or {}).get("derived_transferability_prior") or 0.0),
            str((row.get("edit") or {}).get("edit_id") or ""),
        ),
    )
    merged_laws = sorted(
        bridge_ready_laws.values(),
        key=lambda row: (
            run_rank[str(row["source_run_dir"])],
            -float((row.get("derived_structure") or {}).get("derived_transferability_prior") or 0.0),
            str(row.get("law_id") or ""),
        ),
    )
    for row in merged_edits:
        row["source_run_rank"] = run_rank[str(row["source_run_dir"])]
    for row in merged_laws:
        row["source_run_rank"] = run_rank[str(row["source_run_dir"])]

    role_counts = Counter(
        str((row.get("derived_structure") or {}).get("structural_role_hint") or "")
        for row in [*merged_edits, *merged_laws]
        if (row.get("derived_structure") or {}).get("structural_role_hint")
    )
    contributing_runs = [
        row for row in ranked_runs if int(row["bridge_ready_edit_count"]) > 0 or int(row["bridge_ready_law_count"]) > 0
    ]
    collapse_only_runs = [
        row["run_dir"]
        for row in ranked_runs
        if int(row["bridge_ready_edit_count"]) == 0
        and int(row["bridge_ready_law_count"]) == 0
        and (int(row["selected_edit_count"]) > 0 or int(row["selected_law_count"]) > 0)
    ]
    no_bridge_ready_runs = [
        row["run_dir"]
        for row in ranked_runs
        if int(row["bridge_ready_edit_count"]) == 0 and int(row["bridge_ready_law_count"]) == 0
    ]
    summary = {
        "status": "completed",
        "role": "mmci_aggregated_symbolic_prior_reservoir",
        "selection": {
            "input_run_count": len(run_dirs),
            "bridge_ready_edit_count": len(merged_edits),
            "bridge_ready_law_count": len(merged_laws),
            "negative_pool_count": len(negative_pool),
            "contributing_run_count": len(contributing_runs),
            "top_contributing_runs": [row["run_dir"] for row in contributing_runs[:3]],
        },
        "ranked_runs": ranked_runs,
        "structural_role_hint_counts": dict(role_counts),
        "failure_modes": {
            "collapse_only_runs": collapse_only_runs,
            "no_bridge_ready_runs": no_bridge_ready_runs,
        },
    }

    (out_dir / "mmci_aggregated_export.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_jsonl(out_dir / "mmci_aggregated_export_edits.jsonl", merged_edits)
    _write_jsonl(out_dir / "mmci_aggregated_export_laws.jsonl", merged_laws)
    _write_jsonl(out_dir / "mmci_aggregated_negative_pool.jsonl", negative_pool)
    (out_dir / "mmci_aggregated_reservoir_report.txt").write_text(
        "\n".join(
            [
                "Aggregated MMCI reservoir",
                f"input_run_count: {len(run_dirs)}",
                f"bridge_ready_edit_count: {len(merged_edits)}",
                f"bridge_ready_law_count: {len(merged_laws)}",
                f"negative_pool_count: {len(negative_pool)}",
                *[
                    f"{row['run_dir']}: rank={run_rank[row['run_dir']]} score={row['run_score']} bridge_ready_edits={row['bridge_ready_edit_count']} bridge_ready_laws={row['bridge_ready_law_count']}"
                    for row in ranked_runs
                ],
            ]
        ),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    args = build_parser().parse_args()
    summary = aggregate_mmci_reservoir(
        [Path(item) for item in args.run_dir],
        out_dir=args.out_dir,
        world_limit=args.world_limit,
        edit_limit=args.edit_limit,
        law_limit=args.law_limit,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
