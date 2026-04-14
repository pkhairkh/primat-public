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
from prime_emergence.mmci.terms import Node, iter_terms, node_count, parse, root_symbol, serialize, term_depth, variables


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Export a deterministic MMCI symbolic-prior reservoir from a completed run")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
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


def _transfer_index(run_dir: Path) -> tuple[dict[str, list[dict[str, str]]], dict[str, object]]:
    path = run_dir / "external_transfer_scores.csv"
    rows = list(csv.DictReader(path.open("r", encoding="utf-8", newline=""))) if path.exists() else []
    by_source: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        source_edit_id = str(row.get("source_edit_id") or "")
        by_source.setdefault(source_edit_id, []).append(row)
    return by_source, {"row_count": len(rows)}


def _transfer_metrics(rows: list[dict[str, str]]) -> dict[str, object]:
    screen_reasons = Counter(str(row.get("screen_reason") or "") for row in rows if row.get("screen_reason"))
    schema_classes = Counter(str(row.get("schema_class") or "") for row in rows if row.get("schema_class"))
    return {
        "row_count": len(rows),
        "screened_count": sum(1 for row in rows if str(row.get("screened_out") or "").lower() == "true"),
        "positive_val_gain": max((float(row.get("benchmark_val_gain") or 0.0) for row in rows), default=0.0),
        "best_support_score": max((float(row.get("support_score") or 0.0) for row in rows), default=0.0),
        "best_structural_match_score": max((float(row.get("structural_match_score") or 0.0) for row in rows), default=0.0),
        "dominant_schema_class": schema_classes.most_common(1)[0][0] if schema_classes else "",
        "screen_reasons": dict(screen_reasons),
        "schema_classes": dict(schema_classes),
    }


def _edit_from_payload(row: dict[str, object]) -> AddRule | AddMacro | None:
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
    if kind == "AddMacro":
        symbol = payload.get("symbol")
        pattern = payload.get("pattern")
        if isinstance(symbol, str) and isinstance(pattern, str):
            return AddMacro(edit_id=edit_id, symbol=symbol, pattern=parse(pattern))
    return None


def _law_node(row: dict[str, object]) -> Node:
    lhs = row.get("lhs")
    if not isinstance(lhs, str):
        raise ValueError("Law row missing lhs")
    return parse(lhs)


def _signature_for_nodes(nodes: list[Node]) -> dict[str, int]:
    signature: dict[str, int] = {}
    for node in nodes:
        for term in iter_terms(node):
            signature.setdefault(term.symbol, len(term.args))
    return signature


def _rhs_shape_class(node: Node | None) -> str:
    if node is None:
        return ""
    if not isinstance(node, type(parse("x"))):  # pragma: no cover
        return ""
    if not hasattr(node, "args"):  # pragma: no cover
        return ""
    if not getattr(node, "args"):
        return "leaf"
    if all(not getattr(arg, "args", ()) for arg in node.args):
        return "flat"
    return "nested"


def _structural_role_hint(schema_class: str, root_preserving: bool, rhs_shape_class: str, recursive_slots: tuple[str, ...]) -> str:
    if "collapse" in schema_class:
        return "collapse_like"
    if recursive_slots and root_preserving:
        return "tail"
    if "macro" in schema_class and recursive_slots:
        return "recursive"
    if root_preserving and rhs_shape_class in {"flat", "leaf"}:
        return "wrapper"
    if "rule" in schema_class and not root_preserving:
        return "binary_spine"
    if recursive_slots:
        return "recursive"
    return "wrapper"


def _derive_edit_metadata(row: dict[str, object]) -> dict[str, object]:
    edit = _edit_from_payload(row)
    if edit is None:
        return {
            "derived_schema_class": "",
            "derived_transferability_prior": float(row.get("transferability_prior") or 0.0),
            "node_count": 0,
            "compactness": 0.0,
            "root_symbol": "",
            "rhs_root_symbol": "",
            "variable_reuse_signature": [],
            "structural_role_hint": "",
            "bridge_ready": False,
        }
    nodes: list[Node] = [edit.pattern] if isinstance(edit, AddMacro) else [edit.lhs, edit.rhs]
    signature = _signature_for_nodes(nodes)
    schema = anonymize_edit(edit, signature)
    max_nodes = max(node_count(node) for node in nodes)
    max_depth = max(term_depth(node) for node in nodes)
    hint = _structural_role_hint(
        schema.transferability_class,
        schema.root_preserving,
        schema.rhs_shape_class,
        schema.recursive_slot_signature,
    )
    bridge_ready = hint != "collapse_like" and schema.transferability_prior >= 0.0
    return {
        "derived_schema_class": schema.transferability_class,
        "derived_transferability_prior": float(schema.transferability_prior),
        "node_count": max_nodes,
        "compactness": float(max_nodes) / float(max(1, max_depth)),
        "root_symbol": root_symbol(edit.pattern if isinstance(edit, AddMacro) else edit.lhs) or "",
        "rhs_root_symbol": "" if isinstance(edit, AddMacro) else (root_symbol(edit.rhs) or ""),
        "rhs_shape_class": schema.rhs_shape_class,
        "root_preserving": schema.root_preserving,
        "variable_reuse_signature": [list(item) for item in schema.variable_reuse_signature],
        "structural_role_hint": hint,
        "recursive_slot_signature": list(schema.recursive_slot_signature),
        "bridge_ready": bridge_ready,
        "serialized_edit": {
            "lhs": serialize(edit.lhs) if isinstance(edit, AddRule) else None,
            "rhs": serialize(edit.rhs) if isinstance(edit, AddRule) else None,
            "pattern": serialize(edit.pattern) if isinstance(edit, AddMacro) else None,
        },
    }


def _derive_law_metadata(row: dict[str, object]) -> dict[str, object]:
    lhs = _law_node(row)
    rhs = parse(str(row.get("rhs") or ""))
    signature = _signature_for_nodes([lhs, rhs])
    schema = anonymize_edit(AddRule(edit_id=str(row.get("law_id") or "law"), lhs=lhs, rhs=rhs), signature)
    hint = _structural_role_hint(
        schema.transferability_class,
        schema.root_preserving,
        schema.rhs_shape_class,
        schema.recursive_slot_signature,
    )
    return {
        "derived_schema_class": schema.transferability_class,
        "derived_transferability_prior": float(schema.transferability_prior),
        "node_count": node_count(lhs),
        "compactness": float(node_count(lhs)) / float(max(1, term_depth(lhs))),
        "root_symbol": root_symbol(lhs) or "",
        "rhs_root_symbol": root_symbol(rhs) or "",
        "rhs_shape_class": schema.rhs_shape_class,
        "root_preserving": schema.root_preserving,
        "variable_reuse_signature": [list(item) for item in schema.variable_reuse_signature],
        "variable_count": len(variables(lhs)),
        "structural_role_hint": hint,
        "recursive_slot_signature": list(schema.recursive_slot_signature),
        "bridge_ready": hint != "collapse_like" and schema.transferability_prior >= 0.0,
    }


def export_mmci_reservoir(
    run_dir: Path,
    *,
    out_dir: Path | None,
    world_limit: int,
    edit_limit: int,
    law_limit: int,
) -> dict[str, object]:
    run_dir = run_dir.resolve()
    out_dir = (out_dir or (run_dir / "mmci_export")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = _read_json(run_dir / "run_manifest.json")
    population = _read_jsonl(run_dir / "world_population.jsonl")
    frontier = _read_jsonl(run_dir / "world_frontier.jsonl")
    theory_edits = _read_jsonl(run_dir / "theory_edits.jsonl")
    laws = _read_jsonl(run_dir / "law_confirmed.jsonl")
    transfer_by_source, transfer_meta = _transfer_index(run_dir)

    frontier_ids = {str(row.get("instance_id") or "") for row in frontier}
    active_population = [row for row in population if bool(row.get("active"))]
    edits_by_instance: dict[str, list[dict[str, object]]] = {}
    for row in theory_edits:
        edits_by_instance.setdefault(str(row.get("instance_id") or ""), []).append(row)

    def world_rank(row: dict[str, object]) -> tuple[float, float, float, float, str]:
        instance_id = str(row.get("instance_id") or "")
        attached = edits_by_instance.get(instance_id, [])
        prior_values = [float(edit.get("transferability_prior") or 0.0) for edit in attached]
        mean_prior = sum(prior_values) / float(max(1, len(prior_values)))
        return (
            float(row.get("internal_validation_gain") or 0.0),
            -float(row.get("replay_cv") or 1.0),
            -float(row.get("theory_bits") or 0.0),
            mean_prior,
            instance_id,
        )

    ranked_worlds = sorted(active_population, key=world_rank, reverse=True)
    selected_worlds: list[dict[str, object]] = []
    seen_worlds: set[str] = set()
    for row in ranked_worlds:
        instance_id = str(row.get("instance_id") or "")
        if instance_id in seen_worlds:
            continue
        if len(selected_worlds) >= world_limit and instance_id not in frontier_ids:
            continue
        selected_worlds.append(dict(row))
        seen_worlds.add(instance_id)
    selected_worlds.sort(key=lambda row: str(row.get("instance_id") or ""))

    selected_instance_ids = {str(row.get("instance_id") or "") for row in selected_worlds}
    candidate_edits = [
        row
        for row in theory_edits
        if str(row.get("instance_id") or "") in selected_instance_ids and str(row.get("status") or "") == "active"
    ]

    deduped_edit_rows: dict[str, dict[str, object]] = {}
    for row in candidate_edits:
        payload = row.get("edit") or {}
        edit_id = str(payload.get("edit_id") or "")
        if not edit_id:
            continue
        current = deduped_edit_rows.get(edit_id)
        if current is None or (
            float(row.get("internal_validation_gain") or 0.0),
            str(row.get("instance_id") or ""),
        ) > (
            float(current.get("internal_validation_gain") or 0.0),
            str(current.get("instance_id") or ""),
        ):
            deduped_edit_rows[edit_id] = row

    export_edits: list[dict[str, object]] = []
    for edit_id, row in deduped_edit_rows.items():
        transfer_metrics = _transfer_metrics(transfer_by_source.get(edit_id, []))
        derived = _derive_edit_metadata(row)
        enriched = dict(row)
        enriched["transfer_diagnostics"] = transfer_metrics
        enriched["derived_structure"] = derived
        export_edits.append(enriched)

    export_edits.sort(
        key=lambda row: (
            bool((row.get("derived_structure") or {}).get("bridge_ready")),
            float((row.get("transfer_diagnostics") or {}).get("positive_val_gain") or 0.0),
            float((row.get("transfer_diagnostics") or {}).get("best_structural_match_score") or 0.0),
            float((row.get("transfer_diagnostics") or {}).get("best_support_score") or 0.0),
            float((row.get("derived_structure") or {}).get("derived_transferability_prior") or 0.0),
            float(row.get("internal_validation_gain") or 0.0),
            str((row.get("edit") or {}).get("edit_id") or ""),
        ),
        reverse=True,
    )
    export_edits = export_edits[:edit_limit]
    for rank, row in enumerate(export_edits, start=1):
        row["export_rank"] = rank

    export_laws = sorted(
        [dict(row, derived_structure=_derive_law_metadata(row)) for row in laws],
        key=lambda row: (
            bool((row.get("derived_structure") or {}).get("bridge_ready")),
            float((row.get("derived_structure") or {}).get("derived_transferability_prior") or 0.0),
            float(row.get("mdl_gain") or 0.0),
            float(row.get("support") or 0.0),
            str(row.get("law_id") or ""),
        ),
        reverse=True,
    )[:law_limit]
    for rank, row in enumerate(export_laws, start=1):
        row["export_rank"] = rank

    bridge_ready_edits = [row for row in export_edits if bool((row.get("derived_structure") or {}).get("bridge_ready"))]
    bridge_ready_laws = [row for row in export_laws if bool((row.get("derived_structure") or {}).get("bridge_ready"))]

    for rank, row in enumerate(selected_worlds, start=1):
        attached = [edit for edit in export_edits if str(edit.get("instance_id") or "") == str(row.get("instance_id") or "")]
        row["export_rank"] = rank
        row["attached_export_edit_ids"] = [str((edit.get("edit") or {}).get("edit_id") or "") for edit in attached]
        row["mean_transferability_prior"] = (
            sum(float((edit.get("derived_structure") or {}).get("derived_transferability_prior") or 0.0) for edit in attached)
            / float(max(1, len(attached)))
        )

    schema_counts = Counter(str((row.get("derived_structure") or {}).get("derived_schema_class") or "") for row in export_edits)
    role_counts = Counter(str((row.get("derived_structure") or {}).get("structural_role_hint") or "") for row in export_edits)
    export_summary = {
        "export_version": "v2",
        "role": "mmci_symbolic_prior_reservoir",
        "source_run_dir": str(run_dir),
        "source_manifest_summary": {
            "status": manifest.get("status"),
            "population_integrity_ok": manifest.get("population_integrity_ok"),
            "population_count": manifest.get("population_count"),
            "frontier_count": manifest.get("frontier_count"),
            "core_count": manifest.get("core_count"),
            "transfer_summary": manifest.get("transfer_summary"),
        },
        "selection": {
            "world_limit": int(world_limit),
            "edit_limit": int(edit_limit),
            "law_limit": int(law_limit),
            "selected_world_count": len(selected_worlds),
            "selected_edit_count": len(export_edits),
            "selected_law_count": len(export_laws),
            "deduplicated_edit_count": len(deduped_edit_rows),
            "bridge_ready_edit_count": len(bridge_ready_edits),
            "bridge_ready_law_count": len(bridge_ready_laws),
        },
        "transfer_diagnostics_summary": {
            "source_transfer_row_count": int(transfer_meta["row_count"]),
            "schema_class_counts": dict(schema_counts),
            "structural_role_hint_counts": dict(role_counts),
        },
        "usage_notes": {
            "status": "transfer_branch_frozen",
            "intended_role": "symbolic_prior_generator",
            "not_a_transfer_claim": True,
        },
    }

    (out_dir / "mmci_export.json").write_text(json.dumps(export_summary, indent=2), encoding="utf-8")
    _write_jsonl(out_dir / "mmci_export_worlds.jsonl", selected_worlds)
    _write_jsonl(out_dir / "mmci_export_edits.jsonl", export_edits)
    _write_jsonl(out_dir / "mmci_export_laws.jsonl", export_laws)
    _write_jsonl(out_dir / "mmci_export_bridge_ready_edits.jsonl", bridge_ready_edits)
    _write_jsonl(out_dir / "mmci_export_bridge_ready_laws.jsonl", bridge_ready_laws)
    return export_summary


def main() -> None:
    args = build_parser().parse_args()
    summary = export_mmci_reservoir(
        args.run_dir,
        out_dir=args.out_dir,
        world_limit=args.world_limit,
        edit_limit=args.edit_limit,
        law_limit=args.law_limit,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
