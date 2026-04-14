#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Classify MMCI runs for structural-reservoir maintenance")
    ap.add_argument("--aggregate-dir", type=Path, required=True)
    ap.add_argument("--bridge-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    aggregate = _read_json(args.aggregate_dir / "mmci_aggregated_export.json")
    bridge = _read_json(args.bridge_dir / "mmci_zk_bridge_summary.json")
    candidate_counts = (bridge.get("source_run_attribution") or {}).get("mmci_candidate_count_by_source_run") or {}
    top_counts = (bridge.get("source_run_attribution") or {}).get("top_concepts_by_source_run") or {}
    ranked_runs = aggregate.get("ranked_runs") or []

    classifications: list[dict[str, object]] = []
    for row in ranked_runs:
        run_dir = str(row["run_dir"])
        bridge_ready = int(row["bridge_ready_edit_count"]) + int(row["bridge_ready_law_count"])
        top_hits = int(top_counts.get(run_dir) or 0)
        candidate_hits = int(candidate_counts.get(run_dir) or 0)
        if top_hits > 0 or candidate_hits > 0:
            status = "contributor"
        elif bridge_ready > 0:
            status = "passive_reservoir_member"
        elif bridge_ready == 0 and (int(row["selected_edit_count"]) > 0 or int(row["selected_law_count"]) > 0):
            status = "negative_reference"
        else:
            status = "ignored"
        classifications.append(
            {
                "run_dir": run_dir,
                "classification": status,
                "bridge_ready_count": bridge_ready,
                "candidate_count": candidate_hits,
                "top_concept_count": top_hits,
            }
        )

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"status": "completed", "classifications": classifications}
    (out_dir / "mmci_reservoir_run_classification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "mmci_reservoir_run_classification.txt").write_text(
        "\n".join(f"{row['run_dir']}: {row['classification']}" for row in classifications),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
