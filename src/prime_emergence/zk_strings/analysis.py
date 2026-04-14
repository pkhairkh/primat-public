from __future__ import annotations

import numpy as np

from .corpus import HiddenSidecar, SearchSplit
from .discovery import ConceptResult
from .matcher import PredicateMatcher


def compute_alignment_rows(
    concepts: list[ConceptResult],
    *,
    heldout_split: SearchSplit,
    sidecar: HiddenSidecar,
) -> list[dict[str, object]]:
    matcher = PredicateMatcher(heldout_split)
    rows: list[dict[str, object]] = []
    for concept in concepts:
        heldout_mask = matcher.eval_predicate(concept.formula)
        row_ids = heldout_split.row_ids[heldout_mask]
        if len(row_ids) == 0:
            continue
        hidden = sidecar.take_rows(row_ids)
        row: dict[str, object] = {
            "formula": concept.formula_sexpr,
            "pretty": concept.formula_pretty,
            "matched_count": int(len(row_ids)),
            "prime_fraction": float(np.mean(hidden["is_prime"])),
            "square_fraction": float(np.mean(hidden["is_square"])),
            "semiprime_fraction": float(np.mean(hidden["is_semiprime"])),
            "mean_divisor_count": float(np.mean(hidden["divisor_count"])),
            "mean_total_prime_factors": float(np.mean(hidden["total_prime_factors"])),
        }
        for mod in (2, 3, 4, 5):
            residues = hidden[f"mod_{mod}"]
            for residue in range(mod):
                row[f"pct_mod_{mod}_eq_{residue}"] = float(np.mean(residues == residue))
        rows.append(row)
    return rows
