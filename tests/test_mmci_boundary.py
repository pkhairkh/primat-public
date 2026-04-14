from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prime_emergence.mmci.benchmark import BenchmarkConfig, run_mmci_benchmark
from prime_emergence.mmci.engine import FrontierRecord
from prime_emergence.mmci.laws import confirm_law_candidates, mine_law_candidates
from prime_emergence.mmci.terms import Term
from prime_emergence.mmci.worlds import GenerationBudgets, SplitSnapshot, WorldSnapshot, WorldSpec


class MMCIBoundaryTests(unittest.TestCase):
    def test_search_modules_do_not_import_hidden_arithmetic_sidecars(self) -> None:
        files = [
            ROOT / "src" / "prime_emergence" / "mmci" / "engine.py",
            ROOT / "src" / "prime_emergence" / "mmci" / "proposers.py",
            ROOT / "src" / "prime_emergence" / "mmci" / "mdl.py",
            ROOT / "src" / "prime_emergence" / "mmci" / "transfer.py",
            ROOT / "src" / "prime_emergence" / "mmci" / "laws.py",
        ]
        banned = ["int_to_digits", "HiddenSidecar", "prime_emergence.digits"]
        for path in files:
            text = path.read_text(encoding="utf-8")
            self.assertTrue(all(token not in text for token in banned), msg=path.name)

    def test_noise_world_does_not_confirm_laws(self) -> None:
        spec = WorldSpec(
            world_id="noise",
            signature={"c0": 0, "c1": 0, "f": 1, "g": 1},
            precedence=("c0", "c1", "f", "g"),
            root_weights={"f": 1.0, "g": 1.0},
            seed_term_strategy="fixture",
            rules=(),
            macros=(),
            normalization_strategy="innermost_left_to_right",
            budgets=GenerationBudgets(train_size=8, val_size=4, test_size=4),
            seed=1,
        )
        train = tuple(Term("f", (Term("c0", ()),)) if index % 2 == 0 else Term("g", (Term("c1", ()),)) for index in range(8))
        split = SplitSnapshot("train", train, train, tuple(() for _ in train), 0)
        val_split = SplitSnapshot("val", train[:4], train[:4], tuple(() for _ in train[:4]), 0)
        test_split = SplitSnapshot("test", train[:4], train[:4], tuple(() for _ in train[:4]), 0)
        snapshot = WorldSnapshot(spec, split, val_split, test_split, (), {}, True, None)
        candidates = mine_law_candidates(spec, snapshot)
        confirmed = confirm_law_candidates(spec, snapshot, candidates)
        self.assertEqual([], [law for law in confirmed if law.confirmed])

    def test_benchmark_comparison_table_contains_frozen_baseline_row(self) -> None:
        run_dir = ROOT / "artifacts" / "test_mmci_boundary"
        run_dir.mkdir(parents=True, exist_ok=True)
        frontier = FrontierRecord(
            instance_id="frontier_1",
            world_id="world_x",
            parent_instance_id=None,
            cycle=1,
            status="active",
            internal_train_gain=1.0,
            internal_validation_gain=2.0,
            internal_test_gain=1.5,
            external_validation_gain=0.5,
            external_test_gain=0.25,
            theory_bits=42.0,
            replay_cv=0.05,
            support_ratio=0.4,
            active=True,
            core=False,
            post_filtered=True,
            benchmark_val_bits=100.0,
            benchmark_test_bits=99.0,
            active_edit_count=1,
            notes="fixture",
        )
        (run_dir / "world_frontier.jsonl").write_text(__import__("json").dumps(frontier.to_json()) + "\n", encoding="utf-8")
        rows = run_mmci_benchmark(BenchmarkConfig(max_n=32), run_dir=run_dir)
        self.assertEqual("zk_strings", rows[0].system)
        self.assertEqual("frozen_baseline", rows[0].selection)


if __name__ == "__main__":
    unittest.main()
