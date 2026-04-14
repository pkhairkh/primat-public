from __future__ import annotations

import importlib
import math
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prime_emergence.mmci.benchmark import BenchmarkConfig, build_digit_benchmark_world
from prime_emergence.mmci.edits import AddMacro, AddRule, AddSymbol
from prime_emergence.mmci.engine import _evaluate_edit_candidate, _score_world_state
from prime_emergence.mmci.mdl import fit_mdl_model, score_snapshot
from prime_emergence.mmci.proposers import propose_antiunify_rules, propose_subtree_macros
from prime_emergence.mmci.terms import Term, serialize
from prime_emergence.mmci.worlds import GenerationBudgets, SplitSnapshot, WorldSnapshot, WorldSpec, apply_edit, bootstrap_world, snapshot_world


def _make_spec(signature: dict[str, int]) -> WorldSpec:
    return WorldSpec(
        world_id="synthetic",
        signature=dict(signature),
        precedence=tuple(signature),
        root_weights={symbol: 1.0 for symbol, arity in signature.items() if arity > 0},
        seed_term_strategy="test_fixture",
        rules=(),
        macros=(),
        normalization_strategy="innermost_left_to_right",
        budgets=GenerationBudgets(train_size=20, val_size=10, test_size=10),
        seed=11,
    )


def _make_snapshot(spec: WorldSpec, train: list[Term], val: list[Term], test: list[Term], *, normalized=None, traces=None) -> WorldSnapshot:
    normalized = normalized or {"train": train, "val": val, "test": test}
    traces = traces or {
        "train": [() for _ in train],
        "val": [() for _ in val],
        "test": [() for _ in test],
    }
    train_split = SplitSnapshot("train", tuple(train), tuple(normalized["train"]), tuple(tuple(item) for item in traces["train"]), 0)
    val_split = SplitSnapshot("val", tuple(val), tuple(normalized["val"]), tuple(tuple(item) for item in traces["val"]), 0)
    test_split = SplitSnapshot("test", tuple(test), tuple(normalized["test"]), tuple(tuple(item) for item in traces["test"]), 0)
    vocabulary = tuple(
        sorted(
            {
                token
                for split in (train_split, val_split, test_split)
                for node in split.normalized_terms
                for token in serialize(node).split()
            }
        )
    )
    return WorldSnapshot(
        spec=spec,
        train=train_split,
        val=val_split,
        test=test_split,
        token_vocabulary=vocabulary,
        replay_metadata={"fixture": True},
        valid=True,
        invalid_reason=None,
    )


def _benchmark_bits():
    snapshot = build_digit_benchmark_world(BenchmarkConfig(max_n=48))
    model = fit_mdl_model(snapshot.spec, snapshot.train)
    return snapshot, score_snapshot(snapshot.spec, snapshot).val.total_bits, score_snapshot(snapshot.spec, snapshot).test.total_bits


class MMCICoreTests(unittest.TestCase):
    def test_mmci_import_surface_is_complete(self) -> None:
        module = importlib.import_module("prime_emergence.mmci")
        self.assertTrue(hasattr(module, "run_mmci"))
        self.assertTrue(hasattr(module, "run_mmci_benchmark"))
        self.assertTrue(hasattr(module, "WorldSpec"))

    def test_world_replay_and_edits_are_deterministic(self) -> None:
        signature = {"c0": 0, "c1": 0, "f": 1, "g": 2}
        spec = _make_spec(signature)
        snap_a = snapshot_world(spec, seed_offset=5)
        snap_b = snapshot_world(spec, seed_offset=5)
        self.assertEqual(tuple(serialize(term) for term in snap_a.train.raw_terms[:10]), tuple(serialize(term) for term in snap_b.train.raw_terms[:10]))

        edited = apply_edit(spec, AddSymbol(edit_id="add_z", symbol="z", arity=0, precedence_rank=0))
        edited_again = apply_edit(spec, AddSymbol(edit_id="add_z", symbol="z", arity=0, precedence_rank=0))
        self.assertEqual(edited.signature, edited_again.signature)
        self.assertEqual(edited.precedence, edited_again.precedence)

    def test_recursive_structural_bootstrap_has_recursive_constructor_and_wrapper(self) -> None:
        spec = bootstrap_world(
            "recursive_fixture",
            seed=17,
            budgets=GenerationBudgets(max_symbols=12, max_rules=8, train_size=32, val_size=8, test_size=8),
            world_family="recursive_structural",
        )
        arities = list(spec.signature.values())
        self.assertIn(2, arities)
        self.assertIn(1, arities)
        self.assertEqual("recursive_structural", spec.world_family)
        recursive_roots = [symbol for symbol, arity in spec.signature.items() if arity == 2]
        self.assertTrue(any(spec.root_weights.get(symbol, 0.0) >= 0.9 for symbol in recursive_roots))

    def test_mdl_components_are_stable_and_sum_correctly(self) -> None:
        signature = {"c0": 0, "c1": 0, "f": 1, "h": 2}
        spec = _make_spec(signature)
        terms = [
            Term("h", (Term("f", (Term("c0", ()),)), Term("f", (Term("c0", ()),)))),
            Term("h", (Term("f", (Term("c0", ()),)), Term("c1", ()))),
            Term("h", (Term("c1", ()), Term("c0", ()))),
        ]
        snapshot = _make_snapshot(spec, terms, terms, terms)
        score_a = score_snapshot(spec, snapshot)
        score_b = score_snapshot(spec, snapshot)
        for left, right in ((score_a.train, score_b.train), (score_a.val, score_b.val), (score_a.test, score_b.test)):
            self.assertAlmostEqual(left.total_bits, left.theory_bits + left.data_bits, places=6)
            self.assertAlmostEqual(left.total_bits, right.total_bits, places=6)

    def test_rich_structural_benchmark_mode_is_deterministic(self) -> None:
        snapshot_a = build_digit_benchmark_world(BenchmarkConfig(max_n=64, eval_max_n=96, bases=(2, 10), focus_mode="rich_structural", seed=1))
        snapshot_b = build_digit_benchmark_world(BenchmarkConfig(max_n=64, eval_max_n=96, bases=(2, 10), focus_mode="rich_structural", seed=999))
        self.assertEqual(
            tuple(serialize(term) for term in snapshot_a.train.raw_terms[:10]),
            tuple(serialize(term) for term in snapshot_b.train.raw_terms[:10]),
        )
        self.assertEqual(snapshot_a.replay_metadata["focus_mode"], "rich_structural")

    def test_bridge_recursive_benchmark_is_deterministic_and_role_compatible(self) -> None:
        snapshot_a = build_digit_benchmark_world(BenchmarkConfig(digit_corpus="bridge_recursive", max_n=64, eval_max_n=96, focus_mode="rich_structural", seed=1))
        snapshot_b = build_digit_benchmark_world(BenchmarkConfig(digit_corpus="bridge_recursive", max_n=64, eval_max_n=96, focus_mode="rich_structural", seed=999))
        self.assertEqual(
            tuple(serialize(term) for term in snapshot_a.train.raw_terms[:10]),
            tuple(serialize(term) for term in snapshot_b.train.raw_terms[:10]),
        )
        self.assertEqual(snapshot_a.replay_metadata["benchmark_family"], "bridge_recursive")
        roles = snapshot_a.replay_metadata["benchmark_roles"]
        self.assertEqual(roles["sample_root"], ["sample"])
        self.assertEqual(roles["channel_root"], ["wrap"])
        self.assertEqual(roles["digit_list_cons"], ["cons"])

    def test_channel_list_bridge_is_deterministic_and_uses_digit_outer_shape(self) -> None:
        snapshot_a = build_digit_benchmark_world(BenchmarkConfig(digit_corpus="channel_list_bridge", max_n=64, eval_max_n=96, bases=(2, 10), focus_mode="rich", seed=1))
        snapshot_b = build_digit_benchmark_world(BenchmarkConfig(digit_corpus="channel_list_bridge", max_n=64, eval_max_n=96, bases=(2, 10), focus_mode="rich", seed=999))
        self.assertEqual(
            tuple(serialize(term) for term in snapshot_a.train.raw_terms[:10]),
            tuple(serialize(term) for term in snapshot_b.train.raw_terms[:10]),
        )
        self.assertEqual(snapshot_a.replay_metadata["benchmark_family"], "channel_list_bridge")
        roles = snapshot_a.replay_metadata["benchmark_roles"]
        self.assertEqual(roles["sample_root"], ["sample"])
        self.assertEqual(roles["channel_root"], ["chan"])
        self.assertIn("base_2", roles["base_tag"])
        self.assertIn("base_10", roles["base_tag"])

    def test_subtree_miner_recovers_active_macro_on_planted_world(self) -> None:
        signature = {"c0": 0, "c1": 0, "c2": 0, "c3": 0, "f": 1, "h": 2}
        spec = _make_spec(signature)
        repeated = Term("f", (Term("c0", ()),))
        variants = [
            Term("h", (repeated, repeated)),
            Term("h", (repeated, Term("c1", ()))),
            Term("h", (Term("c1", ()), Term("c0", ()))),
            Term("h", (Term("c2", ()), Term("c0", ()))),
            Term("h", (Term("c3", ()), Term("c0", ()))),
            Term("h", (Term("c2", ()), Term("c1", ()))),
        ]
        train = [variants[0] for _ in range(20)] + [variants[1] for _ in range(5)]
        for variant in variants[2:]:
            train.extend([variant for _ in range(5)])
        val = [variants[0] for _ in range(10)] + [variants[1] for _ in range(2)]
        for variant in variants[2:]:
            val.extend([variant for _ in range(2)])
        test = list(val)
        snapshot = _make_snapshot(spec, train, val, test)
        benchmark_snapshot, benchmark_val_bits, benchmark_test_bits = _benchmark_bits()
        parent = _score_world_state(
            spec,
            snapshot,
            cycle=0,
            benchmark_snapshot=benchmark_snapshot,
            benchmark_val_baseline=benchmark_val_bits,
            benchmark_test_baseline=benchmark_test_bits,
            active_edits=(),
            support_ratio=0.5,
            note_prefix="fixture",
            active_candidate=True,
        )
        self.assertIsNotNone(parent)
        proposals = propose_subtree_macros(spec, snapshot, max_candidates=8)
        target = next(edit for edit in proposals if isinstance(edit, AddMacro) and serialize(edit.pattern) == serialize(repeated))
        with mock.patch("prime_emergence.mmci.engine._replay_validation_gains", return_value=(1.0, 1.0)):
            child = _evaluate_edit_candidate(
                parent,
                target,
                cycle=1,
                benchmark_snapshot=benchmark_snapshot,
                benchmark_val_baseline=benchmark_val_bits,
                benchmark_test_baseline=benchmark_test_bits,
            )
        self.assertIsNotNone(child)
        self.assertTrue(child.active)
        self.assertGreater(child.val_gain, 0.0)

    def test_antiunify_miner_recovers_active_rule_on_planted_world(self) -> None:
        signature = {"c0": 0, "c1": 0, "c2": 0, "c3": 0, "f": 1, "g": 1}
        spec = _make_spec(signature)
        raw_variants = [
            Term("f", (Term("g", (Term("c0", ()),)),)),
            Term("f", (Term("c1", ()),)),
            Term("f", (Term("g", (Term("c2", ()),)),)),
            Term("f", (Term("c2", ()),)),
            Term("f", (Term("g", (Term("c3", ()),)),)),
            Term("f", (Term("c3", ()),)),
            Term("f", (Term("g", (Term("c1", ()),)),)),
            Term("f", (Term("c0", ()),)),
        ]
        raw_train = [raw_variants[0] for _ in range(60)]
        raw_val = [raw_variants[0] for _ in range(30)]
        raw_test = [raw_variants[0] for _ in range(30)]
        for variant in raw_variants[1:]:
            raw_train.extend([variant for _ in range(5)])
            raw_val.extend([variant for _ in range(2)])
            raw_test.extend([variant for _ in range(2)])
        normalized = {
            "train": [Term("f", (Term("c0", ()),)) for _ in range(60)]
            + [Term("f", (Term("c1", ()),)) for _ in range(5)]
            + [raw_variants[2] for _ in range(5)]
            + [raw_variants[3] for _ in range(5)]
            + [raw_variants[4] for _ in range(5)]
            + [raw_variants[5] for _ in range(5)]
            + [raw_variants[6] for _ in range(5)]
            + [raw_variants[7] for _ in range(5)],
            "val": [Term("f", (Term("c0", ()),)) for _ in range(30)]
            + [Term("f", (Term("c1", ()),)) for _ in range(2)]
            + [raw_variants[2] for _ in range(2)]
            + [raw_variants[3] for _ in range(2)]
            + [raw_variants[4] for _ in range(2)]
            + [raw_variants[5] for _ in range(2)]
            + [raw_variants[6] for _ in range(2)]
            + [raw_variants[7] for _ in range(2)],
            "test": [Term("f", (Term("c0", ()),)) for _ in range(30)]
            + [Term("f", (Term("c1", ()),)) for _ in range(2)]
            + [raw_variants[2] for _ in range(2)]
            + [raw_variants[3] for _ in range(2)]
            + [raw_variants[4] for _ in range(2)]
            + [raw_variants[5] for _ in range(2)]
            + [raw_variants[6] for _ in range(2)]
            + [raw_variants[7] for _ in range(2)],
        }
        traces = {
            "train": [("hidden_rule",) for _ in range(60)] + [() for _ in range(len(raw_train) - 60)],
            "val": [("hidden_rule",) for _ in range(30)] + [() for _ in range(len(raw_val) - 30)],
            "test": [("hidden_rule",) for _ in range(30)] + [() for _ in range(len(raw_test) - 30)],
        }
        snapshot = _make_snapshot(spec, raw_train, raw_val, raw_test, normalized=normalized, traces=traces)
        benchmark_snapshot, benchmark_val_bits, benchmark_test_bits = _benchmark_bits()
        parent = _score_world_state(
            spec,
            snapshot,
            cycle=0,
            benchmark_snapshot=benchmark_snapshot,
            benchmark_val_baseline=benchmark_val_bits,
            benchmark_test_baseline=benchmark_test_bits,
            active_edits=(),
            support_ratio=0.5,
            note_prefix="fixture",
            active_candidate=True,
        )
        self.assertIsNotNone(parent)
        proposals = propose_antiunify_rules(spec, snapshot, max_candidates=8, seed=7)
        target = next(edit for edit in proposals if isinstance(edit, AddRule) and "g c0" in serialize(edit.lhs))
        with mock.patch("prime_emergence.mmci.engine._replay_validation_gains", return_value=(1.0, 1.0)):
            child = _evaluate_edit_candidate(
                parent,
                target,
                cycle=1,
                benchmark_snapshot=benchmark_snapshot,
                benchmark_val_baseline=benchmark_val_bits,
                benchmark_test_baseline=benchmark_test_bits,
            )
        self.assertIsNotNone(child)
        self.assertTrue(child.active)
        self.assertGreater(child.val_gain, 0.0)


if __name__ == "__main__":
    unittest.main()
