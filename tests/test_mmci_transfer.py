from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prime_emergence.mmci.benchmark import BenchmarkConfig, build_digit_benchmark_world
from prime_emergence.mmci.edits import AddMacro, AddRule, AnonymousSchema, anonymize_edit
from prime_emergence.mmci.mdl import score_snapshot
from prime_emergence.mmci.proposers import HeuristicLatentBackend
from prime_emergence.mmci.terms import Term, Var
from prime_emergence.mmci.transfer import score_translated_edit, score_translated_world_edits
from prime_emergence.mmci.worlds import GenerationBudgets, SplitSnapshot, WorldSnapshot, WorldSpec


def _sample_term(base_symbol: str, digit_symbol: str) -> Term:
    return Term(
        "sample",
        (
            Term(
                "cons",
                (
                    Term(
                        "chan",
                        (
                            Term(base_symbol, ()),
                            Term("cons", (Term(digit_symbol, ()), Term("nil", ()))),
                        ),
                    ),
                    Term("nil", ()),
                ),
            ),
        ),
    )


def _make_structural_benchmark() -> WorldSnapshot:
    signature = {
        "sample": 1,
        "chan": 2,
        "cons": 2,
        "nil": 0,
        "base_2": 0,
        "tok_0": 0,
        "tok_1": 0,
    }
    spec = WorldSpec(
        world_id="structural_benchmark",
        signature=signature,
        precedence=("nil", "sample", "chan", "cons", "base_2", "tok_0", "tok_1"),
        root_weights={"sample": 1.0},
        seed_term_strategy="fixture",
        rules=(),
        macros=(),
        normalization_strategy="innermost_left_to_right",
        budgets=GenerationBudgets(train_size=48, val_size=24, test_size=24),
        seed=7,
        replay_group="fixture",
    )
    train_terms = tuple(_sample_term("base_2", "tok_0" if index % 2 == 0 else "tok_1") for index in range(48))
    val_terms = tuple(_sample_term("base_2", "tok_0" if index % 2 == 0 else "tok_1") for index in range(24))
    test_terms = tuple(_sample_term("base_2", "tok_0" if index % 2 == 0 else "tok_1") for index in range(24))
    split_train = SplitSnapshot("train", train_terms, train_terms, tuple(() for _ in train_terms), 0)
    split_val = SplitSnapshot("val", val_terms, val_terms, tuple(() for _ in val_terms), 0)
    split_test = SplitSnapshot("test", test_terms, test_terms, tuple(() for _ in test_terms), 0)
    metadata = {
        "benchmark_name": "fixture",
        "base_symbols": ["base_2"],
        "digit_symbols": ["tok_0", "tok_1"],
        "list_nil_symbol": "nil",
        "list_cons_symbol": "cons",
        "channel_symbol": "chan",
        "sample_symbol": "sample",
        "benchmark_roles": {
            "sample_root": ["sample"],
            "channel_root": ["chan"],
            "channel_list_cons": ["cons"],
            "digit_list_cons": ["cons"],
            "list_nil": ["nil"],
            "base_tag": ["base_2"],
            "digit_token": ["tok_0", "tok_1"],
            "generic_constructor": [],
        },
    }
    return WorldSnapshot(
        spec=spec,
        train=split_train,
        val=split_val,
        test=split_test,
        token_vocabulary=("sample", "chan", "cons", "nil", "base_2", "tok_0", "tok_1"),
        replay_metadata=metadata,
        valid=True,
        invalid_reason=None,
    )


def _make_bundle_benchmark() -> WorldSnapshot:
    signature = {
        "sample": 1,
        "chan": 2,
        "cons": 2,
        "nil": 0,
        "base_2": 0,
        "tok_1": 0,
    }
    spec = WorldSpec(
        world_id="bundle_benchmark",
        signature=signature,
        precedence=("nil", "sample", "chan", "cons", "base_2", "tok_1"),
        root_weights={"sample": 1.0},
        seed_term_strategy="fixture",
        rules=(),
        macros=(),
        normalization_strategy="innermost_left_to_right",
        budgets=GenerationBudgets(train_size=80, val_size=24, test_size=24),
        seed=13,
        replay_group="bundle_fixture",
    )
    term = _sample_term("base_2", "tok_1")
    train_terms = tuple(term for _ in range(80))
    val_terms = tuple(term for _ in range(24))
    test_terms = tuple(term for _ in range(24))
    metadata = {
        "benchmark_name": "bundle_fixture",
        "base_symbols": ["base_2"],
        "digit_symbols": ["tok_1"],
        "list_nil_symbol": "nil",
        "list_cons_symbol": "cons",
        "channel_symbol": "chan",
        "sample_symbol": "sample",
        "benchmark_roles": {
            "sample_root": ["sample"],
            "channel_root": ["chan"],
            "channel_list_cons": ["cons"],
            "digit_list_cons": ["cons"],
            "list_nil": ["nil"],
            "base_tag": ["base_2"],
            "digit_token": ["tok_1"],
            "generic_constructor": [],
        },
    }
    return WorldSnapshot(
        spec=spec,
        train=SplitSnapshot("train", train_terms, train_terms, tuple(() for _ in train_terms), 0),
        val=SplitSnapshot("val", val_terms, val_terms, tuple(() for _ in val_terms), 0),
        test=SplitSnapshot("test", test_terms, test_terms, tuple(() for _ in test_terms), 0),
        token_vocabulary=("sample", "chan", "cons", "nil", "base_2", "tok_1"),
        replay_metadata=metadata,
        valid=True,
        invalid_reason=None,
    )


class MMCITransferTests(unittest.TestCase):
    def test_benchmark_encoding_is_deterministic_across_requested_seeds(self) -> None:
        snapshot_a = build_digit_benchmark_world(BenchmarkConfig(max_n=64, bases=(2, 10), seed=1))
        snapshot_b = build_digit_benchmark_world(BenchmarkConfig(max_n=64, bases=(2, 10), seed=999))
        self.assertEqual(
            tuple(str(term) for term in snapshot_a.train.raw_terms[:20]),
            tuple(str(term) for term in snapshot_b.train.raw_terms[:20]),
        )
        self.assertEqual(score_snapshot(snapshot_a.spec, snapshot_a).val.total_bits, score_snapshot(snapshot_b.spec, snapshot_b).val.total_bits)

    def test_transferability_screen_rejects_constructor_collapse_before_beam(self) -> None:
        source_signature = {"c0": 0, "c1": 0, "f": 2, "g": 1}
        edit = AddRule(edit_id="rule_source", lhs=Term("f", (Var("x"), Var("y"))), rhs=Var("y"))
        schema = anonymize_edit(edit, source_signature)
        self.assertIsInstance(schema, AnonymousSchema)
        self.assertEqual(schema.transferability_class, "collapse_like_rule")

        benchmark = build_digit_benchmark_world(BenchmarkConfig(max_n=64, bases=(2, 10)))
        result = score_translated_edit(edit, source_signature, benchmark)
        self.assertFalse(result.valid)
        self.assertTrue(result.screened_out)
        self.assertEqual("constructor_to_variable", result.screen_reason)
        self.assertFalse(result.collapse_blocked)
        self.assertEqual((), result.target_edits)
        self.assertLess(schema.transferability_prior, 0.0)

    def test_structural_single_transfer_positive_after_translation(self) -> None:
        benchmark = _make_bundle_benchmark()
        source_signature = {"f": 1, "g": 2, "h": 2, "a": 0, "b": 0, "c": 0}
        edit = AddMacro(
            edit_id="macro_single_positive",
            symbol="m0",
            pattern=Term(
                "f",
                (
                    Term(
                        "g",
                        (
                            Term("h", (Term("a", ()), Term("g", (Term("b", ()), Term("c", ()))))),
                            Term("c", ()),
                        ),
                    ),
                ),
            ),
        )
        result = score_translated_edit(edit, source_signature, benchmark)
        self.assertTrue(result.valid)
        self.assertEqual("single", result.transfer_mode)
        self.assertFalse(result.screened_out)
        self.assertFalse(result.collapse_blocked)
        self.assertGreater(result.benchmark_val_gain, 0.0)
        self.assertEqual(("macro_single_positive",), result.source_edit_ids)
        self.assertEqual(1, len(result.target_edits))
        self.assertIsInstance(result.target_edits[0], AddMacro)
        self.assertEqual("sample", result.target_edits[0].pattern.symbol)
        self.assertTrue(result.placeholder_mappings)
        self.assertNotIn("f", result.placeholder_mappings[0].values())
        self.assertGreater(result.support_score, 0.0)
        self.assertGreater(result.structural_match_score, 0.0)
        self.assertGreater(result.translation_candidate_rank, 0)

    def test_bundle_transfer_can_be_positive_only_as_pair(self) -> None:
        benchmark = _make_bundle_benchmark()
        source_signature = {"f": 1, "g": 2, "h": 2, "a": 0, "b": 0, "c": 0}
        rule = AddRule(
            edit_id="rule_support_creator",
            lhs=Term(
                "f",
                (
                    Term(
                        "g",
                        (
                            Term("h", (Term("a", ()), Term("g", (Term("b", ()), Term("c", ()))))),
                            Term("c", ()),
                        ),
                    ),
                ),
            ),
            rhs=Term(
                "f",
                (
                    Term("g", (Term("h", (Term("a", ()), Term("c", ()))), Term("c", ()))),
                ),
            ),
        )
        macro = AddMacro(
            edit_id="macro_structural",
            symbol="m0",
            pattern=Term(
                "f",
                (
                    Term("g", (Term("h", (Term("a", ()), Term("c", ()))), Term("c", ()))),
                ),
            ),
        )
        best, rows = score_translated_world_edits((rule, macro), source_signature, benchmark, allow_triples=False)
        self.assertIsNotNone(best)
        self.assertTrue(best.valid)
        self.assertEqual("pair", best.transfer_mode)
        self.assertEqual(("macro_structural", "rule_support_creator"), tuple(sorted(best.source_edit_ids)))
        self.assertGreater(best.benchmark_val_gain, 0.0)
        single_rows = [row for row in rows if row.transfer_mode == "single"]
        screened_rows = [row for row in rows if row.transfer_mode == "screened"]
        self.assertGreaterEqual(len(single_rows), 1)
        self.assertTrue(any((not row.valid) for row in single_rows if row.source_edit_id == "rule_support_creator"))
        self.assertTrue(any(row.transfer_mode == "pair" and row.valid for row in rows))
        self.assertTrue(any(row.bundle_interaction_class in {"cross_level_structural", "mixed", "redundant_same_level"} for row in rows if row.transfer_mode == "pair"))
        self.assertTrue(
            any(row.source_edit_id == "macro_structural" and (row.screened_out or not row.valid) for row in rows if row.transfer_mode in {"single", "screened"})
        )

    def test_transferability_prior_prefers_recursive_macro_over_collapse_rule(self) -> None:
        source_signature = {"f": 1, "g": 2, "a": 0, "b": 0}
        collapse = anonymize_edit(AddRule("r0", Term("g", (Var("x"), Var("y"))), Var("y")), source_signature)
        macro = anonymize_edit(AddMacro("m0", "m0", Term("f", (Term("g", (Term("a", ()), Term("b", ()))),))), source_signature)
        self.assertGreater(macro.transferability_prior, collapse.transferability_prior)

    def test_digit_context_support_recognizes_channel_tail_near_match(self) -> None:
        benchmark = build_digit_benchmark_world(BenchmarkConfig(max_n=64, eval_max_n=96, bases=(2, 10), focus_mode="rich"))
        source_signature = {"f": 1, "g": 2, "h": 2, "a": 0, "b": 0, "c": 0}
        edit = AddMacro(
            edit_id="macro_digit_context",
            symbol="m0",
            pattern=Term(
                "f",
                (
                    Term(
                        "g",
                        (
                            Term("h", (Term("a", ()), Term("c", ()))),
                            Term("b", ()),
                        ),
                    ),
                ),
            ),
        )
        result = score_translated_edit(edit, source_signature, benchmark)
        self.assertGreaterEqual(result.context_support_score, 0.0)
        self.assertGreaterEqual(result.structural_match_score, 0.0)
        if result.target_edit is not None:
            self.assertGreaterEqual(result.translation_bits, 0.5)
            self.assertTrue(result.translation_family_id.startswith("macro:"))

    def test_transfer_result_emits_digit_context_fields(self) -> None:
        benchmark = _make_bundle_benchmark()
        source_signature = {"f": 1, "g": 2, "h": 2, "a": 0, "b": 0, "c": 0}
        edit = AddMacro(
            edit_id="macro_single_positive",
            symbol="m0",
            pattern=Term(
                "f",
                (
                    Term(
                        "g",
                        (
                            Term("h", (Term("a", ()), Term("g", (Term("b", ()), Term("c", ()))))),
                            Term("c", ()),
                        ),
                    ),
                ),
            ),
        )
        payload = score_translated_edit(edit, source_signature, benchmark).to_json()
        self.assertIn("exact_support_hits", payload)
        self.assertIn("context_support_hits", payload)
        self.assertIn("context_support_score", payload)
        self.assertIn("tail_match_depth", payload)
        self.assertIn("channel_context_match", payload)
        self.assertIn("translation_family_id", payload)

    def test_heuristic_latent_backend_filters_collapse_like_rules(self) -> None:
        benchmark = _make_structural_benchmark()
        backend = HeuristicLatentBackend()
        proposals = backend.propose(benchmark.spec, benchmark, (), max_candidates=12, seed=7)
        for proposal in proposals:
            if isinstance(proposal, AddRule):
                self.assertFalse(isinstance(proposal.rhs, Var))
                self.assertFalse(isinstance(proposal.rhs, Term) and not proposal.rhs.args and isinstance(proposal.lhs, Term) and proposal.lhs.args)


if __name__ == "__main__":
    unittest.main()
