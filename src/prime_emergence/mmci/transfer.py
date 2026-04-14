from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

from .benchmark import build_benchmark_world
from .edits import AddMacro, AddRule, AnonymousSchema, TheoryEdit, TransferResult, anonymize_edit, instantiate_schema_term
from .mdl import fit_mdl_model, score_split
from .terms import Node, Term, Var, iter_nodes, iter_terms, match, node_count, serialize
from .worlds import WorldSnapshot, WorldSpec, apply_edit, reanalyze_terms


@dataclass(frozen=True)
class TransferSearchConfig:
    beam_width: int = 64
    max_instantiations: int = 128
    single_edit_limit: int = 16
    pair_edit_limit: int = 8
    triple_edit_limit: int = 6
    per_edit_bundle_candidates: int = 8
    rule_support_min: int = 8
    macro_support_min_base: int = 16
    macro_support_min_ratio: float = 0.005
    structural_support_min: float = 0.08
    richer_eval_max_n: int | None = None


@dataclass(frozen=True)
class _TransferCandidate:
    source_edit_ids: tuple[str, ...]
    target_edits: tuple[TheoryEdit, ...]
    placeholder_mappings: tuple[dict[str, str], ...]
    translation_bits: float
    benchmark_val_gain: float
    benchmark_test_gain: float
    transfer_mode: str
    schema_class: str
    support_hits: int
    support_score: float
    structural_match_score: float
    translation_candidate_rank: int
    bundle_interaction_class: str
    exact_support_hits: int = 0
    context_support_hits: int = 0
    context_support_score: float = 0.0
    tail_match_depth: int = 0
    channel_context_match: bool = False
    translation_family_id: str = ""


def score_translated_edit(
    source_edit: TheoryEdit,
    source_signature: dict[str, int],
    benchmark_snapshot: WorldSnapshot | None = None,
    *,
    config: TransferSearchConfig | None = None,
) -> TransferResult:
    benchmark_snapshot = benchmark_snapshot or build_benchmark_world()
    config = config or TransferSearchConfig()
    baseline_val, baseline_test = _benchmark_baselines(benchmark_snapshot)
    result, _ = score_translated_world_edits(
        (source_edit,),
        source_signature,
        benchmark_snapshot,
        benchmark_val_baseline=baseline_val,
        benchmark_test_baseline=baseline_test,
        allow_triples=False,
        config=config,
    )
    if result is not None:
        return result
    return TransferResult(
        source_edit_id=getattr(source_edit, "edit_id", "unknown"),
        source_edit_ids=(getattr(source_edit, "edit_id", "unknown"),),
        target_edit=None,
        target_edits=(),
        translation_bits=0.0,
        benchmark_val_gain=0.0,
        benchmark_test_gain=0.0,
        valid=False,
        placeholder_mapping={},
        placeholder_mappings=(),
        notes="No transferable benchmark candidate found.",
    )


def score_translated_world_edits(
    source_edits: tuple[TheoryEdit, ...],
    source_signature: dict[str, int],
    benchmark_snapshot: WorldSnapshot | None = None,
    *,
    benchmark_val_baseline: float | None = None,
    benchmark_test_baseline: float | None = None,
    allow_triples: bool = False,
    config: TransferSearchConfig | None = None,
) -> tuple[TransferResult | None, tuple[TransferResult, ...]]:
    benchmark_snapshot = benchmark_snapshot or build_benchmark_world()
    config = config or TransferSearchConfig()
    baseline_val, baseline_test = _benchmark_baselines(
        benchmark_snapshot,
        benchmark_val_baseline=benchmark_val_baseline,
        benchmark_test_baseline=benchmark_test_baseline,
    )
    ranked_entries = _rank_source_edits(source_edits, source_signature)
    single_entries = ranked_entries[: config.single_edit_limit]
    summary_rows: list[TransferResult] = []
    candidate_bank: list[tuple[TheoryEdit, AnonymousSchema, tuple[_TransferCandidate, ...]]] = []
    for edit, schema in single_entries:
        summary, candidates = _enumerate_single_transfer_candidates(
            edit,
            schema,
            source_signature,
            benchmark_snapshot,
            baseline_val,
            baseline_test,
            config,
        )
        summary_rows.append(summary)
        if candidates:
            candidate_bank.append((edit, schema, candidates[: config.per_edit_bundle_candidates]))

    bundle_rows: list[TransferResult] = []
    pair_rows = _score_bundle_candidates(
        candidate_bank[: config.pair_edit_limit],
        benchmark_snapshot,
        baseline_val,
        baseline_test,
        bundle_size=2,
    )
    bundle_rows.extend(pair_rows)
    if allow_triples:
        bundle_rows.extend(
            _score_bundle_candidates(
                candidate_bank[: config.triple_edit_limit],
                benchmark_snapshot,
                baseline_val,
                baseline_test,
                bundle_size=3,
            )
        )

    rows = tuple(summary_rows + bundle_rows)
    valid_rows = [row for row in rows if row.valid]
    if valid_rows:
        best = max(
            valid_rows,
            key=lambda row: (
                row.benchmark_val_gain,
                row.benchmark_test_gain,
                -row.translation_bits,
                row.transfer_mode,
                row.source_edit_ids,
            ),
        )
        return best, rows
    fallback = max(rows, key=_result_priority, default=None)
    return fallback, rows


def _benchmark_baselines(
    benchmark_snapshot: WorldSnapshot,
    *,
    benchmark_val_baseline: float | None = None,
    benchmark_test_baseline: float | None = None,
) -> tuple[float, float]:
    if benchmark_val_baseline is not None and benchmark_test_baseline is not None:
        return float(benchmark_val_baseline), float(benchmark_test_baseline)
    baseline_model = fit_mdl_model(benchmark_snapshot.spec, benchmark_snapshot.train)
    baseline_val = score_split(baseline_model, benchmark_snapshot.val).total_bits
    baseline_test = score_split(baseline_model, benchmark_snapshot.test).total_bits
    return baseline_val, baseline_test


def _rank_source_edits(source_edits: tuple[TheoryEdit, ...], source_signature: dict[str, int]) -> list[tuple[TheoryEdit, AnonymousSchema]]:
    entries = [(edit, anonymize_edit(edit, source_signature)) for edit in source_edits if isinstance(edit, (AddRule, AddMacro))]
    return sorted(entries, key=lambda item: (_transferability_key(item[1]), getattr(item[0], "edit_id", "")))


def _transferability_key(schema: AnonymousSchema) -> tuple[int, int, int, str]:
    class_order = {
        "recursive_root_preserving_rule": 0,
        "root_preserving_rule": 1,
        "recursive_macro": 2,
        "macro_pattern": 3,
        "generic_rule": 4,
        "collapse_like_rule": 5,
    }
    return (
        class_order.get(schema.transferability_class, 99),
        -int(round(schema.transferability_prior * 1000.0)),
        -len(schema.recursive_slot_signature),
        -len(schema.variable_reuse_signature),
        schema.source_edit_id,
    )


def _enumerate_single_transfer_candidates(
    source_edit: TheoryEdit,
    schema: AnonymousSchema,
    source_signature: dict[str, int],
    benchmark_snapshot: WorldSnapshot,
    baseline_val: float,
    baseline_test: float,
    config: TransferSearchConfig,
) -> tuple[TransferResult, tuple[_TransferCandidate, ...]]:
    _ = source_signature
    if schema.kind not in {"rule", "macro"}:
        return (
            _result_from_fields(
                source_edit_ids=schema.source_edit_ids,
                target_edits=(),
                placeholder_mappings=(),
                translation_bits=0.0,
                benchmark_val_gain=0.0,
                benchmark_test_gain=0.0,
                transfer_mode="single",
                valid=False,
                notes=f"Unsupported transfer kind: {schema.kind}",
            ),
            (),
        )
    screened, screen_reason = _screen_schema(schema)
    if screened:
        return (
            _result_from_fields(
                source_edit_ids=schema.source_edit_ids,
                target_edits=(),
                placeholder_mappings=(),
                translation_bits=0.0,
                benchmark_val_gain=0.0,
                benchmark_test_gain=0.0,
                transfer_mode="screened",
                valid=False,
                notes="screened_out",
                screened_out=True,
                screen_reason=screen_reason,
            ),
            (),
        )

    best_blocked: TransferResult | None = None
    best_screened: TransferResult | None = None
    best_nonpositive: TransferResult | None = None
    positive_candidates: list[_TransferCandidate] = []
    fallback_candidates: list[_TransferCandidate] = []
    family_counts: dict[str, int] = {}
    role_hints = _placeholder_role_hints(schema, benchmark_snapshot.replay_metadata)
    for candidate_rank, (mapping, translation_bits) in enumerate(
        _beam_search_mappings(schema, benchmark_snapshot.spec, benchmark_snapshot.replay_metadata, role_hints, config),
        start=1,
    ):
        target_edit = _instantiate_target_edit(schema, mapping)
        if target_edit is None:
            continue
        allowed, blocked_reason = _validate_target_edit(target_edit, benchmark_snapshot.replay_metadata)
        if not allowed:
            candidate = _result_from_fields(
                source_edit_ids=schema.source_edit_ids,
                target_edits=(target_edit,),
                placeholder_mappings=(dict(mapping),),
                translation_bits=translation_bits,
                benchmark_val_gain=0.0,
                benchmark_test_gain=0.0,
                transfer_mode="single",
                valid=False,
                notes="collapse_blocked",
                collapse_blocked=True,
                blocked_reason=blocked_reason,
                schema_class=schema.transferability_class,
                translation_candidate_rank=candidate_rank,
                bundle_interaction_class="single",
            )
            if best_blocked is None or _result_priority(candidate) > _result_priority(best_blocked):
                best_blocked = candidate
            continue
        (
            enough_support,
            support_hits,
            support_score,
            structural_match_score,
            screen_reason,
            exact_support_hits,
            context_support_hits,
            context_support_score,
            tail_match_depth,
            channel_context_match,
        ) = _support_gate(
            target_edit,
            benchmark_snapshot,
            config,
        )
        translation_family_id = _translation_family_id(target_edit, benchmark_snapshot.replay_metadata)
        family_counts[translation_family_id] = family_counts.get(translation_family_id, 0) + 1
        adjusted_translation_bits = _adjust_translation_bits(
            translation_bits,
            translation_family_id=translation_family_id,
            family_count=family_counts[translation_family_id],
            benchmark_snapshot=benchmark_snapshot,
        )
        if not enough_support:
            fallback_candidates.append(
                _TransferCandidate(
                    source_edit_ids=schema.source_edit_ids,
                    target_edits=(target_edit,),
                    placeholder_mappings=(dict(mapping),),
                    translation_bits=adjusted_translation_bits,
                    benchmark_val_gain=0.0,
                    benchmark_test_gain=0.0,
                    transfer_mode="single",
                    schema_class=schema.transferability_class,
                    support_hits=support_hits,
                    support_score=support_score,
                    structural_match_score=structural_match_score,
                    translation_candidate_rank=candidate_rank,
                    bundle_interaction_class="single",
                    exact_support_hits=exact_support_hits,
                    context_support_hits=context_support_hits,
                    context_support_score=context_support_score,
                    tail_match_depth=tail_match_depth,
                    channel_context_match=channel_context_match,
                    translation_family_id=translation_family_id,
                )
            )
            candidate = _result_from_fields(
                source_edit_ids=schema.source_edit_ids,
                target_edits=(target_edit,),
                placeholder_mappings=(dict(mapping),),
                translation_bits=adjusted_translation_bits,
                benchmark_val_gain=0.0,
                benchmark_test_gain=0.0,
                transfer_mode="screened",
                valid=False,
                notes=f"screened_out:{support_hits}",
                screened_out=True,
                screen_reason=screen_reason,
                schema_class=schema.transferability_class,
                support_hits=support_hits,
                support_score=support_score,
                structural_match_score=structural_match_score,
                exact_support_hits=exact_support_hits,
                context_support_hits=context_support_hits,
                context_support_score=context_support_score,
                tail_match_depth=tail_match_depth,
                channel_context_match=channel_context_match,
                translation_candidate_rank=candidate_rank,
                translation_family_id=translation_family_id,
                bundle_interaction_class="single",
            )
            if best_screened is None or _result_priority(candidate) > _result_priority(best_screened):
                best_screened = candidate
            continue
        child_spec = apply_edit(benchmark_snapshot.spec, target_edit)
        if child_spec == benchmark_snapshot.spec:
            continue
        child_snapshot = _reanalyze_benchmark_snapshot(child_spec, benchmark_snapshot)
        if not child_snapshot.valid:
            continue
        model = fit_mdl_model(child_spec, child_snapshot.train)
        candidate_val = score_split(model, child_snapshot.val)
        candidate_test = score_split(model, child_snapshot.test)
        val_gain = baseline_val - candidate_val.total_bits - adjusted_translation_bits
        test_gain = baseline_test - candidate_test.total_bits - adjusted_translation_bits
        candidate = _TransferCandidate(
            source_edit_ids=schema.source_edit_ids,
            target_edits=(target_edit,),
            placeholder_mappings=(dict(mapping),),
            translation_bits=adjusted_translation_bits,
            benchmark_val_gain=val_gain,
            benchmark_test_gain=test_gain,
            transfer_mode="single",
            schema_class=schema.transferability_class,
            support_hits=support_hits,
            support_score=support_score,
            structural_match_score=structural_match_score,
            translation_candidate_rank=candidate_rank,
            bundle_interaction_class="single",
            exact_support_hits=exact_support_hits,
            context_support_hits=context_support_hits,
            context_support_score=context_support_score,
            tail_match_depth=tail_match_depth,
            channel_context_match=channel_context_match,
            translation_family_id=translation_family_id,
        )
        fallback_candidates.append(candidate)
        if val_gain > 0.0:
            positive_candidates.append(candidate)
        else:
            row = _result_from_candidate(candidate, notes="No positive benchmark transfer found.", valid=False)
            if best_nonpositive is None or _result_priority(row) > _result_priority(best_nonpositive):
                best_nonpositive = row

    if positive_candidates:
        positive_candidates.sort(key=lambda item: (-item.benchmark_val_gain, -item.benchmark_test_gain, item.translation_bits, _candidate_signature(item)))
        best = positive_candidates[0]
        return _result_from_candidate(best, notes="positive_transfer", valid=True), tuple(
            sorted(
                fallback_candidates,
                key=lambda item: (-item.benchmark_val_gain, -item.benchmark_test_gain, item.translation_bits, _candidate_signature(item)),
            )
        )
    if best_screened is not None:
            return best_screened, tuple(
                sorted(
                    fallback_candidates,
                    key=lambda item: (-item.benchmark_val_gain, -item.benchmark_test_gain, item.translation_bits, _candidate_signature(item)),
                )
            )
    if best_blocked is not None:
        return best_blocked, ()
    if best_nonpositive is not None:
        return best_nonpositive, tuple(
            sorted(
                fallback_candidates,
                key=lambda item: (-item.benchmark_val_gain, -item.benchmark_test_gain, item.translation_bits, _candidate_signature(item)),
            )
        )
    return (
        _result_from_fields(
            source_edit_ids=schema.source_edit_ids,
            target_edits=(),
            placeholder_mappings=(),
            translation_bits=0.0,
            benchmark_val_gain=0.0,
            benchmark_test_gain=0.0,
            transfer_mode="single",
            valid=False,
            notes="No positive benchmark transfer found.",
        ),
        (),
    )


def _score_bundle_candidates(
    candidate_bank: list[tuple[TheoryEdit, AnonymousSchema, tuple[_TransferCandidate, ...]]],
    benchmark_snapshot: WorldSnapshot,
    baseline_val: float,
    baseline_test: float,
    *,
    bundle_size: int,
) -> list[TransferResult]:
    bundle_rows: list[TransferResult] = []
    viable = [entry for entry in candidate_bank if entry[2]]
    for bundle_entries in itertools.combinations(viable, bundle_size):
        bundle_sources = tuple(getattr(entry[0], "edit_id", "") for entry in bundle_entries)
        best_row: TransferResult | None = None
        candidate_sets = [entry[2] for entry in bundle_entries]
        for selected in itertools.product(*candidate_sets):
            row = _score_bundle_choice(selected, bundle_sources, benchmark_snapshot, baseline_val, baseline_test)
            if row is None:
                continue
            if best_row is None or _result_priority(row) > _result_priority(best_row):
                best_row = row
        if best_row is not None:
            bundle_rows.append(best_row)
    return bundle_rows


def _score_bundle_choice(
    selected: tuple[_TransferCandidate, ...],
    bundle_sources: tuple[str, ...],
    benchmark_snapshot: WorldSnapshot,
    baseline_val: float,
    baseline_test: float,
) -> TransferResult | None:
    child_spec = benchmark_snapshot.spec
    target_edits: list[TheoryEdit] = []
    placeholder_mappings: list[dict[str, str]] = []
    translation_bits = math.log2(len(selected) + 1.0)
    support_hits = 0
    support_score = 0.0
    structural_match_score = 0.0
    for candidate in selected:
        translation_bits += candidate.translation_bits
        target_edits.extend(candidate.target_edits)
        placeholder_mappings.extend(candidate.placeholder_mappings)
        support_hits += candidate.support_hits
        support_score += candidate.support_score
        structural_match_score += candidate.structural_match_score
        for edit in candidate.target_edits:
            next_spec = apply_edit(child_spec, edit)
            child_spec = next_spec
    if child_spec == benchmark_snapshot.spec:
        return None
    child_snapshot = _reanalyze_benchmark_snapshot(child_spec, benchmark_snapshot)
    if not child_snapshot.valid:
        return None
    model = fit_mdl_model(child_spec, child_snapshot.train)
    candidate_val = score_split(model, child_snapshot.val)
    candidate_test = score_split(model, child_snapshot.test)
    val_gain = baseline_val - candidate_val.total_bits - translation_bits
    test_gain = baseline_test - candidate_test.total_bits - translation_bits
    bundle_interaction_class = _bundle_interaction_class(target_edits)
    return _result_from_fields(
        source_edit_ids=bundle_sources,
        target_edits=tuple(target_edits),
        placeholder_mappings=tuple(placeholder_mappings),
        translation_bits=translation_bits,
        benchmark_val_gain=max(0.0, val_gain),
        benchmark_test_gain=max(0.0, test_gain),
        transfer_mode={2: "pair", 3: "triple"}.get(len(selected), "bundle"),
        valid=val_gain > 0.0,
        notes="positive_bundle_transfer" if val_gain > 0.0 else "No positive benchmark transfer found.",
        schema_class="+".join(sorted({candidate.schema_class for candidate in selected})),
        support_hits=support_hits,
        support_score=support_score,
        structural_match_score=structural_match_score,
        translation_candidate_rank=min(candidate.translation_candidate_rank for candidate in selected),
        bundle_interaction_class=bundle_interaction_class,
    )


def _screen_schema(schema: AnonymousSchema) -> tuple[bool, str]:
    if schema.transferability_class == "collapse_like_rule":
        if schema.rhs_shape_class == "variable":
            return True, "constructor_to_variable"
        if schema.rhs_shape_class == "constant":
            return True, "constructor_to_constant"
        return True, "arity_dropping_constructor_collapse"
    if schema.kind == "macro" and isinstance(schema.pattern, Term) and all(isinstance(arg, Var) for arg in schema.pattern.args):
        if schema.placeholder_arities.get(schema.pattern.symbol, 0) in {1, 2}:
            return True, "macro_root_only_pattern"
    return False, ""


def _beam_search_mappings(
    schema: AnonymousSchema,
    target_spec: WorldSpec,
    metadata: dict[str, object],
    role_hints: dict[str, set[str]],
    config: TransferSearchConfig,
) -> list[tuple[dict[str, str], float]]:
    placeholders = sorted(schema.placeholder_arities.items(), key=lambda item: (_placeholder_priority(schema, role_hints, item[0]), item[0]))
    arity_groups: dict[int, list[str]] = {}
    for symbol, arity in sorted(target_spec.signature.items()):
        arity_groups.setdefault(int(arity), []).append(symbol)

    beams: list[tuple[dict[str, str], float]] = [({}, 0.0)]
    for placeholder, arity in placeholders:
        candidates = _candidate_symbols_for_placeholder(placeholder, int(arity), arity_groups, role_hints, metadata)
        next_beams: list[tuple[dict[str, str], float]] = []
        for mapping, bits in beams:
            used_targets = set(mapping.values())
            for index, symbol in enumerate(candidates):
                if symbol in used_targets:
                    continue
                next_mapping = dict(mapping)
                next_mapping[placeholder] = symbol
                next_bits = bits + math.log2(max(2, len(candidates))) + math.log2(index + 2)
                next_beams.append((next_mapping, next_bits))
        next_beams.sort(key=lambda item: (_mapping_penalty(item[0], schema, metadata, role_hints), item[1], sorted(item[0].items())))
        beams = next_beams[: config.beam_width]

    valid: list[tuple[dict[str, str], float]] = []
    for mapping, bits in beams:
        if len(valid) >= config.max_instantiations:
            break
        if _mapping_is_list_safe(schema, mapping, metadata):
            valid.append((mapping, bits))
    return valid


def _placeholder_priority(schema: AnonymousSchema, role_hints: dict[str, set[str]], placeholder: str) -> tuple[int, int]:
    recursive = 0 if placeholder in _recursive_placeholders(schema) else 1
    structural = 0 if role_hints.get(placeholder) else 1
    return recursive, structural


def _candidate_symbols_for_placeholder(
    placeholder: str,
    arity: int,
    arity_groups: dict[int, list[str]],
    role_hints: dict[str, set[str]],
    metadata: dict[str, object],
) -> list[str]:
    candidates = list(arity_groups.get(arity, []))
    if not candidates:
        return candidates
    hinted_roles = role_hints.get(placeholder, set())
    hinted_symbols = _symbols_for_roles(hinted_roles, metadata)
    if hinted_symbols:
        filtered = [symbol for symbol in candidates if symbol in hinted_symbols]
        if filtered:
            return filtered
    return candidates


def _placeholder_role_hints(schema: AnonymousSchema, metadata: dict[str, object]) -> dict[str, set[str]]:
    hints: dict[str, set[str]] = {placeholder: set() for placeholder in schema.placeholder_arities}
    for node in (schema.lhs, schema.pattern):
        if isinstance(node, Term):
            root_roles = _root_roles_for_node(node, schema)
            _collect_role_hints(node, root_roles, hints, metadata)
    if isinstance(schema.rhs, Term):
        rhs_roles = _root_roles_for_node(schema.rhs, schema)
        if schema.root_preserving and isinstance(schema.lhs, Term):
            rhs_roles |= _root_roles_for_node(schema.lhs, schema)
        _collect_role_hints(schema.rhs, rhs_roles, hints, metadata)
    return hints


def _root_roles_for_node(node: Term, schema: AnonymousSchema) -> set[str]:
    arity = schema.placeholder_arities.get(node.symbol, len(node.args))
    if arity == 1:
        return {"sample_root"}
    if arity == 2:
        if node.symbol in _recursive_placeholders(schema) or _has_recursive_child(node):
            return {"channel_list_cons", "digit_list_cons"}
        if schema.root_preserving:
            return {"channel_root", "generic_constructor"}
        return {"channel_root", "channel_list_cons", "digit_list_cons", "generic_constructor"}
    if arity == 0:
        return {"base_tag", "digit_token", "list_nil"}
    return {"generic_constructor"}


def _collect_role_hints(node: Node, roles: set[str], hints: dict[str, set[str]], metadata: dict[str, object]) -> None:
    if not isinstance(node, Term):
        return
    if node.symbol in hints:
        hints[node.symbol].update(roles)
    child_roles = _child_role_hints(roles, node, metadata)
    for index, child in enumerate(node.args):
        _collect_role_hints(child, child_roles.get(index, {"generic_constructor"}), hints, metadata)


def _child_role_hints(roles: set[str], node: Term, metadata: dict[str, object]) -> dict[int, set[str]]:
    _ = metadata
    if "sample_root" in roles:
        return {0: {"channel_list_cons"}}
    if "channel_root" in roles:
        return {
            0: {"base_tag"},
            1: {"digit_list_cons", "list_nil"},
        }
    if "channel_list_cons" in roles:
        return {
            0: {"channel_root"},
            1: {"channel_list_cons", "list_nil"},
        }
    if "digit_list_cons" in roles:
        return {
            0: {"digit_token"},
            1: {"digit_list_cons", "list_nil"},
        }
    generic_roles = {"generic_constructor"}
    if len(node.args) == 2:
        return {0: generic_roles, 1: generic_roles}
    if len(node.args) == 1:
        return {0: generic_roles}
    return {}


def _symbols_for_roles(roles: set[str], metadata: dict[str, object]) -> set[str]:
    benchmark_roles = metadata.get("benchmark_roles") or {}
    symbols: set[str] = set()
    for role in roles:
        for symbol in benchmark_roles.get(role, []):
            symbols.add(str(symbol))
    return symbols


def _instantiate_target_edit(schema: AnonymousSchema, mapping: dict[str, str]) -> TheoryEdit | None:
    if schema.kind == "rule":
        lhs = instantiate_schema_term(schema.lhs, mapping)
        rhs = instantiate_schema_term(schema.rhs, mapping)
        if lhs is None or rhs is None:
            return None
        return AddRule(edit_id=f"xfer_{schema.source_edit_id}", lhs=lhs, rhs=rhs)
    if schema.kind == "macro":
        pattern = instantiate_schema_term(schema.pattern, mapping)
        if pattern is None or not isinstance(pattern, Term):
            return None
        return AddMacro(edit_id=f"xfer_{schema.source_edit_id}", symbol=f"mx_{schema.source_edit_id}", pattern=pattern)
    return None


def _validate_target_edit(target_edit: TheoryEdit, metadata: dict[str, object]) -> tuple[bool, str]:
    if isinstance(target_edit, AddMacro):
        return True, ""
    if not isinstance(target_edit, AddRule):
        return True, ""
    if not isinstance(target_edit.lhs, Term):
        return True, ""
    sample_symbol = str(metadata.get("sample_symbol"))
    channel_symbol = str(metadata.get("channel_symbol"))
    cons_symbol = str(metadata.get("list_cons_symbol"))
    structural_roots = {sample_symbol, channel_symbol, cons_symbol}
    if target_edit.lhs.symbol not in structural_roots:
        return True, ""
    rhs = target_edit.rhs
    if target_edit.lhs.symbol == sample_symbol:
        if not isinstance(rhs, Term) or rhs.symbol != sample_symbol:
            return False, "collapse_sample_structure"
        return True, ""
    if target_edit.lhs.symbol == channel_symbol:
        if not isinstance(rhs, Term) or rhs.symbol != channel_symbol:
            return False, "collapse_channel_structure"
        return True, ""
    if target_edit.lhs.symbol == cons_symbol:
        if isinstance(rhs, Var):
            return False, "collapse_cons_to_variable"
        if not isinstance(rhs, Term):
            return False, "collapse_cons_structure"
        if rhs.symbol != cons_symbol:
            if not rhs.args:
                return False, "collapse_cons_to_constant"
            return False, "collapse_cons_structure"
        return True, ""
    return True, ""


def _support_gate(
    target_edit: TheoryEdit,
    benchmark_snapshot: WorldSnapshot,
    config: TransferSearchConfig,
) -> tuple[bool, int, float, float, str, int, int, float, int, bool]:
    if isinstance(target_edit, AddRule):
        support_hits, support_score, structural_match_score = _rule_support_metrics(target_edit.lhs, benchmark_snapshot.val.normalized_terms)
        if support_hits < config.rule_support_min and support_score < config.structural_support_min:
            return False, support_hits, support_score, structural_match_score, "insufficient_benchmark_rule_support", support_hits, 0, 0.0, 0, False
        return True, support_hits, support_score, structural_match_score, "", support_hits, 0, 0.0, 0, False
    if isinstance(target_edit, AddMacro):
        threshold = max(config.macro_support_min_base, int(math.ceil(config.macro_support_min_ratio * benchmark_snapshot.val.size)))
        exact_hits, support_score, structural_match_score = _macro_support_metrics(target_edit.pattern, benchmark_snapshot.val.normalized_terms)
        context_hits, context_score, tail_match_depth, channel_context_match = _digit_context_support_metrics(
            target_edit.pattern,
            benchmark_snapshot.val.normalized_terms,
            benchmark_snapshot.replay_metadata,
        )
        effective_score = max(support_score, context_score)
        enough_exact = exact_hits >= threshold
        enough_context = context_hits > 0 and context_score >= max(config.structural_support_min, 0.35) and structural_match_score >= 0.7
        if not enough_exact and not enough_context:
            return False, exact_hits, effective_score, structural_match_score, "insufficient_benchmark_macro_support", exact_hits, context_hits, context_score, tail_match_depth, channel_context_match
        return True, exact_hits, effective_score, structural_match_score, "", exact_hits, context_hits, context_score, tail_match_depth, channel_context_match
    return True, 0, 0.0, 0.0, "", 0, 0, 0.0, 0, False


def _rule_support_hits(lhs: Node, nodes: tuple[Node, ...]) -> int:
    hits = 0
    for node in nodes:
        if any(match(lhs, subterm) is not None for subterm in iter_terms(node)):
            hits += 1
    return hits


def _macro_support_hits(pattern: Term, nodes: tuple[Node, ...]) -> int:
    return sum(1 for node in nodes if _contains_exact_subterm(node, pattern))


def _rule_support_metrics(lhs: Node, nodes: tuple[Node, ...]) -> tuple[int, float, float]:
    hits = _rule_support_hits(lhs, nodes)
    scores = [_best_structural_match(lhs, node) for node in nodes]
    structural = max(scores, default=0.0)
    average = (sum(scores) / float(max(1, len(scores)))) if scores else 0.0
    return hits, max(average, structural), structural


def _macro_support_metrics(pattern: Term, nodes: tuple[Node, ...]) -> tuple[int, float, float]:
    hits = _macro_support_hits(pattern, nodes)
    scores = [_best_structural_match(pattern, node) for node in nodes]
    structural = max(scores, default=0.0)
    average = (sum(scores) / float(max(1, len(scores)))) if scores else 0.0
    return hits, max(average, structural), structural


def _digit_context_support_metrics(
    pattern: Term,
    nodes: tuple[Node, ...],
    metadata: dict[str, object],
) -> tuple[int, float, int, bool]:
    if str(metadata.get("benchmark_family") or metadata.get("benchmark_name")) != "digits":
        return 0, 0.0, 0, False
    if not isinstance(pattern, Term) or pattern.symbol != str(metadata.get("channel_symbol")) or len(pattern.args) != 2:
        return 0, 0.0, 0, False
    base_symbol = pattern.args[0].symbol if isinstance(pattern.args[0], Term) else ""
    target_tail = pattern.args[1]
    hits = 0
    best_score = 0.0
    best_depth = 0
    matched_channel = False
    for node in nodes:
        for subterm in iter_terms(node):
            if not isinstance(subterm, Term) or subterm.symbol != str(metadata.get("channel_symbol")) or len(subterm.args) != 2:
                continue
            if not isinstance(subterm.args[0], Term) or subterm.args[0].symbol != base_symbol:
                continue
            matched_channel = True
            score, depth = _digit_tail_context_match(target_tail, subterm.args[1], metadata)
            best_score = max(best_score, score)
            best_depth = max(best_depth, depth)
            if score >= 0.72:
                hits += 1
    context_score = min(1.0, best_score + (0.05 if matched_channel and best_depth > 0 else 0.0))
    return hits, context_score, best_depth, matched_channel


def _digit_tail_context_match(target_tail: Node, candidate_tail: Node, metadata: dict[str, object]) -> tuple[float, int]:
    list_nil = str(metadata.get("list_nil_symbol"))
    target_tokens = _flatten_digit_list(target_tail, list_nil)
    candidate_tokens = _flatten_digit_list(candidate_tail, list_nil)
    if target_tokens is None or candidate_tokens is None:
        return 0.0, 0
    if not target_tokens and not candidate_tokens:
        return 1.0, 0
    if not target_tokens:
        return (0.76 if len(candidate_tokens) <= 2 else 0.68), 0
    max_depth = min(len(target_tokens), len(candidate_tokens), 3)
    best = 0.0
    best_depth = 0
    for depth in range(1, max_depth + 1):
        if target_tokens[-depth:] == candidate_tokens[-depth:]:
            score = 0.72 + (0.08 * depth)
            if score > best:
                best = score
                best_depth = depth
    if target_tokens and candidate_tokens and target_tokens[-1] == candidate_tokens[-1]:
        best = max(best, 0.7)
        best_depth = max(best_depth, 1)
    return min(best, 0.98), best_depth


def _flatten_digit_list(node: Node, nil_symbol: str) -> list[str] | None:
    if isinstance(node, Term) and node.symbol == nil_symbol and not node.args:
        return []
    if not isinstance(node, Term) or node.symbol != "cons" or len(node.args) != 2:
        return None
    head, tail = node.args
    if not isinstance(head, Term) or head.args:
        return None
    tail_tokens = _flatten_digit_list(tail, nil_symbol)
    if tail_tokens is None:
        return None
    return [head.symbol] + tail_tokens


def _translation_family_id(target_edit: TheoryEdit, metadata: dict[str, object]) -> str:
    list_nil = str(metadata.get("list_nil_symbol"))
    channel_symbol = str(metadata.get("channel_symbol"))
    if isinstance(target_edit, AddMacro):
        pattern = target_edit.pattern
        if isinstance(pattern, Term) and pattern.symbol == channel_symbol and len(pattern.args) == 2 and isinstance(pattern.args[0], Term):
            tail_tokens = _flatten_digit_list(pattern.args[1], list_nil)
            tail_kind = "nil" if tail_tokens == [] else "tail"
            return f"macro:{channel_symbol}:{pattern.args[0].symbol}:{tail_kind}"
        return f"macro:{pattern.symbol}"
    if isinstance(target_edit, AddRule) and isinstance(target_edit.lhs, Term):
        return f"rule:{target_edit.lhs.symbol}"
    return "generic"


def _adjust_translation_bits(
    translation_bits: float,
    *,
    translation_family_id: str,
    family_count: int,
    benchmark_snapshot: WorldSnapshot,
) -> float:
    _ = translation_family_id
    if str(benchmark_snapshot.replay_metadata.get("benchmark_family") or benchmark_snapshot.replay_metadata.get("benchmark_name")) != "digits":
        return translation_bits
    reduction = 0.35 * math.log2(max(1.0, float(family_count)))
    return max(0.5, translation_bits - reduction)


def _contains_exact_subterm(node: Node, target: Node) -> bool:
    if node == target:
        return True
    if isinstance(node, Term):
        return any(_contains_exact_subterm(child, target) for child in node.args)
    return False


def _reanalyze_benchmark_snapshot(spec: WorldSpec, snapshot: WorldSnapshot) -> WorldSnapshot:
    train = reanalyze_terms(spec, "train", snapshot.train.raw_terms)
    val = reanalyze_terms(spec, "val", snapshot.val.raw_terms)
    test = reanalyze_terms(spec, "test", snapshot.test.raw_terms)
    total_terms = max(1, train.size + val.size + test.size)
    step_cap_ratio = float(train.hit_step_cap + val.hit_step_cap + test.hit_step_cap) / float(total_terms)
    return WorldSnapshot(
        spec=spec,
        train=train,
        val=val,
        test=test,
        token_vocabulary=snapshot.token_vocabulary,
        replay_metadata=dict(snapshot.replay_metadata),
        valid=step_cap_ratio <= 0.01,
        invalid_reason=None if step_cap_ratio <= 0.01 else f"step_cap_ratio>{step_cap_ratio:.4f}",
    )


def _mapping_penalty(
    mapping: dict[str, str],
    schema: AnonymousSchema,
    metadata: dict[str, object],
    role_hints: dict[str, set[str]],
) -> tuple[int, int, int, int, tuple[tuple[str, str], ...]]:
    structural = {
        str(metadata.get("sample_symbol")),
        str(metadata.get("channel_symbol")),
        str(metadata.get("list_cons_symbol")),
        str(metadata.get("list_nil_symbol")),
    }
    role_matches = sum(1 for placeholder, symbol in mapping.items() if symbol in _symbols_for_roles(role_hints.get(placeholder, set()), metadata))
    mapped_structural = sum(1 for target in mapping.values() if target in structural)
    recursive_bonus = sum(1 for placeholder in _recursive_placeholders(schema) if mapping.get(placeholder) == str(metadata.get("list_cons_symbol")))
    mapped_nil = sum(1 for target in mapping.values() if target == str(metadata.get("list_nil_symbol")))
    sample_symbol = str(metadata.get("sample_symbol"))
    channel_symbol = str(metadata.get("channel_symbol"))
    erased_roots = sum(1 for target in mapping.values() if target in {sample_symbol, channel_symbol} and not schema.root_preserving)
    return (-role_matches, -recursive_bonus, -mapped_structural, erased_roots, mapped_nil, tuple(sorted(mapping.items())))


def _mapping_is_list_safe(schema: AnonymousSchema, mapping: dict[str, str], metadata: dict[str, object]) -> bool:
    nodes = [instantiate_schema_term(schema.lhs, mapping), instantiate_schema_term(schema.rhs, mapping), instantiate_schema_term(schema.pattern, mapping)]
    for node in nodes:
        if node is None:
            continue
        if not _possible_sorts(node, metadata):
            return False
        if not _preserves_benchmark_structure(node, metadata):
            return False
    return True


def _preserves_benchmark_structure(node: Node, metadata: dict[str, object]) -> bool:
    if not isinstance(node, Term):
        return False
    sample_symbol = str(metadata.get("sample_symbol"))
    channel_symbol = str(metadata.get("channel_symbol"))
    cons_symbol = str(metadata.get("list_cons_symbol"))
    nil_symbol = str(metadata.get("list_nil_symbol"))
    if node.symbol == sample_symbol:
        if len(node.args) != 1 or not isinstance(node.args[0], Term) or node.args[0].symbol != cons_symbol:
            return False
    if node.symbol == channel_symbol:
        if len(node.args) != 2:
            return False
    if node.symbol == cons_symbol:
        head, tail = node.args
        if isinstance(head, Term) and head.symbol == channel_symbol:
            return isinstance(tail, Term) and tail.symbol in {cons_symbol, nil_symbol}
        if isinstance(head, Term) and head.symbol in set(str(item) for item in metadata.get("digit_symbols", [])):
            return isinstance(tail, Term) and tail.symbol in {cons_symbol, nil_symbol}
    if node.symbol == channel_symbol and len(node.args) == 2:
        tail = node.args[1]
        return isinstance(tail, Term) and tail.symbol in {cons_symbol, nil_symbol}
    return True


def _possible_sorts(node: Node, metadata: dict[str, object]) -> set[str]:
    if isinstance(node, Var):
        return {"generic", "channel_list", "channel", "base_tag", "digit_list", "digit_token"}
    symbol = node.symbol
    nil_symbol = str(metadata.get("list_nil_symbol"))
    cons_symbol = str(metadata.get("list_cons_symbol"))
    channel_symbol = str(metadata.get("channel_symbol"))
    sample_symbol = str(metadata.get("sample_symbol"))
    base_symbols = set(str(item) for item in metadata.get("base_symbols", []))
    digit_symbols = set(str(item) for item in metadata.get("digit_symbols", []))
    if symbol == nil_symbol:
        return {"generic", "channel_list", "digit_list"}
    if symbol == sample_symbol and len(node.args) == 1:
        child_sorts = _possible_sorts(node.args[0], metadata)
        if "channel_list" in child_sorts:
            return {"generic"}
        return set()
    if symbol == channel_symbol and len(node.args) == 2:
        left_sorts = _possible_sorts(node.args[0], metadata)
        right_sorts = _possible_sorts(node.args[1], metadata)
        if "base_tag" in left_sorts and "digit_list" in right_sorts:
            return {"generic", "channel"}
        return set()
    if symbol == cons_symbol and len(node.args) == 2:
        head_sorts = _possible_sorts(node.args[0], metadata)
        tail_sorts = _possible_sorts(node.args[1], metadata)
        sorts: set[str] = {"generic"}
        if "channel" in head_sorts and "channel_list" in tail_sorts:
            sorts.add("channel_list")
        if "digit_token" in head_sorts and "digit_list" in tail_sorts:
            sorts.add("digit_list")
        return sorts if len(sorts) > 1 else set()
    if symbol in base_symbols and not node.args:
        return {"generic", "base_tag"}
    if symbol in digit_symbols and not node.args:
        return {"generic", "digit_token"}
    if not node.args:
        return {"generic"}
    return set()


def _recursive_placeholders(schema: AnonymousSchema) -> set[str]:
    placeholders: set[str] = set()
    if isinstance(schema.lhs, Term):
        placeholders.add(schema.lhs.symbol)
    if isinstance(schema.pattern, Term):
        placeholders.add(schema.pattern.symbol)
    return {
        placeholder
        for placeholder in placeholders
        if placeholder in schema.placeholder_arities and any(slot.startswith("1") for slot in schema.recursive_slot_signature)
    }


def _has_recursive_child(node: Term) -> bool:
    return any(isinstance(child, Term) and child.symbol == node.symbol for child in node.args)


def _candidate_signature(candidate: _TransferCandidate) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return (
        tuple(serialize(edit.lhs) if isinstance(edit, AddRule) else serialize(edit.pattern) for edit in candidate.target_edits if isinstance(edit, (AddRule, AddMacro))),
        tuple(sorted(candidate.source_edit_ids)),
    )


def _best_structural_match(target: Node, node: Node) -> float:
    best = 0.0
    for subterm in iter_terms(node):
        score = _structural_match_score(target, subterm)
        if score > best:
            best = score
    return best


def _structural_match_score(left: Node, right: Node) -> float:
    left_root = serialize(left) if not isinstance(left, Term) else left.symbol
    right_root = serialize(right) if not isinstance(right, Term) else right.symbol
    root_bonus = 1.0 if left_root == right_root else 0.0
    left_reuse = len(_variable_signature_from_node(left))
    right_reuse = len(_variable_signature_from_node(right))
    reuse_bonus = 1.0 - (abs(left_reuse - right_reuse) / float(max(1, left_reuse, right_reuse)))
    left_shape = _shape_signature(left)
    right_shape = _shape_signature(right)
    shared = len(set(left_shape).intersection(right_shape))
    total = len(set(left_shape).union(right_shape)) or 1
    shape_bonus = float(shared) / float(total)
    return (0.5 * root_bonus) + (0.3 * shape_bonus) + (0.2 * reuse_bonus)


def _shape_signature(node: Node, *, prefix: tuple[int, ...] = ()) -> tuple[str, ...]:
    if isinstance(node, Var):
        return ("V:" + ".".join(str(p) for p in prefix),)
    if not isinstance(node, Term):
        return ("N:" + ".".join(str(p) for p in prefix),)
    current = ("T:" + ".".join(str(p) for p in prefix) + f":{len(node.args)}",)
    children: list[str] = []
    for index, child in enumerate(node.args):
        children.extend(_shape_signature(child, prefix=prefix + (index,)))
    return current + tuple(children)


def _variable_signature_from_node(node: Node) -> tuple[tuple[str, int], ...]:
    counts: dict[str, int] = {}
    for item in iter_nodes(node):
        if isinstance(item, Var):
            counts[item.name] = counts.get(item.name, 0) + 1
    return tuple(sorted(counts.items()))


def _bundle_interaction_class(target_edits: list[TheoryEdit]) -> str:
    roots: list[str] = []
    for edit in target_edits:
        if isinstance(edit, AddRule) and isinstance(edit.lhs, Term):
            roots.append(edit.lhs.symbol)
        elif isinstance(edit, AddMacro):
            roots.append(edit.pattern.symbol)
    unique = len(set(roots))
    if unique <= 1:
        return "redundant_same_level"
    if len(set(roots).intersection({"sample", "chan", "cons"})) >= 2:
        return "cross_level_structural"
    return "mixed"


def _result_priority(result: TransferResult) -> tuple[int, float, float, float, str, tuple[str, ...]]:
    state_rank = 3 if result.valid else 2 if result.screened_out else 1 if result.collapse_blocked else 0
    return (
        state_rank,
        result.benchmark_val_gain,
        result.benchmark_test_gain,
        -result.translation_bits,
        result.transfer_mode,
        result.source_edit_ids,
    )


def _result_from_candidate(candidate: _TransferCandidate, *, notes: str, valid: bool) -> TransferResult:
    return _result_from_fields(
        source_edit_ids=candidate.source_edit_ids,
        target_edits=candidate.target_edits,
        placeholder_mappings=candidate.placeholder_mappings,
        translation_bits=candidate.translation_bits,
        benchmark_val_gain=max(0.0, candidate.benchmark_val_gain),
        benchmark_test_gain=max(0.0, candidate.benchmark_test_gain),
        transfer_mode=candidate.transfer_mode,
        valid=valid,
        notes=notes,
        schema_class=candidate.schema_class,
        support_hits=candidate.support_hits,
        exact_support_hits=candidate.exact_support_hits,
        context_support_hits=candidate.context_support_hits,
        support_score=candidate.support_score,
        context_support_score=candidate.context_support_score,
        structural_match_score=candidate.structural_match_score,
        tail_match_depth=candidate.tail_match_depth,
        channel_context_match=candidate.channel_context_match,
        translation_candidate_rank=candidate.translation_candidate_rank,
        translation_family_id=candidate.translation_family_id,
        bundle_interaction_class=candidate.bundle_interaction_class,
    )


def _result_from_fields(
    *,
    source_edit_ids: tuple[str, ...],
    target_edits: tuple[TheoryEdit, ...],
    placeholder_mappings: tuple[dict[str, str], ...],
    translation_bits: float,
    benchmark_val_gain: float,
    benchmark_test_gain: float,
    transfer_mode: str,
    valid: bool,
    notes: str,
    screened_out: bool = False,
    screen_reason: str = "",
    collapse_blocked: bool = False,
    blocked_reason: str = "",
    schema_class: str = "",
    support_hits: int = 0,
    exact_support_hits: int = 0,
    context_support_hits: int = 0,
    support_score: float = 0.0,
    context_support_score: float = 0.0,
    structural_match_score: float = 0.0,
    tail_match_depth: int = 0,
    channel_context_match: bool = False,
    translation_candidate_rank: int = 0,
    translation_family_id: str = "",
    bundle_interaction_class: str = "single",
) -> TransferResult:
    source_edit_id = "+".join(source_edit_ids) if source_edit_ids else ""
    target_edit = target_edits[0] if (transfer_mode == "single" and len(target_edits) == 1) else None
    placeholder_mapping = dict(placeholder_mappings[0]) if placeholder_mappings else {}
    return TransferResult(
        source_edit_id=source_edit_id,
        source_edit_ids=source_edit_ids,
        target_edit=target_edit,
        target_edits=target_edits,
        translation_bits=float(translation_bits),
        benchmark_val_gain=float(benchmark_val_gain),
        benchmark_test_gain=float(benchmark_test_gain),
        valid=bool(valid),
        placeholder_mapping=placeholder_mapping,
        placeholder_mappings=placeholder_mappings,
        notes=notes,
        transfer_mode=transfer_mode,
        screened_out=screened_out,
        screen_reason=screen_reason,
        collapse_blocked=collapse_blocked,
        blocked_reason=blocked_reason,
        schema_class=schema_class,
        support_hits=int(support_hits),
        exact_support_hits=int(exact_support_hits),
        context_support_hits=int(context_support_hits),
        support_score=float(support_score),
        context_support_score=float(context_support_score),
        structural_match_score=float(structural_match_score),
        tail_match_depth=int(tail_match_depth),
        channel_context_match=bool(channel_context_match),
        translation_candidate_rank=int(translation_candidate_rank),
        translation_family_id=translation_family_id,
        bundle_interaction_class=bundle_interaction_class,
    )
