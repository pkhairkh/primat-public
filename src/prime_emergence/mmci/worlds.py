from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable

import numpy as np

from prime_emergence.utils import np_seed

from .edits import AddMacro, AddRule, AddSymbol, RetireEdit, TheoryEdit
from .terms import (
    Node,
    Term,
    Var,
    contains_vars,
    is_left_linear,
    match,
    node_count,
    preorder_tokens,
    replace_exact,
    serialize,
    substitute,
    term_depth,
    variables,
)


@dataclass(frozen=True)
class RewriteRule:
    rule_id: str
    lhs: Node
    rhs: Node


@dataclass(frozen=True)
class MacroSpec:
    macro_id: str
    symbol: str
    pattern: Term


@dataclass(frozen=True)
class GenerationBudgets:
    max_symbols: int = 16
    max_rules: int = 32
    max_term_depth: int = 8
    max_term_nodes: int = 64
    rewrite_step_cap: int = 128
    train_size: int = 20_000
    val_size: int = 5_000
    test_size: int = 5_000


@dataclass(frozen=True)
class SplitSnapshot:
    name: str
    raw_terms: tuple[Term, ...]
    normalized_terms: tuple[Node, ...]
    rewrite_steps: tuple[tuple[str, ...], ...]
    hit_step_cap: int

    @property
    def size(self) -> int:
        return len(self.raw_terms)


@dataclass(frozen=True)
class WorldSpec:
    world_id: str
    signature: dict[str, int]
    precedence: tuple[str, ...]
    root_weights: dict[str, float]
    seed_term_strategy: str
    rules: tuple[RewriteRule, ...]
    macros: tuple[MacroSpec, ...]
    normalization_strategy: str
    budgets: GenerationBudgets
    seed: int
    instance_id: str | None = None
    parent_world_id: str | None = None
    parent_instance_id: str | None = None
    promoted_from_edit: str | None = None
    replay_group: str | None = None
    world_family: str = "default"


@dataclass(frozen=True)
class WorldSnapshot:
    spec: WorldSpec
    train: SplitSnapshot
    val: SplitSnapshot
    test: SplitSnapshot
    token_vocabulary: tuple[str, ...]
    replay_metadata: dict[str, object]
    valid: bool
    invalid_reason: str | None


def bootstrap_world(world_id: str, *, seed: int, budgets: GenerationBudgets | None = None, world_family: str = "default") -> WorldSpec:
    budgets = budgets or GenerationBudgets()
    rng = np_seed(seed)
    if world_family == "recursive_structural":
        signature_size = int(rng.integers(5, min(10, budgets.max_symbols) + 1))
        constant_count = int(rng.integers(2, min(4, signature_size - 2)))
        nonconstant_count = signature_size - constant_count
    else:
        signature_size = int(rng.integers(4, min(12, budgets.max_symbols) + 1))
        constant_count = int(rng.integers(2, min(4, signature_size - 1)))
        nonconstant_count = signature_size - constant_count
        if nonconstant_count < 2:
            nonconstant_count = 2
            constant_count = signature_size - nonconstant_count
    signature: dict[str, int] = {}
    constants = [f"c{i}" for i in range(constant_count)]
    nonconstants = [f"f{i}" for i in range(nonconstant_count)]
    for name in constants:
        signature[name] = 0
    if world_family == "recursive_structural":
        for idx, name in enumerate(nonconstants):
            if idx == 0:
                arity = 2
            elif idx == 1:
                arity = 1
            else:
                arity = 2 if rng.random() < 0.65 else int(rng.integers(1, 4))
            signature[name] = arity
    else:
        for idx, name in enumerate(nonconstants):
            arity = int(rng.integers(1, 4))
            if idx == 0:
                arity = max(1, arity)
            signature[name] = arity
    precedence = tuple(constants + nonconstants)
    if world_family == "recursive_structural":
        root_weights = {name: (0.95 if signature[name] == 2 else 0.45) for name in nonconstants}
    else:
        root_weights = {name: float(rng.uniform(0.2, 1.0)) for name in nonconstants}
    rules = tuple(_generate_bootstrap_rules(signature, precedence, rng, budgets.max_rules, world_family=world_family))
    spec = WorldSpec(
        world_id=world_id,
        signature=signature,
        precedence=precedence,
        root_weights=root_weights,
        seed_term_strategy="weighted_roots",
        rules=rules,
        macros=(),
        normalization_strategy="innermost_left_to_right",
        budgets=budgets,
        seed=int(seed),
        instance_id=world_id,
        replay_group=f"group_{world_id}",
        world_family=world_family,
    )
    return spec


def snapshot_world(spec: WorldSpec, *, seed_offset: int = 0) -> WorldSnapshot:
    rng = np_seed(spec.seed + int(seed_offset))
    splits: list[SplitSnapshot] = []
    token_set: set[str] = set()
    invalid_reason: str | None = None
    valid = True
    total_step_caps = 0
    total_terms = 0

    for name, size in (
        ("train", spec.budgets.train_size),
        ("val", spec.budgets.val_size),
        ("test", spec.budgets.test_size),
    ):
        raw_terms = tuple(_sample_seed_term(spec, rng, depth=0) for _ in range(size))
        normalized_terms: list[Node] = []
        rewrite_steps: list[tuple[str, ...]] = []
        step_cap_hits = 0
        for raw in raw_terms:
            normalized, steps, hit_cap = normalize_term(raw, spec)
            if hit_cap:
                step_cap_hits += 1
            normalized = apply_macros(normalized, spec.macros)
            normalized_terms.append(normalized)
            rewrite_steps.append(tuple(steps))
            token_set.update(preorder_tokens(normalized))
        split = SplitSnapshot(
            name=name,
            raw_terms=raw_terms,
            normalized_terms=tuple(normalized_terms),
            rewrite_steps=tuple(rewrite_steps),
            hit_step_cap=step_cap_hits,
        )
        splits.append(split)
        total_step_caps += step_cap_hits
        total_terms += size

    train_unique_ratio = _unique_normalized_ratio(splits[0])
    if train_unique_ratio < 0.05:
        valid = False
        invalid_reason = f"train_unique_ratio<{train_unique_ratio:.4f}"
    cap_ratio = float(total_step_caps) / float(max(1, total_terms))
    if cap_ratio > 0.01:
        valid = False
        invalid_reason = f"step_cap_ratio>{cap_ratio:.4f}"
    return WorldSnapshot(
        spec=spec,
        train=splits[0],
        val=splits[1],
        test=splits[2],
        token_vocabulary=tuple(sorted(token_set)),
        replay_metadata={"seed_offset": int(seed_offset), "train_unique_ratio": train_unique_ratio, "step_cap_ratio": cap_ratio},
        valid=valid,
        invalid_reason=invalid_reason,
    )


def reanalyze_terms(spec: WorldSpec, split_name: str, raw_terms: Iterable[Term]) -> SplitSnapshot:
    normalized_terms: list[Node] = []
    rewrite_steps: list[tuple[str, ...]] = []
    step_cap_hits = 0
    raw_tuple = tuple(raw_terms)
    for raw in raw_tuple:
        normalized, steps, hit_cap = normalize_term(raw, spec)
        if hit_cap:
            step_cap_hits += 1
        normalized = apply_macros(normalized, spec.macros)
        normalized_terms.append(normalized)
        rewrite_steps.append(tuple(steps))
    return SplitSnapshot(
        name=split_name,
        raw_terms=raw_tuple,
        normalized_terms=tuple(normalized_terms),
        rewrite_steps=tuple(rewrite_steps),
        hit_step_cap=step_cap_hits,
    )


def apply_edit(spec: WorldSpec, edit: TheoryEdit) -> WorldSpec:
    if isinstance(edit, AddSymbol):
        signature = dict(spec.signature)
        if edit.symbol in signature:
            return spec
        signature[edit.symbol] = int(edit.arity)
        precedence = list(spec.precedence)
        insert_at = max(0, min(int(edit.precedence_rank), len(precedence)))
        precedence.insert(insert_at, edit.symbol)
        if edit.arity > 0:
            root_weights = dict(spec.root_weights)
            root_weights[edit.symbol] = 0.5
        else:
            root_weights = dict(spec.root_weights)
        return replace(spec, signature=signature, precedence=tuple(precedence), root_weights=root_weights)
    if isinstance(edit, AddRule):
        rule = RewriteRule(edit.edit_id, edit.lhs, edit.rhs)
        if not validate_rule(rule, spec.signature, spec.precedence):
            return spec
        rules = tuple(list(spec.rules) + [rule])[: spec.budgets.max_rules]
        return replace(spec, rules=rules, promoted_from_edit=edit.edit_id)
    if isinstance(edit, AddMacro):
        signature = dict(spec.signature)
        if edit.symbol not in signature:
            signature[edit.symbol] = 0
        macros = tuple(list(spec.macros) + [MacroSpec(edit.edit_id, edit.symbol, edit.pattern)])
        precedence = tuple(list(spec.precedence) + ([edit.symbol] if edit.symbol not in spec.precedence else []))
        return replace(spec, signature=signature, macros=macros, precedence=precedence, promoted_from_edit=edit.edit_id)
    if isinstance(edit, RetireEdit):
        rules = tuple(rule for rule in spec.rules if rule.rule_id != edit.target_edit_id)
        macros = tuple(macro for macro in spec.macros if macro.macro_id != edit.target_edit_id)
        return replace(spec, rules=rules, macros=macros, promoted_from_edit=edit.edit_id)
    raise TypeError(f"Unsupported edit type: {type(edit)!r}")


def validate_rule(rule: RewriteRule, signature: dict[str, int], precedence: tuple[str, ...]) -> bool:
    if not is_left_linear(rule.lhs):
        return False
    lhs_vars = set(variables(rule.lhs))
    rhs_vars = set(variables(rule.rhs))
    if not rhs_vars.issubset(lhs_vars):
        return False
    if not _signature_ok(rule.lhs, signature):
        return False
    if not _signature_ok(rule.rhs, signature):
        return False
    return termination_rank(rule.rhs, precedence) < termination_rank(rule.lhs, precedence)


def termination_rank(node: Node, precedence: tuple[str, ...]) -> tuple[int, tuple[int, ...]]:
    order = {symbol: idx for idx, symbol in enumerate(precedence)}
    return (node_count(node), _precedence_trace(node, order))


def normalize_term(term: Term, spec: WorldSpec) -> tuple[Node, list[str], bool]:
    current: Node = term
    steps: list[str] = []
    for _ in range(spec.budgets.rewrite_step_cap):
        rewritten, rule_id = _rewrite_once(current, spec.rules)
        if rule_id is None:
            return current, steps, False
        current = rewritten
        steps.append(rule_id)
    return current, steps, True


def apply_macros(node: Node, macros: tuple[MacroSpec, ...]) -> Node:
    current = node
    for macro in macros:
        current = replace_exact(current, macro.pattern, Term(macro.symbol, ()))
    if isinstance(current, Term):
        return Term(current.symbol, tuple(apply_macros(arg, macros) for arg in current.args))
    return current


def _rewrite_once(node: Node, rules: tuple[RewriteRule, ...]) -> tuple[Node, str | None]:
    if isinstance(node, Var):
        return node, None
    for idx, arg in enumerate(node.args):
        rewritten_arg, rule_id = _rewrite_once(arg, rules)
        if rule_id is not None:
            args = list(node.args)
            args[idx] = rewritten_arg
            return Term(node.symbol, tuple(args)), rule_id
    for rule in rules:
        env = match(rule.lhs, node)
        if env is not None:
            return substitute(rule.rhs, env), rule.rule_id
    return node, None


def _generate_bootstrap_rules(
    signature: dict[str, int],
    precedence: tuple[str, ...],
    rng: np.random.Generator,
    max_rules: int,
    *,
    world_family: str = "default",
) -> list[RewriteRule]:
    constants = [symbol for symbol, arity in signature.items() if arity == 0]
    nonconstants = [symbol for symbol, arity in signature.items() if arity > 0]
    rules: list[RewriteRule] = []
    target_rule_count = int(rng.integers(2, min(8, max_rules) + 1))
    for idx in range(target_rule_count * 6):
        if len(rules) >= target_rule_count:
            break
        symbol = nonconstants[idx % len(nonconstants)]
        arity = signature[symbol]
        vars_ = [Var(f"x{i}") for i in range(arity)]
        choice = idx % 3
        if world_family == "recursive_structural":
            if choice == 0 and arity >= 2:
                lhs = Term(symbol, tuple(vars_))
                wrapper = next((name for name in nonconstants if signature[name] == 1), symbol)
                rhs = Term(symbol, (Term(wrapper, (vars_[0],)),) + tuple(vars_[1:]))
            elif choice == 1 and arity >= 1 and any(signature[name] == 1 for name in nonconstants):
                inner = next(name for name in nonconstants if signature[name] == 1)
                lhs = Term(symbol, (Term(inner, (Var("x0"),)),) + tuple(vars_[1:]))
                rhs = Term(symbol, tuple(vars_))
            else:
                lhs = Term(symbol, tuple(vars_))
                rhs = vars_[0]
        else:
            if choice == 0:
                lhs = Term(symbol, tuple(vars_))
                rhs = vars_[idx % arity]
            elif choice == 1 and arity >= 1 and any(signature[name] == 1 for name in nonconstants):
                inner = next(name for name in nonconstants if signature[name] == 1)
                lhs = Term(symbol, (Term(inner, (Var("x0"),)),) + tuple(vars_[1:]))
                rhs = Term(symbol, tuple(vars_))
            else:
                lhs = Term(symbol, tuple(vars_))
                rhs = Term(constants[idx % len(constants)], ())
        rule = RewriteRule(f"bootstrap_rule_{len(rules)}", lhs, rhs)
        if validate_rule(rule, signature, precedence):
            rules.append(rule)
    if len(rules) < 2:
        symbol = nonconstants[0]
        vars_ = [Var(f"x{i}") for i in range(signature[symbol])]
        while len(rules) < 2:
            rule = RewriteRule(f"bootstrap_rule_{len(rules)}", Term(symbol, tuple(vars_)), vars_[0])
            if validate_rule(rule, signature, precedence):
                rules.append(rule)
            else:
                break
    return rules


def _sample_seed_term(spec: WorldSpec, rng: np.random.Generator, *, depth: int, nodes_left: int | None = None) -> Term:
    nodes_left = spec.budgets.max_term_nodes if nodes_left is None else nodes_left
    constants = [symbol for symbol, arity in spec.signature.items() if arity == 0]
    nonconstants = [symbol for symbol, arity in spec.signature.items() if arity > 0]
    if depth >= spec.budgets.max_term_depth or nodes_left <= 1 or not nonconstants:
        symbol = constants[int(rng.integers(0, len(constants)))]
        return Term(symbol, ())
    weights = np.array([spec.root_weights.get(symbol, 0.5) for symbol in nonconstants], dtype=np.float64)
    weights = weights / max(weights.sum(), 1e-9)
    root = nonconstants[int(rng.choice(np.arange(len(nonconstants)), p=weights))]
    arity = spec.signature[root]
    args: list[Node] = []
    remaining = nodes_left - 1
    for _ in range(arity):
        budget = max(1, remaining // max(1, arity))
        child = _sample_seed_term(spec, rng, depth=depth + 1, nodes_left=budget)
        args.append(child)
        remaining -= node_count(child)
    return Term(root, tuple(args))


def _precedence_trace(node: Node, order: dict[str, int]) -> tuple[int, ...]:
    if isinstance(node, Var):
        return (-1,)
    trace: list[int] = [order.get(node.symbol, len(order) + 1)]
    for arg in node.args:
        trace.extend(_precedence_trace(arg, order))
    return tuple(trace)


def _signature_ok(node: Node, signature: dict[str, int]) -> bool:
    if isinstance(node, Var):
        return True
    arity = signature.get(node.symbol)
    if arity is None or arity != len(node.args):
        return False
    return all(_signature_ok(arg, signature) for arg in node.args)


def _unique_normalized_ratio(split: SplitSnapshot) -> float:
    serialized = {serialize(node) for node in split.normalized_terms}
    return float(len(serialized)) / float(max(1, split.size))
