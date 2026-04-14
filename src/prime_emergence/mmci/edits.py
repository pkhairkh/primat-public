from __future__ import annotations

from dataclasses import dataclass

from .terms import Node, Term, Var, instantiate_placeholder_names, iter_nodes, serialize


@dataclass(frozen=True)
class AddSymbol:
    edit_id: str
    symbol: str
    arity: int
    precedence_rank: int


@dataclass(frozen=True)
class AddRule:
    edit_id: str
    lhs: Node
    rhs: Node


@dataclass(frozen=True)
class AddMacro:
    edit_id: str
    symbol: str
    pattern: Term


@dataclass(frozen=True)
class RetireEdit:
    edit_id: str
    target_edit_id: str


TheoryEdit = AddSymbol | AddRule | AddMacro | RetireEdit


@dataclass(frozen=True)
class AnonymousSchema:
    source_edit_id: str
    source_edit_ids: tuple[str, ...]
    kind: str
    lhs: Node | None
    rhs: Node | None
    pattern: Node | None
    placeholder_arities: dict[str, int]
    root_preserving: bool
    rhs_shape_class: str
    variable_reuse_signature: tuple[tuple[str, int], ...]
    recursive_slot_signature: tuple[str, ...]
    transferability_class: str
    transferability_prior: float

    def serialize(self) -> dict[str, object]:
        return {
            "source_edit_id": self.source_edit_id,
            "source_edit_ids": list(self.source_edit_ids),
            "kind": self.kind,
            "lhs": serialize(self.lhs) if self.lhs is not None else None,
            "rhs": serialize(self.rhs) if self.rhs is not None else None,
            "pattern": serialize(self.pattern) if self.pattern is not None else None,
            "placeholder_arities": dict(self.placeholder_arities),
            "root_preserving": self.root_preserving,
            "rhs_shape_class": self.rhs_shape_class,
            "variable_reuse_signature": [list(item) for item in self.variable_reuse_signature],
            "recursive_slot_signature": list(self.recursive_slot_signature),
            "transferability_class": self.transferability_class,
            "transferability_prior": self.transferability_prior,
        }


@dataclass(frozen=True)
class TransferResult:
    source_edit_id: str
    source_edit_ids: tuple[str, ...]
    target_edit: TheoryEdit | None
    target_edits: tuple[TheoryEdit, ...]
    translation_bits: float
    benchmark_val_gain: float
    benchmark_test_gain: float
    valid: bool
    placeholder_mapping: dict[str, str]
    placeholder_mappings: tuple[dict[str, str], ...]
    notes: str
    transfer_mode: str = "single"
    screened_out: bool = False
    screen_reason: str = ""
    collapse_blocked: bool = False
    blocked_reason: str = ""
    schema_class: str = ""
    support_hits: int = 0
    exact_support_hits: int = 0
    context_support_hits: int = 0
    support_score: float = 0.0
    context_support_score: float = 0.0
    structural_match_score: float = 0.0
    tail_match_depth: int = 0
    channel_context_match: bool = False
    translation_candidate_rank: int = 0
    translation_family_id: str = ""
    bundle_interaction_class: str = "single"

    def to_json(self) -> dict[str, object]:
        return {
            "source_edit_id": self.source_edit_id,
            "source_edit_ids": list(self.source_edit_ids),
            "target_edit": serialize_edit(self.target_edit) if self.target_edit is not None else None,
            "target_edits": [serialize_edit(edit) for edit in self.target_edits],
            "translation_bits": self.translation_bits,
            "benchmark_val_gain": self.benchmark_val_gain,
            "benchmark_test_gain": self.benchmark_test_gain,
            "valid": self.valid,
            "placeholder_mapping": dict(self.placeholder_mapping),
            "placeholder_mappings": [dict(mapping) for mapping in self.placeholder_mappings],
            "transfer_mode": self.transfer_mode,
            "screened_out": self.screened_out,
            "screen_reason": self.screen_reason,
            "collapse_blocked": self.collapse_blocked,
            "blocked_reason": self.blocked_reason,
            "schema_class": self.schema_class,
            "support_hits": self.support_hits,
            "exact_support_hits": self.exact_support_hits,
            "context_support_hits": self.context_support_hits,
            "support_score": self.support_score,
            "context_support_score": self.context_support_score,
            "structural_match_score": self.structural_match_score,
            "tail_match_depth": self.tail_match_depth,
            "channel_context_match": self.channel_context_match,
            "translation_candidate_rank": self.translation_candidate_rank,
            "translation_family_id": self.translation_family_id,
            "bundle_interaction_class": self.bundle_interaction_class,
            "notes": self.notes,
        }


def serialize_edit(edit: TheoryEdit | None) -> dict[str, object] | None:
    if edit is None:
        return None
    if isinstance(edit, AddSymbol):
        return {
            "kind": "AddSymbol",
            "edit_id": edit.edit_id,
            "symbol": edit.symbol,
            "arity": edit.arity,
            "precedence_rank": edit.precedence_rank,
        }
    if isinstance(edit, AddRule):
        return {
            "kind": "AddRule",
            "edit_id": edit.edit_id,
            "lhs": serialize(edit.lhs),
            "rhs": serialize(edit.rhs),
        }
    if isinstance(edit, AddMacro):
        return {
            "kind": "AddMacro",
            "edit_id": edit.edit_id,
            "symbol": edit.symbol,
            "pattern": serialize(edit.pattern),
        }
    if isinstance(edit, RetireEdit):
        return {
            "kind": "RetireEdit",
            "edit_id": edit.edit_id,
            "target_edit_id": edit.target_edit_id,
        }
    raise TypeError(f"Unsupported edit type: {type(edit)!r}")


def anonymize_edit(edit: TheoryEdit, signature: dict[str, int]) -> AnonymousSchema:
    symbol_map: dict[str, str] = {}
    placeholder_arities: dict[str, int] = {}
    counters: dict[int, int] = {}

    def repl(node: Node | None) -> Node | None:
        if node is None:
            return None
        return _replace_symbols(node, signature, symbol_map, placeholder_arities, counters)

    if isinstance(edit, AddRule):
        lhs = repl(edit.lhs)
        rhs = repl(edit.rhs)
        return AnonymousSchema(
            source_edit_id=edit.edit_id,
            source_edit_ids=(edit.edit_id,),
            kind="rule",
            lhs=lhs,
            rhs=rhs,
            pattern=None,
            placeholder_arities=placeholder_arities,
            root_preserving=_root_preserving(lhs, rhs),
            rhs_shape_class=_shape_class(rhs, lhs),
            variable_reuse_signature=_variable_reuse_signature((lhs, rhs)),
            recursive_slot_signature=_recursive_slot_signature(lhs, rhs),
            transferability_class=_transferability_class(kind="rule", lhs=lhs, rhs=rhs, pattern=None),
            transferability_prior=_transferability_prior(kind="rule", lhs=lhs, rhs=rhs, pattern=None),
        )
    if isinstance(edit, AddMacro):
        pattern = repl(edit.pattern)
        return AnonymousSchema(
            source_edit_id=edit.edit_id,
            source_edit_ids=(edit.edit_id,),
            kind="macro",
            lhs=None,
            rhs=None,
            pattern=pattern,
            placeholder_arities=placeholder_arities,
            root_preserving=True,
            rhs_shape_class=_shape_class(pattern, None),
            variable_reuse_signature=_variable_reuse_signature((pattern,)),
            recursive_slot_signature=_recursive_slot_signature(pattern, pattern),
            transferability_class=_transferability_class(kind="macro", lhs=None, rhs=None, pattern=pattern),
            transferability_prior=_transferability_prior(kind="macro", lhs=None, rhs=None, pattern=pattern),
        )
    if isinstance(edit, AddSymbol):
        placeholder = _placeholder_for_symbol(edit.symbol, edit.arity, symbol_map, placeholder_arities, counters)
        return AnonymousSchema(
            source_edit_id=edit.edit_id,
            source_edit_ids=(edit.edit_id,),
            kind="symbol",
            lhs=Term(placeholder, ()),
            rhs=None,
            pattern=None,
            placeholder_arities=placeholder_arities,
            root_preserving=True,
            rhs_shape_class="symbol",
            variable_reuse_signature=(),
            recursive_slot_signature=(),
            transferability_class="symbol",
            transferability_prior=-1.0,
        )
    if isinstance(edit, RetireEdit):
        return AnonymousSchema(
            source_edit_id=edit.edit_id,
            source_edit_ids=(edit.edit_id,),
            kind="retire",
            lhs=None,
            rhs=None,
            pattern=None,
            placeholder_arities={},
            root_preserving=True,
            rhs_shape_class="retire",
            variable_reuse_signature=(),
            recursive_slot_signature=(),
            transferability_class="retire",
            transferability_prior=-1.0,
        )
    raise TypeError(f"Unsupported edit type: {type(edit)!r}")


def instantiate_schema_term(node: Node | None, placeholder_mapping: dict[str, str]) -> Node | None:
    if node is None:
        return None
    return instantiate_placeholder_names(node, placeholder_mapping)


def _replace_symbols(
    node: Node,
    signature: dict[str, int],
    symbol_map: dict[str, str],
    placeholder_arities: dict[str, int],
    counters: dict[int, int],
) -> Node:
    if not isinstance(node, Term):
        return node
    placeholder = _placeholder_for_symbol(node.symbol, signature[node.symbol], symbol_map, placeholder_arities, counters)
    return Term(
        placeholder,
        tuple(_replace_symbols(arg, signature, symbol_map, placeholder_arities, counters) for arg in node.args),
    )


def _placeholder_for_symbol(
    symbol: str,
    arity: int,
    symbol_map: dict[str, str],
    placeholder_arities: dict[str, int],
    counters: dict[int, int],
) -> str:
    if symbol in symbol_map:
        return symbol_map[symbol]
    index = counters.get(arity, 0)
    counters[arity] = index + 1
    placeholder = f"PH_{arity}_{index}"
    symbol_map[symbol] = placeholder
    placeholder_arities[placeholder] = arity
    return placeholder


def _root_preserving(lhs: Node | None, rhs: Node | None) -> bool:
    return isinstance(lhs, Term) and isinstance(rhs, Term) and lhs.symbol == rhs.symbol


def _shape_class(node: Node | None, lhs: Node | None) -> str:
    if node is None:
        return "none"
    if isinstance(node, Var):
        return "variable"
    if not node.args:
        return "constant"
    if isinstance(lhs, Term) and node.symbol == lhs.symbol:
        return "root_preserving_constructor"
    return "constructor"


def _variable_reuse_signature(nodes: tuple[Node | None, ...]) -> tuple[tuple[str, int], ...]:
    counts: dict[str, int] = {}
    for node in nodes:
        if node is None:
            continue
        for item in iter_nodes(node):
            if isinstance(item, Var):
                counts[item.name] = counts.get(item.name, 0) + 1
    return tuple(sorted(counts.items()))


def _recursive_slot_signature(lhs: Node | None, node: Node | None) -> tuple[str, ...]:
    if not isinstance(lhs, Term) or not isinstance(node, Term):
        return ()
    positions: list[str] = []
    _collect_recursive_slots(lhs.symbol, node, prefix=(), out=positions)
    return tuple(positions)


def _collect_recursive_slots(root_symbol: str, node: Node, *, prefix: tuple[int, ...], out: list[str]) -> None:
    if not isinstance(node, Term):
        return
    if prefix and node.symbol == root_symbol:
        out.append(".".join(str(index) for index in prefix))
    for index, child in enumerate(node.args):
        _collect_recursive_slots(root_symbol, child, prefix=prefix + (index,), out=out)


def _transferability_class(*, kind: str, lhs: Node | None, rhs: Node | None, pattern: Node | None) -> str:
    if kind == "rule":
        shape = _shape_class(rhs, lhs)
        if shape in {"variable", "constant"}:
            return "collapse_like_rule"
        if _root_preserving(lhs, rhs):
            signature = _recursive_slot_signature(lhs, rhs)
            return "recursive_root_preserving_rule" if signature else "root_preserving_rule"
        return "generic_rule"
    if kind == "macro":
        if isinstance(pattern, Term):
            signature = _recursive_slot_signature(pattern, pattern)
            return "recursive_macro" if signature else "macro_pattern"
        return "macro_pattern"
    return kind


def _transferability_prior(*, kind: str, lhs: Node | None, rhs: Node | None, pattern: Node | None) -> float:
    score = 0.0
    if kind == "rule":
        if _root_preserving(lhs, rhs):
            score += 3.0
        shape = _shape_class(rhs, lhs)
        if shape == "root_preserving_constructor":
            score += 2.0
        elif shape == "constructor":
            score += 1.0
        elif shape == "variable":
            score -= 4.0
        elif shape == "constant":
            score -= 3.0
        score += 0.5 * len(_recursive_slot_signature(lhs, rhs))
        score += 0.25 * len(_variable_reuse_signature((lhs, rhs)))
        if isinstance(rhs, Term) and not rhs.args:
            score -= 1.0
    elif kind == "macro":
        if isinstance(pattern, Term):
            score += 1.0
            if node_is_recursive(pattern):
                score += 2.0
            score += min(2.0, 0.25 * len(_variable_reuse_signature((pattern,))))
            score += min(2.0, 0.2 * _term_nodes(pattern))
            if _is_tiny_constant_macro(pattern):
                score -= 3.0
    return float(score)


def node_is_recursive(node: Node) -> bool:
    return isinstance(node, Term) and bool(_recursive_slot_signature(node, node))


def _term_nodes(node: Node) -> int:
    count = 0
    for item in iter_nodes(node):
        count += 1
    return count


def _is_tiny_constant_macro(node: Node) -> bool:
    if not isinstance(node, Term):
        return False
    if any(isinstance(item, Var) for item in iter_nodes(node)):
        return False
    return _term_nodes(node) <= 3
