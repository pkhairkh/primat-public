from __future__ import annotations

from dataclasses import dataclass, replace

from .terms import Node, Term, Var, anti_unify, is_left_linear, match, node_count, serialize, substitute, variables
from .worlds import WorldSnapshot, WorldSpec, normalize_term


@dataclass(frozen=True)
class LawCandidate:
    law_id: str
    lhs: Node
    rhs: Node
    support: int
    mdl_gain: float
    validation_hold_rate: float
    test_hold_rate: float | None = None
    confirmed: bool = False

    def to_json(self) -> dict[str, object]:
        return {
            "law_id": self.law_id,
            "lhs": serialize(self.lhs),
            "rhs": serialize(self.rhs),
            "support": self.support,
            "mdl_gain": self.mdl_gain,
            "validation_hold_rate": self.validation_hold_rate,
            "test_hold_rate": self.test_hold_rate,
            "confirmed": self.confirmed,
        }


def mine_law_candidates(spec: WorldSpec, snapshot: WorldSnapshot, *, max_candidates: int = 24) -> list[LawCandidate]:
    candidates: dict[str, LawCandidate] = {}
    grouped: dict[tuple[str, int], list[tuple[Node, Node]]] = {}
    for raw, normalized, trace in zip(snapshot.train.raw_terms, snapshot.train.normalized_terms, snapshot.train.rewrite_steps):
        if not trace or raw == normalized:
            continue
        if isinstance(raw, Term):
            grouped.setdefault((raw.symbol, len(raw.args)), []).append((raw, normalized))
    for bucket in grouped.values():
        if len(bucket) < 2:
            continue
        limit = min(len(bucket), 8)
        for left_index in range(limit):
            for right_index in range(left_index + 1, limit):
                lhs_schema = anti_unify(bucket[left_index][0], bucket[right_index][0], prefix="X")
                rhs_schema = anti_unify(bucket[left_index][1], bucket[right_index][1], prefix="X")
                candidate = _build_law_candidate(spec, snapshot, lhs_schema, rhs_schema, support=len(bucket))
                if candidate is None:
                    continue
                existing = candidates.get(candidate.law_id)
                if existing is None or existing.mdl_gain < candidate.mdl_gain:
                    candidates[candidate.law_id] = candidate
    ordered = sorted(candidates.values(), key=lambda law: (-law.mdl_gain, -law.support, law.law_id))
    return ordered[:max_candidates]


def confirm_law_candidates(spec: WorldSpec, snapshot: WorldSnapshot, laws: list[LawCandidate]) -> list[LawCandidate]:
    confirmed: list[LawCandidate] = []
    for law in laws:
        hold_rate = _hold_rate(spec, snapshot.test.raw_terms, law.lhs, law.rhs)
        confirmed.append(replace(law, test_hold_rate=hold_rate, confirmed=hold_rate > 0.6 and law.validation_hold_rate > 0.6))
    return confirmed


def _build_law_candidate(spec: WorldSpec, snapshot: WorldSnapshot, lhs: Node, rhs: Node, *, support: int) -> LawCandidate | None:
    if lhs == rhs:
        return None
    if not is_left_linear(lhs):
        return None
    lhs_vars = set(variables(lhs))
    if not set(variables(rhs)).issubset(lhs_vars):
        return None
    if len(lhs_vars) > 3 or node_count(lhs) > 8 or node_count(rhs) > 8:
        return None
    if _is_variable_renaming(lhs, rhs):
        return None
    if _subsumed_by_active_rule(spec, lhs, rhs):
        return None
    validation_hold_rate = _hold_rate(spec, snapshot.val.raw_terms, lhs, rhs)
    lhs_cost = len(serialize(lhs))
    rhs_cost = len(serialize(rhs))
    mdl_gain = float(max(0, lhs_cost - rhs_cost)) * float(max(1, support)) * float(validation_hold_rate)
    if mdl_gain <= 0:
        return None
    law_id = f"law_{serialize(lhs)}~{serialize(rhs)}"
    return LawCandidate(
        law_id=law_id,
        lhs=lhs,
        rhs=rhs,
        support=support,
        mdl_gain=mdl_gain,
        validation_hold_rate=validation_hold_rate,
    )


def _hold_rate(spec: WorldSpec, raw_terms: tuple[Term, ...], lhs: Node, rhs: Node) -> float:
    checked = 0
    holds = 0
    for raw in raw_terms:
        env = match(lhs, raw)
        if env is None:
            env = match(rhs, raw)
            if env is None:
                continue
        left_normal, _, _ = normalize_term(_materialize(lhs, env), spec)
        right_normal, _, _ = normalize_term(_materialize(rhs, env), spec)
        checked += 1
        if left_normal == right_normal:
            holds += 1
    if checked == 0:
        return 0.0
    return float(holds) / float(checked)


def _materialize(node: Node, env: dict[str, Node]) -> Term:
    materialized = substitute(node, env)
    if not isinstance(materialized, Term):
        return Term(str(materialized), ())
    return materialized


def _is_variable_renaming(lhs: Node, rhs: Node) -> bool:
    if isinstance(lhs, Var) and isinstance(rhs, Var):
        return True
    return serialize(lhs).replace("?X", "?") == serialize(rhs).replace("?X", "?")


def _subsumed_by_active_rule(spec: WorldSpec, lhs: Node, rhs: Node) -> bool:
    lhs_text = serialize(lhs)
    rhs_text = serialize(rhs)
    for rule in spec.rules:
        if serialize(rule.lhs) == lhs_text and serialize(rule.rhs) == rhs_text:
            return True
    return False
