from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterator, Sequence

from .corpus import SearchSplit
from .language import (
    And,
    Contains,
    EndsWith,
    Expr,
    LenBucket,
    LenRel,
    Not,
    Or,
    SameToken,
    StartsWith,
    TokenEq,
    atom_count,
    canonicalize_expr,
    sexpr,
)
from .support import minimum_support_count

_LEN_BUCKETS = ("1", "2", "3", "4", "5", "6", "7+")
_COMPOSE_SEED = 48
_PAIR_SEED = 64


@dataclass(frozen=True)
class EnumeratorConfig:
    bases: tuple[int, ...]
    pattern_max_len: int
    gap_max: int
    position_max: int
    max_boolean_depth: int


@dataclass(frozen=True)
class _ScoredExpr:
    expr: Expr
    support_hint_fraction: float
    coverage_score: float


def enumerate_predicates(
    split: SearchSplit,
    *,
    bases: Sequence[int],
    pattern_max_len: int,
    gap_max: int,
    position_max: int,
    max_boolean_depth: int,
) -> list[Expr]:
    config = EnumeratorConfig(
        bases=tuple(sorted(int(base) for base in bases)),
        pattern_max_len=int(pattern_max_len),
        gap_max=int(gap_max),
        position_max=int(position_max),
        max_boolean_depth=int(max_boolean_depth),
    )
    min_pattern_support = minimum_support_count(len(split.row_ids))

    atomic = _atomic_candidates(split, config, min_pattern_support)
    if config.max_boolean_depth <= 0:
        return [candidate.expr for candidate in atomic]

    base_pool = atomic + _negated_candidates(atomic, total_count=len(split.row_ids))
    pair_candidates = _pairwise_candidates(base_pool)
    out: dict[str, Expr] = {sexpr(candidate.expr): candidate.expr for candidate in atomic}
    out.update({sexpr(candidate.expr): candidate.expr for candidate in base_pool})
    out.update({sexpr(candidate.expr): candidate.expr for candidate in pair_candidates})

    if config.max_boolean_depth >= 2:
        triples = _triple_candidates(base_pool, pair_candidates)
        out.update({sexpr(candidate.expr): candidate.expr for candidate in triples})

    return [out[key] for key in sorted(out)]


def _atomic_candidates(
    split: SearchSplit,
    config: EnumeratorConfig,
    min_pattern_support: int,
) -> list[_ScoredExpr]:
    out: dict[str, _ScoredExpr] = {}
    total_count = max(1, len(split.row_ids))

    for base in config.bases:
        channel = split.channels[base].tolist()
        alphabet = tuple(sorted({char for text in channel for char in text}))

        for token in alphabet:
            for side in ("left", "right"):
                for index in range(config.position_max + 1):
                    support = sum(1 for text in channel if _token_at(text, side, index) == token)
                    _insert_scored(out, TokenEq(base, side, index, token), support, total_count)

        for bucket in _LEN_BUCKETS:
            support = sum(1 for text in channel if _len_bucket(text) == bucket)
            _insert_scored(out, LenBucket(base, bucket), support, total_count)

        starts = _enumerate_patterns(channel, mode="starts_with", config=config, min_support=min_pattern_support)
        ends = _enumerate_patterns(channel, mode="ends_with", config=config, min_support=min_pattern_support)
        contains = _enumerate_patterns(channel, mode="contains", config=config, min_support=min_pattern_support)
        for pattern, support in starts.items():
            _insert_scored(out, StartsWith(base, pattern), support, total_count)
        for pattern, support in ends.items():
            _insert_scored(out, EndsWith(base, pattern), support, total_count)
        for pattern, support in contains.items():
            _insert_scored(out, Contains(base, pattern), support, total_count)

    for i, base_a in enumerate(config.bases):
        channel_a = split.channels[base_a].tolist()
        for base_b in config.bases[i + 1 :]:
            channel_b = split.channels[base_b].tolist()
            support_eq = sum(1 for left, right in zip(channel_a, channel_b) if len(left) == len(right))
            support_lt = sum(1 for left, right in zip(channel_a, channel_b) if len(left) < len(right))
            support_gt = sum(1 for left, right in zip(channel_a, channel_b) if len(left) > len(right))
            _insert_scored(out, LenRel(base_a, "eq", base_b), support_eq, total_count)
            _insert_scored(out, LenRel(base_a, "lt", base_b), support_lt, total_count)
            _insert_scored(out, LenRel(base_a, "gt", base_b), support_gt, total_count)

            for side_a in ("left", "right"):
                for side_b in ("left", "right"):
                    for index_a in range(config.position_max + 1):
                        for index_b in range(config.position_max + 1):
                            support = sum(
                                1
                                for left, right in zip(channel_a, channel_b)
                                if (_token_at(left, side_a, index_a) is not None)
                                and _token_at(left, side_a, index_a) == _token_at(right, side_b, index_b)
                            )
                            _insert_scored(
                                out,
                                SameToken(base_a, side_a, index_a, base_b, side_b, index_b),
                                support,
                                total_count,
                            )

    return sorted(out.values(), key=lambda item: (-item.coverage_score, sexpr(item.expr)))


def _negated_candidates(
    atomic_candidates: Sequence[_ScoredExpr],
    *,
    total_count: int,
) -> list[_ScoredExpr]:
    out: dict[str, _ScoredExpr] = {}
    for candidate in atomic_candidates:
        support = int(round((1.0 - candidate.support_hint_fraction) * total_count))
        _insert_scored(out, Not(candidate.expr), support, total_count)
    return sorted(out.values(), key=lambda item: (-item.coverage_score, sexpr(item.expr)))


def _pairwise_candidates(base_pool: Sequence[_ScoredExpr]) -> list[_ScoredExpr]:
    shortlist = list(base_pool[: min(_COMPOSE_SEED, len(base_pool))])
    out: dict[str, _ScoredExpr] = {}
    for i, left in enumerate(shortlist):
        for right in shortlist[i + 1 :]:
            _insert_expr(out, And(left.expr, right.expr), max(left.coverage_score, right.coverage_score))
            _insert_expr(out, Or(left.expr, right.expr), max(left.coverage_score, right.coverage_score))
    return sorted(out.values(), key=lambda item: (-item.coverage_score, sexpr(item.expr)))


def _triple_candidates(
    base_pool: Sequence[_ScoredExpr],
    pair_candidates: Sequence[_ScoredExpr],
) -> list[_ScoredExpr]:
    atoms = list(base_pool[: min(_COMPOSE_SEED, len(base_pool))])
    pairs = list(pair_candidates[: min(_PAIR_SEED, len(pair_candidates))])
    out: dict[str, _ScoredExpr] = {}
    for pair in pairs:
        for atom in atoms:
            if sexpr(pair.expr) == sexpr(atom.expr):
                continue
            expr_and = canonicalize_expr(And(pair.expr, atom.expr))
            if atom_count(expr_and) <= 3:
                _insert_expr(out, expr_and, max(pair.coverage_score, atom.coverage_score))
            expr_or = canonicalize_expr(Or(pair.expr, atom.expr))
            if atom_count(expr_or) <= 3:
                _insert_expr(out, expr_or, max(pair.coverage_score, atom.coverage_score))
    return sorted(out.values(), key=lambda item: (-item.coverage_score, sexpr(item.expr)))


def _insert_scored(
    store: dict[str, _ScoredExpr],
    expr: Expr,
    support: int,
    total_count: int,
) -> None:
    expr = canonicalize_expr(expr)
    coverage = max(0.0, min(1.0, float(support) / float(max(total_count, 1))))
    coverage_score = 4.0 * coverage * (1.0 - coverage)
    _insert_expr_with_fraction(store, expr, coverage, coverage_score)


def _insert_expr(store: dict[str, _ScoredExpr], expr: Expr, coverage_score: float) -> None:
    # Composed boolean candidates do not have a true support estimate at enumeration time.
    # We keep a bounded support hint only for ordering and atomic-negation seeding.
    support_hint_fraction = _coverage_score_to_fraction(coverage_score)
    _insert_expr_with_fraction(store, expr, support_hint_fraction, coverage_score)


def _insert_expr_with_fraction(
    store: dict[str, _ScoredExpr],
    expr: Expr,
    coverage_fraction: float,
    coverage_score: float,
) -> None:
    expr = canonicalize_expr(expr)
    key = sexpr(expr)
    candidate = _ScoredExpr(
        expr=expr,
        support_hint_fraction=float(coverage_fraction),
        coverage_score=float(coverage_score),
    )
    current = store.get(key)
    if current is None or candidate.coverage_score > current.coverage_score:
        store[key] = candidate


def _enumerate_patterns(
    strings: Sequence[str],
    *,
    mode: str,
    config: EnumeratorConfig,
    min_support: int,
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for text in strings:
        local: set[str] = set()
        for pattern in _iter_literal_and_wildcard_patterns(text, mode=mode, max_len=config.pattern_max_len):
            local.add(pattern)
        for pattern in _iter_gap_patterns(text, mode=mode, max_len=config.pattern_max_len, gap_max=config.gap_max):
            local.add(pattern)
        counts.update(local)
    return {
        pattern: count
        for pattern, count in sorted(counts.items())
        if count >= min_support
    }


def _iter_literal_and_wildcard_patterns(text: str, *, mode: str, max_len: int) -> Iterator[str]:
    for segment in _iter_segments(text, mode=mode, max_len=max_len):
        if not segment:
            continue
        yield segment
        if len(segment) >= 2:
            for idx in range(len(segment)):
                candidate = segment[:idx] + "?" + segment[idx + 1 :]
                if any(ch.isalnum() for ch in candidate):
                    yield candidate


def _iter_gap_patterns(text: str, *, mode: str, max_len: int, gap_max: int) -> Iterator[str]:
    if max_len < 2 or gap_max <= 0:
        return
    for gap in range(1, gap_max + 1):
        for left_len in range(1, max_len):
            for right_len in range(1, max_len - left_len + 1):
                span = left_len + gap + right_len
                for segment in _iter_segments(text, mode=mode, max_len=span, exact_len=span):
                    left = segment[:left_len]
                    right = segment[left_len + gap :]
                    if not left or not right:
                        continue
                    yield f"{left}*{{0,{gap}}}{right}"


def _iter_segments(text: str, *, mode: str, max_len: int, exact_len: int | None = None) -> Iterator[str]:
    lengths = [exact_len] if exact_len is not None else range(1, max_len + 1)
    for length in lengths:
        if length is None or length <= 0 or length > len(text):
            continue
        if mode == "starts_with":
            yield text[:length]
        elif mode == "ends_with":
            yield text[-length:]
        elif mode == "contains":
            for start in range(0, len(text) - length + 1):
                yield text[start : start + length]
        else:
            raise ValueError(f"Unsupported pattern mode: {mode}")


def _token_at(text: str, side: str, index: int) -> str | None:
    if index < 0 or index >= len(text):
        return None
    if side == "left":
        return text[index]
    if side == "right":
        return text[-1 - index]
    raise ValueError(f"Unsupported side: {side}")


def _len_bucket(text: str) -> str:
    length = len(text)
    if length >= 7:
        return "7+"
    return str(length)


def _coverage_score_to_fraction(score: float) -> float:
    if score <= 0.0:
        return 0.0
    return min(0.5, max(0.0, (1.0 - (1.0 - score) ** 0.5) / 2.0))
