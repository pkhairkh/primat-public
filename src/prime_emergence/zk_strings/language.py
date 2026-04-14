from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Sequence


@dataclass(frozen=True)
class StartsWith:
    base: int
    pattern: str


@dataclass(frozen=True)
class EndsWith:
    base: int
    pattern: str


@dataclass(frozen=True)
class Contains:
    base: int
    pattern: str


@dataclass(frozen=True)
class TokenEq:
    base: int
    side: str
    index: int
    token: str


@dataclass(frozen=True)
class LenBucket:
    base: int
    bucket: str


@dataclass(frozen=True)
class SameToken:
    base_a: int
    side_a: str
    index_a: int
    base_b: int
    side_b: str
    index_b: int


@dataclass(frozen=True)
class LenRel:
    base_a: int
    op: str
    base_b: int


@dataclass(frozen=True)
class Not:
    arg: "Expr"


@dataclass(frozen=True)
class And:
    left: "Expr"
    right: "Expr"


@dataclass(frozen=True)
class Or:
    left: "Expr"
    right: "Expr"


Expr = StartsWith | EndsWith | Contains | TokenEq | LenBucket | SameToken | LenRel | Not | And | Or


@dataclass(frozen=True)
class Wildcard:
    pass


@dataclass(frozen=True)
class Gap:
    limit: int


PatternPiece = str | Wildcard | Gap
_WILDCARD = Wildcard()


def expr_size(expr: Expr) -> int:
    if isinstance(expr, (StartsWith, EndsWith, Contains, TokenEq, LenBucket, SameToken, LenRel)):
        return 1
    if isinstance(expr, Not):
        return 1 + expr_size(expr.arg)
    if isinstance(expr, (And, Or)):
        return 1 + expr_size(expr.left) + expr_size(expr.right)
    raise TypeError(f"Unsupported expression: {type(expr)!r}")


def atom_count(expr: Expr) -> int:
    if isinstance(expr, (StartsWith, EndsWith, Contains, TokenEq, LenBucket, SameToken, LenRel)):
        return 1
    if isinstance(expr, Not):
        return atom_count(expr.arg)
    if isinstance(expr, (And, Or)):
        return atom_count(expr.left) + atom_count(expr.right)
    raise TypeError(f"Unsupported expression: {type(expr)!r}")


def sexpr(expr: Expr) -> str:
    if isinstance(expr, StartsWith):
        return f"(starts_with {expr.base} {canonicalize_pattern(expr.pattern)})"
    if isinstance(expr, EndsWith):
        return f"(ends_with {expr.base} {canonicalize_pattern(expr.pattern)})"
    if isinstance(expr, Contains):
        return f"(contains {expr.base} {canonicalize_pattern(expr.pattern)})"
    if isinstance(expr, TokenEq):
        return f"(token_eq {expr.base} {expr.side} {expr.index} {expr.token})"
    if isinstance(expr, LenBucket):
        return f"(len_bucket {expr.base} {expr.bucket})"
    if isinstance(expr, SameToken):
        return (
            f"(same_token {expr.base_a} {expr.side_a} {expr.index_a} "
            f"{expr.base_b} {expr.side_b} {expr.index_b})"
        )
    if isinstance(expr, LenRel):
        return f"(len_rel {expr.base_a} {expr.op} {expr.base_b})"
    if isinstance(expr, Not):
        return f"(not {sexpr(expr.arg)})"
    if isinstance(expr, And):
        return f"(and {sexpr(expr.left)} {sexpr(expr.right)})"
    if isinstance(expr, Or):
        return f"(or {sexpr(expr.left)} {sexpr(expr.right)})"
    raise TypeError(f"Unsupported expression: {type(expr)!r}")


def pretty_expr(expr: Expr) -> str:
    if isinstance(expr, StartsWith):
        return f"base{expr.base}.starts_with({canonicalize_pattern(expr.pattern)!r})"
    if isinstance(expr, EndsWith):
        return f"base{expr.base}.ends_with({canonicalize_pattern(expr.pattern)!r})"
    if isinstance(expr, Contains):
        return f"base{expr.base}.contains({canonicalize_pattern(expr.pattern)!r})"
    if isinstance(expr, TokenEq):
        return f"base{expr.base}.{expr.side}[{expr.index}] = {expr.token!r}"
    if isinstance(expr, LenBucket):
        return f"len(base{expr.base}) in {expr.bucket}"
    if isinstance(expr, SameToken):
        return (
            f"base{expr.base_a}.{expr.side_a}[{expr.index_a}] = "
            f"base{expr.base_b}.{expr.side_b}[{expr.index_b}]"
        )
    if isinstance(expr, LenRel):
        return f"len(base{expr.base_a}) {expr.op} len(base{expr.base_b})"
    if isinstance(expr, Not):
        return f"not {pretty_expr(expr.arg)}"
    if isinstance(expr, And):
        return f"({pretty_expr(expr.left)} and {pretty_expr(expr.right)})"
    if isinstance(expr, Or):
        return f"({pretty_expr(expr.left)} or {pretty_expr(expr.right)})"
    raise TypeError(f"Unsupported expression: {type(expr)!r}")


def referenced_bases(expr: Expr) -> tuple[int, ...]:
    if isinstance(expr, (StartsWith, EndsWith, Contains, TokenEq, LenBucket)):
        return (expr.base,)
    if isinstance(expr, SameToken):
        return tuple(sorted((expr.base_a, expr.base_b)))
    if isinstance(expr, LenRel):
        return tuple(sorted((expr.base_a, expr.base_b)))
    if isinstance(expr, Not):
        return referenced_bases(expr.arg)
    if isinstance(expr, (And, Or)):
        return tuple(sorted(set(referenced_bases(expr.left)) | set(referenced_bases(expr.right))))
    raise TypeError(f"Unsupported expression: {type(expr)!r}")


def parse_expr(text: str) -> Expr:
    tokens = _tokenize(text)
    expr, pos = _parse_tokens(tokens, 0)
    if pos != len(tokens):
        raise ValueError("Unexpected trailing tokens")
    return expr


def canonicalize_expr(expr: Expr) -> Expr:
    if isinstance(expr, StartsWith):
        return StartsWith(int(expr.base), canonicalize_pattern(expr.pattern))
    if isinstance(expr, EndsWith):
        return EndsWith(int(expr.base), canonicalize_pattern(expr.pattern))
    if isinstance(expr, Contains):
        return Contains(int(expr.base), canonicalize_pattern(expr.pattern))
    if isinstance(expr, TokenEq):
        side = _normalize_side(expr.side)
        return TokenEq(int(expr.base), side, int(expr.index), str(expr.token))
    if isinstance(expr, LenBucket):
        return LenBucket(int(expr.base), _normalize_bucket(expr.bucket))
    if isinstance(expr, SameToken):
        left = (int(expr.base_a), _normalize_side(expr.side_a), int(expr.index_a))
        right = (int(expr.base_b), _normalize_side(expr.side_b), int(expr.index_b))
        if right < left:
            left, right = right, left
        return SameToken(left[0], left[1], left[2], right[0], right[1], right[2])
    if isinstance(expr, LenRel):
        base_a = int(expr.base_a)
        base_b = int(expr.base_b)
        op = str(expr.op)
        if op not in {"eq", "lt", "gt"}:
            raise ValueError(f"Unsupported len_rel operator: {op}")
        if op == "eq" and base_b < base_a:
            base_a, base_b = base_b, base_a
        elif op == "lt" and base_b < base_a:
            base_a, base_b, op = base_b, base_a, "gt"
        elif op == "gt" and base_b < base_a:
            base_a, base_b, op = base_b, base_a, "lt"
        return LenRel(base_a, op, base_b)
    if isinstance(expr, Not):
        inner = canonicalize_expr(expr.arg)
        if isinstance(inner, Not):
            return canonicalize_expr(inner.arg)
        return Not(inner)
    if isinstance(expr, (And, Or)):
        flat = _flatten_bool(expr, And if isinstance(expr, And) else Or)
        items = [canonicalize_expr(item) for item in flat]
        items.sort(key=sexpr)
        cls = And if isinstance(expr, And) else Or
        return _rebuild_bool(items, cls)
    raise TypeError(f"Unsupported expression: {type(expr)!r}")


def canonicalize_pattern(pattern: str) -> str:
    return serialize_pattern(parse_pattern(pattern))


def parse_pattern(text: str) -> tuple[PatternPiece, ...]:
    if not text:
        raise ValueError("Pattern cannot be empty")
    pieces: list[PatternPiece] = []
    i = 0
    gap_count = 0
    while i < len(text):
        if text[i] == "?":
            pieces.append(_WILDCARD)
            i += 1
            continue
        if text[i] == "*":
            if not text.startswith("*{0,", i):
                raise ValueError(f"Malformed gap token in pattern: {text}")
            j = i + 4
            digits: list[str] = []
            while j < len(text) and text[j].isdigit():
                digits.append(text[j])
                j += 1
            if not digits or j >= len(text) or text[j] != "}":
                raise ValueError(f"Malformed gap token in pattern: {text}")
            gap_count += 1
            if gap_count > 1:
                raise ValueError(f"Only one gap token is allowed: {text}")
            pieces.append(Gap(int("".join(digits))))
            i = j + 1
            continue
        if text[i].isalnum():
            pieces.append(text[i])
            i += 1
            continue
        raise ValueError(f"Unsupported pattern token {text[i]!r}")
    if not any(isinstance(piece, str) for piece in pieces):
        raise ValueError("Pattern must contain at least one literal token")
    return tuple(pieces)


def serialize_pattern(pieces: Sequence[PatternPiece]) -> str:
    out: list[str] = []
    gap_count = 0
    literal_count = 0
    for piece in pieces:
        if isinstance(piece, str):
            if len(piece) != 1 or not piece.isalnum():
                raise ValueError(f"Invalid literal token: {piece!r}")
            out.append(piece)
            literal_count += 1
        elif isinstance(piece, Wildcard):
            out.append("?")
        elif isinstance(piece, Gap):
            if piece.limit < 0:
                raise ValueError("Gap limit must be nonnegative")
            out.append(f"*{{0,{piece.limit}}}")
            gap_count += 1
        else:
            raise TypeError(f"Unsupported pattern piece: {type(piece)!r}")
    if literal_count == 0:
        raise ValueError("Pattern must contain at least one literal token")
    if gap_count > 1:
        raise ValueError("Only one gap token is allowed")
    return "".join(out)


def _tokenize(text: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    for ch in text:
        if ch in "()":
            if cur:
                out.append("".join(cur))
                cur.clear()
            out.append(ch)
        elif ch.isspace():
            if cur:
                out.append("".join(cur))
                cur.clear()
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


def _parse_tokens(tokens: Sequence[str], pos: int) -> tuple[Expr, int]:
    tok = tokens[pos]
    if tok != "(":
        raise ValueError("Expressions must use s-expression form")
    op = tokens[pos + 1]
    if op in {"starts_with", "ends_with", "contains"}:
        base = int(tokens[pos + 2])
        pattern = tokens[pos + 3]
        _expect(tokens, pos + 4, ")")
        cls = {"starts_with": StartsWith, "ends_with": EndsWith, "contains": Contains}[op]
        return cls(base, pattern), pos + 5
    if op == "token_eq":
        base = int(tokens[pos + 2])
        side = tokens[pos + 3]
        index = int(tokens[pos + 4])
        token = tokens[pos + 5]
        _expect(tokens, pos + 6, ")")
        return TokenEq(base, side, index, token), pos + 7
    if op == "len_bucket":
        base = int(tokens[pos + 2])
        bucket = tokens[pos + 3]
        _expect(tokens, pos + 4, ")")
        return LenBucket(base, bucket), pos + 5
    if op == "same_token":
        args = tokens[pos + 2 : pos + 8]
        if len(args) != 6:
            raise ValueError("same_token expects 6 arguments")
        _expect(tokens, pos + 8, ")")
        return SameToken(int(args[0]), args[1], int(args[2]), int(args[3]), args[4], int(args[5])), pos + 9
    if op == "len_rel":
        base_a = int(tokens[pos + 2])
        rel = tokens[pos + 3]
        base_b = int(tokens[pos + 4])
        _expect(tokens, pos + 5, ")")
        return LenRel(base_a, rel, base_b), pos + 6
    if op == "not":
        arg, end = _parse_tokens(tokens, pos + 2)
        _expect(tokens, end, ")")
        return Not(arg), end + 1
    if op in {"and", "or"}:
        left, mid = _parse_tokens(tokens, pos + 2)
        right, end = _parse_tokens(tokens, mid)
        _expect(tokens, end, ")")
        cls = And if op == "and" else Or
        return cls(left, right), end + 1
    raise ValueError(f"Unsupported operator: {op}")


def _expect(tokens: Sequence[str], pos: int, expected: str) -> None:
    if pos >= len(tokens) or tokens[pos] != expected:
        raise ValueError(f"Expected {expected!r} at token {pos}")


def _normalize_side(side: str) -> str:
    if side not in {"left", "right"}:
        raise ValueError(f"Unsupported side: {side}")
    return side


def _normalize_bucket(bucket: str) -> str:
    if bucket not in {"1", "2", "3", "4", "5", "6", "7+"}:
        raise ValueError(f"Unsupported length bucket: {bucket}")
    return bucket


def _flatten_bool(expr: Expr, cls) -> list[Expr]:
    if isinstance(expr, cls):
        return _flatten_bool(expr.left, cls) + _flatten_bool(expr.right, cls)
    return [expr]


def _rebuild_bool(items: Sequence[Expr], cls) -> Expr:
    if not items:
        raise ValueError("Cannot rebuild empty boolean expression")
    expr = items[0]
    for item in items[1:]:
        expr = cls(expr, item)
    return expr
