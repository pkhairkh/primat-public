from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict

import numpy as np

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
    canonicalize_expr,
    sexpr,
)


@dataclass
class PredicateMatcher:
    split: SearchSplit
    predicate_cache: Dict[str, np.ndarray] = field(default_factory=dict)
    regex_cache: Dict[tuple[str, str], re.Pattern[str]] = field(default_factory=dict)

    def eval_predicate(self, predicate: Expr) -> np.ndarray:
        norm = canonicalize_expr(predicate)
        key = sexpr(norm)
        cached = self.predicate_cache.get(key)
        if cached is not None:
            return cached.copy()
        mask = self._eval_expr(norm)
        self.predicate_cache[key] = mask.copy()
        return mask

    def _eval_expr(self, expr: Expr) -> np.ndarray:
        if isinstance(expr, StartsWith):
            regex = self._pattern_regex(expr.pattern, mode="starts_with")
            return np.array([bool(regex.match(text)) for text in self.split.channels[expr.base].tolist()], dtype=bool)
        if isinstance(expr, EndsWith):
            regex = self._pattern_regex(expr.pattern, mode="ends_with")
            return np.array([bool(regex.search(text)) for text in self.split.channels[expr.base].tolist()], dtype=bool)
        if isinstance(expr, Contains):
            regex = self._pattern_regex(expr.pattern, mode="contains")
            return np.array([bool(regex.search(text)) for text in self.split.channels[expr.base].tolist()], dtype=bool)
        if isinstance(expr, TokenEq):
            texts = self.split.channels[expr.base].tolist()
            return np.array([_token_at(text, expr.side, expr.index) == expr.token for text in texts], dtype=bool)
        if isinstance(expr, LenBucket):
            texts = self.split.channels[expr.base].tolist()
            return np.array([_len_bucket(text) == expr.bucket for text in texts], dtype=bool)
        if isinstance(expr, SameToken):
            left_texts = self.split.channels[expr.base_a].tolist()
            right_texts = self.split.channels[expr.base_b].tolist()
            return np.array(
                [
                    _token_at(left, expr.side_a, expr.index_a) == _token_at(right, expr.side_b, expr.index_b)
                    and _token_at(left, expr.side_a, expr.index_a) is not None
                    for left, right in zip(left_texts, right_texts)
                ],
                dtype=bool,
            )
        if isinstance(expr, LenRel):
            left_texts = self.split.channels[expr.base_a].tolist()
            right_texts = self.split.channels[expr.base_b].tolist()
            if expr.op == "eq":
                return np.array([len(left) == len(right) for left, right in zip(left_texts, right_texts)], dtype=bool)
            if expr.op == "lt":
                return np.array([len(left) < len(right) for left, right in zip(left_texts, right_texts)], dtype=bool)
            if expr.op == "gt":
                return np.array([len(left) > len(right) for left, right in zip(left_texts, right_texts)], dtype=bool)
            raise ValueError(f"Unsupported len_rel operator: {expr.op}")
        if isinstance(expr, Not):
            return ~self.eval_predicate(expr.arg)
        if isinstance(expr, And):
            return self.eval_predicate(expr.left) & self.eval_predicate(expr.right)
        if isinstance(expr, Or):
            return self.eval_predicate(expr.left) | self.eval_predicate(expr.right)
        raise TypeError(f"Unsupported expression: {type(expr)!r}")

    def _pattern_regex(self, pattern: str, *, mode: str) -> re.Pattern[str]:
        key = (mode, pattern)
        cached = self.regex_cache.get(key)
        if cached is not None:
            return cached
        regex = _pattern_to_regex(pattern)
        if mode == "starts_with":
            compiled = re.compile(f"^{regex}")
        elif mode == "ends_with":
            compiled = re.compile(f"{regex}$")
        elif mode == "contains":
            compiled = re.compile(regex)
        else:
            raise ValueError(f"Unsupported regex mode: {mode}")
        self.regex_cache[key] = compiled
        return compiled


def _pattern_to_regex(pattern: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern[i] == "?":
            out.append(".")
            i += 1
            continue
        if pattern[i] == "*":
            if not pattern.startswith("*{0,", i):
                raise ValueError(f"Malformed gap token in pattern: {pattern}")
            j = i + 4
            digits: list[str] = []
            while j < len(pattern) and pattern[j].isdigit():
                digits.append(pattern[j])
                j += 1
            if not digits or j >= len(pattern) or pattern[j] != "}":
                raise ValueError(f"Malformed gap token in pattern: {pattern}")
            out.append(f".{{0,{int(''.join(digits))}}}")
            i = j + 1
            continue
        out.append(re.escape(pattern[i]))
        i += 1
    return "".join(out)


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
