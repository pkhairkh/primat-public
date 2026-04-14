from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator


@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class Term:
    symbol: str
    args: tuple["Node", ...] = ()


Node = Term | Var


def is_var(node: Node) -> bool:
    return isinstance(node, Var)


def node_count(node: Node) -> int:
    if isinstance(node, Var):
        return 1
    return 1 + sum(node_count(arg) for arg in node.args)


def term_depth(node: Node) -> int:
    if isinstance(node, Var):
        return 1
    if not node.args:
        return 1
    return 1 + max(term_depth(arg) for arg in node.args)


def serialize(node: Node) -> str:
    if isinstance(node, Var):
        return f"?{node.name}"
    if not node.args:
        return node.symbol
    inner = " ".join(serialize(arg) for arg in node.args)
    return f"({node.symbol} {inner})"


def preorder_tokens(node: Node) -> list[str]:
    if isinstance(node, Var):
        return [f"VAR:{node.name}"]
    out = [f"SYM:{node.symbol}", f"ARITY:{len(node.args)}"]
    for arg in node.args:
        out.extend(preorder_tokens(arg))
    out.append("END")
    return out


def iter_nodes(node: Node) -> Iterator[Node]:
    yield node
    if isinstance(node, Term):
        for arg in node.args:
            yield from iter_nodes(arg)


def iter_terms(node: Node) -> Iterator[Term]:
    if isinstance(node, Term):
        yield node
        for arg in node.args:
            yield from iter_terms(arg)


def variables(node: Node) -> tuple[str, ...]:
    seen: list[str] = []
    _collect_vars(node, seen)
    return tuple(seen)


def _collect_vars(node: Node, seen: list[str]) -> None:
    if isinstance(node, Var):
        if node.name not in seen:
            seen.append(node.name)
        return
    for arg in node.args:
        _collect_vars(arg, seen)


def is_left_linear(node: Node) -> bool:
    names: list[str] = []
    _collect_all_vars(node, names)
    return len(names) == len(set(names))


def _collect_all_vars(node: Node, names: list[str]) -> None:
    if isinstance(node, Var):
        names.append(node.name)
        return
    for arg in node.args:
        _collect_all_vars(arg, names)


def substitute(node: Node, env: dict[str, Node]) -> Node:
    if isinstance(node, Var):
        return env.get(node.name, node)
    return Term(node.symbol, tuple(substitute(arg, env) for arg in node.args))


def match(pattern: Node, term: Node, env: dict[str, Node] | None = None) -> dict[str, Node] | None:
    current = {} if env is None else dict(env)
    return _match(pattern, term, current)


def _match(pattern: Node, term: Node, env: dict[str, Node]) -> dict[str, Node] | None:
    if isinstance(pattern, Var):
        bound = env.get(pattern.name)
        if bound is None:
            env[pattern.name] = term
            return env
        return env if bound == term else None
    if not isinstance(term, Term):
        return None
    if pattern.symbol != term.symbol or len(pattern.args) != len(term.args):
        return None
    for left, right in zip(pattern.args, term.args):
        env = _match(left, right, env)
        if env is None:
            return None
    return env


def anti_unify(left: Node, right: Node, *, prefix: str = "V") -> Node:
    counter = {"value": 0}
    return _anti_unify(left, right, {}, counter, prefix)


def _anti_unify(
    left: Node,
    right: Node,
    cache: dict[tuple[str, str], Var],
    counter: dict[str, int],
    prefix: str,
) -> Node:
    if left == right:
        return left
    if isinstance(left, Term) and isinstance(right, Term) and left.symbol == right.symbol and len(left.args) == len(right.args):
        return Term(
            left.symbol,
            tuple(_anti_unify(a, b, cache, counter, prefix) for a, b in zip(left.args, right.args)),
        )
    key = (serialize(left), serialize(right))
    if key not in cache:
        cache[key] = Var(f"{prefix}{counter['value']}")
        counter["value"] += 1
    return cache[key]


def replace_exact(node: Node, target: Node, replacement: Node) -> Node:
    if node == target:
        return replacement
    if isinstance(node, Var):
        return node
    return Term(node.symbol, tuple(replace_exact(arg, target, replacement) for arg in node.args))


def contains_vars(node: Node) -> bool:
    return any(isinstance(item, Var) for item in iter_nodes(node))


def root_symbol(node: Node) -> str | None:
    if isinstance(node, Var):
        return None
    return node.symbol


def symbol_histogram(node: Node) -> dict[str, int]:
    counts: dict[str, int] = {}
    for term in iter_terms(node):
        counts[term.symbol] = counts.get(term.symbol, 0) + 1
    return counts


def instantiate_placeholder_names(node: Node, mapping: dict[str, str]) -> Node:
    if isinstance(node, Var):
        return node
    symbol = mapping.get(node.symbol, node.symbol)
    return Term(symbol, tuple(instantiate_placeholder_names(arg, mapping) for arg in node.args))


def collect_subterms(nodes: Iterable[Node]) -> dict[str, tuple[Node, int]]:
    counts: dict[str, tuple[Node, int]] = {}
    for node in nodes:
        for subterm in iter_terms(node):
            key = serialize(subterm)
            if key in counts:
                counts[key] = (counts[key][0], counts[key][1] + 1)
            else:
                counts[key] = (subterm, 1)
    return counts


def parse(text: str) -> Node:
    tokens = _tokenize(text)
    node, index = _parse_tokens(tokens, 0)
    if index != len(tokens):
        raise ValueError(f"Unexpected trailing tokens in term: {text!r}")
    return node


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    current: list[str] = []
    for char in text.strip():
        if char in "()":
            if current:
                tokens.append("".join(current))
                current = []
            tokens.append(char)
            continue
        if char.isspace():
            if current:
                tokens.append("".join(current))
                current = []
            continue
        current.append(char)
    if current:
        tokens.append("".join(current))
    return tokens


def _parse_tokens(tokens: list[str], index: int) -> tuple[Node, int]:
    if index >= len(tokens):
        raise ValueError("Unexpected end of term")
    token = tokens[index]
    if token == "(":
        if index + 1 >= len(tokens):
            raise ValueError("Missing symbol after '('")
        symbol = tokens[index + 1]
        args: list[Node] = []
        cursor = index + 2
        while cursor < len(tokens) and tokens[cursor] != ")":
            arg, cursor = _parse_tokens(tokens, cursor)
            args.append(arg)
        if cursor >= len(tokens) or tokens[cursor] != ")":
            raise ValueError("Missing closing ')' in term")
        return Term(symbol, tuple(args)), cursor + 1
    if token.startswith("?"):
        return Var(token[1:]), index + 1
    if token == ")":
        raise ValueError("Unexpected ')' in term")
    return Term(token, ()), index + 1
