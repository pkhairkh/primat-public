from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prime_emergence.digits import int_to_digits
from prime_emergence.utils import ensure_dir, np_seed

from .terms import Term
from .worlds import GenerationBudgets, SplitSnapshot, WorldSnapshot, WorldSpec


@dataclass(frozen=True)
class BenchmarkConfig:
    digit_corpus: str = "digits"
    max_n: int = 256
    eval_max_n: int | None = None
    bases: tuple[int, ...] = (2, 10)
    seed: int = 12_345
    focus_mode: str = "default"


@dataclass(frozen=True)
class BenchmarkComparison:
    system: str
    selection: str
    world_id: str | None
    internal_validation_gain: float | None
    external_validation_gain: float | None
    internal_test_gain: float | None
    external_test_gain: float | None
    theory_bits: float | None
    benchmark_val_bits: float | None
    benchmark_test_bits: float | None
    notes: str

    def to_row(self) -> dict[str, object]:
        return {
            "system": self.system,
            "selection": self.selection,
            "world_id": self.world_id or "",
            "internal_validation_gain": _fmt_float(self.internal_validation_gain),
            "external_validation_gain": _fmt_float(self.external_validation_gain),
            "internal_test_gain": _fmt_float(self.internal_test_gain),
            "external_test_gain": _fmt_float(self.external_test_gain),
            "theory_bits": _fmt_float(self.theory_bits),
            "benchmark_val_bits": _fmt_float(self.benchmark_val_bits),
            "benchmark_test_bits": _fmt_float(self.benchmark_test_bits),
            "notes": self.notes,
        }


def build_benchmark_world(config: BenchmarkConfig | None = None) -> WorldSnapshot:
    config = config or BenchmarkConfig()
    if config.digit_corpus == "digits":
        train_terms, val_terms, test_terms, signature, precedence, metadata = _build_digits_benchmark(config)
    elif config.digit_corpus == "bridge_recursive":
        train_terms, val_terms, test_terms, signature, precedence, metadata = _build_bridge_recursive_benchmark(config)
    elif config.digit_corpus == "channel_list_bridge":
        train_terms, val_terms, test_terms, signature, precedence, metadata = _build_channel_list_bridge_benchmark(config)
    else:
        raise ValueError(f"Unsupported benchmark corpus: {config.digit_corpus}")
    budgets = GenerationBudgets(
        max_symbols=max(16, len(signature)),
        max_rules=32,
        max_term_depth=max(_term_depths(train_terms + val_terms + test_terms), default=8),
        max_term_nodes=max(_term_nodes(train_terms + val_terms + test_terms), default=32),
        rewrite_step_cap=128,
        train_size=len(train_terms),
        val_size=len(val_terms),
        test_size=len(test_terms),
    )
    spec = WorldSpec(
        world_id="digits_benchmark",
        signature=signature,
        precedence=precedence,
        root_weights={"sample": 1.0, "chan": 0.0, "cons": 0.0},
        seed_term_strategy="benchmark_fixed_corpus",
        rules=(),
        macros=(),
        normalization_strategy="innermost_left_to_right",
        budgets=budgets,
        seed=int(config.seed),
        replay_group=f"{config.digit_corpus}_benchmark",
    )
    train = SplitSnapshot(
        name="train",
        raw_terms=tuple(train_terms),
        normalized_terms=tuple(train_terms),
        rewrite_steps=tuple(() for _ in train_terms),
        hit_step_cap=0,
    )
    val = SplitSnapshot(
        name="val",
        raw_terms=tuple(val_terms),
        normalized_terms=tuple(val_terms),
        rewrite_steps=tuple(() for _ in val_terms),
        hit_step_cap=0,
    )
    test = SplitSnapshot(
        name="test",
        raw_terms=tuple(test_terms),
        normalized_terms=tuple(test_terms),
        rewrite_steps=tuple(() for _ in test_terms),
        hit_step_cap=0,
    )
    token_vocabulary = tuple(sorted(_collect_tokens(train_terms + val_terms + test_terms)))
    return WorldSnapshot(
        spec=spec,
        train=train,
        val=val,
        test=test,
        token_vocabulary=token_vocabulary,
        replay_metadata=metadata,
        valid=True,
        invalid_reason=None,
    )


def build_digit_benchmark_world(config: BenchmarkConfig | None = None) -> WorldSnapshot:
    return build_benchmark_world(config)


def run_mmci_benchmark(
    config: BenchmarkConfig | None = None,
    *,
    run_dir: str | Path | None = None,
    mmci_config: Any | None = None,
) -> list[BenchmarkComparison]:
    config = config or BenchmarkConfig()
    if run_dir is None and mmci_config is None:
        raise ValueError("Provide either run_dir or mmci_config")

    if run_dir is None:
        from .engine import run_mmci

        result = run_mmci(mmci_config)
        out_dir = Path(result.config.out_dir)
        frontier_rows = [record.to_json() for record in result.frontier]
    else:
        out_dir = Path(run_dir)
        frontier_rows = _read_jsonl(out_dir / "world_frontier.jsonl")

    comparisons = _build_comparison_rows(frontier_rows)
    ensure_dir(out_dir)
    table_path = out_dir / "benchmark_comparison.csv"
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0].to_row()))
        writer.writeheader()
        for row in comparisons:
            writer.writerow(row.to_row())
    return comparisons


def _build_digits_benchmark(
    config: BenchmarkConfig,
) -> tuple[list[Term], list[Term], list[Term], dict[str, int], tuple[str, ...], dict[str, object]]:
    train_rows, heldout_rows = _build_digit_rows(
        config.max_n,
        config.bases,
        seed=12_345,
        eval_max_n=config.eval_max_n,
        focus_mode=config.focus_mode,
    )
    train_terms = _rows_to_terms(train_rows)
    heldout_terms = _rows_to_terms(heldout_rows)
    val_terms, test_terms = _split_heldout_terms(heldout_terms)
    signature: dict[str, int] = {"sample": 1, "chan": 2, "cons": 2, "nil": 0}
    base_symbols = tuple(f"base_{base}" for base in sorted(config.bases))
    digit_symbols: list[str] = []
    for base in sorted(config.bases):
        signature[f"base_{base}"] = 0
        for digit in _digits_for_base(base):
            symbol = f"tok_b{base}_{digit}"
            signature[symbol] = 0
            digit_symbols.append(symbol)
    precedence = ("nil", "sample", "chan", "cons") + base_symbols + tuple(sorted(digit_symbols))
    metadata = {
        "benchmark_name": "digits",
        "benchmark_family": "digits",
        "max_n": int(config.max_n),
        "bases": list(config.bases),
        "requested_seed": int(config.seed),
        "fixed_seed": 12_345,
        "eval_max_n": int(config.eval_max_n or config.max_n),
        "focus_mode": config.focus_mode,
        "base_symbols": list(base_symbols),
        "digit_symbols": sorted(digit_symbols),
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
            "base_tag": list(base_symbols),
            "digit_token": sorted(digit_symbols),
            "generic_constructor": [],
        },
        "encoding": "sample(cons(chan(base,list), ...))",
    }
    return train_terms, val_terms, test_terms, signature, precedence, metadata


def _build_bridge_recursive_benchmark(
    config: BenchmarkConfig,
) -> tuple[list[Term], list[Term], list[Term], dict[str, int], tuple[str, ...], dict[str, object]]:
    train_rows, heldout_rows = _build_bridge_rows(
        config.max_n,
        seed=12_345,
        eval_max_n=config.eval_max_n,
        focus_mode=config.focus_mode,
    )
    train_terms = _bridge_rows_to_terms(train_rows)
    heldout_terms = _bridge_rows_to_terms(heldout_rows)
    val_terms, test_terms = _split_heldout_terms(heldout_terms)
    signature: dict[str, int] = {"sample": 1, "wrap": 2, "cons": 2, "nil": 0}
    tag_symbols = tuple(sorted({str(row["tag"]) for row in train_rows + heldout_rows}))
    atom_symbols = tuple(sorted({token for row in train_rows + heldout_rows for token in row["tokens"]}))
    for symbol in tag_symbols + atom_symbols:
        signature[symbol] = 0
    precedence = ("nil", "sample", "wrap", "cons") + tag_symbols + atom_symbols
    metadata = {
        "benchmark_name": "bridge_recursive",
        "benchmark_family": "bridge_recursive",
        "max_n": int(config.max_n),
        "bases": [],
        "requested_seed": int(config.seed),
        "fixed_seed": 12_345,
        "eval_max_n": int(config.eval_max_n or config.max_n),
        "focus_mode": config.focus_mode,
        "base_symbols": list(tag_symbols),
        "digit_symbols": list(atom_symbols),
        "list_nil_symbol": "nil",
        "list_cons_symbol": "cons",
        "channel_symbol": "wrap",
        "sample_symbol": "sample",
        "benchmark_roles": {
            "sample_root": ["sample"],
            "channel_root": ["wrap"],
            "channel_list_cons": ["cons"],
            "digit_list_cons": ["cons"],
            "list_nil": ["nil"],
            "base_tag": list(tag_symbols),
            "digit_token": list(atom_symbols),
            "generic_constructor": [],
        },
        "encoding": "sample(cons(wrap(tag,list), ...))",
    }
    return train_terms, val_terms, test_terms, signature, precedence, metadata


def _build_channel_list_bridge_benchmark(
    config: BenchmarkConfig,
) -> tuple[list[Term], list[Term], list[Term], dict[str, int], tuple[str, ...], dict[str, object]]:
    train_rows, heldout_rows = _build_channel_list_bridge_rows(
        config.max_n,
        config.bases,
        seed=12_345,
        eval_max_n=config.eval_max_n,
        focus_mode=config.focus_mode,
    )
    train_terms = _rows_to_terms(train_rows)
    heldout_terms = _rows_to_terms(heldout_rows)
    val_terms, test_terms = _split_heldout_terms(heldout_terms)
    signature: dict[str, int] = {"sample": 1, "chan": 2, "cons": 2, "nil": 0}
    base_symbols = tuple(f"base_{base}" for base in sorted(config.bases))
    token_symbols = tuple(sorted({str(token) for row in train_rows + heldout_rows for token in row.values()}))
    for symbol in base_symbols:
        signature[symbol] = 0
    for symbol in token_symbols:
        signature[symbol] = 0
    precedence = ("nil", "sample", "chan", "cons") + base_symbols + token_symbols
    metadata = {
        "benchmark_name": "channel_list_bridge",
        "benchmark_family": "channel_list_bridge",
        "max_n": int(config.max_n),
        "bases": list(config.bases),
        "requested_seed": int(config.seed),
        "fixed_seed": 12_345,
        "eval_max_n": int(config.eval_max_n or config.max_n),
        "focus_mode": config.focus_mode,
        "base_symbols": list(base_symbols),
        "digit_symbols": list(token_symbols),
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
            "base_tag": list(base_symbols),
            "digit_token": list(token_symbols),
            "generic_constructor": [],
        },
        "encoding": "sample(cons(chan(base,list), ...))",
    }
    return train_terms, val_terms, test_terms, signature, precedence, metadata


def _build_comparison_rows(frontier_rows: list[dict[str, object]]) -> list[BenchmarkComparison]:
    comparisons = [
        BenchmarkComparison(
            system="zk_strings",
            selection="frozen_baseline",
            world_id=None,
            internal_validation_gain=None,
            external_validation_gain=None,
            internal_test_gain=None,
            external_test_gain=None,
            theory_bits=None,
            benchmark_val_bits=None,
            benchmark_test_bits=None,
            notes="Frozen external baseline; not rescored under MMCI MDL.",
        )
    ]
    if not frontier_rows:
        comparisons.extend(
            [
                BenchmarkComparison(
                    system="mmci",
                    selection="best_internal",
                    world_id=None,
                    internal_validation_gain=None,
                    external_validation_gain=None,
                    internal_test_gain=None,
                    external_test_gain=None,
                    theory_bits=None,
                    benchmark_val_bits=None,
                    benchmark_test_bits=None,
                    notes="No frontier records were available.",
                ),
                BenchmarkComparison(
                    system="mmci",
                    selection="best_transfer",
                    world_id=None,
                    internal_validation_gain=None,
                    external_validation_gain=None,
                    internal_test_gain=None,
                    external_test_gain=None,
                    theory_bits=None,
                    benchmark_val_bits=None,
                    benchmark_test_bits=None,
                    notes="No frontier records were available.",
                ),
                BenchmarkComparison(
                    system="mmci",
                    selection="best_postfiltered_frontier",
                    world_id=None,
                    internal_validation_gain=None,
                    external_validation_gain=None,
                    internal_test_gain=None,
                    external_test_gain=None,
                    theory_bits=None,
                    benchmark_val_bits=None,
                    benchmark_test_bits=None,
                    notes="No frontier records were available.",
                ),
            ]
        )
        return comparisons

    best_internal = max(frontier_rows, key=lambda row: float(row.get("internal_validation_gain") or float("-inf")))
    best_transfer = max(frontier_rows, key=lambda row: float(row.get("external_validation_gain") or float("-inf")))
    postfiltered = [row for row in frontier_rows if bool(row.get("post_filtered"))]
    best_postfiltered = max(
        postfiltered or frontier_rows,
        key=lambda row: float(row.get("internal_validation_gain") or 0.0) + float(row.get("external_validation_gain") or 0.0),
    )
    comparisons.append(_comparison_from_frontier(best_internal, "best_internal"))
    comparisons.append(_comparison_from_frontier(best_transfer, "best_transfer"))
    comparisons.append(_comparison_from_frontier(best_postfiltered, "best_postfiltered_frontier"))
    return comparisons


def _comparison_from_frontier(row: dict[str, object], selection: str) -> BenchmarkComparison:
    return BenchmarkComparison(
        system="mmci",
        selection=selection,
        world_id=str(row.get("world_id") or ""),
        internal_validation_gain=_as_float(row.get("internal_validation_gain")),
        external_validation_gain=_as_float(row.get("external_validation_gain")),
        internal_test_gain=_as_float(row.get("internal_test_gain")),
        external_test_gain=_as_float(row.get("external_test_gain")),
        theory_bits=_as_float(row.get("theory_bits")),
        benchmark_val_bits=_as_float(row.get("benchmark_val_bits")),
        benchmark_test_bits=_as_float(row.get("benchmark_test_bits")),
        notes=str(row.get("notes") or ""),
    )


def _build_digit_rows(
    max_n: int,
    bases: tuple[int, ...],
    *,
    seed: int,
    eval_max_n: int | None = None,
    focus_mode: str = "default",
) -> tuple[list[dict[int, str]], list[dict[int, str]]]:
    alphabet = "0123456789ABCDEFGHI"
    eval_limit = max(int(max_n), int(eval_max_n or max_n))
    numbers = list(range(2, eval_limit + 1))
    if focus_mode == "rich":
        numbers = sorted(numbers, key=lambda number: (-len(int_to_digits(number, min(bases))), number))
    elif focus_mode == "rich_structural":
        numbers = sorted(
            numbers,
            key=lambda number: (
                -sum(len(int_to_digits(number, base)) for base in bases),
                -max(len(set(int_to_digits(number, base))) for base in bases),
                number,
            ),
        )
    rows = [{base: "".join(alphabet[digit] for digit in int_to_digits(number, base)) for base in sorted(bases)} for number in numbers]
    rng = np_seed(seed)
    perm = list(int(item) for item in rng.permutation(len(rows)))
    base_population = max(2, int(max_n))
    base_cut = max(1, min(base_population - 1, int(round(base_population * 0.8))))
    train_count = max(1, min(len(rows) - 1, base_cut))
    observed = [rows[index] for index in sorted(perm[:train_count])]
    heldout = [rows[index] for index in sorted(perm[train_count:])]
    return observed, heldout


def _build_bridge_rows(
    max_n: int,
    *,
    seed: int,
    eval_max_n: int | None = None,
    focus_mode: str = "default",
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    eval_limit = max(int(max_n), int(eval_max_n or max_n))
    rows = [_bridge_row(index) for index in range(2, eval_limit + 1)]
    if focus_mode in {"rich", "rich_structural"}:
        rows = sorted(
            rows,
            key=lambda row: (
                -len(row["tokens"]),
                -len(set(row["tokens"])),
                str(row["tag"]),
                int(row["index"]),
            ),
        )
    rng = np_seed(seed)
    perm = list(int(item) for item in rng.permutation(len(rows)))
    base_population = max(2, int(max_n))
    base_cut = max(1, min(base_population - 1, int(round(base_population * 0.8))))
    train_count = max(1, min(len(rows) - 1, base_cut))
    observed = [rows[index] for index in sorted(perm[:train_count])]
    heldout = [rows[index] for index in sorted(perm[train_count:])]
    return observed, heldout


def _build_channel_list_bridge_rows(
    max_n: int,
    bases: tuple[int, ...],
    *,
    seed: int,
    eval_max_n: int | None = None,
    focus_mode: str = "default",
) -> tuple[list[dict[int, str]], list[dict[int, str]]]:
    eval_limit = max(int(max_n), int(eval_max_n or max_n))
    rows = []
    shared_tokens = ("tok_s0", "tok_s1", "tok_s2", "tok_tail")
    per_base_tokens = {
        2: ("tok_b2_a", "tok_b2_b"),
        10: ("tok_b10_a", "tok_b10_b"),
    }
    for number in range(2, eval_limit + 1):
        row: dict[int, str] = {}
        for base in sorted(bases):
            base_tokens = per_base_tokens.get(base, (f"tok_b{base}_a", f"tok_b{base}_b"))
            if (base == min(bases) and number % 2 == 0) or (base == max(bases) and number % 3 == 0):
                row[base] = ""
                continue
            span = 2 + (number % 3)
            pieces = [shared_tokens[number % len(shared_tokens)], base_tokens[number % len(base_tokens)]]
            for step in range(span):
                pieces.append(shared_tokens[step % len(shared_tokens)])
                if step % 2 == 0:
                    pieces.append(base_tokens[step % len(base_tokens)])
            pieces.extend(("tok_tail", base_tokens[0], "tok_tail"))
            if number % 4 == 0:
                pieces.extend((shared_tokens[1], "tok_tail"))
            row[base] = " ".join(pieces)
        rows.append(row)
    if focus_mode in {"rich", "rich_structural"}:
        rows = sorted(
            rows,
            key=lambda row: (
                -sum(len(str(value).split()) for value in row.values()),
                -max(len(set(str(value).split())) for value in row.values()),
                tuple(str(row[base]) for base in sorted(row)),
            ),
        )
    rng = np_seed(seed)
    perm = list(int(item) for item in rng.permutation(len(rows)))
    base_population = max(2, int(max_n))
    base_cut = max(1, min(base_population - 1, int(round(base_population * 0.8))))
    train_count = max(1, min(len(rows) - 1, base_cut))
    observed = [rows[index] for index in sorted(perm[:train_count])]
    heldout = [rows[index] for index in sorted(perm[train_count:])]
    return observed, heldout


def _bridge_row(index: int) -> dict[str, object]:
    motifs = (
        ("tok_alpha", "tok_beta"),
        ("tok_beta", "tok_gamma"),
        ("tok_gamma", "tok_delta"),
        ("tok_alpha", "tok_delta"),
    )
    wrappers = ("tag_loop", "tag_branch", "tag_ladder")
    motif = motifs[index % len(motifs)]
    depth = 2 + (index % 4)
    tokens: list[str] = []
    for step in range(depth):
        head, tail = motif[step % 2], motif[(step + 1) % 2]
        tokens.extend((head, tail))
        if step % 2 == 0:
            tokens.append(head)
    tokens.extend(("tok_anchor", motif[0], "tok_anchor"))
    if index % 3 == 0:
        tokens.extend(("tok_repeat", motif[1], "tok_repeat"))
    return {
        "index": index,
        "tag": wrappers[index % len(wrappers)],
        "tokens": tuple(tokens),
    }


def _rows_to_terms(rows: list[dict[int, str]]) -> list[Term]:
    terms: list[Term] = []
    for row in rows:
        channels: list[Term] = []
        for base in sorted(row):
            base_symbol = Term(f"base_{base}", ())
            digits = _encode_digit_list(str(row[base]), base)
            channels.append(Term("chan", (base_symbol, digits)))
        terms.append(Term("sample", (_list_term(channels),)))
    return terms


def _bridge_rows_to_terms(rows: list[dict[str, object]]) -> list[Term]:
    terms: list[Term] = []
    for row in rows:
        payload = _list_term([Term(str(token), ()) for token in row["tokens"]])
        channels = [
            Term("wrap", (Term(str(row["tag"]), ()), payload)),
            Term("wrap", (Term("tag_branch", ()), Term("nil", ()))),
        ]
        if int(row["index"]) % 2 == 0:
            channels.append(Term("wrap", (Term("tag_loop", ()), _list_term([Term("tok_anchor", ()), Term("tok_anchor", ())]))))
        terms.append(Term("sample", (_list_term(channels),)))
    return terms


def _split_heldout_terms(heldout_terms: list[Term]) -> tuple[list[Term], list[Term]]:
    if len(heldout_terms) < 2:
        return list(heldout_terms), list(heldout_terms)
    cut = max(1, len(heldout_terms) // 2)
    if cut >= len(heldout_terms):
        cut = len(heldout_terms) - 1
    return heldout_terms[:cut], heldout_terms[cut:]


def _encode_digit_list(text: str, base: int) -> Term:
    if not text:
        return Term("nil", ())
    if " " in text:
        digits = [Term(token, ()) for token in text.split() if token]
    else:
        digits = [Term(f"tok_b{base}_{char}", ()) for char in text]
    return _list_term(digits)


def _list_term(items: list[Term]) -> Term:
    node = Term("nil", ())
    for item in reversed(items):
        node = Term("cons", (item, node))
    return node


def _digits_for_base(base: int) -> tuple[str, ...]:
    alphabet = "0123456789ABCDEFGHI"
    return tuple(alphabet[idx] for idx in range(base))


def _collect_tokens(terms: list[Term]) -> set[str]:
    tokens: set[str] = set()
    for term in terms:
        stack = [term]
        while stack:
            node = stack.pop()
            tokens.add(node.symbol)
            stack.extend(reversed([arg for arg in node.args if isinstance(arg, Term)]))
    return tokens


def _term_depths(terms: list[Term]) -> list[int]:
    return [_depth(term) for term in terms]


def _term_nodes(terms: list[Term]) -> list[int]:
    return [_nodes(term) for term in terms]


def _depth(term: Term) -> int:
    if not term.args:
        return 1
    return 1 + max(_depth(arg) for arg in term.args if isinstance(arg, Term))


def _nodes(term: Term) -> int:
    return 1 + sum(_nodes(arg) for arg in term.args if isinstance(arg, Term))


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _as_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _fmt_float(value: float | None) -> str:
    if value is None:
        return ""
    return f"{float(value):.6f}"
