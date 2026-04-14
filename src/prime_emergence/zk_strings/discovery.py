from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from math import log2
from typing import Dict, Iterable, Sequence

import numpy as np

from prime_emergence.utils import sha256_bytes

from .corpus import SearchSplit
from .language import (
    Expr,
    atom_count,
    expr_size,
    parse_expr,
    pretty_expr,
    referenced_bases,
    sexpr,
)
from .matcher import PredicateMatcher
from .runtime import configure_worker_runtime
from .support import minimum_support_count

_BOS = "^"
_WORKER_MATCHER: PredicateMatcher | None = None
_WORKER_BANK: CompressionBank | None = None
_WORKER_SPLIT_SIZE = 0
_WORKER_SLEEP_SECONDS = 0.0


@dataclass
class ConceptResult:
    formula: Expr
    formula_sexpr: str
    formula_pretty: str
    expr_size: int
    atom_count: int
    referenced_bases: tuple[int, ...]
    observed_mask: np.ndarray
    observed_true_count: int
    observed_coverage: float
    coverage_score: float
    compression_gain_bits: float
    formula_bits: float
    compression_component: float
    novelty: float
    score: float
    mask_hash: str
    validation_bases: list[int] = field(default_factory=list)
    heldout_prediction_accuracy: float | None = None
    heldout_prediction_log_loss: float | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "formula": self.formula_sexpr,
            "pretty": self.formula_pretty,
            "expr_size": self.expr_size,
            "atom_count": self.atom_count,
            "referenced_bases": list(self.referenced_bases),
            "observed_true_count": self.observed_true_count,
            "observed_coverage": self.observed_coverage,
            "coverage_score": self.coverage_score,
            "compression_gain_bits": self.compression_gain_bits,
            "formula_bits": self.formula_bits,
            "compression_component": self.compression_component,
            "novelty": self.novelty,
            "score": self.score,
            "mask_hash": self.mask_hash,
            "validation_bases": self.validation_bases,
            "heldout_prediction_accuracy": self.heldout_prediction_accuracy,
            "heldout_prediction_log_loss": self.heldout_prediction_log_loss,
        }


@dataclass
class StatementResult:
    kind: str
    text: str
    score: float
    confidence: float
    coverage: float
    novelty: float
    lhs_formula: str | None = None
    rhs_formula: str | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "text": self.text,
            "score": self.score,
            "confidence": self.confidence,
            "coverage": self.coverage,
            "novelty": self.novelty,
            "lhs_formula": self.lhs_formula,
            "rhs_formula": self.rhs_formula,
        }


@dataclass
class DiscoveryStats:
    enumerated: int = 0
    trivial_filtered: int = 0
    support_filtered: int = 0
    semantic_filtered: int = 0
    archived: int = 0

    def to_json(self) -> dict[str, int]:
        return {
            "enumerated": self.enumerated,
            "trivial_filtered": self.trivial_filtered,
            "support_filtered": self.support_filtered,
            "semantic_filtered": self.semantic_filtered,
            "archived": self.archived,
        }


@dataclass(frozen=True)
class CandidateEvaluation:
    formula_sexpr: str
    formula_pretty: str
    expr_size: int
    atom_count: int
    referenced_bases: tuple[int, ...]
    packed_mask: bytes
    mask_hash: str
    true_count: int
    observed_coverage: float
    coverage_score: float
    compression_gain_bits: float
    formula_bits: float
    compression_component: float

    @property
    def base_rank_key(self) -> tuple[float, float, float, str]:
        return (
            float(self.compression_component),
            float(self.coverage_score),
            -float(self.formula_bits),
            self.formula_sexpr,
        )


class CompressionBank:
    def __init__(self, split: SearchSplit):
        self.split = split
        self.alphabets = {
            base: tuple(sorted({char for text in channel.tolist() for char in text}))
            for base, channel in split.channels.items()
        }
        self.total_chars = float(sum(len(text) for channel in split.channels.values() for text in channel.tolist()))
        self.global_nll = {
            base: _self_nll(split.channels[base].tolist(), self.alphabets[base])
            for base in split.channels
        }

    def partition_score(self, mask: np.ndarray, formula_text: str) -> tuple[float, float, float]:
        true_count = int(np.count_nonzero(mask))
        if true_count == 0 or true_count == len(mask):
            return 0.0, 8.0 * len(formula_text), 0.0
        gain_bits = 0.0
        mask_list = mask.tolist()
        for base, channel in self.split.channels.items():
            strings = channel.tolist()
            alphabet = self.alphabets[base]
            true_strings = [text for text, keep in zip(strings, mask_list) if keep]
            false_strings = [text for text, keep in zip(strings, mask_list) if not keep]
            gain_bits += self.global_nll[base] - (_self_nll(true_strings, alphabet) + _self_nll(false_strings, alphabet))
        formula_bits = 8.0 * len(formula_text)
        compression_component = max(0.0, (gain_bits - formula_bits) / max(self.total_chars, 1.0))
        return float(gain_bits), float(formula_bits), float(compression_component)


def init_evaluation_worker(split: SearchSplit, *, sleep_seconds: float = 0.0) -> None:
    global _WORKER_MATCHER, _WORKER_BANK, _WORKER_SPLIT_SIZE, _WORKER_SLEEP_SECONDS
    configure_worker_runtime()
    _WORKER_MATCHER = PredicateMatcher(split)
    _WORKER_BANK = CompressionBank(split)
    _WORKER_SPLIT_SIZE = len(split.row_ids)
    _WORKER_SLEEP_SECONDS = float(sleep_seconds)


def evaluate_candidate_batch_worker(formula_texts: Sequence[str]) -> list[CandidateEvaluation]:
    if _WORKER_MATCHER is None or _WORKER_BANK is None:
        raise RuntimeError("Worker state is not initialized")
    return _evaluate_formula_texts(
        formula_texts,
        matcher=_WORKER_MATCHER,
        bank=_WORKER_BANK,
        total_count=_WORKER_SPLIT_SIZE,
        sleep_seconds=_WORKER_SLEEP_SECONDS,
    )


def evaluate_candidate_batch_serial(
    formula_texts: Sequence[str],
    *,
    split: SearchSplit,
    sleep_seconds: float = 0.0,
) -> list[CandidateEvaluation]:
    matcher = PredicateMatcher(split)
    bank = CompressionBank(split)
    return _evaluate_formula_texts(
        formula_texts,
        matcher=matcher,
        bank=bank,
        total_count=len(split.row_ids),
        sleep_seconds=sleep_seconds,
    )


def score_concepts(
    predicates: Iterable[Expr],
    *,
    split: SearchSplit,
    top_k: int,
) -> tuple[list[ConceptResult], DiscoveryStats]:
    predicate_texts = [sexpr(predicate) for predicate in predicates]
    evaluations = evaluate_candidate_batch_serial(predicate_texts, split=split)
    concepts, stats, _ = select_top_concepts(
        evaluations,
        total_count=len(split.row_ids),
        top_k=top_k,
        archive_candidate_cap=max(10 * top_k, top_k),
    )
    return concepts, stats


def select_top_concepts(
    evaluations: Sequence[CandidateEvaluation],
    *,
    total_count: int,
    top_k: int,
    archive_candidate_cap: int,
) -> tuple[list[ConceptResult], DiscoveryStats, int]:
    stats = DiscoveryStats()
    survivors: dict[str, CandidateEvaluation] = {}
    accepted_candidates = 0
    min_support = minimum_support_count(total_count)

    for evaluation in evaluations:
        stats.enumerated += 1
        if evaluation.true_count == 0 or evaluation.true_count == total_count:
            stats.trivial_filtered += 1
            continue
        if evaluation.true_count < min_support:
            stats.support_filtered += 1
            continue

        current = survivors.get(evaluation.mask_hash)
        if current is not None:
            stats.semantic_filtered += 1
            if evaluation.base_rank_key > current.base_rank_key:
                survivors[evaluation.mask_hash] = evaluation
            continue

        survivors[evaluation.mask_hash] = evaluation
        accepted_candidates += 1
        if len(survivors) > archive_candidate_cap:
            worst_key = min(
                survivors,
                key=lambda mask_hash: survivors[mask_hash].base_rank_key,
            )
            del survivors[worst_key]

    concepts = rank_survivors(
        survivors.values(),
        total_count=total_count,
        top_k=top_k,
    )
    stats.archived = len(concepts)
    return concepts, stats, accepted_candidates


def rank_survivors(
    survivors: Iterable[CandidateEvaluation],
    *,
    total_count: int,
    top_k: int,
) -> list[ConceptResult]:
    ordered = sorted(
        survivors,
        key=lambda evaluation: (
            -evaluation.compression_component,
            -evaluation.coverage_score,
            evaluation.formula_bits,
            evaluation.formula_sexpr,
        ),
    )
    selected: list[ConceptResult] = []
    for evaluation in ordered:
        mask = unpack_mask(evaluation.packed_mask, total_count)
        novelty = _predicate_novelty(mask, selected)
        score = 0.70 * evaluation.compression_component + 0.20 * novelty + 0.10 * evaluation.coverage_score
        concept = ConceptResult(
            formula=parse_expr(evaluation.formula_sexpr),
            formula_sexpr=evaluation.formula_sexpr,
            formula_pretty=evaluation.formula_pretty,
            expr_size=evaluation.expr_size,
            atom_count=evaluation.atom_count,
            referenced_bases=evaluation.referenced_bases,
            observed_mask=mask,
            observed_true_count=evaluation.true_count,
            observed_coverage=evaluation.observed_coverage,
            coverage_score=evaluation.coverage_score,
            compression_gain_bits=evaluation.compression_gain_bits,
            formula_bits=evaluation.formula_bits,
            compression_component=evaluation.compression_component,
            novelty=float(novelty),
            score=float(score),
            mask_hash=evaluation.mask_hash,
        )
        _insert_top_concept(selected, concept, top_k)

    selected.sort(key=lambda result: (-result.score, -result.compression_component, result.formula_sexpr))
    return selected


def pack_mask(mask: np.ndarray) -> bytes:
    return np.packbits(mask.astype(np.uint8)).tobytes()


def unpack_mask(data: bytes, total_count: int) -> np.ndarray:
    if total_count == 0:
        return np.zeros(0, dtype=bool)
    unpacked = np.unpackbits(np.frombuffer(data, dtype=np.uint8), count=total_count)
    return unpacked.astype(bool, copy=False)


def compute_masked_last_token_prediction(
    concepts: list[ConceptResult],
    *,
    observed_split: SearchSplit,
    heldout_split: SearchSplit,
) -> list[dict[str, object]]:
    heldout_matcher = PredicateMatcher(heldout_split)
    rows: list[dict[str, object]] = []
    for concept in concepts:
        validation_bases = [base for base in sorted(observed_split.channels) if base not in concept.referenced_bases]
        concept.validation_bases = validation_bases
        if not validation_bases:
            concept.heldout_prediction_accuracy = None
            concept.heldout_prediction_log_loss = None
            rows.append(
                {
                    "formula": concept.formula_sexpr,
                    "pretty": concept.formula_pretty,
                    "validation_base": None,
                    "n_samples": 0,
                    "accuracy": None,
                    "log_loss_bits": None,
                }
            )
            continue

        heldout_mask = heldout_matcher.eval_predicate(concept.formula)
        total_samples = 0
        total_correct = 0
        total_loss = 0.0
        for base in validation_bases:
            predictor = _fit_last_token_predictor(
                observed_split.masked_last_inputs[base].tolist(),
                observed_split.masked_last_targets[base].tolist(),
                concept.observed_mask,
                alphabet=tuple(sorted({char for text in observed_split.channels[base].tolist() for char in text})),
            )
            correct, loss_bits, count = _evaluate_last_token_predictor(
                predictor,
                heldout_split.masked_last_inputs[base].tolist(),
                heldout_split.masked_last_targets[base].tolist(),
                heldout_mask,
            )
            total_samples += count
            total_correct += correct
            total_loss += loss_bits
            rows.append(
                {
                    "formula": concept.formula_sexpr,
                    "pretty": concept.formula_pretty,
                    "validation_base": base,
                    "n_samples": int(count),
                    "accuracy": float(correct / count) if count else None,
                    "log_loss_bits": float(loss_bits / count) if count else None,
                }
            )
        concept.heldout_prediction_accuracy = float(total_correct / total_samples) if total_samples else None
        concept.heldout_prediction_log_loss = float(total_loss / total_samples) if total_samples else None
    return rows


def mine_statements(concepts: list[ConceptResult], *, top_k: int) -> list[StatementResult]:
    statements: list[StatementResult] = []
    seen_text: set[str] = set()

    for concept in concepts:
        text = concept.formula_pretty
        statements.append(
            StatementResult(
                kind="predicate",
                text=text,
                score=concept.score,
                confidence=1.0,
                coverage=concept.observed_coverage,
                novelty=concept.novelty,
                lhs_formula=concept.formula_sexpr,
            )
        )
        seen_text.add(text)

    for i, lhs in enumerate(concepts):
        lhs_mask = lhs.observed_mask
        lhs_count = max(1, lhs.observed_true_count)
        for j, rhs in enumerate(concepts):
            if i == j:
                continue
            rhs_mask = rhs.observed_mask
            inter = int(np.count_nonzero(lhs_mask & rhs_mask))
            conf = inter / float(lhs_count)
            coverage = lhs.observed_coverage
            novelty = _statement_novelty(lhs_mask, rhs_mask, concepts)

            if conf >= 0.95:
                text = f"{lhs.formula_pretty} -> {rhs.formula_pretty}"
                if text not in seen_text:
                    statements.append(
                        StatementResult(
                            kind="implication",
                            text=text,
                            score=float(conf * coverage * (0.75 + 0.25 * novelty)),
                            confidence=float(conf),
                            coverage=float(coverage),
                            novelty=float(novelty),
                            lhs_formula=lhs.formula_sexpr,
                            rhs_formula=rhs.formula_sexpr,
                        )
                    )
                    seen_text.add(text)

            if np.array_equal(lhs_mask, rhs_mask):
                text = f"{lhs.formula_pretty} <-> {rhs.formula_pretty}"
                if text not in seen_text:
                    statements.append(
                        StatementResult(
                            kind="biconditional",
                            text=text,
                            score=float(min(lhs.score, rhs.score)),
                            confidence=1.0,
                            coverage=float(lhs.observed_coverage),
                            novelty=float(novelty),
                            lhs_formula=lhs.formula_sexpr,
                            rhs_formula=rhs.formula_sexpr,
                        )
                    )
                    seen_text.add(text)

            if inter == 0:
                union = int(np.count_nonzero(lhs_mask | rhs_mask))
                union_coverage = union / float(len(lhs_mask))
                text = f"{lhs.formula_pretty} and {rhs.formula_pretty} are mutually exclusive"
                if text not in seen_text:
                    statements.append(
                        StatementResult(
                            kind="mutual_exclusion",
                            text=text,
                            score=float(union_coverage * (0.5 + 0.5 * novelty)),
                            confidence=1.0,
                            coverage=float(union_coverage),
                            novelty=float(novelty),
                            lhs_formula=lhs.formula_sexpr,
                            rhs_formula=rhs.formula_sexpr,
                        )
                    )
                    seen_text.add(text)
                if union == len(lhs_mask):
                    text = f"{lhs.formula_pretty} and {rhs.formula_pretty} partition the observed split"
                    if text not in seen_text:
                        statements.append(
                            StatementResult(
                                kind="partition",
                                text=text,
                                score=float(union_coverage * (0.75 + 0.25 * novelty)),
                                confidence=1.0,
                                coverage=float(union_coverage),
                                novelty=float(novelty),
                                lhs_formula=lhs.formula_sexpr,
                                rhs_formula=rhs.formula_sexpr,
                            )
                        )
                        seen_text.add(text)

    statements.sort(key=lambda statement: (-statement.score, statement.kind, statement.text))
    return statements[:top_k]


def compute_heldout_stability(
    concepts: list[ConceptResult],
    *,
    observed_split: SearchSplit,
    heldout_split: SearchSplit,
) -> list[dict[str, object]]:
    heldout_matcher = PredicateMatcher(heldout_split)
    heldout_bank = CompressionBank(heldout_split)
    observed_components = np.array([concept.compression_component for concept in concepts], dtype=np.float64)
    heldout_components: list[float] = []
    rows: list[dict[str, object]] = []

    for concept in concepts:
        heldout_mask = heldout_matcher.eval_predicate(concept.formula)
        heldout_true_count = int(np.count_nonzero(heldout_mask))
        heldout_coverage = heldout_true_count / float(len(heldout_mask)) if len(heldout_mask) else 0.0
        heldout_gain_bits, _, heldout_component = heldout_bank.partition_score(heldout_mask, concept.formula_sexpr)
        heldout_components.append(float(heldout_component))
        rows.append(
            {
                "formula": concept.formula_sexpr,
                "pretty": concept.formula_pretty,
                "observed_compression_component": concept.compression_component,
                "observed_score": concept.score,
                "heldout_compression_gain_bits": float(heldout_gain_bits),
                "heldout_compression_component": float(heldout_component),
                "heldout_coverage": float(heldout_coverage),
                "signature_bin_jaccard": _signature_bin_jaccard(
                    observed_split,
                    concept.observed_mask,
                    heldout_split,
                    heldout_mask,
                    bases=concept.referenced_bases,
                ),
            }
        )

    rho = _spearman(observed_components, np.asarray(heldout_components, dtype=np.float64))
    for row in rows:
        row["heldout_rank_correlation"] = rho
    return rows


def cluster_concepts(
    concepts: list[ConceptResult],
    *,
    similarity_threshold: float = 0.85,
) -> list[dict[str, object]]:
    clusters: list[dict[str, object]] = []
    for concept in concepts:
        assigned = False
        for cluster in clusters:
            if _jaccard(concept.observed_mask, cluster["representative_mask"]) >= similarity_threshold:
                cluster["members"].append(
                    {"formula": concept.formula_sexpr, "pretty": concept.formula_pretty, "score": concept.score}
                )
                assigned = True
                break
        if not assigned:
            clusters.append(
                {
                    "representative_formula": concept.formula_sexpr,
                    "representative_pretty": concept.formula_pretty,
                    "representative_mask": concept.observed_mask.copy(),
                    "members": [{"formula": concept.formula_sexpr, "pretty": concept.formula_pretty, "score": concept.score}],
                }
            )

    serializable: list[dict[str, object]] = []
    for cluster in clusters:
        serializable.append(
            {
                "representative_formula": cluster["representative_formula"],
                "representative_pretty": cluster["representative_pretty"],
                "members": cluster["members"],
                "member_count": len(cluster["members"]),
            }
        )
    return serializable


def _evaluate_formula_texts(
    formula_texts: Sequence[str],
    *,
    matcher: PredicateMatcher,
    bank: CompressionBank,
    total_count: int,
    sleep_seconds: float,
) -> list[CandidateEvaluation]:
    evaluations: list[CandidateEvaluation] = []
    for formula_text in formula_texts:
        expr = parse_expr(formula_text)
        mask = matcher.eval_predicate(expr)
        true_count = int(np.count_nonzero(mask))
        coverage = true_count / float(max(total_count, 1))
        coverage_score = 4.0 * coverage * (1.0 - coverage)
        gain_bits, formula_bits, compression_component = bank.partition_score(mask, formula_text)
        evaluations.append(
            CandidateEvaluation(
                formula_sexpr=formula_text,
                formula_pretty=pretty_expr(expr),
                expr_size=expr_size(expr),
                atom_count=atom_count(expr),
                referenced_bases=referenced_bases(expr),
                packed_mask=pack_mask(mask),
                mask_hash=_mask_hash(mask),
                true_count=true_count,
                observed_coverage=float(coverage),
                coverage_score=float(coverage_score),
                compression_gain_bits=float(gain_bits),
                formula_bits=float(formula_bits),
                compression_component=float(compression_component),
            )
        )
        if sleep_seconds > 0.0:
            time.sleep(sleep_seconds)
    evaluations.sort(key=lambda evaluation: evaluation.formula_sexpr)
    return evaluations


def _fit_last_token_predictor(
    inputs: list[str],
    targets: list[str],
    mask: np.ndarray,
    *,
    alphabet: tuple[str, ...],
) -> dict[str, object]:
    token_index = {token: idx for idx, token in enumerate(alphabet)}
    counts: dict[int, dict[str, np.ndarray]] = {
        0: defaultdict(lambda: np.ones(len(alphabet), dtype=np.float64)),
        1: defaultdict(lambda: np.ones(len(alphabet), dtype=np.float64)),
    }
    for keep, text, target in zip(mask.tolist(), inputs, targets):
        group = 1 if keep else 0
        prev = text[-1] if text else _BOS
        counts[group][prev][token_index[target]] += 1.0
    for group in (0, 1):
        if _BOS not in counts[group]:
            counts[group][_BOS] = np.ones(len(alphabet), dtype=np.float64)
    return {"alphabet": list(alphabet), "counts": counts}


def _evaluate_last_token_predictor(
    predictor: dict[str, object],
    inputs: list[str],
    targets: list[str],
    mask: np.ndarray,
) -> tuple[int, float, int]:
    alphabet = predictor["alphabet"]
    counts = predictor["counts"]
    token_index = {token: idx for idx, token in enumerate(alphabet)}
    correct = 0
    loss_bits = 0.0
    count = 0
    for keep, text, target in zip(mask.tolist(), inputs, targets):
        group = 1 if keep else 0
        prev = text[-1] if text else _BOS
        probs = counts[group].get(prev)
        if probs is None:
            probs = counts[group][_BOS]
        norm = probs / probs.sum()
        pred_index = int(np.argmax(norm))
        correct += int(alphabet[pred_index] == target)
        target_index = token_index.get(target, 0)
        loss_bits -= log2(max(float(norm[target_index]), 1e-12))
        count += 1
    return correct, loss_bits, count


def _insert_top_concept(selected: list[ConceptResult], result: ConceptResult, top_k: int) -> None:
    for idx, current in enumerate(selected):
        if current.mask_hash == result.mask_hash:
            if result.score > current.score:
                selected[idx] = result
            return
    selected.append(result)
    selected.sort(key=lambda concept: (-concept.score, -concept.compression_component, concept.formula_sexpr))
    if len(selected) > top_k:
        selected.pop()


def _predicate_novelty(mask: np.ndarray, selected: list[ConceptResult]) -> float:
    if not selected:
        return 1.0
    best = max(_jaccard(mask, other.observed_mask) for other in selected)
    return float(max(0.0, 1.0 - best))


def _statement_novelty(lhs_mask: np.ndarray, rhs_mask: np.ndarray, concepts: list[ConceptResult]) -> float:
    if not concepts:
        return 1.0
    signature = lhs_mask.astype(np.int8) - rhs_mask.astype(np.int8)
    score = 1.0
    for concept in concepts:
        base = concept.observed_mask.astype(np.int8)
        jaccard = _jaccard(signature != 0, base != 0)
        score = min(score, 1.0 - jaccard)
    return float(max(0.0, score))


def _mask_hash(mask: np.ndarray) -> str:
    return sha256_bytes(pack_mask(mask))


def _self_nll(strings: list[str], alphabet: tuple[str, ...]) -> float:
    counts: Dict[str, np.ndarray] = defaultdict(lambda: np.ones(len(alphabet) + 1, dtype=np.float64))
    index = {token: idx for idx, token in enumerate(alphabet)}
    eos_index = len(alphabet)
    for text in strings:
        prev = _BOS
        for token in text:
            counts[prev][index[token]] += 1.0
            prev = token
        counts[prev][eos_index] += 1.0

    nll = 0.0
    for text in strings:
        prev = _BOS
        for token in text:
            probs = counts[prev] / counts[prev].sum()
            nll -= log2(max(float(probs[index[token]]), 1e-12))
            prev = token
        probs = counts[prev] / counts[prev].sum()
        nll -= log2(max(float(probs[eos_index]), 1e-12))
    return float(nll)


def _signature_bin_jaccard(
    observed_split: SearchSplit,
    observed_mask: np.ndarray,
    heldout_split: SearchSplit,
    heldout_mask: np.ndarray,
    *,
    bases: tuple[int, ...],
) -> float:
    observed_bins = _signature_bins(observed_split, observed_mask, bases)
    heldout_bins = _signature_bins(heldout_split, heldout_mask, bases)
    if not observed_bins and not heldout_bins:
        return 0.0
    return len(observed_bins & heldout_bins) / float(len(observed_bins | heldout_bins))


def _signature_bins(split: SearchSplit, mask: np.ndarray, bases: tuple[int, ...]) -> set[tuple[tuple[str, str, str], ...]]:
    rows: set[tuple[tuple[str, str, str], ...]] = set()
    indices = np.flatnonzero(mask)
    for idx in indices.tolist():
        signature: list[tuple[str, str, str]] = []
        for base in bases:
            text = split.channels[base][idx]
            first = text[0] if text else ""
            last = text[-1] if text else ""
            signature.append((_len_bucket(text), first, last))
        rows.add(tuple(signature))
    return rows


def _len_bucket(text: str) -> str:
    length = len(text)
    if length >= 7:
        return "7+"
    return str(length)


def _jaccard(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = float(np.count_nonzero(mask_a & mask_b))
    union = float(np.count_nonzero(mask_a | mask_b))
    if union == 0.0:
        return 0.0
    return inter / union


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or len(y) < 2:
        return 0.0
    rx = _rankdata(x)
    ry = _rankdata(y)
    if float(np.std(rx)) <= 1e-12 or float(np.std(ry)) <= 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        avg = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg
        i = j
    return ranks
