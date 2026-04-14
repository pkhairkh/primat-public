from __future__ import annotations

import importlib.util
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from prime_emergence.gpu import GpuRuntime, apply_torch_runtime, import_optional_module

from .terms import Node, preorder_tokens, serialize
from .worlds import SplitSnapshot, WorldSnapshot, WorldSpec

_TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
_GPU_TERM_THRESHOLD = 2048
_GPU_TOKEN_THRESHOLD = 131_072


@dataclass(frozen=True)
class MDLBreakdown:
    split: str
    theory_bits: float
    translation_bits: float
    freq_bits: float
    token_bits: float
    data_bits: float
    total_bits: float
    unique_terms: int

    def to_json(self) -> dict[str, object]:
        return {
            "split": self.split,
            "theory_bits": self.theory_bits,
            "translation_bits": self.translation_bits,
            "freq_bits": self.freq_bits,
            "token_bits": self.token_bits,
            "data_bits": self.data_bits,
            "total_bits": self.total_bits,
            "unique_terms": self.unique_terms,
        }


@dataclass(frozen=True)
class SnapshotMDLScore:
    train: MDLBreakdown
    val: MDLBreakdown
    test: MDLBreakdown

    def to_json(self) -> dict[str, object]:
        return {
            "train": self.train.to_json(),
            "val": self.val.to_json(),
            "test": self.test.to_json(),
        }


@dataclass(frozen=True)
class TrigramLanguageModel:
    vocabulary: tuple[str, ...]
    context_totals: dict[tuple[str, str], int]
    trigram_counts: dict[tuple[str, str, str], int]
    token_index: dict[str, int]
    context_index: dict[tuple[str, str], int]
    context_log_probs: tuple[tuple[float, ...], ...]
    unseen_context_log_probs: tuple[float, ...]

    def token_bits(self, node: Node) -> float:
        return _sequence_bits(self, _term_token_sequence(node))


@dataclass(frozen=True)
class MDLModel:
    theory_bits: float
    translation_bits: float
    lm: TrigramLanguageModel


def fit_mdl_model(
    spec: WorldSpec,
    train_split: SplitSnapshot,
    *,
    translation_maps: tuple[dict[str, str], ...] = (),
) -> MDLModel:
    theory_bits = theory_bits_for_spec(spec)
    translation_bits = translation_bits_for_maps(translation_maps)
    lm = fit_trigram_lm(train_split.normalized_terms)
    return MDLModel(theory_bits=theory_bits, translation_bits=translation_bits, lm=lm)


def score_snapshot(
    spec: WorldSpec,
    snapshot: WorldSnapshot,
    *,
    translation_maps: tuple[dict[str, str], ...] = (),
    gpu_runtime: GpuRuntime | None = None,
) -> SnapshotMDLScore:
    model = fit_mdl_model(spec, snapshot.train, translation_maps=translation_maps)
    return SnapshotMDLScore(
        train=score_split(model, snapshot.train, gpu_runtime=gpu_runtime),
        val=score_split(model, snapshot.val, gpu_runtime=gpu_runtime),
        test=score_split(model, snapshot.test, gpu_runtime=gpu_runtime),
    )


def score_split(
    model: MDLModel,
    split: SplitSnapshot,
    *,
    gpu_runtime: GpuRuntime | None = None,
) -> MDLBreakdown:
    unique_nodes: dict[str, Node] = {}
    multiplicities: Counter[str] = Counter()
    token_sequences: list[list[str]] = []
    for node in split.normalized_terms:
        key = serialize(node)
        unique_nodes.setdefault(key, node)
        multiplicities[key] += 1
        token_sequences.append(_term_token_sequence(node))
    token_bits = _score_token_bits(model.lm, split, token_sequences, gpu_runtime=gpu_runtime)
    freq_bits = elias_delta_bits(max(1, len(unique_nodes)))
    for key, count in sorted(multiplicities.items()):
        freq_bits += elias_delta_bits(count)
    data_bits = freq_bits + token_bits
    total_bits = model.theory_bits + data_bits
    return MDLBreakdown(
        split=split.name,
        theory_bits=model.theory_bits,
        translation_bits=model.translation_bits,
        freq_bits=freq_bits,
        token_bits=token_bits,
        data_bits=data_bits,
        total_bits=total_bits,
        unique_terms=len(unique_nodes),
    )


def theory_bits_for_spec(spec: WorldSpec) -> float:
    bits = 0.0
    for index, symbol in enumerate(spec.precedence):
        arity = spec.signature.get(symbol, 0)
        bits += elias_delta_bits(index + 1)
        bits += elias_delta_bits(arity + 1)
    theory_vocab_size = max(2, len(spec.signature) + 8)
    for rule in spec.rules:
        lhs_tokens = preorder_tokens(rule.lhs)
        rhs_tokens = preorder_tokens(rule.rhs)
        bits += elias_delta_bits(len(lhs_tokens) + len(rhs_tokens) + 1)
        bits += _theory_sequence_bits(lhs_tokens + ["RULESEP"] + rhs_tokens, theory_vocab_size)
    for macro in spec.macros:
        pattern_tokens = preorder_tokens(macro.pattern)
        bits += elias_delta_bits(len(pattern_tokens) + 1)
        bits += _theory_sequence_bits([f"MACRO:{macro.symbol}"] + pattern_tokens, theory_vocab_size)
    return bits


def translation_bits_for_maps(translation_maps: tuple[dict[str, str], ...] | list[dict[str, str]]) -> float:
    bits = 0.0
    for mapping in translation_maps:
        bits += elias_delta_bits(max(1, len(mapping)))
        for index, (placeholder, target) in enumerate(sorted(mapping.items())):
            bits += elias_delta_bits(index + 1)
            bits += math.log2(max(2, len(placeholder) + len(target)))
    return bits


def fit_trigram_lm(nodes: tuple[Node, ...] | list[Node]) -> TrigramLanguageModel:
    sequences = [_term_token_sequence(node) for node in nodes]
    vocabulary = sorted({token for sequence in sequences for token in sequence})
    context_totals: defaultdict[tuple[str, str], int] = defaultdict(int)
    trigram_counts: defaultdict[tuple[str, str, str], int] = defaultdict(int)
    for sequence in sequences:
        padded = ["<s>", "<s>", *sequence, "</s>"]
        for idx in range(2, len(padded)):
            context = (padded[idx - 2], padded[idx - 1])
            token = padded[idx]
            context_totals[context] += 1
            trigram_counts[(context[0], context[1], token)] += 1
    if "</s>" not in vocabulary:
        vocabulary.append("</s>")
    ordered_vocabulary = tuple(sorted(vocabulary))
    token_index = {token: index for index, token in enumerate(ordered_vocabulary)}
    ordered_contexts = tuple(sorted(context_totals))
    context_index = {context: index for index, context in enumerate(ordered_contexts)}
    vocab_size = max(2, len(ordered_vocabulary))
    unseen_context_log_probs = tuple(-math.log2(1.0 / vocab_size) for _ in ordered_vocabulary)
    context_log_probs: list[tuple[float, ...]] = []
    for context in ordered_contexts:
        total = context_totals[context]
        row: list[float] = []
        for token in ordered_vocabulary:
            count = trigram_counts.get((context[0], context[1], token), 0)
            probability = (count + 1.0) / (total + vocab_size)
            row.append(-math.log2(probability))
        context_log_probs.append(tuple(row))
    return TrigramLanguageModel(
        vocabulary=ordered_vocabulary,
        context_totals=dict(context_totals),
        trigram_counts=dict(trigram_counts),
        token_index=token_index,
        context_index=context_index,
        context_log_probs=tuple(context_log_probs),
        unseen_context_log_probs=unseen_context_log_probs,
    )


def elias_delta_bits(value: int) -> float:
    value = max(1, int(value))
    length = value.bit_length()
    return float(2 * (length.bit_length() - 1) + length)


def _sequence_bits(model: TrigramLanguageModel, sequence: list[str]) -> float:
    padded = ["<s>", "<s>", *sequence, "</s>"]
    vocab_size = max(2, len(model.vocabulary))
    bits = 0.0
    for idx in range(2, len(padded)):
        context = (padded[idx - 2], padded[idx - 1])
        token = padded[idx]
        count = model.trigram_counts.get((context[0], context[1], token), 0)
        total = model.context_totals.get(context, 0)
        probability = (count + 1.0) / (total + vocab_size)
        bits -= math.log2(probability)
    return bits


def _score_token_bits(
    model: TrigramLanguageModel,
    split: SplitSnapshot,
    token_sequences: list[list[str]],
    *,
    gpu_runtime: GpuRuntime | None,
) -> float:
    token_events = sum(len(sequence) + 1 for sequence in token_sequences)
    if _should_use_torch_token_scoring(split, token_events, gpu_runtime):
        scored = _score_token_bits_torch(model, token_sequences, gpu_runtime)
        if scored is not None:
            return scored
    bits = 0.0
    for sequence in token_sequences:
        bits += _sequence_bits(model, sequence)
    return bits


def _should_use_torch_token_scoring(
    split: SplitSnapshot,
    token_events: int,
    gpu_runtime: GpuRuntime | None,
) -> bool:
    if gpu_runtime is None or gpu_runtime.resolved_stack != "torch" or not _TORCH_AVAILABLE:
        return False
    return split.size >= _GPU_TERM_THRESHOLD or token_events >= _GPU_TOKEN_THRESHOLD


def _score_token_bits_torch(
    model: TrigramLanguageModel,
    token_sequences: list[list[str]],
    gpu_runtime: GpuRuntime | None,
) -> float | None:
    if gpu_runtime is None or gpu_runtime.resolved_stack != "torch" or not _TORCH_AVAILABLE:
        return None
    torch = import_optional_module("torch")
    apply_torch_runtime(gpu_runtime)
    context_ids: list[int] = []
    token_ids: list[int] = []
    unknown_mask: list[bool] = []
    for sequence in token_sequences:
        padded = ["<s>", "<s>", *sequence, "</s>"]
        for idx in range(2, len(padded)):
            context = (padded[idx - 2], padded[idx - 1])
            token = padded[idx]
            context_ids.append(model.context_index.get(context, -1))
            token_ids.append(model.token_index[token])
            unknown_mask.append(context not in model.context_index)
    if not token_ids:
        return 0.0
    device = gpu_runtime.torch_device
    token_tensor = torch.tensor(token_ids, dtype=torch.long, device=device)
    unknown_tensor = torch.tensor(unknown_mask, dtype=getattr(torch, "bool", torch.long), device=device)
    log_prob_dtype = getattr(torch, "float64", getattr(torch, "double", torch.float32))
    log_prob_table = torch.tensor(model.context_log_probs, dtype=log_prob_dtype, device=device)
    unseen_row = torch.tensor(model.unseen_context_log_probs, dtype=log_prob_dtype, device=device)
    total_bits = unseen_row[token_tensor].sum()
    if bool((~unknown_tensor).any()):
        context_tensor = torch.tensor(context_ids, dtype=torch.long, device=device)
        known_indices = (~unknown_tensor).nonzero(as_tuple=False).reshape(-1)
        total_bits = total_bits - unseen_row[token_tensor[known_indices]].sum()
        total_bits = total_bits + log_prob_table[context_tensor[known_indices], token_tensor[known_indices]].sum()
    return float(total_bits.detach().cpu().item())


def _term_token_sequence(node: Node) -> list[str]:
    return preorder_tokens(node)


def _theory_sequence_bits(tokens: list[str], vocabulary_size: int) -> float:
    if not tokens:
        return 0.0
    return float(len(tokens)) * math.log2(max(2, vocabulary_size))
