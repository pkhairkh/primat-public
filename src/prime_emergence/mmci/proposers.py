from __future__ import annotations

import importlib.util
import math
import time
from dataclasses import dataclass
from dataclasses import replace
from typing import Protocol

from prime_emergence.gpu import GpuRuntime, apply_torch_runtime, import_optional_module
from prime_emergence.utils import np_seed

from .edits import AddMacro, AddRule, TheoryEdit
from .terms import Node, Term, Var, anti_unify, collect_subterms, contains_vars, node_count, preorder_tokens, root_symbol, serialize
from .worlds import WorldSnapshot, WorldSpec, RewriteRule, apply_edit, termination_rank, validate_rule

_TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@dataclass(frozen=True)
class LatentBatchRequest:
    spec: WorldSpec
    snapshot: WorldSnapshot
    seed: int


class LatentProposerBackend(Protocol):
    name: str
    runtime: GpuRuntime

    def propose(
        self,
        spec: WorldSpec,
        snapshot: WorldSnapshot,
        archive: tuple[TheoryEdit, ...],
        *,
        max_candidates: int,
        seed: int,
        gpu_batch_size_override: int | None = None,
    ) -> list[TheoryEdit]:
        ...


class HeuristicLatentBackend:
    name = "heuristic"

    def __init__(self, runtime: GpuRuntime | None = None) -> None:
        self.runtime = runtime

    def propose(
        self,
        spec: WorldSpec,
        snapshot: WorldSnapshot,
        archive: tuple[TheoryEdit, ...],
        *,
        max_candidates: int,
        seed: int,
        gpu_batch_size_override: int | None = None,
    ) -> list[TheoryEdit]:
        _ = gpu_batch_size_override
        rng = np_seed(seed)
        candidates: list[TheoryEdit] = []
        frequent_subtrees = collect_subterms(snapshot.train.normalized_terms)
        ordered_subtrees = sorted(
            frequent_subtrees.values(),
            key=lambda item: (-item[1], -node_count(item[0]), serialize(item[0])),
        )
        nonconstants = [symbol for symbol, arity in spec.signature.items() if arity > 0]
        constants = [symbol for symbol, arity in spec.signature.items() if arity == 0]
        for edit in archive:
            if len(candidates) >= max_candidates:
                break
            if isinstance(edit, AddRule):
                lhs_root = root_symbol(edit.lhs)
                rhs_root = root_symbol(edit.rhs)
                for target_root in nonconstants:
                    if target_root == lhs_root or spec.signature[target_root] != spec.signature.get(lhs_root or "", -1):
                        continue
                    vars_ = tuple(Var(f"x{i}") for i in range(spec.signature[target_root]))
                    lhs = Term(target_root, vars_)
                    rhs: Node = vars_[0] if vars_ else Term(constants[0], ())
                    if rhs_root in constants:
                        rhs = Term(rhs_root, ())
                    proposal = AddRule(edit_id=f"latent_rule_{len(candidates)}", lhs=lhs, rhs=rhs)
                    if _structurally_valid_rule(proposal) and validate_rule(RewriteRule(proposal.edit_id, proposal.lhs, proposal.rhs), spec.signature, spec.precedence):
                        candidates.append(proposal)
                        break
            elif isinstance(edit, AddMacro) and isinstance(edit.pattern, Term) and len(spec.signature) < spec.budgets.max_symbols:
                symbol = fresh_symbol(spec, prefix="lm")
                candidates.append(AddMacro(edit_id=f"latent_macro_{len(candidates)}", symbol=symbol, pattern=edit.pattern))
        for subtree, count in ordered_subtrees:
            if len(candidates) >= max_candidates:
                break
            if count < 2 or contains_vars(subtree) or not isinstance(subtree, Term):
                continue
            if node_count(subtree) >= 3 and len(spec.signature) < spec.budgets.max_symbols:
                symbol = fresh_symbol(spec, prefix="lh")
                candidates.append(AddMacro(edit_id=f"latent_macro_{len(candidates)}", symbol=symbol, pattern=subtree))
            root = root_symbol(subtree)
            if root is None or spec.signature.get(root, 0) <= 0:
                continue
            arity = spec.signature[root]
            vars_ = tuple(Var(f"x{i}") for i in range(arity))
            lhs = Term(root, vars_)
            rhs: Node = vars_[0] if vars_ else Term(constants[0], ())
            if constants and rng.random() < 0.5:
                rhs = Term(constants[int(rng.integers(0, len(constants)))], ())
            proposal = AddRule(edit_id=f"latent_rule_{len(candidates)}", lhs=lhs, rhs=rhs)
            if _structurally_valid_rule(proposal) and validate_rule(RewriteRule(proposal.edit_id, proposal.lhs, proposal.rhs), spec.signature, spec.precedence):
                candidates.append(proposal)
        return _dedupe_edits(candidates)[:max_candidates]


class TorchLatentBackend:
    name = "torch"

    def __init__(self, runtime: GpuRuntime) -> None:
        self.runtime = runtime
        self._embedding = None
        self._scorer = None
        self._torch_module = None
        self._device: str | None = None
        self._hash_size = 1024
        self._hidden_dim = 32
        self._sequence_cap = 64

    def propose(
        self,
        spec: WorldSpec,
        snapshot: WorldSnapshot,
        archive: tuple[TheoryEdit, ...],
        *,
        max_candidates: int,
        seed: int,
        gpu_batch_size_override: int | None = None,
    ) -> list[TheoryEdit]:
        if not _TORCH_AVAILABLE:
            return HeuristicLatentBackend(self.runtime).propose(spec, snapshot, archive, max_candidates=max_candidates, seed=seed)
        proposals = self.propose_batch(
            (LatentBatchRequest(spec=spec, snapshot=snapshot, seed=seed),),
            archive,
            max_candidates=max_candidates,
            score_pool_size=max(32, int(self.runtime.gpu_batch_size), max_candidates * 8),
            gpu_batch_size_override=gpu_batch_size_override,
        )
        return proposals[0] if proposals else []

    def propose_batch(
        self,
        requests: tuple[LatentBatchRequest, ...],
        archive: tuple[TheoryEdit, ...],
        *,
        max_candidates: int,
        score_pool_size: int,
        gpu_batch_size_override: int | None = None,
    ) -> list[list[TheoryEdit]]:
        if not requests:
            return []
        if not _TORCH_AVAILABLE:
            heuristic = HeuristicLatentBackend(self.runtime)
            return [
                heuristic.propose(
                    request.spec,
                    request.snapshot,
                    archive,
                    max_candidates=max_candidates,
                    seed=request.seed,
                )
                for request in requests
            ]
        total_pool_size = max(
            len(requests) * max_candidates,
            int(score_pool_size),
            int(self.runtime.gpu_batch_size),
        )
        per_request_pool = max(max_candidates, int(math.ceil(total_pool_size / max(1, len(requests)))))
        candidate_groups = self._collect_batch_candidates(requests, archive, per_request_pool)
        flat_candidates = [(request_index, candidate) for request_index, group in enumerate(candidate_groups) for candidate in group]
        if not flat_candidates:
            return [[] for _ in requests]
        torch = import_optional_module("torch")
        apply_torch_runtime(self.runtime)
        torch.manual_seed(int(min(request.seed for request in requests)))
        scores = self._score_candidates(
            torch,
            [candidate for _, candidate in flat_candidates],
            gpu_batch_size_override=gpu_batch_size_override,
        )
        ranked_groups: list[list[tuple[float, str, TheoryEdit]]] = [[] for _ in requests]
        for (request_index, candidate), score in zip(flat_candidates, scores, strict=True):
            ranked_groups[request_index].append((float(score), _edit_signature(candidate), candidate))
        selected: list[list[TheoryEdit]] = []
        for group in ranked_groups:
            ordered = sorted(group, key=lambda item: (-item[0], item[1]))
            selected.append([candidate for _, _, candidate in ordered[:max_candidates]])
        return selected

    def _ensure_model(self, torch, device: str):
        if self._torch_module is not torch or self._device != device or self._embedding is None or self._scorer is None:
            self._embedding = torch.nn.Embedding(self._hash_size, self._hidden_dim).to(device)
            self._scorer = torch.nn.Linear(self._hidden_dim, 1).to(device)
            self._embedding.eval()
            self._scorer.eval()
            self._torch_module = torch
            self._device = device
        return self._embedding, self._scorer

    def _collect_batch_candidates(
        self,
        requests: tuple[LatentBatchRequest, ...],
        archive: tuple[TheoryEdit, ...],
        per_request_pool: int,
    ) -> list[list[TheoryEdit]]:
        heuristic = HeuristicLatentBackend(self.runtime)
        return [
            heuristic.propose(
                request.spec,
                request.snapshot,
                archive,
                max_candidates=per_request_pool,
                seed=request.seed,
            )
            for request in requests
        ]

    def _score_candidates(self, torch, candidates: list[TheoryEdit], *, gpu_batch_size_override: int | None = None) -> list[float]:
        device = self.runtime.torch_device
        embedding, scorer = self._ensure_model(torch, device)
        input_ids = torch.tensor(
            [_encode_edit_signature(_edit_signature(candidate), self._hash_size, self._sequence_cap) for candidate in candidates],
            dtype=torch.long,
            device=device,
        )
        batch_size = max(1, min(int(gpu_batch_size_override or self.runtime.gpu_batch_size), len(candidates)))
        context = getattr(torch, "inference_mode", torch.no_grad)
        scores: list[float] = []
        with context():
            for start in range(0, len(candidates), batch_size):
                batch = input_ids[start : start + batch_size]
                embedded = embedding(batch)
                batch_scores = scorer(embedded.mean(dim=1)).reshape(-1).detach().cpu().tolist()
                scores.extend(float(score) for score in batch_scores)
        return scores


@dataclass(frozen=True)
class LatentProfile:
    status: str
    reason: str
    cpu_seconds: float | None
    accelerator_seconds: float | None
    speedup: float | None
    repeats: int
    candidate_count: int
    cpu_runtime: dict[str, object]
    accelerator_runtime: dict[str, object]

    def to_json(self) -> dict[str, object]:
        return {
            "status": self.status,
            "reason": self.reason,
            "cpu_seconds": self.cpu_seconds,
            "accelerator_seconds": self.accelerator_seconds,
            "speedup": self.speedup,
            "repeats": self.repeats,
            "candidate_count": self.candidate_count,
            "cpu_runtime": self.cpu_runtime,
            "accelerator_runtime": self.accelerator_runtime,
        }


def make_latent_backend(*, runtime: GpuRuntime, prefer_torch: bool) -> LatentProposerBackend:
    if runtime.resolved_stack == "torch":
        return TorchLatentBackend(runtime)
    if prefer_torch and _TORCH_AVAILABLE:
        return TorchLatentBackend(runtime)
    return HeuristicLatentBackend(runtime)


def propose_latent_batch(
    backend: LatentProposerBackend,
    requests: tuple[LatentBatchRequest, ...],
    archive: tuple[TheoryEdit, ...],
    *,
    max_candidates: int,
    score_pool_size: int,
    gpu_batch_size_override: int | None = None,
) -> list[list[TheoryEdit]]:
    if not requests:
        return []
    if isinstance(backend, TorchLatentBackend):
        return backend.propose_batch(
            requests,
            archive,
            max_candidates=max_candidates,
            score_pool_size=score_pool_size,
            gpu_batch_size_override=gpu_batch_size_override,
        )
    return [
        backend.propose(
            request.spec,
            request.snapshot,
            archive,
            max_candidates=max_candidates,
            seed=request.seed,
            gpu_batch_size_override=gpu_batch_size_override,
        )
        for request in requests
    ]


def benchmark_latent_backend(
    spec: WorldSpec,
    snapshot: WorldSnapshot,
    archive: tuple[TheoryEdit, ...],
    *,
    cpu_runtime: GpuRuntime,
    accelerator_runtime: GpuRuntime,
    repeats: int,
    max_candidates: int,
    seed: int,
) -> LatentProfile:
    if accelerator_runtime.resolved_stack != "torch":
        return LatentProfile(
            status="skipped",
            reason="accelerator_runtime_is_not_torch",
            cpu_seconds=None,
            accelerator_seconds=None,
            speedup=None,
            repeats=int(repeats),
            candidate_count=0,
            cpu_runtime=cpu_runtime.to_json(),
            accelerator_runtime=accelerator_runtime.to_json(),
        )
    if not _TORCH_AVAILABLE:
        return LatentProfile(
            status="skipped",
            reason="torch_unavailable",
            cpu_seconds=None,
            accelerator_seconds=None,
            speedup=None,
            repeats=int(repeats),
            candidate_count=0,
            cpu_runtime=cpu_runtime.to_json(),
            accelerator_runtime=accelerator_runtime.to_json(),
        )
    cpu_backend = TorchLatentBackend(cpu_runtime)
    accelerator_backend = TorchLatentBackend(accelerator_runtime)
    cpu_total = 0.0
    accelerator_total = 0.0
    cpu_candidates: list[TheoryEdit] = []
    accelerator_candidates: list[TheoryEdit] = []
    for repeat_index in range(max(1, int(repeats))):
        step_seed = int(seed) + repeat_index
        started = time.perf_counter()
        cpu_candidates = cpu_backend.propose(spec, snapshot, archive, max_candidates=max_candidates, seed=step_seed)
        cpu_total += time.perf_counter() - started
        started = time.perf_counter()
        accelerator_candidates = accelerator_backend.propose(spec, snapshot, archive, max_candidates=max_candidates, seed=step_seed)
        accelerator_total += time.perf_counter() - started
    if _candidate_signatures(cpu_candidates) != _candidate_signatures(accelerator_candidates):
        return LatentProfile(
            status="mismatch",
            reason="cpu_gpu_candidate_order_mismatch",
            cpu_seconds=cpu_total,
            accelerator_seconds=accelerator_total,
            speedup=None,
            repeats=int(repeats),
            candidate_count=len(cpu_candidates),
            cpu_runtime=cpu_runtime.to_json(),
            accelerator_runtime=accelerator_runtime.to_json(),
        )
    speedup = (cpu_total / accelerator_total) if accelerator_total > 0.0 else None
    return LatentProfile(
        status="ok",
        reason="profile_complete",
        cpu_seconds=cpu_total,
        accelerator_seconds=accelerator_total,
        speedup=speedup,
        repeats=int(repeats),
        candidate_count=len(cpu_candidates),
        cpu_runtime=cpu_runtime.to_json(),
        accelerator_runtime=accelerator_runtime.to_json(),
    )


def propose_subtree_macros(spec: WorldSpec, snapshot: WorldSnapshot, *, max_candidates: int) -> list[TheoryEdit]:
    if len(spec.signature) >= spec.budgets.max_symbols:
        return []
    counts = collect_subterms(snapshot.train.normalized_terms)
    candidates: list[TheoryEdit] = []
    ranked = sorted(
        counts.values(),
        key=lambda item: (
            -_macro_priority(item[0], item[1], world_family=spec.world_family),
            -item[1],
            -node_count(item[0]),
            serialize(item[0]),
        ),
    )
    for subtree, count in ranked:
        if len(candidates) >= max_candidates:
            break
        if count < 2 or contains_vars(subtree) or not isinstance(subtree, Term):
            continue
        if node_count(subtree) < 2:
            continue
        if _tiny_constant_macro(subtree):
            continue
        symbol = fresh_symbol(spec, prefix="m")
        candidates.append(AddMacro(edit_id=f"macro_{len(candidates)}", symbol=symbol, pattern=subtree))
    return _dedupe_edits(candidates)


def propose_antiunify_rules(spec: WorldSpec, snapshot: WorldSnapshot, *, max_candidates: int, seed: int) -> list[TheoryEdit]:
    rng = np_seed(seed)
    buckets: dict[tuple[str | None, int], list[Term]] = {}
    for node in snapshot.train.normalized_terms:
        if not isinstance(node, Term):
            continue
        key = (root_symbol(node), len(node.args))
        buckets.setdefault(key, []).append(node)
    candidates: list[TheoryEdit] = []
    for _, bucket in sorted(buckets.items(), key=lambda item: (-len(item[1]), item[0])):
        if len(candidates) >= max_candidates:
            break
        if len(bucket) < 2:
            continue
        sample_size = min(len(bucket), 6)
        indices = list(range(sample_size))
        for left_index in indices:
            for right_index in indices[left_index + 1 :]:
                left = bucket[left_index]
                right = bucket[right_index]
                proposal = _rule_from_pair(spec, left, right)
                if proposal is not None:
                    candidates.append(proposal)
                if len(candidates) >= max_candidates:
                    break
            if len(candidates) >= max_candidates:
                break
    for raw, normalized, trace in zip(snapshot.train.raw_terms, snapshot.train.normalized_terms, snapshot.train.rewrite_steps):
        if len(candidates) >= max_candidates:
            break
        if not trace or raw == normalized:
            continue
        proposal = _rule_from_pair(spec, raw, normalized)
        if proposal is not None:
            candidates.append(proposal)
    rng.shuffle(candidates)
    return _dedupe_edits(candidates)[:max_candidates]


def mutate_world(spec: WorldSpec, *, max_children: int, seed: int) -> list[WorldSpec]:
    rng = np_seed(seed)
    children: list[WorldSpec] = []
    nonconstants = [symbol for symbol, arity in spec.signature.items() if arity > 0]
    constants = [symbol for symbol, arity in spec.signature.items() if arity == 0]
    if nonconstants:
        for _ in range(min(2, max_children)):
            target = nonconstants[int(rng.integers(0, len(nonconstants)))]
            root_weights = dict(spec.root_weights)
            factor = float(rng.uniform(0.8, 1.7)) if spec.world_family == "recursive_structural" and spec.signature.get(target) == 2 else float(rng.uniform(0.6, 1.5))
            root_weights[target] = max(0.05, root_weights.get(target, 0.5) * factor)
            children.append(
                replace(
                    spec,
                    world_id=f"{spec.world_id}_mutw_{len(children)}",
                    root_weights=root_weights,
                    parent_world_id=spec.world_id,
                    seed=spec.seed + len(children) + 1,
                )
            )
    if len(spec.precedence) >= 2 and len(children) < max_children:
        precedence = list(spec.precedence)
        i = int(rng.integers(0, len(precedence)))
        j = int(rng.integers(0, len(precedence)))
        precedence[i], precedence[j] = precedence[j], precedence[i]
        children.append(
            replace(
                spec,
                world_id=f"{spec.world_id}_mutp_{len(children)}",
                precedence=tuple(precedence),
                parent_world_id=spec.world_id,
                seed=spec.seed + len(children) + 1,
            )
        )
    if len(spec.rules) < spec.budgets.max_rules and nonconstants and constants and len(children) < max_children:
        symbol = nonconstants[int(rng.integers(0, len(nonconstants)))]
        arity = spec.signature[symbol]
        vars_ = tuple(Var(f"x{i}") for i in range(arity))
        lhs = Term(symbol, vars_)
        rhs: Node = vars_[0] if vars_ else Term(constants[0], ())
        if constants and rng.random() < (0.2 if spec.world_family == "recursive_structural" else 0.5):
            rhs = Term(constants[int(rng.integers(0, len(constants)))], ())
        rule = RewriteRule(f"{spec.world_id}_mutrule_{len(children)}", lhs, rhs)
        proposal = AddRule(rule.rule_id, rule.lhs, rule.rhs)
        if _structurally_valid_rule(proposal) and validate_rule(rule, spec.signature, spec.precedence):
            children.append(
                replace(
                    spec,
                    world_id=f"{spec.world_id}_mutr_{len(children)}",
                    rules=tuple(list(spec.rules) + [rule]),
                    parent_world_id=spec.world_id,
                    seed=spec.seed + len(children) + 1,
                )
            )
    if spec.rules and len(children) < max_children:
        drop_index = int(rng.integers(0, len(spec.rules)))
        rules = tuple(rule for idx, rule in enumerate(spec.rules) if idx != drop_index)
        children.append(
            replace(
                spec,
                world_id=f"{spec.world_id}_mutdrop_{len(children)}",
                rules=rules,
                parent_world_id=spec.world_id,
                seed=spec.seed + len(children) + 1,
            )
        )
    if len(spec.signature) < spec.budgets.max_symbols and len(children) < max_children:
        arity = int(rng.integers(0, 4))
        symbol = fresh_symbol(spec, prefix="g")
        signature = dict(spec.signature)
        signature[symbol] = arity
        precedence = tuple(list(spec.precedence) + [symbol])
        root_weights = dict(spec.root_weights)
        if arity > 0:
            root_weights[symbol] = 0.5
        children.append(
            replace(
                spec,
                world_id=f"{spec.world_id}_muts_{len(children)}",
                signature=signature,
                precedence=precedence,
                root_weights=root_weights,
                parent_world_id=spec.world_id,
                seed=spec.seed + len(children) + 1,
            )
        )
    return children[:max_children]


def fresh_symbol(spec: WorldSpec, *, prefix: str) -> str:
    index = 0
    while True:
        symbol = f"{prefix}{index}"
        if symbol not in spec.signature:
            return symbol
        index += 1


def _rule_from_pair(spec: WorldSpec, left: Node, right: Node) -> TheoryEdit | None:
    if left == right:
        return None
    lhs, rhs = _orient_pair(left, right)
    if lhs == rhs:
        return None
    if node_count(rhs) >= node_count(lhs):
        return None
    if len(preorder_tokens(rhs)) >= len(preorder_tokens(lhs)):
        return None
    proposal = AddRule(edit_id=f"rule_{serialize(lhs)}->{serialize(rhs)}", lhs=lhs, rhs=rhs)
    if _structurally_valid_rule(proposal) and validate_rule(RewriteRule(proposal.edit_id, proposal.lhs, proposal.rhs), spec.signature, spec.precedence):
        return proposal
    generalized = anti_unify(left, right)
    if isinstance(generalized, Term) and not contains_vars(generalized):
        return None
    if generalized == left or generalized == right:
        return None
    shorter = right if node_count(right) < node_count(left) else left
    candidate = AddRule(edit_id=f"anti_{serialize(generalized)}", lhs=lhs, rhs=shorter)
    if _structurally_valid_rule(candidate) and validate_rule(RewriteRule(candidate.edit_id, candidate.lhs, candidate.rhs), spec.signature, spec.precedence):
        return candidate
    return None


def _structurally_valid_rule(edit: AddRule) -> bool:
    if not isinstance(edit.lhs, Term):
        return False
    rhs = edit.rhs
    if isinstance(rhs, Var):
        return False
    if isinstance(rhs, Term) and not rhs.args and edit.lhs.args:
        return False
    return True


def _tiny_constant_macro(node: Term) -> bool:
    if contains_vars(node):
        return False
    return len(node.args) > 1 and node_count(node) <= 3 and _all_constant_terms(node)


def _macro_priority(node: Node, count: int, *, world_family: str = "default") -> float:
    recursive_bonus = 2.0 if isinstance(node, Term) and any(isinstance(arg, Term) and arg.symbol == node.symbol for arg in node.args) else 0.0
    constant_penalty = -3.0 if isinstance(node, Term) and _tiny_constant_macro(node) else 0.0
    structural_bonus = 1.5 if world_family == "recursive_structural" and isinstance(node, Term) and node_count(node) >= 4 and any(isinstance(arg, Term) for arg in node.args) else 0.0
    return float(count) + recursive_bonus + structural_bonus + constant_penalty + (0.1 * node_count(node))


def _all_constant_terms(node: Node) -> bool:
    if not isinstance(node, Term):
        return False
    if not node.args:
        return True
    return all(_all_constant_terms(arg) for arg in node.args if isinstance(arg, Term))


def _orient_pair(left: Node, right: Node) -> tuple[Node, Node]:
    left_key = (node_count(left), serialize(left))
    right_key = (node_count(right), serialize(right))
    if left_key > right_key:
        return left, right
    return right, left


def _dedupe_edits(edits: list[TheoryEdit]) -> list[TheoryEdit]:
    seen: set[str] = set()
    unique: list[TheoryEdit] = []
    for edit in edits:
        key = _edit_signature(edit)
        if key in seen:
            continue
        seen.add(key)
        unique.append(edit)
    return unique


def _edit_signature(edit: TheoryEdit) -> str:
    applied = apply_edit  # local alias for static analyzers; avoids unused import complaints.
    _ = applied
    return repr(edit)


def _candidate_signatures(candidates: list[TheoryEdit]) -> tuple[str, ...]:
    return tuple(_edit_signature(candidate) for candidate in candidates)


def _encode_edit_signature(text: str, hash_size: int, sequence_cap: int) -> list[int]:
    values = [((ord(char) * 131) + index) % max(2, hash_size) for index, char in enumerate(text[:sequence_cap])]
    if len(values) < sequence_cap:
        values.extend([0] * (sequence_cap - len(values)))
    return values
