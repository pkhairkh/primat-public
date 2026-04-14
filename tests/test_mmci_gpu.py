from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prime_emergence.gpu import GpuDeviceInfo, GpuRuntime
from prime_emergence.mmci.mdl import fit_mdl_model, score_split
from prime_emergence.mmci.proposers import LatentBatchRequest, benchmark_latent_backend, make_latent_backend, propose_latent_batch
from prime_emergence.mmci.terms import Term
from prime_emergence.mmci.worlds import GenerationBudgets, SplitSnapshot, WorldSnapshot, WorldSpec


class _FakeTensor:
    def __init__(self, data) -> None:
        self.data = np.asarray(data)
        self.device = "cpu"

    def to(self, device: str):
        self.device = device
        return self

    def reshape(self, *shape: int):
        return _FakeTensor(self.data.reshape(*shape))

    def mean(self, dim: int):
        return _FakeTensor(self.data.mean(axis=dim))

    def detach(self):
        return self

    def cpu(self):
        self.device = "cpu"
        return self

    def tolist(self):
        return self.data.tolist()

    def __getitem__(self, item):
        return _FakeTensor(self.data[item])


class _FakeEmbedding:
    devices: list[str] = []

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        self.embedding_dim = embedding_dim

    def to(self, device: str):
        self.__class__.devices.append(device)
        return self

    def eval(self):
        return self

    def __call__(self, tensor: _FakeTensor) -> _FakeTensor:
        base = tensor.data.astype(float)
        features = np.stack([base + float(offset) for offset in range(self.embedding_dim)], axis=-1)
        return _FakeTensor(features)


class _FakeLinear:
    devices: list[str] = []

    def __init__(self, in_features: int, out_features: int) -> None:
        self.in_features = in_features
        self.out_features = out_features

    def to(self, device: str):
        self.__class__.devices.append(device)
        return self

    def eval(self):
        return self

    def __call__(self, tensor: _FakeTensor) -> _FakeTensor:
        if tensor.data.ndim == 1:
            scores = tensor.data.reshape(-1, 1)
        else:
            scores = tensor.data.sum(axis=1, keepdims=True)
        return _FakeTensor(scores)


class _FakeContext:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeCuda:
    def __init__(self) -> None:
        self.selected_devices: list[int | None] = []

    def is_available(self) -> bool:
        return True

    def set_device(self, index: int | None) -> None:
        self.selected_devices.append(index)

    def set_per_process_memory_fraction(self, fraction: float, index: int | None) -> None:
        self.selected_devices.append(index)


class _FakeTorch:
    def __init__(self) -> None:
        self.cuda = _FakeCuda()
        self.nn = types.SimpleNamespace(Embedding=_FakeEmbedding, Linear=_FakeLinear)
        self.long = "long"

    def manual_seed(self, seed: int) -> None:
        self.seed = seed

    def tensor(self, data, dtype=None, device=None) -> _FakeTensor:
        return _FakeTensor(data)

    def inference_mode(self):
        return _FakeContext()

    def no_grad(self):
        return _FakeContext()


def _runtime(device: str, *, using_gpu: bool, index: int | None) -> GpuRuntime:
    visible = ()
    if index is not None:
        visible = (GpuDeviceInfo(index=index, name="RTX 2070 SUPER", total_memory_mb=8192, used_memory_mb=256, utilization_gpu=2),)
    return GpuRuntime(
        requested_device=device,
        requested_stack="torch",
        resolved_device=device,
        resolved_stack="torch",
        using_gpu=using_gpu,
        selected_device_index=index,
        selected_device_name="RTX 2070 SUPER" if index is not None else None,
        selected_total_memory_mb=8192 if index is not None else None,
        gpu_batch_size=2,
        gpu_memory_fraction=None,
        profile_hotspots=True,
        reason="test",
        subsystem="mmci",
        supports_gpu=True,
        available_stacks={"torch": True, "cupy": False, "numba": True},
        visible_devices=visible,
    )


def _fixture_snapshot() -> tuple[WorldSpec, WorldSnapshot]:
    spec = WorldSpec(
        world_id="fixture",
        signature={"c0": 0, "c1": 0, "f": 1, "g": 2},
        precedence=("c0", "c1", "f", "g"),
        root_weights={"f": 1.0, "g": 1.0},
        seed_term_strategy="fixture",
        rules=(),
        macros=(),
        normalization_strategy="innermost_left_to_right",
        budgets=GenerationBudgets(train_size=8, val_size=4, test_size=4),
        seed=7,
    )
    repeated = Term("f", (Term("c0", ()),))
    train = (
        Term("g", (repeated, repeated)),
        Term("g", (repeated, Term("c1", ()))),
        Term("g", (Term("c1", ()), repeated)),
        Term("g", (repeated, repeated)),
    )
    split = SplitSnapshot("train", train, train, tuple(() for _ in train), 0)
    val = SplitSnapshot("val", train, train, tuple(() for _ in train), 0)
    test = SplitSnapshot("test", train, train, tuple(() for _ in train), 0)
    snapshot = WorldSnapshot(spec, split, val, test, ("g", "f", "c0", "c1"), {"fixture": True}, True, None)
    return spec, snapshot


class MMCIGpuTests(unittest.TestCase):
    def test_latent_profile_keeps_candidate_order_and_uses_requested_devices(self) -> None:
        fake_torch = _FakeTorch()
        _FakeEmbedding.devices = []
        _FakeLinear.devices = []
        spec, snapshot = _fixture_snapshot()
        cpu_runtime = _runtime("cpu", using_gpu=False, index=None)
        gpu_runtime = _runtime("cuda:1", using_gpu=True, index=1)
        with mock.patch("prime_emergence.mmci.proposers._TORCH_AVAILABLE", True):
            with mock.patch("prime_emergence.mmci.proposers.import_optional_module", return_value=fake_torch):
                with mock.patch("prime_emergence.mmci.proposers.apply_torch_runtime", side_effect=lambda runtime: None):
                    profile = benchmark_latent_backend(
                        spec,
                        snapshot,
                        (),
                        cpu_runtime=cpu_runtime,
                        accelerator_runtime=gpu_runtime,
                        repeats=2,
                        max_candidates=4,
                        seed=11,
                    )
        self.assertEqual(profile.status, "ok")
        self.assertGreater(profile.candidate_count, 0)
        self.assertIn("cpu", _FakeEmbedding.devices)
        self.assertIn("cuda:1", _FakeEmbedding.devices)
        self.assertIn("cpu", _FakeLinear.devices)
        self.assertIn("cuda:1", _FakeLinear.devices)

    def test_cycle_level_latent_batch_matches_per_parent_ordering(self) -> None:
        fake_torch = _FakeTorch()
        _FakeEmbedding.devices = []
        _FakeLinear.devices = []
        spec, snapshot = _fixture_snapshot()
        gpu_runtime = _runtime("cuda:1", using_gpu=True, index=1)
        requests = (
            LatentBatchRequest(spec=spec, snapshot=snapshot, seed=11),
            LatentBatchRequest(spec=spec, snapshot=snapshot, seed=12),
        )
        with mock.patch("prime_emergence.mmci.proposers._TORCH_AVAILABLE", True):
            with mock.patch("prime_emergence.mmci.proposers.import_optional_module", return_value=fake_torch):
                with mock.patch("prime_emergence.mmci.proposers.apply_torch_runtime", side_effect=lambda runtime: None):
                    backend = make_latent_backend(runtime=gpu_runtime, prefer_torch=True)
                    batched = propose_latent_batch(
                        backend,
                        requests,
                        (),
                        max_candidates=4,
                        score_pool_size=16,
                    )
                    single = [
                        backend.propose(request.spec, request.snapshot, (), max_candidates=4, seed=request.seed)
                        for request in requests
                    ]
        self.assertEqual([[repr(edit) for edit in group] for group in single], [[repr(edit) for edit in group] for group in batched])
        self.assertIn("cuda:1", _FakeEmbedding.devices)
        self.assertIn("cuda:1", _FakeLinear.devices)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch required for MDL torch scoring test")
    def test_torch_token_scoring_matches_cpu_bits(self) -> None:
        spec, snapshot = _fixture_snapshot()
        repeated = Term("g", (Term("f", (Term("c0", ()),)), Term("f", (Term("c1", ()),))))
        terms = tuple(repeated for _ in range(2048))
        large_split = SplitSnapshot("large", terms, terms, tuple(() for _ in terms), 0)
        model = fit_mdl_model(spec, large_split)
        cpu_bits = score_split(model, large_split).token_bits
        torch_bits = score_split(model, large_split, gpu_runtime=_runtime("cpu", using_gpu=False, index=None)).token_bits
        self.assertAlmostEqual(cpu_bits, torch_bits, places=5)


if __name__ == "__main__":
    unittest.main()
