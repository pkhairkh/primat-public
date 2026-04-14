from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from prime_emergence.gpu import (
    GpuDeviceInfo,
    GpuRuntimeConfig,
    GpuRuntimeError,
    parse_device,
    resolve_gpu_runtime,
)


class _FakeCuda:
    def is_available(self) -> bool:
        return True


class _FakeTorch:
    def __init__(self) -> None:
        self.cuda = _FakeCuda()


class GpuRuntimeTests(unittest.TestCase):
    def test_parse_device_accepts_cpu_auto_and_cuda_selectors(self) -> None:
        self.assertEqual(parse_device("cpu"), "cpu")
        self.assertEqual(parse_device("auto"), "auto")
        self.assertEqual(parse_device("cuda"), "cuda")
        self.assertEqual(parse_device("cuda:1"), "cuda:1")

    def test_cpu_only_subsystem_rejects_explicit_gpu_request(self) -> None:
        with self.assertRaises(GpuRuntimeError):
            resolve_gpu_runtime(
                GpuRuntimeConfig(device="cuda:1", gpu_stack="torch"),
                subsystem="zk_strings",
                supports_gpu=False,
            )

    def test_auto_falls_back_to_cpu_when_supported_stack_is_missing(self) -> None:
        with mock.patch("prime_emergence.gpu.detect_stack_availability", return_value={"torch": False, "cupy": False, "numba": True}):
            with mock.patch("prime_emergence.gpu.detect_visible_cuda_devices", return_value=()):
                runtime = resolve_gpu_runtime(
                    GpuRuntimeConfig(device="auto", gpu_stack="auto"),
                    subsystem="mmci",
                    supports_gpu=True,
                    supported_stacks={"torch"},
                )
        self.assertEqual(runtime.resolved_device, "cpu")
        self.assertEqual(runtime.resolved_stack, "none")
        self.assertFalse(runtime.using_gpu)

    def test_explicit_torch_stack_fails_fast_when_torch_is_missing(self) -> None:
        with mock.patch("prime_emergence.gpu.detect_stack_availability", return_value={"torch": False, "cupy": False, "numba": False}):
            with self.assertRaises(GpuRuntimeError):
                resolve_gpu_runtime(
                    GpuRuntimeConfig(device="cuda:1", gpu_stack="torch"),
                    subsystem="mmci",
                    supports_gpu=True,
                    supported_stacks={"torch"},
                )

    def test_explicit_cupy_stack_fails_fast_when_cupy_is_missing(self) -> None:
        with mock.patch("prime_emergence.gpu.detect_stack_availability", return_value={"torch": True, "cupy": False, "numba": True}):
            with self.assertRaises(GpuRuntimeError):
                resolve_gpu_runtime(
                    GpuRuntimeConfig(device="cuda:1", gpu_stack="cupy"),
                    subsystem="mmci",
                    supports_gpu=True,
                    supported_stacks={"torch"},
                )

    def test_auto_selects_least_utilized_visible_device(self) -> None:
        devices = (
            GpuDeviceInfo(index=0, name="RTX 5090", total_memory_mb=24564, used_memory_mb=18000, utilization_gpu=97),
            GpuDeviceInfo(index=1, name="RTX 2070 SUPER", total_memory_mb=8192, used_memory_mb=256, utilization_gpu=2),
        )
        with mock.patch("prime_emergence.gpu.detect_stack_availability", return_value={"torch": True, "cupy": False, "numba": True}):
            with mock.patch("prime_emergence.gpu.detect_visible_cuda_devices", return_value=devices):
                with mock.patch("prime_emergence.gpu.import_optional_module", return_value=_FakeTorch()):
                    runtime = resolve_gpu_runtime(
                        GpuRuntimeConfig(device="auto", gpu_stack="torch"),
                        subsystem="mmci",
                        supports_gpu=True,
                        supported_stacks={"torch"},
                    )
        self.assertTrue(runtime.using_gpu)
        self.assertEqual(runtime.selected_device_index, 1)
        self.assertEqual(runtime.resolved_device, "cuda:1")


if __name__ == "__main__":
    unittest.main()
