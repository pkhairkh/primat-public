from __future__ import annotations

import importlib
import importlib.util
import os
import subprocess
from dataclasses import dataclass
from typing import Iterable


_DEVICE_AUTO = "auto"
_DEVICE_CPU = "cpu"
_STACK_AUTO = "auto"
_STACK_NONE = "none"
_SUPPORTED_STACKS = {"torch", "cupy", "numba"}


class GpuRuntimeError(RuntimeError):
    pass


@dataclass(frozen=True)
class GpuRuntimeConfig:
    device: str = _DEVICE_AUTO
    gpu_stack: str = _STACK_AUTO
    gpu_memory_fraction: float | None = None
    gpu_batch_size: int = 64
    profile_hotspots: bool = False


@dataclass(frozen=True)
class GpuDeviceInfo:
    index: int
    name: str
    total_memory_mb: int
    used_memory_mb: int | None = None
    utilization_gpu: int | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "index": self.index,
            "name": self.name,
            "total_memory_mb": self.total_memory_mb,
            "used_memory_mb": self.used_memory_mb,
            "utilization_gpu": self.utilization_gpu,
        }


@dataclass(frozen=True)
class GpuRuntime:
    requested_device: str
    requested_stack: str
    resolved_device: str
    resolved_stack: str
    using_gpu: bool
    selected_device_index: int | None
    selected_device_name: str | None
    selected_total_memory_mb: int | None
    gpu_batch_size: int
    gpu_memory_fraction: float | None
    profile_hotspots: bool
    reason: str
    subsystem: str
    supports_gpu: bool
    available_stacks: dict[str, bool]
    visible_devices: tuple[GpuDeviceInfo, ...]

    @property
    def torch_device(self) -> str:
        if self.using_gpu and self.selected_device_index is not None:
            return f"cuda:{self.selected_device_index}"
        return "cpu"

    def to_json(self) -> dict[str, object]:
        return {
            "subsystem": self.subsystem,
            "supports_gpu": self.supports_gpu,
            "requested_device": self.requested_device,
            "requested_stack": self.requested_stack,
            "resolved_device": self.resolved_device,
            "resolved_stack": self.resolved_stack,
            "using_gpu": self.using_gpu,
            "selected_device_index": self.selected_device_index,
            "selected_device_name": self.selected_device_name,
            "selected_total_memory_mb": self.selected_total_memory_mb,
            "gpu_batch_size": self.gpu_batch_size,
            "gpu_memory_fraction": self.gpu_memory_fraction,
            "profile_hotspots": self.profile_hotspots,
            "reason": self.reason,
            "available_stacks": dict(self.available_stacks),
            "visible_devices": [device.to_json() for device in self.visible_devices],
        }

    def summary(self) -> str:
        location = self.resolved_device
        if self.selected_device_name is not None:
            location = f"{self.resolved_device} ({self.selected_device_name})"
        return f"{self.resolved_stack}@{location}"


def parse_device(value: str) -> str:
    text = str(value).strip().lower()
    if text in {_DEVICE_AUTO, _DEVICE_CPU, "cuda"}:
        return text
    if text.startswith("cuda:"):
        suffix = text.split(":", 1)[1]
        if suffix.isdigit():
            return f"cuda:{int(suffix)}"
    raise GpuRuntimeError(f"Unsupported device selector: {value!r}")


def parse_stack(value: str) -> str:
    text = str(value).strip().lower()
    if text in {_STACK_AUTO, _STACK_NONE, *_SUPPORTED_STACKS}:
        return text
    raise GpuRuntimeError(f"Unsupported GPU stack selector: {value!r}")


def resolve_gpu_runtime(
    config: GpuRuntimeConfig,
    *,
    subsystem: str,
    supports_gpu: bool,
    supported_stacks: Iterable[str] = (),
) -> GpuRuntime:
    requested_device = parse_device(config.device)
    requested_stack = parse_stack(config.gpu_stack)
    supported_stack_set = {parse_stack(stack) for stack in supported_stacks if stack not in {_STACK_AUTO, _STACK_NONE}}
    available_stacks = detect_stack_availability()
    visible_devices = detect_visible_cuda_devices()
    _validate_gpu_memory_fraction(config.gpu_memory_fraction)
    _validate_gpu_batch_size(config.gpu_batch_size)

    if not supports_gpu:
        if requested_device.startswith("cuda") or requested_stack not in {_STACK_AUTO, _STACK_NONE}:
            raise GpuRuntimeError(f"{subsystem} is CPU-only in v1 and does not accept GPU execution flags")
        return GpuRuntime(
            requested_device=requested_device,
            requested_stack=requested_stack,
            resolved_device=_DEVICE_CPU,
            resolved_stack=_STACK_NONE,
            using_gpu=False,
            selected_device_index=None,
            selected_device_name=None,
            selected_total_memory_mb=None,
            gpu_batch_size=int(config.gpu_batch_size),
            gpu_memory_fraction=config.gpu_memory_fraction,
            profile_hotspots=bool(config.profile_hotspots),
            reason="subsystem_cpu_only",
            subsystem=subsystem,
            supports_gpu=False,
            available_stacks=available_stacks,
            visible_devices=visible_devices,
        )

    if requested_stack in _SUPPORTED_STACKS and not available_stacks.get(requested_stack, False):
        raise GpuRuntimeError(f"Requested GPU stack '{requested_stack}' is not installed")
    if requested_stack in _SUPPORTED_STACKS and supported_stack_set and requested_stack not in supported_stack_set:
        raise GpuRuntimeError(f"{subsystem} GPU execution currently supports only: {', '.join(sorted(supported_stack_set))}")

    if requested_stack == _STACK_NONE:
        return _cpu_runtime(
            config=config,
            subsystem=subsystem,
            available_stacks=available_stacks,
            visible_devices=visible_devices,
            requested_device=requested_device,
            requested_stack=requested_stack,
            resolved_stack=_STACK_NONE,
            reason="stack_disabled",
        )

    chosen_stack = _choose_stack(
        requested_stack=requested_stack,
        supported_stacks=supported_stack_set,
        available_stacks=available_stacks,
        requested_device=requested_device,
    )
    if chosen_stack is None:
        if requested_device.startswith("cuda"):
            raise GpuRuntimeError("CUDA was explicitly requested but no supported GPU stack is available")
        return _cpu_runtime(
            config=config,
            subsystem=subsystem,
            available_stacks=available_stacks,
            visible_devices=visible_devices,
            requested_device=requested_device,
            requested_stack=requested_stack,
            resolved_stack=_STACK_NONE,
            reason="no_supported_gpu_stack",
        )

    if chosen_stack == "torch":
        torch = import_optional_module("torch")
        cuda_available = bool(torch.cuda.is_available())
    else:
        cuda_available = bool(visible_devices)

    if requested_device == _DEVICE_CPU:
        return _cpu_runtime(
            config=config,
            subsystem=subsystem,
            available_stacks=available_stacks,
            visible_devices=visible_devices,
            requested_device=requested_device,
            requested_stack=requested_stack,
            resolved_stack=chosen_stack,
            reason="explicit_cpu_request",
        )

    if not visible_devices or not cuda_available:
        if requested_device.startswith("cuda"):
            raise GpuRuntimeError(f"CUDA device request '{requested_device}' cannot be satisfied on this host")
        return _cpu_runtime(
            config=config,
            subsystem=subsystem,
            available_stacks=available_stacks,
            visible_devices=visible_devices,
            requested_device=requested_device,
            requested_stack=requested_stack,
            resolved_stack=chosen_stack,
            reason="cuda_unavailable_fallback_cpu",
        )

    selected_device = select_cuda_device(requested_device, visible_devices)
    return GpuRuntime(
        requested_device=requested_device,
        requested_stack=requested_stack,
        resolved_device=f"cuda:{selected_device.index}",
        resolved_stack=chosen_stack,
        using_gpu=True,
        selected_device_index=selected_device.index,
        selected_device_name=selected_device.name,
        selected_total_memory_mb=selected_device.total_memory_mb,
        gpu_batch_size=int(config.gpu_batch_size),
        gpu_memory_fraction=config.gpu_memory_fraction,
        profile_hotspots=bool(config.profile_hotspots),
        reason="cuda_selected",
        subsystem=subsystem,
        supports_gpu=True,
        available_stacks=available_stacks,
        visible_devices=visible_devices,
    )


def detect_stack_availability() -> dict[str, bool]:
    return {
        "torch": importlib.util.find_spec("torch") is not None,
        "cupy": importlib.util.find_spec("cupy") is not None,
        "numba": importlib.util.find_spec("numba") is not None,
    }


def detect_visible_cuda_devices() -> tuple[GpuDeviceInfo, ...]:
    fields = ("index", "name", "memory.total", "memory.used", "utilization.gpu")
    command = [
        "nvidia-smi",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(command, check=True, capture_output=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return ()
    devices: list[GpuDeviceInfo] = []
    for line in proc.stdout.splitlines():
        parts = [item.strip() for item in line.split(",")]
        if len(parts) != len(fields):
            continue
        try:
            devices.append(
                GpuDeviceInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    total_memory_mb=int(float(parts[2])),
                    used_memory_mb=int(float(parts[3])),
                    utilization_gpu=int(float(parts[4])),
                )
            )
        except ValueError:
            continue
    return tuple(sorted(devices, key=lambda device: device.index))


def select_cuda_device(requested_device: str, visible_devices: tuple[GpuDeviceInfo, ...]) -> GpuDeviceInfo:
    if requested_device.startswith("cuda:"):
        index = int(requested_device.split(":", 1)[1])
        for device in visible_devices:
            if device.index == index:
                return device
        raise GpuRuntimeError(f"Requested CUDA device {requested_device!r} is not visible")
    if requested_device == "cuda":
        return _pick_best_device(visible_devices)
    if requested_device == _DEVICE_AUTO:
        return _pick_best_device(visible_devices)
    raise GpuRuntimeError(f"Unexpected CUDA selection request: {requested_device!r}")


def import_optional_module(name: str):
    try:
        return importlib.import_module(name)
    except Exception as exc:  # pragma: no cover - exercised via failure handling in tests
        raise GpuRuntimeError(f"Optional dependency '{name}' could not be imported: {exc}") from exc


def apply_torch_runtime(runtime: GpuRuntime) -> None:
    if runtime.resolved_stack != "torch":
        return
    torch = import_optional_module("torch")
    if runtime.using_gpu:
        torch.cuda.set_device(runtime.selected_device_index)
        if runtime.gpu_memory_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(float(runtime.gpu_memory_fraction), runtime.selected_device_index)


def format_runtime_lines(runtime: GpuRuntime) -> list[str]:
    lines = [
        f"- requested_device={runtime.requested_device}",
        f"- requested_stack={runtime.requested_stack}",
        f"- resolved_device={runtime.resolved_device}",
        f"- resolved_stack={runtime.resolved_stack}",
        f"- using_gpu={runtime.using_gpu}",
        f"- reason={runtime.reason}",
    ]
    if runtime.selected_device_name is not None:
        lines.append(f"- selected_device_name={runtime.selected_device_name}")
    if runtime.selected_total_memory_mb is not None:
        lines.append(f"- selected_total_memory_mb={runtime.selected_total_memory_mb}")
    return lines


def _pick_best_device(visible_devices: tuple[GpuDeviceInfo, ...]) -> GpuDeviceInfo:
    if not visible_devices:
        raise GpuRuntimeError("No visible CUDA devices were detected")
    return min(
        visible_devices,
        key=lambda device: (
            device.utilization_gpu if device.utilization_gpu is not None else 10**9,
            (
                (device.used_memory_mb or 0) / max(1, device.total_memory_mb)
                if device.used_memory_mb is not None
                else 10**9
            ),
            device.index,
        ),
    )


def _choose_stack(
    *,
    requested_stack: str,
    supported_stacks: set[str],
    available_stacks: dict[str, bool],
    requested_device: str,
) -> str | None:
    if requested_stack in supported_stacks:
        return requested_stack
    if requested_stack == _STACK_AUTO:
        for stack in sorted(supported_stacks):
            if available_stacks.get(stack, False):
                return stack
        return None
    if requested_device == _DEVICE_CPU:
        return None
    return None


def _cpu_runtime(
    *,
    config: GpuRuntimeConfig,
    subsystem: str,
    available_stacks: dict[str, bool],
    visible_devices: tuple[GpuDeviceInfo, ...],
    requested_device: str,
    requested_stack: str,
    resolved_stack: str,
    reason: str,
) -> GpuRuntime:
    return GpuRuntime(
        requested_device=requested_device,
        requested_stack=requested_stack,
        resolved_device=_DEVICE_CPU,
        resolved_stack=resolved_stack,
        using_gpu=False,
        selected_device_index=None,
        selected_device_name=None,
        selected_total_memory_mb=None,
        gpu_batch_size=int(config.gpu_batch_size),
        gpu_memory_fraction=config.gpu_memory_fraction,
        profile_hotspots=bool(config.profile_hotspots),
        reason=reason,
        subsystem=subsystem,
        supports_gpu=True,
        available_stacks=available_stacks,
        visible_devices=visible_devices,
    )


def _validate_gpu_memory_fraction(value: float | None) -> None:
    if value is None:
        return
    fraction = float(value)
    if fraction <= 0.0 or fraction > 1.0:
        raise GpuRuntimeError("gpu_memory_fraction must be within (0, 1]")


def _validate_gpu_batch_size(value: int) -> None:
    if int(value) < 1:
        raise GpuRuntimeError("gpu_batch_size must be >= 1")
