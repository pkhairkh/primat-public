from __future__ import annotations

import math
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import psutil
from threadpoolctl import threadpool_limits

_THREADPOOL_LIMITER = None
_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def resolve_jobs(value: str | int) -> int:
    if isinstance(value, int):
        requested = int(value)
    else:
        text = str(value).strip().lower()
        if text == "auto":
            physical = psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True) or 1
            return max(1, int(physical) - 2)
        requested = int(text)
    return max(1, requested)


def default_max_rss_mb() -> int:
    total_bytes = int(psutil.virtual_memory().total)
    return int(min(math.floor(0.75 * total_bytes / (1024**2)), 65536))


def multiprocessing_context():
    return mp.get_context(multiprocessing_context_name())


def multiprocessing_context_name() -> str:
    if os.name == "posix":
        methods = set(mp.get_all_start_methods())
        if "forkserver" in methods:
            return "forkserver"
    return "spawn"


def configure_parent_runtime(thread_limit: int = 1) -> None:
    _set_thread_env(thread_limit)
    _limit_threadpools(thread_limit)


def configure_worker_runtime(thread_limit: int = 1) -> None:
    _set_thread_env(thread_limit)
    _limit_threadpools(thread_limit)


def total_rss_mb() -> float:
    process = psutil.Process(os.getpid())
    total = float(process.memory_info().rss)
    for child in process.children(recursive=True):
        try:
            total += float(child.memory_info().rss)
        except psutil.Error:
            continue
    return total / (1024.0 * 1024.0)


@dataclass
class BudgetTracker:
    max_wall_seconds: float
    max_rss_mb: float
    start_time: float
    rss_peak_mb: float = 0.0
    time_fn: Callable[[], float] = time.monotonic
    rss_fn: Callable[[], float] = total_rss_mb

    def sample(self) -> float:
        current = float(self.rss_fn())
        self.rss_peak_mb = max(self.rss_peak_mb, current)
        return current

    def elapsed(self) -> float:
        return float(self.time_fn() - self.start_time)

    def budget_hit(self) -> str | None:
        if self.max_wall_seconds > 0 and self.elapsed() >= self.max_wall_seconds:
            return "max_wall_seconds"
        if self.max_rss_mb > 0:
            current = self.sample()
            if current >= self.max_rss_mb:
                return "max_rss_mb"
        else:
            self.sample()
        return None


def iter_batches(items: Sequence[str], batch_size: int) -> list[list[str]]:
    size = max(1, int(batch_size))
    return [list(items[start : start + size]) for start in range(0, len(items), size)]


def _set_thread_env(thread_limit: int) -> None:
    value = str(max(1, int(thread_limit)))
    for name in _THREAD_ENV_VARS:
        os.environ[name] = value


def _limit_threadpools(thread_limit: int) -> None:
    global _THREADPOOL_LIMITER
    _THREADPOOL_LIMITER = threadpool_limits(limits=max(1, int(thread_limit)))
