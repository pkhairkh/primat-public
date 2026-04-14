"""Local progress-bar wrapper.

Keeps scripts optional-dependency friendly: if tqdm isn't installed, this degrades
to a no-op iterator wrapper.
"""

from __future__ import annotations

from typing import Iterable, Iterator, Optional, TypeVar, overload

T = TypeVar("T")

try:
    from tqdm.auto import tqdm as _tqdm  # type: ignore
except Exception:  # pragma: no cover
    _tqdm = None


class _NoTqdm:
    def __init__(self, iterable: Optional[Iterable[T]] = None, total: Optional[int] = None, **kwargs):
        self.iterable = iterable
        self.total = total

    def __iter__(self):
        if self.iterable is None:
            return iter(())
        return iter(self.iterable)

    def update(self, n: int = 1) -> None:
        return None

    def close(self) -> None:
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
        return None


@overload
def tqdm(it: Iterable[T], **kwargs) -> Iterator[T]: ...


@overload
def tqdm(*, total: int, **kwargs) -> "_NoTqdm": ...


def tqdm(it: Optional[Iterable[T]] = None, **kwargs):
    if _tqdm is None:
        return _NoTqdm(it, **kwargs)
    return _tqdm(it, **kwargs)


