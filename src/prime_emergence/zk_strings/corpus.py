from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

from prime_emergence.digits import int_to_digits
from prime_emergence.utils import np_seed

_DIGIT_ALPHABET = "0123456789ABCDEFGHI"
_UNICODE_CHAR_BYTES = 4
_STRING_ARRAY_OVERHEAD_MULTIPLIER = 1.35


@dataclass(frozen=True)
class SearchSplit:
    name: str
    row_ids: np.ndarray
    channels: Dict[int, np.ndarray]
    masked_last_inputs: Dict[int, np.ndarray]
    masked_last_targets: Dict[int, np.ndarray]


@dataclass(frozen=True)
class SearchCorpus:
    max_n: int
    bases: tuple[int, ...]
    observed: SearchSplit
    heldout: SearchSplit


@dataclass(frozen=True)
class HiddenSidecar:
    row_ids: np.ndarray
    numbers: np.ndarray
    smallest_prime_factor: np.ndarray
    divisor_count: np.ndarray
    total_prime_factors: np.ndarray
    is_prime: np.ndarray
    is_square: np.ndarray
    is_semiprime: np.ndarray
    residues: Dict[int, np.ndarray]

    def take_rows(self, row_ids: np.ndarray) -> dict[str, np.ndarray]:
        idx = row_ids.astype(np.int64)
        out: dict[str, np.ndarray] = {
            "row_ids": self.row_ids[idx],
            "numbers": self.numbers[idx],
            "smallest_prime_factor": self.smallest_prime_factor[idx],
            "divisor_count": self.divisor_count[idx],
            "total_prime_factors": self.total_prime_factors[idx],
            "is_prime": self.is_prime[idx],
            "is_square": self.is_square[idx],
            "is_semiprime": self.is_semiprime[idx],
        }
        for mod, arr in self.residues.items():
            out[f"mod_{mod}"] = arr[idx]
        return out


@dataclass(frozen=True)
class CorpusMemoryEstimate:
    row_count: int
    observed_count: int
    heldout_count: int
    max_chars_by_base: Dict[int, int]
    raw_string_bytes: int
    estimated_peak_bytes: int
    overhead_multiplier: float

    @property
    def estimated_peak_mb(self) -> float:
        return float(self.estimated_peak_bytes) / (1024.0 * 1024.0)


def build_corpus(
    max_n: int,
    bases: Sequence[int],
    *,
    seed: int = 12345,
    observed_fraction: float = 0.8,
) -> tuple[SearchCorpus, HiddenSidecar]:
    if max_n < 2:
        raise ValueError("max_n must be >= 2")
    bases_tuple = tuple(sorted(int(base) for base in bases))
    if not bases_tuple:
        raise ValueError("At least one base is required")
    for base in bases_tuple:
        if base < 2 or base > len(_DIGIT_ALPHABET):
            raise ValueError(f"Base {base} is out of supported range [2, {len(_DIGIT_ALPHABET)}]")

    numbers = np.arange(2, int(max_n) + 1, dtype=np.int64)
    row_ids = np.arange(len(numbers), dtype=np.int64)
    all_channels = {base: _build_channel(numbers, base) for base in bases_tuple}
    all_inputs = {base: np.array([text[:-1] for text in channel], dtype=channel.dtype) for base, channel in all_channels.items()}
    all_targets = {base: np.array([text[-1] for text in channel], dtype="<U1") for base, channel in all_channels.items()}

    rng = np_seed(seed)
    perm = rng.permutation(len(numbers))
    cut, _ = _split_counts(len(numbers), observed_fraction)
    observed_rows = np.sort(row_ids[perm[:cut]])
    heldout_rows = np.sort(row_ids[perm[cut:]])

    observed = SearchSplit(
        name="observed",
        row_ids=observed_rows,
        channels={base: channel[observed_rows].copy() for base, channel in all_channels.items()},
        masked_last_inputs={base: values[observed_rows].copy() for base, values in all_inputs.items()},
        masked_last_targets={base: values[observed_rows].copy() for base, values in all_targets.items()},
    )
    heldout = SearchSplit(
        name="heldout",
        row_ids=heldout_rows,
        channels={base: channel[heldout_rows].copy() for base, channel in all_channels.items()},
        masked_last_inputs={base: values[heldout_rows].copy() for base, values in all_inputs.items()},
        masked_last_targets={base: values[heldout_rows].copy() for base, values in all_targets.items()},
    )
    corpus = SearchCorpus(max_n=int(max_n), bases=bases_tuple, observed=observed, heldout=heldout)
    sidecar = _build_hidden_sidecar(numbers)
    return corpus, sidecar


def estimate_corpus_memory(
    max_n: int,
    bases: Sequence[int],
    *,
    observed_fraction: float = 0.8,
    overhead_multiplier: float = _STRING_ARRAY_OVERHEAD_MULTIPLIER,
) -> CorpusMemoryEstimate:
    if max_n < 2:
        raise ValueError("max_n must be >= 2")
    bases_tuple = tuple(sorted(int(base) for base in bases))
    if not bases_tuple:
        raise ValueError("At least one base is required")
    for base in bases_tuple:
        if base < 2 or base > len(_DIGIT_ALPHABET):
            raise ValueError(f"Base {base} is out of supported range [2, {len(_DIGIT_ALPHABET)}]")

    row_count = int(max_n) - 1
    observed_count, heldout_count = _split_counts(row_count, observed_fraction)
    max_chars_by_base = {base: _digit_width(int(max_n), base) for base in bases_tuple}
    raw_string_bytes = 0
    for max_chars in max_chars_by_base.values():
        channel_bytes = row_count * max_chars * _UNICODE_CHAR_BYTES
        input_bytes = row_count * max_chars * _UNICODE_CHAR_BYTES
        target_bytes = row_count * _UNICODE_CHAR_BYTES
        # Peak build memory includes the original arrays plus the observed/heldout copies.
        raw_string_bytes += 2 * (channel_bytes + input_bytes + target_bytes)

    estimated_peak_bytes = int(round(float(raw_string_bytes) * float(overhead_multiplier)))
    return CorpusMemoryEstimate(
        row_count=row_count,
        observed_count=observed_count,
        heldout_count=heldout_count,
        max_chars_by_base=max_chars_by_base,
        raw_string_bytes=raw_string_bytes,
        estimated_peak_bytes=estimated_peak_bytes,
        overhead_multiplier=float(overhead_multiplier),
    )


def _build_channel(numbers: np.ndarray, base: int) -> np.ndarray:
    strings = [_encode_digits(int_to_digits(int(number), int(base))) for number in numbers.tolist()]
    return np.array(strings, dtype=f"<U{max(len(text) for text in strings)}")


def _encode_digits(digits: Sequence[int]) -> str:
    return "".join(_DIGIT_ALPHABET[int(digit)] for digit in digits)


def _split_counts(total_count: int, observed_fraction: float) -> tuple[int, int]:
    observed_count = max(1, min(total_count - 1, int(round(total_count * float(observed_fraction)))))
    return observed_count, total_count - observed_count


def _digit_width(value: int, base: int) -> int:
    width = 0
    current = max(1, int(value))
    while current > 0:
        width += 1
        current //= int(base)
    return max(1, width)


def _build_hidden_sidecar(numbers: np.ndarray) -> HiddenSidecar:
    max_n = int(numbers[-1])
    spf = _smallest_prime_factor_sieve(max_n)
    divisor_count = np.zeros_like(numbers, dtype=np.int32)
    total_prime_factors = np.zeros_like(numbers, dtype=np.int16)
    is_square = np.zeros_like(numbers, dtype=bool)
    is_semiprime = np.zeros_like(numbers, dtype=bool)

    for idx, n in enumerate(numbers.tolist()):
        rem = int(n)
        tau = 1
        omega = 0
        while rem > 1:
            p = int(spf[rem])
            exp = 0
            while rem % p == 0:
                rem //= p
                exp += 1
            tau *= exp + 1
            omega += exp
        divisor_count[idx] = int(tau)
        total_prime_factors[idx] = int(omega)
        root = int(np.sqrt(float(n)))
        is_square[idx] = root * root == n
        is_semiprime[idx] = omega == 2

    is_prime = divisor_count == 2
    residues = {
        mod: (numbers % mod).astype(np.int16)
        for mod in (2, 3, 4, 5, 6, 7, 8, 9, 10)
    }
    return HiddenSidecar(
        row_ids=np.arange(len(numbers), dtype=np.int64),
        numbers=numbers.copy(),
        smallest_prime_factor=spf[2:].astype(np.int32),
        divisor_count=divisor_count,
        total_prime_factors=total_prime_factors,
        is_prime=is_prime,
        is_square=is_square,
        is_semiprime=is_semiprime,
        residues=residues,
    )


def _smallest_prime_factor_sieve(limit: int) -> np.ndarray:
    spf = np.zeros(limit + 1, dtype=np.int32)
    for i in range(2, limit + 1):
        if spf[i] != 0:
            continue
        spf[i] = i
        if i > limit // i:
            continue
        start = i * i
        for j in range(start, limit + 1, i):
            if spf[j] == 0:
                spf[j] = i
    if limit >= 1:
        spf[1] = 1
    return spf
