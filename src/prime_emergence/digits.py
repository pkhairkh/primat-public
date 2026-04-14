from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

# -------------------------
# Base conversion (integer -> digits)
# -------------------------

def int_to_digits(n: int, base: int) -> List[int]:
    """Convert a nonnegative integer to digits in given base (MSD->LSD).
    No leading zeros. For n=0 returns [0].
    """
    if base < 2:
        raise ValueError("base must be >=2")
    if n < 0:
        raise ValueError("n must be nonnegative")
    if n == 0:
        return [0]
    out: List[int] = []
    x = n
    while x > 0:
        x, r = divmod(x, base)
        out.append(int(r))
    out.reverse()
    return out

def digits_to_ragged(values_list: List[List[int]], dtype=np.int16) -> Tuple[np.ndarray, np.ndarray]:
    """Pack a list of digit lists into ragged (values, offsets)."""
    n = len(values_list)
    lengths = np.array([len(v) for v in values_list], dtype=np.int64)
    offsets = np.zeros(n + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths, dtype=np.int64)
    total = int(offsets[-1])
    values = np.empty(total, dtype=dtype)
    k = 0
    for v in values_list:
        L = len(v)
        values[k:k+L] = np.asarray(v, dtype=dtype)
        k += L
    return values, offsets

def pack_digits_for_bases(numbers: Sequence[int], bases: Sequence[int]) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Compute ragged digits for each base."""
    out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for b in bases:
        vals = [int_to_digits(int(n), int(b)) for n in numbers]
        out[int(b)] = digits_to_ragged(vals, dtype=np.int16)
    return out

# -------------------------
# Controls: shuffle / random digits
# -------------------------

def shuffle_positions_keep_msd_nonzero(digits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shuffle digit positions, but enforce first digit nonzero (avoid leading zero).
    Operates on one number's digit vector (MSD->LSD).
    """
    d = np.array(digits, copy=True)
    if len(d) <= 1:
        return d
    perm = rng.permutation(len(d))
    d = d[perm]
    if d[0] == 0:
        nz = np.flatnonzero(d != 0)
        if len(nz) == 0:
            # all zeros: leave as is
            return d
        j = int(nz[0])
        d[0], d[j] = d[j], d[0]
    return d

def random_digits_length_matched(L: int, base: int, rng: np.random.Generator) -> np.ndarray:
    """Length-matched random digits (MSD nonzero)."""
    if L <= 0:
        raise ValueError("L must be positive")
    if base < 2:
        raise ValueError("base must be >=2")
    d = np.empty(L, dtype=np.int16)
    d[0] = rng.integers(1, base, dtype=np.int16)  # 1..base-1
    if L > 1:
        d[1:] = rng.integers(0, base, size=L-1, dtype=np.int16)
    return d

def random_digits_marginal_matched(L: int, base: int, p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample digits iid from a provided marginal distribution p over {0..base-1},
    with MSD forced nonzero.
    """
    if len(p) != base:
        raise ValueError("p must have length base")
    p = np.asarray(p, dtype=np.float64)
    p = p / (p.sum() + 1e-12)
    d = rng.choice(np.arange(base), size=L, replace=True, p=p).astype(np.int16)
    if d[0] == 0:
        # resample until nonzero; bounded expected time if p0 < 1
        for _ in range(20):
            x = int(rng.choice(np.arange(1, base), p=(p[1:]/(p[1:].sum()+1e-12))))
            d[0] = x
            if d[0] != 0:
                break
        if d[0] == 0:
            d[0] = 1
    return d

def compute_digit_marginal(values: np.ndarray, offsets: np.ndarray, base: int) -> np.ndarray:
    """Empirical digit marginal across all positions for a base."""
    counts = np.bincount(values.astype(np.int64), minlength=base).astype(np.float64)
    return counts / (counts.sum() + 1e-12)


