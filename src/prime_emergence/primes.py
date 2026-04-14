from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np

# -------------------------
# Primality / prime generation (64-bit safe)
# -------------------------

def _mul_mod(a: int, b: int, mod: int) -> int:
    # Python ints are unbounded; safe.
    return (a * b) % mod

def _pow_mod(a: int, d: int, mod: int) -> int:
    return pow(a, d, mod)

def is_probable_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for 64-bit integers.
    Valid for n < 2^64 with this base set.
    """
    if n < 2:
        return False
    small_primes = [2,3,5,7,11,13,17,19,23,29,31,37]
    for p in small_primes:
        if n == p:
            return True
        if n % p == 0:
            return False
    # write n-1 = d*2^s
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    # Deterministic bases for <2^64 (well-known set)
    # See e.g. CP-algorithms / research results.
    test_bases = [2, 325, 9375, 28178, 450775, 9780504, 1795265022]
    for a in test_bases:
        if a % n == 0:
            continue
        x = _pow_mod(a, d, n)
        if x == 1 or x == n-1:
            continue
        composite = True
        for _ in range(s-1):
            x = _mul_mod(x, x, n)
            if x == n-1:
                composite = False
                break
        if composite:
            return False
    return True

def sieve_primes_upto(limit: int) -> List[int]:
    """Simple sieve up to limit (inclusive)."""
    if limit < 2:
        return []
    is_prime = np.ones(limit + 1, dtype=bool)
    is_prime[:2] = False
    for p in range(2, int(limit**0.5) + 1):
        if is_prime[p]:
            is_prime[p*p:limit+1:p] = False
    return np.flatnonzero(is_prime).astype(int).tolist()

def first_n_primes(n: int) -> List[int]:
    """Generate first n primes via expanding sieve."""
    if n <= 0:
        return []
    # crude upper bound for nth prime: n(log n + log log n) for n>=6
    if n < 6:
        limit = 15
    else:
        import math
        limit = int(n * (math.log(n) + math.log(math.log(n))) + 10)
    while True:
        ps = sieve_primes_upto(limit)
        if len(ps) >= n:
            return ps[:n]
        limit *= 2

def random_primes(count: int, low: int, high: int, seed: int = 0) -> List[int]:
    """Sample probable primes in [low, high)."""
    if not (0 <= low < high):
        raise ValueError("Require 0 <= low < high")
    rng = np.random.default_rng(int(seed))
    out: List[int] = []
    tries = 0
    while len(out) < count:
        tries += 1
        x = int(rng.integers(low, high))
        if x % 2 == 0:
            x += 1
        if x >= high:
            x = low | 1
        if is_probable_prime(x):
            out.append(x)
        if tries > 10_000_000:
            raise RuntimeError("Too many attempts; widen range.")
    return out

def semiprimes_from_primes(primes: List[int], count: int, seed: int = 0, allow_square: bool = False) -> Tuple[List[int], List[int], List[int]]:
    """Generate semiprimes n=p*q by sampling primes."""
    rng = np.random.default_rng(int(seed))
    ps = np.array(primes, dtype=np.int64)
    out_n: List[int] = []
    out_p: List[int] = []
    out_q: List[int] = []
    for _ in range(count):
        p = int(rng.choice(ps))
        q = int(rng.choice(ps))
        if not allow_square:
            while q == p:
                q = int(rng.choice(ps))
        n = int(p) * int(q)
        out_n.append(n)
        out_p.append(p)
        out_q.append(q)
    return out_n, out_p, out_q


