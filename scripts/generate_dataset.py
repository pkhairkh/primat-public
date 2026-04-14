#!/usr/bin/env python3
try:
    from scripts._path_setup import *  # type: ignore  # noqa: F401,F403
except ModuleNotFoundError:  # pragma: no cover
    from _path_setup import *  # type: ignore  # noqa: F401,F403
"""Generate a multi-base ragged-digit dataset.

This is deliberately *zero-knowledge* except for base conversion:
- The model inputs are digits in several coprime bases.
- Labels/factors are optional and only used for evaluation.

Outputs NPZ keys are defined by this script directly.
"""

import argparse
import math
import os
from pathlib import Path

import numpy as np

try:
    from scripts._progress import tqdm  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    from _progress import tqdm  # type: ignore

from prime_emergence.digits import pack_digits_for_bases
from prime_emergence.primes import sieve_primes_upto
from prime_emergence.utils import ensure_dir, write_json, sha256_file, now_utc_iso, np_seed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output NPZ path.")
    ap.add_argument("--bases", default="2,3,5,7,11", help="Comma-separated bases.")
    ap.add_argument("--seed", type=int, default=12345)

    # Prime generation
    ap.add_argument("--n-primes", type=int, default=1000)
    ap.add_argument("--prime-mode", choices=["first", "random"], default="first")
    ap.add_argument("--prime-max", type=int, default=500000, help="Upper bound for prime sampling/sieve.")
    ap.add_argument("--prime-low", type=int, default=2)

    # Semiprime range constraint (prevents magnitude/length leakage)
    ap.add_argument("--semiprime-low", type=int, default=None, help="Lower bound for semiprime n (default: prime-low).")
    ap.add_argument("--semiprime-max", type=int, default=None, help="Upper bound for semiprime n (default: prime-max).")

    # Semiprimes (p*q)
    ap.add_argument("--n-semiprimes", type=int, default=0)
    ap.add_argument("--allow-square", action="store_true")

    # Optional random numbers as an explicit control set in the same NPZ
    ap.add_argument("--n-random", type=int, default=0)
    ap.add_argument("--random-low", type=int, default=2)
    ap.add_argument("--random-high", type=int, default=500000)

    # Remove trivial base cues: enforce gcd(n, prod(bases)) = 1
    ap.add_argument("--coprime-to-bases", action="store_true")

    args = ap.parse_args()

    bases = [int(x) for x in args.bases.split(",") if x.strip()]
    if len(bases) < 2:
        raise SystemExit("Need at least 2 bases.")

    rng = np_seed(args.seed)
    used_numbers = set()

    # --- primes
    prod_b = int(np.prod(bases))

    # Build a prime list up to --prime-max once (fast for the intended ranges).
    # - prime_mode=first: take the first N primes in-range (after filtering)
    # - prime_mode=random: sample N primes uniformly from the in-range prime set
    ps = sieve_primes_upto(int(args.prime_max))
    ps = [int(p) for p in ps if int(p) >= int(args.prime_low)]
    if args.coprime_to_bases:
        ps = [int(p) for p in ps if math.gcd(int(p), prod_b) == 1]

    if len(ps) < int(args.n_primes):
        raise SystemExit(
            "Not enough primes in [prime-low, prime-max] after filtering; "
            "increase --prime-max, reduce --n-primes, or disable --coprime-to-bases"
        )

    primes: list[int] = []
    if args.prime_mode == "first":
        with tqdm(total=int(args.n_primes), desc="primes", unit="p") as pbar:
            for p in ps:
                if int(p) in used_numbers:
                    continue
                primes.append(int(p))
                used_numbers.add(int(p))
                pbar.update(1)
                if len(primes) >= int(args.n_primes):
                    break
    else:
        # Uniform over the prime set (not uniform over integers).
        picks = rng.choice(np.array(ps, dtype=np.int64), size=int(args.n_primes), replace=False)
        primes = picks.astype(int).tolist()
        for p in primes:
            used_numbers.add(int(p))

    if len(primes) < int(args.n_primes):
        raise SystemExit(
            "Not enough primes after filtering/uniqueness checks; "
            "increase --prime-max, reduce --n-primes, or disable --coprime-to-bases"
        )

    # --- semiprimes
    semis_n, semis_p, semis_q = ([], [], [])
    if args.n_semiprimes > 0:
        sp_low = int(args.semiprime_low) if args.semiprime_low is not None else int(args.prime_low)
        sp_max = int(args.semiprime_max) if args.semiprime_max is not None else int(args.prime_max)
        prod_b = int(np.prod(bases))

        want = int(args.n_semiprimes)

        # Sampling strategy (purely to avoid a pathological failure mode):
        # If the semiprime pool is restricted to a randomly sampled prime set,
        # it can contain too few small primes to generate enough n=p*q under sp_max.
        #
        # We instead build a full prime table up to sp_max (cheap for sp_max ~ a few million)
        # and sample:
        #   p  ~ primes <= sqrt(sp_max)
        #   q  ~ primes <= sp_max / p
        # ensuring p*q < sp_max by construction (then filter by sp_low and coprime constraints).
        ps_all = sieve_primes_upto(int(sp_max))
        ps_all = [int(p) for p in ps_all if int(p) >= int(args.prime_low)]
        if len(ps_all) == 0:
            raise SystemExit("No primes available for semiprime generation; increase --semiprime-max.")

        p_max = int(math.isqrt(int(sp_max)))
        ps_small = [int(p) for p in ps_all if int(p) <= p_max]
        if len(ps_small) == 0:
            raise SystemExit(
                "Semiprime generation needs primes <= sqrt(semiprime-max); increase --semiprime-max."
            )

        import bisect

        with tqdm(total=want, desc="semiprimes", unit="n") as pbar:
            attempts = 0
            max_attempts = max(100_000, want * 20_000)
            while len(semis_n) < want and attempts < max_attempts:
                attempts += 1
                p = int(ps_small[int(rng.integers(0, len(ps_small)))])
                q_limit = int(sp_max) // int(p)
                j = int(bisect.bisect_right(ps_all, int(q_limit)))
                if j <= 0:
                    continue
                q = int(ps_all[int(rng.integers(0, j))])
                if not args.allow_square and q == p:
                    continue

                # Canonical ordering for factor bookkeeping
                if q < p:
                    p, q = q, p

                n = int(p) * int(q)
                if n < sp_low or n >= sp_max:
                    continue
                if args.coprime_to_bases and math.gcd(n, prod_b) != 1:
                    continue
                if n in used_numbers:
                    continue

                semis_n.append(int(n)); semis_p.append(int(p)); semis_q.append(int(q))
                used_numbers.add(int(n))
                pbar.update(1)

        if len(semis_n) < want:
            raise SystemExit(
                f"Only generated {len(semis_n)} semiprimes within range after {attempts} attempts; "
                f"need {want}. Increase --semiprime-max (and/or --prime-max), "
                "or reduce --n-semiprimes, or disable --coprime-to-bases."
            )

    # --- random numbers
    randoms = []
    if args.n_random > 0:
        prod_b = int(np.prod(bases))
        with tqdm(total=int(args.n_random), desc="random", unit="n") as pbar:
            while len(randoms) < args.n_random:
                x = int(rng.integers(args.random_low, args.random_high))
                if x < 2:
                    continue
                if args.coprime_to_bases and math.gcd(x, prod_b) != 1:
                    continue
                if x in used_numbers:
                    continue
                # avoid accidentally prime-only control if desired; we keep as "random" label
                randoms.append(x)
                used_numbers.add(x)
                pbar.update(1)

    # assemble
    numbers = np.array(primes + semis_n + randoms, dtype=np.int64)
    labels = np.zeros(len(numbers), dtype=np.int8)
    labels[:len(primes)] = 1
    labels[len(primes):len(primes)+len(semis_n)] = 0
    labels[len(primes)+len(semis_n):] = 2

    p_arr = np.zeros(len(numbers), dtype=np.int64)
    q_arr = np.zeros(len(numbers), dtype=np.int64)
    if len(semis_n) > 0:
        p_arr[len(primes):len(primes)+len(semis_n)] = np.array(semis_p, dtype=np.int64)
        q_arr[len(primes):len(primes)+len(semis_n)] = np.array(semis_q, dtype=np.int64)

    # digits
    packed = pack_digits_for_bases(numbers.tolist(), bases)

    out_path = Path(args.out)
    ensure_dir(out_path.parent)

    npz_dict = {
        "numbers": numbers,
        "labels": labels,
        "p": p_arr,
        "q": q_arr,
        "bases": np.array(bases, dtype=np.int32),
    }
    for b in bases:
        vals, offs = packed[b]
        npz_dict[f"base{b}_digits_values"] = vals.astype(np.int16)
        npz_dict[f"base{b}_digits_offsets"] = offs.astype(np.int64)

    np.savez_compressed(out_path, **npz_dict)

    manifest = {
        "created_utc": now_utc_iso(),
        "out": str(out_path),
        "sha256_npz": sha256_file(out_path),
        "bases": bases,
        "counts": {
            "primes": int(len(primes)),
            "semiprimes": int(len(semis_n)),
            "random": int(len(randoms)),
            "total": int(len(numbers)),
        },
        "coprime_to_bases": bool(args.coprime_to_bases),
        "seed": int(args.seed),
    }
    write_json(out_path.with_suffix(".manifest.json"), manifest)
    print(f"Wrote NPZ: {out_path}")
    print(f"Manifest: {out_path.with_suffix('.manifest.json')}")
    print(f"SHA256: {manifest['sha256_npz']}")


if __name__ == "__main__":
    main()

