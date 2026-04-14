# Project Structure

## Source Package

`src/prime_emergence/` contains the main implementation.

- `zk_strings/` holds the string-based search language, corpus construction, enumeration, discovery, campaign, and runtime code.
- `mmci/` holds MMCI engine components, candidate/world logic, law handling, benchmark code, and transfer-related machinery.
- top-level modules such as `digits.py`, `primes.py`, `gpu.py`, and `utils.py` provide supporting functionality used by the runners.

## Test Suite

`tests/` contains the staged public test subset.

- `test_zk_strings.py` and `test_zk_campaign.py` cover the public string-discovery path.
- MMCI tests cover runner behavior, core mechanics, transfer handling, GPU/runtime selection, and boundary cases.
- Tests tied directly to excluded local-only scripts were omitted from the public bundle.

## Scripts

`scripts/` contains selected public entrypoints.

- `run_zk_strings.py` and `run_zk_campaign.py` are the main public `zk_strings` runners.
- `run_mmci.py` and `run_mmci_benchmark.py` expose bounded MMCI execution and benchmark table generation.
- `run_mmci_contributor_candidate.py` provides a smaller MMCI contributor run path.
- `export_mmci_reservoir.py`, `aggregate_mmci_reservoir.py`, `classify_mmci_reservoir_runs.py`, and `extract_mmci_seed_package.py` support reservoir inspection and packaging.
- `generate_dataset.py` provides dataset generation utilities.

## Public Docs

The top-level markdown files explain release scope, structural layout, limitations, and the current evidence status of the repository without promoting unsupported claims.
