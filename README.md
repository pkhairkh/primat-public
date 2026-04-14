# PRIMAT

PRIMAT is a research codebase for symbolic and string-based pattern discovery. The repository combines a bounded `zk_strings` search pipeline over digit-string corpora with MMCI components for candidate generation, evaluation, transfer analysis, and structural reservoir export.

This public release is a restrained evidence-of-work bundle. It exposes source code, tests, selected scripts, and minimal documentation. It does not attempt to publish every historical runner, every local orchestration layer, or every artifact set used during earlier internal experimentation.

## Project Overview

The codebase contains:

- string-oriented pattern discovery over raw digit representations
- controlled candidate generation and evaluation
- MMCI runners and supporting export/aggregation utilities
- bounded experimental runner design with explicit limits and manifests

## Public Release Scope

Included in this bundle:

- source code under `src/`
- tests under `tests/`
- selected public scripts under `scripts/`
- public-facing documentation

Not included in this bundle:

- private local workflows
- host-specific overnight wrappers
- scripts with embedded local artifact paths
- a full internal artifact dump
- benchmark-closure or theorem-discovery claims

## Supported Public Workflows

The primary public workflow is `zk_strings`:

```bash
python scripts/run_zk_strings.py \
  --max-n 5000 \
  --bases 2,3,5,7,10 \
  --pattern-max-len 3 \
  --gap-max 2 \
  --position-max 3 \
  --max-boolean-depth 2 \
  --top-k-concepts 25 \
  --top-k-statements 40 \
  --jobs auto \
  --batch-size 128 \
  --max-candidates 250000 \
  --max-wall-seconds 1800 \
  --max-rss-mb 65536 \
  --checkpoint-every 500 \
  --out-dir runs/zk_strings_demo
```

The fixed campaign wrapper is also staged:

```bash
python scripts/run_zk_campaign.py \
  --root-dir runs/zk_campaign
```

Bounded MMCI entrypoints are included for direct experimentation and reservoir preparation:

```bash
python scripts/run_mmci.py --out-dir runs/mmci_demo
python scripts/run_mmci_contributor_candidate.py --out-dir runs/mmci_candidate
python scripts/export_mmci_reservoir.py --run-dir runs/mmci_demo
```

## Historical / Internal / Non-Primary Workflows

Some MMCI-to-`zk_strings` bridge and prime-utility orchestration paths were not promoted into this public bundle. The available versions of those wrappers were tied to historical local artifact reservoirs or host-specific execution assumptions. They were excluded rather than patched in place.

## Repository Layout

- `src/prime_emergence/`: core package, including `zk_strings`, MMCI, digit utilities, and GPU/runtime helpers
- `tests/`: public test subset for staged modules and runners
- `scripts/`: selected entrypoints and export utilities suitable for public inspection
- top-level docs: release scope, structure, results/scope, and limitations

## Running The Public Workflows

Install the package in a Python 3.12 environment, then invoke scripts with relative paths from the repository root. No public workflow in this README depends on a private absolute path or a specific host layout.

Run the staged test suite with:

```bash
python -m unittest discover -s tests -v
```

MMCI supports CPU and runtime-detected GPU execution, but the public release does not present one machine or one GPU index as a universal default.

## Current Evidence Status

This repository shows:

- nontrivial research tooling for bounded symbolic and string-based search
- candidate evaluation and ranking infrastructure
- MMCI runner design with manifests and transfer-related outputs
- export and aggregation utilities for structural reservoir analysis
- tests covering core behaviors, runtime handling, and public runners
- explicit boundedness and negative-result discipline in the public framing

## Limitations

This release does not claim:

- solved symbolic discovery
- theorem discovery or theorem proving closure
- closed arithmetic-oracle success
- universal reproducibility across all historical experiments

Some historical or internal workflows are intentionally omitted. The staged public bundle should be read as a coherent partial release, not as a full lab dump.

## License

This public release is licensed under Apache License 2.0. See `LICENSE`.
