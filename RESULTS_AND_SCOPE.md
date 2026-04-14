# Results And Scope

## What Is Implemented

The public bundle contains implementation for:

- bounded string-based pattern discovery over digit-string corpora
- MMCI runs with manifest generation and transfer-related outputs
- structural export and aggregation utilities for MMCI runs
- benchmark and campaign helpers for the staged public paths

## What Workflows Exist

The cleanest public workflow is the `zk_strings` runner and campaign layer.

The MMCI side of the public bundle supports:

- direct MMCI runs
- bounded contributor-candidate runs
- export and aggregation of structural reservoirs
- benchmark table generation

## What This Repo Demonstrates

As evidence of work, the repository demonstrates:

- nontrivial research-oriented code
- explicit bounded search and evaluation infrastructure
- runner and manifest design
- testing and runtime handling
- discipline around partial results and negative branches

## What Is Not Claimed

This bundle does not claim:

- general symbolic discovery closure
- theorem-proving capability
- arithmetic-oracle closure
- complete reproduction of all historical internal experiments

The omitted pieces are primarily local operational wrappers and artifact-coupled orchestration, not the whole implementation surface.
