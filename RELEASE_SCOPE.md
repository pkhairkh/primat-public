# Release Scope

## Included

This GitHub staging bundle includes:

- the `src/` package
- a public subset of `tests/`
- selected public scripts
- rewritten public documentation
- `pyproject.toml`
- `LICENSE`
- `.gitignore`

## Excluded

The bundle excludes:

- scripts with embedded absolute local paths
- host-specific overnight launch wrappers
- GPU-validation helpers tied to one machine profile
- historical prime-utility orchestration that depended on local artifact reservoirs
- tests that imported excluded scripts directly

## Rationale

This is a public evidence repository. The goal is to preserve the real implementation structure while removing local operational residue and avoiding overstatement. When a file was too coupled to one machine or one historical artifact layout, exclusion was preferred over patching.
