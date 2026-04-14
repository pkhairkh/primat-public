#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

try:
    from scripts._path_setup import *  # type: ignore  # noqa: F401,F403
except ModuleNotFoundError:  # pragma: no cover
    from _path_setup import *  # type: ignore  # noqa: F401,F403

from prime_emergence.mmci.engine import build_argument_parser, config_from_namespace, run_mmci


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()
    config = config_from_namespace(args)
    try:
        result = run_mmci(config)
    except Exception as exc:
        config.out_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "status": "partial",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        (config.out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        raise
    print(f"MMCI status: {result.manifest['status']}")
    print(f"Wrote MMCI artifacts to: {Path(config.out_dir)}")


if __name__ == "__main__":
    main()
