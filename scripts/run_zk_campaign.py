#!/usr/bin/env python3
from __future__ import annotations

try:
    from scripts._path_setup import *  # type: ignore  # noqa: F401,F403
except ModuleNotFoundError:  # pragma: no cover
    from _path_setup import *  # type: ignore  # noqa: F401,F403

from prime_emergence.zk_strings.campaign import build_argument_parser, config_from_namespace, run_campaign


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()
    config = config_from_namespace(args)
    result = run_campaign(config)
    print(f"Campaign status: {result.manifest['status']}")
    print(f"Wrote campaign artifacts to: {config.root_dir}")


if __name__ == "__main__":
    main()
