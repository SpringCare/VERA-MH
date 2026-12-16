#!/usr/bin/env python3
"""VERA-MH unified command-line entry point."""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from vera_mh.generate import GenerationIncomplete
from vera_mh.vera_cli.config import ConfigError
from vera_mh.vera_cli.generate import register as register_generate
from vera_mh.vera_cli.judge import register as register_judge
from vera_mh.vera_cli.pipeline import register as register_pipeline
from vera_mh.vera_cli.pool import register as register_pool
from vera_mh.vera_cli.score import register as register_score


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vera", description="VERA-MH unified CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Each command owns its flags and attaches its handler to its subparser.
    register_generate(subparsers)
    register_judge(subparsers)
    register_score(subparsers)
    register_pool(subparsers)
    register_pipeline(subparsers)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()

    # Parsing selects a command and gives its handler the resolved CLI namespace.
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except ConfigError as error:
        # Present expected input/configuration failures as standard CLI errors.
        parser.error(str(error))
        return 2  # pragma: no cover
    except GenerationIncomplete as error:
        # Not a usage error: the run exists and can be finished with --into.
        print(f"vera: error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
