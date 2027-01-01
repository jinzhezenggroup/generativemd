#!/usr/bin/env python3
"""Regenerate or drift-check Mode A AOT AMBER/GROMACS CUDA headers via generative-compiler.

Usage:
    python tools/regenerate_amber_kernels.py [--out-dir src/engine/generated] [--check]
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Entry point invoked manually, by CMake build-time codegen, or by drift tests."""
    repo_root = Path(__file__).resolve().parent.parent
    default_out = repo_root / "src" / "engine" / "generated"

    parser = argparse.ArgumentParser(
        description="Regenerate Mode A AOT AMBER/GROMACS CUDA headers via generative-compiler."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_out,
        help="Output directory for generated `.cuh` headers (default: src/engine/generated).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that existing headers match compiler output byte-for-byte without writing.",
    )
    args = parser.parse_args(argv)

    try:
        amber_codegen = importlib.import_module(
            "generative_compiler.mlip.amber_codegen"
        )
        generate_amber_cuda_headers = amber_codegen.generate_amber_cuda_headers
    except ImportError as exc:
        print(
            "Error: `generative_compiler.mlip.amber_codegen` is not available in this Python "
            f"environment ({exc}). Install/upgrade `generative-compiler` first.",
            file=sys.stderr,
        )
        return 2

    try:
        written = generate_amber_cuda_headers(args.out_dir, check_only=args.check)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.check:
        print(
            f"OK: Mode A AMBER CUDA headers in {args.out_dir} are in sync with generative-compiler."
        )
    elif written:
        names = ", ".join(p.name for p in written)
        print(
            f"Generated {len(written)} Mode A AMBER CUDA header(s) in {args.out_dir}: {names}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
