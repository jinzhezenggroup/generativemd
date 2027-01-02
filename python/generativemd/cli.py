"""Command-line entry point (``gmd-py`` / ``python -m generativemd``)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from .catalog import sync_readme_catalog
from .core.compiler import (
    VALID_COMPILE_TARGETS,
    VALID_CUDA_PRECISIONS,
    potential,
    setup_gqc_compiler,
)
from .core.simulation import run_toml
from .core.system import load
from .core.toml_io import convert_gpumd_run_in


def build_parser() -> argparse.ArgumentParser:
    """Build the ``gmd-py`` command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="gmd-py",
        description="GenerativeMD Python driver: AOT potential compilation, format conversion, and TOML runner.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_setup = sub.add_parser(
        "setup-compiler",
        help="Clone or link the standalone Generative Compiler from GitHub main",
    )
    p_setup.add_argument(
        "--src",
        default=None,
        help="Existing local generative-compiler repository path (if omitted, clones GitHub main)",
    )
    p_setup.add_argument(
        "--repo",
        default="https://github.com/jinzhezenggroup/generative-compiler.git",
        help="Git URL to clone when --src is not given",
    )
    p_setup.add_argument(
        "--branch", default="main", help="Git branch to clone (default: main)"
    )
    p_setup.add_argument(
        "--update", action="store_true", help="Run git pull --ff-only if already cloned"
    )

    p_comp = sub.add_parser(
        "compile",
        help="AOT-compile any potential/checkpoint into a standalone .so bundle",
    )
    p_comp.add_argument(
        "target",
        help="Checkpoint file or preset name (e.g. dpa4c.pt, nep.txt, si, cho)",
    )
    p_comp.add_argument(
        "--frontend",
        default=None,
        help="Explicit frontend (deepmd, nep, sw, reaxff, mace, ...)",
    )
    p_comp.add_argument(
        "--species", default=None, help="Comma-separated element list (e.g. O,H)"
    )
    p_comp.add_argument(
        "--precision",
        default="fp32",
        choices=VALID_CUDA_PRECISIONS,
        help="Target numeric precision mode (default: fp32)",
    )
    p_comp.add_argument(
        "--target",
        dest="compile_target",
        default=None,
        choices=VALID_COMPILE_TARGETS,
        help="Compilation target backend: cuda, cpu (OpenMP C++17, no nvcc), both/universal (single zero-CUDA-dep .so for both CPU & GPU), or auto",
    )
    p_comp.add_argument(
        "--arch", default=None, help="CUDA SM architecture (e.g. 120, 90, 89)"
    )
    p_comp.add_argument("--out-dir", default=None, help="Output cache directory")

    p_run = sub.add_parser("run", help="Execute a declarative gmd.toml simulation")
    p_run.add_argument("toml", help="Path to gmd.toml")

    p_gpumd = sub.add_parser("from-gpumd", help="Convert GPUMD run.in into gmd.toml")
    p_gpumd.add_argument("run_in", help="Path to GPUMD run.in")
    p_gpumd.add_argument("--structure", default="model.xyz", help="Structure file path")
    p_gpumd.add_argument(
        "--bundle", default=None, help="Compiled .so path to write in [potential]"
    )
    p_gpumd.add_argument("-o", "--output", default="gmd.toml", help="Output TOML path")

    p_conv = sub.add_parser(
        "convert", help="Convert structure between XYZ, POSCAR, LAMMPS, GROMACS, AMBER"
    )
    p_conv.add_argument("input", help="Input structure file")
    p_conv.add_argument("output", help="Output file (.extxyz, .xyz, or .data)")
    p_conv.add_argument(
        "--topology", default=None, help="Optional .top or .prmtop topology"
    )
    p_conv.add_argument(
        "--elements", default=None, help="Comma-separated elements for LAMMPS data"
    )

    p_docs = sub.add_parser(
        "sync-docs",
        help="Auto-generate or verify the supported-methods catalog in README.md from live registries",
    )
    p_docs.add_argument(
        "--readme", default=None, help="Path to README.md (default: repository root)"
    )
    p_docs.add_argument(
        "--check",
        action="store_true",
        help="Verify README.md is in sync without writing",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "setup-compiler":
        pth = setup_gqc_compiler(
            src_dir=args.src,
            repo_url=args.repo,
            branch=args.branch,
            update=args.update,
        )
        from generative_compiler.mlip.spec import list_mlip_frontends

        fes = list_mlip_frontends()
        print(f"Linked GenerativeQC TensorIR compiler via: {pth}")
        print(f"Registered frontends ({len(fes)}): {', '.join(fes)}")
        return 0

    if args.cmd == "compile":
        sp = [s for s in args.species.split(",") if s] if args.species else None
        archs = (args.arch,) if args.arch else None
        extra_kwargs: dict[str, Any] = {}
        if args.compile_target is not None:
            extra_kwargs["target"] = args.compile_target
        bnd = potential(
            args.target,
            frontend=args.frontend,
            species=sp,
            precision=args.precision,
            cuda_archs=archs,
            cache_dir=args.out_dir,
            force_recompile=True,
            **extra_kwargs,
        )
        if len(bnd.so_paths) > 1:
            print("Compiled bundle:", ", ".join(str(p) for p in bnd.so_paths))
        else:
            print(f"Compiled bundle: {bnd.so_path}")
        return 0

    if args.cmd == "run":
        run_toml(args.toml, verbose=True)
        return 0

    if args.cmd == "from-gpumd":
        txt = convert_gpumd_run_in(
            args.run_in, structure_file=args.structure, compiled_bundle=args.bundle
        )
        Path(args.output).write_text(txt, encoding="utf-8")
        print(f"Wrote {args.output}")
        return 0

    if args.cmd == "convert":
        elems = [s for s in args.elements.split(",") if s] if args.elements else None
        sys_obj = load(args.input, topology=args.topology, elements=elems)
        out_p = Path(args.output)
        if out_p.suffix.lower() in (".xyz", ".extxyz"):
            sys_obj.write_extxyz(out_p)
        else:
            sys_obj.write_lammps_data(out_p)
        print(f"Converted {sys_obj.n_atoms} atoms -> {out_p}")
        return 0

    if args.cmd == "sync-docs":
        ok = sync_readme_catalog(args.readme, check_only=args.check)
        if args.check:
            if not ok:
                print(
                    "README.md auto-catalog is out of sync; run `gmd-py sync-docs`.",
                    file=sys.stderr,
                )
                return 1
            print("README.md auto-catalog is up to date.")
        else:
            print("Synced auto-generated supported-methods catalog in README.md.")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
