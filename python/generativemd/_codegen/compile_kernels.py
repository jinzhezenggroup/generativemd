"""CMake build-time codegen driver for GenerativeMD TensorIR-compiled headers."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Final

# Explicit contract between GenerativeMD's build-time codegen and the domain-agnostic
# tensor codegen modules in `generative-compiler`. Verified at CMake configure time.
REQUIRED_COMPILER_CONTRACT: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("generative_compiler.tensor.indexed_kernel", ("emit_indexed_stencil_header",)),
    (
        "generative_compiler.tensor.particle_mesh",
        ("ParticleMeshSpec", "emit_particle_mesh_header"),
    ),
    (
        "generative_compiler.tensor.constraint_kernel",
        ("ConstraintSuiteSpec", "emit_constraint_header"),
    ),
    ("generative_compiler.tensor.fused_loop", ("emit_fused_loop_header",)),
    (
        "generative_compiler.tensor.spatial_tile_pair",
        ("emit_spatial_tile_pair_header",),
    ),
    ("generative_compiler.tensor.frame_pullback", ("emit_frame_pullback_header",)),
    (
        "generative_compiler.tensor.periodic_spline_2d",
        ("emit_periodic_spline_2d_header",),
    ),
    (
        "generative_compiler.tensor.dense_fourier_pair",
        (
            "DenseCrossPairSpec",
            "FourierGramSpec",
            "emit_dense_fourier_pair_header",
        ),
    ),
)

CODEGEN_TARGETS: Final[tuple[str, ...]] = (
    "indexed",
    "particle_mesh",
    "constraints",
    "loops",
    "pairs",
    "frames",
    "dense_fourier",
)


def _ensure_python_root() -> None:
    py_root = str(Path(__file__).resolve().parents[2])
    if py_root not in sys.path:
        sys.path.insert(0, py_root)


def check_compiler_contract() -> list[str]:
    """Verify required ``generative-compiler`` modules and symbols are importable.

    Returns a list of missing module/symbol diagnostics (empty when valid).
    """
    missing: list[str] = []
    for mod_name, symbols in REQUIRED_COMPILER_CONTRACT:
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:  # noqa: BLE001
            missing.append(f"{mod_name} ({type(exc).__name__}: {exc})")
            continue
        for sym in symbols:
            if not hasattr(mod, sym):
                missing.append(f"{mod_name}.{sym} (missing attribute)")
    return missing


def _write_if_changed(path: Path, content: str) -> bool:
    """Write ``content`` only when changed to preserve incremental CMake timestamps."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return False
    path.write_text(content, encoding="utf-8")
    return True


def generate_target_headers(out_dir: Path, target: str) -> dict[str, int]:
    """Generate a single codegen target group into ``out_dir``."""
    _ensure_python_root()

    if target == "indexed":
        from generative_compiler.tensor.indexed_kernel import (
            emit_indexed_stencil_header,
        )

        from generativemd._codegen.topology_specs import (
            all_bonded_stencil_specs,
            all_pme_excl_stencil_specs,
        )

        stencil_hdr, _, n_sincos = emit_indexed_stencil_header(
            all_bonded_stencil_specs(),
            namespace="gmd::compiled_stencils",
            precisions=("fp64", "fp32_accum_fp64"),
            host_precisions=("fp64",),
            symbol_prefix="gmd_stencil",
            block_threads=128,
        )
        w1 = _write_if_changed(out_dir / "gmd_indexed_kernels.cuh", stencil_hdr)

        pme_excl_hdr, _, _ = emit_indexed_stencil_header(
            all_pme_excl_stencil_specs(),
            namespace="gmd::compiled_pme_excl",
            precisions=("fp64", "fp32_to_fp64", "fp32_accum_fp64"),
            host_precisions=("fp64",),
            symbol_prefix="gmd_pme_excl",
            block_threads=128,
        )
        w2 = _write_if_changed(out_dir / "gmd_pme_excl.cuh", pme_excl_hdr)
        return {"sincos_fused": n_sincos, "written": int(w1) + int(w2)}

    if target == "particle_mesh":
        from generative_compiler.tensor.particle_mesh import (
            ParticleMeshSpec,
            emit_particle_mesh_header,
        )

        pm_hdr = emit_particle_mesh_header(
            ParticleMeshSpec(precisions=("fp64", "fp32"), block_threads=128),
            namespace="gmd::compiled_pm",
            symbol_prefix="gmd_pm",
        )
        w = _write_if_changed(out_dir / "gmd_particle_mesh.cuh", pm_hdr)
        return {"sincos_fused": 0, "written": int(w)}

    if target == "constraints":
        from generative_compiler.tensor.constraint_kernel import (
            ConstraintSuiteSpec,
            emit_constraint_header,
        )

        cons_hdr = emit_constraint_header(
            ConstraintSuiteSpec(
                precisions=("fp64", "fp32_local_frame"), block_threads=128
            ),
            namespace="gmd::compiled_constraints",
            symbol_prefix="gmd_cons",
        )
        w = _write_if_changed(out_dir / "gmd_constraints.cuh", cons_hdr)
        return {"sincos_fused": 0, "written": int(w)}

    if target == "loops":
        from generative_compiler.tensor.fused_loop import emit_fused_loop_header

        from generativemd._codegen.integrator_specs import all_integrator_loop_specs

        loop_hdr, n_loop_sincos = emit_fused_loop_header(
            all_integrator_loop_specs(),
            namespace="gmd::compiled_loops",
            symbol_prefix="gmd_loop",
            block_threads=256,
        )
        w = _write_if_changed(out_dir / "gmd_fused_loops.cuh", loop_hdr)
        return {"sincos_fused": n_loop_sincos, "written": int(w)}

    if target == "pairs":
        from generative_compiler.tensor.spatial_tile_pair import (
            emit_spatial_tile_pair_header,
        )

        from generativemd._codegen.pair_specs import all_spatial_pair_specs

        pair_hdr = emit_spatial_tile_pair_header(
            all_spatial_pair_specs(),
            namespace="gmd::compiled_pairs",
            symbol_prefix="gmd_pair",
        )
        w = _write_if_changed(out_dir / "gmd_spatial_pairs.cuh", pair_hdr)
        return {"sincos_fused": 0, "written": int(w)}

    if target == "frames":
        from generative_compiler.tensor.frame_pullback import emit_frame_pullback_header
        from generative_compiler.tensor.periodic_spline_2d import (
            emit_periodic_spline_2d_header,
        )

        from generativemd._codegen.frame_specs import (
            all_frame_pullback_specs,
            all_periodic_spline_2d_specs,
        )

        frame_hdr = emit_frame_pullback_header(
            all_frame_pullback_specs(),
            namespace="gmd::compiled_frames",
            symbol_prefix="gmd_frame",
        )
        w1 = _write_if_changed(out_dir / "gmd_frame_pullback.cuh", frame_hdr)

        spline_hdr = emit_periodic_spline_2d_header(
            all_periodic_spline_2d_specs(),
            namespace="gmd::compiled_spline2d",
            symbol_prefix="gmd_sp2d",
        )
        w2 = _write_if_changed(out_dir / "gmd_periodic_spline2d.cuh", spline_hdr)
        return {"sincos_fused": 0, "written": int(w1) + int(w2)}

    if target == "dense_fourier":
        from generative_compiler.tensor.dense_fourier_pair import (
            emit_dense_fourier_pair_header,
        )

        from generativemd._codegen.qmmm_specs import (
            all_dense_cross_pair_specs,
            all_dense_fourier_specs,
        )

        dfp_hdr = emit_dense_fourier_pair_header(
            fourier_specs=all_dense_fourier_specs(),
            cross_pair_specs=all_dense_cross_pair_specs(),
            namespace="gmd::compiled_dense_fourier",
            symbol_prefix="gmd_dfp",
        )
        w = _write_if_changed(out_dir / "gmd_dense_fourier.cuh", dfp_hdr)
        return {"sincos_fused": 0, "written": int(w)}

    msg = f"Unknown codegen target {target!r}; expected one of {CODEGEN_TARGETS}"
    raise ValueError(msg)


def generate_all_headers(out_dir: Path) -> dict[str, int]:
    """Generate all build-time TensorIR-compiled CUDA/C++17 headers into ``out_dir``."""
    total_sincos = 0
    total_written = 0
    for target in CODEGEN_TARGETS:
        res = generate_target_headers(out_dir, target)
        total_sincos += res["sincos_fused"]
        total_written += res["written"]
    return {"sincos_fused": total_sincos, "written": total_written}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point invoked by CMake configure check and per-target codegen rules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-compiler",
        action="store_true",
        help="Verify required generative-compiler modules/symbols and exit.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Build directory for generated headers (e.g. ${CMAKE_BINARY_DIR}/generated).",
    )
    parser.add_argument(
        "--target",
        choices=(*CODEGEN_TARGETS, "all"),
        default="all",
        help="Generate only one incremental header group or all headers.",
    )
    args = parser.parse_args(argv)
    if args.check_compiler:
        missing = check_compiler_contract()
        if missing:
            details = "\n  - ".join(missing)
            sys.stderr.write(
                "[generativemd._codegen] generative-compiler contract check failed.\n"
                "Ensure a compatible `generative-compiler` package is installed or on PYTHONPATH.\n"
                f"Missing:\n  - {details}\n"
            )
            return 1
        print(
            f"[generativemd._codegen] generative-compiler contract OK "
            f"({len(REQUIRED_COMPILER_CONTRACT)} generic tensor modules verified)"
        )
        return 0

    if args.out_dir is None:
        parser.error("--out-dir is required unless --check-compiler is set")

    if args.target == "all":
        stats = generate_all_headers(args.out_dir)
    else:
        stats = generate_target_headers(args.out_dir, args.target)
    print(
        f"[generativemd._codegen] target={args.target} dir={args.out_dir} "
        f"(written={stats['written']}, sincos_fused={stats['sincos_fused']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
