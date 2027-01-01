"""CMake build-time codegen driver for GenerativeMD TensorIR-compiled headers."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _write_if_changed(path: Path, content: str) -> bool:
    """Write ``content`` only when changed to preserve incremental CMake timestamps."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return False
    path.write_text(content, encoding="utf-8")
    return True


def generate_all_headers(out_dir: Path) -> dict[str, int]:
    """Generate all build-time TensorIR-compiled CUDA/C++17 headers into ``out_dir``."""
    py_root = str(Path(__file__).resolve().parents[2])
    if py_root not in sys.path:
        sys.path.insert(0, py_root)

    from generative_compiler.tensor.constraint_kernel import (
        ConstraintSuiteSpec,
        emit_constraint_header,
    )
    from generative_compiler.tensor.frame_pullback import emit_frame_pullback_header
    from generative_compiler.tensor.fused_loop import emit_fused_loop_header
    from generative_compiler.tensor.indexed_kernel import emit_indexed_stencil_header
    from generative_compiler.tensor.particle_mesh import (
        ParticleMeshSpec,
        emit_particle_mesh_header,
    )
    from generative_compiler.tensor.periodic_spline_2d import (
        emit_periodic_spline_2d_header,
    )
    from generative_compiler.tensor.spatial_tile_pair import (
        emit_spatial_tile_pair_header,
    )

    from generativemd._codegen.frame_specs import (
        all_frame_pullback_specs,
        all_periodic_spline_2d_specs,
    )
    from generativemd._codegen.integrator_specs import all_integrator_loop_specs
    from generativemd._codegen.pair_specs import all_spatial_pair_specs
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
    _write_if_changed(out_dir / "gmd_indexed_kernels.cuh", stencil_hdr)

    pme_excl_hdr, _, _ = emit_indexed_stencil_header(
        all_pme_excl_stencil_specs(),
        namespace="gmd::compiled_pme_excl",
        precisions=("fp64", "fp32_to_fp64", "fp32_accum_fp64"),
        host_precisions=("fp64",),
        symbol_prefix="gmd_pme_excl",
        block_threads=128,
    )
    _write_if_changed(out_dir / "gmd_pme_excl.cuh", pme_excl_hdr)

    pm_hdr = emit_particle_mesh_header(
        ParticleMeshSpec(precisions=("fp64", "fp32"), block_threads=128),
        namespace="gmd::compiled_pm",
        symbol_prefix="gmd_pm",
    )
    _write_if_changed(out_dir / "gmd_particle_mesh.cuh", pm_hdr)

    cons_hdr = emit_constraint_header(
        ConstraintSuiteSpec(precisions=("fp64", "fp32_local_frame"), block_threads=128),
        namespace="gmd::compiled_constraints",
        symbol_prefix="gmd_cons",
    )
    _write_if_changed(out_dir / "gmd_constraints.cuh", cons_hdr)

    loop_hdr, n_loop_sincos = emit_fused_loop_header(
        all_integrator_loop_specs(),
        namespace="gmd::compiled_loops",
        symbol_prefix="gmd_loop",
        block_threads=256,
    )
    _write_if_changed(out_dir / "gmd_fused_loops.cuh", loop_hdr)

    pair_hdr = emit_spatial_tile_pair_header(
        all_spatial_pair_specs(),
        namespace="gmd::compiled_pairs",
        symbol_prefix="gmd_pair",
    )
    _write_if_changed(out_dir / "gmd_spatial_pairs.cuh", pair_hdr)

    frame_hdr = emit_frame_pullback_header(
        all_frame_pullback_specs(),
        namespace="gmd::compiled_frames",
        symbol_prefix="gmd_frame",
    )
    _write_if_changed(out_dir / "gmd_frame_pullback.cuh", frame_hdr)

    spline_hdr = emit_periodic_spline_2d_header(
        all_periodic_spline_2d_specs(),
        namespace="gmd::compiled_spline2d",
        symbol_prefix="gmd_sp2d",
    )
    _write_if_changed(out_dir / "gmd_periodic_spline2d.cuh", spline_hdr)
    return {"sincos_fused": n_sincos + n_loop_sincos}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point invoked by CMake ``add_custom_command``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Build directory for generated headers (e.g. ${CMAKE_BINARY_DIR}/generated).",
    )
    args = parser.parse_args(argv)
    stats = generate_all_headers(args.out_dir)
    print(
        f"[generativemd._codegen] generated headers in {args.out_dir} "
        f"(sincos_fused={stats['sincos_fused']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
