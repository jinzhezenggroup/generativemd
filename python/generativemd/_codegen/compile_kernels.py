"""CMake build-time codegen driver for GenerativeMD TensorIR-compiled headers."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

if TYPE_CHECKING:
    from generative_compiler.low_ir.target_backend import (
        TargetCapabilities,
        TargetCodegenArtifact,
    )

DeviceTarget = Literal["cuda", "hip", "dual_gpu"]
LowIrTarget = Literal["cuda", "hip", "metal", "cpp", "wgsl"]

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
    (
        "generative_compiler.tensor.fused_loop",
        (
            "can_lower_fused_loop_to_low_ir",
            "emit_fused_loop_for_target",
            "emit_fused_loop_header",
        ),
    ),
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
    (
        "generative_compiler.low_ir.builder",
        ("KernelBuilder", "Val", "BufRef"),
    ),
    (
        "generative_compiler.low_ir.target_backend",
        (
            "compile_low_ir_for_target",
            "emit_low_ir_dual_header",
            "split_gpu_dual_header",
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
    "lowir_ops",
    "lowir_aux",
    "lowir_spatial",
    "lowir_cluster_nb",
    "lowir_water_nb",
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


def _write_dual_and_device_tu(
    out_dir: Path,
    stem: str,
    raw_header: str,
    *,
    namespace: str,
) -> int:
    """Write ``<stem>.cuh`` (host+dual header) and ``<stem>_device.cu`` (compiled device TU)."""
    from generative_compiler.low_ir.target_backend import split_gpu_dual_header

    host_hdr, device_cu = split_gpu_dual_header(
        raw_header,
        namespace=namespace,
        cuda_macro="GMD_HAS_CUDA",
        hip_macro="GMD_HAS_HIP",
    )
    w_hdr = _write_if_changed(out_dir / f"{stem}.cuh", host_hdr)
    w_dev = _write_if_changed(out_dir / f"{stem}_device.cu", device_cu)
    return int(w_hdr) + int(w_dev)


def generate_target_headers(
    out_dir: Path,
    target: str,
    *,
    device_target: DeviceTarget = "dual_gpu",
) -> dict[str, int]:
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
            device_target=device_target,
        )
        w1 = _write_dual_and_device_tu(
            out_dir,
            "gmd_indexed_kernels",
            stencil_hdr,
            namespace="gmd::compiled_stencils",
        )

        pme_excl_hdr, _, _ = emit_indexed_stencil_header(
            all_pme_excl_stencil_specs(),
            namespace="gmd::compiled_pme_excl",
            precisions=("fp64", "fp32_to_fp64", "fp32_accum_fp64"),
            host_precisions=("fp64",),
            symbol_prefix="gmd_pme_excl",
            block_threads=128,
            device_target=device_target,
        )
        w2 = _write_dual_and_device_tu(
            out_dir,
            "gmd_pme_excl",
            pme_excl_hdr,
            namespace="gmd::compiled_pme_excl",
        )
        return {"sincos_fused": n_sincos, "written": w1 + w2}

    if target == "particle_mesh":
        from generative_compiler.tensor.particle_mesh import (
            ParticleMeshSpec,
            emit_particle_mesh_header,
        )

        pm_hdr = emit_particle_mesh_header(
            ParticleMeshSpec(precisions=("fp64", "fp32"), block_threads=128),
            namespace="gmd::compiled_pm",
            symbol_prefix="gmd_pm",
            device_target=device_target,
        )
        w = _write_dual_and_device_tu(
            out_dir, "gmd_particle_mesh", pm_hdr, namespace="gmd::compiled_pm"
        )
        return {"sincos_fused": 0, "written": w}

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
            device_target=device_target,
        )
        w = _write_dual_and_device_tu(
            out_dir, "gmd_constraints", cons_hdr, namespace="gmd::compiled_constraints"
        )
        return {"sincos_fused": 0, "written": w}

    if target == "loops":
        from generative_compiler.tensor.fused_loop import emit_fused_loop_header

        from generativemd._codegen.integrator_specs import all_integrator_loop_specs

        loop_hdr, n_loop_sincos = emit_fused_loop_header(
            all_integrator_loop_specs(),
            namespace="gmd::compiled_loops",
            symbol_prefix="gmd_loop",
            block_threads=256,
            device_target=device_target,
        )
        w = _write_dual_and_device_tu(
            out_dir, "gmd_fused_loops", loop_hdr, namespace="gmd::compiled_loops"
        )
        return {"sincos_fused": n_loop_sincos, "written": w}

    if target == "pairs":
        from generative_compiler.tensor.spatial_tile_pair import (
            emit_spatial_tile_pair_header,
        )

        from generativemd._codegen.pair_specs import all_spatial_pair_specs

        pair_hdr = emit_spatial_tile_pair_header(
            all_spatial_pair_specs(),
            namespace="gmd::compiled_pairs",
            symbol_prefix="gmd_pair",
            device_target=device_target,
        )
        w = _write_dual_and_device_tu(
            out_dir, "gmd_spatial_pairs", pair_hdr, namespace="gmd::compiled_pairs"
        )
        return {"sincos_fused": 0, "written": w}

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
            device_target=device_target,
        )
        w1 = _write_dual_and_device_tu(
            out_dir, "gmd_frame_pullback", frame_hdr, namespace="gmd::compiled_frames"
        )

        spline_hdr = emit_periodic_spline_2d_header(
            all_periodic_spline_2d_specs(),
            namespace="gmd::compiled_spline2d",
            symbol_prefix="gmd_sp2d",
            device_target=device_target,
        )
        w2 = _write_dual_and_device_tu(
            out_dir,
            "gmd_periodic_spline2d",
            spline_hdr,
            namespace="gmd::compiled_spline2d",
        )
        return {"sincos_fused": 0, "written": w1 + w2}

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
            device_target=device_target,
        )
        w = _write_dual_and_device_tu(
            out_dir,
            "gmd_dense_fourier",
            dfp_hdr,
            namespace="gmd::compiled_dense_fourier",
        )
        return {"sincos_fused": 0, "written": w}

    if target == "lowir_ops":
        from generative_compiler.low_ir.target_backend import emit_low_ir_dual_header

        from generativemd._codegen.tier1_specs import tier1_ops_low_ir_module

        ops_hdr = emit_low_ir_dual_header(
            tier1_ops_low_ir_module(),
            namespace="gmd::compiled_ops",
            device_target=device_target,
        )
        w = _write_dual_and_device_tu(
            out_dir, "gmd_lowir_ops", ops_hdr, namespace="gmd::compiled_ops"
        )
        return {"sincos_fused": 0, "written": w}

    if target == "lowir_aux":
        from generative_compiler.low_ir.target_backend import emit_low_ir_dual_header

        from generativemd._codegen.aux_md_specs import aux_md_low_ir_module

        aux_hdr = emit_low_ir_dual_header(
            aux_md_low_ir_module(),
            namespace="gmd::compiled_aux",
            device_target=device_target,
        )
        w = _write_dual_and_device_tu(
            out_dir, "gmd_lowir_aux", aux_hdr, namespace="gmd::compiled_aux"
        )
        return {"sincos_fused": 0, "written": w}

    if target == "lowir_spatial":
        from generative_compiler.low_ir.target_backend import emit_low_ir_dual_header

        from generativemd._codegen.spatial_nlist_specs import (
            spatial_nlist_low_ir_module,
        )

        sp_hdr = emit_low_ir_dual_header(
            spatial_nlist_low_ir_module(),
            namespace="gmd::compiled_spatial",
            device_target=device_target,
        )
        w = _write_dual_and_device_tu(
            out_dir, "gmd_lowir_spatial", sp_hdr, namespace="gmd::compiled_spatial"
        )
        return {"sincos_fused": 0, "written": w}

    if target == "lowir_cluster_nb":
        from generative_compiler.low_ir.target_backend import emit_low_ir_dual_header

        from generativemd._codegen.cluster_nb_specs import cluster_nb_low_ir_module

        cl_hdr = emit_low_ir_dual_header(
            cluster_nb_low_ir_module(),
            namespace="gmd::compiled_cluster_nb",
            device_target=device_target,
        )
        w = _write_dual_and_device_tu(
            out_dir,
            "gmd_lowir_cluster_nb",
            cl_hdr,
            namespace="gmd::compiled_cluster_nb",
        )
        return {"sincos_fused": 0, "written": w}

    if target == "lowir_water_nb":
        from generative_compiler.low_ir.target_backend import emit_low_ir_dual_header

        from generativemd._codegen.water_nb_specs import water_nb_low_ir_module

        wt_hdr = emit_low_ir_dual_header(
            water_nb_low_ir_module(),
            namespace="gmd::compiled_water_nb",
            device_target=device_target,
        )
        w = _write_dual_and_device_tu(
            out_dir, "gmd_lowir_water_nb", wt_hdr, namespace="gmd::compiled_water_nb"
        )
        return {"sincos_fused": 0, "written": w}

    msg = f"Unknown codegen target {target!r}; expected one of {CODEGEN_TARGETS}"
    raise ValueError(msg)


def generate_all_headers(
    out_dir: Path,
    *,
    device_target: DeviceTarget = "dual_gpu",
) -> dict[str, int]:
    """Generate all build-time TensorIR-compiled GPU/C++17 headers into ``out_dir``."""
    total_sincos = 0
    total_written = 0
    for target in CODEGEN_TARGETS:
        res = generate_target_headers(out_dir, target, device_target=device_target)
        total_sincos += res["sincos_fused"]
        total_written += res["written"]
    return {"sincos_fused": total_sincos, "written": total_written}


def compile_integrator_loops_for_target(
    target_name: LowIrTarget,
    *,
    capabilities: TargetCapabilities | None = None,
    block_threads: int = 256,
    atomic_free_only: bool = False,
) -> dict[str, Any]:
    """Compile eligible MD integrator loops through ``generative-compiler``'s ``low_ir``.

    Supports all registered ``low_ir`` targets (``"cuda"``, ``"hip"``, ``"metal"``,
    ``"cpp"``, and ``"wgsl"``). Specs using stateful/counter PRNG intrinsics not yet
    modeled in ``low_ir`` are reported under ``skipped_specs``. When ``atomic_free_only``
    is true (e.g. for Apple Silicon Metal Dekker ``df64`` emulation where ``f64``
    ``AtomicAdd`` intentionally fails closed), specs with ``sum``/``max_pos`` FP64
    reductions are also separated into ``skipped_specs``.
    """
    _ensure_python_root()
    from generative_compiler.tensor.fused_loop import (
        can_lower_fused_loop_to_low_ir,
        emit_fused_loop_for_target,
    )

    from generativemd._codegen.integrator_specs import all_integrator_loop_specs

    eligible = []
    skipped: list[str] = []
    for spec in all_integrator_loop_specs():
        if not can_lower_fused_loop_to_low_ir(spec):
            skipped.append(spec.name)
            continue
        if atomic_free_only and any(
            red.kind != "flag_nonzero" for red in spec.reductions
        ):
            skipped.append(spec.name)
            continue
        eligible.append(spec)

    artifact: TargetCodegenArtifact = emit_fused_loop_for_target(
        eligible,
        target_name,
        capabilities=capabilities,
        symbol_prefix="gmd_loop",
        block_threads=block_threads,
    )
    return {
        "artifact": artifact,
        "compiled_specs": tuple(s.name for s in eligible),
        "skipped_specs": tuple(skipped),
    }


def compile_lowir_ops_for_target(
    target_name: LowIrTarget,
    *,
    capabilities: TargetCapabilities | None = None,
    atomic_free_only: bool = False,
) -> TargetCodegenArtifact:
    """Compile Tier-1 structural MD kernels through ``low_ir`` for any target."""
    _ensure_python_root()
    from generative_compiler.low_ir.target_backend import compile_low_ir_for_target

    from generativemd._codegen.tier1_specs import tier1_ops_low_ir_module

    mod = tier1_ops_low_ir_module(atomic_free_only=atomic_free_only)
    return compile_low_ir_for_target(mod, target_name, capabilities=capabilities)


def compile_lowir_aux_for_target(
    target_name: LowIrTarget,
    *,
    capabilities: TargetCapabilities | None = None,
    atomic_free_only: bool = False,
) -> TargetCodegenArtifact:
    """Compile auxiliary MD kernels (CSVR, NEMD, CV, DPRc, QM/MM) through ``low_ir``."""
    _ensure_python_root()
    from generative_compiler.low_ir.target_backend import compile_low_ir_for_target

    from generativemd._codegen.aux_md_specs import aux_md_low_ir_module

    mod = aux_md_low_ir_module(atomic_free_only=atomic_free_only)
    return compile_low_ir_for_target(mod, target_name, capabilities=capabilities)


def compile_lowir_spatial_for_target(
    target_name: LowIrTarget,
    *,
    capabilities: TargetCapabilities | None = None,
) -> TargetCodegenArtifact:
    """Compile core spatial wrap/ghost/cell/nlist MD kernels through ``low_ir``."""
    _ensure_python_root()
    from generative_compiler.low_ir.target_backend import compile_low_ir_for_target

    from generativemd._codegen.spatial_nlist_specs import spatial_nlist_low_ir_module

    return compile_low_ir_for_target(
        spatial_nlist_low_ir_module(), target_name, capabilities=capabilities
    )


def compile_lowir_cluster_nb_for_target(
    target_name: LowIrTarget,
    *,
    capabilities: TargetCapabilities | None = None,
) -> TargetCodegenArtifact:
    """Compile cluster-tile NBNxM builder MD kernels through ``low_ir``."""
    _ensure_python_root()
    from generative_compiler.low_ir.target_backend import compile_low_ir_for_target

    from generativemd._codegen.cluster_nb_specs import cluster_nb_low_ir_module

    return compile_low_ir_for_target(
        cluster_nb_low_ir_module(), target_name, capabilities=capabilities
    )


def compile_lowir_water_nb_for_target(
    target_name: LowIrTarget,
    *,
    capabilities: TargetCapabilities | None = None,
) -> TargetCodegenArtifact:
    """Compile water/solute NB builder MD kernels through ``low_ir``."""
    _ensure_python_root()
    from generative_compiler.low_ir.target_backend import compile_low_ir_for_target

    from generativemd._codegen.water_nb_specs import water_nb_low_ir_module

    return compile_low_ir_for_target(
        water_nb_low_ir_module(), target_name, capabilities=capabilities
    )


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
    parser.add_argument(
        "--device-target",
        choices=("cuda", "hip", "dual_gpu"),
        default="dual_gpu",
        help="GPU target guard mode for emitted dual headers (default: dual_gpu).",
    )
    parser.add_argument(
        "--low-ir-target",
        choices=("cuda", "hip", "metal", "cpp", "wgsl"),
        default=None,
        help="If set, emit standalone low_ir integrator loop source for the given target.",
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

    if args.low_ir_target is not None:
        res = compile_integrator_loops_for_target(args.low_ir_target)
        artifact = res["artifact"]
        ext_map = {
            "cuda": ".cu",
            "hip": ".hip",
            "metal": ".metal",
            "cpp": ".cpp",
            "wgsl": ".wgsl",
        }
        out_path = (
            args.out_dir
            / f"gmd_fused_loops_{args.low_ir_target}{ext_map[args.low_ir_target]}"
        )
        written = _write_if_changed(out_path, artifact.source)
        print(
            f"[generativemd._codegen] low_ir target={args.low_ir_target} "
            f"file={out_path} (written={int(written)}, "
            f"compiled={len(res['compiled_specs'])}, skipped={len(res['skipped_specs'])})"
        )
        return 0

    if args.target == "all":
        stats = generate_all_headers(args.out_dir, device_target=args.device_target)
    else:
        stats = generate_target_headers(
            args.out_dir, args.target, device_target=args.device_target
        )
    print(
        f"[generativemd._codegen] target={args.target} device={args.device_target} "
        f"dir={args.out_dir} (written={stats['written']}, sincos_fused={stats['sincos_fused']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
