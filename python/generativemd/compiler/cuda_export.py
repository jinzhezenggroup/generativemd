"""Compile Array-API traced MLIPs to standalone zero-LibTorch CUDA shared libraries.

Bridges :mod:`generative_compiler.mlip.spec` (model-agnostic Array API -> TensorIR
tracing and pluggable frontends) and
:mod:`generative_compiler.tensor.cuda_resident_dynamic_emit` (generic dynamic
CUDA AOT emission) into a self-contained ``<model_id>.so`` +
``<model_id>.weights.bin`` exporting the public model-agnostic C ABI declared in
``include/generativeqc/c_api/mlip_cuda.h``.
"""

from __future__ import annotations

import argparse
import importlib.resources
import json
import typing
from dataclasses import dataclass
from pathlib import Path

from generative_compiler.common.cuda_target import (
    cuda_target_info,
    normalize_cuda_architecture,
)
from generative_compiler.tensor.export import CudaCompileOptions, export_program

from ._cuda_export_bridge import (
    _build_mlip_cuda_bridge,  # noqa: F401
    _escape_c_str,  # noqa: F401
)
from .bridges import lammps_abi_bridge
from .spec import MlipModelSpec, load_and_trace_mlip

if typing.TYPE_CHECKING:
    from .array_api_trace import TracedMlipProgram


def _resolve_mlip_cuda_include_dir() -> Path:
    """Resolve the directory containing ``generativeqc/c_api/mlip_cuda.h``.

    Checks installed wheel assets (``generative_compiler/assets/include``) first,
    then falls back to the repository source checkout (``<repo>/include``).
    """
    candidates: list[Path] = []
    try:
        assets_inc = Path(
            str(
                importlib.resources.files("generative_compiler").joinpath(
                    "assets/include"
                )
            )
        )
        candidates.append(assets_inc)
    except (ImportError, ModuleNotFoundError, OSError, TypeError):
        pass
    # Also check sibling checkout layout (<repo>/include).
    here = Path(__file__).resolve()
    for parent_idx in (3, 4):
        if parent_idx < len(here.parents):
            candidates.append(here.parents[parent_idx] / "include")
    for cand in candidates:
        if (cand / "generative_compiler" / "c_api" / "mlip_cuda.h").is_file() or (
            cand / "generativeqc" / "c_api" / "mlip_cuda.h"
        ).is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate generative_compiler/c_api/mlip_cuda.h in installed package assets "
        f"or repository checkout (searched: {[str(c) for c in candidates]})"
    )


@dataclass(frozen=True)
class MlipCudaArtifact:
    """Exported standalone CUDA MLIP library, external weights, and manifest."""

    out_dir: Path
    so_path: Path
    weights_path: Path
    cu_path: Path
    manifest_path: Path
    manifest: dict[str, typing.Any]


def _probe_smooth_cutoff_verlet_safe(
    traced: typing.Any,
    rcut: float,
) -> bool:
    """Verify via IR execution whether edges at ``r >= rcut`` have zero energy/force contribution.

    A model whose energy and edge gradients vanish identically for ``r >= rcut``
    can safely reuse a ``r < rcut + skin`` Verlet CSR neighbor list across
    ``ago > 0`` MD steps without per-step neighbor list rebuilds or CPU-GPU syncs,
    unlocking 100% CUDA Graph replay hit rates for general non-CSR-fused MLIPs.
    """
    try:
        import numpy as np
        from generative_compiler.tensor.interpreter import execute as _exec_ir

        prog = traced.program
        in_specs: dict[str, tuple[tuple[int, ...], str]] = {
            str(nd.attrs.get("name")): (
                tuple(int(d) for d in nd.spec.shape),
                str(nd.spec.dtype),
            )
            for nd in prog.nodes
            if nd.op == "input"
        }
        if "edge_vec" not in in_specs or "dst_idx" not in in_specs:
            return False
        if (
            "edge_mask" in in_specs
            or "extended_coord" in in_specs
            or "pair_q" in in_specs
        ):
            return False
        if "energy" not in prog.outputs or "edge_grad" not in prog.outputs:
            return False
        e_tr = int(in_specs["edge_vec"][0][0])
        if e_tr < 4:
            return False
        n_tr = int(in_specs["dst_type"][0][0]) if "dst_type" in in_specs else 3
        if n_tr < 3:
            return False
        ev_dtype = np.float64 if in_specs["edge_vec"][1] == "float64" else np.float32

        def _eval_outer(r_out: float) -> tuple[float, np.ndarray]:
            feeds = dict(traced.weight_feeds)
            ev = np.zeros((e_tr, 3), dtype=ev_dtype)
            r_in = min(0.35 * rcut, 1.5)
            ev[0] = [r_in, 0.0, 0.0]
            ev[1] = [-r_in, 0.0, 0.0]
            ev[2] = [0.0, r_in * 1.2, 0.0]
            ev[3] = [0.0, -r_in * 1.2, 0.0]
            ev[4:, 0] = r_out
            di = np.zeros(e_tr, dtype=np.int64)
            si = np.ones(e_tr, dtype=np.int64)
            di[1], si[1] = 1, 0
            di[2], si[2] = 0, 2
            di[3], si[3] = 2, 0
            dt = np.zeros(n_tr, dtype=np.int64)
            dt[1] = 0
            feeds["edge_vec"] = ev
            feeds["dst_idx"] = di
            if "src_idx" in in_specs:
                feeds["src_idx"] = si
            if "dst_type" in in_specs:
                feeds["dst_type"] = dt
            if "dst_type_e" in in_specs:
                feeds["dst_type_e"] = dt[di]
            if "src_type_e" in in_specs:
                feeds["src_type_e"] = dt[si]
            for nm in in_specs:
                if nm not in feeds:
                    raise KeyError(nm)
            out = _exec_ir(prog, feeds).outputs
            return float(np.asarray(out["energy"]).reshape(())), np.asarray(
                out["edge_grad"], dtype=np.float64
            )

        e1, g1 = _eval_outer(rcut + 0.05)
        e2, g2 = _eval_outer(rcut + 0.50)
        if not (
            np.isfinite(e1)
            and np.isfinite(e2)
            and np.all(np.isfinite(g1))
            and np.all(np.isfinite(g2))
        ):
            return False
        if abs(e2 - e1) > 1e-6:
            return False
        if float(np.max(np.abs(g2[:4] - g1[:4]))) > 1e-6:
            return False
        return not (
            e_tr > 4
            and (
                float(np.max(np.abs(g1[4:]))) > 1e-06
                or float(np.max(np.abs(g2[4:]))) > 1e-06
            )
        )
    except (KeyError, ValueError, TypeError, RuntimeError, ArithmeticError, IndexError):
        return False


def compile_mlip_cuda_bundle(
    traced: TracedMlipProgram,
    spec: MlipModelSpec,
    out_dir: str | Path,
    *,
    model_id: str,
    species: typing.Sequence[str] | None = None,
    precision_mode: str = "fp32",
    weight_storage_dtype: str = "float32",
    cuda_archs: typing.Sequence[str] = ("120",),
    include_ptx: bool = False,
    compress_fatbin: bool = True,
    nvcc: str = "nvcc",
    strip_binary: bool = True,
    keep_cu: bool = True,
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
) -> MlipCudaArtifact:
    """Compile any traced edge-graph or dense-nlist MLIP into a standalone CUDA ``.so`` + ``.weights.bin``.

    Thin MLIP wrapper around :func:`generative_compiler.export_program` with
    :func:`~generative_compiler.mlip.bridges.lammps_abi_bridge`.
    """
    input_names = {nd.attrs["name"] for nd in traced.program.nodes if nd.op == "input"}
    runtime_inputs = input_names - set(traced.weight_feeds.keys()) - {"bar_energy"}
    output_names = set(traced.program.outputs)
    is_dense_nlist = "extended_coord" in runtime_inputs and "coord_grad" in output_names
    canonical_archs = tuple(normalize_cuda_architecture(a) for a in cuda_archs)
    primary_arch = (
        min(
            canonical_archs,
            key=lambda a: (
                int(a.removeprefix("sm_")) if a.removeprefix("sm_").isdigit() else 80
            ),
        )
        if canonical_archs
        else "sm_80"
    )
    primary_target = cuda_target_info(primary_arch)

    # Select roofline-optimal traced variant for precision_mode:
    # SIMT precisions (fp32/fp64) and wide Tensor Core GEMMs (K >= 160) benefit
    # strongly from post-aggregation moment contraction on N, whereas narrow
    # low-precision Tensor Core GEMMs (K < 160 on sm_80+) sit well below the
    # Tensor Core FLOP/byte ridge point where E-axis MMA beats extra HBM traffic.
    _tc_precisions = ("bf16", "fp16", "fp16_fast", "tf32", "fp8")
    _use_pre_moment_variant = (
        traced.pre_moment_push_variant is not None
        and precision_mode in _tc_precisions
        and primary_target.compute_capability_major >= 8
        and traced.moment_push_max_k < 160
    )
    active_traced = (
        traced.pre_moment_push_variant
        if _use_pre_moment_variant and traced.pre_moment_push_variant is not None
        else traced
    )

    supports_verlet_skin_reuse = (
        not is_dense_nlist
    ) and _probe_smooth_cutoff_verlet_safe(active_traced, float(spec.rcut))
    bridge = lammps_abi_bridge(
        spec,
        model_id=model_id,
        species=species,
        precision_mode=precision_mode,
        supports_verlet_skin_reuse=supports_verlet_skin_reuse,
    )
    art = export_program(
        active_traced,
        out_dir,
        target="cuda",
        name=model_id,
        weight_storage_dtype=weight_storage_dtype,
        prefix="gqc_",
        bridge=bridge,
        cuda=CudaCompileOptions(
            nvcc=nvcc,
            archs=tuple(cuda_archs),
            gemm_precision=precision_mode,
            include_ptx=include_ptx,
            compress_fatbin=compress_fatbin,
            enable_csr_edge_fusion=enable_csr_edge_fusion,
            enable_node_local_fusion=enable_node_local_fusion,
            strip_binary=strip_binary,
            keep_source=keep_cu,
        ),
    )
    assert art.so_path is not None and art.weights_path is not None
    return MlipCudaArtifact(
        out_dir=art.out_dir,
        so_path=art.so_path,
        weights_path=art.weights_path,
        cu_path=art.cu_path
        if art.cu_path is not None
        else art.out_dir / f"{model_id}.cu",
        manifest_path=art.manifest_path,
        manifest=art.manifest,
    )


def export_mlip_cuda(
    source: str | Path,
    out_dir: str | Path,
    *,
    model_id: str,
    frontend: str = "auto",
    species: typing.Sequence[str] | None = None,
    precision_mode: str = "fp32",
    weight_storage_dtype: str = "float32",
    cuda_archs: typing.Sequence[str] = ("120",),
    include_ptx: bool = False,
    nvcc: str = "nvcc",
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
    **frontend_kwargs: typing.Any,
) -> MlipCudaArtifact:
    """Model-agnostic edge-graph MLIP -> Array API -> TensorIR -> Native CUDA ``.so`` compiler.

    Supports any edge-graph registered frontend (such as ``"dpa4c"``) or a
    pure-Python Array-API callable specification ``"python:pkg.mod:fn"``.
    """
    if precision_mode == "fp64":
        if "edge_dtype" not in frontend_kwargs:
            frontend_kwargs["edge_dtype"] = "float64"
        if weight_storage_dtype == "float32":
            weight_storage_dtype = "float64"
    traced, spec = load_and_trace_mlip(
        source, frontend=frontend, species=species, **frontend_kwargs
    )
    return compile_mlip_cuda_bundle(
        traced,
        spec,
        out_dir,
        model_id=model_id,
        species=species,
        precision_mode=precision_mode,
        weight_storage_dtype=weight_storage_dtype,
        cuda_archs=cuda_archs,
        include_ptx=include_ptx,
        nvcc=nvcc,
        enable_csr_edge_fusion=enable_csr_edge_fusion,
        enable_node_local_fusion=enable_node_local_fusion,
    )


def export_dpa4c_cuda(
    checkpoint_path: str | Path,
    out_dir: str | Path,
    *,
    model_id: str,
    species: typing.Sequence[str] | None = None,
    precision_mode: str = "fp32",
    spline_step: float = 0.01,
    tabulate_radial: bool = True,
    cuda_archs: typing.Sequence[str] = ("120",),
    include_ptx: bool = False,
    trust_checkpoint: bool = False,
) -> MlipCudaArtifact:
    """Convenience wrapper compiling a DPA4C checkpoint via :func:`export_mlip_cuda`."""
    return export_mlip_cuda(
        checkpoint_path,
        out_dir,
        model_id=model_id,
        frontend="dpa4c",
        species=species,
        precision_mode=precision_mode,
        cuda_archs=cuda_archs,
        include_ptx=include_ptx,
        spline_step=spline_step,
        tabulate_radial=tabulate_radial,
        trust_checkpoint=trust_checkpoint,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        "--checkpoint",
        dest="source",
        required=True,
        help="Model checkpoint path or 'python:module.path:fn' specification",
    )
    parser.add_argument(
        "--frontend",
        default="auto",
        help="Registered MLIP frontend name (default: auto, or 'dpa4c', 'python', ...)",
    )
    parser.add_argument(
        "--out-dir", required=True, help="Output directory for .so + .weights.bin"
    )
    parser.add_argument(
        "--model-id", required=True, help="Output model identifier stem"
    )
    parser.add_argument(
        "--species", nargs="+", default=None, help="Active species subset (e.g. O H)"
    )
    parser.add_argument(
        "--precision",
        choices=("fp64", "fp32", "tf32", "fp16", "bf16", "fp8"),
        default="fp32",
    )
    parser.add_argument("--spline-step", type=float, default=0.01)
    parser.add_argument(
        "--archs", default="120", help="Comma-separated SM archs (e.g. 80,86,89,90,120)"
    )
    parser.add_argument("--include-ptx", action="store_true")
    parser.add_argument("--trust-checkpoint", action="store_true")
    args = parser.parse_args(argv)

    archs = tuple(a.strip() for a in args.archs.split(",") if a.strip())
    art = export_mlip_cuda(
        args.source,
        args.out_dir,
        model_id=args.model_id,
        frontend=args.frontend,
        species=args.species,
        precision_mode=args.precision,
        spline_step=args.spline_step,
        cuda_archs=archs,
        include_ptx=args.include_ptx,
        trust_checkpoint=args.trust_checkpoint,
    )
    print(json.dumps(art.manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
