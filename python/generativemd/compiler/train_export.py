"""Standalone native CPU & CUDA MLIP training + active-learning AOT exporter.

Exports a single self-contained shared library (``<model_id>.so``), versioned
weights container (``<model_id>.weights.bin``), manifest
(``<model_id>.manifest.json``), and companion C ABI header (``mlip_train.h``)
with ZERO Python, PyTorch, or optimizer runtime dependencies.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import typing
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
from generative_compiler.common.compiler_cache import run_cached_compiler
from generative_compiler.common.cuda_adapter import CudaCompilerAdapter
from generative_compiler.common.cuda_target import (
    cuda_target_info,
    normalize_cuda_architecture,
    normalize_cuda_compile_architecture,
)
from generative_compiler.common.provenance import atomic_json, file_hash
from generative_compiler.tensor import (
    Program,
    TensorSpec,
    ad_program,
    optimize,
    transpose_program,
)
from generative_compiler.tensor import ir as tensor_ir
from generative_compiler.tensor.cpu_resident_emit import CpuResidentBundle
from generative_compiler.tensor.cuda_plan import TensorSchedule
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program

from ._graph_builders import (
    _prune_ad_zero_branches,
    build_edge_training_program,
    fold_static_weight_subgraphs,
)
from ._train_export_bridge import (
    build_cuda_subruntime_exports,
    build_train_cpu_bridge,
    build_train_cuda_bridge,
    compute_schema_hash,
    pack_training_weights_container,
)
from .array_api_trace import TracedMlipProgram
from .cpu_export import (
    _cxx_supports_openmp,
    _find_cxx_compiler,
    _resolve_cpu_runtime_include_dir,
)
from .cuda_export import _resolve_mlip_cuda_include_dir

if typing.TYPE_CHECKING:
    from generative_compiler.array_api.array import SymbolicArray

_DEFAULT_SCHEDULE = TensorSchedule(views=True, fuse=True, direct_gemm=True)


@dataclass(frozen=True)
class MlipTrainingArtifact:
    """Exported standalone CPU or CUDA MLIP training/active-learning library bundle."""

    out_dir: Path
    so_path: Path
    weights_path: Path
    source_path: Path
    manifest_path: Path
    header_path: Path
    backend: str
    manifest: dict[str, typing.Any]
    param_schema: tuple[dict[str, typing.Any], ...]
    grad_map: dict[str, str]


def build_edge_inference_program(
    energy_node: SymbolicArray,
    *,
    trainable_param_names: typing.Sequence[str],
    dst_idx_node: SymbolicArray,
    src_idx_node: SymbolicArray,
    f_ref_node: SymbolicArray,
    edge_vec_name: str = "edge_vec",
    weight_feeds: typing.Mapping[str, np.ndarray],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    allow_external_mask_where: bool = True,
    allow_comparison_where: bool = True,
    fold_static_weights: bool = True,
) -> TracedMlipProgram:
    """Build the companion forward ``(energy, forces)`` program for a trainable MLIP.

    Matches :func:`build_edge_training_program`'s exact force assembly sign and
    dtype while omitting ``trainable_param_names`` from static folding and from
    ``weight_feeds`` so updated weights are read dynamically on every call.
    """
    primal = Program({"energy": energy_node.node})
    trainable_set = frozenset(trainable_param_names)
    frozen_weights: dict[str, np.ndarray] = {
        k: v for k, v in weight_feeds.items() if k not in trainable_set
    }
    cur_weights: dict[str, np.ndarray] = dict(frozen_weights)
    if fold_static_weights:
        primal, cur_weights = fold_static_weight_subgraphs(
            primal, cur_weights, exclude_names=trainable_set
        )

    vjp = transpose_program(
        primal,
        ("energy",),
        inputs=(edge_vec_name,),
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    rev = vjp.program
    rev_inputs = {nd.attrs["name"]: nd for nd in rev.nodes if nd.op == "input"}
    rebuilt_primal = ad_program._rebuild(
        primal,
        {
            nd: rev_inputs[nd.attrs["name"]]
            for nd in primal.nodes
            if nd.op == "input" and nd.attrs["name"] in rev_inputs
        },
    )
    eg_name = next(gen for gen, orig in vjp.output_map.items() if orig == edge_vec_name)
    seed_name = next(iter(vjp.input_map))
    edge_grad_nd = rev.outputs[eg_name]

    dst_nd = rev_inputs.get(dst_idx_node.node.attrs["name"], dst_idx_node.node)
    src_nd = rev_inputs.get(src_idx_node.node.attrs["name"], src_idx_node.node)
    out_dtype = f_ref_node.node.spec.dtype
    f_dst = tensor_ir.runtime_indexed_scatter_add(
        edge_grad_nd, ((0, dst_nd),), f_ref_node.node.spec.indices
    )
    f_src = tensor_ir.runtime_indexed_scatter_add(
        edge_grad_nd, ((0, src_nd),), f_ref_node.node.spec.indices
    )
    forces_nd = tensor_ir.add(f_dst, f_src, coefficients=(Fraction(1), Fraction(-1)))
    if forces_nd.spec.dtype != out_dtype:
        forces_nd = tensor_ir.cast(forces_nd, out_dtype)

    e_nd = rebuilt_primal.outputs["energy"]
    if e_nd.spec.dtype != out_dtype:
        e_nd = tensor_ir.cast(e_nd, out_dtype)

    combined = optimize(
        _prune_ad_zero_branches(
            Program(
                {"energy": e_nd, "forces": forces_nd},
                tuple(
                    dict.fromkeys(
                        (
                            *rebuilt_primal.nodes,
                            *rev.nodes,
                            f_dst,
                            f_src,
                            forces_nd,
                            e_nd,
                        )
                    )
                ),
            )
        )
    )
    live_in = {nd.attrs["name"] for nd in combined.nodes if nd.op == "input"}
    feeds = {
        k: v for k, v in cur_weights.items() if k in live_in and k not in trainable_set
    }
    if seed_name in live_in:
        feeds[seed_name] = np.array(
            1.0, dtype=np.dtype(rebuilt_primal.outputs["energy"].spec.dtype)
        )
    dyn_live = {k: dict(v) for k, v in dynamic_axes.items() if k in live_in}
    idx_targets = {
        k: v for k, v in (index_target_symbols or {}).items() if k in live_in
    }
    live_syms: set[str] = set(idx_targets.values())
    for ax_map in dyn_live.values():
        for spec_sym in ax_map.values():
            live_syms.add(spec_sym if isinstance(spec_sym, str) else spec_sym[0])
    sym_order_live = tuple(s for s in symbol_order if s in live_syms)
    return TracedMlipProgram(
        program=combined,
        weight_feeds=feeds,
        dynamic_axes=dyn_live,
        symbol_order=sym_order_live,
        seed_input_name=seed_name,
        index_target_symbols=idx_targets,
    )


def build_edge_directional_hessian_training_program(
    energy_node: SymbolicArray,
    *,
    trainable_param_names: typing.Sequence[str],
    dst_idx_node: SymbolicArray,
    src_idx_node: SymbolicArray,
    f_ref_node: SymbolicArray,
    inv_n_node: SymbolicArray,
    edge_vec_name: str = "edge_vec",
    weight_feeds: typing.Mapping[str, np.ndarray],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    allow_external_mask_where: bool = True,
    allow_comparison_where: bool = True,
    fold_static_weights: bool = True,
) -> tuple[TracedMlipProgram, dict[str, str]]:
    """Build a matrix-free directional Hessian-vector-product (HVP) training program.

    Uses forward-over-reverse AD (``linearize`` over reverse-mode forces) to
    compute ``hvp = -dF/d(edge_vec) . d_edge_vec`` in ``O(E)`` memory without
    ever materializing a dense ``(3N, 3N)`` Hessian, followed by reverse-mode
    AD of ``loss_h = w_h * (inv_n / 3) * sum((hvp - hvp_ref)^2)`` with respect
    to ``trainable_param_names``.
    """
    primal = Program({"energy": energy_node.node})
    trainable_set = frozenset(trainable_param_names)
    frozen_weights: dict[str, np.ndarray] = {
        k: v for k, v in weight_feeds.items() if k not in trainable_set
    }
    cur_weights: dict[str, np.ndarray] = dict(frozen_weights)
    if fold_static_weights:
        primal, cur_weights = fold_static_weight_subgraphs(
            primal, cur_weights, exclude_names=trainable_set
        )

    vjp1 = transpose_program(
        primal,
        ("energy",),
        inputs=(edge_vec_name,),
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    rev1 = vjp1.program
    rev1_inputs = {nd.attrs["name"]: nd for nd in rev1.nodes if nd.op == "input"}
    eg_name = next(
        gen for gen, orig in vjp1.output_map.items() if orig == edge_vec_name
    )
    seed1_name = next(iter(vjp1.input_map))
    edge_grad_nd = rev1.outputs[eg_name]

    dst_nd = rev1_inputs.get(dst_idx_node.node.attrs["name"], dst_idx_node.node)
    src_nd = rev1_inputs.get(src_idx_node.node.attrs["name"], src_idx_node.node)
    loss_dtype = f_ref_node.node.spec.dtype
    f_dst = tensor_ir.runtime_indexed_scatter_add(
        edge_grad_nd, ((0, dst_nd),), f_ref_node.node.spec.indices
    )
    f_src = tensor_ir.runtime_indexed_scatter_add(
        edge_grad_nd, ((0, src_nd),), f_ref_node.node.spec.indices
    )
    forces_nd = tensor_ir.add(f_dst, f_src, coefficients=(Fraction(1), Fraction(-1)))
    if forces_nd.spec.dtype != loss_dtype:
        forces_nd = tensor_ir.cast(forces_nd, loss_dtype)

    forces_prog = optimize(
        _prune_ad_zero_branches(
            Program(
                {"forces": forces_nd},
                tuple(dict.fromkeys((*rev1.nodes, f_dst, f_src, forces_nd))),
            )
        )
    )
    # Mark edge_vec differentiable for forward-mode JVP.
    ev_repl = {
        nd: tensor_ir.input_tensor(
            nd.attrs["name"], replace(nd.spec, differentiable=True)
        )
        for nd in forces_prog.nodes
        if nd.op == "input"
        and nd.attrs["name"] == edge_vec_name
        and not nd.spec.differentiable
    }
    if ev_repl:
        forces_prog = ad_program._rebuild(forces_prog, ev_repl)

    jvp = ad_program.linearize(
        forces_prog,
        (edge_vec_name,),
        outputs=("forces",),
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    d_forces_name = f"{ad_program.TANGENT_PREFIX}forces"
    tangent_name = f"{ad_program.TANGENT_PREFIX}{edge_vec_name}"
    hvp_nd = tensor_ir.add(
        jvp.program.outputs[d_forces_name], coefficients=(Fraction(-1),)
    )
    if hvp_nd.spec.dtype != loss_dtype:
        hvp_nd = tensor_ir.cast(hvp_nd, loss_dtype)

    hvp_ref_nd = tensor_ir.input_tensor(
        "hvp_ref",
        TensorSpec(f_ref_node.node.spec.indices, dtype=loss_dtype, role="input"),
    )
    w_h_nd = tensor_ir.input_tensor(
        "w_h", TensorSpec((), dtype=loss_dtype, role="input")
    )
    jvp_inputs = {nd.attrs["name"]: nd for nd in jvp.program.nodes if nd.op == "input"}
    inv_n_nd = jvp_inputs.get(inv_n_node.node.attrs["name"], inv_n_node.node)

    hvp_diff = tensor_ir.add(
        hvp_nd, hvp_ref_nd, coefficients=(Fraction(1), Fraction(-1))
    )
    hvp_sq = tensor_ir.multiply(hvp_diff, hvp_diff)
    hvp_sum = tensor_ir.reduce_sum(hvp_sq, (0, 1))
    inv_3n = tensor_ir.add(inv_n_nd, coefficients=(Fraction(1, 3),))
    loss_h_nd = tensor_ir.multiply(w_h_nd, tensor_ir.multiply(hvp_sum, inv_3n))

    dh_loss_prog = optimize(
        _prune_ad_zero_branches(
            Program(
                {"loss_h": loss_h_nd, "hvp": hvp_nd},
                tuple(
                    dict.fromkeys(
                        (
                            *jvp.program.nodes,
                            hvp_nd,
                            hvp_ref_nd,
                            w_h_nd,
                            inv_n_nd,
                            hvp_diff,
                            hvp_sq,
                            hvp_sum,
                            inv_3n,
                            loss_h_nd,
                        )
                    )
                ),
            )
        )
    )

    live_dh_in = {nd.attrs["name"] for nd in dh_loss_prog.nodes if nd.op == "input"}
    live_params = tuple(
        dict.fromkeys(p for p in trainable_param_names if p in live_dh_in)
    )
    live_pset = set(live_params)
    diff_repl = {
        nd: tensor_ir.input_tensor(
            nd.attrs["name"], replace(nd.spec, differentiable=True)
        )
        for nd in dh_loss_prog.nodes
        if nd.op == "input"
        and nd.attrs["name"] in live_pset
        and not nd.spec.differentiable
    }
    diff_dh_prog = (
        ad_program._rebuild(dh_loss_prog, diff_repl) if diff_repl else dh_loss_prog
    )
    vjp2 = transpose_program(
        diff_dh_prog,
        ("loss_h",),
        inputs=live_params,
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    rev2 = vjp2.program
    rev2_inputs = {nd.attrs["name"]: nd for nd in rev2.nodes if nd.op == "input"}
    rebuilt_dh = ad_program._rebuild(
        diff_dh_prog,
        {
            nd: rev2_inputs[nd.attrs["name"]]
            for nd in diff_dh_prog.nodes
            if nd.op == "input" and nd.attrs["name"] in rev2_inputs
        },
    )
    seed2_name = next(iter(vjp2.input_map))
    out_map: dict[str, tensor_ir.Node] = {
        "loss_h": rebuilt_dh.outputs["loss_h"],
        "hvp": rebuilt_dh.outputs["hvp"],
    }
    grad_map: dict[str, str] = {}
    for gen, orig in vjp2.output_map.items():
        gkey = f"g_h_{orig}"
        out_map[gkey] = rev2.outputs[gen]
        grad_map[orig] = gkey

    joint = optimize(
        _prune_ad_zero_branches(
            Program(
                out_map,
                tuple(dict.fromkeys((*rebuilt_dh.nodes, *rev2.nodes))),
            )
        )
    )
    live_joint = {nd.attrs["name"] for nd in joint.nodes if nd.op == "input"}
    feeds = {
        k: v
        for k, v in cur_weights.items()
        if k in live_joint and k not in trainable_set
    }
    if seed1_name in live_joint:
        feeds[seed1_name] = np.array(1.0, dtype=np.dtype(energy_node.node.spec.dtype))
    if seed2_name in live_joint:
        feeds[seed2_name] = np.array(1.0, dtype=np.dtype(loss_dtype))

    dyn_live = {k: dict(v) for k, v in dynamic_axes.items() if k in live_joint}
    if tangent_name in live_joint and edge_vec_name in dynamic_axes:
        dyn_live[tangent_name] = dict(dynamic_axes[edge_vec_name])
    if "hvp_ref" in live_joint and f_ref_node.node.attrs["name"] in dynamic_axes:
        dyn_live["hvp_ref"] = dict(dynamic_axes[f_ref_node.node.attrs["name"]])

    idx_targets = {
        k: v for k, v in (index_target_symbols or {}).items() if k in live_joint
    }
    live_syms: set[str] = set(idx_targets.values())
    for ax_map in dyn_live.values():
        for spec_sym in ax_map.values():
            live_syms.add(spec_sym if isinstance(spec_sym, str) else spec_sym[0])
    sym_order_live = tuple(s for s in symbol_order if s in live_syms)
    return (
        TracedMlipProgram(
            program=joint,
            weight_feeds=feeds,
            dynamic_axes=dyn_live,
            symbol_order=sym_order_live,
            seed_input_name=seed2_name,
            index_target_symbols=idx_targets,
        ),
        grad_map,
    )


def _count_input_consumer_uses(energy_node: SymbolicArray) -> dict[str, int]:
    """Count distinct TensorIR consumer nodes referencing each input in the primal energy graph."""
    prog = Program({"energy": energy_node.node})
    consumers: dict[str, set[int]] = {}
    for nd in prog.live_nodes:
        for ch in nd.inputs:
            if ch.op == "input":
                nm = str(ch.attrs["name"])
                consumers.setdefault(nm, set()).add(id(nd))
    return {nm: len(cset) for nm, cset in consumers.items()}


def _build_param_schema(
    *,
    energy_node: SymbolicArray,
    trainable_param_names: typing.Sequence[str],
    initial_param_values: typing.Mapping[str, np.ndarray],
    frozen_param_values: typing.Mapping[str, np.ndarray],
    float_dtype: str,
    tied_param_groups: typing.Mapping[str, typing.Sequence[str]] | None,
) -> tuple[list[dict[str, typing.Any]], dict[str, np.ndarray]]:
    """Build deterministic parameter descriptors covering trainable, tied, and frozen weights."""
    use_counts = _count_input_consumer_uses(energy_node)
    trainable_ordered = tuple(dict.fromkeys(trainable_param_names))
    trainable_set = frozenset(trainable_ordered)

    # Resolve explicit tied groups first; auto-assign tied groups for any parameter
    # consumed by >= 2 distinct branches in the primal energy graph.
    explicit_group_id: dict[str, int] = {}
    next_gid = 0
    if tied_param_groups:
        for members in tied_param_groups.values():
            gid = next_gid
            next_gid += 1
            for member in members:
                explicit_group_id[str(member)] = gid

    primal_inputs = {
        str(nd.attrs["name"]): nd
        for nd in Program({"energy": energy_node.node}).live_nodes
        if nd.op == "input"
    }

    schema: list[dict[str, typing.Any]] = []
    merged_values: dict[str, np.ndarray] = {}

    # Canonical ordering: trainable parameters get param_ids 0..n_trainable-1,
    # followed by frozen parameters n_trainable..n_params-1.
    for name in trainable_ordered:
        if name not in initial_param_values:
            raise KeyError(
                f"Missing initial value in initial_param_values for trainable parameter {name!r}"
            )
        arr = np.array(
            initial_param_values[name],
            dtype=np.dtype(float_dtype),
            order="C",
            copy=False,
        )
        if name in primal_inputs:
            expected_shape = tuple(primal_inputs[name].spec.shape)
            if arr.shape != expected_shape:
                raise ValueError(
                    f"Initial value shape {arr.shape} for {name!r} does not match IR shape {expected_shape}"
                )
        if arr.ndim > 8:
            raise ValueError(
                f"Parameter {name!r} exceeds GQC_MLIP_TRAIN_MAX_NDIM=8 (ndim={arr.ndim})"
            )
        uses = max(1, use_counts.get(name, 1))
        gid = explicit_group_id.get(name, -1)
        if gid < 0 and uses >= 2:
            gid = next_gid
            next_gid += 1
        pid = len(schema)
        schema.append(
            {
                "param_id": pid,
                "name": name,
                "ndim": int(arr.ndim),
                "shape": [int(d) for d in arr.shape],
                "numel": int(arr.size),
                "nbytes": int(arr.nbytes),
                "dtype": float_dtype,
                "layout": "row_major",
                "tied_group_id": int(gid),
                "tied_to_param_id": -1,
                "tie_use_count": int(uses),
                "is_trainable": True,
                "is_frozen": False,
            }
        )
        merged_values[name] = arr

    for name in sorted(frozen_param_values):
        if name in trainable_set:
            continue
        raw_arr = np.asarray(frozen_param_values[name])
        if raw_arr.dtype not in (np.float32, np.float64):
            continue
        arr = np.array(raw_arr, dtype=np.dtype(float_dtype), order="C", copy=False)
        if arr.ndim > 8:
            continue
        uses = max(1, use_counts.get(name, 1))
        gid = explicit_group_id.get(name, -1)
        pid = len(schema)
        schema.append(
            {
                "param_id": pid,
                "name": name,
                "ndim": int(arr.ndim),
                "shape": [int(d) for d in arr.shape],
                "numel": int(arr.size),
                "nbytes": int(arr.nbytes),
                "dtype": float_dtype,
                "layout": "row_major",
                "tied_group_id": int(gid),
                "tied_to_param_id": -1,
                "tie_use_count": int(uses),
                "is_trainable": False,
                "is_frozen": True,
            }
        )
        merged_values[name] = arr

    return schema, merged_values


def _build_train_version_script() -> str:
    return "{\n  global:\n    gqc_mlip_train_*;\n  local:\n    *;\n};\n"


def export_native_mlip_training_artifact(
    energy_node: SymbolicArray,
    *,
    trainable_param_names: typing.Sequence[str],
    initial_param_values: typing.Mapping[str, np.ndarray],
    dst_idx_node: SymbolicArray,
    src_idx_node: SymbolicArray,
    e_ref_node: SymbolicArray,
    f_ref_node: SymbolicArray,
    inv_n_node: SymbolicArray,
    w_e_node: SymbolicArray,
    w_f_node: SymbolicArray,
    out_dir: str | Path,
    model_id: str,
    backend: str = "cpu",
    architecture: str = "custom_mlip",
    edge_vec_name: str = "edge_vec",
    weight_feeds: typing.Mapping[str, np.ndarray] | None = None,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]],
    symbol_order: typing.Sequence[str] = ("N", "E"),
    index_target_symbols: typing.Mapping[str, str] | None = None,
    tied_param_groups: typing.Mapping[str, typing.Sequence[str]] | None = None,
    precision_mode: str = "fp32",
    fold_static_weights: bool = True,
    enable_directional_hessian: bool = False,
    allow_external_mask_where: bool = True,
    allow_comparison_where: bool = True,
    cxx: str | None = None,
    openmp: bool = True,
    cuda_archs: typing.Sequence[str] = ("120",),
    include_ptx: bool = False,
    compress_fatbin: bool = True,
    nvcc: str | None = None,
    enable_csr_edge_fusion: bool = False,
    enable_node_local_fusion: bool = True,
    strip_binary: bool = False,
    keep_source: bool = True,
    copy_header: bool = True,
) -> MlipTrainingArtifact:
    """Compile a standalone CPU or CUDA MLIP training + inference C ABI artifact.

    Builds companion inference (``energy``, ``forces``), joint E/F training
    (``loss``, ``energy``, ``forces``, parameter gradients), and optional
    matrix-free directional Hessian training TensorIR programs, keeping all
    ``trainable_param_names`` mutable per-context while still folding frozen
    weight subgraphs.
    """
    if backend not in ("cpu", "cuda"):
        raise ValueError(f"backend must be 'cpu' or 'cuda', got {backend!r}")
    if not trainable_param_names:
        raise ValueError("trainable_param_names must be non-empty")

    unsupported_syms = [s for s in symbol_order if s not in ("N", "E")]
    if unsupported_syms:
        raise ValueError(
            "export_native_mlip_training_artifact only supports symbol_order "
            f"subset of ('N', 'E'); got unsupported symbols {unsupported_syms}"
        )
    if (
        dst_idx_node.node.spec.dtype != "int64"
        or src_idx_node.node.spec.dtype != "int64"
    ):
        raise ValueError(
            "dst_idx_node and src_idx_node must have dtype 'int64', got "
            f"{dst_idx_node.node.spec.dtype!r} and {src_idx_node.node.spec.dtype!r}"
        )

    io_names: dict[str, str] = {
        "edge_vec": str(edge_vec_name),
        "d_edge_vec": f"{ad_program.TANGENT_PREFIX}{edge_vec_name}",
        "dst_idx": str(dst_idx_node.node.attrs["name"]),
        "src_idx": str(src_idx_node.node.attrs["name"]),
        "dst_type": "dst_type",
        "e_ref": str(e_ref_node.node.attrs["name"]),
        "f_ref": str(f_ref_node.node.attrs["name"]),
        "inv_n": str(inv_n_node.node.attrs["name"]),
        "w_e": str(w_e_node.node.attrs["name"]),
        "w_f": str(w_f_node.node.attrs["name"]),
        "hvp_ref": "hvp_ref",
        "w_h": "w_h",
    }

    float_dtype = str(f_ref_node.node.spec.dtype)
    if float_dtype not in ("float32", "float64"):
        raise ValueError(
            f"Native MLIP training export supports float32 or float64, got {float_dtype!r}"
        )
    weight_storage_dtype = float_dtype
    if backend == "cpu" and precision_mode not in ("fp32", "fp64"):
        raise ValueError(
            f"CPU precision_mode must be 'fp32' or 'fp64', got {precision_mode!r}"
        )

    raw_weight_feeds: dict[str, np.ndarray] = dict(weight_feeds or {})
    trainable_set = frozenset(trainable_param_names)
    frozen_weights = {
        k: v for k, v in raw_weight_feeds.items() if k not in trainable_set
    }

    param_schema, all_initial_values = _build_param_schema(
        energy_node=energy_node,
        trainable_param_names=trainable_param_names,
        initial_param_values=initial_param_values,
        frozen_param_values=frozen_weights,
        float_dtype=float_dtype,
        tied_param_groups=tied_param_groups,
    )
    schema_hash = compute_schema_hash(param_schema, float_dtype)

    # 1. Build companion inference, E/F training, and optional directional Hessian programs.
    inf_traced = build_edge_inference_program(
        energy_node,
        trainable_param_names=trainable_param_names,
        dst_idx_node=dst_idx_node,
        src_idx_node=src_idx_node,
        f_ref_node=f_ref_node,
        edge_vec_name=edge_vec_name,
        weight_feeds=raw_weight_feeds,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        index_target_symbols=index_target_symbols,
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
        fold_static_weights=fold_static_weights,
    )
    trn_traced, grad_map = build_edge_training_program(
        energy_node,
        trainable_param_names=trainable_param_names,
        dst_idx_node=dst_idx_node,
        src_idx_node=src_idx_node,
        e_ref_node=e_ref_node,
        f_ref_node=f_ref_node,
        inv_n_node=inv_n_node,
        w_e_node=w_e_node,
        w_f_node=w_f_node,
        edge_vec_name=edge_vec_name,
        weight_feeds=raw_weight_feeds,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        index_target_symbols=index_target_symbols,
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
        fold_static_weights=fold_static_weights,
    )

    dh_traced: TracedMlipProgram | None = None
    dh_grad_map: dict[str, str] | None = None
    if enable_directional_hessian:
        dh_traced, dh_grad_map = build_edge_directional_hessian_training_program(
            energy_node,
            trainable_param_names=trainable_param_names,
            dst_idx_node=dst_idx_node,
            src_idx_node=src_idx_node,
            f_ref_node=f_ref_node,
            inv_n_node=inv_n_node,
            edge_vec_name=edge_vec_name,
            weight_feeds=raw_weight_feeds,
            dynamic_axes=dynamic_axes,
            symbol_order=symbol_order,
            index_target_symbols=index_target_symbols,
            allow_external_mask_where=allow_external_mask_where,
            allow_comparison_where=allow_comparison_where,
            fold_static_weights=fold_static_weights,
        )

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    abi_include_dir = _resolve_mlip_cuda_include_dir()
    src_header = abi_include_dir / "generative_compiler" / "c_api" / "mlip_train.h"
    if not src_header.is_file():
        raise FileNotFoundError(f"Missing MLIP training C ABI header: {src_header}")
    header_path = target_dir / "mlip_train.h" if copy_header else src_header

    weights_path = target_dir / f"{model_id}.weights.bin"
    so_path = target_dir / f"{model_id}.so"
    manifest_path = target_dir / f"{model_id}.manifest.json"
    source_path = target_dir / (
        f"{model_id}.train_bridge.cpp"
        if backend == "cpu"
        else f"{model_id}.train_bridge.cu"
    )

    stage_tag = f".tmp.{os.getpid()}.{id(trn_traced)}"
    tmp_files: list[Path] = []

    def _tmp(name: str) -> Path:
        p = target_dir / f"{model_id}{stage_tag}.{name}"
        tmp_files.append(p)
        return p

    try:
        if backend == "cpu":
            inf_bundle = compile_dynamic_program(
                inf_traced.program,
                backend="cpu",
                dynamic_axes=inf_traced.dynamic_axes,
                symbol_order=inf_traced.symbol_order,
                weight_feeds=inf_traced.weight_feeds,
                index_target_symbols=inf_traced.index_target_symbols,
                schedule=_DEFAULT_SCHEDULE,
                weight_storage_dtype=weight_storage_dtype,
                prefix="gqc_inf_",
            )
            trn_bundle = compile_dynamic_program(
                trn_traced.program,
                backend="cpu",
                dynamic_axes=trn_traced.dynamic_axes,
                symbol_order=trn_traced.symbol_order,
                weight_feeds=trn_traced.weight_feeds,
                index_target_symbols=trn_traced.index_target_symbols,
                schedule=_DEFAULT_SCHEDULE,
                weight_storage_dtype=weight_storage_dtype,
                prefix="gqc_trn_",
            )
            assert isinstance(inf_bundle, CpuResidentBundle)
            assert isinstance(trn_bundle, CpuResidentBundle)

            dh_bundle: CpuResidentBundle | None = None
            if dh_traced is not None:
                dh_b = compile_dynamic_program(
                    dh_traced.program,
                    backend="cpu",
                    dynamic_axes=dh_traced.dynamic_axes,
                    symbol_order=dh_traced.symbol_order,
                    weight_feeds=dh_traced.weight_feeds,
                    index_target_symbols=dh_traced.index_target_symbols,
                    schedule=_DEFAULT_SCHEDULE,
                    weight_storage_dtype=weight_storage_dtype,
                    prefix="gqc_dh_",
                )
                assert isinstance(dh_b, CpuResidentBundle)
                dh_bundle = dh_b

            weights_blob, weights_sha256 = pack_training_weights_container(
                param_schema=param_schema,
                initial_param_values=all_initial_values,
                schema_hash=schema_hash,
                inf_blob=inf_bundle.weights_blob,
                trn_blob=trn_bundle.weights_blob,
                dh_blob=dh_bundle.weights_blob if dh_bundle is not None else b"",
            )
            bridge_src = build_train_cpu_bridge(
                model_id=model_id,
                architecture=architecture,
                precision_mode=precision_mode,
                float_dtype=float_dtype,
                param_schema=param_schema,
                schema_hash=schema_hash,
                initial_weights_bytes=len(weights_blob),
                initial_weights_sha256=weights_sha256,
                inf_manifest=inf_bundle.manifest,
                trn_manifest=trn_bundle.manifest,
                grad_map=grad_map,
                dh_manifest=dh_bundle.manifest if dh_bundle is not None else None,
                dh_grad_map=dh_grad_map,
                io_names=io_names,
            )

            cxx_bin = _find_cxx_compiler(cxx)
            use_openmp = bool(openmp) and _cxx_supports_openmp(cxx_bin)
            runtime_include_dir = _resolve_cpu_runtime_include_dir()

            base_compile = [
                cxx_bin,
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-Wno-unused-function",
                f"-I{abi_include_dir}",
                f"-I{runtime_include_dir}",
            ]
            if use_openmp:
                base_compile.append("-fopenmp")

            units: list[tuple[str, str]] = [
                ("inf.cpp", inf_bundle.cpp_source),
                ("trn.cpp", trn_bundle.cpp_source),
            ]
            if dh_bundle is not None:
                units.append(("dh.cpp", dh_bundle.cpp_source))
            units.append(("bridge.cpp", bridge_src))

            obj_paths: list[Path] = []
            for uname, usrc in units:
                src_p = _tmp(uname)
                obj_p = _tmp(uname + ".o")
                src_p.write_text(usrc, encoding="utf-8")
                res = run_cached_compiler(
                    [*base_compile, "-c", str(src_p), "-o", str(obj_p)],
                    300.0,
                    label=f"CXX({uname})",
                )
                if res.returncode != 0:
                    raise RuntimeError(
                        f"C++ compilation failed for {model_id}/{uname} "
                        f"(rc={res.returncode}):\n{res.stderr or res.stdout}"
                    )
                obj_paths.append(obj_p)

            tmp_so = _tmp("so")
            link_cmd = [cxx_bin, "-std=c++17", "-O3", "-fPIC", "-shared"]
            if use_openmp:
                link_cmd.append("-fopenmp")
            if sys.platform.startswith("linux"):
                ver_script = _tmp("exports.map")
                ver_script.write_text(_build_train_version_script(), encoding="utf-8")
                link_cmd.extend(
                    [
                        "-Wl,-Bsymbolic-functions",
                        f"-Wl,--version-script={ver_script}",
                    ]
                )
            link_cmd.extend([str(o) for o in obj_paths])
            link_cmd.extend(["-o", str(tmp_so), "-lm"])
            if os.name == "posix":
                link_cmd.append("-ldl")

            lproc = subprocess.run(
                link_cmd, capture_output=True, text=True, check=False
            )
            if lproc.returncode != 0:
                raise RuntimeError(
                    f"C++ link failed for {model_id} (rc={lproc.returncode}):\n"
                    f"{lproc.stderr or lproc.stdout}"
                )
            if strip_binary and shutil.which("strip"):
                subprocess.run(["strip", "--strip-unneeded", str(tmp_so)], check=True)

            inf_m = inf_bundle.manifest
            trn_m = trn_bundle.manifest
            dh_m = dh_bundle.manifest if dh_bundle is not None else None
            extra_manifest: dict[str, typing.Any] = {"openmp": use_openmp}

        else:
            from generative_compiler.tensor.native_jit import (
                _find_nvcc,
                _probe_nvcc_version,
            )

            resolved_nvcc = nvcc or _find_nvcc()
            if not resolved_nvcc:
                raise RuntimeError(
                    "No nvcc compiler found for backend='cuda' MLIP training export"
                )
            nvcc_path = Path(shutil.which(resolved_nvcc) or resolved_nvcc).resolve()
            cuda_lib64 = nvcc_path.parents[1] / "lib64"

            canonical_archs = tuple(normalize_cuda_architecture(a) for a in cuda_archs)
            compile_archs = tuple(
                normalize_cuda_compile_architecture(a) for a in cuda_archs
            )
            primary_arch = (
                min(
                    canonical_archs,
                    key=lambda a: (
                        int(a.removeprefix("sm_"))
                        if a.removeprefix("sm_").isdigit()
                        else 80
                    ),
                )
                if canonical_archs
                else "sm_80"
            )
            primary_target = cuda_target_info(primary_arch)

            inf_cuda_b = compile_dynamic_program(
                inf_traced.program,
                backend="cuda",
                dynamic_axes=inf_traced.dynamic_axes,
                symbol_order=inf_traced.symbol_order,
                weight_feeds=inf_traced.weight_feeds,
                index_target_symbols=inf_traced.index_target_symbols,
                target=primary_target,
                schedule=_DEFAULT_SCHEDULE,
                gemm_precision=precision_mode,
                weight_storage_dtype=weight_storage_dtype,
                prefix="gqc_inf_",
                extra_source=build_cuda_subruntime_exports("gqc_inf_"),
                enable_csr_edge_fusion=enable_csr_edge_fusion,
                enable_node_local_fusion=enable_node_local_fusion,
            )
            trn_cuda_b = compile_dynamic_program(
                trn_traced.program,
                backend="cuda",
                dynamic_axes=trn_traced.dynamic_axes,
                symbol_order=trn_traced.symbol_order,
                weight_feeds=trn_traced.weight_feeds,
                index_target_symbols=trn_traced.index_target_symbols,
                target=primary_target,
                schedule=_DEFAULT_SCHEDULE,
                gemm_precision=precision_mode,
                weight_storage_dtype=weight_storage_dtype,
                prefix="gqc_trn_",
                extra_source=build_cuda_subruntime_exports("gqc_trn_"),
                enable_csr_edge_fusion=enable_csr_edge_fusion,
                enable_node_local_fusion=enable_node_local_fusion,
            )
            assert isinstance(inf_cuda_b, CudaResidentDynamicBundle)
            assert isinstance(trn_cuda_b, CudaResidentDynamicBundle)

            dh_cuda_b: CudaResidentDynamicBundle | None = None
            if dh_traced is not None:
                dh_b2 = compile_dynamic_program(
                    dh_traced.program,
                    backend="cuda",
                    dynamic_axes=dh_traced.dynamic_axes,
                    symbol_order=dh_traced.symbol_order,
                    weight_feeds=dh_traced.weight_feeds,
                    index_target_symbols=dh_traced.index_target_symbols,
                    target=primary_target,
                    schedule=_DEFAULT_SCHEDULE,
                    gemm_precision=precision_mode,
                    weight_storage_dtype=weight_storage_dtype,
                    prefix="gqc_dh_",
                    extra_source=build_cuda_subruntime_exports("gqc_dh_"),
                    enable_csr_edge_fusion=enable_csr_edge_fusion,
                    enable_node_local_fusion=enable_node_local_fusion,
                )
                assert isinstance(dh_b2, CudaResidentDynamicBundle)
                dh_cuda_b = dh_b2

            weights_blob, weights_sha256 = pack_training_weights_container(
                param_schema=param_schema,
                initial_param_values=all_initial_values,
                schema_hash=schema_hash,
                inf_blob=inf_cuda_b.weights_blob,
                trn_blob=trn_cuda_b.weights_blob,
                dh_blob=dh_cuda_b.weights_blob if dh_cuda_b is not None else b"",
            )
            bridge_src = build_train_cuda_bridge(
                model_id=model_id,
                architecture=architecture,
                precision_mode=precision_mode,
                float_dtype=float_dtype,
                param_schema=param_schema,
                schema_hash=schema_hash,
                initial_weights_bytes=len(weights_blob),
                initial_weights_sha256=weights_sha256,
                inf_manifest=inf_cuda_b.manifest,
                trn_manifest=trn_cuda_b.manifest,
                grad_map=grad_map,
                dh_manifest=dh_cuda_b.manifest if dh_cuda_b is not None else None,
                dh_grad_map=dh_grad_map,
                io_names=io_names,
            )

            nvcc_ver = _probe_nvcc_version(str(nvcc_path))
            arch_opts: list[str] = []
            for a in compile_archs:
                num = a.removesuffix("-real").removesuffix("-virtual")
                arch_int = int(num) if num.isdigit() else 80
                if arch_int >= 100 and nvcc_ver < (12, 8):
                    # Forward-compatible sm_89 PTX JIT-compiles cleanly on Blackwell (RTX 5090) drivers.
                    arch_opts.extend(["-gencode", "arch=compute_89,code=compute_89"])
                else:
                    arch_opts.extend(["-gencode", f"arch=compute_{num},code=sm_{num}"])
            if include_ptx and compile_archs:
                last_num = (
                    compile_archs[-1].removesuffix("-real").removesuffix("-virtual")
                )
                last_int = int(last_num) if last_num.isdigit() else 80
                ptx_num = "89" if (last_int >= 100 and nvcc_ver < (12, 8)) else last_num
                arch_opts.extend(
                    ["-gencode", f"arch=compute_{ptx_num},code=compute_{ptx_num}"]
                )

            compile_opts: list[str] = [
                "-diag-suppress",
                "177",
                "-Xcompiler=-fPIC",
                "-Xcompiler=-O3",
            ]
            if compress_fatbin and nvcc_ver >= (12, 8):
                compile_opts.append("--compress-mode=size")

            adapter = CudaCompilerAdapter(nvcc=nvcc_path, target=primary_target)
            cu_units: list[tuple[str, str]] = [
                ("inf.cu", inf_cuda_b.cuda_source),
                ("trn.cu", trn_cuda_b.cuda_source),
            ]
            if dh_cuda_b is not None:
                cu_units.append(("dh.cu", dh_cuda_b.cuda_source))
            cu_units.append(("bridge.cu", bridge_src))

            cu_objs: list[Path] = []
            for uname, usrc in cu_units:
                src_p = _tmp(uname)
                obj_p = _tmp(uname + ".o")
                src_p.write_text(usrc, encoding="utf-8")
                cres = adapter.compile(
                    src_p,
                    obj_p,
                    includes=(abi_include_dir,),
                    options=tuple(compile_opts),
                    architecture_options=tuple(arch_opts) if arch_opts else None,
                )
                if cres.returncode != 0:
                    raise RuntimeError(
                        f"nvcc compilation failed for {model_id}/{uname} "
                        f"(rc={cres.returncode}):\n{cres.stderr or cres.stdout}"
                    )
                cu_objs.append(obj_p)

            uses_cusolver = bool(
                inf_cuda_b.manifest.get("uses_cusolver")
                or trn_cuda_b.manifest.get("uses_cusolver")
                or (dh_cuda_b is not None and dh_cuda_b.manifest.get("uses_cusolver"))
            )
            libs = ("cublas", "cusolver", "dl") if uses_cusolver else ("cublas", "dl")

            tmp_so = _tmp("so")
            link_cmd = [
                str(nvcc_path),
                "-std=c++17",
                *arch_opts,
                "-O3",
                "--shared",
                "-Xcompiler=-fPIC",
            ]
            if cuda_lib64.is_dir():
                link_cmd.extend(
                    ["-L", str(cuda_lib64), "-Xlinker", f"-rpath,{cuda_lib64}"]
                )
            if sys.platform.startswith("linux"):
                ver_script = _tmp("exports.map")
                ver_script.write_text(_build_train_version_script(), encoding="utf-8")
                link_cmd.extend(["-Xlinker", f"--version-script={ver_script}"])
            link_cmd.extend(str(o) for o in cu_objs)
            link_cmd.extend(f"-l{lib}" for lib in libs)
            link_cmd.extend(["-o", str(tmp_so)])

            lproc = subprocess.run(
                link_cmd, capture_output=True, text=True, check=False
            )
            if lproc.returncode != 0:
                raise RuntimeError(
                    f"nvcc link failed for {model_id} (rc={lproc.returncode}):\n"
                    f"{lproc.stderr or lproc.stdout}"
                )
            if strip_binary and shutil.which("strip"):
                subprocess.run(["strip", "--strip-unneeded", str(tmp_so)], check=True)

            inf_m = inf_cuda_b.manifest
            trn_m = trn_cuda_b.manifest
            dh_m = dh_cuda_b.manifest if dh_cuda_b is not None else None
            extra_manifest = {"cuda_archs": list(canonical_archs)}

        tmp_weights = _tmp("weights.bin")
        tmp_weights.write_bytes(weights_blob)

        manifest: dict[str, typing.Any] = {
            "format": "gqc-mlip-train-v1",
            "abi_version": 1,
            "backend": backend,
            "model_id": model_id,
            "architecture": architecture,
            "precision_mode": precision_mode,
            "float_dtype": float_dtype,
            "directional_hessian": bool(enable_directional_hessian),
            "schema_hash": f"0x{schema_hash:016x}",
            "so_file": so_path.name,
            "so_bytes": tmp_so.stat().st_size,
            "so_sha256": file_hash(tmp_so),
            "weights_file": weights_path.name,
            "weights_bytes": len(weights_blob),
            "weights_sha256": weights_sha256,
            "header_file": header_path.name,
            "parameters": param_schema,
            "grad_map": dict(grad_map),
            "inference_plan": {
                "dynamic_inputs": sorted(inf_m["dynamic_inputs"]),
                "packed_frozen_weights": [
                    w["name"] for w in inf_m["weights_bin"]["weights"]
                ],
                "static_arena_bytes": int(inf_m.get("static_arena_bytes", 0)),
            },
            "training_plan": {
                "dynamic_inputs": sorted(trn_m["dynamic_inputs"]),
                "outputs": sorted(trn_m["outputs"]),
                "packed_frozen_weights": [
                    w["name"] for w in trn_m["weights_bin"]["weights"]
                ],
                "static_arena_bytes": int(trn_m.get("static_arena_bytes", 0)),
            },
            **extra_manifest,
        }
        if dh_m is not None:
            manifest["directional_hessian_plan"] = {
                "dynamic_inputs": sorted(dh_m["dynamic_inputs"]),
                "outputs": sorted(dh_m["outputs"]),
                "static_arena_bytes": int(dh_m.get("static_arena_bytes", 0)),
            }

        if copy_header:
            shutil.copy2(src_header, header_path)
        tmp_weights.replace(weights_path)
        tmp_so.replace(so_path)
        atomic_json(manifest_path, manifest)
        if keep_source:
            source_path.write_text(bridge_src, encoding="utf-8")
    finally:
        for p in tmp_files:
            p.unlink(missing_ok=True)

    return MlipTrainingArtifact(
        out_dir=target_dir,
        so_path=so_path,
        weights_path=weights_path,
        source_path=source_path,
        manifest_path=manifest_path,
        header_path=header_path,
        backend=backend,
        manifest=manifest,
        param_schema=tuple(param_schema),
        grad_map=dict(grad_map),
    )


__all__ = [
    "MlipTrainingArtifact",
    "build_edge_directional_hessian_training_program",
    "build_edge_inference_program",
    "export_native_mlip_training_artifact",
]
