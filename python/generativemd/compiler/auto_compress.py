"""Pass 2: Adjoint-Sensitivity Certified Auto-Compression & Mixed-Precision Synthesis.

Combines model-agnostic TensorIR 1D radial subgraph tabulation (``dp compress``-style
compression for *any* traced MLIP or empirical potential) with end-to-end physical
error certification and adjoint-condition-number mixed-precision synthesis:

1. **Adaptive Error-Certified Auto-Compression** (:func:`auto_compress_edge_mlip`):
   Given an uncompressed edge-graph ``energy_fn`` (e.g., Bessel/Gaussian radial basis +
   multi-layer radial MLP + spherical harmonics), probes candidate spline resolutions
   (``n_intervals = 64, 128, 256, ...``) bounded by the target GPU's L1/L2 cache budget,
   runs :func:`auto_tabulate_1d_radial_subgraphs` + reverse-mode AD, and checks BOTH
   per-atom energy and assembled conservative atomic force error
   (``F_i = sum_{e: dst=i} edge_grad[e] - sum_{e: src=i} edge_grad[e]``) against the
   exact uncompressed model on dense off-knot calibration edges (reporting raw
   ``edge_grad`` statistics separately). Picks the **smallest** (most L1-resident)
   table meeting ``(target_energy_tol, target_force_tol)`` on the sampled calibration
   configuration, or declines compression safely if tolerance/cache bounds cannot be
   met. Agreement on sampled calibration configurations is an empirical check and does
   not establish a uniform analytical error bound across all unseen configurations.

2. **Adjoint-Guided Mixed-Precision Policy Synthesis** (:func:`synthesize_mixed_precision_plan`):
   Uses forward primal magnitudes and reverse-mode adjoint sensitivities on the compiled
   program to compute each operator's condition-number amplification factor and assigns
   every operator its minimum safe precision tier (``"fp16_tc"``, ``"bf16_tc"``,
   ``"fp32"``, or ``"fp64_accum"``), producing a recommended ``gemm_precision`` for
   :func:`compile_mlip_cuda_bundle`.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from generative_compiler.common.cuda_target import (
    CudaTargetInfo,
    cuda_target_info,
    normalize_cuda_architecture,
)
from generative_compiler.tensor.interpreter import execute

from .spec import EdgeGraphInputs, MlipModelSpec, trace_edge_mlip

if typing.TYPE_CHECKING:
    from generative_compiler.tensor.program import Program

    from .array_api_trace import SymbolicArray, TracedMlipProgram

PrecisionTier = typing.Literal["fp16_tc", "bf16_tc", "fp32", "fp64_accum"]

_EPS_FP16 = 2.0**-10  # ~9.77e-4
_EPS_BF16 = 2.0**-7  # ~7.81e-3
_EPS_FP32 = 2.0**-23  # ~1.19e-7

_FP16_MAX = float(np.finfo(np.float16).max)  # 65504.0
_FP16_MIN_NORMAL = float(np.finfo(np.float16).tiny)  # 2^-14 ~= 6.10e-5
_BF16_MAX = float.fromhex("0x1.fep+127")  # ~3.3895e+38
_BF16_MIN_NORMAL = float(np.finfo(np.float32).tiny)  # 2^-126 ~= 1.18e-38
_FP32_MAX = float(np.finfo(np.float32).max)
_FP32_MIN_NORMAL = float(np.finfo(np.float32).tiny)

_GEMM_PRECISION_RANK: dict[str, int] = {
    "fp16": 0,
    "bf16": 1,
    "fp32": 2,
    "fp64": 3,
}
_GEMM_PRECISION_TO_TIER: dict[str, PrecisionTier] = {
    "fp16": "fp16_tc",
    "bf16": "bf16_tc",
    "fp32": "fp32",
    "fp64": "fp64_accum",
}
_TIER_RANK: dict[PrecisionTier, int] = {
    "fp16_tc": 0,
    "bf16_tc": 1,
    "fp32": 2,
    "fp64_accum": 3,
}


@dataclass(frozen=True)
class OpPrecisionAssignment:
    """Precision recommendation for one live operator in the TensorIR program."""

    op: str
    node_name: str
    shape: tuple[int, ...]
    adjoint_condition: float
    recommended_tier: PrecisionTier
    reason: str


@dataclass(frozen=True)
class MixedPrecisionPlan:
    """End-to-end adjoint-guided mixed-precision synthesis report.

    When ``validated`` and ``calibration_passed`` are both ``True``, the combined
    ``(recommended_gemm_precision, recommended_accum_dtype)`` policy was executed
    end-to-end on the supplied calibration feeds against all floating-point
    program outputs (energy, forces/gradients, and any other observables) and
    verified to remain finite within the requested tolerances relative to an
    FP64-accumulated reference. Calibration validation reflects measured agreement
    on the supplied calibration inputs and does not establish a uniform
    analytical error bound across unseen inputs.
    """

    target_arch: str
    target_energy_tol: float
    target_force_tol: float
    recommended_gemm_precision: typing.Literal["fp16", "bf16", "fp32", "fp64"]
    recommended_accum_dtype: typing.Literal["float32", "float64"]
    max_adjoint_condition: float
    op_assignments: tuple[OpPrecisionAssignment, ...]
    validated: bool = False
    calibration_passed: bool = False
    measured_energy_error: float | None = None
    measured_force_error: float | None = None
    measured_max_output_error: float | None = None
    measured_output_errors: tuple[tuple[str, float], ...] = ()
    rationale: str = ""


@dataclass(frozen=True)
class AutoCompressionReport:
    """Result of automatic radial compression + mixed-precision calibration checks.

    Error metrics are measured on the sampled off-knot calibration graph
    (``calibration_n_atoms`` atoms, ``calibration_n_edges`` directed edges,
    ``calibration_seed``):

    - ``certified_energy_err``: ``|E_cand - E_ref| / calibration_n_atoms`` of
      the returned program (``0.0`` when compression is declined and the exact
      uncompressed program is returned).
    - ``certified_force_rmse`` / ``certified_force_max``: RMSE and max-abs
      error of **assembled atomic forces**
      ``F_i = sum_{e: dst=i} edge_grad[e] - sum_{e: src=i} edge_grad[e]`` for
      the returned program.
    - ``edge_grad_rmse`` / ``edge_grad_max``: RMSE and max-abs error of raw
      per-edge gradients ``dE/d(edge_vec)`` reported separately from assembled
      atomic forces.
    - ``best_rejected_*``: measured errors of the best rejected compressed
      candidate when compression is declined due to tolerance failure.

    Passing these checks confirms agreement on the sampled calibration
    configuration(s) only; it does not establish a uniform analytical error
    bound across all unseen atomic configurations.
    """

    traced: TracedMlipProgram
    spec: MlipModelSpec
    compressed: bool
    n_intervals: int | None
    spline_step: float | None
    table_bytes: int
    certified_energy_err: float
    certified_force_rmse: float
    certified_force_max: float
    spline_node_count: int
    precision_plan: MixedPrecisionPlan
    reason: str
    edge_grad_rmse: float = 0.0
    edge_grad_max: float = 0.0
    best_rejected_energy_err: float | None = None
    best_rejected_force_rmse: float | None = None
    best_rejected_force_max: float | None = None
    best_rejected_edge_grad_rmse: float | None = None
    best_rejected_edge_grad_max: float | None = None
    calibration_n_atoms: int = 0
    calibration_n_edges: int = 0
    calibration_seed: int = 2026
    calibration_r_range: tuple[float, float] = (0.0, 0.0)
    calibration_metric: str = (
        "assembled_atomic_force_from_signed_edge_grad_on_sampled_calibration_graph"
    )


@dataclass(frozen=True)
class _CalibrationSample:
    """Calibration feeds plus full graph topology retained even when inputs are pruned."""

    feeds: dict[str, np.ndarray]
    dst_idx: np.ndarray
    src_idx: np.ndarray
    n_atoms: int
    n_edges: int
    r_lo: float
    r_hi: float
    seed: int


def _infer_calibration_n_atoms(
    traced: TracedMlipProgram,
    inputs_by_name: typing.Mapping[str, typing.Any],
    explicit_n_atoms: int | None,
) -> int:
    """Resolve the calibration atom count without mutating ``traced.program``."""
    if explicit_n_atoms is not None:
        n_at = int(explicit_n_atoms)
        if n_at < 1:
            raise ValueError(f"n_atoms must be >= 1, got {explicit_n_atoms}")
        if "dst_type" in inputs_by_name:
            traced_n = int(inputs_by_name["dst_type"].spec.shape[0])
            if traced_n != n_at:
                raise ValueError(
                    f"explicit n_atoms={n_at} does not match traced dst_type extent {traced_n}"
                )
        return n_at
    if "dst_type" in inputs_by_name:
        return int(inputs_by_name["dst_type"].spec.shape[0])
    if (
        "atom_energy" in traced.program.outputs
        and len(traced.program.outputs["atom_energy"].spec.shape) >= 1
    ):
        return int(traced.program.outputs["atom_energy"].spec.shape[0])
    # Fall back to inspecting live scatter/gather ops indexed by dst_idx/src_idx
    # so pruned dst_type never produces out-of-range calibration indices.
    for nd in traced.program.live_nodes:
        if nd.op == "runtime_indexed_scatter_add":
            axes = tuple(nd.attrs.get("axes", ()))
            maps = nd.inputs[1:]
            for ax, m_nd in zip(axes, maps, strict=True):
                if m_nd.op == "input" and m_nd.attrs.get("name") in (
                    "dst_idx",
                    "src_idx",
                ):
                    return int(nd.spec.shape[int(ax)])
        elif nd.op == "runtime_indexed_select":
            axes = tuple(nd.attrs.get("axes", ()))
            maps = nd.inputs[1:]
            for ax, m_nd in zip(axes, maps, strict=True):
                if m_nd.op == "input" and m_nd.attrs.get("name") in (
                    "dst_idx",
                    "src_idx",
                ):
                    return int(nd.inputs[0].spec.shape[int(ax)])
    return 4


def _assemble_atomic_forces(
    edge_grad: np.ndarray,
    dst_idx: np.ndarray,
    src_idx: np.ndarray,
    n_atoms: int,
    *,
    separate_self_images: bool = True,
) -> np.ndarray:
    """Assemble signed conservative atomic forces from directed edge gradients.

    Matches :func:`generative_compiler.mlip._graph_builders.build_edge_energy_and_grad_program`
    for directed edges ``edge_vec[e] = R[src[e]] - R[dst[e]]`` and
    ``edge_grad[e] = dE / d(edge_vec[e])``:
    ``F[i] = sum_{e: dst[e] == i} edge_grad[e] - sum_{e: src[e] == i} edge_grad[e]``.
    Applies to both ``include_src_idx=True`` and ``include_src_idx=False`` and
    uses ``np.add.at`` so repeated atom indices accumulate properly.

    When ``separate_self_images=True`` (the default for calibration error
    certification), any periodic self-image edge with ``dst_idx[e] == src_idx[e]``
    (e.g. ``trace_n_atoms == 1`` or a single-atom species in a multi-species
    calibration graph) scatters ``+edge_grad[e]`` onto the home-cell atom
    ``dst_idx[e]`` and ``-edge_grad[e]`` onto a dedicated virtual periodic-image
    atom slot so home-cell and periodic-image endpoints do not falsely cancel
    each other to zero. When no self-edges exist, the output has exact shape
    ``(n_atoms, *edge_grad.shape[1:])``.
    """
    g = np.asarray(edge_grad, dtype=np.float64)
    n_at = int(n_atoms)
    if g.shape[0] == 0:
        return np.zeros((n_at, *g.shape[1:]), dtype=np.float64)
    dst_arr = np.asarray(dst_idx, dtype=np.int64)
    src_arr = np.asarray(src_idx, dtype=np.int64)
    self_mask = dst_arr == src_arr
    if separate_self_images and bool(np.any(self_mask)):
        # Route the -g reaction of periodic self-image edges to virtual image
        # atom slots beyond [0, n_atoms) so self-edges never cancel to zero.
        unique_self = np.unique(dst_arr[self_mask])
        slot_by_atom = {int(a): n_at + k for k, a in enumerate(unique_self.tolist())}
        src_eff = src_arr.copy()
        for e_idx in np.flatnonzero(self_mask):
            src_eff[e_idx] = slot_by_atom[int(dst_arr[e_idx])]
        forces = np.zeros((n_at + len(unique_self), *g.shape[1:]), dtype=np.float64)
        np.add.at(forces, dst_arr, g)
        np.add.at(forces, src_eff, -g)
        return forces

    forces = np.zeros((n_at, *g.shape[1:]), dtype=np.float64)
    np.add.at(forces, dst_arr, g)
    np.add.at(forces, src_arr, -g)
    return forces


def _make_calibration_sample(
    traced: TracedMlipProgram,
    spec: MlipModelSpec,
    *,
    r_min_phys: float,
    n_atoms: int | None = None,
    seed: int = 2026,
) -> _CalibrationSample:
    """Build off-knot calibration feeds and retain full ``(dst_idx, src_idx, n_atoms)``."""
    rng = np.random.default_rng(seed)
    inputs_by_name = {
        nd.attrs["name"]: nd for nd in traced.program.live_nodes if nd.op == "input"
    }
    feeds: dict[str, np.ndarray] = {
        k: np.asarray(v) for k, v in traced.weight_feeds.items()
    }
    e_node = inputs_by_name["edge_vec"]
    n_edges = int(e_node.spec.shape[0])
    e_dtype = np.dtype(e_node.spec.dtype)
    n_species = max(1, len(spec.type_map))

    # Spread edge radii across [r_min_phys, 0.98 * rcut] with irrational offsets so
    # calibration points never land trivially on uniform spline knots.
    r_lo = max(float(r_min_phys), 0.12 * float(spec.rcut))
    r_hi = 0.98 * float(spec.rcut)
    fracs = (np.arange(n_edges, dtype=np.float64) + 0.3719) / float(max(n_edges, 1))
    radii = r_lo + (r_hi - r_lo) * fracs
    dirs = rng.normal(size=(n_edges, 3))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-12)
    feeds["edge_vec"] = (dirs * radii[:, None]).astype(e_dtype)

    resolved_n_atoms = _infer_calibration_n_atoms(traced, inputs_by_name, n_atoms)
    dst_type_arr = np.arange(resolved_n_atoms, dtype=np.int64) % n_species
    # Explicitly cover every (ti, tj) species pair and every atom in [0, n_atoms)!
    pairs_i: list[int] = []
    pairs_j: list[int] = []
    atoms_by_sp = [np.flatnonzero(dst_type_arr == sp) for sp in range(n_species)]
    for e_k in range(n_edges):
        ti = (e_k // n_species) % n_species
        tj = e_k % n_species
        ai_pool = atoms_by_sp[ti]
        aj_pool = atoms_by_sp[tj]
        ai = (
            int(ai_pool[(e_k // (n_species * n_species)) % len(ai_pool)])
            if len(ai_pool)
            else (e_k % resolved_n_atoms)
        )
        aj = (
            int(aj_pool[(e_k // (n_species * n_species) + 1) % len(aj_pool)])
            if len(aj_pool)
            else ((e_k + 1) % resolved_n_atoms)
        )
        pairs_i.append(ai)
        pairs_j.append(aj)
    dst_idx_arr = np.asarray(pairs_i, dtype=np.int64)
    src_idx_arr = np.asarray(pairs_j, dtype=np.int64)

    # Only bind inputs that remain live in traced.program so we never introduce
    # unused runtime inputs into the model signature.
    if "dst_idx" in inputs_by_name:
        feeds["dst_idx"] = dst_idx_arr
    if "src_idx" in inputs_by_name:
        feeds["src_idx"] = src_idx_arr
    if "dst_type" in inputs_by_name:
        feeds["dst_type"] = dst_type_arr
    if "dst_type_e" in inputs_by_name:
        feeds["dst_type_e"] = dst_type_arr[dst_idx_arr]
    if "src_type_e" in inputs_by_name:
        feeds["src_type_e"] = dst_type_arr[src_idx_arr]
    if "bar_energy" in inputs_by_name:
        bar_dt = np.dtype(inputs_by_name["bar_energy"].spec.dtype)
        feeds["bar_energy"] = np.ones(
            inputs_by_name["bar_energy"].spec.shape, dtype=bar_dt
        )
    return _CalibrationSample(
        feeds=feeds,
        dst_idx=dst_idx_arr,
        src_idx=src_idx_arr,
        n_atoms=resolved_n_atoms,
        n_edges=n_edges,
        r_lo=r_lo,
        r_hi=r_hi,
        seed=int(seed),
    )


def _make_calibration_feeds(
    traced: TracedMlipProgram,
    spec: MlipModelSpec,
    *,
    r_min_phys: float,
    n_atoms: int | None = None,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    """Build off-knot multi-shell calibration feeds matching ``traced``'s static trace shapes."""
    return _make_calibration_sample(
        traced, spec, r_min_phys=r_min_phys, n_atoms=n_atoms, seed=seed
    ).feeds


def _eval_energy_and_grad(
    traced: TracedMlipProgram,
    feeds: typing.Mapping[str, np.ndarray],
) -> tuple[float, np.ndarray]:
    """Run TensorIR reference interpreter on ``traced`` and return ``(energy, edge_grad)``."""
    res = execute(traced.program, dict(feeds))
    e_val = float(np.asarray(res.outputs["energy"]).reshape(-1)[0])
    g_val = np.asarray(res.outputs["edge_grad"], dtype=np.float64)
    return e_val, g_val


def _round_to_fp16(arr: np.ndarray) -> np.ndarray:
    """Round an array to IEEE-754 binary16 values, returned as float32."""
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        return np.asarray(arr, dtype=np.float16).astype(np.float32)


def _round_to_bf16(arr: np.ndarray) -> np.ndarray:
    """Round an array to IEEE-754 bfloat16 (round-to-nearest-even), returned as float32."""
    orig_shape = np.shape(arr)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        flat = np.array(arr, dtype=np.float32, copy=True, order="C").ravel()
    u = flat.view(np.dtype(np.uint32))
    abs_u = u & np.uint32(0x7FFFFFFF)
    is_nan = abs_u > np.uint32(0x7F800000)
    is_inf = abs_u == np.uint32(0x7F800000)
    # Round-to-nearest-even on the discarded low 16 bits; finite values above
    # _BF16_MAX (0x7F7F0000) carry cleanly into +/-Inf (0x7F800000).
    rounding_bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    rounded = (u + rounding_bias) & np.uint32(0xFFFF0000)
    rounded = np.where(is_inf, u & np.uint32(0xFFFF0000), rounded)
    rounded = np.where(
        is_nan, (u & np.uint32(0xFFFF0000)) | np.uint32(0x00400000), rounded
    )
    return (
        np.asarray(rounded, dtype=np.uint32)
        .view(np.dtype(np.float32))
        .reshape(orig_shape)
    )


def _round_to_precision(arr: np.ndarray, precision: str) -> np.ndarray:
    """Round an array to the operand storage representation of ``precision``."""
    if precision == "fp16":
        return _round_to_fp16(arr)
    if precision == "bf16":
        return _round_to_bf16(arr)
    if precision == "fp32":
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            return np.asarray(arr, dtype=np.float32)
    return np.asarray(arr, dtype=np.float64)


def _format_limits(fmt: str) -> tuple[float, float, float]:
    """Return ``(max_finite, min_normal, eps)`` for ``fp16``/``bf16``/``fp32``."""
    if fmt == "fp16":
        return _FP16_MAX, _FP16_MIN_NORMAL, _EPS_FP16
    if fmt == "bf16":
        return _BF16_MAX, _BF16_MIN_NORMAL, _EPS_BF16
    return _FP32_MAX, _FP32_MIN_NORMAL, _EPS_FP32


def _eval_einsum_abs_and_ref_f64(
    node: typing.Any, operands: typing.Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact FP64 contraction and ``|A| @ |B|`` cancellation numerator."""
    a = node.attrs
    coeff = float(Fraction(*a["coefficient"]))
    if node.op == "einsum":
        if any(v.size == 0 for v in operands):
            z = np.zeros(node.spec.shape, dtype=np.float64)
            return z, z
        ref_args: list[typing.Any] = []
        abs_args: list[typing.Any] = []
        for val, labels in zip(operands, a["labels"], strict=True):
            v64 = np.asarray(val, dtype=np.float64)
            ref_args.extend((v64, list(labels)))
            abs_args.extend((np.abs(v64), list(labels)))
        out_labels = list(a["output"])
        ref_out = (
            np.asarray(
                np.einsum(*ref_args, out_labels, optimize=False), dtype=np.float64
            )
            * coeff
        )
        abs_out = np.asarray(
            np.einsum(*abs_args, out_labels, optimize=False), dtype=np.float64
        ) * abs(coeff)
        return ref_out, abs_out

    # grouped_einsum: operands = (lhs, rhs, offsets)
    lhs, rhs, offsets = operands
    labels = a["labels"]
    out_labels = list(a["output"])
    num_groups = node.spec.shape[0]
    ref_out = np.zeros(node.spec.shape, dtype=np.float64)
    abs_out = np.zeros(node.spec.shape, dtype=np.float64)
    elem_label = max((lbl for row in labels for lbl in row), default=-1) + 1
    lhs_idx = [elem_label, *labels[0]]
    rhs_idx = [elem_label, *labels[1]]
    lhs64 = np.asarray(lhs, dtype=np.float64)
    rhs64 = np.asarray(rhs, dtype=np.float64)
    abs_lhs64 = np.abs(lhs64)
    abs_rhs64 = np.abs(rhs64)
    einsum_interleaved = typing.cast("typing.Any", np.einsum)
    for group in range(num_groups):
        start = int(offsets[group])
        stop = int(offsets[group + 1])
        if stop > start and lhs64.size > 0 and rhs64.size > 0:
            ref_out[group] = (
                einsum_interleaved(
                    lhs64[start:stop],
                    lhs_idx,
                    rhs64[start:stop],
                    rhs_idx,
                    out_labels,
                    optimize=False,
                )
                * coeff
            )
            abs_out[group] = einsum_interleaved(
                abs_lhs64[start:stop],
                lhs_idx,
                abs_rhs64[start:stop],
                rhs_idx,
                out_labels,
                optimize=False,
            ) * abs(coeff)
    return ref_out, abs_out


def _eval_einsum_simulated(
    node: typing.Any,
    operands: typing.Sequence[np.ndarray],
    *,
    gemm_precision: str,
    accum_dtype: str,
) -> np.ndarray | None:
    """Simulate a single ``einsum`` or ``grouped_einsum`` under ``gemm_precision``.

    Native ``float64`` GEMM nodes are always preserved in FP64 (matching the
    CUDA backend's ``use_lowp_step = use_lowp_gemm and not step_is_f64``
    policy). For non-``float64`` GEMMs, low-precision modes (``fp16``, ``bf16``)
    round EVERY floating-point operand to the target storage format before
    contracting in FP32, while ``gemm_precision="fp32"`` ALWAYS contracts in
    FP32 (keeping ``accum_dtype="float64"`` scoped to reductions rather than
    silently upgrading FP32 GEMMs to FP64). Returns ``None`` if any operand or
    contraction output overflows or becomes non-finite.
    """
    del (
        accum_dtype
    )  # Scoped to reduction ops; GEMM precision controls contraction dtype.
    a = node.attrs
    is_grouped = node.op == "grouped_einsum"
    float_ops = operands[:2] if is_grouped else operands

    # Native float64 GEMMs are never downgraded to FP16/BF16/FP32.
    eff_prec = "fp64" if node.spec.dtype == "float64" else gemm_precision

    # Screen & round every floating-point operand to the effective storage format.
    fmt_max = _format_limits(eff_prec)[0] if eff_prec != "fp64" else math.inf
    rounded_ops: list[np.ndarray] = []
    for op in float_ops:
        op64 = np.asarray(op, dtype=np.float64)
        if not np.isfinite(op64).all():
            return None
        if op64.size > 0 and float(np.max(np.abs(op64))) > fmt_max:
            return None
        q = _round_to_precision(op, eff_prec)
        if not np.isfinite(q).all():
            return None
        rounded_ops.append(q)

    # FP16/BF16/FP32 GEMMs contract in FP32; only FP64 GEMMs contract in FP64.
    contract_dt = np.dtype(np.float64) if eff_prec == "fp64" else np.dtype(np.float32)

    coeff = contract_dt.type(float(Fraction(*a["coefficient"])))
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            if not is_grouped:
                if any(v.size == 0 for v in rounded_ops):
                    res = np.zeros(node.spec.shape, dtype=contract_dt)
                else:
                    args: list[typing.Any] = []
                    for val, labels in zip(rounded_ops, a["labels"], strict=True):
                        args.extend((np.asarray(val, dtype=contract_dt), list(labels)))
                    res = (
                        np.asarray(
                            np.einsum(*args, list(a["output"]), optimize=False),
                            dtype=contract_dt,
                        )
                        * coeff
                    )
            else:
                lhs_q = np.asarray(rounded_ops[0], dtype=contract_dt)
                rhs_q = np.asarray(rounded_ops[1], dtype=contract_dt)
                offsets = operands[2]
                labels = a["labels"]
                out_labels = list(a["output"])
                num_groups = node.spec.shape[0]
                src_len = lhs_q.shape[0]
                res = np.zeros(node.spec.shape, dtype=contract_dt)
                elem_label = max((lbl for row in labels for lbl in row), default=-1) + 1
                lhs_idx = [elem_label, *labels[0]]
                rhs_idx = [elem_label, *labels[1]]
                einsum_interleaved = typing.cast("typing.Any", np.einsum)
                for group in range(num_groups):
                    start = int(offsets[group])
                    stop = int(offsets[group + 1])
                    if start < 0 or stop < start or stop > src_len:
                        return None
                    if stop > start and lhs_q.size > 0 and rhs_q.size > 0:
                        res[group] = (
                            einsum_interleaved(
                                lhs_q[start:stop],
                                lhs_idx,
                                rhs_q[start:stop],
                                rhs_idx,
                                out_labels,
                                optimize=False,
                            )
                            * coeff
                        )
            if not np.isfinite(res).all():
                return None
            out = np.asarray(res, dtype=node.spec.dtype)
            if not np.isfinite(out).all():
                return None
            return out
    except (FloatingPointError, OverflowError, ValueError):
        return None


def _screen_gemm_format(
    node: typing.Any,
    operands: typing.Sequence[np.ndarray],
    fmt: str,
    *,
    ref_out_f64: np.ndarray,
    cancel_cond: float,
    out_scale: float,
    eff_tol: float,
) -> tuple[bool, str, float]:
    """Screen all floating-point operands and rounded contraction for ``fmt``.

    Checks operand finiteness, finite range (overflow), subnormal/underflow
    precision loss, rounded-operand contraction error, and cancellation
    conditioning so unsafe low-precision GEMMs are rejected before end-to-end
    validation.
    """
    fmt_max, fmt_min_normal, fmt_eps = _format_limits(fmt)
    tol_budget = eff_tol * 0.5 if fmt in ("fp16", "bf16") else eff_tol
    float_ops = operands[:2] if node.op == "grouped_einsum" else operands

    for m, op in enumerate(float_ops):
        op64 = np.asarray(op, dtype=np.float64)
        if not np.isfinite(op64).all():
            return False, f"operand {m} is non-finite", math.inf
        op_max = float(np.max(np.abs(op64))) if op64.size else 0.0
        if op_max > fmt_max:
            return (
                False,
                f"operand {m} max_abs={op_max:.3e} exceeds {fmt.upper()} max ({fmt_max:.3e})",
                math.inf,
            )
        q = _round_to_precision(op, fmt)
        if not np.isfinite(q).all():
            return (
                False,
                f"operand {m} overflows/becomes non-finite in {fmt.upper()}",
                math.inf,
            )
        nz = op64 != 0.0
        if np.any(nz):
            if np.all(q[nz] == 0.0):
                return (
                    False,
                    f"operand {m} completely underflows to zero in {fmt.upper()}",
                    math.inf,
                )
            if np.any(np.abs(op64[nz]) < fmt_min_normal):
                op_err = float(np.max(np.abs(q.astype(np.float64) - op64)))
                op_rel_err = op_err / max(op_max, 1e-30)
                if op_rel_err > tol_budget:
                    return (
                        False,
                        (
                            f"operand {m} loses precision in {fmt.upper()} subnormal/underflow range "
                            f"(rel_err={op_rel_err:.2e} > {tol_budget:.2e})"
                        ),
                        op_rel_err,
                    )

    y_sim = _eval_einsum_simulated(
        node, operands, gemm_precision=fmt, accum_dtype="float32"
    )
    if y_sim is None or not np.isfinite(y_sim).all():
        return (
            False,
            f"contraction overflows or becomes non-finite in {fmt.upper()}",
            math.inf,
        )
    local_abs_err = (
        float(np.max(np.abs(y_sim.astype(np.float64) - ref_out_f64)))
        if ref_out_f64.size
        else 0.0
    )
    local_rel_err = local_abs_err / max(out_scale, 1e-12)
    if not math.isfinite(local_rel_err) or local_rel_err > tol_budget:
        return (
            False,
            (
                f"{fmt.upper()} rounded-operand contraction error {local_rel_err:.2e} "
                f"exceeds budget {tol_budget:.2e} (cancel_cond={cancel_cond:.1f})"
            ),
            local_rel_err,
        )
    if cancel_cond * fmt_eps > tol_budget:
        return (
            False,
            (
                f"{fmt.upper()} cancellation risk (cancel_cond={cancel_cond:.1f}, "
                f"cancel_cond*eps={cancel_cond * fmt_eps:.2e} > {tol_budget:.2e})"
            ),
            local_rel_err,
        )
    return (
        True,
        (
            f"GEMM operands and contraction safe in {fmt.upper()} "
            f"(local_rel_err={local_rel_err:.2e}, cancel_cond={cancel_cond:.1f})"
        ),
        local_rel_err,
    )


_EvalStatus = typing.Literal["ok", "arithmetic", "eval_error"]

_ARITHMETIC_VALUE_ERROR_MARKERS: tuple[str, ...] = (
    "non-finite",
    "overflow",
    "divide",
    "division",
    "sqrt",
    "negative",
    "domain",
    "singular",
    "positive definite",
    "not positive",
    "nan",
    "inf",
)


def _eval_program_precision(
    program: Program,
    feeds: typing.Mapping[str, np.ndarray],
    *,
    gemm_precision: str,
    accum_dtype: str,
) -> tuple[dict[str, np.ndarray] | None, str | None, _EvalStatus]:
    """Execute ``program`` end-to-end with simulated ``(gemm_precision, accum_dtype)``.

    Distinguishes genuine arithmetic failures (``"arithmetic"``: overflow,
    non-finite values, domain errors) from structural/unsupported-op evaluation
    failures (``"eval_error"``) so callers never misreport an unrun validation
    as an arithmetic escalation or a validated plan.
    """
    from generative_compiler.tensor.interpreter import _evaluate as _interp_eval

    values: dict[typing.Any, np.ndarray] = {}
    names = program.debug_names
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        for node in program.live_nodes:
            op_vals = [values[n] for n in node.inputs]
            try:
                if node.op in ("einsum", "grouped_einsum") and node.spec.dtype in (
                    "float16",
                    "bfloat16",
                    "float32",
                    "float64",
                ):
                    value = _eval_einsum_simulated(
                        node,
                        op_vals,
                        gemm_precision=gemm_precision,
                        accum_dtype=accum_dtype,
                    )
                    if value is None:
                        return (
                            None,
                            f"non-finite or overflow at {names[node]} ({node.op}) in {gemm_precision}",
                            "arithmetic",
                        )
                elif (
                    node.op == "reduce"
                    and accum_dtype == "float64"
                    and node.spec.dtype in ("float16", "bfloat16", "float32")
                ):
                    red64 = np.sum(
                        np.asarray(op_vals[0], dtype=np.float64),
                        axis=node.attrs["axes"],
                        dtype=np.float64,
                    )
                    value = np.asarray(red64, dtype=node.spec.dtype)
                else:
                    value = np.asarray(_interp_eval(node, op_vals, feeds, None))
            except (FloatingPointError, OverflowError) as exc:
                return (
                    None,
                    f"non-finite arithmetic at {names[node]} ({node.op}) in {gemm_precision}: {exc}",
                    "arithmetic",
                )
            except ValueError as exc:
                msg_low = str(exc).lower()
                if any(tok in msg_low for tok in _ARITHMETIC_VALUE_ERROR_MARKERS):
                    return (
                        None,
                        f"arithmetic domain error at {names[node]} ({node.op}) in {gemm_precision}: {exc}",
                        "arithmetic",
                    )
                return (
                    None,
                    f"evaluation error at {names[node]} ({node.op}): {exc}",
                    "eval_error",
                )
            except Exception as exc:  # noqa: BLE001 - report arbitrary interpreter evaluation failure as eval_error
                return (
                    None,
                    f"evaluation error at {names[node]} ({node.op}): {exc}",
                    "eval_error",
                )
            if (
                np.issubdtype(value.dtype, np.floating)
                or np.issubdtype(value.dtype, np.complexfloating)
            ) and not np.isfinite(value).all():
                return (
                    None,
                    f"non-finite tensor at {names[node]} ({node.op}) in {gemm_precision}",
                    "arithmetic",
                )
            values[node] = value
    return {name: values[nd] for name, nd in program.outputs.items()}, None, "ok"


def _validate_policy_outputs(
    sim_outs: typing.Mapping[str, np.ndarray],
    ref_outs: typing.Mapping[str, np.ndarray],
    *,
    target_energy_tol: float,
    target_force_tol: float,
    feeds: typing.Mapping[str, np.ndarray],
    calibration_dst_idx: np.ndarray | None = None,
    calibration_src_idx: np.ndarray | None = None,
    calibration_n_atoms: int | None = None,
) -> tuple[
    bool,
    float | None,
    float | None,
    float | None,
    tuple[tuple[str, float], ...],
    list[str],
]:
    """Compare simulated outputs against FP64 reference on all floating-point observables."""
    energy_err: float | None = None
    force_err: float | None = None
    max_err: float | None = None
    out_errs: list[tuple[str, float]] = []
    failures: list[str] = []

    for name, ref_arr in ref_outs.items():
        if not (
            np.issubdtype(ref_arr.dtype, np.floating)
            or np.issubdtype(ref_arr.dtype, np.complexfloating)
        ):
            continue
        sim_arr = sim_outs[name]
        if not np.isfinite(sim_arr).all():
            out_errs.append((name, math.inf))
            failures.append(f"{name}=non-finite")
            max_err = math.inf
            if name in ("energy", "atom_energy"):
                energy_err = math.inf
            elif name in ("forces", "edge_grad") or "force" in name or "grad" in name:
                force_err = math.inf
            continue
        diff = np.asarray(sim_arr, dtype=np.float64) - np.asarray(
            ref_arr, dtype=np.float64
        )
        err = float(np.max(np.abs(diff))) if diff.size else 0.0

        if name in ("energy", "atom_energy"):
            tol = target_energy_tol
            energy_err = err if energy_err is None else max(energy_err, err)
        elif name in ("forces", "edge_grad") or "force" in name or "grad" in name:
            tol = target_force_tol
            # When validating edge_grad without an explicit forces output, also
            # check signed atomic force assembly using retained or fed indices.
            if (
                name == "edge_grad"
                and "forces" not in ref_outs
                and diff.ndim == 2
                and diff.shape[1] == 3
            ):
                dst_i = (
                    np.asarray(calibration_dst_idx, dtype=np.int64)
                    if calibration_dst_idx is not None
                    else (
                        np.asarray(feeds["dst_idx"], dtype=np.int64)
                        if "dst_idx" in feeds
                        else None
                    )
                )
                src_i = (
                    np.asarray(calibration_src_idx, dtype=np.int64)
                    if calibration_src_idx is not None
                    else (
                        np.asarray(feeds["src_idx"], dtype=np.int64)
                        if "src_idx" in feeds
                        else None
                    )
                )
                if (
                    dst_i is not None
                    and dst_i.ndim == 1
                    and dst_i.shape[0] == diff.shape[0]
                    and dst_i.size
                ):
                    n_at = (
                        int(calibration_n_atoms)
                        if calibration_n_atoms is not None
                        else int(np.max(dst_i)) + 1
                    )
                    if (
                        src_i is not None
                        and src_i.ndim == 1
                        and src_i.shape[0] == diff.shape[0]
                    ):
                        n_at = max(n_at, int(np.max(src_i)) + 1)
                    if "dst_type" in feeds:
                        n_at = max(n_at, int(np.asarray(feeds["dst_type"]).shape[0]))
                    if (
                        src_i is not None
                        and src_i.ndim == 1
                        and src_i.shape[0] == diff.shape[0]
                    ):
                        df_atom = _assemble_atomic_forces(diff, dst_i, src_i, n_at)
                    else:
                        df_atom = np.zeros((n_at, 3), dtype=np.float64)
                        np.add.at(df_atom, dst_i, diff)
                    err = max(err, float(np.max(np.abs(df_atom))))
            force_err = err if force_err is None else max(force_err, err)
        else:
            tol = min(target_energy_tol, target_force_tol)

        out_errs.append((name, err))
        max_err = err if max_err is None else max(max_err, err)
        if not math.isfinite(err) or err > tol:
            failures.append(f"{name} err={err:.2e} > tol={tol:.2e}")

    return len(failures) == 0, energy_err, force_err, max_err, tuple(out_errs), failures


def synthesize_mixed_precision_plan(
    program: Program,
    feeds: typing.Mapping[str, np.ndarray],
    *,
    target: str | CudaTargetInfo = "sm_120",
    target_energy_tol: float = 1e-4,
    target_force_tol: float = 1e-3,
    ref_energy: float | None = None,
    ref_force_scale: float | None = None,
    calibration_dst_idx: np.ndarray | None = None,
    calibration_src_idx: np.ndarray | None = None,
    calibration_n_atoms: int | None = None,
) -> MixedPrecisionPlan:
    """Synthesize and calibration-validate per-operator mixed-precision policies.

    1. Screens every live GEMM/contraction operator (``einsum`` and
       ``grouped_einsum``) across ALL operands for format representability
       (range/overflow, non-finite values, subnormal/underflow precision loss)
       and cancellation (both componentwise ``|A| @ |B|`` conditioning and
       direct rounded-operand contraction error) in FP16, BF16, and FP32.
    2. Validates the combined ``(gemm_precision, accum_dtype)`` policy end-to-end
       against ALL floating-point program observables (energy, forces/gradients,
       and any other outputs) on the supplied calibration ``feeds`` relative to
       an FP64-accumulated reference, escalating precision automatically when a
       candidate produces non-finite values or exceeds tolerance.

    Note: passing calibration validation confirms agreement on the supplied
    calibration inputs and does not establish a uniform analytical error bound
    across arbitrary unseen inputs.
    """
    if not (math.isfinite(target_energy_tol) and target_energy_tol > 0.0):
        raise ValueError(
            f"target_energy_tol must be finite and > 0, got {target_energy_tol}"
        )
    if not (math.isfinite(target_force_tol) and target_force_tol > 0.0):
        raise ValueError(
            f"target_force_tol must be finite and > 0, got {target_force_tol}"
        )

    from generative_compiler.tensor.interpreter import _run as _interp_run

    tinfo = (
        target
        if isinstance(target, CudaTargetInfo)
        else cuda_target_info(normalize_cuda_architecture(target))
    )
    supports_bf16 = tinfo.compute_capability_major >= 8
    feeds_dict = dict(feeds)
    val_map, _, _ = _interp_run(
        program, feeds_dict, debug=False, max_bytes=256 * 1024 * 1024
    )
    out_vals = {name: val_map[nd] for name, nd in program.outputs.items()}

    # Compute an FP64-accumulated reference for end-to-end precision validation.
    ref_outs_f64, ref_err_msg, _ref_err_kind = _eval_program_precision(
        program, feeds_dict, gemm_precision="fp64", accum_dtype="float64"
    )
    ref_valid = ref_outs_f64 is not None
    ref_outs = ref_outs_f64 if ref_outs_f64 is not None else out_vals
    has_fp_outputs = any(
        np.issubdtype(arr.dtype, np.floating)
        or np.issubdtype(arr.dtype, np.complexfloating)
        for arr in ref_outs.values()
    )

    energy_val = (
        float(ref_energy)
        if ref_energy is not None
        else (
            float(np.asarray(ref_outs["energy"]).reshape(-1)[0])
            if "energy" in ref_outs
            else 1.0
        )
    )
    grad_arr = (
        np.asarray(ref_outs["forces"], dtype=np.float64)
        if "forces" in ref_outs
        else (
            np.asarray(ref_outs["edge_grad"], dtype=np.float64)
            if "edge_grad" in ref_outs
            else np.ones(1, dtype=np.float64)
        )
    )
    e_scale = max(abs(energy_val), 1.0)
    f_scale = (
        float(ref_force_scale)
        if ref_force_scale is not None
        else max(float(np.max(np.abs(grad_arr))), 1.0)
    )
    eff_tol = min(
        float(target_energy_tol) / e_scale,
        float(target_force_tol) / f_scale,
    )

    # Probe real activation magnitudes AND operand representability/cancellation.
    assignments: list[OpPrecisionAssignment] = []
    max_cond = 1.0
    gemm_tiers: list[PrecisionTier] = []
    gemm_all_fp16_ok = True
    gemm_all_bf16_ok = True
    needs_fp64_accum = False

    out_nodes = set(program.outputs.values())
    for idx, nd in enumerate(program.live_nodes):
        if nd.op in (
            "input",
            "constant",
            "reshape",
            "broadcast",
            "slice",
            "transpose",
            "cast",
        ):
            continue
        if nd.spec.dtype not in ("float16", "bfloat16", "float32", "float64"):
            continue
        shape = tuple(int(s) for s in nd.spec.shape)
        arr = val_map.get(nd)
        if arr is not None:
            a64 = np.asarray(arr, dtype=np.float64)
            max_abs = float(np.max(np.abs(a64))) if a64.size else 0.0
            rms = float(np.sqrt(np.mean(a64 * a64))) if a64.size else 0.0
            cond = max(1.0, max_abs / max(rms, 1e-6), max_abs / e_scale)
        else:
            max_abs = 0.0
            rms = 0.0
            cond = (
                10.0
                if nd.op
                in (
                    "einsum",
                    "grouped_einsum",
                    "reduce",
                    "scatter_add",
                    "runtime_indexed_scatter_add",
                )
                else 2.0
            )

        is_global_reduction = (nd in out_nodes) or (
            nd.op in ("reduce", "scatter_add", "runtime_indexed_scatter_add")
            and len(shape) <= 1
        )
        if nd.op in ("einsum", "grouped_einsum"):
            op_vals = [val_map[inp] for inp in nd.inputs]
            ref_c64, abs_c64 = _eval_einsum_abs_and_ref_f64(nd, op_vals)
            out_max = float(np.max(np.abs(ref_c64))) if ref_c64.size else 0.0
            out_rms = (
                float(np.sqrt(np.mean(ref_c64 * ref_c64))) if ref_c64.size else 0.0
            )
            out_scale = max(out_max, out_rms, 1.0)
            denom = np.maximum(np.abs(ref_c64), max(out_rms, e_scale * 1e-3, 1e-12))
            cancel_cond = (
                max(1.0, float(np.max(abs_c64 / denom))) if abs_c64.size else 1.0
            )
            cond = max(cond, cancel_cond)

            if nd.spec.dtype == "float64":
                # Native float64 GEMMs are preserved in FP64 (matches CUDA
                # backend policy: use_lowp_step = use_lowp_gemm and not step_is_f64).
                gemm_all_fp16_ok = False
                gemm_all_bf16_ok = False
                tier: PrecisionTier = "fp64_accum"
                needs_fp64_accum = True
                reason = (
                    f"Native float64 GEMM preserved in FP64 "
                    f"(cancel_cond={cancel_cond:.1f})."
                )
            else:
                fp16_ok, fp16_msg, _ = _screen_gemm_format(
                    nd,
                    op_vals,
                    "fp16",
                    ref_out_f64=ref_c64,
                    cancel_cond=cancel_cond,
                    out_scale=out_scale,
                    eff_tol=eff_tol,
                )
                bf16_ok, bf16_msg, _ = (
                    _screen_gemm_format(
                        nd,
                        op_vals,
                        "bf16",
                        ref_out_f64=ref_c64,
                        cancel_cond=cancel_cond,
                        out_scale=out_scale,
                        eff_tol=eff_tol,
                    )
                    if supports_bf16
                    else (
                        False,
                        f"BF16 Tensor Cores unsupported on {tinfo.architecture}",
                        math.inf,
                    )
                )
                fp32_ok, fp32_msg, _ = _screen_gemm_format(
                    nd,
                    op_vals,
                    "fp32",
                    ref_out_f64=ref_c64,
                    cancel_cond=cancel_cond,
                    out_scale=out_scale,
                    eff_tol=eff_tol,
                )
                gemm_all_fp16_ok = gemm_all_fp16_ok and fp16_ok
                gemm_all_bf16_ok = gemm_all_bf16_ok and bf16_ok

                if fp16_ok:
                    tier = "fp16_tc"
                    reason = fp16_msg
                elif bf16_ok:
                    tier = "bf16_tc"
                    reason = f"FP16 rejected ({fp16_msg}); {bf16_msg}"
                elif fp32_ok:
                    tier = "fp32"
                    reason = (
                        f"FP16 rejected ({fp16_msg}); BF16 rejected ({bf16_msg}); "
                        f"{fp32_msg}"
                    )
                else:
                    tier = "fp64_accum"
                    needs_fp64_accum = True
                    reason = (
                        f"High-condition/high-precision GEMM requires FP64 "
                        f"(FP32 rejected: {fp32_msg}; cancel_cond={cancel_cond:.1f})."
                    )
            gemm_tiers.append(tier)
            if (
                is_global_reduction
                and tier != "fp64_accum"
                and (cond * _EPS_FP32 > eff_tol * 0.25 or nd.spec.dtype == "float64")
            ):
                needs_fp64_accum = True
        elif is_global_reduction:
            if cond * _EPS_FP32 > eff_tol * 0.25 or nd.spec.dtype == "float64":
                tier = "fp64_accum"
                needs_fp64_accum = True
                reason = f"Global/output reduction (cond={cond:.1f}); FP64 accum prevents drift."
            else:
                tier = "fp32"
                reason = f"Reduction within FP32 tolerance (cond*eps32={cond * _EPS_FP32:.2e})."
        else:
            if cond * _EPS_FP32 <= eff_tol and nd.spec.dtype != "float64":
                tier = "fp32"
                reason = f"Elementwise/spline op safe in FP32 (cond*eps32={cond * _EPS_FP32:.2e})."
            else:
                tier = "fp64_accum"
                needs_fp64_accum = True
                reason = f"High-sensitivity op (cond={cond:.1f}) requires FP64."

        max_cond = max(max_cond, cond)
        assignments.append(
            OpPrecisionAssignment(
                op=nd.op,
                node_name=f"{nd.op}_{idx}",
                shape=shape,
                adjoint_condition=float(cond),
                recommended_tier=tier,
                reason=reason,
            )
        )

    cross_gemm_note: str | None = None
    if any(t == "fp64_accum" for t in gemm_tiers):
        init_gemm: typing.Literal["fp16", "bf16", "fp32", "fp64"] = "fp64"
    elif gemm_tiers and gemm_all_fp16_ok and all(t == "fp16_tc" for t in gemm_tiers):
        init_gemm = "fp16"
    elif (
        gemm_tiers
        and supports_bf16
        and gemm_all_bf16_ok
        and all(t in ("fp16_tc", "bf16_tc") for t in gemm_tiers)
    ):
        init_gemm = "bf16"
    else:
        init_gemm = "fp32"
        if (
            gemm_tiers
            and all(t in ("fp16_tc", "bf16_tc") for t in gemm_tiers)
            and not gemm_all_fp16_ok
            and not gemm_all_bf16_ok
        ):
            cross_gemm_note = (
                "Cross-GEMM FP16/BF16 incompatibility: no single low-precision "
                "format satisfies every GEMM (FP16 mantissa vs BF16 dynamic range); "
                "promoted global GEMM precision to fp32"
            )
    init_accum: typing.Literal["float32", "float64"] = (
        "float64" if needs_fp64_accum else "float32"
    )

    # Build escalation ladder starting from the screened candidate and validate
    # the COMBINED policy end-to-end on all calibration observables.
    candidates: list[
        tuple[
            typing.Literal["fp16", "bf16", "fp32", "fp64"],
            typing.Literal["float32", "float64"],
        ]
    ] = []
    if init_gemm == "fp16" and gemm_all_fp16_ok:
        candidates.append(("fp16", init_accum))
    if (
        _GEMM_PRECISION_RANK[init_gemm] <= _GEMM_PRECISION_RANK["bf16"]
        and gemm_tiers
        and supports_bf16
        and gemm_all_bf16_ok
    ):
        candidates.append(("bf16", init_accum))
    if _GEMM_PRECISION_RANK[init_gemm] <= _GEMM_PRECISION_RANK["fp32"]:
        candidates.append(("fp32", init_accum))
        if init_accum != "float64":
            candidates.append(("fp32", "float64"))
    candidates.append(("fp64", "float64"))

    chosen_gemm: typing.Literal["fp16", "bf16", "fp32", "fp64"] = init_gemm
    chosen_accum: typing.Literal["float32", "float64"] = init_accum
    did_validate = False
    cal_passed = False
    validation_abort_reason: str | None = None
    measured_e_err: float | None = None
    measured_f_err: float | None = None
    measured_max_err: float | None = None
    measured_out_errs: tuple[tuple[str, float], ...] = ()
    escalation_notes: list[str] = []

    if not ref_valid:
        validation_abort_reason = (
            f"FP64 reference evaluation could not run ({ref_err_msg})"
        )
    elif not has_fp_outputs:
        validation_abort_reason = (
            "program has no floating-point outputs to validate on calibration feeds"
        )
    else:
        chosen_gemm = "fp64"
        chosen_accum = "float64"
        for cand_gemm, cand_accum in candidates:
            sim_outs, sim_err, sim_status = _eval_program_precision(
                program,
                feeds_dict,
                gemm_precision=cand_gemm,
                accum_dtype=cand_accum,
            )
            if sim_status == "eval_error":
                # Non-arithmetic evaluation error (e.g. unsupported primitive):
                # abort validation and mark the plan explicitly unvalidated.
                did_validate = False
                cal_passed = False
                chosen_gemm = init_gemm
                chosen_accum = init_accum
                validation_abort_reason = (
                    f"simulated evaluation could not run at {cand_gemm}/{cand_accum} "
                    f"({sim_err})"
                )
                break
            if sim_outs is None:
                did_validate = True
                escalation_notes.append(
                    f"{cand_gemm}/{cand_accum} rejected ({sim_err})"
                )
                continue
            did_validate = True
            passed, e_err, f_err, m_err, out_errs, fail_reasons = (
                _validate_policy_outputs(
                    sim_outs,
                    ref_outs,
                    target_energy_tol=float(target_energy_tol),
                    target_force_tol=float(target_force_tol),
                    feeds=feeds_dict,
                    calibration_dst_idx=calibration_dst_idx,
                    calibration_src_idx=calibration_src_idx,
                    calibration_n_atoms=calibration_n_atoms,
                )
            )
            if passed:
                chosen_gemm = cand_gemm
                chosen_accum = cand_accum
                cal_passed = True
                measured_e_err = e_err
                measured_f_err = f_err
                measured_max_err = m_err
                measured_out_errs = out_errs
                break
            escalation_notes.append(
                f"{cand_gemm}/{cand_accum} rejected ({'; '.join(fail_reasons)})"
            )
            # Keep the last measured errors in case all candidates fail.
            measured_e_err = e_err
            measured_f_err = f_err
            measured_max_err = m_err
            measured_out_errs = out_errs

    # Always reconcile per-operator GEMM tiers so no GEMM assignment stays below
    # the final global GEMM precision (whether due to escalation or cross-GEMM
    # FP16/BF16 incompatibility).
    final_gemm_tier = _GEMM_PRECISION_TO_TIER[chosen_gemm]
    reconcile_reasons: list[str] = []
    if cross_gemm_note:
        reconcile_reasons.append(cross_gemm_note)
    if escalation_notes:
        reconcile_reasons.append("; ".join(escalation_notes))
    reconcile_summary = (
        "; ".join(reconcile_reasons)
        if reconcile_reasons
        else f"aligned with global GEMM precision {chosen_gemm}"
    )
    reconciled_assignments: list[OpPrecisionAssignment] = []
    for a_item in assignments:
        if (
            a_item.op in ("einsum", "grouped_einsum")
            and _TIER_RANK[a_item.recommended_tier] < _TIER_RANK[final_gemm_tier]
        ):
            reconciled_assignments.append(
                OpPrecisionAssignment(
                    op=a_item.op,
                    node_name=a_item.node_name,
                    shape=a_item.shape,
                    adjoint_condition=a_item.adjoint_condition,
                    recommended_tier=final_gemm_tier,
                    reason=(
                        f"Reconciled from {a_item.recommended_tier} to {final_gemm_tier} "
                        f"({reconcile_summary})."
                    ),
                )
            )
        else:
            reconciled_assignments.append(a_item)
    assignments = reconciled_assignments

    err_parts: list[str] = []
    if measured_e_err is not None:
        err_parts.append(
            f"energy_err={measured_e_err:.2e} (tol={target_energy_tol:.2e})"
        )
    if measured_f_err is not None:
        err_parts.append(f"force_err={measured_f_err:.2e} (tol={target_force_tol:.2e})")
    if not err_parts and measured_max_err is not None:
        err_parts.append(f"max_out_err={measured_max_err:.2e}")
    err_summary = ", ".join(err_parts) if err_parts else "no floating-point outputs"
    prefix_parts: list[str] = []
    if cross_gemm_note:
        prefix_parts.append(cross_gemm_note)
    if escalation_notes:
        prefix_parts.append(f"Escalated ({'; '.join(escalation_notes)})")
    rationale_prefix = f"{'; '.join(prefix_parts)} -> " if prefix_parts else ""
    if not did_validate:
        rationale = (
            f"{rationale_prefix}Unvalidated heuristic plan {chosen_gemm}/{chosen_accum}: "
            f"{validation_abort_reason}."
        )
    elif cal_passed:
        rationale = (
            f"{rationale_prefix}End-to-end calibration validated {chosen_gemm}/{chosen_accum} "
            f"on supplied feeds ({err_summary}; empirical calibration agreement, not a "
            f"uniform bound over unseen inputs)."
        )
    else:
        rationale = (
            f"{rationale_prefix}End-to-end calibration FAILED even at "
            f"{chosen_gemm}/{chosen_accum} ({err_summary})."
        )

    return MixedPrecisionPlan(
        target_arch=tinfo.architecture,
        target_energy_tol=float(target_energy_tol),
        target_force_tol=float(target_force_tol),
        recommended_gemm_precision=chosen_gemm,
        recommended_accum_dtype=chosen_accum,
        max_adjoint_condition=float(max_cond),
        op_assignments=tuple(assignments),
        validated=did_validate,
        calibration_passed=did_validate and cal_passed,
        measured_energy_error=measured_e_err,
        measured_force_error=measured_f_err,
        measured_max_output_error=measured_max_err,
        measured_output_errors=measured_out_errs,
        rationale=rationale,
    )


def auto_compress_edge_mlip(
    energy_fn: typing.Callable[
        [EdgeGraphInputs], SymbolicArray | tuple[SymbolicArray, SymbolicArray | None]
    ],
    *,
    rcut: float,
    species: typing.Sequence[str],
    architecture: str = "auto-compressed-mlip",
    edge_dtype: str = "float32",
    trace_n_atoms: int = 11,
    trace_n_edges: int = 37,
    include_src_idx: bool = False,
    target: str | CudaTargetInfo = "sm_120",
    target_energy_tol: float = 1e-4,
    target_force_tol: float = 5e-4,
    r_min_phys: float = 0.6,
    candidate_intervals: typing.Sequence[int] = (64, 128, 256, 512, 1024),
    max_table_bytes: int = 2 * 1024 * 1024,
    seed: int = 2026,
    training: bool = False,
) -> AutoCompressionReport:
    """Automatically compress 1D radial trunks of *any* Array-API MLIP with calibration checks.

    **Inference-only safety guard**: Radial cubic-spline tabulation freezes MLP
    weights into a static lookup table, which would sever parameter gradients
    ``dL/dtheta`` and become stale after every optimizer step. Whenever
    ``training=True``, ``getattr(energy_fn, "training", False)`` is truthy
    (e.g. a PyTorch ``nn.Module`` in train mode), or any weight input in the
    traced TensorIR program is marked ``differentiable=True``, tabulation is
    unconditionally bypassed while mixed-precision policy synthesis still runs.

    1. Traces the uncompressed reference ``energy_fn`` and builds an off-knot
       multi-shell calibration graph covering all ``trace_n_atoms`` atoms and
       species pairs (retaining both ``dst_idx`` and ``src_idx`` even when
       unused inputs are pruned from the traced TensorIR program).
    2. Sweeps ``candidate_intervals`` from coarsest (most L1-resident) to finest,
       invoking ``auto_tabulate_1d_radial_subgraphs`` and checking BOTH cache budget
       (``<= max_table_bytes``) AND per-atom energy + **assembled atomic force**
       error (``F_i = sum_{e: dst=i} edge_grad[e] - sum_{e: src=i} edge_grad[e]``,
       matching :func:`generative_compiler.mlip._graph_builders.build_edge_energy_and_grad_program`
       for both ``include_src_idx=True`` and ``include_src_idx=False``). Raw
       ``edge_grad`` max/RMSE statistics are reported separately on the report.
    3. Selects the smallest table meeting ``(target_energy_tol, target_force_tol)``
       on the calibration sample (unlocking zero-HBM ``BilinearSplineScatter``
       and ``bss_inline_edge_fused`` during CUDA compilation), or safely keeps the
       exact uncompressed program if no table meets the tolerance/cache budget.
    4. Synthesizes a calibration-validated :class:`MixedPrecisionPlan` for the
       resulting program.

    Note: passing calibration checks verifies agreement on the sampled calibration
    configuration(s) only and does not establish a uniform analytical error bound
    across all unseen atomic configurations.
    """
    if not (math.isfinite(rcut) and float(rcut) > 0.0):
        raise ValueError(f"rcut must be finite and > 0, got {rcut}")
    if not (
        math.isfinite(r_min_phys) and 0.0 <= float(r_min_phys) < 0.98 * float(rcut)
    ):
        raise ValueError(
            f"r_min_phys must satisfy 0 <= r_min_phys < 0.98*rcut, got {r_min_phys}"
        )
    if not (math.isfinite(target_energy_tol) and target_energy_tol > 0.0):
        raise ValueError(
            f"target_energy_tol must be finite and > 0, got {target_energy_tol}"
        )
    if not (math.isfinite(target_force_tol) and target_force_tol > 0.0):
        raise ValueError(
            f"target_force_tol must be finite and > 0, got {target_force_tol}"
        )
    if int(trace_n_atoms) < 1:
        raise ValueError(f"trace_n_atoms must be >= 1, got {trace_n_atoms}")
    if int(trace_n_edges) < 1:
        raise ValueError(f"trace_n_edges must be >= 1, got {trace_n_edges}")
    valid_intervals = sorted({int(k) for k in candidate_intervals if int(k) >= 8})
    if not valid_intervals:
        raise ValueError("candidate_intervals must include at least one integer >= 8")

    ref_traced, ref_spec = trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=species,
        architecture=architecture,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        edge_dtype=edge_dtype,
        include_src_idx=include_src_idx,
        auto_tabulate_radial_rcut=None,
    )
    ref_spline_count = sum(
        1 for nd in ref_traced.program.live_nodes if nd.op == "cubic_spline_1d"
    )
    cal = _make_calibration_sample(
        ref_traced,
        ref_spec,
        r_min_phys=r_min_phys,
        n_atoms=int(trace_n_atoms),
        seed=seed,
    )
    ref_feeds = cal.feeds
    e_ref, g_ref = _eval_energy_and_grad(ref_traced, ref_feeds)
    n_atoms = cal.n_atoms
    f_ref = _assemble_atomic_forces(g_ref, cal.dst_idx, cal.src_idx, n_atoms)
    force_scale = max(
        float(np.max(np.abs(f_ref))) if f_ref.size else 0.0,
        float(np.max(np.abs(g_ref))) if g_ref.size else 0.0,
        1.0,
    )
    cal_sample_desc = (
        f"calibration sample (n_atoms={cal.n_atoms}, n_edges={cal.n_edges}, "
        f"r in [{cal.r_lo:.3f}, {cal.r_hi:.3f}]A, seed={cal.seed}; empirical sample "
        f"agreement only, not a uniform analytical bound over unseen configurations)"
    )

    # Strict training-mode bypass: never freeze trainable weights into static spline tables.
    has_trainable_weights = any(
        nd.op == "input"
        and nd.spec.differentiable
        and nd.attrs.get("name") in ref_traced.weight_feeds
        for nd in ref_traced.program.live_nodes
    )
    if (
        bool(training)
        or bool(getattr(energy_fn, "training", False))
        or has_trainable_weights
    ):
        mp_plan = synthesize_mixed_precision_plan(
            ref_traced.program,
            ref_feeds,
            target=target,
            target_energy_tol=target_energy_tol,
            target_force_tol=target_force_tol,
            ref_energy=e_ref,
            ref_force_scale=force_scale,
            calibration_dst_idx=cal.dst_idx,
            calibration_src_idx=cal.src_idx,
            calibration_n_atoms=cal.n_atoms,
        )
        return AutoCompressionReport(
            traced=ref_traced,
            spec=ref_spec,
            compressed=False,
            n_intervals=None,
            spline_step=None,
            table_bytes=0,
            certified_energy_err=0.0,
            certified_force_rmse=0.0,
            certified_force_max=0.0,
            spline_node_count=ref_spline_count,
            precision_plan=mp_plan,
            reason=(
                "Compression bypassed in training mode (or with differentiable weights) "
                "to preserve live parameter gradients dL/dtheta."
            ),
            edge_grad_rmse=0.0,
            edge_grad_max=0.0,
            calibration_n_atoms=cal.n_atoms,
            calibration_n_edges=cal.n_edges,
            calibration_seed=cal.seed,
            calibration_r_range=(cal.r_lo, cal.r_hi),
        )

    best_attempt: (
        tuple[
            float,
            float,
            float,
            float,
            float,
            int,
            float,
            int,
            int,
            TracedMlipProgram,
            MlipModelSpec,
        ]
        | None
    ) = None
    best_rejected: tuple[float, float, float, float, float] | None = None
    best_rejected_score: float = math.inf
    last_reason = "No compressible 1D radial subgraph detected in program."

    for n_int in valid_intervals:
        step = float(rcut) / float(n_int)
        cand_traced, cand_spec = trace_edge_mlip(
            energy_fn,
            rcut=rcut,
            species=species,
            architecture=architecture,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
            edge_dtype=edge_dtype,
            include_src_idx=include_src_idx,
            auto_tabulate_radial_rcut=float(rcut),
            auto_tabulate_spline_step=step,
        )
        spline_nodes = [
            nd for nd in cand_traced.program.live_nodes if nd.op == "cubic_spline_1d"
        ]
        # Compute total spline table footprint from newly introduced spline coeff feeds.
        tab_bytes = 0
        for name, arr in cand_traced.weight_feeds.items():
            if name not in ref_traced.weight_feeds:
                tab_bytes += int(np.asarray(arr).nbytes)
        if len(spline_nodes) <= ref_spline_count or tab_bytes <= 0:
            last_reason = (
                "No pure 1D radial subgraph eligible for cubic_spline_1d tabulation."
            )
            break
        if tab_bytes > int(max_table_bytes):
            last_reason = (
                f"Spline table size {tab_bytes}B at n_intervals={n_int} exceeds "
                f"cache budget {max_table_bytes}B."
            )
            break

        cand_feeds = dict(ref_feeds)
        for k, v in cand_traced.weight_feeds.items():
            cand_feeds[k] = np.asarray(v)
        e_cand, g_cand = _eval_energy_and_grad(cand_traced, cand_feeds)
        e_err = abs(e_cand - e_ref) / float(n_atoms)
        dg = g_cand - g_ref
        eg_rmse = float(np.sqrt(np.mean(dg * dg))) if dg.size else 0.0
        eg_max = float(np.max(np.abs(dg))) if dg.size else 0.0
        df_atom = _assemble_atomic_forces(dg, cal.dst_idx, cal.src_idx, n_atoms)
        f_rmse = float(np.sqrt(np.mean(df_atom * df_atom))) if df_atom.size else 0.0
        f_max = float(np.max(np.abs(df_atom))) if df_atom.size else 0.0

        if not (
            math.isfinite(e_err)
            and math.isfinite(f_rmse)
            and math.isfinite(f_max)
            and math.isfinite(eg_rmse)
            and math.isfinite(eg_max)
        ):
            last_reason = f"Non-finite error encountered at n_intervals={n_int}."
            continue

        if e_err <= target_energy_tol and f_max <= target_force_tol:
            best_attempt = (
                e_err,
                f_rmse,
                f_max,
                eg_rmse,
                eg_max,
                n_int,
                step,
                tab_bytes,
                len(spline_nodes),
                cand_traced,
                cand_spec,
            )
            break

        e_ratio = e_err / target_energy_tol if target_energy_tol > 0.0 else math.inf
        f_ratio = f_max / target_force_tol if target_force_tol > 0.0 else math.inf
        rej_score = max(e_ratio, f_ratio)
        if best_rejected is None or rej_score < best_rejected_score:
            best_rejected = (e_err, f_rmse, f_max, eg_rmse, eg_max)
            best_rejected_score = rej_score
        last_reason = (
            f"n_intervals={n_int} (step={step:.4f}A): |dE|/at={e_err:.2e} "
            f"(tol={target_energy_tol:.2e}), F_atom_max={f_max:.2e} "
            f"(tol={target_force_tol:.2e}), edge_grad_max={eg_max:.2e}."
        )

    if best_attempt is not None:
        (
            e_err,
            f_rmse,
            f_max,
            eg_rmse,
            eg_max,
            n_int,
            step,
            tab_bytes,
            n_spl,
            out_traced,
            out_spec,
        ) = best_attempt
        out_feeds = dict(ref_feeds)
        for k, v in out_traced.weight_feeds.items():
            out_feeds[k] = np.asarray(v)
        mp_plan = synthesize_mixed_precision_plan(
            out_traced.program,
            out_feeds,
            target=target,
            target_energy_tol=target_energy_tol,
            target_force_tol=target_force_tol,
            ref_energy=e_ref,
            ref_force_scale=force_scale,
            calibration_dst_idx=cal.dst_idx,
            calibration_src_idx=cal.src_idx,
            calibration_n_atoms=cal.n_atoms,
        )
        return AutoCompressionReport(
            traced=out_traced,
            spec=out_spec,
            compressed=True,
            n_intervals=n_int,
            spline_step=step,
            table_bytes=tab_bytes,
            certified_energy_err=e_err,
            certified_force_rmse=f_rmse,
            certified_force_max=f_max,
            spline_node_count=n_spl,
            precision_plan=mp_plan,
            reason=(
                f"Calibration-checked auto-compression at n_intervals={n_int} "
                f"(step={step:.4f}A, {tab_bytes / 1024.0:.1f} KB): |dE|/at={e_err:.2e}, "
                f"F_atom_max={f_max:.2e} (RMSE={f_rmse:.2e}), edge_grad_max={eg_max:.2e} "
                f"on {cal_sample_desc}."
            ),
            edge_grad_rmse=eg_rmse,
            edge_grad_max=eg_max,
            calibration_n_atoms=cal.n_atoms,
            calibration_n_edges=cal.n_edges,
            calibration_seed=cal.seed,
            calibration_r_range=(cal.r_lo, cal.r_hi),
        )

    mp_plan = synthesize_mixed_precision_plan(
        ref_traced.program,
        ref_feeds,
        target=target,
        target_energy_tol=target_energy_tol,
        target_force_tol=target_force_tol,
        ref_energy=e_ref,
        ref_force_scale=force_scale,
        calibration_dst_idx=cal.dst_idx,
        calibration_src_idx=cal.src_idx,
        calibration_n_atoms=cal.n_atoms,
    )
    return AutoCompressionReport(
        traced=ref_traced,
        spec=ref_spec,
        compressed=False,
        n_intervals=None,
        spline_step=None,
        table_bytes=0,
        certified_energy_err=0.0,
        certified_force_rmse=0.0,
        certified_force_max=0.0,
        spline_node_count=ref_spline_count,
        precision_plan=mp_plan,
        reason=(
            f"Compression skipped (kept exact uncompressed program): {last_reason} "
            f"[{cal_sample_desc}]"
        ),
        edge_grad_rmse=0.0,
        edge_grad_max=0.0,
        best_rejected_energy_err=best_rejected[0] if best_rejected else None,
        best_rejected_force_rmse=best_rejected[1] if best_rejected else None,
        best_rejected_force_max=best_rejected[2] if best_rejected else None,
        best_rejected_edge_grad_rmse=best_rejected[3] if best_rejected else None,
        best_rejected_edge_grad_max=best_rejected[4] if best_rejected else None,
        calibration_n_atoms=cal.n_atoms,
        calibration_n_edges=cal.n_edges,
        calibration_seed=cal.seed,
        calibration_r_range=(cal.r_lo, cal.r_hi),
    )


__all__ = [
    "AutoCompressionReport",
    "MixedPrecisionPlan",
    "OpPrecisionAssignment",
    "PrecisionTier",
    "auto_compress_edge_mlip",
    "synthesize_mixed_precision_plan",
]
