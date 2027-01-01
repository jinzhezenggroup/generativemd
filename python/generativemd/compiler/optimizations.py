"""DeePMD and MLIP compiler optimizations: radial tabulation, shared force/virial AD,
3D Morton spatial reordering, zero-padding CSR neighbor packing, flash neighbor
attention, conservative mixed-precision policies, and dual-stream short/long fusion.

All TensorIR transformations in this module emit standard dynamic-extent TensorIR
programs that lower directly through the existing CPU/CUDA dynamic emitters
(including ``cuda_dynamic_bss_inline_edge``, ``cuda_dynamic_mlp_fusion``, and
multi-stream ``cuda_dag_schedule``) without introducing new IR primitives.
"""

from __future__ import annotations

import contextlib
import math
import typing
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Node,
    Program,
    TensorSpec,
    add,
    broadcast,
    cast,
    compare,
    constant,
    cubic_spline_1d,
    divide,
    einsum,
    execute,
    exp,
    input_tensor,
    linearize,
    multiply,
    optimize,
    reduce_sum,
    runtime_indexed_max,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    sqrt,
    stop_gradient,
    tanh,
    transpose_program,
    where,
)
from generative_compiler.tensor.control_flow import (
    ScanProgram,
    WhileLoopProgram,
    vjp_scan,
)
from generative_compiler.tensor.native_loop import (
    CompiledResidentWhile,
    compile_resident_while,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# 1. Compile-time Automatic Radial MLP Tabulation (C^1 Cubic Hermite Spline)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TabulatedRadialResult:
    """Result of compiling a smooth 1D radial MLP into a ``cubic_spline_1d`` table."""

    program: Program
    coeffs: np.ndarray
    x_min: float
    x_max: float
    inv_step: float
    max_abs_value_error: float
    max_abs_deriv_error: float
    coeffs_input_name: str


def fit_hermite_cubic_table(
    values: np.ndarray,
    derivs: np.ndarray,
    step: float,
) -> np.ndarray:
    """Build exact C^1 cubic Hermite interval coefficients ``(M, W, 4)``.

    Given samples ``values`` of shape ``(M + 1, W)`` and derivatives ``derivs``
    of shape ``(M + 1, W)`` on a uniform grid with spacing ``step``, returns
    ``coeffs`` of shape ``(M, W, 4)`` storing ``(a0, a1, a2, a3)`` such that
    ``P_m(dt) = a0 + dt * (a1 + dt * (a2 + dt * a3))`` for ``dt in [0, 1]``
    matches both function value and first derivative at interval endpoints.
    """
    y0 = np.asarray(values[:-1], dtype=np.float64)
    y1 = np.asarray(values[1:], dtype=np.float64)
    m0 = np.asarray(derivs[:-1], dtype=np.float64) * float(step)
    m1 = np.asarray(derivs[1:], dtype=np.float64) * float(step)
    a0 = y0
    a1 = m0
    a2 = 3.0 * (y1 - y0) - 2.0 * m0 - m1
    a3 = 2.0 * (y0 - y1) + m0 + m1
    return np.stack([a0, a1, a2, a3], axis=-1)


def tabulate_radial_mlp_program(
    program: Program,
    *,
    radial_input: str,
    target_output: str,
    x_min: float,
    x_max: float,
    n_intervals: int,
    weight_feeds: Mapping[str, typing.Any] | None = None,
    coeffs_input_name: str = "tabulated_radial_coeffs",
    max_value_tol: float | None = None,
    max_deriv_tol: float | None = None,
) -> TabulatedRadialResult:
    """Compile a smooth 1D radial MLP ``Program`` into a C^1 ``cubic_spline_1d`` program.

    Evaluates the original TensorIR radial program and its exact analytical
    first derivative (via :func:`linearize`) across ``n_intervals + 1`` uniform
    grid knots, fits exact C^1 cubic Hermite coefficients ``(M, W, 4)``, verifies
    midpoint value and derivative error against the original MLP, and emits a
    tabulated :class:`Program` ready for ``cubic_spline_1d`` / BSS edge fusion.
    """
    if n_intervals < 1:
        raise ValueError("n_intervals must be >= 1")
    if not (x_max > x_min):
        raise ValueError(f"Require x_max > x_min, got [{x_min}, {x_max}]")

    in_node = next(
        (
            nd
            for nd in program.live_nodes
            if nd.op == "input" and nd.attrs["name"] == radial_input
        ),
        None,
    )
    if in_node is None:
        raise KeyError(f"Radial input {radial_input!r} not found in program")
    out_node = program.outputs[target_output]
    if len(out_node.spec.shape) != len(in_node.spec.shape) + 1:
        raise ValueError(
            "tabulate_radial_mlp_program expects target_output shape (*lead, W) "
            f"for radial_input shape {in_node.spec.shape}, got {out_node.spec.shape}"
        )
    dtype = out_node.spec.dtype
    width = int(out_node.spec.shape[-1])
    batch_len = int(math.prod(in_node.spec.shape)) if in_node.spec.shape else 1

    # Enable differentiation on the radial input for exact analytical knot slopes.
    from generative_compiler.tensor import ad_program as _adp

    diff_in = input_tensor(
        radial_input,
        TensorSpec(
            in_node.spec.indices,
            dtype=in_node.spec.dtype,
            role="parameter",
            differentiable=True,
        ),
    )
    diff_prog = _adp._rebuild(program, {in_node: diff_in})
    jvp = linearize(
        diff_prog,
        (radial_input,),
        outputs=(target_output,),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    d_in_name = f"d_{radial_input}"
    d_out_name = f"d_{target_output}"

    # Sample knots and midpoints in batches matching in_node's static trace shape.
    step = (x_max - x_min) / float(n_intervals)
    inv_step_frac = Fraction(n_intervals, 1) / Fraction(str(x_max - x_min))
    lower_frac = Fraction(str(x_min))

    knots = np.linspace(x_min, x_max, n_intervals + 1, dtype=np.float64)
    mids = x_min + (np.arange(n_intervals, dtype=np.float64) + 0.5) * step
    base_feeds = {k: np.asarray(v) for k, v in (weight_feeds or {}).items()}

    def _eval_batch_1d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_pts = len(pts)
        vals = np.empty((n_pts, width), dtype=np.float64)
        slopes = np.empty((n_pts, width), dtype=np.float64)
        ones_t = np.ones(in_node.spec.shape, dtype=np.dtype(in_node.spec.dtype))
        for start in range(0, n_pts, batch_len):
            end = min(start + batch_len, n_pts)
            chunk = np.empty(batch_len, dtype=np.dtype(in_node.spec.dtype))
            chunk[: end - start] = pts[start:end]
            chunk[end - start :] = pts[end - 1]
            x_arr = chunk.reshape(in_node.spec.shape)
            p_out = execute(program, {**base_feeds, radial_input: x_arr}).outputs[
                target_output
            ]
            j_out = execute(
                jvp.program, {**base_feeds, radial_input: x_arr, d_in_name: ones_t}
            ).outputs[d_out_name]
            vals[start:end] = np.asarray(p_out, dtype=np.float64).reshape(
                batch_len, width
            )[: end - start]
            slopes[start:end] = np.asarray(j_out, dtype=np.float64).reshape(
                batch_len, width
            )[: end - start]
        return vals, slopes

    knot_vals, knot_slopes = _eval_batch_1d(knots)
    coeffs64 = fit_hermite_cubic_table(knot_vals, knot_slopes, step)
    coeffs = np.asarray(coeffs64, dtype=np.dtype(dtype))

    # Measure midpoint error using the actual emitted coefficient precision.
    mid_vals, mid_slopes = _eval_batch_1d(mids)
    coeffs_eval = np.asarray(coeffs, dtype=np.float64)
    dt = 0.5
    spline_mid_v = coeffs_eval[:, :, 0] + dt * (
        coeffs_eval[:, :, 1] + dt * (coeffs_eval[:, :, 2] + dt * coeffs_eval[:, :, 3])
    )
    spline_mid_d = (
        coeffs_eval[:, :, 1]
        + dt * (2.0 * coeffs_eval[:, :, 2] + 3.0 * dt * coeffs_eval[:, :, 3])
    ) / step
    max_val_err = float(np.max(np.abs(spline_mid_v - mid_vals)))
    max_der_err = float(np.max(np.abs(spline_mid_d - mid_slopes)))
    if max_value_tol is not None and max_val_err > max_value_tol:
        raise ValueError(
            f"Tabulated value error {max_val_err:.3e} exceeds tolerance {max_value_tol:.3e}; "
            "increase n_intervals"
        )
    if max_deriv_tol is not None and max_der_err > max_deriv_tol:
        raise ValueError(
            f"Tabulated derivative error {max_der_err:.3e} exceeds tolerance {max_deriv_tol:.3e}; "
            "increase n_intervals"
        )

    # Emit tabulated Program using cubic_spline_1d.
    m_idx = Index("m", IndexSpace("spline_intervals", "matrix", n_intervals))
    w_idx = Index("w", IndexSpace("spline_width", "matrix", width))
    c_idx = Index("c", IndexSpace("spline_poly", "matrix", 4))
    x_new = input_tensor(radial_input, in_node.spec)
    coeffs_in = input_tensor(
        coeffs_input_name,
        TensorSpec((m_idx, w_idx, c_idx), dtype=dtype, role="input"),
    )
    y_tab = cubic_spline_1d(x_new, coeffs_in, lower_frac, inv_step_frac, deriv=0)
    tab_prog = Program({target_output: y_tab})
    return TabulatedRadialResult(
        program=tab_prog,
        coeffs=coeffs,
        x_min=float(x_min),
        x_max=float(x_max),
        inv_step=float(inv_step_frac),
        max_abs_value_error=max_val_err,
        max_abs_deriv_error=max_der_err,
        coeffs_input_name=coeffs_input_name,
    )


# ---------------------------------------------------------------------------
# 2. Single-Pass Shared Force & Virial Backward Program (Half/Full Neighbor List)
# ---------------------------------------------------------------------------


def build_mlip_energy_force_virial_program(
    edge_energy_program: Program,
    *,
    edge_vec_name: str = "dr",
    src_index_name: str = "edge_src",
    dst_index_name: str = "edge_dst",
    energy_output: str = "energy",
    n_atoms_index: Index,
    half_neighbor_list: bool = True,
    virial_dtype: str | None = None,
    include_atom_virial: bool = False,
) -> Program:
    """Fuse energy, atomic forces, and 3x3 virial into a SINGLE backward pass.

    Given an edge-vector energy program ``E(dr)`` where ``dr[e] = R[dst[e]] - R[src[e]]``
    has shape ``(E, 3)``:
    - Computes ``g_e = dE / d(dr_e)`` via one :func:`transpose_program`;
    - Atomic forces: ``F[dst[e]] -= g_e`` and ``F[src[e]] += g_e``;
    - Stress/Virial tensor: ``W_{ab} = -sum_e dr_{e,a} * g_{e,b}`` directly
      from the same ``g_e`` tensor — avoiding a second differentiation w.r.t.
      the cell matrix ``h``.

    By the chain rule, both half and full neighbor lists share prefactor ``1``
    whenever ``E(dr)`` already represents the total potential energy (including
    any ``1/2`` pair-counting factor or per-atom energy sum ``E = sum_i E_i``).
    """
    from generative_compiler.tensor import ad_program as _adp

    dr_node = next(
        (
            nd
            for nd in edge_energy_program.live_nodes
            if nd.op == "input" and nd.attrs["name"] == edge_vec_name
        ),
        None,
    )
    if dr_node is None:
        raise KeyError(f"Edge vector input {edge_vec_name!r} not found")
    if len(dr_node.spec.shape) != 2 or dr_node.spec.shape[1] != 3:
        raise ValueError(f"Expected edge vector shape (E, 3), got {dr_node.spec.shape}")

    e_idx, xyz_idx = dr_node.spec.indices
    dtype = dr_node.spec.dtype
    out_dt = virial_dtype or dtype

    diff_dr = input_tensor(
        edge_vec_name,
        TensorSpec(
            (e_idx, xyz_idx), dtype=dtype, role="parameter", differentiable=True
        ),
    )
    diff_prog = _adp._rebuild(edge_energy_program, {dr_node: diff_dr})
    vjp = transpose_program(
        diff_prog,
        (energy_output,),
        inputs=(edge_vec_name,),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    bar_in_name = next(iter(vjp.input_map))
    g_out_name = next(k for k, v in vjp.output_map.items() if v == edge_vec_name)

    # Replace scalar cotangent input bar_energy with exact constant 1.
    bar_node = next(
        nd
        for nd in vjp.program.live_nodes
        if nd.op == "input" and nd.attrs["name"] == bar_in_name
    )
    one_s = constant(1, TensorSpec(dtype=bar_node.spec.dtype, role="constant"))
    g_prog = _adp._rebuild(vjp.program, {bar_node: one_s})
    g_dr = g_prog.outputs[g_out_name]  # dE / d(dr_e), shape (E, 3)

    # Share the primal energy node with the exact same input graph.
    # By the chain rule, dE/dR and -dE/d(strain) always have prefactor 1 for any
    # E(dr) that represents the total energy (half or full neighbor list).
    _ = half_neighbor_list
    e_node = diff_prog.outputs[energy_output]
    scale = Fraction(1, 1)

    src_in = input_tensor(
        src_index_name, TensorSpec((e_idx,), dtype="int64", role="input")
    )
    dst_in = input_tensor(
        dst_index_name, TensorSpec((e_idx,), dtype="int64", role="input")
    )

    # f_dst = -scale * g_dr, f_src = +scale * g_dr
    zero_e = constant(0, TensorSpec(dtype=dtype, role="constant"))
    zero_eb = broadcast(zero_e, (e_idx, xyz_idx), ())
    f_src = add(zero_eb, g_dr, coefficients=(0, scale))
    f_dst = add(zero_eb, g_dr, coefficients=(0, -scale))
    forces_src = runtime_indexed_scatter_add(
        f_src, ((0, src_in),), (n_atoms_index, xyz_idx)
    )
    forces_dst = runtime_indexed_scatter_add(
        f_dst, ((0, dst_in),), (n_atoms_index, xyz_idx)
    )
    forces = add(forces_src, forces_dst)

    # Virial W_{ab} = -scale * sum_e dr_{e,a} * g_{e,b}
    dr_w = diff_dr if out_dt == dtype else cast(diff_dr, out_dt)
    g_w = g_dr if out_dt == dtype else cast(g_dr, out_dt)
    virial = einsum("ea,eb->ab", dr_w, g_w, coefficient=-scale)

    energy_out = e_node if out_dt == e_node.spec.dtype else cast(e_node, out_dt)
    outputs: dict[str, Node] = {
        "energy": energy_out,
        "forces": forces,
        "virial": virial,
    }
    if include_atom_virial:
        # Per-atom virial W_{i,ab} = sum_{e incident to i} (-0.5 * scale) * dr_{e,a} * g_{e,b}.
        # Guarantees exact conservation: sum_i atom_virial[i] == virial.
        half_w_edge = einsum("ea,eb->eab", dr_w, g_w, coefficient=-scale / 2)
        xyz_b = Index("c2", xyz_idx.space)
        av_src = runtime_indexed_scatter_add(
            half_w_edge, ((0, src_in),), (n_atoms_index, xyz_idx, xyz_b)
        )
        av_dst = runtime_indexed_scatter_add(
            half_w_edge, ((0, dst_in),), (n_atoms_index, xyz_idx, xyz_b)
        )
        outputs["atom_virial"] = add(av_src, av_dst)
    return optimize(Program(outputs))


# ---------------------------------------------------------------------------
# 3. 3D Morton (Z-Order) Spatial Reordering & Zero-Padding CSR Neighbor List
# ---------------------------------------------------------------------------


def _part1by2_u32(n: np.ndarray) -> np.ndarray:
    """Spread 10-bit integers so two zero bits sit between every consecutive bit."""
    x = n.astype(np.uint32) & np.uint32(0x3FF)
    x = (x ^ (x << np.uint32(16))) & np.uint32(0xFF0000FF)
    x = (x ^ (x << np.uint32(8))) & np.uint32(0x0300F00F)
    x = (x ^ (x << np.uint32(4))) & np.uint32(0x030C30C3)
    x = (x ^ (x << np.uint32(2))) & np.uint32(0x09249249)
    return x


def morton_reorder_atoms(
    positions: np.ndarray,
    box: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reorder atoms along a 3D Morton (Z-order) space-filling curve for L2 cache locality.

    Returns ``(perm, inv_perm, sorted_positions)`` such that
    ``sorted_positions = positions[perm]`` and ``sorted_positions[inv_perm] == positions``.
    """
    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"Expected positions of shape (N, 3), got {pos.shape}")
    n = pos.shape[0]
    if n <= 1:
        idx = np.arange(n, dtype=np.int64)
        return idx, idx.copy(), pos.copy()

    if box is not None:
        box_arr = np.asarray(box, dtype=np.float64)
        if box_arr.shape == (3,):
            frac = np.mod(pos / np.where(box_arr > 0, box_arr, 1.0), 1.0)
        elif box_arr.shape == (3, 3):
            frac = np.mod(pos @ np.linalg.inv(box_arr), 1.0)
        else:
            raise ValueError(f"Expected box shape (3,) or (3, 3), got {box_arr.shape}")
    else:
        lo = pos.min(axis=0)
        span = np.maximum(pos.max(axis=0) - lo, 1e-12)
        frac = (pos - lo) / span

    grid = np.clip(np.floor(frac * 1023.0), 0, 1023).astype(np.uint32)
    codes = (
        _part1by2_u32(grid[:, 0])
        | (_part1by2_u32(grid[:, 1]) << np.uint32(1))
        | (_part1by2_u32(grid[:, 2]) << np.uint32(2))
    )
    perm = np.argsort(codes, kind="mergesort").astype(np.int64)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(n, dtype=np.int64)
    return perm, inv_perm, pos[perm]


@dataclass(frozen=True)
class CsrNeighborList:
    """Zero-padding CSR neighbor graph with optional species-pair buckets."""

    edge_src: np.ndarray
    edge_dst: np.ndarray
    edge_vec: np.ndarray
    edge_dist: np.ndarray
    csr_offsets: np.ndarray
    type_buckets: dict[tuple[int, int], np.ndarray] | None = None


def pack_csr_neighbors(
    positions: np.ndarray,
    cutoff: float,
    *,
    box: np.ndarray | None = None,
    types: np.ndarray | None = None,
    half_list: bool = True,
    type_bucketed: bool = False,
) -> CsrNeighborList:
    """Build a zero-padding CSR neighbor list with optional PBC and species-pair buckets.

    Eliminates DeePMD's padded ``(N, nnei_max)`` empty neighbor slots by packing
    only true edges within ``cutoff`` into contiguous CSR segments.
    """
    pos = np.asarray(positions, dtype=np.float64)
    n = pos.shape[0]
    if n == 0:
        return CsrNeighborList(
            edge_src=np.zeros((0,), dtype=np.int64),
            edge_dst=np.zeros((0,), dtype=np.int64),
            edge_vec=np.zeros((0, 3), dtype=np.float64),
            edge_dist=np.zeros((0,), dtype=np.float64),
            csr_offsets=np.zeros((1,), dtype=np.int64),
            type_buckets={} if type_bucketed else None,
        )

    diff = pos[None, :, :] - pos[:, None, :]  # dr[i, j] = r_j - r_i
    if box is not None:
        box_arr = np.asarray(box, dtype=np.float64)
        if box_arr.shape == (3,):
            diff -= np.round(diff / box_arr[None, None, :]) * box_arr[None, None, :]
        elif box_arr.shape == (3, 3):
            inv_h = np.linalg.inv(box_arr)
            frac = diff @ inv_h
            diff = (frac - np.round(frac)) @ box_arr
        else:
            raise ValueError(f"Expected box shape (3,) or (3, 3), got {box_arr.shape}")

    dist2 = np.sum(diff * diff, axis=-1)
    rc2 = float(cutoff) * float(cutoff)
    if half_list:
        i_idx, j_idx = np.where(np.triu(dist2 < rc2, k=1))
    else:
        mask = dist2 < rc2
        np.fill_diagonal(mask, False)
        i_idx, j_idx = np.where(mask)

    # Sort by source atom so edges form contiguous CSR segments per atom.
    order = np.lexsort((j_idx, i_idx))
    src = i_idx[order].astype(np.int64)
    dst = j_idx[order].astype(np.int64)
    vec = diff[src, dst]
    dist = np.sqrt(np.maximum(dist2[src, dst], 0.0))

    counts = np.bincount(src, minlength=n)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])

    buckets: dict[tuple[int, int], np.ndarray] | None = None
    if type_bucketed:
        if types is None:
            raise ValueError("type_bucketed=True requires atom `types` array")
        t_arr = np.asarray(types, dtype=np.int64)
        buckets = {}
        t_src = t_arr[src]
        t_dst = t_arr[dst]
        uniq = sorted(set(t_arr.tolist()))
        for ti in uniq:
            for tj in uniq:
                edge_ids = np.nonzero((t_src == ti) & (t_dst == tj))[0].astype(np.int64)
                if edge_ids.size > 0:
                    buckets[(ti, tj)] = edge_ids

    return CsrNeighborList(
        edge_src=src,
        edge_dst=dst,
        edge_vec=vec,
        edge_dist=dist,
        csr_offsets=offsets,
        type_buckets=buckets,
    )


# ---------------------------------------------------------------------------
# 4. Flash-Style Online-Softmax Neighbor Attention (O(E) Memory, Zero Padding)
# ---------------------------------------------------------------------------


def build_flash_neighbor_attention_program(
    *,
    n_atoms: int,
    n_edges: int,
    n_heads: int,
    head_dim: int,
    dtype: str = "float32",
) -> Program:
    """Build an O(E)-memory online-softmax CSR neighbor attention TensorIR Program.

    Computes multi-head neighbor attention (DPA-1 / DPA-2 / Equiformer):
        ``scores[e, h] = (q[src[e], h] · k[e, h]) / sqrt(head_dim)``
        ``alpha[e, h]  = softmax_{e in N(i)}(scores[e, h])``
        ``out[i, h, d] = sum_{e in N(i)} alpha[e, h] * v[e, h, d]``

    Uses ``runtime_indexed_max`` + ``runtime_segment_broadcast`` +
    ``runtime_segment_sum`` over contiguous CSR neighbor segments, never
    materializing padded ``(N, H, nnei, nnei)`` tensors. Fully differentiable
    via :func:`transpose_program` / :func:`linearize` and directly compilable
    for dynamic ``(N, E)`` on CPU and CUDA.
    """
    n_idx = Index("n", IndexSpace("atoms", "atom", n_atoms))
    e_idx = Index("e", IndexSpace("edges", "pair", n_edges))
    h_idx = Index("h", IndexSpace("heads", "matrix", n_heads))
    d_idx = Index("d", IndexSpace("dim", "matrix", head_dim))

    q_edge = input_tensor(
        "q_edge",
        TensorSpec(
            (e_idx, h_idx, d_idx), dtype=dtype, role="parameter", differentiable=True
        ),
    )
    k_edge = input_tensor(
        "k_edge",
        TensorSpec(
            (e_idx, h_idx, d_idx), dtype=dtype, role="parameter", differentiable=True
        ),
    )
    v_edge = input_tensor(
        "v_edge",
        TensorSpec(
            (e_idx, h_idx, d_idx), dtype=dtype, role="parameter", differentiable=True
        ),
    )
    edge_src = input_tensor(
        "edge_src", TensorSpec((e_idx,), dtype="int64", role="input")
    )

    inv_sqrt_d = Fraction(1.0 / math.sqrt(float(head_dim))).limit_denominator(10**9)
    scores = einsum("ehd,ehd->eh", q_edge, k_edge, coefficient=inv_sqrt_d)

    # Numerically stable segment-wise max subtraction (online-softmax invariant).
    # Softmax is shift-invariant (d softmax(x - c) / dc == 0), so detaching
    # max_on_edge is mathematically exact and keeps both JVP and VJP clean.
    neg_big = constant(-1000000, TensorSpec(dtype=dtype, role="constant"))
    init_max = broadcast(neg_big, (n_idx, h_idx), ())
    max_per_atom = runtime_indexed_max(init_max, scores, ((0, edge_src),))
    max_on_edge = stop_gradient(
        runtime_indexed_select(max_per_atom, ((0, edge_src),), e_idx)
    )

    shifted = add(scores, max_on_edge, coefficients=(1, -1))
    weights = exp(shifted)  # (E, H)
    denom_atom = runtime_indexed_scatter_add(weights, ((0, edge_src),), (n_idx, h_idx))
    eps_c = constant(Fraction(1, 10**12), TensorSpec(dtype=dtype, role="constant"))
    safe_denom = add(denom_atom, broadcast(eps_c, (n_idx, h_idx), ()))

    weighted_v = multiply(broadcast(weights, (e_idx, h_idx, d_idx), (0, 1)), v_edge)
    num_atom = runtime_indexed_scatter_add(
        weighted_v, ((0, edge_src),), (n_idx, h_idx, d_idx)
    )
    out = divide(num_atom, broadcast(safe_denom, (n_idx, h_idx, d_idx), (0, 1)))
    return optimize(Program({"out": out}))


# ---------------------------------------------------------------------------
# 5. Conservative Mixed-Precision Policy & Dual-Stream Short/Long Overlap
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConservativeAmpPlan:
    """Conservative mixed-precision execution settings preserving NVE energy stability."""

    program: Program
    gemm_precision: str
    weight_storage_dtype: str
    energy_dtype: str
    force_dtype: str


def apply_conservative_amp_policy(
    program: Program,
    *,
    compute_precision: typing.Literal["fp8", "fp16", "bf16", "tf32", "fp32"] = "tf32",
    weight_storage_dtype: typing.Literal["float16", "float32"] = "float32",
    energy_outputs: typing.Sequence[str] = ("energy", "virial"),
    force_outputs: typing.Sequence[str] = ("forces",),
) -> ConservativeAmpPlan:
    """Wrap an MLIP program with conservative mixed-precision output casts and GEMM policy.

    Promotes energy and virial outputs to ``float64`` (preventing NVE drift) while
    allowing hidden GEMMs/MLPs to execute in ``fp16`` or ``tf32`` on Tensor Cores.
    """
    new_outs: dict[str, Node] = {}
    for name, node in program.outputs.items():
        if name in energy_outputs and node.spec.dtype != "float64":
            new_outs[name] = cast(node, "float64")
        elif name in force_outputs and node.spec.dtype not in ("float32", "float64"):
            new_outs[name] = cast(node, "float32")
        else:
            new_outs[name] = node
    energy_dt = next(
        (new_outs[nm].spec.dtype for nm in energy_outputs if nm in new_outs),
        "float64",
    )
    force_dt = next(
        (new_outs[nm].spec.dtype for nm in force_outputs if nm in new_outs),
        "float32",
    )
    return ConservativeAmpPlan(
        program=Program(new_outs, program.definitions),
        gemm_precision=compute_precision,
        weight_storage_dtype=weight_storage_dtype,
        energy_dtype=energy_dt,
        force_dtype=force_dt,
    )


def build_dual_stream_short_long_program(
    short_range: Program,
    long_range: Program,
    *,
    energy_output: str = "energy",
    forces_output: str = "forces",
) -> Program:
    """Fuse independent short-range MLIP and long-range electrostatic Programs into one DAG.

    Because the two branches share inputs only and have no inter-branch data
    dependencies until the final summation, ``cuda_dag_schedule`` automatically
    schedules short-range Tensor Core work and long-range PME/electrostatic work
    onto concurrent CUDA streams.
    """
    e_short = short_range.outputs[energy_output]
    e_long = long_range.outputs[energy_output]
    if e_short.spec.dtype != e_long.spec.dtype:
        target_e = (
            "float64"
            if "float64" in (e_short.spec.dtype, e_long.spec.dtype)
            else e_short.spec.dtype
        )
        e_short = e_short if e_short.spec.dtype == target_e else cast(e_short, target_e)
        e_long = e_long if e_long.spec.dtype == target_e else cast(e_long, target_e)
    total_e = add(e_short, e_long)

    outputs: dict[str, Node] = {
        energy_output: total_e,
        f"{energy_output}_short": e_short,
        f"{energy_output}_long": e_long,
    }
    if forces_output in short_range.outputs and forces_output in long_range.outputs:
        f_short = short_range.outputs[forces_output]
        f_long = long_range.outputs[forces_output]
        if f_short.spec.dtype != f_long.spec.dtype:
            target_f = (
                "float64"
                if "float64" in (f_short.spec.dtype, f_long.spec.dtype)
                else f_short.spec.dtype
            )
            f_short = (
                f_short if f_short.spec.dtype == target_f else cast(f_short, target_f)
            )
            f_long = f_long if f_long.spec.dtype == target_f else cast(f_long, target_f)
        outputs[forces_output] = add(f_short, f_long)
    return Program(outputs)


# ---------------------------------------------------------------------------
# 6. Cross-Layer Shared Edge-Geometry Builder (Multi-Hop DPA-4 / Repformer)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SharedEdgeGeometry:
    """Shared per-edge radial/angular geometry SSA nodes reused across all hops.

    Computing ``(r, u_xyz, env(r))`` once from ``edge_vec`` and sharing those
    TensorIR nodes across every message-passing hop eliminates ``(L - 1)``
    redundant ``sqrt`` / division / cutoff-envelope subgraphs in both forward
    and Reverse-AD backward passes.
    """

    edge_vec: Node
    r: Node
    u_xyz: Node
    env: Node
    r_cut: float
    r_smth: float
    edge_src: Node | None = None
    edge_dst: Node | None = None


def _frac(value: float | Fraction) -> Fraction:
    if isinstance(value, Fraction):
        return value
    return Fraction(str(float(value))).limit_denominator(10**12)


def _arr_index(name: str, size: int) -> Index:
    """Create a generic positional Index compatible with ``where`` / ``compare``."""
    return Index(name, IndexSpace(f"_array_extent_{size}", "matrix", size))


def build_edge_geometry_nodes(
    edge_vec: Node,
    *,
    r_cut: float,
    r_smth: float | None = None,
    eps: float = 1e-12,
    edge_src: Node | None = None,
    edge_dst: Node | None = None,
) -> SharedEdgeGeometry:
    """Build shared ``(r, u_xyz, env(r))`` TensorIR nodes from ``edge_vec`` ``(E, 3)``.

    Uses the standard smooth C^2 quintic switching envelope:
        ``u = clip((r - r_smth) / (r_cut - r_smth), 0, 1)``
        ``env(r) = 1 - u^3 * (10 - 15*u + 6*u^2)``
    which equals ``1`` for ``r <= r_smth`` and smoothly vanishes with continuous
    first and second derivatives at ``r >= r_cut``.
    """
    if len(edge_vec.spec.shape) != 2 or edge_vec.spec.shape[1] != 3:
        raise ValueError(f"Expected edge_vec shape (E, 3), got {edge_vec.spec.shape}")
    r_cut_f = float(r_cut)
    r_smth_f = 0.5 * r_cut_f if r_smth is None else float(r_smth)
    if not (0.0 <= r_smth_f < r_cut_f):
        raise ValueError(
            f"Require 0 <= r_smth < r_cut, got r_smth={r_smth_f}, r_cut={r_cut_f}"
        )

    e_idx, xyz_idx = edge_vec.spec.indices
    dtype = edge_vec.spec.dtype

    # r = sqrt(||dr||^2 + eps), u_xyz = dr / r
    r2 = reduce_sum(multiply(edge_vec, edge_vec), (1,))
    eps_b = broadcast(
        constant(_frac(eps), TensorSpec(dtype=dtype, role="constant")), (e_idx,), ()
    )
    r = sqrt(add(r2, eps_b))
    u_xyz = divide(edge_vec, broadcast(r, (e_idx, xyz_idx), (0,)))

    # Smooth C^2 quintic switching envelope env(r) in [0, 1].
    inv_span = _frac(1.0 / (r_cut_f - r_smth_f))
    zero_e = broadcast(
        constant(0, TensorSpec(dtype=dtype, role="constant")), (e_idx,), ()
    )
    one_e = broadcast(
        constant(1, TensorSpec(dtype=dtype, role="constant")), (e_idx,), ()
    )
    r_smth_e = broadcast(
        constant(_frac(r_smth_f), TensorSpec(dtype=dtype, role="constant")),
        (e_idx,),
        (),
    )
    s_raw = add(
        zero_e,
        add(r, r_smth_e, coefficients=(1, -1)),
        coefficients=(0, inv_span),
    )
    s = where(
        compare("less", s_raw, zero_e),
        zero_e,
        where(compare("greater", s_raw, one_e), one_e, s_raw),
    )
    s2 = multiply(s, s)
    s3 = multiply(s2, s)
    ten_e = broadcast(
        constant(10, TensorSpec(dtype=dtype, role="constant")), (e_idx,), ()
    )
    poly = add(add(ten_e, s, coefficients=(1, -15)), s2, coefficients=(1, 6))
    env = add(one_e, multiply(s3, poly), coefficients=(1, -1))

    return SharedEdgeGeometry(
        edge_vec=edge_vec,
        r=r,
        u_xyz=u_xyz,
        env=env,
        r_cut=r_cut_f,
        r_smth=r_smth_f,
        edge_src=edge_src,
        edge_dst=edge_dst,
    )


def build_shared_edge_geometry_program(
    layer_builders: Sequence[Callable[[Node, SharedEdgeGeometry, int], Node]],
    *,
    n_atoms: int,
    n_edges: int,
    node_dim: int,
    r_cut: float,
    r_smth: float | None = None,
    eps: float = 1e-12,
    dtype: str = "float32",
    edge_vec_name: str = "edge_vec",
    node_init_name: str = "h0",
    src_index_name: str = "edge_src",
    dst_index_name: str = "edge_dst",
    readout_builder: Callable[[Node, SharedEdgeGeometry], Node | Mapping[str, Node]]
    | None = None,
    include_geometry_outputs: bool = False,
) -> Program:
    """Build a multi-hop message-passing Program reusing ``(r, u_xyz, env(r))`` once.

    Each callable in ``layer_builders`` receives ``(h_node, geom, layer_idx)``
    where ``geom`` holds the single shared ``(r, u_xyz, env)`` SSA nodes. Because
    geometry is built once outside the layer loop, the compiled TensorIR DAG
    contains only one ``sqrt`` and one cutoff-envelope computation across all hops.
    """
    if not layer_builders:
        raise ValueError("layer_builders must contain at least one layer")

    n_idx = _arr_index("n", n_atoms)
    e_idx = _arr_index("e", n_edges)
    d_idx = _arr_index("d", node_dim)
    xyz_idx = _arr_index("c", 3)

    edge_vec = input_tensor(
        edge_vec_name,
        TensorSpec(
            (e_idx, xyz_idx), dtype=dtype, role="parameter", differentiable=True
        ),
    )
    h = input_tensor(
        node_init_name,
        TensorSpec((n_idx, d_idx), dtype=dtype, role="parameter", differentiable=True),
    )
    edge_src = input_tensor(
        src_index_name, TensorSpec((e_idx,), dtype="int64", role="input")
    )
    edge_dst = input_tensor(
        dst_index_name, TensorSpec((e_idx,), dtype="int64", role="input")
    )

    geom = build_edge_geometry_nodes(
        edge_vec,
        r_cut=r_cut,
        r_smth=r_smth,
        eps=eps,
        edge_src=edge_src,
        edge_dst=edge_dst,
    )

    for layer_idx, builder in enumerate(layer_builders):
        h = builder(h, geom, layer_idx)

    outputs: dict[str, Node] = {"h_final": h}
    if readout_builder is not None:
        ro = readout_builder(h, geom)
        if isinstance(ro, Node):
            outputs["energy"] = ro
        else:
            outputs.update(ro)
    if include_geometry_outputs:
        outputs["r"] = geom.r
        outputs["u_xyz"] = geom.u_xyz
        outputs["env"] = geom.env
    return optimize(Program(outputs))


# ---------------------------------------------------------------------------
# 7. Edge Activation Rematerialization (Checkpointed Multi-Hop Reverse AD)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RematerializedMultihopGradResult:
    """Result and saved-activation footprint report for rematerialized multi-hop VJP."""

    energy: float
    h_final: np.ndarray
    grad_h0: np.ndarray
    grad_edge_vec: np.ndarray
    grad_layer_weights: dict[str, np.ndarray]
    grad_w_out: np.ndarray
    checkpoints_stored: int
    recomputed_steps: int
    saved_node_bytes: int
    naive_edge_activation_bytes: int
    memory_reduction_ratio: float


@dataclass(frozen=True)
class RematerializedMultihopProgram:
    """Multi-hop DPA-4/Repformer program checkpointing only ``(N, D)`` node states.

    Precomputes shared edge geometry ``(r, u_xyz, env)`` once, executes ``L``
    message-passing hops via :class:`ScanProgram` storing only ``(N, D)`` node
    checkpoints, and rematerializes ``(E, C)`` edge messages one hop at a time
    inside Reverse-AD (:func:`vjp_scan`).
    """

    geometry_program: Program
    scan: ScanProgram
    readout_program: Program
    n_layers: int
    n_atoms: int
    n_edges: int
    node_dim: int
    edge_channels: int
    r_cut: float
    r_smth: float
    eps: float
    dtype: str

    def to_unrolled_program(self) -> Program:
        """Build the mathematically equivalent naive unrolled ``L``-layer Program.

        Useful as an uncheckpointed reference baseline for verifying exact
        forward/gradient parity and comparing saved activation footprints.
        """
        n_idx = _arr_index("n", self.n_atoms)
        e_idx = _arr_index("e", self.n_edges)
        d_idx = _arr_index("d", self.node_dim)
        c_idx = _arr_index("ch", self.edge_channels)
        xyz_idx = _arr_index("c", 3)

        edge_vec = input_tensor(
            "edge_vec",
            TensorSpec(
                (e_idx, xyz_idx),
                dtype=self.dtype,
                role="parameter",
                differentiable=True,
            ),
        )
        h = input_tensor(
            "h0",
            TensorSpec(
                (n_idx, d_idx), dtype=self.dtype, role="parameter", differentiable=True
            ),
        )
        edge_src = input_tensor(
            "edge_src", TensorSpec((e_idx,), dtype="int64", role="input")
        )
        edge_dst = input_tensor(
            "edge_dst", TensorSpec((e_idx,), dtype="int64", role="input")
        )
        geom = build_edge_geometry_nodes(
            edge_vec,
            r_cut=self.r_cut,
            r_smth=self.r_smth,
            eps=self.eps,
            edge_src=edge_src,
            edge_dst=edge_dst,
        )

        for l_idx in range(self.n_layers):
            w_msg = input_tensor(
                f"w_msg_{l_idx}",
                TensorSpec(
                    (d_idx, c_idx),
                    dtype=self.dtype,
                    role="parameter",
                    differentiable=True,
                ),
            )
            w_dir = input_tensor(
                f"w_dir_{l_idx}",
                TensorSpec(
                    (xyz_idx, c_idx),
                    dtype=self.dtype,
                    role="parameter",
                    differentiable=True,
                ),
            )
            w_rad = input_tensor(
                f"w_rad_{l_idx}",
                TensorSpec(
                    (c_idx,), dtype=self.dtype, role="parameter", differentiable=True
                ),
            )
            w_upd = input_tensor(
                f"w_upd_{l_idx}",
                TensorSpec(
                    (c_idx, d_idx),
                    dtype=self.dtype,
                    role="parameter",
                    differentiable=True,
                ),
            )
            h = _multihop_edge_message_layer(
                h,
                geom.r,
                geom.u_xyz,
                geom.env,
                edge_src,
                edge_dst,
                w_msg,
                w_dir,
                w_rad,
                w_upd,
            )

        w_out = input_tensor(
            "w_out",
            TensorSpec(
                (d_idx,), dtype=self.dtype, role="parameter", differentiable=True
            ),
        )
        e_atom = einsum("nd,d->n", h, w_out)
        energy = reduce_sum(e_atom, (0,))
        return optimize(Program({"energy": energy, "h_final": h}))

    def value_and_grad(
        self,
        *,
        h0: np.ndarray,
        edge_vec: np.ndarray,
        edge_src: np.ndarray,
        edge_dst: np.ndarray,
        w_msg: np.ndarray,
        w_dir: np.ndarray,
        w_rad: np.ndarray,
        w_upd: np.ndarray,
        w_out: np.ndarray,
        checkpoint_every: int | None = 1,
        backend: typing.Literal["interpreter", "cpu", "cuda"] = "interpreter",
        target: str = "sm_120",
        cache_dir: str | None = None,
    ) -> RematerializedMultihopGradResult:
        """Evaluate energy and exact gradients while checkpointing only ``(N, D)`` node states.

        Setting ``checkpoint_every=1`` checkpoints node state ``(N, D)`` at every
        hop while discarding all ``(E, C)`` edge activations (rematerializing one
        hop's ``(E, C)`` messages at a time during backward); setting
        ``checkpoint_every=None`` uses O(sqrt(L)) node checkpoints too.
        """
        np_dt = np.dtype(self.dtype)
        h0_a = np.asarray(h0, dtype=np_dt)
        ev_a = np.asarray(edge_vec, dtype=np_dt)
        src_a = np.asarray(edge_src, dtype=np.int64)
        dst_a = np.asarray(edge_dst, dtype=np.int64)
        w_out_a = np.asarray(w_out, dtype=np_dt)
        xs_feeds = {
            "w_msg": np.asarray(w_msg, dtype=np_dt),
            "w_dir": np.asarray(w_dir, dtype=np_dt),
            "w_rad": np.asarray(w_rad, dtype=np_dt),
            "w_upd": np.asarray(w_upd, dtype=np_dt),
        }

        # 1. Shared edge geometry forward (computed once across all L hops).
        geom_out = execute(self.geometry_program, {"edge_vec": ev_a}).outputs
        scan_params = {
            "r": geom_out["r"],
            "u_xyz": geom_out["u_xyz"],
            "env": geom_out["env"],
            "edge_src": src_a,
            "edge_dst": dst_a,
        }

        # 2. Forward-only readout seed: run scan to get h_final, then differentiate readout.
        #    We compute readout VJP on the exact h_final and chain back through vjp_scan.
        from generative_compiler.tensor.control_flow import execute_scan

        fwd_scan = execute_scan(
            self.scan,
            {"h": h0_a},
            xs=xs_feeds,
            params=scan_params,
            length=self.n_layers,
        )
        h_final = fwd_scan.final_carry["h"]
        ro_out = execute(self.readout_program, {"h": h_final, "w_out": w_out_a}).outputs
        energy = float(ro_out["energy"])

        ro_vjp = transpose_program(
            self.readout_program,
            ("energy",),
            inputs=("h", "w_out"),
            allow_external_mask_where=True,
            allow_comparison_where=True,
        )
        ro_seed = next(iter(ro_vjp.input_map))
        ro_grads = execute(
            ro_vjp.program,
            {
                "h": h_final,
                "w_out": w_out_a,
                ro_seed: np.array(1.0, dtype=np_dt),
            },
        ).outputs
        ro_grad_map = {orig: gname for gname, orig in ro_vjp.output_map.items()}
        bar_h_final = np.asarray(ro_grads[ro_grad_map["h"]], dtype=np_dt)
        grad_w_out = np.asarray(ro_grads[ro_grad_map["w_out"]], dtype=np_dt)

        # 3. Checkpointed multi-hop reverse pass: stores ONLY (N, D) node checkpoints
        #    and rematerializes (E, C) edge activations one layer at a time!
        scan_vjp = vjp_scan(
            self.scan,
            {"h": h0_a},
            cotangents_final_carry={"h": bar_h_final},
            xs=xs_feeds,
            params=scan_params,
            length=self.n_layers,
            checkpoint_every=checkpoint_every,
            backend=backend,
            target=target,
            cache_dir=cache_dir,
        )

        # 4. Chain shared geometry cotangents (bar_r, bar_u_xyz, bar_env) -> grad_edge_vec.
        geom_vjp = transpose_program(
            self.geometry_program,
            ("r", "u_xyz", "env"),
            inputs=("edge_vec",),
            allow_external_mask_where=True,
            allow_comparison_where=True,
        )
        geom_seed_for = {orig: seed for seed, orig in geom_vjp.input_map.items()}
        geom_grad_name = next(
            g for g, orig in geom_vjp.output_map.items() if orig == "edge_vec"
        )
        geom_vjp_feeds: dict[str, np.ndarray] = {"edge_vec": ev_a}
        for g_key in ("r", "u_xyz", "env"):
            if g_key in geom_seed_for:
                geom_vjp_feeds[geom_seed_for[g_key]] = np.asarray(
                    scan_vjp.grad_params.get(g_key, np.zeros_like(geom_out[g_key])),
                    dtype=np_dt,
                )
        grad_edge_vec = np.asarray(
            execute(geom_vjp.program, geom_vjp_feeds).outputs[geom_grad_name],
            dtype=np_dt,
        )

        itemsize = int(np_dt.itemsize)
        saved_node_bytes = (
            int(scan_vjp.checkpoints_stored) * self.n_atoms * self.node_dim * itemsize
        )
        # Naive uncheckpointed reverse AD retains (E, C) pre-activation + post-activation
        # edge tensors across all L hops simultaneously.
        naive_edge_bytes = (
            2 * self.n_layers * self.n_edges * self.edge_channels * itemsize
        )
        ratio = float(naive_edge_bytes) / float(max(saved_node_bytes, 1))
        return RematerializedMultihopGradResult(
            energy=energy,
            h_final=h_final,
            grad_h0=scan_vjp.grad_init_carry["h"],
            grad_edge_vec=grad_edge_vec,
            grad_layer_weights=dict(scan_vjp.grad_xs),
            grad_w_out=grad_w_out,
            checkpoints_stored=int(scan_vjp.checkpoints_stored),
            recomputed_steps=int(scan_vjp.recomputed_steps),
            saved_node_bytes=saved_node_bytes,
            naive_edge_activation_bytes=naive_edge_bytes,
            memory_reduction_ratio=ratio,
        )


def _multihop_edge_message_layer(
    h: Node,
    r: Node,
    u_xyz: Node,
    env: Node,
    edge_src: Node,
    edge_dst: Node,
    w_msg: Node,
    w_dir: Node,
    w_rad: Node,
    w_upd: Node,
) -> Node:
    """Single DPA-4/Repformer-style residual edge-message-passing hop."""
    n_idx, d_idx = h.spec.indices
    e_idx = r.spec.indices[0]
    c_idx = w_msg.spec.indices[1]

    h_src = runtime_indexed_select(h, ((0, edge_src),), e_idx)
    h_dst = runtime_indexed_select(h, ((0, edge_dst),), e_idx)
    h_pair = add(h_src, h_dst)

    # Combine node-pair projection + angular direction + radial modulation -> (E, C).
    msg_node = einsum("ed,dc->ec", h_pair, w_msg)
    msg_dir = einsum("ea,ac->ec", u_xyz, w_dir)
    msg_rad = multiply(
        broadcast(r, (e_idx, c_idx), (0,)),
        broadcast(w_rad, (e_idx, c_idx), (1,)),
    )
    pre_act = add(add(msg_node, msg_dir), msg_rad)
    edge_msg = multiply(broadcast(env, (e_idx, c_idx), (0,)), tanh(pre_act))

    # Project (E, C) -> (E, D) and scatter-add into destination atoms with residual skip.
    msg_d = einsum("ec,cd->ed", edge_msg, w_upd)
    agg = runtime_indexed_scatter_add(msg_d, ((0, edge_dst),), (n_idx, d_idx))
    return add(h, agg)


def build_rematerialized_multihop_program(
    *,
    n_layers: int,
    n_atoms: int,
    n_edges: int,
    node_dim: int,
    edge_channels: int,
    r_cut: float,
    r_smth: float | None = None,
    eps: float = 1e-12,
    dtype: str = "float64",
) -> RematerializedMultihopProgram:
    """Build a multi-hop message-passing MLIP that checkpoints only ``(N, D)`` node states.

    Combines cross-layer shared edge geometry ``(r, u_xyz, env)`` (computed once)
    with a :class:`ScanProgram` over hops so Reverse-AD (:func:`vjp_scan`) saves
    only node checkpoints ``(N, D)`` while rematerializing ``(E, C)`` edge
    activations one hop at a time during the backward sweep.
    """
    if n_layers < 1:
        raise ValueError("n_layers must be >= 1")
    r_cut_f = float(r_cut)
    r_smth_f = 0.5 * r_cut_f if r_smth is None else float(r_smth)

    n_idx = _arr_index("n", n_atoms)
    e_idx = _arr_index("e", n_edges)
    d_idx = _arr_index("d", node_dim)
    c_idx = _arr_index("ch", edge_channels)
    xyz_idx = _arr_index("c", 3)

    # 1. Shared edge geometry program (executed once for all L hops).
    ev_in = input_tensor(
        "edge_vec",
        TensorSpec(
            (e_idx, xyz_idx), dtype=dtype, role="parameter", differentiable=True
        ),
    )
    geom = build_edge_geometry_nodes(ev_in, r_cut=r_cut_f, r_smth=r_smth_f, eps=eps)
    geometry_program = optimize(
        Program({"r": geom.r, "u_xyz": geom.u_xyz, "env": geom.env})
    )

    # 2. Single-hop scan body: carry is ONLY h (N, D); per-layer weights are xs;
    #    shared (r, u_xyz, env, edge_src, edge_dst) are invariant params.
    h_in = input_tensor(
        "h",
        TensorSpec((n_idx, d_idx), dtype=dtype, role="parameter", differentiable=True),
    )
    r_in = input_tensor(
        "r", TensorSpec((e_idx,), dtype=dtype, role="parameter", differentiable=True)
    )
    u_in = input_tensor(
        "u_xyz",
        TensorSpec(
            (e_idx, xyz_idx), dtype=dtype, role="parameter", differentiable=True
        ),
    )
    env_in = input_tensor(
        "env", TensorSpec((e_idx,), dtype=dtype, role="parameter", differentiable=True)
    )
    src_in = input_tensor("edge_src", TensorSpec((e_idx,), dtype="int64", role="input"))
    dst_in = input_tensor("edge_dst", TensorSpec((e_idx,), dtype="int64", role="input"))
    w_msg_in = input_tensor(
        "w_msg",
        TensorSpec((d_idx, c_idx), dtype=dtype, role="parameter", differentiable=True),
    )
    w_dir_in = input_tensor(
        "w_dir",
        TensorSpec(
            (xyz_idx, c_idx), dtype=dtype, role="parameter", differentiable=True
        ),
    )
    w_rad_in = input_tensor(
        "w_rad",
        TensorSpec((c_idx,), dtype=dtype, role="parameter", differentiable=True),
    )
    w_upd_in = input_tensor(
        "w_upd",
        TensorSpec((c_idx, d_idx), dtype=dtype, role="parameter", differentiable=True),
    )
    h_next = _multihop_edge_message_layer(
        h_in, r_in, u_in, env_in, src_in, dst_in, w_msg_in, w_dir_in, w_rad_in, w_upd_in
    )
    scan = ScanProgram(
        body=optimize(Program({"h_next": h_next})),
        carry_inputs=("h",),
        carry_outputs=("h_next",),
        xs_inputs=("w_msg", "w_dir", "w_rad", "w_upd"),
        ys_outputs=(),
        param_inputs=("r", "u_xyz", "env", "edge_src", "edge_dst"),
    )

    # 3. Linear node readout head: energy = sum_i h_final[i] · w_out.
    h_ro = input_tensor(
        "h",
        TensorSpec((n_idx, d_idx), dtype=dtype, role="parameter", differentiable=True),
    )
    w_out_ro = input_tensor(
        "w_out",
        TensorSpec((d_idx,), dtype=dtype, role="parameter", differentiable=True),
    )
    readout_program = optimize(
        Program({"energy": reduce_sum(einsum("nd,d->n", h_ro, w_out_ro), (0,))})
    )

    return RematerializedMultihopProgram(
        geometry_program=geometry_program,
        scan=scan,
        readout_program=readout_program,
        n_layers=n_layers,
        n_atoms=n_atoms,
        n_edges=n_edges,
        node_dim=node_dim,
        edge_channels=edge_channels,
        r_cut=r_cut_f,
        r_smth=r_smth_f,
        eps=eps,
        dtype=dtype,
    )


# ---------------------------------------------------------------------------
# 8. Multi-Step ago > 0 Resident MD + MLIP CUDA Conditional WHILE Graph Helper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResidentMlipMdBurstResult:
    """Result of one device-resident ``ago > 0`` multi-step MD + MLIP burst."""

    r: np.ndarray
    v: np.ndarray
    f: np.ndarray
    steps: int
    skin_exceeded: bool
    used_conditional_graph: bool


@dataclass(frozen=True)
class ResidentMlipMdTrajectoryResult:
    """Summary of an NVE MD trajectory driven by multi-step CUDA Conditional Graphs."""

    r: np.ndarray
    v: np.ndarray
    f: np.ndarray
    total_steps: int
    n_rebuilds: int
    burst_steps: tuple[int, ...]
    used_conditional_graph: bool
    initial_total_energy: float
    final_total_energy: float


def build_resident_mlip_md_while_loop(
    edge_energy_program: Program,
    *,
    n_atoms: int,
    max_edges: int,
    dt: float | Fraction,
    max_steps: int = 32,
    edge_vec_name: str = "dr",
    energy_output: str = "energy",
    half_neighbor_list: bool = True,
    use_edge_shift: bool = True,
    use_edge_mask: bool = True,
    extra_param_names: Sequence[str] = (),
    dtype: str = "float64",
) -> tuple[WhileLoopProgram, Program]:
    """Fuse an edge-graph MLIP force evaluator into a resident Verlet+skin ``WhileLoopProgram``.

    Multiple ``ago > 0`` MD steps run completely device-resident inside a single
    CUDA 12.4 Conditional ``WHILE`` Graph reusing the fixed neighbor list
    ``(edge_src, edge_dst, edge_shift, edge_mask)`` until any atom's displacement
    from ``r_ref`` exceeds ``skin / 2`` (triggering an ``ago == 0`` rebuild) or
    ``max_steps`` is reached.

    Returns ``(while_loop, energy_force_program)`` where ``energy_force_program``
    evaluates ``(energy, forces)`` directly from ``(r, edge_src, edge_dst, ...)``
    for initial step-0 forces and energy diagnostics.
    """
    from generative_compiler.tensor import ad_program as _adp

    dr_node = next(
        (
            nd
            for nd in edge_energy_program.live_nodes
            if nd.op == "input" and nd.attrs["name"] == edge_vec_name
        ),
        None,
    )
    if dr_node is None:
        raise KeyError(f"Edge vector input {edge_vec_name!r} not found in program")
    if len(dr_node.spec.shape) != 2 or dr_node.spec.shape[1] != 3:
        raise ValueError(f"Expected edge vector shape (E, 3), got {dr_node.spec.shape}")
    if int(dr_node.spec.shape[0]) != int(max_edges):
        raise ValueError(
            f"edge_energy_program edge count {dr_node.spec.shape[0]} != max_edges {max_edges}"
        )

    e_idx, c_idx = dr_node.spec.indices
    n_idx = Index("n", IndexSpace(f"_array_extent_{n_atoms}", "matrix", n_atoms))
    ed_dtype = dr_node.spec.dtype

    # 1. Differentiate E(dr) once via Reverse AD -> g_dr = dE / d(dr) of shape (E, 3).
    diff_dr = input_tensor(
        edge_vec_name,
        TensorSpec(
            (e_idx, c_idx), dtype=ed_dtype, role="parameter", differentiable=True
        ),
    )
    diff_prog = _adp._rebuild(edge_energy_program, {dr_node: diff_dr})
    vjp = transpose_program(
        diff_prog,
        (energy_output,),
        inputs=(edge_vec_name,),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    bar_in_name = next(iter(vjp.input_map))
    g_out_name = next(k for k, v in vjp.output_map.items() if v == edge_vec_name)
    bar_node = next(
        nd
        for nd in vjp.program.live_nodes
        if nd.op == "input" and nd.attrs["name"] == bar_in_name
    )
    one_s = constant(1, TensorSpec(dtype=bar_node.spec.dtype, role="constant"))
    g_prog = _adp._rebuild(vjp.program, {bar_node: one_s})
    g_dr_base = g_prog.outputs[g_out_name]
    e_base = diff_prog.outputs[energy_output]
    # By the chain rule, F = -grad_R E(dr) always has prefactor 1 regardless of
    # half vs. full neighbor list (pair counting belongs inside E(dr)).
    _ = half_neighbor_list
    scale = Fraction(1, 1)

    # 2. Shared neighbor-topology parameter nodes kept device-resident across ago > 0 steps.
    edge_src_in = input_tensor(
        "edge_src", TensorSpec((e_idx,), dtype="int64", role="input")
    )
    edge_dst_in = input_tensor(
        "edge_dst", TensorSpec((e_idx,), dtype="int64", role="input")
    )
    edge_shift_in = (
        input_tensor(
            "edge_shift", TensorSpec((e_idx, c_idx), dtype=ed_dtype, role="input")
        )
        if use_edge_shift
        else None
    )
    edge_mask_in = (
        input_tensor("edge_mask", TensorSpec((e_idx,), dtype=ed_dtype, role="input"))
        if use_edge_mask
        else None
    )

    def _build_forces_and_energy(pos_node: Node) -> tuple[Node, Node]:
        pos_ed = (
            pos_node if pos_node.spec.dtype == ed_dtype else cast(pos_node, ed_dtype)
        )
        r_src = runtime_indexed_select(pos_ed, ((0, edge_src_in),), e_idx)
        r_dst = runtime_indexed_select(pos_ed, ((0, edge_dst_in),), e_idx)
        dr_cur = add(r_dst, r_src, coefficients=(1, -1))
        if edge_shift_in is not None:
            dr_cur = add(dr_cur, edge_shift_in)

        # Substitute all edge_vec input nodes in e_base and g_dr_base with dr_cur.
        e_sub = _adp._rebuild(
            Program({"energy": e_base}),
            {
                nd: dr_cur
                for nd in diff_prog.nodes
                if nd.op == "input" and nd.attrs["name"] == edge_vec_name
            },
        )
        g_sub = _adp._rebuild(
            Program({"g_dr": g_dr_base}),
            {
                nd: dr_cur
                for nd in g_prog.nodes
                if nd.op == "input" and nd.attrs["name"] == edge_vec_name
            },
        )
        g_cur = g_sub.outputs["g_dr"]
        if edge_mask_in is not None:
            g_cur = multiply(g_cur, broadcast(edge_mask_in, (e_idx, c_idx), (0,)))
        zero_eb = broadcast(
            constant(0, TensorSpec(dtype=ed_dtype, role="constant")),
            (e_idx, c_idx),
            (),
        )
        f_src = add(zero_eb, g_cur, coefficients=(0, scale))
        f_dst = add(zero_eb, g_cur, coefficients=(0, -scale))
        forces_ed = add(
            runtime_indexed_scatter_add(f_src, ((0, edge_src_in),), (n_idx, c_idx)),
            runtime_indexed_scatter_add(f_dst, ((0, edge_dst_in),), (n_idx, c_idx)),
        )
        forces_out = forces_ed if ed_dtype == dtype else cast(forces_ed, dtype)
        energy_out = e_sub.outputs["energy"]
        return energy_out, forces_out

    # Standalone energy+forces program for ago == 0 initialization & diagnostics.
    r_ef = input_tensor("r", TensorSpec((n_idx, c_idx), dtype=dtype, role="input"))
    e_ef, f_ef = _build_forces_and_energy(r_ef)
    ef_prog = optimize(Program({"energy": e_ef, "forces": f_ef}))

    # 3. Resident Velocity-Verlet + device-side skin check WhileLoopProgram.
    r_in = input_tensor("r", TensorSpec((n_idx, c_idx), dtype=dtype, role="input"))
    v_in = input_tensor("v", TensorSpec((n_idx, c_idx), dtype=dtype, role="input"))
    f_in = input_tensor("f", TensorSpec((n_idx, c_idx), dtype=dtype, role="input"))
    r_ref = input_tensor("r_ref", TensorSpec((n_idx, c_idx), dtype=dtype, role="input"))
    inv_m = input_tensor("inv_mass", TensorSpec((n_idx,), dtype=dtype, role="input"))
    half_skin_sq = input_tensor(
        "half_skin_sq", TensorSpec((), dtype=dtype, role="input")
    )

    # Cond: keep running while no atom has moved farther than skin / 2 from r_ref.
    disp = add(r_in, r_ref, coefficients=(1, -1))
    disp2 = reduce_sum(multiply(disp, disp), (1,))
    exceeded = compare("greater", disp2, broadcast(half_skin_sq, (n_idx,), ()))
    one_n = broadcast(
        constant(1, TensorSpec(dtype=dtype, role="constant")), (n_idx,), ()
    )
    zero_n = broadcast(
        constant(0, TensorSpec(dtype=dtype, role="constant")), (n_idx,), ()
    )
    n_exceeded = reduce_sum(where(exceeded, one_n, zero_n), (0,))
    cond_node = compare(
        "less",
        n_exceeded,
        constant(Fraction(1, 2), TensorSpec(dtype=dtype, role="constant")),
    )

    # Body: Velocity-Verlet step calling the fused MLIP force graph.
    dt_f = _frac(dt)
    half_dt = dt_f / 2
    inv_m_b = broadcast(inv_m, (n_idx, c_idx), (0,))
    v_half = add(v_in, multiply(f_in, inv_m_b), coefficients=(1, half_dt))
    r_next = add(r_in, v_half, coefficients=(1, dt_f))
    _, f_next = _build_forces_and_energy(r_next)
    v_next = add(v_half, multiply(f_next, inv_m_b), coefficients=(1, half_dt))

    param_names: list[str] = [
        "r_ref",
        "inv_mass",
        "half_skin_sq",
        "edge_src",
        "edge_dst",
    ]
    if use_edge_shift:
        param_names.append("edge_shift")
    if use_edge_mask:
        param_names.append("edge_mask")
    for p_extra in extra_param_names:
        if p_extra not in param_names:
            param_names.append(p_extra)

    while_loop = WhileLoopProgram(
        cond=optimize(Program({"cond": cond_node})),
        body=optimize(Program({"r_next": r_next, "v_next": v_next, "f_next": f_next})),
        carry_inputs=("r", "v", "f"),
        carry_outputs=("r_next", "v_next", "f_next"),
        param_inputs=tuple(param_names),
        max_steps=max_steps,
    )
    return while_loop, ef_prog


class CompiledResidentMlipMd:
    """Device-resident multi-step ``ago > 0`` MD + MLIP CUDA Conditional Graph driver."""

    def __init__(
        self,
        *,
        compiled_while: CompiledResidentWhile,
        energy_force_program: Program,
        n_atoms: int,
        max_edges: int,
        half_neighbor_list: bool,
        use_edge_shift: bool,
        use_edge_mask: bool,
        dtype: str,
    ) -> None:
        self.compiled_while = compiled_while
        self.energy_force_program = energy_force_program
        self.n_atoms = n_atoms
        self.max_edges = max_edges
        self.half_neighbor_list = half_neighbor_list
        self.use_edge_shift = use_edge_shift
        self.use_edge_mask = use_edge_mask
        self.dtype = dtype

    def _pack_nlist(
        self,
        positions: np.ndarray,
        cutoff: float,
        skin: float,
        box: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build padded ``(edge_src, edge_dst, edge_shift, edge_mask)`` at ``ago == 0``."""
        pos = np.asarray(positions, dtype=np.float64)
        r_search = float(cutoff) + float(skin)
        nl = pack_csr_neighbors(
            pos, r_search, box=box, half_list=self.half_neighbor_list
        )
        n_active = int(nl.edge_src.size)
        if n_active > self.max_edges:
            raise RuntimeError(
                f"Active neighbor edges ({n_active}) exceed compiled max_edges ({self.max_edges})"
            )
        src = np.zeros((self.max_edges,), dtype=np.int64)
        dst = np.zeros((self.max_edges,), dtype=np.int64)
        shift = np.zeros((self.max_edges, 3), dtype=np.dtype(self.dtype))
        mask = np.zeros((self.max_edges,), dtype=np.dtype(self.dtype))
        if n_active > 0:
            src[:n_active] = nl.edge_src
            dst[:n_active] = nl.edge_dst
            # Continuous periodic image shift S_e so r[dst] - r[src] + S_e == mic(r[dst] - r[src]).
            raw_diff = pos[nl.edge_dst] - pos[nl.edge_src]
            shift[:n_active] = (nl.edge_vec - raw_diff).astype(np.dtype(self.dtype))
            mask[:n_active] = 1.0
        # Place padded dummy edges far beyond cutoff so r > 0 and never causes 0/0.
        if n_active < self.max_edges:
            shift[n_active:, 0] = float(r_search + 2.0)
        return src, dst, shift, mask

    def evaluate_energy_forces(
        self,
        r: np.ndarray,
        edge_src: np.ndarray,
        edge_dst: np.ndarray,
        *,
        edge_shift: np.ndarray | None = None,
        edge_mask: np.ndarray | None = None,
        extra_params: Mapping[str, typing.Any] | None = None,
    ) -> tuple[float, np.ndarray]:
        """Evaluate potential energy and conservative forces at ``ago == 0``."""
        np_dt = np.dtype(self.dtype)
        feeds: dict[str, np.ndarray] = {
            "r": np.asarray(r, dtype=np_dt),
            "edge_src": np.asarray(edge_src, dtype=np.int64),
            "edge_dst": np.asarray(edge_dst, dtype=np.int64),
        }
        if self.use_edge_shift and edge_shift is not None:
            feeds["edge_shift"] = np.asarray(edge_shift, dtype=np_dt)
        if self.use_edge_mask and edge_mask is not None:
            feeds["edge_mask"] = np.asarray(edge_mask, dtype=np_dt)
        if extra_params:
            for k, v in extra_params.items():
                feeds[k] = np.asarray(v)
        live_in = {
            nd.attrs["name"]
            for nd in self.energy_force_program.live_nodes
            if nd.op == "input"
        }
        out = execute(
            self.energy_force_program, {k: v for k, v in feeds.items() if k in live_in}
        ).outputs
        return float(out["energy"]), np.asarray(out["forces"], dtype=np_dt)

    def run_burst(
        self,
        *,
        r: np.ndarray,
        v: np.ndarray,
        f: np.ndarray,
        r_ref: np.ndarray,
        inv_mass: np.ndarray,
        half_skin_sq: float,
        edge_src: np.ndarray,
        edge_dst: np.ndarray,
        edge_shift: np.ndarray | None = None,
        edge_mask: np.ndarray | None = None,
        extra_params: Mapping[str, typing.Any] | None = None,
        max_steps: int | None = None,
    ) -> ResidentMlipMdBurstResult:
        """Execute up to ``max_steps`` device-resident ``ago > 0`` MD steps inside one WHILE graph."""
        np_dt = np.dtype(self.dtype)
        params: dict[str, typing.Any] = {
            "r_ref": np.asarray(r_ref, dtype=np_dt),
            "inv_mass": np.asarray(inv_mass, dtype=np_dt),
            "half_skin_sq": np.array(half_skin_sq, dtype=np_dt),
            "edge_src": np.asarray(edge_src, dtype=np.int64),
            "edge_dst": np.asarray(edge_dst, dtype=np.int64),
        }
        if self.use_edge_shift and edge_shift is not None:
            params["edge_shift"] = np.asarray(edge_shift, dtype=np_dt)
        if self.use_edge_mask and edge_mask is not None:
            params["edge_mask"] = np.asarray(edge_mask, dtype=np_dt)
        if extra_params:
            params.update(extra_params)

        res = self.compiled_while(
            {
                "r": np.asarray(r, dtype=np_dt),
                "v": np.asarray(v, dtype=np_dt),
                "f": np.asarray(f, dtype=np_dt),
            },
            params=params,
            max_steps=max_steps,
        )
        return ResidentMlipMdBurstResult(
            r=res.final_carry["r"],
            v=res.final_carry["v"],
            f=res.final_carry["f"],
            steps=int(res.steps),
            skin_exceeded=bool(res.converged),
            used_conditional_graph=bool(
                self.compiled_while.last_used_conditional_graph
            ),
        )

    def run_trajectory(
        self,
        r0: np.ndarray,
        v0: np.ndarray,
        inv_mass: np.ndarray,
        *,
        cutoff: float,
        skin: float,
        total_steps: int,
        box: np.ndarray | None = None,
        max_steps_per_burst: int | None = None,
        extra_params: Mapping[str, typing.Any] | None = None,
        morton_reorder_interval: int = 0,
    ) -> ResidentMlipMdTrajectoryResult:
        """Run ``total_steps`` NVE MD steps using multi-step resident bursts + automatic skin rebuilds.

        When ``morton_reorder_interval > 0`` (and ``extra_params`` has no
        atom-indexed arrays), every ``morton_reorder_interval``-th ``ago == 0``
        rebuild spatially reorders atoms in 3D Morton Z-order to maximize L2
        locality for coordinates and force scatters, restoring original atom
        indices before returning.
        """
        np_dt = np.dtype(self.dtype)
        r = np.asarray(r0, dtype=np_dt).copy()
        v = np.asarray(v0, dtype=np_dt).copy()
        inv_m = np.asarray(inv_mass, dtype=np_dt).copy()
        mass = 1.0 / np.maximum(inv_m.astype(np.float64), 1e-30)
        half_skin_sq = (0.5 * float(skin)) ** 2
        perm_to_orig = np.arange(self.n_atoms, dtype=np.int64)

        def _apply_morton_reorder() -> None:
            nonlocal r, v, mass, inv_m, perm_to_orig
            p_m, _, _ = morton_reorder_atoms(r, box=box)
            r = np.ascontiguousarray(r[p_m])
            v = np.ascontiguousarray(v[p_m])
            mass = np.ascontiguousarray(mass[p_m])
            inv_m = np.ascontiguousarray(inv_m[p_m])
            perm_to_orig = np.ascontiguousarray(perm_to_orig[p_m])

        if morton_reorder_interval > 0:
            if extra_params:
                for p_name, p_val in extra_params.items():
                    p_arr = np.asarray(p_val)
                    if p_arr.ndim >= 1 and p_arr.shape[0] == self.n_atoms:
                        raise ValueError(
                            f"morton_reorder_interval > 0 cannot safely reorder atom-indexed "
                            f"extra_params[{p_name!r}] with shape {p_arr.shape}"
                        )
            _apply_morton_reorder()

        edge_src, edge_dst, edge_shift, edge_mask = self._pack_nlist(
            r, cutoff, skin, box
        )
        r_ref = r.copy()
        e_pot0, f = self.evaluate_energy_forces(
            r,
            edge_src,
            edge_dst,
            edge_shift=edge_shift,
            edge_mask=edge_mask,
            extra_params=extra_params,
        )
        e_kin0 = 0.5 * float(np.sum(mass[:, None] * (v.astype(np.float64) ** 2)))
        e_tot0 = e_pot0 + e_kin0

        done = 0
        n_rebuilds = 1
        burst_steps: list[int] = []
        used_graph = False
        burst_cap = (
            self.compiled_while.loop.max_steps
            if max_steps_per_burst is None
            else int(max_steps_per_burst)
        )

        while done < total_steps:
            req = min(burst_cap, total_steps - done)
            burst = self.run_burst(
                r=r,
                v=v,
                f=f,
                r_ref=r_ref,
                inv_mass=inv_m,
                half_skin_sq=half_skin_sq,
                edge_src=edge_src,
                edge_dst=edge_dst,
                edge_shift=edge_shift,
                edge_mask=edge_mask,
                extra_params=extra_params,
                max_steps=req,
            )
            r, v, f = burst.r, burst.v, burst.f
            done += burst.steps
            burst_steps.append(burst.steps)
            used_graph = used_graph or burst.used_conditional_graph
            if burst.skin_exceeded:
                # ago == 0 neighbor-list rebuild triggered by device-side skin check
                # (also run when done == total_steps so final e_pot_f uses fresh neighbors).
                if (
                    done < total_steps
                    and morton_reorder_interval > 0
                    and (n_rebuilds % morton_reorder_interval == 0)
                ):
                    _apply_morton_reorder()
                edge_src, edge_dst, edge_shift, edge_mask = self._pack_nlist(
                    r, cutoff, skin, box
                )
                r_ref = r.copy()
                if done < total_steps:
                    _, f = self.evaluate_energy_forces(
                        r,
                        edge_src,
                        edge_dst,
                        edge_shift=edge_shift,
                        edge_mask=edge_mask,
                        extra_params=extra_params,
                    )
                n_rebuilds += 1
            elif burst.steps == 0:
                # Guard against degenerate zero-skin input where condition is immediately false.
                edge_src, edge_dst, edge_shift, edge_mask = self._pack_nlist(
                    r, cutoff, skin, box
                )
                r_ref = r.copy()
                n_rebuilds += 1
                break

        e_pot_f, _ = self.evaluate_energy_forces(
            r,
            edge_src,
            edge_dst,
            edge_shift=edge_shift,
            edge_mask=edge_mask,
            extra_params=extra_params,
        )
        e_kin_f = 0.5 * float(np.sum(mass[:, None] * (v.astype(np.float64) ** 2)))
        if morton_reorder_interval > 0:
            inv_orig = np.empty_like(perm_to_orig)
            inv_orig[perm_to_orig] = np.arange(self.n_atoms, dtype=np.int64)
            r = np.ascontiguousarray(r[inv_orig])
            v = np.ascontiguousarray(v[inv_orig])
            f = np.ascontiguousarray(f[inv_orig])
        return ResidentMlipMdTrajectoryResult(
            r=r,
            v=v,
            f=f,
            total_steps=done,
            n_rebuilds=n_rebuilds,
            burst_steps=tuple(burst_steps),
            used_conditional_graph=used_graph,
            initial_total_energy=e_tot0,
            final_total_energy=e_pot_f + e_kin_f,
        )

    def close(self) -> None:
        self.compiled_while.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


def compile_resident_mlip_md_graph(
    edge_energy_program: Program,
    *,
    n_atoms: int,
    max_edges: int,
    dt: float | Fraction,
    max_steps: int = 32,
    edge_vec_name: str = "dr",
    energy_output: str = "energy",
    half_neighbor_list: bool = True,
    use_edge_shift: bool = True,
    use_edge_mask: bool = True,
    extra_param_names: Sequence[str] = (),
    dtype: str = "float64",
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    target: str = "sm_120",
    cache_dir: str | None = None,
    use_conditional_graph: bool = True,
) -> CompiledResidentMlipMd:
    """Compile a device-resident multi-step ``ago > 0`` MD + MLIP CUDA Conditional Graph."""
    while_loop, ef_prog = build_resident_mlip_md_while_loop(
        edge_energy_program,
        n_atoms=n_atoms,
        max_edges=max_edges,
        dt=dt,
        max_steps=max_steps,
        edge_vec_name=edge_vec_name,
        energy_output=energy_output,
        half_neighbor_list=half_neighbor_list,
        use_edge_shift=use_edge_shift,
        use_edge_mask=use_edge_mask,
        extra_param_names=extra_param_names,
        dtype=dtype,
    )
    compiled_while = compile_resident_while(
        while_loop,
        backend=backend,
        target=target,
        cache_dir=cache_dir,
        use_conditional_graph=use_conditional_graph,
    )
    return CompiledResidentMlipMd(
        compiled_while=compiled_while,
        energy_force_program=ef_prog,
        n_atoms=n_atoms,
        max_edges=max_edges,
        half_neighbor_list=half_neighbor_list,
        use_edge_shift=use_edge_shift,
        use_edge_mask=use_edge_mask,
        dtype=dtype,
    )


@dataclass(frozen=True)
class CertifiedHermiteTable:
    """SFU-free C^1 cubic Hermite lookup table certified on a uniform 1D grid.

    Designed for on-chip SMEM / constant-cache evaluation of transcendental
    radial or electrostatic force factors (e.g., Ewald ``g(u) = erfc(u) +
    (2/sqrt(pi)) u exp(-u^2)``, Yukawa/DSF damping, or smooth switching
    envelopes) with ``float4``-compatible ``(a0, a1, a2, a3)`` Horner layout.
    """

    coeffs: np.ndarray
    x_min: float
    x_max: float
    inv_step: float
    max_abs_value_error: float
    max_abs_deriv_error: float


def fit_certified_hermite_1d_table(
    fn: Callable[[np.ndarray], np.ndarray],
    deriv_fn: Callable[[np.ndarray], np.ndarray],
    *,
    x_min: float,
    x_max: float,
    n_intervals: int = 128,
    dtype: str = "float32",
    max_value_tol: float | None = None,
    max_deriv_tol: float | None = None,
) -> CertifiedHermiteTable:
    """Build and midpoint-certify a C^1 cubic Hermite table for a 1D smooth function.

    Args:
        fn: Vectorized function mapping 1D ``float64`` array ``(K,)`` to ``(K,)`` or ``(K, W)``.
        deriv_fn: Exact first derivative ``df/dx`` with the same output shape as ``fn``.
        x_min: Lower domain bound.
        x_max: Upper domain bound (must satisfy ``x_max > x_min``).
        n_intervals: Number of uniform cubic intervals (default 128 -> 2 KB in ``float4`` SMEM).
        dtype: Output storage dtype (``"float32"`` or ``"float64"``).
        max_value_tol: Optional certified upper bound on midpoint value error.
        max_deriv_tol: Optional certified upper bound on midpoint derivative error.
    """
    if n_intervals < 1:
        raise ValueError("n_intervals must be >= 1")
    if not (math.isfinite(x_min) and math.isfinite(x_max) and x_max > x_min):
        raise ValueError(f"Require finite x_max > x_min, got [{x_min}, {x_max}]")
    step = (float(x_max) - float(x_min)) / float(n_intervals)
    knots = np.linspace(float(x_min), float(x_max), n_intervals + 1, dtype=np.float64)

    y_k = np.asarray(fn(knots), dtype=np.float64)
    d_k = np.asarray(deriv_fn(knots), dtype=np.float64)
    if not (np.all(np.isfinite(y_k)) and np.all(np.isfinite(d_k))):
        raise ValueError("fn and deriv_fn must return finite values on all knots")
    squeezed = y_k.ndim == 1
    if squeezed:
        y_k = y_k[:, None]
        d_k = d_k[:, None]
    coeffs64 = fit_hermite_cubic_table(y_k, d_k, step)
    np_dt = np.dtype(dtype)
    coeffs = np.asarray(coeffs64, dtype=np_dt)
    if not np.all(np.isfinite(coeffs)):
        raise ValueError(f"Hermite table coefficients overflowed {dtype}")

    # Certify value and derivative errors over interior subgrid points covering BOTH
    # the cubic Hermite value extremum (dt = 0.5) AND the derivative extrema
    # (dt = 0.5 +/- 1/(2*sqrt(3)) ~= 0.2113, 0.7887, since leading e'(t) vanishes at dt=0.5).
    sub_dts = np.array(
        [0.15, 0.5 - 0.5 / math.sqrt(3.0), 0.5, 0.5 + 0.5 / math.sqrt(3.0), 0.85],
        dtype=np.float64,
    )
    inv_step_dt = np_dt.type(1.0 / step)
    max_val_err = 0.0
    max_der_err = 0.0
    for dt_f64 in sub_dts:
        pts = (
            float(x_min)
            + (np.arange(n_intervals, dtype=np.float64) + float(dt_f64)) * step
        )
        y_p = np.asarray(fn(pts), dtype=np.float64)
        d_p = np.asarray(deriv_fn(pts), dtype=np.float64)
        if squeezed:
            y_p = y_p[:, None]
            d_p = d_p[:, None]
        dt_t = np_dt.type(dt_f64)
        pred_v = (
            coeffs[:, :, 0]
            + dt_t
            * (coeffs[:, :, 1] + dt_t * (coeffs[:, :, 2] + dt_t * coeffs[:, :, 3]))
        ).astype(np.float64)
        pred_d = (
            (
                coeffs[:, :, 1]
                + dt_t
                * (
                    np_dt.type(2.0) * coeffs[:, :, 2]
                    + np_dt.type(3.0) * dt_t * coeffs[:, :, 3]
                )
            )
            * inv_step_dt
        ).astype(np.float64)
        v_err = float(np.max(np.abs(pred_v - y_p)))
        d_err = float(np.max(np.abs(pred_d - d_p)))
        if not (math.isfinite(v_err) and math.isfinite(d_err)):
            raise ValueError(
                "Non-finite error encountered during Hermite certification"
            )
        max_val_err = max(max_val_err, v_err)
        max_der_err = max(max_der_err, d_err)
    if max_value_tol is not None and (
        not math.isfinite(max_val_err) or max_val_err > max_value_tol
    ):
        raise ValueError(
            f"Hermite table value error {max_val_err:.3e} > tol {max_value_tol:.3e}"
        )
    if max_deriv_tol is not None and (
        not math.isfinite(max_der_err) or max_der_err > max_deriv_tol
    ):
        raise ValueError(
            f"Hermite table deriv error {max_der_err:.3e} > tol {max_deriv_tol:.3e}"
        )
    out_coeffs = coeffs[:, 0, :] if squeezed else coeffs
    return CertifiedHermiteTable(
        coeffs=np.ascontiguousarray(out_coeffs),
        x_min=float(x_min),
        x_max=float(x_max),
        inv_step=float(n_intervals) / (float(x_max) - float(x_min)),
        max_abs_value_error=max_val_err,
        max_abs_deriv_error=max_der_err,
    )


@dataclass(frozen=True)
class CertifiedRationalApprox:
    """Zero-SMEM, zero-branch, pole-free rational ``P(x) / Q(x)`` approximation.

    Replaces transcendental SFU calls and bank-conflicted SMEM lookup tables in
    GPU inner loops (e.g., the analytic singularity-cancelled Ewald force factor
    ``Phi(s) = (erf(sqrt(s)) - (2/sqrt(pi)) sqrt(s) exp(-s)) / s^(3/2)`` in
    ``s = alpha^2 * r^2``) with two independent Horner FMA chains + one ``rcp``.
    """

    p_coeffs: np.ndarray  # (deg_p + 1,) ascending powers [p0, p1, ..., p_dp]
    q_coeffs: np.ndarray  # (deg_q,) ascending powers [q1, ..., q_dq] with q0 == 1
    x_min: float
    x_max: float
    max_abs_error: float
    pole_free_nonnegative: bool


def _rational_has_real_pole(q_coeffs: np.ndarray, x_min: float, x_max: float) -> bool:
    """Return True if Q(x) = 1 + sum_{j=1..dq} q_j x^j has any real root in [x_min, x_max]."""
    poly_desc = np.concatenate([q_coeffs[::-1], np.array([1.0], dtype=np.float64)])
    nz = np.flatnonzero(np.abs(poly_desc) > 0.0)
    if nz.size <= 1:
        return False
    roots = np.roots(poly_desc[nz[0] :])
    tol_im = 1e-7 * max(1.0, abs(x_min), abs(x_max))
    margin = 1e-9 * max(1.0, x_max - x_min)
    for rt in roots:
        if abs(rt.imag) <= tol_im and (x_min - margin) <= rt.real <= (x_max + margin):
            return True
    return False


def fit_certified_rational_1d(
    fn: Callable[[np.ndarray], np.ndarray],
    *,
    x_min: float,
    x_max: float,
    deg_p: int = 5,
    deg_q: int = 5,
    n_samples: int = 4096,
    weight_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    dtype: str = "float32",
    max_error_tol: float | None = None,
    n_iters: int = 40,
) -> CertifiedRationalApprox:
    """Fit a certified minimax rational ``P(x) / (1 + sum q_j x^j)`` via Sanathanan-Koerner + Lawson.

    Args:
        fn: Vectorized target function mapping 1D ``float64`` array ``x`` to ``y``.
        x_min: Lower domain bound (finite).
        x_max: Upper domain bound (finite, ``x_max > x_min``).
        deg_p: Numerator degree (``>= 0``).
        deg_q: Denominator degree (``>= 1``), normalized with constant term ``1``.
        n_samples: Fit sample count (certified off-grid on combined Chebyshev + uniform nodes).
        weight_fn: Optional non-negative error weighting ``w(x)`` (e.g., ``s**(3/2)`` for Ewald ``g``).
        dtype: Storage precision (``"float32"`` or ``"float64"``).
        max_error_tol: Optional certified upper bound on weighted max error in ``dtype``.
        n_iters: Sanathanan-Koerner + Lawson minimax reweighting iterations.
    """
    if not (math.isfinite(x_min) and math.isfinite(x_max) and x_max > x_min):
        raise ValueError(f"Require finite x_max > x_min, got [{x_min}, {x_max}]")
    if deg_p < 0 or deg_q < 1:
        raise ValueError(f"Require deg_p >= 0 and deg_q >= 1, got ({deg_p}, {deg_q})")
    if n_samples < deg_p + deg_q + 2:
        raise ValueError(f"n_samples ({n_samples}) must be >= deg_p + deg_q + 2")
    if n_iters < 1:
        raise ValueError("n_iters must be >= 1")

    x = np.linspace(float(x_min), float(x_max), int(n_samples), dtype=np.float64)
    y = np.asarray(fn(x), dtype=np.float64)
    if not np.all(np.isfinite(y)):
        raise ValueError("fn must return finite values on [x_min, x_max]")
    if weight_fn is None:
        base_w = np.ones_like(x)
    else:
        raw_w = np.asarray(weight_fn(x), dtype=np.float64)
        if not np.all(np.isfinite(raw_w)) or np.any(raw_w < 0.0):
            raise ValueError("weight_fn must return finite non-negative values")
        base_w = np.maximum(raw_w, 1e-6)

    # Normalize x -> t = x / x_scale in [-1, 1] during lstsq to keep Vandermonde columns
    # well-conditioned on large domains (e.g., r^2 in [0, 144]), then unscale coefficients.
    x_scale = max(abs(float(x_min)), abs(float(x_max)), 1.0)
    t = x / x_scale
    t_min, t_max = float(x_min) / x_scale, float(x_max) / x_scale
    x_pows_p = [t**k for k in range(deg_p + 1)]
    x_pows_q = [t ** (j + 1) for j in range(deg_q)]
    A = np.vstack(x_pows_p + [-y * xq for xq in x_pows_q]).T

    q = np.zeros(deg_q, dtype=np.float64)
    p = np.zeros(deg_p + 1, dtype=np.float64)
    best_p: np.ndarray | None = None
    best_q: np.ndarray | None = None
    best_err = float("inf")
    w = base_w.copy()
    for it in range(int(n_iters)):
        q_val = 1.0 + sum(q[j] * x_pows_q[j] for j in range(deg_q))
        eff_w = w / np.maximum(np.abs(q_val), 1e-6)
        sol, *_ = np.linalg.lstsq(A * eff_w[:, None], y * eff_w, rcond=None)
        if not np.all(np.isfinite(sol)):
            break
        p = sol[: deg_p + 1]
        q = sol[deg_p + 1 :]
        p_val = sum(p[k] * x_pows_p[k] for k in range(deg_p + 1))
        q_val = 1.0 + sum(q[j] * x_pows_q[j] for j in range(deg_q))
        safe_q = np.where(np.abs(q_val) > 1e-12, q_val, np.copysign(1e-12, q_val))
        err = np.abs(p_val / safe_q - y) * base_w
        if np.all(np.abs(q_val) > 1e-8) and not _rational_has_real_pole(
            q, t_min, t_max
        ):
            cur_max = float(np.max(err))
            if math.isfinite(cur_max) and cur_max < best_err:
                best_err = cur_max
                best_p = p.copy()
                best_q = q.copy()
        if it >= min(8, n_iters // 3):
            w = w * (np.maximum(err, 1e-13) ** 0.4)
            w_mean = float(np.mean(w))
            if not math.isfinite(w_mean) or w_mean <= 0.0:
                break
            w /= w_mean

    if best_p is not None and best_q is not None:
        p, q = best_p, best_q

    # Unscale back to raw x powers.
    p = np.array([p[k] / (x_scale**k) for k in range(deg_p + 1)], dtype=np.float64)
    q = np.array([q[j] / (x_scale ** (j + 1)) for j in range(deg_q)], dtype=np.float64)

    np_dt = np.dtype(dtype)
    p_out = np.asarray(p, dtype=np_dt)
    q_out = np.asarray(q, dtype=np_dt)
    if not (np.all(np.isfinite(p_out)) and np.all(np.isfinite(q_out))):
        raise ValueError(f"Rational approx coefficients overflowed {dtype}")
    if _rational_has_real_pole(q_out.astype(np.float64), float(x_min), float(x_max)):
        raise ValueError(
            f"Rational approx denominator has a real pole on [{x_min}, {x_max}]"
        )

    # Certify off-grid in target storage precision using combined uniform + Chebyshev nodes.
    n_cert = max(2048, int(n_samples))
    theta = np.linspace(0.0, math.pi, n_cert, dtype=np.float64)
    x_cheb = 0.5 * (float(x_min) + float(x_max)) + 0.5 * (
        float(x_max) - float(x_min)
    ) * np.cos(theta)
    x_unif = np.linspace(float(x_min), float(x_max), n_cert, dtype=np.float64)
    x_cert = np.concatenate([x_unif, x_cheb])
    y_cert = np.asarray(fn(x_cert), dtype=np.float64)
    x_eval = x_cert.astype(np_dt)
    pv = np.zeros_like(x_eval)
    for c in p_out[::-1]:
        pv = pv * x_eval + c
    qv = np.zeros_like(x_eval)
    for c in q_out[::-1]:
        qv = qv * x_eval + c
    qv = qv * x_eval + np_dt.type(1.0)
    if np.any(np.abs(qv.astype(np.float64)) <= 1e-12):
        raise ValueError(f"Rational approx denominator vanishes on [{x_min}, {x_max}]")
    pred = (pv / qv).astype(np.float64)
    eval_w = (
        np.ones_like(x_cert)
        if weight_fn is None
        else np.asarray(weight_fn(x_cert), dtype=np.float64)
    )
    max_err = float(np.max(np.abs(pred - y_cert) * eval_w))
    if not math.isfinite(max_err):
        raise ValueError("Non-finite error encountered during rational certification")
    if max_error_tol is not None and max_err > max_error_tol:
        raise ValueError(
            f"Rational approx error {max_err:.3e} > tol {max_error_tol:.3e}"
        )
    return CertifiedRationalApprox(
        p_coeffs=np.ascontiguousarray(p_out),
        q_coeffs=np.ascontiguousarray(q_out),
        x_min=float(x_min),
        x_max=float(x_max),
        max_abs_error=max_err,
        pole_free_nonnegative=bool(float(x_min) >= 0.0 and np.all(q_out >= 0.0)),
    )


@dataclass(frozen=True)
class DualCutoffComponent:
    """One additive interaction component with its physical cutoff radius."""

    name: str
    rcut: float
    cost_weight: float = 1.0


@dataclass(frozen=True)
class DualCutoffSplitPlan:
    """Compiler rule plan deciding whether to split a multi-range potential by cutoff.

    Splitting an additive potential whose expensive angular/many-body term has a
    strictly smaller cutoff ``r_short < r_long`` (e.g., Vashishta 3B at 2.6 A vs
    2B at 5.5 A, or AIREBO REBO at 2.0 A vs LJ at 10.2 A) into independent
    per-cutoff edge graphs reduces edge work by ``(r_long / r_short)^3``.
    """

    should_split: bool
    groups: tuple[tuple[DualCutoffComponent, ...], ...]
    group_cutoffs: tuple[float, ...]
    estimated_edge_work_ratio: float


def plan_dual_cutoff_programs(
    components: Sequence[DualCutoffComponent],
    *,
    min_cutoff_ratio: float = 1.25,
    rel_merge_tol: float = 0.05,
) -> DualCutoffSplitPlan:
    """Partition additive potential components into cutoff groups when beneficial.

    Components whose cutoffs are within ``rel_merge_tol`` of a group's anchor cutoff
    share one neighbor list; distinct ranges separated by at least
    ``min_cutoff_ratio`` are separated into ascending-cutoff sub-programs.
    """
    if not components:
        raise ValueError("components must be non-empty")
    if not (math.isfinite(min_cutoff_ratio) and min_cutoff_ratio > 1.0):
        raise ValueError(
            f"Require finite min_cutoff_ratio > 1.0, got {min_cutoff_ratio}"
        )
    if not (math.isfinite(rel_merge_tol) and rel_merge_tol >= 0.0):
        raise ValueError(f"Require finite rel_merge_tol >= 0.0, got {rel_merge_tol}")
    for c in components:
        if not (
            math.isfinite(c.rcut)
            and c.rcut > 0.0
            and math.isfinite(c.cost_weight)
            and c.cost_weight > 0.0
        ):
            raise ValueError(
                f"Invalid component {c!r}: require finite rcut > 0 and cost_weight > 0"
            )
    ordered = sorted(components, key=lambda c: float(c.rcut))
    raw_groups: list[list[DualCutoffComponent]] = [[ordered[0]]]
    for comp in ordered[1:]:
        # Compare against group's anchor (min) cutoff to prevent single-linkage chaining drift.
        g_anchor = raw_groups[-1][0].rcut
        if comp.rcut <= g_anchor * (1.0 + rel_merge_tol):
            raw_groups[-1].append(comp)
        else:
            raw_groups.append([comp])

    r_max = ordered[-1].rcut
    r_min = ordered[0].rcut
    should_split = len(raw_groups) > 1 and (r_max / r_min) >= float(min_cutoff_ratio)
    if not should_split:
        return DualCutoffSplitPlan(
            should_split=False,
            groups=(tuple(ordered),),
            group_cutoffs=(float(r_max),),
            estimated_edge_work_ratio=1.0,
        )

    groups_t = tuple(tuple(g) for g in raw_groups)
    cutoffs_t = tuple(float(max(x.rcut for x in g)) for g in raw_groups)
    unsplit_work = sum(c.cost_weight * (r_max**3) for c in ordered)
    split_work = sum(
        sum(c.cost_weight for c in g) * (rc**3)
        for g, rc in zip(groups_t, cutoffs_t, strict=True)
    )
    return DualCutoffSplitPlan(
        should_split=True,
        groups=groups_t,
        group_cutoffs=cutoffs_t,
        estimated_edge_work_ratio=float(split_work / max(unsplit_work, 1e-30)),
    )


__all__ = [
    "CertifiedHermiteTable",
    "CertifiedRationalApprox",
    "CompiledResidentMlipMd",
    "ConservativeAmpPlan",
    "CsrNeighborList",
    "DualCutoffComponent",
    "DualCutoffSplitPlan",
    "RematerializedMultihopGradResult",
    "RematerializedMultihopProgram",
    "ResidentMlipMdBurstResult",
    "ResidentMlipMdTrajectoryResult",
    "SharedEdgeGeometry",
    "TabulatedRadialResult",
    "apply_conservative_amp_policy",
    "build_dual_stream_short_long_program",
    "build_edge_geometry_nodes",
    "build_flash_neighbor_attention_program",
    "build_mlip_energy_force_virial_program",
    "build_rematerialized_multihop_program",
    "build_resident_mlip_md_while_loop",
    "build_shared_edge_geometry_program",
    "compile_resident_mlip_md_graph",
    "fit_certified_hermite_1d_table",
    "fit_certified_rational_1d",
    "fit_hermite_cubic_table",
    "morton_reorder_atoms",
    "pack_csr_neighbors",
    "plan_dual_cutoff_programs",
    "tabulate_radial_mlp_program",
]
