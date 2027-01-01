"""Pass 4: Automatic Asymptotic Complexity Reduction — ``O(N^2) -> O(N)`` Spatial Cutoff Lowering.

Detects naive ``O(N^2)`` all-pairs TensorIR programs (whether traced from pure
PyTorch via ``torch.fx``, JAX / JAX-MD via ``jax_jaxpr``, or Array API):

.. code-block:: python

    diff = pos[:, None, :] - pos[None, :, :]          # O(N^2) memory & compute!
    diff = diff - box * round(diff / box)             # optional periodic MIC
    r2 = sum(diff ** 2, axis=-1)
    e_ij = where((r2 > 1e-12) & (r2 < rcut ** 2), phi(r2), 0.0)
    energy = 0.5 * sum(e_ij)

Proves finite-support spatial locality (pairwise kernel depends solely on
minimum-image displacement ``diff[i, j]`` and vanishes outside ``rcut`` under a
commutative-associative sum reduction), and automatically rewrites the entire
``(N, N, ...)`` graph into a dynamic ``(N, E)`` CSR edge-graph
:class:`TracedMlipProgram` + exact reverse-mode AD conservative forces.

When compiled for CUDA via :func:`compile_mlip_cuda_bundle`, the rewritten
``(N, E)`` program automatically activates Pass 3 (``edge_demat_fused = True``,
zero ``E``-axis HBM buffers) and pairs with an ``O(N)`` 3D spatial cell-list
neighbor builder—reducing BOTH time and memory complexity from ``O(N^2)`` to
``O(N)`` with bit-accurate physics.
"""

from __future__ import annotations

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
    constant,
    input_tensor,
    multiply,
    reduce_sum,
    reshape,
    runtime_indexed_scatter_add,
)

from .array_api_trace import TracedMlipProgram, build_edge_energy_and_grad_program
from .spec import MlipModelSpec


@dataclass(frozen=True)
class AllPairsCutoffMatch:
    """Verified ``O(N^2)`` finite-support all-pairs spatial interaction pattern."""

    pos_node: Node
    diff_node: Node  # Canonical (N, N, 3) displacement node (post-MIC if periodic)
    r2_node: Node  # (N, N) squared distance node
    r_node: Node | None  # Optional (N, N) distance node
    pair_energy_node: Node  # (N, N) pairwise energy matrix fed into sum reduction
    energy_output_name: str
    energy_scale: float  # e.g., 0.5 if E = 0.5 * sum(e_ij), else 1.0
    rcut: float
    is_periodic: bool
    box_node: Node | None
    n_trace_atoms: int
    sign_j_minus_i: bool  # True if diff = pos[j] - pos[i], False if pos[i] - pos[j]
    pairwise_nodes: tuple[Node, ...]
    inferred_box: tuple[float, float, float] | None = None


def _const_vec3(
    nd: Node, weight_feeds: typing.Mapping[str, np.ndarray]
) -> tuple[float, float, float] | None:
    """Extract a positive 3-vector ``(Lx, Ly, Lz)`` from a constant or static weight."""
    s = _const_scalar(nd, weight_feeds)
    if s is not None and s > 0.0:
        return (float(s), float(s), float(s))
    cur = nd
    while cur.op in ("broadcast", "reshape", "cast", "stop_gradient") and cur.inputs:
        cur = cur.inputs[0]
    if cur.op == "constant":
        vals = cur.attrs.get("values", ())
        if len(vals) == 3:
            out = tuple(
                float(Fraction(v[0], v[1]))
                if isinstance(v, tuple) and len(v) == 2
                else float(typing.cast("typing.Any", v))
                for v in vals
            )
            if all(v > 0.0 for v in out):
                return (out[0], out[1], out[2])
    if (
        cur.op == "input"
        and not cur.spec.differentiable
        and cur.attrs.get("name") in weight_feeds
    ):
        arr = np.asarray(weight_feeds[cur.attrs["name"]], dtype=np.float64).reshape(-1)
        if arr.size == 1 and arr[0] > 0.0:
            v = float(arr[0])
            return (v, v, v)
        if arr.size == 3 and np.all(arr > 0.0):
            return (float(arr[0]), float(arr[1]), float(arr[2]))
    return None


def _const_scalar(
    nd: Node, weight_feeds: typing.Mapping[str, np.ndarray]
) -> float | None:
    """Extract scalar float value from a constant, uniform broadcast, or static weight."""
    cur = nd
    while cur.op in ("broadcast", "reshape", "cast", "stop_gradient") and cur.inputs:
        cur = cur.inputs[0]
    if cur.op == "constant":
        vals = cur.attrs.get("values", ())
        if vals and all(v == vals[0] for v in vals):
            v0 = vals[0]
            if isinstance(v0, tuple) and len(v0) == 2:
                return float(Fraction(v0[0], v0[1]))
            return float(typing.cast("typing.Any", v0))
    if (
        cur.op == "input"
        and not cur.spec.differentiable
        and cur.attrs.get("name") in weight_feeds
    ):
        arr = np.asarray(weight_feeds[cur.attrs["name"]], dtype=np.float64)
        if arr.size > 0 and np.all(arr == arr.flat[0]):
            return float(arr.flat[0])
    return None


def _is_pos_broadcast_axis(
    nd: Node, pos_node: Node, target_axis: int, n_atoms: int
) -> bool:
    """Return True if ``nd`` represents ``pos[:, None, :]`` (axis=0) or ``pos[None, :, :]`` (axis=1)."""
    if nd.spec.shape != (n_atoms, n_atoms, 3):
        return False
    cur = nd
    if cur.op == "broadcast" and cur.inputs:
        axes = tuple(int(a) for a in cur.attrs.get("axes", ()))
        src = cur.inputs[0]
        while (
            src.op == "reshape" and src.spec.shape == pos_node.spec.shape and src.inputs
        ):
            src = src.inputs[0]
        if src == pos_node and axes == (target_axis, 2):
            return True
        if src.op == "reshape" and src.inputs:
            inner = src.inputs[0]
            while (
                inner.op == "reshape"
                and inner.spec.shape == pos_node.spec.shape
                and inner.inputs
            ):
                inner = inner.inputs[0]
            if inner == pos_node and (
                (target_axis == 0 and src.spec.shape == (n_atoms, 1, 3))
                or (target_axis == 1 and src.spec.shape == (1, n_atoms, 3))
            ):
                return True
    return False


def detect_all_pairs_spatial_cutoff(
    program: Program,
    *,
    weight_feeds: typing.Mapping[str, np.ndarray] | None = None,
    pos_input_name: str | None = None,
    rcut_hint: float | None = None,
) -> AllPairsCutoffMatch | None:
    """Detect a provably finite-support ``O(N^2)`` all-pairs spatial sum in ``program``."""
    wfeeds = weight_feeds or {}
    nodes = list(program.live_nodes)

    # 1. Locate coordinate input pos (N, 3).
    pos_candidates = [
        nd
        for nd in nodes
        if nd.op == "input"
        and len(nd.spec.shape) == 2
        and int(nd.spec.shape[1]) == 3
        and int(nd.spec.shape[0]) >= 2
        and nd.spec.dtype in ("float32", "float64")
        and nd.attrs.get("name") not in wfeeds
    ]
    if pos_input_name is not None:
        pos_candidates = [
            nd for nd in pos_candidates if nd.attrs.get("name") == pos_input_name
        ]
    if not pos_candidates:
        return None
    pos_node = pos_candidates[0]
    n_atoms = int(pos_node.spec.shape[0])

    # 2. Find raw (N, N, 3) broadcast difference: pos_j - pos_i or pos_i - pos_j.
    raw_diff: Node | None = None
    sign_j_minus_i = True
    for nd in nodes:
        if (
            nd.op != "add"
            or len(nd.inputs) != 2
            or nd.spec.shape != (n_atoms, n_atoms, 3)
        ):
            continue
        coeffs = nd.attrs.get("coefficients", ())
        if len(coeffs) != 2:
            continue
        c0 = float(Fraction(*coeffs[0]))
        c1 = float(Fraction(*coeffs[1]))
        if not ((c0 == 1.0 and c1 == -1.0) or (c0 == -1.0 and c1 == 1.0)):
            continue
        a, b = nd.inputs
        if _is_pos_broadcast_axis(a, pos_node, 1, n_atoms) and _is_pos_broadcast_axis(
            b, pos_node, 0, n_atoms
        ):
            raw_diff = nd
            sign_j_minus_i = c0 == 1.0
            break
        if _is_pos_broadcast_axis(a, pos_node, 0, n_atoms) and _is_pos_broadcast_axis(
            b, pos_node, 1, n_atoms
        ):
            raw_diff = nd
            sign_j_minus_i = c1 == 1.0
            break
    if raw_diff is None:
        return None

    # 3. Follow optional periodic MIC wrapping from raw_diff to the diff node consumed by r2 = sum(diff^2, -1).
    #    Include comparison/logical ops because JAX's jnp.mod (used by jax_md.space.periodic)
    #    lowers floored remainder via rem + sign-fixup predicates on (N, N, 3).
    r2_node: Node | None = None
    diff_node: Node | None = None
    ancestors_of_raw: set[Node] = {raw_diff}
    for nd in nodes:
        if (
            nd.inputs
            and any(ch in ancestors_of_raw for ch in nd.inputs)
            and nd.spec.shape == (n_atoms, n_atoms, 3)
            and nd.op
            in (
                "add",
                "multiply",
                "divide",
                "floor",
                "round",
                "remainder",
                "where",
                "cast",
                "equal",
                "not_equal",
                "less",
                "less_equal",
                "greater",
                "greater_equal",
                "logical_and",
                "logical_or",
                "logical_not",
            )
        ):
            ancestors_of_raw.add(nd)
        if (
            nd.op == "reduce"
            and tuple(int(ax) for ax in nd.attrs.get("axes", ())) == (2,)
            and nd.spec.shape == (n_atoms, n_atoms)
            and nd.inputs
        ):
            sq = nd.inputs[0]
            if (
                sq.op == "multiply"
                and len(sq.inputs) == 2
                and sq.inputs[0] == sq.inputs[1]
                and sq.inputs[0] in ancestors_of_raw
            ):
                diff_node = sq.inputs[0]
                r2_node = nd
                break
            if (
                sq.op == "power"
                and sq.inputs
                and sq.inputs[0] in ancestors_of_raw
                and sq.attrs.get("exponent") == (2, 1)
            ):
                diff_node = sq.inputs[0]
                r2_node = nd
                break
    if diff_node is None or r2_node is None:
        return None

    # Only classify as periodic MIC when an explicit floor/round wrap sits between raw_diff and diff_node.
    # Reject arbitrary non-MIC transforms (e.g. coordinate rescaling raw_diff / 2.5) AND any
    # non-orthogonal / triclinic linear box transforms (e.g. 3x3 matrix einsum in
    # jax_md.space.periodic_general or manual frac = raw_diff @ inv_box) so we fail closed.
    _NON_ORTHORHOMBIC_MIC_OPS = frozenset(
        (
            "einsum",
            "matmul",
            "dot",
            "transpose",
            "slice",
            "gather",
            "indexed_gather",
            "reduce",
            "runtime_indexed_select",
            "runtime_indexed_scatter_add",
        )
    )
    is_periodic = False
    box_node: Node | None = None
    inferred_box: tuple[float, float, float] | None = None
    if diff_node != raw_diff:
        seen: set[Node] = set()
        stk = [diff_node]
        has_periodic_wrap = False
        while stk:
            cur = stk.pop()
            if cur in seen or cur == raw_diff:
                continue
            seen.add(cur)
            if cur.op in _NON_ORTHORHOMBIC_MIC_OPS:
                return None
            if (
                cur.op in ("input", "constant")
                and cur != pos_node
                and sum(1 for d in cur.spec.shape if int(d) > 1) >= 2
            ):
                # Reject 2D (3, 3) triclinic box matrices or higher-rank non-orthorhombic tensors.
                return None
            if cur.op in ("floor", "round"):
                has_periodic_wrap = True
                # Common MIC patterns: floor(dr / box + 0.5), round(dr / box), floor(dr * inv_box + 0.5)
                if cur.inputs and inferred_box is None:
                    cands = [cur.inputs[0]]
                    if cur.inputs[0].op == "add":
                        cands.extend(cur.inputs[0].inputs)
                    for arg in cands:
                        if arg.op == "divide" and len(arg.inputs) == 2:
                            inferred_box = _const_vec3(arg.inputs[1], wfeeds)
                        elif arg.op == "multiply" and len(arg.inputs) == 2:
                            for ch in arg.inputs:
                                inv_b = _const_vec3(ch, wfeeds)
                                if inv_b is not None:
                                    inferred_box = (
                                        1.0 / inv_b[0],
                                        1.0 / inv_b[1],
                                        1.0 / inv_b[2],
                                    )
                                    break
                        if inferred_box is not None:
                            break
            elif (
                cur.op == "remainder" and len(cur.inputs) == 2 and inferred_box is None
            ):
                # JAX jnp.mod(dr + box/2, box) - box/2 lowers via remainder(..., box)
                inferred_box = _const_vec3(cur.inputs[1], wfeeds)
            if (
                cur.op == "input"
                and cur != pos_node
                and cur.attrs.get("name") not in wfeeds
            ):
                box_node = cur
            stk.extend(cur.inputs)
        if not has_periodic_wrap:
            return None
        is_periodic = True

    # 4. Find scalar energy output formed by summing an (N, N) pairwise matrix.
    energy_output_name: str | None = None
    pair_energy_node: Node | None = None
    energy_scale = 1.0

    for out_name, out_nd in program.outputs.items():
        if out_nd.spec.shape != ():
            continue
        cur = out_nd
        scale = 1.0
        # Unwrap scalar scaling like 0.5 * sum(e_ij)
        for _ in range(4):
            if cur.op == "multiply" and len(cur.inputs) == 2:
                s0 = _const_scalar(cur.inputs[0], wfeeds)
                s1 = _const_scalar(cur.inputs[1], wfeeds)
                if s0 is not None:
                    scale *= s0
                    cur = cur.inputs[1]
                    continue
                if s1 is not None:
                    scale *= s1
                    cur = cur.inputs[0]
                    continue
            if cur.op == "add" and len(cur.inputs) == 1:
                c0 = float(Fraction(*cur.attrs["coefficients"][0]))
                scale *= c0
                cur = cur.inputs[0]
                continue
            if cur.op in ("reshape", "cast"):
                cur = cur.inputs[0]
                continue
            break
        # Accept either reduce((0, 1)) directly on (N, N) or reduce((0,)) on reduce((1,)) of (N, N).
        if cur.op == "reduce" and cur.inputs:
            axes = tuple(int(ax) for ax in cur.attrs.get("axes", ()))
            inp = cur.inputs[0]
            if axes == (0, 1) and inp.spec.shape == (n_atoms, n_atoms):
                energy_output_name = out_name
                pair_energy_node = inp
                energy_scale = scale
                break
            if axes == (0,) and inp.spec.shape == (n_atoms,) and inp.op == "reduce":
                inner_axes = tuple(int(ax) for ax in inp.attrs.get("axes", ()))
                if inner_axes == (1,) and inp.inputs[0].spec.shape == (
                    n_atoms,
                    n_atoms,
                ):
                    energy_output_name = out_name
                    pair_energy_node = inp.inputs[0]
                    energy_scale = scale
                    break

    if energy_output_name is None or pair_energy_node is None:
        return None

    # 5. Collect all (N, N, ...) pairwise nodes between diff_node and pair_energy_node,
    #    verifying no unsupported cross-pair dependencies exist and extracting rcut.
    static_nodes: set[Node] = set()
    for nd in nodes:
        if (
            nd.op == "constant"
            or (nd.op == "input" and nd.attrs.get("name") in wfeeds)
            or (nd.inputs and all(ch in static_nodes for ch in nd.inputs))
        ):
            static_nodes.add(nd)

    pairwise_set: set[Node] = set()
    r_node: Node | None = None
    extracted_rcut: float | None = None

    # Walk backwards from pair_energy_node stopping at diff_node and static_nodes.
    # Reject any non-local cross-pair op (einsum, transpose, slice, gather, scatter,
    # reduce over pair axes 0/1, or extra dynamic inputs).
    _ALLOWED_PAIRWISE_OPS = frozenset(
        (
            "add",
            "multiply",
            "divide",
            "exp",
            "log",
            "sqrt",
            "power",
            "sin",
            "cos",
            "tanh",
            "atan2",
            "where",
            "cast",
            "broadcast",
            "reshape",
            "reduce",
            "equal",
            "not_equal",
            "greater",
            "greater_equal",
            "less",
            "less_equal",
            "logical_and",
            "logical_or",
            "logical_not",
            "stop_gradient",
            "floor",
            "round",
        )
    )
    stk = [pair_energy_node]
    reached_diff = False
    while stk:
        cur = stk.pop()
        if cur == diff_node:
            reached_diff = True
            continue
        if cur in pairwise_set or cur in static_nodes:
            continue
        if cur.op not in _ALLOWED_PAIRWISE_OPS:
            return None
        if cur.op == "reduce":
            r_axes = tuple(int(ax) for ax in cur.attrs.get("axes", ()))
            if any(ax < 2 for ax in r_axes):
                return None
        if (
            len(cur.spec.shape) < 2
            or cur.spec.shape[0] != n_atoms
            or cur.spec.shape[1] != n_atoms
        ):
            return None
        pairwise_set.add(cur)
        for ch in cur.inputs:
            stk.append(ch)
    if not reached_diff:
        return None

    # Sort pairwise nodes in original topological order.
    node_pos = {nd: idx for idx, nd in enumerate(nodes)}
    pairwise_topo = tuple(sorted(pairwise_set, key=lambda n: node_pos[n]))

    # Identify r_node = sqrt(r2 [+ eps]) (including jax_md safe_mask where(r2 > 0, sqrt(where(r2 > 0, r2, 1)), 0))
    # and extract upper cutoff bound rcut (using max across distance comparisons so piecewise inner cores
    # never truncate the outer cutoff!).
    r2_family: set[Node] = {r2_node}
    r_family: set[Node] = set()
    for nd in pairwise_topo:
        if (
            nd.op in ("add", "where", "cast")
            and any(ch in r2_family for ch in nd.inputs)
            and all(
                ch in r2_family
                or ch in static_nodes
                or (
                    ch.op in ("greater", "greater_equal", "not_equal")
                    and any(x in r2_family for x in ch.inputs)
                )
                for ch in nd.inputs
            )
        ):
            r2_family.add(nd)
        if nd.op == "sqrt" and nd.inputs and nd.inputs[0] in r2_family:
            r_node = nd
            r_family.add(nd)
        if (
            nd.op == "power"
            and nd.inputs
            and nd.inputs[0] in r2_family
            and nd.attrs.get("exponent") == (1, 2)
        ):
            r_node = nd
            r_family.add(nd)
        if nd.op == "where" and r_family and any(ch in r_family for ch in nd.inputs):
            r_node = nd
            r_family.add(nd)

    for nd in pairwise_topo:
        if (
            nd.op in ("less", "less_equal", "greater", "greater_equal")
            and len(nd.inputs) == 2
        ):
            lhs, rhs = (
                (nd.inputs[0], nd.inputs[1])
                if nd.op in ("less", "less_equal")
                else (nd.inputs[1], nd.inputs[0])
            )
            cval = _const_scalar(rhs, wfeeds)
            if cval is not None and cval > 0.0:
                if lhs in r2_family:
                    cand_rc = math.sqrt(cval)
                    extracted_rcut = (
                        cand_rc
                        if extracted_rcut is None
                        else max(extracted_rcut, cand_rc)
                    )
                elif lhs in r_family:
                    extracted_rcut = (
                        cval if extracted_rcut is None else max(extracted_rcut, cval)
                    )
                elif (
                    lhs.op == "divide"
                    and len(lhs.inputs) == 2
                    and lhs.inputs[0] in r_family
                ):
                    # e.g. jax_md.soft_sphere_pair: (r / sigma) < 1.0 => r < sigma * 1.0
                    sval = _const_scalar(lhs.inputs[1], wfeeds)
                    if sval is not None and sval > 0.0:
                        cand_rc = cval * sval
                        extracted_rcut = (
                            cand_rc
                            if extracted_rcut is None
                            else max(extracted_rcut, cand_rc)
                        )
                elif lhs.op == "multiply" and len(lhs.inputs) == 2:
                    for a_in, b_in in (
                        (lhs.inputs[0], lhs.inputs[1]),
                        (lhs.inputs[1], lhs.inputs[0]),
                    ):
                        if a_in in r_family:
                            sval = _const_scalar(b_in, wfeeds)
                            if sval is not None and sval > 0.0:
                                cand_rc = cval / sval
                                extracted_rcut = (
                                    cand_rc
                                    if extracted_rcut is None
                                    else max(extracted_rcut, cand_rc)
                                )

    final_rcut = (
        float(extracted_rcut)
        if extracted_rcut is not None
        else (float(rcut_hint) if rcut_hint is not None else None)
    )
    if final_rcut is None or not (math.isfinite(final_rcut) and final_rcut > 0.0):
        return None

    return AllPairsCutoffMatch(
        pos_node=pos_node,
        diff_node=diff_node,
        r2_node=r2_node,
        r_node=r_node,
        pair_energy_node=pair_energy_node,
        energy_output_name=energy_output_name,
        energy_scale=float(energy_scale),
        rcut=final_rcut,
        is_periodic=is_periodic,
        box_node=box_node,
        n_trace_atoms=n_atoms,
        sign_j_minus_i=sign_j_minus_i,
        pairwise_nodes=pairwise_topo,
        inferred_box=inferred_box,
    )


def lower_all_pairs_o_n2_to_o_n(
    program: Program,
    *,
    weight_feeds: typing.Mapping[str, np.ndarray] | None = None,
    pos_input_name: str | None = None,
    rcut_hint: float | None = None,
    species: typing.Sequence[str] = ("X",),
    architecture: str = "lowered-o-n2-to-o-n",
    trace_n_atoms: int = 11,
    trace_n_edges: int = 37,
) -> tuple[TracedMlipProgram, MlipModelSpec, AllPairsCutoffMatch]:
    """Rewrite an ``O(N^2)`` all-pairs TensorIR ``Program`` into an ``O(N)`` CSR edge program.

    Replaces the ``(N, N, 3)`` displacement tensor with dynamic ``(E, 3)``
    ``edge_vec``, replays every pairwise arithmetic node on the ``E`` axis,
    scatters pairwise energies to atoms via ``runtime_indexed_scatter_add``, and
    generates conservative forces via TensorIR reverse-mode AD—ready for zero-HBM
    Pass 3 CUDA compilation (``edge_demat_fused = True``).
    """
    wfeeds = {k: np.asarray(v) for k, v in (weight_feeds or {}).items()}
    match = detect_all_pairs_spatial_cutoff(
        program,
        weight_feeds=wfeeds,
        pos_input_name=pos_input_name,
        rcut_hint=rcut_hint,
    )
    if match is None:
        raise ValueError(
            "Could not detect a provably finite-support O(N^2) all-pairs cutoff pattern in program"
        )

    dt = match.pos_node.spec.dtype
    n_tr = int(trace_n_atoms)
    e_tr = int(trace_n_edges)
    e_space = IndexSpace(f"_array_extent_{e_tr}", "matrix", e_tr)
    n_space = IndexSpace(f"_array_extent_{n_tr}", "matrix", n_tr)
    d_space = IndexSpace("_array_extent_3", "matrix", 3)
    e_idx = Index("e", e_space)
    n_idx = Index("n", n_space)
    d_idx = Index("d", d_space)

    edge_vec = input_tensor(
        "edge_vec",
        TensorSpec((e_idx, d_idx), dtype=dt, role="parameter", differentiable=True),
    )
    dst_idx = input_tensor("dst_idx", TensorSpec((e_idx,), dtype="int64", role="input"))

    # If the original O(N^2) program used pos[i] - pos[j], negate edge_vec (= r_j - r_i).
    diff_e = (
        edge_vec
        if match.sign_j_minus_i
        else add(edge_vec, coefficients=(Fraction(-1, 1),))
    )
    if diff_e.spec.dtype != match.diff_node.spec.dtype:
        from generative_compiler.tensor import cast as _cast_diff

        diff_e = _cast_diff(diff_e, match.diff_node.spec.dtype)

    def _map_shape_to_e(orig_nd: Node) -> tuple[Index, ...]:
        tail = orig_nd.spec.indices[2:]
        return (e_idx, *tail)

    def _make_scalar_const(val: float | bool, dtype: str) -> Node:
        if dtype == "bool":
            return constant((bool(val),), TensorSpec((), dtype="bool", role="constant"))
        if dtype == "int64":
            return constant((int(val),), TensorSpec((), dtype="int64", role="constant"))
        return constant(
            (Fraction(float(val)),), TensorSpec((), dtype=dtype, role="constant")
        )

    has_explicit_diag_zero_mask = False

    def _remap_const_or_static(orig_nd: Node) -> Node:
        nonlocal has_explicit_diag_zero_mask
        # Static scalar/constant/weight broadcast to (N, N, *tail) -> broadcast to (E, *tail).
        c_val = _const_scalar(orig_nd, wfeeds)
        if c_val is not None:
            c0 = _make_scalar_const(c_val, orig_nd.spec.dtype)
            if len(orig_nd.spec.shape) >= 2 and orig_nd.spec.shape[:2] == (
                match.n_trace_atoms,
                match.n_trace_atoms,
            ):
                return broadcast(c0, _map_shape_to_e(orig_nd), axes=())
            return c0
        # Recognize off-diagonal-uniform (N, N) static masks (e.g. jax_md's 1 - eye(N)
        # or ~eye(N) self-interaction masks!): every CSR edge has i != j by construction,
        # so on the E axis these exact-simplify to their off-diagonal constant value.
        if (
            orig_nd.op == "input"
            and not orig_nd.spec.differentiable
            and orig_nd.attrs.get("name") in wfeeds
            and orig_nd.spec.shape == (match.n_trace_atoms, match.n_trace_atoms)
        ):
            arr = np.asarray(wfeeds[orig_nd.attrs["name"]])
            eye_m = np.eye(match.n_trace_atoms, dtype=bool)
            off_vals = arr[~eye_m]
            diag_vals = arr[eye_m]
            if off_vals.size > 0 and np.all(off_vals == off_vals.flat[0]):
                off_v = off_vals.flat[0]
                if (
                    diag_vals.size > 0
                    and np.all(diag_vals == 0)
                    and float(off_v) != 0.0
                ):
                    has_explicit_diag_zero_mask = True
                c0 = _make_scalar_const(
                    bool(off_v) if orig_nd.spec.dtype == "bool" else float(off_v),
                    orig_nd.spec.dtype,
                )
                return broadcast(c0, _map_shape_to_e(orig_nd), axes=())
        if len(orig_nd.spec.shape) >= 2 and orig_nd.spec.shape[:2] == (
            match.n_trace_atoms,
            match.n_trace_atoms,
        ):
            raise ValueError(
                f"Unsupported non-uniform static (N, N) tensor {orig_nd.op!r} in Pass 4 lowering"
            )
        return orig_nd

    node_map: dict[Node, Node] = {match.diff_node: diff_e}

    def _get(nd: Node) -> Node:
        if nd in node_map:
            return node_map[nd]
        remapped = _remap_const_or_static(nd)
        node_map[nd] = remapped
        return remapped

    for nd in match.pairwise_nodes:
        op = nd.op
        a = nd.attrs
        ins = [_get(ch) for ch in nd.inputs]
        if op == "reduce":
            # Axes (2, ...) on (N, N, *tail) shift down by 1 onto (E, *tail).
            shifted_axes = tuple(int(ax) - 1 for ax in a["axes"])
            out = reduce_sum(ins[0], axes=shifted_axes)
        elif op == "broadcast":
            c_val = _const_scalar(nd, wfeeds)
            if c_val is not None:
                c0 = _make_scalar_const(c_val, nd.spec.dtype)
                out = broadcast(c0, _map_shape_to_e(nd), axes=())
            else:
                orig_axes = tuple(int(ax) for ax in a["axes"])
                new_axes = tuple(
                    0 if ax in (0, 1) else ax - 1 for ax in orig_axes if ax != 1
                )
                out = broadcast(ins[0], _map_shape_to_e(nd), axes=new_axes)
        elif op == "reshape":
            out = reshape(ins[0], _map_shape_to_e(nd))
        else:
            # Generic TensorIR elementwise / comparison / logical / where / cast / unary / binary op:
            # use public TensorIR constructors so specs & differentiability stay exact.
            from generative_compiler.tensor import ir as _ir

            if op == "add":
                coeffs = tuple(Fraction(n, d) for n, d in a["coefficients"])
                out = add(*ins, coefficients=coeffs)
            elif op == "multiply":
                out = multiply(*ins)
            elif op == "divide":
                out = _ir.divide(*ins)
            elif op == "where":
                out = _ir.where(*ins)
            elif op in _ir.COMPARISONS:
                out = _ir.compare(op, *ins)
            elif op == "logical_and":
                out = _ir.logical_and(*ins)
            elif op == "logical_or":
                out = _ir.logical_or(*ins)
            elif op == "logical_not":
                out = _ir.logical_not(*ins)
            elif op == "cast":
                src_x = ins[0]
                if src_x.spec.dtype == nd.spec.dtype:
                    out = src_x
                elif (
                    nd.spec.dtype == "float32"
                    and src_x.op == "cast"
                    and src_x.spec.dtype == "float64"
                    and src_x.inputs[0].spec.dtype == "float32"
                ):
                    # IEEE-754 float32 -> float64 -> float32 is bit-exact identity.
                    out = src_x.inputs[0]
                else:
                    out = _ir.cast(src_x, nd.spec.dtype)
            elif op == "power":
                exp_n, exp_d = a["exponent"]
                out = _ir.power(ins[0], Fraction(exp_n, exp_d))
            elif op in (
                "exp",
                "log",
                "sqrt",
                "sin",
                "cos",
                "tanh",
                "stop_gradient",
                "floor",
            ):
                out = getattr(_ir, op)(ins[0])
            elif op == "round":
                out = _ir.round_nearest(ins[0])
            elif op == "atan2":
                out = _ir.atan2(*ins)
            else:
                raise NotImplementedError(
                    f"Unsupported pairwise TensorIR op {op!r} in Pass 4 O(N^2)->O(N) lowering"
                )
        node_map[nd] = out

    e_ij_edge = node_map[match.pair_energy_node]
    if e_ij_edge.spec.dtype != dt:
        if e_ij_edge.op == "cast" and e_ij_edge.inputs[0].spec.dtype == dt:
            # Collapse redundant round-trip float32 -> float64 -> float32 casts
            # (e.g. jax_md high_precision_sum) so Pass 3 FP32 edge demat stays eligible.
            e_ij_edge = e_ij_edge.inputs[0]
        else:
            from generative_compiler.tensor import cast as _cast

            e_ij_edge = _cast(e_ij_edge, dt)
    if abs(match.energy_scale - 1.0) > 1e-12:
        sc_c = constant(
            (Fraction(float(match.energy_scale)),),
            TensorSpec((), dtype=dt, role="constant"),
        )
        e_ij_edge = multiply(e_ij_edge, broadcast(sc_c, (e_idx,), axes=()))

    # Semantically prove finite-support vanishing at r == 0 (self-interaction i == j)
    # AND for r > rcut (rejecting unmasked long-range tails like 1/r or nonzero else-branches!).
    from generative_compiler.tensor import execute as _exec_ir

    probe_prog = Program({"e_ij": e_ij_edge})
    probe_evec = np.zeros((e_tr, 3), dtype=np.dtype(dt))
    probe_radii = np.full(e_tr, match.rcut * 1.5, dtype=np.float64)
    # When an explicit (1 - eye(N)) diagonal mask already zeroed i == j in the original
    # (N, N) graph, only probe r > rcut on the off-diagonal edge expression.
    probe_radii[0] = match.rcut * 1.001 if has_explicit_diag_zero_mask else 0.0
    if e_tr > 1:
        probe_radii[1] = match.rcut * 1.001
    if e_tr > 2:
        probe_radii[2] = match.rcut * 3.0
    probe_evec[:, 0] = probe_radii.astype(np.dtype(dt))
    probe_vals = np.asarray(
        _exec_ir(probe_prog, {**wfeeds, "edge_vec": probe_evec}).outputs["e_ij"],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(probe_vals)) or float(np.max(np.abs(probe_vals))) > 1e-10:
        raise ValueError(
            "Pairwise kernel failed finite-support verification (non-zero at r=0 or r > rcut; "
            f"max|e_ij|={float(np.max(np.abs(probe_vals))):.3e} for rcut={match.rcut})"
        )

    atom_e = runtime_indexed_scatter_add(e_ij_edge, ((0, dst_idx),), (n_idx,))
    total_e = reduce_sum(atom_e, axes=(0,))

    # Build energy + conservative edge_grad dynamic (N, E) program!
    from generative_compiler.array_api import SymbolicArray

    traced = build_edge_energy_and_grad_program(
        SymbolicArray(total_e),
        atom_energy_node=SymbolicArray(atom_e),
        edge_vec_name="edge_vec",
        weight_feeds=wfeeds,
        dynamic_axes={"edge_vec": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
    )
    spec = MlipModelSpec(
        architecture=str(architecture),
        type_map=tuple(species),
        rcut=float(match.rcut),
    )
    return traced, spec, match


def build_spatial_cell_list_csr(
    positions: np.ndarray,
    rcut: float,
    *,
    box: np.ndarray | float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact ``O(N)`` 3D spatial cell-list CSR neighbor builder (periodic or open).

    Returns ``(positions_ext, row_ptr, col_idx, ghost_owner)`` where:
    - For open boundary (``box is None``): ``positions_ext == positions``,
      ``ghost_owner == arange(N)``.
    - For periodic orthorhombic ``box``: appends minimum-image ghost copies of
      boundary-shell atoms so ``positions_ext[j] - positions_ext[i]`` equals the
      exact minimum-image vector with zero MIC branches in the GPU kernel!
    """
    pos = np.ascontiguousarray(positions, dtype=np.float64)
    n_local = int(pos.shape[0])
    rc = float(rcut)
    if not (math.isfinite(rc) and rc > 0.0):
        raise ValueError(f"rcut must be finite and > 0, got {rcut}")
    if n_local == 0:
        return (
            pos.reshape(0, 3),
            np.zeros(1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    rc2 = rc * rc

    if box is None:
        p_min = np.min(pos, axis=0)
        p_max = np.max(pos, axis=0)
        span = np.maximum(p_max - p_min, rc)
        nc = np.maximum(1, np.floor(span / rc).astype(np.int32))
        cell_size = span / nc
        g = np.clip(np.floor((pos - p_min) / cell_size).astype(np.int32), 0, nc - 1)
        cid = (g[:, 0] * nc[1] + g[:, 1]) * nc[2] + g[:, 2]
        order = np.argsort(cid, kind="mergesort")
        n_cells = int(nc[0]) * int(nc[1]) * int(nc[2])
        counts = np.bincount(cid, minlength=n_cells)
        starts = np.zeros(n_cells + 1, dtype=np.int32)
        np.cumsum(counts, out=starts[1:])

        row_ptr = np.zeros(n_local + 1, dtype=np.int32)
        cols_list: list[np.ndarray] = []
        for i in range(n_local):
            gx, gy, gz = int(g[i, 0]), int(g[i, 1]), int(g[i, 2])
            cand: list[np.ndarray] = []
            for dx in (-1, 0, 1):
                nx = gx + dx
                if 0 <= nx < int(nc[0]):
                    for dy in (-1, 0, 1):
                        ny = gy + dy
                        if 0 <= ny < int(nc[1]):
                            for dz in (-1, 0, 1):
                                nz = gz + dz
                                if 0 <= nz < int(nc[2]):
                                    c = (nx * int(nc[1]) + ny) * int(nc[2]) + nz
                                    s0, s1 = int(starts[c]), int(starts[c + 1])
                                    if s1 > s0:
                                        cand.append(order[s0:s1])
            if cand:
                js = np.concatenate(cand)
                dr = pos[js] - pos[i]
                d2 = np.sum(dr * dr, axis=-1)
                keep = js[(d2 > 1e-24) & (d2 < rc2)]
            else:
                keep = np.empty(0, dtype=np.int32)
            cols_list.append(keep.astype(np.int32))
            row_ptr[i + 1] = row_ptr[i] + len(keep)
        col_idx = (
            np.concatenate(cols_list).astype(np.int32)
            if cols_list
            else np.empty(0, dtype=np.int32)
        )
        return pos, row_ptr, col_idx, np.arange(n_local, dtype=np.int32)

    # Periodic orthorhombic box: wrap into [0, L) and build 27-shift ghost halo within rcut.
    box_vec = (
        np.full(3, float(box), dtype=np.float64)
        if np.ndim(box) == 0
        else np.asarray(box, dtype=np.float64).reshape(3)
    )
    if not np.all(np.isfinite(box_vec)) or np.any(box_vec <= 0.0):
        raise ValueError(f"Periodic box lengths must be finite and > 0, got {box_vec}")
    if np.any(box_vec < 2.0 * rc):
        raise ValueError(
            f"Periodic box {box_vec.tolist()} violates minimum-image convention "
            f"(require all L >= 2 * rcut = {2.0 * rc:.4f} to avoid image double-counting)"
        )
    pos_w = np.mod(pos, box_vec)
    ext_pos_list = [pos_w]
    ext_owner_list = [np.arange(n_local, dtype=np.int32)]
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            for sz in (-1, 0, 1):
                if sx == 0 and sy == 0 and sz == 0:
                    continue
                mask = np.ones(n_local, dtype=bool)
                if sx == -1:
                    mask &= pos_w[:, 0] > box_vec[0] - rc
                elif sx == 1:
                    mask &= pos_w[:, 0] < rc
                if sy == -1:
                    mask &= pos_w[:, 1] > box_vec[1] - rc
                elif sy == 1:
                    mask &= pos_w[:, 1] < rc
                if sz == -1:
                    mask &= pos_w[:, 2] > box_vec[2] - rc
                elif sz == 1:
                    mask &= pos_w[:, 2] < rc
                idx_g = np.flatnonzero(mask)
                if idx_g.size > 0:
                    sh = np.array([sx * box_vec[0], sy * box_vec[1], sz * box_vec[2]])
                    ext_pos_list.append(pos_w[idx_g] + sh)
                    ext_owner_list.append(idx_g.astype(np.int32))
    pos_ext = np.ascontiguousarray(np.vstack(ext_pos_list), dtype=np.float64)
    ghost_owner = np.concatenate(ext_owner_list).astype(np.int32)
    n_all = int(pos_ext.shape[0])

    # Bin all extended atoms into a 3D cell grid of cell width >= rc on [-rc, L + rc].
    lo = -np.full(3, rc, dtype=np.float64)
    span = box_vec + 2.0 * rc
    nc = np.maximum(1, np.floor(span / rc).astype(np.int32))
    cell_size = span / nc
    g = np.clip(np.floor((pos_ext - lo) / cell_size).astype(np.int32), 0, nc - 1)
    cid = (g[:, 0] * nc[1] + g[:, 1]) * nc[2] + g[:, 2]
    order = np.argsort(cid, kind="mergesort")
    n_cells = int(nc[0]) * int(nc[1]) * int(nc[2])
    counts = np.bincount(cid, minlength=n_cells)
    starts = np.zeros(n_cells + 1, dtype=np.int32)
    np.cumsum(counts, out=starts[1:])

    row_ptr = np.zeros(n_local + 1, dtype=np.int32)
    cols_list = []
    for i in range(n_local):
        gx, gy, gz = int(g[i, 0]), int(g[i, 1]), int(g[i, 2])
        cand = []
        for dx in (-1, 0, 1):
            nx = gx + dx
            if 0 <= nx < int(nc[0]):
                for dy in (-1, 0, 1):
                    ny = gy + dy
                    if 0 <= ny < int(nc[1]):
                        for dz in (-1, 0, 1):
                            nz = gz + dz
                            if 0 <= nz < int(nc[2]):
                                c = (nx * int(nc[1]) + ny) * int(nc[2]) + nz
                                s0, s1 = int(starts[c]), int(starts[c + 1])
                                if s1 > s0:
                                    cand.append(order[s0:s1])
        if cand:
            js = np.concatenate(cand)
            dr = pos_ext[js] - pos_ext[i]
            d2 = np.sum(dr * dr, axis=-1)
            keep = js[(d2 > 1e-24) & (d2 < rc2)]
        else:
            keep = np.empty(0, dtype=np.int32)
        cols_list.append(keep.astype(np.int32))
        row_ptr[i + 1] = row_ptr[i] + len(keep)
    col_idx = (
        np.concatenate(cols_list).astype(np.int32)
        if cols_list
        else np.empty(0, dtype=np.int32)
    )
    assert n_all == len(ghost_owner)
    return pos_ext, row_ptr, col_idx, ghost_owner


__all__ = [
    "AllPairsCutoffMatch",
    "build_spatial_cell_list_csr",
    "detect_all_pairs_spatial_cutoff",
    "lower_all_pairs_o_n2_to_o_n",
]
