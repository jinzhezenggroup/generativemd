"""Graph-folding, auto-tabulation, and energy/force program builders for traced MLIPs."""

from __future__ import annotations

import math
import typing
from dataclasses import replace
from fractions import Fraction

import numpy as np
from generative_compiler.array_api import namespace as ns
from generative_compiler.tensor import (
    Index,
    Program,
    TensorSpec,
    ad_program,
    execute,
    optimize,
    transpose_program,
)
from generative_compiler.tensor import ir as tensor_ir
from generative_compiler.tensor.linear_map_push import (
    push_linear_maps,
)
from generative_compiler.tensor.moment_contraction_push import (
    push_post_aggregation_moment_contractions,
)
from generative_compiler.tensor.optimize import (
    _prune_ad_zero_branches,
    fold_static_weight_subgraphs,
    prune_ad_zero_branches,  # noqa: F401
)

from .array_api_trace import ArrayApiTracer, TracedMlipProgram

if typing.TYPE_CHECKING:
    import builtins

    from generative_compiler.array_api.array import SymbolicArray


def build_energy_and_forces_program(
    energy_node: SymbolicArray,
    *,
    coords_name: str = "coords",
    weight_feeds: typing.Mapping[str, np.ndarray],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]],
    symbol_order: typing.Sequence[str],
    allow_external_mask_where: builtins.bool = True,
    allow_comparison_where: builtins.bool = True,
) -> TracedMlipProgram:
    """Apply TensorIR reverse-mode AD to derive conservative forces ``F = -dE/dR``."""
    primal = Program({"energy": energy_node.node})
    reverse = transpose_program(
        primal,
        ("energy",),
        inputs=(coords_name,),
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    rev_prog = reverse.program
    rev_inputs = {nd.attrs["name"]: nd for nd in rev_prog.nodes if nd.op == "input"}
    rebuilt_primal = ad_program._rebuild(
        primal,
        {
            nd: rev_inputs[nd.attrs["name"]]
            for nd in primal.nodes
            if nd.op == "input" and nd.attrs["name"] in rev_inputs
        },
    )
    grad_out_name = next(
        gen for gen, orig in reverse.output_map.items() if orig == coords_name
    )
    seed_name = next(iter(reverse.input_map))
    grad_coords = rev_prog.outputs[grad_out_name]
    # Conservative force F = -dE/dR
    forces = tensor_ir.add(grad_coords, coefficients=(Fraction(-1),))
    # If the primal energy is linear in coords (e.g. mean(x) or sum(x)),
    # grad_coords is built purely from broadcasts/constants with no unreduced
    # symbolic axis binding. Anchor its shape to coords via an exact +0.0 term
    # so dynamic lowering binds forces to coords' dynamic axes without guessing
    # from trace extents.
    coords_node = rev_inputs.get(coords_name)
    if coords_node is not None and dynamic_axes.get(coords_name):

        def _is_broadcast_or_const_only(nd: tensor_ir.Node) -> builtins.bool:
            if nd.op in ("broadcast", "constant"):
                return True
            if nd.op in (
                "add",
                "cast",
                "stop_gradient",
                "transpose",
                "reshape",
                "slice",
            ):
                return bool(nd.inputs) and all(
                    _is_broadcast_or_const_only(ch) for ch in nd.inputs
                )
            return False

        if _is_broadcast_or_const_only(grad_coords):
            zero_c = tensor_ir.broadcast(
                tensor_ir.constant(
                    Fraction(0),
                    TensorSpec(dtype=coords_node.spec.dtype, role="constant"),
                ),
                coords_node.spec.indices,
                (),
            )
            zero_anchor = tensor_ir.add(
                tensor_ir.multiply(tensor_ir.stop_gradient(coords_node), zero_c),
                zero_c,
            )
            forces = tensor_ir.add(forces, zero_anchor)
    combined = optimize(
        Program(
            {"energy": rebuilt_primal.outputs["energy"], "forces": forces},
            tuple(dict.fromkeys((*rebuilt_primal.nodes, *rev_prog.nodes, forces))),
        )
    )
    live_inputs = {nd.attrs["name"] for nd in combined.nodes if nd.op == "input"}
    feeds = {k: v for k, v in weight_feeds.items() if k in live_inputs}
    if seed_name in live_inputs:
        feeds[seed_name] = np.array(
            1.0, dtype=np.dtype(rebuilt_primal.outputs["energy"].spec.dtype)
        )
    dyn_live = {k: dict(v) for k, v in dynamic_axes.items() if k in live_inputs}
    return TracedMlipProgram(
        program=combined,
        weight_feeds=feeds,
        dynamic_axes=dyn_live,
        symbol_order=tuple(symbol_order),
        seed_input_name=seed_name,
    )


def build_hvp_program(
    traced: TracedMlipProgram,
    *,
    coords_name: str = "coords",
    forces_name: str = "forces",
    hvp_output_name: str = "hvp",
    allow_external_mask_where: builtins.bool = True,
    allow_comparison_where: builtins.bool = True,
) -> TracedMlipProgram:
    """Derive an analytic Hessian-vector product ``H v = -dF/dR · v`` via forward-over-reverse AD.

    Linearizes the reverse-mode conservative forces program with respect to
    ``coords_name`` along tangent input ``d_<coords_name>`` (default ``d_coords``).
    The resulting program reuses the exact same model weight names as ``traced``
    so exported CPU/WASM and WebGPU HVP bundles share ``weights.bin`` with zero
    duplicate weight storage.
    """
    ef = traced.program
    if forces_name not in ef.outputs:
        raise ValueError(
            f"Traced MLIP program is missing required output {forces_name!r}"
        )
    forces_prog = Program({forces_name: ef.outputs[forces_name]}, ef.definitions)
    coords_replacements = {
        nd: tensor_ir.input_tensor(
            nd.attrs["name"], replace(nd.spec, differentiable=True)
        )
        for nd in forces_prog.nodes
        if nd.op == "input" and nd.attrs["name"] == coords_name
    }
    if not coords_replacements:
        raise ValueError(
            f"Traced MLIP program has no live {coords_name!r} input for HVP differentiation"
        )
    forces_prog = ad_program._rebuild(forces_prog, coords_replacements)
    jvp = ad_program.linearize(
        forces_prog,
        (coords_name,),
        outputs=(forces_name,),
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    d_forces_name = f"{ad_program.TANGENT_PREFIX}{forces_name}"
    tangent_name = f"{ad_program.TANGENT_PREFIX}{coords_name}"
    # Since F = -dE/dR, H·v = (d^2 E / dR^2)·v = -dF/dR·v = -d_forces.
    hvp_node = tensor_ir.add(
        jvp.program.outputs[d_forces_name], coefficients=(Fraction(-1),)
    )
    jvp_inputs = {nd.attrs["name"]: nd for nd in jvp.program.nodes if nd.op == "input"}
    tangent_node = jvp_inputs.get(tangent_name)
    if tangent_node is not None and traced.dynamic_axes.get(coords_name):

        def _is_broadcast_or_const_only(nd: tensor_ir.Node) -> builtins.bool:
            if nd.op in ("broadcast", "constant"):
                return True
            if nd.op in (
                "add",
                "cast",
                "stop_gradient",
                "transpose",
                "reshape",
                "slice",
            ):
                return bool(nd.inputs) and all(
                    _is_broadcast_or_const_only(ch) for ch in nd.inputs
                )
            return False

        if _is_broadcast_or_const_only(hvp_node):
            zero_c = tensor_ir.broadcast(
                tensor_ir.constant(
                    Fraction(0),
                    TensorSpec(dtype=tangent_node.spec.dtype, role="constant"),
                ),
                tangent_node.spec.indices,
                (),
            )
            zero_anchor = tensor_ir.add(
                tensor_ir.multiply(tensor_ir.stop_gradient(tangent_node), zero_c),
                zero_c,
            )
            hvp_node = tensor_ir.add(hvp_node, zero_anchor)

    opt_hvp = optimize(
        Program(
            {hvp_output_name: hvp_node},
            tuple(dict.fromkeys((*jvp.program.nodes, hvp_node))),
        )
    )
    live_inputs = {nd.attrs["name"] for nd in opt_hvp.nodes if nd.op == "input"}
    hvp_feeds = {k: v for k, v in traced.weight_feeds.items() if k in live_inputs}
    hvp_dyn = {k: dict(v) for k, v in traced.dynamic_axes.items() if k in live_inputs}
    if tangent_name in live_inputs and coords_name in traced.dynamic_axes:
        hvp_dyn[tangent_name] = dict(traced.dynamic_axes[coords_name])
    return TracedMlipProgram(
        program=opt_hvp,
        weight_feeds=hvp_feeds,
        dynamic_axes=hvp_dyn,
        symbol_order=traced.symbol_order,
        seed_input_name=traced.seed_input_name,
        spec=traced.spec,
    )


def tabulate_1d_subprogram(
    fn: typing.Callable[[ArrayApiTracer, SymbolicArray], SymbolicArray],
    *,
    lower: float,
    upper: float,
    step: float,
    dtype: str = "float32",
    lower_eval_eps: float = 0.0,
) -> tuple[np.ndarray, Fraction, Fraction]:
    """Tabulate a 1D Array-API function ``r -> y(r)`` into exact Cubic Hermite coefficients.

    Traces ``fn`` through :class:`ArrayApiTracer` over the ``M + 1`` knot grid
    ``r_k = lower + k * step`` and applies TensorIR forward-mode AD
    (:func:`ad_program.linearize`) to obtain machine-exact ``(y(r_k), dy/dr(r_k))``
    with zero external autodiff dependency and zero finite-difference noise.

    Returns
    -------
    coeffs
        Array of shape ``(M, W, 4)`` in ``dtype`` holding ``(a0, a1, a2, a3)``
        for each interval ``[r_m, r_{m+1}]`` with local coordinate ``dt in [0, 1]``.
    lower_frac
        Exact rational ``lower`` coordinate.
    inv_step_frac
        Exact rational ``1 / step``.
    """
    if step <= 0.0 or upper <= lower:
        raise ValueError(
            f"invalid 1D tabulation interval [{lower}, {upper}] step={step}"
        )
    n_intervals = round((upper - lower) / step)
    if n_intervals < 1:
        raise ValueError("tabulate_1d_subprogram requires at least 1 interval")
    # Use exact rational spacing so lower + M / inv_step == upper exactly.
    step_frac = Fraction(upper - lower).limit_denominator(10_000_000) / n_intervals
    lower_frac = Fraction(lower).limit_denominator(10_000_000)
    inv_step_frac = Fraction(1, 1) / step_frac
    h = float(step_frac)
    n_knots = n_intervals + 1
    knots = np.linspace(
        float(lower_frac),
        float(lower_frac) + n_intervals * h,
        n_knots,
        dtype=np.float64,
    )
    if lower_eval_eps > 0.0:
        knots = np.maximum(knots, float(lower_frac) + float(lower_eval_eps))

    tracer = ArrayApiTracer(weight_min_elements=1)
    r_sym = tracer.register_input("r", (n_knots,), dtype=dtype, differentiable=True)
    with tracer.activate():
        y_sym = fn(tracer, r_sym)
    if y_sym.ndim != 2 or y_sym.shape[0] != n_knots:
        raise ValueError(
            f"tabulate_1d_subprogram expects output shape ({n_knots}, W), got {y_sym.shape}"
        )

    primal = optimize(Program({"y": y_sym.node}))
    jvp = ad_program.linearize(
        primal,
        ("r",),
        outputs=("y",),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    d_r_name = f"{ad_program.TANGENT_PREFIX}r"
    d_y_name = f"{ad_program.TANGENT_PREFIX}y"
    np_dt = np.dtype(dtype)
    feeds: dict[str, np.ndarray] = {
        "r": knots.astype(np_dt),
        d_r_name: np.ones((n_knots,), dtype=np_dt),
    }
    live_inputs = {nd.attrs["name"] for nd in jvp.program.nodes if nd.op == "input"}
    for name, arr in tracer.weights.items():
        if name in live_inputs:
            feeds[name] = arr
    primal_feeds = {
        k: v
        for k, v in feeds.items()
        if k in {nd.attrs["name"] for nd in primal.nodes if nd.op == "input"}
    }
    y_vals = np.asarray(execute(primal, primal_feeds).outputs["y"], dtype=np.float64)
    dy_vals = np.asarray(
        execute(jvp.program, feeds).outputs[d_y_name], dtype=np.float64
    )

    # Exact Cubic Hermite coefficients on dt = (r - r_m) / h in [0, 1].
    y0 = y_vals[:-1]
    y1 = y_vals[1:]
    dy0 = dy_vals[:-1]
    dy1 = dy_vals[1:]
    a0 = y0
    a1 = h * dy0
    a2 = 3.0 * (y1 - y0) - h * (2.0 * dy0 + dy1)
    a3 = 2.0 * (y0 - y1) + h * (dy0 + dy1)
    coeffs = np.stack((a0, a1, a2, a3), axis=-1).astype(np_dt, copy=False)
    return np.ascontiguousarray(coeffs), lower_frac, inv_step_frac


def _extract_positive_constant_scalar(
    nd: tensor_ir.Node,
    weight_feeds: typing.Mapping[str, np.ndarray] | None = None,
    *,
    exclude_names: typing.Iterable[str] = (),
) -> float | None:
    """Return the positive float value of a scalar/broadcast constant node, if any."""
    excluded = frozenset(exclude_names)
    cur = nd
    while cur.op in ("broadcast", "reshape", "cast", "stop_gradient") and cur.inputs:
        cur = cur.inputs[0]
    if cur.op == "constant":
        vals = cur.attrs.get("values")
        val = (
            vals[0]
            if isinstance(vals, tuple) and len(vals) == 1
            else cur.attrs.get("value")
        )
        if val is not None:
            try:
                if isinstance(val, tuple):
                    if len(val) != 2:
                        return None
                    fval = float(val[0]) / float(val[1])
                else:
                    fval = float(val)
                if math.isfinite(fval) and fval > 0.0:
                    return fval
            except (TypeError, ValueError, ZeroDivisionError):
                return None
    if (
        cur.op == "input"
        and not cur.spec.differentiable
        and weight_feeds is not None
        and cur.attrs["name"] in weight_feeds
        and cur.attrs["name"] not in excluded
    ):
        arr = np.asarray(weight_feeds[cur.attrs["name"]])
        if arr.size == 1:
            try:
                fval = float(arr.reshape(()).item())
                if math.isfinite(fval) and fval > 0.0:
                    return fval
            except (TypeError, ValueError):
                return None
    return None


def _tabulate_single_1d_root(
    program: Program,
    weight_feeds: typing.Mapping[str, np.ndarray],
    *,
    root_node: tensor_ir.Node,
    e_space: typing.Any,
    e_ext: int,
    upper_bound: float,
    spline_step: float,
    lower_eval_eps: float,
    require_einsum: builtins.bool = False,
    exclude_names: typing.Iterable[str] = (),
) -> tuple[Program, dict[str, np.ndarray], builtins.bool]:
    """Tabulate the maximal pure-1D subgraph rooted at bounded scalar ``root_node``."""
    r_dtype = root_node.spec.dtype
    if r_dtype not in ("float32", "float64"):
        return program, dict(weight_feeds), False

    excluded = frozenset(exclude_names)
    weight_names = set(weight_feeds.keys()) - excluded
    static_nodes: set[tensor_ir.Node] = set()
    for nd in program.nodes:
        if (
            nd.op == "constant"
            or (
                nd.op == "input"
                and nd.attrs["name"] in weight_names
                and not nd.spec.differentiable
            )
            or (nd.inputs and all(ch in static_nodes for ch in nd.inputs))
        ):
            static_nodes.add(nd)

    forbidden_ops = {
        "input",
        "constant",
        "scatter_add",
        "scatter_max",
        "runtime_take",
        "runtime_indexed_select",
        "runtime_indexed_scatter_add",
        "cubic_spline_1d",
    }

    pure_1d: set[tensor_ir.Node] = {root_node}
    trivial_from_r: set[tensor_ir.Node] = {root_node}
    has_heavy_op: set[tensor_ir.Node] = set()
    has_einsum_op: set[tensor_ir.Node] = set()
    heavy_ops = {"einsum", "exp", "expm1", "sin", "cos", "tanh", "log", "log1p", "pow"}

    for nd in program.nodes:
        if nd == root_node or nd.op in forbidden_ops or not nd.inputs:
            continue
        if not all(ch in pure_1d or ch in static_nodes for ch in nd.inputs):
            continue
        if not any(ch in pure_1d for ch in nd.inputs):
            continue
        if not nd.spec.indices or int(nd.spec.shape[0]) != e_ext:
            continue
        if any(idx.space == e_space for idx in nd.spec.indices[1:]):
            continue
        pure_1d.add(nd)
        if nd.op in ("reshape", "broadcast", "slice", "cast", "stop_gradient") and all(
            ch in trivial_from_r or ch in static_nodes for ch in nd.inputs
        ):
            trivial_from_r.add(nd)
        if nd.op in heavy_ops or any(ch in has_heavy_op for ch in nd.inputs):
            has_heavy_op.add(nd)
        if nd.op == "einsum" or any(ch in has_einsum_op for ch in nd.inputs):
            has_einsum_op.add(nd)

    consumers: dict[tensor_ir.Node, list[tensor_ir.Node]] = {
        nd: [] for nd in program.nodes
    }
    for nd in program.nodes:
        for ch in nd.inputs:
            if ch in consumers:
                consumers[ch].append(nd)
    out_set = set(program.outputs.values())

    qualifying = has_einsum_op if require_einsum else has_heavy_op
    boundaries: list[tensor_ir.Node] = []
    for nd in program.nodes:
        if nd not in pure_1d or nd in trivial_from_r or nd not in qualifying:
            continue
        if nd.spec.dtype not in ("float32", "float64"):
            continue
        if nd in out_set or any(c not in pure_1d for c in consumers[nd]):
            boundaries.append(nd)

    if not boundaries:
        return program, dict(weight_feeds), False

    n_int = max(1, math.ceil(upper_bound / spline_step)) + 1
    upper = n_int * spline_step
    step_frac = Fraction(upper).limit_denominator(10_000_000) / n_int
    inv_step_frac = Fraction(1, 1) / step_frac
    h = float(step_frac)
    n_knots = n_int + 1
    knots = np.linspace(0.0, n_int * h, n_knots, dtype=np.float64)
    if lower_eval_eps > 0.0:
        knots = np.maximum(knots, float(lower_eval_eps))

    g_space = ns._generic_space(n_knots)
    r_grid_idx = Index(root_node.spec.indices[0].name, g_space)
    r_grid_spec = TensorSpec(
        (r_grid_idx, *root_node.spec.indices[1:]),
        dtype=r_dtype,
        role="parameter",
        differentiable=True,
    )
    r_grid_in = tensor_ir.input_tensor("_tab_r", r_grid_spec)

    def _remap_spec(sp: TensorSpec) -> TensorSpec:
        if sp.indices and (sp.indices[0].space == e_space or int(sp.shape[0]) == e_ext):
            new_idxs = (Index(sp.indices[0].name, g_space), *sp.indices[1:])
        else:
            new_idxs = sp.indices
        return TensorSpec(
            new_idxs,
            dtype=sp.dtype,
            representation=sp.representation,
            role=sp.role,
            differentiable=sp.differentiable,
        )

    def _clone_remapped(
        nd: tensor_ir.Node, new_in: tuple[tensor_ir.Node, ...]
    ) -> tensor_ir.Node:
        remapped_spec = _remap_spec(nd.spec)
        if nd.op == "constant":
            return tensor_ir.constant(nd.attrs["value"], remapped_spec)
        attrs = nd.attributes
        if nd.op == "slice":
            rngs = nd.attrs.get("ranges")
            if rngs and len(rngs) > 0 and rngs[0] == (0, e_ext):
                new_rngs = ((0, n_knots), *rngs[1:])
                attrs = tuple((k, new_rngs if k == "ranges" else v) for k, v in attrs)
        inferred = tensor_ir._infer(nd.op, new_in, dict(attrs), remapped_spec)
        return tensor_ir.Node(nd.op, new_in, inferred, attrs)

    clone_map: dict[tensor_ir.Node, tensor_ir.Node] = {root_node: r_grid_in}
    for nd in program.nodes:
        if nd == root_node:
            continue
        if nd in static_nodes:
            has_remapped_in = any(clone_map.get(ch, ch) is not ch for ch in nd.inputs)
            is_edge_bc = (
                nd.op in ("broadcast", "constant")
                and nd.spec.indices
                and (
                    nd.spec.indices[0].space == e_space
                    or int(nd.spec.shape[0]) == e_ext
                )
                and not any(
                    ch.spec.indices
                    and (
                        ch.spec.indices[0].space == e_space
                        or int(ch.spec.shape[0]) == e_ext
                    )
                    for ch in nd.inputs
                )
            )
            if has_remapped_in or is_edge_bc:
                new_in = tuple(clone_map[ch] for ch in nd.inputs)
                clone_map[nd] = _clone_remapped(nd, new_in)
            else:
                clone_map[nd] = nd
            continue
        if nd not in pure_1d:
            continue
        new_in = tuple(clone_map[ch] for ch in nd.inputs)
        clone_map[nd] = _clone_remapped(nd, new_in)

    flat_parts: list[tensor_ir.Node] = []
    part_widths: list[int] = []
    for bnd in boundaries:
        c_nd = clone_map[bnd]
        if c_nd.spec.dtype != r_dtype:
            c_nd = tensor_ir.cast(c_nd, r_dtype)
        width = math.prod(int(d) for d in bnd.spec.shape[1:])
        part_widths.append(width)
        flat_spec = TensorSpec(
            (Index("axis_0", g_space), Index("axis_1", ns._generic_space(width))),
            dtype=r_dtype,
            role=c_nd.spec.role,
            differentiable=c_nd.spec.differentiable,
        )
        flat_parts.append(
            c_nd
            if c_nd.spec.shape == (n_knots, width)
            else tensor_ir.reshape(c_nd, flat_spec.indices)
        )

    concat_out = (
        flat_parts[0]
        if len(flat_parts) == 1
        else tensor_ir.concat(
            tuple(flat_parts),
            axis=1,
            index=Index("axis_1", ns._generic_space(sum(part_widths))),
        )
    )
    sub_primal = optimize(Program({"y": concat_out}))
    try:
        jvp = ad_program.linearize(
            sub_primal,
            ("_tab_r",),
            outputs=("y",),
            allow_external_mask_where=True,
            allow_comparison_where=True,
        )
        d_r_name = f"{ad_program.TANGENT_PREFIX}_tab_r"
        d_y_name = f"{ad_program.TANGENT_PREFIX}y"
        np_dt = np.dtype(r_dtype)
        r_feed = knots.astype(np_dt).reshape(r_grid_spec.shape)
        dr_feed = np.ones(r_grid_spec.shape, dtype=np_dt)
        jvp_in = {nd.attrs["name"] for nd in jvp.program.nodes if nd.op == "input"}
        primal_in = {nd.attrs["name"] for nd in sub_primal.nodes if nd.op == "input"}
        feeds_jvp: dict[str, np.ndarray] = {"_tab_r": r_feed, d_r_name: dr_feed}
        feeds_p: dict[str, np.ndarray] = {"_tab_r": r_feed}
        for k, v in weight_feeds.items():
            if k in jvp_in:
                feeds_jvp[k] = v
            if k in primal_in:
                feeds_p[k] = v
        y_vals = np.asarray(execute(sub_primal, feeds_p).outputs["y"], dtype=np.float64)
        dy_vals = np.asarray(
            execute(jvp.program, feeds_jvp).outputs[d_y_name], dtype=np.float64
        )
    except (KeyError, NotImplementedError, RuntimeError, TypeError, ValueError):
        return program, dict(weight_feeds), False

    if not (np.all(np.isfinite(y_vals)) and np.all(np.isfinite(dy_vals))):
        return program, dict(weight_feeds), False

    y0, y1 = y_vals[:-1], y_vals[1:]
    dy0, dy1 = dy_vals[:-1], dy_vals[1:]
    a0 = y0
    a1 = h * dy0
    a2 = 3.0 * (y1 - y0) - h * (2.0 * dy0 + dy1)
    a3 = 2.0 * (y0 - y1) + h * (dy0 + dy1)
    coeffs = np.ascontiguousarray(
        np.stack((a0, a1, a2, a3), axis=-1).astype(np.dtype(r_dtype), copy=False)
    )

    feeds_out = dict(weight_feeds)
    used_names = (
        set(feeds_out.keys())
        | excluded
        | {nd.attrs["name"] for nd in program.nodes if nd.op == "input"}
    )
    spl_name = "w_auto_rad_spline"
    idx_suffix = 0
    while spl_name in used_names:
        idx_suffix += 1
        spl_name = f"w_auto_rad_spline_{idx_suffix}"
    feeds_out[spl_name] = coeffs

    w_spl = tensor_ir.input_tensor(
        spl_name,
        TensorSpec(
            ns._generic_indices(tuple(int(d) for d in coeffs.shape)),
            dtype=r_dtype,
            role="input",
            differentiable=False,
        ),
    )
    r_1d = (
        root_node
        if len(root_node.spec.indices) == 1
        else tensor_ir.reshape(root_node, (root_node.spec.indices[0],))
    )
    spl_node = tensor_ir.cubic_spline_1d(
        r_1d, w_spl, Fraction(0), inv_step_frac, deriv=0
    )

    repl_bnd: dict[tensor_ir.Node, tensor_ir.Node] = {}
    off = 0
    for bnd, w_i in zip(boundaries, part_widths, strict=True):
        if len(boundaries) == 1:
            sl = spl_node
        else:
            sl = tensor_ir.slice_tensor(spl_node, ((0, e_ext), (off, off + w_i)))
        off += w_i
        if sl.spec.indices != bnd.spec.indices:
            sl = tensor_ir.reshape(sl, bnd.spec.indices)
        if sl.spec.dtype != bnd.spec.dtype:
            sl = tensor_ir.cast(sl, bnd.spec.dtype)
        repl_bnd[bnd] = sl

    rebuilt: dict[tensor_ir.Node, tensor_ir.Node] = {}
    for nd in program.nodes:
        if nd in repl_bnd:
            rebuilt[nd] = repl_bnd[nd]
            continue
        new_in = tuple(rebuilt[ch] for ch in nd.inputs)
        if new_in == nd.inputs:
            rebuilt[nd] = nd
        else:
            spec = tensor_ir._infer(nd.op, new_in, nd.attrs, nd.spec)
            rebuilt[nd] = tensor_ir.Node(nd.op, new_in, spec, nd.attributes)

    tab_prog = optimize(
        Program({name: rebuilt[nd] for name, nd in program.outputs.items()})
    )
    live_in = {nd.attrs["name"] for nd in tab_prog.nodes if nd.op == "input"}
    feeds_live = {k: v for k, v in feeds_out.items() if k in live_in}
    return tab_prog, feeds_live, True


def auto_tabulate_1d_radial_subgraphs(
    program: Program,
    weight_feeds: typing.Mapping[str, np.ndarray],
    *,
    rcut: float,
    spline_step: float = 0.01,
    edge_vec_name: str = "edge_vec",
    lower_eval_eps: float = 1e-6,
    exclude_names: typing.Iterable[str] = (),
) -> tuple[Program, dict[str, np.ndarray]]:
    """Model-agnostic TensorIR pass tabulating bounded 1D radial trunks into ``cubic_spline_1d``.

    Detects:
    1. The scalar distance ``r = sqrt(sum(edge_vec^2) [+ eps])`` on ``[0, rcut]``.
    2. Piecewise-clamped distance nodes derived from ``r`` (e.g. ``maximum(r, floor)``
       or ``where(r < floor, floor, r)`` with ``floor <= rcut``) feeding 1D MLPs
       on ``[0, rcut]``.
    3. Rational-compressed nonnegative edge coordinates ``s = u / (c + u)``
       (``c > 0``, strictly bounded in ``[0, 1]``) feeding 1D MLPs.

    Computes exact values and TensorIR forward-mode derivatives ``dy/dx`` on the
    uniform grid and replaces each pure-1D boundary with slices of a
    ``cubic_spline_1d`` node.

    Inputs named in ``exclude_names`` or marked ``differentiable=True`` (and
    any subgraph depending on them) are treated as dynamic runtime inputs and
    are never baked into static spline tables or constant scalar denominators.
    """
    if rcut <= 0.0 or spline_step <= 0.0:
        return program, dict(weight_feeds)

    def _find_edge_and_r(
        prog: Program,
    ) -> tuple[tensor_ir.Node | None, typing.Any, int, list[tensor_ir.Node]]:
        ev = next(
            (
                nd
                for nd in prog.nodes
                if nd.op == "input" and nd.attrs["name"] == edge_vec_name
            ),
            None,
        )
        if ev is None or len(ev.spec.indices) != 2:
            return None, None, 0, []
        es = ev.spec.indices[0].space
        ee = int(ev.spec.shape[0])
        r_nodes_found: list[tensor_ir.Node] = []
        sq: set[tensor_ir.Node] = set()
        ssq: set[tensor_ir.Node] = set()
        for nd in prog.nodes:
            if (
                nd.op == "multiply"
                and len(nd.inputs) == 2
                and nd.inputs[0] == ev
                and nd.inputs[1] == ev
            ) or (
                nd.op == "pow"
                and len(nd.inputs) == 1
                and nd.inputs[0] == ev
                and nd.attrs.get("exponent") == (2, 1)
            ):
                sq.add(nd)
            elif (
                nd.op == "reduce"
                and nd.attrs.get("op", "sum") == "sum"
                and nd.inputs
                and nd.inputs[0] in sq
                and nd.spec.shape in ((ee,), (ee, 1))
            ) or (
                nd.op in ("add", "reshape", "maximum", "where", "cast")
                and nd.spec.shape in ((ee,), (ee, 1))
                and any(ch in ssq for ch in nd.inputs)
                and all(
                    ch in ssq or ch.op in ("constant", "broadcast") for ch in nd.inputs
                )
            ):
                ssq.add(nd)
            elif (
                nd.op in ("sqrt", "pow")
                and nd.inputs
                and nd.inputs[0] in ssq
                and nd.spec.shape in ((ee,), (ee, 1))
                and (nd.op == "sqrt" or nd.attrs.get("exponent") == (1, 2))
            ):
                r_nodes_found.append(nd)
        return ev, es, ee, r_nodes_found

    cur_prog = program
    cur_feeds = dict(weight_feeds)
    excluded = frozenset(exclude_names)
    _, e_space, e_ext, r_nodes = _find_edge_and_r(cur_prog)
    if not r_nodes:
        return cur_prog, cur_feeds

    # 1. Primary distance roots r in [0, rcut].
    for r_idx in range(len(r_nodes)):
        _, e_space, e_ext, cur_rs = _find_edge_and_r(cur_prog)
        if r_idx >= len(cur_rs):
            break
        cur_prog, cur_feeds, _ = _tabulate_single_1d_root(
            cur_prog,
            cur_feeds,
            root_node=cur_rs[r_idx],
            e_space=e_space,
            e_ext=e_ext,
            upper_bound=float(rcut),
            spline_step=float(spline_step),
            lower_eval_eps=float(lower_eval_eps),
            require_einsum=False,
            exclude_names=excluded,
        )

    # 2. Bounded derived 1D scalar roots (clamped distance in [0, rcut], and
    #    rational-compressed coordinates s = u / (c + u) in [0, 1]) feeding MLPs.
    for _pass in range(4):
        _, e_space, e_ext, cur_rs = _find_edge_and_r(cur_prog)
        if not cur_rs:
            break
        r_views: set[tensor_ir.Node] = set(cur_rs)
        for nd in cur_prog.nodes:
            if (
                nd.op in ("reshape", "cast", "stop_gradient")
                and len(nd.inputs) == 1
                and nd.inputs[0] in r_views
                and nd.spec.shape in ((e_ext,), (e_ext, 1))
            ):
                r_views.add(nd)

        # Find candidate derived bounded roots.
        candidates: list[tuple[tensor_ir.Node, float, float]] = []
        for nd in cur_prog.nodes:
            if (
                nd.spec.dtype not in ("float32", "float64")
                or nd.spec.shape not in ((e_ext,), (e_ext, 1))
                or not nd.spec.indices
            ):
                continue
            # (a) Clamped distance: maximum(r, floor) or where(r >= floor, r, smooth_floor)
            #     bounded in [0, rcut].
            if nd.op in ("maximum", "where") and any(ch in r_views for ch in nd.inputs):
                candidates.append((nd, float(rcut), float(spline_step)))
            # (b) Rational-compressed coordinate: s = u / (c + u) in [0, 1]
            #     where c > 0 is a positive constant.
            elif nd.op == "divide" and len(nd.inputs) == 2:
                num_nd, den_nd = nd.inputs
                if den_nd.op == "add" and len(den_nd.inputs) == 2:
                    coeffs_a = den_nd.attrs.get("coefficients", ((1, 1), (1, 1)))
                    if all(
                        (c == (1, 1))
                        or (isinstance(c, (int, Fraction)) and Fraction(c) == 1)
                        for c in coeffs_a
                    ):
                        c_other: float | None = None
                        if den_nd.inputs[0] == num_nd:
                            c_other = _extract_positive_constant_scalar(
                                den_nd.inputs[1], cur_feeds, exclude_names=excluded
                            )
                        elif den_nd.inputs[1] == num_nd:
                            c_other = _extract_positive_constant_scalar(
                                den_nd.inputs[0], cur_feeds, exclude_names=excluded
                            )
                        if c_other is not None:
                            s_step = min(float(spline_step), 1.0 / 512.0)
                            candidates.append((nd, 1.0, s_step))

        changed = False
        for cand_nd, cand_upper, cand_step in candidates:
            cur_prog, cur_feeds, did_tab = _tabulate_single_1d_root(
                cur_prog,
                cur_feeds,
                root_node=cand_nd,
                e_space=e_space,
                e_ext=e_ext,
                upper_bound=cand_upper,
                spline_step=cand_step,
                lower_eval_eps=0.0 if cand_upper <= 1.0 else float(lower_eval_eps),
                require_einsum=True,
                exclude_names=excluded,
            )
            if did_tab:
                changed = True
                break
        if not changed:
            break

    cur_prog, cur_feeds = _fold_static_linear_into_cubic_splines(
        cur_prog, cur_feeds, exclude_names=excluded
    )
    cur_prog, cur_feeds = _compact_and_merge_cubic_splines(
        cur_prog, cur_feeds, exclude_names=excluded
    )
    return cur_prog, cur_feeds


def _fold_static_linear_into_cubic_splines(
    program: Program,
    weight_feeds: typing.Mapping[str, np.ndarray],
    *,
    exclude_names: frozenset[str] = frozenset(),
    max_out_width: int = 128,
    max_added_table_bytes: int = 8 * 1024 * 1024,
) -> tuple[Program, dict[str, np.ndarray]]:
    """Exact algebraic rewrite folding static linear projections into ``cubic_spline_1d`` tables.

    For any per-edge static matrix multiply ``y = einsum(x, W)`` where ``W`` is a
    frozen static 2D matrix and ``x`` is a channel-axis view/slice/gather/concat
    of one or more ``cubic_spline_1d(deriv=0)`` outputs, linearity of cubic
    polynomial evaluation yields the exact identity::

        einsum(concat_t(spline(r_t; C_t)[:, idx_t]), W)
            == sum_g cubic_spline_1d(r_g; sum_{t in g} C_t[:, idx_t, :] @ W_t)

    grouping terms that share the same ``(r_node, lower, inv_step, n_intervals)``
    grid. Because this runs before reverse-mode AD, both forward and backward
    coordinate derivatives automatically eliminate the per-edge matmul and any
    dead source spline channels.
    """
    cur_prog = program
    cur_feeds = dict(weight_feeds)

    for _round in range(4):
        prog_inputs = {
            nd.attrs["name"]: nd for nd in cur_prog.nodes if nd.op == "input"
        }
        static_in_names = {
            name
            for name, nd in prog_inputs.items()
            if name in cur_feeds
            and name not in exclude_names
            and not nd.spec.differentiable
        }

        def _eval_static_2d(nd: tensor_ir.Node) -> np.ndarray | None:
            if len(nd.spec.shape) != 2 or nd.spec.dtype not in ("float32", "float64"):
                return None
            anc_prog = Program({"w": nd})
            feeds_sub: dict[str, np.ndarray] = {}
            for a_nd in anc_prog.nodes:
                if a_nd.op == "input":
                    an = a_nd.attrs["name"]
                    if an not in static_in_names:
                        return None
                    feeds_sub[an] = cur_feeds[an]
            try:
                arr = np.asarray(
                    execute(anc_prog, feeds_sub).outputs["w"], dtype=np.float64
                )
            except (ValueError, TypeError, KeyError, RuntimeError, ArithmeticError):
                return None
            return arr if arr.ndim == 2 and np.all(np.isfinite(arr)) else None

        def _spline_coeffs_arr(spl_nd: tensor_ir.Node) -> np.ndarray | None:
            if spl_nd.op != "cubic_spline_1d" or int(spl_nd.attrs.get("deriv", 0)) != 0:
                return None
            c_nd = spl_nd.inputs[1]
            if c_nd.op != "input":
                return None
            cn = c_nd.attrs["name"]
            if cn not in static_in_names:
                return None
            arr = np.asarray(cur_feeds[cn])
            if arr.ndim != 3 or arr.shape[2] != 4:
                return None
            return arr

        def _decompose_spline_channels(
            nd: tensor_ir.Node,
        ) -> list[tuple[tensor_ir.Node, int]] | None:
            op = nd.op
            if op == "cubic_spline_1d":
                if _spline_coeffs_arr(nd) is None or len(nd.spec.shape) != 2:
                    return None
                return [(nd, k) for k in range(int(nd.spec.shape[1]))]
            if op in ("stop_gradient", "cast"):
                if nd.spec.dtype not in ("float32", "float64"):
                    return None
                return _decompose_spline_channels(nd.inputs[0])
            if op == "reshape":
                ch = nd.inputs[0]
                if (
                    len(nd.spec.shape) == 2
                    and len(ch.spec.shape) == 2
                    and nd.spec.shape[0] == ch.spec.shape[0]
                ):
                    return _decompose_spline_channels(ch)
                return None
            if op == "slice":
                ch = nd.inputs[0]
                if len(nd.spec.shape) != 2 or len(ch.spec.shape) != 2:
                    return None
                r0, r1 = nd.attrs["ranges"]
                if int(r0[0]) != 0 or int(r0[1]) != int(ch.spec.shape[0]):
                    return None
                base = _decompose_spline_channels(ch)
                if base is None:
                    return None
                return base[int(r1[0]) : int(r1[1])]
            if op in ("gather", "indexed_gather"):
                if int(nd.attrs.get("axis", -1)) != 1 or len(nd.spec.shape) != 2:
                    return None
                base = _decompose_spline_channels(nd.inputs[0])
                if base is None:
                    return None
                pos = tuple(int(p) for p in nd.attrs["positions"])
                return [base[p] for p in pos]
            if op == "concat":
                if int(nd.attrs.get("axis", -1)) != 1 or len(nd.spec.shape) != 2:
                    return None
                out_ch: list[tuple[tensor_ir.Node, int]] = []
                for ch in nd.inputs:
                    part = _decompose_spline_channels(ch)
                    if part is None:
                        return None
                    out_ch.extend(part)
                return out_ch
            return None

        repl: dict[tensor_ir.Node, tensor_ir.Node] = {}
        used_names = (
            set(cur_feeds.keys()) | set(exclude_names) | set(prog_inputs.keys())
        )
        added_bytes = 0

        for nd in cur_prog.nodes:
            if nd.op != "einsum" or len(nd.inputs) != 2:
                continue
            if nd.spec.dtype not in ("float32", "float64") or len(nd.spec.shape) != 2:
                continue
            labels = tuple(tuple(int(x) for x in lbl) for lbl in nd.attrs["labels"])
            out_lbl = tuple(int(x) for x in nd.attrs["output"])
            if (
                len(labels) != 2
                or len(out_lbl) != 2
                or len(labels[0]) != 2
                or len(labels[1]) != 2
            ):
                continue

            # Identify (dynamic_spline_input, static_weight_2d) operand pair.
            x_nd: tensor_ir.Node | None = None
            x_lbl = w_lbl = ()
            w_arr0 = _eval_static_2d(nd.inputs[1])
            if w_arr0 is not None:
                x_nd = nd.inputs[0]
                x_lbl, w_lbl = labels[0], labels[1]
                w_arr = w_arr0
            else:
                w_arr1 = _eval_static_2d(nd.inputs[0])
                if w_arr1 is not None:
                    x_nd = nd.inputs[1]
                    x_lbl, w_lbl = labels[1], labels[0]
                    w_arr = w_arr1
                else:
                    continue

            if x_lbl[0] != out_lbl[0]:
                continue
            if w_lbl[0] == x_lbl[1] and w_lbl[1] == out_lbl[1]:
                w_mat = w_arr
            elif w_lbl[0] == out_lbl[1] and w_lbl[1] == x_lbl[1]:
                w_mat = w_arr.T
            else:
                continue

            k_dim, m_dim = int(w_mat.shape[0]), int(w_mat.shape[1])
            # Only fold contracting/square projections (m_dim <= k_dim) into spline
            # tables; expanding projections (m_dim > k_dim) inflate random-access
            # float4 spline table bandwidth and L1/L2 pressure per edge.
            if (
                k_dim < 4
                or m_dim < 1
                or m_dim > k_dim
                or m_dim > max_out_width
                or k_dim * m_dim < 32
            ):
                continue

            ch_sources = _decompose_spline_channels(x_nd)
            if ch_sources is None or len(ch_sources) != k_dim:
                continue

            coef = float(Fraction(*nd.attrs.get("coefficient", (1, 1))))
            if coef != 1.0:
                w_mat = w_mat * coef

            # Group channel sources by exact spline grid key (r_node, lower, inv_step, n_intervals).
            groups: dict[
                tuple[tensor_ir.Node, tuple[int, int], tuple[int, int], int],
                list[tuple[tensor_ir.Node, int, int]],
            ] = {}
            for k_idx, (spl_nd, src_c) in enumerate(ch_sources):
                c_arr = _spline_coeffs_arr(spl_nd)
                assert c_arr is not None
                low_attr = spl_nd.attrs["lower"]
                inv_attr = spl_nd.attrs["inv_step"]
                g_key = (
                    spl_nd.inputs[0],
                    (int(low_attr[0]), int(low_attr[1])),
                    (int(inv_attr[0]), int(inv_attr[1])),
                    int(c_arr.shape[0]),
                )
                groups.setdefault(g_key, []).append((spl_nd, src_c, k_idx))

            itemsize = 8 if nd.spec.dtype == "float64" else 4
            need_bytes = sum(g_key[3] * m_dim * 4 * itemsize for g_key in groups)
            if added_bytes + need_bytes > max_added_table_bytes:
                continue

            group_nodes: list[tensor_ir.Node] = []
            np_dt = np.dtype(nd.spec.dtype)
            ok_proj = True
            for (r_nd, low_t, inv_t, m_int), entries in groups.items():
                c_proj = np.zeros((m_int, m_dim, 4), dtype=np.float64)
                by_spl: dict[tensor_ir.Node, tuple[list[int], list[int]]] = {}
                for spl_nd, src_c, k_idx in entries:
                    cs, ks = by_spl.setdefault(spl_nd, ([], []))
                    cs.append(src_c)
                    ks.append(k_idx)
                for spl_nd, (cs, ks) in by_spl.items():
                    c_arr = _spline_coeffs_arr(spl_nd)
                    assert c_arr is not None
                    c_sub = c_arr[:, cs, :].astype(np.float64, copy=False)
                    w_sub = w_mat[ks, :]
                    c_proj += np.einsum("ikd,km->imd", c_sub, w_sub)
                if not np.all(np.isfinite(c_proj)):
                    ok_proj = False
                    break
                c_out = np.ascontiguousarray(c_proj.astype(np_dt, copy=False))
                spl_name = "w_auto_rad_spline_proj"
                suf = 0
                while spl_name in used_names:
                    suf += 1
                    spl_name = f"w_auto_rad_spline_proj_{suf}"
                used_names.add(spl_name)
                cur_feeds[spl_name] = c_out
                w_spl_nd = tensor_ir.input_tensor(
                    spl_name,
                    TensorSpec(
                        ns._generic_indices(tuple(int(d) for d in c_out.shape)),
                        dtype=nd.spec.dtype,
                        role="input",
                        differentiable=False,
                    ),
                )
                r_in = (
                    r_nd
                    if r_nd.spec.dtype == nd.spec.dtype
                    else tensor_ir.cast(r_nd, nd.spec.dtype)
                )
                g_nd = tensor_ir.cubic_spline_1d(
                    r_in, w_spl_nd, Fraction(*low_t), Fraction(*inv_t), deriv=0
                )
                if g_nd.spec.indices != nd.spec.indices:
                    g_nd = tensor_ir.reshape(g_nd, nd.spec.indices)
                group_nodes.append(g_nd)

            if not ok_proj or not group_nodes:
                continue
            acc_nd = group_nodes[0]
            for gn in group_nodes[1:]:
                acc_nd = tensor_ir.add(acc_nd, gn)
            if acc_nd.spec.indices != nd.spec.indices:
                acc_nd = tensor_ir.reshape(acc_nd, nd.spec.indices)
            repl[nd] = acc_nd
            added_bytes += need_bytes

        if not repl:
            break

        rebuilt: dict[tensor_ir.Node, tensor_ir.Node] = {}
        for nd in cur_prog.nodes:
            if nd in repl:
                rebuilt[nd] = repl[nd]
                continue
            new_in = tuple(rebuilt[ch] for ch in nd.inputs)
            if new_in == nd.inputs:
                rebuilt[nd] = nd
            else:
                spec = tensor_ir._infer(nd.op, new_in, nd.attrs, nd.spec)
                rebuilt[nd] = tensor_ir.Node(nd.op, new_in, spec, nd.attributes)
        cur_prog = optimize(
            Program({name: rebuilt[nd] for name, nd in cur_prog.outputs.items()})
        )
        live_in = {nd.attrs["name"] for nd in cur_prog.nodes if nd.op == "input"}
        cur_feeds = {k: v for k, v in cur_feeds.items() if k in live_in}

    return cur_prog, cur_feeds


def _compact_and_merge_cubic_splines(
    program: Program,
    weight_feeds: typing.Mapping[str, np.ndarray],
    *,
    exclude_names: frozenset[str] = frozenset(),
) -> tuple[Program, dict[str, np.ndarray]]:
    """Prune unused channels from ``cubic_spline_1d`` tables and merge same-grid splines.

    After static linear folding, earlier spline tables often retain dead channel
    ranges that only fed the folded ``einsum`` and multiple spline nodes may share
    the exact same ``(r_node, lower, inv_step, n_intervals, dtype)`` grid.
    Compacting dead channels and merging same-grid tables ensures each 1D input
    computes its interval index/polynomial offset once and loads only live channels.
    """
    cur_prog = program
    cur_feeds = dict(weight_feeds)
    out_nodes = set(cur_prog.outputs.values())

    # Step 1: Compact dead channels of any cubic_spline_1d whose consumers are all
    # axis-1 slice/gather views.
    consumers: dict[tensor_ir.Node, list[tensor_ir.Node]] = {
        nd: [] for nd in cur_prog.nodes
    }
    for nd in cur_prog.nodes:
        for ch in nd.inputs:
            if ch in consumers:
                consumers[ch].append(nd)

    repl_compact: dict[tensor_ir.Node, tensor_ir.Node] = {}
    used_names = (
        set(cur_feeds.keys())
        | set(exclude_names)
        | {nd.attrs["name"] for nd in cur_prog.nodes if nd.op == "input"}
    )
    for nd in cur_prog.nodes:
        if (
            nd.op != "cubic_spline_1d"
            or int(nd.attrs.get("deriv", 0)) != 0
            or nd in out_nodes
            or len(nd.spec.shape) != 2
        ):
            continue
        c_nd = nd.inputs[1]
        if c_nd.op != "input" or len(consumers.get(c_nd, ())) != 1:
            continue
        cn = c_nd.attrs["name"]
        if cn not in cur_feeds or cn in exclude_names or c_nd.spec.differentiable:
            continue
        c_arr = np.asarray(cur_feeds[cn])
        if c_arr.ndim != 3 or c_arr.shape[2] != 4:
            continue
        w_spl = int(c_arr.shape[1])
        nd_cons = consumers.get(nd, [])
        if not nd_cons:
            continue
        used_ch: set[int] = set()
        all_indexed = True
        for cons in nd_cons:
            if cons.op == "slice" and len(cons.spec.shape) == 2:
                r0, r1 = cons.attrs["ranges"]
                if int(r0[0]) != 0 or int(r0[1]) != int(nd.spec.shape[0]):
                    all_indexed = False
                    break
                used_ch.update(range(int(r1[0]), int(r1[1])))
            elif (
                cons.op in ("gather", "indexed_gather")
                and int(cons.attrs.get("axis", -1)) == 1
            ):
                used_ch.update(int(p) for p in cons.attrs["positions"])
            else:
                all_indexed = False
                break
        if not all_indexed or not used_ch or len(used_ch) >= w_spl:
            continue
        sorted_ch = sorted(used_ch)
        remap = {old_c: new_c for new_c, old_c in enumerate(sorted_ch)}
        c_new = np.ascontiguousarray(c_arr[:, sorted_ch, :])
        new_name = f"{cn}_c"
        suf = 0
        while new_name in used_names:
            suf += 1
            new_name = f"{cn}_c{suf}"
        used_names.add(new_name)
        cur_feeds[new_name] = c_new
        w_new = tensor_ir.input_tensor(
            new_name,
            TensorSpec(
                ns._generic_indices(tuple(int(d) for d in c_new.shape)),
                dtype=c_nd.spec.dtype,
                role="input",
                differentiable=False,
            ),
        )
        spl_new = tensor_ir.cubic_spline_1d(
            nd.inputs[0],
            w_new,
            Fraction(*nd.attrs["lower"]),
            Fraction(*nd.attrs["inv_step"]),
            deriv=0,
        )
        e_ext = int(nd.spec.shape[0])
        for cons in nd_cons:
            if cons.op == "slice":
                r1 = cons.attrs["ranges"][1]
                mapped = [remap[c] for c in range(int(r1[0]), int(r1[1]))]
                if mapped == list(range(mapped[0], mapped[0] + len(mapped))):
                    new_c_nd = tensor_ir.slice_tensor(
                        spl_new, ((0, e_ext), (mapped[0], mapped[0] + len(mapped)))
                    )
                else:
                    new_c_nd = tensor_ir.gather(spl_new, 1, tuple(mapped))
            else:
                pos = tuple(remap[int(p)] for p in cons.attrs["positions"])
                new_c_nd = tensor_ir.gather(spl_new, 1, pos)
            if new_c_nd.spec.indices != cons.spec.indices:
                new_c_nd = tensor_ir.reshape(new_c_nd, cons.spec.indices)
            repl_compact[cons] = new_c_nd

    if repl_compact:
        rebuilt: dict[tensor_ir.Node, tensor_ir.Node] = {}
        for nd in cur_prog.nodes:
            if nd in repl_compact:
                rebuilt[nd] = repl_compact[nd]
                continue
            new_in = tuple(rebuilt[ch] for ch in nd.inputs)
            if new_in == nd.inputs:
                rebuilt[nd] = nd
            else:
                spec = tensor_ir._infer(nd.op, new_in, nd.attrs, nd.spec)
                rebuilt[nd] = tensor_ir.Node(nd.op, new_in, spec, nd.attributes)
        cur_prog = optimize(
            Program({name: rebuilt[nd] for name, nd in cur_prog.outputs.items()})
        )
        live_in = {nd.attrs["name"] for nd in cur_prog.nodes if nd.op == "input"}
        cur_feeds = {k: v for k, v in cur_feeds.items() if k in live_in}

    # Keep distinct spline tables separate so each consumer retains contiguous
    # float4 cache-line locality; return compacted program and feeds.
    return cur_prog, cur_feeds


def build_edge_energy_and_grad_program(
    energy_node: SymbolicArray,
    *,
    atom_energy_node: SymbolicArray | None = None,
    edge_vec_name: str = "edge_vec",
    weight_feeds: typing.Mapping[str, np.ndarray],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    allow_external_mask_where: builtins.bool = True,
    allow_comparison_where: builtins.bool = True,
    fold_static_weights: builtins.bool = True,
    enable_linear_map_push: builtins.bool = True,
    auto_tabulate_radial_rcut: float | None = None,
    auto_tabulate_spline_step: float = 0.01,
) -> TracedMlipProgram:
    """Apply TensorIR reverse-mode AD to derive exact ``dE/d(edge_vec)`` for periodic MD.

    For any local graph potential whose energy is a function of directed edge
    vectors ``r_ij = R_j - R_i``, ``edge_grad = dE/dr_ij`` directly yields:
    - conservative forces ``F_i += +edge_grad[e]`` (dst) and ``F_j -= edge_grad[e]`` (src);
    - exact periodic virial ``W_ab = -sum_e r_ij[e, a] * edge_grad[e, b]``.
    """
    primal_outs: dict[str, tensor_ir.Node] = {"energy": energy_node.node}
    if atom_energy_node is not None:
        primal_outs["atom_energy"] = atom_energy_node.node
    primal = Program(primal_outs)
    cur_weights: dict[str, np.ndarray] = dict(weight_feeds)
    if fold_static_weights:
        primal, cur_weights = fold_static_weight_subgraphs(primal, cur_weights)
    if auto_tabulate_radial_rcut is not None:
        primal, cur_weights = auto_tabulate_1d_radial_subgraphs(
            primal,
            cur_weights,
            rcut=float(auto_tabulate_radial_rcut),
            spline_step=float(auto_tabulate_spline_step),
            edge_vec_name=edge_vec_name,
        )
    primal_pre_mp: Program | None = None
    weights_pre_mp: dict[str, np.ndarray] | None = None
    mp_max_k = 0
    if enable_linear_map_push:
        primal, cur_weights, _ = push_linear_maps(
            primal,
            cur_weights,
            dynamic_axes=dynamic_axes,
            symbol_order=symbol_order,
            index_target_symbols=index_target_symbols,
            allow_weight_folding=bool(fold_static_weights),
            allow_fp_reassociation=False,
        )
        primal_cand, weights_cand, mp_stats = push_post_aggregation_moment_contractions(
            primal,
            cur_weights,
            dynamic_axes=dynamic_axes,
            symbol_order=symbol_order,
            index_target_symbols=index_target_symbols,
            allow_weight_folding=bool(fold_static_weights),
        )
        if mp_stats.rewritten_scatters > 0:
            mp_max_k = mp_stats.max_eliminated_k
            if mp_max_k < 160:
                # Retain the pre-moment-push primal for narrow Tensor Core
                # precisions (bf16/fp16/tf32/fp8) whose FLOP/byte ridge point
                # exceeds K < 160; SIMT precisions and wide K >= 160 use the
                # moment-pushed graph directly.
                primal_pre_mp = primal
                weights_pre_mp = dict(cur_weights)
            primal = primal_cand
            cur_weights = weights_cand

    def _build_vjp_traced(
        primal_prog: Program,
        weights_map: dict[str, np.ndarray],
        *,
        pre_variant: TracedMlipProgram | None = None,
        moment_max_k: int = 0,
    ) -> TracedMlipProgram:
        reverse = transpose_program(
            primal_prog,
            ("energy",),
            inputs=(edge_vec_name,),
            allow_external_mask_where=allow_external_mask_where,
            allow_comparison_where=allow_comparison_where,
        )
        rev_prog = reverse.program
        rev_inputs = {nd.attrs["name"]: nd for nd in rev_prog.nodes if nd.op == "input"}
        rebuilt_primal = ad_program._rebuild(
            primal_prog,
            {
                nd: rev_inputs[nd.attrs["name"]]
                for nd in primal_prog.nodes
                if nd.op == "input" and nd.attrs["name"] in rev_inputs
            },
        )
        grad_out_name = next(
            gen for gen, orig in reverse.output_map.items() if orig == edge_vec_name
        )
        seed_name = next(iter(reverse.input_map))
        edge_grad = rev_prog.outputs[grad_out_name]
        # Anchor constant/broadcast-only edge gradients (e.g. linear energy = sum(edge_vec))
        # to the dynamic edge_vec input so symbolic shape propagation binds edge_grad to "E".
        edge_vec_node = rev_inputs.get(edge_vec_name)
        if edge_vec_node is not None and dynamic_axes.get(edge_vec_name):

            def _is_bc_or_const(nd: tensor_ir.Node) -> builtins.bool:
                if nd.op in ("broadcast", "constant"):
                    return True
                if nd.op in (
                    "add",
                    "cast",
                    "stop_gradient",
                    "transpose",
                    "reshape",
                    "slice",
                ):
                    return bool(nd.inputs) and all(
                        _is_bc_or_const(ch) for ch in nd.inputs
                    )
                return False

            if _is_bc_or_const(edge_grad):
                zero_c = tensor_ir.broadcast(
                    tensor_ir.constant(
                        Fraction(0),
                        TensorSpec(dtype=edge_vec_node.spec.dtype, role="constant"),
                    ),
                    edge_vec_node.spec.indices,
                    (),
                )
                zero_anchor = tensor_ir.add(
                    tensor_ir.multiply(tensor_ir.stop_gradient(edge_vec_node), zero_c),
                    zero_c,
                )
                edge_grad = tensor_ir.add(edge_grad, zero_anchor)
        out_map: dict[str, tensor_ir.Node] = {
            "energy": rebuilt_primal.outputs["energy"],
            "edge_grad": edge_grad,
        }
        if atom_energy_node is not None:
            out_map["atom_energy"] = rebuilt_primal.outputs["atom_energy"]
        combined = optimize(
            _prune_ad_zero_branches(
                Program(
                    out_map,
                    tuple(
                        dict.fromkeys(
                            (*rebuilt_primal.nodes, *rev_prog.nodes, edge_grad)
                        )
                    ),
                )
            )
        )
        live_inputs = {nd.attrs["name"] for nd in combined.nodes if nd.op == "input"}
        feeds = {k: v for k, v in weights_map.items() if k in live_inputs}
        if seed_name in live_inputs:
            feeds[seed_name] = np.array(
                1.0, dtype=np.dtype(rebuilt_primal.outputs["energy"].spec.dtype)
            )
        dyn_live = {k: dict(v) for k, v in dynamic_axes.items() if k in live_inputs}
        idx_targets = {
            k: v for k, v in (index_target_symbols or {}).items() if k in live_inputs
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
            pre_moment_push_variant=pre_variant,
            moment_push_max_k=moment_max_k,
        )

    pre_traced = (
        _build_vjp_traced(primal_pre_mp, weights_pre_mp)
        if primal_pre_mp is not None and weights_pre_mp is not None
        else None
    )
    return _build_vjp_traced(
        primal,
        cur_weights,
        pre_variant=pre_traced,
        moment_max_k=mp_max_k,
    )


def build_dense_nlist_energy_and_grad_program(
    energy_node: SymbolicArray,
    *,
    atom_energy_node: SymbolicArray | None = None,
    coords_name: str = "extended_coord",
    weight_feeds: typing.Mapping[str, np.ndarray],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    allow_external_mask_where: builtins.bool = True,
    allow_comparison_where: builtins.bool = True,
    fold_static_weights: builtins.bool = True,
) -> TracedMlipProgram:
    """Derive exact ``dE/d(extended_coord)`` for any dense-``nlist`` MLIP.

    Differentiating with respect to unwrapped local + periodic-ghost coordinates
    ``extended_coord[0..nall)`` yields both conservative forces ``F = -coord_grad``
    and the exact periodic virial ``W_ab = sum_{k < nall} x_{k,a} * F_{k,b}``.
    """
    primal_outs: dict[str, tensor_ir.Node] = {"energy": energy_node.node}
    if atom_energy_node is not None:
        primal_outs["atom_energy"] = atom_energy_node.node
    primal = Program(primal_outs)
    cur_weights: dict[str, np.ndarray] = dict(weight_feeds)
    if fold_static_weights:
        primal, cur_weights = fold_static_weight_subgraphs(primal, cur_weights)
    reverse = transpose_program(
        primal,
        ("energy",),
        inputs=(coords_name,),
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    rev_prog = reverse.program
    rev_inputs = {nd.attrs["name"]: nd for nd in rev_prog.nodes if nd.op == "input"}
    rebuilt_primal = ad_program._rebuild(
        primal,
        {
            nd: rev_inputs[nd.attrs["name"]]
            for nd in primal.nodes
            if nd.op == "input" and nd.attrs["name"] in rev_inputs
        },
    )
    grad_out_name = next(
        gen for gen, orig in reverse.output_map.items() if orig == coords_name
    )
    seed_name = next(iter(reverse.input_map))
    coord_grad = rev_prog.outputs[grad_out_name]
    out_map: dict[str, tensor_ir.Node] = {
        "energy": rebuilt_primal.outputs["energy"],
        "coord_grad": coord_grad,
    }
    if atom_energy_node is not None:
        out_map["atom_energy"] = rebuilt_primal.outputs["atom_energy"]
    combined = optimize(
        _prune_ad_zero_branches(
            Program(
                out_map,
                tuple(
                    dict.fromkeys((*rebuilt_primal.nodes, *rev_prog.nodes, coord_grad))
                ),
            )
        )
    )
    live_inputs = {nd.attrs["name"] for nd in combined.nodes if nd.op == "input"}
    feeds = {k: v for k, v in cur_weights.items() if k in live_inputs}
    if seed_name in live_inputs:
        feeds[seed_name] = np.array(
            1.0, dtype=np.dtype(rebuilt_primal.outputs["energy"].spec.dtype)
        )
    dyn_live = {k: dict(v) for k, v in dynamic_axes.items() if k in live_inputs}
    idx_targets = {
        k: v for k, v in (index_target_symbols or {}).items() if k in live_inputs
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


def build_edge_training_program(
    energy_node: SymbolicArray,
    *,
    trainable_param_names: typing.Sequence[str],
    dst_idx_node: SymbolicArray,
    src_idx_node: SymbolicArray,
    e_ref_node: SymbolicArray,
    f_ref_node: SymbolicArray,
    inv_n_node: SymbolicArray,
    w_e_node: SymbolicArray,
    w_f_node: SymbolicArray,
    edge_vec_name: str = "edge_vec",
    weight_feeds: typing.Mapping[str, np.ndarray],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, str | tuple[str, int]]],
    symbol_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    allow_external_mask_where: builtins.bool = True,
    allow_comparison_where: builtins.bool = True,
    fold_static_weights: builtins.bool = True,
) -> tuple[TracedMlipProgram, dict[str, str]]:
    """Build a single joint AOT energy+force+parameter-gradient training TensorIR program.

    Applies two-stage reverse-mode AD with full cross-stage CSE:
    1. First-order AD derives conservative ``edge_grad = dE/d(edge_vec)`` and
       scatters forces ``F_i = sum_{e: dst=i} edge_grad[e] - sum_{e: src=i} edge_grad[e]``.
    2. Constructs the weighted MSE energy+force loss
       ``L = w_e * ((E - e_ref) * inv_n)^2 + w_f * mean((F - f_ref)^2)``.
    3. Second-order AD differentiates ``L`` with respect to all live
       ``trainable_param_names``, sharing forward and first-order intermediates
       in one jointly optimized dynamic ``Program`` whose outputs are
       ``("loss", "energy", "forces", *grad_output_names)``.

    Trainable parameters vs. static ``weight_feeds``:
    - ``weight_feeds`` supplies frozen, non-trainable weights (for example,
      ``tracer.weights`` from :class:`ArrayApiTracer`).
    - Every name in ``trainable_param_names`` (and every subgraph transitively
      depending on it) is excluded from :func:`fold_static_weight_subgraphs`
      even when that name also appears in ``weight_feeds`` (e.g., holding an
      initial parameter value), while subgraphs depending solely on
      non-trainable ``weight_feeds`` and constants still fold when
      ``fold_static_weights=True``.
    - Declared trainable parameter names are also omitted from the returned
      ``TracedMlipProgram.weight_feeds`` so downstream CPU/CUDA/WebGPU
      emitters (:func:`compile_dynamic_program`, :func:`compile_and_load`)
      expose them as runtime-supplied inputs (``manifest["dynamic_inputs"]``)
      instead of baking initial values into ``weights.bin``, static
      FP16/BF16 weight caches, or load-time hoisted transforms.
    - Keep trainable parameter initial values and optimizer state in the
      caller's training loop and supply them in the runtime feed dictionary
      on each step (``{**traced.weight_feeds, **params, **batch}`` for the
      interpreter, or ``{**params, **batch}`` for compiled runners).

    Returns ``(traced_program, param_to_grad_output_name)``.
    """
    primal = Program({"energy": energy_node.node})
    trainable_set = frozenset(trainable_param_names)
    # Strip trainable parameters before static folding and omit them from the
    # returned static weight_feeds so neither static folding nor downstream
    # weight packing/caching can freeze or retain stale parameter values.
    frozen_weights: dict[str, np.ndarray] = {
        k: v for k, v in weight_feeds.items() if k not in trainable_set
    }
    cur_weights: dict[str, np.ndarray] = dict(frozen_weights)
    if fold_static_weights:
        primal, cur_weights = fold_static_weight_subgraphs(
            primal, cur_weights, exclude_names=trainable_set
        )
    primal, cur_weights, _ = push_linear_maps(
        primal,
        cur_weights,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        index_target_symbols=index_target_symbols,
        exclude_names=trainable_set,
        allow_weight_folding=bool(fold_static_weights),
        allow_fp_reassociation=False,
    )
    primal, cur_weights, _ = push_post_aggregation_moment_contractions(
        primal,
        cur_weights,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        index_target_symbols=index_target_symbols,
        exclude_names=trainable_set,
        allow_weight_folding=bool(fold_static_weights),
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
    rebuilt_primal = ad_program._rebuild(
        primal,
        {
            nd: rev1_inputs[nd.attrs["name"]]
            for nd in primal.nodes
            if nd.op == "input" and nd.attrs["name"] in rev1_inputs
        },
    )
    eg_name = next(
        gen for gen, orig in vjp1.output_map.items() if orig == edge_vec_name
    )
    seed1_name = next(iter(vjp1.input_map))
    edge_grad_nd = rev1.outputs[eg_name]

    dst_nd = rev1_inputs.get(dst_idx_node.node.attrs["name"], dst_idx_node.node)
    src_nd = rev1_inputs.get(src_idx_node.node.attrs["name"], src_idx_node.node)
    f_ref_nd = f_ref_node.node
    loss_dtype = f_ref_nd.spec.dtype
    f_dst = tensor_ir.runtime_indexed_scatter_add(
        edge_grad_nd, ((0, dst_nd),), f_ref_nd.spec.indices
    )
    f_src = tensor_ir.runtime_indexed_scatter_add(
        edge_grad_nd, ((0, src_nd),), f_ref_nd.spec.indices
    )
    forces_nd = tensor_ir.add(f_dst, f_src, coefficients=(Fraction(1), Fraction(-1)))
    if forces_nd.spec.dtype != loss_dtype:
        forces_nd = tensor_ir.cast(forces_nd, loss_dtype)

    e_nd = rebuilt_primal.outputs["energy"]
    if e_nd.spec.dtype != loss_dtype:
        e_nd = tensor_ir.cast(e_nd, loss_dtype)

    e_diff = tensor_ir.add(
        e_nd, e_ref_node.node, coefficients=(Fraction(1), Fraction(-1))
    )
    e_per = tensor_ir.multiply(e_diff, inv_n_node.node)
    loss_e = tensor_ir.multiply(e_per, e_per)
    f_diff = tensor_ir.add(
        forces_nd, f_ref_nd, coefficients=(Fraction(1), Fraction(-1))
    )
    f_sq = tensor_ir.multiply(f_diff, f_diff)
    f_sum = tensor_ir.reduce_sum(f_sq, (0, 1))
    inv_3n = tensor_ir.add(inv_n_node.node, coefficients=(Fraction(1, 3),))
    loss_f = tensor_ir.multiply(f_sum, inv_3n)
    loss_nd = tensor_ir.add(
        tensor_ir.multiply(w_e_node.node, loss_e),
        tensor_ir.multiply(w_f_node.node, loss_f),
    )

    ef_loss_prog = optimize(
        _prune_ad_zero_branches(
            Program(
                {"loss": loss_nd, "energy": e_nd, "forces": forces_nd},
                tuple(
                    dict.fromkeys(
                        (
                            *rebuilt_primal.nodes,
                            *rev1.nodes,
                            f_dst,
                            f_src,
                            forces_nd,
                            e_nd,
                            e_diff,
                            e_per,
                            loss_e,
                            f_diff,
                            f_sq,
                            f_sum,
                            inv_3n,
                            loss_f,
                            loss_nd,
                        )
                    )
                ),
            )
        )
    )

    live_ef_in = {nd.attrs["name"] for nd in ef_loss_prog.nodes if nd.op == "input"}
    live_params = tuple(
        dict.fromkeys(p for p in trainable_param_names if p in live_ef_in)
    )
    live_pset = set(live_params)
    diff_repl = {
        nd: tensor_ir.input_tensor(
            nd.attrs["name"], replace(nd.spec, differentiable=True)
        )
        for nd in ef_loss_prog.nodes
        if nd.op == "input"
        and nd.attrs["name"] in live_pset
        and not nd.spec.differentiable
    }
    diff_ef_prog = (
        ad_program._rebuild(ef_loss_prog, diff_repl) if diff_repl else ef_loss_prog
    )
    vjp2 = transpose_program(
        diff_ef_prog,
        ("loss",),
        inputs=live_params,
        allow_external_mask_where=allow_external_mask_where,
        allow_comparison_where=allow_comparison_where,
    )
    rev2 = vjp2.program
    rev2_inputs = {nd.attrs["name"]: nd for nd in rev2.nodes if nd.op == "input"}
    rebuilt_ef = ad_program._rebuild(
        diff_ef_prog,
        {
            nd: rev2_inputs[nd.attrs["name"]]
            for nd in diff_ef_prog.nodes
            if nd.op == "input" and nd.attrs["name"] in rev2_inputs
        },
    )
    seed2_name = next(iter(vjp2.input_map))
    out_map: dict[str, tensor_ir.Node] = {
        "loss": rebuilt_ef.outputs["loss"],
        "energy": rebuilt_ef.outputs["energy"],
        "forces": rebuilt_ef.outputs["forces"],
    }
    grad_map: dict[str, str] = {}
    for gen, orig in vjp2.output_map.items():
        gkey = f"g_{orig}"
        out_map[gkey] = rev2.outputs[gen]
        grad_map[orig] = gkey

    joint = optimize(
        _prune_ad_zero_branches(
            Program(
                out_map,
                tuple(dict.fromkeys((*rebuilt_ef.nodes, *rev2.nodes))),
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
        feeds[seed1_name] = np.array(
            1.0, dtype=np.dtype(rebuilt_primal.outputs["energy"].spec.dtype)
        )
    if seed2_name in live_joint:
        feeds[seed2_name] = np.array(1.0, dtype=np.dtype(loss_dtype))
    dyn_live = {k: dict(v) for k, v in dynamic_axes.items() if k in live_joint}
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
