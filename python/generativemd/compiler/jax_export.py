"""Direct JAX ``ClosedJaxpr`` -> TensorIR -> dynamic ``(N, E)`` MLIP AOT tracing bridge.

Compiles unmodified JAX / Flax / Haiku / Equinox / GRACE / JAX-MD edge-graph
models into the exact same dynamic ``(N, E)``
:class:`~generative_compiler.mlip.array_api_trace.TracedMlipProgram` and
:class:`~generative_compiler.mlip.spec.MlipModelSpec` contract used by CUDA,
CPU, WASM, and WebGPU AOT emitters — with zero Array-API boilerplate and zero
JAX runtime dependency inside the compiled shared library.
"""

from __future__ import annotations

import typing

import numpy as np
from generative_compiler.jax_jaxpr.lower import JaxprLowerer, _ensure_sym, _require_jax
from generative_compiler.mlip.export_common import (
    finalize_edge_mlip_program,
    infer_edge_mlip_arity,
    init_edge_mlip_tracer,
    pick_distinct_prime,
    sample_edge_mlip_inputs,
    validate_edge_mlip_config,
)

if typing.TYPE_CHECKING:
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram
    from generative_compiler.mlip.spec import MlipModelSpec

_pick_distinct_prime = pick_distinct_prime
_infer_arity = infer_edge_mlip_arity


def trace_jax_edge_mlip(
    fn: typing.Callable[..., typing.Any],
    *,
    rcut: float,
    species: typing.Sequence[str],
    architecture: str = "jax-mlip",
    trace_n_atoms: int | None = None,
    trace_n_edges: int | None = None,
    edge_dtype: str = "float32",
    include_src_idx: bool = True,
    weight_min_elements: int = 1,
    training_level: str = "",
    auto_tabulate_radial_rcut: float | None = None,
    auto_tabulate_spline_step: float = 0.01,
    extra_metadata: dict[str, typing.Any] | None = None,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a pure JAX / Flax edge-graph MLIP directly into a dynamic ``(N, E)`` TensorIR program.

    Callers write zero Array-API code: pass any JAX-traceable callable (e.g.
    ``lambda ev, di, si, dt: module.apply(variables, ev, di, si, dt)``) taking
    either 4 positional arguments ``(edge_vec, dst_idx, src_idx, dst_type)`` or
    6 positional arguments ``(edge_vec, dst_idx, src_idx, dst_type, dst_type_e, src_type_e)``
    and returning ``total_energy`` (scalar) or ``(total_energy, atom_energy)``.

    The returned ``(TracedMlipProgram, MlipModelSpec)`` includes symbolic
    reverse-mode AD for conservative forces ``-dE/dR`` and virials and compiles
    directly via :func:`generative_compiler.mlip.cuda_export.compile_mlip_cuda_bundle`
    into a zero-JAX native CUDA / CPU / WASM shared library.
    """
    jax = _require_jax()
    import jax.numpy as jnp

    species_tuple, rc, n_tr, e_tr = validate_edge_mlip_config(
        species=species,
        rcut=rcut,
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )
    n_species = len(species_tuple)
    arity = infer_edge_mlip_arity(fn)

    np_ev, np_di, np_si, np_dt, np_dte, np_ste = sample_edge_mlip_inputs(
        n_tr=n_tr,
        e_tr=e_tr,
        n_species=n_species,
        rcut=rc,
        edge_dtype=edge_dtype,
        index_dtype=np.int32,
    )
    ex_edge_vec = jnp.asarray(np_ev)
    ex_dst_idx = jnp.asarray(np_di)
    ex_src_idx = jnp.asarray(np_si)
    ex_dst_type = jnp.asarray(np_dt)
    ex_dst_type_e = jnp.asarray(np_dte)
    ex_src_type_e = jnp.asarray(np_ste)

    def _traced_entry(
        ev: typing.Any,
        di: typing.Any,
        si: typing.Any,
        dt: typing.Any,
        dte: typing.Any,
        ste: typing.Any,
    ) -> typing.Any:
        if arity >= 6:
            return fn(ev, di, si, dt, dte, ste)
        return fn(ev, di, si, dt)

    closed_jaxpr = jax.make_jaxpr(_traced_entry)(
        ex_edge_vec, ex_dst_idx, ex_src_idx, ex_dst_type, ex_dst_type_e, ex_src_type_e
    )

    tracer, edge_vec, dst_idx, src_idx, dst_type, dst_type_e, src_type_e = (
        init_edge_mlip_tracer(
            n_tr=n_tr,
            e_tr=e_tr,
            n_species=n_species,
            edge_dtype=edge_dtype,
            weight_min_elements=weight_min_elements,
        )
    )

    # Zero anchors carry the exact symbolic dynamic axes (E,) and (N,) so any
    # broadcast_in_dim zero buffers (e.g. scatter-add / segment_sum targets)
    # inherit the dynamic SymDim rather than freezing to a static constant axis.
    with tracer.activate():
        zero_e = tracer.sum(edge_vec, axis=-1) * 0.0
        zero_n = tracer.scatter_add(
            tracer.zeros((n_tr,), dtype=edge_dtype), dst_idx, zero_e, axis=0
        )
        lowerer = JaxprLowerer(
            closed_jaxpr,
            tracer,
            default_float_dtype=edge_dtype,
            sym_zero_anchors=(zero_e, zero_n),
            nonneg_indices=(dst_idx, src_idx, dst_type, dst_type_e, src_type_e),
        )
        out = lowerer.run(edge_vec, dst_idx, src_idx, dst_type, dst_type_e, src_type_e)

    return finalize_edge_mlip_program(
        tracer,
        out,
        ensure_sym=_ensure_sym,
        framework_label="JAX",
        edge_dtype=edge_dtype,
        include_src_idx=include_src_idx,
        auto_tabulate_radial_rcut=auto_tabulate_radial_rcut,
        auto_tabulate_spline_step=auto_tabulate_spline_step,
        architecture=architecture,
        species_tuple=species_tuple,
        rcut=rc,
        training_level=training_level,
        extra_metadata=extra_metadata,
    )
