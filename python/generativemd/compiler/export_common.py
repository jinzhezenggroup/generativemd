"""Shared scaffolding for PyTorch FX and JAX Jaxpr dynamic ``(N, E)`` MLIP tracing.

Centralizes species/cutoff validation, distinct prime trace-extent selection,
positional arity inference, synthetic in-cutoff edge-graph sampling, tracer
registration, and :class:`~generative_compiler.mlip.array_api_trace.TracedMlipProgram`
finalization so frontend exporters stay thin and consistent.
"""

from __future__ import annotations

import inspect
import typing
from dataclasses import replace

import numpy as np
from generative_compiler.array_api.array import SymbolicArray

from .array_api_trace import (
    ArrayApiTracer,
    TracedMlipProgram,
    build_edge_energy_and_grad_program,
)
from .spec import MlipModelSpec

_PRIMES = (
    7,
    11,
    13,
    17,
    19,
    23,
    29,
    31,
    37,
    41,
    43,
    47,
    53,
    59,
    61,
    67,
    71,
    73,
    79,
    83,
    89,
    97,
    101,
    103,
    107,
)


def pick_distinct_prime(avoid: set[int], *, min_val: int = 7) -> int:
    """Pick a prime extent distinct from channel widths, species counts, and spatial dim 3."""
    for p in _PRIMES:
        if p >= min_val and p not in avoid:
            return p
    cand = max(min_val, max(avoid, default=min_val) + 1)
    while True:
        if cand not in avoid and all(
            cand % d != 0 for d in range(2, int(cand**0.5) + 1)
        ):
            return cand
        cand += 1


def infer_edge_mlip_arity(fn: typing.Callable[..., typing.Any]) -> int:
    """Determine whether ``fn`` expects 4 or 6 positional edge-graph arguments."""
    target = fn.forward if hasattr(fn, "forward") and callable(fn.forward) else fn
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return 4
    params = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()):
        return 4
    return 6 if len(params) >= 6 else 4


def validate_edge_mlip_config(
    *,
    species: typing.Sequence[str],
    rcut: float,
    edge_dtype: str,
    trace_n_atoms: int | None,
    trace_n_edges: int | None,
) -> tuple[tuple[str, ...], float, int, int]:
    """Validate common edge-MLIP export arguments and choose distinct trace extents."""
    species_tuple = tuple(str(s) for s in species)
    if not species_tuple:
        raise ValueError("species must contain at least one element symbol")
    rc = float(rcut)
    if rc <= 0.0:
        raise ValueError(f"rcut must be strictly positive, got {rc}")
    if edge_dtype not in ("float32", "float64"):
        raise ValueError(
            f"edge_dtype must be 'float32' or 'float64', got {edge_dtype!r}"
        )

    n_species = len(species_tuple)
    avoid = {1, 2, 3, 4, 8, 16, 32, 64, 128, 256, n_species}
    n_tr = (
        int(trace_n_atoms)
        if trace_n_atoms is not None
        else pick_distinct_prime(avoid, min_val=7)
    )
    avoid.add(n_tr)
    e_tr = (
        int(trace_n_edges)
        if trace_n_edges is not None
        else pick_distinct_prime(avoid, min_val=max(17, n_tr + 2))
    )
    if n_tr == e_tr:
        raise ValueError(
            f"trace_n_atoms ({n_tr}) and trace_n_edges ({e_tr}) must be distinct"
        )
    return species_tuple, rc, n_tr, e_tr


def sample_edge_mlip_inputs(
    *,
    n_tr: int,
    e_tr: int,
    n_species: int,
    rcut: float,
    edge_dtype: str,
    index_dtype: typing.Any = np.int64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic in-cutoff edge-graph NumPy arrays for concrete tracing.

    All edge lengths lie strictly inside ``[0.25 * rcut, 0.85 * rcut]`` so radial
    cutoffs and smooth L2 norms are exercised without NaNs or zero-division.
    """
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    rng = np.random.default_rng(42)
    dirs = rng.normal(size=(e_tr, 3))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-6)
    radii = rng.uniform(0.25 * rcut, 0.85 * rcut, size=(e_tr, 1))
    edge_vec = (dirs * radii).astype(np_dt)
    dst_idx = np.arange(e_tr, dtype=index_dtype) % n_tr
    src_idx = (np.arange(e_tr, dtype=index_dtype) + 1) % n_tr
    dst_type = np.arange(n_tr, dtype=index_dtype) % n_species
    dst_type_e = dst_type[dst_idx]
    src_type_e = dst_type[src_idx]
    return edge_vec, dst_idx, src_idx, dst_type, dst_type_e, src_type_e


def init_edge_mlip_tracer(
    *,
    n_tr: int,
    e_tr: int,
    n_species: int,
    edge_dtype: str,
    weight_min_elements: int = 1,
) -> tuple[
    ArrayApiTracer,
    SymbolicArray,
    SymbolicArray,
    SymbolicArray,
    SymbolicArray,
    SymbolicArray,
    SymbolicArray,
]:
    """Create an ``ArrayApiTracer`` with the canonical 6 dynamic edge-MLIP inputs."""
    tracer = ArrayApiTracer(weight_min_elements=weight_min_elements)
    edge_vec = tracer.register_input(
        "edge_vec", (e_tr, 3), dtype=edge_dtype, differentiable=True
    )
    dst_idx = tracer.register_input("dst_idx", (e_tr,), dtype="int64")
    src_idx = tracer.register_input("src_idx", (e_tr,), dtype="int64")
    dst_type = tracer.register_input(
        "dst_type", (n_tr,), dtype="int64", value_bound=n_species
    )
    dst_type_e = tracer.register_input(
        "dst_type_e", (e_tr,), dtype="int64", value_bound=n_species
    )
    src_type_e = tracer.register_input(
        "src_type_e", (e_tr,), dtype="int64", value_bound=n_species
    )
    tracer.register_gather_alias(dst_type, dst_idx, dst_type_e)
    tracer.register_gather_alias(dst_type, src_idx, src_type_e)
    return tracer, edge_vec, dst_idx, src_idx, dst_type, dst_type_e, src_type_e


def finalize_edge_mlip_program(
    tracer: ArrayApiTracer,
    out: typing.Any,
    *,
    ensure_sym: typing.Callable[..., SymbolicArray],
    framework_label: str,
    edge_dtype: str,
    include_src_idx: bool,
    auto_tabulate_radial_rcut: float | None,
    auto_tabulate_spline_step: float,
    architecture: str,
    species_tuple: tuple[str, ...],
    rcut: float,
    training_level: str,
    extra_metadata: dict[str, typing.Any] | None,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Convert traced energy output(s) into ``(TracedMlipProgram, MlipModelSpec)``."""
    if isinstance(out, tuple):
        if len(out) != 2:
            raise ValueError(
                f"{framework_label} MLIP must return total_energy or "
                f"(total_energy, atom_energy); got tuple of length {len(out)}"
            )
        total_energy = ensure_sym(tracer, out[0], dtype=edge_dtype)
        atom_energy = (
            ensure_sym(tracer, out[1], dtype=edge_dtype) if out[1] is not None else None
        )
    else:
        total_energy = ensure_sym(tracer, out, dtype=edge_dtype)
        atom_energy = None

    if isinstance(total_energy, SymbolicArray) and total_energy.ndim > 0:
        total_energy = tracer.sum(total_energy)

    dyn_axes: dict[str, dict[int, str]] = {
        "edge_vec": {0: "E"},
        "dst_idx": {0: "E"},
        "dst_type": {0: "N"},
        "dst_type_e": {0: "E"},
        "src_type_e": {0: "E"},
    }
    index_targets: dict[str, str] = {"dst_idx": "N"}
    if include_src_idx:
        dyn_axes["src_idx"] = {0: "E"}
        index_targets["src_idx"] = "N"

    traced = build_edge_energy_and_grad_program(
        total_energy,
        atom_energy_node=atom_energy,
        edge_vec_name="edge_vec",
        weight_feeds=tracer.weights,
        dynamic_axes=dyn_axes,
        symbol_order=("N", "E"),
        index_target_symbols=index_targets,
        auto_tabulate_radial_rcut=auto_tabulate_radial_rcut,
        auto_tabulate_spline_step=auto_tabulate_spline_step,
    )
    spec = MlipModelSpec(
        architecture=str(architecture),
        type_map=species_tuple,
        rcut=rcut,
        training_level=str(training_level),
        extra_metadata=dict(extra_metadata or {}),
    )
    return replace(traced, spec=spec), spec


__all__ = [
    "finalize_edge_mlip_program",
    "infer_edge_mlip_arity",
    "init_edge_mlip_tracer",
    "pick_distinct_prime",
    "sample_edge_mlip_inputs",
    "validate_edge_mlip_config",
]
