"""Thin JAX / Flax-to-edge-graph adapters for zero-Array-API MLIP compilation.

Instead of duplicating JAX/Flax MLIP architectures (GRACE, Flax Linen MPNNs,
Equinox, Haiku, or JAX-MD potentials) in Array API, each adapter is a thin
20–35 line wrapper that maps GenerativeMD's dynamic
``(edge_vec, dst_idx, src_idx, dst_type)`` tensors into the unmodified JAX
callable so ``generativemd.compiler.jax_export.trace_jax_edge_mlip`` lowers the
``ClosedJaxpr`` directly into dynamic ``(N, E)`` TensorIR and compiles a
standalone zero-JAX CUDA/CPU ``.so``.
"""

from __future__ import annotations

import inspect
import typing
from typing import Any

JAX_ADAPTERS: tuple[str, ...] = ("flax", "grace", "callable")


def _is_flax_module(obj: Any) -> bool:
    cls = type(obj)
    mod = getattr(cls, "__module__", "")
    return (
        mod.startswith("flax.") or (hasattr(obj, "apply") and hasattr(obj, "init"))
    ) and callable(getattr(obj, "apply", None))


def _is_grace_model(obj: Any) -> bool:
    cls = type(obj)
    mod = getattr(cls, "__module__", "")
    return any(tok in mod for tok in ("tensorpotential", "grace")) and (
        hasattr(obj, "apply") or callable(obj)
    )


def _infer_callable_arity(
    fn: typing.Callable[..., Any], *, has_leading_params: bool = False
) -> int:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 4
    params = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()):
        return 4
    n_pos = len(params) - (1 if has_leading_params else 0)
    return 6 if n_pos >= 6 else 4


def _adapt_flax(
    module: Any,
    *,
    params: Any,
    rcut: float | None,
    species: tuple[str, ...] | None,
) -> tuple[typing.Callable[..., Any], float, tuple[str, ...], str]:
    """Adapt an unmodified Flax ``linen.Module`` (or ``nnx`` callable) + ``params``."""
    if params is None:
        raise ValueError(
            "Flax adapter requires `params=...` (the `variables` pytree from `module.init(...)`)"
        )
    if rcut is None or float(rcut) <= 0.0:
        inferred = getattr(module, "rcut", None) or getattr(module, "r_max", None)
        if inferred is None:
            raise ValueError(
                "Flax adapter requires positive `rcut` when not set on the module"
            )
        rcut = float(inferred)
    if not species:
        raise ValueError("Flax adapter requires a non-empty `species` sequence")

    call_target = type(module).__call__ if callable(module) else module
    arity = _infer_callable_arity(call_target, has_leading_params=callable(module))

    if arity >= 6:

        def _flax_edge_6(ev: Any, di: Any, si: Any, dt: Any, dte: Any, ste: Any) -> Any:
            return module.apply(params, ev, di, si, dt, dte, ste)

        edge_fn: typing.Callable[..., Any] = _flax_edge_6
    else:

        def _flax_edge_4(ev: Any, di: Any, si: Any, dt: Any) -> Any:
            return module.apply(params, ev, di, si, dt)

        edge_fn = _flax_edge_4

    arch = f"jax-flax-{type(module).__name__.lower()}"
    return edge_fn, float(rcut), species, arch


def _adapt_grace(
    model: Any,
    *,
    params: Any,
    rcut: float | None,
    species: tuple[str, ...] | None,
) -> tuple[typing.Callable[..., Any], float, tuple[str, ...], str]:
    """Adapt an unmodified GRACE (``tensorpotential``) Flax/JAX model."""
    import jax.numpy as jnp

    inferred_rcut = (
        float(rcut)
        if rcut is not None
        else float(getattr(model, "rcut", None) or getattr(model, "cutoff", 0.0))
    )
    if inferred_rcut <= 0.0:
        raise ValueError(
            "GRACE adapter requires positive `rcut` when not exposed on the model"
        )
    if species is None:
        raw_sp = getattr(model, "elements", None) or getattr(model, "species", None)
        if not raw_sp:
            raise ValueError(
                "GRACE adapter requires `species` when not exposed on the model"
            )
        species = tuple(str(s) for s in raw_sp)

    use_apply = hasattr(model, "apply") and callable(model.apply)
    if use_apply and params is None:
        params = getattr(model, "params", None)
    if use_apply and params is None:
        raise ValueError("GRACE Flax model requires `params=...`")

    def _grace_edge_forward(ev: Any, di: Any, si: Any, dt: Any) -> tuple[Any, Any]:
        # Standard GRACE graph dictionary consumed by tensorpotential's pure-JAX forward.
        graph = {
            "edge_vectors": ev,
            "receivers": di,
            "senders": si,
            "atom_types": dt,
            "n_atoms": dt.shape[0],
        }
        out = model.apply(params, graph) if use_apply else model(graph)
        if isinstance(out, dict):
            atom_e = out.get("atomic_energies", out.get("energies"))
            total_e = out.get("energy", jnp.sum(atom_e))
            return total_e, atom_e
        if isinstance(out, tuple) and len(out) == 2:
            return out
        atom_e = jnp.reshape(out, (-1,))
        return jnp.sum(atom_e), atom_e

    return _grace_edge_forward, inferred_rcut, species, "jax-grace"


def adapt_jax_mlip(
    model_or_fn: Any,
    *,
    params: Any = None,
    adapter: str = "auto",
    rcut: float | None = None,
    species: list[str] | tuple[str, ...] | None = None,
) -> tuple[typing.Callable[..., Any], float, tuple[str, ...], str]:
    """Normalize a JAX/Flax MLIP module or callable into an edge-graph tracer entry.

    Returns ``(edge_fn, rcut, species_tuple, architecture)``.
    """
    sp_tuple = tuple(str(s) for s in species) if species is not None else None
    mode = str(adapter).strip().lower()

    if mode == "grace" or (mode == "auto" and _is_grace_model(model_or_fn)):
        return _adapt_grace(model_or_fn, params=params, rcut=rcut, species=sp_tuple)

    if mode == "flax" or (mode == "auto" and _is_flax_module(model_or_fn)):
        return _adapt_flax(model_or_fn, params=params, rcut=rcut, species=sp_tuple)

    if mode not in ("auto", "callable", "raw"):
        raise ValueError(
            f"Unknown JAX MLIP adapter {adapter!r}; expected 'auto', 'flax', 'grace', or 'callable'"
        )
    if rcut is None or float(rcut) <= 0.0:
        raise ValueError(
            "jax_potential requires positive `rcut` for generic JAX callables"
        )
    if not sp_tuple:
        raise ValueError(
            "jax_potential requires a non-empty `species` sequence for generic JAX callables"
        )

    if params is not None:
        arity = _infer_callable_arity(model_or_fn, has_leading_params=True)
        if arity >= 6:

            def _bound_6(ev: Any, di: Any, si: Any, dt: Any, dte: Any, ste: Any) -> Any:
                return model_or_fn(params, ev, di, si, dt, dte, ste)

            edge_fn: typing.Callable[..., Any] = _bound_6
        else:

            def _bound_4(ev: Any, di: Any, si: Any, dt: Any) -> Any:
                return model_or_fn(params, ev, di, si, dt)

            edge_fn = _bound_4
    else:
        edge_fn = model_or_fn

    arch_name = getattr(model_or_fn, "__name__", None) or type(model_or_fn).__name__
    arch = f"jax-{''.join(c if c.isalnum() or c == '_' else '_' for c in str(arch_name).lower())}"
    return edge_fn, float(rcut), sp_tuple, arch
