"""Thin PyTorch-to-edge-graph adapters for zero-Array-API MLIP compilation.

Instead of rewriting upstream PyTorch MLIPs (MACE, NequIP, Allegro, SevenNet,
Orb, MatterSim, PET-MAD, FAIRChem eSEN/eqV2/UMA, TorchANI, or custom
``torch.nn.Module``s) in Array API, each adapter is a thin 20–35 line wrapper
that feeds GenerativeMD's dynamic ``(edge_vec, dst_idx, src_idx, dst_type)``
tensors into the unmodified PyTorch module's pure-tensor forward pass so
``generative_compiler.torch_fx`` traces and AOT-compiles it directly into a
standalone zero-PyTorch CUDA/CPU ``.so``.
"""

from __future__ import annotations

import typing
from typing import Any

from .system import Z_TO_SYMBOL as _Z_TO_SYMBOL

TORCH_ADAPTERS: tuple[str, ...] = (
    "mace",
    "nequip",
    "allegro",
    "sevennet",
    "orb",
    "mattersim",
    "pet",
    "fairchem",
    "torchani",
    "callable",
)


def _mod_prefix(obj: Any) -> str:
    return getattr(type(obj), "__module__", "")


def _is_mace_module(obj: Any) -> bool:
    return _mod_prefix(obj).startswith("mace.") and all(
        hasattr(obj, attr)
        for attr in (
            "node_embedding",
            "spherical_harmonics",
            "radial_embedding",
            "interactions",
            "products",
            "readouts",
        )
    )


def _is_nequip_or_allegro(obj: Any) -> str | None:
    mod = _mod_prefix(obj)
    if mod.startswith("allegro."):
        return "allegro"
    if mod.startswith("nequip.") and hasattr(obj, "forward"):
        # Allegro models are often wrapped in nequip.nn.SequentialGraphNetwork.
        name = type(obj).__name__.lower()
        if "allegro" in name or any(
            "allegro" in type(m).__module__ for m in obj.modules()
        ):
            return "allegro"
        return "nequip"
    return None


def _is_sevennet_module(obj: Any) -> bool:
    return _mod_prefix(obj).startswith("sevenn.") and hasattr(obj, "forward")


def _is_orb_module(obj: Any) -> bool:
    return _mod_prefix(obj).startswith("orb_models.") and hasattr(obj, "forward")


def _is_mattersim_module(obj: Any) -> bool:
    return _mod_prefix(obj).startswith("mattersim.") and hasattr(obj, "forward")


def _is_pet_module(obj: Any) -> bool:
    mod = _mod_prefix(obj)
    return mod.startswith(("pet.", "upet.", "metatrain.")) and hasattr(obj, "forward")


def _is_fairchem_module(obj: Any) -> bool:
    mod = _mod_prefix(obj)
    return mod.startswith(("fairchem.", "ocpmodels.")) and hasattr(obj, "forward")


def _is_torchani_module(obj: Any) -> bool:
    return _mod_prefix(obj).startswith("torchani.") and hasattr(obj, "forward")


def _prepare_torch_module(
    model: Any, *, edge_dtype: str, unscript: bool = False
) -> Any:
    import torch

    torch_dt = torch.float64 if edge_dtype == "float64" else torch.float32
    target = model
    if unscript:
        from generativemd.compiler.torch_export import unscript_e3nn_module

        target = unscript_e3nn_module(model, inplace=False)
    return target.to(device="cpu", dtype=torch_dt).eval()


def _infer_species_from_z(z_values: typing.Sequence[int]) -> tuple[str, ...]:
    return tuple(_Z_TO_SYMBOL.get(int(z), f"Z{int(z)}") for z in z_values)


def _adapt_mace(
    model: Any,
    *,
    rcut: float | None,
    species: tuple[str, ...] | None,
    edge_dtype: str,
) -> tuple[typing.Callable[..., Any], float, tuple[str, ...], str]:
    """Adapt an unmodified ``mace.modules.MACE`` / ``ScaleShiftMACE`` module."""
    import torch

    torch_dt = torch.float64 if edge_dtype == "float64" else torch.float32
    clean_model = _prepare_torch_module(model, edge_dtype=edge_dtype, unscript=True)

    inferred_rcut = float(rcut) if rcut is not None else float(clean_model.r_max.item())
    if species is None:
        z_list = [int(z) for z in clean_model.atomic_numbers.detach().cpu().tolist()]
        inferred_species = _infer_species_from_z(z_list)
    else:
        inferred_species = tuple(str(s) for s in species)

    n_species = len(inferred_species)
    eye_sp = torch.eye(n_species, dtype=torch_dt)
    scale_shift = getattr(clean_model, "scale_shift", None)

    def _mace_edge_forward(
        edge_vec: Any, dst_idx: Any, src_idx: Any, dst_type: Any
    ) -> tuple[Any, Any]:
        node_attrs = eye_sp[dst_type]
        edge_index = torch.stack([src_idx, dst_idx], dim=0)
        lengths = torch.linalg.vector_norm(edge_vec, dim=-1, keepdim=True)
        node_feats = clean_model.node_embedding(node_attrs)
        edge_attrs = clean_model.spherical_harmonics(edge_vec)
        edge_feats, cutoff = clean_model.radial_embedding(
            lengths, node_attrs, edge_index, clean_model.atomic_numbers
        )
        node_e0 = clean_model.atomic_energies_fn(node_attrs).squeeze(-1)
        inter_es = []
        for interaction, product, readout in zip(
            clean_model.interactions,
            clean_model.products,
            clean_model.readouts,
            strict=True,
        ):
            node_feats, sc = interaction(
                node_attrs=node_attrs,
                node_feats=node_feats,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=edge_index,
                cutoff=cutoff,
            )
            node_feats = product(node_feats=node_feats, sc=sc, node_attrs=node_attrs)
            inter_es.append(readout(node_feats).squeeze(-1))
        node_inter_es = inter_es[0]
        for layer_e in inter_es[1:]:
            node_inter_es = node_inter_es + layer_e
        if scale_shift is not None:
            sc_val = getattr(scale_shift, "scale", 1.0)
            sh_val = getattr(scale_shift, "shift", 0.0)
            node_inter_es = node_inter_es * sc_val + sh_val
        atom_e = node_e0 + node_inter_es
        return atom_e.sum(), atom_e

    arch = f"torch-fx-{type(model).__name__.lower()}"
    return _mace_edge_forward, inferred_rcut, inferred_species, arch


def _adapt_nequip_family(
    model: Any,
    *,
    kind: str,
    rcut: float | None,
    species: tuple[str, ...] | None,
    edge_dtype: str,
) -> tuple[typing.Callable[..., Any], float, tuple[str, ...], str]:
    """Adapt an unmodified NequIP or Allegro ``SequentialGraphNetwork`` module."""
    import torch

    if rcut is None:
        inferred = getattr(model, "r_max", None) or getattr(model, "cutoff", None)
        if inferred is None:
            raise ValueError(
                f"{kind} adapter requires explicit `rcut` when not embedded on the module"
            )
        rcut = float(inferred)
    if not species:
        raise ValueError(f"{kind} adapter requires explicit `species` sequence")

    clean_model = _prepare_torch_module(model, edge_dtype=edge_dtype, unscript=True)

    def _nequip_edge_forward(
        edge_vec: Any, dst_idx: Any, src_idx: Any, dst_type: Any
    ) -> tuple[Any, Any]:
        data = {
            "edge_vectors": edge_vec,
            "edge_lengths": torch.linalg.vector_norm(edge_vec, dim=-1),
            "edge_index": torch.stack([src_idx, dst_idx], dim=0),
            "atom_types": dst_type,
        }
        out = clean_model(data)
        atom_e = out["atomic_energy"].squeeze(-1)
        return atom_e.sum(), atom_e

    return _nequip_edge_forward, float(rcut), species, f"torch-fx-{kind}"


def _adapt_graph_dict_module(
    model: Any,
    *,
    kind: str,
    rcut: float | None,
    species: tuple[str, ...] | None,
    edge_dtype: str,
    unscript: bool = False,
) -> tuple[typing.Callable[..., Any], float, tuple[str, ...], str]:
    """Generic thin adapter for PyTorch graph-dict MLIPs (SevenNet, Orb, MatterSim, PET, FAIRChem)."""
    import torch

    if rcut is None:
        for attr in ("cutoff", "r_max", "rcut", "max_radius"):
            val = getattr(model, attr, None)
            if val is not None:
                rcut = float(val.item() if hasattr(val, "item") else val)
                break
    if rcut is None or float(rcut) <= 0.0:
        raise ValueError(
            f"{kind} adapter requires positive `rcut` when not embedded on the module"
        )
    if not species:
        raise ValueError(f"{kind} adapter requires a non-empty `species` sequence")

    clean_model = _prepare_torch_module(model, edge_dtype=edge_dtype, unscript=unscript)

    def _graph_edge_forward(
        edge_vec: Any, dst_idx: Any, src_idx: Any, dst_type: Any
    ) -> tuple[Any, Any]:
        edge_lengths = torch.linalg.vector_norm(edge_vec, dim=-1)
        data = {
            "edge_vec": edge_vec,
            "edge_vectors": edge_vec,
            "edge_lengths": edge_lengths,
            "edge_index": torch.stack([src_idx, dst_idx], dim=0),
            "dst_idx": dst_idx,
            "src_idx": src_idx,
            "atom_types": dst_type,
            "atomic_numbers": dst_type,
        }
        out = clean_model(data)
        if isinstance(out, dict):
            for key in (
                "atomic_energy",
                "atomic_energies",
                "node_energy",
                "per_atom_energy",
            ):
                if key in out:
                    atom_e = out[key].squeeze(-1)
                    return atom_e.sum(), atom_e
            tot = out.get("total_energy", out.get("energy"))
            if tot is not None:
                return tot.sum(), None
        if isinstance(out, tuple) and len(out) == 2:
            return out
        out_t = out.squeeze(-1) if getattr(out, "ndim", 0) > 1 else out
        return out_t.sum(), (out_t if getattr(out_t, "ndim", 0) == 1 else None)

    return _graph_edge_forward, float(rcut), species, f"torch-fx-{kind}"


def adapt_torch_mlip(
    model_or_fn: Any,
    *,
    adapter: str = "auto",
    rcut: float | None = None,
    species: list[str] | tuple[str, ...] | None = None,
    edge_dtype: str = "float32",
) -> tuple[typing.Callable[..., Any], float, tuple[str, ...], str]:
    """Normalize a PyTorch MLIP ``nn.Module`` or callable into an edge-graph tracer entry.

    Returns ``(edge_fn, rcut, species_tuple, architecture)``.
    """
    sp_tuple = tuple(str(s) for s in species) if species is not None else None
    mode = str(adapter).strip().lower()

    if mode == "mace" or (mode == "auto" and _is_mace_module(model_or_fn)):
        return _adapt_mace(
            model_or_fn, rcut=rcut, species=sp_tuple, edge_dtype=edge_dtype
        )

    if mode in ("nequip", "allegro"):
        return _adapt_nequip_family(
            model_or_fn, kind=mode, rcut=rcut, species=sp_tuple, edge_dtype=edge_dtype
        )
    if mode == "auto":
        nf = _is_nequip_or_allegro(model_or_fn)
        if nf is not None:
            return _adapt_nequip_family(
                model_or_fn, kind=nf, rcut=rcut, species=sp_tuple, edge_dtype=edge_dtype
            )

    for kind, pred, needs_unscript in (
        ("sevennet", _is_sevennet_module, True),
        ("orb", _is_orb_module, False),
        ("mattersim", _is_mattersim_module, False),
        ("pet", _is_pet_module, False),
        ("fairchem", _is_fairchem_module, True),
        ("torchani", _is_torchani_module, False),
    ):
        if mode == kind or (mode == "auto" and pred(model_or_fn)):
            return _adapt_graph_dict_module(
                model_or_fn,
                kind=kind,
                rcut=rcut,
                species=sp_tuple,
                edge_dtype=edge_dtype,
                unscript=needs_unscript,
            )

    if mode not in ("auto", "callable", "raw"):
        raise ValueError(
            f"Unknown PyTorch MLIP adapter {adapter!r}; expected 'auto' or one of {TORCH_ADAPTERS}"
        )
    if rcut is None or float(rcut) <= 0.0:
        raise ValueError(
            "torch_potential requires positive `rcut` for generic PyTorch models/functions"
        )
    if not sp_tuple:
        raise ValueError(
            "torch_potential requires a non-empty `species` sequence for generic PyTorch models/functions"
        )

    arch_name = getattr(model_or_fn, "__name__", None) or type(model_or_fn).__name__
    arch = f"torch-fx-{''.join(c if c.isalnum() or c == '_' else '_' for c in str(arch_name).lower())}"
    return model_or_fn, float(rcut), sp_tuple, arch
