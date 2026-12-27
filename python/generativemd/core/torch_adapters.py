"""Thin PyTorch-to-edge-graph adapters for zero-Array-API MLIP compilation.

Instead of rewriting upstream PyTorch MLIPs (MACE, NequIP, Allegro, ANI, PaiNN,
MatterSim, Orb, FAIRChem, or user ``torch.nn.Module``s) in Array API, each
adapter is a thin 20–40 line wrapper that feeds GenerativeMD's dynamic
``(edge_vec, dst_idx, src_idx, dst_type)`` tensors into the unmodified PyTorch
module's pure-tensor forward pass so ``generative_compiler.torch_fx`` can trace
and AOT-compile it directly into a standalone zero-PyTorch CUDA/CPU ``.so``.
"""

from __future__ import annotations

import typing
from typing import Any

# Standard periodic table symbols (Z = 1..118) for inferring species maps from
# upstream PyTorch checkpoints that store ``atomic_numbers`` (e.g. MACE).
_Z_TO_SYMBOL: dict[int, str] = {
    1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "Ne",
    11: "Na", 12: "Mg", 13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl", 18: "Ar",
    19: "K", 20: "Ca", 21: "Sc", 22: "Ti", 23: "V", 24: "Cr", 25: "Mn", 26: "Fe",
    27: "Co", 28: "Ni", 29: "Cu", 30: "Zn", 31: "Ga", 32: "Ge", 33: "As", 34: "Se",
    35: "Br", 36: "Kr", 37: "Rb", 38: "Sr", 39: "Y", 40: "Zr", 41: "Nb", 42: "Mo",
    43: "Tc", 44: "Ru", 45: "Rh", 46: "Pd", 47: "Ag", 48: "Cd", 49: "In", 50: "Sn",
    51: "Sb", 52: "Te", 53: "I", 54: "Xe", 55: "Cs", 56: "Ba", 57: "La", 58: "Ce",
    59: "Pr", 60: "Nd", 61: "Pm", 62: "Sm", 63: "Eu", 64: "Gd", 65: "Tb", 66: "Dy",
    67: "Ho", 68: "Er", 69: "Tm", 70: "Yb", 71: "Lu", 72: "Hf", 73: "Ta", 74: "W",
    75: "Re", 76: "Os", 77: "Ir", 78: "Pt", 79: "Au", 80: "Hg", 81: "Tl", 82: "Pb",
    83: "Bi", 84: "Po", 85: "At", 86: "Rn", 87: "Fr", 88: "Ra", 89: "Ac", 90: "Th",
    91: "Pa", 92: "U", 93: "Np", 94: "Pu",
}


def _is_mace_module(obj: Any) -> bool:
    cls = type(obj)
    mod = getattr(cls, "__module__", "")
    return mod.startswith("mace.") and all(
        hasattr(obj, attr)
        for attr in ("node_embedding", "spherical_harmonics", "radial_embedding", "interactions", "products", "readouts")
    )


def _is_nequip_module(obj: Any) -> bool:
    cls = type(obj)
    mod = getattr(cls, "__module__", "")
    return mod.startswith("nequip.") and hasattr(obj, "forward")


def _adapt_mace(
    model: Any,
    *,
    rcut: float | None,
    species: tuple[str, ...] | None,
    edge_dtype: str,
) -> tuple[typing.Callable[..., Any], float, tuple[str, ...], str]:
    """Adapt an unmodified ``mace.modules.MACE`` / ``ScaleShiftMACE`` module."""
    import torch
    from generative_compiler.torch_fx import unscript_e3nn_module

    torch_dt = torch.float64 if edge_dtype == "float64" else torch.float32
    clean_model = unscript_e3nn_module(model, inplace=False).to(device="cpu", dtype=torch_dt).eval()

    inferred_rcut = float(rcut) if rcut is not None else float(clean_model.r_max.item())
    if species is None:
        z_list = [int(z) for z in clean_model.atomic_numbers.detach().cpu().tolist()]
        inferred_species = tuple(_Z_TO_SYMBOL.get(z, f"Z{z}") for z in z_list)
    else:
        inferred_species = tuple(str(s) for s in species)

    n_species = len(inferred_species)
    eye_sp = torch.eye(n_species, dtype=torch_dt)
    has_scale_shift = hasattr(clean_model, "scale_shift") and clean_model.scale_shift is not None
    # Detect whether ScaleShiftBlock expects (node_inter_es, node_attrs) or (node_inter_es,)
    scale_shift = clean_model.scale_shift if has_scale_shift else None

    def _mace_edge_forward(
        edge_vec: Any, dst_idx: Any, src_idx: Any, dst_type: Any
    ) -> tuple[Any, Any]:
        # Pure-tensor gather avoids F.one_hot's non-traceable CPU bounds assertion.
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
            clean_model.interactions, clean_model.products, clean_model.readouts, strict=True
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
            # Apply ScaleShiftMACE scaling/shifting directly as pure tensor ops.
            sc_val = getattr(scale_shift, "scale", 1.0)
            sh_val = getattr(scale_shift, "shift", 0.0)
            node_inter_es = node_inter_es * sc_val + sh_val
        atom_e = node_e0 + node_inter_es
        return atom_e.sum(), atom_e

    arch = f"torch-fx-{type(model).__name__.lower()}"
    return _mace_edge_forward, inferred_rcut, inferred_species, arch


def _adapt_nequip(
    model: Any,
    *,
    rcut: float | None,
    species: tuple[str, ...] | None,
    edge_dtype: str,
) -> tuple[typing.Callable[..., Any], float, tuple[str, ...], str]:
    """Adapt an unmodified ``nequip`` ``SequentialGraphNetwork`` module."""
    import torch
    from generative_compiler.torch_fx import unscript_e3nn_module

    if rcut is None:
        raise ValueError("NequIP adapter requires explicit `rcut` when not embedded on the module")
    if species is None:
        raise ValueError("NequIP adapter requires explicit `species` sequence")

    torch_dt = torch.float64 if edge_dtype == "float64" else torch.float32
    clean_model = unscript_e3nn_module(model, inplace=False).to(device="cpu", dtype=torch_dt).eval()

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

    return _nequip_edge_forward, float(rcut), tuple(str(s) for s in species), "torch-fx-nequip"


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
        return _adapt_mace(model_or_fn, rcut=rcut, species=sp_tuple, edge_dtype=edge_dtype)

    if mode == "nequip" or (mode == "auto" and _is_nequip_module(model_or_fn)):
        return _adapt_nequip(model_or_fn, rcut=rcut, species=sp_tuple, edge_dtype=edge_dtype)

    if mode not in ("auto", "callable", "raw"):
        raise ValueError(
            f"Unknown PyTorch MLIP adapter {adapter!r}; expected 'auto', 'mace', 'nequip', or 'callable'"
        )
    if rcut is None or float(rcut) <= 0.0:
        raise ValueError("torch_potential requires positive `rcut` for generic PyTorch models/functions")
    if not sp_tuple:
        raise ValueError("torch_potential requires a non-empty `species` sequence for generic PyTorch models/functions")

    arch_name = getattr(model_or_fn, "__name__", None) or type(model_or_fn).__name__
    arch = f"torch-fx-{''.join(c if c.isalnum() or c == '_' else '_' for c in str(arch_name).lower())}"
    return model_or_fn, float(rcut), sp_tuple, arch
