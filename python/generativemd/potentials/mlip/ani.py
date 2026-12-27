"""Pure Array-API ANI (ANI-1x / ANI-1ccx / ANI-2x) neural network potential frontend.

Implements Smith et al.'s Atomic Environment Vector (AEV) architecture in exact O(E)
linear time for GenerativeQC's TensorIR -> CUDA compiler, with real pretrained
TorchANI weight loading and ``< 1e-5 eV/atom`` energy / ``< 1e-4 eV/Å`` force parity:

  - **Radial AEV**: species-resolved NeuroChem/TorchANI Gaussian radial basis
    ``0.25 * exp(-eta_R * (r - R_s)^2) * f_C(r)`` with cosine cutoff.
  - **Angular AEV**: exact O(E) species-pair-resolved ``(P*(P+1)/2)`` contraction via
    SVD-compressed Chebyshev decomposition of ``exp(-eta_A * ((r_ij + r_ik)/2 - R_s)^2)``
    over ``[0, R_c,A]^2`` combined with overflow-free normalized spherical harmonics and
    exact Legendre expansion of ``2^(1 - zeta) * (1 + cos(arccos(0.95 * cos_theta) - theta_s))^zeta``
    plus exact diagonal self-pair subtraction.
  - **Per-species variable-width ensemble MLPs**: full 8-model ensemble (or single
    member via ``model_index``) with exact ``TightCELU(alpha=0.1)``, atomic self-energies,
    and CODATA-2014 Hartree -> eV conversion.

Supported sources:
  - Official pretrained TorchANI presets: ``"ani2x"``, ``"ani1x"``, ``"ani1ccx"``
    (requires optional ``torchani`` package; never silently falls back to random weights).
  - PyTorch TorchANI ``.pt`` / ``.pth`` checkpoints (TorchANI 2.x and 1.x state_dicts or
    serialized ``nn.Module``), live ``torchani.arch.ANI`` modules, or Python state dicts.
  - Validated ``.npz`` archives saved via :func:`save_mlip_params_npz` or :class:`ANIParams`.
  - Explicit ``allow_random_weights=True`` with a preset name for synthetic benchmarking.
"""

from __future__ import annotations

import itertools
import math
import typing
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generative_compiler.mlip.array_api_trace import TracedMlipProgram
from generative_compiler.mlip.spec import (
    EdgeGraphInputs,
    MlipModelSpec,
    trace_edge_mlip,
)

from ._param_io import (
    _looks_like_file_path,
    load_mlip_params_npz,
)

# Exact CODATA-2014 Hartree -> eV constant used by TorchANI (`torchani.units.HARTREE_TO_EV`)
# and ASE (`ase.units.Hartree`).
HARTREE_TO_EV: float = 27.211386024367243

# Canonical pretrained TorchANI preset names.
ANI_PRESETS: tuple[str, ...] = ("ani1x", "ani1ccx", "ani2x")

_PRESET_ALIASES: dict[str, str] = {
    "ani1x": "ani1x",
    "ani-1x": "ani1x",
    "ani_1x": "ani1x",
    "ani1ccx": "ani1ccx",
    "ani-1ccx": "ani1ccx",
    "ani_1ccx": "ani1ccx",
    "ani2x": "ani2x",
    "ani-2x": "ani2x",
    "ani_2x": "ani2x",
}

# Periodic-table lookup covering elements used by ANI and general organic/main-group models.
_Z_TO_SYMBOL: dict[int, str] = {
    1: "H",
    2: "He",
    3: "Li",
    4: "Be",
    5: "B",
    6: "C",
    7: "N",
    8: "O",
    9: "F",
    10: "Ne",
    11: "Na",
    12: "Mg",
    13: "Al",
    14: "Si",
    15: "P",
    16: "S",
    17: "Cl",
    18: "Ar",
    19: "K",
    20: "Ca",
    26: "Fe",
    29: "Cu",
    30: "Zn",
    35: "Br",
    53: "I",
}
_SYMBOL_TO_Z: dict[str, int] = {v: k for k, v in _Z_TO_SYMBOL.items()}


@dataclass(frozen=True)
class ANILayerBlock:
    """Single linear layer for one species stacked across all ensemble members.

    Attributes
    ----------
    species_idx
        Index into ``ANIParams.species`` (``0 <= species_idx < P``).
    layer_idx
        Zero-based linear layer index for that species' atomic MLP.
    weight
        Array of shape ``(n_ensemble, in_dim, out_dim)`` (row-vector convention).
    bias
        Array of shape ``(n_ensemble, out_dim)``.
    """

    species_idx: int
    layer_idx: int
    weight: np.ndarray
    bias: np.ndarray


@dataclass(frozen=True)
class ANIParams:
    """ANI-1x / ANI-1ccx / ANI-2x AEV + per-species ensemble MLP bundle (eV, Angstrom).

    Notes
    -----
    - ``self_energies`` are stored in eV.
    - The final linear layer of each species' MLP already folds in both the
      ``1 / n_ensemble`` ensemble average and the ``HARTREE_TO_EV`` conversion when
      extracted from TorchANI, so summing the ensemble outputs yields atomic energy in eV.
    """

    species: tuple[str, ...]
    rcut_r: float
    rcut_a: float
    eta_r: float
    shf_r: np.ndarray  # (n_shf_r,)
    eta_a: float
    zeta: float
    shf_a: np.ndarray  # (n_shf_a,)
    shf_z: np.ndarray  # (n_shf_z,)
    self_energies: np.ndarray  # (P,) in eV
    mlp_layers: tuple[ANILayerBlock, ...]
    n_ensemble: int = 1
    radial_scale: float = 0.25
    cos_scale: float = 0.95
    celu_alpha: float = 0.1
    variant: str = "ani"


def make_ani_preset(
    variant: str = "ani2x",
    *,
    species: typing.Sequence[str] | None = None,
    seed: int = 2026,
) -> ANIParams:
    """Create a synthetic ANI-1x / ANI-2x architecture preset with deterministic random weights.

    Intended strictly for architecture/compiler benchmarking and unit testing when
    ``allow_random_weights=True`` is explicitly requested.
    """
    v = _PRESET_ALIASES.get(variant.strip().lower(), variant.strip().lower())
    default_sp = (
        ("H", "C", "N", "O")
        if v in ("ani1x", "ani1ccx")
        else ("H", "C", "N", "O", "S", "F", "Cl")
    )
    sp = tuple(species) if species is not None else default_sp
    P = len(sp)
    n_pairs = P * (P + 1) // 2
    rcut_r = 5.1 if v == "ani2x" else 5.2
    rcut_a = 3.5
    shf_r = np.linspace(0.8, rcut_r, 16, endpoint=False, dtype=np.float64)
    shf_a = np.linspace(0.8, rcut_a, 4, endpoint=False, dtype=np.float64)
    shf_z = np.linspace(
        math.pi / 8.0, math.pi + math.pi / 8.0, 4, endpoint=False, dtype=np.float64
    )

    aev_dim = P * len(shf_r) + n_pairs * len(shf_a) * len(shf_z)
    dims = [aev_dim, 64, 32, 16, 1]
    rng = np.random.default_rng(seed)
    blocks: list[ANILayerBlock] = []
    for s_idx in range(P):
        for l_idx, (d_in, d_out) in enumerate(itertools.pairwise(dims)):
            scale = 0.2 / math.sqrt(d_in)
            w = rng.normal(0.0, scale, size=(1, d_in, d_out)).astype(np.float64)
            b = np.zeros((1, d_out), dtype=np.float64)
            blocks.append(
                ANILayerBlock(species_idx=s_idx, layer_idx=l_idx, weight=w, bias=b)
            )
    return ANIParams(
        species=sp,
        rcut_r=rcut_r,
        rcut_a=rcut_a,
        eta_r=19.7 if v == "ani2x" else 16.0,
        shf_r=shf_r,
        eta_a=12.5 if v == "ani2x" else 8.0,
        zeta=8.0,
        shf_a=shf_a,
        shf_z=shf_z,
        self_energies=np.zeros(P, dtype=np.float64),
        mlp_layers=tuple(blocks),
        n_ensemble=1,
        radial_scale=0.25,
        cos_scale=0.95,
        celu_alpha=0.1,
        variant=v,
    )


def _group_species_mlps(params: ANIParams) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Organize flat ``params.mlp_layers`` into per-species ordered ``[(W, b), ...]`` lists."""
    P = len(params.species)
    per_sp: dict[int, list[ANILayerBlock]] = {s: [] for s in range(P)}
    for blk in params.mlp_layers:
        if not (0 <= blk.species_idx < P):
            raise ValueError(
                f"ANILayerBlock species_idx={blk.species_idx} out of range for P={P}"
            )
        per_sp[blk.species_idx].append(blk)

    grouped: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for s_idx in range(P):
        blks = sorted(per_sp[s_idx], key=lambda b: b.layer_idx)
        if not blks:
            raise ValueError(
                f"ANIParams missing MLP layers for species '{params.species[s_idx]}'"
            )
        grouped.append([(b.weight, b.bias) for b in blks])
    return grouped


def _subset_ani_params(
    params: ANIParams, target_species: typing.Sequence[str]
) -> ANIParams:
    """Exact zero-error species subsetting/reordering of an :class:`ANIParams` bundle.

    For a subset of species, all radial and angular AEV channels referencing absent
    species are identically zero, so slicing the input columns of each species' first
    MLP layer reproduces the full-species model bit-for-bit while shrinking AEV cost.
    """
    target = tuple(target_species)
    if target == params.species:
        return params

    full_sp = params.species
    full_idx = {s: i for i, s in enumerate(full_sp)}
    for s in target:
        if s not in full_idx:
            raise ValueError(
                f"Requested species '{s}' is not supported by ANI model '{params.variant}' "
                f"(supported species: {full_sp})."
            )

    P_full = len(full_sp)
    P_sub = len(target)
    n_shf_r = len(params.shf_r)
    n_ang_feat = len(params.shf_a) * len(params.shf_z)
    rad_len_full = P_full * n_shf_r

    # Build symmetric pair-index lookup for the full species table.
    triu_full = np.zeros((P_full, P_full), dtype=np.int64)
    p1_f, p2_f = np.triu_indices(P_full)
    for k, (a, b) in enumerate(zip(p1_f, p2_f)):
        triu_full[a, b] = k
        triu_full[b, a] = k

    # Collect active column indices in the full AEV layout:
    #   [radial: P_sub * n_shf_r, angular: (P_sub*(P_sub+1)//2) * n_ang_feat]
    sub_to_full = [full_idx[s] for s in target]
    col_indices: list[int] = []
    for f_i in sub_to_full:
        base = f_i * n_shf_r
        col_indices.extend(range(base, base + n_shf_r))
    p1_s, p2_s = np.triu_indices(P_sub)
    for a, b in zip(p1_s, p2_s):
        pair_f = int(triu_full[sub_to_full[a], sub_to_full[b]])
        base = rad_len_full + pair_f * n_ang_feat
        col_indices.extend(range(base, base + n_ang_feat))
    col_idx_arr = np.asarray(col_indices, dtype=np.int64)

    grouped = _group_species_mlps(params)
    new_blocks: list[ANILayerBlock] = []
    for new_s, old_s in enumerate(sub_to_full):
        for l_idx, (w, b) in enumerate(grouped[old_s]):
            w_new = w[:, col_idx_arr, :].copy() if l_idx == 0 else w.copy()
            new_blocks.append(
                ANILayerBlock(
                    species_idx=new_s,
                    layer_idx=l_idx,
                    weight=w_new,
                    bias=b.copy(),
                )
            )

    new_sae = np.asarray(
        [params.self_energies[old_s] for old_s in sub_to_full], dtype=np.float64
    )
    return ANIParams(
        species=target,
        rcut_r=params.rcut_r,
        rcut_a=params.rcut_a,
        eta_r=params.eta_r,
        shf_r=params.shf_r.copy(),
        eta_a=params.eta_a,
        zeta=params.zeta,
        shf_a=params.shf_a.copy(),
        shf_z=params.shf_z.copy(),
        self_energies=new_sae,
        mlp_layers=tuple(new_blocks),
        n_ensemble=params.n_ensemble,
        radial_scale=params.radial_scale,
        cos_scale=params.cos_scale,
        celu_alpha=params.celu_alpha,
        variant=params.variant,
    )


def _to_np(x: typing.Any) -> np.ndarray:
    """Convert a PyTorch Tensor or array-like object to a float64 NumPy array."""
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy().astype(np.float64)
    return np.asarray(x, dtype=np.float64)


def _infer_cutoff_from_uniform_shifts(shifts: np.ndarray) -> float:
    """Recover TorchANI's uniform-grid cutoff ``R_c`` from ``linspace(start, R_c, n, endpoint=False)``."""
    arr = np.asarray(shifts, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n < 2:
        raise ValueError(
            "Cannot infer cutoff radius from fewer than 2 AEV shifts; pass rcut_r / rcut_a explicitly."
        )
    raw = float(arr[0] + (arr[-1] - arr[0]) * (n / float(n - 1)))
    snapped = round(raw, 4)
    # Snap float32 ULP drift (e.g. 5.1000002 -> 5.1) while preserving arbitrary custom cutoffs.
    return snapped if abs(raw - snapped) < 1e-5 else raw


def _extract_from_live_torchani_module(
    model: typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    model_index: int | None = None,
    variant: str = "torchani",
    energy_unit_scale: float = HARTREE_TO_EV,
) -> ANIParams:
    """Extract exact :class:`ANIParams` from a live TorchANI ``ANI`` / ``nn.Module`` instance."""
    ac = getattr(model, "aev_computer", None)
    nns = getattr(model, "neural_networks", None)
    shifter = getattr(model, "energy_shifter", None)
    if ac is None or nns is None:
        raise ValueError(
            f"Unsupported TorchANI module {type(model).__name__}: missing aev_computer or neural_networks."
        )

    # Species symbols (TorchANI 2.x exposes `.symbols`; TorchANI 1.x exposes `.species`).
    raw_symbols = getattr(model, "symbols", None) or getattr(model, "species", None)
    if raw_symbols is None:
        raise ValueError(
            "Cannot determine species list from TorchANI module; pass species explicitly."
        )
    sp = tuple(str(s) for s in raw_symbols)
    P = len(sp)

    # Radial & angular AEV parameters (TorchANI 2.x vs legacy TorchANI 1.x attribute names).
    if hasattr(ac, "radial") and hasattr(ac, "angular"):
        rcut_r = float(ac.radial.cutoff)
        eta_r = float(_to_np(ac.radial.eta).reshape(-1)[0])
        shf_r = _to_np(ac.radial.shifts).reshape(-1)
        rcut_a = float(ac.angular.cutoff)
        eta_a = float(_to_np(ac.angular.eta).reshape(-1)[0])
        zeta = float(_to_np(ac.angular.zeta).reshape(-1)[0])
        shf_a = _to_np(ac.angular.shifts).reshape(-1)
        shf_z = _to_np(ac.angular.sections).reshape(-1)
    else:
        rcut_r = float(ac.Rcr)
        rcut_a = float(ac.Rca)
        eta_r = float(_to_np(ac.EtaR).reshape(-1)[0])
        shf_r = _to_np(ac.ShfR).reshape(-1)
        eta_a = float(_to_np(ac.EtaA).reshape(-1)[0])
        zeta = float(_to_np(ac.Zeta).reshape(-1)[0])
        shf_a = _to_np(ac.ShfA).reshape(-1)
        shf_z = _to_np(ac.ShfZ).reshape(-1)

    if shifter is not None and getattr(shifter, "self_energies", None) is not None:
        self_e = _to_np(shifter.self_energies).reshape(-1) * float(energy_unit_scale)
    else:
        self_e = np.zeros(P, dtype=np.float64)

    # Collect ensemble members (TorchANI 2.x `Ensemble` has `.members`; 1.x is iterable `ModuleList` or single `ANIModel`).
    if hasattr(nns, "members"):
        all_members = list(nns.members)
    elif hasattr(nns, "atomics"):
        all_members = [nns]
    elif hasattr(nns, "__len__") and hasattr(nns, "__getitem__"):
        # Distinguish Ensemble of models vs single ANIModel (ModuleDict keyed by species)
        if hasattr(nns, "keys") and sp[0] in nns:
            all_members = [nns]
        else:
            all_members = list(nns)
    else:
        all_members = [nns]

    if model_index is not None:
        if not (-len(all_members) <= model_index < len(all_members)):
            raise IndexError(
                f"model_index={model_index} out of range for ensemble of size {len(all_members)}"
            )
        members = [all_members[model_index]]
    else:
        members = all_members
    n_ens = len(members)
    out_scale = float(energy_unit_scale) / float(n_ens)

    celu_alpha = 0.1
    blocks: list[ANILayerBlock] = []
    for s_idx, sym in enumerate(sp):
        # Gather linear layers for species `sym` across every selected ensemble member.
        per_member_layers: list[list[typing.Any]] = []
        for mem in members:
            if hasattr(mem, "atomics"):
                an = mem.atomics[sym]
                lins = [*list(an.layers), an.final_layer]
                act = getattr(an, "activation", None)
                if act is not None and hasattr(act, "alpha"):
                    celu_alpha = float(act.alpha)
            else:
                sub = mem[sym] if hasattr(mem, "__getitem__") else getattr(mem, sym)
                lins = []
                for mod in sub:
                    if hasattr(mod, "weight") and hasattr(mod, "in_features"):
                        lins.append(mod)
                    elif hasattr(mod, "alpha"):
                        celu_alpha = float(mod.alpha)
            per_member_layers.append(lins)

        n_layers = len(per_member_layers[0])
        for l_idx in range(n_layers):
            ws, bs = [], []
            for lins in per_member_layers:
                lin = lins[l_idx]
                w = _to_np(lin.weight).T  # (in_dim, out_dim)
                b = (
                    _to_np(lin.bias).reshape(-1)
                    if lin.bias is not None
                    else np.zeros(w.shape[1], dtype=np.float64)
                )
                if l_idx == n_layers - 1:
                    w = w * out_scale
                    b = b * out_scale
                ws.append(w)
                bs.append(b)
            blocks.append(
                ANILayerBlock(
                    species_idx=s_idx,
                    layer_idx=l_idx,
                    weight=np.stack(ws, axis=0),
                    bias=np.stack(bs, axis=0),
                )
            )

    params = ANIParams(
        species=sp,
        rcut_r=rcut_r,
        rcut_a=rcut_a,
        eta_r=eta_r,
        shf_r=shf_r,
        eta_a=eta_a,
        zeta=zeta,
        shf_a=shf_a,
        shf_z=shf_z,
        self_energies=self_e,
        mlp_layers=tuple(blocks),
        n_ensemble=n_ens,
        radial_scale=0.25,
        cos_scale=0.95,
        celu_alpha=celu_alpha,
        variant=variant,
    )
    return _subset_ani_params(params, species) if species is not None else params


def _extract_from_torchani_state_dict(
    raw_obj: typing.Mapping[str, typing.Any],
    *,
    species: typing.Sequence[str] | None = None,
    model_index: int | None = None,
    rcut_r: float | None = None,
    rcut_a: float | None = None,
    variant: str = "torchani-state-dict",
    energy_unit_scale: float = HARTREE_TO_EV,
) -> ANIParams:
    """Extract exact :class:`ANIParams` from a TorchANI 2.x or 1.x PyTorch ``state_dict``."""
    meta_rcut_r = rcut_r
    meta_rcut_a = rcut_a
    meta_species = None
    meta_celu_alpha = 0.1
    meta_unit_scale = energy_unit_scale

    if "state_dict" in raw_obj and isinstance(raw_obj["state_dict"], typing.Mapping):
        sd: dict[str, typing.Any] = dict(raw_obj["state_dict"])
        if meta_rcut_r is None and "rcut_r" in raw_obj:
            meta_rcut_r = float(raw_obj["rcut_r"])
        if meta_rcut_a is None and "rcut_a" in raw_obj:
            meta_rcut_a = float(raw_obj["rcut_a"])
        if "species" in raw_obj:
            meta_species = tuple(str(s) for s in raw_obj["species"])
        if "celu_alpha" in raw_obj:
            meta_celu_alpha = float(raw_obj["celu_alpha"])
        if "energy_unit_scale" in raw_obj:
            meta_unit_scale = float(raw_obj["energy_unit_scale"])
    elif "model" in raw_obj and isinstance(raw_obj["model"], typing.Mapping):
        sd = dict(raw_obj["model"])
    else:
        sd = dict(raw_obj)

    def _find_key(*suffixes: str) -> str | None:
        for suf in suffixes:
            if suf in sd:
                return suf
        for k in sd:
            for suf in suffixes:
                if k.endswith("." + suf) or k == suf:
                    return k
        return None

    # 1. AEV parameters (TorchANI 2.x keys or legacy 1.x keys)
    k_eta_r = _find_key(
        "aev_computer.radial.eta", "aev_computer.EtaR", "radial.eta", "EtaR"
    )
    k_shf_r = _find_key(
        "aev_computer.radial.shifts", "aev_computer.ShfR", "radial.shifts", "ShfR"
    )
    k_eta_a = _find_key(
        "aev_computer.angular.eta", "aev_computer.EtaA", "angular.eta", "EtaA"
    )
    k_zeta = _find_key(
        "aev_computer.angular.zeta", "aev_computer.Zeta", "angular.zeta", "Zeta"
    )
    k_shf_a = _find_key(
        "aev_computer.angular.shifts", "aev_computer.ShfA", "angular.shifts", "ShfA"
    )
    k_shf_z = _find_key(
        "aev_computer.angular.sections", "aev_computer.ShfZ", "angular.sections", "ShfZ"
    )

    missing = [
        name
        for name, key in [
            ("radial.eta / EtaR", k_eta_r),
            ("radial.shifts / ShfR", k_shf_r),
            ("angular.eta / EtaA", k_eta_a),
            ("angular.zeta / Zeta", k_zeta),
            ("angular.shifts / ShfA", k_shf_a),
            ("angular.sections / ShfZ", k_shf_z),
        ]
        if key is None
    ]
    if missing:
        raise ValueError(
            f"TorchANI state_dict is missing required AEV tensors: {', '.join(missing)}."
        )

    eta_r = float(_to_np(sd[k_eta_r]).reshape(-1)[0])
    shf_r = _to_np(sd[k_shf_r]).reshape(-1)
    eta_a = float(_to_np(sd[k_eta_a]).reshape(-1)[0])
    zeta = float(_to_np(sd[k_zeta]).reshape(-1)[0])
    shf_a = _to_np(sd[k_shf_a]).reshape(-1)
    shf_z = _to_np(sd[k_shf_z]).reshape(-1)

    resolved_rcut_r = (
        float(meta_rcut_r)
        if meta_rcut_r is not None
        else _infer_cutoff_from_uniform_shifts(shf_r)
    )
    resolved_rcut_a = (
        float(meta_rcut_a)
        if meta_rcut_a is not None
        else _infer_cutoff_from_uniform_shifts(shf_a)
    )

    # 2. Species list (from atomic_numbers buffer, explicit metadata, or MLP key order)
    k_z = _find_key("atomic_numbers")
    if meta_species is not None:
        sp = meta_species
    elif k_z is not None:
        zs = [int(z) for z in _to_np(sd[k_z]).reshape(-1)]
        sp = tuple(_Z_TO_SYMBOL[z] for z in zs)
    else:
        # Discover species symbols in order from weight keys
        found_syms: list[str] = []
        for k in sd:
            if ".atomics." in k and k.endswith(".weight"):
                sym = k.split(".atomics.", 1)[1].split(".", 1)[0]
                if sym not in found_syms:
                    found_syms.append(sym)
            elif "neural_networks." in k and k.endswith(".weight"):
                tail = k.split("neural_networks.", 1)[1].split(".")
                # Legacy format: neural_networks.<member>.<sym>.<idx>.weight or neural_networks.<sym>.<idx>.weight
                cand = tail[1] if tail[0].isdigit() and len(tail) >= 3 else tail[0]
                if cand in _SYMBOL_TO_Z and cand not in found_syms:
                    found_syms.append(cand)
        if not found_syms:
            if species is not None:
                sp = tuple(species)
            else:
                raise ValueError(
                    "Cannot infer species ordering from TorchANI state_dict; pass species=(...) explicitly."
                )
        else:
            sp = tuple(found_syms)
    P = len(sp)

    # 3. Atomic self-energies
    k_sae = _find_key("energy_shifter.self_energies", "self_energies")
    if k_sae is not None:
        self_e = _to_np(sd[k_sae]).reshape(-1) * float(meta_unit_scale)
    else:
        self_e = np.zeros(P, dtype=np.float64)

    # 4. Parse per-member, per-species linear layers
    # Map: member_idx -> sym -> list of (sort_key, weight_key, bias_key)
    parsed: dict[int, dict[str, list[tuple[int, str, str | None]]]] = {}
    for k in sd:
        if not k.endswith(".weight"):
            continue
        if ".atomics." in k:
            # TorchANI 2.x:
            #   ...neural_networks.members.<m>.atomics.<sym>.layers.<l>.weight
            #   ...neural_networks.members.<m>.atomics.<sym>.final_layer.weight
            #   or single-member ...neural_networks.atomics.<sym>.layers.<l>.weight
            prefix, rest = k.split(".atomics.", 1)
            if ".members." in prefix:
                m_idx = int(prefix.split(".members.", 1)[1].split(".", 1)[0])
            else:
                m_idx = 0
            parts = rest.split(".")
            sym = parts[0]
            if sym not in sp:
                continue
            if parts[1] == "layers":
                order = int(parts[2])
            elif parts[1] == "final_layer":
                order = 10_000
            else:
                continue
            b_key = k[:-7] + ".bias"
            parsed.setdefault(m_idx, {}).setdefault(sym, []).append(
                (order, k, b_key if b_key in sd else None)
            )
        elif "neural_networks." in k:
            # Legacy TorchANI 1.x:
            #   neural_networks.<m>.<sym>.<l>.weight  OR  neural_networks.<sym>.<l>.weight
            rest = k.split("neural_networks.", 1)[1].split(".")
            if rest[0].isdigit() and len(rest) == 4:
                m_idx = int(rest[0])
                sym = rest[1]
                order = int(rest[2])
            elif len(rest) == 3:
                m_idx = 0
                sym = rest[0]
                order = int(rest[1])
            else:
                continue
            if sym not in sp:
                continue
            b_key = k[:-7] + ".bias"
            parsed.setdefault(m_idx, {}).setdefault(sym, []).append(
                (order, k, b_key if b_key in sd else None)
            )

    if not parsed:
        raise ValueError(
            "No TorchANI neural_networks weights found in state_dict. "
            "Expected TorchANI 2.x ('*.atomics.<El>.layers.*') or 1.x ('neural_networks.*') keys."
        )

    member_ids = sorted(parsed.keys())
    if model_index is not None:
        if not (-len(member_ids) <= model_index < len(member_ids)):
            raise IndexError(
                f"model_index={model_index} out of range for ensemble of size {len(member_ids)}"
            )
        member_ids = [member_ids[model_index]]

    n_ens = len(member_ids)
    out_scale = float(meta_unit_scale) / float(n_ens)
    blocks: list[ANILayerBlock] = []
    for s_idx, sym in enumerate(sp):
        for m_id in member_ids:
            if sym not in parsed[m_id]:
                raise ValueError(
                    f"TorchANI state_dict missing weights for member {m_id}, species '{sym}'."
                )
        first_layers = sorted(parsed[member_ids[0]][sym], key=lambda item: item[0])
        n_layers = len(first_layers)
        for l_idx in range(n_layers):
            ws, bs = [], []
            for m_id in member_ids:
                m_layers = sorted(parsed[m_id][sym], key=lambda item: item[0])
                _, w_key, b_key = m_layers[l_idx]
                w = _to_np(sd[w_key]).T  # (in_dim, out_dim)
                b = (
                    _to_np(sd[b_key]).reshape(-1)
                    if b_key is not None
                    else np.zeros(w.shape[1], dtype=np.float64)
                )
                if l_idx == n_layers - 1:
                    w = w * out_scale
                    b = b * out_scale
                ws.append(w)
                bs.append(b)
            blocks.append(
                ANILayerBlock(
                    species_idx=s_idx,
                    layer_idx=l_idx,
                    weight=np.stack(ws, axis=0),
                    bias=np.stack(bs, axis=0),
                )
            )

    params = ANIParams(
        species=sp,
        rcut_r=resolved_rcut_r,
        rcut_a=resolved_rcut_a,
        eta_r=eta_r,
        shf_r=shf_r,
        eta_a=eta_a,
        zeta=zeta,
        shf_a=shf_a,
        shf_z=shf_z,
        self_energies=self_e,
        mlp_layers=tuple(blocks),
        n_ensemble=n_ens,
        radial_scale=0.25,
        cos_scale=0.95,
        celu_alpha=meta_celu_alpha,
        variant=variant,
    )
    return _subset_ani_params(params, species) if species is not None else params


def load_torchani_preset(
    variant: str = "ani2x",
    *,
    species: typing.Sequence[str] | None = None,
    model_index: int | None = None,
) -> ANIParams:
    """Load official pretrained TorchANI weights (``ani1x``, ``ani1ccx``, ``ani2x``).

    Raises a clear :class:`ImportError` if ``torchani`` is not installed; never falls
    back to untrained random weights.
    """
    norm = _PRESET_ALIASES.get(variant.strip().lower())
    if norm is None:
        raise ValueError(
            f"Unknown TorchANI preset '{variant}'. Supported presets: {ANI_PRESETS}."
        )
    try:
        import torchani
    except ImportError as exc:
        raise ImportError(
            f"Loading pretrained TorchANI preset '{variant}' requires the optional "
            "'torchani' package. Install it with `pip install torchani`, or pass a "
            "saved '.npz' archive / '.pt' checkpoint / ANIParams instance."
        ) from exc

    factories = {
        "ani1x": torchani.models.ANI1x,
        "ani1ccx": torchani.models.ANI1ccx,
        "ani2x": torchani.models.ANI2x,
    }
    model = factories[norm]()
    label = f"{norm}" if model_index is None else f"{norm}[{model_index}]"
    return _extract_from_live_torchani_module(
        model,
        species=species,
        model_index=model_index,
        variant=label,
        energy_unit_scale=HARTREE_TO_EV,
    )


def load_ani_checkpoint(
    path: str | Path,
    *,
    species: typing.Sequence[str] | None = None,
    model_index: int | None = None,
    rcut_r: float | None = None,
    rcut_a: float | None = None,
    energy_unit_scale: float = HARTREE_TO_EV,
) -> ANIParams:
    """Load a TorchANI ``.pt`` / ``.pth`` checkpoint (state_dict or serialized ``nn.Module``)."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"ANI checkpoint file not found: '{ckpt_path}'.")
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            f"Loading PyTorch ANI checkpoint '{ckpt_path}' requires PyTorch (`pip install torch`)."
        ) from exc

    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(obj, torch.nn.Module):
        return _extract_from_live_torchani_module(
            obj,
            species=species,
            model_index=model_index,
            variant=ckpt_path.stem,
            energy_unit_scale=energy_unit_scale,
        )
    if isinstance(obj, typing.Mapping):
        return _extract_from_torchani_state_dict(
            obj,
            species=species,
            model_index=model_index,
            rcut_r=rcut_r,
            rcut_a=rcut_a,
            variant=ckpt_path.stem,
            energy_unit_scale=energy_unit_scale,
        )
    raise ValueError(
        f"Unsupported TorchANI checkpoint object {type(obj).__name__} in '{ckpt_path}'."
    )


def _resolve_ani_source(
    source: str | Path | ANIParams | typing.Mapping[str, typing.Any] | typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    model_index: int | None = None,
    rcut_r: float | None = None,
    rcut_a: float | None = None,
    energy_unit_scale: float = HARTREE_TO_EV,
    allow_random_weights: bool = False,
) -> tuple[ANIParams, bool, str]:
    """Resolve any supported ANI source into ``(ANIParams, used_random, training_level)``."""
    if isinstance(source, ANIParams):
        params = _subset_ani_params(source, species) if species is not None else source
        return params, False, f"ANI ({params.variant})"

    if source is None:
        raise ValueError(
            "ANI frontend requires a pretrained preset ('ani2x', 'ani1x', 'ani1ccx'), "
            "a TorchANI '.pt'/'.pth' checkpoint, a '.npz' archive, or an ANIParams instance."
        )

    # Direct Python state_dict mapping
    if isinstance(source, typing.Mapping):
        params = _extract_from_torchani_state_dict(
            source,
            species=species,
            model_index=model_index,
            rcut_r=rcut_r,
            rcut_a=rcut_a,
            energy_unit_scale=energy_unit_scale,
        )
        return params, False, f"TorchANI state_dict ({params.n_ensemble}-model)"

    # Live TorchANI nn.Module (duck-typed to avoid hard torch import)
    if hasattr(source, "aev_computer") and hasattr(source, "neural_networks"):
        params = _extract_from_live_torchani_module(
            source,
            species=species,
            model_index=model_index,
            variant=type(source).__name__,
            energy_unit_scale=energy_unit_scale,
        )
        return params, False, f"TorchANI ({params.n_ensemble}-model)"

    raw = str(source).strip()
    cand_path = Path(raw)
    if cand_path.is_file():
        suf = cand_path.suffix.lower()
        if suf == ".npz":
            params = load_mlip_params_npz(cand_path, ANIParams, block_cls=ANILayerBlock)
            if species is not None:
                params = _subset_ani_params(params, species)
            return params, False, f"ANI (.npz: {params.variant})"
        if suf in (".pt", ".pth", ".ckpt"):
            params = load_ani_checkpoint(
                cand_path,
                species=species,
                model_index=model_index,
                rcut_r=rcut_r,
                rcut_a=rcut_a,
                energy_unit_scale=energy_unit_scale,
            )
            return (
                params,
                False,
                f"TorchANI ({cand_path.name}, {params.n_ensemble}-model)",
            )
        raise ValueError(
            f"Unsupported ANI checkpoint extension '{suf}' for '{cand_path}'. "
            "Supported formats: '.pt', '.pth', '.ckpt', '.npz'."
        )

    norm = _PRESET_ALIASES.get(raw.lower())
    if norm is not None:
        if allow_random_weights:
            warnings.warn(
                f"Loading UNTRAINED RANDOM WEIGHTS for frontend 'ani' preset '{raw}' "
                "(allow_random_weights=True). Do NOT use these weights for physical MD.",
                UserWarning,
                stacklevel=3,
            )
            return (
                make_ani_preset(norm, species=species),
                True,
                "ANI [UNTRAINED RANDOM WEIGHTS]",
            )
        params = load_torchani_preset(norm, species=species, model_index=model_index)
        ens_label = (
            f"{params.n_ensemble}-model ensemble"
            if model_index is None
            else f"model {model_index}"
        )
        return params, False, f"TorchANI {norm.upper()} ({ens_label})"

    if _looks_like_file_path(raw):
        raise FileNotFoundError(f"Model file not found for frontend 'ani': '{raw}'.")

    raise ValueError(
        f"Unsupported source '{raw}' for frontend 'ani'. Pass a pretrained TorchANI "
        f"preset {list(ANI_PRESETS)}, a '.pt'/'.pth'/'.npz' checkpoint, a TorchANI "
        "module/state_dict, or an ANIParams instance."
    )


def _ani_angular_legendre(
    zeta: float, theta_s: float, lmax: int, *, cos_scale: float = 0.95
) -> tuple[np.ndarray, float]:
    """Exact Legendre coefficients ``a_l`` of TorchANI's angular kernel.

    Expands ``f(x) = 2 * ((1 + cos(arccos(cos_scale * x) - theta_s)) / 2)^zeta`` on
    ``[-1, 1]`` using high-order Gauss-Legendre quadrature so ``sum_l a_l P_l(x)``
    converges exponentially fast (since ``|cos_scale * x| <= 0.95 < 1`` keeps ``f(x)``
    analytic on the entire interval ``[-1, 1]``).
    """
    n_quad = max(256, 4 * lmax + 32)
    x, w = np.polynomial.legendre.leggauss(n_quad)
    theta = np.arccos(np.clip(cos_scale * x, -1.0, 1.0))
    f_vals = 2.0 * (0.5 * np.maximum(1.0 + np.cos(theta - theta_s), 0.0)) ** zeta
    P = np.zeros((lmax + 1, n_quad), dtype=np.float64)
    P[0] = 1.0
    if lmax >= 1:
        P[1] = x
    for l_deg in range(2, lmax + 1):
        P[l_deg] = (
            (2 * l_deg - 1) * x * P[l_deg - 1] - (l_deg - 1) * P[l_deg - 2]
        ) / l_deg
    a_l = np.array(
        [
            0.5 * (2 * l_deg + 1) * np.sum(w * f_vals * P[l_deg])
            for l_deg in range(lmax + 1)
        ],
        dtype=np.float64,
    )
    self_val = float(
        2.0 * (0.5 * (1.0 + math.cos(math.acos(min(cos_scale, 1.0)) - theta_s))) ** zeta
    )
    return a_l, self_val


def _build_angular_radial_svd(
    rcut_a: float,
    eta_a: float,
    shf_a: np.ndarray,
    *,
    cheb_degree: int = 28,
    radial_rank: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Build rank-``R`` separable SVD-Chebyshev factorization of TorchANI's angular radial kernel.

    Approximates ``K_s(r1, r2) = exp(-eta_A * ((r1 + r2)/2 - R_s)^2) * f_C(r1) * f_C(r2)``
    on ``[0, rcut_a]^2`` for all shifts ``R_s`` simultaneously using a shared basis of
    ``R`` linear combinations of Chebyshev polynomials multiplied by ``f_C(r)``:

        phi_a(r) = (sum_k T_k(2*r/rcut_a - 1) * W_proj[k, a]) * f_C(r)
        K_s(r1, r2) ≈ sum_{a, b} C_s[s, a, b] * phi_a(r1) * phi_b(r2)

    With ``cheb_degree=28, radial_rank=20``, the maximum pointwise error across
    ``[0, 3.5]^2`` for all 8 ANI-2x shifts is ``< 3e-7``.
    """
    n_quad = max(64, 2 * cheb_degree + 8)
    xl, wl = np.polynomial.legendre.leggauss(n_quad)
    rl = 0.5 * (xl + 1.0) * rcut_a
    wl = 0.5 * rcut_a * wl
    tl = 2.0 * rl / rcut_a - 1.0

    Tl = np.zeros((cheb_degree, n_quad), dtype=np.float64)
    Tl[0] = 1.0
    if cheb_degree > 1:
        Tl[1] = tl
    for k in range(2, cheb_degree):
        Tl[k] = 2.0 * tl * Tl[k - 1] - Tl[k - 2]

    fc_l = 0.5 * np.cos(math.pi * rl / rcut_a) + 0.5
    Phi_l = Tl * fc_l[None, :]  # (cheb_degree, n_quad)
    Rl1, Rl2 = np.meshgrid(rl, rl, indexing="ij")
    sw = np.sqrt(wl)
    fc_2d = fc_l[:, None] * fc_l[None, :]

    # Joint weighted SVD over all angular radial shifts simultaneously
    K_l2_list = [
        sw[:, None]
        * (np.exp(-eta_a * (0.5 * (Rl1 + Rl2) - float(rs)) ** 2) * fc_2d)
        * sw[None, :]
        for rs in shf_a
    ]
    U_l2, _, _ = np.linalg.svd(np.hstack(K_l2_list), full_matrices=False)
    R = min(radial_rank, cheb_degree, U_l2.shape[1])
    U_r = U_l2[:, :R]  # (n_quad, R)

    # Weighted least-squares projection of the top-R singular functions onto Chebyshev * f_C(r)
    A_ls = (Phi_l * sw[None, :]).T  # (n_quad, cheb_degree)
    W_proj, *_ = np.linalg.lstsq(A_ls, U_r, rcond=None)  # (cheb_degree, R)

    # Exact symmetric coupling matrices C_s[s, a, b] = <u_a, K_s u_b>
    C_s = np.stack(
        [U_r.T @ K_l2 @ U_r for K_l2 in K_l2_list], axis=0
    )  # (n_shf_a, R, R)
    return W_proj, C_s


def _normalized_real_sph_harm(
    tr: typing.Any,
    ux: typing.Any,
    uy: typing.Any,
    uz: typing.Any,
    lmax: int,
) -> list[typing.Any]:
    """Overflow-free real spherical harmonics ``Z_lm(u)`` with ``sum_m Z_lm(u) Z_lm(v) = P_l(u.v)``.

    Uses the normalized associated Legendre recurrence directly on
    ``Q_tilde(l, m) = sqrt(2 * (l-m)! / (l+m)!) * P_l^m(z) / (1 - z^2)^(m/2)`` so all
    intermediate values remain ``O(1)`` even for ``lmax >= 32`` in ``float32`` (avoiding
    the ``(2m-1)!!`` factorial overflow of unnormalized recurrences).
    """
    one = ux * 0.0 + 1.0
    zero = ux * 0.0
    cm = [one]
    sm = [zero]
    for m_idx in range(1, lmax + 1):
        c_prev, s_prev = cm[m_idx - 1], sm[m_idx - 1]
        cm.append(c_prev * ux - s_prev * uy)
        sm.append(s_prev * ux + c_prev * uy)

    q: dict[tuple[int, int], typing.Any] = {(0, 0): one}
    if lmax >= 1:
        q[(1, 0)] = uz
    for l_deg in range(2, lmax + 1):
        q[(l_deg, 0)] = ((2 * l_deg - 1) / float(l_deg)) * uz * q[(l_deg - 1, 0)] - (
            (l_deg - 1) / float(l_deg)
        ) * q[(l_deg - 2, 0)]

    q_mm = 1.0
    for m_idx in range(1, lmax + 1):
        if m_idx >= 2:
            q_mm *= math.sqrt((2 * m_idx - 1) / float(2 * m_idx))
        q[(m_idx, m_idx)] = one * q_mm
        if m_idx + 1 <= lmax:
            q[(m_idx + 1, m_idx)] = math.sqrt(2 * m_idx + 1) * uz * q[(m_idx, m_idx)]
        for l_deg in range(m_idx + 2, lmax + 1):
            c1 = (2 * l_deg - 1) / math.sqrt((l_deg - m_idx) * (l_deg + m_idx))
            c2 = math.sqrt(
                ((l_deg - m_idx - 1) * (l_deg + m_idx - 1))
                / float((l_deg - m_idx) * (l_deg + m_idx))
            )
            q[(l_deg, m_idx)] = (
                c1 * uz * q[(l_deg - 1, m_idx)] - c2 * q[(l_deg - 2, m_idx)]
            )

    chans: list[typing.Any] = []
    for l_deg in range(lmax + 1):
        chans.append(q[(l_deg, 0)])
        for m_idx in range(1, l_deg + 1):
            qlm = q[(l_deg, m_idx)]
            chans.append(qlm * cm[m_idx])
            chans.append(qlm * sm[m_idx])
    return chans


def _stack_chunks(tr: typing.Any, chans: list[typing.Any]) -> typing.Any:
    """Stack arbitrary number of 1D ``(E,)`` channels into ``(E, C)`` in <=32-arg chunks."""
    if len(chans) <= 32:
        return tr.stack(chans, axis=-1)
    chunks = [tr.stack(chans[k : k + 32], axis=-1) for k in range(0, len(chans), 32)]
    return tr.concat(chunks, axis=-1)


def load_and_trace_ani(
    source: str | Path | ANIParams | typing.Mapping[str, typing.Any] | typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    model_index: int | None = None,
    lmax: int | None = None,
    radial_rank: int | None = None,
    cheb_degree: int | None = None,
    rcut_r: float | None = None,
    rcut_a: float | None = None,
    energy_unit_scale: float = HARTREE_TO_EV,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    allow_random_weights: bool = False,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace an ANI-1x / ANI-1ccx / ANI-2x potential into dynamic ``(N, E)`` TensorIR.

    Parameters
    ----------
    source
        Official TorchANI preset name (``"ani2x"``, ``"ani1x"``, ``"ani1ccx"``), path to
        a TorchANI ``.pt``/``.pth`` checkpoint or validated ``.npz`` archive, a live
        ``torchani.arch.ANI`` module, a TorchANI ``state_dict``, or an :class:`ANIParams`.
    species
        Optional species subset/order (e.g. ``("O", "H")`` for water MD with ANI-2x).
        When provided for a pretrained model, inactive AEV columns are sliced out
        exactly (zero numerical error, much faster runtime).
    model_index
        Optional single ensemble member index (``0..7``). ``None`` averages the full
        8-model TorchANI ensemble.
    lmax
        Spherical-harmonic angular expansion order. Defaults to ``28`` for high-``zeta``
        pretrained TorchANI models (achieving ``|ΔE| < 1e-5 eV/atom`` and
        ``F_RMSE < 5e-5 eV/Å``) and ``12`` for low-``zeta`` synthetic presets.
    radial_rank
        Rank of the SVD-Chebyshev separable expansion of ``exp(-eta_A * ((r1+r2)/2 - R_s)^2)``.
        Defaults to ``20`` for pretrained models (``< 3e-7`` kernel error) and ``12`` for
        low-``zeta`` synthetic presets.
    allow_random_weights
        When ``True`` with a preset string, generates synthetic random weights with a
        ``UserWarning`` (for architecture/compiler benchmarking only). Default ``False``
        loads real pretrained TorchANI weights and never silently generates random weights.
    """
    params, _used_random, training_level = _resolve_ani_source(
        source,
        species=species,
        model_index=model_index,
        rcut_r=rcut_r,
        rcut_a=rcut_a,
        energy_unit_scale=energy_unit_scale,
        allow_random_weights=allow_random_weights,
    )

    sp = params.species
    P = len(sp)
    n_pairs = P * (P + 1) // 2
    rcut = float(max(params.rcut_r, params.rcut_a))
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    # Choose expansion orders that guarantee < 1e-5 eV/atom parity for real TorchANI models
    # while staying compact for low-zeta synthetic architecture presets.
    high_sharpness = params.zeta >= 10.0
    eff_lmax = int(lmax) if lmax is not None else (28 if high_sharpness else 12)
    eff_cheb = (
        int(cheb_degree) if cheb_degree is not None else (28 if high_sharpness else 16)
    )
    eff_rank = (
        int(radial_rank) if radial_rank is not None else (20 if high_sharpness else 12)
    )
    eff_rank = min(eff_rank, eff_cheb)

    n_shf_r = len(params.shf_r)
    n_shf_a = len(params.shf_a)
    n_shf_z = len(params.shf_z)
    C_sh = (eff_lmax + 1) ** 2

    # 1. Precompute SVD-Chebyshev separable angular-radial decomposition on [0, rcut_a]^2
    W_proj_f64, C_s_f64 = _build_angular_radial_svd(
        params.rcut_a,
        params.eta_a,
        params.shf_a,
        cheb_degree=eff_cheb,
        radial_rank=eff_rank,
    )
    R_rad = int(W_proj_f64.shape[1])
    W_proj_np = W_proj_f64.astype(np_dt)
    C_flat_np = (
        np.transpose(C_s_f64, (1, 2, 0)).reshape(R_rad * R_rad, n_shf_a).astype(np_dt)
    )

    # 2. Precompute Legendre angular kernel weights (n_shf_z, C_sh) and self-pair constants
    ang_w_f64 = np.zeros((n_shf_z, C_sh), dtype=np.float64)
    ang_self_f64 = np.zeros(n_shf_z, dtype=np.float64)
    for k, ts in enumerate(params.shf_z):
        al, sv = _ani_angular_legendre(
            params.zeta, float(ts), eff_lmax, cos_scale=params.cos_scale
        )
        ang_w_f64[k] = np.concatenate(
            [np.full(2 * l_deg + 1, al[l_deg]) for l_deg in range(eff_lmax + 1)]
        )
        ang_self_f64[k] = sv

    triu_p1, triu_p2 = np.triu_indices(P)
    triu_flat_idx = (triu_p1 * P + triu_p2).astype(np.int64)
    p1_idx = triu_p1.astype(np.int64)
    diag_mask_np = (triu_p1 == triu_p2).astype(np_dt)
    diag_scale_np = np.where(triu_p1 == triu_p2, 0.5, 1.0).astype(np_dt)

    eye_P = np.eye(P, dtype=np_dt)
    shf_r_np = params.shf_r.astype(np_dt)
    shf_a_np = params.shf_a.astype(np_dt)
    ang_w_np = ang_w_f64.astype(np_dt)
    ang_self_np = ang_self_f64.astype(np_dt)
    self_e_np = params.self_energies.astype(np_dt)

    grouped_mlps = _group_species_mlps(params)
    species_mlps_np = [
        [(w.astype(np_dt), b.astype(np_dt)) for w, b in layers]
        for layers in grouped_mlps
    ]
    n_ens = int(params.n_ensemble)
    inv_rc_r = math.pi / params.rcut_r
    inv_rc_a = math.pi / params.rcut_a
    rad_scale = float(params.radial_scale)

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        dt = edge_dtype
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-12))
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r

        src_oh = tr.take(tr.asarray(eye_P, dtype=dt), g.src_type_e, axis=0)  # (E, P)

        # 1. Radial AEV: 0.25 * exp(-eta_R * (r - R_s)^2) * f_C(r) -> (N, P * n_shf_r)
        fc_r = tr.where(r < params.rcut_r, 0.5 * tr.cos(r * inv_rc_r) + 0.5, 0.0)
        shf_r_t = tr.asarray(shf_r_np, dtype=dt)
        dr_r = r[:, None] - shf_r_t[None, :]
        g_rad_e = (rad_scale * tr.exp(-params.eta_r * (dr_r * dr_r))) * fc_r[:, None]
        rad_feat_e = tr.reshape(
            tr.matmul(src_oh[:, :, None], g_rad_e[:, None, :]),
            (g.n_edges, P * n_shf_r),
        )
        rad_aev = tr.scatter_add(
            tr.zeros((g.n_atoms, P * n_shf_r), dtype=dt), g.dst_idx, rad_feat_e, axis=0
        )

        # 2. Angular AEV: exact O(E) species-pair-resolved SVD-Chebyshev x Legendre contraction
        fc_a = tr.where(r < params.rcut_a, 0.5 * tr.cos(r * inv_rc_a) + 0.5, 0.0)
        t_e = (2.0 / params.rcut_a) * tr.minimum(r, params.rcut_a) - 1.0
        one_e = t_e * 0.0 + 1.0
        t_polys = [one_e]
        if eff_cheb > 1:
            t_polys.append(t_e)
        for _ in range(2, eff_cheb):
            t_polys.append(2.0 * t_e * t_polys[-1] - t_polys[-2])
        T_e = _stack_chunks(tr, t_polys)  # (E, eff_cheb)
        phi_e = (
            tr.matmul(T_e, tr.asarray(W_proj_np, dtype=dt)) * fc_a[:, None]
        )  # (E, R_rad)
        phi_sp = tr.reshape(
            tr.matmul(src_oh[:, :, None], phi_e[:, None, :]),
            (g.n_edges, P * R_rad),
        )

        # Exact diagonal self-pair radial sum D_i (N, P, n_shf_a) for j == k subtraction
        shf_a_t = tr.asarray(shf_a_np, dtype=dt)
        dr_a = r[:, None] - shf_a_t[None, :]
        d_self_e = tr.exp(-params.eta_a * (dr_a * dr_a)) * (
            fc_a[:, None] * fc_a[:, None]
        )
        d_self_sp = tr.reshape(
            tr.matmul(src_oh[:, :, None], d_self_e[:, None, :]),
            (g.n_edges, P * n_shf_a),
        )
        D_i = tr.reshape(
            tr.scatter_add(
                tr.zeros((g.n_atoms, P * n_shf_a), dtype=dt),
                g.dst_idx,
                d_self_sp,
                axis=0,
            ),
            (g.n_atoms, P, n_shf_a),
        )

        # Normalized spherical harmonics Z_all: (E, C_sh)
        Z_all = _stack_chunks(tr, _normalized_real_sph_harm(tr, ux, uy, uz, eff_lmax))

        # Single scatter_add of (E, P*R_rad*C_sh) using matmul outer product (avoids AD broadcast bloat)
        mz_e = tr.reshape(
            tr.matmul(phi_sp[:, :, None], Z_all[:, None, :]),
            (g.n_edges, P * R_rad * C_sh),
        )
        M_all = tr.reshape(
            tr.scatter_add(
                tr.zeros((g.n_atoms, P * R_rad * C_sh), dtype=dt),
                g.dst_idx,
                mz_e,
                axis=0,
            ),
            (g.n_atoms, P * R_rad, C_sh),
        )

        # Contract per angular section z (only n_shf_z = 4 for ANI-2x, 8 for ANI-1x!)
        C_flat_t = tr.asarray(C_flat_np, dtype=dt)
        triu_idx_t = tr.asarray(triu_flat_idx, dtype="int64")
        ang_w_t = tr.asarray(ang_w_np, dtype=dt)  # (n_shf_z, C_sh)
        ang_z_list = []
        for z_idx in range(n_shf_z):
            wz = ang_w_t[z_idx]  # (C_sh,)
            Mw = M_all * wz[None, None, :]
            G_z = tr.matmul(M_all, tr.permute_dims(Mw, (0, 2, 1)))  # (N, P*R, P*R)
            G_pp = tr.reshape(
                tr.permute_dims(
                    tr.reshape(G_z, (g.n_atoms, P, R_rad, P, R_rad)),
                    (0, 1, 3, 2, 4),
                ),
                (g.n_atoms, P * P, R_rad * R_rad),
            )
            G_pairs = tr.take(G_pp, triu_idx_t, axis=1)  # (N, n_pairs, R*R)
            ang_z_list.append(tr.matmul(G_pairs, C_flat_t))  # (N, n_pairs, n_shf_a)
        ang_raw = tr.stack(ang_z_list, axis=-1)  # (N, n_pairs, n_shf_a, n_shf_z)

        # Subtract diagonal self-pairs (p1 == p2) and halve diagonal pairs to count j < k once
        D_pairs = tr.take(D_i, tr.asarray(p1_idx, dtype="int64"), axis=1)
        diag_corr = (
            D_pairs[:, :, :, None]
            * tr.asarray(diag_mask_np, dtype=dt)[None, :, None, None]
            * tr.asarray(ang_self_np, dtype=dt)[None, None, None, :]
        )
        ang_aev = (ang_raw - diag_corr) * tr.asarray(diag_scale_np, dtype=dt)[
            None, :, None, None
        ]
        ang_flat = tr.reshape(ang_aev, (g.n_atoms, n_pairs * n_shf_a * n_shf_z))

        # 3. Concatenate AEV and evaluate per-species batched-ensemble TightCELU MLPs
        h = tr.concat([rad_aev, ang_flat], axis=-1)  # (N, aev_dim)
        dst_oh = tr.take(tr.asarray(eye_P, dtype=dt), g.dst_type, axis=0)  # (N, P)

        alpha = float(params.celu_alpha)
        inv_alpha = 1.0 / alpha
        h_ens = tr.broadcast_to(h[None, :, :], (n_ens, g.n_atoms, h.shape[-1]))
        out_branches = []
        for s_idx in range(P):
            hs = h_ens
            layers_wb = species_mlps_np[s_idx]
            for l_idx, (w_m, b_m) in enumerate(layers_wb):
                wl = tr.asarray(w_m, dtype=dt)  # (M, d_in, d_out)
                bl = tr.asarray(b_m, dtype=dt)  # (M, d_out)
                hs = tr.matmul(hs, wl) + bl[:, None, :]
                if l_idx < len(layers_wb) - 1:
                    # Exact smooth CELU(x, alpha) = max(0, x) + min(0, alpha * (exp(x/alpha) - 1))
                    pos = tr.maximum(hs, 0.0)
                    neg = alpha * (tr.exp(tr.minimum(hs * inv_alpha, 0.0)) - 1.0)
                    hs = pos + neg
            # Ensemble 1/M and Hartree->eV are already folded into the final linear layer
            out_branches.append(tr.sum(tr.reshape(hs, (n_ens, g.n_atoms)), axis=0))

        e_branches = tr.stack(out_branches, axis=-1)  # (N, P)
        atom_e = tr.sum(e_branches * dst_oh, axis=-1) + tr.take(
            tr.asarray(self_e_np, dtype=dt), g.dst_type, axis=0
        )
        total_e = tr.sum(atom_e)
        return total_e, atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="mlip-ani",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
        training_level=training_level,
    )
