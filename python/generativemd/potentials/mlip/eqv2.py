"""Pure Array-API Meta FAIR EquiformerV2 (`eqV2-S` / `eqV2-M` / `eqV2-L` OMat24) Frontend (`eqv2`).

Supports two modes:
1. **Official Meta FAIRChem EquiformerV2 checkpoints** (``eqV2_31M_omat_mp_salex.pt``,
   ``eqV2_86M_omat_mp_salex.pt``, ``eqV2_153M_omat_mp_salex.pt``, ``eqV2_31M_mp.pt``,
   raw FAIRChem v1 ``{"config": ..., "state_dict": ...}`` ``.pt`` files, or live
   ``EquiformerV2Backbone`` + ``EqV2ScalarHead`` / ``HydraModel`` modules).
   Implements exact singularity-free quaternion Wigner-D rotations, ``SO2_Convolution``
   multi-head equivariant graph attention with segmented softmax, ``EdgeDegreeEmbedding``,
   ``EquivariantRMSNormArraySphericalHarmonicsV2`` / ``EquivariantLayerNorm*``,
   ``GateActivation`` / ``S2Activation`` / ``SeparableS2Activation`` / ``GridMLP``
   feed-forward networks, and ``EqV2ScalarHead`` with exact conservative reverse-AD forces.
2. **Synthetic / user-supplied ``EqV2Params``** (and validated ``.npz`` parameter
   archives via :func:`save_mlip_params_npz`). Passing synthetic preset names
   (``"eqv2-s"``, ``"eqv2-m"``, ``"eqv2-l"``) fails closed unless
   ``allow_random_weights=True`` is explicitly passed.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generative_compiler.mlip.array_api_trace import TracedMlipProgram
from generative_compiler.mlip.spec import (
    EdgeGraphInputs,
    MlipModelSpec,
    trace_edge_mlip,
)

from .._basis import _real_sph_harm_basis, _stack_channels
from ._fairchem_so3 import (
    assemble_wigner_m_major,
    coefficient_mapping_perm,
    compute_wigner_blocks_from_unit_vec,
    eval_equivariant_norm,
    eval_radial_mlp,
    eval_sequential_mlp,
    eval_so2_conv_m_major,
    eval_so3_linear,
    extract_equivariant_norm,
    extract_radial_mlp,
    extract_sequential_mlp,
    extract_so2_conv,
    extract_so3_grid_mats,
    extract_so3_linear,
    gate_activation_m_major,
    gaussian_smearing,
    layer_norm_1d,
    m_major_sizes,
    s2_activation,
    separable_s2_activation,
    smooth_leaky_relu,
)
from ._param_io import resolve_architecture_mlip_params

EQV2_PRESETS: dict[str, dict[str, int | float]] = {
    "eqv2-s": {"n_blocks": 2, "channels": 32, "n_heads": 4, "n_rbf": 24, "rcut": 5.5},
    "eqv2-m": {"n_blocks": 3, "channels": 32, "n_heads": 4, "n_rbf": 32, "rcut": 6.0},
    "eqv2-l": {"n_blocks": 4, "channels": 48, "n_heads": 8, "n_rbf": 32, "rcut": 6.0},
}


@dataclass(frozen=True)
class EqV2BlockParams:
    w_q: np.ndarray  # (C, C)
    w_k: np.ndarray  # (C, C)
    w_v: np.ndarray  # (C, C)
    rad_attn: np.ndarray  # (n_rbf, C)
    attn_vec: np.ndarray  # (H, C // H) -> per-head scalar attention logit
    rad_val: np.ndarray  # (n_rbf, 5 * C)
    out_proj0: np.ndarray  # (C, C)
    out_proj1: np.ndarray  # (C, C)
    out_proj2: np.ndarray  # (C, C)
    ffn_gate: np.ndarray  # (C, 2 * C)
    ffn_val: np.ndarray  # (C, 2 * C)
    ffn_out: np.ndarray  # (2 * C, C)


@dataclass(frozen=True)
class EqV2Params:
    species: tuple[str, ...]
    rcut: float
    n_rbf: int
    channels: int
    n_heads: int
    node_emb: np.ndarray
    blocks: tuple[EqV2BlockParams, ...]
    out_w0: np.ndarray
    out_b0: np.ndarray
    out_w1: np.ndarray
    out_b1: np.ndarray


def make_eqv2_preset(
    preset: str = "eqv2-m",
    *,
    species: typing.Sequence[str] = ("O", "H"),
    seed: int = 202602,
) -> EqV2Params:
    cfg = EQV2_PRESETS.get(preset.lower(), EQV2_PRESETS["eqv2-m"])
    sp = tuple(species)
    c_dim = int(cfg["channels"])
    h_cnt = int(cfg["n_heads"])
    n_rbf = int(cfg["n_rbf"])
    n_blk = int(cfg["n_blocks"])
    rcut = float(cfg["rcut"])
    rng = np.random.default_rng(seed)

    def _w(d_in: int, d_out: int) -> np.ndarray:
        return rng.normal(0.0, 0.2 / math.sqrt(d_in), size=(d_in, d_out)).astype(
            np.float64
        )

    blocks = tuple(
        EqV2BlockParams(
            w_q=_w(c_dim, c_dim),
            w_k=_w(c_dim, c_dim),
            w_v=_w(c_dim, c_dim),
            rad_attn=_w(n_rbf, c_dim),
            attn_vec=rng.normal(
                0.0, 0.25 / math.sqrt(c_dim // h_cnt), size=(h_cnt, c_dim // h_cnt)
            ).astype(np.float64),
            rad_val=_w(n_rbf, 5 * c_dim),
            out_proj0=_w(c_dim, c_dim),
            out_proj1=_w(c_dim, c_dim),
            out_proj2=_w(c_dim, c_dim),
            ffn_gate=_w(c_dim, 2 * c_dim),
            ffn_val=_w(c_dim, 2 * c_dim),
            ffn_out=_w(2 * c_dim, c_dim),
        )
        for _ in range(n_blk)
    )
    return EqV2Params(
        species=sp,
        rcut=rcut,
        n_rbf=n_rbf,
        channels=c_dim,
        n_heads=h_cnt,
        node_emb=rng.normal(0.0, 0.45, size=(len(sp), c_dim)).astype(np.float64),
        blocks=blocks,
        out_w0=_w(c_dim, c_dim),
        out_b0=np.zeros(c_dim),
        out_w1=_w(c_dim, 1),
        out_b1=np.zeros(1),
    )


def _silu(tr: typing.Any, x: typing.Any) -> typing.Any:
    return x * (0.5 * (1.0 + tr.tanh(0.5 * x)))


# ---------------------------------------------------------------------------
# Real Meta FAIRChem EquiformerV2 extraction (live module OR raw v1 .pt state_dict)
# ---------------------------------------------------------------------------


def _build_eqv2_so3_grid_mats(
    lmax: int,
    mmax: int,
    *,
    resolution: int | None = None,
    normalization: str = "component",
    m_major: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact ``EquiformerV2`` ``SO3_Grid(lmax, mmax)`` transform matrices using ``e3nn``."""
    import torch
    from e3nn.o3 import FromS2Grid, ToS2Grid

    lat_res = 2 * (lmax + 1) if resolution is None else int(resolution)
    if resolution is not None:
        long_res = int(resolution)
    elif lmax == mmax:
        long_res = 2 * (mmax + 1) + 1
    else:
        long_res = 2 * mmax + 1

    # Coefficient indices keeping |m| <= mmax in L-major order
    coeff_idx: list[int] = []
    for ell in range(lmax + 1):
        s = ell * ell
        for m in range(-ell, ell + 1):
            if abs(m) <= mmax:
                coeff_idx.append(s + (m + ell))
    coeff_idx_arr = np.array(coeff_idx, dtype=np.int64)

    to_grid = ToS2Grid(lmax, (lat_res, long_res), normalization=normalization)
    tg = (
        torch.einsum("mbi, am -> bai", to_grid.shb, to_grid.sha)
        .detach()
        .double()
        .numpy()
    )
    from_grid = FromS2Grid((lat_res, long_res), lmax, normalization=normalization)
    fg = (
        torch.einsum("am, mbi -> bai", from_grid.sha, from_grid.shb)
        .detach()
        .double()
        .numpy()
    )

    if lmax != mmax:
        for ell in range(lmax + 1):
            if ell <= mmax:
                continue
            s = ell * ell
            length = 2 * ell + 1
            rf = math.sqrt(float(length) / float(2 * mmax + 1))
            tg[:, :, s : s + length] *= rf
            fg[:, :, s : s + length] *= rf

    tg = tg[:, :, coeff_idx_arr]
    fg = fg[:, :, coeff_idx_arr]
    g_size = lat_res * long_res
    k_size = len(coeff_idx_arr)
    tg_2d = tg.reshape(g_size, k_size)  # (G, K)
    fg_2d = fg.reshape(g_size, k_size).T  # (K, G)

    if m_major:
        order = coefficient_mapping_perm(lmax, mmax)
        tg_2d = tg_2d[:, order]
        fg_2d = fg_2d[order, :]
    return np.ascontiguousarray(tg_2d), np.ascontiguousarray(fg_2d)


def _extract_eqv2_ffn_module(ffn: typing.Any) -> dict[str, typing.Any]:
    """Extract an upstream ``FeedForwardNetwork`` PyTorch module into pure-NumPy specs."""
    spec: dict[str, typing.Any] = {
        "lmax": int(ffn.max_lmax),
        "hidden_channels": int(ffn.hidden_channels),
        "use_grid_mlp": bool(ffn.use_grid_mlp),
        "use_gate_act": bool(ffn.use_gate_act),
        "use_sep_s2_act": bool(ffn.use_sep_s2_act),
        "so3_linear_1": extract_so3_linear(ffn.so3_linear_1),
        "so3_linear_2": extract_so3_linear(ffn.so3_linear_2),
        "scalar_mlp": None,
        "grid_mlp": None,
        "gating_linear": None,
    }
    if ffn.use_grid_mlp:
        if ffn.use_sep_s2_act and getattr(ffn, "scalar_mlp", None) is not None:
            spec["scalar_mlp"] = extract_sequential_mlp(ffn.scalar_mlp)
        spec["grid_mlp"] = extract_sequential_mlp(ffn.grid_mlp)
    elif getattr(ffn, "gating_linear", None) is not None:
        spec["gating_linear"] = extract_sequential_mlp(ffn.gating_linear)
    return spec


def _extract_eqv2_from_modules(
    backbone: typing.Any,
    head: typing.Any,
    *,
    species: typing.Sequence[str] | None,
    label: str,
    norm_mean: float = 0.0,
    norm_std: float = 1.0,
) -> dict[str, typing.Any]:
    """Extract live ``EquiformerV2Backbone`` + ``EqV2ScalarHead`` modules into pure NumPy."""
    import ase.data

    backbone.eval()
    head.eval()

    if len(backbone.lmax_list) != 1:
        raise NotImplementedError(
            f"Multi-resolution EquiformerV2 (lmax_list={backbone.lmax_list}) is not supported yet."
        )
    lmax = int(backbone.lmax_list[0])
    mmax = int(backbone.mmax_list[0])
    max_num_elements = int(backbone.max_num_elements)

    if species is None:
        max_z = min(max_num_elements - 1, len(ase.data.chemical_symbols) - 1)
        active_species = tuple(ase.data.chemical_symbols[1 : max_z + 1])
    else:
        active_species = tuple(species)
    z_arr = np.array(
        [ase.data.atomic_numbers[s] for s in active_species], dtype=np.int64
    )
    if int(z_arr.max()) >= max_num_elements:
        raise ValueError(
            f"Requested species atomic number {int(z_arr.max())} >= max_num_elements={max_num_elements}."
        )

    sphere_emb = np.ascontiguousarray(
        backbone.sphere_embedding.weight.detach()
        .cpu()
        .numpy()
        .astype(np.float64)[z_arr]
    )
    share_atom_edge = bool(
        backbone.share_atom_edge_embedding and backbone.use_atom_edge_embedding
    )
    shared_src_emb = (
        np.ascontiguousarray(
            backbone.source_embedding.weight.detach()
            .cpu()
            .numpy()
            .astype(np.float64)[z_arr]
        )
        if share_atom_edge and backbone.source_embedding is not None
        else None
    )
    shared_dst_emb = (
        np.ascontiguousarray(
            backbone.target_embedding.weight.detach()
            .cpu()
            .numpy()
            .astype(np.float64)[z_arr]
        )
        if share_atom_edge and backbone.target_embedding is not None
        else None
    )

    # Distance expansion (GaussianSmearing)
    dist_offset = np.ascontiguousarray(
        backbone.distance_expansion.offset.detach().cpu().numpy().astype(np.float64)
    )
    dist_coeff = float(backbone.distance_expansion.coeff)

    # EdgeDegreeEmbedding
    ede = backbone.edge_degree_embedding
    ede_spec: dict[str, typing.Any] = {
        "rad_ops": extract_radial_mlp(ede.rad_func),
        "m0": int(ede.m_0_num_coefficients),
        "rescale_factor": float(ede.rescale_factor),
        "use_atom_edge": bool(ede.use_atom_edge_embedding),
        "src_emb": (
            np.ascontiguousarray(
                ede.source_embedding.weight.detach()
                .cpu()
                .numpy()
                .astype(np.float64)[z_arr]
            )
            if ede.use_atom_edge_embedding and ede.source_embedding is not None
            else None
        ),
        "dst_emb": (
            np.ascontiguousarray(
                ede.target_embedding.weight.detach()
                .cpu()
                .numpy()
                .astype(np.float64)[z_arr]
            )
            if ede.use_atom_edge_embedding and ede.target_embedding is not None
            else None
        ),
    }

    # SO3_Grid matrices (lmax, lmax) for FFN and (lmax, mmax) in M-major for attention
    to_m = backbone.mappingReduced.to_m.detach().cpu().numpy().astype(np.float64)
    to_grid_lmax, from_grid_lmax = extract_so3_grid_mats(backbone.SO3_grid[lmax][lmax])
    to_grid_m, from_grid_m = extract_so3_grid_mats(
        backbone.SO3_grid[lmax][mmax], to_m=to_m
    )

    blocks_spec: list[dict[str, typing.Any]] = []
    for blk in backbone.blocks:
        ga = blk.ga
        alpha_norm_spec = None
        if ga.use_attn_renorm and hasattr(ga.alpha_norm, "weight"):
            alpha_norm_spec = {
                "w": (
                    np.ascontiguousarray(
                        ga.alpha_norm.weight.detach().cpu().numpy().astype(np.float64)
                    )
                    if ga.alpha_norm.weight is not None
                    else None
                ),
                "b": (
                    np.ascontiguousarray(
                        ga.alpha_norm.bias.detach().cpu().numpy().astype(np.float64)
                    )
                    if ga.alpha_norm.bias is not None
                    else None
                ),
                "eps": float(ga.alpha_norm.eps),
            }
        blocks_spec.append(
            {
                "norm_1": extract_equivariant_norm(blk.norm_1),
                "ga": {
                    "num_heads": int(ga.num_heads),
                    "attn_alpha_channels": int(ga.attn_alpha_channels),
                    "attn_value_channels": int(ga.attn_value_channels),
                    "hidden_channels": int(ga.hidden_channels),
                    "use_atom_edge": bool(ga.use_atom_edge_embedding),
                    "src_emb": (
                        np.ascontiguousarray(
                            ga.source_embedding.weight.detach()
                            .cpu()
                            .numpy()
                            .astype(np.float64)[z_arr]
                        )
                        if ga.use_atom_edge_embedding
                        and ga.source_embedding is not None
                        else None
                    ),
                    "dst_emb": (
                        np.ascontiguousarray(
                            ga.target_embedding.weight.detach()
                            .cpu()
                            .numpy()
                            .astype(np.float64)[z_arr]
                        )
                        if ga.use_atom_edge_embedding
                        and ga.target_embedding is not None
                        else None
                    ),
                    "use_m_share_rad": bool(ga.use_m_share_rad),
                    "m_share_rad_ops": (
                        extract_radial_mlp(ga.rad_func) if ga.use_m_share_rad else None
                    ),
                    "use_gate_act": bool(ga.use_gate_act),
                    "use_sep_s2_act": bool(ga.use_sep_s2_act),
                    "so2_conv_1": extract_so2_conv(ga.so2_conv_1),
                    "so2_conv_2": extract_so2_conv(ga.so2_conv_2),
                    "alpha_norm": alpha_norm_spec,
                    "alpha_dot": np.ascontiguousarray(
                        ga.alpha_dot.detach().cpu().numpy().astype(np.float64)
                    ),
                    "proj": extract_so3_linear(ga.proj),
                },
                "norm_2": extract_equivariant_norm(blk.norm_2),
                "ffn": _extract_eqv2_ffn_module(blk.ffn),
                "ffn_shortcut": (
                    extract_so3_linear(blk.ffn_shortcut)
                    if getattr(blk, "ffn_shortcut", None) is not None
                    else None
                ),
            }
        )

    final_norm = extract_equivariant_norm(backbone.norm)
    energy_ffn = _extract_eqv2_ffn_module(head.energy_block)
    head_reduce = str(getattr(head, "reduce", "sum"))
    avg_num_nodes = float(
        getattr(head, "avg_num_nodes", getattr(backbone, "avg_num_nodes", 1.0))
    )

    lin_ref = None
    if (
        getattr(backbone, "use_energy_lin_ref", False)
        and getattr(backbone, "energy_lin_ref", None) is not None
    ):
        lin_ref = np.ascontiguousarray(
            backbone.energy_lin_ref.detach().cpu().numpy().astype(np.float64)[z_arr]
        )

    return {
        "label": label,
        "species": active_species,
        "cutoff": float(backbone.cutoff),
        "lmax": lmax,
        "mmax": mmax,
        "sphere_channels": int(backbone.sphere_channels),
        "sphere_emb": sphere_emb,
        "shared_src_emb": shared_src_emb,
        "shared_dst_emb": shared_dst_emb,
        "dist_offset": dist_offset,
        "dist_coeff": dist_coeff,
        "ede": ede_spec,
        "to_grid_lmax": to_grid_lmax,
        "from_grid_lmax": from_grid_lmax,
        "to_grid_m": to_grid_m,
        "from_grid_m": from_grid_m,
        "blocks": blocks_spec,
        "final_norm": final_norm,
        "energy_ffn": energy_ffn,
        "head_reduce": head_reduce,
        "avg_num_nodes": avg_num_nodes,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "elem_ref": lin_ref,
    }


def _extract_eqv2_from_v1_state_dict(
    state_dict: dict[str, typing.Any],
    cfg: dict[str, typing.Any],
    *,
    species: typing.Sequence[str] | None,
    label: str,
    normalizers: dict[str, typing.Any] | None = None,
) -> dict[str, typing.Any]:
    """Extract an official FAIRChem v1 ``eqV2_*.pt`` checkpoint directly from ``(config, state_dict)``.

    Requires only ``torch`` and ``e3nn`` (does NOT require legacy ``fairchem-core==1.x``!).
    """
    import ase.data

    # Strip DDP "module." prefix uniformly
    sd: dict[str, np.ndarray] = {}
    for k, v in state_dict.items():
        clean_k = k.removeprefix("module.")
        if hasattr(v, "detach"):
            sd[clean_k] = v.detach().cpu().numpy().astype(np.float64)
        else:
            sd[clean_k] = np.asarray(v, dtype=np.float64)

    # Locate backbone prefix ("backbone." for HydraModel v1 or "" for standalone EquiformerV2)
    bb_pref = "backbone." if any(k.startswith("backbone.") for k in sd) else ""
    model_cfg = cfg.get("model", cfg)
    bb_cfg = model_cfg.get("backbone", model_cfg)
    heads_cfg = model_cfg.get("heads", {})

    # Locate energy head prefix
    head_pref = ""
    head_reduce = "sum"
    if bb_pref:
        for h_name in ("energy", "energy_head"):
            cand = f"output_heads.{h_name}.energy_block."
            if any(k.startswith(cand) for k in sd):
                head_pref = f"output_heads.{h_name}.energy_block."
                if h_name in heads_cfg:
                    head_reduce = str(heads_cfg[h_name].get("reduce", "sum"))
                break
        if not head_pref:
            for k in sd:
                if ".energy_block." in k:
                    head_pref = k.split(".energy_block.")[0] + ".energy_block."
                    break
    else:
        head_pref = "energy_block."

    if not head_pref or not any(k.startswith(head_pref) for k in sd):
        raise ValueError(
            f"EquiformerV2 checkpoint '{label}' does not contain a scalar 'energy_block' head."
        )

    lmax_list = list(bb_cfg.get("lmax_list", [6]))
    mmax_list = list(bb_cfg.get("mmax_list", [2]))
    if len(lmax_list) != 1:
        raise NotImplementedError(
            f"Multi-resolution EquiformerV2 lmax_list={lmax_list} unsupported."
        )
    lmax = int(lmax_list[0])
    mmax = int(mmax_list[0])
    cutoff = float(bb_cfg.get("max_radius", bb_cfg.get("cutoff", 6.0)))
    sphere_channels = int(bb_cfg.get("sphere_channels", 128))
    attn_hidden = int(bb_cfg.get("attn_hidden_channels", 128))
    num_heads = int(bb_cfg.get("num_heads", 8))
    attn_alpha = int(bb_cfg.get("attn_alpha_channels", 32))
    attn_value = int(bb_cfg.get("attn_value_channels", 16))
    ffn_hidden = int(bb_cfg.get("ffn_hidden_channels", 512))
    num_layers = int(bb_cfg.get("num_layers", 12))
    norm_type = str(bb_cfg.get("norm_type", "rms_norm_sh"))
    grid_res = bb_cfg.get("grid_resolution", None)
    use_atom_edge = bool(bb_cfg.get("use_atom_edge_embedding", True))
    share_atom_edge = bool(bb_cfg.get("share_atom_edge_embedding", False))
    block_use_atom_edge = use_atom_edge and not share_atom_edge
    use_m_share_rad = bool(bb_cfg.get("use_m_share_rad", False))
    use_attn_renorm = bool(bb_cfg.get("use_attn_renorm", True))
    use_gate_act = bool(bb_cfg.get("use_gate_act", False))
    use_grid_mlp = bool(bb_cfg.get("use_grid_mlp", False))
    use_sep_s2_act = bool(bb_cfg.get("use_sep_s2_act", True))
    avg_degree = float(bb_cfg.get("avg_degree") or 23.395238876342773)
    avg_num_nodes = float(bb_cfg.get("avg_num_nodes") or 77.81317)

    sphere_emb_full = sd[f"{bb_pref}sphere_embedding.weight"]
    max_num_elements = int(sphere_emb_full.shape[0])
    if species is None:
        max_z = min(max_num_elements - 1, len(ase.data.chemical_symbols) - 1)
        active_species = tuple(ase.data.chemical_symbols[1 : max_z + 1])
    else:
        active_species = tuple(species)
    z_arr = np.array(
        [ase.data.atomic_numbers[s] for s in active_species], dtype=np.int64
    )

    def _sd_radial(prefix: str) -> list[dict[str, typing.Any]]:
        # RadialFunction.net: [Linear(0), LayerNorm(1), SiLU(2), Linear(3), LayerNorm(4), SiLU(5), Linear(6)]
        ops: list[dict[str, typing.Any]] = []
        idx = 0
        while f"{prefix}net.{idx}.weight" in sd:
            w = sd[f"{prefix}net.{idx}.weight"]
            b = sd.get(f"{prefix}net.{idx}.bias")
            if w.ndim == 2:
                ops.append({"kind": "linear", "w_t": np.ascontiguousarray(w.T), "b": b})
                idx += 1
            elif w.ndim == 1:
                ops.append({"kind": "layernorm", "w": w, "b": b, "eps": 1e-5})
                ops.append({"kind": "silu"})
                idx += 2  # skip SiLU index
            else:
                break
        return ops

    def _sd_norm(prefix: str) -> dict[str, typing.Any]:
        cls_map = {
            "layer_norm": "EquivariantLayerNormArray",
            "layer_norm_sh": "EquivariantLayerNormArraySphericalHarmonics",
            "rms_norm_sh": "EquivariantRMSNormArraySphericalHarmonicsV2",
        }
        cls = cls_map[norm_type]
        spec: dict[str, typing.Any] = {
            "class": cls,
            "lmax": lmax,
            "num_channels": sphere_channels,
            "eps": 1e-5,
            "affine": True,
            "normalization": "component",
            "affine_weight": sd.get(f"{prefix}affine_weight"),
            "affine_bias": sd.get(f"{prefix}affine_bias"),
        }
        if cls == "EquivariantRMSNormArraySphericalHarmonicsV2":
            spec["centering"] = f"{prefix}affine_bias" in sd
            spec["std_balance_degrees"] = True
        elif cls == "EquivariantLayerNormArraySphericalHarmonics":
            spec["std_balance_degrees"] = True
            spec["norm_l0_w"] = sd.get(f"{prefix}norm_l0.weight")
            spec["norm_l0_b"] = sd.get(f"{prefix}norm_l0.bias")
        return spec

    def _sd_so3_linear(prefix: str) -> dict[str, typing.Any]:
        w = sd[f"{prefix}weight"]  # (lmax+1, out, in)
        return {
            "lmax": int(w.shape[0] - 1),
            "w_t": np.ascontiguousarray(np.transpose(w, (0, 2, 1))),
            "b": sd.get(f"{prefix}bias"),
        }

    def _sd_so2_conv(
        prefix: str, m_out_c: int, extra_m0: int | None
    ) -> dict[str, typing.Any]:
        m_size, m_split_sizes = m_major_sizes(lmax, mmax)
        fc_m0 = {
            "is_mole": False,
            "w_t": np.ascontiguousarray(sd[f"{prefix}fc_m0.weight"].T),
            "b": sd.get(f"{prefix}fc_m0.bias"),
        }
        so2_m = []
        for m in range(1, mmax + 1):
            w_m = sd[f"{prefix}so2_m_conv.{m - 1}.fc.weight"]
            so2_m.append(
                {"is_mole": False, "w_t": np.ascontiguousarray(w_m.T), "b": None}
            )
        rad_ops = (
            _sd_radial(f"{prefix}rad_func.")
            if f"{prefix}rad_func.net.0.weight" in sd
            else None
        )
        e_splits = [int(fc_m0["w_t"].shape[0])] + [
            int(ms["w_t"].shape[0]) for ms in so2_m
        ]
        return {
            "lmax": lmax,
            "mmax": mmax,
            "sphere_channels": int(fc_m0["w_t"].shape[0]) // (lmax + 1),
            "m_output_channels": m_out_c,
            "extra_m0_output_channels": extra_m0,
            "m_size": m_size,
            "m_split_sizes": m_split_sizes,
            "edge_split_sizes": e_splits,
            "fc_m0": fc_m0,
            "so2_m": so2_m,
            "rad_ops": rad_ops,
        }

    def _sd_ffn(prefix: str) -> dict[str, typing.Any]:
        spec: dict[str, typing.Any] = {
            "lmax": lmax,
            "hidden_channels": ffn_hidden,
            "use_grid_mlp": use_grid_mlp,
            "use_gate_act": use_gate_act,
            "use_sep_s2_act": use_sep_s2_act,
            "so3_linear_1": _sd_so3_linear(f"{prefix}so3_linear_1."),
            "so3_linear_2": _sd_so3_linear(f"{prefix}so3_linear_2."),
            "scalar_mlp": None,
            "grid_mlp": None,
            "gating_linear": None,
        }
        if use_grid_mlp:
            if f"{prefix}scalar_mlp.0.weight" in sd:
                spec["scalar_mlp"] = [
                    {
                        "kind": "linear",
                        "w_t": np.ascontiguousarray(
                            sd[f"{prefix}scalar_mlp.0.weight"].T
                        ),
                        "b": sd.get(f"{prefix}scalar_mlp.0.bias"),
                    },
                    {"kind": "silu"},
                ]
            spec["grid_mlp"] = [
                {
                    "kind": "linear",
                    "w_t": np.ascontiguousarray(sd[f"{prefix}grid_mlp.0.weight"].T),
                    "b": None,
                },
                {"kind": "silu"},
                {
                    "kind": "linear",
                    "w_t": np.ascontiguousarray(sd[f"{prefix}grid_mlp.2.weight"].T),
                    "b": None,
                },
                {"kind": "silu"},
                {
                    "kind": "linear",
                    "w_t": np.ascontiguousarray(sd[f"{prefix}grid_mlp.4.weight"].T),
                    "b": None,
                },
            ]
        elif f"{prefix}gating_linear.weight" in sd:
            spec["gating_linear"] = [
                {
                    "kind": "linear",
                    "w_t": np.ascontiguousarray(sd[f"{prefix}gating_linear.weight"].T),
                    "b": sd.get(f"{prefix}gating_linear.bias"),
                }
            ]
        return spec

    # Infer num_distance_basis from edge_degree_embedding first radial linear layer
    ede_w0_in = int(
        sd[f"{bb_pref}edge_degree_embedding.rad_func.net.0.weight"].shape[1]
    )
    edge_ch = int(bb_cfg.get("edge_channels", 128))
    n_dist = ede_w0_in - (2 * edge_ch if use_atom_edge else 0)
    offset = np.linspace(0.0, cutoff, n_dist, dtype=np.float64)
    coeff = -0.5 / ((2.0 * float(offset[1] - offset[0])) ** 2)

    ede_spec = {
        "rad_ops": _sd_radial(f"{bb_pref}edge_degree_embedding.rad_func."),
        "m0": lmax + 1,
        "rescale_factor": avg_degree,
        "use_atom_edge": block_use_atom_edge,
        "src_emb": (
            np.ascontiguousarray(
                sd[f"{bb_pref}edge_degree_embedding.source_embedding.weight"][z_arr]
            )
            if block_use_atom_edge
            else None
        ),
        "dst_emb": (
            np.ascontiguousarray(
                sd[f"{bb_pref}edge_degree_embedding.target_embedding.weight"][z_arr]
            )
            if block_use_atom_edge
            else None
        ),
    }

    extra_m0 = num_heads * attn_alpha
    if use_gate_act:
        extra_m0 += lmax * attn_hidden
    elif use_sep_s2_act:
        extra_m0 += attn_hidden

    blocks_spec = []
    for li in range(num_layers):
        bp = f"{bb_pref}blocks.{li}."
        gp = f"{bp}ga."
        alpha_norm_spec = (
            {
                "w": sd.get(f"{gp}alpha_norm.weight"),
                "b": sd.get(f"{gp}alpha_norm.bias"),
                "eps": 1e-5,
            }
            if use_attn_renorm
            else None
        )
        blocks_spec.append(
            {
                "norm_1": _sd_norm(f"{bp}norm_1."),
                "ga": {
                    "num_heads": num_heads,
                    "attn_alpha_channels": attn_alpha,
                    "attn_value_channels": attn_value,
                    "hidden_channels": attn_hidden,
                    "use_atom_edge": block_use_atom_edge,
                    "src_emb": (
                        np.ascontiguousarray(sd[f"{gp}source_embedding.weight"][z_arr])
                        if block_use_atom_edge
                        else None
                    ),
                    "dst_emb": (
                        np.ascontiguousarray(sd[f"{gp}target_embedding.weight"][z_arr])
                        if block_use_atom_edge
                        else None
                    ),
                    "use_m_share_rad": use_m_share_rad,
                    "m_share_rad_ops": _sd_radial(f"{gp}rad_func.")
                    if use_m_share_rad
                    else None,
                    "use_gate_act": use_gate_act,
                    "use_sep_s2_act": use_sep_s2_act,
                    "so2_conv_1": _sd_so2_conv(
                        f"{gp}so2_conv_1.", attn_hidden, extra_m0
                    ),
                    "so2_conv_2": _sd_so2_conv(
                        f"{gp}so2_conv_2.", num_heads * attn_value, None
                    ),
                    "alpha_norm": alpha_norm_spec,
                    "alpha_dot": np.ascontiguousarray(sd[f"{gp}alpha_dot"]),
                    "proj": _sd_so3_linear(f"{gp}proj."),
                },
                "norm_2": _sd_norm(f"{bp}norm_2."),
                "ffn": _sd_ffn(f"{bp}ffn."),
                "ffn_shortcut": (
                    _sd_so3_linear(f"{bp}ffn_shortcut.")
                    if f"{bp}ffn_shortcut.weight" in sd
                    else None
                ),
            }
        )

    to_grid_lmax, from_grid_lmax = _build_eqv2_so3_grid_mats(
        lmax, lmax, resolution=grid_res, normalization="component", m_major=False
    )
    to_grid_m, from_grid_m = _build_eqv2_so3_grid_mats(
        lmax, mmax, resolution=grid_res, normalization="component", m_major=True
    )

    norm_mean = 0.0
    norm_std = 1.0
    if isinstance(normalizers, dict) and "target" in normalizers:
        tn = normalizers["target"]
        norm_mean = float(tn.get("mean", 0.0))
        norm_std = float(tn.get("std", 1.0))

    lin_ref = None
    if (
        bool(bb_cfg.get("use_energy_lin_ref", False))
        and f"{bb_pref}energy_lin_ref" in sd
    ):
        lin_ref = np.ascontiguousarray(sd[f"{bb_pref}energy_lin_ref"][z_arr])

    return {
        "label": label,
        "species": active_species,
        "cutoff": cutoff,
        "lmax": lmax,
        "mmax": mmax,
        "sphere_channels": sphere_channels,
        "sphere_emb": np.ascontiguousarray(sphere_emb_full[z_arr]),
        "shared_src_emb": (
            np.ascontiguousarray(sd[f"{bb_pref}source_embedding.weight"][z_arr])
            if share_atom_edge
            else None
        ),
        "shared_dst_emb": (
            np.ascontiguousarray(sd[f"{bb_pref}target_embedding.weight"][z_arr])
            if share_atom_edge
            else None
        ),
        "dist_offset": offset,
        "dist_coeff": coeff,
        "ede": ede_spec,
        "to_grid_lmax": to_grid_lmax,
        "from_grid_lmax": from_grid_lmax,
        "to_grid_m": to_grid_m,
        "from_grid_m": from_grid_m,
        "blocks": blocks_spec,
        "final_norm": _sd_norm(f"{bb_pref}norm."),
        "energy_ffn": _sd_ffn(head_pref),
        "head_reduce": head_reduce,
        "avg_num_nodes": avg_num_nodes,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "elem_ref": lin_ref,
    }


def _extract_official_eqv2_ir(
    source: typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
) -> dict[str, typing.Any]:
    """Load an official FAIRChem EquiformerV2 checkpoint or live module into pure-NumPy IR."""
    # Live objects
    if isinstance(source, tuple) and len(source) == 2 and hasattr(source[0], "blocks"):
        return _extract_eqv2_from_modules(
            source[0], source[1], species=species, label="EquiformerV2 (backbone+head)"
        )
    if hasattr(source, "backbone") and hasattr(source, "output_heads"):
        head = None
        for h in source.output_heads.values():
            if hasattr(h, "energy_block"):
                head = h
                break
        if head is None:
            raise ValueError("HydraModel has no scalar energy_block head.")
        return _extract_eqv2_from_modules(
            source.backbone, head, species=species, label="EquiformerV2 (HydraModel)"
        )

    p = Path(str(source).strip())
    if not p.is_file():
        raise FileNotFoundError(
            f"FAIRChem EquiformerV2 checkpoint file not found: '{p}'. "
            "Official Meta FAIR OMat24 EquiformerV2 checkpoints (e.g. "
            "'eqV2_31M_omat_mp_salex.pt') are hosted on Hugging Face "
            "(https://huggingface.co/facebook/OMAT24; requires `huggingface-cli login` "
            "and access approval). Download the `.pt` checkpoint locally and pass its path."
        )

    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            f"Loading EquiformerV2 PyTorch checkpoint '{p}' requires 'torch' and 'e3nn'."
        ) from exc

    raw = torch.load(str(p), map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        if "backbone" in raw and "head" in raw:
            return _extract_eqv2_from_modules(
                raw["backbone"], raw["head"], species=species, label=p.name
            )
        if "state_dict" in raw and "config" in raw:
            return _extract_eqv2_from_v1_state_dict(
                raw["state_dict"],
                raw["config"],
                species=species,
                label=p.name,
                normalizers=raw.get("normalizers"),
            )
        if "model" in raw and hasattr(raw["model"], "backbone"):
            m = raw["model"]
            head = next(
                h for h in m.output_heads.values() if hasattr(h, "energy_block")
            )
            return _extract_eqv2_from_modules(
                m.backbone, head, species=species, label=p.name
            )

    raise ValueError(
        f"Unrecognized EquiformerV2 checkpoint structure in '{p}' (type {type(raw).__name__})."
    )


def _eval_eqv2_ffn(
    tr: typing.Any,
    x: typing.Any,
    ffn: dict[str, typing.Any],
    to_grid_lmax: np.ndarray,
    from_grid_lmax: np.ndarray,
    *,
    np_dt: typing.Any,
    dt: str,
) -> typing.Any:
    """Evaluate an exact EquiformerV2 ``FeedForwardNetwork`` on L-major ``x`` ``(N, L, C)``."""
    lmax = ffn["lmax"]
    H = ffn["hidden_channels"]
    gating_scalars = None
    if ffn["use_grid_mlp"]:
        if ffn["use_sep_s2_act"] and ffn["scalar_mlp"] is not None:
            gating_scalars = eval_sequential_mlp(
                tr, x[:, 0:1, :], ffn["scalar_mlp"], np_dt=np_dt, dt=dt
            )
    elif ffn["gating_linear"] is not None:
        gating_scalars = eval_sequential_mlp(
            tr, x[:, 0:1, :], ffn["gating_linear"], np_dt=np_dt, dt=dt
        )

    xh = eval_so3_linear(tr, x, ffn["so3_linear_1"], np_dt=np_dt, dt=dt)

    if ffn["use_grid_mlp"]:
        tg_T = tr.asarray(to_grid_lmax.T.astype(np_dt), dtype=dt)
        fg_T = tr.asarray(from_grid_lmax.T.astype(np_dt), dtype=dt)
        xg = tr.permute_dims(tr.matmul(tr.permute_dims(xh, (0, 2, 1)), tg_T), (0, 2, 1))
        xg = eval_sequential_mlp(tr, xg, ffn["grid_mlp"], np_dt=np_dt, dt=dt)
        xh = tr.permute_dims(tr.matmul(tr.permute_dims(xg, (0, 2, 1)), fg_T), (0, 2, 1))
        if ffn["use_sep_s2_act"] and gating_scalars is not None:
            xh = (
                tr.concat([gating_scalars, xh[:, 1:, :]], axis=1)
                if xh.shape[1] > 1
                else gating_scalars
            )
    elif ffn["use_gate_act"]:
        assert gating_scalars is not None
        xh = gate_activation_m_major(
            tr, gating_scalars, xh, lmax, lmax, H, m_prime=False
        )
    elif ffn["use_sep_s2_act"]:
        assert gating_scalars is not None
        xh = separable_s2_activation(
            tr, gating_scalars, xh, to_grid_lmax, from_grid_lmax, np_dt=np_dt, dt=dt
        )
    else:
        xh = s2_activation(tr, xh, to_grid_lmax, from_grid_lmax, np_dt=np_dt, dt=dt)

    return eval_so3_linear(tr, xh, ffn["so3_linear_2"], np_dt=np_dt, dt=dt)


def _trace_official_eqv2(
    ir: dict[str, typing.Any],
    *,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace an extracted Meta FAIRChem EquiformerV2 model into dynamic ``(N, E)`` TensorIR."""
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    lmax = ir["lmax"]
    mmax = ir["mmax"]
    L_size = (lmax + 1) ** 2
    C = ir["sphere_channels"]
    cutoff = float(ir["cutoff"])

    def energy_fn(g: EdgeGraphInputs):
        assert g.src_idx is not None
        tr = g.tracer
        dt = edge_dtype

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-24))
        u = g.edge_vec / r[:, None]

        # Exact quaternion Wigner-D rotations with EquiformerV2 rotate_inv_rescale
        w_blocks = compute_wigner_blocks_from_unit_vec(tr, u, lmax, dt=dt)
        wigner, wigner_inv = assemble_wigner_m_major(
            tr, w_blocks, lmax, mmax, dt=dt, rescale_inv=True
        )

        # Edge distance Gaussian smearing + optional shared atom edge embeddings
        edge_dist = gaussian_smearing(
            tr, r, ir["dist_offset"], ir["dist_coeff"], np_dt=np_dt, dt=dt
        )
        if ir["shared_src_emb"] is not None and ir["shared_dst_emb"] is not None:
            se = tr.take(
                tr.asarray(ir["shared_src_emb"].astype(np_dt), dtype=dt),
                g.src_type_e,
                axis=0,
            )
            de = tr.take(
                tr.asarray(ir["shared_dst_emb"].astype(np_dt), dtype=dt),
                g.dst_type_e,
                axis=0,
            )
            edge_dist = tr.concat([edge_dist, se, de], axis=-1)

        # Initial node embedding + EdgeDegreeEmbedding
        x0 = tr.take(
            tr.asarray(ir["sphere_emb"].astype(np_dt), dtype=dt), g.dst_type, axis=0
        )
        if L_size > 1:
            x = tr.concat(
                [x0[:, None, :], tr.zeros((g.n_atoms, L_size - 1, C), dtype=dt)],
                axis=1,
            )
        else:
            x = x0[:, None, :]

        ede = ir["ede"]
        ede_edge = edge_dist
        if ede["use_atom_edge"]:
            se = tr.take(
                tr.asarray(ede["src_emb"].astype(np_dt), dtype=dt), g.src_type_e, axis=0
            )
            de = tr.take(
                tr.asarray(ede["dst_emb"].astype(np_dt), dtype=dt), g.dst_type_e, axis=0
            )
            ede_edge = tr.concat([edge_dist, se, de], axis=-1)
        m0 = ede["m0"]
        rad_ede = tr.reshape(
            eval_radial_mlp(tr, ede_edge, ede["rad_ops"], np_dt=np_dt, dt=dt),
            (g.n_edges, m0, C),
        )
        ede_msg = tr.matmul(wigner_inv[:, :, :m0], rad_ede) * (
            1.0 / ede["rescale_factor"]
        )
        x = x + tr.reshape(
            tr.scatter_add(
                tr.zeros((g.n_atoms, L_size * C), dtype=dt),
                g.dst_idx,
                tr.reshape(ede_msg, (g.n_edges, L_size * C)),
                axis=0,
            ),
            (g.n_atoms, L_size, C),
        )

        # Transformer blocks
        for blk in ir["blocks"]:
            x_res = x
            xn = eval_equivariant_norm(tr, x, blk["norm_1"], np_dt=np_dt, dt=dt)

            ga = blk["ga"]
            ga_edge = edge_dist
            if ga["use_atom_edge"]:
                se = tr.take(
                    tr.asarray(ga["src_emb"].astype(np_dt), dtype=dt),
                    g.src_type_e,
                    axis=0,
                )
                de = tr.take(
                    tr.asarray(ga["dst_emb"].astype(np_dt), dtype=dt),
                    g.dst_type_e,
                    axis=0,
                )
                ga_edge = tr.concat([edge_dist, se, de], axis=-1)

            x_src = tr.take(xn, g.src_idx, axis=0)
            x_dst = tr.take(xn, g.dst_idx, axis=0)
            x_cat = tr.concat([x_src, x_dst], axis=2)  # (E, L, 2C)

            if ga["use_m_share_rad"]:
                rw = tr.reshape(
                    eval_radial_mlp(
                        tr, ga_edge, ga["m_share_rad_ops"], np_dt=np_dt, dt=dt
                    ),
                    (g.n_edges, lmax + 1, 2 * C),
                )
                rw_parts = [
                    tr.broadcast_to(
                        rw[:, ell : ell + 1, :], (g.n_edges, 2 * ell + 1, 2 * C)
                    )
                    for ell in range(lmax + 1)
                ]
                x_cat = x_cat * tr.concat(rw_parts, axis=1)

            x_rot = tr.matmul(wigner, x_cat)  # (E, M, 2C)
            x_msg, x_0_extra = eval_so2_conv_m_major(
                tr,
                x_rot,
                None if ga["use_m_share_rad"] else ga_edge,
                ga["so2_conv_1"],
                None,
                np_dt=np_dt,
                dt=dt,
            )
            assert x_0_extra is not None
            n_heads = ga["num_heads"]
            d_alpha = ga["attn_alpha_channels"]
            d_val = ga["attn_value_channels"]
            alpha_c = n_heads * d_alpha
            x_0_alpha = x_0_extra[:, :alpha_c]
            x_0_gating = x_0_extra[:, alpha_c:]

            if ga["use_gate_act"]:
                x_msg = gate_activation_m_major(
                    tr,
                    x_0_gating,
                    x_msg,
                    lmax,
                    mmax,
                    ga["hidden_channels"],
                    m_prime=True,
                )
            elif ga["use_sep_s2_act"]:
                x_msg = separable_s2_activation(
                    tr,
                    x_0_gating,
                    x_msg,
                    ir["to_grid_m"],
                    ir["from_grid_m"],
                    np_dt=np_dt,
                    dt=dt,
                )
            else:
                x_msg = s2_activation(
                    tr, x_msg, ir["to_grid_m"], ir["from_grid_m"], np_dt=np_dt, dt=dt
                )

            x_msg, _ = eval_so2_conv_m_major(
                tr, x_msg, None, ga["so2_conv_2"], None, np_dt=np_dt, dt=dt
            )

            # Multi-head attention logits + exact segmented softmax over dst_idx
            xa = tr.reshape(x_0_alpha, (g.n_edges, n_heads, d_alpha))
            if ga["alpha_norm"] is not None:
                an = ga["alpha_norm"]
                xa = layer_norm_1d(
                    tr, xa, an["w"], an["b"], eps=an["eps"], np_dt=np_dt, dt=dt
                )
            xa = smooth_leaky_relu(tr, xa, alpha=0.2)
            logits = tr.sum(
                xa * tr.asarray(ga["alpha_dot"].astype(np_dt), dtype=dt)[None, :, :],
                axis=-1,
            )  # (E, H)
            shifted = logits - tr.mean(logits, axis=0, keepdims=True)
            exp_l = tr.exp(shifted)
            denom = tr.scatter_add(
                tr.zeros((g.n_atoms, n_heads), dtype=dt), g.dst_idx, exp_l, axis=0
            )
            alpha = exp_l / tr.take(denom, g.dst_idx, axis=0)  # (E, H)

            m_dim = int(x_msg.shape[1])
            hv_dim = n_heads * d_val
            x_msg = tr.reshape(
                tr.reshape(x_msg, (g.n_edges, m_dim, n_heads, d_val))
                * alpha[:, None, :, None],
                (g.n_edges, m_dim, hv_dim),
            )

            x_back = tr.matmul(wigner_inv, x_msg)  # (E, L, H*d_val)
            x_agg = tr.reshape(
                tr.scatter_add(
                    tr.zeros((g.n_atoms, L_size * hv_dim), dtype=dt),
                    g.dst_idx,
                    tr.reshape(x_back, (g.n_edges, L_size * hv_dim)),
                    axis=0,
                ),
                (g.n_atoms, L_size, hv_dim),
            )
            x = x_res + eval_so3_linear(tr, x_agg, ga["proj"], np_dt=np_dt, dt=dt)

            # FFN
            x_res = x
            xn2 = eval_equivariant_norm(tr, x, blk["norm_2"], np_dt=np_dt, dt=dt)
            xf = _eval_eqv2_ffn(
                tr,
                xn2,
                blk["ffn"],
                ir["to_grid_lmax"],
                ir["from_grid_lmax"],
                np_dt=np_dt,
                dt=dt,
            )
            if blk["ffn_shortcut"] is not None:
                x_res = eval_so3_linear(
                    tr, x_res, blk["ffn_shortcut"], np_dt=np_dt, dt=dt
                )
            x = x_res + xf

        # Final norm + scalar energy head
        x = eval_equivariant_norm(tr, x, ir["final_norm"], np_dt=np_dt, dt=dt)
        node_out = _eval_eqv2_ffn(
            tr,
            x,
            ir["energy_ffn"],
            ir["to_grid_lmax"],
            ir["from_grid_lmax"],
            np_dt=np_dt,
            dt=dt,
        )
        atom_e = node_out[:, 0, 0]
        if ir["head_reduce"] == "sum":
            atom_e = atom_e * (1.0 / float(ir["avg_num_nodes"]))
        elif ir["head_reduce"] == "mean":
            atom_e = atom_e * (1.0 / float(g.n_atoms))
        if ir["norm_std"] != 1.0:
            atom_e = atom_e * float(ir["norm_std"])
        if ir["norm_mean"] != 0.0:
            atom_e = atom_e + (float(ir["norm_mean"]) / float(g.n_atoms))
        if ir["elem_ref"] is not None:
            atom_e = atom_e + tr.take(
                tr.asarray(ir["elem_ref"].astype(np_dt), dtype=dt), g.dst_type, axis=0
            )
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=cutoff,
        species=ir["species"],
        architecture="equiformerv2",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
        training_level=f"EquiformerV2 ({ir['label']})",
    )


def _is_official_eqv2_source(source: typing.Any) -> bool:
    if isinstance(source, EqV2Params) or source is None:
        return False
    if hasattr(source, "backbone") or (
        isinstance(source, tuple) and len(source) == 2 and hasattr(source[0], "blocks")
    ):
        return True
    raw = str(source).strip()
    low = raw.lower()
    if low in {k.lower() for k in EQV2_PRESETS}:
        return False
    p = Path(raw)
    if p.suffix.lower() in (".pt", ".pth", ".ckpt"):
        return True
    return low.startswith("eqv2_")


def load_and_trace_eqv2(
    source: str | Path | EqV2Params | typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    allow_random_weights: bool = False,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace an official Meta FAIRChem EquiformerV2 checkpoint or user ``EqV2Params`` into dynamic ``(N, E)`` TensorIR."""
    if _is_official_eqv2_source(source):
        ir = _extract_official_eqv2_ir(source, species=species)
        return _trace_official_eqv2(
            ir,
            edge_dtype=edge_dtype,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )

    params, used_random = resolve_architecture_mlip_params(
        source,
        frontend="eqv2",
        params_cls=EqV2Params,
        block_cls=EqV2BlockParams,
        valid_presets=EQV2_PRESETS.keys(),
        preset_factory=lambda name: make_eqv2_preset(
            name, species=species or ("O", "H")
        ),
        allow_random_weights=allow_random_weights,
    )

    sp = tuple(species) if species is not None else params.species
    rcut = float(params.rcut)
    c_dim = params.channels
    h_cnt = params.n_heads
    d_head = c_dim // h_cnt
    n_rbf = params.n_rbf
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    centers = np.linspace(0.4, rcut, n_rbf, dtype=np_dt)
    gamma = np_dt(1.0 / ((rcut / n_rbf) ** 2))

    def energy_fn(g: EdgeGraphInputs):
        assert g.src_idx is not None
        tr = g.tracer
        dt = edge_dtype

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-16))
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r

        u = tr.clip(r / rcut, 0.0, 1.0)
        om = 1.0 - u
        env = tr.where(r < rcut, (om * om * om) * (1.0 + u * (3.0 + 6.0 * u)), 0.0)
        dr = r[:, None] - tr.asarray(centers, dtype=dt)[None, :]
        rbf = tr.exp(-gamma * (dr * dr)) * env[:, None]

        sh = _real_sph_harm_basis(tr, ux, uy, uz, 2)
        y1 = _stack_channels(tr, sh[1])
        y2 = _stack_channels(tr, sh[2])

        h0 = tr.take(
            tr.asarray(params.node_emb.astype(np_dt), dtype=dt), g.dst_type, axis=0
        )
        h1 = tr.zeros((g.n_atoms, 3, c_dim), dtype=dt)
        h2 = tr.zeros((g.n_atoms, 5, c_dim), dtype=dt)

        for blk in params.blocks:
            q_n = tr.matmul(h0, tr.asarray(blk.w_q.astype(np_dt), dtype=dt))
            k_n = tr.matmul(h0, tr.asarray(blk.w_k.astype(np_dt), dtype=dt))
            v_n = tr.matmul(h0, tr.asarray(blk.w_v.astype(np_dt), dtype=dt))

            q_e = tr.take(q_n, g.dst_idx, axis=0)
            k_e = tr.take(k_n, g.src_idx, axis=0)
            v0_e = tr.take(v_n, g.src_idx, axis=0)
            h1_j = tr.take(h1, g.src_idx, axis=0)
            h2_j = tr.take(h2, g.src_idx, axis=0)

            r_att = tr.matmul(rbf, tr.asarray(blk.rad_attn.astype(np_dt), dtype=dt))
            z_att = tr.reshape(_silu(tr, q_e + k_e + r_att), (g.n_edges, h_cnt, d_head))
            logits_h = tr.sum(
                z_att * tr.asarray(blk.attn_vec.astype(np_dt), dtype=dt)[None, :, :],
                axis=-1,
            )  # (E, H)
            w_unnorm = tr.exp(tr.clip(logits_h, -12.0, 12.0)) * env[:, None]
            w_denom = tr.scatter_add(
                tr.zeros((g.n_atoms, h_cnt), dtype=dt), g.dst_idx, w_unnorm, axis=0
            )
            alpha_h = w_unnorm / (tr.take(w_denom, g.dst_idx, axis=0) + 1.0)
            alpha_c = tr.reshape(
                tr.broadcast_to(alpha_h[:, :, None], (g.n_edges, h_cnt, d_head)),
                (g.n_edges, c_dim),
            )

            rv = (
                tr.matmul(rbf, tr.asarray(blk.rad_val.astype(np_dt), dtype=dt))
                * env[:, None]
            )
            g00 = rv[:, 0:c_dim]
            g11 = rv[:, c_dim : 2 * c_dim]
            g22 = rv[:, 2 * c_dim : 3 * c_dim]
            g01 = rv[:, 3 * c_dim : 4 * c_dim]
            g02 = rv[:, 4 * c_dim : 5 * c_dim]

            dot1 = tr.sum(h1_j * y1[:, :, None], axis=1)
            dot2 = tr.sum(h2_j * y2[:, :, None], axis=1)
            msg0 = alpha_c * (v0_e * g00 + dot1 * g11 + dot2 * g22)
            msg1 = alpha_c[:, None, :] * (
                h1_j * g11[:, None, :] + y1[:, :, None] * (v0_e * g01)[:, None, :]
            )
            msg2 = alpha_c[:, None, :] * (
                h2_j * g22[:, None, :] + y2[:, :, None] * (v0_e * g02)[:, None, :]
            )

            agg0 = tr.scatter_add(
                tr.zeros((g.n_atoms, c_dim), dtype=dt), g.dst_idx, msg0, axis=0
            )
            agg1 = tr.scatter_add(
                tr.zeros((g.n_atoms, 3, c_dim), dtype=dt), g.dst_idx, msg1, axis=0
            )
            agg2 = tr.scatter_add(
                tr.zeros((g.n_atoms, 5, c_dim), dtype=dt), g.dst_idx, msg2, axis=0
            )

            h0 = h0 + tr.matmul(agg0, tr.asarray(blk.out_proj0.astype(np_dt), dtype=dt))
            h1 = h1 + tr.matmul(agg1, tr.asarray(blk.out_proj1.astype(np_dt), dtype=dt))
            h2 = h2 + tr.matmul(agg2, tr.asarray(blk.out_proj2.astype(np_dt), dtype=dt))

            v_sq = tr.sum(h1 * h1, axis=1) + tr.sum(h2 * h2, axis=1)
            rms = 1.0 / tr.sqrt(tr.mean(h0 * h0 + v_sq, axis=-1)[:, None] + 1e-6)
            xn = h0 * rms
            gate = _silu(
                tr, tr.matmul(xn, tr.asarray(blk.ffn_gate.astype(np_dt), dtype=dt))
            )
            val = tr.matmul(xn, tr.asarray(blk.ffn_val.astype(np_dt), dtype=dt))
            h0 = h0 + tr.matmul(
                gate * val, tr.asarray(blk.ffn_out.astype(np_dt), dtype=dt)
            )

        out_h = _silu(
            tr,
            tr.matmul(h0, tr.asarray(params.out_w0.astype(np_dt), dtype=dt))
            + tr.asarray(params.out_b0.astype(np_dt), dtype=dt),
        )
        e_atom = tr.reshape(
            tr.matmul(out_h, tr.asarray(params.out_w1.astype(np_dt), dtype=dt))
            + tr.asarray(params.out_b1.astype(np_dt), dtype=dt),
            (g.n_atoms,),
        )
        return tr.sum(e_atom), e_atom

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="equiformerv2",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
        training_level=(
            "EquiformerV2 [UNTRAINED RANDOM WEIGHTS]"
            if used_random
            else "EquiformerV2 (user params)"
        ),
    )
