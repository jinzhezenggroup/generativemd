"""Pure Array-API Strictly-Local Edge-Equivariant Allegro Frontend (`allegro`).

Implements Musaelian et al. (Nature Commun. 14, 579 (2023)) strictly-local
many-body equivariant tensor-product potential (`Allegro`) in TWO modes:

1. **Real Allegro checkpoints** (`nequip-allegro`):
   - Deployed TorchScript ``.pth`` / ``.nequip.pth`` files (from ``nequip-deploy``),
   - Training checkpoints ``.pth`` / ``.ckpt`` (pickled model, ``{config, state_dict}``,
     or raw ``state_dict`` paired with ``config`` / sibling ``config.yaml``),
   - Live ``allegro`` / ``nequip`` PyTorch models (``GraphModel`` / ``SequentialGraphNetwork``),
   - Pre-extracted pure-NumPy ``.npz`` checkpoint archives (zero PyTorch / ``e3nn`` /
     ``nequip`` / ``allegro`` dependency at trace or compile time!).
   Preserves Allegro's strictly-local ``include_src_idx=False`` graph contract
   (zero multi-hop halo exchange!).
2. **Lightweight ``AllegroParams`` / ``"allegro-l1"`` / ``"allegro-l2"`` templates**:
   - Retains strict no-silent-random-weights safety guard (``allow_random_weights=True``
     required for synthetic presets) and bit-exact ``.npz`` parameter persistence.
"""

from __future__ import annotations

import json
import math
import typing
import zipfile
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
from ._nequip_common import (
    apply_activation,
    apply_activation_np,
    apply_energy_scaling,
    e3nn_spherical_harmonics,
    extract_energy_scaling,
    load_nequip_ecosystem_model,
    poly_cutoff,
    resolve_type_names_and_selection,
    unwrap_nequip_model,
)
from ._param_io import resolve_architecture_mlip_params

_ALLEGRO_CKPT_SCHEMA_KEY = "__gmd_allegro_ckpt_schema__"
_ALLEGRO_CKPT_SCHEMA_VERSION = 1
_TORCH_CKPT_SUFFIXES = (".pth", ".pt", ".ckpt")

ALLEGRO_PRESETS: dict[str, dict[str, int | float]] = {
    "allegro-l1": {"n_layers": 2, "channels": 32, "n_rbf": 24, "rcut": 5.0},
    "allegro-l2": {"n_layers": 3, "channels": 32, "n_rbf": 32, "rcut": 5.5},
}


@dataclass(frozen=True)
class AllegroLayerParams:
    env_w: (
        np.ndarray
    )  # (C, 2 * C) weights producing l=1 and l=2 environment projections
    tp_lin1: np.ndarray  # (C, C)
    tp_lin2: np.ndarray  # (C, C)
    latent_w0: (
        np.ndarray
    )  # (3 * C, C) scalar track update from [x_ij, <V1, E1>, <V2, E2>]
    latent_b0: np.ndarray  # (C,)
    latent_w1: np.ndarray  # (C, C)
    latent_b1: np.ndarray  # (C,)
    v_gate: np.ndarray  # (C, 2 * C) scalar gating of V1 and V2 tracks


@dataclass(frozen=True)
class AllegroParams:
    species: tuple[str, ...]
    rcut: float
    n_rbf: int
    channels: int
    pair_emb: np.ndarray  # (P, P, C)
    rad_w: np.ndarray  # (n_rbf, C)
    layers: tuple[AllegroLayerParams, ...]
    out_w0: np.ndarray
    out_b0: np.ndarray
    out_w1: np.ndarray
    out_b1: np.ndarray


def make_allegro_preset(
    preset: str = "allegro-l2",
    *,
    species: typing.Sequence[str] = ("Si", "O"),
    seed: int = 202605,
) -> AllegroParams:
    cfg = ALLEGRO_PRESETS.get(preset.lower(), ALLEGRO_PRESETS["allegro-l2"])
    sp = tuple(species)
    p_cnt = len(sp)
    c_dim = int(cfg["channels"])
    n_rbf = int(cfg["n_rbf"])
    n_lyr = int(cfg["n_layers"])
    rcut = float(cfg["rcut"])
    rng = np.random.default_rng(seed)

    def _w(d_in: int, d_out: int) -> np.ndarray:
        return rng.normal(0.0, 0.2 / math.sqrt(d_in), size=(d_in, d_out)).astype(
            np.float64
        )

    layers = tuple(
        AllegroLayerParams(
            env_w=_w(c_dim, 2 * c_dim),
            tp_lin1=_w(c_dim, c_dim),
            tp_lin2=_w(c_dim, c_dim),
            latent_w0=_w(3 * c_dim, c_dim),
            latent_b0=np.zeros(c_dim),
            latent_w1=_w(c_dim, c_dim),
            latent_b1=np.zeros(c_dim),
            v_gate=_w(c_dim, 2 * c_dim),
        )
        for _ in range(n_lyr)
    )
    return AllegroParams(
        species=sp,
        rcut=rcut,
        n_rbf=n_rbf,
        channels=c_dim,
        pair_emb=rng.normal(0.0, 0.4, size=(p_cnt, p_cnt, c_dim)).astype(np.float64),
        rad_w=_w(n_rbf, c_dim),
        layers=layers,
        out_w0=_w(c_dim, c_dim),
        out_b0=np.zeros(c_dim),
        out_w1=_w(c_dim, 1),
        out_b1=np.zeros(1),
    )


def _silu(tr: typing.Any, x: typing.Any) -> typing.Any:
    return x * (0.5 * (1.0 + tr.tanh(0.5 * x)))


# ---------------------------------------------------------------------------
# Real Allegro checkpoint weight extraction (PyTorch / e3nn -> pure NumPy)
# ---------------------------------------------------------------------------


def _eval_scalar_mlp_np(
    x: np.ndarray, layers: list[dict[str, typing.Any]]
) -> np.ndarray:
    h = x.astype(np.float64)
    for lyr in layers:
        h = h @ np.asarray(lyr["weight"], dtype=np.float64)
        if lyr.get("bias") is not None:
            h = h + np.asarray(lyr["bias"], dtype=np.float64)
        h = apply_activation_np(h, lyr["act"], float(lyr.get("cst", 1.0)))
    return h


def _extract_allegro_scalar_mlp(
    mlp_mod: typing.Any, dtype: str = "float64"
) -> list[dict[str, typing.Any]]:
    """Extract effective per-layer weights & activations from ``allegro.nn.ScalarMLPFunction``.

    Handles both collapsed linear chains (``multi_dot``) and nonlinear FX graphs
    (``silu`` / ``ShiftedSoftPlus`` with ``e3nn.math.normalize2mom`` scaling baked
    into ``addmm(..., alpha=...)``), numerically verified against the live PyTorch MLP.
    """
    import torch

    if hasattr(mlp_mod, "_module"):
        mlp_mod = mlp_mod._module

    in_dim = int(mlp_mod.in_features)
    fwd = mlp_mod._forward

    # Determine probe dtype from module weights.
    first_w = next(iter(fwd.parameters()), None)
    param_dtype = (
        first_w.dtype
        if (first_w is not None and first_w.dtype in (torch.float32, torch.float64))
        else torch.float32
    )

    if not bool(getattr(mlp_mod, "is_nonlinear", False)):
        # Pure linear MLP (single or multi_dot collapsed): extract exact linear map by probing.
        with torch.no_grad():
            eye = torch.eye(in_dim, dtype=param_dtype)
            w_eff = mlp_mod(eye).detach().cpu().numpy().astype(np.float64)
            z_out = (
                mlp_mod(torch.zeros((1, in_dim), dtype=param_dtype))
                .detach()
                .cpu()
                .numpy()[0]
            )
        if float(np.max(np.abs(z_out))) > 1e-7:
            w_eff = w_eff - z_out[None, :]
            bias = np.ascontiguousarray(z_out.astype(dtype))
        else:
            bias = None
        layers = [
            {
                "weight": np.ascontiguousarray(w_eff.astype(dtype)),
                "bias": bias,
                "act": None,
                "cst": 1.0,
            }
        ]
    else:
        # Nonlinear MLP: inspect FX graph nodes to get exact addmm alpha & activation.
        num_layers = int(mlp_mod.num_layers)
        raw_weights = [
            getattr(fwd, f"_weight_{k}").detach().cpu().numpy().astype(np.float64)
            for k in range(num_layers)
        ]

        alphas: list[float] = []
        act_names: list[str | None] = []
        for node in fwd.graph.nodes:
            if node.op == "call_function":
                tgt = node.target
                if tgt is torch.addmm:
                    alpha = float(node.kwargs.get("alpha", 1.0))
                    alphas.append(alpha)
                    act_names.append(None)
                elif tgt is torch.nn.functional.silu:
                    if act_names:
                        act_names[-1] = "silu"
                else:
                    tname = str(
                        getattr(tgt, "__name__", "") or getattr(tgt, "name", "") or ""
                    ).lower()
                    if "silu" in tname and act_names:
                        act_names[-1] = "silu"
                    elif ("shiftedsoftplus" in tname or "ssp" in tname) and act_names:
                        act_names[-1] = "ssp"

        if len(alphas) != num_layers:
            raise RuntimeError(
                f"Expected {num_layers} addmm nodes in ScalarMLPFunction FX graph, "
                f"found {len(alphas)}."
            )

        layers = []
        for k in range(num_layers):
            w_eff = raw_weights[k] * alphas[k]
            b_attr = getattr(fwd, f"_bias_{k}", None)
            bias = (
                np.ascontiguousarray(
                    b_attr.detach().cpu().numpy().reshape(-1).astype(dtype)
                )
                if b_attr is not None
                else None
            )
            layers.append(
                {
                    "weight": np.ascontiguousarray(w_eff.astype(dtype)),
                    "bias": bias,
                    "act": act_names[k],
                    "cst": 1.0,
                }
            )

    # Numerically verify extracted MLP against PyTorch forward pass.
    rng = np.random.default_rng(1234)
    x_np = rng.normal(0.0, 0.7, size=(5, in_dim))
    with torch.no_grad():
        y_ref = (
            mlp_mod(torch.tensor(x_np, dtype=param_dtype))
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
    y_chk = _eval_scalar_mlp_np(x_np, layers)
    max_diff = float(np.max(np.abs(y_chk - y_ref)))
    tol = 1e-2 if getattr(mlp_mod, "use_bfloat16", False) else 1e-4
    if max_diff > tol:
        raise RuntimeError(
            f"Allegro ScalarMLPFunction extraction mismatch: max_diff={max_diff:.3e}"
        )
    return layers


def _extract_allegro_tp(
    tp_mod: typing.Any, dtype: str = "float64"
) -> dict[str, typing.Any]:
    """Extract strided ``Contracter`` tensor product into pre-contracted dense Wigner-3j."""
    import torch

    w3j = tp_mod._big_w3j.detach().cpu().numpy().astype(np.float64)
    has_weight = bool(tp_mod.has_weight)
    mode = str(tp_mod.connection_mode)
    dim_in1 = int(tp_mod._dim_in1)
    dim_in2 = int(tp_mod._dim_in2)
    dim_out = int(tp_mod._dim_out)
    mul_out = int(tp_mod._mul_out)

    # Determine if w3j is ij-diagonal by shape.
    if has_weight:
        w = tp_mod.w.detach().cpu().numpy().astype(np.float64)
        num_paths = len(tp_mod.instructions)
        has_p_dim = num_paths > 1
        expected_diag_ndim = 3 if has_p_dim else 2
        is_diag = w3j.ndim == expected_diag_ndim

        if mode == "p":
            # w has shape (num_paths,), contract p axis away -> (dim_out, dim_in1[, dim_in2]).
            eff = np.tensordot(w, w3j, axes=([0], [0])) if has_p_dim else w3j * float(w)
            eff_mode = "uuu_unweighted"
        elif mode == "uuu":
            # w has shape (mul[, num_paths]) -> (mul, dim_out, dim_in1[, dim_in2])
            if has_p_dim:
                eff = np.einsum("up,pk...->uk...", w, w3j)
            else:
                eff = np.einsum("u,k...->uk...", w, w3j)
            eff_mode = "uuu_weighted"
        elif mode == "uvv":
            # w has shape (mul1, mul2[, num_paths]) -> (mul1, mul2, dim_out, dim_in1[, dim_in2])
            if has_p_dim:
                eff = np.einsum("uvp,pk...->uvk...", w, w3j)
            else:
                eff = np.einsum("uv,k...->uvk...", w, w3j)
            eff_mode = "uvv_weighted"
        else:
            raise ValueError(f"Unsupported Allegro Contracter mode: {mode!r}")
    else:
        is_diag = w3j.ndim == 2
        eff = w3j
        eff_mode = "uuu_unweighted"

    # Numerically verify extracted Contracter against live PyTorch module.
    rng = np.random.default_rng(5678)
    b_sz = 3
    x1_np = rng.normal(size=(b_sz, mul_out, dim_in1))
    x2_np = rng.normal(size=(b_sz, mul_out, dim_in2))
    w_dt = tp_mod._big_w3j.dtype
    with torch.no_grad():
        y_ref = (
            tp_mod(torch.tensor(x1_np, dtype=w_dt), torch.tensor(x2_np, dtype=w_dt))
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    if eff_mode == "uuu_unweighted":
        if is_diag:
            y_chk = np.einsum("zui,ki->zuk", x1_np * x2_np, eff)
        else:
            y_chk = np.einsum("zui,zuj,kij->zuk", x1_np, x2_np, eff)
    elif eff_mode == "uuu_weighted":
        if is_diag:
            y_chk = np.einsum("zui,uki->zuk", x1_np * x2_np, eff)
        else:
            y_chk = np.einsum("zui,zuj,ukij->zuk", x1_np, x2_np, eff)
    else:
        if is_diag:
            y_chk = np.einsum("zui,zvi,uvki->zvk", x1_np, x2_np, eff)
        else:
            y_chk = np.einsum("zui,zvj,uvkij->zvk", x1_np, x2_np, eff)

    max_diff = float(np.max(np.abs(y_chk - y_ref)))
    if max_diff > 1e-4:
        raise RuntimeError(
            f"Allegro Contracter extraction mismatch ({eff_mode}, diag={is_diag}): "
            f"max_diff={max_diff:.3e}"
        )

    return {
        "mode": eff_mode,
        "is_diag": bool(is_diag),
        "dim_in1": dim_in1,
        "dim_in2": dim_in2,
        "dim_out": dim_out,
        "mul": mul_out,
        "w3j": np.ascontiguousarray(eff.astype(dtype)),
    }


def _extract_allegro_strided_linear(
    lin_mod: typing.Any, dtype: str = "float64"
) -> dict[str, typing.Any] | None:
    """Extract strided ``allegro.nn._strided.Linear`` into per-irrep-group 2D GEMMs."""
    import torch
    from allegro.nn._strided._layout import StridedLayout
    from e3nn import o3

    if isinstance(lin_mod, torch.nn.Identity):
        return None

    layout_in = StridedLayout(o3.Irreps(lin_mod.irreps_in))
    layout_out = StridedLayout(o3.Irreps(lin_mod.irreps_out))
    mul_in = int(layout_in.mul)
    mul_out = int(layout_out.mul)
    ws = lin_mod.w.detach().cpu().numpy().astype(np.float64)
    w_dt = lin_mod.w.dtype

    groups: list[dict[str, typing.Any]] = []
    w_index = 0
    for i_out, ins_grp_ins in enumerate(lin_mod._ins_group_irrep_slice):
        ir_out = layout_out.base_irreps[i_out].ir
        d_out = int(ir_out.dim)
        if ins_grp_ins is None:
            groups.append(
                {
                    "empty": True,
                    "d": d_out,
                    "in_start": 0,
                    "in_end": 0,
                    "n": 0,
                    "weight": np.zeros((0, mul_out), dtype=dtype),
                }
            )
            continue
        min_in, max_in = int(ins_grp_ins[0]), int(ins_grp_ins[1])
        n_rep = 1 + max_in - min_in
        in_start = int(layout_in.base_irreps[:min_in].dim)
        in_end = int(layout_in.base_irreps[: max_in + 1].dim)
        n_weight = mul_in * n_rep * mul_out
        # Stored in allegro as (mul_out, mul_in, n_rep); scale by 1 / sqrt(mul_in * n_rep).
        w_blk = ws[w_index : w_index + n_weight].reshape(mul_out, mul_in, n_rep)
        w_index += n_weight
        scale = 1.0 / math.sqrt(float(mul_in * n_rep))
        # Reshape to (mul_in * n_rep, mul_out) for direct 2D GEMM.
        w_mat = np.ascontiguousarray(
            (
                np.transpose(w_blk, (1, 2, 0)).reshape(mul_in * n_rep, mul_out) * scale
            ).astype(dtype)
        )
        groups.append(
            {
                "empty": False,
                "d": d_out,
                "in_start": in_start,
                "in_end": in_end,
                "n": n_rep,
                "weight": w_mat,
            }
        )

    # Numerically verify extracted strided linear against live PyTorch module.
    rng = np.random.default_rng(9012)
    b_sz = 3
    x_np = rng.normal(size=(b_sz, mul_in, int(layout_in.base_dim)))
    with torch.no_grad():
        y_ref = (
            lin_mod(torch.tensor(x_np, dtype=w_dt))
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
    parts = []
    for g in groups:
        d = g["d"]
        if g["empty"]:
            parts.append(np.zeros((b_sz, mul_out, d), dtype=np.float64))
        else:
            sl = x_np[:, :, g["in_start"] : g["in_end"]].reshape(
                b_sz, mul_in, g["n"], d
            )
            sl_2d = np.transpose(sl, (0, 3, 1, 2)).reshape(b_sz * d, mul_in * g["n"])
            out_g = (sl_2d @ g["weight"].astype(np.float64)).reshape(b_sz, d, mul_out)
            parts.append(np.transpose(out_g, (0, 2, 1)))
    y_chk = np.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]
    max_diff = float(np.max(np.abs(y_chk - y_ref)))
    if max_diff > 1e-4:
        raise RuntimeError(
            f"Allegro strided Linear extraction mismatch: max_diff={max_diff:.3e}"
        )

    return {
        "mul_in": mul_in,
        "mul_out": mul_out,
        "dim_in": int(layout_in.base_dim),
        "dim_out": int(layout_out.base_dim),
        "groups": groups,
    }


def extract_allegro_checkpoint(
    source: str | Path | typing.Any,
    out_path: str | Path | None = None,
    *,
    species: typing.Sequence[str] | None = None,
    config: str | Path | dict[str, typing.Any] | None = None,
    dtype: str = "float64",
) -> dict[str, typing.Any]:
    """Extract all parameters of a real Allegro PyTorch model / checkpoint into pure NumPy.

    If ``out_path`` is provided, also writes a self-contained pure-NumPy ``.npz``
    archive via :func:`save_allegro_checkpoint_npz` that loads with zero PyTorch,
    ``e3nn``, ``nequip``, or ``allegro`` dependency.
    """
    model, metadata = load_nequip_ecosystem_model(source, config=config)
    seq_net, rescale_info = unwrap_nequip_model(model)
    mods = seq_net._modules

    if "allegro" not in mods or "radial_basis" not in mods or "typeembed" not in mods:
        raise ValueError(
            "Model does not appear to be an Allegro SequentialGraphNetwork "
            f"(found submodules: {list(mods.keys())})."
        )

    al_mod = mods["allegro"]
    num_types = int(al_mod.num_types)
    active_species, sel_indices = resolve_type_names_and_selection(
        seq_net, metadata, num_types=num_types, species=species
    )

    # 1. Radial basis (`AllegroBesselBasis` or `NormalizedBasis`)
    rb_mod = mods["radial_basis"]
    rb_cls = type(rb_mod).__name__
    if rb_cls == "AllegroBesselBasis":
        r_max = float(rb_mod.r_max)
        per_edge_type = bool(rb_mod._per_edge_type)
        bw_raw = rb_mod.bessel_weights.detach().cpu().numpy().astype(np.float64)
        rr_raw = rb_mod._rmax_recip.detach().cpu().numpy().astype(np.float64)
        if per_edge_type:
            n_b = int(rb_mod.num_basis)
            bw_grid = bw_raw.reshape(num_types, num_types, n_b)[
                np.ix_(sel_indices, sel_indices)
            ]
            rr_grid = rr_raw.reshape(num_types, num_types)[
                np.ix_(sel_indices, sel_indices)
            ]
            radial_cfg: dict[str, typing.Any] = {
                "kind": "allegro_bessel",
                "per_edge_type": True,
                "num_basis": n_b,
                "cutoff_p": float(rb_mod.PolynomialCutoff_p),
                "bessel_weights": np.ascontiguousarray(bw_grid.astype(dtype)),
                "rmax_recip": np.ascontiguousarray(rr_grid.astype(dtype)),
            }
        else:
            radial_cfg = {
                "kind": "allegro_bessel",
                "per_edge_type": False,
                "num_basis": int(rb_mod.num_basis),
                "cutoff_p": float(rb_mod.PolynomialCutoff_p),
                "bessel_weights": np.ascontiguousarray(bw_raw.astype(dtype)),
                "rmax_recip": float(rr_raw.reshape(-1)[0]),
            }
    elif rb_cls == "NormalizedBasis":
        r_max = float(rb_mod.r_max)
        orig = rb_mod.basis
        if type(orig).__name__ != "BesselBasis":
            raise ValueError(
                f"Unsupported NormalizedBasis inner basis {type(orig).__name__}; expected BesselBasis."
            )
        radial_cfg = {
            "kind": "normalized_bessel",
            "num_basis": int(orig.num_basis),
            "r_max": float(orig.r_max),
            "prefactor": float(orig.prefactor),
            "bessel_weights": np.ascontiguousarray(
                orig.bessel_weights.detach().cpu().numpy().astype(dtype)
            ),
            "mean_shift": bool(rb_mod.norm_basis_mean_shift),
            "mean": (
                np.ascontiguousarray(rb_mod._mean.detach().cpu().numpy().astype(dtype))
                if rb_mod.norm_basis_mean_shift
                else None
            ),
            "inv_std": np.ascontiguousarray(
                rb_mod._inv_std.detach().cpu().numpy().astype(dtype)
            ),
        }
    else:
        raise ValueError(f"Unsupported Allegro radial basis module: {rb_cls}")

    # 2. ProductTypeEmbedding
    te_mod = mods["typeembed"]
    te_raw = te_mod.type_embeddings.detach().cpu().numpy().astype(np.float64)
    # Shape: (2, num_types, D // 2) -> subset along axis 1 to active species.
    type_embeddings = np.ascontiguousarray(te_raw[:, sel_indices, :].astype(dtype))
    basis_mlp = _extract_allegro_scalar_mlp(te_mod.basis_mlp, dtype=dtype)

    # 3. SphericalHarmonicEdgeAttrs
    sh_mod = mods["spharm"]
    sh_ls = [int(ir.l) for mul, ir in sh_mod.irreps_edge_sh for _ in range(int(mul))]
    sh_lmax = max(sh_ls)
    sh_normalize = bool(getattr(sh_mod.sh, "normalize", True))
    sh_normalization = str(getattr(sh_mod.sh, "normalization", "component"))

    # 4. Allegro_Module core
    def _extract_weighter(w_mod: typing.Any) -> dict[str, typing.Any]:
        wir = bool(w_mod.weight_individual_irreps)
        return {
            "weight_individual_irreps": wir,
            "multiplicity_out": int(w_mod.multiplicity_out),
            "weight_numel": int(w_mod.weight_numel),
            "alpha": float(w_mod.alpha),
            "n_irreps": int(w_mod._num_irreps),
            "rtoi": (
                np.ascontiguousarray(w_mod._rtoi.detach().cpu().numpy().astype(dtype))
                if wir
                else None
            ),
        }

    edge_weighter = _extract_weighter(al_mod._edge_weighter)
    env_weighter = _extract_weighter(al_mod._env_weighter)

    # Precompute exact ResNet update coefficients from _latent_resnet_coefficients_params.
    lc_params = (
        al_mod._latent_resnet_coefficients_params.detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    lc = np.exp(lc_params - np.max(lc_params))
    lc_cumsum = np.cumsum(lc) + 1e-12
    resnet_coeff_old = [0.0] + [
        float(math.sqrt(lc_cumsum[i - 1] / lc_cumsum[i])) for i in range(1, len(lc))
    ]
    resnet_coeff_new = [1.0] + [
        float(math.sqrt(lc[i] / lc_cumsum[i])) for i in range(1, len(lc))
    ]

    allegro_layers = []
    for li in range(int(al_mod.num_layers)):
        allegro_layers.append(
            {
                "latent": _extract_allegro_scalar_mlp(al_mod.latents[li], dtype=dtype),
                "env_embed_mlp": _extract_allegro_scalar_mlp(
                    al_mod.env_embed_mlps[li], dtype=dtype
                ),
                "tp": _extract_allegro_tp(al_mod.tps[li], dtype=dtype),
                "linear": _extract_allegro_strided_linear(
                    al_mod.linears[li], dtype=dtype
                ),
                "n_scalar_outs": int(al_mod._n_scalar_outs[li]),
            }
        )
    final_latent = _extract_allegro_scalar_mlp(al_mod.final_latent, dtype=dtype)

    # 5. Edge energy readout + EdgewiseEnergySum + PerSpeciesScaleShift + RescaleOutput
    edge_eng_mlp = _extract_allegro_scalar_mlp(mods["edge_eng"], dtype=dtype)
    edge_sum_mod = mods["edge_eng_sum"]
    edge_eng_factor = (
        float(edge_sum_mod._factor)
        if getattr(edge_sum_mod, "_factor", None) is not None
        else 1.0
    )
    scaling = extract_energy_scaling(
        seq_net, rescale_info, num_types=num_types, sel_indices=sel_indices
    )

    weights: dict[str, typing.Any] = {
        "species": active_species,
        "rcut": r_max,
        "radial": radial_cfg,
        "type_embeddings": type_embeddings,
        "basis_mlp": basis_mlp,
        "sh_ls": sh_ls,
        "sh_lmax": sh_lmax,
        "sh_normalize": sh_normalize,
        "sh_normalization": sh_normalization,
        "num_tensor_features": int(al_mod.num_tensor_features),
        "latent_resnet": bool(al_mod.latent_resnet),
        "self_edge_tensor_product": bool(al_mod.self_edge_tensor_product),
        "resnet_coeff_old": resnet_coeff_old,
        "resnet_coeff_new": resnet_coeff_new,
        "edge_weighter": edge_weighter,
        "env_weighter": env_weighter,
        "layers": allegro_layers,
        "final_latent": final_latent,
        "edge_eng_mlp": edge_eng_mlp,
        "edge_eng_factor": edge_eng_factor,
        "scaling": scaling,
        "training_level": f"Allegro ({metadata.get('nequip_version') or 'checkpoint'})",
    }

    if out_path is not None:
        save_allegro_checkpoint_npz(weights, out_path)
    return weights


def save_allegro_checkpoint_npz(
    weights: dict[str, typing.Any], path: str | Path
) -> Path:
    """Serialize extracted real Allegro weights to a pure-NumPy ``.npz`` archive."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}

    def _put(key: str, arr: np.ndarray) -> str:
        arrays[key] = np.ascontiguousarray(arr)
        return key

    def _pack_mlp(
        prefix: str, mlp: list[dict[str, typing.Any]]
    ) -> list[dict[str, typing.Any]]:
        return [
            {
                "weight_key": _put(f"{prefix}_l{k}_w", lyr["weight"]),
                "bias_key": (
                    _put(f"{prefix}_l{k}_b", lyr["bias"])
                    if lyr.get("bias") is not None
                    else None
                ),
                "act": lyr["act"],
                "cst": float(lyr.get("cst", 1.0)),
            }
            for k, lyr in enumerate(mlp)
        ]

    def _pack_weighter(prefix: str, wm: dict[str, typing.Any]) -> dict[str, typing.Any]:
        return {
            "weight_individual_irreps": bool(wm["weight_individual_irreps"]),
            "multiplicity_out": int(wm["multiplicity_out"]),
            "weight_numel": int(wm["weight_numel"]),
            "alpha": float(wm["alpha"]),
            "n_irreps": int(wm["n_irreps"]),
            "rtoi_key": (
                _put(f"{prefix}_rtoi", wm["rtoi"])
                if wm.get("rtoi") is not None
                else None
            ),
        }

    rad = weights["radial"]
    if rad["kind"] == "allegro_bessel":
        rad_meta: dict[str, typing.Any] = {
            "kind": "allegro_bessel",
            "per_edge_type": bool(rad["per_edge_type"]),
            "num_basis": int(rad["num_basis"]),
            "cutoff_p": float(rad["cutoff_p"]),
            "bessel_weights_key": _put("rad_bw", rad["bessel_weights"]),
            "rmax_recip_key": (
                _put("rad_rr", rad["rmax_recip"]) if rad["per_edge_type"] else None
            ),
            "rmax_recip_scalar": (
                None if rad["per_edge_type"] else float(rad["rmax_recip"])
            ),
        }
    else:
        rad_meta = {
            "kind": "normalized_bessel",
            "num_basis": int(rad["num_basis"]),
            "r_max": float(rad["r_max"]),
            "prefactor": float(rad["prefactor"]),
            "bessel_weights_key": _put("rad_bw", rad["bessel_weights"]),
            "mean_shift": bool(rad["mean_shift"]),
            "mean_key": (
                _put("rad_mean", rad["mean"]) if rad.get("mean") is not None else None
            ),
            "inv_std_key": _put("rad_inv_std", rad["inv_std"]),
        }

    layers_meta = []
    for li, lyr in enumerate(weights["layers"]):
        tp = lyr["tp"]
        tp_m = {
            "mode": tp["mode"],
            "is_diag": bool(tp["is_diag"]),
            "dim_in1": int(tp["dim_in1"]),
            "dim_in2": int(tp["dim_in2"]),
            "dim_out": int(tp["dim_out"]),
            "mul": int(tp["mul"]),
            "w3j_key": _put(f"l{li}_tp_w3j", tp["w3j"]),
        }
        lin = lyr["linear"]
        if lin is None:
            lin_m = None
        else:
            lin_m = {
                "mul_in": int(lin["mul_in"]),
                "mul_out": int(lin["mul_out"]),
                "dim_in": int(lin["dim_in"]),
                "dim_out": int(lin["dim_out"]),
                "groups": [
                    {
                        "empty": bool(g["empty"]),
                        "d": int(g["d"]),
                        "in_start": int(g["in_start"]),
                        "in_end": int(g["in_end"]),
                        "n": int(g["n"]),
                        "weight_key": (
                            None
                            if g["empty"]
                            else _put(f"l{li}_lin_g{gi}_w", g["weight"])
                        ),
                    }
                    for gi, g in enumerate(lin["groups"])
                ],
            }
        layers_meta.append(
            {
                "latent": _pack_mlp(f"l{li}_lat", lyr["latent"]),
                "env_embed_mlp": _pack_mlp(f"l{li}_env", lyr["env_embed_mlp"]),
                "tp": tp_m,
                "linear": lin_m,
                "n_scalar_outs": int(lyr["n_scalar_outs"]),
            }
        )

    sc = weights["scaling"]
    meta = {
        "schema_version": _ALLEGRO_CKPT_SCHEMA_VERSION,
        "species": list(weights["species"]),
        "rcut": float(weights["rcut"]),
        "radial": rad_meta,
        "type_embeddings_key": _put("type_embeddings", weights["type_embeddings"]),
        "basis_mlp": _pack_mlp("basis_mlp", weights["basis_mlp"]),
        "sh_ls": [int(lv) for lv in weights["sh_ls"]],
        "sh_lmax": int(weights["sh_lmax"]),
        "sh_normalize": bool(weights["sh_normalize"]),
        "sh_normalization": str(weights["sh_normalization"]),
        "num_tensor_features": int(weights["num_tensor_features"]),
        "latent_resnet": bool(weights["latent_resnet"]),
        "self_edge_tensor_product": bool(weights["self_edge_tensor_product"]),
        "resnet_coeff_old": [float(v) for v in weights["resnet_coeff_old"]],
        "resnet_coeff_new": [float(v) for v in weights["resnet_coeff_new"]],
        "edge_weighter": _pack_weighter("edge_w", weights["edge_weighter"]),
        "env_weighter": _pack_weighter("env_w", weights["env_weighter"]),
        "layers": layers_meta,
        "final_latent": _pack_mlp("final_lat", weights["final_latent"]),
        "edge_eng_mlp": _pack_mlp("edge_eng", weights["edge_eng_mlp"]),
        "edge_eng_factor": float(weights["edge_eng_factor"]),
        "scaling": {
            "per_species_scale_key": _put("per_species_scale", sc["per_species_scale"]),
            "per_species_shift_key": _put("per_species_shift", sc["per_species_shift"]),
            "reduce_constant": float(sc["reduce_constant"]),
            "global_scale": float(sc["global_scale"]),
            "global_shift_total": float(sc["global_shift_total"]),
            "global_shift_atom": float(sc["global_shift_atom"]),
        },
        "training_level": str(
            weights.get("training_level", "Allegro (extracted .npz)")
        ),
    }
    arrays[_ALLEGRO_CKPT_SCHEMA_KEY] = np.array(
        json.dumps(meta, sort_keys=True), dtype=np.str_
    )
    np.savez(out_path, **arrays)
    return out_path


def load_allegro_checkpoint_npz(path: str | Path) -> dict[str, typing.Any]:
    """Load an extracted real Allegro checkpoint ``.npz`` with zero PyTorch dependency."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Allegro checkpoint archive not found: '{in_path}'")

    with np.load(in_path, allow_pickle=False) as raw:
        if _ALLEGRO_CKPT_SCHEMA_KEY not in raw.files:
            raise ValueError(
                f"Archive '{in_path}' is missing '{_ALLEGRO_CKPT_SCHEMA_KEY}'."
            )
        meta = json.loads(str(raw[_ALLEGRO_CKPT_SCHEMA_KEY].item()))
        if meta.get("schema_version") != _ALLEGRO_CKPT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported Allegro checkpoint schema_version {meta.get('schema_version')!r}"
            )

        def _unpack_mlp(
            mlp_m: list[dict[str, typing.Any]],
        ) -> list[dict[str, typing.Any]]:
            return [
                {
                    "weight": np.array(raw[lyr["weight_key"]]),
                    "bias": (
                        np.array(raw[lyr["bias_key"]])
                        if lyr["bias_key"] is not None
                        else None
                    ),
                    "act": lyr["act"],
                    "cst": float(lyr["cst"]),
                }
                for lyr in mlp_m
            ]

        def _unpack_weighter(wm: dict[str, typing.Any]) -> dict[str, typing.Any]:
            return {
                "weight_individual_irreps": bool(wm["weight_individual_irreps"]),
                "multiplicity_out": int(wm["multiplicity_out"]),
                "weight_numel": int(wm["weight_numel"]),
                "alpha": float(wm["alpha"]),
                "n_irreps": int(wm["n_irreps"]),
                "rtoi": (
                    np.array(raw[wm["rtoi_key"]])
                    if wm["rtoi_key"] is not None
                    else None
                ),
            }

        rm = meta["radial"]
        if rm["kind"] == "allegro_bessel":
            rad_cfg: dict[str, typing.Any] = {
                "kind": "allegro_bessel",
                "per_edge_type": bool(rm["per_edge_type"]),
                "num_basis": int(rm["num_basis"]),
                "cutoff_p": float(rm["cutoff_p"]),
                "bessel_weights": np.array(raw[rm["bessel_weights_key"]]),
                "rmax_recip": (
                    np.array(raw[rm["rmax_recip_key"]])
                    if rm["per_edge_type"]
                    else float(rm["rmax_recip_scalar"])
                ),
            }
        else:
            rad_cfg = {
                "kind": "normalized_bessel",
                "num_basis": int(rm["num_basis"]),
                "r_max": float(rm["r_max"]),
                "prefactor": float(rm["prefactor"]),
                "bessel_weights": np.array(raw[rm["bessel_weights_key"]]),
                "mean_shift": bool(rm["mean_shift"]),
                "mean": (
                    np.array(raw[rm["mean_key"]])
                    if rm["mean_key"] is not None
                    else None
                ),
                "inv_std": np.array(raw[rm["inv_std_key"]]),
            }

        layers = []
        for lyr in meta["layers"]:
            tp_m = lyr["tp"]
            lin_m = lyr["linear"]
            lin_obj = (
                None
                if lin_m is None
                else {
                    "mul_in": int(lin_m["mul_in"]),
                    "mul_out": int(lin_m["mul_out"]),
                    "dim_in": int(lin_m["dim_in"]),
                    "dim_out": int(lin_m["dim_out"]),
                    "groups": [
                        {
                            "empty": bool(g["empty"]),
                            "d": int(g["d"]),
                            "in_start": int(g["in_start"]),
                            "in_end": int(g["in_end"]),
                            "n": int(g["n"]),
                            "weight": (
                                np.zeros((0, int(lin_m["mul_out"])), dtype=np.float64)
                                if g["empty"]
                                else np.array(raw[g["weight_key"]])
                            ),
                        }
                        for g in lin_m["groups"]
                    ],
                }
            )
            layers.append(
                {
                    "latent": _unpack_mlp(lyr["latent"]),
                    "env_embed_mlp": _unpack_mlp(lyr["env_embed_mlp"]),
                    "tp": {
                        "mode": tp_m["mode"],
                        "is_diag": bool(tp_m["is_diag"]),
                        "dim_in1": int(tp_m["dim_in1"]),
                        "dim_in2": int(tp_m["dim_in2"]),
                        "dim_out": int(tp_m["dim_out"]),
                        "mul": int(tp_m["mul"]),
                        "w3j": np.array(raw[tp_m["w3j_key"]]),
                    },
                    "linear": lin_obj,
                    "n_scalar_outs": int(lyr["n_scalar_outs"]),
                }
            )

        sc = meta["scaling"]
        return {
            "species": tuple(str(s) for s in meta["species"]),
            "rcut": float(meta["rcut"]),
            "radial": rad_cfg,
            "type_embeddings": np.array(raw[meta["type_embeddings_key"]]),
            "basis_mlp": _unpack_mlp(meta["basis_mlp"]),
            "sh_ls": [int(lv) for lv in meta["sh_ls"]],
            "sh_lmax": int(meta["sh_lmax"]),
            "sh_normalize": bool(meta["sh_normalize"]),
            "sh_normalization": str(meta["sh_normalization"]),
            "num_tensor_features": int(meta["num_tensor_features"]),
            "latent_resnet": bool(meta["latent_resnet"]),
            "self_edge_tensor_product": bool(meta["self_edge_tensor_product"]),
            "resnet_coeff_old": [float(v) for v in meta["resnet_coeff_old"]],
            "resnet_coeff_new": [float(v) for v in meta["resnet_coeff_new"]],
            "edge_weighter": _unpack_weighter(meta["edge_weighter"]),
            "env_weighter": _unpack_weighter(meta["env_weighter"]),
            "layers": layers,
            "final_latent": _unpack_mlp(meta["final_latent"]),
            "edge_eng_mlp": _unpack_mlp(meta["edge_eng_mlp"]),
            "edge_eng_factor": float(meta["edge_eng_factor"]),
            "scaling": {
                "per_species_scale": np.array(raw[sc["per_species_scale_key"]]),
                "per_species_shift": np.array(raw[sc["per_species_shift_key"]]),
                "reduce_constant": float(sc["reduce_constant"]),
                "global_scale": float(sc["global_scale"]),
                "global_shift_total": float(sc["global_shift_total"]),
                "global_shift_atom": float(sc["global_shift_atom"]),
            },
            "training_level": str(
                meta.get("training_level", "Allegro (extracted .npz)")
            ),
        }


# ---------------------------------------------------------------------------
# Pure Array-API tracing of real Allegro weights (strictly local: include_src_idx=False)
# ---------------------------------------------------------------------------


def _eval_scalar_mlp_ir(
    tr: typing.Any,
    x: typing.Any,
    layers: list[dict[str, typing.Any]],
    *,
    edge_dtype: str,
    np_dt: typing.Any,
) -> typing.Any:
    h = x
    for lyr in layers:
        h = tr.matmul(
            h, tr.asarray(np.asarray(lyr["weight"], dtype=np_dt), dtype=edge_dtype)
        )
        if lyr.get("bias") is not None:
            h = (
                h
                + tr.asarray(np.asarray(lyr["bias"], dtype=np_dt), dtype=edge_dtype)[
                    None, :
                ]
            )
        h = apply_activation(tr, h, lyr["act"], float(lyr.get("cst", 1.0)))
    return h


def _eval_weighted_channels_ir(
    tr: typing.Any,
    edge_attr: typing.Any,
    weights_slice: typing.Any,
    wm: dict[str, typing.Any],
    *,
    n_edges: int,
    sh_dim: int,
    edge_dtype: str,
    np_dt: typing.Any,
) -> typing.Any:
    mul = int(wm["multiplicity_out"])
    if wm["weight_individual_irreps"]:
        n_irr = int(wm["n_irreps"])
        rtoi = tr.asarray(np.asarray(wm["rtoi"], dtype=np_dt), dtype=edge_dtype)
        w_exp = tr.reshape(
            tr.matmul(tr.reshape(weights_slice, (n_edges * mul, n_irr)), rtoi),
            (n_edges, mul, sh_dim),
        )
        return tr.reshape(edge_attr, (n_edges, 1, sh_dim)) * w_exp
    alpha = float(wm["alpha"])
    ea_scaled = edge_attr * alpha if alpha != 1.0 else edge_attr
    return tr.reshape(weights_slice, (n_edges, mul, 1)) * tr.reshape(
        ea_scaled, (n_edges, 1, sh_dim)
    )


def _eval_allegro_tp_ir(
    tr: typing.Any,
    x1: typing.Any,
    x2: typing.Any,
    tp: dict[str, typing.Any],
    *,
    n_edges: int,
    edge_dtype: str,
    np_dt: typing.Any,
) -> typing.Any:
    mode = tp["mode"]
    is_diag = bool(tp["is_diag"])
    d1 = int(tp["dim_in1"])
    d2 = int(tp["dim_in2"])
    do = int(tp["dim_out"])
    mul = int(tp["mul"])
    w3j = np.asarray(tp["w3j"], dtype=np.float64)

    if mode == "uuu_unweighted":
        if is_diag:
            # (E*mul, d1) @ (d1, do) -> (E, mul, do)
            prod = tr.reshape(x1 * x2, (n_edges * mul, d1))
            w_mat = tr.asarray(
                np.ascontiguousarray(w3j.T.astype(np_dt)), dtype=edge_dtype
            )
            return tr.reshape(tr.matmul(prod, w_mat), (n_edges, mul, do))
        # General: outer(x1, x2) -> (E*mul, d1*d2) @ (d1*d2, do) -> (E, mul, do)
        outer = tr.reshape(
            tr.reshape(x1, (n_edges * mul, d1, 1))
            * tr.reshape(x2, (n_edges * mul, 1, d2)),
            (n_edges * mul, d1 * d2),
        )
        w_mat = tr.asarray(
            np.ascontiguousarray(
                np.transpose(w3j, (1, 2, 0)).reshape(d1 * d2, do).astype(np_dt)
            ),
            dtype=edge_dtype,
        )
        return tr.reshape(tr.matmul(outer, w_mat), (n_edges, mul, do))

    if mode == "uuu_weighted":
        # w3j has shape (mul, do, d1) or (mul, do, d1, d2) -> batched per channel u!
        if is_diag:
            # x_prod: (mul, E, d1) @ (mul, d1, do) -> (mul, E, do) -> (E, mul, do)
            prod = tr.permute_dims(x1 * x2, (1, 0, 2))
            w_b = tr.asarray(
                np.ascontiguousarray(np.transpose(w3j, (0, 2, 1)).astype(np_dt)),
                dtype=edge_dtype,
            )
            return tr.permute_dims(tr.matmul(prod, w_b), (1, 0, 2))
        outer = tr.permute_dims(
            tr.reshape(
                tr.reshape(x1, (n_edges, mul, d1, 1))
                * tr.reshape(x2, (n_edges, mul, 1, d2)),
                (n_edges, mul, d1 * d2),
            ),
            (1, 0, 2),
        )  # (mul, E, d1*d2)
        w_b = tr.asarray(
            np.ascontiguousarray(
                np.transpose(w3j, (0, 2, 3, 1)).reshape(mul, d1 * d2, do).astype(np_dt)
            ),
            dtype=edge_dtype,
        )
        return tr.permute_dims(tr.matmul(outer, w_b), (1, 0, 2))

    # uvv_weighted: contract u axis with x1 first -> (E, mul_v, do, d2) then contract d2 with x2
    if is_diag:
        # w3j: (mul_u, mul_v, do, d1) -> per-i: (E, mul_u) @ (mul_u, mul_v*do)
        # x1: (E, mul_u, d1), x2: (E, mul_v, d1)
        x1_i = tr.permute_dims(x1, (2, 0, 1))  # (d1, E, mul_u)
        w_i = tr.asarray(
            np.ascontiguousarray(
                np.transpose(w3j, (3, 0, 1, 2)).reshape(d1, mul, mul * do).astype(np_dt)
            ),
            dtype=edge_dtype,
        )
        t = tr.reshape(tr.matmul(x1_i, w_i), (d1, n_edges, mul, do))
        x2_i = tr.reshape(tr.permute_dims(x2, (2, 0, 1)), (d1, n_edges, mul, 1))
        return tr.sum(t * x2_i, axis=0)  # (E, mul, do)

    # Non-diagonal uvv_weighted: (E, mul_u * d1) @ (mul_u * d1, mul_v * do * d2)
    x1_flat = tr.reshape(x1, (n_edges, mul * d1))
    w_m = tr.asarray(
        np.ascontiguousarray(
            np.transpose(w3j, (0, 3, 1, 2, 4))
            .reshape(mul * d1, mul * do * d2)
            .astype(np_dt)
        ),
        dtype=edge_dtype,
    )
    t = tr.reshape(tr.matmul(x1_flat, w_m), (n_edges * mul, do, d2))
    x2_col = tr.reshape(x2, (n_edges * mul, d2, 1))
    return tr.reshape(tr.matmul(t, x2_col), (n_edges, mul, do))


def _eval_allegro_linear_ir(
    tr: typing.Any,
    features: typing.Any,
    lin: dict[str, typing.Any] | None,
    *,
    n_edges: int,
    edge_dtype: str,
    np_dt: typing.Any,
) -> typing.Any:
    if lin is None:
        return features
    mul_in = int(lin["mul_in"])
    mul_out = int(lin["mul_out"])
    parts = []
    for g in lin["groups"]:
        d = int(g["d"])
        if g["empty"]:
            parts.append(tr.zeros((n_edges, mul_out, d), dtype=edge_dtype))
        else:
            n_rep = int(g["n"])
            sl = tr.reshape(
                features[:, :, int(g["in_start"]) : int(g["in_end"])],
                (n_edges, mul_in, n_rep, d),
            )
            sl_2d = tr.reshape(
                tr.permute_dims(sl, (0, 3, 1, 2)), (n_edges * d, mul_in * n_rep)
            )
            w_mat = tr.asarray(np.asarray(g["weight"], dtype=np_dt), dtype=edge_dtype)
            out_g = tr.permute_dims(
                tr.reshape(tr.matmul(sl_2d, w_mat), (n_edges, d, mul_out)),
                (0, 2, 1),
            )
            parts.append(out_g)
    return parts[0] if len(parts) == 1 else tr.concat(parts, axis=-1)


def trace_allegro_checkpoint(
    w: dict[str, typing.Any],
    *,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace pure-NumPy real Allegro weights into strictly-local ``(N, E)`` TensorIR."""
    r_max = float(w["rcut"])
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    rad = w["radial"]
    sh_ls = [int(lv) for lv in w["sh_ls"]]
    sh_lmax = int(w["sh_lmax"])
    sh_dim = sum(2 * lv + 1 for lv in sh_ls)
    sh_normalize = bool(w["sh_normalize"])
    sh_normalization = str(w["sh_normalization"])
    mul = int(w["num_tensor_features"])
    latent_resnet = bool(w["latent_resnet"])
    self_edge_tp = bool(w["self_edge_tensor_product"])
    coeff_old = [float(v) for v in w["resnet_coeff_old"]]
    coeff_new = [float(v) for v in w["resnet_coeff_new"]]
    edge_eng_factor = float(w["edge_eng_factor"])

    def _allegro_ckpt_energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr: typing.Any = g.tracer
        n_a, n_e = g.n_atoms, g.n_edges

        vec = g.edge_vec
        r2_col = tr.sum(vec * vec, axis=-1, keepdims=True)
        r_col = tr.sqrt(tr.maximum(r2_col, 1e-24))

        # 1. Radial basis
        if rad["kind"] == "allegro_bessel":
            if rad["per_edge_type"]:
                pidx = [(0, g.dst_type_e), (1, g.src_type_e)]
                rr_e = tr.reshape(
                    tr.indexed_select(
                        tr.asarray(
                            np.asarray(rad["rmax_recip"], dtype=np_dt),
                            dtype=edge_dtype,
                        ),
                        pidx,
                    ),
                    (n_e, 1),
                )
                bw_e = tr.indexed_select(
                    tr.asarray(
                        np.asarray(rad["bessel_weights"], dtype=np_dt),
                        dtype=edge_dtype,
                    ),
                    pidx,
                )
            else:
                rr_e = float(rad["rmax_recip"])
                bw_e = tr.asarray(
                    np.asarray(rad["bessel_weights"], dtype=np_dt).reshape(1, -1),
                    dtype=edge_dtype,
                )
            x_rad = r_col * rr_e
            bessel = tr.sin(r_col * bw_e) / (math.pi * x_rad)
            cut = poly_cutoff(tr, x_rad, float(rad["cutoff_p"]))
            edge_emb = bessel * cut
        else:
            # NormalizedBasis(BesselBasis)
            inv_r = tr.divide(1.0, r_col)
            bk = (
                (
                    np.asarray(rad["bessel_weights"], dtype=np.float64)
                    / float(rad["r_max"])
                )
                .reshape(1, -1)
                .astype(np_dt)
            )
            bessel = (
                float(rad["prefactor"])
                * tr.sin(r_col * tr.asarray(bk, dtype=edge_dtype))
                * inv_r
            )
            if rad["mean_shift"] and rad.get("mean") is not None:
                bessel = bessel - tr.asarray(
                    np.asarray(rad["mean"], dtype=np_dt).reshape(1, -1),
                    dtype=edge_dtype,
                )
            edge_emb = bessel * tr.asarray(
                np.asarray(rad["inv_std"], dtype=np_dt).reshape(1, -1),
                dtype=edge_dtype,
            )

        # 2. ProductTypeEmbedding
        te_arr = np.asarray(w["type_embeddings"], dtype=np_dt)
        center_emb = tr.take(
            tr.asarray(te_arr[0], dtype=edge_dtype), g.dst_type_e, axis=0
        )
        neigh_emb = tr.take(
            tr.asarray(te_arr[1], dtype=edge_dtype), g.src_type_e, axis=0
        )
        type_emb = tr.concat([center_emb, neigh_emb], axis=-1)
        basis_proj = _eval_scalar_mlp_ir(
            tr, edge_emb, w["basis_mlp"], edge_dtype=edge_dtype, np_dt=np_dt
        )
        edge_invariants = type_emb * basis_proj

        # 3. Spherical harmonics edge attrs (concatenated in irreps_edge_sh order)
        sh_map = e3nn_spherical_harmonics(
            tr,
            vec,
            sh_lmax,
            normalize=sh_normalize,
            normalization=sh_normalization,
            edge_dtype=edge_dtype,
        )
        edge_attr = (
            sh_map[sh_ls[0]]
            if len(sh_ls) == 1
            else tr.concat([sh_map[lv] for lv in sh_ls], axis=-1)
        )

        # 4. Allegro_Module strictly-local iterated tensor-product loop
        latent_inputs = [edge_invariants]
        prev_latents_for_next: list[typing.Any] = []
        latents: typing.Any = None
        features: typing.Any = edge_attr
        ew_edge = w["edge_weighter"]
        ew_env = w["env_weighter"]

        for li, lyr in enumerate(w["layers"]):
            lat_in = (
                latent_inputs[0]
                if len(latent_inputs) == 1
                else tr.concat(latent_inputs, axis=-1)
            )
            new_latents = _eval_scalar_mlp_ir(
                tr, lat_in, lyr["latent"], edge_dtype=edge_dtype, np_dt=np_dt
            )
            if latent_resnet and li > 0:
                latents = coeff_old[li] * latents + coeff_new[li] * new_latents
                prev_latents_for_next = [latents]
            else:
                latents = new_latents
                prev_latents_for_next.append(latents)

            weights_e = _eval_scalar_mlp_ir(
                tr, latents, lyr["env_embed_mlp"], edge_dtype=edge_dtype, np_dt=np_dt
            )
            w_off = 0
            if li == 0:
                w_edge_n = int(ew_edge["weight_numel"])
                features = _eval_weighted_channels_ir(
                    tr,
                    edge_attr,
                    weights_e[:, w_off : w_off + w_edge_n],
                    ew_edge,
                    n_edges=n_e,
                    sh_dim=sh_dim,
                    edge_dtype=edge_dtype,
                    np_dt=np_dt,
                )
                w_off += w_edge_n

            w_env_n = int(ew_env["weight_numel"])
            env_w_edges = _eval_weighted_channels_ir(
                tr,
                edge_attr,
                weights_e[:, w_off : w_off + w_env_n],
                ew_env,
                n_edges=n_e,
                sh_dim=sh_dim,
                edge_dtype=edge_dtype,
                np_dt=np_dt,
            )

            # Strictly local center-atom environment sum (zero src_idx usage!)
            local_env_node = tr.scatter_add(
                tr.zeros((n_a, mul, sh_dim), dtype=edge_dtype),
                g.dst_idx,
                env_w_edges,
                axis=0,
            )
            local_env_per_edge = tr.take(local_env_node, g.dst_idx, axis=0)
            if not self_edge_tp:
                local_env_per_edge = local_env_per_edge - env_w_edges

            features = _eval_allegro_tp_ir(
                tr,
                features,
                local_env_per_edge,
                lyr["tp"],
                n_edges=n_e,
                edge_dtype=edge_dtype,
                np_dt=np_dt,
            )

            n_sc = int(lyr["n_scalar_outs"])
            scalars = tr.reshape(features[:, :, :n_sc], (n_e, mul * n_sc))

            features = _eval_allegro_linear_ir(
                tr,
                features,
                lyr["linear"],
                n_edges=n_e,
                edge_dtype=edge_dtype,
                np_dt=np_dt,
            )
            latent_inputs = prev_latents_for_next + [scalars]

        # Final latent layer
        final_li = len(w["layers"])
        final_in = (
            latent_inputs[0]
            if len(latent_inputs) == 1
            else tr.concat(latent_inputs, axis=-1)
        )
        new_latents = _eval_scalar_mlp_ir(
            tr, final_in, w["final_latent"], edge_dtype=edge_dtype, np_dt=np_dt
        )
        if latent_resnet:
            latents = coeff_old[final_li] * latents + coeff_new[final_li] * new_latents
        else:
            latents = new_latents

        # 5. Edgewise energy readout + scatter to center atoms + rescaling
        e_edge = tr.reshape(
            _eval_scalar_mlp_ir(
                tr, latents, w["edge_eng_mlp"], edge_dtype=edge_dtype, np_dt=np_dt
            ),
            (n_e,),
        )
        if edge_eng_factor != 1.0:
            e_edge = e_edge * edge_eng_factor
        e_raw = tr.scatter_add(
            tr.zeros((n_a,), dtype=edge_dtype), g.dst_idx, e_edge, axis=0
        )
        return apply_energy_scaling(
            tr, e_raw, g.dst_type, w["scaling"], edge_dtype=edge_dtype
        )

    return trace_edge_mlip(
        _allegro_ckpt_energy_fn,
        rcut=r_max,
        species=w["species"],
        architecture="allegro",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
        training_level=str(w.get("training_level", "Allegro")),
    )


def _is_torch_module(obj: typing.Any) -> bool:
    return hasattr(obj, "state_dict") and hasattr(obj, "named_modules")


def _is_extracted_allegro_ckpt_npz(path: Path) -> bool:
    if not path.is_file() or path.suffix.lower() != ".npz":
        return False
    try:
        with np.load(path, allow_pickle=False) as raw:
            return _ALLEGRO_CKPT_SCHEMA_KEY in raw.files
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return False


def _trace_lightweight_allegro_params(
    params: AllegroParams,
    *,
    species: typing.Sequence[str] | None,
    used_random: bool,
    edge_dtype: str,
    trace_n_atoms: int,
    trace_n_edges: int,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    sp = tuple(species) if species is not None else params.species
    rcut = float(params.rcut)
    c_dim = params.channels
    n_rbf = params.n_rbf
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    centers = np.linspace(0.4, rcut, n_rbf, dtype=np_dt)
    gamma = np_dt(1.0 / ((rcut / n_rbf) ** 2))

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        dt = edge_dtype
        pidx = [(0, g.dst_type_e), (1, g.src_type_e)]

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
        y1 = _stack_channels(tr, sh[1])  # (E, 3)
        y2 = _stack_channels(tr, sh[2])  # (E, 5)

        p_emb = tr.indexed_select(
            tr.asarray(params.pair_emb.astype(np_dt), dtype=dt), pidx
        )
        x_lat = (
            _silu(tr, tr.matmul(rbf, tr.asarray(params.rad_w.astype(np_dt), dtype=dt)))
            * p_emb
        ) * env[:, None]
        v1 = y1[:, :, None] * x_lat[:, None, :]
        v2 = y2[:, :, None] * x_lat[:, None, :]

        for lyr in params.layers:
            ew = (
                tr.matmul(x_lat, tr.asarray(lyr.env_w.astype(np_dt), dtype=dt))
                * env[:, None]
            )
            ew1 = ew[:, 0:c_dim]
            ew2 = ew[:, c_dim : 2 * c_dim]

            env1_node = tr.scatter_add(
                tr.zeros((g.n_atoms, 3, c_dim), dtype=dt),
                g.dst_idx,
                y1[:, :, None] * ew1[:, None, :],
                axis=0,
            )
            env2_node = tr.scatter_add(
                tr.zeros((g.n_atoms, 5, c_dim), dtype=dt),
                g.dst_idx,
                y2[:, :, None] * ew2[:, None, :],
                axis=0,
            )
            e1_i = tr.matmul(
                tr.take(env1_node, g.dst_idx, axis=0),
                tr.asarray(lyr.tp_lin1.astype(np_dt), dtype=dt),
            )
            e2_i = tr.matmul(
                tr.take(env2_node, g.dst_idx, axis=0),
                tr.asarray(lyr.tp_lin2.astype(np_dt), dtype=dt),
            )

            inv1 = tr.sum(v1 * e1_i, axis=1)
            inv2 = tr.sum(v2 * e2_i, axis=1)
            cross_x = v1[:, 1, :] * e1_i[:, 2, :] - v1[:, 2, :] * e1_i[:, 1, :]
            cross_y = v1[:, 2, :] * e1_i[:, 0, :] - v1[:, 0, :] * e1_i[:, 2, :]
            cross_z = v1[:, 0, :] * e1_i[:, 1, :] - v1[:, 1, :] * e1_i[:, 0, :]
            v1_cross = tr.stack([cross_x, cross_y, cross_z], axis=1)

            cat_s = tr.concat([x_lat, inv1, inv2], axis=-1)
            dx = _silu(
                tr,
                tr.matmul(cat_s, tr.asarray(lyr.latent_w0.astype(np_dt), dtype=dt))
                + tr.asarray(lyr.latent_b0.astype(np_dt), dtype=dt),
            )
            dx = _silu(
                tr,
                tr.matmul(dx, tr.asarray(lyr.latent_w1.astype(np_dt), dtype=dt))
                + tr.asarray(lyr.latent_b1.astype(np_dt), dtype=dt),
            )
            x_lat = x_lat + dx * env[:, None]

            gates = (
                tr.matmul(x_lat, tr.asarray(lyr.v_gate.astype(np_dt), dtype=dt))
                * env[:, None]
            )
            g1 = gates[:, 0:c_dim]
            g2 = gates[:, c_dim : 2 * c_dim]
            v1 = (
                v1 * (1.0 + 0.25 * g1[:, None, :])
                + 0.25 * v1_cross
                + y1[:, :, None] * (0.25 * g1)[:, None, :]
            )
            v2 = (
                v2 * (1.0 + 0.25 * g2[:, None, :])
                + y2[:, :, None] * (0.25 * g2)[:, None, :]
            )

        e_h = _silu(
            tr,
            tr.matmul(x_lat, tr.asarray(params.out_w0.astype(np_dt), dtype=dt))
            + tr.asarray(params.out_b0.astype(np_dt), dtype=dt),
        )
        e_edge = (
            tr.reshape(
                tr.matmul(e_h, tr.asarray(params.out_w1.astype(np_dt), dtype=dt))
                + tr.asarray(params.out_b1.astype(np_dt), dtype=dt),
                (g.n_edges,),
            )
            * env
        )
        atom_e = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, e_edge, axis=0
        )
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="allegro",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
        training_level=(
            "Allegro [UNTRAINED RANDOM WEIGHTS]"
            if used_random
            else "Allegro (user params)"
        ),
    )


def load_and_trace_allegro(
    source: str | Path | AllegroParams | typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    config: str | Path | dict[str, typing.Any] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    allow_random_weights: bool = False,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Load and trace a real Allegro checkpoint or ``AllegroParams`` into ``(N, E)`` TensorIR.

    Real checkpoints (``.pth`` / ``.nequip.pth`` / ``.ckpt``, live PyTorch ``allegro``
    models, or extracted ``.npz`` checkpoint archives) never use random weights and
    preserve Allegro's strictly-local ``include_src_idx=False`` graph contract.
    Architecture presets (``"allegro-l1"``, ``"allegro-l2"``) still require explicit
    ``allow_random_weights=True``.
    """
    # 1. Live PyTorch Allegro module -> extract real weights and trace.
    if _is_torch_module(source):
        weights = extract_allegro_checkpoint(
            source, species=species, config=config, dtype="float64"
        )
        return trace_allegro_checkpoint(
            weights,
            edge_dtype=edge_dtype,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )

    # 2. Pre-extracted real Allegro checkpoint `.npz` (zero PyTorch dependency) or
    #    real PyTorch `.pth` / `.nequip.pth` / `.pt` / `.ckpt` file on disk.
    if isinstance(source, (str, Path)):
        cand = Path(str(source).strip())
        if cand.is_file():
            if _is_extracted_allegro_ckpt_npz(cand):
                weights = load_allegro_checkpoint_npz(cand)
                if species is not None and tuple(species) != weights["species"]:
                    w_sp = list(weights["species"])
                    sel = np.array([w_sp.index(s) for s in species], dtype=np.int64)
                    weights = dict(weights)
                    weights["species"] = tuple(species)
                    weights["type_embeddings"] = np.ascontiguousarray(
                        weights["type_embeddings"][:, sel, :]
                    )
                    if (
                        weights["radial"]["kind"] == "allegro_bessel"
                        and weights["radial"]["per_edge_type"]
                    ):
                        weights["radial"] = {
                            **weights["radial"],
                            "bessel_weights": np.ascontiguousarray(
                                weights["radial"]["bessel_weights"][np.ix_(sel, sel)]
                            ),
                            "rmax_recip": np.ascontiguousarray(
                                weights["radial"]["rmax_recip"][np.ix_(sel, sel)]
                            ),
                        }
                    weights["scaling"] = {
                        **weights["scaling"],
                        "per_species_scale": np.ascontiguousarray(
                            weights["scaling"]["per_species_scale"][sel]
                        ),
                        "per_species_shift": np.ascontiguousarray(
                            weights["scaling"]["per_species_shift"][sel]
                        ),
                    }
                return trace_allegro_checkpoint(
                    weights,
                    edge_dtype=edge_dtype,
                    trace_n_atoms=trace_n_atoms,
                    trace_n_edges=trace_n_edges,
                )
            if cand.suffix.lower() in _TORCH_CKPT_SUFFIXES:
                weights = extract_allegro_checkpoint(
                    cand, species=species, config=config, dtype="float64"
                )
                return trace_allegro_checkpoint(
                    weights,
                    edge_dtype=edge_dtype,
                    trace_n_atoms=trace_n_atoms,
                    trace_n_edges=trace_n_edges,
                )

    # 3. Lightweight AllegroParams / .npz / strict-safety preset fallback.
    params, used_random = resolve_architecture_mlip_params(
        source,
        frontend="allegro",
        params_cls=AllegroParams,
        block_cls=AllegroLayerParams,
        valid_presets=ALLEGRO_PRESETS.keys(),
        preset_factory=lambda name: make_allegro_preset(
            name, species=species or ("Si", "O")
        ),
        allow_random_weights=allow_random_weights,
    )
    return _trace_lightweight_allegro_params(
        params,
        species=species,
        used_random=used_random,
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )
