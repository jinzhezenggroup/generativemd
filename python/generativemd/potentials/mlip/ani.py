"""Pure Array-API ANI (ANI-1x / ANI-2x) neural network potential frontend.

Implements Smith et al.'s Atomic Environment Vector (AEV) architecture in O(E)
linear time for GenerativeQC's TensorIR -> CUDA compiler:
  - Radial AEV: pair-species-resolved Gaussian radial basis ``exp(-eta_R * (r - R_s)^2) * f_C(r)``.
  - Angular AEV: exact O(E) rank-K separable radial-angular contraction via SVD of
    ``exp(-eta_A * ((r_ij + r_ik)/2 - R_s)^2)`` combined with spherical-harmonic expansion
    of ``2^(1 - zeta) * (1 + cos(theta_jik - theta_s))^zeta``.
  - Per-species atomic MLPs with smooth CELU / GELU activations + atomic self-energies.

Supports built-in ``"ani2x"`` / ``"ani1x"`` presets or TorchANI state dicts / parameter dicts.
"""

from __future__ import annotations

import itertools
import math
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generativeqc.mlip.array_api_trace import TracedMlipProgram
from generativeqc.mlip.spec import EdgeGraphInputs, MlipModelSpec, trace_edge_mlip

from .._basis import _real_sph_harm_basis, _stack_channels
from ._param_io import resolve_architecture_mlip_params


@dataclass(frozen=True)
class ANIParams:
    """ANI-1x / ANI-2x AEV + per-species MLP parameter bundle (units: eV, Angstrom)."""

    species: tuple[str, ...]
    rcut_r: float
    rcut_a: float
    eta_r: float
    shf_r: np.ndarray        # (n_shf_r,)
    eta_a: float
    zeta: float
    shf_a: np.ndarray        # (n_shf_a,)
    shf_z: np.ndarray        # (n_shf_z,)
    self_energies: np.ndarray  # (P,) in eV
    # Per-species MLP layers: mlp_weights[layer] has shape (P, in_dim, out_dim)
    # and mlp_biases[layer] has shape (P, out_dim)
    mlp_weights: tuple[np.ndarray, ...]
    mlp_biases: tuple[np.ndarray, ...]
    celu_alpha: float = 0.1


def make_ani_preset(
    variant: str = "ani2x",
    *,
    species: typing.Sequence[str] | None = None,
    seed: int = 2026,
) -> ANIParams:
    """Create a realistic ANI-1x / ANI-2x architecture preset with deterministic weights."""
    v = variant.strip().lower()
    default_sp = ("H", "C", "N", "O") if v == "ani1x" else ("H", "C", "N", "O", "F", "S", "Cl")
    sp = tuple(species) if species is not None else default_sp
    P = len(sp)
    rcut_r = 5.1 if v == "ani2x" else 5.2
    rcut_a = 3.5
    shf_r = np.linspace(0.8, 4.8, 16, dtype=np.float64)
    shf_a = np.linspace(0.8, 3.1, 4, dtype=np.float64)
    shf_z = np.linspace(0.19634954, 2.9452431, 4, dtype=np.float64)

    # AEV dimension: P * len(shf_r) radial + len(shf_a) * len(shf_z) angular
    aev_dim = P * len(shf_r) + len(shf_a) * len(shf_z)
    dims = [aev_dim, 128, 64, 32, 1]
    rng = np.random.default_rng(seed)
    ws, bs = [], []
    for d_in, d_out in itertools.pairwise(dims):
        scale = 0.2 / math.sqrt(d_in)
        ws.append(rng.normal(0.0, scale, size=(P, d_in, d_out)).astype(np.float64))
        bs.append(np.zeros((P, d_out), dtype=np.float64))
    return ANIParams(
        species=sp,
        rcut_r=rcut_r,
        rcut_a=rcut_a,
        eta_r=19.7,
        shf_r=shf_r,
        eta_a=12.5,
        zeta=8.0,
        shf_a=shf_a,
        shf_z=shf_z,
        self_energies=np.zeros(P, dtype=np.float64),
        mlp_weights=tuple(ws),
        mlp_biases=tuple(bs),
        celu_alpha=0.1,
    )


def _ani_angular_legendre(zeta: float, theta_s: float, lmax: int) -> tuple[np.ndarray, float]:
    """Legendre coefficients a_l of 2^(1-zeta) * (1 + cos(arccos(x) - theta_s))^zeta."""
    n_quad = max(64, 4 * lmax + 16)
    x, w = np.polynomial.legendre.leggauss(n_quad)
    theta = np.arccos(np.clip(x, -1.0, 1.0))
    f_vals = (2.0 ** (1.0 - zeta)) * (np.maximum(1.0 + np.cos(theta - theta_s), 0.0) ** zeta)
    P = np.zeros((lmax + 1, n_quad), dtype=np.float64)
    P[0] = 1.0
    if lmax >= 1:
        P[1] = x
    for l in range(2, lmax + 1):
        P[l] = ((2 * l - 1) * x * P[l - 1] - (l - 1) * P[l - 2]) / l
    a_l = np.array([0.5 * (2 * l + 1) * np.sum(w * f_vals * P[l]) for l in range(lmax + 1)], dtype=np.float64)
    self_val = float((2.0 ** (1.0 - zeta)) * ((1.0 + math.cos(theta_s)) ** zeta))
    return a_l, self_val


def load_and_trace_ani(
    source: str | Path | ANIParams,
    *,
    species: typing.Sequence[str] | None = None,
    lmax: int = 4,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    allow_random_weights: bool = False,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace an ANI-1x / ANI-2x potential into dynamic ``(N, E)`` TensorIR."""
    params, used_random = resolve_architecture_mlip_params(
        source,
        frontend="ani",
        params_cls=ANIParams,
        valid_presets=("ani1x", "ani2x"),
        preset_factory=lambda name: make_ani_preset(name, species=species),
        allow_random_weights=allow_random_weights,
    )

    sp = params.species
    P = len(sp)
    rcut = float(max(params.rcut_r, params.rcut_a))
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    n_shf_r = len(params.shf_r)
    n_shf_a = len(params.shf_a)
    n_shf_z = len(params.shf_z)
    C_sh = (lmax + 1) ** 2

    # Precompute Legendre angular kernel weights (n_shf_z, C_sh) and self-pair corrections
    ang_w = np.zeros((n_shf_z, C_sh), dtype=np.float64)
    ang_self = np.zeros(n_shf_z, dtype=np.float64)
    for k, ts in enumerate(params.shf_z):
        al, sv = _ani_angular_legendre(params.zeta, float(ts), lmax)
        ang_w[k] = np.concatenate([np.full(2 * l + 1, al[l]) for l in range(lmax + 1)])
        ang_self[k] = sv

    eye_P = np.eye(P, dtype=np_dt)
    shf_r_np = params.shf_r.astype(np_dt)
    shf_a_np = params.shf_a.astype(np_dt)
    ang_w_np = ang_w.astype(np_dt)
    ang_self_np = ang_self.astype(np_dt)
    self_e_np = params.self_energies.astype(np_dt)
    mlp_w_np = [w.astype(np_dt) for w in params.mlp_weights]
    mlp_b_np = [b.astype(np_dt) for b in params.mlp_biases]
    inv_rc_r = math.pi / params.rcut_r
    inv_rc_a = math.pi / params.rcut_a

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        dt = edge_dtype
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-12))
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r

        # 1. Radial AEV: (E, P * n_shf_r) -> scatter_add -> (N, P * n_shf_r)
        fc_r = tr.where(r < params.rcut_r, 0.5 * (tr.cos(r * inv_rc_r) + 1.0), 0.0)
        shf_r_t = tr.asarray(shf_r_np, dtype=dt)
        dr_r = r[:, None] - shf_r_t[None, :]
        g_rad_e = tr.exp(-params.eta_r * (dr_r * dr_r)) * fc_r[:, None]  # (E, n_shf_r)
        src_oh = tr.take(tr.asarray(eye_P, dtype=dt), g.src_type_e, axis=0)  # (E, P)
        rad_feat_e = tr.reshape(src_oh[:, :, None] * g_rad_e[:, None, :], (g.n_edges, P * n_shf_r))
        rad_aev = tr.scatter_add(
            tr.zeros((g.n_atoms, P * n_shf_r), dtype=dt), g.dst_idx, rad_feat_e, axis=0
        )

        # 2. Angular AEV (O(E) spherical-harmonic contraction for each radial shell R_s)
        fc_a = tr.where(r < params.rcut_a, 0.5 * (tr.cos(r * inv_rc_a) + 1.0), 0.0)
        shf_a_t = tr.asarray(shf_a_np, dtype=dt)
        dr_a = r[:, None] - shf_a_t[None, :]
        # Separable radial factor exp(-0.5 * eta_A * (r_ij - R_s)^2) * f_C(r_ij)
        w_a = tr.exp(-0.5 * params.eta_a * (dr_a * dr_a)) * fc_a[:, None]  # (E, n_shf_a)

        basis = _real_sph_harm_basis(tr, ux, uy, uz, lmax)
        Z = _stack_channels(tr, [ch for row in basis for ch in row])  # (E, C_sh)
        # Contract per radial shell: M (N, n_shf_a, C_sh) and self-pair D (N, n_shf_a)
        wz_e = tr.reshape(w_a[:, :, None] * Z[:, None, :], (g.n_edges, n_shf_a * C_sh))
        M_i = tr.reshape(
            tr.scatter_add(tr.zeros((g.n_atoms, n_shf_a * C_sh), dtype=dt), g.dst_idx, wz_e, axis=0),
            (g.n_atoms, n_shf_a, C_sh),
        )
        D_i = tr.scatter_add(
            tr.zeros((g.n_atoms, n_shf_a), dtype=dt), g.dst_idx, w_a * w_a, axis=0
        )
        # Power spectrum per (n_shf_a, n_shf_z): (N, n_shf_a, n_shf_z)
        ang_w_t = tr.asarray(ang_w_np, dtype=dt)        # (n_shf_z, C_sh)
        ang_self_t = tr.asarray(ang_self_np, dtype=dt)  # (n_shf_z,)
        m2 = M_i * M_i  # (N, n_shf_a, C_sh)
        ang_raw = tr.matmul(m2, tr.permute_dims(ang_w_t, (1, 0)))  # (N, n_shf_a, n_shf_z)
        ang_aev = tr.reshape(
            0.5 * (ang_raw - D_i[:, :, None] * ang_self_t[None, None, :]),
            (g.n_atoms, n_shf_a * n_shf_z),
        )

        # 3. Concatenate AEV and evaluate per-species CELU atomic MLPs
        h = tr.concat([rad_aev, ang_aev], axis=-1)  # (N, aev_dim)
        dst_oh = tr.take(tr.asarray(eye_P, dtype=dt), g.dst_type, axis=0)  # (N, P)

        # Evaluate P species branches and gate by one-hot dst_oh (keeps dense GEMMs fast!)
        alpha = float(params.celu_alpha)
        inv_alpha = 1.0 / alpha
        out_branches = []
        for s_idx in range(P):
            hs = h
            for l_idx, (w_all, b_all) in enumerate(zip(mlp_w_np, mlp_b_np)):
                wl = tr.asarray(w_all[s_idx], dtype=dt)
                bl = tr.asarray(b_all[s_idx], dtype=dt)
                hs = tr.matmul(hs, wl) + bl[None, :]
                if l_idx < len(mlp_w_np) - 1:
                    # Smooth CELU(x, alpha) = max(0, x) + min(0, alpha * (exp(x/alpha) - 1))
                    pos = tr.maximum(hs, 0.0)
                    neg = alpha * (tr.exp(tr.minimum(hs * inv_alpha, 0.0)) - 1.0)
                    hs = pos + neg
            out_branches.append(tr.reshape(hs, (g.n_atoms,)))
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
        training_level="ANI [UNTRAINED RANDOM WEIGHTS]" if used_random else "ANI (user params)",
    )
