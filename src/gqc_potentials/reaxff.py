"""Pure Array-API Differentiable ReaxFF reactive force field frontend.

Maps ReaxFF bond-order physics cleanly onto GenerativeQC's unified Array-API ->
TensorIR -> CUDA compiler with zero hand-written force derivatives:
  1. Uncorrected sigma bond order ``BO'_{ij}`` + 7th-order C^3 taper.
  2. Symmetric bond-order correction ``BO_{ij} = BO'_{ij} * f_1(Delta'_i, Delta'_j)``.
  3. Bond energy ``E_bond``.
  4. Lone-pair ``E_lp`` and over-/under-coordination ``E_over``, ``E_under``.
  5. O(E) 3-body valence angle energy ``E_val`` via spherical-harmonic contraction.
  6. Shielded tapered Morse van der Waals ``E_vdW``.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generativeqc.mlip.array_api_trace import TracedMlipProgram
from generativeqc.mlip.spec import EdgeGraphInputs, MlipModelSpec, trace_edge_mlip

from .tersoff import _real_sph_harm_basis, _stack_channels


@dataclass(frozen=True)
class ReaxFFParams:
    """Compact multi-species ReaxFF parameter container (units: eV, Angstrom)."""

    species: tuple[str, ...]
    rcut: float
    val: np.ndarray
    val_e: np.ndarray
    p_ovun5: np.ndarray
    p_lp2: np.ndarray
    r_sigma: np.ndarray
    p_bo1: np.ndarray
    p_bo2: np.ndarray
    De_sigma: np.ndarray
    p_be1: np.ndarray
    p_be2: np.ndarray
    p_ovun1: np.ndarray
    D_vdw: np.ndarray
    r_vdw: np.ndarray
    alpha_vdw: np.ndarray
    gamma_w: np.ndarray
    p_val1: np.ndarray
    p_val2: np.ndarray
    theta0_rad: np.ndarray
    p_boc1: float = 50.0
    p_boc2: float = 9.5469
    p_ovun2: float = -3.0
    p_ovun3: float = 50.0
    p_ovun4: float = 0.6991
    p_lp1: float = 16.0
    p_val3: float = 2.0


def make_cho_reaxff_preset() -> ReaxFFParams:
    """Representative C/H/O reactive ReaxFF parameter preset (eV, Angstrom)."""
    sp = ("C", "H", "O")
    P = 3
    r_cov = np.array([0.75, 0.37, 0.66], dtype=np.float64)
    r_sig = r_cov[:, None] + r_cov[None, :]
    De = np.array(
        [
            [3.60, 4.30, 3.85],
            [4.30, 4.52, 4.80],
            [3.85, 4.80, 2.20],
        ],
        dtype=np.float64,
    )
    D_v = np.array([0.0045, 0.0015, 0.0055], dtype=np.float64)
    r_v = np.array([3.85, 2.85, 3.50], dtype=np.float64)
    return ReaxFFParams(
        species=sp,
        rcut=10.0,
        val=np.array([4.0, 1.0, 2.0], dtype=np.float64),
        val_e=np.array([4.0, 1.0, 6.0], dtype=np.float64),
        p_ovun5=np.array([0.35, 0.0, 0.25], dtype=np.float64),
        p_lp2=np.array([0.0, 0.0, 0.45], dtype=np.float64),
        r_sigma=r_sig,
        p_bo1=np.full((P, P), -0.075, dtype=np.float64),
        p_bo2=np.full((P, P), 6.0, dtype=np.float64),
        De_sigma=De,
        p_be1=np.full((P, P), -0.45, dtype=np.float64),
        p_be2=np.full((P, P), 0.65, dtype=np.float64),
        p_ovun1=np.full((P, P), 0.50, dtype=np.float64),
        D_vdw=np.sqrt(D_v[:, None] * D_v[None, :]),
        r_vdw=0.5 * (r_v[:, None] + r_v[None, :]),
        alpha_vdw=np.full((P, P), 10.5, dtype=np.float64),
        gamma_w=np.full((P, P), 2.5, dtype=np.float64),
        p_val1=np.array([0.85, 0.0, 0.70], dtype=np.float64),
        p_val2=np.array([2.5, 1.0, 2.2], dtype=np.float64),
        theta0_rad=np.array([np.deg2rad(109.47), np.pi, np.deg2rad(104.52)], dtype=np.float64),
    )


def _reax_angle_legendre_coeffs(p_val2: float, theta0: float, lmax: int) -> np.ndarray:
    n_quad = max(64, 4 * lmax + 16)
    x, w = np.polynomial.legendre.leggauss(n_quad)
    theta = np.arccos(np.clip(x, -1.0, 1.0))
    h_vals = 1.0 - np.exp(-p_val2 * ((theta - theta0) ** 2))
    P = np.zeros((lmax + 1, n_quad), dtype=np.float64)
    P[0] = 1.0
    if lmax >= 1:
        P[1] = x
    for l in range(2, lmax + 1):
        P[l] = ((2 * l - 1) * x * P[l - 1] - (l - 1) * P[l - 2]) / l
    return np.array(
        [0.5 * (2 * l + 1) * np.sum(w * h_vals * P[l]) for l in range(lmax + 1)],
        dtype=np.float64,
    )


def load_and_trace_reaxff(
    source: str | Path | ReaxFFParams = "cho",
    *,
    species: typing.Sequence[str] | None = None,
    lmax: int = 6,
    edge_dtype: str = "float64",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace differentiable ReaxFF reactive force field into dynamic ``(N, E)`` TensorIR."""
    if isinstance(source, ReaxFFParams):
        p = source
    elif str(source).strip().lower() == "cho":
        p = make_cho_reaxff_preset()
    else:
        raise ValueError(f"Unknown ReaxFF preset '{source}'; pass 'cho' or a ReaxFFParams object")

    sp = tuple(species) if species is not None else p.species
    idx = [p.species.index(s) for s in sp]
    P = len(sp)
    rcut = float(p.rcut)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    def _pair(arr: np.ndarray) -> np.ndarray:
        return arr[np.ix_(idx, idx)].astype(np_dt)

    def _atom(arr: np.ndarray) -> np.ndarray:
        return arr[idx].astype(np_dt)

    val_a = _atom(p.val)
    n_lp_opt_a = (0.5 * (_atom(p.val_e) - _atom(p.val))).astype(np_dt)
    p_ovun5_a = _atom(p.p_ovun5)
    p_lp2_a = _atom(p.p_lp2)
    p_val1_a = _atom(p.p_val1)

    C_sh = (lmax + 1) ** 2
    ang_w_mat = np.zeros((P, C_sh), dtype=np.float64)
    ang_self_a = np.zeros(P, dtype=np.float64)
    for a in range(P):
        sa = idx[a]
        al = _reax_angle_legendre_coeffs(float(p.p_val2[sa]), float(p.theta0_rad[sa]), lmax)
        ang_w_mat[a] = np.concatenate([np.full(2 * l + 1, al[l]) for l in range(lmax + 1)])
        ang_self_a[a] = 1.0 - np.exp(-float(p.p_val2[sa]) * (float(p.theta0_rad[sa]) ** 2))
    ang_w_mat = ang_w_mat.astype(np_dt)
    ang_self_a = ang_self_a.astype(np_dt)

    r_sig_p = _pair(p.r_sigma)
    p_bo1_p = _pair(p.p_bo1)
    p_bo2_p = _pair(p.p_bo2)
    De_p = _pair(p.De_sigma)
    p_be1_p = _pair(p.p_be1)
    p_be2_p = _pair(p.p_be2)
    p_ovun1_p = _pair(p.p_ovun1)
    D_vdw_p = _pair(p.D_vdw)
    r_vdw_p = _pair(p.r_vdw)
    alpha_vdw_p = _pair(p.alpha_vdw)
    gamma_w_p = _pair(p.gamma_w)

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        assert g.src_idx is not None, "ReaxFF requires include_src_idx=True"
        dt = edge_dtype
        pair_axes = [(0, g.dst_type_e), (1, g.src_type_e)]

        t_val = tr.asarray(val_a, dtype=dt)
        t_nlp_opt = tr.asarray(n_lp_opt_a, dtype=dt)
        t_ovun5 = tr.asarray(p_ovun5_a, dtype=dt)
        t_lp2 = tr.asarray(p_lp2_a, dtype=dt)
        t_pval1 = tr.asarray(p_val1_a, dtype=dt)
        t_ang_w = tr.asarray(ang_w_mat, dtype=dt)
        t_ang_self = tr.asarray(ang_self_a, dtype=dt)

        rsig = tr.indexed_select(tr.asarray(r_sig_p, dtype=dt), pair_axes)
        pbo1 = tr.indexed_select(tr.asarray(p_bo1_p, dtype=dt), pair_axes)
        pbo2 = tr.indexed_select(tr.asarray(p_bo2_p, dtype=dt), pair_axes)
        De = tr.indexed_select(tr.asarray(De_p, dtype=dt), pair_axes)
        pbe1 = tr.indexed_select(tr.asarray(p_be1_p, dtype=dt), pair_axes)
        pbe2 = tr.indexed_select(tr.asarray(p_be2_p, dtype=dt), pair_axes)
        ovun1 = tr.indexed_select(tr.asarray(p_ovun1_p, dtype=dt), pair_axes)

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-18))
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r

        # ReaxFF 7th-order C^3 taper on r / rcut
        x_t = tr.clip(r / rcut, 0.0, 1.0)
        x2 = x_t * x_t
        x4 = x2 * x2
        taper = 1.0 + x4 * (-35.0 + x_t * (84.0 + x_t * (-70.0 + 20.0 * x_t)))

        # 1. Uncorrected sigma bond order BO'_{ij} with smooth chemical cutoff [4.5, 5.0] A
        u_bo = tr.clip((r - 4.5) / 0.5, 0.0, 1.0)
        sw_bo = 1.0 - (u_bo ** 3) * (10.0 - 15.0 * u_bo + 6.0 * u_bo * u_bo)
        rr_pow = tr.exp(tr.clip(pbo2 * tr.log(tr.maximum(r / rsig, 1e-12)), -40.0, 20.0))
        bo_p = tr.exp(tr.maximum(pbo1 * rr_pow, -60.0)) * sw_bo

        # 2. Symmetric bond-order correction BO_{ij}
        val_i = tr.take(t_val, g.dst_type, axis=0)
        bo_sum_p = tr.scatter_add(tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, bo_p, axis=0)
        delta_p = bo_sum_p - val_i

        dp_i = tr.take(delta_p, g.dst_idx, axis=0)
        dp_j = tr.take(delta_p, g.src_idx, axis=0)
        # Clamp exponents to keep smooth & overflow-free for stretched geometries
        e1_i = tr.exp(tr.clip(-p.p_boc1 * dp_i, -40.0, 40.0))
        e1_j = tr.exp(tr.clip(-p.p_boc1 * dp_j, -40.0, 40.0))
        f2 = e1_i + e1_j
        # Numerically stable log-mean-exp for f3
        a_i = -p.p_boc2 * dp_i
        a_j = -p.p_boc2 * dp_j
        m_a = tr.maximum(a_i, a_j)
        f3 = (-1.0 / p.p_boc2) * (
            m_a + tr.log(0.5 * (tr.exp(a_i - m_a) + tr.exp(a_j - m_a)))
        )
        val_i_e = tr.take(t_val, g.dst_type_e, axis=0)
        val_j_e = tr.take(t_val, g.src_type_e, axis=0)
        f1_i = 0.5 * (val_i_e + f2) / (val_i_e + f2 + f3 * f3 + 1e-12)
        f1_j = 0.5 * (val_j_e + f2) / (val_j_e + f2 + f3 * f3 + 1e-12)
        bo = bo_p * (0.5 * (f1_i + f1_j))

        # 3. Bond energy E_bond (0.5 factor for full neighbor list)
        bo_safe = tr.maximum(bo, 1e-12)
        bo_pow = tr.exp(pbe2 * tr.log(bo_safe))
        e_bond_e = -0.5 * De * bo * tr.exp(pbe1 * (1.0 - bo_pow))
        e_bond_i = tr.scatter_add(tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, e_bond_e, axis=0)

        # 4. Lone-pair, over-coordination, and under-coordination energies
        bo_sum = tr.scatter_add(tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, bo, axis=0)
        delta = bo_sum - val_i
        sig_lp = 1.0 / (1.0 + tr.exp(tr.clip(-p.p_lp1 * delta, -40.0, 40.0)))
        delta_lp = 0.5 * delta * sig_lp
        e_lp_i = (
            tr.take(t_lp2, g.dst_type, axis=0)
            * delta_lp
            / (1.0 + tr.exp(tr.clip(-75.0 * delta_lp, -40.0, 40.0)))
        )

        ov_weight_i = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, ovun1 * De * bo, axis=0
        )
        e_over_i = (
            (ov_weight_i / (bo_sum + val_i + 1e-6))
            * delta
            / (1.0 + tr.exp(tr.clip(p.p_ovun2 * delta, -40.0, 40.0)))
        )
        e_under_i = -tr.take(t_ovun5, g.dst_type, axis=0) * (
            (1.0 - tr.exp(tr.clip(p.p_ovun4 * delta, -40.0, 40.0)))
            / (1.0 + tr.exp(tr.clip(-p.p_ovun3 * delta, -40.0, 40.0)))
        )

        # 5. O(E) 3-body valence angle energy E_val via spherical-harmonic contraction
        f7 = 1.0 - tr.exp(-p.p_val3 * (bo * bo))
        basis = _real_sph_harm_basis(tr, ux, uy, uz, lmax)
        Z = _stack_channels(tr, [ch for row in basis for ch in row])
        M_i = tr.scatter_add(
            tr.zeros((g.n_atoms, C_sh), dtype=dt), g.dst_idx, Z * f7[:, None], axis=0
        )
        D_i = tr.scatter_add(tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, f7 * f7, axis=0)
        ang_w_i = tr.take(t_ang_w, g.dst_type, axis=0)
        ang_self_i = tr.take(t_ang_self, g.dst_type, axis=0)
        pval1_i = tr.take(t_pval1, g.dst_type, axis=0)
        e_val_i = 0.5 * pval1_i * (tr.sum((M_i * M_i) * ang_w_i, axis=-1) - D_i * ang_self_i)

        # 6. Shielded tapered Morse van der Waals E_vdW
        Dvdw = tr.indexed_select(tr.asarray(D_vdw_p, dtype=dt), pair_axes)
        rvdw = tr.indexed_select(tr.asarray(r_vdw_p, dtype=dt), pair_axes)
        avdw = tr.indexed_select(tr.asarray(alpha_vdw_p, dtype=dt), pair_axes)
        gw = tr.indexed_select(tr.asarray(gamma_w_p, dtype=dt), pair_axes)
        f13 = (r ** 1.55 + (1.0 / gw) ** 1.55) ** (1.0 / 1.55)
        exp_a = tr.exp(tr.clip(avdw * (1.0 - f13 / rvdw), -60.0, 20.0))
        exp_half = tr.exp(tr.clip(0.5 * avdw * (1.0 - f13 / rvdw), -60.0, 20.0))
        e_vdw_e = 0.5 * taper * Dvdw * (exp_a - 2.0 * exp_half)
        e_vdw_i = tr.scatter_add(tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, e_vdw_e, axis=0)

        atom_e = e_bond_i + e_lp_i + e_over_i + e_under_i + e_val_i + e_vdw_i
        total_e = tr.sum(atom_e)
        return total_e, atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="reactive-reaxff",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
    )
