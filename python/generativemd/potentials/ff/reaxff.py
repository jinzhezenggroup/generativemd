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

import numpy as np
from generative_compiler.mlip.spec import (
    EdgeGraphInputs,
    MlipModelSpec,
    trace_edge_mlip,
)

from .._basis import _real_sph_harm_basis, _stack_channels
from ._spline import build_pair_hermite_spline, trace_csr_fused_pair_potential

if typing.TYPE_CHECKING:
    from pathlib import Path

    from generative_compiler.mlip.array_api_trace import TracedMlipProgram

# Uncorrected sigma bond order BO'_{ij} smoothly switches to exact 0 on [4.5, 5.0] A.
REAXFF_BO_RCUT = 5.0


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
        theta0_rad=np.array(
            [np.deg2rad(109.47), np.pi, np.deg2rad(104.52)], dtype=np.float64
        ),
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


def _resolve_reaxff_params(
    source: str | Path | ReaxFFParams,
    species: typing.Sequence[str] | None,
) -> tuple[ReaxFFParams, tuple[str, ...], list[int]]:
    if isinstance(source, ReaxFFParams):
        p = source
    elif str(source).strip().lower() == "cho":
        p = make_cho_reaxff_preset()
    else:
        raise ValueError(
            f"Unknown ReaxFF preset '{source}'; pass 'cho' or a ReaxFFParams object"
        )
    sp = tuple(species) if species is not None else p.species
    idx = [p.species.index(s) for s in sp]
    return p, sp, idx


def _eval_reax_bo_curve(
    p: ReaxFFParams,
    idx: list[int],
    ti: int,
    tj: int,
    r_pts: np.ndarray,
) -> np.ndarray:
    """Evaluate uncorrected sigma bond order BO'_{ij}(r) in FP64 (identically 0 for r >= 5.0 A)."""
    r_sig = float(p.r_sigma[idx[ti], idx[tj]])
    p_bo1 = float(p.p_bo1[idx[ti], idx[tj]])
    p_bo2 = float(p.p_bo2[idx[ti], idx[tj]])
    u_bo = np.clip((r_pts - 4.5) / 0.5, 0.0, 1.0)
    sw_bo = 1.0 - (u_bo**3) * (10.0 - 15.0 * u_bo + 6.0 * u_bo * u_bo)
    rr_pow = np.exp(
        np.clip(p_bo2 * np.log(np.maximum(r_pts / r_sig, 1e-12)), -40.0, 20.0)
    )
    return np.exp(np.maximum(p_bo1 * rr_pow, -60.0)) * sw_bo


def _eval_reax_vdw_curve(
    p: ReaxFFParams,
    idx: list[int],
    ti: int,
    tj: int,
    r_pts: np.ndarray,
) -> np.ndarray:
    """Evaluate directed-edge shielded tapered Morse E_vdW(r) = 0.5 * V_vdW(r) in FP64."""
    rcut = float(p.rcut)
    x_t = np.clip(r_pts / rcut, 0.0, 1.0)
    x2 = x_t * x_t
    x4 = x2 * x2
    taper = 1.0 + x4 * (-35.0 + x_t * (84.0 + x_t * (-70.0 + 20.0 * x_t)))
    gamma_w = float(p.gamma_w[idx[ti], idx[tj]])
    r_vdw = float(p.r_vdw[idx[ti], idx[tj]])
    alpha_vdw = float(p.alpha_vdw[idx[ti], idx[tj]])
    D_vdw = float(p.D_vdw[idx[ti], idx[tj]])
    f13 = (r_pts**1.55 + (1.0 / gamma_w) ** 1.55) ** (1.0 / 1.55)
    arg = alpha_vdw * (1.0 - f13 / r_vdw)
    exp_a = np.exp(np.clip(arg, -60.0, 20.0))
    exp_half = np.exp(np.clip(0.5 * arg, -60.0, 20.0))
    return 0.5 * taper * D_vdw * (exp_a - 2.0 * exp_half)


def load_and_trace_reaxff_vdw(
    source: str | Path | ReaxFFParams = "cho",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float64",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace ReaxFF long-range shielded tapered Morse E_vdW into CSR-fused zero-HBM CUDA spline.

    Splitting long-range 2-body ``E_vdW`` (``rcut = 10 A``) from short-range many-body
    bond-order terms (``rcut = 5 A``) lets ``E_vdW`` hit ``BssInlineEdge`` CSR-spline fusion
    (zero HBM edge intermediates) while cutting bond-order edge count by ~8x.
    """
    p, sp, idx = _resolve_reaxff_params(source, species)
    return trace_csr_fused_pair_potential(
        lambda ti, tj, r_pts: _eval_reax_vdw_curve(p, idx, ti, tj, r_pts),
        species=sp,
        rcut=float(p.rcut),
        architecture="reactive-reaxff-vdw",
        edge_dtype=edge_dtype,
        spline_step=0.005,
        r_core=0.35,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )


def _trace_reaxff_core(
    source: str | Path | ReaxFFParams,
    *,
    species: typing.Sequence[str] | None,
    lmax: int,
    edge_dtype: str,
    trace_n_atoms: int,
    trace_n_edges: int,
    include_vdw: bool,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace ReaxFF bond-order + many-body energy (optionally fused with 2-body E_vdW)."""
    p, sp, idx = _resolve_reaxff_params(source, species)
    P = len(sp)
    rcut = float(p.rcut) if include_vdw else min(float(p.rcut), REAXFF_BO_RCUT)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    def _pair(arr: np.ndarray) -> np.ndarray:
        return arr[np.ix_(idx, idx)].astype(np_dt)

    def _atom(arr: np.ndarray) -> np.ndarray:
        return arr[idx].astype(np_dt)

    val_a = _atom(p.val)
    p_ovun5_a = _atom(p.p_ovun5)
    p_lp2_a = _atom(p.p_lp2)
    p_val1_a = _atom(p.p_val1)

    C_sh = (lmax + 1) ** 2
    ang_w_mat = np.zeros((P, C_sh), dtype=np.float64)
    ang_self_a = np.zeros(P, dtype=np.float64)
    for a in range(P):
        sa = idx[a]
        al = _reax_angle_legendre_coeffs(
            float(p.p_val2[sa]), float(p.theta0_rad[sa]), lmax
        )
        ang_w_mat[a] = np.concatenate(
            [np.full(2 * l + 1, al[l]) for l in range(lmax + 1)]
        )
        ang_self_a[a] = 1.0 - np.exp(
            -float(p.p_val2[sa]) * (float(p.theta0_rad[sa]) ** 2)
        )
    ang_w_mat = ang_w_mat.astype(np_dt)
    ang_self_a = ang_self_a.astype(np_dt)

    De_p = _pair(p.De_sigma)
    p_be1_p = _pair(p.p_be1)
    p_be2_p = _pair(p.p_be2)
    ovun1_De_p = (p.p_ovun1[np.ix_(idx, idx)] * p.De_sigma[np.ix_(idx, idx)]).astype(
        np_dt
    )

    if include_vdw:

        def _reax_radial_curves(ti: int, tj: int, r_pts: np.ndarray) -> np.ndarray:
            bo_p = _eval_reax_bo_curve(p, idx, ti, tj, r_pts)
            e_vdw = _eval_reax_vdw_curve(p, idx, ti, tj, r_pts)
            return np.stack([bo_p, e_vdw], axis=-1)

        n_rad_ch = 2
    else:

        def _reax_radial_curves(ti: int, tj: int, r_pts: np.ndarray) -> np.ndarray:
            return _eval_reax_bo_curve(p, idx, ti, tj, r_pts)[:, None]

        n_rad_ch = 1

    rad_spl_np, off_d_np, off_s_np, inv_step_exact = build_pair_hermite_spline(
        _reax_radial_curves,
        species=sp,
        rcut=rcut,
        n_channels=n_rad_ch,
        edge_dtype=edge_dtype,
        spline_step=0.005,
        r_core=0.35,
    )

    def energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr = g.tracer
        assert g.src_idx is not None, "ReaxFF requires include_src_idx=True"
        dt = edge_dtype
        pair_axes = [(0, g.dst_type_e), (1, g.src_type_e)]

        t_val = tr.asarray(val_a, dtype=dt)
        t_ovun5 = tr.asarray(p_ovun5_a, dtype=dt)
        t_lp2 = tr.asarray(p_lp2_a, dtype=dt)
        t_pval1 = tr.asarray(p_val1_a, dtype=dt)
        t_ang_w = tr.asarray(ang_w_mat, dtype=dt)
        t_ang_self = tr.asarray(ang_self_a, dtype=dt)

        De = tr.indexed_select(tr.asarray(De_p, dtype=dt), pair_axes)
        pbe1 = tr.indexed_select(tr.asarray(p_be1_p, dtype=dt), pair_axes)
        pbe2 = tr.indexed_select(tr.asarray(p_be2_p, dtype=dt), pair_axes)
        ovun1_De = tr.indexed_select(tr.asarray(ovun1_De_p, dtype=dt), pair_axes)

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-18))
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r

        # 1. Spline-evaluated uncorrected bond order BO'_{ij} (and optional shielded Morse E_vdW)
        r_pair = (
            tr.clip(r, 0.0, rcut + 0.01)
            + tr.take(tr.asarray(off_d_np, dtype=dt), g.dst_type_e, axis=0)
            + tr.take(tr.asarray(off_s_np, dtype=dt), g.src_type_e, axis=0)
        )
        rad_e = tr.cubic_spline_1d(
            r_pair,
            tr.asarray(rad_spl_np, dtype=dt),
            lower=0,
            inv_step=inv_step_exact,
        )
        bo_p = rad_e[:, 0]

        # 2. Symmetric bond-order correction BO_{ij} (1-exp log-sum-exp for f3)
        val_i = tr.take(t_val, g.dst_type, axis=0)
        bo_sum_p = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, bo_p, axis=0
        )
        delta_p = bo_sum_p - val_i

        dp_i = tr.take(delta_p, g.dst_idx, axis=0)
        dp_j = tr.take(delta_p, g.src_idx, axis=0)
        e1_i = tr.exp(tr.clip(-p.p_boc1 * dp_i, -40.0, 40.0))
        e1_j = tr.exp(tr.clip(-p.p_boc1 * dp_j, -40.0, 40.0))
        f2 = e1_i + e1_j
        a_i = -p.p_boc2 * dp_i
        a_j = -p.p_boc2 * dp_j
        m_a = tr.maximum(a_i, a_j)
        min_a = a_i + a_j - m_a
        f3 = (-1.0 / p.p_boc2) * (m_a + tr.log(0.5 * (1.0 + tr.exp(min_a - m_a))))
        val_i_e = tr.take(t_val, g.dst_type_e, axis=0)
        val_j_e = tr.take(t_val, g.src_type_e, axis=0)
        f3_sq = f3 * f3 + 1e-12
        vf_i = val_i_e + f2
        vf_j = val_j_e + f2
        bo = bo_p * (0.25 * (vf_i / (vf_i + f3_sq) + vf_j / (vf_j + f3_sq)))

        # 3-6. Pack E_bond (+ optional E_vdW), bo_sum, ov_weight, D_i, and 3-body spherical
        # moments into ONE fused (E, C_sh + 4) scatter_add instead of 6 separate scatters.
        bo_safe = tr.maximum(bo, 1e-12)
        bo_pow = tr.exp(pbe2 * tr.log(bo_safe))
        e_pair_e = -0.5 * De * bo * tr.exp(pbe1 * (1.0 - bo_pow))
        if include_vdw:
            e_pair_e = e_pair_e + rad_e[:, 1]
        ov_w_e = ovun1_De * bo
        f7 = 1.0 - tr.exp(-p.p_val3 * (bo * bo))
        basis = _real_sph_harm_basis(tr, ux, uy, uz, lmax)
        Z = _stack_channels(tr, [ch for row in basis for ch in row])
        packed_e = tr.concat(
            [
                e_pair_e[:, None],
                bo[:, None],
                ov_w_e[:, None],
                (f7 * f7)[:, None],
                Z * f7[:, None],
            ],
            axis=-1,
        )  # (E, C_sh + 4)
        acc_n = tr.scatter_add(
            tr.zeros((g.n_atoms, C_sh + 4), dtype=dt), g.dst_idx, packed_e, axis=0
        )
        e_pair_i = acc_n[:, 0]
        bo_sum = acc_n[:, 1]
        ov_weight_i = acc_n[:, 2]
        D_i = acc_n[:, 3]
        M_i = acc_n[:, 4 : 4 + C_sh]

        delta = bo_sum - val_i
        sig_lp = 1.0 / (1.0 + tr.exp(tr.clip(-p.p_lp1 * delta, -40.0, 40.0)))
        delta_lp = 0.5 * delta * sig_lp
        e_lp_i = (
            tr.take(t_lp2, g.dst_type, axis=0)
            * delta_lp
            / (1.0 + tr.exp(tr.clip(-75.0 * delta_lp, -40.0, 40.0)))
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
        ang_w_i = tr.take(t_ang_w, g.dst_type, axis=0)
        ang_self_i = tr.take(t_ang_self, g.dst_type, axis=0)
        pval1_i = tr.take(t_pval1, g.dst_type, axis=0)
        e_val_i = (
            0.5 * pval1_i * (tr.sum((M_i * M_i) * ang_w_i, axis=-1) - D_i * ang_self_i)
        )

        atom_e = e_pair_i + e_lp_i + e_over_i + e_under_i + e_val_i
        total_e = tr.sum(atom_e)
        return total_e, atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="reactive-reaxff" if include_vdw else "reactive-reaxff-bo",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
    )


def load_and_trace_reaxff_bo(
    source: str | Path | ReaxFFParams = "cho",
    *,
    species: typing.Sequence[str] | None = None,
    lmax: int = 6,
    edge_dtype: str = "float64",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace ReaxFF short-range bond-order & many-body terms (``rcut = 5.0 A``)."""
    return _trace_reaxff_core(
        source,
        species=species,
        lmax=lmax,
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_vdw=False,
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
    return _trace_reaxff_core(
        source,
        species=species,
        lmax=lmax,
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_vdw=True,
    )
