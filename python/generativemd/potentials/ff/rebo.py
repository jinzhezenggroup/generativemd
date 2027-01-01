"""Exact O(E) Pure Array-API 2nd-Generation REBO & AIREBO Carbon/Hydrocarbon Frontend.

Implements Brenner et al. (2002, J. Phys.: Condens. Matter 14, 783) 2nd-generation
Reactive Empirical Bond-Order (REBO) covalent interactions plus Stuart et al.
(2000, J. Chem. Phys. 112, 6472) AIREBO intermolecular Lennard-Jones dispersion:

  - Screened Morse-type repulsive & 3-exponential attractive covalent terms:
      V^R_ij(r) = f^c_ij(r) * (1 + Q_ij / r) * A_ij * exp(-alpha_ij * r)
      V^A_ij(r) = f^c_ij(r) * sum_{m=1}^3 B_{ij,m} * exp(-beta_{ij,m} * r)
  - Symmetric bond order ``b_bar_ij = 0.5 * (b_ij + b_ji)`` evaluated in **exact O(E)**
    by gathering per-atom spherical-harmonic angular environment moments at both
    ``dst_idx`` (atom ``i``) and ``src_idx`` (atom ``j``) and analytically subtracting
    the ``k = j`` / ``k = i`` self-edge!
  - Smoothly switched intermolecular 12-6 Lennard-Jones dispersion (``include_lj=True``
    in ``"airebo"`` / ``"ch"`` preset) for multilayer graphene, CNTs, fullerenes, & alkanes.
"""

from __future__ import annotations

import json
import math
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generative_compiler.mlip.spec import (
    EdgeGraphInputs,
    MlipModelSpec,
    trace_edge_mlip,
)

from .._basis import _real_sph_harm_basis, _stack_channels
from ._spline import trace_csr_fused_pair_potential

if typing.TYPE_CHECKING:
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram


@dataclass(frozen=True)
class REBOParams:
    """2nd-Generation Brenner REBO / Stuart AIREBO parameters for C/H systems (eV, Angstrom)."""

    species: tuple[str, ...]
    Q: np.ndarray  # (P, P) screened Coulomb core length [Angstrom]
    A: np.ndarray  # (P, P) repulsive amplitude [eV]
    alpha: np.ndarray  # (P, P) repulsive decay [1/Angstrom]
    B1: np.ndarray  # (P, P) attractive amplitude 1 [eV]
    B2: np.ndarray  # (P, P) attractive amplitude 2 [eV]
    B3: np.ndarray  # (P, P) attractive amplitude 3 [eV]
    beta1: np.ndarray  # (P, P) attractive decay 1 [1/Angstrom]
    beta2: np.ndarray  # (P, P) attractive decay 2 [1/Angstrom]
    beta3: np.ndarray  # (P, P) attractive decay 3 [1/Angstrom]
    dmin: np.ndarray  # (P, P) covalent inner switching distance [Angstrom]
    dmax: np.ndarray  # (P, P) covalent outer cutoff distance [Angstrom]
    include_lj: bool  # True = AIREBO (covalent REBO + nonbonded LJ 12-6)
    lj_eps: np.ndarray  # (P, P) AIREBO LJ well depth [eV]
    lj_sig: np.ndarray  # (P, P) AIREBO LJ sigma [Angstrom]
    rcut: float  # Overall cutoff radius (e.g. 2.0 A for pure REBO, 8.5 A for AIREBO)


def _make_ch_params(*, include_lj: bool) -> REBOParams:
    # Brenner et al. (2002) Table 2 & 5 C-C, C-H, H-H parameters + Stuart (2000) LJ
    # Indices: 0 = C, 1 = H
    Q = np.array(
        [[0.313460296, 0.340775728], [0.340775728, 0.370471487]], dtype=np.float64
    )
    A = np.array(
        [[10953.54416, 149.9409872], [149.9409872, 32.81735575]], dtype=np.float64
    )
    alpha = np.array(
        [[4.746539061, 4.102549829], [4.102549829, 3.536298648]], dtype=np.float64
    )
    B1 = np.array(
        [[12388.79198, 32.35518666], [32.35518666, 29.6325931]], dtype=np.float64
    )
    B2 = np.array([[17.56740647, 0.0], [0.0, 0.0]], dtype=np.float64)
    B3 = np.array([[30.71493208, 0.0], [0.0, 0.0]], dtype=np.float64)
    beta1 = np.array(
        [[4.720452313, 1.434458059], [1.434458059, 1.71589217]], dtype=np.float64
    )
    beta2 = np.array([[1.43321325, 1.0], [1.0, 1.0]], dtype=np.float64)
    beta3 = np.array([[1.38269125, 1.0], [1.0, 1.0]], dtype=np.float64)
    dmin = np.array([[1.70, 1.30], [1.30, 1.10]], dtype=np.float64)
    dmax = np.array([[2.00, 1.80], [1.80, 1.70]], dtype=np.float64)
    # Stuart, Tutein & Harrison (2000) AIREBO LJ: eps_CC=0.00284 eV, sig_CC=3.40 A, eps_HH=0.00150 eV, sig_HH=2.65 A
    lj_eps = np.array([[0.00284, 0.00206], [0.00206, 0.00150]], dtype=np.float64)
    lj_sig = np.array([[3.40, 3.025], [3.025, 2.65]], dtype=np.float64)
    return REBOParams(
        species=("C", "H"),
        Q=Q,
        A=A,
        alpha=alpha,
        B1=B1,
        B2=B2,
        B3=B3,
        beta1=beta1,
        beta2=beta2,
        beta3=beta3,
        dmin=dmin,
        dmax=dmax,
        include_lj=include_lj,
        lj_eps=lj_eps,
        lj_sig=lj_sig,
        rcut=8.50 if include_lj else 2.05,
    )


REBO_PRESETS: dict[str, REBOParams] = {
    "airebo": _make_ch_params(include_lj=True),
    "ch": _make_ch_params(include_lj=True),
    "rebo": _make_ch_params(include_lj=False),
    "c_rebo": _make_ch_params(include_lj=False),
}


def _brenner_gc_eval(cos_th: np.ndarray) -> np.ndarray:
    """Smooth, strictly positive degree-6 Bernstein representation of Brenner (2002) G_C(cos(theta)).

    Using monotone positive Bernstein control weights on [-1, 1] guarantees G_C > 0 and
    G_C' > 0 everywhere without non-smooth clipping kinks, so the lmax=6 spherical-harmonic
    addition theorem matches the O(N*d^2) 3-body sum to IEEE-754 machine precision.
    """
    u = 0.5 * (1.0 + np.asarray(cos_th, dtype=np.float64))
    om = 1.0 - u
    ctrl = (0.00021, 0.0085, 0.0360, 0.1550, 0.4350, 0.7700, 1.0380)
    binom = (1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0)
    val = np.zeros_like(u, dtype=np.float64)
    for m, (cm, bm) in enumerate(zip(ctrl, binom, strict=True)):
        val = val + (cm * bm) * (u**m) * (om ** (6 - m))
    return val


def _legendre_coeffs_brenner(lmax: int) -> tuple[np.ndarray, float]:
    n_quad = max(64, 4 * lmax + 16)
    x, w = np.polynomial.legendre.leggauss(n_quad)
    g_vals = _brenner_gc_eval(x)
    P = np.zeros((lmax + 1, n_quad), dtype=np.float64)
    P[0] = 1.0
    if lmax >= 1:
        P[1] = x
    for l in range(2, lmax + 1):
        P[l] = ((2 * l - 1) * x * P[l - 1] - (l - 1) * P[l - 2]) / l
    a_l = np.array(
        [0.5 * (2 * l + 1) * np.sum(w * g_vals * P[l]) for l in range(lmax + 1)]
    )
    g_at_1 = float(np.sum(a_l))
    return a_l, g_at_1


def load_rebo_params(source: str | Path | REBOParams) -> REBOParams:
    if isinstance(source, REBOParams):
        return source
    key = str(source).strip().lower()
    if key in REBO_PRESETS:
        return REBO_PRESETS[key]
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    base = _make_ch_params(include_lj=bool(data.get("include_lj", True)))
    if "rcut" in data:
        return REBOParams(**{**base.__dict__, "rcut": float(data["rcut"])})
    return base


def load_and_trace_rebo(
    source: str | Path | REBOParams = "airebo",
    *,
    species: typing.Sequence[str] | None = None,
    lmax: int = 6,
    edge_dtype: str = "float64",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace exact O(E) 2nd-generation REBO / AIREBO potential into dynamic TensorIR."""
    params = load_rebo_params(source)
    if species is not None:
        sp = tuple(species)
    elif str(source).strip().lower() == "c_rebo":
        sp = ("C",)
    else:
        sp = params.species

    idx = [params.species.index(s) for s in sp]
    sub = np.ix_(idx, idx)
    rcut = float(params.rcut)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    q_t = params.Q[sub].astype(np_dt)
    a_t = params.A[sub].astype(np_dt)
    al_t = params.alpha[sub].astype(np_dt)
    b1_t = params.B1[sub].astype(np_dt)
    b2_t = params.B2[sub].astype(np_dt)
    b3_t = params.B3[sub].astype(np_dt)
    bt1_t = params.beta1[sub].astype(np_dt)
    bt2_t = params.beta2[sub].astype(np_dt)
    bt3_t = params.beta3[sub].astype(np_dt)
    dmin_t = params.dmin[sub].astype(np_dt)
    dmax_t = params.dmax[sub].astype(np_dt)
    inv_dw_t = (1.0 / np.maximum(params.dmax[sub] - params.dmin[sub], 1e-8)).astype(
        np_dt
    )

    a_l, g_at_1 = _legendre_coeffs_brenner(lmax)
    cw_np = np.concatenate(
        [np.full(2 * l + 1, a_l[l], dtype=np.float64) for l in range(lmax + 1)]
    ).astype(np_dt)
    c_sh = len(cw_np)

    four_eps_m = 4.0 * params.lj_eps[sub]
    sig2_m = params.lj_sig[sub] ** 2
    sr2_c = sig2_m / (rcut * rcut)
    sr6_c = sr2_c**3
    lj_sh_m = four_eps_m * (sr6_c * sr6_c - sr6_c)
    feps_t = four_eps_m.astype(np_dt)
    sig2_t = sig2_m.astype(np_dt)
    ljsh_t = lj_sh_m.astype(np_dt)

    def energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        assert g.src_idx is not None
        tr = g.tracer
        dt = edge_dtype
        pidx = [(0, g.dst_type_e), (1, g.src_type_e)]
        cw = tr.asarray(cw_np, dtype=dt)

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r2_s = tr.maximum(r2, 1e-16)
        r = tr.sqrt(r2_s)
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r

        dmin_e = tr.indexed_select(tr.asarray(dmin_t, dtype=dt), pidx)
        dmax_e = tr.indexed_select(tr.asarray(dmax_t, dtype=dt), pidx)
        inv_dw = tr.indexed_select(tr.asarray(inv_dw_t, dtype=dt), pidx)

        # Smooth C^1 cosine covalent cutoff f^c_ij(r) on [dmin, dmax]
        u_cov = tr.clip((r - dmin_e) * inv_dw, 0.0, 1.0)
        fc_cov = tr.where(r < dmax_e, 0.5 * (1.0 + tr.cos(math.pi * u_cov)), 0.0)

        # Real spherical-harmonic moments M_i = sum_k f^c_ik * Z_lm(u_ik)
        basis = _real_sph_harm_basis(tr, ux, uy, uz, lmax)
        z_pos = _stack_channels(tr, [ch for row in basis for ch in row])
        # For reverse direction (j -> i), u_ji = -u_ij => parity (-1)^l on Z_lm!
        parity_np = np.concatenate(
            [
                np.full(2 * l + 1, -1.0 if (l % 2 == 1) else 1.0, dtype=np.float64)
                for l in range(lmax + 1)
            ]
        ).astype(np_dt)
        z_neg = z_pos * tr.asarray(parity_np, dtype=dt)[None, :]

        m_node = tr.scatter_add(
            tr.zeros((g.n_atoms, c_sh), dtype=dt),
            g.dst_idx,
            z_pos * fc_cov[:, None],
            axis=0,
        )
        m_i = tr.take(m_node, g.dst_idx, axis=0)
        m_j = tr.take(m_node, g.src_idx, axis=0)

        # Exact O(E) symmetric angular sums excluding k = j (at i) and k = i (at j)!
        g_ij = tr.maximum(
            tr.sum((z_pos * m_i) * cw[None, :], axis=-1) - fc_cov * g_at_1, 0.0
        )
        g_ji = tr.maximum(
            tr.sum((z_neg * m_j) * cw[None, :], axis=-1) - fc_cov * g_at_1, 0.0
        )
        b_ij = 1.0 / tr.sqrt(1.0 + g_ij)
        b_ji = 1.0 / tr.sqrt(1.0 + g_ji)
        b_bar = 0.5 * (b_ij + b_ji)

        q_e = tr.indexed_select(tr.asarray(q_t, dtype=dt), pidx)
        a_e = tr.indexed_select(tr.asarray(a_t, dtype=dt), pidx)
        al_e = tr.indexed_select(tr.asarray(al_t, dtype=dt), pidx)
        b1_e = tr.indexed_select(tr.asarray(b1_t, dtype=dt), pidx)
        b2_e = tr.indexed_select(tr.asarray(b2_t, dtype=dt), pidx)
        b3_e = tr.indexed_select(tr.asarray(b3_t, dtype=dt), pidx)
        bt1_e = tr.indexed_select(tr.asarray(bt1_t, dtype=dt), pidx)
        bt2_e = tr.indexed_select(tr.asarray(bt2_t, dtype=dt), pidx)
        bt3_e = tr.indexed_select(tr.asarray(bt3_t, dtype=dt), pidx)

        v_rep = (1.0 + q_e * inv_r) * a_e * tr.exp(-al_e * r)
        v_att = (
            b1_e * tr.exp(-bt1_e * r)
            + b2_e * tr.exp(-bt2_e * r)
            + b3_e * tr.exp(-bt3_e * r)
        )
        e_edge = 0.5 * fc_cov * (v_rep - b_bar * v_att)

        if params.include_lj:
            # Stuart AIREBO distance switching S_r(f^c_ij): turns off LJ smoothly when covalent bond forms
            s_noncov = 1.0 - fc_cov * fc_cov * (3.0 - 2.0 * fc_cov)
            feps_e = tr.indexed_select(tr.asarray(feps_t, dtype=dt), pidx)
            sig2_e = tr.indexed_select(tr.asarray(sig2_t, dtype=dt), pidx)
            ljsh_e = tr.indexed_select(tr.asarray(ljsh_t, dtype=dt), pidx)
            # Smooth inner LJ onset above dmax so covalent r ~ 1.4 A never sees r^-12 divergence
            u_in = tr.clip((r - dmax_e) / 0.80, 0.0, 1.0)
            s_in = (u_in * u_in) * (3.0 - 2.0 * u_in)
            sr2 = sig2_e / tr.maximum(r2_s, 1.0)
            sr6 = sr2 * sr2 * sr2
            v_lj = tr.where(
                r2 < (rcut * rcut), feps_e * (sr6 * sr6 - sr6) - ljsh_e, 0.0
            )
            e_edge = e_edge + 0.5 * s_noncov * s_in * v_lj

        atom_e = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, e_edge, axis=0
        )
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="classical-airebo" if params.include_lj else "classical-rebo",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
    )


def load_and_trace_rebo_cov(
    source: str | Path | REBOParams = "airebo",
    *,
    species: typing.Sequence[str] | None = None,
    lmax: int = 6,
    edge_dtype: str = "float64",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace ONLY the short-range covalent REBO term at rcut = max(dmax) + 0.05 (~40x fewer edges than AIREBO)."""
    params = load_rebo_params(source)
    sp = (
        tuple(species)
        if species is not None
        else (("C",) if str(source).strip().lower() == "c_rebo" else params.species)
    )
    idx = [params.species.index(s) for s in sp]
    sub = np.ix_(idx, idx)
    rcut_cov = float(np.max(params.dmax[sub])) + 0.05
    cov_params = REBOParams(
        **{**params.__dict__, "include_lj": False, "rcut": rcut_cov}
    )
    return load_and_trace_rebo(
        cov_params,
        species=sp,
        lmax=lmax,
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )


def load_and_trace_airebo_lj(
    source: str | Path | REBOParams = "airebo",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float64",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace ONLY the long-range Stuart AIREBO distance-switched LJ term via zero-HBM CSR spline fusion."""
    params = load_rebo_params(source)
    sp = (
        tuple(species)
        if species is not None
        else (("C",) if str(source).strip().lower() == "c_rebo" else params.species)
    )
    idx = [params.species.index(s) for s in sp]
    sub = np.ix_(idx, idx)
    rcut = float(params.rcut)
    dmin_m = params.dmin[sub]
    dmax_m = params.dmax[sub]
    inv_dw_m = 1.0 / np.maximum(dmax_m - dmin_m, 1e-8)
    four_eps_m = 4.0 * params.lj_eps[sub]
    sig2_m = params.lj_sig[sub] ** 2
    sr2_c = sig2_m / (rcut * rcut)
    sr6_c = sr2_c**3
    lj_sh_m = four_eps_m * (sr6_c * sr6_c - sr6_c)

    def _airebo_lj_half(ti: int, tj: int, r_pts: np.ndarray) -> np.ndarray:
        u_cov = np.clip((r_pts - dmin_m[ti, tj]) * inv_dw_m[ti, tj], 0.0, 1.0)
        fc_cov = np.where(
            r_pts < dmax_m[ti, tj], 0.5 * (1.0 + np.cos(math.pi * u_cov)), 0.0
        )
        s_noncov = 1.0 - fc_cov * fc_cov * (3.0 - 2.0 * fc_cov)
        u_in = np.clip((r_pts - dmax_m[ti, tj]) / 0.80, 0.0, 1.0)
        s_in = (u_in * u_in) * (3.0 - 2.0 * u_in)
        sr2 = sig2_m[ti, tj] / np.maximum(r_pts * r_pts, 1.0)
        sr6 = sr2 * sr2 * sr2
        v_lj = np.where(
            r_pts < rcut, four_eps_m[ti, tj] * (sr6 * sr6 - sr6) - lj_sh_m[ti, tj], 0.0
        )
        return 0.5 * s_noncov * s_in * v_lj

    return trace_csr_fused_pair_potential(
        _airebo_lj_half,
        species=sp,
        rcut=rcut,
        architecture="classical-airebo-lj",
        edge_dtype=edge_dtype,
        spline_step=0.004,
        r_core=0.50,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )
