"""Exact O(E) Pure Array-API Modified Embedded-Atom Method (MEAM) Frontend.

Implements Baskes (1992, Phys. Rev. B 46, 2727) angular-density MEAM in **exact O(E)**
time with zero O(N * d^2) triplet enumeration via rank-0, rank-1, rank-2, and rank-3
Cartesian moment contractions:

  - (rho_i^(0))   = sum_j w_ij^(0)
  - (rho_i^(1))^2 = sum_{a=1}^3 [sum_j w_ij^(1) u_a]^2
  - (rho_i^(2))^2 = sum_{a,b=1}^3 [sum_j w_ij^(2) u_a u_b]^2 - (1/3) [sum_j w_ij^(2)]^2
  - (rho_i^(3))^2 = sum_{a,b,c=1}^3 [sum_j w_ij^(3) u_a u_b u_c]^2
                    - (3/5) sum_{a=1}^3 [sum_j w_ij^(3) u_a]^2

All 24 weighted moments (1 + 3 + (6+1) + (10+3)) scatter in a single ``(N, 24)``
node reduction alongside the Rose universal equation-of-state pair energy.
"""

from __future__ import annotations

import json
import math
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generativeqc.mlip.array_api_trace import TracedMlipProgram
from generativeqc.mlip.spec import EdgeGraphInputs, MlipModelSpec, trace_edge_mlip


@dataclass(frozen=True)
class MEAMElementParams:
    """Single-element Baskes (1992) MEAM parameter set (eV, Angstrom)."""

    symbol: str
    ec: float       # Cohesive energy E_c [eV]
    re: float       # Equilibrium nearest-neighbor distance r_e [Angstrom]
    alpha: float    # Rose EOS dimensionless bulk-modulus parameter alpha
    A: float        # Embedding prefactor A
    beta0: float    # s-like atomic density decay
    beta1: float    # p-like atomic density decay
    beta2: float    # d-like atomic density decay
    beta3: float    # f-like atomic density decay
    t1: float       # l=1 angular weight
    t2: float       # l=2 angular weight
    t3: float       # l=3 angular weight
    z_ref: float    # Reference coordination Z (12 for FCC, 8 for BCC, 4 for diamond)
    rho0: float = 1.0


@dataclass(frozen=True)
class MEAMParams:
    """Multi-element MEAM parameter configuration."""

    elements: tuple[MEAMElementParams, ...]
    rcut: float = 4.5
    dr_cut: float = 0.5  # Smooth radial cutoff width [rcut - dr_cut, rcut]

    @property
    def species(self) -> tuple[str, ...]:
        return tuple(el.symbol for el in self.elements)


# Baskes (1992), Phys. Rev. B 46, 2727 — Table I parameters
MEAM_PRESETS: dict[str, MEAMParams] = {
    "si": MEAMParams(
        elements=(
            MEAMElementParams(
                symbol="Si", ec=4.63, re=2.35, alpha=4.87, A=1.00,
                beta0=4.4, beta1=5.5, beta2=5.5, beta3=5.5,
                t1=3.13, t2=4.47, t3=-1.80, z_ref=4.0,
            ),
        ),
        rcut=4.2,
        dr_cut=0.5,
    ),
    "cu": MEAMParams(
        elements=(
            MEAMElementParams(
                symbol="Cu", ec=3.54, re=2.56, alpha=5.11, A=1.07,
                beta0=3.63, beta1=2.20, beta2=6.00, beta3=2.20,
                t1=3.14, t2=2.49, t3=2.95, z_ref=12.0,
            ),
        ),
        rcut=4.5,
        dr_cut=0.5,
    ),
    "ni": MEAMParams(
        elements=(
            MEAMElementParams(
                symbol="Ni", ec=4.45, re=2.49, alpha=4.99, A=1.10,
                beta0=2.45, beta1=1.50, beta2=6.00, beta3=1.50,
                t1=3.57, t2=1.60, t3=3.70, z_ref=12.0,
            ),
        ),
        rcut=4.5,
        dr_cut=0.5,
    ),
    "fe": MEAMParams(
        elements=(
            MEAMElementParams(
                symbol="Fe", ec=4.29, re=2.48, alpha=5.07, A=0.56,
                beta0=4.15, beta1=1.00, beta2=1.00, beta3=1.00,
                t1=2.60, t2=1.80, t3=-7.20, z_ref=8.0,
            ),
        ),
        rcut=4.3,
        dr_cut=0.5,
    ),
}


def load_meam_params(source: str | Path | MEAMParams) -> MEAMParams:
    """Load MEAM parameters from a preset name, JSON file, or ``MEAMParams``."""
    if isinstance(source, MEAMParams):
        return source
    key = str(source).strip().lower()
    if key in MEAM_PRESETS:
        return MEAM_PRESETS[key]
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    els = tuple(MEAMElementParams(**row) for row in data["elements"])
    return MEAMParams(
        elements=els,
        rcut=float(data.get("rcut", 4.5)),
        dr_cut=float(data.get("dr_cut", 0.5)),
    )


def load_and_trace_meam(
    source: str | Path | MEAMParams = "si",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float64",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace exact O(E) angular-density MEAM into dynamic ``(N, E)`` TensorIR."""
    params = load_meam_params(source)
    el_by_sym = {el.symbol: el for el in params.elements}
    sp = tuple(species) if species is not None else params.species
    els = [el_by_sym[s] for s in sp]
    rcut = float(params.rcut)
    dr_cut = float(params.dr_cut)
    r_on = rcut - dr_cut
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    # Per-species arrays (P,)
    re_s = np.array([el.re for el in els], dtype=np_dt)
    b0_s = np.array([el.beta0 for el in els], dtype=np_dt)
    b1_s = np.array([el.beta1 for el in els], dtype=np_dt)
    b2_s = np.array([el.beta2 for el in els], dtype=np_dt)
    b3_s = np.array([el.beta3 for el in els], dtype=np_dt)
    rho0_s = np.array([el.rho0 for el in els], dtype=np_dt)

    t1_n = np.array([el.t1 for el in els], dtype=np_dt)
    t2_n = np.array([el.t2 for el in els], dtype=np_dt)
    t3_n = np.array([el.t3 for el in els], dtype=np_dt)
    aec_n = np.array([el.A * el.ec for el in els], dtype=np_dt)
    zref_rho0_n = np.array([el.z_ref * el.rho0 for el in els], dtype=np_dt)

    # Pairwise Rose EOS parameters (P, P):
    #   E_u(r) = -E_c * (1 + a*) * exp(-a*),  a* = alpha * (r / r_e - 1)
    #   phi(r) = (2 / Z_ref) * [E_u(r) - F_ref(Z_ref * rho^(0)(r))]
    p_cnt = len(els)
    ec_p = np.zeros((p_cnt, p_cnt), dtype=np_dt)
    re_p = np.zeros((p_cnt, p_cnt), dtype=np_dt)
    al_p = np.zeros((p_cnt, p_cnt), dtype=np_dt)
    b0_p = np.zeros((p_cnt, p_cnt), dtype=np_dt)
    a_p = np.zeros((p_cnt, p_cnt), dtype=np_dt)
    inv_z_p = np.zeros((p_cnt, p_cnt), dtype=np_dt)
    for i in range(p_cnt):
        for j in range(p_cnt):
            ec_p[i, j] = 0.5 * (els[i].ec + els[j].ec)
            re_p[i, j] = 0.5 * (els[i].re + els[j].re)
            al_p[i, j] = 0.5 * (els[i].alpha + els[j].alpha)
            b0_p[i, j] = 0.5 * (els[i].beta0 + els[j].beta0)
            a_p[i, j] = 0.5 * (els[i].A + els[j].A)
            inv_z_p[i, j] = 2.0 / (0.5 * (els[i].z_ref + els[j].z_ref))

    s2 = math.sqrt(2.0)
    s3 = math.sqrt(3.0)
    s6 = math.sqrt(6.0)

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        dt = edge_dtype

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-16))
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r

        # Smooth C^2 quintic radial cutoff on [r_on, rcut]
        u_sw = tr.clip((r - r_on) / dr_cut, 0.0, 1.0)
        u_sw2 = u_sw * u_sw
        fc_poly = 1.0 - (u_sw2 * u_sw) * (10.0 - 15.0 * u_sw + 6.0 * u_sw2)
        fc = tr.where(r < rcut, fc_poly, 0.0)

        # Neighbor atomic partial densities w_e^(0..3) = fc(r) * rho0_j * exp(-beta_j^(l) * (r/re_j - 1))
        re_j = tr.take(tr.asarray(re_s, dtype=dt), g.src_type_e, axis=0)
        rho0_j = tr.take(tr.asarray(rho0_s, dtype=dt), g.src_type_e, axis=0)
        xi_j = r / re_j - 1.0
        pref_j = fc * rho0_j
        w0 = pref_j * tr.exp(-tr.take(tr.asarray(b0_s, dtype=dt), g.src_type_e, axis=0) * xi_j)
        w1 = pref_j * tr.exp(-tr.take(tr.asarray(b1_s, dtype=dt), g.src_type_e, axis=0) * xi_j)
        w2 = pref_j * tr.exp(-tr.take(tr.asarray(b2_s, dtype=dt), g.src_type_e, axis=0) * xi_j)
        w3 = pref_j * tr.exp(-tr.take(tr.asarray(b3_s, dtype=dt), g.src_type_e, axis=0) * xi_j)

        # Rose EOS pair potential phi_ij(r)
        pidx = [(0, g.dst_type_e), (1, g.src_type_e)]
        ec_ij = tr.indexed_select(tr.asarray(ec_p, dtype=dt), pidx)
        re_ij = tr.indexed_select(tr.asarray(re_p, dtype=dt), pidx)
        al_ij = tr.indexed_select(tr.asarray(al_p, dtype=dt), pidx)
        b0_ij = tr.indexed_select(tr.asarray(b0_p, dtype=dt), pidx)
        a_ij = tr.indexed_select(tr.asarray(a_p, dtype=dt), pidx)
        inv_z = tr.indexed_select(tr.asarray(inv_z_p, dtype=dt), pidx)

        xi_p = r / re_ij - 1.0
        astar = al_ij * xi_p
        e_rose = -ec_ij * (1.0 + astar) * tr.exp(-astar)
        # Reference lattice embedding at distance r: rho_ref / rho_ref_0 = exp(-b0_ij * xi_p)
        f_ref = -a_ij * ec_ij * b0_ij * xi_p * tr.exp(-b0_ij * xi_p)
        e_pair_half = 0.5 * fc * inv_z * (e_rose - f_ref)

        # Pack 25 edge channels:
        #   [0]     : w0
        #   [1..3]  : w1 * (ux, uy, uz)
        #   [4..9]  : w2 * (ux^2, uy^2, uz^2, sqrt(2)*ux*uy, sqrt(2)*ux*uz, sqrt(2)*uy*uz)
        #   [10]    : w2 (for -1/3 trace subtraction)
        #   [11..20]: w3 * 10 weighted cubic monomials
        #   [21..23]: w3 * (ux, uy, uz) (for -3/5 P3 orthogonal subtraction)
        #   [24]    : e_pair_half
        ux2, uy2, uz2 = ux * ux, uy * uy, uz * uz
        edge_feats = tr.stack(
            [
                w0,
                w1 * ux, w1 * uy, w1 * uz,
                w2 * ux2, w2 * uy2, w2 * uz2,
                (s2 * w2) * ux * uy, (s2 * w2) * ux * uz, (s2 * w2) * uy * uz,
                w2,
                w3 * ux2 * ux, w3 * uy2 * uy, w3 * uz2 * uz,
                (s3 * w3) * ux2 * uy, (s3 * w3) * ux2 * uz,
                (s3 * w3) * uy2 * ux, (s3 * w3) * uy2 * uz,
                (s3 * w3) * uz2 * ux, (s3 * w3) * uz2 * uy,
                (s6 * w3) * ux * uy * uz,
                w3 * ux, w3 * uy, w3 * uz,
                e_pair_half,
            ],
            axis=-1,
        )

        m_node = tr.scatter_add(
            tr.zeros((g.n_atoms, 25), dtype=dt), g.dst_idx, edge_feats, axis=0
        )
        rho0_i = m_node[:, 0]
        rho1_sq = tr.sum(m_node[:, 1:4] * m_node[:, 1:4], axis=-1)
        rho2_sq = tr.sum(m_node[:, 4:10] * m_node[:, 4:10], axis=-1) - (1.0 / 3.0) * (
            m_node[:, 10] * m_node[:, 10]
        )
        rho3_sq = tr.sum(m_node[:, 11:21] * m_node[:, 11:21], axis=-1) - 0.6 * tr.sum(
            m_node[:, 21:24] * m_node[:, 21:24], axis=-1
        )

        t1_i = tr.take(tr.asarray(t1_n, dtype=dt), g.dst_type, axis=0)
        t2_i = tr.take(tr.asarray(t2_n, dtype=dt), g.dst_type, axis=0)
        t3_i = tr.take(tr.asarray(t3_n, dtype=dt), g.dst_type, axis=0)
        aec_i = tr.take(tr.asarray(aec_n, dtype=dt), g.dst_type, axis=0)
        zrho0_i = tr.take(tr.asarray(zref_rho0_n, dtype=dt), g.dst_type, axis=0)

        gamma_i = (t1_i * rho1_sq + t2_i * rho2_sq + t3_i * rho3_sq) / (
            rho0_i * rho0_i + 1e-20
        )
        # Baskes exponential background shape factor G(Gamma) = 2 / (1 + exp(-Gamma))
        g_shape = 2.0 / (1.0 + tr.exp(tr.clip(-gamma_i, -40.0, 40.0)))
        rhobar_norm = (rho0_i * g_shape) / zrho0_i
        rho_safe = tr.maximum(rhobar_norm, 1e-20)
        e_emb_i = tr.where(rhobar_norm > 1e-18, aec_i * rho_safe * tr.log(rho_safe), 0.0)

        atom_e = m_node[:, 24] + e_emb_i
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="classical-meam",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
    )
