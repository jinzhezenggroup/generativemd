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
from generative_compiler.mlip.spec import (
    EdgeGraphInputs,
    MlipModelSpec,
    trace_edge_mlip,
)

from ._spline import build_pair_hermite_spline

if typing.TYPE_CHECKING:
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram


@dataclass(frozen=True)
class MEAMElementParams:
    """Single-element Baskes (1992) MEAM parameter set (eV, Angstrom)."""

    symbol: str
    ec: float  # Cohesive energy E_c [eV]
    re: float  # Equilibrium nearest-neighbor distance r_e [Angstrom]
    alpha: float  # Rose EOS dimensionless bulk-modulus parameter alpha
    A: float  # Embedding prefactor A
    beta0: float  # s-like atomic density decay
    beta1: float  # p-like atomic density decay
    beta2: float  # d-like atomic density decay
    beta3: float  # f-like atomic density decay
    t1: float  # l=1 angular weight
    t2: float  # l=2 angular weight
    t3: float  # l=3 angular weight
    z_ref: float  # Reference coordination Z (12 for FCC, 8 for BCC, 4 for diamond)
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
                symbol="Si",
                ec=4.63,
                re=2.35,
                alpha=4.87,
                A=1.00,
                beta0=4.4,
                beta1=5.5,
                beta2=5.5,
                beta3=5.5,
                t1=3.13,
                t2=4.47,
                t3=-1.80,
                z_ref=4.0,
            ),
        ),
        rcut=4.2,
        dr_cut=0.5,
    ),
    "cu": MEAMParams(
        elements=(
            MEAMElementParams(
                symbol="Cu",
                ec=3.54,
                re=2.56,
                alpha=5.11,
                A=1.07,
                beta0=3.63,
                beta1=2.20,
                beta2=6.00,
                beta3=2.20,
                t1=3.14,
                t2=2.49,
                t3=2.95,
                z_ref=12.0,
            ),
        ),
        rcut=4.5,
        dr_cut=0.5,
    ),
    "ni": MEAMParams(
        elements=(
            MEAMElementParams(
                symbol="Ni",
                ec=4.45,
                re=2.49,
                alpha=4.99,
                A=1.10,
                beta0=2.45,
                beta1=1.50,
                beta2=6.00,
                beta3=1.50,
                t1=3.57,
                t2=1.60,
                t3=3.70,
                z_ref=12.0,
            ),
        ),
        rcut=4.5,
        dr_cut=0.5,
    ),
    "fe": MEAMParams(
        elements=(
            MEAMElementParams(
                symbol="Fe",
                ec=4.29,
                re=2.48,
                alpha=5.07,
                A=0.56,
                beta0=4.15,
                beta1=1.00,
                beta2=1.00,
                beta3=1.00,
                t1=2.60,
                t2=1.80,
                t3=-7.20,
                z_ref=8.0,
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

    # Tabulate the 4 radial density curves + Rose EOS pair energy into an exact
    # (P*P*n_int, 4*2, 4) Hermite cubic spline (n_l=4, n_c=2) so GenerativeQC's
    # BssInlineEdge compiler pass absorbs the entire E-axis pass into a zero-HBM
    # CSR kernel (`csr_edge_fused=True`):
    #   l=0: [w0(r), e_pair_half(r)]
    #   l=1: [w1(r), w3(r)]          (ch 1 computes sum w3*u_a for -3/5 P3 subtraction)
    #   l=2: [w2(r), 0]              (trace w2 recovered via ux^2+uy^2+uz^2 == 1)
    #   l=3: [w3(r), 0]
    def _meam_radial_curves(ti: int, tj: int, r_pts: np.ndarray) -> np.ndarray:
        u_sw = np.clip((r_pts - r_on) / dr_cut, 0.0, 1.0)
        u_sw2 = u_sw * u_sw
        fc = np.where(
            r_pts < rcut,
            1.0 - (u_sw2 * u_sw) * (10.0 - 15.0 * u_sw + 6.0 * u_sw2),
            0.0,
        )
        xi_j = r_pts / float(re_s[tj]) - 1.0
        pref_j = fc * float(rho0_s[tj])
        w0 = pref_j * np.exp(-float(b0_s[tj]) * xi_j)
        w1 = pref_j * np.exp(-float(b1_s[tj]) * xi_j)
        w2 = pref_j * np.exp(-float(b2_s[tj]) * xi_j)
        w3 = pref_j * np.exp(-float(b3_s[tj]) * xi_j)

        xi_p = r_pts / float(re_p[ti, tj]) - 1.0
        astar = float(al_p[ti, tj]) * xi_p
        e_rose = -float(ec_p[ti, tj]) * (1.0 + astar) * np.exp(-astar)
        f_ref = (
            -float(a_p[ti, tj])
            * float(ec_p[ti, tj])
            * float(b0_p[ti, tj])
            * xi_p
            * np.exp(-float(b0_p[ti, tj]) * xi_p)
        )
        e_pair_half = 0.5 * fc * float(inv_z_p[ti, tj]) * (e_rose - f_ref)
        zeros = np.zeros_like(r_pts)
        return np.stack([w0, e_pair_half, w1, w3, w2, zeros, w3, zeros], axis=-1)

    rad_spline_np, off_d_np, off_s_np, inv_step_exact = build_pair_hermite_spline(
        _meam_radial_curves,
        species=sp,
        rcut=rcut,
        n_channels=8,
        edge_dtype=edge_dtype,
        spline_step=0.001,
        r_core=0.4,
    )
    l_map_meam = np.array(
        [0, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        dtype=np.int64,
    )

    def energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr = g.tracer
        dt = edge_dtype
        n_a, n_e = g.n_atoms, g.n_edges

        r = tr.sqrt(tr.sum(g.edge_vec * g.edge_vec, axis=-1) + 1e-24)
        if p_cnt > 1:
            r_pair = (
                r
                + tr.take(tr.asarray(off_d_np, dtype=dt), g.dst_type_e, axis=0)
                + tr.take(tr.asarray(off_s_np, dtype=dt), g.src_type_e, axis=0)
            )
        else:
            r_pair = r
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r
        ux2, uy2, uz2 = ux * ux, uy * uy, uz * uz
        ones_e = tr.pow(r, 0)

        b20 = tr.stack(
            [
                ones_e,
                ux,
                uy,
                uz,
                ux2,
                uy2,
                uz2,
                (s2 * ux) * uy,
                (s2 * ux) * uz,
                (s2 * uy) * uz,
                ux2 * ux,
                uy2 * uy,
                uz2 * uz,
                (s3 * ux2) * uy,
                (s3 * ux2) * uz,
                (s3 * uy2) * ux,
                (s3 * uy2) * uz,
                (s3 * uz2) * ux,
                (s3 * uz2) * uy,
                (s6 * ux) * uy * uz,
            ],
            axis=-1,
        )  # (E, 20)

        rad = tr.reshape(
            tr.cubic_spline_1d(
                r_pair,
                tr.asarray(rad_spline_np, dtype=dt),
                lower=0,
                inv_step=inv_step_exact,
            ),
            (n_e, 4, 2),
        )
        rad_m = tr.take(rad, tr.asarray(l_map_meam, dtype="int64"), axis=1)
        m_acc = tr.scatter_add(
            tr.zeros((n_a, 20, 2), dtype=dt),
            g.dst_idx,
            rad_m * tr.reshape(b20, (n_e, 20, 1)),
            axis=0,
        )

        rho0_i = m_acc[:, 0, 0]
        e_pair_i = m_acc[:, 0, 1]
        rho1_sq = tr.sum(m_acc[:, 1:4, 0] * m_acc[:, 1:4, 0], axis=-1)
        # Exact identity: ux^2 + uy^2 + uz^2 == 1 -> sum_j w2 == acc[4]+acc[5]+acc[6]
        tr_w2 = m_acc[:, 4, 0] + m_acc[:, 5, 0] + m_acc[:, 6, 0]
        rho2_sq = tr.sum(m_acc[:, 4:10, 0] * m_acc[:, 4:10, 0], axis=-1) - (
            1.0 / 3.0
        ) * (tr_w2 * tr_w2)
        rho3_sq = tr.sum(
            m_acc[:, 10:20, 0] * m_acc[:, 10:20, 0], axis=-1
        ) - 0.6 * tr.sum(m_acc[:, 1:4, 1] * m_acc[:, 1:4, 1], axis=-1)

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
        e_emb_i = tr.where(
            rhobar_norm > 1e-18, aec_i * rho_safe * tr.log(rho_safe), 0.0
        )

        atom_e = e_pair_i + e_emb_i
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
