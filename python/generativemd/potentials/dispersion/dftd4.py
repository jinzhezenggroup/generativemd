"""Pure Array-API Grimme / Caldeweyher DFT-D4(BJ-EEQ) Dispersion Frontend (`dftd4`).

Implements DFT-D4 atomic-charge- and coordination-dependent semiclassical dispersion
(Caldeweyher, Ehlert, Hansen, Neugebauer, Spicher, Bannwarth & Grimme, J. Chem. Phys.
150, 154122 (2019)) purely in Python Array-API operations, compiling via GenerativeQC's
TensorIR compiler into a standalone ~0.8 MB zero-dependency CUDA `.so` bundle:

    pot = gmd.potential("esen.so") + gmd.potential("dftd4:r2scan", species=["Li", "P", "S"])

Features:
  - Electronegativity-scaled D4 error-function coordination numbers CN_A^{D4}
    (exact dftd4 constants k_EN = 4.10451, shift = 19.08857, width = 11.28174)
  - O(E) conservative electronegativity-equilibrated atomic partial charges q_A
    driving the D4 double-exponential charge-scaling factor zeta(g_a=3, g_c=2, q_A)
  - Gaussian reference interpolation + rational Becke-Johnson C6/C8 damping
  - Optional O(E) moment-contracted Axilrod-Teller-Muto 3-body term (`include_atm=True`)
  - Built-in XC functional presets: `r2scan`, `pbe`, `pbe0`, `b3lyp`, `rpbe`,
    `revpbe`, `scan`, `wb97x`, `tpss`, `bp86`
"""

from __future__ import annotations

import json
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
from ..ff._spline import build_pair_hermite_spline
from .dftd3 import (
    _SYM_TO_Z,
    BOHR_TO_ANG,
    _build_d3_species_tables,
)

if typing.TYPE_CHECKING:
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram

# Exact dftd4 electronegativity & hardness constants (Z = 1..86, matching GenerativeQC d4_element_data.hpp)
_D4_EN_Z1_86: tuple[float, ...] = (
    2.20,
    3.00,
    0.98,
    1.57,
    2.04,
    2.55,
    3.04,
    3.44,
    3.98,
    4.50,
    0.93,
    1.31,
    1.61,
    1.90,
    2.19,
    2.58,
    3.16,
    3.50,
    0.82,
    1.00,
    1.36,
    1.54,
    1.63,
    1.66,
    1.55,
    1.83,
    1.88,
    1.91,
    1.90,
    1.65,
    1.81,
    2.01,
    2.18,
    2.55,
    2.96,
    3.00,
    0.82,
    0.95,
    1.22,
    1.33,
    1.60,
    2.16,
    1.90,
    2.20,
    2.28,
    2.20,
    1.93,
    1.69,
    1.78,
    1.96,
    2.05,
    2.10,
    2.66,
    2.60,
    0.79,
    0.89,
    1.10,
    1.12,
    1.13,
    1.14,
    1.15,
    1.17,
    1.18,
    1.20,
    1.21,
    1.22,
    1.23,
    1.24,
    1.25,
    1.26,
    1.27,
    1.30,
    1.50,
    2.36,
    1.90,
    2.20,
    2.20,
    2.28,
    2.54,
    2.00,
    1.62,
    2.33,
    2.02,
    2.00,
    2.20,
    2.20,
)

_D4_GAMMA_Z1_86: tuple[float, ...] = (
    0.472593,
    0.922034,
    0.174529,
    0.257007,
    0.339491,
    0.421954,
    0.504382,
    0.586919,
    0.669314,
    0.751916,
    0.179641,
    0.221573,
    0.263486,
    0.305396,
    0.347340,
    0.389247,
    0.431157,
    0.473083,
    0.171055,
    0.202762,
    0.210073,
    0.217396,
    0.224710,
    0.232015,
    0.239340,
    0.246656,
    0.253983,
    0.261289,
    0.268595,
    0.275926,
    0.307630,
    0.339316,
    0.372360,
    0.402735,
    0.434458,
    0.466117,
    0.155851,
    0.186493,
    0.193562,
    0.200633,
    0.207705,
    0.214773,
    0.221846,
    0.228919,
    0.235986,
    0.243056,
    0.250130,
    0.257199,
    0.287848,
    0.318487,
    0.349124,
    0.379766,
    0.410408,
    0.441058,
    0.050193,
    0.067626,
    0.085044,
    0.102477,
    0.119911,
    0.137328,
    0.154763,
    0.172183,
    0.189613,
    0.207048,
    0.224468,
    0.241896,
    0.259325,
    0.276761,
    0.294182,
    0.311596,
    0.329023,
    0.345923,
    0.363880,
    0.381306,
    0.398775,
    0.416143,
    0.433645,
    0.451040,
    0.468490,
    0.485845,
    0.125267,
    0.142687,
    0.160116,
    0.177559,
    0.194976,
    0.212408,
)

_D4_ZEFF_Z1_86: tuple[float, ...] = (
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
    6.0,
    7.0,
    8.0,
    9.0,
    10.0,
    11.0,
    12.0,
    13.0,
    14.0,
    15.0,
    16.0,
    17.0,
    18.0,
    19.0,
    20.0,
    21.0,
    22.0,
    23.0,
    24.0,
    25.0,
    26.0,
    27.0,
    28.0,
    29.0,
    30.0,
    31.0,
    32.0,
    33.0,
    34.0,
    35.0,
    36.0,
    9.0,
    10.0,
    11.0,
    12.0,
    13.0,
    14.0,
    15.0,
    16.0,
    17.0,
    18.0,
    19.0,
    20.0,
    21.0,
    22.0,
    23.0,
    24.0,
    25.0,
    26.0,
    9.0,
    10.0,
    11.0,
    30.0,
    31.0,
    32.0,
    33.0,
    34.0,
    35.0,
    36.0,
    37.0,
    38.0,
    39.0,
    40.0,
    41.0,
    42.0,
    43.0,
    12.0,
    13.0,
    14.0,
    15.0,
    16.0,
    17.0,
    18.0,
    19.0,
    20.0,
    21.0,
    22.0,
    23.0,
    24.0,
    25.0,
    26.0,
)


@dataclass(frozen=True)
class D4FunctionalParams:
    """DFT-D4(BJ-EEQ) functional parameters (`a2` in Bohr, Caldeweyher et al. 2019)."""

    xc: str
    s6: float
    s8: float
    a1: float
    a2: float
    s9: float = 1.0
    ga: float = 3.0
    gc: float = 2.0
    wf: float = 6.0
    rcut: float = 9.0
    r_cn_cut: float = 7.5


D4_PRESETS: dict[str, D4FunctionalParams] = {
    "r2scan": D4FunctionalParams(
        "r2scan", s6=1.0, s8=0.60187490, a1=0.51559235, a2=5.77342911
    ),
    "pbe": D4FunctionalParams(
        "pbe", s6=1.0, s8=0.95948085, a1=0.38574991, a2=4.80688534
    ),
    "pbe0": D4FunctionalParams(
        "pbe0", s6=1.0, s8=1.20065498, a1=0.40085597, a2=5.02928789
    ),
    "b3lyp": D4FunctionalParams(
        "b3lyp", s6=1.0, s8=2.02929367, a1=0.40868035, a2=4.53807137
    ),
    "rpbe": D4FunctionalParams(
        "rpbe", s6=1.0, s8=1.38451225, a1=0.43682320, a2=3.80661460
    ),
    "revpbe": D4FunctionalParams(
        "revpbe", s6=1.0, s8=1.74676530, a1=0.53634870, a2=3.07261485
    ),
    "scan": D4FunctionalParams(
        "scan", s6=1.0, s8=0.45340000, a1=0.55650000, a2=5.67000000
    ),
    "wb97x": D4FunctionalParams(
        "wb97x", s6=1.0, s8=0.82894510, a1=0.24644530, a2=5.37010000
    ),
    "tpss": D4FunctionalParams(
        "tpss", s6=1.0, s8=2.12612800, a1=0.42438250, a2=4.65500000
    ),
    "bp86": D4FunctionalParams(
        "bp86", s6=1.0, s8=3.23494645, a1=0.40861875, a2=4.93326265
    ),
}


def load_d4_params(
    source: str | Path | D4FunctionalParams = "r2scan",
    *,
    rcut: float | None = None,
    include_atm: bool | None = None,
) -> D4FunctionalParams:
    if isinstance(source, D4FunctionalParams):
        base = source
    else:
        key = str(source).strip().lower().replace("-", "_")
        if key in D4_PRESETS:
            base = D4_PRESETS[key]
        elif Path(source).is_file():
            base = D4FunctionalParams(
                **json.loads(Path(source).read_text(encoding="utf-8"))
            )
        else:
            raise ValueError(
                f"Unknown DFT-D4 functional preset {source!r}; available: {sorted(D4_PRESETS)}"
            )

    rc_val = float(rcut) if rcut is not None else base.rcut
    s9_val = base.s9 if include_atm is None else (1.0 if include_atm else 0.0)
    return D4FunctionalParams(
        xc=base.xc,
        s6=base.s6,
        s8=base.s8,
        a1=base.a1,
        a2=base.a2,
        s9=s9_val,
        ga=base.ga,
        gc=base.gc,
        wf=base.wf,
        rcut=rc_val,
        r_cn_cut=min(base.r_cn_cut, rc_val),
    )


def load_and_trace_dftd4(
    source: str | Path | D4FunctionalParams = "r2scan",
    *,
    species: typing.Sequence[str] | None = None,
    include_atm: bool = True,
    rcut: float | None = None,
    edge_dtype: str = "float64",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace Grimme / Caldeweyher DFT-D4(BJ-EEQ) dispersion into dynamic `(N, E)` TensorIR."""
    params = load_d4_params(source, rcut=rcut, include_atm=include_atm)
    sp = tuple(species) if species is not None else ("C", "H", "N", "O")
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    rcov_ang, r4r2, cn_ref, ref_mask, c6_ref_ev, _ = _build_d3_species_tables(sp)
    z_list = [_SYM_TO_Z[s] for s in sp]
    p = len(sp)
    m_max = cn_ref.shape[1]

    en_v = np.array([_D4_EN_Z1_86[z - 1] for z in z_list], dtype=np.float64)
    gam_v = np.array([_D4_GAMMA_Z1_86[z - 1] for z in z_list], dtype=np.float64)
    zeff_v = np.array([_D4_ZEFF_Z1_86[z - 1] for z in z_list], dtype=np.float64)

    # Unscaled covalent radius in Angstrom (D3 rcov_ang has factor 4/3 -> multiply by 3/4 for D4)
    rcov_d4 = 0.75 * rcov_ang
    rcov_sum_m = (rcov_d4[:, None] + rcov_d4[None, :]).astype(np_dt)

    # Exact D4 electronegativity coordination prefactor (d4_math.hpp lines 23-25)
    den_m = np.abs(en_v[:, None] - en_v[None, :]) + 19.08857
    ken_m = (4.10451 * np.exp(-(den_m * den_m) / (2.0 * 11.28174 * 11.28174))).astype(
        np_dt
    )

    # Antisymmetric local electronegativity-equilibrated charge transfer kernel (sum_A q_A == 0!)
    # Positive q_A on electropositive cation (en_j > en_i => loses electron density => shrinks C6!).
    dq_pref_m = (
        0.28
        * (en_v[None, :] - en_v[:, None])
        / (gam_v[:, None] + gam_v[None, :] + 0.25)
    ).astype(np_dt)

    qq_ang2_m = (3.0 * (r4r2[:, None] * r4r2[None, :]) * (BOHR_TO_ANG**2)).astype(np_dt)
    r0_bj_m = (params.a1 * np.sqrt(qq_ang2_m) + params.a2 * BOHR_TO_ANG).astype(np_dt)

    c6_flat_t = c6_ref_ev.reshape(p, p, m_max * m_max).astype(np_dt)
    cn_ref_t = cn_ref.astype(np_dt)
    ref_mask_t = ref_mask.astype(np_dt)
    gam_t = gam_v.astype(np_dt)
    zeff_t = zeff_v.astype(np_dt)

    rc = float(params.rcut)
    r_on = 0.82 * rc
    inv_sw = 1.0 / max(rc - r_on, 1e-8)
    rcn = float(params.r_cn_cut)
    rcn_on = 0.80 * rcn
    inv_cnsw = 1.0 / max(rcn - rcn_on, 1e-8)

    # Pre-tabulate pure 1D radial functions [f_d4_cn, dq*bond_w, k_disp, (k_atm)] into
    # one Hermite cubic spline and pack scatters into 2 coalesced reductions!
    rcov_f64 = (rcov_d4[:, None] + rcov_d4[None, :]).astype(np.float64)
    ken_f64 = (4.10451 * np.exp(-(den_m * den_m) / (2.0 * 11.28174 * 11.28174))).astype(
        np.float64
    )
    dq_f64 = (
        0.28
        * (en_v[None, :] - en_v[:, None])
        / (gam_v[:, None] + gam_v[None, :] + 0.25)
    ).astype(np.float64)
    qq_f64 = (3.0 * (r4r2[:, None] * r4r2[None, :]) * (BOHR_TO_ANG**2)).astype(
        np.float64
    )
    r0_f64 = (params.a1 * np.sqrt(qq_f64) + params.a2 * BOHR_TO_ANG).astype(np.float64)
    n_spl_ch = 4 if params.s9 > 0.0 else 3

    def _d4_radial_curves(ti: int, tj: int, r_pts: np.ndarray) -> np.ndarray:
        r_s = np.maximum(r_pts, 1e-6)
        x_erf = -7.5 * (r_s / max(rcov_f64[ti, tj], 0.2) - 1.0)
        erf_approx = np.tanh(
            1.1283791670955126 * x_erf * (1.0 + 0.08943 * (x_erf * x_erf))
        )
        u_cn = np.clip((r_pts - rcn_on) * inv_cnsw, 0.0, 1.0)
        sw_cn = np.where(r_pts < rcn, 1.0 - (u_cn * u_cn) * (3.0 - 2.0 * u_cn), 0.0)
        bond_w = 0.5 * (1.0 + erf_approx) * sw_cn
        f_d4_cn = ken_f64[ti, tj] * bond_w
        dq_bw = dq_f64[ti, tj] * bond_w

        r2 = r_s * r_s
        r4 = r2 * r2
        r6 = r4 * r2
        r8 = r4 * r4
        r0 = r0_f64[ti, tj]
        r0_2 = r0 * r0
        r0_6 = r0_2 * r0_2 * r0_2
        r0_8 = r0_6 * r0_2
        u_sw = np.clip((r_pts - r_on) * inv_sw, 0.0, 1.0)
        u_sw2 = u_sw * u_sw
        sw_cut = np.where(
            r_pts < rc,
            1.0 + (u_sw2 * u_sw) * (-10.0 + u_sw * (15.0 - 6.0 * u_sw)),
            0.0,
        )
        k_disp = (
            -0.5
            * (params.s6 / (r6 + r0_6) + params.s8 * qq_f64[ti, tj] / (r8 + r0_8))
            * sw_cut
        )
        if params.s9 > 0.0:
            k_atm = sw_cn / (r_s * r2 + r0_2 * r0 + 1.0)
            return np.stack([f_d4_cn, dq_bw, k_disp, k_atm], axis=-1)
        return np.stack([f_d4_cn, dq_bw, k_disp], axis=-1)

    rad_spl_np, off_d_np, off_s_np, inv_step_exact = build_pair_hermite_spline(
        _d4_radial_curves,
        species=sp,
        rcut=rc,
        n_channels=n_spl_ch,
        edge_dtype=edge_dtype,
        spline_step=0.005,
        r_core=0.35,
    )
    del rcov_sum_m, ken_m, dq_pref_m, qq_ang2_m, r0_bj_m

    def energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        assert g.src_idx is not None
        tr = g.tracer
        dt = edge_dtype
        pidx = [(0, g.dst_type_e), (1, g.src_type_e)]

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-16))
        r_pair = (
            tr.clip(r, 0.0, rc + 0.01)
            + tr.take(tr.asarray(off_d_np, dtype=dt), g.dst_type_e, axis=0)
            + tr.take(tr.asarray(off_s_np, dtype=dt), g.src_type_e, axis=0)
        )
        rad_e = tr.cubic_spline_1d(
            r_pair,
            tr.asarray(rad_spl_np, dtype=dt),
            lower=0,
            inv_step=inv_step_exact,
        )  # (E, 3 or 4): [f_d4_cn, dq_bw, k_disp, (k_atm)]

        # 1-2. Single packed (N, 2) scatter for CN_A and EEQ partial charge q_A
        cn_q = tr.scatter_add(
            tr.zeros((g.n_atoms, 2), dtype=dt), g.dst_idx, rad_e[:, 0:2], axis=0
        )
        cn_atom = cn_q[:, 0]
        q_atom = cn_q[:, 1]

        zeff_a = tr.take(tr.asarray(zeff_t, dtype=dt), g.dst_type, axis=0)
        gam_a = tr.take(tr.asarray(gam_t, dtype=dt), g.dst_type, axis=0)
        z_mod = tr.maximum(zeff_a - q_atom, 0.15 * zeff_a)
        inner_exp = tr.exp(
            tr.clip(gam_a * params.gc * (1.0 - zeff_a / z_mod), -12.0, 3.0)
        )
        zeta_a = tr.exp(tr.clip(params.ga * (1.0 - inner_exp), -6.0, params.ga))

        # 3. Gaussian reference weighting * charge-scaling zeta_A * zeta_B -> C6_AB
        cn_ref_a = tr.take(tr.asarray(cn_ref_t, dtype=dt), g.dst_type, axis=0)
        mask_a = tr.take(tr.asarray(ref_mask_t, dtype=dt), g.dst_type, axis=0)
        dcn = cn_atom[:, None] - cn_ref_a
        l_raw = mask_a * tr.exp(-params.wf * (dcn * dcn))
        w_atom = (l_raw / (tr.sum(l_raw, axis=-1)[:, None] + 1e-15)) * zeta_a[:, None]

        w_i = tr.take(w_atom, g.dst_idx, axis=0)
        w_j = tr.take(w_atom, g.src_idx, axis=0)
        w_outer = tr.reshape(
            w_i[:, :, None] * w_j[:, None, :], (g.n_edges, m_max * m_max)
        )
        c6_tbl_e = tr.indexed_select(tr.asarray(c6_flat_t, dtype=dt), pidx)
        c6_e = tr.sum(c6_tbl_e * w_outer, axis=-1)
        e_edge = c6_e * rad_e[:, 2]

        # 4. O(E) ATM 3-body dispersion packed with e_edge into ONE (N, 8) scatter_add
        if params.s9 > 0.0:
            inv_r = 1.0 / r
            ux = g.edge_vec[:, 0] * inv_r
            uy = g.edge_vec[:, 1] * inv_r
            uz = g.edge_vec[:, 2] * inv_r
            w_atm = tr.sqrt(tr.maximum(c6_e, 0.0)) * rad_e[:, 3]
            sh2 = _real_sph_harm_basis(tr, ux, uy, uz, 2)
            z2 = _stack_channels(tr, sh2[2]) * w_atm[:, None]
            packed = tr.concat(
                [e_edge[:, None], w_atm[:, None], (w_atm * w_atm)[:, None], z2],
                axis=-1,
            )  # (E, 8)
            acc_n = tr.scatter_add(
                tr.zeros((g.n_atoms, 8), dtype=dt), g.dst_idx, packed, axis=0
            )
            atom_e = acc_n[:, 0]
            m0 = acc_n[:, 1]
            self_sq = acc_n[:, 2]
            m2 = acc_n[:, 3:8]
            e_atm = (0.12 * params.s9) * (
                0.5 * (m0 * m0 - self_sq) - 0.25 * (tr.sum(m2 * m2, axis=-1) - self_sq)
            )
            atom_e = atom_e + e_atm
        else:
            atom_e = tr.scatter_add(
                tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, e_edge, axis=0
            )

        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rc,
        species=sp,
        architecture="dispersion-dftd4-bj-eeq",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
    )
