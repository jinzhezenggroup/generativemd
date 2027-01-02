"""Exact O(E) Pure Array-API Vashishta 2-Body + 3-Body Ceramic/Glass Potential Frontend.

Implements Vashishta et al. (1990/2007, Phys. Rev. B 41, 12197; J. Appl. Phys. 101, 103515)
for covalent/ionic oxides, glasses, and semiconductors (``SiO2``, ``SiC``, ``InP``):

  - Shifted-force 2-body steric + screened Coulomb + screened charge-dipole + C6 dispersion:
      V_ij^(2)(r) = H_ij / r^eta_ij + (Z_i * Z_j * k_e / r) * exp(-r / lambda_1)
                    - (D_ij / r^4) * exp(-r / lambda_4) - W_ij / r^6.
  - 3-body bond-bending around central atom ``i``:
      V_i^(3) = sum_{j < k} B_{i,jk} * w_ij(r_ij) * w_ik(r_ik)
                * (cos(theta_jik) - c0)^2 / [1 + C * (cos(theta_jik) - c0)^2],
    lowered to **exact O(E)** via Legendre / real spherical-harmonic addition theorem
    (zero O(N * d^2) triplet enumeration!).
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
from ._spline import build_pair_hermite_spline, trace_csr_fused_pair_potential

if typing.TYPE_CHECKING:
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram

COULOMB_EV_ANG = 14.39964547842567


@dataclass(frozen=True)
class VashishtaTripletRule:
    """One active 3-body angular rule (center, nbr1, nbr2) in Vashishta potential."""

    center: str
    nbr1: str
    nbr2: str
    B: float  # 3-body strength [eV]
    gamma1: float  # radial exponential parameter for center-nbr1 [Angstrom]
    r0_1: float  # 3-body short-range cutoff for center-nbr1 [Angstrom]
    gamma2: float  # radial exponential parameter for center-nbr2 [Angstrom]
    r0_2: float  # 3-body short-range cutoff for center-nbr2 [Angstrom]
    cos_theta0: float
    C: float = 0.0  # Angular saturation parameter (>= 0)


@dataclass(frozen=True)
class VashishtaParams:
    """Multi-species Vashishta 2-body + 3-body parameter set (eV, Angstrom)."""

    species: tuple[str, ...]
    Z: np.ndarray  # (P,) effective charge [e]
    H: np.ndarray  # (P, P) steric repulsion [eV * A^eta]
    eta: np.ndarray  # (P, P) steric exponent
    D: np.ndarray  # (P, P) charge-dipole polarizability term [eV * A^4]
    W: np.ndarray  # (P, P) van der Waals C6 term [eV * A^6]
    lambda1: float  # Coulomb screening length [Angstrom]
    lambda4: float  # Charge-dipole screening length [Angstrom]
    rcut: float  # 2-body cutoff radius [Angstrom]
    triplets: tuple[VashishtaTripletRule, ...]


VASHISHTA_PRESETS: dict[str, VashishtaParams] = {
    # Vashishta, Kalia, Rino & Ebbsjo (1990), Phys. Rev. B 41, 12197 — SiO2 silica glass
    "sio2": VashishtaParams(
        species=("Si", "O"),
        Z=np.array([+1.60, -0.80], dtype=np.float64),
        H=np.array([[0.820, 163.92], [163.92, 742.30]], dtype=np.float64),
        eta=np.array([[11.0, 9.0], [9.0, 7.0]], dtype=np.float64),
        D=np.array([[0.0, 31.35], [31.35, 15.67]], dtype=np.float64),
        W=np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float64),
        lambda1=4.43,
        lambda4=2.50,
        rcut=5.50,
        triplets=(
            VashishtaTripletRule(
                "Si",
                "O",
                "O",
                B=2.15,
                gamma1=1.0,
                r0_1=2.60,
                gamma2=1.0,
                r0_2=2.60,
                cos_theta0=-1.0 / 3.0,
                C=5.0,
            ),
            VashishtaTripletRule(
                "O",
                "Si",
                "Si",
                B=4.99,
                gamma1=1.0,
                r0_1=2.60,
                gamma2=1.0,
                r0_2=2.60,
                cos_theta0=-0.777146,
                C=5.0,
            ),
        ),
    ),
    # Vashishta, Kalia, Nakano & Rino (2007), J. Appl. Phys. 101, 103515 — 3C-SiC
    "sic": VashishtaParams(
        species=("Si", "C"),
        Z=np.array([+1.201, -1.201], dtype=np.float64),
        H=np.array([[23.67291, 447.09026], [447.09026, 471.74538]], dtype=np.float64),
        eta=np.array([[7.0, 9.0], [9.0, 7.0]], dtype=np.float64),
        D=np.array([[2.1636, 1.0818], [1.0818, 0.0]], dtype=np.float64)
        * COULOMB_EV_ANG,
        W=np.array([[0.0, 61.4694], [61.4694, 0.0]], dtype=np.float64),
        lambda1=5.00,
        lambda4=3.00,
        rcut=7.35,
        triplets=(
            VashishtaTripletRule(
                "Si",
                "C",
                "C",
                B=9.003,
                gamma1=1.0,
                r0_1=2.90,
                gamma2=1.0,
                r0_2=2.90,
                cos_theta0=-1.0 / 3.0,
                C=5.0,
            ),
            VashishtaTripletRule(
                "C",
                "Si",
                "Si",
                B=9.003,
                gamma1=1.0,
                r0_1=2.90,
                gamma2=1.0,
                r0_2=2.90,
                cos_theta0=-1.0 / 3.0,
                C=5.0,
            ),
        ),
    ),
}


def _legendre_coeffs_vashishta_ang(c0: float, cap_c: float, lmax: int) -> np.ndarray:
    """Gauss-Legendre expansion of f(x) = (x - c0)^2 / (1 + C * (x - c0)^2) on [-1, 1]."""
    n_quad = max(64, 4 * lmax + 16)
    x, w = np.polynomial.legendre.leggauss(n_quad)
    dx2 = (x - c0) ** 2
    f_vals = dx2 / (1.0 + cap_c * dx2)
    P = np.zeros((lmax + 1, n_quad), dtype=np.float64)
    P[0] = 1.0
    if lmax >= 1:
        P[1] = x
    for l in range(2, lmax + 1):
        P[l] = ((2 * l - 1) * x * P[l - 1] - (l - 1) * P[l - 2]) / l
    return np.array(
        [0.5 * (2 * l + 1) * np.sum(w * f_vals * P[l]) for l in range(lmax + 1)],
        dtype=np.float64,
    )


def _v2_val_and_deriv(
    r: float,
    h: float,
    eta: float,
    zz_ke: float,
    d4: float,
    w6: float,
    inv_l1: float,
    inv_l4: float,
) -> tuple[float, float]:
    e1 = np.exp(-r * inv_l1)
    e4 = np.exp(-r * inv_l4)
    t_ster = h / (r**eta)
    t_coul = (zz_ke / r) * e1
    t_dip = -(d4 / (r**4)) * e4
    t_vdw = -w6 / (r**6)
    val = float(t_ster + t_coul + t_dip + t_vdw)
    der = float(
        -eta * t_ster / r
        - t_coul * (1.0 / r + inv_l1)
        - t_dip * (4.0 / r + inv_l4)
        - 6.0 * t_vdw / r
    )
    return val, der


def load_vashishta_params(source: str | Path | VashishtaParams) -> VashishtaParams:
    """Load Vashishta parameters from a preset name, JSON file, or dataclass."""
    if isinstance(source, VashishtaParams):
        return source
    key = str(source).strip().lower()
    if key in VASHISHTA_PRESETS:
        return VASHISHTA_PRESETS[key]
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    sp = tuple(str(s) for s in data["species"])
    p = len(sp)
    Z = np.asarray(data["Z"], dtype=np.float64).reshape(p)
    H = np.zeros((p, p), dtype=np.float64)
    eta = np.full((p, p), 7.0, dtype=np.float64)
    D = np.zeros((p, p), dtype=np.float64)
    W = np.zeros((p, p), dtype=np.float64)
    for pair_key, row in data["pairs"].items():
        s1, s2 = (tok.strip() for tok in pair_key.split("-", 1))
        i, j = sp.index(s1), sp.index(s2)
        for u, v in ((i, j), (j, i)):
            H[u, v] = float(row.get("H", 0.0))
            eta[u, v] = float(row.get("eta", 7.0))
            D[u, v] = float(row.get("D", 0.0))
            W[u, v] = float(row.get("W", 0.0))
    trips = tuple(VashishtaTripletRule(**tr_row) for tr_row in data.get("triplets", []))
    return VashishtaParams(
        species=sp,
        Z=Z,
        H=H,
        eta=eta,
        D=D,
        W=W,
        lambda1=float(data["lambda1"]),
        lambda4=float(data["lambda4"]),
        rcut=float(data["rcut"]),
        triplets=trips,
    )


def load_and_trace_vashishta(
    source: str | Path | VashishtaParams = "sio2",
    *,
    species: typing.Sequence[str] | None = None,
    lmax: int = 12,
    edge_dtype: str = "float64",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace exact O(E) Vashishta 2-body + 3-body potential into dynamic TensorIR."""
    params = load_vashishta_params(source)
    sp = tuple(species) if species is not None else params.species
    idx = [params.species.index(s) for s in sp]
    sub = np.ix_(idx, idx)
    rcut = float(params.rcut)
    inv_l1 = 1.0 / float(params.lambda1)
    inv_l4 = 1.0 / float(params.lambda4)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    z_sub = params.Z[idx]
    zz_ke_m = COULOMB_EV_ANG * z_sub[:, None] * z_sub[None, :]
    h_m = params.H[sub]
    eta_m = params.eta[sub]
    d_m = params.D[sub]
    w_m = params.W[sub]

    p_cnt = len(sp)
    v_rc_m = np.zeros((p_cnt, p_cnt), dtype=np.float64)
    dv_rc_m = np.zeros((p_cnt, p_cnt), dtype=np.float64)
    for i in range(p_cnt):
        for j in range(p_cnt):
            v_rc_m[i, j], dv_rc_m[i, j] = _v2_val_and_deriv(
                rcut,
                h_m[i, j],
                eta_m[i, j],
                zz_ke_m[i, j],
                d_m[i, j],
                w_m[i, j],
                inv_l1,
                inv_l4,
            )

    h_t = h_m.astype(np_dt)
    eta_t = eta_m.astype(np_dt)
    zz_t = zz_ke_m.astype(np_dt)
    d_t = d_m.astype(np_dt)
    w_t = w_m.astype(np_dt)
    vrc_t = v_rc_m.astype(np_dt)
    dvrc_t = dv_rc_m.astype(np_dt)

    active_rules = [
        rl
        for rl in params.triplets
        if (rl.center in sp and rl.nbr1 in sp and rl.nbr2 in sp)
    ]

    # Fast exact single-scatter path when all 3-body rules are symmetric (nbr1==nbr2,
    # r0_1==r0_2, gamma1==gamma2) with disjoint central species (covers SiO2, SiC, etc.):
    # tabulates [0.5*v2_sf(r), w_3b(r)] into one 2-channel cubic_spline_1d and packs
    # all 2-body + 3-body moments into ONE (E, C_sh+2) scatter_add.
    can_fuse_rules = bool(active_rules) and (
        len({rl.center for rl in active_rules}) == len(active_rules)
        and all(
            rl.nbr1 == rl.nbr2 and rl.r0_1 == rl.r0_2 and rl.gamma1 == rl.gamma2
            for rl in active_rules
        )
    )

    if can_fuse_rules:
        c_sh = (lmax + 1) ** 2
        rule_by_center = {sp.index(rl.center): rl for rl in active_rules}
        cw_species_np = np.zeros((p_cnt, c_sh), dtype=np.float64)
        half_b_np = np.zeros(p_cnt, dtype=np.float64)
        half_b_fself_np = np.zeros(p_cnt, dtype=np.float64)
        for ic, rl in rule_by_center.items():
            a_l = _legendre_coeffs_vashishta_ang(rl.cos_theta0, rl.C, lmax)
            cw_species_np[ic] = np.concatenate(
                [np.full(2 * l + 1, a_l[l], dtype=np.float64) for l in range(lmax + 1)]
            )
            dx1_2 = (1.0 - rl.cos_theta0) ** 2
            f_self = float(dx1_2 / (1.0 + rl.C * dx1_2))
            half_b_np[ic] = 0.5 * rl.B
            half_b_fself_np[ic] = 0.5 * rl.B * f_self

        def _vash_curves(ti: int, tj: int, r_pts: np.ndarray) -> np.ndarray:
            r_s = np.maximum(r_pts, 1e-6)
            v2_raw = (
                h_m[ti, tj] / (r_s ** eta_m[ti, tj])
                + (zz_ke_m[ti, tj] / r_s) * np.exp(-r_s * inv_l1)
                - (d_m[ti, tj] / (r_s**4)) * np.exp(-r_s * inv_l4)
                - w_m[ti, tj] / (r_s**6)
            )
            v2_sf = v2_raw - v_rc_m[ti, tj] - (r_s - rcut) * dv_rc_m[ti, tj]
            e2_half = np.where(r_pts < rcut, 0.5 * v2_sf, 0.0)
            rl_c = rule_by_center.get(ti)
            if rl_c is not None and sp[tj] == rl_c.nbr1:
                denom = np.minimum(r_pts - rl_c.r0_1, -1e-4)
                w3 = np.where(
                    r_pts < (rl_c.r0_1 - 1e-4), np.exp(rl_c.gamma1 / denom), 0.0
                )
            else:
                w3 = np.zeros_like(r_pts)
            return np.stack([e2_half, w3], axis=-1)

        rad_spl_np, off_d_np, off_s_np, inv_step_exact = build_pair_hermite_spline(
            _vash_curves,
            species=sp,
            rcut=rcut,
            n_channels=2,
            edge_dtype=edge_dtype,
            spline_step=0.004,
            r_core=0.35,
        )
        cw_species_t = cw_species_np.astype(np_dt)
        half_b_t = half_b_np.astype(np_dt)
        half_b_fself_t = half_b_fself_np.astype(np_dt)

        def energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
            tr = g.tracer
            dt = edge_dtype
            r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
            r = tr.sqrt(tr.maximum(r2, 1e-12))
            inv_r = 1.0 / r
            r_pair = (
                tr.clip(r, 0.0, rcut + 0.008)
                + tr.take(tr.asarray(off_d_np, dtype=dt), g.dst_type_e, axis=0)
                + tr.take(tr.asarray(off_s_np, dtype=dt), g.src_type_e, axis=0)
            )
            rad_e = tr.cubic_spline_1d(
                r_pair,
                tr.asarray(rad_spl_np, dtype=dt),
                lower=0,
                inv_step=inv_step_exact,
            )  # (E, 2): [0.5 * v2_sf, w_3b]
            e2_half = rad_e[:, 0]
            w_e = rad_e[:, 1]

            ux = g.edge_vec[:, 0] * inv_r
            uy = g.edge_vec[:, 1] * inv_r
            uz = g.edge_vec[:, 2] * inv_r
            basis = _real_sph_harm_basis(tr, ux, uy, uz, lmax)
            z_sh = _stack_channels(tr, [ch for row in basis for ch in row])  # (E, c_sh)

            # Single packed scatter_add for 2-body energy, self-pair sum, and all 3-body moments
            packed_e = tr.concat(
                [e2_half[:, None], (w_e * w_e)[:, None], z_sh * w_e[:, None]],
                axis=-1,
            )  # (E, c_sh + 2)
            acc_n = tr.scatter_add(
                tr.zeros((g.n_atoms, c_sh + 2), dtype=dt), g.dst_idx, packed_e, axis=0
            )
            e2_i = acc_n[:, 0]
            self_i = acc_n[:, 1]
            m_i = acc_n[:, 2 : 2 + c_sh]
            cw_i = tr.take(tr.asarray(cw_species_t, dtype=dt), g.dst_type, axis=0)
            hb_i = tr.take(tr.asarray(half_b_t, dtype=dt), g.dst_type, axis=0)
            hbs_i = tr.take(tr.asarray(half_b_fself_t, dtype=dt), g.dst_type, axis=0)
            atom_e = e2_i + hb_i * tr.sum((m_i * m_i) * cw_i, axis=-1) - hbs_i * self_i
            return tr.sum(atom_e), atom_e

        return trace_edge_mlip(
            energy_fn,
            rcut=rcut,
            species=sp,
            architecture="classical-vashishta",
            edge_dtype=edge_dtype,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
            include_src_idx=False,
        )

    def energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr = g.tracer
        dt = edge_dtype
        pidx = [(0, g.dst_type_e), (1, g.src_type_e)]
        h_e = tr.indexed_select(tr.asarray(h_t, dtype=dt), pidx)
        eta_e = tr.indexed_select(tr.asarray(eta_t, dtype=dt), pidx)
        zz_e = tr.indexed_select(tr.asarray(zz_t, dtype=dt), pidx)
        d_e = tr.indexed_select(tr.asarray(d_t, dtype=dt), pidx)
        w_e = tr.indexed_select(tr.asarray(w_t, dtype=dt), pidx)
        vrc_e = tr.indexed_select(tr.asarray(vrc_t, dtype=dt), pidx)
        dvrc_e = tr.indexed_select(tr.asarray(dvrc_t, dtype=dt), pidx)

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r2_s = tr.maximum(r2, 1e-12)
        r = tr.sqrt(r2_s)
        inv_r = 1.0 / r
        r4 = r2_s * r2_s
        r6 = r4 * r2_s

        v2_raw = (
            h_e * tr.exp(-eta_e * tr.log(r))
            + (zz_e * inv_r) * tr.exp(-r * inv_l1)
            - (d_e / r4) * tr.exp(-r * inv_l4)
            - w_e / r6
        )
        # Shifted-force 2-body truncation at rcut (LAMMPS pair_vashishta convention)
        v2_sf = v2_raw - vrc_e - (r - rcut) * dvrc_e
        v2_edge = tr.where(r2 < (rcut * rcut), v2_sf, 0.0)
        atom_e = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, 0.5 * v2_edge, axis=0
        )

        if active_rules:
            ux = g.edge_vec[:, 0] * inv_r
            uy = g.edge_vec[:, 1] * inv_r
            uz = g.edge_vec[:, 2] * inv_r
            basis = _real_sph_harm_basis(tr, ux, uy, uz, lmax)
            z_sh = _stack_channels(tr, [ch for row in basis for ch in row])  # (E, C_sh)
            c_sh = (lmax + 1) ** 2

            for rl in active_rules:
                ic = sp.index(rl.center)
                in1 = sp.index(rl.nbr1)
                in2 = sp.index(rl.nbr2)
                a_l = _legendre_coeffs_vashishta_ang(rl.cos_theta0, rl.C, lmax)
                cw_np = np.concatenate(
                    [
                        np.full(2 * l + 1, a_l[l], dtype=np.float64)
                        for l in range(lmax + 1)
                    ]
                ).astype(np_dt)
                cw = tr.asarray(cw_np, dtype=dt)
                dx1_2 = (1.0 - rl.cos_theta0) ** 2
                f_self = float(dx1_2 / (1.0 + rl.C * dx1_2))

                mask_c = np.zeros(p_cnt, dtype=np_dt)
                mask_c[ic] = 1.0
                mc_e = tr.take(tr.asarray(mask_c, dtype=dt), g.dst_type_e, axis=0)

                mask_n1 = np.zeros(p_cnt, dtype=np_dt)
                mask_n1[in1] = 1.0
                mn1_e = tr.take(tr.asarray(mask_n1, dtype=dt), g.src_type_e, axis=0)
                denom1 = tr.minimum(r - rl.r0_1, -1e-4)
                w_e1 = tr.where(
                    r < (rl.r0_1 - 1e-4), mc_e * mn1_e * tr.exp(rl.gamma1 / denom1), 0.0
                )
                m1_node = tr.scatter_add(
                    tr.zeros((g.n_atoms, c_sh), dtype=dt),
                    g.dst_idx,
                    z_sh * w_e1[:, None],
                    axis=0,
                )

                if in1 == in2 and rl.r0_1 == rl.r0_2 and rl.gamma1 == rl.gamma2:
                    quad_i = tr.sum((m1_node * m1_node) * cw[None, :], axis=-1)
                    self_i = tr.scatter_add(
                        tr.zeros((g.n_atoms,), dtype=dt),
                        g.dst_idx,
                        (w_e1 * w_e1) * f_self,
                        axis=0,
                    )
                    atom_e = atom_e + (0.5 * rl.B) * (quad_i - self_i)
                else:
                    mask_n2 = np.zeros(p_cnt, dtype=np_dt)
                    mask_n2[in2] = 1.0
                    mn2_e = tr.take(tr.asarray(mask_n2, dtype=dt), g.src_type_e, axis=0)
                    denom2 = tr.minimum(r - rl.r0_2, -1e-4)
                    w_e2 = tr.where(
                        r < (rl.r0_2 - 1e-4),
                        mc_e * mn2_e * tr.exp(rl.gamma2 / denom2),
                        0.0,
                    )
                    m2_node = tr.scatter_add(
                        tr.zeros((g.n_atoms, c_sh), dtype=dt),
                        g.dst_idx,
                        z_sh * w_e2[:, None],
                        axis=0,
                    )
                    quad_i = tr.sum((m1_node * m2_node) * cw[None, :], axis=-1)
                    atom_e = atom_e + rl.B * quad_i

        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="classical-vashishta",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
    )


def load_and_trace_vashishta_2b(
    source: str | Path | VashishtaParams = "sio2",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float64",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace ONLY the long-range 2-body Vashishta term via zero-HBM CSR spline fusion."""
    params = load_vashishta_params(source)
    sp = tuple(species) if species is not None else params.species
    idx = [params.species.index(s) for s in sp]
    sub = np.ix_(idx, idx)
    rcut = float(params.rcut)
    inv_l1 = 1.0 / float(params.lambda1)
    inv_l4 = 1.0 / float(params.lambda4)
    z_sub = params.Z[idx]
    zz_ke_m = COULOMB_EV_ANG * z_sub[:, None] * z_sub[None, :]
    h_m = params.H[sub]
    eta_m = params.eta[sub]
    d_m = params.D[sub]
    w_m = params.W[sub]

    p_cnt = len(sp)
    v_rc_m = np.zeros((p_cnt, p_cnt), dtype=np.float64)
    dv_rc_m = np.zeros((p_cnt, p_cnt), dtype=np.float64)
    for i in range(p_cnt):
        for j in range(p_cnt):
            v_rc_m[i, j], dv_rc_m[i, j] = _v2_val_and_deriv(
                rcut,
                h_m[i, j],
                eta_m[i, j],
                zz_ke_m[i, j],
                d_m[i, j],
                w_m[i, j],
                inv_l1,
                inv_l4,
            )

    def _pair_e_half(ti: int, tj: int, r_pts: np.ndarray) -> np.ndarray:
        r_s = np.maximum(r_pts, 1e-6)
        v2_raw = (
            h_m[ti, tj] / (r_s ** eta_m[ti, tj])
            + (zz_ke_m[ti, tj] / r_s) * np.exp(-r_s * inv_l1)
            - (d_m[ti, tj] / (r_s**4)) * np.exp(-r_s * inv_l4)
            - w_m[ti, tj] / (r_s**6)
        )
        v2_sf = v2_raw - v_rc_m[ti, tj] - (r_s - rcut) * dv_rc_m[ti, tj]
        return np.where(r_pts < rcut, 0.5 * v2_sf, 0.0)

    return trace_csr_fused_pair_potential(
        _pair_e_half,
        species=sp,
        rcut=rcut,
        architecture="classical-vashishta-2b",
        edge_dtype=edge_dtype,
        spline_step=0.004,
        r_core=0.35,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )


def load_and_trace_vashishta_3b(
    source: str | Path | VashishtaParams = "sio2",
    *,
    species: typing.Sequence[str] | None = None,
    lmax: int = 12,
    edge_dtype: str = "float64",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace ONLY the short-range 3-body Vashishta bond-bending term at rcut = max(r0) (~18x fewer edges)."""
    params = load_vashishta_params(source)
    sp = tuple(species) if species is not None else params.species
    p_cnt = len(sp)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    active_rules = [
        rl
        for rl in params.triplets
        if (rl.center in sp and rl.nbr1 in sp and rl.nbr2 in sp)
    ]
    if not active_rules:
        raise ValueError(f"No active 3-body Vashishta rules for species {sp}")

    rcut_3b = max(max(float(rl.r0_1), float(rl.r0_2)) for rl in active_rules)
    c_sh = (lmax + 1) ** 2

    can_fuse_rules = len({rl.center for rl in active_rules}) == len(
        active_rules
    ) and all(
        rl.nbr1 == rl.nbr2 and rl.r0_1 == rl.r0_2 and rl.gamma1 == rl.gamma2
        for rl in active_rules
    )

    if can_fuse_rules:
        rule_by_center = {sp.index(rl.center): rl for rl in active_rules}
        cw_species_np = np.zeros((p_cnt, c_sh), dtype=np.float64)
        half_b_np = np.zeros(p_cnt, dtype=np.float64)
        half_b_fself_np = np.zeros(p_cnt, dtype=np.float64)
        for ic, rl in rule_by_center.items():
            a_l = _legendre_coeffs_vashishta_ang(rl.cos_theta0, rl.C, lmax)
            cw_species_np[ic] = np.concatenate(
                [np.full(2 * l + 1, a_l[l], dtype=np.float64) for l in range(lmax + 1)]
            )
            dx1_2 = (1.0 - rl.cos_theta0) ** 2
            f_self = float(dx1_2 / (1.0 + rl.C * dx1_2))
            half_b_np[ic] = 0.5 * rl.B
            half_b_fself_np[ic] = 0.5 * rl.B * f_self

        def _w3_curve(ti: int, tj: int, r_pts: np.ndarray) -> np.ndarray:
            rl_c = rule_by_center.get(ti)
            if rl_c is not None and sp[tj] == rl_c.nbr1:
                denom = np.minimum(r_pts - rl_c.r0_1, -1e-4)
                w3 = np.where(
                    r_pts < (rl_c.r0_1 - 1e-4), np.exp(rl_c.gamma1 / denom), 0.0
                )
            else:
                w3 = np.zeros_like(r_pts)
            return np.stack([w3 * w3, w3], axis=-1)

        w3_spl_np, off_d_np, off_s_np, inv_step_exact = build_pair_hermite_spline(
            _w3_curve,
            species=sp,
            rcut=rcut_3b,
            n_channels=2,
            edge_dtype=edge_dtype,
            spline_step=0.002,
            r_core=0.35,
        )
        cw_species_t = cw_species_np.astype(np_dt)
        half_b_t = half_b_np.astype(np_dt)
        half_b_fself_t = half_b_fself_np.astype(np_dt)
        l_map_np = np.array([0] + [1] * c_sh, dtype=np.int64)

        def energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
            tr = g.tracer
            dt = edge_dtype
            r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
            r = tr.sqrt(r2 + 1e-24)
            inv_r = 1.0 / r
            r_pair = (
                r
                + tr.take(tr.asarray(off_d_np, dtype=dt), g.dst_type_e, axis=0)
                + tr.take(tr.asarray(off_s_np, dtype=dt), g.src_type_e, axis=0)
            )
            # 2-channel radial spline [w^2, w] + BilinearSplineScatter (M=1+c_sh, C=1)
            # activates wide-M zero-HBM bss_inline_edge_fused CSR + CUDA Graph lowering!
            rad_e = tr.cubic_spline_1d(
                r_pair,
                tr.asarray(w3_spl_np, dtype=dt),
                lower=0,
                inv_step=inv_step_exact,
            )
            ux = g.edge_vec[:, 0] * inv_r
            uy = g.edge_vec[:, 1] * inv_r
            uz = g.edge_vec[:, 2] * inv_r
            one = ux * 0.0 + 1.0
            basis = _real_sph_harm_basis(tr, ux, uy, uz, lmax)
            basis_e = _stack_channels(tr, [one, *[ch for row in basis for ch in row]])
            rad_m = tr.take(
                tr.reshape(rad_e, (g.n_edges, 2, 1)),
                tr.asarray(l_map_np, dtype="int64"),
                axis=1,
            )
            payload_e = rad_m * tr.reshape(basis_e, (g.n_edges, c_sh + 1, 1))
            acc_n = tr.scatter_add(
                tr.zeros((g.n_atoms, c_sh + 1, 1), dtype=dt),
                g.dst_idx,
                payload_e,
                axis=0,
            )[:, :, 0]
            self_i = acc_n[:, 0]
            m_i = acc_n[:, 1 : 1 + c_sh]
            cw_i = tr.take(tr.asarray(cw_species_t, dtype=dt), g.dst_type, axis=0)
            hb_i = tr.take(tr.asarray(half_b_t, dtype=dt), g.dst_type, axis=0)
            hbs_i = tr.take(tr.asarray(half_b_fself_t, dtype=dt), g.dst_type, axis=0)
            atom_e = hb_i * tr.sum((m_i * m_i) * cw_i, axis=-1) - hbs_i * self_i
            return tr.sum(atom_e), atom_e

        return trace_edge_mlip(
            energy_fn,
            rcut=rcut_3b,
            species=sp,
            architecture="classical-vashishta-3b",
            edge_dtype=edge_dtype,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
            include_src_idx=False,
        )

    def energy_fn_gen(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr = g.tracer
        dt = edge_dtype
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-12))
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r
        basis = _real_sph_harm_basis(tr, ux, uy, uz, lmax)
        z_sh = _stack_channels(tr, [ch for row in basis for ch in row])
        atom_e = tr.zeros((g.n_atoms,), dtype=dt)
        for rl in active_rules:
            ic, in1, in2 = sp.index(rl.center), sp.index(rl.nbr1), sp.index(rl.nbr2)
            a_l = _legendre_coeffs_vashishta_ang(rl.cos_theta0, rl.C, lmax)
            cw_np = np.concatenate(
                [np.full(2 * l + 1, a_l[l], dtype=np.float64) for l in range(lmax + 1)]
            ).astype(np_dt)
            cw = tr.asarray(cw_np, dtype=dt)
            dx1_2 = (1.0 - rl.cos_theta0) ** 2
            f_self = float(dx1_2 / (1.0 + rl.C * dx1_2))
            mask_c = np.zeros(p_cnt, dtype=np_dt)
            mask_c[ic] = 1.0
            mc_e = tr.take(tr.asarray(mask_c, dtype=dt), g.dst_type_e, axis=0)
            mask_n1 = np.zeros(p_cnt, dtype=np_dt)
            mask_n1[in1] = 1.0
            mn1_e = tr.take(tr.asarray(mask_n1, dtype=dt), g.src_type_e, axis=0)
            denom1 = tr.minimum(r - rl.r0_1, -1e-4)
            w_e1 = tr.where(
                r < (rl.r0_1 - 1e-4), mc_e * mn1_e * tr.exp(rl.gamma1 / denom1), 0.0
            )
            m1_node = tr.scatter_add(
                tr.zeros((g.n_atoms, c_sh), dtype=dt),
                g.dst_idx,
                z_sh * w_e1[:, None],
                axis=0,
            )
            if in1 == in2 and rl.r0_1 == rl.r0_2 and rl.gamma1 == rl.gamma2:
                quad_i = tr.sum((m1_node * m1_node) * cw[None, :], axis=-1)
                self_i = tr.scatter_add(
                    tr.zeros((g.n_atoms,), dtype=dt),
                    g.dst_idx,
                    (w_e1 * w_e1) * f_self,
                    axis=0,
                )
                atom_e = atom_e + (0.5 * rl.B) * (quad_i - self_i)
            else:
                mask_n2 = np.zeros(p_cnt, dtype=np_dt)
                mask_n2[in2] = 1.0
                mn2_e = tr.take(tr.asarray(mask_n2, dtype=dt), g.src_type_e, axis=0)
                denom2 = tr.minimum(r - rl.r0_2, -1e-4)
                w_e2 = tr.where(
                    r < (rl.r0_2 - 1e-4), mc_e * mn2_e * tr.exp(rl.gamma2 / denom2), 0.0
                )
                m2_node = tr.scatter_add(
                    tr.zeros((g.n_atoms, c_sh), dtype=dt),
                    g.dst_idx,
                    z_sh * w_e2[:, None],
                    axis=0,
                )
                atom_e = atom_e + rl.B * tr.sum(
                    (m1_node * m2_node) * cw[None, :], axis=-1
                )
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn_gen,
        rcut=rcut_3b,
        species=sp,
        architecture="classical-vashishta-3b",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
    )
