"""End-to-end verification of GenerativeMD's 9 new empirical potential frontends
(bringing the Array-API zoo to 27 families) and biomolecular/polymer classical force-field
extensions (holonomic SETTLE & RATTLE constraints, CHARMM36m Urey-Bradley / Harmonic Improper /
2D CMAP, and Class-II COMPASS/PCFF 9-6 LJ + 6th-power mixing + quartic bonds + bond-angle cross).
"""

from __future__ import annotations

import importlib.metadata
import math
from typing import TYPE_CHECKING

import generativemd as gmd
import numpy as np
import pytest
from _capabilities import (
    has_core_lib as _has_core_lib,
)
from _capabilities import (
    has_cuda_gpu_and_compiler as _has_gpu,
)
from _capabilities import (
    has_generative_compiler as _has_gqc,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Any


def _build_edges(
    pos: np.ndarray, types: np.ndarray, rcut: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(pos)
    ev, dst, src, dte, ste = [], [], [], [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = pos[j] - pos[i]
            if float(np.linalg.norm(d)) < rcut:
                ev.append(d)
                dst.append(i)
                src.append(j)
                dte.append(int(types[i]))
                ste.append(int(types[j]))
    return (
        np.asarray(ev, dtype=np.float64).reshape(-1, 3),
        np.asarray(dst, dtype=np.int64),
        np.asarray(src, dtype=np.int64),
        np.asarray(dte, dtype=np.int64),
        np.asarray(ste, dtype=np.int64),
    )


def _eval_traced(
    traced: Any,
    pos: np.ndarray,
    types: np.ndarray,
    rcut: float,
    *,
    need_src: bool = False,
) -> tuple[float, np.ndarray]:
    from generative_compiler.tensor import execute

    ev, dst, src, dte, ste = _build_edges(pos, types, rcut)
    feeds = dict(traced.weight_feeds)
    feeds.update(
        {
            "edge_vec": ev,
            "dst_idx": dst,
            "dst_type": types.astype(np.int64),
            "dst_type_e": dte,
            "src_type_e": ste,
            "bar_energy": np.array(1.0, dtype=np.float64),
        }
    )
    if need_src:
        feeds["src_idx"] = src
    res = execute(traced.program, feeds)
    out = res.outputs if hasattr(res, "outputs") else res
    e = float(np.asarray(out["energy"]).reshape(-1)[0])
    eg = np.asarray(out["edge_grad"], dtype=np.float64)
    f = np.zeros_like(pos)
    np.add.at(f, dst, eg)
    np.add.at(f, src, -eg)
    return e, f


def _trace_and_assert_fd_forces(
    label: str,
    loader: Callable[..., Any],
    source: str,
    pos: np.ndarray,
    types: np.ndarray,
    *,
    need_src: bool = False,
    tol: float = 2e-6,
    **loader_kwargs: Any,
) -> tuple[float, np.ndarray]:
    # Verify default (4, 12) dynamic symbolic trace first, then trace at exact (N, E)
    # extents for static TensorIR reference interpreter verification.
    _tr0, sp0 = loader(source, edge_dtype="float64", **loader_kwargs)
    assert "energy" in _tr0.program.outputs and "edge_grad" in _tr0.program.outputs
    n_e = len(_build_edges(pos, types, sp0.rcut)[1])
    traced, spec = loader(
        source,
        edge_dtype="float64",
        trace_n_atoms=len(pos),
        trace_n_edges=n_e,
        **loader_kwargs,
    )
    e0, f_ad = _eval_traced(traced, pos, types, spec.rcut, need_src=need_src)
    # Conservation of total linear momentum (translational invariance)
    assert float(np.max(np.abs(np.sum(f_ad, axis=0)))) < 1e-11, (
        f"{label} violates net force == 0"
    )
    eps = 1e-5
    f_fd = np.zeros_like(pos)
    for i in range(len(pos)):
        for c in range(3):
            pp = pos.copy()
            pm = pos.copy()
            pp[i, c] += eps
            pm[i, c] -= eps
            ep, _ = _eval_traced(traced, pp, types, spec.rcut, need_src=need_src)
            em, _ = _eval_traced(traced, pm, types, spec.rcut, need_src=need_src)
            f_fd[i, c] = -(ep - em) / (2.0 * eps)
    max_err = float(np.max(np.abs(f_ad - f_fd)))
    assert max_err < tol, f"{label} FD force mismatch: max_err={max_err:.3e} >= {tol}"
    return e0, f_ad


# ============================================================================
# 1. Pure-Python Registry, Topology, Constraint Conversion, & Parser Checks
# ============================================================================
def test_canonical_19_potential_registry_and_topology_constraint_builder(
    tmp_path: Path,
) -> None:
    """Verify 1-to-1 canonical 19 built-in potential frontends across mlip/ff/dispersion & constraints."""
    assert len(gmd.potentials.POTENTIAL_MODULES) == 19
    assert len(gmd.potentials.MLIP_MODULES) == 2
    assert len(gmd.potentials.FF_MODULES) == 15
    assert len(gmd.potentials.DISPERSION_MODULES) == 2
    expected_canonical = {
        # 2 native Array-API MLIPs (potentials.mlip); PyTorch & JAX MLIPs use torch_potential / jax_potential
        "deepmd",
        "nep",
        # 15 Empirical / Many-Body / Reactive FFs (potentials.ff)
        "born_mayer_tt",
        "buckingham",
        "eam",
        "eam_fs",
        "lj",
        "meam",
        "mie",
        "morse",
        "reaxff",
        "rebo",
        "sw",
        "tersoff",
        "vashishta",
        "yukawa",
        "zbl",
        # 2 Semiclassical DFT Dispersion Corrections (potentials.dispersion)
        "dftd3",
        "dftd4",
    }
    assert set(gmd.potentials.POTENTIAL_MODULES) == expected_canonical

    eps = {
        ep.name
        for ep in importlib.metadata.entry_points(
            group="generative_compiler.mlip.frontends"
        )
        if ep.value.startswith("generativemd.")
    }
    # Strict 1-to-1 canonical registry: zero duplicate DeePMD or legacy alias entry points
    assert eps == expected_canonical

    # Build a water + methane system and verify `apply_constraints("water" / "h-bonds" / "all-bonds")`
    # Water (0:O, 1:H, 2:H) + Ethane-like fragment (3:C, 4:C, 5:H, 6:H)
    th_spce = math.radians(109.47)
    topo = gmd.Topology(
        bond_atoms=np.array([[0, 1], [0, 2], [3, 4], [3, 5], [4, 6]], dtype=np.int32),
        bond_params=np.array(
            [[45.0, 1.0], [45.0, 1.0], [30.0, 1.53], [35.0, 1.09], [35.0, 1.09]],
            dtype=np.float64,
        ),
        angle_atoms=np.array([[1, 0, 2], [5, 3, 4]], dtype=np.int32),
        angle_params=np.array([[4.0, th_spce], [3.5, 1.91]], dtype=np.float64),
    )
    sys = gmd.System(
        symbols=["O", "H", "H", "C", "C", "H", "H"],
        positions=np.zeros((7, 3), dtype=np.float64),
        box=(20.0, 20.0, 20.0),
        topology=topo,
    )

    s_wat = sys.copy().apply_constraints("water")
    assert s_wat.topology is not None
    assert s_wat.topology.n_settle == 1
    assert tuple(s_wat.topology.settle_atoms[0]) == (0, 1, 2)
    assert math.isclose(s_wat.topology.settle_params[0, 0], 1.0, rel_tol=1e-12)
    assert math.isclose(
        s_wat.topology.settle_params[0, 1], 2.0 * math.sin(0.5 * th_spce), rel_tol=1e-12
    )
    assert s_wat.topology.n_bonds == 3  # C-C and 2x C-H remain harmonic
    assert s_wat.topology.n_angles == 1  # H-O-H spring removed, H-C-C kept
    assert s_wat.topology.n_constraints == 0

    s_hb = sys.copy().apply_constraints("h-bonds")
    assert s_hb.topology is not None
    assert s_hb.topology.n_settle == 1
    assert s_hb.topology.n_bonds == 1  # only C-C remains harmonic
    assert s_hb.topology.n_constraints == 2  # 2x C-H moved to RATTLE

    s_all = sys.copy().apply_constraints("all-bonds")
    assert s_all.topology is not None
    assert s_all.topology.n_settle == 1
    assert s_all.topology.n_bonds == 0
    assert s_all.topology.n_constraints == 3  # C-C + 2x C-H in RATTLE

    # Test GROMACS `[ angles ]` fn=5 (Urey-Bradley), `[ dihedrals ]` fn=2 (Harmonic Improper),
    # and `[ settles ]` parser
    gro_file = tmp_path / "charmm_wat.gro"
    top_file = tmp_path / "charmm_wat.top"
    gro_file.write_text(
        "CHARMM test\n"
        "7\n"
        "    1PEP     C1    1   0.500   0.500   0.500\n"
        "    1PEP     C2    2   0.650   0.500   0.500\n"
        "    1PEP     O1    3   0.720   0.610   0.500\n"
        "    1PEP     N1    4   0.710   0.380   0.520\n"
        "    2SOL     OW    5   1.200   1.200   1.200\n"
        "    2SOL    HW1    6   1.296   1.200   1.200\n"
        "    2SOL    HW2    7   1.176   1.293   1.200\n"
        "   2.50000   2.50000   2.50000\n",
        encoding="utf-8",
    )
    top_file.write_text(
        "[ defaults ]\n"
        "1 2 yes 0.5 0.833333\n"
        "[ atomtypes ]\n"
        "CT 12.011 0.0 A 0.340 0.45\n"
        "O  15.999 0.0 A 0.300 0.71\n"
        "N  14.007 0.0 A 0.325 0.71\n"
        "OW 15.999 0.0 A 0.3166 0.65\n"
        "HW  1.008 0.0 A 0.0000 0.00\n"
        "[ moleculetype ]\n"
        "PEP 3\n"
        "[ atoms ]\n"
        "1 CT 1 PEP C1 1  0.10 12.011\n"
        "2 CT 1 PEP C2 1  0.40 12.011\n"
        "3 O  1 PEP O1 1 -0.50 15.999\n"
        "4 N  1 PEP N1 1  0.00 14.007\n"
        "[ bonds ]\n"
        "1 2 1 0.152 250000.0\n"
        "2 3 1 0.123 500000.0\n"
        "2 4 1 0.133 400000.0\n"
        "[ angles ]\n"
        "1 2 3 5 120.5 650.0 0.240 42000.0\n"
        "[ dihedrals ]\n"
        "2 1 3 4 2 0.0 380.0\n"
        "[ moleculetype ]\n"
        "SOL 2\n"
        "[ atoms ]\n"
        "1 OW 2 SOL OW  1 -0.8476 15.999\n"
        "2 HW 2 SOL HW1 1  0.4238  1.008\n"
        "3 HW 2 SOL HW2 1  0.4238  1.008\n"
        "[ settles ]\n"
        "1 1 0.1000 0.1632993\n"
        "[ molecules ]\n"
        "PEP 1\n"
        "SOL 1\n",
        encoding="utf-8",
    )
    gmx_sys = gmd.read_gromacs(gro_file, top_file)
    assert gmx_sys.topology is not None
    assert gmx_sys.topology.n_urey_bradley == 1
    assert tuple(gmx_sys.topology.ub_atoms[0]) == (0, 2)
    assert gmx_sys.topology.n_impropers == 1
    assert gmx_sys.topology.n_settle == 1
    assert tuple(gmx_sys.topology.settle_atoms[0]) == (4, 5, 6)

    # Test DMFF / OpenMM XML `<CMAPTorsionForce>` loader
    xml_cmap = """
    <ForceField>
      <AtomTypes>
        <Type name="C" class="C" element="C" mass="12.011"/>
        <Type name="N" class="N" element="N" mass="14.007"/>
        <Type name="CA" class="CA" element="C" mass="12.011"/>
      </AtomTypes>
      <CMAPTorsionForce>
        <Map>
          0.0 1.0 0.5 -0.5
          1.0 2.0 0.0 -1.0
          0.5 0.0 -1.5 0.2
          -0.5 -1.0 0.2 0.8
        </Map>
        <Torsion map="0" type1="C" type2="N" type3="CA" type4="C" type5="N"/>
      </CMAPTorsionForce>
    </ForceField>
    """
    dmff_sys = gmd.load_dmff_xml(
        xml_cmap,
        symbols=["C", "N", "CA", "C", "N"],
        atom_types=["C", "N", "CA", "C", "N"],
        positions=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.33, 0.0, 0.0],
                [2.0, 1.2, 0.0],
                [3.4, 1.2, 0.4],
                [4.2, 2.2, 0.1],
            ]
        ),
        bonds=[(0, 1), (1, 2), (2, 3), (3, 4)],
        box=(20.0, 20.0, 20.0),
    )
    assert dmff_sys.topology is not None
    assert dmff_sys.topology.n_cmaps == 1
    assert dmff_sys.topology.cmap_grid_dim == 4
    assert tuple(dmff_sys.topology.cmap_atoms[0]) == (0, 1, 2, 3, 1, 2, 3, 4, 0)


# ============================================================================
# 2. All 9 New Array-API Empirical Potentials: FD Forces & O(N*d^2) Parity
# ============================================================================
def _bruteforce_meam(pos: np.ndarray, key: str) -> float:
    from generativemd.potentials.ff.meam import MEAM_PRESETS

    params = MEAM_PRESETS[key]
    el = params.elements[0]
    rcut = params.rcut
    dr_cut = params.dr_cut
    r_on = rcut - dr_cut
    n = len(pos)

    def fc(r: float) -> float:
        if r >= rcut:
            return 0.0
        u = min(max((r - r_on) / dr_cut, 0.0), 1.0)
        return 1.0 - (u**3) * (10.0 - 15.0 * u + 6.0 * u * u)

    etot = 0.0
    for i in range(n):
        nbrs = []
        e_pair_i = 0.0
        for j in range(n):
            if i == j:
                continue
            d = pos[j] - pos[i]
            r = float(np.linalg.norm(d))
            if r >= rcut:
                continue
            f_ij = fc(r)
            xi = r / el.re - 1.0
            astar = el.alpha * xi
            e_rose = -el.ec * (1.0 + astar) * math.exp(-astar)
            f_ref = -el.A * el.ec * el.beta0 * xi * math.exp(-el.beta0 * xi)
            e_pair_i += 0.5 * f_ij * (2.0 / el.z_ref) * (e_rose - f_ref)
            nbrs.append((r, d / r, f_ij))

        rho0 = 0.0
        for r, _, f_ij in nbrs:
            rho0 += f_ij * el.rho0 * math.exp(-el.beta0 * (r / el.re - 1.0))

        # Direct O(N * d^2) Baskes double loop over neighbor pairs (j, k) around i!
        rho1_sq = 0.0
        rho2_sq = 0.0
        rho3_sq = 0.0
        for rj, uj, fj in nbrs:
            xij = rj / el.re - 1.0
            wj1 = fj * el.rho0 * math.exp(-el.beta1 * xij)
            wj2 = fj * el.rho0 * math.exp(-el.beta2 * xij)
            wj3 = fj * el.rho0 * math.exp(-el.beta3 * xij)
            for rk, uk, fk in nbrs:
                xik = rk / el.re - 1.0
                wk1 = fk * el.rho0 * math.exp(-el.beta1 * xik)
                wk2 = fk * el.rho0 * math.exp(-el.beta2 * xik)
                wk3 = fk * el.rho0 * math.exp(-el.beta3 * xik)
                c = float(np.dot(uj, uk))
                rho1_sq += wj1 * wk1 * c
                rho2_sq += wj2 * wk2 * (c * c - 1.0 / 3.0)
                rho3_sq += wj3 * wk3 * (c * c * c - 0.6 * c)

        gamma = (el.t1 * rho1_sq + el.t2 * rho2_sq + el.t3 * rho3_sq) / (
            rho0 * rho0 + 1e-20
        )
        g_shape = 2.0 / (1.0 + math.exp(min(max(-gamma, -40.0), 40.0)))
        rhobar = (rho0 * g_shape) / (el.z_ref * el.rho0)
        e_emb = (el.A * el.ec * rhobar * math.log(rhobar)) if rhobar > 1e-18 else 0.0
        etot += e_pair_i + e_emb
    return etot


def _bruteforce_vashishta(pos: np.ndarray, types: np.ndarray, key: str) -> float:
    from generativemd.potentials.ff.vashishta import (
        COULOMB_EV_ANG,
        VASHISHTA_PRESETS,
        _v2_val_and_deriv,
    )

    p = VASHISHTA_PRESETS[key]
    inv_l1 = 1.0 / p.lambda1
    inv_l4 = 1.0 / p.lambda4
    n = len(pos)
    e2 = 0.0
    for i in range(n):
        ti = int(types[i])
        for j in range(n):
            if i == j:
                continue
            tj = int(types[j])
            r = float(np.linalg.norm(pos[j] - pos[i]))
            if r >= p.rcut:
                continue
            zz = COULOMB_EV_ANG * float(p.Z[ti] * p.Z[tj])
            vr, _ = _v2_val_and_deriv(
                r,
                p.H[ti, tj],
                p.eta[ti, tj],
                zz,
                p.D[ti, tj],
                p.W[ti, tj],
                inv_l1,
                inv_l4,
            )
            vrc, dvrc = _v2_val_and_deriv(
                p.rcut,
                p.H[ti, tj],
                p.eta[ti, tj],
                zz,
                p.D[ti, tj],
                p.W[ti, tj],
                inv_l1,
                inv_l4,
            )
            e2 += 0.5 * (vr - vrc - (r - p.rcut) * dvrc)

    e3 = 0.0
    for rl in p.triplets:
        ic = p.species.index(rl.center)
        in1 = p.species.index(rl.nbr1)
        in2 = p.species.index(rl.nbr2)
        for i in range(n):
            if int(types[i]) != ic:
                continue
            for j in range(n):
                if j == i or int(types[j]) != in1:
                    continue
                vj = pos[j] - pos[i]
                rj = float(np.linalg.norm(vj))
                if rj >= rl.r0_1 - 1e-4:
                    continue
                wj = math.exp(rl.gamma1 / (rj - rl.r0_1))
                for k in range(n):
                    if k == i or k == j or int(types[k]) != in2:
                        continue
                    if (
                        in1 == in2
                        and rl.r0_1 == rl.r0_2
                        and rl.gamma1 == rl.gamma2
                        and k < j
                    ):
                        continue
                    vk = pos[k] - pos[i]
                    rk = float(np.linalg.norm(vk))
                    if rk >= rl.r0_2 - 1e-4:
                        continue
                    wk = math.exp(rl.gamma2 / (rk - rl.r0_2))
                    c = float(np.dot(vj / rj, vk / rk))
                    dc2 = (c - rl.cos_theta0) ** 2
                    e3 += rl.B * wj * wk * (dc2 / (1.0 + rl.C * dc2))
    return e2 + e3


def _bruteforce_rebo(pos: np.ndarray, types: np.ndarray, key: str) -> float:
    from generativemd.potentials.ff.rebo import REBO_PRESETS, _brenner_gc_eval

    p = REBO_PRESETS[key]
    n = len(pos)

    def fc_cov(ti: int, tj: int, r: float) -> float:
        d0, d1 = float(p.dmin[ti, tj]), float(p.dmax[ti, tj])
        if r >= d1:
            return 0.0
        if r <= d0:
            return 1.0
        return 0.5 * (1.0 + math.cos(math.pi * (r - d0) / (d1 - d0)))

    etot = 0.0
    for i in range(n):
        ti = int(types[i])
        for j in range(n):
            if i == j:
                continue
            tj = int(types[j])
            rij_v = pos[j] - pos[i]
            r = float(np.linalg.norm(rij_v))
            if r >= p.rcut:
                continue
            fc = fc_cov(ti, tj, r)
            e_cov = 0.0
            if fc > 0.0:
                uij = rij_v / r
                g_ij = 0.0
                for k in range(n):
                    if k in (i, j):
                        continue
                    tk = int(types[k])
                    rik_v = pos[k] - pos[i]
                    rik = float(np.linalg.norm(rik_v))
                    f_ik = fc_cov(ti, tk, rik)
                    if f_ik > 0.0:
                        c = float(np.dot(uij, rik_v / rik))
                        g_ij += f_ik * float(_brenner_gc_eval(np.array([c]))[0])

                uji = -uij
                g_ji = 0.0
                for k in range(n):
                    if k in (i, j):
                        continue
                    tk = int(types[k])
                    rjk_v = pos[k] - pos[j]
                    rjk = float(np.linalg.norm(rjk_v))
                    f_jk = fc_cov(tj, tk, rjk)
                    if f_jk > 0.0:
                        c = float(np.dot(uji, rjk_v / rjk))
                        g_ji += f_jk * float(_brenner_gc_eval(np.array([c]))[0])

                b_bar = 0.5 * (
                    1.0 / math.sqrt(1.0 + max(g_ij, 0.0))
                    + 1.0 / math.sqrt(1.0 + max(g_ji, 0.0))
                )
                v_rep = (
                    (1.0 + p.Q[ti, tj] / r)
                    * p.A[ti, tj]
                    * math.exp(-p.alpha[ti, tj] * r)
                )
                v_att = (
                    p.B1[ti, tj] * math.exp(-p.beta1[ti, tj] * r)
                    + p.B2[ti, tj] * math.exp(-p.beta2[ti, tj] * r)
                    + p.B3[ti, tj] * math.exp(-p.beta3[ti, tj] * r)
                )
                e_cov = 0.5 * fc * (v_rep - b_bar * v_att)

            e_lj = 0.0
            if p.include_lj:
                s_noncov = 1.0 - fc * fc * (3.0 - 2.0 * fc)
                u_in = min(max((r - float(p.dmax[ti, tj])) / 0.80, 0.0), 1.0)
                s_in = u_in * u_in * (3.0 - 2.0 * u_in)
                if s_in > 0.0:
                    feps = 4.0 * float(p.lj_eps[ti, tj])
                    sig2 = float(p.lj_sig[ti, tj] ** 2)
                    sr6 = (sig2 / (r * r)) ** 3
                    sc6 = (sig2 / (p.rcut * p.rcut)) ** 3
                    e_lj = (
                        0.5
                        * s_noncov
                        * s_in
                        * (feps * (sr6 * sr6 - sr6) - feps * (sc6 * sc6 - sc6))
                    )
            etot += e_cov + e_lj
    return etot


@pytest.mark.skipif(not _has_gqc(), reason="Requires GenerativeQC Array-API compiler")
def test_all_9_new_empirical_potentials_fd_forces_and_bruteforce_parity() -> None:
    """Verify TensorIR tracing, exact FD forces (<2e-6 eV/A), and O(N*d^2) reference parity."""
    from generativemd.potentials.ff.buckingham import load_and_trace_buckingham
    from generativemd.potentials.ff.eam_fs import load_and_trace_eam_fs
    from generativemd.potentials.ff.meam import load_and_trace_meam
    from generativemd.potentials.ff.mie import load_and_trace_mie
    from generativemd.potentials.ff.morse import load_and_trace_morse
    from generativemd.potentials.ff.rebo import load_and_trace_rebo
    from generativemd.potentials.ff.vashishta import load_and_trace_vashishta
    from generativemd.potentials.ff.yukawa import load_and_trace_yukawa
    from generativemd.potentials.ff.zbl import load_and_trace_zbl

    rng = np.random.default_rng(2026)

    # 1. ZBL 118-element screened nuclear repulsion (Si-C-W high-energy collision cluster)
    pos_zbl = np.array(
        [[0.0, 0.0, 0.0], [1.15, 0.2, -0.1], [0.4, 1.45, 0.3], [1.85, 1.2, 0.5]],
        dtype=np.float64,
    )
    t_zbl = np.array([0, 1, 2, 0], dtype=np.int64)
    _trace_and_assert_fd_forces(
        "ZBL(Si,C,W)",
        load_and_trace_zbl,
        "zbl",
        pos_zbl,
        t_zbl,
        species=("Si", "C", "W"),
        r_inner=1.2,
        rcut=2.2,
    )

    # 2. Buckingham / Born-Mayer-Huggins (BKS SiO2 + Tosi-Fumi NaCl)
    pos_ox = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.62, 0.1, 0.0],
            [-0.5, 1.55, 0.2],
            [1.8, 1.9, 1.1],
            [3.1, 0.4, 0.7],
        ],
        dtype=np.float64,
    )
    t_ox = np.array([0, 1, 1, 0, 1], dtype=np.int64)
    for preset in ("sio2_bks", "nacl"):
        _trace_and_assert_fd_forces(
            f"Buckingham({preset})", load_and_trace_buckingham, preset, pos_ox, t_ox
        )

    # 3. Morse metal cluster (Cu)
    pos_m = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.52, 0.0, 0.0],
            [1.26, 2.18, 0.0],
            [1.26, 0.73, 2.06],
            [3.7, 1.9, 1.1],
        ],
        dtype=np.float64,
    ) + rng.normal(0.0, 0.06, size=(5, 3))
    t_m = np.zeros(len(pos_m), dtype=np.int64)
    _trace_and_assert_fd_forces("Morse(Cu)", load_and_trace_morse, "cu", pos_m, t_m)

    # 4. Generalized Mie (gamma_r, gamma_a): SAFT-gamma CO2 (23-6.66) & Class-II 9-6
    pos_mie = np.array(
        [[0.0, 0.0, 0.0], [3.85, 0.1, -0.2], [1.9, 3.4, 0.3], [2.1, 1.3, 3.3]],
        dtype=np.float64,
    )
    t_mie = np.zeros(len(pos_mie), dtype=np.int64)
    for preset in ("co2_saft", "lj96_ar"):
        _trace_and_assert_fd_forces(
            f"Mie({preset})", load_and_trace_mie, preset, pos_mie, t_mie
        )

    # 5. Yukawa / Debye-Hueckel screened Coulomb
    _trace_and_assert_fd_forces(
        "Yukawa", load_and_trace_yukawa, "dusty_plasma", pos_mie, t_mie
    )

    # 6. Finnis-Sinclair EAM (`fe` BCC & `cu_sc` Sutton-Chen)
    for preset in ("fe", "cu_sc"):
        _trace_and_assert_fd_forces(
            f"EAM-FS({preset})", load_and_trace_eam_fs, preset, pos_m, t_m
        )

    # 7. Exact O(E) Angular MEAM (`si` & `cu`) — FD forces + O(N*d^2) brute-force parity (<1e-12 eV!)
    pos_si = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.36, 1.36, 1.36],
            [2.72, 2.72, 0.0],
            [2.72, 0.0, 2.72],
            [0.0, 2.72, 2.72],
            [1.40, 3.95, 1.32],
        ],
        dtype=np.float64,
    ) + rng.normal(0.0, 0.07, size=(6, 3))
    t_si = np.zeros(len(pos_si), dtype=np.int64)
    e_meam_si, _ = _trace_and_assert_fd_forces(
        "MEAM(Si)", load_and_trace_meam, "si", pos_si, t_si
    )
    e_meam_si_ref = _bruteforce_meam(pos_si, "si")
    assert abs(e_meam_si - e_meam_si_ref) < 1e-11, (
        f"MEAM Si O(E)={e_meam_si} vs ref={e_meam_si_ref}"
    )

    e_meam_cu, _ = _trace_and_assert_fd_forces(
        "MEAM(Cu)", load_and_trace_meam, "cu", pos_m, t_m
    )
    e_meam_cu_ref = _bruteforce_meam(pos_m, "cu")
    assert abs(e_meam_cu - e_meam_cu_ref) < 1e-11, (
        f"MEAM Cu O(E)={e_meam_cu} vs ref={e_meam_cu_ref}"
    )

    # 8. Exact O(E) Vashishta 2+3-body (`sio2` & `sic`) — FD forces + O(N*d^2) reference parity
    pos_sio2 = np.array(
        [
            [0.0, 0.0, 0.0],  # Si
            [1.61, 0.05, 0.02],  # O
            [-0.54, 1.52, 0.04],  # O
            [-0.52, -0.76, 1.31],  # O
            [-0.55, -0.74, -1.32],  # O
            [2.85, 1.05, 0.15],  # Si
        ],
        dtype=np.float64,
    )
    t_sio2 = np.array([0, 1, 1, 1, 1, 0], dtype=np.int64)
    e_vash, f_vash = _trace_and_assert_fd_forces(
        "Vashishta(SiO2)", load_and_trace_vashishta, "sio2", pos_sio2, t_sio2, lmax=14
    )
    e_vash_ref = _bruteforce_vashishta(pos_sio2, t_sio2, "sio2")
    assert abs(e_vash - e_vash_ref) < 5e-4, (
        f"Vashishta O(E)={e_vash} vs ref={e_vash_ref}"
    )

    from generativemd.potentials.ff.vashishta import (
        load_and_trace_vashishta_2b,
        load_and_trace_vashishta_3b,
    )

    e_v2, f_v2 = _trace_and_assert_fd_forces(
        "Vashishta-2B(SiO2)", load_and_trace_vashishta_2b, "sio2", pos_sio2, t_sio2
    )
    e_v3, f_v3 = _trace_and_assert_fd_forces(
        "Vashishta-3B(SiO2)",
        load_and_trace_vashishta_3b,
        "sio2",
        pos_sio2,
        t_sio2,
        lmax=14,
    )
    assert abs((e_v2 + e_v3) - e_vash) < 1e-8
    assert float(np.max(np.abs((f_v2 + f_v3) - f_vash))) < 1e-7

    # 9. Exact O(E) 2nd-Gen REBO & Stuart AIREBO (`airebo` C/H + intermolecular LJ)
    # Two interacting CH2/CH3-like hydrocarbon fragments separated by ~3.5 A (tests both REBO & LJ!)
    pos_ch = np.array(
        [
            [0.0, 0.0, 0.0],  # C0
            [1.42, 0.05, 0.02],  # C1
            [-0.55, 0.94, 0.05],  # H2 bonded to C0
            [1.98, -0.89, 0.08],  # H3 bonded to C1
            [0.65, 0.25, 3.55],  # C4 (2nd layer at ~3.55 A -> AIREBO LJ active!)
            [1.70, 0.45, 3.75],  # H5 bonded to C4
        ],
        dtype=np.float64,
    )
    t_ch = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)
    e_airebo, f_airebo = _trace_and_assert_fd_forces(
        "AIREBO(C,H)", load_and_trace_rebo, "airebo", pos_ch, t_ch, need_src=True
    )
    e_airebo_ref = _bruteforce_rebo(pos_ch, t_ch, "airebo")
    assert abs(e_airebo - e_airebo_ref) < 1e-10, (
        f"AIREBO O(E)={e_airebo:.12f} vs O(N*d^2) ref={e_airebo_ref:.12f}"
    )

    from generativemd.potentials.ff.rebo import (
        load_and_trace_airebo_lj,
        load_and_trace_rebo_cov,
    )

    e_rcov, f_rcov = _trace_and_assert_fd_forces(
        "REBO-cov(C,H)", load_and_trace_rebo_cov, "airebo", pos_ch, t_ch, need_src=True
    )
    e_rlj, f_rlj = _trace_and_assert_fd_forces(
        "AIREBO-LJ(C,H)", load_and_trace_airebo_lj, "airebo", pos_ch, t_ch
    )
    assert abs((e_rcov + e_rlj) - e_airebo) < 1e-8
    assert float(np.max(np.abs((f_rcov + f_rlj) - f_airebo))) < 1e-6


# ============================================================================
# 3. CHARMM36m (Urey-Bradley, Harmonic Improper, 2D CMAP) & Class-II (9-6 LJ,
#    6th-Power Rule, Quartic Bonds, Bond-Angle Cross): FD Forces & CPU==GPU
# ============================================================================
@pytest.mark.skipif(not _has_core_lib(), reason="Requires compiled libgmd_core.so")
def test_charmm_and_class2_forces_virial_fd_and_cpu_gpu_parity() -> None:
    """Verify exact FD forces, box-strain virial, and CPU/GPU <1e-12 parity for CHARMM & Class-II."""
    rng = np.random.default_rng(99)
    # 6-atom peptide-backbone-like chain in periodic box
    pos = np.array(
        [
            [5.0, 5.0, 5.0],
            [6.45, 5.15, 4.92],
            [7.22, 6.42, 5.18],
            [8.68, 6.51, 4.82],
            [9.45, 7.72, 5.25],
            [7.15, 7.55, 5.82],  # carbonyl-like out-of-plane atom bonded to atom 2
        ],
        dtype=np.float64,
    )
    # Smooth periodic 12x12 CMAP grid: E_cmap(phi, psi) = 0.08*cos(phi) - 0.05*sin(2*psi) + 0.04*cos(phi-psi)
    m_dim = 12
    grid_ang = -math.pi + (2.0 * math.pi / m_dim) * np.arange(m_dim)
    phi_g, psi_g = np.meshgrid(grid_ang, grid_ang, indexing="ij")
    cmap_tab = (
        0.08 * np.cos(phi_g) - 0.05 * np.sin(2.0 * psi_g) + 0.04 * np.cos(phi_g - psi_g)
    )[None, :, :]

    topo = gmd.Topology(
        enable_nonbonded=True,
        nb_rcut_ang=6.5,
        coul_alpha=0.22,
        comb_rule=gmd.COMB_RULE_SIXTHPOWER,
        lj_form="9-6",
        disp_lrc=False,
        charges=np.array([0.15, -0.25, 0.35, -0.30, 0.20, -0.15], dtype=np.float64),
        sigma=np.array([3.65, 3.30, 3.80, 3.40, 3.55, 3.15], dtype=np.float64),
        epsilon=np.array(
            [0.0045, 0.0060, 0.0050, 0.0055, 0.0042, 0.0070], dtype=np.float64
        ),
        excl_pairs=np.array([[0, 1], [1, 2], [2, 3], [3, 4], [2, 5]], dtype=np.int32),
        pairs14_atoms=np.array([[0, 3], [1, 4], [0, 5]], dtype=np.int32),
        pairs14_scales=np.array(
            [[0.5, 0.8], [0.5, 0.8], [0.6, 0.75]], dtype=np.float64
        ),
        # CHARMM Urey-Bradley 1-3 springs
        ub_atoms=np.array([[0, 2], [1, 3], [1, 5]], dtype=np.int32),
        ub_params=np.array([[4.2, 2.45], [3.8, 2.48], [5.1, 2.38]], dtype=np.float64),
        # CHARMM Harmonic Improper (out-of-plane around atom 2)
        improper_atoms=np.array([[2, 1, 3, 5]], dtype=np.int32),
        improper_params=np.array([[2.6, 0.08]], dtype=np.float64),
        # CHARMM 2D CMAP coupling (0,1,2,3) and (1,2,3,4)
        cmap_atoms=np.array([[0, 1, 2, 3, 1, 2, 3, 4, 0]], dtype=np.int32),
        cmap_tables=cmap_tab,
        # Class-II anharmonic quartic bonds: (r0, k2, k3, k4)
        qbond_atoms=np.array([[0, 1], [1, 2], [2, 3], [3, 4], [2, 5]], dtype=np.int32),
        qbond_params=np.array(
            [
                [1.46, 14.0, -22.0, 28.0],
                [1.52, 13.5, -19.0, 25.0],
                [1.47, 15.0, -21.0, 27.0],
                [1.51, 13.0, -18.0, 24.0],
                [1.23, 24.0, -38.0, 48.0],
            ],
            dtype=np.float64,
        ),
        # Class-II bond-angle cross terms: (r10, r20, theta0, k_ba1, k_ba2)
        ba_atoms=np.array([[0, 1, 2], [1, 2, 3], [1, 2, 5]], dtype=np.int32),
        ba_params=np.array(
            [
                [1.46, 1.52, 1.95, 1.35, 1.15],
                [1.52, 1.47, 1.92, 1.20, 1.40],
                [1.52, 1.23, 2.08, 1.50, 1.65],
            ],
            dtype=np.float64,
        ),
    )
    sys = gmd.System(
        symbols=["C", "N", "C", "N", "C", "O"],
        positions=pos + rng.normal(0.0, 0.03, size=pos.shape),
        box=(16.0, 16.0, 16.0),
        topology=topo,
    )

    with gmd.Simulation(sys, "topology", device="cpu", threads=4) as sim_cpu:
        e_cpu, f_cpu, vir_cpu = sim_cpu.eval(compute_virial=True)
        # Central finite-difference force verification across all 6 atoms & 3 axes
        h = 1e-6
        f_fd = np.zeros_like(f_cpu)
        for i in range(sys.n_atoms):
            for ax in range(3):
                xp = sys.positions.copy()
                xm = sys.positions.copy()
                xp[i, ax] += h
                xm[i, ax] -= h
                sim_cpu.positions = xp
                ep = sim_cpu.potential_energy
                sim_cpu.positions = xm
                em = sim_cpu.potential_energy
                f_fd[i, ax] = -(ep - em) / (2.0 * h)
        assert float(np.max(np.abs(f_cpu - f_fd))) < 5e-7, (
            f"CHARMM/Class-II FD force error: {np.max(np.abs(f_cpu - f_fd)):.3e}"
        )

        # Isotropic volume-scaling finite-difference check of virial trace (W_xx + W_yy + W_zz)
        sim_cpu.positions = sys.positions
        eps_v = 1e-5
        s_p, s_m = 1.0 + eps_v, 1.0 - eps_v
        sim_cpu.box = sys.box * s_p
        sim_cpu.positions = sys.positions * s_p
        e_vp = sim_cpu.potential_energy
        sim_cpu.box = sys.box * s_m
        sim_cpu.positions = sys.positions * s_m
        e_vm = sim_cpu.potential_energy
        vir_trace_fd = -(e_vp - e_vm) / (2.0 * eps_v)
        vir_trace_ana = float(vir_cpu[0] + vir_cpu[1] + vir_cpu[2])
        assert abs(vir_trace_ana - vir_trace_fd) < 2e-5, (
            f"Virial trace mismatch: ana={vir_trace_ana} vs fd={vir_trace_fd}"
        )

    if _has_gpu():
        with gmd.Simulation(sys, "topology", device="cuda") as sim_gpu:
            e_gpu, f_gpu, vir_gpu = sim_gpu.eval(compute_virial=True)
        assert abs(e_gpu - e_cpu) < 1e-12
        assert float(np.max(np.abs(f_gpu - f_cpu))) < 1e-11
        assert float(np.max(np.abs(vir_gpu - vir_cpu))) < 1e-11

        # Also check Class-II 9-6 analytical dispersion LRC CPU == GPU parity
        sys_lrc = sys.copy()
        assert sys_lrc.topology is not None
        sys_lrc.topology.disp_lrc = True
        with (
            gmd.Simulation(sys_lrc, "topology", device="cpu", threads=2) as s_c,
            gmd.Simulation(sys_lrc, "topology", device="cuda") as s_g,
        ):
            ec2, fc2, vc2 = s_c.eval(compute_virial=True)
            eg2, fg2, vg2 = s_g.eval(compute_virial=True)
        assert abs(ec2 - eg2) < 1e-12
        assert float(np.max(np.abs(fc2 - fg2))) < 1e-11
        assert float(np.max(np.abs(vc2 - vg2))) < 1e-11


# ============================================================================
# 4. Holonomic Rigid Constraints: Analytical SETTLE (SPC/E & TIP4P) & RATTLE
# ============================================================================
def _make_spce_water_box(n_side: int = 2, spacing: float = 3.25) -> gmd.System:
    """Create a periodic box of `n_side^3` SPC/E water molecules with flexible springs ready for SETTLE."""
    r_oh = 1.0
    th0 = math.radians(109.47)
    half = 0.5 * th0
    syms: list[str] = []
    coords: list[list[float]] = []
    b_at: list[list[int]] = []
    b_pr: list[list[float]] = []
    a_at: list[list[int]] = []
    a_pr: list[list[float]] = []
    excl: list[list[int]] = []
    charges: list[float] = []
    sigma: list[float] = []
    epsilon: list[float] = []

    rng = np.random.default_rng(123)
    idx = 0
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                base = np.array([ix + 0.5, iy + 0.5, iz + 0.5]) * spacing + rng.normal(
                    0.0, 0.05, 3
                )
                # Slightly perturbed initial bond lengths (1.01 A) to verify step-0 SETTLE projection!
                h1 = base + np.array(
                    [1.01 * math.sin(half), 1.01 * math.cos(half), 0.02]
                )
                h2 = base + np.array(
                    [-0.99 * math.sin(half), 1.00 * math.cos(half), -0.01]
                )
                syms.extend(["O", "H", "H"])
                coords.extend([base.tolist(), h1.tolist(), h2.tolist()])
                charges.extend([-0.8476, 0.4238, 0.4238])
                sigma.extend([3.166, 0.0, 0.0])
                epsilon.extend([0.006739, 0.0, 0.0])
                b_at.extend([[idx, idx + 1], [idx, idx + 2]])
                b_pr.extend([[45.0, r_oh], [45.0, r_oh]])
                a_at.append([idx + 1, idx, idx + 2])
                a_pr.append([4.0, th0])
                excl.extend([[idx, idx + 1], [idx, idx + 2], [idx + 1, idx + 2]])
                idx += 3

    L = n_side * spacing
    topo = gmd.Topology(
        bond_atoms=np.array(b_at, dtype=np.int32),
        bond_params=np.array(b_pr, dtype=np.float64),
        angle_atoms=np.array(a_at, dtype=np.int32),
        angle_params=np.array(a_pr, dtype=np.float64),
        enable_nonbonded=True,
        nb_rcut_ang=min(6.0, 0.48 * L),
        coul_alpha=0.25,
        charges=np.array(charges, dtype=np.float64),
        sigma=np.array(sigma, dtype=np.float64),
        epsilon=np.array(epsilon, dtype=np.float64),
        excl_pairs=np.array(excl, dtype=np.int32),
    )
    return gmd.System(
        symbols=syms,
        positions=np.array(coords, dtype=np.float64),
        box=(L, L, L),
        topology=topo,
    )


def _mic_vec(a: np.ndarray, b: np.ndarray, box: np.ndarray) -> np.ndarray:
    d = b - a
    for k in range(3):
        d[k] -= box[k] * round(float(d[k] / box[k]))
    return d


@pytest.mark.skipif(not _has_core_lib(), reason="Requires compiled libgmd_core.so")
def test_settle_rigid_water_and_coupled_rattle_2fs_dynamics() -> None:
    """Verify SETTLE & coupled-cluster RATTLE exact geometry, tangent velocities, virial, and 2fs NVE."""
    backends = ["cpu"] + (["cuda"] if _has_gpu() else [])

    # A. Ideal-gas rotating rigid dumbbell constraint virial identity: 2 * KE_rot + Tr(W_cons) == 0!
    dumbbell = gmd.System(
        symbols=["C", "C"],
        positions=np.array([[4.0, 5.0, 5.0], [6.0, 5.0, 5.0]], dtype=np.float64),
        velocities=np.array([[0.0, -4.0, 0.0], [0.0, +4.0, 0.0]], dtype=np.float64),
        box=(12.0, 12.0, 12.0),
        topology=gmd.Topology(
            constraint_atoms=np.array([[0, 1]], dtype=np.int32),
            constraint_dists=np.array([2.0], dtype=np.float64),
        ),
    )
    for dev in backends:
        with gmd.Simulation(
            dumbbell, "topology", integrator=gmd.NVE(dt_fs=1.0), device=dev
        ) as sim:
            res = sim.run(steps=20, thermo=1, virial=True)
            # No intermolecular force and zero COM velocity => molecular ideal-gas pressure == 0!
            assert abs(res.final_press_bar) < 2.0, (
                f"{dev} rotating rigid rotor pressure should vanish, got {res.final_press_bar} bar"
            )
            d12 = _mic_vec(sim.positions[0], sim.positions[1], sim.box)
            v12 = sim.velocities[1] - sim.velocities[0]
            assert abs(float(np.linalg.norm(d12)) - 2.0) < 1e-12
            # Relative velocity must stay tangent to the constraint sphere.
            assert abs(float(np.dot(d12, v12))) < 1e-11
            # Temperature DOF must deduct the holonomic bond constraint: 3*2 - 3 - 1 = 2 DOF.
            k_boltz_ev = 8.617333262145179e-5
            expected_temp_k = 2.0 * res.final_ke_ev / (2.0 * k_boltz_ev)
            assert abs(res.final_temp_k - expected_temp_k) < 1e-8

    # B. Analytical SETTLE rigid SPC/E water at dt = 2.0 fs (NVE conservation + exact geometry/velocities)
    wat = _make_spce_water_box(n_side=2, spacing=3.6)
    r_oh_tgt = 1.0
    r_hh_tgt = 2.0 * math.sin(0.5 * math.radians(109.47))

    for dev in backends:
        with gmd.Simulation(
            wat,
            "topology",
            constraints="water",
            integrator=gmd.NVE(dt_fs=2.0),
            device=dev,
            threads=4,
            seed=777,
        ) as sim:
            res = sim.run(steps=150, init_temp=300.0, thermo=5, virial=True)
            assert res.nve_drift_mev_per_atom < 1.5, (
                f"{dev} SETTLE 2.0fs NVE drift too large: {res.nve_drift_mev_per_atom} meV/atom"
            )
            # 8 rigid waters: 3*24 - 3 (COM) - 3*8 (SETTLE) = 45 DOF.
            k_boltz_ev = 8.617333262145179e-5
            expected_wat_temp = 2.0 * res.final_ke_ev / (45.0 * k_boltz_ev)
            assert abs(res.final_temp_k - expected_wat_temp) < 1e-6
            xyz = sim.positions
            vel = sim.velocities
            bx = sim.box
            for w in range(8):
                o, h1, h2 = 3 * w, 3 * w + 1, 3 * w + 2
                d_oh1 = _mic_vec(xyz[o], xyz[h1], bx)
                d_oh2 = _mic_vec(xyz[o], xyz[h2], bx)
                d_hh = _mic_vec(xyz[h1], xyz[h2], bx)
                assert abs(float(np.linalg.norm(d_oh1)) - r_oh_tgt) < 1e-11
                assert abs(float(np.linalg.norm(d_oh2)) - r_oh_tgt) < 1e-11
                assert abs(float(np.linalg.norm(d_hh)) - r_hh_tgt) < 1e-11
                assert abs(float(np.dot(vel[h1] - vel[o], d_oh1))) < 1e-9
                assert abs(float(np.dot(vel[h2] - vel[o], d_oh2))) < 1e-9
                assert abs(float(np.dot(vel[h2] - vel[h1], d_hh))) < 1e-9

    # C. Coupled-cluster RATTLE (`h-bonds`) on branched methyl/methylene chain (-CH3 + -CH2-) at dt = 2.0 fs
    # Ethane molecule (C0-C1 harmonic, 6 coupled C-H bonds constrained as two 3-bond -CH3 clusters)
    pos_eth = np.array(
        [
            [5.00, 5.00, 5.00],  # C0
            [6.53, 5.00, 5.00],  # C1
            [4.63, 6.03, 5.00],  # H2 on C0
            [4.63, 4.49, 5.89],  # H3 on C0
            [4.63, 4.49, 4.11],  # H4 on C0
            [6.90, 3.97, 5.00],  # H5 on C1
            [6.90, 5.51, 4.11],  # H6 on C1
            [6.90, 5.51, 5.89],  # H7 on C1
        ],
        dtype=np.float64,
    )
    bonds_eth = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 5], [1, 6], [1, 7]]
    bparams_eth = [[26.0, 1.53]] + [[30.0, 1.09]] * 6
    angles_eth = [
        [1, 0, 2],
        [1, 0, 3],
        [1, 0, 4],
        [0, 1, 5],
        [0, 1, 6],
        [0, 1, 7],
        [2, 0, 3],
        [5, 1, 6],
    ]
    aparams_eth = [[3.2, 1.91]] * len(angles_eth)
    eth_sys = gmd.System(
        symbols=["C", "C", "H", "H", "H", "H", "H", "H"],
        positions=pos_eth,
        box=(16.0, 16.0, 16.0),
        topology=gmd.Topology(
            bond_atoms=np.array(bonds_eth, dtype=np.int32),
            bond_params=np.array(bparams_eth, dtype=np.float64),
            angle_atoms=np.array(angles_eth, dtype=np.int32),
            angle_params=np.array(aparams_eth, dtype=np.float64),
        ),
    )

    for dev in backends:
        with gmd.Simulation(
            eth_sys,
            "topology",
            constraints="h-bonds",
            integrator=gmd.NVE(dt_fs=2.0),
            device=dev,
            seed=42,
        ) as sim:
            res = sim.run(steps=200, init_temp=350.0, thermo=10, virial=True)
            assert res.nve_drift_mev_per_atom < 0.8, (
                f"{dev} RATTLE ethane 2.0fs NVE drift={res.nve_drift_mev_per_atom} meV/atom"
            )
            xyz = sim.positions
            vel = sim.velocities
            for c_idx, h_idx in ((0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7)):
                d_ch = _mic_vec(xyz[c_idx], xyz[h_idx], sim.box)
                assert abs(float(np.linalg.norm(d_ch)) - 1.09) < 1e-9
                assert abs(float(np.dot(vel[h_idx] - vel[c_idx], d_ch))) < 1e-9


@pytest.mark.parametrize(
    "engine", [gmd.DistributedSimulation, gmd.DomainDecomposedSimulation]
)
def test_spatial_dd_rejects_constraints_settle_and_unsupported_topology(
    engine: type,
) -> None:
    """Spatial DD must reject holonomic constraints, SETTLE, and unsupported topology terms."""
    dimer_constrained = gmd.System(
        symbols=["Ar", "Ar"],
        box=(10.0, 10.0, 10.0),
        positions=np.array([[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]], dtype=np.float64),
        velocities=np.array([[0.0, -4.0, 0.0], [0.0, 4.0, 0.0]], dtype=np.float64),
        topology=gmd.Topology(
            bond_atoms=np.array([[0, 1]], dtype=np.int32),
            bond_params=np.array([[1.0, 2.0]], dtype=np.float64),
            constraint_atoms=np.array([[0, 1]], dtype=np.int32),
            constraint_dists=np.array([2.0], dtype=np.float64),
        ),
    )
    with pytest.raises(ValueError, match="constraints"):
        engine(dimer_constrained, "topology")

    wat_settle = _make_spce_water_box(n_side=1, spacing=4.0).apply_constraints("water")
    with pytest.raises(ValueError, match="SETTLE"):
        engine(wat_settle, "topology")

    dihedral_sys = gmd.System(
        symbols=["C", "C", "C", "C"],
        box=(12.0, 12.0, 12.0),
        positions=np.array(
            [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [2.0, 2.0, 1.0], [2.0, 2.0, 2.0]],
            dtype=np.float64,
        ),
        topology=gmd.Topology(
            dihedral_atoms=np.array([[0, 1, 2, 3]], dtype=np.int32),
            dihedral_params=np.array([[0.2, 2.0, 0.0]], dtype=np.float64),
        ),
    )
    with pytest.raises(ValueError, match="dihedrals"):
        engine(dihedral_sys, "topology")

    if engine is gmd.DomainDecomposedSimulation:
        angle_sys = gmd.System(
            symbols=["O", "H", "H"],
            box=(10.0, 10.0, 10.0),
            positions=np.array(
                [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [1.0, 2.0, 1.0]], dtype=np.float64
            ),
            topology=gmd.Topology(
                angle_atoms=np.array([[1, 0, 2]], dtype=np.int32),
                angle_params=np.array([[2.0, 1.8]], dtype=np.float64),
            ),
        )
        with pytest.raises(ValueError, match="angle"):
            engine(angle_sys, "topology")


@pytest.mark.skipif(not _has_core_lib(), reason="Requires compiled libgmd_core.so")
def test_native_dist_dd_c_api_rejects_constraints_and_settle() -> None:
    """Direct C API callers of gmd_dist_dd_create must also reject constraints and SETTLE."""
    import ctypes

    from generativemd.core.distributed import _CDistDdDesc, _get_dist_lib
    from generativemd.core.simulation import (
        _CPotentialDesc,
        _CSystemDesc,
        _CTopologyDesc,
        _populate_c_topology,
        _ptr_f64,
        _ptr_i32,
    )

    lib = _get_dist_lib()
    for sys_obj, match_tok in (
        (
            gmd.System(
                symbols=["Ar", "Ar"],
                box=(10.0, 10.0, 10.0),
                positions=np.array(
                    [[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]], dtype=np.float64
                ),
                topology=gmd.Topology(
                    constraint_atoms=np.array([[0, 1]], dtype=np.int32),
                    constraint_dists=np.array([2.0], dtype=np.float64),
                ),
            ),
            "constraints",
        ),
        (
            _make_spce_water_box(n_side=1, spacing=4.0).apply_constraints("water"),
            "SETTLE",
        ),
    ):
        sp_names, atom_sp = sys_obj.species_encoding()
        sp_bytes = [s.encode("utf-8") for s in sp_names]
        c_sp_arr = (ctypes.c_char_p * len(sp_bytes))(*sp_bytes)

        csys = _CSystemDesc()
        csys.n_atoms = sys_obj.n_atoms
        csys.n_species = len(sp_names)
        csys.species_names = c_sp_arr
        csys.atom_species = _ptr_i32(atom_sp)
        csys.masses = _ptr_f64(sys_obj.masses)
        csys.positions = _ptr_f64(sys_obj.positions)
        csys.velocities = _ptr_f64(sys_obj.velocities)
        csys.atom_ids = _ptr_i32(sys_obj.atom_ids)
        for a in range(3):
            csys.lo[a] = float(sys_obj.lo[a])
            csys.box[a] = float(sys_obj.box[a])
            csys.tilt[a] = float(sys_obj.tilt[a])
            csys.pbc[a] = 1 if sys_obj.pbc[a] else 0

        ctopo = _CTopologyDesc()
        assert sys_obj.topology is not None
        _populate_c_topology(sys_obj.topology, ctopo)
        cpot = _CPotentialDesc()
        cpot.n_models = 0
        cpot.models = None
        cpot.topology = ctypes.pointer(ctopo)
        cpot.skin_ang = 1.0

        ddd = _CDistDdDesc()
        ddd.backend = b"cpu"
        ddd.device_id = -1
        ddd.num_threads = 1
        ddd.halo_layers = 1

        handle = ctypes.c_void_p(None)
        rc = lib.gmd_dist_dd_create(
            ctypes.byref(csys),
            ctypes.byref(cpot),
            None,
            ctypes.byref(ddd),
            ctypes.byref(handle),
        )
        assert rc != 0 and not handle.value
        err = lib.gmd_dist_dd_last_error(None).decode("utf-8", errors="replace")
        assert match_tok in err


# ============================================================================
# 5. Real-GPU AOT Compilation & Simulation Execution of New Empirical Potentials
# ============================================================================
@pytest.mark.skipif(
    not (_has_gpu() and _has_gqc()),
    reason="Requires CUDA GPU, nvcc, libgmd_core.so, and GenerativeQC compiler",
)
def test_gpu_aot_compilation_and_nve_of_new_empirical_potentials(
    tmp_path: Path,
) -> None:
    """AOT-compile new Array-API empirical potentials to CUDA .so bundles and run GPU MD."""
    # 1. Multi-species Buckingham BKS SiO2 + ZBL short-range nuclear repulsion (`pot_bks + pot_zbl`!)
    sio2 = gmd.System(
        symbols=["Si", "O", "O", "Si", "O", "O", "Si", "O", "O", "Si", "O", "O"],
        positions=np.array(
            [
                [1.0, 1.0, 1.0],
                [2.6, 1.1, 1.0],
                [0.9, 2.6, 1.1],
                [5.2, 1.2, 1.3],
                [6.8, 1.1, 1.4],
                [5.1, 2.8, 1.2],
                [1.2, 5.2, 5.0],
                [2.8, 5.3, 5.1],
                [1.1, 6.8, 5.2],
                [5.4, 5.3, 5.2],
                [7.0, 5.2, 5.3],
                [5.3, 6.9, 5.1],
            ],
            dtype=np.float64,
        ),
        box=(12.0, 12.0, 12.0),
    )
    pot_bks = gmd.potential(
        "buckingham:sio2_bks",
        species=("Si", "O"),
        precision="fp32",
        cache_dir=tmp_path / "cache",
    )
    pot_zbl = gmd.potential(
        "zbl",
        species=("Si", "O"),
        r_inner=0.9,
        rcut=1.5,
        precision="fp32",
        cache_dir=tmp_path / "cache",
    )
    with gmd.Simulation(sio2, pot_bks + pot_zbl, integrator=gmd.NVE(dt_fs=0.5)) as sim:
        pe, forces, _ = sim.eval()
        assert math.isfinite(pe)
        assert float(np.max(np.abs(np.sum(forces, axis=0)))) < 1e-9
        sim.minimize(fmax=0.05, steps=150)
        res = sim.run(steps=40, init_temp=300.0, thermo=10)
        assert res.nve_drift_mev_per_atom < 1.0

    # 2. Exact O(E) Angular MEAM Silicon & Finnis-Sinclair Iron & AIREBO Hydrocarbon
    si_box = gmd.System(
        symbols=["Si"] * 8,
        positions=np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 2.715, 2.715],
                [2.715, 0.0, 2.715],
                [2.715, 2.715, 0.0],
                [1.358, 1.358, 1.358],
                [1.358, 4.073, 4.073],
                [4.073, 1.358, 4.073],
                [4.073, 4.073, 1.358],
            ],
            dtype=np.float64,
        ),
        box=(5.43, 5.43, 5.43),
    )
    pot_meam = gmd.potential("meam:si", precision="fp32", cache_dir=tmp_path / "cache")
    with gmd.Simulation(si_box, pot_meam, integrator=gmd.NVE(dt_fs=0.5)) as sim:
        res = sim.run(steps=50, init_temp=300.0, thermo=10)
        assert res.nve_drift_mev_per_atom < 1.0

    fe_bcc = gmd.System(
        symbols=["Fe"] * 16,
        positions=np.array(
            [
                [(ix + b) * 2.866, (iy + b) * 2.866, (iz + b) * 2.866]
                for ix in range(2)
                for iy in range(2)
                for iz in range(2)
                for b in (0.0, 0.5)
            ],
            dtype=np.float64,
        ),
        box=(5.732, 5.732, 5.732),
    )
    pot_fs = gmd.potential("eam_fs:fe", precision="fp32", cache_dir=tmp_path / "cache")
    with gmd.Simulation(fe_bcc, pot_fs, integrator=gmd.NVE(dt_fs=0.5)) as sim:
        res = sim.run(steps=50, init_temp=300.0, thermo=10)
        assert res.nve_drift_mev_per_atom < 1.0

    ch_mol = gmd.System(
        symbols=["C", "C", "H", "H", "H", "H"],
        positions=np.array(
            [
                [5.0, 5.0, 5.0],
                [6.34, 5.0, 5.0],
                [4.42, 5.93, 5.0],
                [4.42, 4.07, 5.0],
                [6.92, 5.93, 5.0],
                [6.92, 4.07, 5.0],
            ],
            dtype=np.float64,
        ),
        box=(18.0, 18.0, 18.0),
    )
    pot_airebo = gmd.potential(
        "rebo:airebo", precision="fp32", cache_dir=tmp_path / "cache"
    )
    with gmd.Simulation(ch_mol, pot_airebo, integrator=gmd.NVE(dt_fs=0.25)) as sim:
        sim.minimize(fmax=0.05, steps=120)
        res = sim.run(steps=60, init_temp=200.0, thermo=10)
        assert res.nve_drift_mev_per_atom < 1.5


@pytest.mark.skipif(not _has_gqc(), reason="Requires GenerativeQC Array-API compiler")
def test_unified_deepmd_single_interface_across_sea_and_multitask(
    tmp_path: Path,
) -> None:
    """Verify single unified `load_and_trace_deepmd` handles se_e2_a dicts/.json & multi-task configs."""
    import json

    from generativemd.potentials.mlip.deepmd import (
        _resolve_shared_refs,
        _select_multitask_head,
        load_and_trace_deepmd,
    )

    # 1. Multi-task DPA-4.5 head resolution & shared_dict expansion
    shared = {"dpa4_desc": {"type": "dpa4", "rcut": 6.0}}
    mt_cfg = {
        "Omat24": {"descriptor": "dpa4_desc", "fitting_net": {"neuron": [32, 32]}},
        "OMol25": {"descriptor": "dpa4_desc", "fitting_net": {"neuron": [64, 64]}},
    }
    assert _select_multitask_head(mt_cfg, None) == "Omat24"
    assert _select_multitask_head(mt_cfg, "OMol25") == "OMol25"
    resolved = _resolve_shared_refs(mt_cfg["Omat24"], shared)
    assert resolved["descriptor"]["type"] == "dpa4"

    # 2. Serialized dpmodel `se_e2_a` JSON file -> traced & FD-verified via `deepmd`!
    dp_desc = pytest.importorskip(
        "deepmd.dpmodel.descriptor.base_descriptor"
    ).BaseDescriptor
    dp_fit = pytest.importorskip("deepmd.dpmodel.fitting.ener_fitting").EnergyFittingNet
    dp_ener = pytest.importorskip("deepmd.dpmodel.model.ener_model").EnergyModel
    desc = dp_desc(
        type="se_e2_a",
        sel=[8, 8],
        rcut_smth=0.5,
        rcut=4.5,
        neuron=[4, 8],
        axis_neuron=4,
        ntypes=2,
        precision="float64",
        seed=7,
    )
    fit = dp_fit(
        ntypes=2,
        dim_descrpt=desc.get_dim_out(),
        neuron=[6, 6],
        activation_function="tanh",
        mixed_types=False,
        precision="float64",
        seed=8,
    )
    sea_model = dp_ener(desc, fit, type_map=["O", "H"])
    sea_json = tmp_path / "water_deepmd.json"
    sea_json.write_text(
        json.dumps(
            sea_model.serialize(),
            default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o,
        ),
        encoding="utf-8",
    )

    pos_w = np.array(
        [[0.0, 0.0, 0.0], [0.96, 0.05, 0.0], [-0.25, 0.93, 0.04], [2.8, 0.3, 0.2]],
        dtype=np.float64,
    )
    t_w = np.array([0, 1, 1, 0], dtype=np.int64)
    tr_w, sp_w = load_and_trace_deepmd(
        str(sea_json),
        edge_dtype="float64",
        trace_n_atoms=len(pos_w),
        trace_n_all=len(pos_w),
    )
    assert "energy" in tr_w.program.outputs and "coord_grad" in tr_w.program.outputs
    from test_deepmd_universal import _eval_traced as _eval_dp_traced
    from test_deepmd_universal import _fd_forces as _fd_dp_forces

    _e0, _ae0, f_ad = _eval_dp_traced(tr_w, sp_w, pos_w, t_w, edge_dtype="float64")
    f_fd = _fd_dp_forces(tr_w, sp_w, pos_w, t_w, eps=1e-6, edge_dtype="float64")
    assert float(np.max(np.abs(np.sum(f_ad, axis=0)))) < 1e-11
    assert float(np.max(np.abs(f_ad - f_fd))) < 5e-5


@pytest.mark.skipif(not _has_gqc(), reason="Requires GenerativeQC Array-API compiler")
def test_dftd3_dftd4_dispersion_and_csr_spline_fused_pairwise_parity(
    tmp_path: Path,
) -> None:
    """Verify DFT-D3/D4 dispersion FD forces, CSR-spline-fused vs algebraic pairwise parity, and GPU export."""
    import json

    from generativemd.potentials.dispersion.dftd3 import load_and_trace_dftd3
    from generativemd.potentials.dispersion.dftd4 import load_and_trace_dftd4
    from generativemd.potentials.ff.born_mayer_tt import load_and_trace_born_mayer_tt
    from generativemd.potentials.ff.buckingham import load_and_trace_buckingham
    from generativemd.potentials.ff.lj import load_and_trace_lj
    from generativemd.potentials.ff.mie import load_and_trace_mie
    from generativemd.potentials.ff.morse import load_and_trace_morse
    from generativemd.potentials.ff.yukawa import load_and_trace_yukawa
    from generativemd.potentials.ff.zbl import load_and_trace_zbl

    # 1. DFT-D3(BJ), DFT-D3(zero + ATM), and DFT-D4(BJ-EEQ + ATM) on organic & ionic clusters
    pos_org = np.array(
        [
            [0.00, 0.00, 0.00],  # C
            [1.42, 0.05, 0.00],  # O
            [-0.54, 0.94, 0.02],  # H
            [1.82, -0.84, 0.08],  # H
            [0.55, 0.25, 3.45],  # N (noncovalent dimer partner at 3.45 A)
            [1.52, 0.45, 3.62],  # H
        ],
        dtype=np.float64,
    )
    t_org = np.array([0, 3, 1, 1, 2, 1], dtype=np.int64)
    sp_org = ("C", "H", "N", "O")

    e_d3_bj, _ = _trace_and_assert_fd_forces(
        "DFT-D3(BJ,PBE)",
        load_and_trace_dftd3,
        "pbe",
        pos_org,
        t_org,
        need_src=True,
        species=sp_org,
    )
    assert e_d3_bj < 0.0, f"Dispersion energy should be attractive, got {e_d3_bj}"

    e_d3_zero_atm, _ = _trace_and_assert_fd_forces(
        "DFT-D3(zero+ATM)",
        load_and_trace_dftd3,
        "pbe_zero",
        pos_org,
        t_org,
        need_src=True,
        species=sp_org,
        include_atm=True,
    )
    assert e_d3_zero_atm < 0.0

    e_d4, _ = _trace_and_assert_fd_forces(
        "DFT-D4(r2SCAN+EEQ+ATM)",
        load_and_trace_dftd4,
        "r2scan",
        pos_org,
        t_org,
        need_src=True,
        species=sp_org,
    )
    assert e_d4 < 0.0

    # 2. CSR-Spline-Fused (`csr_spline_fusion=True`) vs exact algebraic (`csr_spline_fusion=False`) parity
    pos_pair = np.array(
        [[0.0, 0.0, 0.0], [2.45, 0.1, -0.1], [1.2, 2.35, 0.2], [2.1, 1.3, 2.5]],
        dtype=np.float64,
    )
    t1 = np.zeros(4, dtype=np.int64)
    t2 = np.array([0, 1, 1, 0], dtype=np.int64)
    checks: list[
        tuple[str, Callable[..., Any], str, np.ndarray, np.ndarray, dict[str, Any]]
    ] = [
        ("LJ(ar)", load_and_trace_lj, "ar", pos_pair * 1.45, t1, {}),
        ("Mie(co2_saft)", load_and_trace_mie, "co2_saft", pos_pair * 1.50, t1, {}),
        (
            "Buckingham(sio2_bks)",
            load_and_trace_buckingham,
            "sio2_bks",
            pos_pair * 0.75,
            t2,
            {},
        ),
        ("Morse(cu)", load_and_trace_morse, "cu", pos_pair * 1.05, t1, {}),
        ("Yukawa(colloid)", load_and_trace_yukawa, "colloid", pos_pair * 1.25, t1, {}),
        (
            "ZBL(Si,O)",
            load_and_trace_zbl,
            "zbl",
            pos_pair * 0.55,
            t2,
            {"species": ("Si", "O"), "r_inner": 1.1, "rcut": 2.1},
        ),
        (
            "BornMayerTT(nacl)",
            load_and_trace_born_mayer_tt,
            "nacl_tosi_fumi",
            pos_pair * 1.15,
            t2,
            {},
        ),
    ]
    for name, loader, src, p_xyz, p_t, kw in checks:
        _, sp_info = loader(src, edge_dtype="float64", csr_spline_fusion=True, **kw)
        ne = len(_build_edges(p_xyz, p_t, sp_info.rcut)[1])
        tr_fused, _ = loader(
            src,
            edge_dtype="float64",
            csr_spline_fusion=True,
            trace_n_atoms=len(p_xyz),
            trace_n_edges=ne,
            **kw,
        )
        tr_alg, _ = loader(
            src,
            edge_dtype="float64",
            csr_spline_fusion=False,
            trace_n_atoms=len(p_xyz),
            trace_n_edges=ne,
            **kw,
        )
        ef, ff = _eval_traced(tr_fused, p_xyz, p_t, sp_info.rcut)
        ea, fa = _eval_traced(tr_alg, p_xyz, p_t, sp_info.rcut)
        assert abs(ef - ea) < 1e-7, (
            f"{name} CSR-spline vs algebraic energy delta: {abs(ef - ea):.3e}"
        )
        assert float(np.max(np.abs(ff - fa))) < 2e-6, (
            f"{name} CSR-spline vs algebraic force delta: {np.max(np.abs(ff - fa)):.3e}"
        )

    # 3. Real-GPU check: confirm `csr_edge_fused == True` + UMA + D4 MD + Full Hybrid Potentials!
    if _has_gpu():
        pot_bks_fused = gmd.potential(
            "buckingham:sio2_bks",
            species=("Si", "O"),
            precision="fp32",
            cache_dir=tmp_path / "cache_csr",
        )
        assert pot_bks_fused.so_path is not None
        manifest_files = list(pot_bks_fused.so_path.parent.glob("*.manifest.json"))
        assert len(manifest_files) == 1
        manifest = json.loads(manifest_files[0].read_text(encoding="utf-8"))
        plan = manifest["compiler_plan"]
        assert plan["csr_edge_fused"] is True
        assert plan["bilinear_spline_scatter_count"] >= 1

        # Hybrid A: Weighted linear mixing `(1 - lam) * pot_a + lam * pot_b` & subtractive `pot_a - 0.5 * pot_b`
        si_sub = gmd.System(
            symbols=["Si"] * 8,
            positions=np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 2.715, 2.715],
                    [2.715, 0.0, 2.715],
                    [2.715, 2.715, 0.0],
                    [1.358, 1.358, 1.358],
                    [1.358, 4.073, 4.073],
                    [4.073, 1.358, 4.073],
                    [4.073, 4.073, 1.358],
                ],
                dtype=np.float64,
            ),
            box=(5.43, 5.43, 5.43),
        )
        pot_sw = gmd.potential(
            "sw:si", precision="fp32", cache_dir=tmp_path / "cache_csr"
        )
        pot_ter = gmd.potential(
            "tersoff:si", precision="fp32", cache_dir=tmp_path / "cache_csr"
        )
        with (
            gmd.Simulation(si_sub, pot_sw) as s_sw,
            gmd.Simulation(si_sub, pot_ter) as s_ter,
        ):
            e_sw, f_sw, v_sw = s_sw.eval(compute_virial=True)
            e_ter, f_ter, v_ter = s_ter.eval(compute_virial=True)

        lam = 0.35
        with gmd.Simulation(si_sub, (1.0 - lam) * pot_sw + lam * pot_ter) as s_mix:
            e_m, f_m, v_m = s_mix.eval(compute_virial=True)
        assert abs(e_m - ((1.0 - lam) * e_sw + lam * e_ter)) < 1e-6
        assert float(np.max(np.abs(f_m - ((1.0 - lam) * f_sw + lam * f_ter)))) < 1e-6
        assert float(np.max(np.abs(v_m - ((1.0 - lam) * v_sw + lam * v_ter)))) < 1e-5

        with gmd.Simulation(si_sub, pot_sw - 0.5 * pot_ter) as s_sub:
            e_s, f_s, v_s = s_sub.eval(compute_virial=True)
        assert abs(e_s - (e_sw - 0.5 * e_ter)) < 1e-6
        assert float(np.max(np.abs(f_s - (f_sw - 0.5 * f_ter)))) < 1e-6
        assert float(np.max(np.abs(v_s - (v_sw - 0.5 * v_ter)))) < 1e-5

        # Hybrid B: Species-region `pair_style hybrid` (`pot_sw.on_species("Si") + pot_lj.on_species("Ar")`)
        ar_pts = np.array(
            [[10.0, 10.0, 10.0], [13.7, 10.1, 10.0], [11.8, 13.2, 10.2]],
            dtype=np.float64,
        )
        si_pts = np.array(
            [[1.0, 1.0, 1.0], [2.36, 2.36, 2.36], [3.72, 1.0, 3.72]], dtype=np.float64
        )
        mix_sys = gmd.System(
            symbols=["Si", "Si", "Si", "Ar", "Ar", "Ar"],
            positions=np.vstack([si_pts, ar_pts]),
            box=(20.0, 20.0, 20.0),
        )
        pot_lj = gmd.potential(
            "lj:ar", precision="fp32", cache_dir=tmp_path / "cache_csr"
        )
        pot_region = gmd.hybrid(pot_sw.on_species("Si"), pot_lj.on_species("Ar"))
        with (
            gmd.Simulation(
                gmd.System(
                    symbols=["Si"] * 3, positions=si_pts, box=(20.0, 20.0, 20.0)
                ),
                pot_sw,
            ) as s1,
            gmd.Simulation(
                gmd.System(
                    symbols=["Ar"] * 3, positions=ar_pts, box=(20.0, 20.0, 20.0)
                ),
                pot_lj,
            ) as s2,
            gmd.Simulation(mix_sys, pot_region) as s_hyb,
        ):
            e1, f1, _ = s1.eval()
            e2, f2, _ = s2.eval()
            eh, fh, _ = s_hyb.eval()
            assert abs(eh - (e1 + e2)) < 1e-6
            assert float(np.max(np.abs(fh[:3] - f1))) < 1e-6
            assert float(np.max(np.abs(fh[3:] - f2))) < 1e-6

        # Hybrid C: SOTA foundation MLIP + DFT-D4 dispersion overlay (`pot_uma + pot_d4`)!
        wat_sys = gmd.System(
            symbols=["O", "H", "H", "O", "H", "H"],
            positions=np.array(
                [
                    [2.0, 2.0, 2.0],
                    [2.96, 2.0, 2.0],
                    [1.76, 2.93, 2.0],
                    [5.1, 2.2, 2.1],
                    [6.06, 2.2, 2.1],
                    [4.86, 3.13, 2.1],
                ],
                dtype=np.float64,
            ),
            box=(12.0, 12.0, 12.0),
        )
        pot_uma = gmd.potential(
            "uma:uma-s-1",
            species=("O", "H"),
            precision="fp32",
            allow_random_weights=True,
            cache_dir=tmp_path / "cache_csr",
        )
        pot_d4 = gmd.potential(
            "dftd4:r2scan",
            species=("O", "H"),
            rcut=5.8,
            precision="fp32",
            cache_dir=tmp_path / "cache_csr",
        )
        with gmd.Simulation(
            wat_sys, pot_uma + pot_d4, integrator=gmd.NVE(dt_fs=0.25)
        ) as sim:
            e_tot, f_tot, _ = sim.eval()
            assert math.isfinite(e_tot)
            assert float(np.max(np.abs(np.sum(f_tot, axis=0)))) < 1e-4
            res = sim.run(steps=20, init_temp=150.0, thermo=5)
            assert math.isfinite(res.final_pe_ev)


@pytest.mark.skipif(not _has_core_lib(), reason="Requires compiled libgmd_core.so")
def test_concurrent_multi_window_umbrella_and_run_windows() -> None:
    """Verify concurrent multi-window execution via `gmd.run_windows` and `gmd.run_umbrella_pmf`."""
    dimer = gmd.System(
        symbols=["Ar", "Ar"],
        positions=np.array([[4.0, 5.0, 5.0], [5.8, 5.0, 5.0]], dtype=np.float64),
        box=(12.0, 12.0, 12.0),
        topology=gmd.Topology(
            bond_atoms=np.array([[0, 1]], dtype=np.int32),
            bond_params=np.array([[20.0, 2.0]], dtype=np.float64),
        ),
    )

    # 1. Generic concurrent `gmd.run_windows` across 4 temperatures
    temps = [200.0, 250.0, 300.0, 350.0]

    def _run_one_t(w_idx: int, t_k: float, dev_id: int, seed: int) -> float:
        with gmd.Simulation(
            dimer,
            "topology",
            integrator=gmd.Langevin(temp=t_k, dt_fs=1.0, tau_fs=50.0),
            device="cpu",
            threads=1,
            device_id=dev_id,
            seed=seed,
        ) as sim:
            res = sim.run(steps=120, init_temp=t_k)
            return float(res.final_pe_ev)

    pes = gmd.run_windows(temps, _run_one_t, max_workers=4)
    assert len(pes) == 4 and all(
        isinstance(x, (int, float)) and math.isfinite(x) for x in pes
    )

    # 2. Concurrent multi-window Umbrella Sampling + WHAM (`max_workers=4`)
    wham = gmd.run_umbrella_pmf(
        dimer,
        "topology",
        gmd.CV.distance(0, 1),
        centers=[1.85, 1.95, 2.05, 2.15],
        k_spring=40.0,
        warmup_steps=150,
        production_steps=1200,
        temp=300.0,
        dt_fs=1.0,
        sample_every=3,
        n_bins=16,
        device="cpu",
        max_workers=4,
    )
    assert wham.converged
    assert len(wham.window_samples) == 4
    # Equilibrium minimum of harmonic bond r0 = 2.0 A should sit near 2.0 A
    valid = np.isfinite(wham.pmf_ev)
    r_min = float(wham.bin_centers[valid][int(np.argmin(wham.pmf_ev[valid]))])
    assert 1.85 <= r_min <= 2.15


@pytest.mark.skipif(
    not (_has_gpu() and _has_gqc()),
    reason="Requires CUDA GPU, nvcc, libgmd_core.so, and GenerativeQC compiler",
)
def test_custom_potential_jax_md_style(tmp_path: Path) -> None:
    """Verify JAX-MD-style `@gmd.custom_potential` (pair & many-body graph modes) on GPU."""

    # 1. Pairwise decorator (`mode="pair"`) with smooth C^2 soft-sphere repulsion
    @gmd.custom_potential(
        rcut=4.5, species=["Ar"], precision="fp32", cache_dir=tmp_path / "c1"
    )
    def soft_sphere(r: Any, xp: Any) -> Any:
        u = xp.maximum(1.0 - r / 4.5, 0.0)
        return 0.25 * (u * u * u)

    # 2. Many-body graph decorator (`mode="graph"`) with EAM-style local density embedding
    @gmd.custom_potential(
        rcut=4.5,
        species=["Ar"],
        mode="graph",
        precision="fp32",
        cache_dir=tmp_path / "c2",
    )
    def custom_manybody(g: Any) -> tuple[Any, Any]:
        xp = g.tracer
        r = xp.sqrt(xp.sum(g.edge_vec * g.edge_vec, axis=-1) + 1e-16)
        u = xp.clip(1.0 - r / 4.5, 0.0, 1.0)
        rho = xp.scatter_add(
            xp.zeros((g.n_atoms,), dtype="float32"), g.dst_idx, u * u, axis=0
        )
        e_atom = -0.30 * xp.sqrt(rho + 1e-4) + 0.04 * (rho * rho)
        return xp.sum(e_atom), e_atom

    ar_sys = gmd.System(
        symbols=["Ar"] * 5,
        positions=np.array(
            [
                [3.0, 3.0, 3.0],
                [5.8, 3.1, 3.0],
                [4.4, 5.4, 3.1],
                [4.5, 3.9, 5.4],
                [7.1, 5.2, 4.3],
            ],
            dtype=np.float64,
        ),
        box=(14.0, 14.0, 14.0),
    )

    # Compose BOTH custom potentials via `+` and verify FD forces + NVE energy conservation!
    pot_combo = soft_sphere + custom_manybody
    with gmd.Simulation(
        ar_sys, pot_combo, integrator=gmd.NVE(dt_fs=1.0), device="cuda"
    ) as sim:
        e0, f0, _ = sim.eval()
        assert math.isfinite(e0)
        assert float(np.max(np.abs(np.sum(f0, axis=0)))) < 1e-4
        # Central finite-difference check on atom 0
        h = 1e-3
        for ax in range(3):
            xp_pos = ar_sys.positions.copy()
            xm_pos = ar_sys.positions.copy()
            xp_pos[0, ax] += h
            xm_pos[0, ax] -= h
            sim.positions = xp_pos
            ep = sim.potential_energy
            sim.positions = xm_pos
            em = sim.potential_energy
            f_fd = -(ep - em) / (2.0 * h)
            assert abs(f0[0, ax] - f_fd) < 2e-3, (
                f"custom_potential FD mismatch: {f0[0, ax]} vs {f_fd}"
            )
        sim.positions = ar_sys.positions
        res = sim.run(steps=40, init_temp=120.0, thermo=10)
        assert res.nve_drift_mev_per_atom < 1.0
