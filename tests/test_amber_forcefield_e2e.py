"""End-to-end verification of AMBER prmtop/inpcrd force-field support (ff14SB, ff19SB, GAFF, NBFIX, CMAP, Chamber).

Verifies both Python (`generativemd.core.system.read_amber`) and C++ (`src/io/gmd_formats.hpp::read_amber`)
loaders, exact analytical energy & central finite-difference forces, pair-specific NBFIX overrides,
2D periodic bicubic CMAP (`CMAP_*` and `CHARMM_CMAP_*`), Chamber Urey-Bradley / harmonic impropers,
PME + 1-4 SCEE/SCNB scaling, triclinic truncated-octahedron cells, SHAKE constraints, and CPU/GPU parity.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import generativemd as gmd
import numpy as np
from generativemd.core.system import (
    AMBER_CHARGE_SCALE,
    COUL_PME,
    KCAL_MOL_TO_EV,
)

if TYPE_CHECKING:
    from pathlib import Path


def _fmt_ints(vals: list[int], per_line: int = 10) -> str:
    lines = []
    for i in range(0, len(vals), per_line):
        lines.append("".join(f"{v:8d}" for v in vals[i : i + per_line]))
    return "\n".join(lines)


def _fmt_dbls(vals: list[float], per_line: int = 5) -> str:
    lines = []
    for i in range(0, len(vals), per_line):
        lines.append("".join(f"{v:16.8E}" for v in vals[i : i + per_line]))
    return "\n".join(lines)


def _lj_ab(sigma_ang: float, eps_kcal: float) -> tuple[float, float]:
    """Convert (sigma [A], epsilon [kcal/mol]) -> AMBER (ACOEF, BCOEF)."""
    s6 = sigma_ang**6
    return 4.0 * eps_kcal * s6 * s6, 4.0 * eps_kcal * s6


def _write_amber_dipeptide_prmtop(
    prmtop_path: Path,
    inpcrd_path: Path,
    *,
    with_nbfix: bool = True,
    cmap_prefix: str = "CMAP_",
    with_chamber_extras: bool = False,
    triclinic_angles: tuple[float, float, float] = (109.471219, 109.471219, 109.471219),
) -> dict[str, float]:
    """Write a self-contained 6-atom AMBER ff19SB / Chamber peptide-like prmtop + inpcrd.

    Topology (atoms 0..5):
      0(C) - 1(N) - 2(CA) - 3(C) - 4(N)    (backbone chain -> 5-atom phi/psi CMAP on 0-1-2-3-4)
      5(O) nonbonded partner placed near atom 0 to exercise direct pair LJ (+ optional NBFIX)
    """
    natom = 6
    ntypes = 3  # type 1: C, type 2: N, type 3: O
    # Diagonal LJ parameters (sigma [A], eps [kcal/mol])
    diag_sig = {1: 3.40, 2: 3.25, 3: 3.00}
    diag_eps = {1: 0.11, 2: 0.17, 3: 0.21}

    # Symmetric 3x3 pair indices (1-based) into ACOEF/BCOEF (6 unique pairs)
    pair_list = [(1, 1), (1, 2), (2, 2), (1, 3), (2, 3), (3, 3)]
    pair_to_idx: dict[tuple[int, int], int] = {}
    for idx, (a, b) in enumerate(pair_list, start=1):
        pair_to_idx[(a, b)] = idx
        pair_to_idx[(b, a)] = idx

    nbidx = [pair_to_idx[(t1, t2)] for t1 in range(1, 4) for t2 in range(1, 4)]
    lj_a: list[float] = []
    lj_b: list[float] = []
    # NBFIX override on (C, O) = pair (1, 3)
    nbfix_sig_co = 3.85
    nbfix_eps_co = 0.45
    for t1, t2 in pair_list:
        if with_nbfix and (t1, t2) == (1, 3):
            sig_ij, eps_ij = nbfix_sig_co, nbfix_eps_co
        else:
            sig_ij = 0.5 * (diag_sig[t1] + diag_sig[t2])
            eps_ij = math.sqrt(diag_eps[t1] * diag_eps[t2])
        a_val, b_val = _lj_ab(sig_ij, eps_ij)
        lj_a.append(a_val)
        lj_b.append(b_val)

    charges_e = [
        0.35,
        -0.40,
        0.15,
        0.45,
        -0.30,
        -0.25,
    ]  # neutral total charge (sum = 0)
    charges_amber = [q * AMBER_CHARGE_SCALE for q in charges_e]
    masses = [12.011, 14.007, 12.011, 12.011, 14.007, 15.999]
    atnums = [6, 7, 6, 6, 7, 8]
    atidx = [1, 2, 1, 1, 2, 3]

    # Bonds: (0,1), (1,2), (2,3), (3,4)
    bonds_noh = [0 * 3, 1 * 3, 1, 1 * 3, 2 * 3, 2, 2 * 3, 3 * 3, 2, 3 * 3, 4 * 3, 1]
    b_k = [340.0, 310.0]  # kcal/(mol*A^2)
    b_r0 = [1.34, 1.46]

    # Angles: (0,1,2), (1,2,3), (2,3,4)
    angles_noh = [
        0 * 3,
        1 * 3,
        2 * 3,
        1,
        1 * 3,
        2 * 3,
        3 * 3,
        2,
        2 * 3,
        3 * 3,
        4 * 3,
        1,
    ]
    a_k = [70.0, 63.0]
    a_th0 = [math.radians(121.0), math.radians(111.0)]

    # Dihedrals: (0,1,2,3) proper with 1-4 scaling (SCEE=1.2, SCNB=2.0),
    #            (1,2,3,4) multi-term with negative k_raw on 2nd term to avoid double-counting 1-4
    dihs_noh = [
        0 * 3,
        1 * 3,
        2 * 3,
        3 * 3,
        1,
        1 * 3,
        2 * 3,
        3 * 3,
        4 * 3,
        1,
        1 * 3,
        2 * 3,
        -(3 * 3),
        4 * 3,
        2,
    ]
    d_k = [1.4, 0.6]
    d_per = [2.0, 3.0]
    d_ph = [math.pi, 0.0]
    scee = [1.2, 1.2]
    scnb = [2.0, 2.0]

    # Exclusions (1-2, 1-3, 1-4 on backbone 0..4; atom 5 has NO exclusions so it interacts freely)
    excl_lists = [
        [2, 3, 4],  # atom 0 excludes 1, 2, 3 (1-based: 2, 3, 4)
        [3, 4, 5],  # atom 1 excludes 2, 3, 4
        [4, 5],  # atom 2 excludes 3, 4
        [5],  # atom 3 excludes 4
        [0],  # atom 4 (sentinel 0)
        [0],  # atom 5 (sentinel 0)
    ]
    n_excl = [len(lst) for lst in excl_lists]
    flat_excl = [x for lst in excl_lists for x in lst]

    ptrs = [
        natom,
        ntypes,
        0,
        4,
        0,
        3,
        0,
        3,
        0,
        0,
        len(flat_excl),
        2,
        4,
        3,
        3,
        2,
        2,
        2,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]

    lines = [
        "%VERSION  VERSION_STAMP = V0001.000  DATE = 12/27/26",
        "%FLAG TITLE",
        "%FORMAT(20a4)",
        "AMBER ff19SB / NBFIX / CMAP test system",
        "%FLAG POINTERS",
        "%FORMAT(10I8)",
        _fmt_ints(ptrs),
        "%FLAG ATOM_NAME",
        "%FORMAT(20a4)",
        "C   N   CA  C   N   O   ",
        "%FLAG CHARGE",
        "%FORMAT(5E16.8)",
        _fmt_dbls(charges_amber),
        "%FLAG ATOMIC_NUMBER",
        "%FORMAT(10I8)",
        _fmt_ints(atnums),
        "%FLAG MASS",
        "%FORMAT(5E16.8)",
        _fmt_dbls(masses),
        "%FLAG ATOM_TYPE_INDEX",
        "%FORMAT(10I8)",
        _fmt_ints(atidx),
        "%FLAG NUMBER_EXCLUDED_ATOMS",
        "%FORMAT(10I8)",
        _fmt_ints(n_excl),
        "%FLAG NONBONDED_PARM_INDEX",
        "%FORMAT(10I8)",
        _fmt_ints(nbidx),
        "%FLAG BOND_FORCE_CONSTANT",
        "%FORMAT(5E16.8)",
        _fmt_dbls(b_k),
        "%FLAG BOND_EQUIL_VALUE",
        "%FORMAT(5E16.8)",
        _fmt_dbls(b_r0),
        "%FLAG ANGLE_FORCE_CONSTANT",
        "%FORMAT(5E16.8)",
        _fmt_dbls(a_k),
        "%FLAG ANGLE_EQUIL_VALUE",
        "%FORMAT(5E16.8)",
        _fmt_dbls(a_th0),
        "%FLAG DIHEDRAL_FORCE_CONSTANT",
        "%FORMAT(5E16.8)",
        _fmt_dbls(d_k),
        "%FLAG DIHEDRAL_PERIODICITY",
        "%FORMAT(5E16.8)",
        _fmt_dbls(d_per),
        "%FLAG DIHEDRAL_PHASE",
        "%FORMAT(5E16.8)",
        _fmt_dbls(d_ph),
        "%FLAG SCEE_SCALE_FACTOR",
        "%FORMAT(5E16.8)",
        _fmt_dbls(scee),
        "%FLAG SCNB_SCALE_FACTOR",
        "%FORMAT(5E16.8)",
        _fmt_dbls(scnb),
        "%FLAG LENNARD_JONES_ACOEF",
        "%FORMAT(5E16.8)",
        _fmt_dbls(lj_a),
        "%FLAG LENNARD_JONES_BCOEF",
        "%FORMAT(5E16.8)",
        _fmt_dbls(lj_b),
        "%FLAG BONDS_WITHOUT_HYDROGEN",
        "%FORMAT(10I8)",
        _fmt_ints(bonds_noh),
        "%FLAG ANGLES_WITHOUT_HYDROGEN",
        "%FORMAT(10I8)",
        _fmt_ints(angles_noh),
        "%FLAG DIHEDRALS_WITHOUT_HYDROGEN",
        "%FORMAT(10I8)",
        _fmt_ints(dihs_noh),
        "%FLAG EXCLUDED_ATOMS_LIST",
        "%FORMAT(10I8)",
        _fmt_ints(flat_excl),
    ]

    if with_chamber_extras:
        lines.extend(
            [
                "%FLAG CHARMM_UREY_BRADLEY_COUNT",
                "%FORMAT(2I8)",
                _fmt_ints([1, 1]),
                "%FLAG CHARMM_UREY_BRADLEY",
                "%FORMAT(10I8)",
                _fmt_ints([1, 3, 1]),  # 1-based atoms (0, 2), param 1
                "%FLAG CHARMM_UREY_BRADLEY_FORCE_CONSTANT",
                "%FORMAT(5E16.8)",
                _fmt_dbls([22.0]),
                "%FLAG CHARMM_UREY_BRADLEY_EQUIL_VALUE",
                "%FORMAT(5E16.8)",
                _fmt_dbls([2.42]),
                "%FLAG CHARMM_IMPROPER_COUNT",
                "%FORMAT(1I8)",
                _fmt_ints([1]),
                "%FLAG CHARMM_IMPROPERS",
                "%FORMAT(10I8)",
                _fmt_ints([1, 2, 3, 4, 1]),  # 1-based atoms (0, 1, 2, 3), param 1
                "%FLAG CHARMM_IMPROPER_FORCE_CONSTANT",
                "%FORMAT(5E16.8)",
                _fmt_dbls([15.0]),
                "%FLAG CHARMM_IMPROPER_PHASE",
                "%FORMAT(5E16.8)",
                _fmt_dbls([0.10]),
            ]
        )

    if cmap_prefix:
        # Smooth analytical 24x24 periodic CMAP surface in kcal/mol:
        # E(phi, psi) = 1.8 * cos(phi) - 1.2 * sin(psi) + 0.7 * cos(phi - psi)
        grid_dim = 24
        grid_vals: list[float] = []
        for ip in range(grid_dim):
            phi = -math.pi + 2.0 * math.pi * ip / grid_dim
            for iq in range(grid_dim):
                psi = -math.pi + 2.0 * math.pi * iq / grid_dim
                grid_vals.append(
                    1.8 * math.cos(phi)
                    - 1.2 * math.sin(psi)
                    + 0.7 * math.cos(phi - psi)
                )
        lines.extend(
            [
                f"%FLAG {cmap_prefix}COUNT",
                "%FORMAT(2I8)",
                _fmt_ints([1, 1]),
                f"%FLAG {cmap_prefix}RESOLUTION",
                "%FORMAT(20I4)",
                _fmt_ints([grid_dim]),
                f"%FLAG {cmap_prefix}PARAMETER_01",
                "%FORMAT(8F9.5)",
                _fmt_dbls(grid_vals),
                f"%FLAG {cmap_prefix}INDEX",
                "%FORMAT(6I8)",
                _fmt_ints([1, 2, 3, 4, 5, 1]),  # 1-based atoms (0,1,2,3,4), map 1
            ]
        )

    prmtop_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Non-planar 3D peptide backbone + atom 5 at r(0,5) = 3.55 A
    coords = np.array(
        [
            [6.00, 6.00, 6.00],
            [7.35, 6.08, 6.12],
            [8.15, 7.22, 6.55],
            [9.42, 6.95, 7.28],
            [10.25, 7.98, 7.62],
            [6.00, 6.00, 9.55],
        ],
        dtype=np.float64,
    )
    a_len, b_len, c_len = 26.0, 26.0, 26.0
    alpha, beta, gamma = triclinic_angles
    crd_lines = ["AMBER dipeptide test coords", f"{natom:6d}"]
    flat_c = coords.reshape(-1)
    for i in range(0, len(flat_c), 6):
        crd_lines.append("".join(f"{v:12.7f}" for v in flat_c[i : i + 6]))
    crd_lines.append(
        f"{a_len:12.7f}{b_len:12.7f}{c_len:12.7f}{alpha:12.7f}{beta:12.7f}{gamma:12.7f}"
    )
    inpcrd_path.write_text("\n".join(crd_lines) + "\n", encoding="utf-8")

    return {
        "nbfix_sig_co": nbfix_sig_co,
        "nbfix_eps_co_ev": nbfix_eps_co * KCAL_MOL_TO_EV,
        "lb_sig_co": 0.5 * (diag_sig[1] + diag_sig[3]),
        "lb_eps_co_ev": math.sqrt(diag_eps[1] * diag_eps[3]) * KCAL_MOL_TO_EV,
    }


def _central_fd_forces(sim: gmd.Simulation, h: float = 1e-5) -> np.ndarray:
    pos0 = sim.positions.copy()
    f_fd = np.zeros_like(pos0)
    for i in range(pos0.shape[0]):
        for a in range(3):
            p_plus = pos0.copy()
            p_plus[i, a] += h
            sim.positions = p_plus
            e_plus, _, _ = sim.eval(compute_virial=False)

            p_minus = pos0.copy()
            p_minus[i, a] -= h
            sim.positions = p_minus
            e_minus, _, _ = sim.eval(compute_virial=False)

            f_fd[i, a] = -(e_plus - e_minus) / (2.0 * h)
    sim.positions = pos0
    return f_fd


def test_amber_ff19sb_nbfix_cmap_chamber_fd_forces_and_cpp_parity(
    tmp_path: Path,
) -> None:
    """Verify AMBER prmtop NBFIX, CMAP (`CMAP_*` & `CHARMM_CMAP_*`), Chamber UB/impropers,
    triclinic truncated-octahedron box, PME, exact finite-difference forces, and C++ TOML parity.
    """
    # 1. Build AMBER ff19SB (`CMAP_*`) with NBFIX vs without NBFIX on a truncated octahedron cell
    prm_nbfix = tmp_path / "ff19sb_nbfix.prmtop"
    crd_nbfix = tmp_path / "ff19sb_nbfix.inpcrd"
    info = _write_amber_dipeptide_prmtop(
        prm_nbfix,
        crd_nbfix,
        with_nbfix=True,
        cmap_prefix="CMAP_",
        with_chamber_extras=False,
    )
    prm_lb = tmp_path / "ff19sb_lb.prmtop"
    crd_lb = tmp_path / "ff19sb_lb.inpcrd"
    _write_amber_dipeptide_prmtop(
        prm_lb, crd_lb, with_nbfix=False, cmap_prefix="CMAP_", with_chamber_extras=False
    )

    sys_nbfix = gmd.load(crd_nbfix, topology=prm_nbfix)
    sys_lb = gmd.load(crd_lb, topology=prm_lb)

    assert sys_nbfix.is_triclinic
    assert sys_nbfix.topology is not None and sys_lb.topology is not None
    # NBFIX table populated ONLY when off-diagonal pair deviates from Lorentz-Berthelot
    assert sys_nbfix.topology.n_lj_types == 3
    assert sys_lb.topology.n_lj_types == 0
    assert sys_nbfix.topology.n_cmaps == 1
    assert sys_nbfix.topology.n_cmap_tables == 1
    assert sys_nbfix.topology.cmap_grid_dim == 24
    # Exactly two 1-4 pairs (0-3 and 1-4); negative k_raw duplicate term does not double-count
    assert sys_nbfix.topology.n_pairs14 == 2

    # Analytical delta-E between NBFIX and standard LB must match the (C, O) pairs (0-5, 2-5, 3-5)!
    sys_nbfix.topology.coul_method = COUL_PME
    sys_lb.topology.coul_method = COUL_PME
    with gmd.Simulation(
        sys_nbfix, "topology", device="cpu", threads=2, skin=1.0
    ) as sim_nb:
        e_nb, f_nb, _ = sim_nb.eval(compute_virial=True)
        f_fd_nb = _central_fd_forces(sim_nb)
    with gmd.Simulation(
        sys_lb, "topology", device="cpu", threads=2, skin=1.0
    ) as sim_lb:
        e_lb, _, _ = sim_lb.eval(compute_virial=False)

    # Exact finite-difference force accuracy across bonds + angles + dihedrals + 1-4 + NBFIX + CMAP + PME
    max_fd_err = float(np.max(np.abs(f_nb - f_fd_nb)))
    assert max_fd_err < 2e-5, (
        f"AMBER ff19SB+NBFIX+CMAP+PME FD force error too large: {max_fd_err}"
    )

    # Verify exact analytical force-shifted LJ energy difference from NBFIX override on all (C, O) pairs
    def _lj126_fshift(r: float, sig: float, eps: float, rc: float) -> float:
        sr6 = (sig / r) ** 6
        sc6 = (sig / rc) ** 6
        u_r = 4.0 * eps * (sr6 * sr6 - sr6)
        u_rc = 4.0 * eps * (sc6 * sc6 - sc6)
        f_rc = 24.0 * eps * (2.0 * sc6 * sc6 - sc6) / rc
        return u_r - u_rc + (r - rc) * f_rc

    rcut = sys_nbfix.topology.nb_rcut_ang
    expected_de = 0.0
    pos_nb = sys_nbfix.positions
    for c_idx in (0, 2, 3):  # all C atoms (type 1) interacting with O atom 5 (type 3)
        r_co = float(np.linalg.norm(pos_nb[c_idx] - pos_nb[5]))
        expected_de += _lj126_fshift(
            r_co, info["nbfix_sig_co"], info["nbfix_eps_co_ev"], rcut
        ) - _lj126_fshift(r_co, info["lb_sig_co"], info["lb_eps_co_ev"], rcut)
    assert abs((e_nb - e_lb) - expected_de) < 1e-8, (
        f"NBFIX delta-E mismatch: got {e_nb - e_lb:.9f} eV vs analytical {expected_de:.9f} eV"
    )

    # 2. Chamber (`CHARMM_CMAP_*` + `CHARMM_UREY_BRADLEY` + `CHARMM_IMPROPERS`) FD force check
    prm_ch = tmp_path / "chamber.prmtop"
    crd_ch = tmp_path / "chamber.inpcrd"
    _write_amber_dipeptide_prmtop(
        prm_ch,
        crd_ch,
        with_nbfix=True,
        cmap_prefix="CHARMM_CMAP_",
        with_chamber_extras=True,
        triclinic_angles=(90.0, 90.0, 90.0),
    )
    sys_ch = gmd.load(crd_ch, topology=prm_ch)
    assert sys_ch.topology is not None
    assert sys_ch.topology.n_urey_bradley == 1
    assert sys_ch.topology.n_impropers == 1
    assert sys_ch.topology.n_cmaps == 1
    with gmd.Simulation(
        sys_ch, "topology", device="cpu", threads=2, skin=1.0
    ) as sim_ch:
        e_ch, f_ch, _ = sim_ch.eval(compute_virial=False)
        f_fd_ch = _central_fd_forces(sim_ch)
    assert float(np.max(np.abs(f_ch - f_fd_ch))) < 2e-5

    # 3. Verify C++ `read_amber` (`src/io/gmd_formats.hpp`) matches Python `read_amber` via TOML runner
    out_xyz = tmp_path / "amber_out.extxyz"
    toml_path = tmp_path / "amber_cpp.toml"
    toml_path.write_text(
        f"""
[system]
file = "{crd_ch}"
topology = "{prm_ch}"

[potential]
type = "topology"
coul_method = "dsf"

[execution]
device = "cpu"
threads = 2

[[stage]]
name = "check"
ensemble = "nve"
steps = 1
dt_fs = 0.0001
dump = {{ file = "{out_xyz.name}", every = 1 }}
""",
        encoding="utf-8",
    )
    gmd.run_toml(toml_path, verbose=False)
    hdr_line = out_xyz.read_text(encoding="utf-8").splitlines()[1]
    cpp_pe = float(hdr_line.split("energy=")[1].split()[0])
    assert abs(cpp_pe - e_ch) < 1e-4, (
        f"C++ read_amber PE {cpp_pe:.6f} eV != Python read_amber PE {e_ch:.6f} eV"
    )

    # 4. If a GPU is available, verify CPU (direct Ewald) vs GPU (cuFFT PME) parity for
    #    AMBER NBFIX + CMAP + PME + triclinic truncated-octahedron cell!
    try:
        with gmd.Simulation(sys_nbfix, "topology", device="cuda", skin=1.0) as sim_gpu:
            e_gpu, f_gpu, _ = sim_gpu.eval(compute_virial=True)
        assert abs(e_gpu - e_nb) < 1e-5
        assert float(np.max(np.abs(f_gpu - f_nb))) < 1e-5
    except RuntimeError:
        pass


def test_amber_gaff_organic_molecule_shake_and_nvt_md(tmp_path: Path) -> None:
    """End-to-end AMBER GAFF small organic molecule (C-C-O-H with X-H SHAKE constraints & NVT MD)."""
    prm = tmp_path / "gaff_etoh.prmtop"
    crd = tmp_path / "gaff_etoh.inpcrd"

    # 4-atom GAFF fragment: C1(0) - C2(1) - O(2) - H(3)
    natom, ntypes = 4, 3  # 1: c3, 2: oh, 3: ho
    diag_sig = {1: 3.40, 2: 3.07, 3: 0.40}
    diag_eps = {1: 0.1094, 2: 0.2104, 3: 0.0157}
    pairs = [(1, 1), (1, 2), (2, 2), (1, 3), (2, 3), (3, 3)]
    p2i = {}
    for k, (a, b) in enumerate(pairs, start=1):
        p2i[(a, b)] = k
        p2i[(b, a)] = k
    nbidx = [p2i[(t1, t2)] for t1 in range(1, 4) for t2 in range(1, 4)]
    lj_a, lj_b = [], []
    for t1, t2 in pairs:
        a_v, b_v = _lj_ab(
            0.5 * (diag_sig[t1] + diag_sig[t2]), math.sqrt(diag_eps[t1] * diag_eps[t2])
        )
        lj_a.append(a_v)
        lj_b.append(b_v)

    charges_amber = [q * AMBER_CHARGE_SCALE for q in (0.10, 0.20, -0.68, 0.38)]
    ptrs = [
        natom,
        ntypes,
        1,
        2,
        1,
        1,
        1,
        0,
        0,
        0,
        7,
        1,
        2,
        1,
        1,
        2,
        2,
        2,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    ]
    prm.write_text(
        "\n".join(
            [
                "%VERSION  VERSION_STAMP = V0001.000",
                "%FLAG POINTERS",
                "%FORMAT(10I8)",
                _fmt_ints(ptrs),
                "%FLAG CHARGE",
                "%FORMAT(5E16.8)",
                _fmt_dbls(charges_amber),
                "%FLAG ATOMIC_NUMBER",
                "%FORMAT(10I8)",
                _fmt_ints([6, 6, 8, 1]),
                "%FLAG MASS",
                "%FORMAT(5E16.8)",
                _fmt_dbls([12.011, 12.011, 15.999, 1.008]),
                "%FLAG ATOM_TYPE_INDEX",
                "%FORMAT(10I8)",
                _fmt_ints([1, 1, 2, 3]),
                "%FLAG NUMBER_EXCLUDED_ATOMS",
                "%FORMAT(10I8)",
                _fmt_ints([3, 2, 1, 1]),
                "%FLAG NONBONDED_PARM_INDEX",
                "%FORMAT(10I8)",
                _fmt_ints(nbidx),
                "%FLAG BOND_FORCE_CONSTANT",
                "%FORMAT(5E16.8)",
                _fmt_dbls([303.1, 369.6, 553.0]),
                "%FLAG BOND_EQUIL_VALUE",
                "%FORMAT(5E16.8)",
                _fmt_dbls([1.535, 1.426, 0.974]),
                "%FLAG ANGLE_FORCE_CONSTANT",
                "%FORMAT(5E16.8)",
                _fmt_dbls([67.7, 47.1]),
                "%FLAG ANGLE_EQUIL_VALUE",
                "%FORMAT(5E16.8)",
                _fmt_dbls([math.radians(109.4), math.radians(108.2)]),
                "%FLAG DIHEDRAL_FORCE_CONSTANT",
                "%FORMAT(5E16.8)",
                _fmt_dbls([0.25, 0.16]),
                "%FLAG DIHEDRAL_PERIODICITY",
                "%FORMAT(5E16.8)",
                _fmt_dbls([1.0, 3.0]),
                "%FLAG DIHEDRAL_PHASE",
                "%FORMAT(5E16.8)",
                _fmt_dbls([0.0, 0.0]),
                "%FLAG SCEE_SCALE_FACTOR",
                "%FORMAT(5E16.8)",
                _fmt_dbls([1.2, 1.2]),
                "%FLAG SCNB_SCALE_FACTOR",
                "%FORMAT(5E16.8)",
                _fmt_dbls([2.0, 2.0]),
                "%FLAG LENNARD_JONES_ACOEF",
                "%FORMAT(5E16.8)",
                _fmt_dbls(lj_a),
                "%FLAG LENNARD_JONES_BCOEF",
                "%FORMAT(5E16.8)",
                _fmt_dbls(lj_b),
                "%FLAG BONDS_INC_HYDROGEN",
                "%FORMAT(10I8)",
                _fmt_ints([2 * 3, 3 * 3, 3]),
                "%FLAG BONDS_WITHOUT_HYDROGEN",
                "%FORMAT(10I8)",
                _fmt_ints([0 * 3, 1 * 3, 1, 1 * 3, 2 * 3, 2]),
                "%FLAG ANGLES_INC_HYDROGEN",
                "%FORMAT(10I8)",
                _fmt_ints([1 * 3, 2 * 3, 3 * 3, 2]),
                "%FLAG ANGLES_WITHOUT_HYDROGEN",
                "%FORMAT(10I8)",
                _fmt_ints([0 * 3, 1 * 3, 2 * 3, 1]),
                "%FLAG DIHEDRALS_INC_HYDROGEN",
                "%FORMAT(10I8)",
                _fmt_ints(
                    [0 * 3, 1 * 3, 2 * 3, 3 * 3, 1, 0 * 3, 1 * 3, -(2 * 3), 3 * 3, 2]
                ),
                "%FLAG EXCLUDED_ATOMS_LIST",
                "%FORMAT(10I8)",
                _fmt_ints([2, 3, 4, 3, 4, 4, 0]),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    coords = np.array(
        [
            [5.00, 5.00, 5.00],
            [6.53, 5.00, 5.00],
            [7.02, 6.34, 5.00],
            [7.96, 6.34, 5.25],
        ],
        dtype=np.float64,
    )
    crd.write_text(
        "\n".join(
            [
                "GAFF ethanol fragment",
                "     4",
                "".join(f"{v:12.7f}" for v in coords.reshape(-1)[:6]),
                "".join(f"{v:12.7f}" for v in coords.reshape(-1)[6:]),
                f"{20.0:12.7f}{20.0:12.7f}{20.0:12.7f}{90.0:12.7f}{90.0:12.7f}{90.0:12.7f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sys_gaff = gmd.load(crd, topology=prm)
    assert sys_gaff.topology is not None
    assert sys_gaff.topology.n_lj_types == 0  # standard LB -> zero-overhead fast path
    assert sys_gaff.topology.n_bonds == 3
    assert sys_gaff.topology.n_angles == 2
    assert sys_gaff.topology.n_dihedrals == 2
    assert sys_gaff.topology.n_pairs14 == 1
    assert np.allclose(sys_gaff.topology.pairs14_scales[0], [0.5, 1.0 / 1.2])

    # Finite-difference force check before constraints
    with gmd.Simulation(sys_gaff, "topology", device="cpu", threads=2, skin=1.0) as sim:
        _, f_ana, _ = sim.eval(compute_virial=False)
        f_fd = _central_fd_forces(sim)
    assert float(np.max(np.abs(f_ana - f_fd))) < 2e-5

    # Enable RATTLE/SHAKE constraint on the O-H bond (atoms 2-3, d = 0.974 A) and run 200-step NVT MD
    sys_gaff.topology.constraint_atoms = np.array([[2, 3]], dtype=np.int32)
    sys_gaff.topology.constraint_dists = np.array([0.974], dtype=np.float64)
    with gmd.Simulation(
        sys_gaff, "topology", device="cpu", threads=2, skin=1.0, seed=7
    ) as sim_c:
        res = sim_c.run(
            200,
            integrator=gmd.Langevin(temp=300.0, tau_fs=50.0, dt_fs=1.0),
            init_temp=300.0,
        )
        pos_f = sim_c.positions
    r_oh = float(np.linalg.norm(pos_f[2] - pos_f[3]))
    assert math.isfinite(res.final_pe_ev)
    assert abs(r_oh - 0.974) < 1e-5, (
        f"O-H SHAKE constraint drifted: r_OH = {r_oh:.6f} A"
    )
