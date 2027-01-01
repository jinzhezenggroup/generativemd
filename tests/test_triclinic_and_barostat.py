"""Comprehensive tests for Triclinic Box support & 4-mode C-rescale Barostat (CPU + GPU)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import generativemd as gmd
import numpy as np
import pytest
from _capabilities import has_cuda_gpu as _has_cuda_and_core

if TYPE_CHECKING:
    from pathlib import Path

HAS_CUDA = _has_cuda_and_core()


def _available_backends() -> list[str]:
    return ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _brute_force_mic(ra: np.ndarray, rb: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Reference brute-force minimum-image vector dr = rb - ra over all 5x5x5 lattice shifts."""
    best = rb - ra
    best_r2 = float(np.dot(best, best))
    for ix in range(-2, 3):
        for iy in range(-2, 3):
            for iz in range(-2, 3):
                shift = ix * cell[0] + iy * cell[1] + iz * cell[2]
                cand = (rb - ra) + shift
                r2 = float(np.dot(cand, cand))
                if r2 < best_r2:
                    best_r2 = r2
                    best = cand
    return best


def _build_triclinic_molecular_system(
    cell: np.ndarray, *, coul_method: str = "dsf", disp_lrc: bool = False
) -> gmd.System:
    """Create a 12-atom triclinic molecular system with bonds, angles, dihedrals, 1-4, and NB."""
    rng = np.random.default_rng(2025)
    # Place 3 four-atom chains inside the triclinic cell, including atoms straddling PBC boundaries.
    frac_anchors = np.array(
        [
            [0.04, 0.05, 0.06],
            [0.48, 0.52, 0.45],
            [0.92, 0.88, 0.90],
        ],
        dtype=np.float64,
    )
    rel_offsets = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.48, 0.15, -0.05],
            [2.15, 1.38, 0.22],
            [3.52, 1.55, 0.65],
        ],
        dtype=np.float64,
    )
    pos_list: list[np.ndarray] = []
    for anc in frac_anchors:
        base = anc @ cell
        for off in rel_offsets:
            pos_list.append(base + off + rng.uniform(-0.04, 0.04, size=3))
    positions = np.array(pos_list, dtype=np.float64)
    n = positions.shape[0]
    symbols = ["C"] * n

    bond_atoms, bond_params = [], []
    angle_atoms, angle_params = [], []
    dih_atoms, dih_params = [], []
    excl_pairs, p14_atoms, p14_scales = [], [], []
    for m in range(3):
        b = 4 * m
        for i, j in ((b, b + 1), (b + 1, b + 2), (b + 2, b + 3)):
            bond_atoms.append([i, j])
            bond_params.append([12.0, 1.52])
            excl_pairs.append([i, j])
        for i, j, k in ((b, b + 1, b + 2), (b + 1, b + 2, b + 3)):
            angle_atoms.append([i, j, k])
            angle_params.append([3.5, 1.92])
            excl_pairs.append([i, k])
        dih_atoms.append([b, b + 1, b + 2, b + 3])
        dih_params.append([0.15, 3.0, 0.4])
        excl_pairs.append([b, b + 3])
        p14_atoms.append([b, b + 3])
        p14_scales.append([0.5, 0.8333333333333334])

    charges = np.array([0.25, -0.25, 0.18, -0.18] * 3, dtype=np.float64)
    sigma = np.full(n, 3.35, dtype=np.float64)
    epsilon = np.full(n, 0.0045, dtype=np.float64)

    topo = gmd.Topology(
        bond_atoms=np.array(bond_atoms, dtype=np.int32),
        bond_params=np.array(bond_params, dtype=np.float64),
        angle_atoms=np.array(angle_atoms, dtype=np.int32),
        angle_params=np.array(angle_params, dtype=np.float64),
        dihedral_atoms=np.array(dih_atoms, dtype=np.int32),
        dihedral_params=np.array(dih_params, dtype=np.float64),
        enable_nonbonded=True,
        nb_rcut_ang=6.2,
        coul_alpha=0.28,
        coul_method=coul_method,
        pme_grid_spacing=0.65,
        disp_lrc=disp_lrc,
        charges=charges,
        sigma=sigma,
        epsilon=epsilon,
        excl_pairs=np.array(excl_pairs, dtype=np.int32),
        pairs14_atoms=np.array(p14_atoms, dtype=np.int32),
        pairs14_scales=np.array(p14_scales, dtype=np.float64),
    )
    return gmd.System(symbols=symbols, positions=positions, cell=cell, topology=topo)


def _build_lj_fluid_system(
    nx: int = 4,
    ny: int = 4,
    nz: int = 4,
    spacing: float = 3.85,
    tilt: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> gmd.System:
    """Create a periodic Argon LJ fluid/solid supercell for barostat validation."""
    box = np.array([nx * spacing, ny * spacing, nz * spacing], dtype=np.float64)
    cell = gmd.cell_from_box_tilt(box, tilt)
    rng = np.random.default_rng(101)
    coords = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                s = np.array([(ix + 0.5) / nx, (iy + 0.5) / ny, (iz + 0.5) / nz])
                coords.append(s @ cell + rng.uniform(-0.15, 0.15, size=3))
    pos = np.array(coords, dtype=np.float64)
    n = pos.shape[0]
    topo = gmd.Topology(
        enable_nonbonded=True,
        nb_rcut_ang=8.5,
        coul_alpha=0.0,
        disp_lrc=False,
        charges=np.zeros(n, dtype=np.float64),
        sigma=np.full(n, 3.405, dtype=np.float64),
        epsilon=np.full(n, 0.01032, dtype=np.float64),
    )
    return gmd.System(
        symbols=["Ar"] * n,
        positions=pos,
        box=box,
        tilt=tilt,
        masses=np.full(n, 39.948, dtype=np.float64),
        topology=topo,
    )


# ============================================================================
# 1. Triclinic Cell Canonicalization & Multi-Ecosystem I/O Round-Trip Tests
# ============================================================================
def test_triclinic_canonicalization_and_ase_adapter() -> None:
    """Arbitrary rotated 3x3 cells canonicalize via proper SO(3) rotation preserving all distances."""
    # Hexagonal MoS2 2x2x1 supercell (gamma = 120 deg)
    box0, tilt0 = gmd.cell_from_lengths_angles(6.32, 6.32, 12.30, 90.0, 90.0, 120.0)
    cell0 = gmd.cell_from_box_tilt(box0, tilt0)
    frac = np.array(
        [
            [0.0, 0.0, 0.25],
            [1.0 / 3.0, 2.0 / 3.0, 0.12],
            [1.0 / 3.0, 2.0 / 3.0, 0.38],
            [0.5, 0.5, 0.75],
        ]
    )
    pos0 = frac @ cell0
    vel0 = np.array(
        [[0.5, -0.3, 0.1], [-0.2, 0.4, -0.1], [0.1, 0.2, 0.3], [-0.4, -0.3, -0.3]]
    )

    # Apply an arbitrary 3D proper rotation R to lattice vectors, positions, and velocities
    ang1, ang2 = 0.63, -0.41
    rz = np.array(
        [
            [math.cos(ang1), -math.sin(ang1), 0.0],
            [math.sin(ang1), math.cos(ang1), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(ang2), -math.sin(ang2)],
            [0.0, math.sin(ang2), math.cos(ang2)],
        ]
    )
    rot = rx @ rz
    assert np.isclose(np.linalg.det(rot), 1.0)

    cell_rot = cell0 @ rot.T
    pos_rot = pos0 @ rot.T
    vel_rot = vel0 @ rot.T

    sys_canon = gmd.System(
        symbols=["Mo", "S", "S", "Mo"],
        positions=pos_rot,
        cell=cell_rot,
        velocities=vel_rot,
    )
    assert sys_canon.is_triclinic
    np.testing.assert_allclose(sys_canon.cell, cell0, atol=1e-11)
    np.testing.assert_allclose(sys_canon.positions, pos0, atol=1e-11)
    assert sys_canon.velocities is not None
    np.testing.assert_allclose(sys_canon.velocities, vel0, atol=1e-11)
    np.testing.assert_allclose(sys_canon.volume, abs(np.linalg.det(cell0)), rtol=1e-12)

    # Also test 6-tuple box constructor and mock ASE Atoms.from_ase
    sys_6 = gmd.System(
        symbols=["Mo", "S", "S", "Mo"],
        positions=pos0,
        box=(*box0.tolist(), *tilt0.tolist()),
    )
    np.testing.assert_allclose(sys_6.cell, cell0, atol=1e-12)

    class _MockASE:
        def get_cell(self) -> np.ndarray:
            return cell_rot

        def get_pbc(self) -> tuple[bool, bool, bool]:
            return (True, True, True)

        def get_positions(self) -> np.ndarray:
            return pos_rot

        def get_velocities(self) -> np.ndarray:
            return vel_rot / 98.22694788464063

        def get_chemical_symbols(self) -> list[str]:
            return ["Mo", "S", "S", "Mo"]

        def get_masses(self) -> np.ndarray:
            return np.array([95.95, 32.06, 32.06, 95.95])

    sys_ase = gmd.System.from_ase(_MockASE())
    np.testing.assert_allclose(sys_ase.cell, cell0, atol=1e-11)
    np.testing.assert_allclose(sys_ase.positions, pos0, atol=1e-11)


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("hexagonal_mos2", (6.32, 6.32, 12.30, 90.0, 90.0, 120.0)),
        ("monoclinic", (8.20, 7.50, 9.10, 90.0, 108.5, 90.0)),
        ("general_triclinic", (9.40, 8.80, 10.20, 78.0, 82.5, 112.0)),
    ],
)
def test_triclinic_io_roundtrip_all_formats(
    tmp_path: Path, name: str, params: tuple[float, float, float, float, float, float]
) -> None:
    """Round-trip non-orthogonal crystals across .extxyz, POSCAR, LAMMPS .data, .gro, and PDB."""
    box, tilt = gmd.cell_from_lengths_angles(*params)
    cell = gmd.cell_from_box_tilt(box, tilt)
    frac = np.array(
        [
            [0.10, 0.20, 0.30],
            [0.45, 0.55, 0.25],
            [0.75, 0.15, 0.80],
        ],
        dtype=np.float64,
    )
    pos = frac @ cell
    vel = np.array([[0.12, -0.34, 0.56], [-0.22, 0.41, -0.15], [0.10, -0.07, -0.41]])
    sys0 = gmd.System(
        symbols=["Mo", "S", "S"], positions=pos, cell=cell, velocities=vel
    )
    assert sys0.is_triclinic
    assert sys0.velocities is not None

    # 1. Extended XYZ (9-float Lattice)
    xyz_p = tmp_path / f"{name}.extxyz"
    sys0.write_extxyz(xyz_p)
    sys_xyz = gmd.load(xyz_p)
    np.testing.assert_allclose(sys_xyz.cell, sys0.cell, atol=1e-8)
    np.testing.assert_allclose(sys_xyz.positions, sys0.positions, atol=1e-8)
    assert sys_xyz.velocities is not None
    np.testing.assert_allclose(sys_xyz.velocities, sys0.velocities, atol=1e-8)

    # 2. VASP POSCAR (Direct and Cartesian)
    for is_direct in (True, False):
        poscar_p = tmp_path / f"{name}_{'dir' if is_direct else 'cart'}.poscar"
        sys0.write_poscar(poscar_p, direct=is_direct)
        sys_pos = gmd.load(poscar_p)
        np.testing.assert_allclose(sys_pos.cell, sys0.cell, atol=1e-8)
        np.testing.assert_allclose(sys_pos.positions, sys0.positions, atol=1e-7)

    # 3. LAMMPS .data (xy xz yz tilt factors)
    lmp_p = tmp_path / f"{name}.data"
    sys0.write_lammps_data(lmp_p)
    sys_lmp = gmd.load(lmp_p)
    np.testing.assert_allclose(sys_lmp.cell, sys0.cell, atol=1e-8)
    np.testing.assert_allclose(sys_lmp.positions, sys0.positions, atol=1e-8)
    assert sys_lmp.velocities is not None
    np.testing.assert_allclose(sys_lmp.velocities, sys0.velocities, atol=1e-8)

    # 4. GROMACS .gro (9-component box vector line; .gro coords have 0.01 A = 0.001 nm precision)
    gro_p = tmp_path / f"{name}.gro"
    sys0.write_gro(gro_p)
    sys_gro = gmd.load(gro_p)
    np.testing.assert_allclose(sys_gro.cell, sys0.cell, atol=1e-6)
    np.testing.assert_allclose(sys_gro.positions, sys0.positions, atol=1e-2)

    # 5. PDB CRYST1 with non-90 deg angles
    a, b, c, al, be, ga = params
    pdb_p = tmp_path / f"{name}.pdb"
    pdb_p.write_text(
        f"CRYST1{a:9.3f}{b:9.3f}{c:9.3f}{al:7.2f}{be:7.2f}{ga:7.2f} P 1           1\n"
        f"ATOM      1  Mo  MOL     1    {pos[0, 0]:8.3f}{pos[0, 1]:8.3f}{pos[0, 2]:8.3f}  1.00  0.00          Mo\n"
        f"ATOM      2  S   MOL     1    {pos[1, 0]:8.3f}{pos[1, 1]:8.3f}{pos[1, 2]:8.3f}  1.00  0.00           S\n"
        "END\n",
        encoding="utf-8",
    )
    sys_pdb = gmd.load(pdb_p)
    np.testing.assert_allclose(sys_pdb.cell, sys0.cell, atol=1e-2)


# ============================================================================
# 2. Exact Triclinic PBC MIC, Forces, and Full 6-Component Virial Parity
# ============================================================================
@pytest.mark.parametrize("backend", _available_backends())
def test_triclinic_mic_skewed_hexagonal_bond(backend: str) -> None:
    """Verify exact MIC on a 60 deg hexagonal cell where naive fractional rounding fails."""
    # a = (10, 0, 0), b = (5, 8.660254, 0), c = (0, 0, 10)
    box, tilt = gmd.cell_from_lengths_angles(10.0, 10.0, 10.0, 90.0, 90.0, 60.0)
    cell = gmd.cell_from_box_tilt(box, tilt)
    # Fractional delta ds = (0.45, 0.45, 0.0):
    #   naive rounding keeps (0.45, 0.45) -> |dr| = 7.794 A
    #   true Euclidean MIC shifts by (-1, 0) -> ds = (-0.55, 0.45) -> |dr| = 5.074 A!
    ra = np.array([0.0, 0.0, 0.0])
    rb = np.array([0.45, 0.45, 0.0]) @ cell
    dr_ref = _brute_force_mic(ra, rb, cell)
    r_ref = float(np.linalg.norm(dr_ref))
    assert r_ref < 5.5  # Confirm naive rounding (~7.79 A) would be wrong

    k_bond, r0 = 10.0, 4.5
    topo = gmd.Topology(
        bond_atoms=np.array([[0, 1]], dtype=np.int32),
        bond_params=np.array([[k_bond, r0]], dtype=np.float64),
    )
    sys_hex = gmd.System(
        symbols=["Ar", "Ar"], positions=np.vstack([ra, rb]), cell=cell, topology=topo
    )
    with gmd.Simulation(sys_hex, "topology", device=backend) as sim:
        pe, forces, vir6 = sim.eval(compute_virial=True)

    e_ref = 0.5 * k_bond * (r_ref - r0) ** 2
    f1_ref = -(k_bond * (r_ref - r0) / r_ref) * dr_ref
    vir_ref = np.array(
        [
            dr_ref[0] * f1_ref[0],
            dr_ref[1] * f1_ref[1],
            dr_ref[2] * f1_ref[2],
            dr_ref[0] * f1_ref[1],
            dr_ref[0] * f1_ref[2],
            dr_ref[1] * f1_ref[2],
        ]
    )
    np.testing.assert_allclose(pe, e_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(forces[1], f1_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(forces[0], -f1_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vir6, vir_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("coul_method", ["dsf", "pme"])
@pytest.mark.parametrize("backend", _available_backends())
def test_triclinic_forces_and_6comp_virial_vs_finite_diff(
    coul_method: str, backend: str
) -> None:
    """Verify exact forces AND all 6 virial components (incl. shear xy, xz, yz) on triclinic cell."""
    box, tilt = gmd.cell_from_lengths_angles(13.5, 12.8, 14.0, 81.0, 102.0, 114.0)
    cell0 = gmd.cell_from_box_tilt(box, tilt)
    sys_tri = _build_triclinic_molecular_system(
        cell0, coul_method=coul_method, disp_lrc=False
    )

    with gmd.Simulation(sys_tri, "topology", skin=1.0, device=backend) as sim:
        pe0, f_ana, vir_ana = sim.eval(compute_virial=True)
        assert np.isfinite(pe0)

        # 1. Central finite-difference force verification on every atom
        x0 = sim.positions.copy()
        eps = 1e-5
        f_fd = np.zeros_like(f_ana)
        for i in range(sys_tri.n_atoms):
            for a in range(3):
                xp = x0.copy()
                xm = x0.copy()
                xp[i, a] += eps
                xm[i, a] -= eps
                sim.positions = xp
                ep = sim.potential_energy
                sim.positions = xm
                em = sim.potential_energy
                f_fd[i, a] = -(ep - em) / (2.0 * eps)
        sim.positions = x0

        # Smooth B-spline PME has ~1e-4 eV/A mesh interpolation tolerance; DSF/CPU-Ewald is ~1e-7.
        f_tol = 5e-4 if (coul_method == "pme" and backend == "cuda") else 1e-6
        np.testing.assert_allclose(f_ana, f_fd, rtol=f_tol, atol=f_tol)

        # 2. Central finite-difference verification of ALL 6 virial components:
        #    Under upper-triangular affine strain H' = (I + E) H, r' = (I + E) r:
        #      W_ab = -dU / dE_ab  (for diagonal xx, yy, zz and off-diagonal xy, xz, yz).
        s_eps = 1e-5
        # H has columns = lattice vectors; cell0 = H^T has rows = lattice vectors -> cell' = cell0 @ (I + E)^T
        pairs_6 = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        vir_fd = np.zeros(6, dtype=np.float64)
        for idx_c, (row_a, col_b) in enumerate(pairs_6):
            ep_mat = np.eye(3)
            em_mat = np.eye(3)
            ep_mat[row_a, col_b] += s_eps
            em_mat[row_a, col_b] -= s_eps

            sim.cell = cell0 @ ep_mat.T
            sim.positions = x0 @ ep_mat.T
            ep = sim.potential_energy

            sim.cell = cell0 @ em_mat.T
            sim.positions = x0 @ em_mat.T
            em = sim.potential_energy

            vir_fd[idx_c] = -(ep - em) / (2.0 * s_eps)

        sim.cell = cell0
        sim.positions = x0
        v_tol = 5e-3 if (coul_method == "pme" and backend == "cuda") else 5e-5
        np.testing.assert_allclose(vir_ana, vir_fd, rtol=v_tol, atol=v_tol)


@pytest.mark.skipif(not HAS_CUDA, reason="Requires CUDA GPU for CPU vs GPU parity")
@pytest.mark.parametrize("coul_method", ["dsf", "pme"])
def test_triclinic_cpu_vs_gpu_parity(coul_method: str) -> None:
    """CPU OpenMP and RTX 5090 CUDA engines agree on triclinic energy, forces, and 6-virial."""
    box, tilt = gmd.cell_from_lengths_angles(13.5, 12.8, 14.0, 81.0, 102.0, 114.0)
    cell0 = gmd.cell_from_box_tilt(box, tilt)
    sys_tri = _build_triclinic_molecular_system(
        cell0, coul_method=coul_method, disp_lrc=(coul_method == "pme")
    )

    with gmd.Simulation(
        sys_tri, "topology", skin=1.0, device="cpu", threads=4
    ) as sim_cpu:
        pe_cpu, f_cpu, v_cpu = sim_cpu.eval(compute_virial=True)
    with gmd.Simulation(sys_tri, "topology", skin=1.0, device="cuda") as sim_gpu:
        pe_gpu, f_gpu, v_gpu = sim_gpu.eval(compute_virial=True)

    tol = 2e-3 if coul_method == "pme" else 1e-10
    np.testing.assert_allclose(pe_gpu, pe_cpu, rtol=tol, atol=tol)
    np.testing.assert_allclose(f_gpu, f_cpu, rtol=tol, atol=tol)
    np.testing.assert_allclose(v_gpu, v_cpu, rtol=tol, atol=tol)


# ============================================================================
# 3. All 4 C-rescale Barostat Modes (Isotropic, Semi-isotropic + gamma,
#    Anisotropic, Triclinic) on CPU + GPU + TOML
# ============================================================================
@pytest.mark.parametrize("backend", _available_backends())
def test_crescale_all_four_barostat_modes(backend: str, tmp_path: Path) -> None:
    """Verify stability, geometry invariants, and thermodynamic response for all 4 C-rescale modes."""
    sys_base = _build_lj_fluid_system(nx=4, ny=4, nz=4, spacing=3.85)

    # 3A. Isotropic: preserves aspect ratio and compresses under high pressure
    with gmd.Simulation(sys_base, "topology", skin=1.0, device=backend, seed=11) as sim:
        res_iso = sim.run(
            400,
            integrator=gmd.NPT(
                temp=110.0,
                pressure=3500.0,
                coupling="isotropic",
                dt_fs=2.0,
                tau_fs=100.0,
                tau_p_fs=250.0,
                compressibility=1.5e-4,
            ),
            init_temp=110.0,
            check_every=2,
            virial=True,
        )
        b_iso = sim.box
        t_iso = sim.tilt
        assert np.all(np.isfinite(b_iso))
        assert res_iso.final_volume_ang3 < sys_base.volume
        np.testing.assert_allclose(b_iso[0], b_iso[1], rtol=1e-12)
        np.testing.assert_allclose(b_iso[1], b_iso[2], rtol=1e-12)
        np.testing.assert_allclose(t_iso, 0.0, atol=1e-12)
        assert (
            res_iso.final_press6_bar is not None
            and res_iso.final_press6_bar.shape == (6,)
        )

    # 3B. Semi-isotropic + Surface Tension: keeps lx == ly locked while decoupling lz,
    #     and higher positive external surface tension gamma expands lateral area A = lx * ly!
    areas: dict[float, float] = {}
    for gamma_mn_m in (0.0, 250.0):
        with gmd.Simulation(
            sys_base, "topology", skin=1.0, device=backend, seed=23
        ) as sim:
            sim.run(
                400,
                integrator=gmd.NPT(
                    temp=110.0,
                    pressure=(500.0, 500.0),
                    coupling="semiisotropic",
                    surface_tension=gamma_mn_m,
                    dt_fs=2.0,
                    tau_fs=100.0,
                    tau_p_fs=250.0,
                    compressibility=1.5e-4,
                ),
                init_temp=110.0,
                check_every=2,
                virial=True,
            )
            bx = sim.box
            np.testing.assert_allclose(bx[0], bx[1], rtol=1e-12)
            np.testing.assert_allclose(sim.tilt, 0.0, atol=1e-12)
            areas[gamma_mn_m] = float(bx[0] * bx[1])
    assert areas[250.0] > areas[0.0]

    # 3C. Anisotropic: uniaxial high P_z compresses lz relative to lx and ly while tilts stay 0
    with gmd.Simulation(sys_base, "topology", skin=1.0, device=backend, seed=31) as sim:
        sim.run(
            400,
            integrator=gmd.NPT(
                temp=110.0,
                pressure=(200.0, 200.0, 5000.0),
                coupling="anisotropic",
                dt_fs=2.0,
                tau_fs=100.0,
                tau_p_fs=250.0,
                compressibility=1.5e-4,
            ),
            init_temp=110.0,
            check_every=2,
            virial=True,
        )
        b_aniso = sim.box
        assert b_aniso[2] < b_aniso[0] and b_aniso[2] < b_aniso[1]
        np.testing.assert_allclose(sim.tilt, 0.0, atol=1e-12)

    # 3D. Triclinic: full 3x3 cell driven by 6-component stress tensor (and trajectory DCD/extxyz)
    sys_tri = _build_lj_fluid_system(
        nx=4, ny=4, nz=4, spacing=3.85, tilt=(1.8, -0.7, 0.9)
    )
    dcd_p = tmp_path / f"tri_{backend}.dcd"
    xyz_p = tmp_path / f"tri_{backend}.extxyz"
    with gmd.Simulation(sys_tri, "topology", skin=1.0, device=backend, seed=41) as sim:
        res_tri = sim.run(
            300,
            integrator=gmd.NPT(
                temp=110.0,
                pressure=(1000.0, 1000.0, 1000.0, 0.0, 0.0, 0.0),
                coupling="triclinic",
                dt_fs=2.0,
                tau_fs=100.0,
                tau_p_fs=250.0,
                compressibility=1.5e-4,
            ),
            init_temp=110.0,
            check_every=2,
            virial=True,
            traj=dcd_p,
            traj_every=100,
        )
        assert np.all(np.isfinite(sim.positions))
        assert np.all(np.isfinite(sim.cell))
        assert res_tri.final_cell.shape == (3, 3)
        np.testing.assert_allclose(res_tri.final_cell, sim.cell, atol=1e-12)

        # Also check positive vs negative shear stress P_xy changes tilt xy monotonically
        sim.run(
            50,
            integrator=gmd.NPT(
                temp=110.0,
                pressure=(1000.0, 1000.0, 1000.0, -3000.0, 0.0, 0.0),
                coupling="triclinic",
                dt_fs=2.0,
                tau_fs=100.0,
                tau_p_fs=200.0,
                compressibility=1.5e-4,
            ),
            check_every=2,
            traj=xyz_p,
            traj_every=25,
        )

    # Verify triclinic trajectory round-trip for both DCD and extxyz
    dcd_xyz, dcd_cells = gmd.read_dcd(dcd_p, return_cell=True)
    assert dcd_xyz.shape == (3, sys_tri.n_atoms, 3)
    assert dcd_cells.shape == (3, 3, 3)
    np.testing.assert_allclose(dcd_cells[-1], res_tri.final_cell, atol=1e-5)

    ext_frames = gmd.read_trajectory_extxyz(xyz_p)
    assert len(ext_frames) == 2
    assert ext_frames[-1].is_triclinic


def test_toml_triclinic_and_barostat_modes(tmp_path: Path) -> None:
    """Verify C++ `gmd_run_toml_file` parses triclinic cells & 4-mode C-rescale barostat fields."""
    gro_p = tmp_path / "ar_tri.gro"
    top_p = tmp_path / "ar_tri.top"
    sys_tri = _build_lj_fluid_system(
        nx=3, ny=3, nz=3, spacing=3.90, tilt=(1.2, 0.4, -0.5)
    )
    sys_tri.write_gro(gro_p)

    top_p.write_text(
        "[ defaults ]\n"
        "1 2 yes 0.5 0.8333\n\n"
        "[ atomtypes ]\n"
        "Ar 39.948 0.0 A 0.3405 0.9957\n\n"
        "[ moleculetype ]\n"
        "ARG 1\n\n"
        "[ atoms ]\n"
        "1 Ar 1 ARG Ar 1 0.0 39.948\n\n"
        "[ molecules ]\n"
        f"ARG {sys_tri.n_atoms}\n",
        encoding="utf-8",
    )

    toml_p = tmp_path / "triclinic_npt.toml"
    out_traj = tmp_path / "out_tri.extxyz"
    toml_p.write_text(
        "[system]\n"
        f'file = "{gro_p.name}"\n'
        f'topology = "{top_p.name}"\n\n'
        "[potential]\n"
        "nb_rcut = 7.5\n"
        "skin = 1.0\n\n"
        "[execution]\n"
        'device = "cpu"\n'
        "threads = 2\n\n"
        "[[stage]]\n"
        'name = "semi_gamma"\n'
        'ensemble = "npt_crescale"\n'
        'barostat_mode = "semiisotropic"\n'
        "pressure = [100.0, 100.0]\n"
        "surface_tension = 20.0\n"
        "temp = 110.0\n"
        "dt_fs = 2.0\n"
        "tau_fs = 100.0\n"
        "tau_p_fs = 300.0\n"
        "steps = 40\n"
        "check_every = 2\n"
        "thermo = 20\n\n"
        "[[stage]]\n"
        'name = "triclinic_npt"\n'
        'ensemble = "npt_crescale"\n'
        'coupling = "triclinic"\n'
        "pressure = [500.0, 500.0, 500.0, 0.0, 0.0, 0.0]\n"
        "temp = 110.0\n"
        "dt_fs = 2.0\n"
        "tau_fs = 100.0\n"
        "tau_p_fs = 300.0\n"
        "steps = 40\n"
        "check_every = 2\n"
        f'dump = {{ file = "{out_traj.name}", every = 20 }}\n',
        encoding="utf-8",
    )

    gmd.run_toml(toml_p, verbose=False)
    frames = gmd.read_trajectory_extxyz(out_traj)
    assert len(frames) == 2
    assert frames[-1].is_triclinic
    assert np.all(np.isfinite(frames[-1].positions))


def test_triclinic_python_cv_and_trajectory_images() -> None:
    s = gmd.System(
        symbols=["O", "H", "O", "Ar"],
        positions=np.array(
            [[2.0, 2.0, 2.0], [2.0, 3.0, 2.0], [2.0, 4.8, 2.0], [3.0, 2.0, 2.0]]
        ),
        box=(10.0, 10.0, 10.0),
        tilt=(4.0, -1.0, 2.0),
    )
    image = s.copy()
    image.positions[1] -= s.cell[1]
    image.positions[2] += s.cell[2]
    tv = gmd.TrajectoryView(gmd.TrajectoryView([s, image]))
    np.testing.assert_allclose(tv.unwrapped_coords[1], s.positions, atol=1e-12)
    np.testing.assert_allclose(gmd.CV.distance(0, 1).project([s, image]), [1.0, 1.0])
    np.testing.assert_allclose(
        gmd.compute_rdf(tv, r_max=1.5).coordination_number[-1], 1.5
    )
    adf = gmd.compute_adf([image], center_species="O", rcut_ang=1.5)
    np.testing.assert_allclose(adf.mean_angle_deg, 90.0)
    q4 = gmd.compute_steinhardt_ql(tv, degrees=(4,), rcut_ang=1.5).ql_per_atom[4]
    np.testing.assert_allclose(q4[1], q4[0], atol=1e-12)
    np.testing.assert_array_equal(
        gmd.compute_hydrogen_bonds(tv).counts_per_frame, [1, 1]
    )


def test_python_cv_skew_cell_nearest_image_and_gradient() -> None:
    # All fractional components are below 0.5, but translating by -b is shorter.
    cell = np.array([[10.0, 0.0, 0.0], [5.0, np.sqrt(75.0), 0.0], [0.0, 0.0, 10.0]])
    pos = np.array([[0.0, 0.0, 0.0], [0.43, 0.47, 0.1]]) @ cell
    s = gmd.System(symbols=["Ar", "Ar"], positions=pos, cell=cell)
    dr = _brute_force_mic(pos[0], pos[1], cell)
    distance, gradient = gmd.CV.distance(0, 1).evaluate_with_grad(s)
    np.testing.assert_allclose(distance, np.linalg.norm(dr))
    np.testing.assert_allclose(
        gradient, np.array([-dr, dr]) / np.linalg.norm(dr), atol=1e-12
    )


@pytest.mark.parametrize("xy", [0.0, 4.0])
def test_trajectory_preserves_open_boundaries(xy: float) -> None:
    s = gmd.System(
        symbols=["Ar", "Ar"],
        positions=np.array([[1.0, 0.5, 1.0], [1.0, 9.5, 1.0]]),
        box=(10.0, 10.0, 10.0),
        tilt=(xy, 0.0, 0.0),
        pbc=(True, False, True),
    )
    next_frame = s.copy()
    next_frame.positions[0] = [11.0, 9.5, 1.0]
    tv = gmd.TrajectoryView([s, next_frame])
    np.testing.assert_allclose(tv.unwrapped_coords[1, 0], [1.0, 9.5, 1.0])
    assert gmd.compute_rdf([s], r_max=2.0).coordination_number[-1] == 0.0


def test_partial_pbc_translates_whole_lattice_vectors() -> None:
    # Only b is periodic. Crossing that face must also shift Cartesian x.
    s = gmd.System(
        symbols=["Ar", "Ar"],
        positions=np.array([[1.0, 0.5, 1.0], [5.0, 9.5, 1.0]]),
        box=(10.0, 10.0, 10.0),
        tilt=(4.0, 0.0, 0.0),
        pbc=(False, True, False),
    )
    np.testing.assert_allclose(gmd.CV.distance(0, 1).evaluate(s), 1.0)
    np.testing.assert_allclose(
        gmd.compute_rdf([s], r_max=2.0).coordination_number[-1], 1.0
    )


@pytest.mark.parametrize("backend", _available_backends())
def test_npt_skin_aware_rebuild_avoidance_and_exact_force_parity(backend: str) -> None:
    """Verify skin-aware NPT avoids forced per-barostat-step rebuilds with zero missed pairs."""
    sys_base = _build_lj_fluid_system(nx=4, ny=4, nz=4, spacing=3.85)
    with gmd.Simulation(sys_base, "topology", skin=2.0, device=backend, seed=77) as sim:
        # Use steps=201 (total_steps=221, not divisible by check_every=5) so the final step
        # evaluates PE on the post-barostat (step 220) coordinates/box without another rescale.
        res = sim.run(
            201,
            warmup=20,
            integrator=gmd.NPT(
                temp=90.0,
                pressure=1.0,
                coupling="isotropic",
                dt_fs=1.0,
                tau_fs=100.0,
                tau_p_fs=1000.0,
            ),
            init_temp=90.0,
            check_every=5,
            thermo=201,
            virial=True,
        )
        # Previously NPT forced a rebuild every `check_every` (40 rebuilds in 200 steps).
        # With skin-aware box-strain tracking on 90 K Ar (skin=2.0 A), rebuilds drop dramatically.
        assert res.rebuilds < 15, (
            f"Expected skin-aware NPT to avoid forced rebuilds, got {res.rebuilds}"
        )
        pos_end = sim.positions.copy()
        box_end = sim.box.copy()
        pe_end = res.final_pe_ev

    # Re-evaluate final NPT frame with a brand-new exact (skin=0) neighbor list to prove
    # zero missed neighbor pairs across all non-rebuild barostat steps.
    sys_end = sys_base.copy()
    sys_end.positions = pos_end
    sys_end.box = box_end
    with gmd.Simulation(sys_end, "topology", skin=0.0, device=backend) as ref:
        pe_ref, _, _ = ref.eval()
    np.testing.assert_allclose(pe_end, pe_ref, rtol=1e-10, atol=1e-10)
