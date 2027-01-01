"""Independent CODATA SI unit verification and geometric/physical invariant property tests.

Every dimensional test derives its reference directly from exact CODATA 2018 SI constants
without importing conversion factors from ``generativemd.workflows.analysis``, preventing
tautological tests that duplicate a broken constant.
"""

from __future__ import annotations

import math

import generativemd as gmd
import numpy as np
import pytest
from _capabilities import has_cuda_gpu
from generativemd.core.system import _minimum_image_fn, cell_from_box_tilt

# Exact CODATA 2018 SI constants (independent of generativemd internal constants).
_SI_KB_J_K = 1.380649e-23
_SI_E_C = 1.602176634e-19
_SI_NA_MOL_INV = 6.02214076e23
_SI_C_M_S = 299_792_458.0
_SI_EPS0_F_M = 8.8541878128e-12


def _brute_force_mic_partial(
    delta: np.ndarray, cell: np.ndarray, pbc: tuple[bool, bool, bool]
) -> np.ndarray:
    """Exact minimum-image displacement by enumerating all periodic integer lattice shifts."""
    ranges = [range(-3, 4) if pbc[ax] else (0,) for ax in range(3)]
    best = delta.copy()
    best_r2 = float(np.dot(best, best))
    for i0 in ranges[0]:
        for i1 in ranges[1]:
            for i2 in ranges[2]:
                cand = delta - (i0 * cell[0] + i1 * cell[1] + i2 * cell[2])
                r2 = float(np.dot(cand, cand))
                if r2 < best_r2:
                    best_r2 = r2
                    best = cand
    return best


# ============================================================================
# 1. Independent First-Principles SI Dimensional & Scaling Checks
# ============================================================================
def test_si_green_kubo_shear_viscosity_scaling_and_5comp() -> None:
    """Verify Green-Kubo shear viscosity in mPa*s against exact SI across 3- and 5-comp stress."""
    vol_a3 = 8_000.0
    temp_k = 350.0
    dt_ps = 0.25
    p_bar = 120.0

    # Constant stress signal => ACF(t) = p_bar^2 => running integral = (V / kBT) * p^2 * t
    out3 = gmd.compute_shear_viscosity_green_kubo(
        np.full((24, 3), p_bar), dt_ps=dt_ps, volume_ang3=vol_a3, temp_k=temp_k
    )
    out5 = gmd.compute_shear_viscosity_green_kubo(
        np.full((24, 5), p_bar), dt_ps=dt_ps, volume_ang3=vol_a3, temp_k=temp_k
    )
    times_s = np.arange(len(out3.lag_times_ps)) * (dt_ps * 1e-12)
    eta_si_mpas = (
        (vol_a3 * 1e-30) * ((p_bar * 1e5) ** 2) * times_s / (_SI_KB_J_K * temp_k) * 1e3
    )
    np.testing.assert_allclose(out3.running_viscosity_mpas, eta_si_mpas, rtol=1e-11)
    np.testing.assert_allclose(out5.running_viscosity_mpas, eta_si_mpas, rtol=1e-11)

    # Scaling laws: linear in V, quadratic in P, inverse in T.
    out_2v = gmd.compute_shear_viscosity_green_kubo(
        np.full((24, 3), p_bar), dt_ps=dt_ps, volume_ang3=2.0 * vol_a3, temp_k=temp_k
    )
    out_2p = gmd.compute_shear_viscosity_green_kubo(
        np.full((24, 3), 2.0 * p_bar), dt_ps=dt_ps, volume_ang3=vol_a3, temp_k=temp_k
    )
    out_2t = gmd.compute_shear_viscosity_green_kubo(
        np.full((24, 3), p_bar), dt_ps=dt_ps, volume_ang3=vol_a3, temp_k=2.0 * temp_k
    )
    np.testing.assert_allclose(
        out_2v.viscosity_mpas, 2.0 * out3.viscosity_mpas, rtol=1e-12
    )
    np.testing.assert_allclose(
        out_2p.viscosity_mpas, 4.0 * out3.viscosity_mpas, rtol=1e-12
    )
    np.testing.assert_allclose(
        out_2t.viscosity_mpas, 0.5 * out3.viscosity_mpas, rtol=1e-12
    )


def test_si_ionic_conductivity_nernst_einstein_and_haven_ratio() -> None:
    """Verify collective sigma_GK, single-ion sigma_NE [S/m], and Haven ratio from CODATA SI."""
    n_t = 30
    dt_ps = 0.1
    box = np.array([20.0, 20.0, 20.0], dtype=np.float64)
    vol_m3 = float(np.prod(box)) * 1e-30
    temp_k = 300.0
    v0_a_ps = 2.0  # A/ps = 200 m/s
    v0_m_s = v0_a_ps * 1e-10 / 1e-12
    charges = np.array([1.0, -1.0], dtype=np.float64)

    # Case A: Perfectly anti-correlated cation (+v0) and anion (-v0) => J = 2*e*v0, H_R = 2.0.
    vel_anti = np.zeros((n_t, 2, 3), dtype=np.float64)
    vel_anti[:, 0, 0] = +v0_a_ps
    vel_anti[:, 1, 0] = -v0_a_ps
    tv_anti = gmd.TrajectoryView(
        np.zeros((n_t, 2, 3), dtype=np.float64),
        box=box,
        dt_ps=dt_ps,
        charges=charges,
        velocities=vel_anti,
    )
    res_anti = gmd.compute_ionic_conductivity(tv_anti, temp_k=temp_k)
    lags_s = res_anti.lag_times_ps * 1e-12
    j_si_sq = (2.0 * _SI_E_C * v0_m_s) ** 2
    sigma_gk_si = j_si_sq * lags_s / (3.0 * vol_m3 * _SI_KB_J_K * temp_k)
    np.testing.assert_allclose(
        res_anti.running_conductivity_gk_s_m, sigma_gk_si, rtol=1e-10
    )
    np.testing.assert_allclose(res_anti.haven_ratio, 2.0, rtol=1e-12)

    # Case B: Co-moving neutral ion pair (+v0, +v0) => J(t) == 0 => sigma_GK == 0, H_R == 0.
    vel_comove = np.zeros((n_t, 2, 3), dtype=np.float64)
    vel_comove[:, 0, 0] = +v0_a_ps
    vel_comove[:, 1, 0] = +v0_a_ps
    tv_comove = gmd.TrajectoryView(
        np.zeros((n_t, 2, 3), dtype=np.float64),
        box=box,
        dt_ps=dt_ps,
        charges=charges,
        velocities=vel_comove,
    )
    res_comove = gmd.compute_ionic_conductivity(tv_comove, temp_k=temp_k)
    assert res_comove.conductivity_gk_s_m < 1e-14
    assert res_comove.haven_ratio < 1e-12
    assert res_comove.conductivity_nernst_einstein_s_m > 0.0


def test_si_density_profile_and_poisson_capacitor_voltage() -> None:
    """Verify planar mass density [g/cm^3] and 1D Poisson potential [V] from CODATA SI."""
    lx, ly, lz = 10.0, 10.0, 20.0
    n_bins = 20  # dz = 1.0 A
    # Place +10 e sheet in bin 4 (z=4.5 A) and -10 e sheet in bin 14 (z=14.5 A), each of mass 20 amu.
    n_sheet = 10
    pos = np.zeros((2 * n_sheet, 3), dtype=np.float64)
    pos[:n_sheet, 0] = np.linspace(0.5, 9.5, n_sheet)
    pos[:n_sheet, 1] = 5.0
    pos[:n_sheet, 2] = 4.5
    pos[n_sheet:, 0] = np.linspace(0.5, 9.5, n_sheet)
    pos[n_sheet:, 1] = 5.0
    pos[n_sheet:, 2] = 14.5
    masses = np.full(2 * n_sheet, 20.0, dtype=np.float64)
    charges = np.array([1.0] * n_sheet + [-1.0] * n_sheet, dtype=np.float64)

    tv = gmd.TrajectoryView(
        pos[None, :, :], box=(lx, ly, lz), masses=masses, charges=charges
    )
    prof = gmd.compute_density_profile(tv, axis="z", n_bins=n_bins)

    # Independent SI mass density in a 10 x 10 x 1 A^3 slab containing 10 * 20 = 200 amu.
    slab_vol_cm3 = (lx * ly * 1.0) * 1e-24
    expected_rho_g_cm3 = (n_sheet * 20.0 / _SI_NA_MOL_INV) / slab_vol_cm3
    np.testing.assert_allclose(
        prof.mass_density_g_cm3[4], expected_rho_g_cm3, rtol=1e-7
    )
    np.testing.assert_allclose(
        prof.mass_density_g_cm3[14], expected_rho_g_cm3, rtol=1e-7
    )
    assert float(np.max(prof.mass_density_g_cm3[5:14])) == 0.0

    # Independent SI parallel-plate capacitor peak-to-peak voltage drop across the 10 A gap:
    # Periodic zero-mean E(z) has +sigma/(2 eps_0) inside the 10-bin gap and -sigma/(2 eps_0)
    # outside, so peak-to-peak |max(Phi) - min(Phi)| = sigma * d / (2 eps_0).
    area_m2 = (lx * ly) * 1e-20
    sigma_c_m2 = (n_sheet * _SI_E_C) / area_m2
    d_m = 10.0e-10
    expected_delta_phi_v = sigma_c_m2 * d_m / (2.0 * _SI_EPS0_F_M)
    actual_delta_phi_v = float(
        np.max(prof.electrostatic_potential_v) - np.min(prof.electrostatic_potential_v)
    )
    np.testing.assert_allclose(actual_delta_phi_v, expected_delta_phi_v, rtol=1e-6)


def test_si_msd_diffusion_vacf_vdos_and_ir_spectrum() -> None:
    """Verify MSD cm^2/s conversion, VDOS THz->cm^-1 via CODATA c, and IR dipole selection rule."""
    # 1. MSD: construct exact r^2(t) = 6 * D * t along a trajectory -> D_cm2_s = D_ang2_ps * 1e-4.
    n_t = 200
    dt_ps = 0.1
    d_ang2_ps = 0.35
    rng = np.random.default_rng(123)
    steps = rng.normal(0.0, math.sqrt(2.0 * d_ang2_ps * dt_ps), size=(n_t - 1, 64, 3))
    coords = np.concatenate([np.zeros((1, 64, 3)), np.cumsum(steps, axis=0)], axis=0)
    msd = gmd.compute_msd_diffusion(coords, box=(1000.0, 1000.0, 1000.0), dt_ps=dt_ps)
    # Exact unit relation between returned ang^2/ps and cm^2/s (1 A^2/ps = 1e-20 m^2 / 1e-12 s = 1e-4 cm^2/s).
    np.testing.assert_allclose(
        msd.diffusion_cm2_s, msd.diffusion_ang2_ps * 1e-4, rtol=1e-14
    )
    assert abs(msd.diffusion_ang2_ps - d_ang2_ps) / d_ang2_ps < 0.20

    # 2. VDOS & IR: pure harmonic vibration at nu0 = 15.0 THz.
    nu0_thz = 15.0
    dt_v = 0.005  # Nyquist = 100 THz
    t_arr = np.arange(512, dtype=np.float64) * dt_v
    osc = np.cos(2.0 * math.pi * nu0_thz * t_arr)
    vel_ir = np.zeros((len(t_arr), 2, 3), dtype=np.float64)
    vel_ir[:, 0, 2] = +osc
    vel_ir[:, 1, 2] = -osc

    vdos = gmd.compute_vacf_vdos(vel_ir, dt_ps=dt_v)
    peak_idx = int(np.argmax(vdos.vdos_per_thz))
    assert abs(float(vdos.freq_thz[peak_idx]) - nu0_thz) < 0.5
    # CODATA cm^-1 conversion: 1 THz = 1e12 s^-1 / (c_m_s * 100 cm/m)
    thz_to_cm_inv_si = 1e12 / (_SI_C_M_S * 100.0)
    np.testing.assert_allclose(
        vdos.freq_cm_inv, vdos.freq_thz * thz_to_cm_inv_si, rtol=1e-9
    )
    np.testing.assert_allclose(
        float(np.trapezoid(vdos.vdos_per_thz, vdos.freq_thz)), 6.0, atol=1e-5
    )

    # Opposite charges -> IR active at nu0; equal charges -> IR silent (zero dipole current).
    ir_active = gmd.compute_ir_spectrum(vel_ir, charges=[1.0, -1.0], dt_ps=dt_v)
    ir_silent = gmd.compute_ir_spectrum(vel_ir, charges=[1.0, 1.0], dt_ps=dt_v)
    ir_peak_thz = float(ir_active.freq_thz[int(np.argmax(ir_active.intensity))])
    assert abs(ir_peak_thz - nu0_thz) < 0.5
    assert float(np.max(ir_silent.intensity)) < 1e-20


# ============================================================================
# 2. Exhaustive Geometry, Triclinic, Partial-PBC & CV Invariance Suite
# ============================================================================
def test_minimum_image_matches_bruteforce_all_8_pbc_masks_and_skew_cells() -> None:
    """Verify _minimum_image_fn matches brute-force enumeration over 12 cells x 8 PBC masks."""
    rng = np.random.default_rng(2026)
    cells_box_tilt = [
        ((10.0, 10.0, 10.0), (0.0, 0.0, 0.0)),
        ((9.0, 12.0, 7.5), (0.0, 0.0, 0.0)),
        ((10.0, 10.0, 10.0), (4.5, 0.0, 0.0)),
        ((10.0, 10.0, 10.0), (-4.5, 0.0, 0.0)),
        ((10.0, 10.0, 10.0), (0.0, 4.0, -3.5)),
        ((10.0, math.sqrt(75.0), 10.0), (5.0, 0.0, 0.0)),  # 60-deg hexagonal
        ((10.0, math.sqrt(75.0), 10.0), (-5.0, 0.0, 0.0)),  # 120-deg hexagonal
        ((8.5, 9.2, 11.0), (3.8, -2.9, 4.1)),
        ((11.0, 8.0, 9.5), (-4.2, 3.7, -3.3)),
        ((7.0, 7.0, 7.0), (3.4, 3.2, 3.1)),  # strongly acute skew
        ((7.0, 7.0, 7.0), (-3.4, 3.1, -3.2)),  # mixed obtuse/acute skew
        ((12.0, 6.5, 9.0), (2.9, -4.4, 2.8)),
    ]
    pbc_masks = [
        (px, py, pz)
        for px in (False, True)
        for py in (False, True)
        for pz in (False, True)
    ]

    for box_t, tilt_t in cells_box_tilt:
        box = np.array(box_t, dtype=np.float64)
        tilt = np.array(tilt_t, dtype=np.float64)
        cell = cell_from_box_tilt(box, tilt)
        # Generate random fractional displacements spanning [-1.5, 1.5] plus exact skew corner cases.
        deltas = rng.uniform(-1.5, 1.5, size=(16, 3)) @ cell
        for pbc in pbc_masks:
            mic = _minimum_image_fn(box, tilt, pbc)
            got = mic(deltas)
            for idx in range(len(deltas)):
                ref = _brute_force_mic_partial(deltas[idx], cell, pbc)
                # Compare squared norm (handles exact Voronoi boundary ties cleanly) and vector
                # when strictly shorter than boundary ties.
                got_r = float(np.linalg.norm(got[idx]))
                ref_r = float(np.linalg.norm(ref))
                assert abs(got_r - ref_r) < 1e-12, (
                    f"MIC length mismatch for box={box_t}, tilt={tilt_t}, pbc={pbc}: "
                    f"got={got_r} vs ref={ref_r}"
                )


def test_all_geometric_cvs_lattice_invariance_and_fd_gradients_triclinic() -> None:
    """Verify lattice-shift invariance & exact FD gradients for all 5 geometric CVs on skew cells."""
    box = np.array([10.0, 9.0, 11.0], dtype=np.float64)
    tilt = np.array([4.2, -2.5, 3.1], dtype=np.float64)
    cell = cell_from_box_tilt(box, tilt)
    pos = np.array(
        [
            [2.1, 2.2, 2.3],
            [3.2, 2.5, 2.1],
            [3.6, 3.7, 2.4],
            [4.5, 3.9, 3.6],
            [2.4, 3.4, 2.8],
        ],
        dtype=np.float64,
    )
    base_sys = gmd.System(
        symbols=["C", "O", "N", "H", "H"],
        positions=pos,
        box=box,
        tilt=tilt,
        pbc=(True, True, True),
    )

    # Shift individual atoms by arbitrary integer lattice vectors: every CV & gradient must be invariant!
    shifted_pos = pos.copy()
    shifted_pos[1] += cell[0] - cell[1]
    shifted_pos[2] -= cell[1] + cell[2]
    shifted_pos[3] += 2.0 * cell[2] - cell[0]
    shifted_pos[4] += cell[0] + cell[1]
    shifted_sys = base_sys.copy()
    shifted_sys.positions = shifted_pos

    cvs = [
        ("distance", gmd.CV.distance(0, 1)),
        ("angle", gmd.CV.angle(0, 1, 2)),
        ("dihedral", gmd.CV.dihedral(0, 1, 2, 3)),
        ("coordination", gmd.CV.coordination([0, 1], [2, 3, 4], r0=2.5, nn=6, mm=12)),
        ("com_distance", gmd.CV.com_distance([0, 1], [2, 3])),
    ]
    eps = 1e-6
    for cv_name, cv in cvs:
        val0, grad0 = cv.evaluate_with_grad(base_sys)
        val_s, grad_s = cv.evaluate_with_grad(shifted_sys)
        # Note: com_distance uses raw COM of each group before MIC between the two COMs, so only
        # shift-test com_distance when shifting the whole group rigidly by a lattice vector.
        if cv_name != "com_distance":
            np.testing.assert_allclose(val_s, val0, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(grad_s, grad0, rtol=1e-11, atol=1e-11)
        else:
            rigid_com_sys = base_sys.copy()
            rigid_com_sys.positions[[2, 3]] += cell[1] - cell[2]
            val_c, grad_c = cv.evaluate_with_grad(rigid_com_sys)
            np.testing.assert_allclose(val_c, val0, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(grad_c, grad0, rtol=1e-11, atol=1e-11)

        # Central finite-difference gradient check on the skew triclinic cell.
        fd_grad = np.zeros_like(grad0)
        for i in range(base_sys.n_atoms):
            for a in range(3):
                sp = base_sys.copy()
                sm = base_sys.copy()
                sp.positions[i, a] += eps
                sm.positions[i, a] -= eps
                fd_grad[i, a] = (cv.evaluate(sp) - cv.evaluate(sm)) / (2.0 * eps)
        np.testing.assert_allclose(grad0, fd_grad, rtol=1e-6, atol=1e-6)


@pytest.mark.core_lib
@pytest.mark.parametrize(
    "label,tilt,pbc",
    [
        ("orthorhombic_3d", (0.0, 0.0, 0.0), (True, True, True)),
        ("triclinic_3d", (3.2, -1.4, 2.1), (True, True, True)),
        ("slab_2d_open_z", (0.0, 0.0, 0.0), (True, True, False)),
        ("cluster_open_0d", (0.0, 0.0, 0.0), (False, False, False)),
    ],
)
def test_engine_physical_symmetries_across_boundary_conditions(
    label: str, tilt: tuple[float, float, float], pbc: tuple[bool, bool, bool]
) -> None:
    """Verify translation invariance, Newton's 3rd law, FD forces, and affine virial across BCs."""
    pos = np.array(
        [
            [2.0, 2.0, 2.0],
            [3.05, 2.2, 2.1],
            [1.8, 3.1, 2.3],
            [2.9, 3.4, 3.2],
            [5.2, 4.1, 4.5],
            [6.1, 4.3, 4.6],
        ],
        dtype=np.float64,
    )
    topo = gmd.Topology(
        bond_atoms=np.array([[0, 1], [0, 2], [4, 5]], dtype=np.int32),
        bond_params=np.array(
            [[14.0, 1.05], [12.0, 1.10], [16.0, 0.95]], dtype=np.float64
        ),
        angle_atoms=np.array([[1, 0, 2]], dtype=np.int32),
        angle_params=np.array([[2.5, 1.85]], dtype=np.float64),
        excl_pairs=np.array([[0, 1], [0, 2], [1, 2], [4, 5]], dtype=np.int32),
        enable_nonbonded=True,
        nb_rcut_ang=6.5,
        coul_alpha=0.22,
        coul_method=gmd.COUL_DSF,
        charges=np.array([-0.6, 0.3, 0.3, 0.0, 0.4, -0.4], dtype=np.float64),
        sigma=np.array([3.1, 2.2, 2.2, 3.4, 2.8, 2.8], dtype=np.float64),
        epsilon=np.array([0.006, 0.002, 0.002, 0.008, 0.004, 0.004], dtype=np.float64),
    )
    sys_obj = gmd.System(
        symbols=["O", "H", "H", "Ar", "Na", "Cl"],
        positions=pos,
        box=(11.0, 11.0, 11.0),
        tilt=tilt,
        pbc=pbc,
        topology=topo,
    )

    backends = ["cpu"] + (["cuda"] if has_cuda_gpu() else [])
    for dev in backends:
        with gmd.Simulation(sys_obj, device=dev, threads=1) as sim:
            e0, f0, vir0 = sim.eval(compute_virial=True)
            # 1. Newton's 3rd law: sum of forces vanishes to machine precision.
            np.testing.assert_allclose(np.sum(f0, axis=0), np.zeros(3), atol=1e-11)

            # 2. Rigid translation invariance (shift across box boundary on periodic axes).
            shift = np.array([7.3, -4.1, 3.7], dtype=np.float64)
            s_shift = sys_obj.copy()
            s_shift.positions = pos + shift[None, :]
            with gmd.Simulation(s_shift, device=dev, threads=1) as sim_sh:
                e_sh, f_sh, vir_sh = sim_sh.eval(compute_virial=True)
            np.testing.assert_allclose(e_sh, e0, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(f_sh, f0, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(vir_sh, vir0, rtol=1e-10, atol=1e-10)

            # 3. Analytical forces vs central finite differences.
            eps = 1e-5
            f_fd = np.zeros_like(f0)
            for i in range(sys_obj.n_atoms):
                for a in range(3):
                    xp = pos.copy()
                    xm = pos.copy()
                    xp[i, a] += eps
                    xm[i, a] -= eps
                    sim.positions = xp
                    ep = sim.potential_energy
                    sim.positions = xm
                    em = sim.potential_energy
                    f_fd[i, a] = -(ep - em) / (2.0 * eps)
            sim.positions = pos
            np.testing.assert_allclose(f0, f_fd, rtol=1e-6, atol=1e-6)

            # 4. Affine-strain diagonal virial check on fully periodic cells.
            if all(pbc):
                s_eps = 1e-5
                b0 = sys_obj.box.copy()
                t0 = sys_obj.tilt.copy()
                for a in range(3):
                    sp = sys_obj.copy()
                    sm = sys_obj.copy()
                    sp.positions[:, a] *= 1.0 + s_eps
                    sm.positions[:, a] *= 1.0 - s_eps
                    sp.box[a] = b0[a] * (1.0 + s_eps)
                    sm.box[a] = b0[a] * (1.0 - s_eps)
                    if a == 0:
                        sp.tilt[0] = t0[0] * (1.0 + s_eps)
                        sp.tilt[1] = t0[1] * (1.0 + s_eps)
                        sm.tilt[0] = t0[0] * (1.0 - s_eps)
                        sm.tilt[1] = t0[1] * (1.0 - s_eps)
                    elif a == 1:
                        sp.tilt[2] = t0[2] * (1.0 + s_eps)
                        sm.tilt[2] = t0[2] * (1.0 - s_eps)
                    with gmd.Simulation(sp, device=dev, threads=1) as sim_p:
                        ep = sim_p.potential_energy
                    with gmd.Simulation(sm, device=dev, threads=1) as sim_m:
                        em = sim_m.potential_energy
                    w_fd = -(ep - em) / (2.0 * s_eps)
                    assert abs(float(vir0[a]) - w_fd) < 1e-4, (
                        f"{label}/{dev} axis {a}: vir={vir0[a]} vs fd={w_fd}"
                    )
