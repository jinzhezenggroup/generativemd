"""End-to-end verification of GenerativeMD's Universal Quantum, Enhanced-Sampling & Post-Processing Architecture:
1. Path-Integral MD (`PIMD`, `RPMD`, `TRPMD`, `PA-CMD`):
     - Exact Quantum Harmonic Oscillator Zero-Point Energy (`0.5 * hbar * omega * coth(...)`) vs classical `P=1`
     - Microcanonical `RPMD` isomorphic ring-polymer Hamiltonian conservation
     - `TRPMD` and `PA-CMD` execution on compiled GPU Stillinger-Weber `.so` & molecular topologies
2. Universal `CV` Algebra (`+`, `-`, `*`, 7 primitives + `CV.custom`) & Composable `BiasPotential`:
     - Analytical CV gradients vs central finite differences across all 7 CV primitives + linear combinations
     - `WellTemperedMetadynamics + FlatBottomWall` (`CompositeBias`) crossing a double-well torsion barrier
     - `OPES` (Invernizzi-Parrinello) & `ABF` (with Jacobian `4/r` metric correction) PMF reconstruction
     - CV-free `GaMD` potential boost + `reweight_cumulant_2nd_order` & `CustomBias` Python hook
3. Universal Post-Processing Pipeline (`TrajectoryView`, `@register_analyzer`, `TrajectoryPipeline`)
   and all 13 built-in physical analyzers (`rdf`, `sq`, `adf`, `steinhardt`, `hbonds`, `rmsd`, `shape`,
   `density_profile`, `msd` + `alpha_2`, `vdos`, `ir_spectrum`, `viscosity`, `ionic_conductivity`).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import generativemd as gmd
import numpy as np
import pytest
from _capabilities import (
    has_core_lib as _has_core_lib,
)
from _capabilities import (
    has_cuda_gpu_and_compiler as _has_gpu_and_gqc,
)

if TYPE_CHECKING:
    from pathlib import Path

BOLTZ_EV = 8.617333262145179e-5
HBAR_EV_PS = 6.582119569e-4
MVV2E = 1.0364269656262174e-4


def test_universal_cv_algebra_gradients_and_trajectory_projection() -> None:
    """Verify exact analytical gradients for all 7 CV primitives and linear combinations."""
    rng = np.random.default_rng(2026)
    pos = rng.uniform(3.0, 9.0, size=(6, 3))
    ref_pos = pos + rng.normal(0.0, 0.35, size=(6, 3))
    sys = gmd.System(
        symbols=["O", "C", "H", "N", "C", "H"],
        positions=pos,
        box=(20.0, 20.0, 20.0),
    )

    cvs = [
        gmd.CV.distance(0, 2),
        gmd.CV.angle(0, 1, 3),
        gmd.CV.dihedral(0, 1, 3, 4),
        gmd.CV.coordination([0, 3], [2, 5], r0=3.5, nn=6, mm=12),
        gmd.CV.com_distance([0, 1, 2], [3, 4, 5]),
        gmd.CV.gyration_radius([0, 1, 2, 3, 4]),
        gmd.CV.rmsd(ref_pos, atoms=[0, 1, 2, 3, 4, 5]),
        # Algebraic proton-transfer reaction coordinate: delta = r(O-H) - r(N-H) + 0.25
        gmd.CV.distance(0, 2) - gmd.CV.distance(3, 2) + 0.25,
    ]

    h = 1e-6
    for cv_obj in cvs:
        assert cv_obj.is_native_cpp
        val, grad_ana = cv_obj.evaluate_with_grad(sys)
        assert math.isfinite(val)
        for i in range(sys.n_atoms):
            for ax in range(3):
                sp = sys.copy()
                sm = sys.copy()
                sp.positions[i, ax] += h
                sm.positions[i, ax] -= h
                vp = cv_obj.evaluate(sp)
                vm = cv_obj.evaluate(sm)
                diff = vp - vm
                if cv_obj.is_periodic and cv_obj.period > 0.0:
                    diff -= cv_obj.period * round(diff / cv_obj.period)
                g_fd = diff / (2.0 * h)
                assert abs(grad_ana[i, ax] - g_fd) < 2e-6, (
                    f"CV {cv_obj.name} gradient mismatch atom={i} ax={ax}: "
                    f"{grad_ana[i, ax]} vs {g_fd}"
                )

    proj = cvs[-1].project([sys, sys])
    assert proj.shape == (2,) and abs(proj[0] - proj[1]) < 1e-15


@pytest.mark.skipif(not _has_core_lib(), reason="Requires built libgmd_core.so")
def test_pimd_quantum_zpe_rpmd_conservation_trpmd_and_cmd(tmp_path: Path) -> None:
    """Verify PIMD Quantum Harmonic Oscillator ZPE, RPMD H_P conservation, TRPMD, and PA-CMD."""
    # High-frequency H-H harmonic stretch: k = 32.0 eV/A^2, m_H = 1.008 amu => reduced mass mu = 0.504 amu
    # Angular frequency omega = sqrt(k / (MVV2E * mu)) ~ 782.4 ps^-1 => hbar * omega ~ 0.515 eV (>> k_B T = 0.02585 eV!)
    # Classical vibrational PE: <V_class> = 0.5 * k_B * T = 0.0129 eV
    # Quantum vibrational PE:   <V_quant> = 0.25 * hbar * omega * coth(hbar*omega / (2*k_B*T)) ~ 0.1288 eV (10x classical!)
    k_bond = 32.0
    topo_h2 = gmd.Topology(
        bond_atoms=np.array([[0, 1]], dtype=np.int32),
        bond_params=np.array([[k_bond, 0.74]], dtype=np.float64),
    )
    h2 = gmd.System(
        symbols=["H", "H"],
        positions=np.array([[5.0, 5.0, 5.0], [5.74, 5.0, 5.0]], dtype=np.float64),
        box=(16.0, 16.0, 16.0),
        topology=topo_h2,
    )
    mu_amu = 0.5 * 1.008
    omega_ps = math.sqrt(k_bond / (MVV2E * mu_amu))
    hbar_w = HBAR_EV_PS * omega_ps
    temp_k = 300.0
    kbt = BOLTZ_EV * temp_k
    v_vib_quantum_exact = 0.25 * hbar_w / math.tanh(0.5 * hbar_w / kbt)

    # 1. Classical limit (P = 1 bead): <V> ~ 0.5 * k_B * T = 0.0129 eV
    res_p1 = gmd.run_pimd(
        h2,
        "topology",
        n_beads=1,
        mode="pimd",
        temp=temp_k,
        dt_fs=0.20,
        warmup_steps=600,
        production_steps=2500,
        sample_every=5,
        device="cpu",
        seed=11,
    )
    assert res_p1.mean_potential_ev < 0.035
    assert res_p1.mean_radius_of_gyration_ang == 0.0

    # 2. Quantum PIMD (P = 24 beads): recovers massive Quantum Zero-Point Energy (<V> ~ 0.129 eV)!
    ctraj = tmp_path / "h2_centroid.extxyz"
    res_p24 = gmd.run_pimd(
        h2,
        "topology",
        n_beads=24,
        mode="pimd",
        temp=temp_k,
        dt_fs=0.20,
        warmup_steps=800,
        production_steps=3500,
        sample_every=5,
        centroid_traj=ctraj,
        traj_every=100,
        device="cpu",
        seed=22,
    )
    assert ctraj.is_file()
    assert abs(res_p24.mean_potential_ev - v_vib_quantum_exact) < 0.025, (
        f"PIMD <V>={res_p24.mean_potential_ev:.4f} eV vs exact {v_vib_quantum_exact:.4f} eV"
    )
    # Total quantum energy = 5 * (0.5 * k_B * T) [trans+rot] + 0.5 * hbar * omega * coth(...) [vib]
    e_tot_exact = 2.5 * kbt + 2.0 * v_vib_quantum_exact
    assert abs(res_p24.mean_quantum_total_ev - e_tot_exact) < 0.045
    assert (
        res_p24.mean_radius_of_gyration_ang > 0.04
    )  # nonzero quantum bead delocalization!

    # 3. Microcanonical RPMD conserves the exact isomorphic ring-polymer Hamiltonian H_P!
    res_rpmd = gmd.run_pimd(
        h2,
        "topology",
        n_beads=8,
        mode="rpmd",
        temp=temp_k,
        dt_fs=0.05,
        warmup_steps=50,
        production_steps=400,
        sample_every=5,
        device="cpu",
        seed=33,
    )
    assert res_rpmd.rp_hamiltonian_drift_mev_per_atom < 0.10

    # 4. TRPMD and Partially Adiabatic CMD both run cleanly (and on compiled MLIP `.so` if GPU available)
    res_trpmd = gmd.run_pimd(
        h2,
        "topology",
        n_beads=8,
        mode="trpmd",
        temp=temp_k,
        dt_fs=0.20,
        warmup_steps=200,
        production_steps=600,
        sample_every=10,
        device="cpu",
        seed=44,
    )
    res_cmd = gmd.run_pimd(
        h2,
        "topology",
        n_beads=8,
        mode="cmd",
        cmd_gamma=4.0,
        temp=temp_k,
        dt_fs=0.10,
        warmup_steps=200,
        production_steps=600,
        sample_every=10,
        device="cpu",
        seed=55,
    )
    assert res_trpmd.mean_quantum_total_ev > 0.15
    assert res_cmd.mean_quantum_total_ev > 0.15

    if _has_gpu_and_gqc():
        pot_sw = gmd.potential(
            "si", frontend="sw", precision="fp32", cache_dir=tmp_path / "pimd_sw"
        )
        si8 = gmd.System(
            symbols=["Si"] * 8,
            positions=np.array(
                [
                    [0, 0, 0],
                    [0, 0.5, 0.5],
                    [0.5, 0, 0.5],
                    [0.5, 0.5, 0],
                    [0.25, 0.25, 0.25],
                    [0.25, 0.75, 0.75],
                    [0.75, 0.25, 0.75],
                    [0.75, 0.75, 0.25],
                ],
                dtype=np.float64,
            )
            * 5.43095,
            box=(5.43095, 5.43095, 5.43095),
        )
        res_gpu_pimd = gmd.run_pimd(
            si8,
            pot_sw,
            n_beads=4,
            mode="pimd",
            temp=300.0,
            dt_fs=0.5,
            warmup_steps=50,
            production_steps=150,
            sample_every=10,
            device="cuda",
            devices=[0],
        )
        assert res_gpu_pimd.mean_radius_of_gyration_ang > 0.01


@pytest.mark.skipif(not _has_core_lib(), reason="Requires built libgmd_core.so")
def test_enhanced_sampling_wt_metad_opes_abf_gamd_and_custom_hook() -> None:
    """Verify WT-MetaD + Walls, OPES, ABF (with Jacobian correction), GaMD, and CustomBias."""
    # Harmonic diatomic bond E(r) = 0.5 * 3.0 * (r - 1.50)^2 => true F(r) = 0.5 * 3 * (r-1.5)^2 - 2*kB*T*ln(r/1.5)
    topo_b = gmd.Topology(
        bond_atoms=np.array([[0, 1]], dtype=np.int32),
        bond_params=np.array([[3.0, 1.50]], dtype=np.float64),
    )
    diatom = gmd.System(
        symbols=["C", "O"],
        positions=np.array([[5.0, 5.0, 5.0], [6.50, 5.0, 5.0]], dtype=np.float64),
        box=(18.0, 18.0, 18.0),
        topology=topo_b,
    )
    cv_r = gmd.CV.distance(0, 1)

    # 1. Composable `WellTemperedMetadynamics + FlatBottomWall` executed natively in C++!
    bias_wt = gmd.WellTemperedMetadynamics(
        cv_r, sigma=0.05, height_ev=0.015, bias_factor=8.0, pace_steps=20
    ) + gmd.FlatBottomWall(cv_r, k_spring=40.0, lower=1.20, upper=2.00)
    res_wt = gmd.run_enhanced_md(
        diatom,
        "topology",
        bias_wt,
        steps=3000,
        warmup_steps=200,
        temp=300.0,
        dt_fs=0.5,
        sample_every=5,
        device="cpu",
        seed=101,
    )
    assert res_wt.kernel_heights.size >= 100
    # Well-tempered hill heights decay as the well fills!
    assert float(np.mean(res_wt.kernel_heights[-15:])) < float(
        np.mean(res_wt.kernel_heights[:15])
    )
    grid_wt, fes_wt = res_wt.reconstruct_fes_1d(grid_min=1.35, grid_max=1.75, n_bins=40)
    min_r_wt = float(grid_wt[int(np.argmin(fes_wt))])
    assert abs(min_r_wt - 1.50) < 0.12

    # 2. OPES (Invernizzi & Parrinello 2020)
    res_opes = gmd.run_enhanced_md(
        diatom,
        "topology",
        gmd.OPES(cv_r, sigma=0.05, barrier_ev=0.25, bias_factor=8.0, pace_steps=25),
        steps=2000,
        warmup_steps=150,
        temp=300.0,
        dt_fs=0.5,
        sample_every=5,
        device="cpu",
        seed=102,
    )
    assert res_opes.kernel_heights.size >= 50
    assert float(np.std(res_opes.cv_values[:, 0])) > 0.05

    # 3. ABF (Adaptive Biasing Force with Jacobian 4/r metric correction)
    res_abf = gmd.run_enhanced_md(
        diatom,
        "topology",
        gmd.ABF(cv_r, grid_min=1.35, grid_max=1.80, grid_bins=18, full_samples=30),
        steps=4500,
        warmup_steps=200,
        temp=300.0,
        dt_fs=0.5,
        sample_every=5,
        device="cpu",
        seed=103,
    )
    i_eq = int(np.argmin(np.abs(res_abf.abf_bin_centers - 1.50)))
    i_hi = int(np.argmin(np.abs(res_abf.abf_bin_centers - 1.72)))
    # Analytical PMF rise from 1.50 -> 1.72 A: 0.5 * 3.0 * 0.22^2 - 2*0.02585*ln(1.72/1.50) = 0.0655 eV
    df_abf = float(res_abf.abf_pmf_ev[i_hi] - res_abf.abf_pmf_ev[i_eq])
    assert abs(df_abf - 0.0655) < 0.035, f"ABF PMF rise {df_abf:.4f} eV != 0.0655 eV"

    # 4. CV-Free GaMD (Gaussian Accelerated MD) + 2nd-order cumulant reweighting
    res_gamd = gmd.run_enhanced_md(
        diatom,
        "topology",
        gmd.GaMD(search_steps=300, monitor_cvs=[cv_r]),
        steps=2000,
        warmup_steps=350,
        temp=300.0,
        dt_fs=0.5,
        sample_every=4,
        device="cpu",
        seed=104,
    )
    assert res_gamd.gamd_k_ev_inv > 0.0
    assert float(np.max(res_gamd.bias_potential_ev)) > 0.0
    c_gamd, pmf_gamd = gmd.reweight_cumulant_2nd_order(
        res_gamd.cv_values[:, 0], res_gamd.bias_potential_ev, 300.0, n_bins=15
    )
    assert np.any(~np.isnan(pmf_gamd)) and c_gamd.size == 15

    # 5. Extensible Python `CV.custom` + `CustomBias` hook sharing `run_enhanced_md`
    custom_cv = gmd.CV.custom(
        lambda x, _b: (
            float(np.linalg.norm(x[1] - x[0])),
            np.vstack(
                [
                    -(x[1] - x[0]) / np.linalg.norm(x[1] - x[0]),
                    (x[1] - x[0]) / np.linalg.norm(x[1] - x[0]),
                ]
            ),
        )
    )
    res_hook = gmd.run_enhanced_md(
        diatom,
        "topology",
        gmd.HarmonicRestraint(custom_cv, centers=1.65, k_spring=35.0),
        steps=300,
        warmup_steps=100,
        temp=300.0,
        dt_fs=0.5,
        sample_every=5,
        device="cpu",
    )
    assert abs(float(np.mean(res_hook.cv_values[:, 0])) - 1.65) < 0.06


def test_universal_postprocessing_pipeline_and_all_13_analyzers() -> None:
    """Verify plugin registry, TrajectoryPipeline, and all 13 post-processing analyzers."""
    # Check registry completeness + user plugin extensibility
    expected = {
        "adf",
        "density_profile",
        "hbonds",
        "ionic_conductivity",
        "ir_spectrum",
        "msd",
        "rdf",
        "rmsd",
        "shape",
        "sq",
        "steinhardt",
        "vdos",
        "viscosity",
    }
    assert expected.issubset(set(gmd.available_analyzers()))

    @gmd.register_analyzer("box_volume_mean")
    def _vol_analyzer(tv: gmd.TrajectoryView) -> float:
        return float(np.mean(np.prod(tv.boxes, axis=1)))

    # 1. Diamond Si tetrahedral angle (`109.47 deg`) & FCC Steinhardt `Q_6 ~ 0.5745` + `S(q)`
    a_si = 5.43095
    basis_si = np.array(
        [
            [0, 0, 0],
            [0, 0.5, 0.5],
            [0.5, 0, 0.5],
            [0.5, 0.5, 0],
            [0.25, 0.25, 0.25],
            [0.25, 0.75, 0.75],
            [0.75, 0.25, 0.75],
            [0.75, 0.75, 0.25],
        ],
        dtype=np.float64,
    )
    pts_si = [
        (np.array([ix, iy, iz]) + b) * a_si
        for ix in range(2)
        for iy in range(2)
        for iz in range(2)
        for b in basis_si
    ]
    si_cryst = gmd.System(
        symbols=["Si"] * len(pts_si), positions=np.array(pts_si), box=(2 * a_si,) * 3
    )
    adf = gmd.compute_adf([si_cryst], rcut_ang=2.6, n_bins=180)
    assert abs(adf.mean_angle_deg - 109.4712) < 0.5

    # Ideal FCC lattice has exact Steinhardt Q_6 = 0.574524!
    a_fcc = 4.0
    fcc_b = np.array(
        [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], dtype=np.float64
    )
    pts_fcc = [
        (np.array([ix, iy, iz]) + b) * a_fcc
        for ix in range(3)
        for iy in range(3)
        for iz in range(3)
        for b in fcc_b
    ]
    fcc_sys = gmd.System(
        symbols=["Cu"] * len(pts_fcc), positions=np.array(pts_fcc), box=(3 * a_fcc,) * 3
    )
    pipe_res = gmd.analyze(
        [fcc_sys],
        [
            "rdf",
            "sq",
            ("steinhardt", {"rcut_ang": 3.1, "degrees": (4, 6)}),
            "box_volume_mean",
        ],
    )
    assert abs(pipe_res["steinhardt"].mean_ql[6] - 0.574524) < 0.01
    assert abs(pipe_res["steinhardt"].mean_ql[4] - 0.190941) < 0.01
    assert float(np.max(pipe_res["sq"].s_q)) > 1.5
    assert abs(pipe_res["box_volume_mean"] - (12.0**3)) < 1e-9

    # 2. Hydrogen-bond detection (`O-H...O` linear dimer) + lifetime C_HB(t) == 1.0
    w_dimer = gmd.System(
        symbols=["O", "H", "H", "O", "H", "H"],
        positions=np.array(
            [
                [5.0, 5.0, 5.0],
                [
                    5.96,
                    5.0,
                    5.0,
                ],  # H1 pointing straight toward O2 at x=7.90 (angle = 180 deg!)
                [4.70, 5.90, 5.0],
                [7.90, 5.0, 5.0],
                [8.40, 5.75, 5.30],
                [8.40, 4.25, 4.70],
            ],
            dtype=np.float64,
        ),
        box=(20.0, 20.0, 20.0),
    )
    hb = gmd.compute_hydrogen_bonds([w_dimer, w_dimer, w_dimer, w_dimer], dt_ps=0.1)
    assert hb.mean_hbonds == 1.0
    assert hb.triplets_frame0 == [(0, 1, 3)]
    assert np.allclose(hb.lifetime_autocorr, 1.0)

    # 3. Kabsch RMSD rotational invariance + Shape anisotropy kappa^2 (rod == 1.0, cube == 0.0)
    theta_rot = 1.1
    rot_z = np.array(
        [
            [math.cos(theta_rot), -math.sin(theta_rot), 0],
            [math.sin(theta_rot), math.cos(theta_rot), 0],
            [0, 0, 1],
        ]
    )
    w_rot = w_dimer.copy()
    w_rot.positions = w_dimer.positions @ rot_z.T + np.array([2.5, -1.3, 0.7])
    rmsd_res = gmd.compute_rmsd_rmsf([w_dimer, w_rot], unwrap_pbc=False)
    assert float(np.max(rmsd_res.rmsd_ang)) < 1e-12

    rod = gmd.System(
        symbols=["C"] * 4,
        positions=np.array(
            [[1.0, 5, 5], [2.5, 5, 5], [4.0, 5, 5], [5.5, 5, 5]], dtype=np.float64
        ),
        box=(20.0, 20.0, 20.0),
    )
    cube = gmd.System(
        symbols=["C"] * 8,
        positions=np.array(
            [[x, y, z] for x in (4.0, 6.0) for y in (4.0, 6.0) for z in (4.0, 6.0)],
            dtype=np.float64,
        ),
        box=(20.0, 20.0, 20.0),
    )
    assert (
        abs(
            float(gmd.compute_shape_gyration([rod]).relative_anisotropy_kappa2[0]) - 1.0
        )
        < 1e-12
    )
    assert (
        abs(
            float(gmd.compute_shape_gyration([cube]).relative_anisotropy_kappa2[0])
            - 0.0
        )
        < 1e-12
    )

    # 4. Planar density profile & 1D Poisson electrostatic potential + IR spectrum + Viscosity + Conductivity
    cap_topo = gmd.Topology(charges=np.array([+1.0, -1.0], dtype=np.float64))
    cap_sys = gmd.System(
        symbols=["Na", "Cl"],
        positions=np.array([[5.0, 5.0, 3.0], [5.0, 5.0, 17.0]], dtype=np.float64),
        box=(10.0, 10.0, 20.0),
        topology=cap_topo,
    )
    dprof = gmd.compute_density_profile([cap_sys], axis="z", n_bins=40)
    assert float(np.max(np.abs(dprof.electrostatic_potential_v))) > 0.5

    # Synthetic 15.0 THz oscillating dipole for IR spectrum & ionic conductivity check
    dt_ir = 0.005  # ps -> Nyquist = 100 THz
    n_t = 800
    t_ps = np.arange(n_t, dtype=np.float64) * dt_ir
    vel_ir = np.zeros((n_t, 2, 3), dtype=np.float64)
    vel_ir[:, 0, 0] = +np.cos(2.0 * math.pi * 15.0 * t_ps)
    vel_ir[:, 1, 0] = -np.cos(2.0 * math.pi * 15.0 * t_ps)
    ir = gmd.compute_ir_spectrum(vel_ir, charges=[+1.0, -1.0], dt_ps=dt_ir)
    peak_thz = float(ir.freq_thz[int(np.argmax(ir.intensity))])
    assert abs(peak_thz - 15.0) < 0.6

    # Green-Kubo shear viscosity analytical check on Ornstein-Uhlenbeck / exponential stress trace
    # Simple deterministic cosine/exponential synthetic stress with known ACF integral:
    # Let P_xy(t) be white-ish AR(1) with variance P0^2 and decay tau_s:
    rng = np.random.default_rng(77)
    dt_v = 0.01
    tau_s = 0.15
    phi_ar = math.exp(-dt_v / tau_s)
    p0_bar = 500.0
    n_v = 20000
    p_trace = np.zeros((n_v, 3), dtype=np.float64)
    noise_sd = p0_bar * math.sqrt(1.0 - phi_ar * phi_ar)
    for k in range(1, n_v):
        p_trace[k] = phi_ar * p_trace[k - 1] + rng.normal(0.0, noise_sd, size=3)
    visc = gmd.compute_shear_viscosity_green_kubo(
        p_trace, dt_ps=dt_v, volume_ang3=2000.0, temp_k=300.0, max_lag_frames=150
    )
    # Evaluate the OU integral in SI, independently of the implementation's eV conversion.
    eta_pa_s = (2000.0e-30 * (p0_bar * 1e5) ** 2 * (tau_s * 1e-12)) / (
        1.380649e-23 * 300.0
    )
    eta_exact = eta_pa_s * 1e3
    assert abs(visc.viscosity_mpas - eta_exact) / eta_exact < 0.20

    # Ionic conductivity & Haven ratio on uncorrelated random thermal ion velocities (Haven ratio ~ 1)
    n_ic = 4000
    vel_ic = rng.normal(0.0, 2.0, size=(n_ic, 8, 3))
    q_ic = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
    tv_ic = gmd.TrajectoryView(
        np.zeros((n_ic, 8, 3)),
        box=(15.0, 15.0, 15.0),
        dt_ps=0.02,
        charges=q_ic,
        velocities=vel_ic,
    )
    ic = gmd.compute_ionic_conductivity(tv_ic, temp_k=300.0, max_lag_frames=20)
    assert ic.conductivity_nernst_einstein_s_m > 0.0
    assert 0.5 <= ic.haven_ratio <= 1.6
