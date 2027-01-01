"""Pure-CPU analytical verification tests for GenerativeMD's 5 Flagship Functional Suites."""

from __future__ import annotations

import math

import generativemd as gmd
import numpy as np


def test_green_kubo_thermal_conductivity_analytical_integral() -> None:
    """Verify Green-Kubo integration on a deterministic decaying cosine/exponential current."""
    # Construct synthetic J(t) whose autocorrelation at short lags has known positive integral:
    # Let J_x(t) be a sum of Ornstein-Uhlenbeck modes simulated over a long trajectory.
    rng = np.random.default_rng(123)
    dt_ps = 0.02
    tau_ps = 0.40
    n_steps = 40000
    alpha = math.exp(-dt_ps / tau_ps)
    sigma_j = 0.25  # eV * A / ps (stationary variance = sigma_j^2)
    noise_scale = sigma_j * math.sqrt(1.0 - alpha * alpha)

    j_ts = np.zeros((n_steps, 3), dtype=np.float64)
    for t in range(1, n_steps):
        j_ts[t] = alpha * j_ts[t - 1] + noise_scale * rng.normal(size=3)

    temp_k = 300.0
    vol_ang3 = 1000.0
    # Exact analytical GK value: (sigma_j^2 * tau_ps) / (kB * T^2 * V) * 1602.176634
    kbt2_v = 8.617333262145179e-5 * (temp_k**2) * vol_ang3
    kappa_exact = (sigma_j**2 * tau_ps / kbt2_v) * 1602.176634

    gk = gmd.compute_thermal_conductivity_green_kubo(
        j_ts, dt_ps=dt_ps, temp_k=temp_k, volume_ang3=vol_ang3, max_corr_ps=4.0
    )
    assert abs(gk.kappa_isotropic_w_mk - kappa_exact) / kappa_exact < 0.15


def test_wham_1d_reconstructs_exact_double_well_barrier() -> None:
    """Verify log-space WHAM recovers an analytical double-well free-energy barrier."""
    # True potential: V(x) = barrier * (x^2 - 1)^2, minima at x = +-1, barrier at x = 0.
    barrier_ev = 0.15
    temp_k = 300.0
    kbt = 8.617333262145179e-5 * temp_k
    k_umb = 4.0  # eV / unit^2
    centers = np.linspace(-1.3, 1.3, 11)

    rng = np.random.default_rng(42)
    grid = np.linspace(-1.8, 1.8, 4000)
    v_true = barrier_ev * ((grid**2 - 1.0) ** 2)

    window_samples: list[np.ndarray] = []
    for c in centers:
        u_tot = v_true + 0.5 * k_umb * ((grid - c) ** 2)
        w = np.exp(-(u_tot - np.min(u_tot)) / kbt)
        w /= np.sum(w)
        pts = rng.choice(grid, size=4000, p=w) + rng.normal(0.0, 5e-4, size=4000)
        window_samples.append(pts)

    res = gmd.solve_wham_1d(
        window_samples, centers, k_umb, temp_k=temp_k, n_bins=55, cv_range=(-1.5, 1.5)
    )
    assert res.converged
    # Check barrier at x ~ 0 relative to minima at x ~ +-1
    idx_zero = int(np.argmin(np.abs(res.bin_centers - 0.0)))
    idx_min_l = int(np.argmin(np.abs(res.bin_centers + 1.0)))
    idx_min_r = int(np.argmin(np.abs(res.bin_centers - 1.0)))
    est_barrier = res.pmf_ev[idx_zero] - 0.5 * (
        res.pmf_ev[idx_min_l] + res.pmf_ev[idx_min_r]
    )
    assert abs(est_barrier - barrier_ev) < 0.02


def test_rdf_fcc_coordination_and_pbc_unwrapped_msd_and_vdos() -> None:
    """Verify FCC 1st-shell coordination N=12, PBC-unwrapped MSD diffusion D, and VDOS peak."""
    # 1. Ideal 2x2x2 FCC Cu supercell (32 atoms, a = 3.615 A -> r_nn = a / sqrt(2) = 2.556 A, Z = 12)
    a = 3.615
    fcc_basis = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]
    )
    pts = []
    for ix in range(2):
        for iy in range(2):
            for iz in range(2):
                for b in fcc_basis:
                    pts.append((np.array([ix, iy, iz]) + b) * a)
    pos_fcc = np.array(pts, dtype=np.float64)
    box_fcc = np.array([2 * a, 2 * a, 2 * a], dtype=np.float64)

    rdf = gmd.compute_rdf(pos_fcc, box=box_fcc, r_max=3.5, n_bins=70)
    peak_r = float(rdf.r_ang[int(np.argmax(rdf.g_r))])
    assert abs(peak_r - (a / math.sqrt(2.0))) < 0.10
    # Running coordination number at r = 3.0 A (between 1st shell 2.56 A and 2nd shell 3.615 A) must be 12!
    idx_3a = int(np.argmin(np.abs(rdf.r_ang - 3.0)))
    assert abs(float(rdf.coordination_number[idx_3a]) - 12.0) < 1e-6

    # 2. Periodic-wrapped 3D Brownian walk with exact known D_true = 0.25 A^2/ps (2.5e-5 cm^2/s)
    rng = np.random.default_rng(99)
    d_true = 0.25  # A^2 / ps
    dt_ps = 0.10
    n_frames, n_atoms = 400, 120
    step_sigma = math.sqrt(2.0 * d_true * dt_ps)
    steps = rng.normal(0.0, step_sigma, size=(n_frames, n_atoms, 3))
    steps[0] = rng.uniform(0.0, 10.0, size=(n_atoms, 3))
    unwrapped = np.cumsum(steps, axis=0)
    box_md = np.array([8.0, 8.0, 8.0], dtype=np.float64)
    wrapped = np.mod(
        unwrapped, box_md[None, None, :]
    )  # Heavy periodic boundary crossings!

    diff = gmd.compute_msd_diffusion(wrapped, box=box_md, dt_ps=dt_ps)
    assert abs(diff.diffusion_ang2_ps - d_true) / d_true < 0.08
    assert abs(diff.diffusion_cm2_s - d_true * 1e-4) / (d_true * 1e-4) < 0.08

    # 3. Phonon VDOS on a 15.5 THz harmonic mode
    dt_v = 0.005  # ps (Nyquist = 100 THz)
    t_arr = np.arange(2000, dtype=np.float64) * dt_v
    nu0_thz = 15.5
    vel = np.zeros((len(t_arr), 4, 3), dtype=np.float64)
    for k in range(4):
        vel[:, k, 0] = np.cos(2.0 * math.pi * nu0_thz * t_arr + 0.3 * k)
    vdos = gmd.compute_vacf_vdos(vel, dt_ps=dt_v)
    peak_thz = float(vdos.freq_thz[int(np.argmax(vdos.vdos_per_thz))])
    assert abs(peak_thz - nu0_thz) < 0.35
    # Integral of VDOS(nu) dnu must equal 3 * N = 12
    area = float(np.trapezoid(vdos.vdos_per_thz, vdos.freq_thz))
    assert abs(area - 12.0) < 1e-6


def test_green_kubo_shear_viscosity_si_units() -> None:
    """A constant synthetic stress gives an exactly linear running integral."""
    result = gmd.compute_shear_viscosity_green_kubo(
        np.full((20, 3), 100.0), dt_ps=0.2, volume_ang3=10_000.0, temp_k=300.0
    )

    # Independent SI reference for 100 bar and 10,000 Angstrom^3.
    time_s = np.arange(10) * 0.2e-12
    eta_pa_s = 1e-26 * (1e7**2) * time_s / (1.380649e-23 * 300.0)
    np.testing.assert_allclose(result.stress_acf_bar2, 100.0**2)
    np.testing.assert_allclose(
        result.running_viscosity_mpas, eta_pa_s * 1e3, rtol=1e-12
    )
    np.testing.assert_allclose(
        result.viscosity_mpas, eta_pa_s[4:8].mean() * 1e3, rtol=1e-12
    )
