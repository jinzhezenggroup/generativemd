"""Flagship Pillar 1: GPU-Native Thermal Transport & Interfacial Kapitza Conductance Suite.

Provides GPUMD-grade thermal transport workflows across ANY compiled MLIP ``.so`` (DPA4C,
NEP89, MACE, GRACE, eSEN, Orb-v3, Stillinger-Weber, Tersoff, ReaxFF) and ANY classical
AMBER/GROMACS/LAMMPS topology:

1. ``compute_thermal_conductivity_nemd``: 100% GPU-resident Dual-Bath Langevin NEMD with
   exact per-step thermostat energy accounting, symmetric-periodic or fixed-end geometries,
   block-jackknife uncertainty ``kappa_stderr_w_mk``, and automatic Kapitza interfacial
   thermal conductance ``G_K`` [MW/(m^2*K)] across solid-solid / solid-liquid interfaces.
2. ``compute_thermal_conductivity_green_kubo``: FFT-accelerated Green-Kubo heat-current
   autocorrelation and running thermal-conductivity tensor integration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.simulation import CSVR, ProgressEvent, Simulation
from .analysis import _axis_index, _fft_acf_raw, _green_kubo_integrate

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from ..core.compiler import PotentialBundle
    from ..core.system import System

# 1 eV / (ps * Angstrom * K) = 1602.176634 W / (m * K)
EV_PS_ANG_K_TO_W_MK = 1602.176634
BOLTZ_EV = 8.617333262145179e-5


@dataclass(frozen=True)
class NEMDThermalResult:
    """Steady-state Dual-Bath NEMD thermal conductivity and spatial temperature profile."""

    kappa_w_mk: float
    kappa_stderr_w_mk: float
    heat_flux_w_m2: float
    heat_rate_ev_ps: float
    energy_imbalance_ratio: float
    grad_temp_k_ang: float
    bin_centers_ang: np.ndarray
    bin_temp_k: np.ndarray
    bin_counts: np.ndarray
    flux_times_ps: np.ndarray
    e_hot_ev: np.ndarray
    e_cold_ev: np.ndarray
    kapitza_conductance_mw_m2k: float | None
    kapitza_delta_temp_k: float | None
    ns_per_day: float
    wall_seconds: float


@dataclass(frozen=True)
class GreenKuboThermalResult:
    """Green-Kubo Equilibrium MD heat-current autocorrelation and running kappa(t)."""

    lag_times_ps: np.ndarray
    hcacf_ev2_ang2_ps2: np.ndarray  # (M, 3) along x, y, z
    running_kappa_w_mk: np.ndarray  # (M, 3) along x, y, z
    kappa_xyz_w_mk: np.ndarray  # (3,) plateau average
    kappa_isotropic_w_mk: float


def _ols_slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return `(slope, intercept)` of ordinary least-squares fit `y ~ slope * x + intercept`."""
    if len(x) < 2:
        return 0.0, float(y[0]) if len(y) == 1 else 0.0
    xm, ym = float(np.mean(x)), float(np.mean(y))
    dx = x - xm
    den = float(np.dot(dx, dx))
    if den <= 1e-30:
        return 0.0, ym
    slope = float(np.dot(dx, y - ym)) / den
    return slope, ym - slope * xm


def compute_thermal_conductivity_nemd(
    system: System,
    potential: PotentialBundle | str | Path | None = None,
    *,
    axis: str | int = "z",
    geometry: str = "symmetric_periodic",
    dynamic_slabs: bool = False,
    temp: float = 300.0,
    delta_temp: float = 60.0,
    equil_steps: int = 1000,
    warmup_steps: int = 2000,
    production_steps: int = 10000,
    dt_fs: float = 0.5,
    tau_fs: float = 50.0,
    n_bins: int = 20,
    bath_width_frac: float = 0.10,
    fix_width_frac: float = 0.05,
    sample_every: int = 10,
    interface_pos_ang: float | None = None,
    n_jackknife_blocks: int = 4,
    seed: int = 12345,
    verbose: bool = False,
    progress_every_steps: int | None = None,
    progress_callback: Callable[[ProgressEvent], Any] | None = None,
) -> NEMDThermalResult:
    """Compute thermal conductivity ``kappa`` [W/(m*K)] via GPU-resident Dual-Bath Langevin NEMD.

    Parameters
    ----------
    axis : ``'x' | 'y' | 'z' | 0 | 1 | 2``
        Heat transport direction.
    geometry : ``'symmetric_periodic' | 'fixed_ends'``
        ``'symmetric_periodic'`` places hot bath at ``0.25*L`` and cold bath at ``0.75*L``
        (2 symmetric conduction branches, ideal for periodic bulk crystals & liquids).
        ``'fixed_ends'`` freezes end walls ``[0, fix_w)`` & ``[1-fix_w, 1)`` and drives
        unidirectional heat flow from hot bath to cold bath (ideal for nanowires & heterojunctions).
    interface_pos_ang : float, optional
        Coordinate along ``axis`` of a hetero-interface; when set, extrapolates left/right linear
        temperature profiles to extract the Kapitza temperature jump ``Delta T`` and interfacial
        thermal conductance ``G_K = J_q / |Delta T|`` in ``MW/(m^2*K)``.
    progress_every_steps : int, optional
        Emit step-level progress events every ``K`` steps (and at stage completion) across the
        ``"equilibration"``, ``"warmup"``, and ``"production"`` stages. Defaults to quiet (``None``).
        When set without ``progress_callback``, writes flushed progress lines to ``stdout``.
    progress_callback : callable, optional
        Callback invoked with a :class:`~generativemd.ProgressEvent` on each progress interval so
        callers can log or persist structured status files during long runs.
    """
    ax_idx = _axis_index(axis)
    geom_id = 1 if geometry.lower() in ("fixed_ends", "fixed") else 0
    t_hot, t_cold = (
        float(temp) + 0.5 * float(delta_temp),
        float(temp) - 0.5 * float(delta_temp),
    )
    if t_cold <= 0.0:
        raise ValueError(
            f"Cold bath temperature must be positive (got T_cold={t_cold} K)"
        )

    with Simulation(
        system,
        potential,
        integrator=CSVR(temp=temp, dt_fs=dt_fs, tau_fs=max(tau_fs, 20.0)),
        seed=seed,
    ) as sim:
        if equil_steps > 0:
            sim.run(
                steps=equil_steps,
                init_temp=temp,
                verbose=verbose,
                stage_name="equilibration",
                progress_every_steps=progress_every_steps,
                progress_callback=progress_callback,
            )
        nr, b_z, b_t, b_c, f_t, e_h, e_c = sim.run_nemd_raw(
            axis=ax_idx,
            geometry=geom_id,
            dynamic_slabs=dynamic_slabs,
            n_bins=n_bins,
            bath_width_frac=bath_width_frac,
            fix_width_frac=fix_width_frac,
            temp_hot_k=t_hot,
            temp_cold_k=t_cold,
            tau_fs=tau_fs,
            dt_fs=dt_fs,
            warmup_steps=warmup_steps,
            production_steps=production_steps,
            sample_every=sample_every,
            seed=seed + 17,
            verbose=verbose,
            progress_every_steps=progress_every_steps,
            progress_callback=progress_callback,
        )

    kappa_err = 0.0
    n_blk = max(2, int(n_jackknife_blocks))
    if len(f_t) >= 2 * n_blk and nr.grad_temp_k_ang > 1e-12:
        area = float(system.box[(ax_idx + 1) % 3] * system.box[(ax_idx + 2) % 3])
        scale = EV_PS_ANG_K_TO_W_MK / (
            (2.0 if geom_id == 0 else 1.0) * area * nr.grad_temp_k_ang
        )
        blk_k = [
            0.5
            * (_ols_slope(f_t[ch], e_h[ch])[0] - _ols_slope(f_t[ch], e_c[ch])[0])
            * scale
            for ch in np.array_split(np.arange(len(f_t)), n_blk)
            if len(ch) >= 2
        ]
        if len(blk_k) >= 2:
            kappa_err = float(np.std(blk_k, ddof=1) / np.sqrt(len(blk_k)))

    gk_mw: float | None = None
    dt_int: float | None = None
    if interface_pos_ang is not None:
        u_bins = (b_z - float(system.lo[ax_idx])) / float(system.box[ax_idx])
        margin = (
            fix_width_frac + bath_width_frac + 0.02
            if geom_id == 1
            else 0.25 + 0.5 * bath_width_frac + 0.02
        )
        valid = (u_bins >= margin) & (u_bins <= 1.0 - margin) & (b_c > 0)
        left, right = (
            valid & (b_z < interface_pos_ang),
            valid & (b_z > interface_pos_ang),
        )
        if np.sum(left) >= 2 and np.sum(right) >= 2:
            sl_l, ic_l = _ols_slope(b_z[left], b_t[left])
            sl_r, ic_r = _ols_slope(b_z[right], b_t[right])
            dt_int = abs((sl_l - sl_r) * interface_pos_ang + (ic_l - ic_r))
            if dt_int > 1e-6:
                gk_mw = (nr.heat_flux_w_m2 / dt_int) * 1e-6

    return NEMDThermalResult(
        float(nr.kappa_w_mk),
        kappa_err,
        float(nr.heat_flux_w_m2),
        float(nr.heat_rate_ev_ps),
        float(nr.energy_imbalance_ratio),
        float(nr.grad_temp_k_ang),
        b_z,
        b_t,
        b_c,
        f_t,
        e_h,
        e_c,
        gk_mw,
        dt_int,
        float(nr.ns_per_day),
        float(nr.wall_seconds),
    )


def compute_thermal_conductivity_green_kubo(
    heat_current_ev_ang_ps: np.ndarray,
    dt_ps: float,
    temp_k: float,
    volume_ang3: float,
    *,
    max_corr_ps: float | None = None,
    plateau_window_frac: tuple[float, float] = (0.5, 0.9),
) -> GreenKuboThermalResult:
    """Compute Green-Kubo thermal conductivity from heat current time series ``J(t)`` [eV*A/ps]."""
    j_ts = np.asarray(heat_current_ev_ang_ps, dtype=np.float64)
    if j_ts.ndim != 2 or j_ts.shape[1] != 3:
        raise ValueError(f"Expected heat_current shape (T, 3), got {j_ts.shape}")
    n_t = j_ts.shape[0]
    m_lag = max(
        2,
        int(min(n_t // 2, round(max_corr_ps / dt_ps)))
        if max_corr_ps is not None
        else (n_t // 2),
    )
    hcacf = _fft_acf_raw(j_ts, max_lag=m_lag)
    pref = EV_PS_ANG_K_TO_W_MK / (BOLTZ_EV * (float(temp_k) ** 2) * float(volume_ang3))
    lags, running_kappa, kappa_xyz = _green_kubo_integrate(
        hcacf, float(dt_ps), pref, plateau_window_frac
    )
    return GreenKuboThermalResult(
        lags, hcacf, running_kappa, kappa_xyz, float(np.mean(kappa_xyz))
    )
