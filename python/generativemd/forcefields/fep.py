"""Alchemical Free-Energy Perturbation (`lambda`-FEP) & BAR / MBAR Estimators (`generativemd.fep`).

Provides:
  1. `eval_softcore_alchemical`: Nonsingular Beutler et al. (1994) softcore Lennard-Jones +
     softcore electrostatic decoupling between an alchemical group and its environment, returning
     exact analytical energy, conservative atomic forces, and TI derivatives `dU/dlambda_vdw` &
     `dU/dlambda_elec` (completely finite even at `r -> 0` particle overlap when `lambda < 1`).
  2. `solve_bar`: Self-consistent log-space Bennett Acceptance Ratio (Bennett 1976) two-state
     free-energy difference and analytical asymptotic uncertainty estimator.
  3. `solve_mbar`: Self-contained log-space Multistate Bennett Acceptance Ratio (Shirts & Chodera
     2008) multistate free-energy and asymptotic covariance estimator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

BOLTZMANN_EV_K = 8.617333262145179e-5
COULOMB_EV_ANG = 14.39964547842567


def _logsumexp_1d(a: np.ndarray) -> float:
    m = float(np.max(a))
    return m if not math.isfinite(m) else m + math.log(float(np.sum(np.exp(a - m))))


def _logsumexp_axis(a: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(
        m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)), axis=axis
    )


# ============================================================================
# 1. Beutler Softcore Alchemical Coupling / Decoupling Potential
# ============================================================================
@dataclass(frozen=True)
class SoftcoreAlchemicalResult:
    """Alchemical softcore potential energy, conservative forces, and TI dU/dlambda derivatives."""

    energy_ev: float
    forces_ev_ang: np.ndarray
    du_dlambda_vdw_ev: float
    du_dlambda_elec_ev: float


def eval_softcore_alchemical(
    positions: np.ndarray,
    alchemical_mask: Sequence[bool] | np.ndarray,
    charges: Sequence[float] | np.ndarray,
    sigma: Sequence[float] | np.ndarray,
    epsilon: Sequence[float] | np.ndarray,
    *,
    lambda_vdw: float = 1.0,
    lambda_elec: float = 1.0,
    alpha_sc_lj: float = 0.5,
    beta_sc_elec_ang2: float = 1.0,
    box: Sequence[float] | np.ndarray | None = None,
    pbc: tuple[bool, bool, bool] = (True, True, True),
    rcut_ang: float = 12.0,
) -> SoftcoreAlchemicalResult:
    """Evaluate Beutler softcore alchemical LJ + Coulomb energy, forces, and dU/dlambda."""
    pos = np.asarray(positions, dtype=np.float64)
    n = pos.shape[0]
    amask = np.asarray(alchemical_mask, dtype=bool).reshape(n)
    q, sig, eps = (
        np.asarray(v, dtype=np.float64).reshape(n) for v in (charges, sigma, epsilon)
    )
    lam_v, lam_e = (
        float(np.clip(lambda_vdw, 0.0, 1.0)),
        float(np.clip(lambda_elec, 0.0, 1.0)),
    )
    bx = np.asarray(box, dtype=np.float64).reshape(3) if box is not None else None
    rc2 = float(rcut_ang) ** 2

    energy = du_dl_vdw = du_dl_elec = 0.0
    forces = np.zeros((n, 3), dtype=np.float64)

    for i in range(n):
        for j in range(i + 1, n):
            d_vec = pos[j] - pos[i]
            if bx is not None:
                for a in range(3):
                    if pbc[a] and bx[a] > 0.0:
                        d_vec[a] -= bx[a] * round(float(d_vec[a]) / float(bx[a]))
            r2 = float(np.dot(d_vec, d_vec))
            if r2 >= rc2:
                continue

            s_ij, e_ij = 0.5 * (sig[i] + sig[j]), math.sqrt(max(0.0, eps[i] * eps[j]))
            qq = COULOMB_EV_ANG * q[i] * q[j]
            f_over_r = 0.0

            if bool(amask[i] ^ amask[j]):
                if e_ij > 0.0 and s_ij > 0.0:
                    s6 = s_ij**6
                    inv_r6 = 1.0 / max(alpha_sc_lj * s6 * (1.0 - lam_v) + r2**3, 1e-30)
                    sr6 = s6 * inv_r6
                    u_core = 4.0 * e_ij * (sr6 * sr6 - sr6)
                    if lam_v > 0.0:
                        energy += lam_v * u_core
                        f_over_r += (
                            lam_v
                            * 24.0
                            * e_ij
                            * (r2 * r2)
                            * (2.0 * sr6 * sr6 - sr6)
                            * inv_r6
                        )
                    du_dl_vdw += u_core - lam_v * alpha_sc_lj * s6 * (
                        4.0 * e_ij * (-2.0 * sr6 * sr6 + sr6) * inv_r6
                    )
                if qq != 0.0:
                    reff2 = max(beta_sc_elec_ang2 * (1.0 - lam_e) + r2, 1e-24)
                    reff = math.sqrt(reff2)
                    if lam_e > 0.0:
                        energy += lam_e * qq / reff
                        f_over_r += lam_e * qq / (reff2 * reff)
                    du_dl_elec += qq / reff + 0.5 * lam_e * qq * beta_sc_elec_ang2 / (
                        reff2 * reff
                    )
            else:
                inv_r2 = 1.0 / max(r2, 1e-24)
                if e_ij > 0.0 and s_ij > 0.0:
                    sr6 = (s_ij * s_ij * inv_r2) ** 3
                    energy += 4.0 * e_ij * (sr6 * sr6 - sr6)
                    f_over_r += 24.0 * e_ij * (2.0 * sr6 * sr6 - sr6) * inv_r2
                if qq != 0.0:
                    inv_r = math.sqrt(inv_r2)
                    energy += qq * inv_r
                    f_over_r += qq * inv_r * inv_r2

            fj = f_over_r * d_vec
            forces[i] -= fj
            forces[j] += fj

    return SoftcoreAlchemicalResult(energy, forces, du_dl_vdw, du_dl_elec)


# ============================================================================
# 2. Log-Space Bennett Acceptance Ratio (BAR, Bennett 1976)
# ============================================================================
@dataclass(frozen=True)
class BarResult:
    """Two-state Bennett Acceptance Ratio free-energy difference `Delta F = F_1 - F_0`."""

    delta_f: float  # Dimensionless reduced free energy beta * (F_1 - F_0) (or [eV] if kbt_ev given)
    uncertainty: float  # 1-sigma asymptotic standard error in same units as delta_f
    iterations: int
    converged: bool


def solve_bar(
    du_forward: Sequence[float] | np.ndarray,
    du_reverse: Sequence[float] | np.ndarray,
    *,
    kbt_ev: float | None = None,
    tol: float = 1e-12,
    max_iter: int = 500,
) -> BarResult:
    """Solve 2-state Bennett Acceptance Ratio from forward `U_1(x_0) - U_0(x_0)` and reverse `U_0(x_1) - U_1(x_1)`.

    If `kbt_ev` is None, inputs `du_forward` and `du_reverse` are treated as dimensionless
    reduced energy differences `beta * Delta U` and `delta_f` is returned in `k_B T` units.
    If `kbt_ev` is provided (e.g. `k_B * 300 K` in eV), inputs are in `eV` and `delta_f` is returned in `eV`.
    """
    unit = 1.0 if kbt_ev is None else float(kbt_ev)
    w_f = np.asarray(du_forward, dtype=np.float64).reshape(-1) / unit
    w_r = np.asarray(du_reverse, dtype=np.float64).reshape(-1) / unit
    n0, n1 = w_f.size, w_r.size
    if n0 == 0 or n1 == 0:
        raise ValueError("BAR requires non-empty forward and reverse work samples")

    log_ratio = math.log(float(n1) / float(n0))
    c = (
        0.5
        * (
            (-_logsumexp_1d(-w_f) + math.log(float(n0)))
            + (_logsumexp_1d(-w_r) - math.log(float(n1)))
        )
        - log_ratio
    )
    converged, it_done = False, 0
    for it in range(1, max_iter + 1):
        it_done = it
        c_new = (
            c
            + _logsumexp_1d(-np.logaddexp(0.0, w_r + c + log_ratio))
            - _logsumexp_1d(-np.logaddexp(0.0, w_f - c - log_ratio))
        )
        converged, c = abs(c_new - c) <= tol, c_new
        if converged:
            break

    f0 = 1.0 / (1.0 + np.exp(np.clip(w_f - c - log_ratio, -500.0, 500.0)))
    f1 = 1.0 / (1.0 + np.exp(np.clip(w_r + c + log_ratio, -500.0, 500.0)))
    m0, m1 = float(np.mean(f0)), float(np.mean(f1))
    var = max(
        0.0,
        (float(np.mean(f0 * f0)) / max(m0 * m0, 1e-24) - 1.0) / n0
        + (float(np.mean(f1 * f1)) / max(m1 * m1, 1e-24) - 1.0) / n1,
    )
    return BarResult((c + log_ratio) * unit, math.sqrt(var) * unit, it_done, converged)


# ============================================================================
# 3. Self-Contained Log-Space Multistate BAR (MBAR, Shirts & Chodera 2008)
# ============================================================================
@dataclass(frozen=True)
class MbarResult:
    """Multistate BAR dimensionless/eV free energies `f_k` and pairwise uncertainties."""

    free_energies: np.ndarray  # (K,) free energies anchored at f_0 = 0
    covariance: np.ndarray  # (K, K) asymptotic covariance matrix
    delta_f_total: float  # f_{K-1} - f_0
    delta_f_total_uncertainty: float  # 1-sigma uncertainty on f_{K-1} - f_0
    iterations: int
    converged: bool


def solve_mbar(
    u_kn: np.ndarray,
    n_k: Sequence[int] | np.ndarray,
    *,
    kbt_ev: float | None = None,
    tol: float = 1e-11,
    max_iter: int = 2000,
) -> MbarResult:
    """Solve Multistate Bennett Acceptance Ratio (MBAR) in log-sum-exp space.

    Parameters
    ----------
    u_kn : np.ndarray
        Potential matrix of shape `(K, N_tot)` (or `(K, K, N_per_state)` automatically flattened
        to `(K, K * N_per_state)`), containing energy of all `N_tot = sum_k N_k` configurations
        evaluated in each of the `K` thermodynamic states. Reduced `beta * U` when `kbt_ev=None`,
        or in `eV` when `kbt_ev` is specified.
    n_k : Sequence[int]
        Number of uncorrelated samples `(N_0, ..., N_{K-1})` drawn from each state `k`.
    """
    nk = np.asarray(n_k, dtype=np.int64).reshape(-1)
    k_states = nk.size
    u = np.asarray(u_kn, dtype=np.float64)
    if u.ndim == 3:
        if u.shape[:2] != (k_states, k_states):
            raise ValueError(f"Invalid 3D u_kln shape {u.shape} for K={k_states}")
        u = np.transpose(u, (1, 0, 2)).reshape(k_states, -1)
    elif u.ndim != 2 or u.shape[0] != k_states:
        raise ValueError(f"Expected u_kn shape ({k_states}, N_tot), got {u.shape}")
    if u.shape[1] != int(np.sum(nk)):
        raise ValueError(
            f"sum(n_k)={int(np.sum(nk))} does not match u_kn.shape[1]={u.shape[1]}"
        )

    unit = 1.0 if kbt_ev is None else float(kbt_ev)
    u = u / unit if kbt_ev is not None else u
    active = nk > 0
    log_nk = np.where(active, np.log(np.maximum(nk, 1).astype(np.float64)), -np.inf)
    f = np.zeros(k_states, dtype=np.float64)
    converged, it_done = False, 0
    for it in range(1, max_iter + 1):
        it_done = it
        log_d = _logsumexp_axis((log_nk + f)[active, None] - u[active, :], axis=0)
        f_new = -_logsumexp_axis(-u - log_d[None, :], axis=1)
        f_new -= f_new[0]
        converged, f = float(np.max(np.abs(f_new - f))) <= tol, f_new
        if converged:
            break

    # Asymptotic MBAR weight matrix W (N_tot, K) and SVD covariance (Shirts & Chodera App. D)
    log_d = _logsumexp_axis((log_nk + f)[active, None] - u[active, :], axis=0)
    w = np.exp(np.clip(f[None, :] - u.T - log_d[:, None], -700.0, 50.0))
    w /= np.maximum(np.sum(w, axis=0, keepdims=True), 1e-30)

    _, s, vt = np.linalg.svd(w, full_matrices=False)
    v, sm = vt.T, np.diag(s)
    mid = np.eye(s.size) - sm @ v.T @ np.diag(nk.astype(np.float64)) @ v @ sm
    cov = (v @ sm @ np.linalg.pinv(mid, rcond=1e-10) @ sm @ v.T) * (unit * unit)
    var = max(0.0, float(cov[0, 0] + cov[-1, -1] - 2.0 * cov[0, -1]))
    return MbarResult(
        f * unit, cov, float((f[-1] - f[0]) * unit), math.sqrt(var), it_done, converged
    )
