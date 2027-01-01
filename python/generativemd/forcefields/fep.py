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
    if not math.isfinite(m):
        return m
    return m + math.log(float(np.sum(np.exp(a - m))))


def _logsumexp_axis(a: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    s = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    return np.squeeze(s, axis=axis)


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
    q = np.asarray(charges, dtype=np.float64).reshape(n)
    sig = np.asarray(sigma, dtype=np.float64).reshape(n)
    eps = np.asarray(epsilon, dtype=np.float64).reshape(n)

    lam_v = float(np.clip(lambda_vdw, 0.0, 1.0))
    lam_e = float(np.clip(lambda_elec, 0.0, 1.0))
    bx = np.asarray(box, dtype=np.float64).reshape(3) if box is not None else None
    rc2 = float(rcut_ang) * float(rcut_ang)

    energy = 0.0
    du_dl_vdw = 0.0
    du_dl_elec = 0.0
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

            is_cross = bool(amask[i] ^ amask[j])
            s_ij = 0.5 * (sig[i] + sig[j])
            e_ij = math.sqrt(max(0.0, eps[i] * eps[j]))
            qq = COULOMB_EV_ANG * q[i] * q[j]
            f_over_r = 0.0  # (-dU/dr) / r

            if is_cross:
                # --- Softcore LJ: R6 = alpha_sc * s^6 * (1 - lam_v) + r^6 ---
                if e_ij > 0.0 and s_ij > 0.0:
                    s6 = s_ij**6
                    r6 = r2 * r2 * r2
                    c_sc = alpha_sc_lj * s6 * (1.0 - lam_v)
                    reff6 = max(c_sc + r6, 1e-30)
                    u_core = 4.0 * e_ij * ((s6 * s6) / (reff6 * reff6) - s6 / reff6)
                    if lam_v > 0.0:
                        energy += lam_v * u_core
                        # d(reff6)/dr = 6 * r^5 => -dU/dr / r = lam_v * 24 * eps * r^4 * (2*s^12/reff6^3 - s^6/reff6^2)
                        f_over_r += (
                            lam_v
                            * 24.0
                            * e_ij
                            * (r2 * r2)
                            * (2.0 * (s6 * s6) / (reff6**3) - s6 / (reff6 * reff6))
                        )
                    # dU/dlam_v = u_core + lam_v * (d u_core / d reff6) * (-alpha_sc * s^6)
                    du_dreff6 = (
                        4.0
                        * e_ij
                        * (-2.0 * (s6 * s6) / (reff6**3) + s6 / (reff6 * reff6))
                    )
                    du_dl_vdw += u_core - lam_v * alpha_sc_lj * s6 * du_dreff6

                # --- Softcore Coulomb: R2_qq = beta_sc * (1 - lam_e) + r^2 ---
                if qq != 0.0:
                    reff2_q = max(beta_sc_elec_ang2 * (1.0 - lam_e) + r2, 1e-24)
                    reff_q = math.sqrt(reff2_q)
                    if lam_e > 0.0:
                        energy += lam_e * qq / reff_q
                        f_over_r += lam_e * qq / (reff2_q * reff_q)
                    du_dl_elec += qq / reff_q + 0.5 * lam_e * qq * beta_sc_elec_ang2 / (
                        reff2_q * reff_q
                    )
            else:
                # Non-alchemical pair (full lambda = 1 interaction)
                r2_safe = max(r2, 1e-24)
                inv_r2 = 1.0 / r2_safe
                if e_ij > 0.0 and s_ij > 0.0:
                    sr2 = (s_ij * s_ij) * inv_r2
                    sr6 = sr2 * sr2 * sr2
                    energy += 4.0 * e_ij * (sr6 * sr6 - sr6)
                    f_over_r += 24.0 * e_ij * (2.0 * sr6 * sr6 - sr6) * inv_r2
                if qq != 0.0:
                    inv_r = math.sqrt(inv_r2)
                    energy += qq * inv_r
                    f_over_r += qq * inv_r * inv_r2

            fj = f_over_r * d_vec
            forces[i] -= fj
            forces[j] += fj

    return SoftcoreAlchemicalResult(
        energy_ev=energy,
        forces_ev_ang=forces,
        du_dlambda_vdw_ev=du_dl_vdw,
        du_dlambda_elec_ev=du_dl_elec,
    )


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
    scale = 1.0 if kbt_ev is None else (1.0 / float(kbt_ev))
    w_f = np.asarray(du_forward, dtype=np.float64).reshape(-1) * scale
    w_r = np.asarray(du_reverse, dtype=np.float64).reshape(-1) * scale
    n0 = w_f.size
    n1 = w_r.size
    if n0 == 0 or n1 == 0:
        raise ValueError("BAR requires non-empty forward and reverse work samples")

    log_ratio = math.log(float(n1) / float(n0))
    # Initialize with Zwanzig exponential average midpoint
    df_f = -_logsumexp_1d(-w_f) + math.log(float(n0))
    df_r = _logsumexp_1d(-w_r) - math.log(float(n1))
    c = 0.5 * (df_f + df_r) - log_ratio

    converged = False
    it_done = 0
    for it in range(1, max_iter + 1):
        it_done = it
        # Fermi functions f(x) = 1 / (1 + exp(x)) => log f(x) = -logaddexp(0, x)
        log_num = _logsumexp_1d(-np.logaddexp(0.0, w_f - c - log_ratio))
        log_den = _logsumexp_1d(-np.logaddexp(0.0, w_r + c + log_ratio))
        c_new = c + (log_den - log_num)
        if abs(c_new - c) <= tol:
            c = c_new
            converged = True
            break
        c = c_new

    df_reduced = c + log_ratio
    # Shirts et al. (2003) / Bennett (1976) asymptotic BAR variance
    f0 = 1.0 / (1.0 + np.exp(np.clip(w_f - c - log_ratio, -500.0, 500.0)))
    f1 = 1.0 / (1.0 + np.exp(np.clip(w_r + c + log_ratio, -500.0, 500.0)))
    m_tot = float(n0 + n1)
    # Pooled expectation of Fermi overlap integral
    mean_f0 = float(np.mean(f0))
    mean_f1 = float(np.mean(f1))
    mean_f0_sq = float(np.mean(f0 * f0))
    mean_f1_sq = float(np.mean(f1 * f1))
    denom_sq = max((n0 * mean_f0 + n1 * mean_f1) / m_tot, 1e-15) ** 2
    numer = (n0 * mean_f0_sq + n1 * mean_f1_sq) / m_tot
    var_red = max(0.0, (numer / denom_sq - 1.0) / m_tot + (1.0 / n0 + 1.0 / n1) * 0.0)
    # Exact Bennett two-sample variance formula:
    var_bennett = max(
        0.0,
        (mean_f0_sq / max(mean_f0 * mean_f0, 1e-24) - 1.0) / n0
        + (mean_f1_sq / max(mean_f1 * mean_f1, 1e-24) - 1.0) / n1,
    )
    sigma_red = math.sqrt(max(var_bennett, var_red * 0.0))

    out_unit = 1.0 if kbt_ev is None else float(kbt_ev)
    return BarResult(
        delta_f=df_reduced * out_unit,
        uncertainty=sigma_red * out_unit,
        iterations=it_done,
        converged=converged,
    )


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
        # Shape (K_sampled, K_eval, N_per_state) or (K_eval, K_sampled, N_per_state):
        # Convention u_kln[k_sampled, l_eval, n] -> transpose to (l_eval, k_sampled * n)
        if u.shape[0] == k_states and u.shape[1] == k_states:
            u = np.transpose(u, (1, 0, 2)).reshape(k_states, -1)
        else:
            raise ValueError(f"Invalid 3D u_kln shape {u.shape} for K={k_states}")
    elif u.ndim != 2 or u.shape[0] != k_states:
        raise ValueError(f"Expected u_kn shape ({k_states}, N_tot), got {u.shape}")

    n_tot = int(np.sum(nk))
    if u.shape[1] != n_tot:
        raise ValueError(f"sum(n_k)={n_tot} does not match u_kn.shape[1]={u.shape[1]}")

    if kbt_ev is not None:
        u = u / float(kbt_ev)

    active = nk > 0
    log_nk = np.where(active, np.log(np.maximum(nk, 1).astype(np.float64)), -np.inf)
    f = np.zeros(k_states, dtype=np.float64)

    converged = False
    it_done = 0
    for it in range(1, max_iter + 1):
        it_done = it
        # log_denom[n] = log sum_{m: N_m > 0} N_m * exp(f_m - u_mn)
        terms = (log_nk + f)[active, None] - u[active, :]
        log_denom = _logsumexp_axis(terms, axis=0)  # (N_tot,)
        # f_i = -log sum_n exp(-u_in - log_denom[n])
        f_new = -_logsumexp_axis(-u - log_denom[None, :], axis=1)
        f_new = f_new - f_new[0]

        diff = float(np.max(np.abs(f_new - f)))
        # Damped / Aitken-friendly update
        f = f_new
        if diff <= tol:
            converged = True
            break

    # Asymptotic MBAR weight matrix W (N_tot, K) and generalized inverse covariance Theta
    terms = (log_nk + f)[active, None] - u[active, :]
    log_denom = _logsumexp_axis(terms, axis=0)
    log_w = f[None, :] - u.T - log_denom[:, None]  # (N_tot, K)
    w = np.exp(np.clip(log_w, -700.0, 50.0))
    # Normalize columns so sum_n W_{nk} == 1
    col_sums = np.maximum(np.sum(w, axis=0, keepdims=True), 1e-30)
    w = w / col_sums

    n_diag = np.diag(nk.astype(np.float64))
    # Shirts & Chodera Eq. (D8): Theta = W^T (I - W N W^T)^+ W; via SVD of W: W = U S V^T =>
    # Theta = V * diag(s_i^2 / (1 - s_i^2 * ...)) or direct Moore-Penrose pseudoinverse of
    # ( (W^T W)^+ - N + 11^T )^+! Even cleaner & exact for any K <= 200:
    # Let M_mat = diag(1) - W^T W N => covariance via SVD of W (Shirts & Chodera Appendix D):
    _u_svd, s_svd, vt_svd = np.linalg.svd(w, full_matrices=False)
    v_svd = vt_svd.T
    s_mat = np.diag(s_svd)
    mid = np.eye(s_svd.size) - s_mat @ v_svd.T @ n_diag @ v_svd @ s_mat
    mid_pinv = np.linalg.pinv(mid, rcond=1e-10)
    theta_cov = v_svd @ s_mat @ mid_pinv @ s_mat @ v_svd.T

    out_unit = 1.0 if kbt_ev is None else float(kbt_ev)
    cov_out = theta_cov * (out_unit * out_unit)
    var_0_last = max(
        0.0,
        float(cov_out[0, 0] + cov_out[-1, -1] - 2.0 * cov_out[0, -1]),
    )
    return MbarResult(
        free_energies=f * out_unit,
        covariance=cov_out,
        delta_f_total=float((f[-1] - f[0]) * out_unit),
        delta_f_total_uncertainty=math.sqrt(var_0_last),
        iterations=it_done,
        converged=converged,
    )
