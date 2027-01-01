"""Flagship Pillar 2: Crystal Mechanics, Birch-Murnaghan EOS, & Phonon Thermodynamics.

Provides zero-boilerplate GPU materials characterization across ANY potential bundle:
  1. ``compute_elastic_constants``: Orthorhombic elastic stiffness sub-tensor ``(C11..C33, C12..C23)``
     in GPa with optional internal sublattice relaxation (critical for diamond/perovskite crystals),
     plus Voigt bulk modulus ``B_V`` and tetragonal shear modulus ``C'``.
  2. ``compute_eos_birch_murnaghan``: Isotropic volume scan + exact 3rd-order Birch-Murnaghan EOS
     fit ``(V0, E0, B0 [GPa], B0')``.
  3. ``compute_vibrational_thermodynamics``: GPU finite-displacement mass-weighted Hessian
     diagonalization -> harmonic phonon frequencies (THz & cm^-1), Zero-Point Energy (ZPE),
     vibrational free energy ``F_vib(T)``, entropy ``S_vib(T)``, and heat capacity ``C_V(T)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..core.compiler import PotentialBundle
from ..core.compiler import potential as make_potential
from ..core.simulation import Simulation

if TYPE_CHECKING:
    from pathlib import Path

    from ..core.system import System

EV_ANG3_TO_GPA = 160.2176634
MVV2E = 1.0364269656262174e-4
HPLANCK_EV_PS = (
    4.135667696e-3  # Planck constant h in eV * ps (since 1 THz = 1 ps^-1 -> h*nu in eV)
)
BOLTZ_EV = 8.617333262145179e-5
EV_K_TO_J_MOL_K = 96485.33212331002
THZ_TO_CM_INV = 33.356409519815204


@dataclass(frozen=True)
class ElasticResult:
    """Orthorhombic 3x3 normal-strain elastic stiffness matrix [GPa] and derived moduli."""

    c_normal_gpa: (
        np.ndarray
    )  # (3, 3) symmetric matrix [[C11, C12, C13], [C12, C22, C23], [C13, C23, C33]]
    c11_gpa: float
    c12_gpa: float
    c44_tetragonal_gpa: float  # C' = (C11 - C12) / 2
    bulk_modulus_voigt_gpa: float


@dataclass(frozen=True)
class EOSResult:
    """Third-order Birch-Murnaghan Equation of State fit."""

    v0_ang3: float
    e0_ev: float
    b0_gpa: float
    b0_prime: float
    volumes_ang3: np.ndarray
    energies_ev: np.ndarray


@dataclass(frozen=True)
class VibrationalThermoResult:
    """Quantum harmonic vibrational frequencies and thermodynamic functions at temperature T."""

    temp_k: float
    frequencies_thz: np.ndarray
    frequencies_cm_inv: np.ndarray
    n_imaginary_modes: int
    zpe_ev: float
    internal_energy_vib_ev: float
    helmholtz_free_energy_vib_ev: float
    entropy_vib_ev_k: float
    entropy_vib_j_mol_k: float
    heat_capacity_cv_j_mol_k: float


def compute_elastic_constants(
    system: System,
    potential: PotentialBundle | str | Path | None = None,
    *,
    strain: float = 2e-3,
    relax_initial: bool = True,
    relax_internal: bool = True,
    fmax: float = 1e-3,
    max_relax_steps: int = 300,
) -> ElasticResult:
    """Compute normal elastic stiffness constants ``C11..C33, C12, C13, C23`` [GPa] on GPU."""
    bundle = make_potential(potential)
    base = system.copy()

    with Simulation(base, bundle) as sim0:
        if relax_initial:
            sim0.minimize(fmax=fmax, steps=max_relax_steps)
        x_ref = sim0.positions.copy()
        b_ref = sim0.box.copy()

    c_raw = np.zeros((3, 3), dtype=np.float64)
    # Stress tensor sigma_aa = -W_aa / V (positive under tension, C_ab = d(sigma_aa) / d(eps_bb)).
    for b_ax in range(3):
        sig_plus = np.zeros(3, dtype=np.float64)
        sig_minus = np.zeros(3, dtype=np.float64)
        for sign, dst_sig in ((+1.0, sig_plus), (-1.0, sig_minus)):
            s_sys = base.copy()
            scale = np.ones(3, dtype=np.float64)
            scale[b_ax] = 1.0 + sign * strain
            s_sys.box = b_ref * scale
            s_sys.positions = x_ref * scale[None, :]
            with Simulation(s_sys, bundle) as sim:
                if relax_internal:
                    sim.minimize(fmax=fmax, steps=max_relax_steps)
                _, _, vir6 = sim.eval(compute_virial=True)
                vol = float(np.prod(sim.box))
                # vir6[0..2] = W_xx, W_yy, W_zz = -dE/d(eps); Cauchy stress sigma = -W / V * GPa
                dst_sig[:] = -(vir6[:3] / vol) * EV_ANG3_TO_GPA
        c_raw[:, b_ax] = (sig_plus - sig_minus) / (2.0 * strain)

    c_sym = 0.5 * (c_raw + c_raw.T)
    c11 = float(np.mean(np.diag(c_sym)))
    c12 = float((c_sym[0, 1] + c_sym[0, 2] + c_sym[1, 2]) / 3.0)
    b_voigt = float(np.sum(c_sym) / 9.0)
    c_prime = 0.5 * (c11 - c12)
    return ElasticResult(
        c_normal_gpa=c_sym,
        c11_gpa=c11,
        c12_gpa=c12,
        c44_tetragonal_gpa=c_prime,
        bulk_modulus_voigt_gpa=b_voigt,
    )


def compute_eos_birch_murnaghan(
    system: System,
    potential: PotentialBundle | str | Path | None = None,
    *,
    vol_scales: np.ndarray | tuple[float, ...] = (
        0.94,
        0.96,
        0.98,
        1.00,
        1.02,
        1.04,
        1.06,
    ),
    relax_internal: bool = False,
    fmax: float = 1e-3,
) -> EOSResult:
    """Scan ``E(V)`` on GPU and fit the 3rd-order Birch-Murnaghan Equation of State."""
    bundle = make_potential(potential)
    scales = np.asarray(vol_scales, dtype=np.float64)
    if len(scales) < 4:
        raise ValueError("Birch-Murnaghan EOS fit requires at least 4 volume points")

    v_base = system.volume
    x_base = system.positions.copy()
    b_base = system.box.copy()
    vols = np.empty(len(scales), dtype=np.float64)
    enes = np.empty(len(scales), dtype=np.float64)

    for idx, vs in enumerate(scales):
        lin = float(vs) ** (1.0 / 3.0)
        s_sys = system.copy()
        s_sys.box = b_base * lin
        s_sys.positions = x_base * lin
        with Simulation(s_sys, bundle) as sim:
            if relax_internal:
                sim.minimize(fmax=fmax, steps=200)
            pe, _, _ = sim.eval(compute_virial=False)
        vols[idx] = v_base * float(vs)
        enes[idx] = pe

    # Initial V0 estimate from polynomial fit in V^(-2/3): E(g) = a0 + a1*g + a2*g^2 + a3*g^3.
    g = vols ** (-2.0 / 3.0)
    poly = np.polyfit(g, enes, deg=3)
    # Refine V0 via dense grid minimum of cubic in g within scanned range, then exact BM fit in Eulerian strain f.
    g_dense = np.linspace(float(np.min(g)) * 0.98, float(np.max(g)) * 1.02, 4000)
    g0 = float(g_dense[int(np.argmin(np.polyval(poly, g_dense)))])
    v0 = g0 ** (-1.5)

    for _ in range(8):
        f = 0.5 * ((v0 / vols) ** (2.0 / 3.0) - 1.0)
        # E(f) = E0 + c1*f + c2*f^2 + c3*f^3; drive c1 -> 0 by Newton update on V0
        X = np.column_stack([np.ones_like(f), f, f**2, f**3])
        coeffs, *_ = np.linalg.lstsq(X, enes, rcond=None)
        e0, c1, c2, c3 = (float(c) for c in coeffs)
        if abs(c2) > 1e-12:
            f_min = -c1 / (2.0 * c2)
            v0 = v0 / ((1.0 + 2.0 * f_min) ** 1.5)

    f = 0.5 * ((v0 / vols) ** (2.0 / 3.0) - 1.0)
    X2 = np.column_stack([np.ones_like(f), f**2, f**3])
    c_bm, *_ = np.linalg.lstsq(X2, enes, rcond=None)
    e0 = float(c_bm[0])
    c2 = float(c_bm[1])
    c3 = float(c_bm[2])
    # In 3rd-order Birch-Murnaghan: E(f) = E0 + (9/2)*V0*B0 * f^2 + (9/2)*V0*B0*(B0' - 4) * f^3
    b0_ev_ang3 = (2.0 * c2) / (9.0 * v0)
    b0_gpa = b0_ev_ang3 * EV_ANG3_TO_GPA
    b0_prime = 4.0 + (c3 / c2) if abs(c2) > 1e-12 else 4.0

    return EOSResult(
        v0_ang3=float(v0),
        e0_ev=e0,
        b0_gpa=float(b0_gpa),
        b0_prime=float(b0_prime),
        volumes_ang3=vols,
        energies_ev=enes,
    )


def compute_vibrational_thermodynamics(
    system: System,
    potential: PotentialBundle | str | Path | None = None,
    *,
    temp_k: float = 300.0,
    delta_ang: float = 1e-3,
    acoustic_cutoff_thz: float = 0.15,
) -> VibrationalThermoResult:
    """Compute GPU finite-displacement phonon frequencies and quantum harmonic thermodynamics."""
    bundle = make_potential(potential)
    n = system.n_atoms
    dof = 3 * n
    masses = np.asarray(system.masses, dtype=np.float64)
    inv_sqrt_m = 1.0 / np.sqrt(np.repeat(masses, 3))

    hess = np.zeros((dof, dof), dtype=np.float64)
    x0 = system.positions.copy()

    with Simulation(system, bundle) as sim:
        for idx in range(dof):
            at, ax = divmod(idx, 3)
            xp = x0.copy()
            xm = x0.copy()
            xp[at, ax] += delta_ang
            xm[at, ax] -= delta_ang
            sim.positions = xp
            _, fp, _ = sim.eval(compute_virial=False)
            sim.positions = xm
            _, fm, _ = sim.eval(compute_virial=False)
            # d^2 E / (dx_idx dx_j) = -(F_j(+delta) - F_j(-delta)) / (2 * delta)
            hess[idx, :] = -(fp.reshape(-1) - fm.reshape(-1)) / (2.0 * delta_ang)

    hess = 0.5 * (hess + hess.T)
    dyn_mat = hess * np.outer(inv_sqrt_m, inv_sqrt_m)
    eigvals = np.linalg.eigvalsh(dyn_mat)

    # Convert eigenvalues [eV / (amu * A^2)] -> angular frequency omega [rad/ps]:
    # omega^2 = eigval / kMvv2e; frequency nu [THz = ps^-1] = omega / (2*pi)
    signed_thz = np.sign(eigvals) * np.sqrt(np.abs(eigvals) / MVV2E) / (2.0 * math.pi)
    n_imag = int(np.sum(signed_thz < -acoustic_cutoff_thz))
    active_thz = signed_thz[signed_thz > acoustic_cutoff_thz]

    h_nu = HPLANCK_EV_PS * active_thz
    zpe_ev = float(0.5 * np.sum(h_nu))

    if temp_k <= 1e-6 or len(h_nu) == 0:
        return VibrationalThermoResult(
            temp_k=float(temp_k),
            frequencies_thz=active_thz,
            frequencies_cm_inv=active_thz * THZ_TO_CM_INV,
            n_imaginary_modes=n_imag,
            zpe_ev=zpe_ev,
            internal_energy_vib_ev=zpe_ev,
            helmholtz_free_energy_vib_ev=zpe_ev,
            entropy_vib_ev_k=0.0,
            entropy_vib_j_mol_k=0.0,
            heat_capacity_cv_j_mol_k=0.0,
        )

    kbt = BOLTZ_EV * float(temp_k)
    x = np.clip(h_nu / kbt, 1e-9, 500.0)
    ex = np.exp(-x)
    one_minus_ex = np.maximum(1.0 - ex, 1e-30)
    n_bose = ex / one_minus_ex

    u_vib = float(np.sum(0.5 * h_nu + h_nu * n_bose))
    f_vib = float(np.sum(0.5 * h_nu + kbt * np.log(one_minus_ex)))
    s_vib_ev_k = (u_vib - f_vib) / float(temp_k)
    cv_ev_k = float(BOLTZ_EV * np.sum((x * x) * ex / (one_minus_ex * one_minus_ex)))

    return VibrationalThermoResult(
        temp_k=float(temp_k),
        frequencies_thz=active_thz,
        frequencies_cm_inv=active_thz * THZ_TO_CM_INV,
        n_imaginary_modes=n_imag,
        zpe_ev=zpe_ev,
        internal_energy_vib_ev=u_vib,
        helmholtz_free_energy_vib_ev=f_vib,
        entropy_vib_ev_k=s_vib_ev_k,
        entropy_vib_j_mol_k=s_vib_ev_k * EV_K_TO_J_MOL_K,
        heat_capacity_cv_j_mol_k=cv_ev_k * EV_K_TO_J_MOL_K,
    )
