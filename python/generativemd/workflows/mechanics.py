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
HPLANCK_EV_PS = 4.135667696e-3  # Planck constant h in eV * ps (1 THz = 1 ps^-1)
BOLTZ_EV = 8.617333262145179e-5
EV_K_TO_J_MOL_K = 96485.33212331002
THZ_TO_CM_INV = 33.356409519815204


@dataclass(frozen=True)
class ElasticResult:
    """Orthorhombic 3x3 normal-strain elastic stiffness matrix [GPa] and derived moduli."""

    c_normal_gpa: (
        np.ndarray
    )  # (3, 3) symmetric [[C11, C12, C13], [C12, C22, C23], [C13, C23, C33]]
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


def _eval_scaled(
    base: System,
    bundle: PotentialBundle,
    x_ref: np.ndarray,
    b_ref: np.ndarray,
    scale: np.ndarray | float,
    relax_steps: int = 0,
    fmax: float = 1e-3,
    virial: bool = False,
) -> tuple[float, np.ndarray, float]:
    """Scale cell & positions affinely, optionally relax internal coordinates, and evaluate."""
    s_sys = base.copy()
    s_sys.box = b_ref * scale
    s_sys.positions = x_ref * (
        scale[None, :] if isinstance(scale, np.ndarray) else scale
    )
    with Simulation(s_sys, bundle) as sim:
        if relax_steps > 0:
            sim.minimize(fmax=fmax, steps=relax_steps)
        pe, _, vir6 = sim.eval(compute_virial=virial)
        return float(pe), vir6, float(np.prod(sim.box))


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
    bundle, base = make_potential(potential), system.copy()
    with Simulation(base, bundle) as sim0:
        if relax_initial:
            sim0.minimize(fmax=fmax, steps=max_relax_steps)
        x_ref, b_ref = sim0.positions.copy(), sim0.box.copy()

    c_raw = np.zeros((3, 3), dtype=np.float64)
    r_steps = max_relax_steps if relax_internal else 0
    for b_ax in range(3):
        sigs: list[np.ndarray] = []
        for sign in (+1.0, -1.0):
            scale = np.ones(3, dtype=np.float64)
            scale[b_ax] = 1.0 + sign * strain
            _, vir6, vol = _eval_scaled(
                base, bundle, x_ref, b_ref, scale, r_steps, fmax, True
            )
            sigs.append(-(vir6[:3] / vol) * EV_ANG3_TO_GPA)
        c_raw[:, b_ax] = (sigs[0] - sigs[1]) / (2.0 * strain)

    c_sym = 0.5 * (c_raw + c_raw.T)
    c11 = float(np.mean(np.diag(c_sym)))
    c12 = float((c_sym[0, 1] + c_sym[0, 2] + c_sym[1, 2]) / 3.0)
    return ElasticResult(c_sym, c11, c12, 0.5 * (c11 - c12), float(np.sum(c_sym) / 9.0))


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

    x0, b0 = system.positions.copy(), system.box.copy()
    r_steps = 200 if relax_internal else 0
    vols = system.volume * scales
    enes = np.array(
        [
            _eval_scaled(
                system, bundle, x0, b0, float(s) ** (1.0 / 3.0), r_steps, fmax
            )[0]
            for s in scales
        ]
    )

    g = vols ** (-2.0 / 3.0)
    gd = np.linspace(float(np.min(g)) * 0.98, float(np.max(g)) * 1.02, 4000)
    v0 = float(gd[int(np.argmin(np.polyval(np.polyfit(g, enes, deg=3), gd)))]) ** (-1.5)
    for _ in range(8):
        f = 0.5 * ((v0 / vols) ** (2.0 / 3.0) - 1.0)
        _, c1, c2, _ = np.linalg.lstsq(
            np.column_stack([np.ones_like(f), f, f**2, f**3]), enes, rcond=None
        )[0]
        if abs(float(c2)) > 1e-12:
            v0 /= (1.0 - float(c1) / float(c2)) ** 1.5

    f = 0.5 * ((v0 / vols) ** (2.0 / 3.0) - 1.0)
    e0, c2, c3 = (
        float(c)
        for c in np.linalg.lstsq(
            np.column_stack([np.ones_like(f), f**2, f**3]), enes, rcond=None
        )[0]
    )
    # E(f) = E0 + (9/2)*V0*B0*f^2 + (9/2)*V0*B0*(B0' - 4)*f^3
    return EOSResult(
        float(v0),
        e0,
        float((2.0 * c2 / (9.0 * v0)) * EV_ANG3_TO_GPA),
        float(4.0 + c3 / c2 if abs(c2) > 1e-12 else 4.0),
        vols,
        enes,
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
    bundle, dof = make_potential(potential), 3 * system.n_atoms
    inv_sqrt_m = 1.0 / np.sqrt(
        np.repeat(np.asarray(system.masses, dtype=np.float64), 3)
    )
    hess = np.zeros((dof, dof), dtype=np.float64)
    x0 = system.positions.copy()

    with Simulation(system, bundle) as sim:
        for idx in range(dof):
            at, ax = divmod(idx, 3)
            xp, xm = x0.copy(), x0.copy()
            xp[at, ax] += delta_ang
            xm[at, ax] -= delta_ang
            sim.positions = xp
            _, fp, _ = sim.eval(compute_virial=False)
            sim.positions = xm
            _, fm, _ = sim.eval(compute_virial=False)
            hess[idx, :] = -(fp.reshape(-1) - fm.reshape(-1)) / (2.0 * delta_ang)

    eigvals = np.linalg.eigvalsh(
        0.5 * (hess + hess.T) * np.outer(inv_sqrt_m, inv_sqrt_m)
    )
    signed_thz = np.sign(eigvals) * np.sqrt(np.abs(eigvals) / MVV2E) / (2.0 * math.pi)
    n_imag = int(np.sum(signed_thz < -acoustic_cutoff_thz))
    active_thz = signed_thz[signed_thz > acoustic_cutoff_thz]
    h_nu = HPLANCK_EV_PS * active_thz
    zpe_ev = float(0.5 * np.sum(h_nu))

    if temp_k <= 1e-6 or len(h_nu) == 0:
        u_vib, f_vib, s_vib, cv = zpe_ev, zpe_ev, 0.0, 0.0
    else:
        kbt = BOLTZ_EV * float(temp_k)
        x = np.clip(h_nu / kbt, 1e-9, 500.0)
        ex = np.exp(-x)
        omex = np.maximum(1.0 - ex, 1e-30)
        u_vib = float(np.sum(0.5 * h_nu + h_nu * (ex / omex)))
        f_vib = float(np.sum(0.5 * h_nu + kbt * np.log(omex)))
        s_vib = (u_vib - f_vib) / float(temp_k)
        cv = float(BOLTZ_EV * np.sum((x * x) * ex / (omex * omex)))

    return VibrationalThermoResult(
        float(temp_k),
        active_thz,
        active_thz * THZ_TO_CM_INV,
        n_imag,
        zpe_ev,
        u_vib,
        f_vib,
        s_vib,
        s_vib * EV_K_TO_J_MOL_K,
        cv * EV_K_TO_J_MOL_K,
    )
