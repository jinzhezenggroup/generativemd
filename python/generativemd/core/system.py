"""Unified System, Topology, and multi-ecosystem structure/trajectory I/O for GenerativeMD.

Supports native Python reading and writing across the four major MD ecosystems:
  1. Materials / MLIPs (GPUMD & ASE): Extended XYZ (`model.xyz`, `.extxyz`, `.xyz`) & VASP `POSCAR`
  2. Classical / Multiscale MD: LAMMPS `.data` (`atomic`, `charge`, `molecular`, `full` + topology)
  3. Biomolecular MD (GROMACS): `.gro` + `.top` (`[ defaults ]`, `[ atomtypes ]`, `[ moleculetype ]`,
     `[ atoms ]`, `[ bonds ]`, `[ angles ]`, `[ dihedrals ]`, `[ pairs ]`, `[ exclusions ]`, `[ molecules ]`)
  4. Biomolecular MD (AMBER): `prmtop` + `inpcrd` / `.rst7` (`%FLAG` sections, 1-4 `SCEE`/`SCNB`, exclusions)
  5. Trajectories: multi-frame `.extxyz` and binary CHARMM/NAMD/VMD/MDAnalysis `.dcd`
"""

from __future__ import annotations

import math
import re
import struct
from collections import deque
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

KCAL_MOL_TO_EV = 0.04336410424180094
KJ_MOL_TO_EV = 0.010364269656262174
AMBER_CHARGE_SCALE = 18.2223
DEG_TO_RAD = math.pi / 180.0

COMB_RULE_LORENTZ_BERTHELOT = 0
COMB_RULE_GEOMETRIC = 1
COMB_RULE_SIXTHPOWER = 2

LJ_12_6 = 0
LJ_9_6 = 1

COUL_DSF = 0
COUL_PME = 1

VSITE_COLINEAR = 1
VSITE_BISECTOR = 2
VSITE_LINEAR3 = 3

# Standard IUPAC atomic weights (amu) and atomic numbers.
_PERIODIC_TABLE: tuple[tuple[int, str, float], ...] = (
    (1, "H", 1.008),
    (2, "He", 4.0026),
    (3, "Li", 6.94),
    (4, "Be", 9.0122),
    (5, "B", 10.81),
    (6, "C", 12.011),
    (7, "N", 14.007),
    (8, "O", 15.999),
    (9, "F", 18.998),
    (10, "Ne", 20.180),
    (11, "Na", 22.990),
    (12, "Mg", 24.305),
    (13, "Al", 26.982),
    (14, "Si", 28.085),
    (15, "P", 30.974),
    (16, "S", 32.06),
    (17, "Cl", 35.45),
    (18, "Ar", 39.948),
    (19, "K", 39.098),
    (20, "Ca", 40.078),
    (21, "Sc", 44.956),
    (22, "Ti", 47.867),
    (23, "V", 50.942),
    (24, "Cr", 51.996),
    (25, "Mn", 54.938),
    (26, "Fe", 55.845),
    (27, "Co", 58.933),
    (28, "Ni", 58.693),
    (29, "Cu", 63.546),
    (30, "Zn", 65.38),
    (31, "Ga", 69.723),
    (32, "Ge", 72.630),
    (33, "As", 74.922),
    (34, "Se", 78.971),
    (35, "Br", 79.904),
    (36, "Kr", 83.798),
    (37, "Rb", 85.468),
    (38, "Sr", 87.62),
    (39, "Y", 88.906),
    (40, "Zr", 91.224),
    (41, "Nb", 92.906),
    (42, "Mo", 95.95),
    (44, "Ru", 101.07),
    (45, "Rh", 102.91),
    (46, "Pd", 106.42),
    (47, "Ag", 107.87),
    (48, "Cd", 112.41),
    (49, "In", 114.82),
    (50, "Sn", 118.71),
    (51, "Sb", 121.76),
    (52, "Te", 127.60),
    (53, "I", 126.90),
    (54, "Xe", 131.29),
    (55, "Cs", 132.91),
    (56, "Ba", 137.33),
    (72, "Hf", 178.49),
    (73, "Ta", 180.95),
    (74, "W", 183.84),
    (78, "Pt", 195.08),
    (79, "Au", 196.97),
    (80, "Hg", 200.59),
    (82, "Pb", 207.2),
    (83, "Bi", 208.98),
)

ELEMENT_MASS: dict[str, float] = {sym: m for _, sym, m in _PERIODIC_TABLE}
Z_TO_SYMBOL: dict[int, str] = {z: sym for z, sym, _ in _PERIODIC_TABLE}


def element_mass(symbol: str) -> float:
    return ELEMENT_MASS.get(symbol, 12.011)


def symbol_from_mass(mass: float) -> str:
    if mass <= 0.0:
        return "X"
    best_sym = "X"
    best_diff = 1e30
    for _, sym, m in _PERIODIC_TABLE:
        d = abs(m - mass)
        if d < best_diff:
            best_diff = d
            best_sym = sym
    return best_sym if best_diff < 1.5 else "X"


def cell_from_box_tilt(
    box: np.ndarray | tuple[float, float, float],
    tilt: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Build the canonical ``(3, 3)`` row-vector cell matrix from ``(lx, ly, lz)`` and ``(xy, xz, yz)``.

    Rows are lattice vectors ``a = (lx, 0, 0)``, ``b = (xy, ly, 0)``, ``c = (xz, yz, lz)``
    (LAMMPS upper-triangular convention transposed to ASE/POSCAR row-vector layout).
    """
    b = np.asarray(box, dtype=np.float64).reshape(3)
    t = np.asarray(tilt, dtype=np.float64).reshape(3)
    return np.array(
        [
            [b[0], 0.0, 0.0],
            [t[0], b[1], 0.0],
            [t[1], t[2], b[2]],
        ],
        dtype=np.float64,
    )


def _minimum_image_fn(
    box: np.ndarray, tilt: np.ndarray, pbc: tuple[bool, bool, bool] | np.ndarray
) -> Callable[[np.ndarray], np.ndarray]:
    """Prepare a minimum-image map for Cartesian displacements of shape (..., 3)."""
    periodic = np.asarray(pbc, dtype=bool) & (box > 0.0)
    if not np.any(periodic) or not np.any(np.abs(tilt) > 1e-12):
        lengths = np.where(periodic, box, 0.0)
        divisors = np.where(periodic, box, 1.0)

        def orthogonal(delta: np.ndarray) -> np.ndarray:
            return delta - np.rint(delta / divisors) * lengths

        return orthogonal

    # Project onto only the periodic lattice vectors. Motion perpendicular to
    # their span contributes the same squared distance to every candidate.
    basis = cell_from_box_tilt(box, tilt)[periodic]
    dual = np.linalg.pinv(basis)
    dual_norms = np.linalg.norm(dual, axis=0)

    def triclinic(delta: np.ndarray) -> np.ndarray:
        frac = delta @ dual
        nearest = np.rint(frac)
        wrapped = delta - nearest @ basis
        if not delta.size or len(basis) == 1:
            return wrapped

        # Fractional rounding is only a starting point in a skew lattice.
        # Any shorter image has projected length <= R, hence its coefficient
        # along axis i is bounded by R * ||dual_i||. The starting coefficients
        # are in [-0.5, 0.5], giving finite bounds on integer corrections.
        projected = (frac - nearest) @ basis
        start_sq = np.sum(projected * projected, axis=-1)
        limits = np.floor(0.5 + np.sqrt(np.max(start_sq)) * dual_norms).astype(int)
        if not np.any(limits):
            return wrapped
        best = wrapped.copy()
        best_sq = start_sq
        for offset in product(*(range(-n, n + 1) for n in limits)):
            if not any(offset):
                continue
            shift = np.asarray(offset) @ basis
            trial_sq = start_sq + shift @ shift - 2.0 * (projected @ shift)
            closer = trial_sq < best_sq
            if np.any(closer):
                np.copyto(best, wrapped - shift, where=closer[..., None])
                best_sq = np.minimum(best_sq, trial_sq)
        return best

    return triclinic


def cell_from_lengths_angles(
    a: float,
    b: float,
    c: float,
    alpha_deg: float = 90.0,
    beta_deg: float = 90.0,
    gamma_deg: float = 90.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert crystallographic ``(a, b, c, alpha, beta, gamma)`` into canonical ``(box, tilt)``."""
    ca = 0.0 if abs(alpha_deg - 90.0) <= 1e-9 else math.cos(alpha_deg * DEG_TO_RAD)
    cb = 0.0 if abs(beta_deg - 90.0) <= 1e-9 else math.cos(beta_deg * DEG_TO_RAD)
    cg = 0.0 if abs(gamma_deg - 90.0) <= 1e-9 else math.cos(gamma_deg * DEG_TO_RAD)
    sg = 1.0 if abs(gamma_deg - 90.0) <= 1e-9 else math.sin(gamma_deg * DEG_TO_RAD)
    if a <= 0.0 or b <= 0.0 or c <= 0.0 or sg <= 1e-12:
        raise ValueError("Invalid crystallographic cell parameters")
    lx = float(a)
    xy = float(b * cg)
    ly = float(b * sg)
    xz = float(c * cb)
    yz = float((b * c * ca - xy * xz) / ly)
    lz_sq = c * c - xz * xz - yz * yz
    if lz_sq <= 1e-12:
        raise ValueError("Invalid crystallographic cell angles (non-positive volume)")
    box = np.array([lx, ly, math.sqrt(lz_sq)], dtype=np.float64)
    tilt = np.array(
        [
            0.0 if abs(xy) <= 1e-12 else xy,
            0.0 if abs(xz) <= 1e-12 else xz,
            0.0 if abs(yz) <= 1e-12 else yz,
        ],
        dtype=np.float64,
    )
    return box, tilt


def canonicalize_cell(
    cell: np.ndarray,
    positions: np.ndarray | None = None,
    velocities: np.ndarray | None = None,
    lo: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray,
]:
    """Rotate a general ``(3, 3)`` row-vector cell into the canonical LAMMPS upper-triangular frame.

    When ``cell`` is already in canonical form (``a=(lx,0,0), b=(xy,ly,0), c=(xz,yz,lz)``
    with positive diagonal), returns the identity rotation with zero perturbation.
    Otherwise applies a proper ``SO(3)`` rotation ``R`` to ``cell``, ``positions``, ``velocities``,
    and ``lo`` so all interatomic distances, chirality, and lattice periodicity are preserved.
    """
    lat = np.asarray(cell, dtype=np.float64).reshape(3, 3).copy()
    eye = np.eye(3, dtype=np.float64)
    if (
        lat[0, 0] > 0.0
        and lat[1, 1] > 0.0
        and lat[2, 2] > 0.0
        and abs(lat[0, 1]) <= 1e-12
        and abs(lat[0, 2]) <= 1e-12
        and abs(lat[1, 2]) <= 1e-12
    ):
        box = np.array([lat[0, 0], lat[1, 1], lat[2, 2]], dtype=np.float64)
        tilt = np.array(
            [
                lat[1, 0] if abs(lat[1, 0]) > 1e-12 else 0.0,
                lat[2, 0] if abs(lat[2, 0]) > 1e-12 else 0.0,
                lat[2, 1] if abs(lat[2, 1]) > 1e-12 else 0.0,
            ],
            dtype=np.float64,
        )
        return box, tilt, positions, velocities, lo, eye

    a_vec, b_vec, c_vec = lat[0].copy(), lat[1].copy(), lat[2].copy()
    det = float(np.dot(np.cross(a_vec, b_vec), c_vec))
    if abs(det) <= 1e-12:
        raise ValueError("Singular (zero-volume) 3x3 simulation cell matrix")
    if det < 0.0:
        c_vec = -c_vec

    na = float(np.linalg.norm(a_vec))
    e1 = a_vec / na
    b_dot_e1 = float(np.dot(b_vec, e1))
    u2 = b_vec - b_dot_e1 * e1
    nu2 = float(np.linalg.norm(u2))
    if nu2 <= 1e-12:
        raise ValueError("Degenerate collinear a and b lattice vectors")
    e2 = u2 / nu2
    e3 = np.cross(e1, e2)
    rot = np.vstack([e1, e2, e3])

    box = np.array([na, nu2, float(np.dot(c_vec, e3))], dtype=np.float64)
    tilt = np.array(
        [
            b_dot_e1 if abs(b_dot_e1) > 1e-12 else 0.0,
            float(np.dot(c_vec, e1)) if abs(float(np.dot(c_vec, e1))) > 1e-12 else 0.0,
            float(np.dot(c_vec, e2)) if abs(float(np.dot(c_vec, e2))) > 1e-12 else 0.0,
        ],
        dtype=np.float64,
    )
    pos_out = (
        np.ascontiguousarray(positions @ rot.T, dtype=np.float64)
        if positions is not None
        else None
    )
    vel_out = (
        np.ascontiguousarray(velocities @ rot.T, dtype=np.float64)
        if velocities is not None
        else None
    )
    lo_out = (
        np.ascontiguousarray(rot @ lo, dtype=np.float64) if lo is not None else None
    )
    return box, tilt, pos_out, vel_out, lo_out, rot


@dataclass
class Topology:
    """Classical / hybrid molecular topology and nonbonded force-field parameters.

    Energy conventions (in internal `metal` units: eV, Angstrom, radian, elementary charge e):
      - Harmonic bonds:      ``E = 0.5 * k * (r - r0)^2``
      - Harmonic angles:     ``E = 0.5 * k * (theta - theta0)^2``
      - Periodic dihedrals:  ``E = k * (1 + cos(n * phi - phase))``
      - Nonbonded pairs:     shifted-force LJ 12-6 + Wolf/Fennell DSF Coulomb
    """

    bond_atoms: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.int32)
    )
    bond_params: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.float64)
    )
    angle_atoms: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.int32)
    )
    angle_params: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.float64)
    )
    dihedral_atoms: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 4), dtype=np.int32)
    )
    dihedral_params: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.float64)
    )

    enable_nonbonded: bool = False
    nb_rcut_ang: float = 10.0
    coul_alpha: float = 0.20
    comb_rule: int = COMB_RULE_LORENTZ_BERTHELOT
    coul_method: str | int = "dsf"
    pme_grid_spacing: float = 1.0
    disp_lrc: bool = False
    charges: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    sigma: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    epsilon: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    excl_pairs: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.int32)
    )
    pairs14_atoms: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.int32)
    )
    pairs14_scales: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.float64)
    )

    # Optional NBFix pair-specific LJ override tables
    atom_lj_types: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int32)
    )
    lj_sigma_table: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.float64)
    )
    lj_epsilon_table: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0), dtype=np.float64)
    )

    # Optional massless virtual sites (VSITE_COLINEAR=1, VSITE_BISECTOR=2, VSITE_LINEAR3=3)
    vsite_types: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    vsite_atoms: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 4), dtype=np.int32)
    )
    vsite_params: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.float64)
    )

    # Nonbonded LJ functional form ("12-6" / LJ_12_6=0, or Class-II "9-6" / LJ_9_6=1)
    lj_form: str | int = LJ_12_6

    # CHARMM36m Urey-Bradley 1-3 bonds, Harmonic Impropers, and 2D Backbone CMAP tables
    ub_atoms: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.int32)
    )
    ub_params: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.float64)
    )
    improper_atoms: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 4), dtype=np.int32)
    )
    improper_params: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.float64)
    )
    cmap_atoms: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 9), dtype=np.int32)
    )
    cmap_tables: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 0, 0), dtype=np.float64)
    )

    # Class-II (COMPASS / PCFF) anharmonic quartic bonds & bond-angle cross terms
    qbond_atoms: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.int32)
    )
    qbond_params: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 4), dtype=np.float64)
    )
    ba_atoms: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.int32)
    )
    ba_params: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 5), dtype=np.float64)
    )

    # Holonomic rigid constraints: analytical water SETTLE & coupled-cluster covalent RATTLE
    settle_atoms: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.int32)
    )
    settle_params: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.float64)
    )
    constraint_atoms: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.int32)
    )
    constraint_dists: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )

    # Optional SPFP mixed-precision short-range nonbonded evaluation (False = pure FP64 default)
    mixed_precision: bool = False

    def __post_init__(self) -> None:
        self.bond_atoms = np.ascontiguousarray(self.bond_atoms, dtype=np.int32).reshape(
            -1, 2
        )
        self.bond_params = np.ascontiguousarray(
            self.bond_params, dtype=np.float64
        ).reshape(-1, 2)
        self.angle_atoms = np.ascontiguousarray(
            self.angle_atoms, dtype=np.int32
        ).reshape(-1, 3)
        self.angle_params = np.ascontiguousarray(
            self.angle_params, dtype=np.float64
        ).reshape(-1, 2)
        self.dihedral_atoms = np.ascontiguousarray(
            self.dihedral_atoms, dtype=np.int32
        ).reshape(-1, 4)
        self.dihedral_params = np.ascontiguousarray(
            self.dihedral_params, dtype=np.float64
        ).reshape(-1, 3)
        self.charges = np.ascontiguousarray(self.charges, dtype=np.float64).reshape(-1)
        self.sigma = np.ascontiguousarray(self.sigma, dtype=np.float64).reshape(-1)
        self.epsilon = np.ascontiguousarray(self.epsilon, dtype=np.float64).reshape(-1)
        self.excl_pairs = np.ascontiguousarray(self.excl_pairs, dtype=np.int32).reshape(
            -1, 2
        )
        self.pairs14_atoms = np.ascontiguousarray(
            self.pairs14_atoms, dtype=np.int32
        ).reshape(-1, 2)
        self.pairs14_scales = np.ascontiguousarray(
            self.pairs14_scales, dtype=np.float64
        ).reshape(-1, 2)
        self.atom_lj_types = np.ascontiguousarray(
            self.atom_lj_types, dtype=np.int32
        ).reshape(-1)
        if self.lj_sigma_table.size > 0:
            nt = round(math.sqrt(self.lj_sigma_table.size))
            self.lj_sigma_table = np.ascontiguousarray(
                self.lj_sigma_table, dtype=np.float64
            ).reshape(nt, nt)
            self.lj_epsilon_table = np.ascontiguousarray(
                self.lj_epsilon_table, dtype=np.float64
            ).reshape(nt, nt)
        else:
            self.lj_sigma_table = np.zeros((0, 0), dtype=np.float64)
            self.lj_epsilon_table = np.zeros((0, 0), dtype=np.float64)
        self.vsite_types = np.ascontiguousarray(
            self.vsite_types, dtype=np.int32
        ).reshape(-1)
        self.vsite_atoms = np.ascontiguousarray(
            self.vsite_atoms, dtype=np.int32
        ).reshape(-1, 4)
        self.vsite_params = np.ascontiguousarray(
            self.vsite_params, dtype=np.float64
        ).reshape(-1, 2)
        self.ub_atoms = np.ascontiguousarray(self.ub_atoms, dtype=np.int32).reshape(
            -1, 2
        )
        self.ub_params = np.ascontiguousarray(self.ub_params, dtype=np.float64).reshape(
            -1, 2
        )
        self.improper_atoms = np.ascontiguousarray(
            self.improper_atoms, dtype=np.int32
        ).reshape(-1, 4)
        self.improper_params = np.ascontiguousarray(
            self.improper_params, dtype=np.float64
        ).reshape(-1, 2)
        self.cmap_atoms = np.ascontiguousarray(self.cmap_atoms, dtype=np.int32).reshape(
            -1, 9
        )
        if self.cmap_tables.size > 0:
            ct = np.ascontiguousarray(self.cmap_tables, dtype=np.float64)
            if ct.ndim == 2:
                ct = ct[None, :, :]
            if ct.ndim != 3 or ct.shape[1] != ct.shape[2]:
                raise ValueError(
                    f"cmap_tables must have shape (N_maps, M, M); got {ct.shape}"
                )
            self.cmap_tables = ct
        else:
            self.cmap_tables = np.zeros((0, 0, 0), dtype=np.float64)
        self.qbond_atoms = np.ascontiguousarray(
            self.qbond_atoms, dtype=np.int32
        ).reshape(-1, 2)
        self.qbond_params = np.ascontiguousarray(
            self.qbond_params, dtype=np.float64
        ).reshape(-1, 4)
        self.ba_atoms = np.ascontiguousarray(self.ba_atoms, dtype=np.int32).reshape(
            -1, 3
        )
        self.ba_params = np.ascontiguousarray(self.ba_params, dtype=np.float64).reshape(
            -1, 5
        )
        self.settle_atoms = np.ascontiguousarray(
            self.settle_atoms, dtype=np.int32
        ).reshape(-1, 3)
        self.settle_params = np.ascontiguousarray(
            self.settle_params, dtype=np.float64
        ).reshape(-1, 2)
        self.constraint_atoms = np.ascontiguousarray(
            self.constraint_atoms, dtype=np.int32
        ).reshape(-1, 2)
        self.constraint_dists = np.ascontiguousarray(
            self.constraint_dists, dtype=np.float64
        ).reshape(-1)

    def copy(self) -> Topology:
        return Topology(
            bond_atoms=self.bond_atoms.copy(),
            bond_params=self.bond_params.copy(),
            angle_atoms=self.angle_atoms.copy(),
            angle_params=self.angle_params.copy(),
            dihedral_atoms=self.dihedral_atoms.copy(),
            dihedral_params=self.dihedral_params.copy(),
            enable_nonbonded=self.enable_nonbonded,
            nb_rcut_ang=self.nb_rcut_ang,
            coul_alpha=self.coul_alpha,
            comb_rule=self.comb_rule,
            coul_method=self.coul_method,
            pme_grid_spacing=self.pme_grid_spacing,
            disp_lrc=self.disp_lrc,
            charges=self.charges.copy(),
            sigma=self.sigma.copy(),
            epsilon=self.epsilon.copy(),
            excl_pairs=self.excl_pairs.copy(),
            pairs14_atoms=self.pairs14_atoms.copy(),
            pairs14_scales=self.pairs14_scales.copy(),
            atom_lj_types=self.atom_lj_types.copy(),
            lj_sigma_table=self.lj_sigma_table.copy(),
            lj_epsilon_table=self.lj_epsilon_table.copy(),
            vsite_types=self.vsite_types.copy(),
            vsite_atoms=self.vsite_atoms.copy(),
            vsite_params=self.vsite_params.copy(),
            lj_form=self.lj_form,
            ub_atoms=self.ub_atoms.copy(),
            ub_params=self.ub_params.copy(),
            improper_atoms=self.improper_atoms.copy(),
            improper_params=self.improper_params.copy(),
            cmap_atoms=self.cmap_atoms.copy(),
            cmap_tables=self.cmap_tables.copy(),
            qbond_atoms=self.qbond_atoms.copy(),
            qbond_params=self.qbond_params.copy(),
            ba_atoms=self.ba_atoms.copy(),
            ba_params=self.ba_params.copy(),
            settle_atoms=self.settle_atoms.copy(),
            settle_params=self.settle_params.copy(),
            constraint_atoms=self.constraint_atoms.copy(),
            constraint_dists=self.constraint_dists.copy(),
            mixed_precision=bool(self.mixed_precision),
        )

    @property
    def lj_form_code(self) -> int:
        if isinstance(self.lj_form, int):
            return int(self.lj_form)
        low = str(self.lj_form).strip().lower()
        return LJ_9_6 if low in ("9-6", "9_6", "lj96", "class2") else LJ_12_6

    @property
    def coul_method_code(self) -> int:
        if isinstance(self.coul_method, int):
            return int(self.coul_method)
        low = str(self.coul_method).strip().lower()
        return COUL_PME if low in ("pme", "ewald") else COUL_DSF

    @property
    def n_lj_types(self) -> int:
        return int(self.lj_sigma_table.shape[0])

    @property
    def n_vsites(self) -> int:
        return int(self.vsite_types.shape[0])

    @property
    def n_bonds(self) -> int:
        return int(self.bond_atoms.shape[0])

    @property
    def n_angles(self) -> int:
        return int(self.angle_atoms.shape[0])

    @property
    def n_dihedrals(self) -> int:
        return int(self.dihedral_atoms.shape[0])

    @property
    def n_exclusions(self) -> int:
        return int(self.excl_pairs.shape[0])

    @property
    def n_pairs14(self) -> int:
        return int(self.pairs14_atoms.shape[0])

    @property
    def n_urey_bradley(self) -> int:
        return int(self.ub_atoms.shape[0])

    @property
    def n_impropers(self) -> int:
        return int(self.improper_atoms.shape[0])

    @property
    def n_cmaps(self) -> int:
        return int(self.cmap_atoms.shape[0])

    @property
    def n_cmap_tables(self) -> int:
        return int(self.cmap_tables.shape[0])

    @property
    def cmap_grid_dim(self) -> int:
        return int(self.cmap_tables.shape[1]) if self.cmap_tables.size > 0 else 0

    @property
    def n_quartic_bonds(self) -> int:
        return int(self.qbond_atoms.shape[0])

    @property
    def n_bond_angle_cross(self) -> int:
        return int(self.ba_atoms.shape[0])

    @property
    def n_settle(self) -> int:
        return int(self.settle_atoms.shape[0])

    def _validate_spatial_dd(self, *, is_slab_dd: bool = False) -> None:
        """Reject topology terms that spatial DD engines would silently drop."""
        if self.n_constraints > 0 or self.n_settle > 0:
            raise ValueError(
                "Spatial domain decomposition does not support holonomic bond constraints "
                "(SHAKE/RATTLE) or SETTLE rigid water; use the single-system Simulation engine."
            )
        if self.n_vsites > 0:
            raise ValueError(
                "Spatial domain decomposition does not support virtual sites; "
                "use the single-system Simulation engine."
            )
        if (
            self.n_dihedrals > 0
            or self.n_urey_bradley > 0
            or self.n_impropers > 0
            or self.n_cmaps > 0
            or self.n_quartic_bonds > 0
            or self.n_bond_angle_cross > 0
            or self.lj_form_code != 0
        ):
            raise ValueError(
                "Spatial domain decomposition does not support dihedrals, CHARMM "
                "(Urey-Bradley/improper/CMAP), or Class-II topology terms; "
                "use the single-system Simulation engine."
            )
        if is_slab_dd and (self.n_angles > 0 or self.n_pairs14 > 0):
            raise ValueError(
                "Slab domain decomposition does not support angle or 1-4 pair terms; "
                "use the single-system Simulation or DistributedSimulation engine."
            )

    @property
    def n_constraints(self) -> int:
        return int(self.constraint_dists.shape[0])


class System:
    """Atomic / molecular simulation system in an orthorhombic or general triclinic cell.

    Internally stores the canonical LAMMPS upper-triangular cell parameters:
      - ``box``: ``(lx, ly, lz)`` positive diagonal lengths in Angstrom
      - ``tilt``: ``(xy, xz, yz)`` tilt factors in Angstrom (all zero for orthorhombic)
      - ``cell``: ``(3, 3)`` row-vector lattice matrix ``[[lx, 0, 0], [xy, ly, 0], [xz, yz, lz]]``

    Accepts ``box`` as a 3-tuple ``(lx, ly, lz)``, a 6-tuple ``(lx, ly, lz, xy, xz, yz)``,
    or a general ``(3, 3)`` lattice matrix, or an explicit ``cell=(3, 3)`` argument. Arbitrary
    3x3 cells are automatically rotated via a proper ``SO(3)`` rotation into the canonical
    LAMMPS frame (rotating positions, velocities, and origin consistently).
    """

    def __init__(
        self,
        symbols: list[str],
        positions: np.ndarray,
        box: np.ndarray | tuple[float, ...] | list[float] | None = None,
        lo: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
        pbc: tuple[bool, bool, bool] = (True, True, True),
        masses: np.ndarray | None = None,
        velocities: np.ndarray | None = None,
        atom_ids: np.ndarray | None = None,
        topology: Topology | None = None,
        info: dict[str, Any] | None = None,
        *,
        tilt: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
        cell: np.ndarray | list[list[float]] | None = None,
    ) -> None:
        self.symbols = [str(s) for s in symbols]
        n = len(self.symbols)
        self.positions = np.ascontiguousarray(positions, dtype=np.float64).reshape(n, 3)
        self.lo = np.ascontiguousarray(lo, dtype=np.float64).reshape(3)
        self.pbc = (bool(pbc[0]), bool(pbc[1]), bool(pbc[2]))
        if masses is None:
            self.masses: np.ndarray | None = np.array(
                [element_mass(s) for s in self.symbols], dtype=np.float64
            )
        else:
            self.masses = np.ascontiguousarray(masses, dtype=np.float64).reshape(n)
        self.velocities: np.ndarray | None = (
            np.ascontiguousarray(velocities, dtype=np.float64).reshape(n, 3)
            if velocities is not None
            else None
        )
        if atom_ids is None:
            self.atom_ids: np.ndarray | None = np.arange(1, n + 1, dtype=np.int32)
        else:
            self.atom_ids = np.ascontiguousarray(atom_ids, dtype=np.int32).reshape(n)
        self.topology = topology
        self.info: dict[str, Any] = dict(info) if info is not None else {}

        if cell is not None:
            c_box, c_tilt, pos_r, vel_r, lo_r, _ = canonicalize_cell(
                np.asarray(cell, dtype=np.float64),
                self.positions,
                self.velocities,
                self.lo,
            )
            self.box = c_box
            self.tilt = c_tilt
            if pos_r is not None:
                self.positions = pos_r
            if vel_r is not None:
                self.velocities = vel_r
            if lo_r is not None:
                self.lo = lo_r
        elif box is not None:
            box_arr = np.asarray(box, dtype=np.float64)
            if box_arr.shape == (3, 3):
                c_box, c_tilt, pos_r, vel_r, lo_r, _ = canonicalize_cell(
                    box_arr, self.positions, self.velocities, self.lo
                )
                self.box = c_box
                self.tilt = c_tilt
                if pos_r is not None:
                    self.positions = pos_r
                if vel_r is not None:
                    self.velocities = vel_r
                if lo_r is not None:
                    self.lo = lo_r
            elif box_arr.size == 6:
                flat = box_arr.reshape(6)
                self.box = np.ascontiguousarray(flat[:3], dtype=np.float64)
                self.tilt = np.ascontiguousarray(flat[3:6], dtype=np.float64)
            else:
                self.box = np.ascontiguousarray(box_arr, dtype=np.float64).reshape(3)
                self.tilt = np.ascontiguousarray(tilt, dtype=np.float64).reshape(3)
        else:
            raise ValueError("System requires either `box` or `cell`")

        if np.any(self.box <= 0.0):
            raise ValueError(
                f"System box diagonal lengths must be positive; got {self.box.tolist()}"
            )

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    @property
    def is_triclinic(self) -> bool:
        return bool(np.any(np.abs(self.tilt) > 1e-12))

    @property
    def cell(self) -> np.ndarray:
        """Return ``(3, 3)`` row-vector cell matrix ``[[lx, 0, 0], [xy, ly, 0], [xz, yz, lz]]``."""
        return cell_from_box_tilt(self.box, self.tilt)

    @cell.setter
    def cell(self, value: np.ndarray | list[list[float]]) -> None:
        c_box, c_tilt, pos_r, vel_r, lo_r, _ = canonicalize_cell(
            np.asarray(value, dtype=np.float64),
            self.positions,
            self.velocities,
            self.lo,
        )
        self.box = c_box
        self.tilt = c_tilt
        if pos_r is not None:
            self.positions = pos_r
        if vel_r is not None:
            self.velocities = vel_r
        if lo_r is not None:
            self.lo = lo_r

    @property
    def volume(self) -> float:
        return float(self.box[0] * self.box[1] * self.box[2])

    def species_encoding(self) -> tuple[list[str], np.ndarray]:
        """Return ordered unique species names and 0-based per-atom species indices."""
        names: list[str] = []
        idx_map: dict[str, int] = {}
        encoded = np.empty(self.n_atoms, dtype=np.int32)
        for i, sym in enumerate(self.symbols):
            sp = idx_map.get(sym)
            if sp is None:
                sp = len(names)
                idx_map[sym] = sp
                names.append(sym)
            encoded[i] = sp
        return names, encoded

    def copy(self) -> System:
        return System(
            symbols=list(self.symbols),
            positions=self.positions.copy(),
            box=self.box.copy(),
            tilt=self.tilt.copy(),
            lo=self.lo.copy(),
            pbc=self.pbc,
            masses=self.masses.copy() if self.masses is not None else None,
            velocities=self.velocities.copy() if self.velocities is not None else None,
            atom_ids=self.atom_ids.copy() if self.atom_ids is not None else None,
            topology=self.topology.copy() if self.topology is not None else None,
            info=dict(self.info),
        )

    def apply_constraints(self, mode: str = "h-bonds") -> System:
        """Convert flexible water springs to `SETTLE` and `X-H` / all bonds to `RATTLE`.

        Args:
            mode: One of ``"none"``, ``"water"`` (rigid 3-point/4-point water via analytical
                ``SETTLE``), ``"h-bonds"`` (``SETTLE`` water + ``RATTLE`` on all ``X-H`` bonds,
                enabling ``dt = 2.0 fs``), or ``"all-bonds"`` (``SETTLE`` water + ``RATTLE``
                on all covalent harmonic bonds).
        """
        m = mode.strip().lower()
        if m in ("", "none", "false") or self.topology is None:
            return self
        do_water = m in (
            "water",
            "settle",
            "h-bonds",
            "hbonds",
            "all-bonds",
            "allbonds",
        )
        do_hbonds = m in ("h-bonds", "hbonds", "all-bonds", "allbonds")
        do_all = m in ("all-bonds", "allbonds")
        if not (do_water or do_hbonds or do_all):
            raise ValueError(
                f"Unknown constraint mode {mode!r} (expected 'none', 'water', 'h-bonds', or 'all-bonds')"
            )

        tp = self.topology
        masses = self.masses if self.masses is not None else np.ones(self.n_atoms)

        def is_h(idx: int) -> bool:
            return self.symbols[idx] in ("H", "D") or (0.5 <= float(masses[idx]) <= 3.5)

        def is_o(idx: int) -> bool:
            return self.symbols[idx] == "O" or (14.5 <= float(masses[idx]) <= 18.5)

        adj: list[list[tuple[int, float]]] = [[] for _ in range(self.n_atoms)]
        for b in range(tp.n_bonds):
            i, j = int(tp.bond_atoms[b, 0]), int(tp.bond_atoms[b, 1])
            r0 = float(tp.bond_params[b, 1])
            adj[i].append((j, r0))
            adj[j].append((i, r0))

        in_settle = np.zeros(self.n_atoms, dtype=bool)
        if tp.n_settle > 0:
            in_settle[tp.settle_atoms.ravel()] = True

        settle_at = tp.settle_atoms.tolist()
        settle_pr = tp.settle_params.tolist()
        excl_set: set[tuple[int, int]] = {
            (min(int(u), int(v)), max(int(u), int(v))) for u, v in tp.excl_pairs
        }

        if do_water:
            angle_th0: dict[tuple[int, int, int], float] = {}
            for a in range(tp.n_angles):
                i, j, k = (
                    int(tp.angle_atoms[a, 0]),
                    int(tp.angle_atoms[a, 1]),
                    int(tp.angle_atoms[a, 2]),
                )
                angle_th0[(min(i, k), j, max(i, k))] = float(tp.angle_params[a, 1])

            for o in range(self.n_atoms):
                if in_settle[o] or not is_o(o) or len(adj[o]) != 2:
                    continue
                (h1, roh1), (h2, roh2) = adj[o][0], adj[o][1]
                if (
                    h1 == h2
                    or in_settle[h1]
                    or in_settle[h2]
                    or not (is_h(h1) and is_h(h2))
                ):
                    continue
                if abs(roh1 - roh2) > 1e-3:
                    continue
                ok = True
                r_hh_bond = -1.0
                for nb1, r1 in adj[h1]:
                    if nb1 == h2:
                        r_hh_bond = r1
                    elif nb1 != o:
                        ok = False
                for nb2, _ in adj[h2]:
                    if nb2 not in (o, h1):
                        ok = False
                if not ok:
                    continue
                if h1 > h2:
                    h1, h2 = h2, h1
                r_oh = 0.5 * (roh1 + roh2)
                r_hh = r_hh_bond
                if r_hh <= 0.0:
                    th0 = angle_th0.get((h1, o, h2), -1.0)
                    if th0 <= 0.0:
                        continue
                    r_hh = 2.0 * r_oh * math.sin(0.5 * th0)
                settle_at.append([o, h1, h2])
                settle_pr.append([r_oh, r_hh])
                in_settle[o] = in_settle[h1] = in_settle[h2] = True
                excl_set.add((min(o, h1), max(o, h1)))
                excl_set.add((min(o, h2), max(o, h2)))
                excl_set.add((min(h1, h2), max(h1, h2)))

        cons_at = tp.constraint_atoms.tolist()
        cons_d = tp.constraint_dists.tolist()
        new_b_at: list[list[int]] = []
        new_b_pr: list[list[float]] = []
        for b in range(tp.n_bonds):
            i, j = int(tp.bond_atoms[b, 0]), int(tp.bond_atoms[b, 1])
            kb, r0 = float(tp.bond_params[b, 0]), float(tp.bond_params[b, 1])
            if in_settle[i] and in_settle[j]:
                continue
            if (
                masses[i] > 0.0
                and masses[j] > 0.0
                and (do_all or (do_hbonds and (is_h(i) or is_h(j))))
            ):
                cons_at.append([i, j])
                cons_d.append(r0)
                excl_set.add((min(i, j), max(i, j)))
            else:
                new_b_at.append([i, j])
                new_b_pr.append([kb, r0])

        new_a_at: list[list[int]] = []
        new_a_pr: list[list[float]] = []
        for a in range(tp.n_angles):
            i, j, k = (
                int(tp.angle_atoms[a, 0]),
                int(tp.angle_atoms[a, 1]),
                int(tp.angle_atoms[a, 2]),
            )
            if in_settle[i] and in_settle[j] and in_settle[k]:
                continue
            new_a_at.append([i, j, k])
            new_a_pr.append(
                [float(tp.angle_params[a, 0]), float(tp.angle_params[a, 1])]
            )

        tp.bond_atoms = np.array(new_b_at, dtype=np.int32).reshape(-1, 2)
        tp.bond_params = np.array(new_b_pr, dtype=np.float64).reshape(-1, 2)
        tp.angle_atoms = np.array(new_a_at, dtype=np.int32).reshape(-1, 3)
        tp.angle_params = np.array(new_a_pr, dtype=np.float64).reshape(-1, 2)
        tp.settle_atoms = np.array(settle_at, dtype=np.int32).reshape(-1, 3)
        tp.settle_params = np.array(settle_pr, dtype=np.float64).reshape(-1, 2)
        tp.constraint_atoms = np.array(cons_at, dtype=np.int32).reshape(-1, 2)
        tp.constraint_dists = np.array(cons_d, dtype=np.float64).reshape(-1)
        tp.excl_pairs = (
            np.array(sorted(excl_set), dtype=np.int32).reshape(-1, 2)
            if excl_set
            else np.zeros((0, 2), dtype=np.int32)
        )
        return self

    def with_hmr(
        self,
        *,
        h_mass_amu: float = 3.024,
        min_heavy_mass_amu: float = 2.0,
        skip_water: bool = True,
    ) -> System:
        """Return a copy with Hydrogen Mass Repartitioning (HMR) for 4 fs biomolecular MD.

        Shifts ``h_mass_amu - m_H`` from each solute heavy atom onto its covalently
        bonded hydrogen atoms (from topology bonds and RATTLE constraints), conserving
        total molecular mass while slowing X-H libration/torsion modes to enable stable
        ``dt = 4.0 fs`` integration alongside ``constraints="h-bonds"``.
        """
        out = self.copy()
        if out.topology is None or out.masses is None:
            return out
        tp = out.topology
        masses = out.masses.copy()

        water_atoms = np.zeros(out.n_atoms, dtype=bool)
        if skip_water:
            if tp.n_settle > 0:
                water_atoms[tp.settle_atoms.ravel()] = True
            # Also detect flexible 3-site water O-H2 if SETTLE hasn't been applied yet.
            deg: list[list[int]] = [[] for _ in range(out.n_atoms)]
            for b in range(tp.n_bonds):
                u, v = int(tp.bond_atoms[b, 0]), int(tp.bond_atoms[b, 1])
                deg[u].append(v)
                deg[v].append(u)
            for o in range(out.n_atoms):
                if (out.symbols[o] == "O" or 14.5 <= masses[o] <= 18.5) and len(
                    deg[o]
                ) == 2:
                    h1, h2 = deg[o]
                    if (
                        (out.symbols[h1] in ("H", "D") or masses[h1] <= 3.5)
                        and (out.symbols[h2] in ("H", "D") or masses[h2] <= 3.5)
                        and all(n in (o, h2) for n in deg[h1])
                        and all(n in (o, h1) for n in deg[h2])
                    ):
                        water_atoms[o] = water_atoms[h1] = water_atoms[h2] = True

        orig_masses = masses.copy()

        def _is_h(idx: int) -> bool:
            return (
                out.symbols[idx] in ("H", "D") or 0.5 <= orig_masses[idx] <= 3.5
            ) and not water_atoms[idx]

        pairs: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for arr in (tp.bond_atoms, tp.constraint_atoms):
            for k in range(len(arr)):
                u, v = int(arr[k, 0]), int(arr[k, 1])
                key = (min(u, v), max(u, v))
                if key in seen:
                    continue
                seen.add(key)
                pairs.append((u, v))

        for u, v in pairs:
            if _is_h(u) and not _is_h(v) and not water_atoms[v]:
                heavy, hyd = v, u
            elif _is_h(v) and not _is_h(u) and not water_atoms[u]:
                heavy, hyd = u, v
            else:
                continue
            dm = float(h_mass_amu) - float(masses[hyd])
            if dm > 0.0 and float(masses[heavy]) - dm >= float(min_heavy_mass_amu):
                masses[hyd] += dm
                masses[heavy] -= dm

        out.masses = masses
        return out

    @classmethod
    def from_ase(cls, atoms: Any) -> System:
        """Construct a System from an ASE ``Atoms``-compatible object (no hard ASE import)."""
        cell_mat = np.asarray(atoms.get_cell(), dtype=np.float64).reshape(3, 3)
        pbc_raw = atoms.get_pbc()
        pbc = (bool(pbc_raw[0]), bool(pbc_raw[1]), bool(pbc_raw[2]))
        pos = np.asarray(atoms.get_positions(), dtype=np.float64)
        lo = np.zeros(3, dtype=np.float64)
        vels = atoms.get_velocities()
        # Note: ASE internal velocity unit is sqrt(eV/amu); convert to Angstrom/ps:
        # 1 sqrt(eV/amu) = sqrt(1 / kMvv2e) = 98.22694788464063 A/ps.
        vel_aps = (
            np.asarray(vels, dtype=np.float64) * 98.22694788464063
            if vels is not None
            else None
        )
        if not any(pbc) or abs(float(np.linalg.det(cell_mat))) <= 1e-12:
            lo = pos.min(axis=0) - 25.0
            box = np.maximum(50.0, (pos.max(axis=0) - pos.min(axis=0)) + 50.0)
            return cls(
                symbols=list(atoms.get_chemical_symbols()),
                positions=pos,
                box=box,
                lo=lo,
                pbc=pbc,
                masses=np.asarray(atoms.get_masses(), dtype=np.float64),
                velocities=vel_aps,
            )
        return cls(
            symbols=list(atoms.get_chemical_symbols()),
            positions=pos,
            cell=cell_mat,
            lo=lo,
            pbc=pbc,
            masses=np.asarray(atoms.get_masses(), dtype=np.float64),
            velocities=vel_aps,
        )

    def write_extxyz(self, path: str | Path, *, append: bool = False) -> None:
        """Write system in GPUMD / ASE Extended XYZ format (orthorhombic or triclinic)."""
        mode = "a" if append else "w"
        pbc_str = " ".join("T" if b else "F" for b in self.pbc)
        has_vel = self.velocities is not None
        props = "species:S:1:pos:R:3" + (":vel:R:3" if has_vel else "")
        lat_vals = " ".join(f"{v:.10f}" for v in self.cell.ravel())
        with Path(path).open(mode, encoding="utf-8") as fh:
            fh.write(f"{self.n_atoms}\n")
            fh.write(
                f'Lattice="{lat_vals}" '
                f'Origin="{self.lo[0]:.10f} {self.lo[1]:.10f} {self.lo[2]:.10f}" '
                f'pbc="{pbc_str}" Properties={props}\n'
            )
            for i in range(self.n_atoms):
                x, y, z = self.positions[i]
                if has_vel and self.velocities is not None:
                    vx, vy, vz = self.velocities[i]
                    fh.write(
                        f"{self.symbols[i]} {x:.10f} {y:.10f} {z:.10f} "
                        f"{vx:.10f} {vy:.10f} {vz:.10f}\n"
                    )
                else:
                    fh.write(f"{self.symbols[i]} {x:.10f} {y:.10f} {z:.10f}\n")

    def write_poscar(self, path: str | Path, *, direct: bool = False) -> None:
        """Write system in VASP5 POSCAR format preserving full 3x3 triclinic cell."""
        sp_names, sp_idx = self.species_encoding()
        order: list[int] = []
        counts: list[int] = []
        for s_i in range(len(sp_names)):
            idxs = np.where(sp_idx == s_i)[0].tolist()
            order.extend(idxs)
            counts.append(len(idxs))
        cell_mat = self.cell
        with Path(path).open("w", encoding="utf-8") as fh:
            fh.write("Generated by GenerativeMD\n")
            fh.write("1.0\n")
            fh.writelines(
                f"  {cell_mat[r, 0]:.10f}  {cell_mat[r, 1]:.10f}  {cell_mat[r, 2]:.10f}\n"
                for r in range(3)
            )
            fh.write(" ".join(sp_names) + "\n")
            fh.write(" ".join(str(c) for c in counts) + "\n")
            if direct:
                fh.write("Direct\n")
                inv_cell = np.linalg.inv(cell_mat)
                frac = (self.positions - self.lo[None, :]) @ inv_cell
                fh.writelines(
                    f"  {frac[idx, 0]:.10f}  {frac[idx, 1]:.10f}  {frac[idx, 2]:.10f}\n"
                    for idx in order
                )
            else:
                fh.write("Cartesian\n")
                for idx in order:
                    x, y, z = self.positions[idx] - self.lo
                    fh.write(f"  {x:.10f}  {y:.10f}  {z:.10f}\n")

    def write_gro(self, path: str | Path) -> None:
        """Write system in GROMACS ``.gro`` format (9-component box line for triclinic cells)."""
        with Path(path).open("w", encoding="utf-8") as fh:
            fh.write("Generated by GenerativeMD\n")
            fh.write(f"{self.n_atoms:5d}\n")
            for i in range(self.n_atoms):
                sym = self.symbols[i]
                x, y, z = (self.positions[i] - self.lo) * 0.1  # Angstrom -> nm
                if self.velocities is not None:
                    vx, vy, vz = self.velocities[i] * 0.1  # A/ps -> nm/ps
                    fh.write(
                        f"{1:5d}{'MOL':<5s}{sym:>5s}{(i + 1) % 100000:5d}"
                        f"{x:8.3f}{y:8.3f}{z:8.3f}{vx:8.4f}{vy:8.4f}{vz:8.4f}\n"
                    )
                else:
                    fh.write(
                        f"{1:5d}{'MOL':<5s}{sym:>5s}{(i + 1) % 100000:5d}"
                        f"{x:8.3f}{y:8.3f}{z:8.3f}\n"
                    )
            if self.is_triclinic:
                # GROMACS order: v1x v2y v3z v1y v1z v2x v2z v3x v3y (nm)
                fh.write(
                    f"  {self.box[0] * 0.1:.10f} {self.box[1] * 0.1:.10f} {self.box[2] * 0.1:.10f}"
                    f" 0.0000000000 0.0000000000 {self.tilt[0] * 0.1:.10f}"
                    f" 0.0000000000 {self.tilt[1] * 0.1:.10f} {self.tilt[2] * 0.1:.10f}\n"
                )
            else:
                fh.write(
                    f"  {self.box[0] * 0.1:.10f} {self.box[1] * 0.1:.10f} {self.box[2] * 0.1:.10f}\n"
                )

    def write_lammps_data(self, path: str | Path) -> None:
        """Write system in LAMMPS ``atomic`` data format (with ``xy xz yz`` line when triclinic)."""
        sp_names, sp_idx = self.species_encoding()
        masses = self.masses if self.masses is not None else np.ones(self.n_atoms)
        with Path(path).open("w", encoding="utf-8") as fh:
            fh.write("Generated by GenerativeMD\n\n")
            fh.write(f"{self.n_atoms} atoms\n")
            fh.write(f"{len(sp_names)} atom types\n\n")
            fh.write(f"{self.lo[0]:.10f} {self.lo[0] + self.box[0]:.10f} xlo xhi\n")
            fh.write(f"{self.lo[1]:.10f} {self.lo[1] + self.box[1]:.10f} ylo yhi\n")
            fh.write(f"{self.lo[2]:.10f} {self.lo[2] + self.box[2]:.10f} zlo zhi\n")
            if self.is_triclinic:
                fh.write(
                    f"{self.tilt[0]:.10f} {self.tilt[1]:.10f} {self.tilt[2]:.10f} xy xz yz\n"
                )
            fh.write("\nMasses\n\n")
            for s_id, s_name in enumerate(sp_names, 1):
                first_match = int(np.where(sp_idx == (s_id - 1))[0][0])
                fh.write(f"{s_id} {masses[first_match]:.6f} # {s_name}\n")
            fh.write("\nAtoms # atomic\n\n")
            ids = (
                self.atom_ids
                if self.atom_ids is not None
                else np.arange(1, self.n_atoms + 1)
            )
            for i in range(self.n_atoms):
                x, y, z = self.positions[i]
                fh.write(
                    f"{int(ids[i])} {int(sp_idx[i]) + 1} {x:.10f} {y:.10f} {z:.10f}\n"
                )
            if self.velocities is not None:
                fh.write("\nVelocities\n\n")
                for i in range(self.n_atoms):
                    vx, vy, vz = self.velocities[i]
                    fh.write(f"{int(ids[i])} {vx:.10f} {vy:.10f} {vz:.10f}\n")


def _build_graph_exclusions(
    atom_begin: int,
    atom_end: int,
    nrexcl: int,
    gen_pairs14: bool,
    fudge_lj: float,
    fudge_qq: float,
    local_bonds: list[tuple[int, int]],
    excl_set: set[tuple[int, int]],
    p14_map: dict[tuple[int, int], tuple[float, float]],
) -> None:
    if nrexcl <= 0 or atom_end <= atom_begin:
        return
    n = atom_end - atom_begin
    adj: list[list[int]] = [[] for _ in range(n)]
    for u_abs, v_abs in local_bonds:
        u = u_abs - atom_begin
        v = v_abs - atom_begin
        if 0 <= u < n and 0 <= v < n and u != v:
            adj[u].append(v)
            adj[v].append(u)
    for src in range(n):
        dist = [-1] * n
        dist[src] = 0
        q = deque([src])
        while q:
            u = q.popleft()
            if dist[u] >= nrexcl:
                continue
            for v in adj[u]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    q.append(v)
                    if src < v:
                        key = (atom_begin + src, atom_begin + v)
                        excl_set.add(key)
                        if gen_pairs14 and dist[v] == 3 and key not in p14_map:
                            p14_map[key] = (fudge_lj, fudge_qq)


def _parse_extxyz_frames(path: Path, max_frames: int | None = None) -> list[System]:
    frames: list[System] = []
    attr_re = re.compile(r'([A-Za-z0-9_]+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s]+))')
    with path.open("r", encoding="utf-8") as fh:
        while True:
            head = fh.readline()
            if not head:
                break
            head_s = head.strip()
            if not head_s:
                continue
            n_atoms = int(head_s)
            comment = fh.readline()
            if not comment:
                raise ValueError(f"Truncated XYZ header in {path}")

            attrs = {
                m.group(1).lower(): (
                    m.group(2)
                    if m.group(2) is not None
                    else (m.group(3) if m.group(3) is not None else m.group(4))
                )
                for m in attr_re.finditer(comment)
            }
            got_box = False
            cell_mat: np.ndarray | None = None
            box = np.array([100.0, 100.0, 100.0], dtype=np.float64)
            lo = np.zeros(3, dtype=np.float64)
            pbc = (True, True, True)

            if "lattice" in attrs:
                vals = [float(x) for x in attrs["lattice"].split()]
                if len(vals) == 9:
                    cell_mat = np.array(vals, dtype=np.float64).reshape(3, 3)
                    got_box = True
            if "origin" in attrs:
                ov = [float(x) for x in attrs["origin"].split()]
                if len(ov) >= 3:
                    lo = np.array(ov[:3], dtype=np.float64)
            if "pbc" in attrs:
                pt = attrs["pbc"].split()
                if len(pt) >= 3:
                    pbc = (
                        pt[0].upper().startswith(("T", "1")),
                        pt[1].upper().startswith(("T", "1")),
                        pt[2].upper().startswith(("T", "1")),
                    )

            col_species, col_pos, col_vel, col_mass = 0, 1, -1, -1
            if "properties" in attrs:
                parts = attrs["properties"].split(":")
                cur = 0
                col_species = -1
                col_pos = -1
                for i in range(0, len(parts) - 2, 3):
                    nm = parts[i].lower()
                    w = int(parts[i + 2])
                    if nm in ("species", "symbol", "type"):
                        col_species = cur
                    elif nm in ("pos", "positions"):
                        col_pos = cur
                    elif nm in ("vel", "velocities", "velo"):
                        col_vel = cur
                    elif nm in ("mass", "masses"):
                        col_mass = cur
                    cur += w
                if col_species < 0 or col_pos < 0:
                    col_species, col_pos = 0, 1

            symbols: list[str] = []
            pos = np.empty((n_atoms, 3), dtype=np.float64)
            masses = np.empty(n_atoms, dtype=np.float64)
            vel = np.zeros((n_atoms, 3), dtype=np.float64) if col_vel >= 0 else None

            for i in range(n_atoms):
                row = fh.readline()
                if not row:
                    raise ValueError(f"Unexpected EOF at atom {i} in {path}")
                toks = row.split()
                sym = toks[col_species]
                symbols.append(sym)
                pos[i, 0] = float(toks[col_pos])
                pos[i, 1] = float(toks[col_pos + 1])
                pos[i, 2] = float(toks[col_pos + 2])
                masses[i] = (
                    float(toks[col_mass])
                    if (0 <= col_mass < len(toks))
                    else element_mass(sym)
                )
                if vel is not None and col_vel + 2 < len(toks):
                    vel[i, 0] = float(toks[col_vel])
                    vel[i, 1] = float(toks[col_vel + 1])
                    vel[i, 2] = float(toks[col_vel + 2])

            if not got_box:
                pbc = (False, False, False)
                lo = pos.min(axis=0) - 25.0
                box = np.maximum(50.0, (pos.max(axis=0) - pos.min(axis=0)) + 50.0)

            info: dict[str, Any] = {}
            if "energy" in attrs:
                info["energy"] = float(attrs["energy"])
            if "step" in attrs:
                info["step"] = int(attrs["step"])
            if "time_fs" in attrs:
                info["time_fs"] = float(attrs["time_fs"])

            frames.append(
                System(
                    symbols=symbols,
                    positions=pos,
                    box=None if cell_mat is not None else box,
                    cell=cell_mat,
                    lo=lo,
                    pbc=pbc,
                    masses=masses,
                    velocities=vel,
                    info=info,
                )
            )
            if max_frames is not None and len(frames) >= max_frames:
                break
    if not frames:
        raise ValueError(f"No frames found in {path}")
    return frames


def read_extxyz(path: str | Path) -> System:
    return _parse_extxyz_frames(Path(path), max_frames=1)[0]


def read_trajectory_extxyz(path: str | Path) -> list[System]:
    return _parse_extxyz_frames(Path(path), max_frames=None)


def read_dcd(
    path: str | Path, *, return_cell: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Read a binary CHARMM/NAMD ``.dcd`` trajectory.

    Returns ``(coords_F_N_3, boxes_F_3)`` by default, or ``(coords_F_N_3, cells_F_3_3)``
    when ``return_cell=True`` (reconstructing triclinic cell matrices from DCD crystal records).
    """
    data = Path(path).read_bytes()
    off = 0

    def read_rec() -> bytes:
        nonlocal off
        (n1,) = struct.unpack_from("<i", data, off)
        off += 4
        payload = data[off : off + n1]
        off += n1
        (n2,) = struct.unpack_from("<i", data, off)
        off += 4
        if n1 != n2:
            raise ValueError(f"Corrupt DCD Fortran record markers ({n1} != {n2})")
        return payload

    hdr = read_rec()
    if hdr[:4] != b"CORD":
        raise ValueError(f"Invalid DCD magic {hdr[:4]!r}")
    icntrl = struct.unpack_from("<20i", hdr, 4)
    has_cell = icntrl[10] != 0
    _ = read_rec()  # title block
    nat_rec = read_rec()
    (n_atoms,) = struct.unpack_from("<i", nat_rec, 0)

    frames_xyz: list[np.ndarray] = []
    frames_box: list[np.ndarray] = []
    while off < len(data):
        if has_cell:
            crec = read_rec()
            c6 = struct.unpack_from("<6d", crec, 0)
            # DCD stores [A, cos(gamma), B, cos(beta), cos(alpha), C]
            a_len, cos_g, b_len, cos_b, cos_a, c_len = c6
            if return_cell:
                alpha = (
                    math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))
                    if abs(cos_a) <= 1.0
                    else cos_a
                )
                beta = (
                    math.degrees(math.acos(max(-1.0, min(1.0, cos_b))))
                    if abs(cos_b) <= 1.0
                    else cos_b
                )
                gamma = (
                    math.degrees(math.acos(max(-1.0, min(1.0, cos_g))))
                    if abs(cos_g) <= 1.0
                    else cos_g
                )
                bx, tl = cell_from_lengths_angles(
                    a_len, b_len, c_len, alpha, beta, gamma
                )
                frames_box.append(cell_from_box_tilt(bx, tl))
            else:
                frames_box.append(np.array([a_len, b_len, c_len], dtype=np.float64))
        else:
            frames_box.append(np.zeros((3, 3) if return_cell else 3, dtype=np.float64))
        x = np.frombuffer(read_rec(), dtype="<f4").astype(np.float64)
        y = np.frombuffer(read_rec(), dtype="<f4").astype(np.float64)
        z = np.frombuffer(read_rec(), dtype="<f4").astype(np.float64)
        if len(x) != n_atoms:
            raise ValueError("DCD atom count mismatch in coordinate frame")
        frames_xyz.append(np.stack([x, y, z], axis=-1))

    return np.stack(frames_xyz, axis=0), np.stack(frames_box, axis=0)


def read_poscar(path: str | Path) -> System:
    lines = [
        ln.strip()
        for ln in Path(path).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if len(lines) < 8:
        raise ValueError(f"Invalid POSCAR: {path}")
    scale = float(lines[1])
    lat = np.array(
        [[float(x) for x in lines[2 + r].split()[:3]] for r in range(3)],
        dtype=np.float64,
    )
    if scale < 0.0:
        vol = abs(float(np.linalg.det(lat)))
        if vol <= 1e-12:
            raise ValueError(f"Singular lattice matrix in POSCAR: {path}")
        scale = (-scale / vol) ** (1.0 / 3.0)
    cell_mat = lat * scale

    syms = lines[5].split()
    if not syms[0][0].isalpha():
        raise ValueError(
            "VASP4 POSCAR without element names line requires VASP5 species line"
        )
    counts = [int(x) for x in lines[6].split()]
    cursor = 7
    if lines[cursor][0] in ("S", "s"):
        cursor += 1
    is_direct = lines[cursor][0] in ("D", "d")
    cursor += 1

    symbols: list[str] = []
    for sym, cnt in zip(syms, counts, strict=True):
        symbols.extend([sym] * cnt)
    n = len(symbols)
    raw = np.array(
        [[float(x) for x in lines[cursor + i].split()[:3]] for i in range(n)],
        dtype=np.float64,
    )
    pos = raw @ cell_mat if is_direct else raw * scale
    return System(symbols=symbols, positions=pos, cell=cell_mat)


def read_pdb(path: str | Path) -> System:
    symbols: list[str] = []
    coords: list[tuple[float, float, float]] = []
    box = np.array([100.0, 100.0, 100.0], dtype=np.float64)
    tilt = np.zeros(3, dtype=np.float64)
    got_box = False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("CRYST1") and len(line) >= 33:
            a = float(line[6:15])
            b = float(line[15:24])
            c = float(line[24:33])
            if len(line) >= 54:
                alpha = float(line[33:40])
                beta = float(line[40:47])
                gamma = float(line[47:54])
                box, tilt = cell_from_lengths_angles(a, b, c, alpha, beta, gamma)
            else:
                box = np.array([a, b, c], dtype=np.float64)
                tilt = np.zeros(3, dtype=np.float64)
            got_box = True
        elif line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            elem = line[76:78].strip() if len(line) >= 78 else ""
            if not elem:
                aname = line[12:16].strip()
                m = re.match(r"^[0-9]*([A-Za-z])([a-z]?)", aname)
                elem = (m.group(1).upper() + m.group(2)) if m else "C"
                if elem not in ELEMENT_MASS:
                    elem = elem[0]
            symbols.append(elem)
            coords.append((x, y, z))
    if not symbols:
        raise ValueError(f"No ATOM/HETATM records found in PDB: {path}")
    pos = np.array(coords, dtype=np.float64)
    pbc = (True, True, True) if got_box else (False, False, False)
    lo = np.zeros(3, dtype=np.float64)
    if not got_box:
        lo = pos.min(axis=0) - 25.0
        box = np.maximum(50.0, (pos.max(axis=0) - pos.min(axis=0)) + 50.0)
    return System(symbols=symbols, positions=pos, box=box, tilt=tilt, lo=lo, pbc=pbc)


def read_lammps_data(
    path: str | Path,
    *,
    elements: list[str] | tuple[str, ...] | None = None,
    lammps_units: str = "metal",
) -> System:
    e_scale = KCAL_MOL_TO_EV if lammps_units == "real" else 1.0
    v_scale = 1000.0 if lammps_units == "real" else 1.0

    raw_lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not raw_lines:
        raise ValueError(f"Empty LAMMPS data file: {path}")

    n_atoms = 0
    n_types = 0
    lo = np.zeros(3, dtype=np.float64)
    hi = np.zeros(3, dtype=np.float64)
    tilt = np.zeros(3, dtype=np.float64)
    type_mass: dict[int, float] = {}
    type_label: dict[int, str] = {}
    pair_coeffs: dict[int, tuple[float, float]] = {}
    bond_coeffs: dict[int, tuple[float, float]] = {}
    angle_coeffs: dict[int, tuple[float, float]] = {}
    dih_coeffs: dict[int, tuple[float, float, float]] = {}

    atoms_raw: list[tuple[int, int, float, float, float, float]] = []
    vels_raw: list[tuple[int, float, float, float]] = []
    bonds_raw: list[tuple[int, int, int]] = []
    angles_raw: list[tuple[int, int, int, int]] = []
    dihs_raw: list[tuple[int, int, int, int, int]] = []

    section = ""
    atom_style = "atomic"
    known_sections = {
        "Masses",
        "Atoms",
        "Velocities",
        "Bonds",
        "Angles",
        "Dihedrals",
        "Impropers",
        "Pair Coeffs",
        "Bond Coeffs",
        "Angle Coeffs",
        "Dihedral Coeffs",
        "Improper Coeffs",
    }

    for raw in raw_lines[1:]:
        hash_idx = raw.find("#")
        comment = raw[hash_idx + 1 :].strip() if hash_idx >= 0 else ""
        trimmed = (raw[:hash_idx] if hash_idx >= 0 else raw).strip()
        if not trimmed:
            continue
        if trimmed in known_sections:
            section = trimmed
            if section == "Atoms" and comment:
                atom_style = comment.split()[0]
            continue

        tok = trimmed.split()
        if not section:
            if len(tok) == 2 and tok[1] == "atoms":
                n_atoms = int(tok[0])
            elif len(tok) == 3 and tok[1] == "atom" and tok[2] == "types":
                n_types = int(tok[0])
            elif len(tok) == 4 and tok[2] == "xlo" and tok[3] == "xhi":
                lo[0], hi[0] = float(tok[0]), float(tok[1])
            elif len(tok) == 4 and tok[2] == "ylo" and tok[3] == "yhi":
                lo[1], hi[1] = float(tok[0]), float(tok[1])
            elif len(tok) == 4 and tok[2] == "zlo" and tok[3] == "zhi":
                lo[2], hi[2] = float(tok[0]), float(tok[1])
            elif len(tok) == 6 and tok[3:] == ["xy", "xz", "yz"]:
                tilt = np.array(
                    [float(tok[0]), float(tok[1]), float(tok[2])], dtype=np.float64
                )
        elif section == "Masses":
            t = int(tok[0])
            type_mass[t] = float(tok[1])
            if comment:
                lbl = comment.split()[0]
                if 1 <= len(lbl) <= 2 and lbl[0].isalpha():
                    type_label[t] = lbl
        elif section == "Pair Coeffs":
            pair_coeffs[int(tok[0])] = (float(tok[1]) * e_scale, float(tok[2]))
        elif section == "Bond Coeffs":
            bond_coeffs[int(tok[0])] = (2.0 * float(tok[1]) * e_scale, float(tok[2]))
        elif section == "Angle Coeffs":
            angle_coeffs[int(tok[0])] = (
                2.0 * float(tok[1]) * e_scale,
                float(tok[2]) * DEG_TO_RAD,
            )
        elif section == "Dihedral Coeffs":
            k_d, a2, a3 = float(tok[1]), float(tok[2]), float(tok[3])
            if a2 in (1.0, -1.0) and 1.0 <= a3 <= 6.0 and float(int(a3)) == a3:
                dih_coeffs[int(tok[0])] = (
                    k_d * e_scale,
                    a3,
                    math.pi if a2 < 0.0 else 0.0,
                )
            else:
                dih_coeffs[int(tok[0])] = (k_d * e_scale, a2, a3 * DEG_TO_RAD)
        elif section == "Atoms":
            if atom_style == "charge":
                atoms_raw.append(
                    (
                        int(tok[0]),
                        int(tok[1]),
                        float(tok[2]),
                        float(tok[3]),
                        float(tok[4]),
                        float(tok[5]),
                    )
                )
            elif atom_style == "full":
                atoms_raw.append(
                    (
                        int(tok[0]),
                        int(tok[2]),
                        float(tok[3]),
                        float(tok[4]),
                        float(tok[5]),
                        float(tok[6]),
                    )
                )
            elif atom_style == "molecular":
                atoms_raw.append(
                    (
                        int(tok[0]),
                        int(tok[2]),
                        0.0,
                        float(tok[3]),
                        float(tok[4]),
                        float(tok[5]),
                    )
                )
            else:
                atoms_raw.append(
                    (
                        int(tok[0]),
                        int(tok[1]),
                        0.0,
                        float(tok[2]),
                        float(tok[3]),
                        float(tok[4]),
                    )
                )
        elif section == "Velocities":
            vels_raw.append((int(tok[0]), float(tok[1]), float(tok[2]), float(tok[3])))
        elif section == "Bonds":
            bonds_raw.append((int(tok[1]), int(tok[2]), int(tok[3])))
        elif section == "Angles":
            angles_raw.append((int(tok[1]), int(tok[2]), int(tok[3]), int(tok[4])))
        elif section == "Dihedrals":
            dihs_raw.append(
                (int(tok[1]), int(tok[2]), int(tok[3]), int(tok[4]), int(tok[5]))
            )

    if len(atoms_raw) != n_atoms or n_atoms <= 0:
        raise ValueError(
            f"Atom count mismatch in {path}: header={n_atoms}, parsed={len(atoms_raw)}"
        )
    if elements is not None and len(elements) != n_types:
        raise ValueError(f"elements count ({len(elements)}) != atom types ({n_types})")

    type_sym: dict[int, str] = {}
    for t in range(1, n_types + 1):
        if elements is not None:
            sym = elements[t - 1]
        elif t in type_label:
            sym = type_label[t]
        else:
            sym = symbol_from_mass(type_mass.get(t, 12.011))
            if sym == "X":
                sym = f"T{t}"
        type_sym[t] = sym

    atoms_raw.sort(key=lambda r: r[0])
    id_to_idx = {r[0]: idx for idx, r in enumerate(atoms_raw)}

    atom_ids = np.array([r[0] for r in atoms_raw], dtype=np.int32)
    symbols = [type_sym[r[1]] for r in atoms_raw]
    masses = np.array(
        [type_mass.get(r[1], element_mass(type_sym[r[1]])) for r in atoms_raw],
        dtype=np.float64,
    )
    charges = np.array([r[2] for r in atoms_raw], dtype=np.float64)
    pos = np.array([[r[3], r[4], r[5]] for r in atoms_raw], dtype=np.float64)

    vel = None
    if len(vels_raw) == n_atoms:
        vels_raw.sort(key=lambda v: v[0])
        vel = (
            np.array([[v[1], v[2], v[3]] for v in vels_raw], dtype=np.float64) * v_scale
        )

    topo = None
    if bonds_raw or angles_raw or dihs_raw or pair_coeffs:
        b_at = [
            [id_to_idx[i], id_to_idx[j]] for bt, i, j in bonds_raw if bt in bond_coeffs
        ]
        b_pr = [list(bond_coeffs[bt]) for bt, _, _ in bonds_raw if bt in bond_coeffs]
        a_at = [
            [id_to_idx[i], id_to_idx[j], id_to_idx[k]]
            for at, i, j, k in angles_raw
            if at in angle_coeffs
        ]
        a_pr = [
            list(angle_coeffs[at]) for at, _, _, _ in angles_raw if at in angle_coeffs
        ]
        d_at = [
            [id_to_idx[i], id_to_idx[j], id_to_idx[k], id_to_idx[l]]
            for dt, i, j, k, l in dihs_raw
            if dt in dih_coeffs
        ]
        d_pr = [list(dih_coeffs[dt]) for dt, _, _, _, _ in dihs_raw if dt in dih_coeffs]

        eps = np.array(
            [pair_coeffs.get(r[1], (0.0, 0.0))[0] for r in atoms_raw], dtype=np.float64
        )
        sig = np.array(
            [pair_coeffs.get(r[1], (0.0, 0.0))[1] for r in atoms_raw], dtype=np.float64
        )
        enable_nb = bool(
            np.any(eps > 0.0) or (np.any(np.abs(charges) > 0.0) and bool(bonds_raw))
        )
        excl_set: set[tuple[int, int]] = set()
        p14_map: dict[tuple[int, int], tuple[float, float]] = {}
        if enable_nb and b_at:
            _build_graph_exclusions(
                0,
                n_atoms,
                3,
                False,
                0.0,
                0.0,
                [(u, v) for u, v in b_at],
                excl_set,
                p14_map,
            )
        if b_at or a_at or d_at or enable_nb:
            topo = Topology(
                bond_atoms=np.array(b_at, dtype=np.int32)
                if b_at
                else np.zeros((0, 2), dtype=np.int32),
                bond_params=np.array(b_pr, dtype=np.float64)
                if b_pr
                else np.zeros((0, 2), dtype=np.float64),
                angle_atoms=np.array(a_at, dtype=np.int32)
                if a_at
                else np.zeros((0, 3), dtype=np.int32),
                angle_params=np.array(a_pr, dtype=np.float64)
                if a_pr
                else np.zeros((0, 2), dtype=np.float64),
                dihedral_atoms=np.array(d_at, dtype=np.int32)
                if d_at
                else np.zeros((0, 4), dtype=np.int32),
                dihedral_params=np.array(d_pr, dtype=np.float64)
                if d_pr
                else np.zeros((0, 3), dtype=np.float64),
                enable_nonbonded=enable_nb,
                charges=charges,
                sigma=sig,
                epsilon=eps,
                excl_pairs=np.array(sorted(excl_set), dtype=np.int32)
                if excl_set
                else np.zeros((0, 2), dtype=np.int32),
            )

    return System(
        symbols=symbols,
        positions=pos,
        box=hi - lo,
        tilt=tilt,
        lo=lo,
        masses=masses,
        velocities=vel,
        atom_ids=atom_ids,
        topology=topo,
    )


def read_gromacs(gro_path: str | Path, top_path: str | Path | None = None) -> System:
    lines = Path(gro_path).read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError(f"Invalid GROMACS .gro file: {gro_path}")
    n_atoms = int(lines[1].strip())
    symbols: list[str] = []
    pos = np.empty((n_atoms, 3), dtype=np.float64)
    vel = np.zeros((n_atoms, 3), dtype=np.float64)
    has_vel = False

    for i in range(n_atoms):
        ln = lines[2 + i]
        aname = ln[10:15].strip()
        m = re.match(r"^([A-Za-z])([a-z]?)", aname)
        sym = (m.group(1).upper() + m.group(2)) if m else "C"
        if sym not in ELEMENT_MASS:
            sym = sym[0]
        symbols.append(sym)
        pos[i, 0] = float(ln[20:28]) * 10.0
        pos[i, 1] = float(ln[28:36]) * 10.0
        pos[i, 2] = float(ln[36:44]) * 10.0
        if len(ln) >= 68:
            vt = ln[44:].split()
            if len(vt) >= 3:
                vel[i] = [float(vt[0]) * 10.0, float(vt[1]) * 10.0, float(vt[2]) * 10.0]
                has_vel = True

    bv = [float(x) for x in lines[2 + n_atoms].split()]
    cell_gro: np.ndarray | None = None
    if len(bv) >= 9:
        # GROMACS .gro box order: v1x v2y v3z v1y v1z v2x v2z v3x v3y (nm -> Angstrom)
        cell_gro = (
            np.array(
                [
                    [bv[0], bv[3], bv[4]],
                    [bv[5], bv[1], bv[6]],
                    [bv[7], bv[8], bv[2]],
                ],
                dtype=np.float64,
            )
            * 10.0
        )
    box = np.array([bv[0] * 10.0, bv[1] * 10.0, bv[2] * 10.0], dtype=np.float64)
    masses = np.array([element_mass(s) for s in symbols], dtype=np.float64)

    if top_path is None:
        return System(
            symbols=symbols,
            positions=pos,
            box=None if cell_gro is not None else box,
            cell=cell_gro,
            masses=masses,
            velocities=vel if has_vel else None,
        )

    comb_rule_gmx = 2
    gen_pairs = True
    fudge_lj = 0.5
    fudge_qq = 0.8333333333333334
    atypes: dict[str, tuple[float, float, float]] = {}
    moltypes: dict[str, dict[str, Any]] = {}
    mol_instances: list[tuple[str, int]] = []
    sec = ""
    cur_mol: dict[str, Any] | None = None

    for raw in Path(top_path).read_text(encoding="utf-8").splitlines():
        clean = re.split(r"[;#]", raw, maxsplit=1)[0].strip()
        if not clean:
            continue
        if clean.startswith("[") and clean.endswith("]"):
            sec = clean[1:-1].strip().lower()
            continue
        tok = clean.split()
        if sec == "defaults" and len(tok) >= 2:
            comb_rule_gmx = int(tok[1])
            if len(tok) >= 3:
                gen_pairs = tok[2].lower() == "yes"
            if len(tok) >= 5:
                fudge_lj, fudge_qq = float(tok[3]), float(tok[4])
        elif sec == "atomtypes" and len(tok) >= 6:
            eps_kj = float(tok[-1])
            sig_nm = float(tok[-2])
            mass_a = float(tok[-5])
            if comb_rule_gmx == 1:
                c6, c12 = sig_nm, eps_kj
                sig_a = (
                    ((c12 / c6) ** (1.0 / 6.0)) * 10.0 if (c6 > 0 and c12 > 0) else 0.0
                )
                eps_ev = (
                    (c6 * c6 / (4.0 * c12)) * KJ_MOL_TO_EV
                    if (c6 > 0 and c12 > 0)
                    else 0.0
                )
            else:
                sig_a = sig_nm * 10.0
                eps_ev = eps_kj * KJ_MOL_TO_EV
            atypes[tok[0]] = (mass_a, sig_a, eps_ev)
        elif sec == "moleculetype" and len(tok) >= 2:
            cur_mol = {
                "nrexcl": int(tok[1]),
                "atoms": [],
                "bonds": [],
                "ub_bonds": [],
                "angles": [],
                "dihs": [],
                "impropers": [],
                "settles": [],
                "pairs": [],
                "excl": [],
            }
            moltypes[tok[0]] = cur_mol
        elif sec == "atoms" and cur_mol is not None and len(tok) >= 7:
            m_val = float(tok[7]) if len(tok) >= 8 else -1.0
            cur_mol["atoms"].append((tok[1], float(tok[6]), m_val))
        elif sec == "bonds" and cur_mol is not None and len(tok) >= 5:
            b0_nm, kb_kj = float(tok[3]), float(tok[4])
            cur_mol["bonds"].append(
                (
                    int(tok[0]) - 1,
                    int(tok[1]) - 1,
                    kb_kj * KJ_MOL_TO_EV / 100.0,
                    b0_nm * 10.0,
                )
            )
        elif sec == "angles" and cur_mol is not None and len(tok) >= 6:
            th0_deg, kth_kj = float(tok[4]), float(tok[5])
            cur_mol["angles"].append(
                (
                    int(tok[0]) - 1,
                    int(tok[1]) - 1,
                    int(tok[2]) - 1,
                    kth_kj * KJ_MOL_TO_EV,
                    th0_deg * DEG_TO_RAD,
                )
            )
            if int(tok[3]) == 5 and len(tok) >= 8:
                rub_nm, kub_kj = float(tok[6]), float(tok[7])
                if kub_kj > 0.0:
                    cur_mol["ub_bonds"].append(
                        (
                            int(tok[0]) - 1,
                            int(tok[2]) - 1,
                            kub_kj * KJ_MOL_TO_EV / 100.0,
                            rub_nm * 10.0,
                        )
                    )
        elif sec == "settles" and cur_mol is not None and len(tok) >= 4:
            cur_mol["settles"].append(
                (int(tok[0]) - 1, float(tok[2]) * 10.0, float(tok[3]) * 10.0)
            )
        elif sec == "dihedrals" and cur_mol is not None and len(tok) >= 5:
            i0, j0, k0, l0, fn = (
                int(tok[0]) - 1,
                int(tok[1]) - 1,
                int(tok[2]) - 1,
                int(tok[3]) - 1,
                int(tok[4]),
            )
            if fn == 2 and len(tok) >= 7:
                cur_mol["impropers"].append(
                    (
                        i0,
                        j0,
                        k0,
                        l0,
                        float(tok[6]) * KJ_MOL_TO_EV,
                        float(tok[5]) * DEG_TO_RAD,
                    )
                )
            elif fn in (1, 4, 9) and len(tok) >= 8:
                cur_mol["dihs"].append(
                    (
                        i0,
                        j0,
                        k0,
                        l0,
                        float(tok[6]) * KJ_MOL_TO_EV,
                        float(tok[7]),
                        float(tok[5]) * DEG_TO_RAD,
                    )
                )
            elif fn == 3 and len(tok) >= 11:
                c = [float(tok[5 + m]) for m in range(6)]
                fs = [
                    0.0,
                    -c[1] - 0.75 * c[3] - 0.625 * c[5],
                    0.5 * c[2] + 0.5 * c[4],
                    -0.25 * c[3] - 0.3125 * c[5],
                    0.125 * c[4],
                    -0.0625 * c[5],
                ]
                for mult_n in range(1, 6):
                    if abs(fs[mult_n]) > 1e-12:
                        cur_mol["dihs"].append(
                            (
                                i0,
                                j0,
                                k0,
                                l0,
                                abs(fs[mult_n]) * KJ_MOL_TO_EV,
                                float(mult_n),
                                0.0 if fs[mult_n] >= 0.0 else math.pi,
                            )
                        )
        elif sec == "pairs" and cur_mol is not None and len(tok) >= 2:
            a1, a2 = int(tok[0]) - 1, int(tok[1]) - 1
            cur_mol["pairs"].append((min(a1, a2), max(a1, a2)))
        elif sec == "exclusions" and cur_mol is not None and len(tok) >= 2:
            a1 = int(tok[0]) - 1
            for t_other in tok[1:]:
                a2 = int(t_other) - 1
                if a1 != a2:
                    cur_mol["excl"].append((min(a1, a2), max(a1, a2)))
        elif sec == "molecules" and len(tok) >= 2:
            cnt = int(tok[1])
            if cnt > 0:
                mol_instances.append((tok[0], cnt))

    charges = np.zeros(n_atoms, dtype=np.float64)
    sigma = np.zeros(n_atoms, dtype=np.float64)
    epsilon = np.zeros(n_atoms, dtype=np.float64)
    b_at, b_pr, a_at, a_pr, d_at, d_pr = [], [], [], [], [], []
    ub_at, ub_pr, imp_at, imp_pr, st_at, st_pr = [], [], [], [], [], []
    excl_set: set[tuple[int, int]] = set()
    p14_map: dict[tuple[int, int], tuple[float, float]] = {}

    offset = 0
    for mname, count in mol_instances:
        mt = moltypes[mname]
        nat_m = len(mt["atoms"])
        for _ in range(count):
            for a_idx, (tp, q_val, m_override) in enumerate(mt["atoms"]):
                if tp in atypes:
                    at_m, at_sig, at_eps = atypes[tp]
                    masses[offset + a_idx] = m_override if m_override > 0 else at_m
                    sigma[offset + a_idx] = at_sig
                    epsilon[offset + a_idx] = at_eps
                elif m_override > 0:
                    masses[offset + a_idx] = m_override
                charges[offset + a_idx] = q_val
                inferred = symbol_from_mass(masses[offset + a_idx])
                if inferred != "X":
                    symbols[offset + a_idx] = inferred
            local_bonds: list[tuple[int, int]] = []
            for bi, bj, bk, br0 in mt["bonds"]:
                b_at.append([offset + bi, offset + bj])
                b_pr.append([bk, br0])
                local_bonds.append((offset + bi, offset + bj))
            for ai, aj, ak, akt, ath0 in mt["angles"]:
                a_at.append([offset + ai, offset + aj, offset + ak])
                a_pr.append([akt, ath0])
            for di, dj, dk, dl, dkp, dmult, dph in mt["dihs"]:
                d_at.append([offset + di, offset + dj, offset + dk, offset + dl])
                d_pr.append([dkp, dmult, dph])
            for ui, uk, ukb, ur0 in mt["ub_bonds"]:
                ub_at.append([offset + ui, offset + uk])
                ub_pr.append([ukb, ur0])
            for ii, ij, ik, il, ikp, ipsi0 in mt["impropers"]:
                imp_at.append([offset + ii, offset + ij, offset + ik, offset + il])
                imp_pr.append([ikp, ipsi0])
            for ow_rel, doh_a, dhh_a in mt["settles"]:
                ow = offset + ow_rel
                h1, h2 = ow + 1, ow + 2
                if h2 < offset + nat_m:
                    st_at.append([ow, h1, h2])
                    st_pr.append([doh_a, dhh_a])
                    excl_set.add((min(ow, h1), max(ow, h1)))
                    excl_set.add((min(ow, h2), max(ow, h2)))
                    excl_set.add((min(h1, h2), max(h1, h2)))
            for pi, pj in mt["pairs"]:
                key = (offset + pi, offset + pj)
                excl_set.add(key)
                p14_map[key] = (fudge_lj, fudge_qq)
            for ei, ej in mt["excl"]:
                excl_set.add((offset + ei, offset + ej))
            _build_graph_exclusions(
                offset,
                offset + nat_m,
                mt["nrexcl"],
                gen_pairs and not mt["pairs"],
                fudge_lj,
                fudge_qq,
                local_bonds,
                excl_set,
                p14_map,
            )
            offset += nat_m

    if offset != n_atoms:
        raise ValueError(
            f"GROMACS [ molecules ] atom count ({offset}) != .gro ({n_atoms})"
        )

    p14_keys = sorted(p14_map.keys())
    topo = Topology(
        bond_atoms=np.array(b_at, dtype=np.int32)
        if b_at
        else np.zeros((0, 2), dtype=np.int32),
        bond_params=np.array(b_pr, dtype=np.float64)
        if b_pr
        else np.zeros((0, 2), dtype=np.float64),
        angle_atoms=np.array(a_at, dtype=np.int32)
        if a_at
        else np.zeros((0, 3), dtype=np.int32),
        angle_params=np.array(a_pr, dtype=np.float64)
        if a_pr
        else np.zeros((0, 2), dtype=np.float64),
        dihedral_atoms=np.array(d_at, dtype=np.int32)
        if d_at
        else np.zeros((0, 4), dtype=np.int32),
        dihedral_params=np.array(d_pr, dtype=np.float64)
        if d_pr
        else np.zeros((0, 3), dtype=np.float64),
        enable_nonbonded=True,
        comb_rule=COMB_RULE_GEOMETRIC
        if comb_rule_gmx == 3
        else COMB_RULE_LORENTZ_BERTHELOT,
        charges=charges,
        sigma=sigma,
        epsilon=epsilon,
        excl_pairs=np.array(sorted(excl_set), dtype=np.int32)
        if excl_set
        else np.zeros((0, 2), dtype=np.int32),
        pairs14_atoms=np.array(p14_keys, dtype=np.int32)
        if p14_keys
        else np.zeros((0, 2), dtype=np.int32),
        pairs14_scales=np.array([p14_map[k] for k in p14_keys], dtype=np.float64)
        if p14_keys
        else np.zeros((0, 2), dtype=np.float64),
        ub_atoms=np.array(ub_at, dtype=np.int32)
        if ub_at
        else np.zeros((0, 2), dtype=np.int32),
        ub_params=np.array(ub_pr, dtype=np.float64)
        if ub_pr
        else np.zeros((0, 2), dtype=np.float64),
        improper_atoms=np.array(imp_at, dtype=np.int32)
        if imp_at
        else np.zeros((0, 4), dtype=np.int32),
        improper_params=np.array(imp_pr, dtype=np.float64)
        if imp_pr
        else np.zeros((0, 2), dtype=np.float64),
        settle_atoms=np.array(st_at, dtype=np.int32)
        if st_at
        else np.zeros((0, 3), dtype=np.int32),
        settle_params=np.array(st_pr, dtype=np.float64)
        if st_pr
        else np.zeros((0, 2), dtype=np.float64),
    )
    return System(
        symbols=symbols,
        positions=pos,
        box=None if cell_gro is not None else box,
        cell=cell_gro,
        masses=masses,
        velocities=vel if has_vel else None,
        topology=topo,
    )


def read_amber(prmtop_path: str | Path, inpcrd_path: str | Path) -> System:
    sections: dict[str, list[str]] = {}
    cur_flag = ""
    fixed_w = 0
    for line in Path(prmtop_path).read_text(encoding="utf-8").splitlines():
        if line.startswith(("%VERSION", "%COMMENT")):
            continue
        if line.startswith("%FLAG"):
            cur_flag = line[5:].strip()
            sections.setdefault(cur_flag, [])
            fixed_w = 0
            continue
        if line.startswith("%FORMAT"):
            m = re.search(r"[aA](\d+)\)", line)
            fixed_w = int(m.group(1)) if m else 0
            continue
        if not cur_flag:
            continue
        if fixed_w > 0:
            for pos_i in range(0, len(line), fixed_w):
                chunk = line[pos_i : pos_i + fixed_w].strip()
                if chunk:
                    sections[cur_flag].append(chunk)
        else:
            sections[cur_flag].extend(line.split())

    def get_ints(flag: str) -> list[int]:
        return [int(x) for x in sections.get(flag, [])]

    def get_dbls(flag: str) -> list[float]:
        return [
            float(x.replace("D", "E").replace("d", "e")) for x in sections.get(flag, [])
        ]

    ptrs = get_ints("POINTERS")
    if len(ptrs) < 16:
        raise ValueError(f"Invalid POINTERS in AMBER prmtop: {prmtop_path}")
    natom, ntypes = ptrs[0], ptrs[1]

    masses_raw = get_dbls("MASS")
    charges_raw = get_dbls("CHARGE")
    atnums = get_ints("ATOMIC_NUMBER")
    atidx = get_ints("ATOM_TYPE_INDEX")
    nbidx = get_ints("NONBONDED_PARM_INDEX")
    lj_a = get_dbls("LENNARD_JONES_ACOEF")
    lj_b = get_dbls("LENNARD_JONES_BCOEF")

    type_sig = [0.0] * (ntypes + 1)
    type_eps = [0.0] * (ntypes + 1)
    lj_sig_tab = np.zeros((ntypes, ntypes), dtype=np.float64)
    lj_eps_tab = np.zeros((ntypes, ntypes), dtype=np.float64)
    for t1 in range(1, ntypes + 1):
        for t2 in range(1, ntypes + 1):
            flat = (t1 - 1) * ntypes + (t2 - 1)
            if flat < len(nbidx):
                pidx = nbidx[flat]
                if 0 < pidx <= min(len(lj_a), len(lj_b)):
                    a_val, b_val = lj_a[pidx - 1], lj_b[pidx - 1]
                    if a_val > 0.0 and b_val > 0.0:
                        sig_ij = (a_val / b_val) ** (1.0 / 6.0)
                        eps_ij = (b_val * b_val / (4.0 * a_val)) * KCAL_MOL_TO_EV
                        lj_sig_tab[t1 - 1, t2 - 1] = sig_ij
                        lj_eps_tab[t1 - 1, t2 - 1] = eps_ij
                        if t1 == t2:
                            type_sig[t1] = sig_ij
                            type_eps[t1] = eps_ij

    # Enable full pair-specific NBFix table whenever any (t1, t2) entry deviates from
    # Lorentz-Berthelot combining of the diagonal (t, t) parameters.
    has_nbfix = False
    for t1 in range(ntypes):
        for t2 in range(t1 + 1, ntypes):
            s_lb = 0.5 * (type_sig[t1 + 1] + type_sig[t2 + 1])
            e_lb = math.sqrt(max(type_eps[t1 + 1], 0.0) * max(type_eps[t2 + 1], 0.0))
            if abs(lj_sig_tab[t1, t2] - s_lb) > 1e-8 * max(1.0, s_lb) or abs(
                lj_eps_tab[t1, t2] - e_lb
            ) > 1e-8 * max(1.0, e_lb):
                has_nbfix = True
                break
        if has_nbfix:
            break

    masses = np.array(
        masses_raw[:natom] if len(masses_raw) >= natom else [12.011] * natom,
        dtype=np.float64,
    )
    charges = (
        np.array(
            [q / AMBER_CHARGE_SCALE for q in charges_raw[:natom]], dtype=np.float64
        )
        if charges_raw
        else np.zeros(natom)
    )
    symbols: list[str] = []
    sigma = np.zeros(natom, dtype=np.float64)
    epsilon = np.zeros(natom, dtype=np.float64)
    atom_lj_types = np.zeros(natom, dtype=np.int32)
    for i in range(natom):
        sym = (
            Z_TO_SYMBOL.get(atnums[i], "")
            if (i < len(atnums) and atnums[i] > 0)
            else ""
        )
        if not sym:
            sym = symbol_from_mass(float(masses[i]))
        symbols.append("C" if sym == "X" else sym)
        if i < len(atidx) and 1 <= atidx[i] <= ntypes:
            sigma[i] = type_sig[atidx[i]]
            epsilon[i] = type_eps[atidx[i]]
            atom_lj_types[i] = atidx[i] - 1

    b_k = get_dbls("BOND_FORCE_CONSTANT")
    b_r0 = get_dbls("BOND_EQUIL_VALUE")
    b_at, b_pr = [], []
    for sec_b in ("BONDS_INC_HYDROGEN", "BONDS_WITHOUT_HYDROGEN"):
        rec = get_ints(sec_b)
        for m in range(0, len(rec) - 2, 3):
            i, j, ic = rec[m] // 3, rec[m + 1] // 3, rec[m + 2] - 1
            if 0 <= ic < len(b_k):
                b_at.append([i, j])
                b_pr.append([2.0 * b_k[ic] * KCAL_MOL_TO_EV, b_r0[ic]])

    a_k = get_dbls("ANGLE_FORCE_CONSTANT")
    a_th0 = get_dbls("ANGLE_EQUIL_VALUE")
    a_at, a_pr = [], []
    for sec_a in ("ANGLES_INC_HYDROGEN", "ANGLES_WITHOUT_HYDROGEN"):
        rec = get_ints(sec_a)
        for m in range(0, len(rec) - 3, 4):
            i, j, k, ic = rec[m] // 3, rec[m + 1] // 3, rec[m + 2] // 3, rec[m + 3] - 1
            if 0 <= ic < len(a_k):
                a_at.append([i, j, k])
                a_pr.append([2.0 * a_k[ic] * KCAL_MOL_TO_EV, a_th0[ic]])

    d_k = get_dbls("DIHEDRAL_FORCE_CONSTANT")
    d_per = get_dbls("DIHEDRAL_PERIODICITY")
    d_ph = get_dbls("DIHEDRAL_PHASE")
    scee_vec = get_dbls("SCEE_SCALE_FACTOR")
    scnb_vec = get_dbls("SCNB_SCALE_FACTOR")
    d_at, d_pr = [], []
    excl_set: set[tuple[int, int]] = set()
    p14_map: dict[tuple[int, int], tuple[float, float]] = {}

    for sec_d in ("DIHEDRALS_INC_HYDROGEN", "DIHEDRALS_WITHOUT_HYDROGEN"):
        rec = get_ints(sec_d)
        for m in range(0, len(rec) - 4, 5):
            i, j, k_raw, l_raw, ic = (
                rec[m] // 3,
                rec[m + 1] // 3,
                rec[m + 2],
                rec[m + 3],
                rec[m + 4] - 1,
            )
            k, l = abs(k_raw) // 3, abs(l_raw) // 3
            if 0 <= ic < len(d_k):
                d_at.append([i, j, k, l])
                d_pr.append([d_k[ic] * KCAL_MOL_TO_EV, abs(d_per[ic]), d_ph[ic]])
                if k_raw >= 0 and l_raw >= 0 and i != l:
                    scee = (
                        scee_vec[ic]
                        if (ic < len(scee_vec) and scee_vec[ic] != 0.0)
                        else 1.2
                    )
                    scnb = (
                        scnb_vec[ic]
                        if (ic < len(scnb_vec) and scnb_vec[ic] != 0.0)
                        else 2.0
                    )
                    key = (min(i, l), max(i, l))
                    excl_set.add(key)
                    p14_map[key] = (1.0 / scnb, 1.0 / scee)

    n_excl = get_ints("NUMBER_EXCLUDED_ATOMS")
    excl_list = get_ints("EXCLUDED_ATOMS_LIST")
    ptr = 0
    for i in range(min(natom, len(n_excl))):
        for _ in range(n_excl[i]):
            if ptr < len(excl_list):
                j1 = excl_list[ptr]
                ptr += 1
                if j1 > 0 and (j1 - 1) != i:
                    excl_set.add((min(i, j1 - 1), max(i, j1 - 1)))

    # Optional Chamber / CHARMM36m-in-AMBER Urey-Bradley & harmonic impropers (1-based indices)
    ub_at, ub_pr = [], []
    ub_rec = get_ints("CHARMM_UREY_BRADLEY")
    ub_k = get_dbls("CHARMM_UREY_BRADLEY_FORCE_CONSTANT")
    ub_r0 = get_dbls("CHARMM_UREY_BRADLEY_EQUIL_VALUE")
    for m in range(0, len(ub_rec) - 2, 3):
        i_u, k_u, ic_u = ub_rec[m] - 1, ub_rec[m + 1] - 1, ub_rec[m + 2] - 1
        if 0 <= ic_u < min(len(ub_k), len(ub_r0)):
            ub_at.append([i_u, k_u])
            ub_pr.append([2.0 * ub_k[ic_u] * KCAL_MOL_TO_EV, ub_r0[ic_u]])

    imp_at, imp_pr = [], []
    imp_rec = get_ints("CHARMM_IMPROPERS")
    imp_k = get_dbls("CHARMM_IMPROPER_FORCE_CONSTANT")
    imp_ph = get_dbls("CHARMM_IMPROPER_PHASE")
    for m in range(0, len(imp_rec) - 4, 5):
        i_m, j_m, k_m, l_m, ic_m = (
            imp_rec[m] - 1,
            imp_rec[m + 1] - 1,
            imp_rec[m + 2] - 1,
            imp_rec[m + 3] - 1,
            imp_rec[m + 4] - 1,
        )
        if 0 <= ic_m < min(len(imp_k), len(imp_ph)):
            imp_at.append([i_m, j_m, k_m, l_m])
            imp_pr.append([2.0 * imp_k[ic_m] * KCAL_MOL_TO_EV, imp_ph[ic_m]])

    # Optional AMBER ff19SB (`CMAP_*`) or Chamber (`CHARMM_CMAP_*`) 2D backbone CMAP grids
    cmap_at: list[list[int]] = []
    cmap_tab_list: list[np.ndarray] = []
    cmap_prefix = (
        "CHARMM_CMAP_"
        if "CHARMM_CMAP_COUNT" in sections
        else ("CMAP_" if "CMAP_COUNT" in sections else "")
    )
    if cmap_prefix:
        cmap_cnt = get_ints(f"{cmap_prefix}COUNT")
        cmap_res = get_ints(f"{cmap_prefix}RESOLUTION")
        cmap_idx = get_ints(f"{cmap_prefix}INDEX")
        n_cmap_tables = cmap_cnt[1] if len(cmap_cnt) >= 2 else len(cmap_res)
        if n_cmap_tables > 0 and len(cmap_res) >= n_cmap_tables:
            grid_dim = cmap_res[0]
            if any(r != grid_dim for r in cmap_res[:n_cmap_tables]):
                raise ValueError(
                    f"AMBER prmtop CMAP tables must share uniform grid resolution; got {cmap_res[:n_cmap_tables]}"
                )
            for t_i in range(1, n_cmap_tables + 1):
                key_pad = f"{cmap_prefix}PARAMETER_{t_i:02d}"
                key_raw = f"{cmap_prefix}PARAMETER_{t_i}"
                vals_t = get_dbls(key_pad if key_pad in sections else key_raw)
                if len(vals_t) != grid_dim * grid_dim:
                    raise ValueError(
                        f"AMBER prmtop {key_pad} has {len(vals_t)} entries, expected {grid_dim * grid_dim}"
                    )
                cmap_tab_list.append(
                    np.array(vals_t, dtype=np.float64).reshape(grid_dim, grid_dim)
                    * KCAL_MOL_TO_EV
                )
            for m in range(0, len(cmap_idx) - 5, 6):
                a1, a2, a3, a4, a5, mid = (
                    cmap_idx[m] - 1,
                    cmap_idx[m + 1] - 1,
                    cmap_idx[m + 2] - 1,
                    cmap_idx[m + 3] - 1,
                    cmap_idx[m + 4] - 1,
                    cmap_idx[m + 5] - 1,
                )
                if 0 <= mid < n_cmap_tables:
                    cmap_at.append([a1, a2, a3, a4, a2, a3, a4, a5, mid])

    crd_lines = Path(inpcrd_path).read_text(encoding="utf-8").splitlines()
    if len(crd_lines) < 3:
        raise ValueError(f"Invalid AMBER inpcrd file: {inpcrd_path}")
    crd_natom = int(crd_lines[1].split()[0])
    if crd_natom != natom:
        raise ValueError(f"AMBER inpcrd atom count ({crd_natom}) != prmtop ({natom})")
    vals: list[float] = []
    for ln in crd_lines[2:]:
        vals.extend(float(x) for x in ln.split())
    pos = np.array(vals[: 3 * natom], dtype=np.float64).reshape(natom, 3)
    rem = len(vals) - 3 * natom
    vel = None
    if rem >= 3 * natom:
        vel = (
            np.array(vals[3 * natom : 6 * natom], dtype=np.float64).reshape(natom, 3)
            * 20.455
        )
        rem -= 3 * natom
    tilt = np.zeros(3, dtype=np.float64)
    if rem >= 3:
        boff = len(vals) - rem
        if rem >= 6:
            box, tilt = cell_from_lengths_angles(
                vals[boff],
                vals[boff + 1],
                vals[boff + 2],
                vals[boff + 3],
                vals[boff + 4],
                vals[boff + 5],
            )
        else:
            box = np.array(vals[boff : boff + 3], dtype=np.float64)
        lo = np.zeros(3, dtype=np.float64)
        pbc = (True, True, True)
    else:
        pbc = (False, False, False)
        lo = pos.min(axis=0) - 25.0
        box = np.maximum(50.0, (pos.max(axis=0) - pos.min(axis=0)) + 50.0)

    p14_keys = sorted(p14_map.keys())
    topo = Topology(
        bond_atoms=np.array(b_at, dtype=np.int32)
        if b_at
        else np.zeros((0, 2), dtype=np.int32),
        bond_params=np.array(b_pr, dtype=np.float64)
        if b_pr
        else np.zeros((0, 2), dtype=np.float64),
        angle_atoms=np.array(a_at, dtype=np.int32)
        if a_at
        else np.zeros((0, 3), dtype=np.int32),
        angle_params=np.array(a_pr, dtype=np.float64)
        if a_pr
        else np.zeros((0, 2), dtype=np.float64),
        dihedral_atoms=np.array(d_at, dtype=np.int32)
        if d_at
        else np.zeros((0, 4), dtype=np.int32),
        dihedral_params=np.array(d_pr, dtype=np.float64)
        if d_pr
        else np.zeros((0, 3), dtype=np.float64),
        ub_atoms=np.array(ub_at, dtype=np.int32)
        if ub_at
        else np.zeros((0, 2), dtype=np.int32),
        ub_params=np.array(ub_pr, dtype=np.float64)
        if ub_pr
        else np.zeros((0, 2), dtype=np.float64),
        improper_atoms=np.array(imp_at, dtype=np.int32)
        if imp_at
        else np.zeros((0, 4), dtype=np.int32),
        improper_params=np.array(imp_pr, dtype=np.float64)
        if imp_pr
        else np.zeros((0, 2), dtype=np.float64),
        cmap_atoms=np.array(cmap_at, dtype=np.int32)
        if cmap_at
        else np.zeros((0, 9), dtype=np.int32),
        cmap_tables=np.stack(cmap_tab_list, axis=0)
        if cmap_tab_list
        else np.zeros((0, 0, 0), dtype=np.float64),
        enable_nonbonded=True,
        comb_rule=COMB_RULE_LORENTZ_BERTHELOT,
        charges=charges,
        sigma=sigma,
        epsilon=epsilon,
        excl_pairs=np.array(sorted(excl_set), dtype=np.int32)
        if excl_set
        else np.zeros((0, 2), dtype=np.int32),
        pairs14_atoms=np.array(p14_keys, dtype=np.int32)
        if p14_keys
        else np.zeros((0, 2), dtype=np.int32),
        pairs14_scales=np.array([p14_map[k] for k in p14_keys], dtype=np.float64)
        if p14_keys
        else np.zeros((0, 2), dtype=np.float64),
        atom_lj_types=atom_lj_types if has_nbfix else np.zeros(0, dtype=np.int32),
        lj_sigma_table=lj_sig_tab if has_nbfix else np.zeros((0, 0), dtype=np.float64),
        lj_epsilon_table=lj_eps_tab
        if has_nbfix
        else np.zeros((0, 0), dtype=np.float64),
    )
    return System(
        symbols=symbols,
        positions=pos,
        box=box,
        tilt=tilt,
        lo=lo,
        pbc=pbc,
        masses=masses,
        velocities=vel,
        topology=topo,
    )


def load(
    path: str | Path,
    *,
    topology: str | Path | None = None,
    elements: list[str] | tuple[str, ...] | None = None,
    format: str | None = None,
    lammps_units: str = "metal",
) -> System:
    """Auto-detecting structure & topology loader across XYZ, POSCAR, PDB, LAMMPS, GROMACS, and AMBER."""
    p = Path(path)
    fmt = (format or "").lower()
    low = p.name.lower()
    if not fmt:
        if low.endswith((".xyz", ".extxyz")):
            fmt = "extxyz"
        elif low.endswith(".gro"):
            fmt = "gromacs"
        elif low.endswith((".prmtop", ".parm7")):
            fmt = "amber_prmtop"
        elif low.endswith((".inpcrd", ".rst7", ".crd")):
            fmt = "amber_crd"
        elif low in ("poscar", "contcar") or low.endswith((".vasp", ".poscar")):
            fmt = "poscar"
        elif low.endswith(".pdb"):
            fmt = "pdb"
        else:
            fmt = "lammps_data"

    if fmt in ("extxyz", "xyz"):
        return read_extxyz(p)
    if fmt in ("poscar", "vasp"):
        return read_poscar(p)
    if fmt == "pdb":
        return read_pdb(p)
    if fmt in ("gromacs", "gro"):
        return read_gromacs(p, topology)
    if fmt == "amber_prmtop":
        if topology is None:
            raise ValueError(
                "Loading AMBER prmtop requires `topology=<inpcrd_path>` (or pass inpcrd as path and prmtop as topology)"
            )
        return read_amber(p, topology)
    if fmt in ("amber_crd", "amber"):
        if topology is None:
            raise ValueError("Loading AMBER inpcrd requires `topology=<prmtop_path>`")
        return read_amber(topology, p)
    return read_lammps_data(p, elements=elements, lammps_units=lammps_units)


read = load
