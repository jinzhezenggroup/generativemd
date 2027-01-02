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
from dataclasses import dataclass, field, fields
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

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

# Standard IUPAC atomic weights (amu) and atomic numbers: "Z Symbol Mass" triples.
_PERIODIC_DATA = """
1 H 1.008     2 He 4.0026   3 Li 6.94     4 Be 9.0122   5 B 10.81     6 C 12.011
7 N 14.007    8 O 15.999    9 F 18.998   10 Ne 20.180  11 Na 22.990  12 Mg 24.305
13 Al 26.982 14 Si 28.085  15 P 30.974   16 S 32.06    17 Cl 35.45   18 Ar 39.948
19 K 39.098  20 Ca 40.078  21 Sc 44.956  22 Ti 47.867  23 V 50.942   24 Cr 51.996
25 Mn 54.938 26 Fe 55.845  27 Co 58.933  28 Ni 58.693  29 Cu 63.546  30 Zn 65.38
31 Ga 69.723 32 Ge 72.630  33 As 74.922  34 Se 78.971  35 Br 79.904  36 Kr 83.798
37 Rb 85.468 38 Sr 87.62   39 Y 88.906   40 Zr 91.224  41 Nb 92.906  42 Mo 95.95
44 Ru 101.07 45 Rh 102.91  46 Pd 106.42  47 Ag 107.87  48 Cd 112.41  49 In 114.82
50 Sn 118.71 51 Sb 121.76  52 Te 127.60  53 I 126.90   54 Xe 131.29  55 Cs 132.91
56 Ba 137.33 72 Hf 178.49  73 Ta 180.95  74 W 183.84   78 Pt 195.08  79 Au 196.97
80 Hg 200.59 82 Pb 207.2   83 Bi 208.98
"""
_PERIODIC_TOKENS = _PERIODIC_DATA.split()
_PERIODIC_TABLE: tuple[tuple[int, str, float], ...] = tuple(
    (int(_PERIODIC_TOKENS[i]), _PERIODIC_TOKENS[i + 1], float(_PERIODIC_TOKENS[i + 2]))
    for i in range(0, len(_PERIODIC_TOKENS), 3)
)

ELEMENT_MASS: dict[str, float] = {sym: m for _, sym, m in _PERIODIC_TABLE}
Z_TO_SYMBOL: dict[int, str] = {z: sym for z, sym, _ in _PERIODIC_TABLE}


def element_mass(symbol: str) -> float:
    return ELEMENT_MASS.get(symbol, 12.011)


def symbol_from_mass(mass: float) -> str:
    if mass <= 0.0:
        return "X"
    best_diff, best_sym = min((abs(m - mass), sym) for _, sym, m in _PERIODIC_TABLE)
    return best_sym if best_diff < 1.5 else "X"


def _guess_symbol(atom_name: str, *, strip_digits: bool = False) -> str:
    pat = r"^[0-9]*([A-Za-z])([a-z]?)" if strip_digits else r"^([A-Za-z])([a-z]?)"
    m = re.match(pat, atom_name)
    sym = (m.group(1).upper() + m.group(2)) if m else "C"
    return sym if sym in ELEMENT_MASS else sym[0]


def _nonperiodic_bounds(pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return padded ``(lo, box)`` bounding box for non-periodic isolated clusters."""
    pmin = pos.min(axis=0)
    return pmin - 25.0, np.maximum(50.0, (pos.max(axis=0) - pmin) + 50.0)


def _is_h_atom(sym: str, mass: float) -> bool:
    return sym in ("H", "D") or (0.5 <= mass <= 3.5)


def _is_o_atom(sym: str, mass: float) -> bool:
    return sym == "O" or (14.5 <= mass <= 18.5)


def _i32_factory(cols: int = 0) -> Callable[[], np.ndarray]:
    shape: tuple[int, ...] = (0, cols) if cols else (0,)
    return lambda: np.zeros(shape, dtype=np.int32)


def _f64_factory(*shape: int) -> Callable[[], np.ndarray]:
    s = shape or (0,)
    return lambda: np.zeros(s, dtype=np.float64)


def _rows_i32(rows: Sequence[Any], cols: int = 0) -> np.ndarray:
    if not rows:
        return np.zeros((0, cols) if cols else (0,), dtype=np.int32)
    arr = np.asarray(rows, dtype=np.int32)
    return arr.reshape(-1, cols) if cols else arr.reshape(-1)


def _rows_f64(rows: Sequence[Any], cols: int = 0) -> np.ndarray:
    if not rows:
        return np.zeros((0, cols) if cols else (0,), dtype=np.float64)
    arr = np.asarray(rows, dtype=np.float64)
    return arr.reshape(-1, cols) if cols else arr.reshape(-1)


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
        [[b[0], 0.0, 0.0], [t[0], b[1], 0.0], [t[1], t[2], b[2]]], dtype=np.float64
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

    # Project onto only the periodic lattice vectors; orthogonal components are invariant.
    basis = cell_from_box_tilt(box, tilt)[periodic]
    dual = np.linalg.pinv(basis)
    dual_norms = np.linalg.norm(dual, axis=0)

    def triclinic(delta: np.ndarray) -> np.ndarray:
        frac = delta @ dual
        nearest = np.rint(frac)
        wrapped = delta - nearest @ basis
        if not delta.size or len(basis) == 1:
            return wrapped

        # Fractional rounding is only a starting point in a skew lattice; bound integer
        # lattice shifts using the dual-basis norms of the initial residual.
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
    lx, xy, ly, xz = float(a), float(b * cg), float(b * sg), float(c * cb)
    yz = float((b * c * ca - xy * xz) / ly)
    lz_sq = c * c - xz * xz - yz * yz
    if lz_sq <= 1e-12:
        raise ValueError("Invalid crystallographic cell angles (non-positive volume)")
    box = np.array([lx, ly, math.sqrt(lz_sq)], dtype=np.float64)
    tilt = np.array(
        [0.0 if abs(v) <= 1e-12 else v for v in (xy, xz, yz)], dtype=np.float64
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
            [v if abs(v) > 1e-12 else 0.0 for v in (lat[1, 0], lat[2, 0], lat[2, 1])],
            dtype=np.float64,
        )
        return box, tilt, positions, velocities, lo, np.eye(3, dtype=np.float64)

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
            v if abs(v) > 1e-12 else 0.0
            for v in (b_dot_e1, float(np.dot(c_vec, e1)), float(np.dot(c_vec, e2)))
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


_TOPO_ARR_SPECS: tuple[tuple[str, Any, int], ...] = (
    ("bond_atoms", np.int32, 2),
    ("bond_params", np.float64, 2),
    ("angle_atoms", np.int32, 3),
    ("angle_params", np.float64, 2),
    ("dihedral_atoms", np.int32, 4),
    ("dihedral_params", np.float64, 3),
    ("charges", np.float64, 0),
    ("sigma", np.float64, 0),
    ("epsilon", np.float64, 0),
    ("excl_pairs", np.int32, 2),
    ("pairs14_atoms", np.int32, 2),
    ("pairs14_scales", np.float64, 2),
    ("atom_lj_types", np.int32, 0),
    ("vsite_types", np.int32, 0),
    ("vsite_atoms", np.int32, 4),
    ("vsite_params", np.float64, 2),
    ("ub_atoms", np.int32, 2),
    ("ub_params", np.float64, 2),
    ("improper_atoms", np.int32, 4),
    ("improper_params", np.float64, 2),
    ("cmap_atoms", np.int32, 9),
    ("qbond_atoms", np.int32, 2),
    ("qbond_params", np.float64, 4),
    ("ba_atoms", np.int32, 3),
    ("ba_params", np.float64, 5),
    ("settle_atoms", np.int32, 3),
    ("settle_params", np.float64, 2),
    ("constraint_atoms", np.int32, 2),
    ("constraint_dists", np.float64, 0),
)


@dataclass
class Topology:
    """Classical / hybrid molecular topology and nonbonded force-field parameters.

    Energy conventions (in internal `metal` units: eV, Angstrom, radian, elementary charge e):
      - Harmonic bonds:      ``E = 0.5 * k * (r - r0)^2``
      - Harmonic angles:     ``E = 0.5 * k * (theta - theta0)^2``
      - Periodic dihedrals:  ``E = k * (1 + cos(n * phi - phase))``
      - Nonbonded pairs:     shifted-force LJ 12-6 + Wolf/Fennell DSF Coulomb
    """

    bond_atoms: np.ndarray = field(default_factory=_i32_factory(2))
    bond_params: np.ndarray = field(default_factory=_f64_factory(0, 2))
    angle_atoms: np.ndarray = field(default_factory=_i32_factory(3))
    angle_params: np.ndarray = field(default_factory=_f64_factory(0, 2))
    dihedral_atoms: np.ndarray = field(default_factory=_i32_factory(4))
    dihedral_params: np.ndarray = field(default_factory=_f64_factory(0, 3))

    enable_nonbonded: bool = False
    nb_rcut_ang: float = 10.0
    coul_alpha: float = 0.20
    comb_rule: int = COMB_RULE_LORENTZ_BERTHELOT
    coul_method: str | int = "dsf"
    pme_grid_spacing: float = 1.0
    disp_lrc: bool = False
    charges: np.ndarray = field(default_factory=_f64_factory(0))
    sigma: np.ndarray = field(default_factory=_f64_factory(0))
    epsilon: np.ndarray = field(default_factory=_f64_factory(0))
    excl_pairs: np.ndarray = field(default_factory=_i32_factory(2))
    pairs14_atoms: np.ndarray = field(default_factory=_i32_factory(2))
    pairs14_scales: np.ndarray = field(default_factory=_f64_factory(0, 2))

    # Optional NBFix pair-specific LJ override tables
    atom_lj_types: np.ndarray = field(default_factory=_i32_factory(0))
    lj_sigma_table: np.ndarray = field(default_factory=_f64_factory(0, 0))
    lj_epsilon_table: np.ndarray = field(default_factory=_f64_factory(0, 0))

    # Optional massless virtual sites (VSITE_COLINEAR=1, VSITE_BISECTOR=2, VSITE_LINEAR3=3)
    vsite_types: np.ndarray = field(default_factory=_i32_factory(0))
    vsite_atoms: np.ndarray = field(default_factory=_i32_factory(4))
    vsite_params: np.ndarray = field(default_factory=_f64_factory(0, 2))

    # Nonbonded LJ functional form ("12-6" / LJ_12_6=0, or Class-II "9-6" / LJ_9_6=1)
    lj_form: str | int = LJ_12_6

    # CHARMM36m Urey-Bradley 1-3 bonds, Harmonic Impropers, and 2D Backbone CMAP tables
    ub_atoms: np.ndarray = field(default_factory=_i32_factory(2))
    ub_params: np.ndarray = field(default_factory=_f64_factory(0, 2))
    improper_atoms: np.ndarray = field(default_factory=_i32_factory(4))
    improper_params: np.ndarray = field(default_factory=_f64_factory(0, 2))
    cmap_atoms: np.ndarray = field(default_factory=_i32_factory(9))
    cmap_tables: np.ndarray = field(default_factory=_f64_factory(0, 0, 0))

    # Class-II (COMPASS / PCFF) anharmonic quartic bonds & bond-angle cross terms
    qbond_atoms: np.ndarray = field(default_factory=_i32_factory(2))
    qbond_params: np.ndarray = field(default_factory=_f64_factory(0, 4))
    ba_atoms: np.ndarray = field(default_factory=_i32_factory(3))
    ba_params: np.ndarray = field(default_factory=_f64_factory(0, 5))

    # Holonomic rigid constraints: analytical water SETTLE & coupled-cluster covalent RATTLE
    settle_atoms: np.ndarray = field(default_factory=_i32_factory(3))
    settle_params: np.ndarray = field(default_factory=_f64_factory(0, 2))
    constraint_atoms: np.ndarray = field(default_factory=_i32_factory(2))
    constraint_dists: np.ndarray = field(default_factory=_f64_factory(0))

    # Optional SPFP mixed-precision short-range nonbonded evaluation (False = pure FP64 default)
    mixed_precision: bool = False

    def __post_init__(self) -> None:
        for attr, dt, cols in _TOPO_ARR_SPECS:
            arr = np.ascontiguousarray(getattr(self, attr), dtype=dt)
            setattr(self, attr, arr.reshape(-1, cols) if cols else arr.reshape(-1))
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

    def copy(self) -> Topology:
        return Topology(
            **{
                f.name: (
                    v.copy()
                    if isinstance((v := getattr(self, f.name)), np.ndarray)
                    else v
                )
                for f in fields(self)
            }
        )

    @property
    def lj_form_code(self) -> int:
        if isinstance(self.lj_form, int):
            return int(self.lj_form)
        return (
            LJ_9_6
            if str(self.lj_form).strip().lower() in ("9-6", "9_6", "lj96", "class2")
            else LJ_12_6
        )

    @property
    def coul_method_code(self) -> int:
        if isinstance(self.coul_method, int):
            return int(self.coul_method)
        return (
            COUL_PME
            if str(self.coul_method).strip().lower() in ("pme", "ewald")
            else COUL_DSF
        )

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

    @property
    def n_constraints(self) -> int:
        return int(self.constraint_dists.shape[0])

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
        self.masses: np.ndarray | None = (
            np.array([element_mass(s) for s in self.symbols], dtype=np.float64)
            if masses is None
            else np.ascontiguousarray(masses, dtype=np.float64).reshape(n)
        )
        self.velocities: np.ndarray | None = (
            np.ascontiguousarray(velocities, dtype=np.float64).reshape(n, 3)
            if velocities is not None
            else None
        )
        self.atom_ids: np.ndarray | None = (
            np.arange(1, n + 1, dtype=np.int32)
            if atom_ids is None
            else np.ascontiguousarray(atom_ids, dtype=np.int32).reshape(n)
        )
        self.topology = topology
        self.info: dict[str, Any] = dict(info) if info is not None else {}

        if cell is not None:
            self._apply_cell_matrix(np.asarray(cell, dtype=np.float64))
        elif box is not None:
            box_arr = np.asarray(box, dtype=np.float64)
            if box_arr.shape == (3, 3):
                self._apply_cell_matrix(box_arr)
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

    def _apply_cell_matrix(self, cell_mat: np.ndarray) -> None:
        c_box, c_tilt, pos_r, vel_r, lo_r, _ = canonicalize_cell(
            cell_mat, self.positions, self.velocities, self.lo
        )
        self.box, self.tilt = c_box, c_tilt
        if pos_r is not None:
            self.positions = pos_r
        if vel_r is not None:
            self.velocities = vel_r
        if lo_r is not None:
            self.lo = lo_r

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
        self._apply_cell_matrix(np.asarray(value, dtype=np.float64))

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
        if not do_water:
            raise ValueError(
                f"Unknown constraint mode {mode!r} (expected 'none', 'water', 'h-bonds', or 'all-bonds')"
            )

        tp = self.topology
        masses = self.masses if self.masses is not None else np.ones(self.n_atoms)

        def is_h(idx: int) -> bool:
            return _is_h_atom(self.symbols[idx], float(masses[idx]))

        def is_o(idx: int) -> bool:
            return _is_o_atom(self.symbols[idx], float(masses[idx]))

        adj: list[list[tuple[int, float]]] = [[] for _ in range(self.n_atoms)]
        for b in range(tp.n_bonds):
            i, j, r0 = (
                int(tp.bond_atoms[b, 0]),
                int(tp.bond_atoms[b, 1]),
                float(tp.bond_params[b, 1]),
            )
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

        angle_th0 = {
            (min(int(i), int(k)), int(j), max(int(i), int(k))): float(
                tp.angle_params[a, 1]
            )
            for a, (i, j, k) in enumerate(tp.angle_atoms)
        }
        for o in range(self.n_atoms):
            if in_settle[o] or not is_o(o) or len(adj[o]) != 2:
                continue
            (h1, roh1), (h2, roh2) = adj[o]
            if (
                h1 == h2
                or in_settle[h1]
                or in_settle[h2]
                or not (is_h(h1) and is_h(h2))
                or abs(roh1 - roh2) > 1e-3
            ):
                continue
            r_hh_bond = -1.0
            ok = True
            for nb1, r1 in adj[h1]:
                if nb1 == h2:
                    r_hh_bond = r1
                elif nb1 != o:
                    ok = False
            if not ok or any(nb2 not in (o, h1) for nb2, _ in adj[h2]):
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
            in_settle[[o, h1, h2]] = True
            for u, v in ((o, h1), (o, h2), (h1, h2)):
                excl_set.add((min(u, v), max(u, v)))

        cons_at, cons_d = tp.constraint_atoms.tolist(), tp.constraint_dists.tolist()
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

        keep_a = [
            a
            for a, (i, j, k) in enumerate(tp.angle_atoms)
            if not (in_settle[int(i)] and in_settle[int(j)] and in_settle[int(k)])
        ]
        tp.bond_atoms = _rows_i32(new_b_at, 2)
        tp.bond_params = _rows_f64(new_b_pr, 2)
        tp.angle_atoms = np.ascontiguousarray(
            tp.angle_atoms[keep_a], dtype=np.int32
        ).reshape(-1, 3)
        tp.angle_params = np.ascontiguousarray(
            tp.angle_params[keep_a], dtype=np.float64
        ).reshape(-1, 2)
        tp.settle_atoms = _rows_i32(settle_at, 3)
        tp.settle_params = _rows_f64(settle_pr, 2)
        tp.constraint_atoms = _rows_i32(cons_at, 2)
        tp.constraint_dists = _rows_f64(cons_d)
        tp.excl_pairs = _rows_i32(sorted(excl_set), 2)
        return self

    def with_hmr(
        self,
        *,
        h_mass_amu: float = 3.024,
        min_heavy_mass_amu: float = 2.0,
        skip_water: bool = True,
    ) -> System:
        """Return a copy with Hydrogen Mass Repartitioning (HMR) for 4 fs biomolecular MD."""
        out = self.copy()
        if out.topology is None or out.masses is None:
            return out
        tp = out.topology
        masses = out.masses.copy()

        water_atoms = np.zeros(out.n_atoms, dtype=bool)
        if skip_water:
            if tp.n_settle > 0:
                water_atoms[tp.settle_atoms.ravel()] = True
            deg: list[list[int]] = [[] for _ in range(out.n_atoms)]
            for u, v in tp.bond_atoms:
                deg[int(u)].append(int(v))
                deg[int(v)].append(int(u))
            for o in range(out.n_atoms):
                if _is_o_atom(out.symbols[o], float(masses[o])) and len(deg[o]) == 2:
                    h1, h2 = deg[o]
                    if (
                        (out.symbols[h1] in ("H", "D") or masses[h1] <= 3.5)
                        and (out.symbols[h2] in ("H", "D") or masses[h2] <= 3.5)
                        and all(n in (o, h2) for n in deg[h1])
                        and all(n in (o, h1) for n in deg[h2])
                    ):
                        water_atoms[[o, h1, h2]] = True

        orig_masses = masses.copy()

        def is_h(idx: int) -> bool:
            return (
                _is_h_atom(out.symbols[idx], float(orig_masses[idx]))
                and not water_atoms[idx]
            )

        seen: set[tuple[int, int]] = set()
        for arr in (tp.bond_atoms, tp.constraint_atoms):
            for u_raw, v_raw in arr:
                u, v = int(u_raw), int(v_raw)
                key = (min(u, v), max(u, v))
                if key in seen:
                    continue
                seen.add(key)
                if is_h(u) and not is_h(v) and not water_atoms[v]:
                    heavy, hyd = v, u
                elif is_h(v) and not is_h(u) and not water_atoms[u]:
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
        vels = atoms.get_velocities()
        # ASE internal velocity unit is sqrt(eV/amu); 1 sqrt(eV/amu) = 98.22694788464063 A/ps.
        vel_aps = (
            np.asarray(vels, dtype=np.float64) * 98.22694788464063
            if vels is not None
            else None
        )
        nonperiodic = not any(pbc) or abs(float(np.linalg.det(cell_mat))) <= 1e-12
        lo, box = _nonperiodic_bounds(pos) if nonperiodic else (np.zeros(3), None)
        return cls(
            symbols=list(atoms.get_chemical_symbols()),
            positions=pos,
            box=box,
            cell=None if nonperiodic else cell_mat,
            lo=lo,
            pbc=pbc,
            masses=np.asarray(atoms.get_masses(), dtype=np.float64),
            velocities=vel_aps,
        )

    def write_extxyz(self, path: str | Path, *, append: bool = False) -> None:
        """Write system in GPUMD / ASE Extended XYZ format (orthorhombic or triclinic)."""
        pbc_str = " ".join("T" if b else "F" for b in self.pbc)
        has_vel = self.velocities is not None
        props = "species:S:1:pos:R:3" + (":vel:R:3" if has_vel else "")
        lat_vals = " ".join(f"{v:.10f}" for v in self.cell.ravel())
        with Path(path).open("a" if append else "w", encoding="utf-8") as fh:
            fh.write(
                f"{self.n_atoms}\n"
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
        groups = [np.where(sp_idx == s_i)[0].tolist() for s_i in range(len(sp_names))]
        order = [idx for grp in groups for idx in grp]
        cell_mat = self.cell
        coords = (
            (self.positions - self.lo[None, :]) @ np.linalg.inv(cell_mat)
            if direct
            else (self.positions - self.lo[None, :])
        )
        with Path(path).open("w", encoding="utf-8") as fh:
            fh.write("Generated by GenerativeMD\n1.0\n")
            fh.writelines(
                f"  {cell_mat[r, 0]:.10f}  {cell_mat[r, 1]:.10f}  {cell_mat[r, 2]:.10f}\n"
                for r in range(3)
            )
            fh.write(" ".join(sp_names) + "\n")
            fh.write(" ".join(str(len(g)) for g in groups) + "\n")
            fh.write("Direct\n" if direct else "Cartesian\n")
            fh.writelines(
                f"  {coords[idx, 0]:.10f}  {coords[idx, 1]:.10f}  {coords[idx, 2]:.10f}\n"
                for idx in order
            )

    def write_gro(self, path: str | Path) -> None:
        """Write system in GROMACS ``.gro`` format (9-component box line for triclinic cells)."""
        with Path(path).open("w", encoding="utf-8") as fh:
            fh.write(f"Generated by GenerativeMD\n{self.n_atoms:5d}\n")
            for i in range(self.n_atoms):
                x, y, z = (self.positions[i] - self.lo) * 0.1  # Angstrom -> nm
                head = f"{1:5d}{'MOL':<5s}{self.symbols[i]:>5s}{(i + 1) % 100000:5d}{x:8.3f}{y:8.3f}{z:8.3f}"
                if self.velocities is not None:
                    vx, vy, vz = self.velocities[i] * 0.1  # A/ps -> nm/ps
                    fh.write(f"{head}{vx:8.4f}{vy:8.4f}{vz:8.4f}\n")
                else:
                    fh.write(f"{head}\n")
            bx = self.box * 0.1
            if self.is_triclinic:
                tl = self.tilt * 0.1
                # GROMACS order: v1x v2y v3z v1y v1z v2x v2z v3x v3y (nm)
                fh.write(
                    f"  {bx[0]:.10f} {bx[1]:.10f} {bx[2]:.10f}"
                    f" 0.0000000000 0.0000000000 {tl[0]:.10f}"
                    f" 0.0000000000 {tl[1]:.10f} {tl[2]:.10f}\n"
                )
            else:
                fh.write(f"  {bx[0]:.10f} {bx[1]:.10f} {bx[2]:.10f}\n")

    def write_lammps_data(self, path: str | Path) -> None:
        """Write system in LAMMPS ``atomic`` data format (with ``xy xz yz`` line when triclinic)."""
        sp_names, sp_idx = self.species_encoding()
        masses = self.masses if self.masses is not None else np.ones(self.n_atoms)
        ids = (
            self.atom_ids
            if self.atom_ids is not None
            else np.arange(1, self.n_atoms + 1)
        )
        with Path(path).open("w", encoding="utf-8") as fh:
            fh.write(
                f"Generated by GenerativeMD\n\n"
                f"{self.n_atoms} atoms\n{len(sp_names)} atom types\n\n"
                f"{self.lo[0]:.10f} {self.lo[0] + self.box[0]:.10f} xlo xhi\n"
                f"{self.lo[1]:.10f} {self.lo[1] + self.box[1]:.10f} ylo yhi\n"
                f"{self.lo[2]:.10f} {self.lo[2] + self.box[2]:.10f} zlo zhi\n"
            )
            if self.is_triclinic:
                fh.write(
                    f"{self.tilt[0]:.10f} {self.tilt[1]:.10f} {self.tilt[2]:.10f} xy xz yz\n"
                )
            fh.write("\nMasses\n\n")
            for s_id, s_name in enumerate(sp_names, 1):
                first_match = int(np.where(sp_idx == (s_id - 1))[0][0])
                fh.write(f"{s_id} {masses[first_match]:.6f} # {s_name}\n")
            fh.write("\nAtoms # atomic\n\n")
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
        u, v = u_abs - atom_begin, v_abs - atom_begin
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
                m.group(1).lower(): next(
                    g for g in (m.group(2), m.group(3), m.group(4)) if g is not None
                )
                for m in attr_re.finditer(comment)
            }
            cell_mat: np.ndarray | None = None
            box = np.array([100.0, 100.0, 100.0], dtype=np.float64)
            lo = np.zeros(3, dtype=np.float64)
            pbc = (True, True, True)

            if "lattice" in attrs:
                vals = [float(x) for x in attrs["lattice"].split()]
                if len(vals) == 9:
                    cell_mat = np.array(vals, dtype=np.float64).reshape(3, 3)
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
                cur, col_species, col_pos = 0, -1, -1
                for i in range(0, len(parts) - 2, 3):
                    nm, w = parts[i].lower(), int(parts[i + 2])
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
                pos[i] = [float(toks[col_pos + k]) for k in range(3)]
                masses[i] = (
                    float(toks[col_mass])
                    if (0 <= col_mass < len(toks))
                    else element_mass(sym)
                )
                if vel is not None and col_vel + 2 < len(toks):
                    vel[i] = [float(toks[col_vel + k]) for k in range(3)]

            if cell_mat is None:
                pbc = (False, False, False)
                lo, box = _nonperiodic_bounds(pos)

            info: dict[str, Any] = {}
            for k, fn in (("energy", float), ("step", int), ("time_fs", float)):
                if k in attrs:
                    info[k] = fn(attrs[k])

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


def _dcd_angle_deg(val: float) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, val)))) if abs(val) <= 1.0 else val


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
    has_cell = struct.unpack_from("<20i", hdr, 4)[10] != 0
    read_rec()  # title block
    (n_atoms,) = struct.unpack_from("<i", read_rec(), 0)

    frames_xyz: list[np.ndarray] = []
    frames_box: list[np.ndarray] = []
    while off < len(data):
        if has_cell:
            # DCD stores [A, cos(gamma), B, cos(beta), cos(alpha), C]
            a_len, cos_g, b_len, cos_b, cos_a, c_len = struct.unpack_from(
                "<6d", read_rec(), 0
            )
            if return_cell:
                bx, tl = cell_from_lengths_angles(
                    a_len,
                    b_len,
                    c_len,
                    _dcd_angle_deg(cos_a),
                    _dcd_angle_deg(cos_b),
                    _dcd_angle_deg(cos_g),
                )
                frames_box.append(cell_from_box_tilt(bx, tl))
            else:
                frames_box.append(np.array([a_len, b_len, c_len], dtype=np.float64))
        else:
            frames_box.append(np.zeros((3, 3) if return_cell else 3, dtype=np.float64))
        x, y, z = (
            np.frombuffer(read_rec(), dtype="<f4").astype(np.float64) for _ in range(3)
        )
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
    cursor = 7 + (1 if lines[7][0] in ("S", "s") else 0)
    is_direct = lines[cursor][0] in ("D", "d")
    cursor += 1

    symbols = [sym for sym, cnt in zip(syms, counts, strict=True) for _ in range(cnt)]
    raw = np.array(
        [
            [float(x) for x in lines[cursor + i].split()[:3]]
            for i in range(len(symbols))
        ],
        dtype=np.float64,
    )
    return System(
        symbols=symbols,
        positions=raw @ cell_mat if is_direct else raw * scale,
        cell=cell_mat,
    )


def read_pdb(path: str | Path) -> System:
    symbols: list[str] = []
    coords: list[tuple[float, float, float]] = []
    box = np.array([100.0, 100.0, 100.0], dtype=np.float64)
    tilt = np.zeros(3, dtype=np.float64)
    got_box = False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("CRYST1") and len(line) >= 33:
            a, b, c = float(line[6:15]), float(line[15:24]), float(line[24:33])
            if len(line) >= 54:
                box, tilt = cell_from_lengths_angles(
                    a, b, c, float(line[33:40]), float(line[40:47]), float(line[47:54])
                )
            else:
                box, tilt = (
                    np.array([a, b, c], dtype=np.float64),
                    np.zeros(3, dtype=np.float64),
                )
            got_box = True
        elif line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            elem = (line[76:78].strip() if len(line) >= 78 else "") or _guess_symbol(
                line[12:16].strip(), strip_digits=True
            )
            symbols.append(elem)
            coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if not symbols:
        raise ValueError(f"No ATOM/HETATM records found in PDB: {path}")
    pos = np.array(coords, dtype=np.float64)
    lo = np.zeros(3, dtype=np.float64)
    if not got_box:
        lo, box = _nonperiodic_bounds(pos)
    return System(
        symbols=symbols,
        positions=pos,
        box=box,
        tilt=tilt,
        lo=lo,
        pbc=(got_box, got_box, got_box),
    )


_LAMMPS_SECTIONS = frozenset(
    {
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
)
# (type_col, charge_col_or_None, x_col) per LAMMPS atom_style
_LAMMPS_ATOM_COLS: dict[str, tuple[int, int | None, int]] = {
    "charge": (1, 2, 3),
    "full": (2, 3, 4),
    "molecular": (2, None, 3),
    "atomic": (1, None, 2),
}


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

    n_atoms, n_types = 0, 0
    lo, hi, tilt = np.zeros(3), np.zeros(3), np.zeros(3)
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

    section, atom_style = "", "atomic"
    for raw in raw_lines[1:]:
        hash_idx = raw.find("#")
        comment = raw[hash_idx + 1 :].strip() if hash_idx >= 0 else ""
        trimmed = (raw[:hash_idx] if hash_idx >= 0 else raw).strip()
        if not trimmed:
            continue
        if trimmed in _LAMMPS_SECTIONS:
            section = trimmed
            if section == "Atoms" and comment:
                atom_style = comment.split()[0]
            continue

        tok = trimmed.split()
        if not section:
            if len(tok) == 2 and tok[1] == "atoms":
                n_atoms = int(tok[0])
            elif len(tok) == 3 and tok[1:] == ["atom", "types"]:
                n_types = int(tok[0])
            elif len(tok) == 4 and tok[2:] in (
                ["xlo", "xhi"],
                ["ylo", "yhi"],
                ["zlo", "zhi"],
            ):
                ax = "xyz".index(tok[2][0])
                lo[ax], hi[ax] = float(tok[0]), float(tok[1])
            elif len(tok) == 6 and tok[3:] == ["xy", "xz", "yz"]:
                tilt = np.array(
                    [float(tok[0]), float(tok[1]), float(tok[2])], dtype=np.float64
                )
        elif section == "Masses":
            t = int(tok[0])
            type_mass[t] = float(tok[1])
            if (
                comment
                and (lbl := comment.split()[0])
                and 1 <= len(lbl) <= 2
                and lbl[0].isalpha()
            ):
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
            t_col, q_col, x_col = _LAMMPS_ATOM_COLS.get(atom_style, (1, None, 2))
            atoms_raw.append(
                (
                    int(tok[0]),
                    int(tok[t_col]),
                    float(tok[q_col]) if q_col is not None else 0.0,
                    float(tok[x_col]),
                    float(tok[x_col + 1]),
                    float(tok[x_col + 2]),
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
            sym = f"T{t}" if sym == "X" else sym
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
        if enable_nb and b_at:
            _build_graph_exclusions(
                0, n_atoms, 3, False, 0.0, 0.0, [(u, v) for u, v in b_at], excl_set, {}
            )
        if b_at or a_at or d_at or enable_nb:
            topo = Topology(
                bond_atoms=_rows_i32(b_at, 2),
                bond_params=_rows_f64(b_pr, 2),
                angle_atoms=_rows_i32(a_at, 3),
                angle_params=_rows_f64(a_pr, 2),
                dihedral_atoms=_rows_i32(d_at, 4),
                dihedral_params=_rows_f64(d_pr, 3),
                enable_nonbonded=enable_nb,
                charges=charges,
                sigma=sig,
                epsilon=eps,
                excl_pairs=_rows_i32(sorted(excl_set), 2),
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
        symbols.append(_guess_symbol(ln[10:15].strip()))
        pos[i] = [
            float(ln[20:28]) * 10.0,
            float(ln[28:36]) * 10.0,
            float(ln[36:44]) * 10.0,
        ]
        if len(ln) >= 68 and len(vt := ln[44:].split()) >= 3:
            vel[i] = [float(vt[0]) * 10.0, float(vt[1]) * 10.0, float(vt[2]) * 10.0]
            has_vel = True

    bv = [float(x) for x in lines[2 + n_atoms].split()]
    # GROMACS .gro box order: v1x v2y v3z v1y v1z v2x v2z v3x v3y (nm -> Angstrom)
    cell_gro = (
        np.array(
            [[bv[0], bv[3], bv[4]], [bv[5], bv[1], bv[6]], [bv[7], bv[8], bv[2]]],
            dtype=np.float64,
        )
        * 10.0
        if len(bv) >= 9
        else None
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

    comb_rule_gmx, gen_pairs, fudge_lj, fudge_qq = 2, True, 0.5, 0.8333333333333334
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
            eps_kj, sig_nm, mass_a = float(tok[-1]), float(tok[-2]), float(tok[-5])
            if comb_rule_gmx == 1:
                c6, c12 = sig_nm, eps_kj
                pos_c = c6 > 0 and c12 > 0
                sig_a = ((c12 / c6) ** (1.0 / 6.0)) * 10.0 if pos_c else 0.0
                eps_ev = (c6 * c6 / (4.0 * c12)) * KJ_MOL_TO_EV if pos_c else 0.0
            else:
                sig_a, eps_ev = sig_nm * 10.0, eps_kj * KJ_MOL_TO_EV
            atypes[tok[0]] = (mass_a, sig_a, eps_ev)
        elif sec == "moleculetype" and len(tok) >= 2:
            cur_mol = {
                "nrexcl": int(tok[1]),
                **{
                    k: []
                    for k in (
                        "atoms",
                        "bonds",
                        "ub_bonds",
                        "angles",
                        "dihs",
                        "impropers",
                        "settles",
                        "pairs",
                        "excl",
                    )
                },
            }
            moltypes[tok[0]] = cur_mol
        elif sec == "molecules" and len(tok) >= 2 and (cnt := int(tok[1])) > 0:
            mol_instances.append((tok[0], cnt))
        elif cur_mol is not None:
            if sec == "atoms" and len(tok) >= 7:
                cur_mol["atoms"].append(
                    (tok[1], float(tok[6]), float(tok[7]) if len(tok) >= 8 else -1.0)
                )
            elif sec == "bonds" and len(tok) >= 5:
                cur_mol["bonds"].append(
                    (
                        int(tok[0]) - 1,
                        int(tok[1]) - 1,
                        float(tok[4]) * KJ_MOL_TO_EV / 100.0,
                        float(tok[3]) * 10.0,
                    )
                )
            elif sec == "angles" and len(tok) >= 6:
                i0, j0, k0 = int(tok[0]) - 1, int(tok[1]) - 1, int(tok[2]) - 1
                cur_mol["angles"].append(
                    (
                        i0,
                        j0,
                        k0,
                        float(tok[5]) * KJ_MOL_TO_EV,
                        float(tok[4]) * DEG_TO_RAD,
                    )
                )
                if (
                    int(tok[3]) == 5
                    and len(tok) >= 8
                    and (kub_kj := float(tok[7])) > 0.0
                ):
                    cur_mol["ub_bonds"].append(
                        (i0, k0, kub_kj * KJ_MOL_TO_EV / 100.0, float(tok[6]) * 10.0)
                    )
            elif sec == "settles" and len(tok) >= 4:
                cur_mol["settles"].append(
                    (int(tok[0]) - 1, float(tok[2]) * 10.0, float(tok[3]) * 10.0)
                )
            elif sec == "dihedrals" and len(tok) >= 5:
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
                    fs = (
                        0.0,
                        -c[1] - 0.75 * c[3] - 0.625 * c[5],
                        0.5 * c[2] + 0.5 * c[4],
                        -0.25 * c[3] - 0.3125 * c[5],
                        0.125 * c[4],
                        -0.0625 * c[5],
                    )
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
            elif sec == "pairs" and len(tok) >= 2:
                a1, a2 = int(tok[0]) - 1, int(tok[1]) - 1
                cur_mol["pairs"].append((min(a1, a2), max(a1, a2)))
            elif sec == "exclusions" and len(tok) >= 2:
                a1 = int(tok[0]) - 1
                for t_other in tok[1:]:
                    if (a2 := int(t_other) - 1) != a1:
                        cur_mol["excl"].append((min(a1, a2), max(a1, a2)))

    charges, sigma, epsilon = np.zeros(n_atoms), np.zeros(n_atoms), np.zeros(n_atoms)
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
                gi = offset + a_idx
                if tp in atypes:
                    at_m, at_sig, at_eps = atypes[tp]
                    masses[gi] = m_override if m_override > 0 else at_m
                    sigma[gi], epsilon[gi] = at_sig, at_eps
                elif m_override > 0:
                    masses[gi] = m_override
                charges[gi] = q_val
                if (inferred := symbol_from_mass(masses[gi])) != "X":
                    symbols[gi] = inferred
            local_bonds = [(offset + bi, offset + bj) for bi, bj, _, _ in mt["bonds"]]
            for key, n_idx, at_dst, pr_dst in (
                ("bonds", 2, b_at, b_pr),
                ("angles", 3, a_at, a_pr),
                ("dihs", 4, d_at, d_pr),
                ("ub_bonds", 2, ub_at, ub_pr),
                ("impropers", 4, imp_at, imp_pr),
            ):
                for row in mt[key]:
                    at_dst.append([offset + idx for idx in row[:n_idx]])
                    pr_dst.append(list(row[n_idx:]))
            for ow_rel, doh_a, dhh_a in mt["settles"]:
                ow = offset + ow_rel
                h1, h2 = ow + 1, ow + 2
                if h2 < offset + nat_m:
                    st_at.append([ow, h1, h2])
                    st_pr.append([doh_a, dhh_a])
                    for u, v in ((ow, h1), (ow, h2), (h1, h2)):
                        excl_set.add((min(u, v), max(u, v)))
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

    p14_keys = sorted(p14_map)
    topo = Topology(
        bond_atoms=_rows_i32(b_at, 2),
        bond_params=_rows_f64(b_pr, 2),
        angle_atoms=_rows_i32(a_at, 3),
        angle_params=_rows_f64(a_pr, 2),
        dihedral_atoms=_rows_i32(d_at, 4),
        dihedral_params=_rows_f64(d_pr, 3),
        enable_nonbonded=True,
        comb_rule=COMB_RULE_GEOMETRIC
        if comb_rule_gmx == 3
        else COMB_RULE_LORENTZ_BERTHELOT,
        charges=charges,
        sigma=sigma,
        epsilon=epsilon,
        excl_pairs=_rows_i32(sorted(excl_set), 2),
        pairs14_atoms=_rows_i32(p14_keys, 2),
        pairs14_scales=_rows_f64([p14_map[k] for k in p14_keys], 2),
        ub_atoms=_rows_i32(ub_at, 2),
        ub_params=_rows_f64(ub_pr, 2),
        improper_atoms=_rows_i32(imp_at, 4),
        improper_params=_rows_f64(imp_pr, 2),
        settle_atoms=_rows_i32(st_at, 3),
        settle_params=_rows_f64(st_pr, 2),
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


def _extract_amber_harmonic(
    records: Sequence[list[int]],
    n_atoms_term: int,
    k_vec: list[float],
    eq_vec: list[float],
    *,
    one_based: bool = False,
) -> tuple[list[list[int]], list[list[float]]]:
    """Decode AMBER prmtop harmonic bond/angle/UB/improper index + parameter tables."""
    at_out: list[list[int]] = []
    pr_out: list[list[float]] = []
    stride = n_atoms_term + 1
    limit = min(len(k_vec), len(eq_vec))
    for rec in records:
        for m in range(0, len(rec) - n_atoms_term, stride):
            ic = rec[m + n_atoms_term] - 1
            if 0 <= ic < limit:
                idxs = [
                    (rec[m + k] - 1) if one_based else (rec[m + k] // 3)
                    for k in range(n_atoms_term)
                ]
                at_out.append(idxs)
                pr_out.append([2.0 * k_vec[ic] * KCAL_MOL_TO_EV, eq_vec[ic]])
    return at_out, pr_out


def read_amber(prmtop_path: str | Path, inpcrd_path: str | Path) -> System:
    sections: dict[str, list[str]] = {}
    cur_flag, fixed_w = "", 0
    for line in Path(prmtop_path).read_text(encoding="utf-8").splitlines():
        if line.startswith(("%VERSION", "%COMMENT")):
            continue
        if line.startswith("%FLAG"):
            cur_flag, fixed_w = line[5:].strip(), 0
            sections.setdefault(cur_flag, [])
            continue
        if line.startswith("%FORMAT"):
            m = re.search(r"[aA](\d+)\)", line)
            fixed_w = int(m.group(1)) if m else 0
            continue
        if not cur_flag:
            continue
        if fixed_w > 0:
            sections[cur_flag].extend(
                chunk
                for pos_i in range(0, len(line), fixed_w)
                if (chunk := line[pos_i : pos_i + fixed_w].strip())
            )
        else:
            sections[cur_flag].extend(line.split())

    def get_ints(flag: str) -> list[int]:
        return [int(x) for x in sections.get(flag, ())]

    def get_dbls(flag: str) -> list[float]:
        return [
            float(x.replace("D", "E").replace("d", "e")) for x in sections.get(flag, ())
        ]

    ptrs = get_ints("POINTERS")
    if len(ptrs) < 16:
        raise ValueError(f"Invalid POINTERS in AMBER prmtop: {prmtop_path}")
    natom, ntypes = ptrs[0], ptrs[1]

    masses_raw, charges_raw = get_dbls("MASS"), get_dbls("CHARGE")
    atnums, atidx, nbidx = (
        get_ints("ATOMIC_NUMBER"),
        get_ints("ATOM_TYPE_INDEX"),
        get_ints("NONBONDED_PARM_INDEX"),
    )
    lj_a, lj_b = get_dbls("LENNARD_JONES_ACOEF"), get_dbls("LENNARD_JONES_BCOEF")

    type_sig, type_eps = [0.0] * (ntypes + 1), [0.0] * (ntypes + 1)
    lj_sig_tab = np.zeros((ntypes, ntypes), dtype=np.float64)
    lj_eps_tab = np.zeros((ntypes, ntypes), dtype=np.float64)
    for t1 in range(1, ntypes + 1):
        for t2 in range(1, ntypes + 1):
            flat = (t1 - 1) * ntypes + (t2 - 1)
            if flat < len(nbidx) and 0 < (pidx := nbidx[flat]) <= min(
                len(lj_a), len(lj_b)
            ):
                a_val, b_val = lj_a[pidx - 1], lj_b[pidx - 1]
                if a_val > 0.0 and b_val > 0.0:
                    sig_ij = (a_val / b_val) ** (1.0 / 6.0)
                    eps_ij = (b_val * b_val / (4.0 * a_val)) * KCAL_MOL_TO_EV
                    lj_sig_tab[t1 - 1, t2 - 1], lj_eps_tab[t1 - 1, t2 - 1] = (
                        sig_ij,
                        eps_ij,
                    )
                    if t1 == t2:
                        type_sig[t1], type_eps[t1] = sig_ij, eps_ij

    # Enable pair-specific NBFix table whenever any off-diagonal entry deviates from Lorentz-Berthelot.
    has_nbfix = any(
        abs(lj_sig_tab[t1, t2] - (s_lb := 0.5 * (type_sig[t1 + 1] + type_sig[t2 + 1])))
        > 1e-8 * max(1.0, s_lb)
        or abs(
            lj_eps_tab[t1, t2]
            - (
                e_lb := math.sqrt(
                    max(type_eps[t1 + 1], 0.0) * max(type_eps[t2 + 1], 0.0)
                )
            )
        )
        > 1e-8 * max(1.0, e_lb)
        for t1 in range(ntypes)
        for t2 in range(t1 + 1, ntypes)
    )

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
    sigma, epsilon = np.zeros(natom), np.zeros(natom)
    atom_lj_types = np.zeros(natom, dtype=np.int32)
    for i in range(natom):
        sym = (
            Z_TO_SYMBOL.get(atnums[i], "")
            if (i < len(atnums) and atnums[i] > 0)
            else ""
        ) or symbol_from_mass(float(masses[i]))
        symbols.append("C" if sym == "X" else sym)
        if i < len(atidx) and 1 <= atidx[i] <= ntypes:
            sigma[i], epsilon[i], atom_lj_types[i] = (
                type_sig[atidx[i]],
                type_eps[atidx[i]],
                atidx[i] - 1,
            )

    b_at, b_pr = _extract_amber_harmonic(
        (get_ints("BONDS_INC_HYDROGEN"), get_ints("BONDS_WITHOUT_HYDROGEN")),
        2,
        get_dbls("BOND_FORCE_CONSTANT"),
        get_dbls("BOND_EQUIL_VALUE"),
    )
    a_at, a_pr = _extract_amber_harmonic(
        (get_ints("ANGLES_INC_HYDROGEN"), get_ints("ANGLES_WITHOUT_HYDROGEN")),
        3,
        get_dbls("ANGLE_FORCE_CONSTANT"),
        get_dbls("ANGLE_EQUIL_VALUE"),
    )
    ub_at, ub_pr = _extract_amber_harmonic(
        (get_ints("CHARMM_UREY_BRADLEY"),),
        2,
        get_dbls("CHARMM_UREY_BRADLEY_FORCE_CONSTANT"),
        get_dbls("CHARMM_UREY_BRADLEY_EQUIL_VALUE"),
        one_based=True,
    )
    imp_at, imp_pr = _extract_amber_harmonic(
        (get_ints("CHARMM_IMPROPERS"),),
        4,
        get_dbls("CHARMM_IMPROPER_FORCE_CONSTANT"),
        get_dbls("CHARMM_IMPROPER_PHASE"),
        one_based=True,
    )

    d_k, d_per, d_ph = (
        get_dbls("DIHEDRAL_FORCE_CONSTANT"),
        get_dbls("DIHEDRAL_PERIODICITY"),
        get_dbls("DIHEDRAL_PHASE"),
    )
    scee_vec, scnb_vec = get_dbls("SCEE_SCALE_FACTOR"), get_dbls("SCNB_SCALE_FACTOR")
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

    n_excl, excl_list = (
        get_ints("NUMBER_EXCLUDED_ATOMS"),
        get_ints("EXCLUDED_ATOMS_LIST"),
    )
    ptr = 0
    for i in range(min(natom, len(n_excl))):
        for _ in range(n_excl[i]):
            if ptr < len(excl_list):
                j1 = excl_list[ptr]
                ptr += 1
                if j1 > 0 and (j1 - 1) != i:
                    excl_set.add((min(i, j1 - 1), max(i, j1 - 1)))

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
                key_pad, key_raw = (
                    f"{cmap_prefix}PARAMETER_{t_i:02d}",
                    f"{cmap_prefix}PARAMETER_{t_i}",
                )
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
                a1, a2, a3, a4, a5, mid = (cmap_idx[m + k] - 1 for k in range(6))
                if 0 <= mid < n_cmap_tables:
                    cmap_at.append([a1, a2, a3, a4, a2, a3, a4, a5, mid])

    crd_lines = Path(inpcrd_path).read_text(encoding="utf-8").splitlines()
    if len(crd_lines) < 3:
        raise ValueError(f"Invalid AMBER inpcrd file: {inpcrd_path}")
    if (crd_natom := int(crd_lines[1].split()[0])) != natom:
        raise ValueError(f"AMBER inpcrd atom count ({crd_natom}) != prmtop ({natom})")
    vals = [float(x) for ln in crd_lines[2:] for x in ln.split()]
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
            box, tilt = cell_from_lengths_angles(*vals[boff : boff + 6])
        else:
            box = np.array(vals[boff : boff + 3], dtype=np.float64)
        lo, pbc = np.zeros(3, dtype=np.float64), (True, True, True)
    else:
        lo, box = _nonperiodic_bounds(pos)
        pbc = (False, False, False)

    p14_keys = sorted(p14_map)
    topo = Topology(
        bond_atoms=_rows_i32(b_at, 2),
        bond_params=_rows_f64(b_pr, 2),
        angle_atoms=_rows_i32(a_at, 3),
        angle_params=_rows_f64(a_pr, 2),
        dihedral_atoms=_rows_i32(d_at, 4),
        dihedral_params=_rows_f64(d_pr, 3),
        ub_atoms=_rows_i32(ub_at, 2),
        ub_params=_rows_f64(ub_pr, 2),
        improper_atoms=_rows_i32(imp_at, 4),
        improper_params=_rows_f64(imp_pr, 2),
        cmap_atoms=_rows_i32(cmap_at, 9),
        cmap_tables=np.stack(cmap_tab_list, axis=0)
        if cmap_tab_list
        else np.zeros((0, 0, 0), dtype=np.float64),
        enable_nonbonded=True,
        comb_rule=COMB_RULE_LORENTZ_BERTHELOT,
        charges=charges,
        sigma=sigma,
        epsilon=epsilon,
        excl_pairs=_rows_i32(sorted(excl_set), 2),
        pairs14_atoms=_rows_i32(p14_keys, 2),
        pairs14_scales=_rows_f64([p14_map[k] for k in p14_keys], 2),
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
    if not fmt:
        low = p.name.lower()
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
