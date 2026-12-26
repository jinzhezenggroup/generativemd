"""Universal Enhanced Sampling & Free-Energy Suite (`generativemd.sampling`).

Provides a general, PLUMED-style composable `(CV Algebra) x (Bias Potential)` architecture:
  - Accepts any `CV` (or tuple of `CV`s) from `generativemd.cv` — including algebraic combinations
    `0.8 * CV.distance(0, 2) - 0.8 * CV.distance(1, 2)`, `CV.coordination(...)`, `CV.com_distance(...)`,
    `CV.gyration_radius(...)`, `CV.rmsd(...)`, or user callbacks `CV.custom(fn)`.
  - Composable `BiasPotential` hierarchy (`bias_total = metad + walls`):
      1. `HarmonicRestraint` / `run_umbrella_pmf` + `solve_wham_1d`: 1D..ND Umbrella Sampling & WHAM
      2. `MovingRestraint` / `run_steered_md`: 1D..ND Constant-Velocity Steered MD & Jarzynski work
      3. `FlatBottomWall`: Lower & upper half-harmonic phase-space confining walls
      4. `Metadynamics` & `WellTemperedMetadynamics`: 1D..ND Standard & WT-MetaD + FES reconstruction
      5. `OPES`: 1D..ND On-the-fly Probability Enhanced Sampling (Invernizzi & Parrinello 2020)
      6. `ABF`: Adaptive Biasing Force with analytical Jacobian curvature correction
      7. `GaMD`: CV-free Gaussian Accelerated MD potential boost + 2nd-order cumulant reweighting
      8. `CustomBias`: Arbitrary Python/ML bias force hook seamlessly sharing `run_enhanced_md(...)`

Whenever all CVs and biases are native primitives/algebraic combinations, `run_enhanced_md` compiles
the entire CV+Bias DAG into `gmd_engine_run_enhanced` inside `libgmd_core.so` (zero Python per-step
overhead on CUDA GPU or Multi-Core OpenMP CPU). When custom Python CVs/biases are present, it
automatically executes via the extensible Python hook driver with the identical API.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Callable, Sequence
from ctypes import POINTER, c_char_p, c_double, c_int32, c_int64, c_uint64, c_void_p
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .compiler import PotentialBundle
from .cv import CV, CVPrimitiveSpec
from .simulation import CSVR, Simulation, _load_core_lib, _ptr_f64, _ptr_i32
from .system import System

BOLTZ_EV = 8.617333262145179e-5
EV_TO_KCAL_MOL = 23.06054783061903

CV_DISTANCE = 0
CV_ANGLE = 1
CV_DIHEDRAL = 2

BIAS_NONE = 0
BIAS_HARMONIC = 1
BIAS_WALLS = 2
BIAS_METAD = 3
BIAS_OPES = 4
BIAS_ABF = 5
BIAS_GAMD = 6


# ============================================================================
# ctypes C ABI Structs for `gmd_engine_run_enhanced`
# ============================================================================
class _CCvPrimDesc(ctypes.Structure):
    _fields_ = [
        ("kind", c_int32),
        ("n_group_a", c_int32),
        ("group_a", POINTER(c_int32)),
        ("n_group_b", c_int32),
        ("group_b", POINTER(c_int32)),
        ("r0_ang", c_double),
        ("nn_power", c_int32),
        ("mm_power", c_int32),
        ("ref_positions", POINTER(c_double)),
    ]


class _CMacroCvDesc(ctypes.Structure):
    _fields_ = [
        ("n_terms", c_int32),
        ("prim_indices", POINTER(c_int32)),
        ("weights", POINTER(c_double)),
        ("offset", c_double),
        ("is_periodic", c_int32),
        ("period", c_double),
    ]


class _CBiasSpec(ctypes.Structure):
    _fields_ = [
        ("kind", c_int32),
        ("n_cvs", c_int32),
        ("cv_indices", POINTER(c_int32)),
        ("k_spring", POINTER(c_double)),
        ("target_start", POINTER(c_double)),
        ("target_end", POINTER(c_double)),
        ("lower_wall", POINTER(c_double)),
        ("upper_wall", POINTER(c_double)),
        ("sigma", POINTER(c_double)),
        ("height_ev", c_double),
        ("bias_factor", c_double),
        ("barrier_ev", c_double),
        ("pace_steps", c_int64),
        ("grid_min", c_double),
        ("grid_max", c_double),
        ("grid_bins", c_int32),
        ("full_samples", c_int32),
        ("sigma0_ev", c_double),
        ("search_steps", c_int64),
    ]


class _CEnhancedDesc(ctypes.Structure):
    _fields_ = [
        ("n_primitives", c_int32),
        ("primitives", POINTER(_CCvPrimDesc)),
        ("n_macro_cvs", c_int32),
        ("macro_cvs", POINTER(_CMacroCvDesc)),
        ("n_biases", c_int32),
        ("biases", POINTER(_CBiasSpec)),
        ("ensemble", c_char_p),
        ("warmup_steps", c_int64),
        ("production_steps", c_int64),
        ("sample_every", c_int64),
        ("check_every", c_int64),
        ("dt_fs", c_double),
        ("temp_k", c_double),
        ("tau_fs", c_double),
        ("seed", c_uint64),
        ("traj_path", c_char_p),
        ("traj_every", c_int64),
        ("verbose", c_int32),
    ]


class _CEnhancedResult(ctypes.Structure):
    _fields_ = [
        ("n_samples_recorded", c_int64),
        ("n_kernels_deposited", c_int64),
        ("rebuilds", c_int64),
        ("wall_seconds", c_double),
        ("ns_per_day", c_double),
        ("total_work_ev", c_double),
        ("mean_bias_ev", c_double),
        ("gamd_k_ev_inv", c_double),
        ("gamd_thresh_ev", c_double),
    ]


_ENH_BOUND = False


def _get_enh_lib() -> ctypes.CDLL:
    global _ENH_BOUND
    lib = _load_core_lib()
    if not _ENH_BOUND:
        lib.gmd_engine_run_enhanced.argtypes = [
            c_void_p,
            POINTER(_CEnhancedDesc),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            c_int64,
            POINTER(c_double),
            POINTER(c_double),
            c_int64,
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            c_int32,
            POINTER(_CEnhancedResult),
        ]
        lib.gmd_engine_run_enhanced.restype = c_int32
        lib.gmd_engine_run_enhanced_dist.argtypes = [
            c_void_p,
            c_void_p,
            POINTER(_CEnhancedDesc),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            c_int64,
            POINTER(c_double),
            POINTER(c_double),
            c_int64,
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            c_int32,
            POINTER(_CEnhancedResult),
        ]
        lib.gmd_engine_run_enhanced_dist.restype = c_int32
        _ENH_BOUND = True
    return lib


# ============================================================================
# Backward-Compatible `CollectiveVariable` + Conversion to Universal `CV`
# ============================================================================
@dataclass(frozen=True)
class CollectiveVariable:
    """Simple 1-primitive CV specification (interoperable with `generativemd.cv.CV`)."""

    kind: int
    atoms: tuple[int, ...]
    periodic_period: float | None = None

    @classmethod
    def distance(cls, atom_i: int, atom_j: int) -> CollectiveVariable:
        return cls(kind=CV_DISTANCE, atoms=(int(atom_i), int(atom_j)), periodic_period=None)

    @classmethod
    def angle(cls, atom_i: int, atom_j: int, atom_k: int) -> CollectiveVariable:
        return cls(
            kind=CV_ANGLE, atoms=(int(atom_i), int(atom_j), int(atom_k)), periodic_period=None
        )

    @classmethod
    def dihedral(cls, atom_i: int, atom_j: int, atom_k: int, atom_l: int) -> CollectiveVariable:
        return cls(
            kind=CV_DIHEDRAL,
            atoms=(int(atom_i), int(atom_j), int(atom_k), int(atom_l)),
            periodic_period=2.0 * math.pi,
        )

    def to_cv(self) -> CV:
        if self.kind == CV_DISTANCE:
            return CV.distance(self.atoms[0], self.atoms[1])
        if self.kind == CV_ANGLE:
            return CV.angle(self.atoms[0], self.atoms[1], self.atoms[2])
        return CV.dihedral(self.atoms[0], self.atoms[1], self.atoms[2], self.atoms[3])


def _coerce_cvs(cvs: CV | CollectiveVariable | Sequence[CV | CollectiveVariable]) -> tuple[CV, ...]:
    if isinstance(cvs, CV):
        return (cvs,)
    if isinstance(cvs, CollectiveVariable):
        return (cvs.to_cv(),)
    return tuple(c.to_cv() if isinstance(c, CollectiveVariable) else c for c in cvs)


def _as_1d_f64(x: float | Sequence[float] | np.ndarray, dim: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if arr.size == 1 and dim > 1:
        return np.full(dim, float(arr[0]), dtype=np.float64)
    if arr.size != dim:
        raise ValueError(f"Expected parameter length {dim}, got {arr.size}")
    return np.ascontiguousarray(arr, dtype=np.float64)


# ============================================================================
# Composable Bias Potential Hierarchy (`bias = metad + walls`)
# ============================================================================
class BiasPotential:
    """Abstract base for composable enhanced-sampling biases (`b1 + b2`)."""

    def flatten(self) -> tuple[BiasPotential, ...]:
        return (self,)

    @property
    def cvs(self) -> tuple[CV, ...]:
        return ()

    @property
    def is_native_cpp(self) -> bool:
        return all(c.is_native_cpp for c in self.cvs)

    def __add__(self, other: BiasPotential) -> CompositeBias:
        if not isinstance(other, BiasPotential):
            return NotImplemented
        return CompositeBias(self.flatten() + other.flatten())


class CompositeBias(BiasPotential):
    """Additive composition of multiple enhanced-sampling bias potentials."""

    def __init__(self, components: Sequence[BiasPotential]) -> None:
        flat: list[BiasPotential] = []
        for comp in components:
            flat.extend(comp.flatten())
        self.components = tuple(flat)

    def flatten(self) -> tuple[BiasPotential, ...]:
        return self.components

    @property
    def cvs(self) -> tuple[CV, ...]:
        seen: list[CV] = []
        for comp in self.components:
            for c in comp.cvs:
                if c not in seen:
                    seen.append(c)
        return tuple(seen)

    @property
    def is_native_cpp(self) -> bool:
        return all(comp.is_native_cpp for comp in self.components)


class HarmonicRestraint(BiasPotential):
    """Static multi-dimensional harmonic umbrella restraint `0.5 * sum_d k_d * (xi_d - c_d)^2`."""

    def __init__(
        self,
        cvs: CV | CollectiveVariable | Sequence[CV | CollectiveVariable],
        centers: float | Sequence[float] | np.ndarray,
        k_spring: float | Sequence[float] | np.ndarray,
    ) -> None:
        self._cvs = _coerce_cvs(cvs)
        d = len(self._cvs)
        self.centers = _as_1d_f64(centers, d)
        self.k_spring = _as_1d_f64(k_spring, d)

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs


class MovingRestraint(BiasPotential):
    """Time-dependent harmonic pulling restraint (Constant-Velocity Steered MD)."""

    def __init__(
        self,
        cvs: CV | CollectiveVariable | Sequence[CV | CollectiveVariable],
        target_start: float | Sequence[float] | np.ndarray,
        target_end: float | Sequence[float] | np.ndarray,
        k_spring: float | Sequence[float] | np.ndarray,
    ) -> None:
        self._cvs = _coerce_cvs(cvs)
        d = len(self._cvs)
        self.target_start = _as_1d_f64(target_start, d)
        self.target_end = _as_1d_f64(target_end, d)
        self.k_spring = _as_1d_f64(k_spring, d)

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs


class FlatBottomWall(BiasPotential):
    """Lower and/or upper half-harmonic phase-space confining walls."""

    def __init__(
        self,
        cvs: CV | CollectiveVariable | Sequence[CV | CollectiveVariable],
        k_spring: float | Sequence[float] | np.ndarray,
        *,
        lower: float | Sequence[float] | np.ndarray | None = None,
        upper: float | Sequence[float] | np.ndarray | None = None,
    ) -> None:
        self._cvs = _coerce_cvs(cvs)
        d = len(self._cvs)
        self.k_spring = _as_1d_f64(k_spring, d)
        self.lower = _as_1d_f64(lower, d) if lower is not None else np.full(d, -1e30)
        self.upper = _as_1d_f64(upper, d) if upper is not None else np.full(d, +1e30)

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs


class Metadynamics(BiasPotential):
    """1D..ND Standard (`bias_factor=None`) or Well-Tempered (`bias_factor > 1`) Metadynamics."""

    def __init__(
        self,
        cvs: CV | CollectiveVariable | Sequence[CV | CollectiveVariable],
        sigma: float | Sequence[float] | np.ndarray,
        height_ev: float = 0.02,
        *,
        bias_factor: float | None = None,
        pace_steps: int = 50,
    ) -> None:
        self._cvs = _coerce_cvs(cvs)
        d = len(self._cvs)
        self.sigma = _as_1d_f64(sigma, d)
        self.height_ev = float(height_ev)
        self.bias_factor = float(bias_factor) if bias_factor is not None else 0.0
        self.pace_steps = max(1, int(pace_steps))

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs


class WellTemperedMetadynamics(Metadynamics):
    """Convenience constructor for Barducci-Bussi-Parrinello Well-Tempered Metadynamics."""

    def __init__(
        self,
        cvs: CV | CollectiveVariable | Sequence[CV | CollectiveVariable],
        sigma: float | Sequence[float] | np.ndarray,
        height_ev: float = 0.02,
        *,
        bias_factor: float = 10.0,
        pace_steps: int = 50,
    ) -> None:
        if bias_factor <= 1.0:
            raise ValueError("Well-Tempered Metadynamics requires `bias_factor > 1.0`")
        super().__init__(
            cvs, sigma, height_ev=height_ev, bias_factor=bias_factor, pace_steps=pace_steps
        )


class OPES(BiasPotential):
    """On-the-fly Probability Enhanced Sampling (Invernizzi & Parrinello, J. Phys. Chem. Lett. 2020)."""

    def __init__(
        self,
        cvs: CV | CollectiveVariable | Sequence[CV | CollectiveVariable],
        sigma: float | Sequence[float] | np.ndarray,
        barrier_ev: float,
        *,
        bias_factor: float | None = None,
        pace_steps: int = 50,
    ) -> None:
        self._cvs = _coerce_cvs(cvs)
        d = len(self._cvs)
        self.sigma = _as_1d_f64(sigma, d)
        self.barrier_ev = float(barrier_ev)
        self.bias_factor = float(bias_factor) if bias_factor is not None else 0.0
        self.pace_steps = max(1, int(pace_steps))

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs


class ABF(BiasPotential):
    """1D Adaptive Biasing Force (Darve & Pohorille 2001) with Jacobian curvature correction."""

    def __init__(
        self,
        cv: CV | CollectiveVariable,
        grid_min: float,
        grid_max: float,
        *,
        grid_bins: int = 50,
        full_samples: int = 100,
        pace_steps: int = 25,
    ) -> None:
        self._cvs = _coerce_cvs(cv)
        if len(self._cvs) != 1:
            raise ValueError("ABF currently operates on a 1D collective variable")
        self.grid_min = float(grid_min)
        self.grid_max = float(grid_max)
        self.grid_bins = max(4, int(grid_bins))
        self.full_samples = max(1, int(full_samples))
        self.pace_steps = max(1, int(pace_steps))

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs


class GaMD(BiasPotential):
    """CV-Free Gaussian Accelerated Molecular Dynamics (Miao et al., J. Chem. Theory Comput. 2015)."""

    def __init__(
        self,
        *,
        sigma0_ev: float | None = None,
        search_steps: int = 500,
        monitor_cvs: Sequence[CV | CollectiveVariable] = (),
    ) -> None:
        self.sigma0_ev = float(sigma0_ev) if sigma0_ev is not None else 0.0
        self.search_steps = max(10, int(search_steps))
        self._cvs = _coerce_cvs(monitor_cvs) if monitor_cvs else ()

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs


class CustomBias(BiasPotential):
    """User-defined Python callback bias `fn(step, system, cv_values) -> (v_bias_ev, f_bias_N3)`."""

    def __init__(
        self,
        fn: Callable[[int, System, np.ndarray], tuple[float, np.ndarray]],
        *,
        cvs: Sequence[CV | CollectiveVariable] = (),
    ) -> None:
        self.fn = fn
        self._cvs = _coerce_cvs(cvs) if cvs else ()

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs

    @property
    def is_native_cpp(self) -> bool:
        return False


# ============================================================================
# Enhanced-Sampling Results, FES Reconstruction & Reweighting Estimators
# ============================================================================
@dataclass(frozen=True)
class EnhancedSamplingResult:
    """Unified output of `run_enhanced_md` across MetaD, WT-MetaD, OPES, ABF, GaMD, SMD, & Custom."""

    times_ps: np.ndarray              # (S,) sample timestamps [ps]
    cv_values: np.ndarray             # (S, D) recorded collective variables
    bias_potential_ev: np.ndarray     # (S,) instantaneous bias energy V_bias(t) [eV]
    system_potential_ev: np.ndarray   # (S,) true unbiased potential energy U_0(t) [eV]
    kernel_centers: np.ndarray        # (K, D_ker) deposited MetaD / OPES kernel centers
    kernel_heights: np.ndarray        # (K,) deposited MetaD hill heights [eV] or OPES weights
    abf_bin_centers: np.ndarray       # (B,) ABF grid centers (empty if no ABF)
    abf_mean_force: np.ndarray        # (B,) ABF thermodynamic mean force (empty if no ABF)
    abf_pmf_ev: np.ndarray            # (B,) ABF integrated PMF [eV] (empty if no ABF)
    total_work_ev: float
    gamd_k_ev_inv: float
    gamd_thresh_ev: float
    temp_k: float
    ns_per_day: float
    cvs: tuple[CV, ...] = ()
    bias: BiasPotential | None = None

    def reconstruct_fes_1d(
        self,
        *,
        grid_min: float | None = None,
        grid_max: float | None = None,
        n_bins: int = 80,
        cv_index: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reconstruct 1D Free-Energy Surface `(grid_centers, fes_ev)` anchored at `min(FES) = 0`."""
        if self.abf_pmf_ev.size > 0:
            return self.abf_bin_centers, self.abf_pmf_ev

        comps = self.bias.flatten() if self.bias is not None else ()
        meta_b = next((b for b in comps if isinstance(b, Metadynamics)), None)
        if meta_b is not None and self.kernel_heights.size > 0:
            c_col = self.kernel_centers[:, cv_index]
            lo = float(np.min(c_col) - 2.0 * meta_b.sigma[cv_index]) if grid_min is None else float(grid_min)
            hi = float(np.max(c_col) + 2.0 * meta_b.sigma[cv_index]) if grid_max is None else float(grid_max)
            grid = np.linspace(lo, hi, n_bins)
            cv_obj = meta_b.cvs[cv_index]
            diff = grid[:, None] - c_col[None, :]
            if cv_obj.is_periodic and cv_obj.period > 0.0:
                diff -= cv_obj.period * np.round(diff / cv_obj.period)
            sig = meta_b.sigma[cv_index]
            v_grid = np.sum(
                self.kernel_heights[None, :] * np.exp(-0.5 * (diff / sig) ** 2),
                axis=1,
            )
            scale = (
                meta_b.bias_factor / (meta_b.bias_factor - 1.0)
                if meta_b.bias_factor > 1.0
                else 1.0
            )
            fes = -scale * v_grid
            fes -= float(np.min(fes))
            return grid, fes

        # Universal fallback (works for OPES, GaMD, and any biased run!): quasi- Boltzmann /
        # umbrella reweighting of `cv_values[:, cv_index]` with `bias_potential_ev`!
        if self.cv_values.shape[1] <= cv_index:
            raise ValueError("No CV values recorded for 1D FES reconstruction")
        return reweight_boltzmann_1d(
            self.cv_values[:, cv_index],
            self.bias_potential_ev,
            self.temp_k,
            grid_min=grid_min,
            grid_max=grid_max,
            n_bins=n_bins,
        )


def reweight_boltzmann_1d(
    cv_samples: np.ndarray,
    bias_ev: np.ndarray,
    temp_k: float,
    *,
    grid_min: float | None = None,
    grid_max: float | None = None,
    n_bins: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct unbiased 1D PMF `(bin_centers, pmf_ev)` via Boltzmann bias reweighting `exp(+beta * V)`."""
    xi = np.asarray(cv_samples, dtype=np.float64).reshape(-1)
    vb = np.asarray(bias_ev, dtype=np.float64).reshape(-1)
    kbt = BOLTZ_EV * float(temp_k)
    beta = 1.0 / kbt
    lo = float(np.min(xi)) if grid_min is None else float(grid_min)
    hi = float(np.max(xi)) if grid_max is None else float(grid_max)
    edges = np.linspace(lo - 1e-8, hi + 1e-8, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    vb_shift = vb - float(np.max(vb))
    weights = np.exp(np.clip(beta * vb_shift, -500.0, 50.0))
    hist, _ = np.histogram(xi, bins=edges, weights=weights)
    pmf = np.full(n_bins, np.nan, dtype=np.float64)
    mask = hist > 0.0
    if np.any(mask):
        p_act = -kbt * np.log(hist[mask])
        p_act -= float(np.min(p_act))
        pmf[mask] = p_act
    return centers, pmf


def reweight_cumulant_2nd_order(
    cv_samples: np.ndarray,
    boost_ev: np.ndarray,
    temp_k: float,
    *,
    grid_min: float | None = None,
    grid_max: float | None = None,
    n_bins: int = 40,
    min_bin_count: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """GaMD 2nd-order cumulant expansion PMF reweighting (Miao et al. 2014):
    `F(xi) = F*(xi) - <dV>_xi - (beta / 2) * Var(dV)_xi`.
    """
    xi = np.asarray(cv_samples, dtype=np.float64).reshape(-1)
    dv = np.asarray(boost_ev, dtype=np.float64).reshape(-1)
    kbt = BOLTZ_EV * float(temp_k)
    beta = 1.0 / kbt
    lo = float(np.min(xi)) if grid_min is None else float(grid_min)
    hi = float(np.max(xi)) if grid_max is None else float(grid_max)
    edges = np.linspace(lo - 1e-8, hi + 1e-8, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_ids = np.clip(np.digitize(xi, edges) - 1, 0, n_bins - 1)

    pmf = np.full(n_bins, np.nan, dtype=np.float64)
    for b in range(n_bins):
        sel = dv[bin_ids == b]
        if sel.size >= min_bin_count:
            f_star = -kbt * math.log(float(sel.size))
            c1 = float(np.mean(sel))
            c2 = float(np.var(sel))
            pmf[b] = f_star - c1 - 0.5 * beta * c2

    valid = ~np.isnan(pmf)
    if np.any(valid):
        pmf[valid] -= float(np.min(pmf[valid]))
    return centers, pmf


def run_enhanced_md(
    system: System,
    potential: PotentialBundle | str | Path | None,
    bias: BiasPotential,
    *,
    steps: int = 5000,
    warmup_steps: int = 500,
    temp: float = 300.0,
    dt_fs: float = 0.5,
    tau_fs: float = 50.0,
    ensemble: str = "nvt_langevin",
    sample_every: int = 5,
    check_every: int = 5,
    traj: str | Path | None = None,
    traj_every: int = 100,
    device: str = "auto",
    threads: int = 0,
    device_id: int = 0,
    comm: object | None = None,
    seed: int = 12345,
    verbose: bool = False,
) -> EnhancedSamplingResult:
    """Execute enhanced-sampling MD across any `BiasPotential` and `CV` combination.

    When `comm` (`DistributedContext`) has `comm.size > 1`, runs Multiple-Walkers enhanced
    sampling across nodes/GPUs, sharing deposited MetaD / WT-MetaD / OPES hills, ABF histograms,
    and GaMD boost statistics across all `comm.size` walkers.
    """
    all_cvs = bias.cvs
    comps = bias.flatten()

    # Fallback path for arbitrary Python custom CVs or CustomBias hooks
    if not bias.is_native_cpp:
        return _run_enhanced_python_hook(
            system,
            potential,
            bias,
            steps=steps,
            warmup_steps=warmup_steps,
            temp=temp,
            dt_fs=dt_fs,
            tau_fs=tau_fs,
            sample_every=sample_every,
            device=device,
            threads=threads,
            device_id=device_id,
            seed=seed,
        )

    # --- Fast Native C++/CUDA/OpenMP Compilation Path (`gmd_engine_run_enhanced`) ---
    lib = _get_enh_lib()

    # Deduplicate CVPrimitiveSpecs into a compact DAG
    prim_list: list[CVPrimitiveSpec] = []
    macro_prim_ids: list[np.ndarray] = []
    macro_weights: list[np.ndarray] = []
    for cv_obj in all_cvs:
        pids: list[int] = []
        ws: list[float] = []
        for w, spec in cv_obj.terms:
            pid = len(prim_list)
            prim_list.append(spec)
            pids.append(pid)
            ws.append(w)
        macro_prim_ids.append(np.array(pids, dtype=np.int32))
        macro_weights.append(np.array(ws, dtype=np.float64))

    # Keep all NumPy buffers alive across the ctypes call!
    keepalive: list[object] = [macro_prim_ids, macro_weights]

    c_prims = (_CCvPrimDesc * max(1, len(prim_list)))()
    for p_idx, sp in enumerate(prim_list):
        ga = np.array(sp.group_a, dtype=np.int32)
        gb = np.array(sp.group_b, dtype=np.int32)
        ref = (
            np.ascontiguousarray(sp.ref_positions, dtype=np.float64)
            if sp.ref_positions is not None
            else None
        )
        keepalive.extend([ga, gb, ref])
        c_prims[p_idx].kind = int(sp.kind)
        c_prims[p_idx].n_group_a = ga.size
        c_prims[p_idx].group_a = _ptr_i32(ga)
        c_prims[p_idx].n_group_b = gb.size
        c_prims[p_idx].group_b = _ptr_i32(gb)
        c_prims[p_idx].r0_ang = float(sp.r0_ang)
        c_prims[p_idx].nn_power = int(sp.nn_power)
        c_prims[p_idx].mm_power = int(sp.mm_power)
        c_prims[p_idx].ref_positions = _ptr_f64(ref)

    c_macros = (_CMacroCvDesc * max(1, len(all_cvs)))()
    for m_idx, cv_obj in enumerate(all_cvs):
        c_macros[m_idx].n_terms = macro_prim_ids[m_idx].size
        c_macros[m_idx].prim_indices = _ptr_i32(macro_prim_ids[m_idx])
        c_macros[m_idx].weights = _ptr_f64(macro_weights[m_idx])
        c_macros[m_idx].offset = float(cv_obj.offset)
        c_macros[m_idx].is_periodic = 1 if cv_obj.is_periodic else 0
        c_macros[m_idx].period = float(cv_obj.period)

    c_biases = (_CBiasSpec * max(1, len(comps)))()
    max_kernels = 0
    ker_dim = 1
    abf_bins = 0
    for b_idx, comp in enumerate(comps):
        cids = np.array([all_cvs.index(c) for c in comp.cvs], dtype=np.int32)
        keepalive.append(cids)
        cb = c_biases[b_idx]
        cb.n_cvs = cids.size
        cb.cv_indices = _ptr_i32(cids)
        if isinstance(comp, HarmonicRestraint):
            cb.kind = BIAS_HARMONIC
            cb.k_spring = _ptr_f64(comp.k_spring)
            cb.target_start = _ptr_f64(comp.centers)
            cb.target_end = _ptr_f64(comp.centers)
            keepalive.extend([comp.k_spring, comp.centers])
        elif isinstance(comp, MovingRestraint):
            cb.kind = BIAS_HARMONIC
            cb.k_spring = _ptr_f64(comp.k_spring)
            cb.target_start = _ptr_f64(comp.target_start)
            cb.target_end = _ptr_f64(comp.target_end)
            keepalive.extend([comp.k_spring, comp.target_start, comp.target_end])
        elif isinstance(comp, FlatBottomWall):
            cb.kind = BIAS_WALLS
            cb.k_spring = _ptr_f64(comp.k_spring)
            cb.lower_wall = _ptr_f64(comp.lower)
            cb.upper_wall = _ptr_f64(comp.upper)
            keepalive.extend([comp.k_spring, comp.lower, comp.upper])
        elif isinstance(comp, Metadynamics):
            cb.kind = BIAS_METAD
            cb.sigma = _ptr_f64(comp.sigma)
            cb.height_ev = float(comp.height_ev)
            cb.bias_factor = float(comp.bias_factor)
            cb.pace_steps = int(comp.pace_steps)
            max_kernels = max(max_kernels, int(steps) // comp.pace_steps + 2)
            ker_dim = max(1, cids.size)
            keepalive.append(comp.sigma)
        elif isinstance(comp, OPES):
            cb.kind = BIAS_OPES
            cb.sigma = _ptr_f64(comp.sigma)
            cb.barrier_ev = float(comp.barrier_ev)
            cb.bias_factor = float(comp.bias_factor)
            cb.pace_steps = int(comp.pace_steps)
            max_kernels = max(max_kernels, int(steps) // comp.pace_steps + 2)
            ker_dim = max(1, cids.size)
            keepalive.append(comp.sigma)
        elif isinstance(comp, ABF):
            cb.kind = BIAS_ABF
            cb.grid_min = float(comp.grid_min)
            cb.grid_max = float(comp.grid_max)
            cb.grid_bins = int(comp.grid_bins)
            cb.full_samples = int(comp.full_samples)
            cb.pace_steps = int(comp.pace_steps)
            abf_bins = comp.grid_bins
        elif isinstance(comp, GaMD):
            cb.kind = BIAS_GAMD
            cb.sigma0_ev = float(comp.sigma0_ev)
            cb.search_steps = int(comp.search_steps)
        else:
            raise TypeError(f"Unsupported native bias type: {type(comp)!r}")

    ens_b = ensemble.encode("utf-8")
    traj_b = str(traj).encode("utf-8") if traj is not None else None
    samp_ev = max(1, int(sample_every))

    edesc = _CEnhancedDesc()
    edesc.n_primitives = len(prim_list)
    edesc.primitives = c_prims if prim_list else None
    edesc.n_macro_cvs = len(all_cvs)
    edesc.macro_cvs = c_macros if all_cvs else None
    edesc.n_biases = len(comps)
    edesc.biases = c_biases if comps else None
    edesc.ensemble = ens_b
    edesc.warmup_steps = int(warmup_steps)
    edesc.production_steps = int(steps)
    edesc.sample_every = samp_ev
    edesc.check_every = max(1, int(check_every))
    edesc.dt_fs = float(dt_fs)
    edesc.temp_k = float(temp)
    edesc.tau_fs = float(tau_fs)
    edesc.seed = int(seed)
    edesc.traj_path = traj_b
    edesc.traj_every = int(traj_every) if traj is not None else 0
    edesc.verbose = 1 if verbose else 0

    n_walkers = int(getattr(comm, "size", 1)) if comm is not None else 1
    max_kernels = max(0, max_kernels * max(1, n_walkers))

    max_s = max(1, int(steps) // samp_ev + 2)
    n_cv_cols = len(all_cvs)
    t_arr = np.zeros(max_s, dtype=np.float64)
    cv_arr = np.zeros((max_s, max(1, n_cv_cols)), dtype=np.float64)
    vb_arr = np.zeros(max_s, dtype=np.float64)
    pe_arr = np.zeros(max_s, dtype=np.float64)
    kc_arr = np.zeros((max(1, max_kernels), ker_dim), dtype=np.float64)
    kh_arr = np.zeros(max(1, max_kernels), dtype=np.float64)
    abf_c = np.zeros(max(1, abf_bins), dtype=np.float64)
    abf_f = np.zeros(max(1, abf_bins), dtype=np.float64)
    abf_p = np.zeros(max(1, abf_bins), dtype=np.float64)
    cres = _CEnhancedResult()

    eff_dev_id = (
        int(getattr(comm, "local_rank", device_id))
        if (comm is not None and device_id == 0)
        else int(device_id)
    )
    walker_seed = int(seed) + int(getattr(comm, "rank", 0)) * 104729

    with Simulation(
        system,
        potential,
        integrator=CSVR(temp=temp, dt_fs=dt_fs, tau_fs=tau_fs),
        device=device,
        threads=threads,
        device_id=eff_dev_id,
        seed=walker_seed,
    ) as sim:
        if system.velocities is None and temp > 0.0:
            sim.run(steps=1, init_temp=temp, seed=walker_seed)
        comm_h = getattr(comm, "_handle", c_void_p(None)) if comm is not None else c_void_p(None)
        rc = lib.gmd_engine_run_enhanced_dist(
            sim._handle,
            comm_h,
            ctypes.byref(edesc),
            _ptr_f64(t_arr),
            _ptr_f64(cv_arr) if n_cv_cols > 0 else None,
            _ptr_f64(vb_arr),
            _ptr_f64(pe_arr),
            max_s,
            _ptr_f64(kc_arr) if max_kernels > 0 else None,
            _ptr_f64(kh_arr) if max_kernels > 0 else None,
            max_kernels,
            _ptr_f64(abf_c) if abf_bins > 0 else None,
            _ptr_f64(abf_f) if abf_bins > 0 else None,
            _ptr_f64(abf_p) if abf_bins > 0 else None,
            abf_bins,
            ctypes.byref(cres),
        )
        sim._check_rc(rc)

    n_rec = min(int(cres.n_samples_recorded), max_s)
    n_ker = min(int(cres.n_kernels_deposited), max_kernels)
    return EnhancedSamplingResult(
        times_ps=t_arr[:n_rec],
        cv_values=cv_arr[:n_rec, :n_cv_cols] if n_cv_cols > 0 else np.zeros((n_rec, 0)),
        bias_potential_ev=vb_arr[:n_rec],
        system_potential_ev=pe_arr[:n_rec],
        kernel_centers=kc_arr[:n_ker] if n_ker > 0 else np.zeros((0, ker_dim)),
        kernel_heights=kh_arr[:n_ker] if n_ker > 0 else np.zeros(0),
        abf_bin_centers=abf_c[:abf_bins] if abf_bins > 0 else np.zeros(0),
        abf_mean_force=abf_f[:abf_bins] if abf_bins > 0 else np.zeros(0),
        abf_pmf_ev=abf_p[:abf_bins] if abf_bins > 0 else np.zeros(0),
        total_work_ev=float(cres.total_work_ev),
        gamd_k_ev_inv=float(cres.gamd_k_ev_inv),
        gamd_thresh_ev=float(cres.gamd_thresh_ev),
        temp_k=float(temp),
        ns_per_day=float(cres.ns_per_day),
        cvs=all_cvs,
        bias=bias,
    )


def _run_enhanced_python_hook(
    system: System,
    potential: PotentialBundle | str | Path | None,
    bias: BiasPotential,
    *,
    steps: int,
    warmup_steps: int,
    temp: float,
    dt_fs: float,
    tau_fs: float,
    sample_every: int,
    device: str,
    threads: int,
    device_id: int,
    seed: int,
) -> EnhancedSamplingResult:
    """Extensible Langevin hook driver for arbitrary user Python `CV.custom` / `CustomBias`."""
    import time

    k_mvv2e = 1.0364269656262174e-4
    k_ftm2v = 1.0 / k_mvv2e
    dt_ps = float(dt_fs) * 1e-3
    half_dt_ftm2v = 0.5 * dt_ps * k_ftm2v
    c1 = math.exp(-float(dt_fs) / max(float(tau_fs), 1e-6))
    rng = np.random.default_rng(seed)

    cur_sys = system.copy()
    masses = cur_sys.masses if cur_sys.masses is not None else np.ones(cur_sys.n_atoms)
    inv_m = np.where(masses > 0.0, 1.0 / np.maximum(masses, 1e-30), 0.0)[:, None]
    c2 = np.sqrt(max(0.0, 1.0 - c1 * c1) * BOLTZ_EV * float(temp) / k_mvv2e) * np.sqrt(inv_m)

    if cur_sys.velocities is None:
        v = rng.normal(0.0, 1.0, size=(cur_sys.n_atoms, 3)) * np.sqrt(
            BOLTZ_EV * float(temp) * inv_m / k_mvv2e
        )
    else:
        v = cur_sys.velocities.copy()

    all_cvs = bias.cvs
    comps = bias.flatten()
    times_out: list[float] = []
    cvs_out: list[np.ndarray] = []
    vb_out: list[float] = []
    pe_out: list[float] = []

    with Simulation(
        cur_sys, potential, device=device, threads=threads, device_id=device_id, seed=seed
    ) as sim:

        def eval_total(step_idx: int) -> tuple[float, float, np.ndarray, np.ndarray]:
            sim.positions = cur_sys.positions
            pe_0, f_tot, _ = sim.eval(compute_virial=False)
            cv_vec = np.zeros(len(all_cvs), dtype=np.float64)
            cv_grads: list[np.ndarray] = []
            for idx_c, cv_obj in enumerate(all_cvs):
                val, gr = cv_obj.evaluate_with_grad(cur_sys)
                cv_vec[idx_c] = val
                cv_grads.append(gr)
            vb_tot = 0.0
            for comp in comps:
                if isinstance(comp, CustomBias):
                    sub_v = np.array([cv_vec[all_cvs.index(c)] for c in comp.cvs])
                    vb_c, fb_c = comp.fn(step_idx, cur_sys, sub_v)
                    vb_tot += float(vb_c)
                    f_tot = f_tot + np.asarray(fb_c, dtype=np.float64)
                elif isinstance(comp, HarmonicRestraint):
                    for d_i, c_obj in enumerate(comp.cvs):
                        gi = all_cvs.index(c_obj)
                        dxi = cv_vec[gi] - comp.centers[d_i]
                        vb_tot += 0.5 * comp.k_spring[d_i] * dxi * dxi
                        f_tot = f_tot - (comp.k_spring[d_i] * dxi) * cv_grads[gi]
            return pe_0, vb_tot, f_tot, cv_vec

        pe_now, vb_now, f_now, cv_now = eval_total(0)
        t0 = time.perf_counter()
        total_st = warmup_steps + steps
        for st in range(1, total_st + 1):
            if st == warmup_steps + 1:
                t0 = time.perf_counter()
            v = v + half_dt_ftm2v * inv_m * f_now
            cur_sys.positions = cur_sys.positions + dt_ps * v
            pe_now, vb_now, f_now, cv_now = eval_total(st)
            v = v + half_dt_ftm2v * inv_m * f_now
            v = c1 * v + c2 * rng.normal(0.0, 1.0, size=v.shape)
            if st > warmup_steps and ((st - warmup_steps) % max(1, sample_every) == 0):
                pstep = st - warmup_steps
                times_out.append(pstep * dt_ps)
                cvs_out.append(cv_now.copy())
                vb_out.append(vb_now)
                pe_out.append(pe_now)

        wall = max(time.perf_counter() - t0, 1e-12)

    ns_day = steps * float(dt_fs) * 1e-6 * 86400.0 / wall
    return EnhancedSamplingResult(
        times_ps=np.array(times_out, dtype=np.float64),
        cv_values=np.stack(cvs_out, axis=0) if cvs_out else np.zeros((0, len(all_cvs))),
        bias_potential_ev=np.array(vb_out, dtype=np.float64),
        system_potential_ev=np.array(pe_out, dtype=np.float64),
        kernel_centers=np.zeros((0, 1)),
        kernel_heights=np.zeros(0),
        abf_bin_centers=np.zeros(0),
        abf_mean_force=np.zeros(0),
        abf_pmf_ev=np.zeros(0),
        total_work_ev=0.0,
        gamd_k_ev_inv=0.0,
        gamd_thresh_ev=0.0,
        temp_k=float(temp),
        ns_per_day=ns_day,
        cvs=all_cvs,
        bias=bias,
    )


# ============================================================================
# Backward-Compatible High-Level WHAM, Umbrella Sampling & Steered MD Drivers
# ============================================================================
@dataclass(frozen=True)
class SMDResult:
    """Constant-velocity Steered Molecular Dynamics trajectory and Jarzynski work."""

    cv_values: np.ndarray
    target_values: np.ndarray
    cumulative_work_ev: np.ndarray
    pulling_force_ev_unit: np.ndarray
    total_work_ev: float
    total_work_kcal_mol: float
    ns_per_day: float


@dataclass(frozen=True)
class WHAMResult:
    """Unbiased 1D Potential of Mean Force (PMF) reconstructed via WHAM."""

    bin_centers: np.ndarray
    pmf_ev: np.ndarray
    pmf_kcal_mol: np.ndarray
    probability: np.ndarray
    window_free_energies_ev: np.ndarray
    window_samples: list[np.ndarray]
    converged: bool
    iterations: int


def _logsumexp(a: np.ndarray, axis: int | None = None) -> np.ndarray:
    a_max = np.max(a, axis=axis, keepdims=True)
    res = a_max + np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True))
    if axis is not None:
        return np.squeeze(res, axis=axis)
    return res.reshape(())


def solve_wham_1d(
    window_samples: list[np.ndarray],
    window_centers: np.ndarray | list[float],
    window_ks: np.ndarray | list[float] | float,
    temp_k: float,
    *,
    n_bins: int = 50,
    cv_range: tuple[float, float] | None = None,
    periodic_period: float | None = None,
    max_iter: int = 5000,
    tol: float = 1e-7,
) -> WHAMResult:
    """Solve 1D Weighted Histogram Analysis Method (Kumar et al. 1992) in log-space."""
    m_win = len(window_samples)
    if m_win < 2:
        raise ValueError("WHAM requires at least 2 umbrella windows")
    centers = np.asarray(window_centers, dtype=np.float64).reshape(m_win)
    ks = (
        np.full(m_win, float(window_ks), dtype=np.float64)
        if np.ndim(window_ks) == 0
        else np.asarray(window_ks, dtype=np.float64).reshape(m_win)
    )
    kbt = BOLTZ_EV * float(temp_k)
    beta = 1.0 / kbt

    all_s = np.concatenate([np.asarray(s, dtype=np.float64).reshape(-1) for s in window_samples])
    if cv_range is None:
        lo, hi = float(np.min(all_s)), float(np.max(all_s))
        pad = 1e-6 * max(1.0, hi - lo)
        cv_range = (lo - pad, hi + pad)

    edges = np.linspace(cv_range[0], cv_range[1], n_bins + 1)
    bin_c = 0.5 * (edges[:-1] + edges[1:])

    n_i = np.array([len(s) for s in window_samples], dtype=np.float64)
    counts_b = np.zeros(n_bins, dtype=np.float64)
    for s in window_samples:
        h, _ = np.histogram(s, bins=edges)
        counts_b += h

    active = counts_b > 0
    if not np.any(active):
        raise ValueError("All WHAM histogram bins are empty")

    diff = bin_c[None, :] - centers[:, None]
    if periodic_period is not None and periodic_period > 0.0:
        diff -= periodic_period * np.round(diff / periodic_period)
    beta_u = 0.5 * beta * ks[:, None] * (diff * diff)

    log_n_i = np.log(n_i)
    log_c_act = np.log(counts_b[active])
    beta_u_act = beta_u[:, active]

    f_i = np.zeros(m_win, dtype=np.float64)
    converged = False
    it_done = 0
    for it in range(1, max_iter + 1):
        denom_b = _logsumexp(log_n_i[:, None] + f_i[:, None] - beta_u_act, axis=0)
        log_p_act = log_c_act - denom_b
        log_p_act -= _logsumexp(log_p_act)

        f_new = -_logsumexp(log_p_act[None, :] - beta_u_act, axis=1)
        f_new -= f_new[0]
        err = float(np.max(np.abs(f_new - f_i)))
        f_i = f_new
        it_done = it
        if err < tol:
            converged = True
            break

    denom_b = _logsumexp(log_n_i[:, None] + f_i[:, None] - beta_u_act, axis=0)
    log_p_act = log_c_act - denom_b
    log_p_act -= _logsumexp(log_p_act)

    prob = np.zeros(n_bins, dtype=np.float64)
    prob[active] = np.exp(log_p_act)
    pmf = np.full(n_bins, np.nan, dtype=np.float64)
    pmf_act = -kbt * log_p_act
    pmf_act -= float(np.min(pmf_act))
    pmf[active] = pmf_act

    return WHAMResult(
        bin_centers=bin_c,
        pmf_ev=pmf,
        pmf_kcal_mol=pmf * EV_TO_KCAL_MOL,
        probability=prob,
        window_free_energies_ev=f_i * kbt,
        window_samples=[np.asarray(s, dtype=np.float64) for s in window_samples],
        converged=converged,
        iterations=it_done,
    )


def run_steered_md(
    system: System,
    potential: PotentialBundle | str | Path | None,
    cv: CollectiveVariable | CV,
    *,
    target_start: float,
    target_end: float,
    k_spring: float = 15.0,
    steps: int = 10000,
    warmup_steps: int = 500,
    temp: float = 300.0,
    dt_fs: float = 0.5,
    tau_fs: float = 50.0,
    ensemble: str = "nvt_langevin",
    sample_every: int = 10,
    seed: int = 12345,
) -> SMDResult:
    """Execute constant-velocity Steered MD along any `CollectiveVariable` or algebraic `CV`."""
    if isinstance(cv, CollectiveVariable):
        with Simulation(
            system,
            potential,
            integrator=CSVR(temp=temp, dt_fs=dt_fs, tau_fs=tau_fs),
            seed=seed,
        ) as sim:
            if system.velocities is None and temp > 0.0:
                sim.run(steps=1, init_temp=temp)
            cr, cv_v, tgt_v, wrk_v = sim.run_cv_raw(
                cv_kind=cv.kind,
                atoms=cv.atoms,
                k_spring=k_spring,
                target_start=target_start,
                target_end=target_end,
                ensemble=ensemble,
                warmup_steps=warmup_steps,
                production_steps=steps,
                sample_every=sample_every,
                dt_fs=dt_fs,
                temp_k=temp,
                tau_fs=tau_fs,
                seed=seed,
            )
        diff = tgt_v - cv_v
        if cv.periodic_period is not None:
            diff -= cv.periodic_period * np.round(diff / cv.periodic_period)
        f_pull = k_spring * diff
        return SMDResult(
            cv_values=cv_v,
            target_values=tgt_v,
            cumulative_work_ev=wrk_v,
            pulling_force_ev_unit=f_pull,
            total_work_ev=float(cr.total_work_ev),
            total_work_kcal_mol=float(cr.total_work_ev) * EV_TO_KCAL_MOL,
            ns_per_day=float(cr.ns_per_day),
        )

    res = run_enhanced_md(
        system,
        potential,
        MovingRestraint(cv, target_start=target_start, target_end=target_end, k_spring=k_spring),
        steps=steps,
        warmup_steps=warmup_steps,
        temp=temp,
        dt_fs=dt_fs,
        tau_fs=tau_fs,
        ensemble=ensemble,
        sample_every=sample_every,
        seed=seed,
    )
    cv_v = res.cv_values[:, 0]
    tgt_v = np.linspace(target_start, target_end, cv_v.size)
    diff = tgt_v - cv_v
    if cv.is_periodic and cv.period > 0.0:
        diff -= cv.period * np.round(diff / cv.period)
    return SMDResult(
        cv_values=cv_v,
        target_values=tgt_v,
        cumulative_work_ev=np.linspace(0.0, res.total_work_ev, cv_v.size),
        pulling_force_ev_unit=k_spring * diff,
        total_work_ev=res.total_work_ev,
        total_work_kcal_mol=res.total_work_ev * EV_TO_KCAL_MOL,
        ns_per_day=res.ns_per_day,
    )


def run_umbrella_pmf(
    system: System,
    potential: PotentialBundle | str | Path | None,
    cv: CollectiveVariable | CV,
    *,
    centers: np.ndarray | list[float],
    k_spring: float = 25.0,
    warmup_steps: int = 1000,
    production_steps: int = 5000,
    temp: float = 300.0,
    dt_fs: float = 0.5,
    tau_fs: float = 50.0,
    ensemble: str = "nvt_langevin",
    sample_every: int = 5,
    n_bins: int = 40,
    seed: int = 12345,
) -> WHAMResult:
    """Run multi-window Umbrella Sampling along `centers` (any `CollectiveVariable` or `CV`) + WHAM."""
    c_arr = np.asarray(centers, dtype=np.float64).reshape(-1)
    samples: list[np.ndarray] = []

    if isinstance(cv, CollectiveVariable):
        with Simulation(
            system,
            potential,
            integrator=CSVR(temp=temp, dt_fs=dt_fs, tau_fs=tau_fs),
            seed=seed,
        ) as sim:
            if system.velocities is None and temp > 0.0:
                sim.run(steps=1, init_temp=temp)
            prev_c = float(c_arr[0])
            for idx, c_val in enumerate(c_arr):
                c_f = float(c_val)
                if idx > 0 and warmup_steps > 0:
                    sim.run_cv_raw(
                        cv_kind=cv.kind,
                        atoms=cv.atoms,
                        k_spring=k_spring,
                        target_start=prev_c,
                        target_end=c_f,
                        ensemble=ensemble,
                        warmup_steps=0,
                        production_steps=max(50, warmup_steps // 2),
                        sample_every=max(50, warmup_steps),
                        dt_fs=dt_fs,
                        temp_k=temp,
                        tau_fs=tau_fs,
                        seed=seed + 2 * idx,
                    )
                _, cv_v, _, _ = sim.run_cv_raw(
                    cv_kind=cv.kind,
                    atoms=cv.atoms,
                    k_spring=k_spring,
                    target_start=c_f,
                    target_end=c_f,
                    ensemble=ensemble,
                    warmup_steps=max(10, warmup_steps // 2) if idx > 0 else warmup_steps,
                    production_steps=production_steps,
                    sample_every=sample_every,
                    dt_fs=dt_fs,
                    temp_k=temp,
                    tau_fs=tau_fs,
                    seed=seed + 2 * idx + 1,
                )
                samples.append(cv_v)
                prev_c = c_f
        period = cv.periodic_period
    else:
        for idx, c_val in enumerate(c_arr):
            res = run_enhanced_md(
                system,
                potential,
                HarmonicRestraint(cv, centers=float(c_val), k_spring=k_spring),
                steps=production_steps,
                warmup_steps=warmup_steps,
                temp=temp,
                dt_fs=dt_fs,
                tau_fs=tau_fs,
                ensemble=ensemble,
                sample_every=sample_every,
                seed=seed + idx * 97,
            )
            samples.append(res.cv_values[:, 0])
        period = cv.period if cv.is_periodic else None

    return solve_wham_1d(
        samples,
        c_arr,
        k_spring,
        temp,
        n_bins=n_bins,
        periodic_period=period,
    )
