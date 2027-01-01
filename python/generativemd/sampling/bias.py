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

import base64
import ctypes
import json
import math
import time
import zipfile
from ctypes import POINTER, c_char_p, c_double, c_int32, c_int64, c_uint64, c_void_p
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, TypeVar, cast

import numpy as np

from ..core.simulation import CSVR, Simulation, _load_core_lib, _ptr_f64, _ptr_i32
from .cv import CV, CV_OP_DISTANCE, CVPrimitiveSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from ..core.compiler import PotentialBundle
    from ..core.distributed import DistributedContext
    from ..core.system import System

BOLTZ_EV = 8.617333262145179e-5
EV_TO_KCAL_MOL = 23.06054783061903
_MVV2E = 1.0364269656262174e-4
_BIAS_FORMAT_VERSION = 1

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


def _coerce_cvs(cvs: CV | Sequence[CV]) -> tuple[CV, ...]:
    if isinstance(cvs, CV):
        return (cvs,)
    return tuple(cvs)


def _as_1d_f64(x: float | Sequence[float] | np.ndarray, dim: int) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if arr.size == 1 and dim > 1:
        return np.full(dim, float(arr[0]), dtype=np.float64)
    if arr.size != dim:
        raise ValueError(f"Expected parameter length {dim}, got {arr.size}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _wrap_cv_diff(diff: float | np.ndarray, cv_obj: CV) -> float | np.ndarray:
    if cv_obj.is_periodic and cv_obj.period > 0.0:
        return diff - cv_obj.period * np.round(diff / cv_obj.period)
    return diff


def _encode_ndarray(arr: np.ndarray) -> dict[str, object]:
    """Encode a NumPy array losslessly (exact IEEE-754 bits) for JSON persistence."""
    dt = np.dtype(arr.dtype)
    if dt.kind == "f":
        norm_dt = np.dtype("<f8")
    elif dt.kind == "i":
        norm_dt = np.dtype("<i8")
    elif dt.kind == "b":
        norm_dt = np.dtype("?")
    else:
        norm_dt = dt
    raw = np.ascontiguousarray(arr, dtype=norm_dt)
    return {
        "__ndarray__": True,
        "dtype": norm_dt.str,
        "shape": list(raw.shape),
        "data_b64": base64.b64encode(raw.tobytes()).decode("ascii"),
    }


def _decode_ndarray(obj: Any, *, dtype: Any = np.float64) -> np.ndarray:
    """Decode an array encoded by `_encode_ndarray` (or a plain JSON list)."""
    if isinstance(obj, dict) and obj.get("__ndarray__"):
        buf = base64.b64decode(str(obj["data_b64"]).encode("ascii"))
        shape = tuple(int(s) for s in obj["shape"])
        arr = np.frombuffer(buf, dtype=np.dtype(str(obj["dtype"]))).reshape(shape)
        return np.ascontiguousarray(arr, dtype=dtype).copy()
    return np.ascontiguousarray(obj, dtype=dtype)


def _accumulate_cv_derivatives(
    cvs: Sequence[CV],
    dv_dxi: Sequence[float] | np.ndarray,
    cv_cache: dict[int, tuple[float, np.ndarray, float]],
    bias_forces: np.ndarray,
) -> float:
    """Apply chain rule `-dV/dxi * dxi/dr` to `bias_forces` and return `sum_d (dV/dxi_d)*(dxi_d/dU)`.

    Unifies geometric-CV forces and energy-CV (`CV.energy()`) force scaling in one place.
    """
    d_bias_d_u = 0.0
    for d_i, c_obj in enumerate(cvs):
        dv = float(dv_dxi[d_i])
        if dv == 0.0:
            continue
        _, grad_pos, d_du = cv_cache[id(c_obj)]
        if d_du != 0.0:
            d_bias_d_u += dv * d_du
        if grad_pos is not None:
            bias_forces -= dv * grad_pos
    return d_bias_d_u


def _eval_cv_cache(
    cvs: Sequence[CV],
    system: System,
    potential_energy_ev: float | None,
) -> dict[int, tuple[float, np.ndarray, float]]:
    cache: dict[int, tuple[float, np.ndarray, float]] = {}
    for c_obj in cvs:
        cid = id(c_obj)
        if cid not in cache:
            cache[cid] = c_obj.evaluate_with_grad_and_du(
                system, potential_energy_ev=potential_energy_ev
            )
    return cache


def _recompute_opes_zed(
    centers: np.ndarray,
    weights: np.ndarray,
    sigma: np.ndarray,
    cvs: Sequence[CV],
    sum_weights: float,
) -> float:
    """Exact OPES normalization factor `Z_n = (1/N) sum_m P_n(s_m)` matching C++ `gmd_enhanced.hpp`."""
    n_ker = int(weights.size)
    if n_ker == 0 or sum_weights <= 0.0:
        return 1.0
    d_dim = int(sigma.size)
    norm_g = 1.0
    for d in range(d_dim):
        norm_g *= 1.0 / (math.sqrt(2.0 * math.pi) * float(sigma[d]))
    # Vectorized pairwise (N, N, D) evaluation
    diff = centers[:, None, :] - centers[None, :, :]
    for d, cv_obj in enumerate(cvs):
        if cv_obj.is_periodic and cv_obj.period > 0.0:
            diff[:, :, d] -= cv_obj.period * np.round(diff[:, :, d] / cv_obj.period)
    arg = 0.5 * np.sum((diff / sigma[None, None, :]) ** 2, axis=2)
    mask = arg < 32.0
    kern = np.where(mask, np.exp(-np.minimum(arg, 32.0)), 0.0)
    pm = (kern @ weights) * norm_g
    z_acc = float(np.sum(pm / sum_weights))
    return max(z_acc / float(n_ker), 1e-12)


@dataclass(frozen=True)
class BiasEvaluation:
    """Unified bias evaluation result across geometric CVs, energy CVs, GaMD, OPES-Expanded, and PLUMED.

    The total effective force applied to the system is always
    ``F_eff = force_scale * F_0 + bias_forces_ev_ang``,
    where ``force_scale = 1.0 + d_bias_d_u`` and ``d_bias_d_u = dV_bias / dU``.
    """

    bias_energy_ev: float
    bias_forces_ev_ang: np.ndarray
    force_scale: float = 1.0
    d_bias_d_u: float = 0.0
    virial_ev: np.ndarray | None = None


_BIAS_REGISTRY: dict[str, type[BiasPotential]] = {}


_BiasT = TypeVar("_BiasT", bound="BiasPotential")


def _register_bias_type(cls: type[_BiasT]) -> type[_BiasT]:
    _BIAS_REGISTRY[cls.__name__] = cls
    return cls


# ============================================================================
# Composable Bias Potential Hierarchy (`bias = metad + walls`)
# ============================================================================
class BiasPotential:
    """Abstract base for composable enhanced-sampling biases (`b1 + b2`).

    Supports static freezing (`freeze()` / `unfreeze()` / `frozen`), lossless
    checkpoint persistence (`save(path)` / `BiasPotential.load(path)`), static
    evaluation (`evaluate(...)`), and additive composition (`b1 + b2`).
    """

    def __init__(self, *, frozen: bool = False) -> None:
        self._frozen = bool(frozen)

    @property
    def frozen(self) -> bool:
        """If True, this bias evaluates statically with zero new deposits/updates."""
        return self._frozen

    @frozen.setter
    def frozen(self, value: bool) -> None:
        self._frozen = bool(value)

    def freeze(self) -> Self:
        """Freeze this bias so subsequent MD/REMD steps evaluate it statically without deposits."""
        self._frozen = True
        return self

    def unfreeze(self) -> Self:
        """Unfreeze this bias so adaptive deposition/updates resume."""
        self._frozen = False
        return self

    def flatten(self) -> tuple[BiasPotential, ...]:
        return (self,)

    @property
    def cvs(self) -> tuple[CV, ...]:
        return ()

    @property
    def has_state(self) -> bool:
        """True if this bias carries accumulated hills/kernels/grids/statistics."""
        return False

    @property
    def is_native_cpp(self) -> bool:
        return (
            all(c.is_native_cpp for c in self.cvs)
            and not self.frozen
            and not self.has_state
        )

    def __add__(self, other: BiasPotential) -> CompositeBias:
        if not isinstance(other, BiasPotential):
            return NotImplemented
        return CompositeBias(self.flatten() + other.flatten())

    def evaluate_step(
        self,
        *,
        step: int,
        in_prod: bool,
        prod_step: int,
        total_prod_steps: int,
        system: System,
        potential_energy_ev: float | None,
        unbiased_forces: np.ndarray | None,
        temp_k: float,
        cv_cache: dict[int, tuple[float, np.ndarray, float]] | None = None,
        allow_deposit: bool = True,
        comm: DistributedContext | None = None,
    ) -> BiasEvaluation:
        """Evaluate bias energy, additive forces, and `dV/dU` force scaling for one step."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement `evaluate_step`"
        )

    def evaluate(
        self,
        system: System,
        *,
        potential_energy_ev: float | None = None,
        temp_k: float | None = None,
        step: int = 0,
    ) -> BiasEvaluation:
        """Static (non-depositing) evaluation of bias energy, forces, and force scale."""
        eff_temp = (
            float(temp_k)
            if temp_k is not None
            else float(getattr(self, "temp_k", None) or 300.0)
        )
        return self.evaluate_step(
            step=step,
            in_prod=False,
            prod_step=0,
            total_prod_steps=1,
            system=system,
            potential_energy_ev=potential_energy_ev,
            unbiased_forces=None,
            temp_k=eff_temp,
            cv_cache=None,
            allow_deposit=False,
            comm=None,
        )

    def potential(
        self,
        system: System,
        *,
        potential_energy_ev: float | None = None,
        temp_k: float | None = None,
        step: int = 0,
    ) -> float:
        """Return static scalar bias potential energy `V_bias(r, U)` [eV]."""
        return self.evaluate(
            system, potential_energy_ev=potential_energy_ev, temp_k=temp_k, step=step
        ).bias_energy_ev

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters and accumulated state to a JSON-compatible dictionary."""
        raise TypeError(
            f"{type(self).__name__} does not support checkpoint serialization"
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BiasPotential:
        """Deserialize a `BiasPotential` subclass from a dictionary produced by `to_dict()`."""
        type_name = str(data.get("type", ""))
        target_cls = _BIAS_REGISTRY.get(type_name)
        if target_cls is None:
            raise ValueError(f"Unknown serialized BiasPotential type: {type_name!r}")
        obj = target_cls._from_dict_impl(data)
        if cls is not BiasPotential and not isinstance(obj, cls):
            raise TypeError(
                f"Expected {cls.__name__} checkpoint, got {type(obj).__name__}"
            )
        return obj

    @classmethod
    def _from_dict_impl(cls, data: dict[str, Any]) -> BiasPotential:
        raise NotImplementedError(f"{cls.__name__} must implement `_from_dict_impl`")

    def save(self, path: str | Path) -> Path:
        """Save bias hyperparameters, freeze state, and accumulated hills/grids/statistics.

        Supports `.json` (default, single-file JSON with lossless IEEE-754 base64 arrays)
        and `.npz` (NumPy archive embedding the exact JSON payload).
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        payload["format_version"] = _BIAS_FORMAT_VERSION
        encoded = json.dumps(payload, indent=2, sort_keys=True)
        if out_path.suffix.lower() == ".npz":
            np.savez(out_path, gmd_bias_json=np.array(encoded))
        else:
            out_path.write_text(encoded, encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> BiasPotential:
        """Load a previously saved `BiasPotential` checkpoint (`.json` or `.npz`)."""
        in_path = Path(path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Bias checkpoint not found: {in_path}")
        if in_path.suffix.lower() == ".npz" or zipfile.is_zipfile(in_path):
            with np.load(in_path, allow_pickle=False) as arc:
                raw_json = str(arc["gmd_bias_json"].item())
        else:
            raw_json = in_path.read_text(encoding="utf-8")
        data = json.loads(raw_json)
        return cls.from_dict(data)

    def clone(self) -> Self:
        """Return an independent deep copy of this bias (including accumulated state)."""
        return cast("Self", self.from_dict(self.to_dict()))


@_register_bias_type
class CompositeBias(BiasPotential):
    """Additive composition of multiple enhanced-sampling bias potentials."""

    def __init__(
        self, components: Sequence[BiasPotential], *, frozen: bool | None = None
    ) -> None:
        super().__init__(frozen=False)
        flat: list[BiasPotential] = []
        for comp in components:
            flat.extend(comp.flatten())
        self.components = tuple(flat)
        if frozen is not None:
            for comp in self.components:
                comp.frozen = bool(frozen)

    def __len__(self) -> int:
        return len(self.components)

    def __getitem__(self, idx: int) -> BiasPotential:
        return self.components[idx]

    def __iter__(self) -> Iterator[BiasPotential]:
        return iter(self.components)

    @property
    def frozen(self) -> bool:
        return (
            all(comp.frozen for comp in self.components)
            if self.components
            else self._frozen
        )

    @frozen.setter
    def frozen(self, value: bool) -> None:
        flag = bool(value)
        self._frozen = flag
        for comp in self.components:
            comp.frozen = flag

    def freeze(self) -> Self:
        self.frozen = True
        return self

    def unfreeze(self) -> Self:
        self.frozen = False
        return self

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
    def has_state(self) -> bool:
        return any(comp.has_state for comp in self.components)

    @property
    def is_native_cpp(self) -> bool:
        return all(comp.is_native_cpp for comp in self.components)

    def evaluate_step(
        self,
        *,
        step: int,
        in_prod: bool,
        prod_step: int,
        total_prod_steps: int,
        system: System,
        potential_energy_ev: float | None,
        unbiased_forces: np.ndarray | None,
        temp_k: float,
        cv_cache: dict[int, tuple[float, np.ndarray, float]] | None = None,
        allow_deposit: bool = True,
        comm: DistributedContext | None = None,
    ) -> BiasEvaluation:
        cache = (
            cv_cache
            if cv_cache is not None
            else _eval_cv_cache(self.cvs, system, potential_energy_ev)
        )
        v_tot = 0.0
        f_tot = np.zeros_like(system.positions, dtype=np.float64)
        d_du_tot = 0.0
        vir_tot: np.ndarray | None = None
        for comp in self.components:
            ev = comp.evaluate_step(
                step=step,
                in_prod=in_prod,
                prod_step=prod_step,
                total_prod_steps=total_prod_steps,
                system=system,
                potential_energy_ev=potential_energy_ev,
                unbiased_forces=unbiased_forces,
                temp_k=temp_k,
                cv_cache=cache,
                allow_deposit=allow_deposit,
                comm=comm,
            )
            v_tot += ev.bias_energy_ev
            f_tot += ev.bias_forces_ev_ang
            d_du_tot += ev.d_bias_d_u
            if ev.virial_ev is not None:
                vir_tot = (
                    ev.virial_ev.copy() if vir_tot is None else (vir_tot + ev.virial_ev)
                )
        return BiasEvaluation(
            bias_energy_ev=float(v_tot),
            bias_forces_ev_ang=f_tot,
            force_scale=float(1.0 + d_du_tot),
            d_bias_d_u=float(d_du_tot),
            virial_ev=vir_tot,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "CompositeBias",
            "components": [comp.to_dict() for comp in self.components],
        }

    @classmethod
    def _from_dict_impl(cls, data: dict[str, Any]) -> CompositeBias:
        comps = [BiasPotential.from_dict(c) for c in data["components"]]
        # Share identical CV objects across sibling components so CompositeBias.cvs stays deduplicated
        cv_dedup: dict[str, CV] = {}
        for comp in comps:
            raw_cvs = getattr(comp, "_cvs", None)
            if isinstance(raw_cvs, tuple) and raw_cvs:
                new_cvs: list[CV] = []
                for c_obj in raw_cvs:
                    key = json.dumps(c_obj.to_dict(), sort_keys=True)
                    if key not in cv_dedup:
                        cv_dedup[key] = c_obj
                    new_cvs.append(cv_dedup[key])
                comp_mut: Any = comp
                comp_mut._cvs = tuple(new_cvs)
        return cls(comps)

    def clone(self) -> CompositeBias:
        return CompositeBias([comp.clone() for comp in self.components])


@_register_bias_type
class HarmonicRestraint(BiasPotential):
    """Static multi-dimensional harmonic umbrella restraint `0.5 * sum_d k_d * (xi_d - c_d)^2`."""

    def __init__(
        self,
        cvs: CV | Sequence[CV],
        centers: float | Sequence[float] | np.ndarray,
        k_spring: float | Sequence[float] | np.ndarray,
        *,
        frozen: bool = False,
    ) -> None:
        super().__init__(frozen=frozen)
        self._cvs = _coerce_cvs(cvs)
        d = len(self._cvs)
        self.centers = _as_1d_f64(centers, d)
        self.k_spring = _as_1d_f64(k_spring, d)

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs

    @property
    def is_native_cpp(self) -> bool:
        # HarmonicRestraint has no deposition, so `frozen` does not alter C++ semantics.
        return all(c.is_native_cpp for c in self.cvs)

    def evaluate_step(
        self,
        *,
        step: int,
        in_prod: bool,
        prod_step: int,
        total_prod_steps: int,
        system: System,
        potential_energy_ev: float | None,
        unbiased_forces: np.ndarray | None,
        temp_k: float,
        cv_cache: dict[int, tuple[float, np.ndarray, float]] | None = None,
        allow_deposit: bool = True,
        comm: DistributedContext | None = None,
    ) -> BiasEvaluation:
        cache = (
            cv_cache
            if cv_cache is not None
            else _eval_cv_cache(self._cvs, system, potential_energy_ev)
        )
        d = len(self._cvs)
        dv_dxi = np.zeros(d, dtype=np.float64)
        v_bias = 0.0
        for d_i, c_obj in enumerate(self._cvs):
            xi = cache[id(c_obj)][0]
            dxi = float(_wrap_cv_diff(xi - self.centers[d_i], c_obj))
            k = float(self.k_spring[d_i])
            v_bias += 0.5 * k * dxi * dxi
            dv_dxi[d_i] = k * dxi
        f_bias = np.zeros_like(system.positions, dtype=np.float64)
        d_du = _accumulate_cv_derivatives(self._cvs, dv_dxi, cache, f_bias)
        return BiasEvaluation(v_bias, f_bias, 1.0 + d_du, d_du)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "HarmonicRestraint",
            "frozen": bool(self._frozen),
            "cvs": [c.to_dict() for c in self._cvs],
            "centers": _encode_ndarray(self.centers),
            "k_spring": _encode_ndarray(self.k_spring),
        }

    @classmethod
    def _from_dict_impl(cls, data: dict[str, Any]) -> HarmonicRestraint:
        return cls(
            [CV.from_dict(c) for c in data["cvs"]],
            centers=_decode_ndarray(data["centers"]),
            k_spring=_decode_ndarray(data["k_spring"]),
            frozen=bool(data.get("frozen", False)),
        )


@_register_bias_type
class MovingRestraint(BiasPotential):
    """Time-dependent harmonic pulling restraint (Constant-Velocity Steered MD)."""

    def __init__(
        self,
        cvs: CV | Sequence[CV],
        target_start: float | Sequence[float] | np.ndarray,
        target_end: float | Sequence[float] | np.ndarray,
        k_spring: float | Sequence[float] | np.ndarray,
        *,
        frozen: bool = False,
        frozen_fraction: float = 0.0,
    ) -> None:
        super().__init__(frozen=frozen)
        self._cvs = _coerce_cvs(cvs)
        d = len(self._cvs)
        self.target_start = _as_1d_f64(target_start, d)
        self.target_end = _as_1d_f64(target_end, d)
        self.k_spring = _as_1d_f64(k_spring, d)
        self.frozen_fraction = float(frozen_fraction)
        self.cumulative_work_ev = 0.0

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs

    def evaluate_step(
        self,
        *,
        step: int,
        in_prod: bool,
        prod_step: int,
        total_prod_steps: int,
        system: System,
        potential_energy_ev: float | None,
        unbiased_forces: np.ndarray | None,
        temp_k: float,
        cv_cache: dict[int, tuple[float, np.ndarray, float]] | None = None,
        allow_deposit: bool = True,
        comm: DistributedContext | None = None,
    ) -> BiasEvaluation:
        cache = (
            cv_cache
            if cv_cache is not None
            else _eval_cv_cache(self._cvs, system, potential_energy_ev)
        )
        if self._frozen or not allow_deposit:
            frac = self.frozen_fraction
            d_frac = 0.0
        else:
            frac = (
                float(prod_step) / float(total_prod_steps)
                if (in_prod and total_prod_steps > 0)
                else 0.0
            )
            d_frac = (
                1.0 / float(total_prod_steps)
                if (in_prod and total_prod_steps > 0)
                else 0.0
            )
            self.frozen_fraction = frac
        d = len(self._cvs)
        dv_dxi = np.zeros(d, dtype=np.float64)
        v_bias = 0.0
        for d_i, c_obj in enumerate(self._cvs):
            xi = cache[id(c_obj)][0]
            span = float(self.target_end[d_i] - self.target_start[d_i])
            tgt = float(self.target_start[d_i]) + frac * span
            dxi = float(_wrap_cv_diff(xi - tgt, c_obj))
            k = float(self.k_spring[d_i])
            v_bias += 0.5 * k * dxi * dxi
            dv_dxi[d_i] = k * dxi
            if allow_deposit and not self._frozen and d_frac != 0.0:
                self.cumulative_work_ev -= dv_dxi[d_i] * (d_frac * span)
        f_bias = np.zeros_like(system.positions, dtype=np.float64)
        d_du = _accumulate_cv_derivatives(self._cvs, dv_dxi, cache, f_bias)
        return BiasEvaluation(v_bias, f_bias, 1.0 + d_du, d_du)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "MovingRestraint",
            "frozen": bool(self._frozen),
            "frozen_fraction": float(self.frozen_fraction),
            "cumulative_work_ev": float(self.cumulative_work_ev),
            "cvs": [c.to_dict() for c in self._cvs],
            "target_start": _encode_ndarray(self.target_start),
            "target_end": _encode_ndarray(self.target_end),
            "k_spring": _encode_ndarray(self.k_spring),
        }

    @classmethod
    def _from_dict_impl(cls, data: dict[str, Any]) -> MovingRestraint:
        obj = cls(
            [CV.from_dict(c) for c in data["cvs"]],
            target_start=_decode_ndarray(data["target_start"]),
            target_end=_decode_ndarray(data["target_end"]),
            k_spring=_decode_ndarray(data["k_spring"]),
            frozen=bool(data.get("frozen", False)),
            frozen_fraction=float(data.get("frozen_fraction", 0.0)),
        )
        obj.cumulative_work_ev = float(data.get("cumulative_work_ev", 0.0))
        return obj


@_register_bias_type
class FlatBottomWall(BiasPotential):
    """Lower and/or upper half-harmonic phase-space confining walls."""

    def __init__(
        self,
        cvs: CV | Sequence[CV],
        k_spring: float | Sequence[float] | np.ndarray,
        *,
        lower: float | Sequence[float] | np.ndarray | None = None,
        upper: float | Sequence[float] | np.ndarray | None = None,
        frozen: bool = False,
    ) -> None:
        super().__init__(frozen=frozen)
        self._cvs = _coerce_cvs(cvs)
        d = len(self._cvs)
        self.k_spring = _as_1d_f64(k_spring, d)
        self.lower = _as_1d_f64(lower, d) if lower is not None else np.full(d, -1e30)
        self.upper = _as_1d_f64(upper, d) if upper is not None else np.full(d, +1e30)

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs

    @property
    def is_native_cpp(self) -> bool:
        return all(c.is_native_cpp for c in self.cvs)

    def evaluate_step(
        self,
        *,
        step: int,
        in_prod: bool,
        prod_step: int,
        total_prod_steps: int,
        system: System,
        potential_energy_ev: float | None,
        unbiased_forces: np.ndarray | None,
        temp_k: float,
        cv_cache: dict[int, tuple[float, np.ndarray, float]] | None = None,
        allow_deposit: bool = True,
        comm: DistributedContext | None = None,
    ) -> BiasEvaluation:
        cache = (
            cv_cache
            if cv_cache is not None
            else _eval_cv_cache(self._cvs, system, potential_energy_ev)
        )
        d = len(self._cvs)
        dv_dxi = np.zeros(d, dtype=np.float64)
        v_bias = 0.0
        for d_i, c_obj in enumerate(self._cvs):
            xi = cache[id(c_obj)][0]
            k = float(self.k_spring[d_i])
            if xi < float(self.lower[d_i]):
                diff = xi - float(self.lower[d_i])
                v_bias += 0.5 * k * diff * diff
                dv_dxi[d_i] += k * diff
            if xi > float(self.upper[d_i]):
                diff = xi - float(self.upper[d_i])
                v_bias += 0.5 * k * diff * diff
                dv_dxi[d_i] += k * diff
        f_bias = np.zeros_like(system.positions, dtype=np.float64)
        d_du = _accumulate_cv_derivatives(self._cvs, dv_dxi, cache, f_bias)
        return BiasEvaluation(v_bias, f_bias, 1.0 + d_du, d_du)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "FlatBottomWall",
            "frozen": bool(self._frozen),
            "cvs": [c.to_dict() for c in self._cvs],
            "k_spring": _encode_ndarray(self.k_spring),
            "lower": _encode_ndarray(self.lower),
            "upper": _encode_ndarray(self.upper),
        }

    @classmethod
    def _from_dict_impl(cls, data: dict[str, Any]) -> FlatBottomWall:
        return cls(
            [CV.from_dict(c) for c in data["cvs"]],
            k_spring=_decode_ndarray(data["k_spring"]),
            lower=_decode_ndarray(data["lower"]),
            upper=_decode_ndarray(data["upper"]),
            frozen=bool(data.get("frozen", False)),
        )


@_register_bias_type
class Metadynamics(BiasPotential):
    """1D..ND Standard (`bias_factor=None`) or Well-Tempered (`bias_factor > 1`) Metadynamics."""

    def __init__(
        self,
        cvs: CV | Sequence[CV],
        sigma: float | Sequence[float] | np.ndarray,
        height_ev: float = 0.02,
        *,
        bias_factor: float | None = None,
        pace_steps: int = 50,
        frozen: bool = False,
    ) -> None:
        super().__init__(frozen=frozen)
        self._cvs = _coerce_cvs(cvs)
        d = len(self._cvs)
        self.sigma = _as_1d_f64(sigma, d)
        self.height_ev = float(height_ev)
        self.bias_factor = float(bias_factor) if bias_factor is not None else 0.0
        self.pace_steps = max(1, int(pace_steps))
        self.kernel_centers: np.ndarray = np.zeros((0, d), dtype=np.float64)
        self.kernel_heights: np.ndarray = np.zeros(0, dtype=np.float64)
        self.temp_k: float | None = None

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs

    @property
    def has_state(self) -> bool:
        return int(self.kernel_heights.size) > 0

    def _deposit_hills(
        self, centers_list: list[np.ndarray], heights_list: list[float]
    ) -> None:
        d = len(self._cvs)
        new_c = np.asarray(centers_list, dtype=np.float64).reshape(-1, d)
        new_h = np.asarray(heights_list, dtype=np.float64).reshape(-1)
        if self.kernel_heights.size == 0:
            self.kernel_centers = new_c
            self.kernel_heights = new_h
        else:
            self.kernel_centers = np.vstack([self.kernel_centers, new_c])
            self.kernel_heights = np.concatenate([self.kernel_heights, new_h])

    def evaluate_step(
        self,
        *,
        step: int,
        in_prod: bool,
        prod_step: int,
        total_prod_steps: int,
        system: System,
        potential_energy_ev: float | None,
        unbiased_forces: np.ndarray | None,
        temp_k: float,
        cv_cache: dict[int, tuple[float, np.ndarray, float]] | None = None,
        allow_deposit: bool = True,
        comm: DistributedContext | None = None,
    ) -> BiasEvaluation:
        self.temp_k = float(temp_k)
        cache = (
            cv_cache
            if cv_cache is not None
            else _eval_cv_cache(self._cvs, system, potential_energy_ev)
        )
        d = len(self._cvs)
        xi_vec = np.array([cache[id(c)][0] for c in self._cvs], dtype=np.float64)
        v_meta = 0.0
        dv_dxi = np.zeros(d, dtype=np.float64)

        if self.kernel_heights.size > 0:
            diff = xi_vec[None, :] - self.kernel_centers
            for d_i, c_obj in enumerate(self._cvs):
                if c_obj.is_periodic and c_obj.period > 0.0:
                    diff[:, d_i] -= c_obj.period * np.round(diff[:, d_i] / c_obj.period)
            inv_s = 1.0 / self.sigma
            arg = 0.5 * np.sum((diff * inv_s[None, :]) ** 2, axis=1)
            mask = arg < 32.0
            if np.any(mask):
                g_val = self.kernel_heights[mask] * np.exp(-arg[mask])
                v_meta = float(np.sum(g_val))
                dv_dxi = -np.sum(
                    g_val[:, None] * diff[mask] * (inv_s * inv_s)[None, :],
                    axis=0,
                )

        if (
            allow_deposit
            and not self._frozen
            and in_prod
            and prod_step > 0
            and (prod_step % self.pace_steps == 0)
        ):
            kbt = max(BOLTZ_EV * max(float(temp_k), 1.0), 1e-8)
            h_now = self.height_ev
            if self.bias_factor > 1.0:
                h_now *= math.exp(-v_meta / (kbt * (self.bias_factor - 1.0)))
            if comm is not None and int(getattr(comm, "size", 1)) > 1:
                pkt = np.concatenate([xi_vec, [h_now]])
                all_pkts = comm.allgather(pkt)
                self._deposit_hills(
                    [all_pkts[w, :d] for w in range(all_pkts.shape[0])],
                    [float(all_pkts[w, d]) for w in range(all_pkts.shape[0])],
                )
                v_meta += float(all_pkts[int(getattr(comm, "rank", 0)), d])
            else:
                self._deposit_hills([xi_vec], [h_now])
                v_meta += h_now

        f_bias = np.zeros_like(system.positions, dtype=np.float64)
        d_du = _accumulate_cv_derivatives(self._cvs, dv_dxi, cache, f_bias)
        return BiasEvaluation(v_meta, f_bias, 1.0 + d_du, d_du)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "frozen": bool(self._frozen),
            "cvs": [c.to_dict() for c in self._cvs],
            "sigma": _encode_ndarray(self.sigma),
            "height_ev": float(self.height_ev),
            "bias_factor": float(self.bias_factor),
            "pace_steps": int(self.pace_steps),
            "temp_k": self.temp_k,
            "kernel_centers": _encode_ndarray(self.kernel_centers),
            "kernel_heights": _encode_ndarray(self.kernel_heights),
        }

    @classmethod
    def _from_dict_impl(cls, data: dict[str, Any]) -> Metadynamics:
        bf_raw = float(data.get("bias_factor", 0.0))
        bf: float | None = bf_raw if bf_raw > 0.0 else None
        cvs = [CV.from_dict(c) for c in data["cvs"]]
        if cls is WellTemperedMetadynamics:
            obj: Metadynamics = WellTemperedMetadynamics(
                cvs,
                sigma=_decode_ndarray(data["sigma"]),
                height_ev=float(data["height_ev"]),
                bias_factor=bf if bf is not None else 10.0,
                pace_steps=int(data["pace_steps"]),
                frozen=bool(data.get("frozen", False)),
            )
        else:
            obj = cls(
                cvs,
                sigma=_decode_ndarray(data["sigma"]),
                height_ev=float(data["height_ev"]),
                bias_factor=bf,
                pace_steps=int(data["pace_steps"]),
                frozen=bool(data.get("frozen", False)),
            )
        obj.temp_k = float(data["temp_k"]) if data.get("temp_k") is not None else None
        d = len(cvs)
        obj.kernel_centers = _decode_ndarray(
            data.get("kernel_centers", np.zeros((0, d)))
        ).reshape(-1, d)
        obj.kernel_heights = _decode_ndarray(
            data.get("kernel_heights", np.zeros(0))
        ).reshape(-1)
        return obj


@_register_bias_type
class WellTemperedMetadynamics(Metadynamics):
    """Convenience constructor for Barducci-Bussi-Parrinello Well-Tempered Metadynamics."""

    def __init__(
        self,
        cvs: CV | Sequence[CV],
        sigma: float | Sequence[float] | np.ndarray,
        height_ev: float = 0.02,
        *,
        bias_factor: float = 10.0,
        pace_steps: int = 50,
        frozen: bool = False,
    ) -> None:
        if bias_factor <= 1.0:
            raise ValueError("Well-Tempered Metadynamics requires `bias_factor > 1.0`")
        super().__init__(
            cvs,
            sigma,
            height_ev=height_ev,
            bias_factor=bias_factor,
            pace_steps=pace_steps,
            frozen=frozen,
        )


@_register_bias_type
class OPES(BiasPotential):
    """On-the-fly Probability Enhanced Sampling (Invernizzi & Parrinello, J. Phys. Chem. Lett. 2020)."""

    def __init__(
        self,
        cvs: CV | Sequence[CV],
        sigma: float | Sequence[float] | np.ndarray,
        barrier_ev: float,
        *,
        bias_factor: float | None = None,
        pace_steps: int = 50,
        frozen: bool = False,
    ) -> None:
        super().__init__(frozen=frozen)
        self._cvs = _coerce_cvs(cvs)
        d = len(self._cvs)
        self.sigma = _as_1d_f64(sigma, d)
        self.barrier_ev = float(barrier_ev)
        self.bias_factor = float(bias_factor) if bias_factor is not None else 0.0
        self.pace_steps = max(1, int(pace_steps))
        self.kernel_centers: np.ndarray = np.zeros((0, d), dtype=np.float64)
        self.kernel_heights: np.ndarray = np.zeros(
            0, dtype=np.float64
        )  # OPES weights w_k
        self.opes_sum_weights: float = 0.0
        self.opes_zed: float = 1.0
        self.temp_k: float | None = None

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs

    @property
    def has_state(self) -> bool:
        return int(self.kernel_heights.size) > 0

    def evaluate_step(
        self,
        *,
        step: int,
        in_prod: bool,
        prod_step: int,
        total_prod_steps: int,
        system: System,
        potential_energy_ev: float | None,
        unbiased_forces: np.ndarray | None,
        temp_k: float,
        cv_cache: dict[int, tuple[float, np.ndarray, float]] | None = None,
        allow_deposit: bool = True,
        comm: DistributedContext | None = None,
    ) -> BiasEvaluation:
        self.temp_k = float(temp_k)
        cache = (
            cv_cache
            if cv_cache is not None
            else _eval_cv_cache(self._cvs, system, potential_energy_ev)
        )
        d = len(self._cvs)
        xi_vec = np.array([cache[id(c)][0] for c in self._cvs], dtype=np.float64)
        kbt = max(BOLTZ_EV * max(float(temp_k), 1.0), 1e-8)
        gamma = (
            self.bias_factor
            if self.bias_factor > 1.0
            else max(2.0, self.barrier_ev / kbt)
        )
        pref = (1.0 - 1.0 / gamma) * kbt
        eps_reg = math.exp(-self.barrier_ev / max(pref, 1e-8))
        norm_g = 1.0
        for d_i in range(d):
            norm_g *= 1.0 / (math.sqrt(2.0 * math.pi) * float(self.sigma[d_i]))

        v_opes = 0.0
        dv_dxi = np.zeros(d, dtype=np.float64)
        if self.kernel_heights.size > 0 and self.opes_sum_weights > 0.0:
            diff = xi_vec[None, :] - self.kernel_centers
            for d_i, c_obj in enumerate(self._cvs):
                if c_obj.is_periodic and c_obj.period > 0.0:
                    diff[:, d_i] -= c_obj.period * np.round(diff[:, d_i] / c_obj.period)
            inv_s = 1.0 / self.sigma
            arg = 0.5 * np.sum((diff * inv_s[None, :]) ** 2, axis=1)
            mask = arg < 32.0
            p_sum = 0.0
            dp_dxi = np.zeros(d, dtype=np.float64)
            if np.any(mask):
                g_val = self.kernel_heights[mask] * norm_g * np.exp(-arg[mask])
                p_sum = float(np.sum(g_val))
                dp_dxi = -np.sum(
                    g_val[:, None] * diff[mask] * (inv_s * inv_s)[None, :],
                    axis=0,
                )
            inv_wz = 1.0 / (self.opes_sum_weights * max(self.opes_zed, 1e-12))
            denom = p_sum * inv_wz + eps_reg
            v_opes = pref * math.log(max(denom, 1e-300))
            dv_dxi = pref * (dp_dxi * inv_wz) / denom

        if (
            allow_deposit
            and not self._frozen
            and in_prod
            and prod_step > 0
            and (prod_step % self.pace_steps == 0)
        ):
            w_k = math.exp(min(v_opes / kbt, 50.0))
            if comm is not None and int(getattr(comm, "size", 1)) > 1:
                pkt = np.concatenate([xi_vec, [w_k]])
                all_pkts = comm.allgather(pkt)
                new_c = all_pkts[:, :d]
                new_w = all_pkts[:, d]
            else:
                new_c = xi_vec.reshape(1, d)
                new_w = np.array([w_k], dtype=np.float64)
            if self.kernel_heights.size == 0:
                self.kernel_centers = np.ascontiguousarray(new_c, dtype=np.float64)
                self.kernel_heights = np.ascontiguousarray(new_w, dtype=np.float64)
            else:
                self.kernel_centers = np.vstack([self.kernel_centers, new_c])
                self.kernel_heights = np.concatenate([self.kernel_heights, new_w])
            self.opes_sum_weights = float(np.sum(self.kernel_heights))
            self.opes_zed = _recompute_opes_zed(
                self.kernel_centers,
                self.kernel_heights,
                self.sigma,
                self._cvs,
                self.opes_sum_weights,
            )

        f_bias = np.zeros_like(system.positions, dtype=np.float64)
        d_du = _accumulate_cv_derivatives(self._cvs, dv_dxi, cache, f_bias)
        return BiasEvaluation(v_opes, f_bias, 1.0 + d_du, d_du)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "OPES",
            "frozen": bool(self._frozen),
            "cvs": [c.to_dict() for c in self._cvs],
            "sigma": _encode_ndarray(self.sigma),
            "barrier_ev": float(self.barrier_ev),
            "bias_factor": float(self.bias_factor),
            "pace_steps": int(self.pace_steps),
            "temp_k": self.temp_k,
            "kernel_centers": _encode_ndarray(self.kernel_centers),
            "kernel_heights": _encode_ndarray(self.kernel_heights),
            "opes_sum_weights": float(self.opes_sum_weights),
            "opes_zed": float(self.opes_zed),
        }

    @classmethod
    def _from_dict_impl(cls, data: dict[str, Any]) -> OPES:
        bf_raw = float(data.get("bias_factor", 0.0))
        cvs = [CV.from_dict(c) for c in data["cvs"]]
        obj = cls(
            cvs,
            sigma=_decode_ndarray(data["sigma"]),
            barrier_ev=float(data["barrier_ev"]),
            bias_factor=bf_raw if bf_raw > 0.0 else None,
            pace_steps=int(data["pace_steps"]),
            frozen=bool(data.get("frozen", False)),
        )
        obj.temp_k = float(data["temp_k"]) if data.get("temp_k") is not None else None
        d = len(cvs)
        obj.kernel_centers = _decode_ndarray(
            data.get("kernel_centers", np.zeros((0, d)))
        ).reshape(-1, d)
        obj.kernel_heights = _decode_ndarray(
            data.get("kernel_heights", np.zeros(0))
        ).reshape(-1)
        obj.opes_sum_weights = float(
            data.get("opes_sum_weights", float(np.sum(obj.kernel_heights)))
        )
        obj.opes_zed = float(data.get("opes_zed", 1.0))
        return obj


@_register_bias_type
class OPESExpanded(BiasPotential):
    """OPES-Expanded target distribution sampling (Invernizzi, Piaggi & Parrinello, PRX 2020).

    Samples an expanded target distribution defined by `K` dimensionless expansion potentials
    `Delta u_k(r, U)` with exact log-space iterative `Delta F_k` estimation:

        V(r, U) = -(1 / beta_0) * ln( (1 / K) * sum_{k=1}^K exp(Delta F_k - Delta u_k(r, U)) )

    Supports arbitrary expansion lists (thermal, umbrella, joint multithermal-multiumbrella,
    or custom callables), exact analytical force scaling `(1 + dV/dU)`, exact CV gradients
    `dV/ds`, effective sample size `n_eff`, canonical reweighting weights `exp(beta_0 * V)`,
    and lossless `save()` / `load()` / `freeze()` persistence.
    """

    def __init__(
        self,
        expansions: Sequence[dict[str, Any]]
        | Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]],
        *,
        temp_k: float = 300.0,
        cvs: CV | Sequence[CV] = (),
        pace_steps: int = 50,
        initial_delta_f: Sequence[float] | np.ndarray | None = None,
        frozen: bool = False,
    ) -> None:
        super().__init__(frozen=frozen)
        self.temp_k = float(temp_k)
        if self.temp_k <= 0.0:
            raise ValueError("OPESExpanded requires strictly positive `temp_k`")
        self._cvs = _coerce_cvs(cvs) if cvs else ()
        self.pace_steps = max(1, int(pace_steps))

        self._custom_expansion_fn: (
            Callable[
                [System, np.ndarray, float], tuple[np.ndarray, np.ndarray, np.ndarray]
            ]
            | None
        ) = None
        self._state_temps_k: np.ndarray | None = None
        self._state_centers: np.ndarray | None = None
        self._state_sigmas: np.ndarray | None = None
        self._u_ref: float | None = None

        if callable(expansions):
            self._custom_expansion_fn = cast(
                "Callable[[System, np.ndarray, float], tuple[np.ndarray, np.ndarray, np.ndarray]]",
                expansions,
            )
            if initial_delta_f is None:
                raise ValueError(
                    "Callable `expansions` requires `initial_delta_f` (or length-K zeros) to specify n_states"
                )
            k_cnt = int(np.asarray(initial_delta_f).size)
        else:
            exp_list = list(expansions)
            k_cnt = len(exp_list)
            if k_cnt < 1:
                raise ValueError("OPESExpanded requires at least 1 expansion state")
            has_t = any("temp_k" in e and e["temp_k"] is not None for e in exp_list)
            has_u = any("center" in e and e["center"] is not None for e in exp_list)
            if has_t:
                self._state_temps_k = np.array(
                    [float(e.get("temp_k", self.temp_k)) for e in exp_list],
                    dtype=np.float64,
                )
                if np.any(self._state_temps_k <= 0.0):
                    raise ValueError(
                        "All expansion temperatures must be strictly positive"
                    )
            if has_u:
                d_cv = len(self._cvs)
                if d_cv == 0:
                    raise ValueError(
                        "Umbrella expansion states require non-empty `cvs`"
                    )
                self._state_centers = np.vstack(
                    [_as_1d_f64(e["center"], d_cv) for e in exp_list]
                )
                self._state_sigmas = np.vstack(
                    [_as_1d_f64(e["sigma"], d_cv) for e in exp_list]
                )
                if np.any(self._state_sigmas <= 0.0):
                    raise ValueError(
                        "All umbrella expansion widths `sigma` must be positive"
                    )
            if not has_t and not has_u:
                raise ValueError(
                    "Each expansion dict must specify `'temp_k'` and/or `'center'` + `'sigma'`"
                )

        self._n_states = k_cnt
        if initial_delta_f is not None:
            df0 = np.asarray(initial_delta_f, dtype=np.float64).reshape(k_cnt).copy()
            self._initialized = True
        else:
            df0 = np.zeros(k_cnt, dtype=np.float64)
            self._initialized = False

        # PRX 2020 log-space running sums with unit pseudo-count prior (prevents unvisited
        # high-barrier states from creating diverging initial forces, while vanishing as O(1/n)).
        self.delta_f: np.ndarray = df0
        self._log_sum_w: float = 0.0
        self._log_sum_k: np.ndarray = -df0.copy()
        self._log_sample_w: float = -math.inf
        self._log_sample_w2: float = -math.inf
        self.n_updates: int = 0

    @classmethod
    def multithermal_multiumbrella(
        cls,
        cvs: CV | Sequence[CV],
        centers: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
        sigma: float | Sequence[float] | np.ndarray,
        temp_ref: float,
        temp_min: float,
        temp_max: float,
        *,
        n_temp_steps: int = 6,
        temperatures: Sequence[float] | None = None,
        pace_steps: int = 50,
        frozen: bool = False,
    ) -> OPESExpanded:
        """Build a joint Multithermal-Multiumbrella expanded ensemble (Cartesian product of T x umbrellas)."""
        cv_tuple = _coerce_cvs(cvs)
        d = len(cv_tuple)
        c_arr = np.asarray(centers, dtype=np.float64)
        if c_arr.ndim == 1:
            c_arr = c_arr.reshape(-1, d)
        if c_arr.shape[1] != d:
            raise ValueError(f"Expected centers shape (K, {d}), got {c_arr.shape}")
        sig_arr = (
            _as_1d_f64(sigma, d)
            if np.asarray(sigma).ndim <= 1
            else np.asarray(sigma, dtype=np.float64)
        )
        temps = (
            np.asarray(temperatures, dtype=np.float64).reshape(-1)
            if temperatures is not None
            else np.geomspace(
                float(temp_min), float(temp_max), max(2, int(n_temp_steps))
            )
        )
        exps: list[dict[str, Any]] = []
        for t_k in temps:
            for u_idx in range(c_arr.shape[0]):
                sig_u = sig_arr[u_idx] if sig_arr.ndim == 2 else sig_arr
                exps.append(
                    {"temp_k": float(t_k), "center": c_arr[u_idx], "sigma": sig_u}
                )
        return cls(
            exps,
            temp_k=float(temp_ref),
            cvs=cv_tuple,
            pace_steps=pace_steps,
            frozen=frozen,
        )

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs

    @property
    def is_native_cpp(self) -> bool:
        return False

    @property
    def has_state(self) -> bool:
        return self.n_updates > 0 or self._initialized

    @property
    def n_states(self) -> int:
        return self._n_states

    @property
    def beta_ref(self) -> float:
        return 1.0 / max(BOLTZ_EV * self.temp_k, 1e-12)

    @property
    def delta_f_ev(self) -> np.ndarray:
        """Dimensionless free-energy differences converted to `eV` (`Delta F_k / beta_ref`)."""
        return self.delta_f / self.beta_ref

    @property
    def n_eff(self) -> float:
        """Effective sample size `N_eff = (sum_t w_t)^2 / (sum_t w_t^2)` of deposited weights."""
        if self.n_updates <= 0 or not math.isfinite(self._log_sample_w):
            return 0.0
        return float(math.exp(2.0 * self._log_sample_w - self._log_sample_w2))

    def reweighting_weights(
        self,
        bias_ev: np.ndarray,
        *,
        temp_k: float | None = None,
        normalize: bool = True,
    ) -> np.ndarray:
        """Compute exact canonical reweighting weights `w(t) = exp(beta_ref * V(r_t, U_t))`."""
        vb = np.asarray(bias_ev, dtype=np.float64).reshape(-1)
        beta = 1.0 / (BOLTZ_EV * float(temp_k if temp_k is not None else self.temp_k))
        log_w = beta * vb
        log_w -= float(np.max(log_w))
        w = np.exp(np.clip(log_w, -700.0, 0.0))
        if normalize and float(np.sum(w)) > 0.0:
            w /= float(np.sum(w))
        return w

    def reweight_to_temperature(
        self,
        potential_energy_ev: np.ndarray,
        bias_ev: np.ndarray,
        target_temp_k: float,
        *,
        normalize: bool = True,
    ) -> np.ndarray:
        """Exact Boltzmann reweighting weights `w_T(t) ~ exp(beta_0*V_t - (beta_T - beta_0)*U_t)`."""
        u = np.asarray(potential_energy_ev, dtype=np.float64).reshape(-1)
        vb = np.asarray(bias_ev, dtype=np.float64).reshape(-1)
        beta_0 = self.beta_ref
        beta_t = 1.0 / (BOLTZ_EV * float(target_temp_k))
        log_w = beta_0 * vb - (beta_t - beta_0) * u
        log_w -= float(np.max(log_w))
        w = np.exp(np.clip(log_w, -700.0, 0.0))
        if normalize and float(np.sum(w)) > 0.0:
            w /= float(np.sum(w))
        return w

    def _compute_expansions(
        self,
        system: System,
        cv_vals: np.ndarray,
        potential_energy_ev: float | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(du_K, ddu_dcv_KD, ddu_du_K)` for all `K` expanded states."""
        k_cnt = self._n_states
        d_cv = len(self._cvs)
        if self._custom_expansion_fn is not None:
            u_val = (
                float(potential_energy_ev) if potential_energy_ev is not None else 0.0
            )
            du, ddu_dcv, ddu_du = self._custom_expansion_fn(system, cv_vals, u_val)
            return (
                np.asarray(du, dtype=np.float64).reshape(k_cnt),
                np.asarray(ddu_dcv, dtype=np.float64).reshape(k_cnt, d_cv),
                np.asarray(ddu_du, dtype=np.float64).reshape(k_cnt),
            )

        du = np.zeros(k_cnt, dtype=np.float64)
        ddu_dcv = np.zeros((k_cnt, d_cv), dtype=np.float64)
        ddu_du = np.zeros(k_cnt, dtype=np.float64)

        if self._state_temps_k is not None:
            if potential_energy_ev is None:
                raise ValueError("Thermal OPESExpanded requires `potential_energy_ev`")
            u_ref = (
                self._u_ref if self._u_ref is not None else float(potential_energy_ev)
            )
            betas_k = 1.0 / (BOLTZ_EV * self._state_temps_k)
            dbeta = betas_k - self.beta_ref
            du += dbeta * (float(potential_energy_ev) - u_ref)
            ddu_du += dbeta

        if self._state_centers is not None and self._state_sigmas is not None:
            diff = cv_vals[None, :] - self._state_centers
            for d_i, c_obj in enumerate(self._cvs):
                if c_obj.is_periodic and c_obj.period > 0.0:
                    diff[:, d_i] -= c_obj.period * np.round(diff[:, d_i] / c_obj.period)
            inv_s2 = 1.0 / (self._state_sigmas * self._state_sigmas)
            du += 0.5 * np.sum((diff * diff) * inv_s2, axis=1)
            ddu_dcv += diff * inv_s2

        return du, ddu_dcv, ddu_du

    def _eval_v_and_derivs(
        self, du: np.ndarray, ddu_dcv: np.ndarray, ddu_du: np.ndarray
    ) -> tuple[float, np.ndarray, float]:
        beta_0 = self.beta_ref
        a_k = self.delta_f - du
        a_max = float(np.max(a_k))
        exp_a = np.exp(a_k - a_max)
        sum_exp = float(np.sum(exp_a))
        lse = a_max + math.log(sum_exp)
        v_bias = -(lse - math.log(float(self._n_states))) / beta_0
        p_k = exp_a / sum_exp
        dv_dcv = (
            (p_k @ ddu_dcv) / beta_0
            if ddu_dcv.shape[1] > 0
            else np.zeros(0, dtype=np.float64)
        )
        dv_du = float(np.dot(p_k, ddu_du)) / beta_0
        return v_bias, dv_dcv, dv_du

    def evaluate_step(
        self,
        *,
        step: int,
        in_prod: bool,
        prod_step: int,
        total_prod_steps: int,
        system: System,
        potential_energy_ev: float | None,
        unbiased_forces: np.ndarray | None,
        temp_k: float,
        cv_cache: dict[int, tuple[float, np.ndarray, float]] | None = None,
        allow_deposit: bool = True,
        comm: DistributedContext | None = None,
    ) -> BiasEvaluation:
        cache = (
            cv_cache
            if cv_cache is not None
            else _eval_cv_cache(self._cvs, system, potential_energy_ev)
        )
        cv_vals = np.array([cache[id(c)][0] for c in self._cvs], dtype=np.float64)
        f_bias = np.zeros_like(system.positions, dtype=np.float64)

        v_bias = 0.0
        dv_dcv = np.zeros(len(self._cvs), dtype=np.float64)
        dv_du_direct = 0.0

        # Evaluate current bias if already initialized (from prior updates or user initial_delta_f)
        du_cur: np.ndarray | None = None
        if self._initialized or self.n_updates > 0:
            du_cur, ddu_dcv, ddu_du = self._compute_expansions(
                system, cv_vals, potential_energy_ev
            )
            v_bias, dv_dcv, dv_du_direct = self._eval_v_and_derivs(
                du_cur, ddu_dcv, ddu_du
            )

        # Iterative log-space Delta F_k update (Invernizzi, Piaggi & Parrinello, PRX 2020)
        if (
            allow_deposit
            and not self._frozen
            and in_prod
            and prod_step > 0
            and (prod_step % self.pace_steps == 0)
        ):
            if self._state_temps_k is not None and self._u_ref is None:
                if potential_energy_ev is None:
                    raise ValueError(
                        "Thermal OPESExpanded requires `potential_energy_ev`"
                    )
                self._u_ref = float(potential_energy_ev)
            if du_cur is None:
                du_cur, _, _ = self._compute_expansions(
                    system, cv_vals, potential_energy_ev
                )

            log_w = self.beta_ref * v_bias
            if comm is not None and int(getattr(comm, "size", 1)) > 1:
                pkt = np.concatenate([[log_w], du_cur])
                all_pkts = comm.allgather(pkt)
                for w_i in range(all_pkts.shape[0]):
                    lw_i = float(all_pkts[w_i, 0])
                    du_i = all_pkts[w_i, 1:]
                    self._log_sum_w = float(np.logaddexp(self._log_sum_w, lw_i))
                    self._log_sum_k = np.logaddexp(self._log_sum_k, lw_i - du_i)
                    self._log_sample_w = float(np.logaddexp(self._log_sample_w, lw_i))
                    self._log_sample_w2 = float(
                        np.logaddexp(self._log_sample_w2, 2.0 * lw_i)
                    )
                    self.n_updates += 1
            else:
                self._log_sum_w = float(np.logaddexp(self._log_sum_w, log_w))
                self._log_sum_k = np.logaddexp(self._log_sum_k, log_w - du_cur)
                self._log_sample_w = float(np.logaddexp(self._log_sample_w, log_w))
                self._log_sample_w2 = float(
                    np.logaddexp(self._log_sample_w2, 2.0 * log_w)
                )
                self.n_updates += 1
            self.delta_f = self._log_sum_w - self._log_sum_k
            self._initialized = True

        d_du_from_cvs = _accumulate_cv_derivatives(self._cvs, dv_dcv, cache, f_bias)
        d_du_tot = dv_du_direct + d_du_from_cvs
        return BiasEvaluation(v_bias, f_bias, 1.0 + d_du_tot, d_du_tot)

    def _base_state_dict(self) -> dict[str, Any]:
        if self._custom_expansion_fn is not None:
            raise TypeError(
                "Cannot serialize OPESExpanded backed by a Python callable expansion"
            )
        return {
            "type": type(self).__name__,
            "frozen": bool(self._frozen),
            "temp_k": float(self.temp_k),
            "pace_steps": int(self.pace_steps),
            "cvs": [c.to_dict() for c in self._cvs],
            "state_temps_k": (
                _encode_ndarray(self._state_temps_k)
                if self._state_temps_k is not None
                else None
            ),
            "state_centers": (
                _encode_ndarray(self._state_centers)
                if self._state_centers is not None
                else None
            ),
            "state_sigmas": (
                _encode_ndarray(self._state_sigmas)
                if self._state_sigmas is not None
                else None
            ),
            "u_ref": self._u_ref,
            "initialized": bool(self._initialized),
            "delta_f": _encode_ndarray(self.delta_f),
            "log_sum_w": float(self._log_sum_w),
            "log_sum_k": _encode_ndarray(self._log_sum_k),
            "log_sample_w": (
                float(self._log_sample_w) if math.isfinite(self._log_sample_w) else None
            ),
            "log_sample_w2": (
                float(self._log_sample_w2)
                if math.isfinite(self._log_sample_w2)
                else None
            ),
            "n_updates": int(self.n_updates),
        }

    def to_dict(self) -> dict[str, Any]:
        return self._base_state_dict()

    def _restore_state_from_dict(self, data: dict[str, Any]) -> None:
        self._u_ref = float(data["u_ref"]) if data.get("u_ref") is not None else None
        self._initialized = bool(data.get("initialized", False))
        self.delta_f = _decode_ndarray(data["delta_f"]).reshape(self._n_states)
        self._log_sum_w = float(data.get("log_sum_w", 0.0))
        self._log_sum_k = _decode_ndarray(data["log_sum_k"]).reshape(self._n_states)
        lsw = data.get("log_sample_w")
        lsw2 = data.get("log_sample_w2")
        self._log_sample_w = float(lsw) if lsw is not None else -math.inf
        self._log_sample_w2 = float(lsw2) if lsw2 is not None else -math.inf
        self.n_updates = int(data.get("n_updates", 0))

    @classmethod
    def _from_dict_impl(cls, data: dict[str, Any]) -> OPESExpanded:
        cvs = [CV.from_dict(c) for c in data.get("cvs", ())]
        temps = (
            _decode_ndarray(data["state_temps_k"])
            if data.get("state_temps_k") is not None
            else None
        )
        centers = (
            _decode_ndarray(data["state_centers"])
            if data.get("state_centers") is not None
            else None
        )
        sigmas = (
            _decode_ndarray(data["state_sigmas"])
            if data.get("state_sigmas") is not None
            else None
        )
        k_cnt = (
            int(temps.size)
            if temps is not None
            else (int(centers.shape[0]) if centers is not None else 0)
        )
        exps: list[dict[str, Any]] = []
        for k in range(k_cnt):
            e: dict[str, Any] = {}
            if temps is not None:
                e["temp_k"] = float(temps[k])
            if centers is not None and sigmas is not None:
                e["center"] = centers[k]
                e["sigma"] = sigmas[k]
            exps.append(e)
        obj = cls(
            exps,
            temp_k=float(data["temp_k"]),
            cvs=cvs,
            pace_steps=int(data["pace_steps"]),
            frozen=bool(data.get("frozen", False)),
        )
        obj._restore_state_from_dict(data)
        return obj


@_register_bias_type
class OPESMultithermal(OPESExpanded):
    """OPES-Multithermal expanded ensemble spanning `[temp_min, temp_max]` in a single simulation."""

    def __init__(
        self,
        temp_ref: float,
        temp_min: float,
        temp_max: float,
        *,
        n_steps: int = 10,
        temperatures: Sequence[float] | np.ndarray | None = None,
        pace_steps: int = 50,
        monitor_cvs: Sequence[CV] = (),
        initial_delta_f: Sequence[float] | np.ndarray | None = None,
        frozen: bool = False,
    ) -> None:
        if temperatures is not None:
            t_ladder = np.asarray(temperatures, dtype=np.float64).reshape(-1)
            if t_ladder.size < 2:
                raise ValueError("OPESMultithermal requires at least 2 temperatures")
        else:
            if temp_min <= 0.0 or temp_max <= temp_min:
                raise ValueError("OPESMultithermal requires `0 < temp_min < temp_max`")
            t_ladder = np.geomspace(
                float(temp_min), float(temp_max), max(2, int(n_steps))
            )
        self.temp_min = float(np.min(t_ladder))
        self.temp_max = float(np.max(t_ladder))
        exps = [{"temp_k": float(t_k)} for t_k in t_ladder]
        super().__init__(
            exps,
            temp_k=float(temp_ref),
            cvs=_coerce_cvs(monitor_cvs) if monitor_cvs else (),
            pace_steps=pace_steps,
            initial_delta_f=initial_delta_f,
            frozen=frozen,
        )

    @property
    def temperatures_k(self) -> np.ndarray:
        assert self._state_temps_k is not None
        return self._state_temps_k.copy()

    @classmethod
    def _from_dict_impl(cls, data: dict[str, Any]) -> OPESMultithermal:
        temps = _decode_ndarray(data["state_temps_k"])
        cvs = [CV.from_dict(c) for c in data.get("cvs", ())]
        obj = cls(
            temp_ref=float(data["temp_k"]),
            temp_min=float(np.min(temps)),
            temp_max=float(np.max(temps)),
            temperatures=temps,
            pace_steps=int(data["pace_steps"]),
            monitor_cvs=cvs,
            frozen=bool(data.get("frozen", False)),
        )
        obj._restore_state_from_dict(data)
        return obj


@_register_bias_type
class OPESMultiumbrella(OPESExpanded):
    """OPES-Multiumbrella expanded ensemble spanning a ladder/grid of Gaussian umbrellas."""

    def __init__(
        self,
        cvs: CV | Sequence[CV],
        centers: Sequence[float] | Sequence[Sequence[float]] | np.ndarray,
        sigma: float | Sequence[float] | np.ndarray,
        *,
        temp_k: float = 300.0,
        pace_steps: int = 50,
        initial_delta_f: Sequence[float] | np.ndarray | None = None,
        frozen: bool = False,
    ) -> None:
        cv_tuple = _coerce_cvs(cvs)
        d = len(cv_tuple)
        c_arr = np.asarray(centers, dtype=np.float64)
        if c_arr.ndim == 1:
            if d == 1:
                c_arr = c_arr.reshape(-1, 1)
            else:
                c_arr = c_arr.reshape(-1, d)
        if c_arr.shape[1] != d:
            raise ValueError(f"Expected centers shape (K, {d}), got {c_arr.shape}")
        sig_raw = np.asarray(sigma, dtype=np.float64)
        if sig_raw.ndim <= 1:
            sig_row = _as_1d_f64(sig_raw, d)
            sig_mat = np.broadcast_to(sig_row[None, :], c_arr.shape).copy()
        else:
            sig_mat = np.ascontiguousarray(sig_raw, dtype=np.float64)
            if sig_mat.shape != c_arr.shape:
                raise ValueError(
                    f"Expected sigma shape {c_arr.shape}, got {sig_mat.shape}"
                )
        exps = [
            {"center": c_arr[k], "sigma": sig_mat[k]} for k in range(c_arr.shape[0])
        ]
        super().__init__(
            exps,
            temp_k=float(temp_k),
            cvs=cv_tuple,
            pace_steps=pace_steps,
            initial_delta_f=initial_delta_f,
            frozen=frozen,
        )

    @property
    def centers(self) -> np.ndarray:
        assert self._state_centers is not None
        return self._state_centers.copy()

    @property
    def sigma(self) -> np.ndarray:
        assert self._state_sigmas is not None
        return self._state_sigmas.copy()

    @classmethod
    def _from_dict_impl(cls, data: dict[str, Any]) -> OPESMultiumbrella:
        cvs = [CV.from_dict(c) for c in data["cvs"]]
        centers = _decode_ndarray(data["state_centers"])
        sigmas = _decode_ndarray(data["state_sigmas"])
        obj = cls(
            cvs,
            centers=centers,
            sigma=sigmas,
            temp_k=float(data["temp_k"]),
            pace_steps=int(data["pace_steps"]),
            frozen=bool(data.get("frozen", False)),
        )
        obj._restore_state_from_dict(data)
        return obj


@_register_bias_type
class ABF(BiasPotential):
    """1D Adaptive Biasing Force (Darve & Pohorille 2001) with Jacobian curvature correction."""

    def __init__(
        self,
        cv: CV,
        grid_min: float,
        grid_max: float,
        *,
        grid_bins: int = 50,
        full_samples: int = 100,
        pace_steps: int = 25,
        frozen: bool = False,
    ) -> None:
        super().__init__(frozen=frozen)
        self._cvs = _coerce_cvs(cv)
        if len(self._cvs) != 1:
            raise ValueError("ABF currently operates on a 1D collective variable")
        self.grid_min = float(grid_min)
        self.grid_max = float(grid_max)
        self.grid_bins = max(4, int(grid_bins))
        self.full_samples = max(1, int(full_samples))
        self.pace_steps = max(1, int(pace_steps))
        self.abf_counts: np.ndarray = np.zeros(self.grid_bins, dtype=np.int64)
        self.abf_force_sum: np.ndarray = np.zeros(self.grid_bins, dtype=np.float64)
        self._pending_counts: np.ndarray = np.zeros(self.grid_bins, dtype=np.int64)
        self._pending_force_sum: np.ndarray = np.zeros(self.grid_bins, dtype=np.float64)
        self.temp_k: float | None = None

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs

    @property
    def has_state(self) -> bool:
        return bool(np.any(self.abf_counts > 0))

    @property
    def bin_centers(self) -> np.ndarray:
        dx = (self.grid_max - self.grid_min) / float(self.grid_bins)
        return self.grid_min + (np.arange(self.grid_bins, dtype=np.float64) + 0.5) * dx

    @property
    def mean_force(self) -> np.ndarray:
        return np.where(
            self.abf_counts > 0,
            self.abf_force_sum / np.maximum(self.abf_counts, 1),
            0.0,
        )

    @property
    def pmf_ev(self) -> np.ndarray:
        dx = (self.grid_max - self.grid_min) / float(self.grid_bins)
        mf = self.mean_force
        pmf = np.zeros(self.grid_bins, dtype=np.float64)
        for b in range(1, self.grid_bins):
            pmf[b] = pmf[b - 1] - 0.5 * (mf[b - 1] + mf[b]) * dx
        pmf -= float(np.min(pmf))
        return pmf

    def evaluate_step(
        self,
        *,
        step: int,
        in_prod: bool,
        prod_step: int,
        total_prod_steps: int,
        system: System,
        potential_energy_ev: float | None,
        unbiased_forces: np.ndarray | None,
        temp_k: float,
        cv_cache: dict[int, tuple[float, np.ndarray, float]] | None = None,
        allow_deposit: bool = True,
        comm: DistributedContext | None = None,
    ) -> BiasEvaluation:
        self.temp_k = float(temp_k)
        cache = (
            cv_cache
            if cv_cache is not None
            else _eval_cv_cache(self._cvs, system, potential_energy_ev)
        )
        c_obj = self._cvs[0]
        xi, grad_xi, _ = cache[id(c_obj)]
        dx_bin = (self.grid_max - self.grid_min) / float(self.grid_bins)
        f_bias = np.zeros_like(system.positions, dtype=np.float64)
        v_est = 0.0

        if self.grid_min <= xi < self.grid_max and dx_bin > 0.0:
            b_idx = int(
                np.clip(
                    math.floor((xi - self.grid_min) / dx_bin), 0, self.grid_bins - 1
                )
            )
            if (
                allow_deposit
                and not self._frozen
                and in_prod
                and unbiased_forces is not None
            ):
                g2 = float(np.sum(grad_xi * grad_xi))
                if g2 > 1e-20:
                    kbt = max(BOLTZ_EV * max(float(temp_k), 1.0), 1e-8)
                    lap_xi = 0.0
                    for w_t, sp in c_obj.terms:
                        if sp.kind == CV_OP_DISTANCE:
                            r_val, _ = sp.evaluate_python(system)
                            lap_xi += w_t * (4.0 / max(r_val, 1e-12))
                    f_inst = (
                        float(np.sum(grad_xi * unbiased_forces)) + kbt * lap_xi
                    ) / g2
                    self.abf_counts[b_idx] += 1
                    self.abf_force_sum[b_idx] += f_inst
                    if comm is not None and int(getattr(comm, "size", 1)) > 1:
                        self._pending_counts[b_idx] += 1
                        self._pending_force_sum[b_idx] += f_inst
                if (
                    comm is not None
                    and int(getattr(comm, "size", 1)) > 1
                    and prod_step > 0
                    and (prod_step % self.pace_steps == 0)
                ):
                    self.abf_counts -= self._pending_counts
                    self.abf_force_sum -= self._pending_force_sum
                    self.abf_counts += comm.allreduce_sum(self._pending_counts)
                    self.abf_force_sum += comm.allreduce_sum(self._pending_force_sum)
                    self._pending_counts.fill(0)
                    self._pending_force_sum.fill(0.0)

            cnt = int(self.abf_counts[b_idx])
            if cnt > 0:
                mean_f = float(self.abf_force_sum[b_idx]) / float(cnt)
                ramp = min(1.0, float(cnt) / float(self.full_samples))
                f_bias += (-ramp * mean_f) * grad_xi
                v_est = float(-self.pmf_ev[b_idx])

        return BiasEvaluation(v_est, f_bias, 1.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "ABF",
            "frozen": bool(self._frozen),
            "cvs": [c.to_dict() for c in self._cvs],
            "grid_min": float(self.grid_min),
            "grid_max": float(self.grid_max),
            "grid_bins": int(self.grid_bins),
            "full_samples": int(self.full_samples),
            "pace_steps": int(self.pace_steps),
            "temp_k": self.temp_k,
            "abf_counts": _encode_ndarray(self.abf_counts),
            "abf_force_sum": _encode_ndarray(self.abf_force_sum),
        }

    @classmethod
    def _from_dict_impl(cls, data: dict[str, Any]) -> ABF:
        obj = cls(
            CV.from_dict(data["cvs"][0]),
            grid_min=float(data["grid_min"]),
            grid_max=float(data["grid_max"]),
            grid_bins=int(data["grid_bins"]),
            full_samples=int(data["full_samples"]),
            pace_steps=int(data["pace_steps"]),
            frozen=bool(data.get("frozen", False)),
        )
        obj.temp_k = float(data["temp_k"]) if data.get("temp_k") is not None else None
        obj.abf_counts = _decode_ndarray(data["abf_counts"], dtype=np.int64).reshape(
            obj.grid_bins
        )
        obj.abf_force_sum = _decode_ndarray(
            data["abf_force_sum"], dtype=np.float64
        ).reshape(obj.grid_bins)
        return obj


@_register_bias_type
class GaMD(BiasPotential):
    """CV-Free Gaussian Accelerated Molecular Dynamics (Miao et al., J. Chem. Theory Comput. 2015)."""

    def __init__(
        self,
        *,
        sigma0_ev: float | None = None,
        search_steps: int = 500,
        monitor_cvs: Sequence[CV] = (),
        frozen: bool = False,
    ) -> None:
        super().__init__(frozen=frozen)
        self.sigma0_ev = float(sigma0_ev) if sigma0_ev is not None else 0.0
        self.search_steps = max(10, int(search_steps))
        self._cvs = _coerce_cvs(monitor_cvs) if monitor_cvs else ()
        self.gamd_n: int = 0
        self.gamd_u_min: float = 1e300
        self.gamd_u_max: float = -1e300
        self.gamd_u_sum: float = 0.0
        self.gamd_u_sq_sum: float = 0.0
        self.gamd_active: bool = False
        self.gamd_e_thresh: float = 0.0
        self.gamd_k: float = 0.0
        self.temp_k: float | None = None

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs

    @property
    def has_state(self) -> bool:
        return self.gamd_active or self.gamd_n > 0

    def evaluate_step(
        self,
        *,
        step: int,
        in_prod: bool,
        prod_step: int,
        total_prod_steps: int,
        system: System,
        potential_energy_ev: float | None,
        unbiased_forces: np.ndarray | None,
        temp_k: float,
        cv_cache: dict[int, tuple[float, np.ndarray, float]] | None = None,
        allow_deposit: bool = True,
        comm: DistributedContext | None = None,
    ) -> BiasEvaluation:
        self.temp_k = float(temp_k)
        f_bias = np.zeros_like(system.positions, dtype=np.float64)
        if potential_energy_ev is None:
            return BiasEvaluation(0.0, f_bias, 1.0, 0.0)
        u_ev = float(potential_energy_ev)

        if allow_deposit and not self._frozen and not self.gamd_active:
            self.gamd_n += 1
            self.gamd_u_min = min(self.gamd_u_min, u_ev)
            self.gamd_u_max = max(self.gamd_u_max, u_ev)
            self.gamd_u_sum += u_ev
            self.gamd_u_sq_sum += u_ev * u_ev
            if self.gamd_n >= self.search_steps:
                if comm is not None and int(getattr(comm, "size", 1)) > 1:
                    self.gamd_n = int(comm.allreduce_sum(self.gamd_n).item())
                    sums_g = comm.allreduce_sum(
                        np.array([self.gamd_u_sum, self.gamd_u_sq_sum])
                    )
                    self.gamd_u_sum = float(sums_g[0])
                    self.gamd_u_sq_sum = float(sums_g[1])
                    ext_g = comm.allreduce_max(
                        np.array([-self.gamd_u_min, self.gamd_u_max])
                    )
                    self.gamd_u_min = float(-ext_g[0])
                    self.gamd_u_max = float(ext_g[1])
                if self.gamd_n >= 2 and self.gamd_u_max > self.gamd_u_min + 1e-9:
                    kbt = max(BOLTZ_EV * max(float(temp_k), 1.0), 1e-8)
                    sig0 = self.sigma0_ev if self.sigma0_ev > 0.0 else (6.0 * kbt)
                    u_avg = self.gamd_u_sum / float(self.gamd_n)
                    var_u = max(
                        1e-16, self.gamd_u_sq_sum / float(self.gamd_n) - u_avg * u_avg
                    )
                    sig_u = math.sqrt(var_u)
                    span = self.gamd_u_max - self.gamd_u_min
                    gap = max(self.gamd_u_max - u_avg, 1e-8)
                    k0 = min(1.0, (sig0 / sig_u) * (span / gap))
                    self.gamd_e_thresh = self.gamd_u_max
                    self.gamd_k = k0 / span
                    self.gamd_active = self.gamd_k > 0.0
            return BiasEvaluation(0.0, f_bias, 1.0, 0.0)

        if self.gamd_active and u_ev < self.gamd_e_thresh:
            du = self.gamd_e_thresh - u_ev
            v_boost = 0.5 * self.gamd_k * du * du
            # Unified dV/dU force scaling: U_eff = U + 0.5*k*(E-U)^2 => dV/dU = -k*(E-U)
            d_du = max(-1.0, -self.gamd_k * du)
            return BiasEvaluation(v_boost, f_bias, 1.0 + d_du, d_du)
        return BiasEvaluation(0.0, f_bias, 1.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "GaMD",
            "frozen": bool(self._frozen),
            "cvs": [c.to_dict() for c in self._cvs],
            "sigma0_ev": float(self.sigma0_ev),
            "search_steps": int(self.search_steps),
            "temp_k": self.temp_k,
            "gamd_n": int(self.gamd_n),
            "gamd_u_min": float(self.gamd_u_min),
            "gamd_u_max": float(self.gamd_u_max),
            "gamd_u_sum": float(self.gamd_u_sum),
            "gamd_u_sq_sum": float(self.gamd_u_sq_sum),
            "gamd_active": bool(self.gamd_active),
            "gamd_e_thresh": float(self.gamd_e_thresh),
            "gamd_k": float(self.gamd_k),
        }

    @classmethod
    def _from_dict_impl(cls, data: dict[str, Any]) -> GaMD:
        s0 = float(data.get("sigma0_ev", 0.0))
        obj = cls(
            sigma0_ev=s0 if s0 > 0.0 else None,
            search_steps=int(data["search_steps"]),
            monitor_cvs=[CV.from_dict(c) for c in data.get("cvs", ())],
            frozen=bool(data.get("frozen", False)),
        )
        obj.temp_k = float(data["temp_k"]) if data.get("temp_k") is not None else None
        obj.gamd_n = int(data.get("gamd_n", 0))
        obj.gamd_u_min = float(data.get("gamd_u_min", 1e300))
        obj.gamd_u_max = float(data.get("gamd_u_max", -1e300))
        obj.gamd_u_sum = float(data.get("gamd_u_sum", 0.0))
        obj.gamd_u_sq_sum = float(data.get("gamd_u_sq_sum", 0.0))
        obj.gamd_active = bool(data.get("gamd_active", False))
        obj.gamd_e_thresh = float(data.get("gamd_e_thresh", 0.0))
        obj.gamd_k = float(data.get("gamd_k", 0.0))
        return obj


class CustomBias(BiasPotential):
    """User-defined Python callback bias `fn(step, system, cv_values) -> (v_bias_ev, f_bias_N3)`."""

    def __init__(
        self,
        fn: Callable[[int, System, np.ndarray], tuple[float, np.ndarray]],
        *,
        cvs: Sequence[CV] = (),
        frozen: bool = False,
    ) -> None:
        super().__init__(frozen=frozen)
        self.fn = fn
        self._cvs = _coerce_cvs(cvs) if cvs else ()

    @property
    def cvs(self) -> tuple[CV, ...]:
        return self._cvs

    @property
    def is_native_cpp(self) -> bool:
        return False

    def evaluate_step(
        self,
        *,
        step: int,
        in_prod: bool,
        prod_step: int,
        total_prod_steps: int,
        system: System,
        potential_energy_ev: float | None,
        unbiased_forces: np.ndarray | None,
        temp_k: float,
        cv_cache: dict[int, tuple[float, np.ndarray, float]] | None = None,
        allow_deposit: bool = True,
        comm: DistributedContext | None = None,
    ) -> BiasEvaluation:
        cache = (
            cv_cache
            if cv_cache is not None
            else _eval_cv_cache(self._cvs, system, potential_energy_ev)
        )
        sub_v = np.array([cache[id(c)][0] for c in self._cvs], dtype=np.float64)
        vb, fb = self.fn(step, system, sub_v)
        return BiasEvaluation(
            float(vb),
            np.asarray(fb, dtype=np.float64).reshape(system.n_atoms, 3),
            1.0,
            0.0,
        )

    def clone(self) -> CustomBias:
        return CustomBias(self.fn, cvs=self._cvs, frozen=self._frozen)


# ============================================================================
# Enhanced-Sampling Results, FES Reconstruction & Reweighting Estimators
# ============================================================================
@dataclass(frozen=True)
class EnhancedSamplingResult:
    """Unified output of `run_enhanced_md` across MetaD, WT-MetaD, OPES, ABF, GaMD, SMD, & Custom."""

    times_ps: np.ndarray  # (S,) sample timestamps [ps]
    cv_values: np.ndarray  # (S, D) recorded collective variables
    bias_potential_ev: np.ndarray  # (S,) instantaneous bias energy V_bias(t) [eV]
    system_potential_ev: np.ndarray  # (S,) true unbiased potential energy U_0(t) [eV]
    kernel_centers: np.ndarray  # (K, D_ker) deposited MetaD / OPES kernel centers
    kernel_heights: np.ndarray  # (K,) deposited MetaD hill heights [eV] or OPES weights
    abf_bin_centers: np.ndarray  # (B,) ABF grid centers (empty if no ABF)
    abf_mean_force: np.ndarray  # (B,) ABF thermodynamic mean force (empty if no ABF)
    abf_pmf_ev: np.ndarray  # (B,) ABF integrated PMF [eV] (empty if no ABF)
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
            lo = (
                float(np.min(c_col) - 2.0 * meta_b.sigma[cv_index])
                if grid_min is None
                else float(grid_min)
            )
            hi = (
                float(np.max(c_col) + 2.0 * meta_b.sigma[cv_index])
                if grid_max is None
                else float(grid_max)
            )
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
    comm: DistributedContext | None = None,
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

    # Fallback path for Python custom CVs, CV.energy(), frozen/resumed biases, OPESExpanded, or PLUMED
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
            ensemble=ensemble,
            sample_every=sample_every,
            device=device,
            threads=threads,
            device_id=device_id,
            comm=comm,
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
        comm_h = (
            getattr(comm, "_handle", c_void_p(None))
            if comm is not None
            else c_void_p(None)
        )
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
    kc_out = (
        kc_arr[:n_ker].copy() if n_ker > 0 else np.zeros((0, ker_dim), dtype=np.float64)
    )
    kh_out = kh_arr[:n_ker].copy() if n_ker > 0 else np.zeros(0, dtype=np.float64)
    abf_c_out = (
        abf_c[:abf_bins].copy() if abf_bins > 0 else np.zeros(0, dtype=np.float64)
    )
    abf_f_out = (
        abf_f[:abf_bins].copy() if abf_bins > 0 else np.zeros(0, dtype=np.float64)
    )
    abf_p_out = (
        abf_p[:abf_bins].copy() if abf_bins > 0 else np.zeros(0, dtype=np.float64)
    )

    # Sync C++-accumulated hills/kernels/grids/GaMD stats back onto the BiasPotential objects
    # so `bias.save(path)` and `bias.freeze()` work seamlessly right after a native C++ run.
    for comp in comps:
        if isinstance(comp, Metadynamics) and n_ker > 0:
            comp.kernel_centers = kc_out[:, : len(comp.cvs)].copy()
            comp.kernel_heights = kh_out.copy()
            comp.temp_k = float(temp)
        elif isinstance(comp, OPES) and n_ker > 0:
            comp.kernel_centers = kc_out[:, : len(comp.cvs)].copy()
            comp.kernel_heights = kh_out.copy()
            comp.opes_sum_weights = float(np.sum(kh_out))
            comp.opes_zed = _recompute_opes_zed(
                comp.kernel_centers,
                comp.kernel_heights,
                comp.sigma,
                comp.cvs,
                comp.opes_sum_weights,
            )
            comp.temp_k = float(temp)
        elif isinstance(comp, ABF) and abf_bins > 0:
            populated = np.abs(abf_f_out) > 0.0
            comp.abf_counts = np.where(populated, int(comp.full_samples), 0).astype(
                np.int64
            )
            comp.abf_force_sum = abf_f_out * comp.abf_counts
            comp.temp_k = float(temp)
        elif isinstance(comp, GaMD) and float(cres.gamd_k_ev_inv) > 0.0:
            comp.gamd_k = float(cres.gamd_k_ev_inv)
            comp.gamd_e_thresh = float(cres.gamd_thresh_ev)
            comp.gamd_active = True
            comp.temp_k = float(temp)
        elif isinstance(comp, MovingRestraint):
            comp.cumulative_work_ev = float(cres.total_work_ev)
            comp.frozen_fraction = 1.0

    return EnhancedSamplingResult(
        times_ps=t_arr[:n_rec],
        cv_values=cv_arr[:n_rec, :n_cv_cols] if n_cv_cols > 0 else np.zeros((n_rec, 0)),
        bias_potential_ev=vb_arr[:n_rec],
        system_potential_ev=pe_arr[:n_rec],
        kernel_centers=kc_out,
        kernel_heights=kh_out,
        abf_bin_centers=abf_c_out,
        abf_mean_force=abf_f_out,
        abf_pmf_ev=abf_p_out,
        total_work_ev=float(cres.total_work_ev),
        gamd_k_ev_inv=float(cres.gamd_k_ev_inv),
        gamd_thresh_ev=float(cres.gamd_thresh_ev),
        temp_k=float(temp),
        ns_per_day=float(cres.ns_per_day),
        cvs=all_cvs,
        bias=bias,
    )


def _csvr_rescale_factor(
    ke: float, target_ke: float, ndof: int, dt_over_tau: float, rng: np.random.Generator
) -> float:
    """Exact Bussi-Donadio-Parrinello CSVR canonical kinetic-energy rescaling factor."""
    if ke <= 1e-30 or dt_over_tau <= 0.0:
        return 1.0
    c = math.exp(-dt_over_tau)
    r1 = float(rng.normal(0.0, 1.0))
    if ndof > 1:
        # Sum of (ndof - 1) squared standard normals ~ Chi-squared(ndof - 1) = 2 * Gamma((ndof-1)/2, 1)
        sum_r2 = 2.0 * float(rng.gamma(0.5 * (ndof - 1), 1.0))
    else:
        sum_r2 = 0.0
    sigma = target_ke / max(1, ndof)
    ke_new = (
        c * ke
        + (1.0 - c) * sigma * (r1 * r1 + sum_r2)
        + 2.0 * r1 * math.sqrt(c * (1.0 - c) * ke * sigma)
    )
    return math.sqrt(max(ke_new, 0.0) / ke)


def _propagate_biased_steps(
    sim: Simulation,
    cur_sys: System,
    bias: BiasPotential,
    steps: int,
    *,
    warmup_steps: int = 0,
    temp: float = 300.0,
    dt_fs: float = 0.5,
    tau_fs: float = 50.0,
    ensemble: str = "nvt_langevin",
    sample_every: int = 5,
    rng: np.random.Generator | None = None,
    step_offset: int = 0,
    total_prod_steps: int | None = None,
    record_samples: bool = True,
    comm: DistributedContext | None = None,
) -> tuple[float, float, float, dict[str, Any]]:
    """Shared Python biased-MD propagator used by `run_enhanced_md` and biased REMD.

    Evaluates unbiased `(U_0, F_0)` in C++/CUDA via `sim.eval()`, evaluates `bias.evaluate_step()`,
    and applies the unified effective force `F_eff = force_scale * F_0 + bias_forces` where
    `force_scale = 1 + dV_bias / dU`.
    """
    k_ftm2v = 1.0 / _MVV2E
    dt_ps = float(dt_fs) * 1e-3
    half_dt_ftm2v = 0.5 * dt_ps * k_ftm2v
    ens_l = ensemble.lower()
    use_langevin = "langevin" in ens_l
    use_csvr = ("csvr" in ens_l or ens_l == "nvt") and not use_langevin
    dt_over_tau = float(dt_fs) / max(float(tau_fs), 1e-6)
    c1 = math.exp(-dt_over_tau) if use_langevin else 1.0
    rng_use = rng if rng is not None else np.random.default_rng(12345)

    masses = (
        cur_sys.masses
        if cur_sys.masses is not None
        else np.ones(cur_sys.n_atoms, dtype=np.float64)
    )
    inv_m = np.where(masses > 0.0, 1.0 / np.maximum(masses, 1e-30), 0.0)[:, None]
    n_real = max(1, int(np.sum(masses > 0.0)))
    ndof = max(1, 3 * n_real - 3 if n_real > 1 else 3)
    target_ke = 0.5 * ndof * BOLTZ_EV * float(temp)
    c2 = (
        np.sqrt(max(0.0, 1.0 - c1 * c1) * BOLTZ_EV * float(temp) / _MVV2E)
        * np.sqrt(inv_m)
        if use_langevin
        else np.zeros_like(inv_m)
    )

    if cur_sys.velocities is None:
        v = rng_use.normal(0.0, 1.0, size=(cur_sys.n_atoms, 3)) * np.sqrt(
            BOLTZ_EV * max(float(temp), 0.0) * inv_m / _MVV2E
        )
    else:
        v = cur_sys.velocities.copy()

    all_cvs = bias.cvs
    tot_prod = int(steps if total_prod_steps is None else total_prod_steps)
    times_out: list[float] = []
    cvs_out: list[np.ndarray] = []
    vb_out: list[float] = []
    pe_out: list[float] = []

    def eval_total(
        step_idx: int, in_prod: bool, pstep: int
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        sim.positions = cur_sys.positions
        pe_0, f_0, _ = sim.eval(compute_virial=False)
        cache = _eval_cv_cache(all_cvs, cur_sys, pe_0)
        cv_vec = np.array([cache[id(c)][0] for c in all_cvs], dtype=np.float64)
        ev = bias.evaluate_step(
            step=step_idx,
            in_prod=in_prod,
            prod_step=pstep,
            total_prod_steps=tot_prod,
            system=cur_sys,
            potential_energy_ev=pe_0,
            unbiased_forces=f_0,
            temp_k=float(temp),
            cv_cache=cache,
            allow_deposit=True,
            comm=comm,
        )
        # Unified force scaling: F_eff = (1 + dV_bias / dU) * F_0 + F_bias_geometric
        f_eff = ev.force_scale * f_0 + ev.bias_forces_ev_ang
        return pe_0, ev.bias_energy_ev, f_eff, cv_vec

    pe_now, vb_now, f_now, cv_now = eval_total(step_offset, False, 0)
    t0 = time.perf_counter()
    total_st = int(warmup_steps) + int(steps)
    samp_ev = max(1, int(sample_every))

    for st in range(1, total_st + 1):
        if st == warmup_steps + 1:
            t0 = time.perf_counter()
        v = v + half_dt_ftm2v * inv_m * f_now
        cur_sys.positions = cur_sys.positions + dt_ps * v
        in_prod = st > warmup_steps
        pstep = (step_offset + st - warmup_steps) if in_prod else 0
        pe_now, vb_now, f_now, cv_now = eval_total(step_offset + st, in_prod, pstep)
        v = v + half_dt_ftm2v * inv_m * f_now
        if use_langevin:
            v = c1 * v + c2 * rng_use.normal(0.0, 1.0, size=v.shape)
        elif use_csvr:
            ke_now = 0.5 * _MVV2E * float(np.sum(masses[:, None] * (v * v)))
            v *= _csvr_rescale_factor(ke_now, target_ke, ndof, dt_over_tau, rng_use)

        if record_samples and in_prod and ((st - warmup_steps) % samp_ev == 0):
            times_out.append((st - warmup_steps) * dt_ps)
            cvs_out.append(cv_now.copy())
            vb_out.append(vb_now)
            pe_out.append(pe_now)

    wall = max(time.perf_counter() - t0, 1e-12)
    cur_sys.velocities = v
    sim.positions = cur_sys.positions
    sim.velocities = v
    ke_final = 0.5 * _MVV2E * float(np.sum(masses[:, None] * (v * v)))
    temp_final = (2.0 * ke_final) / (ndof * BOLTZ_EV)
    return (
        float(pe_now),
        float(vb_now),
        float(temp_final),
        {
            "times_out": times_out,
            "cvs_out": cvs_out,
            "vb_out": vb_out,
            "pe_out": pe_out,
            "wall": wall,
        },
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
    ensemble: str = "nvt_langevin",
    sample_every: int,
    device: str,
    threads: int,
    device_id: int,
    comm: DistributedContext | None = None,
    seed: int,
) -> EnhancedSamplingResult:
    """Unified Python enhanced-sampling driver supporting all `BiasPotential` and `CV` types."""
    walker_seed = int(seed) + int(getattr(comm, "rank", 0)) * 104729
    rng = np.random.default_rng(walker_seed)
    cur_sys = system.copy()
    all_cvs = bias.cvs
    comps = bias.flatten()

    eff_dev_id = (
        int(getattr(comm, "local_rank", device_id))
        if (comm is not None and device_id == 0)
        else int(device_id)
    )
    with Simulation(
        cur_sys,
        potential,
        device=device,
        threads=threads,
        device_id=eff_dev_id,
        seed=walker_seed,
    ) as sim:
        _, _, _, trace = _propagate_biased_steps(
            sim,
            cur_sys,
            bias,
            steps,
            warmup_steps=warmup_steps,
            temp=temp,
            dt_fs=dt_fs,
            tau_fs=tau_fs,
            ensemble=ensemble,
            sample_every=sample_every,
            rng=rng,
            step_offset=0,
            total_prod_steps=steps,
            record_samples=True,
            comm=comm,
        )

    ns_day = steps * float(dt_fs) * 1e-6 * 86400.0 / trace["wall"]

    # Extract summary state arrays from any stateful components for EnhancedSamplingResult parity
    kc_out = np.zeros((0, 1), dtype=np.float64)
    kh_out = np.zeros(0, dtype=np.float64)
    abf_c = np.zeros(0, dtype=np.float64)
    abf_f = np.zeros(0, dtype=np.float64)
    abf_p = np.zeros(0, dtype=np.float64)
    tot_work = 0.0
    gamd_k = 0.0
    gamd_e = 0.0
    for comp in comps:
        if isinstance(comp, (Metadynamics, OPES)) and comp.kernel_heights.size > 0:
            kc_out = comp.kernel_centers.copy()
            kh_out = comp.kernel_heights.copy()
        elif isinstance(comp, ABF):
            abf_c = comp.bin_centers.copy()
            abf_f = comp.mean_force.copy()
            abf_p = comp.pmf_ev.copy()
        elif isinstance(comp, MovingRestraint):
            tot_work += float(comp.cumulative_work_ev)
        elif isinstance(comp, GaMD) and comp.gamd_active:
            gamd_k = float(comp.gamd_k)
            gamd_e = float(comp.gamd_e_thresh)

    return EnhancedSamplingResult(
        times_ps=np.array(trace["times_out"], dtype=np.float64),
        cv_values=(
            np.stack(trace["cvs_out"], axis=0)
            if trace["cvs_out"]
            else np.zeros((0, len(all_cvs)), dtype=np.float64)
        ),
        bias_potential_ev=np.array(trace["vb_out"], dtype=np.float64),
        system_potential_ev=np.array(trace["pe_out"], dtype=np.float64),
        kernel_centers=kc_out,
        kernel_heights=kh_out,
        abf_bin_centers=abf_c,
        abf_mean_force=abf_f,
        abf_pmf_ev=abf_p,
        total_work_ev=tot_work,
        gamd_k_ev_inv=gamd_k,
        gamd_thresh_ev=gamd_e,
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
    ks_arr = np.asarray(window_ks, dtype=np.float64)
    ks = (
        np.full(m_win, float(ks_arr.item()), dtype=np.float64)
        if ks_arr.ndim == 0
        else ks_arr.reshape(m_win)
    )
    kbt = BOLTZ_EV * float(temp_k)
    beta = 1.0 / kbt

    all_s = np.concatenate(
        [np.asarray(s, dtype=np.float64).reshape(-1) for s in window_samples]
    )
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
    cv: CV,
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
    """Execute constant-velocity Steered MD along any algebraic `CV`."""
    res = run_enhanced_md(
        system,
        potential,
        MovingRestraint(
            cv, target_start=target_start, target_end=target_end, k_spring=k_spring
        ),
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
    cv: CV,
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
    device: str = "auto",
    devices: Sequence[int] | None = None,
    threads_per_window: int = 1,
    max_workers: int | None = None,
    comm: DistributedContext | None = None,
    seed: int = 12345,
) -> WHAMResult:
    """Run multi-window Umbrella Sampling concurrently across GPUs/streams/nodes + WHAM."""
    from concurrent.futures import ThreadPoolExecutor

    c_arr = np.asarray(centers, dtype=np.float64).reshape(-1)
    n_win = int(c_arr.size)
    if n_win < 2:
        raise ValueError("Umbrella Sampling WHAM requires at least 2 windows")

    dev_ids = tuple(int(d) for d in devices) if devices else (0,)
    if comm is not None and int(comm.size) > 1:
        rank = int(comm.rank)
        size = int(comm.size)
        local_indices = [i for i in range(n_win) if (i % size) == rank]
        if devices is None:
            dev_ids = (int(comm.local_rank),)
    else:
        local_indices = list(range(n_win))

    def _run_window(local_pos: int) -> tuple[int, np.ndarray]:
        idx = local_indices[local_pos]
        dev_id = dev_ids[local_pos % len(dev_ids)]
        res = run_enhanced_md(
            system,
            potential,
            HarmonicRestraint(cv, centers=float(c_arr[idx]), k_spring=k_spring),
            steps=production_steps,
            warmup_steps=warmup_steps,
            temp=temp,
            dt_fs=dt_fs,
            tau_fs=tau_fs,
            ensemble=ensemble,
            sample_every=sample_every,
            device=device,
            threads=threads_per_window,
            device_id=dev_id,
            seed=seed + idx * 97,
        )
        return idx, np.asarray(res.cv_values[:, 0], dtype=np.float64)

    n_workers = (
        max(1, int(max_workers))
        if max_workers is not None
        else min(max(1, len(local_indices)), max(4, len(dev_ids)))
    )
    if n_workers == 1 or len(local_indices) <= 1:
        local_pairs = [_run_window(k) for k in range(len(local_indices))]
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            local_pairs = list(pool.map(_run_window, range(len(local_indices))))

    if comm is not None and int(comm.size) > 1:
        # Allgather fixed-length window sample arrays across ranks via allreduce_sum on a dense matrix
        n_samp = max(1, int(production_steps) // max(1, int(sample_every)))
        local_mat = np.zeros((n_win, n_samp), dtype=np.float64)
        for idx, arr in local_pairs:
            m_len = min(n_samp, int(arr.size))
            local_mat[idx, :m_len] = arr[:m_len]
        global_mat = comm.allreduce_sum(local_mat)
        samples = [global_mat[i].copy() for i in range(n_win)]
    else:
        by_idx = dict(local_pairs)
        samples = [by_idx[i] for i in range(n_win)]

    period = cv.period if cv.is_periodic else None
    return solve_wham_1d(
        samples,
        c_arr,
        k_spring,
        temp,
        n_bins=n_bins,
        periodic_period=period,
    )
