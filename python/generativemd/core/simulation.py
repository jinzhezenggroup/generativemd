"""Python-First GPU-resident ``Simulation`` API backed directly by ``libgmd_core.so``.

Eliminates per-step Python dispatch overhead: ``sim.minimize(...)`` and ``sim.run(steps=...)``
execute the entire multi-step trajectory inside the C++/CUDA engine while keeping live
FP64 GPU coordinates, velocities, forces, and box vectors inspectable as NumPy arrays.
"""

from __future__ import annotations

import ctypes
import numbers
import os
import shutil
import sysconfig
from ctypes import (
    POINTER,
    c_char_p,
    c_double,
    c_int32,
    c_int64,
    c_uint32,
    c_uint64,
    c_void_p,
)
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from .compiler import PotentialBundle
from .compiler import potential as make_potential
from .system import System, Topology, canonicalize_cell, cell_from_box_tilt

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

BARO_ISOTROPIC = 0
BARO_SEMIISOTROPIC = 1
BARO_ANISOTROPIC = 2
BARO_TRICLINIC = 3

_BARO_MODE_MAP: dict[str, int] = {
    "isotropic": BARO_ISOTROPIC,
    "iso": BARO_ISOTROPIC,
    "semiisotropic": BARO_SEMIISOTROPIC,
    "semi-isotropic": BARO_SEMIISOTROPIC,
    "semi": BARO_SEMIISOTROPIC,
    "anisotropic": BARO_ANISOTROPIC,
    "aniso": BARO_ANISOTROPIC,
    "triclinic": BARO_TRICLINIC,
    "tri": BARO_TRICLINIC,
}


def _normalize_barostat_mode(mode: str | int) -> str:
    if isinstance(mode, int):
        rev = {
            BARO_ISOTROPIC: "isotropic",
            BARO_SEMIISOTROPIC: "semiisotropic",
            BARO_ANISOTROPIC: "anisotropic",
            BARO_TRICLINIC: "triclinic",
        }
        if mode not in rev:
            raise ValueError(f"Unknown barostat_mode code {mode!r}")
        return rev[mode]
    key = str(mode).strip().lower()
    if key not in _BARO_MODE_MAP:
        raise ValueError(
            f"Unknown barostat coupling/mode {mode!r}; expected 'isotropic', "
            "'semiisotropic', 'anisotropic', or 'triclinic'"
        )
    code = _BARO_MODE_MAP[key]
    return ("isotropic", "semiisotropic", "anisotropic", "triclinic")[code]


# ============================================================================
# ctypes C ABI Mirrors of <generativemd/gmd_c_api.h>
# ============================================================================
class _CSystemDesc(ctypes.Structure):
    _fields_ = [
        ("n_atoms", c_int32),
        ("n_species", c_int32),
        ("species_names", POINTER(c_char_p)),
        ("atom_species", POINTER(c_int32)),
        ("masses", POINTER(c_double)),
        ("positions", POINTER(c_double)),
        ("velocities", POINTER(c_double)),
        ("atom_ids", POINTER(c_int32)),
        ("lo", c_double * 3),
        ("box", c_double * 3),
        ("pbc", c_int32 * 3),
        ("tilt", c_double * 3),
    ]


class _CModelBundle(ctypes.Structure):
    _fields_ = [
        ("so_path", c_char_p),
        ("weights_path", c_char_p),
        ("scale", c_double),
        ("has_scale", c_int32),
        ("n_active_atoms", c_int32),
        ("active_atoms", POINTER(c_int32)),
        ("dprc_mode", c_int32),
        ("dprc_env_cutoff", c_double),
        ("dprc_atom_types", POINTER(c_int32)),
    ]


class _CTopologyDesc(ctypes.Structure):
    _fields_ = [
        ("n_bonds", c_int32),
        ("bond_atoms", POINTER(c_int32)),
        ("bond_params", POINTER(c_double)),
        ("n_angles", c_int32),
        ("angle_atoms", POINTER(c_int32)),
        ("angle_params", POINTER(c_double)),
        ("n_dihedrals", c_int32),
        ("dihedral_atoms", POINTER(c_int32)),
        ("dihedral_params", POINTER(c_double)),
        ("enable_nonbonded", c_int32),
        ("nb_rcut_ang", c_double),
        ("coul_alpha", c_double),
        ("comb_rule", c_int32),
        ("charges", POINTER(c_double)),
        ("sigma", POINTER(c_double)),
        ("epsilon", POINTER(c_double)),
        ("n_exclusions", c_int32),
        ("excl_pairs", POINTER(c_int32)),
        ("n_pairs14", c_int32),
        ("pairs14_atoms", POINTER(c_int32)),
        ("pairs14_scales", POINTER(c_double)),
        ("coul_method", c_int32),
        ("pme_grid_spacing", c_double),
        ("disp_lrc", c_int32),
        ("n_lj_types", c_int32),
        ("atom_lj_types", POINTER(c_int32)),
        ("lj_sigma_table", POINTER(c_double)),
        ("lj_epsilon_table", POINTER(c_double)),
        ("n_vsites", c_int32),
        ("vsite_types", POINTER(c_int32)),
        ("vsite_atoms", POINTER(c_int32)),
        ("vsite_params", POINTER(c_double)),
        ("lj_form", c_int32),
        ("n_urey_bradley", c_int32),
        ("ub_atoms", POINTER(c_int32)),
        ("ub_params", POINTER(c_double)),
        ("n_impropers", c_int32),
        ("improper_atoms", POINTER(c_int32)),
        ("improper_params", POINTER(c_double)),
        ("n_cmaps", c_int32),
        ("n_cmap_tables", c_int32),
        ("cmap_grid_dim", c_int32),
        ("cmap_atoms", POINTER(c_int32)),
        ("cmap_tables", POINTER(c_double)),
        ("n_quartic_bonds", c_int32),
        ("qbond_atoms", POINTER(c_int32)),
        ("qbond_params", POINTER(c_double)),
        ("n_bond_angle_cross", c_int32),
        ("ba_atoms", POINTER(c_int32)),
        ("ba_params", POINTER(c_double)),
        ("n_settle", c_int32),
        ("settle_atoms", POINTER(c_int32)),
        ("settle_params", POINTER(c_double)),
        ("n_constraints", c_int32),
        ("constraint_atoms", POINTER(c_int32)),
        ("constraint_dists", POINTER(c_double)),
        ("mixed_precision", c_int32),
    ]


class _CExecOptions(ctypes.Structure):
    _fields_ = [
        ("backend", c_char_p),
        ("num_threads", c_int32),
        ("device_id", c_int32),
    ]


class _CQmmmDesc(ctypes.Structure):
    _fields_ = [
        ("engine", c_char_p),
        ("lib_path", c_char_p),
        ("method", c_char_p),
        ("basis", c_char_p),
        ("aux_basis", c_char_p),
        ("df_mode", c_char_p),
        ("precision", c_char_p),
        ("initial_guess", c_char_p),
        ("backend", c_char_p),
        ("device_id", c_int32),
        ("charge", c_int32),
        ("multiplicity", c_int32),
        ("etemp_k", c_double),
        ("max_iterations", c_int32),
        ("energy_tol", c_double),
        ("density_tol", c_double),
        ("mm_hardness", c_double),
        ("cutoff_ang", c_double),
        ("periodic", c_int32),
        ("image_alpha", c_double),
        ("image_kmax", c_int32 * 3),
        ("image_ksqmax", c_int32),
        ("n_qm_atoms", c_int32),
        ("qm_atoms", POINTER(c_int32)),
        ("qm_atomic_numbers", POINTER(c_int32)),
        ("n_links", c_int32),
        ("link_qm_atoms", POINTER(c_int32)),
        ("link_mm_atoms", POINTER(c_int32)),
        ("link_atomic_number", c_int32),
        ("link_use_scale", c_int32),
        ("link_distance", c_double),
        ("link_scale", c_double),
    ]


class _CPotentialDesc(ctypes.Structure):
    _fields_ = [
        ("n_models", c_int32),
        ("models", POINTER(_CModelBundle)),
        ("topology", POINTER(_CTopologyDesc)),
        ("skin_ang", c_double),
        ("qmmm", POINTER(_CQmmmDesc)),
    ]


class _CProgressEvent(ctypes.Structure):
    _fields_ = [
        ("stage", c_char_p),
        ("step", c_int64),
        ("total_steps", c_int64),
        ("elapsed_seconds", c_double),
        ("steps_per_second", c_double),
        ("ns_per_day", c_double),
        ("eta_seconds", c_double),
    ]


_C_PROGRESS_CALLBACK = ctypes.CFUNCTYPE(c_int32, POINTER(_CProgressEvent), c_void_p)
_NULL_PROGRESS_CALLBACK = _C_PROGRESS_CALLBACK()


class _CStageDesc(ctypes.Structure):
    _fields_ = [
        ("name", c_char_p),
        ("ensemble", c_char_p),
        ("steps", c_int64),
        ("warmup", c_int64),
        ("dt_fs", c_double),
        ("temp_k", c_double),
        ("tau_fs", c_double),
        ("init_temp_k", c_double),
        ("press_bar", c_double),
        ("tau_p_fs", c_double),
        ("compressibility_bar_inv", c_double),
        ("fmax_ev_ang", c_double),
        ("max_step_ang", c_double),
        ("seed", c_uint64),
        ("thermo_every", c_int64),
        ("check_every", c_int64),
        ("compute_virial", c_int32),
        ("traj_path", c_char_p),
        ("traj_every", c_int64),
        ("traj_append", c_int32),
        ("dump_forces_path", c_char_p),
        ("verbose", c_int32),
        ("barostat_mode", c_int32),
        ("has_press_tensor", c_int32),
        ("press_target6_bar", c_double * 6),
        ("surface_tension_bar_ang", c_double),
        ("min_style", c_char_p),
        ("relax_cell_mask", c_int32 * 6),
        ("relax_cell_couple", c_int32),
        ("pmax_bar", c_double),
        ("lbfgs_memory", c_int32),
        ("progress_every_steps", c_int64),
        ("progress_callback", _C_PROGRESS_CALLBACK),
        ("progress_user_data", c_void_p),
    ]


class _CStageResult(ctypes.Structure):
    _fields_ = [
        ("steps_completed", c_int64),
        ("rebuilds", c_int64),
        ("wall_seconds", c_double),
        ("ms_per_step", c_double),
        ("ns_per_day", c_double),
        ("final_pe_ev", c_double),
        ("final_ke_ev", c_double),
        ("final_temp_k", c_double),
        ("final_press_bar", c_double),
        ("final_fmax_ev_ang", c_double),
        ("final_volume_ang3", c_double),
        ("nve_drift_mev_per_atom", c_double),
        ("virial6_ev", c_double * 6),
        ("converged", c_int32),
        ("final_press6_bar", c_double * 6),
        ("final_box_ang", c_double * 3),
        ("final_tilt_ang", c_double * 3),
    ]


class _CNemdDesc(ctypes.Structure):
    _fields_ = [
        ("axis", c_int32),
        ("geometry", c_int32),
        ("dynamic_slabs", c_int32),
        ("n_bins", c_int32),
        ("bath_width_frac", c_double),
        ("fix_width_frac", c_double),
        ("temp_hot_k", c_double),
        ("temp_cold_k", c_double),
        ("tau_fs", c_double),
        ("dt_fs", c_double),
        ("warmup_steps", c_int64),
        ("production_steps", c_int64),
        ("sample_every", c_int64),
        ("check_every", c_int64),
        ("seed", c_uint64),
        ("verbose", c_int32),
        ("progress_every_steps", c_int64),
        ("progress_callback", _C_PROGRESS_CALLBACK),
        ("progress_user_data", c_void_p),
    ]


class _CNemdResult(ctypes.Structure):
    _fields_ = [
        ("n_samples_recorded", c_int64),
        ("rebuilds", c_int64),
        ("wall_seconds", c_double),
        ("ns_per_day", c_double),
        ("heat_rate_ev_ps", c_double),
        ("energy_imbalance_ratio", c_double),
        ("heat_flux_w_m2", c_double),
        ("grad_temp_k_ang", c_double),
        ("kappa_w_mk", c_double),
    ]


class _CCvStageDesc(ctypes.Structure):
    _fields_ = [
        ("cv_kind", c_int32),
        ("atoms", c_int32 * 4),
        ("k_spring", c_double),
        ("target_start", c_double),
        ("target_end", c_double),
        ("ensemble", c_char_p),
        ("warmup_steps", c_int64),
        ("production_steps", c_int64),
        ("sample_every", c_int64),
        ("check_every", c_int64),
        ("dt_fs", c_double),
        ("temp_k", c_double),
        ("tau_fs", c_double),
        ("seed", c_uint64),
        ("verbose", c_int32),
    ]


class _CCvStageResult(ctypes.Structure):
    _fields_ = [
        ("n_samples_recorded", c_int64),
        ("rebuilds", c_int64),
        ("wall_seconds", c_double),
        ("ns_per_day", c_double),
        ("mean_cv", c_double),
        ("total_work_ev", c_double),
    ]


_CORE_LIB: ctypes.CDLL | None = None
_CORE_LIB_NAMES = ("libgmd_core.so", "libgmd_core.dylib", "gmd_core.dll")


def _find_core_lib() -> Path | None:
    """Locate the compiled ``libgmd_core`` shared library across env, wheel, and CMake paths."""
    env_path = os.environ.get("GMD_CORE_LIB")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p

    pkg_core_dir = Path(__file__).resolve().parent
    repo_root = Path(__file__).resolve().parents[3]
    search_dirs: list[Path] = [pkg_core_dir]

    platlib = sysconfig.get_path("platlib")
    if platlib:
        search_dirs.append(Path(platlib) / "generativemd" / "core")
    search_dirs.append(repo_root / "build")

    for directory in search_dirs:
        for name in _CORE_LIB_NAMES:
            cand = directory / name
            if cand.is_file():
                return cand
    return None


def _find_gmd_cli() -> Path | None:
    """Locate the native ``gmd`` CLI executable next to ``libgmd_core``, in ``build/``, or on ``PATH``."""
    core_lib = _find_core_lib()
    if core_lib is not None:
        sibling = core_lib.parent / ("gmd.exe" if os.name == "nt" else "gmd")
        if sibling.is_file():
            return sibling
    repo_root = Path(__file__).resolve().parents[3]
    build_bin = repo_root / "build" / ("gmd.exe" if os.name == "nt" else "gmd")
    if build_bin.is_file():
        return build_bin
    on_path = shutil.which("gmd")
    if on_path:
        return Path(on_path)
    return None


def main_gmd_cli() -> None:
    """Console-script launcher forwarding ``gmd`` on ``PATH`` to the bundled native ``gmd`` binary."""
    import sys

    core_lib = _find_core_lib()
    bin_path: Path | None = None
    if core_lib is not None:
        sibling = core_lib.parent / ("gmd.exe" if os.name == "nt" else "gmd")
        if sibling.is_file():
            bin_path = sibling
    if bin_path is None:
        repo_root = Path(__file__).resolve().parents[3]
        build_bin = repo_root / "build" / ("gmd.exe" if os.name == "nt" else "gmd")
        if build_bin.is_file():
            bin_path = build_bin
    if bin_path is None:
        raise SystemExit(
            "Native `gmd` executable not found next to libgmd_core.so. "
            "Reinstall generativemd or build with CMake."
        )
    if os.name == "nt":
        import subprocess

        raise SystemExit(subprocess.call([str(bin_path), *sys.argv[1:]]))
    os.execv(str(bin_path), [str(bin_path), *sys.argv[1:]])  # noqa: S606 - native gmd launcher


def _core_has_cuda() -> bool:
    """Return ``True`` if the loaded ``libgmd_core`` library was compiled with CUDA support."""
    if _find_core_lib() is None:
        return False
    lib = _load_core_lib()
    if hasattr(lib, "gmd_has_cuda"):
        return bool(lib.gmd_has_cuda())
    return True


def _preload_nvidia_cufft() -> None:
    """Preload ``libcufft`` into global symbol scope when available via ``nvidia-cufft-cu12`` or env.

    ``libgmd_core.so`` intentionally has zero hard ``DT_NEEDED`` dependency on ``libcufft.so`` so
    a single universal wheel loads cleanly on CPU-only Linux machines. Preloading the pip-installed
    ``nvidia.cufft`` shared library with ``RTLD_GLOBAL`` lets ``gmd_pme.cuh`` resolve cuFFT symbols
    automatically on GPU hosts without requiring ``LD_LIBRARY_PATH`` configuration.
    """
    candidates: list[Path] = []
    env_cufft = os.environ.get("GMD_CUFFT_LIB")
    if env_cufft:
        candidates.append(Path(env_cufft))
    try:
        import importlib.util

        spec = importlib.util.find_spec("nvidia.cufft")
    except (ImportError, ValueError):
        spec = None
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            lib_dir = Path(loc) / "lib"
            if lib_dir.is_dir():
                candidates.extend(sorted(lib_dir.glob("libcufft.so*")))
    for cand in candidates:
        if cand.is_file():
            try:
                ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
                return
            except OSError:
                continue


def _load_core_lib() -> ctypes.CDLL:
    global _CORE_LIB
    if _CORE_LIB is not None:
        return _CORE_LIB

    repo_root = Path(__file__).resolve().parents[3]
    lib_path = _find_core_lib()
    if lib_path is None:
        raise RuntimeError(
            "libgmd_core.so not found. Build the native core with:\n"
            f"  cmake -S {repo_root} -B {repo_root}/build && cmake --build {repo_root}/build -j\n"
            "(pass -DGMD_ENABLE_CUDA=OFF for a CPU-only OpenMP build)"
        )

    _preload_nvidia_cufft()
    lib = ctypes.CDLL(str(lib_path))
    lib.gmd_api_version.argtypes = []
    lib.gmd_api_version.restype = c_uint32

    if hasattr(lib, "gmd_has_cuda"):
        lib.gmd_has_cuda.argtypes = []
        lib.gmd_has_cuda.restype = c_int32

    lib.gmd_engine_create.argtypes = [
        POINTER(_CSystemDesc),
        POINTER(_CPotentialDesc),
        POINTER(c_void_p),
    ]
    lib.gmd_engine_create.restype = c_int32

    lib.gmd_engine_create_ex.argtypes = [
        POINTER(_CSystemDesc),
        POINTER(_CPotentialDesc),
        POINTER(_CExecOptions),
        POINTER(c_void_p),
    ]
    lib.gmd_engine_create_ex.restype = c_int32

    lib.gmd_engine_backend.argtypes = [c_void_p]
    lib.gmd_engine_backend.restype = c_char_p

    lib.gmd_engine_num_threads.argtypes = [c_void_p]
    lib.gmd_engine_num_threads.restype = c_int32

    lib.gmd_engine_destroy.argtypes = [c_void_p]
    lib.gmd_engine_destroy.restype = None

    # Multi-GPU Spatial Domain Decomposition C ABI
    lib.gmd_dd_engine_create.argtypes = [
        POINTER(_CSystemDesc),
        POINTER(_CPotentialDesc),
        c_int32,
        POINTER(c_int32),
        POINTER(c_void_p),
    ]
    lib.gmd_dd_engine_create.restype = c_int32
    lib.gmd_dd_engine_destroy.argtypes = [c_void_p]
    lib.gmd_dd_engine_destroy.restype = None
    lib.gmd_dd_engine_eval.argtypes = [
        c_void_p,
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
    ]
    lib.gmd_dd_engine_eval.restype = c_int32
    lib.gmd_dd_engine_run_stage.argtypes = [
        c_void_p,
        POINTER(_CStageDesc),
        POINTER(_CStageResult),
    ]
    lib.gmd_dd_engine_run_stage.restype = c_int32
    for fn_name in (
        "gmd_dd_engine_get_positions",
        "gmd_dd_engine_set_positions",
        "gmd_dd_engine_get_velocities",
        "gmd_dd_engine_set_velocities",
        "gmd_dd_engine_get_forces",
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = [c_void_p, POINTER(c_double)]
        fn.restype = c_int32
    lib.gmd_dd_engine_last_error.argtypes = [c_void_p]
    lib.gmd_dd_engine_last_error.restype = c_char_p

    lib.gmd_engine_eval.argtypes = [
        c_void_p,
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
    ]
    lib.gmd_engine_eval.restype = c_int32

    lib.gmd_engine_batch_eval_qmmm.argtypes = [
        POINTER(c_void_p),
        c_int32,
        POINTER(c_double),
        POINTER(POINTER(c_double)),
    ]
    lib.gmd_engine_batch_eval_qmmm.restype = c_int32

    lib.gmd_engine_batch_run_stage_qmmm.argtypes = [
        POINTER(c_void_p),
        c_int32,
        POINTER(_CStageDesc),
        POINTER(_CStageResult),
    ]
    lib.gmd_engine_batch_run_stage_qmmm.restype = c_int32

    lib.gmd_engine_run_stage.argtypes = [
        c_void_p,
        POINTER(_CStageDesc),
        POINTER(_CStageResult),
    ]
    lib.gmd_engine_run_stage.restype = c_int32

    lib.gmd_engine_run_nemd.argtypes = [
        c_void_p,
        POINTER(_CNemdDesc),
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
        c_int64,
        POINTER(_CNemdResult),
    ]
    lib.gmd_engine_run_nemd.restype = c_int32

    lib.gmd_engine_run_cv_stage.argtypes = [
        c_void_p,
        POINTER(_CCvStageDesc),
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
        c_int64,
        POINTER(_CCvStageResult),
    ]
    lib.gmd_engine_run_cv_stage.restype = c_int32

    lib.gmd_engine_n_atoms.argtypes = [c_void_p]
    lib.gmd_engine_n_atoms.restype = c_int32

    for fn_name in (
        "gmd_engine_get_positions",
        "gmd_engine_get_velocities",
        "gmd_engine_get_forces",
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = [c_void_p, POINTER(c_double)]
        fn.restype = c_int32

    for fn_name in ("gmd_engine_set_positions", "gmd_engine_set_velocities"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [c_void_p, POINTER(c_double)]
        fn.restype = c_int32

    lib.gmd_engine_get_box.argtypes = [c_void_p, POINTER(c_double), POINTER(c_double)]
    lib.gmd_engine_get_box.restype = c_int32

    lib.gmd_engine_set_box.argtypes = [c_void_p, POINTER(c_double), POINTER(c_double)]
    lib.gmd_engine_set_box.restype = c_int32

    lib.gmd_engine_get_cell.argtypes = [
        c_void_p,
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
    ]
    lib.gmd_engine_get_cell.restype = c_int32

    lib.gmd_engine_set_cell.argtypes = [
        c_void_p,
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
    ]
    lib.gmd_engine_set_cell.restype = c_int32

    lib.gmd_engine_last_error.argtypes = [c_void_p]
    lib.gmd_engine_last_error.restype = c_char_p

    lib.gmd_run_toml_file.argtypes = [c_char_p, c_int32]
    lib.gmd_run_toml_file.restype = c_int32

    if lib.gmd_api_version() != 1:
        raise RuntimeError(
            f"Incompatible libgmd_core.so ABI version: {lib.gmd_api_version()}"
        )

    _CORE_LIB = lib
    return lib


# ============================================================================
# Declarative Integrator / Ensemble Specs & StageResult
# ============================================================================
@dataclass(frozen=True)
class Integrator:
    ensemble: str
    dt_fs: float = 0.5
    temp_k: float = 300.0
    tau_fs: float = 100.0
    press_bar: float = 1.0
    tau_p_fs: float = 1000.0
    compressibility_bar_inv: float = 4.5e-5
    barostat_mode: str = "isotropic"
    press_target6_bar: tuple[float, float, float, float, float, float] | None = None
    surface_tension: float = (
        0.0  # total box surface tension in mN/m (1 mN/m = 100 bar*A)
    )


def NVE(*, dt_fs: float = 0.5) -> Integrator:
    return Integrator(ensemble="nve", dt_fs=dt_fs)


def CSVR(
    *, temp: float = 300.0, dt_fs: float = 0.5, tau_fs: float = 100.0
) -> Integrator:
    return Integrator(ensemble="nvt_csvr", dt_fs=dt_fs, temp_k=temp, tau_fs=tau_fs)


NVT = CSVR


def Langevin(
    *, temp: float = 300.0, dt_fs: float = 0.5, tau_fs: float = 100.0
) -> Integrator:
    return Integrator(ensemble="nvt_langevin", dt_fs=dt_fs, temp_k=temp, tau_fs=tau_fs)


def CRescale(
    *,
    temp: float = 300.0,
    press_bar: float | tuple[float, ...] | list[float] | np.ndarray | None = None,
    pressure: float | tuple[float, ...] | list[float] | np.ndarray | None = None,
    coupling: str | int | None = None,
    barostat_mode: str | int | None = None,
    surface_tension: float = 0.0,
    dt_fs: float = 0.5,
    tau_fs: float = 100.0,
    tau_p_fs: float = 1000.0,
    compressibility: float = 4.5e-5,
) -> Integrator:
    """Stochastic cell-rescaling (C-rescale) NPT / NPγT barostat (Bernetti & Bussi 2020).

    Args:
        temp: Target temperature in K.
        press_bar / pressure: Target pressure in bar. Accepts a scalar ``P``, 2-tuple ``(P_xy, P_z)``
            (for semi-isotropic coupling), 3-tuple ``(P_x, P_y, P_z)`` (anisotropic), or 6-tuple
            ``(P_xx, P_yy, P_zz, P_xy, P_xz, P_yz)`` (triclinic).
        coupling / barostat_mode: One of ``"isotropic"``, ``"semiisotropic"``, ``"anisotropic"``,
            or ``"triclinic"``. If omitted, inferred from ``pressure`` shape or ``surface_tension``.
        surface_tension: Optional total box surface tension ``gamma = L_z * (P_zz - P_xy)`` in
            ``mN/m`` (``1 mN/m = 100 bar*Angstrom``) for semi-isotropic interface/membrane runs.
    """
    p_raw = (
        pressure
        if pressure is not None
        else (press_bar if press_bar is not None else 1.0)
    )
    mode_arg = coupling if coupling is not None else barostat_mode

    p_tensor: tuple[float, float, float, float, float, float] | None = None
    inferred_mode = (
        "semiisotropic" if abs(float(surface_tension)) > 0.0 else "isotropic"
    )
    if isinstance(p_raw, (int, float, np.floating, np.integer)):
        p_scalar = float(p_raw)
    else:
        p_arr = np.asarray(p_raw, dtype=np.float64).reshape(-1)
        if p_arr.size == 1:
            p_scalar = float(p_arr[0])
        elif p_arr.size == 2:
            pxy, pz = float(p_arr[0]), float(p_arr[1])
            p_tensor = (pxy, pxy, pz, 0.0, 0.0, 0.0)
            p_scalar = (2.0 * pxy + pz) / 3.0
            inferred_mode = "semiisotropic"
        elif p_arr.size == 3:
            px, py, pz = float(p_arr[0]), float(p_arr[1]), float(p_arr[2])
            p_tensor = (px, py, pz, 0.0, 0.0, 0.0)
            p_scalar = (px + py + pz) / 3.0
            inferred_mode = "anisotropic"
        elif p_arr.size == 6:
            p_tensor = (
                float(p_arr[0]),
                float(p_arr[1]),
                float(p_arr[2]),
                float(p_arr[3]),
                float(p_arr[4]),
                float(p_arr[5]),
            )
            p_scalar = float((p_arr[0] + p_arr[1] + p_arr[2]) / 3.0)
            inferred_mode = "triclinic"
        else:
            raise ValueError(
                f"pressure must be scalar or length 2, 3, or 6; got length {p_arr.size}"
            )

    mode_str = _normalize_barostat_mode(
        mode_arg if mode_arg is not None else inferred_mode
    )
    return Integrator(
        ensemble="npt_crescale",
        dt_fs=dt_fs,
        temp_k=temp,
        tau_fs=tau_fs,
        press_bar=p_scalar,
        tau_p_fs=tau_p_fs,
        compressibility_bar_inv=compressibility,
        barostat_mode=mode_str,
        press_target6_bar=p_tensor,
        surface_tension=float(surface_tension),
    )


NPT = CRescale


@dataclass(frozen=True)
class ProgressEvent:
    """Structured step-level progress event emitted during MD, minimization, or NEMD runs.

    Attributes
    ----------
    stage : str
        Name of the active execution stage (e.g. ``"equilibration"``, ``"warmup"``,
        ``"production"``, or ``"minimize"``).
    step : int
        Number of completed steps within ``stage``.
    total_steps : int
        Total planned steps for ``stage``.
    elapsed_seconds : float
        Wall-clock seconds elapsed since the start of ``stage``.
    steps_per_second : float
        Measured throughput in completed steps per second.
    ns_per_day : float
        Measured throughput in simulated nanoseconds per day (``0.0`` for minimization).
    eta_seconds : float
        Estimated remaining wall-clock seconds for ``stage``.
    """

    stage: str
    step: int
    total_steps: int
    elapsed_seconds: float
    steps_per_second: float
    ns_per_day: float
    eta_seconds: float

    @property
    def fraction(self) -> float:
        """Completed fraction of the current stage in ``[0.0, 1.0]``."""
        if self.total_steps <= 0:
            return 1.0
        return min(1.0, max(0.0, self.step / self.total_steps))

    @property
    def percent(self) -> float:
        """Completed percentage of the current stage in ``[0.0, 100.0]``."""
        return 100.0 * self.fraction

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSON-friendly dictionary for status files or structured loggers."""
        return {
            "stage": self.stage,
            "step": self.step,
            "total_steps": self.total_steps,
            "fraction": self.fraction,
            "percent": self.percent,
            "elapsed_seconds": self.elapsed_seconds,
            "steps_per_second": self.steps_per_second,
            "ns_per_day": self.ns_per_day,
            "eta_seconds": self.eta_seconds,
        }

    def format_line(self) -> str:
        """Return a single human-readable progress status line."""
        base = (
            f"[gmd:progress] stage={self.stage} step={self.step}/{self.total_steps} "
            f"({self.percent:.1f}%) elapsed={self.elapsed_seconds:.2f}s "
            f"rate={self.steps_per_second:.2f} steps/s"
        )
        if self.ns_per_day > 0.0:
            base += f" ({self.ns_per_day:.3f} ns/day)"
        return f"{base} eta={self.eta_seconds:.2f}s"


def _prepare_progress_binding(
    progress_every_steps: int | None,
    progress_callback: Callable[[ProgressEvent], Any] | None,
    *,
    default_steps: int,
) -> tuple[int, Any, list[BaseException]]:
    """Validate and bind progress reporting arguments to C ABI fields.

    Returns ``(every_steps, c_callback, exc_box)``. Callers must keep ``c_callback``
    alive across the native call and re-raise ``exc_box[0]`` if populated.
    """
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable or None")

    if progress_every_steps is not None:
        if isinstance(progress_every_steps, bool) or not isinstance(
            progress_every_steps, numbers.Integral
        ):
            raise TypeError(
                "progress_every_steps must be an int or None, "
                f"got {type(progress_every_steps).__name__}"
            )
        every = int(progress_every_steps)
        if every < 0:
            raise ValueError(f"progress_every_steps must be >= 0, got {every}")
    elif progress_callback is not None:
        every = max(1, int(default_steps) // 10) if default_steps > 0 else 1
    else:
        every = 0

    exc_box: list[BaseException] = []
    if every == 0 or progress_callback is None:
        return every, _NULL_PROGRESS_CALLBACK, exc_box

    def _trampoline(ev_ptr: Any, _user_data: Any) -> int:
        try:
            c_ev = ev_ptr.contents
            stage_s = (
                c_ev.stage.decode("utf-8", errors="replace")
                if c_ev.stage
                else "production"
            )
            py_ev = ProgressEvent(
                stage=stage_s,
                step=int(c_ev.step),
                total_steps=int(c_ev.total_steps),
                elapsed_seconds=float(c_ev.elapsed_seconds),
                steps_per_second=float(c_ev.steps_per_second),
                ns_per_day=float(c_ev.ns_per_day),
                eta_seconds=float(c_ev.eta_seconds),
            )
            ret = progress_callback(py_ev)
            return 1 if ret is False else 0
        except BaseException as exc:  # noqa: BLE001 - ctypes FFI boundary must capture & re-raise
            exc_box.append(exc)
            return 1

    return every, _C_PROGRESS_CALLBACK(_trampoline), exc_box


@dataclass(frozen=True)
class StageResult:
    steps_completed: int
    rebuilds: int
    wall_seconds: float
    ms_per_step: float
    ns_per_day: float
    final_pe_ev: float
    final_ke_ev: float
    final_temp_k: float
    final_press_bar: float
    final_fmax_ev_ang: float
    final_volume_ang3: float
    nve_drift_mev_per_atom: float
    virial6_ev: np.ndarray
    converged: bool
    final_press6_bar: np.ndarray | None = None
    final_box_ang: np.ndarray | None = None
    final_tilt_ang: np.ndarray | None = None

    @property
    def final_cell(self) -> np.ndarray:
        """Return final ``(3, 3)`` row-vector cell matrix after the stage."""
        b = (
            self.final_box_ang
            if self.final_box_ang is not None
            else np.zeros(3, dtype=np.float64)
        )
        t = (
            self.final_tilt_ang
            if self.final_tilt_ang is not None
            else np.zeros(3, dtype=np.float64)
        )
        return cell_from_box_tilt(b, t)

    @classmethod
    def _from_c(cls, cr: _CStageResult) -> StageResult:
        return cls(
            steps_completed=int(cr.steps_completed),
            rebuilds=int(cr.rebuilds),
            wall_seconds=float(cr.wall_seconds),
            ms_per_step=float(cr.ms_per_step),
            ns_per_day=float(cr.ns_per_day),
            final_pe_ev=float(cr.final_pe_ev),
            final_ke_ev=float(cr.final_ke_ev),
            final_temp_k=float(cr.final_temp_k),
            final_press_bar=float(cr.final_press_bar),
            final_fmax_ev_ang=float(cr.final_fmax_ev_ang),
            final_volume_ang3=float(cr.final_volume_ang3),
            nve_drift_mev_per_atom=float(cr.nve_drift_mev_per_atom),
            virial6_ev=np.array([cr.virial6_ev[i] for i in range(6)], dtype=np.float64),
            converged=bool(cr.converged),
            final_press6_bar=np.array(
                [cr.final_press6_bar[i] for i in range(6)], dtype=np.float64
            ),
            final_box_ang=np.array(
                [cr.final_box_ang[i] for i in range(3)], dtype=np.float64
            ),
            final_tilt_ang=np.array(
                [cr.final_tilt_ang[i] for i in range(3)], dtype=np.float64
            ),
        )


def _ptr_f64(arr: np.ndarray | None) -> Any:
    if arr is None or arr.size == 0:
        return None
    return arr.ctypes.data_as(POINTER(c_double))


def _ptr_i32(arr: np.ndarray | None) -> Any:
    if arr is None or arr.size == 0:
        return None
    return arr.ctypes.data_as(POINTER(c_int32))


def _populate_c_topology(tp: Topology, ctopo: _CTopologyDesc) -> None:
    ctopo.n_bonds = tp.n_bonds
    ctopo.bond_atoms = _ptr_i32(tp.bond_atoms)
    ctopo.bond_params = _ptr_f64(tp.bond_params)
    ctopo.n_angles = tp.n_angles
    ctopo.angle_atoms = _ptr_i32(tp.angle_atoms)
    ctopo.angle_params = _ptr_f64(tp.angle_params)
    ctopo.n_dihedrals = tp.n_dihedrals
    ctopo.dihedral_atoms = _ptr_i32(tp.dihedral_atoms)
    ctopo.dihedral_params = _ptr_f64(tp.dihedral_params)
    ctopo.enable_nonbonded = 1 if tp.enable_nonbonded else 0
    ctopo.nb_rcut_ang = float(tp.nb_rcut_ang)
    ctopo.coul_alpha = float(tp.coul_alpha)
    ctopo.comb_rule = int(tp.comb_rule)
    ctopo.charges = _ptr_f64(tp.charges)
    ctopo.sigma = _ptr_f64(tp.sigma)
    ctopo.epsilon = _ptr_f64(tp.epsilon)
    ctopo.n_exclusions = tp.n_exclusions
    ctopo.excl_pairs = _ptr_i32(tp.excl_pairs)
    ctopo.n_pairs14 = tp.n_pairs14
    ctopo.pairs14_atoms = _ptr_i32(tp.pairs14_atoms)
    ctopo.pairs14_scales = _ptr_f64(tp.pairs14_scales)
    ctopo.coul_method = tp.coul_method_code
    ctopo.pme_grid_spacing = float(tp.pme_grid_spacing)
    ctopo.disp_lrc = 1 if tp.disp_lrc else 0
    ctopo.n_lj_types = tp.n_lj_types
    ctopo.atom_lj_types = _ptr_i32(tp.atom_lj_types)
    ctopo.lj_sigma_table = _ptr_f64(tp.lj_sigma_table)
    ctopo.lj_epsilon_table = _ptr_f64(tp.lj_epsilon_table)
    ctopo.n_vsites = tp.n_vsites
    ctopo.vsite_types = _ptr_i32(tp.vsite_types)
    ctopo.vsite_atoms = _ptr_i32(tp.vsite_atoms)
    ctopo.vsite_params = _ptr_f64(tp.vsite_params)
    ctopo.lj_form = tp.lj_form_code
    ctopo.n_urey_bradley = tp.n_urey_bradley
    ctopo.ub_atoms = _ptr_i32(tp.ub_atoms)
    ctopo.ub_params = _ptr_f64(tp.ub_params)
    ctopo.n_impropers = tp.n_impropers
    ctopo.improper_atoms = _ptr_i32(tp.improper_atoms)
    ctopo.improper_params = _ptr_f64(tp.improper_params)
    ctopo.n_cmaps = tp.n_cmaps
    ctopo.n_cmap_tables = tp.n_cmap_tables
    ctopo.cmap_grid_dim = tp.cmap_grid_dim
    ctopo.cmap_atoms = _ptr_i32(tp.cmap_atoms)
    ctopo.cmap_tables = _ptr_f64(tp.cmap_tables)
    ctopo.n_quartic_bonds = tp.n_quartic_bonds
    ctopo.qbond_atoms = _ptr_i32(tp.qbond_atoms)
    ctopo.qbond_params = _ptr_f64(tp.qbond_params)
    ctopo.n_bond_angle_cross = tp.n_bond_angle_cross
    ctopo.ba_atoms = _ptr_i32(tp.ba_atoms)
    ctopo.ba_params = _ptr_f64(tp.ba_params)
    ctopo.n_settle = tp.n_settle
    ctopo.settle_atoms = _ptr_i32(tp.settle_atoms)
    ctopo.settle_params = _ptr_f64(tp.settle_params)
    ctopo.n_constraints = tp.n_constraints
    ctopo.constraint_atoms = _ptr_i32(tp.constraint_atoms)
    ctopo.constraint_dists = _ptr_f64(tp.constraint_dists)
    ctopo.mixed_precision = 1 if tp.mixed_precision else 0


class Simulation:
    """GPU-resident or Multi-Core OpenMP molecular dynamics & energy minimization session."""

    def __init__(
        self,
        system: System,
        potential: PotentialBundle | str | Path | None = None,
        integrator: Integrator | None = None,
        *,
        constraints: str | None = None,
        skin: float | None = None,
        seed: int = 12345,
        device: str = "auto",
        threads: int = 0,
        device_id: int = 0,
    ) -> None:
        self._lib = _load_core_lib()
        self._handle = c_void_p(None)
        self.system = system.copy()
        if constraints is not None:
            self.system.apply_constraints(constraints)
        self.bundle = make_potential(potential)
        self.integrator = integrator if integrator is not None else NVE()
        self.seed = int(seed)
        self._has_initialized_vel = system.velocities is not None

        sp_names, atom_sp = self.system.species_encoding()
        sp_bytes = [s.encode("utf-8") for s in sp_names]
        c_sp_arr = (c_char_p * len(sp_bytes))(*sp_bytes)

        csys = _CSystemDesc()
        csys.n_atoms = self.system.n_atoms
        csys.n_species = len(sp_names)
        csys.species_names = c_sp_arr
        csys.atom_species = _ptr_i32(atom_sp)
        csys.masses = _ptr_f64(self.system.masses)
        csys.positions = _ptr_f64(self.system.positions)
        csys.velocities = _ptr_f64(self.system.velocities)
        csys.atom_ids = _ptr_i32(self.system.atom_ids)
        for a in range(3):
            csys.lo[a] = float(self.system.lo[a])
            csys.box[a] = float(self.system.box[a])
            csys.tilt[a] = float(self.system.tilt[a])
            csys.pbc[a] = 1 if self.system.pbc[a] else 0

        so_bytes = [str(p).encode("utf-8") for p in self.bundle.so_paths]
        w_paths = (
            self.bundle.weights_paths
            if len(self.bundle.weights_paths) == len(self.bundle.so_paths)
            else (None,) * len(self.bundle.so_paths)
        )
        w_bytes = [str(w).encode("utf-8") if w is not None else None for w in w_paths]
        scales = self.bundle.resolved_scales()
        act_sp = self.bundle.resolved_active_species()
        act_at = self.bundle.resolved_active_atoms()
        dprc_modes = self.bundle.resolved_dprc_modes()
        dprc_cuts = self.bundle.resolved_dprc_env_cutoffs()
        dprc_types = self.bundle.resolved_dprc_atom_types()
        act_keepalive: list[np.ndarray] = []
        n_mod = len(so_bytes)
        c_models = (_CModelBundle * max(1, n_mod))()
        for m in range(n_mod):
            c_models[m].so_path = so_bytes[m]
            c_models[m].weights_path = w_bytes[m]
            c_models[m].scale = float(scales[m])
            c_models[m].has_scale = 1 if float(scales[m]) != 1.0 else 0
            c_models[m].dprc_mode = 1 if dprc_modes[m] else 0
            c_models[m].dprc_env_cutoff = float(dprc_cuts[m])
            if dprc_types[m] is not None:
                arr_dt = np.ascontiguousarray(dprc_types[m], dtype=np.int32)
                if arr_dt.size != self.system.n_atoms:
                    raise ValueError(
                        f"dprc atom_types length ({arr_dt.size}) must equal system.n_atoms ({self.system.n_atoms})"
                    )
                act_keepalive.append(arr_dt)
                c_models[m].dprc_atom_types = _ptr_i32(arr_dt)
            else:
                c_models[m].dprc_atom_types = None
            idx_list: list[int] | None = None
            act_at_m = act_at[m]
            act_sp_m = act_sp[m]
            if act_at_m is not None:
                idx_list = list(act_at_m)
            elif act_sp_m is not None:
                sp_set = set(act_sp_m)
                idx_list = [
                    i for i, sym in enumerate(self.system.symbols) if sym in sp_set
                ]
                if not idx_list:
                    raise ValueError(
                        f"Hybrid sub-potential species filter {act_sp[m]!r} matched 0 atoms in system"
                    )
            if idx_list is not None:
                arr_idx = np.ascontiguousarray(idx_list, dtype=np.int32)
                act_keepalive.append(arr_idx)
                c_models[m].n_active_atoms = int(arr_idx.size)
                c_models[m].active_atoms = _ptr_i32(arr_idx)
            else:
                c_models[m].n_active_atoms = 0
                c_models[m].active_atoms = None

        ctopo = _CTopologyDesc()
        use_topo = self.bundle.include_topology and (self.system.topology is not None)
        if use_topo and self.system.topology is not None:
            _populate_c_topology(self.system.topology, ctopo)

        cqmmm = _CQmmmDesc()
        qmmm_bytes_keepalive: list[bytes] = []
        use_qmmm = self.bundle.qmmm is not None
        if use_qmmm and self.bundle.qmmm is not None:
            qc = self.bundle.qmmm

            def _b(s: str) -> bytes | None:
                if not s:
                    return None
                enc = s.encode("utf-8")
                qmmm_bytes_keepalive.append(enc)
                return enc

            cqmmm.engine = _b(qc.engine)
            cqmmm.lib_path = _b(qc.lib_path)
            cqmmm.method = _b(qc.method)
            cqmmm.basis = _b(qc.basis)
            cqmmm.aux_basis = _b(qc.aux_basis)
            cqmmm.df_mode = _b(qc.df_mode)
            cqmmm.precision = _b(qc.precision)
            cqmmm.initial_guess = _b(qc.initial_guess)
            cqmmm.backend = _b(qc.backend)
            cqmmm.device_id = int(qc.device_id)
            cqmmm.charge = int(qc.charge)
            cqmmm.multiplicity = int(qc.multiplicity)
            cqmmm.etemp_k = float(qc.etemp_k)
            cqmmm.max_iterations = int(qc.max_iterations)
            cqmmm.energy_tol = float(qc.energy_tol)
            cqmmm.density_tol = float(qc.density_tol)
            cqmmm.mm_hardness = float(qc.mm_hardness)
            cqmmm.cutoff_ang = float(qc.cutoff_ang)
            cqmmm.periodic = 1 if qc.periodic else 0
            cqmmm.image_alpha = float(qc.image_alpha)
            if len(qc.image_kmax) != 3:
                raise ValueError(
                    f"QMMMConfig.image_kmax must have 3 entries, got {len(qc.image_kmax)}"
                )
            for d in range(3):
                cqmmm.image_kmax[d] = int(qc.image_kmax[d])
            cqmmm.image_ksqmax = int(qc.image_ksqmax)
            arr_qa = np.ascontiguousarray(qc.qm_atoms, dtype=np.int32).ravel()
            arr_qz = np.ascontiguousarray(qc.qm_atomic_numbers, dtype=np.int32).ravel()
            if arr_qa.size == 0 or arr_qa.size != arr_qz.size:
                raise ValueError(
                    f"QMMMConfig requires non-empty equal-length qm_atoms ({arr_qa.size}) "
                    f"and qm_atomic_numbers ({arr_qz.size})"
                )
            act_keepalive.extend([arr_qa, arr_qz])
            cqmmm.n_qm_atoms = int(arr_qa.size)
            cqmmm.qm_atoms = _ptr_i32(arr_qa)
            cqmmm.qm_atomic_numbers = _ptr_i32(arr_qz)
            arr_lq = np.ascontiguousarray(qc.link_qm_atoms, dtype=np.int32).ravel()
            arr_lm = np.ascontiguousarray(qc.link_mm_atoms, dtype=np.int32).ravel()
            if arr_lq.size != arr_lm.size:
                raise ValueError(
                    f"QMMMConfig requires equal-length link_qm_atoms ({arr_lq.size}) "
                    f"and link_mm_atoms ({arr_lm.size})"
                )
            act_keepalive.extend([arr_lq, arr_lm])
            cqmmm.n_links = int(arr_lq.size)
            cqmmm.link_qm_atoms = _ptr_i32(arr_lq) if arr_lq.size > 0 else None
            cqmmm.link_mm_atoms = _ptr_i32(arr_lm) if arr_lm.size > 0 else None
            cqmmm.link_atomic_number = int(qc.link_atomic_number)
            cqmmm.link_use_scale = 1 if qc.link_use_scale else 0
            cqmmm.link_distance = float(qc.link_distance)
            cqmmm.link_scale = float(qc.link_scale)

        cpot = _CPotentialDesc()
        cpot.n_models = n_mod
        cpot.models = c_models if n_mod > 0 else None
        cpot.topology = ctypes.pointer(ctopo) if use_topo else None
        cpot.skin_ang = float(skin if skin is not None else self.bundle.skin_ang)
        cpot.qmmm = ctypes.pointer(cqmmm) if use_qmmm else None

        dev_bytes = str(device).encode("utf-8")
        copts = _CExecOptions()
        copts.backend = dev_bytes
        copts.num_threads = int(threads)
        copts.device_id = int(device_id)

        handle = c_void_p(None)
        rc = self._lib.gmd_engine_create_ex(
            ctypes.byref(csys),
            ctypes.byref(cpot),
            ctypes.byref(copts),
            ctypes.byref(handle),
        )
        if rc != 0 or not handle.value:
            err = self._lib.gmd_engine_last_error(None)
            msg = err.decode("utf-8", errors="replace") if err else "unknown error"
            raise RuntimeError(f"Failed to create GenerativeMD engine: {msg}")
        self._handle = handle

    @property
    def backend(self) -> str:
        b = self._lib.gmd_engine_backend(self._handle)
        return b.decode("utf-8") if b else ""

    @property
    def num_threads(self) -> int:
        return int(self._lib.gmd_engine_num_threads(self._handle))

    def close(self) -> None:
        if getattr(self, "_handle", None) is not None and self._handle.value:
            self._lib.gmd_engine_destroy(self._handle)
            self._handle = c_void_p(None)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _check_rc(self, rc: int) -> None:
        if rc != 0:
            err = self._lib.gmd_engine_last_error(self._handle)
            msg = err.decode("utf-8", errors="replace") if err else "unknown error"
            raise RuntimeError(f"GenerativeMD engine error: {msg}")

    @property
    def n_atoms(self) -> int:
        return self.system.n_atoms

    def eval(
        self, *, compute_virial: bool = True
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Evaluate single-point `(potential_energy_ev, forces_N3_ev_ang, virial6_ev)` on GPU."""
        pe = c_double(0.0)
        forces = np.empty((self.n_atoms, 3), dtype=np.float64)
        vir = np.zeros(6, dtype=np.float64)
        rc = self._lib.gmd_engine_eval(
            self._handle,
            ctypes.byref(pe),
            _ptr_f64(forces),
            _ptr_f64(vir) if compute_virial else None,
        )
        self._check_rc(rc)
        return float(pe.value), forces, vir

    @property
    def potential_energy(self) -> float:
        pe = c_double(0.0)
        self._check_rc(
            self._lib.gmd_engine_eval(self._handle, ctypes.byref(pe), None, None)
        )
        return float(pe.value)

    @property
    def positions(self) -> np.ndarray:
        out = np.empty((self.n_atoms, 3), dtype=np.float64)
        self._check_rc(self._lib.gmd_engine_get_positions(self._handle, _ptr_f64(out)))
        return out

    @positions.setter
    def positions(self, xyz: np.ndarray) -> None:
        arr = np.ascontiguousarray(xyz, dtype=np.float64).reshape(self.n_atoms, 3)
        self._check_rc(self._lib.gmd_engine_set_positions(self._handle, _ptr_f64(arr)))

    @property
    def velocities(self) -> np.ndarray:
        out = np.empty((self.n_atoms, 3), dtype=np.float64)
        self._check_rc(self._lib.gmd_engine_get_velocities(self._handle, _ptr_f64(out)))
        return out

    @velocities.setter
    def velocities(self, vel: np.ndarray) -> None:
        arr = np.ascontiguousarray(vel, dtype=np.float64).reshape(self.n_atoms, 3)
        self._check_rc(self._lib.gmd_engine_set_velocities(self._handle, _ptr_f64(arr)))
        self._has_initialized_vel = True

    @property
    def forces(self) -> np.ndarray:
        out = np.empty((self.n_atoms, 3), dtype=np.float64)
        self._check_rc(self._lib.gmd_engine_get_forces(self._handle, _ptr_f64(out)))
        return out

    @property
    def box(self) -> np.ndarray:
        lo = np.empty(3, dtype=np.float64)
        bx = np.empty(3, dtype=np.float64)
        self._check_rc(
            self._lib.gmd_engine_get_box(self._handle, _ptr_f64(lo), _ptr_f64(bx))
        )
        return bx

    @box.setter
    def box(self, new_box: np.ndarray | tuple[float, float, float]) -> None:
        lo = np.empty(3, dtype=np.float64)
        cur = np.empty(3, dtype=np.float64)
        self._check_rc(
            self._lib.gmd_engine_get_box(self._handle, _ptr_f64(lo), _ptr_f64(cur))
        )
        bx = np.ascontiguousarray(new_box, dtype=np.float64).reshape(3)
        self._check_rc(
            self._lib.gmd_engine_set_box(self._handle, _ptr_f64(lo), _ptr_f64(bx))
        )

    @property
    def tilt(self) -> np.ndarray:
        lo = np.empty(3, dtype=np.float64)
        bx = np.empty(3, dtype=np.float64)
        tl = np.empty(3, dtype=np.float64)
        self._check_rc(
            self._lib.gmd_engine_get_cell(
                self._handle, _ptr_f64(lo), _ptr_f64(bx), _ptr_f64(tl)
            )
        )
        return tl

    @tilt.setter
    def tilt(self, new_tilt: np.ndarray | tuple[float, float, float]) -> None:
        lo = np.empty(3, dtype=np.float64)
        bx = np.empty(3, dtype=np.float64)
        cur_tl = np.empty(3, dtype=np.float64)
        self._check_rc(
            self._lib.gmd_engine_get_cell(
                self._handle, _ptr_f64(lo), _ptr_f64(bx), _ptr_f64(cur_tl)
            )
        )
        tl = np.ascontiguousarray(new_tilt, dtype=np.float64).reshape(3)
        self._check_rc(
            self._lib.gmd_engine_set_cell(
                self._handle, _ptr_f64(lo), _ptr_f64(bx), _ptr_f64(tl)
            )
        )

    @property
    def cell(self) -> np.ndarray:
        """Return live ``(3, 3)`` row-vector cell matrix ``[[lx, 0, 0], [xy, ly, 0], [xz, yz, lz]]``."""
        lo = np.empty(3, dtype=np.float64)
        bx = np.empty(3, dtype=np.float64)
        tl = np.empty(3, dtype=np.float64)
        self._check_rc(
            self._lib.gmd_engine_get_cell(
                self._handle, _ptr_f64(lo), _ptr_f64(bx), _ptr_f64(tl)
            )
        )
        return cell_from_box_tilt(bx, tl)

    @cell.setter
    def cell(self, new_cell: np.ndarray | list[list[float]]) -> None:
        lo = np.empty(3, dtype=np.float64)
        cur_bx = np.empty(3, dtype=np.float64)
        cur_tl = np.empty(3, dtype=np.float64)
        self._check_rc(
            self._lib.gmd_engine_get_cell(
                self._handle, _ptr_f64(lo), _ptr_f64(cur_bx), _ptr_f64(cur_tl)
            )
        )
        bx, tl, _, _, _, rot = canonicalize_cell(np.asarray(new_cell, dtype=np.float64))
        if not np.allclose(rot, np.eye(3), atol=1e-12):
            self.positions = self.positions @ rot.T
            self.velocities = self.velocities @ rot.T
            lo = np.ascontiguousarray(rot @ lo, dtype=np.float64)
        self._check_rc(
            self._lib.gmd_engine_set_cell(
                self._handle, _ptr_f64(lo), _ptr_f64(bx), _ptr_f64(tl)
            )
        )

    def minimize(
        self,
        *,
        fmax: float = 0.05,
        steps: int = 1000,
        max_step: float = 0.10,
        dt_fs: float = 1.0,
        method: str = "fire",
        relax_cell: bool | str | Sequence[bool] | None = None,
        couple: str | None = None,
        target_pressure: float | Sequence[float] = 0.0,
        pmax_bar: float = 1.0,
        lbfgs_memory: int = 10,
        virial: bool | None = None,
        thermo: int = 0,
        traj: str | Path | None = None,
        traj_every: int = 10,
        verbose: bool = False,
        stage_name: str | None = None,
        progress_every_steps: int | None = None,
        progress_callback: Callable[[ProgressEvent], Any] | None = None,
    ) -> StageResult:
        """Relax atomic coordinates (and optionally cell parameters) on GPU or CPU.

        Parameters
        ----------
        fmax : float
            Force convergence threshold ``max_i |F_i|`` in eV/A (default 0.05).
        steps : int
            Maximum minimization iterations.
        max_step : float
            Maximum per-step atomic displacement in Angstrom (default 0.10).
        dt_fs : float
            Initial FIRE timestep in fs (ignored by CG / L-BFGS).
        method : {"fire", "cg", "lbfgs"}
            Minimization algorithm: FIRE 2.0 (``"fire"``), Polak-Ribiere+
            Conjugate Gradient (``"cg"``), or Nocedal two-loop L-BFGS (``"lbfgs"``).
        relax_cell : bool | str | Sequence[bool] | None
            Optional LAMMPS ``fix box/relax``-style cell relaxation mask:

            - ``None`` or ``False``: fixed cell (default).
            - ``True`` or ``"iso"`` / ``"isotropic"``: isotropic 3D cell relaxation.
            - ``"aniso"`` / ``"anisotropic"``: independent (x, y, z) lengths.
            - ``"xy"``: coupled (x, y) slab/bilayer relaxation with fixed z vacuum.
            - ``"z"`` / ``"1d"``: 1D axial relaxation along z with fixed x, y vacuum.
            - ``"triclinic"`` / ``"full"``: all 6 cell components (xx, yy, zz, xy, xz, yz).
            - 3-element bool sequence ``(rx, ry, rz)`` or 6-element bool sequence
              ``(xx, yy, zz, xy, xz, yz)`` for arbitrary selective axis relaxation.
        couple : {"none", "aniso", "iso", "xy"} | None
            Cell-axis coupling mode overriding the default inferred from ``relax_cell``.
        target_pressure : float | Sequence[float]
            Target pressure/stress in bar: scalar isotropic ``P``, 3-tuple
            ``(Px, Py, Pz)``, or 6-tuple ``(Pxx, Pyy, Pzz, Pxy, Pxz, Pyz)``.
        pmax_bar : float
            Active cell-stress convergence tolerance in bar when ``relax_cell`` is enabled.
        lbfgs_memory : int
            History depth ``m`` for ``method="lbfgs"`` (default 10).
        """
        style_s = str(method).strip().lower()
        if style_s in ("l-bfgs", "l_bfgs"):
            style_s = "lbfgs"
        if style_s not in ("fire", "cg", "lbfgs"):
            raise ValueError(
                f"Unknown minimize method {method!r}; expected 'fire', 'cg', or 'lbfgs'"
            )

        mask6 = [0, 0, 0, 0, 0, 0]
        couple_id = 0
        if relax_cell is True:
            mask6 = [1, 1, 1, 0, 0, 0]
            couple_id = 1
        elif isinstance(relax_cell, str):
            rc_s = relax_cell.strip().lower()
            if rc_s in ("none", "false", "fixed", ""):
                pass
            elif rc_s in ("iso", "isotropic"):
                mask6 = [1, 1, 1, 0, 0, 0]
                couple_id = 1
            elif rc_s in ("aniso", "anisotropic"):
                mask6 = [1, 1, 1, 0, 0, 0]
                couple_id = 0
            elif rc_s == "xy":
                mask6 = [1, 1, 0, 0, 0, 0]
                couple_id = 2
            elif rc_s in ("z", "1d"):
                mask6 = [0, 0, 1, 0, 0, 0]
                couple_id = 0
            elif rc_s in ("triclinic", "full"):
                mask6 = [1, 1, 1, 1, 1, 1]
                couple_id = 0
            else:
                raise ValueError(
                    f"Unknown relax_cell preset {relax_cell!r}; expected bool, "
                    "'iso', 'aniso', 'xy', 'z', 'triclinic', or 3-/6-bool sequence"
                )
        elif relax_cell is not None and relax_cell is not False:
            seq = list(relax_cell)
            if len(seq) not in (3, 6):
                raise ValueError(
                    f"relax_cell sequence must have length 3 or 6, got {len(seq)}"
                )
            for idx, flag in enumerate(seq):
                mask6[idx] = 1 if bool(flag) else 0

        if couple is not None:
            cp_s = str(couple).strip().lower()
            if cp_s in ("none", "aniso", "anisotropic"):
                couple_id = 0
            elif cp_s in ("iso", "isotropic"):
                couple_id = 1
            elif cp_s == "xy":
                couple_id = 2
            else:
                raise ValueError(
                    f"Unknown couple mode {couple!r}; expected 'none', 'aniso', 'iso', or 'xy'"
                )

        if int(lbfgs_memory) < 1:
            raise ValueError(f"lbfgs_memory must be >= 1, got {lbfgs_memory}")
        if float(pmax_bar) <= 0.0:
            raise ValueError(f"pmax_bar must be positive, got {pmax_bar}")
        any_relax = any(mask6)
        if any_relax:
            pbc_flags = tuple(bool(b) for b in self.system.pbc)
            for ax_i, ax_name in enumerate(("x", "y", "z")):
                if mask6[ax_i] and not pbc_flags[ax_i]:
                    raise ValueError(
                        f"Cannot relax non-periodic cell axis '{ax_name}' "
                        f"(system.pbc={pbc_flags}); disable relax_cell along non-periodic axes."
                    )
            for comp_i, (a, b, cname) in (
                (3, (0, 1, "xy")),
                (4, (0, 2, "xz")),
                (5, (1, 2, "yz")),
            ):
                if mask6[comp_i] and not (pbc_flags[a] and pbc_flags[b]):
                    raise ValueError(
                        f"Cannot relax triclinic '{cname}' shear component when "
                        f"system.pbc={pbc_flags} is non-periodic along that plane."
                    )
        sd = _CStageDesc()
        min_name_b = (stage_name if stage_name is not None else "minimize").encode(
            "utf-8"
        )
        sd.name = min_name_b
        sd.ensemble = b"minimize"
        sd.steps = int(steps)
        sd.warmup = 0
        sd.dt_fs = float(dt_fs)
        sd.fmax_ev_ang = float(fmax)
        sd.max_step_ang = float(max_step)
        sd.thermo_every = int(thermo)
        sd.check_every = 1
        sd.compute_virial = 1 if (any_relax if virial is None else virial) else 0
        style_b = style_s.encode("utf-8")
        sd.min_style = style_b
        for c_i in range(6):
            sd.relax_cell_mask[c_i] = mask6[c_i]
        sd.relax_cell_couple = int(couple_id)
        sd.pmax_bar = float(pmax_bar)
        sd.lbfgs_memory = int(lbfgs_memory)
        if isinstance(target_pressure, bool):
            raise TypeError(
                "target_pressure must be a float or sequence of floats, not bool"
            )
        if isinstance(target_pressure, (int, float, np.number)):
            sd.press_bar = float(target_pressure)
            sd.has_press_tensor = 0
        else:
            tp_seq = [float(v) for v in target_pressure]
            if len(tp_seq) == 3:
                tp6 = [tp_seq[0], tp_seq[1], tp_seq[2], 0.0, 0.0, 0.0]
            elif len(tp_seq) == 6:
                tp6 = tp_seq
            else:
                raise ValueError(
                    f"target_pressure sequence must have length 3 or 6, got {len(tp_seq)}"
                )
            sd.has_press_tensor = 1
            sd.press_bar = (tp6[0] + tp6[1] + tp6[2]) / 3.0
            for c_i in range(6):
                sd.press_target6_bar[c_i] = tp6[c_i]
        traj_b = str(traj).encode("utf-8") if traj is not None else None
        sd.traj_path = traj_b
        sd.traj_every = int(traj_every) if traj is not None else 0
        sd.verbose = 1 if verbose else 0
        prog_every, prog_cb, prog_exc = _prepare_progress_binding(
            progress_every_steps, progress_callback, default_steps=int(steps)
        )
        sd.progress_every_steps = prog_every
        sd.progress_callback = prog_cb
        sd.progress_user_data = None

        cr = _CStageResult()
        # Minimization zeroes (or overwrites with fictitious FIRE) velocities even if aborted.
        self._has_initialized_vel = False
        rc = self._lib.gmd_engine_run_stage(
            self._handle, ctypes.byref(sd), ctypes.byref(cr)
        )
        if prog_exc:
            raise prog_exc[0]
        self._check_rc(rc)
        return StageResult._from_c(cr)

    def run(
        self,
        steps: int,
        *,
        warmup: int = 0,
        integrator: Integrator | None = None,
        init_temp: float | None = None,
        thermo: int = 0,
        check_every: int | None = None,
        virial: bool = False,
        traj: str | Path | None = None,
        traj_every: int = 100,
        traj_append: bool = False,
        dump_forces: str | Path | None = None,
        seed: int | None = None,
        verbose: bool = False,
        stage_name: str | None = None,
        progress_every_steps: int | None = None,
        progress_callback: Callable[[ProgressEvent], Any] | None = None,
    ) -> StageResult:
        """Execute ``steps`` GPU-resident MD steps without Python per-step overhead."""
        integ = integrator if integrator is not None else self.integrator
        self.integrator = integ

        if init_temp is not None:
            init_t = float(init_temp)
            self._has_initialized_vel = True
        elif not self._has_initialized_vel and integ.ensemble != "nve":
            init_t = float(integ.temp_k)
            self._has_initialized_vel = True
        else:
            init_t = -1.0
            self._has_initialized_vel = True

        ens_b = integ.ensemble.encode("utf-8")
        name_b = (stage_name if stage_name is not None else "production").encode(
            "utf-8"
        )
        traj_b = str(traj).encode("utf-8") if traj is not None else None
        dump_b = str(dump_forces).encode("utf-8") if dump_forces is not None else None

        sd = _CStageDesc()
        sd.name = name_b
        sd.ensemble = ens_b
        sd.steps = int(steps)
        sd.warmup = int(warmup)
        sd.dt_fs = float(integ.dt_fs)
        sd.temp_k = float(integ.temp_k)
        sd.tau_fs = float(integ.tau_fs)
        sd.init_temp_k = init_t
        sd.press_bar = float(integ.press_bar)
        sd.tau_p_fs = float(integ.tau_p_fs)
        sd.compressibility_bar_inv = float(integ.compressibility_bar_inv)
        sd.barostat_mode = _BARO_MODE_MAP[_normalize_barostat_mode(integ.barostat_mode)]
        if integ.press_target6_bar is not None:
            sd.has_press_tensor = 1
            for c_i in range(6):
                sd.press_target6_bar[c_i] = float(integ.press_target6_bar[c_i])
        else:
            sd.has_press_tensor = 0
        # Surface tension in Python API is mN/m (1 mN/m = 100 bar*Angstrom).
        sd.surface_tension_bar_ang = float(integ.surface_tension) * 100.0
        sd.seed = int(seed if seed is not None else self.seed)
        sd.thermo_every = int(thermo)
        sd.check_every = 0 if check_every is None else int(check_every)
        sd.compute_virial = 1 if virial else 0
        sd.traj_path = traj_b
        sd.traj_every = int(traj_every) if traj is not None else 0
        sd.traj_append = 1 if traj_append else 0
        sd.dump_forces_path = dump_b
        sd.verbose = 1 if verbose else 0
        prog_every, prog_cb, prog_exc = _prepare_progress_binding(
            progress_every_steps,
            progress_callback,
            default_steps=max(int(steps), int(warmup)),
        )
        sd.progress_every_steps = prog_every
        sd.progress_callback = prog_cb
        sd.progress_user_data = None

        cr = _CStageResult()
        rc = self._lib.gmd_engine_run_stage(
            self._handle, ctypes.byref(sd), ctypes.byref(cr)
        )
        if prog_exc:
            raise prog_exc[0]
        self._check_rc(rc)
        self.seed = (self.seed + 1) & 0xFFFFFFFFFFFFFFFF
        return StageResult._from_c(cr)

    def run_nemd_raw(
        self,
        *,
        axis: int = 2,
        geometry: int = 0,
        dynamic_slabs: bool = False,
        n_bins: int = 20,
        bath_width_frac: float = 0.10,
        fix_width_frac: float = 0.05,
        temp_hot_k: float = 330.0,
        temp_cold_k: float = 270.0,
        tau_fs: float = 50.0,
        dt_fs: float = 0.5,
        warmup_steps: int = 2000,
        production_steps: int = 10000,
        sample_every: int = 10,
        check_every: int = 5,
        seed: int | None = None,
        verbose: bool = False,
        progress_every_steps: int | None = None,
        progress_callback: Callable[[ProgressEvent], Any] | None = None,
    ) -> tuple[
        _CNemdResult,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Low-level GPU Dual-Bath NEMD driver returning raw C summary and profile arrays."""
        nd = _CNemdDesc()
        nd.axis = int(axis)
        nd.geometry = int(geometry)
        nd.dynamic_slabs = 1 if dynamic_slabs else 0
        nd.n_bins = int(n_bins)
        nd.bath_width_frac = float(bath_width_frac)
        nd.fix_width_frac = float(fix_width_frac)
        nd.temp_hot_k = float(temp_hot_k)
        nd.temp_cold_k = float(temp_cold_k)
        nd.tau_fs = float(tau_fs)
        nd.dt_fs = float(dt_fs)
        nd.warmup_steps = int(warmup_steps)
        nd.production_steps = int(production_steps)
        nd.sample_every = max(1, int(sample_every))
        nd.check_every = max(1, int(check_every))
        nd.seed = int(seed if seed is not None else self.seed)
        nd.verbose = 1 if verbose else 0
        prog_every, prog_cb, prog_exc = _prepare_progress_binding(
            progress_every_steps,
            progress_callback,
            default_steps=max(int(production_steps), int(warmup_steps)),
        )
        nd.progress_every_steps = prog_every
        nd.progress_callback = prog_cb
        nd.progress_user_data = None

        max_s = max(1, int(production_steps) // nd.sample_every + 2)
        b_z = np.zeros(nd.n_bins, dtype=np.float64)
        b_t = np.zeros(nd.n_bins, dtype=np.float64)
        b_c = np.zeros(nd.n_bins, dtype=np.float64)
        f_t = np.zeros(max_s, dtype=np.float64)
        e_h = np.zeros(max_s, dtype=np.float64)
        e_c = np.zeros(max_s, dtype=np.float64)
        nr = _CNemdResult()

        rc = self._lib.gmd_engine_run_nemd(
            self._handle,
            ctypes.byref(nd),
            _ptr_f64(b_z),
            _ptr_f64(b_t),
            _ptr_f64(b_c),
            _ptr_f64(f_t),
            _ptr_f64(e_h),
            _ptr_f64(e_c),
            max_s,
            ctypes.byref(nr),
        )
        if prog_exc:
            raise prog_exc[0]
        self._check_rc(rc)
        self.seed = (self.seed + 1) & 0xFFFFFFFFFFFFFFFF
        n_rec = min(int(nr.n_samples_recorded), max_s)
        return nr, b_z, b_t, b_c, f_t[:n_rec], e_h[:n_rec], e_c[:n_rec]

    def run_cv_raw(
        self,
        *,
        cv_kind: int,
        atoms: tuple[int, ...],
        k_spring: float,
        target_start: float,
        target_end: float,
        ensemble: str = "nvt_langevin",
        warmup_steps: int = 500,
        production_steps: int = 5000,
        sample_every: int = 5,
        check_every: int = 5,
        dt_fs: float = 0.5,
        temp_k: float = 300.0,
        tau_fs: float = 50.0,
        seed: int | None = None,
        verbose: bool = False,
    ) -> tuple[_CCvStageResult, np.ndarray, np.ndarray, np.ndarray]:
        """Low-level GPU collective-variable harmonic bias / umbrella / SMD runner."""
        cd = _CCvStageDesc()
        cd.cv_kind = int(cv_kind)
        for idx in range(4):
            cd.atoms[idx] = int(atoms[idx]) if idx < len(atoms) else 0
        cd.k_spring = float(k_spring)
        cd.target_start = float(target_start)
        cd.target_end = float(target_end)
        ens_b = ensemble.encode("utf-8")
        cd.ensemble = ens_b
        cd.warmup_steps = int(warmup_steps)
        cd.production_steps = int(production_steps)
        cd.sample_every = max(1, int(sample_every))
        cd.check_every = max(1, int(check_every))
        cd.dt_fs = float(dt_fs)
        cd.temp_k = float(temp_k)
        cd.tau_fs = float(tau_fs)
        cd.seed = int(seed if seed is not None else self.seed)
        cd.verbose = 1 if verbose else 0

        max_s = max(1, int(production_steps) // cd.sample_every + 2)
        cv_arr = np.zeros(max_s, dtype=np.float64)
        tgt_arr = np.zeros(max_s, dtype=np.float64)
        wrk_arr = np.zeros(max_s, dtype=np.float64)
        cr = _CCvStageResult()

        rc = self._lib.gmd_engine_run_cv_stage(
            self._handle,
            ctypes.byref(cd),
            _ptr_f64(cv_arr),
            _ptr_f64(tgt_arr),
            _ptr_f64(wrk_arr),
            max_s,
            ctypes.byref(cr),
        )
        self._check_rc(rc)
        self.seed = (self.seed + 1) & 0xFFFFFFFFFFFFFFFF
        n_rec = min(int(cr.n_samples_recorded), max_s)
        return cr, cv_arr[:n_rec], tgt_arr[:n_rec], wrk_arr[:n_rec]


def run_toml(
    toml_path: str | Path,
    *,
    comm: object | None = None,
    verbose: bool = True,
) -> None:
    """Run a declarative ``gmd.toml`` workflow directly inside the C++/CUDA/MPI/TCP engine."""
    lib = _load_core_lib()
    p_bytes = str(Path(toml_path)).encode("utf-8")
    comm_handle = getattr(comm, "_handle", None) if comm is not None else None
    if comm_handle is not None:
        from .distributed import _get_dist_lib

        dlib = _get_dist_lib()
        is_root = int(getattr(comm, "rank", 0)) == 0
        rc = dlib.gmd_run_toml_file_dist(
            p_bytes, comm_handle, 1 if (verbose and is_root) else 0
        )
    else:
        rc = lib.gmd_run_toml_file(p_bytes, 1 if verbose else 0)
    if rc != 0:
        err = lib.gmd_engine_last_error(None)
        msg = err.decode("utf-8", errors="replace") if err else "unknown error"
        raise RuntimeError(f"gmd_run_toml_file({toml_path}) failed: {msg}")
