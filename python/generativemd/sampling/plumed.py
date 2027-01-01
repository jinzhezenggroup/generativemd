"""Optional Zero-Bloat PLUMED 2 Binding (`generativemd.sampling.plumed`).

Provides `PlumedBias`, a thin `BiasPotential` subclass that dynamically loads an optional
`libplumedKernel.so` / `libplumed.so` via `ctypes` (searching explicit `lib_path`,
`PLUMED_KERNEL`, `LD_LIBRARY_PATH`, and standard library paths) or falls back to the
optional `plumed` Python wrapper if installed.

Zero mandatory dependencies: importing `generativemd` or this module never requires PLUMED.
A clear `ImportError` or `FileNotFoundError` is raised only when instantiating `PlumedBias`
without a PLUMED library available.

Unit conversions (exact SI 2019 / CODATA 2018 constants):
  - Length: GenerativeMD `Å`  <-> PLUMED `nm`          (`1 Å = 0.1 nm`)
  - Energy: GenerativeMD `eV` <-> PLUMED `kJ/mol`      (`1 eV = 96.4853321233100184 kJ/mol`)
  - Force:  GenerativeMD `eV/Å` <-> PLUMED `kJ/(mol·nm)` (`1 kJ/(mol·nm) = 0.1 / 96.4853321233100184 eV/Å`)
  - Virial: GenerativeMD `eV` (Voigt-6) <-> PLUMED `kJ/mol` (3x3)
  - Time / Mass / Charge: `ps`, `amu`, `e` (identical in both conventions)
"""

from __future__ import annotations

import ctypes
import ctypes.util
import importlib
import os
import sys
from ctypes import c_char_p, c_double, c_int32, c_void_p
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from .bias import BOLTZ_EV, BiasEvaluation, BiasPotential

if TYPE_CHECKING:
    from ..core.distributed import DistributedContext
    from ..core.system import System

# Exact SI 2019 / CODATA 2018 unit conversion constants
_E_CHARGE_C = 1.602176634e-19
_AVOGADRO = 6.02214076e23
EV_TO_KJ_MOL = (_E_CHARGE_C * _AVOGADRO) / 1000.0  # 96.4853321233100184
KJ_MOL_TO_EV = 1.0 / EV_TO_KJ_MOL
ANG_TO_NM = 0.1
NM_TO_ANG = 10.0
KJ_MOL_NM_TO_EV_ANG = KJ_MOL_TO_EV * ANG_TO_NM
EV_ANG_TO_KJ_MOL_NM = EV_TO_KJ_MOL * NM_TO_ANG


def _discover_plumed_library(lib_path: str | Path | None = None) -> Path | None:
    """Locate an installed `libplumedKernel` or `libplumed` shared library without importing PLUMED."""
    if lib_path is not None:
        explicit = Path(lib_path)
        if not explicit.is_file():
            raise FileNotFoundError(
                f"Specified PLUMED shared library does not exist: {explicit}"
            )
        return explicit

    env_kernel = os.environ.get("PLUMED_KERNEL", "").strip()
    if env_kernel:
        p = Path(env_kernel)
        if p.is_file():
            return p

    # Search LD_LIBRARY_PATH, conda prefix, and standard system directories
    search_dirs: list[Path] = []
    for raw in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if raw.strip():
            search_dirs.append(Path(raw.strip()))
    search_dirs.extend(
        [
            Path(sys.prefix) / "lib",
            Path("/usr/local/lib"),
            Path("/usr/lib"),
            Path("/usr/lib/x86_64-linux-gnu"),
        ]
    )
    lib_names = (
        "libplumedKernel.so",
        "libplumed.so",
        "libplumedKernel.dylib",
        "libplumed.dylib",
    )
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for name in lib_names:
            cand = directory / name
            if cand.is_file():
                return cand

    for short in ("plumedKernel", "plumed"):
        found = ctypes.util.find_library(short)
        if found:
            p_found = Path(found)
            if p_found.is_file():
                return p_found
            # `find_library` may return an SONAME loadable directly by ctypes.CDLL
            return Path(found)

    return None


class _CtypesPlumedBackend:
    """Thin ctypes wrapper supporting both `plumed_plumedmain_*` and `plumed_*` C-ABI symbols."""

    def __init__(self, lib_path: Path) -> None:
        self.lib_path = lib_path
        self._lib = ctypes.CDLL(str(lib_path))

        # `libplumedKernel.so` exports `plumed_plumedmain_*`; `libplumed.so` exports `plumed_*`.
        if hasattr(self._lib, "plumed_plumedmain_create"):
            self._create = self._lib.plumed_plumedmain_create
            self._cmd = self._lib.plumed_plumedmain_cmd
            self._finalize = self._lib.plumed_plumedmain_finalize
        elif hasattr(self._lib, "plumed_create"):
            self._create = self._lib.plumed_create
            self._cmd = self._lib.plumed_cmd
            self._finalize = self._lib.plumed_finalize
        else:
            raise OSError(
                f"Shared library {lib_path} does not export PLUMED C-ABI symbols "
                "(`plumed_plumedmain_create` or `plumed_create`)."
            )

        self._create.argtypes = []
        self._create.restype = c_void_p
        self._cmd.argtypes = [c_void_p, c_char_p, c_void_p]
        self._cmd.restype = None
        self._finalize.argtypes = [c_void_p]
        self._finalize.restype = None

        self._handle = c_void_p(self._create())
        if not self._handle.value:
            raise RuntimeError(f"PLUMED create() returned NULL handle from {lib_path}")

    def cmd(self, key: str, val: Any = None) -> None:
        if not self._handle or not self._handle.value:
            raise RuntimeError("PLUMED handle has already been finalized")
        key_b = key.encode("utf-8")
        if val is None:
            ptr = c_void_p(None)
        elif isinstance(val, bytes):
            ptr = ctypes.cast(c_char_p(val), c_void_p)
        elif isinstance(val, str):
            val_b = val.encode("utf-8")
            ptr = ctypes.cast(c_char_p(val_b), c_void_p)
        elif isinstance(val, np.ndarray):
            ptr = c_void_p(val.ctypes.data)
        elif isinstance(val, ctypes._SimpleCData):
            ptr = ctypes.cast(ctypes.byref(val), c_void_p)
        elif isinstance(val, c_void_p):
            ptr = val
        else:
            ptr = ctypes.cast(ctypes.byref(val), c_void_p)
        self._cmd(self._handle, key_b, ptr)

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._finalize(self._handle)
            self._handle = c_void_p(None)


class _PythonPlumedBackend:
    """Fallback backend delegating to the optional `plumed` Python package."""

    def __init__(self, plumed_mod: Any) -> None:
        self._plumed = plumed_mod.Plumed()

    def cmd(self, key: str, val: Any = None) -> None:
        plumed_inst = self._plumed
        if plumed_inst is None:
            raise RuntimeError("PlumedBias has been closed")
        if val is None:
            plumed_inst.cmd(key)
        elif isinstance(val, (c_int32, c_double)):
            # `plumed` Python wrapper accepts scalar Python values or 1-element arrays for outputs
            if key == "getBias":
                buf = np.zeros(1, dtype=np.float64)
                plumed_inst.cmd(key, buf)
                val.value = float(buf[0])
            else:
                plumed_inst.cmd(key, val.value)
        elif isinstance(val, bytes):
            plumed_inst.cmd(key, val.decode("utf-8"))
        else:
            plumed_inst.cmd(key, val)

    def close(self) -> None:
        plumed_inst = getattr(self, "_plumed", None)
        if plumed_inst is not None:
            plumed_inst.finalize()
            self._plumed = None


def _virial_3x3_to_voigt6(vir3x3: np.ndarray) -> np.ndarray:
    """Convert a 3x3 virial tensor to symmetric 6-component Voigt `[xx, yy, zz, xy, xz, yz]`."""
    return np.array(
        [
            vir3x3[0, 0],
            vir3x3[1, 1],
            vir3x3[2, 2],
            0.5 * (vir3x3[0, 1] + vir3x3[1, 0]),
            0.5 * (vir3x3[0, 2] + vir3x3[2, 0]),
            0.5 * (vir3x3[1, 2] + vir3x3[2, 1]),
        ],
        dtype=np.float64,
    )


class PlumedBias(BiasPotential):
    """Optional zero-bloat PLUMED 2 bias dynamically loaded via `libplumedKernel.so` or `plumed`.

    Accepts either a path to a `plumed.dat` file or an inline PLUMED script string.
    Automatically converts units between GenerativeMD (`Å`, `eV`, `ps`, `amu`, `e`) and
    PLUMED (`nm`, `kJ/mol`, `ps`, `amu`, `e`) using exact CODATA 2018 factors, and works
    seamlessly with `run_enhanced_md`, `CompositeBias`, and biased `run_replica_exchange_remd`.
    """

    def __init__(
        self,
        script_or_path: str | Path,
        *,
        dt_fs: float = 0.5,
        temp_k: float = 300.0,
        log_file: str | Path | None = None,
        lib_path: str | Path | None = None,
        mpi_comm: Any | None = None,
        replica_id: int | None = None,
        frozen: bool = False,
    ) -> None:
        super().__init__(frozen=frozen)
        self.script_or_path = script_or_path
        self.dt_fs = float(dt_fs)
        self.temp_k = float(temp_k)
        self.log_file = str(log_file) if log_file is not None else "plumed.log"
        self.lib_path = Path(lib_path) if lib_path is not None else None
        self.mpi_comm = mpi_comm
        self.replica_id = replica_id

        self._backend: _CtypesPlumedBackend | _PythonPlumedBackend | None = None
        self._initialized_natoms: int | None = None
        self._open_backend()

    def _open_backend(self) -> None:
        found = _discover_plumed_library(self.lib_path)
        if found is not None:
            self._backend = _CtypesPlumedBackend(found)
            return

        try:
            plumed_mod = importlib.import_module("plumed")
        except ImportError as exc:
            raise ImportError(
                "PLUMED is not installed or `libplumedKernel.so` could not be found. "
                "Install PLUMED (e.g. `conda install -c conda-forge plumed` or `pip install plumed`), "
                "set the `PLUMED_KERNEL` environment variable to `libplumedKernel.so`, "
                "or pass `lib_path='/path/to/libplumedKernel.so'` to `PlumedBias(...)`."
            ) from exc
        self._backend = _PythonPlumedBackend(plumed_mod)

    @property
    def is_native_cpp(self) -> bool:
        return False

    def cmd(self, key: str, val: Any = None) -> None:
        """Issue a raw PLUMED `cmd(key, val)` call on the underlying PLUMED instance."""
        if self._backend is None:
            raise RuntimeError("PlumedBias has been closed")
        self._backend.cmd(key, val)

    def _ensure_initialized(self, n_atoms: int, temp_k: float) -> None:
        if self._initialized_natoms is not None:
            if self._initialized_natoms != n_atoms:
                raise ValueError(
                    f"PlumedBias was initialized for {self._initialized_natoms} atoms, "
                    f"cannot evaluate system with {n_atoms} atoms"
                )
            return
        assert self._backend is not None

        # Explicitly pass native PLUMED units (nm, kJ/mol, ps, amu, e) after exact conversion below.
        self._backend.cmd("setRealPrecision", c_int32(8))
        self._backend.cmd("setMDEnergyUnits", c_double(1.0))
        self._backend.cmd("setMDLengthUnits", c_double(1.0))
        self._backend.cmd("setMDTimeUnits", c_double(1.0))
        self._backend.cmd("setMDMassUnits", c_double(1.0))
        self._backend.cmd("setMDChargeUnits", c_double(1.0))
        self._backend.cmd("setMDEngine", b"generativemd")
        self._backend.cmd("setNatoms", c_int32(int(n_atoms)))
        self._backend.cmd("setTimestep", c_double(self.dt_fs * 1e-3))
        self._backend.cmd("setKbT", c_double(BOLTZ_EV * float(temp_k) * EV_TO_KJ_MOL))

        log_path = self.log_file
        if self.replica_id is not None and log_path:
            p_log = Path(log_path)
            log_path = str(
                p_log.with_name(f"{p_log.stem}.r{self.replica_id}{p_log.suffix}")
            )
        self._backend.cmd("setLogFile", log_path.encode("utf-8"))

        if self.mpi_comm is not None:
            self._backend.cmd("setMPIComm", self.mpi_comm)

        is_file_input = False
        if isinstance(self.script_or_path, Path):
            is_file_input = True
            dat_path = self.script_or_path
        else:
            raw_s = str(self.script_or_path)
            if "\n" not in raw_s and Path(raw_s).is_file():
                is_file_input = True
                dat_path = Path(raw_s)
            else:
                dat_path = Path("")

        if is_file_input:
            if not dat_path.is_file():
                raise FileNotFoundError(f"PLUMED input file not found: {dat_path}")
            self._backend.cmd("setPlumedDat", str(dat_path).encode("utf-8"))
            self._backend.cmd("init", None)
        else:
            self._backend.cmd("init", None)
            self._backend.cmd(
                "readInputLines", str(self.script_or_path).encode("utf-8")
            )

        self._initialized_natoms = int(n_atoms)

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
        if self._backend is None:
            raise RuntimeError("PlumedBias has been closed")
        eff_temp = float(temp_k) if temp_k > 0.0 else self.temp_k
        self._ensure_initialized(system.n_atoms, eff_temp)

        pos_nm = np.ascontiguousarray(system.positions * ANG_TO_NM, dtype=np.float64)
        box_3x3_nm = np.ascontiguousarray(
            np.asarray(system.cell, dtype=np.float64) * ANG_TO_NM, dtype=np.float64
        )
        masses_amu = np.ascontiguousarray(
            system.masses if system.masses is not None else np.ones(system.n_atoms),
            dtype=np.float64,
        )
        if system.topology is not None and system.topology.charges is not None:
            charges_e = np.ascontiguousarray(system.topology.charges, dtype=np.float64)
        else:
            charges_e = np.zeros(system.n_atoms, dtype=np.float64)

        forces_kj_nm = np.zeros((system.n_atoms, 3), dtype=np.float64)
        virial_kj = np.zeros((3, 3), dtype=np.float64)

        self._backend.cmd("setStep", c_int32(int(step)))
        self._backend.cmd("setPositions", pos_nm)
        self._backend.cmd("setBox", box_3x3_nm)
        self._backend.cmd("setMasses", masses_amu)
        self._backend.cmd("setCharges", charges_e)
        if potential_energy_ev is not None:
            self._backend.cmd(
                "setEnergy", c_double(float(potential_energy_ev) * EV_TO_KJ_MOL)
            )
        self._backend.cmd("setForces", forces_kj_nm)
        self._backend.cmd("setVirial", virial_kj)

        if allow_deposit and not self._frozen:
            self._backend.cmd("calc", None)
        else:
            # Static cross-evaluation (REMD) or frozen bias: compute energy & forces without update
            self._backend.cmd("prepareCalc", None)
            self._backend.cmd("performCalcNoUpdate", None)

        bias_kj = c_double(0.0)
        self._backend.cmd("getBias", bias_kj)

        bias_ev = float(bias_kj.value) * KJ_MOL_TO_EV
        forces_ev_ang = forces_kj_nm * KJ_MOL_NM_TO_EV_ANG
        virial_ev = _virial_3x3_to_voigt6(virial_kj) * KJ_MOL_TO_EV
        return BiasEvaluation(
            bias_energy_ev=bias_ev,
            bias_forces_ev_ang=forces_ev_ang,
            force_scale=1.0,
            d_bias_d_u=0.0,
            virial_ev=virial_ev,
        )

    def clone(self) -> PlumedBias:
        return PlumedBias(
            self.script_or_path,
            dt_fs=self.dt_fs,
            temp_k=self.temp_k,
            log_file=self.log_file,
            lib_path=self.lib_path,
            mpi_comm=self.mpi_comm,
            replica_id=self.replica_id,
            frozen=self._frozen,
        )

    def close(self) -> None:
        backend = getattr(self, "_backend", None)
        if backend is not None:
            backend.close()
            self._backend = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
