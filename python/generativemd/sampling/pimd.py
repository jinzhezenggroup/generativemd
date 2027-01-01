"""Path-Integral Molecular Dynamics Suite (`generativemd.pimd`).

Unifies four Feynman Ring-Polymer nuclear-quantum-effect (NQE) methods in C++/CUDA/OpenMP
(`libgmd_core.so`, zero per-step Python loop overhead):

1. ``mode="pimd"``: Thermostatted Path-Integral MD (``PILE-G`` / ``PILE-L``) for exact quantum
   equilibrium thermodynamics, Zero-Point Energy (ZPE), isotope effects, and quantum structural
   distributions.
2. ``mode="rpmd"``: Microcanonical Ring-Polymer MD (Craig & Manolopoulos 2004) conserving the
   exact isomorphic ring-polymer Hamiltonian ``H_P`` for quantum reaction rates & transport.
3. ``mode="trpmd"``: Thermostatted RPMD (Rossi, Ceriotti & Manolopoulos 2014) critically damping
   internal ring-polymer modes while keeping centroid dynamics free (eliminates spurious
   ring-polymer resonances in quantum IR / VDOS spectra).
4. ``mode="cmd"``: Partially Adiabatic Centroid MD (Hone, Rossky & Voth 2006) adiabatically
   decoupling internal ring-polymer modes from the physical centroid potential of mean force.

Works across **every** potential in GenerativeMD (all 18 compiled MLIP/classical/DMFF `.so`
frontends and GROMACS/AMBER/DMFF topologies with PME & Virtual Sites) on single-GPU, multi-GPU,
and multi-core OpenMP CPUs.
"""

from __future__ import annotations

import ctypes
from ctypes import POINTER, c_char_p, c_double, c_int32, c_int64, c_uint64, c_void_p
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from ..core.distributed import DistributedContext
    from ..core.system import System

from ..core.compiler import PotentialBundle
from ..core.compiler import potential as make_potential
from ..core.simulation import (
    _CModelBundle,
    _CPotentialDesc,
    _CSystemDesc,
    _CTopologyDesc,
    _load_core_lib,
    _populate_c_topology,
    _ptr_f64,
    _ptr_i32,
)

PIMD_MODE_MAP: dict[str, int] = {
    "pimd": 0,
    "pile": 0,
    "rpmd": 1,
    "trpmd": 2,
    "cmd": 3,
    "pacmd": 3,
}


class _CPimdDesc(ctypes.Structure):
    _fields_ = [
        ("n_beads", c_int32),
        ("mode", c_int32),
        ("temp_k", c_double),
        ("dt_fs", c_double),
        ("tau_centroid_fs", c_double),
        ("cmd_adiabatic_gamma", c_double),
        ("pile_global_centroid", c_int32),
        ("backend", c_char_p),
        ("n_devices", c_int32),
        ("device_ids", POINTER(c_int32)),
        ("threads_per_bead", c_int32),
        ("seed", c_uint64),
    ]


class _CPimdResult(ctypes.Structure):
    _fields_ = [
        ("steps_completed", c_int64),
        ("n_samples_recorded", c_int64),
        ("wall_seconds", c_double),
        ("ns_per_day", c_double),
        ("mean_potential_ev", c_double),
        ("mean_quantum_ke_virial_ev", c_double),
        ("mean_quantum_ke_prim_ev", c_double),
        ("mean_quantum_total_ev", c_double),
        ("mean_radius_of_gyration_ang", c_double),
        ("rp_hamiltonian_drift_mev_per_atom", c_double),
    ]


_PIMD_BOUND = False


def _get_pimd_lib() -> ctypes.CDLL:
    global _PIMD_BOUND
    lib = _load_core_lib()
    if not _PIMD_BOUND:
        lib.gmd_pimd_create.argtypes = [
            POINTER(_CSystemDesc),
            POINTER(_CPotentialDesc),
            POINTER(_CPimdDesc),
            POINTER(c_void_p),
        ]
        lib.gmd_pimd_create.restype = c_int32
        lib.gmd_pimd_create_dist.argtypes = [
            POINTER(_CSystemDesc),
            POINTER(_CPotentialDesc),
            POINTER(_CPimdDesc),
            c_void_p,
            POINTER(c_void_p),
        ]
        lib.gmd_pimd_create_dist.restype = c_int32
        lib.gmd_pimd_destroy.argtypes = [c_void_p]
        lib.gmd_pimd_destroy.restype = None
        lib.gmd_pimd_run.argtypes = [
            c_void_p,
            c_int64,
            c_int64,
            c_int64,
            c_char_p,
            c_int64,
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            c_int64,
            c_int32,
            POINTER(_CPimdResult),
        ]
        lib.gmd_pimd_run.restype = c_int32
        lib.gmd_pimd_get_centroid_positions.argtypes = [c_void_p, POINTER(c_double)]
        lib.gmd_pimd_get_centroid_positions.restype = c_int32
        lib.gmd_pimd_get_bead_positions.argtypes = [
            c_void_p,
            c_int32,
            POINTER(c_double),
        ]
        lib.gmd_pimd_get_bead_positions.restype = c_int32
        lib.gmd_pimd_set_bead_positions.argtypes = [
            c_void_p,
            c_int32,
            POINTER(c_double),
        ]
        lib.gmd_pimd_set_bead_positions.restype = c_int32
        lib.gmd_pimd_last_error.argtypes = [c_void_p]
        lib.gmd_pimd_last_error.restype = c_char_p
        _PIMD_BOUND = True
    return lib


@dataclass(frozen=True)
class PimdResult:
    """Quantum thermodynamic and dynamical observables from a `PIMD/RPMD/TRPMD/CMD` trajectory."""

    mode: str
    n_beads: int
    temp_k: float
    steps_completed: int
    wall_seconds: float
    ns_per_day: float
    mean_potential_ev: float
    mean_quantum_ke_virial_ev: float
    mean_quantum_ke_prim_ev: float
    mean_quantum_total_ev: float
    mean_radius_of_gyration_ang: float
    rp_hamiltonian_drift_mev_per_atom: float
    times_ps: np.ndarray
    potential_trace_ev: np.ndarray
    ke_virial_trace_ev: np.ndarray
    ke_prim_trace_ev: np.ndarray
    rg_trace_ang: np.ndarray
    rp_hamiltonian_trace_ev: np.ndarray


class PimdSimulation:
    """Ring-Polymer Path-Integral MD session (`PIMD`, `RPMD`, `TRPMD`, or `CMD`)."""

    def __init__(
        self,
        system: System,
        potential: PotentialBundle | str | Path | None = None,
        *,
        n_beads: int = 16,
        mode: str = "pimd",
        temp: float = 300.0,
        dt_fs: float = 0.25,
        tau_centroid_fs: float = 50.0,
        cmd_gamma: float = 4.0,
        pile_global_centroid: bool = True,
        device: str = "auto",
        devices: Sequence[int] | None = None,
        threads_per_bead: int = 1,
        comm: DistributedContext | None = None,
        skin: float | None = None,
        seed: int = 12345,
    ) -> None:
        self._lib = _get_pimd_lib()
        self._handle = c_void_p(None)
        self.comm = comm
        self.system = system.copy()
        self.bundle = make_potential(potential)
        self.n_beads = int(n_beads)
        self.mode = mode.strip().lower()
        if self.mode not in PIMD_MODE_MAP:
            raise ValueError(
                f"Unknown PIMD mode {mode!r}; expected one of {sorted(PIMD_MODE_MAP)}"
            )
        self.temp_k = float(temp)
        self.dt_fs = float(dt_fs)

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
        w_bytes = [
            str(w).encode("utf-8") if w is not None else None
            for w in self.bundle.weights_paths
        ]
        n_mod = len(so_bytes)
        c_models = (_CModelBundle * max(1, n_mod))()
        for m in range(n_mod):
            c_models[m].so_path = so_bytes[m]
            c_models[m].weights_path = w_bytes[m]

        ctopo = _CTopologyDesc()
        use_topo = self.bundle.include_topology and (self.system.topology is not None)
        if use_topo and self.system.topology is not None:
            _populate_c_topology(self.system.topology, ctopo)

        cpot = _CPotentialDesc()
        cpot.n_models = n_mod
        cpot.models = c_models if n_mod > 0 else None
        cpot.topology = ctypes.pointer(ctopo) if use_topo else None
        cpot.skin_ang = float(skin if skin is not None else self.bundle.skin_ang)

        dev_b = str(device).encode("utf-8")
        dev_arr = np.asarray(devices, dtype=np.int32) if devices is not None else None

        pdesc = _CPimdDesc()
        pdesc.n_beads = self.n_beads
        pdesc.mode = PIMD_MODE_MAP[self.mode]
        pdesc.temp_k = self.temp_k
        pdesc.dt_fs = self.dt_fs
        pdesc.tau_centroid_fs = float(tau_centroid_fs)
        pdesc.cmd_adiabatic_gamma = float(cmd_gamma)
        pdesc.pile_global_centroid = 1 if pile_global_centroid else 0
        pdesc.backend = dev_b
        pdesc.n_devices = int(dev_arr.size) if dev_arr is not None else 0
        pdesc.device_ids = _ptr_i32(dev_arr)
        pdesc.threads_per_bead = int(threads_per_bead)
        pdesc.seed = int(seed)

        handle = c_void_p(None)
        comm_h = comm._handle if comm is not None else c_void_p(None)
        rc = self._lib.gmd_pimd_create_dist(
            ctypes.byref(csys),
            ctypes.byref(cpot),
            ctypes.byref(pdesc),
            comm_h,
            ctypes.byref(handle),
        )
        if rc != 0 or not handle.value:
            err = self._lib.gmd_pimd_last_error(None)
            msg = err.decode("utf-8", errors="replace") if err else "unknown error"
            raise RuntimeError(f"Failed to create PIMD engine: {msg}")
        self._handle = handle

    def close(self) -> None:
        if getattr(self, "_handle", None) is not None and self._handle.value:
            self._lib.gmd_pimd_destroy(self._handle)
            self._handle = c_void_p(None)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _check_rc(self, rc: int) -> None:
        if rc != 0:
            err = self._lib.gmd_pimd_last_error(self._handle)
            msg = err.decode("utf-8", errors="replace") if err else "unknown error"
            raise RuntimeError(f"GenerativeMD PIMD error: {msg}")

    @property
    def centroid_positions(self) -> np.ndarray:
        out = np.empty((self.system.n_atoms, 3), dtype=np.float64)
        self._check_rc(
            self._lib.gmd_pimd_get_centroid_positions(self._handle, _ptr_f64(out))
        )
        return out

    def get_bead_positions(self, bead: int) -> np.ndarray:
        out = np.empty((self.system.n_atoms, 3), dtype=np.float64)
        self._check_rc(
            self._lib.gmd_pimd_get_bead_positions(
                self._handle, int(bead), _ptr_f64(out)
            )
        )
        return out

    def set_bead_positions(self, bead: int, positions: np.ndarray) -> None:
        arr = np.ascontiguousarray(positions, dtype=np.float64).reshape(
            self.system.n_atoms, 3
        )
        self._check_rc(
            self._lib.gmd_pimd_set_bead_positions(
                self._handle, int(bead), _ptr_f64(arr)
            )
        )

    def run(
        self,
        steps: int,
        *,
        warmup: int = 0,
        sample_every: int = 5,
        centroid_traj: str | Path | None = None,
        traj_every: int = 50,
        verbose: bool = False,
    ) -> PimdResult:
        """Execute `steps` Ring-Polymer PIMD/RPMD/TRPMD/CMD steps inside `libgmd_core.so`."""
        samp_ev = max(1, int(sample_every))
        max_s = max(1, int(steps) // samp_ev + 2)
        t_arr = np.zeros(max_s, dtype=np.float64)
        v_arr = np.zeros(max_s, dtype=np.float64)
        kcv_arr = np.zeros(max_s, dtype=np.float64)
        kpr_arr = np.zeros(max_s, dtype=np.float64)
        rg_arr = np.zeros(max_s, dtype=np.float64)
        ham_arr = np.zeros(max_s, dtype=np.float64)
        traj_b = (
            str(centroid_traj).encode("utf-8") if centroid_traj is not None else None
        )
        cr = _CPimdResult()

        rc = self._lib.gmd_pimd_run(
            self._handle,
            int(warmup),
            int(steps),
            samp_ev,
            traj_b,
            int(traj_every) if centroid_traj is not None else 0,
            _ptr_f64(t_arr),
            _ptr_f64(v_arr),
            _ptr_f64(kcv_arr),
            _ptr_f64(kpr_arr),
            _ptr_f64(rg_arr),
            _ptr_f64(ham_arr),
            max_s,
            1 if verbose else 0,
            ctypes.byref(cr),
        )
        self._check_rc(rc)
        n_rec = min(int(cr.n_samples_recorded), max_s)
        return PimdResult(
            mode=self.mode,
            n_beads=self.n_beads,
            temp_k=self.temp_k,
            steps_completed=int(cr.steps_completed),
            wall_seconds=float(cr.wall_seconds),
            ns_per_day=float(cr.ns_per_day),
            mean_potential_ev=float(cr.mean_potential_ev),
            mean_quantum_ke_virial_ev=float(cr.mean_quantum_ke_virial_ev),
            mean_quantum_ke_prim_ev=float(cr.mean_quantum_ke_prim_ev),
            mean_quantum_total_ev=float(cr.mean_quantum_total_ev),
            mean_radius_of_gyration_ang=float(cr.mean_radius_of_gyration_ang),
            rp_hamiltonian_drift_mev_per_atom=float(
                cr.rp_hamiltonian_drift_mev_per_atom
            ),
            times_ps=t_arr[:n_rec],
            potential_trace_ev=v_arr[:n_rec],
            ke_virial_trace_ev=kcv_arr[:n_rec],
            ke_prim_trace_ev=kpr_arr[:n_rec],
            rg_trace_ang=rg_arr[:n_rec],
            rp_hamiltonian_trace_ev=ham_arr[:n_rec],
        )


def run_pimd(
    system: System,
    potential: PotentialBundle | str | Path | None = None,
    *,
    n_beads: int = 16,
    mode: str = "pimd",
    temp: float = 300.0,
    dt_fs: float = 0.25,
    warmup_steps: int = 1000,
    production_steps: int = 5000,
    sample_every: int = 5,
    tau_centroid_fs: float = 50.0,
    cmd_gamma: float = 4.0,
    centroid_traj: str | Path | None = None,
    traj_every: int = 50,
    device: str = "auto",
    devices: Sequence[int] | None = None,
    threads_per_bead: int = 1,
    comm: DistributedContext | None = None,
    seed: int = 12345,
    verbose: bool = False,
) -> PimdResult:
    """High-level one-call driver for `PIMD`, `RPMD`, `TRPMD`, and `PA-CMD` simulations."""
    with PimdSimulation(
        system,
        potential,
        n_beads=n_beads,
        mode=mode,
        temp=temp,
        dt_fs=dt_fs,
        tau_centroid_fs=tau_centroid_fs,
        cmd_gamma=cmd_gamma,
        device=device,
        devices=devices,
        threads_per_bead=threads_per_bead,
        comm=comm,
        seed=seed,
    ) as pimd_sim:
        return pimd_sim.run(
            production_steps,
            warmup=warmup_steps,
            sample_every=sample_every,
            centroid_traj=centroid_traj,
            traj_every=traj_every,
            verbose=verbose,
        )
