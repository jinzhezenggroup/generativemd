"""Parallel Execution Suite for GenerativeMD (`generativemd.parallel`).

Provides three complementary levels of parallelism across multi-GPU and multi-core CPU hardware:
  1. `DomainDecomposedSimulation`: Spatial 3D slab domain decomposition across `P` GPUs (or `P`
     concurrent CUDA streams/contexts) backed by `gmd_dd_engine_*` in `libgmd_core.so`, with
     forward ghost-halo exchange, concurrent multi-device force evaluation, reverse ghost-force
     folding, and automatic atom migration.
  2. `ReplicaPool`: Zero-GIL concurrent multi-GPU / multi-core execution pool for ensemble tasks
     (CI-NEB replicas, Umbrella Sampling windows, high-throughput screening).
  3. `run_replica_exchange_remd`: Parallel-Tempering Replica-Exchange Molecular Dynamics (REMD)
     running `M` canonical temperature replicas concurrently across GPUs or OpenMP thread pools
     with exact Metropolis neighbor swaps and Boltzmann momentum rescaling.
"""

from __future__ import annotations

import ctypes
import math
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_char_p, c_double, c_void_p
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, TypeVar

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ..sampling.bias import BiasPotential, WellTemperedMetadynamics
    from ..sampling.cv import CV
    from .system import System

from .compiler import PotentialBundle
from .compiler import potential as make_potential
from .distributed import DistributedContext, run_distributed_remd
from .simulation import (
    _BARO_MODE_MAP,
    CSVR,
    NVE,
    Integrator,
    Langevin,
    ProgressEvent,
    Simulation,
    StageResult,
    _CModelBundle,
    _CPotentialDesc,
    _CStageDesc,
    _CStageResult,
    _CSystemDesc,
    _CTopologyDesc,
    _load_core_lib,
    _normalize_barostat_mode,
    _populate_c_topology,
    _prepare_progress_binding,
    _ptr_f64,
    _ptr_i32,
)

BOLTZMANN_EV_K = 8.617333262145179e-5
T = TypeVar("T")


class DomainDecomposedSimulation:
    """Multi-GPU spatial domain-decomposed simulation session (`gmd_dd_engine_*`)."""

    def __init__(
        self,
        system: System,
        potential: PotentialBundle | str | Path | None = None,
        integrator: Integrator | None = None,
        *,
        devices: Sequence[int] | None = None,
        n_domains: int | None = None,
        skin: float | None = None,
        seed: int = 12345,
    ) -> None:
        self.bundle = make_potential(potential)
        self.bundle._validate_spatial_dd()
        if self.bundle.include_topology and system.topology is not None:
            system.topology._validate_spatial_dd(is_slab_dd=True)
        self._lib = _load_core_lib()
        self._handle = c_void_p(None)
        self.system = system.copy()
        self.integrator = integrator if integrator is not None else NVE()
        self.seed = int(seed)
        self._has_initialized_vel = system.velocities is not None

        if devices is not None:
            dev_list = [int(d) for d in devices]
            if not dev_list:
                raise ValueError(
                    "`devices` must contain at least one GPU device ordinal"
                )
        else:
            ndom = int(n_domains) if n_domains is not None else 2
            dev_list = [0] * max(1, ndom)
        self.devices = tuple(dev_list)
        self.n_domains = len(self.devices)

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

        dev_arr = np.asarray(self.devices, dtype=np.int32)
        handle = c_void_p(None)
        rc = self._lib.gmd_dd_engine_create(
            ctypes.byref(csys),
            ctypes.byref(cpot),
            int(self.n_domains),
            _ptr_i32(dev_arr),
            ctypes.byref(handle),
        )
        if rc != 0 or not handle.value:
            err = self._lib.gmd_dd_engine_last_error(None)
            msg = err.decode("utf-8", errors="replace") if err else "unknown error"
            raise RuntimeError(f"Failed to create Multi-GPU DD engine: {msg}")
        self._handle = handle

    def close(self) -> None:
        if getattr(self, "_handle", None) is not None and self._handle.value:
            self._lib.gmd_dd_engine_destroy(self._handle)
            self._handle = c_void_p(None)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _check_rc(self, rc: int) -> None:
        if rc != 0:
            err = self._lib.gmd_dd_engine_last_error(self._handle)
            msg = err.decode("utf-8", errors="replace") if err else "unknown error"
            raise RuntimeError(f"GenerativeMD DD engine error: {msg}")

    @property
    def n_atoms(self) -> int:
        return self.system.n_atoms

    def eval(
        self, *, compute_virial: bool = True
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Evaluate single-point `(pe_ev, forces_N3, virial6_ev)` across `n_domains` subdomains."""
        pe = c_double(0.0)
        forces = np.empty((self.n_atoms, 3), dtype=np.float64)
        vir = np.zeros(6, dtype=np.float64)
        rc = self._lib.gmd_dd_engine_eval(
            self._handle,
            ctypes.byref(pe),
            _ptr_f64(forces),
            _ptr_f64(vir) if compute_virial else None,
        )
        self._check_rc(rc)
        return float(pe.value), forces, vir

    @property
    def positions(self) -> np.ndarray:
        out = np.empty((self.n_atoms, 3), dtype=np.float64)
        self._check_rc(
            self._lib.gmd_dd_engine_get_positions(self._handle, _ptr_f64(out))
        )
        return out

    @positions.setter
    def positions(self, xyz: np.ndarray) -> None:
        arr = np.ascontiguousarray(xyz, dtype=np.float64).reshape(self.n_atoms, 3)
        self._check_rc(
            self._lib.gmd_dd_engine_set_positions(self._handle, _ptr_f64(arr))
        )

    @property
    def velocities(self) -> np.ndarray:
        out = np.empty((self.n_atoms, 3), dtype=np.float64)
        self._check_rc(
            self._lib.gmd_dd_engine_get_velocities(self._handle, _ptr_f64(out))
        )
        return out

    @velocities.setter
    def velocities(self, vel: np.ndarray) -> None:
        arr = np.ascontiguousarray(vel, dtype=np.float64).reshape(self.n_atoms, 3)
        self._check_rc(
            self._lib.gmd_dd_engine_set_velocities(self._handle, _ptr_f64(arr))
        )
        self._has_initialized_vel = True

    @property
    def forces(self) -> np.ndarray:
        out = np.empty((self.n_atoms, 3), dtype=np.float64)
        self._check_rc(self._lib.gmd_dd_engine_get_forces(self._handle, _ptr_f64(out)))
        return out

    def run(
        self,
        steps: int,
        *,
        warmup: int = 0,
        integrator: Integrator | None = None,
        init_temp: float | None = None,
        thermo: int = 0,
        check_every: int = 5,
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
        """Run `steps` domain-decomposed MD steps concurrently across `n_domains` GPUs."""
        integ = integrator if integrator is not None else self.integrator

        if init_temp is not None:
            init_t = float(init_temp)
        elif not self._has_initialized_vel and integ.ensemble != "nve":
            init_t = float(integ.temp_k)
        else:
            init_t = -1.0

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
        sd.press_bar = float(getattr(integ, "press_bar", 1.0))
        sd.tau_p_fs = float(getattr(integ, "tau_p_fs", 1000.0))
        sd.compressibility_bar_inv = float(
            getattr(integ, "compressibility_bar_inv", 4.5e-5)
        )
        sd.barostat_mode = _BARO_MODE_MAP[
            _normalize_barostat_mode(getattr(integ, "barostat_mode", "isotropic"))
        ]
        press_tensor = getattr(integ, "press_target6_bar", None)
        if press_tensor is not None:
            sd.has_press_tensor = 1
            for c_i in range(6):
                sd.press_target6_bar[c_i] = float(press_tensor[c_i])
        else:
            sd.has_press_tensor = 0
        sd.surface_tension_bar_ang = (
            float(getattr(integ, "surface_tension", 0.0)) * 100.0
        )
        sd.seed = int(seed if seed is not None else self.seed)
        sd.thermo_every = int(thermo)
        sd.check_every = int(check_every)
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
        rc = self._lib.gmd_dd_engine_run_stage(
            self._handle, ctypes.byref(sd), ctypes.byref(cr)
        )
        if prog_exc:
            raise prog_exc[0]
        self._check_rc(rc)
        self.integrator = integ
        self._has_initialized_vel = True
        self.seed = (self.seed + 1) & 0xFFFFFFFFFFFFFFFF
        return StageResult._from_c(cr)


class ReplicaPool:
    """Concurrent multi-GPU / multi-core replica executor backed by zero-GIL `ctypes` threads."""

    def __init__(
        self,
        *,
        max_workers: int = 4,
        devices: Sequence[int] | None = None,
        backend: str = "auto",
        threads_per_worker: int = 1,
    ) -> None:
        self.max_workers = max(1, int(max_workers))
        self.devices = tuple(int(d) for d in devices) if devices else (0,)
        self.backend = str(backend)
        self.threads_per_worker = max(1, int(threads_per_worker))

    def map_replicas(
        self,
        systems: Sequence[System],
        potential: PotentialBundle | str | Path | None,
        worker_fn: Callable[[int, Simulation], T],
        *,
        skin: float | None = None,
        base_seed: int = 12345,
    ) -> list[T]:
        """Instantiate an isolated `Simulation` for each replica and execute `worker_fn` in parallel."""
        bundle = make_potential(potential)

        def _run_one(idx: int) -> T:
            dev_id = self.devices[idx % len(self.devices)]
            with Simulation(
                systems[idx],
                bundle,
                skin=skin,
                seed=base_seed + idx * 7919,
                device=self.backend,
                threads=self.threads_per_worker,
                device_id=dev_id,
            ) as sim:
                return worker_fn(idx, sim)

        with ThreadPoolExecutor(
            max_workers=min(self.max_workers, max(1, len(systems)))
        ) as pool:
            return list(pool.map(_run_one, range(len(systems))))


def run_windows(
    window_configs: Sequence[T],
    worker_fn: Callable[[int, T, int, int], object],
    *,
    max_workers: int | None = None,
    devices: Sequence[int] | None = None,
    comm: DistributedContext | None = None,
    base_seed: int = 12345,
) -> list[object]:
    """Run multiple independent simulation windows concurrently across GPUs, CPU threads, or HPC nodes.

    Parameters
    ----------
    window_configs
        Sequence of per-window specifications (e.g. Umbrella centers, alchemical ``lambda`` states,
        temperatures, or ``(system, potential)`` pairs).
    worker_fn
        Callable ``(window_idx, config, device_id, seed) -> result`` executed concurrently with
        zero Python GIL contention inside ``libgmd_core.so`` C++/CUDA stages.
    max_workers
        Maximum concurrent windows per node (defaults to ``min(n_local_windows, max(4, len(devices)))``).
    devices
        CUDA GPU device ordinals to round-robin across (e.g. ``(0, 1, 2, 3)``); defaults to ``(0,)``
        (multiple non-blocking CUDA streams concurrently share GPU 0 for high small-system utilization).
    comm
        Optional ``DistributedContext`` (MPI or zero-dep TCP): partitions windows round-robin across
        nodes (``window_idx % comm.size == comm.rank``) and runs each rank's slice concurrently.
    """
    n_win = len(window_configs)
    if n_win == 0:
        return []
    dev_ids = tuple(int(d) for d in devices) if devices else (0,)
    if comm is not None and comm.size > 1:
        local_indices = [i for i in range(n_win) if (i % comm.size) == comm.rank]
        dev_ids = (comm.local_rank,) if devices is None else dev_ids
    else:
        local_indices = list(range(n_win))

    if not local_indices:
        return []
    n_threads = (
        max(1, int(max_workers))
        if max_workers is not None
        else min(len(local_indices), max(4, len(dev_ids)))
    )

    def _exec(local_pos: int) -> object:
        w_idx = local_indices[local_pos]
        dev_id = dev_ids[local_pos % len(dev_ids)]
        return worker_fn(w_idx, window_configs[w_idx], dev_id, base_seed + w_idx * 7919)

    if n_threads == 1 or len(local_indices) == 1:
        return [_exec(k) for k in range(len(local_indices))]
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        return list(pool.map(_exec, range(len(local_indices))))


@dataclass(frozen=True)
class RemdResult:
    """Replica-Exchange Molecular Dynamics (PT-REMD, REUS, PT-WTE, PTWTE-WTM, PT-OPES) results."""

    temperatures_k: np.ndarray  # (M,) target temperatures [K]
    acceptance_rates: np.ndarray  # (M - 1,) neighbor-pair exchange acceptance fractions
    potential_energy_traces: (
        np.ndarray
    )  # (M, n_exchanges) unbiased PE [eV] per replica slot
    mean_potential_energies: np.ndarray  # (M,) mean unbiased PE [eV] per replica slot
    mean_temperatures_k: (
        np.ndarray
    )  # (M,) measured kinetic temperature [K] per replica slot
    final_systems: list[System]  # Final atomic configurations at each replica slot
    bias_energy_traces: np.ndarray | None = (
        None  # (M, n_exchanges) bias V_r(r_r, U_r) [eV]
    )
    biases: tuple[
        BiasPotential | None, ...
    ] = ()  # Per-replica biases with updated state
    exchange_mode: str = "pt"  # "pt", "reus", or "biased_pt"


@dataclass(frozen=True)
class PtwteWtmResult:
    """Results of a two-stage PTWTE-WTM workflow (Stage 1 WTE -> freeze -> Stage 2 WTM)."""

    stage1_wte: RemdResult
    stage2_wtm: RemdResult
    wte_biases: tuple[WellTemperedMetadynamics, ...]
    wtm_biases: tuple[WellTemperedMetadynamics, ...]
    checkpoint_paths: tuple[Path, ...] = ()


def remd_metropolis_delta(
    beta_i: float,
    beta_j: float,
    u_i: float,
    u_j: float,
    *,
    vi_on_i: float = 0.0,
    vi_on_j: float = 0.0,
    vj_on_i: float = 0.0,
    vj_on_j: float = 0.0,
) -> float:
    """Exact generalized Metropolis exchange exponent `Delta` for `P_acc = min(1, exp(-Delta))`.

    Implements the exact Sugita-Okamoto / Bonomi-Parrinello cross-bias exchange criterion:

        Delta = (beta_i - beta_j) * (U_j - U_i)
                + beta_i * (V_i(r_j, U_j) - V_i(r_i, U_i))
                + beta_j * (V_j(r_i, U_i) - V_j(r_j, U_j))

    Accept the swap with probability `min(1, exp(-Delta))`.
    """
    return float(
        (beta_i - beta_j) * (u_j - u_i)
        + beta_i * (vi_on_j - vi_on_i)
        + beta_j * (vj_on_i - vj_on_j)
    )


def _normalize_remd_inputs(
    temperatures_k: Sequence[float] | float,
    biases: Sequence[BiasPotential | None] | BiasPotential | None,
    exchange_mode: str,
) -> tuple[np.ndarray, list[BiasPotential | None], str]:
    """Validate and align `(temperatures_k, biases, exchange_mode)` for PT, REUS, and biased REMD."""
    from ..sampling.bias import BiasPotential as _BiasBase

    bias_list: list[BiasPotential | None]
    if biases is None:
        if isinstance(temperatures_k, (int, float)):
            raise ValueError(
                "Unbiased REMD requires a sequence of at least 2 temperatures"
            )
        temps = np.asarray(sorted(float(t) for t in temperatures_k), dtype=np.float64)
        m_rep = int(temps.size)
        bias_list = [None] * m_rep
    elif isinstance(biases, _BiasBase):
        if isinstance(temperatures_k, (int, float)):
            raise ValueError(
                "Passing a single BiasPotential requires a sequence of at least 2 temperatures"
            )
        temps = np.asarray(sorted(float(t) for t in temperatures_k), dtype=np.float64)
        m_rep = int(temps.size)
        # Clone per replica so stateful biases evolve independently per temperature slot
        bias_list = [biases.clone() for _ in range(m_rep)]
    else:
        bias_list = list(biases)
        m_rep = len(bias_list)
        if m_rep < 2:
            raise ValueError("REMD requires at least 2 replicas")
        if isinstance(temperatures_k, (int, float)):
            temps = np.full(m_rep, float(temperatures_k), dtype=np.float64)
        else:
            temps = np.asarray([float(t) for t in temperatures_k], dtype=np.float64)
            if temps.size == 1:
                temps = np.full(m_rep, float(temps[0]), dtype=np.float64)
            elif temps.size != m_rep:
                raise ValueError(
                    f"Length of `temperatures_k` ({temps.size}) must match `biases` ({m_rep})"
                )

    if m_rep < 2:
        raise ValueError("REMD requires at least 2 replicas")
    if np.any(temps <= 0.0):
        raise ValueError("All REMD temperatures must be strictly positive")

    has_any_bias = any(b is not None for b in bias_list)
    mode_l = str(exchange_mode).strip().lower()
    if mode_l == "auto":
        if not has_any_bias:
            mode_resolved = "pt"
        elif bool(np.allclose(temps, temps[0])):
            mode_resolved = "reus"
        else:
            mode_resolved = "biased_pt"
    else:
        mode_resolved = mode_l

    return temps, bias_list, mode_resolved


def run_replica_exchange_remd(
    system: System,
    potential: PotentialBundle | str | Path | None = None,
    temperatures_k: Sequence[float] | float = (300.0, 350.0, 400.0, 450.0),
    *,
    biases: Sequence[BiasPotential | None] | BiasPotential | None = None,
    exchange_mode: str = "auto",
    n_exchanges: int = 20,
    steps_per_exchange: int = 100,
    equil_steps: int = 200,
    dt_fs: float = 0.5,
    tau_fs: float = 50.0,
    ensemble: str = "nvt_langevin",
    device: str = "auto",
    devices: Sequence[int] | None = None,
    threads_per_replica: int = 1,
    comm: DistributedContext | None = None,
    seed: int = 12345,
) -> RemdResult:
    """Run Parallel-Tempering or Biased REMD (PT-REMD, REUS, PT-WTE, PTWTE-WTM, PT-MetaD, PT-OPES).

    Supports both unbiased temperature ladders (`biases=None`), uniform-temperature
    Hamiltonian/umbrella replica exchange (`temperatures_k=300.0, biases=[...]`), and
    combined temperature + bias ladders (`PTWTE-WTM`, `PT-MetaD`, `PT-OPES`) using the exact
    generalized Metropolis cross-bias exchange criterion with static (non-depositing)
    cross-evaluation of `V_i(r_j, U_j)` and `V_j(r_i, U_i)`.
    """
    if comm is not None and comm.size > 1:
        return run_distributed_remd(
            system,
            potential,
            temperatures_k,
            comm=comm,
            biases=biases,
            exchange_mode=exchange_mode,
            n_exchanges=n_exchanges,
            steps_per_exchange=steps_per_exchange,
            equil_steps=equil_steps,
            dt_fs=dt_fs,
            tau_fs=tau_fs,
            ensemble=ensemble,
            device=device,
            threads_per_replica=threads_per_replica,
            seed=seed,
        )

    from ..sampling.bias import _propagate_biased_steps

    temps, bias_list, mode_resolved = _normalize_remd_inputs(
        temperatures_k, biases, exchange_mode
    )
    m_rep = int(temps.size)
    has_any_bias = any(b is not None for b in bias_list)

    bundle = make_potential(potential)
    dev_ids = tuple(int(d) for d in devices) if devices else (0,)
    betas = 1.0 / (BOLTZMANN_EV_K * temps)
    rng = np.random.default_rng(seed)
    rep_rngs = [np.random.default_rng(seed + 17 + r * 104729) for r in range(m_rep)]
    cur_systems = [system.copy() for _ in range(m_rep)]

    sims: list[Simulation] = []
    try:
        for r in range(m_rep):
            t_r = float(temps[r])
            integ = (
                Langevin(temp=t_r, dt_fs=dt_fs, tau_fs=tau_fs)
                if "langevin" in ensemble.lower()
                else CSVR(temp=t_r, dt_fs=dt_fs, tau_fs=tau_fs)
            )
            sims.append(
                Simulation(
                    cur_systems[r],
                    bundle,
                    integrator=integ,
                    seed=seed + r * 104729,
                    device=device,
                    threads=threads_per_replica,
                    device_id=dev_ids[r % len(dev_ids)],
                )
            )

        def _equil_one(r: int) -> None:
            if equil_steps <= 0:
                return
            rep_bias = bias_list[r]
            if rep_bias is None:
                sims[r].run(equil_steps, init_temp=float(temps[r]))
                cur_systems[r].positions = sims[r].positions
                cur_systems[r].velocities = sims[r].velocities
            else:
                _propagate_biased_steps(
                    sims[r],
                    cur_systems[r],
                    rep_bias,
                    steps=0,
                    warmup_steps=equil_steps,
                    temp=float(temps[r]),
                    dt_fs=dt_fs,
                    tau_fs=tau_fs,
                    ensemble=ensemble,
                    rng=rep_rngs[r],
                    step_offset=0,
                    total_prod_steps=max(1, n_exchanges * steps_per_exchange),
                    record_samples=False,
                )

        def _step_one(r: int, ex_idx: int) -> tuple[float, float, float]:
            rep_bias = bias_list[r]
            if rep_bias is None:
                sr = sims[r].run(steps_per_exchange, thermo=steps_per_exchange)
                cur_systems[r].positions = sims[r].positions
                cur_systems[r].velocities = sims[r].velocities
                return float(sr.final_pe_ev), 0.0, float(sr.final_temp_k)
            pe_f, vb_f, kt_f, _ = _propagate_biased_steps(
                sims[r],
                cur_systems[r],
                rep_bias,
                steps=steps_per_exchange,
                warmup_steps=0,
                temp=float(temps[r]),
                dt_fs=dt_fs,
                tau_fs=tau_fs,
                ensemble=ensemble,
                rng=rep_rngs[r],
                step_offset=ex_idx * steps_per_exchange,
                total_prod_steps=max(1, n_exchanges * steps_per_exchange),
                record_samples=False,
            )
            return pe_f, vb_f, kt_f

        with ThreadPoolExecutor(max_workers=m_rep) as pool:
            if equil_steps > 0:
                list(pool.map(_equil_one, range(m_rep)))

            attempts = np.zeros(m_rep - 1, dtype=np.int64)
            accepts = np.zeros(m_rep - 1, dtype=np.int64)
            pe_traces = np.zeros((m_rep, n_exchanges), dtype=np.float64)
            vb_traces = np.zeros((m_rep, n_exchanges), dtype=np.float64)
            temp_acc = np.zeros(m_rep, dtype=np.float64)

            for ex in range(n_exchanges):
                step_out = list(
                    pool.map(lambda r, ex_i=ex: _step_one(r, ex_i), range(m_rep))
                )
                energies = np.array([row[0] for row in step_out], dtype=np.float64)
                for r in range(m_rep):
                    pe_traces[r, ex] = energies[r]
                    vb_traces[r, ex] = step_out[r][1]
                    temp_acc[r] += step_out[r][2]

                cur_step = (ex + 1) * steps_per_exchange
                # Alternate even (0,1),(2,3)... and odd (1,2),(3,4)... adjacent pair swaps
                parity = ex & 1
                for i in range(parity, m_rep - 1, 2):
                    j = i + 1
                    attempts[i] += 1

                    # Static (non-depositing) cross-evaluation of V_i and V_j on both replicas
                    bi = bias_list[i]
                    bj = bias_list[j]
                    vi_on_i = (
                        bi.potential(
                            cur_systems[i],
                            potential_energy_ev=float(energies[i]),
                            temp_k=float(temps[i]),
                            step=cur_step,
                        )
                        if bi is not None
                        else 0.0
                    )
                    vi_on_j = (
                        bi.potential(
                            cur_systems[j],
                            potential_energy_ev=float(energies[j]),
                            temp_k=float(temps[i]),
                            step=cur_step,
                        )
                        if bi is not None
                        else 0.0
                    )
                    vj_on_i = (
                        bj.potential(
                            cur_systems[i],
                            potential_energy_ev=float(energies[i]),
                            temp_k=float(temps[j]),
                            step=cur_step,
                        )
                        if bj is not None
                        else 0.0
                    )
                    vj_on_j = (
                        bj.potential(
                            cur_systems[j],
                            potential_energy_ev=float(energies[j]),
                            temp_k=float(temps[j]),
                            step=cur_step,
                        )
                        if bj is not None
                        else 0.0
                    )

                    delta = remd_metropolis_delta(
                        float(betas[i]),
                        float(betas[j]),
                        float(energies[i]),
                        float(energies[j]),
                        vi_on_i=vi_on_i,
                        vi_on_j=vi_on_j,
                        vj_on_i=vj_on_i,
                        vj_on_j=vj_on_j,
                    )
                    if delta <= 0.0 or rng.random() < math.exp(max(-delta, -700.0)):
                        accepts[i] += 1
                        xi = sims[i].positions
                        xj = sims[j].positions
                        vi = sims[i].velocities
                        vj = sims[j].velocities
                        scale_i = math.sqrt(temps[i] / temps[j])
                        scale_j = math.sqrt(temps[j] / temps[i])
                        sims[i].positions = xj
                        sims[j].positions = xi
                        sims[i].velocities = vj * scale_i
                        sims[j].velocities = vi * scale_j
                        cur_systems[i].positions = xj.copy()
                        cur_systems[j].positions = xi.copy()
                        cur_systems[i].velocities = (vj * scale_i).copy()
                        cur_systems[j].velocities = (vi * scale_j).copy()
                        energies[i], energies[j] = energies[j], energies[i]

        final_sys: list[System] = []
        for r in range(m_rep):
            s_out = system.copy()
            s_out.positions = sims[r].positions
            s_out.velocities = sims[r].velocities
            final_sys.append(s_out)

        acc_rates = np.where(attempts > 0, accepts / np.maximum(attempts, 1), 0.0)
        return RemdResult(
            temperatures_k=temps,
            acceptance_rates=acc_rates,
            potential_energy_traces=pe_traces,
            mean_potential_energies=np.mean(pe_traces, axis=1),
            mean_temperatures_k=temp_acc / max(1, n_exchanges),
            final_systems=final_sys,
            bias_energy_traces=vb_traces if has_any_bias else None,
            biases=tuple(bias_list),
            exchange_mode=mode_resolved,
        )
    finally:
        for s in sims:
            s.close()


def run_ptwte_wtm(
    system: System,
    potential: PotentialBundle | str | Path | None,
    cvs: CV | Sequence[CV],
    temperatures_k: Sequence[float] = (300.0, 360.0, 430.0, 520.0),
    *,
    wte_sigma_ev: float = 0.05,
    wte_height_ev: float = 0.015,
    wte_bias_factor: float = 10.0,
    wte_pace_steps: int = 25,
    wte_exchanges: int = 20,
    wte_steps_per_exchange: int = 50,
    wtm_sigma: float | Sequence[float] = 0.1,
    wtm_height_ev: float = 0.015,
    wtm_bias_factor: float = 10.0,
    wtm_pace_steps: int = 25,
    wtm_exchanges: int = 30,
    wtm_steps_per_exchange: int = 50,
    equil_steps: int = 100,
    dt_fs: float = 0.5,
    tau_fs: float = 50.0,
    ensemble: str = "nvt_langevin",
    extra_bias: BiasPotential | None = None,
    checkpoint_dir: str | Path | None = None,
    device: str = "auto",
    devices: Sequence[int] | None = None,
    threads_per_replica: int = 1,
    comm: DistributedContext | None = None,
    seed: int = 12345,
) -> PtwteWtmResult:
    """Run the classic two-stage PTWTE-WTM workflow (Bonomi & Parrinello 2010; Deighan et al. 2012).

    - **Stage 1 (PT-WTE)**: Builds per-replica Well-Tempered Ensemble biases on `CV.energy()`
      across `temperatures_k` to widen potential-energy overlap and boost replica-exchange rates.
    - **Checkpoint & Freeze**: Optionally saves each WTE bias to `checkpoint_dir` via `.save()`,
      reloads via `BiasPotential.load()`, and freezes every WTE bias (`.freeze()`) so zero new
      energy hills are deposited in Stage 2.
    - **Stage 2 (PTWTE-WTM)**: Combines each frozen WTE bias with an active
      `WellTemperedMetadynamics` bias on the target `cvs` (`wte_frozen[r] + wtm[r]`) inside
      biased REMD.
    """
    from ..sampling.bias import BiasPotential as _BiasBase
    from ..sampling.bias import WellTemperedMetadynamics as _WTM
    from ..sampling.cv import CV as _CV

    temps = sorted(float(t) for t in temperatures_k)
    m_rep = len(temps)
    if m_rep < 2:
        raise ValueError("PTWTE-WTM requires at least 2 replica temperatures")

    # Stage 1: Well-Tempered Ensemble (WTE) on CV.energy()
    wte_list = [
        _WTM(
            _CV.energy(),
            sigma=wte_sigma_ev,
            height_ev=wte_height_ev,
            bias_factor=wte_bias_factor,
            pace_steps=wte_pace_steps,
        )
        for _ in range(m_rep)
    ]
    res_wte = run_replica_exchange_remd(
        system,
        potential,
        temps,
        biases=wte_list,
        n_exchanges=wte_exchanges,
        steps_per_exchange=wte_steps_per_exchange,
        equil_steps=equil_steps,
        dt_fs=dt_fs,
        tau_fs=tau_fs,
        ensemble=ensemble,
        device=device,
        devices=devices,
        threads_per_replica=threads_per_replica,
        comm=comm,
        seed=seed,
    )

    ckpt_paths: list[Path] = []
    frozen_wte: list[_WTM] = []
    if checkpoint_dir is not None:
        cdir = Path(checkpoint_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        for r, wte_b in enumerate(wte_list):
            p = wte_b.save(cdir / f"wte_replica_{r}.json")
            ckpt_paths.append(p)
            loaded = _BiasBase.load(p)
            assert isinstance(loaded, _WTM)
            frozen_wte.append(loaded.freeze())
    else:
        for wte_b in wte_list:
            frozen_wte.append(wte_b.freeze())

    # Stage 2: Frozen WTE + Active WTM on target CVs (+ optional extra_bias e.g. walls)
    wtm_list = [
        _WTM(
            cvs,
            sigma=wtm_sigma,
            height_ev=wtm_height_ev,
            bias_factor=wtm_bias_factor,
            pace_steps=wtm_pace_steps,
        )
        for _ in range(m_rep)
    ]
    stage2_biases: list[_BiasBase] = []
    for r in range(m_rep):
        b_r: _BiasBase = frozen_wte[r] + wtm_list[r]
        if extra_bias is not None:
            b_r = b_r + extra_bias.clone()
        stage2_biases.append(b_r)

    res_wtm = run_replica_exchange_remd(
        res_wte.final_systems[0],
        potential,
        temps,
        biases=stage2_biases,
        n_exchanges=wtm_exchanges,
        steps_per_exchange=wtm_steps_per_exchange,
        equil_steps=0,
        dt_fs=dt_fs,
        tau_fs=tau_fs,
        ensemble=ensemble,
        device=device,
        devices=devices,
        threads_per_replica=threads_per_replica,
        comm=comm,
        seed=seed + 99991,
    )
    return PtwteWtmResult(
        stage1_wte=res_wte,
        stage2_wtm=res_wtm,
        wte_biases=tuple(frozen_wte),
        wtm_biases=tuple(wtm_list),
        checkpoint_paths=tuple(ckpt_paths),
    )


def eval_batched_qmmm(
    sims: Sequence[Simulation],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Evaluate potential energies and forces across ``B`` GPU QM/MM simulations in one batched QM solve.

    All ``Simulation`` instances must reside on the same CUDA device and use
    ``engine="generativeqc"`` with semiempirical ``GFN2-xTB`` QM/MM.
    """
    n_win = len(sims)
    if n_win == 0:
        return np.empty(0, dtype=np.float64), []
    lib = _load_core_lib()
    c_handles = (c_void_p * n_win)(*[s._handle for s in sims])
    pe_arr = np.zeros(n_win, dtype=np.float64)
    forces_list = [np.empty((s.n_atoms, 3), dtype=np.float64) for s in sims]
    c_fptrs = (ctypes.POINTER(c_double) * n_win)(*[_ptr_f64(f) for f in forces_list])
    rc = lib.gmd_engine_batch_eval_qmmm(c_handles, n_win, _ptr_f64(pe_arr), c_fptrs)
    if rc != 0:
        err = lib.gmd_engine_last_error(sims[0]._handle)
        msg = err.decode("utf-8", errors="replace") if err else "unknown error"
        raise RuntimeError(f"Batched QM/MM evaluation failed: {msg}")
    return pe_arr, forces_list


def run_batched_qmmm(
    sims: Sequence[Simulation],
    steps: int,
    *,
    warmup: int = 0,
    integrator: Integrator | None = None,
    init_temp: float | None = None,
    thermo: int = 0,
    check_every: int = 5,
    seeds: Sequence[int] | None = None,
    traj_paths: Sequence[str | Path | None] | None = None,
    traj_every: int = 100,
    traj_append: bool = False,
    verbose: bool = False,
) -> list[StageResult]:
    """Run ``B`` GPU QM/MM MD windows in lockstep with ONE batched GPU GFN2-xTB solve per step.

    Drives all ``B`` windows (e.g. Umbrella Sampling windows or parallel trajectories) together so
    all ``B`` QM Hamiltonians are diagonalized in a single batched cuSOLVER call on the GPU,
    multiplying aggregate QM/MM throughput across RTX/datacenter GPUs.
    """
    n_win = len(sims)
    if n_win == 0:
        return []
    if seeds is not None and len(seeds) != n_win:
        raise ValueError(f"Expected {n_win} seeds, got {len(seeds)}")
    if traj_paths is not None and len(traj_paths) != n_win:
        raise ValueError(f"Expected {n_win} traj_paths, got {len(traj_paths)}")
    lib = _load_core_lib()
    integ = integrator if integrator is not None else sims[0].integrator
    ens_b = integ.ensemble.encode("utf-8")

    c_handles = (c_void_p * n_win)(*[s._handle for s in sims])
    c_stages = (_CStageDesc * n_win)()
    c_results = (_CStageResult * n_win)()
    traj_bytes: list[bytes | None] = []

    for i, sim in enumerate(sims):
        if init_temp is not None:
            init_t = float(init_temp)
        elif not sim._has_initialized_vel and integ.ensemble != "nve":
            init_t = float(integ.temp_k)
        else:
            init_t = -1.0

        tp = traj_paths[i] if traj_paths is not None else None
        tb = str(tp).encode("utf-8") if tp is not None else None
        traj_bytes.append(tb)

        sd = c_stages[i]
        sd.name = ens_b
        sd.ensemble = ens_b
        sd.steps = int(steps)
        sd.warmup = int(warmup)
        sd.dt_fs = float(integ.dt_fs)
        sd.temp_k = float(integ.temp_k)
        sd.tau_fs = float(integ.tau_fs)
        sd.init_temp_k = init_t
        sd.seed = int(seeds[i] if seeds is not None else sim.seed)
        sd.thermo_every = int(thermo)
        sd.check_every = int(check_every)
        sd.compute_virial = 0
        sd.traj_path = tb
        sd.traj_every = int(traj_every) if tb is not None else 0
        sd.traj_append = 1 if traj_append else 0
        sd.dump_forces_path = None
        sd.verbose = 1 if verbose else 0

    rc = lib.gmd_engine_batch_run_stage_qmmm(c_handles, n_win, c_stages, c_results)
    if rc != 0:
        err = lib.gmd_engine_last_error(sims[0]._handle)
        msg = err.decode("utf-8", errors="replace") if err else "unknown error"
        raise RuntimeError(f"Batched QM/MM MD stage failed: {msg}")
    for sim in sims:
        sim.integrator = integ
        sim._has_initialized_vel = True
        sim.seed = (sim.seed + 1) & 0xFFFFFFFFFFFFFFFF
    return [StageResult._from_c(c_results[i]) for i in range(n_win)]
