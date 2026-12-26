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
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_char_p, c_double, c_void_p
from dataclasses import dataclass
from pathlib import Path
from typing import Self, TypeVar

import numpy as np

from .compiler import PotentialBundle
from .compiler import potential as make_potential
from .distributed import DistributedContext, run_distributed_remd
from .simulation import (
    CSVR,
    NVE,
    Integrator,
    Langevin,
    Simulation,
    StageResult,
    _CModelBundle,
    _CPotentialDesc,
    _CStageDesc,
    _CStageResult,
    _CSystemDesc,
    _CTopologyDesc,
    _load_core_lib,
    _populate_c_topology,
    _ptr_f64,
    _ptr_i32,
)
from .system import System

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
        self._lib = _load_core_lib()
        self._handle = c_void_p(None)
        self.system = system.copy()
        self.bundle = make_potential(potential)
        self.integrator = integrator if integrator is not None else NVE()
        self.seed = int(seed)
        self._has_initialized_vel = system.velocities is not None

        if devices is not None:
            dev_list = [int(d) for d in devices]
            if not dev_list:
                raise ValueError("`devices` must contain at least one GPU device ordinal")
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
            csys.pbc[a] = 1 if self.system.pbc[a] else 0

        so_bytes = [str(p).encode("utf-8") for p in self.bundle.so_paths]
        w_bytes = [str(w).encode("utf-8") if w is not None else None for w in self.bundle.weights_paths]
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

    def eval(self, *, compute_virial: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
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
        self._check_rc(self._lib.gmd_dd_engine_get_positions(self._handle, _ptr_f64(out)))
        return out

    @positions.setter
    def positions(self, xyz: np.ndarray) -> None:
        arr = np.ascontiguousarray(xyz, dtype=np.float64).reshape(self.n_atoms, 3)
        self._check_rc(self._lib.gmd_dd_engine_set_positions(self._handle, _ptr_f64(arr)))

    @property
    def velocities(self) -> np.ndarray:
        out = np.empty((self.n_atoms, 3), dtype=np.float64)
        self._check_rc(self._lib.gmd_dd_engine_get_velocities(self._handle, _ptr_f64(out)))
        return out

    @velocities.setter
    def velocities(self, vel: np.ndarray) -> None:
        arr = np.ascontiguousarray(vel, dtype=np.float64).reshape(self.n_atoms, 3)
        self._check_rc(self._lib.gmd_dd_engine_set_velocities(self._handle, _ptr_f64(arr)))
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
    ) -> StageResult:
        """Run `steps` domain-decomposed MD steps concurrently across `n_domains` GPUs."""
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
        traj_b = str(traj).encode("utf-8") if traj is not None else None
        dump_b = str(dump_forces).encode("utf-8") if dump_forces is not None else None

        sd = _CStageDesc()
        sd.name = ens_b
        sd.ensemble = ens_b
        sd.steps = int(steps)
        sd.warmup = int(warmup)
        sd.dt_fs = float(integ.dt_fs)
        sd.temp_k = float(integ.temp_k)
        sd.tau_fs = float(integ.tau_fs)
        sd.init_temp_k = init_t
        sd.seed = int(seed if seed is not None else self.seed)
        sd.thermo_every = int(thermo)
        sd.check_every = int(check_every)
        sd.compute_virial = 1 if virial else 0
        sd.traj_path = traj_b
        sd.traj_every = int(traj_every) if traj is not None else 0
        sd.traj_append = 1 if traj_append else 0
        sd.dump_forces_path = dump_b
        sd.verbose = 1 if verbose else 0

        cr = _CStageResult()
        self._check_rc(
            self._lib.gmd_dd_engine_run_stage(self._handle, ctypes.byref(sd), ctypes.byref(cr))
        )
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

        with ThreadPoolExecutor(max_workers=min(self.max_workers, max(1, len(systems)))) as pool:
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
    """Parallel-Tempering Replica-Exchange Molecular Dynamics (REMD) results."""

    temperatures_k: np.ndarray        # (M,) sorted target temperatures [K]
    acceptance_rates: np.ndarray      # (M - 1,) neighbor-pair exchange acceptance fractions
    potential_energy_traces: np.ndarray  # (M, n_exchanges) PE [eV] at each replica temperature
    mean_potential_energies: np.ndarray  # (M,) mean PE [eV] per temperature
    mean_temperatures_k: np.ndarray   # (M,) measured kinetic temperature [K] per replica
    final_systems: list[System]       # Final atomic configurations at each temperature


def run_replica_exchange_remd(
    system: System,
    potential: PotentialBundle | str | Path | None = None,
    temperatures_k: Sequence[float] = (300.0, 350.0, 400.0, 450.0),
    *,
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
    """Run Parallel-Tempering REMD concurrently across multi-node ranks, GPUs, or OpenMP threads."""
    if comm is not None and comm.size > 1:
        return run_distributed_remd(
            system,
            potential,
            temperatures_k,
            comm=comm,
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
    temps = np.asarray(sorted(float(t) for t in temperatures_k), dtype=np.float64)
    m_rep = int(temps.size)
    if m_rep < 2:
        raise ValueError("REMD requires at least 2 replica temperatures")
    if np.any(temps <= 0.0):
        raise ValueError("All REMD temperatures must be strictly positive")

    bundle = make_potential(potential)
    dev_ids = tuple(int(d) for d in devices) if devices else (0,)
    betas = 1.0 / (BOLTZMANN_EV_K * temps)
    rng = np.random.default_rng(seed)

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
                    system,
                    bundle,
                    integrator=integ,
                    seed=seed + r * 104729,
                    device=device,
                    threads=threads_per_replica,
                    device_id=dev_ids[r % len(dev_ids)],
                )
            )

        with ThreadPoolExecutor(max_workers=m_rep) as pool:
            if equil_steps > 0:
                list(
                    pool.map(
                        lambda r: sims[r].run(equil_steps, init_temp=float(temps[r])),
                        range(m_rep),
                    )
                )

            attempts = np.zeros(m_rep - 1, dtype=np.int64)
            accepts = np.zeros(m_rep - 1, dtype=np.int64)
            pe_traces = np.zeros((m_rep, n_exchanges), dtype=np.float64)
            temp_acc = np.zeros(m_rep, dtype=np.float64)

            for ex in range(n_exchanges):
                stage_res = list(
                    pool.map(
                        lambda r: sims[r].run(steps_per_exchange, thermo=steps_per_exchange),
                        range(m_rep),
                    )
                )
                energies = np.array([sr.final_pe_ev for sr in stage_res], dtype=np.float64)
                for r in range(m_rep):
                    pe_traces[r, ex] = energies[r]
                    temp_acc[r] += stage_res[r].final_temp_k

                # Alternate even (0,1),(2,3)... and odd (1,2),(3,4)... adjacent pair swaps
                parity = ex & 1
                for i in range(parity, m_rep - 1, 2):
                    j = i + 1
                    attempts[i] += 1
                    # Metropolis acceptance: Delta = (beta_i - beta_j) * (U_j - U_i)
                    # Since T_i < T_j => beta_i > beta_j, if U_j < U_i then Delta > 0 => P_acc = 1!
                    delta = (betas[i] - betas[j]) * (energies[j] - energies[i])
                    if delta >= 0.0 or rng.random() < math.exp(max(delta, -700.0)):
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
        )
    finally:
        for s in sims:
            s.close()
