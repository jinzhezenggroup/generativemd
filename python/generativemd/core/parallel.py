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
from ctypes import c_double, c_void_p
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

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
    CSVR,
    NVE,
    Integrator,
    Langevin,
    ProgressEvent,
    Simulation,
    StageResult,
    _build_c_potential_desc,
    _build_c_stage_desc,
    _build_c_system_desc,
    _CStageDesc,
    _CStageResult,
    _decode_err,
    _load_core_lib,
    _NativeEngineBase,
    _ptr_f64,
    _ptr_i32,
)

BOLTZMANN_EV_K = 8.617333262145179e-5
T = TypeVar("T")


class DomainDecomposedSimulation(_NativeEngineBase):
    """Multi-GPU spatial domain-decomposed simulation session (`gmd_dd_engine_*`)."""

    _c_prefix: ClassVar[str] = "gmd_dd_engine"
    _err_label: ClassVar[str] = "GenerativeMD DD engine"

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
            dev_list = [0] * max(1, int(n_domains) if n_domains is not None else 2)
        self.devices = tuple(dev_list)
        self.n_domains = len(self.devices)

        csys, _sys_keep = _build_c_system_desc(self.system)
        cpot, _pot_keep = _build_c_potential_desc(self.system, self.bundle, skin=skin)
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
            msg = _decode_err(self._lib.gmd_dd_engine_last_error)
            raise RuntimeError(f"Failed to create Multi-GPU DD engine: {msg}")
        self._handle = handle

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
        return self._run_md_stage(
            steps,
            warmup=warmup,
            integrator=integrator,
            init_temp=init_temp,
            thermo=thermo,
            check_every=check_every,
            virial=virial,
            traj=traj,
            traj_every=traj_every,
            traj_append=traj_append,
            dump_forces=dump_forces,
            seed=seed,
            verbose=verbose,
            stage_name=stage_name,
            progress_every_steps=progress_every_steps,
            progress_callback=progress_callback,
        )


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
            with Simulation(
                systems[idx],
                bundle,
                skin=skin,
                seed=base_seed + idx * 7919,
                device=self.backend,
                threads=self.threads_per_worker,
                device_id=self.devices[idx % len(self.devices)],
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
        CUDA GPU device ordinals to round-robin across (e.g. ``(0, 1, 2, 3)``); defaults to ``(0,)``.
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
        return worker_fn(
            w_idx,
            window_configs[w_idx],
            dev_ids[local_pos % len(dev_ids)],
            base_seed + w_idx * 7919,
        )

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


def _eval_bias_pot(
    bias: BiasPotential | None,
    sys_obj: System,
    pe_ev: float,
    temp_k: float,
    step: int,
) -> float:
    """Static (non-depositing) evaluation of optional replica bias potential."""
    if bias is None:
        return 0.0
    return float(
        bias.potential(sys_obj, potential_energy_ev=pe_ev, temp_k=temp_k, step=step)
    )


def _make_remd_integrator(
    ensemble: str, temp_k: float, dt_fs: float, tau_fs: float
) -> Integrator:
    if "langevin" in ensemble.lower():
        return Langevin(temp=temp_k, dt_fs=dt_fs, tau_fs=tau_fs)
    return CSVR(temp=temp_k, dt_fs=dt_fs, tau_fs=tau_fs)


def _equil_remd_slot(
    sim: Simulation,
    cur_sys: System,
    rep_bias: BiasPotential | None,
    *,
    equil_steps: int,
    temp_k: float,
    dt_fs: float,
    tau_fs: float,
    ensemble: str,
    rng: np.random.Generator,
    total_prod_steps: int,
) -> None:
    if equil_steps <= 0:
        return
    if rep_bias is None:
        sim.run(equil_steps, init_temp=temp_k)
        cur_sys.positions = sim.positions
        cur_sys.velocities = sim.velocities
        return
    from ..sampling.bias import _propagate_biased_steps

    _propagate_biased_steps(
        sim,
        cur_sys,
        rep_bias,
        steps=0,
        warmup_steps=equil_steps,
        temp=temp_k,
        dt_fs=dt_fs,
        tau_fs=tau_fs,
        ensemble=ensemble,
        rng=rng,
        step_offset=0,
        total_prod_steps=total_prod_steps,
        record_samples=False,
    )


def _step_remd_slot(
    sim: Simulation,
    cur_sys: System,
    rep_bias: BiasPotential | None,
    *,
    steps_per_exchange: int,
    temp_k: float,
    dt_fs: float,
    tau_fs: float,
    ensemble: str,
    rng: np.random.Generator,
    step_offset: int,
    total_prod_steps: int,
) -> tuple[float, float, float]:
    if rep_bias is None:
        sr = sim.run(steps_per_exchange, thermo=steps_per_exchange)
        cur_sys.positions = sim.positions
        cur_sys.velocities = sim.velocities
        return float(sr.final_pe_ev), 0.0, float(sr.final_temp_k)
    from ..sampling.bias import _propagate_biased_steps

    pe_f, vb_f, kt_f, _ = _propagate_biased_steps(
        sim,
        cur_sys,
        rep_bias,
        steps=steps_per_exchange,
        warmup_steps=0,
        temp=temp_k,
        dt_fs=dt_fs,
        tau_fs=tau_fs,
        ensemble=ensemble,
        rng=rng,
        step_offset=step_offset,
        total_prod_steps=total_prod_steps,
        record_samples=False,
    )
    return pe_f, vb_f, kt_f


def _swap_local_replicas(
    sim_i: Simulation,
    sim_j: Simulation,
    sys_i: System,
    sys_j: System,
    temp_i: float,
    temp_j: float,
) -> None:
    """Swap coordinates and Boltzmann-rescaled velocities between two local replica slots."""
    xi, xj = sim_i.positions, sim_j.positions
    vi, vj = sim_i.velocities, sim_j.velocities
    new_vi = vj * math.sqrt(temp_i / temp_j)
    new_vj = vi * math.sqrt(temp_j / temp_i)
    sim_i.positions, sim_j.positions = xj, xi
    sim_i.velocities, sim_j.velocities = new_vi, new_vj
    sys_i.positions, sys_j.positions = xj.copy(), xi.copy()
    sys_i.velocities, sys_j.velocities = new_vi.copy(), new_vj.copy()


def _normalize_remd_inputs(
    temperatures_k: Sequence[float] | float,
    biases: Sequence[BiasPotential | None] | BiasPotential | None,
    exchange_mode: str,
) -> tuple[np.ndarray, list[BiasPotential | None], str]:
    """Validate and align `(temperatures_k, biases, exchange_mode)` for PT, REUS, and biased REMD."""
    from ..sampling.bias import BiasPotential as _BiasBase

    bias_list: list[BiasPotential | None]
    if biases is None or isinstance(biases, _BiasBase):
        if isinstance(temperatures_k, (int, float)):
            msg = (
                "Unbiased REMD requires a sequence of at least 2 temperatures"
                if biases is None
                else "Passing a single BiasPotential requires a sequence of at least 2 temperatures"
            )
            raise ValueError(msg)
        temps = np.asarray(sorted(float(t) for t in temperatures_k), dtype=np.float64)
        m_rep = int(temps.size)
        # Clone per replica so stateful biases evolve independently per temperature slot
        bias_list = (
            [None] * m_rep if biases is None else [biases.clone() for _ in range(m_rep)]
        )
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
        mode_resolved = (
            "pt"
            if not has_any_bias
            else ("reus" if bool(np.allclose(temps, temps[0])) else "biased_pt")
        )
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

    temps, bias_list, mode_resolved = _normalize_remd_inputs(
        temperatures_k, biases, exchange_mode
    )
    m_rep = int(temps.size)
    has_any_bias = any(b is not None for b in bias_list)
    total_prod = max(1, n_exchanges * steps_per_exchange)

    bundle = make_potential(potential)
    dev_ids = tuple(int(d) for d in devices) if devices else (0,)
    betas = 1.0 / (BOLTZMANN_EV_K * temps)
    rng = np.random.default_rng(seed)
    rep_rngs = [np.random.default_rng(seed + 17 + r * 104729) for r in range(m_rep)]
    cur_systems = [system.copy() for _ in range(m_rep)]

    sims: list[Simulation] = []
    try:
        for r in range(m_rep):
            sims.append(
                Simulation(
                    cur_systems[r],
                    bundle,
                    integrator=_make_remd_integrator(
                        ensemble, float(temps[r]), dt_fs, tau_fs
                    ),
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
                        lambda r: _equil_remd_slot(
                            sims[r],
                            cur_systems[r],
                            bias_list[r],
                            equil_steps=equil_steps,
                            temp_k=float(temps[r]),
                            dt_fs=dt_fs,
                            tau_fs=tau_fs,
                            ensemble=ensemble,
                            rng=rep_rngs[r],
                            total_prod_steps=total_prod,
                        ),
                        range(m_rep),
                    )
                )

            attempts = np.zeros(m_rep - 1, dtype=np.int64)
            accepts = np.zeros(m_rep - 1, dtype=np.int64)
            pe_traces = np.zeros((m_rep, n_exchanges), dtype=np.float64)
            vb_traces = np.zeros((m_rep, n_exchanges), dtype=np.float64)
            temp_acc = np.zeros(m_rep, dtype=np.float64)

            for ex in range(n_exchanges):
                step_out = list(
                    pool.map(
                        lambda r, ex_i=ex: _step_remd_slot(
                            sims[r],
                            cur_systems[r],
                            bias_list[r],
                            steps_per_exchange=steps_per_exchange,
                            temp_k=float(temps[r]),
                            dt_fs=dt_fs,
                            tau_fs=tau_fs,
                            ensemble=ensemble,
                            rng=rep_rngs[r],
                            step_offset=ex_i * steps_per_exchange,
                            total_prod_steps=total_prod,
                        ),
                        range(m_rep),
                    )
                )
                energies = np.array([row[0] for row in step_out], dtype=np.float64)
                pe_traces[:, ex] = energies
                vb_traces[:, ex] = [row[1] for row in step_out]
                temp_acc += [row[2] for row in step_out]

                cur_step = (ex + 1) * steps_per_exchange
                # Alternate even (0,1),(2,3)... and odd (1,2),(3,4)... adjacent pair swaps
                for i in range(ex & 1, m_rep - 1, 2):
                    j = i + 1
                    attempts[i] += 1
                    ti, tj = float(temps[i]), float(temps[j])
                    ei, ej = float(energies[i]), float(energies[j])
                    delta = remd_metropolis_delta(
                        float(betas[i]),
                        float(betas[j]),
                        ei,
                        ej,
                        vi_on_i=_eval_bias_pot(
                            bias_list[i], cur_systems[i], ei, ti, cur_step
                        ),
                        vi_on_j=_eval_bias_pot(
                            bias_list[i], cur_systems[j], ej, ti, cur_step
                        ),
                        vj_on_i=_eval_bias_pot(
                            bias_list[j], cur_systems[i], ei, tj, cur_step
                        ),
                        vj_on_j=_eval_bias_pot(
                            bias_list[j], cur_systems[j], ej, tj, cur_step
                        ),
                    )
                    if delta <= 0.0 or rng.random() < math.exp(max(-delta, -700.0)):
                        accepts[i] += 1
                        _swap_local_replicas(
                            sims[i], sims[j], cur_systems[i], cur_systems[j], ti, tj
                        )
                        energies[i], energies[j] = energies[j], energies[i]

        final_sys: list[System] = []
        for r in range(m_rep):
            s_out = system.copy()
            s_out.positions = sims[r].positions
            s_out.velocities = sims[r].velocities
            final_sys.append(s_out)

        return RemdResult(
            temperatures_k=temps,
            acceptance_rates=np.where(
                attempts > 0, accepts / np.maximum(attempts, 1), 0.0
            ),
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

    common_kw: dict[str, Any] = {
        "dt_fs": dt_fs,
        "tau_fs": tau_fs,
        "ensemble": ensemble,
        "device": device,
        "devices": devices,
        "threads_per_replica": threads_per_replica,
        "comm": comm,
    }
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
        seed=seed,
        **common_kw,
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
        frozen_wte = [wte_b.freeze() for wte_b in wte_list]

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
    stage2_biases: list[_BiasBase] = [
        (frozen_wte[r] + wtm_list[r] + extra_bias.clone())
        if extra_bias is not None
        else (frozen_wte[r] + wtm_list[r])
        for r in range(m_rep)
    ]
    res_wtm = run_replica_exchange_remd(
        res_wte.final_systems[0],
        potential,
        temps,
        biases=stage2_biases,
        n_exchanges=wtm_exchanges,
        steps_per_exchange=wtm_steps_per_exchange,
        equil_steps=0,
        seed=seed + 99991,
        **common_kw,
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
    if lib.gmd_engine_batch_eval_qmmm(c_handles, n_win, _ptr_f64(pe_arr), c_fptrs) != 0:
        msg = _decode_err(lib.gmd_engine_last_error, sims[0]._handle)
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

    c_handles = (c_void_p * n_win)(*[s._handle for s in sims])
    c_stages = (_CStageDesc * n_win)()
    c_results = (_CStageResult * n_win)()
    keepalive: list[Any] = []

    for i, sim in enumerate(sims):
        sd, keep, _ = _build_c_stage_desc(
            integ,
            steps=steps,
            warmup=warmup,
            init_temp=init_temp,
            has_initialized_vel=sim._has_initialized_vel,
            thermo=thermo,
            check_every=check_every,
            virial=False,
            traj=traj_paths[i] if traj_paths is not None else None,
            traj_every=traj_every,
            traj_append=traj_append,
            seed=seeds[i] if seeds is not None else sim.seed,
            verbose=verbose,
            stage_name=integ.ensemble,
        )
        c_stages[i] = sd
        keepalive.append(keep)

    if lib.gmd_engine_batch_run_stage_qmmm(c_handles, n_win, c_stages, c_results) != 0:
        msg = _decode_err(lib.gmd_engine_last_error, sims[0]._handle)
        raise RuntimeError(f"Batched QM/MM MD stage failed: {msg}")
    for sim in sims:
        sim.integrator = integ
        sim._has_initialized_vel = True
        sim.seed = (sim.seed + 1) & 0xFFFFFFFFFFFFFFFF
    return [StageResult._from_c(c_results[i]) for i in range(n_win)]
