"""Multi-Node Distributed Parallelism Suite (`generativemd.distributed`).

Exposes GenerativeMD's dual-backend (`MPI` + zero-dependency `TCP`) multi-node runtime:
  1. `DistributedContext`: Unified multi-node communicator (`init(backend="auto"|"mpi"|"tcp")`)
     supporting collectives (`allreduce_sum`, `allreduce_max`, `allgather`, `bcast`, `barrier`),
     direct peer-to-peer `sendrecv`, and hierarchical `split` / `split_2d` (`Replica x Spatial`).
  2. `DistributedSimulation`: Multi-node 3D Brick Spatial Domain Decomposition (`Px x Py x Pz`)
     with Plimpton 6-way forward ghost halo exchange, reverse remote-ghost MLIP force folding,
     3-axis dynamic atom migration, configurable multi-hop GNN `halo_layers`, and CUDA/OpenMP
     execution per rank.
  3. `run_distributed_remd`: Multi-node temperature-exchange Parallel-Tempering REMD requiring
     only `O(M)` scalar energy communication per exchange attempt (zero coordinate network traffic).
"""

from __future__ import annotations

import ctypes
import math
from ctypes import POINTER, c_char_p, c_double, c_int32, c_int64, c_void_p
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np

from .compiler import PotentialBundle
from .compiler import potential as make_potential
from .simulation import (
    NVE,
    Integrator,
    ProgressEvent,
    Simulation,
    StageResult,
    _bind_funcs,
    _build_c_potential_desc,
    _build_c_system_desc,
    _CPotentialDesc,
    _CStageDesc,
    _CStageResult,
    _CSystemDesc,
    _decode_err,
    _load_core_lib,
    _NativeEngineBase,
    _prepare_progress_binding,
    _ptr_f64,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from ..sampling.bias import BiasPotential
    from .parallel import RemdResult
    from .system import System

BOLTZMANN_EV_K = 8.617333262145179e-5


class _CCommDesc(ctypes.Structure):
    _fields_ = [
        ("backend", c_char_p),
        ("rank", c_int32),
        ("world_size", c_int32),
        ("local_rank", c_int32),
        ("master_addr", c_char_p),
        ("master_port", c_int32),
        ("timeout_sec", c_int32),
    ]


class _CDistDdDesc(ctypes.Structure):
    _fields_ = [
        ("backend", c_char_p),
        ("device_id", c_int32),
        ("num_threads", c_int32),
        ("grid", c_int32 * 3),
        ("halo_layers", c_int32),
    ]


_DIST_BOUND = False
_PF64 = POINTER(c_double)
_PI32 = POINTER(c_int32)
_PI64 = POINTER(c_int64)
_PV = POINTER(c_void_p)

_DIST_FUNC_SPECS: tuple[tuple[str | tuple[str, ...], list[Any], Any], ...] = (
    ("gmd_comm_has_mpi", [], c_int32),
    ("gmd_comm_create", [POINTER(_CCommDesc), _PV], c_int32),
    (("gmd_comm_destroy", "gmd_dist_dd_destroy"), [c_void_p], None),
    (
        ("gmd_comm_backend", "gmd_comm_last_error", "gmd_dist_dd_last_error"),
        [c_void_p],
        c_char_p,
    ),
    (
        ("gmd_comm_rank", "gmd_comm_size", "gmd_comm_local_rank", "gmd_comm_barrier"),
        [c_void_p],
        c_int32,
    ),
    ("gmd_comm_split", [c_void_p, c_int32, c_int32, _PV], c_int32),
    ("gmd_comm_bcast_f64", [c_void_p, _PF64, c_int64, c_int32], c_int32),
    (
        ("gmd_comm_allreduce_sum_f64", "gmd_comm_allreduce_max_f64"),
        [c_void_p, _PF64, _PF64, c_int64],
        c_int32,
    ),
    ("gmd_comm_allreduce_sum_i64", [c_void_p, _PI64, _PI64, c_int64], c_int32),
    ("gmd_comm_allgather_f64", [c_void_p, _PF64, c_int64, _PF64], c_int32),
    (
        "gmd_comm_sendrecv_f64",
        [c_void_p, _PF64, c_int64, c_int32, _PF64, c_int64, c_int32, c_int32],
        c_int32,
    ),
    (
        "gmd_dist_dd_create",
        [
            POINTER(_CSystemDesc),
            POINTER(_CPotentialDesc),
            c_void_p,
            POINTER(_CDistDdDesc),
            _PV,
        ],
        c_int32,
    ),
    (
        ("gmd_dist_dd_grid", "gmd_dist_dd_local_counts"),
        [c_void_p, _PI32, _PI32],
        c_int32,
    ),
    ("gmd_dist_dd_eval", [c_void_p, _PF64, _PF64, _PF64], c_int32),
    (
        "gmd_dist_dd_run_stage",
        [c_void_p, POINTER(_CStageDesc), POINTER(_CStageResult)],
        c_int32,
    ),
    (
        (
            "gmd_dist_dd_get_positions",
            "gmd_dist_dd_set_positions",
            "gmd_dist_dd_get_velocities",
            "gmd_dist_dd_set_velocities",
            "gmd_dist_dd_get_forces",
        ),
        [c_void_p, _PF64],
        c_int32,
    ),
    ("gmd_run_toml_file_dist", [c_char_p, c_void_p, c_int32], c_int32),
)


def _get_dist_lib() -> ctypes.CDLL:
    global _DIST_BOUND
    lib = _load_core_lib()
    if not _DIST_BOUND:
        _bind_funcs(lib, _DIST_FUNC_SPECS)
        _DIST_BOUND = True
    return lib


class DistributedContext:
    """Multi-node distributed communicator (`MPI`, zero-dependency `TCP`, or `loopback`)."""

    def __init__(self, _handle: c_void_p, _lib: ctypes.CDLL | None = None) -> None:
        self._lib = _lib if _lib is not None else _get_dist_lib()
        self._handle = _handle

    @classmethod
    def has_mpi(cls) -> bool:
        """Return `True` if `libgmd_core.so` was built with native `MPI` support (`GMD_HAS_MPI=1`)."""
        return bool(_get_dist_lib().gmd_comm_has_mpi() != 0)

    @classmethod
    def init(
        cls,
        backend: str = "auto",
        *,
        rank: int = -1,
        world_size: int = 0,
        local_rank: int = -1,
        master_addr: str | None = None,
        master_port: int = 0,
        timeout_sec: int = 60,
    ) -> DistributedContext:
        """Initialize a multi-node communicator via MPI (`mpirun`/`srun`) or zero-dep TCP sockets."""
        lib = _get_dist_lib()
        be_b = str(backend).encode("utf-8")
        addr_b = str(master_addr).encode("utf-8") if master_addr else None
        cd = _CCommDesc(
            backend=be_b,
            rank=int(rank),
            world_size=int(world_size),
            local_rank=int(local_rank),
            master_addr=addr_b,
            master_port=int(master_port),
            timeout_sec=int(timeout_sec),
        )
        handle = c_void_p(None)
        if (
            lib.gmd_comm_create(ctypes.byref(cd), ctypes.byref(handle)) != 0
            or not handle.value
        ):
            msg = _decode_err(lib.gmd_comm_last_error)
            raise RuntimeError(
                f"Failed to initialize DistributedContext({backend!r}): {msg}"
            )
        return cls(handle, lib)

    def close(self) -> None:
        if getattr(self, "_handle", None) is not None and self._handle.value:
            self._lib.gmd_comm_destroy(self._handle)
            self._handle = c_void_p(None)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _check_rc(self, rc: int) -> None:
        if rc != 0:
            msg = _decode_err(self._lib.gmd_comm_last_error, self._handle)
            raise RuntimeError(f"GenerativeMD distributed comm error: {msg}")

    @property
    def backend(self) -> str:
        raw = self._lib.gmd_comm_backend(self._handle)
        return raw.decode("utf-8", errors="replace") if raw else "none"

    @property
    def rank(self) -> int:
        return int(self._lib.gmd_comm_rank(self._handle))

    @property
    def size(self) -> int:
        return int(self._lib.gmd_comm_size(self._handle))

    @property
    def local_rank(self) -> int:
        return int(self._lib.gmd_comm_local_rank(self._handle))

    @property
    def is_root(self) -> bool:
        return self.rank == 0

    def barrier(self) -> None:
        self._check_rc(self._lib.gmd_comm_barrier(self._handle))

    def split(self, color: int, key: int = 0) -> DistributedContext:
        """Split communicator into disjoint sub-communicators grouped by `color` and ordered by `key`."""
        sub_h = c_void_p(None)
        self._check_rc(
            self._lib.gmd_comm_split(
                self._handle, int(color), int(key), ctypes.byref(sub_h)
            )
        )
        return DistributedContext(sub_h, self._lib)

    def split_2d(
        self, n_replicas: int
    ) -> tuple[DistributedContext, DistributedContext]:
        """Partition `size == n_replicas * spatial_procs` into `(replica_comm, spatial_comm)`.

        Enables 2D orthogonal supercomputer parallelism (e.g., 16-bead PIMD x 4-GPU 3D Brick DD,
        or 8-walker MetaD/REMD x 8-GPU 3D Brick DD across 64 GPUs).
        """
        n_rep = int(n_replicas)
        if n_rep <= 0 or (self.size % n_rep) != 0:
            raise ValueError(
                f"Communicator size {self.size} must be divisible by n_replicas={n_rep}"
            )
        spatial_procs = self.size // n_rep
        rep_id, sp_id = divmod(self.rank, spatial_procs)
        spatial_comm = self.split(color=rep_id, key=sp_id)
        replica_comm = self.split(color=sp_id, key=rep_id)
        return replica_comm, spatial_comm

    def bcast(self, data: np.ndarray, *, root: int = 0) -> np.ndarray:
        """Broadcast a float64 array from `root` to all ranks in the communicator."""
        arr = np.ascontiguousarray(data, dtype=np.float64).copy()
        self._check_rc(
            self._lib.gmd_comm_bcast_f64(
                self._handle, _ptr_f64(arr), int(arr.size), int(root)
            )
        )
        return arr

    def _allreduce_f64(self, fn: Any, data: np.ndarray | float) -> np.ndarray:
        raw = np.asarray(data, dtype=np.float64)
        src = np.ascontiguousarray(raw, dtype=np.float64)
        dst = np.empty_like(src)
        self._check_rc(fn(self._handle, _ptr_f64(src), _ptr_f64(dst), int(src.size)))
        return dst.reshape(raw.shape)

    def allreduce_sum(self, data: np.ndarray | float) -> np.ndarray:
        """Sum-reduce a `float64` or `int64` array (or scalar) across all ranks."""
        raw = np.asarray(data)
        if np.issubdtype(raw.dtype, np.integer):
            src = np.ascontiguousarray(raw, dtype=np.int64)
            dst = np.empty_like(src)
            self._check_rc(
                self._lib.gmd_comm_allreduce_sum_i64(
                    self._handle,
                    src.ctypes.data_as(_PI64),
                    dst.ctypes.data_as(_PI64),
                    int(src.size),
                )
            )
            return dst.reshape(raw.shape)
        return self._allreduce_f64(self._lib.gmd_comm_allreduce_sum_f64, raw)

    def allreduce_max(self, data: np.ndarray | float) -> np.ndarray:
        """Max-reduce a `float64` array (or scalar) across all ranks."""
        return self._allreduce_f64(self._lib.gmd_comm_allreduce_max_f64, data)

    def allgather(self, data: np.ndarray) -> np.ndarray:
        """Allgather equal-sized `float64` arrays across ranks into shape `(size, *data.shape)`."""
        src = np.ascontiguousarray(data, dtype=np.float64)
        dst = np.empty((self.size, *src.shape), dtype=np.float64)
        self._check_rc(
            self._lib.gmd_comm_allgather_f64(
                self._handle, _ptr_f64(src), int(src.size), _ptr_f64(dst)
            )
        )
        return dst

    def sendrecv(
        self,
        send_data: np.ndarray,
        dst_rank: int,
        recv_shape: Sequence[int] | int,
        src_rank: int,
        *,
        tag: int = 100,
    ) -> np.ndarray:
        """Deadlock-free bidirectional P2P `float64` exchange between `dst_rank` and `src_rank`."""
        tx = np.ascontiguousarray(send_data, dtype=np.float64)
        shape = (
            (int(recv_shape),)
            if isinstance(recv_shape, int)
            else tuple(int(s) for s in recv_shape)
        )
        rx = np.empty(shape, dtype=np.float64)
        self._check_rc(
            self._lib.gmd_comm_sendrecv_f64(
                self._handle,
                _ptr_f64(tx),
                int(tx.size),
                int(dst_rank),
                _ptr_f64(rx),
                int(rx.size),
                int(src_rank),
                int(tag),
            )
        )
        return rx


class DistributedSimulation(_NativeEngineBase):
    """Multi-node 3D Brick Spatial Domain-Decomposed MD engine (`gmd_dist_dd_*`)."""

    _c_prefix: ClassVar[str] = "gmd_dist_dd"
    _err_label: ClassVar[str] = "GenerativeMD DistributedSimulation"

    def __init__(
        self,
        system: System,
        potential: PotentialBundle | str | Path | None = None,
        integrator: Integrator | None = None,
        *,
        comm: DistributedContext | None = None,
        grid: tuple[int, int, int] | Sequence[int] | None = None,
        halo_layers: int = 1,
        device: str = "auto",
        device_id: int | None = None,
        threads: int = 0,
        skin: float | None = None,
        seed: int = 12345,
    ) -> None:
        self.bundle = make_potential(potential)
        self.bundle._validate_spatial_dd()
        if self.bundle.include_topology and system.topology is not None:
            system.topology._validate_spatial_dd(is_slab_dd=False)
        self._lib = _get_dist_lib()
        self._handle = c_void_p(None)
        self._owns_comm = comm is None
        self.comm = comm if comm is not None else DistributedContext.init("auto")
        self.system = system.copy()
        self.integrator = integrator if integrator is not None else NVE()
        self.seed = int(seed)
        self._has_initialized_vel = system.velocities is not None

        csys, _sys_keep = _build_c_system_desc(self.system)
        cpot, _pot_keep = _build_c_potential_desc(self.system, self.bundle, skin=skin)

        if grid is not None and len(grid) != 3:
            raise ValueError("`grid` must be a 3-tuple (Px, Py, Pz)")
        be_b = str(device).encode("utf-8")
        ddd = _CDistDdDesc(
            backend=be_b,
            device_id=int(device_id) if device_id is not None else -1,
            num_threads=int(threads),
            grid=(c_int32 * 3)(
                *(int(x) for x in grid) if grid is not None else (0, 0, 0)
            ),
            halo_layers=max(1, int(halo_layers)),
        )
        handle = c_void_p(None)
        rc = self._lib.gmd_dist_dd_create(
            ctypes.byref(csys),
            ctypes.byref(cpot),
            self.comm._handle,
            ctypes.byref(ddd),
            ctypes.byref(handle),
        )
        if rc != 0 or not handle.value:
            msg = _decode_err(self._lib.gmd_dist_dd_last_error)
            if self._owns_comm:
                self.comm.close()
            raise RuntimeError(f"Failed to create DistributedSimulation: {msg}")
        self._handle = handle

    def close(self) -> None:
        super().close()
        if (
            getattr(self, "_owns_comm", False)
            and getattr(self, "comm", None) is not None
        ):
            self.comm.close()
            self._owns_comm = False

    def _get_grid_pair(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        g, c = (c_int32 * 3)(), (c_int32 * 3)()
        self._check_rc(self._lib.gmd_dist_dd_grid(self._handle, g, c))
        return (int(g[0]), int(g[1]), int(g[2])), (int(c[0]), int(c[1]), int(c[2]))

    @property
    def grid(self) -> tuple[int, int, int]:
        return self._get_grid_pair()[0]

    @property
    def brick_coords(self) -> tuple[int, int, int]:
        return self._get_grid_pair()[1]

    @property
    def local_counts(self) -> tuple[int, int]:
        """Return `(nlocal_owned, nghost_halo)` on this rank."""
        nl, ng = c_int32(0), c_int32(0)
        self._check_rc(
            self._lib.gmd_dist_dd_local_counts(
                self._handle, ctypes.byref(nl), ctypes.byref(ng)
            )
        )
        return (int(nl.value), int(ng.value))

    def minimize(
        self,
        *,
        fmax: float = 0.05,
        steps: int = 500,
        max_step: float = 0.10,
        dt_fs: float = 1.0,
        thermo: int = 0,
        verbose: bool = False,
        stage_name: str | None = None,
        progress_every_steps: int | None = None,
        progress_callback: Callable[[ProgressEvent], Any] | None = None,
    ) -> StageResult:
        """Distributed global FIRE 2.0 energy minimization across 3D bricks."""
        min_name_b = (stage_name if stage_name is not None else "minimize").encode(
            "utf-8"
        )
        prog_every, prog_cb, prog_exc = _prepare_progress_binding(
            progress_every_steps, progress_callback, default_steps=int(steps)
        )
        sd = _CStageDesc(
            name=min_name_b,
            ensemble=b"minimize",
            steps=int(steps),
            warmup=0,
            dt_fs=float(dt_fs),
            fmax_ev_ang=float(fmax),
            max_step_ang=float(max_step),
            thermo_every=int(thermo),
            check_every=1,
            verbose=1 if verbose else 0,
            progress_every_steps=prog_every,
            progress_callback=prog_cb,
            progress_user_data=None,
        )
        res = self._run_c_stage(sd, [min_name_b, prog_cb], prog_exc)
        self._has_initialized_vel = False
        return res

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
        """Run `steps` multi-node 3D brick domain-decomposed MD steps."""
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
            include_min_defaults=True,
        )


def _gather_final_systems(
    system: System, comm: DistributedContext, xv_partial: np.ndarray
) -> list[System]:
    """Allreduce per-slot `(positions, velocities)` and materialize `System` copies."""
    xv_glob = comm.allreduce_sum(xv_partial)
    out: list[System] = []
    for slot in range(xv_glob.shape[0]):
        s_out = system.copy()
        s_out.positions = xv_glob[slot, 0]
        s_out.velocities = xv_glob[slot, 1]
        out.append(s_out)
    return out


def run_distributed_remd(
    system: System,
    potential: PotentialBundle | str | Path | None = None,
    temperatures_k: Sequence[float] | float = (300.0, 350.0, 400.0, 450.0),
    *,
    comm: DistributedContext,
    biases: Sequence[BiasPotential | None] | BiasPotential | None = None,
    exchange_mode: str = "auto",
    n_exchanges: int = 20,
    steps_per_exchange: int = 100,
    equil_steps: int = 200,
    dt_fs: float = 0.5,
    tau_fs: float = 50.0,
    ensemble: str = "nvt_langevin",
    device: str = "auto",
    device_id: int | None = None,
    threads_per_replica: int = 1,
    seed: int = 12345,
) -> RemdResult:
    """Multi-node Parallel-Tempering or Biased REMD (PT-REMD, REUS, PT-WTE, PTWTE-WTM, PT-OPES).

    When `biases=None`, uses pure `O(M)` scalar temperature-exchange with zero coordinate
    network traffic. When `biases` is provided, keeps each slot's bias resident on its owning
    rank and uses deadlock-free pairwise `sendrecv` cross-evaluation for the exact generalized
    Metropolis cross-bias acceptance criterion.
    """
    from .parallel import (
        RemdResult,
        _equil_remd_slot,
        _eval_bias_pot,
        _make_remd_integrator,
        _normalize_remd_inputs,
        _step_remd_slot,
        _swap_local_replicas,
        remd_metropolis_delta,
    )

    temps, bias_list, mode_resolved = _normalize_remd_inputs(
        temperatures_k, biases, exchange_mode
    )
    m_rep = int(temps.size)
    has_any_bias = any(b is not None for b in bias_list)
    total_prod = max(1, n_exchanges * steps_per_exchange)

    bundle = make_potential(potential)
    betas = 1.0 / (BOLTZMANN_EV_K * temps)
    rng = np.random.default_rng(
        seed
    )  # Identical deterministic Metropolis decisions across ranks

    R, rk = comm.size, comm.rank
    owned_walkers = [w for w in range(m_rep) if (w % R) == rk]
    dev_ord = int(device_id) if device_id is not None else comm.local_rank
    n_at = system.n_atoms

    # --- Biased Multi-Node REMD Path (REUS / PT-WTE / PTWTE-WTM / PT-MetaD / PT-OPES) ---
    if has_any_bias:
        local_sims: dict[int, Simulation] = {}
        local_sys: dict[int, System] = {}
        local_rngs: dict[int, np.random.Generator] = {}
        try:
            for slot in owned_walkers:
                t_s = float(temps[slot])
                local_sys[slot] = system.copy()
                local_rngs[slot] = np.random.default_rng(seed + 17 + slot * 104729)
                local_sims[slot] = Simulation(
                    local_sys[slot],
                    bundle,
                    integrator=_make_remd_integrator(ensemble, t_s, dt_fs, tau_fs),
                    seed=seed + slot * 104729,
                    device=device,
                    threads=threads_per_replica,
                    device_id=dev_ord,
                )
                _equil_remd_slot(
                    local_sims[slot],
                    local_sys[slot],
                    bias_list[slot],
                    equil_steps=equil_steps,
                    temp_k=t_s,
                    dt_fs=dt_fs,
                    tau_fs=tau_fs,
                    ensemble=ensemble,
                    rng=local_rngs[slot],
                    total_prod_steps=total_prod,
                )

            attempts = np.zeros(m_rep - 1, dtype=np.int64)
            accepts = np.zeros(m_rep - 1, dtype=np.int64)
            pe_traces = np.zeros((m_rep, n_exchanges), dtype=np.float64)
            vb_traces = np.zeros((m_rep, n_exchanges), dtype=np.float64)
            temp_acc = np.zeros(m_rep, dtype=np.float64)
            tmp_peer_sys = system.copy()

            for ex in range(n_exchanges):
                pe_loc = np.zeros(m_rep, dtype=np.float64)
                vb_loc = np.zeros(m_rep, dtype=np.float64)
                kt_loc = np.zeros(m_rep, dtype=np.float64)
                for slot in owned_walkers:
                    pe_loc[slot], vb_loc[slot], kt_loc[slot] = _step_remd_slot(
                        local_sims[slot],
                        local_sys[slot],
                        bias_list[slot],
                        steps_per_exchange=steps_per_exchange,
                        temp_k=float(temps[slot]),
                        dt_fs=dt_fs,
                        tau_fs=tau_fs,
                        ensemble=ensemble,
                        rng=local_rngs[slot],
                        step_offset=ex * steps_per_exchange,
                        total_prod_steps=total_prod,
                    )

                packed_g = comm.allreduce_sum(np.concatenate([pe_loc, vb_loc, kt_loc]))
                slot_pe, slot_vb, slot_kt = (
                    packed_g[:m_rep],
                    packed_g[m_rep : 2 * m_rep],
                    packed_g[2 * m_rep :],
                )
                pe_traces[:, ex] = slot_pe
                vb_traces[:, ex] = slot_vb
                temp_acc += slot_kt

                cur_step = (ex + 1) * steps_per_exchange
                parity = ex & 1
                delta_loc = np.zeros(m_rep - 1, dtype=np.float64)
                peer_pos_cache: dict[int, np.ndarray] = {}

                for i in range(parity, m_rep - 1, 2):
                    j = i + 1
                    attempts[i] += 1
                    oi, oj = i % R, j % R
                    ti, tj = float(temps[i]), float(temps[j])
                    ei, ej = float(slot_pe[i]), float(slot_pe[j])
                    if oi == oj:
                        if rk == oi:
                            delta_loc[i] = remd_metropolis_delta(
                                float(betas[i]),
                                float(betas[j]),
                                ei,
                                ej,
                                vi_on_i=_eval_bias_pot(
                                    bias_list[i], local_sys[i], ei, ti, cur_step
                                ),
                                vi_on_j=_eval_bias_pot(
                                    bias_list[i], local_sys[j], ej, ti, cur_step
                                ),
                                vj_on_i=_eval_bias_pot(
                                    bias_list[j], local_sys[i], ei, tj, cur_step
                                ),
                                vj_on_j=_eval_bias_pot(
                                    bias_list[j], local_sys[j], ej, tj, cur_step
                                ),
                            )
                    elif rk in (oi, oj):
                        my_slot, peer_slot, peer_rk = (
                            (i, j, oj) if rk == oi else (j, i, oi)
                        )
                        rx_pos = comm.sendrecv(
                            local_sys[my_slot].positions,
                            dst_rank=peer_rk,
                            recv_shape=(n_at, 3),
                            src_rank=peer_rk,
                            tag=200 + i,
                        )
                        peer_pos_cache[my_slot] = rx_pos
                        t_my = float(temps[my_slot])
                        v_self = _eval_bias_pot(
                            bias_list[my_slot],
                            local_sys[my_slot],
                            float(slot_pe[my_slot]),
                            t_my,
                            cur_step,
                        )
                        tmp_peer_sys.positions = rx_pos
                        v_peer = _eval_bias_pot(
                            bias_list[my_slot],
                            tmp_peer_sys,
                            float(slot_pe[peer_slot]),
                            t_my,
                            cur_step,
                        )
                        contrib = float(betas[my_slot]) * (v_peer - v_self)
                        if rk == oi:
                            contrib += (float(betas[i]) - float(betas[j])) * (ej - ei)
                        delta_loc[i] = contrib

                delta_glob = comm.allreduce_sum(delta_loc)
                for i in range(parity, m_rep - 1, 2):
                    j = i + 1
                    d_ij = float(delta_glob[i])
                    if d_ij <= 0.0 or rng.random() < math.exp(max(-d_ij, -700.0)):
                        accepts[i] += 1
                        oi, oj = i % R, j % R
                        if oi == oj:
                            if rk == oi:
                                _swap_local_replicas(
                                    local_sims[i],
                                    local_sims[j],
                                    local_sys[i],
                                    local_sys[j],
                                    float(temps[i]),
                                    float(temps[j]),
                                )
                        elif rk in (oi, oj):
                            my_slot, peer_slot, peer_rk = (
                                (i, j, oj) if rk == oi else (j, i, oi)
                            )
                            rx_vel = comm.sendrecv(
                                local_sims[my_slot].velocities,
                                dst_rank=peer_rk,
                                recv_shape=(n_at, 3),
                                src_rank=peer_rk,
                                tag=400 + i,
                            )
                            new_pos = peer_pos_cache[my_slot]
                            new_vel = rx_vel * math.sqrt(
                                temps[my_slot] / temps[peer_slot]
                            )
                            local_sims[my_slot].positions = new_pos
                            local_sims[my_slot].velocities = new_vel
                            local_sys[my_slot].positions = new_pos.copy()
                            local_sys[my_slot].velocities = new_vel.copy()

            xv_partial = np.zeros((m_rep, 2, n_at, 3), dtype=np.float64)
            for slot in owned_walkers:
                xv_partial[slot, 0] = local_sims[slot].positions
                xv_partial[slot, 1] = local_sims[slot].velocities

            return RemdResult(
                temperatures_k=temps,
                acceptance_rates=np.where(
                    attempts > 0, accepts / np.maximum(attempts, 1), 0.0
                ),
                potential_energy_traces=pe_traces,
                mean_potential_energies=np.mean(pe_traces, axis=1),
                mean_temperatures_k=temp_acc / max(1, n_exchanges),
                final_systems=_gather_final_systems(system, comm, xv_partial),
                bias_energy_traces=vb_traces,
                biases=tuple(bias_list),
                exchange_mode=mode_resolved,
            )
        finally:
            for sim in local_sims.values():
                sim.close()

    # --- Fast O(M) Scalar Unbiased Temperature-Exchange Path ---
    walker_to_tslot = np.arange(m_rep, dtype=np.int32)
    tslot_to_walker = np.arange(m_rep, dtype=np.int32)

    local_sims = {}
    try:
        for w in owned_walkers:
            t_w = float(temps[walker_to_tslot[w]])
            local_sims[w] = Simulation(
                system,
                bundle,
                integrator=_make_remd_integrator(ensemble, t_w, dt_fs, tau_fs),
                seed=seed + w * 104729,
                device=device,
                threads=threads_per_replica,
                device_id=dev_ord,
            )
            if equil_steps > 0:
                local_sims[w].run(equil_steps, init_temp=t_w)

        attempts = np.zeros(m_rep - 1, dtype=np.int64)
        accepts = np.zeros(m_rep - 1, dtype=np.int64)
        pe_traces = np.zeros((m_rep, n_exchanges), dtype=np.float64)
        temp_acc = np.zeros(m_rep, dtype=np.float64)

        for ex in range(n_exchanges):
            pe_partial = np.zeros(m_rep, dtype=np.float64)
            kt_partial = np.zeros(m_rep, dtype=np.float64)
            for w, sim in local_sims.items():
                sr = sim.run(
                    steps_per_exchange,
                    integrator=_make_remd_integrator(
                        ensemble, float(temps[int(walker_to_tslot[w])]), dt_fs, tau_fs
                    ),
                    thermo=steps_per_exchange,
                )
                pe_partial[w] = sr.final_pe_ev
                kt_partial[w] = sr.final_temp_k

            packed_glob = comm.allreduce_sum(np.concatenate([pe_partial, kt_partial]))
            walker_pe, walker_kt = packed_glob[:m_rep], packed_glob[m_rep:]
            for t_slot in range(m_rep):
                w_at_t = int(tslot_to_walker[t_slot])
                pe_traces[t_slot, ex] = walker_pe[w_at_t]
                temp_acc[t_slot] += walker_kt[w_at_t]

            old_walker_tslot = walker_to_tslot.copy()
            for i in range(ex & 1, m_rep - 1, 2):
                j = i + 1
                attempts[i] += 1
                wi, wj = int(tslot_to_walker[i]), int(tslot_to_walker[j])
                delta = remd_metropolis_delta(
                    float(betas[i]),
                    float(betas[j]),
                    float(walker_pe[wi]),
                    float(walker_pe[wj]),
                )
                if delta <= 0.0 or rng.random() < math.exp(max(-delta, -700.0)):
                    accepts[i] += 1
                    tslot_to_walker[i], tslot_to_walker[j] = wj, wi
                    walker_to_tslot[wi], walker_to_tslot[wj] = j, i

            for w, sim in local_sims.items():
                t_old = float(temps[old_walker_tslot[w]])
                t_new = float(temps[walker_to_tslot[w]])
                if t_new != t_old:
                    sim.velocities = sim.velocities * math.sqrt(t_new / t_old)

        xv_partial = np.zeros((m_rep, 2, n_at, 3), dtype=np.float64)
        for w, sim in local_sims.items():
            t_slot = int(walker_to_tslot[w])
            xv_partial[t_slot, 0] = sim.positions
            xv_partial[t_slot, 1] = sim.velocities

        return RemdResult(
            temperatures_k=temps,
            acceptance_rates=np.where(
                attempts > 0, accepts / np.maximum(attempts, 1), 0.0
            ),
            potential_energy_traces=pe_traces,
            mean_potential_energies=np.mean(pe_traces, axis=1),
            mean_temperatures_k=temp_acc / max(1, n_exchanges),
            final_systems=_gather_final_systems(system, comm, xv_partial),
            bias_energy_traces=None,
            biases=tuple(bias_list),
            exchange_mode=mode_resolved,
        )
    finally:
        for sim in local_sims.values():
            sim.close()
