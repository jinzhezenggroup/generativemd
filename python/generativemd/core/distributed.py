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
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from .compiler import PotentialBundle
from .compiler import potential as make_potential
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


def _get_dist_lib() -> ctypes.CDLL:
    global _DIST_BOUND
    lib = _load_core_lib()
    if not _DIST_BOUND:
        lib.gmd_comm_has_mpi.argtypes = []
        lib.gmd_comm_has_mpi.restype = c_int32

        lib.gmd_comm_create.argtypes = [POINTER(_CCommDesc), POINTER(c_void_p)]
        lib.gmd_comm_create.restype = c_int32

        lib.gmd_comm_destroy.argtypes = [c_void_p]
        lib.gmd_comm_destroy.restype = None

        lib.gmd_comm_backend.argtypes = [c_void_p]
        lib.gmd_comm_backend.restype = c_char_p

        lib.gmd_comm_rank.argtypes = [c_void_p]
        lib.gmd_comm_rank.restype = c_int32

        lib.gmd_comm_size.argtypes = [c_void_p]
        lib.gmd_comm_size.restype = c_int32

        lib.gmd_comm_local_rank.argtypes = [c_void_p]
        lib.gmd_comm_local_rank.restype = c_int32

        lib.gmd_comm_split.argtypes = [c_void_p, c_int32, c_int32, POINTER(c_void_p)]
        lib.gmd_comm_split.restype = c_int32

        lib.gmd_comm_barrier.argtypes = [c_void_p]
        lib.gmd_comm_barrier.restype = c_int32

        lib.gmd_comm_bcast_f64.argtypes = [
            c_void_p,
            POINTER(c_double),
            c_int64,
            c_int32,
        ]
        lib.gmd_comm_bcast_f64.restype = c_int32

        lib.gmd_comm_allreduce_sum_f64.argtypes = [
            c_void_p,
            POINTER(c_double),
            POINTER(c_double),
            c_int64,
        ]
        lib.gmd_comm_allreduce_sum_f64.restype = c_int32

        lib.gmd_comm_allreduce_sum_i64.argtypes = [
            c_void_p,
            POINTER(c_int64),
            POINTER(c_int64),
            c_int64,
        ]
        lib.gmd_comm_allreduce_sum_i64.restype = c_int32

        lib.gmd_comm_allreduce_max_f64.argtypes = [
            c_void_p,
            POINTER(c_double),
            POINTER(c_double),
            c_int64,
        ]
        lib.gmd_comm_allreduce_max_f64.restype = c_int32

        lib.gmd_comm_allgather_f64.argtypes = [
            c_void_p,
            POINTER(c_double),
            c_int64,
            POINTER(c_double),
        ]
        lib.gmd_comm_allgather_f64.restype = c_int32

        lib.gmd_comm_sendrecv_f64.argtypes = [
            c_void_p,
            POINTER(c_double),
            c_int64,
            c_int32,
            POINTER(c_double),
            c_int64,
            c_int32,
            c_int32,
        ]
        lib.gmd_comm_sendrecv_f64.restype = c_int32

        lib.gmd_comm_last_error.argtypes = [c_void_p]
        lib.gmd_comm_last_error.restype = c_char_p

        # Multi-Node 3D Brick Spatial DD ABI
        lib.gmd_dist_dd_create.argtypes = [
            POINTER(_CSystemDesc),
            POINTER(_CPotentialDesc),
            c_void_p,
            POINTER(_CDistDdDesc),
            POINTER(c_void_p),
        ]
        lib.gmd_dist_dd_create.restype = c_int32

        lib.gmd_dist_dd_destroy.argtypes = [c_void_p]
        lib.gmd_dist_dd_destroy.restype = None

        lib.gmd_dist_dd_grid.argtypes = [c_void_p, POINTER(c_int32), POINTER(c_int32)]
        lib.gmd_dist_dd_grid.restype = c_int32

        lib.gmd_dist_dd_local_counts.argtypes = [
            c_void_p,
            POINTER(c_int32),
            POINTER(c_int32),
        ]
        lib.gmd_dist_dd_local_counts.restype = c_int32

        lib.gmd_dist_dd_eval.argtypes = [
            c_void_p,
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
        ]
        lib.gmd_dist_dd_eval.restype = c_int32

        lib.gmd_dist_dd_run_stage.argtypes = [
            c_void_p,
            POINTER(_CStageDesc),
            POINTER(_CStageResult),
        ]
        lib.gmd_dist_dd_run_stage.restype = c_int32

        for fn_name in (
            "gmd_dist_dd_get_positions",
            "gmd_dist_dd_set_positions",
            "gmd_dist_dd_get_velocities",
            "gmd_dist_dd_set_velocities",
            "gmd_dist_dd_get_forces",
        ):
            fn = getattr(lib, fn_name)
            fn.argtypes = [c_void_p, POINTER(c_double)]
            fn.restype = c_int32

        lib.gmd_dist_dd_last_error.argtypes = [c_void_p]
        lib.gmd_dist_dd_last_error.restype = c_char_p

        lib.gmd_run_toml_file_dist.argtypes = [c_char_p, c_void_p, c_int32]
        lib.gmd_run_toml_file_dist.restype = c_int32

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
        cd = _CCommDesc()
        cd.backend = be_b
        cd.rank = int(rank)
        cd.world_size = int(world_size)
        cd.local_rank = int(local_rank)
        cd.master_addr = addr_b
        cd.master_port = int(master_port)
        cd.timeout_sec = int(timeout_sec)

        handle = c_void_p(None)
        rc = lib.gmd_comm_create(ctypes.byref(cd), ctypes.byref(handle))
        if rc != 0 or not handle.value:
            err = lib.gmd_comm_last_error(None)
            msg = err.decode("utf-8", errors="replace") if err else "unknown error"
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
            err = self._lib.gmd_comm_last_error(self._handle)
            msg = err.decode("utf-8", errors="replace") if err else "unknown error"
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
        rep_id = self.rank // spatial_procs
        sp_id = self.rank % spatial_procs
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

    def allreduce_sum(self, data: np.ndarray | float) -> np.ndarray:
        """Sum-reduce a `float64` or `int64` array (or scalar) across all ranks."""
        raw = np.asarray(data)
        orig_shape = raw.shape
        if np.issubdtype(raw.dtype, np.integer):
            src = np.ascontiguousarray(raw, dtype=np.int64)
            dst = np.empty_like(src)
            p_src = src.ctypes.data_as(POINTER(c_int64))
            p_dst = dst.ctypes.data_as(POINTER(c_int64))
            self._check_rc(
                self._lib.gmd_comm_allreduce_sum_i64(
                    self._handle, p_src, p_dst, int(src.size)
                )
            )
            return dst.reshape(orig_shape)
        src_f = np.ascontiguousarray(raw, dtype=np.float64)
        dst_f = np.empty_like(src_f)
        self._check_rc(
            self._lib.gmd_comm_allreduce_sum_f64(
                self._handle, _ptr_f64(src_f), _ptr_f64(dst_f), int(src_f.size)
            )
        )
        return dst_f.reshape(orig_shape)

    def allreduce_max(self, data: np.ndarray | float) -> np.ndarray:
        """Max-reduce a `float64` array (or scalar) across all ranks."""
        raw = np.asarray(data, dtype=np.float64)
        orig_shape = raw.shape
        src = np.ascontiguousarray(raw, dtype=np.float64)
        dst = np.empty_like(src)
        self._check_rc(
            self._lib.gmd_comm_allreduce_max_f64(
                self._handle, _ptr_f64(src), _ptr_f64(dst), int(src.size)
            )
        )
        return dst.reshape(orig_shape)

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


class DistributedSimulation:
    """Multi-node 3D Brick Spatial Domain-Decomposed MD engine (`gmd_dist_dd_*`)."""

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

        be_b = str(device).encode("utf-8")
        ddd = _CDistDdDesc()
        ddd.backend = be_b
        ddd.device_id = int(device_id) if device_id is not None else -1
        ddd.num_threads = int(threads)
        if grid is not None:
            if len(grid) != 3:
                raise ValueError("`grid` must be a 3-tuple (Px, Py, Pz)")
            for a in range(3):
                ddd.grid[a] = int(grid[a])
        else:
            for a in range(3):
                ddd.grid[a] = 0
        ddd.halo_layers = max(1, int(halo_layers))

        handle = c_void_p(None)
        rc = self._lib.gmd_dist_dd_create(
            ctypes.byref(csys),
            ctypes.byref(cpot),
            self.comm._handle,
            ctypes.byref(ddd),
            ctypes.byref(handle),
        )
        if rc != 0 or not handle.value:
            err = self._lib.gmd_dist_dd_last_error(None)
            msg = err.decode("utf-8", errors="replace") if err else "unknown error"
            if self._owns_comm:
                self.comm.close()
            raise RuntimeError(f"Failed to create DistributedSimulation: {msg}")
        self._handle = handle

    def close(self) -> None:
        if getattr(self, "_handle", None) is not None and self._handle.value:
            self._lib.gmd_dist_dd_destroy(self._handle)
            self._handle = c_void_p(None)
        if (
            getattr(self, "_owns_comm", False)
            and getattr(self, "comm", None) is not None
        ):
            self.comm.close()
            self._owns_comm = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _check_rc(self, rc: int) -> None:
        if rc != 0:
            err = self._lib.gmd_dist_dd_last_error(self._handle)
            msg = err.decode("utf-8", errors="replace") if err else "unknown error"
            raise RuntimeError(f"GenerativeMD DistributedSimulation error: {msg}")

    @property
    def n_atoms(self) -> int:
        return self.system.n_atoms

    @property
    def grid(self) -> tuple[int, int, int]:
        g = (c_int32 * 3)()
        c = (c_int32 * 3)()
        self._check_rc(self._lib.gmd_dist_dd_grid(self._handle, g, c))
        return (int(g[0]), int(g[1]), int(g[2]))

    @property
    def brick_coords(self) -> tuple[int, int, int]:
        g = (c_int32 * 3)()
        c = (c_int32 * 3)()
        self._check_rc(self._lib.gmd_dist_dd_grid(self._handle, g, c))
        return (int(c[0]), int(c[1]), int(c[2]))

    @property
    def local_counts(self) -> tuple[int, int]:
        """Return `(nlocal_owned, nghost_halo)` on this rank."""
        nl = c_int32(0)
        ng = c_int32(0)
        self._check_rc(
            self._lib.gmd_dist_dd_local_counts(
                self._handle, ctypes.byref(nl), ctypes.byref(ng)
            )
        )
        return (int(nl.value), int(ng.value))

    def eval(
        self, *, compute_virial: bool = True
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Evaluate distributed `(pe_ev, forces_N3, virial6_ev)` across all 3D bricks."""
        pe = c_double(0.0)
        forces = np.empty((self.n_atoms, 3), dtype=np.float64)
        vir = np.zeros(6, dtype=np.float64)
        rc = self._lib.gmd_dist_dd_eval(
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
        self._check_rc(self._lib.gmd_dist_dd_get_positions(self._handle, _ptr_f64(out)))
        return out

    @positions.setter
    def positions(self, xyz: np.ndarray) -> None:
        arr = np.ascontiguousarray(xyz, dtype=np.float64).reshape(self.n_atoms, 3)
        self._check_rc(self._lib.gmd_dist_dd_set_positions(self._handle, _ptr_f64(arr)))

    @property
    def velocities(self) -> np.ndarray:
        out = np.empty((self.n_atoms, 3), dtype=np.float64)
        self._check_rc(
            self._lib.gmd_dist_dd_get_velocities(self._handle, _ptr_f64(out))
        )
        return out

    @velocities.setter
    def velocities(self, vel: np.ndarray) -> None:
        arr = np.ascontiguousarray(vel, dtype=np.float64).reshape(self.n_atoms, 3)
        self._check_rc(
            self._lib.gmd_dist_dd_set_velocities(self._handle, _ptr_f64(arr))
        )
        self._has_initialized_vel = True

    @property
    def forces(self) -> np.ndarray:
        out = np.empty((self.n_atoms, 3), dtype=np.float64)
        self._check_rc(self._lib.gmd_dist_dd_get_forces(self._handle, _ptr_f64(out)))
        return out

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
        sd.verbose = 1 if verbose else 0
        prog_every, prog_cb, prog_exc = _prepare_progress_binding(
            progress_every_steps, progress_callback, default_steps=int(steps)
        )
        sd.progress_every_steps = prog_every
        sd.progress_callback = prog_cb
        sd.progress_user_data = None

        cr = _CStageResult()
        rc = self._lib.gmd_dist_dd_run_stage(
            self._handle, ctypes.byref(sd), ctypes.byref(cr)
        )
        if prog_exc:
            raise prog_exc[0]
        self._check_rc(rc)
        self._has_initialized_vel = False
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
        """Run `steps` multi-node 3D brick domain-decomposed MD steps."""
        integ = integrator if integrator is not None else self.integrator

        if init_temp is not None:
            init_t = float(init_temp)
        elif not self._has_initialized_vel and integ.ensemble not in (
            "nve",
            "minimize",
        ):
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
        # Surface tension in Python API is mN/m (1 mN/m = 100 bar*Angstrom).
        sd.surface_tension_bar_ang = (
            float(getattr(integ, "surface_tension", 0.0)) * 100.0
        )
        sd.fmax_ev_ang = float(getattr(integ, "fmax_ev_ang", 0.05))
        sd.max_step_ang = float(getattr(integ, "max_step_ang", 0.10))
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
        rc = self._lib.gmd_dist_dd_run_stage(
            self._handle, ctypes.byref(sd), ctypes.byref(cr)
        )
        if prog_exc:
            raise prog_exc[0]
        self._check_rc(rc)
        # Only commit Python wrapper state after the native stage succeeds so rejected calls
        # leave both native engine state and wrapper bookkeeping unchanged.
        self.integrator = integ
        self._has_initialized_vel = True
        self.seed = (self.seed + 1) & 0xFFFFFFFFFFFFFFFF
        return StageResult._from_c(cr)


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
    from ..sampling.bias import _propagate_biased_steps
    from .parallel import RemdResult, _normalize_remd_inputs, remd_metropolis_delta

    temps, bias_list, mode_resolved = _normalize_remd_inputs(
        temperatures_k,
        biases,
        exchange_mode,
    )
    m_rep = int(temps.size)
    has_any_bias = any(b is not None for b in bias_list)

    bundle = make_potential(potential)
    betas = 1.0 / (BOLTZMANN_EV_K * temps)
    rng = np.random.default_rng(
        seed
    )  # Identical deterministic Metropolis decisions across ranks!

    R = comm.size
    rk = comm.rank
    owned_walkers = [w for w in range(m_rep) if (w % R) == rk]
    dev_ord = int(device_id) if device_id is not None else comm.local_rank

    def _make_integ(t_val: float) -> Integrator:
        if "langevin" in ensemble.lower():
            return Langevin(temp=t_val, dt_fs=dt_fs, tau_fs=tau_fs)
        return CSVR(temp=t_val, dt_fs=dt_fs, tau_fs=tau_fs)

    # --- Biased Multi-Node REMD Path (REUS / PT-WTE / PTWTE-WTM / PT-MetaD / PT-OPES) ---
    if has_any_bias:
        n_at = system.n_atoms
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
                    integrator=_make_integ(t_s),
                    seed=seed + slot * 104729,
                    device=device,
                    threads=threads_per_replica,
                    device_id=dev_ord,
                )
                if equil_steps > 0:
                    slot_bias = bias_list[slot]
                    if slot_bias is None:
                        local_sims[slot].run(equil_steps, init_temp=t_s)
                        local_sys[slot].positions = local_sims[slot].positions
                        local_sys[slot].velocities = local_sims[slot].velocities
                    else:
                        _propagate_biased_steps(
                            local_sims[slot],
                            local_sys[slot],
                            slot_bias,
                            steps=0,
                            warmup_steps=equil_steps,
                            temp=t_s,
                            dt_fs=dt_fs,
                            tau_fs=tau_fs,
                            ensemble=ensemble,
                            rng=local_rngs[slot],
                            step_offset=0,
                            total_prod_steps=max(1, n_exchanges * steps_per_exchange),
                            record_samples=False,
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
                    slot_bias = bias_list[slot]
                    if slot_bias is None:
                        sr = local_sims[slot].run(
                            steps_per_exchange, thermo=steps_per_exchange
                        )
                        local_sys[slot].positions = local_sims[slot].positions
                        local_sys[slot].velocities = local_sims[slot].velocities
                        pe_loc[slot] = float(sr.final_pe_ev)
                        vb_loc[slot] = 0.0
                        kt_loc[slot] = float(sr.final_temp_k)
                    else:
                        pe_f, vb_f, kt_f, _ = _propagate_biased_steps(
                            local_sims[slot],
                            local_sys[slot],
                            slot_bias,
                            steps=steps_per_exchange,
                            warmup_steps=0,
                            temp=float(temps[slot]),
                            dt_fs=dt_fs,
                            tau_fs=tau_fs,
                            ensemble=ensemble,
                            rng=local_rngs[slot],
                            step_offset=ex * steps_per_exchange,
                            total_prod_steps=max(1, n_exchanges * steps_per_exchange),
                            record_samples=False,
                        )
                        pe_loc[slot] = pe_f
                        vb_loc[slot] = vb_f
                        kt_loc[slot] = kt_f

                packed_g = comm.allreduce_sum(np.concatenate([pe_loc, vb_loc, kt_loc]))
                slot_pe = packed_g[:m_rep]
                slot_vb = packed_g[m_rep : 2 * m_rep]
                slot_kt = packed_g[2 * m_rep :]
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
                    oi = i % R
                    oj = j % R
                    if oi == oj:
                        if rk == oi:
                            bi, bj = bias_list[i], bias_list[j]
                            vi_i = (
                                bi.potential(
                                    local_sys[i],
                                    potential_energy_ev=float(slot_pe[i]),
                                    temp_k=float(temps[i]),
                                    step=cur_step,
                                )
                                if bi is not None
                                else 0.0
                            )
                            vi_j = (
                                bi.potential(
                                    local_sys[j],
                                    potential_energy_ev=float(slot_pe[j]),
                                    temp_k=float(temps[i]),
                                    step=cur_step,
                                )
                                if bi is not None
                                else 0.0
                            )
                            vj_i = (
                                bj.potential(
                                    local_sys[i],
                                    potential_energy_ev=float(slot_pe[i]),
                                    temp_k=float(temps[j]),
                                    step=cur_step,
                                )
                                if bj is not None
                                else 0.0
                            )
                            vj_j = (
                                bj.potential(
                                    local_sys[j],
                                    potential_energy_ev=float(slot_pe[j]),
                                    temp_k=float(temps[j]),
                                    step=cur_step,
                                )
                                if bj is not None
                                else 0.0
                            )
                            delta_loc[i] = remd_metropolis_delta(
                                float(betas[i]),
                                float(betas[j]),
                                float(slot_pe[i]),
                                float(slot_pe[j]),
                                vi_on_i=vi_i,
                                vi_on_j=vi_j,
                                vj_on_i=vj_i,
                                vj_on_j=vj_j,
                            )
                    else:
                        if rk == oi:
                            rx_pos = comm.sendrecv(
                                local_sys[i].positions,
                                dst_rank=oj,
                                recv_shape=(n_at, 3),
                                src_rank=oj,
                                tag=200 + i,
                            )
                            peer_pos_cache[i] = rx_pos
                            bi = bias_list[i]
                            if bi is not None:
                                vi_i = bi.potential(
                                    local_sys[i],
                                    potential_energy_ev=float(slot_pe[i]),
                                    temp_k=float(temps[i]),
                                    step=cur_step,
                                )
                                tmp_peer_sys.positions = rx_pos
                                vi_j = bi.potential(
                                    tmp_peer_sys,
                                    potential_energy_ev=float(slot_pe[j]),
                                    temp_k=float(temps[i]),
                                    step=cur_step,
                                )
                            else:
                                vi_i = vi_j = 0.0
                            delta_loc[i] = (float(betas[i]) - float(betas[j])) * (
                                float(slot_pe[j]) - float(slot_pe[i])
                            ) + float(betas[i]) * (vi_j - vi_i)
                        elif rk == oj:
                            rx_pos = comm.sendrecv(
                                local_sys[j].positions,
                                dst_rank=oi,
                                recv_shape=(n_at, 3),
                                src_rank=oi,
                                tag=200 + i,
                            )
                            peer_pos_cache[j] = rx_pos
                            bj = bias_list[j]
                            if bj is not None:
                                vj_j = bj.potential(
                                    local_sys[j],
                                    potential_energy_ev=float(slot_pe[j]),
                                    temp_k=float(temps[j]),
                                    step=cur_step,
                                )
                                tmp_peer_sys.positions = rx_pos
                                vj_i = bj.potential(
                                    tmp_peer_sys,
                                    potential_energy_ev=float(slot_pe[i]),
                                    temp_k=float(temps[j]),
                                    step=cur_step,
                                )
                            else:
                                vj_i = vj_j = 0.0
                            delta_loc[i] = float(betas[j]) * (vj_i - vj_j)

                delta_glob = comm.allreduce_sum(delta_loc)
                for i in range(parity, m_rep - 1, 2):
                    j = i + 1
                    d_ij = float(delta_glob[i])
                    if d_ij <= 0.0 or rng.random() < math.exp(max(-d_ij, -700.0)):
                        accepts[i] += 1
                        oi = i % R
                        oj = j % R
                        scale_i = math.sqrt(temps[i] / temps[j])
                        scale_j = math.sqrt(temps[j] / temps[i])
                        if oi == oj:
                            if rk == oi:
                                xi, xj = (
                                    local_sims[i].positions,
                                    local_sims[j].positions,
                                )
                                vi, vj = (
                                    local_sims[i].velocities,
                                    local_sims[j].velocities,
                                )
                                local_sims[i].positions = xj
                                local_sims[j].positions = xi
                                local_sims[i].velocities = vj * scale_i
                                local_sims[j].velocities = vi * scale_j
                                local_sys[i].positions = xj.copy()
                                local_sys[j].positions = xi.copy()
                                local_sys[i].velocities = (vj * scale_i).copy()
                                local_sys[j].velocities = (vi * scale_j).copy()
                        else:
                            if rk == oi:
                                rx_vel = comm.sendrecv(
                                    local_sims[i].velocities,
                                    dst_rank=oj,
                                    recv_shape=(n_at, 3),
                                    src_rank=oj,
                                    tag=400 + i,
                                )
                                new_pos = peer_pos_cache[i]
                                new_vel = rx_vel * scale_i
                                local_sims[i].positions = new_pos
                                local_sims[i].velocities = new_vel
                                local_sys[i].positions = new_pos.copy()
                                local_sys[i].velocities = new_vel.copy()
                            elif rk == oj:
                                rx_vel = comm.sendrecv(
                                    local_sims[j].velocities,
                                    dst_rank=oi,
                                    recv_shape=(n_at, 3),
                                    src_rank=oi,
                                    tag=400 + i,
                                )
                                new_pos = peer_pos_cache[j]
                                new_vel = rx_vel * scale_j
                                local_sims[j].positions = new_pos
                                local_sims[j].velocities = new_vel
                                local_sys[j].positions = new_pos.copy()
                                local_sys[j].velocities = new_vel.copy()

            xv_partial = np.zeros((m_rep, 2, n_at, 3), dtype=np.float64)
            for slot in owned_walkers:
                xv_partial[slot, 0] = local_sims[slot].positions
                xv_partial[slot, 1] = local_sims[slot].velocities
            xv_glob = comm.allreduce_sum(xv_partial)

            final_sys: list[System] = []
            for slot in range(m_rep):
                s_out = system.copy()
                s_out.positions = xv_glob[slot, 0]
                s_out.velocities = xv_glob[slot, 1]
                final_sys.append(s_out)

            acc_rates = np.where(attempts > 0, accepts / np.maximum(attempts, 1), 0.0)
            return RemdResult(
                temperatures_k=temps,
                acceptance_rates=acc_rates,
                potential_energy_traces=pe_traces,
                mean_potential_energies=np.mean(pe_traces, axis=1),
                mean_temperatures_k=temp_acc / max(1, n_exchanges),
                final_systems=final_sys,
                bias_energy_traces=vb_traces,
                biases=tuple(bias_list),
                exchange_mode=mode_resolved,
            )
        finally:
            for sim in local_sims.values():
                sim.close()

    # --- Fast O(M) Scalar Unbiased Temperature-Exchange Path ---
    # Map: walker_id w -> current temperature slot t_idx (initially identity: w -> w)
    walker_to_tslot = np.arange(m_rep, dtype=np.int32)
    tslot_to_walker = np.arange(m_rep, dtype=np.int32)

    local_sims = {}
    try:
        for w in owned_walkers:
            t_w = float(temps[walker_to_tslot[w]])
            local_sims[w] = Simulation(
                system,
                bundle,
                integrator=_make_integ(t_w),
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
            # 1. Propagate owned walkers locally on each node
            pe_partial = np.zeros(m_rep, dtype=np.float64)
            kt_partial = np.zeros(m_rep, dtype=np.float64)
            for w, sim in local_sims.items():
                t_slot = int(walker_to_tslot[w])
                sr = sim.run(
                    steps_per_exchange,
                    integrator=_make_integ(float(temps[t_slot])),
                    thermo=steps_per_exchange,
                )
                pe_partial[w] = sr.final_pe_ev
                kt_partial[w] = sr.final_temp_k

            # 2. Single O(M) scalar Allreduce exchanges energies across all nodes!
            packed_loc = np.concatenate([pe_partial, kt_partial])
            packed_glob = comm.allreduce_sum(packed_loc)
            walker_pe = packed_glob[:m_rep]
            walker_kt = packed_glob[m_rep:]

            for t_slot in range(m_rep):
                w_at_t = int(tslot_to_walker[t_slot])
                pe_traces[t_slot, ex] = walker_pe[w_at_t]
                temp_acc[t_slot] += walker_kt[w_at_t]

            # 3. Deterministic even/odd neighbor temperature swaps + local momentum rescaling
            parity = ex & 1
            old_walker_tslot = walker_to_tslot.copy()
            for i in range(parity, m_rep - 1, 2):
                j = i + 1
                attempts[i] += 1
                wi = int(tslot_to_walker[i])
                wj = int(tslot_to_walker[j])
                delta = remd_metropolis_delta(
                    float(betas[i]),
                    float(betas[j]),
                    float(walker_pe[wi]),
                    float(walker_pe[wj]),
                )
                if delta <= 0.0 or rng.random() < math.exp(max(-delta, -700.0)):
                    accepts[i] += 1
                    tslot_to_walker[i], tslot_to_walker[j] = wj, wi
                    walker_to_tslot[wi] = j
                    walker_to_tslot[wj] = i

            for w, sim in local_sims.items():
                t_old = float(temps[old_walker_tslot[w]])
                t_new = float(temps[walker_to_tslot[w]])
                if t_new != t_old:
                    sim.velocities = sim.velocities * math.sqrt(t_new / t_old)

        # Gather final atomic coordinates & velocities sorted by temperature slot 0..M-1
        n_at = system.n_atoms
        xv_partial = np.zeros((m_rep, 2, n_at, 3), dtype=np.float64)
        for w, sim in local_sims.items():
            t_slot = int(walker_to_tslot[w])
            xv_partial[t_slot, 0] = sim.positions
            xv_partial[t_slot, 1] = sim.velocities
        xv_glob = comm.allreduce_sum(xv_partial)

        final_sys = []
        for t_slot in range(m_rep):
            s_out = system.copy()
            s_out.positions = xv_glob[t_slot, 0]
            s_out.velocities = xv_glob[t_slot, 1]
            final_sys.append(s_out)

        acc_rates = np.where(attempts > 0, accepts / np.maximum(attempts, 1), 0.0)
        return RemdResult(
            temperatures_k=temps,
            acceptance_rates=acc_rates,
            potential_energy_traces=pe_traces,
            mean_potential_energies=np.mean(pe_traces, axis=1),
            mean_temperatures_k=temp_acc / max(1, n_exchanges),
            final_systems=final_sys,
            bias_energy_traces=None,
            biases=tuple(bias_list),
            exchange_mode=mode_resolved,
        )
    finally:
        for sim in local_sims.values():
            sim.close()
