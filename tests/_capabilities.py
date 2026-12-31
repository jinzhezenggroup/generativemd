"""Shared runtime capability probes for capability-based pytest collection.

Centralizes hardware (CUDA GPU, nvcc, MPI), native library (`libgmd_core.so`),
compiler (`generative_compiler`), and optional-framework checks so every test
module reports accurate skip reasons instead of relying on filename allowlists
or `-k "not gpu"` substring filtering.
"""

from __future__ import annotations

import functools
import importlib.util
import os
import shutil

import numpy as np


@functools.lru_cache(maxsize=1)
def has_core_lib() -> bool:
    """Return True when the native ``libgmd_core`` shared library is built and discoverable."""
    from generativemd.core.simulation import _find_core_lib

    return _find_core_lib() is not None


@functools.lru_cache(maxsize=1)
def has_cuda_gpu() -> bool:
    """Return True only when ``libgmd_core`` has CUDA support AND a usable GPU is visible."""
    from generativemd.core.simulation import _core_has_cuda

    if not _core_has_cuda():
        return False
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() in ("", "-1", "NoDevFiles"):
        return False
    try:
        import generativemd as gmd

        probe_topo = gmd.Topology(
            charges=np.zeros(1, dtype=np.float64),
            sigma=np.array([3.4], dtype=np.float64),
            epsilon=np.array([0.01], dtype=np.float64),
            enable_nonbonded=True,
            nb_rcut_ang=2.5,
        )
        probe = gmd.System(
            symbols=["Ar"],
            positions=np.array([[1.0, 1.0, 1.0]], dtype=np.float64),
            box=(10.0, 10.0, 10.0),
            topology=probe_topo,
        )
        with gmd.Simulation(probe, "topology", device="cuda"):
            return True
    except (OSError, RuntimeError):
        return False


@functools.lru_cache(maxsize=1)
def has_generative_compiler() -> bool:
    """Return True when ``generative_compiler`` (or legacy ``generativeqc``) is importable."""
    return (
        importlib.util.find_spec("generative_compiler") is not None
        or importlib.util.find_spec("generativeqc") is not None
    )


@functools.lru_cache(maxsize=1)
def has_cuda_compiler() -> bool:
    """Return True when ``nvcc`` is on PATH."""
    return shutil.which("nvcc") is not None


@functools.lru_cache(maxsize=1)
def has_cuda_gpu_and_compiler() -> bool:
    """Return True when a usable CUDA GPU, ``nvcc``, and ``generative_compiler`` are all present."""
    return has_cuda_gpu() and has_cuda_compiler() and has_generative_compiler()


@functools.lru_cache(maxsize=1)
def has_mpirun() -> bool:
    """Return True when ``libgmd_core`` was built with MPI and ``mpirun`` is on PATH."""
    if not has_core_lib() or shutil.which("mpirun") is None:
        return False
    import generativemd as gmd

    return bool(gmd.DistributedContext.has_mpi())
