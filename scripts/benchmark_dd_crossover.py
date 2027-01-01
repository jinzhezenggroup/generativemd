#!/usr/bin/env python3
"""Reproducible crossover benchmark for single-GPU, same-GPU slab DD, and multi-GPU/multi-rank DD.

Measures and separates:
  1. Compilation / artifact load & engine startup latency
  2. Warm non-rebuild step latency (zero per-step host sync: ``thermo=0, virial=False``)
  3. Rebuild + migration overhead per rebuild
  4. Steady-state wall time with natural rebuild frequency across repeated runs (reporting
     median, IQR, min/max, and slowest-rank latency for multi-rank runs)

Verifies single-point energy/force/virial parity against the direct engine and short-run NVE
conservation for every mode, saves machine-readable JSON with full commit/hardware/interconnect
metadata, and generates Markdown tables with per-size latency deltas, strong scaling, and the
first measured crossover (or explicitly reports when no crossover was observed).

Examples
--------
Run SW control + custom MLIP artifact on CUDA:

    python scripts/benchmark_dd_crossover.py \
        --workloads sw,mlip --mlip-model path/to/model.so \
        --sizes 64,512,4096,16384 --repeats 3 --steps 500 \
        --output bench_dd.json --markdown bench_dd.md

Regenerate Markdown summary purely from saved raw JSON:

    python scripts/benchmark_dd_crossover.py --from-json bench_dd.json --markdown bench_dd.md

Fast CPU-only smoke run (no GPU required):

    python scripts/benchmark_dd_crossover.py \
        --workloads topology --device cpu --modes direct,brick1,brick2 \
        --sizes 24,48 --steps 20 --warmup 5 --repeats 2 \
        --output bench_cpu.json --markdown bench_cpu.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import socket
import statistics
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import generativemd as gmd
import numpy as np

ALL_MODES = ("direct", "slab1", "slab2_same", "slab2_phys", "brick1", "brick2")


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_cmd_safe(cmd: list[str], timeout: int = 5) -> str | None:
    try:
        return subprocess.check_output(
            cmd, text=True, stderr=subprocess.DEVNULL, timeout=timeout
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _collect_environment_metadata(repo_root: Path) -> dict[str, Any]:
    """Capture git revision, software versions, GPU list, topology/P2P, and MPI transport."""
    git_sha = _run_cmd_safe(["git", "-C", str(repo_root), "rev-parse", "HEAD"])
    git_dirty = bool(
        _run_cmd_safe(["git", "-C", str(repo_root), "status", "--porcelain"])
    )
    gpu_list_raw = _run_cmd_safe(["nvidia-smi", "-L"])
    gpu_list = gpu_list_raw.splitlines() if gpu_list_raw else []
    gpu_topo = _run_cmd_safe(["nvidia-smi", "topo", "-m"])

    try:
        import generative_compiler

        gc_version = str(getattr(generative_compiler, "__version__", "unknown"))
    except ImportError:
        gc_version = None

    from generativemd.core.simulation import _core_has_cuda, _find_core_lib

    core_lib = _find_core_lib()
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "generativemd_version": getattr(gmd, "__version__", "unknown"),
        "generative_compiler_version": gc_version,
        "git_commit": git_sha,
        "git_dirty": git_dirty,
        "core_lib_path": str(core_lib) if core_lib else None,
        "core_has_cuda": _core_has_cuda(),
        "has_mpi": bool(gmd.DistributedContext.has_mpi()) if core_lib else False,
        "gpus": gpu_list,
        "gpu_count_reported": len(gpu_list),
        "gpu_interconnect_topo": gpu_topo,
    }


def _make_diamond_si(
    n_atoms_target: int, seed: int = 42, *, rattle: float = 0.04
) -> gmd.System:
    """Build a cubic diamond-Si supercell closest to ``n_atoms_target`` (8 * n^3 atoms)."""
    a = 5.43095
    n_side = max(2, round((max(8, n_atoms_target) / 8.0) ** (1.0 / 3.0)))
    basis = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
            [0.25, 0.25, 0.25],
            [0.25, 0.75, 0.75],
            [0.75, 0.25, 0.75],
            [0.75, 0.75, 0.25],
        ],
        dtype=np.float64,
    )
    pts = [
        (np.array([ix, iy, iz], dtype=np.float64) + b) * a
        for ix in range(n_side)
        for iy in range(n_side)
        for iz in range(n_side)
        for b in basis
    ]
    pos = np.asarray(pts, dtype=np.float64)
    rng = np.random.default_rng(seed)
    pos += rng.normal(0.0, rattle, size=pos.shape)
    box_l = n_side * a
    return gmd.System(
        symbols=["Si"] * len(pos), positions=pos, box=(box_l, box_l, box_l)
    )


def _make_bonded_fluid(n_atoms_target: int, seed: int = 42) -> gmd.System:
    """Build an orthorhombic periodic bonded dimer fluid for CPU-capable DD benchmarking."""
    n_dimers = max(4, n_atoms_target // 2)
    n_side = max(2, int(np.ceil(n_dimers ** (1.0 / 3.0))))
    spacing = 4.2
    box_l = n_side * spacing
    rng = np.random.default_rng(seed)
    positions: list[list[float]] = []
    bonds: list[list[int]] = []
    bparams: list[list[float]] = []
    excl: list[list[int]] = []
    for idx in range(n_dimers):
        ix = idx % n_side
        iy = (idx // n_side) % n_side
        iz = idx // (n_side * n_side)
        c = np.array([(ix + 0.5) * spacing, (iy + 0.5) * spacing, (iz + 0.5) * spacing])
        c += rng.uniform(-0.1, 0.1, size=3)
        base = len(positions)
        positions.append(c.tolist())
        positions.append((c + np.array([1.25, 0.05, 0.0])).tolist())
        bonds.append([base, base + 1])
        bparams.append([12.0, 1.20])
        excl.append([base, base + 1])
    n_at = len(positions)
    topo = gmd.Topology(
        bond_atoms=np.asarray(bonds, dtype=np.int32),
        bond_params=np.asarray(bparams, dtype=np.float64),
        excl_pairs=np.asarray(excl, dtype=np.int32),
        enable_nonbonded=True,
        nb_rcut_ang=4.0,
        charges=np.zeros(n_at, dtype=np.float64),
        sigma=np.full(n_at, 3.0, dtype=np.float64),
        epsilon=np.full(n_at, 0.005, dtype=np.float64),
    )
    return gmd.System(
        symbols=["Ar"] * n_at,
        positions=np.asarray(positions, dtype=np.float64),
        box=(box_l, box_l, box_l),
        topology=topo,
    )


def _prepare_workload_artifact(
    workload: str,
    *,
    precision: str,
    cache_dir: Path,
    mlip_model: str | None,
) -> tuple[gmd.PotentialBundle | str, dict[str, Any]]:
    """Compile or load the shared potential artifact once and record its SHA-256 metadata."""
    t0 = time.perf_counter()
    if workload == "topology":
        return "topology", {
            "workload": "topology",
            "artifact_path": None,
            "artifact_sha256": None,
            "compile_s": time.perf_counter() - t0,
        }
    if workload == "sw":
        bundle = gmd.potential(
            "si", frontend="sw", precision=precision, cache_dir=cache_dir
        )
    elif workload == "mlip":
        if not mlip_model:
            raise ValueError(
                "--mlip-model must be provided when benchmarking workload 'mlip'"
            )
        bundle = gmd.potential(mlip_model, precision=precision, cache_dir=cache_dir)
    else:
        raise ValueError(
            f"Unknown workload {workload!r}; expected 'sw', 'mlip', or 'topology'"
        )

    compile_s = time.perf_counter() - t0
    so_path = bundle.so_path
    return bundle, {
        "workload": workload,
        "artifact_path": str(so_path) if so_path is not None else None,
        "artifact_sha256": _sha256_file(so_path) if so_path is not None else None,
        "precision": precision,
        "compile_s": compile_s,
    }


def _make_integrator(thermostat: str, dt_fs: float, temp_k: float) -> gmd.Integrator:
    if thermostat == "nve":
        return gmd.NVE(dt_fs=dt_fs)
    if thermostat == "csvr":
        return gmd.CSVR(temp=temp_k, dt_fs=dt_fs, tau_fs=100.0)
    if thermostat == "langevin":
        return gmd.Langevin(temp=temp_k, dt_fs=dt_fs, tau_fs=100.0)
    raise ValueError(f"Unknown thermostat {thermostat!r}")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _brick2_worker(
    rank: int,
    port: int,
    system: gmd.System,
    potential_arg: Any,
    device: str,
    device_id: int,
    steps: int,
    warmup: int,
    dt_fs: float,
    skin: float,
    thermostat: str,
    temp_k: float,
    seed: int,
    nve_check_steps: int,
    out_q: mp.Queue,
) -> None:
    t_init0 = time.perf_counter()
    with (
        gmd.DistributedContext.init(
            "tcp",
            rank=rank,
            world_size=2,
            local_rank=rank,
            master_addr="127.0.0.1",
            master_port=port,
        ) as ctx,
        gmd.DistributedSimulation(
            system,
            potential_arg,
            comm=ctx,
            grid=(2, 1, 1),
            device=device,
            device_id=device_id,
            threads=1,
            skin=skin,
            seed=seed,
        ) as dd,
    ):
        startup_s = time.perf_counter() - t_init0
        pe, forces, vir = dd.eval(compute_virial=True)

        integ = _make_integrator(thermostat, dt_fs, temp_k)
        # Warm non-rebuild window (tiny dt / large skin avoids rebuilds while avoiding per-step host sync).
        r_nonreb = dd.run(
            steps,
            warmup=warmup,
            integrator=gmd.NVE(dt_fs=0.0),
            init_temp=temp_k,
            thermo=0,
            virial=False,
            seed=seed,
        )
        # Steady-state window with natural rebuild frequency.
        r_steady = dd.run(
            steps,
            warmup=warmup,
            integrator=integ,
            init_temp=temp_k,
            thermo=0,
            virial=False,
            seed=seed + 1,
        )
        # Short-run NVE conservation check.
        r_nve = dd.run(
            nve_check_steps,
            integrator=gmd.NVE(dt_fs=dt_fs),
            init_temp=temp_k,
            thermo=max(1, nve_check_steps // 5),
            virial=False,
            seed=seed + 2,
        )
        # Forced rebuild + migration overhead measurement using skin=0.0.
        with gmd.DistributedSimulation(
            system,
            potential_arg,
            comm=ctx,
            grid=(2, 1, 1),
            device=device,
            device_id=device_id,
            threads=1,
            skin=0.0,
            seed=seed,
        ) as dd_reb:
            reb_steps = max(4, min(20, steps))
            r_reb = dd_reb.run(
                reb_steps,
                warmup=2,
                integrator=integ,
                init_temp=temp_k,
                thermo=0,
                check_every=1,
                virial=False,
                seed=seed + 3,
            )

        out_q.put(
            {
                "rank": rank,
                "startup_s": startup_s,
                "pe": float(pe),
                "forces": forces if rank == 0 else None,
                "vir": vir if rank == 0 else None,
                "non_rebuild_ms_per_step": float(r_nonreb.ms_per_step),
                "non_rebuild_rebuilds": int(r_nonreb.rebuilds),
                "steady_ms_per_step": float(r_steady.ms_per_step),
                "steady_rebuilds": int(r_steady.rebuilds),
                "rebuild_total_ms": float(r_reb.wall_seconds * 1000.0),
                "rebuild_count": int(r_reb.rebuilds),
                "rebuild_steps": int(reb_steps),
                "nve_drift_mev_per_atom": float(r_nve.nve_drift_mev_per_atom),
            }
        )


def _summarize_repeats(values: list[float]) -> dict[str, Any]:
    arr = sorted(float(v) for v in values)
    med = float(statistics.median(arr))
    q1 = float(np.percentile(arr, 25))
    q3 = float(np.percentile(arr, 75))
    return {
        "median": med,
        "iqr": q3 - q1,
        "min": arr[0],
        "max": arr[-1],
        "samples": arr,
    }


def _benchmark_single_mode(
    mode: str,
    system: gmd.System,
    potential_arg: Any,
    *,
    device: str,
    gpu_count: int,
    steps: int,
    warmup: int,
    repeats: int,
    dt_fs: float,
    skin: float,
    thermostat: str,
    temp_k: float,
    seed: int,
    ref_eval: tuple[float, np.ndarray, np.ndarray] | None,
) -> dict[str, Any]:
    """Run all timing phases and parity checks for one execution mode."""
    if mode in ("slab1", "slab2_same", "slab2_phys") and device != "cuda":
        return {
            "mode": mode,
            "skipped_reason": f"Slab DD requires CUDA (requested device={device})",
        }
    if mode == "slab2_phys" and gpu_count < 2:
        return {
            "mode": mode,
            "skipped_reason": f"Physical 2-GPU slab DD requires >=2 GPUs (visible={gpu_count})",
        }

    device_mapping: Any
    transport = "in-process"
    if mode == "direct":
        device_mapping = [0] if device == "cuda" else ["cpu"]
    elif mode == "slab1":
        device_mapping = [0]
    elif mode == "slab2_same":
        device_mapping = [0, 0]
    elif mode == "slab2_phys":
        device_mapping = [0, 1]
    elif mode == "brick1":
        device_mapping = [0] if device == "cuda" else ["cpu"]
        transport = "loopback"
    elif mode == "brick2":
        device_mapping = (
            [0, 1]
            if (device == "cuda" and gpu_count >= 2)
            else ([0, 0] if device == "cuda" else ["cpu", "cpu"])
        )
        transport = "tcp"
    else:
        raise ValueError(f"Unsupported mode {mode!r}")

    startup_samples: list[float] = []
    non_rebuild_samples: list[float] = []
    steady_samples: list[float] = []
    rebuild_overhead_samples: list[float] = []
    steady_rebuilds_list: list[int] = []
    nve_drifts: list[float] = []
    parity: dict[str, float] | None = None
    first_eval: tuple[float, np.ndarray, np.ndarray] | None = None
    nve_check_steps = max(10, min(50, steps))

    for rep in range(repeats):
        rep_seed = seed + rep * 100
        if mode == "brick2":
            port = _find_free_port()
            mp_ctx = mp.get_context("spawn")
            q = mp_ctx.Queue()
            pot_serial = (
                str(potential_arg.so_path)
                if isinstance(potential_arg, gmd.PotentialBundle)
                else potential_arg
            )
            dev_ids = [0, 1] if (device == "cuda" and gpu_count >= 2) else [0, 0]
            procs = [
                mp_ctx.Process(
                    target=_brick2_worker,
                    args=(
                        r,
                        port,
                        system,
                        pot_serial,
                        device,
                        dev_ids[r],
                        steps,
                        warmup,
                        dt_fs,
                        skin,
                        thermostat,
                        temp_k,
                        rep_seed,
                        nve_check_steps,
                        q,
                    ),
                )
                for r in range(2)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=180)
                if p.exitcode != 0:
                    raise RuntimeError(f"brick2 worker exited with code {p.exitcode}")
            rank_res = [q.get(timeout=10) for _ in range(2)]
            # Always report the slowest rank wall time per step across ranks.
            startup_samples.append(max(r["startup_s"] for r in rank_res))
            non_reb_ms = max(r["non_rebuild_ms_per_step"] for r in rank_res)
            steady_ms = max(r["steady_ms_per_step"] for r in rank_res)
            reb_total_ms = max(r["rebuild_total_ms"] for r in rank_res)
            reb_cnt = max(1, max(r["rebuild_count"] for r in rank_res))
            reb_steps = rank_res[0]["rebuild_steps"]
            non_rebuild_samples.append(non_reb_ms)
            steady_samples.append(steady_ms)
            steady_rebuilds_list.append(max(r["steady_rebuilds"] for r in rank_res))
            rebuild_overhead_samples.append(
                max(0.0, (reb_total_ms - non_reb_ms * reb_steps) / reb_cnt)
            )
            nve_drifts.append(max(r["nve_drift_mev_per_atom"] for r in rank_res))
            r0 = next(r for r in rank_res if r["rank"] == 0)
            if first_eval is None:
                first_eval = (r0["pe"], r0["forces"], r0["vir"])
            continue

        t_init0 = time.perf_counter()
        if mode == "direct":
            ctx_mgr = gmd.Simulation(
                system,
                potential_arg,
                device=device,
                threads=1,
                skin=skin,
                seed=rep_seed,
            )
        elif mode == "slab1":
            ctx_mgr = gmd.DomainDecomposedSimulation(
                system, potential_arg, devices=[0], skin=skin, seed=rep_seed
            )
        elif mode == "slab2_same":
            ctx_mgr = gmd.DomainDecomposedSimulation(
                system, potential_arg, devices=[0, 0], skin=skin, seed=rep_seed
            )
        elif mode == "slab2_phys":
            ctx_mgr = gmd.DomainDecomposedSimulation(
                system, potential_arg, devices=[0, 1], skin=skin, seed=rep_seed
            )
        elif mode == "brick1":
            ctx_mgr = gmd.DistributedSimulation(
                system,
                potential_arg,
                grid=(1, 1, 1),
                device=device,
                threads=1,
                skin=skin,
                seed=rep_seed,
            )
        else:
            raise ValueError(mode)

        with ctx_mgr as sim:
            startup_samples.append(time.perf_counter() - t_init0)
            pe, forces, vir = sim.eval(compute_virial=True)
            if first_eval is None:
                first_eval = (float(pe), forces.copy(), vir.copy())

            integ = _make_integrator(thermostat, dt_fs, temp_k)
            r_nonreb = sim.run(
                steps,
                warmup=warmup,
                integrator=gmd.NVE(dt_fs=0.0),
                init_temp=temp_k,
                thermo=0,
                virial=False,
                seed=rep_seed,
            )
            r_steady = sim.run(
                steps,
                warmup=warmup,
                integrator=integ,
                init_temp=temp_k,
                thermo=0,
                virial=False,
                seed=rep_seed + 1,
            )
            r_nve = sim.run(
                nve_check_steps,
                integrator=gmd.NVE(dt_fs=dt_fs),
                init_temp=temp_k,
                thermo=max(1, nve_check_steps // 5),
                virial=False,
                seed=rep_seed + 2,
            )
            non_rebuild_samples.append(float(r_nonreb.ms_per_step))
            steady_samples.append(float(r_steady.ms_per_step))
            steady_rebuilds_list.append(int(r_steady.rebuilds))
            nve_drifts.append(float(r_nve.nve_drift_mev_per_atom))

        # Separate rebuild+migration measurement with skin=0.0.
        reb_steps = max(4, min(20, steps))
        if mode == "direct":
            reb_mgr = gmd.Simulation(
                system, potential_arg, device=device, threads=1, skin=0.0, seed=rep_seed
            )
        elif mode.startswith("slab"):
            slab_devices = [int(d) for d in device_mapping]
            reb_mgr = gmd.DomainDecomposedSimulation(
                system, potential_arg, devices=slab_devices, skin=0.0, seed=rep_seed
            )
        else:
            reb_mgr = gmd.DistributedSimulation(
                system,
                potential_arg,
                grid=(1, 1, 1),
                device=device,
                threads=1,
                skin=0.0,
                seed=rep_seed,
            )
        with reb_mgr as sim_reb:
            r_reb = sim_reb.run(
                reb_steps,
                warmup=2,
                integrator=_make_integrator(thermostat, dt_fs, temp_k),
                init_temp=temp_k,
                thermo=0,
                check_every=1,
                virial=False,
                seed=rep_seed + 3,
            )
            reb_cnt = max(1, int(r_reb.rebuilds))
            rebuild_overhead_samples.append(
                max(
                    0.0,
                    (
                        float(r_reb.wall_seconds * 1000.0)
                        - non_rebuild_samples[-1] * reb_steps
                    )
                    / reb_cnt,
                )
            )

    if ref_eval is not None and first_eval is not None:
        parity = {
            "pe_abs_diff_ev": abs(first_eval[0] - ref_eval[0]),
            "force_max_abs_diff_ev_ang": float(
                np.max(np.abs(first_eval[1] - ref_eval[1]))
            ),
            "virial_max_abs_diff_ev": float(
                np.max(np.abs(first_eval[2] - ref_eval[2]))
            ),
        }

    return {
        "mode": mode,
        "device_mapping": device_mapping,
        "transport": transport,
        "compile_startup_s": _summarize_repeats(startup_samples),
        "warm_non_rebuild_ms_per_step": _summarize_repeats(non_rebuild_samples),
        "rebuild_migration_ms_per_rebuild": _summarize_repeats(
            rebuild_overhead_samples
        ),
        "steady_state_ms_per_step": _summarize_repeats(steady_samples),
        "steady_state_rebuilds_median": float(statistics.median(steady_rebuilds_list)),
        "nve_drift_mev_per_atom_max": float(max(nve_drifts)),
        "parity_vs_direct": parity,
        "_eval_ref": first_eval,
    }


def analyze_crossover(raw: dict[str, Any]) -> dict[str, Any]:
    """Compute per-size latency deltas, strong scaling, and first measured crossover per workload."""
    analysis: dict[str, Any] = {}
    for wl_name, wl_data in raw.get("workloads", {}).items():
        sizes_sorted = sorted((str(k) for k in wl_data.get("sizes", {})), key=int)
        per_size: dict[str, Any] = {}
        first_crossover: dict[str, int | None] = {}

        for sz_key in sizes_sorted:
            modes_map = wl_data["sizes"][sz_key]["modes"]
            direct_rec = modes_map.get("direct")
            direct_steady = (
                direct_rec["steady_state_ms_per_step"]["median"]
                if direct_rec and "skipped_reason" not in direct_rec
                else None
            )
            direct_nonreb = (
                direct_rec["warm_non_rebuild_ms_per_step"]["median"]
                if direct_rec and "skipped_reason" not in direct_rec
                else None
            )
            sz_out: dict[str, Any] = {}
            for m_name, rec in modes_map.items():
                if "skipped_reason" in rec:
                    sz_out[m_name] = {"skipped_reason": rec["skipped_reason"]}
                    continue
                m_steady = rec["steady_state_ms_per_step"]["median"]
                m_nonreb = rec["warm_non_rebuild_ms_per_step"]["median"]
                delta_steady = (
                    (m_steady - direct_steady) if direct_steady is not None else None
                )
                delta_nonreb = (
                    (m_nonreb - direct_nonreb) if direct_nonreb is not None else None
                )
                speedup = (
                    (direct_steady / m_steady)
                    if (direct_steady is not None and m_steady > 0.0)
                    else None
                )
                sz_out[m_name] = {
                    "steady_ms_per_step_median": m_steady,
                    "steady_ms_per_step_iqr": rec["steady_state_ms_per_step"]["iqr"],
                    "non_rebuild_ms_per_step_median": m_nonreb,
                    "rebuild_ms_per_rebuild_median": rec[
                        "rebuild_migration_ms_per_rebuild"
                    ]["median"],
                    "delta_vs_direct_steady_ms": delta_steady,
                    "delta_vs_direct_non_rebuild_ms": delta_nonreb,
                    "strong_scaling_vs_direct": speedup,
                }
                if m_name != "direct":
                    first_crossover.setdefault(m_name, None)
                    if (
                        first_crossover[m_name] is None
                        and delta_steady is not None
                        and delta_steady < 0.0
                    ):
                        first_crossover[m_name] = int(sz_key)
            per_size[sz_key] = sz_out

        analysis[wl_name] = {
            "tested_sizes": [int(k) for k in sizes_sorted],
            "per_size": per_size,
            "first_measured_crossover_atoms": first_crossover,
        }
    return analysis


def render_markdown_report(raw: dict[str, Any]) -> str:
    """Generate a reproducible Markdown scaling & crossover summary from raw benchmark JSON."""
    env = raw.get("environment", {})
    analysis = raw.get("analysis") or analyze_crossover(raw)
    lines = [
        "# GenerativeMD Spatial DD Crossover Benchmark Report",
        "",
        f"- **Git commit**: `{env.get('git_commit')}` (dirty={env.get('git_dirty')})",
        f"- **Timestamp (UTC)**: `{env.get('timestamp_utc')}`",
        f"- **Host / Python**: `{env.get('hostname')}` / Python `{env.get('python_version')}`",
        f"- **GenerativeMD / Compiler**: `{env.get('generativemd_version')}` / `{env.get('generative_compiler_version')}`",
        f"- **CUDA core / MPI**: `cuda={env.get('core_has_cuda')}`, `mpi={env.get('has_mpi')}`",
        f"- **Visible GPUs**: `{env.get('gpus')}`",
        "",
    ]

    for wl_name, wl_an in analysis.items():
        tested = wl_an["tested_sizes"]
        lines.append(f"## Workload: `{wl_name}`")
        lines.append("")
        lines.append(
            "| Atoms | Mode | Steady ms/step (med ± IQR) | Non-rebuild ms/step | Rebuild ms | Δ vs direct (ms) | Speedup vs direct |"
        )
        lines.append("|---:|:---|---:|---:|---:|---:|---:|")
        for sz in tested:
            sz_modes = wl_an["per_size"][str(sz)]
            for m_name, m_stat in sz_modes.items():
                if "skipped_reason" in m_stat:
                    lines.append(
                        f"| {sz} | `{m_name}` | skipped ({m_stat['skipped_reason']}) | — | — | — | — |"
                    )
                    continue
                delta = m_stat["delta_vs_direct_steady_ms"]
                spd = m_stat["strong_scaling_vs_direct"]
                delta_str = f"{delta:+.4f}" if delta is not None else "—"
                spd_str = f"{spd:.2f}×" if spd is not None else "—"
                lines.append(
                    f"| {sz} | `{m_name}` | "
                    f"{m_stat['steady_ms_per_step_median']:.4f} ± {m_stat['steady_ms_per_step_iqr']:.4f} | "
                    f"{m_stat['non_rebuild_ms_per_step_median']:.4f} | "
                    f"{m_stat['rebuild_ms_per_rebuild_median']:.4f} | "
                    f"{delta_str} | {spd_str} |"
                )
        lines.append("")
        lines.append("### Crossover Summary")
        crossovers = wl_an["first_measured_crossover_atoms"]
        if not crossovers:
            lines.append(
                f"- No DD modes compared against `direct` within tested sizes {tested}."
            )
        else:
            for m_name, x_n in crossovers.items():
                if x_n is None:
                    lines.append(
                        f"- **`{m_name}`**: **No crossover observed** within tested sizes {tested}."
                    )
                else:
                    lines.append(
                        f"- **`{m_name}`**: First measured crossover at **N = {x_n:,} atoms**."
                    )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproducible crossover benchmark for single-GPU, same-GPU slabs, and multi-GPU/rank DD."
    )
    parser.add_argument(
        "--from-json",
        type=Path,
        default=None,
        help="Regenerate report from saved JSON.",
    )
    parser.add_argument(
        "--workloads", default="sw", help="Comma-separated workloads: sw,mlip,topology"
    )
    parser.add_argument(
        "--mlip-model",
        default=None,
        help="Path to MLIP .so/checkpoint for workload 'mlip'.",
    )
    parser.add_argument(
        "--sizes",
        default="64,512,4096,16384",
        help="Comma-separated target atom counts.",
    )
    parser.add_argument(
        "--modes",
        default="direct,slab1,slab2_same,slab2_phys,brick1,brick2",
        help="Comma-separated modes.",
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--precision", default="fp32", choices=("fp32", "fp64"))
    parser.add_argument("--dt-fs", type=float, default=0.5)
    parser.add_argument("--skin", type=float, default=1.0)
    parser.add_argument(
        "--thermostat", default="nve", choices=("nve", "csvr", "langevin")
    )
    parser.add_argument("--temp-k", type=float, default=300.0)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument(
        "--output", type=Path, default=Path("dd_crossover_results.json")
    )
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.from_json is not None:
        raw = json.loads(args.from_json.read_text(encoding="utf-8"))
        raw["analysis"] = analyze_crossover(raw)
        md = render_markdown_report(raw)
        if args.markdown is not None:
            args.markdown.write_text(md, encoding="utf-8")
        else:
            print(md)
        return 0

    repo_root = Path(__file__).resolve().parents[1]
    env = _collect_environment_metadata(repo_root)
    device = args.device
    if device == "auto":
        device = (
            "cuda"
            if (env["core_has_cuda"] and env["gpu_count_reported"] > 0)
            else "cpu"
        )

    cache_dir = args.cache_dir or (repo_root / ".gmd_bench_cache")
    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    sizes = [int(s.strip()) for s in args.sizes.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    raw: dict[str, Any] = {
        "schema_version": 1,
        "environment": env,
        "config": {
            "workloads": workloads,
            "sizes_requested": sizes,
            "modes": modes,
            "device": device,
            "precision": args.precision,
            "dt_fs": args.dt_fs,
            "skin": args.skin,
            "thermostat": args.thermostat,
            "temp_k": args.temp_k,
            "steps": args.steps,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "seed": args.seed,
        },
        "workloads": {},
    }

    for wl in workloads:
        pot, art_meta = _prepare_workload_artifact(
            wl,
            precision=args.precision,
            cache_dir=cache_dir,
            mlip_model=args.mlip_model,
        )
        wl_entry: dict[str, Any] = {"artifact": art_meta, "sizes": {}}
        for req_n in sizes:
            sys_obj = (
                _make_bonded_fluid(req_n, seed=args.seed)
                if wl == "topology"
                else _make_diamond_si(req_n, seed=args.seed)
            )
            actual_n = sys_obj.n_atoms
            ref_eval: tuple[float, np.ndarray, np.ndarray] | None = None
            modes_out: dict[str, Any] = {}
            ordered_modes = (
                ["direct", *[m for m in modes if m != "direct"]]
                if "direct" in modes
                else list(modes)
            )
            for mode in ordered_modes:
                rec = _benchmark_single_mode(
                    mode,
                    sys_obj,
                    pot,
                    device=device,
                    gpu_count=int(env["gpu_count_reported"]),
                    steps=args.steps,
                    warmup=args.warmup,
                    repeats=args.repeats,
                    dt_fs=args.dt_fs,
                    skin=args.skin,
                    thermostat=args.thermostat,
                    temp_k=args.temp_k,
                    seed=args.seed,
                    ref_eval=ref_eval if mode != "direct" else None,
                )
                if mode == "direct" and "_eval_ref" in rec:
                    ref_eval = rec["_eval_ref"]
                rec.pop("_eval_ref", None)
                modes_out[mode] = rec
            wl_entry["sizes"][str(actual_n)] = {
                "requested_atoms": req_n,
                "actual_atoms": actual_n,
                "box_ang": [float(x) for x in sys_obj.box],
                "modes": modes_out,
            }
        raw["workloads"][wl] = wl_entry

    raw["analysis"] = analyze_crossover(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    md = render_markdown_report(raw)
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
