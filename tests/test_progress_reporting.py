"""Tests for periodic step-level progress reporting and enriched CUDA MLIP error diagnostics."""

from __future__ import annotations

import json
import multiprocessing as mp
import shutil
import socket
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, cast

import generativemd as gmd
import numpy as np
import pytest
from _capabilities import has_core_lib, has_cuda_gpu

if TYPE_CHECKING:
    from typing import Any

pytestmark = pytest.mark.skipif(not has_core_lib(), reason="libgmd_core.so not built")


def _make_lj_argon(nx: int = 2, ny: int = 2, nz: int = 4, a: float = 5.3) -> gmd.System:
    """Create a compact FCC Lennard-Jones argon crystal usable on both CPU and GPU."""
    basis = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    pts = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                for b in basis:
                    pts.append((np.array([ix, iy, iz], dtype=np.float64) + b) * a)
    n = len(pts)
    topo = gmd.Topology(
        enable_nonbonded=True,
        nb_rcut_ang=8.0,
        charges=np.zeros(n, dtype=np.float64),
        sigma=np.full(n, 3.405, dtype=np.float64),
        epsilon=np.full(n, 0.01032, dtype=np.float64),
    )
    return gmd.System(
        symbols=["Ar"] * n,
        positions=np.array(pts, dtype=np.float64),
        box=(nx * a, ny * a, nz * a),
        topology=topo,
    )


def _assert_event_sane(ev: gmd.ProgressEvent) -> None:
    assert isinstance(ev, gmd.ProgressEvent)
    assert isinstance(ev.stage, str) and ev.stage
    assert 1 <= ev.step <= ev.total_steps
    assert ev.elapsed_seconds >= 0.0
    assert ev.steps_per_second >= 0.0
    assert ev.ns_per_day >= 0.0
    assert ev.eta_seconds >= 0.0
    assert 0.0 <= ev.fraction <= 1.0
    assert 0.0 <= ev.percent <= 100.0
    d = ev.to_dict()
    assert json.loads(json.dumps(d))["step"] == ev.step
    line = ev.format_line()
    assert f"stage={ev.stage}" in line
    assert f"step={ev.step}/{ev.total_steps}" in line


def test_progress_quiet_by_default_cpu(capfd: pytest.CaptureFixture[str]) -> None:
    """Default Simulation.run must remain completely quiet when progress reporting is omitted."""
    sys_ar = _make_lj_argon(2, 2, 2)
    with gmd.Simulation(
        sys_ar,
        integrator=gmd.NVE(dt_fs=1.0),
        device="cpu",
        threads=1,
    ) as sim:
        sim.run(steps=12, warmup=4, init_temp=80.0, verbose=False)
    captured = capfd.readouterr()
    assert "[gmd:progress]" not in captured.out
    assert captured.out == ""


def test_progress_validation_errors() -> None:
    """Invalid progress arguments must fail fast with clear ValueError/TypeError."""
    sys_ar = _make_lj_argon(2, 2, 2)
    with gmd.Simulation(
        sys_ar,
        integrator=gmd.NVE(dt_fs=1.0),
        device="cpu",
        threads=1,
    ) as sim:
        with pytest.raises(ValueError, match="progress_every_steps must be >= 0"):
            sim.run(steps=5, progress_every_steps=-1)
        with pytest.raises(
            TypeError, match="progress_every_steps must be an int or None"
        ):
            sim.run(steps=5, progress_every_steps=True)
        with pytest.raises(TypeError, match="progress_callback must be callable"):
            sim.run(steps=5, progress_every_steps=2, progress_callback=cast("Any", 123))
        with pytest.raises(TypeError, match="progress_callback must be callable"):
            sim.run(steps=5, progress_every_steps=0, progress_callback=cast("Any", 123))
        # NumPy integral scalars must be accepted just like Python int.
        evs_np: list[gmd.ProgressEvent] = []
        sim.run(
            steps=6,
            init_temp=80.0,
            progress_every_steps=cast("Any", np.int64(3)),
            progress_callback=evs_np.append,
        )
        assert [e.step for e in evs_np] == [3, 6]


def test_progress_callback_and_stdout_cpu(capfd: pytest.CaptureFixture[str]) -> None:
    """CPU Simulation.run emits structured warmup + production events and flushed stdout."""
    sys_ar = _make_lj_argon(2, 2, 2)
    events: list[gmd.ProgressEvent] = []
    with gmd.Simulation(
        sys_ar,
        integrator=gmd.CSVR(temp=80.0, dt_fs=1.0, tau_fs=50.0),
        device="cpu",
        threads=1,
    ) as sim:
        sim.run(
            steps=13,
            warmup=7,
            init_temp=80.0,
            stage_name="equilibration",
            progress_every_steps=5,
            progress_callback=events.append,
        )
    # Callback mode should not spam stdout when verbose=False.
    assert capfd.readouterr().out == ""

    warmup_evs = [e for e in events if e.stage == "warmup"]
    prod_evs = [e for e in events if e.stage == "equilibration"]
    assert [e.step for e in warmup_evs] == [5, 7]
    assert [e.total_steps for e in warmup_evs] == [7, 7]
    assert [e.step for e in prod_evs] == [5, 10, 13]
    assert [e.total_steps for e in prod_evs] == [13, 13, 13]
    for ev in events:
        _assert_event_sane(ev)
    assert warmup_evs[-1].eta_seconds == 0.0
    assert prod_evs[-1].eta_seconds == 0.0

    # Without callback, progress_every_steps writes flushed stdout lines even when verbose=False.
    with gmd.Simulation(
        sys_ar,
        integrator=gmd.NVE(dt_fs=1.0),
        device="cpu",
        threads=1,
    ) as sim:
        sim.run(steps=10, init_temp=80.0, verbose=False, progress_every_steps=5)
    out = capfd.readouterr().out
    lines = [ln for ln in out.splitlines() if "[gmd:progress]" in ln]
    assert len(lines) == 2
    assert "stage=production step=5/10" in lines[0]
    assert "stage=production step=10/10" in lines[1]
    assert "ns/day" in lines[1]


def test_progress_callback_default_interval_and_abort_cpu() -> None:
    """Callback without progress_every_steps auto-selects an interval; exceptions propagate."""
    sys_ar = _make_lj_argon(2, 2, 2)
    auto_events: list[gmd.ProgressEvent] = []
    with gmd.Simulation(
        sys_ar,
        integrator=gmd.NVE(dt_fs=1.0),
        device="cpu",
        threads=1,
    ) as sim:
        sim.run(steps=20, init_temp=80.0, progress_callback=auto_events.append)
        assert len(auto_events) >= 2
        assert auto_events[-1].step == 20

        # Exception inside callback must abort early and re-raise the original exception type.
        seen_steps: list[int] = []

        def _failing_cb(ev: gmd.ProgressEvent) -> None:
            seen_steps.append(ev.step)
            if ev.step >= 4:
                raise RuntimeError("stop-from-user-callback")

        with pytest.raises(RuntimeError, match="stop-from-user-callback"):
            sim.run(steps=50, progress_every_steps=2, progress_callback=_failing_cb)
        assert seen_steps == [2, 4]

        # Returning False must abort cleanly via engine error.
        seen_abort: list[int] = []

        def _cancel_cb(ev: gmd.ProgressEvent) -> bool:
            seen_abort.append(ev.step)
            return ev.step < 4

        with pytest.raises(RuntimeError, match="aborted by progress callback"):
            sim.run(steps=50, progress_every_steps=2, progress_callback=_cancel_cb)
        assert seen_abort == [2, 4]


@pytest.mark.parametrize("method", ["fire", "cg", "lbfgs"])
def test_minimize_progress_cpu(method: str) -> None:
    """FIRE, CG, and L-BFGS minimization emit structured progress events."""
    sys_ar = _make_lj_argon(2, 2, 2)
    pos = sys_ar.positions.copy()
    rng = np.random.default_rng(7)
    pos += rng.normal(scale=0.12, size=pos.shape)
    sys_pert = gmd.System(
        symbols=sys_ar.symbols,
        positions=pos,
        box=sys_ar.box,
        topology=sys_ar.topology,
    )
    events: list[gmd.ProgressEvent] = []
    with gmd.Simulation(sys_pert, device="cpu", threads=1) as sim:
        res = sim.minimize(
            method=method,
            fmax=1e-6,
            steps=10,
            progress_every_steps=3,
            progress_callback=events.append,
        )
    assert res.steps_completed >= 1
    assert len(events) >= 1
    for ev in events:
        _assert_event_sane(ev)
        assert ev.stage == "minimize"
        assert ev.ns_per_day == 0.0


def test_distributed_simulation_progress_loopback() -> None:
    """DistributedSimulation (loopback) supports progress_every_steps and progress_callback."""
    sys_ar = _make_lj_argon(2, 2, 2)
    events: list[gmd.ProgressEvent] = []
    with (
        gmd.DistributedContext.init(backend="loopback") as comm,
        gmd.DistributedSimulation(
            sys_ar,
            comm=comm,
            integrator=gmd.NVE(dt_fs=1.0),
            device="cpu",
            threads=1,
        ) as dsim,
    ):
        dsim.run(
            steps=9,
            warmup=3,
            init_temp=80.0,
            progress_every_steps=3,
            progress_callback=events.append,
        )
    assert [e.stage for e in events] == [
        "warmup",
        "production",
        "production",
        "production",
    ]
    assert [e.step for e in events] == [3, 3, 6, 9]


def _dist_tcp_rank0_only_worker(rank: int, port: int, out_q: mp.Queue) -> None:
    """2-rank TCP worker where ONLY rank 0 passes progress_callback (must not deadlock)."""
    sys_ar = _make_lj_argon(2, 2, 4)
    events: list[tuple[str, int, int]] = []
    with (
        gmd.DistributedContext.init(
            backend="tcp",
            rank=rank,
            world_size=2,
            master_addr="127.0.0.1",
            master_port=port,
        ) as comm,
        gmd.DistributedSimulation(
            sys_ar,
            comm=comm,
            integrator=gmd.NVE(dt_fs=1.0),
            device="cpu",
            threads=1,
        ) as dsim,
    ):
        cb = (
            (lambda ev: events.append((ev.stage, ev.step, ev.total_steps)))
            if rank == 0
            else None
        )
        dsim.run(
            steps=6,
            warmup=2,
            init_temp=80.0,
            progress_every_steps=3 if rank == 0 else None,
            progress_callback=cb,
        )
    out_q.put((rank, events))


def test_distributed_rank0_only_progress_no_deadlock() -> None:
    """Passing progress_callback / progress_every_steps only on rank 0 must not deadlock TCP/MPI."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    ctx = mp.get_context("spawn")
    out_q: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(target=_dist_tcp_rank0_only_worker, args=(r, port, out_q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30.0)
        assert not p.is_alive(), (
            "Multi-rank DistributedSimulation deadlocked on rank-0-only progress"
        )
        assert p.exitcode == 0

    results = dict(out_q.get(timeout=5.0) for _ in range(2))
    assert results[0] == [("warmup", 2, 2), ("production", 3, 6), ("production", 6, 6)]
    assert results[1] == []


def test_minimize_abort_clears_fire_velocities_cpu() -> None:
    """Aborting FIRE minimization via progress_callback must leave atomic velocities zeroed."""
    sys_ar = _make_lj_argon(2, 2, 2)
    pos = sys_ar.positions.copy()
    pos += np.random.default_rng(11).normal(scale=0.15, size=pos.shape)
    sys_pert = gmd.System(
        symbols=sys_ar.symbols,
        positions=pos,
        box=sys_ar.box,
        topology=sys_ar.topology,
    )
    with gmd.Simulation(sys_pert, device="cpu", threads=1) as sim:
        with pytest.raises(RuntimeError, match="abort-fire"):
            sim.minimize(
                method="fire",
                fmax=1e-8,
                steps=20,
                progress_every_steps=2,
                progress_callback=lambda _ev: (_ for _ in ()).throw(
                    RuntimeError("abort-fire")
                ),
            )
        assert np.allclose(sim.velocities, 0.0)


def test_toml_progress_every_steps_cpu(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """Declarative gmd.toml supports progress_every_steps even when verbose=False."""
    sys_ar = _make_lj_argon(2, 2, 2)
    # Write a minimal structure + topology-free dummy? Use a tiny LAMMPS/GROMACS?
    # Better: use a small GROMACS .gro + .top or run gmd_run_toml_file with a mock CPU MLIP .so.
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("C++ compiler not available")
    inc_dir = Path(__file__).resolve().parents[1] / "include"
    src = tmp_path / "zero_pot.cpp"
    so = tmp_path / "zero_pot.so"
    src.write_text(
        """
#include <cstdint>
#include "generativeqc/c_api/mlip_cuda.h"
namespace {
struct Ctx { int ok = 1; };
static const char* kTypes[] = {"Ar"};
static const gqc_mlip_cuda_info_t kInfo = {
    GQC_MLIP_CUDA_ABI_VERSION, GQC_MLIP_CUDA_CAP_NATIVE_CPU | GQC_MLIP_CUDA_CAP_HOST_EVAL, 5.0, 1, kTypes,
    "zero_pot", "zero_pot", "fp64", 0, ""
};
}
extern "C" {
const gqc_mlip_cuda_info_t* gqc_mlip_cuda_get_info(void) { return &kInfo; }
int32_t gqc_mlip_cuda_create(const char*, gqc_mlip_cuda_handle_t* out) {
  *out = reinterpret_cast<gqc_mlip_cuda_handle_t>(new Ctx());
  return 0;
}
void gqc_mlip_cuda_destroy(gqc_mlip_cuda_handle_t h) { delete reinterpret_cast<Ctx*>(h); }
int32_t gqc_mlip_cuda_eval_device(gqc_mlip_cuda_handle_t, const gqc_mlip_cuda_nlist_view_t*,
                                  double*, double*, double*, double*, void*) { return -2; }
int32_t gqc_mlip_cuda_eval_host(gqc_mlip_cuda_handle_t, const gqc_mlip_cuda_host_view_t*,
                                double*, double*, double* h_etotal, double* h_virial6) {
  if (h_etotal) *h_etotal = 0.0;
  if (h_virial6) { for (int c = 0; c < 6; ++c) h_virial6[c] = 0.0; }
  return 0;
}
const char* gqc_mlip_cuda_last_error(gqc_mlip_cuda_handle_t) { return ""; }
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            cxx,
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{inc_dir}",
            str(src),
            "-o",
            str(so),
        ],
        check=True,
    )
    xyz_path = tmp_path / "ar.extxyz"
    sys_ar.write_extxyz(xyz_path)
    toml_path = tmp_path / "sim.toml"
    toml_path.write_text(
        f"""
[system]
file = "{xyz_path.name}"

[potential]
bundle = "{so.name}"
skin = 0.5

[execution]
device = "cpu"
threads = 1

[[stage]]
name = "equil"
ensemble = "nve"
dt_fs = 1.0
steps = 10
init_temp = 50.0
progress_every_steps = 5
""",
        encoding="utf-8",
    )
    gmd.run_toml(toml_path, verbose=False)
    out = capfd.readouterr().out
    lines = [ln for ln in out.splitlines() if "[gmd:progress]" in ln]
    assert len(lines) == 2
    assert "stage=equil step=5/10" in lines[0]
    assert "stage=equil step=10/10" in lines[1]


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda_gpu(), reason="CUDA GPU not available")
def test_gpu_md_and_nemd_progress_reporting(capfd: pytest.CaptureFixture[str]) -> None:
    """GPU-resident MD and Dual-Bath NEMD report equilibration, warmup, and production stages."""
    sys_ar = _make_lj_argon(2, 2, 4)

    # 1. GPU Simulation.run (exercises whole-step CUDA Graph path + progress reporting)
    md_events: list[gmd.ProgressEvent] = []
    with gmd.Simulation(
        sys_ar,
        integrator=gmd.CSVR(temp=80.0, dt_fs=1.0, tau_fs=50.0),
        device="cuda",
    ) as sim:
        sim.run(
            steps=15,
            warmup=5,
            init_temp=80.0,
            verbose=False,
            progress_every_steps=5,
            progress_callback=md_events.append,
        )
    assert [(e.stage, e.step, e.total_steps) for e in md_events] == [
        ("warmup", 5, 5),
        ("production", 5, 15),
        ("production", 10, 15),
        ("production", 15, 15),
    ]
    for ev in md_events:
        _assert_event_sane(ev)

    # 2. GPU Dual-Bath NEMD (`fixed_ends`) with callback across all 3 stages
    nemd_events: list[gmd.ProgressEvent] = []
    res = gmd.compute_thermal_conductivity_nemd(
        sys_ar,
        axis="z",
        geometry="fixed_ends",
        temp=80.0,
        delta_temp=20.0,
        equil_steps=10,
        warmup_steps=12,
        production_steps=20,
        dt_fs=1.0,
        tau_fs=50.0,
        n_bins=12,
        sample_every=5,
        verbose=False,
        progress_every_steps=5,
        progress_callback=nemd_events.append,
    )
    assert np.isfinite(res.kappa_w_mk)
    assert [(e.stage, e.step, e.total_steps) for e in nemd_events] == [
        ("equilibration", 5, 10),
        ("equilibration", 10, 10),
        ("warmup", 5, 12),
        ("warmup", 10, 12),
        ("warmup", 12, 12),
        ("production", 5, 20),
        ("production", 10, 20),
        ("production", 15, 20),
        ("production", 20, 20),
    ]
    for ev in nemd_events:
        _assert_event_sane(ev)

    # 3. Flushed stdout progress when verbose=False and progress_callback=None
    capfd.readouterr()
    gmd.compute_thermal_conductivity_nemd(
        sys_ar,
        axis="z",
        geometry="fixed_ends",
        temp=80.0,
        delta_temp=20.0,
        equil_steps=6,
        warmup_steps=6,
        production_steps=10,
        dt_fs=1.0,
        tau_fs=50.0,
        n_bins=10,
        sample_every=5,
        verbose=False,
        progress_every_steps=5,
    )
    out = capfd.readouterr().out
    assert "stage=equilibration step=5/6" in out
    assert "stage=equilibration step=6/6" in out
    assert "stage=warmup step=5/6" in out
    assert "stage=warmup step=6/6" in out
    assert "stage=production step=5/10" in out
    assert "stage=production step=10/10" in out


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda_gpu(), reason="CUDA GPU not available")
def test_cuda_prepare_failure_diagnostics(tmp_path: Path) -> None:
    """When gqc_mlip_cuda_eval_device fails in cuda_prepare, include atom/edge/VRAM diagnostics."""
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("C++ compiler not available")
    inc_dir = Path(__file__).resolve().parents[1] / "include"
    src = tmp_path / "fail_prepare.cpp"
    so = tmp_path / "fail_prepare.so"
    src.write_text(
        """
#include <cstdint>
#include "generativeqc/c_api/mlip_cuda.h"
namespace {
struct Ctx { int ok = 1; };
static const char* kTypes[] = {"Ar"};
static const gqc_mlip_cuda_info_t kInfo = {
    GQC_MLIP_CUDA_ABI_VERSION, GQC_MLIP_CUDA_CAP_DEVICE_EVAL, 5.0, 1, kTypes,
    "mock_deepmd", "dpa4", "fp32", 0, ""
};
}
extern "C" {
const gqc_mlip_cuda_info_t* gqc_mlip_cuda_get_info(void) { return &kInfo; }
int32_t gqc_mlip_cuda_create(const char*, gqc_mlip_cuda_handle_t* out) {
  *out = reinterpret_cast<gqc_mlip_cuda_handle_t>(new Ctx());
  return 0;
}
void gqc_mlip_cuda_destroy(gqc_mlip_cuda_handle_t h) { delete reinterpret_cast<Ctx*>(h); }
int32_t gqc_mlip_cuda_eval_device(gqc_mlip_cuda_handle_t, const gqc_mlip_cuda_nlist_view_t*,
                                  double*, double*, double*, double*, void*) { return -5; }
const char* gqc_mlip_cuda_last_error(gqc_mlip_cuda_handle_t) {
  return "cuda_prepare(full) failed";
}
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            cxx,
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{inc_dir}",
            str(src),
            "-o",
            str(so),
        ],
        check=True,
    )
    sys_ar = _make_lj_argon(2, 2, 2)
    sys_no_topo = gmd.System(
        symbols=sys_ar.symbols, positions=sys_ar.positions, box=sys_ar.box
    )
    with (
        gmd.Simulation(sys_no_topo, so, device="cuda") as sim,
        pytest.raises(RuntimeError) as excinfo,
    ):
        sim.eval()
    msg = str(excinfo.value)
    assert "cuda_prepare(full) failed" in msg
    assert "nlocal=32" in msg
    assert "edges=" in msg
    assert "model=mock_deepmd" in msg
    assert "gpu_mem_free=" in msg
    assert "VRAM" in msg
