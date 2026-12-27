"""GPU end-to-end tests for GenerativeMD (`libgmd_core.so`, `gmd`, FIRE, MD, and topology).

Automatically skipped on CPU-only machines where `libgmd_core.so` or a CUDA GPU is unavailable.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import generativemd as gmd
import numpy as np
import pytest
from test_formats_and_toml import _write_sample_amber, _write_sample_gromacs


def _has_cuda_and_core() -> bool:
    from generativemd.core.simulation import _core_has_cuda

    if not _core_has_cuda():
        return False
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL, timeout=5
        )
        return "GPU " in out
    except (OSError, subprocess.SubprocessError):
        return False


pytestmark = pytest.mark.skipif(
    not _has_cuda_and_core(), reason="Requires built libgmd_core.so and visible CUDA GPU"
)


def test_gpu_topology_analytic_forces_and_virial_vs_finite_diff(tmp_path: Path) -> None:
    """Verify GPU bond, angle, dihedral, 1-4, and excluded-CSR DSF nonbonded forces & virial vs FD."""
    gro, top = _write_sample_gromacs(tmp_path)
    sys_gmx = gmd.load(gro, topology=top)
    # Place molecule 1 across periodic boundary to exercise minimum-image & ghost halo exclusions!
    rng = np.random.default_rng(7)
    sys_gmx.positions[:4] += np.array([-1.8, 0.3, -1.9])
    sys_gmx.positions += rng.uniform(-0.08, 0.08, size=sys_gmx.positions.shape)
    assert sys_gmx.topology is not None
    sys_gmx.topology.nb_rcut_ang = 9.0
    sys_gmx.topology.coul_alpha = 0.22

    with gmd.Simulation(sys_gmx, potential="topology", skin=1.0) as sim:
        pe0, f_ana, vir_ana = sim.eval(compute_virial=True)
        assert np.isfinite(pe0)

        # 1. Central finite-difference force check on every degree of freedom
        eps = 1e-5
        x0 = sys_gmx.positions.copy()
        f_fd = np.zeros_like(f_ana)
        for i in range(sys_gmx.n_atoms):
            for a in range(3):
                xp = x0.copy()
                xm = x0.copy()
                xp[i, a] += eps
                xm[i, a] -= eps
                sim.positions = xp
                ep = sim.potential_energy
                sim.positions = xm
                em = sim.potential_energy
                f_fd[i, a] = -(ep - em) / (2.0 * eps)

        sim.positions = x0
        np.testing.assert_allclose(f_ana, f_fd, rtol=1e-6, atol=1e-7)

        # 2. Central finite-difference diagonal virial check under affine box+coord strain
        b0 = sys_gmx.box.copy()
        s_eps = 1e-5
        for a in range(3):
            xp = x0.copy()
            xm = x0.copy()
            bp = b0.copy()
            bm = b0.copy()
            xp[:, a] *= 1.0 + s_eps
            bp[a] *= 1.0 + s_eps
            xm[:, a] *= 1.0 - s_eps
            bm[a] *= 1.0 - s_eps

            sim.box = bp
            sim.positions = xp
            ep = sim.potential_energy
            sim.box = bm
            sim.positions = xm
            em = sim.potential_energy
            w_fd = -(ep - em) / (2.0 * s_eps)
            assert abs(vir_ana[a] - w_fd) < 1e-5, f"axis {a}: ana={vir_ana[a]} vs fd={w_fd}"


def test_gpu_amber_fire_minimization_multistage_md_and_dcd(tmp_path: Path) -> None:
    """Verify AMBER prmtop/inpcrd -> FIRE minimize -> NVT CSVR -> NPT CRescale -> NVE + DCD."""
    prmtop, inpcrd = _write_sample_amber(tmp_path)
    sys_amb = gmd.load(inpcrd, topology=prmtop)
    # Perturb bond lengths so initial forces are large (> 2 eV/A)
    sys_amb.positions[1, 0] += 0.22
    sys_amb.positions[3, 2] -= 0.18

    dcd_path = tmp_path / "traj.dcd"
    xyz_traj = tmp_path / "traj.extxyz"

    with gmd.Simulation(sys_amb, potential="topology", integrator=gmd.CSVR(temp=250.0, dt_fs=0.5)) as sim:
        pe_init, f_init, _ = sim.eval()
        fmax_init = float(np.linalg.norm(f_init, axis=1).max())
        assert fmax_init > 0.5

        min_res = sim.minimize(fmax=1e-2, steps=500)
        assert min_res.converged
        assert min_res.final_pe_ev < pe_init
        assert min_res.final_fmax_ev_ang <= 1e-2

        nvt_res = sim.run(steps=60, integrator=gmd.CSVR(temp=250.0, dt_fs=0.5, tau_fs=25.0))
        assert nvt_res.steps_completed == 60
        assert nvt_res.final_temp_k > 10.0

        npt_res = sim.run(
            steps=40,
            integrator=gmd.NPT(temp=250.0, press_bar=1.0, dt_fs=0.5, tau_p_fs=500.0),
            traj=xyz_traj,
            traj_every=20,
        )
        assert npt_res.steps_completed == 40
        frames_xyz = gmd.read_trajectory_extxyz(xyz_traj)
        assert len(frames_xyz) == 2

        nve_res = sim.run(
            steps=100,
            integrator=gmd.NVE(dt_fs=0.25),
            thermo=10,
            traj=dcd_path,
            traj_every=25,
        )
        assert nve_res.nve_drift_mev_per_atom < 0.2
        coords_dcd, boxes_dcd = gmd.read_dcd(dcd_path)
        assert coords_dcd.shape == (4, 4, 3)
        assert boxes_dcd.shape == (4, 3)


def test_standalone_gmd_cli_toml_workflow(tmp_path: Path) -> None:
    """Verify zero-Python `gmd run sim.toml` multi-stage execution on GROMACS .gro/.top."""
    from generativemd.core.simulation import _find_gmd_cli

    gmd_bin = _find_gmd_cli()
    assert gmd_bin is not None, "gmd CLI executable not found"
    _write_sample_gromacs(tmp_path)
    toml_p = tmp_path / "sim.toml"
    toml_p.write_text(
        "[system]\n"
        'file = "butane2.gro"\n'
        'topology = "butane2.top"\n\n'
        "[potential]\n"
        "skin = 1.0\n"
        "nb_rcut = 9.0\n\n"
        "[[stage]]\n"
        'name = "relax"\n'
        'ensemble = "minimize"\n'
        "fmax = 0.05\n"
        "steps = 200\n\n"
        "[[stage]]\n"
        'name = "heat"\n'
        'ensemble = "nvt_langevin"\n'
        "temp = 300.0\n"
        "dt_fs = 0.5\n"
        "steps = 40\n"
        'dump = { file = "heat.dcd", every = 20 }\n\n'
        "[[stage]]\n"
        'name = "sample_nve"\n'
        'ensemble = "nve"\n'
        "dt_fs = 0.5\n"
        "steps = 40\n"
        "thermo_every = 10\n",
        encoding="utf-8",
    )
    proc = subprocess.run([str(gmd_bin), "run", str(toml_p)], text=True, capture_output=True, check=True)
    assert "FIRE minimize" in proc.stdout
    assert "Performance:" in proc.stdout
    coords, _ = gmd.read_dcd(tmp_path / "heat.dcd")
    assert coords.shape == (2, 8, 3)


def test_aot_potential_compile_cache_and_hybrid_mm_mlip(tmp_path: Path) -> None:
    """Verify gmd.potential() AOT compiler + disk cache + additive MLIP + harmonic-restraint MD."""
    pytest.importorskip("generativeqc")
    import shutil

    if shutil.which("nvcc") is None:
        pytest.skip("nvcc not in PATH")

    cache_dir = tmp_path / "gmd_cache"
    pot1 = gmd.potential("si", frontend="sw", precision="fp32", cache_dir=cache_dir)
    assert pot1.so_path is not None and pot1.so_path.is_file()

    # Second call must hit deterministic disk cache immediately without recompiling.
    mtime1 = pot1.so_path.stat().st_mtime_ns
    pot2 = gmd.potential("si", frontend="sw", precision="fp32", cache_dir=cache_dir)
    assert pot2.so_path == pot1.so_path
    assert pot2.so_path.stat().st_mtime_ns == mtime1

    # Build 8-atom cubic diamond Si cell (a = 5.431 A)
    a = 5.431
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
    sys_si = gmd.System(symbols=["Si"] * 8, positions=basis * a, box=(a, a, a))

    with gmd.Simulation(sys_si, pot1, integrator=gmd.NVE(dt_fs=0.5)) as sim:
        pe_sw, f_sw, _ = sim.eval()
        # Ideal diamond lattice has zero net force by symmetry.
        np.testing.assert_allclose(f_sw, 0.0, atol=1e-10)
        assert pe_sw < -30.0

    # Add a harmonic bond restraint on pair (0, 4) (equilibrium r_nn = sqrt(3)/4 * a = 2.3517 A)
    # stretched target r0 = 2.00 A -> hybrid SW (.so) + Topology bond evaluates additively on GPU!
    sys_hybrid = sys_si.copy()
    sys_hybrid.topology = gmd.Topology(
        bond_atoms=np.array([[0, 4]], dtype=np.int32),
        bond_params=np.array([[10.0, 2.00]], dtype=np.float64),
    )
    with gmd.Simulation(sys_hybrid, pot1) as sim_h:
        pe_h, f_h, _ = sim_h.eval()
        r_nn = float(np.linalg.norm(sys_si.positions[4] - sys_si.positions[0]))
        expected_bond_e = 0.5 * 10.0 * ((r_nn - 2.00) ** 2)
        assert abs((pe_h - pe_sw) - expected_bond_e) < 1e-8
        assert np.linalg.norm(f_h[0]) > 1.0

