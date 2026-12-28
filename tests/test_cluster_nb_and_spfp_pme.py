"""GPU parity and stability tests for SPFP 8x8 NBNxM cluster-tile nonbonded,
dual-stream overlapped FP32 PME, and multi-stream steady-state CUDA Graph capture.
"""

from __future__ import annotations

import generativemd as gmd
import numpy as np
import pytest

try:
    from .test_triclinic_and_barostat import _build_triclinic_molecular_system
except ImportError:
    from test_triclinic_and_barostat import _build_triclinic_molecular_system


def _has_gpu() -> bool:
    try:
        from generativemd.core.simulation import _load_core_lib

        lib = _load_core_lib()
        return bool(lib.gmd_has_cuda())
    except (OSError, RuntimeError, AttributeError):
        return False


def _build_spce_box(n_side: int = 6, coul_method: str = "pme", rcut: float = 9.0) -> gmd.System:
    n_mol = n_side**3
    n_atoms = 3 * n_mol
    a = 3.1043
    box_l = n_side * a
    r_oh = 1.0
    ang = np.deg2rad(109.47)
    hx1, hy1 = r_oh, 0.0
    hx2, hy2 = r_oh * np.cos(ang), r_oh * np.sin(ang)

    ix, iy, iz = np.meshgrid(np.arange(n_side), np.arange(n_side), np.arange(n_side), indexing="ij")
    ox = (ix.ravel() + 0.25) * a
    oy = (iy.ravel() + 0.25) * a
    oz = (iz.ravel() + 0.25) * a

    pos = np.empty((n_atoms, 3), dtype=np.float64)
    pos[0::3, 0], pos[0::3, 1], pos[0::3, 2] = ox, oy, oz
    pos[1::3, 0], pos[1::3, 1], pos[1::3, 2] = ox + hx1, oy + hy1, oz
    pos[2::3, 0], pos[2::3, 1], pos[2::3, 2] = ox + hx2, oy + hy2, oz
    rng = np.random.default_rng(123)
    pos += rng.uniform(-0.06, 0.06, size=pos.shape)

    symbols = ["O", "H", "H"] * n_mol
    charges = np.empty(n_atoms, dtype=np.float64)
    charges[0::3] = -0.8476
    charges[1::3] = +0.4238
    charges[2::3] = +0.4238

    sigma = np.zeros(n_atoms, dtype=np.float64)
    epsilon = np.zeros(n_atoms, dtype=np.float64)
    sigma[0::3] = 3.16557
    epsilon[0::3] = 0.00673879

    m = np.arange(n_mol, dtype=np.int32)
    o_idx = 3 * m
    h1_idx = o_idx + 1
    h2_idx = o_idx + 2

    bond_atoms = np.empty((2 * n_mol, 2), dtype=np.int32)
    bond_atoms[0::2, 0], bond_atoms[0::2, 1] = o_idx, h1_idx
    bond_atoms[1::2, 0], bond_atoms[1::2, 1] = o_idx, h2_idx
    bond_params = np.empty((2 * n_mol, 2), dtype=np.float64)
    bond_params[:, 0] = 20.0
    bond_params[:, 1] = r_oh

    angle_atoms = np.stack([h1_idx, o_idx, h2_idx], axis=1)
    angle_params = np.empty((n_mol, 2), dtype=np.float64)
    angle_params[:, 0] = 2.0
    angle_params[:, 1] = ang

    excl_pairs = np.empty((3 * n_mol, 2), dtype=np.int32)
    excl_pairs[0::3, 0], excl_pairs[0::3, 1] = o_idx, h1_idx
    excl_pairs[1::3, 0], excl_pairs[1::3, 1] = o_idx, h2_idx
    excl_pairs[2::3, 0], excl_pairs[2::3, 1] = h1_idx, h2_idx

    topo = gmd.Topology(
        bond_atoms=bond_atoms,
        bond_params=bond_params,
        angle_atoms=angle_atoms,
        angle_params=angle_params,
        enable_nonbonded=True,
        nb_rcut_ang=rcut,
        coul_method=coul_method,
        coul_alpha=0.25,
        pme_grid_spacing=1.0,
        disp_lrc=(coul_method == "pme"),
        charges=charges,
        sigma=sigma,
        epsilon=epsilon,
        excl_pairs=excl_pairs,
    )
    return gmd.System(symbols=symbols, positions=pos, box=(box_l, box_l, box_l), topology=topo)


@pytest.mark.skipif(not _has_gpu(), reason="Requires CUDA GPU and compiled libgmd_core.so")
@pytest.mark.parametrize("coul_method", ["pme", "dsf"])
def test_spfp_cluster8x8_spce_parity_and_graph_nve(
    coul_method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SPFP NBNxM-Half + FP32 PME matches FP64 reference and runs stably with CUDA Graph."""
    sys_w = _build_spce_box(n_side=6, coul_method=coul_method, rcut=9.0)

    monkeypatch.setenv("GMD_NONBONDED_PRECISION", "fp64")
    with gmd.Simulation(
        sys_w, integrator=gmd.NVE(dt_fs=2.0), constraints="water", device="cuda", skin=1.2
    ) as s64:
        e64, f64, v64 = s64.eval(compute_virial=True)

    monkeypatch.setenv("GMD_NONBONDED_PRECISION", "spfp")
    monkeypatch.setenv("GMD_TOPO_GRAPH", "1")
    with gmd.Simulation(
        sys_w, integrator=gmd.NVE(dt_fs=2.0), constraints="water", device="cuda", skin=1.2
    ) as s32:
        e32, f32, v32 = s32.eval(compute_virial=True)
        res = s32.run(
            steps=40, warmup=10, init_temp=300.0, thermo=10, virial=True, verbose=False
        )

    assert abs(e32 - e64) / sys_w.n_atoms < 5e-6
    assert float(np.sqrt(np.mean((f32 - f64) ** 2))) < 5e-6
    assert float(np.max(np.abs(v32 - v64))) / sys_w.n_atoms < 5e-6
    assert res.steps_completed == 40
    assert np.isfinite(res.final_pe_ev) and res.nve_drift_mev_per_atom < 5.0


@pytest.mark.skipif(not _has_gpu(), reason="Requires CUDA GPU and compiled libgmd_core.so")
@pytest.mark.parametrize("coul_method", ["pme", "dsf"])
def test_spfp_cluster8x8_triclinic_parity(
    coul_method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SPFP NBNxM-Half + FP32 PME agrees with FP64 on sheared triclinic cells."""
    box, tilt = gmd.cell_from_lengths_angles(13.5, 12.8, 14.0, 81.0, 102.0, 114.0)
    cell0 = gmd.cell_from_box_tilt(box, tilt)
    sys_tri = _build_triclinic_molecular_system(
        cell0, coul_method=coul_method, disp_lrc=(coul_method == "pme")
    )

    monkeypatch.setenv("GMD_NONBONDED_PRECISION", "fp64")
    with gmd.Simulation(sys_tri, "topology", skin=1.0, device="cuda") as s64:
        e64, f64, v64 = s64.eval(compute_virial=True)

    monkeypatch.setenv("GMD_NONBONDED_PRECISION", "spfp")
    with gmd.Simulation(sys_tri, "topology", skin=1.0, device="cuda") as s32:
        e32, f32, v32 = s32.eval(compute_virial=True)

    assert abs(e32 - e64) < 5e-5
    assert float(np.sqrt(np.mean((f32 - f64) ** 2))) < 5e-5
    assert float(np.max(np.abs(v32 - v64))) < 5e-4
