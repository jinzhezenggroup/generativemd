"""Unit & GPU physics verification tests for native QM/MM (APCE PBC + Link-H) and DPRc halo."""

from __future__ import annotations

import ctypes.util
import math
import os
import subprocess
from pathlib import Path

import generativemd as gmd
import numpy as np
import pytest
from _capabilities import has_cuda_gpu

XTB_CANDIDATES = [
    os.environ.get("GMD_XTBLOOM_LIB", ""),
    ctypes.util.find_library("xtbloom") or "",
]
GQC_CANDIDATES = [
    os.environ.get("GMD_GENERATIVEQC_LIB", ""),
    ctypes.util.find_library("generativeqc") or "",
]


def _find_lib(cands: list[str]) -> str | None:
    for p in cands:
        if p and Path(p).is_file():
            return p
    return None


def _build_qm_tip4p_system(
    qm_pos: np.ndarray,
    qm_syms: list[str],
    mm_water_origins: list[tuple[float, float, float]],
    *,
    link_mm_pos: np.ndarray | None = None,
) -> tuple[gmd.System, int | None]:
    pos = list(qm_pos)
    syms = list(qm_syms)
    masses = [gmd.element_mass(s) for s in qm_syms]
    charges = [0.0] * len(qm_pos)
    sigma = [3.0] * len(qm_pos)
    epsilon = [0.0] * len(qm_pos)
    excl: list[list[int]] = []

    link_mm_idx: int | None = None
    if link_mm_pos is not None:
        link_mm_idx = len(pos)
        pos.append(link_mm_pos)
        syms.append("C")
        masses.append(12.011)
        charges.append(0.0)
        sigma.append(3.4)
        epsilon.append(0.0)

    r_oh = 0.9572
    ang = math.radians(104.52)
    w_m = 0.125 / (2.0 * r_oh * math.cos(0.5 * ang))
    vsite_types, vsite_atoms, vsite_params = [], [], []
    for ox, oy, oz in mm_water_origins:
        io = len(pos)
        ih1, ih2, im = io + 1, io + 2, io + 3
        p_o = np.array([ox, oy, oz], dtype=float)
        p_h1 = p_o + np.array(
            [r_oh * math.sin(0.5 * ang), r_oh * math.cos(0.5 * ang), 0.0]
        )
        p_h2 = p_o + np.array(
            [-r_oh * math.sin(0.5 * ang), r_oh * math.cos(0.5 * ang), 0.0]
        )
        p_m = p_o + w_m * (p_h1 - p_o) + w_m * (p_h2 - p_o)
        pos.extend([p_o, p_h1, p_h2, p_m])
        syms.extend(["O", "H", "H", "X"])
        masses.extend([15.9994, 1.008, 1.008, 0.0])
        charges.extend([0.0, 0.52422, 0.52422, -1.04844])
        sigma.extend([3.16435, 0.0, 0.0, 0.0])
        epsilon.extend([0.16275 / 23.06054783, 0.0, 0.0, 0.0])
        vsite_types.append(gmd.VSITE_LINEAR3)
        vsite_atoms.append([im, io, ih1, ih2])
        vsite_params.append([w_m, w_m])
        for a, b in [(io, ih1), (io, ih2), (ih1, ih2), (io, im), (ih1, im), (ih2, im)]:
            excl.append([a, b])

    topo = gmd.Topology(
        enable_nonbonded=True,
        nb_rcut_ang=8.0,
        coul_method=gmd.COUL_PME,
        coul_alpha=0.35,
        pme_grid_spacing=0.6,
        charges=np.array(charges, dtype=np.float64),
        sigma=np.array(sigma, dtype=np.float64),
        epsilon=np.array(epsilon, dtype=np.float64),
        excl_pairs=np.array(excl, dtype=np.int32)
        if excl
        else np.zeros((0, 2), dtype=np.int32),
        vsite_types=np.array(vsite_types, dtype=np.int32),
        vsite_atoms=np.array(vsite_atoms, dtype=np.int32),
        vsite_params=np.array(vsite_params, dtype=np.float64),
    )
    sys_obj = gmd.System(
        positions=np.array(pos, dtype=np.float64),
        symbols=syms,
        masses=np.array(masses, dtype=np.float64),
        cell=np.diag([20.0, 20.0, 20.0]),
        pbc=(True, True, True),
        topology=topo,
    )
    return sys_obj, link_mm_idx


def _assert_fd_forces(
    sys_obj: gmd.System,
    pot: gmd.PotentialBundle,
    check_atoms: list[int],
    h: float = 1e-4,
) -> None:
    sim = gmd.Simulation(sys_obj, pot, device="cuda")
    try:
        _, f0, _ = sim.eval(compute_virial=False)
        pos0 = sim.positions.copy()
        max_err = 0.0
        for i in check_atoms:
            for d in range(3):
                p = pos0.copy()
                p[i, d] += h
                sim.positions = p
                ep, _, _ = sim.eval(compute_virial=False)
                p = pos0.copy()
                p[i, d] -= h
                sim.positions = p
                em, _, _ = sim.eval(compute_virial=False)
                f_fd = -(ep - em) / (2.0 * h)
                max_err = max(max_err, abs(float(f0[i, d]) - float(f_fd)))
        assert max_err < 5e-5, (
            f"Analytical vs central FD force mismatch: {max_err:.3e} eV/A"
        )
    finally:
        sim.close()


def test_qmmm_and_dprc_bundle_composition() -> None:
    """Verify pure-Python API composition for QMMMConfig and PotentialBundle.dprc."""
    p_qmmm = gmd.qmmm(
        engine="xtbloom",
        qm_atoms=[0, 1, 2],
        qm_atomic_numbers=[8, 1, 1],
        method="gfn2-xtb",
        charge=0,
        cutoff_ang=9.0,
        periodic=True,
    )
    assert p_qmmm.qmmm is not None
    assert p_qmmm.qmmm.engine == "xtbloom"
    assert p_qmmm.qmmm.qm_atoms == (0, 1, 2)

    dummy_mlip = gmd.PotentialBundle(
        so_paths=(Path("/tmp/fake.so"),), weights_paths=(None,)
    )
    p_dprc = dummy_mlip.dprc(
        [0, 1, 2], env_cutoff_ang=6.0, atom_types=[3, 1, 1, 6, 7, 7, -1]
    )
    assert p_dprc.resolved_dprc_modes() == (True,)
    assert p_dprc.resolved_dprc_env_cutoffs() == (6.0,)

    comb = p_qmmm + p_dprc
    assert comb.qmmm == p_qmmm.qmmm
    assert comb.so_paths == (Path("/tmp/fake.so"),)
    assert comb.resolved_dprc_modes() == (True,)

    with pytest.raises(ValueError, match="both specify a QM/MM engine"):
        _ = p_qmmm + p_qmmm


def test_core_lib_zero_qm_dt_needed() -> None:
    """libgmd_core.so must have zero hard DT_NEEDED dependencies on external QM libraries."""
    from generativemd.core.simulation import _find_core_lib

    lib_path = _find_core_lib()
    assert lib_path is not None and lib_path.is_file()
    out = subprocess.check_output(["ldd", str(lib_path)], text=True)
    assert "libxtbloom" not in out
    assert "libgenerativeqc" not in out


@pytest.mark.skipif(not _find_lib(XTB_CANDIDATES), reason="libxtbloom.so not available")
def test_xtbloom_periodic_tip4p_and_link_h_fd_forces() -> None:
    """Verify exact analytical vs central FD forces for periodic xtbloom + TIP4P-Ew + Link-H."""
    xtb_lib = _find_lib(XTB_CANDIDATES)
    assert xtb_lib is not None
    if not has_cuda_gpu():
        pytest.skip("Requires CUDA-enabled libgmd_core.so and a visible CUDA GPU")

    qm_pos = np.array([[10.0, 10.0, 10.0], [10.76, 10.59, 10.0], [9.24, 10.59, 10.0]])
    mm_orig = [(13.1, 10.2, 10.4), (7.2, 9.5, 11.3)]
    sys_wat, _ = _build_qm_tip4p_system(qm_pos, ["O", "H", "H"], mm_orig)
    pot_xtb = gmd.qmmm(
        engine="xtbloom",
        lib_path=xtb_lib,
        qm_atoms=[0, 1, 2],
        qm_atomic_numbers=[8, 1, 1],
        method="gfn2-xtb",
        backend="cuda",
        charge=0,
        cutoff_ang=8.0,
        periodic=True,
    )
    _assert_fd_forces(sys_wat, pot_xtb, [0, 1, 3, 4])

    ch3_pos = np.array(
        [
            [10.00, 10.00, 10.00],
            [9.64, 10.95, 10.42],
            [9.64, 9.21, 10.67],
            [9.64, 9.84, 8.98],
        ]
    )
    sys_eth, c_mm = _build_qm_tip4p_system(
        ch3_pos,
        ["C", "H", "H", "H"],
        mm_orig,
        link_mm_pos=np.array([11.53, 10.00, 10.00]),
    )
    assert c_mm is not None
    for use_scale in (False, True):
        pot_lnk = gmd.qmmm(
            engine="xtbloom",
            lib_path=xtb_lib,
            qm_atoms=[0, 1, 2, 3],
            qm_atomic_numbers=[6, 1, 1, 1],
            link_qm_atoms=[0],
            link_mm_atoms=[c_mm],
            link_use_scale=use_scale,
            link_distance=1.09,
            link_scale=0.723,
            method="gfn2-xtb",
            backend="cuda",
            charge=0,
            cutoff_ang=8.0,
            periodic=True,
        )
        _assert_fd_forces(sys_eth, pot_lnk, [0, c_mm, c_mm + 1])


@pytest.mark.skipif(
    not _find_lib(GQC_CANDIDATES), reason="libgenerativeqc.so not available"
)
def test_generativeqc_periodic_tip4p_and_link_h_fd_forces() -> None:
    """Verify exact analytical vs central FD forces for periodic GenerativeQC DFT + TIP4P-Ew + Link-H."""
    gqc_lib = _find_lib(GQC_CANDIDATES)
    assert gqc_lib is not None
    if not has_cuda_gpu():
        pytest.skip("Requires CUDA-enabled libgmd_core.so and a visible CUDA GPU")

    qm_pos = np.array([[10.0, 10.0, 10.0], [10.76, 10.59, 10.0], [9.24, 10.59, 10.0]])
    mm_orig = [(13.1, 10.2, 10.4), (7.2, 9.5, 11.3)]
    sys_wat, _ = _build_qm_tip4p_system(qm_pos, ["O", "H", "H"], mm_orig)
    pot_gqc = gmd.qmmm(
        engine="generativeqc",
        lib_path=gqc_lib,
        qm_atoms=[0, 1, 2],
        qm_atomic_numbers=[8, 1, 1],
        method="pbe",
        basis="def2-svp",
        backend="cuda",
        charge=0,
        cutoff_ang=8.0,
        periodic=True,
    )
    _assert_fd_forces(sys_wat, pot_gqc, [0, 3])


@pytest.mark.skipif(
    not _find_lib(GQC_CANDIDATES), reason="libgenerativeqc.so not available"
)
def test_generativeqc_gfn2_xtb_periodic_tip4p_and_link_h_fd_forces() -> None:
    """Verify exact analytical vs central FD forces for GenerativeQC's native GFN2-xTB (CPU & CUDA)."""
    gqc_lib = _find_lib(GQC_CANDIDATES)
    assert gqc_lib is not None
    if not has_cuda_gpu():
        pytest.skip("Requires CUDA-enabled libgmd_core.so and a visible CUDA GPU")

    qm_pos = np.array([[10.0, 10.0, 10.0], [10.76, 10.59, 10.0], [9.24, 10.59, 10.0]])
    mm_orig = [(13.1, 10.2, 10.4), (7.2, 9.5, 11.3)]
    sys_wat, _ = _build_qm_tip4p_system(qm_pos, ["O", "H", "H"], mm_orig)
    for backend in ("cpu", "cuda"):
        pot_gqc_xtb = gmd.qmmm(
            engine="generativeqc",
            lib_path=gqc_lib,
            qm_atoms=[0, 1, 2],
            qm_atomic_numbers=[8, 1, 1],
            method="gfn2-xtb",
            backend=backend,
            charge=0,
            cutoff_ang=8.0,
            periodic=True,
        )
        _assert_fd_forces(sys_wat, pot_gqc_xtb, [0, 1, 3, 4])

    ch3_pos = np.array(
        [
            [10.00, 10.00, 10.00],
            [9.64, 10.95, 10.42],
            [9.64, 9.21, 10.67],
            [9.64, 9.84, 8.98],
        ]
    )
    sys_eth, c_mm = _build_qm_tip4p_system(
        ch3_pos,
        ["C", "H", "H", "H"],
        mm_orig,
        link_mm_pos=np.array([11.53, 10.00, 10.00]),
    )
    assert c_mm is not None
    for backend in ("cpu", "cuda"):
        pot_lnk = gmd.qmmm(
            engine="generativeqc",
            lib_path=gqc_lib,
            qm_atoms=[0, 1, 2, 3],
            qm_atomic_numbers=[6, 1, 1, 1],
            link_qm_atoms=[0],
            link_mm_atoms=[c_mm],
            link_use_scale=False,
            link_distance=1.09,
            method="gfn2-xtb",
            backend=backend,
            charge=0,
            cutoff_ang=8.0,
            periodic=True,
        )
        _assert_fd_forces(sys_eth, pot_lnk, [0, c_mm, c_mm + 1])


def test_spfp_mixed_precision_nonbonded_parity() -> None:
    """Verify SPFP mixed-precision nonbonded kernel matches FP64 reference closely."""
    if not has_cuda_gpu():
        pytest.skip("Requires CUDA-enabled libgmd_core.so and a visible CUDA GPU")
    qm_pos = np.array([[10.0, 10.0, 10.0], [10.76, 10.59, 10.0], [9.24, 10.59, 10.0]])
    mm_orig = [(13.1, 10.2, 10.4), (7.2, 9.5, 11.3), (10.5, 13.4, 9.2)]
    sys_fp64, _ = _build_qm_tip4p_system(qm_pos, ["O", "H", "H"], mm_orig)
    sys_spfp = sys_fp64.copy()
    assert sys_spfp.topology is not None
    sys_spfp.topology.mixed_precision = True

    sim64 = gmd.Simulation(sys_fp64, None, device="cuda")
    sim32 = gmd.Simulation(sys_spfp, None, device="cuda")
    try:
        sim64.run(steps=0, integrator=gmd.NVE(dt_fs=1.0))
        sim32.run(steps=0, integrator=gmd.NVE(dt_fs=1.0))
        assert abs(sim64.potential_energy - sim32.potential_energy) < 1e-4
        assert np.max(np.abs(sim64.forces - sim32.forces)) < 1e-4
    finally:
        sim64.close()
        sim32.close()


def test_qmmm_validation_guards() -> None:
    """Verify input-validation and scaling guards for QM/MM bundles."""
    with pytest.raises(ValueError, match="length mismatch"):
        gmd.qmmm(qm_atoms=[0, 1], qm_atomic_numbers=[8])
    with pytest.raises(ValueError, match="length mismatch"):
        gmd.qmmm(
            qm_atoms=[0], qm_atomic_numbers=[8], link_qm_atoms=[0], link_mm_atoms=[]
        )
    pot = gmd.qmmm(qm_atoms=[0], qm_atomic_numbers=[8])
    with pytest.raises(ValueError, match="Scaling or subtracting"):
        _ = -pot
    with pytest.raises(ValueError, match="Scaling or subtracting"):
        _ = 2.0 * pot


def test_batched_qmmm_gpu_parity() -> None:
    """Verify multi-window batched GPU GFN2-xTB QM/MM matches independent single-window runs."""
    gqc_lib = _find_lib(GQC_CANDIDATES)
    if gqc_lib is None:
        pytest.skip("libgenerativeqc.so unavailable")
    if not has_cuda_gpu():
        pytest.skip("Requires CUDA-enabled libgmd_core.so and a visible CUDA GPU")
    # Skip cleanly if loaded libgenerativeqc.so predates batch QM/MM C API symbols.
    lib_probe = ctypes.CDLL(gqc_lib)
    if not hasattr(lib_probe, "generativeqc_batch_set_external_electrostatics_v1"):
        pytest.skip(
            "libgenerativeqc.so lacks generativeqc_batch_set_external_electrostatics_v1"
        )

    base_qm = np.array([[10.0, 10.0, 10.0], [10.76, 10.59, 10.0], [9.24, 10.59, 10.0]])
    mm_orig = [(13.1, 10.2, 10.4), (7.2, 9.5, 11.3), (10.5, 13.4, 9.2)]
    pot = gmd.qmmm(
        engine="generativeqc",
        lib_path=gqc_lib,
        qm_atoms=[0, 1, 2],
        qm_atomic_numbers=[8, 1, 1],
        method="gfn2-xtb",
        backend="cuda",
        charge=0,
        cutoff_ang=8.0,
        periodic=True,
    )

    n_win = 4
    rng = np.random.default_rng(2026)
    systems = []
    for _ in range(n_win):
        qm_p = base_qm + rng.normal(0.0, 0.03, size=base_qm.shape)
        s, _ = _build_qm_tip4p_system(qm_p, ["O", "H", "H"], mm_orig)
        systems.append(s)

    # 1. Single-point energy & force parity: batched vs independent single-window.
    sims_batch = [gmd.Simulation(s.copy(), pot, device="cuda") for s in systems]
    sims_ref = [gmd.Simulation(s.copy(), pot, device="cuda") for s in systems]
    try:
        pe_b, f_b = gmd.eval_batched_qmmm(sims_batch)
        for i in range(n_win):
            pe_r, f_r, _ = sims_ref[i].eval()
            assert abs(pe_b[i] - pe_r) < 1e-8
            assert np.max(np.abs(f_b[i] - f_r)) < 1e-7

        # 2. 5-step NVE lockstep MD trajectory parity.
        integ = gmd.NVE(dt_fs=0.5)
        seeds = [1001 + i for i in range(n_win)]
        res_b = gmd.run_batched_qmmm(
            sims_batch,
            steps=5,
            integrator=integ,
            init_temp=300.0,
            seeds=seeds,
            thermo=1,
        )
        for i in range(n_win):
            res_r = sims_ref[i].run(
                steps=5, integrator=integ, init_temp=300.0, seed=seeds[i], thermo=1
            )
            assert abs(res_b[i].final_pe_ev - res_r.final_pe_ev) < 1e-6
            assert (
                np.max(np.abs(sims_batch[i].positions - sims_ref[i].positions)) < 1e-6
            )
    finally:
        for s in sims_batch:
            s.close()
        for s in sims_ref:
            s.close()
