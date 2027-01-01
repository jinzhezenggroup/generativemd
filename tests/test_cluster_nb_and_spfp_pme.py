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


from _capabilities import has_cuda_gpu as _has_gpu


def _build_spce_box(
    n_side: int = 6, coul_method: str = "pme", rcut: float = 9.0
) -> gmd.System:
    n_mol = n_side**3
    n_atoms = 3 * n_mol
    a = 3.1043
    box_l = n_side * a
    r_oh = 1.0
    ang = np.deg2rad(109.47)
    hx1, hy1 = r_oh, 0.0
    hx2, hy2 = r_oh * np.cos(ang), r_oh * np.sin(ang)

    ix, iy, iz = np.meshgrid(
        np.arange(n_side), np.arange(n_side), np.arange(n_side), indexing="ij"
    )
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
    return gmd.System(
        symbols=symbols, positions=pos, box=(box_l, box_l, box_l), topology=topo
    )


@pytest.mark.skipif(
    not _has_gpu(), reason="Requires CUDA GPU and compiled libgmd_core.so"
)
@pytest.mark.parametrize("coul_method", ["pme", "dsf"])
def test_spfp_cluster8x8_spce_parity_and_graph_nve(
    coul_method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify SPFP NBNxM-Half + FP32 PME matches FP64 reference and runs stably with CUDA Graph."""
    sys_w = _build_spce_box(n_side=6, coul_method=coul_method, rcut=9.0)

    monkeypatch.setenv("GMD_NONBONDED_PRECISION", "fp64")
    with gmd.Simulation(
        sys_w,
        integrator=gmd.NVE(dt_fs=2.0),
        constraints="water",
        device="cuda",
        skin=1.2,
    ) as s64:
        e64, f64, v64 = s64.eval(compute_virial=True)

    monkeypatch.setenv("GMD_NONBONDED_PRECISION", "spfp")
    monkeypatch.setenv("GMD_TOPO_GRAPH", "1")
    with gmd.Simulation(
        sys_w,
        integrator=gmd.NVE(dt_fs=2.0),
        constraints="water",
        device="cuda",
        skin=1.2,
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


@pytest.mark.skipif(
    not _has_gpu(), reason="Requires CUDA GPU and compiled libgmd_core.so"
)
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


def _build_solvated_peptide_box(coul_method: str = "pme") -> gmd.System:
    """Build a compact solvated solute (with X-H, CH2, and CH3 RATTLE clusters) + 64 SPC/E waters."""
    base = _build_spce_box(n_side=4, coul_method=coul_method, rcut=6.0)
    assert base.topology is not None
    tp = base.topology
    n_w_atoms = base.n_atoms

    # Add a 9-atom solute molecule: C0(CH3: H1,H2,H3) - C1(CH2: H4,H5) - N2(H6)
    # placed in a corner shift with non-overlapping coords and net-zero charge.
    c0 = np.array([1.2, 1.2, 1.2])
    sol_pos = np.array(
        [
            c0 + [0.0, 0.0, 0.0],  # 0: C0 (CH3 center)
            c0 + [1.09, 0.0, 0.0],  # 1: H1
            c0 + [-0.36, 1.03, 0.0],  # 2: H2
            c0 + [-0.36, -0.51, 0.89],  # 3: H3
            c0 + [-0.50, -0.80, -1.20],  # 4: C1 (CH2 center)
            c0 + [-1.59, -0.80, -1.20],  # 5: H4
            c0 + [-0.15, -1.83, -1.20],  # 6: H5
            c0 + [-0.10, -0.20, -2.50],  # 7: N2 (NH center)
            c0 + [0.91, -0.20, -2.50],  # 8: H6
        ],
        dtype=np.float64,
    )
    sol_syms = ["C", "H", "H", "H", "C", "H", "H", "N", "H"]
    sol_q = np.array(
        [-0.18, 0.06, 0.06, 0.06, -0.12, 0.06, 0.06, -0.10, 0.10], dtype=np.float64
    )
    sol_sig = np.array(
        [3.40, 2.65, 2.65, 2.65, 3.40, 2.65, 2.65, 3.25, 2.65], dtype=np.float64
    )
    sol_eps = np.array(
        [0.0047, 0.0006, 0.0006, 0.0006, 0.0047, 0.0006, 0.0006, 0.0073, 0.0006]
    )

    # Shift water box coordinates slightly to avoid solute overlap
    box_l = float(base.cell[0, 0]) + 4.0
    pos = np.vstack([base.positions + np.array([2.5, 2.5, 2.5]), sol_pos])
    syms = list(base.symbols) + sol_syms
    q = np.concatenate([tp.charges, sol_q])
    sig = np.concatenate([tp.sigma, sol_sig])
    eps = np.concatenate([tp.epsilon, sol_eps])

    b = n_w_atoms
    sol_bonds = np.array(
        [
            [b + 0, b + 1],
            [b + 0, b + 2],
            [b + 0, b + 3],
            [b + 0, b + 4],
            [b + 4, b + 5],
            [b + 4, b + 6],
            [b + 4, b + 7],
            [b + 7, b + 8],
        ],
        dtype=np.int32,
    )
    sol_bparams = np.array(
        [
            [30.0, float(np.linalg.norm(sol_pos[1] - sol_pos[0]))],
            [30.0, float(np.linalg.norm(sol_pos[2] - sol_pos[0]))],
            [30.0, float(np.linalg.norm(sol_pos[3] - sol_pos[0]))],
            [26.0, float(np.linalg.norm(sol_pos[4] - sol_pos[0]))],
            [30.0, float(np.linalg.norm(sol_pos[5] - sol_pos[4]))],
            [30.0, float(np.linalg.norm(sol_pos[6] - sol_pos[4]))],
            [26.0, float(np.linalg.norm(sol_pos[7] - sol_pos[4]))],
            [30.0, float(np.linalg.norm(sol_pos[8] - sol_pos[7]))],
        ],
        dtype=np.float64,
    )
    sol_excl = np.vstack(
        [
            sol_bonds,
            np.array(
                [
                    [b + 1, b + 2],
                    [b + 1, b + 3],
                    [b + 2, b + 3],
                    [b + 5, b + 6],
                    [b + 0, b + 7],
                ],
                dtype=np.int32,
            ),
        ]
    )
    topo = gmd.Topology(
        bond_atoms=np.vstack([tp.bond_atoms, sol_bonds]),
        bond_params=np.vstack([tp.bond_params, sol_bparams]),
        angle_atoms=tp.angle_atoms,
        angle_params=tp.angle_params,
        enable_nonbonded=True,
        nb_rcut_ang=6.0,
        coul_method=coul_method,
        coul_alpha=0.35,
        pme_grid_spacing=1.0,
        disp_lrc=(coul_method == "pme"),
        charges=q,
        sigma=sig,
        epsilon=eps,
        excl_pairs=np.vstack([tp.excl_pairs, sol_excl]),
    )
    return gmd.System(
        symbols=syms, positions=pos, box=(box_l, box_l, box_l), topology=topo
    )


def test_system_with_hmr_conserves_mass_and_skips_water() -> None:
    """Verify System.with_hmr() shifts mass onto solute H, conserves total mass, and skips water."""
    sys_p = _build_solvated_peptide_box(coul_method="pme")
    m_before = sys_p.masses.copy()
    sys_hmr = sys_p.with_hmr(h_mass_amu=3.024)
    assert sys_hmr.masses is not None
    # Exact total mass conservation
    np.testing.assert_allclose(np.sum(sys_hmr.masses), np.sum(m_before), atol=1e-12)
    # Water atoms (first 192 atoms) must remain untouched
    np.testing.assert_allclose(sys_hmr.masses[:192], m_before[:192], atol=1e-12)
    # All 6 solute H atoms must be repartitioned to 3.024 amu
    sol_h_indices = [192 + k for k in (1, 2, 3, 5, 6, 8)]
    np.testing.assert_allclose(sys_hmr.masses[sol_h_indices], 3.024, atol=1e-12)

    # Regression check for 4.0 amu HMR on -CH3 bonded to C: C mass drops to 3.035 <= 3.5,
    # and must NOT be misclassified as H on the subsequent C-C bond!
    sys_hmr4 = sys_p.with_hmr(h_mass_amu=4.0, min_heavy_mass_amu=2.0, skip_water=True)
    np.testing.assert_allclose(
        np.sum(sys_hmr4.masses), np.sum(sys_p.masses), rtol=0.0, atol=1e-10
    )
    np.testing.assert_allclose(
        sys_hmr4.masses[192], 12.011 - 3.0 * (4.0 - 1.008), atol=1e-10
    )
    np.testing.assert_allclose(
        sys_hmr4.masses[192 + 4], 12.011 - 2.0 * (4.0 - 1.008), atol=1e-10
    )


@pytest.mark.skipif(
    not _has_gpu(), reason="Requires CUDA GPU and compiled libgmd_core.so"
)
@pytest.mark.parametrize("coul_method", ["pme", "dsf"])
def test_water_solute_decomposed_parity_split_horizon_and_nvt_graphs(
    coul_method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify W3-W3 + S-S + S-W decomposed SPFP (with r^2-indexed singularity-cancelled
    SMEM Hermite Ewald -alpha^3*Phi(alpha^2*r^2), Split-Horizon solute-only rebuilds, and
    SPFP RATTLE nb=1/2/3) matches FP64 parity and runs stably under NVE, NVT-Langevin, and
    NVT-CSVR whole-step CUDA Graphs."""
    sys_p = _build_solvated_peptide_box(coul_method=coul_method)

    monkeypatch.setenv("GMD_NONBONDED_PRECISION", "fp64")
    with gmd.Simulation(
        sys_p,
        integrator=gmd.NVE(dt_fs=2.0),
        constraints="hbonds",
        device="cuda",
        skin=0.6,
    ) as s64:
        e64, f64, v64 = s64.eval(compute_virial=True)

    monkeypatch.setenv("GMD_NONBONDED_PRECISION", "spfp")
    monkeypatch.setenv("GMD_TOPO_GRAPH", "1")
    with gmd.Simulation(
        sys_p,
        integrator=gmd.NVE(dt_fs=2.0),
        constraints="hbonds",
        device="cuda",
        skin=0.6,
    ) as s32:
        e32, f32, v32 = s32.eval(compute_virial=True)
        # Small skin=0.6 forces multiple Split-Horizon solute-only & full rebuilds!
        res_nve = s32.run(
            steps=60, warmup=10, init_temp=300.0, thermo=20, verbose=False
        )
        pos_end = s32.positions

    assert abs(e32 - e64) / sys_p.n_atoms < 1e-5
    assert float(np.sqrt(np.mean((f32 - f64) ** 2))) < 5e-5
    assert float(np.max(np.abs(v32 - v64))) / sys_p.n_atoms < 5e-5
    assert res_nve.steps_completed == 60
    assert np.isfinite(res_nve.final_pe_ev) and res_nve.nve_drift_mev_per_atom < 5.0

    # Verify SPFP RATTLE preserved all nb=1 (N-H), nb=2 (CH2), and nb=3 (CH3) bond lengths!
    b = 192
    box_l = float(sys_p.cell[0, 0])
    for u, v, r0 in [
        (b + 0, b + 1, 1.09),
        (b + 0, b + 2, 1.0911),
        (b + 4, b + 5, 1.09),
        (b + 7, b + 8, 1.01),
    ]:
        d = pos_end[v] - pos_end[u]
        d -= box_l * np.round(d / box_l)
        assert abs(float(np.linalg.norm(d)) - r0) < 2e-3

    # Verify whole-step CUDA Graph NVT-Langevin and NVT-CSVR (plus 4 fs HMR!)
    if coul_method == "pme":
        for integ in (
            gmd.Langevin(dt_fs=2.0, temp=300.0, tau_fs=100.0),
            gmd.CSVR(dt_fs=2.0, temp=300.0, tau_fs=100.0),
        ):
            with gmd.Simulation(
                sys_p, integrator=integ, constraints="hbonds", device="cuda", skin=0.8
            ) as sim_nvt:
                r_nvt = sim_nvt.run(
                    steps=40, warmup=10, init_temp=300.0, thermo=20, verbose=False
                )
                assert r_nvt.steps_completed == 40
                assert (
                    np.isfinite(r_nvt.final_pe_ev) and 50.0 < r_nvt.final_temp_k < 800.0
                )

        sys_hmr = sys_p.with_hmr(h_mass_amu=3.024)
        with gmd.Simulation(
            sys_hmr,
            integrator=gmd.Langevin(dt_fs=4.0, temp=300.0, tau_fs=100.0),
            constraints="hbonds",
            device="cuda",
            skin=0.8,
        ) as sim_hmr:
            r_hmr = sim_hmr.run(
                steps=40, warmup=10, init_temp=300.0, thermo=20, verbose=False
            )
            assert r_hmr.steps_completed == 40
            assert np.isfinite(r_hmr.final_pe_ev) and 50.0 < r_hmr.final_temp_k < 800.0


@pytest.mark.skipif(
    not _has_gpu(), reason="Requires CUDA GPU and compiled libgmd_core.so"
)
@pytest.mark.parametrize("triclinic", [False, True])
def test_canon_water_pbc_and_live_prune_parity_ortho_and_triclinic(
    triclinic: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify single-GPU canonical 13-direction periodic water-water deduplication,
    compact column-Z gap-split clustering, fused pack+live all-atom AABB pruning,
    strided 4t/atom PME spread, and concurrent FP32 PME gather match FP64 and ghost-PBC
    references for PE, forces, and 6-component virial on both orthorhombic and triclinic
    cells, and run stably under zero-recapture NPT C-rescale CUDA Graphs."""
    # n_side=12 (1,728 waters, L=37.25 A) with rcut=6.0 A & skin=1.2 A ensures
    # h_perp / (r_list_W + max_span) >= 2.0 so `canon_water_pbc = true` activates!
    sys_w = _build_spce_box(n_side=12, coul_method="pme", rcut=6.0)
    if triclinic:
        box_l = float(sys_w.cell[0, 0])
        cell_tri = np.array(
            [
                [box_l, 0.0, 0.0],
                [4.2, box_l, 0.0],
                [-3.1, 2.6, box_l],
            ],
            dtype=np.float64,
        )
        # Map orthorhombic fractional coordinates cleanly into the sheared triclinic cell
        frac = sys_w.positions / box_l
        pos_tri = frac @ cell_tri
        # Keep each rigid water molecule's internal O-H geometry exact after shearing
        o_pos = pos_tri[0::3]
        h1_rel = sys_w.positions[1::3] - sys_w.positions[0::3]
        h2_rel = sys_w.positions[2::3] - sys_w.positions[0::3]
        pos_tri[1::3] = o_pos + h1_rel
        pos_tri[2::3] = o_pos + h2_rel
        sys_w = gmd.System(
            symbols=sys_w.symbols,
            positions=pos_tri,
            cell=cell_tri,
            topology=sys_w.topology,
        )

    monkeypatch.setenv("GMD_NONBONDED_PRECISION", "fp64")
    with gmd.Simulation(
        sys_w,
        integrator=gmd.NVE(dt_fs=2.0),
        constraints="water",
        device="cuda",
        skin=1.2,
    ) as s64:
        e64, f64, v64 = s64.eval(compute_virial=True)

    # Canonical PBC + live all-atom AABB pruning (default fast path)
    monkeypatch.setenv("GMD_NONBONDED_PRECISION", "spfp")
    monkeypatch.setenv("GMD_WATER_CANON_PBC", "1")
    monkeypatch.setenv("GMD_LIVE_PRUNE", "1")
    monkeypatch.setenv("GMD_TOPO_GRAPH", "1")
    with gmd.Simulation(
        sys_w,
        integrator=gmd.CRescale(
            dt_fs=2.0,
            temp=300.0,
            tau_fs=100.0,
            press_bar=1.0,
            tau_p_fs=1000.0,
            compressibility=5e-5,
            coupling="isotropic",
        ),
        constraints="water",
        device="cuda",
        skin=1.2,
    ) as s_canon:
        ec, fc, vc = s_canon.eval(compute_virial=True)
        r_npt = s_canon.run(
            steps=40, warmup=10, init_temp=300.0, thermo=10, verbose=False
        )

    # Ghost-PBC without live pruning (control path)
    monkeypatch.setenv("GMD_WATER_CANON_PBC", "0")
    monkeypatch.setenv("GMD_LIVE_PRUNE", "0")
    with gmd.Simulation(
        sys_w,
        integrator=gmd.NVE(dt_fs=2.0),
        constraints="water",
        device="cuda",
        skin=1.2,
    ) as s_ghost:
        eg, fg, vg = s_ghost.eval(compute_virial=True)

    assert abs(ec - e64) / sys_w.n_atoms < 1e-5
    assert float(np.sqrt(np.mean((fc - f64) ** 2))) < 3e-5
    assert float(np.max(np.abs(vc - v64))) / sys_w.n_atoms < 5e-5
    assert abs(ec - eg) / sys_w.n_atoms < 1e-5
    assert float(np.sqrt(np.mean((fc - fg) ** 2))) < 2e-5
    assert float(np.max(np.abs(vc - vg))) / sys_w.n_atoms < 5e-5
    assert r_npt.steps_completed == 40
    assert np.isfinite(r_npt.final_pe_ev) and 50.0 < r_npt.final_temp_k < 800.0


@pytest.mark.skipif(
    not _has_gpu(), reason="Requires CUDA GPU and compiled libgmd_core.so"
)
def test_solvated_spfp_bonded_canon_sw_and_live_prune_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify SPFP harmonic_bonds/angles + periodic_dihedrals sharing d_f_f32 alongside
    canonical S-W/W3-W3 PBC and live AABB pruning match FP64 for PE, forces, and virial,
    and run stably under NPT C-rescale with Split-Horizon rebuilds."""
    # Large water box (L=37.25 A, rcut=6.0 A) + embedded 4-atom dihedral chain so
    # canon_water_pbc, live_prune, SPFP bonded kernels, and concurrent PME gather ALL run!
    sys_w = _build_spce_box(n_side=12, coul_method="pme", rcut=6.0)
    box_l = float(sys_w.cell[0, 0])
    sol_pos = np.array(
        [
            [18.00, 18.00, 18.00],
            [19.52, 18.10, 18.05],
            [20.20, 19.40, 18.45],
            [21.65, 19.55, 18.95],
        ],
        dtype=np.float64,
    )
    # Remove any waters clashing with the embedded solute chain
    w_pos = sys_w.positions.reshape(-1, 3, 3)
    o_pos = w_pos[:, 0, :]
    d2 = np.sum((o_pos[:, None, :] - sol_pos[None, :, :]) ** 2, axis=2)
    keep_w = np.all(d2 > 2.9**2, axis=1)
    kept_w = w_pos[keep_w]
    n_wat = len(kept_w)
    n_wat_atoms = 3 * n_wat
    pos = np.vstack([kept_w.reshape(-1, 3), sol_pos])
    syms = ["O", "H", "H"] * n_wat + ["C", "C", "C", "C"]

    q = np.empty(n_wat_atoms + 4, dtype=np.float64)
    q[:n_wat_atoms:3] = -0.8476
    q[1:n_wat_atoms:3] = +0.4238
    q[2:n_wat_atoms:3] = +0.4238
    q[n_wat_atoms:] = [0.25, -0.25, 0.18, -0.18]
    sig = np.zeros(n_wat_atoms + 4, dtype=np.float64)
    eps = np.zeros(n_wat_atoms + 4, dtype=np.float64)
    sig[:n_wat_atoms:3] = 3.16557
    eps[:n_wat_atoms:3] = 0.00673879
    sig[n_wat_atoms:] = 3.40
    eps[n_wat_atoms:] = 0.0045

    m = np.arange(n_wat, dtype=np.int32)
    o_idx, h1_idx, h2_idx = 3 * m, 3 * m + 1, 3 * m + 2
    w_bonds = np.empty((2 * n_wat, 2), dtype=np.int32)
    w_bonds[0::2, 0], w_bonds[0::2, 1] = o_idx, h1_idx
    w_bonds[1::2, 0], w_bonds[1::2, 1] = o_idx, h2_idx
    w_bparams = np.column_stack([np.full(2 * n_wat, 20.0), np.full(2 * n_wat, 1.0)])
    w_angles = np.stack([h1_idx, o_idx, h2_idx], axis=1)
    w_aparams = np.column_stack(
        [np.full(n_wat, 3.0), np.full(n_wat, np.deg2rad(109.47))]
    )
    w_excl = np.vstack([w_bonds, np.stack([h1_idx, h2_idx], axis=1)])

    b = n_wat_atoms
    s_bonds = np.array([[b, b + 1], [b + 1, b + 2], [b + 2, b + 3]], dtype=np.int32)
    s_bparams = np.array([[14.0, 1.52], [14.0, 1.52], [14.0, 1.52]], dtype=np.float64)
    s_angles = np.array([[b, b + 1, b + 2], [b + 1, b + 2, b + 3]], dtype=np.int32)
    s_aparams = np.array([[3.5, 1.92], [3.5, 1.92]], dtype=np.float64)
    s_dihs = np.array([[b, b + 1, b + 2, b + 3]], dtype=np.int32)
    s_dparams = np.array([[0.20, 3.0, 0.35]], dtype=np.float64)
    s_p14 = np.array([[b, b + 3]], dtype=np.int32)
    s_p14s = np.array([[0.5, 1.0 / 1.2]], dtype=np.float64)
    s_excl = np.vstack([s_bonds, [[b, b + 2], [b + 1, b + 3], [b, b + 3]]]).astype(
        np.int32
    )

    topo = gmd.Topology(
        bond_atoms=np.vstack([w_bonds, s_bonds]),
        bond_params=np.vstack([w_bparams, s_bparams]),
        angle_atoms=np.vstack([w_angles, s_angles]),
        angle_params=np.vstack([w_aparams, s_aparams]),
        dihedral_atoms=s_dihs,
        dihedral_params=s_dparams,
        pairs14_atoms=s_p14,
        pairs14_scales=s_p14s,
        enable_nonbonded=True,
        nb_rcut_ang=6.0,
        coul_method="pme",
        coul_alpha=0.35,
        pme_grid_spacing=1.2,
        disp_lrc=False,
        charges=q,
        sigma=sig,
        epsilon=eps,
        excl_pairs=np.vstack([w_excl, s_excl]),
    )
    sys_s = gmd.System(
        symbols=syms, positions=pos, box=(box_l, box_l, box_l), topology=topo
    )

    monkeypatch.setenv("GMD_NONBONDED_PRECISION", "fp64")
    with gmd.Simulation(
        sys_s,
        integrator=gmd.NVE(dt_fs=2.0),
        constraints="water",
        device="cuda",
        skin=1.2,
    ) as s64:
        e64, f64, v64 = s64.eval(compute_virial=True)

    monkeypatch.setenv("GMD_NONBONDED_PRECISION", "spfp")
    monkeypatch.setenv("GMD_WATER_CANON_PBC", "1")
    monkeypatch.setenv("GMD_LIVE_PRUNE", "1")
    monkeypatch.setenv("GMD_TOPO_GRAPH", "1")
    with gmd.Simulation(
        sys_s,
        integrator=gmd.CRescale(
            dt_fs=2.0,
            temp=300.0,
            tau_fs=100.0,
            press_bar=1.0,
            tau_p_fs=1000.0,
            compressibility=5e-5,
            coupling="isotropic",
        ),
        constraints="water",
        device="cuda",
        skin=0.8,
    ) as s32:
        e32, f32, v32 = s32.eval(compute_virial=True)
        r_npt = s32.run(steps=40, warmup=10, init_temp=300.0, thermo=10, verbose=False)

    assert abs(e32 - e64) / sys_s.n_atoms < 1e-5
    assert float(np.sqrt(np.mean((f32 - f64) ** 2))) < 3e-5
    assert float(np.max(np.abs(v32 - v64))) / sys_s.n_atoms < 5e-5
    assert r_npt.steps_completed == 40
    assert np.isfinite(r_npt.final_pe_ev) and 50.0 < r_npt.final_temp_k < 800.0
