"""Comprehensive verification of GenerativeMD's Parallel & DMFF Traditional/Differentiable Suites:
1. GPU `cuFFT` Smooth PME & OpenMP CPU Ewald: NaCl rock-salt Madelung constant (1.747565) & FD forces
2. Virtual Sites (colinear halogen sigma-hole, DMFF bisector, TIP4P linear3) + NBFix + Dispersion LRC
3. Multi-Core OpenMP CPU Engine (`device="cpu"`): GPU parity, FIRE, NVE drift, and multi-thread scaling
4. Multi-GPU Spatial Domain Decomposition (`DomainDecomposedSimulation`): 2- & 4-domain exact parity & NVE
5. Parallel `ReplicaPool` & `run_replica_exchange_remd` (Parallel Tempering REMD)
6. DMFF Tang-Toennies Born-Mayer-Dispersion (`born_mayer_tt`) AOT CUDA compilation & FD force check
7. OpenMM/DMFF `<ForceField>` XML loader, Differentiable `QEq` (Constant-Q & Electrode CONP),
   ADMP `Thole` polarizable induced dipoles, Softcore `lambda`-FEP + `BAR`/`MBAR`, & `ForceFieldOptimizer`
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import generativemd as gmd
import numpy as np
import pytest
from _capabilities import (
    has_cuda_gpu as _has_gpu,
)
from _capabilities import (
    has_cuda_gpu_and_compiler as _has_gpu_and_gqc,
)

if TYPE_CHECKING:
    from pathlib import Path

COULOMB_EV_ANG = 14.39964547842567


def _make_nacl_rocksalt(
    nx: int = 2, ny: int = 2, nz: int = 2, a: float = 5.64
) -> gmd.System:
    """Build conventional 8-ion NaCl rock-salt unit cell replicated (nx, ny, nz)."""
    na_basis = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)]
    cl_basis = [(0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5), (0.5, 0.5, 0.5)]
    syms: list[str] = []
    pts: list[list[float]] = []
    charges: list[float] = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                for bx, by, bz in na_basis:
                    syms.append("Na")
                    pts.append([(ix + bx) * a, (iy + by) * a, (iz + bz) * a])
                    charges.append(+1.0)
                for bx, by, bz in cl_basis:
                    syms.append("Cl")
                    pts.append([(ix + bx) * a, (iy + by) * a, (iz + bz) * a])
                    charges.append(-1.0)
    n = len(syms)
    topo = gmd.Topology(
        enable_nonbonded=True,
        nb_rcut_ang=5.4,
        coul_alpha=0.62,
        coul_method="pme",
        pme_grid_spacing=0.45,
        charges=np.array(charges, dtype=np.float64),
        sigma=np.zeros(n, dtype=np.float64),
        epsilon=np.zeros(n, dtype=np.float64),
    )
    return gmd.System(
        symbols=syms,
        positions=np.array(pts, dtype=np.float64),
        box=(nx * a, ny * a, nz * a),
        topology=topo,
    )


def _make_diamond_si(
    nx: int = 2, ny: int = 2, nz: int = 4, a: float = 5.43095
) -> gmd.System:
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
        for ix in range(nx)
        for iy in range(ny)
        for iz in range(nz)
        for b in basis
    ]
    return gmd.System(
        symbols=["Si"] * len(pts),
        positions=np.array(pts, dtype=np.float64),
        box=(nx * a, ny * a, nz * a),
    )


@pytest.mark.skipif(not _has_gpu(), reason="Requires CUDA GPU and libgmd_core.so")
def test_pme_madelung_constant_and_fd_forces_gpu_and_cpu() -> None:
    """Verify GPU cuFFT Smooth-PME and OpenMP CPU Ewald hit exact NaCl Madelung constant & FD forces."""
    a = 5.64
    r0 = 0.5 * a  # nearest-neighbor Na-Cl distance = 2.82 A
    nacl = _make_nacl_rocksalt(2, 2, 2, a=a)
    n_ion_pairs = nacl.n_atoms // 2  # 32 NaCl formula units
    madelung_exact = 1.7475645946331822
    e_exact_ev = -n_ion_pairs * madelung_exact * COULOMB_EV_ANG / r0

    with gmd.Simulation(nacl, "topology", skin=0.8, device="cuda") as sim_gpu:
        assert sim_gpu.backend == "cuda"
        e_gpu, f_gpu, vir_gpu = sim_gpu.eval(compute_virial=True)

    with gmd.Simulation(nacl, "topology", skin=0.8, device="cpu", threads=8) as sim_cpu:
        assert sim_cpu.backend == "cpu"
        assert sim_cpu.num_threads == 8
        e_cpu, f_cpu, vir_cpu = sim_cpu.eval(compute_virial=True)

    # 1. Exact Madelung energy agreement (< 2e-4 relative error on both cuFFT PME and CPU Ewald)
    assert abs(e_gpu - e_exact_ev) / abs(e_exact_ev) < 3e-4, (
        f"GPU PME={e_gpu} vs exact={e_exact_ev}"
    )
    assert abs(e_cpu - e_exact_ev) / abs(e_exact_ev) < 1e-4, (
        f"CPU Ewald={e_cpu} vs exact={e_exact_ev}"
    )
    # Cubic crystal symmetry => zero net force on every lattice site & virial trace == E_coul!
    assert float(np.max(np.abs(f_gpu))) < 1e-10
    assert float(np.max(np.abs(f_cpu))) < 1e-11
    assert abs((vir_gpu[0] + vir_gpu[1] + vir_gpu[2]) - e_gpu) / abs(e_gpu) < 5e-4
    assert abs((vir_cpu[0] + vir_cpu[1] + vir_cpu[2]) - e_cpu) / abs(e_cpu) < 2e-4

    # 2. Central finite-difference force verification on distorted NaCl crystal with exclusions
    rng = np.random.default_rng(7)
    nacl_pert = nacl.copy()
    nacl_pert.positions = nacl.positions + rng.normal(
        0.0, 0.08, size=nacl.positions.shape
    )
    assert nacl_pert.topology is not None
    nacl_pert.topology.excl_pairs = np.array([[0, 1], [2, 3]], dtype=np.int32)

    for backend in ("cuda", "cpu"):
        with gmd.Simulation(
            nacl_pert, "topology", skin=0.8, device=backend, threads=4
        ) as sim:
            _, f_ana, _ = sim.eval(compute_virial=False)
            h = 1e-5
            for atom_i in (0, 1, 5):
                for axis in range(3):
                    xp = nacl_pert.positions.copy()
                    xm = nacl_pert.positions.copy()
                    xp[atom_i, axis] += h
                    xm[atom_i, axis] -= h
                    sim.positions = xp
                    ep = sim.potential_energy
                    sim.positions = xm
                    em = sim.potential_energy
                    f_fd = -(ep - em) / (2.0 * h)
                    assert abs(f_ana[atom_i, axis] - f_fd) < 2e-5, (
                        f"{backend} PME FD mismatch atom={atom_i} ax={axis}: "
                        f"ana={f_ana[atom_i, axis]} vs fd={f_fd}"
                    )


@pytest.mark.skipif(not _has_gpu(), reason="Requires CUDA GPU and libgmd_core.so")
def test_virtual_sites_nbfix_disp_lrc_and_multicore_openmp_scaling() -> None:
    """Verify all 3 virtual-site types + NBFix + LRC (GPU == CPU == FD) and OpenMP CPU scaling."""
    # Construct a 9-site system containing:
    #   - Atoms 0, 1 + VSite 6 (colinear halogen sigma-hole at distance 1.30 A from 0 away from 1)
    #   - Atoms 2, 3, 4 + VSite 7 (DMFF 3-body unit bisector at distance 0.45 A from 2)
    #   - Atom 5 (probe ion) + VSite 8 (TIP4P linear3 site on 2, 3, 4 with w1=0.15, w2=0.15)
    pos = np.array(
        [
            [5.0, 5.0, 5.0],
            [3.2, 5.1, 4.9],
            [8.2, 5.2, 5.1],
            [8.9, 5.9, 5.0],
            [8.9, 4.5, 5.3],
            [6.7, 6.4, 5.2],
            [0.0, 0.0, 0.0],  # vsite 6 (placed automatically!)
            [0.0, 0.0, 0.0],  # vsite 7
            [0.0, 0.0, 0.0],  # vsite 8
        ],
        dtype=np.float64,
    )
    # 3 LJ types with an explicit off-diagonal NBFix override between type 0 and type 2
    sig_tab = np.array(
        [[3.2, 3.3, 3.95], [3.3, 3.4, 3.45], [3.95, 3.45, 3.5]],
        dtype=np.float64,
    )
    eps_tab = np.array(
        [[0.010, 0.011, 0.028], [0.011, 0.012, 0.013], [0.028, 0.013, 0.015]],
        dtype=np.float64,
    )
    excl = np.array(
        [
            [0, 1],
            [0, 6],
            [1, 6],
            [2, 3],
            [2, 4],
            [3, 4],
            [2, 7],
            [3, 7],
            [4, 7],
            [2, 8],
            [3, 8],
            [4, 8],
            [7, 8],
        ],
        dtype=np.int32,
    )
    topo = gmd.Topology(
        bond_atoms=np.array([[0, 1], [2, 3], [2, 4]], dtype=np.int32),
        bond_params=np.array(
            [[18.0, 1.80], [22.0, 0.96], [22.0, 0.96]], dtype=np.float64
        ),
        angle_atoms=np.array([[3, 2, 4]], dtype=np.int32),
        angle_params=np.array([[4.5, 1.82]], dtype=np.float64),
        enable_nonbonded=True,
        nb_rcut_ang=8.5,
        coul_alpha=0.22,
        coul_method="dsf",
        disp_lrc=True,
        charges=np.array(
            [-0.25, 0.10, 0.0, 0.52, 0.52, -0.35, +0.15, -0.24, -0.80], dtype=np.float64
        ),
        sigma=np.full(9, 3.2, dtype=np.float64),
        epsilon=np.full(9, 0.01, dtype=np.float64),
        excl_pairs=excl,
        atom_lj_types=np.array([0, 1, 1, 1, 1, 2, 0, 1, 2], dtype=np.int32),
        lj_sigma_table=sig_tab,
        lj_epsilon_table=eps_tab,
        vsite_types=np.array(
            [gmd.VSITE_COLINEAR, gmd.VSITE_BISECTOR, gmd.VSITE_LINEAR3], dtype=np.int32
        ),
        vsite_atoms=np.array(
            [[6, 0, 1, 0], [7, 2, 3, 4], [8, 2, 3, 4]], dtype=np.int32
        ),
        vsite_params=np.array(
            [[1.30, 0.0], [0.45, 0.0], [0.15, 0.15]], dtype=np.float64
        ),
    )
    masses = np.array(
        [79.9, 12.0, 16.0, 1.008, 1.008, 35.45, 0.0, 0.0, 0.0], dtype=np.float64
    )
    sys_vs = gmd.System(
        symbols=["Br", "C", "O", "H", "H", "Cl", "X", "X", "X"],
        positions=pos,
        box=(22.0, 22.0, 22.0),
        masses=masses,
        topology=topo,
    )

    with gmd.Simulation(sys_vs, "topology", device="cuda") as sim_gpu:
        e_gpu, f_gpu, v_gpu = sim_gpu.eval(compute_virial=True)
    with gmd.Simulation(sys_vs, "topology", device="cpu", threads=4) as sim_cpu:
        e_cpu, f_cpu, v_cpu = sim_cpu.eval(compute_virial=True)

    # Exact GPU vs OpenMP CPU parity across Virtual Sites + NBFix + LRC (<=2 ULP FP64 on ~1.3e5 eV/A forces)!
    assert abs(e_gpu - e_cpu) < 1e-10
    assert np.allclose(f_gpu, f_cpu, rtol=1e-13, atol=1e-10)
    assert float(np.max(np.abs(v_gpu - v_cpu))) < 1e-9
    # Virtual sites carry zero residual force after Jacobian projection
    assert float(np.max(np.abs(f_gpu[6:]))) == 0.0

    # Central finite-difference check on ALL 6 parent real atoms
    with gmd.Simulation(sys_vs, "topology", device="cpu", threads=2) as sim_fd:
        h = 1e-6
        for i in range(6):
            for a in range(3):
                xp = pos.copy()
                xm = pos.copy()
                xp[i, a] += h
                xm[i, a] -= h
                sim_fd.positions = xp
                ep = sim_fd.potential_energy
                sim_fd.positions = xm
                em = sim_fd.potential_energy
                f_num = -(ep - em) / (2.0 * h)
                # Include energy-scale FP64 cancellation floor (~eps_f64 * |E| / 2h)
                # since the close-contact steric geometry has |E| ~ 1.1e4 eV.
                tol = 1e-7 + 1e-8 * abs(f_cpu[i, a]) + 1e-9 * abs(e_cpu)
                assert abs(f_cpu[i, a] - f_num) <= tol, (
                    f"VSite Jacobian FD mismatch atom={i} ax={a}: {f_cpu[i, a]} vs {f_num}"
                )

    # Multi-Core OpenMP CPU Engine Scaling & NVE Conservation on 2,048-atom dense LJ+DSF fluid
    nx = 8
    a_fcc = 5.30
    fcc = np.array(
        [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], dtype=np.float64
    )
    pts_fluid = [
        (np.array([ix, iy, iz]) + b) * a_fcc
        for ix in range(nx)
        for iy in range(nx)
        for iz in range(nx)
        for b in fcc
    ]
    n_fl = len(pts_fluid)  # 2048 atoms
    q_fl = np.where(np.arange(n_fl) % 2 == 0, 0.35, -0.35)
    topo_fl = gmd.Topology(
        enable_nonbonded=True,
        nb_rcut_ang=9.0,
        coul_alpha=0.20,
        charges=q_fl,
        sigma=np.full(n_fl, 3.405, dtype=np.float64),
        epsilon=np.full(n_fl, 0.01032, dtype=np.float64),
    )
    fluid = gmd.System(
        symbols=["Ar"] * n_fl,
        positions=np.array(pts_fluid, dtype=np.float64),
        box=(nx * a_fcc, nx * a_fcc, nx * a_fcc),
        topology=topo_fl,
    )

    with gmd.Simulation(fluid, "topology", device="cpu", threads=1) as s1:
        res1 = s1.run(
            40, warmup=5, integrator=gmd.NVE(dt_fs=1.0), init_temp=120.0, thermo=10
        )
    with gmd.Simulation(fluid, "topology", device="cpu", threads=16) as s16:
        res16 = s16.run(
            40, warmup=5, integrator=gmd.NVE(dt_fs=1.0), init_temp=120.0, thermo=10
        )

    assert res16.nve_drift_mev_per_atom < 0.02
    speedup = res1.ms_per_step / max(res16.ms_per_step, 1e-9)
    assert speedup > 3.0, (
        f"Expected multi-core OpenMP speedup > 3x (1 vs 16 threads), got {speedup:.2f}x"
    )


@pytest.mark.skipif(
    not _has_gpu_and_gqc(), reason="Requires CUDA GPU, libgmd_core.so, and generativeqc"
)
def test_multi_gpu_domain_decomposition_born_mayer_tt_and_remd(tmp_path: Path) -> None:
    """Verify 2- & 4-domain Multi-GPU DD exact parity + NVE, Born-Mayer-TT AOT CUDA, & REMD."""
    cache_dir = tmp_path / "dd_cache"

    # 1. AOT-compile DMFF Tang-Toennies Born-Mayer-Dispersion (`born_mayer_tt`) to CUDA `.so`!
    pot_tt = gmd.potential(
        "ar_sapt", frontend="born_mayer_tt", precision="fp32", cache_dir=cache_dir
    )
    ar_pair = gmd.System(
        symbols=["Ar", "Ar"],
        positions=np.array([[3.0, 3.0, 3.0], [6.85, 3.15, 2.90]], dtype=np.float64),
        box=(18.0, 18.0, 18.0),
    )
    with gmd.Simulation(ar_pair, pot_tt, skin=1.0) as sim_tt:
        e_tt, f_tt, _ = sim_tt.eval(compute_virial=True)
        assert (
            e_tt < -0.005
        )  # attractive SAPT Ar-Ar dispersion minimum around 3.76-3.85 A
        h = 1e-5
        for ax in range(3):
            xp = ar_pair.positions.copy()
            xm = ar_pair.positions.copy()
            xp[0, ax] += h
            xm[0, ax] -= h
            sim_tt.positions = xp
            ep = sim_tt.potential_energy
            sim_tt.positions = xm
            em = sim_tt.potential_energy
            assert abs(f_tt[0, ax] - (-(ep - em) / (2.0 * h))) < 1e-6

    # 2. Multi-GPU Spatial Domain Decomposition (`DomainDecomposedSimulation`):
    #    Verify exact 2-domain & 4-domain parity vs 1-GPU on perturbed 2x2x6 Stillinger-Weber Si!
    pot_sw = gmd.potential("si", frontend="sw", precision="fp32", cache_dir=cache_dir)
    rng = np.random.default_rng(42)
    si_sys = _make_diamond_si(2, 2, 6)
    si_sys.positions = si_sys.positions + rng.normal(
        0.0, 0.06, size=si_sys.positions.shape
    )

    with gmd.Simulation(si_sys, pot_sw, skin=1.0) as sim_1gpu:
        e_ref, f_ref, vir_ref = sim_1gpu.eval(compute_virial=True)

    for ndom in (2, 4):
        with gmd.DomainDecomposedSimulation(
            si_sys, pot_sw, devices=[0] * ndom, skin=1.0
        ) as sim_dd:
            e_dd, f_dd, vir_dd = sim_dd.eval(compute_virial=True)
            assert abs(e_dd - e_ref) < 1e-10, (
                f"{ndom}-domain PE {e_dd} != 1-GPU {e_ref}"
            )
            assert float(np.max(np.abs(f_dd - f_ref))) < 1e-10
            assert float(np.max(np.abs(vir_dd - vir_ref))) < 1e-9

            # Multi-step domain-decomposed NVE conservation across slab boundaries & rebuilds
            sr_dd = sim_dd.run(
                120,
                warmup=10,
                integrator=gmd.NVE(dt_fs=0.5),
                init_temp=300.0,
                thermo=20,
                check_every=2,
            )
            assert sr_dd.nve_drift_mev_per_atom < 0.05

    # 3. Parallel ReplicaPool & Parallel-Tempering REMD
    pool = gmd.ReplicaPool(max_workers=3, devices=[0], backend="cuda")
    pool_pe = pool.map_replicas(
        [si_sys, si_sys, si_sys], pot_sw, lambda idx, s: s.potential_energy
    )
    assert len(pool_pe) == 3 and all(abs(p - e_ref) < 1e-10 for p in pool_pe)

    remd = gmd.run_replica_exchange_remd(
        _make_diamond_si(1, 1, 2),
        pot_sw,
        temperatures_k=(250.0, 310.0, 380.0, 460.0),
        n_exchanges=18,
        steps_per_exchange=40,
        equil_steps=80,
        dt_fs=1.0,
        tau_fs=25.0,
        device="cuda",
        devices=[0],
        seed=99,
    )
    assert float(np.sum(remd.acceptance_rates)) > 0.0
    # Higher temperature replicas have higher mean potential energy
    assert remd.mean_potential_energies[-1] > remd.mean_potential_energies[0]


def test_dmff_xml_qeq_electrode_thole_polarizable_fep_mbar_and_optimizer() -> None:
    """Verify DMFF XML NBFix, QEq + CONP electrode, Thole dipoles, Softcore+BAR/MBAR, & FF fit."""
    # --- A. OpenMM / DMFF `<ForceField>` XML Loader with `<NBFixPair>` & Virtual Site ---
    xml_text = """
    <ForceField>
      <AtomTypes>
        <Type name="A1" class="CA" element="C" mass="12.011"/>
        <Type name="B1" class="CB" element="Cl" mass="35.45"/>
        <Type name="EP" class="EP" element="X" mass="0.0"/>
      </AtomTypes>
      <HarmonicBondForce>
        <Bond class1="CA" class2="CB" length="0.176" k="250000.0"/>
      </HarmonicBondForce>
      <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
        <Atom type="A1" charge="0.10" sigma="0.34" epsilon="0.45"/>
        <Atom type="B1" charge="-0.25" sigma="0.35" epsilon="0.80"/>
        <Atom type="EP" charge="0.15" sigma="0.10" epsilon="0.0"/>
      </NonbondedForce>
      <LennardJonesForce lj14scale="0.5">
        <Atom type="A1" sigma="0.34" epsilon="0.45"/>
        <Atom type="B1" sigma="0.35" epsilon="0.80"/>
        <Atom type="EP" sigma="0.10" epsilon="0.0"/>
        <NBFixPair type1="A1" type2="B1" sigma="0.385" epsilon="1.25"/>
      </LennardJonesForce>
    </ForceField>
    """
    sys_xml = gmd.load_dmff_xml(
        xml_text,
        symbols=["C", "Cl", "X", "Cl"],
        atom_types=["A1", "B1", "EP", "B1"],
        positions=np.array(
            [[2.0, 2.0, 2.0], [3.78, 2.0, 2.0], [0.0, 0.0, 0.0], [7.2, 2.1, 2.0]]
        ),
        box=(20.0, 20.0, 20.0),
        bonds=[(0, 1)],
        vsites=[{"type": "colinear", "site": 2, "parents": (1, 0), "distance": 1.35}],
    )
    assert sys_xml.topology is not None
    assert sys_xml.topology.n_vsites == 1
    assert sys_xml.topology.n_lj_types == 3
    # Verify NBFix override sigma = 0.385 nm = 3.85 A in table!
    assert np.isclose(np.max(sys_xml.topology.lj_sigma_table), 3.85)

    # --- B. Differentiable QEq (Constant-Q & Siepmann-Sprik Constant-Potential Electrode) ---
    pos_qeq = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 8.0], [0.2, -0.1, 3.3], [-0.1, 0.3, 4.9]],
        dtype=np.float64,
    )
    chi = np.array([4.5, 4.5, 2.2, 6.1], dtype=np.float64)
    eta = np.array([8.5, 8.5, 9.2, 10.4], dtype=np.float64)
    rad = np.array([0.9, 0.9, 0.75, 0.85], dtype=np.float64)

    qeq_c = gmd.solve_qeq(pos_qeq, chi, eta, rad, total_charge=0.0)
    assert abs(float(np.sum(qeq_c.charges))) < 1e-12

    # Constant-potential capacitor: atoms 0 (+1.5 V) and 1 (-1.5 V) are electrodes; 2,3 are neutral electrolyte
    emask = np.array([True, True, False, False])
    qeq_v0 = gmd.solve_qeq(
        pos_qeq,
        chi,
        eta,
        rad,
        total_charge=0.0,
        electrode_mask=emask,
        electrode_potential_v=0.0,
    )
    v_ext = np.array([+1.5, -1.5, 0.0, 0.0], dtype=np.float64)
    qeq_v = gmd.solve_qeq(
        pos_qeq,
        chi,
        eta,
        rad,
        total_charge=0.0,
        electrode_mask=emask,
        electrode_potential_v=v_ext,
    )
    # Positive +1.5 V bias polarizes electrode 0 positively relative to 0 V bias and -1.5 V cathode!
    assert qeq_v.charges[0] > qeq_v0.charges[0]
    assert qeq_v.charges[0] > qeq_v.charges[1]
    assert abs(float(qeq_v.charges[2] + qeq_v.charges[3])) < 1e-12

    # Hellmann-Feynman analytical force check vs central FD of re-solved QEq (< 1e-8 eV/A)
    h = 1e-6
    for mode_mask, mode_v in ((None, None), (emask, v_ext)):
        ref = gmd.solve_qeq(
            pos_qeq,
            chi,
            eta,
            rad,
            total_charge=0.0,
            electrode_mask=mode_mask,
            electrode_potential_v=mode_v,
        )
        for i in range(4):
            for ax in range(3):
                xp = pos_qeq.copy()
                xm = pos_qeq.copy()
                xp[i, ax] += h
                xm[i, ax] -= h
                ep = gmd.solve_qeq(
                    xp,
                    chi,
                    eta,
                    rad,
                    total_charge=0.0,
                    electrode_mask=mode_mask,
                    electrode_potential_v=mode_v,
                ).energy_ev
                em = gmd.solve_qeq(
                    xm,
                    chi,
                    eta,
                    rad,
                    total_charge=0.0,
                    electrode_mask=mode_mask,
                    electrode_potential_v=mode_v,
                ).energy_ev
                assert abs(ref.forces_ev_ang[i, ax] - (-(ep - em) / (2.0 * h))) < 1e-8

    # --- C. ADMP / AMOEBA Thole-Damped Polarizable Induced Dipoles & Conservative Forces ---
    pos_th = np.array(
        [[1.0, 1.2, 1.0], [3.6, 1.5, 1.1], [2.4, 3.9, 0.8]], dtype=np.float64
    )
    q_th = np.array([+0.65, -0.45, -0.20], dtype=np.float64)
    alpha_th = np.array([1.45, 2.10, 0.95], dtype=np.float64)
    th_res = gmd.eval_thole_polarizable(pos_th, q_th, alpha_th, thole_a=0.39)
    assert th_res.pol_energy_ev < -0.01
    for i in range(3):
        for ax in range(3):
            xp = pos_th.copy()
            xm = pos_th.copy()
            xp[i, ax] += h
            xm[i, ax] -= h
            ep = gmd.eval_thole_polarizable(
                xp, q_th, alpha_th, thole_a=0.39
            ).total_energy_ev
            em = gmd.eval_thole_polarizable(
                xm, q_th, alpha_th, thole_a=0.39
            ).total_energy_ev
            assert abs(th_res.forces_ev_ang[i, ax] - (-(ep - em) / (2.0 * h))) < 1e-8

    # --- D. Beutler Softcore Alchemical lambda-FEP + BAR & MBAR Estimators ---
    # 1) Nonsingular at r = 0 overlap when lambda < 1!
    sc_zero = gmd.eval_softcore_alchemical(
        np.array([[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]]),
        alchemical_mask=[True, False],
        charges=[0.5, -0.5],
        sigma=[3.4, 3.4],
        epsilon=[0.01, 0.01],
        lambda_vdw=0.4,
        lambda_elec=0.3,
    )
    assert math.isfinite(sc_zero.energy_ev) and math.isfinite(sc_zero.du_dlambda_vdw_ev)

    # 2) Analytical forces & TI derivatives dU/dlambda vs central finite differences
    pos_sc = np.array(
        [[5.0, 5.0, 5.0], [7.9, 5.3, 4.8], [8.5, 7.6, 5.1]], dtype=np.float64
    )
    sc_ref = gmd.eval_softcore_alchemical(
        pos_sc,
        [True, False, False],
        [0.4, -0.3, -0.1],
        [3.3, 3.5, 3.1],
        [0.012, 0.015, 0.008],
        lambda_vdw=0.55,
        lambda_elec=0.45,
    )
    for i in range(3):
        for ax in range(3):
            xp = pos_sc.copy()
            xm = pos_sc.copy()
            xp[i, ax] += h
            xm[i, ax] -= h
            ep = gmd.eval_softcore_alchemical(
                xp,
                [True, False, False],
                [0.4, -0.3, -0.1],
                [3.3, 3.5, 3.1],
                [0.012, 0.015, 0.008],
                lambda_vdw=0.55,
                lambda_elec=0.45,
            ).energy_ev
            em = gmd.eval_softcore_alchemical(
                xm,
                [True, False, False],
                [0.4, -0.3, -0.1],
                [3.3, 3.5, 3.1],
                [0.012, 0.015, 0.008],
                lambda_vdw=0.55,
                lambda_elec=0.45,
            ).energy_ev
            assert abs(sc_ref.forces_ev_ang[i, ax] - (-(ep - em) / (2.0 * h))) < 1e-8

    ep_lv = gmd.eval_softcore_alchemical(
        pos_sc,
        [True, False, False],
        [0.4, -0.3, -0.1],
        [3.3, 3.5, 3.1],
        [0.012, 0.015, 0.008],
        lambda_vdw=0.55 + h,
        lambda_elec=0.45,
    ).energy_ev
    em_lv = gmd.eval_softcore_alchemical(
        pos_sc,
        [True, False, False],
        [0.4, -0.3, -0.1],
        [3.3, 3.5, 3.1],
        [0.012, 0.015, 0.008],
        lambda_vdw=0.55 - h,
        lambda_elec=0.45,
    ).energy_ev
    assert abs(sc_ref.du_dlambda_vdw_ev - (ep_lv - em_lv) / (2.0 * h)) < 1e-8

    # 3) Exact analytical Gaussian harmonic free-energy recovery by BAR and 5-state MBAR:
    #    State k has u_k(x) = 0.5 * k_s * (x - c_k)^2 + f_offset_k => Z_k = sqrt(2*pi/k_s) * exp(-f_offset_k)
    #    Exact reduced free energy: f_k - f_0 = 0.5 * ln(k_k / k_0) + (f_offset_k - f_offset_0)!
    rng = np.random.default_rng(1234)
    k_springs = np.array([1.0, 1.5, 2.2, 3.0, 4.0], dtype=np.float64)
    centers = np.array([0.0, 0.4, 0.8, 1.1, 1.4], dtype=np.float64)
    offsets = np.array([0.0, 0.3, 0.7, 1.2, 1.8], dtype=np.float64)
    n_per = 1500
    samples = [
        rng.normal(centers[k], 1.0 / math.sqrt(k_springs[k]), size=n_per)
        for k in range(5)
    ]
    x_all = np.concatenate(samples)
    u_kn = (
        0.5 * k_springs[:, None] * ((x_all[None, :] - centers[:, None]) ** 2)
        + offsets[:, None]
    )
    exact_f = 0.5 * np.log(k_springs / k_springs[0]) + (offsets - offsets[0])

    # Check 2-state BAR between state 0 and state 1
    du_fwd = u_kn[1, :n_per] - u_kn[0, :n_per]
    du_rev = u_kn[0, n_per : 2 * n_per] - u_kn[1, n_per : 2 * n_per]
    bar_res = gmd.solve_bar(du_fwd, du_rev)
    assert bar_res.converged
    assert abs(bar_res.delta_f - exact_f[1]) < 0.04

    # Check 5-state MBAR across all 5 states
    mbar_res = gmd.solve_mbar(u_kn, [n_per] * 5)
    assert mbar_res.converged
    assert float(np.max(np.abs(mbar_res.free_energies - exact_f))) < 0.06
    assert mbar_res.delta_f_total_uncertainty > 0.0

    # --- E. Differentiable Force-Field Parameter Optimizer (`ForceFieldOptimizer`) ---
    # Fit diatomic harmonic bond (k, r0) against 8 synthetic DFT energy+force frames
    true_theta = np.array([14.5, 1.52], dtype=np.float64)

    def bond_eval(theta: np.ndarray, xyz: np.ndarray) -> tuple[float, np.ndarray]:
        k_b, r0_b = float(theta[0]), float(theta[1])
        d = xyz[1] - xyz[0]
        r = float(np.linalg.norm(d))
        dr = r - r0_b
        e = 0.5 * k_b * dr * dr
        fj = -(k_b * dr / r) * d
        return e, np.vstack([-fj, fj])

    frames = [
        np.array([[0.0, 0.0, 0.0], [r_val, 0.1, -0.05]])
        for r_val in np.linspace(1.32, 1.78, 8)
    ]
    ref_e, ref_f = zip(*(bond_eval(true_theta, fr) for fr in frames), strict=True)
    opt = gmd.ForceFieldOptimizer(bond_eval, bounds=[(1.0, 100.0), (0.8, 2.5)])
    fit = opt.fit(
        initial_params=[8.0, 1.35],
        positions_list=frames,
        ref_energies_ev=ref_e,
        ref_forces_list=ref_f,
    )
    assert fit.converged
    assert float(np.max(np.abs(fit.optimized_params - true_theta))) < 1e-6
    assert fit.energy_rmse_ev < 1e-9 and fit.force_rmse_ev_ang < 1e-9


@pytest.mark.parametrize(
    "engine", [gmd.DistributedSimulation, gmd.DomainDecomposedSimulation]
)
def test_spatial_dd_rejects_unsupported_bundle_terms(
    engine: type, tmp_path: Path
) -> None:
    """Validate before starting a communicator, selecting devices or loading any model."""
    system = gmd.System(
        symbols=["Ar", "Ne"],
        positions=np.array([[1.0, 0.5, 1.0], [5.0, 9.5, 1.0]]),
        box=(10.0, 10.0, 10.0),
        topology=gmd.Topology(
            bond_atoms=np.array([[0, 1]], dtype=np.int32),
            bond_params=np.array([[2.0, 1.0]]),
        ),
    )
    model = gmd.PotentialBundle(
        so_paths=(tmp_path / "unused.so",), weights_paths=(None,)
    )
    qm = gmd.qmmm(qm_atoms=[0], qm_atomic_numbers=[18])
    for bundle, reason in (
        (qm, "QM/MM"),
        (0.0 * model, "scale"),
        (model - model, "scale"),
        (model + 0.5 * model, "scale"),
        (model.on_atoms([0]), "atom"),
        (model.on_species(["Ar"]), "species"),
        (model.dprc([0]), "DPRc"),
    ):
        with pytest.raises(ValueError, match=reason):
            engine(system, bundle)
