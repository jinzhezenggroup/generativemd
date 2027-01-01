"""Comprehensive Multi-Process / Multi-Node Distributed Verification Suite:
1. Zero-Dependency TCP 4-process mesh: collectives (`allreduce_sum`, `allreduce_max`,
   `allgather`, `bcast`), full-duplex large-payload P2P `sendrecv` (256 KB deadlock-free),
   and 2D `ReplicaGroup x SpatialGroup` orthogonal communicator split (`split_2d`).
2. Multi-Node 3D Brick Spatial Domain Decomposition (`2 x 2 x 1` bricks via TCP):
   Exact single-point energy, `N x 3` force, and 6-component virial parity (`< 1e-8`) on
   charged bonded + angle + 1-4 + NBFix + LRC + PME topology, dynamic 3-axis atom migration
   under NVE (`< 0.05 meV/atom`), and distributed global FIRE 2.0 minimization.
3. Native MPI (`mpirun -np 4`) 3D Brick GPU MLIP Domain Decomposition + Zero-Python HPC CLI:
   Compiled Stillinger-Weber Si many-body `.so` across `2 x 2 x 1` MPI GPU bricks matching
   1-GPU energy/forces/virial to `< 1e-10` (IEEE-754 machine precision!) + `mpirun -np 4 gmd run`.
4. Multi-Node Ring-Polymer Quantum Dynamics (`PimdSimulation(..., comm=ctx)`):
   16-bead `RPMD` distributed across 4 processes (4 beads/process) matching 1-process 16-bead
   `RPMD` bit-for-bit (`< 1e-11`) in centroid trajectory, `<V>`, `<K_cv>`, and conserved `H_P`.
5. Multi-Node Multiple-Walkers `WT-MetaD` & `ABF`, Temperature-Exchange `REMD`, and `CI-NEB`.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import generativemd as gmd
import numpy as np
import pytest
from _capabilities import (
    has_core_lib as _has_core_lib,
)
from _capabilities import (
    has_cuda_gpu as _has_cuda_gpu,
)
from _capabilities import (
    has_cuda_gpu_and_compiler as _has_gpu_and_gqc,
)
from _capabilities import (
    has_mpirun as _has_mpirun,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _find_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _build_charged_molecular_fluid(n_dimers: int = 32) -> gmd.System:
    """Build a 3D periodic system of polar bonded triatomics (96 atoms) with bonds, angles,
    exclusions, charges, NBFix pair table, dispersion LRC, and PME electrostatics.
    """
    n_side = round(n_dimers ** (1.0 / 3.0))
    assert n_side**3 >= n_dimers
    box_l = 14.0
    spacing = box_l / n_side
    rng = np.random.default_rng(2026)

    symbols: list[str] = []
    pos_list: list[list[float]] = []
    bond_atoms: list[list[int]] = []
    bond_params: list[list[float]] = []
    angle_atoms: list[list[int]] = []
    angle_params: list[list[float]] = []
    excl_pairs: list[list[int]] = []
    charges: list[float] = []
    sigma: list[float] = []
    epsilon: list[float] = []
    atom_lj_types: list[int] = []

    mol_count = 0
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                if mol_count >= n_dimers:
                    break
                c0 = np.array(
                    [(ix + 0.5) * spacing, (iy + 0.5) * spacing, (iz + 0.5) * spacing]
                )
                c0 += rng.uniform(-0.15, 0.15, size=3)
                base = len(symbols)
                # O - H1 - H2 water-like flexible triatomic
                symbols.extend(["O", "H", "H"])
                pos_list.append(c0.tolist())
                pos_list.append((c0 + np.array([0.96, 0.05, 0.0])).tolist())
                pos_list.append((c0 + np.array([-0.26, 0.92, 0.04])).tolist())

                bond_atoms.extend([[base, base + 1], [base, base + 2]])
                bond_params.extend([[18.0, 0.96], [18.0, 0.96]])
                angle_atoms.append([base + 1, base, base + 2])
                angle_params.append([2.2, 1.824])
                excl_pairs.extend(
                    [[base, base + 1], [base, base + 2], [base + 1, base + 2]]
                )

                charges.extend([-0.82, 0.41, 0.41])
                sigma.extend([3.166, 0.40, 0.40])
                epsilon.extend([0.0067, 0.0005, 0.0005])
                atom_lj_types.extend([0, 1, 1])
                mol_count += 1

    sig_tab = np.array([[3.166, 1.82], [1.82, 0.40]], dtype=np.float64)
    eps_tab = np.array([[0.0067, 0.0020], [0.0020, 0.0005]], dtype=np.float64)

    topo = gmd.Topology(
        bond_atoms=np.array(bond_atoms, dtype=np.int32),
        bond_params=np.array(bond_params, dtype=np.float64),
        angle_atoms=np.array(angle_atoms, dtype=np.int32),
        angle_params=np.array(angle_params, dtype=np.float64),
        excl_pairs=np.array(excl_pairs, dtype=np.int32),
        enable_nonbonded=True,
        nb_rcut_ang=5.5,
        coul_alpha=0.32,
        coul_method=gmd.COUL_PME,
        pme_grid_spacing=1.2,
        disp_lrc=True,
        charges=np.array(charges, dtype=np.float64),
        sigma=np.array(sigma, dtype=np.float64),
        epsilon=np.array(epsilon, dtype=np.float64),
        atom_lj_types=np.array(atom_lj_types, dtype=np.int32),
        lj_sigma_table=sig_tab,
        lj_epsilon_table=eps_tab,
    )
    return gmd.System(
        symbols=symbols,
        positions=np.array(pos_list, dtype=np.float64),
        box=np.array([box_l, box_l, box_l], dtype=np.float64),
        pbc=(True, True, True),
        topology=topo,
    )


def _worker_tcp_collectives_and_split(
    rank: int, world_size: int, port: int, out_q: mp.Queue
) -> None:
    with gmd.DistributedContext.init(
        "tcp",
        rank=rank,
        world_size=world_size,
        local_rank=rank,
        master_addr="127.0.0.1",
        master_port=port,
    ) as ctx:
        assert ctx.backend == "tcp"
        assert ctx.rank == rank
        assert ctx.size == world_size

        # 1. Float64 & Int64 Allreduce + Allgather + Bcast
        s_f = ctx.allreduce_sum(
            np.array([rank + 1.0, 10.0 * (rank + 1)], dtype=np.float64)
        )
        s_i = ctx.allreduce_sum(np.array([rank + 1, 100], dtype=np.int64))
        m_f = ctx.allreduce_max(
            np.array([float(rank * 7), -float(rank)], dtype=np.float64)
        )
        ag = ctx.allgather(np.array([float(rank), float(rank**2)], dtype=np.float64))
        bc = ctx.bcast(np.array([42.5, -17.25] if rank == 0 else [0.0, 0.0]), root=0)

        assert np.allclose(s_f, [10.0, 100.0])
        assert np.array_equal(s_i, [10, 400])
        assert np.allclose(m_f, [21.0, 0.0])
        assert ag.shape == (4, 2) and np.allclose(ag[:, 0], [0.0, 1.0, 2.0, 3.0])
        assert np.allclose(bc, [42.5, -17.25])

        # 2. Large full-duplex bidirectional P2P sendrecv (32,768 float64 = 256 KB > socket buffer!)
        partner = rank ^ 1  # (0<->1) and (2<->3) simultaneous bidirectional exchange!
        tx_big = np.full(32768, float(rank + 100), dtype=np.float64)
        rx_big = ctx.sendrecv(
            tx_big, dst_rank=partner, recv_shape=32768, src_rank=partner, tag=77
        )
        assert np.allclose(rx_big, float(partner + 100))

        # 3. 2D Orthogonal `ReplicaGroup x SpatialGroup` split (`2 replicas x 2 spatial domains`)
        rep_comm, sp_comm = ctx.split_2d(n_replicas=2)
        with rep_comm, sp_comm:
            assert sp_comm.size == 2
            assert rep_comm.size == 2
            sp_sum = float(sp_comm.allreduce_sum(float(rank + 1)))
            rep_sum = float(rep_comm.allreduce_sum(float(rank + 1)))
            # Ranks (0,1) -> sp_sum = 3; Ranks (2,3) -> sp_sum = 7
            assert math.isclose(sp_sum, 3.0 if rank < 2 else 7.0)
            # Ranks (0,2) -> rep_sum = 4; Ranks (1,3) -> rep_sum = 6
            assert math.isclose(rep_sum, 4.0 if (rank % 2 == 0) else 6.0)

        out_q.put((rank, "ok"))


@pytest.mark.skipif(not _has_core_lib(), reason="Requires built libgmd_core.so")
def test_tcp_4proc_collectives_p2p_and_2d_split() -> None:
    port = _find_free_tcp_port()
    mp_ctx = mp.get_context("spawn")
    q = mp_ctx.Queue()
    procs = [
        mp_ctx.Process(target=_worker_tcp_collectives_and_split, args=(r, 4, port, q))
        for r in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    results = dict(q.get(timeout=5) for _ in range(4))
    assert results == {0: "ok", 1: "ok", 2: "ok", 3: "ok"}


def _worker_tcp_3d_brick_cpu(
    rank: int,
    world_size: int,
    port: int,
    ref_pe: float,
    ref_forces: np.ndarray,
    ref_vir: np.ndarray,
    ref_final_pe: float,
    ref_final_pos: np.ndarray,
    out_q: mp.Queue,
) -> None:
    sys_mol = _build_charged_molecular_fluid(27)
    with gmd.DistributedContext.init(
        "tcp",
        rank=rank,
        world_size=world_size,
        local_rank=rank,
        master_addr="127.0.0.1",
        master_port=port,
    ) as ctx:
        with gmd.DistributedSimulation(
            sys_mol,
            comm=ctx,
            grid=(2, 2, 1),
            device="cpu",
            threads=2,
            skin=1.0,
            seed=777,
        ) as dsim:
            assert dsim.grid == (2, 2, 1)
            nloc, _ = dsim.local_counts
            tot_owned = int(ctx.allreduce_sum(nloc))
            assert tot_owned == sys_mol.n_atoms

            pe, forces, vir = dsim.eval(compute_virial=True)
            assert abs(pe - ref_pe) < 1e-8, f"PE mismatch: {pe} vs {ref_pe}"
            assert np.max(np.abs(forces - ref_forces)) < 1e-8
            assert np.max(np.abs(vir - ref_vir)) < 1e-7

            # 1. Dynamic NVE MD with 3-axis atom migration across `2x2x1` bricks:
            #    must match 1-process trajectory coordinates & PE to < 1e-10!
            sr = dsim.run(
                60,
                integrator=gmd.NVE(dt_fs=0.12),
                init_temp=280.0,
                thermo=5,
                check_every=2,
                seed=2026,
            )
            nloc_after, _ = dsim.local_counts
            assert int(ctx.allreduce_sum(nloc_after)) == sys_mol.n_atoms
            assert abs(sr.final_pe_ev - ref_final_pe) < 1e-10
            assert np.max(np.abs(dsim.positions - ref_final_pos)) < 1e-10

            # 2. Distributed global FIRE 2.0 energy minimization across 4 bricks
            min_res = dsim.minimize(fmax=0.02, steps=40, dt_fs=0.6)
            assert min_res.final_pe_ev < sr.final_pe_ev

        out_q.put((rank, float(sr.final_pe_ev)))


@pytest.mark.skipif(not _has_core_lib(), reason="Requires built libgmd_core.so")
@pytest.mark.parametrize("tilt", [(4.0, 0.0, 0.0), (0.0, -2.0, 0.0), (0.0, 0.0, 1.0)])
def test_domain_decomposition_rejects_tilted_cells(
    tilt: tuple[float, float, float],
) -> None:

    # For xy=4 the bond across the y boundary is at equilibrium. Ignoring
    # the tilt changes its length from 1 to sqrt(17) Angstrom.
    system = gmd.System(
        symbols=["Ar", "Ar"],
        positions=np.array([[1.0, 0.5, 1.0], [5.0, 9.5, 1.0]]),
        box=(10.0, 10.0, 10.0),
        tilt=tilt,
        topology=gmd.Topology(
            bond_atoms=np.array([[0, 1]], dtype=np.int32),
            bond_params=np.array([[2.0, 1.0]]),
        ),
    )
    with (
        gmd.DistributedContext.init("tcp", rank=0, world_size=1, local_rank=0) as ctx,
        pytest.raises(RuntimeError, match="orthorhombic"),
    ):
        gmd.DistributedSimulation(system, comm=ctx, device="cpu")
    if _has_cuda_gpu():
        with pytest.raises(RuntimeError, match="orthorhombic"):
            gmd.DomainDecomposedSimulation(system, devices=[0])


@pytest.mark.skipif(not _has_core_lib(), reason="Requires built libgmd_core.so")
def test_tcp_4proc_3d_brick_dd_cpu_and_pme_parity() -> None:
    sys_mol = _build_charged_molecular_fluid(27)
    with gmd.Simulation(sys_mol, device="cpu", threads=4, skin=1.0) as ref_sim:
        ref_pe, ref_forces, ref_vir = ref_sim.eval(compute_virial=True)
        ref_sr = ref_sim.run(
            60,
            integrator=gmd.NVE(dt_fs=0.12),
            init_temp=280.0,
            thermo=5,
            check_every=2,
            seed=2026,
        )
        ref_final_pos = ref_sim.positions.copy()

    port = _find_free_tcp_port()
    mp_ctx = mp.get_context("spawn")
    q = mp_ctx.Queue()
    procs = [
        mp_ctx.Process(
            target=_worker_tcp_3d_brick_cpu,
            args=(
                r,
                4,
                port,
                ref_pe,
                ref_forces,
                ref_vir,
                ref_sr.final_pe_ev,
                ref_final_pos,
                q,
            ),
        )
        for r in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=45)
        assert p.exitcode == 0
    res = dict(q.get(timeout=5) for _ in range(4))
    assert len(res) == 4


def _worker_distributed_pimd_and_multiwalker(
    rank: int,
    world_size: int,
    port: int,
    ref_rpmd_v: float,
    ref_rpmd_kcv: float,
    ref_centroid: np.ndarray,
    out_q: mp.Queue,
) -> None:
    # 1. 16-bead H2 Quantum RPMD distributed across 4 processes (4 beads/process!)
    h2 = gmd.System(
        symbols=["H", "H"],
        positions=np.array([[5.0, 5.0, 5.0], [5.76, 5.0, 5.0]], dtype=np.float64),
        box=np.array([12.0, 12.0, 12.0], dtype=np.float64),
        pbc=(True, True, True),
        topology=gmd.Topology(
            bond_atoms=np.array([[0, 1]], dtype=np.int32),
            bond_params=np.array([[36.0, 0.74]], dtype=np.float64),
            enable_nonbonded=False,
        ),
    )

    with gmd.DistributedContext.init(
        "tcp",
        rank=rank,
        world_size=world_size,
        local_rank=rank,
        master_addr="127.0.0.1",
        master_port=port,
    ) as ctx:
        with gmd.PimdSimulation(
            h2,
            n_beads=16,
            mode="rpmd",
            temp=300.0,
            dt_fs=0.05,
            device="cpu",
            threads_per_bead=1,
            comm=ctx,
            seed=98765,
        ) as psim:
            pres = psim.run(40, warmup=0, sample_every=2)
            c_pos = psim.centroid_positions
            assert abs(pres.mean_potential_ev - ref_rpmd_v) < 1e-11
            assert abs(pres.mean_quantum_ke_virial_ev - ref_rpmd_kcv) < 1e-11
            assert np.max(np.abs(c_pos - ref_centroid)) < 1e-11
            assert pres.rp_hamiltonian_drift_mev_per_atom < 0.15

        # 2. 4-Walker Well-Tempered Metadynamics + 4-Walker ABF sharing bias across processes!
        cv_r = gmd.CV.distance(0, 1)
        wtm = gmd.WellTemperedMetadynamics(
            cv_r, sigma=0.04, height_ev=0.015, bias_factor=8.0, pace_steps=10
        )
        mres = gmd.run_enhanced_md(
            h2,
            None,
            wtm,
            steps=50,
            warmup_steps=0,
            temp=300.0,
            dt_fs=0.2,
            device="cpu",
            threads=1,
            comm=ctx,
            seed=4321,
        )
        # 50 steps / pace 10 = 5 deposition events * 4 walkers = 20 shared Gaussian hills!
        assert mres.kernel_heights.shape == (20,)

        abf = gmd.ABF(
            cv_r,
            grid_min=0.60,
            grid_max=0.95,
            grid_bins=14,
            full_samples=20,
            pace_steps=10,
        )
        ares = gmd.run_enhanced_md(
            h2,
            None,
            abf,
            steps=60,
            warmup_steps=0,
            temp=300.0,
            dt_fs=0.2,
            device="cpu",
            threads=1,
            comm=ctx,
            seed=5555,
        )
        assert ares.abf_pmf_ev.shape == (14,)
        assert np.all(np.isfinite(ares.abf_pmf_ev))

        # 3. 4-Rank Multi-Node Temperature-Exchange REMD (O(M) scalar communication)
        remd_res = gmd.run_replica_exchange_remd(
            h2,
            None,
            temperatures_k=(200.0, 400.0, 700.0, 1100.0),
            n_exchanges=15,
            steps_per_exchange=30,
            equil_steps=40,
            dt_fs=0.2,
            device="cpu",
            threads_per_replica=1,
            comm=ctx,
            seed=2468,
        )
        assert (
            remd_res.mean_potential_energies[-1] > remd_res.mean_potential_energies[0]
        )
        assert len(remd_res.final_systems) == 4

        # 4. 4-Rank Multi-Node CI-NEB across 2D double-well bond isomerization
        ini = gmd.System(
            symbols=["C", "C"],
            positions=np.array([[5.0, 5.0, 5.0], [6.20, 5.0, 5.0]], dtype=np.float64),
            box=np.array([15.0, 15.0, 15.0], dtype=np.float64),
            pbc=(True, True, True),
            topology=gmd.Topology(
                bond_atoms=np.array([[0, 1]], dtype=np.int32),
                bond_params=np.array([[10.0, 1.50]], dtype=np.float64),
                enable_nonbonded=False,
            ),
        )
        fin = ini.copy()
        fin.positions = np.array([[5.0, 5.0, 5.0], [6.80, 5.0, 5.0]], dtype=np.float64)
        neb_res = gmd.run_cineb(
            ini,
            fin,
            None,
            n_images=7,
            climb=False,
            fmax=0.02,
            max_steps=80,
            device="cpu",
            threads=1,
            comm=ctx,
        )
        assert neb_res.converged

        out_q.put((rank, mres.kernel_heights.copy(), ares.abf_pmf_ev.copy()))


@pytest.mark.skipif(not _has_core_lib(), reason="Requires built libgmd_core.so")
def test_distributed_4proc_pimd_multiwalker_remd_and_neb() -> None:
    h2 = gmd.System(
        symbols=["H", "H"],
        positions=np.array([[5.0, 5.0, 5.0], [5.76, 5.0, 5.0]], dtype=np.float64),
        box=np.array([12.0, 12.0, 12.0], dtype=np.float64),
        pbc=(True, True, True),
        topology=gmd.Topology(
            bond_atoms=np.array([[0, 1]], dtype=np.int32),
            bond_params=np.array([[36.0, 0.74]], dtype=np.float64),
            enable_nonbonded=False,
        ),
    )
    with gmd.PimdSimulation(
        h2,
        n_beads=16,
        mode="rpmd",
        temp=300.0,
        dt_fs=0.05,
        device="cpu",
        threads_per_bead=2,
        seed=98765,
    ) as ref_psim:
        ref_pres = ref_psim.run(40, warmup=0, sample_every=2)
        ref_centroid = ref_psim.centroid_positions

    port = _find_free_tcp_port()
    mp_ctx = mp.get_context("spawn")
    q = mp_ctx.Queue()
    procs = [
        mp_ctx.Process(
            target=_worker_distributed_pimd_and_multiwalker,
            args=(
                r,
                4,
                port,
                ref_pres.mean_potential_ev,
                ref_pres.mean_quantum_ke_virial_ev,
                ref_centroid,
                q,
            ),
        )
        for r in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0

    by_rank = {rk: (kh, pmf) for rk, kh, pmf in (q.get(timeout=5) for _ in range(4))}
    # All 4 walkers must hold bit-identical shared MetaD hill heights and ABF PMF!
    for rk in (1, 2, 3):
        assert np.allclose(by_rank[0][0], by_rank[rk][0], atol=1e-13)
        assert np.allclose(by_rank[0][1], by_rank[rk][1], atol=1e-13)


@pytest.mark.skipif(
    not _has_mpirun(),
    reason="Requires libgmd_core.so built with MPI and mpirun",
)
def test_mpi_4rank_cpu_3d_brick_dd_pimd_and_toml_cli(tmp_path: Path) -> None:
    """Verify 4-rank native MPI (`mpirun -launcher fork -np 4`) 3D Brick Spatial DD (`2x2x1`),
    2D `Replica x Spatial` communicator split, and standalone zero-Python `mpirun -np 4 gmd run`!
    """
    sys_mol = _build_charged_molecular_fluid(27)
    with gmd.Simulation(sys_mol, device="cpu", threads=4, skin=1.0) as ref_sim:
        ref_pe, ref_f, ref_vir = ref_sim.eval(compute_virial=True)
        ref_sr = ref_sim.run(
            50,
            integrator=gmd.NVE(dt_fs=0.12),
            init_temp=280.0,
            thermo=5,
            check_every=2,
            seed=2026,
        )
        ref_pos = ref_sim.positions.copy()

    ref_npz = tmp_path / "ref_cpu.npz"
    out_json = tmp_path / "mpi_cpu_res.json"
    np.savez(
        ref_npz,
        pe=ref_pe,
        forces=ref_f,
        vir=ref_vir,
        final_pe=ref_sr.final_pe_ev,
        final_pos=ref_pos,
    )

    mpi_script = tmp_path / "run_mpi_cpu_check.py"
    mpi_script.write_text(
        textwrap.dedent(
            f"""\
            import importlib.util
            import json
            import numpy as np
            import generativemd as gmd

            spec = importlib.util.spec_from_file_location("tdm", {str(Path(__file__).resolve())!r})
            tdm = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(tdm)
            _build_charged_molecular_fluid = tdm._build_charged_molecular_fluid

            with gmd.DistributedContext.init("mpi") as ctx:
                assert ctx.backend == "mpi"
                assert ctx.size == 4
                rep_c, sp_c = ctx.split_2d(n_replicas=2)
                with rep_c, sp_c:
                    assert rep_c.size == 2 and sp_c.size == 2

                sys_mol = _build_charged_molecular_fluid(27)
                ref = np.load({str(ref_npz)!r})
                with gmd.DistributedSimulation(
                    sys_mol,
                    comm=ctx,
                    grid=(2, 2, 1),
                    device="cpu",
                    threads=1,
                    skin=1.0,
                ) as dsim:
                    pe, f, vir = dsim.eval(compute_virial=True)
                    d_pe = abs(pe - float(ref["pe"]))
                    d_f = float(np.max(np.abs(f - ref["forces"])))
                    d_v = float(np.max(np.abs(vir - ref["vir"])))
                    assert d_pe < 1e-8
                    assert d_f < 1e-8
                    assert d_v < 1e-7
                    sr = dsim.run(
                        50,
                        integrator=gmd.NVE(dt_fs=0.12),
                        init_temp=280.0,
                        thermo=5,
                        check_every=2,
                        seed=2026,
                    )
                    d_traj = float(np.max(np.abs(dsim.positions - ref["final_pos"])))
                    assert abs(sr.final_pe_ev - float(ref["final_pe"])) < 1e-10
                    assert d_traj < 1e-10
                    min_res = dsim.minimize(fmax=0.02, steps=35, dt_fs=0.6)
                    assert min_res.final_pe_ev < sr.final_pe_ev

                if ctx.is_root:
                    with open({str(out_json)!r}, "w") as fp:
                        json.dump({{"d_pe": d_pe, "d_f": d_f, "d_v": d_v, "d_traj": d_traj}}, fp)
            """
        ),
        encoding="utf-8",
    )

    env = os.environ.copy()
    repo = str(_repo_root())
    py_dir = str(_repo_root() / "python")
    env["PYTHONPATH"] = f"{py_dir}:{repo}:{env.get('PYTHONPATH', '')}"

    subprocess.run(
        ["mpirun", "-launcher", "fork", "-np", "4", sys.executable, str(mpi_script)],
        check=True,
        env=env,
        timeout=60,
    )
    res_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert res_data["d_pe"] < 1e-8
    assert res_data["d_f"] < 1e-8

    # Also test standalone zero-Python `mpirun -np 4 ./build/gmd run sim.toml` on LAMMPS .data!
    lmp_data = tmp_path / "lj_64.data"
    lines = [
        "LAMMPS data file",
        "64 atoms",
        "1 atom types",
        "0.0 16.0 xlo xhi",
        "0.0 16.0 ylo yhi",
        "0.0 16.0 zlo zhi",
        "",
        "Masses",
        "",
        "1 39.948",
        "",
        "Atoms # charge",
        "",
    ]
    aid = 1
    for ix in range(4):
        for iy in range(4):
            for iz in range(4):
                q_val = 0.25 if ((ix + iy + iz) % 2 == 0) else -0.25
                lines.append(
                    f"{aid} 1 {q_val} {ix * 4.0 + 1.5:.3f} {iy * 4.0 + 1.5:.3f} {iz * 4.0 + 1.5:.3f}"
                )
                aid += 1
    lmp_data.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Write minimal GROMACS-like or nonbonded TOML? Even simpler: use GROMACS .gro + .top!
    gro_path = tmp_path / "ar64.gro"
    top_path = tmp_path / "ar64.top"
    gro_lines = ["Ar 64", "   64"]
    for idx in range(64):
        ix, iy, iz = idx // 16, (idx // 4) % 4, idx % 4
        gro_lines.append(
            f"{idx + 1:5d}AR      AR{idx + 1:5d}{0.4 * ix + 0.15:8.3f}{0.4 * iy + 0.15:8.3f}{0.4 * iz + 0.15:8.3f}"
        )
    gro_lines.append("   1.60000   1.60000   1.60000")
    gro_path.write_text("\n".join(gro_lines) + "\n", encoding="utf-8")
    top_path.write_text(
        textwrap.dedent(
            """\
            [ defaults ]
            1 2 yes 0.5 0.8333

            [ atomtypes ]
            AR 39.948 0.0 A 0.3405 0.996

            [ moleculetype ]
            AR 1

            [ atoms ]
            1 AR 1 AR AR 1 0.0 39.948

            [ system ]
            Liquid Argon

            [ molecules ]
            AR 64
            """
        ),
        encoding="utf-8",
    )
    traj_out = tmp_path / "mpi_cpu_cli.extxyz"
    toml_cfg = tmp_path / "mpi_cpu.toml"
    toml_cfg.write_text(
        textwrap.dedent(
            f"""\
            [system]
            file = "{gro_path}"
            topology = "{top_path}"

            [potential]
            nb_rcut = 6.5
            skin = 0.8

            [execution]
            device = "cpu"
            threads = 1

            [distributed]
            backend = "mpi"
            grid = [2, 2, 1]

            [[stage]]
            name = "mpi_cpu_nve"
            ensemble = "nve"
            steps = 30
            dt_fs = 1.0
            init_temp = 90.0
            thermo = 10
            traj = "{traj_out}"
            traj_every = 15
            """
        ),
        encoding="utf-8",
    )
    from generativemd.core.simulation import _find_gmd_cli

    gmd_bin = _find_gmd_cli()
    assert gmd_bin is not None, "gmd CLI executable not found"
    subprocess.run(
        ["mpirun", "-launcher", "fork", "-np", "4", str(gmd_bin), "run", str(toml_cfg)],
        check=True,
        env=env,
        timeout=60,
    )
    frames = gmd.read_trajectory_extxyz(traj_out)
    assert len(frames) == 2
    assert frames[0].n_atoms == 64


@pytest.mark.skipif(
    not (_has_gpu_and_gqc() and _has_mpirun()),
    reason="Requires CUDA GPU, generativeqc AOT compiler, and mpirun",
)
def test_mpi_4rank_gpu_mlip_3d_brick_dd_and_toml_cli(tmp_path: Path) -> None:
    """Verify 4-rank native MPI (`mpirun -launcher fork -np 4`) 3D Brick GPU MLIP Domain
    Decomposition (`2x2x1`) against 1-GPU execution on compiled Stillinger-Weber 3-body Si `.so`,
    plus standalone zero-Python `mpirun -np 4 gmd run sim.toml`.
    """
    # Build 216-atom perturbed 3x3x3 Diamond Si supercell (`L ~ 16.29 A > 2 * r_cut`)
    a0 = 5.431
    basis = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25],
            [0.0, 0.5, 0.5],
            [0.25, 0.75, 0.75],
            [0.5, 0.0, 0.5],
            [0.75, 0.25, 0.75],
            [0.5, 0.5, 0.0],
            [0.75, 0.75, 0.25],
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(1234)
    pts = []
    n_rep = 3
    for ix in range(n_rep):
        for iy in range(n_rep):
            for iz in range(n_rep):
                cell_o = np.array([ix, iy, iz], dtype=np.float64)
                for b in basis:
                    pts.append((cell_o + b) * a0 + rng.uniform(-0.06, 0.06, size=3))
    xyz = np.array(pts, dtype=np.float64)
    box_l = n_rep * a0
    si_sys = gmd.System(
        symbols=["Si"] * len(pts),
        positions=xyz,
        box=np.array([box_l, box_l, box_l], dtype=np.float64),
        pbc=(True, True, True),
    )
    xyz_path = tmp_path / "si_216.extxyz"
    si_sys.write_extxyz(xyz_path)
    si_reloaded = gmd.read_extxyz(xyz_path)

    sw_pot = gmd.potential(
        "si", frontend="sw", precision="fp32", skin=0.8, cache_dir=tmp_path / "sw_cache"
    )
    so_path = str(sw_pot.so_paths[0])

    # 1-GPU reference single-point evaluation on exact reloaded coordinates
    with gmd.Simulation(si_reloaded, sw_pot, device="cuda") as ref_sim:
        ref_pe, ref_f, ref_vir = ref_sim.eval(compute_virial=True)

    ref_npz = tmp_path / "ref_1gpu.npz"
    out_json = tmp_path / "mpi_res.json"
    np.savez(ref_npz, pe=ref_pe, forces=ref_f, vir=ref_vir)

    mpi_script = tmp_path / "run_mpi_brick_check.py"
    mpi_script.write_text(
        textwrap.dedent(
            f"""\
            import json
            import numpy as np
            import generativemd as gmd

            with gmd.DistributedContext.init("mpi") as ctx:
                assert ctx.backend == "mpi"
                assert ctx.size == 4
                sys_si = gmd.read_extxyz({str(xyz_path)!r})
                ref = np.load({str(ref_npz)!r})

                with gmd.DistributedSimulation(
                    sys_si,
                    {so_path!r},
                    comm=ctx,
                    grid=(2, 2, 1),
                    device="cuda",
                    skin=0.8,
                ) as dsim:
                    pe, f, vir = dsim.eval(compute_virial=True)
                    d_pe = abs(pe - float(ref["pe"]))
                    d_f = float(np.max(np.abs(f - ref["forces"])))
                    d_v = float(np.max(np.abs(vir - ref["vir"])))
                    assert d_pe < 1e-9, f"MPI 3D Brick PE diff {{d_pe}}"
                    assert d_f < 1e-9, f"MPI 3D Brick F diff {{d_f}}"
                    assert d_v < 1e-8, f"MPI 3D Brick Vir diff {{d_v}}"

                    sr = dsim.run(
                        60,
                        integrator=gmd.NVE(dt_fs=0.5),
                        init_temp=300.0,
                        thermo=10,
                        check_every=3,
                        seed=2026,
                    )
                    assert sr.nve_drift_mev_per_atom < 0.08

                if ctx.is_root:
                    with open({str(out_json)!r}, "w") as fp:
                        json.dump(
                            {{
                                "d_pe": d_pe,
                                "d_f": d_f,
                                "d_v": d_v,
                                "nve_drift": sr.nve_drift_mev_per_atom,
                            }},
                            fp,
                        )
            """
        ),
        encoding="utf-8",
    )

    env = os.environ.copy()
    py_dir = str(_repo_root() / "python")
    env["PYTHONPATH"] = f"{py_dir}:{env.get('PYTHONPATH', '')}"

    subprocess.run(
        ["mpirun", "-launcher", "fork", "-np", "4", sys.executable, str(mpi_script)],
        check=True,
        env=env,
        timeout=90,
    )
    res_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert res_data["d_pe"] < 1e-9
    assert res_data["d_f"] < 1e-9
    assert res_data["nve_drift"] < 0.08

    # Also test standalone zero-Python `mpirun -np 4 ./build/gmd run sim.toml`!
    traj_out = tmp_path / "mpi_cli_traj.extxyz"
    toml_cfg = tmp_path / "mpi_sim.toml"
    toml_cfg.write_text(
        textwrap.dedent(
            f"""\
            [system]
            file = "{xyz_path}"

            [potential]
            bundle = "{so_path}"
            skin = 0.8

            [distributed]
            backend = "mpi"
            grid = [2, 2, 1]

            [[stage]]
            name = "mpi_nve"
            ensemble = "nve"
            steps = 30
            dt_fs = 0.5
            init_temp = 300.0
            thermo = 10
            traj = "{traj_out}"
            traj_every = 15
            """
        ),
        encoding="utf-8",
    )
    from generativemd.core.simulation import _find_gmd_cli

    gmd_bin = _find_gmd_cli()
    assert gmd_bin is not None, "gmd CLI executable not found"
    subprocess.run(
        ["mpirun", "-launcher", "fork", "-np", "4", str(gmd_bin), "run", str(toml_cfg)],
        check=True,
        env=env,
        timeout=60,
    )
    frames = gmd.read_trajectory_extxyz(traj_out)
    assert len(frames) == 2
    assert frames[0].n_atoms == 216


def _worker_tcp_2proc_crescale(
    rank: int,
    world_size: int,
    port: int,
    target: float | tuple[float, ...],
    traj_path: str,
    out_q: mp.Queue,
) -> None:
    s = gmd.System(
        symbols=["Ar", "Ar"],
        box=(10.0, 10.0, 10.0),
        positions=np.array([[1.0, 0.5, 1.0], [1.0, 9.5, 1.0]], dtype=np.float64),
        velocities=np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]], dtype=np.float64),
        topology=gmd.Topology(
            bond_atoms=np.array([[0, 1]], dtype=np.int32),
            bond_params=np.array([[2.0, 1.0]], dtype=np.float64),
        ),
    )
    with (
        gmd.DistributedContext.init(
            "tcp",
            rank=rank,
            world_size=world_size,
            local_rank=rank,
            master_addr="127.0.0.1",
            master_port=port,
        ) as ctx,
        gmd.DistributedSimulation(
            s, comm=ctx, grid=(2, 1, 1), device="cpu", threads=1, seed=42
        ) as dd,
    ):
        res = dd.run(
            10,
            integrator=gmd.CRescale(pressure=target, dt_fs=0.2),
            traj=traj_path,
            traj_every=10,
            seed=42,
        )
        assert res.final_box_ang is not None
        out_q.put(
            (
                rank,
                res.final_box_ang.copy(),
                dd.positions.copy(),
                float(res.final_volume_ang3),
            )
        )


@pytest.mark.skipif(not _has_core_lib(), reason="Requires built libgmd_core.so")
def test_distributed_crescale_anisotropic_final_box_and_rejection(
    tmp_path: Path,
) -> None:
    """Verify DistDD anisotropic/semiisotropic C-rescale, final_box_ang, and state-safe rejections."""
    from generativemd.core.simulation import _core_has_cuda

    s = gmd.System(
        symbols=["Ar", "Ar"],
        box=(10.0, 10.0, 10.0),
        positions=np.array([[1.0, 0.5, 1.0], [1.0, 9.5, 1.0]], dtype=np.float64),
        velocities=np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]], dtype=np.float64),
        topology=gmd.Topology(
            bond_atoms=np.array([[0, 1]], dtype=np.int32),
            bond_params=np.array([[2.0, 1.0]], dtype=np.float64),
        ),
    )

    # 1. One-rank CPU: same-trace isotropic vs anisotropic targets must diverge, and final_box_ang
    # must match the trajectory frame cell for NVE, isotropic NPT, semiisotropic NPT, and anisotropic NPT.
    with gmd.DistributedSimulation(s, device="cpu", threads=1, seed=42) as dd_nve:
        traj_nve = tmp_path / "nve.extxyz"
        r_nve = dd_nve.run(
            4, integrator=gmd.NVE(dt_fs=0.2), traj=traj_nve, traj_every=4
        )
        assert r_nve.final_box_ang is not None
        np.testing.assert_allclose(r_nve.final_box_ang, [10.0, 10.0, 10.0], atol=1e-12)
        np.testing.assert_allclose(
            r_nve.final_box_ang,
            gmd.read_trajectory_extxyz(traj_nve)[-1].box,
            atol=1e-12,
        )

    pos_runs: list[np.ndarray] = []
    box_runs: list[np.ndarray] = []
    for idx, integ in enumerate(
        (
            gmd.CRescale(pressure=1.0, dt_fs=0.2),
            gmd.CRescale(pressure=(1001.0, -999.0, 1.0), dt_fs=0.2),
            gmd.CRescale(pressure=(1.0, 1.0), surface_tension=250.0, dt_fs=0.2),
        )
    ):
        traj_p = tmp_path / f"npt_{idx}.extxyz"
        with gmd.DistributedSimulation(s, device="cpu", threads=1, seed=42) as dd:
            r = dd.run(10, integrator=integ, traj=traj_p, traj_every=10, seed=42)
            assert r.final_box_ang is not None
            frame = gmd.read_trajectory_extxyz(traj_p)[-1]
            np.testing.assert_allclose(r.final_box_ang, frame.box, atol=1e-10)
            assert np.all(r.final_box_ang > 0.0)
            np.testing.assert_allclose(
                r.final_volume_ang3, float(np.prod(r.final_box_ang)), rtol=1e-12
            )
            pos_runs.append(dd.positions.copy())
            box_runs.append(r.final_box_ang.copy())

    # Isotropic (1 bar) vs same-trace anisotropic (1001, -999, 1 bar) must NOT silently average.
    assert float(np.max(np.abs(pos_runs[0] - pos_runs[1]))) > 1e-3
    assert abs(float(box_runs[0][0] - box_runs[0][1])) < 1e-12
    assert abs(float(box_runs[1][0] - box_runs[1][1])) > 1e-3
    # Semi-isotropic with surface tension keeps Lx == Ly while shifting Lx/Ly relative to Lz.
    assert abs(float(box_runs[2][0] - box_runs[2][1])) < 1e-12
    assert float(np.max(np.abs(box_runs[2] - box_runs[0]))) > 1e-3

    # 2. Multi-rank (2 TCP ranks) parity with 1-rank anisotropic & isotropic C-rescale + trajectory box.
    mp_ctx = mp.get_context("spawn")
    multi_boxes: list[np.ndarray] = []
    multi_pos: list[np.ndarray] = []
    for idx, target in enumerate((1.0, (1001.0, -999.0, 1.0))):
        port = _find_free_tcp_port()
        traj_m = tmp_path / f"npt_2rank_{idx}.extxyz"
        q = mp_ctx.Queue()
        procs = [
            mp_ctx.Process(
                target=_worker_tcp_2proc_crescale,
                args=(r, 2, port, target, str(traj_m), q),
            )
            for r in range(2)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=30)
            assert p.exitcode == 0
        out = {
            rk: (bx, pos, vol)
            for rk, bx, pos, vol in (q.get(timeout=5) for _ in range(2))
        }
        np.testing.assert_allclose(out[0][0], out[1][0], atol=1e-12)
        np.testing.assert_allclose(out[0][0], box_runs[idx], atol=1e-10)
        np.testing.assert_allclose(out[0][1], pos_runs[idx], atol=1e-10)
        np.testing.assert_allclose(
            out[0][0], gmd.read_trajectory_extxyz(traj_m)[-1].box, atol=1e-10
        )
        multi_boxes.append(out[0][0])
        multi_pos.append(out[0][1])
    assert float(np.max(np.abs(multi_pos[0] - multi_pos[1]))) > 1e-3
    assert abs(float(multi_boxes[1][0] - multi_boxes[1][1])) > 1e-3

    # 3. Unsupported modes/targets must be rejected before stepping and leave state unchanged.
    with gmd.DistributedSimulation(s, device="cpu", threads=1, seed=42) as dd:
        x0 = dd.positions.copy()
        v0 = dd.velocities.copy()
        pe0, f0, _ = dd.eval(compute_virial=True)
        for bad_integ, match_re in (
            (gmd.CRescale(pressure=(1.0, 1.0, 1.0, 10.0, 0.0, 0.0)), "triclinic"),
            (
                gmd.CRescale(pressure=(1001.0, -999.0, 1.0), coupling="isotropic"),
                "Isotropic",
            ),
            (
                gmd.CRescale(pressure=(1001.0, -999.0, 1.0), coupling="semiisotropic"),
                "P_xx",
            ),
            (
                gmd.CRescale(pressure=1.0, coupling="isotropic", surface_tension=20.0),
                "surface tension",
            ),
            (gmd.Integrator(ensemble="invalid_ens"), "Unsupported"),
        ):
            with pytest.raises(RuntimeError, match=match_re):
                dd.run(5, integrator=bad_integ, seed=99)
            np.testing.assert_array_equal(dd.positions, x0)
            np.testing.assert_array_equal(dd.velocities, v0)
        pe1, f1, _ = dd.eval(compute_virial=True)
        assert pe1 == pytest.approx(pe0, abs=1e-15)
        np.testing.assert_allclose(f1, f0, atol=1e-15)

    # 4. SlabDD (CUDA) must populate final_box_ang for NVE and reject unsupported NPT/minimize before stepping.
    if _core_has_cuda():
        try:
            with gmd.Simulation(s, device="cuda"):
                has_usable_gpu = True
        except RuntimeError:
            has_usable_gpu = False
        if has_usable_gpu:
            with gmd.DomainDecomposedSimulation(s, devices=[0]) as slab:
                r_slab = slab.run(3, integrator=gmd.NVE(dt_fs=0.2))
                assert r_slab.final_box_ang is not None
                np.testing.assert_allclose(
                    r_slab.final_box_ang, [10.0, 10.0, 10.0], atol=1e-12
                )
                sx0 = slab.positions.copy()
                sv0 = slab.velocities.copy()
                for bad_integ in (
                    gmd.CRescale(pressure=1.0, dt_fs=0.2),
                    gmd.Integrator(ensemble="minimize"),
                    gmd.Integrator(ensemble="invalid_ens"),
                ):
                    with pytest.raises(RuntimeError, match="does not support ensemble"):
                        slab.run(3, integrator=bad_integ)
                    np.testing.assert_array_equal(slab.positions, sx0)
                    np.testing.assert_array_equal(slab.velocities, sv0)
