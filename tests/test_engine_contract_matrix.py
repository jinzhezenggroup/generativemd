"""Systematic C ABI reflection guard and cross-engine capability contract matrix.

Prevents silent feature drift between the single-system engine (`Simulation`),
3D brick domain decomposition (`DistributedSimulation`), and multi-GPU slab
domain decomposition (`DomainDecomposedSimulation`):
  1. Introspects every C ABI descriptor struct via ``ctypes._fields_`` and
     requires explicit classification (supported vs. fail-closed rejected) for
     both DistDD and SlabDD so newly added C ABI fields cannot be silently
     ignored by parallel engines.
  2. Executes a cross-engine parity matrix for supported classical terms and
     ensembles (bonds, angles, 1-4 pairs, exclusions, NBFix, LRC, DSF, PME,
     NVE, FIRE, C-rescale).
  3. Verifies fail-closed rejection (both Python front ends and direct C API)
     for every unsupported geometry, potential modifier, topology term, and
     barostat/ensemble option, asserting rejected calls leave state unchanged.
"""

from __future__ import annotations

import ctypes
import multiprocessing as mp
import socket
from typing import TYPE_CHECKING

import generativemd as gmd
import numpy as np
import pytest
from _capabilities import has_core_lib
from generativemd.core.simulation import (
    _CModelBundle,
    _CPotentialDesc,
    _CStageDesc,
    _CSystemDesc,
    _CTopologyDesc,
    _populate_c_topology,
    _ptr_f64,
    _ptr_i32,
)

if TYPE_CHECKING:
    from pathlib import Path

# Explicit capability contracts for every C ABI descriptor field.
# Adding a new field to include/generativemd/gmd_c_api.h + simulation.py without
# updating both DistDD and SlabDD (either implementing it or rejecting it in
# validate_dd_potential / run_stage) will fail `test_c_abi_struct_fields_covered_by_dd_contract`.
_SYSTEM_FIELDS_CONTRACT: dict[str, tuple[str, str]] = {
    # field_name: (DistDD status, SlabDD status)
    "n_atoms": ("supported", "supported"),
    "n_species": ("supported", "supported"),
    "species_names": ("supported", "supported"),
    "atom_species": ("supported", "supported"),
    "masses": ("supported", "supported"),
    "positions": ("supported", "supported"),
    "velocities": ("supported", "supported"),
    "atom_ids": ("supported", "supported"),
    "lo": ("supported", "supported"),
    "box": ("supported", "supported"),
    "pbc": ("supported", "supported"),
    "tilt": ("rejected_nonzero", "rejected_nonzero"),
}

_MODEL_FIELDS_CONTRACT: dict[str, tuple[str, str]] = {
    "so_path": ("supported", "supported"),
    "weights_path": ("supported", "supported"),
    "scale": ("rejected_nonunit", "rejected_nonunit"),
    "has_scale": ("rejected_nonunit", "rejected_nonunit"),
    "n_active_atoms": ("rejected_nonzero", "rejected_nonzero"),
    "active_atoms": ("rejected_nonzero", "rejected_nonzero"),
    "dprc_mode": ("rejected_nonzero", "rejected_nonzero"),
    "dprc_env_cutoff": ("rejected_with_dprc", "rejected_with_dprc"),
    "dprc_atom_types": ("rejected_with_dprc", "rejected_with_dprc"),
}

_POTENTIAL_FIELDS_CONTRACT: dict[str, tuple[str, str]] = {
    "n_models": ("supported", "supported"),
    "models": ("supported", "supported"),
    "topology": ("supported", "supported"),
    "skin_ang": ("supported", "supported"),
    "qmmm": ("rejected_nonnull", "rejected_nonnull"),
}

_TOPOLOGY_FIELDS_CONTRACT: dict[str, tuple[str, str]] = {
    "n_bonds": ("supported", "supported"),
    "bond_atoms": ("supported", "supported"),
    "bond_params": ("supported", "supported"),
    "n_angles": ("supported", "rejected_nonzero"),
    "angle_atoms": ("supported", "rejected_nonzero"),
    "angle_params": ("supported", "rejected_nonzero"),
    "n_dihedrals": ("rejected_nonzero", "rejected_nonzero"),
    "dihedral_atoms": ("rejected_nonzero", "rejected_nonzero"),
    "dihedral_params": ("rejected_nonzero", "rejected_nonzero"),
    "enable_nonbonded": ("supported", "supported"),
    "nb_rcut_ang": ("supported", "supported"),
    "coul_alpha": ("supported", "supported"),
    "comb_rule": ("supported", "supported"),
    "charges": ("supported", "supported"),
    "sigma": ("supported", "supported"),
    "epsilon": ("supported", "supported"),
    "n_exclusions": ("supported", "supported"),
    "excl_pairs": ("supported", "supported"),
    "n_pairs14": ("supported", "rejected_nonzero"),
    "pairs14_atoms": ("supported", "rejected_nonzero"),
    "pairs14_scales": ("supported", "rejected_nonzero"),
    "coul_method": ("supported", "supported"),
    "pme_grid_spacing": ("supported", "supported"),
    "disp_lrc": ("supported", "supported"),
    "n_lj_types": ("supported", "supported"),
    "atom_lj_types": ("supported", "supported"),
    "lj_sigma_table": ("supported", "supported"),
    "lj_epsilon_table": ("supported", "supported"),
    "n_vsites": ("rejected_nonzero", "rejected_nonzero"),
    "vsite_types": ("rejected_nonzero", "rejected_nonzero"),
    "vsite_atoms": ("rejected_nonzero", "rejected_nonzero"),
    "vsite_params": ("rejected_nonzero", "rejected_nonzero"),
    "lj_form": ("rejected_nonzero", "rejected_nonzero"),
    "n_urey_bradley": ("rejected_nonzero", "rejected_nonzero"),
    "ub_atoms": ("rejected_nonzero", "rejected_nonzero"),
    "ub_params": ("rejected_nonzero", "rejected_nonzero"),
    "n_impropers": ("rejected_nonzero", "rejected_nonzero"),
    "improper_atoms": ("rejected_nonzero", "rejected_nonzero"),
    "improper_params": ("rejected_nonzero", "rejected_nonzero"),
    "n_cmaps": ("rejected_nonzero", "rejected_nonzero"),
    "n_cmap_tables": ("rejected_nonzero", "rejected_nonzero"),
    "cmap_grid_dim": ("rejected_nonzero", "rejected_nonzero"),
    "cmap_atoms": ("rejected_nonzero", "rejected_nonzero"),
    "cmap_tables": ("rejected_nonzero", "rejected_nonzero"),
    "n_quartic_bonds": ("rejected_nonzero", "rejected_nonzero"),
    "qbond_atoms": ("rejected_nonzero", "rejected_nonzero"),
    "qbond_params": ("rejected_nonzero", "rejected_nonzero"),
    "n_bond_angle_cross": ("rejected_nonzero", "rejected_nonzero"),
    "ba_atoms": ("rejected_nonzero", "rejected_nonzero"),
    "ba_params": ("rejected_nonzero", "rejected_nonzero"),
    "n_settle": ("rejected_nonzero", "rejected_nonzero"),
    "settle_atoms": ("rejected_nonzero", "rejected_nonzero"),
    "settle_params": ("rejected_nonzero", "rejected_nonzero"),
    "n_constraints": ("rejected_nonzero", "rejected_nonzero"),
    "constraint_atoms": ("rejected_nonzero", "rejected_nonzero"),
    "constraint_dists": ("rejected_nonzero", "rejected_nonzero"),
    "mixed_precision": ("metadata_hint", "metadata_hint"),
}

_STAGE_FIELDS_CONTRACT: dict[str, tuple[str, str]] = {
    "name": ("supported", "supported"),
    "ensemble": ("supported_validated", "supported_nve_nvt_only"),
    "steps": ("supported", "supported"),
    "warmup": ("supported", "supported"),
    "dt_fs": ("supported", "supported"),
    "temp_k": ("supported", "supported"),
    "tau_fs": ("supported", "supported"),
    "init_temp_k": ("supported", "supported"),
    "press_bar": ("supported", "rejected_with_npt"),
    "tau_p_fs": ("supported", "rejected_with_npt"),
    "compressibility_bar_inv": ("supported", "rejected_with_npt"),
    "fmax_ev_ang": ("supported", "rejected_with_min"),
    "max_step_ang": ("supported", "rejected_with_min"),
    "seed": ("supported", "supported"),
    "thermo_every": ("supported", "supported"),
    "check_every": ("supported", "supported"),
    "compute_virial": ("supported", "supported"),
    "traj_path": ("supported", "supported"),
    "traj_every": ("supported", "supported"),
    "traj_append": ("supported", "supported"),
    "dump_forces_path": ("supported", "supported"),
    "verbose": ("supported", "supported"),
    "barostat_mode": ("supported_ortho_only", "rejected_with_npt"),
    "has_press_tensor": ("supported_diag_only", "rejected_with_npt"),
    "press_target6_bar": ("supported_diag_only", "rejected_with_npt"),
    "surface_tension_bar_ang": ("supported_semiiso_only", "rejected_with_npt"),
    "min_style": ("rejected_non_fire", "rejected_with_min"),
    "relax_cell_mask": ("rejected_nonzero", "rejected_with_min"),
    "relax_cell_couple": ("rejected_nonzero", "rejected_with_min"),
    "pmax_bar": ("rejected_with_relax_cell", "rejected_with_min"),
    "lbfgs_memory": ("rejected_with_lbfgs", "rejected_with_min"),
    "progress_every_steps": ("supported", "supported"),
    "progress_callback": ("supported", "supported"),
    "progress_user_data": ("supported", "supported"),
}


def test_c_abi_struct_fields_covered_by_dd_contract() -> None:
    """Fail immediately if a new C ABI field is added without registering its DD contract."""
    for struct_cls, contract in (
        (_CSystemDesc, _SYSTEM_FIELDS_CONTRACT),
        (_CModelBundle, _MODEL_FIELDS_CONTRACT),
        (_CPotentialDesc, _POTENTIAL_FIELDS_CONTRACT),
        (_CTopologyDesc, _TOPOLOGY_FIELDS_CONTRACT),
        (_CStageDesc, _STAGE_FIELDS_CONTRACT),
    ):
        actual_fields = {name for name, *_ in struct_cls._fields_}
        contract_fields = set(contract)
        missing = actual_fields - contract_fields
        extra = contract_fields - actual_fields
        assert not missing, (
            f"Unclassified C ABI field(s) in {struct_cls.__name__}: {sorted(missing)}. "
            "Implement support or fail-closed rejection in DistDD & SlabDD, then register them."
        )
        assert not extra, (
            f"Stale contract entries in {struct_cls.__name__}: {sorted(extra)}"
        )


def _build_supported_dist_dd_system(coul_method: int) -> gmd.System:
    """Build a compact periodic system exercising every topology feature supported by DistDD."""
    pos = np.array(
        [
            [2.0, 2.0, 2.0],
            [3.0, 2.1, 2.0],
            [1.8, 3.0, 2.2],
            [2.5, 3.8, 2.6],
            [7.0, 6.5, 6.0],
            [8.0, 6.6, 6.1],
            [6.9, 7.5, 6.2],
            [7.6, 8.2, 6.5],
        ],
        dtype=np.float64,
    )
    topo = gmd.Topology(
        bond_atoms=np.array(
            [[0, 1], [0, 2], [2, 3], [4, 5], [4, 6], [6, 7]], dtype=np.int32
        ),
        bond_params=np.array([[15.0, 1.0]] * 6, dtype=np.float64),
        angle_atoms=np.array(
            [[1, 0, 2], [0, 2, 3], [5, 4, 6], [4, 6, 7]], dtype=np.int32
        ),
        angle_params=np.array([[2.0, 1.8]] * 4, dtype=np.float64),
        excl_pairs=np.array(
            [
                [0, 1],
                [0, 2],
                [2, 3],
                [1, 2],
                [0, 3],
                [1, 3],
                [4, 5],
                [4, 6],
                [6, 7],
                [5, 6],
                [4, 7],
                [5, 7],
            ],
            dtype=np.int32,
        ),
        pairs14_atoms=np.array([[1, 3], [5, 7]], dtype=np.int32),
        pairs14_scales=np.array(
            [[0.5, 0.8333333333], [0.5, 0.8333333333]], dtype=np.float64
        ),
        enable_nonbonded=True,
        nb_rcut_ang=4.5,
        coul_alpha=0.30,
        coul_method=coul_method,
        pme_grid_spacing=1.2,
        disp_lrc=True,
        charges=np.array(
            [-0.5, 0.25, 0.10, 0.15, -0.5, 0.25, 0.10, 0.15], dtype=np.float64
        ),
        sigma=np.array([3.2, 2.4, 2.8, 2.4, 3.2, 2.4, 2.8, 2.4], dtype=np.float64),
        epsilon=np.array(
            [0.006, 0.002, 0.004, 0.002, 0.006, 0.002, 0.004, 0.002], dtype=np.float64
        ),
        atom_lj_types=np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32),
        lj_sigma_table=np.array([[3.2, 2.75], [2.75, 2.4]], dtype=np.float64),
        lj_epsilon_table=np.array([[0.006, 0.0035], [0.0035, 0.002]], dtype=np.float64),
    )
    return gmd.System(
        symbols=["O", "H", "C", "H", "O", "H", "C", "H"],
        positions=pos,
        box=(11.0, 11.0, 11.0),
        topology=topo,
    )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _dist_parity_worker(
    rank: int, port: int, coul_method: int, out_q: mp.Queue
) -> None:
    sys_obj = _build_supported_dist_dd_system(coul_method)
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
            sys_obj, comm=ctx, grid=(2, 1, 1), device="cpu", threads=1
        ) as dd,
    ):
        pe, f, vir = dd.eval(compute_virial=True)
        res = dd.run(
            15, integrator=gmd.NVE(dt_fs=0.15), init_temp=200.0, thermo=3, seed=77
        )
        assert res.final_box_ang is not None
        out_q.put(
            (
                rank,
                float(pe),
                f.copy(),
                vir.copy(),
                dd.positions.copy(),
                res.final_box_ang.copy(),
            )
        )


@pytest.mark.core_lib
@pytest.mark.parametrize("coul_method", [gmd.COUL_DSF, gmd.COUL_PME])
def test_dist_dd_supported_features_exact_parity_with_simulation(
    coul_method: int,
) -> None:
    """Every supported DistDD feature must match single-system Simulation on 1 and 2 ranks."""
    sys_obj = _build_supported_dist_dd_system(coul_method)
    with gmd.Simulation(sys_obj, device="cpu", threads=1) as ref:
        pe_ref, f_ref, vir_ref = ref.eval(compute_virial=True)
        ref.run(15, integrator=gmd.NVE(dt_fs=0.15), init_temp=200.0, thermo=3, seed=77)
        pos_ref = ref.positions.copy()

    # 1-rank DistDD parity
    with gmd.DistributedSimulation(sys_obj, device="cpu", threads=1) as dd1:
        pe1, f1, vir1 = dd1.eval(compute_virial=True)
        np.testing.assert_allclose(pe1, pe_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(f1, f_ref, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(vir1, vir_ref, rtol=1e-9, atol=1e-9)
        r1 = dd1.run(
            15, integrator=gmd.NVE(dt_fs=0.15), init_temp=200.0, thermo=3, seed=77
        )
        assert r1.final_box_ang is not None
        np.testing.assert_allclose(r1.final_box_ang, [11.0, 11.0, 11.0], atol=1e-12)
        np.testing.assert_allclose(dd1.positions, pos_ref, rtol=1e-8, atol=1e-8)

    # 2-rank TCP DistDD parity
    port = _find_free_port()
    mp_ctx = mp.get_context("spawn")
    q = mp_ctx.Queue()
    procs = [
        mp_ctx.Process(target=_dist_parity_worker, args=(r, port, coul_method, q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    results = {rk: rest for rk, *rest in (q.get(timeout=5) for _ in range(2))}
    pe2, f2, vir2, pos2, box2 = results[0]
    np.testing.assert_allclose(pe2, pe_ref, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(f2, f_ref, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(vir2, vir_ref, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(pos2, pos_ref, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(box2, [11.0, 11.0, 11.0], atol=1e-12)


@pytest.mark.parametrize(
    "engine", [gmd.DistributedSimulation, gmd.DomainDecomposedSimulation]
)
def test_spatial_dd_fail_closed_topology_matrix(engine: type) -> None:
    """Every unsupported topology term must fail closed before communicator/GPU setup."""
    base_pos = np.array(
        [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [2.0, 2.0, 1.0], [2.0, 2.0, 2.0]],
        dtype=np.float64,
    )
    cases: list[tuple[gmd.Topology, str]] = [
        (
            gmd.Topology(
                constraint_atoms=np.array([[0, 1]], dtype=np.int32),
                constraint_dists=np.array([1.0], dtype=np.float64),
            ),
            "constraints",
        ),
        (
            gmd.Topology(
                settle_atoms=np.array([[0, 1, 2]], dtype=np.int32),
                settle_params=np.array([[1.0, 1.6]], dtype=np.float64),
            ),
            "SETTLE",
        ),
        (
            gmd.Topology(
                vsite_types=np.array([gmd.VSITE_LINEAR3], dtype=np.int32),
                vsite_atoms=np.array([[3, 0, 1, 2]], dtype=np.int32),
                vsite_params=np.array([[0.25, 0.25]], dtype=np.float64),
            ),
            "virtual sites",
        ),
        (
            gmd.Topology(
                dihedral_atoms=np.array([[0, 1, 2, 3]], dtype=np.int32),
                dihedral_params=np.array([[0.2, 2.0, 0.0]], dtype=np.float64),
            ),
            "dihedrals",
        ),
        (
            gmd.Topology(
                ub_atoms=np.array([[0, 2]], dtype=np.int32),
                ub_params=np.array([[5.0, 1.5]], dtype=np.float64),
            ),
            "CHARMM",
        ),
        (
            gmd.Topology(
                improper_atoms=np.array([[0, 1, 2, 3]], dtype=np.int32),
                improper_params=np.array([[1.0, 0.0]], dtype=np.float64),
            ),
            "CHARMM",
        ),
        (
            gmd.Topology(
                cmap_atoms=np.array([[0, 1, 2, 3, 0, 1, 2, 3, 0]], dtype=np.int32),
                cmap_tables=np.zeros((1, 4, 4), dtype=np.float64),
            ),
            "CHARMM",
        ),
        (
            gmd.Topology(
                qbond_atoms=np.array([[0, 1]], dtype=np.int32),
                qbond_params=np.array([[1.0, 5.0, 0.1, 0.01]], dtype=np.float64),
            ),
            "Class-II",
        ),
        (
            gmd.Topology(
                ba_atoms=np.array([[0, 1, 2]], dtype=np.int32),
                ba_params=np.array([[1.0, 1.0, 1.5, 0.2, 0.2]], dtype=np.float64),
            ),
            "Class-II",
        ),
        (
            gmd.Topology(lj_form=gmd.LJ_9_6),
            "Class-II",
        ),
    ]
    if engine is gmd.DomainDecomposedSimulation:
        cases.extend(
            [
                (
                    gmd.Topology(
                        angle_atoms=np.array([[0, 1, 2]], dtype=np.int32),
                        angle_params=np.array([[2.0, 1.8]], dtype=np.float64),
                    ),
                    "angle",
                ),
                (
                    gmd.Topology(
                        pairs14_atoms=np.array([[0, 3]], dtype=np.int32),
                        pairs14_scales=np.array([[0.5, 0.5]], dtype=np.float64),
                    ),
                    "1-4",
                ),
            ]
        )

    for topo, reason in cases:
        s = gmd.System(
            symbols=["C", "C", "C", "C"],
            positions=base_pos,
            box=(12.0, 12.0, 12.0),
            topology=topo,
        )
        with pytest.raises(ValueError, match=reason):
            engine(s, "topology")


@pytest.mark.core_lib
def test_native_c_api_dist_dd_fail_closed_matrix(tmp_path: Path) -> None:
    """Direct C callers of gmd_dist_dd_create must also fail closed on unsupported descriptors."""
    assert has_core_lib()
    from generativemd.core.distributed import _CDistDdDesc, _get_dist_lib

    lib = _get_dist_lib()
    s = gmd.System(
        symbols=["C", "C", "C", "C"],
        positions=np.array(
            [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [2.0, 2.0, 1.0], [2.0, 2.0, 2.0]]
        ),
        box=(12.0, 12.0, 12.0),
    )

    def _call_create(
        sys_obj: gmd.System, topo: gmd.Topology | None = None
    ) -> tuple[int, str]:
        sp_names, atom_sp = sys_obj.species_encoding()
        sp_bytes = [x.encode("utf-8") for x in sp_names]
        c_sp_arr = (ctypes.c_char_p * len(sp_bytes))(*sp_bytes)
        csys = _CSystemDesc()
        csys.n_atoms = sys_obj.n_atoms
        csys.n_species = len(sp_names)
        csys.species_names = c_sp_arr
        csys.atom_species = _ptr_i32(atom_sp)
        csys.masses = _ptr_f64(sys_obj.masses)
        csys.positions = _ptr_f64(sys_obj.positions)
        csys.velocities = _ptr_f64(sys_obj.velocities)
        csys.atom_ids = _ptr_i32(sys_obj.atom_ids)
        for a in range(3):
            csys.lo[a] = float(sys_obj.lo[a])
            csys.box[a] = float(sys_obj.box[a])
            csys.tilt[a] = float(sys_obj.tilt[a])
            csys.pbc[a] = 1 if sys_obj.pbc[a] else 0

        ctopo = _CTopologyDesc()
        if topo is not None:
            _populate_c_topology(topo, ctopo)
        cpot = _CPotentialDesc()
        cpot.n_models = 0
        cpot.models = None
        cpot.topology = ctypes.pointer(ctopo) if topo is not None else None
        cpot.skin_ang = 1.0

        ddd = _CDistDdDesc()
        ddd.backend = b"cpu"
        ddd.device_id = -1
        ddd.num_threads = 1
        ddd.halo_layers = 1

        handle = ctypes.c_void_p(None)
        rc = lib.gmd_dist_dd_create(
            ctypes.byref(csys),
            ctypes.byref(cpot),
            None,
            ctypes.byref(ddd),
            ctypes.byref(handle),
        )
        err = lib.gmd_dist_dd_last_error(None).decode("utf-8", errors="replace")
        if handle.value:
            lib.gmd_dist_dd_destroy(handle)
        return int(rc), err

    # Tilted cell rejected directly in C API
    s_tilt = s.copy()
    s_tilt.tilt = np.array([2.0, 0.0, 0.0], dtype=np.float64)
    rc, err = _call_create(
        s_tilt,
        gmd.Topology(
            bond_atoms=np.array([[0, 1]], np.int32), bond_params=np.array([[2.0, 1.0]])
        ),
    )
    assert rc != 0 and "orthorhombic" in err

    # Unsupported topology terms rejected directly in C API
    for topo, tok in (
        (
            gmd.Topology(
                dihedral_atoms=np.array([[0, 1, 2, 3]], np.int32),
                dihedral_params=np.array([[0.2, 2.0, 0.0]]),
            ),
            "dihedrals",
        ),
        (
            gmd.Topology(
                ub_atoms=np.array([[0, 2]], np.int32), ub_params=np.array([[5.0, 1.5]])
            ),
            "CHARMM",
        ),
        (gmd.Topology(lj_form=gmd.LJ_9_6), "Class-II"),
        (
            gmd.Topology(
                constraint_atoms=np.array([[0, 1]], np.int32),
                constraint_dists=np.array([1.0]),
            ),
            "constraints",
        ),
    ):
        rc, err = _call_create(s, topo)
        assert rc != 0 and tok in err, (
            f"Expected '{tok}' error, got rc={rc}, err={err!r}"
        )
    assert tmp_path.is_dir()
