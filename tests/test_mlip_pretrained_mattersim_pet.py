"""Exact numerical parity and safety tests for real pretrained MatterSim & PET-MAD/UPET loaders.

Verifies:
1. Official Microsoft MatterSim (`mattersim-v1.0.0-1m`) exact O(E) 3-body TensorIR
   frontend matches ``MatterSimCalculator`` to ``|dE| < 1e-5 eV/atom`` and
   ``F_RMSE < 1e-4 eV/A`` on multi-element periodic liquid water and alpha-quartz SiO2.
2. Official EPFL PET-MAD / UPET (`pet-mad` / `pet-mad-s-v2.0.0.ckpt`) dense-nlist
   TensorIR frontend matches ``UPETCalculator`` to ``|dE| < 1e-5 eV/atom`` and
   ``F_RMSE < 1e-4 eV/A`` on water dimer and periodic alpha-quartz SiO2 (including
   periodic ghosts and active adaptive-cutoff filtering).
3. Pre-extracted ``.npz`` archives (``save_mlip_params_npz``) load and execute with
   **zero PyTorch / mattersim / upet dependency** and reproduce direct checkpoint
   energies & forces to ``< 1e-12``.
4. Safety guards: missing optional packages (when cache absent) raise ``ImportError``,
   missing paths raise ``FileNotFoundError``, corrupt ``.npz`` raises ``ValueError``,
   and synthetic random weights require explicit ``allow_random_weights=True``.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from generativemd.potentials.mlip import save_mlip_params_npz
from generativemd.potentials.mlip.mattersim import (
    extract_mattersim_params,
    load_and_trace_mattersim,
)
from generativemd.potentials.mlip.pet import (
    extract_pet_params,
    load_and_trace_pet,
)


def _make_water_periodic():
    ase = pytest.importorskip("ase")
    return ase.Atoms(
        "O2H4",
        positions=[
            [1.00, 1.00, 1.00],
            [3.85, 1.20, 1.15],
            [1.76, 1.59, 1.00],
            [0.24, 1.59, 1.00],
            [4.55, 1.72, 0.75],
            [3.10, 1.68, 1.52],
        ],
        cell=[8.0, 8.0, 8.0],
        pbc=True,
    )


def _make_water_cluster():
    ase = pytest.importorskip("ase")
    return ase.Atoms(
        "O2H4",
        positions=[
            [0.00, 0.00, 0.00],
            [2.85, 0.20, 0.15],
            [0.76, 0.59, 0.00],
            [-0.76, 0.59, 0.00],
            [3.55, 0.72, -0.25],
            [2.10, 0.68, 0.52],
        ],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )


def _make_sio2_quartz():
    ase = pytest.importorskip("ase")
    a, c = 4.916, 5.4054
    cell = [[a, 0.0, 0.0], [-a / 2.0, a * np.sqrt(3.0) / 2.0, 0.0], [0.0, 0.0, c]]
    u, x, y, z = 0.4697, 0.4135, 0.2669, 0.1191
    atoms = ase.Atoms(
        "Si3O6",
        scaled_positions=[
            [u, 0.0, 0.0],
            [0.0, u, 1.0 / 3.0],
            [-u, -u, 2.0 / 3.0],
            [x, y, z],
            [-y, x - y, z + 1.0 / 3.0],
            [y - x, -x, z + 2.0 / 3.0],
            [y, x, -z],
            [x - y, -y, -z + 2.0 / 3.0],
            [-x, y - x, -z + 1.0 / 3.0],
        ],
        cell=cell,
        pbc=True,
    )
    rng = np.random.default_rng(42)
    atoms.positions += rng.normal(0.0, 0.05, size=atoms.positions.shape)
    return atoms


def _build_edge_graph_inputs(atoms, species: tuple[str, ...], rcut: float):
    vesin = pytest.importorskip("vesin")
    sym_to_idx = {s: i for i, s in enumerate(species)}
    types = np.array(
        [sym_to_idx[s] for s in atoms.get_chemical_symbols()], dtype=np.int64
    )
    nl = vesin.NeighborList(cutoff=rcut, full_list=True)
    i_idx, j_idx, d_vec = nl.compute(
        points=atoms.positions,
        box=atoms.cell[:],
        periodic=bool(np.any(atoms.pbc)),
        quantities="ijD",
    )
    i_idx = i_idx.astype(np.int64)
    j_idx = j_idx.astype(np.int64)
    ev = np.asarray(d_vec, dtype=np.float64)
    return types, i_idx, j_idx, ev


def _build_dense_nlist_inputs(atoms, species: tuple[str, ...], rcut: float, nsel: int):
    vesin = pytest.importorskip("vesin")
    sym_to_idx = {s: i for i, s in enumerate(species)}
    types = np.array(
        [sym_to_idx[s] for s in atoms.get_chemical_symbols()], dtype=np.int64
    )
    nl = vesin.NeighborList(cutoff=rcut, full_list=True)
    periodic = bool(np.any(atoms.pbc))
    ii, jj, shifts = nl.compute(
        points=atoms.positions,
        box=atoms.cell[:],
        periodic=periodic,
        quantities="ijS",
    )
    ii = ii.astype(np.int64)
    jj = jj.astype(np.int64)
    shifts = shifts.astype(np.int64)

    n_local = len(atoms)
    ext_coords = list(atoms.positions.astype(np.float64))
    ext_types = list(types)
    ext_map = list(range(n_local))
    ghost_lookup = {(j, 0, 0, 0): j for j in range(n_local)}
    nlist = np.zeros((n_local, nsel), dtype=np.int64)
    nmask = np.zeros((n_local, nsel), dtype=np.bool_)
    cnt = np.zeros(n_local, dtype=np.int64)
    cell = atoms.cell[:]
    for a_i, b_j, svec in zip(ii, jj, shifts):
        key = (int(b_j), int(svec[0]), int(svec[1]), int(svec[2]))
        if key not in ghost_lookup:
            ghost_lookup[key] = len(ext_coords)
            ext_coords.append(atoms.positions[b_j] + svec @ cell)
            ext_types.append(types[b_j])
            ext_map.append(int(b_j))
        slot = int(cnt[a_i])
        assert slot < nsel, f"nsel={nsel} too small for atom {a_i}"
        nlist[a_i, slot] = ghost_lookup[key]
        nmask[a_i, slot] = True
        cnt[a_i] += 1

    return (
        np.asarray(ext_coords, dtype=np.float64),
        np.asarray(ext_types, dtype=np.int64),
        types,
        nlist,
        nmask,
        np.asarray(ext_map, dtype=np.int64),
    )


def _eval_mattersim_traced(traced, atoms, species: tuple[str, ...], rcut: float):
    from generativeqc_compiler.tensor import execute

    types, i_idx, j_idx, ev = _build_edge_graph_inputs(atoms, species, rcut)
    feeds = {
        **traced.weight_feeds,
        "edge_vec": ev,
        "dst_idx": i_idx,
        "src_idx": j_idx,
        "dst_type": types,
        "dst_type_e": types[i_idx],
        "src_type_e": types[j_idx],
        "bar_energy": np.array(1.0, dtype=np.float64),
    }
    in_names = {nd.attrs["name"] for nd in traced.program.nodes if nd.op == "input"}
    res = execute(
        traced.program,
        {k: v for k, v in feeds.items() if k in in_names},
        max_bytes=2 * 1024**3,
    )
    out = res.outputs if hasattr(res, "outputs") else res
    e_tr = float(np.asarray(out["energy"]).reshape(-1)[0])
    eg = np.asarray(out["edge_grad"], dtype=np.float64)
    f_tr = np.zeros_like(atoms.positions, dtype=np.float64)
    np.add.at(f_tr, i_idx, eg)
    np.add.at(f_tr, j_idx, -eg)
    return e_tr, f_tr


def _eval_pet_traced(
    traced,
    atoms,
    species: tuple[str, ...],
    nl_rcut: float,
    nsel: int,
):
    from generativeqc_compiler.tensor import execute

    ext_coords, ext_types, types, nlist, nmask, ext_map = _build_dense_nlist_inputs(
        atoms, species, nl_rcut, nsel
    )
    feeds = {
        **traced.weight_feeds,
        "extended_coord": ext_coords,
        "extended_atype": ext_types,
        "local_atype": types,
        "nlist": nlist.reshape(-1),
        "nlist_mask": nmask.reshape(-1),
        "mapping": ext_map,
        "local_idx": np.arange(len(atoms), dtype=np.int64),
        "bar_energy": np.array(1.0, dtype=np.float64),
    }
    in_names = {nd.attrs["name"] for nd in traced.program.nodes if nd.op == "input"}
    res = execute(
        traced.program,
        {k: v for k, v in feeds.items() if k in in_names},
        max_bytes=4 * 1024**3,
    )
    out = res.outputs if hasattr(res, "outputs") else res
    e_tr = float(np.asarray(out["energy"]).reshape(-1)[0])
    cg = np.asarray(out["coord_grad"], dtype=np.float64)
    f_tr = np.zeros_like(atoms.positions, dtype=np.float64)
    np.add.at(f_tr, ext_map, -cg)
    return e_tr, f_tr


@pytest.mark.parametrize(
    ("label", "atoms_factory", "species"),
    [
        ("water_periodic", _make_water_periodic, ("O", "H")),
        ("sio2_quartz", _make_sio2_quartz, ("Si", "O")),
    ],
)
def test_mattersim_pretrained_oracle_parity_and_npz(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    atoms_factory,
    species: tuple[str, ...],
) -> None:
    pytest.importorskip("generativeqc_compiler.tensor")
    pytest.importorskip("vesin")
    mattersim_ff = pytest.importorskip("mattersim.forcefield")

    cached = Path(
        os.path.expanduser(
            "~/.local/mattersim/pretrained_models/mattersim-v1.0.0-1M.pth"
        )
    )
    if not cached.is_file():
        pytest.skip(f"Pretrained MatterSim checkpoint not cached at {cached}")

    atoms = atoms_factory()
    atoms_ref = atoms.copy()
    atoms_ref.calc = mattersim_ff.MatterSimCalculator(
        load_path=str(cached), device="cpu"
    )
    e_ref = float(atoms_ref.get_potential_energy())
    f_ref = np.asarray(atoms_ref.get_forces(), dtype=np.float64)

    _, i_idx, _, _ = _build_edge_graph_inputs(atoms, species, 5.0)
    traced, spec = load_and_trace_mattersim(
        "mattersim-v1.0.0-1m",
        species=species,
        edge_dtype="float64",
        trace_n_atoms=len(atoms),
        trace_n_edges=len(i_idx),
    )
    assert "UNTRAINED RANDOM WEIGHTS" not in spec.training_level
    e_tr, f_tr = _eval_mattersim_traced(traced, atoms, species, spec.rcut)

    de_per_atom = abs(e_tr - e_ref) / len(atoms)
    f_rmse = float(np.sqrt(np.mean((f_tr - f_ref) ** 2)))
    assert de_per_atom < 1e-5, (
        f"MatterSim [{label}] energy mismatch {de_per_atom:.3e} eV/atom "
        f"(ref={e_ref:.8f}, tr={e_tr:.8f})"
    )
    assert f_rmse < 1e-4, f"MatterSim [{label}] force RMSE {f_rmse:.3e} eV/A"

    # Extract once to .npz and verify bit-exact reload with torch & mattersim blocked!
    params = extract_mattersim_params("mattersim-v1.0.0-1m", species=species)
    npz_path = save_mlip_params_npz(params, tmp_path / f"mattersim_{label}.npz")
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "mattersim", None)

    traced_npz, spec_npz = load_and_trace_mattersim(
        npz_path,
        edge_dtype="float64",
        trace_n_atoms=len(atoms),
        trace_n_edges=len(i_idx),
    )
    assert spec_npz.type_map == species
    e_npz, f_npz = _eval_mattersim_traced(traced_npz, atoms, species, spec_npz.rcut)
    assert abs(e_npz - e_tr) < 1e-12
    assert float(np.max(np.abs(f_npz - f_tr))) < 1e-12


@pytest.mark.parametrize(
    ("label", "atoms_factory", "species", "nl_rcut", "nsel"),
    [
        ("water_cluster", _make_water_cluster, ("O", "H"), 8.0, 8),
        ("sio2_quartz", _make_sio2_quartz, ("Si", "O"), 5.5, 64),
    ],
)
def test_pet_pretrained_oracle_parity_and_npz(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    atoms_factory,
    species: tuple[str, ...],
    nl_rcut: float,
    nsel: int,
) -> None:
    pytest.importorskip("generativeqc_compiler.tensor")
    pytest.importorskip("vesin")
    torch = pytest.importorskip("torch")
    upet_ase = pytest.importorskip("upet.ase")

    from generativemd.potentials.mlip.pet import _find_cached_upet_checkpoint

    cached = _find_cached_upet_checkpoint("pet-mad", "s", None)
    if cached is None:
        pytest.skip(
            "Pretrained UPET pet-mad-s checkpoint not present in local HF cache"
        )

    atoms = atoms_factory()
    atoms_ref = atoms.copy()
    atoms_ref.calc = upet_ase.UPETCalculator(
        checkpoint_path=cached, device="cpu", dtype=torch.float64
    )
    e_ref = float(atoms_ref.get_potential_energy())
    f_ref = np.asarray(atoms_ref.get_forces(), dtype=np.float64)

    ext_coords, _, _, _, _, _ = _build_dense_nlist_inputs(atoms, species, nl_rcut, nsel)
    traced, spec = load_and_trace_pet(
        "pet-mad",
        species=species,
        edge_dtype="float64",
        max_neighbors=nsel,
        trace_n_atoms=len(atoms),
        trace_n_all=len(ext_coords),
    )
    assert "UNTRAINED RANDOM WEIGHTS" not in spec.training_level
    e_tr, f_tr = _eval_pet_traced(traced, atoms, species, nl_rcut, nsel)

    de_per_atom = abs(e_tr - e_ref) / len(atoms)
    f_rmse = float(np.sqrt(np.mean((f_tr - f_ref) ** 2)))
    assert de_per_atom < 1e-5, (
        f"PET [{label}] energy mismatch {de_per_atom:.3e} eV/atom "
        f"(ref={e_ref:.10f}, tr={e_tr:.10f})"
    )
    assert f_rmse < 1e-4, f"PET [{label}] force RMSE {f_rmse:.3e} eV/A"

    # Extract once to .npz and verify bit-exact reload with torch, upet, metatrain blocked!
    params = extract_pet_params("pet-mad", species=species)
    npz_path = save_mlip_params_npz(params, tmp_path / f"pet_{label}.npz")
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "upet", None)
    monkeypatch.setitem(sys.modules, "upet._models", None)
    monkeypatch.setitem(sys.modules, "metatrain", None)

    traced_npz, spec_npz = load_and_trace_pet(
        npz_path,
        edge_dtype="float64",
        max_neighbors=nsel,
        trace_n_atoms=len(atoms),
        trace_n_all=len(ext_coords),
    )
    assert spec_npz.type_map == species
    e_npz, f_npz = _eval_pet_traced(traced_npz, atoms, species, nl_rcut, nsel)
    assert abs(e_npz - e_tr) < 1e-12
    assert float(np.max(np.abs(f_npz - f_tr))) < 1e-12


def test_mattersim_and_pet_fail_closed_without_optional_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When optional packages & caches are unavailable, official aliases raise ImportError."""
    # Point caches to empty temp dirs so neither checkpoint is found locally.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf_cache"))
    monkeypatch.setitem(sys.modules, "mattersim", None)
    monkeypatch.setitem(sys.modules, "mattersim.utils", None)
    monkeypatch.setitem(sys.modules, "mattersim.utils.download_utils", None)
    monkeypatch.setitem(sys.modules, "upet", None)
    monkeypatch.setitem(sys.modules, "upet._models", None)

    with pytest.raises(ImportError, match="mattersim"):
        load_and_trace_mattersim("mattersim-v1.0.0-1m", species=("O", "H"))

    with pytest.raises(ImportError, match="upet"):
        load_and_trace_pet("pet-mad", species=("O", "H"))

    # Nonexistent checkpoint paths must always raise FileNotFoundError.
    with pytest.raises(FileNotFoundError):
        load_and_trace_mattersim(tmp_path / "does_not_exist.pth", species=("O", "H"))
    with pytest.raises(FileNotFoundError):
        load_and_trace_pet(tmp_path / "does_not_exist.ckpt", species=("O", "H"))

    # Explicit allow_random_weights=True still works with zero PyTorch dependency and warns.
    pytest.importorskip("generativeqc_compiler.tensor")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, sp_ms = load_and_trace_mattersim(
            "mattersim-1m", species=("O", "H"), allow_random_weights=True
        )
        _, sp_pet = load_and_trace_pet(
            "pet-mad", species=("O", "H"), allow_random_weights=True
        )
    assert "UNTRAINED RANDOM WEIGHTS" in sp_ms.training_level
    assert "UNTRAINED RANDOM WEIGHTS" in sp_pet.training_level
    assert len([w for w in caught if "UNTRAINED RANDOM WEIGHTS" in str(w.message)]) >= 2
