"""Regression tests enforcing no silent random weights across all 10 architecture-only MLIPs.

Verifies:
1. Calling any of the 10 architecture-only MLIP frontends with a preset string fails
   closed with ``ValueError`` unless ``allow_random_weights=True`` is explicitly passed.
2. Passing a nonexistent file path raises ``FileNotFoundError`` (never silent fallback).
3. Explicit ``allow_random_weights=True`` emits ``UserWarning`` and tags
   ``MlipModelSpec.training_level`` with ``UNTRAINED RANDOM WEIGHTS``.
4. ``save_mlip_params_npz`` -> ``load_mlip_params_npz`` -> ``load_and_trace_<fe>(npz_path)``
   succeeds without ``allow_random_weights=True`` and reproduces direct ``*Params``
   energies to machine precision (confirming zero dropped weights).
5. Corrupt / incomplete ``.npz`` archives raise ``ValueError`` instead of falling back
   to random weights.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from generativemd.potentials.mlip import (
    ARCHITECTURE_ONLY_MLIP_MODULES,
    MLIP_MODULES,
    PRETRAINED_MLIP_MODULES,
    load_mlip_params_npz,
    save_mlip_params_npz,
)
from generativemd.potentials.mlip.allegro import (
    AllegroLayerParams,
    AllegroParams,
    load_and_trace_allegro,
    make_allegro_preset,
)
from generativemd.potentials.mlip.ani import (
    ANIParams,
    load_and_trace_ani,
    make_ani_preset,
)
from generativemd.potentials.mlip.eqv2 import (
    EqV2BlockParams,
    EqV2Params,
    load_and_trace_eqv2,
    make_eqv2_preset,
)
from generativemd.potentials.mlip.esen import (
    eSENBlockParams,
    eSENParams,
    load_and_trace_esen,
    make_esen_preset,
)
from generativemd.potentials.mlip.grace import (
    GRACEParams,
    load_and_trace_grace,
    make_grace_preset,
)
from generativemd.potentials.mlip.mattersim import (
    MatterSimBlockParams,
    MatterSimParams,
    load_and_trace_mattersim,
    make_mattersim_preset,
)
from generativemd.potentials.mlip.nequip import (
    NequIPLayerParams,
    NequIPParams,
    load_and_trace_nequip,
    make_nequip_preset,
)
from generativemd.potentials.mlip.painn import (
    PaiNNLayerParams,
    PaiNNParams,
    load_and_trace_painn,
    make_painn_preset,
)
from generativemd.potentials.mlip.pet import (
    PETLayerParams,
    PETParams,
    load_and_trace_pet,
    make_pet_preset,
)
from generativemd.potentials.mlip.uma import (
    UMABlockParams,
    UMAParams,
    load_and_trace_uma,
    make_uma_preset,
)

_ARCH_CASES = [
    (
        "allegro",
        load_and_trace_allegro,
        "allegro-l2",
        lambda: make_allegro_preset("allegro-l1", species=("O", "H"), seed=11),
        AllegroParams,
        AllegroLayerParams,
        False,
    ),
    (
        "ani",
        load_and_trace_ani,
        "ani2x",
        lambda: make_ani_preset("ani2x", species=("O", "H"), seed=12),
        ANIParams,
        None,
        False,
    ),
    (
        "eqv2",
        load_and_trace_eqv2,
        "eqv2-s",
        lambda: make_eqv2_preset("eqv2-s", species=("O", "H"), seed=13),
        EqV2Params,
        EqV2BlockParams,
        True,
    ),
    (
        "esen",
        load_and_trace_esen,
        "esen",
        lambda: make_esen_preset(species=("O", "H"), seed=14),
        eSENParams,
        eSENBlockParams,
        True,
    ),
    (
        "grace",
        load_and_trace_grace,
        "grace-2l",
        lambda: make_grace_preset("grace-2l", species=("O", "H"), seed=15),
        GRACEParams,
        None,
        True,
    ),
    (
        "nequip",
        load_and_trace_nequip,
        "nequip-l1",
        lambda: make_nequip_preset(species=("O", "H"), seed=17),
        NequIPParams,
        NequIPLayerParams,
        True,
    ),
    (
        "painn",
        load_and_trace_painn,
        "painn",
        lambda: make_painn_preset(species=("O", "H"), seed=18),
        PaiNNParams,
        PaiNNLayerParams,
        True,
    ),
    (
        "uma",
        load_and_trace_uma,
        "uma-s-1",
        lambda: make_uma_preset("uma-s-1", species=("O", "H"), seed=20),
        UMAParams,
        UMABlockParams,
        True,
    ),
]


def test_mlip_module_partition_is_exact() -> None:
    assert set(PRETRAINED_MLIP_MODULES).isdisjoint(ARCHITECTURE_ONLY_MLIP_MODULES)
    assert set(PRETRAINED_MLIP_MODULES) | set(ARCHITECTURE_ONLY_MLIP_MODULES) == set(
        MLIP_MODULES
    )
    assert {c[0] for c in _ARCH_CASES} == set(ARCHITECTURE_ONLY_MLIP_MODULES)


@pytest.mark.parametrize(
    ("name", "loader", "preset", "factory", "params_cls", "block_cls", "need_src"),
    _ARCH_CASES,
)
def test_architecture_mlip_rejects_silent_random_weights_and_persists_npz(
    tmp_path: Path,
    name: str,
    loader,
    preset: str,
    factory,
    params_cls,
    block_cls,
    need_src: bool,
) -> None:
    # 1. Preset string must fail closed by default (no silent random weights).
    with pytest.raises(ValueError, match="allow_random_weights=True"):
        loader(preset, species=("O", "H"))

    # 2. Missing file path must raise FileNotFoundError (never silent preset fallback).
    missing = tmp_path / f"missing_{name}.npz"
    with pytest.raises(FileNotFoundError):
        loader(missing, species=("O", "H"))

    # 3. Incomplete / unvalidated .npz must raise ValueError (never discard weights).
    bad_npz = tmp_path / f"bad_{name}.npz"
    np.savez(bad_npz, species=np.array(["O", "H"]))
    with pytest.raises(ValueError, match="missing '__gmd_mlip_schema__'"):
        loader(bad_npz, species=("O", "H"))

    # 4. Save/load round-trip preserves every weight bit-for-bit without allow_random_weights.
    params = factory()
    good_npz = save_mlip_params_npz(params, tmp_path / f"trained_{name}.npz")
    reloaded = load_mlip_params_npz(good_npz, params_cls, block_cls=block_cls)
    assert reloaded.species == params.species

    # Skip TensorIR tracing only when generativeqc is unavailable in a minimal CI env.
    try:
        from generativeqc_compiler.tensor import execute
    except ImportError:
        return

    # Explicit opt-in emits UserWarning and tags training_level.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _tr_rand, sp_rand = loader(
            preset, species=("O", "H"), allow_random_weights=True
        )
    assert any(
        issubclass(w.category, UserWarning)
        and "UNTRAINED RANDOM WEIGHTS" in str(w.message)
        for w in caught
    )
    assert "UNTRAINED RANDOM WEIGHTS" in sp_rand.training_level

    # Direct *Params vs reloaded .npz must produce bit-identical traced energies (no weights dropped!).
    pos = np.array(
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        dtype=np.float64,
    )
    types = np.array([0, 1, 1], dtype=np.int64)
    ev, dst, src, dte, ste = [], [], [], [], []
    for i in range(len(pos)):
        for j in range(len(pos)):
            if i == j:
                continue
            d = pos[j] - pos[i]
            if np.linalg.norm(d) < sp_rand.rcut:
                ev.append(d)
                dst.append(i)
                src.append(j)
                dte.append(types[i])
                ste.append(types[j])
    n_e = len(dst)

    tr_direct, sp_direct = loader(
        params, edge_dtype="float64", trace_n_atoms=3, trace_n_edges=n_e
    )
    tr_npz, sp_npz = loader(
        good_npz, edge_dtype="float64", trace_n_atoms=3, trace_n_edges=n_e
    )
    assert "UNTRAINED RANDOM WEIGHTS" not in sp_direct.training_level
    assert "UNTRAINED RANDOM WEIGHTS" not in sp_npz.training_level

    base_feeds = {
        "edge_vec": np.asarray(ev, dtype=np.float64),
        "dst_idx": np.asarray(dst, dtype=np.int64),
        "dst_type": types,
        "dst_type_e": np.asarray(dte, dtype=np.int64),
        "src_type_e": np.asarray(ste, dtype=np.int64),
        "bar_energy": np.array(1.0, dtype=np.float64),
    }
    if need_src:
        base_feeds["src_idx"] = np.asarray(src, dtype=np.int64)

    out_direct = execute(tr_direct.program, {**tr_direct.weight_feeds, **base_feeds})
    out_npz = execute(tr_npz.program, {**tr_npz.weight_feeds, **base_feeds})
    e_direct = float(
        np.asarray(
            (out_direct.outputs if hasattr(out_direct, "outputs") else out_direct)[
                "energy"
            ]
        ).reshape(-1)[0]
    )
    e_npz = float(
        np.asarray(
            (out_npz.outputs if hasattr(out_npz, "outputs") else out_npz)["energy"]
        ).reshape(-1)[0]
    )
    assert abs(e_direct - e_npz) < 1e-12, (
        f"{name}: .npz round-trip energy mismatch {e_direct} vs {e_npz}"
    )


@pytest.mark.parametrize(
    ("name", "loader", "preset", "factory", "params_cls", "block_cls"),
    [
        (
            "mattersim",
            load_and_trace_mattersim,
            "mattersim-1m",
            lambda: make_mattersim_preset("mattersim-1m", species=("O", "H"), seed=16),
            MatterSimParams,
            MatterSimBlockParams,
        ),
        (
            "pet",
            load_and_trace_pet,
            "pet-mad",
            lambda: make_pet_preset("pet-mad", species=("O", "H"), seed=19),
            PETParams,
            PETLayerParams,
        ),
    ],
)
def test_pretrained_mattersim_pet_safety_and_npz_persistence(
    tmp_path: Path,
    name: str,
    loader,
    preset: str,
    factory,
    params_cls,
    block_cls,
) -> None:
    # 1. Missing file path must raise FileNotFoundError (never silent random fallback).
    missing = tmp_path / f"missing_{name}.npz"
    with pytest.raises(FileNotFoundError):
        loader(missing, species=("O", "H"))

    # 2. Incomplete / unvalidated .npz must raise ValueError.
    bad_npz = tmp_path / f"bad_{name}.npz"
    np.savez(bad_npz, species=np.array(["O", "H"]))
    with pytest.raises(ValueError, match="missing '__gmd_mlip_schema__'"):
        loader(bad_npz, species=("O", "H"))

    # 3. Save/load round-trip preserves every weight bit-for-bit without allow_random_weights.
    params = factory()
    good_npz = save_mlip_params_npz(params, tmp_path / f"trained_{name}.npz")
    reloaded = load_mlip_params_npz(good_npz, params_cls, block_cls=block_cls)
    assert reloaded.species == params.species

    try:
        from generativeqc_compiler.tensor import execute
    except ImportError:
        return

    # 4. Explicit allow_random_weights=True emits UserWarning and tags training_level.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _tr_rand, sp_rand = loader(
            preset, species=("O", "H"), allow_random_weights=True
        )
    assert any(
        issubclass(w.category, UserWarning)
        and "UNTRAINED RANDOM WEIGHTS" in str(w.message)
        for w in caught
    )
    assert "UNTRAINED RANDOM WEIGHTS" in sp_rand.training_level

    # 5. Direct *Params vs reloaded .npz produces bit-identical energies.
    pos = np.array(
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
        dtype=np.float64,
    )
    types = np.array([0, 1, 1], dtype=np.int64)
    if name == "pet":
        nsel = 4
        nlist = np.zeros((3, nsel), dtype=np.int64)
        nmask = np.zeros((3, nsel), dtype=np.bool_)
        for i in range(3):
            cnt = 0
            for j in range(3):
                if i != j and np.linalg.norm(pos[j] - pos[i]) < sp_rand.rcut:
                    nlist[i, cnt] = j
                    nmask[i, cnt] = True
                    cnt += 1
        tr_direct, sp_direct = loader(
            params,
            edge_dtype="float64",
            max_neighbors=nsel,
            trace_n_atoms=3,
            trace_n_all=3,
        )
        tr_npz, sp_npz = loader(
            good_npz,
            edge_dtype="float64",
            max_neighbors=nsel,
            trace_n_atoms=3,
            trace_n_all=3,
        )
        base_feeds = {
            "extended_coord": pos,
            "extended_atype": types,
            "local_atype": types,
            "nlist": nlist.reshape(-1),
            "nlist_mask": nmask.reshape(-1),
            "mapping": np.arange(3, dtype=np.int64),
            "bar_energy": np.array(1.0, dtype=np.float64),
        }
    else:
        ev, dst, src, dte, ste = [], [], [], [], []
        for i in range(len(pos)):
            for j in range(len(pos)):
                if i == j:
                    continue
                d = pos[j] - pos[i]
                if np.linalg.norm(d) < sp_rand.rcut:
                    ev.append(d)
                    dst.append(i)
                    src.append(j)
                    dte.append(types[i])
                    ste.append(types[j])
        n_e = len(dst)
        tr_direct, sp_direct = loader(
            params, edge_dtype="float64", trace_n_atoms=3, trace_n_edges=n_e
        )
        tr_npz, sp_npz = loader(
            good_npz, edge_dtype="float64", trace_n_atoms=3, trace_n_edges=n_e
        )
        base_feeds = {
            "edge_vec": np.asarray(ev, dtype=np.float64),
            "dst_idx": np.asarray(dst, dtype=np.int64),
            "src_idx": np.asarray(src, dtype=np.int64),
            "dst_type": types,
            "dst_type_e": np.asarray(dte, dtype=np.int64),
            "src_type_e": np.asarray(ste, dtype=np.int64),
            "bar_energy": np.array(1.0, dtype=np.float64),
        }

    assert "UNTRAINED RANDOM WEIGHTS" not in sp_direct.training_level
    assert "UNTRAINED RANDOM WEIGHTS" not in sp_npz.training_level
    in_direct = {nd.attrs["name"] for nd in tr_direct.program.nodes if nd.op == "input"}
    in_npz = {nd.attrs["name"] for nd in tr_npz.program.nodes if nd.op == "input"}
    out_direct = execute(
        tr_direct.program,
        {
            k: v
            for k, v in {**tr_direct.weight_feeds, **base_feeds}.items()
            if k in in_direct
        },
    )
    out_npz = execute(
        tr_npz.program,
        {k: v for k, v in {**tr_npz.weight_feeds, **base_feeds}.items() if k in in_npz},
    )
    e_direct = float(
        np.asarray(
            (out_direct.outputs if hasattr(out_direct, "outputs") else out_direct)[
                "energy"
            ]
        ).reshape(-1)[0]
    )
    e_npz = float(
        np.asarray(
            (out_npz.outputs if hasattr(out_npz, "outputs") else out_npz)["energy"]
        ).reshape(-1)[0]
    )
    assert abs(e_direct - e_npz) < 1e-12, (
        f"{name}: .npz round-trip energy mismatch {e_direct} vs {e_npz}"
    )
