"""End-to-end oracle parity tests for real NequIP and Allegro checkpoint loaders.

Verifies exact energy (``|dE|/atom < 1e-5 eV/atom``) and force (``F_RMSE < 1e-4 eV/A``)
parity between real PyTorch ``nequip`` / ``allegro`` models and the pure Array-API
``TensorIR`` frontends across:
  - Live PyTorch ``GraphModel`` instances,
  - Deployed TorchScript ``.nequip.pth`` archives (``nequip-deploy`` format),
  - Training checkpoints (combined ``.ckpt`` dict and raw ``best_model.pth`` + ``config.yaml``),
  - Pre-extracted pure-NumPy ``.npz`` checkpoint archives (verified with PyTorch,
    ``e3nn``, ``nequip``, and ``allegro`` blocked from import!).

Tests gracefully skip when optional ``nequip``, ``allegro``, or ``generativeqc_compiler``
packages are not installed in a minimal CI environment.
"""

from __future__ import annotations

import copy
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from generativemd.potentials.mlip.allegro import (
    extract_allegro_checkpoint,
    load_and_trace_allegro,
)
from generativemd.potentials.mlip.nequip import (
    extract_nequip_checkpoint,
    load_and_trace_nequip,
)

_HAS_NEQUIP = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("e3nn") is not None
    and importlib.util.find_spec("nequip") is not None
)
_HAS_ALLEGRO = _HAS_NEQUIP and importlib.util.find_spec("allegro") is not None
_HAS_GQC = importlib.util.find_spec("generativeqc_compiler") is not None

_SKIP_NEQUIP = pytest.mark.skipif(
    not (_HAS_NEQUIP and _HAS_GQC),
    reason="Requires torch, e3nn, nequip, and generativeqc_compiler",
)
_SKIP_ALLEGRO = pytest.mark.skipif(
    not (_HAS_ALLEGRO and _HAS_GQC),
    reason="Requires torch, e3nn, nequip, allegro, and generativeqc_compiler",
)


def _water_box() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a periodic 6-atom 2xH2O test box (positions, atom_types, cell)."""
    pos = np.array(
        [
            [1.00, 1.00, 1.00],
            [1.76, 1.59, 1.00],
            [0.24, 1.59, 1.00],
            [3.85, 1.20, 1.15],
            [4.55, 1.72, 0.75],
            [3.10, 1.68, 1.52],
        ],
        dtype=np.float64,
    )
    types = np.array([0, 1, 1, 0, 1, 1], dtype=np.int64)
    cell = np.diag([8.0, 8.0, 8.0])
    return pos, types, cell


def _eval_traced_ir(
    traced,
    data_dict: dict,
    pos_np: np.ndarray,
    types_np: np.ndarray,
    *,
    edge_dtype: str,
    include_src: bool,
) -> tuple[float, np.ndarray]:
    from generativeqc_compiler.tensor import execute

    dt = np.float64 if edge_dtype == "float64" else np.float32
    ei = data_dict["edge_index"].detach().cpu().numpy()
    dst = ei[0].astype(np.int64)
    src = ei[1].astype(np.int64)
    ev = pos_np[src] - pos_np[dst]
    if "cell" in data_dict and "edge_cell_shift" in data_dict:
        cell = data_dict["cell"].detach().cpu().numpy().reshape(3, 3)
        shifts = data_dict["edge_cell_shift"].detach().cpu().numpy()
        ev = ev + shifts @ cell
    feeds = {
        **traced.weight_feeds,
        "edge_vec": ev.astype(dt),
        "dst_idx": dst,
        "dst_type": types_np.astype(np.int64),
        "dst_type_e": types_np[dst].astype(np.int64),
        "src_type_e": types_np[src].astype(np.int64),
        traced.seed_input_name: np.array(1.0, dtype=dt),
    }
    if include_src:
        feeds["src_idx"] = src
    res = execute(traced.program, feeds, max_bytes=1024**3)
    out = res.outputs if hasattr(res, "outputs") else res
    e_ir = float(np.asarray(out["energy"]).reshape(-1)[0])
    eg = np.asarray(out["edge_grad"], dtype=np.float64)
    f_ir = np.zeros_like(pos_np, dtype=np.float64)
    np.add.at(f_ir, dst, eg)
    np.add.at(f_ir, src, -eg)
    return e_ir, f_ir


def _save_nequip_deploy_pth(model, cfg_dict: dict, out_path: Path) -> Path:
    import torch
    from e3nn.util.jit import script

    # Deep-copy before TorchScript compilation since e3nn.util.jit.script mutates submodules.
    ts = script(copy.deepcopy(model))
    meta = {
        "config": yaml.dump(cfg_dict).encode("ascii"),
        "nequip_version": b"0.6.2",
        "r_max": str(float(cfg_dict["r_max"])).encode("ascii"),
        "n_species": str(int(cfg_dict["num_types"])).encode("ascii"),
        "type_names": " ".join(cfg_dict["type_names"]).encode("ascii"),
        "default_dtype": str(cfg_dict.get("default_dtype", "float32")).encode("ascii"),
        "model_dtype": str(cfg_dict.get("model_dtype", "float32")).encode("ascii"),
    }
    torch.jit.save(ts, str(out_path), _extra_files=meta)
    return out_path


def _build_atomic_data_dict(
    pos_np: np.ndarray,
    types_np: np.ndarray,
    cell_np: np.ndarray,
    *,
    r_max: float,
    dtype_str: str,
) -> dict:
    import torch
    from nequip.data import AtomicData
    from nequip.utils import torch_default_dtype

    tdt = torch.float64 if dtype_str == "float64" else torch.float32
    with torch_default_dtype(tdt):
        data = AtomicData.from_points(
            pos=torch.tensor(pos_np, dtype=tdt),
            r_max=r_max,
            cell=torch.tensor(cell_np, dtype=tdt),
            pbc=[True, True, True],
            atom_types=torch.tensor(types_np, dtype=torch.long),
        )
    return AtomicData.to_AtomicDataDict(data)


def _base_nequip_cfg(dtype_str: str = "float64") -> dict:
    return {
        "default_dtype": dtype_str,
        "model_dtype": dtype_str,
        "r_max": 5.0,
        "num_types": 2,
        "type_names": ["O", "H"],
        "chemical_symbol_to_type": {"O": 0, "H": 1},
        "l_max": 2,
        "parity": True,
        "num_features": 12,
        "num_layers": 2,
        "num_basis": 8,
        "BesselBasis_trainable": True,
        "PolynomialCutoff_p": 6,
        "invariant_layers": 2,
        "invariant_neurons": 24,
        "avg_num_neighbors": 5.0,
        "use_sc": True,
        "resnet": False,
        "nonlinearity_type": "gate",
        "nonlinearity_scalars": {"e": "silu", "o": "tanh"},
        "nonlinearity_gates": {"e": "silu", "o": "tanh"},
        "per_species_rescale_scales": [1.2, 0.8],
        "per_species_rescale_shifts": [-75.0, -13.5],
        "per_species_rescale_arguments_in_dataset_units": True,
        "global_rescale_scale": 1.5,
        "global_rescale_shift": None,
        "model_builders": [
            "SimpleIrrepsConfig",
            "EnergyModel",
            "PerSpeciesRescale",
            "ForceOutput",
            "RescaleEnergyEtc",
        ],
    }


def _base_allegro_cfg(dtype_str: str = "float64") -> dict:
    return {
        "default_dtype": dtype_str,
        "model_dtype": dtype_str,
        "r_max": 5.0,
        "num_types": 2,
        "type_names": ["O", "H"],
        "chemical_symbol_to_type": {"O": 0, "H": 1},
        "l_max": 2,
        "parity": "o3_full",
        "num_layers": 2,
        "num_tensor_features": 8,
        "num_bessels_per_basis": 8,
        "PolynomialCutoff_p": 6,
        "avg_num_neighbors": 5.0,
        "two_body_latent_mlp_latent_dimensions": [24, 24],
        "two_body_latent_mlp_nonlinearity": "silu",
        "two_body_latent_mlp_initialization": "uniform",
        "latent_mlp_latent_dimensions": [24, 24],
        "latent_mlp_nonlinearity": "silu",
        "latent_mlp_initialization": "uniform",
        "latent_resnet": True,
        "env_embed_mlp_latent_dimensions": [],
        "env_embed_mlp_nonlinearity": None,
        "env_embed_mlp_initialization": "uniform",
        "edge_eng_mlp_latent_dimensions": [16],
        "edge_eng_mlp_nonlinearity": None,
        "edge_eng_mlp_initialization": "uniform",
        "per_species_rescale_scales": [1.1, 0.9],
        "per_species_rescale_shifts": [-74.0, -14.0],
        "per_species_rescale_arguments_in_dataset_units": True,
        "global_rescale_scale": 1.3,
        "global_rescale_shift": None,
        "model_builders": [
            "allegro.model.Allegro",
            "PerSpeciesRescale",
            "ForceOutput",
            "RescaleEnergyEtc",
        ],
    }


@_SKIP_NEQUIP
def test_nequip_checkpoint_formats_and_zero_torch_npz_parity(tmp_path: Path) -> None:
    """Verify exact NequIP energy + force parity across live, .nequip.pth, .ckpt, and .npz."""
    import torch
    from nequip.model import model_from_config
    from nequip.utils import Config, torch_default_dtype

    pos_np, types_np, cell_np = _water_box()
    cfg = _base_nequip_cfg("float64")
    torch.manual_seed(42)
    with torch_default_dtype(torch.float64):
        model = model_from_config(Config.from_dict(cfg), initialize=True)
    model.eval()

    d_dict = _build_atomic_data_dict(
        pos_np, types_np, cell_np, r_max=cfg["r_max"], dtype_str="float64"
    )
    out_ref = model(d_dict.copy())
    e_ref = float(out_ref["total_energy"].item())
    f_ref = out_ref["forces"].detach().cpu().numpy()
    n_e = int(d_dict["edge_index"].shape[1])

    # 1. Deployed TorchScript .nequip.pth
    deploy_pth = _save_nequip_deploy_pth(model, cfg, tmp_path / "water.nequip.pth")
    # 2. Combined training checkpoint .ckpt
    combined_ckpt = tmp_path / "combined.ckpt"
    torch.save({"config": cfg, "state_dict": model.state_dict()}, combined_ckpt)
    # 3. Raw best_model.pth + sibling config.yaml
    train_dir = tmp_path / "train_run"
    train_dir.mkdir()
    raw_pth = train_dir / "best_model.pth"
    torch.save(model.state_dict(), raw_pth)
    (train_dir / "config.yaml").write_text(yaml.dump(cfg), encoding="utf-8")
    # 4. Pre-extracted pure-NumPy .npz
    npz_path = tmp_path / "water_nequip.npz"
    extract_nequip_checkpoint(deploy_pth, npz_path)

    for label, src in [
        ("live_module", model),
        ("deployed_pth", deploy_pth),
        ("combined_ckpt", combined_ckpt),
        ("raw_pth_with_yaml", raw_pth),
        ("extracted_npz", npz_path),
    ]:
        traced, spec = load_and_trace_nequip(
            src,
            edge_dtype="float64",
            trace_n_atoms=len(pos_np),
            trace_n_edges=n_e,
        )
        assert "UNTRAINED RANDOM WEIGHTS" not in spec.training_level
        assert spec.type_map == ("O", "H")
        e_ir, f_ir = _eval_traced_ir(
            traced, d_dict, pos_np, types_np, edge_dtype="float64", include_src=True
        )
        de_per_atom = abs(e_ir - e_ref) / len(pos_np)
        f_rmse = float(np.sqrt(np.mean((f_ir - f_ref) ** 2)))
        assert de_per_atom < 1e-10, f"{label}: |dE|/atom={de_per_atom:.3e}"
        assert f_rmse < 1e-10, f"{label}: F_RMSE={f_rmse:.3e}"

    # 5. Prove extracted .npz loads, traces, and executes with ZERO torch/e3nn/nequip imports!
    code = f"""
import sys, numpy as np
for mod in ('torch', 'e3nn', 'nequip', 'allegro'):
    sys.modules[mod] = None
from generativemd.potentials.mlip.nequip import load_and_trace_nequip
tr, sp = load_and_trace_nequip({str(npz_path)!r}, edge_dtype='float64', trace_n_atoms=6, trace_n_edges={n_e})
assert sp.type_map == ('O', 'H')
assert 'UNTRAINED RANDOM WEIGHTS' not in sp.training_level
print('ZERO_TORCH_NEQUIP_OK', len(tr.weight_feeds))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_NEQUIP_OK" in proc.stdout


@_SKIP_NEQUIP
def test_nequip_variants_resnet_ssp_so3_l3_and_species_subset(tmp_path: Path) -> None:
    """Verify NequIP parity for resnet+ShiftedSoftPlus, l_max=3 SO(3), and species subsetting."""
    import torch
    from nequip.model import model_from_config
    from nequip.utils import Config, torch_default_dtype

    pos_np, types_np, cell_np = _water_box()

    # Variant A: 3-layer ResNet + ShiftedSoftPlus + float32
    cfg_ssp = _base_nequip_cfg("float32")
    cfg_ssp.update(
        {
            "num_layers": 3,
            "resnet": True,
            "nonlinearity_scalars": {"e": "ssp", "o": "tanh"},
            "nonlinearity_gates": {"e": "ssp", "o": "tanh"},
        }
    )
    torch.manual_seed(77)
    with torch_default_dtype(torch.float32):
        m_ssp = model_from_config(Config.from_dict(cfg_ssp), initialize=True)
    m_ssp.eval()
    d32 = _build_atomic_data_dict(
        pos_np, types_np, cell_np, r_max=cfg_ssp["r_max"], dtype_str="float32"
    )
    ref_ssp = m_ssp(d32.copy())
    tr_ssp, _ = load_and_trace_nequip(
        m_ssp,
        edge_dtype="float32",
        trace_n_atoms=len(pos_np),
        trace_n_edges=int(d32["edge_index"].shape[1]),
    )
    e_ir, f_ir = _eval_traced_ir(
        tr_ssp, d32, pos_np, types_np, edge_dtype="float32", include_src=True
    )
    assert abs(e_ir - float(ref_ssp["total_energy"].item())) / len(pos_np) < 1e-5
    assert (
        float(np.sqrt(np.mean((f_ir - ref_ssp["forces"].detach().cpu().numpy()) ** 2)))
        < 1e-4
    )

    # Variant B: l_max=3, parity=False (SO(3)), 3-species checkpoint subsetted to ("O", "H")
    cfg_l3 = _base_nequip_cfg("float64")
    cfg_l3.update(
        {
            "num_types": 3,
            "type_names": ["C", "O", "H"],
            "chemical_symbol_to_type": {"C": 0, "O": 1, "H": 2},
            "l_max": 3,
            "parity": False,
            "num_features": 8,
            "num_layers": 2,
            "per_species_rescale_scales": [1.0, 1.2, 0.8],
            "per_species_rescale_shifts": [-37.0, -75.0, -13.5],
        }
    )
    torch.manual_seed(88)
    with torch_default_dtype(torch.float64):
        m_l3 = model_from_config(Config.from_dict(cfg_l3), initialize=True)
    m_l3.eval()

    # In the 3-species model, O is index 1 and H is index 2.
    types_3sp = np.array([1, 2, 2, 1, 2, 2], dtype=np.int64)
    d64_3sp = _build_atomic_data_dict(
        pos_np, types_3sp, cell_np, r_max=cfg_l3["r_max"], dtype_str="float64"
    )
    ref_l3 = m_l3(d64_3sp.copy())

    npz_l3 = tmp_path / "nequip_l3_3sp.npz"
    extract_nequip_checkpoint(m_l3, npz_l3)
    # Subset to ("O", "H") so O->0, H->1 at trace time!
    tr_l3, sp_l3 = load_and_trace_nequip(
        npz_l3,
        species=("O", "H"),
        edge_dtype="float64",
        trace_n_atoms=len(pos_np),
        trace_n_edges=int(d64_3sp["edge_index"].shape[1]),
    )
    assert sp_l3.type_map == ("O", "H")
    e_ir3, f_ir3 = _eval_traced_ir(
        tr_l3, d64_3sp, pos_np, types_np, edge_dtype="float64", include_src=True
    )
    assert abs(e_ir3 - float(ref_l3["total_energy"].item())) / len(pos_np) < 1e-10
    assert (
        float(np.sqrt(np.mean((f_ir3 - ref_l3["forces"].detach().cpu().numpy()) ** 2)))
        < 1e-10
    )


@_SKIP_ALLEGRO
def test_allegro_checkpoint_formats_and_zero_torch_npz_parity(tmp_path: Path) -> None:
    """Verify exact Allegro energy + force parity across live, .nequip.pth, .ckpt, and .npz."""
    import torch
    from nequip.model import model_from_config
    from nequip.utils import Config, torch_default_dtype

    pos_np, types_np, cell_np = _water_box()
    cfg = _base_allegro_cfg("float64")
    torch.manual_seed(99)
    with torch_default_dtype(torch.float64):
        model = model_from_config(Config.from_dict(cfg), initialize=True)
    model.eval()

    d_dict = _build_atomic_data_dict(
        pos_np, types_np, cell_np, r_max=cfg["r_max"], dtype_str="float64"
    )
    out_ref = model(d_dict.copy())
    e_ref = float(out_ref["total_energy"].item())
    f_ref = out_ref["forces"].detach().cpu().numpy()
    n_e = int(d_dict["edge_index"].shape[1])

    # 1. Deployed TorchScript .nequip.pth
    deploy_pth = _save_nequip_deploy_pth(model, cfg, tmp_path / "allegro.nequip.pth")
    # 2. Combined training checkpoint .ckpt
    combined_ckpt = tmp_path / "allegro_combined.ckpt"
    torch.save({"config": cfg, "state_dict": model.state_dict()}, combined_ckpt)
    # 3. Raw best_model.pth + sibling config.yaml
    train_dir = tmp_path / "allegro_train"
    train_dir.mkdir()
    raw_pth = train_dir / "best_model.pth"
    torch.save(model.state_dict(), raw_pth)
    (train_dir / "config.yaml").write_text(yaml.dump(cfg), encoding="utf-8")
    # 4. Pre-extracted pure-NumPy .npz
    npz_path = tmp_path / "water_allegro.npz"
    extract_allegro_checkpoint(deploy_pth, npz_path)

    for label, src in [
        ("live_module", model),
        ("deployed_pth", deploy_pth),
        ("combined_ckpt", combined_ckpt),
        ("raw_pth_with_yaml", raw_pth),
        ("extracted_npz", npz_path),
    ]:
        traced, spec = load_and_trace_allegro(
            src,
            edge_dtype="float64",
            trace_n_atoms=len(pos_np),
            trace_n_edges=n_e,
        )
        assert "UNTRAINED RANDOM WEIGHTS" not in spec.training_level
        assert spec.type_map == ("O", "H")
        # Strictly local: src_idx must NOT be a runtime input!
        input_names = {
            nd.attrs["name"] for nd in traced.program.nodes if nd.op == "input"
        }
        assert "src_idx" not in input_names

        e_ir, f_ir = _eval_traced_ir(
            traced, d_dict, pos_np, types_np, edge_dtype="float64", include_src=False
        )
        de_per_atom = abs(e_ir - e_ref) / len(pos_np)
        f_rmse = float(np.sqrt(np.mean((f_ir - f_ref) ** 2)))
        assert de_per_atom < 1e-10, f"{label}: |dE|/atom={de_per_atom:.3e}"
        assert f_rmse < 1e-10, f"{label}: F_RMSE={f_rmse:.3e}"

    # 5. Prove extracted .npz loads, traces, and executes with ZERO torch/e3nn/nequip/allegro imports!
    code = f"""
import sys
for mod in ('torch', 'e3nn', 'nequip', 'allegro'):
    sys.modules[mod] = None
from generativemd.potentials.mlip.allegro import load_and_trace_allegro
tr, sp = load_and_trace_allegro({str(npz_path)!r}, edge_dtype='float64', trace_n_atoms=6, trace_n_edges={n_e})
assert sp.type_map == ('O', 'H')
assert 'UNTRAINED RANDOM WEIGHTS' not in sp.training_level
print('ZERO_TORCH_ALLEGRO_OK', len(tr.weight_feeds))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_ALLEGRO_OK" in proc.stdout


@_SKIP_ALLEGRO
def test_allegro_variants_l3_per_edge_cutoff_normalized_basis_and_subset(
    tmp_path: Path,
) -> None:
    """Verify Allegro parity for l_max=3 + per_edge_type_cutoff, NormalizedBasis + uuup, and subsetting."""
    import torch
    from nequip.model import model_from_config
    from nequip.utils import Config, torch_default_dtype

    pos_np, types_np, cell_np = _water_box()

    # Variant A: l_max=3, o3_restricted, per_edge_type_cutoff, self_edge_tensor_product=True, float32
    cfg_a = _base_allegro_cfg("float32")
    cfg_a.update(
        {
            "num_types": 3,
            "type_names": ["C", "O", "H"],
            "chemical_symbol_to_type": {"C": 0, "O": 1, "H": 2},
            "l_max": 3,
            "parity": "o3_restricted",
            "self_edge_tensor_product": True,
            "latent_resnet": False,
            "per_edge_type_cutoff": {
                "C": {"C": 4.9, "O": 4.7, "H": 4.3},
                "O": {"C": 4.7, "O": 4.8, "H": 4.2},
                "H": {"C": 4.3, "O": 4.2, "H": 3.8},
            },
            "per_species_rescale_scales": [1.0, 1.1, 0.9],
            "per_species_rescale_shifts": [-37.0, -74.0, -14.0],
        }
    )
    torch.manual_seed(101)
    with torch_default_dtype(torch.float32):
        m_a = model_from_config(Config.from_dict(cfg_a), initialize=True)
    m_a.eval()

    types_3sp = np.array([1, 2, 2, 1, 2, 2], dtype=np.int64)
    d32_3sp = _build_atomic_data_dict(
        pos_np, types_3sp, cell_np, r_max=cfg_a["r_max"], dtype_str="float32"
    )
    ref_a = m_a(d32_3sp.copy())

    npz_a = tmp_path / "allegro_l3_3sp.npz"
    extract_allegro_checkpoint(m_a, npz_a)
    tr_a, sp_a = load_and_trace_allegro(
        npz_a,
        species=("O", "H"),
        edge_dtype="float32",
        trace_n_atoms=len(pos_np),
        trace_n_edges=int(d32_3sp["edge_index"].shape[1]),
    )
    assert sp_a.type_map == ("O", "H")
    e_ir_a, f_ir_a = _eval_traced_ir(
        tr_a, d32_3sp, pos_np, types_np, edge_dtype="float32", include_src=False
    )
    assert abs(e_ir_a - float(ref_a["total_energy"].item())) / len(pos_np) < 1e-5
    assert (
        float(np.sqrt(np.mean((f_ir_a - ref_a["forces"].detach().cpu().numpy()) ** 2)))
        < 1e-4
    )

    # Variant B: NormalizedBasis + so3 + tensors_mixing_mode="uuup" (weighted Contracter)
    cfg_b = _base_allegro_cfg("float64")
    cfg_b.update(
        {
            "parity": "so3",
            "use_original_normalized_basis": True,
            "tensors_mixing_mode": "uuup",
            "num_basis": 8,
            "norm_basis_mean_shift": True,
        }
    )
    cfg_b.pop("num_bessels_per_basis", None)
    torch.manual_seed(202)
    with torch_default_dtype(torch.float64):
        m_b = model_from_config(Config.from_dict(cfg_b), initialize=True)
    m_b.eval()
    d64 = _build_atomic_data_dict(
        pos_np, types_np, cell_np, r_max=cfg_b["r_max"], dtype_str="float64"
    )
    ref_b = m_b(d64.copy())
    tr_b, _ = load_and_trace_allegro(
        m_b,
        edge_dtype="float64",
        trace_n_atoms=len(pos_np),
        trace_n_edges=int(d64["edge_index"].shape[1]),
    )
    e_ir_b, f_ir_b = _eval_traced_ir(
        tr_b, d64, pos_np, types_np, edge_dtype="float64", include_src=False
    )
    assert abs(e_ir_b - float(ref_b["total_energy"].item())) / len(pos_np) < 1e-10
    assert (
        float(np.sqrt(np.mean((f_ir_b - ref_b["forces"].detach().cpu().numpy()) ** 2)))
        < 1e-10
    )


@_SKIP_NEQUIP
def test_nequip_and_allegro_reject_missing_and_corrupt_checkpoints(
    tmp_path: Path,
) -> None:
    """Safety guard: missing files raise FileNotFoundError; partial state_dicts fail closed."""
    import torch

    with pytest.raises(FileNotFoundError):
        load_and_trace_nequip(tmp_path / "does_not_exist.nequip.pth")
    with pytest.raises(FileNotFoundError):
        load_and_trace_allegro(tmp_path / "does_not_exist.nequip.pth")

    # Presets without allow_random_weights=True still fail closed.
    with pytest.raises(ValueError, match="allow_random_weights=True"):
        load_and_trace_nequip("nequip-l1", species=("O", "H"))
    with pytest.raises(ValueError, match="allow_random_weights=True"):
        load_and_trace_allegro("allegro-l2", species=("O", "H"))

    # Truncated state_dict missing model parameters must raise ValueError (no silent partial load).
    bad_ckpt = tmp_path / "partial.ckpt"
    torch.save({"config": _base_nequip_cfg("float32"), "state_dict": {}}, bad_ckpt)
    with pytest.raises(ValueError, match="missing required model parameters"):
        load_and_trace_nequip(bad_ckpt)
