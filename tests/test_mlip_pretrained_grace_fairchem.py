"""Exact numerical parity tests for official GRACE, eSEN, UMA (MoLE), and EquiformerV2 loaders.

Verifies ``|dE| < 1e-5 eV/atom`` and ``F_RMSE < 1e-4 eV/A`` against real upstream
``tensorpotential`` (GRACE) and Meta ``fairchem-core`` (eSEN, UMA MoLE, EquiformerV2)
oracles, plus fail-closed safety behavior when checkpoint files are missing.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest
from generativemd.potentials.mlip.eqv2 import load_and_trace_eqv2
from generativemd.potentials.mlip.esen import load_and_trace_esen
from generativemd.potentials.mlip.grace import load_and_trace_grace
from generativemd.potentials.mlip.uma import load_and_trace_uma

# Non-coplanar 2-water cluster (6 atoms: O, H, H, O, H, H)
_POS_H2O_DIMER = np.array(
    [
        [0.00, 0.00, 0.05],
        [0.76, 0.59, -0.11],
        [-0.76, 0.59, 0.17],
        [2.85, 0.20, 0.15],
        [3.55, 0.72, -0.25],
        [2.10, 0.68, 0.52],
    ],
    dtype=np.float64,
)
_SYMS_H2O_DIMER = ["O", "H", "H", "O", "H", "H"]
_Z_H2O_DIMER = np.array([8, 1, 1, 8, 1, 1], dtype=np.int64)
_SPECIES_OH = ("O", "H")
_TYPES_H2O_DIMER = np.array([0, 1, 1, 0, 1, 1], dtype=np.int64)

# Second composition (6 atoms: O, O, H, O, O, H -> H2O4 vs H4O2, same (N=6, E=30))
# for verifying dynamic composition-conditioned UMA MoLE routing with one traced program.
_POS_COMP2 = np.array(
    [
        [0.00, 0.00, 0.08],
        [1.32, 0.14, -0.09],
        [-0.45, 0.85, 0.21],
        [2.35, -0.30, 0.18],
        [2.62, 0.52, -0.15],
        [1.15, -0.92, 0.33],
    ],
    dtype=np.float64,
)
_Z_COMP2 = np.array([8, 8, 1, 8, 8, 1], dtype=np.int64)
_TYPES_COMP2 = np.array([0, 0, 1, 0, 0, 1], dtype=np.int64)


def _build_edges(pos: np.ndarray, types: np.ndarray, rcut: float):
    src, dst, ev, dte, ste = [], [], [], [], []
    for i in range(len(pos)):
        for j in range(len(pos)):
            if i == j:
                continue
            d = pos[j] - pos[i]
            if np.linalg.norm(d) < rcut:
                src.append(j)
                dst.append(i)
                ev.append(d)
                dte.append(types[i])
                ste.append(types[j])
    return (
        np.asarray(src, dtype=np.int64),
        np.asarray(dst, dtype=np.int64),
        np.asarray(ev, dtype=np.float64),
        np.asarray(dte, dtype=np.int64),
        np.asarray(ste, dtype=np.int64),
    )


def _eval_traced(traced, pos: np.ndarray, types: np.ndarray, rcut: float, dtype: str):
    from generativeqc_compiler.tensor import execute

    src, dst, ev, dte, ste = _build_edges(pos, types, rcut)
    np_dt = np.float64 if dtype == "float64" else np.float32
    feeds = dict(traced.weight_feeds)
    feeds.update(
        {
            "edge_vec": ev.astype(np_dt),
            "dst_idx": dst,
            "dst_type": types.astype(np.int64),
            "dst_type_e": dte,
            "src_type_e": ste,
            "bar_energy": np.array(1.0, dtype=np_dt),
        }
    )
    if "src_idx" in traced.dynamic_axes:
        feeds["src_idx"] = src
    res = execute(traced.program, feeds)
    out = res.outputs if hasattr(res, "outputs") else res
    energy = float(np.asarray(out["energy"]).reshape(-1)[0])
    eg = np.asarray(out["edge_grad"], dtype=np.float64)
    forces = np.zeros_like(pos)
    np.add.at(forces, dst, eg)
    np.add.at(forces, src, -eg)
    return energy, forces


class _FairchemData(dict):
    """Minimal AtomicData-compatible dict supporting ``.get(key, default=None)``."""

    def get(self, key, default=None):
        return super().get(key, default)


# ---------------------------------------------------------------------------
# 1. Fail-closed safety & actionable HF/checkpoint error messages
# ---------------------------------------------------------------------------


def test_missing_checkpoint_paths_fail_closed_with_actionable_errors(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="facebook/OMAT24"):
        load_and_trace_esen(tmp_path / "esen_30m_oam.pt", species=_SPECIES_OH)

    with pytest.raises(FileNotFoundError, match="facebook/UMA"):
        load_and_trace_uma(tmp_path / "uma-s-1p1.pt", species=_SPECIES_OH)

    with pytest.raises(FileNotFoundError, match="facebook/OMAT24"):
        load_and_trace_eqv2(tmp_path / "eqV2_31M_omat_mp_salex.pt", species=_SPECIES_OH)

    with pytest.raises(FileNotFoundError):
        load_and_trace_grace(
            tmp_path / "missing_grace_dir" / "model.yaml", species=_SPECIES_OH
        )

    # Synthetic architecture presets still require explicit allow_random_weights=True
    for loader, preset in [
        (load_and_trace_grace, "grace-2l"),
        (load_and_trace_esen, "esen"),
        (load_and_trace_uma, "uma-s-1"),
        (load_and_trace_eqv2, "eqv2-s"),
    ]:
        with pytest.raises(ValueError, match="allow_random_weights=True"):
            loader(preset, species=_SPECIES_OH)


# ---------------------------------------------------------------------------
# 2. Meta FAIRChem eSEN real fairchem-core parity
# (PyTorch/FAIRChem tests run before TensorFlow/GRACE tests so libtriton
# initializes before TensorFlow's native runtime when both are installed.)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("act_type", "ff_type", "norm_type"),
    [
        ("gate", "grid", "rms_norm_sh"),
        ("s2", "spectral", "layer_norm_sh"),
    ],
)
def test_esen_real_fairchem_core_parity(
    tmp_path: Path, act_type: str, ff_type: str, norm_type: str
) -> None:
    pytest.importorskip("generativeqc_compiler")
    torch = pytest.importorskip("torch")
    escn_md = pytest.importorskip("fairchem.core.models.uma.escn_md")

    torch.manual_seed(2026)
    rcut = 5.0
    bb = (
        escn_md.eSCNMDBackbone(
            max_num_elements=100,
            sphere_channels=16,
            hidden_channels=16,
            lmax=2,
            mmax=2,
            num_layers=2,
            cutoff=rcut,
            edge_channels=16,
            num_distance_basis=32,
            direct_forces=False,
            regress_forces=True,
            otf_graph=False,
            norm_type=norm_type,
            act_type=act_type,
            ff_type=ff_type,
            dataset_mapping={"omat": "omat", "omol": "omol"},
            use_dataset_embedding=True,
            use_quaternion_wigner=True,
        )
        .double()
        .eval()
    )
    head = escn_md.MLP_EFS_Head(bb).double().eval()

    ckpt_path = tmp_path / f"esen_{act_type}_{ff_type}.pt"
    torch.save({"backbone": bb, "head": head}, ckpt_path)

    src, dst, _, _, _ = _build_edges(_POS_H2O_DIMER, _TYPES_H2O_DIMER, rcut)
    pos_t = torch.tensor(_POS_H2O_DIMER, dtype=torch.float64, requires_grad=True)
    data = _FairchemData(
        {
            "pos": pos_t,
            "atomic_numbers": torch.tensor(_Z_H2O_DIMER, dtype=torch.long),
            "batch": torch.zeros(len(_POS_H2O_DIMER), dtype=torch.long),
            "natoms": torch.tensor([len(_POS_H2O_DIMER)], dtype=torch.long),
            "edge_index": torch.tensor([src.tolist(), dst.tolist()], dtype=torch.long),
            "cell": torch.eye(3, dtype=torch.float64).unsqueeze(0) * 20.0,
            "cell_offsets": torch.zeros((len(src), 3), dtype=torch.float64),
            "nedges": torch.tensor([len(src)], dtype=torch.long),
            "charge": torch.tensor([0], dtype=torch.long),
            "spin": torch.tensor([0], dtype=torch.long),
            "dataset": ["omat"],
        }
    )
    out_ref = head(data, bb(data))
    e_ref = float(out_ref["energy"]["energy"].detach().item())
    f_ref = out_ref["forces"]["forces"].detach().numpy().astype(np.float64)

    for dt in ("float64", "float32"):
        traced, spec = load_and_trace_esen(
            ckpt_path,
            species=_SPECIES_OH,
            dataset="omat",
            edge_dtype=dt,
            trace_n_atoms=len(_POS_H2O_DIMER),
            trace_n_edges=len(src),
        )
        assert "UNTRAINED RANDOM WEIGHTS" not in spec.training_level
        e_got, f_got = _eval_traced(
            traced, _POS_H2O_DIMER, _TYPES_H2O_DIMER, spec.rcut, dt
        )
        assert abs(e_got - e_ref) / len(_POS_H2O_DIMER) < 1e-5
        assert float(np.sqrt(np.mean((f_got - f_ref) ** 2))) < 1e-4


# ---------------------------------------------------------------------------
# 3. Meta FAIRChem UMA (MoLE) real fairchem-core parity (multi-composition!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lmax", "mmax", "moe_norm"),
    [
        (2, 2, "softmax"),
        (3, 2, "pnorm"),
    ],
)
def test_uma_mole_real_fairchem_core_parity(
    tmp_path: Path, lmax: int, mmax: int, moe_norm: str
) -> None:
    pytest.importorskip("generativeqc_compiler")
    torch = pytest.importorskip("torch")
    escn_md = pytest.importorskip("fairchem.core.models.uma.escn_md")
    escn_moe = pytest.importorskip("fairchem.core.models.uma.escn_moe")

    torch.manual_seed(2027)
    rcut = 5.0
    bb = (
        escn_moe.eSCNMDMoeBackbone(
            num_experts=4,
            use_composition_embedding=True,
            moe_expert_coefficient_norm=moe_norm,
            moe_type="so2",
            max_num_elements=100,
            sphere_channels=16,
            hidden_channels=16,
            lmax=lmax,
            mmax=mmax,
            num_layers=2,
            cutoff=rcut,
            edge_channels=16,
            num_distance_basis=32,
            direct_forces=False,
            regress_forces=True,
            otf_graph=False,
            norm_type="rms_norm_sh",
            act_type="gate",
            ff_type="grid",
            dataset_mapping={"omat": "omat", "omol": "omol"},
            use_dataset_embedding=True,
            use_quaternion_wigner=True,
        )
        .double()
        .eval()
    )
    head = escn_md.MLP_EFS_Head(bb).double().eval()

    ckpt_path = tmp_path / f"uma_mole_l{lmax}_m{mmax}_{moe_norm}.pt"
    torch.save({"backbone": bb, "head": head}, ckpt_path)

    # Trace ONCE and verify exact parity across TWO different compositions (H4O2 vs H2O4)
    # confirming dynamic composition-conditioned MoLE expert routing inside TensorIR!
    n_e_common = len(_build_edges(_POS_H2O_DIMER, _TYPES_H2O_DIMER, rcut)[0])
    assert n_e_common == len(_build_edges(_POS_COMP2, _TYPES_COMP2, rcut)[0])
    traced_f64, spec = load_and_trace_uma(
        ckpt_path,
        species=_SPECIES_OH,
        dataset="omol",
        charge=0,
        spin=1,
        edge_dtype="float64",
        trace_n_atoms=len(_POS_H2O_DIMER),
        trace_n_edges=n_e_common,
    )
    assert "UNTRAINED RANDOM WEIGHTS" not in spec.training_level

    for pos, z_arr, t_arr in [
        (_POS_H2O_DIMER, _Z_H2O_DIMER, _TYPES_H2O_DIMER),
        (_POS_COMP2, _Z_COMP2, _TYPES_COMP2),
    ]:
        src, dst, _, _, _ = _build_edges(pos, t_arr, rcut)
        pos_t = torch.tensor(pos, dtype=torch.float64, requires_grad=True)
        data = _FairchemData(
            {
                "pos": pos_t,
                "atomic_numbers": torch.tensor(z_arr, dtype=torch.long),
                "batch": torch.zeros(len(pos), dtype=torch.long),
                "natoms": torch.tensor([len(pos)], dtype=torch.long),
                "edge_index": torch.tensor(
                    [src.tolist(), dst.tolist()], dtype=torch.long
                ),
                "cell": torch.eye(3, dtype=torch.float64).unsqueeze(0) * 20.0,
                "cell_offsets": torch.zeros((len(src), 3), dtype=torch.float64),
                "nedges": torch.tensor([len(src)], dtype=torch.long),
                "charge": torch.tensor([0], dtype=torch.long),
                "spin": torch.tensor([1], dtype=torch.long),
                "dataset": ["omol"],
            }
        )
        out_ref = head(data, bb(data))
        e_ref = float(out_ref["energy"]["energy"].detach().item())
        f_ref = out_ref["forces"]["forces"].detach().numpy().astype(np.float64)

        e_got, f_got = _eval_traced(traced_f64, pos, t_arr, spec.rcut, "float64")
        assert abs(e_got - e_ref) / len(pos) < 1e-5
        assert float(np.sqrt(np.mean((f_got - f_ref) ** 2))) < 1e-4


# ---------------------------------------------------------------------------
# 4. Meta FAIRChem EquiformerV2 v1 state_dict checkpoint parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lmax", "mmax", "use_gate_act", "use_grid_mlp", "share_atom_edge"),
    [
        (2, 2, True, False, False),
        (3, 2, False, False, True),
        (2, 2, False, True, False),
    ],
)
def test_eqv2_v1_checkpoint_parity(
    tmp_path: Path,
    lmax: int,
    mmax: int,
    use_gate_act: bool,
    use_grid_mlp: bool,
    share_atom_edge: bool,
) -> None:
    """Verify EquiformerV2 v1 ``{"config", "state_dict"}`` loader against PyTorch oracle."""
    pytest.importorskip("generativeqc_compiler")
    torch = pytest.importorskip("torch")
    pytest.importorskip("e3nn")
    fc_so2 = pytest.importorskip("fairchem.core.models.uma.nn.so2_layers")
    fc_so3 = pytest.importorskip("fairchem.core.models.uma.nn.so3_layers")
    fc_ln = pytest.importorskip("fairchem.core.models.uma.nn.layer_norm")
    fc_rad = pytest.importorskip("fairchem.core.models.uma.nn.radial")
    fc_act = pytest.importorskip("fairchem.core.models.uma.nn.activation")
    fc_so3_common = pytest.importorskip("fairchem.core.models.uma.common.so3")
    fc_quat = pytest.importorskip(
        "fairchem.core.models.uma.common.quaternion.wigner_d_hybrid"
    )
    fc_qwu = pytest.importorskip(
        "fairchem.core.models.uma.common.quaternion.quaternion_wigner_utils"
    )

    torch.manual_seed(2028)
    rcut = 5.0
    c_dim = 16
    h_attn = 16
    n_heads = 4
    d_alpha = 8
    d_val = 4
    ffn_h = 16
    edge_ch = 16
    n_dist = 32
    avg_degree = 5.0
    avg_num_nodes = 10.0

    mapping = fc_so3_common.CoefficientMapping(lmax, mmax)
    so3_grid_ll = fc_so3_common.SO3_Grid(
        lmax, lmax, normalization="component", rescale=True
    ).double()
    so3_grid_lm = fc_so3_common.SO3_Grid(
        lmax, mmax, normalization="component", rescale=True
    ).double()
    to_m = mapping.to_m.double()

    # Build exact PyTorch EquiformerV2 reference modules matching fairchem v1 state_dict keys
    sphere_emb = torch.nn.Embedding(90, c_dim).double()
    dist_exp = fc_rad.GaussianSmearing(0.0, rcut, n_dist, 2.0).double()
    shared_src = torch.nn.Embedding(90, edge_ch).double() if share_atom_edge else None
    shared_dst = torch.nn.Embedding(90, edge_ch).double() if share_atom_edge else None

    ede_in = n_dist + 2 * edge_ch
    ede_src = None if share_atom_edge else torch.nn.Embedding(90, edge_ch).double()
    ede_dst = None if share_atom_edge else torch.nn.Embedding(90, edge_ch).double()
    ede_rad = fc_rad.RadialMLP([ede_in, edge_ch, edge_ch, (lmax + 1) * c_dim]).double()

    norm1 = fc_ln.EquivariantRMSNormArraySphericalHarmonicsV2(lmax, c_dim).double()
    ga_src = None if share_atom_edge else torch.nn.Embedding(90, edge_ch).double()
    ga_dst = None if share_atom_edge else torch.nn.Embedding(90, edge_ch).double()
    extra_m0 = n_heads * d_alpha + (lmax * h_attn if use_gate_act else h_attn)
    so2_1 = fc_so2.SO2_Convolution(
        2 * c_dim,
        h_attn,
        lmax,
        mmax,
        mapping,
        internal_weights=False,
        edge_channels_list=[ede_in, edge_ch, edge_ch],
        extra_m0_output_channels=extra_m0,
    ).double()
    so2_2 = fc_so2.SO2_Convolution(
        h_attn, n_heads * d_val, lmax, mmax, mapping, internal_weights=True
    ).double()
    alpha_norm = torch.nn.LayerNorm(d_alpha).double()
    alpha_act = fc_act.SmoothLeakyReLU(0.2)
    alpha_dot = torch.nn.Parameter(
        torch.randn(n_heads, d_alpha, dtype=torch.float64) * 0.2
    )
    proj = fc_so3.SO3_Linear(n_heads * d_val, c_dim, lmax=lmax).double()
    norm2 = fc_ln.EquivariantRMSNormArraySphericalHarmonicsV2(lmax, c_dim).double()

    def _make_ffn(out_c: int):
        d = {
            "l1": fc_so3.SO3_Linear(c_dim, ffn_h, lmax=lmax).double(),
            "l2": fc_so3.SO3_Linear(ffn_h, out_c, lmax=lmax).double(),
        }
        if use_grid_mlp:
            d["scalar_mlp"] = torch.nn.Sequential(
                torch.nn.Linear(c_dim, ffn_h).double(), torch.nn.SiLU()
            )
            d["grid_mlp"] = torch.nn.Sequential(
                torch.nn.Linear(ffn_h, ffn_h, bias=False).double(),
                torch.nn.SiLU(),
                torch.nn.Linear(ffn_h, ffn_h, bias=False).double(),
                torch.nn.SiLU(),
                torch.nn.Linear(ffn_h, ffn_h, bias=False).double(),
            )
        else:
            d["gating_linear"] = torch.nn.Linear(
                c_dim, lmax * ffn_h if use_gate_act else ffn_h
            ).double()
        return d

    blk_ffn = _make_ffn(c_dim)
    final_norm = fc_ln.EquivariantRMSNormArraySphericalHarmonicsV2(lmax, c_dim).double()
    head_ffn = _make_ffn(1)

    # Assemble exact FAIRChem v1 checkpoint state_dict
    sd: dict[str, torch.Tensor] = {}

    def _add(prefix: str, mod):
        for k, v in mod.state_dict().items():
            sd[f"{prefix}{k}"] = v.detach().clone()

    _add("module.backbone.sphere_embedding.", sphere_emb)
    if share_atom_edge:
        _add("module.backbone.source_embedding.", shared_src)
        _add("module.backbone.target_embedding.", shared_dst)
    else:
        _add("module.backbone.edge_degree_embedding.source_embedding.", ede_src)
        _add("module.backbone.edge_degree_embedding.target_embedding.", ede_dst)
        _add("module.backbone.blocks.0.ga.source_embedding.", ga_src)
        _add("module.backbone.blocks.0.ga.target_embedding.", ga_dst)
    _add("module.backbone.edge_degree_embedding.rad_func.", ede_rad)
    _add("module.backbone.blocks.0.norm_1.", norm1)
    _add("module.backbone.blocks.0.ga.so2_conv_1.", so2_1)
    _add("module.backbone.blocks.0.ga.so2_conv_2.", so2_2)
    _add("module.backbone.blocks.0.ga.alpha_norm.", alpha_norm)
    sd["module.backbone.blocks.0.ga.alpha_dot"] = alpha_dot.detach().clone()
    _add("module.backbone.blocks.0.ga.proj.", proj)
    _add("module.backbone.blocks.0.norm_2.", norm2)
    _add("module.backbone.blocks.0.ffn.so3_linear_1.", blk_ffn["l1"])
    _add("module.backbone.blocks.0.ffn.so3_linear_2.", blk_ffn["l2"])
    if use_grid_mlp:
        _add("module.backbone.blocks.0.ffn.scalar_mlp.", blk_ffn["scalar_mlp"])
        _add("module.backbone.blocks.0.ffn.grid_mlp.", blk_ffn["grid_mlp"])
    else:
        _add("module.backbone.blocks.0.ffn.gating_linear.", blk_ffn["gating_linear"])
    _add("module.backbone.norm.", final_norm)
    _add("module.output_heads.energy.energy_block.so3_linear_1.", head_ffn["l1"])
    _add("module.output_heads.energy.energy_block.so3_linear_2.", head_ffn["l2"])
    if use_grid_mlp:
        _add(
            "module.output_heads.energy.energy_block.scalar_mlp.",
            head_ffn["scalar_mlp"],
        )
        _add("module.output_heads.energy.energy_block.grid_mlp.", head_ffn["grid_mlp"])
    else:
        _add(
            "module.output_heads.energy.energy_block.gating_linear.",
            head_ffn["gating_linear"],
        )

    cfg = {
        "model": {
            "backbone": {
                "max_radius": rcut,
                "max_num_elements": 90,
                "num_layers": 1,
                "sphere_channels": c_dim,
                "attn_hidden_channels": h_attn,
                "num_heads": n_heads,
                "attn_alpha_channels": d_alpha,
                "attn_value_channels": d_val,
                "ffn_hidden_channels": ffn_h,
                "norm_type": "rms_norm_sh",
                "lmax_list": [lmax],
                "mmax_list": [mmax],
                "edge_channels": edge_ch,
                "use_atom_edge_embedding": True,
                "share_atom_edge_embedding": share_atom_edge,
                "use_m_share_rad": False,
                "use_attn_renorm": True,
                "use_gate_act": use_gate_act,
                "use_grid_mlp": use_grid_mlp,
                "use_sep_s2_act": True,
                "avg_num_nodes": avg_num_nodes,
                "avg_degree": avg_degree,
            },
            "heads": {"energy": {"reduce": "sum"}},
        }
    }
    ckpt_path = (
        tmp_path / f"eqv2_l{lmax}_m{mmax}_g{int(use_gate_act)}_gm{int(use_grid_mlp)}.pt"
    )
    torch.save({"config": cfg, "state_dict": sd}, ckpt_path)

    # Evaluate exact PyTorch oracle energy & autograd forces (with smooth quaternion Wigner-D)
    wdm = fc_qwu.create_wigner_data_module(lmax=lmax, lmin=5).double()
    coeff_idx = so3_grid_ll.mapping.coefficient_idx(lmax, mmax)
    order = mapping.to_m.argmax(dim=1)
    # Build rotate_inv_rescale matching EquiformerV2 SO3_Rotation.rotate_inv
    inv_rescale = torch.ones((1, (lmax + 1) ** 2, (lmax + 1) ** 2), dtype=torch.float64)
    for lv in range(mmax + 1, lmax + 1):
        s_i, e_i = lv * lv, (lv + 1) ** 2
        inv_rescale[:, s_i:e_i, s_i:e_i] = math.sqrt((2 * lv + 1) / (2 * mmax + 1))
    inv_rescale = inv_rescale[:, :, coeff_idx][:, :, order]

    gate_m = fc_act.GateActivation(lmax, mmax, h_attn, m_prime=True)
    sep_s2_m = fc_act.SeparableS2Activation_M(
        lmax, mmax, {"lmax_mmax": so3_grid_lm}, to_m
    ).double()
    gate_ffn = fc_act.GateActivation(lmax, lmax, ffn_h, m_prime=False)
    sep_s2_ffn = fc_act.SeparableS2Activation(
        lmax, lmax, {"lmax_mmax": so3_grid_ll}
    ).double()

    src, dst, _, _, _ = _build_edges(_POS_H2O_DIMER, _TYPES_H2O_DIMER, rcut)
    src_t = torch.tensor(src, dtype=torch.long)
    dst_t = torch.tensor(dst, dtype=torch.long)
    z_t = torch.tensor(_Z_H2O_DIMER, dtype=torch.long)
    pos_t = torch.tensor(_POS_H2O_DIMER, dtype=torch.float64, requires_grad=True)

    ev_t = pos_t[src_t] - pos_t[dst_t]
    dist_t = torch.linalg.norm(ev_t, dim=-1)
    wig, wig_inv = fc_quat.axis_angle_wigner_hybrid(
        ev_t,
        lmax,
        gamma=torch.zeros(len(src), dtype=torch.float64),
        coeffs=wdm.coeffs,
        U_blocks=wdm.U_blocks,
        custom_kernels=wdm.custom_kernels,
    )
    wig = wig.index_select(1, coeff_idx).index_select(1, order)
    wig_inv = wig_inv.index_select(2, coeff_idx).index_select(2, order) * inv_rescale

    edge_dist = dist_exp(dist_t)
    if share_atom_edge:
        edge_dist = torch.cat(
            [edge_dist, shared_src(z_t[src_t]), shared_dst(z_t[dst_t])], dim=-1
        )
    x = torch.zeros((len(_POS_H2O_DIMER), (lmax + 1) ** 2, c_dim), dtype=torch.float64)
    x[:, 0, :] = sphere_emb(z_t)

    ede_in_t = (
        edge_dist
        if share_atom_edge
        else torch.cat([edge_dist, ede_src(z_t[src_t]), ede_dst(z_t[dst_t])], dim=-1)
    )
    rad_ede = ede_rad(ede_in_t).reshape(-1, lmax + 1, c_dim)
    ede_msg = torch.bmm(wig_inv[:, :, : lmax + 1], rad_ede) / avg_degree
    x = x + torch.zeros_like(x).index_add(0, dst_t, ede_msg)

    # Attention block
    x_res = x
    xn = norm1(x)
    ga_in_t = (
        edge_dist
        if share_atom_edge
        else torch.cat([edge_dist, ga_src(z_t[src_t]), ga_dst(z_t[dst_t])], dim=-1)
    )
    x_rot = torch.bmm(wig, torch.cat([xn[src_t], xn[dst_t]], dim=2))
    xm, x_ext = so2_1(x_rot, ga_in_t)
    x_alpha = x_ext[:, : n_heads * d_alpha]
    x_gate = x_ext[:, n_heads * d_alpha :]
    xm = gate_m(x_gate, xm) if use_gate_act else sep_s2_m(x_gate, xm)
    xm = so2_2(xm)
    logits = torch.einsum(
        "bik,ik->bi",
        alpha_act(alpha_norm(x_alpha.reshape(-1, n_heads, d_alpha))),
        alpha_dot,
    )
    exp_l = torch.exp(logits - logits.mean(dim=0, keepdim=True))
    denom = torch.zeros((len(_POS_H2O_DIMER), n_heads), dtype=torch.float64).index_add(
        0, dst_t, exp_l
    )
    alpha = exp_l / denom[dst_t]
    xm = (
        xm.reshape(-1, xm.shape[1], n_heads, d_val) * alpha[:, None, :, None]
    ).reshape(-1, xm.shape[1], n_heads * d_val)
    x_back = torch.bmm(wig_inv, xm)
    x = x_res + proj(
        torch.zeros(
            (len(_POS_H2O_DIMER), (lmax + 1) ** 2, n_heads * d_val), dtype=torch.float64
        ).index_add(0, dst_t, x_back)
    )

    def _run_ffn(x_in, ffn_d):
        gs = (
            ffn_d["scalar_mlp"](x_in[:, 0:1, :])
            if use_grid_mlp
            else ffn_d["gating_linear"](x_in[:, 0:1, :])
        )
        xh = ffn_d["l1"](x_in)
        if use_grid_mlp:
            xg = so3_grid_ll.to_grid(xh, lmax, lmax)
            xg = ffn_d["grid_mlp"](xg)
            xh = so3_grid_ll.from_grid(xg, lmax, lmax)
            xh = torch.cat([gs, xh[:, 1:, :]], dim=1)
        elif use_gate_act:
            xh = gate_ffn(gs, xh)
        else:
            xh = sep_s2_ffn(gs, xh)
        return ffn_d["l2"](xh)

    x = x + _run_ffn(norm2(x), blk_ffn)
    x = final_norm(x)
    e_t = _run_ffn(x, head_ffn)[:, 0, 0].sum() / avg_num_nodes
    (grad_pos,) = torch.autograd.grad(e_t, pos_t)
    e_ref = float(e_t.detach().item())
    f_ref = (-grad_pos).detach().numpy().astype(np.float64)

    for dt in ("float64", "float32"):
        traced, spec = load_and_trace_eqv2(
            ckpt_path,
            species=_SPECIES_OH,
            edge_dtype=dt,
            trace_n_atoms=len(_POS_H2O_DIMER),
            trace_n_edges=len(src),
        )
        assert "UNTRAINED RANDOM WEIGHTS" not in spec.training_level
        e_got, f_got = _eval_traced(
            traced, _POS_H2O_DIMER, _TYPES_H2O_DIMER, spec.rcut, dt
        )
        assert abs(e_got - e_ref) / len(_POS_H2O_DIMER) < 1e-5
        assert float(np.sqrt(np.mean((f_got - f_ref) ** 2))) < 1e-4


# ---------------------------------------------------------------------------
# 5. GRACE real tensorpotential checkpoint parity
# ---------------------------------------------------------------------------


def test_grace_real_tensorpotential_checkpoint_parity(tmp_path: Path) -> None:
    pytest.importorskip("generativeqc_compiler")
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    pytest.importorskip("tensorpotential")
    import tensorflow as tf
    from ase import Atoms
    from tensorpotential.calculator.asecalculator import TPCalculator
    from tensorpotential.instructions.base import save_instructions_dict
    from tensorpotential.instructions.compute import (
        BondLength,
        FCRight2Left,
        FunctionReduceN,
        MLPRadialFunction,
        ProductFunction,
        RadialBasis,
        ScalarChemicalEmbedding,
        ScaledBondVector,
        SingleParticleBasisFunctionEquivariantInd,
        SingleParticleBasisFunctionScalarInd,
        SphericalHarmonic,
    )
    from tensorpotential.instructions.output import (
        ConstantScaleShiftTarget,
        CreateOutputTarget,
        LinMLPOut2ScalarTarget,
    )
    from tensorpotential.tensorpot import TensorPotential

    tf.random.set_seed(2026)
    np.random.seed(2026)

    # Build a real 2-layer GRACE instruction graph (matching GRACE-2L-OAM architecture)
    bl = BondLength(name="BondLength")
    sbv = ScaledBondVector(bond_length=bl, name="ScaledBondVector")
    rb = RadialBasis(
        bonds=bl, basis_type="Cheb", nfunc=6, p=5, rcut=5.0, name="RadialBasis"
    )
    r0 = MLPRadialFunction(
        basis=rb, hidden_layers=[16], activation="tanh", lmax=2, n_rad_max=8, name="R0"
    )
    y = SphericalHarmonic(vhat=sbv, lmax=2, name="Y")
    z = ScalarChemicalEmbedding(
        element_map={"H": 0, "O": 1}, embedding_size=8, name="Z"
    )
    a = SingleParticleBasisFunctionScalarInd(
        radial=r0, angular=y, indicator=z, avg_n_neigh=5.0, name="A"
    )
    a1 = FCRight2Left(left=a, right=a, n_out=8, norm_out=True, name="A1")
    aa = ProductFunction(left=a1, right=a1, lmax=2, Lmax=2, normalize=True, name="AA")
    i0 = FunctionReduceN(
        instructions=[a, aa],
        ls_max=[1, 1],
        n_out=8,
        allowed_l_p=[[0, 1], [1, -1]],
        is_central_atom_type_dependent=True,
        number_of_atom_types=2,
        name="I0",
    )
    r1 = MLPRadialFunction(
        basis=rb, hidden_layers=[16], activation="tanh", lmax=2, n_rad_max=8, name="R1"
    )
    yi = SingleParticleBasisFunctionEquivariantInd(
        radial=r1,
        angular=y,
        indicator=i0,
        lmax=2,
        Lmax=2,
        avg_n_neigh=5.0,
        normalize=True,
        name="YI",
    )
    rho = FunctionReduceN(
        instructions=[a, aa, yi],
        ls_max=[0, 0, 0],
        n_out=6,
        allowed_l_p=[[0, 1]],
        is_central_atom_type_dependent=True,
        number_of_atom_types=2,
        name="rho",
    )
    ae = CreateOutputTarget(initial_value=0.0, name="atomic_energy")
    ro = LinMLPOut2ScalarTarget(
        origin=[rho], target=ae, hidden_layers=[16], normalize="layer", name="MLPOut"
    )
    cs = ConstantScaleShiftTarget(target=ae, scale=1.75, shift=-0.25, name="ScaleShift")

    instrs = {
        ins.name: ins
        for ins in [bl, sbv, rb, r0, y, z, a, a1, aa, i0, r1, yi, rho, ae, ro, cs]
    }
    tp = TensorPotential(potential=instrs, param_dtype=tf.float64)

    ckpt_dir = tmp_path / "grace_2l_ckpt"
    ckpt_dir.mkdir()
    save_instructions_dict(str(ckpt_dir / "model.yaml"), instrs)
    tp.save_checkpoint(checkpoint_name=str(ckpt_dir / "checkpoint"), verbose=False)

    atoms = Atoms(
        symbols=_SYMS_H2O_DIMER,
        positions=_POS_H2O_DIMER,
        cell=[15.0, 15.0, 15.0],
        pbc=False,
    )
    atoms.calc = TPCalculator(tp.model)
    e_ref = float(atoms.get_potential_energy())
    f_ref = np.asarray(atoms.get_forces(), dtype=np.float64)

    n_e = len(_build_edges(_POS_H2O_DIMER, _TYPES_H2O_DIMER, 5.0)[0])
    for dt in ("float64", "float32"):
        traced, spec = load_and_trace_grace(
            ckpt_dir,
            species=_SPECIES_OH,
            edge_dtype=dt,
            trace_n_atoms=len(_POS_H2O_DIMER),
            trace_n_edges=n_e,
        )
        assert "UNTRAINED RANDOM WEIGHTS" not in spec.training_level
        e_got, f_got = _eval_traced(
            traced, _POS_H2O_DIMER, _TYPES_H2O_DIMER, spec.rcut, dt
        )
        de_per_atom = abs(e_got - e_ref) / len(_POS_H2O_DIMER)
        f_rmse = float(np.sqrt(np.mean((f_got - f_ref) ** 2)))
        assert de_per_atom < 1e-5, f"GRACE {dt} |dE|/atom={de_per_atom}"
        assert f_rmse < 1e-4, f"GRACE {dt} F_RMSE={f_rmse}"


@pytest.mark.parametrize(
    "ckpt_dirname",
    ["GRACE-FS-OAM_28Feb25", "GRACE-1L-OAM_2Feb25", "GRACE-2L-OAM_28Jan25"],
)
def test_grace_official_foundation_checkpoints_if_cached(ckpt_dirname: str) -> None:
    """Verify official downloaded GRACE-FS/1L/2L-OAM checkpoints when present locally."""
    pytest.importorskip("generativeqc_compiler")
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    pytest.importorskip("tensorpotential")

    env_dir = os.environ.get("GRACE_TEST_CHECKPOINT_DIR", "").strip()
    search_roots = [
        *([] if not env_dir else [Path(env_dir)]),
        Path.home() / ".cache" / "grace" / "checkpoints",
    ]
    ckpt_dir = None
    for root in search_roots:
        cand = root / ckpt_dirname
        if (cand / "model.yaml").is_file():
            ckpt_dir = cand
            break
    if ckpt_dir is None:
        pytest.skip(f"Official GRACE checkpoint '{ckpt_dirname}' not cached locally")

    import tensorflow as tf
    from ase import Atoms
    from tensorpotential.calculator.asecalculator import TPCalculator
    from tensorpotential.instructions.base import load_instructions
    from tensorpotential.tensorpot import TensorPotential

    tp = TensorPotential(
        potential=load_instructions(str(ckpt_dir / "model.yaml")),
        param_dtype=tf.float64,
    )
    tp.load_checkpoint(
        str(ckpt_dir / "checkpoint"),
        expect_partial=True,
        assert_consumed=False,
        assert_existing_objects_matched=False,
    )
    atoms = Atoms(
        symbols=_SYMS_H2O_DIMER,
        positions=_POS_H2O_DIMER,
        cell=[15.0, 15.0, 15.0],
        pbc=False,
    )
    atoms.calc = TPCalculator(tp.model)
    e_ref = float(atoms.get_potential_energy())
    f_ref = np.asarray(atoms.get_forces(), dtype=np.float64)

    n_e = len(_build_edges(_POS_H2O_DIMER, _TYPES_H2O_DIMER, 6.0)[0])
    traced, spec = load_and_trace_grace(
        ckpt_dir,
        species=_SPECIES_OH,
        edge_dtype="float64",
        trace_n_atoms=len(_POS_H2O_DIMER),
        trace_n_edges=n_e,
    )
    e_got, f_got = _eval_traced(
        traced, _POS_H2O_DIMER, _TYPES_H2O_DIMER, spec.rcut, "float64"
    )
    assert abs(e_got - e_ref) / len(_POS_H2O_DIMER) < 1e-12
    assert float(np.sqrt(np.mean((f_got - f_ref) ** 2))) < 1e-11
