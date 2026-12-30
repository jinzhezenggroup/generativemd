"""Universal numerical parity & FD-force tests across ALL deepmd-kit model families.

Verifies that :func:`generativemd.potentials.mlip.deepmd.load_and_trace_deepmd`
reproduces the official ``deepmd.dpmodel`` energy oracle AND exact conservative
finite-difference forces across every registered DeePMD-kit descriptor and
atomic model:

  - ``se_e2_a`` (``tanh``, ``gelu``, ``silu``, ``type_one_side=False``, ``exclude_types``)
  - ``se_e2_r`` (``tanh``, ``gelu``)
  - ``se_e3`` (3-body angular)
  - ``se_e3_tebd`` (``concat`` and ``strip``)
  - ``se_atten`` / ``dpa1`` (``attn_layer=0`` and ``attn_layer=1``)
  - ``se_atten_v2`` (``attn_layer=0`` and ``attn_layer=1``)
  - ``dpa2`` (``repinit`` + ``repformers`` with edge-pair attention)
  - ``dpa3`` (``se_repflow`` on ``(N, E, P)`` edge-pair graph)
  - ``dpa4`` / ``sezm``
  - ``dpa4c``
  - ``hybrid`` (``se_e2_a + se_e2_r`` and ``se_e2_a + se_e3``)
  - ``pairtab`` (``PairTabAtomicModel``)
  - ``zbl`` (``DPZBLModel`` / ``DPZBLLinearEnergyAtomicModel``)
  - ``linear`` (``LinearEnergyModel``)
  - ``fparam`` conditioning & species subsetting
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from generative_compiler.tensor import execute
from generativemd.potentials.mlip.deepmd import load_and_trace_deepmd

deepmd_dp = pytest.importorskip("deepmd.dpmodel")


def _cluster_coords_and_types() -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 5-atom O/H cluster with diverse interatomic distances in [0.95, 3.8] A."""
    coords = np.array(
        [
            [0.00, 0.00, 0.00],
            [0.98, 0.12, -0.05],
            [-0.28, 0.94, 0.11],
            [2.45, 0.35, -0.42],
            [2.10, 1.28, 0.55],
        ],
        dtype=np.float64,
    )
    atype = np.array([0, 1, 1, 0, 1], dtype=np.int64)
    return coords, atype


def _build_edge_graph_feeds(
    coords: np.ndarray,
    atype: np.ndarray,
    rcut: float,
    *,
    edge_dtype: str = "float64",
) -> dict[str, np.ndarray]:
    n = coords.shape[0]
    src_l: list[int] = []
    dst_l: list[int] = []
    vec_l: list[np.ndarray] = []
    row_ptr = [0]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dv = coords[j] - coords[i]
            if float(np.linalg.norm(dv)) < rcut:
                dst_l.append(i)
                src_l.append(j)
                vec_l.append(dv)
        row_ptr.append(len(dst_l))
    dst_idx = np.array(dst_l, dtype=np.int64)
    src_idx = np.array(src_l, dtype=np.int64)
    edge_vec = np.asarray(vec_l, dtype=np.dtype(edge_dtype)).reshape(-1, 3)

    pq_l: list[int] = []
    pk_l: list[int] = []
    pd_l: list[int] = []
    for i in range(n):
        eb, ee = row_ptr[i], row_ptr[i + 1]
        for a in range(eb, ee):
            for b in range(eb, ee):
                pq_l.append(a)
                pk_l.append(b)
                pd_l.append(i)

    return {
        "edge_vec": edge_vec,
        "dst_idx": dst_idx,
        "src_idx": src_idx,
        "dst_type": atype.astype(np.int64),
        "dst_type_e": atype[dst_idx].astype(np.int64),
        "src_type_e": atype[src_idx].astype(np.int64),
        "pair_q": np.array(pq_l, dtype=np.int64),
        "pair_k": np.array(pk_l, dtype=np.int64),
        "pair_dst": np.array(pd_l, dtype=np.int64),
    }


def _build_dense_nlist_feeds(
    coords: np.ndarray,
    atype: np.ndarray,
    rcut: float,
    sel: list[int],
    mixed_types: bool,
    *,
    edge_dtype: str = "float64",
) -> dict[str, np.ndarray]:
    n = coords.shape[0]
    nsel = int(sum(sel))
    nlist = np.zeros((n, nsel), dtype=np.int64)
    nlist_mask = np.zeros((n, nsel), dtype=np.bool_)
    offsets = [0]
    for s in sel:
        offsets.append(offsets[-1] + int(s))
    for i in range(n):
        if mixed_types:
            pos = 0
            for j in range(n):
                if i == j:
                    continue
                if float(np.linalg.norm(coords[j] - coords[i])) < rcut and pos < nsel:
                    nlist[i, pos] = j
                    nlist_mask[i, pos] = True
                    pos += 1
        else:
            cnt = [0] * len(sel)
            for j in range(n):
                if i == j:
                    continue
                if float(np.linalg.norm(coords[j] - coords[i])) < rcut:
                    tj = int(atype[j])
                    pos = offsets[tj] + cnt[tj]
                    if pos < offsets[tj + 1]:
                        nlist[i, pos] = j
                        nlist_mask[i, pos] = True
                        cnt[tj] += 1
    return {
        "extended_coord": np.asarray(coords, dtype=np.dtype(edge_dtype)),
        "extended_atype": atype.astype(np.int64),
        "local_atype": atype.astype(np.int64),
        "nlist": nlist.reshape(-1),
        "nlist_mask": nlist_mask.reshape(-1),
        "mapping": np.arange(n, dtype=np.int64),
        "local_idx": np.arange(n, dtype=np.int64),
    }


def _eval_traced(
    traced,
    spec,
    coords: np.ndarray,
    atype: np.ndarray,
    *,
    edge_dtype: str = "float64",
) -> tuple[float, np.ndarray, np.ndarray]:
    in_names = {nd.attrs["name"] for nd in traced.program.nodes if nd.op == "input"}
    is_dense = "extended_coord" in in_names and "coord_grad" in traced.program.outputs
    if is_dense:
        feeds_all = _build_dense_nlist_feeds(
            coords,
            atype,
            spec.rcut,
            list(spec.extra_metadata["nlist_sel"]),
            bool(spec.extra_metadata["nlist_mixed_types"]),
            edge_dtype=edge_dtype,
        )
    else:
        feeds_all = _build_edge_graph_feeds(
            coords, atype, spec.rcut, edge_dtype=edge_dtype
        )
    feeds: dict[str, np.ndarray] = dict(traced.weight_feeds)
    for k, v in feeds_all.items():
        if k in in_names:
            feeds[k] = v
    if traced.seed_input_name in in_names:
        feeds[traced.seed_input_name] = np.array(
            1.0, dtype=np.dtype(traced.program.outputs["energy"].spec.dtype)
        )
    out = execute(traced.program, feeds).outputs
    energy = float(np.asarray(out["energy"]).reshape(()))
    atom_e = np.asarray(out["atom_energy"], dtype=np.float64).reshape(-1)
    if is_dense:
        forces = -np.asarray(out["coord_grad"], dtype=np.float64).reshape(-1, 3)
    else:
        edge_grad = np.asarray(out["edge_grad"], dtype=np.float64)
        forces = np.zeros_like(coords, dtype=np.float64)
        dst_idx = feeds_all["dst_idx"]
        src_idx = feeds_all["src_idx"]
        for e_i in range(len(dst_idx)):
            g_e = edge_grad[e_i]
            forces[dst_idx[e_i]] += g_e
            forces[src_idx[e_i]] -= g_e
    return energy, atom_e, forces


def _eval_dpmodel_oracle(
    dp_model, coords: np.ndarray, atype: np.ndarray, fparam=None
) -> tuple[float, np.ndarray]:
    c_in = coords.reshape(1, -1, 3).astype(np.float64)
    a_in = atype.reshape(1, -1).astype(np.int64)
    ret = dp_model.call(c_in, a_in, box=None, fparam=fparam)
    if "atom_energy" in ret:
        energy = float(np.asarray(ret["energy"]).reshape(()))
        atom_e = np.asarray(ret["atom_energy"], dtype=np.float64).reshape(-1)
    else:
        energy = float(np.asarray(ret["energy_redu"]).reshape(()))
        atom_e = np.asarray(ret["energy"], dtype=np.float64).reshape(-1)
    return energy, atom_e


def _fd_forces(
    traced,
    spec,
    coords: np.ndarray,
    atype: np.ndarray,
    *,
    eps: float = 1e-5,
    edge_dtype: str = "float64",
) -> np.ndarray:
    f_fd = np.zeros_like(coords, dtype=np.float64)
    for i in range(coords.shape[0]):
        for d in range(3):
            cp = coords.copy()
            cm = coords.copy()
            cp[i, d] += eps
            cm[i, d] -= eps
            ep, _, _ = _eval_traced(traced, spec, cp, atype, edge_dtype=edge_dtype)
            em, _, _ = _eval_traced(traced, spec, cm, atype, edge_dtype=edge_dtype)
            f_fd[i, d] = -(ep - em) / (2.0 * eps)
    return f_fd


def _make_standard_model(
    desc_cfg: dict,
    *,
    fit_act: str = "tanh",
    numb_fparam: int = 0,
    precision: str = "float64",
):
    from deepmd.dpmodel.descriptor.base_descriptor import BaseDescriptor
    from deepmd.dpmodel.fitting.ener_fitting import EnergyFittingNet
    from deepmd.dpmodel.model.ener_model import EnergyModel

    cfg = dict(desc_cfg)
    if cfg.get("type") == "hybrid":
        cfg["list"] = [
            {**c, "precision": c.get("precision", precision)} for c in cfg["list"]
        ]
    else:
        cfg.setdefault("precision", precision)
    desc = BaseDescriptor(**cfg, ntypes=2)
    fit = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=desc.get_dim_out(),
        neuron=[8, 8],
        activation_function=fit_act,
        mixed_types=desc.mixed_types(),
        numb_fparam=numb_fparam,
        precision=precision,
        seed=42,
    )
    return EnergyModel(desc, fit, type_map=["O", "H"])


def _write_pairtab_file(path) -> None:
    # Cubic-spline pair table for 2 species -> 3 unique pairs: (0,0), (0,1), (1,1).
    r = np.linspace(0.5, 4.5, 81)
    v00 = 2.0 * np.exp(-1.5 * r)
    v01 = 1.5 * np.exp(-1.3 * r)
    v11 = 1.0 * np.exp(-1.8 * r)
    lines = ["# r  O-O  O-H  H-H\n"]
    for ri, a, b, c in zip(r, v00, v01, v11, strict=True):
        lines.append(f"{ri:.6f} {a:.10f} {b:.10f} {c:.10f}\n")
    path.write_text("".join(lines), encoding="utf-8")


@pytest.mark.parametrize(
    "name,desc_cfg,fit_act,atol_e",
    [
        (
            "se_e2_a_tanh",
            {
                "type": "se_e2_a",
                "sel": [8, 8],
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [4, 8],
                "axis_neuron": 4,
                "seed": 1,
            },
            "tanh",
            1e-5,
        ),
        (
            "se_e2_a_gelu",
            {
                "type": "se_e2_a",
                "sel": [8, 8],
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [4, 8],
                "axis_neuron": 4,
                "activation_function": "gelu",
                "seed": 2,
            },
            "gelu",
            1e-5,
        ),
        (
            "se_e2_a_silu_twoside",
            {
                "type": "se_e2_a",
                "sel": [8, 8],
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [4, 8],
                "axis_neuron": 4,
                "activation_function": "silu",
                "type_one_side": False,
                "seed": 3,
            },
            "silu",
            1e-5,
        ),
        (
            "se_e2_a_excl",
            {
                "type": "se_e2_a",
                "sel": [8, 8],
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [4, 8],
                "axis_neuron": 4,
                "exclude_types": [[1, 1]],
                "seed": 4,
            },
            "tanh",
            1e-5,
        ),
        (
            "se_e2_r_tanh",
            {
                "type": "se_e2_r",
                "sel": [8, 8],
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [4, 8],
                "seed": 5,
            },
            "tanh",
            1e-5,
        ),
        (
            "se_e2_r_gelu",
            {
                "type": "se_e2_r",
                "sel": [8, 8],
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [4, 8],
                "activation_function": "gelu",
                "seed": 6,
            },
            "softplus",
            1e-5,
        ),
        (
            "se_e3",
            {
                "type": "se_e3",
                "sel": [8, 8],
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [4, 8],
                "seed": 7,
            },
            "tanh",
            1e-7,
        ),
        (
            "se_e3_tebd_concat",
            {
                "type": "se_e3_tebd",
                "sel": 12,
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [4, 8],
                "tebd_dim": 4,
                "tebd_input_mode": "concat",
                "seed": 8,
            },
            "tanh",
            1e-7,
        ),
        (
            "se_e3_tebd_strip",
            {
                "type": "se_e3_tebd",
                "sel": 12,
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [4, 8],
                "tebd_dim": 4,
                "tebd_input_mode": "strip",
                "seed": 9,
            },
            "tanh",
            1e-7,
        ),
        (
            "se_atten_L0",
            {
                "type": "se_atten",
                "sel": 12,
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [4, 8],
                "axis_neuron": 4,
                "attn": 8,
                "attn_layer": 0,
                "seed": 10,
            },
            "tanh",
            1e-7,
        ),
        (
            "se_atten_L1_nonsmooth",
            {
                "type": "se_atten",
                "sel": 12,
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [4, 8],
                "axis_neuron": 4,
                "attn": 8,
                "attn_layer": 1,
                "smooth_type_embedding": False,
                "seed": 11,
            },
            "tanh",
            1e-7,
        ),
        (
            "se_atten_v2_L0",
            {
                "type": "se_atten_v2",
                "sel": 12,
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [4, 8],
                "axis_neuron": 4,
                "attn": 8,
                "attn_layer": 0,
                "seed": 12,
            },
            "tanh",
            1e-7,
        ),
        (
            "se_atten_v2_L1",
            {
                "type": "se_atten_v2",
                "sel": 12,
                "rcut_smth": 0.5,
                "rcut": 4.0,
                "neuron": [4, 8],
                "axis_neuron": 4,
                "attn": 8,
                "attn_layer": 1,
                "seed": 13,
            },
            "tanh",
            1e-3,
        ),
        (
            "dpa2_full",
            {
                "type": "dpa2",
                "seed": 14,
                "repinit": {
                    "tebd_dim": 8,
                    "rcut": 4.2,
                    "rcut_smth": 0.5,
                    "nsel": 16,
                    "neuron": [4, 8],
                    "axis_neuron": 4,
                    "set_davg_zero": True,
                },
                "repformer": {
                    "rcut": 3.5,
                    "rcut_smth": 0.5,
                    "nsel": 12,
                    "nlayers": 1,
                    "g1_dim": 8,
                    "g2_dim": 4,
                    "axis_neuron": 4,
                    "attn2_hidden": 4,
                    "attn2_nhead": 2,
                    "attn1_hidden": 4,
                    "attn1_nhead": 2,
                },
            },
            "tanh",
            1e-7,
        ),
        (
            "dpa3_repflow",
            {
                "type": "dpa3",
                "seed": 16,
                "repflow": {
                    "n_dim": 8,
                    "e_dim": 4,
                    "a_dim": 4,
                    "nlayers": 1,
                    "e_rcut": 4.0,
                    "e_rcut_smth": 0.5,
                    "e_sel": 12,
                    "a_rcut": 3.5,
                    "a_rcut_smth": 0.5,
                    "a_sel": 12,
                    "axis_neuron": 4,
                },
            },
            "silu",
            1e-6,
        ),
        (
            "hybrid_sea_ser",
            {
                "type": "hybrid",
                "list": [
                    {
                        "type": "se_e2_a",
                        "sel": [8, 8],
                        "rcut_smth": 0.5,
                        "rcut": 4.0,
                        "neuron": [4, 8],
                        "axis_neuron": 4,
                        "seed": 17,
                    },
                    {
                        "type": "se_e2_r",
                        "sel": [8, 8],
                        "rcut_smth": 0.5,
                        "rcut": 3.2,
                        "neuron": [4, 8],
                        "seed": 18,
                    },
                ],
            },
            "tanh",
            1e-5,
        ),
        (
            "hybrid_sea_se3",
            {
                "type": "hybrid",
                "list": [
                    {
                        "type": "se_e2_a",
                        "sel": [8, 8],
                        "rcut_smth": 0.5,
                        "rcut": 4.0,
                        "neuron": [4, 8],
                        "axis_neuron": 4,
                        "seed": 19,
                    },
                    {
                        "type": "se_e3",
                        "sel": [8, 8],
                        "rcut_smth": 0.5,
                        "rcut": 3.5,
                        "neuron": [4, 8],
                        "seed": 20,
                    },
                ],
            },
            "tanh",
            1e-5,
        ),
    ],
)
def test_deepmd_standard_descriptor_families(
    name: str, desc_cfg: dict, fit_act: str, atol_e: float
) -> None:
    m = _make_standard_model(desc_cfg, fit_act=fit_act, precision="float64")
    coords, atype = _cluster_coords_and_types()
    e_ref, ae_ref = _eval_dpmodel_oracle(m, coords, atype)
    probe = _build_edge_graph_feeds(
        coords, atype, float(m.get_rcut()), edge_dtype="float64"
    )

    traced, spec = load_and_trace_deepmd(
        m.serialize(),
        edge_dtype="float64",
        spline_step=0.005,
        trace_n_atoms=len(atype),
        trace_n_all=len(atype),
        trace_n_edges=len(probe["dst_idx"]),
        trace_n_pairs=len(probe["pair_q"]),
    )
    e_got, ae_got, f_got = _eval_traced(
        traced, spec, coords, atype, edge_dtype="float64"
    )
    f_fd = _fd_forces(traced, spec, coords, atype, eps=1e-6, edge_dtype="float64")

    assert np.allclose(ae_got, ae_ref, atol=atol_e, rtol=1e-5), (
        f"{name} atom_energy mismatch: max_err={np.max(np.abs(ae_got - ae_ref)):.3e}"
    )
    assert abs(e_got - e_ref) <= atol_e * len(atype), (
        f"{name} total energy mismatch: {e_got} vs {e_ref}"
    )
    assert np.allclose(f_got, f_fd, atol=1e-5, rtol=1e-4), (
        f"{name} FD force mismatch: max_err={np.max(np.abs(f_got - f_fd)):.3e}"
    )


def test_deepmd_dpa4_and_dpa4c() -> None:
    from deepmd.dpmodel.descriptor.base_descriptor import BaseDescriptor
    from deepmd.dpmodel.fitting.ener_fitting import EnergyFittingNet
    from deepmd.dpmodel.model.dpa4_model import DPA4EnergyModel
    from deepmd.dpmodel.model.ener_model import EnergyModel

    coords, atype = _cluster_coords_and_types()
    probe = _build_edge_graph_feeds(coords, atype, 4.0, edge_dtype="float32")
    n_e = len(probe["dst_idx"])

    # DPA4 (SeZM)
    desc4 = BaseDescriptor(
        type="dpa4",
        rcut=4.0,
        sel=12,
        ntypes=2,
        channels=8,
        n_layers=1,
        lmax=1,
        num_heads=2,
        precision="float32",
    )
    fit4 = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=desc4.get_dim_out(),
        neuron=[8],
        mixed_types=True,
        precision="float32",
        seed=21,
    )
    m4 = DPA4EnergyModel(desc4, fit4, type_map=["O", "H"])
    _, ae_ref4 = _eval_dpmodel_oracle(m4, coords, atype)
    tr4, spec4 = load_and_trace_deepmd(
        m4,
        edge_dtype="float32",
        trace_n_atoms=len(atype),
        trace_n_all=len(atype),
        trace_n_edges=n_e,
    )
    _, ae_got4, f_got4 = _eval_traced(tr4, spec4, coords, atype, edge_dtype="float32")
    f_fd4 = _fd_forces(tr4, spec4, coords, atype, eps=1e-3, edge_dtype="float32")
    assert np.allclose(ae_got4, ae_ref4, atol=1e-4), (
        f"dpa4 mismatch: {ae_got4} vs {ae_ref4}"
    )
    assert np.allclose(f_got4, f_fd4, atol=2e-2)

    # DPA4C
    desc4c = BaseDescriptor(
        type="dpa4c", rcut=4.0, ntypes=2, channels=8, lmax=2, precision="float32"
    )
    fit4c = EnergyFittingNet(
        ntypes=2,
        dim_descrpt=desc4c.get_dim_out(),
        neuron=[8],
        mixed_types=True,
        precision="float32",
        seed=22,
    )
    m4c = EnergyModel(desc4c, fit4c, type_map=["O", "H"])
    _, ae_ref4c = _eval_dpmodel_oracle(m4c, coords, atype)
    tr4c, spec4c = load_and_trace_deepmd(
        m4c,
        edge_dtype="float32",
        spline_step=0.005,
        trace_n_atoms=len(atype),
        trace_n_all=len(atype),
        trace_n_edges=n_e,
    )
    _, ae_got4c, f_got4c = _eval_traced(
        tr4c, spec4c, coords, atype, edge_dtype="float32"
    )
    f_fd4c = _fd_forces(tr4c, spec4c, coords, atype, eps=1e-3, edge_dtype="float32")
    assert np.allclose(ae_got4c, ae_ref4c, atol=1e-4), (
        f"dpa4c mismatch: {ae_got4c} vs {ae_ref4c}"
    )
    assert np.allclose(f_got4c, f_fd4c, atol=2e-2)


def test_deepmd_pairtab_zbl_and_linear(tmp_path) -> None:
    from deepmd.dpmodel.atomic_model.linear_atomic_model import (
        DPZBLLinearEnergyAtomicModel,
        LinearEnergyAtomicModel,
    )
    from deepmd.dpmodel.atomic_model.pairtab_atomic_model import PairTabAtomicModel
    from deepmd.dpmodel.model.dp_linear_model import LinearEnergyModel
    from deepmd.dpmodel.model.dp_zbl_model import DPZBLModel
    from deepmd.dpmodel.model.make_model import make_model

    tab_path = tmp_path / "tab.txt"
    _write_pairtab_file(tab_path)
    coords, atype = _cluster_coords_and_types()
    n_e = len(
        _build_edge_graph_feeds(coords, atype, 4.0, edge_dtype="float64")["dst_idx"]
    )

    # 1. Standalone PairTabAtomicModel
    pt_am = PairTabAtomicModel(str(tab_path), rcut=4.0, sel=12, type_map=["O", "H"])
    pt_model_cls = make_model(PairTabAtomicModel)
    pt_model = pt_model_cls(str(tab_path), rcut=4.0, sel=12, type_map=["O", "H"])
    _, ae_ref_pt = _eval_dpmodel_oracle(pt_model, coords, atype)
    tr_pt, spec_pt = load_and_trace_deepmd(
        pt_am.serialize(),
        edge_dtype="float64",
        trace_n_atoms=len(atype),
        trace_n_all=len(atype),
        trace_n_edges=n_e,
    )
    _, ae_got_pt, f_got_pt = _eval_traced(
        tr_pt, spec_pt, coords, atype, edge_dtype="float64"
    )
    f_fd_pt = _fd_forces(tr_pt, spec_pt, coords, atype, eps=1e-6, edge_dtype="float64")
    assert np.allclose(ae_got_pt, ae_ref_pt, atol=1e-8)
    assert np.allclose(f_got_pt, f_fd_pt, atol=1e-6)

    # 2. DP + ZBL (DPZBLLinearEnergyAtomicModel) with active switching region
    dp_m = _make_standard_model(
        {
            "type": "se_atten",
            "sel": 12,
            "rcut_smth": 0.5,
            "rcut": 4.0,
            "neuron": [4, 8],
            "axis_neuron": 4,
            "attn": 8,
            "attn_layer": 0,
            "seed": 31,
        },
        precision="float64",
    )
    zbl_am = DPZBLLinearEnergyAtomicModel(
        dp_m.atomic_model,
        pt_am,
        sw_rmin=0.9,
        sw_rmax=1.6,
        type_map=["O", "H"],
        smin_alpha=0.1,
    )
    zbl_model = DPZBLModel(
        dp_m.atomic_model,
        pt_am,
        sw_rmin=0.9,
        sw_rmax=1.6,
        type_map=["O", "H"],
        smin_alpha=0.1,
    )
    _, ae_ref_zbl = _eval_dpmodel_oracle(zbl_model, coords, atype)
    tr_zbl, spec_zbl = load_and_trace_deepmd(
        zbl_am.serialize(),
        edge_dtype="float64",
        spline_step=0.005,
        trace_n_atoms=len(atype),
        trace_n_all=len(atype),
        trace_n_edges=n_e,
    )
    _, ae_got_zbl, f_got_zbl = _eval_traced(
        tr_zbl, spec_zbl, coords, atype, edge_dtype="float64"
    )
    f_fd_zbl = _fd_forces(
        tr_zbl, spec_zbl, coords, atype, eps=1e-6, edge_dtype="float64"
    )
    assert np.allclose(ae_got_zbl, ae_ref_zbl, atol=1e-5)
    assert np.allclose(f_got_zbl, f_fd_zbl, atol=1e-5)

    # 3. LinearEnergyAtomicModel (weighted sum of two mixed-type models with different cutoffs)
    dp_m2 = _make_standard_model(
        {
            "type": "se_e3_tebd",
            "sel": 12,
            "rcut_smth": 0.5,
            "rcut": 3.2,
            "neuron": [4, 8],
            "tebd_dim": 4,
            "seed": 32,
        },
        precision="float64",
    )
    n_p = len(
        _build_edge_graph_feeds(coords, atype, 4.0, edge_dtype="float64")["pair_q"]
    )
    lin_am = LinearEnergyAtomicModel(
        models=[dp_m.atomic_model, dp_m2.atomic_model],
        type_map=["O", "H"],
        weights=[0.7, 0.3],
    )
    lin_model = LinearEnergyModel(
        models=[dp_m.atomic_model, dp_m2.atomic_model],
        type_map=["O", "H"],
        weights=[0.7, 0.3],
    )
    _, ae_ref_lin = _eval_dpmodel_oracle(lin_model, coords, atype)
    tr_lin, spec_lin = load_and_trace_deepmd(
        lin_am.serialize(),
        edge_dtype="float64",
        spline_step=0.005,
        trace_n_atoms=len(atype),
        trace_n_all=len(atype),
        trace_n_edges=n_e,
        trace_n_pairs=n_p,
    )
    _, ae_got_lin, f_got_lin = _eval_traced(
        tr_lin, spec_lin, coords, atype, edge_dtype="float64"
    )
    f_fd_lin = _fd_forces(
        tr_lin, spec_lin, coords, atype, eps=1e-6, edge_dtype="float64"
    )
    assert np.allclose(ae_got_lin, ae_ref_lin, atol=1e-5)
    assert np.allclose(f_got_lin, f_fd_lin, atol=1e-5)


def test_deepmd_fparam_and_species_subset() -> None:
    coords, atype = _cluster_coords_and_types()
    n_e = len(
        _build_edge_graph_feeds(coords, atype, 4.0, edge_dtype="float64")["dst_idx"]
    )
    # fparam conditioning
    m_fp = _make_standard_model(
        {
            "type": "se_e2_a",
            "sel": [8, 8],
            "rcut_smth": 0.5,
            "rcut": 4.0,
            "neuron": [4, 8],
            "axis_neuron": 4,
            "seed": 41,
        },
        numb_fparam=2,
        precision="float64",
    )
    fp_val = np.array([[0.3, -0.7]], dtype=np.float64)
    _, ae_ref_fp = _eval_dpmodel_oracle(m_fp, coords, atype, fparam=fp_val)
    tr_fp, spec_fp = load_and_trace_deepmd(
        m_fp,
        fparam=[0.3, -0.7],
        edge_dtype="float64",
        spline_step=0.005,
        trace_n_atoms=len(atype),
        trace_n_all=len(atype),
        trace_n_edges=n_e,
    )
    _, ae_got_fp, _ = _eval_traced(tr_fp, spec_fp, coords, atype, edge_dtype="float64")
    assert np.allclose(ae_got_fp, ae_ref_fp, atol=1e-5)

    # Species subsetting ("H", "O" reversed order from ["O", "H"])
    m_sub = _make_standard_model(
        {
            "type": "se_atten",
            "sel": 12,
            "rcut_smth": 0.5,
            "rcut": 4.0,
            "neuron": [4, 8],
            "axis_neuron": 4,
            "attn": 8,
            "attn_layer": 0,
            "seed": 42,
        },
        precision="float64",
    )
    _, ae_ref_sub = _eval_dpmodel_oracle(m_sub, coords, atype)
    tr_sub, spec_sub = load_and_trace_deepmd(
        m_sub,
        species=("H", "O"),
        edge_dtype="float64",
        trace_n_atoms=len(atype),
        trace_n_all=len(atype),
        trace_n_edges=n_e,
    )
    assert spec_sub.type_map == ("H", "O")
    atype_rev = 1 - atype  # 0 -> H (idx 0), 1 -> O (idx 1)
    _, ae_got_sub, _ = _eval_traced(
        tr_sub, spec_sub, coords, atype_rev, edge_dtype="float64"
    )
    assert np.allclose(ae_got_sub, ae_ref_sub, atol=1e-7)


def test_deepmd_pb_raises_actionable_error(tmp_path: Path) -> None:
    """Passing a legacy TensorFlow .pb file must raise an actionable ValueError before torch.load."""
    pb_file = tmp_path / "frozen_model.pb"
    pb_file.write_bytes(b"\x08\x01\x12\x04fake-protobuf-bytes")

    with pytest.raises(ValueError) as exc_info:
        load_and_trace_deepmd(pb_file)

    msg = str(exc_info.value)
    assert "dp convert-backend" in msg
    assert "se_atten_v2" in msg
    assert "smooth_type_embedding" in msg
    assert "dp --pt" in msg
    assert "dp --jax" in msg
