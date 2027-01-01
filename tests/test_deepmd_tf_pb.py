"""Zero-TensorFlow unit tests for frozen DeePMD ``.pb`` loading in GenerativeMD."""

from __future__ import annotations

import sys
import typing

import numpy as np
import pytest
from generativemd.potentials.mlip.deepmd import load_and_trace_deepmd

if typing.TYPE_CHECKING:
    from pathlib import Path

try:
    from generative_compiler.tensor.native_jit import compile_and_load
    from generative_compiler.tf_graphdef import (
        TfAttrValue,
        TfDataType,
        TfGraphDef,
        TfNodeDef,
        encode_graph_def,
    )

    _HAS_TF_GRAPHDEF = True
except ImportError:
    _HAS_TF_GRAPHDEF = False

_requires_tf_graphdef = pytest.mark.skipif(
    not _HAS_TF_GRAPHDEF,
    reason="requires generative_compiler.tf_graphdef",
)


def test_missing_tf_graphdef_raises_upgrade_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Older generative-compiler without tf_graphdef raises an actionable upgrade hint."""
    monkeypatch.setitem(sys.modules, "generative_compiler.tf_graphdef", None)
    pb = tmp_path / "model.pb"
    pb.write_bytes(b"placeholder")
    with pytest.raises(RuntimeError, match="pip install -U generative-compiler"):
        load_and_trace_deepmd(pb)


def _const(
    name: str, arr: np.ndarray | np.generic | list[typing.Any] | float | bool
) -> typing.Any:
    return TfNodeDef(
        name=name,
        op="Const",
        attrs={"value": TfAttrValue("tensor", np.asarray(arr))},
    )


def _ph(name: str, dt: typing.Any) -> typing.Any:
    return TfNodeDef(
        name=name, op="Placeholder", attrs={"dtype": TfAttrValue("type", int(dt))}
    )


def _make_minimal_mixed_pb(
    tmp_path: Path,
    *,
    compressed: bool = False,
    with_zbl: bool = False,
) -> tuple[object, np.ndarray]:
    """Build a minimal valid frozen DeePMD mixed-type ``.pb`` using zero TF deps."""
    ntypes = 2
    nsel = 4
    n_out = 6
    rng = np.random.default_rng(17)
    davg = np.zeros((ntypes, nsel * 4), dtype=np.float64)
    dstd = np.ones((ntypes, nsel * 4), dtype=np.float64)
    w_fit = rng.normal(scale=0.2, size=(4 * n_out, 1)).astype(np.float64)
    b_fit = np.array([0.05], dtype=np.float64)

    nodes: list[TfNodeDef] = [
        _ph("t_coord", TfDataType.DT_DOUBLE),
        _ph("t_type", TfDataType.DT_INT32),
        _ph("t_natoms", TfDataType.DT_INT32),
        _ph("t_box", TfDataType.DT_DOUBLE),
        _ph("t_mesh", TfDataType.DT_INT32),
        _const("model_attr/tmap", np.array(b"O H", dtype=object)),
        _const("descrpt_attr/rcut", np.float64(4.0)),
        _const("descrpt_attr/ntypes", np.int32(ntypes)),
        _const("t_avg", davg),
        _const("t_std", dstd),
        TfNodeDef(
            "env",
            "ProdEnvMatAMix",
            inputs=(
                "t_coord",
                "t_type",
                "t_natoms",
                "t_box",
                "t_mesh",
                "t_avg",
                "t_std",
            ),
            attrs={
                "rcut_r": TfAttrValue("f", 4.0),
                "rcut_r_smth": TfAttrValue("f", 0.5),
                "sel_a": TfAttrValue("list_i", (nsel,)),
                "sel_r": TfAttrValue("list_i", (0,)),
            },
        ),
        # Reshape descrpt (1, nloc, nsel*4) -> (nloc, nsel, 4)
        _const("sh_em", np.array([-1, nsel, 4], dtype=np.int32)),
        TfNodeDef("em", "Reshape", inputs=("env:0", "sh_em")),
    ]

    if compressed:
        # Build a smooth quintic table over [0, 3) with stride0=0.5 (4 rows) and stride1=1.0 (1 row).
        n_rows = 5
        tbl = rng.normal(scale=0.1, size=(n_rows, n_out * 6)).astype(np.float64)
        tbl_info = np.array([0.0, 2.0, 3.0, 0.5, 1.0, -1.0], dtype=np.float64)
        two_emb_tbl = rng.normal(scale=0.2, size=(ntypes, n_out)).astype(np.float64)
        nodes.extend(
            [
                _const("tab_data", tbl),
                _const("tab_info", tbl_info),
                _const("sl_b", np.array([0, 0, 0], dtype=np.int32)),
                _const("sl_s", np.array([-1, nsel, 1], dtype=np.int32)),
                TfNodeDef("em_x3", "Slice", inputs=("em", "sl_b", "sl_s")),
                _const("sh_emx", np.array([-1, nsel], dtype=np.int32)),
                TfNodeDef("em_x", "Reshape", inputs=("em_x3", "sh_emx")),
                _const("two_tbl", two_emb_tbl),
                _const("ax0", np.int32(0)),
                TfNodeDef("two_e", "GatherV2", inputs=("two_tbl", "env:4", "ax0")),
                _const("sh_two", np.array([-1, n_out], dtype=np.int32)),
                TfNodeDef("two_e2", "Reshape", inputs=("two_e", "sh_two")),
                TfNodeDef(
                    "desc_3d",
                    "TabulateFusionSeAtten",
                    inputs=("tab_data", "tab_info", "em_x", "em", "two_e2"),
                    attrs={"last_layer_size": TfAttrValue("i", n_out)},
                ),
            ]
        )
    else:
        # Uncompressed: em -> GeluCustom -> MatMul -> (nloc, 4, n_out)
        w_emb = rng.normal(scale=0.2, size=(4, n_out)).astype(np.float64)
        nodes.extend(
            [
                _const("w_emb", w_emb),
                _const("sh_flat", np.array([-1, 4], dtype=np.int32)),
                TfNodeDef("em_f", "Reshape", inputs=("em", "sh_flat")),
                TfNodeDef("emb_lin", "MatMul", inputs=("em_f", "w_emb")),
                TfNodeDef("emb_g", "GeluCustom", inputs=("emb_lin",)),
                _const("sh_g3", np.array([-1, nsel, n_out], dtype=np.int32)),
                TfNodeDef("g3", "Reshape", inputs=("emb_g", "sh_g3")),
                TfNodeDef(
                    "desc_3d",
                    "BatchMatMulV2",
                    inputs=("em", "g3"),
                    attrs={
                        "adj_x": TfAttrValue("b", True),
                        "adj_y": TfAttrValue("b", False),
                    },
                ),
            ]
        )

    nodes.extend(
        [
            _const("sh_d", np.array([-1, 4 * n_out], dtype=np.int32)),
            TfNodeDef("desc_2d", "Reshape", inputs=("desc_3d", "sh_d")),
            _const("w_fit", w_fit),
            _const("b_fit", b_fit),
            TfNodeDef("fit_mm", "MatMul", inputs=("desc_2d", "w_fit")),
            TfNodeDef("fit_b", "BiasAdd", inputs=("fit_mm", "b_fit")),
            _const("sh_ae", np.array([1, -1], dtype=np.int32)),
            TfNodeDef("ae_dp", "Reshape", inputs=("fit_b", "sh_ae")),
        ]
    )

    if with_zbl:
        # Cubic spline table over [0.5, 2.5) with h=0.5 (4 intervals)
        nspline = 4
        pt_info = np.array([0.5, 0.5, float(nspline), float(ntypes)], dtype=np.float64)
        # [a3, a2, a1, a0] in descending powers (smooth decreasing potential)
        pt_data = np.zeros((ntypes, ntypes, nspline, 4), dtype=np.float64)
        pt_data[..., 2] = -0.2
        pt_data[..., 3] = 1.0
        nodes.extend(
            [
                TfNodeDef(
                    "sw",
                    "SoftMinSwitch",
                    inputs=("t_type", "env:2", "env:3", "t_natoms"),
                    attrs={
                        "sel_a": TfAttrValue("list_i", (nsel,)),
                        "sel_r": TfAttrValue("list_i", (0,)),
                        "alpha": TfAttrValue("f", 0.5),
                        "rmin": TfAttrValue("f", 0.8),
                        "rmax": TfAttrValue("f", 1.8),
                    },
                ),
                _const("pt_info", pt_info),
                _const("pt_data", pt_data.ravel()),
                TfNodeDef(
                    "pt",
                    "PairTab",
                    inputs=(
                        "pt_info",
                        "pt_data",
                        "t_type",
                        "env:2",
                        "env:3",
                        "t_natoms",
                        "sw:0",
                    ),
                    attrs={
                        "sel_a": TfAttrValue("list_i", (nsel,)),
                        "sel_r": TfAttrValue("list_i", (0,)),
                    },
                ),
                _const("one_f", np.float64(1.0)),
                TfNodeDef("inv_sw", "Sub", inputs=("one_f", "sw:0")),
                TfNodeDef("e_dp_s", "Mul", inputs=("inv_sw", "ae_dp")),
                TfNodeDef("e_pt_s", "Mul", inputs=("sw:0", "pt:0")),
                TfNodeDef("o_atom_energy", "AddV2", inputs=("e_dp_s", "e_pt_s")),
            ]
        )
    else:
        nodes.append(TfNodeDef("o_atom_energy", "Identity", inputs=("ae_dp",)))

    nodes.extend(
        [
            _const("sum_ax", np.array([1], dtype=np.int32)),
            TfNodeDef("o_energy", "Sum", inputs=("o_atom_energy", "sum_ax")),
        ]
    )

    pb_path = (
        tmp_path
        / f"model_{'comp' if compressed else 'uncomp'}{'_zbl' if with_zbl else ''}.pb"
    )
    pb_path.write_bytes(encode_graph_def(TfGraphDef(nodes=tuple(nodes))))
    return pb_path, w_fit


@_requires_tf_graphdef
@pytest.mark.parametrize(
    ("compressed", "with_zbl"),
    [
        (False, False),
        (True, False),
        (False, True),
    ],
)
def test_load_and_trace_deepmd_tf_pb_zero_tf_and_ad_forces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    compressed: bool,
    with_zbl: bool,
) -> None:
    """Load frozen .pb via load_and_trace_deepmd with TF/protobuf blocked and check AD forces."""
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    monkeypatch.setitem(sys.modules, "google", None)

    pb_path, _ = _make_minimal_mixed_pb(
        tmp_path, compressed=compressed, with_zbl=with_zbl
    )
    traced, spec = load_and_trace_deepmd(
        pb_path,
        edge_dtype="float64",
        trace_n_atoms=5,
        trace_n_all=7,
    )
    assert spec.type_map == ("O", "H")
    assert spec.rcut == pytest.approx(4.0)
    assert spec.extra_metadata["nlist_mixed_types"] is True

    runner = compile_and_load(
        traced.program,
        backend="cpu",
        weight_feeds=dict(traced.weight_feeds),
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        index_target_symbols=traced.index_target_symbols,
    )

    # Evaluate on a 3-atom system (different from trace N=5, M=7).
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.1, 0.25, -0.15], [-0.35, 1.35, 0.2]], dtype=np.float64
    )
    atype = np.array([0, 1, 1], dtype=np.int64)
    nlist = np.array([[1, 2, 0, 0], [0, 2, 0, 0], [0, 1, 0, 0]], dtype=np.int64)
    mask = np.array(
        [
            [True, True, False, False],
            [True, True, False, False],
            [True, True, False, False],
        ],
        dtype=bool,
    )

    def _run(c: np.ndarray) -> dict[str, typing.Any]:
        feeds = {
            "extended_coord": c,
            "extended_atype": atype,
            "local_atype": atype,
            "nlist": nlist.reshape(-1),
            "nlist_mask": mask.reshape(-1),
            "mapping": np.arange(3, dtype=np.int64),
            "local_idx": np.arange(3, dtype=np.int64),
        }
        return runner.run(
            {k: v for k, v in feeds.items() if k in runner.manifest["dynamic_inputs"]}
        )

    out = _run(coords)
    grad_ad = np.asarray(out["coord_grad"]).reshape(3, 3)

    eps = 1e-6
    grad_fd = np.zeros_like(coords)
    for i in range(3):
        for j in range(3):
            cp = coords.copy()
            cm = coords.copy()
            cp[i, j] += eps
            cm[i, j] -= eps
            ep = float(np.asarray(_run(cp)["energy"]).reshape(-1)[0])
            em = float(np.asarray(_run(cm)["energy"]).reshape(-1)[0])
            grad_fd[i, j] = (ep - em) / (2.0 * eps)

    np.testing.assert_allclose(grad_ad, grad_fd, rtol=1e-6, atol=1e-6)


@_requires_tf_graphdef
def test_per_type_slice_concat_and_v012_legacy_pb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify v0.12 (DescrptNorot + energy_test) & per-type Slice(natoms[2+t])/ConcatV2 rewrite."""
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    monkeypatch.setitem(sys.modules, "google", None)

    ntypes = 2
    sel = (2, 2)
    nsel = sum(sel)
    rng = np.random.default_rng(29)
    w0 = rng.normal(scale=0.3, size=(nsel * 4, 1)).astype(np.float64)
    w1 = rng.normal(scale=0.3, size=(nsel * 4, 1)).astype(np.float64)

    nodes = (
        _ph("t_coord", TfDataType.DT_DOUBLE),
        _ph("t_type", TfDataType.DT_INT32),
        _ph("t_natoms", TfDataType.DT_INT32),
        _ph("t_box", TfDataType.DT_DOUBLE),
        _ph("t_mesh", TfDataType.DT_INT32),
        _const("t_rcut", np.float64(4.0)),
        _const("t_ntypes", np.int32(ntypes)),
        _const("t_avg", np.zeros((ntypes, nsel * 4), dtype=np.float64)),
        _const("t_std", np.ones((ntypes, nsel * 4), dtype=np.float64)),
        TfNodeDef(
            "env",
            "DescrptNorot",
            inputs=(
                "t_coord",
                "t_type",
                "t_natoms",
                "t_box",
                "t_mesh",
                "t_avg",
                "t_std",
            ),
            attrs={
                "rcut_r": TfAttrValue("f", 4.0),
                "rcut_r_smth": TfAttrValue("f", 0.5),
                "sel_a": TfAttrValue("list_i", sel),
                "sel_r": TfAttrValue("list_i", (0, 0)),
            },
        ),
        # Extract natoms[2] and natoms[3] via StridedSlice shrink_axis_mask=1.
        _const("i2", np.array([2], dtype=np.int32)),
        _const("i3", np.array([3], dtype=np.int32)),
        _const("i4", np.array([4], dtype=np.int32)),
        _const("s1", np.array([1], dtype=np.int32)),
        TfNodeDef(
            "n_t0",
            "StridedSlice",
            inputs=("t_natoms", "i2", "i3", "s1"),
            attrs={"shrink_axis_mask": TfAttrValue("i", 1)},
        ),
        TfNodeDef(
            "n_t1",
            "StridedSlice",
            inputs=("t_natoms", "i3", "i4", "s1"),
            attrs={"shrink_axis_mask": TfAttrValue("i", 1)},
        ),
        _const("z0", np.int32(0)),
        _const("neg1", np.int32(-1)),
        TfNodeDef("b0", "Pack", inputs=("z0", "z0", "z0")),
        TfNodeDef("sz0", "Pack", inputs=("neg1", "n_t0", "neg1")),
        TfNodeDef("sl0", "Slice", inputs=("env:0", "b0", "sz0")),
        TfNodeDef("b1", "Pack", inputs=("z0", "n_t0", "z0")),
        TfNodeDef("sz1", "Pack", inputs=("neg1", "n_t1", "neg1")),
        TfNodeDef("sl1", "Slice", inputs=("env:0", "b1", "sz1")),
        _const("sh_flat", np.array([-1, nsel * 4], dtype=np.int32)),
        _const("w0", w0),
        _const("w1", w1),
        TfNodeDef("f0", "Reshape", inputs=("sl0", "sh_flat")),
        TfNodeDef("m0", "MatMul", inputs=("f0", "w0")),
        _const("one_i", np.int32(1)),
        TfNodeDef("sh_o0", "Pack", inputs=("one_i", "n_t0")),
        TfNodeDef("o0", "Reshape", inputs=("m0", "sh_o0")),
        TfNodeDef("f1", "Reshape", inputs=("sl1", "sh_flat")),
        TfNodeDef("m1", "MatMul", inputs=("f1", "w1")),
        TfNodeDef("sh_o1", "Pack", inputs=("one_i", "n_t1")),
        TfNodeDef("o1", "Reshape", inputs=("m1", "sh_o1")),
        _const("ax1", np.int32(1)),
        TfNodeDef("atom_energy_test", "ConcatV2", inputs=("o0", "o1", "ax1")),
        TfNodeDef("energy_test", "Sum", inputs=("atom_energy_test", "ax1")),
    )
    pb = tmp_path / "v012_per_type.pb"
    pb.write_bytes(encode_graph_def(TfGraphDef(nodes=nodes)))

    traced, spec = load_and_trace_deepmd(
        pb,
        species=["O", "H"],
        edge_dtype="float64",
        trace_n_atoms=5,
        trace_n_all=7,
    )
    assert spec.type_map == ("O", "H")
    assert spec.extra_metadata["nlist_mixed_types"] is False
    assert spec.extra_metadata["nlist_sel"] == [2, 2]

    runner = compile_and_load(
        traced.program,
        backend="cpu",
        weight_feeds=dict(traced.weight_feeds),
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        index_target_symbols=traced.index_target_symbols,
    )
    # Deliberately UNSORTED atom types [1, 0, 1] to verify order-independent selection!
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.2, 0.2, -0.1], [-0.4, 1.3, 0.3]], dtype=np.float64
    )
    atype = np.array([1, 0, 1], dtype=np.int64)
    # Bucketed nlist: first 2 slots for type-0 neighbors (atom 1), next 2 for type-1 (atoms 0, 2)
    nlist = np.array([[1, 0, 2, 0], [0, 0, 0, 2], [1, 0, 0, 0]], dtype=np.int64)
    mask = np.array(
        [
            [True, False, True, False],
            [False, False, True, True],
            [True, False, True, False],
        ],
        dtype=bool,
    )
    feeds = {
        "extended_coord": coords,
        "extended_atype": atype,
        "local_atype": atype,
        "nlist": nlist.reshape(-1),
        "nlist_mask": mask.reshape(-1),
        "mapping": np.arange(3, dtype=np.int64),
        "local_idx": np.arange(3, dtype=np.int64),
    }
    out = runner.run(
        {k: v for k, v in feeds.items() if k in runner.manifest["dynamic_inputs"]}
    )
    ae = np.asarray(out["atom_energy"]).reshape(-1)
    assert np.all(np.isfinite(ae))
    assert float(np.asarray(out["energy"]).reshape(-1)[0]) == pytest.approx(
        float(ae.sum())
    )


@_requires_tf_graphdef
def test_radial_tabulate_se_r_and_se_t_pb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ProdEnvMatR + TabulateFusionSeR and TabulateFusionSeT lower cleanly."""
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    monkeypatch.setitem(sys.modules, "google", None)

    rng = np.random.default_rng(31)
    n_out = 4
    nsel = 3
    tbl = rng.normal(scale=0.1, size=(5, n_out * 6)).astype(np.float64)
    tbl_info = np.array([0.0, 2.0, 3.0, 0.5, 1.0, -1.0], dtype=np.float64)
    nodes = (
        _ph("t_coord", TfDataType.DT_DOUBLE),
        _ph("t_type", TfDataType.DT_INT32),
        _ph("t_natoms", TfDataType.DT_INT32),
        _ph("t_box", TfDataType.DT_DOUBLE),
        _ph("t_mesh", TfDataType.DT_INT32),
        _const("model_attr/tmap", np.array(b"Ar", dtype=object)),
        _const("t_avg", np.zeros((1, nsel), dtype=np.float64)),
        _const("t_std", np.ones((1, nsel), dtype=np.float64)),
        TfNodeDef(
            "env",
            "DescrptSeR",
            inputs=(
                "t_coord",
                "t_type",
                "t_natoms",
                "t_box",
                "t_mesh",
                "t_avg",
                "t_std",
            ),
            attrs={
                "rcut": TfAttrValue("f", 4.0),
                "rcut_smth": TfAttrValue("f", 0.5),
                "sel": TfAttrValue("list_i", (nsel,)),
            },
        ),
        _const("sh_em", np.array([-1, nsel], dtype=np.int32)),
        TfNodeDef("em", "Reshape", inputs=("env:0", "sh_em")),
        _const("tab", tbl),
        _const("tinfo", tbl_info),
        TfNodeDef(
            "feat",
            "TabulateFusionSeR",
            inputs=("tab", "tinfo", "em"),
            attrs={"last_layer_size": TfAttrValue("i", n_out)},
        ),
        _const("red_ax", np.array([1, 2], dtype=np.int32)),
        TfNodeDef("ae_1d", "Sum", inputs=("feat", "red_ax")),
        _const("sh_ae", np.array([1, -1], dtype=np.int32)),
        TfNodeDef("o_atom_energy", "Reshape", inputs=("ae_1d", "sh_ae")),
        _const("ax1", np.array([1], dtype=np.int32)),
        TfNodeDef("o_energy", "Sum", inputs=("o_atom_energy", "ax1")),
    )
    pb = tmp_path / "se_r_comp.pb"
    pb.write_bytes(encode_graph_def(TfGraphDef(nodes=nodes)))
    traced, spec = load_and_trace_deepmd(
        pb, edge_dtype="float64", trace_n_atoms=5, trace_n_all=7
    )
    assert spec.architecture == "deepmd-tf-se_e2_r-compressed"
    assert spec.extra_metadata["nlist_sel"] == [3]
    assert traced.program is not None


@_requires_tf_graphdef
def test_unknown_custom_op_pb_preflight_lists_missing_op(tmp_path: Path) -> None:
    """Unsupported custom ops inside a mixed-type .pb are reported upfront."""
    graph = TfGraphDef(
        nodes=(
            _ph("t_coord", TfDataType.DT_DOUBLE),
            _const("model_attr/tmap", np.array(b"O H", dtype=object)),
            TfNodeDef(
                "env",
                "ProdEnvMatAMix",
                inputs=("t_coord",),
                attrs={
                    "rcut_r": TfAttrValue("f", 4.0),
                    "sel_a": TfAttrValue("list_i", (4,)),
                },
            ),
            TfNodeDef("weird", "ExoticCustomOp", inputs=("env:0",)),
            TfNodeDef("o_atom_energy", "Identity", inputs=("weird",)),
            TfNodeDef("o_energy", "Identity", inputs=("o_atom_energy",)),
        )
    )
    pb = tmp_path / "exotic.pb"
    pb.write_bytes(encode_graph_def(graph))
    with pytest.raises(ValueError, match="ExoticCustomOp"):
        load_and_trace_deepmd(pb)


@_requires_tf_graphdef
def test_se_atten_padded_type_embed_and_davg_numerical_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ProdEnvMatAMix masks padded neighbor types to `ntypes` in one-side & two-side Gather."""
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    monkeypatch.setitem(sys.modules, "google", None)

    ntypes = 2
    nsel = 4
    rc, rs = 4.0, 0.5
    rng = np.random.default_rng(101)
    # Deliberately non-zero davg and distinct row `ntypes` padding embeddings!
    t_avg = rng.normal(loc=0.4, scale=0.2, size=(ntypes, nsel * 4)).astype(np.float64)
    t_std = rng.uniform(0.8, 1.5, size=(ntypes, nsel * 4)).astype(np.float64)
    one_side_tbl = np.array(
        [[1.0, -0.5], [0.25, 0.75], [-3.0, 2.5]], dtype=np.float64
    )  # (ntypes + 1, 2); row 2 is padding!
    two_side_tbl = rng.normal(scale=0.7, size=((ntypes + 1) ** 2, 2)).astype(np.float64)
    w_out = rng.normal(scale=0.5, size=(2, 1)).astype(np.float64)

    nodes = (
        _ph("t_coord", TfDataType.DT_DOUBLE),
        _ph("t_type", TfDataType.DT_INT32),
        _ph("t_natoms", TfDataType.DT_INT32),
        _ph("t_box", TfDataType.DT_DOUBLE),
        _ph("t_mesh", TfDataType.DT_INT32),
        _const("model_attr/tmap", np.array(b"O H", dtype=object)),
        _const("t_avg", t_avg),
        _const("t_std", t_std),
        TfNodeDef(
            "env",
            "ProdEnvMatAMix",
            inputs=(
                "t_coord",
                "t_type",
                "t_natoms",
                "t_box",
                "t_mesh",
                "t_avg",
                "t_std",
            ),
            attrs={
                "rcut_r": TfAttrValue("f", rc),
                "rcut_r_smth": TfAttrValue("f", rs),
                "sel_a": TfAttrValue("list_i", (nsel,)),
                "sel_r": TfAttrValue("list_i", (0,)),
            },
        ),
        _const("sh_em", np.array([-1, nsel, 4], dtype=np.int32)),
        TfNodeDef("em", "Reshape", inputs=("env:0", "sh_em")),
        _const("s0_b", np.array([0, 0, 0], dtype=np.int32)),
        _const("s0_sz", np.array([-1, nsel, 1], dtype=np.int32)),
        TfNodeDef("s0", "Slice", inputs=("em", "s0_b", "s0_sz")),
        # One-side Gather on nei_type (env:4) into (ntypes + 1, 2).
        _const("sh_nt_flat", np.array([-1], dtype=np.int32)),
        TfNodeDef("nt_flat", "Reshape", inputs=("env:4", "sh_nt_flat")),
        _const("one_tbl", one_side_tbl),
        TfNodeDef("g1_flat", "Gather", inputs=("one_tbl", "nt_flat")),
        _const("sh_g", np.array([-1, nsel, 2], dtype=np.int32)),
        TfNodeDef("g1", "Reshape", inputs=("g1_flat", "sh_g")),
        # Two-side Gather on atype_i * (ntypes + 1) + nei_type into ((ntypes + 1)^2, 2).
        _const("i0", np.array([0], dtype=np.int32)),
        _const("i1", np.array([1], dtype=np.int32)),
        _const("st1", np.array([1], dtype=np.int32)),
        TfNodeDef(
            "nloc",
            "StridedSlice",
            inputs=("t_natoms", "i0", "i1", "st1"),
            attrs={"shrink_axis_mask": TfAttrValue("i", 1)},
        ),
        _const("z0", np.array([0], dtype=np.int32)),
        TfNodeDef("nloc_1d", "Pack", inputs=("nloc",)),
        TfNodeDef("loc_t", "Slice", inputs=("t_type", "z0", "nloc_1d")),
        _const("sh_col", np.array([-1, 1], dtype=np.int32)),
        TfNodeDef("loc_col", "Reshape", inputs=("loc_t", "sh_col")),
        _const("rep_nb", np.array([1, nsel], dtype=np.int32)),
        TfNodeDef("loc_tile", "Tile", inputs=("loc_col", "rep_nb")),
        _const("stride_c", np.int32(ntypes + 1)),
        TfNodeDef("loc_scaled", "Mul", inputs=("loc_tile", "stride_c")),
        _const("sh_nb", np.array([-1, nsel], dtype=np.int32)),
        TfNodeDef("nt_2d", "Reshape", inputs=("env:4", "sh_nb")),
        TfNodeDef("pair_idx_2d", "AddV2", inputs=("loc_scaled", "nt_2d")),
        TfNodeDef("pair_idx_flat", "Reshape", inputs=("pair_idx_2d", "sh_nt_flat")),
        _const("two_tbl", two_side_tbl),
        TfNodeDef("g2_flat", "Gather", inputs=("two_tbl", "pair_idx_flat")),
        TfNodeDef("g2", "Reshape", inputs=("g2_flat", "sh_g")),
        # Combine s0 * (g1 + g2), sum over neighbors, project to scalar atom energy.
        TfNodeDef("g_sum", "AddV2", inputs=("g1", "g2")),
        TfNodeDef("feat", "Mul", inputs=("s0", "g_sum")),
        _const("ax1", np.array([1], dtype=np.int32)),
        TfNodeDef("feat_red", "Sum", inputs=("feat", "ax1")),
        _const("w_out", w_out),
        TfNodeDef("ae_col", "MatMul", inputs=("feat_red", "w_out")),
        _const("sh_ae", np.array([1, -1], dtype=np.int32)),
        TfNodeDef("o_atom_energy", "Reshape", inputs=("ae_col", "sh_ae")),
        TfNodeDef("o_energy", "Sum", inputs=("o_atom_energy", "ax1")),
    )
    pb = tmp_path / "se_atten_pad.pb"
    pb.write_bytes(encode_graph_def(TfGraphDef(nodes=nodes)))

    traced, _ = load_and_trace_deepmd(
        pb, edge_dtype="float64", trace_n_atoms=5, trace_n_all=7
    )
    runner = compile_and_load(
        traced.program,
        backend="cpu",
        weight_feeds=dict(traced.weight_feeds),
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        index_target_symbols=traced.index_target_symbols,
    )

    coords = np.array(
        [[0.0, 0.0, 0.0], [1.1, 0.25, -0.15], [-0.35, 1.35, 0.2]], dtype=np.float64
    )
    atype = np.array([0, 1, 1], dtype=np.int64)
    nlist = np.array([[1, 2, 0, 0], [0, 2, 0, 0], [0, 1, 0, 0]], dtype=np.int64)
    mask = np.array(
        [
            [True, True, False, False],
            [True, False, False, False],
            [True, True, False, False],
        ],
        dtype=bool,
    )
    feeds = {
        "extended_coord": coords,
        "extended_atype": atype,
        "local_atype": atype,
        "nlist": nlist.reshape(-1),
        "nlist_mask": mask.reshape(-1),
        "mapping": np.arange(3, dtype=np.int64),
        "local_idx": np.arange(3, dtype=np.int64),
    }
    out = runner.run(
        {k: v for k, v in feeds.items() if k in runner.manifest["dynamic_inputs"]}
    )

    # Exact NumPy reference matching upstream ProdEnvMatAMix (masked nei_type == ntypes).
    avg_ref = t_avg.reshape(ntypes, nsel, 4)
    std_ref = t_std.reshape(ntypes, nsel, 4)
    ae_ref = np.zeros(3, dtype=np.float64)
    for i in range(3):
        ti = int(atype[i])
        acc = np.zeros(2, dtype=np.float64)
        for k in range(nsel):
            if mask[i, k]:
                j = int(nlist[i, k])
                dr = coords[j] - coords[i]
                r = float(np.linalg.norm(dr))
                u = np.clip((r - rs) / (rc - rs), 0.0, 1.0)
                sw = u**3 * (-6.0 * u**2 + 15.0 * u - 10.0) + 1.0
                s0_val = (sw / r - avg_ref[ti, k, 0]) / std_ref[ti, k, 0]
                tj = int(atype[j])
            else:
                s0_val = (0.0 - avg_ref[ti, k, 0]) / std_ref[ti, k, 0]
                tj = ntypes
            acc += s0_val * (one_side_tbl[tj] + two_side_tbl[ti * (ntypes + 1) + tj])
        ae_ref[i] = float(acc @ w_out[:, 0])

    np.testing.assert_allclose(
        np.asarray(out["atom_energy"]).reshape(3), ae_ref, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        float(np.asarray(out["energy"]).reshape(-1)[0]),
        float(ae_ref.sum()),
        rtol=1e-12,
        atol=1e-12,
    )


@_requires_tf_graphdef
def test_v012_2d_mul_slicing_and_non_atom_axis_slice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify v0.12 flattened 2D Mul(natoms[2+t], ndescrpt) slicing and non-axis-1 Slice preservation."""
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    monkeypatch.setitem(sys.modules, "google", None)

    ntypes = 2
    sel = (2, 2)
    nsel = sum(sel)
    ndescrpt = nsel * 4
    rng = np.random.default_rng(103)
    w0 = rng.normal(scale=0.3, size=(2, 1)).astype(np.float64)
    w1 = rng.normal(scale=0.3, size=(2, 1)).astype(np.float64)

    nodes = (
        _ph("t_coord", TfDataType.DT_DOUBLE),
        _ph("t_type", TfDataType.DT_INT32),
        _ph("t_natoms", TfDataType.DT_INT32),
        _ph("t_box", TfDataType.DT_DOUBLE),
        _ph("t_mesh", TfDataType.DT_INT32),
        _const("t_rcut", np.float64(4.0)),
        _const("t_ntypes", np.int32(ntypes)),
        _const("t_avg", np.zeros((ntypes, ndescrpt), dtype=np.float64)),
        _const("t_std", np.ones((ntypes, ndescrpt), dtype=np.float64)),
        TfNodeDef(
            "env",
            "DescrptNorot",
            inputs=(
                "t_coord",
                "t_type",
                "t_natoms",
                "t_box",
                "t_mesh",
                "t_avg",
                "t_std",
            ),
            attrs={
                "rcut_r": TfAttrValue("f", 4.0),
                "rcut_r_smth": TfAttrValue("f", 0.5),
                "sel_a": TfAttrValue("list_i", sel),
                "sel_r": TfAttrValue("list_i", (0, 0)),
            },
        ),
        # Flatten env:0 to v0.12 2D layout (1, N * ndescrpt).
        _const("sh_2d", np.array([1, -1], dtype=np.int32)),
        TfNodeDef("env_2d", "Reshape", inputs=("env:0", "sh_2d")),
        _const("i2", np.array([2], dtype=np.int32)),
        _const("i3", np.array([3], dtype=np.int32)),
        _const("i4", np.array([4], dtype=np.int32)),
        _const("s1", np.array([1], dtype=np.int32)),
        TfNodeDef(
            "n_t0",
            "StridedSlice",
            inputs=("t_natoms", "i2", "i3", "s1"),
            attrs={"shrink_axis_mask": TfAttrValue("i", 1)},
        ),
        TfNodeDef(
            "n_t1",
            "StridedSlice",
            inputs=("t_natoms", "i3", "i4", "s1"),
            attrs={"shrink_axis_mask": TfAttrValue("i", 1)},
        ),
        _const("nd_c", np.int32(ndescrpt)),
        TfNodeDef("n_t0_d", "Mul", inputs=("n_t0", "nd_c")),
        TfNodeDef("n_t1_d", "Mul", inputs=("n_t1", "nd_c")),
        _const("z0", np.int32(0)),
        _const("neg1", np.int32(-1)),
        # 2D flattened per-type Slice: (1, N * ndescrpt) -> (1, natoms[2+t] * ndescrpt).
        TfNodeDef("b2d_0", "Pack", inputs=("z0", "z0")),
        TfNodeDef("sz2d_0", "Pack", inputs=("neg1", "n_t0_d")),
        TfNodeDef("sl2d_0", "Slice", inputs=("env_2d", "b2d_0", "sz2d_0")),
        TfNodeDef("b2d_1", "Pack", inputs=("z0", "n_t0_d")),
        TfNodeDef("sz2d_1", "Pack", inputs=("neg1", "n_t1_d")),
        TfNodeDef("sl2d_1", "Slice", inputs=("env_2d", "b2d_1", "sz2d_1")),
        # Also exercise non-axis-1 Slice preservation: slice channels [1:3] on axis 2!
        _const("one_i", np.int32(1)),
        _const("two_i", np.int32(2)),
        TfNodeDef("sh_3d_0", "Pack", inputs=("one_i", "n_t0", "nd_c")),
        TfNodeDef("sh_3d_1", "Pack", inputs=("one_i", "n_t1", "nd_c")),
        TfNodeDef("r3d_0", "Reshape", inputs=("sl2d_0", "sh_3d_0")),
        TfNodeDef("r3d_1", "Reshape", inputs=("sl2d_1", "sh_3d_1")),
        TfNodeDef("b3_0", "Pack", inputs=("z0", "z0", "one_i")),
        TfNodeDef("sz3_0", "Pack", inputs=("neg1", "n_t0", "two_i")),
        TfNodeDef("sub0", "Slice", inputs=("r3d_0", "b3_0", "sz3_0")),
        TfNodeDef("b3_1", "Pack", inputs=("z0", "z0", "one_i")),
        TfNodeDef("sz3_1", "Pack", inputs=("neg1", "n_t1", "two_i")),
        TfNodeDef("sub1", "Slice", inputs=("r3d_1", "b3_1", "sz3_1")),
        _const("sh_f2", np.array([-1, 2], dtype=np.int32)),
        _const("w0", w0),
        _const("w1", w1),
        TfNodeDef("f0", "Reshape", inputs=("sub0", "sh_f2")),
        TfNodeDef("m0", "MatMul", inputs=("f0", "w0")),
        TfNodeDef("sh_o0", "Pack", inputs=("one_i", "n_t0")),
        TfNodeDef("o0", "Reshape", inputs=("m0", "sh_o0")),
        TfNodeDef("f1", "Reshape", inputs=("sub1", "sh_f2")),
        TfNodeDef("m1", "MatMul", inputs=("f1", "w1")),
        TfNodeDef("sh_o1", "Pack", inputs=("one_i", "n_t1")),
        TfNodeDef("o1", "Reshape", inputs=("m1", "sh_o1")),
        _const("ax1", np.int32(1)),
        TfNodeDef("atom_energy_test", "ConcatV2", inputs=("o0", "o1", "ax1")),
        TfNodeDef("energy_test", "Sum", inputs=("atom_energy_test", "ax1")),
    )
    pb = tmp_path / "v012_2d.pb"
    pb.write_bytes(encode_graph_def(TfGraphDef(nodes=nodes)))

    traced, _ = load_and_trace_deepmd(
        pb, species=["O", "H"], edge_dtype="float64", trace_n_atoms=5, trace_n_all=7
    )
    runner = compile_and_load(
        traced.program,
        backend="cpu",
        weight_feeds=dict(traced.weight_feeds),
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        index_target_symbols=traced.index_target_symbols,
    )
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.2, 0.2, -0.1], [-0.4, 1.3, 0.3]], dtype=np.float64
    )
    atype = np.array([1, 0, 1], dtype=np.int64)
    nlist = np.array([[1, 0, 2, 0], [0, 0, 0, 2], [1, 0, 0, 0]], dtype=np.int64)
    mask = np.array(
        [
            [True, False, True, False],
            [False, False, True, True],
            [True, False, True, False],
        ],
        dtype=bool,
    )
    feeds = {
        "extended_coord": coords,
        "extended_atype": atype,
        "local_atype": atype,
        "nlist": nlist.reshape(-1),
        "nlist_mask": mask.reshape(-1),
        "mapping": np.arange(3, dtype=np.int64),
        "local_idx": np.arange(3, dtype=np.int64),
    }
    out = runner.run(
        {k: v for k, v in feeds.items() if k in runner.manifest["dynamic_inputs"]}
    )

    # Exact reference: channels [1:3] of env_mat = (dx/r^2, dy/r^2) for neighbor slot 0.
    ae_ref = np.zeros(3, dtype=np.float64)
    for i in range(3):
        if mask[i, 0]:
            dr = coords[nlist[i, 0]] - coords[i]
            r = float(np.linalg.norm(dr))
            u = np.clip((r - 0.5) / 3.5, 0.0, 1.0)
            sw = u**3 * (-6.0 * u**2 + 15.0 * u - 10.0) + 1.0
            ch12 = dr[:2] * (sw / (r * r))
        else:
            ch12 = np.zeros(2, dtype=np.float64)
        w = w0 if atype[i] == 0 else w1
        ae_ref[i] = float(ch12 @ w[:, 0])

    np.testing.assert_allclose(
        np.asarray(out["atom_energy"]).reshape(3), ae_ref, rtol=1e-12, atol=1e-12
    )


@_requires_tf_graphdef
def test_fparam_dynamic_n_embed_atom_type_and_aparam_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify numb_fparam > 1 dynamic-N Tile, embed_atom_type rewrite, and aparam/unknown-ph rejection."""
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    monkeypatch.setitem(sys.modules, "google", None)

    ntypes = 2
    nsel = 2
    fdim = 3
    type_tbl = np.array([[0.2, -0.1, 0.5], [-0.4, 0.8, 0.3]], dtype=np.float64)
    nodes = (
        _ph("t_coord", TfDataType.DT_DOUBLE),
        _ph("t_type", TfDataType.DT_INT32),
        _ph("t_natoms", TfDataType.DT_INT32),
        _ph("t_box", TfDataType.DT_DOUBLE),
        _ph("t_mesh", TfDataType.DT_INT32),
        _ph("t_fparam", TfDataType.DT_DOUBLE),
        _const("model_attr/tmap", np.array(b"O H", dtype=object)),
        _const("t_avg", np.zeros((ntypes, nsel), dtype=np.float64)),
        _const("t_std", np.ones((ntypes, nsel), dtype=np.float64)),
        TfNodeDef(
            "env",
            "DescrptSeR",
            inputs=(
                "t_coord",
                "t_type",
                "t_natoms",
                "t_box",
                "t_mesh",
                "t_avg",
                "t_std",
            ),
            attrs={
                "rcut": TfAttrValue("f", 4.0),
                "rcut_smth": TfAttrValue("f", 0.0),  # Tests rcut_smth == 0.0!
                "sel": TfAttrValue("list_i", (1, 1)),
            },
        ),
        _const("i0", np.array([0], dtype=np.int32)),
        _const("i1", np.array([1], dtype=np.int32)),
        _const("i2", np.array([2], dtype=np.int32)),
        _const("i3", np.array([3], dtype=np.int32)),
        _const("i4", np.array([4], dtype=np.int32)),
        _const("st1", np.array([1], dtype=np.int32)),
        TfNodeDef(
            "nloc",
            "StridedSlice",
            inputs=("t_natoms", "i0", "i1", "st1"),
            attrs={"shrink_axis_mask": TfAttrValue("i", 1)},
        ),
        TfNodeDef(
            "n_t0",
            "StridedSlice",
            inputs=("t_natoms", "i2", "i3", "st1"),
            attrs={"shrink_axis_mask": TfAttrValue("i", 1)},
        ),
        TfNodeDef(
            "n_t1",
            "StridedSlice",
            inputs=("t_natoms", "i3", "i4", "st1"),
            attrs={"shrink_axis_mask": TfAttrValue("i", 1)},
        ),
        # fparam Tile((1, 3), [1, nloc]) -> Reshape(-1, 3)
        _const("one_i", np.int32(1)),
        TfNodeDef("rep_fp", "Pack", inputs=("one_i", "nloc")),
        TfNodeDef("fp_tiled", "Tile", inputs=("t_fparam", "rep_fp")),
        _const("sh_fp", np.array([-1, fdim], dtype=np.int32)),
        TfNodeDef("fp_mat", "Reshape", inputs=("fp_tiled", "sh_fp")),
        # embed_atom_type: ConcatV2([Tile([0], [n_t0]), Tile([1], [n_t1])], axis=0) -> Gather
        _const("c0", np.array([0], dtype=np.int32)),
        _const("c1", np.array([1], dtype=np.int32)),
        TfNodeDef("p_t0", "Pack", inputs=("n_t0",)),
        TfNodeDef("p_t1", "Pack", inputs=("n_t1",)),
        TfNodeDef("t0_vec", "Tile", inputs=("c0", "p_t0")),
        TfNodeDef("t1_vec", "Tile", inputs=("c1", "p_t1")),
        _const("ax0", np.int32(0)),
        TfNodeDef("atype_rec", "ConcatV2", inputs=("t0_vec", "t1_vec", "ax0")),
        _const("type_tbl", type_tbl),
        TfNodeDef("te", "Gather", inputs=("type_tbl", "atype_rec")),
        # Dot(fp_mat, te) + sum(env:0) -> atom_energy
        TfNodeDef("fp_te", "Mul", inputs=("fp_mat", "te")),
        _const("ax1", np.array([1], dtype=np.int32)),
        TfNodeDef("fp_dot", "Sum", inputs=("fp_te", "ax1")),
        _const("sh_env", np.array([-1, nsel], dtype=np.int32)),
        TfNodeDef("env_2d", "Reshape", inputs=("env:0", "sh_env")),
        TfNodeDef("env_sum", "Sum", inputs=("env_2d", "ax1")),
        TfNodeDef("ae_1d", "AddV2", inputs=("fp_dot", "env_sum")),
        _const("sh_ae", np.array([1, -1], dtype=np.int32)),
        TfNodeDef("o_atom_energy", "Reshape", inputs=("ae_1d", "sh_ae")),
        TfNodeDef("o_energy", "Sum", inputs=("o_atom_energy", "ax1")),
    )
    pb = tmp_path / "fparam_embed.pb"
    pb.write_bytes(encode_graph_def(TfGraphDef(nodes=nodes)))

    fparam_vals = np.array([1.5, -2.0, 0.75], dtype=np.float64)
    traced, _ = load_and_trace_deepmd(
        pb, edge_dtype="float64", fparam=fparam_vals, trace_n_atoms=5, trace_n_all=7
    )
    runner = compile_and_load(
        traced.program,
        backend="cpu",
        weight_feeds=dict(traced.weight_feeds),
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        index_target_symbols=traced.index_target_symbols,
    )

    # Evaluate at N = 3 (different from trace_n_atoms = 5) with unsorted atypes [1, 0, 1].
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float64
    )
    atype = np.array([1, 0, 1], dtype=np.int64)
    nlist = np.array([[1, 2], [0, 2], [1, 0]], dtype=np.int64)
    mask = np.array([[True, True], [False, True], [True, False]], dtype=bool)
    feeds = {
        "extended_coord": coords,
        "extended_atype": atype,
        "local_atype": atype,
        "nlist": nlist.reshape(-1),
        "nlist_mask": mask.reshape(-1),
        "mapping": np.arange(3, dtype=np.int64),
        "local_idx": np.arange(3, dtype=np.int64),
    }
    out = runner.run(
        {k: v for k, v in feeds.items() if k in runner.manifest["dynamic_inputs"]}
    )

    # Exact reference with rcut_smth == 0.0 (NOT 0.5!).
    ae_ref = np.zeros(3, dtype=np.float64)
    for i in range(3):
        val = float(fparam_vals @ type_tbl[atype[i]])
        for k in range(nsel):
            if mask[i, k]:
                r = float(np.linalg.norm(coords[nlist[i, k]] - coords[i]))
                u = np.clip((r - 0.0) / 4.0, 0.0, 1.0)
                sw = u**3 * (-6.0 * u**2 + 15.0 * u - 10.0) + 1.0
                val += sw / r
        ae_ref[i] = val
    np.testing.assert_allclose(
        np.asarray(out["atom_energy"]).reshape(3), ae_ref, rtol=1e-12, atol=1e-12
    )

    # Verify t_aparam and unknown placeholder t_efield raise actionable ValueErrors.
    ap_pb = tmp_path / "aparam.pb"
    ap_graph = TfGraphDef(
        nodes=(
            _ph("t_coord", TfDataType.DT_DOUBLE),
            _ph("t_aparam", TfDataType.DT_DOUBLE),
            _const("model_attr/tmap", np.array(b"O", dtype=object)),
            TfNodeDef(
                "env",
                "ProdEnvMatAMix",
                inputs=("t_coord",),
                attrs={
                    "rcut_r": TfAttrValue("f", 4.0),
                    "sel_a": TfAttrValue("list_i", (2,)),
                },
            ),
            TfNodeDef("o_atom_energy", "AddV2", inputs=("env:0", "t_aparam")),
            TfNodeDef("o_energy", "Identity", inputs=("o_atom_energy",)),
        )
    )
    ap_pb.write_bytes(encode_graph_def(ap_graph))
    with pytest.raises(ValueError, match="t_aparam"):
        load_and_trace_deepmd(ap_pb, aparam=np.zeros((3, 2)))

    ef_pb = tmp_path / "efield.pb"
    ef_graph = TfGraphDef(
        nodes=(
            _ph("t_coord", TfDataType.DT_DOUBLE),
            _ph("t_efield", TfDataType.DT_DOUBLE),
            _const("model_attr/tmap", np.array(b"O", dtype=object)),
            TfNodeDef(
                "env",
                "ProdEnvMatAMix",
                inputs=("t_coord",),
                attrs={
                    "rcut_r": TfAttrValue("f", 4.0),
                    "sel_a": TfAttrValue("list_i", (2,)),
                },
            ),
            TfNodeDef("o_atom_energy", "AddV2", inputs=("env:0", "t_efield")),
            TfNodeDef("o_energy", "Identity", inputs=("o_atom_energy",)),
        )
    )
    ef_pb.write_bytes(encode_graph_def(ef_graph))
    with pytest.raises(ValueError, match="t_efield"):
        load_and_trace_deepmd(ef_pb)


@_requires_tf_graphdef
def test_tabulate_fusion_se_t_and_soft_min_fp32_stability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify TabulateFusionSeT three-region quintic spline (with float-boundary rounding) and FP32 SoftMinSwitch."""
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    monkeypatch.setitem(sys.modules, "google", None)

    # 1. TabulateFusionSeT with binary-float boundary (1.14 - 0.0) / 0.01 = 113.99999999999999.
    n_out = 2
    nsel = 2
    stride0 = 0.01
    stride1 = 0.1
    lower, upper, max_val = -1.14, 1.14, 2.14
    n_neg = round((lower - (-max_val)) / stride1)  # 10
    n_mid = round((upper - lower) / stride0)  # 228
    n_pos = round((max_val - upper) / stride1)  # 10
    n_rows = n_neg + n_mid + n_pos

    # Represent exact polynomial p(x) = [0.25 + 0.5*x + 0.1*x^2, -0.1 + 0.3*x - 0.05*x^3]
    # as piecewise quintic Taylor coefficients on every interval.
    tbl = np.zeros((n_rows, n_out, 6), dtype=np.float64)
    for row in range(n_rows):
        if row < n_neg:
            x0 = -max_val + row * stride1
        elif row < n_neg + n_mid:
            x0 = lower + (row - n_neg) * stride0
        else:
            x0 = upper + (row - n_neg - n_mid) * stride1
        # ch 0: 0.25 + 0.5*(x0 + dx) + 0.1*(x0 + dx)^2
        tbl[row, 0, 0] = 0.25 + 0.5 * x0 + 0.1 * x0 * x0
        tbl[row, 0, 1] = 0.5 + 0.2 * x0
        tbl[row, 0, 2] = 0.1
        # ch 1: -0.1 + 0.3*(x0 + dx) - 0.05*(x0 + dx)^3
        tbl[row, 1, 0] = -0.1 + 0.3 * x0 - 0.05 * x0**3
        tbl[row, 1, 1] = 0.3 - 0.15 * x0**2
        tbl[row, 1, 2] = -0.15 * x0
        tbl[row, 1, 3] = -0.05
    tbl_flat = tbl.reshape(n_rows, n_out * 6)
    tbl_info = np.array(
        [lower, upper, max_val, stride0, stride1, -1.0], dtype=np.float64
    )

    nodes = (
        _ph("t_coord", TfDataType.DT_DOUBLE),
        _ph("t_type", TfDataType.DT_INT32),
        _ph("t_natoms", TfDataType.DT_INT32),
        _ph("t_box", TfDataType.DT_DOUBLE),
        _ph("t_mesh", TfDataType.DT_INT32),
        _const("model_attr/tmap", np.array(b"Ar", dtype=object)),
        _const("t_avg", np.zeros((1, nsel * 4), dtype=np.float64)),
        _const("t_std", np.ones((1, nsel * 4), dtype=np.float64)),
        TfNodeDef(
            "env",
            "ProdEnvMatA",
            inputs=(
                "t_coord",
                "t_type",
                "t_natoms",
                "t_box",
                "t_mesh",
                "t_avg",
                "t_std",
            ),
            attrs={
                "rcut_r": TfAttrValue("f", 4.0),
                "rcut_r_smth": TfAttrValue("f", 0.5),
                "sel_a": TfAttrValue("list_i", (nsel,)),
                "sel_r": TfAttrValue("list_i", (0,)),
            },
        ),
        _const("sh_em", np.array([-1, nsel, 4], dtype=np.int32)),
        TfNodeDef("em4", "Reshape", inputs=("env:0", "sh_em")),
        _const("b_xyz", np.array([0, 0, 1], dtype=np.int32)),
        _const("sz_xyz", np.array([-1, nsel, 3], dtype=np.int32)),
        TfNodeDef("xyz", "Slice", inputs=("em4", "b_xyz", "sz_xyz")),
        # Pairwise dot products: (nloc, nsel, nsel) in [-1, 1]
        TfNodeDef(
            "dots",
            "BatchMatMulV2",
            inputs=("xyz", "xyz"),
            attrs={"adj_y": TfAttrValue("b", True)},
        ),
        _const("sh_pair", np.array([-1, nsel * nsel], dtype=np.int32)),
        TfNodeDef("dots_2d", "Reshape", inputs=("dots", "sh_pair")),
        _const("tab", tbl_flat),
        _const("tinfo", tbl_info),
        TfNodeDef(
            "se_t_out",
            "TabulateFusionSeT",
            inputs=("tab", "tinfo", "dots_2d", "dots"),
            attrs={"last_layer_size": TfAttrValue("i", n_out)},
        ),
        _const("ax1", np.array([1], dtype=np.int32)),
        TfNodeDef("ae_1d", "Sum", inputs=("se_t_out", "ax1")),
        _const("sh_ae", np.array([1, -1], dtype=np.int32)),
        TfNodeDef("o_atom_energy", "Reshape", inputs=("ae_1d", "sh_ae")),
        TfNodeDef("o_energy", "Sum", inputs=("o_atom_energy", "ax1")),
    )
    pb = tmp_path / "se_t_comp.pb"
    pb.write_bytes(encode_graph_def(TfGraphDef(nodes=nodes)))
    traced, spec = load_and_trace_deepmd(
        pb, edge_dtype="float64", trace_n_atoms=5, trace_n_all=7
    )
    assert spec.architecture == "deepmd-tf-se_e3-compressed"
    runner = compile_and_load(
        traced.program,
        backend="cpu",
        weight_feeds=dict(traced.weight_feeds),
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        index_target_symbols=traced.index_target_symbols,
    )
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.05, 0.1, 0.0], [-0.2, 1.1, 0.15]], dtype=np.float64
    )
    atype = np.zeros(3, dtype=np.int64)
    nlist = np.array([[1, 2], [0, 2], [0, 1]], dtype=np.int64)
    mask = np.ones((3, 2), dtype=bool)
    feeds = {
        "extended_coord": coords,
        "extended_atype": atype,
        "local_atype": atype,
        "nlist": nlist.reshape(-1),
        "nlist_mask": mask.reshape(-1),
        "mapping": np.arange(3, dtype=np.int64),
        "local_idx": np.arange(3, dtype=np.int64),
    }
    out = runner.run(
        {k: v for k, v in feeds.items() if k in runner.manifest["dynamic_inputs"]}
    )

    # Exact polynomial reference over the pairwise dot products.
    ae_ref = np.zeros(3, dtype=np.float64)
    for i in range(3):
        vecs = np.zeros((2, 3), dtype=np.float64)
        for k in range(2):
            dr = coords[nlist[i, k]] - coords[i]
            r = float(np.linalg.norm(dr))
            u = np.clip((r - 0.5) / 3.5, 0.0, 1.0)
            sw = u**3 * (-6.0 * u**2 + 15.0 * u - 10.0) + 1.0
            vecs[k] = dr * (sw / (r * r))
        dots = (vecs @ vecs.T).ravel()
        p0 = 0.25 + 0.5 * dots + 0.1 * dots**2
        p1 = -0.1 + 0.3 * dots - 0.05 * dots**3
        ae_ref[i] = float(np.sum((p0 + p1) * dots))
    np.testing.assert_allclose(
        np.asarray(out["atom_energy"]).reshape(3), ae_ref, rtol=1e-11, atol=1e-11
    )

    # 2. FP32 SoftMinSwitch stability when r / alpha > 80 (r = 1.5, 2.5; alpha = 0.01).
    sw_nodes = (
        _ph("t_coord", TfDataType.DT_FLOAT),
        _ph("t_type", TfDataType.DT_INT32),
        _ph("t_natoms", TfDataType.DT_INT32),
        _ph("t_box", TfDataType.DT_FLOAT),
        _ph("t_mesh", TfDataType.DT_INT32),
        _const("model_attr/tmap", np.array(b"Ar", dtype=object)),
        _const("t_avg", np.zeros((1, nsel * 4), dtype=np.float32)),
        _const("t_std", np.ones((1, nsel * 4), dtype=np.float32)),
        TfNodeDef(
            "env",
            "ProdEnvMatA",
            inputs=(
                "t_coord",
                "t_type",
                "t_natoms",
                "t_box",
                "t_mesh",
                "t_avg",
                "t_std",
            ),
            attrs={
                "rcut_r": TfAttrValue("f", 4.0),
                "rcut_r_smth": TfAttrValue("f", 0.5),
                "sel_a": TfAttrValue("list_i", (nsel,)),
                "sel_r": TfAttrValue("list_i", (0,)),
            },
        ),
        TfNodeDef(
            "sw",
            "SoftMinSwitch",
            inputs=("t_type", "env:2", "env:3", "t_natoms"),
            attrs={
                "alpha": TfAttrValue("f", 0.01),
                "rmin": TfAttrValue("f", 1.2),
                "rmax": TfAttrValue("f", 2.2),
            },
        ),
        _const("sh_ae", np.array([1, -1], dtype=np.int32)),
        TfNodeDef("o_atom_energy", "Reshape", inputs=("sw:0", "sh_ae")),
        _const("ax1", np.array([1], dtype=np.int32)),
        TfNodeDef("o_energy", "Sum", inputs=("o_atom_energy", "ax1")),
    )
    sw_pb = tmp_path / "softmin_fp32.pb"
    sw_pb.write_bytes(encode_graph_def(TfGraphDef(nodes=sw_nodes)))
    tr_sw, _ = load_and_trace_deepmd(
        sw_pb, edge_dtype="float32", trace_n_atoms=5, trace_n_all=7
    )
    run_sw = compile_and_load(
        tr_sw.program,
        backend="cpu",
        weight_feeds=dict(tr_sw.weight_feeds),
        dynamic_axes=tr_sw.dynamic_axes,
        symbol_order=tr_sw.symbol_order,
        index_target_symbols=tr_sw.index_target_symbols,
    )
    c_sw = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=np.float32
    )
    f_sw = {
        "extended_coord": c_sw,
        "extended_atype": atype,
        "local_atype": atype,
        "nlist": np.array([[1, 2], [0, 2], [0, 1]], dtype=np.int64).reshape(-1),
        "nlist_mask": np.ones((3, 2), dtype=bool).reshape(-1),
        "mapping": np.arange(3, dtype=np.int64),
        "local_idx": np.arange(3, dtype=np.int64),
    }
    sw_val_0 = float(
        np.asarray(
            run_sw.run(
                {
                    k: v
                    for k, v in f_sw.items()
                    if k in run_sw.manifest["dynamic_inputs"]
                }
            )["atom_energy"]
        ).reshape(-1)[0]
    )
    # Atom 0 has neighbors at r=1.5 and r=2.5 with alpha=0.01 -> smin == 1.5 (NOT 2.0!).
    u_ref = (1.5 - 1.2) / (2.2 - 1.2)
    sw_expected = u_ref**3 * (-6.0 * u_ref**2 + 15.0 * u_ref - 10.0) + 1.0
    assert sw_val_0 == pytest.approx(sw_expected, rel=1e-5, abs=1e-5)
