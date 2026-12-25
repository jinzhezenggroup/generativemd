"""Standalone DPA-4.5 (DPA-4.5-Mini / DPA-4.5-Plus) Array-API loader and tracer.

Loads multi-task or single-task DeePMD-kit DPA-4.5 checkpoints via
``deepmd.pt_expt.model.get_model``, converts to pure Array-API ``deepmd.dpmodel``
via ``BaseModel.deserialize(m_pt.serialize())``, folds ``vacuum_ref`` into the
fitting net, and traces into dynamic ``(N, E)`` TensorIR:

- ``differentiate_wrt="edge_vec"`` (default): traces via ``trace_edge_mlip``
  with ``include_src_idx=True`` so ``(traced, spec)`` passes directly into
  ``compile_mlip_cuda_bundle(traced, spec, ...)`` for RTX 5090 / LAMMPS MD.
- ``differentiate_wrt="coords"``: delegates directly to the existing
  ``trace_dpa4_model`` in ``generativeqc.mlip.frontends.deepmd``.
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import sys
import typing
from pathlib import Path

import numpy as np
from generativeqc.mlip.array_api_trace import TracedMlipProgram
from generativeqc.mlip.frontends.deepmd import (
    LoadedDpa4Model,
    _patch_dpa4_helpers,
    _SymbolicEdgeIndex,
    trace_dpa4_model,
)
from generativeqc.mlip.spec import EdgeGraphInputs, MlipModelSpec, trace_edge_mlip


def _resolve_shared_refs(obj: typing.Any, shared_dict: dict[str, typing.Any]) -> typing.Any:
    """Recursively resolve string references to ``shared_dict`` entries in multi-task configs."""
    if isinstance(obj, str) and obj in shared_dict:
        return copy.deepcopy(shared_dict[obj])
    if isinstance(obj, dict):
        return {k: _resolve_shared_refs(v, shared_dict) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_shared_refs(v, shared_dict) for v in obj]
    return obj


def load_dpa45_dpmodel(
    checkpoint_path: str | Path,
    *,
    head: str = "Omat24",
    keep_torch_oracle: bool = False,
) -> LoadedDpa4Model:
    """Load a DPA-4.5 ``.pt`` checkpoint (multi-task or single-task) into ``deepmd.dpmodel``.

    Parameters
    ----------
    checkpoint_path
        Path to ``DPA-4.5-Mini.pt``, ``DPA-4.5-Plus.pt``, or a single-task DPA-4.5 ``.pt``.
    head
        Task branch name for multi-task checkpoints (e.g. ``"Omat24"``, ``"OMol25"``).
        Ignored for single-task checkpoints (``model.Default.``).
    keep_torch_oracle
        If True, retain the PyTorch ``pt_expt`` model on ``loaded.torch_oracle``.
    """
    torch = importlib.import_module("torch")
    importlib.import_module("deepmd.pt_expt")
    pt_expt_get_model = importlib.import_module("deepmd.pt_expt.model").get_model
    dp_base_model = importlib.import_module(
        "deepmd.dpmodel.model.base_model"
    ).BaseModel
    d4_emb = importlib.import_module("deepmd.dpmodel.descriptor.dpa4_nn.embedding")

    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"DPA-4.5 checkpoint not found: {path}")

    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(f"unrecognized DeePMD checkpoint layout in {path}")
    state_dict = ckpt["model"]
    extra = state_dict.get("_extra_state", {})
    raw_params = extra.get("model_params")
    if not isinstance(raw_params, dict):
        raise TypeError(f"checkpoint {path} is missing model._extra_state.model_params")

    if "model_dict" in raw_params:
        model_dict = raw_params["model_dict"]
        if head not in model_dict:
            raise KeyError(
                f"head {head!r} not found in checkpoint; available: {sorted(model_dict)}"
            )
        shared_dict = raw_params.get("shared_dict", {})
        head_params = _resolve_shared_refs(model_dict[head], shared_dict)
        prefix = f"model.{head}."
        branch_tag = head
    else:
        head_params = copy.deepcopy(raw_params)
        prefix = "model.Default."
        branch_tag = "Default"

    clean_sd = {
        k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)
    }
    if not clean_sd:
        raise RuntimeError(f"no state_dict keys found with prefix {prefix!r} in {path}")

    m_pt = pt_expt_get_model(head_params)
    missing, unexpected = m_pt.load_state_dict(clean_sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"DPA-4.5 ({branch_tag}) state_dict mismatch: "
            f"missing={missing}, unexpected={unexpected}"
        )
    m_pt.eval()

    dp_model = dp_base_model.deserialize(m_pt.serialize())
    # Fold isolated-atom vacuum reference into the fitting net bias/table so
    # forward graph evaluation does not require synthetic vacuum reference atoms.
    if hasattr(dp_model.atomic_model, "fold_vacuum_reference"):
        dp_model.atomic_model.fold_vacuum_reference()

    cs_emb = getattr(dp_model.atomic_model.descriptor, "charge_spin_embedding", None)
    max_chg = (
        int(cs_emb.charge_embedding.adam_type_embedding.shape[0]) - 1
        if cs_emb is not None
        else 0
    )
    max_spin = (
        int(cs_emb.spin_embedding.adam_type_embedding.shape[0]) - 1
        if cs_emb is not None
        else 0
    )

    return LoadedDpa4Model(
        architecture="dpa4",
        dp_model=dp_model,
        type_map=tuple(dp_model.get_type_map()),
        rcut=float(dp_model.get_rcut()),
        charge_offset=int(d4_emb.CHARGE_OFFSET),
        max_charge_bin=max_chg,
        max_spin_bin=max_spin,
        training_level=f"DPA-4.5 ({branch_tag})",
        torch_oracle=m_pt if keep_torch_oracle else None,
    )


@contextlib.contextmanager
def _patch_stable_sigmoid(tr: typing.Any) -> typing.Iterator[None]:
    """Replace ``1 / (1 + exp(-x))`` with overflow-free ``0.5 * (1 + tanh(0.5 * x))`` during trace.

    Large models such as DPA-4.5-Plus can encounter pre-activations ``x < -88.7``
    where FP32 ``exp(-x)`` overflows to ``+inf``; the exact tanh identity keeps
    both forward evaluation and reverse-mode AD strictly finite in TensorIR.
    """
    from generativeqc_compiler.array_api.array import SymbolicArray

    dp_aa = importlib.import_module("deepmd.dpmodel.array_api")
    orig_sig = dp_aa.xp_sigmoid

    def _safe_sigmoid(x: object) -> object:
        if isinstance(x, SymbolicArray):
            return 0.5 * (1.0 + tr.tanh(0.5 * x))
        return orig_sig(x)

    saved: list[tuple[object, object]] = []
    for name, mod in list(sys.modules.items()):
        if (
            mod is not None
            and name.startswith("deepmd.dpmodel")
            and getattr(mod, "xp_sigmoid", None) is orig_sig
        ):
            saved.append((mod, orig_sig))
            setattr(mod, "xp_sigmoid", _safe_sigmoid)
    try:
        yield
    finally:
        for mod, fn in saved:
            setattr(mod, "xp_sigmoid", fn)


def trace_dpa45_edge_model(
    loaded: LoadedDpa4Model,
    *,
    species: typing.Sequence[str] | None = None,
    charge_spin: tuple[float, float] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a loaded DPA-4.5 model via ``trace_edge_mlip`` for ``compile_mlip_cuda_bundle``.

    Edge convention matches ``cuda_export.py`` (``fill_generic_edges_kernel``):
    ``edge_vec = pos[src_idx] - pos[dst_idx]`` with ``i = dst_idx``, ``j = src_idx``.
    Fixed charge/spin (defaulting to the model's ``default_chg_spin``, typically
    ``(0.0, 1.0)``) is baked as constant indices so runtime inputs stay strictly
    within the edge-graph CUDA ABI contract.
    """
    neighbor_graph_cls = importlib.import_module(
        "deepmd.dpmodel.utils.neighbor_graph"
    ).NeighborGraph

    desc_mod = loaded.dp_model.atomic_model.descriptor
    fit_mod = loaded.dp_model.atomic_model.fitting_net
    full_type_map = tuple(loaded.type_map)

    if species is not None:
        active_species = tuple(species)
        sel_idx = np.array([full_type_map.index(s) for s in active_species], dtype=np.int64)
    else:
        active_species = full_type_map
        sel_idx = None

    has_cs = getattr(desc_mod, "charge_spin_embedding", None) is not None
    if has_cs:
        cs_vals = (
            charge_spin
            if charge_spin is not None
            else (
                tuple(float(v) for v in desc_mod.default_chg_spin)
                if getattr(desc_mod, "default_chg_spin", None) is not None
                else (0.0, 1.0)
            )
        )
        chg_bin = int(round(cs_vals[0])) + int(loaded.charge_offset)
        spin_bin = int(round(cs_vals[1]))
    else:
        chg_bin = 0
        spin_bin = 0

    out_bias_full = np.asarray(
        loaded.dp_model.atomic_model.out_bias[0, :, 0], dtype=np.float64
    )
    active_out_bias = (
        np.ascontiguousarray(out_bias_full[sel_idx])
        if sel_idx is not None
        else np.ascontiguousarray(out_bias_full)
    )

    def _dpa45_energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr = g.tracer
        n_a, n_e = g.n_atoms, g.n_edges
        assert g.src_idx is not None

        # Map compact active-species indices [0, P) back to checkpoint type_map indices
        # via deferred int64 gather (zero int64 intermediates in TensorIR).
        # Support chaining take(_DeferredIntGather, src_idx) for edge-endpoint gathers.
        from generativeqc.mlip.array_api_trace import _DeferredIntGather

        orig_take = tr.take

        def _chained_take(x: object, indices: object, /, *, axis: int | None = None):
            # Collapse take(const_int_tbl, _DeferredIntGather(const_remap, idx))
            # into take(const_int_tbl[const_remap], idx) so astype(..., bool) works.
            if (
                axis in (0, -1, None)
                and hasattr(x, "node")
                and id(x.node) in tr._const_int_arrays
                and isinstance(indices, _DeferredIntGather)
            ):
                base_idx = indices
                target_shape = indices.shape
                if base_idx.index is None:
                    base_idx = base_idx.source
                if (
                    isinstance(base_idx, _DeferredIntGather)
                    and hasattr(base_idx.source, "node")
                    and id(base_idx.source.node) in tr._const_int_arrays
                ):
                    tbl = tr._const_int_arrays[id(x.node)]
                    rmap = tr._const_int_arrays[id(base_idx.source.node)]
                    composed = tr.asarray(tbl[rmap], dtype="int64")
                    res = orig_take(composed, base_idx.index, axis=0)
                    if res.shape != target_shape:
                        res = tr.reshape(res, target_shape)
                    return res
            if (
                isinstance(x, _DeferredIntGather)
                and x.ndim == 1
                and axis in (0, -1, None)
            ):
                if isinstance(indices, _DeferredIntGather) and indices.index is None:
                    indices = indices.source
                if hasattr(indices, "shape") and len(indices.shape) == 1:
                    return _DeferredIntGather(
                        source=x, index=indices, shape=indices.shape
                    )
            return orig_take(x, indices, axis=axis)

        if sel_idx is not None:
            remap_tbl = tr.asarray(sel_idx, dtype="int64")
            atype_full = orig_take(remap_tbl, g.dst_type, axis=0)
        else:
            atype_full = g.dst_type

        edge_mask = tr.ones((n_e,), dtype="bool")
        charge_idx_c = (
            tr.asarray(np.array([chg_bin], dtype=np.int64), dtype="int64")
            if has_cs
            else None
        )
        spin_idx_c = (
            tr.asarray(np.array([spin_bin], dtype=np.int64), dtype="int64")
            if has_cs
            else None
        )
        dummy_cs = (
            tr.zeros((1, 2), dtype="float32") if has_cs else None
        )

        tr.take = _chained_take
        try:
            with _patch_dpa4_helpers(tr, charge_idx_c, spin_idx_c), _patch_stable_sigmoid(tr):
                graph = neighbor_graph_cls(
                    edge_index=_SymbolicEdgeIndex(tr, g.src_idx, g.dst_idx),
                    edge_vec=g.edge_vec,
                    edge_mask=edge_mask,
                    n_node=np.array([n_a], dtype=np.int64),
                )
                desc, _ = desc_mod.call_graph(graph, atype_full, charge_spin=dummy_cs)
                fit = fit_mod.call(
                    tr.reshape(desc, (1, n_a, -1)),
                    tr.reshape(atype_full, (1, n_a)),
                )
        finally:
            tr.take = orig_take

        ener_atom = tr.reshape(fit["energy"], (n_a,))
        out_bias_t = tr.asarray(active_out_bias, dtype="float64")
        atom_bias = tr.take(out_bias_t, g.dst_type, axis=0)
        atom_energy = tr.add(tr.astype(ener_atom, "float64"), atom_bias)
        total_energy = tr.sum(atom_energy, axis=0)
        return total_energy, atom_energy

    return trace_edge_mlip(
        _dpa45_energy_fn,
        rcut=loaded.rcut,
        species=active_species,
        architecture="dpa45",
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        edge_dtype=edge_dtype,
        include_src_idx=True,
        training_level=loaded.training_level,
    )


def load_and_trace_dpa45(
    checkpoint_path: str | Path,
    head: str = "Omat24",
    species: typing.Sequence[str] | None = None,
    *,
    differentiate_wrt: str = "edge_vec",
    charge_spin: tuple[float, float] | None = None,
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Load a DPA-4.5 checkpoint and trace it into ``(TracedMlipProgram, MlipModelSpec)``.

    Parameters
    ----------
    checkpoint_path
        Path to ``DPA-4.5-Mini.pt`` or ``DPA-4.5-Plus.pt``.
    head
        Multi-task head name (default ``"Omat24"``).
    species
        Optional ordered species subset (e.g. ``("O", "H")``) for edge-graph mode.
    differentiate_wrt
        ``"edge_vec"`` (default, ready for ``compile_mlip_cuda_bundle``) or
        ``"coords"`` (calls ``generativeqc.mlip.frontends.deepmd.trace_dpa4_model``).
    """
    loaded = load_dpa45_dpmodel(checkpoint_path, head=head)
    if differentiate_wrt == "edge_vec":
        return trace_dpa45_edge_model(
            loaded,
            species=species,
            charge_spin=charge_spin,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )
    if differentiate_wrt == "coords":
        traced = trace_dpa4_model(
            loaded,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )
        return traced, loaded
    raise ValueError(
        f"differentiate_wrt must be 'edge_vec' or 'coords', got {differentiate_wrt!r}"
    )


def _build_periodic_edges(
    positions: np.ndarray, cell_diag: np.ndarray, rcut: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build all directed periodic edges r < rcut with ``edge_vec = pos[j] + shift - pos[i]``."""
    n = len(positions)
    edge_vecs: list[np.ndarray] = []
    dst_list: list[int] = []
    src_list: list[int] = []
    shifts = [
        np.array([sx, sy, sz], dtype=np.float64) * cell_diag
        for sx in (-1, 0, 1)
        for sy in (-1, 0, 1)
        for sz in (-1, 0, 1)
    ]
    for i in range(n):
        for j in range(n):
            for sh in shifts:
                if i == j and np.all(sh == 0.0):
                    continue
                dv = positions[j] + sh - positions[i]
                dist = float(np.linalg.norm(dv))
                if dist < rcut:
                    edge_vecs.append(dv)
                    dst_list.append(i)
                    src_list.append(j)
    return (
        np.asarray(edge_vecs, dtype=np.float32),
        np.asarray(dst_list, dtype=np.int64),
        np.asarray(src_list, dtype=np.int64),
    )


def _forces_from_edge_grad(
    edge_grad: np.ndarray,
    dst_idx: np.ndarray,
    src_idx: np.ndarray,
    n_atoms: int,
) -> np.ndarray:
    """Convert ``edge_grad = dE/d(r_j - r_i)`` to atomic forces ``F = -dE/dr``."""
    forces = np.zeros((n_atoms, 3), dtype=np.float64)
    np.add.at(forces, dst_idx, edge_grad)
    np.add.at(forces, src_idx, -edge_grad)
    return forces


def _verify_parity(ckpt_path: str | Path, head: str = "Omat24") -> None:
    import torch
    from generativeqc_compiler.tensor import execute

    ckpt = Path(ckpt_path)
    loaded = load_dpa45_dpmodel(ckpt, head=head, keep_torch_oracle=True)
    m_pt = loaded.torch_oracle
    assert m_pt is not None
    full_tmap = loaded.type_map
    rcut = loaded.rcut

    # 1. Verify trace_dpa4_model (coords mode) on 3-atom H2O
    pos_h2o = np.array(
        [[5.0, 5.0, 5.0], [5.757, 5.586, 5.0], [4.243, 5.586, 5.0]], dtype=np.float64
    )
    syms_h2o = ["O", "H", "H"]
    atype_full_h2o = np.array([full_tmap.index(s) for s in syms_h2o], dtype=np.int64)
    box_10 = np.array([[10.0, 0, 0, 0, 10.0, 0, 0, 0, 10.0]], dtype=np.float64)

    out_pt_h2o = m_pt(
        torch.tensor(pos_h2o[None, :, :], dtype=torch.float64),
        torch.tensor(atype_full_h2o[None, :], dtype=torch.int64),
        torch.tensor(box_10, dtype=torch.float64),
    )
    e_pt_h2o = float(out_pt_h2o["energy"].detach().numpy().reshape(-1)[0])
    f_pt_h2o = out_pt_h2o["force"].detach().numpy().reshape(3, 3)

    ev_h2o, dst_h2o, src_h2o = _build_periodic_edges(
        pos_h2o, np.array([10.0, 10.0, 10.0]), rcut
    )
    traced_coords = trace_dpa4_model(
        loaded, trace_n_atoms=len(syms_h2o), trace_n_edges=len(dst_h2o)
    )
    feeds_coords = {
        **traced_coords.weight_feeds,
        "coords": pos_h2o.astype(np.float32),
        "atype": atype_full_h2o,
        "src_idx": src_h2o,
        "dst_idx": dst_h2o,
        "edge_mask": np.ones(len(dst_h2o), dtype=np.bool_),
        "charge_idx": np.array([loaded.charge_offset + 0], dtype=np.int64),
        "spin_idx": np.array([1], dtype=np.int64),
        traced_coords.seed_input_name: np.array(1.0, dtype=np.float64),
    }
    res_coords = execute(traced_coords.program, feeds_coords)
    e_c = float(res_coords.outputs["energy"])
    f_c = np.asarray(res_coords.outputs["forces"], dtype=np.float64)
    de_c = abs(e_c - e_pt_h2o)
    rmse_c = float(np.sqrt(np.mean((f_c - f_pt_h2o) ** 2)))
    print(
        f"[DPA-4.5-Mini coords / trace_dpa4_model] 3-atom H2O (E={len(dst_h2o)}): "
        f"E_pt={e_pt_h2o:.6f}, E_ir={e_c:.6f}, |dE|={de_c:.2e} eV, F_RMSE={rmse_c:.2e} eV/A"
    )
    assert de_c < 1e-4 and rmse_c < 1e-4

    # 2. Verify edge_vec mode (compile_mlip_cuda_bundle contract) with species=("O", "H")
    species = ("O", "H")
    for label, pos, syms, cell_diag in [
        (
            "3-atom periodic H2O (10A)",
            pos_h2o,
            syms_h2o,
            np.array([10.0, 10.0, 10.0]),
        ),
        (
            "6-atom periodic 2xH2O (8A)",
            np.array(
                [
                    [1.0, 1.0, 1.0],
                    [1.757, 1.586, 1.0],
                    [0.243, 1.586, 1.0],
                    [3.8, 1.2, 1.4],
                    [4.55, 1.75, 1.6],
                    [3.15, 1.85, 1.3],
                ],
                dtype=np.float64,
            ),
            ["O", "H", "H", "O", "H", "H"],
            np.array([8.0, 8.0, 8.0]),
        ),
    ]:
        n_a = len(syms)
        atype_full = np.array([full_tmap.index(s) for s in syms], dtype=np.int64)
        dst_type = np.array([species.index(s) for s in syms], dtype=np.int64)
        box = np.diag(cell_diag).reshape(1, 9)
        out_pt = m_pt(
            torch.tensor(pos[None, :, :], dtype=torch.float64),
            torch.tensor(atype_full[None, :], dtype=torch.int64),
            torch.tensor(box, dtype=torch.float64),
        )
        e_pt = float(out_pt["energy"].detach().numpy().reshape(-1)[0])
        f_pt = out_pt["force"].detach().numpy().reshape(n_a, 3)

        ev, dst, src = _build_periodic_edges(pos, cell_diag, rcut)
        traced_edge, spec_edge = trace_dpa45_edge_model(
            loaded,
            species=species,
            trace_n_atoms=n_a,
            trace_n_edges=len(dst),
        )
        feeds = {
            **traced_edge.weight_feeds,
            "edge_vec": ev,
            "dst_idx": dst,
            "src_idx": src,
            "dst_type": dst_type,
            "dst_type_e": dst_type[dst],
            "src_type_e": dst_type[src],
            traced_edge.seed_input_name: np.array(1.0, dtype=np.float64),
        }
        res = execute(traced_edge.program, feeds)
        e_ir = float(res.outputs["energy"])
        f_ir = _forces_from_edge_grad(
            np.asarray(res.outputs["edge_grad"], dtype=np.float64), dst, src, n_a
        )
        de = abs(e_ir - e_pt)
        f_rmse = float(np.sqrt(np.mean((f_ir - f_pt) ** 2)))
        f_max = float(np.max(np.abs(f_ir - f_pt)))
        print(
            f"[DPA-4.5-Mini edge_vec] {label} (E={len(dst)} edges): "
            f"E_pt={e_pt:.6f}, E_ir={e_ir:.6f}, |dE|={de:.2e} eV, "
            f"F_RMSE={f_rmse:.2e}, F_max_err={f_max:.2e} eV/A"
        )
        assert de < 1e-4 and f_rmse < 1e-4

    # Validate CUDA bundle runtime input/output contract with default prime extents (17, 29)
    traced_default, spec_default = load_and_trace_dpa45(
        ckpt, head=head, species=species, differentiate_wrt="edge_vec"
    )
    input_names = {
        nd.attrs["name"] for nd in traced_default.program.nodes if nd.op == "input"
    }
    runtime_inputs = (
        input_names - set(traced_default.weight_feeds.keys()) - {"bar_energy"}
    )
    output_names = set(traced_default.program.outputs)
    print(
        f"[DPA-4.5-Mini CUDA contract] runtime_inputs={sorted(runtime_inputs)}, "
        f"outputs={sorted(output_names)}, weights={len(traced_default.weight_feeds)}, "
        f"spec={spec_default}"
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m gqc_mlip_frontends.dpa45 <path/to/DPA-4.5.pt> [head]")
    _verify_parity(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "Omat24")
