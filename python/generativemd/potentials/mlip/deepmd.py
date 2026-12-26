"""Unified DeePMD-kit Array-API frontend for GenerativeMD (``frontend="deepmd"``).

Provides a **single universal interface** (:func:`load_and_trace_deepmd`) that
auto-detects and traces the entire DeePMD-kit model family into dynamic ``(N, E)``
TensorIR without separate per-architecture modules or manual ``flavor`` flags:

  - **DPA4C** (single-task or multi-task ``.pt``, ``.dp``, ``.json``): radial-tabulated
    Array-API edge-graph trace via ``generativeqc.mlip.frontends.deepmd``.
  - **DPA4 / SeZM & Multi-Task Foundation DPA-4.5** (``DPA4-Air.pt``, ``DPA-4.5-Mini.pt``,
    ``DPA-4.5-Plus.pt``, ``.dp``, ``.json``): auto-resolves multi-task ``model_dict`` /
    ``shared_dict`` branches (``head=...``), folds isolated-atom vacuum reference, and
    traces ``descriptor.call_graph`` directly into ``(N, E)`` edge-graph TensorIR.
  - **DPA3 / Repflow** (``.dp``, ``.json``, ``.jax``, ``.pt``): delegates to
    ``deepmd.dpmodel`` repflow trace.
  - **Classic Two-Body Embedding ``se_e2_a`` (SeA)** (frozen TorchScript ``.pth``,
    state-dict ``.pt``, serialized ``.dp`` / ``.json``, or in-memory ``dpmodel`` dict):
    packs all ``(t_i, t_j)`` filter MLPs into a shifted-grid 1D C1 Hermite cubic spline
    evaluated in ``O(1)`` per edge via pure NumPy analytical forward-mode derivatives.
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import json
import math
import pickle
import sys
import typing
import zipfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
from generativeqc.mlip.array_api_trace import TracedMlipProgram
from generativeqc.mlip.spec import EdgeGraphInputs, MlipModelSpec, trace_edge_mlip


# ============================================================================
# 1. Pure-NumPy Analytical Shifted-Grid Hermite Spline Tracer for `se_e2_a`
# ============================================================================
@dataclass(frozen=True)
class LoadedSeaModel(MlipModelSpec):
    """Deserialized DeePMD ``se_e2_a`` parameters ready for pure Array-API tracing."""

    spline_packed: np.ndarray = field(
        default_factory=lambda: np.empty((0, 0, 4), dtype=np.float64)
    )
    gr_base: np.ndarray = field(
        default_factory=lambda: np.empty((0, 0), dtype=np.float64)
    )
    fit_nets: tuple[
        tuple[tuple[np.ndarray, np.ndarray, np.ndarray | None], ...], ...
    ] = ()
    bias_atom_e: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.float64)
    )
    out_bias: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.float64)
    )
    out_std: np.ndarray = field(
        default_factory=lambda: np.empty((0,), dtype=np.float64)
    )
    m_channels: int = 0
    axis_neuron: int = 0
    spline_step: float = 0.01
    r_stride: float = 0.0


def _eval_mlp_tanh_np_jvp(
    x: np.ndarray,
    dx: np.ndarray,
    layers: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate residual ``tanh`` filter MLP and exact analytical derivative wrt ``r``."""
    h = x
    dh = dx
    for idx, (w_mat, b_vec, idt) in enumerate(layers):
        u = h @ w_mat + b_vec
        du = dh @ w_mat
        z = np.tanh(u)
        dz = (1.0 - z * z) * du
        if idt is not None:
            z_s = z * idt
            dz_s = dz * idt
        else:
            z_s = z
            dz_s = dz
        if (idx > 0 or idt is not None) and z.shape[-1] == h.shape[-1]:
            h = h + z_s
            dh = dh + dz_s
        elif (idx > 0 or idt is not None) and z.shape[-1] == 2 * h.shape[-1]:
            h = np.concatenate([h, h], axis=-1) + z_s
            dh = np.concatenate([dh, dh], axis=-1) + dz_s
        else:
            h = z_s
            dh = dz_s
    return h, dh


def _build_sea_spline_model(
    *,
    type_map: tuple[str, ...],
    sel: list[int],
    rcut: float,
    rcut_smth: float,
    m_ch: int,
    axis_neuron: int,
    type_one_side: bool,
    mean_blk: np.ndarray,
    std_blk: np.ndarray,
    filter_nets: list[list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]],
    fit_nets: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray | None], ...]],
    bias_atom_e: np.ndarray,
    out_bias: np.ndarray,
    out_std: np.ndarray,
    spline_step: float = 0.01,
) -> LoadedSeaModel:
    """Pack all ``(t_i, t_j)`` ``se_e2_a`` radial curves into a 1D C1 Hermite spline."""
    ntypes = len(type_map)
    n_sel = sum(sel)
    n_int_pair = math.ceil(rcut / spline_step) + 2
    r_stride = n_int_pair * spline_step
    n_int = round(r_stride / spline_step)
    grid = np.linspace(0.0, r_stride, n_int + 1, dtype=np.float64)
    h_grid = r_stride / n_int

    gr_base = np.zeros((ntypes, m_ch), dtype=np.float64)
    pair_splines: list[np.ndarray] = []

    for ti in range(ntypes):
        for tj in range(ntypes):
            net_idx = tj if type_one_side else (ti * ntypes + tj)
            fnet = filter_nets[net_idx]
            s_pad = -mean_blk[ti, tj, 0] / std_blk[ti, tj, 0]
            g_pad, _ = _eval_mlp_tanh_np_jvp(
                np.array([[s_pad]], dtype=np.float64),
                np.zeros((1, 1), dtype=np.float64),
                fnet,
            )
            pad_p = g_pad[0] * s_pad
            gr_base[ti] += (sel[tj] / float(n_sel)) * pad_p

            r_safe = np.maximum(grid, 1e-4)
            dr_safe = np.where(grid >= 1e-4, 1.0, 0.0)
            span = max(rcut - rcut_smth, 1e-12)
            u_raw = (r_safe - rcut_smth) / span
            u = np.clip(u_raw, 0.0, 1.0)
            du = np.where((u_raw > 0.0) & (u_raw < 1.0), dr_safe / span, 0.0)

            in_cut = grid < rcut
            w = np.where(in_cut, u * u * u * (-6.0 * u * u + 15.0 * u - 10.0) + 1.0, 0.0)
            dw = np.where(in_cut, 30.0 * u * u * (-u * u + 2.0 * u - 1.0) * du, 0.0)

            s = w / r_safe
            ds = (dw * r_safe - w * dr_safe) / (r_safe * r_safe)
            s_norm = (s - mean_blk[ti, tj, 0]) / std_blk[ti, tj, 0]
            ds_norm = ds / std_blk[ti, tj, 0]

            g_out, dg_out = _eval_mlp_tanh_np_jvp(
                s_norm[:, None], ds_norm[:, None], fnet
            )
            delta_f0 = (g_out * s_norm[:, None] - pad_p[None, :]) / float(n_sel)
            ddelta_f0 = (dg_out * s_norm[:, None] + g_out * ds_norm[:, None]) / float(n_sel)

            scale1 = s / (r_safe * std_blk[ti, tj, 1])
            dscale1 = (ds * r_safe - s * dr_safe) / (r_safe * r_safe * std_blk[ti, tj, 1])
            f1 = (g_out * scale1[:, None]) / float(n_sel)
            df1 = (dg_out * scale1[:, None] + g_out * dscale1[:, None]) / float(n_sel)

            y = np.concatenate([delta_f0, f1], axis=-1)
            dy = np.concatenate([ddelta_f0, df1], axis=-1)
            if not np.all(np.isfinite(y[0])) or not np.all(np.isfinite(dy[0])):
                y[0] = y[1]
                dy[0] = 0.0

            y0, y1 = y[:-1], y[1:]
            d0, d1 = dy[:-1] * h_grid, dy[1:] * h_grid
            a0 = y0
            a1 = d0
            a2 = 3.0 * (y1 - y0) - (2.0 * d0 + d1)
            a3 = 2.0 * (y0 - y1) + (d0 + d1)
            pair_splines.append(np.stack([a0, a1, a2, a3], axis=-1))

    spline_packed = np.ascontiguousarray(np.concatenate(pair_splines, axis=0))
    return LoadedSeaModel(
        architecture="deepmd_se_e2_a",
        type_map=type_map,
        rcut=rcut,
        training_level="DeePMD SeA (se_e2_a)",
        spline_packed=spline_packed,
        gr_base=gr_base,
        fit_nets=tuple(fit_nets),
        bias_atom_e=bias_atom_e,
        out_bias=out_bias,
        out_std=out_std,
        m_channels=m_ch,
        axis_neuron=axis_neuron,
        spline_step=spline_step,
        r_stride=r_stride,
    )


def _load_sea_from_dpmodel_dict(
    model_dict: dict[str, typing.Any], *, spline_step: float = 0.01
) -> LoadedSeaModel:
    """Deserialize a ``deepmd.dpmodel`` serialized dict for ``se_e2_a`` in pure NumPy."""
    am = model_dict.get("atomic_model", model_dict)
    desc = am["descriptor"]
    fit = am["fitting"]
    desc_act = str(desc.get("activation_function", "tanh")).lower()
    fit_act = str(fit.get("activation_function", "tanh")).lower()
    if desc_act != "tanh" or fit_act != "tanh":
        raise ValueError(
            f"se_e2_a spline compilation requires 'tanh' activations, got ({desc_act!r}, {fit_act!r})"
        )

    type_map = tuple(str(s) for s in am["type_map"])
    ntypes = len(type_map)
    sel = [int(v) for v in desc["sel"]]
    rcut = float(desc["rcut"])
    rcut_smth = float(desc["rcut_smth"])
    m_ch = int(desc["neuron"][-1])
    axis_neuron = int(desc["axis_neuron"])
    type_one_side = bool(desc.get("type_one_side", True))

    dvars = desc["@variables"]
    mean_all = np.asarray(dvars["davg"], dtype=np.float64)
    std_all = np.asarray(dvars["dstd"], dtype=np.float64)
    mean_blk = np.zeros((ntypes, ntypes, 4), dtype=np.float64)
    std_blk = np.zeros((ntypes, ntypes, 4), dtype=np.float64)
    off = 0
    for tj, cnt in enumerate(sel):
        mean_blk[:, tj, :] = mean_all[:, off, :]
        std_blk[:, tj, :] = std_all[:, off, :]
        off += cnt

    raw_fnets = desc["embeddings"]["networks"]
    filter_nets: list[list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]] = []
    for net in raw_fnets:
        layers: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
        for lyr in net["layers"]:
            lv = lyr["@variables"]
            w = np.asarray(lv["w"], dtype=np.float64)
            b = np.asarray(lv["b"], dtype=np.float64).reshape(-1)
            idt = (
                np.asarray(lv["idt"], dtype=np.float64).reshape(-1)
                if lv.get("idt") is not None
                else None
            )
            layers.append((w, b, idt))
        filter_nets.append(layers)

    raw_fit_nets = fit.get("nets", fit)["networks"]
    fit_nets: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray | None], ...]] = []
    for net in raw_fit_nets:
        flayers: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
        for lyr in net["layers"]:
            lv = lyr["@variables"]
            w = np.asarray(lv["w"], dtype=np.float64)
            b = np.asarray(lv["b"], dtype=np.float64).reshape(-1)
            idt = (
                np.asarray(lv["idt"], dtype=np.float64).reshape(-1)
                if lv.get("idt") is not None
                else None
            )
            flayers.append((w, b, idt))
        fit_nets.append(tuple(flayers))

    fvars = fit.get("@variables", {})
    raw_bae = fvars.get("bias_atom_e")
    bias_atom_e = (
        np.asarray(raw_bae, dtype=np.float64).reshape(ntypes)
        if raw_bae is not None
        else np.zeros(ntypes, dtype=np.float64)
    )
    avars = am.get("@variables", {})
    out_bias = (
        np.asarray(avars["out_bias"], dtype=np.float64).reshape(ntypes)
        if avars.get("out_bias") is not None
        else np.zeros(ntypes, dtype=np.float64)
    )
    out_std = (
        np.asarray(avars["out_std"], dtype=np.float64).reshape(ntypes)
        if avars.get("out_std") is not None
        else np.ones(ntypes, dtype=np.float64)
    )

    return _build_sea_spline_model(
        type_map=type_map,
        sel=sel,
        rcut=rcut,
        rcut_smth=rcut_smth,
        m_ch=m_ch,
        axis_neuron=axis_neuron,
        type_one_side=type_one_side,
        mean_blk=mean_blk,
        std_blk=std_blk,
        filter_nets=filter_nets,
        fit_nets=fit_nets,
        bias_atom_e=bias_atom_e,
        out_bias=out_bias,
        out_std=out_std,
        spline_step=spline_step,
    )


def _load_sea_torchscript(
    pth_path: Path, *, spline_step: float = 0.01
) -> LoadedSeaModel:
    """Load a frozen DeePMD-kit ``se_e2_a`` TorchScript ``.pth`` archive."""
    torch = importlib.import_module("torch")
    m = torch.jit.load(str(pth_path), map_location="cpu")
    model_def = json.loads(m.get_model_def_script())
    desc = model_def.get("descriptor", {})
    if str(desc.get("type", "")).lower() != "se_e2_a":
        raise ValueError(
            f"Unsupported TorchScript DeePMD descriptor {desc.get('type')!r} in {pth_path}"
        )
    desc_act = str(desc.get("activation_function", "tanh")).lower()
    fit_act = str(
        model_def.get("fitting_net", {}).get("activation_function", "tanh")
    ).lower()
    if desc_act != "tanh" or fit_act != "tanh":
        raise ValueError(
            f"se_e2_a requires 'tanh' activations, got ({desc_act!r}, {fit_act!r})"
        )

    sd = m.state_dict()
    type_map = tuple(str(s) for s in model_def["type_map"])
    ntypes = len(type_map)
    sel = [int(v) for v in desc["sel"]]
    rcut = float(desc["rcut"])
    rcut_smth = float(desc["rcut_smth"])
    m_ch = int(desc["neuron"][-1])
    axis_neuron = int(desc["axis_neuron"])
    type_one_side = bool(desc.get("type_one_side", True))

    mean_all = sd["atomic_model.descriptor.sea.mean"].detach().cpu().numpy()
    std_all = sd["atomic_model.descriptor.sea.stddev"].detach().cpu().numpy()
    mean_blk = np.zeros((ntypes, ntypes, 4), dtype=np.float64)
    std_blk = np.zeros((ntypes, ntypes, 4), dtype=np.float64)
    off = 0
    for tj, cnt in enumerate(sel):
        mean_blk[:, tj, :] = mean_all[:, off, :]
        std_blk[:, tj, :] = std_all[:, off, :]
        off += cnt

    n_filter_nets = ntypes if type_one_side else ntypes * ntypes
    filter_nets: list[list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]] = []
    for net_i in range(n_filter_nets):
        layers: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
        li = 0
        while (
            f"atomic_model.descriptor.sea.filter_layers.networks.{net_i}.layers.{li}.matrix"
            in sd
        ):
            w_np = (
                sd[f"atomic_model.descriptor.sea.filter_layers.networks.{net_i}.layers.{li}.matrix"]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            b_np = (
                sd[f"atomic_model.descriptor.sea.filter_layers.networks.{net_i}.layers.{li}.bias"]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
                .reshape(-1)
            )
            idt_k = f"atomic_model.descriptor.sea.filter_layers.networks.{net_i}.layers.{li}.idt"
            idt_np = (
                sd[idt_k].detach().cpu().numpy().astype(np.float64).reshape(-1)
                if idt_k in sd
                else None
            )
            layers.append((w_np, b_np, idt_np))
            li += 1
        filter_nets.append(layers)

    fit_nets: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray | None], ...]] = []
    for ti in range(ntypes):
        flayers: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
        li = 0
        while (
            f"atomic_model.fitting_net.filter_layers.networks.{ti}.layers.{li}.matrix"
            in sd
        ):
            w_np = (
                sd[f"atomic_model.fitting_net.filter_layers.networks.{ti}.layers.{li}.matrix"]
                .detach()
                .cpu()
                .numpy()
            )
            b_np = (
                sd[f"atomic_model.fitting_net.filter_layers.networks.{ti}.layers.{li}.bias"]
                .detach()
                .cpu()
                .numpy()
                .reshape(-1)
            )
            idt_k = f"atomic_model.fitting_net.filter_layers.networks.{ti}.layers.{li}.idt"
            idt_np = sd[idt_k].detach().cpu().numpy().reshape(-1) if idt_k in sd else None
            flayers.append((w_np, b_np, idt_np))
            li += 1
        fit_nets.append(tuple(flayers))

    bias_atom_e = (
        sd["atomic_model.fitting_net.bias_atom_e"].detach().cpu().numpy().reshape(ntypes)
    )
    out_bias = sd["atomic_model.out_bias"].detach().cpu().numpy().reshape(ntypes)
    out_std = sd["atomic_model.out_std"].detach().cpu().numpy().reshape(ntypes)

    return _build_sea_spline_model(
        type_map=type_map,
        sel=sel,
        rcut=rcut,
        rcut_smth=rcut_smth,
        m_ch=m_ch,
        axis_neuron=axis_neuron,
        type_one_side=type_one_side,
        mean_blk=mean_blk,
        std_blk=std_blk,
        filter_nets=filter_nets,
        fit_nets=fit_nets,
        bias_atom_e=bias_atom_e,
        out_bias=out_bias,
        out_std=out_std,
        spline_step=spline_step,
    )


def trace_sea_model(
    loaded: LoadedSeaModel,
    *,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a loaded DeePMD ``se_e2_a`` model through pure Array API into TensorIR."""
    ntypes = len(loaded.type_map)
    m_ch = loaded.m_channels
    m_lt = loaded.axis_neuron
    inv_step_exact = Fraction(1) / Fraction(str(loaded.spline_step))

    spline_packed_np = loaded.spline_packed.astype(edge_dtype)
    gr_base_np = loaded.gr_base.astype(edge_dtype)
    off_d_np = (
        np.arange(ntypes, dtype=np.float64) * (ntypes * loaded.r_stride)
    ).astype(edge_dtype)
    off_s_np = (np.arange(ntypes, dtype=np.float64) * loaded.r_stride).astype(
        edge_dtype
    )
    l_map_sea = np.array([0, 1, 1, 1], dtype=np.int64)

    def _sea_energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr: typing.Any = g.tracer
        n_a, n_e = g.n_atoms, g.n_edges
        r = tr.sqrt(tr.sum(g.edge_vec * g.edge_vec, axis=-1) + 1e-12)
        r_pair = (
            r
            + tr.take(tr.asarray(off_d_np, dtype=edge_dtype), g.dst_type_e, axis=0)
            + tr.take(tr.asarray(off_s_np, dtype=edge_dtype), g.src_type_e, axis=0)
        )
        rad = tr.reshape(
            tr.cubic_spline_1d(
                r_pair,
                tr.asarray(spline_packed_np, dtype=edge_dtype),
                lower=0,
                inv_step=inv_step_exact,
            ),
            (n_e, 2, m_ch),
        )
        rad4 = tr.take(rad, tr.asarray(l_map_sea, dtype="int64"), axis=1)
        ones_e = tr.reshape(tr.pow(r, 0), (n_e, 1))
        b4 = tr.concat([ones_e, g.edge_vec], axis=-1)
        msg = rad4 * tr.reshape(b4, (n_e, 4, 1))
        gr_t = tr.scatter_add(
            tr.zeros((n_a, 4, m_ch), dtype=edge_dtype), g.dst_idx, msg, axis=0
        )
        gr = tr.permute_dims(gr_t, (0, 2, 1))
        base_n = tr.take(tr.asarray(gr_base_np, dtype=edge_dtype), g.dst_type, axis=0)
        gr = gr + tr.concat(
            [
                tr.reshape(base_n, (n_a, m_ch, 1)),
                tr.zeros((n_a, m_ch, 3), dtype=edge_dtype),
            ],
            axis=2,
        )

        gr_lt = gr[:, :m_lt, :]
        desc = tr.reshape(
            tr.matmul(gr, tr.permute_dims(gr_lt, (0, 2, 1))), (n_a, m_ch * m_lt)
        )
        oh_n = tr.take(
            tr.asarray(np.eye(ntypes, dtype=edge_dtype), dtype=edge_dtype),
            g.dst_type,
            axis=0,
        )
        e_atom = None
        for ti in range(ntypes):
            h = desc
            layers = loaded.fit_nets[ti]
            for li, (w_np, b_np, idt_np) in enumerate(layers):
                z = tr.matmul(
                    h, tr.asarray(w_np.astype(edge_dtype), dtype=edge_dtype)
                ) + tr.asarray(b_np.astype(edge_dtype), dtype=edge_dtype)
                if li < len(layers) - 1:
                    z = tr.tanh(z)
                    z_s = (
                        z * tr.asarray(idt_np.astype(edge_dtype), dtype=edge_dtype)
                        if idt_np is not None
                        else z
                    )
                    in_dim, out_dim = int(w_np.shape[0]), int(w_np.shape[1])
                    if li > 0 and out_dim == in_dim:
                        h = h + z_s
                    elif li > 0 and out_dim == 2 * in_dim:
                        h = tr.concat([h, h], axis=-1) + z_s
                    else:
                        h = z_s
                else:
                    h = z
            e_ti = (tr.reshape(h, (n_a,)) + float(loaded.bias_atom_e[ti])) * float(
                loaded.out_std[ti]
            ) + float(loaded.out_bias[ti])
            term = e_ti * oh_n[:, ti]
            e_atom = term if e_atom is None else (e_atom + term)
        assert e_atom is not None
        return tr.sum(e_atom), e_atom

    return trace_edge_mlip(
        _sea_energy_fn,
        rcut=loaded.rcut,
        species=loaded.type_map,
        architecture=loaded.architecture,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        edge_dtype=edge_dtype,
        include_src_idx=False,
        training_level=loaded.training_level,
    )


# ============================================================================
# 2. Universal Graph-Path Tracer for Single-Task & Multi-Task DPA4 / DPA-4.5
# ============================================================================
def _resolve_shared_refs(
    obj: typing.Any, shared_dict: dict[str, typing.Any]
) -> typing.Any:
    """Recursively resolve string references to ``shared_dict`` in multi-task configs."""
    if isinstance(obj, str) and obj in shared_dict:
        return copy.deepcopy(shared_dict[obj])
    if isinstance(obj, dict):
        return {k: _resolve_shared_refs(v, shared_dict) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_shared_refs(v, shared_dict) for v in obj]
    return obj


def _select_multitask_head(
    model_dict: dict[str, typing.Any], head: str | None
) -> str:
    if head is not None:
        if head not in model_dict:
            raise KeyError(
                f"Multi-task head {head!r} not found in checkpoint; "
                f"available heads: {sorted(model_dict)}"
            )
        return head
    if len(model_dict) == 1:
        return next(iter(model_dict))
    for preferred in ("Default", "Omat24", "MP_traj_v024_alldata_mixu", "OMol25"):
        if preferred in model_dict:
            return preferred
    return min(model_dict)


@contextlib.contextmanager
def _patch_stable_sigmoid(tr: typing.Any) -> typing.Iterator[None]:
    """Replace ``1 / (1 + exp(-x))`` with overflow-free ``0.5 * (1 + tanh(0.5 * x))``."""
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
            mod.xp_sigmoid = _safe_sigmoid
    try:
        yield
    finally:
        for mod, fn in saved:
            mod.xp_sigmoid = fn


def _trace_dpmodel_edge_graph(
    loaded: typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    charge_spin: tuple[float, float] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace any ``call_graph``-capable ``deepmd.dpmodel`` (DPA4, DPA-4.5, etc.) into ``(N, E)`` TensorIR."""
    from generativeqc.mlip.array_api_trace import _DeferredIntGather
    from generativeqc.mlip.frontends.deepmd import (
        _patch_dpa4_helpers,
        _SymbolicEdgeIndex,
    )

    neighbor_graph_cls = importlib.import_module(
        "deepmd.dpmodel.utils.neighbor_graph"
    ).NeighborGraph

    desc_mod = loaded.dp_model.atomic_model.descriptor
    fit_mod = loaded.dp_model.atomic_model.fitting_net
    full_type_map = tuple(loaded.type_map)

    if species is not None:
        active_species = tuple(species)
        sel_idx = np.array(
            [full_type_map.index(s) for s in active_species], dtype=np.int64
        )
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
        chg_bin = round(cs_vals[0]) + int(loaded.charge_offset)
        spin_bin = round(cs_vals[1])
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

    def _dp_energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr = g.tracer
        n_a, n_e = g.n_atoms, g.n_edges
        assert g.src_idx is not None

        orig_take = tr.take

        def _chained_take(x: object, indices: object, /, *, axis: int | None = None):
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
        dummy_cs = tr.zeros((1, 2), dtype="float32") if has_cs else None

        tr.take = _chained_take
        try:
            with _patch_dpa4_helpers(tr, charge_idx_c, spin_idx_c), _patch_stable_sigmoid(tr):
                graph = neighbor_graph_cls(
                    edge_index=_SymbolicEdgeIndex(tr, g.src_idx, g.dst_idx),
                    edge_vec=g.edge_vec,
                    edge_mask=edge_mask,
                    n_node=np.array([n_a], dtype=np.int64),
                )
                gf = desc_mod.call_graph(graph, atype_full, charge_spin=dummy_cs)
                desc = gf.invariant if hasattr(gf, "invariant") else gf[0]
                site_energy = (
                    gf.site_energy
                    if hasattr(gf, "site_energy")
                    else (gf[2] if isinstance(gf, tuple) and len(gf) >= 3 else None)
                )
                fit = fit_mod.call(
                    tr.reshape(desc, (1, n_a, -1)),
                    tr.reshape(atype_full, (1, n_a)),
                )
        finally:
            tr.take = orig_take

        ener_atom = tr.reshape(fit["energy"], (n_a,))
        if site_energy is not None:
            ener_atom = tr.add(ener_atom, tr.reshape(site_energy, (n_a,)))
        out_bias_t = tr.asarray(active_out_bias, dtype="float64")
        atom_bias = tr.take(out_bias_t, g.dst_type, axis=0)
        atom_energy = tr.add(tr.astype(ener_atom, "float64"), atom_bias)
        total_energy = tr.sum(atom_energy, axis=0)
        return total_energy, atom_energy

    return trace_edge_mlip(
        _dp_energy_fn,
        rcut=loaded.rcut,
        species=active_species,
        architecture=loaded.architecture,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        edge_dtype=edge_dtype,
        include_src_idx=True,
        training_level=loaded.training_level,
    )


def _wrap_dpmodel_into_loaded(
    dp_model: typing.Any,
    *,
    architecture: str,
    training_level: str = "",
    torch_oracle: typing.Any | None = None,
) -> typing.Any:
    from generativeqc.mlip.frontends.deepmd import LoadedDpa4Model

    if hasattr(dp_model.atomic_model, "fold_vacuum_reference"):
        dp_model.atomic_model.fold_vacuum_reference()

    cs_emb = getattr(dp_model.atomic_model.descriptor, "charge_spin_embedding", None)
    charge_offset = 0
    max_chg = 0
    max_spin = 0
    if cs_emb is not None:
        d4_emb = importlib.import_module("deepmd.dpmodel.descriptor.dpa4_nn.embedding")
        charge_offset = int(d4_emb.CHARGE_OFFSET)
        max_chg = int(cs_emb.charge_embedding.adam_type_embedding.shape[0]) - 1
        max_spin = int(cs_emb.spin_embedding.adam_type_embedding.shape[0]) - 1

    return LoadedDpa4Model(
        architecture=architecture,
        dp_model=dp_model,
        type_map=tuple(dp_model.get_type_map()),
        rcut=float(dp_model.get_rcut()),
        charge_offset=charge_offset,
        max_charge_bin=max_chg,
        max_spin_bin=max_spin,
        training_level=training_level,
        torch_oracle=torch_oracle,
    )


def _dispatch_serialized_dpmodel_dict(
    model_dict: dict[str, typing.Any],
    *,
    species: typing.Sequence[str] | None,
    edge_dtype: str,
    tabulate_radial: bool,
    spline_step: float,
    differentiate_wrt: str,
    charge_spin: tuple[float, float] | None,
    trace_n_atoms: int,
    trace_n_edges: int,
    training_level: str = "",
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a serialized ``deepmd.dpmodel`` dictionary based on its descriptor type."""
    am = model_dict.get("atomic_model", model_dict)
    desc_dict = am.get("descriptor", {})
    desc_type = str(desc_dict.get("type", "")).lower()

    if desc_type == "se_e2_a":
        loaded_sea = _load_sea_from_dpmodel_dict(model_dict, spline_step=spline_step)
        if species is not None and tuple(species) != loaded_sea.type_map:
            raise ValueError(
                f"se_e2_a requires full checkpoint species order {loaded_sea.type_map!r}, "
                f"got {tuple(species)!r}"
            )
        return trace_sea_model(
            loaded_sea,
            edge_dtype=edge_dtype,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )

    dp_base_model = importlib.import_module("deepmd.dpmodel.model.base_model").BaseModel
    dp_model = dp_base_model.deserialize(model_dict)

    if desc_type == "dpa4c":
        from generativeqc.mlip.frontends.deepmd import trace_dpa4c_model

        loaded = _wrap_dpmodel_into_loaded(
            dp_model, architecture="dpa4c", training_level=training_level
        )
        traced = trace_dpa4c_model(
            loaded,
            species=species,
            tabulate_radial=tabulate_radial,
            spline_step=spline_step,
            differentiate_wrt=differentiate_wrt,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )
        active_sp = tuple(species) if species is not None else tuple(loaded.type_map)
        spec = MlipModelSpec(
            architecture="dpa4c",
            type_map=active_sp,
            rcut=loaded.rcut,
            training_level=loaded.training_level,
        )
        return traced, spec

    if desc_type in ("dpa4", "sezm") or hasattr(
        dp_model.atomic_model.descriptor, "call_graph"
    ):
        loaded = _wrap_dpmodel_into_loaded(
            dp_model,
            architecture=desc_type or "dpa4",
            training_level=training_level,
        )
        if differentiate_wrt == "coords":
            from generativeqc.mlip.frontends.deepmd import trace_dpa4_model

            return (
                trace_dpa4_model(
                    loaded,
                    trace_n_atoms=trace_n_atoms,
                    trace_n_edges=trace_n_edges,
                ),
                loaded,
            )
        return _trace_dpmodel_edge_graph(
            loaded,
            species=species,
            charge_spin=charge_spin,
            edge_dtype=edge_dtype,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )

    raise ValueError(f"Unsupported DeePMD descriptor type: {desc_type!r}")


def _is_torchscript_archive(path: Path) -> bool:
    if not zipfile.is_zipfile(path):
        return False
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return any(
                name.endswith(("/code/__torch__.py", "constants.pkl"))
                for name in zf.namelist()
            )
    except zipfile.BadZipFile:
        return False


# ============================================================================
# 3. Single Unified Public Entry Point (`frontend="deepmd"`)
# ============================================================================
def load_and_trace_deepmd(
    source: str | Path | dict[str, typing.Any],
    *,
    species: typing.Sequence[str] | None = None,
    head: str | None = None,
    edge_dtype: str = "float32",
    tabulate_radial: bool = True,
    spline_step: float = 0.01,
    differentiate_wrt: str = "edge_vec",
    charge_spin: tuple[float, float] | None = None,
    trust_checkpoint: bool = False,
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Auto-detect and trace any DeePMD-kit model into dynamic ``(N, E)`` TensorIR.

    Supports single-task and multi-task PyTorch ``.pt`` checkpoints (DPA4C, DPA4,
    DPA-4.5, ``se_e2_a``), frozen TorchScript ``.pth`` archives, serialized
    ``deepmd.dpmodel`` ``.dp`` / ``.json`` / ``.jax`` bundles, and in-memory
    serialized ``dpmodel`` dictionaries through a single interface.
    """
    if isinstance(source, dict):
        data = source["model"] if "model" in source and isinstance(source["model"], dict) else source
        return _dispatch_serialized_dpmodel_dict(
            data,
            species=species,
            edge_dtype=edge_dtype,
            tabulate_radial=tabulate_radial,
            spline_step=spline_step,
            differentiate_wrt=differentiate_wrt,
            charge_spin=charge_spin,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"DeePMD checkpoint not found: {path}")

    suf = path.suffix.lower()

    # 1. JAX / serialized dpmodel (.dp / .json / .yaml / .jax)
    if path.is_dir() or suf in (".dp", ".json", ".yaml", ".yml", ".jax"):
        if path.is_dir() or suf == ".jax":
            from generativeqc.mlip.frontends.deepmd import (
                load_dpa3_dpmodel,
                trace_dpa3_model,
            )

            loaded_d3 = load_dpa3_dpmodel(path)
            return trace_dpa3_model(loaded_d3), loaded_d3

        if suf == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
        else:
            dp_ser = importlib.import_module("deepmd.dpmodel.utils.serialization")
            raw = dp_ser.load_dp_model(str(path))
        model_dict = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        desc_type = str(
            model_dict.get("atomic_model", model_dict)
            .get("descriptor", {})
            .get("type", "")
        ).lower()
        if desc_type in ("dpa3", "se_repflow"):
            from generativeqc.mlip.frontends.deepmd import (
                load_dpa3_dpmodel,
                trace_dpa3_model,
            )

            loaded_d3 = load_dpa3_dpmodel(path)
            return trace_dpa3_model(loaded_d3), loaded_d3

        return _dispatch_serialized_dpmodel_dict(
            model_dict,
            species=species,
            edge_dtype=edge_dtype,
            tabulate_radial=tabulate_radial,
            spline_step=spline_step,
            differentiate_wrt=differentiate_wrt,
            charge_spin=charge_spin,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )

    # 2. Frozen TorchScript archive (.pth / exported script module)
    if _is_torchscript_archive(path):
        loaded_sea = _load_sea_torchscript(path, spline_step=spline_step)
        if species is not None and tuple(species) != loaded_sea.type_map:
            raise ValueError(
                f"se_e2_a requires full checkpoint species order {loaded_sea.type_map!r}, "
                f"got {tuple(species)!r}"
            )
        return trace_sea_model(
            loaded_sea,
            edge_dtype=edge_dtype,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )

    # 3. PyTorch state-dict checkpoint (.pt / .pth): single-task or multi-task
    torch = importlib.import_module("torch")
    try:
        ckpt = torch.load(
            str(path), map_location="cpu", weights_only=not trust_checkpoint
        )
    except (pickle.UnpicklingError, RuntimeError) as exc:
        if not trust_checkpoint:
            raise RuntimeError(
                f"Restricted checkpoint loading (weights_only=True) failed for {path}. "
                "If this trusted checkpoint uses legacy pickle globals (e.g. multi-task "
                "DPA-4.5 configs), pass trust_checkpoint=True."
            ) from exc
        raise

    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(f"Unrecognized DeePMD checkpoint layout in {path}")

    state_dict = ckpt["model"]
    extra = state_dict.get("_extra_state", {})
    raw_params = extra.get("model_params")
    if not isinstance(raw_params, dict):
        raise TypeError(f"Checkpoint {path} is missing dict model._extra_state.model_params")

    if "model_dict" in raw_params:
        branch = _select_multitask_head(raw_params["model_dict"], head)
        shared_dict = raw_params.get("shared_dict", {})
        head_params = _resolve_shared_refs(raw_params["model_dict"][branch], shared_dict)
        prefix = f"model.{branch}."
        training_level = f"DeePMD multi-task ({branch})"
    else:
        head_params = copy.deepcopy(raw_params)
        prefix = "model.Default."
        training_level = "DeePMD"

    desc_type = str(head_params.get("descriptor", {}).get("type", "")).lower()

    # Fast native path for single-task DPA4C checkpoints via GenerativeQC's DPA4C bridge.
    if "model_dict" not in raw_params and desc_type == "dpa4c":
        from generativeqc.mlip.frontends.deepmd import _frontend_load_dpa4c

        return _frontend_load_dpa4c(
            path,
            species=species,
            tabulate_radial=tabulate_radial,
            spline_step=spline_step,
            differentiate_wrt=differentiate_wrt,
            trust_checkpoint=trust_checkpoint,
        )

    clean_sd = {
        k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)
    }
    if not clean_sd:
        raise RuntimeError(f"No state_dict keys found with prefix {prefix!r} in {path}")

    # Instantiate through pt_expt (DPA4C / DPA-4.5) or classic deepmd.pt (DPA4 / SeA / DPA3)
    m_pt = None
    if desc_type in ("dpa4c",) or "model_dict" in raw_params:
        try:
            importlib.import_module("deepmd.pt_expt")
            pt_expt_get_model = importlib.import_module("deepmd.pt_expt.model").get_model
            m_pt = pt_expt_get_model(head_params)
        except (ImportError, KeyError, TypeError, ValueError, RuntimeError):
            m_pt = None
    if m_pt is None:
        pt_get_model = importlib.import_module("deepmd.pt.model.model").get_model
        m_pt = pt_get_model(head_params)

    missing, unexpected = m_pt.load_state_dict(clean_sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"DeePMD state_dict mismatch ({prefix}): missing={missing}, unexpected={unexpected}"
        )
    m_pt.eval()
    serialized = m_pt.serialize()

    # Classic deepmd.pt DPA4 serialize() wraps atomic_model under {"atomic_model": ...}
    if desc_type in ("dpa4", "sezm") and "atomic_model" in serialized and "@class" not in serialized:
        am = serialized["atomic_model"]
        vars_clean = {
            k: v
            for k, v in am.get("@variables", {}).items()
            if k in ("bias_atom_e", "out_bias", "out_std")
        }
        dm4 = importlib.import_module("deepmd.dpmodel.model.dpa4_model")
        dp_model = dm4.DPA4EnergyModel.deserialize(
            {
                "@class": "Model",
                "type": "standard",
                "type_map": am["type_map"],
                "descriptor": am["descriptor"],
                "fitting": am["fitting"],
                "atom_exclude_types": am.get("atom_exclude_types", []),
                "pair_exclude_types": am.get("pair_exclude_types", []),
                "rcond": am.get("rcond", None),
                "preset_out_bias": am.get("preset_out_bias", None),
                "@variables": vars_clean,
                "@version": 2,
            }
        )
        loaded = _wrap_dpmodel_into_loaded(
            dp_model, architecture="dpa4", training_level=training_level
        )
        if differentiate_wrt == "coords":
            from generativeqc.mlip.frontends.deepmd import trace_dpa4_model

            return (
                trace_dpa4_model(
                    loaded,
                    trace_n_atoms=trace_n_atoms,
                    trace_n_edges=trace_n_edges,
                ),
                loaded,
            )
        return _trace_dpmodel_edge_graph(
            loaded,
            species=species,
            charge_spin=charge_spin,
            edge_dtype=edge_dtype,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )

    return _dispatch_serialized_dpmodel_dict(
        serialized,
        species=species,
        edge_dtype=edge_dtype,
        tabulate_radial=tabulate_radial,
        spline_step=spline_step,
        differentiate_wrt=differentiate_wrt,
        charge_spin=charge_spin,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        training_level=training_level,
    )
