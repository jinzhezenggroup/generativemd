"""Universal DeePMD-kit Array-API frontend for GenerativeMD (``frontend="deepmd"``).

Provides a **single universal interface** (:func:`load_and_trace_deepmd`) that
auto-detects and traces **every** ``deepmd-kit`` energy model architecture into
dynamic TensorIR without separate per-architecture modules or manual ``flavor``
flags:

  - **Two-body embeddings** (``se_e2_a``/``se_a``, ``se_e2_r``/``se_r``) with
    **any** activation function (``tanh``, ``gelu``, ``gelu_tf``, ``silu``,
    ``silut``, ``relu``, ``relu6``, ``softplus``, ``sigmoid``, ``none``):
    tabulates all ``(t_i, t_j)`` filter MLPs via FP64 4th-order Richardson
    derivatives into a shifted-grid 1D C1 Hermite cubic spline (``csr=1``).
  - **Three-body angular embeddings** (``se_e3``/``se_a_3be``/``se_at``,
    ``se_e3_tebd``) on dynamic ``(N, E, P)`` same-center edge-pair graphs.
  - **Attention & graph descriptors**: ``dpa1`` (``se_atten``, ``se_atten_v2``,
    any ``attn_layer >= 0``, ``concat``/``strip``), ``dpa2`` (``repinit`` +
    ``repformers``), ``dpa3`` (``se_repflow``), ``dpa4`` / ``sezm`` (including
    multi-task DPA-4.5 & DPA-4.6), and ``dpa4c`` (radial-tabulated multi-block).
  - **Hybrid descriptors** (``hybrid`` / ``DescrptHybrid``): recursively
    composes arbitrary sub-descriptors on the shared edge graph with per-branch
    cutoff masking.
  - **Pairwise tabulated & composite atomic models**: ``pairtab``
    (``PairTabAtomicModel``, ``csr=1``), ``linear`` / ``linear_ener``
    (``LinearEnergyAtomicModel``), and ``zbl`` (``DPZBLLinearEnergyAtomicModel``,
    exact softmin switching between DP and ZBL on the edge graph).
  - **All checkpoint formats**: PyTorch ``.pt`` (single-task & multi-task
    ``model_dict``/``shared_dict``), frozen TorchScript ``.pth``, serialized
    ``.dp`` / ``.json`` / ``.yaml`` / ``.jax``, in-memory serialized ``dict``,
    and live ``deepmd.dpmodel`` ``BaseModel`` instances.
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
from generativeqc.mlip.array_api_trace import (
    _TRACE_PATCH_LOCK,
    ArrayApiTracer,
    TracedMlipProgram,
    _DeferredIntGather,
)
from generativeqc.mlip.spec import EdgeGraphInputs, MlipModelSpec, trace_edge_mlip
from generativeqc_compiler.array_api.array import SymbolicArray


# ============================================================================
# 1. Generic Activation Helpers & Pure-NumPy 1D Hermite Spline Builders
# ============================================================================
def _eval_np_activation(x: np.ndarray, act_name: str) -> np.ndarray:
    """Evaluate any DeePMD-kit activation function in FP64 NumPy."""
    low = act_name.strip().lower()
    if low == "tanh":
        return np.tanh(x)
    if low == "relu":
        return np.maximum(x, 0.0)
    if low == "relu6":
        return np.clip(x, 0.0, 6.0)
    if low in ("gelu", "gelu_tf"):
        return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))
    if low == "sigmoid":
        xc = np.clip(x, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-xc))
    if low == "softplus":
        return np.logaddexp(0.0, x)
    if low == "silu":
        xc = np.clip(x, -500.0, 500.0)
        return x / (1.0 + np.exp(-xc))
    if low.startswith(("silut", "custom_silu")):
        threshold = float(low.split(":")[-1]) if ":" in low else 3.0
        sig_t = 1.0 / (1.0 + math.exp(-threshold))
        slope = sig_t + threshold * sig_t * (1.0 - sig_t)
        const = threshold * sig_t
        xc = np.clip(x, -500.0, 500.0)
        return np.where(
            x < threshold,
            x / (1.0 + np.exp(-xc)),
            np.tanh(slope * (x - threshold)) + const,
        )
    if low in ("none", "linear", ""):
        return x
    raise NotImplementedError(f"Unsupported DeePMD activation function: {act_name!r}")


def _eval_traced_activation(
    tr: ArrayApiTracer, x: SymbolicArray, act_name: str
) -> SymbolicArray:
    """Evaluate any DeePMD-kit activation function in ArrayApiTracer TensorIR."""
    from generativeqc.mlip.frontends.deepmd import (
        _make_stable_silut,
        _stable_tracer_sigmoid,
    )

    low = act_name.strip().lower()
    if low == "tanh":
        return tr.tanh(x)
    if low == "relu":
        return tr.where(x > 0.0, x, 0.0)
    if low == "relu6":
        return tr.clip(x, 0.0, 6.0)
    if low in ("gelu", "gelu_tf"):
        c = math.sqrt(2.0 / math.pi)
        return 0.5 * x * (1.0 + tr.tanh(c * (x + 0.044715 * x * x * x)))
    if low == "sigmoid":
        return _stable_tracer_sigmoid(tr, x)
    if low == "softplus":
        # Overflow-free softplus: max(x, 0) + log1p(exp(-|x|))
        return tr.maximum(x, 0.0) + tr.log1p(tr.exp(-tr.abs(x)))
    if low == "silu":
        return x * _stable_tracer_sigmoid(tr, x)
    if low.startswith(("silut", "custom_silu")):
        return typing.cast("SymbolicArray", _make_stable_silut(tr, low)(x))
    if low in ("none", "linear", ""):
        return x
    raise NotImplementedError(f"Unsupported DeePMD activation function: {act_name!r}")


def _eval_mlp_np(
    x: np.ndarray,
    layers: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    act_name: str,
) -> np.ndarray:
    """Evaluate a DeePMD residual EmbeddingNet MLP in FP64 NumPy for any activation."""
    h = np.asarray(x, dtype=np.float64)
    for idx, (w_mat, b_vec, idt) in enumerate(layers):
        u = h @ w_mat + b_vec
        z = _eval_np_activation(u, act_name)
        z_s = z * idt if idt is not None else z
        if (idx > 0 or idt is not None) and z.shape[-1] == h.shape[-1]:
            h = h + z_s
        elif (idx > 0 or idt is not None) and z.shape[-1] == 2 * h.shape[-1]:
            h = np.concatenate([h, h], axis=-1) + z_s
        else:
            h = z_s
    return h


def _richardson_deriv_1d(
    fn: typing.Callable[[np.ndarray], np.ndarray],
    r: np.ndarray,
    *,
    h: float = 1e-4,
    r_lo: float = 1e-4,
) -> np.ndarray:
    """4th-order central Richardson derivative wrt 1D radius ``r`` (exact to ~1e-12)."""
    r_c = np.maximum(r, r_lo + 2.0 * h)
    fp1 = fn(r_c + h)
    fm1 = fn(r_c - h)
    fp2 = fn(r_c + 2.0 * h)
    fm2 = fn(r_c - 2.0 * h)
    return (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h)


def _pack_hermite_1d(
    y: np.ndarray, dy: np.ndarray, h_grid: float
) -> np.ndarray:
    """Build ``(n_int, C, 4)`` C1 cubic Hermite spline coefficients from grid values & slopes."""
    y0, y1 = y[:-1], y[1:]
    d0, d1 = dy[:-1] * h_grid, dy[1:] * h_grid
    a0 = y0
    a1 = d0
    a2 = 3.0 * (y1 - y0) - (2.0 * d0 + d1)
    a3 = 2.0 * (y0 - y1) + (d0 + d1)
    return np.stack([a0, a1, a2, a3], axis=-1)


def _smooth_switch_np(r: np.ndarray, rcut_smth: float, rcut: float) -> np.ndarray:
    span = max(rcut - rcut_smth, 1e-12)
    u = np.clip((r - rcut_smth) / span, 0.0, 1.0)
    return np.where(r < rcut, u * u * u * (-6.0 * u * u + 15.0 * u - 10.0) + 1.0, 0.0)


def _extract_embedding_layers_np(net: typing.Any) -> list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    layers: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
    for lyr in net.layers:
        w = np.asarray(lyr.w, dtype=np.float64)
        b = np.asarray(lyr.b, dtype=np.float64).reshape(-1) if lyr.b is not None else np.zeros(w.shape[1], dtype=np.float64)
        idt = np.asarray(lyr.idt, dtype=np.float64).reshape(-1) if getattr(lyr, "idt", None) is not None else None
        layers.append((w, b, idt))
    return layers


# ============================================================================
# 2. Standalone TorchScript `.pth` Loader for `se_e2_a`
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
    fit_activation: str = "tanh"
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


def _build_sea_spline_tables(
    *,
    ntypes: int,
    sel: list[int],
    rcut: float,
    rcut_smth: float,
    env_protection: float,
    m_ch: int,
    type_one_side: bool,
    act_name: str,
    mean_blk: np.ndarray,
    std_blk: np.ndarray,
    filter_nets: list[list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]],
    exclude_pairs: set[tuple[int, int]],
    spline_step: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Pack all ``(t_i, t_j)`` ``se_e2_a`` radial curves into a 1D C1 Hermite spline."""
    n_sel = sum(sel)
    n_int_pair = math.ceil(rcut / spline_step) + 3
    r_stride = n_int_pair * spline_step
    n_int = round(r_stride / spline_step)
    grid = np.linspace(0.0, r_stride, n_int + 1, dtype=np.float64)
    h_grid = r_stride / n_int

    gr_base = np.zeros((ntypes, m_ch), dtype=np.float64)
    pair_splines: list[np.ndarray] = []

    for ti in range(ntypes):
        for tj in range(ntypes):
            excluded = (ti, tj) in exclude_pairs or (tj, ti) in exclude_pairs
            # DescrptSeA indexes two-side embeddings as (neighbor_type, center_type).
            net_idx = tj if type_one_side else (tj * ntypes + ti)
            fnet = filter_nets[net_idx]
            s_pad = -mean_blk[ti, tj, 0] / std_blk[ti, tj, 0]
            g_pad = _eval_mlp_np(np.array([[s_pad]], dtype=np.float64), fnet, act_name)
            pad_p = g_pad[0] * s_pad
            if not excluded:
                gr_base[ti] += (sel[tj] / float(n_sel)) * pad_p

            if excluded:
                y = np.zeros((grid.shape[0], 2 * m_ch), dtype=np.float64)
                dy = np.zeros_like(y)
            else:
                def _eval_pair(
                    r_in: np.ndarray,
                    _m0: float = float(mean_blk[ti, tj, 0]),
                    _s0: float = float(std_blk[ti, tj, 0]),
                    _s1: float = float(std_blk[ti, tj, 1]),
                    _fnet: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = fnet,
                    _pad_p: np.ndarray = pad_p,
                ) -> np.ndarray:
                    r_safe = np.maximum(r_in, 1e-4)
                    w = _smooth_switch_np(r_in, rcut_smth, rcut)
                    denom = r_safe + env_protection
                    s = w / denom
                    s_norm = (s - _m0) / _s0
                    g_out = _eval_mlp_np(s_norm[:, None], _fnet, act_name)
                    delta_f0 = (g_out * s_norm[:, None] - _pad_p[None, :]) / float(n_sel)
                    # EnvMat sets rr[:, 1:4] = (w * diff / (r + prot)^2 - davg[1:4]) / dstd[1:4]
                    scale1 = w / (denom * denom * _s1)
                    f1 = (g_out * scale1[:, None]) / float(n_sel)
                    return np.concatenate([delta_f0, f1], axis=-1)

                y = _eval_pair(grid)
                dy = _richardson_deriv_1d(_eval_pair, grid, h=min(1e-4, 0.1 * spline_step))
                # Zero slope & value strictly at/past rcut so spline tail is exact zero.
                beyond = grid >= rcut
                y[beyond] = 0.0
                dy[beyond] = 0.0
                if not np.all(np.isfinite(y[0])) or not np.all(np.isfinite(dy[0])):
                    y[0] = y[1]
                    dy[0] = 0.0

            pair_splines.append(_pack_hermite_1d(y, dy, h_grid))

    spline_packed = np.ascontiguousarray(np.concatenate(pair_splines, axis=0))
    return spline_packed, gr_base, r_stride


def _build_ser_spline_tables(
    *,
    ntypes: int,
    sel: list[int],
    rcut: float,
    rcut_smth: float,
    env_protection: float,
    m_ch: int,
    act_name: str,
    mean_blk: np.ndarray,
    std_blk: np.ndarray,
    filter_nets: list[list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]],
    exclude_pairs: set[tuple[int, int]],
    spline_step: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Pack all ``(t_i, t_j)`` ``se_e2_r`` radial curves into a 1D C1 Hermite spline."""
    n_sel = sum(sel)
    n_int_pair = math.ceil(rcut / spline_step) + 3
    r_stride = n_int_pair * spline_step
    n_int = round(r_stride / spline_step)
    grid = np.linspace(0.0, r_stride, n_int + 1, dtype=np.float64)
    h_grid = r_stride / n_int

    gr_base = np.zeros((ntypes, m_ch), dtype=np.float64)
    pair_splines: list[np.ndarray] = []

    for ti in range(ntypes):
        for tj in range(ntypes):
            excluded = (ti, tj) in exclude_pairs or (tj, ti) in exclude_pairs
            fnet = filter_nets[tj]
            s_pad = -mean_blk[ti, tj, 0] / std_blk[ti, tj, 0]
            g_pad = _eval_mlp_np(np.array([[s_pad]], dtype=np.float64), fnet, act_name)[0]
            if not excluded:
                gr_base[ti] += (sel[tj] / float(n_sel)) * g_pad

            if excluded:
                y = np.zeros((grid.shape[0], m_ch), dtype=np.float64)
                dy = np.zeros_like(y)
            else:
                def _eval_pair(
                    r_in: np.ndarray,
                    _m0: float = float(mean_blk[ti, tj, 0]),
                    _s0: float = float(std_blk[ti, tj, 0]),
                    _fnet: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = fnet,
                    _g_pad: np.ndarray = g_pad,
                ) -> np.ndarray:
                    r_safe = np.maximum(r_in, 1e-4)
                    w = _smooth_switch_np(r_in, rcut_smth, rcut)
                    s = w / (r_safe + env_protection)
                    s_norm = (s - _m0) / _s0
                    g_out = _eval_mlp_np(s_norm[:, None], _fnet, act_name)
                    return (g_out - _g_pad[None, :]) / float(n_sel)

                y = _eval_pair(grid)
                dy = _richardson_deriv_1d(_eval_pair, grid, h=min(1e-4, 0.1 * spline_step))
                beyond = grid >= rcut
                y[beyond] = 0.0
                dy[beyond] = 0.0
                if not np.all(np.isfinite(y[0])) or not np.all(np.isfinite(dy[0])):
                    y[0] = y[1]
                    dy[0] = 0.0

            pair_splines.append(_pack_hermite_1d(y, dy, h_grid))

    spline_packed = np.ascontiguousarray(np.concatenate(pair_splines, axis=0))
    return spline_packed, gr_base, r_stride


def _load_sea_torchscript(
    pth_path: Path, *, spline_step: float = 0.01
) -> LoadedSeaModel:
    """Load a frozen DeePMD-kit ``se_e2_a`` TorchScript ``.pth`` archive."""
    torch = importlib.import_module("torch")
    m = torch.jit.load(str(pth_path), map_location="cpu")
    model_def = json.loads(m.get_model_def_script())
    desc = model_def.get("descriptor", {})
    if str(desc.get("type", "")).lower() not in ("se_e2_a", "se_a"):
        raise ValueError(
            f"Unsupported TorchScript DeePMD descriptor {desc.get('type')!r} in {pth_path}"
        )
    desc_act = str(desc.get("activation_function", "tanh")).lower()
    fit_act = str(
        model_def.get("fitting_net", {}).get("activation_function", "tanh")
    ).lower()

    sd = m.state_dict()
    type_map = tuple(str(s) for s in model_def["type_map"])
    ntypes = len(type_map)
    sel = [int(v) for v in desc["sel"]]
    rcut = float(desc["rcut"])
    rcut_smth = float(desc["rcut_smth"])
    env_protection = float(desc.get("env_protection", 0.0))
    m_ch = int(desc["neuron"][-1])
    axis_neuron = int(desc["axis_neuron"])
    type_one_side = bool(desc.get("type_one_side", True))
    exclude_pairs = {
        (int(p[0]), int(p[1])) for p in desc.get("exclude_types", [])
    }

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

    spline_packed, gr_base, r_stride = _build_sea_spline_tables(
        ntypes=ntypes,
        sel=sel,
        rcut=rcut,
        rcut_smth=rcut_smth,
        env_protection=env_protection,
        m_ch=m_ch,
        type_one_side=type_one_side,
        act_name=desc_act,
        mean_blk=mean_blk,
        std_blk=std_blk,
        filter_nets=filter_nets,
        exclude_pairs=exclude_pairs,
        spline_step=spline_step,
    )
    return LoadedSeaModel(
        architecture="deepmd_se_e2_a",
        type_map=type_map,
        rcut=rcut,
        training_level="DeePMD SeA (se_e2_a)",
        spline_packed=spline_packed,
        gr_base=gr_base,
        fit_nets=tuple(fit_nets),
        fit_activation=fit_act,
        bias_atom_e=bias_atom_e,
        out_bias=out_bias,
        out_std=out_std,
        m_channels=m_ch,
        axis_neuron=axis_neuron,
        spline_step=spline_step,
        r_stride=r_stride,
    )


def trace_sea_model(
    loaded: LoadedSeaModel,
    *,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a loaded DeePMD ``se_e2_a`` TorchScript model through pure Array API."""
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
                    z = _eval_traced_activation(tr, z, loaded.fit_activation)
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
# 3. Universal DeepMD Graph Patch Context (DPA1 / DPA2 / DPA3 / DPA4 / Hybrid)
# ============================================================================
@contextlib.contextmanager
def _patch_deepmd_graph_helpers(
    tracer: ArrayApiTracer,
    *,
    pair_q: SymbolicArray | None = None,
    pair_k: SymbolicArray | None = None,
    charge_idx: SymbolicArray | None = None,
    spin_idx: SymbolicArray | None = None,
) -> typing.Iterator[None]:
    """Patch DeePMD Array-API graph helpers for universal symbolic TensorIR tracing."""
    from generativeqc.mlip.frontends.deepmd import (
        _make_stable_silut,
        _patch_dpa4_helpers,
        _stable_tracer_sigmoid,
    )

    for mod_name in (
        "deepmd.dpmodel.utils.neighbor_graph",
        "deepmd.dpmodel.utils.neighbor_graph.segment",
        "deepmd.dpmodel.utils.neighbor_graph.graph",
        "deepmd.dpmodel.utils.network",
        "deepmd.dpmodel.descriptor.dpa1",
        "deepmd.dpmodel.descriptor.dpa2",
        "deepmd.dpmodel.descriptor.repformers",
        "deepmd.dpmodel.descriptor.repflows",
    ):
        try:
            importlib.import_module(mod_name)
        except ImportError:
            pass

    with _TRACE_PATCH_LOCK, _patch_dpa4_helpers(tracer, charge_idx, spin_idx):
        saved: list[tuple[object, str, object]] = []
        orig_ge = SymbolicArray.__ge__
        orig_lt = SymbolicArray.__lt__
        orig_where = tracer.where

        def _ge_int64(self_arr: SymbolicArray, other: object) -> SymbolicArray:
            if (
                self_arr.dtype == "int64"
                and isinstance(other, (int, np.integer))
                and int(other) == 0
            ):
                # Carry-all edge-graph node/edge atom types are always valid (>= 0).
                return tracer.ones(self_arr.shape, dtype="bool")
            return orig_ge(self_arr, other)

        def _lt_int64(self_arr: SymbolicArray, other: object) -> SymbolicArray:
            if (
                self_arr.dtype == "int64"
                and isinstance(other, (int, np.integer))
                and int(other) == 0
            ):
                return tracer.zeros(self_arr.shape, dtype="bool")
            return orig_lt(self_arr, other)

        def _where_int64(cond: object, x1: object, x2: object) -> typing.Any:
            if isinstance(x1, (SymbolicArray, _DeferredIntGather)) and x1.dtype == "int64":
                return x1
            return orig_where(cond, x1, x2)

        saved.append((SymbolicArray, "__ge__", orig_ge))
        saved.append((SymbolicArray, "__lt__", orig_lt))
        saved.append((_DeferredIntGather, "__ge__", getattr(_DeferredIntGather, "__ge__", None)))
        saved.append((_DeferredIntGather, "__lt__", getattr(_DeferredIntGather, "__lt__", None)))
        saved.append((tracer, "where", orig_where))
        SymbolicArray.__ge__ = _ge_int64  # type: ignore[method-assign]
        SymbolicArray.__lt__ = _lt_int64  # type: ignore[method-assign]
        _DeferredIntGather.__ge__ = _ge_int64  # type: ignore[method-assign]
        _DeferredIntGather.__lt__ = _lt_int64  # type: ignore[method-assign]
        tracer.where = _where_int64  # type: ignore[method-assign]

        def _center_edge_pairs_traced(
            dst: object,
            edge_mask: object,
            n_total: int,
            *,
            include_self: bool = True,
            ordered: bool = True,
            static_nnei: int | None = None,
        ) -> tuple[SymbolicArray, SymbolicArray, SymbolicArray]:
            del dst, n_total, include_self, ordered, static_nnei
            if pair_q is None or pair_k is None:
                raise RuntimeError(
                    "center_edge_pairs invoked on a graph traced without include_edge_pairs=True"
                )
            em = tracer._as_vibe(edge_mask, dtype="bool")
            pm = tracer.logical_and(
                tracer.take(em, pair_q, axis=0),
                tracer.take(em, pair_k, axis=0),
            )
            return pair_q, pair_k, pm

        def _segment_softmax_traced(
            data: object,
            segment_ids: object,
            num_segments: int,
            mask: object | None = None,
            phantom_count: object | None = None,
            phantom_logit: float = 0.0,
            slot_weight: object | None = None,
        ) -> SymbolicArray:
            del slot_weight
            d = tracer._as_vibe(data)
            seg_ids = tracer._as_vibe(segment_ids, dtype="int64")
            neg_inf = -1.0e30 if d.dtype == "float32" else -1.0e300
            if mask is not None:
                m_bool = tracer._as_vibe(mask, dtype="bool")
                m_b = tracer.reshape(m_bool, m_bool.shape + (1,) * (d.ndim - 1))
                data_for_max = tracer.where(m_b, d, neg_inf)
            else:
                m_b = None
                data_for_max = d

            init_max = tracer.full(
                (num_segments, *d.shape[1:]), neg_inf, dtype=d.dtype
            )
            seg_max = tracer.scatter_max(init_max, seg_ids, data_for_max, axis=0)
            ph_b: SymbolicArray | None = None
            if phantom_count is not None:
                ph_raw = tracer._as_vibe(phantom_count, dtype=d.dtype)
                ph_b = tracer.reshape(
                    ph_raw, ph_raw.shape + (1,) * (seg_max.ndim - 1)
                )
                seg_max = tracer.where(
                    ph_b > 0.0,
                    tracer.maximum(seg_max, float(phantom_logit)),
                    seg_max,
                )
            # Softmax is invariant to per-segment max shift -> exact stop_gradient.
            seg_max = tracer.stop_gradient(
                tracer.where(tracer.isinf(seg_max), 0.0, seg_max)
            )
            shifted = data_for_max - tracer.take(seg_max, seg_ids, axis=0)
            ex = tracer.exp(shifted)
            if m_b is not None:
                ex = ex * tracer.astype(m_b, ex.dtype)

            denom = tracer.scatter_add(
                tracer.zeros((num_segments, *d.shape[1:]), dtype=ex.dtype),
                seg_ids,
                ex,
                axis=0,
            )
            if ph_b is not None:
                ph_arg = tracer.minimum(float(phantom_logit) - seg_max, 80.0)
                ph_term = tracer.exp(ph_arg)
                denom = denom + ph_b * ph_term
            safe_denom = tracer.where(denom > 1e-30, denom, 1.0)
            out = ex / tracer.take(safe_denom, seg_ids, axis=0)
            valid_seg = tracer.take(denom > 1e-30, seg_ids, axis=0)
            return tracer.where(valid_seg, out, 0.0)

        def _xp_sig_traced(x: object) -> object:
            if isinstance(x, SymbolicArray):
                return _stable_tracer_sigmoid(tracer, x)
            xc = np.clip(np.asarray(x, dtype=np.float64), -500.0, 500.0)
            return 1.0 / (1.0 + np.exp(-xc))

        net_mod = sys.modules.get("deepmd.dpmodel.utils.network")
        orig_get_act = getattr(net_mod, "get_activation_fn", None)
        silut_cache: dict[str, typing.Callable[[object], object]] = {}

        def _get_act_traced(name: str) -> typing.Callable[[object], object]:
            low = name.strip().lower()
            if low.startswith(("silut", "custom_silu")):
                if low not in silut_cache:
                    silut_cache[low] = _make_stable_silut(tracer, low)
                return silut_cache[low]
            assert orig_get_act is not None
            return orig_get_act(name)

        patch_map: list[tuple[str, object]] = [
            ("center_edge_pairs", _center_edge_pairs_traced),
            ("segment_softmax", _segment_softmax_traced),
            ("xp_sig", _xp_sig_traced),
        ]
        if orig_get_act is not None:
            patch_map.append(("get_activation_fn", _get_act_traced))

        for mod_name, mod in list(sys.modules.items()):
            if mod is None or not mod_name.startswith("deepmd.dpmodel"):
                continue
            for attr, fn in patch_map:
                if hasattr(mod, attr):
                    saved.append((mod, attr, getattr(mod, attr)))
                    setattr(mod, attr, fn)

        try:
            yield
        finally:
            for obj, attr, val in reversed(saved):
                if val is None and hasattr(obj, attr):
                    delattr(obj, attr)
                elif val is not None:
                    setattr(obj, attr, val)


# ============================================================================
# 4. Universal Edge-Graph Evaluators for ALL DeePMD Descriptors & AtomicModels
# ============================================================================
def _descriptor_graph_requirements(desc: typing.Any) -> tuple[bool, bool]:
    """Return ``(needs_src_idx, needs_edge_pairs)`` for any ``deepmd.dpmodel`` descriptor."""
    cls_name = type(desc).__name__
    if cls_name == "DescrptHybrid":
        reqs = [_descriptor_graph_requirements(c) for c in desc.descrpt_list]
        return any(r[0] for r in reqs), any(r[1] for r in reqs)
    if cls_name in ("DescrptSeA", "DescrptSeR"):
        return False, False
    if cls_name in ("DescrptSeT", "DescrptSeTTebd"):
        return False, True
    if hasattr(desc, "se_atten"):
        attn_layer = int(getattr(desc.se_atten, "attn_layer", 0))
        return True, attn_layer > 0
    if cls_name == "DescrptDPA2":
        needs_pairs = int(getattr(desc.repinit, "attn_layer", 0)) > 0
        if getattr(desc, "repformers", None) is not None:
            for lyr in getattr(desc.repformers, "layers", ()):
                if getattr(lyr, "update_g2_has_attn", False) or getattr(
                    lyr, "update_h2", False
                ):
                    needs_pairs = True
        return True, needs_pairs
    if cls_name == "DescrptDPA3":
        return True, True
    if cls_name == "DescrptDPA4C":
        return int(getattr(desc, "n_blocks", 1)) > 1, False
    if cls_name == "DescrptDPA4" or hasattr(desc, "call_graph"):
        return True, False
    raise ValueError(f"Unsupported DeePMD descriptor class: {cls_name!r}")


def _atomic_model_graph_requirements(am: typing.Any) -> tuple[bool, bool]:
    """Return ``(needs_src_idx, needs_edge_pairs)`` for any ``deepmd.dpmodel`` atomic model."""
    cls_name = type(am).__name__
    if cls_name == "PairTabAtomicModel":
        return False, False
    if hasattr(am, "models") and isinstance(am.models, (list, tuple)):
        reqs = [_atomic_model_graph_requirements(m) for m in am.models]
        return any(r[0] for r in reqs), any(r[1] for r in reqs)
    if hasattr(am, "descriptor"):
        return _descriptor_graph_requirements(am.descriptor)
    raise ValueError(f"Unsupported DeePMD atomic model class: {cls_name!r}")


def _eval_sea_descriptor_edge_graph(
    desc: typing.Any,
    g: EdgeGraphInputs,
    atype_full: SymbolicArray | _DeferredIntGather,
    atype_e_dst: SymbolicArray | _DeferredIntGather,
    atype_e_src: SymbolicArray | _DeferredIntGather,
    *,
    r_e: SymbolicArray,
    edge_mask_e: SymbolicArray | None,
    edge_dtype: str,
    spline_step: float,
) -> SymbolicArray:
    """Evaluate ``DescrptSeA`` via 1D C1 Hermite cubic spline (``csr=1`` when standalone)."""
    tr = g.tracer
    n_a, n_e = g.n_atoms, g.n_edges
    ntypes = int(desc.ntypes)
    sel = [int(v) for v in desc.sel]
    rcut = float(desc.rcut)
    rcut_smth = float(desc.rcut_smth)
    env_protection = float(getattr(desc, "env_protection", 0.0))
    m_ch = int(desc.neuron[-1])
    m_lt = int(desc.axis_neuron)
    type_one_side = bool(desc.type_one_side)
    act_name = str(desc.activation_function)
    exclude_pairs = {
        (int(p[0]), int(p[1])) for p in getattr(desc, "exclude_types", ())
    }

    mean_all = np.asarray(desc.davg, dtype=np.float64)
    std_all = np.asarray(desc.dstd, dtype=np.float64)
    mean_blk = np.zeros((ntypes, ntypes, 4), dtype=np.float64)
    std_blk = np.zeros((ntypes, ntypes, 4), dtype=np.float64)
    off = 0
    for tj, cnt in enumerate(sel):
        mean_blk[:, tj, :] = mean_all[:, off, :]
        std_blk[:, tj, :] = std_all[:, off, :]
        off += cnt

    n_fnets = ntypes if type_one_side else ntypes * ntypes
    filter_nets = [
        _extract_embedding_layers_np(desc.embeddings[i]) for i in range(n_fnets)
    ]
    spline_packed, gr_base, r_stride = _build_sea_spline_tables(
        ntypes=ntypes,
        sel=sel,
        rcut=rcut,
        rcut_smth=rcut_smth,
        env_protection=env_protection,
        m_ch=m_ch,
        type_one_side=type_one_side,
        act_name=act_name,
        mean_blk=mean_blk,
        std_blk=std_blk,
        filter_nets=filter_nets,
        exclude_pairs=exclude_pairs,
        spline_step=spline_step,
    )
    inv_step_exact = Fraction(1) / Fraction(str(spline_step))
    off_d_np = (np.arange(ntypes, dtype=np.float64) * (ntypes * r_stride)).astype(edge_dtype)
    off_s_np = (np.arange(ntypes, dtype=np.float64) * r_stride).astype(edge_dtype)
    l_map_sea = np.array([0, 1, 1, 1], dtype=np.int64)

    r_use = tr.minimum(r_e, rcut) if edge_mask_e is not None else r_e
    r_pair = (
        r_use
        + tr.take(tr.asarray(off_d_np, dtype=edge_dtype), atype_e_dst, axis=0)
        + tr.take(tr.asarray(off_s_np, dtype=edge_dtype), atype_e_src, axis=0)
    )
    rad = tr.reshape(
        tr.cubic_spline_1d(
            r_pair,
            tr.asarray(spline_packed.astype(edge_dtype), dtype=edge_dtype),
            lower=0,
            inv_step=inv_step_exact,
        ),
        (n_e, 2, m_ch),
    )
    if edge_mask_e is not None:
        rad = rad * tr.reshape(tr.astype(edge_mask_e, edge_dtype), (n_e, 1, 1))
    rad4 = tr.take(rad, tr.asarray(l_map_sea, dtype="int64"), axis=1)
    ones_e = tr.reshape(tr.pow(r_e, 0), (n_e, 1))
    b4 = tr.concat([ones_e, g.edge_vec], axis=-1)
    msg = rad4 * tr.reshape(b4, (n_e, 4, 1))
    gr_t = tr.scatter_add(
        tr.zeros((n_a, 4, m_ch), dtype=edge_dtype), g.dst_idx, msg, axis=0
    )
    gr = tr.permute_dims(gr_t, (0, 2, 1))
    base_n = tr.take(
        tr.asarray(gr_base.astype(edge_dtype), dtype=edge_dtype), atype_full, axis=0
    )
    gr = gr + tr.concat(
        [
            tr.reshape(base_n, (n_a, m_ch, 1)),
            tr.zeros((n_a, m_ch, 3), dtype=edge_dtype),
        ],
        axis=2,
    )
    gr_lt = gr[:, :m_lt, :]
    return tr.reshape(
        tr.matmul(gr, tr.permute_dims(gr_lt, (0, 2, 1))), (n_a, m_ch * m_lt)
    )


def _eval_ser_descriptor_edge_graph(
    desc: typing.Any,
    g: EdgeGraphInputs,
    atype_full: SymbolicArray | _DeferredIntGather,
    atype_e_dst: SymbolicArray | _DeferredIntGather,
    atype_e_src: SymbolicArray | _DeferredIntGather,
    *,
    r_e: SymbolicArray,
    edge_mask_e: SymbolicArray | None,
    edge_dtype: str,
    spline_step: float,
) -> SymbolicArray:
    """Evaluate ``DescrptSeR`` (``se_e2_r``) via 1D C1 Hermite cubic spline (``csr=1``)."""
    tr = g.tracer
    n_a, n_e = g.n_atoms, g.n_edges
    ntypes = int(desc.ntypes)
    sel = [int(v) for v in desc.sel]
    rcut = float(desc.rcut)
    rcut_smth = float(desc.rcut_smth)
    env_protection = float(getattr(desc, "env_protection", 0.0))
    m_ch = int(desc.neuron[-1])
    act_name = str(desc.activation_function)
    exclude_pairs = {
        (int(p[0]), int(p[1])) for p in getattr(desc, "exclude_types", ())
    }

    mean_all = np.asarray(desc.davg, dtype=np.float64)
    std_all = np.asarray(desc.dstd, dtype=np.float64)
    mean_blk = np.zeros((ntypes, ntypes, 1), dtype=np.float64)
    std_blk = np.zeros((ntypes, ntypes, 1), dtype=np.float64)
    off = 0
    for tj, cnt in enumerate(sel):
        mean_blk[:, tj, :] = mean_all[:, off, :]
        std_blk[:, tj, :] = std_all[:, off, :]
        off += cnt

    filter_nets = [
        _extract_embedding_layers_np(desc.embeddings[(tj,)]) for tj in range(ntypes)
    ]
    spline_packed, gr_base, r_stride = _build_ser_spline_tables(
        ntypes=ntypes,
        sel=sel,
        rcut=rcut,
        rcut_smth=rcut_smth,
        env_protection=env_protection,
        m_ch=m_ch,
        act_name=act_name,
        mean_blk=mean_blk,
        std_blk=std_blk,
        filter_nets=filter_nets,
        exclude_pairs=exclude_pairs,
        spline_step=spline_step,
    )
    inv_step_exact = Fraction(1) / Fraction(str(spline_step))
    off_d_np = (np.arange(ntypes, dtype=np.float64) * (ntypes * r_stride)).astype(edge_dtype)
    off_s_np = (np.arange(ntypes, dtype=np.float64) * r_stride).astype(edge_dtype)

    r_use = tr.minimum(r_e, rcut) if edge_mask_e is not None else r_e
    r_pair = (
        r_use
        + tr.take(tr.asarray(off_d_np, dtype=edge_dtype), atype_e_dst, axis=0)
        + tr.take(tr.asarray(off_s_np, dtype=edge_dtype), atype_e_src, axis=0)
    )
    msg = tr.cubic_spline_1d(
        r_pair,
        tr.asarray(spline_packed.astype(edge_dtype), dtype=edge_dtype),
        lower=0,
        inv_step=inv_step_exact,
    )
    if edge_mask_e is not None:
        msg = msg * tr.reshape(tr.astype(edge_mask_e, edge_dtype), (n_e, 1))
    out = tr.scatter_add(
        tr.zeros((n_a, m_ch), dtype=edge_dtype), g.dst_idx, msg, axis=0
    )
    base_n = tr.take(
        tr.asarray(gr_base.astype(edge_dtype), dtype=edge_dtype), atype_full, axis=0
    )
    # DescrptSeR applies a fixed 1/5 rescaling to the averaged radial descriptor.
    return (out + base_n) * 0.2


def _compute_edge_env_vec_3d(
    tr: ArrayApiTracer,
    edge_vec: SymbolicArray,
    r_e: SymbolicArray,
    *,
    rcut: float,
    rcut_smth: float,
    env_protection: float,
    davg_e: SymbolicArray,
    dstd_e: SymbolicArray,
    valid_mask_e: SymbolicArray,
    dtype: str,
) -> tuple[SymbolicArray, SymbolicArray]:
    """Compute per-edge normalized env-mat 3D vector ``rr[:, 1:4]`` and switch ``sw``."""
    span = max(rcut - rcut_smth, 1e-12)
    u = tr.clip((r_e - rcut_smth) / span, 0.0, 1.0)
    in_cut = tr.logical_and(r_e < rcut, valid_mask_e)
    sw = tr.where(in_cut, u * u * u * (-6.0 * u * u + 15.0 * u - 10.0) + 1.0, 0.0)
    denom = r_e + env_protection if env_protection != 0.0 else r_e
    inv_r2 = sw / (denom * denom)
    raw_v = edge_vec * tr.reshape(inv_r2, (edge_vec.shape[0], 1))
    v_norm = (raw_v - davg_e) / dstd_e
    v_masked = v_norm * tr.reshape(tr.astype(in_cut, dtype), (edge_vec.shape[0], 1))
    return v_masked, tr.reshape(sw, (edge_vec.shape[0], 1))


def _eval_set_descriptor_edge_graph(
    desc: typing.Any,
    g: EdgeGraphInputs,
    atype_e_dst: SymbolicArray | _DeferredIntGather,
    atype_e_src: SymbolicArray | _DeferredIntGather,
    *,
    r_e: SymbolicArray,
    edge_mask_e: SymbolicArray | None,
    edge_dtype: str,
) -> SymbolicArray:
    """Evaluate 3-body ``DescrptSeT`` (``se_e3``) on the ``(N, E, P)`` edge-pair graph."""
    assert g.pair_q is not None and g.pair_k is not None and g.pair_dst is not None
    tr = g.tracer
    n_a = g.n_atoms
    ntypes = int(desc.ntypes)
    sel = [int(v) for v in desc.sel]
    ng = int(desc.neuron[-1])
    exclude_pairs = {
        (int(p[0]), int(p[1])) for p in getattr(desc, "exclude_types", ())
    }

    mean_all = np.asarray(desc.davg, dtype=np.float64)
    std_all = np.asarray(desc.dstd, dtype=np.float64)
    mean_blk = np.zeros((ntypes, ntypes, 3), dtype=np.float64)
    std_blk = np.ones((ntypes, ntypes, 3), dtype=np.float64)
    off = 0
    for tj, cnt in enumerate(sel):
        mean_blk[:, tj, :] = mean_all[:, off, 1:4]
        std_blk[:, tj, :] = std_all[:, off, 1:4]
        off += cnt

    keep_mat = np.ones((ntypes, ntypes), dtype=np.float32)
    for a, b in exclude_pairs:
        keep_mat[a, b] = 0.0
        keep_mat[b, a] = 0.0

    pair_idx_e = atype_e_dst * ntypes + atype_e_src
    davg_e = tr.take(
        tr.asarray(mean_blk.reshape(ntypes * ntypes, 3).astype(edge_dtype), dtype=edge_dtype),
        pair_idx_e,
        axis=0,
    )
    dstd_e = tr.take(
        tr.asarray(std_blk.reshape(ntypes * ntypes, 3).astype(edge_dtype), dtype=edge_dtype),
        pair_idx_e,
        axis=0,
    )
    keep_e = tr.take(
        tr.asarray(keep_mat.reshape(ntypes * ntypes), dtype="float32"),
        pair_idx_e,
        axis=0,
    ) > 0.5
    valid_e = keep_e if edge_mask_e is None else tr.logical_and(edge_mask_e, keep_e)

    v_e, _ = _compute_edge_env_vec_3d(
        tr,
        g.edge_vec,
        r_e,
        rcut=float(desc.rcut),
        rcut_smth=float(desc.rcut_smth),
        env_protection=float(getattr(desc, "env_protection", 0.0)),
        davg_e=davg_e,
        dstd_e=dstd_e,
        valid_mask_e=valid_e,
        dtype=edge_dtype,
    )
    v_q = tr.take(v_e, g.pair_q, axis=0)
    v_k = tr.take(v_e, g.pair_k, axis=0)
    env_p = tr.sum(v_q * v_k, axis=-1)  # (P,)
    env_p_col = tr.reshape(env_p, (g.n_pairs, 1))

    oh_src_e = tr.take(
        tr.asarray(np.eye(ntypes, dtype=edge_dtype), dtype=edge_dtype),
        atype_e_src,
        axis=0,
    )
    oh_q = tr.take(oh_src_e, g.pair_q, axis=0)  # (P, ntypes)
    oh_k = tr.take(oh_src_e, g.pair_k, axis=0)  # (P, ntypes)

    msg_p: SymbolicArray | None = None
    for tj in range(ntypes):
        for tk in range(tj, ntypes):
            if (tj, tk) in exclude_pairs or (tk, tj) in exclude_pairs:
                continue
            gg_jk = desc.embeddings[(tj, tk)].call(env_p_col)
            gg_jk = tr.astype(gg_jk, edge_dtype)
            w_jk = (oh_q[:, tj] * oh_k[:, tk]) * (1.0 / (float(sel[tj]) * float(sel[tk])))
            term = (env_p * w_jk)[:, None] * gg_jk
            msg_p = term if msg_p is None else (msg_p + term)

    if msg_p is None:
        return tr.zeros((n_a, ng), dtype=edge_dtype)
    return tr.scatter_add(
        tr.zeros((n_a, ng), dtype=edge_dtype), g.pair_dst, msg_p, axis=0
    )


def _eval_set_tebd_descriptor_edge_graph(
    desc: typing.Any,
    g: EdgeGraphInputs,
    atype_full: SymbolicArray | _DeferredIntGather,
    atype_e_dst: SymbolicArray | _DeferredIntGather,
    atype_e_src: SymbolicArray | _DeferredIntGather,
    *,
    r_e: SymbolicArray,
    edge_mask_e: SymbolicArray | None,
    edge_dtype: str,
) -> SymbolicArray:
    """Evaluate 3-body ``DescrptSeTTebd`` (``se_e3_tebd``) on ``(N, E, P)``."""
    assert g.pair_q is not None and g.pair_k is not None and g.pair_dst is not None
    tr = g.tracer
    n_a = g.n_atoms
    blk = desc.se_ttebd
    ntypes = int(blk.ntypes)
    nnei = int(blk.nnei)
    ng = int(blk.filter_neuron[-1])
    exclude_pairs = {
        (int(p[0]), int(p[1])) for p in getattr(blk, "exclude_types", ())
    }

    mean_t = np.asarray(blk.mean[:, 0, 1:4], dtype=np.float64)
    std_t = np.asarray(blk.stddev[:, 0, 1:4], dtype=np.float64)
    davg_e = tr.take(tr.asarray(mean_t.astype(edge_dtype), dtype=edge_dtype), atype_e_dst, axis=0)
    dstd_e = tr.take(tr.asarray(std_t.astype(edge_dtype), dtype=edge_dtype), atype_e_dst, axis=0)

    keep_mat = np.ones((ntypes, ntypes), dtype=np.float32)
    for a, b in exclude_pairs:
        keep_mat[a, b] = 0.0
        keep_mat[b, a] = 0.0
    keep_e = tr.take(
        tr.asarray(keep_mat.reshape(ntypes * ntypes), dtype="float32"),
        atype_e_dst * ntypes + atype_e_src,
        axis=0,
    ) > 0.5
    valid_e = keep_e if edge_mask_e is None else tr.logical_and(edge_mask_e, keep_e)

    v_e, sw_e = _compute_edge_env_vec_3d(
        tr,
        g.edge_vec,
        r_e,
        rcut=float(blk.rcut),
        rcut_smth=float(blk.rcut_smth),
        env_protection=float(getattr(blk, "env_protection", 0.0)),
        davg_e=davg_e,
        dstd_e=dstd_e,
        valid_mask_e=valid_e,
        dtype=edge_dtype,
    )
    v_q = tr.take(v_e, g.pair_q, axis=0)
    v_k = tr.take(v_e, g.pair_k, axis=0)
    env_p = tr.sum(v_q * v_k, axis=-1)  # (P,)
    env_p_col = tr.reshape(env_p, (g.n_pairs, 1))

    tebd_full = tr.astype(desc.type_embedding.call(), edge_dtype)  # (ntypes+1, td)
    if blk.tebd_input_mode == "concat":
        tebd_src_e = tr.take(tebd_full, atype_e_src, axis=0)
        tebd_q = tr.take(tebd_src_e, g.pair_q, axis=0)
        tebd_k = tr.take(tebd_src_e, g.pair_k, axis=0)
        ss = tr.concat([env_p_col, tebd_q, tebd_k], axis=-1)
        gg = tr.astype(blk.embeddings[0].call(ss), edge_dtype)
    elif blk.tebd_input_mode == "strip":
        gg_s = tr.astype(blk.embeddings[0].call(env_p_col), edge_dtype)
        nt_pad = int(tebd_full.shape[0])
        td = int(tebd_full.shape[1])
        ti_grid = tr.tile(tr.reshape(tebd_full, (nt_pad, 1, td)), (1, nt_pad, 1))
        tj_grid = tr.tile(tr.reshape(tebd_full, (1, nt_pad, td)), (nt_pad, 1, 1))
        pair_tebd = tr.reshape(tr.concat([ti_grid, tj_grid], axis=-1), (nt_pad * nt_pad, 2 * td))
        tt_full = tr.astype(blk.embeddings_strip[0].call(pair_tebd), edge_dtype)
        tt_2d = tr.reshape(tt_full, (nt_pad, nt_pad, ng))
        # Gather type_q, type_k via src_type_e[pair_q], src_type_e[pair_k].
        gg_t = tr.take(
            tt_full,
            tr.take(atype_e_src, g.pair_q, axis=0) * nt_pad
            + tr.take(atype_e_src, g.pair_k, axis=0),
            axis=0,
        )
        del tt_2d
        if blk.smooth:
            sw_q = tr.take(sw_e, g.pair_q, axis=0)
            sw_k = tr.take(sw_e, g.pair_k, axis=0)
            gg_t = gg_t * (sw_q * sw_k)
        gg = gg_s * gg_t + gg_s
    else:
        raise NotImplementedError(
            f"Unsupported se_e3_tebd tebd_input_mode: {blk.tebd_input_mode!r}"
        )

    valid_p = tr.logical_and(
        tr.take(valid_e, g.pair_q, axis=0),
        tr.take(valid_e, g.pair_k, axis=0),
    )
    msg_p = (env_p[:, None] * gg) * (
        tr.astype(valid_p, edge_dtype)[:, None] * (1.0 / (float(nnei) * float(nnei)))
    )
    res = tr.scatter_add(
        tr.zeros((n_a, ng), dtype=edge_dtype), g.pair_dst, msg_p, axis=0
    )
    if desc.concat_output_tebd:
        atype_embd = tr.take(tebd_full, atype_full, axis=0)
        res = tr.concat([res, atype_embd], axis=-1)
    return res


def _eval_dpa3_descriptor_edge_graph(
    desc: typing.Any,
    g: EdgeGraphInputs,
    atype_full: SymbolicArray | _DeferredIntGather,
    *,
    r_e: SymbolicArray,
    edge_mask_e: SymbolicArray | None,
    charge_spin: tuple[float, float] | None,
    edge_dtype: str,
) -> SymbolicArray:
    """Evaluate DPA3 (``DescrptDPA3`` / ``se_repflow``) natively on ``(N, E, P)``."""
    from generativeqc.mlip.frontends.deepmd import _SparseIndexRows

    assert (
        g.src_idx is not None
        and g.pair_q is not None
        and g.pair_k is not None
        and g.pair_dst is not None
    )
    tr = g.tracer
    n_a, n_e = g.n_atoms, g.n_edges
    repflows = desc.repflows
    env_mod = importlib.import_module("deepmd.dpmodel.utils.env_mat")
    sg_mod = importlib.import_module("deepmd.dpmodel.utils.safe_gradient")

    type_embedding = tr.astype(desc.type_embedding.call(), edge_dtype)
    node_ebd_ext = tr.reshape(
        tr.take(type_embedding, atype_full, axis=0),
        (1, n_a, int(desc.tebd_dim)),
    )
    if bool(getattr(desc, "add_chg_spin_ebd", False)):
        chg_state = importlib.import_module("deepmd.utils.charge_state")
        cs_vals = charge_spin if charge_spin is not None else (0.0, 1.0)
        chg_bin = round(cs_vals[0]) + int(chg_state.CHARGE_OFFSET)
        spin_bin = round(cs_vals[1])
        chg_idx = tr.asarray(np.array([chg_bin], dtype=np.int64), dtype="int64")
        spin_idx = tr.asarray(np.array([spin_bin], dtype=np.int64), dtype="int64")
        chg_ebd = tr.take(desc.chg_embedding.call(), chg_idx, axis=0)
        spin_ebd = tr.take(desc.spin_embedding.call(), spin_idx, axis=0)
        sys_cs = desc.cs_activation_fn(
            desc.mix_cs_mlp.call(tr.concat((chg_ebd, spin_ebd), axis=-1))
        )
        node_ebd_ext = tr.add(
            node_ebd_ext, tr.expand_dims(tr.astype(sys_cs, edge_dtype), axis=1)
        )

    em_bool = (
        r_e < float(repflows.e_rcut)
        if edge_mask_e is None
        else tr.logical_and(edge_mask_e, r_e < float(repflows.e_rcut))
    )
    em2 = tr.reshape(tr.astype(em_bool, edge_dtype), (n_e, 1))
    inv_em2 = 1.0 - em2
    diff = g.edge_vec * em2
    length = sg_mod.safe_for_vector_norm(diff, axis=-1, keepdims=True) + inv_em2
    prot = float(repflows.env_protection)
    denom = length + prot if prot != 0.0 else length
    t0_s = 1.0 / denom
    t1_s = diff / (denom * denom)
    sw_fn = (
        env_mod.compute_exp_sw
        if repflows.use_exp_switch
        else env_mod.compute_smooth_weight
    )
    sw2 = sw_fn(length, float(repflows.e_rcut_smth), float(repflows.e_rcut)) * em2
    dmatrix = tr.concat((t0_s, t1_s), axis=-1) * sw2

    davg_np = np.asarray(repflows["davg"], dtype=np.float64)
    dstd_np = np.asarray(repflows["dstd"], dtype=np.float64)
    if davg_np.ndim == 3:
        davg_np = davg_np[:, 0, :]
    if dstd_np.ndim == 3:
        dstd_np = dstd_np[:, 0, :]
    if np.any(davg_np != 0.0):
        davg_e = tr.take(
            tr.take(tr.asarray(davg_np.astype(edge_dtype), dtype=edge_dtype), atype_full, axis=0),
            g.dst_idx,
            axis=0,
        )
        dmatrix = dmatrix - davg_e
    if not np.all(dstd_np == 1.0):
        dstd_e = tr.take(
            tr.take(tr.asarray(dstd_np.astype(edge_dtype), dtype=edge_dtype), atype_full, axis=0),
            g.dst_idx,
            axis=0,
        )
        dmatrix = dmatrix / dstd_e

    sw = tr.reshape(sw2, (n_e,))
    edge_input = (
        sg_mod.safe_for_vector_norm(diff, axis=-1, keepdims=True)
        if repflows.edge_init_use_dist
        else dmatrix[:, :1]
    )
    h2 = dmatrix[:, 1:]

    a_em_bool = tr.logical_and(em_bool, r_e < float(repflows.a_rcut))
    a_em2 = tr.reshape(tr.astype(a_em_bool, edge_dtype), (n_e, 1))
    a_sw_edge = tr.reshape(
        sw_fn(length, float(repflows.a_rcut_smth), float(repflows.a_rcut)) * a_em2,
        (n_e,),
    )
    norm_e = diff / (sg_mod.safe_for_vector_norm(diff, axis=-1, keepdims=True) + 1e-6)
    u_ij = tr.take(norm_e, g.pair_q, axis=0)
    u_ik = tr.take(norm_e, g.pair_k, axis=0)
    a_mask_p = tr.astype(
        tr.logical_and(
            tr.take(a_em_bool, g.pair_q, axis=0),
            tr.take(a_em_bool, g.pair_k, axis=0),
        ),
        edge_dtype,
    )
    cos_a = tr.sum(u_ij * u_ik, axis=-1, keepdims=True) * (1.0 - 1e-6)
    angle_input = (cos_a * tr.expand_dims(a_mask_p, axis=-1)) / math.sqrt(math.pi)
    a_sw = (
        tr.take(a_sw_edge, g.pair_q, axis=0)
        * tr.take(a_sw_edge, g.pair_k, axis=0)
        * a_mask_p
    )

    node_cur = repflows.act(node_ebd_ext)
    edge_cur = (
        repflows.edge_embd(edge_input)
        if repflows.edge_init_use_dist
        else repflows.act(repflows.edge_embd(edge_input))
    )
    angle_cur = repflows.angle_embd(angle_input)

    edge_index = _SparseIndexRows((g.dst_idx, g.src_idx), tr)
    angle_index = _SparseIndexRows((g.pair_dst, g.pair_q, g.pair_k), tr)
    e_sel = int(repflows.e_sel)
    a_sel = int(repflows.a_sel)
    dummy_nlist = tr.zeros((1, n_a, e_sel), dtype="int64")
    dummy_mask = tr.zeros((1, n_a, e_sel), dtype="bool")
    dummy_amask = tr.zeros((1, n_a, a_sel), dtype="bool")

    saved_flags: list[tuple[object, str, object]] = []
    try:
        for obj, pairs_kv in [
            (
                repflows,
                [
                    ("use_dynamic_sel", True),
                    ("_use_static_dynamic_sel", True),
                    ("sel_reduce_factor", 1.0),
                ],
            ),
            *[
                (
                    lyr,
                    [
                        ("use_dynamic_sel", True),
                        ("_use_static_dynamic_sel", True),
                        ("sel_reduce_factor", 1.0),
                        ("dynamic_e_sel", lyr.nnei),
                        ("dynamic_a_sel", lyr.a_sel),
                    ],
                )
                for lyr in repflows.layers
            ],
        ]:
            for attr, val in pairs_kv:
                saved_flags.append((obj, attr, getattr(obj, attr)))
                setattr(obj, attr, val)

        for lyr in repflows.layers:
            if not getattr(lyr, "smooth_edge_update", True):
                # Support smooth_edge_update=False on sparse graphs by masking
                # edges outside a_rcut back to edge_ebd_fallback.
                orig_fn = lyr._compute_edge_angle_reduction

                def _make_non_smooth_red(layer_obj: typing.Any) -> typing.Callable[..., typing.Any]:
                    def _red(
                        xp_in: typing.Any,
                        edge_angle_update: typing.Any,
                        edge_ebd_fallback: typing.Any,
                        a_sw_in: typing.Any,
                        a_nlist_mask_in: typing.Any,
                        nb: int,
                        nloc: int,
                        n_edge: int,
                        eij2a_index: typing.Any,
                    ) -> typing.Any:
                        del xp_in, a_nlist_mask_in, nb, nloc
                        weighted = edge_angle_update * tr.expand_dims(a_sw_in, axis=-1)
                        agg = tr.scatter_add(
                            tr.zeros((n_edge, weighted.shape[-1]), dtype=weighted.dtype),
                            eij2a_index,
                            weighted,
                            axis=0,
                        ) / (float(layer_obj.dynamic_a_sel) ** 0.5)
                        padded = tr.where(
                            tr.expand_dims(a_em_bool, axis=-1),
                            agg,
                            edge_ebd_fallback,
                        )
                        return layer_obj.act(layer_obj.edge_angle_linear2(padded))

                    return _red

                saved_flags.append((lyr, "_compute_edge_angle_reduction", orig_fn))
                lyr._compute_edge_angle_reduction = _make_non_smooth_red(lyr)

        for lyr in repflows.layers:
            node_cur, edge_cur, angle_cur = lyr.call(
                node_cur,
                edge_cur,
                h2,
                angle_cur,
                dummy_nlist,
                dummy_mask,
                sw,
                dummy_nlist,
                dummy_amask,
                a_sw,
                edge_index=edge_index,
                angle_index=angle_index,
            )
    finally:
        for obj, attr, old in reversed(saved_flags):
            setattr(obj, attr, old)

    h_node = (
        tr.concat((node_cur, node_ebd_ext), axis=-1)
        if desc.concat_output_tebd
        else node_cur
    )
    return tr.reshape(h_node, (n_a, -1))


def _eval_descriptor_edge_graph(
    desc: typing.Any,
    g: EdgeGraphInputs,
    atype_full: SymbolicArray | _DeferredIntGather,
    atype_e_dst: SymbolicArray | _DeferredIntGather,
    atype_e_src: SymbolicArray | _DeferredIntGather,
    *,
    r_e: SymbolicArray,
    edge_mask_e: SymbolicArray | None,
    charge_spin: tuple[float, float] | None,
    edge_dtype: str,
    spline_step: float,
) -> tuple[SymbolicArray, SymbolicArray | None]:
    """Evaluate ANY ``deepmd.dpmodel`` descriptor on ``EdgeGraphInputs``.

    Returns ``(descriptor_n_d, optional_site_energy_n)``.
    """
    tr = g.tracer
    n_a, n_e = g.n_atoms, g.n_edges
    cls_name = type(desc).__name__

    if cls_name == "DescrptHybrid":
        parts: list[SymbolicArray] = []
        site_acc: SymbolicArray | None = None
        for child in desc.descrpt_list:
            c_rcut = float(child.get_rcut())
            c_mask = (
                r_e < c_rcut
                if edge_mask_e is None
                else tr.logical_and(edge_mask_e, r_e < c_rcut)
            )
            c_desc, c_site = _eval_descriptor_edge_graph(
                child,
                g,
                atype_full,
                atype_e_dst,
                atype_e_src,
                r_e=r_e,
                edge_mask_e=c_mask,
                charge_spin=charge_spin,
                edge_dtype=edge_dtype,
                spline_step=spline_step,
            )
            parts.append(tr.astype(c_desc, edge_dtype))
            if c_site is not None:
                c_s = tr.reshape(tr.astype(c_site, edge_dtype), (n_a,))
                site_acc = c_s if site_acc is None else (site_acc + c_s)
        return tr.concat(parts, axis=-1), site_acc

    if cls_name == "DescrptSeA":
        return (
            _eval_sea_descriptor_edge_graph(
                desc,
                g,
                atype_full,
                atype_e_dst,
                atype_e_src,
                r_e=r_e,
                edge_mask_e=edge_mask_e,
                edge_dtype=edge_dtype,
                spline_step=spline_step,
            ),
            None,
        )

    if cls_name == "DescrptSeR":
        return (
            _eval_ser_descriptor_edge_graph(
                desc,
                g,
                atype_full,
                atype_e_dst,
                atype_e_src,
                r_e=r_e,
                edge_mask_e=edge_mask_e,
                edge_dtype=edge_dtype,
                spline_step=spline_step,
            ),
            None,
        )

    if cls_name == "DescrptSeT":
        return (
            _eval_set_descriptor_edge_graph(
                desc,
                g,
                atype_e_dst,
                atype_e_src,
                r_e=r_e,
                edge_mask_e=edge_mask_e,
                edge_dtype=edge_dtype,
            ),
            None,
        )

    if cls_name == "DescrptSeTTebd":
        return (
            _eval_set_tebd_descriptor_edge_graph(
                desc,
                g,
                atype_full,
                atype_e_dst,
                atype_e_src,
                r_e=r_e,
                edge_mask_e=edge_mask_e,
                edge_dtype=edge_dtype,
            ),
            None,
        )

    if cls_name == "DescrptDPA3":
        return (
            _eval_dpa3_descriptor_edge_graph(
                desc,
                g,
                atype_full,
                r_e=r_e,
                edge_mask_e=edge_mask_e,
                charge_spin=charge_spin,
                edge_dtype=edge_dtype,
            ),
            None,
        )

    if hasattr(desc, "call_graph"):
        neighbor_graph_cls = importlib.import_module(
            "deepmd.dpmodel.utils.neighbor_graph"
        ).NeighborGraph
        assert g.src_idx is not None
        em = (
            tr.ones((n_e,), dtype="bool")
            if edge_mask_e is None
            else edge_mask_e
        )
        graph = neighbor_graph_cls(
            edge_index=tr.stack((g.src_idx, g.dst_idx), axis=0),
            edge_vec=g.edge_vec,
            edge_mask=em,
            n_node=np.array([n_a], dtype=np.int64),
        )
        call_kwargs: dict[str, typing.Any] = {}
        if hasattr(desc, "graph_type_embedding_table"):
            tebd = desc.graph_type_embedding_table()
            if tebd is not None:
                call_kwargs["type_embedding"] = tebd
        has_cs = getattr(desc, "charge_spin_embedding", None) is not None
        if has_cs:
            call_kwargs["charge_spin"] = tr.zeros((1, 2), dtype="float32")
        gf = desc.call_graph(graph, atype_full, **call_kwargs)
        desc_out = gf.invariant if hasattr(gf, "invariant") else gf[0]
        site_energy = (
            gf.site_energy
            if hasattr(gf, "site_energy")
            else (gf[2] if isinstance(gf, tuple) and len(gf) >= 3 else None)
        )
        return tr.reshape(desc_out, (n_a, -1)), (
            tr.reshape(site_energy, (n_a,)) if site_energy is not None else None
        )

    raise ValueError(f"Unsupported DeePMD descriptor class: {cls_name!r}")


def _eval_fitting_edge_graph(
    fitting: typing.Any,
    tr: ArrayApiTracer,
    descriptor: SymbolicArray,
    atype_full: SymbolicArray | _DeferredIntGather,
    *,
    n_atoms: int,
    fparam: typing.Sequence[float] | np.ndarray | None = None,
    aparam: np.ndarray | None = None,
) -> SymbolicArray:
    """Evaluate ANY DeePMD ``EnergyFittingNet`` / ``GeneralFitting`` on ``(N, D)``."""
    prec = str(getattr(fitting, "precision", "float64")).lower()
    fit_dtype = "float64" if "64" in prec or prec == "default" else "float32"
    xx = tr.astype(descriptor, fit_dtype)

    numb_fparam = int(getattr(fitting, "numb_fparam", 0))
    if numb_fparam > 0:
        if fparam is not None:
            fp_np = np.asarray(fparam, dtype=np.float64).reshape(1, numb_fparam)
        elif getattr(fitting, "default_fparam", None) is not None:
            fp_np = np.asarray(fitting.default_fparam, dtype=np.float64).reshape(
                1, numb_fparam
            )
        else:
            fp_np = np.zeros((1, numb_fparam), dtype=np.float64)
        fp_avg = np.asarray(fitting.fparam_avg, dtype=np.float64).reshape(1, numb_fparam)
        fp_inv_std = np.asarray(fitting.fparam_inv_std, dtype=np.float64).reshape(
            1, numb_fparam
        )
        fp_norm = ((fp_np - fp_avg) * fp_inv_std).astype(fit_dtype)
        fp_sym = tr.broadcast_to(
            tr.asarray(fp_norm, dtype=fit_dtype), (n_atoms, numb_fparam)
        )
        xx = tr.concat([xx, fp_sym], axis=-1)

    numb_aparam = int(getattr(fitting, "numb_aparam", 0))
    if numb_aparam > 0:
        ap_np = (
            np.asarray(aparam, dtype=np.float64).reshape(1, numb_aparam)
            if aparam is not None
            else np.zeros((1, numb_aparam), dtype=np.float64)
        )
        ap_avg = np.asarray(fitting.aparam_avg, dtype=np.float64).reshape(1, numb_aparam)
        ap_inv_std = np.asarray(fitting.aparam_inv_std, dtype=np.float64).reshape(
            1, numb_aparam
        )
        ap_norm = ((ap_np - ap_avg) * ap_inv_std).astype(fit_dtype)
        ap_sym = tr.broadcast_to(
            tr.asarray(ap_norm, dtype=fit_dtype), (n_atoms, numb_aparam)
        )
        xx = tr.concat([xx, ap_sym], axis=-1)

    dim_case = int(getattr(fitting, "dim_case_embd", 0))
    if dim_case > 0 and getattr(fitting, "case_embd", None) is not None:
        ce_np = np.asarray(fitting.case_embd, dtype=fit_dtype).reshape(1, dim_case)
        ce_sym = tr.broadcast_to(
            tr.asarray(ce_np, dtype=fit_dtype), (n_atoms, dim_case)
        )
        xx = tr.concat([xx, ce_sym], axis=-1)

    remove_vac = getattr(fitting, "remove_vaccum_contribution", None)
    xx_zeros: SymbolicArray | None = None
    if remove_vac is not None:
        xx_zeros = tr.zeros_like(xx)

    ntypes = int(fitting.ntypes)
    if bool(getattr(fitting, "mixed_types", False)):
        outs = fitting.nets[()](xx)
        if xx_zeros is not None:
            outs = outs - fitting.nets[()](xx_zeros)
    else:
        oh = tr.take(
            tr.asarray(np.eye(ntypes, dtype=fit_dtype), dtype=fit_dtype),
            atype_full,
            axis=0,
        )
        outs_acc: SymbolicArray | None = None
        for ti in range(ntypes):
            atom_e = fitting.nets[(ti,)](xx)
            if remove_vac is not None and not (
                len(remove_vac) > ti and not remove_vac[ti]
            ):
                assert xx_zeros is not None
                atom_e = atom_e - fitting.nets[(ti,)](xx_zeros)
            term = atom_e * oh[:, ti : ti + 1]
            outs_acc = term if outs_acc is None else (outs_acc + term)
        assert outs_acc is not None
        outs = outs_acc

    bias_atom_e = getattr(fitting, "bias_atom_e", None)
    if bias_atom_e is not None:
        bae_np = np.asarray(bias_atom_e, dtype=fit_dtype).reshape(ntypes, -1)
        if np.any(bae_np != 0.0):
            outs = outs + tr.take(
                tr.asarray(bae_np, dtype=fit_dtype), atype_full, axis=0
            )

    fit_excl = list(getattr(fitting, "exclude_types", ()))
    if fit_excl:
        keep_t = np.ones((ntypes, 1), dtype=fit_dtype)
        for t in fit_excl:
            keep_t[int(t), 0] = 0.0
        outs = outs * tr.take(tr.asarray(keep_t, dtype=fit_dtype), atype_full, axis=0)

    return tr.reshape(outs, (n_atoms,))


def _eval_pairtab_atomic_edge_graph(
    am: typing.Any,
    g: EdgeGraphInputs,
    atype_full: SymbolicArray | _DeferredIntGather,
    atype_e_dst: SymbolicArray | _DeferredIntGather,
    atype_e_src: SymbolicArray | _DeferredIntGather,
    *,
    r_e: SymbolicArray,
    edge_mask_e: SymbolicArray | None,
    edge_dtype: str,
) -> SymbolicArray:
    """Evaluate ``PairTabAtomicModel`` on ``(N, E)`` via exact 1D cubic spline (``csr=1``)."""
    tr = g.tracer
    n_a, n_e = g.n_atoms, g.n_edges
    tab_info = np.asarray(am.tab_info, dtype=np.float64)
    rmin = float(tab_info[0])
    hh = float(tab_info[1])
    nspline = round(float(tab_info[2]))
    ntypes = round(float(tab_info[3]))
    rcut = float(am.rcut)
    tab_data = np.asarray(am.tab_data, dtype=np.float64).reshape(
        ntypes, ntypes, nspline, 4
    )

    # PairTab evaluates a*t^3 + b*t^2 + c*t + d -> reverse to [d, c, b, a] for cubic_spline_1d.
    # Pad 2 zero intervals after nspline and truncate intervals at rcut so r >= rcut -> 0.
    n_int_pair = nspline + 2
    r_stride = n_int_pair * hh
    pair_splines: list[np.ndarray] = []
    for ti in range(ntypes):
        for tj in range(ntypes):
            coeffs = np.zeros((n_int_pair, 1, 4), dtype=np.float64)
            # tab_data stores [a3, a2, a1, a0]; cubic_spline_1d expects [a0, a1, a2, a3].
            coeffs[:nspline, 0, 0] = tab_data[ti, tj, :, 3]
            coeffs[:nspline, 0, 1] = tab_data[ti, tj, :, 2]
            coeffs[:nspline, 0, 2] = tab_data[ti, tj, :, 1]
            coeffs[:nspline, 0, 3] = tab_data[ti, tj, :, 0]
            pair_splines.append(coeffs)
    spline_packed = np.ascontiguousarray(np.concatenate(pair_splines, axis=0))
    inv_step_exact = Fraction(1) / Fraction(str(hh))

    off_d_np = (np.arange(ntypes, dtype=np.float64) * (ntypes * r_stride)).astype(edge_dtype)
    off_s_np = (np.arange(ntypes, dtype=np.float64) * r_stride).astype(edge_dtype)

    rmax_tab = rmin + nspline * hh
    r_eff_cut = min(rcut, rmax_tab)
    r_shifted = tr.clip(r_e - rmin, 0.0, rmax_tab - rmin + hh)
    r_pair = (
        r_shifted
        + tr.take(tr.asarray(off_d_np, dtype=edge_dtype), atype_e_dst, axis=0)
        + tr.take(tr.asarray(off_s_np, dtype=edge_dtype), atype_e_src, axis=0)
    )
    e_edge = tr.reshape(
        tr.cubic_spline_1d(
            r_pair,
            tr.asarray(spline_packed.astype(edge_dtype), dtype=edge_dtype),
            lower=0,
            inv_step=inv_step_exact,
        ),
        (n_e,),
    )
    in_range = r_e < r_eff_cut
    if edge_mask_e is not None:
        in_range = tr.logical_and(in_range, edge_mask_e)
    e_edge = tr.where(in_range, 0.5 * e_edge, 0.0)
    e_atom = tr.scatter_add(
        tr.zeros((n_a,), dtype=edge_dtype), g.dst_idx, e_edge, axis=0
    )
    return _apply_atomic_model_output_affine(am, tr, e_atom, atype_full, ntypes)


def _apply_atomic_model_output_affine(
    am: typing.Any,
    tr: ArrayApiTracer,
    raw_atom_e: SymbolicArray,
    atype_full: SymbolicArray | _DeferredIntGather,
    ntypes: int,
) -> SymbolicArray:
    """Apply ``out_std``, ``out_bias``, and ``atom_exclude_types`` in FP64."""
    e64 = tr.astype(raw_atom_e, "float64")
    out_std_raw = getattr(am, "out_std", None)
    if out_std_raw is not None:
        std_np = np.asarray(out_std_raw, dtype=np.float64).reshape(-1, ntypes, 1)[0, :, 0]
        if not np.all(std_np == 1.0):
            e64 = e64 * tr.take(tr.asarray(std_np, dtype="float64"), atype_full, axis=0)
    out_bias_raw = getattr(am, "out_bias", None)
    if out_bias_raw is not None:
        bias_np = np.asarray(out_bias_raw, dtype=np.float64).reshape(-1, ntypes, 1)[0, :, 0]
        if np.any(bias_np != 0.0):
            e64 = e64 + tr.take(tr.asarray(bias_np, dtype="float64"), atype_full, axis=0)
    atom_excl = list(getattr(am, "atom_exclude_types", ()))
    if atom_excl:
        keep_t = np.ones((ntypes,), dtype=np.float64)
        for t in atom_excl:
            keep_t[int(t)] = 0.0
        e64 = e64 * tr.take(tr.asarray(keep_t, dtype="float64"), atype_full, axis=0)
    return e64


def _remap_type_for_child(
    tr: ArrayApiTracer,
    parent_types: tuple[str, ...],
    child_types: tuple[str, ...],
    atype_parent: SymbolicArray | _DeferredIntGather,
) -> SymbolicArray | _DeferredIntGather:
    if parent_types == child_types:
        return atype_parent
    remap = np.array(
        [child_types.index(sym) if sym in child_types else 0 for sym in parent_types],
        dtype=np.int64,
    )
    return tr.take(tr.asarray(remap, dtype="int64"), atype_parent, axis=0)


def _eval_atomic_model_edge_graph(
    am: typing.Any,
    g: EdgeGraphInputs,
    atype_full: SymbolicArray | _DeferredIntGather,
    atype_e_dst: SymbolicArray | _DeferredIntGather,
    atype_e_src: SymbolicArray | _DeferredIntGather,
    *,
    r_e: SymbolicArray,
    edge_mask_e: SymbolicArray | None,
    charge_spin: tuple[float, float] | None,
    fparam: typing.Sequence[float] | np.ndarray | None,
    aparam: np.ndarray | None,
    edge_dtype: str,
    spline_step: float,
) -> SymbolicArray:
    """Evaluate ANY ``deepmd.dpmodel`` energy atomic model into FP64 per-atom energy ``(N,)``."""
    tr = g.tracer
    n_a = g.n_atoms
    cls_name = type(am).__name__
    ntypes = len(am.get_type_map())

    if cls_name == "PairTabAtomicModel":
        return _eval_pairtab_atomic_edge_graph(
            am,
            g,
            atype_full,
            atype_e_dst,
            atype_e_src,
            r_e=r_e,
            edge_mask_e=edge_mask_e,
            edge_dtype=edge_dtype,
        )

    if cls_name == "DPZBLLinearEnergyAtomicModel":
        dp_child, zbl_child = am.models[0], am.models[1]
        parent_tm = tuple(am.get_type_map())

        child_es: list[SymbolicArray] = []
        for child in (dp_child, zbl_child):
            c_rcut = float(child.get_rcut())
            c_mask = (
                r_e < c_rcut
                if edge_mask_e is None
                else tr.logical_and(edge_mask_e, r_e < c_rcut)
            )
            c_tm = tuple(child.get_type_map())
            c_at = _remap_type_for_child(tr, parent_tm, c_tm, atype_full)
            c_dte = _remap_type_for_child(tr, parent_tm, c_tm, atype_e_dst)
            c_ste = _remap_type_for_child(tr, parent_tm, c_tm, atype_e_src)
            child_es.append(
                _eval_atomic_model_edge_graph(
                    child,
                    g,
                    c_at,
                    c_dte,
                    c_ste,
                    r_e=r_e,
                    edge_mask_e=c_mask,
                    charge_spin=charge_spin,
                    fparam=fparam,
                    aparam=aparam,
                    edge_dtype=edge_dtype,
                    spline_step=spline_step,
                )
            )

        # Exact softmin switching weight matching DPZBLLinearEnergyAtomicModel._compute_weight.
        dp_nnei = int(sum(dp_child.get_sel()))
        zbl_nnei = int(sum(zbl_child.get_sel()))
        sw_rcut = float(zbl_child.get_rcut() if zbl_nnei >= dp_nnei else dp_child.get_rcut())
        sw_mask = (
            r_e < sw_rcut
            if edge_mask_e is None
            else tr.logical_and(edge_mask_e, r_e < sw_rcut)
        )
        r64 = tr.astype(r_e, "float64")
        alpha = float(am.smin_alpha)
        w_exp = tr.where(sw_mask, tr.exp(-r64 / alpha), 0.0)
        num = tr.scatter_add(
            tr.zeros((n_a,), dtype="float64"), g.dst_idx, r64 * w_exp, axis=0
        )
        den = tr.scatter_add(
            tr.zeros((n_a,), dtype="float64"), g.dst_idx, w_exp, axis=0
        )
        has_nbr = den > 0.0
        sigma = tr.where(has_nbr, num / tr.where(has_nbr, den, 1.0), 0.0)
        sw_rmin = float(am.sw_rmin)
        sw_rmax = float(am.sw_rmax)
        u = tr.clip((sigma - sw_rmin) / (sw_rmax - sw_rmin), 0.0, 1.0)
        smooth = -6.0 * tr.pow(u, 5) + 15.0 * tr.pow(u, 4) - 10.0 * tr.pow(u, 3) + 1.0
        coef = tr.where(
            has_nbr,
            tr.where(sigma < sw_rmin, 1.0, tr.where(sigma < sw_rmax, smooth, 0.0)),
            0.0,
        )
        raw_sum = (1.0 - coef) * child_es[0] + coef * child_es[1]
        return _apply_atomic_model_output_affine(am, tr, raw_sum, atype_full, ntypes)

    if cls_name == "LinearEnergyAtomicModel":
        nmodels = len(am.models)
        if am.weights == "sum":
            weights = [1.0] * nmodels
        elif am.weights == "mean":
            weights = [1.0 / nmodels] * nmodels
        elif isinstance(am.weights, (list, tuple)):
            weights = [float(w) for w in am.weights]
        else:
            raise NotImplementedError(
                f"Unsupported LinearEnergyAtomicModel weights: {am.weights!r}"
            )
        parent_tm = tuple(am.get_type_map())
        acc: SymbolicArray | None = None
        for child, ww in zip(am.models, weights, strict=True):
            c_rcut = float(child.get_rcut())
            c_mask = (
                r_e < c_rcut
                if edge_mask_e is None
                else tr.logical_and(edge_mask_e, r_e < c_rcut)
            )
            c_tm = tuple(child.get_type_map())
            c_at = _remap_type_for_child(tr, parent_tm, c_tm, atype_full)
            c_dte = _remap_type_for_child(tr, parent_tm, c_tm, atype_e_dst)
            c_ste = _remap_type_for_child(tr, parent_tm, c_tm, atype_e_src)
            c_e = _eval_atomic_model_edge_graph(
                child,
                g,
                c_at,
                c_dte,
                c_ste,
                r_e=r_e,
                edge_mask_e=c_mask,
                charge_spin=charge_spin,
                fparam=fparam,
                aparam=aparam,
                edge_dtype=edge_dtype,
                spline_step=spline_step,
            )
            term = c_e * float(ww) if ww != 1.0 else c_e
            acc = term if acc is None else (acc + term)
        assert acc is not None
        return _apply_atomic_model_output_affine(am, tr, acc, atype_full, ntypes)

    # Standard DPAtomicModel / DPEnergyAtomicModel / DPA4EnergyModel
    pair_excl = list(getattr(am, "pair_exclude_types", ()))
    eff_mask = edge_mask_e
    if pair_excl:
        keep_mat = np.ones((ntypes, ntypes), dtype=np.float32)
        for a, b in pair_excl:
            keep_mat[int(a), int(b)] = 0.0
            keep_mat[int(b), int(a)] = 0.0
        keep_e = tr.take(
            tr.asarray(keep_mat.reshape(ntypes * ntypes), dtype="float32"),
            atype_e_dst * ntypes + atype_e_src,
            axis=0,
        ) > 0.5
        eff_mask = keep_e if eff_mask is None else tr.logical_and(eff_mask, keep_e)

    desc_out, site_energy = _eval_descriptor_edge_graph(
        am.descriptor,
        g,
        atype_full,
        atype_e_dst,
        atype_e_src,
        r_e=r_e,
        edge_mask_e=eff_mask,
        charge_spin=charge_spin,
        edge_dtype=edge_dtype,
        spline_step=spline_step,
    )
    ener_atom = _eval_fitting_edge_graph(
        am.fitting_net,
        tr,
        desc_out,
        atype_full,
        n_atoms=n_a,
        fparam=fparam,
        aparam=aparam,
    )
    if site_energy is not None:
        ener_atom = ener_atom + tr.astype(site_energy, ener_atom.dtype)
    return _apply_atomic_model_output_affine(am, tr, ener_atom, atype_full, ntypes)


def _trace_any_dpmodel_edge_graph(
    dp_model: typing.Any,
    *,
    architecture: str,
    species: typing.Sequence[str] | None = None,
    charge_spin: tuple[float, float] | None = None,
    fparam: typing.Sequence[float] | np.ndarray | None = None,
    aparam: np.ndarray | None = None,
    edge_dtype: str = "float32",
    spline_step: float = 0.01,
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    trace_n_pairs: int = 37,
    training_level: str = "",
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace ANY ``deepmd.dpmodel`` energy model into dynamic TensorIR."""
    am = dp_model.atomic_model if hasattr(dp_model, "atomic_model") else dp_model
    if hasattr(am, "fold_vacuum_reference"):
        am.fold_vacuum_reference()

    full_type_map = tuple(str(s) for s in am.get_type_map())
    rcut = float(am.get_rcut())
    if species is not None:
        active_species = tuple(str(s) for s in species)
        sel_idx = np.array(
            [full_type_map.index(s) for s in active_species], dtype=np.int64
        )
    else:
        active_species = full_type_map
        sel_idx = None

    needs_src, needs_pairs = _atomic_model_graph_requirements(am)

    # Check if any descriptor carries a DPA4 charge/spin embedding.
    cs_desc = _find_charge_spin_descriptor(am)
    if cs_desc is not None:
        d4_emb = importlib.import_module("deepmd.dpmodel.descriptor.dpa4_nn.embedding")
        cs_vals = (
            charge_spin
            if charge_spin is not None
            else (
                tuple(float(v) for v in cs_desc.default_chg_spin)
                if getattr(cs_desc, "default_chg_spin", None) is not None
                else (0.0, 1.0)
            )
        )
        chg_bin = round(cs_vals[0]) + int(d4_emb.CHARGE_OFFSET)
        spin_bin = round(cs_vals[1])
    else:
        chg_bin = 0
        spin_bin = 0

    def _dp_energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr = g.tracer
        r_e = tr.sqrt(tr.sum(g.edge_vec * g.edge_vec, axis=-1) + 1e-12)
        if sel_idx is not None:
            sel_t = tr.asarray(sel_idx, dtype="int64")
            atype_full: SymbolicArray | _DeferredIntGather = tr.take(sel_t, g.dst_type, axis=0)
            atype_e_dst: SymbolicArray | _DeferredIntGather = tr.take(sel_t, g.dst_type_e, axis=0)
            atype_e_src: SymbolicArray | _DeferredIntGather = tr.take(sel_t, g.src_type_e, axis=0)
        else:
            atype_full = g.dst_type
            atype_e_dst = g.dst_type_e
            atype_e_src = g.src_type_e

        charge_idx_c = (
            tr.asarray(np.array([chg_bin], dtype=np.int64), dtype="int64")
            if cs_desc is not None
            else None
        )
        spin_idx_c = (
            tr.asarray(np.array([spin_bin], dtype=np.int64), dtype="int64")
            if cs_desc is not None
            else None
        )
        with _patch_deepmd_graph_helpers(
            tr,
            pair_q=g.pair_q,
            pair_k=g.pair_k,
            charge_idx=charge_idx_c,
            spin_idx=spin_idx_c,
        ):
            atom_energy = _eval_atomic_model_edge_graph(
                am,
                g,
                atype_full,
                atype_e_dst,
                atype_e_src,
                r_e=r_e,
                edge_mask_e=None,
                charge_spin=charge_spin,
                fparam=fparam,
                aparam=aparam,
                edge_dtype=edge_dtype,
                spline_step=spline_step,
            )
        total_energy = tr.sum(atom_energy, axis=0)
        return total_energy, atom_energy

    return trace_edge_mlip(
        _dp_energy_fn,
        rcut=rcut,
        species=active_species,
        architecture=architecture,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        trace_n_pairs=trace_n_pairs,
        edge_dtype=edge_dtype,
        include_src_idx=needs_src,
        include_edge_pairs=needs_pairs,
        training_level=training_level,
    )


def _find_charge_spin_descriptor(am: typing.Any) -> typing.Any | None:
    if hasattr(am, "models") and isinstance(am.models, (list, tuple)):
        for m in am.models:
            found = _find_charge_spin_descriptor(m)
            if found is not None:
                return found
        return None
    desc = getattr(am, "descriptor", None)
    if desc is None:
        return None
    if getattr(desc, "charge_spin_embedding", None) is not None:
        return desc
    if hasattr(desc, "descrpt_list"):
        for c in desc.descrpt_list:
            if getattr(c, "charge_spin_embedding", None) is not None:
                return c
    return None


# ============================================================================
# 5. Model Dispatch & Multi-Task / Checkpoint Loader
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


def _infer_architecture_name(dp_model: typing.Any) -> str:
    am = dp_model.atomic_model if hasattr(dp_model, "atomic_model") else dp_model
    am_cls = type(am).__name__
    if am_cls == "PairTabAtomicModel":
        return "deepmd_pairtab"
    if am_cls == "DPZBLLinearEnergyAtomicModel":
        return "deepmd_zbl"
    if am_cls == "LinearEnergyAtomicModel":
        return "deepmd_linear"
    desc = getattr(am, "descriptor", None)
    if desc is None:
        return f"deepmd_{am_cls.lower()}"
    mapping = {
        "DescrptSeA": "deepmd_se_e2_a",
        "DescrptSeR": "deepmd_se_e2_r",
        "DescrptSeT": "deepmd_se_e3",
        "DescrptSeTTebd": "deepmd_se_e3_tebd",
        "DescrptDPA1": "deepmd_dpa1",
        "DescrptDPA2": "deepmd_dpa2",
        "DescrptDPA3": "deepmd_dpa3",
        "DescrptDPA4": "dpa4",
        "DescrptDPA4C": "dpa4c",
        "DescrptHybrid": "deepmd_hybrid",
    }
    return mapping.get(type(desc).__name__, f"deepmd_{type(desc).__name__.lower()}")


def _dispatch_dpmodel(
    dp_model: typing.Any,
    *,
    species: typing.Sequence[str] | None,
    edge_dtype: str,
    tabulate_radial: bool,
    spline_step: float,
    differentiate_wrt: str,
    charge_spin: tuple[float, float] | None,
    fparam: typing.Sequence[float] | np.ndarray | None,
    aparam: np.ndarray | None,
    trace_n_atoms: int,
    trace_n_edges: int,
    trace_n_pairs: int,
    training_level: str = "",
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a live ``deepmd.dpmodel`` model through the optimal compiler path."""
    am = dp_model.atomic_model if hasattr(dp_model, "atomic_model") else dp_model
    arch = _infer_architecture_name(dp_model)

    # Specialized fast radial-tabulated DPA4C bridge when standalone DPA4C.
    if arch == "dpa4c" and hasattr(am, "descriptor"):
        from generativeqc.mlip.frontends.deepmd import trace_dpa4c_model

        loaded = _wrap_dpmodel_into_loaded(
            dp_model, architecture="dpa4c", training_level=training_level
        )
        traced = trace_dpa4c_model(
            loaded,
            species=species,
            charge_spin=charge_spin,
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

    if differentiate_wrt == "coords" and arch == "dpa4":
        from generativeqc.mlip.frontends.deepmd import trace_dpa4_model

        loaded = _wrap_dpmodel_into_loaded(
            dp_model, architecture="dpa4", training_level=training_level
        )
        return (
            trace_dpa4_model(
                loaded,
                trace_n_atoms=trace_n_atoms,
                trace_n_edges=trace_n_edges,
            ),
            loaded,
        )

    if differentiate_wrt == "coords" and arch == "deepmd_dpa3":
        from generativeqc.mlip.frontends.deepmd import LoadedDpa4Model, trace_dpa3_model

        desc = am.descriptor
        repflows = desc.repflows
        fitting = am.fitting_net
        loaded_d3 = LoadedDpa4Model(
            architecture="dpa3",
            dp_model=dp_model,
            type_map=tuple(dp_model.get_type_map()),
            rcut=float(repflows.e_rcut),
            e_sel=int(repflows.e_sel),
            a_rcut=float(repflows.a_rcut),
            a_sel=int(repflows.a_sel),
            numb_fparam=int(fitting.get_dim_fparam())
            if hasattr(fitting, "get_dim_fparam")
            else 0,
            training_level=training_level,
        )
        return trace_dpa3_model(loaded_d3), loaded_d3

    return _trace_any_dpmodel_edge_graph(
        dp_model,
        architecture=arch,
        species=species,
        charge_spin=charge_spin,
        fparam=fparam,
        aparam=aparam,
        edge_dtype=edge_dtype,
        spline_step=spline_step,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        trace_n_pairs=trace_n_pairs,
        training_level=training_level,
    )


def _fill_missing_env_mat(obj: typing.Any) -> typing.Any:
    """Populate default ``env_mat`` blocks on minimal/legacy serialized descriptor dicts."""
    if not isinstance(obj, dict):
        return obj
    out = copy.deepcopy(obj)
    stack: list[dict[str, typing.Any]] = [out]
    while stack:
        cur = stack.pop()
        if (
            str(cur.get("type", "")).lower()
            in ("se_e2_a", "se_a", "se_e2_r", "se_r", "se_e3", "se_a_3be", "se_at")
            and "rcut" in cur
            and "rcut_smth" in cur
            and "env_mat" not in cur
        ):
            cur["env_mat"] = {
                "@class": "EnvMat",
                "type": "default",
                "@version": 1,
                "rcut": float(cur["rcut"]),
                "rcut_smth": float(cur["rcut_smth"]),
                "protection": float(cur.get("env_protection", 0.0)),
            }
        for v in cur.values():
            if isinstance(v, dict):
                stack.append(v)
            elif isinstance(v, list):
                stack.extend(item for item in v if isinstance(item, dict))
    return out


def _deserialize_dpmodel_dict(model_dict: dict[str, typing.Any]) -> typing.Any:
    """Deserialize any ``deepmd.dpmodel`` model or atomic-model dict."""
    dp_base_model = importlib.import_module("deepmd.dpmodel.model.base_model").BaseModel
    dp_base_am = importlib.import_module(
        "deepmd.dpmodel.atomic_model.base_atomic_model"
    ).BaseAtomicModel

    raw = model_dict["model"] if "model" in model_dict and isinstance(model_dict["model"], dict) else model_dict
    data = _fill_missing_env_mat(raw)

    # Handle classic deepmd.pt DPA4 serialize() dicts lacking top-level @class.
    if "atomic_model" in data and "@class" not in data:
        am = data["atomic_model"]
        desc_type = str(am.get("descriptor", {}).get("type", "")).lower()
        if desc_type in ("dpa4", "sezm"):
            vars_clean = {
                k: v
                for k, v in am.get("@variables", {}).items()
                if k in ("bias_atom_e", "out_bias", "out_std")
            }
            dm4 = importlib.import_module("deepmd.dpmodel.model.dpa4_model")
            return dm4.DPA4EnergyModel.deserialize(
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
        data = am

    try:
        return dp_base_model.deserialize(data)
    except (KeyError, RuntimeError, TypeError, ValueError):
        am_type = data.get("type")
        if am_type is not None:
            return dp_base_am.get_class_by_type(am_type).deserialize(data)
        return dp_base_am.deserialize(data)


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


def _load_sea_from_minimal_dict(
    model_dict: dict[str, typing.Any], *, spline_step: float = 0.01
) -> LoadedSeaModel:
    """Pure-NumPy fallback loader for lightweight/minimal ``se_e2_a`` JSON dicts."""
    am = model_dict.get("atomic_model", model_dict)
    desc = am["descriptor"]
    fit = am["fitting"]
    desc_act = str(desc.get("activation_function", "tanh")).lower()
    fit_act = str(fit.get("activation_function", "tanh")).lower()
    type_map = tuple(str(s) for s in am["type_map"])
    ntypes = len(type_map)
    sel = [int(v) for v in desc["sel"]]
    rcut = float(desc["rcut"])
    rcut_smth = float(desc["rcut_smth"])
    env_protection = float(desc.get("env_protection", 0.0))
    m_ch = int(desc["neuron"][-1])
    axis_neuron = int(desc["axis_neuron"])
    type_one_side = bool(desc.get("type_one_side", True))
    exclude_pairs = {
        (int(p[0]), int(p[1])) for p in desc.get("exclude_types", [])
    }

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

    def _parse_nets(raw_nets: list[dict[str, typing.Any]]) -> list[list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]]:
        parsed = []
        for net in raw_nets:
            lyrs = []
            for lyr in net["layers"]:
                lv = lyr["@variables"]
                w = np.asarray(lv["w"], dtype=np.float64)
                b = np.asarray(lv["b"], dtype=np.float64).reshape(-1)
                idt = (
                    np.asarray(lv["idt"], dtype=np.float64).reshape(-1)
                    if lv.get("idt") is not None
                    else None
                )
                lyrs.append((w, b, idt))
            parsed.append(lyrs)
        return parsed

    filter_nets = _parse_nets(desc["embeddings"]["networks"])
    fit_nets = [tuple(lyrs) for lyrs in _parse_nets(fit.get("nets", fit)["networks"])]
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
    spline_packed, gr_base, r_stride = _build_sea_spline_tables(
        ntypes=ntypes,
        sel=sel,
        rcut=rcut,
        rcut_smth=rcut_smth,
        env_protection=env_protection,
        m_ch=m_ch,
        type_one_side=type_one_side,
        act_name=desc_act,
        mean_blk=mean_blk,
        std_blk=std_blk,
        filter_nets=filter_nets,
        exclude_pairs=exclude_pairs,
        spline_step=spline_step,
    )
    return LoadedSeaModel(
        architecture="deepmd_se_e2_a",
        type_map=type_map,
        rcut=rcut,
        training_level="DeePMD SeA (se_e2_a)",
        spline_packed=spline_packed,
        gr_base=gr_base,
        fit_nets=tuple(fit_nets),
        fit_activation=fit_act,
        bias_atom_e=bias_atom_e,
        out_bias=out_bias,
        out_std=out_std,
        m_channels=m_ch,
        axis_neuron=axis_neuron,
        spline_step=spline_step,
        r_stride=r_stride,
    )


def _trace_from_serialized_dict(
    raw: dict[str, typing.Any],
    *,
    species: typing.Sequence[str] | None,
    edge_dtype: str,
    tabulate_radial: bool,
    spline_step: float,
    differentiate_wrt: str,
    charge_spin: tuple[float, float] | None,
    fparam: typing.Sequence[float] | np.ndarray | None,
    aparam: np.ndarray | None,
    trace_n_atoms: int,
    trace_n_edges: int,
    trace_n_pairs: int,
    training_level: str,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Deserialize and trace any DeePMD dict, with pure-NumPy fallback for minimal ``se_e2_a`` JSONs."""
    try:
        dp_model = _deserialize_dpmodel_dict(raw)
    except (ImportError, KeyError, RuntimeError, TypeError, ValueError):
        inner = raw["model"] if "model" in raw and isinstance(raw["model"], dict) else raw
        am = inner.get("atomic_model", inner)
        if str(am.get("descriptor", {}).get("type", "")).lower() in ("se_e2_a", "se_a"):
            loaded_sea = _load_sea_from_minimal_dict(inner, spline_step=spline_step)
            if species is not None and tuple(species) != loaded_sea.type_map:
                raise ValueError(
                    f"se_e2_a requires full species order {loaded_sea.type_map!r}, "
                    f"got {tuple(species)!r}"
                ) from None
            return trace_sea_model(
                loaded_sea,
                edge_dtype=edge_dtype,
                trace_n_atoms=trace_n_atoms,
                trace_n_edges=trace_n_edges,
            )
        raise
    return _dispatch_dpmodel(
        dp_model,
        species=species,
        edge_dtype=edge_dtype,
        tabulate_radial=tabulate_radial,
        spline_step=spline_step,
        differentiate_wrt=differentiate_wrt,
        charge_spin=charge_spin,
        fparam=fparam,
        aparam=aparam,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        trace_n_pairs=trace_n_pairs,
        training_level=training_level,
    )


# ============================================================================
# 6. Single Unified Public Entry Point (`frontend="deepmd"`)
# ============================================================================
def load_and_trace_deepmd(
    source: str | Path | dict[str, typing.Any] | typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    head: str | None = None,
    edge_dtype: str = "float32",
    tabulate_radial: bool = True,
    spline_step: float = 0.01,
    differentiate_wrt: str = "edge_vec",
    charge_spin: tuple[float, float] | None = None,
    fparam: typing.Sequence[float] | np.ndarray | None = None,
    aparam: np.ndarray | None = None,
    trust_checkpoint: bool = False,
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    trace_n_pairs: int = 37,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Auto-detect and trace **any** DeePMD-kit model into dynamic TensorIR.

    Supports all ``deepmd-kit`` descriptors (``se_e2_a``, ``se_e2_r``, ``se_e3``,
    ``se_e3_tebd``, ``dpa1``/``se_atten``/``se_atten_v2``, ``dpa2``, ``dpa3``,
    ``dpa4``/``sezm``/DPA-4.5/DPA-4.6, ``dpa4c``, ``hybrid``), all atomic models
    (``standard``/``ener``, ``pairtab``, ``linear``/``linear_ener``, ``zbl``),
    and all serialization formats (live ``dpmodel`` instance, in-memory ``dict``,
    ``.dp``/``.json``/``.yaml``/``.jax``, TorchScript ``.pth``, and PyTorch
    single-/multi-task ``.pt``).
    """
    # 0. Live deepmd.dpmodel BaseModel / BaseAtomicModel instance.
    if not isinstance(source, (str, Path, dict)) and (
        hasattr(source, "atomic_model") or hasattr(source, "get_type_map")
    ):
        return _dispatch_dpmodel(
            source,
            species=species,
            edge_dtype=edge_dtype,
            tabulate_radial=tabulate_radial,
            spline_step=spline_step,
            differentiate_wrt=differentiate_wrt,
            charge_spin=charge_spin,
            fparam=fparam,
            aparam=aparam,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
            trace_n_pairs=trace_n_pairs,
            training_level="DeePMD dpmodel",
        )

    # 1. In-memory serialized dpmodel dict.
    if isinstance(source, dict):
        return _trace_from_serialized_dict(
            source,
            species=species,
            edge_dtype=edge_dtype,
            tabulate_radial=tabulate_radial,
            spline_step=spline_step,
            differentiate_wrt=differentiate_wrt,
            charge_spin=charge_spin,
            fparam=fparam,
            aparam=aparam,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
            trace_n_pairs=trace_n_pairs,
            training_level="DeePMD",
        )

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"DeePMD checkpoint not found: {path}")

    suf = path.suffix.lower()

    # 2. JAX / serialized dpmodel (.dp / .json / .yaml / .jax)
    if path.is_dir() or suf in (".dp", ".json", ".yaml", ".yml", ".jax"):
        if path.is_dir() or suf == ".jax":
            flax_nnx: typing.Any = importlib.import_module("flax.nnx")
            if not hasattr(flax_nnx.Variable, "set_value"):
                flax_nnx.Variable.set_value = lambda self, v: setattr(self, "value", v)
            jax_ser = importlib.import_module("deepmd.jax.utils.serialization")
            raw = jax_ser.serialize_from_file(str(path))
        elif suf == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
        else:
            dp_ser = importlib.import_module("deepmd.dpmodel.utils.serialization")
            raw = dp_ser.load_dp_model(str(path))
        return _trace_from_serialized_dict(
            raw,
            species=species,
            edge_dtype=edge_dtype,
            tabulate_radial=tabulate_radial,
            spline_step=spline_step,
            differentiate_wrt=differentiate_wrt,
            charge_spin=charge_spin,
            fparam=fparam,
            aparam=aparam,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
            trace_n_pairs=trace_n_pairs,
            training_level="DeePMD",
        )

    # 3. Frozen TorchScript archive (.pth)
    if _is_torchscript_archive(path):
        # Try native deepmd.pt serialization first (supports ANY frozen architecture);
        # fall back to pure-state-dict SeA spline loader if unavailable.
        try:
            pt_ser = importlib.import_module("deepmd.pt.utils.serialization")
            raw_ts = pt_ser.serialize_from_file(str(path))
            dp_model = _deserialize_dpmodel_dict(raw_ts)
            return _dispatch_dpmodel(
                dp_model,
                species=species,
                edge_dtype=edge_dtype,
                tabulate_radial=tabulate_radial,
                spline_step=spline_step,
                differentiate_wrt=differentiate_wrt,
                charge_spin=charge_spin,
                fparam=fparam,
                aparam=aparam,
                trace_n_atoms=trace_n_atoms,
                trace_n_edges=trace_n_edges,
                trace_n_pairs=trace_n_pairs,
                training_level="DeePMD TorchScript",
            )
        except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            loaded_sea = _load_sea_torchscript(path, spline_step=spline_step)
            if species is not None and tuple(species) != loaded_sea.type_map:
                raise ValueError(
                    f"se_e2_a TorchScript fallback requires full species order "
                    f"{loaded_sea.type_map!r}, got {tuple(species)!r}"
                )
            return trace_sea_model(
                loaded_sea,
                edge_dtype=edge_dtype,
                trace_n_atoms=trace_n_atoms,
                trace_n_edges=trace_n_edges,
            )

    # 4. PyTorch state-dict checkpoint (.pt / .pth): single-task or multi-task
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
    dp_model = _deserialize_dpmodel_dict(m_pt.serialize())
    return _dispatch_dpmodel(
        dp_model,
        species=species,
        edge_dtype=edge_dtype,
        tabulate_radial=tabulate_radial,
        spline_step=spline_step,
        differentiate_wrt=differentiate_wrt,
        charge_spin=charge_spin,
        fparam=fparam,
        aparam=aparam,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        trace_n_pairs=trace_n_pairs,
        training_level=training_level,
    )
