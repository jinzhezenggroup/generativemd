"""Pure Array-API Meta FAIR EquiformerV2 (`eqV2-M` / `eqV2-L` OMat24) Frontend (`eqv2`).

Implements the core architecture of EquiformerV2 (Liao, Wood, Das & Smidt, ICLR 2024;
OMat24 / Matbench Discovery equivariant Transformer):
  - Smooth radial basis + C^2 polynomial envelope
  - Equivariant l=0, 1, 2 spherical-harmonic node representations
  - SO(2)/SO(3) Edge-Conditioned Multi-Head Equivariant Graph Attention
    (query-key radial-gated SiLU attention weights normalized per destination atom
    via scatter_add so attention vanishes smoothly at r = rcut)
  - Separable equivariant value aggregation + RMSNorm + SwiGLU FFN
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generativeqc.mlip.array_api_trace import TracedMlipProgram
from generativeqc.mlip.spec import EdgeGraphInputs, MlipModelSpec, trace_edge_mlip

from .._basis import _real_sph_harm_basis, _stack_channels

EQV2_PRESETS: dict[str, dict[str, int | float]] = {
    "eqv2-s": {"n_blocks": 2, "channels": 32, "n_heads": 4, "n_rbf": 24, "rcut": 5.5},
    "eqv2-m": {"n_blocks": 3, "channels": 32, "n_heads": 4, "n_rbf": 32, "rcut": 6.0},
    "eqv2-l": {"n_blocks": 4, "channels": 48, "n_heads": 8, "n_rbf": 32, "rcut": 6.0},
}


@dataclass(frozen=True)
class EqV2BlockParams:
    w_q: np.ndarray       # (C, C)
    w_k: np.ndarray       # (C, C)
    w_v: np.ndarray       # (C, C)
    rad_attn: np.ndarray  # (n_rbf, C)
    attn_vec: np.ndarray  # (H, C // H) -> per-head scalar attention logit
    rad_val: np.ndarray   # (n_rbf, 5 * C)
    out_proj0: np.ndarray # (C, C)
    out_proj1: np.ndarray # (C, C)
    out_proj2: np.ndarray # (C, C)
    ffn_gate: np.ndarray  # (C, 2 * C)
    ffn_val: np.ndarray   # (C, 2 * C)
    ffn_out: np.ndarray   # (2 * C, C)


@dataclass(frozen=True)
class EqV2Params:
    species: tuple[str, ...]
    rcut: float
    n_rbf: int
    channels: int
    n_heads: int
    node_emb: np.ndarray
    blocks: tuple[EqV2BlockParams, ...]
    out_w0: np.ndarray
    out_b0: np.ndarray
    out_w1: np.ndarray
    out_b1: np.ndarray


def make_eqv2_preset(
    preset: str = "eqv2-m",
    *,
    species: typing.Sequence[str] = ("O", "H"),
    seed: int = 202602,
) -> EqV2Params:
    cfg = EQV2_PRESETS.get(preset.lower(), EQV2_PRESETS["eqv2-m"])
    sp = tuple(species)
    c_dim = int(cfg["channels"])
    h_cnt = int(cfg["n_heads"])
    n_rbf = int(cfg["n_rbf"])
    n_blk = int(cfg["n_blocks"])
    rcut = float(cfg["rcut"])
    rng = np.random.default_rng(seed)

    def _w(d_in: int, d_out: int) -> np.ndarray:
        return rng.normal(0.0, 0.2 / math.sqrt(d_in), size=(d_in, d_out)).astype(np.float64)

    blocks = tuple(
        EqV2BlockParams(
            w_q=_w(c_dim, c_dim),
            w_k=_w(c_dim, c_dim),
            w_v=_w(c_dim, c_dim),
            rad_attn=_w(n_rbf, c_dim),
            attn_vec=rng.normal(0.0, 0.25 / math.sqrt(c_dim // h_cnt), size=(h_cnt, c_dim // h_cnt)).astype(np.float64),
            rad_val=_w(n_rbf, 5 * c_dim),
            out_proj0=_w(c_dim, c_dim),
            out_proj1=_w(c_dim, c_dim),
            out_proj2=_w(c_dim, c_dim),
            ffn_gate=_w(c_dim, 2 * c_dim),
            ffn_val=_w(c_dim, 2 * c_dim),
            ffn_out=_w(2 * c_dim, c_dim),
        )
        for _ in range(n_blk)
    )
    return EqV2Params(
        species=sp,
        rcut=rcut,
        n_rbf=n_rbf,
        channels=c_dim,
        n_heads=h_cnt,
        node_emb=rng.normal(0.0, 0.45, size=(len(sp), c_dim)).astype(np.float64),
        blocks=blocks,
        out_w0=_w(c_dim, c_dim),
        out_b0=np.zeros(c_dim),
        out_w1=_w(c_dim, 1),
        out_b1=np.zeros(1),
    )


def _silu(tr: typing.Any, x: typing.Any) -> typing.Any:
    return x * (0.5 * (1.0 + tr.tanh(0.5 * x)))


def load_and_trace_eqv2(
    source: str | Path | EqV2Params = "eqv2-m",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace an EquiformerV2 (`eqV2`) attention GNN into dynamic `(N, E)` TensorIR."""
    if isinstance(source, EqV2Params):
        params = source
    else:
        params = make_eqv2_preset(str(source), species=species or ("O", "H"))

    sp = tuple(species) if species is not None else params.species
    rcut = float(params.rcut)
    c_dim = params.channels
    h_cnt = params.n_heads
    d_head = c_dim // h_cnt
    n_rbf = params.n_rbf
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    centers = np.linspace(0.4, rcut, n_rbf, dtype=np_dt)
    gamma = np_dt(1.0 / ((rcut / n_rbf) ** 2))

    def energy_fn(g: EdgeGraphInputs):
        assert g.src_idx is not None
        tr = g.tracer
        dt = edge_dtype

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-16))
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r

        u = tr.clip(r / rcut, 0.0, 1.0)
        om = 1.0 - u
        env = tr.where(r < rcut, (om * om * om) * (1.0 + u * (3.0 + 6.0 * u)), 0.0)
        dr = r[:, None] - tr.asarray(centers, dtype=dt)[None, :]
        rbf = tr.exp(-gamma * (dr * dr)) * env[:, None]

        sh = _real_sph_harm_basis(tr, ux, uy, uz, 2)
        y1 = _stack_channels(tr, sh[1])
        y2 = _stack_channels(tr, sh[2])

        h0 = tr.take(tr.asarray(params.node_emb.astype(np_dt), dtype=dt), g.dst_type, axis=0)
        h1 = tr.zeros((g.n_atoms, 3, c_dim), dtype=dt)
        h2 = tr.zeros((g.n_atoms, 5, c_dim), dtype=dt)

        for blk in params.blocks:
            # Fuse Q/K/V into one (C, 3C) node GEMM and pack src_idx gathers!
            w_qkv = np.concatenate([blk.w_q, blk.w_k, blk.w_v], axis=1).astype(np_dt)
            qkv_n = tr.matmul(h0, tr.asarray(w_qkv, dtype=dt))
            q_n = qkv_n[:, 0:c_dim]
            k_n = qkv_n[:, c_dim : 2 * c_dim]
            v_n = qkv_n[:, 2 * c_dim : 3 * c_dim]

            q_e = tr.take(q_n, g.dst_idx, axis=0)
            src_all = tr.take(
                tr.concat([k_n[:, None, :], v_n[:, None, :], h1, h2], axis=1),
                g.src_idx,
                axis=0,
            )  # (E, 10, C)
            k_e = src_all[:, 0, :]
            v0_e = src_all[:, 1, :]
            h1_j = src_all[:, 2:5, :]
            h2_j = src_all[:, 5:10, :]

            # Fuse rad_attn + rad_val into one (n_rbf, 6C) edge GEMM!
            w_rad_av = np.concatenate([blk.rad_attn, blk.rad_val], axis=1).astype(np_dt)
            rad_av = tr.matmul(rbf, tr.asarray(w_rad_av, dtype=dt))
            r_att = rad_av[:, 0:c_dim]
            rv = rad_av[:, c_dim : 6 * c_dim] * env[:, None]

            z_att = tr.reshape(_silu(tr, q_e + k_e + r_att), (g.n_edges, h_cnt, d_head))
            logits_h = tr.sum(
                z_att * tr.asarray(blk.attn_vec.astype(np_dt), dtype=dt)[None, :, :],
                axis=-1,
            )  # (E, H)
            w_unnorm = tr.exp(tr.clip(logits_h, -12.0, 12.0)) * env[:, None]
            w_denom = tr.scatter_add(
                tr.zeros((g.n_atoms, h_cnt), dtype=dt), g.dst_idx, w_unnorm, axis=0
            )
            alpha_h = w_unnorm / (tr.take(w_denom, g.dst_idx, axis=0) + 1.0)
            alpha_c = tr.reshape(
                tr.broadcast_to(alpha_h[:, :, None], (g.n_edges, h_cnt, d_head)),
                (g.n_edges, c_dim),
            )

            g00 = rv[:, 0:c_dim]
            g11 = rv[:, c_dim : 2 * c_dim]
            g22 = rv[:, 2 * c_dim : 3 * c_dim]
            g01 = rv[:, 3 * c_dim : 4 * c_dim]
            g02 = rv[:, 4 * c_dim : 5 * c_dim]

            dot1 = tr.sum(h1_j * y1[:, :, None], axis=1)
            dot2 = tr.sum(h2_j * y2[:, :, None], axis=1)
            msg0 = alpha_c * (v0_e * g00 + dot1 * g11 + dot2 * g22)
            msg1 = alpha_c[:, None, :] * (
                h1_j * g11[:, None, :] + y1[:, :, None] * (v0_e * g01)[:, None, :]
            )
            msg2 = alpha_c[:, None, :] * (
                h2_j * g22[:, None, :] + y2[:, :, None] * (v0_e * g02)[:, None, :]
            )

            # Single packed (N, 9, C) scatter_add instead of 3 separate scatters!
            agg_all = tr.scatter_add(
                tr.zeros((g.n_atoms, 9, c_dim), dtype=dt),
                g.dst_idx,
                tr.concat([msg0[:, None, :], msg1, msg2], axis=1),
                axis=0,
            )
            agg0 = agg_all[:, 0, :]
            agg1 = agg_all[:, 1:4, :]
            agg2 = agg_all[:, 4:9, :]

            h0 = h0 + tr.matmul(agg0, tr.asarray(blk.out_proj0.astype(np_dt), dtype=dt))
            h1 = h1 + tr.matmul(agg1, tr.asarray(blk.out_proj1.astype(np_dt), dtype=dt))
            h2 = h2 + tr.matmul(agg2, tr.asarray(blk.out_proj2.astype(np_dt), dtype=dt))

            v_sq = tr.sum(h1 * h1, axis=1) + tr.sum(h2 * h2, axis=1)
            rms = 1.0 / tr.sqrt(tr.mean(h0 * h0 + v_sq, axis=-1)[:, None] + 1e-6)
            xn = h0 * rms
            w_fgv = np.concatenate([blk.ffn_gate, blk.ffn_val], axis=1).astype(np_dt)
            fgv = tr.matmul(xn, tr.asarray(w_fgv, dtype=dt))
            gate = _silu(tr, fgv[:, 0 : 2 * c_dim])
            val = fgv[:, 2 * c_dim : 4 * c_dim]
            h0 = h0 + tr.matmul(gate * val, tr.asarray(blk.ffn_out.astype(np_dt), dtype=dt))

        out_h = _silu(
            tr,
            tr.matmul(h0, tr.asarray(params.out_w0.astype(np_dt), dtype=dt))
            + tr.asarray(params.out_b0.astype(np_dt), dtype=dt),
        )
        e_atom = tr.reshape(
            tr.matmul(out_h, tr.asarray(params.out_w1.astype(np_dt), dtype=dt))
            + tr.asarray(params.out_b1.astype(np_dt), dtype=dt),
            (g.n_atoms,),
        )
        return tr.sum(e_atom), e_atom

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="equiformerv2",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
    )
