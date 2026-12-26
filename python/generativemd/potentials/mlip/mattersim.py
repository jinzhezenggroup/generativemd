"""Pure Array-API Microsoft MatterSim (`MatterSim-v1-1M` / `MatterSim-v1-5M`) Frontend (`mattersim`).

Implements Microsoft Research's MatterSim universal materials potential
(Yang et al. 2024 — Matbench Discovery broadband T/P foundation model):
  - M3GNet-inspired 3-body spherical-Bessel x Legendre angular interaction lowered
    to **exact O(E)** via spherical-harmonic node moment contractions (eliminating
    explicit O(N * d^2) triplet enumeration!)
  - Gated edge update e_ij <- e_ij + g(e_ij, v_i, v_j) * W_3b(zeta_ij)
  - Gated atom update v_i <- v_i + sum_j Gate(e_ij, v_i, v_j) + MLP readout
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

MATTERSIM_PRESETS: dict[str, dict[str, int | float]] = {
    "mattersim-1m": {"n_blocks": 3, "channels": 32, "n_rbf": 16, "lmax": 3, "rcut": 5.0},
    "mattersim-5m": {"n_blocks": 4, "channels": 48, "n_rbf": 24, "lmax": 3, "rcut": 5.5},
}


@dataclass(frozen=True)
class MatterSimBlockParams:
    w_3b_rad: np.ndarray   # (n_rbf, L+1) radial-angular coupling weights
    w_3b_proj: np.ndarray  # (L+1, C)
    edge_gate: np.ndarray  # (3 * C, C)
    edge_val: np.ndarray   # (3 * C, C)
    node_gate: np.ndarray  # (3 * C, C)
    node_val: np.ndarray   # (3 * C, C)
    node_mlp: np.ndarray   # (C, C)


@dataclass(frozen=True)
class MatterSimParams:
    species: tuple[str, ...]
    rcut: float
    n_rbf: int
    lmax: int
    channels: int
    node_emb: np.ndarray
    edge_init: np.ndarray  # (n_rbf, C)
    blocks: tuple[MatterSimBlockParams, ...]
    out_w0: np.ndarray
    out_b0: np.ndarray
    out_w1: np.ndarray
    out_b1: np.ndarray


def make_mattersim_preset(
    preset: str = "mattersim-5m",
    *,
    species: typing.Sequence[str] = ("Si", "O"),
    seed: int = 202603,
) -> MatterSimParams:
    cfg = MATTERSIM_PRESETS.get(preset.lower(), MATTERSIM_PRESETS["mattersim-5m"])
    sp = tuple(species)
    c_dim = int(cfg["channels"])
    n_rbf = int(cfg["n_rbf"])
    lmax = int(cfg["lmax"])
    n_blk = int(cfg["n_blocks"])
    rcut = float(cfg["rcut"])
    rng = np.random.default_rng(seed)

    def _w(d_in: int, d_out: int) -> np.ndarray:
        return rng.normal(0.0, 0.2 / math.sqrt(d_in), size=(d_in, d_out)).astype(np.float64)

    blocks = tuple(
        MatterSimBlockParams(
            w_3b_rad=_w(n_rbf, lmax + 1),
            w_3b_proj=_w(lmax + 1, c_dim),
            edge_gate=_w(3 * c_dim, c_dim),
            edge_val=_w(3 * c_dim, c_dim),
            node_gate=_w(3 * c_dim, c_dim),
            node_val=_w(3 * c_dim, c_dim),
            node_mlp=_w(c_dim, c_dim),
        )
        for _ in range(n_blk)
    )
    return MatterSimParams(
        species=sp,
        rcut=rcut,
        n_rbf=n_rbf,
        lmax=lmax,
        channels=c_dim,
        node_emb=rng.normal(0.0, 0.45, size=(len(sp), c_dim)).astype(np.float64),
        edge_init=_w(n_rbf, c_dim),
        blocks=blocks,
        out_w0=_w(c_dim, c_dim),
        out_b0=np.zeros(c_dim),
        out_w1=_w(c_dim, 1),
        out_b1=np.zeros(1),
    )


def _sigmoid(tr: typing.Any, x: typing.Any) -> typing.Any:
    return 0.5 * (1.0 + tr.tanh(0.5 * x))


def _silu(tr: typing.Any, x: typing.Any) -> typing.Any:
    return x * _sigmoid(tr, x)


def load_and_trace_mattersim(
    source: str | Path | MatterSimParams = "mattersim-5m",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a Microsoft MatterSim O(E) 3-body GNN into dynamic `(N, E)` TensorIR."""
    if isinstance(source, MatterSimParams):
        params = source
    else:
        params = make_mattersim_preset(str(source), species=species or ("Si", "O"))

    sp = tuple(species) if species is not None else params.species
    rcut = float(params.rcut)
    c_dim = params.channels
    n_rbf = params.n_rbf
    lmax = params.lmax
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    # Spherical Bessel j_0(n * pi * r / rcut) radial basis + smooth C^2 polynomial envelope
    freqs = (np.arange(1, n_rbf + 1, dtype=np_dt) * (math.pi / rcut)).astype(np_dt)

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

        kr = r[:, None] * tr.asarray(freqs, dtype=dt)[None, :]
        sbf = (tr.sin(kr) * (inv_r[:, None] * (rcut / math.pi))) * env[:, None]

        sh = _real_sph_harm_basis(tr, ux, uy, uz, lmax)
        c_sh = (lmax + 1) ** 2
        z_all = _stack_channels(tr, [ch for row in sh for ch in row])  # (E, c_sh)
        # Precompute l-index expansion (c_sh,) and per-l contraction matrix (c_sh, lmax+1)
        l_idx_np = np.concatenate(
            [np.full(2 * l_deg + 1, l_deg, dtype=np.int64) for l_deg in range(lmax + 1)]
        )
        l_sum_np = np.zeros((c_sh, lmax + 1), dtype=np_dt)
        off_l = 0
        for l_deg in range(lmax + 1):
            cnt_l = 2 * l_deg + 1
            l_sum_np[off_l : off_l + cnt_l, l_deg] = 1.0
            off_l += cnt_l
        l_idx_t = tr.asarray(l_idx_np, dtype="int64")
        l_sum_t = tr.asarray(l_sum_np, dtype=dt)

        v_node = tr.take(tr.asarray(params.node_emb.astype(np_dt), dtype=dt), g.dst_type, axis=0)
        e_feat = _silu(tr, tr.matmul(sbf, tr.asarray(params.edge_init.astype(np_dt), dtype=dt))) * env[:, None]

        for blk in params.blocks:
            # Exact O(E) 3-body angular contraction across ALL l=0..lmax in ONE single
            # (E, c_sh) scatter_add + ONE take (replaces lmax+1 fragmented scatters!).
            rad_l = tr.matmul(sbf, tr.asarray(blk.w_3b_rad.astype(np_dt), dtype=dt)) * env[:, None]
            rad_exp = tr.take(rad_l, l_idx_t, axis=1)  # (E, c_sh)
            m_all = tr.scatter_add(
                tr.zeros((g.n_atoms, c_sh), dtype=dt),
                g.dst_idx,
                z_all * rad_exp,
                axis=0,
            )
            m_all_i = tr.take(m_all, g.dst_idx, axis=0)
            # Contract per-l sums via static indicator matrix (E, c_sh) @ (c_sh, L+1)
            zeta_mat = tr.matmul(z_all * m_all_i, l_sum_t) - rad_l
            three_body = tr.matmul(zeta_mat, tr.asarray(blk.w_3b_proj.astype(np_dt), dtype=dt)) * env[:, None]

            vi = tr.take(v_node, g.dst_idx, axis=0)
            vj = tr.take(v_node, g.src_idx, axis=0)
            cat_e = tr.concat([vi, vj, e_feat], axis=-1)

            # Fuse edge_gate + edge_val into one (3C, 2C) GEMM
            w_egv = np.concatenate([blk.edge_gate, blk.edge_val], axis=1).astype(np_dt)
            egv = tr.matmul(cat_e, tr.asarray(w_egv, dtype=dt))
            eg = _sigmoid(tr, egv[:, 0:c_dim])
            ev = _silu(tr, egv[:, c_dim : 2 * c_dim] + three_body)
            e_feat = e_feat + (eg * ev) * env[:, None]

            cat_n = tr.concat([vi, vj, e_feat], axis=-1)
            # Fuse node_gate + node_val into one (3C, 2C) GEMM
            w_ngv = np.concatenate([blk.node_gate, blk.node_val], axis=1).astype(np_dt)
            ngv = tr.matmul(cat_n, tr.asarray(w_ngv, dtype=dt))
            ng = _sigmoid(tr, ngv[:, 0:c_dim])
            nv = _silu(tr, ngv[:, c_dim : 2 * c_dim])
            msg_n = tr.scatter_add(
                tr.zeros((g.n_atoms, c_dim), dtype=dt),
                g.dst_idx,
                (ng * nv) * env[:, None],
                axis=0,
            )
            v_node = v_node + _silu(tr, tr.matmul(msg_n, tr.asarray(blk.node_mlp.astype(np_dt), dtype=dt)))

        out_h = _silu(
            tr,
            tr.matmul(v_node, tr.asarray(params.out_w0.astype(np_dt), dtype=dt))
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
        architecture="mattersim",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
    )
