"""Pure Array-API eSEN (Equivariant Smooth Energy Network) frontend.

Implements the core architectural blocks of Meta FAIR's leaderboard-topping
eSEN (Fu et al., 2025 — Matbench Discovery & OMol25 conservative force leader):
  - Smooth Gaussian radial basis + C^2 polynomial envelope.
  - Equivariant node representations with l=0 (scalar), l=1 (3-vector), and
    l=2 (5-component traceless symmetric spherical tensor).
  - Equivariant edge-conditioned convolution (SO(3) message passing) +
    equivariant RMSNorm + SwiGLU feed-forward network + smooth energy readout.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generativeqc.mlip.array_api_trace import TracedMlipProgram
from generativeqc.mlip.spec import EdgeGraphInputs, MlipModelSpec, trace_edge_mlip

from .._basis import _real_sph_harm_basis


@dataclass(frozen=True)
class eSENBlockParams:
    rad_w0: np.ndarray     # (n_rbf, C)
    rad_b0: np.ndarray     # (C,)
    rad_w1: np.ndarray     # (C, 5 * C) -> [w_00, w_11_s, w_22_s, w_01, w_02]
    rad_b1: np.ndarray     # (5 * C,)
    norm_g0: np.ndarray    # (C,)
    norm_g1: np.ndarray    # (C,)
    norm_g2: np.ndarray    # (C,)
    ffn_w_gate: np.ndarray # (C, 2 * C)
    ffn_w_val: np.ndarray  # (C, 2 * C)
    ffn_w_out: np.ndarray  # (2 * C, C)
    v1_lin: np.ndarray     # (C, C)
    v2_lin: np.ndarray     # (C, C)


@dataclass(frozen=True)
class eSENParams:
    species: tuple[str, ...]
    rcut: float
    n_rbf: int
    channels: int
    node_emb: np.ndarray   # (P, C)
    blocks: tuple[eSENBlockParams, ...]
    out_w0: np.ndarray     # (C, C)
    out_b0: np.ndarray     # (C,)
    out_w1: np.ndarray     # (C, 1)
    out_b1: np.ndarray     # (1,)


def make_esen_preset(
    *,
    species: typing.Sequence[str] = ("O", "H"),
    rcut: float = 5.5,
    n_blocks: int = 3,
    channels: int = 32,
    n_rbf: int = 32,
    seed: int = 2026,
) -> eSENParams:
    sp = tuple(species)
    P, C = len(sp), channels
    rng = np.random.default_rng(seed)

    def _w(d_in, d_out):
        return rng.normal(0.0, 0.2 / math.sqrt(d_in), size=(d_in, d_out)).astype(np.float64)

    blocks = tuple(
        eSENBlockParams(
            rad_w0=_w(n_rbf, C), rad_b0=np.zeros(C),
            rad_w1=_w(C, 5 * C), rad_b1=np.zeros(5 * C),
            norm_g0=np.ones(C), norm_g1=np.ones(C), norm_g2=np.ones(C),
            ffn_w_gate=_w(C, 2 * C), ffn_w_val=_w(C, 2 * C), ffn_w_out=_w(2 * C, C),
            v1_lin=_w(C, C), v2_lin=_w(C, C),
        )
        for _ in range(n_blocks)
    )
    return eSENParams(
        species=sp, rcut=rcut, n_rbf=n_rbf, channels=C,
        node_emb=rng.normal(0.0, 0.5, size=(P, C)).astype(np.float64),
        blocks=blocks,
        out_w0=_w(C, C), out_b0=np.zeros(C),
        out_w1=_w(C, 1), out_b1=np.zeros(1),
    )


def _silu(tr, x):
    return x / (1.0 + tr.exp(-x))


def load_and_trace_esen(
    source: str | Path | eSENParams = "esen",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace an eSEN (l=0,1,2 equivariant SwiGLU) potential into dynamic ``(N, E)`` TensorIR."""
    if isinstance(source, eSENParams):
        params = source
    elif str(source).strip().lower() in ("esen", "esen-s"):
        params = make_esen_preset(species=species or ("O", "H"))
    else:
        raise ValueError(f"Unsupported eSEN source '{source}'; pass 'esen' or eSENParams")

    sp = params.species
    C = params.channels
    rcut = float(params.rcut)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    centers = np.linspace(0.0, rcut, params.n_rbf, dtype=np.float64).astype(np_dt)
    gamma = float(0.5 / ((rcut / max(params.n_rbf - 1, 1)) ** 2))

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        assert g.src_idx is not None, "eSEN requires include_src_idx=True"
        dt = edge_dtype

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-12))
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r

        # C^2 polynomial envelope + Gaussian RBF
        x = tr.clip(r / rcut, 0.0, 1.0)
        x3 = x * x * x
        env = tr.where(r < rcut, 1.0 - x3 * (10.0 - 15.0 * x + 6.0 * x * x), 0.0)
        dr = r[:, None] - tr.asarray(centers, dtype=dt)[None, :]
        rbf = tr.exp(-gamma * (dr * dr)) * env[:, None]  # (E, n_rbf)

        # Real spherical harmonics: Y1 (E, 3), Y2 (E, 5)
        basis = _real_sph_harm_basis(tr, ux, uy, uz, lmax=2)
        Y1 = tr.stack(basis[1], axis=-1)  # (E, 3)
        Y2 = tr.stack(basis[2], axis=-1)  # (E, 5)

        h0 = tr.take(tr.asarray(params.node_emb.astype(np_dt), dtype=dt), g.dst_type, axis=0)  # (N, C)
        h1 = (h0[:, None, :] * 0.0) * tr.zeros((1, 3, 1), dtype=dt)
        h2 = (h0[:, None, :] * 0.0) * tr.zeros((1, 5, 1), dtype=dt)

        for blk in params.blocks:
            # Equivariant RMSNorm on l=0,1,2 with channel-last (N, 3, C) / (N, 5, C) layout
            # (eliminates 4 permute_dims transposes per block!).
            rms0 = tr.sqrt(tr.mean(h0 * h0, axis=-1, keepdims=True) + 1e-6)
            n0 = (h0 / rms0) * tr.asarray(blk.norm_g0.astype(np_dt), dtype=dt)[None, :]
            rms1 = tr.sqrt(tr.mean(tr.sum(h1 * h1, axis=1), axis=-1, keepdims=True) + 1e-6)
            n1 = (h1 / rms1[:, None, :]) * tr.asarray(blk.norm_g1.astype(np_dt), dtype=dt)[None, None, :]
            rms2 = tr.sqrt(tr.mean(tr.sum(h2 * h2, axis=1), axis=-1, keepdims=True) + 1e-6)
            n2 = (h2 / rms2[:, None, :]) * tr.asarray(blk.norm_g2.astype(np_dt), dtype=dt)[None, None, :]

            # Radial filter MLP
            rf = _silu(
                tr,
                tr.matmul(rbf, tr.asarray(blk.rad_w0.astype(np_dt), dtype=dt))
                + tr.asarray(blk.rad_b0.astype(np_dt), dtype=dt)[None, :],
            )
            rw = (
                tr.matmul(rf, tr.asarray(blk.rad_w1.astype(np_dt), dtype=dt))
                + tr.asarray(blk.rad_b1.astype(np_dt), dtype=dt)[None, :]
            ) * env[:, None]
            w00 = rw[:, 0:C]
            w11 = rw[:, C : 2 * C]
            w22 = rw[:, 2 * C : 3 * C]
            w01 = rw[:, 3 * C : 4 * C]
            w02 = rw[:, 4 * C : 5 * C]

            # Single packed (E, 9, C) gather + single packed (N, 9, C) scatter_add!
            n_all_j = tr.take(tr.concat([n0[:, None, :], n1, n2], axis=1), g.src_idx, axis=0)
            s_j = n_all_j[:, 0, :]
            v1_j = n_all_j[:, 1:4, :]
            v2_j = n_all_j[:, 4:9, :]

            m0 = (
                w00 * s_j
                + w11 * tr.sum(v1_j * Y1[:, :, None], axis=1)
                + w22 * tr.sum(v2_j * Y2[:, :, None], axis=1)
            )
            m1 = (w01 * s_j)[:, None, :] * Y1[:, :, None] + w11[:, None, :] * v1_j
            m2 = (w02 * s_j)[:, None, :] * Y2[:, :, None] + w22[:, None, :] * v2_j

            m_all = tr.scatter_add(
                tr.zeros((g.n_atoms, 9, C), dtype=dt),
                g.dst_idx,
                tr.concat([m0[:, None, :], m1, m2], axis=1),
                axis=0,
            )
            h0 = h0 + m_all[:, 0, :]
            h1 = h1 + m_all[:, 1:4, :]
            h2 = h2 + m_all[:, 4:9, :]

            # Fused SwiGLU scalar FFN (gate + val in one (C, 4C) GEMM) + direct channel-last l=1,2 linear!
            w_fgv = np.concatenate([blk.ffn_w_gate, blk.ffn_w_val], axis=1).astype(np_dt)
            fgv = tr.matmul(h0, tr.asarray(w_fgv, dtype=dt))
            gate = _silu(tr, fgv[:, 0 : 2 * C])
            val = fgv[:, 2 * C : 4 * C]
            h0 = h0 + tr.matmul(gate * val, tr.asarray(blk.ffn_w_out.astype(np_dt), dtype=dt))

            h1 = h1 + tr.matmul(h1, tr.asarray(blk.v1_lin.astype(np_dt), dtype=dt))
            h2 = h2 + tr.matmul(h2, tr.asarray(blk.v2_lin.astype(np_dt), dtype=dt))

        hr = _silu(
            tr,
            tr.matmul(h0, tr.asarray(params.out_w0.astype(np_dt), dtype=dt))
            + tr.asarray(params.out_b0.astype(np_dt), dtype=dt)[None, :],
        )
        atom_e = tr.reshape(
            tr.matmul(hr, tr.asarray(params.out_w1.astype(np_dt), dtype=dt))
            + tr.asarray(params.out_b1.astype(np_dt), dtype=dt)[None, :],
            (g.n_atoms,),
        )
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="mlip-esen",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
    )
