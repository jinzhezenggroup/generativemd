"""Pure Array-API PET-MAD / UPET (Point-Edge Transformer) Frontend (`pet`).

Implements the EPFL Ceriotti Lab Point-Edge Transformer architecture
(Pozdnyakov & Ceriotti, NeurIPS 2023; Mazitov et al. 2025 `PET-MAD` / `UPET`
universal materials & molecular Transformer on Matbench Discovery):
  - Directed edge tokens initialized from radial basis + species embeddings
    together with Cartesian displacement geometric channels r_ij in R^{3 x C}
  - Local edge-neighborhood attention & Cartesian inner-product geometric coupling
    around each central atom i (preserving continuous smoothness at r = rcut via
    smooth C^2 cutoff weights and O(E) center-pooled attention)
  - Multi-layer residual SwiGLU edge-token refinement + edge-summed atomic energy
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generativeqc.mlip.array_api_trace import TracedMlipProgram
from generativeqc.mlip.spec import EdgeGraphInputs, MlipModelSpec, trace_edge_mlip

from ._param_io import resolve_architecture_mlip_params

PET_PRESETS: dict[str, dict[str, int | float]] = {
    "pet-mad": {"n_layers": 3, "channels": 32, "n_rbf": 24, "rcut": 5.2},
    "upet-omat": {"n_layers": 4, "channels": 48, "n_rbf": 32, "rcut": 5.5},
}


@dataclass(frozen=True)
class PETLayerParams:
    w_vec_q: np.ndarray   # (C, C) Cartesian vector query projection
    w_vec_k: np.ndarray   # (C, C) Cartesian vector key projection
    w_tok_k: np.ndarray   # (C, C) scalar edge-token key projection
    w_tok_v: np.ndarray   # (C, C) scalar edge-token value projection
    w_ctx: np.ndarray     # (2 * C, C) combined scalar + geometric inner-product update
    w_rev: np.ndarray     # (C, C) reverse-direction node message coupling
    ffn_gate: np.ndarray  # (C, 2 * C)
    ffn_val: np.ndarray   # (C, 2 * C)
    ffn_out: np.ndarray   # (2 * C, C)


@dataclass(frozen=True)
class PETParams:
    species: tuple[str, ...]
    rcut: float
    n_rbf: int
    channels: int
    sp_emb: np.ndarray    # (P, C)
    rad_init: np.ndarray  # (n_rbf, C)
    vec_init: np.ndarray  # (n_rbf, C)
    layers: tuple[PETLayerParams, ...]
    out_w0: np.ndarray
    out_b0: np.ndarray
    out_w1: np.ndarray
    out_b1: np.ndarray


def make_pet_preset(
    preset: str = "pet-mad",
    *,
    species: typing.Sequence[str] = ("Si", "O"),
    seed: int = 202604,
) -> PETParams:
    cfg = PET_PRESETS.get(preset.lower(), PET_PRESETS["pet-mad"])
    sp = tuple(species)
    c_dim = int(cfg["channels"])
    n_rbf = int(cfg["n_rbf"])
    n_lyr = int(cfg["n_layers"])
    rcut = float(cfg["rcut"])
    rng = np.random.default_rng(seed)

    def _w(d_in: int, d_out: int) -> np.ndarray:
        return rng.normal(0.0, 0.2 / math.sqrt(d_in), size=(d_in, d_out)).astype(np.float64)

    layers = tuple(
        PETLayerParams(
            w_vec_q=_w(c_dim, c_dim),
            w_vec_k=_w(c_dim, c_dim),
            w_tok_k=_w(c_dim, c_dim),
            w_tok_v=_w(c_dim, c_dim),
            w_ctx=_w(2 * c_dim, c_dim),
            w_rev=_w(c_dim, c_dim),
            ffn_gate=_w(c_dim, 2 * c_dim),
            ffn_val=_w(c_dim, 2 * c_dim),
            ffn_out=_w(2 * c_dim, c_dim),
        )
        for _ in range(n_lyr)
    )
    return PETParams(
        species=sp,
        rcut=rcut,
        n_rbf=n_rbf,
        channels=c_dim,
        sp_emb=rng.normal(0.0, 0.45, size=(len(sp), c_dim)).astype(np.float64),
        rad_init=_w(n_rbf, c_dim),
        vec_init=_w(n_rbf, c_dim),
        layers=layers,
        out_w0=_w(c_dim, c_dim),
        out_b0=np.zeros(c_dim),
        out_w1=_w(c_dim, 1),
        out_b1=np.zeros(1),
    )


def _silu(tr: typing.Any, x: typing.Any) -> typing.Any:
    return x * (0.5 * (1.0 + tr.tanh(0.5 * x)))


def load_and_trace_pet(
    source: str | Path | PETParams,
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    allow_random_weights: bool = False,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a Point-Edge Transformer (`PET-MAD` / `UPET`) into dynamic ``(N, E)`` TensorIR."""
    params, used_random = resolve_architecture_mlip_params(
        source,
        frontend="pet",
        params_cls=PETParams,
        block_cls=PETLayerParams,
        valid_presets=PET_PRESETS.keys(),
        preset_factory=lambda name: make_pet_preset(name, species=species or ("Si", "O")),
        allow_random_weights=allow_random_weights,
    )

    sp = tuple(species) if species is not None else params.species
    rcut = float(params.rcut)
    c_dim = params.channels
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
        u = tr.clip(r / rcut, 0.0, 1.0)
        om = 1.0 - u
        env = tr.where(r < rcut, (om * om * om) * (1.0 + u * (3.0 + 6.0 * u)), 0.0)

        dr = r[:, None] - tr.asarray(centers, dtype=dt)[None, :]
        rbf = tr.exp(-gamma * (dr * dr)) * env[:, None]

        sp_tbl = tr.asarray(params.sp_emb.astype(np_dt), dtype=dt)
        emb_i = tr.take(sp_tbl, g.dst_type_e, axis=0)
        emb_j = tr.take(sp_tbl, g.src_type_e, axis=0)

        # Edge scalar token t_ij in R^{E x C} and Cartesian geometric channel vec_ij in R^{E x 3 x C}
        tok = (_silu(tr, tr.matmul(rbf, tr.asarray(params.rad_init.astype(np_dt), dtype=dt))) + 0.5 * (emb_i + emb_j)) * env[:, None]
        v_scale = tr.matmul(rbf, tr.asarray(params.vec_init.astype(np_dt), dtype=dt)) * env[:, None]
        vec_e = g.edge_vec[:, :, None] * v_scale[:, None, :]

        for lyr in params.layers:
            # Linearized O(E) Point-Edge Transformer neighborhood attention around central atom i:
            # Aggregates key-weighted scalar & Cartesian vector summaries at atom i, then contracts
            # each edge's query vector against the local geometric frame (exact SO(3) invariance!).
            k_gate = 0.5 * (1.0 + tr.tanh(0.5 * tr.matmul(tok, tr.asarray(lyr.w_tok_k.astype(np_dt), dtype=dt)))) * env[:, None]
            v_tok = tr.matmul(tok, tr.asarray(lyr.w_tok_v.astype(np_dt), dtype=dt)) * k_gate
            vk_e = tr.matmul(vec_e, tr.asarray(lyr.w_vec_k.astype(np_dt), dtype=dt)) * k_gate[:, None, :]

            node_s = tr.scatter_add(tr.zeros((g.n_atoms, c_dim), dtype=dt), g.dst_idx, v_tok, axis=0)
            node_v = tr.scatter_add(tr.zeros((g.n_atoms, 3, c_dim), dtype=dt), g.dst_idx, vk_e, axis=0)

            vq_e = tr.matmul(vec_e, tr.asarray(lyr.w_vec_q.astype(np_dt), dtype=dt))
            geom_dot = tr.sum(vq_e * tr.take(node_v, g.dst_idx, axis=0), axis=1)  # (E, C) SO(3)-invariant!

            # Message-passing coupling from neighbor atom j's pooled edge state
            rev_j = tr.matmul(tr.take(node_s, g.src_idx, axis=0), tr.asarray(lyr.w_rev.astype(np_dt), dtype=dt))
            ctx_in = tr.concat([tr.take(node_s, g.dst_idx, axis=0) + rev_j, geom_dot], axis=-1)
            tok = tok + _silu(tr, tr.matmul(ctx_in, tr.asarray(lyr.w_ctx.astype(np_dt), dtype=dt))) * env[:, None]

            rms = 1.0 / tr.sqrt(tr.mean(tok * tok, axis=-1)[:, None] + 1e-6)
            tn = tok * rms
            gate = _silu(tr, tr.matmul(tn, tr.asarray(lyr.ffn_gate.astype(np_dt), dtype=dt)))
            val = tr.matmul(tn, tr.asarray(lyr.ffn_val.astype(np_dt), dtype=dt))
            tok = tok + (tr.matmul(gate * val, tr.asarray(lyr.ffn_out.astype(np_dt), dtype=dt))) * env[:, None]

        e_h = _silu(
            tr,
            tr.matmul(tok, tr.asarray(params.out_w0.astype(np_dt), dtype=dt))
            + tr.asarray(params.out_b0.astype(np_dt), dtype=dt),
        )
        e_edge = tr.reshape(
            tr.matmul(e_h, tr.asarray(params.out_w1.astype(np_dt), dtype=dt))
            + tr.asarray(params.out_b1.astype(np_dt), dtype=dt),
            (g.n_edges,),
        ) * env
        atom_e = tr.scatter_add(tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, e_edge, axis=0)
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="pet-transformer",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
        training_level="PET [UNTRAINED RANDOM WEIGHTS]" if used_random else "PET (user params)",
    )
