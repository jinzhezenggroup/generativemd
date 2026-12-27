"""Pure Array-API Strictly-Local Edge-Equivariant Allegro Frontend (`allegro`).

Implements Musaelian et al. (Nature Commun. 14, 579 (2023)) strictly-local
many-body equivariant tensor-product potential (`Allegro`):
  - Strictly local receptive field (`halo_layers = 1`, zero inter-node message passing!)
    enabling linear multi-node spatial domain-decomposition scaling without multi-hop halos
  - Two coupled per-edge tracks:
      1. Scalar invariant track x_ij in R^{E x C}
      2. Equivariant spherical-tensor track V_ij^{(l=1,2)} in R^{E x (3+5) x C}
  - Iterated center-atom equivariant environment contraction:
      E_i^{(l)} = sum_{k in N(i)} w(x_ik) Y^{(l)}(u_ik),
      contracted with V_ij^{(l)} via SO(3) inner & cross products to inject arbitrarily
      high body-order angular correlations in exact O(E) time!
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
from ._param_io import resolve_architecture_mlip_params

ALLEGRO_PRESETS: dict[str, dict[str, int | float]] = {
    "allegro-l1": {"n_layers": 2, "channels": 32, "n_rbf": 24, "rcut": 5.0},
    "allegro-l2": {"n_layers": 3, "channels": 32, "n_rbf": 32, "rcut": 5.5},
}


@dataclass(frozen=True)
class AllegroLayerParams:
    env_w: np.ndarray      # (C, 2 * C) weights producing l=1 and l=2 environment projections
    tp_lin1: np.ndarray    # (C, C)
    tp_lin2: np.ndarray    # (C, C)
    latent_w0: np.ndarray  # (3 * C, C) scalar track update from [x_ij, <V1, E1>, <V2, E2>]
    latent_b0: np.ndarray  # (C,)
    latent_w1: np.ndarray  # (C, C)
    latent_b1: np.ndarray  # (C,)
    v_gate: np.ndarray     # (C, 2 * C) scalar gating of V1 and V2 tracks


@dataclass(frozen=True)
class AllegroParams:
    species: tuple[str, ...]
    rcut: float
    n_rbf: int
    channels: int
    pair_emb: np.ndarray   # (P, P, C)
    rad_w: np.ndarray      # (n_rbf, C)
    layers: tuple[AllegroLayerParams, ...]
    out_w0: np.ndarray
    out_b0: np.ndarray
    out_w1: np.ndarray
    out_b1: np.ndarray


def make_allegro_preset(
    preset: str = "allegro-l2",
    *,
    species: typing.Sequence[str] = ("Si", "O"),
    seed: int = 202605,
) -> AllegroParams:
    cfg = ALLEGRO_PRESETS.get(preset.lower(), ALLEGRO_PRESETS["allegro-l2"])
    sp = tuple(species)
    p_cnt = len(sp)
    c_dim = int(cfg["channels"])
    n_rbf = int(cfg["n_rbf"])
    n_lyr = int(cfg["n_layers"])
    rcut = float(cfg["rcut"])
    rng = np.random.default_rng(seed)

    def _w(d_in: int, d_out: int) -> np.ndarray:
        return rng.normal(0.0, 0.2 / math.sqrt(d_in), size=(d_in, d_out)).astype(np.float64)

    layers = tuple(
        AllegroLayerParams(
            env_w=_w(c_dim, 2 * c_dim),
            tp_lin1=_w(c_dim, c_dim),
            tp_lin2=_w(c_dim, c_dim),
            latent_w0=_w(3 * c_dim, c_dim),
            latent_b0=np.zeros(c_dim),
            latent_w1=_w(c_dim, c_dim),
            latent_b1=np.zeros(c_dim),
            v_gate=_w(c_dim, 2 * c_dim),
        )
        for _ in range(n_lyr)
    )
    return AllegroParams(
        species=sp,
        rcut=rcut,
        n_rbf=n_rbf,
        channels=c_dim,
        pair_emb=rng.normal(0.0, 0.4, size=(p_cnt, p_cnt, c_dim)).astype(np.float64),
        rad_w=_w(n_rbf, c_dim),
        layers=layers,
        out_w0=_w(c_dim, c_dim),
        out_b0=np.zeros(c_dim),
        out_w1=_w(c_dim, 1),
        out_b1=np.zeros(1),
    )


def _silu(tr: typing.Any, x: typing.Any) -> typing.Any:
    return x * (0.5 * (1.0 + tr.tanh(0.5 * x)))


def load_and_trace_allegro(
    source: str | Path | AllegroParams,
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    allow_random_weights: bool = False,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a strictly-local Allegro equivariant potential into dynamic ``(N, E)`` TensorIR."""
    params, used_random = resolve_architecture_mlip_params(
        source,
        frontend="allegro",
        params_cls=AllegroParams,
        block_cls=AllegroLayerParams,
        valid_presets=ALLEGRO_PRESETS.keys(),
        preset_factory=lambda name: make_allegro_preset(name, species=species or ("Si", "O")),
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
        tr = g.tracer
        dt = edge_dtype
        pidx = [(0, g.dst_type_e), (1, g.src_type_e)]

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
        y1 = _stack_channels(tr, sh[1])  # (E, 3)
        y2 = _stack_channels(tr, sh[2])  # (E, 5)

        p_emb = tr.indexed_select(tr.asarray(params.pair_emb.astype(np_dt), dtype=dt), pidx)
        x_lat = (_silu(tr, tr.matmul(rbf, tr.asarray(params.rad_w.astype(np_dt), dtype=dt))) * p_emb) * env[:, None]
        v1 = y1[:, :, None] * x_lat[:, None, :]
        v2 = y2[:, :, None] * x_lat[:, None, :]

        for lyr in params.layers:
            ew = tr.matmul(x_lat, tr.asarray(lyr.env_w.astype(np_dt), dtype=dt)) * env[:, None]
            ew1 = ew[:, 0:c_dim]
            ew2 = ew[:, c_dim : 2 * c_dim]

            env1_node = tr.scatter_add(
                tr.zeros((g.n_atoms, 3, c_dim), dtype=dt),
                g.dst_idx,
                y1[:, :, None] * ew1[:, None, :],
                axis=0,
            )
            env2_node = tr.scatter_add(
                tr.zeros((g.n_atoms, 5, c_dim), dtype=dt),
                g.dst_idx,
                y2[:, :, None] * ew2[:, None, :],
                axis=0,
            )
            e1_i = tr.matmul(tr.take(env1_node, g.dst_idx, axis=0), tr.asarray(lyr.tp_lin1.astype(np_dt), dtype=dt))
            e2_i = tr.matmul(tr.take(env2_node, g.dst_idx, axis=0), tr.asarray(lyr.tp_lin2.astype(np_dt), dtype=dt))

            # l x l -> 0 invariant contractions + l=1 x l=1 -> l=1 axial vector cross product!
            inv1 = tr.sum(v1 * e1_i, axis=1)
            inv2 = tr.sum(v2 * e2_i, axis=1)
            cross_x = v1[:, 1, :] * e1_i[:, 2, :] - v1[:, 2, :] * e1_i[:, 1, :]
            cross_y = v1[:, 2, :] * e1_i[:, 0, :] - v1[:, 0, :] * e1_i[:, 2, :]
            cross_z = v1[:, 0, :] * e1_i[:, 1, :] - v1[:, 1, :] * e1_i[:, 0, :]
            v1_cross = tr.stack([cross_x, cross_y, cross_z], axis=1)

            cat_s = tr.concat([x_lat, inv1, inv2], axis=-1)
            dx = _silu(
                tr,
                tr.matmul(cat_s, tr.asarray(lyr.latent_w0.astype(np_dt), dtype=dt))
                + tr.asarray(lyr.latent_b0.astype(np_dt), dtype=dt),
            )
            dx = _silu(
                tr,
                tr.matmul(dx, tr.asarray(lyr.latent_w1.astype(np_dt), dtype=dt))
                + tr.asarray(lyr.latent_b1.astype(np_dt), dtype=dt),
            )
            x_lat = x_lat + dx * env[:, None]

            gates = tr.matmul(x_lat, tr.asarray(lyr.v_gate.astype(np_dt), dtype=dt)) * env[:, None]
            g1 = gates[:, 0:c_dim]
            g2 = gates[:, c_dim : 2 * c_dim]
            v1 = v1 * (1.0 + 0.25 * g1[:, None, :]) + 0.25 * v1_cross + y1[:, :, None] * (0.25 * g1)[:, None, :]
            v2 = v2 * (1.0 + 0.25 * g2[:, None, :]) + y2[:, :, None] * (0.25 * g2)[:, None, :]

        e_h = _silu(
            tr,
            tr.matmul(x_lat, tr.asarray(params.out_w0.astype(np_dt), dtype=dt))
            + tr.asarray(params.out_b0.astype(np_dt), dtype=dt),
        )
        e_edge = tr.reshape(
            tr.matmul(e_h, tr.asarray(params.out_w1.astype(np_dt), dtype=dt))
            + tr.asarray(params.out_b1.astype(np_dt), dtype=dt),
            (g.n_edges,),
        ) * env
        # Strictly local: include_src_idx=False -> zero reverse neighbor-node scatter needed!
        atom_e = tr.scatter_add(tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, e_edge, axis=0)
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="allegro",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
        training_level="Allegro [UNTRAINED RANDOM WEIGHTS]" if used_random else "Allegro (user params)",
    )
