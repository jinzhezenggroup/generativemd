"""Pure Array-API NequIP (E(3)-equivariant l=0,1 message passing) frontend.

Implements Batzner et al. (Nature Communications 2022) NequIP architecture
using pure Array-API operations:
  - Radial Bessel basis + smooth polynomial envelope (p=6) -> 2-layer SiLU radial MLP.
  - Real spherical harmonics l=0 (scalar) and l=1 (3-vector) edge basis.
  - Equivariant Clebsch-Gordan tensor products (0x0->0, 0x1->1, 1x0->1, 1x1->0, 1x1->1)
    with gated SiLU non-linearities and residual self-interaction layers.
  - Per-species shift/scale energy readout.

Supports built-in ``"nequip-l1"`` preset or custom ``NequIPParams`` / extracted checkpoints.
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


@dataclass(frozen=True)
class NequIPLayerParams:
    """Weights for one NequIP equivariant interaction layer (l=0 scalar + l=1 vector)."""

    rad_w0: np.ndarray     # (n_bessel, rad_hidden)
    rad_b0: np.ndarray     # (rad_hidden,)
    rad_w1: np.ndarray     # (rad_hidden, 4 * C)  -> [w_00, w_01, w_10, w_11_s]
    rad_b1: np.ndarray     # (4 * C,)
    lin_s_in: np.ndarray   # (C, C)
    lin_v_in: np.ndarray   # (C, C)
    lin_s_out: np.ndarray  # (2 * C, 2 * C) -> [scalar_out, vector_gate]
    lin_s_bias: np.ndarray # (2 * C,)
    lin_v_out: np.ndarray  # (2 * C, C)
    self_s: np.ndarray     # (P, C, C)
    self_v: np.ndarray     # (P, C, C)


@dataclass(frozen=True)
class NequIPParams:
    """NequIP E(3)-equivariant potential parameter bundle (eV, Angstrom)."""

    species: tuple[str, ...]
    rcut: float
    n_bessel: int
    channels: int
    avg_num_neighbors: float
    node_emb: np.ndarray     # (P, C)
    layers: tuple[NequIPLayerParams, ...]
    readout_w0: np.ndarray   # (C, C // 2)
    readout_b0: np.ndarray   # (C // 2,)
    readout_w1: np.ndarray   # (C // 2, 1)
    readout_b1: np.ndarray   # (1,)
    atom_shift: np.ndarray   # (P,)
    atom_scale: np.ndarray   # (P,)


def make_nequip_preset(
    *,
    species: typing.Sequence[str] = ("O", "H"),
    rcut: float = 5.0,
    n_layers: int = 3,
    channels: int = 32,
    n_bessel: int = 8,
    rad_hidden: int = 64,
    seed: int = 2026,
) -> NequIPParams:
    """Create a standard NequIP (lmax=1, 3-layer) preset for tracing & benchmarking."""
    sp = tuple(species)
    P = len(sp)
    C = channels
    rng = np.random.default_rng(seed)

    def _w(*shape):
        return rng.normal(0.0, 0.25 / math.sqrt(shape[-2]), size=shape).astype(np.float64)

    layers = []
    for _ in range(n_layers):
        layers.append(
            NequIPLayerParams(
                rad_w0=_w(n_bessel, rad_hidden),
                rad_b0=np.zeros(rad_hidden, dtype=np.float64),
                rad_w1=_w(rad_hidden, 4 * C),
                rad_b1=np.zeros(4 * C, dtype=np.float64),
                lin_s_in=_w(C, C),
                lin_v_in=_w(C, C),
                lin_s_out=_w(2 * C, 2 * C),
                lin_s_bias=np.zeros(2 * C, dtype=np.float64),
                lin_v_out=_w(2 * C, C),
                self_s=_w(P, C, C),
                self_v=_w(P, C, C),
            )
        )
    return NequIPParams(
        species=sp,
        rcut=rcut,
        n_bessel=n_bessel,
        channels=C,
        avg_num_neighbors=24.0,
        node_emb=rng.normal(0.0, 0.5, size=(P, C)).astype(np.float64),
        layers=tuple(layers),
        readout_w0=_w(C, C // 2),
        readout_b0=np.zeros(C // 2, dtype=np.float64),
        readout_w1=_w(C // 2, 1),
        readout_b1=np.zeros(1, dtype=np.float64),
        atom_shift=np.zeros(P, dtype=np.float64),
        atom_scale=np.ones(P, dtype=np.float64),
    )


def _silu(tr, x):
    return x / (1.0 + tr.exp(-x))


def load_and_trace_nequip(
    source: str | Path | NequIPParams,
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    allow_random_weights: bool = False,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a NequIP E(3)-equivariant potential into dynamic ``(N, E)`` TensorIR."""
    params, used_random = resolve_architecture_mlip_params(
        source,
        frontend="nequip",
        params_cls=NequIPParams,
        block_cls=NequIPLayerParams,
        valid_presets=("nequip", "nequip-l1"),
        preset_factory=lambda _name: make_nequip_preset(species=species or ("O", "H")),
        allow_random_weights=allow_random_weights,
    )

    sp = params.species
    P = len(sp)
    C = params.channels
    rcut = float(params.rcut)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    inv_avg = 1.0 / math.sqrt(max(params.avg_num_neighbors, 1.0))

    bessel_k = (np.arange(1, params.n_bessel + 1, dtype=np.float64) * (math.pi / rcut)).astype(np_dt)
    bessel_pref = float(math.sqrt(2.0 / rcut))

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        assert g.src_idx is not None, "NequIP message passing requires include_src_idx=True"
        dt = edge_dtype

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-12))
        inv_r = 1.0 / r
        u = g.edge_vec * inv_r[:, None]  # (E, 3)

        # Smooth p=6 polynomial cutoff envelope
        x = tr.clip(r / rcut, 0.0, 1.0)
        x5 = (x * x) * (x * x) * x
        env = 1.0 - 21.0 * x5 * x + 70.0 * (x5 * x * x) - 84.0 * (x5 * x * x * x) + 35.0 * (x5 * x5)
        # Simpler exact p=6 polynomial: 1 - (p+1)(p+2)/2 x^p + p(p+2) x^(p+1) - p(p+1)/2 x^(p+2)
        x6 = x5 * x
        env = 1.0 - 28.0 * x6 + 48.0 * (x6 * x) - 21.0 * (x6 * x * x)
        env = tr.where(r < rcut, env, 0.0)

        bk = tr.asarray(bessel_k, dtype=dt)
        rbf = bessel_pref * tr.sin(r[:, None] * bk[None, :]) * inv_r[:, None] * env[:, None]  # (E, B)

        # Initial scalar (N, C) and equivariant vector (N, C, 3) node states
        s = tr.take(tr.asarray(params.node_emb.astype(np_dt), dtype=dt), g.dst_type, axis=0)
        # Anchor initial equivariant vector state to dynamic axis N via s * 0.0
        v = (s[:, :, None] * 0.0) * tr.zeros((1, 1, 3), dtype=dt)
        eye_P = tr.take(tr.asarray(np.eye(P, dtype=np_dt), dtype=dt), g.dst_type, axis=0)

        for layer in params.layers:
            # Radial MLP -> 4 scalar channel filters per edge
            rh = _silu(
                tr,
                tr.matmul(rbf, tr.asarray(layer.rad_w0.astype(np_dt), dtype=dt))
                + tr.asarray(layer.rad_b0.astype(np_dt), dtype=dt)[None, :],
            )
            rw = tr.matmul(rh, tr.asarray(layer.rad_w1.astype(np_dt), dtype=dt)) + tr.asarray(
                layer.rad_b1.astype(np_dt), dtype=dt
            )[None, :]
            w_00 = rw[:, 0:C]
            w_01 = rw[:, C : 2 * C]
            w_10 = rw[:, 2 * C : 3 * C]
            w_11 = rw[:, 3 * C : 4 * C]

            # Gather source node features
            s_j = tr.take(tr.matmul(s, tr.asarray(layer.lin_s_in.astype(np_dt), dtype=dt)), g.src_idx, axis=0)
            v_lin = tr.reshape(
                tr.matmul(
                    tr.reshape(tr.permute_dims(v, (0, 2, 1)), (g.n_atoms * 3, C)),
                    tr.asarray(layer.lin_v_in.astype(np_dt), dtype=dt),
                ),
                (g.n_atoms, 3, C),
            )
            v_lin = tr.permute_dims(v_lin, (0, 2, 1))  # (N, C, 3)
            v_j = tr.take(v_lin, g.src_idx, axis=0)    # (E, C, 3)

            # E(3) Clebsch-Gordan tensor products:
            #   0x0 -> 0: w_00 * s_j
            #   1x1 -> 0: w_11 * (v_j . u_ij)
            #   0x1 -> 1: w_01 * s_j * u_ij
            #   1x0 -> 1: w_10 * v_j
            m_s0 = w_00 * s_j
            m_s1 = w_11 * tr.sum(v_j * u[:, None, :], axis=-1)
            m_v0 = (w_01 * s_j)[:, :, None] * u[:, None, :]
            m_v1 = w_10[:, :, None] * v_j

            agg_s = inv_avg * tr.scatter_add(
                tr.zeros((g.n_atoms, 2 * C), dtype=dt), g.dst_idx, tr.concat([m_s0, m_s1], axis=-1), axis=0
            )
            agg_v = inv_avg * tr.scatter_add(
                tr.zeros((g.n_atoms, 2 * C, 3), dtype=dt), g.dst_idx, tr.concat([m_v0, m_v1], axis=1), axis=0
            )

            # Linear mixing + gated SiLU equivariant activation
            s_mix = tr.matmul(agg_s, tr.asarray(layer.lin_s_out.astype(np_dt), dtype=dt)) + tr.asarray(
                layer.lin_s_bias.astype(np_dt), dtype=dt
            )[None, :]
            s_upd = _silu(tr, s_mix[:, 0:C])
            v_gate = 1.0 / (1.0 + tr.exp(-s_mix[:, C : 2 * C]))

            v_mix = tr.permute_dims(
                tr.reshape(
                    tr.matmul(
                        tr.reshape(tr.permute_dims(agg_v, (0, 2, 1)), (g.n_atoms * 3, 2 * C)),
                        tr.asarray(layer.lin_v_out.astype(np_dt), dtype=dt),
                    ),
                    (g.n_atoms, 3, C),
                ),
                (0, 2, 1),
            )
            v_upd = v_mix * v_gate[:, :, None]

            # Per-species residual self-connection
            self_s_list = [tr.matmul(s, tr.asarray(layer.self_s[a].astype(np_dt), dtype=dt)) for a in range(P)]
            s_res = tr.sum(tr.stack(self_s_list, axis=1) * eye_P[:, :, None], axis=1)
            s = s_res + s_upd
            v = v + v_upd

        # Readout MLP + per-species shift/scale
        hr = _silu(
            tr,
            tr.matmul(s, tr.asarray(params.readout_w0.astype(np_dt), dtype=dt))
            + tr.asarray(params.readout_b0.astype(np_dt), dtype=dt)[None, :],
        )
        e_raw = tr.reshape(
            tr.matmul(hr, tr.asarray(params.readout_w1.astype(np_dt), dtype=dt))
            + tr.asarray(params.readout_b1.astype(np_dt), dtype=dt)[None, :],
            (g.n_atoms,),
        )
        scale_i = tr.take(tr.asarray(params.atom_scale.astype(np_dt), dtype=dt), g.dst_type, axis=0)
        shift_i = tr.take(tr.asarray(params.atom_shift.astype(np_dt), dtype=dt), g.dst_type, axis=0)
        atom_e = e_raw * scale_i + shift_i
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="mlip-nequip",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
        training_level="NequIP [UNTRAINED RANDOM WEIGHTS]" if used_random else "NequIP (user params)",
    )
