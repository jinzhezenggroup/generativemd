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
from ._param_io import resolve_architecture_mlip_params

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
    source: str | Path | MatterSimParams,
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    allow_random_weights: bool = False,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a Microsoft MatterSim O(E) 3-body GNN into dynamic ``(N, E)`` TensorIR."""
    params, used_random = resolve_architecture_mlip_params(
        source,
        frontend="mattersim",
        params_cls=MatterSimParams,
        block_cls=MatterSimBlockParams,
        valid_presets=MATTERSIM_PRESETS.keys(),
        preset_factory=lambda name: make_mattersim_preset(name, species=species or ("Si", "O")),
        allow_random_weights=allow_random_weights,
    )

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

        v_node = tr.take(tr.asarray(params.node_emb.astype(np_dt), dtype=dt), g.dst_type, axis=0)
        e_feat = _silu(tr, tr.matmul(sbf, tr.asarray(params.edge_init.astype(np_dt), dtype=dt))) * env[:, None]

        for blk in params.blocks:
            # Exact O(E) 3-body angular contraction per Legendre degree l = 0..lmax
            rad_l = tr.matmul(sbf, tr.asarray(blk.w_3b_rad.astype(np_dt), dtype=dt)) * env[:, None]
            zeta_cols: list[typing.Any] = []
            for l_deg in range(lmax + 1):
                z_l = _stack_channels(tr, sh[l_deg])  # (E, 2*l+1)
                rl = rad_l[:, l_deg : l_deg + 1]
                m_l = tr.scatter_add(
                    tr.zeros((g.n_atoms, 2 * l_deg + 1), dtype=dt),
                    g.dst_idx,
                    z_l * rl,
                    axis=0,
                )
                m_l_i = tr.take(m_l, g.dst_idx, axis=0)
                # Subtract self-edge k = j (where P_l(1) == 1)
                ang_l = tr.sum(z_l * m_l_i, axis=-1) - rad_l[:, l_deg]
                zeta_cols.append(ang_l)

            zeta_mat = _stack_channels(tr, zeta_cols)  # (E, L+1)
            three_body = tr.matmul(zeta_mat, tr.asarray(blk.w_3b_proj.astype(np_dt), dtype=dt)) * env[:, None]

            vi = tr.take(v_node, g.dst_idx, axis=0)
            vj = tr.take(v_node, g.src_idx, axis=0)
            cat_e = tr.concat([vi, vj, e_feat], axis=-1)

            eg = _sigmoid(tr, tr.matmul(cat_e, tr.asarray(blk.edge_gate.astype(np_dt), dtype=dt)))
            ev = _silu(tr, tr.matmul(cat_e, tr.asarray(blk.edge_val.astype(np_dt), dtype=dt)) + three_body)
            e_feat = e_feat + (eg * ev) * env[:, None]

            cat_n = tr.concat([vi, vj, e_feat], axis=-1)
            ng = _sigmoid(tr, tr.matmul(cat_n, tr.asarray(blk.node_gate.astype(np_dt), dtype=dt)))
            nv = _silu(tr, tr.matmul(cat_n, tr.asarray(blk.node_val.astype(np_dt), dtype=dt)))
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
        training_level="MatterSim [UNTRAINED RANDOM WEIGHTS]" if used_random else "MatterSim (user params)",
    )
