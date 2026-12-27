"""Pure Array-API Meta FAIR UMA (Universal Models for Atoms, MoLE) Frontend (`uma`).

Implements the core architecture of Meta FAIR's Universal Models for Atoms
(`UMA-S-1` / `UMA-M-1`, Wood et al. 2025 — Matbench Discovery & OMol25/OMat24/ODAC23/OC20
multi-domain foundation leader):
  - Smooth radial Bessel/Gaussian basis with C^2 cutoff envelope
  - Equivariant l=0 (scalar), l=1 (vector), and l=2 (quadrupolar) spherical-tensor channels
  - Mixture-of-Linear-Experts (MoLE): continuous composition-conditioned expert routing
    pi_i = softmax(W_router * c_i) blending K expert linear projections into a single
    effective dense projection with zero sparse token routing overhead on GPU TensorCores
  - Equivariant RMSNorm + SwiGLU FFN + conservative reverse-AD forces
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generative_compiler.mlip.array_api_trace import TracedMlipProgram
from generative_compiler.mlip.spec import (
    EdgeGraphInputs,
    MlipModelSpec,
    trace_edge_mlip,
)

from .._basis import _real_sph_harm_basis, _stack_channels
from ._fairchem_so3 import extract_escn_ir, trace_escn_ir
from ._param_io import resolve_architecture_mlip_params


def _is_official_uma_source(source: typing.Any) -> bool:
    if isinstance(source, UMAParams) or source is None:
        return False
    if (
        hasattr(source, "backbone")
        or hasattr(source, "predictor")
        or hasattr(source, "blocks")
        or (
            isinstance(source, tuple)
            and len(source) == 2
            and hasattr(source[0], "blocks")
        )
    ):
        return True
    raw = str(source).strip()
    low = raw.lower()
    if low in {k.lower() for k in UMA_PRESETS}:
        return False
    p = Path(raw)
    if p.suffix.lower() in (".pt", ".pth", ".ckpt"):
        return True
    return low.startswith(("uma-s-1p", "uma-m-1p"))


UMA_PRESETS: dict[str, dict[str, int | float]] = {
    "uma-s-1": {
        "n_blocks": 3,
        "channels": 32,
        "n_experts": 4,
        "n_rbf": 24,
        "rcut": 5.5,
    },
    "uma-m-1": {
        "n_blocks": 4,
        "channels": 48,
        "n_experts": 8,
        "n_rbf": 32,
        "rcut": 6.0,
    },
}


@dataclass(frozen=True)
class UMABlockParams:
    rad_w0: np.ndarray  # (n_rbf, C)
    rad_b0: np.ndarray  # (C,)
    rad_w1: np.ndarray  # (C, 5 * C)
    rad_b1: np.ndarray  # (5 * C,)
    mole_experts: np.ndarray  # (K_exp, C, C) Mixture-of-Linear-Experts bank
    v1_lin: np.ndarray  # (C, C)
    v2_lin: np.ndarray  # (C, C)
    ffn_gate: np.ndarray  # (C, 2 * C)
    ffn_val: np.ndarray  # (C, 2 * C)
    ffn_out: np.ndarray  # (2 * C, C)


@dataclass(frozen=True)
class UMAParams:
    species: tuple[str, ...]
    rcut: float
    n_rbf: int
    channels: int
    n_experts: int
    node_emb: np.ndarray  # (P, C)
    router_w: np.ndarray  # (C, K_exp)
    router_b: np.ndarray  # (K_exp,)
    blocks: tuple[UMABlockParams, ...]
    out_w0: np.ndarray  # (C, C)
    out_b0: np.ndarray  # (C,)
    out_w1: np.ndarray  # (C, 1)
    out_b1: np.ndarray  # (1,)


def make_uma_preset(
    preset: str = "uma-s-1",
    *,
    species: typing.Sequence[str] = ("O", "H"),
    seed: int = 202601,
) -> UMAParams:
    cfg = UMA_PRESETS.get(preset.lower(), UMA_PRESETS["uma-s-1"])
    sp = tuple(species)
    p_cnt = len(sp)
    c_dim = int(cfg["channels"])
    k_exp = int(cfg["n_experts"])
    n_rbf = int(cfg["n_rbf"])
    n_blk = int(cfg["n_blocks"])
    rcut = float(cfg["rcut"])
    rng = np.random.default_rng(seed)

    def _w(d_in: int, d_out: int) -> np.ndarray:
        return rng.normal(0.0, 0.2 / math.sqrt(d_in), size=(d_in, d_out)).astype(
            np.float64
        )

    blocks = tuple(
        UMABlockParams(
            rad_w0=_w(n_rbf, c_dim),
            rad_b0=np.zeros(c_dim),
            rad_w1=_w(c_dim, 5 * c_dim),
            rad_b1=np.zeros(5 * c_dim),
            mole_experts=rng.normal(
                0.0, 0.18 / math.sqrt(c_dim), size=(k_exp, c_dim, c_dim)
            ).astype(np.float64),
            v1_lin=_w(c_dim, c_dim),
            v2_lin=_w(c_dim, c_dim),
            ffn_gate=_w(c_dim, 2 * c_dim),
            ffn_val=_w(c_dim, 2 * c_dim),
            ffn_out=_w(2 * c_dim, c_dim),
        )
        for _ in range(n_blk)
    )
    return UMAParams(
        species=sp,
        rcut=rcut,
        n_rbf=n_rbf,
        channels=c_dim,
        n_experts=k_exp,
        node_emb=rng.normal(0.0, 0.45, size=(p_cnt, c_dim)).astype(np.float64),
        router_w=_w(c_dim, k_exp),
        router_b=np.zeros(k_exp),
        blocks=blocks,
        out_w0=_w(c_dim, c_dim),
        out_b0=np.zeros(c_dim),
        out_w1=_w(c_dim, 1),
        out_b1=np.zeros(1),
    )


def _silu(tr: typing.Any, x: typing.Any) -> typing.Any:
    return x * (0.5 * (1.0 + tr.tanh(0.5 * x)))


def load_and_trace_uma(
    source: str | Path | UMAParams | typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    allow_random_weights: bool = False,
    charge: int = 0,
    spin: int | None = None,
    dataset: str | None = None,
    head_name: str | None = None,
    use_ema: bool = True,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace an official Meta FAIRChem UMA (MoLE) checkpoint or user ``UMAParams`` into dynamic ``(N, E)`` TensorIR."""
    if _is_official_uma_source(source):
        ir = extract_escn_ir(
            source,
            frontend="uma",
            hf_repo="https://huggingface.co/facebook/UMA",
            species=species,
            charge=charge,
            spin=spin,
            dataset=dataset,
            head_name=head_name,
            use_ema=use_ema,
        )
        return trace_escn_ir(
            ir,
            architecture="uma-mole",
            training_level_prefix="UMA",
            edge_dtype=edge_dtype,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )

    params, used_random = resolve_architecture_mlip_params(
        source,
        frontend="uma",
        params_cls=UMAParams,
        block_cls=UMABlockParams,
        valid_presets=UMA_PRESETS.keys(),
        preset_factory=lambda name: make_uma_preset(
            name, species=species or ("O", "H")
        ),
        allow_random_weights=allow_random_weights,
    )

    sp = tuple(species) if species is not None else params.species
    rcut = float(params.rcut)
    c_dim = params.channels
    k_exp = params.n_experts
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

        # Smooth C^2 polynomial envelope: (1 - u)^3 (1 + 3u + 6u^2)
        u = tr.clip(r / rcut, 0.0, 1.0)
        om = 1.0 - u
        env = tr.where(r < rcut, (om * om * om) * (1.0 + u * (3.0 + 6.0 * u)), 0.0)
        dr = r[:, None] - tr.asarray(centers, dtype=dt)[None, :]
        rbf = tr.exp(-gamma * (dr * dr)) * env[:, None]

        sh = _real_sph_harm_basis(tr, ux, uy, uz, 2)
        y1 = _stack_channels(tr, sh[1])  # (E, 3)
        y2 = _stack_channels(tr, sh[2])  # (E, 5)

        h0 = tr.take(
            tr.asarray(params.node_emb.astype(np_dt), dtype=dt), g.dst_type, axis=0
        )
        h1 = tr.zeros((g.n_atoms, 3, c_dim), dtype=dt)
        h2 = tr.zeros((g.n_atoms, 5, c_dim), dtype=dt)

        # Composition-conditioned MoLE router weights pi_i in R^{N x K_exp}
        e_ones = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, env, axis=0
        )
        h_env = tr.scatter_add(
            tr.zeros((g.n_atoms, c_dim), dtype=dt),
            g.dst_idx,
            tr.take(h0, g.src_idx, axis=0) * env[:, None],
            axis=0,
        ) / (e_ones[:, None] + 1.0)
        logits = tr.matmul(
            h0 + 0.5 * h_env, tr.asarray(params.router_w.astype(np_dt), dtype=dt)
        ) + tr.asarray(params.router_b.astype(np_dt), dtype=dt)
        exp_l = tr.exp(tr.clip(logits, -15.0, 15.0))
        pi_mole = exp_l / (tr.sum(exp_l, axis=-1)[:, None] + 1e-12)  # (N, K_exp)

        for blk in params.blocks:
            rw = _silu(
                tr,
                tr.matmul(rbf, tr.asarray(blk.rad_w0.astype(np_dt), dtype=dt))
                + tr.asarray(blk.rad_b0.astype(np_dt), dtype=dt),
            )
            w5 = (
                tr.matmul(rw, tr.asarray(blk.rad_w1.astype(np_dt), dtype=dt))
                + tr.asarray(blk.rad_b1.astype(np_dt), dtype=dt)
            ) * env[:, None]
            w00 = w5[:, 0:c_dim]
            w11 = w5[:, c_dim : 2 * c_dim]
            w22 = w5[:, 2 * c_dim : 3 * c_dim]
            w01 = w5[:, 3 * c_dim : 4 * c_dim]
            w02 = w5[:, 4 * c_dim : 5 * c_dim]

            h0_j = tr.take(h0, g.src_idx, axis=0)
            h1_j = tr.take(h1, g.src_idx, axis=0)
            h2_j = tr.take(h2, g.src_idx, axis=0)

            # Equivariant SO(3) edge messages
            dot1 = tr.sum(h1_j * y1[:, :, None], axis=1)
            dot2 = tr.sum(h2_j * y2[:, :, None], axis=1)
            m0 = tr.scatter_add(
                tr.zeros((g.n_atoms, c_dim), dtype=dt),
                g.dst_idx,
                h0_j * w00 + dot1 * w11 + dot2 * w22,
                axis=0,
            )
            m1 = tr.scatter_add(
                tr.zeros((g.n_atoms, 3, c_dim), dtype=dt),
                g.dst_idx,
                h1_j * w11[:, None, :] + y1[:, :, None] * (h0_j * w01)[:, None, :],
                axis=0,
            )
            m2 = tr.scatter_add(
                tr.zeros((g.n_atoms, 5, c_dim), dtype=dt),
                g.dst_idx,
                h2_j * w22[:, None, :] + y2[:, :, None] * (h0_j * w02)[:, None, :],
                axis=0,
            )

            # MoLE expert blend: sum_k pi_{i,k} * (m0_i @ W_k)
            exp_flat = blk.mole_experts.reshape(k_exp, c_dim * c_dim).astype(np_dt)
            # Project m0 against all K experts at once: (N, C) @ (C, K*C) -> (N, K, C)
            w_all = (
                np.transpose(blk.mole_experts, (1, 0, 2))
                .reshape(c_dim, k_exp * c_dim)
                .astype(np_dt)
            )
            del exp_flat
            proj_k = tr.reshape(
                tr.matmul(m0, tr.asarray(w_all, dtype=dt)), (g.n_atoms, k_exp, c_dim)
            )
            m0_mole = tr.sum(proj_k * pi_mole[:, :, None], axis=1)

            h0 = h0 + m0_mole
            h1 = h1 + tr.matmul(m1, tr.asarray(blk.v1_lin.astype(np_dt), dtype=dt))
            h2 = h2 + tr.matmul(m2, tr.asarray(blk.v2_lin.astype(np_dt), dtype=dt))

            # Equivariant norm-coupled SwiGLU FFN
            v_norm = tr.sum(h1 * h1, axis=1) + tr.sum(h2 * h2, axis=1)
            rms = 1.0 / tr.sqrt(tr.mean(h0 * h0 + v_norm, axis=-1)[:, None] + 1e-6)
            x_n = h0 * rms
            gate = _silu(
                tr, tr.matmul(x_n, tr.asarray(blk.ffn_gate.astype(np_dt), dtype=dt))
            )
            val = tr.matmul(x_n, tr.asarray(blk.ffn_val.astype(np_dt), dtype=dt))
            h0 = h0 + tr.matmul(
                gate * val, tr.asarray(blk.ffn_out.astype(np_dt), dtype=dt)
            )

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
        architecture="uma-mole",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
        training_level="UMA [UNTRAINED RANDOM WEIGHTS]"
        if used_random
        else "UMA (user params)",
    )
