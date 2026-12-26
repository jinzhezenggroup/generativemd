"""Pure Array-API PaiNN (Polarizable Atom Interaction Neural Network) frontend.

Implements Schütt, Unke & Gastegger (ICML 2021) PaiNN:
  - Alternating equivariant Message blocks (scalar s_i + 3-vector v_i with Bessel
    radial filters + cosine cutoff) and equivariant Update blocks (norm-gated
    vector-scalar cross-coupling).
  - 100% O(E) message passing compiling cleanly to fused CUDA kernels.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generativeqc.mlip.array_api_trace import TracedMlipProgram
from generativeqc.mlip.spec import EdgeGraphInputs, MlipModelSpec, trace_edge_mlip


@dataclass(frozen=True)
class PaiNNLayerParams:
    # Message block
    msg_s_w0: np.ndarray   # (F, F)
    msg_s_b0: np.ndarray   # (F,)
    msg_s_w1: np.ndarray   # (F, 3 * F)
    msg_s_b1: np.ndarray   # (3 * F,)
    rbf_w: np.ndarray      # (n_rbf, 3 * F)
    rbf_b: np.ndarray      # (3 * F,)
    # Update block
    upd_U: np.ndarray      # (F, F)
    upd_V: np.ndarray      # (F, F)
    upd_a_w0: np.ndarray   # (2 * F, F)
    upd_a_b0: np.ndarray   # (F,)
    upd_a_w1: np.ndarray   # (F, 3 * F)
    upd_a_b1: np.ndarray   # (3 * F,)


@dataclass(frozen=True)
class PaiNNParams:
    species: tuple[str, ...]
    rcut: float
    n_rbf: int
    features: int
    node_emb: np.ndarray   # (P, F)
    layers: tuple[PaiNNLayerParams, ...]
    out_w0: np.ndarray     # (F, F // 2)
    out_b0: np.ndarray     # (F // 2,)
    out_w1: np.ndarray     # (F // 2, 1)
    out_b1: np.ndarray     # (1,)


def make_painn_preset(
    *,
    species: typing.Sequence[str] = ("O", "H"),
    rcut: float = 5.0,
    n_layers: int = 3,
    features: int = 64,
    n_rbf: int = 20,
    seed: int = 2026,
) -> PaiNNParams:
    sp = tuple(species)
    P, F = len(sp), features
    rng = np.random.default_rng(seed)

    def _w(d_in, d_out):
        return rng.normal(0.0, 0.2 / math.sqrt(d_in), size=(d_in, d_out)).astype(np.float64)

    layers = tuple(
        PaiNNLayerParams(
            msg_s_w0=_w(F, F), msg_s_b0=np.zeros(F),
            msg_s_w1=_w(F, 3 * F), msg_s_b1=np.zeros(3 * F),
            rbf_w=_w(n_rbf, 3 * F), rbf_b=np.zeros(3 * F),
            upd_U=_w(F, F), upd_V=_w(F, F),
            upd_a_w0=_w(2 * F, F), upd_a_b0=np.zeros(F),
            upd_a_w1=_w(F, 3 * F), upd_a_b1=np.zeros(3 * F),
        )
        for _ in range(n_layers)
    )
    return PaiNNParams(
        species=sp, rcut=rcut, n_rbf=n_rbf, features=F,
        node_emb=rng.normal(0.0, 0.5, size=(P, F)).astype(np.float64),
        layers=layers,
        out_w0=_w(F, F // 2), out_b0=np.zeros(F // 2),
        out_w1=_w(F // 2, 1), out_b1=np.zeros(1),
    )


def _silu(tr, x):
    return x / (1.0 + tr.exp(-x))


def load_and_trace_painn(
    source: str | Path | PaiNNParams = "painn",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a PaiNN equivariant potential into dynamic ``(N, E)`` TensorIR."""
    if isinstance(source, PaiNNParams):
        params = source
    elif str(source).strip().lower() == "painn":
        params = make_painn_preset(species=species or ("O", "H"))
    else:
        raise ValueError(f"Unsupported PaiNN source '{source}'; pass 'painn' or PaiNNParams")

    sp = params.species
    F = params.features
    rcut = float(params.rcut)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    bessel_k = (np.arange(1, params.n_rbf + 1, dtype=np.float64) * (math.pi / rcut)).astype(np_dt)
    inv_rc = math.pi / rcut

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        assert g.src_idx is not None, "PaiNN requires include_src_idx=True"
        dt = edge_dtype

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-12))
        inv_r = 1.0 / r
        u = g.edge_vec * inv_r[:, None]  # (E, 3)

        fcut = tr.where(r < rcut, 0.5 * (tr.cos(r * inv_rc) + 1.0), 0.0)
        bk = tr.asarray(bessel_k, dtype=dt)
        rbf = (tr.sin(r[:, None] * bk[None, :]) * inv_r[:, None]) * fcut[:, None]  # (E, n_rbf)

        s = tr.take(tr.asarray(params.node_emb.astype(np_dt), dtype=dt), g.dst_type, axis=0)
        # Channel-last (N, 3, F) layout eliminates 4 permute_dims transposes per layer!
        v = (s[:, None, :] * 0.0) * tr.zeros((1, 3, 1), dtype=dt)

        for layer in params.layers:
            # --- Message block ---
            phi_s = _silu(
                tr,
                tr.matmul(s, tr.asarray(layer.msg_s_w0.astype(np_dt), dtype=dt))
                + tr.asarray(layer.msg_s_b0.astype(np_dt), dtype=dt)[None, :],
            )
            phi_s = tr.matmul(phi_s, tr.asarray(layer.msg_s_w1.astype(np_dt), dtype=dt)) + tr.asarray(
                layer.msg_s_b1.astype(np_dt), dtype=dt
            )[None, :]
            # Single packed (E, 6, F) src_idx gather for [phi_s (3, F), v (3, F)]!
            src_pack = tr.take(
                tr.concat([tr.reshape(phi_s, (g.n_atoms, 3, F)), v], axis=1),
                g.src_idx,
                axis=0,
            )  # (E, 6, F)
            phi_j = tr.reshape(src_pack[:, 0:3, :], (g.n_edges, 3 * F))
            v_j = src_pack[:, 3:6, :]
            W_e = (
                tr.matmul(rbf, tr.asarray(layer.rbf_w.astype(np_dt), dtype=dt))
                + tr.asarray(layer.rbf_b.astype(np_dt), dtype=dt)[None, :]
            ) * fcut[:, None]
            x_e = phi_j * W_e  # (E, 3*F)
            x_vv = x_e[:, 0:F]
            x_vs = x_e[:, F : 2 * F]
            x_ss = x_e[:, 2 * F : 3 * F]

            dv_e = x_vv[:, None, :] * v_j + x_vs[:, None, :] * u[:, :, None]
            # Single packed (N, 4, F) scatter_add for [x_ss, dv_e]!
            sv_acc = tr.scatter_add(
                tr.zeros((g.n_atoms, 4, F), dtype=dt),
                g.dst_idx,
                tr.concat([x_ss[:, None, :], dv_e], axis=1),
                axis=0,
            )
            s = s + sv_acc[:, 0, :]
            v = v + sv_acc[:, 1:4, :]

            # --- Update block (fused U+V GEMM on channel-last (N, 3, F)!) ---
            w_uv = np.concatenate([layer.upd_U, layer.upd_V], axis=1).astype(np_dt)
            uv = tr.matmul(v, tr.asarray(w_uv, dtype=dt))  # (N, 3, 2*F)
            Uv = uv[:, :, 0:F]
            Vv = uv[:, :, F : 2 * F]
            Vv_norm = tr.sqrt(tr.sum(Vv * Vv, axis=1) + 1e-8)
            Uv_dot_Vv = tr.sum(Uv * Vv, axis=1)

            a_in = tr.concat([s, Vv_norm], axis=-1)
            a_h = _silu(
                tr,
                tr.matmul(a_in, tr.asarray(layer.upd_a_w0.astype(np_dt), dtype=dt))
                + tr.asarray(layer.upd_a_b0.astype(np_dt), dtype=dt)[None, :],
            )
            a_out = tr.matmul(a_h, tr.asarray(layer.upd_a_w1.astype(np_dt), dtype=dt)) + tr.asarray(
                layer.upd_a_b1.astype(np_dt), dtype=dt
            )[None, :]
            a_vv = a_out[:, 0:F]
            a_sv = a_out[:, F : 2 * F]
            a_ss = a_out[:, 2 * F : 3 * F]

            v = v + a_vv[:, None, :] * Uv
            s = s + a_ss + a_sv * Uv_dot_Vv

        hr = _silu(
            tr,
            tr.matmul(s, tr.asarray(params.out_w0.astype(np_dt), dtype=dt))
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
        architecture="mlip-painn",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
    )
