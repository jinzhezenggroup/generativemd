"""Pure Array-API GRACE (Graph Atomic Cluster Expansion) frontend.

Implements the GRACE-1L / GRACE-2L (Bochkarev, Lysogorskiy & Drautz, PRX 2024 —
top Matbench Discovery architecture) design in pure Array API:
  - Radial Chebyshev basis with smooth cosine cutoff × real spherical harmonics ``Y_lm`` (l=0..lmax).
  - Node-level atomic basis ``A_{i, c, lm} = sum_j R_{ij, c} Y_{lm}(u_ij)`` (single O(E) scatter_add!).
  - Exact rotational-invariant body-order 2/3 power-spectrum & symmetric product contractions
    ``B^{(2)}_{i, l} = sum_m A_{i, lm}^2``, mixed across radial channels via linear projections.
  - Multi-layer graph ACE message passing (GRACE-2L) + residual energy readout MLP.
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


@dataclass(frozen=True)
class GRACEParams:
    species: tuple[str, ...]
    rcut: float
    lmax: int
    n_rad: int
    n_layers: int
    channels: int
    # Pair-species radial mixing weights [n_layers][P, P, n_rad, C]
    rad_mix: tuple[np.ndarray, ...]
    # Layer body-order invariant MLP weights
    mlp_w0: tuple[np.ndarray, ...]
    mlp_b0: tuple[np.ndarray, ...]
    mlp_w1: tuple[np.ndarray, ...]
    mlp_b1: tuple[np.ndarray, ...]
    # Edge modulation from previous layer node features (for layers >= 1)
    edge_mod_w: tuple[np.ndarray, ...]
    readout_w: np.ndarray  # (C, 1)
    readout_b: np.ndarray  # (1,)


def make_grace_preset(
    variant: str = "grace-2l",
    *,
    species: typing.Sequence[str] = ("O", "H"),
    rcut: float = 5.5,
    lmax: int = 3,
    n_rad: int = 8,
    channels: int = 32,
    seed: int = 2026,
) -> GRACEParams:
    sp = tuple(species)
    P, C = len(sp), channels
    n_layers = 1 if "1l" in variant.lower() else 2
    n_l = lmax + 1
    rng = np.random.default_rng(seed)

    def _w(*shape):
        return rng.normal(0.0, 0.2 / math.sqrt(shape[-2]), size=shape).astype(np.float64)

    rad_mix = tuple(_w(P, P, n_rad, C) for _ in range(n_layers))
    in_dim = n_l * C + C  # power spectrum per l + linear l=0 invariant
    mlp_w0 = tuple(_w(in_dim, C) for _ in range(n_layers))
    mlp_b0 = tuple(np.zeros(C, dtype=np.float64) for _ in range(n_layers))
    mlp_w1 = tuple(_w(C, C) for _ in range(n_layers))
    mlp_b1 = tuple(np.zeros(C, dtype=np.float64) for _ in range(n_layers))
    edge_mod_w = tuple(_w(C, C) for _ in range(max(0, n_layers - 1)))
    return GRACEParams(
        species=sp, rcut=rcut, lmax=lmax, n_rad=n_rad, n_layers=n_layers, channels=C,
        rad_mix=rad_mix, mlp_w0=mlp_w0, mlp_b0=mlp_b0, mlp_w1=mlp_w1, mlp_b1=mlp_b1,
        edge_mod_w=edge_mod_w,
        readout_w=_w(C, 1), readout_b=np.zeros(1, dtype=np.float64),
    )


def _silu(tr, x):
    return x / (1.0 + tr.exp(-x))


def load_and_trace_grace(
    source: str | Path | GRACEParams,
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    allow_random_weights: bool = False,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a GRACE-1L / GRACE-2L graph ACE potential into dynamic ``(N, E)`` TensorIR."""
    params, used_random = resolve_architecture_mlip_params(
        source,
        frontend="grace",
        params_cls=GRACEParams,
        valid_presets=("grace", "grace-1l", "grace-2l"),
        preset_factory=lambda name: make_grace_preset(name, species=species or ("O", "H")),
        allow_random_weights=allow_random_weights,
    )

    sp = params.species
    C = params.channels
    lmax = params.lmax
    c_sh = (lmax + 1) ** 2
    rcut = float(params.rcut)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    inv_rc = math.pi / rcut

    # Precompute l-channel slices for power spectrum B^{(2)}_{i, l, c} = sum_m A_{i, l, m, c}^2
    l_slices = []
    off = 0
    for l in range(lmax + 1):
        cnt = 2 * l + 1
        l_slices.append((off, off + cnt))
        off += cnt

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        dt = edge_dtype
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-12))
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r

        # Smooth cosine cutoff + Chebyshev radial polynomials T_0..T_{n_rad-1}(2*r/rcut - 1)
        fcut = tr.where(r < rcut, 0.5 * (tr.cos(r * inv_rc) + 1.0), 0.0)
        x = 2.0 * tr.clip(r / rcut, 0.0, 1.0) - 1.0
        cheb = [x * 0.0 + 1.0]
        if params.n_rad > 1:
            cheb.append(x)
        for _ in range(2, params.n_rad):
            cheb.append(2.0 * x * cheb[-1] - cheb[-2])
        R_basis = tr.stack(cheb, axis=-1) * fcut[:, None]  # (E, n_rad)

        basis = _real_sph_harm_basis(tr, ux, uy, uz, lmax)
        Y = _stack_channels(tr, [ch for row in basis for ch in row])  # (E, c_sh)

        h_node = None
        pair_axes = [(0, g.dst_type_e), (1, g.src_type_e)]
        for lay in range(params.n_layers):
            # Pair-resolved radial projection: (E, n_rad, C) -> (E, C)
            W_rad = tr.indexed_select(tr.asarray(params.rad_mix[lay].astype(np_dt), dtype=dt), pair_axes)
            rad_e = tr.sum(R_basis[:, :, None] * W_rad, axis=1)  # (E, C)
            if lay > 0 and h_node is not None:
                assert g.src_idx is not None
                mod_n = tr.matmul(h_node, tr.asarray(params.edge_mod_w[lay - 1].astype(np_dt), dtype=dt))
                rad_e = rad_e * (1.0 + tr.take(mod_n, g.src_idx, axis=0))

            # Atomic basis A_i (N, c_sh, C) via one O(E) scatter_add
            ay_e = tr.reshape(Y[:, :, None] * rad_e[:, None, :], (g.n_edges, c_sh * C))
            A_i = tr.reshape(
                tr.scatter_add(tr.zeros((g.n_atoms, c_sh * C), dtype=dt), g.dst_idx, ay_e, axis=0),
                (g.n_atoms, c_sh, C),
            )

            # Invariant features: l=0 linear A_{i,0} + per-l rotational power spectrum sum_m A_{i,lm}^2
            inv_parts = [A_i[:, 0, :]]
            for lo, hi in l_slices:
                a_l = A_i[:, lo:hi, :]
                inv_parts.append(tr.sum(a_l * a_l, axis=1))
            inv_feat = tr.concat(inv_parts, axis=-1)  # (N, (lmax+2)*C)

            hm = _silu(
                tr,
                tr.matmul(inv_feat, tr.asarray(params.mlp_w0[lay].astype(np_dt), dtype=dt))
                + tr.asarray(params.mlp_b0[lay].astype(np_dt), dtype=dt)[None, :],
            )
            dh = tr.matmul(hm, tr.asarray(params.mlp_w1[lay].astype(np_dt), dtype=dt)) + tr.asarray(
                params.mlp_b1[lay].astype(np_dt), dtype=dt
            )[None, :]
            h_node = dh if h_node is None else (h_node + dh)

        assert h_node is not None
        atom_e = tr.reshape(
            tr.matmul(h_node, tr.asarray(params.readout_w.astype(np_dt), dtype=dt))
            + tr.asarray(params.readout_b.astype(np_dt), dtype=dt)[None, :],
            (g.n_atoms,),
        )
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture=f"mlip-grace-{params.n_layers}l",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=(params.n_layers > 1),
        training_level="GRACE [UNTRAINED RANDOM WEIGHTS]" if used_random else "GRACE (user params)",
    )
