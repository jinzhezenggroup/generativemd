"""Pure Array-API DMFF / SAPT Tang-Toennies Damped Born-Mayer-Dispersion potential frontend.

Implements the physical first-principles SAPT / DMFF-ADMP short-range Slater exchange-repulsion +
Tang-Toennies incomplete-gamma damped multipole dispersion potential (Tang & Toennies, J. Chem.
Phys. 80, 3726 (1984)):

    V_ij(r) = A_ij * exp(-B_ij * r)
              - f_6(B_ij * r) * C6_ij / r^6
              - f_8(B_ij * r) * C8_ij / r^8
              - f_10(B_ij * r) * C10_ij / r^10

where f_n(x) = 1 - exp(-x) * sum_{k=0}^n (x^k / k!) smoothly suppresses the r^-n dispersion
divergence at short range (`f_n(x) -> O(x^{n+1})` as `r -> 0`).

Traces cleanly into GenerativeQC's model-agnostic dynamic `(N, E)` TensorIR and AOT-compiles
into a zero-dependency fused CUDA shared library (`.so`).
"""

from __future__ import annotations

import json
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

from ._spline import trace_csr_fused_pair_potential


@dataclass(frozen=True)
class BornMayerTTParams:
    """Multi-species Born-Mayer + Tang-Toennies C6/C8/C10 parameters (eV, Angstrom)."""

    species: tuple[str, ...]
    a_ev: np.ndarray     # (P, P) Born-Mayer prefactor A_ij [eV]
    b_inv_ang: np.ndarray  # (P, P) Slater exponent B_ij [1/Angstrom]
    c6: np.ndarray       # (P, P) C6 dispersion [eV * A^6]
    c8: np.ndarray       # (P, P) C8 dispersion [eV * A^8]
    c10: np.ndarray      # (P, P) C10 dispersion [eV * A^10]
    rcut: float
    r_on: float | None = None


BORN_MAYER_TT_PRESETS: dict[str, BornMayerTTParams] = {
    # SAPT-calibrated Argon Tang-Toennies potential (equilibrium r_m ~ 3.76 A, well depth ~ 12.3 meV)
    "ar_sapt": BornMayerTTParams(
        species=("Ar",),
        a_ev=np.array([[3780.0]], dtype=np.float64),
        b_inv_ang=np.array([[3.62]], dtype=np.float64),
        c6=np.array([[38.5]], dtype=np.float64),
        c8=np.array([[185.0]], dtype=np.float64),
        c10=np.array([[980.0]], dtype=np.float64),
        rcut=9.0,
        r_on=8.0,
    ),
    # Tosi-Fumi / Tang-Toennies Na-Cl short-range repulsion + dispersion (paired with PME/DSF charges)
    "nacl_tosi_fumi": BornMayerTTParams(
        species=("Na", "Cl"),
        a_ev=np.array([[424.0, 1255.0], [1255.0, 3485.0]], dtype=np.float64),
        b_inv_ang=np.array([[3.155, 3.155], [3.155, 3.155]], dtype=np.float64),
        c6=np.array([[1.05, 7.00], [7.00, 72.5]], dtype=np.float64),
        c8=np.array([[0.50, 8.70], [8.70, 145.0]], dtype=np.float64),
        c10=np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float64),
        rcut=9.0,
        r_on=8.0,
    ),
}


def load_born_mayer_tt_params(source: str | Path | BornMayerTTParams) -> BornMayerTTParams:
    """Load Born-Mayer Tang-Toennies parameters from preset, JSON file, or dataclass."""
    if isinstance(source, BornMayerTTParams):
        return source
    key = str(source).strip().lower()
    if key in BORN_MAYER_TT_PRESETS:
        return BORN_MAYER_TT_PRESETS[key]

    data = json.loads(Path(source).read_text(encoding="utf-8"))
    species = tuple(data["species"])
    p = len(species)

    def _mat(name: str, default: float = 0.0) -> np.ndarray:
        if name in data:
            arr = np.asarray(data[name], dtype=np.float64)
            if arr.ndim == 1 and arr.size == p:
                if name == "b_inv_ang":
                    return 0.5 * (arr[:, None] + arr[None, :])
                return np.sqrt(np.maximum(arr[:, None], 0.0) * np.maximum(arr[None, :], 0.0))
            return arr.reshape(p, p)
        return np.full((p, p), default, dtype=np.float64)

    return BornMayerTTParams(
        species=species,
        a_ev=_mat("a_ev"),
        b_inv_ang=_mat("b_inv_ang", 3.2),
        c6=_mat("c6"),
        c8=_mat("c8"),
        c10=_mat("c10"),
        rcut=float(data.get("rcut", 9.0)),
        r_on=float(data["r_on"]) if data.get("r_on") is not None else None,
    )


def _eval_tt_numpy(
    r: float,
    a: np.ndarray,
    b: np.ndarray,
    c6: np.ndarray,
    c8: np.ndarray,
    c10: np.ndarray,
) -> np.ndarray:
    x = b * r
    ex = np.exp(-x)
    s = np.ones_like(x)
    term = np.ones_like(x)
    f6 = f8 = f10 = s
    for k in range(1, 11):
        term = term * (x / float(k))
        s = s + term
        if k == 6:
            f6 = 1.0 - ex * s
        elif k == 8:
            f8 = 1.0 - ex * s
        elif k == 10:
            f10 = 1.0 - ex * s
    r2 = r * r
    r6 = r2 * r2 * r2
    r8 = r6 * r2
    r10 = r8 * r2
    return a * ex - f6 * (c6 / r6) - f8 * (c8 / r8) - f10 * (c10 / r10)


def load_and_trace_born_mayer_tt(
    source: str | Path | BornMayerTTParams = "ar_sapt",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float64",
    csr_spline_fusion: bool = True,
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace multi-species Tang-Toennies Born-Mayer-Dispersion into dynamic `(N, E)` TensorIR."""
    params = load_born_mayer_tt_params(source)
    sp = tuple(species) if species is not None else params.species
    idx_map = [params.species.index(s) for s in sp]
    ix = np.ix_(idx_map, idx_map)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    a_m = params.a_ev[ix]
    b_m = params.b_inv_ang[ix]
    c6_m = params.c6[ix]
    c8_m = params.c8[ix]
    c10_m = params.c10[ix]
    a_np = a_m.astype(np_dt)
    b_np = b_m.astype(np_dt)
    c6_np = c6_m.astype(np_dt)
    c8_np = c8_m.astype(np_dt)
    c10_np = c10_m.astype(np_dt)
    has_c8 = bool(np.any(np.abs(c8_m) > 0.0))
    has_c10 = bool(np.any(np.abs(c10_m) > 0.0))
    max_k = 10 if has_c10 else (8 if has_c8 else 6)

    rcut = float(params.rcut)
    r_on = params.r_on
    shift_m = _eval_tt_numpy(rcut, a_m, b_m, c6_m, c8_m, c10_m)
    shift_np = shift_m.astype(np_dt)

    if csr_spline_fusion:
        def _pair_edge_e(ti: int, tj: int, r: np.ndarray) -> np.ndarray:
            rs = np.maximum(r, 1e-6)
            v_raw = _eval_tt_numpy(
                rs,
                float(a_m[ti, tj]),
                float(b_m[ti, tj]),
                float(c6_m[ti, tj]),
                float(c8_m[ti, tj]),
                float(c10_m[ti, tj]),
            )
            if r_on is not None and r_on < rcut:
                u = np.clip((r - float(r_on)) / float(rcut - r_on), 0.0, 1.0)
                sw = 1.0 - (u**3) * (10.0 - 15.0 * u + 6.0 * u * u)
                return 0.5 * np.where(r < rcut, v_raw * sw, 0.0)
            return 0.5 * np.where(r < rcut, v_raw - float(shift_m[ti, tj]), 0.0)

        return trace_csr_fused_pair_potential(
            _pair_edge_e,
            species=sp,
            rcut=rcut,
            architecture="dmff-born-mayer-tt",
            edge_dtype=edge_dtype,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        dt = edge_dtype
        sel = [(0, g.dst_type_e), (1, g.src_type_e)]
        a_ij = tr.indexed_select(tr.asarray(a_np, dtype=dt), sel)
        b_ij = tr.indexed_select(tr.asarray(b_np, dtype=dt), sel)
        c6_ij = tr.indexed_select(tr.asarray(c6_np, dtype=dt), sel)

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r2_safe = tr.maximum(r2, 1e-8)
        r = tr.sqrt(r2_safe)
        x = b_ij * r
        ex = tr.exp(-x)

        s = tr.ones_like(x)
        term = tr.ones_like(x)
        f6 = s
        f8 = s
        f10 = s
        for k in range(1, max_k + 1):
            term = term * (x * (1.0 / float(k)))
            s = s + term
            if k == 6:
                f6 = 1.0 - ex * s
            elif k == 8:
                f8 = 1.0 - ex * s
            elif k == 10:
                f10 = 1.0 - ex * s

        inv_r2 = 1.0 / r2_safe
        inv_r6 = inv_r2 * inv_r2 * inv_r2
        v_raw = a_ij * ex - f6 * c6_ij * inv_r6
        if has_c8:
            c8_ij = tr.indexed_select(tr.asarray(c8_np, dtype=dt), sel)
            inv_r8 = inv_r6 * inv_r2
            v_raw = v_raw - f8 * c8_ij * inv_r8
        if has_c10:
            c10_ij = tr.indexed_select(tr.asarray(c10_np, dtype=dt), sel)
            inv_r10 = inv_r6 * inv_r2 * inv_r2
            v_raw = v_raw - f10 * c10_ij * inv_r10

        if r_on is not None and r_on < rcut:
            u = tr.clip((r - float(r_on)) / float(rcut - r_on), 0.0, 1.0)
            u2 = u * u
            u3 = u2 * u
            sw = 1.0 - u3 * (10.0 - 15.0 * u + 6.0 * u2)
            v_edge = tr.where(r2 < (rcut * rcut), v_raw * sw, 0.0)
        else:
            sh = tr.indexed_select(tr.asarray(shift_np, dtype=dt), sel)
            v_edge = tr.where(r2 < (rcut * rcut), v_raw - sh, 0.0)

        atom_e = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, 0.5 * v_edge, axis=0
        )
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="dmff-born-mayer-tt",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
    )
