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

from ._spline import trace_pairwise_potential

if typing.TYPE_CHECKING:
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram
    from generative_compiler.mlip.spec import MlipModelSpec


@dataclass(frozen=True)
class BornMayerTTParams:
    """Multi-species Born-Mayer + Tang-Toennies C6/C8/C10 parameters (eV, Angstrom)."""

    species: tuple[str, ...]
    a_ev: np.ndarray  # (P, P) Born-Mayer prefactor A_ij [eV]
    b_inv_ang: np.ndarray  # (P, P) Slater exponent B_ij [1/Angstrom]
    c6: np.ndarray  # (P, P) C6 dispersion [eV * A^6]
    c8: np.ndarray  # (P, P) C8 dispersion [eV * A^8]
    c10: np.ndarray  # (P, P) C10 dispersion [eV * A^10]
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


def load_born_mayer_tt_params(
    source: str | Path | BornMayerTTParams,
) -> BornMayerTTParams:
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
                return np.sqrt(
                    np.maximum(arr[:, None], 0.0) * np.maximum(arr[None, :], 0.0)
                )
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
    r: float | np.ndarray,
    a: float | np.ndarray,
    b: float | np.ndarray,
    c6: float | np.ndarray,
    c8: float | np.ndarray,
    c10: float | np.ndarray,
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
    return np.asarray(
        a * ex - f6 * (c6 / r6) - f8 * (c8 / r8) - f10 * (c10 / r10),
        dtype=np.float64,
    )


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

    def _v_raw_np(ti: int, tj: int, r: np.ndarray) -> np.ndarray:
        return _eval_tt_numpy(
            np.maximum(r, 1e-6),
            float(a_m[ti, tj]),
            float(b_m[ti, tj]),
            float(c6_m[ti, tj]),
            float(c8_m[ti, tj]),
            float(c10_m[ti, tj]),
        )

    def _v_raw_tr(
        tr: typing.Any,
        r: typing.Any,
        r2_s: typing.Any,
        pidx: list[tuple[int, typing.Any]],
    ) -> typing.Any:
        dt = edge_dtype
        a_ij = tr.indexed_select(tr.asarray(a_np, dtype=dt), pidx)
        b_ij = tr.indexed_select(tr.asarray(b_np, dtype=dt), pidx)
        c6_ij = tr.indexed_select(tr.asarray(c6_np, dtype=dt), pidx)

        r2_safe = tr.maximum(r2_s, 1e-8)
        r_safe = tr.sqrt(r2_safe)
        x = b_ij * r_safe
        ex = tr.exp(-x)

        s = tr.ones_like(x)
        term = tr.ones_like(x)
        f6 = f8 = f10 = s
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
            c8_ij = tr.indexed_select(tr.asarray(c8_np, dtype=dt), pidx)
            v_raw = v_raw - f8 * c8_ij * (inv_r6 * inv_r2)
        if has_c10:
            c10_ij = tr.indexed_select(tr.asarray(c10_np, dtype=dt), pidx)
            v_raw = v_raw - f10 * c10_ij * (inv_r6 * inv_r2 * inv_r2)
        return v_raw

    return trace_pairwise_potential(
        v_raw_np=_v_raw_np,
        v_raw_tr=_v_raw_tr,
        shift_m=shift_m,
        species=sp,
        rcut=rcut,
        r_on=r_on,
        architecture="dmff-born-mayer-tt",
        edge_dtype=edge_dtype,
        csr_spline_fusion=csr_spline_fusion,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )
