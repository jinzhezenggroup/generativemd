"""Pure Array-API multi-species Morse pair potential frontend.

Evaluates the binding-well Morse potential (LAMMPS ``pair_style morse`` convention):

  V_ij(r) = D0_ij * [exp(-2 * alpha_ij * (r - r0_ij)) - 2 * exp(-alpha_ij * (r - r0_ij))],

with exact shifted-energy cutoff or C^2 quintic switching on [r_on, rcut].
Includes classic Girifalco & Weizer (1959) cubic metal presets (``"cu"``, ``"fe"``, ``"ni"``, ``"pt"``).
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
class MorseParams:
    """Multi-species Morse parameters (units: eV, 1/Angstrom, Angstrom)."""

    species: tuple[str, ...]
    d0: np.ndarray  # (P, P) well depth in eV
    alpha: np.ndarray  # (P, P) stiffness in 1/Angstrom
    r0: np.ndarray  # (P, P) equilibrium distance in Angstrom
    rcut: float
    r_on: float | None = None


MORSE_PRESETS: dict[str, MorseParams] = {
    # Girifalco & Weizer (1959), Phys. Rev. 114, 687
    "cu": MorseParams(
        species=("Cu",),
        d0=np.array([[0.3429]], dtype=np.float64),
        alpha=np.array([[1.3588]], dtype=np.float64),
        r0=np.array([[2.8660]], dtype=np.float64),
        rcut=7.5,
        r_on=6.8,
    ),
    "fe": MorseParams(
        species=("Fe",),
        d0=np.array([[0.4174]], dtype=np.float64),
        alpha=np.array([[1.3885]], dtype=np.float64),
        r0=np.array([[2.8450]], dtype=np.float64),
        rcut=7.5,
        r_on=6.8,
    ),
    "ni": MorseParams(
        species=("Ni",),
        d0=np.array([[0.4205]], dtype=np.float64),
        alpha=np.array([[1.4199]], dtype=np.float64),
        r0=np.array([[2.7800]], dtype=np.float64),
        rcut=7.5,
        r_on=6.8,
    ),
    "pt": MorseParams(
        species=("Pt",),
        d0=np.array([[0.7102]], dtype=np.float64),
        alpha=np.array([[1.6047]], dtype=np.float64),
        r0=np.array([[2.8970]], dtype=np.float64),
        rcut=7.5,
        r_on=6.8,
    ),
}


def load_morse_params(source: str | Path | MorseParams) -> MorseParams:
    """Load Morse parameters from a preset name, JSON file, or ``MorseParams``."""
    if isinstance(source, MorseParams):
        return source
    key = str(source).strip().lower()
    if key in MORSE_PRESETS:
        return MORSE_PRESETS[key]
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    sp = tuple(str(s) for s in data["species"])
    p = len(sp)
    d0 = np.zeros((p, p), dtype=np.float64)
    alpha = np.ones((p, p), dtype=np.float64)
    r0 = np.ones((p, p), dtype=np.float64)
    for pair_key, row in data["pairs"].items():
        s1, s2 = (tok.strip() for tok in pair_key.split("-", 1))
        i, j = sp.index(s1), sp.index(s2)
        for u, v in ((i, j), (j, i)):
            d0[u, v] = float(row["d0"])
            alpha[u, v] = float(row["alpha"])
            r0[u, v] = float(row["r0"])
    return MorseParams(
        species=sp,
        d0=d0,
        alpha=alpha,
        r0=r0,
        rcut=float(data["rcut"]),
        r_on=float(data["r_on"]) if data.get("r_on") is not None else None,
    )


def load_and_trace_morse(
    source: str | Path | MorseParams = "cu",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float64",
    csr_spline_fusion: bool = True,
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace multi-species Morse pair potential into dynamic ``(N, E)`` TensorIR."""
    params = load_morse_params(source)
    sp = tuple(species) if species is not None else params.species
    idx = [params.species.index(s) for s in sp]
    sub = np.ix_(idx, idx)
    rcut = float(params.rcut)
    r_on = params.r_on
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    d0_m = params.d0[sub]
    al_m = params.alpha[sub]
    r0_m = params.r0[sub]
    ex_c = np.exp(-al_m * (rcut - r0_m))
    shift_m = d0_m * (ex_c * ex_c - 2.0 * ex_c)

    d0_t, al_t, r0_t = d0_m.astype(np_dt), al_m.astype(np_dt), r0_m.astype(np_dt)

    def _v_raw_np(ti: int, tj: int, r: np.ndarray) -> np.ndarray:
        ex = np.exp(-float(al_m[ti, tj]) * (r - float(r0_m[ti, tj])))
        return float(d0_m[ti, tj]) * (ex * ex - 2.0 * ex)

    def _v_raw_tr(
        tr: typing.Any,
        r: typing.Any,
        _r2_s: typing.Any,
        pidx: list[tuple[int, typing.Any]],
    ) -> typing.Any:
        d0_e = tr.indexed_select(tr.asarray(d0_t, dtype=edge_dtype), pidx)
        al_e = tr.indexed_select(tr.asarray(al_t, dtype=edge_dtype), pidx)
        r0_e = tr.indexed_select(tr.asarray(r0_t, dtype=edge_dtype), pidx)
        ex = tr.exp(-al_e * (r - r0_e))
        return d0_e * (ex * ex - 2.0 * ex)

    return trace_pairwise_potential(
        v_raw_np=_v_raw_np,
        v_raw_tr=_v_raw_tr,
        shift_m=shift_m,
        species=sp,
        rcut=rcut,
        r_on=r_on,
        architecture="classical-morse",
        edge_dtype=edge_dtype,
        csr_spline_fusion=csr_spline_fusion,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )
