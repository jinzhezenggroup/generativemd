"""Pure Array-API Yukawa / Debye-Huckel screened electrostatic potential frontend.

Evaluates the colloidal / dusty-plasma / DLVO screened pair interaction:

  V_ij(r) = A_ij * exp(-kappa_ij * r) / r,

with exact shifted-energy cutoff or C^2 quintic switching on [r_on, rcut].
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
class YukawaParams:
    """Multi-species Yukawa screened Coulomb parameters (eV*Angstrom, 1/Angstrom, Angstrom)."""

    species: tuple[str, ...]
    A: np.ndarray  # (P, P) amplitude in eV * Angstrom
    kappa: np.ndarray  # (P, P) inverse Debye screening length in 1/Angstrom
    rcut: float
    r_on: float | None = None


YUKAWA_PRESETS: dict[str, YukawaParams] = {
    "colloid": YukawaParams(
        species=("Ar",),
        A=np.array([[2.50]], dtype=np.float64),
        kappa=np.array([[0.50]], dtype=np.float64),
        rcut=8.0,
        r_on=7.0,
    ),
    "dusty_plasma": YukawaParams(
        species=("Xe",),
        A=np.array([[5.00]], dtype=np.float64),
        kappa=np.array([[0.35]], dtype=np.float64),
        rcut=9.0,
        r_on=8.0,
    ),
}


def load_yukawa_params(source: str | Path | YukawaParams) -> YukawaParams:
    """Load Yukawa parameters from a preset, JSON file, or ``YukawaParams``."""
    if isinstance(source, YukawaParams):
        return source
    key = str(source).strip().lower()
    if key in YUKAWA_PRESETS:
        return YUKAWA_PRESETS[key]
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    sp = tuple(str(s) for s in data["species"])
    p = len(sp)
    A = np.zeros((p, p), dtype=np.float64)
    kappa = np.full((p, p), float(data.get("kappa", 0.5)), dtype=np.float64)
    for pair_key, row in data["pairs"].items():
        s1, s2 = (tok.strip() for tok in pair_key.split("-", 1))
        i, j = sp.index(s1), sp.index(s2)
        for u, v in ((i, j), (j, i)):
            A[u, v] = float(row["A"])
            if "kappa" in row:
                kappa[u, v] = float(row["kappa"])
    return YukawaParams(
        species=sp,
        A=A,
        kappa=kappa,
        rcut=float(data["rcut"]),
        r_on=float(data["r_on"]) if data.get("r_on") is not None else None,
    )


def load_and_trace_yukawa(
    source: str | Path | YukawaParams = "colloid",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float64",
    csr_spline_fusion: bool = True,
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace multi-species Yukawa screened potential into dynamic ``(N, E)`` TensorIR."""
    params = load_yukawa_params(source)
    sp = tuple(species) if species is not None else params.species
    idx = [params.species.index(s) for s in sp]
    sub = np.ix_(idx, idx)
    rcut = float(params.rcut)
    r_on = params.r_on
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    a_m = params.A[sub]
    kap_m = params.kappa[sub]
    shift_m = a_m * np.exp(-kap_m * rcut) / rcut

    a_t, kap_t = a_m.astype(np_dt), kap_m.astype(np_dt)

    def _v_raw_np(ti: int, tj: int, r: np.ndarray) -> np.ndarray:
        rs = np.maximum(r, 1e-6)
        return float(a_m[ti, tj]) * np.exp(-float(kap_m[ti, tj]) * rs) / rs

    def _v_raw_tr(
        tr: typing.Any,
        r: typing.Any,
        _r2_s: typing.Any,
        pidx: list[tuple[int, typing.Any]],
    ) -> typing.Any:
        a_e = tr.indexed_select(tr.asarray(a_t, dtype=edge_dtype), pidx)
        kap_e = tr.indexed_select(tr.asarray(kap_t, dtype=edge_dtype), pidx)
        return a_e * tr.exp(-kap_e * r) / r

    return trace_pairwise_potential(
        v_raw_np=_v_raw_np,
        v_raw_tr=_v_raw_tr,
        shift_m=shift_m,
        species=sp,
        rcut=rcut,
        r_on=r_on,
        architecture="classical-yukawa",
        edge_dtype=edge_dtype,
        csr_spline_fusion=csr_spline_fusion,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )
