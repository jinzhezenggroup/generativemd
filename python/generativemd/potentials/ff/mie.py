"""Pure Array-API generalized Mie (gamma_r, gamma_a) & Class-II 9-6 LJ potential frontend.

Evaluates the Mie (1903) / SAFT-gamma Mie / COMPASS 9-6 pair potential:

  V_ij(r) = C_ij * eps_ij * [(sigma_ij / r)^gamma_r_ij - (sigma_ij / r)^gamma_a_ij],
  C_ij    = [gamma_r / (gamma_r - gamma_a)] * (gamma_r / gamma_a)^[gamma_a / (gamma_r - gamma_a)],

which recovers standard 12-6 LJ for (12, 6) and Class-II COMPASS/PCFF 9-6 LJ
(``C = 27/4 = 6.75`` at r_m = 1.5^(1/3)*sigma, or direct zero-crossing sigma) for (9, 6).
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

KB_EV = 8.617333262145179e-5


@dataclass(frozen=True)
class MieParams:
    """Multi-species generalized Mie (gamma_r, gamma_a) parameters (eV, Angstrom)."""

    species: tuple[str, ...]
    epsilon: np.ndarray  # (P, P) in eV
    sigma: np.ndarray  # (P, P) zero-crossing diameter in Angstrom
    gamma_r: np.ndarray  # (P, P) repulsive exponent (> gamma_a)
    gamma_a: np.ndarray  # (P, P) attractive exponent (> 0)
    rcut: float
    r_on: float | None = None


MIE_PRESETS: dict[str, MieParams] = {
    # Class-II 9-6 Lennard-Jones Argon
    "lj96_ar": MieParams(
        species=("Ar",),
        epsilon=np.array([[119.8 * KB_EV]], dtype=np.float64),
        sigma=np.array([[3.405]], dtype=np.float64),
        gamma_r=np.array([[9.0]], dtype=np.float64),
        gamma_a=np.array([[6.0]], dtype=np.float64),
        rcut=9.0,
        r_on=8.0,
    ),
    # Avendano et al. (2011) / Lafitte SAFT-gamma Mie single-site CO2
    "co2_saft": MieParams(
        species=("C",),
        epsilon=np.array([[361.69 * KB_EV]], dtype=np.float64),
        sigma=np.array([[3.741]], dtype=np.float64),
        gamma_r=np.array([[23.0]], dtype=np.float64),
        gamma_a=np.array([[6.66]], dtype=np.float64),
        rcut=10.0,
        r_on=9.0,
    ),
    # Potoff & Bernard-Brunel (2009) Mie (16, 6) CH4 united-atom methane
    "ch4_saft": MieParams(
        species=("C",),
        epsilon=np.array([[161.0 * KB_EV]], dtype=np.float64),
        sigma=np.array([[3.740]], dtype=np.float64),
        gamma_r=np.array([[16.0]], dtype=np.float64),
        gamma_a=np.array([[6.0]], dtype=np.float64),
        rcut=10.0,
        r_on=9.0,
    ),
}


def _mie_prefactor(gr: np.ndarray, ga: np.ndarray) -> np.ndarray:
    diff = gr - ga
    if np.any(diff <= 0.0) or np.any(ga <= 0.0):
        raise ValueError("Mie exponents must satisfy gamma_r > gamma_a > 0")
    return (gr / diff) * ((gr / ga) ** (ga / diff))


def load_mie_params(source: str | Path | MieParams) -> MieParams:
    """Load Mie parameters from a preset, JSON file, or ``MieParams``."""
    if isinstance(source, MieParams):
        return source
    key = str(source).strip().lower()
    if key in MIE_PRESETS:
        return MIE_PRESETS[key]
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    sp = tuple(str(s) for s in data["species"])
    p = len(sp)
    eps = np.zeros((p, p), dtype=np.float64)
    sig = np.ones((p, p), dtype=np.float64)
    gr = np.full((p, p), 12.0, dtype=np.float64)
    ga = np.full((p, p), 6.0, dtype=np.float64)
    for pair_key, row in data["pairs"].items():
        s1, s2 = (tok.strip() for tok in pair_key.split("-", 1))
        i, j = sp.index(s1), sp.index(s2)
        for u, v in ((i, j), (j, i)):
            eps[u, v] = float(row["epsilon"])
            sig[u, v] = float(row["sigma"])
            gr[u, v] = float(row.get("gamma_r", 12.0))
            ga[u, v] = float(row.get("gamma_a", 6.0))
    return MieParams(
        species=sp,
        epsilon=eps,
        sigma=sig,
        gamma_r=gr,
        gamma_a=ga,
        rcut=float(data["rcut"]),
        r_on=float(data["r_on"]) if data.get("r_on") is not None else None,
    )


def load_and_trace_mie(
    source: str | Path | MieParams = "lj96_ar",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float64",
    csr_spline_fusion: bool = True,
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace multi-species Mie (gamma_r, gamma_a) potential into dynamic ``(N, E)`` TensorIR."""
    params = load_mie_params(source)
    sp = tuple(species) if species is not None else params.species
    idx = [params.species.index(s) for s in sp]
    sub = np.ix_(idx, idx)
    rcut = float(params.rcut)
    r_on = params.r_on
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    eps_m = params.epsilon[sub]
    sig_m = params.sigma[sub]
    gr_m = params.gamma_r[sub]
    ga_m = params.gamma_a[sub]
    ceps_m = _mie_prefactor(gr_m, ga_m) * eps_m
    sr_c = sig_m / rcut
    shift_m = ceps_m * (sr_c**gr_m - sr_c**ga_m)

    ceps_t = ceps_m.astype(np_dt)
    sig_t = sig_m.astype(np_dt)
    gr_t = gr_m.astype(np_dt)
    ga_t = ga_m.astype(np_dt)

    def _v_raw_np(ti: int, tj: int, r: np.ndarray) -> np.ndarray:
        sr = float(sig_m[ti, tj]) / np.maximum(r, 1e-6)
        return float(ceps_m[ti, tj]) * (
            sr ** float(gr_m[ti, tj]) - sr ** float(ga_m[ti, tj])
        )

    def _v_raw_tr(
        tr: typing.Any,
        r: typing.Any,
        _r2_s: typing.Any,
        pidx: list[tuple[int, typing.Any]],
    ) -> typing.Any:
        ceps_e = tr.indexed_select(tr.asarray(ceps_t, dtype=edge_dtype), pidx)
        sig_e = tr.indexed_select(tr.asarray(sig_t, dtype=edge_dtype), pidx)
        gr_e = tr.indexed_select(tr.asarray(gr_t, dtype=edge_dtype), pidx)
        ga_e = tr.indexed_select(tr.asarray(ga_t, dtype=edge_dtype), pidx)
        log_sr = tr.log(sig_e / r)
        return ceps_e * (tr.exp(gr_e * log_sr) - tr.exp(ga_e * log_sr))

    return trace_pairwise_potential(
        v_raw_np=_v_raw_np,
        v_raw_tr=_v_raw_tr,
        shift_m=shift_m,
        species=sp,
        rcut=rcut,
        r_on=r_on,
        architecture="classical-mie",
        edge_dtype=edge_dtype,
        csr_spline_fusion=csr_spline_fusion,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )
