"""Pure Array-API multi-species Lennard-Jones 12-6 potential frontend.

Supports:
  - Arbitrary species pair tables (epsilon_ij [eV], sigma_ij [Angstrom]) or
    Lorentz-Berthelot mixing rules from per-species (epsilon, sigma).
  - Exact energy-shifted cutoff OR smooth C^2 quintic switching on [r_on, rcut].
  - Built-in presets (``"ar"``, ``"kr"``, ``"xe"``) or JSON parameter files.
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
class LJParams:
    """Multi-species Lennard-Jones 12-6 parameters (units: eV, Angstrom)."""

    species: tuple[str, ...]
    epsilon: np.ndarray  # (P, P) in eV
    sigma: np.ndarray    # (P, P) in Angstrom
    rcut: float
    r_on: float | None = None  # If set (< rcut), apply C^2 quintic switch on [r_on, rcut]


LJ_PRESETS: dict[str, LJParams] = {
    "ar": LJParams(
        species=("Ar",),
        epsilon=np.array([[0.010323576]], dtype=np.float64),  # 119.8 K * kB
        sigma=np.array([[3.405]], dtype=np.float64),
        rcut=8.5125,  # 2.5 * sigma
        r_on=7.5,
    ),
    "kr": LJParams(
        species=("Kr",),
        epsilon=np.array([[0.0143909]], dtype=np.float64),
        sigma=np.array([[3.633]], dtype=np.float64),
        rcut=9.0825,
        r_on=8.0,
    ),
    "xe": LJParams(
        species=("Xe",),
        epsilon=np.array([[0.0190443]], dtype=np.float64),
        sigma=np.array([[3.96]], dtype=np.float64),
        rcut=9.90,
        r_on=8.8,
    ),
}


def load_lj_params(source: str | Path | LJParams) -> LJParams:
    """Load LJ parameters from a preset name, JSON file, or ``LJParams`` instance."""
    if isinstance(source, LJParams):
        return source
    key = str(source).strip().lower()
    if key in LJ_PRESETS:
        return LJ_PRESETS[key]
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    species = tuple(data["species"])
    p = len(species)
    if "epsilon_matrix" in data and "sigma_matrix" in data:
        eps = np.asarray(data["epsilon_matrix"], dtype=np.float64).reshape(p, p)
        sig = np.asarray(data["sigma_matrix"], dtype=np.float64).reshape(p, p)
    else:
        e1 = np.asarray(data["epsilon"], dtype=np.float64).reshape(p)
        s1 = np.asarray(data["sigma"], dtype=np.float64).reshape(p)
        eps = np.sqrt(e1[:, None] * e1[None, :])
        sig = 0.5 * (s1[:, None] + s1[None, :])
    return LJParams(
        species=species,
        epsilon=eps,
        sigma=sig,
        rcut=float(data["rcut"]),
        r_on=float(data["r_on"]) if data.get("r_on") is not None else None,
    )


def load_and_trace_lj(
    source: str | Path | LJParams = "ar",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float64",
    csr_spline_fusion: bool = True,
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace multi-species Lennard-Jones 12-6 into dynamic ``(N, E)`` TensorIR."""
    params = load_lj_params(source)
    sp = tuple(species) if species is not None else params.species
    idx_map = [params.species.index(s) for s in sp]
    eps_mat = params.epsilon[np.ix_(idx_map, idx_map)]
    sig_mat = params.sigma[np.ix_(idx_map, idx_map)]
    rcut = float(params.rcut)
    r_on = params.r_on
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    sr2_c = (sig_mat ** 2) / (rcut * rcut)
    sr6_c = sr2_c ** 3
    shift_m = 4.0 * eps_mat * (sr6_c * sr6_c - sr6_c)

    if csr_spline_fusion:
        def _pair_edge_e(ti: int, tj: int, r: np.ndarray) -> np.ndarray:
            feps = 4.0 * float(eps_mat[ti, tj])
            s2 = float(sig_mat[ti, tj] ** 2)
            sr2 = s2 / np.maximum(r * r, 1e-12)
            sr6 = sr2 * sr2 * sr2
            v_raw = feps * (sr6 * sr6 - sr6)
            if r_on is not None and r_on < rcut:
                u = np.clip((r - float(r_on)) / float(rcut - r_on), 0.0, 1.0)
                sw = 1.0 - (u**3) * (10.0 - 15.0 * u + 6.0 * u * u)
                return 0.5 * np.where(r < rcut, v_raw * sw, 0.0)
            return 0.5 * np.where(r < rcut, v_raw - float(shift_m[ti, tj]), 0.0)

        return trace_csr_fused_pair_potential(
            _pair_edge_e,
            species=sp,
            rcut=rcut,
            architecture="classical-lj",
            edge_dtype=edge_dtype,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )

    four_eps_np = (4.0 * eps_mat).astype(np_dt)
    sig2_np = (sig_mat ** 2).astype(np_dt)
    shift_np = shift_m.astype(np_dt)

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        dt = edge_dtype
        four_eps = tr.indexed_select(
            tr.asarray(four_eps_np, dtype=dt), [(0, g.dst_type_e), (1, g.src_type_e)]
        )
        sig2 = tr.indexed_select(
            tr.asarray(sig2_np, dtype=dt), [(0, g.dst_type_e), (1, g.src_type_e)]
        )

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r2_safe = tr.maximum(r2, 1e-12)
        sr2 = sig2 / r2_safe
        sr6 = sr2 * sr2 * sr2
        v_raw = four_eps * (sr6 * sr6 - sr6)

        if r_on is not None and r_on < rcut:
            r = tr.sqrt(r2_safe)
            u = tr.clip((r - float(r_on)) / float(rcut - r_on), 0.0, 1.0)
            u2 = u * u
            u3 = u2 * u
            sw = 1.0 - u3 * (10.0 - 15.0 * u + 6.0 * u2)
            v_edge = v_raw * sw
        else:
            shift = tr.indexed_select(
                tr.asarray(shift_np, dtype=dt), [(0, g.dst_type_e), (1, g.src_type_e)]
            )
            v_edge = tr.where(r2 < (rcut * rcut), v_raw - shift, 0.0)

        atom_e = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, 0.5 * v_edge, axis=0
        )
        total_e = tr.sum(atom_e)
        return total_e, atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="classical-lj",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
    )
