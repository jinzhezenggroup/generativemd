"""Pure Array-API Buckingham & Born-Mayer-Huggins (Tosi-Fumi) short-range potential frontend.

Evaluates the unified oxide / halide / molten-salt pair potential:

  V_ij(r) = A_ij * exp((sigma_ij - r) / rho_ij)
            - C6_ij / (r^6 + r_damp_ij^6)
            - C8_ij / (r^8 + r_damp_ij^8),

with exact shifted-energy cutoff or C^2 quintic switching on [r_on, rcut].
Combine with ``gmd.potential("topology")`` (``coul_method="pme"``) for full
long-range Rigid-Ion Models (BKS silica, Lewis-Catlow MgO, Tosi-Fumi molten salts).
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
class BuckinghamParams:
    """Multi-species Buckingham / Born-Mayer-Huggins parameters (eV, Angstrom)."""

    species: tuple[str, ...]
    A: np.ndarray        # (P, P) in eV
    rho: np.ndarray      # (P, P) in Angstrom (> 0)
    C6: np.ndarray       # (P, P) in eV * A^6
    C8: np.ndarray       # (P, P) in eV * A^8 (0 for plain Buckingham)
    sigma0: np.ndarray   # (P, P) in Angstrom (0 for plain Buckingham, r_i+r_j for Tosi-Fumi)
    r_damp: np.ndarray   # (P, P) short-range dispersion regularizer [Angstrom]
    rcut: float
    r_on: float | None = None


BUCKINGHAM_PRESETS: dict[str, BuckinghamParams] = {
    # Tosi & Fumi (1964), J. Phys. Chem. Solids 25, 45 — NaCl Born-Mayer-Huggins short-range
    "nacl": BuckinghamParams(
        species=("Na", "Cl"),
        A=np.array([[0.2637, 0.2110], [0.2110, 0.1582]], dtype=np.float64),
        rho=np.full((2, 2), 0.317, dtype=np.float64),
        C6=np.array([[1.0486, 6.9905], [6.9905, 72.4017]], dtype=np.float64),
        C8=np.array([[0.4993, 8.6758], [8.6758, 145.427]], dtype=np.float64),
        sigma0=np.array([[2.340, 2.755], [2.755, 3.170]], dtype=np.float64),
        r_damp=np.full((2, 2), 0.50, dtype=np.float64),
        rcut=9.0,
        r_on=8.0,
    ),
    # Lewis & Catlow (1985), J. Phys. C 18, 1149 — MgO short-range Buckingham
    "mgo": BuckinghamParams(
        species=("Mg", "O"),
        A=np.array([[0.0, 1279.69], [1279.69, 22764.0]], dtype=np.float64),
        rho=np.array([[1.0, 0.29969], [0.29969, 0.1490]], dtype=np.float64),
        C6=np.array([[0.0, 0.0], [0.0, 27.88]], dtype=np.float64),
        C8=np.zeros((2, 2), dtype=np.float64),
        sigma0=np.zeros((2, 2), dtype=np.float64),
        r_damp=np.full((2, 2), 0.40, dtype=np.float64),
        rcut=8.5,
        r_on=7.5,
    ),
    # van Beest, Kramer & van Santen (1990), Phys. Rev. Lett. 64, 1955 — BKS SiO2 short-range
    "sio2_bks": BuckinghamParams(
        species=("Si", "O"),
        A=np.array([[0.0, 18003.7572], [18003.7572, 1388.7730]], dtype=np.float64),
        rho=np.array([[1.0, 0.205205], [0.205205, 0.362319]], dtype=np.float64),
        C6=np.array([[0.0, 133.5381], [133.5381, 175.0000]], dtype=np.float64),
        C8=np.zeros((2, 2), dtype=np.float64),
        sigma0=np.zeros((2, 2), dtype=np.float64),
        r_damp=np.full((2, 2), 0.65, dtype=np.float64),
        rcut=8.5,
        r_on=7.5,
    ),
}


def load_buckingham_params(source: str | Path | BuckinghamParams) -> BuckinghamParams:
    """Load Buckingham / BMH parameters from a preset name, JSON file, or dataclass."""
    if isinstance(source, BuckinghamParams):
        return source
    key = str(source).strip().lower()
    if key in BUCKINGHAM_PRESETS:
        return BUCKINGHAM_PRESETS[key]
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    sp = tuple(str(s) for s in data["species"])
    p = len(sp)
    A = np.zeros((p, p), dtype=np.float64)
    rho = np.ones((p, p), dtype=np.float64)
    C6 = np.zeros((p, p), dtype=np.float64)
    C8 = np.zeros((p, p), dtype=np.float64)
    sig0 = np.zeros((p, p), dtype=np.float64)
    rdamp = np.full((p, p), float(data.get("r_damp", 0.0)), dtype=np.float64)
    for pair_key, row in data["pairs"].items():
        s1, s2 = (tok.strip() for tok in pair_key.split("-", 1))
        i, j = sp.index(s1), sp.index(s2)
        for u, v in ((i, j), (j, i)):
            A[u, v] = float(row.get("A", 0.0))
            rho[u, v] = float(row.get("rho", 1.0))
            C6[u, v] = float(row.get("C6", row.get("C", 0.0)))
            C8[u, v] = float(row.get("C8", row.get("D", 0.0)))
            sig0[u, v] = float(row.get("sigma0", 0.0))
            if "r_damp" in row:
                rdamp[u, v] = float(row["r_damp"])
    return BuckinghamParams(
        species=sp,
        A=A,
        rho=rho,
        C6=C6,
        C8=C8,
        sigma0=sig0,
        r_damp=rdamp,
        rcut=float(data["rcut"]),
        r_on=float(data["r_on"]) if data.get("r_on") is not None else None,
    )


def load_and_trace_buckingham(
    source: str | Path | BuckinghamParams = "nacl",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float64",
    csr_spline_fusion: bool = True,
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace Buckingham / Born-Mayer-Huggins potential into dynamic ``(N, E)`` TensorIR."""
    params = load_buckingham_params(source)
    sp = tuple(species) if species is not None else params.species
    idx = [params.species.index(s) for s in sp]
    sub = np.ix_(idx, idx)
    rcut = float(params.rcut)
    r_on = params.r_on
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    # Pre-fold exp(sigma0 / rho) into A_eff so the runtime evaluates A_eff * exp(-r * inv_rho).
    inv_rho_m = 1.0 / np.maximum(params.rho[sub], 1e-12)
    a_eff_m = params.A[sub] * np.exp(params.sigma0[sub] * inv_rho_m)
    c6_m = params.C6[sub]
    c8_m = params.C8[sub]
    rd6_m = params.r_damp[sub] ** 6
    rd8_m = params.r_damp[sub] ** 8
    has_c8 = bool(np.any(np.abs(c8_m) > 0.0))

    rc2 = rcut * rcut
    rc6 = rc2 * rc2 * rc2
    rc8 = rc6 * rc2
    shift_m = (
        a_eff_m * np.exp(-rcut * inv_rho_m)
        - c6_m / (rc6 + rd6_m)
        - (c8_m / (rc8 + rd8_m) if has_c8 else 0.0)
    )

    if csr_spline_fusion:
        def _pair_edge_e(ti: int, tj: int, r: np.ndarray) -> np.ndarray:
            r2 = np.maximum(r * r, 1e-12)
            r6 = r2 * r2 * r2
            v_raw = (
                float(a_eff_m[ti, tj]) * np.exp(-r * float(inv_rho_m[ti, tj]))
                - float(c6_m[ti, tj]) / (r6 + float(rd6_m[ti, tj]))
            )
            if has_c8:
                v_raw = v_raw - float(c8_m[ti, tj]) / (r6 * r2 + float(rd8_m[ti, tj]))
            if r_on is not None and r_on < rcut:
                u = np.clip((r - float(r_on)) / float(rcut - r_on), 0.0, 1.0)
                sw = 1.0 - (u**3) * (10.0 - 15.0 * u + 6.0 * u * u)
                return 0.5 * np.where(r < rcut, v_raw * sw, 0.0)
            return 0.5 * np.where(r < rcut, v_raw - float(shift_m[ti, tj]), 0.0)

        return trace_csr_fused_pair_potential(
            _pair_edge_e,
            species=sp,
            rcut=rcut,
            architecture="classical-buckingham",
            edge_dtype=edge_dtype,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )

    a_t = a_eff_m.astype(np_dt)
    irho_t = inv_rho_m.astype(np_dt)
    c6_t = c6_m.astype(np_dt)
    c8_t = c8_m.astype(np_dt)
    rd6_t = rd6_m.astype(np_dt)
    rd8_t = rd8_m.astype(np_dt)
    sh_t = shift_m.astype(np_dt)

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        dt = edge_dtype
        pidx = [(0, g.dst_type_e), (1, g.src_type_e)]
        a_e = tr.indexed_select(tr.asarray(a_t, dtype=dt), pidx)
        irho_e = tr.indexed_select(tr.asarray(irho_t, dtype=dt), pidx)
        c6_e = tr.indexed_select(tr.asarray(c6_t, dtype=dt), pidx)
        rd6_e = tr.indexed_select(tr.asarray(rd6_t, dtype=dt), pidx)

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r2_s = tr.maximum(r2, 1e-12)
        r = tr.sqrt(r2_s)
        r6 = r2_s * r2_s * r2_s
        v_raw = a_e * tr.exp(-r * irho_e) - c6_e / (r6 + rd6_e)
        if has_c8:
            c8_e = tr.indexed_select(tr.asarray(c8_t, dtype=dt), pidx)
            rd8_e = tr.indexed_select(tr.asarray(rd8_t, dtype=dt), pidx)
            v_raw = v_raw - c8_e / (r6 * r2_s + rd8_e)

        if r_on is not None and r_on < rcut:
            u = tr.clip((r - float(r_on)) / float(rcut - r_on), 0.0, 1.0)
            u2 = u * u
            sw = 1.0 - (u2 * u) * (10.0 - 15.0 * u + 6.0 * u2)
            v_edge = tr.where(r2 < rc2, v_raw * sw, 0.0)
        else:
            sh_e = tr.indexed_select(tr.asarray(sh_t, dtype=dt), pidx)
            v_edge = tr.where(r2 < rc2, v_raw - sh_e, 0.0)

        atom_e = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, 0.5 * v_edge, axis=0
        )
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="classical-buckingham",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
    )
