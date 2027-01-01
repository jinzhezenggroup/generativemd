"""Pure Array-API Ziegler-Biersack-Littmark (ZBL) universal screened nuclear repulsion frontend.

Implements the exact ZBL (1985) screened Coulomb repulsion across all 118 chemical
elements with LAMMPS-compatible C^2-continuous inner/outer switching S_ij(r) on
[r_inner, rcut] so V(rcut) = V'(rcut) = V''(rcut) = 0 and S'(r_inner) = S''(r_inner) = 0.

Primary use cases:
  1. Short-range repulsive stabilization overlay for any MLIP:
       ``pot = gmd.potential("model.pt") + gmd.potential("zbl", species=["W", "He"])``
  2. High-energy radiation-damage collision cascades.
"""

from __future__ import annotations

import json
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generative_compiler.mlip.spec import (
    EdgeGraphInputs,
    MlipModelSpec,
    trace_edge_mlip,
)

from ._spline import trace_csr_fused_pair_potential

if typing.TYPE_CHECKING:
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram

BOHR_ANG = 0.529177210903
COULOMB_EV_ANG = 14.39964547842567

_ELEMENTS_118 = (
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
)
ATOMIC_NUMBER: dict[str, int] = {sym: idx + 1 for idx, sym in enumerate(_ELEMENTS_118)}

_ZBL_C = (0.18175, 0.50986, 0.28022, 0.02817)
_ZBL_D = (3.19980, 0.94229, 0.40290, 0.20162)


@dataclass(frozen=True)
class ZBLParams:
    """Multi-species ZBL screened nuclear repulsion configuration (eV, Angstrom)."""

    species: tuple[str, ...]
    atomic_numbers: tuple[float, ...]
    r_inner: float = 1.5
    rcut: float = 2.5


ZBL_PRESETS: dict[str, ZBLParams] = {
    "si": ZBLParams(species=("Si",), atomic_numbers=(14.0,), r_inner=1.5, rcut=2.5),
    "w_he": ZBLParams(
        species=("W", "He"), atomic_numbers=(74.0, 2.0), r_inner=1.8, rcut=3.0
    ),
    "fe": ZBLParams(species=("Fe",), atomic_numbers=(26.0,), r_inner=1.6, rcut=2.6),
    "water": ZBLParams(
        species=("O", "H"), atomic_numbers=(8.0, 1.0), r_inner=0.9, rcut=1.6
    ),
}


def _zbl_raw_e_d1_d2(
    r: float, z_prod_ke: float, inv_a: float
) -> tuple[float, float, float]:
    """Evaluate raw ZBL (V, V', V'') at scalar distance ``r`` for switching coefficients."""
    x = r * inv_a
    phi = sum(c * np.exp(-d * x) for c, d in zip(_ZBL_C, _ZBL_D, strict=True))
    dphi_dr = sum(
        -c * d * inv_a * np.exp(-d * x) for c, d in zip(_ZBL_C, _ZBL_D, strict=True)
    )
    d2phi_dr2 = sum(
        c * (d * inv_a) ** 2 * np.exp(-d * x)
        for c, d in zip(_ZBL_C, _ZBL_D, strict=True)
    )
    inv_r = 1.0 / r
    pref = z_prod_ke * inv_r
    v0 = float(pref * phi)
    v1 = float(pref * (dphi_dr - phi * inv_r))
    v2 = float(pref * (d2phi_dr2 - 2.0 * dphi_dr * inv_r + 2.0 * phi * inv_r * inv_r))
    return v0, v1, v2


def load_zbl_params(
    source: str | Path | ZBLParams = "si",
    *,
    species: typing.Sequence[str] | None = None,
) -> ZBLParams:
    """Resolve ZBL parameters from a preset, JSON file, or element list."""
    if isinstance(source, ZBLParams):
        base = source
    else:
        key = str(source).strip().lower()
        p = Path(str(source))
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            sp_j = tuple(str(s) for s in data["species"])
            zs_j = tuple(
                float(z)
                for z in data.get("atomic_numbers", [ATOMIC_NUMBER[s] for s in sp_j])
            )
            base = ZBLParams(
                species=sp_j,
                atomic_numbers=zs_j,
                r_inner=float(data.get("r_inner", 1.5)),
                rcut=float(data.get("rcut", 2.5)),
            )
        elif key in ZBL_PRESETS and species is None:
            base = ZBL_PRESETS[key]
        else:
            sp_auto = tuple(species) if species is not None else ("Si",)
            zs_auto = tuple(float(ATOMIC_NUMBER[s]) for s in sp_auto)
            r_in = ZBL_PRESETS[key].r_inner if key in ZBL_PRESETS else 1.5
            r_c = ZBL_PRESETS[key].rcut if key in ZBL_PRESETS else 2.5
            return ZBLParams(
                species=sp_auto, atomic_numbers=zs_auto, r_inner=r_in, rcut=r_c
            )

    if species is not None:
        sp_req = tuple(species)
        z_map = dict(zip(base.species, base.atomic_numbers, strict=True))
        zs_req = tuple(float(z_map.get(s, ATOMIC_NUMBER[s])) for s in sp_req)
        return ZBLParams(
            species=sp_req,
            atomic_numbers=zs_req,
            r_inner=base.r_inner,
            rcut=base.rcut,
        )
    return base


def load_and_trace_zbl(
    source: str | Path | ZBLParams = "si",
    *,
    species: typing.Sequence[str] | None = None,
    r_inner: float | None = None,
    rcut: float | None = None,
    edge_dtype: str = "float64",
    csr_spline_fusion: bool = True,
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace multi-element C^2-switched ZBL potential into dynamic ``(N, E)`` TensorIR."""
    params = load_zbl_params(source, species=species)
    sp = params.species
    z_arr = np.asarray(params.atomic_numbers, dtype=np.float64)
    rc_val = float(rcut) if rcut is not None else float(params.rcut)
    rin_val = float(r_inner) if r_inner is not None else float(params.r_inner)
    rcut = rc_val
    r_inner = rin_val
    if not (0.0 < r_inner < rcut):
        raise ValueError(f"ZBL requires 0 < r_inner ({r_inner}) < rcut ({rcut})")

    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    p_cnt = len(sp)
    z_ke_mat = (COULOMB_EV_ANG * z_arr[:, None] * z_arr[None, :]).astype(np.float64)
    a_mat = (0.8854 * BOHR_ANG) / (z_arr[:, None] ** 0.23 + z_arr[None, :] ** 0.23)
    inv_a_mat = (1.0 / a_mat).astype(np.float64)

    # Precompute exact LAMMPS C^2 switching coefficients A/3, B/4, C for each pair (i, j):
    #   S(r) = C                                     for r < r_inner
    #   S(r) = C + (A/3)*(r-r_in)^3 + (B/4)*(r-r_in)^4   for r_inner <= r < rcut
    sw_a3 = np.zeros((p_cnt, p_cnt), dtype=np.float64)
    sw_b4 = np.zeros((p_cnt, p_cnt), dtype=np.float64)
    sw_c0 = np.zeros((p_cnt, p_cnt), dtype=np.float64)
    delta = rcut - r_inner
    for i in range(p_cnt):
        for j in range(p_cnt):
            ec, fc, kc = _zbl_raw_e_d1_d2(rcut, z_ke_mat[i, j], inv_a_mat[i, j])
            a_val = (-3.0 * fc + delta * kc) / (delta * delta)
            b_val = (2.0 * fc - delta * kc) / (delta * delta * delta)
            c_val = -ec - (a_val / 3.0) * (delta**3) - (b_val / 4.0) * (delta**4)
            sw_a3[i, j] = a_val / 3.0
            sw_b4[i, j] = b_val / 4.0
            sw_c0[i, j] = c_val

    if csr_spline_fusion:

        def _pair_edge_e(ti: int, tj: int, r: np.ndarray) -> np.ndarray:
            rs = np.maximum(r, 1e-8)
            x = rs * float(inv_a_mat[ti, tj])
            phi = (
                _ZBL_C[0] * np.exp(-_ZBL_D[0] * x)
                + _ZBL_C[1] * np.exp(-_ZBL_D[1] * x)
                + _ZBL_C[2] * np.exp(-_ZBL_D[2] * x)
                + _ZBL_C[3] * np.exp(-_ZBL_D[3] * x)
            )
            v_raw = (float(z_ke_mat[ti, tj]) / rs) * phi
            t = np.maximum(rs - r_inner, 0.0)
            s_sw = float(sw_c0[ti, tj]) + (t**3) * (
                float(sw_a3[ti, tj]) + float(sw_b4[ti, tj]) * t
            )
            return 0.5 * np.where(r < rcut, v_raw + s_sw, 0.0)

        return trace_csr_fused_pair_potential(
            _pair_edge_e,
            species=sp,
            rcut=rcut,
            architecture="classical-zbl",
            edge_dtype=edge_dtype,
            spline_step=0.002,
            r_core=0.12,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )

    z_ke_t = z_ke_mat.astype(np_dt)
    inv_a_t = inv_a_mat.astype(np_dt)
    sw_a3_t = sw_a3.astype(np_dt)
    sw_b4_t = sw_b4.astype(np_dt)
    sw_c0_t = sw_c0.astype(np_dt)

    def energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr = g.tracer
        dt = edge_dtype
        pair_idx = [(0, g.dst_type_e), (1, g.src_type_e)]
        z_ke = tr.indexed_select(tr.asarray(z_ke_t, dtype=dt), pair_idx)
        inv_a = tr.indexed_select(tr.asarray(inv_a_t, dtype=dt), pair_idx)
        a3 = tr.indexed_select(tr.asarray(sw_a3_t, dtype=dt), pair_idx)
        b4 = tr.indexed_select(tr.asarray(sw_b4_t, dtype=dt), pair_idx)
        c0 = tr.indexed_select(tr.asarray(sw_c0_t, dtype=dt), pair_idx)

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-16))
        x = r * inv_a
        phi = (
            _ZBL_C[0] * tr.exp(-_ZBL_D[0] * x)
            + _ZBL_C[1] * tr.exp(-_ZBL_D[1] * x)
            + _ZBL_C[2] * tr.exp(-_ZBL_D[2] * x)
            + _ZBL_C[3] * tr.exp(-_ZBL_D[3] * x)
        )
        v_raw = (z_ke / r) * phi
        t = tr.maximum(r - r_inner, 0.0)
        t3 = t * t * t
        s_sw = c0 + t3 * (a3 + b4 * t)
        v_edge = tr.where(r2 < (rcut * rcut), v_raw + s_sw, 0.0)

        atom_e = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype=dt), g.dst_idx, 0.5 * v_edge, axis=0
        )
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="classical-zbl",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
    )
