"""Exact O(E) Pure Array-API Finnis-Sinclair EAM (``eam/fs``) & Sutton-Chen Metal Frontend.

Generalizes ``eam/alloy`` so the electron density contributed at atom ``i`` by
neighbor ``j`` depends on **both** species ``(t_i, t_j)``:

  rho_i = sum_{j != i} rho_{t_i, t_j}(r_ij),
  E     = sum_i F_{t_i}(rho_i) + 0.5 * sum_{i != j} phi_{t_i, t_j}(r_ij).

Supports:
  - Standard LAMMPS ``.eam.fs`` tabulated files via native ``cubic_spline_1d``.
  - Analytic Finnis & Sinclair (1984, Phil. Mag. A 50, 45) BCC transition-metal
    presets (``"fe"``, ``"w"``, ``"mo"``, ``"v"``).
  - Analytic Sutton & Chen (1990, Phil. Mag. Lett. 61, 139) FCC metal presets
    (``"cu_sc"``, ``"ag_sc"``, ``"au_sc"``, ``"ni_sc"``, ``"pt_sc"``).
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from generative_compiler.mlip.spec import (
    EdgeGraphInputs,
    MlipModelSpec,
    trace_edge_mlip,
)

from .eam import _natural_cubic_spline_coeffs

if typing.TYPE_CHECKING:
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram


@dataclass(frozen=True)
class EAMFSParams:
    """Tabulated Finnis-Sinclair EAM potential (LAMMPS ``eam/fs`` format: eV, Angstrom)."""

    species: tuple[str, ...]
    nrho: int
    drho: float
    nr: int
    dr: float
    rcut: float
    F_tab: np.ndarray  # (P, nrho)
    rho_tab: np.ndarray  # (P, P, nr) — rho_tab[dst_type, src_type, r_idx]
    phi_tab: np.ndarray  # (P, P, nr) — symmetric pair energy phi(r)


def parse_lammps_eam_fs(path: str | Path) -> EAMFSParams:
    """Parse a standard LAMMPS ``.eam.fs`` multi-element Finnis-Sinclair file."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    hdr = lines[3].split()
    ntypes = int(hdr[0])
    species = tuple(hdr[1 : 1 + ntypes])
    grid = lines[4].split()
    nrho, drho = int(grid[0]), float(grid[1])
    nr, dr, rcut = int(grid[2]), float(grid[3]), float(grid[4])

    idx = 5
    F_tab = np.zeros((ntypes, nrho), dtype=np.float64)
    rho_tab = np.zeros((ntypes, ntypes, nr), dtype=np.float64)

    def read_floats(count: int, cur_idx: int) -> tuple[np.ndarray, int]:
        vals: list[float] = []
        while len(vals) < count:
            vals.extend(float(t) for t in lines[cur_idx].split())
            cur_idx += 1
        return np.asarray(vals[:count], dtype=np.float64), cur_idx

    # In LAMMPS eam/fs format, element block `src` contains F_src(rho) followed by
    # `ntypes` density tables rho_{dst=0..P-1, src}(r).
    for src_t in range(ntypes):
        idx += 1  # element header line (atomic number, mass, lattice const, crystal)
        F_tab[src_t], idx = read_floats(nrho, idx)
        for dst_t in range(ntypes):
            rho_tab[dst_t, src_t], idx = read_floats(nr, idx)

    phi_tab = np.zeros((ntypes, ntypes, nr), dtype=np.float64)
    r_grid = np.arange(nr, dtype=np.float64) * dr
    r_safe = np.where(r_grid > 1e-12, r_grid, 1.0)
    for i in range(ntypes):
        for j in range(i + 1):
            r_phi, idx = read_floats(nr, idx)
            phi = r_phi / r_safe
            phi[0] = phi[1]
            phi_tab[i, j] = phi
            phi_tab[j, i] = phi

    return EAMFSParams(
        species=species,
        nrho=nrho,
        drho=drho,
        nr=nr,
        dr=dr,
        rcut=rcut,
        F_tab=F_tab,
        rho_tab=rho_tab,
        phi_tab=phi_tab,
    )


# Finnis & Sinclair (1984), Phil. Mag. A 50, 45 — Table 1 & 2 BCC metal parameters:
#   phi(r) = (r - c)^2 * (c0 + c1*r + c2*r^2)   for r <= c
#   rho(r) = (r - d)^2 + beta * (r - d)^3 / d   for r <= d
#   F(rho) = -A * sqrt(rho)
_FS_BCC_TABLE: dict[
    str, tuple[str, float, float, float, float, float, float, float]
] = {
    # key: (symbol, d, A, beta, c, c0, c1, c2)
    "fe": ("Fe", 3.569745, 1.828905, 1.80, 3.40, 1.2371147, -0.3592185, -0.0385607),
    "w": ("W", 4.400224, 1.896373, 0.00, 3.25, 47.1346499, -33.7665655, 6.2541999),
    "mo": ("Mo", 4.114825, 1.887117, 0.00, 3.25, 43.4475218, -31.9332978, 6.0804249),
    "v": ("V", 3.692767, 2.010637, 0.00, 3.80, -0.8816318, 1.4907756, -0.3976370),
}

# Sutton & Chen (1990), Phil. Mag. Lett. 61, 139 — FCC metal parameters:
#   (symbol, eps [eV], a0 [A], c, n_exp, m_exp)
_SC_FCC_TABLE: dict[str, tuple[str, float, float, float, int, int]] = {
    "cu_sc": ("Cu", 0.012382, 3.610, 39.432, 9, 6),
    "ag_sc": ("Ag", 0.002542, 4.090, 144.41, 12, 6),
    "au_sc": ("Au", 0.012793, 4.080, 34.408, 10, 8),
    "ni_sc": ("Ni", 0.015707, 3.520, 39.432, 9, 6),
    "pt_sc": ("Pt", 0.019833, 3.920, 34.408, 10, 8),
}


def make_finnis_sinclair_preset(key: str) -> EAMFSParams:
    """Build tabulated EAMFSParams for a Finnis-Sinclair BCC or Sutton-Chen FCC preset."""
    low = key.strip().lower()
    if low in _FS_BCC_TABLE:
        sym, d_cut, a_emb, beta, c_cut, c0, c1, c2 = _FS_BCC_TABLE[low]
        rcut = float(max(c_cut, d_cut))
        dr = 0.005
        nr = round(rcut / dr) + 1
        rcut = (nr - 1) * dr
        r = np.arange(nr, dtype=np.float64) * dr
        phi = np.where(r < c_cut, ((r - c_cut) ** 2) * (c0 + c1 * r + c2 * r * r), 0.0)
        dr_d = r - d_cut
        rho = np.where(
            r < d_cut, (dr_d * dr_d) + beta * (dr_d * dr_d * dr_d) / d_cut, 0.0
        )
        rho = np.maximum(rho, 0.0)
        rho_max = 160.0
        drho = 0.1
        nrho = round(rho_max / drho) + 1
        rho_grid = np.arange(nrho, dtype=np.float64) * drho
        F = -a_emb * np.sqrt(rho_grid + 1e-12)
        F[0] = 0.0
        return EAMFSParams(
            species=(sym,),
            nrho=nrho,
            drho=drho,
            nr=nr,
            dr=dr,
            rcut=rcut,
            F_tab=F[None, :],
            rho_tab=rho[None, None, :],
            phi_tab=phi[None, None, :],
        )

    if low in _SC_FCC_TABLE:
        sym, eps, a0, c_sc, n_exp, m_exp = _SC_FCC_TABLE[low]
        rcut = 6.0
        r_on = 5.2
        dr = 0.005
        nr = round(rcut / dr) + 1
        r = np.arange(nr, dtype=np.float64) * dr
        r_s = np.maximum(r, 0.5)
        u = np.clip((r - r_on) / (rcut - r_on), 0.0, 1.0)
        sw = 1.0 - (u**3) * (10.0 - 15.0 * u + 6.0 * u * u)
        phi = eps * ((a0 / r_s) ** n_exp) * sw
        rho = ((a0 / r_s) ** m_exp) * sw
        rho_max = 160.0
        drho = 0.1
        nrho = round(rho_max / drho) + 1
        rho_grid = np.arange(nrho, dtype=np.float64) * drho
        F = -eps * c_sc * np.sqrt(rho_grid + 1e-12)
        F[0] = 0.0
        return EAMFSParams(
            species=(sym,),
            nrho=nrho,
            drho=drho,
            nr=nr,
            dr=dr,
            rcut=rcut,
            F_tab=F[None, :],
            rho_tab=rho[None, None, :],
            phi_tab=phi[None, None, :],
        )

    raise KeyError(f"Unknown EAM-FS / Sutton-Chen preset {key!r}")


def load_and_trace_eam_fs(
    source: str | Path | EAMFSParams = "fe",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float64",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a Finnis-Sinclair (``eam/fs``) or Sutton-Chen potential into dynamic TensorIR."""
    if isinstance(source, EAMFSParams):
        params = source
    else:
        key = str(source).strip().lower()
        if key in _FS_BCC_TABLE or key in _SC_FCC_TABLE:
            params = make_finnis_sinclair_preset(key)
        else:
            params = parse_lammps_eam_fs(source)

    sp = tuple(species) if species is not None else params.species
    idx_map = [params.species.index(s) for s in sp]
    p_cnt = len(sp)
    rcut = float(params.rcut)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    n_r_seg = params.nr - 1
    n_r_pad = n_r_seg + 3
    r_stride = n_r_pad * params.dr
    zero_pad = np.zeros((3, 2, 4), dtype=np.float64)
    pair_blocks = []
    for a in range(p_cnt):
        for b in range(p_cnt):
            c_rho = _natural_cubic_spline_coeffs(
                params.rho_tab[idx_map[a], idx_map[b]], params.dr
            )
            c_phi = _natural_cubic_spline_coeffs(
                0.5 * params.phi_tab[idx_map[a], idx_map[b]], params.dr
            )
            pair_blocks.append(
                np.concatenate([np.stack([c_rho, c_phi], axis=1), zero_pad], axis=0)
            )
    rad_spline_np = np.ascontiguousarray(
        np.concatenate(pair_blocks, axis=0), dtype=np_dt
    )
    off_d_np = (np.arange(p_cnt, dtype=np.float64) * (p_cnt * r_stride)).astype(np_dt)
    off_s_np = (np.arange(p_cnt, dtype=np.float64) * r_stride).astype(np_dt)
    inv_dr_exact = Fraction(1) / Fraction(str(params.dr))
    l_map_eam = np.array([0, 0], dtype=np.int64)

    n_rho_seg = params.nrho - 1
    rho_stride = n_rho_seg * params.drho
    F_blocks = [
        _natural_cubic_spline_coeffs(params.F_tab[idx_map[a]], params.drho)[:, None, :]
        for a in range(p_cnt)
    ]
    F_spline_np = np.concatenate(F_blocks, axis=0).astype(np_dt)
    off_rho_np = (np.arange(p_cnt, dtype=np.float64) * rho_stride).astype(np_dt)
    inv_drho_exact = Fraction(1) / Fraction(str(params.drho))
    rho_hi = (n_rho_seg - 1e-4) * params.drho

    def energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr = g.tracer
        dt = edge_dtype
        n_a, n_e = g.n_atoms, g.n_edges
        r = tr.sqrt(tr.sum(g.edge_vec * g.edge_vec, axis=-1) + 1e-24)
        if p_cnt > 1:
            r_pair = (
                r
                + tr.take(tr.asarray(off_d_np, dtype=dt), g.dst_type_e, axis=0)
                + tr.take(tr.asarray(off_s_np, dtype=dt), g.src_type_e, axis=0)
            )
        else:
            r_pair = r
        rad = tr.reshape(
            tr.cubic_spline_1d(
                r_pair,
                tr.asarray(rad_spline_np, dtype=dt),
                lower=0,
                inv_step=inv_dr_exact,
            ),
            (n_e, 1, 2),
        )
        rad2 = tr.take(rad, tr.asarray(l_map_eam, dtype="int64"), axis=1)
        ones_e = tr.reshape(tr.pow(r, 0), (n_e, 1))
        b2 = tr.concat([ones_e, g.edge_vec[:, 0:1]], axis=-1)
        node_acc = tr.scatter_add(
            tr.zeros((n_a, 2, 2), dtype=dt),
            g.dst_idx,
            rad2 * tr.reshape(b2, (n_e, 2, 1)),
            axis=0,
        )
        rho_i = tr.clip(node_acc[:, 0, 0], 0.0, rho_hi)
        e_pair_i = node_acc[:, 0, 1]

        rho_shifted = rho_i + tr.take(
            tr.asarray(off_rho_np, dtype=dt), g.dst_type, axis=0
        )
        e_emb_i = tr.reshape(
            tr.cubic_spline_1d(
                rho_shifted,
                tr.asarray(F_spline_np, dtype=dt),
                lower=0,
                inv_step=inv_drho_exact,
            ),
            (g.n_atoms,),
        )
        atom_e = e_pair_i + e_emb_i
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="classical-eam-fs",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
    )
