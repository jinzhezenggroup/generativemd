"""Exact O(E) Pure Array-API Embedded Atom Method (EAM / EAM-alloy) frontend.

Supports:
  - Standard LAMMPS ``.eam.alloy`` (``setfl``) tabulated potential files via
    GenerativeQC's native uniform 1D cubic spline primitive (``cubic_spline_1d``)
    for embedding ``F_a(rho)``, electron density ``rho_b(r)``, and pair ``phi_ab(r)``.
  - Built-in analytic Sutton-Chen Cu preset (``"cu"``) for zero-file testing.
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

if typing.TYPE_CHECKING:
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram


def _natural_cubic_spline_coeffs(y: np.ndarray, dx: float) -> np.ndarray:
    """Compute (M-1, 4) normalized cubic spline coefficients on u in [0, 1]."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    h = float(dx)
    if n < 2:
        raise ValueError("Spline table requires at least 2 grid points")
    if n == 2:
        m = np.zeros(2, dtype=np.float64)
    else:
        rhs = (6.0 / (h * h)) * (y[2:] - 2.0 * y[1:-1] + y[:-2])
        k = n - 2
        diag = np.full(k, 4.0, dtype=np.float64)
        off = np.ones(k - 1, dtype=np.float64)
        c_p = np.zeros(k, dtype=np.float64)
        d_p = np.zeros(k, dtype=np.float64)
        c_p[0] = off[0] / diag[0] if k > 1 else 0.0
        d_p[0] = rhs[0] / diag[0]
        for i in range(1, k):
            denom = diag[i] - off[i - 1] * c_p[i - 1]
            c_p[i] = (off[i] / denom) if i < k - 1 else 0.0
            d_p[i] = (rhs[i] - off[i - 1] * d_p[i - 1]) / denom
        m_int = np.zeros(k, dtype=np.float64)
        m_int[-1] = d_p[-1]
        for i in range(k - 2, -1, -1):
            m_int[i] = d_p[i] - c_p[i] * m_int[i + 1]
        m = np.concatenate(([0.0], m_int, [0.0]))

    a = y[:-1]
    b = (y[1:] - y[:-1]) / h - (h / 6.0) * (2.0 * m[:-1] + m[1:])
    c = 0.5 * m[:-1]
    d = (m[1:] - m[:-1]) / (6.0 * h)
    return np.stack([a, b * h, c * (h * h), d * (h * h * h)], axis=-1)


@dataclass(frozen=True)
class EAMAlloyParams:
    """Tabulated EAM-alloy potential (LAMMPS setfl format, units: eV, Angstrom)."""

    species: tuple[str, ...]
    nrho: int
    drho: float
    nr: int
    dr: float
    rcut: float
    F_tab: np.ndarray  # (P, nrho)
    rho_tab: np.ndarray  # (P, nr)
    phi_tab: np.ndarray  # (P, P, nr) — true phi(r)


def parse_lammps_eam_alloy(path: str | Path) -> EAMAlloyParams:
    """Parse a standard LAMMPS ``.eam.alloy`` (``setfl``) tabulated potential file."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    hdr = lines[3].split()
    ntypes = int(hdr[0])
    species = tuple(hdr[1 : 1 + ntypes])
    grid = lines[4].split()
    nrho, drho = int(grid[0]), float(grid[1])
    nr, dr, rcut = int(grid[2]), float(grid[3]), float(grid[4])

    idx = 5
    F_tab = np.zeros((ntypes, nrho), dtype=np.float64)
    rho_tab = np.zeros((ntypes, nr), dtype=np.float64)

    def read_floats(count: int, cur_idx: int) -> tuple[np.ndarray, int]:
        vals: list[float] = []
        while len(vals) < count:
            vals.extend(float(t) for t in lines[cur_idx].split())
            cur_idx += 1
        return np.asarray(vals[:count], dtype=np.float64), cur_idx

    for t in range(ntypes):
        idx += 1
        F_tab[t], idx = read_floats(nrho, idx)
        rho_tab[t], idx = read_floats(nr, idx)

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

    return EAMAlloyParams(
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


def make_sutton_chen_cu_eam() -> EAMAlloyParams:
    """Analytic Sutton-Chen Cu EAM preset (smoothly tapered to rcut=5.5 A)."""
    eps = 0.012382
    a0 = 3.610
    c = 39.432
    n_exp, m_exp = 9, 6
    rcut = 5.5
    r_on = 4.8
    nr = 1101
    dr = rcut / (nr - 1)  # 0.005 A exact
    r = np.linspace(0.0, rcut, nr)
    r_safe = np.maximum(r, 0.5)
    u = np.clip((r - r_on) / (rcut - r_on), 0.0, 1.0)
    sw = 1.0 - (u**3) * (10.0 - 15.0 * u + 6.0 * u * u)

    phi = eps * ((a0 / r_safe) ** n_exp) * sw
    rho = ((a0 / r_safe) ** m_exp) * sw

    nrho = 1201
    rho_max = 120.0
    drho = rho_max / (nrho - 1)  # 0.1 exact
    rho_grid = np.linspace(0.0, rho_max, nrho)
    F = -eps * c * np.sqrt(rho_grid + 1e-12)

    return EAMAlloyParams(
        species=("Cu",),
        nrho=nrho,
        drho=drho,
        nr=nr,
        dr=dr,
        rcut=rcut,
        F_tab=F[None, :],
        rho_tab=rho[None, :],
        phi_tab=phi[None, None, :],
    )


def load_and_trace_eam(
    source: str | Path | EAMAlloyParams = "cu",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float64",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace an EAM / EAM-alloy potential into dynamic ``(N, E)`` TensorIR via native ``cubic_spline_1d``."""
    if isinstance(source, EAMAlloyParams):
        params = source
    elif str(source).strip().lower() == "cu":
        params = make_sutton_chen_cu_eam()
    else:
        params = parse_lammps_eam_alloy(source)

    sp = tuple(species) if species is not None else params.species
    idx_map = [params.species.index(s) for s in sp]
    P = len(sp)
    rcut = float(params.rcut)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    # Pack all P*P radial splines into one contiguous (P*P*(n_r_seg+3), 2, 4) table
    # with 3 zero-padded tail intervals so BssInlineEdge auto-detects rcut and fuses
    # the entire E-axis pass into a zero-HBM-intermediate CSR kernel (csr_edge_fused=True):
    #   channel 0 = rho_b(r), channel 1 = 0.5 * phi_ab(r)
    n_r_seg = params.nr - 1
    n_r_pad = n_r_seg + 3
    r_stride = n_r_pad * params.dr
    zero_pad = np.zeros((3, 2, 4), dtype=np.float64)
    pair_blocks = []
    for a in range(P):
        for b in range(P):
            c_rho = _natural_cubic_spline_coeffs(params.rho_tab[idx_map[b]], params.dr)
            c_phi = _natural_cubic_spline_coeffs(
                0.5 * params.phi_tab[idx_map[a], idx_map[b]], params.dr
            )
            pair_blocks.append(
                np.concatenate([np.stack([c_rho, c_phi], axis=1), zero_pad], axis=0)
            )
    rad_spline_np = np.ascontiguousarray(
        np.concatenate(pair_blocks, axis=0), dtype=np_dt
    )
    off_d_np = (np.arange(P, dtype=np.float64) * (P * r_stride)).astype(np_dt)
    off_s_np = (np.arange(P, dtype=np.float64) * r_stride).astype(np_dt)
    inv_dr_exact = Fraction(1) / Fraction(str(params.dr))
    l_map_eam = np.array([0, 0], dtype=np.int64)

    # Pack all P embedding splines F_a(rho) into (P*n_rho_seg, 1, 4)
    n_rho_seg = params.nrho - 1
    rho_stride = n_rho_seg * params.drho
    F_blocks = [
        _natural_cubic_spline_coeffs(params.F_tab[idx_map[a]], params.drho)[:, None, :]
        for a in range(P)
    ]
    F_spline_np = np.concatenate(F_blocks, axis=0).astype(np_dt)
    off_rho_np = (np.arange(P, dtype=np.float64) * rho_stride).astype(np_dt)
    inv_drho_exact = Fraction(1) / Fraction(str(params.drho))
    rho_hi = (n_rho_seg - 1e-4) * params.drho

    def energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr = g.tracer
        dt = edge_dtype
        n_a, n_e = g.n_atoms, g.n_edges
        r = tr.sqrt(tr.sum(g.edge_vec * g.edge_vec, axis=-1) + 1e-24)
        if P > 1:
            r_pair = (
                r
                + tr.take(tr.asarray(off_d_np, dtype=dt), g.dst_type_e, axis=0)
                + tr.take(tr.asarray(off_s_np, dtype=dt), g.src_type_e, axis=0)
            )
        else:
            r_pair = r
        # Emit the exact (N, 2, 2) BilinearSplineScatter DAG so BssInlineEdge absorbs
        # the entire E-axis into a zero-HBM-edge CSR CUDA kernel:
        #   acc[:, 0, 0] = rho_i, acc[:, 0, 1] = e_pair_i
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
        total_e = tr.sum(atom_e)
        return total_e, atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="classical-eam",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
    )
