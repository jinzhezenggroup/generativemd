"""Exact O(E) Pure Array-API Stillinger-Weber (2-body + 3-body) potential frontend.

Key mathematical insight:
  The Stillinger-Weber 3-body energy around atom ``i``,

    E_3(i) = sum_{j < k} lambda * eps * w_ij * w_ik * (cos(theta_jik) - c0)^2,

  with ``w_ij = exp(gamma * sigma / (r_ij - a * sigma))`` and unit bond vector
  ``u_ij = r_ij / r_ij``, is algebraically **exact** in O(E) time via rank-0/1/2
  moment contractions (zero O(E * d) triplet enumeration!):

    S_i = sum_j w_ij                                 (scalar)
    V_i = sum_j w_ij * u_ij                          (3-vector)
    T_i = sum_j w_ij * (u_ij (x) u_ij)               (symmetric 3x3 tensor)
    D_i = sum_j w_ij^2                               (self-pair j=k subtraction)

    E_3(i) = 0.5 * lambda * eps * (||T_i||_F^2 - 2*c0*||V_i||^2 + c0^2*S_i^2 - (1-c0)^2*D_i).

Built-in presets:
  - ``"si"``: Classic Stillinger & Weber (1985) silicon (Phys. Rev. B 31, 5262).
  - ``"mw"``: Molinero & Moore (2009) monatomic water (J. Phys. Chem. B 113, 4008).
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generative_compiler.mlip.spec import (
    EdgeGraphInputs,
    MlipModelSpec,
    trace_edge_mlip,
)

from ._spline import build_pair_hermite_spline

if typing.TYPE_CHECKING:
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram


@dataclass(frozen=True)
class SWParams:
    """Single-species Stillinger-Weber parameters (LAMMPS metal units: eV, Angstrom)."""

    species: str
    epsilon: float
    sigma: float
    a: float
    lam: float
    gamma: float
    cos_theta0: float
    A: float
    B: float
    p: int = 4
    q: int = 0
    tol: float = 0.0

    @property
    def rcut(self) -> float:
        return self.a * self.sigma


SW_PRESETS: dict[str, SWParams] = {
    "si": SWParams(
        species="Si",
        epsilon=2.1683,
        sigma=2.0951,
        a=1.80,
        lam=21.0,
        gamma=1.20,
        cos_theta0=-1.0 / 3.0,
        A=7.049556277,
        B=0.6022245584,
        p=4,
        q=0,
    ),
    "mw": SWParams(
        species="O",
        epsilon=6.189 / 23.06054783061903,  # 6.189 kcal/mol -> eV
        sigma=2.3925,
        a=1.80,
        lam=23.15,
        gamma=1.20,
        cos_theta0=-1.0 / 3.0,
        A=7.049556277,
        B=0.6022245584,
        p=4,
        q=0,
    ),
}


def parse_lammps_sw(path: str | Path) -> SWParams:
    """Parse a single-species LAMMPS ``.sw`` parameter file."""
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = line.split()
        if len(toks) >= 14:
            return SWParams(
                species=toks[0],
                epsilon=float(toks[3]),
                sigma=float(toks[4]),
                a=float(toks[5]),
                lam=float(toks[6]),
                gamma=float(toks[7]),
                cos_theta0=float(toks[8]),
                A=float(toks[9]),
                B=float(toks[10]),
                p=round(float(toks[11])),
                q=round(float(toks[12])),
                tol=float(toks[13]),
            )
    raise ValueError(f"No valid Stillinger-Weber entry found in {path}")


def load_sw_params(source: str | Path | SWParams) -> SWParams:
    if isinstance(source, SWParams):
        return source
    key = str(source).strip().lower()
    if key in SW_PRESETS:
        return SW_PRESETS[key]
    return parse_lammps_sw(source)


def load_and_trace_sw(
    source: str | Path | SWParams = "si",
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float64",
    trace_n_atoms: int = 4,
    trace_n_edges: int = 12,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace exact O(E) Stillinger-Weber 2-body + 3-body potential into dynamic ``(N, E)`` TensorIR."""
    p = load_sw_params(source)
    sp = tuple(species) if species is not None else (p.species,)
    rcut = p.rcut
    inv_sig = 1.0 / p.sigma
    c0 = p.cos_theta0
    two_c0 = 2.0 * c0
    c0_sq = c0 * c0
    one_minus_c0_sq = (1.0 - c0) * (1.0 - c0)
    half_lam_eps = 0.5 * p.lam * p.epsilon
    half_A_eps = 0.5 * p.A * p.epsilon
    s2 = float(np.sqrt(2.0))

    # Pre-tabulate the 3 pure-radial channels [e2(r), w(r)^2, w(r)] into a single
    # L1-cached cubic Hermite spline so the compiler's BilinearSplineScatter
    # inline-edge pass (bss_inline_edge_fused) absorbs ALL E-axis work into two
    # zero-HBM CSR kernels with persistent CUDA Graph replay!
    def _sw_radial_curves(_ti: int, _tj: int, r_pts: np.ndarray) -> np.ndarray:
        rs = r_pts * inv_sig
        inside = rs < (p.a - 1e-6)
        denom = np.minimum(rs - p.a, -1e-6)
        inv_rs = 1.0 / np.maximum(rs, 1e-6)
        inv_rs_p = inv_rs**p.p
        inv_rs_q = (inv_rs**p.q) if p.q != 0 else np.ones_like(inv_rs)
        exp2 = np.where(inside, np.exp(np.maximum(1.0 / denom, -80.0)), 0.0)
        e2_c = half_A_eps * (p.B * inv_rs_p - inv_rs_q) * exp2
        w_c = np.where(inside, np.exp(np.maximum(p.gamma / denom, -80.0)), 0.0)
        return np.stack([e2_c, w_c * w_c, w_c], axis=-1)

    rad_spl_np, off_d_np, off_s_np, inv_step_exact = build_pair_hermite_spline(
        _sw_radial_curves,
        species=sp,
        rcut=rcut,
        n_channels=3,
        edge_dtype=edge_dtype,
        spline_step=0.002,
        r_core=0.35,
    )

    def energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr = g.tracer
        dt = edge_dtype
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(r2 + 1e-24)
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r
        one = ux * 0.0 + 1.0

        if len(sp) > 1:
            r_q = (
                r
                + tr.take(tr.asarray(off_d_np, dtype=dt), g.dst_type_e, axis=0)
                + tr.take(tr.asarray(off_s_np, dtype=dt), g.src_type_e, axis=0)
            )
        else:
            r_q = r
        rad_e = tr.cubic_spline_1d(
            r_q,
            tr.asarray(rad_spl_np, dtype=dt),
            lower=0,
            inv_step=inv_step_exact,
        )  # (E, 3): [e2(r), w(r)^2, w(r)]

        # 12-channel angular basis B(u) paired with l_map=(0, 1, 2, 2, ..., 2) into
        # (E, 12, 1) BilinearSplineScatter so bss_inline_edge_fused eliminates ALL
        # E-axis HBM buffers and enables whole-step CUDA Graph replay!
        basis_e = tr.stack(
            [
                one,
                one,
                one,
                ux,
                uy,
                uz,
                ux * ux,
                uy * uy,
                uz * uz,
                s2 * ux * uy,
                s2 * ux * uz,
                s2 * uy * uz,
            ],
            axis=-1,
        )  # (E, 12)
        l_map_sw = tr.asarray([0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2], dtype="int64")
        rad_3d = tr.reshape(rad_e, (g.n_edges, 3, 1))
        rad_m = tr.take(rad_3d, l_map_sw, axis=1)  # (E, 12, 1)
        payload_e = rad_m * tr.reshape(basis_e, (g.n_edges, 12, 1))  # (E, 12, 1)
        acc_n = tr.scatter_add(
            tr.zeros((g.n_atoms, 12, 1), dtype=dt), g.dst_idx, payload_e, axis=0
        )

        e2_atom = acc_n[:, 0, 0]
        D = acc_n[:, 1, 0]
        S = acc_n[:, 2, 0]
        V = acc_n[:, 3:6, 0]
        T = acc_n[:, 6:12, 0]

        t_frob2 = tr.sum(T * T, axis=-1)
        v_norm2 = tr.sum(V * V, axis=-1)
        e3_atom = half_lam_eps * (
            t_frob2 - two_c0 * v_norm2 + c0_sq * (S * S) - one_minus_c0_sq * D
        )

        atom_e = e2_atom + e3_atom
        total_e = tr.sum(atom_e)
        return total_e, atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="classical-sw",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=False,
    )
