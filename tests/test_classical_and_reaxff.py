"""Verify TensorIR tracing, exact finite-difference forces, and O(N*d^2) triplet parity
for all classical & reactive force fields in gqc-potentials (LJ, SW, EAM, Tersoff, ReaxFF).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from generative_compiler.tensor import execute
from generativemd.potentials.ff.eam import load_and_trace_eam
from generativemd.potentials.ff.lj import load_and_trace_lj
from generativemd.potentials.ff.reaxff import (
    load_and_trace_reaxff,
    load_and_trace_reaxff_bo,
    load_and_trace_reaxff_vdw,
)
from generativemd.potentials.ff.sw import SW_PRESETS, load_and_trace_sw
from generativemd.potentials.ff.tersoff import TERSOFF_PRESETS, load_and_trace_tersoff

if TYPE_CHECKING:
    from typing import Any


def _build_edges(
    pos: np.ndarray, types: np.ndarray, rcut: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(pos)
    ev, dst, src, dte, ste = [], [], [], [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = pos[j] - pos[i]
            if np.linalg.norm(d) < rcut:
                ev.append(d)
                dst.append(i)
                src.append(j)
                dte.append(types[i])
                ste.append(types[j])
    return (
        np.asarray(ev, dtype=np.float64),
        np.asarray(dst, dtype=np.int64),
        np.asarray(src, dtype=np.int64),
        np.asarray(dte, dtype=np.int64),
        np.asarray(ste, dtype=np.int64),
    )


def _eval_traced(
    traced: Any,
    pos: np.ndarray,
    types: np.ndarray,
    rcut: float,
    need_src: bool = False,
) -> tuple[float, np.ndarray]:
    ev, dst, src, dte, ste = _build_edges(pos, types, rcut)
    feeds = dict(traced.weight_feeds)
    feeds.update(
        {
            "edge_vec": ev,
            "dst_idx": dst,
            "dst_type": types.astype(np.int64),
            "dst_type_e": dte,
            "src_type_e": ste,
            "bar_energy": np.array(1.0, dtype=np.float64),
        }
    )
    if need_src:
        feeds["src_idx"] = src
    res = execute(traced.program, feeds)
    out = res.outputs if hasattr(res, "outputs") else res
    e = float(np.asarray(out["energy"]).reshape(-1)[0])
    eg = np.asarray(out["edge_grad"], dtype=np.float64)
    f = np.zeros_like(pos)
    np.add.at(f, dst, eg)
    np.add.at(f, src, -eg)
    return e, f


def _check_fd_forces(
    label: str,
    traced: Any,
    pos: np.ndarray,
    types: np.ndarray,
    rcut: float,
    need_src: bool = False,
    tol: float = 1e-5,
) -> tuple[float, np.ndarray]:
    e0, f_ad = _eval_traced(traced, pos, types, rcut, need_src=need_src)
    eps = 1e-5
    f_fd = np.zeros_like(pos)
    for i in range(len(pos)):
        for c in range(3):
            p_p = pos.copy()
            p_m = pos.copy()
            p_p[i, c] += eps
            p_m[i, c] -= eps
            ep, _ = _eval_traced(traced, p_p, types, rcut, need_src=need_src)
            em, _ = _eval_traced(traced, p_m, types, rcut, need_src=need_src)
            f_fd[i, c] = -(ep - em) / (2.0 * eps)
    err = float(np.max(np.abs(f_ad - f_fd)))
    rmse = float(np.sqrt(np.mean((f_ad - f_fd) ** 2)))
    print(
        f"[FD-CHECK] {label:16s}: E={e0:12.6f} eV | F_RMSE={rmse:.3e} | F_max_err={err:.3e} eV/A"
    )
    assert err < tol, f"{label} FD force mismatch: max_err={err} >= {tol}"
    return e0, f_ad


def _bruteforce_sw_si(pos: np.ndarray) -> float:
    """Direct O(N*d^2) Stillinger-Weber 1985 reference energy."""
    p = SW_PRESETS["si"]
    n = len(pos)
    e2 = 0.0
    e3 = 0.0
    for i in range(n):
        nbrs = []
        for j in range(n):
            if i == j:
                continue
            d = pos[j] - pos[i]
            r = float(np.linalg.norm(d))
            if r < p.rcut:
                rs = r / p.sigma
                e2 += (
                    0.5
                    * p.A
                    * p.epsilon
                    * (p.B * (rs**-p.p) - 1.0)
                    * math.exp(1.0 / (rs - p.a))
                )
                nbrs.append((r, d / r))
        for a in range(len(nbrs)):
            ra, ua = nbrs[a]
            wa = math.exp(p.gamma / (ra / p.sigma - p.a))
            for b in range(a + 1, len(nbrs)):
                rb, ub = nbrs[b]
                wb = math.exp(p.gamma / (rb / p.sigma - p.a))
                cos_t = float(np.dot(ua, ub))
                e3 += p.lam * p.epsilon * wa * wb * ((cos_t - p.cos_theta0) ** 2)
    return e2 + e3


def _bruteforce_tersoff(pos: np.ndarray, key: str) -> float:
    """Direct O(N*d^2) Tersoff 1988 reference energy."""
    p = TERSOFF_PRESETS[key]
    n = len(pos)
    r_lo = p.R - p.D

    def fc(r: float) -> float:
        if r <= r_lo:
            return 1.0
        if r >= p.rcut:
            return 0.0
        return 0.5 - 0.5 * math.sin(0.5 * math.pi * (r - p.R) / p.D)

    def g(x: float) -> float:
        return p.gamma * (1.0 + (p.c / p.d) ** 2 - (p.c**2) / (p.d**2 + (p.h - x) ** 2))

    etot = 0.0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            rij_v = pos[j] - pos[i]
            rij = float(np.linalg.norm(rij_v))
            if rij >= p.rcut:
                continue
            uij = rij_v / rij
            zeta = 0.0
            for k in range(n):
                if k == i or k == j:
                    continue
                rik_v = pos[k] - pos[i]
                rik = float(np.linalg.norm(rik_v))
                if rik >= p.rcut:
                    continue
                zeta += fc(rik) * g(float(np.dot(uij, rik_v / rik)))
            b_ij = (1.0 + (p.beta * zeta) ** p.n) ** (-0.5 / p.n) if zeta > 0 else 1.0
            etot += (
                0.5
                * fc(rij)
                * (p.A * math.exp(-p.lam1 * rij) - b_ij * p.B * math.exp(-p.lam2 * rij))
            )
    return etot


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Lennard-Jones Ar cluster
    pos_ar = np.array(
        [
            [0.0, 0.0, 0.0],
            [3.75, 0.1, 0.0],
            [1.8, 3.2, 0.2],
            [1.9, 1.1, 3.1],
            [5.4, 2.9, 1.5],
        ],
        dtype=np.float64,
    )
    t_ar = np.zeros(len(pos_ar), dtype=np.int64)
    n_e_ar = len(_build_edges(pos_ar, t_ar, 8.5125)[1])
    tr_lj, sp_lj = load_and_trace_lj(
        "ar", edge_dtype="float64", trace_n_atoms=len(pos_ar), trace_n_edges=n_e_ar
    )
    _check_fd_forces("LJ (Ar)", tr_lj, pos_ar, t_ar, sp_lj.rcut)

    # 2. Stillinger-Weber Si (exact O(E) vs O(N*d^2) brute-force + FD forces!)
    pos_si = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.36, 1.36, 1.36],
            [2.72, 2.72, 0.0],
            [2.72, 0.0, 2.72],
            [0.0, 2.72, 2.72],
            [1.42, 4.01, 1.29],
        ],
        dtype=np.float64,
    ) + rng.normal(0.0, 0.08, size=(6, 3))
    t_si = np.zeros(len(pos_si), dtype=np.int64)
    n_e_sw = len(_build_edges(pos_si, t_si, SW_PRESETS["si"].rcut)[1])
    tr_sw, sp_sw = load_and_trace_sw(
        "si", edge_dtype="float64", trace_n_atoms=len(pos_si), trace_n_edges=n_e_sw
    )
    e_sw, _ = _check_fd_forces("SW (Si)", tr_sw, pos_si, t_si, sp_sw.rcut)
    e_sw_ref = _bruteforce_sw_si(pos_si)
    print(
        f"  [BRUTEFORCE-PARITY] SW Si: E_OE={e_sw:.12f} vs E_ref={e_sw_ref:.12f} | |dE|={abs(e_sw - e_sw_ref):.3e} eV"
    )
    assert abs(e_sw - e_sw_ref) < 1e-10

    # 3. EAM Cu (cubic-spline Sutton-Chen preset)
    pos_cu = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.55, 0.0, 0.0],
            [1.28, 2.21, 0.0],
            [1.28, 0.74, 2.08],
            [3.8, 2.1, 1.2],
        ],
        dtype=np.float64,
    ) + rng.normal(0.0, 0.05, size=(5, 3))
    t_cu = np.zeros(len(pos_cu), dtype=np.int64)
    n_e_cu = len(_build_edges(pos_cu, t_cu, 5.5)[1])
    tr_eam, sp_eam = load_and_trace_eam(
        "cu", edge_dtype="float64", trace_n_atoms=len(pos_cu), trace_n_edges=n_e_cu
    )
    _check_fd_forces("EAM (Cu)", tr_eam, pos_cu, t_cu, sp_eam.rcut)

    # 4. Tersoff Si & C (exact O(E) spherical-harmonic vs O(N*d^2) brute-force + FD forces!)
    n_e_tsi = len(_build_edges(pos_si, t_si, TERSOFF_PRESETS["si"].rcut)[1])
    tr_ter_si, sp_ter_si = load_and_trace_tersoff(
        "si", edge_dtype="float64", trace_n_atoms=len(pos_si), trace_n_edges=n_e_tsi
    )
    e_tsi, _ = _check_fd_forces("Tersoff (Si)", tr_ter_si, pos_si, t_si, sp_ter_si.rcut)
    e_tsi_ref = _bruteforce_tersoff(pos_si, "si")
    print(
        f"  [BRUTEFORCE-PARITY] Tersoff Si: E_OE={e_tsi:.12f} vs E_ref={e_tsi_ref:.12f} | |dE|={abs(e_tsi - e_tsi_ref):.3e} eV"
    )
    assert abs(e_tsi - e_tsi_ref) < 2e-6

    pos_c = pos_si * 0.65
    n_e_tc = len(_build_edges(pos_c, t_si, TERSOFF_PRESETS["c"].rcut)[1])
    tr_ter_c, sp_ter_c = load_and_trace_tersoff(
        "c", edge_dtype="float64", trace_n_atoms=len(pos_c), trace_n_edges=n_e_tc
    )
    e_tc, _ = _check_fd_forces("Tersoff (C)", tr_ter_c, pos_c, t_si, sp_ter_c.rcut)
    e_tc_ref = _bruteforce_tersoff(pos_c, "c")
    print(
        f"  [BRUTEFORCE-PARITY] Tersoff C:  E_OE={e_tc:.12f} vs E_ref={e_tc_ref:.12f} | |dE|={abs(e_tc - e_tc_ref):.3e} eV"
    )
    assert abs(e_tc - e_tc_ref) < 1e-5

    # 5. ReaxFF C/H/O (methanol-like cluster: C, O, 4 H) + dual-cutoff split parity
    pos_cho = np.array(
        [
            [0.00, 0.00, 0.00],  # C
            [1.43, 0.05, 0.00],  # O
            [-0.38, 1.02, 0.00],  # H
            [-0.38, -0.51, 0.89],  # H
            [-0.38, -0.51, -0.89],  # H
            [1.78, -0.84, 0.10],  # H
        ],
        dtype=np.float64,
    )
    types_cho = np.array([0, 2, 1, 1, 1, 1], dtype=np.int64)
    n_e_rx = len(_build_edges(pos_cho, types_cho, 10.0)[1])
    tr_rx, sp_rx = load_and_trace_reaxff(
        "cho", edge_dtype="float64", trace_n_atoms=len(pos_cho), trace_n_edges=n_e_rx
    )
    e_rx, f_rx = _check_fd_forces(
        "ReaxFF (C/H/O)", tr_rx, pos_cho, types_cho, sp_rx.rcut, need_src=True
    )

    # Verify dual-cutoff split (BO rcut=5.0 A + CSR-spline vdW rcut=10.0 A) matches monolithic ReaxFF
    # including a distant atom at r = 6.2 A (inside vdW 10 A, outside BO 5 A).
    pos_cho_ext = np.vstack(
        [pos_cho, np.array([[6.20, 0.30, -0.40]], dtype=np.float64)]
    )
    types_cho_ext = np.append(types_cho, 2)
    n_e_ext = len(_build_edges(pos_cho_ext, types_cho_ext, 10.0)[1])
    n_e_bo = len(_build_edges(pos_cho_ext, types_cho_ext, 5.0)[1])
    tr_rx_ext, sp_rx_ext = load_and_trace_reaxff(
        "cho",
        edge_dtype="float64",
        trace_n_atoms=len(pos_cho_ext),
        trace_n_edges=n_e_ext,
    )
    tr_bo, sp_bo = load_and_trace_reaxff_bo(
        "cho",
        edge_dtype="float64",
        trace_n_atoms=len(pos_cho_ext),
        trace_n_edges=n_e_bo,
    )
    tr_vdw, sp_vdw = load_and_trace_reaxff_vdw(
        "cho",
        edge_dtype="float64",
        trace_n_atoms=len(pos_cho_ext),
        trace_n_edges=n_e_ext,
    )
    e_mono, f_mono = _eval_traced(
        tr_rx_ext, pos_cho_ext, types_cho_ext, sp_rx_ext.rcut, need_src=True
    )
    e_bo, f_bo = _eval_traced(
        tr_bo, pos_cho_ext, types_cho_ext, sp_bo.rcut, need_src=True
    )
    e_vdw, f_vdw = _eval_traced(
        tr_vdw, pos_cho_ext, types_cho_ext, sp_vdw.rcut, need_src=False
    )
    de_split = abs((e_bo + e_vdw) - e_mono)
    df_split = float(np.max(np.abs((f_bo + f_vdw) - f_mono)))
    print(
        f"  [DUAL-CUTOFF PARITY] |dE|={de_split:.3e} eV | max|dF|={df_split:.3e} eV/A (rcut_bo={sp_bo.rcut}, rcut_vdw={sp_vdw.rcut})"
    )
    assert sp_bo.rcut == 5.0 and sp_vdw.rcut == 10.0
    assert de_split < 1e-10 and df_split < 1e-10
    _ = (e_rx, f_rx)

    print("\nALL 6 CLASSICAL & REACTIVE FORCE FIELD TESTS PASSED!")


def test_classical_and_reactive_force_fields() -> None:
    main()


if __name__ == "__main__":
    main()
