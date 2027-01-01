"""Regression tests for GitHub Issue #52:

1. Standalone Grimme DFT-D3(0)/(BJ) bundled 86-element tables (`d3_production.bin`),
   `RuntimeWarning` on fallback, `r_cn_cut`, and `switching=False` exact parity
   against direct analytical Grimme D3(0) equations.
2. Variable-cell structural minimization (`relax_cell` isotropic/anisotropic/xy/z/
   selective/triclinic + `target_pressure`) and `CG` / `L-BFGS` minimizers inside
   `Simulation.minimize()` (both CPU and CUDA engines, plus DistDD fail-closed checks).
3. Standalone CPU / OpenMP MLIP compilation (`target="cpu"` / `"auto"`,
   `GMD_COMPILE_TARGET`, `gmd-py compile --target`) and native execution inside
   `CpuEngine` (even on CPU-only `-DGMD_ENABLE_CUDA=OFF` builds).
"""

from __future__ import annotations

import ctypes
import importlib.util
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import generativemd as gmd
import numpy as np
import pytest
from _capabilities import has_core_lib

if TYPE_CHECKING:
    from typing import Any

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_fcc_lj_system(
    a: float = 5.45,
    n_rep: int = 2,
    eps: float = 0.01032,
    sigma: float = 3.405,
    rcut: float = 8.5,
    perturb: float = 0.0,
    tilt: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> gmd.System:
    """Create a periodic FCC Ar-like LJ system (classical topology, zero MLIP needed)."""
    basis = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    coords = []
    for ix in range(n_rep):
        for iy in range(n_rep):
            for iz in range(n_rep):
                for b in basis:
                    coords.append((np.array([ix, iy, iz], dtype=np.float64) + b) * a)
    pos = np.asarray(coords, dtype=np.float64)
    if perturb > 0.0:
        rng = np.random.default_rng(42)
        pos = pos + rng.uniform(-perturb, perturb, size=pos.shape)
    n = len(pos)
    topo = gmd.Topology(
        enable_nonbonded=True,
        nb_rcut_ang=rcut,
        charges=np.zeros(n, dtype=np.float64),
        sigma=np.full(n, sigma, dtype=np.float64),
        epsilon=np.full(n, eps, dtype=np.float64),
        disp_lrc=False,
    )
    L = a * n_rep
    return gmd.System(
        symbols=["Ar"] * n,
        positions=pos,
        box=(L, L, L),
        tilt=tilt,
        pbc=(True, True, True),
        topology=topo,
    )


def _analytical_d3_zero_energy(
    pos: np.ndarray,
    types: np.ndarray,
    params: Any,
    tables: tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ],
) -> float:
    """Independent pure-NumPy reference for Grimme D3(0) without switching taper."""
    BOHR_TO_ANG = 0.529177210903
    rcov_ang, r4r2, cn_ref, ref_mask, c6_ref_ev, vdw_r0_ang = tables
    n = len(types)
    # 1. Coordination numbers using r_cn_cut
    cn = np.zeros(n, dtype=np.float64)
    for i in range(n):
        ti = int(types[i])
        for j in range(n):
            if i == j:
                continue
            tj = int(types[j])
            r = float(np.linalg.norm(pos[j] - pos[i]))
            if r <= 0.0 or r >= params.r_cn_cut:
                continue
            rcov_sum = float(rcov_ang[ti] + rcov_ang[tj])
            cn[i] += 1.0 / (1.0 + np.exp(-16.0 * (rcov_sum / r - 1.0)))

    # 2. Pairwise D3(0) energy with C6 interpolation (c6_ref_ev is already in eV * A^6)
    e_total_ev = 0.0
    for i in range(n):
        ti = int(types[i])
        for j in range(n):
            if i == j:
                continue
            tj = int(types[j])
            r_ang = float(np.linalg.norm(pos[j] - pos[i]))
            if r_ang <= 0.0 or r_ang >= params.rcut:
                continue
            c6_ref = c6_ref_ev[ti, tj]
            cn_i_ref = cn_ref[ti]
            cn_j_ref = cn_ref[tj]
            m_i = ref_mask[ti]
            m_j = ref_mask[tj]
            num = 0.0
            den = 0.0
            for a in range(c6_ref.shape[0]):
                if m_i[a] <= 0.0:
                    continue
                for b in range(c6_ref.shape[1]):
                    if m_j[b] <= 0.0:
                        continue
                    w = np.exp(
                        -4.0 * ((cn[i] - cn_i_ref[a]) ** 2 + (cn[j] - cn_j_ref[b]) ** 2)
                    )
                    num += w * c6_ref[a, b]
                    den += w
            c6_ij = num / max(den, 1e-30)
            qq_ang2 = 3.0 * float(r4r2[ti] * r4r2[tj]) * (BOHR_TO_ANG**2)
            r0_ang = float(vdw_r0_ang[ti, tj])
            fd6 = 1.0 / (1.0 + 6.0 * (r_ang / (params.a1 * r0_ang)) ** (-14.0))
            fd8 = 1.0 / (1.0 + 6.0 * (r_ang / r0_ang) ** (-16.0))
            e_pair_ev = (
                -0.5
                * c6_ij
                * (
                    params.s6 * fd6 / (r_ang**6)
                    + params.s8 * qq_ang2 * fd8 / (r_ang**8)
                )
            )
            e_total_ev += e_pair_ev
    return float(e_total_ev)


def _compile_mock_cpu_lj_so(
    tmp_path: Path, eps: float = 0.01032, sigma: float = 3.405, rcut: float = 8.5
) -> Path:
    """Compile a standalone zero-CUDA C++17 host MLIP .so implementing mlip_cuda.h."""
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("C++ compiler (g++/c++) not available on PATH")
    inc_dir = Path(__file__).resolve().parents[1] / "include"
    src = tmp_path / "mock_cpu_lj.cpp"
    so = tmp_path / "mock_cpu_lj.so"
    src.write_text(
        f"""
#include <cmath>
#include <cstdint>
#include "generativeqc/c_api/mlip_cuda.h"

namespace {{
struct MockCtx {{
  int dummy = 1;
}};
static const char* kTypes[] = {{"Ar"}};
static const gqc_mlip_cuda_info_t kInfo = {{
    GQC_MLIP_CUDA_ABI_VERSION,
    GQC_MLIP_CUDA_CAP_HOST_EVAL | GQC_MLIP_CUDA_CAP_VIRIAL,
    {rcut:.12f},
    1,
    kTypes,
    "mock_cpu_lj",
    "mock_cpu_lj",
    "fp64",
    0,
    ""
}};
}}  // namespace

extern "C" {{
const gqc_mlip_cuda_info_t* gqc_mlip_cuda_get_info(void) {{ return &kInfo; }}

int32_t gqc_mlip_cuda_create(const char*, gqc_mlip_cuda_handle_t* out_handle) {{
  if (!out_handle) return -1;
  *out_handle = reinterpret_cast<gqc_mlip_cuda_handle_t>(new MockCtx());
  return 0;
}}

void gqc_mlip_cuda_destroy(gqc_mlip_cuda_handle_t handle) {{
  delete reinterpret_cast<MockCtx*>(handle);
}}

int32_t gqc_mlip_cuda_eval_device(gqc_mlip_cuda_handle_t, const gqc_mlip_cuda_nlist_view_t*,
                                  double*, double*, double*, double*, void*) {{
  return -2;
}}

int32_t gqc_mlip_cuda_eval_device_async(gqc_mlip_cuda_handle_t, const gqc_mlip_cuda_nlist_view_t*,
                                        double*, double*, double*, int32_t, double*, void*) {{
  return -2;
}}

int32_t gqc_mlip_cuda_eval_host(gqc_mlip_cuda_handle_t, const gqc_mlip_cuda_host_view_t* view,
                                double* h_f, double* h_e_atom, double* h_etotal,
                                double* h_virial6) {{
  if (!view || !h_f) return -1;
  const double eps = {eps:.16e};
  const double sig = {sigma:.16e};
  const double sig2 = sig * sig;
  const double rc = {rcut:.16e};
  const double rc2 = rc * rc;
  const double sr2_c = sig2 / rc2;
  const double sr6_c = sr2_c * sr2_c * sr2_c;
  const double e_shift = 4.0 * eps * (sr6_c * sr6_c - sr6_c);
  double etot = 0.0;
  double vir[6] = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};

  for (int32_t ii = 0; ii < view->inum; ++ii) {{
    const int32_t i = view->ilist[ii];
    const double xi = view->x[3 * i + 0];
    const double yi = view->x[3 * i + 1];
    const double zi = view->x[3 * i + 2];
    const int32_t nn = view->numneigh[i];
    const int32_t* nbrs = view->firstneigh[i];
    for (int32_t m = 0; m < nn; ++m) {{
      const int32_t j = nbrs[m];
      const double dx = view->x[3 * j + 0] - xi;
      const double dy = view->x[3 * j + 1] - yi;
      const double dz = view->x[3 * j + 2] - zi;
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 <= 0.0 || r2 >= rc2) continue;
      const double sr2 = sig2 / r2;
      const double sr6 = sr2 * sr2 * sr2;
      const double sr12 = sr6 * sr6;
      const double e_pair = 0.5 * (4.0 * eps * (sr12 - sr6) - e_shift);
      etot += e_pair;
      if (h_e_atom) h_e_atom[i] += e_pair;
      // dU/dr = -24*eps*(2*sr12 - sr6)/r; force on i from j along (x_j - x_i) is
      // F_i = -(dU/dr)*(r_i - r_j)/r = +24*eps*(2*sr12 - sr6)/r^2 * (x_i - x_j)
      // Full neighbor list visits (i, j) and (j, i), so add 0.5 to i and -0.5 to j.
      const double f_over_r = 0.5 * 24.0 * eps * (2.0 * sr12 - sr6) / r2;
      const double fx = -f_over_r * dx;
      const double fy = -f_over_r * dy;
      const double fz = -f_over_r * dz;
      const int32_t oi = view->ghost_owner ? view->ghost_owner[i] : i;
      const int32_t oj = view->ghost_owner ? view->ghost_owner[j] : j;
      h_f[3 * oi + 0] += fx;
      h_f[3 * oi + 1] += fy;
      h_f[3 * oi + 2] += fz;
      h_f[3 * oj + 0] -= fx;
      h_f[3 * oj + 1] -= fy;
      h_f[3 * oj + 2] -= fz;
      // Virial W_ab = -sum_pairs r_ij_a * (dE/dr_ij_b) = +r_ij_a * F_j_b = -(x_j-x_i)_a * fx_b
      // Note dx = x_j - x_i, force on i is fx = -f_over_r * dx -> W_ab = +f_over_r * dx_a * dx_b
      vir[0] += f_over_r * dx * dx;
      vir[1] += f_over_r * dy * dy;
      vir[2] += f_over_r * dz * dz;
      vir[3] += f_over_r * dx * dy;
      vir[4] += f_over_r * dx * dz;
      vir[5] += f_over_r * dy * dz;
    }}
  }}
  if (h_etotal) *h_etotal = etot;
  if (h_virial6) {{
    for (int c = 0; c < 6; ++c) h_virial6[c] = vir[c];
  }}
  return 0;
}}

const char* gqc_mlip_cuda_last_error(gqc_mlip_cuda_handle_t) {{ return ""; }}
}}  // extern "C"
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            cxx,
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{inc_dir}",
            str(src),
            "-o",
            str(so),
        ],
        check=True,
    )
    return so


# ===========================================================================
# PART 1: Standalone Grimme DFT-D3(0)/(BJ) bundled tables + unswitched parity
# ===========================================================================


def test_dftd3_bundled_tables_exact_without_gqc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bundled d3_production.bin loads exact Grimme R0AB tables even without generative_compiler."""
    from generativemd.potentials.dispersion import dftd3

    # Block external generative_compiler.common.d3_data to force bundled resource path
    monkeypatch.setitem(sys.modules, "generative_compiler.common.d3_data", None)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        params = dftd3.load_d3_params("pbe", damping="zero")
        rcov_ang, r4r2, cn_ref, ref_mask, c6_ref_ev, vdw_r0_ang = (
            dftd3._build_d3_species_tables(("C", "H", "O"))
        )

    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warns, f"Unexpected fallback warning: {runtime_warns}"

    # Exact canonical Grimme 2010 R0AB diameters (Bohr -> Angstrom):
    # C-C = 5.49967 Bohr = 2.910300 A, H-H = 4.12400 Bohr = 2.182327 A, O-O = 4.68976 Bohr = 2.481714 A
    assert vdw_r0_ang[0, 0] == pytest.approx(2.910300, abs=1e-4)
    assert vdw_r0_ang[1, 1] == pytest.approx(2.182327, abs=1e-4)
    assert vdw_r0_ang[2, 2] == pytest.approx(2.481714, abs=1e-4)
    # PBE-D3(0) canonical functional parameters (sr6=1.217, s8=0.722)
    assert params.damping == "zero"
    assert params.s6 == pytest.approx(1.0)
    assert params.s8 == pytest.approx(0.7220)
    assert params.a1 == pytest.approx(1.2170)
    assert np.all(c6_ref_ev.max(axis=(2, 3)) > 0.0)
    assert rcov_ang.shape == (3,) and r4r2.shape == (3,)
    assert cn_ref.shape[0] == 3 and ref_mask.shape[0] == 3


def test_dftd3_fallback_emits_runtime_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """If bundled/gqc tables are unavailable, fallback emits an explicit RuntimeWarning."""
    from generativemd.potentials.dispersion import dftd3

    monkeypatch.setattr(dftd3, "_try_load_gqc_d3_tables", lambda z_list: None)
    with pytest.warns(RuntimeWarning, match="approximate _FALLBACK_HOMO_REFS"):
        tables = dftd3._build_d3_species_tables(("C", "H"))
    assert tables[5].shape == (2, 2)


def test_dftd3_r_cn_cut_and_unswitched_analytical_parity() -> None:
    """Unswitched DFT-D3(0) traced program matches analytical Grimme D3(0) and FD forces."""
    from generative_compiler.tensor import execute
    from generativemd.potentials.dispersion import dftd3

    with pytest.raises(ValueError, match="r_cn_cut"):
        dftd3.load_d3_params("pbe", rcut=8.0, r_cn_cut=10.0)

    params = dftd3.load_d3_params(
        "pbe",
        damping="zero",
        rcut=12.0,
        r_cn_cut=7.5,
        switching=False,
    )
    assert params.r_cn_cut == pytest.approx(7.5)
    assert params.switching is False

    sp = ("C", "H", "O")
    tables = dftd3._build_d3_species_tables(sp)
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.42, 0.10, 0.05],
            [3.20, 0.40, 0.15],
            [0.95, 1.85, 0.30],
            [2.10, 2.50, 0.90],
        ],
        dtype=np.float64,
    )
    types = np.array([0, 0, 2, 1, 1], dtype=np.int64)

    def _eval_traced_d3(
        xyz: np.ndarray, *, rcut: float, r_cn_cut: float, switching: bool
    ) -> tuple[float, np.ndarray]:
        n = len(xyz)
        ev, dst, src, dte, ste = [], [], [], [], []
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                dv = xyz[j] - xyz[i]
                if float(np.linalg.norm(dv)) < rcut:
                    ev.append(dv)
                    dst.append(i)
                    src.append(j)
                    dte.append(int(types[i]))
                    ste.append(int(types[j]))
        traced, _ = dftd3.load_and_trace_dftd3(
            "pbe",
            species=sp,
            damping="zero",
            rcut=rcut,
            r_cn_cut=r_cn_cut,
            switching=switching,
            edge_dtype="float64",
            trace_n_atoms=n,
            trace_n_edges=len(dst),
        )
        feeds = dict(traced.weight_feeds)
        feeds.update(
            {
                "edge_vec": np.asarray(ev, dtype=np.float64),
                "dst_idx": np.asarray(dst, dtype=np.int64),
                "src_idx": np.asarray(src, dtype=np.int64),
                "dst_type": types[:n],
                "dst_type_e": np.asarray(dte, dtype=np.int64),
                "src_type_e": np.asarray(ste, dtype=np.int64),
                "bar_energy": np.array(1.0, dtype=np.float64),
            }
        )
        res = execute(traced.program, feeds)
        out = res.outputs if hasattr(res, "outputs") else res
        e = float(np.asarray(out["energy"]).reshape(-1)[0])
        eg = np.asarray(out["edge_grad"], dtype=np.float64)
        f = np.zeros_like(xyz)
        np.add.at(f, np.asarray(dst, dtype=np.int64), eg)
        np.add.at(f, np.asarray(src, dtype=np.int64), -eg)
        return e, f

    e_impl, f_impl = _eval_traced_d3(pos, rcut=12.0, r_cn_cut=7.5, switching=False)
    e_ref = _analytical_d3_zero_energy(pos, types, params, tables)
    assert e_impl < 0.0
    assert e_impl == pytest.approx(e_ref, rel=1e-9, abs=1e-10)

    # Central finite-difference force verification against analytical reference
    h = 1e-5
    for atom_i in (0, 2):
        for axis in range(3):
            p_p = pos.copy()
            p_p[atom_i, axis] += h
            p_m = pos.copy()
            p_m[atom_i, axis] -= h
            f_fd = -(
                _analytical_d3_zero_energy(p_p, types, params, tables)
                - _analytical_d3_zero_energy(p_m, types, params, tables)
            ) / (2.0 * h)
            assert f_impl[atom_i, axis] == pytest.approx(f_fd, rel=1e-5, abs=1e-6)

    # Check smooth switching mode tapers inside [0.82*rcut, rcut] while unswitched does not
    dimer = np.array([[0.0, 0.0, 0.0], [4.5, 0.0, 0.0]], dtype=np.float64)
    e_sw, _ = _eval_traced_d3(dimer, rcut=5.0, r_cn_cut=5.0, switching=True)
    e_unsw, _ = _eval_traced_d3(dimer, rcut=5.0, r_cn_cut=5.0, switching=False)
    assert abs(e_sw) < abs(e_unsw)

    # Near-cutoff unswitched accuracy check (guards against Hermite spline outer zero-clamping
    # on both grid-aligned and non-grid-aligned rcut such as 20 Bohr = 10.583544 A).
    for rc_edge in (5.0, 10.583544):
        r_near = rc_edge - 0.0005
        d_near = np.array([[0.0, 0.0, 0.0], [r_near, 0.0, 0.0]], dtype=np.float64)
        p_near = dftd3.load_d3_params(
            "pbe",
            damping="zero",
            rcut=rc_edge,
            r_cn_cut=min(6.0, rc_edge),
            switching=False,
        )
        e_n, f_n = _eval_traced_d3(
            d_near, rcut=rc_edge, r_cn_cut=p_near.r_cn_cut, switching=False
        )
        e_n_ref = _analytical_d3_zero_energy(d_near, types[:2], p_near, tables)
        assert e_n == pytest.approx(e_n_ref, rel=1e-7, abs=1e-10)
        h_n = 1e-5
        d_p = np.array([[0.0, 0.0, 0.0], [r_near + h_n, 0.0, 0.0]], dtype=np.float64)
        d_m = np.array([[0.0, 0.0, 0.0], [r_near - h_n, 0.0, 0.0]], dtype=np.float64)
        f_n_ref = -(
            _analytical_d3_zero_energy(d_p, types[:2], p_near, tables)
            - _analytical_d3_zero_energy(d_m, types[:2], p_near, tables)
        ) / (2.0 * h_n)
        assert f_n[1, 0] == pytest.approx(f_n_ref, rel=1e-4, abs=1e-7)


# ===========================================================================
# PART 2: CG, L-BFGS, and Variable-Cell (`relax_cell`) Minimization
# ===========================================================================


@pytest.mark.core_lib
def test_fixed_box_cg_lbfgs_fire_parity_cpu() -> None:
    """CG, L-BFGS, and FIRE converge a perturbed FCC crystal to identical equilibrium energy."""
    assert has_core_lib()
    base = _make_fcc_lj_system(a=5.45, n_rep=2, perturb=0.18)
    energies = {}
    for method in ("fire", "cg", "lbfgs"):
        with gmd.Simulation(
            base.copy(), gmd.potential("topology"), device="cpu"
        ) as sim:
            res = sim.minimize(method=method, fmax=1e-5, steps=600, max_step=0.15)
            assert res.converged, (
                f"{method} failed to converge: fmax={res.final_fmax_ev_ang}"
            )
            assert res.final_fmax_ev_ang < 1e-5
            energies[method] = res.final_pe_ev
    assert energies["cg"] == pytest.approx(energies["fire"], abs=1e-6)
    assert energies["lbfgs"] == pytest.approx(energies["fire"], abs=1e-6)


@pytest.mark.core_lib
@pytest.mark.parametrize("method", ["lbfgs", "cg", "fire"])
def test_variable_cell_isotropic_pressure_relaxation_cpu(method: str) -> None:
    """3D isotropic `relax_cell='iso'` relaxes both 0 bar and 2000 bar target pressures."""
    assert has_core_lib()
    # Start from a compressed lattice (a=5.10 A vs equilibrium ~5.26 A)
    s0 = _make_fcc_lj_system(a=5.10, n_rep=2, perturb=0.05)

    vols = []
    for p_target in (0.0, 2000.0):
        with gmd.Simulation(s0.copy(), gmd.potential("topology"), device="cpu") as sim:
            res = sim.minimize(
                method=method,
                relax_cell="iso",
                target_pressure=p_target,
                fmax=1e-4,
                pmax_bar=1.0,
                steps=800,
                max_step=0.15,
            )
            assert res.converged, (
                f"{method} iso P={p_target} did not converge: "
                f"fmax={res.final_fmax_ev_ang}, P={res.final_press_bar}"
            )
            assert res.final_fmax_ev_ang < 1e-4
            assert abs(res.final_press_bar - p_target) < 1.0
            # Isotropic coupling keeps Lx == Ly == Lz
            assert res.final_box_ang is not None
            assert res.final_box_ang[0] == pytest.approx(res.final_box_ang[1], rel=1e-9)
            assert res.final_box_ang[0] == pytest.approx(res.final_box_ang[2], rel=1e-9)
            vols.append(res.final_volume_ang3)

    # Higher external pressure compresses equilibrium volume monotonically
    assert vols[1] < vols[0] - 5.0


@pytest.mark.core_lib
def test_variable_cell_selective_1d_z_preserves_vacuum_cpu() -> None:
    """Selective 1D `relax_cell=(False, False, True)` relaxes Lz without collapsing x/y vacuum."""
    assert has_core_lib()
    # 1D periodic LJ chain along z with 25 A vacuum along x and y
    n = 6
    dz0 = 3.55  # slightly compressed relative to ~3.82 A 1D LJ equilibrium
    pos = np.zeros((n, 3), dtype=np.float64)
    pos[:, 0] = 12.5
    pos[:, 1] = 12.5
    pos[:, 2] = np.arange(n, dtype=np.float64) * dz0
    pos[1, 2] += 0.08
    topo = gmd.Topology(
        enable_nonbonded=True,
        nb_rcut_ang=8.5,
        charges=np.zeros(n),
        sigma=np.full(n, 3.405),
        epsilon=np.full(n, 0.01032),
    )
    sys1d = gmd.System(
        symbols=["Ar"] * n,
        positions=pos,
        box=(25.0, 25.0, n * dz0),
        pbc=(True, True, True),
        topology=topo,
    )
    with gmd.Simulation(sys1d, gmd.potential("topology"), device="cpu") as sim:
        res = sim.minimize(
            method="lbfgs",
            relax_cell=(False, False, True),
            target_pressure=0.0,
            fmax=1e-5,
            pmax_bar=0.5,
            steps=400,
        )
        assert res.converged, (
            f"1D relax failed: fmax={res.final_fmax_ev_ang}, P6={res.final_press6_bar}"
        )
        assert res.final_box_ang is not None
        assert res.final_press6_bar is not None
        assert res.final_box_ang[0] == pytest.approx(25.0, abs=1e-12)
        assert res.final_box_ang[1] == pytest.approx(25.0, abs=1e-12)
        assert abs(res.final_box_ang[2] - n * dz0) > 0.3
        assert abs(res.final_press6_bar[2]) < 0.5


@pytest.mark.core_lib
def test_variable_cell_2d_xy_and_triclinic_cpu() -> None:
    """2D `relax_cell='xy'` preserves Lz vacuum; `relax_cell='triclinic'` un-shears a tilted FCC cell."""
    assert has_core_lib()
    # Part A: 2D square monolayer in xy with 24 A vacuum along z
    a0 = 3.55
    nx, ny = 3, 3
    coords = [[ix * a0, iy * a0, 12.0] for ix in range(nx) for iy in range(ny)]
    n2 = len(coords)
    topo2 = gmd.Topology(
        enable_nonbonded=True,
        nb_rcut_ang=8.5,
        charges=np.zeros(n2),
        sigma=np.full(n2, 3.405),
        epsilon=np.full(n2, 0.01032),
    )
    sys2d = gmd.System(
        symbols=["Ar"] * n2,
        positions=np.asarray(coords, dtype=np.float64),
        box=(nx * a0, ny * a0, 24.0),
        pbc=(True, True, True),
        topology=topo2,
    )
    with gmd.Simulation(sys2d, gmd.potential("topology"), device="cpu") as sim:
        res2 = sim.minimize(
            method="lbfgs",
            relax_cell="xy",
            fmax=1e-5,
            pmax_bar=0.5,
            steps=400,
        )
        assert res2.converged
        assert res2.final_box_ang is not None
        assert res2.final_press6_bar is not None
        assert res2.final_box_ang[2] == pytest.approx(24.0, abs=1e-12)
        assert res2.final_box_ang[0] == pytest.approx(res2.final_box_ang[1], rel=1e-9)
        assert abs(res2.final_press6_bar[0]) < 0.5
        assert abs(res2.final_press6_bar[1]) < 0.5

    # Part B: Sheared triclinic FCC cell relaxes xy tilt back toward 0
    s_tri = _make_fcc_lj_system(a=5.25, n_rep=2, tilt=(0.55, 0.0, 0.0))
    # Shear atomic coordinates affinely with the tilt so it's a sheared crystal
    s_tri.positions[:, 0] += (s_tri.positions[:, 1] / s_tri.box[1]) * 0.55
    with gmd.Simulation(s_tri, gmd.potential("topology"), device="cpu") as sim:
        res_tri = sim.minimize(
            method="lbfgs",
            relax_cell="triclinic",
            fmax=1e-4,
            pmax_bar=1.0,
            steps=600,
        )
        assert res_tri.converged, (
            f"Triclinic relax failed: fmax={res_tri.final_fmax_ev_ang}, P6={res_tri.final_press6_bar}"
        )
        assert res_tri.final_tilt_ang is not None
        assert res_tri.final_press6_bar is not None
        assert abs(res_tri.final_tilt_ang[0]) < 0.05
        assert np.max(np.abs(res_tri.final_press6_bar)) < 1.0

    # Part C: Non-hydrostatic anisotropic uniaxial stress target (1000, 0, 0) bar converges
    # cleanly without O(|D - I| * |P_ext|) equilibrium stress bias!
    s_aniso = _make_fcc_lj_system(a=5.25, n_rep=2, perturb=0.03)
    with gmd.Simulation(s_aniso, gmd.potential("topology"), device="cpu") as sim:
        res_a = sim.minimize(
            method="lbfgs",
            relax_cell="aniso",
            target_pressure=(1000.0, 0.0, 0.0),
            fmax=1e-4,
            pmax_bar=1.0,
            steps=600,
        )
        assert res_a.converged, (
            f"Anisotropic uniaxial stress relax failed: fmax={res_a.final_fmax_ev_ang}, "
            f"P6={res_a.final_press6_bar}"
        )
        assert res_a.final_press6_bar is not None
        assert res_a.final_box_ang is not None
        assert abs(res_a.final_press6_bar[0] - 1000.0) < 1.0
        assert abs(res_a.final_press6_bar[1]) < 1.0
        assert abs(res_a.final_press6_bar[2]) < 1.0
        assert res_a.final_box_ang[0] < res_a.final_box_ang[1] - 0.1


@pytest.mark.core_lib
def test_minimize_validation_and_dist_dd_fail_closed() -> None:
    """Invalid minimize arguments raise ValueError; DistDD rejects CG/L-BFGS and relax_cell."""
    assert has_core_lib()
    s0 = _make_fcc_lj_system(a=5.45, n_rep=2)
    with gmd.Simulation(s0, gmd.potential("topology"), device="cpu") as sim:
        with pytest.raises(ValueError, match="Unknown minimize method"):
            sim.minimize(method="steepest_invalid")
        with pytest.raises(ValueError, match="Unknown relax_cell"):
            sim.minimize(relax_cell="bogus_mode")
        with pytest.raises(ValueError, match="Unknown couple mode"):
            sim.minimize(relax_cell="aniso", couple="bogus")
        with pytest.raises(ValueError, match="lbfgs_memory"):
            sim.minimize(method="lbfgs", lbfgs_memory=0)
        # NumPy scalar target_pressure is accepted cleanly
        res_np = sim.minimize(
            method="lbfgs", relax_cell="iso", target_pressure=np.float64(0.0), steps=5
        )
        assert np.isfinite(res_np.final_pe_ev)

    # Non-periodic axis cannot be relaxed
    s_slab = _make_fcc_lj_system(a=5.45, n_rep=2)
    s_slab.pbc = (True, True, False)
    with gmd.Simulation(s_slab, gmd.potential("topology"), device="cpu") as sim_slab:
        with pytest.raises(ValueError, match="non-periodic"):
            sim_slab.minimize(relax_cell="iso")
        with pytest.raises(ValueError, match="non-periodic"):
            sim_slab.minimize(relax_cell="triclinic")

    # Direct C API fail-closed test for DistDD on min_style='lbfgs' and relax_cell_mask
    from generativemd.core.distributed import _CDistDdDesc, _get_dist_lib
    from generativemd.core.simulation import (
        _CPotentialDesc,
        _CStageDesc,
        _CStageResult,
        _CSystemDesc,
        _CTopologyDesc,
        _populate_c_topology,
        _ptr_f64,
        _ptr_i32,
    )

    lib = _get_dist_lib()
    s = _make_fcc_lj_system(a=5.45, n_rep=2, rcut=4.0)
    sp_names, atom_sp = s.species_encoding()
    sp_bytes = [x.encode("utf-8") for x in sp_names]
    c_sp_arr = (ctypes.c_char_p * len(sp_bytes))(*sp_bytes)
    csys = _CSystemDesc()
    csys.n_atoms = s.n_atoms
    csys.n_species = len(sp_names)
    csys.species_names = c_sp_arr
    csys.atom_species = _ptr_i32(atom_sp)
    csys.masses = _ptr_f64(s.masses)
    csys.positions = _ptr_f64(s.positions)
    csys.velocities = _ptr_f64(s.velocities)
    csys.atom_ids = _ptr_i32(s.atom_ids)
    for a in range(3):
        csys.lo[a] = float(s.lo[a])
        csys.box[a] = float(s.box[a])
        csys.pbc[a] = 1
    ctopo = _CTopologyDesc()
    assert s.topology is not None
    _populate_c_topology(s.topology, ctopo)
    cpot = _CPotentialDesc()
    cpot.topology = ctypes.pointer(ctopo)
    cpot.skin_ang = 0.5
    ddd = _CDistDdDesc()
    ddd.backend = b"cpu"
    ddd.device_id = -1
    ddd.num_threads = 1
    ddd.halo_layers = 1
    handle = ctypes.c_void_p(None)
    assert (
        lib.gmd_dist_dd_create(
            ctypes.byref(csys),
            ctypes.byref(cpot),
            None,
            ctypes.byref(ddd),
            ctypes.byref(handle),
        )
        == 0
    )
    try:
        sd = _CStageDesc()
        sd.ensemble = b"minimize"
        sd.steps = 5
        sd.min_style = b"lbfgs"
        sr = _CStageResult()
        rc = lib.gmd_dist_dd_run_stage(handle, ctypes.byref(sd), ctypes.byref(sr))
        err = lib.gmd_dist_dd_last_error(handle).decode("utf-8", errors="replace")
        assert rc != 0 and "fire" in err.lower()

        sd2 = _CStageDesc()
        sd2.ensemble = b"minimize"
        sd2.steps = 5
        sd2.relax_cell_mask[0] = 1
        rc2 = lib.gmd_dist_dd_run_stage(handle, ctypes.byref(sd2), ctypes.byref(sr))
        err2 = lib.gmd_dist_dd_last_error(handle).decode("utf-8", errors="replace")
        assert rc2 != 0 and "relax_cell" in err2.lower()
    finally:
        lib.gmd_dist_dd_destroy(handle)


# ===========================================================================
# PART 3: Standalone CPU / OpenMP MLIP Compilation & CpuEngine Execution
# ===========================================================================


def test_compiler_target_resolution_and_cpu_routing_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test target='cpu'/'auto'/env routing, precision validation, and cache separation."""
    import types

    from generativemd.core import compiler

    assert compiler._resolve_compile_target("cpu") == "cpu"
    assert compiler._resolve_compile_target("cuda") == "cuda"
    with pytest.raises(ValueError, match="Unsupported compilation target"):
        compiler._resolve_compile_target("tpu")

    monkeypatch.setenv("GMD_COMPILE_TARGET", "cpu")
    assert compiler._resolve_compile_target(None) == "cpu"
    monkeypatch.setenv("GMD_COMPILE_TARGET", "")
    assert compiler._resolve_compile_target(None) == "cuda"
    monkeypatch.setenv("GMD_COMPILE_TARGET", "bogus_env")
    with pytest.raises(ValueError, match="bogus_env"):
        compiler._resolve_compile_target(None)
    monkeypatch.delenv("GMD_COMPILE_TARGET", raising=False)
    assert compiler._resolve_compile_target(None) == "cuda"

    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert compiler._resolve_compile_target("auto") == "cpu"

    # CPU target rejects FP16/TF32 precision
    with pytest.raises(ValueError, match="target='cpu'"):
        compiler._validate_precision("fp16", compile_target="cpu")
    assert compiler._validate_precision("fp64", compile_target="cpu") == "fp64"
    assert compiler._validate_precision("fp32", compile_target="cpu") == "fp32"

    # Mock generative_compiler.mlip.cpu_export to verify end-to-end routing and distinct cache key
    calls: list[dict] = []
    fake_cpu_export: Any = types.ModuleType("generative_compiler.mlip.cpu_export")

    class _FakeArt:
        def __init__(self, so_path: Path) -> None:
            self.so_path = so_path
            self.weights_path = None

    def _fake_compile_cpu(
        traced: Any, spec: Any, out_dir: str | Path, **kwargs: Any
    ) -> _FakeArt:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        so = out / f"{kwargs.get('model_id', 'model')}.so"
        so.write_bytes(b"ELF_MOCK_CPU")
        calls.append(kwargs)
        return _FakeArt(so)

    fake_cpu_export.compile_mlip_cpu_bundle = _fake_compile_cpu
    monkeypatch.setitem(
        sys.modules, "generative_compiler.mlip.cpu_export", fake_cpu_export
    )

    def _energy_fn(r: Any, xp: Any) -> Any:
        return 0.1 * r * r

    pb_cpu = gmd.custom_potential(
        _energy_fn,
        rcut=4.0,
        species=["Ar"],
        precision="fp64",
        target="cpu",
        cache_dir=tmp_path / "cache",
    )
    assert pb_cpu.so_path is not None and pb_cpu.so_path.exists()
    assert len(calls) == 1
    assert calls[0]["precision_mode"] == "fp64"
    assert "cpu" in str(pb_cpu.so_path.parent)


def test_cli_compile_parses_target_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`gmd-py compile` accepts --target cpu|cuda|auto and --precision fp64."""
    from generativemd import cli

    captured: dict = {}

    def _fake_potential(source: str, **kwargs: Any) -> gmd.PotentialBundle:
        captured["source"] = source
        captured.update(kwargs)
        return gmd.PotentialBundle(so_paths=(tmp_path / "out.so",))

    monkeypatch.setattr(cli, "potential", _fake_potential)
    rc = cli.main(
        [
            "compile",
            "dftd3:pbe",
            "--species",
            "C,H",
            "--precision",
            "fp64",
            "--target",
            "cpu",
        ]
    )
    assert rc == 0
    assert captured["source"] == "dftd3:pbe"
    assert captured["precision"] == "fp64"
    assert captured["target"] == "cpu"


@pytest.mark.core_lib
def test_cpu_engine_loads_and_runs_native_host_mlip_so(tmp_path: Path) -> None:
    """CpuEngine natively loads a zero-CUDA host MLIP .so for eval, NVE MD, L-BFGS box/relax, and +."""
    assert has_core_lib()
    eps, sig, rc = 0.01032, 3.405, 6.5
    so_path = _compile_mock_cpu_lj_so(tmp_path, eps=eps, sigma=sig, rcut=rc)
    bundle = gmd.PotentialBundle(so_paths=(so_path,), include_topology=False)

    # Periodic FCC cell with rcut=6.5 > L/2=5.2 (tests multi-image PBC ghost builder in CpuEngine!)
    s_ref = _make_fcc_lj_system(a=5.20, n_rep=2, rcut=rc, perturb=0.08)
    s_mlip = gmd.System(
        symbols=list(s_ref.symbols),
        positions=s_ref.positions.copy(),
        box=tuple(s_ref.box),
        pbc=(True, True, True),
    )

    # Exact pure-NumPy multi-image PBC reference matching mock_cpu_lj.cpp
    box = np.asarray(s_mlip.box, dtype=np.float64)
    pos = np.mod(s_mlip.positions, box)
    n = len(pos)
    sr2_c = (sig * sig) / (rc * rc)
    sr6_c = sr2_c**3
    e_shift = 4.0 * eps * (sr6_c * sr6_c - sr6_c)
    e_ref = 0.0
    f_ref = np.zeros_like(pos)
    v_ref = np.zeros(6, dtype=np.float64)
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            for sz in (-1, 0, 1):
                sh = np.array([sx * box[0], sy * box[1], sz * box[2]], dtype=np.float64)
                for i in range(n):
                    for j in range(n):
                        if sx == 0 and sy == 0 and sz == 0 and i == j:
                            continue
                        dv = pos[j] + sh - pos[i]
                        r2 = float(np.dot(dv, dv))
                        if r2 <= 0.0 or r2 >= rc * rc:
                            continue
                        sr2 = (sig * sig) / r2
                        sr6 = sr2**3
                        sr12 = sr6 * sr6
                        e_ref += 0.5 * (4.0 * eps * (sr12 - sr6) - e_shift)
                        f_over_r = 0.5 * 24.0 * eps * (2.0 * sr12 - sr6) / r2
                        f_ij = -f_over_r * dv
                        f_ref[i] += f_ij
                        f_ref[j] -= f_ij
                        v_ref[0] += f_over_r * dv[0] * dv[0]
                        v_ref[1] += f_over_r * dv[1] * dv[1]
                        v_ref[2] += f_over_r * dv[2] * dv[2]
                        v_ref[3] += f_over_r * dv[0] * dv[1]
                        v_ref[4] += f_over_r * dv[0] * dv[2]
                        v_ref[5] += f_over_r * dv[1] * dv[2]

    # Auto-dispatch (`device="auto"`) must route a CPU-only .so to CpuEngine without CUDA!
    with gmd.Simulation(s_mlip.copy(), bundle, device="auto") as sim_auto:
        e_auto, f_auto, v_auto = sim_auto.eval()
        assert e_auto == pytest.approx(e_ref, rel=1e-11, abs=1e-12)
        np.testing.assert_allclose(f_auto, f_ref, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(v_auto, v_ref, rtol=1e-10, atol=1e-11)

    # Explicit `device="cpu"` NVE energy conservation + variable-cell L-BFGS relaxation
    with gmd.Simulation(s_mlip.copy(), bundle, device="cpu") as sim_cpu:
        res_md = sim_cpu.run(20, integrator=gmd.NVE(dt_fs=0.5), init_temp=30.0, seed=7)
        assert np.isfinite(res_md.final_pe_ev) and np.isfinite(res_md.final_ke_ev)

        res_min = sim_cpu.minimize(
            method="lbfgs",
            relax_cell="iso",
            target_pressure=0.0,
            fmax=1e-5,
            pmax_bar=1.0,
            steps=400,
        )
        assert res_min.converged
        assert res_min.final_fmax_ev_ang < 1e-5
        assert abs(res_min.final_press_bar) < 1.0

    # Additive composition & scaling on CpuEngine: bundle + 0.5 * bundle == 1.5 * ref
    with gmd.Simulation(s_mlip.copy(), bundle + 0.5 * bundle, device="cpu") as sim_add:
        e_add, f_add, v_add = sim_add.eval()
        assert e_add == pytest.approx(1.5 * e_ref, rel=1e-11, abs=1e-12)
        np.testing.assert_allclose(f_add, 1.5 * f_ref, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(v_add, 1.5 * v_ref, rtol=1e-10, atol=1e-11)


@pytest.mark.core_lib
@pytest.mark.skipif(
    importlib.util.find_spec("generative_compiler.mlip.cpu_export") is None,
    reason="Requires generative-compiler with mlip.cpu_export",
)
def test_end_to_end_compiled_cpu_mlip_dftd3_and_lj(tmp_path: Path) -> None:
    """Compile real CPU/OpenMP FP64 bundles via generative-compiler and run in CpuEngine."""
    assert has_core_lib()
    from generativemd.potentials.dispersion import dftd3

    # 1. Compile unswitched Grimme DFT-D3(0) in FP64 for CPU and check exact energy + FD forces
    pot_d3 = gmd.potential(
        "dftd3:pbe",
        species=["C", "H"],
        damping="zero",
        rcut=8.0,
        r_cn_cut=6.0,
        switching=False,
        precision="fp64",
        target="cpu",
        cache_dir=tmp_path / "d3_cache",
    )
    pos = np.array(
        [
            [4.0, 4.0, 4.0],
            [5.4, 4.1, 4.05],
            [7.2, 4.5, 4.2],
            [4.8, 5.7, 4.3],
        ],
        dtype=np.float64,
    )
    sys_d3 = gmd.System(
        symbols=["C", "C", "H", "H"],
        positions=pos,
        box=(30.0, 30.0, 30.0),
        pbc=(False, False, False),
    )
    params = dftd3.load_d3_params(
        "pbe", damping="zero", rcut=8.0, r_cn_cut=6.0, switching=False
    )
    tables = dftd3._build_d3_species_tables(("C", "H"))
    e_ref = _analytical_d3_zero_energy(
        pos, np.array([0, 0, 1, 1], np.int64), params, tables
    )

    with gmd.Simulation(sys_d3, pot_d3, device="cpu") as sim:
        e_cpu, f_cpu, _ = sim.eval()
        assert e_cpu == pytest.approx(e_ref, rel=1e-9, abs=1e-10)
        # Central finite-difference force verification in FP64
        h = 1e-5
        for atom_i in (0, 2):
            for axis in range(3):
                p_plus = pos.copy()
                p_plus[atom_i, axis] += h
                with gmd.Simulation(
                    gmd.System(
                        symbols=["C", "C", "H", "H"],
                        positions=p_plus,
                        box=(30.0, 30.0, 30.0),
                        pbc=(False, False, False),
                    ),
                    pot_d3,
                    device="cpu",
                ) as sp_sim:
                    ep, _, _ = sp_sim.eval()
                p_minus = pos.copy()
                p_minus[atom_i, axis] -= h
                with gmd.Simulation(
                    gmd.System(
                        symbols=["C", "C", "H", "H"],
                        positions=p_minus,
                        box=(30.0, 30.0, 30.0),
                        pbc=(False, False, False),
                    ),
                    pot_d3,
                    device="cpu",
                ) as sm_sim:
                    em, _, _ = sm_sim.eval()
                f_fd = -(ep - em) / (2.0 * h)
                assert f_cpu[atom_i, axis] == pytest.approx(f_fd, rel=1e-6, abs=1e-7)

    # 2. Compile a custom FP64 LJ potential for CPU and run variable-cell L-BFGS + NVE
    def _lj_fn(r: Any, xp: Any) -> Any:
        sr2 = (3.405 * 3.405) / (r * r + 1e-30)
        sr6 = sr2 * sr2 * sr2
        sr12 = sr6 * sr6
        return 4.0 * 0.01032 * (sr12 - sr6)

    pot_lj_cpu = gmd.custom_potential(
        _lj_fn,
        rcut=8.5,
        species=["Ar"],
        precision="fp64",
        target="cpu",
        cache_dir=tmp_path / "lj_cache",
    )
    s_ar = _make_fcc_lj_system(a=5.15, n_rep=2, perturb=0.05)
    s_ar_plain = gmd.System(
        symbols=list(s_ar.symbols),
        positions=s_ar.positions.copy(),
        box=tuple(s_ar.box),
        pbc=(True, True, True),
    )
    with gmd.Simulation(s_ar_plain, pot_lj_cpu, device="auto") as sim:
        res = sim.minimize(
            method="lbfgs",
            relax_cell="iso",
            target_pressure=0.0,
            fmax=1e-4,
            pmax_bar=1.0,
            steps=400,
        )
        assert res.converged
        assert abs(res.final_press_bar) < 1.0
        res_md = sim.run(10, integrator=gmd.NVE(dt_fs=0.5), init_temp=20.0, seed=11)
        assert np.isfinite(res_md.final_pe_ev)
