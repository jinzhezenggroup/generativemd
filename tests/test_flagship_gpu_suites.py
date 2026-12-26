"""End-to-end RTX 5090 GPU verification of GenerativeMD's 5 Flagship Functional Suites:
  1. GPU Dual-Bath Langevin NEMD Thermal Conductivity on Diamond Si (`compute_thermal_conductivity_nemd`)
  2. Elastic Constants (`C11, C12, B_V`), Birch-Murnaghan EOS, & Phonon Thermodynamics on Diamond Si
  3. GPU Climbing-Image NEB (`run_cineb`) conformational torsion transition-state barrier
  4. GPU Umbrella Sampling + WHAM PMF (`run_umbrella_pmf`) & Steered MD (`run_steered_md`)
  5. Committee Active-Learning `model_devi` (`CommitteeEvaluator`)
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import generativemd as gmd
import numpy as np
import pytest


def _has_gpu_and_compiler() -> bool:
    repo_root = Path(__file__).resolve().parents[1]
    if not (repo_root / "build" / "libgmd_core.so").is_file():
        return False
    if shutil.which("nvcc") is None:
        return False
    try:
        import generativeqc  # noqa: F401

        out = subprocess.check_output(
            ["nvidia-smi", "-L"], text=True, stderr=subprocess.DEVNULL, timeout=5
        )
        return "GPU " in out
    except (ImportError, OSError, subprocess.SubprocessError):
        return False


pytestmark = pytest.mark.skipif(
    not _has_gpu_and_compiler(),
    reason="Requires CUDA GPU, nvcc, libgmd_core.so, and generativeqc compiler",
)


def _make_diamond_si(nx: int = 1, ny: int = 1, nz: int = 1, a: float = 5.43095) -> gmd.System:
    basis = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
            [0.25, 0.25, 0.25],
            [0.25, 0.75, 0.75],
            [0.75, 0.25, 0.75],
            [0.75, 0.75, 0.25],
        ],
        dtype=np.float64,
    )
    pts = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                for b in basis:
                    pts.append((np.array([ix, iy, iz], dtype=np.float64) + b) * a)
    return gmd.System(
        symbols=["Si"] * len(pts),
        positions=np.array(pts, dtype=np.float64),
        box=(nx * a, ny * a, nz * a),
    )


def test_pillar1_and_2_diamond_si_nemd_kappa_elastic_eos_and_phonons(tmp_path: Path) -> None:
    """Verify SW Diamond Si elastic tensor, Birch-Murnaghan EOS, phonons, and GPU NEMD kappa."""
    cache_dir = tmp_path / "sw_cache"
    pot_sw = gmd.potential("si", frontend="sw", precision="fp32", cache_dir=cache_dir)

    # --- Pillar 2A: Exact Stillinger-Weber Si Elastic Constants (literature: C11~151.4, C12~76.4, B~101.4 GPa) ---
    si_unit = _make_diamond_si(1, 1, 1)
    el = gmd.compute_elastic_constants(si_unit, pot_sw, strain=2e-3, relax_internal=True, fmax=1e-4)
    assert 145.0 <= el.c11_gpa <= 158.0, f"Unexpected SW-Si C11={el.c11_gpa} GPa"
    assert 72.0 <= el.c12_gpa <= 81.0, f"Unexpected SW-Si C12={el.c12_gpa} GPa"
    assert 97.0 <= el.bulk_modulus_voigt_gpa <= 106.0, f"Unexpected SW-Si B={el.bulk_modulus_voigt_gpa} GPa"

    # --- Pillar 2B: Birch-Murnaghan 3rd-Order EOS ---
    eos = gmd.compute_eos_birch_murnaghan(si_unit, pot_sw)
    assert abs(eos.v0_ang3 - (5.43095**3)) < 1.0
    assert 97.0 <= eos.b0_gpa <= 106.0

    # --- Pillar 2C: Quantum Harmonic Phonon Frequencies & Free Energy ---
    vib = gmd.compute_vibrational_thermodynamics(si_unit, pot_sw, temp_k=300.0)
    assert vib.n_imaginary_modes == 0
    # Published Stillinger-Weber Si zone-center LTO(Gamma) phonon is 17.83 THz (~595 cm^-1)
    max_thz = float(np.max(vib.frequencies_thz))
    assert 17.0 <= max_thz <= 18.6, f"Unexpected SW-Si optical phonon {max_thz} THz"
    assert vib.zpe_ev > 0.3
    assert vib.heat_capacity_cv_j_mol_k > 100.0

    # --- Pillar 1: GPU-Resident Dual-Bath Langevin NEMD Thermal Conductivity on 2x2x10 Si Bar ---
    si_bar = _make_diamond_si(2, 2, 10)
    nemd = gmd.compute_thermal_conductivity_nemd(
        si_bar,
        pot_sw,
        axis="z",
        geometry="fixed_ends",
        temp=300.0,
        delta_temp=80.0,
        equil_steps=500,
        warmup_steps=1500,
        production_steps=4000,
        dt_fs=1.0,
        tau_fs=40.0,
        n_bins=20,
        bath_width_frac=0.10,
        fix_width_frac=0.05,
        sample_every=10,
        interface_pos_ang=0.5 * float(si_bar.box[2]),
    )
    assert nemd.heat_rate_ev_ps > 0.0
    assert nemd.grad_temp_k_ang > 0.1
    # Finite-size L ~ 4 nm Casimir-limited SW-Si thermal conductivity is positive & O(1..50) W/(m*K)
    assert 1.0 <= nemd.kappa_w_mk <= 80.0, f"Unexpected NEMD kappa={nemd.kappa_w_mk} W/(m*K)"
    assert nemd.ns_per_day > 1.0


def test_pillar3_4_5_cineb_umbrella_wham_smd_and_committee_al(tmp_path: Path) -> None:
    """Verify GPU CI-NEB barrier, GPU Umbrella+WHAM PMF, Steered MD, and Committee model_devi."""
    # --- Pillar 3: GPU CI-NEB across an exact 0.20 eV 3-fold torsion barrier ---
    # E(phi) = 0.10 * (1 + cos(3 * phi)): gauche minima at phi = -pi/3 and +pi/3 (E = 0 eV),
    # cis eclipsed transition state at phi = 0 (E = 2 * k_dih = 0.20 eV).
    k_dih = 0.10
    topo_dih = gmd.Topology(
        bond_atoms=np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32),
        bond_params=np.array([[40.0, 1.50], [40.0, 1.50], [40.0, 1.50]], dtype=np.float64),
        angle_atoms=np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int32),
        angle_params=np.array([[15.0, 1.91], [15.0, 1.91]], dtype=np.float64),
        dihedral_atoms=np.array([[0, 1, 2, 3]], dtype=np.int32),
        dihedral_params=np.array([[k_dih, 3.0, 0.0]], dtype=np.float64),
    )

    def make_torsion_state(phi_rad: float) -> gmd.System:
        r_perp = 1.50 * math.sin(math.pi - 1.91)
        r_par = 1.50 * math.cos(math.pi - 1.91)
        pos = np.array(
            [
                [-r_par, r_perp, 0.0],
                [0.0, 0.0, 0.0],
                [1.50, 0.0, 0.0],
                [1.50 + r_par, r_perp * math.cos(phi_rad), r_perp * math.sin(phi_rad)],
            ],
            dtype=np.float64,
        ) + np.array([10.0, 10.0, 10.0])
        return gmd.System(symbols=["C"] * 4, positions=pos, box=(25.0, 25.0, 25.0), topology=topo_dih)

    s_ini = make_torsion_state(-math.pi / 3.0)
    s_fin = make_torsion_state(+math.pi / 3.0)
    neb_res = gmd.run_cineb(s_ini, s_fin, potential="topology", n_images=7, k_spring=3.0, fmax=0.02, max_steps=300)
    assert neb_res.converged
    assert abs(neb_res.barrier_forward_ev - (2.0 * k_dih)) < 0.01
    assert abs(neb_res.barrier_reverse_ev - (2.0 * k_dih)) < 0.01

    # --- Pillar 4: GPU Umbrella Sampling + WHAM PMF & Steered MD on a Diatomic Bond ---
    # True potential: E(r) = 0.5 * 4.0 * (r - 1.50)^2; at r = 1.80 A, Delta F = 0.5 * 4 * 0.09 = 0.18 eV
    topo_bond = gmd.Topology(
        bond_atoms=np.array([[0, 1]], dtype=np.int32),
        bond_params=np.array([[4.0, 1.50]], dtype=np.float64),
    )
    diatom = gmd.System(
        symbols=["C", "C"],
        positions=np.array([[5.0, 5.0, 5.0], [6.50, 5.0, 5.0]], dtype=np.float64),
        box=(20.0, 20.0, 20.0),
        topology=topo_bond,
    )
    cv_dist = gmd.CollectiveVariable.distance(0, 1)
    smd = gmd.run_steered_md(
        diatom, "topology", cv_dist, target_start=1.50, target_end=1.80, k_spring=30.0, steps=1500, warmup_steps=200
    )
    assert smd.total_work_ev > 0.10

    wham = gmd.run_umbrella_pmf(
        diatom,
        "topology",
        cv_dist,
        centers=np.linspace(1.45, 1.80, 6),
        k_spring=25.0,
        warmup_steps=300,
        production_steps=2000,
        temp=300.0,
        sample_every=2,
        n_bins=25,
    )
    assert wham.converged
    # Check PMF rise from r ~ 1.50 A to r ~ 1.75 A (analytical 0.5 * 4.0 * 0.25^2 = 0.125 eV + kB*T*(-2*ln(1.75/1.50)) ~ 0.117 eV)
    valid_mask = ~np.isnan(wham.pmf_ev)
    bc_v = wham.bin_centers[valid_mask]
    pmf_v = wham.pmf_ev[valid_mask]
    i_eq = int(np.argmin(np.abs(bc_v - 1.50)))
    i_st = int(np.argmin(np.abs(bc_v - 1.75)))
    df_wham = float(pmf_v[i_st] - pmf_v[i_eq])
    assert abs(df_wham - 0.117) < 0.035

    # --- Pillar 5B: GPU Committee Active-Learning `model_devi` ---
    import json

    cache_dir = tmp_path / "al_cache"
    ar_perturbed_json = tmp_path / "ar_perturbed.json"
    ar_perturbed_json.write_text(
        json.dumps({"species": ["Ar"], "epsilon": [0.0135], "sigma": [3.52], "rcut": 8.5125, "r_on": 7.5}),
        encoding="utf-8",
    )
    p_lj_ar = gmd.potential("ar", frontend="lj", precision="fp32", cache_dir=cache_dir)
    p_lj_ar2 = gmd.potential(ar_perturbed_json, frontend="lj", precision="fp32", cache_dir=cache_dir)
    ar_dimer = gmd.System(
        symbols=["Ar", "Ar"],
        positions=np.array([[2.0, 2.0, 2.0], [5.6, 2.0, 2.0]], dtype=np.float64),
        box=(15.0, 15.0, 15.0),
    )
    committee = gmd.CommitteeEvaluator([p_lj_ar, p_lj_ar2])
    md = committee.evaluate(ar_dimer)
    assert md.max_devi_f > 1e-3
    sel = committee.screen_trajectory([ar_dimer], lo_sigma=1e-4, hi_sigma=10.0)
    assert sel.candidate_indices == [0]
