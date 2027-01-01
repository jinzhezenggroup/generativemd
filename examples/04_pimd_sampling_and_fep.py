"""Example 04: Nuclear Quantum Dynamics (`PIMD`), Enhanced Sampling (`CV + WT-MetaD`),
Polarizable Constant-Potential Electrodes (`CONP QEq`), and Softcore Alchemical `FEP + MBAR`.

Self-contained CPU verification script requiring no external model downloads.
"""

from __future__ import annotations

import math

import generativemd as gmd
import numpy as np


def demo_quantum_pimd() -> gmd.PimdResult:
    """1. Compare 8-bead quantum TRPMD H2 bond vibrations against classical equipartition."""
    topo_h2 = gmd.Topology(
        bond_atoms=np.array([[0, 1]], dtype=np.int32),
        bond_params=np.array(
            [[32.0, 0.74]], dtype=np.float64
        ),  # k = 32 eV/A^2, r0 = 0.74 A
    )
    h2 = gmd.System(
        symbols=["H", "H"],
        positions=np.array([[5.0, 5.0, 5.0], [5.74, 5.0, 5.0]], dtype=np.float64),
        box=(12.0, 12.0, 12.0),
        topology=topo_h2,
    )
    res = gmd.run_pimd(
        h2,
        potential=None,
        n_beads=8,
        mode="pimd",
        temp=300.0,
        dt_fs=0.25,
        warmup_steps=200,
        production_steps=400,
        device="cpu",
    )
    print(
        f"[1. Quantum PIMD] 8-bead H2 mean PE = {res.mean_potential_ev:.4f} eV "
        f"(>> classical 0.5*kB*T = 0.0129 eV) | Bead R_g = {res.mean_radius_of_gyration_ang:.4f} A"
    )
    return res


def demo_enhanced_sampling_metad() -> gmd.EnhancedSamplingResult:
    """2. Algebraic CV + Well-Tempered Metadynamics + FlatBottomWall on a 4-atom torsion."""
    topo = gmd.Topology(
        bond_atoms=np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int32),
        bond_params=np.array(
            [[20.0, 1.50], [20.0, 1.50], [20.0, 1.50]], dtype=np.float64
        ),
        angle_atoms=np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int32),
        angle_params=np.array([[4.0, 1.91], [4.0, 1.91]], dtype=np.float64),
        dihedral_atoms=np.array([[0, 1, 2, 3]], dtype=np.int32),
        dihedral_params=np.array([[0.12, 2.0, 0.0]], dtype=np.float64),
    )
    butane_backbone = gmd.System(
        symbols=["C", "C", "C", "C"],
        positions=np.array(
            [[4.0, 5.0, 5.0], [5.5, 5.0, 5.0], [6.2, 6.3, 5.0], [7.7, 6.3, 5.2]],
            dtype=np.float64,
        ),
        box=(16.0, 16.0, 16.0),
        topology=topo,
    )
    phi = gmd.CV.dihedral(0, 1, 2, 3)
    end_to_end = gmd.CV.distance(0, 3)
    bias = gmd.WellTemperedMetadynamics(
        phi,
        sigma=0.30,
        height_ev=0.02,
        pace_steps=25,
        bias_factor=8.0,
    ) + gmd.FlatBottomWall(end_to_end, upper=5.5, k_spring=25.0)

    enh = gmd.run_enhanced_md(
        butane_backbone,
        potential=None,
        bias=bias,
        steps=300,
        sample_every=1,
        temp=300.0,
        dt_fs=1.0,
        device="cpu",
    )
    print(
        f"[2. WT-MetaD + Wall] Sampled {enh.cv_values.shape[0]} steps | "
        f"Dihedral span = [{float(np.min(enh.cv_values[:, 0])):.2f}, "
        f"{float(np.max(enh.cv_values[:, 0])):.2f}] rad"
    )
    return enh


def demo_conp_qeq_and_alchemical_mbar() -> tuple[gmd.QEqResult, gmd.MbarResult]:
    """3. Constant-Potential Electrode QEq + Beutler Softcore FEP & 4-window MBAR."""
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 8.0], [0.0, 0.0, 3.2], [0.0, 0.0, 4.8]])
    qeq = gmd.solve_qeq(
        pos,
        chi_ev=[4.8, 4.8, 3.1, 6.2],
        eta_ev=[6.5, 6.5, 8.0, 9.2],
        gaussian_radii_ang=[1.1, 1.1, 0.9, 1.0],
        total_charge=0.0,
        electrode_mask=[True, True, False, False],
        electrode_potential_v=[+1.0, -1.0, 0.0, 0.0],
    )
    sc = gmd.eval_softcore_alchemical(
        pos[:3],
        alchemical_mask=[True, False, False],
        charges=[0.4, -0.2, -0.2],
        sigma=[3.3, 3.5, 3.1],
        epsilon=[0.012, 0.015, 0.008],
        lambda_vdw=0.5,
        lambda_elec=0.5,
    )

    # Multi-state MBAR across 4 harmonic alchemical windows
    rng = np.random.default_rng(7)
    k_s = np.array([1.0, 1.4, 2.0, 2.8])
    c_s = np.array([0.0, 0.3, 0.6, 0.9])
    n_per = 400
    xs = np.concatenate(
        [rng.normal(c_s[k], 1.0 / math.sqrt(k_s[k]), size=n_per) for k in range(4)]
    )
    u_kn = 0.5 * k_s[:, None] * ((xs[None, :] - c_s[:, None]) ** 2)
    mbar = gmd.solve_mbar(u_kn, [n_per] * 4)
    print(
        f"[3. CONP QEq + Softcore FEP + MBAR] Anode q = {qeq.charges[0]:+.4f} e | "
        f"dU/dlambda_vdw = {sc.du_dlambda_vdw_ev:+.4f} eV | "
        f"MBAR Delta f = {mbar.free_energies[-1]:.4f} +- {mbar.delta_f_total_uncertainty:.4f} kT"
    )
    return qeq, mbar


if __name__ == "__main__":
    demo_quantum_pimd()
    demo_enhanced_sampling_metad()
    demo_conp_qeq_and_alchemical_mbar()
