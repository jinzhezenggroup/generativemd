"""Example 01: End-to-End Multi-Stage MD & Post-Processing Pipeline (`gmd.analyze`).

Runs out-of-the-box on any machine (OpenMP CPU by default, or `--device cuda` on GPU)
without requiring external model downloads, using a 64-atom periodic liquid Argon
force-field topology. To switch to any of the 18 compiled MLIPs (DPA4C, NEP89, MACE, ...),
simply replace `pot = None` with:

    pot = gmd.potential("DPA4C-Air.pt", species=["O", "H"], precision="fp32")
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import generativemd as gmd
import numpy as np


def build_liquid_argon_fcc(
    nx: int = 2, ny: int = 2, nz: int = 4, a_ang: float = 5.75
) -> gmd.System:
    """Create a 64-atom FCC Argon cell at liquid density (~1.40 g/cm^3) with LJ parameters."""
    basis = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
        dtype=np.float64,
    )
    rng = np.random.default_rng(42)
    pts = [
        (np.array([ix, iy, iz], dtype=np.float64) + b) * a_ang
        for ix in range(nx)
        for iy in range(ny)
        for iz in range(nz)
        for b in basis
    ]
    positions = np.asarray(pts, dtype=np.float64) + rng.normal(
        0.0, 0.08, size=(len(pts), 3)
    )
    n_atoms = len(pts)
    topo = gmd.Topology(
        enable_nonbonded=True,
        nb_rcut_ang=8.0,
        disp_lrc=True,
        charges=np.zeros(n_atoms, dtype=np.float64),
        sigma=np.full(n_atoms, 3.405, dtype=np.float64),
        epsilon=np.full(n_atoms, 0.01032, dtype=np.float64),  # 119.8 K * k_B in eV
    )
    return gmd.System(
        symbols=["Ar"] * n_atoms,
        positions=positions,
        box=(nx * a_ang, ny * a_ang, nz * a_ang),
        topology=topo,
    )


@gmd.register_analyzer("mean_nearest_neighbor_dist")
def compute_mean_nn_distance(tv: gmd.TrajectoryView) -> float:
    """Custom `@gmd.register_analyzer` plugin: mean nearest-neighbor distance [Angstrom]."""
    nn_list: list[float] = []
    for f in range(tv.n_frames):
        bx = tv.boxes[f]
        pos = tv.coords[f]
        d = pos[None, :, :] - pos[:, None, :]
        d -= bx[None, None, :] * np.round(d / bx[None, None, :])
        r = np.linalg.norm(d, axis=-1)
        np.fill_diagonal(r, np.inf)
        nn_list.append(float(np.mean(np.min(r, axis=1))))
    return float(np.mean(nn_list))


def main(device: str = "cpu", steps_prod: int = 300) -> dict[str, object]:
    system = build_liquid_argon_fcc()
    pot = None  # Pure topology LJ + LRC; or gmd.potential("model.pt", precision="fp32")

    with tempfile.TemporaryDirectory() as tmpdir:
        traj_path = Path(tmpdir) / "ar_prod.extxyz"

        with gmd.Simulation(system, pot, device=device, threads=2) as sim:
            min_res = sim.minimize(fmax=0.05, steps=100)
            sim.run(
                steps=200,
                integrator=gmd.NVT(temp=94.4, dt_fs=2.0, tau_fs=100.0),
                init_temp=94.4,
            )
            prod_res = sim.run(
                steps=steps_prod,
                integrator=gmd.NVE(dt_fs=2.0),
                traj=traj_path,
                traj_every=10,
            )

        results = gmd.analyze(
            traj_path,
            dt_ps=0.02,  # 10 steps * 2.0 fs = 0.02 ps
            analyzers={
                "rdf": {"r_max": 5.5, "n_bins": 80},
                "sq": {"q_min": 0.8, "q_max": 8.0, "n_q": 64},
                "adf": {"rcut_ang": 4.2},
                "msd": {"species": "Ar"},
                "mean_nearest_neighbor_dist": {},
            },
        )

    print(
        f"[GenerativeMD Quickstart] Relaxed PE = {min_res.final_pe_ev:.4f} eV | "
        f"NVE drift = {prod_res.nve_drift_mev_per_atom:.4f} meV/atom"
    )
    print(
        f"  Mean nearest-neighbor distance = {results['mean_nearest_neighbor_dist']:.3f} A | "
        f"Self-diffusion D = {results['msd'].diffusion_cm2_s:.3e} cm^2/s"
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GenerativeMD Quickstart MD + Analysis Example"
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    main(device=args.device, steps_prod=args.steps)
