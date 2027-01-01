"""Flagship Pillar 3: GPU Climbing-Image Nudged Elastic Band (CI-NEB) for Reaction Barriers.

Implements Henkelman & Jonsson (2000) improved energy-weighted upwind tangents + climbing-image
saddle-point inversion + global multi-replica FIRE 2.0 relaxation across persistent GPU
``Simulation`` contexts — zero MPI replica partition setup required.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..core.compiler import PotentialBundle
from ..core.compiler import potential as make_potential
from ..core.simulation import Simulation

if TYPE_CHECKING:
    from ..core.distributed import DistributedContext
    from ..core.system import System

EV_TO_KCAL_MOL = 23.06054783061903


@dataclass(frozen=True)
class NEBResult:
    """Converged Minimum-Energy Path (MEP) and saddle-point activation barriers."""

    converged: bool
    steps: int
    barrier_forward_ev: float
    barrier_reverse_ev: float
    barrier_forward_kcal_mol: float
    barrier_reverse_kcal_mol: float
    reaction_coord_ang: np.ndarray
    energies_ev: np.ndarray
    max_perp_force_ev_ang: float
    saddle_index: int
    saddle_system: System
    images: list[System]

    def write_path_extxyz(self, path: str | Path) -> None:
        """Export the full minimum-energy path as a multi-frame ``.extxyz`` movie."""
        p = Path(path)
        for idx, img in enumerate(self.images):
            img.write_extxyz(p, append=(idx > 0))


def _mic_disp(
    dx: np.ndarray, box: np.ndarray, pbc: tuple[bool, bool, bool]
) -> np.ndarray:
    out = dx.copy()
    for a in range(3):
        if pbc[a] and box[a] > 0.0:
            out[..., a] -= box[a] * np.round(out[..., a] / box[a])
    return out


def _improved_neb_tangent(
    dm_prev: np.ndarray,
    dm_next: np.ndarray,
    e_prev: float,
    e_curr: float,
    e_next: float,
) -> np.ndarray:
    """Henkelman-Jonsson (J. Chem. Phys. 113, 9978, 2000) kink-free upwind tangent."""
    if e_next > e_curr > e_prev:
        tau = dm_next.copy()
    elif e_prev > e_curr > e_next:
        tau = dm_prev.copy()
    else:
        de_max = max(abs(e_next - e_curr), abs(e_prev - e_curr), 1e-12)
        de_min = min(abs(e_next - e_curr), abs(e_prev - e_curr))
        if e_next > e_prev:
            tau = de_max * dm_next + de_min * dm_prev
        else:
            tau = de_min * dm_next + de_max * dm_prev

    norm = float(np.linalg.norm(tau))
    if norm <= 1e-15:
        tau = dm_next + dm_prev
        norm = max(float(np.linalg.norm(tau)), 1e-15)
    return tau / norm


def run_cineb(
    initial: System,
    final: System,
    potential: PotentialBundle | str | Path | None = None,
    *,
    n_images: int = 7,
    k_spring: float = 5.0,
    climb: bool = True,
    climb_after: int = 15,
    fmax: float = 0.03,
    max_steps: int = 300,
    dt_fs: float = 1.0,
    max_step_ang: float = 0.08,
    relax_endpoints: bool = False,
    device: str = "auto",
    threads: int = 0,
    comm: DistributedContext | None = None,
) -> NEBResult:
    """Find the minimum-energy path and transition-state barrier via GPU/Multi-Node CI-NEB.

    When `comm` (`DistributedContext`) has `comm.size > 1`, distributes the interior reaction
    images across multi-node ranks and evaluates image forces in parallel across nodes.
    """
    if n_images < 3:
        raise ValueError(
            "CI-NEB requires at least 3 images (initial, >=1 interior, final)"
        )
    if initial.n_atoms != final.n_atoms or initial.symbols != final.symbols:
        raise ValueError(
            "Initial and final systems must have identical atom ordering and symbols"
        )

    bundle = make_potential(potential)
    ini = initial.copy()
    fin = final.copy()
    box = ini.box.copy()
    pbc = ini.pbc

    comm_size = int(getattr(comm, "size", 1)) if comm is not None else 1
    comm_rank = int(getattr(comm, "rank", 0)) if comm is not None else 0
    dev_ord = int(getattr(comm, "local_rank", 0)) if comm is not None else 0

    # Evaluate (and optionally relax) endpoints
    with Simulation(
        ini, bundle, device=device, threads=threads, device_id=dev_ord
    ) as s0:
        if relax_endpoints:
            s0.minimize(fmax=fmax, steps=200)
            ini.positions = s0.positions
        e_ini, _, _ = s0.eval(compute_virial=False)

    with Simulation(
        fin, bundle, device=device, threads=threads, device_id=dev_ord
    ) as s1:
        if relax_endpoints:
            s1.minimize(fmax=fmax, steps=200)
            fin.positions = s1.positions
        e_fin, _, _ = s1.eval(compute_virial=False)

    if comm is not None and comm_size > 1:
        ini.positions = comm.bcast(ini.positions, root=0)
        fin.positions = comm.bcast(fin.positions, root=0)
        end_e = comm.bcast(np.array([e_ini, e_fin], dtype=np.float64), root=0)
        e_ini, e_fin = float(end_e[0]), float(end_e[1])

    # Minimum-image linear interpolation of intermediate replicas 1..M-2
    delta_tot = _mic_disp(fin.positions - ini.positions, box, pbc)
    coords = np.empty((n_images, ini.n_atoms, 3), dtype=np.float64)
    for m in range(n_images):
        frac = m / float(n_images - 1)
        coords[m] = ini.positions + frac * delta_tot

    energies = np.zeros(n_images, dtype=np.float64)
    energies[0] = e_ini
    energies[-1] = e_fin
    n_int = n_images - 2

    # Persistent Simulation handles for rank-owned interior replicas (`idx % comm_size == comm_rank`)
    owned_sims: dict[int, Simulation] = {}
    try:
        for idx in range(n_int):
            if (idx % comm_size) == comm_rank:
                img_sys = ini.copy()
                img_sys.positions = coords[idx + 1]
                owned_sims[idx] = Simulation(
                    img_sys, bundle, device=device, threads=threads, device_id=dev_ord
                )

        # Global multi-image FIRE 2.0 state over interior coordinates (n_int, N, 3)
        vel = np.zeros((n_int, ini.n_atoms, 3), dtype=np.float64)
        dt = float(dt_fs) * 1e-3  # ps
        dt_max = 10.0 * dt
        dt_min = 1e-3 * dt
        alpha_start = 0.25
        alpha = alpha_start
        f_inc, f_dec, f_alpha = 1.10, 0.50, 0.99
        inv_m_fire = (1.0 / 1.0364269656262174e-4) / 12.0
        n_pos = 0

        def eval_neb_forces(step_idx: int) -> tuple[np.ndarray, float]:
            true_f = np.zeros((n_int, ini.n_atoms, 3), dtype=np.float64)
            int_e = np.zeros(n_int, dtype=np.float64)
            for idx, sim in owned_sims.items():
                sim.positions = coords[idx + 1]
                pe, f_m, _ = sim.eval(compute_virial=False)
                int_e[idx] = pe
                true_f[idx] = f_m
            if comm is not None and comm_size > 1:
                int_e = comm.allreduce_sum(int_e)
                true_f = comm.allreduce_sum(true_f)
            energies[1:-1] = int_e

            ci_idx = (
                int(np.argmax(energies[1:-1])) + 1
                if (climb and step_idx >= climb_after)
                else -1
            )
            neb_f = np.empty_like(true_f)
            max_f = 0.0
            for m in range(1, n_images - 1):
                dm_prev = _mic_disp(coords[m] - coords[m - 1], box, pbc)
                dm_next = _mic_disp(coords[m + 1] - coords[m], box, pbc)
                tau = _improved_neb_tangent(
                    dm_prev, dm_next, energies[m - 1], energies[m], energies[m + 1]
                )
                fm = true_f[m - 1]
                f_dot_tau = float(np.sum(fm * tau))
                if m == ci_idx:
                    # Climbing image inverts true force along tangent and drops artificial springs
                    eff = fm - 2.0 * f_dot_tau * tau
                else:
                    f_perp = fm - f_dot_tau * tau
                    d_next = float(np.linalg.norm(dm_next))
                    d_prev = float(np.linalg.norm(dm_prev))
                    f_spring = k_spring * (d_next - d_prev) * tau
                    eff = f_perp + f_spring
                neb_f[m - 1] = eff
                atom_fmax = float(np.max(np.linalg.norm(eff, axis=1)))
                max_f = max(max_f, atom_fmax)
            return neb_f, max_f

        neb_f, max_f = eval_neb_forces(0)
        converged = max_f <= fmax
        done_steps = 0

        for st in range(1, max_steps + 1):
            if converged:
                break
            p_power = float(np.sum(vel * neb_f))
            v_norm = float(np.linalg.norm(vel))
            f_norm = float(np.linalg.norm(neb_f))

            if st == 1:
                vel.fill(0.0)
            elif p_power > 0.0:
                vel = (1.0 - alpha) * vel + (
                    alpha * (v_norm / max(f_norm, 1e-30))
                ) * neb_f
                n_pos += 1
                if n_pos > 5:
                    dt = min(dt * f_inc, dt_max)
                    alpha *= f_alpha
            else:
                n_pos = 0
                dt = max(dt * f_dec, dt_min)
                alpha = alpha_start
                vel.fill(0.0)

            half_accel = 0.5 * dt * inv_m_fire
            vel += half_accel * neb_f
            dx = dt * vel
            # Per-atom step clamp across all interior replicas
            dr = np.linalg.norm(dx, axis=-1, keepdims=True)
            scale = np.where(
                dr > max_step_ang, max_step_ang / np.maximum(dr, 1e-30), 1.0
            )
            coords[1:-1] += dx * scale

            neb_f, max_f = eval_neb_forces(st)
            vel += half_accel * neb_f
            done_steps = st
            if max_f <= fmax:
                converged = True
                break
    finally:
        for sim in owned_sims.values():
            sim.close()

    # Build cumulative arc-length reaction coordinate along MEP
    rc = np.zeros(n_images, dtype=np.float64)
    images_out: list[System] = []
    for m in range(n_images):
        if m > 0:
            seg = _mic_disp(coords[m] - coords[m - 1], box, pbc)
            rc[m] = rc[m - 1] + float(np.linalg.norm(seg))
        img = ini.copy()
        img.positions = coords[m].copy()
        img.info["energy"] = float(energies[m])
        img.info["reaction_coord_ang"] = float(rc[m])
        images_out.append(img)

    ts_idx = int(np.argmax(energies))
    e_ts = float(energies[ts_idx])
    de_fwd = max(0.0, e_ts - float(energies[0]))
    de_rev = max(0.0, e_ts - float(energies[-1]))
    return NEBResult(
        converged=converged,
        steps=done_steps,
        barrier_forward_ev=de_fwd,
        barrier_reverse_ev=de_rev,
        barrier_forward_kcal_mol=de_fwd * EV_TO_KCAL_MOL,
        barrier_reverse_kcal_mol=de_rev * EV_TO_KCAL_MOL,
        reaction_coord_ang=rc,
        energies_ev=energies,
        max_perp_force_ev_ang=max_f,
        saddle_index=ts_idx,
        saddle_system=images_out[ts_idx].copy(),
        images=images_out,
    )
