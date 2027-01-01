"""Flagship Pillar 5B: Query-by-Committee Active-Learning Uncertainty (`model_devi`).

Closes the ``GenerativeMD <-> GenerativeQC`` active-learning loop (DP-GEN style):
evaluates an ensemble of ``K >= 2`` compiled ``.so`` potentials on GPU to compute
per-atom force uncertainty ``sigma_F,i`` and energy uncertainty ``sigma_E``, selecting
candidate configurations ``lo_sigma <= max_devi_f < hi_sigma`` for DFT labeling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..core.compiler import PotentialBundle
from ..core.compiler import potential as make_potential
from ..core.simulation import Simulation

if TYPE_CHECKING:
    from pathlib import Path

    from ..core.system import System


@dataclass(frozen=True)
class ModelDeviation:
    """DP-GEN-compatible committee uncertainty metrics on a single configuration."""

    mean_energy_ev: float
    std_energy_per_atom_ev: float
    mean_forces_ev_ang: np.ndarray  # (N, 3)
    atom_force_devi_ev_ang: np.ndarray  # (N,)
    max_devi_f: float
    min_devi_f: float
    avg_devi_f: float


@dataclass(frozen=True)
class ActiveLearningSelection:
    """Trajectory screening summary categorizing frames into accurate / candidate / failed."""

    deviations: list[ModelDeviation]
    accurate_indices: list[int]
    candidate_indices: list[int]
    failed_indices: list[int]
    candidate_systems: list[System]


class CommitteeEvaluator:
    """GPU committee uncertainty evaluator across ``K >= 2`` compiled potentials."""

    def __init__(self, potentials: list[PotentialBundle | str | Path]) -> None:
        if len(potentials) < 2:
            raise ValueError("CommitteeEvaluator requires at least 2 committee models")
        self.bundles = [make_potential(p) for p in potentials]

    def evaluate(self, system: System) -> ModelDeviation:
        """Evaluate all committee models on GPU and compute per-atom force deviation."""
        k_mod = len(self.bundles)
        enes = np.empty(k_mod, dtype=np.float64)
        forces = np.empty((k_mod, system.n_atoms, 3), dtype=np.float64)

        for idx, bnd in enumerate(self.bundles):
            with Simulation(system, bnd) as sim:
                pe, f_k, _ = sim.eval(compute_virial=False)
                enes[idx] = pe
                forces[idx] = f_k

        mean_e = float(np.mean(enes))
        std_e_atom = float(np.std(enes / float(system.n_atoms)))
        mean_f = np.mean(forces, axis=0)
        # Exact DP-GEN definition: sigma_{F,i} = sqrt( (1/K) sum_k ||F_i^(k) - <F_i>||^2 )
        diff_sq = np.sum((forces - mean_f[None, :, :]) ** 2, axis=-1)  # (K, N)
        atom_devi = np.sqrt(np.mean(diff_sq, axis=0))
        return ModelDeviation(
            mean_energy_ev=mean_e,
            std_energy_per_atom_ev=std_e_atom,
            mean_forces_ev_ang=mean_f,
            atom_force_devi_ev_ang=atom_devi,
            max_devi_f=float(np.max(atom_devi)),
            min_devi_f=float(np.min(atom_devi)),
            avg_devi_f=float(np.mean(atom_devi)),
        )

    def screen_trajectory(
        self,
        frames: list[System],
        *,
        lo_sigma: float = 0.05,
        hi_sigma: float = 0.30,
        max_candidates: int | None = None,
    ) -> ActiveLearningSelection:
        """Classify trajectory frames into accurate, DFT-labeling candidates, and unphysical."""
        devis: list[ModelDeviation] = []
        acc_idx: list[int] = []
        cand_idx: list[int] = []
        fail_idx: list[int] = []
        cands: list[System] = []

        for idx, frame in enumerate(frames):
            md = self.evaluate(frame)
            devis.append(md)
            if md.max_devi_f < lo_sigma:
                acc_idx.append(idx)
            elif md.max_devi_f < hi_sigma:
                cand_idx.append(idx)
                if max_candidates is None or len(cands) < max_candidates:
                    tagged = frame.copy()
                    tagged.info["max_devi_f"] = md.max_devi_f
                    cands.append(tagged)
            else:
                fail_idx.append(idx)

        return ActiveLearningSelection(
            deviations=devis,
            accurate_indices=acc_idx,
            candidate_indices=cand_idx,
            failed_indices=fail_idx,
            candidate_systems=cands,
        )
