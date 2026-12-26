"""Machine-Learning Interatomic Potentials (`generativemd.potentials.mlip`).

Covers all major Matbench Discovery leaderboard foundation models and molecular MLIPs.
"""

from __future__ import annotations

MLIP_MODULES: tuple[str, ...] = (
    "allegro",
    "ani",
    "deepmd",
    "eqv2",
    "esen",
    "grace",
    "mace",
    "mattersim",
    "nep",
    "nequip",
    "orb_v3",
    "painn",
    "pet",
    "sevennet",
    "uma",
)

__all__ = list(MLIP_MODULES)
