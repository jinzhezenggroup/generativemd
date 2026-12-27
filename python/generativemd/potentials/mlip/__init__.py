"""Machine-Learning Interatomic Potentials (`generativemd.potentials.mlip`).

Covers all major Matbench Discovery leaderboard foundation models and molecular MLIPs.
"""

from __future__ import annotations

from ._param_io import load_mlip_params_npz, save_mlip_params_npz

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

# Production frontends that load published pretrained checkpoint files directly.
PRETRAINED_MLIP_MODULES: tuple[str, ...] = MLIP_MODULES

# Architecture-only templates without a published pretrained checkpoint loader.
# All 15 MLIP frontends now ship official pretrained checkpoint loaders; synthetic
# presets still fail closed unless ``allow_random_weights=True`` is explicitly passed.
ARCHITECTURE_ONLY_MLIP_MODULES: tuple[str, ...] = ()

__all__ = [
    "ARCHITECTURE_ONLY_MLIP_MODULES",
    "MLIP_MODULES",
    "PRETRAINED_MLIP_MODULES",
    "allegro",
    "ani",
    "deepmd",
    "eqv2",
    "esen",
    "grace",
    "load_mlip_params_npz",
    "mace",
    "mattersim",
    "nep",
    "nequip",
    "orb_v3",
    "painn",
    "pet",
    "save_mlip_params_npz",
    "sevennet",
    "uma",
]
