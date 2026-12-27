"""Machine-Learning Interatomic Potentials (`generativemd.potentials.mlip`).

Built-in native Array-API MLIP frontends:
  - ``deepmd``: delegates directly to upstream ``deepmd.dpmodel`` (zero
    duplication; supports DPA4C, DPA4, DPA-4.5, DPA3, and ``se_e2_a``).
  - ``nep``: compiles GPUMD ``nep.txt`` (NEP3 / NEP4 / NEP89) directly.

All PyTorch MLIP ecosystems (MACE, NequIP, Allegro, SevenNet, Orb, MatterSim,
PET-MAD, FAIRChem eSEN/eqV2/UMA, TorchANI, custom ``torch.nn.Module``) and all
JAX / Flax MLIP ecosystems (GRACE, Flax Linen, Equinox, JAX-MD, custom JAX
functions) are compiled directly with **zero Array-API rewrites** via
:func:`generativemd.torch_potential` and :func:`generativemd.jax_potential`.
"""

from __future__ import annotations

MLIP_MODULES: tuple[str, ...] = (
    "deepmd",
    "nep",
)

__all__ = [
    "MLIP_MODULES",
    "deepmd",
    "nep",
]
