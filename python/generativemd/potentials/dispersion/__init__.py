"""Ab initio Semiclassical Dispersion Corrections (`generativemd.potentials.dispersion`: D3 & D4)."""

from __future__ import annotations

DISPERSION_MODULES: tuple[str, ...] = (
    "dftd3",
    "dftd4",
)

__all__ = list(DISPERSION_MODULES)
