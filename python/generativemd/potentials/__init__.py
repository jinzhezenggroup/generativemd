"""Universal Array-API interatomic potential packages for GenerativeMD.

Organized cleanly into three domain subpackages:
  - ``generativemd.potentials.mlip``: Machine-learning interatomic potentials
    (full Matbench Discovery leaderboard foundation models & molecular MLIPs)
  - ``generativemd.potentials.ff``: Pairwise, many-body metal/ceramic & reactive
    empirical force fields
  - ``generativemd.potentials.dispersion``: Ab initio semiclassical dispersion
    corrections (``dftd3`` & ``dftd4``, composable via ``pot_mlip + pot_d3``)
"""

from __future__ import annotations

from . import dispersion, ff, mlip
from .dispersion import DISPERSION_MODULES
from .ff import FF_MODULES
from .mlip import MLIP_MODULES

POTENTIAL_SUBPACKAGES: dict[str, str] = {
    **{m: "mlip" for m in MLIP_MODULES},
    **{m: "ff" for m in FF_MODULES},
    **{m: "dispersion" for m in DISPERSION_MODULES},
}

POTENTIAL_MODULES: tuple[str, ...] = tuple(sorted(POTENTIAL_SUBPACKAGES))

__all__ = [
    "DISPERSION_MODULES",
    "FF_MODULES",
    "MLIP_MODULES",
    "POTENTIAL_MODULES",
    "POTENTIAL_SUBPACKAGES",
    "dispersion",
    "ff",
    "mlip",
]
