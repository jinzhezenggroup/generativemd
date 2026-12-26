"""Backward-compatible ``gqc_potentials`` namespace forwarding to ``generativemd.potentials``."""

from __future__ import annotations

import generativemd.potentials as _potentials
from generativemd.potentials import __all__ as __all__

# Point package search path directly at `generativemd/potentials` so submodule imports
# (`from gqc_potentials.sw import ...`) load lazily without requiring `generativeqc`
# at top-level `import gqc_potentials` time.
__path__ = list(_potentials.__path__)
