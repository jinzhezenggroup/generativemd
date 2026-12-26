"""Backward-compatible ``gqc_potentials`` namespace forwarding to ``generativemd.potentials``."""

from __future__ import annotations

import importlib
import sys

from generativemd import potentials as _potentials
from generativemd.potentials import __all__ as __all__

# Alias every submodule so `from gqc_potentials.sw import ...` resolves seamlessly.
for _sub in __all__:
    _mod = importlib.import_module(f"generativemd.potentials.{_sub}")
    setattr(sys.modules[__name__], _sub, _mod)
    sys.modules[f"{__name__}.{_sub}"] = _mod
