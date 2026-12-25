"""Community MLIP Array-API frontends for GenerativeQC TensorIR AOT compilers.

Each frontend translates a community MLIP checkpoint into a pure Array-API
``(TracedMlipProgram, MlipModelSpec)`` pair via ``generativeqc.mlip.trace_edge_mlip``
without adding model-specific code to ``generativeqc`` itself.
"""

from __future__ import annotations

__all__ = [
    "deepmd_sea",
    "dpa45",
    "mace",
    "nep",
    "orb_v3",
    "sevennet",
]
