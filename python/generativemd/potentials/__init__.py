"""Universal Array-API interatomic potential frontends for GenerativeQC.

Provides pluggable, pure Array-API frontends for:
  - MLIPs: DeePMD (DPA4C, DPA4, DPA-4.5, SeA), MACE, NEP/NEP89, SevenNet, Orb-v3
  - Classical & Reactive Force Fields: Lennard-Jones, Stillinger-Weber, EAM, Tersoff, ReaxFF

Every frontend traces into GenerativeQC's model-agnostic dynamic ``(N, E)``
TensorIR IR via ``generativeqc.mlip.trace_edge_mlip`` and compiles into a
zero-dependency native CUDA/WASM shared library (``<model>.so``) runnable in
both ``gqc-md`` and ``lammps-gqc``.
"""

from __future__ import annotations

__all__ = [
    # MLIPs
    "ani",
    "deepmd",
    "deepmd_sea",
    "dpa45",
    "esen",
    "grace",
    "mace",
    "nep",
    "nequip",
    "orb_v3",
    "painn",
    "sevennet",
    # Classical & reactive force fields
    "lj",
    "sw",
    "eam",
    "tersoff",
    "reaxff",
]
