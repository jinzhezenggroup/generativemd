"""Unified DeePMD-kit Array-API frontend wrapper for ``gqc-potentials``.

Dispatches cleanly across the DeePMD model family:
  - DPA4C / DPA4 / DPA3 / standard ``deepmd.dpmodel`` checkpoints -> delegates to
    ``generativeqc.mlip.frontends.deepmd`` (which directly traces DeePMD-kit's
    native Array-API ``dpmodel`` backend).
  - Multi-task / ``pt_expt`` DPA-4.5 checkpoints (``DPA-4.5-Mini`` / ``DPA-4.5-Plus``)
    -> delegates to :mod:`gqc_potentials.dpa45`.
  - Classic ``se_e2_a`` checkpoints -> delegates to :mod:`gqc_potentials.deepmd_sea`.
"""

from __future__ import annotations

import typing
from pathlib import Path

from generativeqc.mlip.array_api_trace import TracedMlipProgram
from generativeqc.mlip.spec import MlipModelSpec


def load_and_trace_deepmd(
    checkpoint_path: str | Path,
    *,
    species: typing.Sequence[str] | None = None,
    head: str | None = None,
    flavor: str = "auto",
    differentiate_wrt: str = "edge_vec",
    trust_checkpoint: bool = False,
    **kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Load and trace a DeePMD checkpoint (DPA4C, DPA4, DPA-4.5, or SeA).

    Parameters
    ----------
    checkpoint_path
        Path to a DeePMD ``.pt``, ``.pth``, or ``.json`` serialized model.
    species
        Optional active species subset (e.g. ``("O", "H")``).
    head
        Optional multi-task branch name (e.g. ``"Omat24"`` for DPA-4.5).
    flavor
        ``"auto"``, ``"dpa4c"``, ``"dpa45"``, or ``"sea"``.
    differentiate_wrt
        ``"edge_vec"`` (default for dynamic CUDA export) or ``"coords"``.
    trust_checkpoint
        Passed through when loading PyTorch checkpoints.
    """
    path = Path(checkpoint_path)
    fl = flavor.lower()
    if fl == "sea" or fl == "se_e2_a":
        from .deepmd_sea import _load_and_trace_sea

        return _load_and_trace_sea(path, species=species, **kwargs)
    if fl == "dpa45" or (fl == "auto" and head is not None):
        from .dpa45 import load_and_trace_dpa45

        return load_and_trace_dpa45(
            path,
            head=head or "Omat24",
            species=species,
            differentiate_wrt=differentiate_wrt,
        )

    # Default: delegate to GenerativeQC's native DeePMD Array-API bridge.
    from generativeqc.mlip.frontends.deepmd import load_and_trace_dpa4_checkpoint

    return load_and_trace_dpa4_checkpoint(
        path,
        species=species,
        trust_checkpoint=trust_checkpoint,
        **kwargs,
    )
