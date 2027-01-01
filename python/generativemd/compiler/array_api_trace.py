"""MLIP/potential tracing result container and graph builders.

The generic symbolic Array API tracing engine (:class:`ArrayApiTracer`) lives in
:mod:`generative_compiler.array_api`. This module owns the MLIP-specific
:class:`TracedMlipProgram` container and re-exports the dynamic energy/force/HVP
and training graph builders for :mod:`generativemd.compiler`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from generative_compiler.array_api import ArrayApiTracer
from generative_compiler.array_api.array import SymbolicArray
from generative_compiler.mlip.array_api_trace import _TRACE_PATCH_LOCK

if TYPE_CHECKING:
    import numpy as np
    from generative_compiler.tensor import Program
    from generative_compiler.tensor.export import AbiBridge, ExportTarget

    from .spec import MlipModelSpec


@dataclass(frozen=True)
class TracedMlipProgram:
    """Traced TensorIR energy + conservative force program and externalized weights."""

    program: Program
    weight_feeds: dict[str, np.ndarray]
    dynamic_axes: dict[str, dict[int, str | tuple[str, int]]]
    symbol_order: tuple[str, ...]
    seed_input_name: str
    index_target_symbols: dict[str, str] = field(default_factory=dict)
    spec: MlipModelSpec | None = None
    pre_moment_push_variant: TracedMlipProgram | None = None
    moment_push_max_k: int = 0

    def default_abi_bridge(
        self,
        targets: tuple[ExportTarget, ...],
        *,
        name: str,
        precision_mode: str = "fp32",
    ) -> AbiBridge | None:
        """Auto-select the matching MLIP C-ABI bridge from graph signature and attached ``spec``."""
        if self.spec is None:
            return None
        from .bridges import lammps_abi_bridge, molecular_abi_bridge

        input_names = {
            nd.attrs["name"] for nd in self.program.nodes if nd.op == "input"
        }
        output_names = set(self.program.outputs)
        is_coord_ef = (
            "coords" in input_names
            and "atype" in input_names
            and "forces" in output_names
        )
        is_coord_hvp = (
            "coords" in input_names and "atype" in input_names and "hvp" in output_names
        )
        if (is_coord_ef or is_coord_hvp) and all(
            t in ("cpu", "wasm", "wasm_mt", "webgpu") for t in targets
        ):
            return molecular_abi_bridge(
                self.spec,
                kind="hvp" if (is_coord_hvp and not is_coord_ef) else "ef",
                exclusive_exports=False,
            )

        is_dense_nlist = (
            "extended_coord" in input_names
            and "energy" in output_names
            and "coord_grad" in output_names
        )
        is_edge_graph = (
            "edge_vec" in input_names
            and "energy" in output_names
            and "edge_grad" in output_names
        )
        if (is_edge_graph or is_dense_nlist) and any(
            t in ("cpu", "cuda", "universal") for t in targets
        ):
            supports_verlet = False
            if "cuda" in targets and is_edge_graph and not is_dense_nlist:
                from .cuda_export import _probe_smooth_cutoff_verlet_safe

                supports_verlet = _probe_smooth_cutoff_verlet_safe(
                    self, float(self.spec.rcut)
                )
            return lammps_abi_bridge(
                self.spec,
                model_id=name,
                precision_mode=precision_mode,
                supports_verlet_skin_reuse=supports_verlet,
                exclusive_exports=False,
            )
        return None


from ._graph_builders import (  # noqa: E402
    _prune_ad_zero_branches,
    auto_tabulate_1d_radial_subgraphs,
    build_dense_nlist_energy_and_grad_program,
    build_edge_energy_and_grad_program,
    build_edge_training_program,
    build_energy_and_forces_program,
    build_hvp_program,
    fold_static_weight_subgraphs,
    tabulate_1d_subprogram,
)

__all__ = [
    "_TRACE_PATCH_LOCK",
    "ArrayApiTracer",
    "SymbolicArray",
    "TracedMlipProgram",
    "_prune_ad_zero_branches",
    "auto_tabulate_1d_radial_subgraphs",
    "build_dense_nlist_energy_and_grad_program",
    "build_edge_energy_and_grad_program",
    "build_edge_training_program",
    "build_energy_and_forces_program",
    "build_hvp_program",
    "fold_static_weight_subgraphs",
    "tabulate_1d_subprogram",
]
