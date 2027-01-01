"""Composable :class:`~generative_compiler.tensor.export.AbiBridge` plugins for MLIP host ABIs.

Separates MLIP-specific C host wrappers from generic TensorIR compilation:

- :func:`lammps_abi_bridge`: attaches the ``mlip_cuda.h`` neighbor-list C ABI
  (``gqc_mlip_cuda_*``) to any ``target='cpu'``, ``target='cuda'``, or
  ``target='universal'`` call of :func:`generative_compiler.export_program`.
- :func:`molecular_abi_bridge`: attaches the browser/molecular ``mlip_*`` or
  ``mlip_hvp_*`` coordinate C ABI to any ``target='cpu'``, ``'wasm'``, or
  ``'wasm_mt'`` call of :func:`generative_compiler.export_program`.

Callers that pass edge/atom tensors directly do **not** need any MLIP bridge at
all — they can invoke :func:`generative_compiler.export_program` directly and
consume the canonical ``model.h`` C ABI.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from generative_compiler.tensor.export import (
    AbiBridgeOutput,
    DynamicProgram,
    ExportTarget,
)

if typing.TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .spec import MlipModelSpec

_SUPPORTED_EDGE_INPUTS: frozenset[str] = frozenset(
    {
        "edge_vec",
        "dst_idx",
        "src_idx",
        "dst_type",
        "dst_type_e",
        "src_type_e",
        "edge_mask",
        "pair_q",
        "pair_k",
        "pair_dst",
    }
)
_SUPPORTED_DENSE_INPUTS: frozenset[str] = frozenset(
    {
        "extended_coord",
        "extended_atype",
        "local_atype",
        "nlist",
        "nlist_mask",
        "mapping",
        "local_idx",
    }
)
_LAMMPS_EXPORTED_SYMBOLS: tuple[str, ...] = (
    "gqc_mlip_cuda_get_info",
    "gqc_mlip_cuda_create",
    "gqc_mlip_cuda_destroy",
    "gqc_mlip_cuda_eval_device",
    "gqc_mlip_cuda_eval_device_ex",
    "gqc_mlip_cuda_eval_device_async",
    "gqc_mlip_cuda_eval_host",
    "gqc_mlip_cuda_eval_host_ex",
    "gqc_mlip_cuda_last_error",
)
_MOLECULAR_EF_WASM_SYMBOLS: tuple[str, ...] = (
    "_malloc",
    "_free",
    "_mlip_create",
    "_mlip_destroy",
    "_mlip_weights_bytes",
    "_mlip_load_weights",
    "_mlip_rcut_angstrom",
    "_mlip_supports_atomic_number",
    "_mlip_thread_count",
    "_mlip_eval",
)
_MOLECULAR_HVP_WASM_SYMBOLS: tuple[str, ...] = (
    "_malloc",
    "_free",
    "_mlip_hvp_create",
    "_mlip_hvp_destroy",
    "_mlip_hvp_weights_bytes",
    "_mlip_hvp_load_weights",
    "_mlip_hvp_rcut_angstrom",
    "_mlip_hvp_supports_atomic_number",
    "_mlip_hvp_thread_count",
    "_mlip_hvp_eval",
)


@dataclass(frozen=True, slots=True)
class MlipLammpsAbiBridge:
    """``mlip_cuda.h`` host/device neighbor-list C ABI plugin for LAMMPS & GenerativeMD."""

    spec: MlipModelSpec
    model_id: str
    species: tuple[str, ...]
    precision_mode: str = "fp32"
    cpu_precision_mode: str = "fp32"
    supports_verlet_skin_reuse: bool = False
    exclusive_exports: bool = False

    @property
    def name(self) -> str:
        return "mlip_lammps_abi"

    def validate(self, program: DynamicProgram, target: ExportTarget) -> None:
        if target not in ("cpu", "cuda", "universal"):
            raise ValueError(
                f"MlipLammpsAbiBridge only supports targets 'cpu', 'cuda', or 'universal', got {target!r}"
            )
        input_names = {
            nd.attrs["name"] for nd in program.program.nodes if nd.op == "input"
        }
        runtime_inputs = input_names - set(program.weight_feeds.keys()) - {"bar_energy"}
        output_names = set(program.program.outputs)
        is_dense_nlist = (
            "extended_coord" in runtime_inputs and "coord_grad" in output_names
        )
        if is_dense_nlist:
            unsupported = sorted(runtime_inputs - _SUPPORTED_DENSE_INPUTS)
            if unsupported:
                raise ValueError(
                    "MLIP LAMMPS bridge (dense-nlist mode) requires runtime inputs "
                    f"to be a subset of {sorted(_SUPPORTED_DENSE_INPUTS)}; got {unsupported}"
                )
            if "energy" not in output_names or "coord_grad" not in output_names:
                raise ValueError(
                    "MLIP LAMMPS bridge (dense-nlist mode) requires 'energy' + "
                    f"'coord_grad' outputs; got {sorted(output_names)}"
                )
            if not self.spec.extra_metadata.get("nlist_sel"):
                raise ValueError(
                    "MLIP LAMMPS bridge (dense-nlist mode) requires non-empty "
                    "spec.extra_metadata['nlist_sel']"
                )
            return

        unsupported = sorted(runtime_inputs - _SUPPORTED_EDGE_INPUTS)
        if unsupported:
            raise ValueError(
                "MLIP LAMMPS bridge requires an edge-graph trace whose runtime "
                f"inputs are a subset of {sorted(_SUPPORTED_EDGE_INPUTS)}; got {unsupported}"
            )
        if (
            "edge_vec" not in runtime_inputs
            or "energy" not in output_names
            or "edge_grad" not in output_names
        ):
            raise ValueError(
                "MLIP LAMMPS bridge requires an edge-graph trace with 'edge_vec' "
                "input and 'energy' + 'edge_grad' outputs; got "
                f"inputs={sorted(runtime_inputs)}, outputs={sorted(output_names)}"
            )

    def emit(
        self,
        *,
        target: typing.Literal["cpu", "cuda", "wasm"],
        core_manifest: Mapping[str, typing.Any],
        prefix: str,
        weights_sha256: str,
        export_c_abi: bool = True,
    ) -> AbiBridgeOutput:
        from ._cuda_export_bridge import _build_mlip_cuda_bridge
        from .cpu_export import _build_mlip_cpu_bridge
        from .cuda_export import _resolve_mlip_cuda_include_dir

        abi_inc = _resolve_mlip_cuda_include_dir()
        if target == "cuda":
            src = _build_mlip_cuda_bridge(
                self.spec,
                dict(core_manifest),
                model_id=self.model_id,
                precision_mode=self.precision_mode,
                species=self.species,
                prefix=prefix,
                supports_verlet_skin_reuse=self.supports_verlet_skin_reuse,
            )
            return AbiBridgeOutput(
                source=src,
                exported_symbols=_LAMMPS_EXPORTED_SYMBOLS if export_c_abi else (),
                include_dirs=(abi_inc,),
                manifest_extra={
                    "format": "gqc-mlip-cuda-v1",
                    "model_id": self.model_id,
                    "architecture": self.spec.architecture,
                    "precision_mode": self.precision_mode,
                    "rcut_angstrom": self.spec.rcut,
                    "species": list(self.species),
                },
                exclusive_exports=False,
            )
        if target == "cpu":
            src = _build_mlip_cpu_bridge(
                self.spec,
                dict(core_manifest),
                model_id=self.model_id,
                precision_mode=(
                    self.cpu_precision_mode if not export_c_abi else self.precision_mode
                ),
                species=self.species,
                weights_sha256=weights_sha256,
                prefix=prefix,
                export_c_abi=export_c_abi,
            )
            return AbiBridgeOutput(
                source=src,
                exported_symbols=_LAMMPS_EXPORTED_SYMBOLS if export_c_abi else (),
                include_dirs=(abi_inc,),
                manifest_extra=(
                    {
                        "format": "gqc-mlip-cpu-v1",
                        "target": "cpu",
                        "model_id": self.model_id,
                        "architecture": self.spec.architecture,
                        "precision_mode": self.precision_mode,
                        "rcut_angstrom": self.spec.rcut,
                        "species": list(self.species),
                    }
                    if export_c_abi
                    else {}
                ),
                exclusive_exports=False,
            )
        raise ValueError(f"MlipLammpsAbiBridge does not emit for target={target!r}")

    def emit_universal_dispatcher(
        self,
        *,
        cpu_manifest: Mapping[str, typing.Any],
        cuda_manifest: Mapping[str, typing.Any],
        cpu_prefix: str,
        payload_prefix: str,
        weights_sha256: str,
    ) -> AbiBridgeOutput | None:
        from .cuda_export import _resolve_mlip_cuda_include_dir
        from .universal_export import _build_universal_dispatcher_cpp

        _ = (cpu_manifest, payload_prefix)
        abi_inc = _resolve_mlip_cuda_include_dir()
        src = _build_universal_dispatcher_cpp(
            self.spec,
            dict(cuda_manifest),
            model_id=self.model_id,
            precision_mode=self.precision_mode,
            species=self.species,
            weights_sha256=weights_sha256,
            prefix=cpu_prefix,
        )
        return AbiBridgeOutput(
            source=src,
            exported_symbols=_LAMMPS_EXPORTED_SYMBOLS,
            include_dirs=(abi_inc,),
            manifest_extra={
                "format": "gqc-mlip-universal-v1",
                "target": "both",
                "model_id": self.model_id,
                "architecture": self.spec.architecture,
                "precision_mode": self.precision_mode,
                "cpu_precision_mode": self.cpu_precision_mode,
                "rcut_angstrom": self.spec.rcut,
                "species": list(self.species),
            },
            exclusive_exports=self.exclusive_exports,
        )


def lammps_abi_bridge(
    spec: MlipModelSpec,
    *,
    model_id: str,
    species: Sequence[str] | None = None,
    precision_mode: str = "fp32",
    cpu_precision_mode: str | None = None,
    supports_verlet_skin_reuse: bool = False,
    exclusive_exports: bool = False,
) -> MlipLammpsAbiBridge:
    """Create a composable ``mlip_cuda.h`` :class:`AbiBridge` for :func:`generative_compiler.export_program`."""
    active_species = tuple(species) if species is not None else tuple(spec.type_map)
    resolved_cpu_prec = (
        cpu_precision_mode
        if cpu_precision_mode is not None
        else ("fp64" if precision_mode == "fp64" else "fp32")
    )
    return MlipLammpsAbiBridge(
        spec=spec,
        model_id=model_id,
        species=active_species,
        precision_mode=precision_mode,
        cpu_precision_mode=resolved_cpu_prec,
        supports_verlet_skin_reuse=supports_verlet_skin_reuse,
        exclusive_exports=exclusive_exports,
    )


@dataclass(frozen=True, slots=True)
class MlipMolecularAbiBridge:
    """Browser/molecular coordinate ``mlip_*`` or ``mlip_hvp_*`` C ABI plugin."""

    spec: MlipModelSpec
    kind: typing.Literal["ef", "hvp"] = "ef"
    exclusive_exports: bool = True

    @property
    def name(self) -> str:
        return f"mlip_molecular_{self.kind}_abi"

    def validate(self, program: DynamicProgram, target: ExportTarget) -> None:
        if target not in ("cpu", "wasm", "wasm_mt", "webgpu"):
            raise ValueError(
                f"MlipMolecularAbiBridge supports 'cpu', 'wasm', 'wasm_mt', 'webgpu', got {target!r}"
            )
        if self.kind == "ef":
            input_names = {
                nd.attrs["name"] for nd in program.program.nodes if nd.op == "input"
            }
            output_names = set(program.program.outputs)
            if (
                "coords" not in input_names
                or "atype" not in input_names
                or "forces" not in output_names
            ):
                raise ValueError(
                    "MlipMolecularAbiBridge requires a coordinate-based trace with inputs "
                    "'coords' and 'atype' and output 'forces' (use lammps_abi_bridge "
                    "for edge_vec/edge_grad traces from trace_edge_mlip)"
                )

    def emit(
        self,
        *,
        target: typing.Literal["cpu", "cuda", "wasm"],
        core_manifest: Mapping[str, typing.Any],
        prefix: str,
        weights_sha256: str,
        export_c_abi: bool = True,
    ) -> AbiBridgeOutput:
        from .wasm_export import (
            _build_molecular_bridge_cpp,
            _build_molecular_hvp_bridge_cpp,
        )

        _ = (target, weights_sha256, export_c_abi)
        if self.kind == "hvp":
            src = _build_molecular_hvp_bridge_cpp(
                self.spec, core_manifest, prefix=prefix
            )
            syms = _MOLECULAR_HVP_WASM_SYMBOLS
        else:
            src = _build_molecular_bridge_cpp(self.spec, core_manifest, prefix=prefix)
            syms = _MOLECULAR_EF_WASM_SYMBOLS
        return AbiBridgeOutput(
            source=src,
            exported_symbols=syms,
            exclusive_exports=self.exclusive_exports,
        )

    def emit_universal_dispatcher(
        self,
        *,
        cpu_manifest: Mapping[str, typing.Any],
        cuda_manifest: Mapping[str, typing.Any],
        cpu_prefix: str,
        payload_prefix: str,
        weights_sha256: str,
    ) -> AbiBridgeOutput | None:
        return None


def molecular_abi_bridge(
    spec: MlipModelSpec,
    *,
    kind: typing.Literal["ef", "hvp"] = "ef",
    exclusive_exports: bool = True,
) -> MlipMolecularAbiBridge:
    """Create a composable coordinate ``mlip_*`` :class:`AbiBridge` for :func:`generative_compiler.export_program`."""
    return MlipMolecularAbiBridge(
        spec=spec, kind=kind, exclusive_exports=exclusive_exports
    )


__all__ = [
    "MlipLammpsAbiBridge",
    "MlipMolecularAbiBridge",
    "lammps_abi_bridge",
    "molecular_abi_bridge",
]
