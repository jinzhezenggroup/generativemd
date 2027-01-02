"""Ahead-of-Time potential compilation, disk caching, and composable PotentialBundle API."""

from __future__ import annotations

import enum
import functools
import hashlib
import importlib
import inspect
import json
import os
import shutil
import site
import struct
import subprocess
import sys
import sysconfig
import types
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, overload

from ..potentials import POTENTIAL_MODULES

_KNOWN_FRONTENDS = frozenset(POTENTIAL_MODULES)
# Bump whenever compiled bundle cache-key semantics or artifact ABI expectations change
# so pre-existing cached `.so` bundles from older schemas are never silently reused.
_BUNDLE_CACHE_SCHEMA_VERSION = "v2"

# PyTorch nn.Module internal bookkeeping attributes that do not affect inference math.
_TORCH_MODULE_IGNORED_ATTRS = frozenset(
    {
        "_parameters",
        "_buffers",
        "_modules",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_non_persistent_buffers_set",
        "_is_full_backward_hook",
        "_compiled_call_impl",
        "_call_impl",
        "_version",
        "training",
        "dump_patches",
    }
)


class _UnfingerprintableTargetError(TypeError):
    """Raised when a model or callable contains opaque state that cannot be reliably cached."""


def _compiler_compat_version() -> str:
    """Return a compatibility tag combining GenerativeMD and Generative Compiler versions."""
    try:
        from .. import __version__ as gmd_ver
    except ImportError:
        gmd_ver = "unknown"
    try:
        import generative_compiler

        gc_ver = str(getattr(generative_compiler, "__version__", "unknown"))
    except ImportError:
        gc_ver = "none"
    return f"gmd={gmd_ver}|gc={gc_ver}"


def _is_torch_module(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    nn_mod = getattr(torch_mod, "nn", None)
    mod_cls = getattr(nn_mod, "Module", None)
    return mod_cls is not None and isinstance(obj, mod_cls)


def _is_torch_tensor(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    tensor_cls = getattr(torch_mod, "Tensor", None)
    return tensor_cls is not None and isinstance(obj, tensor_cls)


def _is_torch_value_token(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    token_types = tuple(
        t
        for name in ("dtype", "device", "layout", "memory_format")
        if isinstance((t := getattr(torch_mod, name, None)), type)
    )
    return bool(token_types) and isinstance(obj, token_types)


def _update_code_fingerprint(
    h: hashlib._Hash,
    code: types.CodeType,
    seen: dict[int, int],
) -> None:
    h.update(b"CODE:")
    h.update(code.co_code)
    _update_fingerprint(h, code.co_consts, seen)
    _update_fingerprint(h, code.co_names, seen)
    _update_fingerprint(h, code.co_varnames, seen)
    _update_fingerprint(h, code.co_freevars, seen)
    h.update(
        struct.pack(
            "!iiii",
            code.co_argcount,
            code.co_posonlyargcount,
            code.co_kwonlyargcount,
            code.co_flags,
        )
    )


def _update_fingerprint(
    h: hashlib._Hash,
    obj: Any,
    seen: dict[int, int],
) -> None:
    """Deterministically hash a model, callable, or static configuration object.

    Raises ``_UnfingerprintableTargetError`` if an object contains opaque Python state
    whose computation cannot be safely determined for disk-cache reuse.
    """
    import numpy as np

    if obj is None:
        h.update(b"NONE;")
        return
    if obj is Ellipsis:
        h.update(b"ELLIPSIS;")
        return
    if obj is NotImplemented:
        h.update(b"NOTIMPL;")
        return
    if isinstance(obj, bool):
        h.update(b"BOOL:1;" if obj else b"BOOL:0;")
        return
    if isinstance(obj, int):
        h.update(f"INT:{obj};".encode())
        return
    if isinstance(obj, float):
        h.update(b"FLT:")
        h.update(struct.pack("!d", obj))
        return
    if isinstance(obj, complex):
        h.update(b"CPLX:")
        h.update(struct.pack("!dd", obj.real, obj.imag))
        return
    if isinstance(obj, str):
        b = obj.encode("utf-8")
        h.update(f"STR:{len(b)}:".encode())
        h.update(b)
        return
    if isinstance(obj, (bytes, bytearray, memoryview)):
        b = bytes(obj)
        h.update(f"BYTES:{len(b)}:".encode())
        h.update(b)
        return
    if isinstance(obj, Path):
        b = str(obj).encode("utf-8")
        h.update(f"PATH:{len(b)}:".encode())
        h.update(b)
        return
    if isinstance(obj, slice):
        h.update(b"SLICE:")
        _update_fingerprint(h, (obj.start, obj.stop, obj.step), seen)
        return
    if isinstance(obj, range):
        h.update(f"RANGE:{obj.start}:{obj.stop}:{obj.step};".encode())
        return
    if isinstance(obj, enum.Enum):
        h.update(
            f"ENUM:{type(obj).__module__}.{type(obj).__qualname__}:{obj.name}:".encode()
        )
        _update_fingerprint(h, obj.value, seen)
        return
    if isinstance(obj, types.ModuleType):
        h.update(f"MOD:{obj.__name__};".encode())
        return
    if isinstance(obj, type):
        h.update(f"TYPE:{obj.__module__}.{obj.__qualname__};".encode())
        return
    if isinstance(obj, types.CodeType):
        _update_code_fingerprint(h, obj, seen)
        return
    if _is_torch_value_token(obj):
        h.update(f"TORCHTOK:{type(obj).__qualname__}:{obj!r};".encode())
        return
    if isinstance(obj, np.generic):
        arr = np.asarray(obj)
        h.update(f"NPSC:{arr.dtype.str}:".encode())
        h.update(arr.tobytes())
        return

    obj_id = id(obj)
    if obj_id in seen:
        h.update(f"CYCLE:{seen[obj_id]};".encode())
        return
    # Track only active ancestors on the recursion stack so GC'd temporaries never alias
    # later objects via Python's memory-address reuse.
    seen[obj_id] = len(seen)
    try:
        if _is_torch_tensor(obj):
            arr = np.ascontiguousarray(obj.detach().cpu().numpy())
            h.update(f"TTENSOR:{arr.shape}:{arr.dtype.str}:".encode())
            h.update(arr.tobytes())
            return
        if isinstance(obj, np.ndarray):
            if obj.dtype == object:
                h.update(f"NPARR_OBJ:{obj.shape}:".encode())
                for item in obj.flat:
                    _update_fingerprint(h, item, seen)
                return
            arr = np.ascontiguousarray(obj)
            h.update(f"NPARR:{arr.shape}:{arr.dtype.str}:".encode())
            h.update(arr.tobytes())
            return
        if (
            hasattr(obj, "__jax_array__")
            or type(obj).__module__.startswith(("jax.", "jaxlib."))
        ) and (hasattr(obj, "__array__") or hasattr(obj, "__jax_array__")):
            arr = np.ascontiguousarray(np.asarray(obj))
            h.update(f"JAXARR:{arr.shape}:{arr.dtype.str}:".encode())
            h.update(arr.tobytes())
            return
        if (
            type(obj).__module__ == "torch.fx.graph"
            and type(obj).__qualname__ == "Graph"
        ):
            h.update(f"FXGRAPH:{obj};".encode())
            return
        if isinstance(obj, tuple):
            # Use tuple.__len__ / tuple.__iter__ so subclasses like e3nn.o3.Irrep (which override
            # __len__ to raise NotImplementedError) still hash deterministically.
            h.update(
                f"TUPLE:{type(obj).__module__}.{type(obj).__qualname__}:{tuple.__len__(obj)}:".encode()
            )
            for item in tuple.__iter__(obj):
                _update_fingerprint(h, item, seen)
            return
        if isinstance(obj, list):
            h.update(f"LIST:{len(obj)}:".encode())
            for item in obj:
                _update_fingerprint(h, item, seen)
            return
        if isinstance(obj, (set, frozenset)):
            tag = "FSET" if isinstance(obj, frozenset) else "SET"
            sub_digests = []
            for item in obj:
                sh = hashlib.sha256()
                _update_fingerprint(sh, item, dict(seen))
                sub_digests.append(sh.digest())
            sub_digests.sort()
            h.update(f"{tag}:{len(sub_digests)}:".encode())
            for d in sub_digests:
                h.update(d)
            return
        if isinstance(obj, Mapping):
            entries = []
            for k, v in obj.items():
                kh = hashlib.sha256()
                _update_fingerprint(kh, k, dict(seen))
                entries.append((kh.digest(), k, v))
            entries.sort(key=lambda item: item[0])
            h.update(
                f"MAP:{type(obj).__module__}.{type(obj).__qualname__}:{len(entries)}:".encode()
            )
            for kd, _k, v in entries:
                h.update(kd)
                _update_fingerprint(h, v, seen)
            return
        if isinstance(obj, functools.partial):
            h.update(b"PARTIAL:")
            _update_fingerprint(h, obj.func, seen)
            _update_fingerprint(h, obj.args, seen)
            _update_fingerprint(h, obj.keywords or {}, seen)
            return
        if isinstance(obj, types.MethodType):
            h.update(b"METHOD:")
            _update_fingerprint(h, obj.__func__, seen)
            _update_fingerprint(h, obj.__self__, seen)
            return
        if isinstance(obj, (types.BuiltinFunctionType, types.BuiltinMethodType)):
            h.update(
                f"BUILTIN:{getattr(obj, '__module__', '')}.{getattr(obj, '__qualname__', obj.__name__)};".encode()
            )
            self_obj = getattr(obj, "__self__", None)
            if self_obj is not None and not isinstance(self_obj, types.ModuleType):
                _update_fingerprint(h, self_obj, seen)
            return
        if isinstance(obj, types.FunctionType):
            h.update(f"FN:{obj.__module__}.{obj.__qualname__}:".encode())
            _update_code_fingerprint(h, obj.__code__, seen)
            _update_fingerprint(h, obj.__defaults__, seen)
            _update_fingerprint(h, obj.__kwdefaults__, seen)
            closure = obj.__closure__ or ()
            h.update(f"CLOS:{len(closure)}:".encode())
            for cell in closure:
                try:
                    _update_fingerprint(h, cell.cell_contents, seen)
                except ValueError:
                    h.update(b"EMPTYCELL;")
            # Hash referenced global constants/functions visible to this function body.
            globs = obj.__globals__
            for name in sorted(set(obj.__code__.co_names)):
                if name in globs:
                    gval = globs[name]
                    if gval is obj:
                        h.update(f"GSELF:{name};".encode())
                    elif isinstance(gval, (types.ModuleType, type)):
                        h.update(f"GNAME:{name}:".encode())
                        _update_fingerprint(h, gval, seen)
                    elif isinstance(
                        gval,
                        (
                            bool,
                            int,
                            float,
                            complex,
                            str,
                            bytes,
                            tuple,
                            frozenset,
                            np.ndarray,
                            np.generic,
                            types.FunctionType,
                            types.BuiltinFunctionType,
                        ),
                    ) or _is_torch_tensor(gval):
                        h.update(f"GVAL:{name}:".encode())
                        _update_fingerprint(h, gval, seen)
            return
        if _is_torch_module(obj):
            cls = type(obj)
            h.update(f"TMOD:{cls.__module__}.{cls.__qualname__}:".encode())
            # Include the effective forward computation (both class method and any instance override).
            fwd = getattr(cls, "forward", None)
            if fwd is not None:
                _update_fingerprint(h, fwd, seen)
            if hasattr(obj, "graph"):
                h.update(f"FXGRAPH:{obj.graph};".encode())
            # Hash parameters, buffers, and child modules deterministically by key.
            params_dict = getattr(obj, "_parameters", {})
            h.update(f"TPARAMS:{len(params_dict)}:".encode())
            for k in sorted(params_dict):
                h.update(f"P:{k}:".encode())
                _update_fingerprint(h, params_dict[k], seen)
            buffers_dict = getattr(obj, "_buffers", {})
            h.update(f"TBUFS:{len(buffers_dict)}:".encode())
            for k in sorted(buffers_dict):
                h.update(f"B:{k}:".encode())
                _update_fingerprint(h, buffers_dict[k], seen)
            mods_dict = getattr(obj, "_modules", {})
            h.update(f"TMODS:{len(mods_dict)}:".encode())
            for k in sorted(mods_dict):
                h.update(f"M:{k}:".encode())
                _update_fingerprint(h, mods_dict[k], seen)
            # Hash all remaining Python attributes (e.g. `self.scale`, cutoffs, activation functions,
            # static hyperparameters, or instance-overridden `forward`).
            extra_keys = sorted(
                k for k in obj.__dict__ if k not in _TORCH_MODULE_IGNORED_ATTRS
            )
            h.update(f"TATTRS:{len(extra_keys)}:".encode())
            for k in extra_keys:
                h.update(f"A:{k}:".encode())
                _update_fingerprint(h, obj.__dict__[k], seen)
            return
        if is_dataclass(obj) and not isinstance(obj, type):
            cls = type(obj)
            h.update(f"DCLS:{cls.__module__}.{cls.__qualname__}:".encode())
            for meth_name in ("__call__", "setup"):
                meth = getattr(cls, meth_name, None)
                if isinstance(meth, types.FunctionType):
                    h.update(f"DMETH:{meth_name}:".encode())
                    _update_fingerprint(h, meth, seen)
            for f in fields(obj):
                # Skip Flax runtime-only internal scope/parent pointers when unset.
                if f.name in ("parent", "scope") and getattr(obj, f.name, None) is None:
                    continue
                h.update(f"DF:{f.name}:".encode())
                _update_fingerprint(h, getattr(obj, f.name), seen)
            return

        raise _UnfingerprintableTargetError(
            f"Cannot reliably fingerprint object of type {type(obj).__module__}.{type(obj).__qualname__}"
        )
    finally:
        seen.pop(obj_id, None)


def detect_cuda_arch() -> str:
    """Auto-detect local GPU SM compute capability (e.g. ``'120'`` for RTX 5090)."""
    env_arch = os.environ.get("GMD_CUDA_ARCH")
    if env_arch:
        return env_arch.removeprefix("sm_")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        first = out.splitlines()[0].strip()
        if "." in first:
            maj, minr = first.split(".", 1)
            return f"{int(maj)}{int(minr)}"
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return "120"


@dataclass(frozen=True)
class QMMMConfig:
    """Native QM/MM electrostatic-embedding configuration (APCE periodic PBC or open boundary).

    External native QM engines (`libxtbloom.so` and `libgenerativeqc.so`) are loaded lazily via
    `dlopen` inside `libgmd_core.so`, preserving zero hard link dependencies.
    """

    engine: str = "xtbloom"
    qm_atoms: tuple[int, ...] = ()
    qm_atomic_numbers: tuple[int, ...] = ()
    method: str = "gfn2-xtb"
    basis: str = ""
    aux_basis: str = ""
    df_mode: str = "none"
    precision: str = "fp64"
    initial_guess: str = "core"
    backend: str = "auto"
    device_id: int = 0
    lib_path: str = ""
    charge: int = 0
    multiplicity: int = 1
    etemp_k: float = 300.0
    max_iterations: int = 0
    energy_tol: float = 0.0
    density_tol: float = 0.0
    mm_hardness: float = 0.0
    cutoff_ang: float = -1.0
    periodic: bool = True
    image_alpha: float = -1.0
    image_kmax: tuple[int, int, int] = (8, 8, 8)
    image_ksqmax: int = 64
    link_qm_atoms: tuple[int, ...] = ()
    link_mm_atoms: tuple[int, ...] = ()
    link_atomic_number: int = 1
    link_use_scale: bool = False
    link_distance: float = 1.09
    link_scale: float = 0.723


@dataclass(frozen=True)
class PotentialBundle:
    """Compiled potential bundle(s), optional QM/MM embedding, and topology flag for ``gmd.Simulation``.

    Supports full hybrid-potential composition on GPU:
      - **Additive overlay (``hybrid/overlay``)**: ``pot_mlip + pot_d3 + pot_zbl + gmd.potential("topology")``
      - **Weighted linear / alchemical mixing**: ``(1.0 - lam) * pot_a + lam * pot_b``
      - **Species-region & atom-subset ``pair_style hybrid`` / ONIOM ML-MM**:
        ``pot_si.on_species(["Si"]) + pot_wat.on_species(["O", "H"]) + pot_cross``
        or ``pot_mm + pot_mlip.on_atoms(qm_idx) - pot_mm_sub.on_atoms(qm_idx)``
      - **Native periodic QM/MM + DPRc**:
        ``gmd.qmmm(engine="xtbloom", qm_atoms=qm_idx, ...) + pot_dprc.dprc(qm_idx, env_cutoff_ang=6.0)``
    """

    so_paths: tuple[Path, ...] = ()
    weights_paths: tuple[Path | None, ...] = ()
    scales: tuple[float, ...] = ()
    active_species: tuple[tuple[str, ...] | None, ...] = ()
    active_atoms: tuple[tuple[int, ...] | None, ...] = ()
    dprc_modes: tuple[bool, ...] = ()
    dprc_env_cutoffs: tuple[float, ...] = ()
    dprc_atom_types: tuple[tuple[int, ...] | None, ...] = ()
    qmmm: QMMMConfig | None = None
    include_topology: bool = True
    skin_ang: float = 1.0

    @property
    def so_path(self) -> Path | None:
        return self.so_paths[0] if self.so_paths else None

    def resolved_scales(self) -> tuple[float, ...]:
        return (
            self.scales
            if len(self.scales) == len(self.so_paths)
            else (1.0,) * len(self.so_paths)
        )

    def resolved_active_species(self) -> tuple[tuple[str, ...] | None, ...]:
        return (
            self.active_species
            if len(self.active_species) == len(self.so_paths)
            else (None,) * len(self.so_paths)
        )

    def resolved_active_atoms(self) -> tuple[tuple[int, ...] | None, ...]:
        return (
            self.active_atoms
            if len(self.active_atoms) == len(self.so_paths)
            else (None,) * len(self.so_paths)
        )

    def resolved_dprc_modes(self) -> tuple[bool, ...]:
        return (
            self.dprc_modes
            if len(self.dprc_modes) == len(self.so_paths)
            else (False,) * len(self.so_paths)
        )

    def resolved_dprc_env_cutoffs(self) -> tuple[float, ...]:
        return (
            self.dprc_env_cutoffs
            if len(self.dprc_env_cutoffs) == len(self.so_paths)
            else (0.0,) * len(self.so_paths)
        )

    def resolved_dprc_atom_types(self) -> tuple[tuple[int, ...] | None, ...]:
        return (
            self.dprc_atom_types
            if len(self.dprc_atom_types) == len(self.so_paths)
            else (None,) * len(self.so_paths)
        )

    def _validate_spatial_dd(self) -> None:
        """Reject terms that the spatial DD model loaders would silently discard."""
        if self.qmmm is not None:
            raise ValueError(
                "Spatial domain decomposition does not support QM/MM embedding"
            )
        if any(scale != 1.0 for scale in self.resolved_scales()):
            raise ValueError("Spatial domain decomposition requires unit model scale")
        if any(self.resolved_dprc_modes()):
            raise ValueError("Spatial domain decomposition does not support DPRc")
        if any(atoms is not None for atoms in self.resolved_active_atoms()):
            raise ValueError(
                "Spatial domain decomposition does not support atom subsets"
            )
        if any(species is not None for species in self.resolved_active_species()):
            raise ValueError(
                "Spatial domain decomposition does not support species subsets"
            )

    def dprc(
        self,
        center_atoms: list[int] | tuple[int, ...],
        *,
        env_cutoff_ang: float = 6.0,
        atom_types: list[int] | tuple[int, ...] | None = None,
    ) -> PotentialBundle:
        """Configure compiled sub-model(s) as dynamic DPRc halo potentials around ``center_atoms``.

        At every MD step, extracts ``center_atoms`` plus all MM atoms (with ``atom_types[i] >= 0``)
        within ``env_cutoff_ang`` minimum-image distance, evaluates the AOT CUDA MLIP on the compact
        unwrapped cluster, and scatters forces back to the full periodic system.
        """
        c_tuple = tuple(int(i) for i in center_atoms)
        if not c_tuple:
            raise ValueError("dprc(...) requires at least one center atom index")
        t_tuple = tuple(int(t) for t in atom_types) if atom_types is not None else None
        n = len(self.so_paths)
        return PotentialBundle(
            so_paths=self.so_paths,
            weights_paths=self.weights_paths,
            scales=self.resolved_scales(),
            active_species=(None,) * n,
            active_atoms=(c_tuple,) * n,
            dprc_modes=(True,) * n,
            dprc_env_cutoffs=(float(env_cutoff_ang),) * n,
            dprc_atom_types=(t_tuple,) * n,
            qmmm=self.qmmm,
            include_topology=self.include_topology,
            skin_ang=self.skin_ang,
        )

    def on_species(self, species: str | list[str] | tuple[str, ...]) -> PotentialBundle:
        """Restrict all compiled sub-models in this bundle to atoms matching ``species``."""
        sp_tuple = (
            (species,) if isinstance(species, str) else tuple(str(s) for s in species)
        )
        if not sp_tuple:
            raise ValueError("on_species(...) requires at least one element symbol")
        return PotentialBundle(
            so_paths=self.so_paths,
            weights_paths=self.weights_paths,
            scales=self.resolved_scales(),
            active_species=(sp_tuple,) * len(self.so_paths),
            active_atoms=(None,) * len(self.so_paths),
            dprc_modes=(False,) * len(self.so_paths),
            dprc_env_cutoffs=(0.0,) * len(self.so_paths),
            dprc_atom_types=(None,) * len(self.so_paths),
            qmmm=self.qmmm,
            include_topology=self.include_topology,
            skin_ang=self.skin_ang,
        )

    def on_atoms(self, indices: list[int] | tuple[int, ...]) -> PotentialBundle:
        """Restrict all compiled sub-models in this bundle to explicit 0-based atom ``indices``."""
        idx_tuple = tuple(int(i) for i in indices)
        if not idx_tuple:
            raise ValueError("on_atoms(...) requires at least one atom index")
        return PotentialBundle(
            so_paths=self.so_paths,
            weights_paths=self.weights_paths,
            scales=self.resolved_scales(),
            active_species=(None,) * len(self.so_paths),
            active_atoms=(idx_tuple,) * len(self.so_paths),
            dprc_modes=(False,) * len(self.so_paths),
            dprc_env_cutoffs=(0.0,) * len(self.so_paths),
            dprc_atom_types=(None,) * len(self.so_paths),
            qmmm=self.qmmm,
            include_topology=self.include_topology,
            skin_ang=self.skin_ang,
        )

    def __mul__(self, factor: float) -> PotentialBundle:
        if not isinstance(factor, (int, float)):
            return NotImplemented
        f = float(factor)
        if self.qmmm is not None and f != 1.0:
            raise ValueError(
                "Scaling or subtracting a PotentialBundle with an attached QM/MM engine is not "
                "supported (only unit scale 1.0 is allowed)"
            )
        return PotentialBundle(
            so_paths=self.so_paths,
            weights_paths=self.weights_paths,
            scales=tuple(s * f for s in self.resolved_scales()),
            active_species=self.resolved_active_species(),
            active_atoms=self.resolved_active_atoms(),
            dprc_modes=self.resolved_dprc_modes(),
            dprc_env_cutoffs=self.resolved_dprc_env_cutoffs(),
            dprc_atom_types=self.resolved_dprc_atom_types(),
            qmmm=self.qmmm,
            include_topology=self.include_topology,
            skin_ang=self.skin_ang,
        )

    def __rmul__(self, factor: float) -> PotentialBundle:
        return self.__mul__(factor)

    def __neg__(self) -> PotentialBundle:
        return self.__mul__(-1.0)

    def __add__(self, other: PotentialBundle) -> PotentialBundle:
        if not isinstance(other, PotentialBundle):
            return NotImplemented
        if self.qmmm is not None and other.qmmm is not None:
            raise ValueError(
                "Cannot combine two PotentialBundles that both specify a QM/MM engine"
            )
        return PotentialBundle(
            so_paths=self.so_paths + other.so_paths,
            weights_paths=self.weights_paths + other.weights_paths,
            scales=self.resolved_scales() + other.resolved_scales(),
            active_species=self.resolved_active_species()
            + other.resolved_active_species(),
            active_atoms=self.resolved_active_atoms() + other.resolved_active_atoms(),
            dprc_modes=self.resolved_dprc_modes() + other.resolved_dprc_modes(),
            dprc_env_cutoffs=self.resolved_dprc_env_cutoffs()
            + other.resolved_dprc_env_cutoffs(),
            dprc_atom_types=self.resolved_dprc_atom_types()
            + other.resolved_dprc_atom_types(),
            qmmm=self.qmmm if self.qmmm is not None else other.qmmm,
            include_topology=self.include_topology or other.include_topology,
            skin_ang=max(self.skin_ang, other.skin_ang),
        )

    def __sub__(self, other: PotentialBundle) -> PotentialBundle:
        if not isinstance(other, PotentialBundle):
            return NotImplemented
        return self + (-other)


def qmmm(
    *,
    engine: str = "xtbloom",
    qm_atoms: list[int] | tuple[int, ...],
    qm_atomic_numbers: list[int] | tuple[int, ...],
    method: str = "gfn2-xtb",
    basis: str = "",
    aux_basis: str = "",
    df_mode: str = "none",
    precision: str = "fp64",
    initial_guess: str = "core",
    backend: str = "auto",
    device_id: int = 0,
    lib_path: str | Path = "",
    charge: int = 0,
    multiplicity: int = 1,
    etemp_k: float = 300.0,
    max_iterations: int = 0,
    energy_tol: float = 0.0,
    density_tol: float = 0.0,
    mm_hardness: float = 0.0,
    cutoff_ang: float = -1.0,
    periodic: bool = True,
    image_alpha: float = -1.0,
    image_kmax: tuple[int, int, int] = (8, 8, 8),
    image_ksqmax: int = 64,
    link_qm_atoms: list[int] | tuple[int, ...] = (),
    link_mm_atoms: list[int] | tuple[int, ...] = (),
    link_atomic_number: int = 1,
    link_use_scale: bool = False,
    link_distance: float = 1.09,
    link_scale: float = 0.723,
    include_topology: bool = True,
    skin: float = 1.0,
) -> PotentialBundle:
    """Create a composable ``PotentialBundle`` with native QM/MM electrostatic embedding."""
    qa = tuple(int(i) for i in qm_atoms)
    qz = tuple(int(z) for z in qm_atomic_numbers)
    if not qa:
        raise ValueError("qmmm() requires at least one atom in qm_atoms")
    if len(qa) != len(qz):
        raise ValueError(
            f"qmmm() length mismatch: len(qm_atoms)={len(qa)} != len(qm_atomic_numbers)={len(qz)}"
        )
    lq = tuple(int(i) for i in link_qm_atoms)
    lm = tuple(int(i) for i in link_mm_atoms)
    if len(lq) != len(lm):
        raise ValueError(
            f"qmmm() length mismatch: len(link_qm_atoms)={len(lq)} != len(link_mm_atoms)={len(lm)}"
        )
    kmax_t = tuple(int(k) for k in image_kmax)
    if len(kmax_t) != 3:
        raise ValueError(f"qmmm() requires 3 entries in image_kmax, got {len(kmax_t)}")
    cfg = QMMMConfig(
        engine=str(engine),
        qm_atoms=qa,
        qm_atomic_numbers=qz,
        method=str(method),
        basis=str(basis),
        aux_basis=str(aux_basis),
        df_mode=str(df_mode),
        precision=str(precision),
        initial_guess=str(initial_guess),
        backend=str(backend),
        device_id=int(device_id),
        lib_path=str(lib_path) if lib_path else "",
        charge=int(charge),
        multiplicity=int(multiplicity),
        etemp_k=float(etemp_k),
        max_iterations=int(max_iterations),
        energy_tol=float(energy_tol),
        density_tol=float(density_tol),
        mm_hardness=float(mm_hardness),
        cutoff_ang=float(cutoff_ang),
        periodic=bool(periodic),
        image_alpha=float(image_alpha),
        image_kmax=(kmax_t[0], kmax_t[1], kmax_t[2]),
        image_ksqmax=int(image_ksqmax),
        link_qm_atoms=lq,
        link_mm_atoms=lm,
        link_atomic_number=int(link_atomic_number),
        link_use_scale=bool(link_use_scale),
        link_distance=float(link_distance),
        link_scale=float(link_scale),
    )
    return PotentialBundle(
        qmmm=cfg, include_topology=bool(include_topology), skin_ang=float(skin)
    )


def hybrid(
    *potentials: PotentialBundle,
    include_topology: bool | None = None,
) -> PotentialBundle:
    """Combine multiple compiled/weighted/subset ``PotentialBundle`` instances into a hybrid potential."""
    if not potentials:
        raise ValueError("hybrid(...) requires at least one PotentialBundle")
    acc = potentials[0]
    for p in potentials[1:]:
        acc = acc + p
    if include_topology is not None:
        acc = PotentialBundle(
            so_paths=acc.so_paths,
            weights_paths=acc.weights_paths,
            scales=acc.resolved_scales(),
            active_species=acc.resolved_active_species(),
            active_atoms=acc.resolved_active_atoms(),
            dprc_modes=acc.resolved_dprc_modes(),
            dprc_env_cutoffs=acc.resolved_dprc_env_cutoffs(),
            dprc_atom_types=acc.resolved_dprc_atom_types(),
            qmmm=acc.qmmm,
            include_topology=bool(include_topology),
            skin_ang=acc.skin_ang,
        )
    return acc


def _infer_frontend(spec: str) -> tuple[str, str]:
    """Infer `(frontend, target_arg)` from a file path, `frontend:target` URI, or preset string."""
    if ":" in spec and not Path(spec).exists():
        fe, arg = spec.split(":", 1)
        if fe.lower() in _KNOWN_FRONTENDS:
            return fe.lower(), arg

    low = spec.lower()
    if low == "airebo":
        return "rebo", "airebo"
    if low in _KNOWN_FRONTENDS:
        default_presets = {
            "lj": "ar",
            "mie": "lj96_ar",
            "buckingham": "nacl",
            "morse": "cu",
            "yukawa": "colloid",
            "zbl": "si",
            "born_mayer_tt": "ar_sapt",
            "sw": "si",
            "eam": "cu",
            "eam_fs": "fe",
            "meam": "si",
            "vashishta": "sio2",
            "tersoff": "si",
            "rebo": "airebo",
            "reaxff": "cho",
            "dftd3": "pbe",
            "dftd4": "r2scan",
        }
        return low, default_presets.get(low, spec)

    p = Path(spec)
    suf = p.suffix.lower()
    if suf in (".pt", ".pth", ".pt2", ".pte", ".dp", ".pb", ".jax") or (
        suf == ".json" and "deepmd" in p.name.lower()
    ):
        return "deepmd", spec
    if suf == ".txt" or "nep" in p.name.lower():
        return "nep", spec
    if suf == ".sw":
        return "sw", spec
    if ".eam.fs" in p.name.lower():
        return "eam_fs", spec
    if ".eam" in p.name.lower():
        return "eam", spec
    if suf == ".tersoff":
        return "tersoff", spec
    if suf == ".vashishta":
        return "vashishta", spec
    if suf == ".reax" or p.name.lower().startswith("ffield.reax"):
        return "reaxff", spec
    raise ValueError(
        f"Cannot auto-infer potential frontend for {spec!r}; pass explicit `frontend=...` "
        f"(one of {sorted(_KNOWN_FRONTENDS)}), use `gmd.torch_potential(model)` / "
        "`gmd.jax_potential(fn)` for PyTorch/JAX models, or pass a precompiled `.so` bundle."
    )


VALID_CUDA_PRECISIONS: tuple[str, ...] = (
    "fp64",
    "fp32",
    "fp32_native",
    "tf32",
    "fp16",
    "fp16_fast",
    "bf16",
    "fp8",
)
VALID_CPU_PRECISIONS: tuple[str, ...] = ("fp64", "fp32")
VALID_COMPILE_TARGETS: tuple[str, ...] = ("cuda", "cpu", "both", "universal", "auto")


def _resolve_compile_target(target: str | None) -> str:
    """Resolve compilation backend target (``'cuda'``, ``'cpu'``, or ``'both'``)."""
    raw = (
        target
        if target is not None
        else (os.environ.get("GMD_COMPILE_TARGET") or "cuda")
    )
    t = str(raw).strip().lower()
    if t not in VALID_COMPILE_TARGETS:
        raise ValueError(
            f"Unsupported compilation target {raw!r}; expected one of {VALID_COMPILE_TARGETS}"
        )
    if t == "universal":
        return "both"
    if t == "auto":
        return "cuda" if shutil.which("nvcc") is not None else "cpu"
    return t


def _compiler_supports_fp64_cuda() -> bool | None:
    """Return True/False if ``generative-compiler`` supports ``gemm_precision='fp64'``, or None if not installed."""
    try:
        import generative_compiler.tensor.cuda_resident_dynamic_emit as emit_mod
    except ImportError:
        return None
    supported = getattr(emit_mod, "SUPPORTED_GEMM_PRECISIONS", None)
    if supported is not None:
        return "fp64" in supported
    try:
        src_lines = inspect.getsourcelines(emit_mod.emit_cuda_resident_dynamic_source)[
            0
        ][:40]
        header_src = "".join(src_lines)
    except (OSError, TypeError, AttributeError):
        return True
    # Older generative-compiler versions validate gemm_precision in the function header
    # against a tuple that omits 'fp64'.
    return '"fp64"' in header_src or "'fp64'" in header_src


def _validate_precision(
    precision: str,
    *,
    compile_target: str = "cuda",
    check_compiler_fp64: bool = True,
) -> str:
    """Normalize and validate ``precision`` before tracing or invoking ``nvcc`` / C++."""
    prec = str(precision).strip().lower()
    if compile_target == "cpu":
        if prec not in VALID_CPU_PRECISIONS:
            raise ValueError(
                f"Unsupported precision {precision!r} for target='cpu'; expected one of {VALID_CPU_PRECISIONS}"
            )
        return prec
    if prec not in VALID_CUDA_PRECISIONS:
        raise ValueError(
            f"Unsupported precision {precision!r}; expected one of {VALID_CUDA_PRECISIONS}"
        )
    if (
        prec == "fp64"
        and check_compiler_fp64
        and _compiler_supports_fp64_cuda() is False
    ):
        raise ValueError(
            "precision='fp64' is not supported by the installed `generative-compiler` "
            "version (cuda_resident_dynamic_emit does not yet accept gemm_precision='fp64'). "
            "Upgrade `generative-compiler` (`python -m pip install -U generative-compiler`) "
            "or use precision='fp32'."
        )
    return prec


def potential(
    spec: Any = None,
    *,
    frontend: str | None = None,
    species: list[str] | tuple[str, ...] | None = None,
    precision: str = "fp32",
    target: str | None = None,
    cuda_archs: tuple[str, ...] | list[str] | None = None,
    cache_dir: str | Path | None = None,
    weights_path: str | Path | None = None,
    skin: float = 1.0,
    include_topology: bool = True,
    force_recompile: bool = False,
    **frontend_kwargs: Any,
) -> PotentialBundle:
    """Load a precompiled ``.so`` potential or AOT-compile & disk-cache any potential.

    Dispatches automatically across all four potential input forms:

    - Precompiled bundle: ``gmd.potential("dpa4c_air_fp32.so")``
    - Unmodified PyTorch ``nn.Module`` (auto-dispatches to :func:`torch_potential`):
      ``gmd.potential(mace_model, precision="fp32")``
    - Unmodified Flax / JAX module (auto-dispatches to :func:`jax_potential`):
      ``gmd.potential(flax_mod, params=variables, rcut=5.0, species=["O", "H"])``
    - Native Array-API checkpoint or preset:
      ``gmd.potential("DPA4C-Air.pt", precision="fp32")`` / ``gmd.potential("si", frontend="sw")``
    - Pure AMBER / GROMACS molecular topology: ``gmd.potential("topology")`` (or ``None``)
    """
    if isinstance(spec, PotentialBundle):
        return spec

    # Auto-dispatch unmodified in-memory PyTorch nn.Module -> torch_potential(...)
    if spec is not None and not isinstance(spec, (str, Path)):
        if (
            hasattr(spec, "state_dict")
            and callable(spec.state_dict)
            and hasattr(spec, "forward")
        ):
            return torch_potential(
                spec,
                species=species,
                precision=precision,
                target=target,
                cuda_archs=cuda_archs,
                cache_dir=cache_dir,
                skin=skin,
                include_topology=include_topology,
                force_recompile=force_recompile,
                **frontend_kwargs,
            )
        if (
            hasattr(spec, "apply")
            and callable(spec.apply)
            and ("params" in frontend_kwargs or hasattr(spec, "params"))
        ):
            return jax_potential(
                spec,
                species=species,
                precision=precision,
                target=target,
                cuda_archs=cuda_archs,
                cache_dir=cache_dir,
                skin=skin,
                include_topology=include_topology,
                force_recompile=force_recompile,
                **frontend_kwargs,
            )

    if spec is None or str(spec).lower() in ("topology", "mm", "classical"):
        return PotentialBundle(
            so_paths=(),
            weights_paths=(),
            include_topology=True,
            skin_ang=float(skin),
        )

    spec_str = str(spec)
    p = Path(spec_str)
    if p.suffix.lower() == ".so":
        if not p.is_file():
            raise FileNotFoundError(
                f"Precompiled potential shared library not found: {p}"
            )
        wp = Path(weights_path).resolve() if weights_path is not None else None
        return PotentialBundle(
            so_paths=(p.resolve(),),
            weights_paths=(wp,),
            include_topology=include_topology,
            skin_ang=float(skin),
        )

    # Native 3-tier `.pt2` / `.pte` dispatch:
    #   Tier 1: `torch.export.save` ExportedProgram (`models/model.json`) -> zero-PyTorch
    #           `generative_compiler.pt2_export` -> standalone zero-LibTorch CPU/CUDA `.so`.
    #   Tier 2: DeePMD `pt_expt` (`extra/model.json` + optional AOTI) -> compiles via
    #           `deepmd.dpmodel` when `deepmd-kit` is installed (default `backend='auto'`),
    #           or runs directly via Tier 3 AOTI adapter when `deepmd-kit` is absent or
    #           `backend='aoti'` is requested.
    #   Tier 3: Pure AOTInductor (`data/aotinductor/model/*.wrapper.so`, e.g. `freeze_pt2.py`)
    #           -> lightweight cached C++17 AOTI adapter loading user `libtorch` via `dlopen`.
    fe_in = frontend.strip().lower() if frontend is not None else None
    if (
        p.suffix.lower() in (".pt2", ".pte")
        and p.is_file()
        and fe_in in (None, "deepmd", "pt2", "aoti")
    ):
        pt2_backend = str(frontend_kwargs.pop("backend", "auto")).strip().lower()
        if pt2_backend not in ("auto", "compiler", "aoti"):
            raise ValueError(
                f"Unsupported .pt2/.pte backend {pt2_backend!r}; expected 'auto', 'compiler', or 'aoti'"
            )
        libtorch_dir_arg = frontend_kwargs.pop("libtorch_dir", None)
        from ..potentials.mlip._pt2_aoti import build_aoti_pt2_bundle, inspect_pt2_file

        pt2_info = inspect_pt2_file(p)
        if fe_in == "aoti":
            pt2_backend = "aoti"

        # Tier 1: `torch.export.save` ExportedProgram (`models/model.json`) — zero PyTorch!
        if (
            pt2_info.has_exported_program
            and not pt2_info.has_deepmd_dpmodel
            and not (pt2_backend == "aoti" and pt2_info.has_aoti)
        ):
            if pt2_backend == "aoti":
                raise ValueError(
                    f"Archive {p} is a torch.export.save ExportedProgram (models/model.json) "
                    "without a compiled AOTInductor wrapper .so; use backend='auto' or 'compiler'."
                )
            compile_target = _resolve_compile_target(target)
            precision = _validate_precision(precision, compile_target=compile_target)
            archs = (
                ("cpu",)
                if compile_target == "cpu"
                else tuple(
                    str(a).removeprefix("sm_")
                    for a in (cuda_archs or (detect_cuda_arch(),))
                )
            )
            edge_dt = "float64" if precision == "fp64" else "float32"
            st = p.stat()
            file_sig = f"{p.resolve()}:{st.st_size}:{st.st_mtime_ns}"
            rcut_kw = frontend_kwargs.pop("rcut", None)
            custom_ops_kw = frontend_kwargs.pop("custom_op_handlers", None)
            if frontend_kwargs:
                raise TypeError(
                    f"Unexpected keyword argument(s) for .pt2/.pte ExportedProgram loading: "
                    f"{sorted(frontend_kwargs)}"
                )
            sp_tuple = tuple(species) if species is not None else None

            # Fingerprint custom_op_handlers so different handlers never collide in cache.
            custom_ops_sig: str | None = ""
            bypass_cache = False
            if custom_ops_kw is not None:
                h_ops = hashlib.sha256()
                try:
                    _update_fingerprint(h_ops, ("pt2_custom_ops", custom_ops_kw), {})
                    custom_ops_sig = h_ops.hexdigest()[:16]
                except _UnfingerprintableTargetError:
                    custom_ops_sig = None
                    bypass_cache = True

            def _trace_pt2_ep() -> tuple[Any, Any]:
                try:
                    pt2_mod = importlib.import_module("generative_compiler.pt2_export")
                    trace_pt2_edge_mlip = pt2_mod.trace_pt2_edge_mlip
                except ImportError as exc:
                    raise ImportError(
                        "Compiling a `torch.export.save` (.pt2/.pte) ExportedProgram requires a "
                        "newer `generative-compiler` with `generative_compiler.pt2_export` "
                        "(zero PyTorch required). Upgrade via `pip install -U generative-compiler`."
                    ) from exc
                return trace_pt2_edge_mlip(
                    p,
                    rcut=float(rcut_kw) if rcut_kw is not None else None,
                    species=sp_tuple,
                    edge_dtype=edge_dt,
                    custom_op_handlers=custom_ops_kw,
                )

            resolved_sp: tuple[str, ...]
            if sp_tuple is not None:
                resolved_sp = sp_tuple
            else:
                resolved_sp = ()
                if pt2_info.deepmd_metadata_entry is not None:
                    import zipfile

                    with zipfile.ZipFile(p, "r") as zf:
                        meta_d = json.loads(
                            zf.read(pt2_info.deepmd_metadata_entry).decode("utf-8")
                        )
                        raw_sp = meta_d.get("type_map") or meta_d.get("species") or ()
                        resolved_sp = tuple(str(s) for s in raw_sp)

            safe_tag = (
                "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in p.stem)
                or "pt2"
            )
            return _compile_or_load_cached_bundle(
                kind="pt2_export",
                tag=safe_tag,
                key_dict={
                    "frontend": "pt2_export_v1",
                    "target": file_sig,
                    "rcut": rcut_kw,
                    "species": resolved_sp,
                    "precision": precision,
                    "archs": archs,
                    "custom_ops": custom_ops_sig,
                },
                species=resolved_sp,
                precision=precision,
                compile_target=compile_target,
                archs=archs,
                cache_dir=cache_dir,
                skin=skin,
                include_topology=include_topology,
                force_recompile=force_recompile,
                trace_fn=_trace_pt2_ep,
                missing_compiler_msg=(
                    "AOT-compiling a .pt2/.pte ExportedProgram requires `generative-compiler` "
                    "(and `nvcc` for target='cuda', or a C++17 compiler for target='cpu')."
                ),
                bypass_cache=bypass_cache,
            )

        # Tier 3 (explicit `backend='aoti'`, or pure AOTI without `extra/model.json`,
        # or Tier 2 automatic fallback when `deepmd-kit` is not installed).
        use_aoti = False
        if pt2_backend == "aoti":
            use_aoti = True
        elif pt2_info.has_aoti and not pt2_info.has_deepmd_dpmodel:
            if pt2_backend == "compiler":
                raise ValueError(
                    f"Archive {p} is a pure AOTInductor (.pt2) package without embedded "
                    "`extra/model.json` or `models/model.json`. Pass `backend='auto'` or "
                    "`backend='aoti'` to execute it via GenerativeMD's AOTI adapter."
                )
            use_aoti = True
        elif (
            pt2_info.has_deepmd_dpmodel and pt2_info.has_aoti and pt2_backend == "auto"
        ):
            import importlib.util as _ilu

            if _ilu.find_spec("deepmd") is None:
                use_aoti = True

        if use_aoti:
            if frontend_kwargs:
                raise TypeError(
                    f"Unexpected keyword argument(s) for Pure AOTInductor .pt2 loading: "
                    f"{sorted(frontend_kwargs)}"
                )
            return build_aoti_pt2_bundle(
                p,
                target=target,
                species=tuple(species) if species is not None else None,
                cache_dir=cache_dir,
                libtorch_dir=libtorch_dir_arg,
                skin=skin,
                include_topology=include_topology,
                force_recompile=force_recompile,
            )

        # Tier 2 fallthrough to `deepmd` frontend: map explicit frontend='pt2' -> 'deepmd'.
        if fe_in == "pt2":
            frontend = "deepmd"

    if frontend is None:
        fe, src_target = _infer_frontend(spec_str)
    else:
        fe, src_target = frontend.lower(), spec_str

    compile_target = _resolve_compile_target(target)
    precision = _validate_precision(precision, compile_target=compile_target)
    archs = (
        ("cpu",)
        if compile_target == "cpu"
        else tuple(
            str(a).removeprefix("sm_") for a in (cuda_archs or (detect_cuda_arch(),))
        )
    )
    sp_tuple = tuple(species) if species is not None else None

    # Dual-cutoff ReaxFF fast path: split short-range many-body bond-order terms
    # (rcut = 5.0 A, ~8x fewer edges) from long-range 2-body shielded Morse E_vdW
    # (rcut = 10.0 A, CSR-spline BssInlineEdge zero-HBM fusion) automatically.
    # Each sub-model builds its own exact-rcut CELL_AUTO neighbor list on GPU.
    if fe == "reaxff" and bool(frontend_kwargs.get("split_vdw", True)):
        extra_reax = {k: v for k, v in frontend_kwargs.items() if k != "split_vdw"}
        from ..potentials.ff.reaxff import (
            _resolve_reaxff_params,
            load_and_trace_reaxff_bo,
            load_and_trace_reaxff_vdw,
        )

        _, resolved_sp, _ = _resolve_reaxff_params(src_target, sp_tuple)
        edge_dt = "float64" if precision == "fp64" else "float32"
        file_sig = str(src_target)
        tp = Path(file_sig)
        if tp.is_file():
            st = tp.stat()
            file_sig = f"{tp.resolve()}:{st.st_size}:{st.st_mtime_ns}"
        missing_msg = (
            "AOT-compiling ReaxFF requires `generative-compiler` (and `nvcc` for target='cuda', "
            "or a C++17 compiler for target='cpu')."
        )
        base_key = {
            "frontend": "reaxff_dual_v1",
            "target": file_sig,
            "compile_target": compile_target,
            "species": resolved_sp,
            "precision": precision,
            "archs": archs,
            "extra": {k: str(v) for k, v in sorted(extra_reax.items())},
        }
        bo_bundle = _compile_or_load_cached_bundle(
            kind="reaxff",
            tag="bo",
            key_dict={**base_key, "part": "bo"},
            species=resolved_sp,
            precision=precision,
            compile_target=compile_target,
            archs=archs,
            cache_dir=cache_dir,
            skin=skin,
            include_topology=include_topology,
            force_recompile=force_recompile,
            trace_fn=lambda: load_and_trace_reaxff_bo(
                src_target, species=resolved_sp, edge_dtype=edge_dt, **extra_reax
            ),
            missing_compiler_msg=missing_msg,
        )
        vdw_bundle = _compile_or_load_cached_bundle(
            kind="reaxff",
            tag="vdw",
            key_dict={**base_key, "part": "vdw"},
            species=resolved_sp,
            precision=precision,
            compile_target=compile_target,
            archs=archs,
            cache_dir=cache_dir,
            skin=skin,
            include_topology=False,
            force_recompile=force_recompile,
            trace_fn=lambda: load_and_trace_reaxff_vdw(
                src_target, species=resolved_sp, edge_dtype=edge_dt, **extra_reax
            ),
            missing_compiler_msg=missing_msg,
        )
        return bo_bundle + vdw_bundle

    # Dual-cutoff Vashishta fast path: split long-range 2-body pair terms (rcut=5.5-7.35 A,
    # zero-HBM BssInlineEdge CSR spline) from short-range 3-body bond-bending (rcut=2.6-2.9 A,
    # ~18x fewer edges!) whenever active 3-body rules have strictly shorter cutoff.
    if fe == "vashishta" and bool(frontend_kwargs.get("split_2b_3b", True)):
        extra_v = {k: v for k, v in frontend_kwargs.items() if k != "split_2b_3b"}
        from ..potentials.ff.vashishta import (
            load_and_trace_vashishta_2b,
            load_and_trace_vashishta_3b,
            load_vashishta_params,
        )

        vparams = load_vashishta_params(src_target)
        resolved_sp = sp_tuple if sp_tuple is not None else vparams.species
        active_rules = [
            rl
            for rl in vparams.triplets
            if (
                rl.center in resolved_sp
                and rl.nbr1 in resolved_sp
                and rl.nbr2 in resolved_sp
            )
        ]
        if active_rules:
            rcut_3b = max(max(float(rl.r0_1), float(rl.r0_2)) for rl in active_rules)
            if rcut_3b < float(vparams.rcut) - 0.1:
                edge_dt = "float64" if precision == "fp64" else "float32"
                file_sig = str(src_target)
                tp = Path(file_sig)
                if tp.is_file():
                    st = tp.stat()
                    file_sig = f"{tp.resolve()}:{st.st_size}:{st.st_mtime_ns}"
                missing_msg = (
                    "AOT-compiling Vashishta requires `generative-compiler` (and `nvcc` for target='cuda', "
                    "or a C++17 compiler for target='cpu')."
                )
                base_key = {
                    "frontend": "vashishta_dual_v1",
                    "target": file_sig,
                    "compile_target": compile_target,
                    "species": resolved_sp,
                    "precision": precision,
                    "archs": archs,
                    "extra": {k: str(v) for k, v in sorted(extra_v.items())},
                }
                b_2b = _compile_or_load_cached_bundle(
                    kind="vashishta",
                    tag="2b",
                    key_dict={**base_key, "part": "2b"},
                    species=resolved_sp,
                    precision=precision,
                    compile_target=compile_target,
                    archs=archs,
                    cache_dir=cache_dir,
                    skin=skin,
                    include_topology=include_topology,
                    force_recompile=force_recompile,
                    trace_fn=lambda: load_and_trace_vashishta_2b(
                        src_target, species=resolved_sp, edge_dtype=edge_dt, **extra_v
                    ),
                    missing_compiler_msg=missing_msg,
                )
                b_3b = _compile_or_load_cached_bundle(
                    kind="vashishta",
                    tag="3b",
                    key_dict={**base_key, "part": "3b"},
                    species=resolved_sp,
                    precision=precision,
                    compile_target=compile_target,
                    archs=archs,
                    cache_dir=cache_dir,
                    skin=skin,
                    include_topology=False,
                    force_recompile=force_recompile,
                    trace_fn=lambda: load_and_trace_vashishta_3b(
                        src_target, species=resolved_sp, edge_dtype=edge_dt, **extra_v
                    ),
                    missing_compiler_msg=missing_msg,
                )
                return b_2b + b_3b

    # Dual-cutoff AIREBO fast path: split short-range covalent REBO bond-order (~2.05 A,
    # ~40x fewer edges!) from long-range switched LJ dispersion (8.5 A, zero-HBM CSR spline).
    if fe == "rebo" and bool(frontend_kwargs.get("split_lj", True)):
        extra_r = {k: v for k, v in frontend_kwargs.items() if k != "split_lj"}
        from ..potentials.ff.rebo import (
            load_and_trace_airebo_lj,
            load_and_trace_rebo_cov,
            load_rebo_params,
        )

        rparams = load_rebo_params(src_target)
        resolved_sp = (
            sp_tuple
            if sp_tuple is not None
            else (
                ("C",)
                if str(src_target).strip().lower() == "c_rebo"
                else rparams.species
            )
        )
        if rparams.include_lj:
            idx_r = [rparams.species.index(s) for s in resolved_sp]
            rcut_cov = float(rparams.dmax[idx_r][:, idx_r].max()) + 0.05
            if rcut_cov < float(rparams.rcut) - 0.1:
                edge_dt = "float64" if precision == "fp64" else "float32"
                file_sig = str(src_target)
                tp = Path(file_sig)
                if tp.is_file():
                    st = tp.stat()
                    file_sig = f"{tp.resolve()}:{st.st_size}:{st.st_mtime_ns}"
                missing_msg = (
                    "AOT-compiling AIREBO requires `generative-compiler` (and `nvcc` for target='cuda', "
                    "or a C++17 compiler for target='cpu')."
                )
                base_key = {
                    "frontend": "airebo_dual_v1",
                    "target": file_sig,
                    "compile_target": compile_target,
                    "species": resolved_sp,
                    "precision": precision,
                    "archs": archs,
                    "extra": {k: str(v) for k, v in sorted(extra_r.items())},
                }
                b_cov = _compile_or_load_cached_bundle(
                    kind="airebo",
                    tag="cov",
                    key_dict={**base_key, "part": "cov"},
                    species=resolved_sp,
                    precision=precision,
                    compile_target=compile_target,
                    archs=archs,
                    cache_dir=cache_dir,
                    skin=skin,
                    include_topology=include_topology,
                    force_recompile=force_recompile,
                    trace_fn=lambda: load_and_trace_rebo_cov(
                        src_target, species=resolved_sp, edge_dtype=edge_dt, **extra_r
                    ),
                    missing_compiler_msg=missing_msg,
                )
                b_lj = _compile_or_load_cached_bundle(
                    kind="airebo",
                    tag="lj",
                    key_dict={**base_key, "part": "lj"},
                    species=resolved_sp,
                    precision=precision,
                    compile_target=compile_target,
                    archs=archs,
                    cache_dir=cache_dir,
                    skin=skin,
                    include_topology=False,
                    force_recompile=force_recompile,
                    trace_fn=lambda: load_and_trace_airebo_lj(
                        src_target, species=resolved_sp, edge_dtype=edge_dt, **extra_r
                    ),
                    missing_compiler_msg=missing_msg,
                )
                return b_cov + b_lj

    # Compute deterministic cache key including file digest (when target is an existing file).
    file_sig = src_target
    tp = Path(src_target)
    if tp.is_file():
        st = tp.stat()
        file_sig = f"{tp.resolve()}:{st.st_size}:{st.st_mtime_ns}"

    key_payload = json.dumps(
        {
            "frontend": fe,
            "target": file_sig,
            "compile_target": compile_target,
            "species": sp_tuple,
            "precision": precision,
            "archs": archs,
            "extra": frontend_kwargs,
        },
        sort_keys=True,
        default=str,
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:16]
    root = Path(
        cache_dir
        or os.environ.get("GMD_CACHE_DIR")
        or (Path.home() / ".cache" / "generativemd")
    )
    tgt_tag = (
        "_cpu"
        if compile_target == "cpu"
        else ("_both" if compile_target == "both" else "")
    )
    out_dir = root / f"{fe}{tgt_tag}_{precision}_{digest}"
    model_id = f"gmd_{fe}{tgt_tag}_{digest}"
    cached_so = out_dir / f"{model_id}.so"
    cached_w = out_dir / f"{model_id}.weights.bin"

    if not force_recompile and cached_so.is_file():
        return PotentialBundle(
            so_paths=(cached_so.resolve(),),
            weights_paths=(cached_w.resolve() if cached_w.is_file() else None,),
            include_topology=include_topology,
            skin_ang=float(skin),
        )

    if compile_target == "both":
        try:
            univ_mod = importlib.import_module(
                "generative_compiler.mlip.universal_export"
            )
            export_mlip_universal = univ_mod.export_mlip_universal
        except ImportError as exc:
            raise ImportError(
                "Compiling a universal CPU+CUDA MLIP bundle (`target='both'` / `'universal'`) "
                "requires a newer `generative-compiler` with "
                "`generative_compiler.mlip.universal_export`.\n"
                "  • Upgrade via: python -m pip install -U generative-compiler"
            ) from exc

        nvcc_bin = str(frontend_kwargs.get("nvcc", "nvcc"))
        if shutil.which(nvcc_bin) is None and not Path(nvcc_bin).is_file():
            raise FileNotFoundError(
                f"Compiling a universal CPU+CUDA MLIP bundle (`target='both'`) requires `nvcc` "
                f"on PATH (got nvcc={nvcc_bin!r}); use `target='cpu'` on CPU-only machines."
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        univ_kwargs: dict[str, Any] = {
            "frontend": fe,
            "model_id": model_id,
            "precision_mode": precision,
            "weight_storage_dtype": "float64" if precision == "fp64" else "float32",
            "cuda_archs": archs,
            "edge_dtype": "float64" if precision == "fp64" else "float32",
            **frontend_kwargs,
        }
        if sp_tuple is not None:
            univ_kwargs["species"] = sp_tuple
        art = export_mlip_universal(src_target, str(out_dir), **univ_kwargs)
        so_out = Path(art.so_path).resolve()
        w_cand = so_out.with_suffix(".weights.bin")
        return PotentialBundle(
            so_paths=(so_out,),
            weights_paths=(w_cand if w_cand.is_file() else None,),
            include_topology=include_topology,
            skin_ang=float(skin),
        )

    if compile_target == "cpu":
        try:
            cpu_mod = importlib.import_module("generative_compiler.mlip.cpu_export")
            export_mlip_cpu = cpu_mod.export_mlip_cpu
        except ImportError as exc:
            raise ImportError(
                "Compiling a CPU/OpenMP MLIP bundle (`target='cpu'`) requires a newer "
                "`generative-compiler` with `generative_compiler.mlip.cpu_export`.\n"
                "  • Upgrade via: python -m pip install -U generative-compiler"
            ) from exc

        out_dir.mkdir(parents=True, exist_ok=True)
        cpu_kwargs: dict[str, Any] = {
            "frontend": fe,
            "model_id": model_id,
            "precision_mode": precision,
            "weight_storage_dtype": "float64" if precision == "fp64" else "float32",
            "edge_dtype": "float64" if precision == "fp64" else "float32",
            **frontend_kwargs,
        }
        if sp_tuple is not None:
            cpu_kwargs["species"] = sp_tuple
        art = export_mlip_cpu(src_target, str(out_dir), **cpu_kwargs)
        so_out = Path(art.so_path).resolve()
        w_cand = so_out.with_suffix(".weights.bin")
        return PotentialBundle(
            so_paths=(so_out,),
            weights_paths=(w_cand if w_cand.is_file() else None,),
            include_topology=include_topology,
            skin_ang=float(skin),
        )

    try:
        from generative_compiler.mlip.cuda_export import export_mlip_cuda
    except ImportError as exc:
        raise ImportError(
            "AOT-compiling a potential requires the standalone Generative Compiler "
            "(`generative-compiler`, Apache-2.0 WITH LLVM-exception) and `nvcc` on PATH "
            "(or pass `target='cpu'` on CPU-only machines without `nvcc`).\n"
            "  • Recommended one-command install:\n"
            '      python -m pip install -e ".[compiler]"\n'
            "  • Or install directly from PyPI:\n"
            "      python -m pip install generative-compiler\n"
            "  • Or clone into ~/.cache/generativemd via:\n"
            "      gmd-py setup-compiler\n"
            "  • Or pass a precompiled `<model>.so` bundle, which requires zero compiler at runtime."
        ) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "frontend": fe,
        "model_id": model_id,
        "precision_mode": precision,
        "weight_storage_dtype": "float64" if precision == "fp64" else "float32",
        "cuda_archs": archs,
        "edge_dtype": "float64" if precision == "fp64" else "float32",
        **frontend_kwargs,
    }
    if sp_tuple is not None:
        kwargs["species"] = sp_tuple

    art = export_mlip_cuda(src_target, str(out_dir), **kwargs)
    so_out = Path(art.so_path).resolve()
    w_cand = so_out.with_suffix(".weights.bin")
    return PotentialBundle(
        so_paths=(so_out,),
        weights_paths=(w_cand if w_cand.is_file() else None,),
        include_topology=include_topology,
        skin_ang=float(skin),
    )


def _compile_or_load_cached_bundle(
    *,
    kind: str,
    tag: str,
    key_dict: dict[str, Any],
    species: tuple[str, ...],
    precision: str,
    archs: tuple[str, ...],
    cache_dir: str | Path | None,
    skin: float,
    include_topology: bool,
    force_recompile: bool,
    trace_fn: Callable[[], tuple[Any, Any]],
    missing_compiler_msg: str,
    compile_target: str = "cuda",
    bypass_cache: bool = False,
) -> PotentialBundle:
    """Shared SHA-256 disk-cache lookup & TensorIR -> CUDA/CPU `.so` compilation pipeline."""
    full_key = {
        "cache_schema": _BUNDLE_CACHE_SCHEMA_VERSION,
        "compiler_compat": _compiler_compat_version(),
        "compile_target": compile_target,
        **key_dict,
    }
    if bypass_cache:
        full_key["uncached_nonce"] = uuid.uuid4().hex
    digest = hashlib.sha256(
        json.dumps(full_key, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    root = Path(
        cache_dir
        or os.environ.get("GMD_CACHE_DIR")
        or (Path.home() / ".cache" / "generativemd")
    )
    tgt_tag = (
        "_cpu"
        if compile_target == "cpu"
        else ("_both" if compile_target == "both" else "")
    )
    out_dir = (
        root
        / f"{kind}_{_BUNDLE_CACHE_SCHEMA_VERSION}_{tag}{tgt_tag}_{precision}_{digest}"
    )
    model_id = f"gmd_{kind}_{_BUNDLE_CACHE_SCHEMA_VERSION}_{tag}{tgt_tag}_{digest}"
    cached_so = out_dir / f"{model_id}.so"
    cached_w = out_dir / f"{model_id}.weights.bin"

    if not force_recompile and not bypass_cache and cached_so.is_file():
        return PotentialBundle(
            so_paths=(cached_so.resolve(),),
            weights_paths=(cached_w.resolve() if cached_w.is_file() else None,),
            include_topology=include_topology,
            skin_ang=float(skin),
        )

    if compile_target == "both":
        try:
            univ_mod = importlib.import_module(
                "generative_compiler.mlip.universal_export"
            )
            compile_mlip_universal_bundle = univ_mod.compile_mlip_universal_bundle
        except ImportError as exc:
            raise ImportError(
                "Compiling a universal CPU+CUDA MLIP bundle (`target='both'` / `'universal'`) "
                "requires a newer `generative-compiler` with "
                "`generative_compiler.mlip.universal_export`. "
                "Upgrade via `python -m pip install -U generative-compiler`."
            ) from exc

        if shutil.which("nvcc") is None:
            raise FileNotFoundError(
                "Compiling a universal CPU+CUDA MLIP bundle (`target='both'`) requires `nvcc` "
                "on PATH; use `target='cpu'` on CPU-only machines."
            )
        traced, spec = trace_fn()
        out_dir.mkdir(parents=True, exist_ok=True)
        art = compile_mlip_universal_bundle(
            traced,
            spec,
            str(out_dir),
            model_id=model_id,
            species=species,
            precision_mode=precision,
            weight_storage_dtype="float64" if precision == "fp64" else "float32",
            cuda_archs=archs,
        )
    elif compile_target == "cpu":
        try:
            cpu_mod = importlib.import_module("generative_compiler.mlip.cpu_export")
            compile_mlip_cpu_bundle = cpu_mod.compile_mlip_cpu_bundle
        except ImportError as exc:
            raise ImportError(
                "Compiling a CPU/OpenMP MLIP bundle (`target='cpu'`) requires a newer "
                "`generative-compiler` with `generative_compiler.mlip.cpu_export`. "
                "Upgrade via `python -m pip install -U generative-compiler`."
            ) from exc

        traced, spec = trace_fn()
        out_dir.mkdir(parents=True, exist_ok=True)
        art = compile_mlip_cpu_bundle(
            traced,
            spec,
            str(out_dir),
            model_id=model_id,
            species=species,
            precision_mode=precision,
            weight_storage_dtype="float64" if precision == "fp64" else "float32",
        )
    else:
        try:
            from generative_compiler.mlip.cuda_export import compile_mlip_cuda_bundle
        except ImportError as exc:
            raise ImportError(missing_compiler_msg) from exc

        traced, spec = trace_fn()
        out_dir.mkdir(parents=True, exist_ok=True)
        art = compile_mlip_cuda_bundle(
            traced,
            spec,
            str(out_dir),
            model_id=model_id,
            species=species,
            precision_mode=precision,
            weight_storage_dtype="float64" if precision == "fp64" else "float32",
            cuda_archs=archs,
        )
    so_out = Path(art.so_path).resolve()
    w_cand = so_out.with_suffix(".weights.bin")
    return PotentialBundle(
        so_paths=(so_out,),
        weights_paths=(w_cand if w_cand.is_file() else None,),
        include_topology=include_topology,
        skin_ang=float(skin),
    )


def _hash_custom_callable(fn: Callable[..., Any]) -> str | None:
    """Build a deterministic digest from a user Python potential's bytecode, globals, and closure.

    Uses the recursive fingerprinter so large captured NumPy arrays (whose ``repr`` truncates),
    nested dicts/tuples, and referenced global constants hash accurately. Returns ``None`` when
    an opaque non-fingerprintable object is captured, signalling the caller to bypass cache reuse.
    """
    h = hashlib.sha256()
    seen: dict[int, int] = {}
    try:
        _update_fingerprint(h, ("custom_callable", fn), seen)
    except _UnfingerprintableTargetError:
        return None
    return h.hexdigest()[:16]


@overload
def custom_potential(
    fn: Callable[..., Any],
    *,
    rcut: float,
    species: list[str] | tuple[str, ...],
    mode: str = "pair",
    precision: str = "fp32",
    target: str | None = None,
    cuda_archs: tuple[str, ...] | list[str] | None = None,
    cache_dir: str | Path | None = None,
    skin: float = 1.0,
    include_topology: bool = False,
    include_src_idx: bool = True,
    name: str | None = None,
    force_recompile: bool = False,
    cache_key: str | None = None,
) -> PotentialBundle: ...


@overload
def custom_potential(
    fn: None = None,
    *,
    rcut: float,
    species: list[str] | tuple[str, ...],
    mode: str = "pair",
    precision: str = "fp32",
    target: str | None = None,
    cuda_archs: tuple[str, ...] | list[str] | None = None,
    cache_dir: str | Path | None = None,
    skin: float = 1.0,
    include_topology: bool = False,
    include_src_idx: bool = True,
    name: str | None = None,
    force_recompile: bool = False,
    cache_key: str | None = None,
) -> Callable[[Callable[..., Any]], PotentialBundle]: ...


def custom_potential(
    fn: Callable[..., Any] | None = None,
    *,
    rcut: float,
    species: list[str] | tuple[str, ...],
    mode: str = "pair",
    precision: str = "fp32",
    target: str | None = None,
    cuda_archs: tuple[str, ...] | list[str] | None = None,
    cache_dir: str | Path | None = None,
    skin: float = 1.0,
    include_topology: bool = False,
    include_src_idx: bool = True,
    name: str | None = None,
    force_recompile: bool = False,
    cache_key: str | None = None,
) -> PotentialBundle | Callable[[Callable[..., Any]], PotentialBundle]:
    """JAX-MD-style decorator/compiler turning any Python Array-API energy function into a CUDA ``.so``.

    You write only the forward energy expression; GenerativeQC's TensorIR compiler derives exact
    analytical forces ``-grad(E)`` and 6-component stress virials via symbolic reverse-mode AD and
    AOT-compiles a zero-dependency native CUDA ``PotentialBundle``.

    Modes
    -----
    - ``mode="pair"`` *(default)*: ``fn(r, xp) -> pair_energy_e`` (distance ``r`` of shape ``(E,)``).
    - ``mode="pair_species"``: ``fn(r, dst_type_e, src_type_e, xp) -> pair_energy_e``.
    - ``mode="graph"``: ``fn(g) -> total_e`` or ``(total_e, atom_e)`` receiving ``EdgeGraphInputs``
      (supports arbitrary many-body descriptors, EAM embeddings, or neural message passing).
    """
    sp_tuple = tuple(str(s) for s in species)
    if not sp_tuple:
        raise ValueError("custom_potential requires a non-empty `species` sequence")
    rc = float(rcut)
    if rc <= 0.0:
        raise ValueError(f"custom_potential requires rcut > 0, got {rc}")
    mode_l = str(mode).strip().lower()
    if mode_l not in ("pair", "pair_species", "graph"):
        raise ValueError(
            f"Unknown custom_potential mode {mode!r} (expected 'pair', 'pair_species', or 'graph')"
        )
    compile_target = _resolve_compile_target(target)
    prec_norm = _validate_precision(
        precision, compile_target=compile_target, check_compiler_fp64=False
    )

    def _compile_fn(user_fn: Callable[..., Any]) -> PotentialBundle:
        prec = _validate_precision(prec_norm, compile_target=compile_target)
        archs = (
            ("cpu",)
            if compile_target == "cpu"
            else tuple(
                str(a).removeprefix("sm_")
                for a in (cuda_archs or (detect_cuda_arch(),))
            )
        )
        fn_tag = (
            (name or getattr(user_fn, "__name__", "custom"))
            .replace("<", "")
            .replace(">", "")
        )
        fn_tag = (
            "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in fn_tag)
            or "custom"
        )
        edge_dt = "float64" if prec == "fp64" else "float32"

        def _trace_custom() -> tuple[Any, Any]:
            from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip

            def _wrapped_energy(g: EdgeGraphInputs) -> tuple[Any, Any]:
                xp = g.tracer
                if mode_l == "graph":
                    res = user_fn(g)
                    if isinstance(res, tuple) and len(res) == 2:
                        return res[0], res[1]
                    return res, xp.zeros((g.n_atoms,), dtype=edge_dt)
                r2 = xp.sum(g.edge_vec * g.edge_vec, axis=-1)
                r = xp.sqrt(xp.maximum(r2, 1e-16))
                if mode_l == "pair":
                    v_raw = user_fn(r, xp)
                else:
                    v_raw = user_fn(r, g.dst_type_e, g.src_type_e, xp)
                v_edge = xp.where(r2 < (rc * rc), v_raw, 0.0)
                atom_e = xp.scatter_add(
                    xp.zeros((g.n_atoms,), dtype=edge_dt),
                    g.dst_idx,
                    0.5 * v_edge,
                    axis=0,
                )
                return xp.sum(atom_e), atom_e

            return trace_edge_mlip(
                _wrapped_energy,
                rcut=rc,
                species=sp_tuple,
                architecture=f"custom-{fn_tag}",
                edge_dtype=edge_dt,
                include_src_idx=(bool(include_src_idx) if mode_l == "graph" else False),
            )

        if cache_key is not None:
            fn_hash: str | None = f"user:{cache_key}"
            bypass_cache = False
        else:
            fn_hash = _hash_custom_callable(user_fn)
            bypass_cache = fn_hash is None

        return _compile_or_load_cached_bundle(
            kind="custom",
            tag=fn_tag,
            key_dict={
                "fn_hash": fn_hash,
                "name": fn_tag,
                "mode": mode_l,
                "rcut": rc,
                "species": sp_tuple,
                "precision": prec,
                "archs": archs,
                "include_src_idx": bool(include_src_idx),
            },
            species=sp_tuple,
            precision=prec,
            compile_target=compile_target,
            archs=archs,
            cache_dir=cache_dir,
            skin=skin,
            include_topology=include_topology,
            force_recompile=force_recompile,
            trace_fn=_trace_custom,
            missing_compiler_msg=(
                "Compiling a `@gmd.custom_potential` requires `generative-compiler` "
                "and `nvcc` on PATH."
            ),
            bypass_cache=bypass_cache,
        )

    if fn is not None:
        return _compile_fn(fn)
    return _compile_fn


def _hash_torch_target(
    model_or_fn: Any,
    edge_fn: Callable[..., Any],
    *,
    adapter: str = "auto",
    inferred_arch: str = "",
) -> str | None:
    """Build a deterministic cache digest from PyTorch computation, static config, and weights.

    Returns ``None`` when reliable identity cannot be established (e.g. opaque Python objects
    stored on a module or closure), signalling the caller to bypass disk-cache reuse unless an
    explicit ``cache_key`` was provided.
    """
    h = hashlib.sha256()
    seen: dict[int, int] = {}
    try:
        _update_fingerprint(h, ("torch_target", adapter, inferred_arch), seen)
        _update_fingerprint(h, model_or_fn, seen)
        # Also include the adapter wrapper's own code object when distinct from `model_or_fn`
        # so adapter logic changes invalidate stale bundles without re-traversing cloned state.
        if edge_fn is not model_or_fn and isinstance(edge_fn, types.FunctionType):
            _update_code_fingerprint(h, edge_fn.__code__, seen)
            h.update(f"ADAPTERFN:{edge_fn.__module__}.{edge_fn.__qualname__};".encode())
    except _UnfingerprintableTargetError:
        return None
    return h.hexdigest()[:16]


def torch_potential(
    model_or_fn: Any,
    *,
    rcut: float | None = None,
    species: list[str] | tuple[str, ...] | None = None,
    adapter: str = "auto",
    precision: str = "fp32",
    target: str | None = None,
    cuda_archs: tuple[str, ...] | list[str] | None = None,
    cache_dir: str | Path | None = None,
    skin: float = 1.0,
    include_topology: bool = False,
    name: str | None = None,
    auto_tabulate_radial_rcut: float | None = None,
    force_recompile: bool = False,
    cache_key: str | None = None,
) -> PotentialBundle:
    """Compile an unmodified PyTorch MLIP ``nn.Module`` or function directly into a CUDA ``.so``.

    Uses ``generativemd.compiler.torch_export.trace_torch_edge_mlip`` to lower PyTorch's
    functional Core ATen FX graph straight into dynamic ``(N, E)`` TensorIR, derive
    exact analytical forces ``-dE/dR`` and 6-component virials via reverse-mode AD,
    and AOT-compile a standalone zero-PyTorch CUDA ``PotentialBundle``.

    Supported inputs (zero Array-API rewrite required)
    --------------------------------------------------
    - Unmodified ``mace.modules.MACE`` / ``ScaleShiftMACE`` modules (``rcut`` and
      ``species`` are auto-inferred from the module when omitted).
    - Unmodified ``nequip`` ``SequentialGraphNetwork`` modules.
    - Any custom PyTorch ``nn.Module`` or function taking
      ``(edge_vec, dst_idx, src_idx, dst_type)`` (or 6 args with per-edge types)
      and returning ``total_energy`` or ``(total_energy, atom_energy)``.
    """
    compile_target = _resolve_compile_target(target)
    precision = _validate_precision(precision, compile_target=compile_target)
    edge_dt = "float64" if precision == "fp64" else "float32"
    from .torch_adapters import adapt_torch_mlip

    edge_fn, rc, sp_tuple, inferred_arch = adapt_torch_mlip(
        model_or_fn,
        adapter=adapter,
        rcut=rcut,
        species=species,
        edge_dtype=edge_dt,
    )
    archs = (
        ("cpu",)
        if compile_target == "cpu"
        else tuple(
            str(a).removeprefix("sm_") for a in (cuda_archs or (detect_cuda_arch(),))
        )
    )
    tag_raw = name or inferred_arch
    tag = (
        "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(tag_raw))
        or "torch_mlip"
    )

    def _trace_torch() -> tuple[Any, Any]:
        from generativemd.compiler.torch_export import trace_torch_edge_mlip

        return trace_torch_edge_mlip(
            edge_fn,
            rcut=rc,
            species=sp_tuple,
            architecture=inferred_arch,
            edge_dtype=edge_dt,
            include_src_idx=True,
            auto_tabulate_radial_rcut=auto_tabulate_radial_rcut,
            unscript_e3nn=False,  # adapters already unscript e3nn modules
        )

    if cache_key is not None:
        target_hash: str | None = f"user:{cache_key}"
        bypass_cache = False
    else:
        target_hash = _hash_torch_target(
            model_or_fn, edge_fn, adapter=adapter, inferred_arch=inferred_arch
        )
        bypass_cache = target_hash is None

    return _compile_or_load_cached_bundle(
        kind="torch",
        tag=tag,
        key_dict={
            "target_hash": target_hash,
            "adapter": str(adapter).strip().lower(),
            "inferred_arch": inferred_arch,
            "tag": tag,
            "rcut": rc,
            "species": sp_tuple,
            "precision": precision,
            "archs": archs,
            "auto_tabulate": auto_tabulate_radial_rcut,
        },
        species=sp_tuple,
        precision=precision,
        compile_target=compile_target,
        archs=archs,
        cache_dir=cache_dir,
        skin=skin,
        include_topology=include_topology,
        force_recompile=force_recompile,
        trace_fn=_trace_torch,
        missing_compiler_msg=(
            "Compiling a PyTorch MLIP with `gmd.torch_potential` requires "
            "`generative-compiler` (with `torch_fx`), PyTorch, and `nvcc` on PATH."
        ),
        bypass_cache=bypass_cache,
    )


def _hash_jax_target(
    model_or_fn: Any,
    params: Any,
    edge_fn: Callable[..., Any],
    *,
    adapter: str = "auto",
    inferred_arch: str = "",
) -> str | None:
    """Build a deterministic cache digest from JAX callable, static config, and pytree structure.

    Includes both the JAX pytree structure (dict keys, container nesting, custom pytree treedef)
    and exact leaf content. Returns ``None`` if reliable identity cannot be determined.
    """
    h = hashlib.sha256()
    seen: dict[int, int] = {}
    try:
        _update_fingerprint(h, ("jax_target", adapter, inferred_arch), seen)
        _update_fingerprint(h, model_or_fn, seen)
        if edge_fn is not model_or_fn and isinstance(edge_fn, types.FunctionType):
            _update_code_fingerprint(h, edge_fn.__code__, seen)
            h.update(f"ADAPTERFN:{edge_fn.__module__}.{edge_fn.__qualname__};".encode())
        if params is not None:
            jax_mod = sys.modules.get("jax")
            if jax_mod is None:
                try:
                    import jax as jax_mod
                except ImportError:
                    jax_mod = None
            if jax_mod is not None:
                leaves, treedef = jax_mod.tree_util.tree_flatten(params)
                _update_fingerprint(h, ("treedef", repr(treedef)), seen)
                for leaf in leaves:
                    _update_fingerprint(h, leaf, seen)
            else:
                _update_fingerprint(h, params, seen)
    except _UnfingerprintableTargetError:
        return None
    return h.hexdigest()[:16]


def jax_potential(
    model_or_fn: Any,
    *,
    params: Any = None,
    rcut: float | None = None,
    species: list[str] | tuple[str, ...] | None = None,
    adapter: str = "auto",
    precision: str = "fp32",
    target: str | None = None,
    cuda_archs: tuple[str, ...] | list[str] | None = None,
    cache_dir: str | Path | None = None,
    skin: float = 1.0,
    include_topology: bool = False,
    name: str | None = None,
    auto_tabulate_radial_rcut: float | None = None,
    force_recompile: bool = False,
    cache_key: str | None = None,
) -> PotentialBundle:
    """Compile an unmodified JAX / Flax / GRACE MLIP directly into a standalone CUDA ``.so``.

    Uses ``generativemd.compiler.jax_export.trace_jax_edge_mlip`` to lower JAX's
    ``ClosedJaxpr`` straight into dynamic ``(N, E)`` TensorIR, derive exact
    analytical forces ``-dE/dR`` and 6-component virials via reverse-mode AD, and
    AOT-compile a standalone zero-JAX CUDA ``PotentialBundle``.

    Supported inputs (zero Array-API rewrite required)
    --------------------------------------------------
    - Unmodified Flax ``linen.Module`` + ``params=variables``.
    - Unmodified GRACE (``tensorpotential``) JAX/Flax models.
    - Any pure JAX callable taking ``(edge_vec, dst_idx, src_idx, dst_type)``
      (or 6 args with per-edge types, or leading ``params`` when ``params=...``
      is provided) and returning ``total_energy`` or ``(total_energy, atom_energy)``.
    """
    compile_target = _resolve_compile_target(target)
    precision = _validate_precision(precision, compile_target=compile_target)
    edge_dt = "float64" if precision == "fp64" else "float32"
    from .jax_adapters import adapt_jax_mlip

    edge_fn, rc, sp_tuple, inferred_arch = adapt_jax_mlip(
        model_or_fn,
        params=params,
        adapter=adapter,
        rcut=rcut,
        species=species,
    )
    archs = (
        ("cpu",)
        if compile_target == "cpu"
        else tuple(
            str(a).removeprefix("sm_") for a in (cuda_archs or (detect_cuda_arch(),))
        )
    )
    tag_raw = name or inferred_arch
    tag = (
        "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(tag_raw))
        or "jax_mlip"
    )

    def _trace_jax() -> tuple[Any, Any]:
        from generativemd.compiler.jax_export import trace_jax_edge_mlip

        return trace_jax_edge_mlip(
            edge_fn,
            rcut=rc,
            species=sp_tuple,
            architecture=inferred_arch,
            edge_dtype=edge_dt,
            include_src_idx=True,
            auto_tabulate_radial_rcut=auto_tabulate_radial_rcut,
        )

    if cache_key is not None:
        target_hash: str | None = f"user:{cache_key}"
        bypass_cache = False
    else:
        target_hash = _hash_jax_target(
            model_or_fn, params, edge_fn, adapter=adapter, inferred_arch=inferred_arch
        )
        bypass_cache = target_hash is None

    return _compile_or_load_cached_bundle(
        kind="jax",
        tag=tag,
        key_dict={
            "target_hash": target_hash,
            "adapter": str(adapter).strip().lower(),
            "inferred_arch": inferred_arch,
            "tag": tag,
            "rcut": rc,
            "species": sp_tuple,
            "precision": precision,
            "archs": archs,
            "auto_tabulate": auto_tabulate_radial_rcut,
        },
        species=sp_tuple,
        precision=precision,
        compile_target=compile_target,
        archs=archs,
        cache_dir=cache_dir,
        skin=skin,
        include_topology=include_topology,
        force_recompile=force_recompile,
        trace_fn=_trace_jax,
        missing_compiler_msg=(
            "Compiling a JAX MLIP with `gmd.jax_potential` requires "
            "`generative-compiler` (with `jax_jaxpr`), JAX, and `nvcc` on PATH."
        ),
        bypass_cache=bypass_cache,
    )


def setup_gqc_compiler(
    *,
    src_dir: str | Path | None = None,
    repo_url: str = "https://github.com/jinzhezenggroup/generative-compiler.git",
    branch: str = "main",
    update: bool = False,
    pth_dir: str | Path | None = None,
) -> Path:
    """Install/link the standalone `generative-compiler` TensorIR compiler from GitHub.

    Because `generative_compiler` is 100% pure Python + header assets (invoking local
    `nvcc` directly when compiling `<model>.so`), registering `<generative-compiler>/python`
    via a `.pth` file (or `pip install "generativemd[compiler]"`) makes the full AOT
    compiler available in seconds without any C++ quantum-chemistry build.
    """
    if src_dir is not None:
        gqc_root = Path(src_dir).expanduser().resolve()
    else:
        data_home = Path(
            os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")
        )
        gqc_root = (data_home / "generativemd" / "generative-compiler").resolve()
        if not (gqc_root / ".git").exists():
            gqc_root.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--branch",
                    branch,
                    repo_url,
                    str(gqc_root),
                ],
                check=True,
            )
        elif update:
            subprocess.run(
                ["git", "-C", str(gqc_root), "pull", "--ff-only"], check=True
            )

    py_dir = gqc_root / "python"
    if not (py_dir / "generative_compiler").is_dir():
        raise FileNotFoundError(
            f"Expected `python/generative_compiler` under {gqc_root}"
        )

    candidates: list[Path] = []
    if pth_dir is not None:
        candidates.append(Path(pth_dir).expanduser().resolve())
    else:
        purelib = sysconfig.get_path("purelib")
        if purelib:
            candidates.append(Path(purelib))
        candidates.append(Path(site.getusersitepackages()))

    pth_written: Path | None = None
    for target_site in candidates:
        try:
            target_site.mkdir(parents=True, exist_ok=True)
            cand = target_site / "generativemd_gqc_compiler.pth"
            cand.write_text(f"{py_dir}\n", encoding="utf-8")
            pth_written = cand
            break
        except OSError:
            continue

    if pth_written is None:
        raise PermissionError(
            f"Could not write `generativemd_gqc_compiler.pth` to any site-packages directory ({candidates}); "
            f"set PYTHONPATH={py_dir} instead."
        )

    if str(py_dir) not in sys.path:
        sys.path.insert(0, str(py_dir))
    return pth_written
