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
from typing import Any, TypeVar, overload

from ..potentials import POTENTIAL_MODULES

_T = TypeVar("_T")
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

_DEFAULT_PRESETS: dict[str, str] = {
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
_SUFFIX_FRONTENDS: dict[str, str] = {
    ".pt": "deepmd",
    ".pth": "deepmd",
    ".pt2": "deepmd",
    ".pte": "deepmd",
    ".dp": "deepmd",
    ".pb": "deepmd",
    ".jax": "deepmd",
    ".sw": "sw",
    ".tersoff": "tersoff",
    ".vashishta": "vashishta",
    ".reax": "reaxff",
}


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
    mod_cls = getattr(getattr(torch_mod, "nn", None), "Module", None)
    return mod_cls is not None and isinstance(obj, mod_cls)


def _is_torch_tensor(obj: Any) -> bool:
    tensor_cls = getattr(sys.modules.get("torch"), "Tensor", None)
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
    for attr in (
        code.co_consts,
        code.co_names,
        code.co_varnames,
        code.co_freevars,
    ):
        _update_fingerprint(h, attr, seen)
    h.update(
        struct.pack(
            "!iiii",
            code.co_argcount,
            code.co_posonlyargcount,
            code.co_kwonlyargcount,
            code.co_flags,
        )
    )


def _hash_ndarray(h: hashlib._Hash, tag: str, arr: Any) -> None:
    import numpy as np

    c_arr = np.ascontiguousarray(arr)
    h.update(f"{tag}:{c_arr.shape}:{c_arr.dtype.str}:".encode())
    h.update(c_arr.tobytes())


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
        h.update(b"FLT:" + struct.pack("!d", obj))
        return
    if isinstance(obj, complex):
        h.update(b"CPLX:" + struct.pack("!dd", obj.real, obj.imag))
        return
    if isinstance(obj, (str, Path)):
        tag = "PATH" if isinstance(obj, Path) else "STR"
        b = str(obj).encode("utf-8")
        h.update(f"{tag}:{len(b)}:".encode() + b)
        return
    if isinstance(obj, (bytes, bytearray, memoryview)):
        b = bytes(obj)
        h.update(f"BYTES:{len(b)}:".encode() + b)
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
        h.update(f"NPSC:{arr.dtype.str}:".encode() + arr.tobytes())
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
            _hash_ndarray(h, "TTENSOR", obj.detach().cpu().numpy())
            return
        if isinstance(obj, np.ndarray):
            if obj.dtype == object:
                h.update(f"NPARR_OBJ:{obj.shape}:".encode())
                for item in obj.flat:
                    _update_fingerprint(h, item, seen)
                return
            _hash_ndarray(h, "NPARR", obj)
            return
        if (
            hasattr(obj, "__jax_array__")
            or type(obj).__module__.startswith(("jax.", "jaxlib."))
        ) and (hasattr(obj, "__array__") or hasattr(obj, "__jax_array__")):
            _hash_ndarray(h, "JAXARR", np.asarray(obj))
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
                entries.append((kh.digest(), v))
            entries.sort(key=lambda item: item[0])
            h.update(
                f"MAP:{type(obj).__module__}.{type(obj).__qualname__}:{len(entries)}:".encode()
            )
            for kd, v in entries:
                h.update(kd)
                _update_fingerprint(h, v, seen)
            return
        if isinstance(obj, functools.partial):
            h.update(b"PARTIAL:")
            for part in (obj.func, obj.args, obj.keywords or {}):
                _update_fingerprint(h, part, seen)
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
            _global_val_types = (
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
            )
            for name in sorted(set(obj.__code__.co_names)):
                if name in globs:
                    gval = globs[name]
                    if gval is obj:
                        h.update(f"GSELF:{name};".encode())
                    elif isinstance(gval, (types.ModuleType, type)):
                        h.update(f"GNAME:{name}:".encode())
                        _update_fingerprint(h, gval, seen)
                    elif isinstance(gval, _global_val_types) or _is_torch_tensor(gval):
                        h.update(f"GVAL:{name}:".encode())
                        _update_fingerprint(h, gval, seen)
            return
        if _is_torch_module(obj):
            cls = type(obj)
            h.update(f"TMOD:{cls.__module__}.{cls.__qualname__}:".encode())
            # Include the effective forward computation (both class method and any instance override).
            if (fwd := getattr(cls, "forward", None)) is not None:
                _update_fingerprint(h, fwd, seen)
            if hasattr(obj, "graph"):
                h.update(f"FXGRAPH:{obj.graph};".encode())
            # Hash parameters, buffers, and child modules deterministically by key.
            for attr_name, sec_tag, item_tag in (
                ("_parameters", "TPARAMS", "P"),
                ("_buffers", "TBUFS", "B"),
                ("_modules", "TMODS", "M"),
            ):
                mapping = getattr(obj, attr_name, {})
                h.update(f"{sec_tag}:{len(mapping)}:".encode())
                for k in sorted(mapping):
                    h.update(f"{item_tag}:{k}:".encode())
                    _update_fingerprint(h, mapping[k], seen)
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
    if env_arch := os.environ.get("GMD_CUDA_ARCH"):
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

    def _pad(self, vals: tuple[_T, ...], default: _T) -> tuple[_T, ...]:
        return (
            vals if len(vals) == len(self.so_paths) else (default,) * len(self.so_paths)
        )

    def resolved_scales(self) -> tuple[float, ...]:
        return self._pad(self.scales, 1.0)

    def resolved_active_species(self) -> tuple[tuple[str, ...] | None, ...]:
        return self._pad(self.active_species, None)

    def resolved_active_atoms(self) -> tuple[tuple[int, ...] | None, ...]:
        return self._pad(self.active_atoms, None)

    def resolved_dprc_modes(self) -> tuple[bool, ...]:
        return self._pad(self.dprc_modes, False)

    def resolved_dprc_env_cutoffs(self) -> tuple[float, ...]:
        return self._pad(self.dprc_env_cutoffs, 0.0)

    def resolved_dprc_atom_types(self) -> tuple[tuple[int, ...] | None, ...]:
        return self._pad(self.dprc_atom_types, None)

    def _with_resolved(self, **overrides: Any) -> PotentialBundle:
        base: dict[str, Any] = {
            "so_paths": self.so_paths,
            "weights_paths": self.weights_paths,
            "scales": self.resolved_scales(),
            "active_species": self.resolved_active_species(),
            "active_atoms": self.resolved_active_atoms(),
            "dprc_modes": self.resolved_dprc_modes(),
            "dprc_env_cutoffs": self.resolved_dprc_env_cutoffs(),
            "dprc_atom_types": self.resolved_dprc_atom_types(),
            "qmmm": self.qmmm,
            "include_topology": self.include_topology,
            "skin_ang": self.skin_ang,
        }
        base.update(overrides)
        return PotentialBundle(**base)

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

    def _reset_subset(self, **overrides: Any) -> PotentialBundle:
        n = len(self.so_paths)
        kw: dict[str, Any] = {
            "active_species": (None,) * n,
            "active_atoms": (None,) * n,
            "dprc_modes": (False,) * n,
            "dprc_env_cutoffs": (0.0,) * n,
            "dprc_atom_types": (None,) * n,
        }
        kw.update(overrides)
        return self._with_resolved(**kw)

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
        return self._reset_subset(
            active_atoms=(c_tuple,) * n,
            dprc_modes=(True,) * n,
            dprc_env_cutoffs=(float(env_cutoff_ang),) * n,
            dprc_atom_types=(t_tuple,) * n,
        )

    def on_species(self, species: str | list[str] | tuple[str, ...]) -> PotentialBundle:
        """Restrict all compiled sub-models in this bundle to atoms matching ``species``."""
        sp_tuple = (
            (species,) if isinstance(species, str) else tuple(str(s) for s in species)
        )
        if not sp_tuple:
            raise ValueError("on_species(...) requires at least one element symbol")
        return self._reset_subset(active_species=(sp_tuple,) * len(self.so_paths))

    def on_atoms(self, indices: list[int] | tuple[int, ...]) -> PotentialBundle:
        """Restrict all compiled sub-models in this bundle to explicit 0-based atom ``indices``."""
        idx_tuple = tuple(int(i) for i in indices)
        if not idx_tuple:
            raise ValueError("on_atoms(...) requires at least one atom index")
        return self._reset_subset(active_atoms=(idx_tuple,) * len(self.so_paths))

    def __mul__(self, factor: float) -> PotentialBundle:
        if not isinstance(factor, (int, float)):
            return NotImplemented
        f = float(factor)
        if self.qmmm is not None and f != 1.0:
            raise ValueError(
                "Scaling or subtracting a PotentialBundle with an attached QM/MM engine is not "
                "supported (only unit scale 1.0 is allowed)"
            )
        return self._with_resolved(scales=tuple(s * f for s in self.resolved_scales()))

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
    qa, qz = tuple(int(i) for i in qm_atoms), tuple(int(z) for z in qm_atomic_numbers)
    if not qa:
        raise ValueError("qmmm() requires at least one atom in qm_atoms")
    if len(qa) != len(qz):
        raise ValueError(
            f"qmmm() length mismatch: len(qm_atoms)={len(qa)} != len(qm_atomic_numbers)={len(qz)}"
        )
    lq, lm = tuple(int(i) for i in link_qm_atoms), tuple(int(i) for i in link_mm_atoms)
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
    acc = functools.reduce(lambda a, b: a + b, potentials)
    return (
        acc._with_resolved(include_topology=bool(include_topology))
        if include_topology is not None
        else acc
    )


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
        return low, _DEFAULT_PRESETS.get(low, spec)

    p = Path(spec)
    suf, name_low = p.suffix.lower(), p.name.lower()
    if suf in _SUFFIX_FRONTENDS:
        return _SUFFIX_FRONTENDS[suf], spec
    if suf == ".json" and "deepmd" in name_low:
        return "deepmd", spec
    if suf == ".txt" or "nep" in name_low:
        return "nep", spec
    if ".eam.fs" in name_low:
        return "eam_fs", spec
    if ".eam" in name_low:
        return "eam", spec
    if name_low.startswith("ffield.reax"):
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


def _resolve_compile_archs(
    compile_target: str, cuda_archs: tuple[str, ...] | list[str] | None
) -> tuple[str, ...]:
    if compile_target == "cpu":
        return ("cpu",)
    return tuple(
        str(a).removeprefix("sm_") for a in (cuda_archs or (detect_cuda_arch(),))
    )


def _file_signature(target: str | Path) -> str:
    tp = Path(target)
    if tp.is_file():
        st = tp.stat()
        return f"{tp.resolve()}:{st.st_size}:{st.st_mtime_ns}"
    return str(target)


def _sanitize_tag(raw: Any, default: str) -> str:
    s = str(raw).replace("<", "").replace(">", "")
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in s) or default


def _target_suffix(compile_target: str) -> str:
    return (
        "_cpu"
        if compile_target == "cpu"
        else ("_both" if compile_target == "both" else "")
    )


def _cache_root(cache_dir: str | Path | None) -> Path:
    return Path(
        cache_dir
        or os.environ.get("GMD_CACHE_DIR")
        or (Path.home() / ".cache" / "generativemd")
    )


def _bundle_from_so(
    so_path: Path,
    *,
    include_topology: bool,
    skin: float,
    weights_path: Path | None = None,
) -> PotentialBundle:
    so_res = so_path.resolve()
    if weights_path is None:
        w_cand = so_res.with_suffix(".weights.bin")
        weights_path = w_cand if w_cand.is_file() else None
    else:
        weights_path = weights_path.resolve()
    return PotentialBundle(
        so_paths=(so_res,),
        weights_paths=(weights_path,),
        include_topology=include_topology,
        skin_ang=float(skin),
    )


def _import_target_exporter(
    compile_target: str,
    *,
    mode: str,
    missing_cuda_msg: str,
    nvcc_bin: str = "nvcc",
) -> Callable[..., Any]:
    """Import the `generative_compiler.mlip` exporter for ``'both'``, ``'cpu'``, or ``'cuda'``."""
    is_compile = mode == "compile"
    if compile_target == "both":
        mod_name = "generative_compiler.mlip.universal_export"
        fn_name = (
            "compile_mlip_universal_bundle" if is_compile else "export_mlip_universal"
        )
        try:
            fn = getattr(importlib.import_module(mod_name), fn_name)
        except ImportError as exc:
            raise ImportError(
                "Compiling a universal CPU+CUDA MLIP bundle (`target='both'` / `'universal'`) "
                "requires a newer `generative-compiler` with "
                "`generative_compiler.mlip.universal_export`.\n"
                "  • Upgrade via: python -m pip install -U generative-compiler"
            ) from exc
        if shutil.which(nvcc_bin) is None and not Path(nvcc_bin).is_file():
            raise FileNotFoundError(
                f"Compiling a universal CPU+CUDA MLIP bundle (`target='both'`) requires `nvcc` "
                f"on PATH (got nvcc={nvcc_bin!r}); use `target='cpu'` on CPU-only machines."
            )
        return fn
    if compile_target == "cpu":
        mod_name = "generative_compiler.mlip.cpu_export"
        fn_name = "compile_mlip_cpu_bundle" if is_compile else "export_mlip_cpu"
        try:
            return getattr(importlib.import_module(mod_name), fn_name)
        except ImportError as exc:
            raise ImportError(
                "Compiling a CPU/OpenMP MLIP bundle (`target='cpu'`) requires a newer "
                "`generative-compiler` with `generative_compiler.mlip.cpu_export`.\n"
                "  • Upgrade via: python -m pip install -U generative-compiler"
            ) from exc
    fn_name = "compile_mlip_cuda_bundle" if is_compile else "export_mlip_cuda"
    try:
        return getattr(
            importlib.import_module("generative_compiler.mlip.cuda_export"), fn_name
        )
    except ImportError as exc:
        raise ImportError(missing_cuda_msg) from exc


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
        header_src = "".join(
            inspect.getsourcelines(emit_mod.emit_cuda_resident_dynamic_source)[0][:40]
        )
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


def _compile_dual_cutoff(
    *,
    kind: str,
    frontend_tag: str,
    label: str,
    src_target: str,
    resolved_sp: tuple[str, ...],
    precision: str,
    compile_target: str,
    archs: tuple[str, ...],
    cache_dir: str | Path | None,
    skin: float,
    include_topology: bool,
    force_recompile: bool,
    extra_kwargs: dict[str, Any],
    part_a: tuple[str, Callable[[], tuple[Any, Any]]],
    part_b: tuple[str, Callable[[], tuple[Any, Any]]],
) -> PotentialBundle:
    """Compile and combine a dual-cutoff short/long-range split potential pair."""
    missing_msg = (
        f"AOT-compiling {label} requires `generative-compiler` (and `nvcc` for target='cuda', "
        "or a C++17 compiler for target='cpu')."
    )
    base_key = {
        "frontend": frontend_tag,
        "target": _file_signature(src_target),
        "compile_target": compile_target,
        "species": resolved_sp,
        "precision": precision,
        "archs": archs,
        "extra": {k: str(v) for k, v in sorted(extra_kwargs.items())},
    }
    bundles = [
        _compile_or_load_cached_bundle(
            kind=kind,
            tag=tag,
            key_dict={**base_key, "part": tag},
            species=resolved_sp,
            precision=precision,
            compile_target=compile_target,
            archs=archs,
            cache_dir=cache_dir,
            skin=skin,
            include_topology=include_topology if idx == 0 else False,
            force_recompile=force_recompile,
            trace_fn=trace_fn,
            missing_compiler_msg=missing_msg,
        )
        for idx, (tag, trace_fn) in enumerate((part_a, part_b))
    ]
    return bundles[0] + bundles[1]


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

    # Auto-dispatch unmodified in-memory PyTorch nn.Module or Flax/JAX module.
    if spec is not None and not isinstance(spec, (str, Path)):
        common_fw: dict[str, Any] = {
            "species": species,
            "precision": precision,
            "target": target,
            "cuda_archs": cuda_archs,
            "cache_dir": cache_dir,
            "skin": skin,
            "include_topology": include_topology,
            "force_recompile": force_recompile,
            **frontend_kwargs,
        }
        if (
            hasattr(spec, "state_dict")
            and callable(spec.state_dict)
            and hasattr(spec, "forward")
        ):
            return torch_potential(spec, **common_fw)
        if (
            hasattr(spec, "apply")
            and callable(spec.apply)
            and ("params" in frontend_kwargs or hasattr(spec, "params"))
        ):
            return jax_potential(spec, **common_fw)

    if spec is None or str(spec).lower() in ("topology", "mm", "classical"):
        return PotentialBundle(
            so_paths=(), weights_paths=(), include_topology=True, skin_ang=float(skin)
        )

    spec_str = str(spec)
    p = Path(spec_str)
    if p.suffix.lower() == ".so":
        if not p.is_file():
            raise FileNotFoundError(
                f"Precompiled potential shared library not found: {p}"
            )
        return PotentialBundle(
            so_paths=(p.resolve(),),
            weights_paths=(
                Path(weights_path).resolve() if weights_path is not None else None,
            ),
            include_topology=include_topology,
            skin_ang=float(skin),
        )

    # Native 3-tier `.pt2` / `.pte` dispatch:
    #   Tier 1: `torch.export.save` ExportedProgram (`models/model.json`) -> zero-PyTorch TensorIR
    #   Tier 2: DeePMD `pt_expt` (`extra/model.json` + optional AOTI) -> dpmodel or Tier 3 fallback
    #   Tier 3: Pure AOTInductor (`data/aotinductor/model/*.wrapper.so`) -> dlopen libtorch adapter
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
            archs = _resolve_compile_archs(compile_target, cuda_archs)
            edge_dt = "float64" if precision == "fp64" else "float32"
            rcut_kw = frontend_kwargs.pop("rcut", None)
            custom_ops_kw = frontend_kwargs.pop("custom_op_handlers", None)
            if frontend_kwargs:
                raise TypeError(
                    f"Unexpected keyword argument(s) for .pt2/.pte ExportedProgram loading: "
                    f"{sorted(frontend_kwargs)}"
                )
            sp_tuple = tuple(species) if species is not None else None

            custom_ops_sig: str | None = ""
            bypass_cache = False
            if custom_ops_kw is not None:
                h_ops = hashlib.sha256()
                try:
                    _update_fingerprint(h_ops, ("pt2_custom_ops", custom_ops_kw), {})
                    custom_ops_sig = h_ops.hexdigest()[:16]
                except _UnfingerprintableTargetError:
                    custom_ops_sig, bypass_cache = None, True

            def _trace_pt2_ep() -> tuple[Any, Any]:
                try:
                    pt2_mod = importlib.import_module("generative_compiler.pt2_export")
                except ImportError as exc:
                    raise ImportError(
                        "Compiling a `torch.export.save` (.pt2/.pte) ExportedProgram requires a "
                        "newer `generative-compiler` with `generative_compiler.pt2_export` "
                        "(zero PyTorch required). Upgrade via `pip install -U generative-compiler`."
                    ) from exc
                return pt2_mod.trace_pt2_edge_mlip(
                    p,
                    rcut=float(rcut_kw) if rcut_kw is not None else None,
                    species=sp_tuple,
                    edge_dtype=edge_dt,
                    custom_op_handlers=custom_ops_kw,
                )

            if sp_tuple is not None:
                resolved_sp: tuple[str, ...] = sp_tuple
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

            return _compile_or_load_cached_bundle(
                kind="pt2_export",
                tag=_sanitize_tag(p.stem, "pt2"),
                key_dict={
                    "frontend": "pt2_export_v1",
                    "target": _file_signature(p),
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

        # Tier 3 (explicit `backend='aoti'`, pure AOTI, or Tier 2 fallback when deepmd is absent).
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

            use_aoti = _ilu.find_spec("deepmd") is None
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
        if fe_in == "pt2":
            frontend = "deepmd"

    fe, src_target = (
        _infer_frontend(spec_str) if frontend is None else (frontend.lower(), spec_str)
    )
    compile_target = _resolve_compile_target(target)
    precision = _validate_precision(precision, compile_target=compile_target)
    archs = _resolve_compile_archs(compile_target, cuda_archs)
    sp_tuple = tuple(species) if species is not None else None
    edge_dt = "float64" if precision == "fp64" else "float32"

    # Dual-cutoff fast paths: split short-range many-body terms from long-range 2-body terms
    # so each sub-model builds its own exact-rcut CELL_AUTO neighbor list on GPU.
    dual_ctx: dict[str, Any] = {
        "src_target": src_target,
        "precision": precision,
        "compile_target": compile_target,
        "archs": archs,
        "cache_dir": cache_dir,
        "skin": skin,
        "include_topology": include_topology,
        "force_recompile": force_recompile,
    }
    if fe == "reaxff" and bool(frontend_kwargs.get("split_vdw", True)):
        extra = {k: v for k, v in frontend_kwargs.items() if k != "split_vdw"}
        from ..potentials.ff.reaxff import (
            _resolve_reaxff_params,
            load_and_trace_reaxff_bo,
            load_and_trace_reaxff_vdw,
        )

        _, resolved_sp, _ = _resolve_reaxff_params(src_target, sp_tuple)
        return _compile_dual_cutoff(
            kind="reaxff",
            frontend_tag="reaxff_dual_v1",
            label="ReaxFF",
            resolved_sp=resolved_sp,
            extra_kwargs=extra,
            part_a=(
                "bo",
                lambda: load_and_trace_reaxff_bo(
                    src_target, species=resolved_sp, edge_dtype=edge_dt, **extra
                ),
            ),
            part_b=(
                "vdw",
                lambda: load_and_trace_reaxff_vdw(
                    src_target, species=resolved_sp, edge_dtype=edge_dt, **extra
                ),
            ),
            **dual_ctx,
        )

    if fe == "vashishta" and bool(frontend_kwargs.get("split_2b_3b", True)):
        extra = {k: v for k, v in frontend_kwargs.items() if k != "split_2b_3b"}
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
            if rl.center in resolved_sp
            and rl.nbr1 in resolved_sp
            and rl.nbr2 in resolved_sp
        ]
        if active_rules and (
            max(max(float(rl.r0_1), float(rl.r0_2)) for rl in active_rules)
            < float(vparams.rcut) - 0.1
        ):
            return _compile_dual_cutoff(
                kind="vashishta",
                frontend_tag="vashishta_dual_v1",
                label="Vashishta",
                resolved_sp=resolved_sp,
                extra_kwargs=extra,
                part_a=(
                    "2b",
                    lambda: load_and_trace_vashishta_2b(
                        src_target, species=resolved_sp, edge_dtype=edge_dt, **extra
                    ),
                ),
                part_b=(
                    "3b",
                    lambda: load_and_trace_vashishta_3b(
                        src_target, species=resolved_sp, edge_dtype=edge_dt, **extra
                    ),
                ),
                **dual_ctx,
            )

    if fe == "rebo" and bool(frontend_kwargs.get("split_lj", True)):
        extra = {k: v for k, v in frontend_kwargs.items() if k != "split_lj"}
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
            if (
                float(rparams.dmax[idx_r][:, idx_r].max()) + 0.05
                < float(rparams.rcut) - 0.1
            ):
                return _compile_dual_cutoff(
                    kind="airebo",
                    frontend_tag="airebo_dual_v1",
                    label="AIREBO",
                    resolved_sp=resolved_sp,
                    extra_kwargs=extra,
                    part_a=(
                        "cov",
                        lambda: load_and_trace_rebo_cov(
                            src_target, species=resolved_sp, edge_dtype=edge_dt, **extra
                        ),
                    ),
                    part_b=(
                        "lj",
                        lambda: load_and_trace_airebo_lj(
                            src_target, species=resolved_sp, edge_dtype=edge_dt, **extra
                        ),
                    ),
                    **dual_ctx,
                )

    key_payload = json.dumps(
        {
            "frontend": fe,
            "target": _file_signature(src_target),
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
    tgt_tag = _target_suffix(compile_target)
    out_dir = _cache_root(cache_dir) / f"{fe}{tgt_tag}_{precision}_{digest}"
    model_id = f"gmd_{fe}{tgt_tag}_{digest}"
    cached_so = out_dir / f"{model_id}.so"

    if not force_recompile and cached_so.is_file():
        return _bundle_from_so(cached_so, include_topology=include_topology, skin=skin)

    exporter = _import_target_exporter(
        compile_target,
        mode="export",
        nvcc_bin=str(frontend_kwargs.get("nvcc", "nvcc")),
        missing_cuda_msg=(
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
        ),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    export_kwargs: dict[str, Any] = {
        "frontend": fe,
        "model_id": model_id,
        "precision_mode": precision,
        "weight_storage_dtype": edge_dt,
        "edge_dtype": edge_dt,
        **frontend_kwargs,
    }
    if compile_target != "cpu":
        export_kwargs["cuda_archs"] = archs
    if sp_tuple is not None:
        export_kwargs["species"] = sp_tuple

    art = exporter(src_target, str(out_dir), **export_kwargs)
    return _bundle_from_so(
        Path(art.so_path), include_topology=include_topology, skin=skin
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
    tgt_tag = _target_suffix(compile_target)
    out_dir = (
        _cache_root(cache_dir)
        / f"{kind}_{_BUNDLE_CACHE_SCHEMA_VERSION}_{tag}{tgt_tag}_{precision}_{digest}"
    )
    model_id = f"gmd_{kind}_{_BUNDLE_CACHE_SCHEMA_VERSION}_{tag}{tgt_tag}_{digest}"
    cached_so = out_dir / f"{model_id}.so"

    if not force_recompile and not bypass_cache and cached_so.is_file():
        return _bundle_from_so(cached_so, include_topology=include_topology, skin=skin)

    compiler_fn = _import_target_exporter(
        compile_target, mode="compile", missing_cuda_msg=missing_compiler_msg
    )
    traced, spec = trace_fn()
    out_dir.mkdir(parents=True, exist_ok=True)
    compile_kwargs: dict[str, Any] = {
        "model_id": model_id,
        "species": species,
        "precision_mode": precision,
        "weight_storage_dtype": "float64" if precision == "fp64" else "float32",
    }
    if compile_target != "cpu":
        compile_kwargs["cuda_archs"] = archs
    art = compiler_fn(traced, spec, str(out_dir), **compile_kwargs)
    return _bundle_from_so(
        Path(art.so_path), include_topology=include_topology, skin=skin
    )


def _hash_custom_callable(fn: Callable[..., Any]) -> str | None:
    """Build a deterministic digest from a user Python potential's bytecode, globals, and closure."""
    h = hashlib.sha256()
    try:
        _update_fingerprint(h, ("custom_callable", fn), {})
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
        archs = _resolve_compile_archs(compile_target, cuda_archs)
        fn_tag = _sanitize_tag(name or getattr(user_fn, "__name__", "custom"), "custom")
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
                v_raw = (
                    user_fn(r, xp)
                    if mode_l == "pair"
                    else user_fn(r, g.dst_type_e, g.src_type_e, xp)
                )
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

        fn_hash = (
            f"user:{cache_key}"
            if cache_key is not None
            else _hash_custom_callable(user_fn)
        )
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
            bypass_cache=fn_hash is None,
        )

    return _compile_fn(fn) if fn is not None else _compile_fn


def _hash_framework_target(
    kind_tag: str,
    model_or_fn: Any,
    edge_fn: Callable[..., Any],
    *,
    adapter: str,
    inferred_arch: str,
    params: Any = None,
) -> str | None:
    """Shared deterministic cache fingerprinter for PyTorch and JAX/Flax targets."""
    h = hashlib.sha256()
    seen: dict[int, int] = {}
    try:
        _update_fingerprint(h, (kind_tag, adapter, inferred_arch), seen)
        _update_fingerprint(h, model_or_fn, seen)
        # Include adapter wrapper code when distinct from `model_or_fn` so adapter logic
        # changes invalidate stale bundles without re-traversing cloned state.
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


def _hash_torch_target(
    model_or_fn: Any,
    edge_fn: Callable[..., Any],
    *,
    adapter: str = "auto",
    inferred_arch: str = "",
) -> str | None:
    """Build a deterministic cache digest from PyTorch computation, static config, and weights."""
    return _hash_framework_target(
        "torch_target",
        model_or_fn,
        edge_fn,
        adapter=adapter,
        inferred_arch=inferred_arch,
    )


def _hash_jax_target(
    model_or_fn: Any,
    params: Any,
    edge_fn: Callable[..., Any],
    *,
    adapter: str = "auto",
    inferred_arch: str = "",
) -> str | None:
    """Build a deterministic cache digest from JAX callable, static config, and pytree structure."""
    return _hash_framework_target(
        "jax_target",
        model_or_fn,
        edge_fn,
        adapter=adapter,
        inferred_arch=inferred_arch,
        params=params,
    )


def _compile_adapted_mlip(
    *,
    kind: str,
    default_tag: str,
    adapter: str,
    inferred_arch: str,
    rc: float,
    sp_tuple: tuple[str, ...],
    precision: str,
    compile_target: str,
    cuda_archs: tuple[str, ...] | list[str] | None,
    cache_dir: str | Path | None,
    skin: float,
    include_topology: bool,
    name: str | None,
    auto_tabulate_radial_rcut: float | None,
    force_recompile: bool,
    cache_key: str | None,
    target_hash_fn: Callable[[], str | None],
    trace_fn: Callable[[], tuple[Any, Any]],
    missing_compiler_msg: str,
) -> PotentialBundle:
    archs = _resolve_compile_archs(compile_target, cuda_archs)
    tag = _sanitize_tag(name or inferred_arch, default_tag)
    target_hash = f"user:{cache_key}" if cache_key is not None else target_hash_fn()
    return _compile_or_load_cached_bundle(
        kind=kind,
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
        trace_fn=trace_fn,
        missing_compiler_msg=missing_compiler_msg,
        bypass_cache=target_hash is None,
    )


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
    """
    compile_target = _resolve_compile_target(target)
    precision = _validate_precision(precision, compile_target=compile_target)
    edge_dt = "float64" if precision == "fp64" else "float32"
    from .torch_adapters import adapt_torch_mlip

    edge_fn, rc, sp_tuple, inferred_arch = adapt_torch_mlip(
        model_or_fn, adapter=adapter, rcut=rcut, species=species, edge_dtype=edge_dt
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

    return _compile_adapted_mlip(
        kind="torch",
        default_tag="torch_mlip",
        adapter=adapter,
        inferred_arch=inferred_arch,
        rc=rc,
        sp_tuple=sp_tuple,
        precision=precision,
        compile_target=compile_target,
        cuda_archs=cuda_archs,
        cache_dir=cache_dir,
        skin=skin,
        include_topology=include_topology,
        name=name,
        auto_tabulate_radial_rcut=auto_tabulate_radial_rcut,
        force_recompile=force_recompile,
        cache_key=cache_key,
        target_hash_fn=lambda: _hash_torch_target(
            model_or_fn, edge_fn, adapter=adapter, inferred_arch=inferred_arch
        ),
        trace_fn=_trace_torch,
        missing_compiler_msg=(
            "Compiling a PyTorch MLIP with `gmd.torch_potential` requires "
            "`generative-compiler` (with `torch_fx`), PyTorch, and `nvcc` on PATH."
        ),
    )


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
    """
    compile_target = _resolve_compile_target(target)
    precision = _validate_precision(precision, compile_target=compile_target)
    edge_dt = "float64" if precision == "fp64" else "float32"
    from .jax_adapters import adapt_jax_mlip

    edge_fn, rc, sp_tuple, inferred_arch = adapt_jax_mlip(
        model_or_fn, params=params, adapter=adapter, rcut=rcut, species=species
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

    return _compile_adapted_mlip(
        kind="jax",
        default_tag="jax_mlip",
        adapter=adapter,
        inferred_arch=inferred_arch,
        rc=rc,
        sp_tuple=sp_tuple,
        precision=precision,
        compile_target=compile_target,
        cuda_archs=cuda_archs,
        cache_dir=cache_dir,
        skin=skin,
        include_topology=include_topology,
        name=name,
        auto_tabulate_radial_rcut=auto_tabulate_radial_rcut,
        force_recompile=force_recompile,
        cache_key=cache_key,
        target_hash_fn=lambda: _hash_jax_target(
            model_or_fn, params, edge_fn, adapter=adapter, inferred_arch=inferred_arch
        ),
        trace_fn=_trace_jax,
        missing_compiler_msg=(
            "Compiling a JAX MLIP with `gmd.jax_potential` requires "
            "`generative-compiler` (with `jax_jaxpr`), JAX, and `nvcc` on PATH."
        ),
    )


def setup_gqc_compiler(
    *,
    src_dir: str | Path | None = None,
    repo_url: str = "https://github.com/jinzhezenggroup/generative-compiler.git",
    branch: str = "main",
    update: bool = False,
    pth_dir: str | Path | None = None,
) -> Path:
    """Install/link the standalone `generative-compiler` TensorIR compiler from GitHub."""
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
        if purelib := sysconfig.get_path("purelib"):
            candidates.append(Path(purelib))
        candidates.append(Path(site.getusersitepackages()))

    for target_site in candidates:
        try:
            target_site.mkdir(parents=True, exist_ok=True)
            cand = target_site / "generativemd_gqc_compiler.pth"
            cand.write_text(f"{py_dir}\n", encoding="utf-8")
            if str(py_dir) not in sys.path:
                sys.path.insert(0, str(py_dir))
            return cand
        except OSError:
            continue

    raise PermissionError(
        f"Could not write `generativemd_gqc_compiler.pth` to any site-packages directory ({candidates}); "
        f"set PYTHONPATH={py_dir} instead."
    )
