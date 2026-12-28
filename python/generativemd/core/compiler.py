"""Ahead-of-Time potential compilation, disk caching, and composable PotentialBundle API."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import site
import subprocess
import sys
import sysconfig
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload

from ..potentials import POTENTIAL_MODULES

_KNOWN_FRONTENDS = frozenset(POTENTIAL_MODULES)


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
        return self.scales if len(self.scales) == len(self.so_paths) else (1.0,) * len(self.so_paths)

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
            raise ValueError("Spatial domain decomposition does not support QM/MM embedding")
        if any(scale != 1.0 for scale in self.resolved_scales()):
            raise ValueError("Spatial domain decomposition requires unit model scale")
        if any(self.resolved_dprc_modes()):
            raise ValueError("Spatial domain decomposition does not support DPRc")
        if any(atoms is not None for atoms in self.resolved_active_atoms()):
            raise ValueError("Spatial domain decomposition does not support atom subsets")
        if any(species is not None for species in self.resolved_active_species()):
            raise ValueError("Spatial domain decomposition does not support species subsets")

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
        sp_tuple = (species,) if isinstance(species, str) else tuple(str(s) for s in species)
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
            raise ValueError("Cannot combine two PotentialBundles that both specify a QM/MM engine")
        return PotentialBundle(
            so_paths=self.so_paths + other.so_paths,
            weights_paths=self.weights_paths + other.weights_paths,
            scales=self.resolved_scales() + other.resolved_scales(),
            active_species=self.resolved_active_species() + other.resolved_active_species(),
            active_atoms=self.resolved_active_atoms() + other.resolved_active_atoms(),
            dprc_modes=self.resolved_dprc_modes() + other.resolved_dprc_modes(),
            dprc_env_cutoffs=self.resolved_dprc_env_cutoffs() + other.resolved_dprc_env_cutoffs(),
            dprc_atom_types=self.resolved_dprc_atom_types() + other.resolved_dprc_atom_types(),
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
    return PotentialBundle(qmmm=cfg, include_topology=bool(include_topology), skin_ang=float(skin))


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
    if suf in (".pt", ".pth", ".dp", ".pb", ".jax") or (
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


def potential(
    spec: Any = None,
    *,
    frontend: str | None = None,
    species: list[str] | tuple[str, ...] | None = None,
    precision: str = "fp32",
    cuda_archs: tuple[str, ...] | list[str] | None = None,
    cache_dir: str | Path | None = None,
    weights_path: str | Path | None = None,
    skin: float = 1.0,
    include_topology: bool = True,
    force_recompile: bool = False,
    **frontend_kwargs: object,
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
        if hasattr(spec, "state_dict") and callable(spec.state_dict) and hasattr(spec, "forward"):
            return torch_potential(
                spec,
                species=species,
                precision=precision,
                cuda_archs=cuda_archs,
                cache_dir=cache_dir,
                skin=skin,
                include_topology=include_topology,
                force_recompile=force_recompile,
                **frontend_kwargs,  # type: ignore[arg-type]
            )
        if hasattr(spec, "apply") and callable(spec.apply) and (
            "params" in frontend_kwargs or hasattr(spec, "params")
        ):
            return jax_potential(
                spec,
                species=species,
                precision=precision,
                cuda_archs=cuda_archs,
                cache_dir=cache_dir,
                skin=skin,
                include_topology=include_topology,
                force_recompile=force_recompile,
                **frontend_kwargs,  # type: ignore[arg-type]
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
            raise FileNotFoundError(f"Precompiled potential shared library not found: {p}")
        wp = Path(weights_path).resolve() if weights_path is not None else None
        return PotentialBundle(
            so_paths=(p.resolve(),),
            weights_paths=(wp,),
            include_topology=include_topology,
            skin_ang=float(skin),
        )

    if frontend is None:
        fe, target = _infer_frontend(spec_str)
    else:
        fe, target = frontend.lower(), spec_str

    archs = tuple(str(a).removeprefix("sm_") for a in (cuda_archs or (detect_cuda_arch(),)))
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

        _, resolved_sp, _ = _resolve_reaxff_params(target, sp_tuple)
        edge_dt = "float64" if precision == "fp64" else "float32"
        file_sig = str(target)
        tp = Path(file_sig)
        if tp.is_file():
            st = tp.stat()
            file_sig = f"{tp.resolve()}:{st.st_size}:{st.st_mtime_ns}"
        missing_msg = (
            "AOT-compiling ReaxFF requires `generative-compiler` and `nvcc` on PATH."
        )
        base_key = {
            "frontend": "reaxff_dual_v1",
            "target": file_sig,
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
            archs=archs,
            cache_dir=cache_dir,
            skin=skin,
            include_topology=include_topology,
            force_recompile=force_recompile,
            trace_fn=lambda: load_and_trace_reaxff_bo(
                target, species=resolved_sp, edge_dtype=edge_dt, **extra_reax
            ),
            missing_compiler_msg=missing_msg,
        )
        vdw_bundle = _compile_or_load_cached_bundle(
            kind="reaxff",
            tag="vdw",
            key_dict={**base_key, "part": "vdw"},
            species=resolved_sp,
            precision=precision,
            archs=archs,
            cache_dir=cache_dir,
            skin=skin,
            include_topology=False,
            force_recompile=force_recompile,
            trace_fn=lambda: load_and_trace_reaxff_vdw(
                target, species=resolved_sp, edge_dtype=edge_dt, **extra_reax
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

        vparams = load_vashishta_params(target)
        resolved_sp = sp_tuple if sp_tuple is not None else vparams.species
        active_rules = [
            rl
            for rl in vparams.triplets
            if (rl.center in resolved_sp and rl.nbr1 in resolved_sp and rl.nbr2 in resolved_sp)
        ]
        if active_rules:
            rcut_3b = max(max(float(rl.r0_1), float(rl.r0_2)) for rl in active_rules)
            if rcut_3b < float(vparams.rcut) - 0.1:
                edge_dt = "float64" if precision == "fp64" else "float32"
                file_sig = str(target)
                tp = Path(file_sig)
                if tp.is_file():
                    st = tp.stat()
                    file_sig = f"{tp.resolve()}:{st.st_size}:{st.st_mtime_ns}"
                missing_msg = (
                    "AOT-compiling Vashishta requires `generative-compiler` and `nvcc` on PATH."
                )
                base_key = {
                    "frontend": "vashishta_dual_v1",
                    "target": file_sig,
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
                    archs=archs,
                    cache_dir=cache_dir,
                    skin=skin,
                    include_topology=include_topology,
                    force_recompile=force_recompile,
                    trace_fn=lambda: load_and_trace_vashishta_2b(
                        target, species=resolved_sp, edge_dtype=edge_dt, **extra_v
                    ),
                    missing_compiler_msg=missing_msg,
                )
                b_3b = _compile_or_load_cached_bundle(
                    kind="vashishta",
                    tag="3b",
                    key_dict={**base_key, "part": "3b"},
                    species=resolved_sp,
                    precision=precision,
                    archs=archs,
                    cache_dir=cache_dir,
                    skin=skin,
                    include_topology=False,
                    force_recompile=force_recompile,
                    trace_fn=lambda: load_and_trace_vashishta_3b(
                        target, species=resolved_sp, edge_dtype=edge_dt, **extra_v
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

        rparams = load_rebo_params(target)
        resolved_sp = (
            sp_tuple
            if sp_tuple is not None
            else (("C",) if str(target).strip().lower() == "c_rebo" else rparams.species)
        )
        if rparams.include_lj:
            idx_r = [rparams.species.index(s) for s in resolved_sp]
            rcut_cov = float(rparams.dmax[idx_r][:, idx_r].max()) + 0.05
            if rcut_cov < float(rparams.rcut) - 0.1:
                edge_dt = "float64" if precision == "fp64" else "float32"
                file_sig = str(target)
                tp = Path(file_sig)
                if tp.is_file():
                    st = tp.stat()
                    file_sig = f"{tp.resolve()}:{st.st_size}:{st.st_mtime_ns}"
                missing_msg = (
                    "AOT-compiling AIREBO requires `generative-compiler` and `nvcc` on PATH."
                )
                base_key = {
                    "frontend": "airebo_dual_v1",
                    "target": file_sig,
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
                    archs=archs,
                    cache_dir=cache_dir,
                    skin=skin,
                    include_topology=include_topology,
                    force_recompile=force_recompile,
                    trace_fn=lambda: load_and_trace_rebo_cov(
                        target, species=resolved_sp, edge_dtype=edge_dt, **extra_r
                    ),
                    missing_compiler_msg=missing_msg,
                )
                b_lj = _compile_or_load_cached_bundle(
                    kind="airebo",
                    tag="lj",
                    key_dict={**base_key, "part": "lj"},
                    species=resolved_sp,
                    precision=precision,
                    archs=archs,
                    cache_dir=cache_dir,
                    skin=skin,
                    include_topology=False,
                    force_recompile=force_recompile,
                    trace_fn=lambda: load_and_trace_airebo_lj(
                        target, species=resolved_sp, edge_dtype=edge_dt, **extra_r
                    ),
                    missing_compiler_msg=missing_msg,
                )
                return b_cov + b_lj

    # Compute deterministic cache key including file digest (when target is an existing file).
    file_sig = target
    tp = Path(target)
    if tp.is_file():
        st = tp.stat()
        file_sig = f"{tp.resolve()}:{st.st_size}:{st.st_mtime_ns}"

    key_payload = json.dumps(
        {
            "frontend": fe,
            "target": file_sig,
            "species": sp_tuple,
            "precision": precision,
            "archs": archs,
            "extra": frontend_kwargs,
        },
        sort_keys=True,
        default=str,
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:16]
    root = Path(cache_dir or os.environ.get("GMD_CACHE_DIR") or (Path.home() / ".cache" / "generativemd"))
    out_dir = root / f"{fe}_{precision}_{digest}"
    model_id = f"gmd_{fe}_{digest}"
    cached_so = out_dir / f"{model_id}.so"
    cached_w = out_dir / f"{model_id}.weights.bin"

    if not force_recompile and cached_so.is_file():
        return PotentialBundle(
            so_paths=(cached_so.resolve(),),
            weights_paths=(cached_w.resolve() if cached_w.is_file() else None,),
            include_topology=include_topology,
            skin_ang=float(skin),
        )

    try:
        from generative_compiler.mlip.cuda_export import export_mlip_cuda
    except ImportError as exc:
        raise ImportError(
            "AOT-compiling a potential requires the standalone Generative Compiler "
            "(`generative-compiler`, Apache-2.0 WITH LLVM-exception) and `nvcc` on PATH.\n"
            "  • Recommended one-command install:\n"
            "      python -m pip install -e \".[compiler]\"\n"
            "  • Or install directly from PyPI:\n"
            "      python -m pip install generative-compiler\n"
            "  • Or clone into ~/.cache/generativemd via:\n"
            "      gmd-py setup-compiler\n"
            "  • Or pass a precompiled `<model>.so` bundle, which requires zero compiler at runtime."
        ) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, object] = {
        "frontend": fe,
        "model_id": model_id,
        "precision_mode": precision,
        "cuda_archs": archs,
        "edge_dtype": "float64" if precision == "fp64" else "float32",
        **frontend_kwargs,
    }
    if sp_tuple is not None:
        kwargs["species"] = sp_tuple

    art = export_mlip_cuda(target, str(out_dir), **kwargs)  # type: ignore[arg-type]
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
) -> PotentialBundle:
    """Shared SHA-256 disk-cache lookup & TensorIR -> CUDA `.so` compilation pipeline."""
    digest = hashlib.sha256(json.dumps(key_dict, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    root = Path(
        cache_dir or os.environ.get("GMD_CACHE_DIR") or (Path.home() / ".cache" / "generativemd")
    )
    out_dir = root / f"{kind}_{tag}_{precision}_{digest}"
    model_id = f"gmd_{kind}_{tag}_{digest}"
    cached_so = out_dir / f"{model_id}.so"
    cached_w = out_dir / f"{model_id}.weights.bin"

    if not force_recompile and cached_so.is_file():
        return PotentialBundle(
            so_paths=(cached_so.resolve(),),
            weights_paths=(cached_w.resolve() if cached_w.is_file() else None,),
            include_topology=include_topology,
            skin_ang=float(skin),
        )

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


def _hash_custom_callable(fn: Callable[..., Any]) -> str:
    """Build a deterministic digest from a user Python potential's source/bytecode & closure."""
    h = hashlib.sha256()
    try:
        h.update(inspect.getsource(fn).encode("utf-8"))
    except (OSError, TypeError):
        code = getattr(fn, "__code__", None)
        if code is not None:
            h.update(code.co_code)
            h.update(repr(code.co_consts).encode("utf-8"))
            h.update(repr(code.co_names).encode("utf-8"))
        else:
            h.update(repr(fn).encode("utf-8"))
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            h.update(repr(cell.cell_contents).encode("utf-8"))
        except ValueError:
            pass
    return h.hexdigest()[:16]


@overload
def custom_potential(
    fn: Callable[..., Any],
    *,
    rcut: float,
    species: list[str] | tuple[str, ...],
    mode: str = "pair",
    precision: str = "fp32",
    cuda_archs: tuple[str, ...] | list[str] | None = None,
    cache_dir: str | Path | None = None,
    skin: float = 1.0,
    include_topology: bool = False,
    include_src_idx: bool = True,
    name: str | None = None,
    force_recompile: bool = False,
) -> PotentialBundle: ...


@overload
def custom_potential(
    fn: None = None,
    *,
    rcut: float,
    species: list[str] | tuple[str, ...],
    mode: str = "pair",
    precision: str = "fp32",
    cuda_archs: tuple[str, ...] | list[str] | None = None,
    cache_dir: str | Path | None = None,
    skin: float = 1.0,
    include_topology: bool = False,
    include_src_idx: bool = True,
    name: str | None = None,
    force_recompile: bool = False,
) -> Callable[[Callable[..., Any]], PotentialBundle]: ...


def custom_potential(
    fn: Callable[..., Any] | None = None,
    *,
    rcut: float,
    species: list[str] | tuple[str, ...],
    mode: str = "pair",
    precision: str = "fp32",
    cuda_archs: tuple[str, ...] | list[str] | None = None,
    cache_dir: str | Path | None = None,
    skin: float = 1.0,
    include_topology: bool = False,
    include_src_idx: bool = True,
    name: str | None = None,
    force_recompile: bool = False,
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
        raise ValueError(f"Unknown custom_potential mode {mode!r} (expected 'pair', 'pair_species', or 'graph')")

    def _compile_fn(user_fn: Callable[..., Any]) -> PotentialBundle:
        archs = tuple(str(a).removeprefix("sm_") for a in (cuda_archs or (detect_cuda_arch(),)))
        fn_tag = (name or getattr(user_fn, "__name__", "custom")).replace("<", "").replace(">", "")
        fn_tag = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in fn_tag) or "custom"
        edge_dt = "float64" if precision == "fp64" else "float32"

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
                    xp.zeros((g.n_atoms,), dtype=edge_dt), g.dst_idx, 0.5 * v_edge, axis=0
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

        return _compile_or_load_cached_bundle(
            kind="custom",
            tag=fn_tag,
            key_dict={
                "fn_hash": _hash_custom_callable(user_fn),
                "name": fn_tag,
                "mode": mode_l,
                "rcut": rc,
                "species": sp_tuple,
                "precision": precision,
                "archs": archs,
                "include_src_idx": bool(include_src_idx),
            },
            species=sp_tuple,
            precision=precision,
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
        )

    if fn is not None:
        return _compile_fn(fn)
    return _compile_fn


def _hash_torch_target(model_or_fn: Any, edge_fn: Callable[..., Any]) -> str:
    """Build a deterministic cache digest from PyTorch parameter values and callable identity."""
    h = hashlib.sha256()
    h.update(f"{type(model_or_fn).__module__}.{type(model_or_fn).__qualname__}".encode())
    params_seen = False
    if hasattr(model_or_fn, "state_dict") and callable(model_or_fn.state_dict):
        for k, v in sorted(model_or_fn.state_dict().items()):
            params_seen = True
            h.update(k.encode("utf-8"))
            if hasattr(v, "detach"):
                arr = v.detach().cpu().numpy()
                h.update(str(arr.shape).encode("utf-8"))
                h.update(str(arr.dtype).encode("utf-8"))
                h.update(arr.tobytes())
    if not params_seen:
        h.update(_hash_custom_callable(edge_fn).encode("utf-8"))
    return h.hexdigest()[:16]


def torch_potential(
    model_or_fn: Any,
    *,
    rcut: float | None = None,
    species: list[str] | tuple[str, ...] | None = None,
    adapter: str = "auto",
    precision: str = "fp32",
    cuda_archs: tuple[str, ...] | list[str] | None = None,
    cache_dir: str | Path | None = None,
    skin: float = 1.0,
    include_topology: bool = False,
    name: str | None = None,
    auto_tabulate_radial_rcut: float | None = None,
    force_recompile: bool = False,
) -> PotentialBundle:
    """Compile an unmodified PyTorch MLIP ``nn.Module`` or function directly into a CUDA ``.so``.

    Uses ``generative_compiler.torch_fx.trace_torch_edge_mlip`` to lower PyTorch's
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
    edge_dt = "float64" if precision == "fp64" else "float32"
    from .torch_adapters import adapt_torch_mlip

    edge_fn, rc, sp_tuple, inferred_arch = adapt_torch_mlip(
        model_or_fn,
        adapter=adapter,
        rcut=rcut,
        species=species,
        edge_dtype=edge_dt,
    )
    archs = tuple(str(a).removeprefix("sm_") for a in (cuda_archs or (detect_cuda_arch(),)))
    tag_raw = name or inferred_arch
    tag = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(tag_raw)) or "torch_mlip"

    def _trace_torch() -> tuple[Any, Any]:
        from generative_compiler.torch_fx import trace_torch_edge_mlip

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

    return _compile_or_load_cached_bundle(
        kind="torch",
        tag=tag,
        key_dict={
            "target_hash": _hash_torch_target(model_or_fn, edge_fn),
            "tag": tag,
            "rcut": rc,
            "species": sp_tuple,
            "precision": precision,
            "archs": archs,
            "auto_tabulate": auto_tabulate_radial_rcut,
        },
        species=sp_tuple,
        precision=precision,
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
    )


def _hash_jax_target(model_or_fn: Any, params: Any, edge_fn: Callable[..., Any]) -> str:
    """Build a deterministic cache digest from JAX pytree parameters and callable identity."""
    import numpy as np

    h = hashlib.sha256()
    h.update(f"{type(model_or_fn).__module__}.{type(model_or_fn).__qualname__}".encode())
    if inspect.isfunction(model_or_fn):
        h.update(_hash_custom_callable(model_or_fn).encode("utf-8"))
    elif callable(model_or_fn):
        h.update(_hash_custom_callable(type(model_or_fn).__call__).encode("utf-8"))
    else:
        h.update(_hash_custom_callable(edge_fn).encode("utf-8"))
    if params is not None:
        try:
            import jax

            leaves = jax.tree_util.tree_leaves(params)
        except (ImportError, TypeError, ValueError):
            leaves = [params]
        for leaf in leaves:
            if hasattr(leaf, "__array__") or isinstance(leaf, (int, float, bool, np.number)):
                arr = np.asarray(leaf)
                h.update(str(arr.shape).encode("utf-8"))
                h.update(str(arr.dtype).encode("utf-8"))
                h.update(arr.tobytes())
            else:
                h.update(repr(leaf).encode("utf-8"))
    return h.hexdigest()[:16]


def jax_potential(
    model_or_fn: Any,
    *,
    params: Any = None,
    rcut: float | None = None,
    species: list[str] | tuple[str, ...] | None = None,
    adapter: str = "auto",
    precision: str = "fp32",
    cuda_archs: tuple[str, ...] | list[str] | None = None,
    cache_dir: str | Path | None = None,
    skin: float = 1.0,
    include_topology: bool = False,
    name: str | None = None,
    auto_tabulate_radial_rcut: float | None = None,
    force_recompile: bool = False,
) -> PotentialBundle:
    """Compile an unmodified JAX / Flax / GRACE MLIP directly into a standalone CUDA ``.so``.

    Uses ``generative_compiler.jax_jaxpr.trace_jax_edge_mlip`` to lower JAX's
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
    edge_dt = "float64" if precision == "fp64" else "float32"
    from .jax_adapters import adapt_jax_mlip

    edge_fn, rc, sp_tuple, inferred_arch = adapt_jax_mlip(
        model_or_fn,
        params=params,
        adapter=adapter,
        rcut=rcut,
        species=species,
    )
    archs = tuple(str(a).removeprefix("sm_") for a in (cuda_archs or (detect_cuda_arch(),)))
    tag_raw = name or inferred_arch
    tag = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(tag_raw)) or "jax_mlip"

    def _trace_jax() -> tuple[Any, Any]:
        from generative_compiler.jax_jaxpr import trace_jax_edge_mlip

        return trace_jax_edge_mlip(
            edge_fn,
            rcut=rc,
            species=sp_tuple,
            architecture=inferred_arch,
            edge_dtype=edge_dt,
            include_src_idx=True,
            auto_tabulate_radial_rcut=auto_tabulate_radial_rcut,
        )

    return _compile_or_load_cached_bundle(
        kind="jax",
        tag=tag,
        key_dict={
            "target_hash": _hash_jax_target(model_or_fn, params, edge_fn),
            "tag": tag,
            "rcut": rc,
            "species": sp_tuple,
            "precision": precision,
            "archs": archs,
            "auto_tabulate": auto_tabulate_radial_rcut,
        },
        species=sp_tuple,
        precision=precision,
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
        data_home = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
        gqc_root = (data_home / "generativemd" / "generative-compiler").resolve()
        if not (gqc_root / ".git").exists():
            gqc_root.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "--depth", "1", "--branch", branch, repo_url, str(gqc_root)],
                check=True,
            )
        elif update:
            subprocess.run(["git", "-C", str(gqc_root), "pull", "--ff-only"], check=True)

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
