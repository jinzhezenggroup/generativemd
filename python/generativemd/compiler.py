"""Ahead-of-Time potential compilation, disk caching, and composable PotentialBundle API."""

from __future__ import annotations

import hashlib
import json
import os
import site
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from pathlib import Path

_KNOWN_FRONTENDS = {
    "deepmd", "dpa4", "dpa4c", "dpa45", "sea", "se_e2_a",
    "nep", "nep4", "mace", "sevennet", "orb_v3",
    "ani", "ani2x", "nequip", "painn", "grace", "esen",
    "lj", "sw", "eam", "tersoff", "reaxff", "born_mayer_tt", "dmff_tt",
}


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
class PotentialBundle:
    """Compiled potential bundle(s) and topology flag ready for ``gmd.Simulation``.

    Supports ``+`` composition (e.g. ``pot_mlip + pot_zbl`` or ``pot_mlip + gmd.potential("topology")``)
    so multiple compiled ``.so`` models and/or molecular topology terms evaluate additively on GPU.
    """

    so_paths: tuple[Path, ...] = ()
    weights_paths: tuple[Path | None, ...] = ()
    include_topology: bool = True
    skin_ang: float = 1.0

    @property
    def so_path(self) -> Path | None:
        return self.so_paths[0] if self.so_paths else None

    def __add__(self, other: PotentialBundle) -> PotentialBundle:
        if not isinstance(other, PotentialBundle):
            return NotImplemented
        return PotentialBundle(
            so_paths=self.so_paths + other.so_paths,
            weights_paths=self.weights_paths + other.weights_paths,
            include_topology=self.include_topology or other.include_topology,
            skin_ang=max(self.skin_ang, other.skin_ang),
        )


def _infer_frontend(spec: str) -> tuple[str, str]:
    """Infer `(frontend, target_arg)` from a file path, `frontend:target` URI, or preset string."""
    if ":" in spec and not Path(spec).exists():
        fe, arg = spec.split(":", 1)
        if fe.lower() in _KNOWN_FRONTENDS:
            return fe.lower(), arg

    low = spec.lower()
    if low in _KNOWN_FRONTENDS:
        default_presets = {
            "lj": "ar",
            "sw": "si",
            "eam": "cu",
            "tersoff": "si",
            "reaxff": "cho",
            "born_mayer_tt": "ar_sapt",
            "dmff_tt": "ar_sapt",
            "ani": "ani2x",
            "grace": "grace-1l",
        }
        return low, default_presets.get(low, spec)

    p = Path(spec)
    suf = p.suffix.lower()
    if suf in (".pt", ".pth", ".pb"):
        return "deepmd", spec
    if suf == ".txt" or "nep" in p.name.lower():
        return "nep", spec
    if suf == ".sw":
        return "sw", spec
    if ".eam" in p.name.lower():
        return "eam", spec
    if suf == ".tersoff":
        return "tersoff", spec
    if suf == ".model":
        return "mace", spec
    raise ValueError(
        f"Cannot auto-infer potential frontend for {spec!r}; pass explicit `frontend=...` "
        f"(one of {sorted(_KNOWN_FRONTENDS)}) or a precompiled `.so` bundle."
    )


def potential(
    spec: str | Path | PotentialBundle | None = None,
    *,
    frontend: str | None = None,
    species: list[str] | tuple[str, ...] | None = None,
    precision: str = "fp16",
    cuda_archs: tuple[str, ...] | list[str] | None = None,
    cache_dir: str | Path | None = None,
    weights_path: str | Path | None = None,
    skin: float = 1.0,
    include_topology: bool = True,
    force_recompile: bool = False,
) -> PotentialBundle:
    """Load a precompiled ``.so`` potential or AOT-compile & disk-cache any potential via GenerativeQC.

    Examples
    --------
    - Precompiled bundle: ``gmd.potential("dpa4c_air_fp16.so")``
    - Auto-compiled checkpoint: ``gmd.potential("DPA4C-Air.pt", precision="fp16")``
    - Built-in Array-API force field: ``gmd.potential("si", frontend="sw", precision="fp32")``
    - Pure AMBER / GROMACS molecular topology: ``gmd.potential("topology")`` (or ``None``)
    """
    if isinstance(spec, PotentialBundle):
        return spec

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
        },
        sort_keys=True,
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
        from generativeqc.mlip.cuda_export import export_mlip_cuda
    except ImportError as exc:
        raise ImportError(
            "AOT-compiling a potential requires the latest GenerativeQC TensorIR compiler "
            "(`generativeqc.mlip` + `generativeqc_compiler` from GitHub `master`; note that "
            "PyPI `generativeqc==0.1.1` predates `generativeqc.mlip`) and `nvcc` on PATH.\n"
            "  • Fast 3-second GitHub `master` compiler setup (recommended):\n"
            "      python -m pip install -e \".[compiler]\"\n"
            "      gmd-py setup-compiler\n"
            "  • Or full GenerativeQC wheel build from GitHub source:\n"
            "      git clone https://github.com/jinzhezenggroup/generativeqc.git\n"
            "      GENERATIVEQC_ENABLE_CUDA=OFF python -m pip install ./generativeqc\n"
            "  • Or pass a precompiled `<model>.so` bundle, which requires zero compiler at runtime."
        ) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, object] = {
        "frontend": fe,
        "model_id": model_id,
        "precision_mode": precision,
        "cuda_archs": archs,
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


def setup_gqc_compiler(
    *,
    src_dir: str | Path | None = None,
    repo_url: str = "https://github.com/jinzhezenggroup/generativeqc.git",
    branch: str = "master",
    update: bool = False,
    pth_dir: str | Path | None = None,
) -> Path:
    """Install/link the latest `GenerativeQC` Python TensorIR MLIP compiler from GitHub `master`.

    Because `generativeqc.mlip` and `generativeqc_compiler` are 100% pure Python
    (invoking local `nvcc` directly when compiling `<model>.so`), registering
    `<generativeqc>/python` via a `.pth` file makes the full AOT compiler available
    in ~3 seconds without waiting for `GenerativeQC`'s C++20 quantum-chemistry
    integral build or waiting on a new PyPI release.
    """
    if src_dir is not None:
        gqc_root = Path(src_dir).expanduser().resolve()
    else:
        data_home = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
        gqc_root = (data_home / "generativemd" / "generativeqc").resolve()
        if not (gqc_root / ".git").exists():
            gqc_root.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "--depth", "1", "--branch", branch, repo_url, str(gqc_root)],
                check=True,
            )
        elif update:
            subprocess.run(["git", "-C", str(gqc_root), "pull", "--ff-only"], check=True)

    py_dir = gqc_root / "python"
    if not (py_dir / "generativeqc" / "mlip").is_dir() or not (py_dir / "generativeqc_compiler").is_dir():
        raise FileNotFoundError(
            f"Expected `python/generativeqc/mlip` and `python/generativeqc_compiler` under {gqc_root}"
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
