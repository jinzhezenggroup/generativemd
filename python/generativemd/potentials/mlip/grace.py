"""Pure Array-API GRACE (Graph Atomic Cluster Expansion) frontend.

Supports two modes:
1. **Official pretrained GRACE checkpoints** (``GRACE-1L-OAM``, ``GRACE-2L-OAM``,
   ``GRACE-FS-OAM``, ``GRACE-1L-OMAT``, ``GRACE-2L-OMAT``, ``GRACE-FS-OMAT``,
   etc. via ``tensorpotential`` checkpoint directories ``model.yaml`` +
   ``checkpoint.*``, ``.tar.gz`` archives, official foundation model names, or
   live ``TensorPotential`` / ``TPModel`` / ``TPCalculator`` instances).
   Extracts the exact ``InstructionManager`` DAG, Clebsch-Gordan coupling
   tables, radial bases (``Cheb``, ``SBessel``, ``RadSinBessel``, ``Gaussian``),
   real spherical harmonics, multi-layer equivariant contractions, and trained
   weights into pure NumPy arrays and traces them through :func:`trace_edge_mlip`
   for exact numerical parity against ``tensorpotential``.
2. **Synthetic / user-supplied ``GRACEParams``** (and validated ``.npz``
   parameter archives via :func:`save_mlip_params_npz`). Passing synthetic
   architecture preset names (``"grace"``, ``"grace-1l"``, ``"grace-2l"``)
   fails closed unless ``allow_random_weights=True`` is explicitly passed.
"""

from __future__ import annotations

import math
import os
import tarfile
import tempfile
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generative_compiler.mlip.array_api_trace import TracedMlipProgram
from generative_compiler.mlip.spec import (
    EdgeGraphInputs,
    MlipModelSpec,
    trace_edge_mlip,
)

from .._basis import _real_sph_harm_basis, _stack_channels
from ._param_io import resolve_architecture_mlip_params

# Official GRACE foundation model checkpoint URLs (publicly hosted on Hugging Face,
# no authentication required) mirroring tensorpotential.calculator.foundation_models.
_GRACE_HF_BASE = "https://huggingface.co/AMS-ICAMS-RUB/grace-foundation-models/resolve"
_OFFICIAL_GRACE_CHECKPOINT_URLS: dict[str, str] = {
    "GRACE-FS-OAM": f"{_GRACE_HF_BASE}/kk/checkpoints/GRACE-FS-OAM-checkpoint.tar.gz",
    "GRACE-1L-OAM": f"{_GRACE_HF_BASE}/kk/checkpoints/GRACE-1L-OAM-checkpoint.tar.gz",
    "GRACE-2L-OAM": f"{_GRACE_HF_BASE}/kk/checkpoints/GRACE-2L-OAM-checkpoint.tar.gz",
    "GRACE-FS-OMAT": f"{_GRACE_HF_BASE}/kk/checkpoints/GRACE-FS-OMAT-checkpoint.tar.gz",
    "GRACE-1L-OMAT": f"{_GRACE_HF_BASE}/kk/checkpoints/GRACE-1L-OMAT-checkpoint.tar.gz",
    "GRACE-2L-OMAT": f"{_GRACE_HF_BASE}/kk/checkpoints/GRACE-2L-OMAT-checkpoint.tar.gz",
}


@dataclass(frozen=True)
class GRACEParams:
    species: tuple[str, ...]
    rcut: float
    lmax: int
    n_rad: int
    n_layers: int
    channels: int
    # Pair-species radial mixing weights [n_layers][P, P, n_rad, C]
    rad_mix: tuple[np.ndarray, ...]
    # Layer body-order invariant MLP weights
    mlp_w0: tuple[np.ndarray, ...]
    mlp_b0: tuple[np.ndarray, ...]
    mlp_w1: tuple[np.ndarray, ...]
    mlp_b1: tuple[np.ndarray, ...]
    # Edge modulation from previous layer node features (for layers >= 1)
    edge_mod_w: tuple[np.ndarray, ...]
    readout_w: np.ndarray  # (C, 1)
    readout_b: np.ndarray  # (1,)


def make_grace_preset(
    variant: str = "grace-2l",
    *,
    species: typing.Sequence[str] = ("O", "H"),
    rcut: float = 5.5,
    lmax: int = 3,
    n_rad: int = 8,
    channels: int = 32,
    seed: int = 2026,
) -> GRACEParams:
    sp = tuple(species)
    P, C = len(sp), channels
    n_layers = 1 if "1l" in variant.lower() else 2
    n_l = lmax + 1
    rng = np.random.default_rng(seed)

    def _w(*shape):
        return rng.normal(0.0, 0.2 / math.sqrt(shape[-2]), size=shape).astype(
            np.float64
        )

    rad_mix = tuple(_w(P, P, n_rad, C) for _ in range(n_layers))
    in_dim = n_l * C + C  # power spectrum per l + linear l=0 invariant
    mlp_w0 = tuple(_w(in_dim, C) for _ in range(n_layers))
    mlp_b0 = tuple(np.zeros(C, dtype=np.float64) for _ in range(n_layers))
    mlp_w1 = tuple(_w(C, C) for _ in range(n_layers))
    mlp_b1 = tuple(np.zeros(C, dtype=np.float64) for _ in range(n_layers))
    edge_mod_w = tuple(_w(C, C) for _ in range(max(0, n_layers - 1)))
    return GRACEParams(
        species=sp,
        rcut=rcut,
        lmax=lmax,
        n_rad=n_rad,
        n_layers=n_layers,
        channels=C,
        rad_mix=rad_mix,
        mlp_w0=mlp_w0,
        mlp_b0=mlp_b0,
        mlp_w1=mlp_w1,
        mlp_b1=mlp_b1,
        edge_mod_w=edge_mod_w,
        readout_w=_w(C, 1),
        readout_b=np.zeros(1, dtype=np.float64),
    )


def _silu(tr: typing.Any, x: typing.Any) -> typing.Any:
    """Overflow-free smooth SiLU via algebraic tanh identity."""
    return x * (0.5 * (1.0 + tr.tanh(0.5 * x)))


def _sigmoid(tr: typing.Any, x: typing.Any) -> typing.Any:
    """Overflow-free smooth sigmoid via algebraic tanh identity."""
    return 0.5 * (1.0 + tr.tanh(0.5 * x))


def _grace_activation(tr: typing.Any, x: typing.Any, name: str | None) -> typing.Any:
    """Apply an exact tensorpotential MLP activation function."""
    if name is None or name == "linear":
        return x
    if name == "tanh":
        return tr.tanh(x)
    if name == "silu":
        return _silu(tr, x)
    if name == "sigmoid":
        return _sigmoid(tr, x)
    if name == "silu_n2norm":
        return _silu(tr, x) * 1.6759
    raise ValueError(f"Unsupported GRACE activation: {name!r}")


def _grace_cutoff_poly(x: typing.Any, p: int) -> typing.Any:
    """Exact ``tensorpotential.functions.radial.cutoff_func_p_order_poly``."""
    xp = x
    for _ in range(p - 1):
        xp = xp * x
    xp1 = xp * x
    xp2 = xp1 * x
    a = -(p + 1) * (p + 2) * 0.5
    b = float(p * (p + 2))
    c = -p * (p + 1) * 0.5
    return 1.0 + a * xp + b * xp1 + c * xp2


def _grace_sph_harm_real(
    tr: typing.Any,
    vhat: typing.Any,
    lmax: int,
    *,
    norm: bool = False,
) -> typing.Any:
    """Exact ``tensorpotential.functions.spherical_harmonics.SphericalHarmonics(type='real')``."""
    rx = vhat[:, 0]
    ry = vhat[:, 1]
    rz = vhat[:, 2]

    def lm1d(l_deg: int, m_ord: int) -> int:
        return m_ord + l_deg * (l_deg + 1) // 2

    def lmsh(l_deg: int, m_ord: int) -> int:
        am = abs(m_ord)
        return l_deg + am * lmax - am * (am - 1) // 2

    # Precompute Legendre recurrence coefficients in float64 (matching TP exactly).
    alm: list[float] = [0.0]
    blm: list[float] = [0.0]
    for i in range(1, lmax + 1):
        lsq = float(i * i)
        ld = float(2 * i)
        l1 = 4.0 * lsq - 1.0
        l2 = lsq - ld + 1.0
        for j in range(i + 1):
            msq = float(j * j)
            if i == j:
                alm.append(-math.sqrt(1.0 + 0.5 / float(j)))
                blm.append(0.0)
            else:
                alm.append(math.sqrt(l1 / (lsq - msq)))
                blm.append(-math.sqrt((l2 - msq) / (4.0 * l2 - 1.0)))

    zero = rz * 0.0
    y00 = 1.0 / math.sqrt(4.0 * math.pi)
    plm: list[typing.Any] = [zero + y00]
    if lmax > 0:
        sq3o4pi = math.sqrt(3.0 / (4.0 * math.pi))
        sq3o8pi = -math.sqrt(3.0 / (8.0 * math.pi))
        plm.append(sq3o4pi * rz)
        plm.append(zero + sq3o8pi)
        for l_deg in range(2, lmax + 1):
            for m_ord in range(l_deg + 1):
                if m_ord == l_deg - 1:
                    dl = math.sqrt(2.0 * m_ord + 3.0)
                    plm.append((dl * rz) * plm[lm1d(l_deg - 1, l_deg - 1)])
                elif m_ord == l_deg:
                    plm.append(
                        alm[lm1d(l_deg, l_deg)] * plm[lm1d(l_deg - 1, l_deg - 1)]
                    )
                else:
                    idx = lm1d(l_deg, m_ord)
                    plm.append(
                        alm[idx]
                        * (
                            rz * plm[lm1d(l_deg - 1, m_ord)]
                            + blm[idx] * plm[lm1d(l_deg - 2, m_ord)]
                        )
                    )

    # Complex-style phase recurrence: cos(m*phi)*sin^m(theta), sin(m*phi)*sin^m(theta).
    ylm_r: list[typing.Any] = []
    ylm_i: list[typing.Any] = []
    for l_deg in range(lmax + 1):
        ylm_r.append(plm[lm1d(l_deg, 0)])
        ylm_i.append(zero)
    if lmax >= 1:
        for l_deg in range(1, lmax + 1):
            ylm_r.append(rx * plm[lm1d(l_deg, 1)])
            ylm_i.append(ry * plm[lm1d(l_deg, 1)])
    phasem_r = rx
    phasem_i = ry
    for m_ord in range(2, lmax + 1):
        pr_tmp = phasem_r
        phasem_r = phasem_r * rx - phasem_i * ry
        phasem_i = pr_tmp * ry + phasem_i * rx
        for l_deg in range(m_ord, lmax + 1):
            ylm_r.append(phasem_r * plm[lm1d(l_deg, m_ord)])
            ylm_i.append(phasem_i * plm[lm1d(l_deg, m_ord)])

    sqrt2 = math.sqrt(2.0)
    scale = 1.0 if norm else math.sqrt(4.0 * math.pi)
    zlm: list[typing.Any] = []
    for l_deg in range(lmax + 1):
        for m_ord in range(-l_deg, 0):
            ph = 1.0 - 2.0 * float(m_ord % 2)
            zlm.append((sqrt2 * ph * scale) * ylm_i[lmsh(l_deg, m_ord)])
        zlm.append(scale * ylm_r[lmsh(l_deg, 0)])
        for m_ord in range(1, l_deg + 1):
            ph = 1.0 - 2.0 * float(m_ord % 2)
            zlm.append((sqrt2 * ph * scale) * ylm_r[lmsh(l_deg, m_ord)])
    return _stack_channels(tr, zlm)


def _grace_dense_layer_weights(
    layer: typing.Any,
) -> tuple[np.ndarray, np.ndarray | None, str | None]:
    """Extract effective ``(W_eff, b_eff, act_name)`` from a tensorpotential DenseLayer/Linear."""
    w = np.asarray(layer.w.numpy(), dtype=np.float64)
    if getattr(layer, "lora", False) and hasattr(layer, "lora_tensors"):
        from tensorpotential.functions.lora import lora_reconstruction

        w = w + np.asarray(
            lora_reconstruction(
                *layer.lora_tensors, lora_config=layer.lora_config
            ).numpy(),
            dtype=np.float64,
        )
    norm_val = float(np.asarray(layer.norm))
    w_eff = np.ascontiguousarray(w * norm_val)
    b_eff = None
    if getattr(layer, "use_bias", False) and hasattr(layer, "b"):
        b_raw = np.asarray(layer.b.numpy(), dtype=np.float64).reshape(-1)
        # Linear scales bias by self.norm; DenseLayer does not.
        if type(layer).__name__ == "Linear":
            b_raw = b_raw * norm_val
        b_eff = np.ascontiguousarray(b_raw)

    act = getattr(layer, "activation", None)
    act_name: str | None = None
    if act is not None:
        an = getattr(act, "__name__", str(act))
        if "silu_n2norm" in an:
            act_name = "silu_n2norm"
        elif "tanh" in an:
            act_name = "tanh"
        elif "silu" in an:
            act_name = "silu"
        elif "sigmoid" in an:
            act_name = "sigmoid"
        else:
            raise ValueError(f"Unsupported GRACE DenseLayer activation: {an!r}")
    return w_eff, b_eff, act_name


def _grace_extract_mlp(
    mlp: typing.Any,
) -> list[tuple[np.ndarray, np.ndarray | None, str | None]]:
    """Extract all layers from a ``FullyConnectedMLP``."""
    return [
        _grace_dense_layer_weights(getattr(mlp, f"layer{i}"))
        for i in range(mlp.nlayers)
    ]


def _grace_eval_mlp(
    tr: typing.Any,
    x: typing.Any,
    layers: list[tuple[np.ndarray, np.ndarray | None, str | None]],
    *,
    np_dt: typing.Any,
    dt: str,
) -> typing.Any:
    h = x
    for w_eff, b_eff, act_name in layers:
        h = tr.matmul(h, tr.asarray(w_eff.astype(np_dt), dtype=dt))
        if b_eff is not None:
            h = h + tr.asarray(b_eff.astype(np_dt), dtype=dt)[None, :]
        if act_name is not None:
            h = _grace_activation(tr, h, act_name)
    return h


def _is_official_grace_model_name(name: str) -> bool:
    """Return True iff *name* refers to an official GRACE foundation model ID.

    Avoids importing ``tensorpotential`` / ``tensorflow`` here so probing paths
    or preset names never loads the TensorFlow runtime unnecessarily.
    """
    raw = name.strip()
    if not raw or "/" in raw or "\\" in raw or "." in raw:
        return False
    up = raw.upper()
    if up in ("GRACE", "GRACE-1L", "GRACE-2L"):
        return False
    if up in {k.upper() for k in _OFFICIAL_GRACE_CHECKPOINT_URLS}:
        return True
    return up.startswith(
        ("GRACE-1L-", "GRACE-2L-", "GRACE-FS-", "GRACE-3L-", "MP_GRACE", "GRACE_")
    )


def _resolve_grace_checkpoint_dir(
    source: str | Path,
    *,
    checkpoint_path: str | Path | None = None,
) -> tuple[Path, Path, str]:
    """Locate ``(model_yaml_path, checkpoint_prefix_path, label)`` for an official GRACE model."""
    raw = str(source).strip()
    p = Path(raw)

    # 1. Direct .yaml/.yml file
    if p.is_file() and p.suffix.lower() in (".yaml", ".yml"):
        ckpt_base = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else p.parent / "checkpoint"
        )
        if str(ckpt_base).endswith(".index"):
            ckpt_base = Path(str(ckpt_base)[:-6])
        if not Path(f"{ckpt_base}.index").is_file():
            raise FileNotFoundError(
                f"GRACE checkpoint index not found next to '{p}': expected '{ckpt_base}.index'."
            )
        return p, ckpt_base, p.parent.name

    # 2. Archive (.tar.gz / .tgz)
    if p.is_file() and (
        raw.lower().endswith(".tar.gz") or raw.lower().endswith(".tgz")
    ):
        extract_dir = Path(tempfile.mkdtemp(prefix="gmd_grace_ckpt_"))
        with tarfile.open(p, "r:gz") as tf_arc:
            # Use tarfile's data filter on Python 3.11.4+/3.12+ to prevent path traversal.
            extract_kwargs = (
                {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            )
            tf_arc.extractall(extract_dir, **extract_kwargs)
        yamls = list(extract_dir.rglob("model.yaml"))
        if not yamls:
            raise ValueError(
                f"Archive '{p}' does not contain a GRACE checkpoint 'model.yaml'. "
                "Pass a GRACE '*-checkpoint.tar.gz' archive (containing model.yaml + checkpoint.*)."
            )
        yaml_p = yamls[0]
        ckpt_base = yaml_p.parent / "checkpoint"
        if not Path(f"{ckpt_base}.index").is_file():
            raise FileNotFoundError(
                f"GRACE checkpoint index missing inside archive '{p}': expected '{ckpt_base}.index'."
            )
        return yaml_p, ckpt_base, yaml_p.parent.name

    # 3. Directory containing model.yaml + checkpoint.index
    if p.is_dir():
        yaml_p = p / "model.yaml"
        if yaml_p.is_file():
            ckpt_base = (
                Path(checkpoint_path)
                if checkpoint_path is not None
                else p / "checkpoint"
            )
            if str(ckpt_base).endswith(".index"):
                ckpt_base = Path(str(ckpt_base)[:-6])
            if not Path(f"{ckpt_base}.index").is_file():
                raise FileNotFoundError(
                    f"GRACE checkpoint directory '{p}' has model.yaml but is missing '{ckpt_base}.index'."
                )
            return yaml_p, ckpt_base, p.name
        if (p / "saved_model.pb").is_file():
            raise ValueError(
                f"Directory '{p}' is an exported TensorFlow SavedModel without 'model.yaml'. "
                "Pass the matching GRACE checkpoint directory/archive ('*-checkpoint.tar.gz' "
                "containing model.yaml + checkpoint.*) or pass the official foundation model "
                "name (e.g. 'GRACE-1L-OAM', 'GRACE-2L-OAM', 'GRACE-FS-OAM')."
            )
        raise FileNotFoundError(
            f"Directory '{p}' does not contain a GRACE 'model.yaml' checkpoint."
        )

    # 4. Official foundation model name -> download / use cache via tensorpotential or HF URL
    try:
        from tensorpotential.calculator.foundation_models import (
            CHECKPOINT_URL_KEY,
            FOUNDATION_CHECKPOINTS_CACHE_DIR,
            MODELS_ALIASES_DICT,
            MODELS_METADATA,
        )
    except ImportError as exc:
        raise ImportError(
            f"Loading official GRACE checkpoint '{raw}' requires 'tensorpotential' "
            "(pip install tensorpotential)."
        ) from exc

    canonical = None
    for alias, target in MODELS_ALIASES_DICT.items():
        if alias.upper() == raw.upper():
            canonical = target
            break
    if canonical is None:
        for k in MODELS_METADATA:
            if k.upper() == raw.upper():
                canonical = k
                break
    if canonical is None or CHECKPOINT_URL_KEY not in MODELS_METADATA.get(
        canonical, {}
    ):
        raise FileNotFoundError(
            f"Unknown GRACE model or missing checkpoint path: '{raw}'. "
            f"Available official checkpoints include {sorted(_OFFICIAL_GRACE_CHECKPOINT_URLS)}."
        )

    cache_root = Path(FOUNDATION_CHECKPOINTS_CACHE_DIR) / canonical
    existing = list(cache_root.rglob("model.yaml")) if cache_root.is_dir() else []
    if existing:
        yaml_p = existing[0]
        return yaml_p, yaml_p.parent / "checkpoint", canonical

    # Download official ungated checkpoint tarball from Hugging Face
    import requests

    url = MODELS_METADATA[canonical][CHECKPOINT_URL_KEY]
    cache_root.mkdir(parents=True, exist_ok=True)
    tar_path = cache_root / f"{canonical}-checkpoint.tar.gz"
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    with open(tar_path, "wb") as fout:
        for chunk in resp.iter_content(chunk_size=1 << 20):
            if chunk:
                fout.write(chunk)
    with tarfile.open(tar_path, "r:gz") as tf_arc:
        # Use tarfile's data filter on Python 3.11.4+/3.12+ to prevent path traversal.
        extract_kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tf_arc.extractall(cache_root, **extract_kwargs)
    yamls = list(cache_root.rglob("model.yaml"))
    if not yamls:
        raise RuntimeError(
            f"Downloaded GRACE checkpoint archive for '{canonical}' did not contain model.yaml."
        )
    yaml_p = yamls[0]
    return yaml_p, yaml_p.parent / "checkpoint", canonical


def _extract_official_grace_ir(
    source: typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    checkpoint_path: str | Path | None = None,
) -> dict[str, typing.Any]:
    """Load an official GRACE model and extract its complete pure-NumPy instruction DAG."""
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    try:
        import tensorflow as tf
        import tensorpotential  # noqa: F401
        from tensorpotential.instructions.base import load_instructions
        from tensorpotential.tensorpot import TensorPotential
    except ImportError as exc:
        raise ImportError(
            "Loading official GRACE checkpoints requires 'tensorpotential' and 'tensorflow' "
            "(pip install tensorpotential)."
        ) from exc

    label = "GRACE"
    tp_model: typing.Any
    if hasattr(source, "model") and hasattr(source.model, "instructions"):
        tp_model = source.model
        label = getattr(source, "name", "GRACE (live TensorPotential)")
    elif hasattr(source, "instructions"):
        tp_model = source
        label = "GRACE (live TPModel)"
    elif hasattr(source, "models") and len(source.models) > 0:
        tp_model = source.models[0]
        label = "GRACE (live TPCalculator)"
    else:
        yaml_p, ckpt_base, label = _resolve_grace_checkpoint_dir(
            source, checkpoint_path=checkpoint_path
        )
        instructions = load_instructions(str(yaml_p))
        tp = TensorPotential(potential=instructions, param_dtype=tf.float64)
        tp.load_checkpoint(
            checkpoint_name=str(ckpt_base),
            expect_partial=True,
            verbose=False,
            raise_errors=True,
            assert_consumed=False,
            assert_existing_objects_matched=False,
        )
        tp_model = tp.model

    raw_instrs = tp_model.instructions
    if isinstance(raw_instrs, dict):
        instr_list = list(raw_instrs.values())
    else:
        instr_list = list(raw_instrs)

    # Extract element map & cutoff from instructions
    model_symbols: list[str] | None = None
    rcut = 0.0
    for ins in instr_list:
        if hasattr(ins, "get_cutoff"):
            c = ins.get_cutoff()
            if c is not None:
                rcut = max(rcut, float(c))
        if hasattr(ins, "get_element_map"):
            em = ins.get_element_map()
            if em is not None:
                syms, idxs = em
                pairs = sorted(zip([int(i) for i in idxs], [str(s) for s in syms]))
                model_symbols = [s for _, s in pairs]

    if model_symbols is None:
        raise ValueError(
            "GRACE checkpoint does not define a ScalarChemicalEmbedding element_map."
        )
    if rcut <= 0.0:
        raise ValueError("GRACE checkpoint does not define a positive cutoff radius.")

    sym_to_model_idx = {s: i for i, s in enumerate(model_symbols)}
    if species is None:
        active_species = tuple(model_symbols)
        select_idx = np.arange(len(model_symbols), dtype=np.int64)
    else:
        active_species = tuple(species)
        missing = [s for s in active_species if s not in sym_to_model_idx]
        if missing:
            raise ValueError(
                f"Requested species {missing} not present in GRACE checkpoint element_map."
            )
        select_idx = np.array(
            [sym_to_model_idx[s] for s in active_species], dtype=np.int64
        )

    # Pre-extract every instruction into pure-Python / pure-NumPy specs (zero TF dependency in energy_fn!)
    ops: list[dict[str, typing.Any]] = []
    need_src_idx = False
    target_name = "atomic_energy"

    for ins in instr_list:
        cls = type(ins).__name__
        name = ins.name

        if cls == "BondLength":
            ops.append({"op": "BondLength", "name": name})

        elif cls == "ScaledBondVector":
            ops.append(
                {"op": "ScaledBondVector", "name": name, "bond_length": ins.bond_length}
            )

        elif cls == "RadialBasis":
            bf = ins.basis_function
            spec: dict[str, typing.Any] = {
                "op": "RadialBasis",
                "name": name,
                "input_name": ins.input_name,
                "basis_type": ins.basis_type,
                "nfunc": int(bf.nfunc),
                "rcut": float(np.asarray(bf.rc))
                if hasattr(bf, "rc")
                else float(bf.rcut),
            }
            if ins.basis_type == "Cheb":
                spec["p"] = int(bf.pcut)
                spec["kind"] = int(bf.kind)
                spec["reversed"] = bool(bf.reversed)
                spec["normalized"] = bool(bf.normalized)
            elif ins.basis_type == "RadSinBessel":
                spec["p"] = int(bf.pcut)
                spec["normalized"] = bool(bf.normalized)
                if bf.normalized:
                    spec["mu"] = np.asarray(bf.mu, dtype=np.float64)
                    spec["sigma"] = np.asarray(bf.sigma, dtype=np.float64)
            elif ins.basis_type == "Gaussian":
                spec["p"] = int(bf.pcut)
                spec["grid"] = np.asarray(bf.grid, dtype=np.float64).reshape(1, -1)
                spec["scale"] = float(np.asarray(bf.scale))
            elif ins.basis_type == "SBessel":
                pass
            else:
                raise ValueError(
                    f"Unsupported GRACE RadialBasis type: {ins.basis_type!r}"
                )
            ops.append(spec)

        elif cls == "SphericalHarmonic":
            ops.append(
                {
                    "op": "SphericalHarmonic",
                    "name": name,
                    "vhat": ins.vhat,
                    "lmax": int(ins.lmax),
                    "norm": bool(ins.sh.norm),
                }
            )

        elif cls == "ScalarChemicalEmbedding":
            w_full = np.asarray(ins.w.numpy(), dtype=np.float64)
            if getattr(ins, "lora", False) and hasattr(ins, "lora_tensors"):
                from tensorpotential.functions.lora import lora_reconstruction

                w_full = w_full + np.asarray(
                    lora_reconstruction(
                        *ins.lora_tensors, lora_config=ins.lora_config
                    ).numpy(),
                    dtype=np.float64,
                )
            ops.append(
                {
                    "op": "ScalarChemicalEmbedding",
                    "name": name,
                    "w": np.ascontiguousarray(w_full[select_idx]),
                }
            )

        elif cls == "LinearRadialFunction":
            crad = np.asarray(
                ins.crad.numpy(), dtype=np.float64
            )  # (n_rad, lmax+1, nfunc)
            l_tile = np.asarray(ins.l_tile.numpy(), dtype=np.int64)
            # Pre-expand l_tile and transpose to (nfunc, n_rad * n_lm)
            crad_exp = crad[:, l_tile, :]  # (n_rad, n_lm, nfunc)
            n_rad, n_lm, nfunc = crad_exp.shape
            w_mat = np.ascontiguousarray(crad_exp.reshape(n_rad * n_lm, nfunc).T)
            ops.append(
                {
                    "op": "LinearRadialFunction",
                    "name": name,
                    "basis_name": ins.basis_name,
                    "w_mat": w_mat,
                    "n_rad": int(n_rad),
                    "n_lm": int(n_lm),
                }
            )

        elif cls == "MLPRadialFunction":
            layers = _grace_extract_mlp(ins.mlp)
            l_tile = np.asarray(ins.l_tile.numpy(), dtype=np.int64)
            n_rad = int(ins.n_rad_max)
            n_l = int(ins.lmax) + 1
            n_lm = len(l_tile)
            # If norm is False, fold l_tile expansion into last layer for 1-GEMM efficiency.
            norm_flag = bool(ins.norm)
            gamma = (
                np.asarray(ins.gamma.numpy(), dtype=np.float64) if norm_flag else None
            )
            if not norm_flag:
                w_last, b_last, act_last = layers[-1]
                # w_last: (in, n_rad * n_l) -> expand last dim (n_rad, n_l)[:, l_tile]
                w_exp = w_last.reshape(w_last.shape[0], n_rad, n_l)[
                    :, :, l_tile
                ].reshape(w_last.shape[0], n_rad * n_lm)
                b_exp = (
                    b_last.reshape(n_rad, n_l)[:, l_tile].reshape(n_rad * n_lm)
                    if b_last is not None
                    else None
                )
                layers[-1] = (np.ascontiguousarray(w_exp), b_exp, act_last)
            chem_i = (
                ins.chemical_embedding_i.name
                if ins.chemical_embedding_i is not None
                else None
            )
            chem_j = (
                ins.chemical_embedding_j.name
                if ins.chemical_embedding_j is not None
                else None
            )
            if getattr(ins, "chem_j_is_per_atom", False):
                need_src_idx = True
            ops.append(
                {
                    "op": "MLPRadialFunction",
                    "name": name,
                    "basis_name": ins.basis_name,
                    "layers": layers,
                    "norm": norm_flag,
                    "gamma": gamma,
                    "l_tile": l_tile,
                    "n_rad": n_rad,
                    "n_l": n_l,
                    "n_lm": n_lm,
                    "chem_i": chem_i,
                    "chem_j": chem_j,
                    "chem_i_per_atom": bool(getattr(ins, "chem_i_is_per_atom", False)),
                    "chem_j_per_atom": bool(getattr(ins, "chem_j_is_per_atom", False)),
                }
            )

        elif cls == "MLPRadialFunction_v2":
            layers = []
            for li, lyr in enumerate(ins.layers):
                w_e, b_e, _ = _grace_dense_layer_weights(lyr)
                act_n = ins.activation[li] if li < len(ins.activation) else None
                layers.append((w_e, b_e, act_n))
            l_tile = np.asarray(ins.l_tile.numpy(), dtype=np.int64)
            n_rad = int(ins.n_rad_max)
            n_l = int(ins.lmax) + 1
            n_lm = len(l_tile)
            chem_name = (
                ins.chem_embedding.name if ins.chem_embedding is not None else None
            )
            chem_w = None
            if chem_name is not None:
                cw, cb, _ = _grace_dense_layer_weights(ins.embed_transform)
                chem_w = (cw, cb)
            ops.append(
                {
                    "op": "MLPRadialFunction_v2",
                    "name": name,
                    "basis_name": ins.basis_name,
                    "layers": layers,
                    "l_tile": l_tile,
                    "n_rad": n_rad,
                    "n_l": n_l,
                    "n_lm": n_lm,
                    "chem_name": chem_name,
                    "chem_w": chem_w,
                    "embed_i": bool(getattr(ins, "embed_i", False)),
                    "embed_j": bool(getattr(ins, "embed_j", True)),
                }
            )

        elif cls == "SingleParticleBasisFunctionScalarInd":
            lin_w = None
            if ins.lin_transform is not None:
                lin_w = _grace_dense_layer_weights(ins.lin_transform)
            if getattr(ins, "indicator_is_per_atom", False):
                need_src_idx = True
            inv_avg = np.asarray(ins.inv_avg_n_neigh, dtype=np.float64)
            if ins.per_specie_n_neigh:
                inv_avg = np.ascontiguousarray(inv_avg[select_idx])
            ops.append(
                {
                    "op": "SPBFScalar",
                    "name": name,
                    "radial": ins.radial.name,
                    "angular": ins.angular.name,
                    "indicator": ins.indicator.name
                    if ins.indicator is not None
                    else None,
                    "indicator_is_per_atom": bool(ins.indicator_is_per_atom),
                    "indicator_l_depend": bool(ins.indicator_l_depend),
                    "lin_w": lin_w,
                    "l_tile": np.asarray(ins.radial.l_tile.numpy(), dtype=np.int64),
                    "slice_angular": int(ins.slice_angular)
                    if ins.slice_angular is not None
                    else None,
                    "sum_neighbors": bool(ins.sum_neighbors),
                    "per_specie_n_neigh": bool(ins.per_specie_n_neigh),
                    "inv_avg_n_neigh": inv_avg,
                    "n_rad": int(ins.radial.n_rad_max),
                    "n_l": int(ins.lmax) + 1,
                }
            )

        elif cls == "SingleParticleBasisFunctionEquivariantInd":
            need_src_idx = True
            lm_y = (
                int(ins.slice_angular)
                if ins.slice_angular is not None
                else len(ins.angular.coupling_meta_data)
            )
            lm_ind = len(ins.indicator.coupling_meta_data)
            nfunc = int(np.asarray(ins.nfunc))
            lr_inds = np.asarray(ins.lr_inds.numpy(), dtype=np.int64)
            m_sum_ind = np.asarray(ins.m_sum_ind.numpy(), dtype=np.int64)
            cg = np.asarray(ins.cg.numpy(), dtype=np.float64).reshape(-1)
            # Dense CG matrix W[lm_y * lm_ind, nfunc] (exact same as _equiv_cg_couple).
            W_cg = np.zeros((lm_y * lm_ind, nfunc), dtype=np.float64)
            for k in range(len(cg)):
                row = int(lr_inds[k, 0]) * lm_ind + int(lr_inds[k, 1])
                col = int(m_sum_ind[k])
                W_cg[row, col] += cg[k]
            chem_spec = None
            if ins.chemical_embedding is not None:
                cw, cb, _ = _grace_dense_layer_weights(ins.chem_linear)
                chem_spec = {
                    "name": ins.chemical_embedding.name,
                    "per_atom": bool(ins.chem_emb_is_per_atom),
                    "w": cw,
                    "b": cb,
                    "l0_idx": int(ins.chem_l0_idx),
                    "n_lm_ind": int(ins.n_lm_indicator),
                }
            ops.append(
                {
                    "op": "SPBFEquiv",
                    "name": name,
                    "radial": ins.radial.name,
                    "angular": ins.angular.name,
                    "indicator": ins.indicator.name,
                    "slice_angular": int(ins.slice_angular)
                    if ins.slice_angular is not None
                    else None,
                    "lm_y": lm_y,
                    "lm_ind": lm_ind,
                    "n_rad": int(ins.radial.n_rad_max),
                    "nfunc": nfunc,
                    "W_cg": np.ascontiguousarray(W_cg),
                    "sum_neighbors": bool(ins.sum_neighbors),
                    "inv_avg_n_neigh": float(np.asarray(ins.inv_avg_n_neigh)),
                    "chem": chem_spec,
                }
            )

        elif cls == "FCRight2Left":
            lm_l = len(ins.w_tile_left)
            n_out = int(ins.n_out)
            n_in_l = int(ins.left.n_out)
            n_in_r = int(ins.right.n_out)

            w_left_exp = None
            if ins.left_coefs:
                wl = np.asarray(ins.w_left.numpy(), dtype=np.float64)
                if getattr(ins, "lora", False) and hasattr(ins, "w_left_lora_tensors"):
                    from tensorpotential.functions.lora import lora_reconstruction

                    wl = wl + np.asarray(
                        lora_reconstruction(
                            *ins.w_left_lora_tensors, lora_config=ins.lora_config
                        ).numpy(),
                        dtype=np.float64,
                    )
                wl = wl * float(np.asarray(ins.norm_left))
                wt_l = np.asarray(ins.w_tile_left.numpy(), dtype=np.int64)
                wl = np.take(wl, wt_l, axis=-1)
                if ins.is_central_atom_type_dependent[0]:
                    wl = wl[select_idx]  # (P, n_out, n_in_l, lm_l)
                w_left_exp = np.ascontiguousarray(wl)

            wr = np.asarray(ins.w_right.numpy(), dtype=np.float64)
            if getattr(ins, "lora", False) and hasattr(ins, "w_right_lora_tensors"):
                from tensorpotential.functions.lora import lora_reconstruction

                wr = wr + np.asarray(
                    lora_reconstruction(
                        *ins.w_right_lora_tensors, lora_config=ins.lora_config
                    ).numpy(),
                    dtype=np.float64,
                )
            wr = wr * float(np.asarray(ins.norm_right))
            wt_r = np.asarray(ins.w_tile_right.numpy(), dtype=np.int64)
            wr = np.take(wr, wt_r, axis=-1)
            if ins.is_central_atom_type_dependent[1]:
                wr = wr[select_idx]  # (P, n_out, n_in_r, n_cto)
            w_right_exp = np.ascontiguousarray(wr)

            collect_from = np.asarray(ins.collect_from.numpy(), dtype=np.int64)
            collect_to = np.asarray(ins.collect_to.numpy(), dtype=np.int64)
            norm_out_factor = (
                np.asarray(ins.norm_out_factor.numpy(), dtype=np.float64).reshape(
                    1, 1, -1
                )
                if ins.norm_out
                else None
            )
            ops.append(
                {
                    "op": "FCRight2Left",
                    "name": name,
                    "left": ins.left.name,
                    "right": ins.right.name,
                    "left_coefs": bool(ins.left_coefs),
                    "type_dep_l": bool(ins.is_central_atom_type_dependent[0]),
                    "type_dep_r": bool(ins.is_central_atom_type_dependent[1]),
                    "w_left": w_left_exp,
                    "w_right": w_right_exp,
                    "collect_from": collect_from,
                    "collect_to": collect_to,
                    "lm_l": lm_l,
                    "n_out": n_out,
                    "n_in_l": n_in_l,
                    "n_in_r": n_in_r,
                    "norm_out_factor": norm_out_factor,
                }
            )

        elif cls in ("ProductFunction", "CropProductFunction"):
            left_ind = np.asarray(ins.left_ind.numpy(), dtype=np.int64)
            right_ind = np.asarray(ins.right_ind.numpy(), dtype=np.int64)
            m_sum_ind = np.asarray(ins.m_sum_ind.numpy(), dtype=np.int64)
            cg = np.asarray(ins.cg.numpy(), dtype=np.float64).reshape(-1)
            nfunc = int(np.asarray(ins.nfunc))
            n_cg = len(cg)
            # Dense CG reduction matrix M_cg[n_cg, nfunc] so prod @ M_cg does * cg + segment_sum
            M_cg = np.zeros((n_cg, nfunc), dtype=np.float64)
            for k in range(n_cg):
                M_cg[k, int(m_sum_ind[k])] += cg[k]
            ops.append(
                {
                    "op": "ProductFunction",
                    "name": name,
                    "left": ins.left.name,
                    "right": ins.right.name,
                    "n_crop": int(ins.n_out) if cls == "CropProductFunction" else None,
                    "left_ind": left_ind,
                    "right_ind": right_ind,
                    "M_cg": np.ascontiguousarray(M_cg),
                }
            )

        elif cls == "FunctionReduceN":
            n_lm_out = 1 if ins.only_invar else int(ins.coupling_meta_data.shape[0])
            n_out = int(ins.n_out)
            entries = []
            for sub_ins in ins.instructions:
                ic = ins.collector[sub_ins.name]
                w = np.asarray(
                    getattr(ins, f"reducing_{sub_ins.name}").numpy(), dtype=np.float64
                )
                if getattr(ins, "lora", False) and hasattr(
                    ins, f"reducing_{sub_ins.name}_lora_tensors"
                ):
                    from tensorpotential.functions.lora import lora_reconstruction

                    lt = getattr(ins, f"reducing_{sub_ins.name}_lora_tensors")
                    w = w + np.asarray(
                        lora_reconstruction(*lt, lora_config=ins.lora_config).numpy(),
                        dtype=np.float64,
                    )
                norm_v = float(np.asarray(getattr(ins, f"norm_{sub_ins.name}")))
                w = w * norm_v
                w_l_tile = np.asarray(ic["w_l_tile"], dtype=np.int64)
                w = np.take(w, w_l_tile, axis=-1)
                if ins.is_central_atom_type_dependent:
                    w = w[select_idx]  # (P, n_out, n_in, n_w)
                func_collect_ind = np.asarray(ic["func_collect_ind"], dtype=np.int64)
                total_sum_ind = np.asarray(
                    ic["total_sum_ind"].numpy(), dtype=np.int64
                ).reshape(-1)
                entries.append(
                    {
                        "instr": sub_ins.name,
                        "func_collect_ind": func_collect_ind,
                        "total_sum_ind": total_sum_ind,
                        "w": np.ascontiguousarray(w),
                    }
                )
            norm_map_arr = np.asarray(ins.norm_map.numpy(), dtype=np.float64)
            norm_map: np.ndarray | None
            if (not bool(ins.out_norm)) or (
                norm_map_arr.size == 1 and float(norm_map_arr.reshape(-1)[0]) == 1.0
            ):
                norm_map = None
            else:
                norm_map = np.ascontiguousarray(norm_map_arr.reshape(1, 1, -1))
            ops.append(
                {
                    "op": "FunctionReduceN",
                    "name": name,
                    "entries": entries,
                    "only_invar": bool(ins.only_invar),
                    "type_dep": bool(ins.is_central_atom_type_dependent),
                    "init_val": 1.0 if ins.init_collection == "ones" else 0.0,
                    "n_out": n_out,
                    "n_lm_out": n_lm_out,
                    "norm_map": norm_map,
                }
            )

        elif cls == "CreateOutputTarget":
            target_name = name
            ops.append(
                {
                    "op": "CreateOutputTarget",
                    "name": name,
                    "initial_value": float(np.asarray(ins.value)),
                }
            )

        elif cls == "LinMLPOut2ScalarTarget":
            ops.append(
                {
                    "op": "LinMLPOut2ScalarTarget",
                    "name": name,
                    "target": ins.target.name,
                    "origins": [o.name for o in ins.origin],
                    "normalize": ins.normalize,
                    "scale": (
                        np.asarray(ins.scale.numpy(), dtype=np.float64).reshape(1, -1)
                        if ins.normalize is not None
                        else None
                    ),
                    "layers": _grace_extract_mlp(ins.mlp),
                }
            )

        elif cls == "MLPOut2ScalarTarget":
            ops.append(
                {
                    "op": "MLPOut2ScalarTarget",
                    "name": name,
                    "target": ins.target.name,
                    "origins": [o.name for o in ins.origin],
                    "normalize": ins.normalize,
                    "scale": (
                        np.asarray(ins.scale.numpy(), dtype=np.float64).reshape(1, -1)
                        if ins.normalize is not None
                        else None
                    ),
                    "layers": _grace_extract_mlp(ins.mlp),
                }
            )

        elif cls == "FSOut2ScalarTarget":
            fs_params = [
                (float(np.asarray(c)), float(np.asarray(m)))
                for c, m in ins.fs_parameters
            ]
            ops.append(
                {
                    "op": "FSOut2ScalarTarget",
                    "name": name,
                    "target": ins.target.name,
                    "origins": [o.name for o in ins.origin],
                    "fs_parameters": fs_params,
                }
            )

        elif cls == "LinearOut2Target":
            lin_layers = (
                [_grace_dense_layer_weights(lyr) for lyr in ins.lins]
                if ins.trainable
                else None
            )
            ops.append(
                {
                    "op": "LinearOut2Target",
                    "name": name,
                    "target": ins.target.name,
                    "origins": [o.name for o in ins.origin],
                    "lin_layers": lin_layers,
                }
            )

        elif cls == "ConstantScaleShiftTarget":
            atomic_shift = None
            if ins.atomic_shift_map is not None:
                atomic_shift = np.ascontiguousarray(
                    np.asarray(ins.atomic_shift_map.numpy(), dtype=np.float64).reshape(
                        -1
                    )[select_idx]
                )
            chem_shift = None
            if ins.chemical_embedding is not None:
                es = np.asarray(ins.embedding_shift.numpy(), dtype=np.float64)
                en = float(np.asarray(ins.embedding_norm))
                chem_shift = {
                    "chem_name": ins.chemical_embedding.name,
                    "w": np.ascontiguousarray(es * en),
                }
            ops.append(
                {
                    "op": "ConstantScaleShiftTarget",
                    "name": name,
                    "target": ins.target.name,
                    "scale": float(np.asarray(ins.scale)),
                    "constant_shift": float(np.asarray(ins.constant_shift)),
                    "atomic_shift": atomic_shift,
                    "chem_shift": chem_shift,
                }
            )

        else:
            raise NotImplementedError(
                f"Unsupported GRACE instruction class '{cls}' (instruction '{name}')."
            )

    return {
        "label": label,
        "species": active_species,
        "rcut": rcut,
        "ops": ops,
        "target_name": target_name,
        "need_src_idx": need_src_idx,
    }


def _trace_official_grace(
    ir: dict[str, typing.Any],
    *,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace an extracted official GRACE instruction DAG into dynamic ``(N, E)`` TensorIR."""
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    ops = ir["ops"]
    target_name = ir["target_name"]

    def _gather_last(
        tr: typing.Any, arr: typing.Any, idx: np.ndarray, dt: str
    ) -> typing.Any:
        """Gather ``arr[..., idx]`` via exact static matrix multiply or take."""
        dim_in = int(arr.shape[-1])
        g_mat = np.zeros((dim_in, len(idx)), dtype=np_dt)
        for col, src_i in enumerate(idx):
            g_mat[int(src_i), col] = 1.0
        return tr.matmul(arr, tr.asarray(g_mat, dtype=dt))

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        dt = edge_dtype
        env: dict[str, typing.Any] = {}
        chem_tables: dict[str, np.ndarray] = {}

        for op in ops:
            kind = op["op"]
            name = op["name"]

            if kind == "BondLength":
                r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1, keepdims=True)
                env[name] = tr.sqrt(r2 + 1e-10)

            elif kind == "ScaledBondVector":
                env[name] = g.edge_vec / env[op["bond_length"]]

            elif kind == "RadialBasis":
                r = env[op["input_name"]]  # (E, 1)
                rc = float(op["rcut"])
                nfunc = int(op["nfunc"])
                bt = op["basis_type"]
                if bt == "Cheb":
                    x = r / rc
                    r_resc = (
                        -2.0 * (1.0 - tr.abs(1.0 - x)) + 1.0
                        if op["reversed"]
                        else 2.0 * (1.0 - tr.abs(1.0 - x)) - 1.0
                    )
                    r_resc_1d = r_resc[:, 0]
                    v = [r_resc_1d * 0.0 + 1.0]
                    v.append(r_resc_1d if op["kind"] == 1 else 2.0 * r_resc_1d)
                    x2 = 2.0 * r_resc_1d
                    for _ in range(2, nfunc + 1):
                        v.append(v[-1] * x2 - v[-2])
                    basis = _stack_channels(tr, v[1:]) * _grace_cutoff_poly(x, op["p"])
                    if op["normalized"]:
                        basis = basis * math.sqrt(1.0 / math.pi)
                elif bt == "SBessel":
                    # Simplified Spherical Bessel basis + Gram-Schmidt orthogonalization
                    r1 = r[:, 0]
                    c0 = math.sqrt(2.0) * math.pi / (rc**1.5)

                    def _fn(n_i: int, _r1=r1, _rc=rc, _c0=c0) -> typing.Any:
                        sgn = -1.0 if (n_i % 2 == 1) else 1.0
                        f_coef = (
                            sgn
                            * _c0
                            * float((n_i + 1) * (n_i + 2))
                            / math.sqrt(float((n_i + 1) ** 2 + (n_i + 2) ** 2))
                        )
                        z1 = _r1 * (float(n_i + 1) * math.pi / _rc)
                        z2 = _r1 * (float(n_i + 2) * math.pi / _rc)
                        return f_coef * (tr.sin(z1) / z1 + tr.sin(z2) / z2)

                    sbf = [_fn(0)]
                    d_prev = 1.0
                    for i in range(1, nfunc):
                        en = float(i * i * (i + 2) ** 2) / float(4 * (i + 1) ** 4 + 1)
                        d_cur = 1.0 - en / d_prev
                        sbf.append(
                            (1.0 / math.sqrt(d_cur))
                            * (_fn(i) + math.sqrt(en / d_prev) * sbf[i - 1])
                        )
                        d_prev = d_cur
                    basis = _stack_channels(tr, sbf)
                elif bt == "RadSinBessel":
                    x = r / rc
                    n_arr = np.arange(1, nfunc + 1, dtype=np.float64)
                    if op["normalized"]:
                        f_raw = (
                            math.sqrt(2.0)
                            * tr.sin(
                                x
                                * tr.asarray((n_arr * math.pi).astype(np_dt), dtype=dt)[
                                    None, :
                                ]
                            )
                            / x
                        )
                        f_raw = (
                            f_raw
                            - tr.asarray(op["mu"].astype(np_dt), dtype=dt)[None, :]
                        ) / tr.asarray(op["sigma"].astype(np_dt), dtype=dt)[None, :]
                    else:
                        f_raw = (
                            math.sqrt(2.0 / rc)
                            * tr.sin(
                                r
                                * tr.asarray(
                                    (n_arr * math.pi / rc).astype(np_dt), dtype=dt
                                )[None, :]
                            )
                            / r
                        )
                    basis = f_raw * _grace_cutoff_poly(x, op["p"])
                elif bt == "Gaussian":
                    grid = tr.asarray(op["grid"].astype(np_dt), dtype=dt)
                    dr = r - grid
                    basis = tr.exp(float(op["scale"]) * (dr * dr)) * _grace_cutoff_poly(
                        r / rc, op["p"]
                    )
                else:
                    raise ValueError(f"Unsupported GRACE RadialBasis: {bt!r}")
                env[name] = tr.where(r > rc, tr.asarray(0.0, dtype=dt), basis)

            elif kind == "SphericalHarmonic":
                env[name] = _grace_sph_harm_real(
                    tr, env[op["vhat"]], op["lmax"], norm=op["norm"]
                )

            elif kind == "ScalarChemicalEmbedding":
                chem_tables[name] = op["w"]
                env[name] = tr.asarray(op["w"].astype(np_dt), dtype=dt)

            elif kind == "LinearRadialFunction":
                basis = env[op["basis_name"]]
                y = tr.matmul(basis, tr.asarray(op["w_mat"].astype(np_dt), dtype=dt))
                env[name] = tr.reshape(y, (g.n_edges, op["n_rad"], op["n_lm"]))

            elif kind == "MLPRadialFunction":
                basis = env[op["basis_name"]]
                parts = [basis]
                if op["chem_i"] is not None:
                    z = env[op["chem_i"]]
                    idx_i = g.dst_idx if op["chem_i_per_atom"] else g.dst_type_e
                    parts.append(tr.take(z, idx_i, axis=0))
                if op["chem_j"] is not None:
                    z = env[op["chem_j"]]
                    idx_j = g.src_idx if op["chem_j_per_atom"] else g.src_type_e
                    parts.append(tr.take(z, idx_j, axis=0))
                inp = parts[0] if len(parts) == 1 else tr.concat(parts, axis=-1)
                y = _grace_eval_mlp(tr, inp, op["layers"], np_dt=np_dt, dt=dt)
                if op["norm"]:
                    mean_y = tr.mean(y, axis=-1, keepdims=True)
                    var_y = tr.mean((y - mean_y) * (y - mean_y), axis=-1, keepdims=True)
                    y = (
                        y
                        * (1.0 / tr.sqrt(var_y + 1e-5))
                        * tr.asarray(op["gamma"].astype(np_dt), dtype=dt)
                    )
                    y_3d = tr.reshape(y, (g.n_edges, op["n_rad"], op["n_l"]))
                    env[name] = _gather_last(tr, y_3d, op["l_tile"], dt)
                else:
                    env[name] = tr.reshape(y, (g.n_edges, op["n_rad"], op["n_lm"]))

            elif kind == "MLPRadialFunction_v2":
                y = _grace_eval_mlp(
                    tr, env[op["basis_name"]], op["layers"], np_dt=np_dt, dt=dt
                )
                if op["chem_name"] is not None:
                    cw, cb = op["chem_w"]
                    z_tab = chem_tables[op["chem_name"]] @ cw
                    if cb is not None:
                        z_tab = z_tab + cb[None, :]
                    z_sym = tr.asarray(z_tab.astype(np_dt), dtype=dt)
                    emb = None
                    if op["embed_j"]:
                        emb = tr.take(z_sym, g.src_type_e, axis=0)
                    if op["embed_i"]:
                        ei = tr.take(z_sym, g.dst_type_e, axis=0)
                        emb = tr.tanh(ei if emb is None else (emb * ei))
                    if emb is not None:
                        y = y * emb
                y_3d = tr.reshape(y, (g.n_edges, op["n_rad"], op["n_l"]))
                env[name] = _gather_last(tr, y_3d, op["l_tile"], dt)

            elif kind == "SPBFScalar":
                r_rad = env[op["radial"]]  # (E, n_rad, n_lm)
                y_sh = env[op["angular"]]  # (E, n_lm_full)
                if op["slice_angular"] is not None:
                    y_sh = y_sh[:, : op["slice_angular"]]
                a_nl = r_rad * y_sh[:, None, :]
                if op["indicator"] is not None:
                    w_eff, b_eff, act_n = op["lin_w"]
                    if (not op["indicator_is_per_atom"]) and (
                        op["indicator"] in chem_tables
                    ):
                        z_tr_np = chem_tables[op["indicator"]] @ w_eff
                        if b_eff is not None:
                            z_tr_np = z_tr_np + b_eff[None, :]
                        if op["indicator_l_depend"]:
                            z_tr_np = z_tr_np.reshape(-1, op["n_rad"], op["n_l"])[
                                :, :, op["l_tile"]
                            ]
                        z_tr = tr.asarray(z_tr_np.astype(np_dt), dtype=dt)
                        bond_z = tr.take(z_tr, g.src_type_e, axis=0)
                    else:
                        z_val = env[op["indicator"]]
                        z_tr = tr.matmul(
                            z_val, tr.asarray(w_eff.astype(np_dt), dtype=dt)
                        )
                        if b_eff is not None:
                            z_tr = (
                                z_tr
                                + tr.asarray(b_eff.astype(np_dt), dtype=dt)[None, :]
                            )
                        if op["indicator_l_depend"]:
                            z_tr = _gather_last(
                                tr,
                                tr.reshape(
                                    z_tr, (z_tr.shape[0], op["n_rad"], op["n_l"])
                                ),
                                op["l_tile"],
                                dt,
                            )
                        idx_g = (
                            g.src_idx if op["indicator_is_per_atom"] else g.src_type_e
                        )
                        bond_z = tr.take(z_tr, idx_g, axis=0)
                    if act_n is not None:
                        bond_z = _grace_activation(tr, bond_z, act_n)
                    a_nl = a_nl * (
                        bond_z if op["indicator_l_depend"] else bond_z[:, :, None]
                    )

                if op["sum_neighbors"]:
                    n_rad = int(a_nl.shape[1])
                    n_lm = int(a_nl.shape[2])
                    a_flat = tr.reshape(a_nl, (g.n_edges, n_rad * n_lm))
                    a_sum = tr.scatter_add(
                        tr.zeros((g.n_atoms, n_rad * n_lm), dtype=dt),
                        g.dst_idx,
                        a_flat,
                        axis=0,
                    )
                    a_nl = tr.reshape(a_sum, (g.n_atoms, n_rad, n_lm))
                    if op["per_specie_n_neigh"]:
                        inv_t = tr.asarray(
                            op["inv_avg_n_neigh"].astype(np_dt), dtype=dt
                        )
                        a_nl = a_nl * tr.take(inv_t, g.dst_type, axis=0)[:, :, None]
                    else:
                        a_nl = a_nl * float(op["inv_avg_n_neigh"])
                env[name] = a_nl

            elif kind == "SPBFEquiv":
                assert g.src_idx is not None
                r_rad = env[op["radial"]]  # (E, n_rad, lm_y)
                y_sh = env[op["angular"]]
                if op["slice_angular"] is not None:
                    y_sh = y_sh[:, : op["slice_angular"]]
                bond_ry = r_rad * y_sh[:, None, :]  # (E, n_rad, lm_y)
                bond_i = tr.take(
                    env[op["indicator"]], g.src_idx, axis=0
                )  # (E, n_rad, lm_ind)
                if op["chem"] is not None:
                    cs = op["chem"]
                    if (not cs["per_atom"]) and (cs["name"] in chem_tables):
                        z_proj_np = chem_tables[cs["name"]] @ cs["w"]
                        if cs["b"] is not None:
                            z_proj_np = z_proj_np + cs["b"][None, :]
                        bond_z = tr.take(
                            tr.asarray(z_proj_np.astype(np_dt), dtype=dt),
                            g.src_type_e,
                            axis=0,
                        )
                    else:
                        z_p = tr.matmul(
                            env[cs["name"]], tr.asarray(cs["w"].astype(np_dt), dtype=dt)
                        )
                        if cs["b"] is not None:
                            z_p = (
                                z_p
                                + tr.asarray(cs["b"].astype(np_dt), dtype=dt)[None, :]
                            )
                        bond_z = tr.take(z_p, g.src_idx, axis=0)
                    mask = np.zeros((1, 1, cs["n_lm_ind"]), dtype=np_dt)
                    mask[0, 0, cs["l0_idx"]] = 1.0
                    bond_i = bond_i + bond_z[:, :, None] * tr.asarray(mask, dtype=dt)

                n_rad = op["n_rad"]
                lm_y = op["lm_y"]
                lm_ind = op["lm_ind"]
                nfunc = op["nfunc"]
                W_cg = tr.asarray(
                    op["W_cg"].astype(np_dt), dtype=dt
                )  # (lm_y*lm_ind, nfunc)

                # Outer product over (lm_y, lm_ind) -> (E, n_rad, lm_y*lm_ind)
                prod_e = tr.reshape(
                    bond_ry[:, :, :, None] * bond_i[:, :, None, :],
                    (g.n_edges, n_rad, lm_y * lm_ind),
                )
                if op["sum_neighbors"]:
                    # Contract CG on edges when nfunc < lm_y*lm_ind to shrink scatter payload!
                    if nfunc < lm_y * lm_ind:
                        coupled_e = tr.matmul(prod_e, W_cg)  # (E, n_rad, nfunc)
                        coupled_sum = tr.scatter_add(
                            tr.zeros((g.n_atoms, n_rad * nfunc), dtype=dt),
                            g.dst_idx,
                            tr.reshape(coupled_e, (g.n_edges, n_rad * nfunc)),
                            axis=0,
                        )
                        out_eq = tr.reshape(coupled_sum, (g.n_atoms, n_rad, nfunc))
                    else:
                        prod_sum = tr.scatter_add(
                            tr.zeros((g.n_atoms, n_rad * lm_y * lm_ind), dtype=dt),
                            g.dst_idx,
                            tr.reshape(prod_e, (g.n_edges, n_rad * lm_y * lm_ind)),
                            axis=0,
                        )
                        out_eq = tr.matmul(
                            tr.reshape(prod_sum, (g.n_atoms, n_rad, lm_y * lm_ind)),
                            W_cg,
                        )
                    out_eq = out_eq * float(op["inv_avg_n_neigh"])
                else:
                    out_eq = tr.matmul(prod_e, W_cg)
                env[name] = out_eq

            elif kind == "FCRight2Left":
                left_t = env[op["left"]]  # (N, n_in_l, lm_l)
                right_t = env[op["right"]]  # (N, n_in_r, lm_r)
                lm_l = op["lm_l"]
                n_out = op["n_out"]

                # Left contribution: (lm_l, N, n_out)
                if op["left_coefs"]:
                    wl = op["w_left"]
                    if op["type_dep_l"]:
                        # wl: (P, n_out, n_in_l, lm_l) -> (P, lm_l, n_in_l, n_out)
                        wl_t = np.ascontiguousarray(np.transpose(wl, (0, 3, 2, 1)))
                        w_atom = tr.take(
                            tr.asarray(wl_t.astype(np_dt), dtype=dt), g.dst_type, axis=0
                        )
                        l_perm = tr.permute_dims(left_t, (0, 2, 1))  # (N, lm_l, n_in_l)
                        out_l = tr.sum(
                            l_perm[:, :, :, None] * w_atom, axis=2
                        )  # (N, lm_l, n_out)
                        out_l = tr.permute_dims(out_l, (0, 2, 1))  # (N, n_out, lm_l)
                    else:
                        # wl: (n_out, n_in_l, lm_l) -> (lm_l, n_in_l, n_out)
                        wl_t = np.ascontiguousarray(np.transpose(wl, (2, 1, 0)))
                        l_perm = tr.permute_dims(left_t, (2, 0, 1))  # (lm_l, N, n_in_l)
                        out_l = tr.matmul(
                            l_perm, tr.asarray(wl_t.astype(np_dt), dtype=dt)
                        )  # (lm_l, N, n_out)
                        out_l = tr.permute_dims(out_l, (1, 2, 0))  # (N, n_out, lm_l)
                else:
                    out_l = left_t

                # Right contribution: gather collect_from, apply w_right, scatter_add into collect_to
                c_from = op["collect_from"]
                c_to = op["collect_to"]
                r_gath = _gather_last(tr, right_t, c_from, dt)  # (N, n_in_r, n_cto)
                wr = op["w_right"]
                if op["type_dep_r"]:
                    wr_t = np.ascontiguousarray(
                        np.transpose(wr, (0, 3, 2, 1))
                    )  # (P, n_cto, n_in_r, n_out)
                    w_atom = tr.take(
                        tr.asarray(wr_t.astype(np_dt), dtype=dt), g.dst_type, axis=0
                    )
                    r_perm = tr.permute_dims(r_gath, (0, 2, 1))  # (N, n_cto, n_in_r)
                    r_proj = tr.permute_dims(
                        tr.sum(r_perm[:, :, :, None] * w_atom, axis=2), (0, 2, 1)
                    )  # (N, n_out, n_cto)
                else:
                    wr_t = np.ascontiguousarray(
                        np.transpose(wr, (2, 1, 0))
                    )  # (n_cto, n_in_r, n_out)
                    r_perm = tr.permute_dims(r_gath, (2, 0, 1))  # (n_cto, N, n_in_r)
                    r_proj = tr.permute_dims(
                        tr.matmul(r_perm, tr.asarray(wr_t.astype(np_dt), dtype=dt)),
                        (1, 2, 0),
                    )  # (N, n_out, n_cto)

                # Scatter-add across last axis using static scatter matrix S[n_cto, lm_l]
                s_mat = np.zeros((len(c_to), lm_l), dtype=np_dt)
                for k, dst_lm in enumerate(c_to):
                    s_mat[k, int(dst_lm)] += 1.0
                out_fc = out_l + tr.matmul(r_proj, tr.asarray(s_mat, dtype=dt))
                if op["norm_out_factor"] is not None:
                    out_fc = out_fc * tr.asarray(
                        op["norm_out_factor"].astype(np_dt), dtype=dt
                    )
                env[name] = out_fc

            elif kind == "ProductFunction":
                lft = env[op["left"]]
                rgt = env[op["right"]]
                if op["n_crop"] is not None:
                    nc = op["n_crop"]
                    lft = lft[:, :nc, :]
                    rgt = rgt[:, :nc, :]
                lft_g = _gather_last(tr, lft, op["left_ind"], dt)
                rgt_g = _gather_last(tr, rgt, op["right_ind"], dt)
                prod = lft_g * rgt_g
                env[name] = tr.matmul(
                    prod, tr.asarray(op["M_cg"].astype(np_dt), dtype=dt)
                )

            elif kind == "FunctionReduceN":
                n_out = op["n_out"]
                n_lm_out = op["n_lm_out"]
                acc = tr.zeros((g.n_atoms, n_out, n_lm_out), dtype=dt) + float(
                    op["init_val"]
                )
                for ent in op["entries"]:
                    a_sub = _gather_last(
                        tr, env[ent["instr"]], ent["func_collect_ind"], dt
                    )
                    # a_sub: (N, n_in, n_w)
                    w = ent["w"]
                    tot_ind = ent["total_sum_ind"]
                    if op["type_dep"]:
                        # w: (P, n_out, n_in, n_w)
                        n_in = int(w.shape[2])
                        if op["only_invar"]:
                            # All w sum into lm_out = 0 -> single dot over (n_in * n_w)
                            n_w = int(w.shape[3])
                            w_2d = np.ascontiguousarray(
                                np.transpose(w, (0, 2, 3, 1)).reshape(
                                    w.shape[0], n_in * n_w, n_out
                                )
                            )
                            w_atom = tr.take(
                                tr.asarray(w_2d.astype(np_dt), dtype=dt),
                                g.dst_type,
                                axis=0,
                            )
                            a_2d = tr.reshape(a_sub, (g.n_atoms, n_in * n_w))
                            pr0 = tr.sum(
                                a_2d[:, :, None] * w_atom, axis=1
                            )  # (N, n_out)
                            acc = acc + pr0[:, :, None]
                        else:
                            # Group by destination lm_out (small, e.g. 4 for l<=1)
                            lm_cols = []
                            for lm_d in range(n_lm_out):
                                w_idxs = [
                                    i
                                    for i, d_i in enumerate(tot_ind)
                                    if int(d_i) == lm_d
                                ]
                                if not w_idxs:
                                    lm_cols.append(
                                        tr.zeros((g.n_atoms, n_out), dtype=dt)
                                    )
                                    continue
                                m_cnt = len(w_idxs)
                                w_sel = w[:, :, :, w_idxs]  # (P, n_out, n_in, m_cnt)
                                w_2d = np.ascontiguousarray(
                                    np.transpose(w_sel, (0, 2, 3, 1)).reshape(
                                        w.shape[0], n_in * m_cnt, n_out
                                    )
                                )
                                w_atom = tr.take(
                                    tr.asarray(w_2d.astype(np_dt), dtype=dt),
                                    g.dst_type,
                                    axis=0,
                                )
                                a_sel = _gather_last(
                                    tr, a_sub, np.array(w_idxs, dtype=np.int64), dt
                                )
                                a_2d = tr.reshape(a_sel, (g.n_atoms, n_in * m_cnt))
                                lm_cols.append(
                                    tr.sum(a_2d[:, :, None] * w_atom, axis=1)
                                )
                            acc = acc + tr.stack(lm_cols, axis=-1)
                    else:
                        # w: (n_out, n_in, n_w) -> (n_w, n_in, n_out)
                        w_t = np.ascontiguousarray(np.transpose(w, (2, 1, 0)))
                        a_perm = tr.permute_dims(a_sub, (2, 0, 1))  # (n_w, N, n_in)
                        pr = tr.permute_dims(
                            tr.matmul(a_perm, tr.asarray(w_t.astype(np_dt), dtype=dt)),
                            (1, 2, 0),
                        )  # (N, n_out, n_w)
                        if op["only_invar"]:
                            acc = acc + tr.sum(pr, axis=-1, keepdims=True)
                        else:
                            s_mat = np.zeros((len(tot_ind), n_lm_out), dtype=np_dt)
                            for k, dst_lm in enumerate(tot_ind):
                                s_mat[k, int(dst_lm)] += 1.0
                            acc = acc + tr.matmul(pr, tr.asarray(s_mat, dtype=dt))
                if op["norm_map"] is not None:
                    env[name] = acc * tr.asarray(op["norm_map"].astype(np_dt), dtype=dt)
                else:
                    env[name] = acc

            elif kind == "CreateOutputTarget":
                env[name] = tr.zeros((g.n_atoms, 1), dtype=dt) + float(
                    op["initial_value"]
                )

            elif kind == "LinMLPOut2ScalarTarget":
                full_s = None
                for orig in op["origins"]:
                    s = env[orig][:, :, 0]
                    full_s = s if full_s is None else (full_s + s)
                assert full_s is not None
                lin_o = full_s[:, 0:1]
                nonlin_o = full_s[:, 1:]
                if op["normalize"] == "layer":
                    rms = 1.0 / tr.sqrt(
                        tr.mean(nonlin_o * nonlin_o, axis=-1, keepdims=True) + 1e-16
                    )
                    nonlin_o = (
                        nonlin_o * tr.asarray(op["scale"].astype(np_dt), dtype=dt) * rms
                    )
                nonlin_o = _grace_eval_mlp(
                    tr, nonlin_o, op["layers"], np_dt=np_dt, dt=dt
                )
                env[op["target"]] = env[op["target"]] + nonlin_o + lin_o

            elif kind == "MLPOut2ScalarTarget":
                full_s = None
                for orig in op["origins"]:
                    s = env[orig][:, :, 0]
                    full_s = s if full_s is None else (full_s + s)
                assert full_s is not None
                if op["normalize"] == "layer":
                    rms = 1.0 / tr.sqrt(
                        tr.mean(full_s * full_s, axis=-1, keepdims=True) + 1e-16
                    )
                    full_s = (
                        full_s * tr.asarray(op["scale"].astype(np_dt), dtype=dt) * rms
                    )
                out_m = _grace_eval_mlp(tr, full_s, op["layers"], np_dt=np_dt, dt=dt)
                env[op["target"]] = env[op["target"]] + out_m

            elif kind == "FSOut2ScalarTarget":
                full_s = None
                for orig in op["origins"]:
                    s = env[orig][:, :, 0]
                    full_s = s if full_s is None else (full_s + s)
                assert full_s is not None
                contrib = tr.zeros((g.n_atoms,), dtype=dt)
                for dens_i, (coeff, mexp) in enumerate(op["fs_parameters"]):
                    rho = full_s[:, dens_i]
                    if abs(mexp - 1.0) < 1e-10:
                        f_val = rho
                    else:
                        arho = tr.abs(rho)
                        exprho = tr.exp(-arho)
                        nx = 1.0 / mexp
                        xoff = (nx ** (nx / (1.0 - nx))) * exprho
                        yoff = (nx ** (1.0 / (1.0 - nx))) * exprho
                        sgn = tr.where(
                            rho > 0.0,
                            tr.asarray(1.0, dtype=dt),
                            tr.where(
                                rho < 0.0,
                                tr.asarray(-1.0, dtype=dt),
                                tr.asarray(0.0, dtype=dt),
                            ),
                        )
                        f_val = sgn * (tr.pow(xoff + arho, mexp) - yoff)
                    contrib = contrib + float(coeff) * f_val
                env[op["target"]] = env[op["target"]] + contrib[:, None]

            elif kind == "LinearOut2Target":
                orig_sum = None
                for idx_o, orig in enumerate(op["origins"]):
                    oi = env[orig][:, :, 0]
                    if op["lin_layers"] is not None:
                        w_e, b_e, _ = op["lin_layers"][idx_o]
                        oi = tr.matmul(oi, tr.asarray(w_e.astype(np_dt), dtype=dt))
                        if b_e is not None:
                            oi = oi + tr.asarray(b_e.astype(np_dt), dtype=dt)[None, :]
                    orig_sum = oi if orig_sum is None else (orig_sum + oi)
                assert orig_sum is not None
                env[op["target"]] = env[op["target"]] + orig_sum

            elif kind == "ConstantScaleShiftTarget":
                t_val = env[op["target"]] * float(op["scale"])
                if op["constant_shift"] != 0.0:
                    t_val = t_val + float(op["constant_shift"])
                if op["atomic_shift"] is not None:
                    ash = tr.asarray(op["atomic_shift"].astype(np_dt), dtype=dt)
                    t_val = t_val + tr.take(ash, g.dst_type, axis=0)[:, None]
                if op["chem_shift"] is not None:
                    cs = op["chem_shift"]
                    sh_tab = chem_tables[cs["chem_name"]] @ cs["w"]  # (P, 1)
                    t_val = t_val + tr.take(
                        tr.asarray(sh_tab.astype(np_dt), dtype=dt), g.dst_type, axis=0
                    )
                env[op["target"]] = t_val

            else:
                raise ValueError(f"Unknown extracted GRACE op: {kind!r}")

        atom_e = tr.reshape(env[target_name], (g.n_atoms,))
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=float(ir["rcut"]),
        species=ir["species"],
        architecture="mlip-grace",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=bool(ir["need_src_idx"]),
        training_level=f"GRACE ({ir['label']})",
    )


def _should_use_official_grace(source: typing.Any) -> bool:
    if isinstance(source, GRACEParams) or source is None:
        return False
    if (
        hasattr(source, "instructions")
        or (hasattr(source, "model") and hasattr(source.model, "instructions"))
        or (hasattr(source, "models") and hasattr(source, "data_builders"))
    ):
        return True
    raw = str(source).strip()
    low = raw.lower()
    if low in ("grace", "grace-1l", "grace-2l"):
        return False
    p = Path(raw)
    if p.suffix.lower() == ".npz":
        return False
    if p.is_dir() or (
        p.is_file()
        and (p.suffix.lower() in (".yaml", ".yml") or low.endswith((".tar.gz", ".tgz")))
    ):
        return True
    return _is_official_grace_model_name(raw)


def load_and_trace_grace(
    source: str | Path | GRACEParams | typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    allow_random_weights: bool = False,
    checkpoint_path: str | Path | None = None,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace an official GRACE checkpoint or user ``GRACEParams`` into dynamic ``(N, E)`` TensorIR."""
    if _should_use_official_grace(source):
        ir = _extract_official_grace_ir(
            source, species=species, checkpoint_path=checkpoint_path
        )
        return _trace_official_grace(
            ir,
            edge_dtype=edge_dtype,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )

    params, used_random = resolve_architecture_mlip_params(
        source,
        frontend="grace",
        params_cls=GRACEParams,
        valid_presets=("grace", "grace-1l", "grace-2l"),
        preset_factory=lambda name: make_grace_preset(
            name, species=species or ("O", "H")
        ),
        allow_random_weights=allow_random_weights,
    )

    sp = params.species
    C = params.channels
    lmax = params.lmax
    c_sh = (lmax + 1) ** 2
    rcut = float(params.rcut)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    inv_rc = math.pi / rcut

    # Precompute l-channel slices for power spectrum B^{(2)}_{i, l, c} = sum_m A_{i, l, m, c}^2
    l_slices = []
    off = 0
    for l in range(lmax + 1):
        cnt = 2 * l + 1
        l_slices.append((off, off + cnt))
        off += cnt

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        dt = edge_dtype
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-12))
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r

        # Smooth cosine cutoff + Chebyshev radial polynomials T_0..T_{n_rad-1}(2*r/rcut - 1)
        fcut = tr.where(r < rcut, 0.5 * (tr.cos(r * inv_rc) + 1.0), 0.0)
        x = 2.0 * tr.clip(r / rcut, 0.0, 1.0) - 1.0
        cheb = [x * 0.0 + 1.0]
        if params.n_rad > 1:
            cheb.append(x)
        for _ in range(2, params.n_rad):
            cheb.append(2.0 * x * cheb[-1] - cheb[-2])
        R_basis = tr.stack(cheb, axis=-1) * fcut[:, None]  # (E, n_rad)

        basis = _real_sph_harm_basis(tr, ux, uy, uz, lmax)
        Y = _stack_channels(tr, [ch for row in basis for ch in row])  # (E, c_sh)

        h_node = None
        pair_axes = [(0, g.dst_type_e), (1, g.src_type_e)]
        for lay in range(params.n_layers):
            # Pair-resolved radial projection: (E, n_rad, C) -> (E, C)
            W_rad = tr.indexed_select(
                tr.asarray(params.rad_mix[lay].astype(np_dt), dtype=dt), pair_axes
            )
            rad_e = tr.sum(R_basis[:, :, None] * W_rad, axis=1)  # (E, C)
            if lay > 0 and h_node is not None:
                assert g.src_idx is not None
                mod_n = tr.matmul(
                    h_node,
                    tr.asarray(params.edge_mod_w[lay - 1].astype(np_dt), dtype=dt),
                )
                rad_e = rad_e * (1.0 + tr.take(mod_n, g.src_idx, axis=0))

            # Atomic basis A_i (N, c_sh, C) via one O(E) scatter_add
            ay_e = tr.reshape(Y[:, :, None] * rad_e[:, None, :], (g.n_edges, c_sh * C))
            A_i = tr.reshape(
                tr.scatter_add(
                    tr.zeros((g.n_atoms, c_sh * C), dtype=dt), g.dst_idx, ay_e, axis=0
                ),
                (g.n_atoms, c_sh, C),
            )

            # Invariant features: l=0 linear A_{i,0} + per-l rotational power spectrum sum_m A_{i,lm}^2
            inv_parts = [A_i[:, 0, :]]
            for lo, hi in l_slices:
                a_l = A_i[:, lo:hi, :]
                inv_parts.append(tr.sum(a_l * a_l, axis=1))
            inv_feat = tr.concat(inv_parts, axis=-1)  # (N, (lmax+2)*C)

            hm = _silu(
                tr,
                tr.matmul(
                    inv_feat, tr.asarray(params.mlp_w0[lay].astype(np_dt), dtype=dt)
                )
                + tr.asarray(params.mlp_b0[lay].astype(np_dt), dtype=dt)[None, :],
            )
            dh = (
                tr.matmul(hm, tr.asarray(params.mlp_w1[lay].astype(np_dt), dtype=dt))
                + tr.asarray(params.mlp_b1[lay].astype(np_dt), dtype=dt)[None, :]
            )
            h_node = dh if h_node is None else (h_node + dh)

        assert h_node is not None
        atom_e = tr.reshape(
            tr.matmul(h_node, tr.asarray(params.readout_w.astype(np_dt), dtype=dt))
            + tr.asarray(params.readout_b.astype(np_dt), dtype=dt)[None, :],
            (g.n_atoms,),
        )
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture=f"mlip-grace-{params.n_layers}l",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=(params.n_layers > 1),
        training_level="GRACE [UNTRAINED RANDOM WEIGHTS]"
        if used_random
        else "GRACE (user params)",
    )
