"""Pure Array-API PET-MAD / UPET (Point-Edge Transformer) Frontend (`pet`).

Implements the exact EPFL Ceriotti Lab Point-Edge Transformer architecture
(Pozdnyakov & Ceriotti, NeurIPS 2023; Mazitov et al. 2025 ``PET-MAD`` / ``UPET``)
in pure Python Array API lowered through :func:`trace_dense_nlist_mlip` into
dynamic ``(N, M)`` TensorIR:

- Exact per-atom adaptive cutoff solver (16-step monotonic bisection + analytical
  implicit-function-theorem Newton step for exact conservative forces) as well as
  fixed cutoff modes, with both ``Bump`` (``C^inf``) and ``Cosine`` switching
- Exact ``CartesianTransformer`` over local node + neighbor edge tokens in NEF
  layout ``(N, 1 + nsel, d_pet)`` with ``PreLN``/``PostLN``, ``RMSNorm``/``LayerNorm``,
  ``SwiGLU`` (``v * sigmoid(g)``)/``SiLU``, expanded center-node channels
  (``d_node != d_pet``), and ``smooth_cutoff_attention`` (exact log-sum-exp-of-others
  with differentiable max gathering and logit soft-capping)
- Exact reversed-edge message passing (``i -> j`` paired with ``j -> i`` at
  ``r_jb + r_ij = 0``, handling periodic self-images seamlessly) with both
  ``feedforward`` (``LayerNorm`` + ``combination_mlp``) and ``residual`` modes
- Exact multi-layer node & edge readout heads, cutoff-weighted edge energy sum,
  per-species ``CompositionModel`` reference energies, and ``Scaler`` rescaling

Supports:
  1. Official UPET pretrained checkpoints (``"pet-mad"``, ``"pet-mad-s"``,
     ``"pet-mad-xs"``, ``"pet-mad-m"``, ``"pet-omat-s"``, ..., or local
     ``.ckpt``/``.pt`` files) via :func:`extract_pet_params` (checks the local
     HuggingFace cache first for offline execution).
  2. Pre-extracted pure-NumPy ``.npz`` archives (created via
     :func:`save_mlip_params_npz`) with **zero PyTorch, upet, or metatrain
     dependency**.
  3. Explicit ``allow_random_weights=True`` synthetic presets for compiler
     benchmarking (never used silently!).
"""

from __future__ import annotations

import math
import os
import re
import typing
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generative_compiler.mlip.array_api_trace import TracedMlipProgram
from generative_compiler.mlip.spec import (
    DenseNlistInputs,
    MlipModelSpec,
    trace_dense_nlist_mlip,
)

from ._param_io import _looks_like_file_path, load_mlip_params_npz

# Periodic table symbols indexed by atomic number Z (1..118).
_Z_TO_SYMBOL: tuple[str, ...] = (
    "",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
)
_SYMBOL_TO_Z: dict[str, int] = {sym: z for z, sym in enumerate(_Z_TO_SYMBOL) if sym}

# Official UPET model alias prefix pattern (e.g. "pet-mad", "pet-mad-s", "pet-omat-m").
_UPET_MODEL_RE = re.compile(
    r"^(?P<base>(?:u)?pet-[a-z0-9]+)(?:-(?P<size>xs|s|m|l|xl))?(?:-v?(?P<ver>\d+\.\d+\.\d+))?$"
)

PET_PRESETS: dict[str, dict[str, int | float]] = {
    "pet-mad": {
        "num_gnn_layers": 2,
        "num_attention_layers": 1,
        "d_pet": 16,
        "d_node": 32,
        "d_head": 16,
        "d_feedforward": 32,
        "num_heads": 2,
        "rcut": 5.0,
        "cutoff_width": 1.0,
        "num_neighbors_adaptive": 0.0,
    },
    "upet-omat": {
        "num_gnn_layers": 2,
        "num_attention_layers": 1,
        "d_pet": 24,
        "d_node": 48,
        "d_head": 24,
        "d_feedforward": 48,
        "num_heads": 2,
        "rcut": 5.5,
        "cutoff_width": 1.0,
        "num_neighbors_adaptive": 0.0,
    },
}


@dataclass(frozen=True)
class PETLayerParams:
    """Exact parameters for one PET ``CartesianTransformer`` GNN layer.

    Per-attention-layer weights are stacked along axis 0 with shape
    ``(num_attention_layers, ...)`` so arbitrary ``num_attention_layers >= 1``
    serializes losslessly through ``save_mlip_params_npz``. Unused optional
    arrays (e.g. ``neighbor_emb`` on layer 0, center projections when
    ``d_node == d_pet``, or combination layers in ``residual`` mode) are stored
    as 0-element ``np.empty((0,))`` arrays.
    """

    edge_emb_w: np.ndarray  # (4, d_pet)
    edge_emb_b: np.ndarray  # (d_pet,)
    compress_w0: np.ndarray  # (2*d_pet or 3*d_pet, d_pet)
    compress_b0: np.ndarray  # (d_pet,)
    compress_w1: np.ndarray  # (d_pet, d_pet)
    compress_b1: np.ndarray  # (d_pet,)
    neighbor_emb: np.ndarray  # (P, d_pet) or empty (0,) on first layer
    # Stacked TransformerLayer weights: leading axis = num_attention_layers
    attn_in_w: np.ndarray  # (L_a, d_pet, 3*d_pet)
    attn_in_b: np.ndarray  # (L_a, 3*d_pet)
    attn_out_w: np.ndarray  # (L_a, d_pet, d_pet)
    attn_out_b: np.ndarray  # (L_a, d_pet)
    norm_attn_w: np.ndarray  # (L_a, d_pet)
    norm_attn_b: np.ndarray  # (L_a, d_pet) or empty (0,) for RMSNorm
    norm_mlp_w: np.ndarray  # (L_a, d_pet)
    norm_mlp_b: np.ndarray  # (L_a, d_pet) or empty (0,) for RMSNorm
    mlp_w_in: np.ndarray  # (L_a, d_pet, d_ff_in)
    mlp_b_in: np.ndarray  # (L_a, d_ff_in)
    mlp_w_out: np.ndarray  # (L_a, d_ff, d_pet)
    mlp_b_out: np.ndarray  # (L_a, d_pet)
    # Optional expanded node-channel projections (when d_node != d_pet)
    center_contract_w: np.ndarray  # (L_a, d_node, d_pet) or empty
    center_contract_b: np.ndarray  # (L_a, d_pet) or empty
    center_expand_w: np.ndarray  # (L_a, d_pet, d_node) or empty
    center_expand_b: np.ndarray  # (L_a, d_node) or empty
    norm_center_w: np.ndarray  # (L_a, d_node) or empty
    norm_center_b: np.ndarray  # (L_a, d_node) or empty
    center_mlp_w_in: np.ndarray  # (L_a, d_node, d_c_in) or empty
    center_mlp_b_in: np.ndarray  # (L_a, d_c_in) or empty
    center_mlp_w_out: np.ndarray  # (L_a, 2*d_node, d_node) or empty
    center_mlp_b_out: np.ndarray  # (L_a, d_node) or empty
    # Feedforward combination_norm (LayerNorm) + combination_mlp
    comb_norm_w: np.ndarray  # (2*d_pet,) or empty
    comb_norm_b: np.ndarray  # (2*d_pet,) or empty
    comb_mlp_w0: np.ndarray  # (2*d_pet, 2*d_pet) or empty
    comb_mlp_b0: np.ndarray  # (2*d_pet,) or empty
    comb_mlp_w1: np.ndarray  # (2*d_pet, d_pet) or empty
    comb_mlp_b1: np.ndarray  # (d_pet,) or empty


@dataclass(frozen=True)
class PETParams:
    """Pure-NumPy parameter bundle for a real EPFL PET / UPET model.

    Losslessly serializable via ``save_mlip_params_npz`` / ``load_mlip_params_npz``
    for zero-PyTorch AOT compilation.
    """

    species: tuple[str, ...]
    rcut: float
    cutoff_width: float
    cutoff_function: str  # "Bump" or "Cosine"
    num_neighbors_adaptive: float  # <= 0.0 disables adaptive cutoff
    adaptive_cutoff_method: str  # "solver" or "grid"
    cutoff_width_adaptive: float
    smooth_attention_cutoff: bool
    d_pet: int
    d_node: int
    d_head_node: int
    d_head_edge: int
    d_feedforward: int
    num_heads: int
    num_attention_layers: int
    num_head_layers: int
    attention_temperature: float
    normalization: str  # "RMSNorm" or "LayerNorm"
    activation: str  # "SwiGLU" or "SiLU"
    transformer_type: str  # "PreLN" or "PostLN"
    featurizer_type: str  # "feedforward" or "residual"
    # Embeddings
    node_embs: tuple[
        np.ndarray, ...
    ]  # 1 (feedforward) or num_gnn_layers (residual) of (P, d_node)
    edge_emb: np.ndarray  # (P, d_pet)
    # GNN layers
    layers: tuple[PETLayerParams, ...]
    # Flattened readout head Linear layers: length = num_readout_layers * num_head_layers
    node_head_ws: tuple[np.ndarray, ...]
    node_head_bs: tuple[np.ndarray, ...]
    edge_head_ws: tuple[np.ndarray, ...]
    edge_head_bs: tuple[np.ndarray, ...]
    # Final scalar energy LinearReadout per readout layer (length = num_readout_layers)
    node_last_ws: tuple[np.ndarray, ...]
    node_last_bs: tuple[np.ndarray, ...]
    edge_last_ws: tuple[np.ndarray, ...]
    edge_last_bs: tuple[np.ndarray, ...]
    # Additive per-species reference energy and global output scale
    comp_energy: np.ndarray  # (P,)
    energy_scale: float
    model_label: str = "PET"


def make_pet_preset(
    preset: str = "pet-mad",
    *,
    species: typing.Sequence[str] = ("Si", "O"),
    seed: int = 202604,
) -> PETParams:
    """Create a compact synthetic random-weight PET bundle for compiler testing."""
    cfg = PET_PRESETS.get(preset.lower(), PET_PRESETS["pet-mad"])
    sp = tuple(species)
    n_sp = len(sp)
    n_gnn = int(cfg["num_gnn_layers"])
    n_attn = int(cfg["num_attention_layers"])
    d_pet = int(cfg["d_pet"])
    d_node = int(cfg["d_node"])
    d_head = int(cfg["d_head"])
    d_ff = int(cfg["d_feedforward"])
    n_heads = int(cfg["num_heads"])
    rcut = float(cfg["rcut"])
    cut_w = float(cfg["cutoff_width"])
    n_ad = float(cfg["num_neighbors_adaptive"])
    rng = np.random.default_rng(seed)

    def _w(d_in: int, d_out: int) -> np.ndarray:
        return rng.normal(0.0, 0.15 / math.sqrt(d_in), size=(d_in, d_out)).astype(
            np.float64
        )

    def _b(d_out: int) -> np.ndarray:
        return np.zeros(d_out, dtype=np.float64)

    empty = np.empty((0,), dtype=np.float64)
    layers: list[PETLayerParams] = []
    for gl in range(n_gnn):
        n_merge = 2 if gl == 0 else 3
        layers.append(
            PETLayerParams(
                edge_emb_w=_w(4, d_pet),
                edge_emb_b=_b(d_pet),
                compress_w0=_w(n_merge * d_pet, d_pet),
                compress_b0=_b(d_pet),
                compress_w1=_w(d_pet, d_pet),
                compress_b1=_b(d_pet),
                neighbor_emb=empty
                if gl == 0
                else rng.normal(0.0, 0.2, size=(n_sp, d_pet)).astype(np.float64),
                attn_in_w=np.stack(
                    [_w(d_pet, 3 * d_pet) for _ in range(n_attn)], axis=0
                ),
                attn_in_b=np.stack([_b(3 * d_pet) for _ in range(n_attn)], axis=0),
                attn_out_w=np.stack([_w(d_pet, d_pet) for _ in range(n_attn)], axis=0),
                attn_out_b=np.stack([_b(d_pet) for _ in range(n_attn)], axis=0),
                norm_attn_w=np.ones((n_attn, d_pet), dtype=np.float64),
                norm_attn_b=empty,
                norm_mlp_w=np.ones((n_attn, d_pet), dtype=np.float64),
                norm_mlp_b=empty,
                mlp_w_in=np.stack([_w(d_pet, 2 * d_ff) for _ in range(n_attn)], axis=0),
                mlp_b_in=np.stack([_b(2 * d_ff) for _ in range(n_attn)], axis=0),
                mlp_w_out=np.stack([_w(d_ff, d_pet) for _ in range(n_attn)], axis=0),
                mlp_b_out=np.stack([_b(d_pet) for _ in range(n_attn)], axis=0),
                center_contract_w=np.stack(
                    [_w(d_node, d_pet) for _ in range(n_attn)], axis=0
                ),
                center_contract_b=np.stack([_b(d_pet) for _ in range(n_attn)], axis=0),
                center_expand_w=np.stack(
                    [_w(d_pet, d_node) for _ in range(n_attn)], axis=0
                ),
                center_expand_b=np.stack([_b(d_node) for _ in range(n_attn)], axis=0),
                norm_center_w=np.ones((n_attn, d_node), dtype=np.float64),
                norm_center_b=empty,
                center_mlp_w_in=np.stack(
                    [_w(d_node, 4 * d_node) for _ in range(n_attn)], axis=0
                ),
                center_mlp_b_in=np.stack(
                    [_b(4 * d_node) for _ in range(n_attn)], axis=0
                ),
                center_mlp_w_out=np.stack(
                    [_w(2 * d_node, d_node) for _ in range(n_attn)], axis=0
                ),
                center_mlp_b_out=np.stack([_b(d_node) for _ in range(n_attn)], axis=0),
                comb_norm_w=np.ones(2 * d_pet, dtype=np.float64),
                comb_norm_b=np.zeros(2 * d_pet, dtype=np.float64),
                comb_mlp_w0=_w(2 * d_pet, 2 * d_pet),
                comb_mlp_b0=_b(2 * d_pet),
                comb_mlp_w1=_w(2 * d_pet, d_pet),
                comb_mlp_b1=_b(d_pet),
            )
        )

    return PETParams(
        species=sp,
        rcut=rcut,
        cutoff_width=cut_w,
        cutoff_function="Bump",
        num_neighbors_adaptive=n_ad,
        adaptive_cutoff_method="solver",
        cutoff_width_adaptive=1.0,
        smooth_attention_cutoff=True,
        d_pet=d_pet,
        d_node=d_node,
        d_head_node=d_head,
        d_head_edge=d_head,
        d_feedforward=d_ff,
        num_heads=n_heads,
        num_attention_layers=n_attn,
        num_head_layers=1,
        attention_temperature=1.0,
        normalization="RMSNorm",
        activation="SwiGLU",
        transformer_type="PreLN",
        featurizer_type="feedforward",
        node_embs=(rng.normal(0.0, 0.2, size=(n_sp, d_node)).astype(np.float64),),
        edge_emb=rng.normal(0.0, 0.2, size=(n_sp, d_pet)).astype(np.float64),
        layers=tuple(layers),
        node_head_ws=(_w(d_node, d_head),),
        node_head_bs=(_b(d_head),),
        edge_head_ws=(_w(d_pet, d_head),),
        edge_head_bs=(_b(d_head),),
        node_last_ws=(_w(d_head, 1),),
        node_last_bs=(_b(1),),
        edge_last_ws=(_w(d_head, 1),),
        edge_last_bs=(_b(1),),
        comp_energy=np.zeros(n_sp, dtype=np.float64),
        energy_scale=1.0,
        model_label=f"PET ({preset})",
    )


def _find_cached_upet_checkpoint(
    base_model: str,
    size: str | None,
    version: str | None,
) -> Path | None:
    """Search the local HuggingFace cache for a matching ``lab-cosmo/upet`` checkpoint."""
    hf_home = Path(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    )
    snaps_dir = hf_home / "hub" / "models--lab-cosmo--upet" / "snapshots"
    if not snaps_dir.is_dir():
        return None

    size_pat = size if size is not None else "s"
    pat_exact = (
        re.compile(
            rf"^{re.escape(base_model)}-{re.escape(size_pat)}-v{re.escape(version)}\.ckpt$"
        )
        if version is not None
        else re.compile(
            rf"^{re.escape(base_model)}-{re.escape(size_pat)}-v(\d+)\.(\d+)\.(\d+)\.ckpt$"
        )
    )
    matches: list[tuple[tuple[int, int, int], Path]] = []
    for snap in snaps_dir.iterdir():
        models_dir = snap / "models"
        if not models_dir.is_dir():
            continue
        for cand in models_dir.iterdir():
            if not cand.is_file():
                continue
            m = pat_exact.match(cand.name)
            if m:
                ver_key = (
                    (0, 0, 0)
                    if version is not None
                    else (int(m.group(1)), int(m.group(2)), int(m.group(3)))
                )
                matches.append((ver_key, cand))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0])
    return matches[-1][1]


def _resolve_official_upet_checkpoint(alias: str) -> tuple[Path, str]:
    """Resolve an official UPET alias (e.g. ``'pet-mad'``) to a local ``.ckpt`` path."""
    norm = alias.strip().lower()
    m = _UPET_MODEL_RE.match(norm)
    if m is None:
        raise ValueError(f"Unrecognized UPET model alias: '{alias}'")
    base = m.group("base")
    if base.startswith("upet-"):
        base = base[1:]  # e.g. "upet-omat" -> "pet-omat"
    size = m.group("size")
    ver = m.group("ver")

    # Prefer local HuggingFace cache so offline environments never hit the network.
    cached = _find_cached_upet_checkpoint(base, size, ver)
    if cached is not None:
        return cached, f"UPET ({cached.stem})"

    try:
        from upet._models import _resolve_and_download_checkpoint
    except ImportError as exc:
        raise ImportError(
            f"Official UPET checkpoint '{alias}' requires the optional 'upet' package "
            "(and 'metatrain'). Install with `pip install upet`, pass a pre-extracted "
            "'.npz' archive, or pass `allow_random_weights=True` for synthetic benchmarking."
        ) from exc

    res_size, res_ver, ckpt_str = _resolve_and_download_checkpoint(
        model=base,
        size=size,
        version=ver if ver is not None else "latest",
    )
    return Path(ckpt_str), f"UPET ({base}-{res_size}-v{res_ver})"


def extract_pet_params(
    source: str | Path,
    *,
    species: typing.Sequence[str] | None = None,
    energy_target: str = "energy",
) -> PETParams:
    """Extract pure-NumPy :class:`PETParams` from an official UPET/metatrain checkpoint.

    Parameters
    ----------
    source
        Official UPET alias (e.g. ``"pet-mad"``, ``"pet-mad-s"``, ``"pet-omat-s"``)
        or path to a local ``.ckpt`` / ``.pt`` checkpoint file.
    species
        Optional ordered subset of element symbols (e.g. ``("O", "H")``) for the
        traced ``type_map``. Defaults to all elements supported by the checkpoint.
    energy_target
        Energy target head name inside the checkpoint (default ``"energy"``).
    """
    raw = str(source).strip()
    cand = Path(raw)
    if cand.is_file():
        ckpt_path = cand
        label = f"UPET ({cand.stem})"
    elif _UPET_MODEL_RE.match(raw.lower()):
        ckpt_path, label = _resolve_official_upet_checkpoint(raw)
    else:
        raise FileNotFoundError(f"UPET/PET checkpoint not found: '{raw}'")

    try:
        from upet._models import load_checkpoint, without_uncertainties
    except ImportError as exc:
        raise ImportError(
            f"Extracting weights from UPET checkpoint '{ckpt_path}' requires the "
            "optional 'upet' (and 'metatrain'/'torch') packages. Install with "
            "`pip install upet`, or pass a pre-extracted '.npz' archive."
        ) from exc

    loaded = load_checkpoint(ckpt_path)
    core = without_uncertainties(loaded)
    pet_model = core.core
    backend = pet_model.backend
    hyp = pet_model.hypers

    if hyp.get("system_conditioning", False):
        raise ValueError(
            f"PET checkpoint '{ckpt_path}' uses system_conditioning=True, which is "
            "not yet supported in the pure Array-API frontend."
        )
    if hyp.get("zbl", False):
        raise ValueError(
            f"PET checkpoint '{ckpt_path}' uses ZBL short-range pair repulsion; "
            "not yet supported in the pure Array-API frontend."
        )
    if hyp.get("long_range", {}).get("enable", False):
        raise ValueError(
            f"PET checkpoint '{ckpt_path}' enables long-range electrostatics; "
            "not yet supported in the pure Array-API frontend."
        )

    atomic_types = [int(z) for z in pet_model.atomic_types]
    z_to_pet_idx = {z: i for i, z in enumerate(atomic_types)}

    if species is None:
        sp = tuple(_Z_TO_SYMBOL[z] for z in atomic_types)
    else:
        sp = tuple(species)

    pet_idx: list[int] = []
    z_list: list[int] = []
    for sym in sp:
        z = _SYMBOL_TO_Z.get(sym)
        if z is None or z not in z_to_pet_idx:
            raise ValueError(
                f"Element {sym!r} is not supported by PET checkpoint '{ckpt_path}'."
            )
        z_list.append(z)
        pet_idx.append(z_to_pet_idx[z])

    sd = {
        k: v.detach().cpu().numpy().astype(np.float64)
        for k, v in backend.state_dict().items()
    }

    def _wt(key: str) -> np.ndarray:
        return np.ascontiguousarray(sd[key].T)

    def _vec(key: str) -> np.ndarray:
        return np.ascontiguousarray(sd[key].reshape(-1))

    d_pet = int(hyp["d_pet"])
    d_node = int(hyp["d_node"])
    d_head_cfg = hyp["d_head"]
    if isinstance(d_head_cfg, dict):
        d_head_node = int(d_head_cfg["node"])
        d_head_edge = int(d_head_cfg["edge"])
    else:
        d_head_node = int(d_head_cfg)
        d_head_edge = int(d_head_cfg)
    d_ff = int(hyp["d_feedforward"])
    num_heads = int(hyp["num_heads"])
    num_gnn_layers = int(hyp["num_gnn_layers"])
    num_attn_layers = int(hyp["num_attention_layers"])
    num_head_layers = int(hyp["num_head_layers"])
    norm_type = str(hyp["normalization"])
    act_type = str(hyp["activation"])
    trans_type = str(hyp["transformer_type"])
    feat_type = str(hyp["featurizer_type"])
    expanded_node = d_node != d_pet
    has_norm_bias = norm_type == "LayerNorm"
    empty = np.empty((0,), dtype=np.float64)

    layers: list[PETLayerParams] = []
    for gl in range(num_gnn_layers):
        gp = f"gnn_layers.{gl}."
        neighbor_emb = (
            empty
            if gl == 0
            else np.ascontiguousarray(sd[gp + "neighbor_embedder.weight"][pet_idx])
        )
        attn_in_w = np.stack(
            [
                _wt(f"{gp}trans.layers.{al}.attention.input_linear.weight")
                for al in range(num_attn_layers)
            ],
            axis=0,
        )
        attn_in_b = np.stack(
            [
                _vec(f"{gp}trans.layers.{al}.attention.input_linear.bias")
                for al in range(num_attn_layers)
            ],
            axis=0,
        )
        attn_out_w = np.stack(
            [
                _wt(f"{gp}trans.layers.{al}.attention.output_linear.weight")
                for al in range(num_attn_layers)
            ],
            axis=0,
        )
        attn_out_b = np.stack(
            [
                _vec(f"{gp}trans.layers.{al}.attention.output_linear.bias")
                for al in range(num_attn_layers)
            ],
            axis=0,
        )
        norm_attn_w = np.stack(
            [
                _vec(f"{gp}trans.layers.{al}.norm_attention.weight")
                for al in range(num_attn_layers)
            ],
            axis=0,
        )
        norm_attn_b = (
            np.stack(
                [
                    _vec(f"{gp}trans.layers.{al}.norm_attention.bias")
                    for al in range(num_attn_layers)
                ],
                axis=0,
            )
            if has_norm_bias
            else empty
        )
        norm_mlp_w = np.stack(
            [
                _vec(f"{gp}trans.layers.{al}.norm_mlp.weight")
                for al in range(num_attn_layers)
            ],
            axis=0,
        )
        norm_mlp_b = (
            np.stack(
                [
                    _vec(f"{gp}trans.layers.{al}.norm_mlp.bias")
                    for al in range(num_attn_layers)
                ],
                axis=0,
            )
            if has_norm_bias
            else empty
        )
        mlp_w_in = np.stack(
            [
                _wt(f"{gp}trans.layers.{al}.mlp.w_in.weight")
                for al in range(num_attn_layers)
            ],
            axis=0,
        )
        mlp_b_in = np.stack(
            [
                _vec(f"{gp}trans.layers.{al}.mlp.w_in.bias")
                for al in range(num_attn_layers)
            ],
            axis=0,
        )
        mlp_w_out = np.stack(
            [
                _wt(f"{gp}trans.layers.{al}.mlp.w_out.weight")
                for al in range(num_attn_layers)
            ],
            axis=0,
        )
        mlp_b_out = np.stack(
            [
                _vec(f"{gp}trans.layers.{al}.mlp.w_out.bias")
                for al in range(num_attn_layers)
            ],
            axis=0,
        )

        if expanded_node:
            center_contract_w = np.stack(
                [
                    _wt(f"{gp}trans.layers.{al}.center_contraction.weight")
                    for al in range(num_attn_layers)
                ],
                axis=0,
            )
            center_contract_b = np.stack(
                [
                    _vec(f"{gp}trans.layers.{al}.center_contraction.bias")
                    for al in range(num_attn_layers)
                ],
                axis=0,
            )
            center_expand_w = np.stack(
                [
                    _wt(f"{gp}trans.layers.{al}.center_expansion.weight")
                    for al in range(num_attn_layers)
                ],
                axis=0,
            )
            center_expand_b = np.stack(
                [
                    _vec(f"{gp}trans.layers.{al}.center_expansion.bias")
                    for al in range(num_attn_layers)
                ],
                axis=0,
            )
            norm_center_w = np.stack(
                [
                    _vec(f"{gp}trans.layers.{al}.norm_center_features.weight")
                    for al in range(num_attn_layers)
                ],
                axis=0,
            )
            norm_center_b = (
                np.stack(
                    [
                        _vec(f"{gp}trans.layers.{al}.norm_center_features.bias")
                        for al in range(num_attn_layers)
                    ],
                    axis=0,
                )
                if has_norm_bias
                else empty
            )
            center_mlp_w_in = np.stack(
                [
                    _wt(f"{gp}trans.layers.{al}.center_mlp.w_in.weight")
                    for al in range(num_attn_layers)
                ],
                axis=0,
            )
            center_mlp_b_in = np.stack(
                [
                    _vec(f"{gp}trans.layers.{al}.center_mlp.w_in.bias")
                    for al in range(num_attn_layers)
                ],
                axis=0,
            )
            center_mlp_w_out = np.stack(
                [
                    _wt(f"{gp}trans.layers.{al}.center_mlp.w_out.weight")
                    for al in range(num_attn_layers)
                ],
                axis=0,
            )
            center_mlp_b_out = np.stack(
                [
                    _vec(f"{gp}trans.layers.{al}.center_mlp.w_out.bias")
                    for al in range(num_attn_layers)
                ],
                axis=0,
            )
        else:
            center_contract_w = center_contract_b = empty
            center_expand_w = center_expand_b = empty
            norm_center_w = norm_center_b = empty
            center_mlp_w_in = center_mlp_b_in = empty
            center_mlp_w_out = center_mlp_b_out = empty

        if feat_type == "feedforward":
            comb_norm_w = _vec(f"combination_norms.{gl}.weight")
            comb_norm_b = _vec(f"combination_norms.{gl}.bias")
            comb_mlp_w0 = _wt(f"combination_mlps.{gl}.0.weight")
            comb_mlp_b0 = _vec(f"combination_mlps.{gl}.0.bias")
            comb_mlp_w1 = _wt(f"combination_mlps.{gl}.2.weight")
            comb_mlp_b1 = _vec(f"combination_mlps.{gl}.2.bias")
        else:
            comb_norm_w = comb_norm_b = empty
            comb_mlp_w0 = comb_mlp_b0 = empty
            comb_mlp_w1 = comb_mlp_b1 = empty

        layers.append(
            PETLayerParams(
                edge_emb_w=_wt(gp + "edge_embedder.weight"),
                edge_emb_b=_vec(gp + "edge_embedder.bias"),
                compress_w0=_wt(gp + "compress.0.weight"),
                compress_b0=_vec(gp + "compress.0.bias"),
                compress_w1=_wt(gp + "compress.2.weight"),
                compress_b1=_vec(gp + "compress.2.bias"),
                neighbor_emb=neighbor_emb,
                attn_in_w=attn_in_w,
                attn_in_b=attn_in_b,
                attn_out_w=attn_out_w,
                attn_out_b=attn_out_b,
                norm_attn_w=norm_attn_w,
                norm_attn_b=norm_attn_b,
                norm_mlp_w=norm_mlp_w,
                norm_mlp_b=norm_mlp_b,
                mlp_w_in=mlp_w_in,
                mlp_b_in=mlp_b_in,
                mlp_w_out=mlp_w_out,
                mlp_b_out=mlp_b_out,
                center_contract_w=center_contract_w,
                center_contract_b=center_contract_b,
                center_expand_w=center_expand_w,
                center_expand_b=center_expand_b,
                norm_center_w=norm_center_w,
                norm_center_b=norm_center_b,
                center_mlp_w_in=center_mlp_w_in,
                center_mlp_b_in=center_mlp_b_in,
                center_mlp_w_out=center_mlp_w_out,
                center_mlp_b_out=center_mlp_b_out,
                comb_norm_w=comb_norm_w,
                comb_norm_b=comb_norm_b,
                comb_mlp_w0=comb_mlp_w0,
                comb_mlp_b0=comb_mlp_b0,
                comb_mlp_w1=comb_mlp_w1,
                comb_mlp_b1=comb_mlp_b1,
            )
        )

    num_readout = 1 if feat_type == "feedforward" else num_gnn_layers
    node_embs = tuple(
        np.ascontiguousarray(sd[f"node_embedders.{i}.weight"][pet_idx])
        for i in range(num_readout)
    )
    edge_emb = np.ascontiguousarray(sd["edge_embedder.weight"][pet_idx])

    if energy_target not in backend.node_heads:
        avail = sorted(backend.node_heads.keys())
        raise ValueError(
            f"Energy target {energy_target!r} not found in PET checkpoint; available: {avail}"
        )

    if backend.conditioned_last_layers.get(energy_target, False):
        raise ValueError(
            f"PET target {energy_target!r} uses type-conditioned ('one-hot') last layers, "
            "which are not yet supported in the pure Array-API frontend."
        )

    node_head_ws: list[np.ndarray] = []
    node_head_bs: list[np.ndarray] = []
    edge_head_ws: list[np.ndarray] = []
    edge_head_bs: list[np.ndarray] = []
    node_last_ws: list[np.ndarray] = []
    node_last_bs: list[np.ndarray] = []
    edge_last_ws: list[np.ndarray] = []
    edge_last_bs: list[np.ndarray] = []

    for r_idx in range(num_readout):
        for hl in range(num_head_layers):
            lin_pos = 2 * hl
            node_head_ws.append(
                _wt(f"node_heads.{energy_target}.{r_idx}.{lin_pos}.weight")
            )
            node_head_bs.append(
                _vec(f"node_heads.{energy_target}.{r_idx}.{lin_pos}.bias")
            )
            edge_head_ws.append(
                _wt(f"edge_heads.{energy_target}.{r_idx}.{lin_pos}.weight")
            )
            edge_head_bs.append(
                _vec(f"edge_heads.{energy_target}.{r_idx}.{lin_pos}.bias")
            )
        blk_keys = list(backend.node_last_layers[energy_target][r_idx].keys())
        if len(blk_keys) != 1:
            raise ValueError(
                f"Expected scalar energy readout with 1 block, got {blk_keys}"
            )
        bk = blk_keys[0]
        node_last_ws.append(
            _wt(f"node_last_layers.{energy_target}.{r_idx}.{bk}.weight")
        )
        node_last_bs.append(_vec(f"node_last_layers.{energy_target}.{r_idx}.{bk}.bias"))
        edge_last_ws.append(
            _wt(f"edge_last_layers.{energy_target}.{r_idx}.{bk}.weight")
        )
        edge_last_bs.append(_vec(f"edge_last_layers.{energy_target}.{r_idx}.{bk}.bias"))

    # Additive composition energy per atomic species
    comp_arr = np.zeros(len(sp), dtype=np.float64)
    for add_mod in getattr(core, "additive_models", ()):
        weights_dict = getattr(getattr(add_mod, "model", None), "weights", None)
        if weights_dict is not None and energy_target in weights_dict:
            blk = weights_dict[energy_target].block()
            zs = blk.samples.values.reshape(-1).tolist()
            vals = blk.values.detach().cpu().numpy().astype(np.float64).reshape(-1)
            z_to_val = {int(z): float(v) for z, v in zip(zs, vals)}
            comp_arr += np.array(
                [z_to_val.get(z, 0.0) for z in z_list], dtype=np.float64
            )

    # Global energy scale factor from Metatrain Scaler
    energy_scale = 1.0
    scaler = getattr(core, "scaler", None)
    if scaler is not None:
        scales_dict = getattr(getattr(scaler, "model", None), "scales", None)
        if scales_dict is not None and energy_target in scales_dict:
            sblk = scales_dict[energy_target].block()
            svals = sblk.values.detach().cpu().numpy().astype(np.float64).reshape(-1)
            if len(svals) == 1:
                energy_scale = float(svals[0])
            else:
                raise ValueError(
                    f"Per-species PET scaler is not yet supported (got {len(svals)} scales)."
                )

    n_nbr_ad = hyp.get("num_neighbors_adaptive")
    return PETParams(
        species=sp,
        rcut=float(hyp["cutoff"]),
        cutoff_width=float(hyp["cutoff_width"]),
        cutoff_function=str(hyp.get("cutoff_function", "Bump")),
        num_neighbors_adaptive=0.0 if n_nbr_ad is None else float(n_nbr_ad),
        adaptive_cutoff_method=str(hyp.get("adaptive_cutoff_method", "solver")),
        cutoff_width_adaptive=float(hyp.get("cutoff_width_adaptive", 1.0)),
        smooth_attention_cutoff=bool(hyp.get("smooth_attention_cutoff", False)),
        d_pet=d_pet,
        d_node=d_node,
        d_head_node=d_head_node,
        d_head_edge=d_head_edge,
        d_feedforward=d_ff,
        num_heads=num_heads,
        num_attention_layers=num_attn_layers,
        num_head_layers=num_head_layers,
        attention_temperature=float(hyp.get("attention_temperature", 1.0)),
        normalization=norm_type,
        activation=act_type,
        transformer_type=trans_type,
        featurizer_type=feat_type,
        node_embs=node_embs,
        edge_emb=edge_emb,
        layers=tuple(layers),
        node_head_ws=tuple(node_head_ws),
        node_head_bs=tuple(node_head_bs),
        edge_head_ws=tuple(edge_head_ws),
        edge_head_bs=tuple(edge_head_bs),
        node_last_ws=tuple(node_last_ws),
        node_last_bs=tuple(node_last_bs),
        edge_last_ws=tuple(edge_last_ws),
        edge_last_bs=tuple(edge_last_bs),
        comp_energy=comp_arr,
        energy_scale=energy_scale,
        model_label=label,
    )


def _resolve_pet_params(
    source: str | Path | PETParams,
    *,
    species: typing.Sequence[str] | None = None,
    energy_target: str = "energy",
    allow_random_weights: bool = False,
) -> tuple[PETParams, bool]:
    """Resolve PET parameters safely without ever silently using random weights."""
    if isinstance(source, PETParams):
        return source, False

    raw = str(source).strip()
    norm = raw.lower()
    cand_path = Path(raw)

    # 1. Existing local file (.npz or .ckpt/.pt)
    if cand_path.is_file():
        suf = cand_path.suffix.lower()
        if suf == ".npz":
            return (
                load_mlip_params_npz(cand_path, PETParams, block_cls=PETLayerParams),
                False,
            )
        if suf in (".ckpt", ".pt", ".pth"):
            return (
                extract_pet_params(
                    cand_path, species=species, energy_target=energy_target
                ),
                False,
            )
        raise ValueError(
            f"Unsupported file extension '{suf}' for PET source '{cand_path}'. "
            "Expected a '.ckpt'/'.pt' checkpoint or a '.npz' archive."
        )

    # 2. Explicit synthetic random weights opt-in for compiler/architecture benchmarking
    if allow_random_weights and norm in PET_PRESETS:
        warnings.warn(
            f"Loading UNTRAINED RANDOM WEIGHTS for frontend 'pet' preset '{raw}' "
            "(allow_random_weights=True). Do NOT use these weights for physical MD.",
            UserWarning,
            stacklevel=3,
        )
        return make_pet_preset(norm, species=species or ("Si", "O")), True

    # 3. Official UPET model alias (e.g. "pet-mad", "pet-mad-s", "pet-omat-s")
    if _UPET_MODEL_RE.match(norm):
        return (
            extract_pet_params(norm, species=species, energy_target=energy_target),
            False,
        )

    # 4. Nonexistent path -> FileNotFoundError
    if _looks_like_file_path(raw):
        raise FileNotFoundError(f"Model file not found for frontend 'pet': '{raw}'.")

    raise ValueError(
        f"Unsupported source '{raw}' for frontend 'pet'. Pass an official UPET "
        "model name (e.g. 'pet-mad', 'pet-mad-s', 'pet-omat-s'), a local '.ckpt' "
        "checkpoint, a pre-extracted '.npz' archive, or a PETParams instance."
    )


def _subset_pet_species(params: PETParams, species: typing.Sequence[str]) -> PETParams:
    """Slice species-indexed tables of ``params`` to the requested ``species`` order."""
    sp = tuple(species)
    if sp == params.species:
        return params
    idx_map = {s: i for i, s in enumerate(params.species)}
    missing = [s for s in sp if s not in idx_map]
    if missing:
        raise ValueError(
            f"Requested species {missing} not present in PETParams.species={params.species}."
        )
    sel = [idx_map[s] for s in sp]
    new_layers = tuple(
        PETLayerParams(
            edge_emb_w=lyr.edge_emb_w,
            edge_emb_b=lyr.edge_emb_b,
            compress_w0=lyr.compress_w0,
            compress_b0=lyr.compress_b0,
            compress_w1=lyr.compress_w1,
            compress_b1=lyr.compress_b1,
            neighbor_emb=lyr.neighbor_emb
            if lyr.neighbor_emb.size == 0
            else np.ascontiguousarray(lyr.neighbor_emb[sel]),
            attn_in_w=lyr.attn_in_w,
            attn_in_b=lyr.attn_in_b,
            attn_out_w=lyr.attn_out_w,
            attn_out_b=lyr.attn_out_b,
            norm_attn_w=lyr.norm_attn_w,
            norm_attn_b=lyr.norm_attn_b,
            norm_mlp_w=lyr.norm_mlp_w,
            norm_mlp_b=lyr.norm_mlp_b,
            mlp_w_in=lyr.mlp_w_in,
            mlp_b_in=lyr.mlp_b_in,
            mlp_w_out=lyr.mlp_w_out,
            mlp_b_out=lyr.mlp_b_out,
            center_contract_w=lyr.center_contract_w,
            center_contract_b=lyr.center_contract_b,
            center_expand_w=lyr.center_expand_w,
            center_expand_b=lyr.center_expand_b,
            norm_center_w=lyr.norm_center_w,
            norm_center_b=lyr.norm_center_b,
            center_mlp_w_in=lyr.center_mlp_w_in,
            center_mlp_b_in=lyr.center_mlp_b_in,
            center_mlp_w_out=lyr.center_mlp_w_out,
            center_mlp_b_out=lyr.center_mlp_b_out,
            comb_norm_w=lyr.comb_norm_w,
            comb_norm_b=lyr.comb_norm_b,
            comb_mlp_w0=lyr.comb_mlp_w0,
            comb_mlp_b0=lyr.comb_mlp_b0,
            comb_mlp_w1=lyr.comb_mlp_w1,
            comb_mlp_b1=lyr.comb_mlp_b1,
        )
        for lyr in params.layers
    )
    return PETParams(
        species=sp,
        rcut=params.rcut,
        cutoff_width=params.cutoff_width,
        cutoff_function=params.cutoff_function,
        num_neighbors_adaptive=params.num_neighbors_adaptive,
        adaptive_cutoff_method=params.adaptive_cutoff_method,
        cutoff_width_adaptive=params.cutoff_width_adaptive,
        smooth_attention_cutoff=params.smooth_attention_cutoff,
        d_pet=params.d_pet,
        d_node=params.d_node,
        d_head_node=params.d_head_node,
        d_head_edge=params.d_head_edge,
        d_feedforward=params.d_feedforward,
        num_heads=params.num_heads,
        num_attention_layers=params.num_attention_layers,
        num_head_layers=params.num_head_layers,
        attention_temperature=params.attention_temperature,
        normalization=params.normalization,
        activation=params.activation,
        transformer_type=params.transformer_type,
        featurizer_type=params.featurizer_type,
        node_embs=tuple(np.ascontiguousarray(ne[sel]) for ne in params.node_embs),
        edge_emb=np.ascontiguousarray(params.edge_emb[sel]),
        layers=new_layers,
        node_head_ws=params.node_head_ws,
        node_head_bs=params.node_head_bs,
        edge_head_ws=params.edge_head_ws,
        edge_head_bs=params.edge_head_bs,
        node_last_ws=params.node_last_ws,
        node_last_bs=params.node_last_bs,
        edge_last_ws=params.edge_last_ws,
        edge_last_bs=params.edge_last_bs,
        comp_energy=np.ascontiguousarray(params.comp_energy[sel]),
        energy_scale=params.energy_scale,
        model_label=params.model_label,
    )


def _stable_sigmoid(tr: typing.Any, z: typing.Any, *, is_f64: bool) -> typing.Any:
    """Cancellation-free sigmoid matching ``torch.sigmoid`` for extreme tail values."""
    lim = 500.0 if is_f64 else 80.0
    zc = tr.clip(z, -lim, lim)
    return tr.where(
        zc >= 0.0, 1.0 / (1.0 + tr.exp(-zc)), tr.exp(zc) / (1.0 + tr.exp(zc))
    )


def _silu(tr: typing.Any, x: typing.Any, *, is_f64: bool) -> typing.Any:
    return x * _stable_sigmoid(tr, x, is_f64=is_f64)


def _cutoff_bump(
    tr: typing.Any, val: typing.Any, cut: typing.Any, width: float, *, is_f64: bool
) -> typing.Any:
    """Exact ``metatrain.pet.modules.utilities.cutoff_func_bump``."""
    scaled = (val - (cut - width)) / width
    clamped = tr.clip(scaled, 1e-6, 1.0 - 1e-6)
    s = math.pi * clamped
    return _stable_sigmoid(tr, 2.0 * tr.cos(s) / tr.sin(s), is_f64=is_f64)


def _cutoff_cosine(
    tr: typing.Any, val: typing.Any, cut: typing.Any, width: float
) -> typing.Any:
    """Exact ``metatrain.pet.modules.utilities.cutoff_func_cosine``."""
    scaled = (val - (cut - width)) / width
    clamped = tr.clip(scaled, 0.0, 1.0)
    return 0.5 * (1.0 + tr.cos(math.pi * clamped))


def _apply_norm(
    tr: typing.Any,
    x: typing.Any,
    w: np.ndarray,
    b: np.ndarray,
    *,
    norm_type: str,
    dim: int,
    eps_rms: float,
    np_dt: typing.Any,
    dt: str,
) -> typing.Any:
    wt = tr.asarray(w.astype(np_dt), dtype=dt)
    if norm_type == "RMSNorm":
        msq = tr.sum(x * x, axis=-1, keepdims=True) * (1.0 / float(dim))
        return x * (1.0 / tr.sqrt(msq + eps_rms)) * wt
    # LayerNorm (eps=1e-5 matching PyTorch nn.LayerNorm)
    mu = tr.sum(x, axis=-1, keepdims=True) * (1.0 / float(dim))
    xc = x - mu
    var = tr.sum(xc * xc, axis=-1, keepdims=True) * (1.0 / float(dim))
    bt = tr.asarray(b.astype(np_dt), dtype=dt)
    return xc * (1.0 / tr.sqrt(var + 1e-5)) * wt + bt


def _linear(
    tr: typing.Any,
    x: typing.Any,
    w: np.ndarray,
    b: np.ndarray,
    *,
    np_dt: typing.Any,
    dt: str,
) -> typing.Any:
    return tr.matmul(x, tr.asarray(w.astype(np_dt), dtype=dt)) + tr.asarray(
        b.astype(np_dt), dtype=dt
    )


def _feedforward(
    tr: typing.Any,
    x: typing.Any,
    w_in: np.ndarray,
    b_in: np.ndarray,
    w_out: np.ndarray,
    b_out: np.ndarray,
    *,
    activation: str,
    d_ff: int,
    is_f64: bool,
    np_dt: typing.Any,
    dt: str,
) -> typing.Any:
    """Exact ``metatrain.pet.modules.transformer.FeedForward`` (SwiGLU or SiLU)."""
    h = _linear(tr, x, w_in, b_in, np_dt=np_dt, dt=dt)
    if activation.lower() == "swiglu":
        # Note: metatrain PET SwiGLU uses v * sigmoid(g) (not silu(g)).
        v = h[..., :d_ff]
        g = h[..., d_ff:]
        h = v * _stable_sigmoid(tr, g, is_f64=is_f64)
    else:
        h = _silu(tr, h, is_f64=is_f64)
    return _linear(tr, h, w_out, b_out, np_dt=np_dt, dt=dt)


def _softmax_last(tr: typing.Any, x: typing.Any) -> typing.Any:
    xm = tr.stop_gradient(tr.max(x, axis=-1, keepdims=True))
    ex = tr.exp(x - xm)
    return ex / tr.sum(ex, axis=-1, keepdims=True)


def load_and_trace_pet(
    source: str | Path | PETParams,
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    max_neighbors: int = 64,
    trace_n_atoms: int = 5,
    trace_n_all: int | None = None,
    energy_target: str = "energy",
    allow_random_weights: bool = False,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Load and trace an EPFL Point-Edge Transformer (``PET-MAD`` / ``UPET``) into dynamic ``(N, M)`` TensorIR.

    Parameters
    ----------
    source
        Official UPET alias (``"pet-mad"``, ``"pet-mad-s"``, ...), local
        ``.ckpt``/``.pt`` file, pre-extracted ``.npz`` archive, or
        :class:`PETParams` instance.
    species
        Optional ordered element subset for the traced ``type_map``.
    edge_dtype
        Floating-point precision (``"float32"`` or ``"float64"``).
    max_neighbors
        Fixed dense neighbor-list width ``nsel`` for the NEF grid ``(N, nsel)``.
        Must be at least as large as the maximum number of neighbors per atom
        within the runtime neighbor-list cutoff.
    trace_n_atoms, trace_n_all
        Concrete trace extents promoted to symbolic axes ``N`` and ``M``.
        Defaults to ``trace_n_all = trace_n_atoms + 2`` when omitted so periodic
        ghost slicing (``M >= N``) is preserved generically.
    energy_target
        Energy head key inside a multi-variant UPET checkpoint (default ``"energy"``).
    allow_random_weights
        Explicit opt-in for synthetic random weights when passing a preset name.
    """
    params, used_random = _resolve_pet_params(
        source,
        species=species,
        energy_target=energy_target,
        allow_random_weights=allow_random_weights,
    )
    if species is not None:
        params = _subset_pet_species(params, species)

    sp = params.species
    nsel = int(max_neighbors)
    if nsel < 1:
        raise ValueError(f"max_neighbors must be >= 1, got {nsel}")
    n_tr = int(trace_n_atoms)
    m_tr = int(trace_n_all) if trace_n_all is not None else (n_tr + 2)

    is_f64 = edge_dtype == "float64"
    np_dt = np.float64 if is_f64 else np.float32
    eps_rms = float(np.finfo(np_dt).eps)
    neg_inf = -1.0e30
    log_min = 1.0e-300 if is_f64 else 1.0e-30

    cutoff = float(params.rcut)
    cut_w = float(params.cutoff_width)
    cut_fn = params.cutoff_function.lower()
    use_adaptive = params.num_neighbors_adaptive > 0.0
    n_nbr_ad = float(params.num_neighbors_adaptive)
    cut_w_ad = float(params.cutoff_width_adaptive)
    smooth_attn = bool(params.smooth_attention_cutoff)

    d_pet = int(params.d_pet)
    d_node = int(params.d_node)
    d_ff = int(params.d_feedforward)
    n_heads = int(params.num_heads)
    d_h = d_pet // n_heads
    scale_attn = 1.0 / (math.sqrt(float(d_h)) * float(params.attention_temperature))
    n_attn = int(params.num_attention_layers)
    n_head_layers = int(params.num_head_layers)
    expanded_node = d_node != d_pet
    is_pre_ln = params.transformer_type == "PreLN"
    is_feedforward = params.featurizer_type == "feedforward"
    norm_type = params.normalization
    act_type = params.activation
    e_scale = float(params.energy_scale)

    def _eval_cutoff(tr: typing.Any, dist: typing.Any, cut: typing.Any) -> typing.Any:
        if cut_fn == "bump":
            return _cutoff_bump(tr, dist, cut, cut_w, is_f64=is_f64)
        return _cutoff_cosine(tr, dist, cut, cut_w)

    def energy_fn(d: DenseNlistInputs):
        tr = d.xp
        dt = edge_dtype
        n_atoms = d.n_atoms
        seq_len = 1 + nsel

        loc = d.extended_coord[0, :n_atoms, :]
        nlist = d.nlist[0]
        mask = d.nlist_mask[0]
        mapping = d.mapping[0]
        loc_t = d.local_atype[0]
        nbr_t = tr.take(d.extended_atype[0], nlist, axis=0)
        nbr_owner = tr.take(mapping, nlist, axis=0)

        nbr_coord = tr.take(d.extended_coord[0], nlist, axis=0)
        raw_ev = nbr_coord - loc[:, None, :]
        ev_m = tr.where(mask[:, :, None], raw_ev, 0.0)
        # Match structures.py: edge_distances = norm(edge_vectors) + 1e-15 (avoid 0 grad on pads).
        r_pre = tr.sqrt(tr.sum(ev_m * ev_m, axis=-1) + 1e-30) + 1e-15

        # 1. Per-atom adaptive cutoff (bisection + analytical IFT backward) or fixed cutoff
        if use_adaptive:
            d_det = tr.stop_gradient(r_pre)
            inv_cut = 1.0 / cutoff

            def _n_total(r_atom: typing.Any, d_mat: typing.Any) -> typing.Any:
                pe = tr.where(
                    mask,
                    _cutoff_bump(tr, d_mat, r_atom[:, None], cut_w_ad, is_f64=is_f64),
                    0.0,
                )
                return tr.sum(pe, axis=-1) + n_nbr_ad * ((r_atom * inv_cut) ** 3)

            r_lo = tr.zeros((n_atoms,), dtype=dt)
            r_hi = tr.full((n_atoms,), cutoff, dtype=dt)
            r_cur = 0.5 * r_hi
            for _ in range(16):
                below = (_n_total(r_cur, d_det) - n_nbr_ad) <= 0.0
                r_lo = tr.where(below, r_cur, r_lo)
                r_hi = tr.where(below, r_hi, r_cur)
                r_cur = 0.5 * (r_lo + r_hi)

            # Analytical derivative dn_total / dr at the bisection root for IFT step
            sc_r = (d_det - (r_cur[:, None] - cut_w_ad)) / cut_w_ad
            act_r = mask & (sc_r > 0.0) & (sc_r < 1.0)
            sr = math.pi * tr.clip(sc_r, 1e-6, 1.0 - 1e-6)
            sin_sr = tr.sin(sr)
            tc = tr.tanh(tr.cos(sr) / sin_sr)
            df_dr = tr.where(
                act_r,
                (0.5 * math.pi / cut_w_ad) * (1.0 - tc * tc) / (sin_sr * sin_sr),
                0.0,
            )
            dn_root = tr.stop_gradient(
                tr.maximum(
                    tr.sum(df_dr, axis=-1)
                    + 3.0 * n_nbr_ad * ((r_cur * inv_cut) ** 2) * inv_cut,
                    1e-6,
                )
            )
            r_det = tr.stop_gradient(r_cur)
            n_res = _n_total(r_det, r_pre) - n_nbr_ad
            atom_cut = tr.clip(r_det - n_res / dn_root, cutoff / 16.0, cutoff)
            pair_cut = 0.5 * (atom_cut[:, None] + tr.take(atom_cut, nbr_owner, axis=0))
        else:
            pair_cut = tr.full((n_atoms, nsel), cutoff, dtype=dt)

        active = mask & (r_pre <= pair_cut)
        active_f = tr.where(active, 1.0, 0.0)
        cf = tr.where(active, _eval_cutoff(tr, r_pre, pair_cut), 0.0)

        ev = tr.where(active[:, :, None], raw_ev, 0.0)
        ed = tr.sqrt(tr.sum(ev * ev, axis=-1) + 1e-15)
        ev_ed = tr.concat([ev, ed[:, :, None]], axis=-1)

        # 2. Exact reversed-edge matching (edge (i -> j, S) pairs with (j -> i, -S) via r_jb + r_ij == 0)
        ev_det = tr.stop_gradient(ev)
        ev_j = tr.take(ev_det, nbr_owner, axis=0)  # (N, nsel, nsel, 3)
        act_j_f = tr.take(active_f, nbr_owner, axis=0)  # (N, nsel, nsel)
        diff2 = tr.sum((ev_j + ev_det[:, :, None, :]) ** 2, axis=-1)
        is_rev_f = tr.where(
            active[:, :, None] & (act_j_f > 0.5) & (diff2 < 1e-6), 1.0, 0.0
        )

        # 3. Precompute static attention masks & smooth-cutoff row-0 terms
        ones_n1 = tr.ones((n_atoms, 1), dtype=dt)
        tot_pad_f = tr.concat([ones_n1, active_f], axis=1)  # (N, 1+nsel)
        cf_tok = tr.where(tot_pad_f > 0.5, tr.concat([ones_n1, cf], axis=1), 0.0)

        cf_rows = tr.broadcast_to(cf_tok[:, None, :], (n_atoms, nsel, seq_len))
        if smooth_attn:
            eye_rows = np.zeros((1, nsel, seq_len), dtype=np_dt)
            for a in range(nsel):
                eye_rows[0, a, a + 1] = 1.0
            is_self_row = (tr.asarray(eye_rows, dtype=dt) > 0.5) & active[:, :, None]
            cf_rows = tr.where(is_self_row, 1.0, cf_rows)
        attn_bias_rows = tr.where(
            cf_rows <= 0.0, neg_inf, tr.log(tr.maximum(cf_rows, 1e-15))
        )[:, None, :, :]

        f0 = cf_tok[:, None, None, :]  # (N, 1, 1, 1+nsel)
        excl0 = f0 <= 0.0
        ins0 = f0 >= 1.0
        log_f0 = tr.where(f0 > 1e-15, tr.log(tr.maximum(f0, 1e-15)), neg_inf)
        log_1mf0 = tr.log1p(-tr.where(ins0, 0.0, f0))
        attn_bias_row0 = tr.where(excl0, neg_inf, tr.log(tr.maximum(f0, 1e-15)))
        idx_s = tr.asarray(
            np.arange(seq_len, dtype=np_dt)[None, None, None, :], dtype=dt
        )

        # 4. Initial species embeddings
        h_edge = tr.take(
            tr.asarray(params.edge_emb.astype(np_dt), dtype=dt), nbr_t, axis=0
        )
        h_node = (
            tr.take(
                tr.asarray(params.node_embs[0].astype(np_dt), dtype=dt), loc_t, axis=0
            )
            if is_feedforward
            else None
        )

        node_feats_out: list[typing.Any] = []
        edge_feats_out: list[typing.Any] = []

        # 5. GNN message-passing layers
        for gl, lyr in enumerate(params.layers):
            if not is_feedforward:
                h_node = tr.take(
                    tr.asarray(params.node_embs[gl].astype(np_dt), dtype=dt),
                    loc_t,
                    axis=0,
                )
            assert h_node is not None

            ee = _linear(tr, ev_ed, lyr.edge_emb_w, lyr.edge_emb_b, np_dt=np_dt, dt=dt)
            if gl == 0:
                et = tr.concat([ee, h_edge], axis=-1)
            else:
                ne = tr.take(
                    tr.asarray(lyr.neighbor_emb.astype(np_dt), dtype=dt), nbr_t, axis=0
                )
                et = tr.concat([ee, ne, h_edge], axis=-1)
            et = _linear(
                tr,
                _silu(
                    tr,
                    _linear(
                        tr, et, lyr.compress_w0, lyr.compress_b0, np_dt=np_dt, dt=dt
                    ),
                    is_f64=is_f64,
                ),
                lyr.compress_w1,
                lyr.compress_b1,
                np_dt=np_dt,
                dt=dt,
            )

            cur_node = h_node
            cur_edge = et
            for al in range(n_attn):
                in_node = (
                    _linear(
                        tr,
                        cur_node,
                        lyr.center_contract_w[al],
                        lyr.center_contract_b[al],
                        np_dt=np_dt,
                        dt=dt,
                    )
                    if expanded_node
                    else cur_node
                )
                tokens = tr.concat([in_node[:, None, :], cur_edge], axis=1)
                attn_in = (
                    _apply_norm(
                        tr,
                        tokens,
                        lyr.norm_attn_w[al],
                        lyr.norm_attn_b[al]
                        if lyr.norm_attn_b.size
                        else lyr.norm_attn_b,
                        norm_type=norm_type,
                        dim=d_pet,
                        eps_rms=eps_rms,
                        np_dt=np_dt,
                        dt=dt,
                    )
                    if is_pre_ln
                    else tokens
                )

                qkv = tr.permute_dims(
                    tr.reshape(
                        _linear(
                            tr,
                            attn_in,
                            lyr.attn_in_w[al],
                            lyr.attn_in_b[al],
                            np_dt=np_dt,
                            dt=dt,
                        ),
                        (n_atoms, seq_len, 3, n_heads, d_h),
                    ),
                    (2, 0, 3, 1, 4),
                )
                q_mat, k_mat, v_mat = qkv[0], qkv[1], qkv[2]
                k_t = tr.permute_dims(k_mat, (0, 1, 3, 2))

                if smooth_attn:
                    c_logits = 5.0 * tr.tanh(
                        (scale_attn * tr.matmul(q_mat[:, :, :1, :], k_t)) / 5.0
                    )
                    u_oth = tr.where(excl0, neg_inf, c_logits + 8.0 * log_f0)
                    u_max_det = tr.stop_gradient(tr.max(u_oth, axis=-1, keepdims=True))
                    first_idx = tr.stop_gradient(
                        tr.min(
                            tr.where(u_oth >= u_max_det, idx_s, float(seq_len)),
                            axis=-1,
                            keepdims=True,
                        )
                    )
                    is_max = idx_s == first_idx
                    # Differentiable gather of the max element (exact match to PyTorch gather).
                    x_max = tr.sum(tr.where(is_max, u_oth, 0.0), axis=-1, keepdims=True)
                    rest = tr.where(is_max, neg_inf, u_oth)
                    r_max = tr.stop_gradient(tr.max(rest, axis=-1, keepdims=True))
                    log_rest = r_max + tr.log(
                        tr.maximum(
                            tr.sum(tr.exp(rest - r_max), axis=-1, keepdims=True),
                            log_min,
                        )
                    )
                    log_oth = tr.where(
                        is_max,
                        log_rest,
                        x_max
                        + tr.log1p(
                            tr.maximum(
                                tr.exp(log_rest - x_max) - tr.exp(rest - x_max),
                                -1.0 + 1e-15,
                            )
                        ),
                    )
                    sp_in = log_1mf0 + c_logits - log_oth
                    sp = tr.where(
                        sp_in > 20.0,
                        sp_in,
                        tr.log1p(tr.exp(tr.clip(sp_in, -80.0, 20.0))),
                    )
                    scores0 = c_logits + tr.where(
                        ins0, 0.0, tr.where(excl0, neg_inf, log_f0 - sp)
                    )
                    w0 = _softmax_last(tr, scores0)
                else:
                    scores0 = (
                        scale_attn * tr.matmul(q_mat[:, :, :1, :], k_t) + attn_bias_row0
                    )
                    w0 = _softmax_last(tr, scores0)
                central_out = tr.matmul(w0, v_mat)

                e_scores = (
                    scale_attn * tr.matmul(q_mat[:, :, 1:, :], k_t) + attn_bias_rows
                )
                others_out = tr.matmul(_softmax_last(tr, e_scores), v_mat)

                attn_flat = tr.reshape(
                    tr.permute_dims(
                        tr.concat([central_out, others_out], axis=2), (0, 2, 1, 3)
                    ),
                    (n_atoms, seq_len, d_pet),
                )
                attn_out = _linear(
                    tr,
                    attn_flat,
                    lyr.attn_out_w[al],
                    lyr.attn_out_b[al],
                    np_dt=np_dt,
                    dt=dt,
                )

                if is_pre_ln:
                    out_n = attn_out[:, 0, :]
                    out_e = attn_out[:, 1:, :]
                    if expanded_node:
                        cur_node = cur_node + _linear(
                            tr,
                            out_n,
                            lyr.center_expand_w[al],
                            lyr.center_expand_b[al],
                            np_dt=np_dt,
                            dt=dt,
                        )
                        cur_node = cur_node + _feedforward(
                            tr,
                            _apply_norm(
                                tr,
                                cur_node,
                                lyr.norm_center_w[al],
                                lyr.norm_center_b[al]
                                if lyr.norm_center_b.size
                                else lyr.norm_center_b,
                                norm_type=norm_type,
                                dim=d_node,
                                eps_rms=eps_rms,
                                np_dt=np_dt,
                                dt=dt,
                            ),
                            lyr.center_mlp_w_in[al],
                            lyr.center_mlp_b_in[al],
                            lyr.center_mlp_w_out[al],
                            lyr.center_mlp_b_out[al],
                            activation=act_type,
                            d_ff=2 * d_node,
                            is_f64=is_f64,
                            np_dt=np_dt,
                            dt=dt,
                        )
                    else:
                        cur_node = cur_node + out_n

                    cur_edge = cur_edge + out_e
                    cur_edge = cur_edge + _feedforward(
                        tr,
                        _apply_norm(
                            tr,
                            cur_edge,
                            lyr.norm_mlp_w[al],
                            lyr.norm_mlp_b[al]
                            if lyr.norm_mlp_b.size
                            else lyr.norm_mlp_b,
                            norm_type=norm_type,
                            dim=d_pet,
                            eps_rms=eps_rms,
                            np_dt=np_dt,
                            dt=dt,
                        ),
                        lyr.mlp_w_in[al],
                        lyr.mlp_b_in[al],
                        lyr.mlp_w_out[al],
                        lyr.mlp_b_out[al],
                        activation=act_type,
                        d_ff=d_ff,
                        is_f64=is_f64,
                        np_dt=np_dt,
                        dt=dt,
                    )
                else:
                    # PostLN variant
                    tok_post = _apply_norm(
                        tr,
                        tokens + attn_out,
                        lyr.norm_attn_w[al],
                        lyr.norm_attn_b[al]
                        if lyr.norm_attn_b.size
                        else lyr.norm_attn_b,
                        norm_type=norm_type,
                        dim=d_pet,
                        eps_rms=eps_rms,
                        np_dt=np_dt,
                        dt=dt,
                    )
                    tok_post = _apply_norm(
                        tr,
                        tok_post
                        + _feedforward(
                            tr,
                            tok_post,
                            lyr.mlp_w_in[al],
                            lyr.mlp_b_in[al],
                            lyr.mlp_w_out[al],
                            lyr.mlp_b_out[al],
                            activation=act_type,
                            d_ff=d_ff,
                            is_f64=is_f64,
                            np_dt=np_dt,
                            dt=dt,
                        ),
                        lyr.norm_mlp_w[al],
                        lyr.norm_mlp_b[al] if lyr.norm_mlp_b.size else lyr.norm_mlp_b,
                        norm_type=norm_type,
                        dim=d_pet,
                        eps_rms=eps_rms,
                        np_dt=np_dt,
                        dt=dt,
                    )
                    out_n = tok_post[:, 0, :]
                    cur_edge = tok_post[:, 1:, :]
                    if expanded_node:
                        cur_node = cur_node + _linear(
                            tr,
                            out_n,
                            lyr.center_expand_w[al],
                            lyr.center_expand_b[al],
                            np_dt=np_dt,
                            dt=dt,
                        )
                        cur_node = cur_node + _feedforward(
                            tr,
                            _apply_norm(
                                tr,
                                cur_node,
                                lyr.norm_center_w[al],
                                lyr.norm_center_b[al]
                                if lyr.norm_center_b.size
                                else lyr.norm_center_b,
                                norm_type=norm_type,
                                dim=d_node,
                                eps_rms=eps_rms,
                                np_dt=np_dt,
                                dt=dt,
                            ),
                            lyr.center_mlp_w_in[al],
                            lyr.center_mlp_b_in[al],
                            lyr.center_mlp_w_out[al],
                            lyr.center_mlp_b_out[al],
                            activation=act_type,
                            d_ff=2 * d_node,
                            is_f64=is_f64,
                            np_dt=np_dt,
                            dt=dt,
                        )
                    else:
                        cur_node = out_n

            # Reversed-edge message passing
            rev_e = tr.matmul(
                is_rev_f[:, :, None, :], tr.take(cur_edge, nbr_owner, axis=0)
            )[:, :, 0, :]

            if is_feedforward:
                h_node = cur_node
                cn = _apply_norm(
                    tr,
                    tr.concat([cur_edge, rev_e], axis=-1),
                    lyr.comb_norm_w,
                    lyr.comb_norm_b,
                    norm_type="LayerNorm",
                    dim=2 * d_pet,
                    eps_rms=eps_rms,
                    np_dt=np_dt,
                    dt=dt,
                )
                cm = _linear(
                    tr,
                    _silu(
                        tr,
                        _linear(
                            tr, cn, lyr.comb_mlp_w0, lyr.comb_mlp_b0, np_dt=np_dt, dt=dt
                        ),
                        is_f64=is_f64,
                    ),
                    lyr.comb_mlp_w1,
                    lyr.comb_mlp_b1,
                    np_dt=np_dt,
                    dt=dt,
                )
                h_edge = h_edge + cur_edge + cm
            else:
                node_feats_out.append(cur_node)
                edge_feats_out.append(cur_edge)
                h_edge = 0.5 * (h_edge + rev_e)

        if is_feedforward:
            assert h_node is not None
            node_feats_out.append(h_node)
            edge_feats_out.append(h_edge)

        # 6. Readout heads + cutoff-weighted edge sum + global scale + species reference energy
        e_model: typing.Any = tr.zeros((n_atoms,), dtype=dt)
        for r_idx in range(len(node_feats_out)):
            nh = node_feats_out[r_idx]
            eh = edge_feats_out[r_idx]
            for hl in range(n_head_layers):
                k = r_idx * n_head_layers + hl
                nh = _silu(
                    tr,
                    _linear(
                        tr,
                        nh,
                        params.node_head_ws[k],
                        params.node_head_bs[k],
                        np_dt=np_dt,
                        dt=dt,
                    ),
                    is_f64=is_f64,
                )
                eh = _silu(
                    tr,
                    _linear(
                        tr,
                        eh,
                        params.edge_head_ws[k],
                        params.edge_head_bs[k],
                        np_dt=np_dt,
                        dt=dt,
                    ),
                    is_f64=is_f64,
                )
            ne_out = _linear(
                tr,
                nh,
                params.node_last_ws[r_idx],
                params.node_last_bs[r_idx],
                np_dt=np_dt,
                dt=dt,
            )[:, 0]
            ee_raw = _linear(
                tr,
                eh,
                params.edge_last_ws[r_idx],
                params.edge_last_bs[r_idx],
                np_dt=np_dt,
                dt=dt,
            )[:, :, 0]
            ee_out = tr.sum(tr.where(active, ee_raw, 0.0) * cf, axis=-1)
            e_model = e_model + ne_out + ee_out

        comp_e = tr.take(
            tr.asarray(params.comp_energy.astype(np_dt), dtype=dt), loc_t, axis=0
        )
        e_atom = e_scale * e_model + comp_e
        return tr.sum(e_atom), e_atom

    training_level = (
        "PET [UNTRAINED RANDOM WEIGHTS]" if used_random else params.model_label
    )
    return trace_dense_nlist_mlip(
        energy_fn,
        rcut=cutoff,
        species=sp,
        sel=[nsel],
        mixed_types=True,
        architecture="pet-transformer",
        trace_n_atoms=n_tr,
        trace_n_all=m_tr,
        edge_dtype=edge_dtype,
        training_level=training_level,
    )
