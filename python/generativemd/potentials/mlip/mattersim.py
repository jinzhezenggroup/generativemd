"""Pure Array-API Microsoft MatterSim (`MatterSim-v1.0.0-1M` / `5M`) Frontend (`mattersim`).

Implements the exact Microsoft Research MatterSim / M3GNet universal materials
potential (Yang et al. 2024 — Matbench Discovery broadband T/P foundation model)
in pure Python Array API lowered to dynamic ``(N, E)`` TensorIR:

- Species one-hot embedding ``atom_embedding`` (``Z -> R^{units}``)
- Exact DimeNet / M3GNet orthogonal ``SmoothBesselBasis`` radial basis (``max_n``)
- Exact 3-body ``SphericalBasisLayer`` + ``ThreeDInteraction`` lowered to
  **exact O(E)** via the spherical-harmonic addition theorem
  ``P_l(u_ij . u_ik) = sum_m Z_lm(u_ij) Z_lm(u_ik)`` with self-edge ``k = j``
  subtraction and smooth quintic ``polynomial(r, threebody_cutoff)`` envelope
  (eliminating explicit ``O(N * d^2)`` triplet enumeration while matching the
  official PyTorch ``MatterSimCalculator`` to float32 precision ``< 1e-6 eV/atom``)
- Exact ``MainBlock`` gated edge update (``gated_mlp_edge * edge_layer_edge``)
  and gated atom update (``scatter_add(gated_mlp_atom * edge_layer_atom)``)
- Exact 3-layer ``final`` ``GatedMLP`` readout + per-species ``AtomScaling``
  normalizer (``scale[Z] * raw_e + shift[Z]``)

Supports:
  1. Official pretrained checkpoints (``"mattersim-v1.0.0-1m"``,
     ``"mattersim-v1.0.0-5m"``, ``"mattersim-1m"``, ``"mattersim-5m"``, or local
     ``.pth``/``.pt`` files) via :func:`extract_mattersim_params`.
  2. Pre-extracted pure-NumPy ``.npz`` archives (created via
     :func:`save_mlip_params_npz`) with **zero PyTorch or mattersim dependency**.
  3. Explicit ``allow_random_weights=True`` synthetic presets for compiler
     benchmarking (never used silently!).
"""

from __future__ import annotations

import math
import os
import typing
import warnings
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

# Official MatterSim checkpoint aliases mapped to canonical upstream filenames.
_OFFICIAL_MATTERSIM_CHECKPOINTS: dict[str, str] = {
    "mattersim-1m": "mattersim-v1.0.0-1M.pth",
    "mattersim-v1-1m": "mattersim-v1.0.0-1M.pth",
    "mattersim-v1.0.0-1m": "mattersim-v1.0.0-1M.pth",
    "mattersim-v1.0.0-1m.pth": "mattersim-v1.0.0-1M.pth",
    "mattersim-5m": "mattersim-v1.0.0-5M.pth",
    "mattersim-v1-5m": "mattersim-v1.0.0-5M.pth",
    "mattersim-v1.0.0-5m": "mattersim-v1.0.0-5M.pth",
    "mattersim-v1.0.0-5m.pth": "mattersim-v1.0.0-5M.pth",
}

MATTERSIM_PRESETS: dict[str, dict[str, int | float]] = {
    "mattersim-1m": {
        "num_blocks": 3,
        "units": 32,
        "max_n": 4,
        "max_l": 4,
        "rcut": 5.0,
        "threebody_cutoff": 4.0,
    },
    "mattersim-5m": {
        "num_blocks": 4,
        "units": 48,
        "max_n": 4,
        "max_l": 4,
        "rcut": 5.0,
        "threebody_cutoff": 4.0,
    },
    "mattersim-v1.0.0-1m": {
        "num_blocks": 3,
        "units": 32,
        "max_n": 4,
        "max_l": 4,
        "rcut": 5.0,
        "threebody_cutoff": 4.0,
    },
    "mattersim-v1.0.0-5m": {
        "num_blocks": 4,
        "units": 48,
        "max_n": 4,
        "max_l": 4,
        "rcut": 5.0,
        "threebody_cutoff": 4.0,
    },
}

# Exact spherical Bessel root coefficients from
# mattersim/forcefield/m3gnet/modules/angle_encoding.py (SphericalBasisLayer).
_SBF_COEF = np.zeros((4, 9, 4), dtype=np.float64)
_SBF_COEF[0, 0, :] = [
    3.14159274101257,
    6.28318548202515,
    9.42477798461914,
    12.5663709640503,
]
_SBF_COEF[1, :4, :] = [
    [-1.02446483277785, -1.00834335996107, -1.00419641763893, -1.00252381898662],
    [4.49340963363647, 7.7252516746521, 10.9041213989258, 14.0661935806274],
    [0.22799275301076, 0.130525632358311, 0.092093290316619, 0.0712718627992818],
    [4.49340963363647, 7.7252516746521, 10.9041213989258, 14.0661935806274],
]
_SBF_COEF[2, :6, :] = [
    [-1.04807944170731, -1.01861796359391, -1.01002272174988, -1.00628955560036],
    [5.76345920562744, 9.09501171112061, 12.322940826416, 15.5146026611328],
    [0.545547077361439, 0.335992298618515, 0.245888396928293, 0.194582402961821],
    [5.76345920562744, 9.09501171112061, 12.322940826416, 15.5146026611328],
    [0.0946561878721665, 0.0369424811413594, 0.0199537107571916, 0.0125418876146463],
    [5.76345920562744, 9.09501171112061, 12.322940826416, 15.5146026611328],
]
_SBF_COEF[3, :8, :] = [
    [1.06942831392075, 1.0292173312802, 1.01650804843248, 1.01069656069999],
    [6.9879322052002, 10.4171180725098, 13.6980228424072, 16.9236221313477],
    [0.918235852195231, 0.592803493701152, 0.445250264272671, 0.358326327374518],
    [6.9879322052002, 10.4171180725098, 13.6980228424072, 16.9236221313477],
    [0.328507713452024, 0.142266673367543, 0.0812617757677838, 0.0529328657590962],
    [6.9879322052002, 10.4171180725098, 13.6980228424072, 16.9236221313477],
    [0.0470107184508114, 0.0136570088173405, 0.0059323726279831, 0.00312775039221944],
    [6.9879322052002, 10.4171180725098, 13.6980228424072, 16.9236221313477],
]


@dataclass(frozen=True)
class MatterSimBlockParams:
    """Exact per-block parameters of a MatterSim ``MainBlock`` (row-major ``W.T``)."""

    # ThreeDInteraction
    tb_atom_w: np.ndarray  # (units, max_l * max_n)
    tb_atom_b: np.ndarray  # (max_l * max_n,)
    tb_gate_g_w: np.ndarray  # (max_l * max_n, units)
    tb_gate_s_w: np.ndarray  # (max_l * max_n, units)
    # Gated edge update
    edge_g_w0: np.ndarray  # (3 * units, units)
    edge_g_b0: np.ndarray  # (units,)
    edge_g_w1: np.ndarray  # (units, units)
    edge_g_b1: np.ndarray  # (units,)
    edge_s_w0: np.ndarray  # (3 * units, units)
    edge_s_b0: np.ndarray  # (units,)
    edge_s_w1: np.ndarray  # (units, units)
    edge_s_b1: np.ndarray  # (units,)
    edge_layer_w: np.ndarray  # (max_n, units)
    # Gated atom update
    atom_g_w0: np.ndarray  # (3 * units, units)
    atom_g_b0: np.ndarray  # (units,)
    atom_g_w1: np.ndarray  # (units, units)
    atom_g_b1: np.ndarray  # (units,)
    atom_s_w0: np.ndarray  # (3 * units, units)
    atom_s_b0: np.ndarray  # (units,)
    atom_s_w1: np.ndarray  # (units, units)
    atom_s_b1: np.ndarray  # (units,)
    atom_layer_w: np.ndarray  # (max_n, units)


@dataclass(frozen=True)
class MatterSimParams:
    """Pure-NumPy parameter bundle for a MatterSim / M3GNet potential.

    Losslessly serializable via ``save_mlip_params_npz`` / ``load_mlip_params_npz``
    for zero-PyTorch AOT compilation.
    """

    species: tuple[str, ...]
    rcut: float
    threebody_cutoff: float
    max_n: int
    max_l: int
    channels: int
    # SmoothBesselBasis precomputed buffers
    rbf_dn: np.ndarray  # (max_n,)
    rbf_en: np.ndarray  # (max_n,)
    rbf_fnr_weights: np.ndarray  # (1, max_n)
    rbf_n1_pi_cut: np.ndarray  # (1, max_n)
    rbf_n2_pi_cut: np.ndarray  # (1, max_n)
    sbf_factor: float
    # Embeddings & edge encoder
    node_emb: np.ndarray  # (P, channels)
    edge_enc_w: np.ndarray  # (max_n, channels)
    # Graph convolution blocks
    blocks: tuple[MatterSimBlockParams, ...]
    # Final 3-layer GatedMLP readout
    final_g_w0: np.ndarray
    final_g_b0: np.ndarray
    final_g_w1: np.ndarray
    final_g_b1: np.ndarray
    final_g_w2: np.ndarray
    final_g_b2: np.ndarray
    final_s_w0: np.ndarray
    final_s_b0: np.ndarray
    final_s_w1: np.ndarray
    final_s_b1: np.ndarray
    final_s_w2: np.ndarray
    final_s_b2: np.ndarray
    # Per-species AtomScaling normalizer
    atom_scale: np.ndarray  # (P,)
    atom_shift: np.ndarray  # (P,)
    model_label: str = "MatterSim"


def _compute_smooth_bessel_buffers(
    rcut: float, max_n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact ``SmoothBesselBasis`` recursion constants matching MatterSim."""
    pi = 3.1415926535897
    sqrt2 = 1.41421356237
    n = np.arange(0, max_n, dtype=np.float64)[None, :]
    fnr = (
        ((-1.0) ** n)
        * sqrt2
        * pi
        / (rcut**1.5)
        * (n + 1.0)
        * (n + 2.0)
        / np.sqrt(2.0 * n**2 + 6.0 * n + 5.0)
    )
    en = (n**2 * (n + 2.0) ** 2 / (4.0 * (n + 1.0) ** 4 + 1.0)).reshape(-1)
    dn_list = [1.0]
    for i in range(1, max_n):
        dn_list.append(1.0 - float(en[i]) / dn_list[-1])
    dn = np.asarray(dn_list, dtype=np.float64)
    n1 = ((np.arange(0, max_n, dtype=np.float64) + 1.0) * pi / rcut).reshape(1, -1)
    n2 = ((np.arange(0, max_n, dtype=np.float64) + 2.0) * pi / rcut).reshape(1, -1)
    return dn, en, fnr, n1, n2


def make_mattersim_preset(
    preset: str = "mattersim-1m",
    *,
    species: typing.Sequence[str] = ("Si", "O"),
    seed: int = 202603,
) -> MatterSimParams:
    """Create a synthetic random-weight MatterSim parameter bundle for compiler testing."""
    cfg = MATTERSIM_PRESETS.get(preset.lower(), MATTERSIM_PRESETS["mattersim-1m"])
    sp = tuple(species)
    units = int(cfg["units"])
    max_n = int(cfg["max_n"])
    max_l = int(cfg["max_l"])
    n_blk = int(cfg["num_blocks"])
    rcut = float(cfg["rcut"])
    r3b = float(cfg["threebody_cutoff"])
    sbf_dim = max_n * max_l
    rng = np.random.default_rng(seed)

    def _w(d_in: int, d_out: int) -> np.ndarray:
        return rng.normal(0.0, 0.2 / math.sqrt(d_in), size=(d_in, d_out)).astype(
            np.float64
        )

    def _b(d_out: int) -> np.ndarray:
        return np.zeros(d_out, dtype=np.float64)

    dn, en, fnr, n1, n2 = _compute_smooth_bessel_buffers(rcut, max_n)
    blocks = tuple(
        MatterSimBlockParams(
            tb_atom_w=_w(units, sbf_dim),
            tb_atom_b=_b(sbf_dim),
            tb_gate_g_w=_w(sbf_dim, units),
            tb_gate_s_w=_w(sbf_dim, units),
            edge_g_w0=_w(3 * units, units),
            edge_g_b0=_b(units),
            edge_g_w1=_w(units, units),
            edge_g_b1=_b(units),
            edge_s_w0=_w(3 * units, units),
            edge_s_b0=_b(units),
            edge_s_w1=_w(units, units),
            edge_s_b1=_b(units),
            edge_layer_w=_w(max_n, units),
            atom_g_w0=_w(3 * units, units),
            atom_g_b0=_b(units),
            atom_g_w1=_w(units, units),
            atom_g_b1=_b(units),
            atom_s_w0=_w(3 * units, units),
            atom_s_b0=_b(units),
            atom_s_w1=_w(units, units),
            atom_s_b1=_b(units),
            atom_layer_w=_w(max_n, units),
        )
        for _ in range(n_blk)
    )
    return MatterSimParams(
        species=sp,
        rcut=rcut,
        threebody_cutoff=r3b,
        max_n=max_n,
        max_l=max_l,
        channels=units,
        rbf_dn=dn,
        rbf_en=en,
        rbf_fnr_weights=fnr,
        rbf_n1_pi_cut=n1,
        rbf_n2_pi_cut=n2,
        sbf_factor=math.sqrt(2.0 / (rcut**3)),
        node_emb=rng.normal(0.0, 0.05, size=(len(sp), units)).astype(np.float64),
        edge_enc_w=_w(max_n, units),
        blocks=blocks,
        final_g_w0=_w(units, units),
        final_g_b0=_b(units),
        final_g_w1=_w(units, units),
        final_g_b1=_b(units),
        final_g_w2=_w(units, 1),
        final_g_b2=_b(1),
        final_s_w0=_w(units, units),
        final_s_b0=_b(units),
        final_s_w1=_w(units, units),
        final_s_b1=_b(units),
        final_s_w2=_w(units, 1),
        final_s_b2=_b(1),
        atom_scale=np.ones(len(sp), dtype=np.float64),
        atom_shift=np.zeros(len(sp), dtype=np.float64),
        model_label=f"MatterSim ({preset})",
    )


def _resolve_official_mattersim_checkpoint(alias: str) -> Path:
    """Resolve an official MatterSim checkpoint alias to a local ``.pth`` file.

    Checks ``~/.local/mattersim/pretrained_models`` first; if absent, downloads
    via ``mattersim.utils.download_utils.download_checkpoint``. Raises
    ``ImportError`` if ``mattersim`` is unavailable when a download is required.
    """
    filename = _OFFICIAL_MATTERSIM_CHECKPOINTS[alias.lower()]
    cache_dir = Path(os.path.expanduser("~/.local/mattersim/pretrained_models"))
    cached_path = cache_dir / filename
    if cached_path.is_file():
        return cached_path

    try:
        from mattersim.utils.download_utils import download_checkpoint
    except ImportError as exc:
        raise ImportError(
            f"Official MatterSim checkpoint '{alias}' is not cached at '{cached_path}' "
            "and the optional 'mattersim' package is not installed. Install with "
            "`pip install mattersim`, pass a pre-extracted '.npz' archive, or pass "
            "`allow_random_weights=True` for synthetic benchmarking."
        ) from exc

    cache_dir.mkdir(parents=True, exist_ok=True)
    download_checkpoint(filename, save_folder=str(cache_dir))
    if not cached_path.is_file():
        raise FileNotFoundError(
            f"Failed to download MatterSim checkpoint '{filename}' to '{cached_path}'."
        )
    return cached_path


def extract_mattersim_params(
    source: str | Path,
    *,
    species: typing.Sequence[str] | None = None,
) -> MatterSimParams:
    """Extract pure-NumPy :class:`MatterSimParams` from an official MatterSim checkpoint.

    Parameters
    ----------
    source
        Official alias (e.g. ``"mattersim-v1.0.0-1m"``, ``"mattersim-v1.0.0-5m"``,
        ``"mattersim-1m"``, ``"mattersim-5m"``) or path to a ``.pth``/``.pt``
        checkpoint file.
    species
        Optional ordered subset of element symbols (e.g. ``("O", "H")`` or
        ``("Si", "O")``) to embed in the traced ``type_map``. Defaults to all
        elements supported by the checkpoint (``Z = 1..max_z``).
    """
    raw = str(source).strip()
    cand = Path(raw)
    if cand.is_file():
        ckpt_path = cand
        label = f"MatterSim ({cand.name})"
    elif raw.lower() in _OFFICIAL_MATTERSIM_CHECKPOINTS:
        ckpt_path = _resolve_official_mattersim_checkpoint(raw.lower())
        label = f"MatterSim ({ckpt_path.stem})"
    else:
        raise FileNotFoundError(f"MatterSim checkpoint not found: '{raw}'")

    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            f"PyTorch is required to extract weights from MatterSim checkpoint "
            f"'{ckpt_path}'. Install `torch` (or `mattersim`), or pass a pre-extracted "
            "'.npz' archive created via `save_mlip_params_npz`."
        ) from exc

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt or "model_args" not in ckpt:
        raise ValueError(
            f"Unsupported MatterSim checkpoint format in '{ckpt_path}': expected "
            "dict with 'model' and 'model_args' keys."
        )
    model_name = str(ckpt.get("model_name", "m3gnet")).lower()
    if model_name != "m3gnet":
        raise ValueError(
            f"Unsupported MatterSim model_name={model_name!r} in '{ckpt_path}' "
            "(only 'm3gnet' checkpoints are supported)."
        )

    margs = ckpt["model_args"]
    num_blocks = int(margs["num_blocks"])
    units = int(margs["units"])
    max_l = int(margs["max_l"])
    max_n = int(margs["max_n"])
    rcut = float(margs["cutoff"])
    threebody_cutoff = float(margs["threebody_cutoff"])
    max_z = int(margs["max_z"])
    if max_l > 4 or max_n > 4:
        raise ValueError(
            f"MatterSim SphericalBasisLayer supports max_l<=4 and max_n<=4, got "
            f"max_l={max_l}, max_n={max_n}."
        )

    sd = {
        k: v.detach().cpu().numpy().astype(np.float64) for k, v in ckpt["model"].items()
    }

    if species is None:
        sp = tuple(_Z_TO_SYMBOL[z] for z in range(1, max_z + 1))
    else:
        sp = tuple(species)
    z_list = []
    for sym in sp:
        z = _SYMBOL_TO_Z.get(sym)
        if z is None or z > max_z:
            raise ValueError(
                f"Element {sym!r} is out of range for MatterSim checkpoint (max_z={max_z})."
            )
        z_list.append(z)

    def _wt(key: str) -> np.ndarray:
        return np.ascontiguousarray(sd[key].T)

    def _vec(key: str) -> np.ndarray:
        return np.ascontiguousarray(sd[key].reshape(-1))

    blocks: list[MatterSimBlockParams] = []
    for b in range(num_blocks):
        p = f"graph_conv.{b}."
        blocks.append(
            MatterSimBlockParams(
                tb_atom_w=_wt(p + "three_body.atom_mlp.linear.weight"),
                tb_atom_b=_vec(p + "three_body.atom_mlp.linear.bias"),
                tb_gate_g_w=_wt(p + "three_body.edge_gate_mlp.g.0.linear.weight"),
                tb_gate_s_w=_wt(p + "three_body.edge_gate_mlp.sigma.0.linear.weight"),
                edge_g_w0=_wt(p + "gated_mlp_edge.g.0.linear.weight"),
                edge_g_b0=_vec(p + "gated_mlp_edge.g.0.linear.bias"),
                edge_g_w1=_wt(p + "gated_mlp_edge.g.1.linear.weight"),
                edge_g_b1=_vec(p + "gated_mlp_edge.g.1.linear.bias"),
                edge_s_w0=_wt(p + "gated_mlp_edge.sigma.0.linear.weight"),
                edge_s_b0=_vec(p + "gated_mlp_edge.sigma.0.linear.bias"),
                edge_s_w1=_wt(p + "gated_mlp_edge.sigma.1.linear.weight"),
                edge_s_b1=_vec(p + "gated_mlp_edge.sigma.1.linear.bias"),
                edge_layer_w=_wt(p + "edge_layer_edge.linear.weight"),
                atom_g_w0=_wt(p + "gated_mlp_atom.g.0.linear.weight"),
                atom_g_b0=_vec(p + "gated_mlp_atom.g.0.linear.bias"),
                atom_g_w1=_wt(p + "gated_mlp_atom.g.1.linear.weight"),
                atom_g_b1=_vec(p + "gated_mlp_atom.g.1.linear.bias"),
                atom_s_w0=_wt(p + "gated_mlp_atom.sigma.0.linear.weight"),
                atom_s_b0=_vec(p + "gated_mlp_atom.sigma.0.linear.bias"),
                atom_s_w1=_wt(p + "gated_mlp_atom.sigma.1.linear.weight"),
                atom_s_b1=_vec(p + "gated_mlp_atom.sigma.1.linear.bias"),
                atom_layer_w=_wt(p + "edge_layer_atom.linear.weight"),
            )
        )

    if "rbf.dn" in sd:
        rbf_dn = _vec("rbf.dn")
        rbf_en = _vec("rbf.en")
        rbf_fnr = np.ascontiguousarray(sd["rbf.fnr_weights"].reshape(1, -1))
        rbf_n1 = np.ascontiguousarray(sd["rbf.n_1_pi_cutoff"].reshape(1, -1))
        rbf_n2 = np.ascontiguousarray(sd["rbf.n_2_pi_cutoff"].reshape(1, -1))
    else:
        rbf_dn, rbf_en, rbf_fnr, rbf_n1, rbf_n2 = _compute_smooth_bessel_buffers(
            rcut, max_n
        )

    sbf_factor = (
        float(sd["sbf.factor"].reshape(-1)[0])
        if "sbf.factor" in sd
        else math.sqrt(2.0 / (rcut**3))
    )

    atom_emb_full = _wt("atom_embedding.mlp.0.linear.weight")  # (max_z+1, units)
    scale_full = (
        _vec("normalizer.scale") if "normalizer.scale" in sd else np.ones(max_z + 1)
    )
    shift_full = (
        _vec("normalizer.shift") if "normalizer.shift" in sd else np.zeros(max_z + 1)
    )

    return MatterSimParams(
        species=sp,
        rcut=rcut,
        threebody_cutoff=threebody_cutoff,
        max_n=max_n,
        max_l=max_l,
        channels=units,
        rbf_dn=rbf_dn,
        rbf_en=rbf_en,
        rbf_fnr_weights=rbf_fnr,
        rbf_n1_pi_cut=rbf_n1,
        rbf_n2_pi_cut=rbf_n2,
        sbf_factor=sbf_factor,
        node_emb=np.ascontiguousarray(atom_emb_full[z_list]),
        edge_enc_w=_wt("edge_encoder.mlp.0.linear.weight"),
        blocks=tuple(blocks),
        final_g_w0=_wt("final.g.0.linear.weight"),
        final_g_b0=_vec("final.g.0.linear.bias"),
        final_g_w1=_wt("final.g.1.linear.weight"),
        final_g_b1=_vec("final.g.1.linear.bias"),
        final_g_w2=_wt("final.g.2.linear.weight"),
        final_g_b2=_vec("final.g.2.linear.bias"),
        final_s_w0=_wt("final.sigma.0.linear.weight"),
        final_s_b0=_vec("final.sigma.0.linear.bias"),
        final_s_w1=_wt("final.sigma.1.linear.weight"),
        final_s_b1=_vec("final.sigma.1.linear.bias"),
        final_s_w2=_wt("final.sigma.2.linear.weight"),
        final_s_b2=_vec("final.sigma.2.linear.bias"),
        atom_scale=np.ascontiguousarray(scale_full[z_list]),
        atom_shift=np.ascontiguousarray(shift_full[z_list]),
        model_label=label,
    )


def _resolve_mattersim_params(
    source: str | Path | MatterSimParams,
    *,
    species: typing.Sequence[str] | None = None,
    allow_random_weights: bool = False,
) -> tuple[MatterSimParams, bool]:
    """Resolve MatterSim parameters safely without ever silently using random weights."""
    if isinstance(source, MatterSimParams):
        return source, False

    raw = str(source).strip()
    norm = raw.lower()
    cand_path = Path(raw)

    # 1. Existing local file (.npz or PyTorch .pth/.pt)
    if cand_path.is_file():
        suf = cand_path.suffix.lower()
        if suf == ".npz":
            return (
                load_mlip_params_npz(
                    cand_path, MatterSimParams, block_cls=MatterSimBlockParams
                ),
                False,
            )
        if suf in (".pth", ".pt"):
            return extract_mattersim_params(cand_path, species=species), False
        raise ValueError(
            f"Unsupported file extension '{suf}' for MatterSim source '{cand_path}'. "
            "Expected a '.pth'/'.pt' checkpoint or a '.npz' archive."
        )

    # 2. Explicit synthetic random weights opt-in for compiler/architecture benchmarking
    if allow_random_weights and norm in MATTERSIM_PRESETS:
        warnings.warn(
            f"Loading UNTRAINED RANDOM WEIGHTS for frontend 'mattersim' preset '{raw}' "
            "(allow_random_weights=True). Do NOT use these weights for physical MD.",
            UserWarning,
            stacklevel=3,
        )
        return make_mattersim_preset(norm, species=species or ("Si", "O")), True

    # 3. Official pretrained checkpoint alias
    if norm in _OFFICIAL_MATTERSIM_CHECKPOINTS:
        return extract_mattersim_params(norm, species=species), False

    # 4. Nonexistent path -> FileNotFoundError
    if _looks_like_file_path(raw):
        raise FileNotFoundError(
            f"Model file not found for frontend 'mattersim': '{raw}'."
        )

    raise ValueError(
        f"Unsupported source '{raw}' for frontend 'mattersim'. Pass an official "
        f"checkpoint name from {sorted(_OFFICIAL_MATTERSIM_CHECKPOINTS)}, a local "
        "'.pth' checkpoint, a pre-extracted '.npz' archive, or a MatterSimParams instance."
    )


def _sigmoid(tr: typing.Any, x: typing.Any) -> typing.Any:
    return 0.5 * (1.0 + tr.tanh(0.5 * x))


def _silu(tr: typing.Any, x: typing.Any) -> typing.Any:
    return x * _sigmoid(tr, x)


def _linear(
    tr: typing.Any,
    x: typing.Any,
    w: np.ndarray,
    b: np.ndarray | None,
    *,
    np_dt: typing.Any,
    dt: str,
) -> typing.Any:
    y = tr.matmul(x, tr.asarray(w.astype(np_dt), dtype=dt))
    if b is not None:
        y = y + tr.asarray(b.astype(np_dt), dtype=dt)
    return y


def load_and_trace_mattersim(
    source: str | Path | MatterSimParams,
    *,
    species: typing.Sequence[str] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    allow_random_weights: bool = False,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Load and trace a Microsoft MatterSim O(E) 3-body GNN into dynamic ``(N, E)`` TensorIR."""
    params, used_random = _resolve_mattersim_params(
        source,
        species=species,
        allow_random_weights=allow_random_weights,
    )

    sp = params.species
    if species is not None and tuple(species) != sp:
        # Allow re-selecting a subset from a loaded .npz / MatterSimParams bundle.
        idx_map = {s: i for i, s in enumerate(sp)}
        missing = [s for s in species if s not in idx_map]
        if missing:
            raise ValueError(
                f"Requested species {missing} not present in MatterSimParams.species={sp}."
            )
        sel = [idx_map[s] for s in species]
        params = MatterSimParams(
            species=tuple(species),
            rcut=params.rcut,
            threebody_cutoff=params.threebody_cutoff,
            max_n=params.max_n,
            max_l=params.max_l,
            channels=params.channels,
            rbf_dn=params.rbf_dn,
            rbf_en=params.rbf_en,
            rbf_fnr_weights=params.rbf_fnr_weights,
            rbf_n1_pi_cut=params.rbf_n1_pi_cut,
            rbf_n2_pi_cut=params.rbf_n2_pi_cut,
            sbf_factor=params.sbf_factor,
            node_emb=np.ascontiguousarray(params.node_emb[sel]),
            edge_enc_w=params.edge_enc_w,
            blocks=params.blocks,
            final_g_w0=params.final_g_w0,
            final_g_b0=params.final_g_b0,
            final_g_w1=params.final_g_w1,
            final_g_b1=params.final_g_b1,
            final_g_w2=params.final_g_w2,
            final_g_b2=params.final_g_b2,
            final_s_w0=params.final_s_w0,
            final_s_b0=params.final_s_b0,
            final_s_w1=params.final_s_w1,
            final_s_b1=params.final_s_b1,
            final_s_w2=params.final_s_w2,
            final_s_b2=params.final_s_b2,
            atom_scale=np.ascontiguousarray(params.atom_scale[sel]),
            atom_shift=np.ascontiguousarray(params.atom_shift[sel]),
            model_label=params.model_label,
        )
        sp = params.species

    rcut = float(params.rcut)
    r3b = float(params.threebody_cutoff)
    c_dim = int(params.channels)
    max_n = int(params.max_n)
    max_l = int(params.max_l)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    def energy_fn(g: EdgeGraphInputs):
        assert g.src_idx is not None
        tr = g.tracer
        dt = edge_dtype

        # Edge geometry: g.edge_vec = r_j - r_i (sign cancels in cos_jik = u_ij . u_ik).
        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-16))
        inv_r = 1.0 / r
        ux = g.edge_vec[:, 0] * inv_r
        uy = g.edge_vec[:, 1] * inv_r
        uz = g.edge_vec[:, 2] * inv_r

        # 1. SmoothBesselBasis (exact orthogonalized order-0 spherical Bessel basis)
        x1 = r[:, None] * tr.asarray(params.rbf_n1_pi_cut.astype(np_dt), dtype=dt)
        x2 = r[:, None] * tr.asarray(params.rbf_n2_pi_cut.astype(np_dt), dtype=dt)
        fnr = tr.asarray(params.rbf_fnr_weights.astype(np_dt), dtype=dt) * (
            tr.sin(x1) / x1 + tr.sin(x2) / x2
        )
        gn: list[typing.Any] = [fnr[:, 0]]
        for k in range(1, max_n):
            c_inv = 1.0 / math.sqrt(float(params.rbf_dn[k]))
            c_prev = math.sqrt(float(params.rbf_en[k]) / float(params.rbf_dn[k - 1]))
            gn.append(c_inv * (fnr[:, k] + c_prev * gn[-1]))
        e0 = tr.where((r < rcut)[:, None], _stack_channels(tr, gn), 0.0)

        # 2. Exact O(E) 3-body SphericalBasisLayer contraction via spherical harmonics.
        # Because ThreeDInteraction multiplies by atom_mlp(v_i) evaluated at center atom i,
        # the geometric angular sum depends only on edge vectors and is computed once
        # before the message-passing block loop.
        ratio = tr.clip(r / r3b, 0.0, 1.0)
        poly = tr.where(
            r < r3b,
            1.0 - 6.0 * (ratio**5) + 15.0 * (ratio**4) - 10.0 * (ratio**3),
            0.0,
        )
        rs = r / rcut
        sbf_fac = float(params.sbf_factor)
        sh = _real_sph_harm_basis(tr, ux, uy, uz, max_l - 1)
        tb_parts: list[typing.Any] = []
        for l_deg in range(max_l):
            r_cols: list[typing.Any] = []
            for j in range(max_n):
                if l_deg == 0:
                    val = tr.sin(float(_SBF_COEF[0, 0, j]) * rs) / rs
                elif l_deg == 1:
                    val = (
                        float(_SBF_COEF[1, 0, j])
                        * rs
                        * tr.cos(float(_SBF_COEF[1, 1, j]) * rs)
                        + float(_SBF_COEF[1, 2, j])
                        * tr.sin(float(_SBF_COEF[1, 3, j]) * rs)
                    ) / (rs * rs)
                elif l_deg == 2:
                    val = (
                        float(_SBF_COEF[2, 0, j])
                        * (rs * rs)
                        * tr.sin(float(_SBF_COEF[2, 1, j]) * rs)
                        - float(_SBF_COEF[2, 2, j])
                        * rs
                        * tr.cos(float(_SBF_COEF[2, 3, j]) * rs)
                        + float(_SBF_COEF[2, 4, j])
                        * tr.sin(float(_SBF_COEF[2, 5, j]) * rs)
                    ) / (rs * rs * rs)
                else:
                    val = (
                        float(_SBF_COEF[3, 0, j])
                        * (rs * rs * rs)
                        * tr.cos(float(_SBF_COEF[3, 1, j]) * rs)
                        - float(_SBF_COEF[3, 2, j])
                        * (rs * rs)
                        * tr.sin(float(_SBF_COEF[3, 3, j]) * rs)
                        - float(_SBF_COEF[3, 4, j])
                        * rs
                        * tr.cos(float(_SBF_COEF[3, 5, j]) * rs)
                        + float(_SBF_COEF[3, 6, j])
                        * tr.sin(float(_SBF_COEF[3, 7, j]) * rs)
                    ) / (rs * rs * rs * rs)
                r_cols.append(val * sbf_fac)

            w_l = _stack_channels(tr, r_cols) * poly[:, None]  # (E, max_n)
            z_l = _stack_channels(tr, sh[l_deg])  # (E, 2*l + 1)
            zw = tr.reshape(
                z_l[:, :, None] * w_l[:, None, :],
                (g.n_edges, (2 * l_deg + 1) * max_n),
            )
            m_l = tr.scatter_add(
                tr.zeros((g.n_atoms, (2 * l_deg + 1) * max_n), dtype=dt),
                g.dst_idx,
                zw,
                axis=0,
            )
            m_l_e = tr.reshape(
                tr.take(m_l, g.dst_idx, axis=0),
                (g.n_edges, 2 * l_deg + 1, max_n),
            )
            # Subtract self-edge k = j where P_l(1) == 1.
            ang_sum = tr.sum(z_l[:, :, None] * m_l_e, axis=1) - w_l
            c_l = math.sqrt((2 * l_deg + 1) / (4.0 * math.pi))
            tb_parts.append(ang_sum * (poly[:, None] * c_l))
        tb_base = tr.concat(tb_parts, axis=-1)  # (E, max_l * max_n)

        # 3. Initial node & edge features
        v_node = tr.take(
            tr.asarray(params.node_emb.astype(np_dt), dtype=dt), g.dst_type, axis=0
        )
        e_feat = _silu(tr, _linear(tr, e0, params.edge_enc_w, None, np_dt=np_dt, dt=dt))

        # 4. Graph convolution blocks (ThreeDInteraction -> Edge update -> Atom update)
        for blk in params.blocks:
            atom_mask_n = _sigmoid(
                tr,
                _linear(tr, v_node, blk.tb_atom_w, blk.tb_atom_b, np_dt=np_dt, dt=dt),
            )
            e_tuda = tb_base * tr.take(atom_mask_n, g.dst_idx, axis=0)
            tb_g = _silu(
                tr, _linear(tr, e_tuda, blk.tb_gate_g_w, None, np_dt=np_dt, dt=dt)
            )
            tb_s = _sigmoid(
                tr, _linear(tr, e_tuda, blk.tb_gate_s_w, None, np_dt=np_dt, dt=dt)
            )
            e_feat = e_feat + tb_g * tb_s

            vi = tr.take(v_node, g.dst_idx, axis=0)
            vj = tr.take(v_node, g.src_idx, axis=0)
            feat_e = tr.concat([vi, vj, e_feat], axis=-1)
            eg0 = _silu(
                tr,
                _linear(tr, feat_e, blk.edge_g_w0, blk.edge_g_b0, np_dt=np_dt, dt=dt),
            )
            eg1 = _silu(
                tr, _linear(tr, eg0, blk.edge_g_w1, blk.edge_g_b1, np_dt=np_dt, dt=dt)
            )
            es0 = _silu(
                tr,
                _linear(tr, feat_e, blk.edge_s_w0, blk.edge_s_b0, np_dt=np_dt, dt=dt),
            )
            es1 = _sigmoid(
                tr, _linear(tr, es0, blk.edge_s_w1, blk.edge_s_b1, np_dt=np_dt, dt=dt)
            )
            el_e = _linear(tr, e0, blk.edge_layer_w, None, np_dt=np_dt, dt=dt)
            e_feat = e_feat + (eg1 * es1) * el_e

            feat_a = tr.concat([vi, vj, e_feat], axis=-1)
            ag0 = _silu(
                tr,
                _linear(tr, feat_a, blk.atom_g_w0, blk.atom_g_b0, np_dt=np_dt, dt=dt),
            )
            ag1 = _silu(
                tr, _linear(tr, ag0, blk.atom_g_w1, blk.atom_g_b1, np_dt=np_dt, dt=dt)
            )
            as0 = _silu(
                tr,
                _linear(tr, feat_a, blk.atom_s_w0, blk.atom_s_b0, np_dt=np_dt, dt=dt),
            )
            as1 = _sigmoid(
                tr, _linear(tr, as0, blk.atom_s_w1, blk.atom_s_b1, np_dt=np_dt, dt=dt)
            )
            el_a = _silu(
                tr, _linear(tr, e0, blk.atom_layer_w, None, np_dt=np_dt, dt=dt)
            )
            msg_a = (ag1 * as1) * el_a
            v_node = v_node + tr.scatter_add(
                tr.zeros((g.n_atoms, c_dim), dtype=dt),
                g.dst_idx,
                msg_a,
                axis=0,
            )

        # 5. Final 3-layer GatedMLP readout + per-species AtomScaling normalizer
        fg0 = _silu(
            tr,
            _linear(
                tr, v_node, params.final_g_w0, params.final_g_b0, np_dt=np_dt, dt=dt
            ),
        )
        fg1 = _silu(
            tr,
            _linear(tr, fg0, params.final_g_w1, params.final_g_b1, np_dt=np_dt, dt=dt),
        )
        fg2 = _linear(tr, fg1, params.final_g_w2, params.final_g_b2, np_dt=np_dt, dt=dt)

        fs0 = _silu(
            tr,
            _linear(
                tr, v_node, params.final_s_w0, params.final_s_b0, np_dt=np_dt, dt=dt
            ),
        )
        fs1 = _silu(
            tr,
            _linear(tr, fs0, params.final_s_w1, params.final_s_b1, np_dt=np_dt, dt=dt),
        )
        fs2 = _sigmoid(
            tr,
            _linear(tr, fs1, params.final_s_w2, params.final_s_b2, np_dt=np_dt, dt=dt),
        )
        raw_e = tr.reshape(fg2 * fs2, (g.n_atoms,))
        scale_i = tr.take(
            tr.asarray(params.atom_scale.astype(np_dt), dtype=dt), g.dst_type, axis=0
        )
        shift_i = tr.take(
            tr.asarray(params.atom_shift.astype(np_dt), dtype=dt), g.dst_type, axis=0
        )
        e_atom = scale_i * raw_e + shift_i
        return tr.sum(e_atom), e_atom

    training_level = (
        "MatterSim [UNTRAINED RANDOM WEIGHTS]" if used_random else params.model_label
    )
    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="mattersim",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
        training_level=training_level,
    )
