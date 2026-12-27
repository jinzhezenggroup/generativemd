"""Pure Array-API PaiNN (Polarizable Atom Interaction Neural Network) frontend.

Implements Schütt, Unke & Gastegger (ICML 2021) PaiNN in 100% O(E) message passing for
GenerativeQC's TensorIR -> CUDA compiler, with exact checkpoint loading for:

  - **SchNetPack** (``schnetpack >= 2.0``) PyTorch Lightning ``.ckpt`` checkpoints
    (``AtomisticTask``), serialized ``NeuralNetworkPotential`` / ``AtomisticModel``
    ``.pt`` / ``.pth`` models, and live ``nn.Module`` instances (including ``BesselRBF``
    and ``GaussianRBF`` / ``GaussianRBFCentered``, ``CosineCutoff`` and
    ``MollifierCutoff``, ``shared_filters`` / ``shared_interactions``, ``silu`` and
    ``shifted_softplus`` activations, arbitrary-depth ``Atomwise`` readout MLPs, and
    ``AddOffsets`` ``atomref`` + ``mean`` postprocessors).
  - **Raw PyTorch ``state_dict``** checkpoints (both SchNetPack key layout and flat
    ``PaiNNParams`` key layout) passed as ``.pt`` / ``.pth`` / ``.ckpt`` files or Python
    ``dict`` mappings.
  - **Validated ``.npz`` archives** saved via :func:`save_mlip_params_npz` and direct
    :class:`PaiNNParams` instances.
  - Explicit ``allow_random_weights=True`` with preset ``"painn"`` for synthetic
    benchmarking (failing closed with ``ValueError`` by default).
"""

from __future__ import annotations

import math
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

from ._param_io import resolve_architecture_mlip_params

# Periodic-table symbols for Z = 1..100 (covers SchNetPack's default nn.Embedding(100, F)).
_PERIODIC_SYMBOLS: tuple[str, ...] = (
    "X",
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
)
_SYMBOL_TO_Z: dict[str, int] = {
    sym: z for z, sym in enumerate(_PERIODIC_SYMBOLS) if z > 0
}


@dataclass(frozen=True)
class PaiNNLayerParams:
    """Single PaiNN Interaction (message) + Mixing (update) block parameters.

    Channel layout convention (row-vector ``x @ W + b``):
      - Message outputs ``3*F`` ordered as ``[x_vv (dmumu), x_vs (dmuR), x_ss (dq)]``.
      - Update outputs ``3*F`` ordered as ``[a_vv (dmu_intra), a_sv (dqmu_intra), a_ss (dq_intra)]``.
      - ``upd_V`` produces the vector branch whose norm feeds the scalar context MLP,
        and ``upd_U`` produces the vector branch gated by ``a_vv`` and dotted with ``V v``.
    """

    # Message block
    msg_s_w0: np.ndarray  # (F, F)
    msg_s_b0: np.ndarray  # (F,)
    msg_s_w1: np.ndarray  # (F, 3 * F)
    msg_s_b1: np.ndarray  # (3 * F,)
    rbf_w: np.ndarray  # (n_rbf, 3 * F)
    rbf_b: np.ndarray  # (3 * F,)
    # Update block
    upd_U: np.ndarray  # (F, F)
    upd_V: np.ndarray  # (F, F)
    upd_a_w0: np.ndarray  # (2 * F, F)
    upd_a_b0: np.ndarray  # (F,)
    upd_a_w1: np.ndarray  # (F, 3 * F)
    upd_a_b1: np.ndarray  # (3 * F,)


@dataclass(frozen=True)
class PaiNNParams:
    """Complete PaiNN parameter bundle (units: eV, Angstrom)."""

    species: tuple[str, ...]
    rcut: float
    n_rbf: int
    features: int
    node_emb: np.ndarray  # (P, F)
    layers: tuple[PaiNNLayerParams, ...]
    out_weights: tuple[
        np.ndarray, ...
    ]  # readout linear weights [(F, h1), ..., (hk, 1)]
    out_biases: tuple[np.ndarray, ...]  # readout linear biases [(h1,), ..., (1,)]
    rbf_type: str = "bessel"  # "bessel" | "gaussian"
    rbf_freqs: np.ndarray = None  # type: ignore[assignment]  # (n_rbf,) freqs (bessel) or offsets (gaussian)
    rbf_widths: np.ndarray = None  # type: ignore[assignment]  # (n_rbf,) widths (gaussian)
    cutoff_type: str = "cosine"  # "cosine" | "mollifier"
    cutoff_eps: float = 1e-7
    activation: str = "silu"  # "silu" | "shifted_softplus"
    norm_eps: float = 1e-8
    atom_offsets: np.ndarray = None  # type: ignore[assignment]  # (P,) per-species offset (atomref + extensive mean)
    global_energy_offset: float = 0.0

    def __post_init__(self) -> None:
        if self.rbf_freqs is None:
            default_freqs = np.arange(1, self.n_rbf + 1, dtype=np.float64) * (
                math.pi / float(self.rcut)
            )
            object.__setattr__(self, "rbf_freqs", default_freqs)
        if self.rbf_widths is None:
            object.__setattr__(
                self, "rbf_widths", np.ones(self.n_rbf, dtype=np.float64)
            )
        if self.atom_offsets is None:
            object.__setattr__(
                self, "atom_offsets", np.zeros(len(self.species), dtype=np.float64)
            )


def make_painn_preset(
    *,
    species: typing.Sequence[str] = ("O", "H"),
    rcut: float = 5.0,
    n_layers: int = 3,
    features: int = 64,
    n_rbf: int = 20,
    seed: int = 2026,
) -> PaiNNParams:
    """Create a synthetic PaiNN architecture preset with deterministic random weights."""
    sp = tuple(species)
    P, F = len(sp), features
    rng = np.random.default_rng(seed)

    def _w(d_in: int, d_out: int) -> np.ndarray:
        return rng.normal(0.0, 0.2 / math.sqrt(d_in), size=(d_in, d_out)).astype(
            np.float64
        )

    layers = tuple(
        PaiNNLayerParams(
            msg_s_w0=_w(F, F),
            msg_s_b0=np.zeros(F, dtype=np.float64),
            msg_s_w1=_w(F, 3 * F),
            msg_s_b1=np.zeros(3 * F, dtype=np.float64),
            rbf_w=_w(n_rbf, 3 * F),
            rbf_b=np.zeros(3 * F, dtype=np.float64),
            upd_U=_w(F, F),
            upd_V=_w(F, F),
            upd_a_w0=_w(2 * F, F),
            upd_a_b0=np.zeros(F, dtype=np.float64),
            upd_a_w1=_w(F, 3 * F),
            upd_a_b1=np.zeros(3 * F, dtype=np.float64),
        )
        for _ in range(n_layers)
    )
    return PaiNNParams(
        species=sp,
        rcut=rcut,
        n_rbf=n_rbf,
        features=F,
        node_emb=rng.normal(0.0, 0.5, size=(P, F)).astype(np.float64),
        layers=layers,
        out_weights=(_w(F, F // 2), _w(F // 2, 1)),
        out_biases=(np.zeros(F // 2, dtype=np.float64), np.zeros(1, dtype=np.float64)),
        rbf_type="bessel",
        rbf_freqs=np.arange(1, n_rbf + 1, dtype=np.float64) * (math.pi / rcut),
        rbf_widths=np.ones(n_rbf, dtype=np.float64),
        cutoff_type="cosine",
        cutoff_eps=1e-7,
        activation="silu",
        norm_eps=1e-8,
        atom_offsets=np.zeros(P, dtype=np.float64),
        global_energy_offset=0.0,
    )


def _to_np(x: typing.Any) -> np.ndarray:
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy().astype(np.float64)
    return np.asarray(x, dtype=np.float64)


def _permute_3f_blocks(
    arr: np.ndarray, F: int, order: tuple[int, int, int], *, axis: int
) -> np.ndarray:
    """Reorder three contiguous ``F``-wide blocks along ``axis``."""
    slices = [
        np.take(arr, np.arange(idx * F, (idx + 1) * F), axis=axis) for idx in order
    ]
    return np.concatenate(slices, axis=axis)


def _detect_activation_name(act: typing.Any) -> str:
    if act is None:
        return "silu"
    if isinstance(act, str):
        low = act.strip().lower()
        if "softplus" in low or low == "ssp":
            return "shifted_softplus"
        return "silu"
    name = (getattr(act, "__name__", None) or type(act).__name__).strip().lower()
    if "softplus" in name or "ssp" in name:
        return "shifted_softplus"
    if "silu" in name or "swish" in name:
        return "silu"
    raise ValueError(
        f"Unsupported PaiNN activation '{name}'. Supported activations: 'silu', 'shifted_softplus'."
    )


def _select_species_and_z(
    emb_rows: int,
    species: typing.Sequence[str] | None,
) -> tuple[tuple[str, ...], list[int]]:
    """Map requested species symbols to atomic numbers ``Z`` valid for ``nn.Embedding(emb_rows, F)``."""
    if species is None:
        max_z = min(emb_rows - 1, len(_PERIODIC_SYMBOLS) - 1)
        sp = tuple(_PERIODIC_SYMBOLS[1 : max_z + 1])
        return sp, list(range(1, max_z + 1))

    sp = tuple(str(s) for s in species)
    zs: list[int] = []
    for sym in sp:
        if sym not in _SYMBOL_TO_Z:
            raise ValueError(f"Unknown chemical element symbol '{sym}' for PaiNN.")
        z = _SYMBOL_TO_Z[sym]
        if z >= emb_rows:
            raise ValueError(
                f"Element '{sym}' (Z={z}) exceeds PaiNN embedding table size {emb_rows}."
            )
        zs.append(z)
    return sp, zs


def _extract_schnetpack_state_dict(
    sd: typing.Mapping[str, typing.Any],
    *,
    species: typing.Sequence[str] | None = None,
    rcut: float | None = None,
    activation: str = "silu",
    norm_eps: float = 1e-8,
    add_mean: bool | None = None,
    add_atomrefs: bool | None = None,
    is_extensive: bool = True,
    output_module_index: int | None = None,
    energy_unit_scale: float = 1.0,
) -> PaiNNParams:
    """Extract exact :class:`PaiNNParams` from a SchNetPack ``state_dict``.

    Handles PyTorch Lightning ``model.*`` prefixes, ``BesselRBF`` and ``GaussianRBF``,
    ``CosineCutoff`` and ``MollifierCutoff``, shared or per-layer filters/interactions,
    arbitrary-depth ``Atomwise`` readout MLPs, and ``AddOffsets`` buffers.
    """
    # Normalize optional `model.` prefix (from PyTorch Lightning AtomisticTask checkpoints).
    norm_sd: dict[str, typing.Any] = {}
    for k, v in sd.items():
        nk = k.removeprefix("model.")
        norm_sd[nk] = v

    if "representation.embedding.weight" not in norm_sd:
        raise ValueError(
            "State dict is missing 'representation.embedding.weight' required for SchNetPack PaiNN."
        )

    emb_full = _to_np(norm_sd["representation.embedding.weight"])  # (Z_max, F)
    emb_rows, F = emb_full.shape
    sp, z_list = _select_species_and_z(emb_rows, species)
    node_emb = emb_full[z_list, :].copy()  # (P, F)

    # Cutoff radius & cutoff function type
    if "representation.cutoff_fn.cutoff" in norm_sd:
        resolved_rcut = float(
            _to_np(norm_sd["representation.cutoff_fn.cutoff"]).reshape(-1)[0]
        )
    elif rcut is not None:
        resolved_rcut = float(rcut)
    else:
        raise ValueError(
            "Cannot determine cutoff radius from SchNetPack state_dict; pass rcut=... explicitly."
        )

    if "representation.cutoff_fn.eps" in norm_sd:
        cutoff_type = "mollifier"
        cutoff_eps = float(
            _to_np(norm_sd["representation.cutoff_fn.eps"]).reshape(-1)[0]
        )
    else:
        cutoff_type = "cosine"
        cutoff_eps = 1e-7

    # Radial basis auto-detection: BesselRBF vs GaussianRBF / GaussianRBFCentered
    if "representation.radial_basis.freqs" in norm_sd:
        rbf_type = "bessel"
        rbf_freqs = _to_np(norm_sd["representation.radial_basis.freqs"]).reshape(-1)
        n_rbf = int(rbf_freqs.shape[0])
        rbf_widths = np.ones(n_rbf, dtype=np.float64)
    elif (
        "representation.radial_basis.offsets" in norm_sd
        and "representation.radial_basis.widths" in norm_sd
    ):
        rbf_type = "gaussian"
        rbf_freqs = _to_np(norm_sd["representation.radial_basis.offsets"]).reshape(-1)
        rbf_widths = _to_np(norm_sd["representation.radial_basis.widths"]).reshape(-1)
        n_rbf = int(rbf_freqs.shape[0])
    else:
        raise ValueError(
            "Unsupported SchNetPack radial basis in state_dict. Expected either "
            "'representation.radial_basis.freqs' (BesselRBF) or "
            "'representation.radial_basis.offsets'+'widths' (GaussianRBF)."
        )

    # Discover interaction & mixing blocks
    inter_indices = sorted(
        {
            int(k.split(".")[2])
            for k in norm_sd
            if k.startswith("representation.interactions.")
            and k.endswith(".interatomic_context_net.0.weight")
        }
    )
    if not inter_indices:
        raise ValueError(
            "No PaiNN interaction blocks found in state_dict "
            "(expected 'representation.interactions.<i>.interatomic_context_net.0.weight')."
        )
    n_interactions = len(inter_indices)

    # Filter net: shared_filters (3*F, n_rbf) vs unshared (n_interactions * 3*F, n_rbf)
    filt_w_full = _to_np(norm_sd["representation.filter_net.weight"])  # (out, n_rbf)
    filt_b_full = (
        _to_np(norm_sd["representation.filter_net.bias"]).reshape(-1)
        if "representation.filter_net.bias" in norm_sd
        else np.zeros(filt_w_full.shape[0], dtype=np.float64)
    )
    if filt_w_full.shape == (3 * F, n_rbf):
        shared_filters = True
    elif filt_w_full.shape == (n_interactions * 3 * F, n_rbf):
        shared_filters = False
    else:
        raise ValueError(
            f"Unexpected filter_net.weight shape {filt_w_full.shape} for F={F}, "
            f"n_rbf={n_rbf}, n_interactions={n_interactions}."
        )

    layers: list[PaiNNLayerParams] = []
    for pos, idx in enumerate(inter_indices):
        ip = f"representation.interactions.{idx}"
        mp = f"representation.mixing.{idx}"

        msg_w0 = _to_np(norm_sd[f"{ip}.interatomic_context_net.0.weight"]).T  # (F, F)
        msg_b0 = _to_np(norm_sd[f"{ip}.interatomic_context_net.0.bias"]).reshape(-1)

        # SchNetPack PaiNNInteraction splits [dq, dmuR, dmumu]; our IR uses [x_vv(dmumu), x_vs(dmuR), x_ss(dq)].
        msg_w1_spk = _to_np(
            norm_sd[f"{ip}.interatomic_context_net.1.weight"]
        ).T  # (F, 3*F)
        msg_b1_spk = _to_np(norm_sd[f"{ip}.interatomic_context_net.1.bias"]).reshape(-1)
        msg_w1 = _permute_3f_blocks(msg_w1_spk, F, (2, 1, 0), axis=1)
        msg_b1 = _permute_3f_blocks(msg_b1_spk, F, (2, 1, 0), axis=0)

        if shared_filters:
            fw_spk = filt_w_full.T  # (n_rbf, 3*F)
            fb_spk = filt_b_full
        else:
            s0, s1 = pos * 3 * F, (pos + 1) * 3 * F
            fw_spk = filt_w_full[s0:s1, :].T
            fb_spk = filt_b_full[s0:s1]
        rbf_w = _permute_3f_blocks(fw_spk, F, (2, 1, 0), axis=1)
        rbf_b = _permute_3f_blocks(fb_spk, F, (2, 1, 0), axis=0)

        # SchNetPack PaiNNMixing:
        #   mu_channel_mix.weight (2*F, F) splits into [mu_V (normed), mu_W (gated)]
        #   intraatomic_context_net.1 splits into [dq_intra(a_ss), dmu_intra(a_vv), dqmu_intra(a_sv)]
        mix_w = _to_np(norm_sd[f"{mp}.mu_channel_mix.weight"])  # (2*F, F)
        upd_V = mix_w[0:F, :].T.copy()  # (F, F)
        upd_U = mix_w[F : 2 * F, :].T.copy()  # (F, F)

        upd_a_w0 = _to_np(
            norm_sd[f"{mp}.intraatomic_context_net.0.weight"]
        ).T  # (2*F, F)
        upd_a_b0 = _to_np(norm_sd[f"{mp}.intraatomic_context_net.0.bias"]).reshape(-1)
        upd_a_w1_spk = _to_np(
            norm_sd[f"{mp}.intraatomic_context_net.1.weight"]
        ).T  # (F, 3*F)
        upd_a_b1_spk = _to_np(norm_sd[f"{mp}.intraatomic_context_net.1.bias"]).reshape(
            -1
        )
        upd_a_w1 = _permute_3f_blocks(upd_a_w1_spk, F, (1, 2, 0), axis=1)
        upd_a_b1 = _permute_3f_blocks(upd_a_b1_spk, F, (1, 2, 0), axis=0)

        layers.append(
            PaiNNLayerParams(
                msg_s_w0=msg_w0,
                msg_s_b0=msg_b0,
                msg_s_w1=msg_w1,
                msg_s_b1=msg_b1,
                rbf_w=rbf_w,
                rbf_b=rbf_b,
                upd_U=upd_U,
                upd_V=upd_V,
                upd_a_w0=upd_a_w0,
                upd_a_b0=upd_a_b0,
                upd_a_w1=upd_a_w1,
                upd_a_b1=upd_a_b1,
            )
        )

    # Discover scalar Atomwise readout MLP (`output_modules.<m>.outnet.<l>.weight`)
    out_candidates: dict[int, list[int]] = {}
    for k in norm_sd:
        if (
            k.startswith("output_modules.")
            and ".outnet." in k
            and k.endswith(".weight")
        ):
            parts = k.split(".")
            m_idx = int(parts[1])
            l_idx = int(parts[3])
            out_candidates.setdefault(m_idx, []).append(l_idx)

    if not out_candidates:
        raise ValueError(
            "No Atomwise readout layers found in SchNetPack state_dict "
            "(expected 'output_modules.<m>.outnet.<l>.weight')."
        )

    if output_module_index is not None:
        if output_module_index not in out_candidates:
            raise ValueError(
                f"output_module_index={output_module_index} not found in state_dict "
                f"(available: {sorted(out_candidates)})."
            )
        chosen_out = output_module_index
    else:
        # Pick the first Atomwise module whose final linear layer outputs 1 scalar per atom.
        chosen_out = None
        for m_idx in sorted(out_candidates):
            last_l = max(out_candidates[m_idx])
            w_last = _to_np(norm_sd[f"output_modules.{m_idx}.outnet.{last_l}.weight"])
            if w_last.shape[0] == 1:
                chosen_out = m_idx
                break
        if chosen_out is None:
            chosen_out = min(out_candidates)

    layer_ids = sorted(out_candidates[chosen_out])
    out_ws: list[np.ndarray] = []
    out_bs: list[np.ndarray] = []
    scale = float(energy_unit_scale)
    for pos, l_idx in enumerate(layer_ids):
        wk = f"output_modules.{chosen_out}.outnet.{l_idx}.weight"
        bk = f"output_modules.{chosen_out}.outnet.{l_idx}.bias"
        w = _to_np(norm_sd[wk]).T
        b = (
            _to_np(norm_sd[bk]).reshape(-1)
            if bk in norm_sd
            else np.zeros(w.shape[1], dtype=np.float64)
        )
        if pos == len(layer_ids) - 1:
            w = w * scale
            b = b * scale
        out_ws.append(w)
        out_bs.append(b)

    # Extract AddOffsets postprocessor buffers (`postprocessors.<p>.atomref` and `.mean`)
    atom_offsets = np.zeros(len(sp), dtype=np.float64)
    global_offset = 0.0
    pp_indices = sorted(
        {
            int(k.split(".")[1])
            for k in norm_sd
            if k.startswith("postprocessors.") and k.endswith((".atomref", ".mean"))
        }
    )
    for pp_idx in pp_indices:
        k_aref = f"postprocessors.{pp_idx}.atomref"
        k_mean = f"postprocessors.{pp_idx}.mean"
        if k_aref in norm_sd and (add_atomrefs is None or add_atomrefs):
            aref_full = _to_np(norm_sd[k_aref]).reshape(-1)
            atom_offsets = atom_offsets + aref_full[z_list] * scale
        if k_mean in norm_sd and (add_mean is None or add_mean):
            mean_val = float(_to_np(norm_sd[k_mean]).reshape(-1)[0]) * scale
            if is_extensive:
                atom_offsets = atom_offsets + mean_val
            else:
                global_offset += mean_val

    return PaiNNParams(
        species=sp,
        rcut=resolved_rcut,
        n_rbf=n_rbf,
        features=F,
        node_emb=node_emb,
        layers=tuple(layers),
        out_weights=tuple(out_ws),
        out_biases=tuple(out_bs),
        rbf_type=rbf_type,
        rbf_freqs=rbf_freqs,
        rbf_widths=rbf_widths,
        cutoff_type=cutoff_type,
        cutoff_eps=cutoff_eps,
        activation=activation,
        norm_eps=float(norm_eps),
        atom_offsets=atom_offsets,
        global_energy_offset=global_offset,
    )


def _extract_raw_painn_state_dict(
    raw: typing.Mapping[str, typing.Any],
    *,
    species: typing.Sequence[str] | None = None,
    rcut: float | None = None,
    activation: str = "silu",
    norm_eps: float = 1e-8,
    energy_unit_scale: float = 1.0,
) -> PaiNNParams:
    """Extract :class:`PaiNNParams` from a flat custom PyTorch PaiNN ``state_dict``."""
    sd = (
        dict(raw["state_dict"])
        if "state_dict" in raw and isinstance(raw["state_dict"], typing.Mapping)
        else dict(raw)
    )
    # Delegate immediately if this is a SchNetPack state_dict (with or without `model.` prefix)
    if (
        "representation.embedding.weight" in sd
        or "model.representation.embedding.weight" in sd
    ):
        return _extract_schnetpack_state_dict(
            sd,
            species=species,
            rcut=rcut if rcut is not None else raw.get("rcut"),
            activation=str(raw.get("activation", activation)),
            norm_eps=float(raw.get("norm_eps", norm_eps)),
            add_mean=raw.get("add_mean"),
            add_atomrefs=raw.get("add_atomrefs"),
            is_extensive=bool(raw.get("is_extensive", True)),
            energy_unit_scale=energy_unit_scale,
        )

    # Flat GenerativeMD / custom PyTorch PaiNN state_dict layout:
    #   node_emb, layers.{i}.{msg_s_w0, ...}, out_w0/out_b0/out_w1/out_b1 or out_weights.{k}
    if "node_emb" not in sd:
        raise ValueError(
            "Unrecognized PaiNN state_dict format: expected either SchNetPack keys "
            "('representation.embedding.weight', ...) or flat PaiNN keys ('node_emb', 'layers.0.msg_s_w0', ...)."
        )

    node_emb = _to_np(sd["node_emb"])
    P, F = node_emb.shape
    if species is not None:
        sp = tuple(str(s) for s in species)
    elif "species" in raw:
        sp = tuple(str(s) for s in raw["species"])
    else:
        raise ValueError(
            "Flat PaiNN state_dict requires 'species' in metadata or species=(...) argument."
        )
    if len(sp) != P:
        raise ValueError(f"Species length {len(sp)} does not match node_emb rows {P}.")

    resolved_rcut = (
        float(rcut)
        if rcut is not None
        else float(_to_np(raw["rcut"]).reshape(-1)[0])
        if "rcut" in raw
        else float(_to_np(sd["rcut"]).reshape(-1)[0])
        if "rcut" in sd
        else None
    )
    if resolved_rcut is None:
        raise ValueError(
            "Flat PaiNN state_dict requires 'rcut' in metadata/state_dict or rcut=... argument."
        )

    layer_ids = sorted(
        {
            int(k.split(".")[1])
            for k in sd
            if k.startswith("layers.") and k.endswith(".msg_s_w0")
        }
    )
    if not layer_ids:
        raise ValueError(
            "Flat PaiNN state_dict is missing 'layers.<i>.msg_s_w0' tensors."
        )

    layers: list[PaiNNLayerParams] = []
    for idx in layer_ids:
        lp = f"layers.{idx}"
        layers.append(
            PaiNNLayerParams(
                msg_s_w0=_to_np(sd[f"{lp}.msg_s_w0"]),
                msg_s_b0=_to_np(sd[f"{lp}.msg_s_b0"]).reshape(-1),
                msg_s_w1=_to_np(sd[f"{lp}.msg_s_w1"]),
                msg_s_b1=_to_np(sd[f"{lp}.msg_s_b1"]).reshape(-1),
                rbf_w=_to_np(sd[f"{lp}.rbf_w"]),
                rbf_b=_to_np(sd[f"{lp}.rbf_b"]).reshape(-1),
                upd_U=_to_np(sd[f"{lp}.upd_U"]),
                upd_V=_to_np(sd[f"{lp}.upd_V"]),
                upd_a_w0=_to_np(sd[f"{lp}.upd_a_w0"]),
                upd_a_b0=_to_np(sd[f"{lp}.upd_a_b0"]).reshape(-1),
                upd_a_w1=_to_np(sd[f"{lp}.upd_a_w1"]),
                upd_a_b1=_to_np(sd[f"{lp}.upd_a_b1"]).reshape(-1),
            )
        )
    n_rbf = int(layers[0].rbf_w.shape[0])

    # Readout layers
    out_ws: list[np.ndarray] = []
    out_bs: list[np.ndarray] = []
    if "out_w0" in sd:
        k = 0
        while f"out_w{k}" in sd:
            out_ws.append(_to_np(sd[f"out_w{k}"]))
            out_bs.append(_to_np(sd[f"out_b{k}"]).reshape(-1))
            k += 1
    else:
        out_ids = sorted(
            {int(k.split(".")[1]) for k in sd if k.startswith("out_weights.")}
        )
        for idx in out_ids:
            out_ws.append(_to_np(sd[f"out_weights.{idx}"]))
            out_bs.append(_to_np(sd[f"out_biases.{idx}"]).reshape(-1))
    if not out_ws:
        raise ValueError(
            "Flat PaiNN state_dict is missing readout weights ('out_w0' or 'out_weights.0')."
        )

    scale = float(energy_unit_scale)
    out_ws[-1] = out_ws[-1] * scale
    out_bs[-1] = out_bs[-1] * scale

    rbf_type = str(raw.get("rbf_type", "bessel"))
    rbf_freqs = (
        _to_np(sd["rbf_freqs"]).reshape(-1)
        if "rbf_freqs" in sd
        else np.arange(1, n_rbf + 1, dtype=np.float64) * (math.pi / resolved_rcut)
    )
    rbf_widths = (
        _to_np(sd["rbf_widths"]).reshape(-1)
        if "rbf_widths" in sd
        else np.ones(n_rbf, dtype=np.float64)
    )
    atom_offsets = (
        _to_np(sd["atom_offsets"]).reshape(-1) * scale
        if "atom_offsets" in sd
        else np.zeros(P, dtype=np.float64)
    )
    global_offset = float(raw.get("global_energy_offset", 0.0)) * scale

    return PaiNNParams(
        species=sp,
        rcut=resolved_rcut,
        n_rbf=n_rbf,
        features=F,
        node_emb=node_emb,
        layers=tuple(layers),
        out_weights=tuple(out_ws),
        out_biases=tuple(out_bs),
        rbf_type=rbf_type,
        rbf_freqs=rbf_freqs,
        rbf_widths=rbf_widths,
        cutoff_type=str(raw.get("cutoff_type", "cosine")),
        cutoff_eps=float(raw.get("cutoff_eps", 1e-7)),
        activation=str(raw.get("activation", activation)),
        norm_eps=float(raw.get("norm_eps", norm_eps)),
        atom_offsets=atom_offsets,
        global_energy_offset=global_offset,
    )


def _extract_from_schnetpack_module(
    module: typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    output_key: str | None = None,
    energy_unit_scale: float = 1.0,
) -> PaiNNParams:
    """Extract exact :class:`PaiNNParams` from a live SchNetPack ``NeuralNetworkPotential`` or ``AtomisticTask``."""
    # Unwrap PyTorch Lightning AtomisticTask -> NeuralNetworkPotential
    nnp = getattr(module, "model", module)
    rep = getattr(nnp, "representation", None)
    if rep is None:
        raise ValueError(
            f"Unsupported PaiNN module {type(module).__name__}: missing '.representation'."
        )

    # Detect activation from the first PaiNNInteraction Dense layer
    act_name = "silu"
    if getattr(rep, "interactions", None):
        first_dense = rep.interactions[0].interatomic_context_net[0]
        act_name = _detect_activation_name(getattr(first_dense, "activation", None))

    # Detect epsilon from PaiNNMixing
    norm_eps = 1e-8
    if getattr(rep, "mixing", None):
        norm_eps = float(getattr(rep.mixing[0], "epsilon", 1e-8))

    # Match target Atomwise output module
    out_mod_idx = None
    out_modules = getattr(nnp, "output_modules", None)
    if out_modules is not None:
        for idx, om in enumerate(out_modules):
            if output_key is not None and getattr(om, "output_key", None) == output_key:
                out_mod_idx = idx
                break
            if (
                output_key is None
                and hasattr(om, "outnet")
                and getattr(om, "n_out", 1) == 1
            ):
                out_mod_idx = idx
                break

    # Inspect AddOffsets postprocessor flags directly so we never add disabled buffers
    add_mean: bool | None = None
    add_atomrefs: bool | None = None
    is_extensive = True
    do_pp = bool(getattr(nnp, "do_postprocessing", True))
    postprocessors = getattr(nnp, "postprocessors", ()) if do_pp else ()
    if not do_pp:
        add_mean = False
        add_atomrefs = False
    else:
        for pp in postprocessors:
            if hasattr(pp, "add_mean") and hasattr(pp, "add_atomrefs"):
                add_mean = bool(pp.add_mean)
                add_atomrefs = bool(pp.add_atomrefs)
                is_extensive = bool(getattr(pp, "is_extensive", True))
                break

    return _extract_schnetpack_state_dict(
        nnp.state_dict(),
        species=species,
        rcut=float(getattr(rep, "cutoff", 0.0)) or None,
        activation=act_name,
        norm_eps=norm_eps,
        add_mean=add_mean,
        add_atomrefs=add_atomrefs,
        is_extensive=is_extensive,
        output_module_index=out_mod_idx,
        energy_unit_scale=energy_unit_scale,
    )


def load_painn_checkpoint(
    path: str | Path,
    *,
    species: typing.Sequence[str] | None = None,
    rcut: float | None = None,
    output_key: str | None = None,
    activation: str = "silu",
    norm_eps: float = 1e-8,
    energy_unit_scale: float = 1.0,
) -> PaiNNParams:
    """Load a SchNetPack ``.ckpt`` / ``.pt`` / ``.pth`` or raw PyTorch PaiNN checkpoint."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"PaiNN checkpoint file not found: '{ckpt_path}'.")
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            f"Loading PyTorch/SchNetPack PaiNN checkpoint '{ckpt_path}' requires PyTorch (`pip install torch`)."
        ) from exc

    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(obj, torch.nn.Module):
        return _extract_from_schnetpack_module(
            obj,
            species=species,
            output_key=output_key,
            energy_unit_scale=energy_unit_scale,
        )
    if isinstance(obj, typing.Mapping):
        # PyTorch Lightning `.ckpt` may bundle hyper_parameters containing a live `model` or flags
        hparams = obj.get("hyper_parameters", {})
        if (
            isinstance(hparams, typing.Mapping)
            and isinstance(hparams.get("model"), torch.nn.Module)
            and "state_dict" in obj
        ):
            # Extract architecture flags (activation, epsilon, AddOffsets) from model metadata,
            # while always taking the checkpoint's trained `state_dict` tensors!
            hp_model = hparams["model"]
            hp_params = _extract_from_schnetpack_module(
                hp_model,
                species=species,
                output_key=output_key,
                energy_unit_scale=energy_unit_scale,
            )
            add_mean = None
            add_atomrefs = None
            is_extensive = True
            do_pp = bool(getattr(hp_model, "do_postprocessing", True))
            if not do_pp:
                add_mean = False
                add_atomrefs = False
            else:
                for pp in getattr(hp_model, "postprocessors", ()):
                    if hasattr(pp, "add_mean") and hasattr(pp, "add_atomrefs"):
                        add_mean = bool(pp.add_mean)
                        add_atomrefs = bool(pp.add_atomrefs)
                        is_extensive = bool(getattr(pp, "is_extensive", True))
                        break
            return _extract_schnetpack_state_dict(
                obj["state_dict"],
                species=species,
                rcut=rcut if rcut is not None else hp_params.rcut,
                activation=hp_params.activation,
                norm_eps=hp_params.norm_eps,
                add_mean=add_mean,
                add_atomrefs=add_atomrefs,
                is_extensive=is_extensive,
                energy_unit_scale=energy_unit_scale,
            )
        return _extract_raw_painn_state_dict(
            obj,
            species=species,
            rcut=rcut,
            activation=activation,
            norm_eps=norm_eps,
            energy_unit_scale=energy_unit_scale,
        )
    raise ValueError(
        f"Unsupported PaiNN checkpoint object {type(obj).__name__} in '{ckpt_path}'."
    )


def _silu(tr: typing.Any, x: typing.Any) -> typing.Any:
    """Overflow-free smooth SiLU via algebraic tanh identity."""
    return x * (0.5 * (1.0 + tr.tanh(0.5 * x)))


def _shifted_softplus(tr: typing.Any, x: typing.Any) -> typing.Any:
    """Overflow-free SchNetPack ``shifted_softplus(x) = log(1 + exp(x)) - log(2)``."""
    return tr.maximum(x, 0.0) + tr.log1p(tr.exp(-tr.abs(x))) - math.log(2.0)


def load_and_trace_painn(
    source: str | Path | PaiNNParams | typing.Mapping[str, typing.Any] | typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    rcut: float | None = None,
    output_key: str | None = None,
    activation: str = "silu",
    norm_eps: float = 1e-8,
    energy_unit_scale: float = 1.0,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    allow_random_weights: bool = False,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a PaiNN equivariant potential into dynamic ``(N, E)`` TensorIR.

    Supports SchNetPack ``.ckpt`` / ``.pt`` / ``.pth`` checkpoints, live SchNetPack
    ``NeuralNetworkPotential`` / ``AtomisticTask`` modules, raw PyTorch ``state_dict``
    checkpoints/dicts, validated ``.npz`` archives, and :class:`PaiNNParams` instances.
    """
    training_level: str
    if isinstance(source, typing.Mapping):
        params = _extract_raw_painn_state_dict(
            source,
            species=species,
            rcut=rcut,
            activation=activation,
            norm_eps=norm_eps,
            energy_unit_scale=energy_unit_scale,
        )
        training_level = "PaiNN (PyTorch state_dict)"
    elif hasattr(source, "representation") or (
        hasattr(source, "model") and hasattr(source.model, "representation")
    ):
        params = _extract_from_schnetpack_module(
            source,
            species=species,
            output_key=output_key,
            energy_unit_scale=energy_unit_scale,
        )
        training_level = "PaiNN (SchNetPack module)"
    elif (
        isinstance(source, (str, Path))
        and Path(str(source).strip()).is_file()
        and Path(str(source).strip()).suffix.lower() in (".ckpt", ".pt", ".pth")
    ):
        ckpt_path = Path(str(source).strip())
        params = load_painn_checkpoint(
            ckpt_path,
            species=species,
            rcut=rcut,
            output_key=output_key,
            activation=activation,
            norm_eps=norm_eps,
            energy_unit_scale=energy_unit_scale,
        )
        training_level = f"PaiNN ({ckpt_path.name})"
    else:
        params, used_random = resolve_architecture_mlip_params(
            source,
            frontend="painn",
            params_cls=PaiNNParams,
            block_cls=PaiNNLayerParams,
            valid_presets=("painn",),
            preset_factory=lambda _name: make_painn_preset(
                species=species or ("O", "H")
            ),
            allow_random_weights=allow_random_weights,
        )
        training_level = (
            "PaiNN [UNTRAINED RANDOM WEIGHTS]" if used_random else "PaiNN (user params)"
        )

    sp = params.species
    F = params.features
    resolved_rcut = float(params.rcut)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    inv_rc = math.pi / resolved_rcut
    rbf_freqs_np = params.rbf_freqs.astype(np_dt)
    rbf_widths_np = params.rbf_widths.astype(np_dt)
    atom_offsets_np = params.atom_offsets.astype(np_dt)
    act_fn = _shifted_softplus if params.activation == "shifted_softplus" else _silu

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        assert g.src_idx is not None, "PaiNN requires include_src_idx=True"
        dt = edge_dtype

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-12))
        inv_r = 1.0 / r
        u = g.edge_vec * inv_r[:, None]  # (E, 3)

        if params.cutoff_type == "mollifier":
            mask = (r + float(params.cutoff_eps)) < resolved_rcut
            rm = tr.where(mask, r, 0.0) * (1.0 / resolved_rcut)
            denom = tr.maximum(1.0 - rm * rm, 1e-12)
            fcut = tr.where(mask, tr.exp(1.0 - 1.0 / denom), 0.0)
        else:
            fcut = tr.where(r < resolved_rcut, 0.5 * (tr.cos(r * inv_rc) + 1.0), 0.0)

        if params.rbf_type == "gaussian":
            offs = tr.asarray(rbf_freqs_np, dtype=dt)
            inv_w = tr.asarray((1.0 / rbf_widths_np).astype(np_dt), dtype=dt)
            diff = (r[:, None] - offs[None, :]) * inv_w[None, :]
            rbf = tr.exp(-0.5 * (diff * diff))
        else:
            bk = tr.asarray(rbf_freqs_np, dtype=dt)
            rbf = tr.sin(r[:, None] * bk[None, :]) * inv_r[:, None]  # (E, n_rbf)

        s = tr.take(
            tr.asarray(params.node_emb.astype(np_dt), dtype=dt), g.dst_type, axis=0
        )
        v = (s[:, :, None] * 0.0) * tr.zeros((1, 1, 3), dtype=dt)

        for layer in params.layers:
            # --- Message (PaiNNInteraction) block ---
            phi_s = act_fn(
                tr,
                tr.matmul(s, tr.asarray(layer.msg_s_w0.astype(np_dt), dtype=dt))
                + tr.asarray(layer.msg_s_b0.astype(np_dt), dtype=dt)[None, :],
            )
            phi_s = (
                tr.matmul(phi_s, tr.asarray(layer.msg_s_w1.astype(np_dt), dtype=dt))
                + tr.asarray(layer.msg_s_b1.astype(np_dt), dtype=dt)[None, :]
            )
            phi_j = tr.take(phi_s, g.src_idx, axis=0)
            W_e = (
                tr.matmul(rbf, tr.asarray(layer.rbf_w.astype(np_dt), dtype=dt))
                + tr.asarray(layer.rbf_b.astype(np_dt), dtype=dt)[None, :]
            ) * fcut[:, None]
            x_e = phi_j * W_e  # (E, 3*F)
            x_vv = x_e[:, 0:F]
            x_vs = x_e[:, F : 2 * F]
            x_ss = x_e[:, 2 * F : 3 * F]

            v_j = tr.take(v, g.src_idx, axis=0)
            dv_e = x_vv[:, :, None] * v_j + x_vs[:, :, None] * u[:, None, :]

            s = s + tr.scatter_add(
                tr.zeros((g.n_atoms, F), dtype=dt), g.dst_idx, x_ss, axis=0
            )
            v = v + tr.scatter_add(
                tr.zeros((g.n_atoms, F, 3), dtype=dt), g.dst_idx, dv_e, axis=0
            )

            # --- Update (PaiNNMixing) block ---
            v_t = tr.reshape(tr.permute_dims(v, (0, 2, 1)), (g.n_atoms * 3, F))
            Uv = tr.permute_dims(
                tr.reshape(
                    tr.matmul(v_t, tr.asarray(layer.upd_U.astype(np_dt), dtype=dt)),
                    (g.n_atoms, 3, F),
                ),
                (0, 2, 1),
            )
            Vv = tr.permute_dims(
                tr.reshape(
                    tr.matmul(v_t, tr.asarray(layer.upd_V.astype(np_dt), dtype=dt)),
                    (g.n_atoms, 3, F),
                ),
                (0, 2, 1),
            )
            Vv_norm = tr.sqrt(tr.sum(Vv * Vv, axis=-1) + float(params.norm_eps))
            Uv_dot_Vv = tr.sum(Uv * Vv, axis=-1)

            a_in = tr.concat([s, Vv_norm], axis=-1)
            a_h = act_fn(
                tr,
                tr.matmul(a_in, tr.asarray(layer.upd_a_w0.astype(np_dt), dtype=dt))
                + tr.asarray(layer.upd_a_b0.astype(np_dt), dtype=dt)[None, :],
            )
            a_out = (
                tr.matmul(a_h, tr.asarray(layer.upd_a_w1.astype(np_dt), dtype=dt))
                + tr.asarray(layer.upd_a_b1.astype(np_dt), dtype=dt)[None, :]
            )
            a_vv = a_out[:, 0:F]
            a_sv = a_out[:, F : 2 * F]
            a_ss = a_out[:, 2 * F : 3 * F]

            v = v + a_vv[:, :, None] * Uv
            s = s + a_ss + a_sv * Uv_dot_Vv

        # --- Arbitrary-depth Atomwise readout MLP + AddOffsets ---
        hr = s
        n_out_layers = len(params.out_weights)
        for l_idx, (ow, ob) in enumerate(zip(params.out_weights, params.out_biases)):
            hr = (
                tr.matmul(hr, tr.asarray(ow.astype(np_dt), dtype=dt))
                + tr.asarray(ob.astype(np_dt), dtype=dt)[None, :]
            )
            if l_idx < n_out_layers - 1:
                hr = act_fn(tr, hr)
        atom_e = tr.reshape(hr, (g.n_atoms,)) + tr.take(
            tr.asarray(atom_offsets_np, dtype=dt), g.dst_type, axis=0
        )
        total_e = tr.sum(atom_e)
        if params.global_energy_offset != 0.0:
            total_e = total_e + float(params.global_energy_offset)
        return total_e, atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=resolved_rcut,
        species=sp,
        architecture="mlip-painn",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
        training_level=training_level,
    )
