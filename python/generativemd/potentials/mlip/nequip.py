"""Pure Array-API NequIP (E(3)-equivariant message passing) frontend.

Supports TWO modes:
1. **Real NequIP checkpoints** (Batzner et al., Nature Communications 2022):
   - Deployed TorchScript ``.pth`` / ``.nequip.pth`` files (from ``nequip-deploy``),
   - Training checkpoints ``.pth`` / ``.ckpt`` (pickled model, ``{config, state_dict}``,
     or raw ``state_dict`` paired with ``config`` / sibling ``config.yaml``),
   - Live ``nequip`` PyTorch models (``GraphModel`` / ``SequentialGraphNetwork``),
   - Pre-extracted pure-NumPy ``.npz`` checkpoint archives (zero PyTorch / ``e3nn`` /
     ``nequip`` dependency at trace or compile time!).
   Implements exact ``BesselBasis`` + ``PolynomialCutoff``, ``e3nn`` real spherical
   harmonics (``lmax <= 4`` with full ``(l, p)`` parity support), ``InteractionBlock``
   ``uvu`` tensor products, species-conditioned ``FullyConnectedTensorProduct``
   self-connections, ``ConvNetLayer`` ``Gate`` / ``NormActivation`` + optional ResNet
   skip, readout linears, ``PerSpeciesScaleShift``, and ``RescaleOutput``.
2. **Lightweight ``NequIPParams`` / ``"nequip-l1"`` architecture template**:
   - Retains strict no-silent-random-weights safety guard (``allow_random_weights=True``
     required for synthetic presets) and bit-exact ``.npz`` parameter persistence.
"""

from __future__ import annotations

import json
import math
import typing
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from generative_compiler.mlip.array_api_trace import TracedMlipProgram
from generative_compiler.mlip.spec import (
    EdgeGraphInputs,
    MlipModelSpec,
    trace_edge_mlip,
)

from ._nequip_common import (
    apply_activation,
    apply_activation_np,
    apply_energy_scaling,
    e3nn_spherical_harmonics,
    extract_energy_scaling,
    identify_e3nn_activation,
    load_nequip_ecosystem_model,
    poly_cutoff,
    resolve_type_names_and_selection,
    unwrap_nequip_model,
)
from ._param_io import resolve_architecture_mlip_params

_NEQUIP_CKPT_SCHEMA_KEY = "__gmd_nequip_ckpt_schema__"
_NEQUIP_CKPT_SCHEMA_VERSION = 1
_TORCH_CKPT_SUFFIXES = (".pth", ".pt", ".ckpt")


@dataclass(frozen=True)
class NequIPLayerParams:
    """Weights for one lightweight NequIP equivariant interaction layer (l=0, 1)."""

    rad_w0: np.ndarray  # (n_bessel, rad_hidden)
    rad_b0: np.ndarray  # (rad_hidden,)
    rad_w1: np.ndarray  # (rad_hidden, 4 * C)  -> [w_00, w_01, w_10, w_11_s]
    rad_b1: np.ndarray  # (4 * C,)
    lin_s_in: np.ndarray  # (C, C)
    lin_v_in: np.ndarray  # (C, C)
    lin_s_out: np.ndarray  # (2 * C, 2 * C) -> [scalar_out, vector_gate]
    lin_s_bias: np.ndarray  # (2 * C,)
    lin_v_out: np.ndarray  # (2 * C, C)
    self_s: np.ndarray  # (P, C, C)
    self_v: np.ndarray  # (P, C, C)


@dataclass(frozen=True)
class NequIPParams:
    """Lightweight NequIP E(3)-equivariant potential parameter bundle (eV, Angstrom)."""

    species: tuple[str, ...]
    rcut: float
    n_bessel: int
    channels: int
    avg_num_neighbors: float
    node_emb: np.ndarray  # (P, C)
    layers: tuple[NequIPLayerParams, ...]
    readout_w0: np.ndarray  # (C, C // 2)
    readout_b0: np.ndarray  # (C // 2,)
    readout_w1: np.ndarray  # (C // 2, 1)
    readout_b1: np.ndarray  # (1,)
    atom_shift: np.ndarray  # (P,)
    atom_scale: np.ndarray  # (P,)


def make_nequip_preset(
    *,
    species: typing.Sequence[str] = ("O", "H"),
    rcut: float = 5.0,
    n_layers: int = 3,
    channels: int = 32,
    n_bessel: int = 8,
    rad_hidden: int = 64,
    seed: int = 2026,
) -> NequIPParams:
    """Create a standard NequIP (lmax=1, 3-layer) preset for tracing & benchmarking."""
    sp = tuple(species)
    p_cnt = len(sp)
    c_dim = channels
    rng = np.random.default_rng(seed)

    def _w(*shape: int) -> np.ndarray:
        return rng.normal(0.0, 0.25 / math.sqrt(shape[-2]), size=shape).astype(
            np.float64
        )

    layers = []
    for _ in range(n_layers):
        layers.append(
            NequIPLayerParams(
                rad_w0=_w(n_bessel, rad_hidden),
                rad_b0=np.zeros(rad_hidden, dtype=np.float64),
                rad_w1=_w(rad_hidden, 4 * c_dim),
                rad_b1=np.zeros(4 * c_dim, dtype=np.float64),
                lin_s_in=_w(c_dim, c_dim),
                lin_v_in=_w(c_dim, c_dim),
                lin_s_out=_w(2 * c_dim, 2 * c_dim),
                lin_s_bias=np.zeros(2 * c_dim, dtype=np.float64),
                lin_v_out=_w(2 * c_dim, c_dim),
                self_s=_w(p_cnt, c_dim, c_dim),
                self_v=_w(p_cnt, c_dim, c_dim),
            )
        )
    return NequIPParams(
        species=sp,
        rcut=rcut,
        n_bessel=n_bessel,
        channels=c_dim,
        avg_num_neighbors=24.0,
        node_emb=rng.normal(0.0, 0.5, size=(p_cnt, c_dim)).astype(np.float64),
        layers=tuple(layers),
        readout_w0=_w(c_dim, c_dim // 2),
        readout_b0=np.zeros(c_dim // 2, dtype=np.float64),
        readout_w1=_w(c_dim // 2, 1),
        readout_b1=np.zeros(1, dtype=np.float64),
        atom_shift=np.zeros(p_cnt, dtype=np.float64),
        atom_scale=np.ones(p_cnt, dtype=np.float64),
    )


def _silu(tr: typing.Any, x: typing.Any) -> typing.Any:
    return x / (1.0 + tr.exp(-x))


# ---------------------------------------------------------------------------
# Real NequIP checkpoint weight extraction (PyTorch / e3nn -> pure NumPy)
# ---------------------------------------------------------------------------


def _irrep_key(l_val: int, p_val: int) -> str:
    return f"{l_val}{'e' if p_val == 1 else 'o'}"


def _parse_irrep_key(key: str) -> tuple[int, int]:
    return int(key[:-1]), (1 if key[-1] == "e" else -1)


def _extract_e3nn_linear_per_irrep(
    lin: typing.Any,
    dtype: str = "float64",
) -> tuple[dict[tuple[int, int], np.ndarray], np.ndarray | None]:
    """Extract per-``(l, p)`` weight matrices ``(C_in, C_out)`` and optional 0e bias.

    Probing basis vectors at ``m = 0`` captures ``e3nn.o3.Linear``'s exact internal
    path normalization and coalesces multiple blocks of the same ``(l, p)`` in
    left-to-right irrep order.
    """
    import torch

    in_irreps = lin.irreps_in
    out_irreps = lin.irreps_out
    param_dtype = (
        lin.weight.dtype
        if hasattr(lin, "weight") and isinstance(lin.weight, torch.Tensor)
        else torch.float32
    )

    in_slices: dict[tuple[int, int], list[tuple[int, int]]] = {}
    off = 0
    for mul, ir in in_irreps:
        dim = 2 * ir.l + 1
        in_slices.setdefault((int(ir.l), int(ir.p)), []).append((off, int(mul)))
        off += int(mul) * dim

    out_slices: dict[tuple[int, int], list[tuple[int, int]]] = {}
    off = 0
    for mul, ir in out_irreps:
        dim = 2 * ir.l + 1
        out_slices.setdefault((int(ir.l), int(ir.p)), []).append((off, int(mul)))
        off += int(mul) * dim

    in_dim = int(in_irreps.dim)
    weights: dict[tuple[int, int], np.ndarray] = {}
    bias_0e: np.ndarray | None = None

    with torch.no_grad():
        zero_out = (
            lin(torch.zeros((1, in_dim), dtype=param_dtype)).detach().cpu().numpy()[0]
        )
        if (0, 1) in out_slices and float(np.max(np.abs(zero_out))) > 0.0:
            b_parts = [
                zero_out[start : start + mul] for start, mul in out_slices[(0, 1)]
            ]
            bias_0e = np.ascontiguousarray(
                np.concatenate(b_parts, axis=0).astype(dtype)
            )

        for lp, out_blocks in out_slices.items():
            if lp not in in_slices:
                continue
            l_val = lp[0]
            d_m = 2 * l_val + 1
            c_in = sum(m for _, m in in_slices[lp])
            c_out = sum(m for _, m in out_blocks)
            probe = torch.zeros((c_in, in_dim), dtype=param_dtype)
            row = 0
            for start, mul in in_slices[lp]:
                for c in range(mul):
                    probe[row, start + c * d_m] = 1.0
                    row += 1
            out = (
                lin(probe).detach().cpu().numpy().astype(np.float64) - zero_out[None, :]
            )
            w_lp = np.zeros((c_in, c_out), dtype=np.float64)
            col = 0
            for start, mul in out_blocks:
                w_lp[:, col : col + mul] = out[:, start : start + mul * d_m : d_m]
                col += mul
            weights[lp] = np.ascontiguousarray(w_lp.astype(dtype))
    return weights, bias_0e


def _extract_sc_per_irrep(
    sc_mod: typing.Any,
    sel_indices: np.ndarray,
    dtype: str = "float64",
) -> dict[tuple[int, int], np.ndarray]:
    """Extract species-conditioned self-connection ``(P_active, C_in, C_out)`` per ``(l, p)``.

    ``InteractionBlock.sc`` is ``FullyConnectedTensorProduct(irreps_in, P x 0e, irreps_out)``.
    Probing with each selected one-hot species vector captures ``e3nn``'s exact
    per-path normalization and multiplicity ordering.
    """
    import torch

    in_irreps = sc_mod.irreps_in1
    attr_irreps = sc_mod.irreps_in2
    out_irreps = sc_mod.irreps_out
    param_dtype = (
        sc_mod.weight.dtype
        if hasattr(sc_mod, "weight") and isinstance(sc_mod.weight, torch.Tensor)
        else torch.float32
    )
    num_types = int(attr_irreps.dim)

    in_slices: dict[tuple[int, int], list[tuple[int, int]]] = {}
    off = 0
    for mul, ir in in_irreps:
        dim = 2 * ir.l + 1
        in_slices.setdefault((int(ir.l), int(ir.p)), []).append((off, int(mul)))
        off += int(mul) * dim

    out_slices: dict[tuple[int, int], list[tuple[int, int]]] = {}
    off = 0
    for mul, ir in out_irreps:
        dim = 2 * ir.l + 1
        out_slices.setdefault((int(ir.l), int(ir.p)), []).append((off, int(mul)))
        off += int(mul) * dim

    in_dim = int(in_irreps.dim)
    n_active = len(sel_indices)
    sc_weights: dict[tuple[int, int], np.ndarray] = {}

    with torch.no_grad():
        for lp, out_blocks in out_slices.items():
            if lp not in in_slices:
                continue
            l_val = lp[0]
            d_m = 2 * l_val + 1
            c_in = sum(m for _, m in in_slices[lp])
            c_out = sum(m for _, m in out_blocks)
            probe_x = torch.zeros((c_in, in_dim), dtype=param_dtype)
            row = 0
            for start, mul in in_slices[lp]:
                for c in range(mul):
                    probe_x[row, start + c * d_m] = 1.0
                    row += 1

            w_table = np.zeros((n_active, c_in, c_out), dtype=np.float64)
            for out_a, orig_a in enumerate(sel_indices.tolist()):
                one_hot = torch.zeros((c_in, num_types), dtype=param_dtype)
                one_hot[:, int(orig_a)] = 1.0
                out = sc_mod(probe_x, one_hot).detach().cpu().numpy().astype(np.float64)
                col = 0
                for start, mul in out_blocks:
                    w_table[out_a, :, col : col + mul] = out[
                        :, start : start + mul * d_m : d_m
                    ]
                    col += mul
            sc_weights[lp] = np.ascontiguousarray(w_table.astype(dtype))
    return sc_weights


def _extract_e3nn_fc(
    fc_mod: typing.Any, dtype: str = "float64"
) -> list[dict[str, typing.Any]]:
    """Extract effective weights and activations from ``e3nn.nn.FullyConnectedNet``."""
    import torch

    layers: list[dict[str, typing.Any]] = []
    param_dtype = torch.float32
    for sub in fc_mod:
        w = sub.weight.detach().cpu().numpy().astype(np.float64)
        param_dtype = sub.weight.dtype
        h_in = int(sub.h_in)
        w_eff = w * (1.0 / math.sqrt(float(h_in)))
        act_name, act_cst = identify_e3nn_activation(getattr(sub, "act", None))
        layers.append(
            {
                "weight": np.ascontiguousarray(w_eff.astype(dtype)),
                "act": act_name,
                "cst": float(act_cst),
            }
        )

    # Numerically verify extracted MLP against PyTorch module.
    with torch.no_grad():
        x_test = torch.linspace(
            -1.0, 1.0, int(fc_mod.hs[0]), dtype=param_dtype
        ).unsqueeze(0)
        y_ref = fc_mod(x_test).detach().cpu().numpy().astype(np.float64)
    h = x_test.numpy().astype(np.float64)
    for lyr in layers:
        h = h @ lyr["weight"].astype(np.float64)
        h = apply_activation_np(h, lyr["act"], lyr["cst"])
    max_diff = float(np.max(np.abs(h - y_ref)))
    if max_diff > 1e-4:
        raise RuntimeError(
            f"NequIP FullyConnectedNet extraction mismatch: max_diff={max_diff:.3e}"
        )
    return layers


def _extract_nequip_tp_paths(
    tp: typing.Any, dtype: str = "float64"
) -> list[dict[str, typing.Any]]:
    """Extract ``uvu`` TensorProduct instructions and pre-scaled Wigner-3j tensors."""
    import torch
    from e3nn.o3 import wigner_3j

    in1_irreps = list(tp.irreps_in1)
    in2_irreps = list(tp.irreps_in2)
    out_irreps = list(tp.irreps_out)

    # Always compute Wigner-3j in float64 regardless of caller's torch default dtype.
    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    paths: list[dict[str, typing.Any]] = []
    w_off = 0
    try:
        for ins in tp.instructions:
            if ins.connection_mode != "uvu":
                raise ValueError(
                    f"Unsupported NequIP TP connection_mode {ins.connection_mode!r}; expected 'uvu'."
                )
            mul1, ir1 = in1_irreps[ins.i_in1]
            _, ir2 = in2_irreps[ins.i_in2]
            mul_out, ir_out = out_irreps[ins.i_out]
            if int(mul1) != int(mul_out):
                raise ValueError(f"Mismatched uvu TP multiplicity: {mul1} vs {mul_out}")
            w_len = int(mul1)
            cg = (
                wigner_3j(int(ir1.l), int(ir2.l), int(ir_out.l))
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            cg_scaled = cg * float(ins.path_weight)
            paths.append(
                {
                    "l1": int(ir1.l),
                    "p1": int(ir1.p),
                    "l2": int(ir2.l),
                    "p2": int(ir2.p),
                    "l_out": int(ir_out.l),
                    "p_out": int(ir_out.p),
                    "i_out": int(ins.i_out),
                    "mul": int(mul1),
                    "w_start": int(w_off),
                    "w_end": int(w_off + w_len),
                    "cg": np.ascontiguousarray(cg_scaled.astype(dtype)),
                }
            )
            w_off += w_len
    finally:
        torch.set_default_dtype(prev_dt)
    return paths


def _extract_nequip_gate(nonlin_mod: typing.Any) -> dict[str, typing.Any]:
    """Extract ``e3nn.nn.Gate`` or ``e3nn.nn.NormActivation`` metadata."""
    cls_name = type(nonlin_mod).__name__
    if cls_name == "Gate":
        scalars = []
        for (mul, ir), act in zip(
            nonlin_mod.act_scalars.irreps_in,
            nonlin_mod.act_scalars.acts,
            strict=True,
        ):
            aname, acst = identify_e3nn_activation(act)
            scalars.append(
                {
                    "mul": int(mul),
                    "l": int(ir.l),
                    "p": int(ir.p),
                    "act": aname,
                    "cst": float(acst),
                }
            )
        gates = []
        for (mul_g, ir_g), act in zip(
            nonlin_mod.act_gates.irreps_in, nonlin_mod.act_gates.acts, strict=True
        ):
            aname, acst = identify_e3nn_activation(act)
            gates.append(
                {
                    "mul": int(mul_g),
                    "p": int(ir_g.p),
                    "act": aname,
                    "cst": float(acst),
                }
            )
        gated = [
            {"mul": int(mul_t), "l": int(ir_t.l), "p": int(ir_t.p)}
            for mul_t, ir_t in nonlin_mod.irreps_gated
        ]
        if sum(g["mul"] for g in gates) != sum(t["mul"] for t in gated):
            raise ValueError(
                f"Gate channel count mismatch: gates={sum(g['mul'] for g in gates)} "
                f"vs gated={sum(t['mul'] for t in gated)}"
            )
        return {"kind": "gate", "scalars": scalars, "gates": gates, "gated": gated}

    if cls_name == "NormActivation":
        aname, acst = identify_e3nn_activation(nonlin_mod.scalar_nonlinearity)
        irreps_list = [
            {"mul": int(mul), "l": int(ir.l), "p": int(ir.p)}
            for mul, ir in nonlin_mod.irreps_in
        ]
        return {
            "kind": "norm",
            "act": aname,
            "cst": float(acst),
            "normalize": bool(getattr(nonlin_mod, "normalize", True)),
            "epsilon": float(getattr(nonlin_mod, "epsilon", 1e-8)),
            "irreps": irreps_list,
        }

    raise ValueError(f"Unsupported NequIP equivariant nonlinearity: {cls_name}")


def extract_nequip_checkpoint(
    source: str | Path | typing.Any,
    out_path: str | Path | None = None,
    *,
    species: typing.Sequence[str] | None = None,
    config: str | Path | dict[str, typing.Any] | None = None,
    dtype: str = "float64",
) -> dict[str, typing.Any]:
    """Extract all parameters of a real NequIP PyTorch model / checkpoint into pure NumPy.

    If ``out_path`` is provided, also writes a self-contained pure-NumPy ``.npz``
    archive via :func:`save_nequip_checkpoint_npz` that loads with zero PyTorch,
    ``e3nn``, or ``nequip`` dependency.
    """
    model, metadata = load_nequip_ecosystem_model(source, config=config)
    seq_net, rescale_info = unwrap_nequip_model(model)
    mods = seq_net._modules

    if (
        "one_hot" not in mods
        or "radial_basis" not in mods
        or "spharm_edges" not in mods
    ):
        raise ValueError(
            "Model does not appear to be a NequIP SequentialGraphNetwork "
            f"(found submodules: {list(mods.keys())})."
        )

    num_types = int(mods["one_hot"].num_types)
    active_species, sel_indices = resolve_type_names_and_selection(
        seq_net, metadata, num_types=num_types, species=species
    )

    # 1. Spherical harmonics edge attrs
    sh_mod = mods["spharm_edges"]
    sh_irreps = [
        (int(ir.l), int(ir.p))
        for mul, ir in sh_mod.irreps_edge_sh
        for _ in range(int(mul))
    ]
    sh_lmax = max(lv for lv, _ in sh_irreps)
    sh_normalize = bool(getattr(sh_mod.sh, "normalize", True))
    sh_normalization = str(getattr(sh_mod.sh, "normalization", "component"))

    # 2. Radial basis + cutoff
    rb_mod = mods["radial_basis"]
    basis_mod = rb_mod.basis
    cutoff_mod = rb_mod.cutoff
    if type(basis_mod).__name__ != "BesselBasis":
        raise ValueError(
            f"Unsupported NequIP radial basis {type(basis_mod).__name__}; expected BesselBasis."
        )
    r_max = float(basis_mod.r_max)
    bessel_prefactor = float(basis_mod.prefactor)
    bessel_weights = np.ascontiguousarray(
        basis_mod.bessel_weights.detach().cpu().numpy().astype(dtype)
    )
    cutoff_p = float(cutoff_mod.p)
    cutoff_factor = float(cutoff_mod._factor)

    # 3. Initial chemical embedding (num_types x 0e -> C_0 x 0e)
    chem_w_dict, chem_bias = _extract_e3nn_linear_per_irrep(
        mods["chemical_embedding"].linear, dtype=dtype
    )
    w_chem_full = chem_w_dict[(0, 1)]
    node_emb_table = np.ascontiguousarray(w_chem_full[sel_indices])
    if chem_bias is not None:
        node_emb_table = np.ascontiguousarray(node_emb_table + chem_bias[None, :])

    # 4. Walk ConvNetLayer blocks and post-conv readout layers in exact order
    conv_layers: list[dict[str, typing.Any]] = []
    readout_layers: list[dict[str, typing.Any]] = []
    seen_conv = False
    for name, mod in mods.items():
        cls_name = type(mod).__name__
        if cls_name == "ConvNetLayer":
            seen_conv = True
            conv = mod.conv
            lin1_w, lin1_b = _extract_e3nn_linear_per_irrep(conv.linear_1, dtype=dtype)
            lin2_w, lin2_b = _extract_e3nn_linear_per_irrep(conv.linear_2, dtype=dtype)
            sc_w = (
                _extract_sc_per_irrep(conv.sc, sel_indices, dtype=dtype)
                if getattr(conv, "sc", None) is not None
                else {}
            )
            fc_layers = _extract_e3nn_fc(conv.fc, dtype=dtype)
            tp_paths = _extract_nequip_tp_paths(conv.tp, dtype=dtype)
            avg_nn = (
                float(conv.avg_num_neighbors)
                if getattr(conv, "avg_num_neighbors", None) is not None
                else None
            )
            nonlin = _extract_nequip_gate(mod.equivariant_nonlin)
            conv_layers.append(
                {
                    "name": name,
                    "resnet": bool(mod.resnet),
                    "avg_num_neighbors": avg_nn,
                    "lin1": {_irrep_key(*k): v for k, v in lin1_w.items()},
                    "lin1_bias_0e": lin1_b,
                    "lin2": {_irrep_key(*k): v for k, v in lin2_w.items()},
                    "lin2_bias_0e": lin2_b,
                    "sc": {_irrep_key(*k): v for k, v in sc_w.items()},
                    "fc": fc_layers,
                    "paths": tp_paths,
                    "nonlin": nonlin,
                }
            )
        elif seen_conv and cls_name == "AtomwiseLinear":
            ro_w, ro_b = _extract_e3nn_linear_per_irrep(mod.linear, dtype=dtype)
            if (0, 1) not in ro_w:
                raise ValueError(f"Expected 0e readout linear in {name}")
            readout_layers.append(
                {
                    "kind": "linear",
                    "name": name,
                    "weight": ro_w[(0, 1)],
                    "bias": ro_b,
                }
            )
        elif seen_conv and cls_name == "AtomwiseOperation":
            aname, acst = identify_e3nn_activation(mod.operation)
            readout_layers.append(
                {
                    "kind": "activation",
                    "name": name,
                    "act": aname,
                    "cst": float(acst),
                }
            )

    if not conv_layers or not readout_layers:
        raise ValueError(
            f"Incomplete NequIP model extracted (conv_layers={len(conv_layers)}, "
            f"readout_layers={len(readout_layers)})."
        )

    scaling = extract_energy_scaling(
        seq_net, rescale_info, num_types=num_types, sel_indices=sel_indices
    )

    weights: dict[str, typing.Any] = {
        "species": active_species,
        "rcut": r_max,
        "sh_lmax": sh_lmax,
        "sh_irreps": sh_irreps,
        "sh_normalize": sh_normalize,
        "sh_normalization": sh_normalization,
        "bessel_prefactor": bessel_prefactor,
        "bessel_weights": bessel_weights,
        "cutoff_p": cutoff_p,
        "cutoff_factor": cutoff_factor,
        "node_emb_table": node_emb_table,
        "conv_layers": conv_layers,
        "readout_layers": readout_layers,
        "scaling": scaling,
        "training_level": f"NequIP ({metadata.get('nequip_version') or 'checkpoint'})",
    }

    if out_path is not None:
        save_nequip_checkpoint_npz(weights, out_path)
    return weights


def save_nequip_checkpoint_npz(
    weights: dict[str, typing.Any], path: str | Path
) -> Path:
    """Serialize extracted real NequIP weights to a pure-NumPy ``.npz`` archive."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}

    def _put(key: str, arr: np.ndarray) -> str:
        arrays[key] = np.ascontiguousarray(arr)
        return key

    conv_meta = []
    for li, lyr in enumerate(weights["conv_layers"]):
        lin1_m = {k: _put(f"c{li}_lin1_{k}", v) for k, v in lyr["lin1"].items()}
        lin2_m = {k: _put(f"c{li}_lin2_{k}", v) for k, v in lyr["lin2"].items()}
        sc_m = {k: _put(f"c{li}_sc_{k}", v) for k, v in lyr["sc"].items()}
        fc_m = [
            {
                "weight_key": _put(f"c{li}_fc{fi}_w", fc["weight"]),
                "act": fc["act"],
                "cst": float(fc["cst"]),
            }
            for fi, fc in enumerate(lyr["fc"])
        ]
        paths_m = [
            {
                "l1": int(p["l1"]),
                "p1": int(p["p1"]),
                "l2": int(p["l2"]),
                "p2": int(p["p2"]),
                "l_out": int(p["l_out"]),
                "p_out": int(p["p_out"]),
                "i_out": int(p["i_out"]),
                "mul": int(p["mul"]),
                "w_start": int(p["w_start"]),
                "w_end": int(p["w_end"]),
                "cg_key": _put(f"c{li}_tp{pi}_cg", p["cg"]),
            }
            for pi, p in enumerate(lyr["paths"])
        ]
        conv_meta.append(
            {
                "name": lyr["name"],
                "resnet": bool(lyr["resnet"]),
                "avg_num_neighbors": lyr["avg_num_neighbors"],
                "lin1": lin1_m,
                "lin1_bias_0e_key": (
                    _put(f"c{li}_lin1_b0e", lyr["lin1_bias_0e"])
                    if lyr["lin1_bias_0e"] is not None
                    else None
                ),
                "lin2": lin2_m,
                "lin2_bias_0e_key": (
                    _put(f"c{li}_lin2_b0e", lyr["lin2_bias_0e"])
                    if lyr["lin2_bias_0e"] is not None
                    else None
                ),
                "sc": sc_m,
                "fc": fc_m,
                "paths": paths_m,
                "nonlin": lyr["nonlin"],
            }
        )

    ro_meta = []
    for ri, ro in enumerate(weights["readout_layers"]):
        if ro["kind"] == "linear":
            ro_meta.append(
                {
                    "kind": "linear",
                    "name": ro["name"],
                    "weight_key": _put(f"ro{ri}_w", ro["weight"]),
                    "bias_key": (
                        _put(f"ro{ri}_b", ro["bias"])
                        if ro["bias"] is not None
                        else None
                    ),
                }
            )
        else:
            ro_meta.append(dict(ro))

    sc = weights["scaling"]
    meta = {
        "schema_version": _NEQUIP_CKPT_SCHEMA_VERSION,
        "species": list(weights["species"]),
        "rcut": float(weights["rcut"]),
        "sh_lmax": int(weights["sh_lmax"]),
        "sh_irreps": [[int(lv), int(pv)] for lv, pv in weights["sh_irreps"]],
        "sh_normalize": bool(weights["sh_normalize"]),
        "sh_normalization": str(weights["sh_normalization"]),
        "bessel_prefactor": float(weights["bessel_prefactor"]),
        "bessel_weights_key": _put("bessel_weights", weights["bessel_weights"]),
        "cutoff_p": float(weights["cutoff_p"]),
        "cutoff_factor": float(weights["cutoff_factor"]),
        "node_emb_table_key": _put("node_emb_table", weights["node_emb_table"]),
        "conv_layers": conv_meta,
        "readout_layers": ro_meta,
        "scaling": {
            "per_species_scale_key": _put("per_species_scale", sc["per_species_scale"]),
            "per_species_shift_key": _put("per_species_shift", sc["per_species_shift"]),
            "reduce_constant": float(sc["reduce_constant"]),
            "global_scale": float(sc["global_scale"]),
            "global_shift_total": float(sc["global_shift_total"]),
            "global_shift_atom": float(sc["global_shift_atom"]),
        },
        "training_level": str(weights.get("training_level", "NequIP (extracted .npz)")),
    }
    arrays[_NEQUIP_CKPT_SCHEMA_KEY] = np.array(
        json.dumps(meta, sort_keys=True), dtype=np.str_
    )
    np.savez(out_path, **arrays)
    return out_path


def load_nequip_checkpoint_npz(path: str | Path) -> dict[str, typing.Any]:
    """Load an extracted real NequIP checkpoint ``.npz`` with zero PyTorch dependency."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"NequIP checkpoint archive not found: '{in_path}'")

    with np.load(in_path, allow_pickle=False) as raw:
        if _NEQUIP_CKPT_SCHEMA_KEY not in raw.files:
            raise ValueError(
                f"Archive '{in_path}' is missing '{_NEQUIP_CKPT_SCHEMA_KEY}'."
            )
        meta = json.loads(str(raw[_NEQUIP_CKPT_SCHEMA_KEY].item()))
        if meta.get("schema_version") != _NEQUIP_CKPT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported NequIP checkpoint schema_version {meta.get('schema_version')!r}"
            )

        conv_layers = []
        for lyr in meta["conv_layers"]:
            conv_layers.append(
                {
                    "name": lyr["name"],
                    "resnet": bool(lyr["resnet"]),
                    "avg_num_neighbors": lyr["avg_num_neighbors"],
                    "lin1": {k: np.array(raw[ak]) for k, ak in lyr["lin1"].items()},
                    "lin1_bias_0e": (
                        np.array(raw[lyr["lin1_bias_0e_key"]])
                        if lyr["lin1_bias_0e_key"] is not None
                        else None
                    ),
                    "lin2": {k: np.array(raw[ak]) for k, ak in lyr["lin2"].items()},
                    "lin2_bias_0e": (
                        np.array(raw[lyr["lin2_bias_0e_key"]])
                        if lyr["lin2_bias_0e_key"] is not None
                        else None
                    ),
                    "sc": {k: np.array(raw[ak]) for k, ak in lyr["sc"].items()},
                    "fc": [
                        {
                            "weight": np.array(raw[fc["weight_key"]]),
                            "act": fc["act"],
                            "cst": float(fc["cst"]),
                        }
                        for fc in lyr["fc"]
                    ],
                    "paths": [
                        {
                            "l1": int(p["l1"]),
                            "p1": int(p["p1"]),
                            "l2": int(p["l2"]),
                            "p2": int(p["p2"]),
                            "l_out": int(p["l_out"]),
                            "p_out": int(p["p_out"]),
                            "i_out": int(p["i_out"]),
                            "mul": int(p["mul"]),
                            "w_start": int(p["w_start"]),
                            "w_end": int(p["w_end"]),
                            "cg": np.array(raw[p["cg_key"]]),
                        }
                        for p in lyr["paths"]
                    ],
                    "nonlin": lyr["nonlin"],
                }
            )

        readout_layers = []
        for ro in meta["readout_layers"]:
            if ro["kind"] == "linear":
                readout_layers.append(
                    {
                        "kind": "linear",
                        "name": ro["name"],
                        "weight": np.array(raw[ro["weight_key"]]),
                        "bias": (
                            np.array(raw[ro["bias_key"]])
                            if ro["bias_key"] is not None
                            else None
                        ),
                    }
                )
            else:
                readout_layers.append(dict(ro))

        sc = meta["scaling"]
        return {
            "species": tuple(str(s) for s in meta["species"]),
            "rcut": float(meta["rcut"]),
            "sh_lmax": int(meta["sh_lmax"]),
            "sh_irreps": [(int(lv), int(pv)) for lv, pv in meta["sh_irreps"]],
            "sh_normalize": bool(meta["sh_normalize"]),
            "sh_normalization": str(meta["sh_normalization"]),
            "bessel_prefactor": float(meta["bessel_prefactor"]),
            "bessel_weights": np.array(raw[meta["bessel_weights_key"]]),
            "cutoff_p": float(meta["cutoff_p"]),
            "cutoff_factor": float(meta["cutoff_factor"]),
            "node_emb_table": np.array(raw[meta["node_emb_table_key"]]),
            "conv_layers": conv_layers,
            "readout_layers": readout_layers,
            "scaling": {
                "per_species_scale": np.array(raw[sc["per_species_scale_key"]]),
                "per_species_shift": np.array(raw[sc["per_species_shift_key"]]),
                "reduce_constant": float(sc["reduce_constant"]),
                "global_scale": float(sc["global_scale"]),
                "global_shift_total": float(sc["global_shift_total"]),
                "global_shift_atom": float(sc["global_shift_atom"]),
            },
            "training_level": str(
                meta.get("training_level", "NequIP (extracted .npz)")
            ),
        }


# ---------------------------------------------------------------------------
# Pure Array-API tracing of real NequIP weights
# ---------------------------------------------------------------------------


def _eval_nequip_tp(
    tr: typing.Any,
    h_in: dict[tuple[int, int], typing.Any],
    sh: dict[int, typing.Any],
    weights_e: typing.Any,
    paths: list[dict[str, typing.Any]],
    src_idx: typing.Any,
    dst_idx: typing.Any,
    avg_num_neighbors: float | None,
    *,
    n_atoms: int,
    n_edges: int,
    dtype: str,
    np_dt: typing.Any,
) -> dict[tuple[int, int], typing.Any]:
    """Evaluate one NequIP ``InteractionBlock`` ``uvu`` TensorProduct + scatter_add."""
    src_feats: dict[tuple[int, int], typing.Any] = {
        lp: tr.take(feat, src_idx, axis=0) for lp, feat in h_in.items()
    }

    # Collect (i_out, msg) per output irrep so concatenation matches sorted irreps_mid.
    out_parts: dict[tuple[int, int], list[tuple[int, typing.Any]]] = {}
    for p in paths:
        l1, p1 = int(p["l1"]), int(p["p1"])
        l2 = int(p["l2"])
        l_out, p_out = int(p["l_out"]), int(p["p_out"])
        mul = int(p["mul"])
        w_p = weights_e[:, int(p["w_start"]) : int(p["w_end"])]  # (E, mul)
        x_e = src_feats[(l1, p1)]
        y_e = sh[l2]  # (E, 2*l2+1)
        cg_np = np.asarray(p["cg"], dtype=np.float64)

        if l1 == 0 and l2 == 0 and l_out == 0:
            c0 = float(cg_np[0, 0, 0])
            msg = (x_e * w_p) * c0  # (E, mul)
        elif l1 == 0:
            y_proj = tr.matmul(
                y_e, tr.asarray(cg_np[0].astype(np_dt), dtype=dtype)
            )  # (E, 2*lo+1)
            xw = x_e * w_p  # (E, mul)
            msg = tr.reshape(y_proj, (n_edges, 2 * l_out + 1, 1)) * tr.reshape(
                xw, (n_edges, 1, mul)
            )
        elif l2 == 0:
            diag_val = float(cg_np[0, 0, 0])
            if np.allclose(cg_np[:, 0, :], diag_val * np.eye(2 * l1 + 1), atol=1e-6):
                msg = x_e * tr.reshape(w_p * diag_val, (n_edges, 1, mul))
            else:
                c_mat = tr.asarray(cg_np[:, 0, :].T.astype(np_dt), dtype=dtype)
                x_flat = tr.reshape(
                    tr.permute_dims(x_e, (1, 0, 2)), (2 * l1 + 1, n_edges * mul)
                )
                proj = tr.permute_dims(
                    tr.reshape(tr.matmul(c_mat, x_flat), (2 * l_out + 1, n_edges, mul)),
                    (1, 0, 2),
                )
                msg = proj * tr.reshape(w_p, (n_edges, 1, mul))
        else:
            d1 = 2 * l1 + 1
            d2 = 2 * l2 + 1
            do = 2 * l_out + 1
            cg_t = np.ascontiguousarray(
                np.transpose(cg_np, (1, 2, 0)).reshape(d2, do * d1).astype(np_dt)
            )
            m_e = tr.reshape(
                tr.matmul(y_e, tr.asarray(cg_t, dtype=dtype)), (n_edges, do, d1)
            )
            prod = tr.matmul(m_e, x_e)  # (E, do, mul)
            if l_out == 0:
                msg = tr.reshape(prod, (n_edges, mul)) * w_p
            else:
                msg = prod * tr.reshape(w_p, (n_edges, 1, mul))

        out_parts.setdefault((l_out, p_out), []).append((int(p["i_out"]), msg))

    inv_avg = (
        1.0 / math.sqrt(float(avg_num_neighbors))
        if avg_num_neighbors is not None
        else 1.0
    )

    h_out: dict[tuple[int, int], typing.Any] = {}
    for (l_out, p_out), keyed_parts in out_parts.items():
        keyed_parts.sort(key=lambda item: item[0])
        parts = [m for _, m in keyed_parts]
        cat_e = parts[0] if len(parts) == 1 else tr.concat(parts, axis=-1)
        if inv_avg != 1.0:
            cat_e = cat_e * inv_avg
        if l_out == 0:
            c_tot = int(cat_e.shape[1])
            acc = tr.scatter_add(
                tr.zeros((n_atoms, c_tot), dtype=dtype), dst_idx, cat_e, axis=0
            )
        else:
            do = 2 * l_out + 1
            c_tot = int(cat_e.shape[2])
            acc = tr.scatter_add(
                tr.zeros((n_atoms, do, c_tot), dtype=dtype), dst_idx, cat_e, axis=0
            )
        h_out[(l_out, p_out)] = acc
    return h_out


def trace_nequip_checkpoint(
    w: dict[str, typing.Any],
    *,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace pure-NumPy real NequIP weights into dynamic ``(N, E)`` TensorIR."""
    r_max = float(w["rcut"])
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    bessel_pref = float(w["bessel_prefactor"])
    bessel_k = (
        (np.asarray(w["bessel_weights"], dtype=np.float64) / r_max)
        .reshape(1, -1)
        .astype(np_dt)
    )
    cutoff_p = float(w["cutoff_p"])
    cutoff_factor = float(w["cutoff_factor"])
    sh_lmax = int(w["sh_lmax"])
    sh_normalize = bool(w["sh_normalize"])
    sh_normalization = str(w["sh_normalization"])

    def _nequip_ckpt_energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr: typing.Any = g.tracer
        n_a, n_e = g.n_atoms, g.n_edges
        assert g.src_idx is not None, (
            "NequIP message passing requires include_src_idx=True"
        )

        vec = g.edge_vec
        r2_col = tr.sum(vec * vec, axis=-1, keepdims=True)
        r_col = tr.sqrt(tr.maximum(r2_col, 1e-24))
        inv_r = tr.divide(1.0, r_col)

        # 1. Edge embedding: BesselBasis * PolynomialCutoff + e3nn SphericalHarmonics
        bessel = (
            bessel_pref * tr.sin(r_col * tr.asarray(bessel_k, dtype=edge_dtype)) * inv_r
        )
        cut = poly_cutoff(tr, r_col * cutoff_factor, cutoff_p)
        edge_emb = bessel * cut
        sh = e3nn_spherical_harmonics(
            tr,
            vec,
            sh_lmax,
            normalize=sh_normalize,
            normalization=sh_normalization,
            edge_dtype=edge_dtype,
        )

        # 2. Initial chemical embedding -> {(0, 1): (N, C_0)}
        h: dict[tuple[int, int], typing.Any] = {
            (0, 1): tr.take(
                tr.asarray(
                    np.asarray(w["node_emb_table"], dtype=np_dt), dtype=edge_dtype
                ),
                g.dst_type,
                axis=0,
            )
        }

        # 3. ConvNetLayer stack
        for lyr in w["conv_layers"]:
            old_h = dict(h)

            # Species-conditioned self-connection sc(x, one_hot)
            sc_out: dict[tuple[int, int], typing.Any] = {}
            for k_str, w_sc_np in lyr["sc"].items():
                lp = _parse_irrep_key(k_str)
                if lp not in h:
                    continue
                w_sc_tbl = tr.asarray(
                    np.asarray(w_sc_np, dtype=np_dt), dtype=edge_dtype
                )  # (P, C_in, C_out)
                w_node = tr.take(w_sc_tbl, g.dst_type, axis=0)  # (N, C_in, C_out)
                c_in = int(w_sc_np.shape[1])
                c_out = int(w_sc_np.shape[2])
                if lp[0] == 0:
                    sc_out[lp] = tr.reshape(
                        tr.matmul(tr.reshape(h[lp], (n_a, 1, c_in)), w_node),
                        (n_a, c_out),
                    )
                else:
                    sc_out[lp] = tr.matmul(h[lp], w_node)  # (N, 2l+1, C_out)

            # linear_1
            h1: dict[tuple[int, int], typing.Any] = {}
            for k_str, w1_np in lyr["lin1"].items():
                lp = _parse_irrep_key(k_str)
                if lp not in h:
                    continue
                y1 = tr.matmul(
                    h[lp],
                    tr.asarray(np.asarray(w1_np, dtype=np_dt), dtype=edge_dtype),
                )
                if lp == (0, 1) and lyr["lin1_bias_0e"] is not None:
                    y1 = (
                        y1
                        + tr.asarray(
                            np.asarray(lyr["lin1_bias_0e"], dtype=np_dt),
                            dtype=edge_dtype,
                        )[None, :]
                    )
                h1[lp] = y1

            # Radial MLP fc(edge_emb)
            rw = edge_emb
            for fc_l in lyr["fc"]:
                rw = tr.matmul(
                    rw,
                    tr.asarray(
                        np.asarray(fc_l["weight"], dtype=np_dt), dtype=edge_dtype
                    ),
                )
                rw = apply_activation(tr, rw, fc_l["act"], float(fc_l["cst"]))

            # Equivariant uvu TP + avg_num_neighbors normalization + scatter_add
            h_conv = _eval_nequip_tp(
                tr,
                h1,
                sh,
                rw,
                lyr["paths"],
                g.src_idx,
                g.dst_idx,
                lyr["avg_num_neighbors"],
                n_atoms=n_a,
                n_edges=n_e,
                dtype=edge_dtype,
                np_dt=np_dt,
            )

            # linear_2 + residual sc add
            h2: dict[tuple[int, int], typing.Any] = {}
            for k_str, w2_np in lyr["lin2"].items():
                lp = _parse_irrep_key(k_str)
                if lp not in h_conv:
                    continue
                y2 = tr.matmul(
                    h_conv[lp],
                    tr.asarray(np.asarray(w2_np, dtype=np_dt), dtype=edge_dtype),
                )
                if lp == (0, 1) and lyr["lin2_bias_0e"] is not None:
                    y2 = (
                        y2
                        + tr.asarray(
                            np.asarray(lyr["lin2_bias_0e"], dtype=np_dt),
                            dtype=edge_dtype,
                        )[None, :]
                    )
                if lp in sc_out:
                    y2 = y2 + sc_out[lp]
                h2[lp] = y2
            for lp, sc_v in sc_out.items():
                if lp not in h2:
                    h2[lp] = sc_v

            # Equivariant nonlinearity (Gate or NormActivation)
            nonlin = lyr["nonlin"]
            h_next: dict[tuple[int, int], typing.Any] = {}
            if nonlin["kind"] == "gate":
                scalar_cursors: dict[tuple[int, int], int] = {}
                scalar_outs: dict[tuple[int, int], list[typing.Any]] = {}
                for sc_spec in nonlin["scalars"]:
                    lp = (0, int(sc_spec["p"]))
                    mul = int(sc_spec["mul"])
                    cur = scalar_cursors.get(lp, 0)
                    seg = h2[lp][:, cur : cur + mul]
                    scalar_cursors[lp] = cur + mul
                    seg = apply_activation(
                        tr, seg, sc_spec["act"], float(sc_spec["cst"])
                    )
                    scalar_outs.setdefault(lp, []).append(seg)

                for lp, segs in scalar_outs.items():
                    h_next[lp] = segs[0] if len(segs) == 1 else tr.concat(segs, axis=-1)

                gate_parts = []
                for g_spec in nonlin["gates"]:
                    g_lp = (0, int(g_spec["p"]))
                    mul_g = int(g_spec["mul"])
                    g_cur = scalar_cursors.get(g_lp, 0)
                    gate_raw = h2[g_lp][:, g_cur : g_cur + mul_g]
                    scalar_cursors[g_lp] = g_cur + mul_g
                    gate_parts.append(
                        apply_activation(
                            tr, gate_raw, g_spec["act"], float(g_spec["cst"])
                        )
                    )
                all_gates = (
                    (
                        gate_parts[0]
                        if len(gate_parts) == 1
                        else tr.concat(gate_parts, axis=-1)
                    )
                    if gate_parts
                    else None
                )

                g_off = 0
                gated_cursors: dict[tuple[int, int], int] = {}
                gated_outs: dict[tuple[int, int], list[typing.Any]] = {}
                for gt_spec in nonlin["gated"]:
                    t_lp = (int(gt_spec["l"]), int(gt_spec["p"]))
                    mul = int(gt_spec["mul"])
                    assert all_gates is not None
                    gate_act = all_gates[:, g_off : g_off + mul]
                    g_off += mul
                    t_cur = gated_cursors.get(t_lp, 0)
                    t_seg = h2[t_lp][:, :, t_cur : t_cur + mul]
                    gated_cursors[t_lp] = t_cur + mul
                    gated_outs.setdefault(t_lp, []).append(
                        t_seg * tr.reshape(gate_act, (n_a, 1, mul))
                    )

                for lp, segs in gated_outs.items():
                    h_next[lp] = segs[0] if len(segs) == 1 else tr.concat(segs, axis=-1)
            elif nonlin["kind"] == "norm":
                eps = float(nonlin["epsilon"])
                normalize_norm = bool(nonlin["normalize"])
                for lp, feat in h2.items():
                    if lp[0] == 0:
                        norm_v = tr.sqrt(feat * feat + eps * eps)
                        act_v = apply_activation(
                            tr, norm_v, nonlin["act"], float(nonlin["cst"])
                        )
                        h_next[lp] = (
                            feat * (act_v / norm_v) if normalize_norm else feat * act_v
                        )
                    else:
                        norm_v = tr.sqrt(
                            tr.sum(feat * feat, axis=1, keepdims=True) + eps * eps
                        )
                        act_v = apply_activation(
                            tr, norm_v, nonlin["act"], float(nonlin["cst"])
                        )
                        h_next[lp] = (
                            feat * (act_v / norm_v) if normalize_norm else feat * act_v
                        )
            else:
                raise ValueError(f"Unknown NequIP nonlin kind: {nonlin['kind']!r}")

            # Optional ConvNetLayer ResNet skip
            if lyr["resnet"]:
                for lp in list(h_next.keys()):
                    if lp in old_h:
                        h_next[lp] = old_h[lp] + h_next[lp]
            h = h_next

        # 4. Scalar readout stack + per-species/global energy rescaling
        s = h[(0, 1)]
        for ro in w["readout_layers"]:
            if ro["kind"] == "linear":
                s = tr.matmul(
                    s,
                    tr.asarray(np.asarray(ro["weight"], dtype=np_dt), dtype=edge_dtype),
                )
                if ro["bias"] is not None:
                    s = (
                        s
                        + tr.asarray(
                            np.asarray(ro["bias"], dtype=np_dt), dtype=edge_dtype
                        )[None, :]
                    )
            elif ro["kind"] == "activation":
                s = apply_activation(tr, s, ro["act"], float(ro["cst"]))

        e_raw = tr.reshape(s, (n_a,))
        return apply_energy_scaling(
            tr, e_raw, g.dst_type, w["scaling"], edge_dtype=edge_dtype
        )

    return trace_edge_mlip(
        _nequip_ckpt_energy_fn,
        rcut=r_max,
        species=w["species"],
        architecture="mlip-nequip",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
        training_level=str(w.get("training_level", "NequIP")),
    )


def _is_torch_module(obj: typing.Any) -> bool:
    return hasattr(obj, "state_dict") and hasattr(obj, "named_modules")


def _is_extracted_nequip_ckpt_npz(path: Path) -> bool:
    if not path.is_file() or path.suffix.lower() != ".npz":
        return False
    try:
        with np.load(path, allow_pickle=False) as raw:
            return _NEQUIP_CKPT_SCHEMA_KEY in raw.files
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return False


def _trace_lightweight_nequip_params(
    params: NequIPParams,
    *,
    used_random: bool,
    edge_dtype: str,
    trace_n_atoms: int,
    trace_n_edges: int,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    sp = params.species
    p_cnt = len(sp)
    c_dim = params.channels
    rcut = float(params.rcut)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32
    inv_avg = 1.0 / math.sqrt(max(params.avg_num_neighbors, 1.0))

    bessel_k = (
        np.arange(1, params.n_bessel + 1, dtype=np.float64) * (math.pi / rcut)
    ).astype(np_dt)
    bessel_pref = float(math.sqrt(2.0 / rcut))

    def energy_fn(g: EdgeGraphInputs):
        tr = g.tracer
        assert g.src_idx is not None, (
            "NequIP message passing requires include_src_idx=True"
        )
        dt = edge_dtype

        r2 = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r = tr.sqrt(tr.maximum(r2, 1e-12))
        inv_r = 1.0 / r
        u = g.edge_vec * inv_r[:, None]  # (E, 3)

        # Smooth p=6 polynomial cutoff envelope
        x = tr.clip(r / rcut, 0.0, 1.0)
        x5 = (x * x) * (x * x) * x
        x6 = x5 * x
        env = 1.0 - 28.0 * x6 + 48.0 * (x6 * x) - 21.0 * (x6 * x * x)
        env = tr.where(r < rcut, env, 0.0)

        bk = tr.asarray(bessel_k, dtype=dt)
        rbf = (
            bessel_pref
            * tr.sin(r[:, None] * bk[None, :])
            * inv_r[:, None]
            * env[:, None]
        )

        s = tr.take(
            tr.asarray(params.node_emb.astype(np_dt), dtype=dt), g.dst_type, axis=0
        )
        v = (s[:, :, None] * 0.0) * tr.zeros((1, 1, 3), dtype=dt)
        eye_p = tr.take(
            tr.asarray(np.eye(p_cnt, dtype=np_dt), dtype=dt), g.dst_type, axis=0
        )

        for layer in params.layers:
            rh = _silu(
                tr,
                tr.matmul(rbf, tr.asarray(layer.rad_w0.astype(np_dt), dtype=dt))
                + tr.asarray(layer.rad_b0.astype(np_dt), dtype=dt)[None, :],
            )
            rw = (
                tr.matmul(rh, tr.asarray(layer.rad_w1.astype(np_dt), dtype=dt))
                + tr.asarray(layer.rad_b1.astype(np_dt), dtype=dt)[None, :]
            )
            w_00 = rw[:, 0:c_dim]
            w_01 = rw[:, c_dim : 2 * c_dim]
            w_10 = rw[:, 2 * c_dim : 3 * c_dim]
            w_11 = rw[:, 3 * c_dim : 4 * c_dim]

            s_j = tr.take(
                tr.matmul(s, tr.asarray(layer.lin_s_in.astype(np_dt), dtype=dt)),
                g.src_idx,
                axis=0,
            )
            v_lin = tr.reshape(
                tr.matmul(
                    tr.reshape(tr.permute_dims(v, (0, 2, 1)), (g.n_atoms * 3, c_dim)),
                    tr.asarray(layer.lin_v_in.astype(np_dt), dtype=dt),
                ),
                (g.n_atoms, 3, c_dim),
            )
            v_lin = tr.permute_dims(v_lin, (0, 2, 1))
            v_j = tr.take(v_lin, g.src_idx, axis=0)

            m_s0 = w_00 * s_j
            m_s1 = w_11 * tr.sum(v_j * u[:, None, :], axis=-1)
            m_v0 = (w_01 * s_j)[:, :, None] * u[:, None, :]
            m_v1 = w_10[:, :, None] * v_j

            agg_s = inv_avg * tr.scatter_add(
                tr.zeros((g.n_atoms, 2 * c_dim), dtype=dt),
                g.dst_idx,
                tr.concat([m_s0, m_s1], axis=-1),
                axis=0,
            )
            agg_v = inv_avg * tr.scatter_add(
                tr.zeros((g.n_atoms, 2 * c_dim, 3), dtype=dt),
                g.dst_idx,
                tr.concat([m_v0, m_v1], axis=1),
                axis=0,
            )

            s_mix = (
                tr.matmul(agg_s, tr.asarray(layer.lin_s_out.astype(np_dt), dtype=dt))
                + tr.asarray(layer.lin_s_bias.astype(np_dt), dtype=dt)[None, :]
            )
            s_upd = _silu(tr, s_mix[:, 0:c_dim])
            v_gate = 1.0 / (1.0 + tr.exp(-s_mix[:, c_dim : 2 * c_dim]))

            v_mix = tr.permute_dims(
                tr.reshape(
                    tr.matmul(
                        tr.reshape(
                            tr.permute_dims(agg_v, (0, 2, 1)),
                            (g.n_atoms * 3, 2 * c_dim),
                        ),
                        tr.asarray(layer.lin_v_out.astype(np_dt), dtype=dt),
                    ),
                    (g.n_atoms, 3, c_dim),
                ),
                (0, 2, 1),
            )
            v_upd = v_mix * v_gate[:, :, None]

            self_s_list = [
                tr.matmul(s, tr.asarray(layer.self_s[a].astype(np_dt), dtype=dt))
                for a in range(p_cnt)
            ]
            s_res = tr.sum(tr.stack(self_s_list, axis=1) * eye_p[:, :, None], axis=1)
            s = s_res + s_upd
            v = v + v_upd

        hr = _silu(
            tr,
            tr.matmul(s, tr.asarray(params.readout_w0.astype(np_dt), dtype=dt))
            + tr.asarray(params.readout_b0.astype(np_dt), dtype=dt)[None, :],
        )
        e_raw = tr.reshape(
            tr.matmul(hr, tr.asarray(params.readout_w1.astype(np_dt), dtype=dt))
            + tr.asarray(params.readout_b1.astype(np_dt), dtype=dt)[None, :],
            (g.n_atoms,),
        )
        scale_i = tr.take(
            tr.asarray(params.atom_scale.astype(np_dt), dtype=dt), g.dst_type, axis=0
        )
        shift_i = tr.take(
            tr.asarray(params.atom_shift.astype(np_dt), dtype=dt), g.dst_type, axis=0
        )
        atom_e = e_raw * scale_i + shift_i
        return tr.sum(atom_e), atom_e

    return trace_edge_mlip(
        energy_fn,
        rcut=rcut,
        species=sp,
        architecture="mlip-nequip",
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        include_src_idx=True,
        training_level=(
            "NequIP [UNTRAINED RANDOM WEIGHTS]"
            if used_random
            else "NequIP (user params)"
        ),
    )


def load_and_trace_nequip(
    source: str | Path | NequIPParams | typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    config: str | Path | dict[str, typing.Any] | None = None,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
    allow_random_weights: bool = False,
    **_kwargs: typing.Any,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Load and trace a real NequIP checkpoint or ``NequIPParams`` into ``(N, E)`` TensorIR.

    Real checkpoints (``.pth`` / ``.nequip.pth`` / ``.ckpt``, live PyTorch ``nequip``
    models, or extracted ``.npz`` checkpoint archives) never use random weights.
    Architecture presets (``"nequip"``, ``"nequip-l1"``) still require explicit
    ``allow_random_weights=True``.
    """
    # 1. Live PyTorch NequIP module -> extract real weights and trace.
    if _is_torch_module(source):
        weights = extract_nequip_checkpoint(
            source, species=species, config=config, dtype="float64"
        )
        return trace_nequip_checkpoint(
            weights,
            edge_dtype=edge_dtype,
            trace_n_atoms=trace_n_atoms,
            trace_n_edges=trace_n_edges,
        )

    # 2. Pre-extracted real NequIP checkpoint `.npz` (zero PyTorch dependency) or
    #    real PyTorch `.pth` / `.nequip.pth` / `.pt` / `.ckpt` file on disk.
    if isinstance(source, (str, Path)):
        cand = Path(str(source).strip())
        if cand.is_file():
            if _is_extracted_nequip_ckpt_npz(cand):
                weights = load_nequip_checkpoint_npz(cand)
                if species is not None and tuple(species) != weights["species"]:
                    # Subset species if requested on an extracted archive
                    w_sp = list(weights["species"])
                    sel = np.array([w_sp.index(s) for s in species], dtype=np.int64)
                    weights = dict(weights)
                    weights["species"] = tuple(species)
                    weights["node_emb_table"] = np.ascontiguousarray(
                        weights["node_emb_table"][sel]
                    )
                    weights["conv_layers"] = [
                        {
                            **lyr,
                            "sc": {
                                k: np.ascontiguousarray(v[sel])
                                for k, v in lyr["sc"].items()
                            },
                        }
                        for lyr in weights["conv_layers"]
                    ]
                    weights["scaling"] = {
                        **weights["scaling"],
                        "per_species_scale": np.ascontiguousarray(
                            weights["scaling"]["per_species_scale"][sel]
                        ),
                        "per_species_shift": np.ascontiguousarray(
                            weights["scaling"]["per_species_shift"][sel]
                        ),
                    }
                return trace_nequip_checkpoint(
                    weights,
                    edge_dtype=edge_dtype,
                    trace_n_atoms=trace_n_atoms,
                    trace_n_edges=trace_n_edges,
                )
            if cand.suffix.lower() in _TORCH_CKPT_SUFFIXES:
                weights = extract_nequip_checkpoint(
                    cand, species=species, config=config, dtype="float64"
                )
                return trace_nequip_checkpoint(
                    weights,
                    edge_dtype=edge_dtype,
                    trace_n_atoms=trace_n_atoms,
                    trace_n_edges=trace_n_edges,
                )

    # 3. Lightweight NequIPParams / .npz / strict-safety preset fallback.
    params, used_random = resolve_architecture_mlip_params(
        source,
        frontend="nequip",
        params_cls=NequIPParams,
        block_cls=NequIPLayerParams,
        valid_presets=("nequip", "nequip-l1"),
        preset_factory=lambda _name: make_nequip_preset(species=species or ("O", "H")),
        allow_random_weights=allow_random_weights,
    )
    return _trace_lightweight_nequip_params(
        params,
        used_random=used_random,
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )
