"""Pure Array-API TensorIR frontend for SevenNet (``7net-0``).

Extracts all weights from ``sevenn.nn.sequential.AtomGraphSequential`` into
pure NumPy arrays and traces the complete 5-layer NequIP/SevenNet equivariant
message-passing graph through ``generative_compiler.mlip.spec.trace_edge_mlip(...,
include_src_idx=True)`` into dynamic ``(N, E)`` TensorIR, ready for
``compile_mlip_cuda_bundle``.

Edge convention alignment with ``cuda_export.py`` (``fill_generic_edges_kernel``):
- ``cuda_export.py`` provides ``edge_vec = pos[src_idx] - pos[dst_idx]`` with
  ``i = dst_idx``, ``j = src_idx``.
- SevenNet's ``EdgePreprocess`` + ``IrrepsConvolution`` use ``edge_idx[0]`` as
  destination ``dst``, ``edge_idx[1]`` as source ``src``, and
  ``edge_vec = pos[src] - pos[dst] + shift``.
- Therefore ``g.edge_vec``, ``g.dst_idx``, ``g.src_idx`` align 1-to-1 with zero
  sign flip!

Internal equivariant tensor layout:
- Per-atom features are maintained as a dictionary ``{l: h_l}`` where
  ``h_0`` has shape ``(N, C_0)`` and ``h_l`` (``l >= 1``) has shape
  ``(N, 2*l + 1, C_l)`` with channel axis ``C_l`` LAST so every
  ``IrrepsLinear`` lowers directly to a single 2D cuBLAS GEMM with zero
  transposes.
"""

from __future__ import annotations

import math
import typing
from pathlib import Path

import ase.data
import numpy as np
from generative_compiler.mlip.array_api_trace import TracedMlipProgram
from generative_compiler.mlip.spec import (
    EdgeGraphInputs,
    MlipModelSpec,
    trace_edge_mlip,
)


def _norm_silu(tr: typing.Any, x: typing.Any, cst: float) -> typing.Any:
    """Overflow-free ``e3nn.math.normalize2mom(F.silu)``."""
    return (x * (0.5 * (1.0 + tr.tanh(0.5 * x)))) * cst


def _e3nn_sh_l2(tr: typing.Any, vec: typing.Any) -> dict[int, typing.Any]:
    """Exact ``e3nn.o3.SphericalHarmonics('1x0e+1x1e+1x2e', normalize=True, component)``.

    Axis convention verified against e3nn ``SphericalHarmonics``: ``[x, y, z]``.
    Returns ``{0: (E, 1), 1: (E, 3), 2: (E, 5)}``.
    """
    r2 = tr.sum(vec * vec, axis=-1, keepdims=True)
    inv_r = tr.divide(1.0, tr.sqrt(r2 + 1e-12))
    u = vec * inv_r
    x, y, z = u[:, 0:1], u[:, 1:2], u[:, 2:3]
    x2, y2, z2 = x * x, y * y, z * z

    s3 = math.sqrt(3.0)
    s15 = math.sqrt(15.0)
    s5h = 0.5 * math.sqrt(5.0)

    sh0 = tr.pow(x, 0)  # (E, 1)
    sh1 = tr.concat([s3 * x, s3 * y, s3 * z], axis=-1)  # (E, 3)
    sh2 = tr.concat(
        [
            s15 * x * z,
            s15 * x * y,
            s5h * (3.0 * y2 - 1.0),
            s15 * y * z,
            (0.5 * s15) * (z2 - x2),
        ],
        axis=-1,
    )  # (E, 5)
    return {0: sh0, 1: sh1, 2: sh2}


def _extract_e3nn_linear_per_l(
    lin_mod: typing.Any, dtype: str
) -> dict[int, np.ndarray]:
    """Extract per-``l`` channel-mixing matrices ``W_l: (C_in_l, C_out_l)`` from ``e3nn.o3.Linear``.

    Probing basis vectors at ``m = 0`` automatically captures e3nn's exact internal
    path weight normalization regardless of multiplicity ordering.
    """
    import torch

    lin = lin_mod.linear
    in_irreps = lin.irreps_in
    out_irreps = lin.irreps_out
    assert getattr(lin, "bias_numel", 0) == 0, "expected bias-free e3nn.o3.Linear"

    # Compute slice offsets per irrep block in e3nn's flat layout (mul, 2l+1).
    in_slices: dict[int, list[tuple[int, int]]] = {}
    off = 0
    for mul, ir in in_irreps:
        dim = 2 * ir.l + 1
        in_slices.setdefault(ir.l, []).append((off, mul))
        off += mul * dim

    out_slices: dict[int, list[tuple[int, int]]] = {}
    off = 0
    for mul, ir in out_irreps:
        dim = 2 * ir.l + 1
        out_slices.setdefault(ir.l, []).append((off, mul))
        off += mul * dim

    in_dim = in_irreps.dim
    weights: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for l_val, out_blocks in out_slices.items():
            if l_val not in in_slices:
                continue
            d_m = 2 * l_val + 1
            c_in = sum(m for _, m in in_slices[l_val])
            c_out = sum(m for _, m in out_blocks)
            probe = torch.zeros((c_in, in_dim), dtype=torch.float32)
            row = 0
            for start, mul in in_slices[l_val]:
                for c in range(mul):
                    probe[row, start + c * d_m] = 1.0
                    row += 1
            out = lin(probe).detach().cpu().numpy()
            w_l = np.zeros((c_in, c_out), dtype=np.float64)
            col = 0
            for start, mul in out_blocks:
                # Read m=0 component for each output channel
                w_l[:, col : col + mul] = out[:, start : start + mul * d_m : d_m]
                col += mul
            weights[l_val] = np.ascontiguousarray(w_l.astype(dtype))
    return weights


def _extract_e3nn_fc(fc_mod: typing.Any, dtype: str) -> list[tuple[np.ndarray, float | None]]:
    """Extract effective weight matrices ``(h_in, h_out)`` and activation constants from ``e3nn.nn.FullyConnectedNet``."""
    import torch

    layers: list[tuple[np.ndarray, float | None]] = []
    for sub in fc_mod:
        w = sub.weight.detach().cpu().numpy().astype(np.float64)
        h_in = int(sub.h_in)
        # e3nn.nn._fc._Layer scales weights by 1 / sqrt(h_in) (or act_var) — probe directly!
        # Since _Layer.forward is act(x @ (w / sqrt(h_in))) when act is not None,
        # or x @ (w / sqrt(h_in)) when act is None, verify exact scaling factor.
        scale = 1.0 / math.sqrt(float(h_in))
        w_eff = w * scale
        act_cst: float | None = None
        if getattr(sub, "act", None) is not None:
            act_cst = float(sub.act.cst)
        layers.append((np.ascontiguousarray(w_eff.astype(dtype)), act_cst))

    # Sanity-verify extracted FC matches PyTorch FullyConnectedNet to < 1e-6.
    with torch.no_grad():
        x_test = torch.linspace(-1.0, 1.0, int(fc_mod.hs[0]), dtype=torch.float32).unsqueeze(0)
        y_ref = fc_mod(x_test).detach().cpu().numpy()
    h = x_test.numpy().astype(np.float64)
    for w_eff, cst in layers:
        h = h @ w_eff.astype(np.float64)
        if cst is not None:
            h = h * (0.5 * (1.0 + np.tanh(0.5 * h))) * cst
    max_diff = float(np.max(np.abs(h - y_ref)))
    assert max_diff < 1e-5, f"FullyConnectedNet extraction mismatch: {max_diff}"
    return layers


def _extract_sevennet_weights(
    model: typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    dtype: str = "float32",
) -> dict[str, typing.Any]:
    """Extract all parameters of SevenNet ``7net-0`` into pure NumPy arrays."""
    from e3nn.o3 import wigner_3j

    # Build Z <-> onehot index mapping from model.type_map ({Z: onehot_idx}).
    z_to_oh: dict[int, int] = {int(z): int(idx) for z, idx in model.type_map.items()}
    oh_to_z: dict[int, int] = {idx: z for z, idx in z_to_oh.items()}
    n_model_types = len(z_to_oh)
    full_species = tuple(
        ase.data.chemical_symbols[oh_to_z[i]] for i in range(n_model_types)
    )

    if species is None:
        active_species = full_species
        sel_oh = np.arange(n_model_types, dtype=np.int64)
    else:
        active_species = tuple(species)
        sel_oh = np.array(
            [z_to_oh[ase.data.atomic_numbers[s]] for s in active_species],
            dtype=np.int64,
        )

    mods = model._modules
    ee = mods["edge_embedding"]
    bessel_pref = float(ee.basis_function.prefactor)
    bessel_coeffs = np.ascontiguousarray(
        ee.basis_function.coeffs.detach().cpu().numpy().astype(dtype)
    )
    r_on = float(ee.cutoff_function.r_on)
    r_cut = float(ee.cutoff_function.r_cut)

    # Initial node embedding: onehot_to_feature_x (89x0e -> 128x0e), subset to active species.
    w_emb_full = _extract_e3nn_linear_per_l(mods["onehot_to_feature_x"], dtype)[0]
    node_emb_table = np.ascontiguousarray(w_emb_full[sel_oh])

    # Extract 5 interaction blocks.
    n_blocks = 0
    while f"{n_blocks}_convolution" in mods:
        n_blocks += 1

    blocks: list[dict[str, typing.Any]] = []
    for bi in range(n_blocks):
        sc_intro_w = _extract_e3nn_linear_per_l(mods[f"{bi}_self_connection_intro"], dtype)
        si1_w = _extract_e3nn_linear_per_l(mods[f"{bi}_self_interaction_1"], dtype)
        si2_w = _extract_e3nn_linear_per_l(mods[f"{bi}_self_interaction_2"], dtype)

        conv_mod = mods[f"{bi}_convolution"]
        tp = conv_mod.convolution
        denom = float(conv_mod.denominator.item())
        fc_layers = _extract_e3nn_fc(conv_mod.weight_nn, dtype)

        # Parse TP instructions in output order.
        in1_irreps = list(tp.irreps_in1)
        in2_irreps = list(tp.irreps_in2)
        out_irreps = list(tp.irreps_out)
        paths: list[dict[str, typing.Any]] = []
        w_off = 0
        for ins in tp.instructions:
            assert ins.connection_mode == "uvu"
            mul1, ir1 = in1_irreps[ins.i_in1]
            _, ir2 = in2_irreps[ins.i_in2]
            mul_out, ir_out = out_irreps[ins.i_out]
            assert mul1 == mul_out
            w_len = int(mul1)
            cg = wigner_3j(ir1.l, ir2.l, ir_out.l).detach().cpu().numpy().astype(np.float64)
            # Pre-multiply path_weight into CG matrix: shape (2*l1+1, 2*l2+1, 2*l_out+1).
            cg_scaled = cg * float(ins.path_weight)
            paths.append(
                {
                    "l1": int(ir1.l),
                    "l2": int(ir2.l),
                    "l_out": int(ir_out.l),
                    "mul": int(mul1),
                    "w_start": w_off,
                    "w_end": w_off + w_len,
                    "cg": np.ascontiguousarray(cg_scaled.astype(dtype)),
                }
            )
            w_off += w_len

        gate = mods[f"{bi}_equivariant_gate"].gate
        scalar_cst = float(gate.act_scalars.acts[0].cst)
        gate_csts = [float(a.cst) for a in gate.act_gates.acts]
        scalar_out_dim = int(gate.irreps_scalars.dim)
        gated_dims = [(int(mul), int(ir.l)) for mul, ir in gate.irreps_gated]

        blocks.append(
            {
                "sc_intro": sc_intro_w,
                "si1": si1_w,
                "si2": si2_w,
                "denom": denom,
                "fc_layers": fc_layers,
                "paths": paths,
                "scalar_cst": scalar_cst,
                "gate_csts": gate_csts,
                "scalar_out_dim": scalar_out_dim,
                "gated_dims": gated_dims,
            }
        )

    w_ro1 = _extract_e3nn_linear_per_l(mods["reduce_input_to_hidden"], dtype)[0]
    w_ro2 = _extract_e3nn_linear_per_l(mods["reduce_hidden_to_energy"], dtype)[0].reshape(-1)

    rescale_mod = mods["rescale_atomic_energy"]
    scale_full = rescale_mod.scale.detach().cpu().numpy().reshape(-1)
    shift_full = rescale_mod.shift.detach().cpu().numpy().reshape(-1)
    scale_table = np.ascontiguousarray(scale_full[sel_oh].astype(dtype))
    shift_table = np.ascontiguousarray(shift_full[sel_oh].astype(dtype))

    return {
        "species": active_species,
        "rcut": r_cut,
        "r_on": r_on,
        "bessel_pref": bessel_pref,
        "bessel_coeffs": bessel_coeffs,
        "node_emb_table": node_emb_table,
        "blocks": blocks,
        "w_ro1": w_ro1,
        "w_ro2": w_ro2,
        "scale_table": scale_table,
        "shift_table": shift_table,
    }


def _eval_tp_block(
    tr: typing.Any,
    h_in: dict[int, typing.Any],
    sh: dict[int, typing.Any],
    weights_e: typing.Any,
    paths: list[dict[str, typing.Any]],
    src_idx: typing.Any,
    dst_idx: typing.Any,
    denom: float,
    *,
    n_atoms: int,
    n_edges: int,
    dtype: str,
) -> dict[int, typing.Any]:
    """Evaluate one SevenNet ``IrrepsConvolution`` (``uvu`` TP + scatter_add / denom)."""
    # Gather source node features once per unique l1.
    src_feats: dict[int, typing.Any] = {}
    for l1, feat in h_in.items():
        src_feats[l1] = tr.take(feat, src_idx, axis=0)

    out_parts: dict[int, list[typing.Any]] = {}
    for p in paths:
        l1, l2, l_out = p["l1"], p["l2"], p["l_out"]
        mul = p["mul"]
        w_p = weights_e[:, p["w_start"] : p["w_end"]]  # (E, mul)
        x_e = src_feats[l1]
        y_e = sh[l2]  # (E, 2*l2+1)
        cg_np = p["cg"]  # (2*l1+1, 2*l2+1, 2*l_out+1)

        if l1 == 0 and l2 == 0 and l_out == 0:
            # Scalar x scalar -> scalar: cg is [[ [c] ]]
            c0 = float(cg_np[0, 0, 0])
            msg = (x_e * w_p) * c0  # (E, mul)
        elif l1 == 0:
            # Scalar x l2 -> l_out (= l2): cg[0, m2, mo] is diagonal c * delta(m2, mo).
            # Contract y_e @ cg[0] -> (E, 2*l_out+1), then outer with (x_e * w_p).
            y_proj = tr.matmul(y_e, tr.asarray(cg_np[0], dtype=dtype))  # (E, 2*lo+1)
            xw = x_e * w_p  # (E, mul)
            msg = tr.reshape(y_proj, (n_edges, 2 * l_out + 1, 1)) * tr.reshape(
                xw, (n_edges, 1, mul)
            )  # (E, 2*lo+1, mul)
        elif l2 == 0:
            # l1 x scalar -> l_out (= l1): cg[:, 0, :] is (2*l1+1, 2*lo+1).
            # y_e is constant 1.0, cg[:, 0, :] is diagonal c * I.
            diag_val = float(cg_np[0, 0, 0])
            if np.allclose(cg_np[:, 0, :], diag_val * np.eye(2 * l1 + 1), atol=1e-6):
                msg = x_e * tr.reshape(w_p * diag_val, (n_edges, 1, mul))
            else:
                # General fallback
                c_mat = tr.asarray(cg_np[:, 0, :].T, dtype=dtype)  # (2*lo+1, 2*l1+1)
                # (2*lo+1, 2*l1+1) @ (E, 2*l1+1, mul)
                x_flat = tr.reshape(
                    tr.permute_dims(x_e, (1, 0, 2)), (2 * l1 + 1, n_edges * mul)
                )
                proj = tr.permute_dims(
                    tr.reshape(tr.matmul(c_mat, x_flat), (2 * l_out + 1, n_edges, mul)),
                    (1, 0, 2),
                )
                msg = proj * tr.reshape(w_p, (n_edges, 1, mul))
        else:
            # General (l1 > 0, l2 > 0 -> l_out):
            # Step 1: Contract spherical harmonic y_e (E, d2) with CG (d2, d_out * d1)
            # -> M_e (E, d_out, d1)
            d1 = 2 * l1 + 1
            d2 = 2 * l2 + 1
            do = 2 * l_out + 1
            # cg_np has shape (d1, d2, do) -> transpose to (d2, do, d1) -> (d2, do * d1)
            cg_t = np.ascontiguousarray(
                np.transpose(cg_np, (1, 2, 0)).reshape(d2, do * d1)
            )
            m_e = tr.reshape(
                tr.matmul(y_e, tr.asarray(cg_t, dtype=dtype)), (n_edges, do, d1)
            )
            # Step 2: Batched matmul M_e (E, do, d1) @ x_e (E, d1, mul) -> (E, do, mul)
            prod = tr.matmul(m_e, x_e)
            if l_out == 0:
                msg = tr.reshape(prod, (n_edges, mul)) * w_p  # (E, mul)
            else:
                msg = prod * tr.reshape(w_p, (n_edges, 1, mul))  # (E, do, mul)

        out_parts.setdefault(l_out, []).append(msg)

    inv_denom = 1.0 / float(denom)
    h_out: dict[int, typing.Any] = {}
    for l_out, parts in out_parts.items():
        cat_e = parts[0] if len(parts) == 1 else tr.concat(parts, axis=-1)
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
        h_out[l_out] = acc * inv_denom
    return h_out


def trace_sevennet_weights(
    w: dict[str, typing.Any],
    *,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace extracted pure-NumPy SevenNet weights via ``trace_edge_mlip``."""
    r_cut = float(w["rcut"])
    r_on = float(w["r_on"])
    r_on_sq = r_on * r_on
    r_cut_sq = r_cut * r_cut
    inv_xplor_denom = 1.0 / ((r_cut_sq - r_on_sq) ** 3)
    bessel_pref = float(w["bessel_pref"])
    bessel_coeffs = w["bessel_coeffs"].reshape(1, -1)

    def _sevennet_energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr: typing.Any = g.tracer
        n_a, n_e = g.n_atoms, g.n_edges
        assert g.src_idx is not None

        # SevenNet edge_vec = pos[src_idx] - pos[dst_idx] == g.edge_vec (zero sign flip!).
        vec = g.edge_vec
        r2_col = tr.sum(vec * vec, axis=-1, keepdims=True)
        r_col = tr.sqrt(r2_col + 1e-12)
        inv_r = tr.divide(1.0, r_col)

        # 1. Edge embedding: BesselBasis * XPLORCutoff + SphericalHarmonics(lmax=2)
        bessel = (
            bessel_pref
            * tr.sin(tr.asarray(bessel_coeffs, dtype=edge_dtype) * r_col)
            * inv_r
        )  # (E, 8)
        r2_safe = tr.where(r_col < r_cut, r2_col, r_cut_sq)
        diff = r_cut_sq - r2_safe
        poly = (diff * diff) * (r_cut_sq + 2.0 * r2_safe - 3.0 * r_on_sq) * inv_xplor_denom
        cut = tr.where(r_col < r_on, 1.0, tr.where(r_col < r_cut, poly, 0.0))  # (E, 1)
        edge_emb = bessel * cut  # (E, 8)
        sh = _e3nn_sh_l2(tr, vec)

        # 2. Initial node embedding (onehot -> 128x0e)
        h: dict[int, typing.Any] = {
            0: tr.take(
                tr.asarray(w["node_emb_table"], dtype=edge_dtype), g.dst_type, axis=0
            )
        }

        # 3. 5x NequIP / SevenNet interaction blocks
        for blk in w["blocks"]:
            # Self-connection intro (residual branch)
            sc: dict[int, typing.Any] = {}
            for l_val, w_l in blk["sc_intro"].items():
                sc[l_val] = tr.matmul(h[l_val], tr.asarray(w_l, dtype=edge_dtype))

            # Self-interaction 1
            h1: dict[int, typing.Any] = {}
            for l_val, w_l in blk["si1"].items():
                h1[l_val] = tr.matmul(h[l_val], tr.asarray(w_l, dtype=edge_dtype))

            # Radial weight MLP (8 -> 64 -> 64 -> n_paths)
            rw = edge_emb
            for w_fc, cst in blk["fc_layers"]:
                rw = tr.matmul(rw, tr.asarray(w_fc, dtype=edge_dtype))
                if cst is not None:
                    rw = _norm_silu(tr, rw, cst)

            # Equivariant convolution (uvu TensorProduct + scatter_add / denom)
            h_conv = _eval_tp_block(
                tr,
                h1,
                sh,
                rw,
                blk["paths"],
                g.src_idx,
                g.dst_idx,
                blk["denom"],
                n_atoms=n_a,
                n_edges=n_e,
                dtype=edge_dtype,
            )

            # Self-interaction 2 + Self-connection residual add
            h2: dict[int, typing.Any] = {}
            for l_val, w_l in blk["si2"].items():
                y_l = tr.matmul(h_conv[l_val], tr.asarray(w_l, dtype=edge_dtype))
                if l_val in sc:
                    y_l = y_l + sc[l_val]
                h2[l_val] = y_l

            # EquivariantGate
            s_dim = blk["scalar_out_dim"]
            s_cst = blk["scalar_cst"]
            h_next: dict[int, typing.Any] = {
                0: _norm_silu(tr, h2[0][:, :s_dim], s_cst)
            }
            gate_off = s_dim
            for (mul_g, l_g), g_cst in zip(
                blk["gated_dims"], blk["gate_csts"], strict=True
            ):
                gate_s = _norm_silu(
                    tr, h2[0][:, gate_off : gate_off + mul_g], g_cst
                )  # (N, mul_g)
                h_next[l_g] = h2[l_g] * tr.reshape(gate_s, (n_a, 1, mul_g))
                gate_off += mul_g
            h = h_next

        # 4. Readout: 128x0e -> 64x0e -> 1x0e + SpeciesWiseRescale
        h_hid = tr.matmul(h[0], tr.asarray(w["w_ro1"], dtype=edge_dtype))
        e_scaled = tr.sum(
            h_hid * tr.asarray(w["w_ro2"], dtype=edge_dtype), axis=-1
        )  # (N,)
        scale = tr.take(
            tr.asarray(w["scale_table"], dtype=edge_dtype), g.dst_type, axis=0
        )
        shift = tr.take(
            tr.asarray(w["shift_table"], dtype=edge_dtype), g.dst_type, axis=0
        )
        e_atom = e_scaled * scale + shift
        total_energy = tr.sum(e_atom, axis=0)
        return total_energy, e_atom

    return trace_edge_mlip(
        _sevennet_energy_fn,
        rcut=r_cut,
        species=w["species"],
        architecture="sevennet_0",
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        edge_dtype=edge_dtype,
        include_src_idx=True,
        training_level="SevenNet-0 (11Jul2024)",
    )


def load_and_trace_sevennet(
    ckpt_path: str | Path | None = None,
    species: typing.Sequence[str] | None = None,
    *,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Load SevenNet ``7net-0`` and trace it to dynamic ``(N, E)`` TensorIR."""
    from sevenn.calculator import SevenNetCalculator

    model_arg = str(ckpt_path) if ckpt_path is not None else "7net-0"
    calc = SevenNetCalculator(model=model_arg, device="cpu")
    model = calc.model
    model.eval()

    w = _extract_sevennet_weights(model, species=species, dtype=edge_dtype)
    return trace_sevennet_weights(
        w,
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )


def _build_periodic_edges(
    positions: np.ndarray, cell_diag: np.ndarray, rcut: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build all directed periodic edges r < rcut with ``edge_vec = pos[j] + shift - pos[i]``."""
    n = len(positions)
    edge_vecs: list[np.ndarray] = []
    dst_list: list[int] = []
    src_list: list[int] = []
    shifts = [
        np.array([sx, sy, sz], dtype=np.float64) * cell_diag
        for sx in (-1, 0, 1)
        for sy in (-1, 0, 1)
        for sz in (-1, 0, 1)
    ]
    for i in range(n):
        for j in range(n):
            for sh in shifts:
                if i == j and np.all(sh == 0.0):
                    continue
                dv = positions[j] + sh - positions[i]
                dist = float(np.linalg.norm(dv))
                if dist < rcut:
                    edge_vecs.append(dv)
                    dst_list.append(i)
                    src_list.append(j)
    return (
        np.asarray(edge_vecs, dtype=np.float32),
        np.asarray(dst_list, dtype=np.int64),
        np.asarray(src_list, dtype=np.int64),
    )


def _forces_from_edge_grad(
    edge_grad: np.ndarray,
    dst_idx: np.ndarray,
    src_idx: np.ndarray,
    n_atoms: int,
) -> np.ndarray:
    """Convert ``edge_grad = dE/d(r_j - r_i)`` to atomic forces ``F = -dE/dr``."""
    forces = np.zeros((n_atoms, 3), dtype=np.float64)
    np.add.at(forces, dst_idx, edge_grad)
    np.add.at(forces, src_idx, -edge_grad)
    return forces


def _verify_parity() -> None:
    from ase import Atoms
    from generative_compiler.tensor import execute
    from sevenn.calculator import SevenNetCalculator

    calc = SevenNetCalculator(model="7net-0", device="cpu")
    model = calc.model
    model.eval()

    species = ("O", "H")
    weights = _extract_sevennet_weights(model, species=species, dtype="float32")
    rcut = float(weights["rcut"])

    cases = [
        (
            "3-atom periodic H2O (10A)",
            ["O", "H", "H"],
            np.array(
                [[5.0, 5.0, 5.0], [5.757, 5.586, 5.0], [4.243, 5.586, 5.0]],
                dtype=np.float64,
            ),
            np.array([10.0, 10.0, 10.0]),
        ),
        (
            "6-atom periodic 2xH2O (8A)",
            ["O", "H", "H", "O", "H", "H"],
            np.array(
                [
                    [1.0, 1.0, 1.0],
                    [1.757, 1.586, 1.0],
                    [0.243, 1.586, 1.0],
                    [3.8, 1.2, 1.4],
                    [4.55, 1.75, 1.6],
                    [3.15, 1.85, 1.3],
                ],
                dtype=np.float64,
            ),
            np.array([8.0, 8.0, 8.0]),
        ),
    ]

    for label, syms, pos, cell_diag in cases:
        atoms = Atoms(
            symbols=syms, positions=pos, cell=cell_diag.tolist(), pbc=[True, True, True]
        )
        atoms.calc = calc
        e_ref = float(atoms.get_potential_energy())
        f_ref = np.asarray(atoms.get_forces(), dtype=np.float64)

        ev, dst, src = _build_periodic_edges(pos, cell_diag, rcut)
        dst_type = np.array([species.index(s) for s in syms], dtype=np.int64)
        n_a, n_e = len(syms), len(dst)

        traced, _ = trace_sevennet_weights(
            weights, edge_dtype="float32", trace_n_atoms=n_a, trace_n_edges=n_e
        )
        feeds = {
            **traced.weight_feeds,
            "edge_vec": ev,
            "dst_idx": dst,
            "src_idx": src,
            "dst_type": dst_type,
            "dst_type_e": dst_type[dst],
            "src_type_e": dst_type[src],
            traced.seed_input_name: np.array(1.0, dtype=np.float32),
        }
        res = execute(traced.program, feeds, max_bytes=1024**3)
        e_ir = float(res.outputs["energy"])
        f_ir = _forces_from_edge_grad(
            np.asarray(res.outputs["edge_grad"], dtype=np.float64), dst, src, n_a
        )
        de = abs(e_ir - e_ref)
        f_rmse = float(np.sqrt(np.mean((f_ir - f_ref) ** 2)))
        f_max = float(np.max(np.abs(f_ir - f_ref)))
        print(
            f"[SevenNet-0] {label} (N={n_a}, E={n_e}): "
            f"E_ref={e_ref:.6f}, E_ir={e_ir:.6f}, |dE|={de:.2e} eV, "
            f"F_RMSE={f_rmse:.2e}, F_max_err={f_max:.2e} eV/A"
        )
        assert de < 1e-4 and f_rmse < 1e-4

    # Validate CUDA bundle runtime input/output contract with default prime extents (17, 29)
    traced_def, spec_def = trace_sevennet_weights(weights, edge_dtype="float32")
    input_names = {
        nd.attrs["name"] for nd in traced_def.program.nodes if nd.op == "input"
    }
    runtime_inputs = input_names - set(traced_def.weight_feeds.keys()) - {"bar_energy"}
    output_names = set(traced_def.program.outputs)
    print(
        f"[SevenNet-0 CUDA contract] runtime_inputs={sorted(runtime_inputs)}, "
        f"outputs={sorted(output_names)}, weights={len(traced_def.weight_feeds)}, "
        f"spec={spec_def}"
    )


if __name__ == "__main__":
    _verify_parity()
