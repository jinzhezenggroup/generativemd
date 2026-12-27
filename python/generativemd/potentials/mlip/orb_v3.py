"""Pure Array-API TensorIR frontend for Orb-v3 (``orb_v3_conservative_inf_omat``).

Extracts all weights from ``ConservativeForcefieldRegressor(MoleculeGNS)`` into
pure NumPy arrays and traces the complete conservative forward graph through
``generative_compiler.mlip.spec.trace_edge_mlip(..., include_src_idx=True)`` into
dynamic ``(N, E)`` TensorIR, ready for ``compile_mlip_cuda_bundle``.

Edge convention alignment with ``cuda_export.py`` (``fill_generic_edges_kernel``):
- ``cuda_export.py`` provides ``edge_vec = pos[src_idx] - pos[dst_idx]`` with
  ``i = dst_idx``, ``j = src_idx``.
- ``orb_models`` defines ``vectors = pos[receivers] - pos[senders] + shifts``.
- Therefore we bind ``senders = g.dst_idx``, ``receivers = g.src_idx``, and
  ``vectors = g.edge_vec`` with zero sign flip.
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

# PyTorch nn.RMSNorm(..., eps=None) defaults to torch.finfo(float32).eps.
_RMSNORM_EPS_F32 = float(np.finfo(np.float32).eps)
_RMSNORM_EPS_F64 = float(np.finfo(np.float64).eps)


def _silu(tr: typing.Any, x: typing.Any) -> typing.Any:
    """Overflow-free smooth SiLU via algebraic tanh identity."""
    return x * (0.5 * (1.0 + tr.tanh(0.5 * x)))


def _sigmoid(tr: typing.Any, x: typing.Any) -> typing.Any:
    """Overflow-free smooth sigmoid via algebraic tanh identity."""
    return 0.5 * (1.0 + tr.tanh(0.5 * x))


def _rms_norm(
    tr: typing.Any, x: typing.Any, weight: typing.Any, dim: int, eps: float
) -> typing.Any:
    """Exact PyTorch ``nn.RMSNorm(dim, eps=finfo.eps, elementwise_affine=True)``."""
    mean_sq = tr.sum(x * x, axis=-1, keepdims=True) * (1.0 / float(dim))
    inv_rms = tr.divide(1.0, tr.sqrt(mean_sq + eps))
    return x * inv_rms * weight


def _orb_mlp_rms(
    tr: typing.Any,
    x: typing.Any,
    layers: list[tuple[np.ndarray, np.ndarray]],
    norm_w: np.ndarray,
    *,
    dtype: str,
    eps: float,
) -> typing.Any:
    """Evaluate Orb's ``Sequential(mlp=(Linear+SiLU)*k + Linear, layer_norm=RMSNorm)``."""
    h = x
    n_layers = len(layers)
    for idx, (w_t, b) in enumerate(layers):
        h = tr.matmul(h, tr.asarray(w_t, dtype=dtype)) + tr.asarray(b, dtype=dtype)
        if idx < n_layers - 1:
            h = _silu(tr, h)
    out_dim = int(norm_w.shape[0])
    return _rms_norm(tr, h, tr.asarray(norm_w, dtype=dtype), out_dim, eps)


def _orb_spherical_harmonics_l3(tr: typing.Any, u: typing.Any) -> typing.Any:
    """Exact ``orb_models.forcefield.angular.SphericalHarmonics(lmax=3, component)``."""
    x = u[:, 0:1]
    y = u[:, 1:2]
    z = u[:, 2:3]

    sh_0_0 = tr.pow(x, 0)

    s3 = math.sqrt(3.0)
    sh_1_0 = s3 * x
    sh_1_1 = s3 * y
    sh_1_2 = s3 * z

    y2 = y * y
    x2 = x * x
    z2 = z * z
    x2z2 = x2 + z2

    raw_2_0 = s3 * x * z
    raw_2_1 = s3 * x * y
    raw_2_2 = y2 - 0.5 * x2z2
    raw_2_3 = s3 * y * z
    raw_2_4 = (0.5 * s3) * (z2 - x2)

    s5 = math.sqrt(5.0)
    sh_2_0 = s5 * raw_2_0
    sh_2_1 = s5 * raw_2_1
    sh_2_2 = s5 * raw_2_2
    sh_2_3 = s5 * raw_2_3
    sh_2_4 = s5 * raw_2_4

    s7 = math.sqrt(7.0)
    c_3_0 = s7 * math.sqrt(5.0 / 6.0)
    c_3_1 = s7 * math.sqrt(5.0)
    c_3_2 = s7 * math.sqrt(3.0 / 8.0)
    c_3_3 = s7 * 0.5

    sh_3_0 = c_3_0 * (raw_2_0 * z + raw_2_4 * x)
    sh_3_1 = c_3_1 * raw_2_0 * y
    sh_3_2 = c_3_2 * (4.0 * y2 - x2z2) * x
    sh_3_3 = c_3_3 * y * (2.0 * y2 - 3.0 * x2z2)
    sh_3_4 = c_3_2 * z * (4.0 * y2 - x2z2)
    sh_3_5 = c_3_1 * raw_2_4 * y
    sh_3_6 = c_3_0 * (raw_2_4 * z - raw_2_0 * x)

    return tr.concat(
        [
            sh_0_0,
            sh_1_0,
            sh_1_1,
            sh_1_2,
            sh_2_0,
            sh_2_1,
            sh_2_2,
            sh_2_3,
            sh_2_4,
            sh_3_0,
            sh_3_1,
            sh_3_2,
            sh_3_3,
            sh_3_4,
            sh_3_5,
            sh_3_6,
        ],
        axis=-1,
    )


def _extract_mlp_layers(mlp_mod: typing.Any, dtype: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract ``[(W.T, b), ...]`` from an Orb ``build_mlp`` Sequential module."""
    import torch

    layers: list[tuple[np.ndarray, np.ndarray]] = []
    for sub in mlp_mod.children():
        if isinstance(sub, torch.nn.Linear):
            w_t = np.ascontiguousarray(
                sub.weight.detach().cpu().numpy().T.astype(dtype)
            )
            b = np.ascontiguousarray(sub.bias.detach().cpu().numpy().astype(dtype))
            layers.append((w_t, b))
    return layers


def _extract_orb_v3_weights(
    orbff: typing.Any,
    *,
    species: typing.Sequence[str] | None = None,
    dtype: str = "float32",
) -> dict[str, typing.Any]:
    """Extract all parameters of ``orb_v3_conservative_inf_omat`` into pure NumPy arrays."""
    model = orbff.model
    energy_head = orbff.heads["energy"]

    if species is None:
        # Z = 1..117 (valid for both LinearReferenceEnergy[118] and covalent_radii[Z+1]).
        active_species = tuple(ase.data.chemical_symbols[1:118])
    else:
        active_species = tuple(species)
    z_arr = np.array([ase.data.atomic_numbers[s] for s in active_species], dtype=np.int64)

    atom_emb_full = model.atom_emb.embeddings.weight.detach().cpu().numpy()
    atom_emb_table = np.ascontiguousarray(atom_emb_full[z_arr].astype(dtype))

    ref_full = energy_head.reference.linear.weight.detach().cpu().numpy().reshape(-1)
    ref_energy_table = np.ascontiguousarray(ref_full[z_arr].astype(dtype))

    r_max = float(model.rbf_transform.r_max.item())
    bessel_weights = np.ascontiguousarray(
        model.rbf_transform.bessel_weights.detach().cpu().numpy().astype(dtype)
    )
    bessel_prefactor = float(model.rbf_transform.prefactor.item())

    enc_node_layers = _extract_mlp_layers(model._encoder._node_fn.mlp, dtype)
    enc_node_norm = np.ascontiguousarray(
        model._encoder._node_fn.layer_norm.weight.detach().cpu().numpy().astype(dtype)
    )
    enc_edge_layers = _extract_mlp_layers(model._encoder._edge_fn.mlp, dtype)
    enc_edge_norm = np.ascontiguousarray(
        model._encoder._edge_fn.layer_norm.weight.detach().cpu().numpy().astype(dtype)
    )

    gnn_layers: list[dict[str, typing.Any]] = []
    for gnn in model.gnn_stacks:
        assert gnn._attention_gate == "sigmoid", f"unsupported gate {gnn._attention_gate!r}"
        assert gnn._distance_cutoff is True
        assert gnn.conditioning_type == ("none", "none")
        gnn_layers.append(
            {
                "recv_attn_w": np.ascontiguousarray(
                    gnn._receive_attn.weight.detach().cpu().numpy().T.astype(dtype)
                ),
                "recv_attn_b": np.ascontiguousarray(
                    gnn._receive_attn.bias.detach().cpu().numpy().astype(dtype)
                ),
                "send_attn_w": np.ascontiguousarray(
                    gnn._send_attn.weight.detach().cpu().numpy().T.astype(dtype)
                ),
                "send_attn_b": np.ascontiguousarray(
                    gnn._send_attn.bias.detach().cpu().numpy().astype(dtype)
                ),
                "edge_mlp": _extract_mlp_layers(gnn._edge_mlp.mlp, dtype),
                "edge_norm": np.ascontiguousarray(
                    gnn._edge_mlp.layer_norm.weight.detach().cpu().numpy().astype(dtype)
                ),
                "node_mlp": _extract_mlp_layers(gnn._node_mlp.mlp, dtype),
                "node_norm": np.ascontiguousarray(
                    gnn._node_mlp.layer_norm.weight.detach().cpu().numpy().astype(dtype)
                ),
            }
        )

    head_mlp = _extract_mlp_layers(energy_head.mlp, dtype)
    norm_mean = float(energy_head.normalizer.bn.running_mean.item())
    norm_std = float(math.sqrt(float(energy_head.normalizer.bn.running_var.item())))

    zbl_info: dict[str, typing.Any] | None = None
    if bool(getattr(orbff, "pair_repulsion", False)):
        zbl = orbff.pair_repulsion_fn
        # Preserve orb-models exact ZBL indexing: Z_u = atomic_number + 1.
        z_plus1 = z_arr + 1
        cov_radii_full = zbl.covalent_radii.detach().cpu().numpy()
        zbl_info = {
            "z_table": np.ascontiguousarray(z_plus1.astype(dtype)),
            "rcov_table": np.ascontiguousarray(cov_radii_full[z_plus1].astype(dtype)),
            "c": np.ascontiguousarray(zbl.c.detach().cpu().numpy().reshape(1, -1).astype(dtype)),
            "d": np.ascontiguousarray(zbl.d.detach().cpu().numpy().reshape(1, -1).astype(dtype)),
            "p": int(zbl.p.item()),
            "a_exp": float(zbl.a_exp.item()),
            "a_prefactor": float(zbl.a_prefactor.item()),
            "node_aggregation": str(zbl.node_aggregation),
        }

    return {
        "species": active_species,
        "rcut": r_max,
        "atom_emb_table": atom_emb_table,
        "ref_energy_table": ref_energy_table,
        "bessel_weights": bessel_weights,
        "bessel_prefactor": bessel_prefactor,
        "enc_node_layers": enc_node_layers,
        "enc_node_norm": enc_node_norm,
        "enc_edge_layers": enc_edge_layers,
        "enc_edge_norm": enc_edge_norm,
        "gnn_layers": gnn_layers,
        "head_mlp": head_mlp,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "atom_avg": bool(energy_head.atom_avg),
        "node_aggregation": str(energy_head.node_aggregation),
        "zbl": zbl_info,
    }


def load_and_trace_orb_v3(
    ckpt_path: str | Path | None = None,
    species: typing.Sequence[str] | None = None,
    *,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Load ``orb_v3_conservative_inf_omat`` and trace it to dynamic ``(N, E)`` TensorIR.

    Parameters
    ----------
    ckpt_path
        Optional path to ``orb-v3-conservative-inf-omat-20250404.ckpt``. When
        ``None``, uses ``orb_models.forcefield.pretrained.orb_v3_conservative_inf_omat``.
    species
        Optional ordered subset of element symbols (e.g. ``("O", "H")``).
        Defaults to Z = 1..117.
    edge_dtype
        Trace floating-point dtype (``"float32"`` matches native Orb-v3).
    trace_n_atoms, trace_n_edges
        Prime concrete extents promoted to symbolic axes ``(N, E)``.
    """
    from orb_models.forcefield import pretrained

    kwargs: dict[str, typing.Any] = {
        "device": "cpu",
        "precision": "float32-highest",
        "compile": False,
    }
    if ckpt_path is not None:
        kwargs["weights_path"] = str(ckpt_path)
    orbff = pretrained.orb_v3_conservative_inf_omat(**kwargs)
    orbff.eval()

    w = _extract_orb_v3_weights(orbff, species=species, dtype=edge_dtype)
    return trace_orb_v3_weights(
        w,
        edge_dtype=edge_dtype,
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
    )


def trace_orb_v3_weights(
    w: dict[str, typing.Any],
    *,
    edge_dtype: str = "float32",
    trace_n_atoms: int = 17,
    trace_n_edges: int = 29,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace extracted pure-NumPy Orb-v3 weights via ``trace_edge_mlip``."""
    r_max = float(w["rcut"])
    inv_rmax = 1.0 / r_max
    bessel_w = w["bessel_weights"].reshape(1, -1)
    bessel_pref = float(w["bessel_prefactor"])
    n_rbf = int(bessel_w.shape[1])
    eps = _RMSNORM_EPS_F32 if edge_dtype == "float32" else _RMSNORM_EPS_F64
    latent_dim = int(w["atom_emb_table"].shape[1])
    zbl = w["zbl"]

    def _orb_energy_fn(g: EdgeGraphInputs) -> tuple[typing.Any, typing.Any]:
        tr: typing.Any = g.tracer
        n_a, n_e = g.n_atoms, g.n_edges
        assert g.src_idx is not None

        # Alignment with cuda_export.py:
        # edge_vec = pos[src_idx] - pos[dst_idx] == pos[receivers] - pos[senders]
        senders = g.dst_idx
        receivers = g.src_idx
        senders_type = g.dst_type_e
        receivers_type = g.src_type_e
        vec = g.edge_vec

        r2 = tr.sum(vec * vec, axis=-1, keepdims=True)
        r_col = tr.sqrt(r2 + 1e-12)
        inv_r = tr.divide(1.0, r_col)
        u_vec = vec * inv_r

        # 1. Edge featurization: BesselBasis(8) x SphericalHarmonics(lmax=3, 16) * poly4 cutoff
        rbfs = bessel_pref * tr.sin(tr.asarray(bessel_w, dtype=edge_dtype) * r_col) * inv_r
        ang = _orb_spherical_harmonics_l3(tr, u_vec)  # (E, 16)

        # Degree-4 polynomial cutoff: 1 - 15 u^4 + 24 u^5 - 10 u^6 for r < r_max
        u_r = r_col * inv_rmax
        u_r_safe = tr.where(r_col < r_max, u_r, 0.0)
        u2 = u_r_safe * u_r_safe
        u4 = u2 * u2
        env = 1.0 - 15.0 * u4 + 24.0 * (u4 * u_r_safe) - 10.0 * (u4 * u2)
        cutoff = tr.where(r_col < r_max, env, 0.0)  # (E, 1)

        outer = tr.reshape(rbfs, (n_e, n_rbf, 1)) * tr.reshape(ang, (n_e, 1, 16))
        edge_in = cutoff * tr.reshape(outer, (n_e, n_rbf * 16))

        # 2. Node featurization
        node_in = tr.take(
            tr.asarray(w["atom_emb_table"], dtype=edge_dtype), g.dst_type, axis=0
        )

        # 3. Encoder
        nodes = _orb_mlp_rms(
            tr, node_in, w["enc_node_layers"], w["enc_node_norm"], dtype=edge_dtype, eps=eps
        )
        edges = _orb_mlp_rms(
            tr, edge_in, w["enc_edge_layers"], w["enc_edge_norm"], dtype=edge_dtype, eps=eps
        )

        # 4. 5x AttentionInteractionNetwork
        for layer in w["gnn_layers"]:
            recv_logit = tr.matmul(
                edges, tr.asarray(layer["recv_attn_w"], dtype=edge_dtype)
            ) + tr.asarray(layer["recv_attn_b"], dtype=edge_dtype)
            send_logit = tr.matmul(
                edges, tr.asarray(layer["send_attn_w"], dtype=edge_dtype)
            ) + tr.asarray(layer["send_attn_b"], dtype=edge_dtype)

            receive_attn = _sigmoid(tr, recv_logit) * cutoff
            send_attn = _sigmoid(tr, send_logit) * cutoff

            sent_node = tr.take(nodes, senders, axis=0)
            recv_node = tr.take(nodes, receivers, axis=0)
            edge_cat = tr.concat([edges, sent_node, recv_node], axis=-1)
            updated_edges = _orb_mlp_rms(
                tr, edge_cat, layer["edge_mlp"], layer["edge_norm"], dtype=edge_dtype, eps=eps
            )

            sent_agg = tr.scatter_add(
                tr.zeros((n_a, latent_dim), dtype=edge_dtype),
                senders,
                updated_edges * send_attn,
                axis=0,
            )
            recv_agg = tr.scatter_add(
                tr.zeros((n_a, latent_dim), dtype=edge_dtype),
                receivers,
                updated_edges * receive_attn,
                axis=0,
            )
            node_cat = tr.concat([nodes, recv_agg, sent_agg], axis=-1)
            updated_nodes = _orb_mlp_rms(
                tr, node_cat, layer["node_mlp"], layer["node_norm"], dtype=edge_dtype, eps=eps
            )

            nodes = nodes + updated_nodes
            edges = edges + updated_edges

        # 5. EnergyHead (mean over nodes -> 2-layer MLP -> normalizer.inverse * N + ref)
        if w["node_aggregation"] == "mean":
            pooled = tr.mean(nodes, axis=0)
        else:
            pooled = tr.sum(nodes, axis=0)

        h = tr.reshape(pooled, (1, latent_dim))
        head_layers = w["head_mlp"]
        for idx, (w_t, b) in enumerate(head_layers):
            h = tr.matmul(h, tr.asarray(w_t, dtype=edge_dtype)) + tr.asarray(
                b, dtype=edge_dtype
            )
            if idx < len(head_layers) - 1:
                h = _silu(tr, h)
        pred_scalar = tr.reshape(h, ())
        pred_denorm = pred_scalar * float(w["norm_std"]) + float(w["norm_mean"])

        # Derive dynamic runtime N vector of ones from `nodes` so symbolic axis N
        # propagates cleanly into both total energy and per-atom energy.
        ones_n = tr.stop_gradient(nodes[:, 0] * 0.0) + 1.0
        n_1d = tr.reshape(tr.stop_gradient(tr.sum(ones_n, axis=0)), (1,))
        inv_n_1d = tr.stop_gradient(
            tr.divide(tr.ones((1,), dtype=edge_dtype), n_1d)
        )
        e_ref_atom = tr.take(
            tr.asarray(w["ref_energy_table"], dtype=edge_dtype), g.dst_type, axis=0
        )
        if w["atom_avg"]:
            e_atom = e_ref_atom + pred_denorm * ones_n
        else:
            e_atom = e_ref_atom + (pred_denorm * inv_n_1d) * ones_n

        # 6. ZBL pair repulsion (if enabled)
        if zbl is not None:
            z_u = tr.take(
                tr.asarray(zbl["z_table"], dtype=edge_dtype), senders_type, axis=0
            )
            z_v = tr.take(
                tr.asarray(zbl["z_table"], dtype=edge_dtype), receivers_type, axis=0
            )
            r_1d = tr.reshape(r_col, (n_e,))
            a_exp = float(zbl["a_exp"])
            a_num = float(zbl["a_prefactor"]) * 0.529
            a_screen = tr.divide(a_num, tr.pow(z_u, a_exp) + tr.pow(z_v, a_exp))
            r_over_a = tr.reshape(tr.divide(r_1d, a_screen), (n_e, 1))

            d_t = tr.asarray(zbl["d"], dtype=edge_dtype)
            c_t = tr.asarray(zbl["c"], dtype=edge_dtype)
            # Clamp exponent argument at -80 to keep FP32 exp and AD strictly finite.
            exp_arg = tr.maximum(-d_t * r_over_a, -80.0)
            phi = tr.sum(c_t * tr.exp(exp_arg), axis=-1)
            v_raw = (14.3996 * z_u * z_v * phi) * tr.reshape(inv_r, (n_e,))

            rcov_u = tr.take(
                tr.asarray(zbl["rcov_table"], dtype=edge_dtype), senders_type, axis=0
            )
            rcov_v = tr.take(
                tr.asarray(zbl["rcov_table"], dtype=edge_dtype), receivers_type, axis=0
            )
            r_max_zbl = rcov_u + rcov_v
            in_zbl = r_1d < r_max_zbl
            ratio_zbl = tr.where(in_zbl, tr.divide(r_1d, r_max_zbl), 0.0)
            p = int(zbl["p"])
            c0 = (p + 1.0) * (p + 2.0) / 2.0
            c1 = float(p * (p + 2.0))
            c2 = p * (p + 1.0) / 2.0
            rp = tr.pow(ratio_zbl, p)
            env_zbl = tr.where(
                in_zbl,
                1.0 - c0 * rp + c1 * (rp * ratio_zbl) - c2 * (rp * ratio_zbl * ratio_zbl),
                0.0,
            )
            v_edges = 0.5 * v_raw * env_zbl
            v_zbl_node = tr.scatter_add(
                tr.zeros((n_a,), dtype=edge_dtype), senders, v_edges, axis=0
            )
            if zbl["node_aggregation"] == "mean":
                e_atom = e_atom + v_zbl_node * inv_n_1d
            else:
                e_atom = e_atom + v_zbl_node

        total_energy = tr.sum(e_atom, axis=0)
        return total_energy, e_atom

    return trace_edge_mlip(
        _orb_energy_fn,
        rcut=r_max,
        species=w["species"],
        architecture="orb_v3_conservative_inf_omat",
        trace_n_atoms=trace_n_atoms,
        trace_n_edges=trace_n_edges,
        edge_dtype=edge_dtype,
        include_src_idx=True,
        training_level="Orb-v3 Conservative Inf OMAT",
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
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.calculator import ORBCalculator

    orbff = pretrained.orb_v3_conservative_inf_omat(
        device="cpu", precision="float32-highest", compile=False
    )
    orbff.eval()
    calc = ORBCalculator(orbff, device="cpu")

    species = ("O", "H")
    weights = _extract_orb_v3_weights(orbff, species=species, dtype="float32")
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
        (
            "3-atom compressed H2O (active ZBL, r_OH=0.55A)",
            ["O", "H", "H"],
            np.array(
                [[5.0, 5.0, 5.0], [5.44, 5.33, 5.0], [4.56, 5.33, 5.0]],
                dtype=np.float64,
            ),
            np.array([10.0, 10.0, 10.0]),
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

        traced, _ = trace_orb_v3_weights(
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
        res = execute(traced.program, feeds, max_bytes=2 * 1024**3)
        e_ir = float(res.outputs["energy"])
        f_ir = _forces_from_edge_grad(
            np.asarray(res.outputs["edge_grad"], dtype=np.float64), dst, src, n_a
        )
        de = abs(e_ir - e_ref)
        f_rmse = float(np.sqrt(np.mean((f_ir - f_ref) ** 2)))
        f_max = float(np.max(np.abs(f_ir - f_ref)))
        f_rms_ref = float(np.sqrt(np.mean(f_ref**2)))
        f_rel = f_rmse / max(f_rms_ref, 1.0)
        print(
            f"[Orb-v3] {label} (N={n_a}, E={n_e}): "
            f"E_ref={e_ref:.6f}, E_ir={e_ir:.6f}, |dE|={de:.2e} eV, "
            f"F_RMSE={f_rmse:.2e} (rel={f_rel:.2e}), F_max_err={f_max:.2e} eV/A"
        )
        assert de < 1e-4 and (f_rmse < 1e-4 or f_rel < 1e-5)

    # Validate CUDA bundle runtime input/output contract with default prime extents (17, 29)
    traced_def, spec_def = trace_orb_v3_weights(weights, edge_dtype="float32")
    input_names = {
        nd.attrs["name"] for nd in traced_def.program.nodes if nd.op == "input"
    }
    runtime_inputs = input_names - set(traced_def.weight_feeds.keys()) - {"bar_energy"}
    output_names = set(traced_def.program.outputs)
    print(
        f"[Orb-v3 CUDA contract] runtime_inputs={sorted(runtime_inputs)}, "
        f"outputs={sorted(output_names)}, weights={len(traced_def.weight_feeds)}, "
        f"spec={spec_def}"
    )


if __name__ == "__main__":
    _verify_parity()
