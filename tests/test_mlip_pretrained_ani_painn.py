"""Exact numerical parity tests for pretrained TorchANI and SchNetPack/PyTorch PaiNN loaders.

Verifies energy parity (``|ΔE| < 1e-5 eV/atom``) and force parity (``F_RMSE < 1e-4 eV/Å``)
through the full GenerativeQC TensorIR tracer and reverse-mode AD executor:

1. **TorchANI pretrained presets & checkpoints**:
   - ``ANI-2x`` full 8-model ensemble on a 10-atom molecule covering all 7 species
     (``H, C, N, O, S, F, Cl``).
   - ``ANI-2x`` full 8-model ensemble with exact species subsetting on glycine + water
     (``H, C, N, O``).
   - ``ANI-2x`` single member (``model_index=0``) loaded from a saved ``.pt`` state_dict
     and from a lossless ``.npz`` archive.
   - ``ANI-1x`` and ``ANI-1ccx`` full 8-model ensembles on glycine + water.
   - Standalone synthetic TorchANI 2.x and 1.x ``.pt`` state_dict parity (runs without
     requiring ``torchani`` installed).
2. **SchNetPack & raw PyTorch PaiNN checkpoints**:
   - SchNetPack ``NeuralNetworkPotential(PaiNN)`` with ``BesselRBF`` + ``CosineCutoff`` +
     ``silu`` + ``AddOffsets(add_mean=True, add_atomrefs=True)`` loaded from:
     (a) live module, (b) saved ``.pt`` module, and (c) PyTorch Lightning ``AtomisticTask``
     ``.ckpt`` checkpoint.
   - SchNetPack ``PaiNN`` with ``GaussianRBF`` + ``MollifierCutoff`` +
     ``shifted_softplus`` + ``shared_filters=True`` + ``shared_interactions=True`` +
     3-layer ``Atomwise`` readout.
   - Standalone raw PyTorch ``state_dict`` (SchNetPack layout & flat GenerativeMD layout)
     verified against a pure-PyTorch PaiNN oracle (runs without ``schnetpack`` installed).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from generativemd.potentials.mlip import save_mlip_params_npz
from generativemd.potentials.mlip.ani import (
    HARTREE_TO_EV,
    load_and_trace_ani,
    load_torchani_preset,
)
from generativemd.potentials.mlip.painn import load_and_trace_painn, make_painn_preset

torch = pytest.importorskip("torch")
gqc_exec = pytest.importorskip("generativeqc_compiler.tensor")
execute = gqc_exec.execute

_Z_MAP: dict[str, int] = {"H": 1, "C": 6, "N": 7, "O": 8, "S": 16, "F": 9, "Cl": 17}

# Multi-species organic test molecule 1: glycine (C2H5NO2) + water (H2O), 13 atoms (H, C, N, O).
_SYM_GLYCINE_WATER: tuple[str, ...] = (
    "N",
    "C",
    "C",
    "O",
    "O",
    "H",
    "H",
    "H",
    "H",
    "H",
    "O",
    "H",
    "H",
)
_POS_GLYCINE_WATER = np.array(
    [
        [-1.40, 0.10, 0.00],
        [-0.10, -0.55, 0.10],
        [1.05, 0.42, -0.02],
        [0.90, 1.62, -0.20],
        [2.25, -0.15, 0.08],
        [-1.45, 0.70, 0.82],
        [-2.15, -0.58, 0.02],
        [-0.02, -1.25, -0.74],
        [-0.05, -1.12, 1.03],
        [2.95, 0.52, 0.00],
        [-3.10, 1.65, 0.20],
        [-2.50, 1.10, -0.35],
        [-3.85, 1.10, 0.40],
    ],
    dtype=np.float64,
)

# Multi-species organic test molecule 2: covers ALL 7 ANI-2x species (H, C, N, O, S, F, Cl).
_SYM_ALL7: tuple[str, ...] = ("C", "C", "N", "O", "S", "F", "Cl", "H", "H", "H")
_POS_ALL7 = np.array(
    [
        [0.00, 0.00, 0.00],
        [1.52, 0.05, -0.10],
        [-0.65, 1.28, 0.25],
        [2.15, 1.12, -0.45],
        [-0.50, -1.35, -1.05],
        [2.05, -1.08, -0.60],
        [-0.45, -0.35, 1.68],
        [-0.25, 2.05, -0.25],
        [-1.65, 1.22, 0.10],
        [1.85, -0.02, 0.94],
    ],
    dtype=np.float64,
)

# Ethanol + water (12 atoms: C, H, O) for PaiNN benchmarks.
_SYM_ETHANOL_WATER: tuple[str, ...] = (
    "C",
    "C",
    "O",
    "H",
    "H",
    "H",
    "H",
    "H",
    "H",
    "O",
    "H",
    "H",
)
_POS_ETHANOL_WATER = np.array(
    [
        [0.00, 0.00, 0.00],
        [1.52, 0.05, 0.00],
        [2.08, 1.34, 0.12],
        [-0.38, -0.52, 0.88],
        [-0.38, -0.48, -0.90],
        [-0.36, 1.03, -0.04],
        [1.90, -0.45, 0.89],
        [1.90, -0.42, -0.90],
        [3.04, 1.29, 0.15],
        [3.85, 2.60, -0.35],
        [3.22, 2.15, -0.92],
        [4.55, 2.02, -0.05],
    ],
    dtype=np.float64,
)


def _build_edges(
    pos: np.ndarray, types: np.ndarray, rcut: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(pos)
    ev, dst, src, dte, ste = [], [], [], [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = pos[j] - pos[i]
            if float(np.linalg.norm(d)) < rcut:
                ev.append(d)
                dst.append(i)
                src.append(j)
                dte.append(types[i])
                ste.append(types[j])
    return (
        np.asarray(ev, dtype=np.float64),
        np.asarray(dst, dtype=np.int64),
        np.asarray(src, dtype=np.int64),
        np.asarray(dte, dtype=np.int64),
        np.asarray(ste, dtype=np.int64),
    )


def _eval_traced(
    traced,
    pos: np.ndarray,
    types: np.ndarray,
    rcut: float,
    *,
    need_src: bool,
    max_bytes: int = 2 * 1024 * 1024 * 1024,
) -> tuple[float, np.ndarray]:
    ev, dst, src, dte, ste = _build_edges(pos, types, rcut)
    feeds = dict(traced.weight_feeds)
    feeds.update(
        {
            "edge_vec": ev,
            "dst_idx": dst,
            "dst_type": types.astype(np.int64),
            "dst_type_e": dte,
            "src_type_e": ste,
            "bar_energy": np.array(1.0, dtype=np.float64),
        }
    )
    if need_src:
        feeds["src_idx"] = src
    res = execute(traced.program, feeds, max_bytes=max_bytes)
    out = res.outputs if hasattr(res, "outputs") else res
    e = float(np.asarray(out["energy"]).reshape(-1)[0])
    eg = np.asarray(out["edge_grad"], dtype=np.float64)
    f = np.zeros_like(pos)
    np.add.at(f, dst, eg)
    np.add.at(f, src, -eg)
    return e, f


def _torchani_oracle(
    model, symbols: tuple[str, ...], pos: np.ndarray
) -> tuple[float, np.ndarray]:
    model_f64 = model.double()
    z_t = torch.tensor([[_Z_MAP[s] for s in symbols]], dtype=torch.long)
    c_t = torch.tensor(pos[None, :, :], dtype=torch.float64, requires_grad=True)
    out = model_f64((z_t, c_t))
    e_ev = float(out.energies.item()) * HARTREE_TO_EV
    f_ev = (
        -torch.autograd.grad(out.energies.sum(), c_t)[0].detach().cpu().numpy()[0]
        * HARTREE_TO_EV
    )
    return e_ev, f_ev


def _pure_torch_ani_oracle(
    sd: dict[str, torch.Tensor],
    species: tuple[str, ...],
    rcut_r: float,
    rcut_a: float,
    pos: np.ndarray,
    types: np.ndarray,
    *,
    legacy_1x: bool = False,
) -> tuple[float, np.ndarray]:
    """Exact triple-loop PyTorch ANI oracle (independent of torchani package)."""
    P = len(species)
    N = len(pos)
    if legacy_1x:
        eta_r = float(sd["aev_computer.EtaR"].item())
        shf_r = sd["aev_computer.ShfR"].double().view(-1)
        eta_a = float(sd["aev_computer.EtaA"].item())
        zeta = float(sd["aev_computer.Zeta"].item())
        shf_a = sd["aev_computer.ShfA"].double().view(-1)
        shf_z = sd["aev_computer.ShfZ"].double().view(-1)
    else:
        eta_r = float(sd["potentials.nnp.aev_computer.radial.eta"].item())
        shf_r = sd["potentials.nnp.aev_computer.radial.shifts"].double().view(-1)
        eta_a = float(sd["potentials.nnp.aev_computer.angular.eta"].item())
        zeta = float(sd["potentials.nnp.aev_computer.angular.zeta"].item())
        shf_a = sd["potentials.nnp.aev_computer.angular.shifts"].double().view(-1)
        shf_z = sd["potentials.nnp.aev_computer.angular.sections"].double().view(-1)
    sae = sd["energy_shifter.self_energies"].double().view(-1)

    c_t = torch.tensor(pos, dtype=torch.float64, requires_grad=True)
    triu_map = {}
    p_idx = 0
    for a in range(P):
        for b in range(a, P):
            triu_map[(a, b)] = p_idx
            triu_map[(b, a)] = p_idx
            p_idx += 1
    n_pairs = P * (P + 1) // 2

    aevs = []
    for i in range(N):
        rad = torch.zeros((P, len(shf_r)), dtype=torch.float64)
        ang = torch.zeros((n_pairs, len(shf_a), len(shf_z)), dtype=torch.float64)
        nbrs_a = []
        for j in range(N):
            if i == j:
                continue
            vec = c_t[j] - c_t[i]
            rij = torch.linalg.norm(vec)
            if float(rij.item()) < rcut_r:
                fc_r = 0.5 * torch.cos(rij * (math.pi / rcut_r)) + 0.5
                rad[types[j]] = (
                    rad[types[j]] + 0.25 * torch.exp(-eta_r * (rij - shf_r) ** 2) * fc_r
                )
            if float(rij.item()) < rcut_a:
                nbrs_a.append((j, vec, rij))
        for a_i in range(len(nbrs_a)):
            j, vj, rj = nbrs_a[a_i]
            fc_j = 0.5 * torch.cos(rj * (math.pi / rcut_a)) + 0.5
            for b_i in range(a_i + 1, len(nbrs_a)):
                k, vk, rk = nbrs_a[b_i]
                fc_k = 0.5 * torch.cos(rk * (math.pi / rcut_a)) + 0.5
                cos_t = torch.dot(vj, vk) / (rj * rk)
                theta = torch.acos(0.95 * cos_t)
                g_ang = 2.0 * (0.5 * (1.0 + torch.cos(theta - shf_z))) ** zeta
                g_rad = torch.exp(-eta_a * (0.5 * (rj + rk) - shf_a) ** 2)
                pair = triu_map[(int(types[j]), int(types[k]))]
                ang[pair] = ang[pair] + (g_rad[:, None] * g_ang[None, :]) * (
                    fc_j * fc_k
                )
        aevs.append(torch.cat([rad.reshape(-1), ang.reshape(-1)], dim=0))
    aev_t = torch.stack(aevs, dim=0)

    # Evaluate 2 ensemble members
    n_ens = 2
    total_h = torch.tensor(0.0, dtype=torch.float64)
    for i in range(N):
        sym = species[int(types[i])]
        e_i = torch.tensor(0.0, dtype=torch.float64)
        for m in range(n_ens):
            x = aev_t[i]
            if legacy_1x:
                w0, b0 = (
                    sd[f"neural_networks.{m}.{sym}.0.weight"].double(),
                    sd[f"neural_networks.{m}.{sym}.0.bias"].double(),
                )
                w1, b1 = (
                    sd[f"neural_networks.{m}.{sym}.2.weight"].double(),
                    sd[f"neural_networks.{m}.{sym}.2.bias"].double(),
                )
            else:
                w0 = sd[
                    f"potentials.nnp.neural_networks.members.{m}.atomics.{sym}.layers.0.weight"
                ].double()
                b0 = sd[
                    f"potentials.nnp.neural_networks.members.{m}.atomics.{sym}.layers.0.bias"
                ].double()
                w1 = sd[
                    f"potentials.nnp.neural_networks.members.{m}.atomics.{sym}.final_layer.weight"
                ].double()
                b1 = sd[
                    f"potentials.nnp.neural_networks.members.{m}.atomics.{sym}.final_layer.bias"
                ].double()
            x = torch.nn.functional.celu(x @ w0.T + b0, alpha=0.1)
            x = x @ w1.T + b1
            e_i = e_i + x.squeeze() / n_ens
        total_h = total_h + e_i + sae[int(types[i])]
    e_ev = total_h * HARTREE_TO_EV
    f_ev = -torch.autograd.grad(e_ev, c_t)[0].detach().cpu().numpy()
    return float(e_ev.item()), f_ev


def _pure_torch_painn_oracle(
    sd: dict[str, torch.Tensor],
    pos: np.ndarray,
    z_arr: np.ndarray,
    rcut: float,
    *,
    rbf_type: str = "bessel",
    cutoff_type: str = "cosine",
    activation: str = "silu",
) -> tuple[float, np.ndarray]:
    """Standalone pure-PyTorch SchNetPack-formula PaiNN oracle (independent of schnetpack)."""
    c_t = torch.tensor(pos, dtype=torch.float64, requires_grad=True)
    N = len(pos)
    dst_l, src_l = [], []
    for i in range(N):
        for j in range(N):
            if i != j and float(np.linalg.norm(pos[j] - pos[i])) < rcut:
                dst_l.append(i)
                src_l.append(j)
    idx_i = torch.tensor(dst_l, dtype=torch.long)
    idx_j = torch.tensor(src_l, dtype=torch.long)

    r_ij = c_t[idx_j] - c_t[idx_i]
    d_ij = torch.norm(r_ij, dim=1, keepdim=True)
    dir_ij = r_ij / d_ij

    if rbf_type == "gaussian":
        offs = sd["representation.radial_basis.offsets"].double()
        widths = sd["representation.radial_basis.widths"].double()
        phi_ij = torch.exp(-0.5 / (widths**2) * (d_ij - offs) ** 2)
    else:
        freqs = sd["representation.radial_basis.freqs"].double()
        phi_ij = torch.sin(d_ij * freqs) / d_ij

    if cutoff_type == "mollifier":
        eps = float(sd["representation.cutoff_fn.eps"].item())
        mask = (d_ij + eps < rcut).double()
        fcut = torch.exp(1.0 - 1.0 / (1.0 - (d_ij * mask / rcut) ** 2)) * mask
    else:
        fcut = 0.5 * (torch.cos(d_ij * math.pi / rcut) + 1.0) * (d_ij < rcut).double()

    act = (
        (lambda x: torch.nn.functional.softplus(x) - math.log(2.0))
        if activation == "shifted_softplus"
        else torch.nn.functional.silu
    )

    emb_w = sd["representation.embedding.weight"].double()
    F = emb_w.shape[1]
    q = emb_w[torch.tensor(z_arr, dtype=torch.long)].unsqueeze(1)  # (N, 1, F)
    mu = torch.zeros((N, 3, F), dtype=torch.float64)

    fw = sd["representation.filter_net.weight"].double()
    fb = sd["representation.filter_net.bias"].double()
    filters = (phi_ij @ fw.T + fb) * fcut
    n_inter = len(
        {
            int(k.split(".")[2])
            for k in sd
            if k.startswith("representation.interactions.")
            and k.endswith(".interatomic_context_net.0.weight")
        }
    )
    if filters.shape[-1] == 3 * F:
        filter_list = [filters] * n_inter
    else:
        filter_list = list(torch.split(filters, 3 * F, dim=-1))

    for i in range(n_inter):
        ip = f"representation.interactions.{i}"
        mp = f"representation.mixing.{i}"
        w0 = sd[f"{ip}.interatomic_context_net.0.weight"].double()
        b0 = sd[f"{ip}.interatomic_context_net.0.bias"].double()
        w1 = sd[f"{ip}.interatomic_context_net.1.weight"].double()
        b1 = sd[f"{ip}.interatomic_context_net.1.bias"].double()
        x = act(q @ w0.T + b0) @ w1.T + b1
        x_e = filter_list[i].unsqueeze(1) * x[idx_j]
        dq, dmuR, dmumu = torch.split(x_e, F, dim=-1)
        dq_sum = torch.zeros_like(q)
        dq_sum.index_add_(0, idx_i, dq)
        dmu_e = dmuR * dir_ij[..., None] + dmumu * mu[idx_j]
        dmu_sum = torch.zeros_like(mu)
        dmu_sum.index_add_(0, idx_i, dmu_e)
        q = q + dq_sum
        mu = mu + dmu_sum

        mw = sd[f"{mp}.mu_channel_mix.weight"].double()
        mu_mix = mu @ mw.T
        mu_V, mu_W = torch.split(mu_mix, F, dim=-1)
        mu_Vn = torch.sqrt(torch.sum(mu_V**2, dim=-2, keepdim=True) + 1e-8)
        ctx = torch.cat([q, mu_Vn], dim=-1)
        uw0 = sd[f"{mp}.intraatomic_context_net.0.weight"].double()
        ub0 = sd[f"{mp}.intraatomic_context_net.0.bias"].double()
        uw1 = sd[f"{mp}.intraatomic_context_net.1.weight"].double()
        ub1 = sd[f"{mp}.intraatomic_context_net.1.bias"].double()
        ax = act(ctx @ uw0.T + ub0) @ uw1.T + ub1
        dq_i, dmu_i, dqmu_i = torch.split(ax, F, dim=-1)
        q = q + dq_i + dqmu_i * torch.sum(mu_V * mu_W, dim=1, keepdim=True)
        mu = mu + dmu_i * mu_W

    h = q.squeeze(1)
    out_ids = sorted(
        int(k.split(".")[3])
        for k in sd
        if k.startswith("output_modules.0.outnet.") and k.endswith(".weight")
    )
    for pos_i, lid in enumerate(out_ids):
        ow = sd[f"output_modules.0.outnet.{lid}.weight"].double()
        ob = sd[f"output_modules.0.outnet.{lid}.bias"].double()
        h = h @ ow.T + ob
        if pos_i < len(out_ids) - 1:
            h = act(h)
    e = h.sum()
    if "postprocessors.0.atomref" in sd:
        e = (
            e
            + sd["postprocessors.0.atomref"]
            .double()[torch.tensor(z_arr, dtype=torch.long)]
            .sum()
        )
    if "postprocessors.0.mean" in sd:
        e = e + sd["postprocessors.0.mean"].double().item() * N
    f = -torch.autograd.grad(e, c_t)[0].detach().cpu().numpy()
    return float(e.item()), f


# ---------------------------------------------------------------------------
# 1. Always-run ANI state_dict tests (NO torchani dependency required!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("legacy_1x", [False, True])
def test_ani_state_dict_checkpoint_exact_parity_without_torchani(
    tmp_path: Path, legacy_1x: bool
) -> None:
    """Verify TorchANI 2.x and 1.x `.pt` state_dict loading matches exact triple-loop oracle."""
    species = ("H", "C", "O")
    P = len(species)
    rcut_r, rcut_a = 4.6, 3.2
    shf_r = np.linspace(0.8, rcut_r, 8, endpoint=False, dtype=np.float64)
    shf_a = np.linspace(0.8, rcut_a, 4, endpoint=False, dtype=np.float64)
    shf_z = np.linspace(
        math.pi / 8.0, math.pi + math.pi / 8.0, 4, endpoint=False, dtype=np.float64
    )
    eta_r, eta_a, zeta = 16.0, 8.0, 12.0
    aev_dim = P * len(shf_r) + (P * (P + 1) // 2) * len(shf_a) * len(shf_z)

    rng = np.random.default_rng(123 if not legacy_1x else 456)
    sd: dict[str, torch.Tensor] = {
        "atomic_numbers": torch.tensor([1, 6, 8], dtype=torch.long),
        "energy_shifter.self_energies": torch.tensor(
            [-0.6, -38.1, -75.2], dtype=torch.float64
        ),
    }
    if legacy_1x:
        sd["aev_computer.EtaR"] = torch.tensor([eta_r], dtype=torch.float64)
        sd["aev_computer.ShfR"] = torch.tensor(shf_r, dtype=torch.float64)
        sd["aev_computer.EtaA"] = torch.tensor([eta_a], dtype=torch.float64)
        sd["aev_computer.Zeta"] = torch.tensor([zeta], dtype=torch.float64)
        sd["aev_computer.ShfA"] = torch.tensor(shf_a, dtype=torch.float64)
        sd["aev_computer.ShfZ"] = torch.tensor(shf_z, dtype=torch.float64)
    else:
        sd["potentials.nnp.aev_computer.radial.eta"] = torch.tensor(
            [eta_r], dtype=torch.float64
        )
        sd["potentials.nnp.aev_computer.radial.shifts"] = torch.tensor(
            shf_r, dtype=torch.float64
        )
        sd["potentials.nnp.aev_computer.angular.eta"] = torch.tensor(
            [eta_a], dtype=torch.float64
        )
        sd["potentials.nnp.aev_computer.angular.zeta"] = torch.tensor(
            [zeta], dtype=torch.float64
        )
        sd["potentials.nnp.aev_computer.angular.shifts"] = torch.tensor(
            shf_a, dtype=torch.float64
        )
        sd["potentials.nnp.aev_computer.angular.sections"] = torch.tensor(
            shf_z, dtype=torch.float64
        )

    hidden_by_sp = {"H": 16, "C": 12, "O": 10}  # variable per-species widths!
    for m in range(2):
        for sym in species:
            hid = hidden_by_sp[sym]
            w0 = torch.tensor(
                rng.normal(0.0, 0.05, size=(hid, aev_dim)), dtype=torch.float64
            )
            b0 = torch.tensor(rng.normal(0.0, 0.02, size=(hid,)), dtype=torch.float64)
            w1 = torch.tensor(rng.normal(0.0, 0.05, size=(1, hid)), dtype=torch.float64)
            b1 = torch.tensor(rng.normal(0.0, 0.02, size=(1,)), dtype=torch.float64)
            if legacy_1x:
                sd[f"neural_networks.{m}.{sym}.0.weight"] = w0
                sd[f"neural_networks.{m}.{sym}.0.bias"] = b0
                sd[f"neural_networks.{m}.{sym}.2.weight"] = w1
                sd[f"neural_networks.{m}.{sym}.2.bias"] = b1
            else:
                sd[
                    f"potentials.nnp.neural_networks.members.{m}.atomics.{sym}.layers.0.weight"
                ] = w0
                sd[
                    f"potentials.nnp.neural_networks.members.{m}.atomics.{sym}.layers.0.bias"
                ] = b0
                sd[
                    f"potentials.nnp.neural_networks.members.{m}.atomics.{sym}.final_layer.weight"
                ] = w1
                sd[
                    f"potentials.nnp.neural_networks.members.{m}.atomics.{sym}.final_layer.bias"
                ] = b1

    ckpt = tmp_path / ("ani1x_legacy.pt" if legacy_1x else "ani2x_state_dict.pt")
    torch.save(sd, ckpt)

    # Methanol (CH3OH): 6 atoms covering H, C, O
    pos = np.array(
        [
            [0.00, 0.00, 0.00],
            [1.42, 0.05, 0.02],
            [1.81, 0.94, -0.05],
            [-0.36, -0.52, 0.89],
            [-0.36, -0.51, -0.89],
            [-0.39, 1.02, -0.02],
        ],
        dtype=np.float64,
    )
    types = np.array([1, 2, 0, 0, 0, 0], dtype=np.int64)  # C, O, H, H, H, H

    e_ref, f_ref = _pure_torch_ani_oracle(
        sd, species, rcut_r, rcut_a, pos, types, legacy_1x=legacy_1x
    )
    n_e = len(_build_edges(pos, types, rcut_r)[1])
    traced, spec = load_and_trace_ani(
        ckpt, edge_dtype="float64", trace_n_atoms=len(pos), trace_n_edges=n_e
    )
    assert spec.type_map == species
    assert abs(spec.rcut - rcut_r) < 1e-12
    e_tr, f_tr = _eval_traced(traced, pos, types, spec.rcut, need_src=False)

    de_per_atom = abs(e_tr - e_ref) / len(pos)
    f_rmse = float(np.sqrt(np.mean((f_tr - f_ref) ** 2)))
    assert de_per_atom < 1e-6, f"|dE|/atom={de_per_atom:.3e}"
    assert f_rmse < 1e-5, f"F_RMSE={f_rmse:.3e}"


def test_ani_missing_torchani_raises_clear_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When torchani is unavailable, pretrained presets must raise ImportError (never random weights)."""
    monkeypatch.setitem(sys.modules, "torchani", None)
    for preset in ("ani2x", "ani1x", "ani1ccx"):
        with pytest.raises(ImportError, match="pip install torchani"):
            load_and_trace_ani(preset)


# ---------------------------------------------------------------------------
# 2. Real official TorchANI pretrained oracle parity tests
# ---------------------------------------------------------------------------


def test_torchani_ani2x_all7_species_full_ensemble_parity() -> None:
    """Full 8-model TorchANI ANI-2x on all 7 species (H, C, N, O, S, F, Cl)."""
    torchani = pytest.importorskip("torchani")
    model = torchani.models.ANI2x()
    e_ref, f_ref = _torchani_oracle(model, _SYM_ALL7, _POS_ALL7)

    sp = tuple(model.symbols)
    types = np.array([sp.index(s) for s in _SYM_ALL7], dtype=np.int64)
    n_e = len(
        _build_edges(_POS_ALL7, types, float(model.aev_computer.radial.cutoff))[1]
    )

    traced, spec = load_and_trace_ani(
        "ani2x",
        edge_dtype="float64",
        trace_n_atoms=len(_POS_ALL7),
        trace_n_edges=n_e,
    )
    assert spec.type_map == ("H", "C", "N", "O", "S", "F", "Cl")
    assert "UNTRAINED RANDOM WEIGHTS" not in spec.training_level
    e_tr, f_tr = _eval_traced(traced, _POS_ALL7, types, spec.rcut, need_src=False)

    de_per_atom = abs(e_tr - e_ref) / len(_POS_ALL7)
    f_rmse = float(np.sqrt(np.mean((f_tr - f_ref) ** 2)))
    assert de_per_atom < 1e-5, f"ANI-2x all-7 |dE|/atom={de_per_atom:.3e} eV/atom"
    assert f_rmse < 1e-4, f"ANI-2x all-7 F_RMSE={f_rmse:.3e} eV/A"


def test_torchani_ani2x_glycine_water_subset_and_pt_npz_roundtrip(
    tmp_path: Path,
) -> None:
    """ANI-2x exact species subsetting (H, C, N, O), `.pt` state_dict, single model, and `.npz` I/O."""
    torchani = pytest.importorskip("torchani")
    full_model = torchani.models.ANI2x()
    e_ref, f_ref = _torchani_oracle(full_model, _SYM_GLYCINE_WATER, _POS_GLYCINE_WATER)

    sub_sp = ("H", "C", "N", "O")
    types = np.array([sub_sp.index(s) for s in _SYM_GLYCINE_WATER], dtype=np.int64)
    n_e = len(_build_edges(_POS_GLYCINE_WATER, types, 5.1)[1])

    # 1. Full 8-model ANI-2x with exact species subsetting
    traced, spec = load_and_trace_ani(
        "ani2x",
        species=sub_sp,
        edge_dtype="float64",
        trace_n_atoms=len(_POS_GLYCINE_WATER),
        trace_n_edges=n_e,
    )
    assert spec.type_map == sub_sp
    e_tr, f_tr = _eval_traced(
        traced, _POS_GLYCINE_WATER, types, spec.rcut, need_src=False
    )
    de_per_atom = abs(e_tr - e_ref) / len(_POS_GLYCINE_WATER)
    f_rmse = float(np.sqrt(np.mean((f_tr - f_ref) ** 2)))
    assert de_per_atom < 1e-5, f"ANI-2x subset |dE|/atom={de_per_atom:.3e} eV/atom"
    assert f_rmse < 1e-4, f"ANI-2x subset F_RMSE={f_rmse:.3e} eV/A"

    # 2. Single ensemble member (model_index=0) loaded from saved `.pt` state_dict
    sd_path = tmp_path / "ani2x_state_dict.pt"
    torch.save(full_model.state_dict(), sd_path)
    e_ref_m0, f_ref_m0 = _torchani_oracle(
        torchani.models.ANI2x(model_index=0), _SYM_GLYCINE_WATER, _POS_GLYCINE_WATER
    )
    traced_m0, spec_m0 = load_and_trace_ani(
        sd_path,
        species=sub_sp,
        model_index=0,
        edge_dtype="float64",
        trace_n_atoms=len(_POS_GLYCINE_WATER),
        trace_n_edges=n_e,
    )
    e_m0, f_m0 = _eval_traced(
        traced_m0, _POS_GLYCINE_WATER, types, spec_m0.rcut, need_src=False
    )
    assert abs(e_m0 - e_ref_m0) / len(_POS_GLYCINE_WATER) < 1e-5
    assert float(np.sqrt(np.mean((f_m0 - f_ref_m0) ** 2))) < 1e-4

    # 3. Lossless `.npz` export + reload reproduces exact single-model energy & forces
    params_m0 = load_torchani_preset("ani2x", species=sub_sp, model_index=0)
    npz_path = save_mlip_params_npz(params_m0, tmp_path / "ani2x_m0_hcno.npz")
    traced_npz, spec_npz = load_and_trace_ani(
        npz_path,
        edge_dtype="float64",
        trace_n_atoms=len(_POS_GLYCINE_WATER),
        trace_n_edges=n_e,
    )
    e_npz, f_npz = _eval_traced(
        traced_npz, _POS_GLYCINE_WATER, types, spec_npz.rcut, need_src=False
    )
    assert abs(e_npz - e_m0) < 1e-12
    assert float(np.max(np.abs(f_npz - f_m0))) < 1e-12


@pytest.mark.parametrize("preset", ["ani1x", "ani1ccx"])
def test_torchani_ani1x_and_ani1ccx_full_ensemble_parity(preset: str) -> None:
    """Full 8-model TorchANI ANI-1x and ANI-1ccx parity on glycine + water (H, C, N, O)."""
    torchani = pytest.importorskip("torchani")
    model = torchani.models.ANI1x() if preset == "ani1x" else torchani.models.ANI1ccx()
    e_ref, f_ref = _torchani_oracle(model, _SYM_GLYCINE_WATER, _POS_GLYCINE_WATER)

    sp = tuple(model.symbols)
    types = np.array([sp.index(s) for s in _SYM_GLYCINE_WATER], dtype=np.int64)
    n_e = len(
        _build_edges(
            _POS_GLYCINE_WATER, types, float(model.aev_computer.radial.cutoff)
        )[1]
    )

    traced, spec = load_and_trace_ani(
        preset,
        edge_dtype="float64",
        trace_n_atoms=len(_POS_GLYCINE_WATER),
        trace_n_edges=n_e,
    )
    assert spec.type_map == ("H", "C", "N", "O")
    e_tr, f_tr = _eval_traced(
        traced, _POS_GLYCINE_WATER, types, spec.rcut, need_src=False
    )

    de_per_atom = abs(e_tr - e_ref) / len(_POS_GLYCINE_WATER)
    f_rmse = float(np.sqrt(np.mean((f_tr - f_ref) ** 2)))
    assert de_per_atom < 1e-5, f"{preset} |dE|/atom={de_per_atom:.3e} eV/atom"
    assert f_rmse < 1e-4, f"{preset} F_RMSE={f_rmse:.3e} eV/A"


# ---------------------------------------------------------------------------
# 3. Always-run PaiNN raw PyTorch state_dict tests (NO schnetpack required!)
# ---------------------------------------------------------------------------


def test_painn_raw_schnetpack_and_flat_state_dict_parity_without_schnetpack(
    tmp_path: Path,
) -> None:
    """Verify raw PyTorch PaiNN state_dict checkpoints (both SchNetPack & flat layouts)."""
    torch.manual_seed(2026)
    F, n_rbf, n_inter, rcut = 24, 16, 2, 4.5
    sd: dict[str, torch.Tensor] = {
        "representation.cutoff_fn.cutoff": torch.tensor([rcut], dtype=torch.float64),
        "representation.radial_basis.freqs": torch.arange(
            1, n_rbf + 1, dtype=torch.float64
        )
        * (math.pi / rcut),
        "representation.embedding.weight": torch.randn((100, F), dtype=torch.float64)
        * 0.3,
        "representation.filter_net.weight": torch.randn(
            (n_inter * 3 * F, n_rbf), dtype=torch.float64
        )
        * 0.1,
        "representation.filter_net.bias": torch.randn(
            (n_inter * 3 * F,), dtype=torch.float64
        )
        * 0.05,
        "output_modules.0.outnet.0.weight": torch.randn(
            (F // 2, F), dtype=torch.float64
        )
        * 0.15,
        "output_modules.0.outnet.0.bias": torch.randn((F // 2,), dtype=torch.float64)
        * 0.05,
        "output_modules.0.outnet.1.weight": torch.randn(
            (1, F // 2), dtype=torch.float64
        )
        * 0.15,
        "output_modules.0.outnet.1.bias": torch.randn((1,), dtype=torch.float64) * 0.05,
        "postprocessors.0.atomref": torch.randn((100,), dtype=torch.float64) * 10.0,
        "postprocessors.0.mean": torch.tensor([-1.25], dtype=torch.float64),
    }
    for i in range(n_inter):
        sd[f"representation.interactions.{i}.interatomic_context_net.0.weight"] = (
            torch.randn((F, F), dtype=torch.float64) * 0.15
        )
        sd[f"representation.interactions.{i}.interatomic_context_net.0.bias"] = (
            torch.randn((F,), dtype=torch.float64) * 0.05
        )
        sd[f"representation.interactions.{i}.interatomic_context_net.1.weight"] = (
            torch.randn((3 * F, F), dtype=torch.float64) * 0.15
        )
        sd[f"representation.interactions.{i}.interatomic_context_net.1.bias"] = (
            torch.randn((3 * F,), dtype=torch.float64) * 0.05
        )
        sd[f"representation.mixing.{i}.mu_channel_mix.weight"] = (
            torch.randn((2 * F, F), dtype=torch.float64) * 0.15
        )
        sd[f"representation.mixing.{i}.intraatomic_context_net.0.weight"] = (
            torch.randn((F, 2 * F), dtype=torch.float64) * 0.15
        )
        sd[f"representation.mixing.{i}.intraatomic_context_net.0.bias"] = (
            torch.randn((F,), dtype=torch.float64) * 0.05
        )
        sd[f"representation.mixing.{i}.intraatomic_context_net.1.weight"] = (
            torch.randn((3 * F, F), dtype=torch.float64) * 0.15
        )
        sd[f"representation.mixing.{i}.intraatomic_context_net.1.bias"] = (
            torch.randn((3 * F,), dtype=torch.float64) * 0.05
        )

    ckpt_path = tmp_path / "raw_painn_sd.pt"
    torch.save(sd, ckpt_path)

    sp = ("H", "C", "O")
    z_arr = np.array([_Z_MAP[s] for s in _SYM_ETHANOL_WATER], dtype=np.int64)
    types = np.array([sp.index(s) for s in _SYM_ETHANOL_WATER], dtype=np.int64)
    e_ref, f_ref = _pure_torch_painn_oracle(sd, _POS_ETHANOL_WATER, z_arr, rcut)

    n_e = len(_build_edges(_POS_ETHANOL_WATER, types, rcut)[1])
    traced, spec = load_and_trace_painn(
        ckpt_path,
        species=sp,
        edge_dtype="float64",
        trace_n_atoms=len(_POS_ETHANOL_WATER),
        trace_n_edges=n_e,
    )
    e_tr, f_tr = _eval_traced(
        traced, _POS_ETHANOL_WATER, types, spec.rcut, need_src=True
    )
    assert abs(e_tr - e_ref) / len(_POS_ETHANOL_WATER) < 1e-11
    assert float(np.sqrt(np.mean((f_tr - f_ref) ** 2))) < 1e-11

    # Also verify flat GenerativeMD state_dict `.pt` round-trip
    params = make_painn_preset(
        species=sp, rcut=rcut, n_layers=2, features=16, n_rbf=10, seed=77
    )
    flat_sd: dict[str, object] = {
        "species": list(params.species),
        "rcut": params.rcut,
        "node_emb": torch.tensor(params.node_emb),
        "out_w0": torch.tensor(params.out_weights[0]),
        "out_b0": torch.tensor(params.out_biases[0]),
        "out_w1": torch.tensor(params.out_weights[1]),
        "out_b1": torch.tensor(params.out_biases[1]),
    }
    for i, lyr in enumerate(params.layers):
        for fname in (
            "msg_s_w0",
            "msg_s_b0",
            "msg_s_w1",
            "msg_s_b1",
            "rbf_w",
            "rbf_b",
            "upd_U",
            "upd_V",
            "upd_a_w0",
            "upd_a_b0",
            "upd_a_w1",
            "upd_a_b1",
        ):
            flat_sd[f"layers.{i}.{fname}"] = torch.tensor(getattr(lyr, fname))
    flat_path = tmp_path / "flat_painn.pt"
    torch.save(flat_sd, flat_path)

    tr_p, _ = load_and_trace_painn(
        params,
        edge_dtype="float64",
        trace_n_atoms=len(_POS_ETHANOL_WATER),
        trace_n_edges=n_e,
    )
    tr_f, _ = load_and_trace_painn(
        flat_path,
        edge_dtype="float64",
        trace_n_atoms=len(_POS_ETHANOL_WATER),
        trace_n_edges=n_e,
    )
    e_p, f_p = _eval_traced(tr_p, _POS_ETHANOL_WATER, types, rcut, need_src=True)
    e_f, f_f = _eval_traced(tr_f, _POS_ETHANOL_WATER, types, rcut, need_src=True)
    assert abs(e_p - e_f) < 1e-12
    assert float(np.max(np.abs(f_p - f_f))) < 1e-12


# ---------------------------------------------------------------------------
# 4. Real SchNetPack PaiNN `.ckpt` / `.pt` / live module oracle parity tests
# ---------------------------------------------------------------------------


def _eval_schnetpack_oracle(
    nnp, pos: np.ndarray, z_arr: np.ndarray, rcut: float
) -> tuple[float, np.ndarray]:
    import schnetpack.properties as props

    nnp_f64 = nnp.double().eval()
    N = len(pos)
    dst_l, src_l = [], []
    for i in range(N):
        for j in range(N):
            if i != j and float(np.linalg.norm(pos[j] - pos[i])) < rcut:
                dst_l.append(i)
                src_l.append(j)
    c_t = torch.tensor(pos, dtype=torch.float64, requires_grad=True)
    inputs = {
        props.Z: torch.tensor(z_arr, dtype=torch.long),
        props.R: c_t,
        props.idx_i: torch.tensor(dst_l, dtype=torch.long),
        props.idx_j: torch.tensor(src_l, dtype=torch.long),
        props.offsets: torch.zeros((len(dst_l), 3), dtype=torch.float64),
        props.idx_m: torch.zeros(N, dtype=torch.long),
        props.n_atoms: torch.tensor([N], dtype=torch.long),
    }
    out = nnp_f64(inputs)
    e = out["energy"].sum()
    f = -torch.autograd.grad(e, c_t)[0].detach().cpu().numpy()
    return float(e.item()), f


def test_schnetpack_painn_bessel_ckpt_and_pt_exact_parity(tmp_path: Path) -> None:
    """Exact parity vs real SchNetPack PaiNN (BesselRBF + CosineCutoff + AddOffsets) across live/pt/ckpt."""
    spk = pytest.importorskip("schnetpack")
    import schnetpack.representation as spk_rep
    import schnetpack.task as spk_task

    torch.manual_seed(42)
    rcut = 5.0
    rep = spk_rep.PaiNN(
        n_atom_basis=32,
        n_interactions=3,
        radial_basis=spk.nn.BesselRBF(n_rbf=20, cutoff=rcut),
        cutoff_fn=spk.nn.CosineCutoff(rcut),
    )
    pred = spk.atomistic.Atomwise(n_in=32, n_layers=2, output_key="energy")
    atomrefs = torch.zeros(100, dtype=torch.float64)
    atomrefs[1] = -13.6
    atomrefs[6] = -1029.5
    atomrefs[8] = -2042.1
    nnp = spk.model.NeuralNetworkPotential(
        representation=rep,
        input_modules=[spk.atomistic.PairwiseDistances()],
        output_modules=[pred],
        postprocessors=[
            spk.transform.AddOffsets(
                "energy",
                add_mean=True,
                add_atomrefs=True,
                is_extensive=True,
                atomrefs=atomrefs,
                property_mean=torch.tensor([-0.37], dtype=torch.float64),
            )
        ],
    ).double()

    z_arr = np.array([_Z_MAP[s] for s in _SYM_ETHANOL_WATER], dtype=np.int64)
    e_ref, f_ref = _eval_schnetpack_oracle(nnp, _POS_ETHANOL_WATER, z_arr, rcut)

    sp = ("H", "C", "O")
    types = np.array([sp.index(s) for s in _SYM_ETHANOL_WATER], dtype=np.int64)
    n_e = len(_build_edges(_POS_ETHANOL_WATER, types, rcut)[1])

    # Save both serialized NeuralNetworkPotential `.pt` and Lightning AtomisticTask `.ckpt`
    pt_path = tmp_path / "painn_nnp.pt"
    torch.save(nnp, pt_path)

    task = spk_task.AtomisticTask(
        model=nnp,
        outputs=[spk_task.ModelOutput(name="energy", loss_fn=torch.nn.MSELoss())],
        optimizer_args={"lr": 1e-3},
    )
    ckpt_path = tmp_path / "painn_lightning.ckpt"
    torch.save(
        {"state_dict": task.state_dict(), "hyper_parameters": {"model": nnp}},
        ckpt_path,
    )

    # Also test a pure Lightning state_dict `.ckpt` WITHOUT pickled `model` in hyper_parameters!
    ckpt_sd_only = tmp_path / "painn_lightning_sd_only.ckpt"
    torch.save({"state_dict": task.state_dict()}, ckpt_sd_only)

    for src_obj in (nnp, pt_path, ckpt_path, ckpt_sd_only):
        traced, spec = load_and_trace_painn(
            src_obj,
            species=sp,
            edge_dtype="float64",
            trace_n_atoms=len(_POS_ETHANOL_WATER),
            trace_n_edges=n_e,
        )
        assert spec.type_map == sp
        assert abs(spec.rcut - rcut) < 1e-12
        assert "UNTRAINED RANDOM WEIGHTS" not in spec.training_level
        e_tr, f_tr = _eval_traced(
            traced, _POS_ETHANOL_WATER, types, spec.rcut, need_src=True
        )
        de_per_atom = abs(e_tr - e_ref) / len(_POS_ETHANOL_WATER)
        f_rmse = float(np.sqrt(np.mean((f_tr - f_ref) ** 2)))
        assert de_per_atom < 1e-10, f"PaiNN ({src_obj}) |dE|/atom={de_per_atom:.3e}"
        assert f_rmse < 1e-10, f"PaiNN ({src_obj}) F_RMSE={f_rmse:.3e}"


def test_schnetpack_painn_gaussian_mollifier_ssp_shared_3layer_parity(
    tmp_path: Path,
) -> None:
    """Exact parity vs SchNetPack PaiNN (GaussianRBF + MollifierCutoff + shifted_softplus + shared + 3-layer Atomwise)."""
    spk = pytest.importorskip("schnetpack")
    import schnetpack.representation as spk_rep

    torch.manual_seed(99)
    rcut = 4.8
    rep = spk_rep.PaiNN(
        n_atom_basis=24,
        n_interactions=2,
        radial_basis=spk.nn.GaussianRBF(n_rbf=16, cutoff=rcut),
        cutoff_fn=spk.nn.MollifierCutoff(rcut, eps=1e-6),
        activation=spk.nn.activations.shifted_softplus,
        shared_filters=True,
        shared_interactions=True,
        epsilon=1e-6,
    )
    pred = spk.atomistic.Atomwise(
        n_in=24,
        n_hidden=[20, 12],
        n_layers=3,
        activation=spk.nn.activations.shifted_softplus,
        output_key="energy",
    )
    nnp = spk.model.NeuralNetworkPotential(
        representation=rep,
        input_modules=[spk.atomistic.PairwiseDistances()],
        output_modules=[pred],
    ).double()

    z_arr = np.array([_Z_MAP[s] for s in _SYM_ETHANOL_WATER], dtype=np.int64)
    e_ref, f_ref = _eval_schnetpack_oracle(nnp, _POS_ETHANOL_WATER, z_arr, rcut)

    # Test with default species=None (all Z=1..99 automatically mapped!)
    n_e = len(_build_edges(_POS_ETHANOL_WATER, z_arr - 1, rcut)[1])
    pt_path = tmp_path / "painn_gauss_mollifier.pt"
    torch.save(nnp, pt_path)

    traced, spec = load_and_trace_painn(
        pt_path,
        edge_dtype="float64",
        trace_n_atoms=len(_POS_ETHANOL_WATER),
        trace_n_edges=n_e,
    )
    types_all = np.array(
        [spec.type_map.index(s) for s in _SYM_ETHANOL_WATER], dtype=np.int64
    )
    e_tr, f_tr = _eval_traced(
        traced, _POS_ETHANOL_WATER, types_all, spec.rcut, need_src=True
    )
    de_per_atom = abs(e_tr - e_ref) / len(_POS_ETHANOL_WATER)
    f_rmse = float(np.sqrt(np.mean((f_tr - f_ref) ** 2)))
    assert de_per_atom < 1e-10, f"PaiNN Gaussian/Mollifier |dE|/atom={de_per_atom:.3e}"
    assert f_rmse < 1e-10, f"PaiNN Gaussian/Mollifier F_RMSE={f_rmse:.3e}"
