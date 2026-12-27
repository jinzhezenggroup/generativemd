"""Tests for zero-Array-API PyTorch MLIP compilation (`gmd.torch_potential` & adapters)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_adapt_torch_mlip_generic_module_and_trace_parity() -> None:
    """Generic PyTorch nn.Module adapts and traces with exact energy & force parity."""
    from generative_compiler.tensor import execute
    from generative_compiler.torch_fx import trace_torch_edge_mlip
    from generativemd.core.torch_adapters import adapt_torch_mlip

    class PairMlpTorch(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(1, 16),
                torch.nn.SiLU(),
                torch.nn.Linear(16, 1),
            )

        def forward(
            self,
            edge_vec: torch.Tensor,
            dst_idx: torch.Tensor,
            src_idx: torch.Tensor,
            dst_type: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            r = torch.linalg.vector_norm(edge_vec, dim=-1, keepdim=True)
            cut = torch.clamp(1.0 - r / 5.0, min=0.0) ** 2
            e_edge = self.net(r).squeeze(-1) * cut.squeeze(-1)
            atom_e = torch.zeros(dst_type.shape[0], dtype=edge_vec.dtype)
            atom_e = atom_e.index_add(0, dst_idx, 0.5 * e_edge)
            return atom_e.sum(), atom_e

    torch.manual_seed(1)
    mod = PairMlpTorch().eval()
    edge_fn, rcut, species, arch = adapt_torch_mlip(mod, rcut=5.0, species=("Ar",))
    assert rcut == 5.0
    assert species == ("Ar",)
    assert "pairmlptorch" in arch

    traced, _ = trace_torch_edge_mlip(
        edge_fn,
        rcut=rcut,
        species=species,
        architecture=arch,
        trace_n_atoms=7,
        trace_n_edges=17,
        edge_dtype="float32",
    )
    rng = np.random.default_rng(5)
    ev = (rng.normal(size=(17, 3)) * 1.2).astype(np.float32)
    dst = rng.integers(0, 7, size=(17,), dtype=np.int64)
    src = rng.integers(0, 7, size=(17,), dtype=np.int64)
    typ = np.zeros((7,), dtype=np.int64)

    ev_t = torch.tensor(ev, requires_grad=True)
    e_ref, ea_ref = mod(ev_t, torch.tensor(dst), torch.tensor(src), torch.tensor(typ))
    (g_ref,) = torch.autograd.grad(e_ref, ev_t)

    feeds = dict(traced.weight_feeds)
    feeds.update(
        {
            "edge_vec": ev,
            "dst_idx": dst,
            "src_idx": src,
            "dst_type": typ,
            "dst_type_e": typ[dst],
            "src_type_e": typ[src],
        }
    )
    res = execute(traced.program, feeds)
    assert abs(float(np.asarray(res.outputs["energy"])) - e_ref.item()) < 1e-5
    np.testing.assert_allclose(np.asarray(res.outputs["atom_energy"]), ea_ref.detach().numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(res.outputs["edge_grad"]), g_ref.detach().numpy(), rtol=1e-4, atol=1e-5)


def test_adapt_mace_auto_infers_rcut_and_species_with_exact_parity() -> None:
    """An unmodified mace-torch MACE module auto-adapts with zero Array-API code."""
    e3nn = pytest.importorskip("e3nn")
    mace_modules = pytest.importorskip("mace.modules")
    mace_blocks = pytest.importorskip("mace.modules.blocks")

    from generative_compiler.tensor import execute
    from generative_compiler.torch_fx import trace_torch_edge_mlip
    from generativemd.core.torch_adapters import adapt_torch_mlip

    e3nn.set_optimization_defaults(jit_script_fx=False)
    torch.manual_seed(0)
    model = mace_modules.MACE(
        r_max=4.5,
        num_bessel=6,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=mace_blocks.RealAgnosticResidualInteractionBlock,
        interaction_cls_first=mace_blocks.RealAgnosticInteractionBlock,
        num_interactions=2,
        num_elements=2,
        hidden_irreps=e3nn.o3.Irreps("8x0e + 8x1o"),
        MLP_irreps=e3nn.o3.Irreps("8x0e"),
        atomic_energies=torch.tensor([-1.0, -2.0]),
        avg_num_neighbors=4.0,
        atomic_numbers=[1, 8],
        correlation=2,
        gate=torch.nn.functional.silu,
    ).eval().to(torch.float32)

    edge_fn, rcut, species, arch = adapt_torch_mlip(model)
    assert rcut == pytest.approx(4.5)
    assert species == ("H", "O")
    assert "mace" in arch

    traced, _ = trace_torch_edge_mlip(
        edge_fn,
        rcut=rcut,
        species=species,
        architecture=arch,
        trace_n_atoms=7,
        trace_n_edges=17,
        edge_dtype="float32",
        unscript_e3nn=False,
    )
    rng = np.random.default_rng(19)
    dirs = rng.normal(size=(17, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    ev = (dirs * rng.uniform(0.9, 3.8, size=(17, 1))).astype(np.float32)
    dst = rng.integers(0, 7, size=(17,), dtype=np.int64)
    src = rng.integers(0, 7, size=(17,), dtype=np.int64)
    typ = rng.integers(0, 2, size=(7,), dtype=np.int64)

    ev_t = torch.tensor(ev, requires_grad=True)
    e_ref, ea_ref = edge_fn(ev_t, torch.tensor(dst), torch.tensor(src), torch.tensor(typ))
    (g_ref,) = torch.autograd.grad(e_ref, ev_t)

    feeds = dict(traced.weight_feeds)
    feeds.update(
        {
            "edge_vec": ev,
            "dst_idx": dst,
            "src_idx": src,
            "dst_type": typ,
            "dst_type_e": typ[dst],
            "src_type_e": typ[src],
        }
    )
    res = execute(traced.program, feeds)
    assert abs(float(np.asarray(res.outputs["energy"])) - e_ref.item()) < 1e-4
    np.testing.assert_allclose(np.asarray(res.outputs["atom_energy"]), ea_ref.detach().numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(res.outputs["edge_grad"]), g_ref.detach().numpy(), rtol=1e-4, atol=1e-4)
