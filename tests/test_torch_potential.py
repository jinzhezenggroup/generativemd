"""Tests for zero-Array-API PyTorch MLIP compilation (`gmd.torch_potential` & adapters)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from typing import Any

torch = pytest.importorskip("torch")


def test_adapt_torch_mlip_generic_module_and_trace_parity() -> None:
    """Generic PyTorch nn.Module adapts and traces with exact energy & force parity."""
    from generative_compiler.tensor import execute
    from generativemd.compiler.torch_export import trace_torch_edge_mlip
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
    np.testing.assert_allclose(
        np.asarray(res.outputs["atom_energy"]),
        ea_ref.detach().numpy(),
        rtol=1e-5,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(res.outputs["edge_grad"]),
        g_ref.detach().numpy(),
        rtol=1e-4,
        atol=1e-5,
    )


def test_adapt_mace_auto_infers_rcut_and_species_with_exact_parity() -> None:
    """An unmodified mace-torch MACE module auto-adapts with zero Array-API code."""
    e3nn = pytest.importorskip("e3nn")
    e3nn_o3 = pytest.importorskip("e3nn.o3")
    mace_modules = pytest.importorskip("mace.modules")
    mace_blocks = pytest.importorskip("mace.modules.blocks")

    from generative_compiler.tensor import execute
    from generativemd.compiler.torch_export import trace_torch_edge_mlip
    from generativemd.core.torch_adapters import adapt_torch_mlip

    e3nn.set_optimization_defaults(jit_script_fx=False)
    torch.manual_seed(0)
    hidden_irreps = e3nn_o3.Irreps("8x0e + 8x1o")
    mlp_irreps = e3nn_o3.Irreps("8x0e")
    assert isinstance(hidden_irreps, e3nn_o3.Irreps)
    assert isinstance(mlp_irreps, e3nn_o3.Irreps)
    model = (
        mace_modules.MACE(
            r_max=4.5,
            num_bessel=6,
            num_polynomial_cutoff=5,
            max_ell=2,
            interaction_cls=mace_blocks.RealAgnosticResidualInteractionBlock,
            interaction_cls_first=mace_blocks.RealAgnosticInteractionBlock,
            num_interactions=2,
            num_elements=2,
            hidden_irreps=hidden_irreps,
            MLP_irreps=mlp_irreps,
            atomic_energies=np.array([-1.0, -2.0], dtype=np.float32),
            avg_num_neighbors=4.0,
            atomic_numbers=[1, 8],
            correlation=2,
            gate=torch.nn.functional.silu,
        )
        .eval()
        .to(torch.float32)
    )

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
    e_ref, ea_ref = edge_fn(
        ev_t, torch.tensor(dst), torch.tensor(src), torch.tensor(typ)
    )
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
    np.testing.assert_allclose(
        np.asarray(res.outputs["atom_energy"]),
        ea_ref.detach().numpy(),
        rtol=1e-4,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        np.asarray(res.outputs["edge_grad"]),
        g_ref.detach().numpy(),
        rtol=1e-4,
        atol=1e-4,
    )


def test_torch_potential_cache_identity_public_wrapper(tmp_path: Path) -> None:
    """Verify gmd.torch_potential cache hit for identical models and miss on static/code/opaque changes."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import generativemd as gmd

    class Pair(torch.nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.k = torch.nn.Parameter(torch.tensor(1.0))
            self.scale = scale

        def forward(
            self,
            ev: torch.Tensor,
            di: torch.Tensor,
            si: torch.Tensor,
            dt: torch.Tensor,
        ) -> torch.Tensor:
            return self.scale * self.k * (ev * ev).sum()

    class OpaqueCfg:
        def __init__(self, val: float) -> None:
            self.val = val

    class PairWithOpaque(torch.nn.Module):
        def __init__(self, val: float) -> None:
            super().__init__()
            self.k = torch.nn.Parameter(torch.tensor(1.0))
            self.cfg = OpaqueCfg(val)

        def forward(
            self,
            ev: torch.Tensor,
            di: torch.Tensor,
            si: torch.Tensor,
            dt: torch.Tensor,
        ) -> torch.Tensor:
            return self.cfg.val * self.k * (ev * ev).sum()

    trace_calls = 0

    def fake_trace(
        *args: Any, **kwargs: Any
    ) -> tuple[SimpleNamespace, SimpleNamespace]:
        nonlocal trace_calls
        trace_calls += 1
        return SimpleNamespace(weight_feeds={}), SimpleNamespace()

    def fake_compile(
        traced: Any,
        spec: Any,
        out_dir: str | Path,
        *,
        model_id: str,
        **kwargs: Any,
    ) -> SimpleNamespace:
        so_path = Path(out_dir) / f"{model_id}.so"
        so_path.write_bytes(f"marker-{trace_calls}".encode())
        return SimpleNamespace(so_path=str(so_path))

    with (
        patch("generativemd.core.compiler.detect_cuda_arch", return_value="120"),
        patch(
            "generativemd.compiler.torch_export.trace_torch_edge_mlip",
            side_effect=fake_trace,
        ),
        patch(
            "generative_compiler.mlip.cuda_export.compile_mlip_cuda_bundle",
            side_effect=fake_compile,
        ),
    ):
        b1 = gmd.torch_potential(
            Pair(1.0), rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        b1_dup = gmd.torch_potential(
            Pair(1.0), rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        b2 = gmd.torch_potential(
            Pair(2.0), rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )

        assert b1.so_path == b1_dup.so_path
        assert b1.so_path != b2.so_path
        assert trace_calls == 2

        # Opaque non-fingerprintable module attribute must bypass cache reuse unless cache_key is supplied.
        op1 = gmd.torch_potential(
            PairWithOpaque(1.0), rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        op2 = gmd.torch_potential(
            PairWithOpaque(2.0), rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        assert op1.so_path != op2.so_path
        assert trace_calls == 4

        # Explicit user cache_key enables cache reuse for opaque objects.
        ok1 = gmd.torch_potential(
            PairWithOpaque(1.0),
            rcut=5.0,
            species=("Ar",),
            cache_dir=tmp_path,
            cache_key="pair-v1",
        )
        ok2 = gmd.torch_potential(
            PairWithOpaque(1.0),
            rcut=5.0,
            species=("Ar",),
            cache_dir=tmp_path,
            cache_key="pair-v1",
        )
        assert ok1.so_path == ok2.so_path
        assert trace_calls == 5


@pytest.mark.gpu
@pytest.mark.cuda_compiler
def test_torch_potential_distinct_static_scales_cuda_parity(tmp_path: Path) -> None:
    """Compile two Pair(scale) models with identical state_dict on CUDA and verify distinct E & F."""
    import generativemd as gmd

    class Pair(torch.nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.k = torch.nn.Parameter(torch.tensor(0.25))
            self.scale = scale

        def forward(
            self,
            ev: torch.Tensor,
            di: torch.Tensor,
            si: torch.Tensor,
            dt: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            r2 = (ev * ev).sum(dim=-1)
            e_edge = 0.5 * self.scale * self.k * r2
            atom_e = torch.zeros(dt.shape[0], dtype=ev.dtype)
            atom_e = atom_e.index_add(0, di, e_edge)
            return atom_e.sum(), atom_e

    s = gmd.System(
        symbols=["Ar", "Ar"],
        positions=np.array([[1.0, 1.0, 1.0], [2.5, 1.0, 1.0]], dtype=np.float64),
        box=(12.0, 12.0, 12.0),
    )
    b1 = gmd.torch_potential(
        Pair(1.0), rcut=5.0, species=("Ar",), precision="fp64", cache_dir=tmp_path
    )
    b2 = gmd.torch_potential(
        Pair(2.0), rcut=5.0, species=("Ar",), precision="fp64", cache_dir=tmp_path
    )
    b2_clean = gmd.torch_potential(
        Pair(2.0),
        rcut=5.0,
        species=("Ar",),
        precision="fp64",
        cache_dir=tmp_path / "clean",
    )
    assert b1.so_path != b2.so_path

    with gmd.Simulation(s, b1, device="cuda") as sim1:
        e1, f1, _ = sim1.eval(compute_virial=False)
    with gmd.Simulation(s, b2, device="cuda") as sim2:
        e2, f2, _ = sim2.eval(compute_virial=False)
    with gmd.Simulation(s, b2_clean, device="cuda") as sim_clean:
        e2_c, f2_c, _ = sim_clean.eval(compute_virial=False)

    np.testing.assert_allclose(e2, 2.0 * e1, rtol=1e-10)
    np.testing.assert_allclose(f2, 2.0 * f1, rtol=1e-10)
    np.testing.assert_allclose(e2, e2_c, rtol=1e-12)
    np.testing.assert_allclose(f2, f2_c, rtol=1e-12)
