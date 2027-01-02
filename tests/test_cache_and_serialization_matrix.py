"""Adversarial compiler cache-collision matrix across custom, PyTorch, and JAX potentials.

Ensures distinct energy functions NEVER silently reuse one compiled bundle while identical
models deterministically hit the disk cache without re-tracing.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import generativemd as gmd
import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

_GLOBAL_SCALE = 1.0


class _OpaqueObject:
    """Non-fingerprintable custom Python object whose identity cannot be safely cached."""

    def __init__(self, factor: float) -> None:
        self.factor = factor


def _make_mock_compiler() -> tuple[
    dict[str, int],
    Callable[..., tuple[SimpleNamespace, SimpleNamespace]],
    Callable[..., SimpleNamespace],
]:
    state = {"traces": 0}

    def fake_trace(
        *args: Any, **kwargs: Any
    ) -> tuple[SimpleNamespace, SimpleNamespace]:
        del args, kwargs
        state["traces"] += 1
        return SimpleNamespace(weight_feeds={}), SimpleNamespace()

    def fake_compile(
        traced: Any,
        spec: Any,
        out_dir: str | Path,
        *,
        model_id: str,
        **kwargs: Any,
    ) -> SimpleNamespace:
        del traced, spec, kwargs
        so_path = Path(out_dir) / f"{model_id}.so"
        so_path.write_bytes(f"bundle-{state['traces']}".encode())
        return SimpleNamespace(so_path=str(so_path))

    return state, fake_trace, fake_compile


def test_custom_potential_adversarial_cache_matrix(tmp_path: Path) -> None:
    """Test custom_potential cache against large array closures, globals, modes, opaque state & v1 dirs."""
    state, fake_trace, fake_compile = _make_mock_compiler()

    # Large arrays (>1000 elements) have truncated repr() — middle elements must still affect cache key!
    arr_a = np.zeros(2000, dtype=np.float64)
    arr_b = np.zeros(2000, dtype=np.float64)
    arr_b[1000] = 1.0

    def make_pair(table: np.ndarray) -> Callable[[Any, Any, Any], Any]:
        def pot(r: Any, ti: Any, tj: Any) -> Any:
            del ti, tj
            return table[1000] * r * r

        return pot

    def global_pot(r: Any, ti: Any, tj: Any) -> Any:
        del ti, tj
        return _GLOBAL_SCALE * r * r

    def make_opaque(cfg: _OpaqueObject) -> Callable[[Any, Any, Any], Any]:
        def pot(r: Any, ti: Any, tj: Any) -> Any:
            del ti, tj
            return cfg.factor * r * r

        return pot

    with (
        patch("generativemd.core.compiler.detect_cuda_arch", return_value="120"),
        patch(
            "generativemd.core.compiler._compiler_supports_fp64_cuda", return_value=True
        ),
        patch("generative_compiler.mlip.spec.trace_edge_mlip", side_effect=fake_trace),
        patch(
            "generative_compiler.mlip.cuda_export.compile_mlip_cuda_bundle",
            side_effect=fake_compile,
        ),
    ):
        # 1. Identical large array closure hits cache; differing middle element MUST miss.
        b_a1 = gmd.custom_potential(
            make_pair(arr_a), rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        b_a2 = gmd.custom_potential(
            make_pair(arr_a.copy()), rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        b_b = gmd.custom_potential(
            make_pair(arr_b), rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        assert b_a1.so_path == b_a2.so_path
        assert b_a1.so_path != b_b.so_path
        assert b_a1.so_path is not None
        assert "_v2_" in b_a1.so_path.parent.name
        assert state["traces"] == 2

        # 2. Mutated module global referenced by function MUST miss.
        global _GLOBAL_SCALE
        try:
            _GLOBAL_SCALE = 1.0
            bg1 = gmd.custom_potential(
                global_pot, rcut=5.0, species=("Ar",), cache_dir=tmp_path
            )
            _GLOBAL_SCALE = 3.0
            bg2 = gmd.custom_potential(
                global_pot, rcut=5.0, species=("Ar",), cache_dir=tmp_path
            )
            assert bg1.so_path != bg2.so_path
            assert state["traces"] == 4
        finally:
            _GLOBAL_SCALE = 1.0

        # 3. Precision change MUST miss.
        bg_fp64 = gmd.custom_potential(
            global_pot, rcut=5.0, species=("Ar",), precision="fp64", cache_dir=tmp_path
        )
        assert bg_fp64.so_path != bg1.so_path
        assert state["traces"] == 5

        # 4. Opaque closure bypasses cache unless explicit cache_key is supplied.
        op1 = gmd.custom_potential(
            make_opaque(_OpaqueObject(1.0)),
            rcut=5.0,
            species=("Ar",),
            cache_dir=tmp_path,
        )
        op2 = gmd.custom_potential(
            make_opaque(_OpaqueObject(2.0)),
            rcut=5.0,
            species=("Ar",),
            cache_dir=tmp_path,
        )
        assert op1.so_path != op2.so_path
        assert state["traces"] == 7

        ok1 = gmd.custom_potential(
            make_opaque(_OpaqueObject(1.0)),
            rcut=5.0,
            species=("Ar",),
            cache_dir=tmp_path,
            cache_key="op-k",
        )
        ok2 = gmd.custom_potential(
            make_opaque(_OpaqueObject(1.0)),
            rcut=5.0,
            species=("Ar",),
            cache_dir=tmp_path,
            cache_key="op-k",
        )
        assert ok1.so_path == ok2.so_path
        assert state["traces"] == 8


def test_torch_potential_adversarial_cache_matrix(tmp_path: Path) -> None:
    """Test torch_potential cache against static attrs, buffers, child activations, forward overrides & opaque state."""
    torch = pytest.importorskip("torch")
    state, fake_trace, fake_compile = _make_mock_compiler()

    class ConfigurablePair(torch.nn.Module):
        def __init__(self, scale: float, buf_val: float, act: torch.nn.Module) -> None:
            super().__init__()
            self.k = torch.nn.Parameter(torch.tensor(1.0))
            self.register_buffer("shift", torch.tensor(buf_val))
            self.act = act
            self.scale = scale

        def forward(self, ev: Any, di: Any, si: Any, dt: Any) -> Any:
            del di, si, dt
            return self.scale * self.k * self.act((ev * ev).sum() + self.shift)

    class DifferentForwardSameWeights(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.k = torch.nn.Parameter(torch.tensor(1.0))
            self.register_buffer("shift", torch.tensor(0.0))
            self.act = torch.nn.SiLU()
            self.scale = 1.0

        def forward(self, ev: Any, di: Any, si: Any, dt: Any) -> Any:
            del di, si, dt
            return 2.0 * self.scale * self.k * self.act((ev * ev).sum() + self.shift)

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
        m_base = ConfigurablePair(1.0, 0.0, torch.nn.SiLU())
        m_dup = ConfigurablePair(1.0, 0.0, torch.nn.SiLU())
        m_scale = ConfigurablePair(2.0, 0.0, torch.nn.SiLU())
        m_buf = ConfigurablePair(1.0, 0.5, torch.nn.SiLU())
        m_act = ConfigurablePair(1.0, 0.0, torch.nn.ReLU())
        m_fwd = DifferentForwardSameWeights()

        b_base = gmd.torch_potential(
            m_base, rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        b_dup = gmd.torch_potential(
            m_dup, rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        b_scale = gmd.torch_potential(
            m_scale, rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        b_buf = gmd.torch_potential(
            m_buf, rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        b_act = gmd.torch_potential(
            m_act, rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        b_fwd = gmd.torch_potential(
            m_fwd, rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )

        assert b_base.so_path == b_dup.so_path
        distinct_paths = {
            b_base.so_path,
            b_scale.so_path,
            b_buf.so_path,
            b_act.so_path,
            b_fwd.so_path,
        }
        assert len(distinct_paths) == 5
        assert state["traces"] == 5


def test_jax_potential_adversarial_cache_matrix(tmp_path: Path) -> None:
    """Test jax_potential cache against pytree keys, nesting, container types, closures & Flax attrs."""
    state, fake_trace, fake_compile = _make_mock_compiler()

    def tree_pot(p: dict[str, Any], ev: Any, di: Any, si: Any, dt: Any) -> Any:
        del di, si, dt
        return p.get("k", 0.0) * (ev * ev).sum()

    def make_closed(
        alpha: float,
    ) -> Callable[[dict[str, Any], Any, Any, Any, Any], Any]:
        def fn(p: dict[str, Any], ev: Any, di: Any, si: Any, dt: Any) -> Any:
            del di, si, dt
            return alpha * p["k"] * (ev * ev).sum()

        return fn

    with (
        patch("generativemd.core.compiler.detect_cuda_arch", return_value="120"),
        patch(
            "generativemd.compiler.jax_export.trace_jax_edge_mlip",
            side_effect=fake_trace,
        ),
        patch(
            "generative_compiler.mlip.cuda_export.compile_mlip_cuda_bundle",
            side_effect=fake_compile,
        ),
    ):
        p_k = {"k": np.asarray(1.0, dtype=np.float32)}
        p_off = {"offset": np.asarray(1.0, dtype=np.float32)}
        p_list = {
            "a": [np.asarray(1.0, dtype=np.float32), np.asarray(2.0, dtype=np.float32)]
        }
        p_tuple = {
            "a": (np.asarray(1.0, dtype=np.float32), np.asarray(2.0, dtype=np.float32))
        }
        p_nested = {"a": {"x": np.asarray(1.0, dtype=np.float32)}}

        b_k1 = gmd.jax_potential(
            tree_pot, params=p_k, rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        b_k2 = gmd.jax_potential(
            tree_pot,
            params={"k": np.asarray(1.0, dtype=np.float32)},
            rcut=5.0,
            species=("Ar",),
            cache_dir=tmp_path,
        )
        b_off = gmd.jax_potential(
            tree_pot, params=p_off, rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        b_list = gmd.jax_potential(
            tree_pot, params=p_list, rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        b_tuple = gmd.jax_potential(
            tree_pot, params=p_tuple, rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        b_nested = gmd.jax_potential(
            tree_pot, params=p_nested, rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        b_c1 = gmd.jax_potential(
            make_closed(1.0), params=p_k, rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )
        b_c2 = gmd.jax_potential(
            make_closed(2.0), params=p_k, rcut=5.0, species=("Ar",), cache_dir=tmp_path
        )

        assert b_k1.so_path == b_k2.so_path
        assert (
            len(
                {
                    b_k1.so_path,
                    b_off.so_path,
                    b_list.so_path,
                    b_tuple.so_path,
                    b_nested.so_path,
                    b_c1.so_path,
                    b_c2.so_path,
                }
            )
            == 7
        )
        assert state["traces"] == 7

        # Optional Flax linen.Module hyperparameter sensitivity & identical-instance cache hit.
        try:
            nn: Any = importlib.import_module("flax.linen")
            import jax
            import jax.numpy as jnp
        except ImportError:
            return

        class ParamFlaxPot(nn.Module):
            rcut: float = 5.0
            scale: float = 1.0

            @nn.compact
            def __call__(self, ev: Any, di: Any, si: Any, dt: Any) -> Any:
                del di, si, dt
                r = jnp.sqrt(jnp.sum(ev * ev, axis=-1) + 1e-8)
                return self.scale * jnp.sum(nn.Dense(2)(r[:, None]))

        ev = jnp.ones((3, 3), dtype=jnp.float32)
        di = jnp.zeros((3,), dtype=jnp.int32)
        v = ParamFlaxPot(scale=1.0).init(jax.random.PRNGKey(0), ev, di, di, di)
        bf1 = gmd.jax_potential(
            ParamFlaxPot(scale=1.0), params=v, species=("Ar",), cache_dir=tmp_path
        )
        bf1_dup = gmd.jax_potential(
            ParamFlaxPot(scale=1.0), params=v, species=("Ar",), cache_dir=tmp_path
        )
        bf2 = gmd.jax_potential(
            ParamFlaxPot(scale=2.0), params=v, species=("Ar",), cache_dir=tmp_path
        )
        assert bf1.so_path == bf1_dup.so_path
        assert bf1.so_path != bf2.so_path
        assert state["traces"] == 9
