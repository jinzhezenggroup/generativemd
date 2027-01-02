"""Tests for gmd.jax_potential and zero-Array-API JAX/Flax MLIP adapters."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import generativemd as gmd
import numpy as np
import pytest
from generativemd.core.compiler import _hash_jax_target
from generativemd.core.jax_adapters import JAX_ADAPTERS, adapt_jax_mlip

if TYPE_CHECKING:
    from typing import Any


def test_adapt_jax_callable_and_bound_params() -> None:
    def pair_fn(params: dict[str, Any], ev: Any, di: Any, si: Any, dt: Any) -> Any:
        return params["scale"] * (ev**2).sum()

    edge_fn, rc, sp, arch = adapt_jax_mlip(
        pair_fn,
        params={"scale": np.asarray(1.5, dtype=np.float32)},
        rcut=4.5,
        species=["H", "O"],
    )
    assert rc == 4.5
    assert sp == ("H", "O")
    assert arch == "jax-pair_fn"
    val = edge_fn(np.ones((4, 3), dtype=np.float32), None, None, None)
    assert pytest.approx(float(val)) == 18.0


def test_adapt_jax_flax_linen_module() -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    nn = pytest.importorskip("flax.linen")

    class TinyFlaxPot(nn.Module):
        rcut: float = 5.0

        @nn.compact
        def __call__(self, ev: Any, di: Any, si: Any, dt: Any) -> tuple[Any, Any]:
            r = jnp.sqrt(jnp.sum(ev * ev, axis=-1) + 1e-8)
            h = nn.Dense(4)(r[:, None])
            agg = jax.ops.segment_sum(h, di, num_segments=dt.shape[0])
            e_atom = jnp.sum(agg, axis=-1)
            return jnp.sum(e_atom), e_atom

    mod = TinyFlaxPot()
    ev = jnp.ones((5, 3), dtype=jnp.float32)
    di = jnp.arange(5, dtype=jnp.int32) % 3
    si = (jnp.arange(5, dtype=jnp.int32) + 1) % 3
    dt = jnp.zeros((3,), dtype=jnp.int32)
    variables = mod.init(jax.random.PRNGKey(0), ev, di, si, dt)

    edge_fn, rc, sp, arch = adapt_jax_mlip(mod, params=variables, species=("H", "O"))
    assert rc == 5.0
    assert sp == ("H", "O")
    assert arch == "jax-flax-tinyflaxpot"
    tot, atom_e = edge_fn(ev, di, si, dt)
    assert atom_e.shape == (3,)
    assert np.isfinite(float(tot))


def test_jax_potential_cache_hit_and_hash_sensitivity(tmp_path: Path) -> None:
    from types import SimpleNamespace

    assert "flax" in JAX_ADAPTERS and "grace" in JAX_ADAPTERS

    def fn(params: dict[str, Any], ev: Any, di: Any, si: Any, dt: Any) -> Any:
        return params.get("k", 0.0) * (ev * ev).sum()

    p1 = {"k": np.asarray(1.0, dtype=np.float32)}
    p2 = {"k": np.asarray(2.0, dtype=np.float32)}
    p_other_key = {"offset": np.asarray(1.0, dtype=np.float32)}

    assert _hash_jax_target(fn, p1, fn) != _hash_jax_target(fn, p2, fn)
    assert _hash_jax_target(fn, p1, fn) != _hash_jax_target(fn, p_other_key, fn)

    # Verify gmd.jax_potential through the public wrapper: identical params hit the cache (1 trace),
    # while distinct dict keys with identical leaf values miss and compile a distinct bundle.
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
            "generativemd.compiler.jax_export.trace_jax_edge_mlip",
            side_effect=fake_trace,
        ),
        patch(
            "generative_compiler.mlip.cuda_export.compile_mlip_cuda_bundle",
            side_effect=fake_compile,
        ),
    ):
        b1 = gmd.jax_potential(
            fn,
            params=p1,
            rcut=5.0,
            species=("H", "O"),
            precision="fp32",
            cache_dir=tmp_path,
        )
        b1_dup = gmd.jax_potential(
            fn,
            params={"k": np.asarray(1.0, dtype=np.float32)},
            rcut=5.0,
            species=("H", "O"),
            precision="fp32",
            cache_dir=tmp_path,
        )
        b_other = gmd.jax_potential(
            fn,
            params=p_other_key,
            rcut=5.0,
            species=("H", "O"),
            precision="fp32",
            cache_dir=tmp_path,
        )
        assert b1.so_path == b1_dup.so_path
        assert b1.so_path != b_other.so_path
        assert trace_calls == 2
        # Verify stale v1 namespace is invalidated by the v2 schema prefix.
        assert b1.so_path is not None
        assert "_v2_" in b1.so_path.parent.name


@pytest.mark.gpu
@pytest.mark.cuda_compiler
def test_jax_potential_distinct_pytree_keys_cuda_parity(tmp_path: Path) -> None:
    """Compile two JAX potentials with identical leaves but distinct dict keys on CUDA."""
    jnp = pytest.importorskip("jax.numpy")

    def pair(p: dict[str, Any], ev: Any, di: Any, si: Any, dt: Any) -> Any:
        r2 = jnp.sum(ev * ev, axis=-1)
        e_tot = 0.5 * p.get("k", 0.0) * jnp.sum(r2) + 0.5 * p.get(
            "offset", 0.0
        ) * 0.25 * jnp.sum(r2)
        return e_tot

    s = gmd.System(
        symbols=["Ar", "Ar"],
        positions=np.array([[1.0, 1.0, 1.0], [2.5, 1.0, 1.0]], dtype=np.float64),
        box=(12.0, 12.0, 12.0),
    )
    b_k = gmd.jax_potential(
        pair,
        params={"k": jnp.array(1.0)},
        rcut=5.0,
        species=("Ar",),
        precision="fp64",
        cache_dir=tmp_path,
    )
    b_off = gmd.jax_potential(
        pair,
        params={"offset": jnp.array(1.0)},
        rcut=5.0,
        species=("Ar",),
        precision="fp64",
        cache_dir=tmp_path,
    )
    b_off_clean = gmd.jax_potential(
        pair,
        params={"offset": jnp.array(1.0)},
        rcut=5.0,
        species=("Ar",),
        precision="fp64",
        cache_dir=tmp_path / "clean",
    )
    assert b_k.so_path != b_off.so_path

    with gmd.Simulation(s, b_k, device="cuda") as sim_k:
        ek, fk, _ = sim_k.eval(compute_virial=False)
    with gmd.Simulation(s, b_off, device="cuda") as sim_off:
        eo, fo, _ = sim_off.eval(compute_virial=False)
    with gmd.Simulation(s, b_off_clean, device="cuda") as sim_clean:
        eo_c, fo_c, _ = sim_clean.eval(compute_virial=False)

    np.testing.assert_allclose(eo, 0.25 * ek, rtol=1e-10)
    np.testing.assert_allclose(fo, 0.25 * fk, rtol=1e-10)
    np.testing.assert_allclose(eo, eo_c, rtol=1e-12)
    np.testing.assert_allclose(fo, fo_c, rtol=1e-12)
