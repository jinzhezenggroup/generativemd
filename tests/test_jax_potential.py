"""Tests for gmd.jax_potential and zero-Array-API JAX/Flax MLIP adapters."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import generativemd as gmd
import numpy as np
import pytest
from generativemd.core.compiler import _hash_jax_target
from generativemd.core.jax_adapters import JAX_ADAPTERS, adapt_jax_mlip


def test_adapt_jax_callable_and_bound_params() -> None:
    def pair_fn(params, ev, di, si, dt):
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
        def __call__(self, ev, di, si, dt):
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
    assert "flax" in JAX_ADAPTERS and "grace" in JAX_ADAPTERS

    def fn(params, ev, di, si, dt):
        return params["w"] * ev.sum()

    p1 = {"w": np.asarray([1.0, 2.0], dtype=np.float32)}
    p2 = {"w": np.asarray([1.0, 3.0], dtype=np.float32)}
    assert _hash_jax_target(fn, p1, fn) != _hash_jax_target(fn, p2, fn)

    # Verify gmd.jax_potential returns cached .so without invoking compiler when hit.
    def fake_trace(*args, **kwargs):
        raise AssertionError("Should not trace on cache hit")

    with patch("generativemd.core.compiler.detect_cuda_arch", return_value="120"):
        edge_fn, rc, sp, arch = adapt_jax_mlip(fn, params=p1, rcut=5.0, species=("H", "O"))
        tag = arch.replace("-", "_")
        h = _hash_jax_target(fn, p1, edge_fn)
        import hashlib
        import json

        payload = json.dumps(
            {
                "target_hash": h,
                "tag": tag,
                "rcut": rc,
                "species": sp,
                "precision": "fp32",
                "archs": ("120",),
                "auto_tabulate": None,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        out_dir = tmp_path / f"jax_{tag}_fp32_{digest}"
        out_dir.mkdir(parents=True)
        so_file = out_dir / f"gmd_jax_{tag}_{digest}.so"
        so_file.write_bytes(b"fake-so")

        bundle = gmd.jax_potential(
            fn,
            params=p1,
            rcut=5.0,
            species=("H", "O"),
            precision="fp32",
            cache_dir=tmp_path,
        )
        assert bundle.so_path == so_file.resolve()
