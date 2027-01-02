"""PyTorch FX and JAX Jaxpr MLIP tracing frontends for GenerativeMD.

The core MLIP TensorIR graph builders, optimizations, and AOT CPU/CUDA/universal
export emitters live canonically in :mod:`generative_compiler.mlip`. This
package provides the framework-specific edge-graph tracing bridges owned by
GenerativeMD.
"""

from __future__ import annotations

from .jax_export import trace_jax_edge_mlip
from .torch_export import trace_torch_edge_mlip, unscript_e3nn_module

__all__ = [
    "trace_jax_edge_mlip",
    "trace_torch_edge_mlip",
    "unscript_e3nn_module",
]
