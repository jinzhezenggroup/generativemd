# Agent Instructions for GenerativeMD

## Repository Architecture & Coupling with `generative-compiler`

`GenerativeMD` (`jinzhezenggroup/generativemd`) is split across two tightly coordinated repositories:

1. **`generativemd` (this repository)**:
   - Native C++17 / CUDA / OpenMP / MPI simulation engine (`libgmd_core.so`, `gmd` CLI) under `include/` and `src/`.
   - Python API (`Simulation`, `System`, `PotentialBundle`, integrators, minimizers, enhanced sampling, PIMD, analysis) under `python/generativemd/`.
   - Built-in Array-API potential frontends (`deepmd`, `nep`, classical/many-body/reactive FFs, `dftd3`/`dftd4`) under `python/generativemd/potentials/`.
   - High-level AOT compilation orchestration, disk caching, and `torch_potential`/`jax_potential` wrappers in `python/generativemd/core/compiler.py`.

2. **`generative-compiler` (`jinzhezenggroup/generative-compiler`, sibling checkout typically at `../generative-compiler`)**:
   - Owns the shared TensorIR graph/IR, symbolic reverse-mode AD, dynamic `(N, E)` / `(N, M)` planning, kernel fusion, and code generation backends (`cuda_resident_dynamic_emit.py`, `cpu_resident_dynamic_emit.py`, `webgpu_emit.py`).
   - Owns the standalone MLIP AOT exporters and model-agnostic C ABI bridges under `generative_compiler/mlip/` (e.g., `cuda_export.py`, `cpu_export.py`, `universal_export.py`, `wasm_export.py`) and `include/generative_compiler/c_api/mlip_cuda.h`.
   - Owns the unmodified PyTorch (`torch_fx`) and JAX (`jax_jaxpr`) tracing frontends.

### When to Modify `generative-compiler` vs. `generativemd`

When resolving issues or implementing new features, **do not work around compiler limitations with fragile hacks in `generativemd`** if the root cause belongs in `generative-compiler`:

- **Modify `generative-compiler` (and open a corresponding PR there)** when the task involves:
  - Precision modes in dynamic TensorIR emission (e.g., `fp64` GEMM/weight/kernel emission in `cuda_resident_dynamic_emit.py` or `cpu_resident_dynamic_emit.py`).
  - Compilation targets and MLIP AOT exporters (e.g., adding or extending OpenMP CPU `.so` emission or C ABI bridge codegen under `generative_compiler/mlip/`).
  - TensorIR operators, symbolic AD rules, fusion passes, or `torch_fx` / `jax_jaxpr` tracing blockers.
- **Modify `generativemd`** for MD engine integrators/minimizers, neighbor lists, CPU/GPU runtime `dlopen` loading, potential math/parameter frontends (e.g., `deepmd`, `dftd3`), Python API, CLI/TOML, docs, and tests.
- Whenever `generativemd` adopts a newly added `generative-compiler` capability, keep graceful version/capability detection and clear error messages so users on an older installed `generative-compiler` get an actionable upgrade message rather than an opaque internal crash.

## Build, Test, and ABI Guidelines

- **Keep C ABI synchronized**: Any change to `include/generativemd/gmd_c_api.h` must be mirrored in `python/generativemd/core/simulation.py` (`ctypes` struct fields/types) and verified against both GPU (`src/engine/gmd_engine.cpp`) and CPU (`src/engine/gmd_cpu_engine.hpp`) engines.
- **Compilation cache**: Prefer `ccache` (`CMAKE_CXX_COMPILER_LAUNCHER=ccache`, `CMAKE_CUDA_COMPILER_LAUNCHER=ccache`) for CMake builds.
- **GPU execution**: On Slurm clusters, run all real-GPU tests, benchmarks, and sanitizers through `srun` with an explicit finite `--time` and compatible `--gres`; do not bypass Slurm device visibility.
- **CPU parity**: New MD features (minimizers, barostats, MLIP evaluation) should work on both the CUDA GPU backend and the OpenMP CPU backend whenever feasible, including CPU-only builds (`-DGMD_ENABLE_CUDA=OFF`).
