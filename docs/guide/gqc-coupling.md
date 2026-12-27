# Coupling Architecture with `generative-compiler` & `GenerativeQC`

`GenerativeMD`, [`GenerativeQC`](https://github.com/jinzhezenggroup/generativeqc), and `DeePMD-kit` all share the standalone **[`generative-compiler`](https://github.com/jinzhezenggroup/generative-compiler)** (`Apache-2.0 WITH LLVM-exception`) at compile time while staying **zero-dependency decoupled at runtime** across a tiny, stable **5-function C ABI (`mlip_cuda.h`)**.

```text
═══════════════════════ 1. COMPILE TIME (Workstation / Login Node) ═══════════════════════

  generativemd.potentials (pure Array-API frontends)
        │  registered via Python entry points:
        ▼  [project.entry-points."generative_compiler.mlip.frontends"]
  generative_compiler.mlip.spec (trace_edge_mlip / symbolic (N, E) ArrayApiTracer)
        │  symbolic forward energy E({r_ij}) + composable reverse/forward AD
        ▼
  generative_compiler.tensor (Unified TensorIR + Dynamic CUDA/CPU/WASM/WebGPU AOT)
        │  • Shared 4-stream CUDA Graph DAG scheduler
        │  • CSR / InlineEdgeBSS spline edge fusion & NodeLocal SMEM fusion
        │  • Dynamic-M & Dynamic-K cuBLAS GEMMs + 2D dynamic-axis reductions
        │  • Single-kernel FP32 / FP16 Tensor Core MMA fused residual MLPs
        ▼
  Standalone AOT Bundle:  <model>.so (~1 MB)  [+ optional <model>.weights.bin]

═══════════════════════ 2. RUNTIME (Workstation or Air-Gapped HPC) ═══════════════════════

  gmd / libgmd_core.so (C++17 / CUDA / OpenMP / MPI+TCP MD Engine)
        │  dlopen("<model>.so") — ZERO generative-compiler, PyTorch, or Python needed!
        │  Zero-copy GPU device-pointer handoff (gqc_mlip_cuda_nlist_view_t):
        │    • d_x, d_type, CELL_AUTO 3D cell-list CSR or external CSR
        │    • ago > 0 CUDA Graph replay + newton_pair multi-node ghost forces
        ▼
  gqc_mlip_cuda_eval_device(...)  ──►  d_f [N_all, 3], E_total, Virial_6 on GPU
```

---

## 1. Compile-Time Bidirectional Plugin & `TensorIR` Coupling

At compile time (when calling `gmd.potential("model.pt")` in Python or `gmd-py compile` on the CLI), the two repositories interact in **both directions**:

1. **`GenerativeMD` $\to$ `GenerativeQC` (Entry-Point Potential Frontends)**:
   - Core `GenerativeQC` remains lightweight and model-agnostic: it ships only the symbolic `(N, E)` edge-graph tracer (`trace_edge_mlip`), the native Array-API DeePMD `dpmodel` bridge, and the `TensorIR` compiler.
   - `GenerativeMD` registers all **{{ n_potentials }} canonical MLIP, pairwise, many-body metal/ceramic, SAPT/DMFF, and reactive potential frontends** (with a single unified `deepmd` frontend handling DPA4C, DPA4, DPA-4.5, DPA3 & SeA) into `GenerativeQC`'s plugin registry via standard Python packaging metadata in `pyproject.toml`:
     ```toml
     [project.entry-points."generativeqc.mlip.frontends"]
     deepmd = "generativemd.potentials.deepmd:load_and_trace_deepmd"
     mace   = "generativemd.potentials.mace:_load_and_trace_mace"
     nep    = "generativemd.potentials.nep:_load_and_trace_nep"
     meam   = "generativemd.potentials.meam:load_and_trace_meam"
     rebo   = "generativemd.potentials.rebo:load_and_trace_rebo"
     # ... (1-to-1 canonical entry points matching generativemd.potentials)
     ```
   - Every frontend is written purely in Python Array-API operations over `EdgeGraphInputs` — **no frontend contains handwritten CUDA kernels**.

2. **`GenerativeQC` $\to$ `GenerativeMD` (Shared DFT/MLIP `TensorIR` Compiler)**:
   - `generativemd.compiler.potential(...)` invokes `generativeqc.mlip.cuda_export.export_mlip_cuda(...)`, lowering the traced energy graph through **`generativeqc_compiler.tensor`** — the **exact same compiler infrastructure** that compiles quantum-chemistry HF/DFT/post-HF tensor contractions in `GenerativeQC`.
   - Compiler optimizations written once in `generativeqc_compiler.tensor` (such as the 4-stream CUDA DAG scheduler, NodeLocal shared-memory fusion, sparse static `einsum` contraction, and Tensor Core MMA fusion) accelerate both quantum chemistry in `GenerativeQC` and all {{ n_potentials }} interatomic potential frontends in `GenerativeMD`.
   - Compiled `.so` bundles are deterministically cached under `~/.cache/generativemd` (or `$GMD_CACHE_DIR`) keyed by checkpoint digest, element subset, precision mode, and target SM architecture.

---

## 2. Runtime Zero-Dependency C ABI Coupling (`mlip_cuda.h`)

Once `<model>.so` is compiled, **all runtime dependency on `generativeqc` (and even Python itself) disappears**:

- **`dlopen` over 5 Pure-C Symbols**: `libgmd_core.so` dynamically loads `<model>.so` using only the five functions defined in `<generativeqc/c_api/mlip_cuda.h>` (`GQC_MLIP_CUDA_ABI_VERSION == 1`):
  - `gqc_mlip_cuda_abi_version()` & `gqc_mlip_cuda_model_info()` — queries cutoff radius $r_{\text{cut}}$, supported element table, precision mode, and capability bitmask (`GQC_MLIP_CUDA_CAP_CELL_AUTO`, `CUDA_GRAPH`, `VIRIAL`, `ATOM_ENERGY`).
  - `gqc_mlip_cuda_create(weights_path, device_id)` & `gqc_mlip_cuda_destroy(ctx)` — initializes GPU constant/static arenas, repacked spline tables, and CUDA streams/graphs once at simulation startup.
  - `gqc_mlip_cuda_eval_device(ctx, &nlist_view, d_f, d_eatom, h_etotal, h_virial6, stream)` — executes the potential completely on GPU.
- **Zero-Copy GPU Pointer Handoff & `CELL_AUTO` / CUDA Graph Replay**:
  - `libgmd_core.so` never copies atomic coordinates or forces back and forth to the CPU between MD steps. It passes its resident device pointers (`d_x`, `d_type`, `d_f`) directly inside `gqc_mlip_cuda_nlist_view_t`.
  - When `<model>.so` advertises `GQC_MLIP_CUDA_CAP_CELL_AUTO`, `<model>.so` builds its own 32-bucket radial-sorted CSR neighbor list directly from `d_x` on GPU (`GQC_MLIP_NLIST_LAYOUT_CELL_AUTO`) on rebuild steps (`ago == 0`) and replays its captured multi-stream **CUDA Graph** on cached steps (`ago > 0`).
  - Under Multi-Node 3D Brick Spatial Domain Decomposition (`gmd.DistributedSimulation` / `--dist mpi|tcp`), `libgmd_core.so` sets `newton_pair = 1` with `nlocal < nall`, evaluates `<model>.so` over owned + halo ghost atoms, and folds remote ghost forces back across the 6 brick faces to machine precision.

---

## 3. Current Boundary Between QC Electronic Structure and MD

:::{note}
**What is coupled today vs. electronic-structure `AIMD` / `QM/MM`**:
- **Coupled today (Compiler & AOT Potential C ABI)**: `GenerativeQC` serves as the **AOT Array-API / `TensorIR` compiler** for `GenerativeMD`, while `GenerativeMD` provides the {{ n_potentials }} canonical potential frontends and the GPU/OpenMP/Multi-Node dynamics, quantum `PIMD`, enhanced-sampling, and post-processing engine. Additionally, `GenerativeQC` DFT single-point energies and forces feed offline into `GenerativeMD`'s `CommitteeEvaluator` (`model_devi` active-learning screening) and `ForceFieldOptimizer` (parameter fitting).
- **Not yet coupled online per MD step**: `libgmd_core.so` does **not** currently invoke `GenerativeQC`'s live SCF / HF / DFT / xTB wavefunction solvers directly inside the MD time-stepping loop for Born-Oppenheimer *ab initio* MD (`AIMD`) or live electrostatic-embedding DFT `QM/MM`. Because both engines already reside on GPU and use compatible coordinate/force conventions (`Å`, `eV`, `eV/Å`), an online `GenerativeQC` electronic-structure potential adapter can plug directly into `GenerativeMD`'s L0 potential layer without changing L1–L3.
:::
