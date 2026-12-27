# Installation & Building

`GenerativeMD` consists of two decoupled components that share the same stable C ABI (`include/generativemd/gmd_c_api.h`):

1. **Native C++17 / CUDA / OpenMP / MPI+TCP Core (`libgmd_core.so` & standalone CLI `gmd`)**: Zero runtime dependency on PyTorch, Kokkos, LAMMPS, or Python. Links only the CUDA Runtime + `cuFFT`, OpenMP, `libdl`, and (optionally) MPI.
2. **Python Package (`generativemd` & helper CLI `gmd-py`)**: Provides the Python-first simulation interface (`import generativemd as gmd`), the {{ n_potentials }} canonical Array-API potential frontends (`generativemd.potentials`), AOT compilation caching via [GenerativeQC](https://github.com/jinzhezenggroup/generativeqc), DMFF/FEP solvers, and the {{ n_analyzers }} trajectory post-processing analyzers.

---

## System Requirements

- **Operating System**: Linux (`x86_64` or `aarch64`).
- **Compilers & Build Tools**:
  - C++17 host compiler (`GCC >= 10` or `Clang >= 14`) with OpenMP.
  - `CMake >= 3.20`.
  - *(Optional for GPU acceleration)* `CUDA Toolkit >= 11.8` (`CUDA 12.4–12.9+` recommended; `CUDA >= 12.8` required for Blackwell `sm_120`). When CUDA is absent or disabled (`-DGMD_ENABLE_CUDA=OFF`), CMake automatically builds the full-featured multi-core OpenMP CPU `libgmd_core.so` & `gmd` CLI.
  - *(Optional)* `ccache` (automatically detected by CMake to accelerate repeated C++/CUDA builds).
  - *(Optional)* Any MPI implementation (`OpenMPI`, `MPICH`, `Intel MPI`, or `Cray MPICH`) for native MPI multi-node execution. Even without MPI, `GenerativeMD` includes a **built-in zero-dependency POSIX TCP multi-node backend** out of the box.
- **Python** *(optional on air-gapped compute nodes when running `gmd` with precompiled `.so` bundles)*:
  - `Python >= 3.11` and `NumPy >= 1.26`.

---

## 1. Build the Native Engine (`libgmd_core.so` & `gmd`)

Clone the repository and configure CMake (CUDA is auto-detected with portable multi-architecture defaults when `CMAKE_CUDA_ARCHITECTURES` is omitted, or pass `-DGMD_ENABLE_CUDA=OFF` for a pure CPU OpenMP build):

```bash
git clone https://github.com/jinzhezenggroup/generativemd.git
cd generativemd

# Auto-detect CUDA (defaults to "80-real;86-real;89-real;90-real;120-real;120-virtual" on CUDA >= 12.8,
# or "70-real;80-real;86-real;89-real;90-real;90-virtual" on older CUDA)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8

# Or build a CPU-only OpenMP core on laptops / CI runners without CUDA:
cmake -S . -B build-cpu -DGMD_ENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j 8
```

Verify the standalone executable:

```bash
./build/gmd --version
# GenerativeMD (gmd) 0.2.0 (ABI v1, CUDA=enabled, MPI=enabled)
```

### Selecting `CMAKE_CUDA_ARCHITECTURES`

Pass the SM architecture number matching your NVIDIA GPU (or a semicolon-separated list for portable multi-GPU binaries):

| GPU Family | Example GPUs | `-DCMAKE_CUDA_ARCHITECTURES=...` |
| :--- | :--- | :--- |
| **Ampere** | A100, RTX 3090 / A6000 | `80` (A100) or `86` (RTX 3090) |
| **Ada Lovelace** | RTX 4090, L40S | `89` |
| **Hopper** | H100, H200, GH200 | `90` |
| **Blackwell** | RTX 5090, B200 | `120` (RTX 5090) or `100` (B200) |
| **Multi-Architecture Fatbinary** | Cluster spanning A100 + H100 + RTX 5090 | `"80;89;90;120"` |

### CMake Build Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `GMD_ENABLE_CUDA` | `ON` | Auto-detect the CUDA compiler and toolkit; set `OFF` to force a CPU-only OpenMP build even when CUDA is installed. |
| `CMAKE_CUDA_ARCHITECTURES` | Auto multi-arch (`"80-real;86-real;89-real;90-real;120-real;120-virtual"` for CUDA $\ge 12.8$, else `"70-real;80-real;86-real;89-real;90-real;90-virtual"`) | Target CUDA SM architecture(s) (`80`, `89`, `90`, `120`, etc.). |
| `GMD_ENABLE_MPI` | `ON` | Auto-detect `MPI_CXX` (`find_package(MPI QUIET)`); compiles native MPI transport when found and gracefully falls back to zero-dep TCP when absent. |
| `CMAKE_CXX_COMPILER_LAUNCHER` | Auto `ccache` | Automatically set to `ccache` if `ccache` is on `PATH`. |
| `CMAKE_CUDA_COMPILER_LAUNCHER` | Auto `ccache` | Automatically set to `ccache` if `ccache` is on `PATH`. |

:::{note}
`GenerativeMD` ships `<generativeqc/c_api/mlip_cuda.h>` directly inside `include/`, so building `libgmd_core.so` and `gmd` does **not** require a `GenerativeQC` source checkout on HPC compute nodes.
:::

---

## 2. Install `generativemd` & `generative-compiler`

### A. Quick Install from PyPI (Recommended — Universal Multi-Arch CUDA + CPU Wheel)

`generativemd` ships a single universal Linux wheel bundling `libgmd_core.so` (multi-arch `sm_80/86/89/90/120` + PTX with static `libcudart` and lazy `dlopen` `libcufft`, so one wheel runs seamlessly on both CPU-only Linux hosts and NVIDIA GPUs), the standalone `gmd` CLI, and `generative-compiler`:

```bash
python -m pip install generativemd

# Optional: add pip-managed cuFFT for GPU Smooth PME on hosts without a system CUDA Toolkit
python -m pip install "generativemd[cuda]"

# Verify installation
gmd --version
```

### B. Build & Install from Source (Editable / Custom CMake / MPI)

`pip install` uses `scikit-build-core` to automatically invoke CMake and bundle `libgmd_core.so` and `gmd`:

```bash
git clone https://github.com/jinzhezenggroup/generativemd.git
cd generativemd
python -m pip install .
# Editable developer install:
python -m pip install -e ".[dev]"
# Pass CMake options via CMAKE_ARGS if desired (e.g. CPU-only build):
CMAKE_ARGS="-DGMD_ENABLE_CUDA=OFF" python -m pip install .
```

### C. Standalone TensorIR Compiler (`generative-compiler`)

Whenever you AOT-compile an Array-API potential or MLIP checkpoint (`gmd.potential("model.pt")`, `gmd.potential("si", frontend="sw")`, or `gmd-py compile`) into a native CUDA `<model>.so` bundle, `GenerativeMD` uses the standalone **[`generative-compiler`](https://github.com/jinzhezenggroup/generative-compiler)** (`Apache-2.0 WITH LLVM-exception`) plus `nvcc` from your local CUDA Toolkit (`which nvcc`).

1. **Option 1 — Bundled Automatically via `pip install generativemd` (Default)**:
   `generative-compiler` is a default pure-Python dependency of `generativemd` (zero CMake quantum-chemistry build required):
   ```bash
   python -m pip install generativemd
   ```

2. **Option 2 — Link a Local Checkout (`gmd-py setup-compiler`)**:
   ```bash
   gmd-py setup-compiler --src /path/to/generative-compiler
   ```

3. **Option 3 — Air-Gapped Compute Nodes / Precompiled `.so` / Pure Classical MM (No Compiler Needed)**:
   If a machine only executes precompiled `<model>.so` bundles (`gmd run sim.toml` or `gmd.potential("model.so")`) or classical AMBER / GROMACS / DMFF topologies, the standalone `gmd` binary runs with **zero Python or compiler dependencies**.

Verify that `nvcc`, `generative-compiler`, and all {{ n_potentials }} `GenerativeMD` potential frontends are active:

```bash
nvcc --version
python -c "import generative_compiler.mlip; print(generative_compiler.mlip.spec.list_mlip_frontends())"
```

### D. Optional Third-Party Checkpoint Loader Extras

Core simulations, force fields (`lj`, `sw`, `eam`, `tersoff`, `reaxff`, `born_mayer_tt`), NEP `.txt` models, DMFF XML, FEP/MBAR, PIMD, enhanced sampling, and all 13 post-processing analyzers require **only `numpy`**.

To trace and AOT-compile PyTorch- or JAX-based MLIP checkpoints (`.pt` / `.model` / Flax), install the matching optional dependency group on the **compilation machine** (once compiled to `<model>.so`, PyTorch and JAX are **never** needed at MD runtime!):

```bash
# DeePMD-kit checkpoints (DPA4C, DPA4, DPA-4.5, SeA .pt / .pth)
python -m pip install "generativemd[deepmd]"

# Any PyTorch MLIP (MACE, NequIP, Allegro, SevenNet, Orb, MatterSim, PET, FAIRChem, TorchANI)
python -m pip install "generativemd[torch]"
python -m pip install "generativemd[mace]"
python -m pip install "generativemd[sevennet,orb]"

# Any JAX / Flax / GRACE MLIP
python -m pip install "generativemd[jax]"

# Development (pytest, ruff) & Documentation (Sphinx, MyST)
python -m pip install -e ".[dev,docs]"
```

---

## 3. Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GMD_CORE_LIB` | Auto-discovered (`build/libgmd_core.so`) | Explicit path to `libgmd_core.so` when installed outside the source tree. |
| `GMD_CACHE_DIR` | `~/.cache/generativemd` | Disk cache directory for AOT-compiled `<model>.so` & `.weights.bin` bundles. |
| `GMD_CUDA_ARCH` | Auto-detected via `nvidia-smi` | Override target SM architecture (e.g. `90` when cross-compiling on a CPU login node for H100 compute nodes). |
| `OMP_NUM_THREADS` | All available CPU cores | Default thread count for `device="cpu"` when `threads` is not explicitly specified. |
| `MASTER_ADDR` / `MASTER_PORT` | `127.0.0.1` / `29500` | Rendezvous endpoint for zero-dependency multi-node `TCP` distributed runs. |
| `WORLD_SIZE` / `RANK` / `LOCAL_RANK` | Auto-detected from MPI / Slurm | Process rank topology for zero-dependency multi-node `TCP` distributed runs. |

---

## 4. Build the Documentation Locally

```bash
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` in any browser to browse the full manual.
