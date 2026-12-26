# Installation & Building

`GenerativeMD` consists of two decoupled components that share the same stable C ABI (`include/generativemd/gmd_c_api.h`):

1. **Native C++17 / CUDA / OpenMP / MPI+TCP Core (`libgmd_core.so` & standalone CLI `gmd`)**: Zero runtime dependency on PyTorch, Kokkos, LAMMPS, or Python. Links only the CUDA Runtime + `cuFFT`, OpenMP, `libdl`, and (optionally) MPI.
2. **Python Package (`generativemd` & helper CLI `gmd-py`)**: Provides the Python-first simulation interface (`import generativemd as gmd`), the 18 Array-API potential frontends (`generativemd.potentials`), AOT compilation caching via [GenerativeQC](https://github.com/jinzhezenggroup/generativeqc), DMFF/FEP solvers, and the 13 trajectory post-processing analyzers.

---

## System Requirements

- **Operating System**: Linux (`x86_64` or `aarch64`).
- **Compilers & Build Tools**:
  - C++17 host compiler (`GCC >= 10` or `Clang >= 14`) with OpenMP.
  - `CMake >= 3.20`.
  - `CUDA Toolkit >= 11.8` (`CUDA 12.4–12.9+` recommended; `CUDA >= 12.8` required for Blackwell `sm_120`).
  - *(Optional)* `ccache` (automatically detected by CMake to accelerate repeated C++/CUDA builds).
  - *(Optional)* Any MPI implementation (`OpenMPI`, `MPICH`, `Intel MPI`, or `Cray MPICH`) for native MPI multi-node execution. Even without MPI, `GenerativeMD` includes a **built-in zero-dependency POSIX TCP multi-node backend** out of the box.
- **Python** *(optional on air-gapped compute nodes when running `gmd` with precompiled `.so` bundles)*:
  - `Python >= 3.11` and `NumPy >= 1.26`.

---

## 1. Build the Native Engine (`libgmd_core.so` & `gmd`)

Clone the repository and configure CMake with your target GPU compute capability:

```bash
git clone https://github.com/jinzhezenggroup/generativemd.git
cd generativemd

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j 8
```

Verify the standalone executable (and backward-compatible `gqc-md` symlink):

```bash
./build/gmd --version
# GenerativeMD (gmd) 0.2.0 (ABI v1, MPI=enabled)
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
| `CMAKE_CUDA_ARCHITECTURES` | `120` | Target CUDA SM architecture(s) (`80`, `89`, `90`, `120`, etc.). |
| `GMD_ENABLE_MPI` | `ON` | Auto-detect `MPI_CXX` (`find_package(MPI QUIET)`); compiles native MPI transport when found and gracefully falls back to zero-dep TCP when absent. |
| `CMAKE_CXX_COMPILER_LAUNCHER` | Auto `ccache` | Automatically set to `ccache` if `ccache` is on `PATH`. |
| `CMAKE_CUDA_COMPILER_LAUNCHER` | Auto `ccache` | Automatically set to `ccache` if `ccache` is on `PATH`. |

:::{note}
`GenerativeMD` ships `<generativeqc/c_api/mlip_cuda.h>` directly inside `include/`, so building `libgmd_core.so` and `gmd` does **not** require a `GenerativeQC` source checkout on HPC compute nodes.
:::

---

## 2. Install `generativemd` & the `GenerativeQC` TensorIR Compiler

### A. Install `generativemd`

```bash
python -m pip install -e .
```

### B. Install the `GenerativeQC` AOT Compiler (`generativeqc` + `generativeqc_compiler`)

Whenever you AOT-compile an Array-API potential or MLIP checkpoint (`gmd.potential("model.pt")`, `gmd.potential("si", frontend="sw")`, or `gmd-py compile`) into a native CUDA `<model>.so` bundle, `GenerativeMD` calls the **`GenerativeQC` TensorIR compiler** plus `nvcc` from your local CUDA Toolkit (`which nvcc`).

Choose **one** of the following three ways depending on your setup:

1. **From PyPI (Recommended for Workstations & Cluster Login Nodes)**:
   The lightweight `generativeqc` PyPI wheel already bundles the complete pure-Python `generativeqc.mlip` tracer and `generativeqc_compiler` TensorIR CUDA code generator (you do **not** need `generativeqc[cuda]` unless you also run quantum-chemistry HF/DFT calculations on GPU, because MLIP AOT compilation invokes your local `nvcc` directly):
   ```bash
   python -m pip install generativeqc
   # Or install together with generativemd via the [compiler] extra:
   python -m pip install -e ".[compiler]"
   ```

2. **From `GenerativeQC` GitHub Source (Tracking Latest `master` Compiler Passes)**:
   - **Fast source install** (skips compiling `GenerativeQC`'s C++/CUDA quantum-chemistry integral kernels via `GENERATIVEQC_ENABLE_CUDA=OFF`, while installing the full Python `TensorIR` MLIP CUDA compiler):
     ```bash
     git clone https://github.com/jinzhezenggroup/generativeqc.git
     GENERATIVEQC_ENABLE_CUDA=OFF python -m pip install ./generativeqc
     ```
   - **Zero-build pure-Python developer mode** (for directly editing `generativeqc_compiler` passes without running CMake at all):
     ```bash
     python -m pip install "numpy>=2.1.3" "array-api-compat>=1.15.0" "typing-extensions>=4.0"
     export PYTHONPATH="/abs/path/to/generativeqc/python:${PYTHONPATH:-}"
     ```

3. **Air-Gapped Compute Nodes / Precompiled `.so` / Pure Classical MM (No Compiler Needed)**:
   If a machine only executes precompiled `<model>.so` bundles (`gmd run sim.toml` or `gmd.potential("model.so")`) or classical AMBER / GROMACS / DMFF topologies, **skip installing `generativeqc` completely**.

Verify that the compiler, `nvcc`, and all 18 `GenerativeMD` potential entry points are wired together:

```bash
nvcc --version
python -c "import generativeqc.mlip, generativeqc_compiler; print(generativeqc.mlip.list_mlip_frontends())"
# Outputs all registered frontends: ('ani', 'ani2x', 'born_mayer_tt', 'deepmd', ..., 'sw', 'tersoff')
```

### C. Optional Third-Party Checkpoint Loader Extras

Core simulations, force fields (`lj`, `sw`, `eam`, `tersoff`, `reaxff`, `born_mayer_tt`), NEP `.txt` models, DMFF XML, FEP/MBAR, PIMD, enhanced sampling, and all 13 post-processing analyzers require **only `numpy`**.

To trace and AOT-compile PyTorch-based MLIP checkpoints (`.pt` / `.model`), install the matching optional dependency group on the **compilation machine** (once compiled to `<model>.so`, PyTorch is **never** needed at MD runtime!):

```bash
# DeePMD-kit checkpoints (DPA4C, DPA4, DPA-4.5, SeA .pt / .pth)
python -m pip install -e ".[deepmd]"

# MACE checkpoints (.model)
python -m pip install -e ".[mace]"

# SevenNet or Orb-v3 checkpoints
python -m pip install -e ".[sevennet,orb]"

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
