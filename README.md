# gqc-md

Zero-dependency, pure-CUDA GPU-resident molecular dynamics engine consuming **any** GenerativeQC-compiled MLIP shared library (`<model>.so`) through the model-agnostic `<generativeqc/c_api/mlip_cuda.h>` C ABI.

## Design Highlights
- **Zero framework dependencies**: `367 KB` standalone binary linking only `libcudart` and `libdl` (no Kokkos, no LAMMPS, no PyTorch, no Python).
- **100% model-agnostic**: dynamically loads (`dlopen`) any MLIP compiled by GenerativeQC's Array API -> TensorIR -> Dynamic CUDA compiler (DPA4C, DPA-4.5, NEP89, MACE, Orb-v3, SevenNet, or custom potentials).
- **100% GPU-resident MD loop**:
  - Periodic coordinate wrapping & multi-image periodic ghost halo builder (handles arbitrary box sizes including `L < rcut + skin`).
  - Auto-uses GQC Runtime one-shot `GQC_MLIP_NLIST_LAYOUT_CELL_AUTO` (`d_x -> 3D Cell-List -> 32-bucket radial CSR`) when advertised by the model `.so`, with an integrated O(N) counting-sort 3D cell-list CSR fallback.
  - Fused ghost coordinate update + force zeroing (`ago > 0`) feeding single-call CUDA Graph replay in `gqc_mlip_cuda_eval_device` with zero per-step CPU synchronization.
  - Strict IEEE-754 FP64 Velocity Verlet (NVE) plus Bussi CSVR and Langevin (NVT) thermostats.

## RTX 5090 Highlights (CUDA 12.9.1, `compute-sanitizer memcheck`: 0 errors)
- **DPA4C-Air FP16 (`CELL_AUTO`, water `dt = 0.5 fs`)**: `399.6 ns/d` (`N=96`, **3.43×** vs `deepmd/kk .pt2`), `279.4 ns/d` (`N=1,536`, **3.09×**), `16.09 ns/d` (`N=65,535`, **1.69×**).
- **DPA4C-Mini FP16 (water `dt = 0.5 fs`)**: `520.0 ns/d` (`N=96`, **4.16×** vs `.pt2`), `31.27 ns/d` (`N=65,535`, **1.69×**).
- **NEP89 Diamond Si (`dt = 1.0 fs`)**: `1,629.7 ns/d` (`N=216`, **9.32×** vs GPUMD-WPE / **23.38×** vs GPUMD), `166.1 ns/d` (`N=64,000`, **123.03 M atom-steps/s**, **7.39×** vs GPUMD-WPE / **15.19×** vs GPUMD).

## Build

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
cmake --build build -j
```

## Example

```bash
./build/gqc-md \
  --model dpa4c_air_fp16.so \
  --data water_1536.data \
  --elements O,H \
  --warmup 100 --steps 500 --dt 0.5 --skin 1.0 --thermo 10
```
