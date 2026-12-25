# gqc-md

Zero-dependency, pure-CUDA GPU-resident molecular dynamics engine consuming **any** GenerativeQC-compiled MLIP shared library (`<model>.so`) through the model-agnostic `<generativeqc/c_api/mlip_cuda.h>` C ABI.

## Design Highlights
- **Zero framework dependencies**: links only `libcudart` and `libdl` (no Kokkos, no LAMMPS, no PyTorch, no Python).
- **100% GPU-resident MD loop**:
  - Periodic wrap + multi-image periodic ghost halo builder (handles arbitrary box sizes including `L < rcut + skin`).
  - O(N) counting-sort 3D cell list + 1-warp-per-atom coalesced CSR neighbor builder (`GQC_MLIP_NLIST_LAYOUT_CSR`).
  - Fused ghost coordinate update + force zeroing (`ago > 0`) feeding single-call CUDA Graph replay in `gqc_mlip_cuda_eval_device` with zero per-step CPU synchronization.
  - Strict IEEE-754 FP64 Velocity Verlet (NVE) plus optional Bussi CSVR and Langevin (NVT) thermostats.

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
