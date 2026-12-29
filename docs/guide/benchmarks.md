# Performance & Footprint Benchmarks

All benchmarks below were measured end-to-end on a single **NVIDIA GeForce RTX 5090 (`32 GB`, `sm_120`, CUDA `12.9.1`)** under identical neighbor-list skin (`1.0 Å`), temperature (`300 K`), and physical accuracy gates (`compute-sanitizer --tool memcheck --report-api-errors=no`: **0 GPU memory errors** across every model and precision tier).

![RTX 5090 MLIP Speedup and Artifact Footprint](../_static/benchmarks/rtx5090_mlip_speedup_and_footprint.svg)

![RTX 5090 Multi-Scale and Classical FF Throughput](../_static/benchmarks/rtx5090_scaling_and_classical_ff.svg)

:::{note}
**Strictly fair apples-to-apples convention (Uniform Liquid Water & Uniform $\Delta t = 1.0\text{ fs}$)**:
- **Same physical system & same timestep**: Every MLIP comparison plot above (`DPA4C-Air`, `DPA4C-Mini`, `NEP89`, `MACE-OFF23`, `DeePMD-SeA`, `SevenNet-0`, `DPA-4.5`, `Orb-v3`, `DPA4-Air`) is measured on **identical bulk liquid water ($\rho = 1.0\text{ g/cm}^3$, $300\text{ K}$, $\sim 85$ neighbors/atom)** and normalized to the **exact same reference timestep $\Delta t = 1.0\text{ fs}$** ($\text{ns/day} = \frac{86\,400}{t_{\text{step}}\text{ (µs)}}$), alongside timestep-independent `µs/step` and `M atom-step/s`. (We never mix sparse Diamond Si with dense Liquid Water, nor `0.5 fs` with `1.0 fs`, on the same comparison axis! Solid-state Diamond Si benchmarks are tabulated separately below.) For flexible-bond $\Delta t = 0.5\text{ fs}$ water runs, divide `ns/day` by `2`.
- **Hardest native baselines**: For DeePMD models, `1.00×` is **not** slow Python/ASE eager mode — it is DeePMD-kit's fastest **`dp compress` (tabulated splines) + `.pt2` (C++ AOTInductor + custom CUDA ops) + `LAMMPS pair_style deepmd/kk` (GPU Kokkos)**. Relative to uncompiled PyTorch / ASE eager `.pt` calculators (`3.5–6.0 ms/step`), `GenerativeMD` achieves **`35×–55×`** speedups.
:::

---

## 1. DPA4C Liquid-Water Scaling (`N = 96` to `65,535` Atoms, Uniform $\Delta t = 1.0\text{ fs}$)

Full 118-element pretrained OMol25 **`DPA4C-Air`** ($C_0=64, l_{\max}=3, R=4, H=256$) and **`DPA4C-Mini`** ($C_0=32, l_{\max}=2, R=0, H=192$) running in `GenerativeMD` (`gmd` + `CELL_AUTO` + single-kernel fused residual MLP, zero LibTorch/Kokkos). All `ns/day` values use uniform $\Delta t = 1.0\text{ fs}$ (halve for $\Delta t = 0.5\text{ fs}$ flexible water):

| Model & Precision | `N = 96` (`µs/step`) | `N = 1,536` | `N = 6,144` | `N = 24,576` | `N = 65,535` | Speedup vs `deepmd/kk .pt2` | Physics Verification |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **`DPA4C-Air` (`fp16`)** | **`827.6 ns/d`** (`104.4 µs`) | **`597.0 ns/d`** | **`220.4 ns/d`** | **`75.4 ns/d`** | **`38.18 ns/d`** | **`2.00× – 3.55×`** *(~35–55× vs eager `.pt`)* | `\|ΔE\|=0.38 meV/at`, `NVE=0.21 meV/at` |
| **`DPA4C-Air` (`fp16_fast`)** | **`836.0 ns/d`** (`103.3 µs`) | **`608.4 ns/d`** | **`229.2 ns/d`** | **`78.2 ns/d`** | **`39.84 ns/d`** | **`2.09× – 3.59×`** | `\|ΔE\|=0.60 meV/at`, `NVE=0.14 meV/at` |
| **`DPA4C-Air` (Strict `fp32`, 0-spill)** | **`753.9 ns/d`** (`114.6 µs`) | **`469.6 ns/d`** | **`194.6 ns/d`** | **`68.3 ns/d`** | **`28.58 ns/d`** | **`1.47× – 3.03×`** *(same IEEE FP32! `21.7 M/s` @ `65k`)* | `\|ΔE\|=0.0000 meV/at`, `F_RMSE=9.2e-7 eV/Å`, 0 spill |
| `LAMMPS deepmd/kk .pt2` (Air) | `248.4 ns/d` (`347.8 µs`) | `190.0 ns/d` | `99.6 ns/d` | `41.5 ns/d` | `19.46 ns/d` | `1.00×` *(compressed AOT `.pt2`)* | Reference baseline |
| **`DPA4C-Mini` (`fp16`)** | **`1,040.0 ns/d`** (`83.1 µs`) | **`801.6 ns/d`** | **`412.8 ns/d`** | **`141.8 ns/d`** | **`62.54 ns/d`** | **`1.69× – 4.16×`** *(`1.04 µs/d` @ `1 fs`)* | `\|ΔE\|=0.34 meV/at`, `NVE=0.08 meV/at` |
| **`DPA4C-Mini` (Strict `fp32`, 0-spill)** | **`1,062.8 ns/d`** (`81.3 µs`) | **`680.0 ns/d`** | **`321.2 ns/d`** | **`117.4 ns/d`** | **`53.56 ns/d`** | **`1.45× – 4.25×`** *(same IEEE FP32! `40.6 M/s` @ `65k`)* | `\|ΔE\|=0.0000 meV/at`, `10 ps NVE=-0.015 meV/at/ps` |
| `LAMMPS deepmd/kk .pt2` (Mini) | `249.8 ns/d` (`345.9 µs`) | `227.4 ns/d` | `154.0 ns/d` | `74.2 ns/d` | `37.00 ns/d` | `1.00×` *(compressed AOT `.pt2`)* | Reference baseline |
| **`NEP89` (Strict `fp32`, Same H₂O Grid)** | **`821.4 ns/d`** (`105.2 µs`) | **`665.6 ns/d`** | **`404.5 ns/d`** | **`162.7 ns/d`** | **`72.65 ns/d`** | **`6.96× – 9.61×`** vs `GPUMD-WPE` | `\|ΔE\|<=0.0004 meV/at`, `55.1 M/s` @ `65k` |
| `GPUMD-WPE` (`NEP89`, Same H₂O Grid) | `116.1 ns/d` (`744.2 µs`) | `69.3 ns/d` | `49.1 ns/d` | `22.2 ns/d` | `10.44 ns/d` | `1.00×` *(closed-source WPE)* | Reference baseline |

---

## 2. NEP89 & NEP4 vs. Native `GPUMD` and Closed-Source `GPUMD-WPE v1.0.0` (Uniform $\Delta t = 1.0\text{ fs}$)

Universal 89-element foundation **`NEP89`** (4-body + 5-body + ZBL) and **`Si_2022_NEP4_3body`** compiled in Strict IEEE `fp32` via `GenerativeQC`'s generic `InlineEdgeBSS` + zero-shuffle `SMEM-dAcc` pass (`0.89 MB .so`), compared head-to-head on RTX 5090 against native `GPUMD (-arch=sm_120)` and the closed-source commercial `GPUMD-WPE v1.0.0` (`192 MB` `libwisevolve_potential.so`). Every row below uses the **same uniform $\Delta t = 1.0\text{ fs}$** convention:

| System & Potential | `N` Atoms | `GenerativeMD` (`ns/day` @ 1 fs) | Throughput (`M atom-step/s`) | Native `GPUMD` | Closed-Source `GPUMD-WPE` | **Speedup vs `GPUMD`** | **Speedup vs `WPE`** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NEP89 Diamond Si** | 216 | **`1,629.7 ns/d`** *(`53.0 µs/step`)* | `4.08 M/s` | `69.7 ns/d` | `174.8 ns/d` | **`23.38×`** | **`9.32×`** |
| **NEP89 Diamond Si** | 8,000 | **`747.4 ns/d`** *(`115.6 µs/step`)* | `69.20 M/s` | `28.6 ns/d` | `61.7 ns/d` | **`26.13×`** | **`12.11×`** |
| **NEP89 Diamond Si** | 64,000 | **`166.1 ns/d`** *(`520.2 µs/step`)* | **`123.03 M/s`** | `10.9 ns/d` | `22.5 ns/d` | **`15.19×`** | **`7.39×`** |
| **NEP89 Diamond Si** | 262,144 | **`39.7 ns/d`** *(`2.18 ms/step`)* | **`120.50 M/s`** | `3.72 ns/d` | `7.24 ns/d` | **`10.68×`** | **`5.48×`** |
| **NEP89 Liquid Water** | 768 | **`850.2 ns/d`** *(`101.6 µs/step`)* | `7.56 M/s` | `33.4 ns/d` | `110.0 ns/d` | **`25.41×`** | **`7.73×`** |
| **NEP89 Liquid Water** | 6,144 | **`421.2 ns/d`** *(`205.1 µs/step`)* | `29.94 M/s` | `22.8 ns/d` | `50.2 ns/d` | **`18.53×`** | **`8.38×`** |
| **NEP89 Liquid Water** | 64,512 | **`76.4 ns/d`** *(`1.13 ms/step`)* | **`57.11 M/s`** | `7.30 ns/d` | `15.34 ns/d` | **`10.49×`** | **`4.99×`** |
| **`Si_2022_NEP4_3body`** | 216 | **`1,687.1 ns/d`** *(`51.2 µs/step`)* | `4.22 M/s` | — | `334.9 ns/d` | — | **`5.04×`** |
| **`Si_2022_NEP4_3body`** | 8,000 | **`833.3 ns/d`** *(`103.7 µs/step`)* | `77.15 M/s` | — | `201.0 ns/d` | — | **`4.15×`** |
| **`Si_2022_NEP4_3body`** | 262,144 | **`33.6 ns/d`** *(`2.57 ms/step`)* | **`101.88 M/s`** | — | `11.67 ns/d` | — | **`2.88×`** |

*(Even inside LAMMPS via `lammps-gqc` on WPE's official `393,984`-atom Diamond-Si and `472,392`-atom Water benchmarks, the compiled `0.89 MB` `.so` sustains **`108.67 M atom-step/s`** (`2.25×` vs WPE) and **`48.03 M atom-step/s`** (`1.32×` vs WPE) with `|ΔE| <= 0.0004 meV/atom`.)*

---

## 3. Broad Community MLIPs & Classical / Parallel Scaling

Every model below is compiled through the **exact same model-agnostic Array-API $\to$ `TensorIR` $\to$ CUDA pipeline** (zero model-specific compiler branches):

| Potential / Backend | Precision & Bundle Size | System Scale(s) | Compiled Throughput | Speedup vs Native Baseline | Accuracy & Stability |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`MACE-OFF23-small`** ($L_{\max}=3, \nu=3$) | `fp32` / `fp16` (`1.09 MB`) | `N = 96 / 768 / 6,144` | **`41.5 / 19.0 / 3.69 ns/d`** | **`6.36× – 30.74×`** vs PyTorch+`e3nn` | `\|ΔE\|=0.026 meV/at`, `NVE=0.010` |
| **`MACE-OFF23-small`** (Strict `fp64`) | `fp64` (`1.13 MB`) | `N = 96 / 768 / 6,144` | **`25.3 / 6.96 / 1.06 ns/d`** | **`9.66× – 19.15×`** vs PyTorch+`e3nn` FP64 | `\|ΔE\|=0.0049 meV/at`, `NVE=0.031` |
| **`DeePMD-SeA`** (`se_e2_a`, `[25,50,100]+[240]³`) | `fp16` (`0.91 MB`) | `N = 96 / 768 / 6,144` | **`86.7 / 48.8 / 16.5 ns/d`** | **`15.5× – 26.6×`** vs DeePMD GPU `.pth` | `F_RMSE=2.6e-7 eV/Å`, `NVE=0.012` |
| **`SevenNet-0`** (`7net-0`, 842K params) | `fp16` (`1.88 MB`) | `N = 96 / 384 / 1,536` | **`7.76 / 2.10 / 0.66 ns/d`** | **`2.55× – 13.0×`** vs native PyTorch | `\|ΔE\|=0.0067 meV/at`, `NVE=0.038` |
| **`DPA-4.5-Mini`** (`OMat24`, 852K params) | `fp16` (`2.88 MB`) | `N = 96 / 384 / 1,536` | **`7.04 / 2.75 / 0.89 ns/d`** | **`1.56× – 12.38×`** vs native PyTorch | `\|ΔE\|=0.0002 meV/at` (`fp32`), `0 err` |
| **`DPA-4.5-Plus`** (`OMat24`, 12.4M params) | `fp16` (`4.30 MB`) | `N = 96 / 384` | **`1.45 / 0.32 ns/d`** | **`1.25× – 3.48×`** vs native PyTorch | `\|ΔE\|=0.35 meV/at`, `NVE=0.012` |
| **`Orb-v3-25M`** (`inf-omat`, 25.5M + ZBL) | `fp16` (`1.65 MB`) | `N = 96 / 384 / 1,536` | **`4.78 / 1.12 / 0.36 ns/d`** | **`1.68× – 5.23×`** vs native PyTorch | `\|ΔE\|=0.013 meV/at`, `NVE=0.016` |
| **`DPA4-Air`** (118-el 3-Block SO(3)+Lebedev) | `fp16` (`3.56 MB`) | `N = 96 / 1,536` | **`2.76 / 0.20 ns/d`** | **`4.38×`** (`N=96`); **`N=1,536` runs without OOM** *(PyTorch+Triton OOMs >31 GiB)* | `\|ΔE\|=0.016 meV/at`, `NVE=0.065` |
| **`LJ 12-6` Ar** (Compiler CSR-Spline Fusion, $r_c=8.51\text{ Å}$) | `fp32` (`0.92 MB`, `slots=5`) | `N = 32,000 / 108,000` | **`216.5 / 266.6 M atom-step/s`** (`1.17 µs/d` @ `32k`) | **`9.39× – 14.80×`** vs unfused algebraic TensorIR (`slots=24`) | Zero HBM edge buffers, `< 1e-8 eV` spline parity |
| **`Stillinger-Weber`** Si (Zero-HBM Inline-Edge BSS) | `fp32` (`1.02 MB`) | `N = 64,000 / 262,144` | **`1,047.4 / 367.9 ns/d`** (**`1,116.4 M atom-step/s` = `1.12 G/s`**) | **`6.67× – 8.01×`** vs unfused algebraic (`mW 64k @ 5 fs`: **`3.23 µs/d`**) | `F_RMSE=3.9e-6 eV/Å`, NVE drift `0.0043 meV/at` |
| **`Vashishta-3B`** SiO₂ ($l_{\max}=12$, Wide-M BSS) | `fp32` (`1.05 MB`) | `N = 24,000` (`1 fs`) | **`289.6 ns/d`** (**`80.4 M atom-step/s`**) | **`11.02×`** vs pre-Wide-M baseline (`26.3 ns/d`) | Exact parity `\|ΔE\|=2.5e-9 eV/at`, `F_RMSE=4.2e-8 eV/Å` |
| **`AIREBO`** Graphite (Compiler Fusion) | `fp32` (`1.08 MB`) | `N = 19,200` (`0.5 fs`) | **`75.2 ns/d`** (**`33.4 M atom-step/s`**) | **`27.32×`** vs unfused baseline (`2.75 ns/d`) | `\|ΔE\|=8.9e-11 eV` exact parity |
| **Multi-Core OpenMP CPU Engine** | `fp64` (`--device cpu`) | `16` threads vs `1` thread | **`13.2×` speedup** | Lock-free thread-local force buffers | `< 1e-12` parity vs GPU |
| **Multi-Node 3D Brick DD (`MPI` & `TCP`)** | `fp64` + MLIP `.so` | `4` 3D bricks (`2×2×1`) | Exact linear halo decomposition | Reverse ghost-force folding | `< 1e-10` 60-step dynamic trajectory parity |

---

## 3.5. Biomolecular & Explicit-Solvent MD vs. OpenMM 8.6.1 CUDA (Steady-Clock RTX 5090)

Head-to-head on the exact same **NVIDIA RTX 5090** with identical force fields, cutoffs, PME grids, and constraints (`compute-sanitizer memcheck`: **0 errors**; SPFP vs FP64 force parity `F_RMSE < 6e-7 eV/Å`), powered by 8×4 register-shuffle `W3-W3`/`S-W` nonbonded kernels, singularity-cancelled $r^2$-indexed SMEM Hermite Ewald, 4-stream concurrent PME overlap, split-horizon solute/solvent rebuilds, and whole-step NVE/NVT CUDA Graphs:

| Benchmark System (RTX 5090) | OpenMM 8.6.1 CUDA | **`GenerativeMD` (SPFP CUDA Graph)** | Throughput | **Speedup vs. OpenMM** |
| :--- | ---: | ---: | ---: | ---: |
| **Water-32k NVE** (`SPC/E + PME + SETTLE`, `rc=9Å, 2 fs`) | `499.6 ns/d` (`0.346 ms`) | **`1,242.8 ns/d`** (`0.139 ms`) | **`229.7 M/s`** | **`2.49×`** |
| **DHFR-23.5k NVE** (`AMBER + PME`, `rc=9Å, 2 fs`) | `1,065.5 ns/d` (`0.162 ms`) | **`1,334.0 ns/d`** (`0.130 ms`) | **`181.9 M/s`** | **`1.25×`** |
| **DHFR-23.5k NVT** (`AMBER + PME`, `rc=9Å, 2 fs`) | `395.6 ns/d` (`0.437 ms`) | **`1,336.7 ns/d`** (`0.129 ms`) | **`182.3 M/s`** | **`3.38×`** |
| **DHFR-23.5k-HMR NVT** (`AMBER + PME`, `rc=9Å, 4 fs`) | `1,703.8 ns/d` (`0.203 ms`) | **`2,512.0 ns/d`** (`0.138 ms`) | **`171.3 M/s`** | **`1.47×`** |
| **DHFR-23.5k-HMR NVT** (`AMBER + PME`, `rc=8Å, 4 fs`) | `786.1 ns/d` (`0.440 ms`) | **`2,717.9 ns/d` (`2.72 µs/d`)** (`0.127 ms`) | **`185.3 M/s`** | **`3.46×`** |
| **ApoA1-92k NVT** (`CHARMM + PME`, `rc=9Å, 2 fs`) | `168.3 ns/d` (`1.027 ms`) | **`515.8 ns/d`** (`0.335 ms`) | **`275.3 M/s`** | **`3.06×`** |
| **ApoA1-92k-HMR NVT** (`CHARMM + PME`, `rc=9Å, 4 fs`) | — | **`1,008.5 ns/d` (`1.01 µs/d`)** (`0.343 ms`) | **`269.2 M/s`** | — |

---

## 4. Runtime Dependency & Artifact Size Footprint

Because `GenerativeQC` compiles the TensorIR graph directly to machine code (`<model>.so`) and externalizes large parameter tables cleanly, `GenerativeMD` eliminates multi-gigabyte ML framework stacks on production clusters:

| Metric | Native MLIP Stack (`DeePMD .pt2` / `PyTorch` / `GPUMD-WPE`) | **`GenerativeMD` + `GenerativeQC` AOT Bundle** | Reduction |
| :--- | :--- | :--- | :--- |
| **Runtime Shared Libraries** | LibTorch + cuDNN + MKL + Abseil/Protobuf (multi-GB) or `192 MB` closed-source `libwisevolve_potential.so` | **`libcudart` + `libcufft` + `libcublas` + OpenMP** *(zero Python / PyTorch)* | **Zero ML framework deps** |
| **Standalone MD Engine (`gmd`)** | Full LAMMPS + Kokkos + ML plugin build | **`~400 KB`–`1.2 MB` standalone C++/CUDA binary** | **> 1000× smaller stack** |
| **DPA4C-Air (All 118 Elements, Fair Comparison)** | `151.0 MiB` (`.pt2` package) | **`1.17 MB` `.so` + `21.8 MiB` (`fp32`) / `10.9 MiB` (`fp16` wire)** | **`6.6× – 12.7×` smaller** |
| **DPA4C-Air (Active O,H Subspace Sliced)** | `151.0 MiB` (`.pt2` package) | **`2.25 MB` total** (`sm_120`) / **`2.60 MB`** (5-SM fatbin) | **`58× – 67×` smaller** |
| **DPA4C-Mini (All 118 Elements, Fair Comparison)** | `32.1 MiB` (`.pt2` package) | **`5.0 MiB` (`fp32`) / `3.0 MiB` (`fp16` wire)** | **`6.4× – 10.9×` smaller** |
| **NEP89 / NEP4 / MACE / SeA / ANI / ReaxFF `.so`** | `192 MB` (`GPUMD-WPE`) or multi-GB Python env | **`0.89 MB – 1.45 MB` standalone `.so`** | **Up to `213×` smaller** |

---

## 5. Measuring Throughput in Your Own Workflows

Every `Simulation.run(...)` stage and `gmd run sim.toml` execution reports exact wall-clock throughput (`ns/day`, `ms/step`, neighbor rebuild count, and NVE energy drift) automatically after warmup:

```python
import generativemd as gmd

sys = gmd.load("water_1536.data", elements=["O", "H"])
pot = gmd.potential("DPA4C-Air.pt", species=["O", "H"], precision="fp32")

with gmd.Simulation(sys, pot, device="cuda", skin=1.0) as sim:
    # Warmup 200 steps (captures CUDA Graph), then time 5,000 production steps
    res = sim.run(steps=5_000, warmup=200, integrator=gmd.NVE(dt_fs=0.5), thermo=0)
    print(f"{res.ns_per_day:.2f} ns/day ({res.ms_per_step * 1e3:.1f} us/step)")
```
