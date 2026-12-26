# GenerativeMD (`gmd`)

[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Documentation](https://img.shields.io/readthedocs/generativemd)](https://generativemd.readthedocs.io/en/latest/)
[![Backends](https://img.shields.io/badge/Backends-CUDA%2012%2B%20%7C%20OpenMP%20%7C%20MPI%20%7C%20TCP-0D9488.svg)](docs/guide/parallel-and-hpc.md)

**Compiler-generated, GPU-resident molecular dynamics across MLIPs, empirical/biomolecular force fields, and dispersion corrections.**

`GenerativeMD` pairs a zero-dependency C++17/CUDA/OpenMP/MPI simulation kernel (`gmd` / `libgmd_core.so`) with [GenerativeQC](https://github.com/jinzhezenggroup/generativeqc)'s model-agnostic TensorIR compiler, compiling **32 pure Array-API potential frontends** (all Matbench Discovery SOTA MLIPs, pairwise/many-body/reactive force fields, and `DFT-D3`/`DFT-D4` dispersion) into standalone `~1 MB` CUDA `.so` bundles — with zero PyTorch, Kokkos, or LAMMPS runtime dependencies.

---

## Performance Benchmarks (NVIDIA RTX 5090, `sm_120`, CUDA 12.9)

<p align="center">
  <img src="docs/_static/benchmarks/rtx5090_mlip_speedup_and_footprint.svg" alt="GenerativeMD RTX 5090 MLIP Speedup and Artifact Footprint" width="100%">
</p>

<p align="center">
  <img src="docs/_static/benchmarks/rtx5090_scaling_and_classical_ff.svg" alt="GenerativeMD RTX 5090 Multi-Scale and Classical FF Throughput" width="100%">
</p>

- **Foundation MLIPs**: **`3.55×–4.16×`** faster than `LAMMPS deepmd/kk .pt2` on `DPA4C-Air / Mini` (**`35×–55×`** vs. eager `.pt`; up to **`1.04 µs/day`** @ `1 fs`), **`7.4×–12.1×`** faster than closed-source `GPUMD-WPE` (**`26.1×`** vs. `GPUMD`) on `NEP89` (`1.63 µs/day`, `123 M atom-step/s`), and **`5.2×–30.7×`** on `MACE-OFF23`, `DeePMD-SeA`, `SevenNet-0`, `DPA-4.5`, and `Orb-v3`.
- **Classical & Biomolecular Force Fields**: Compiler-level **CSR Bilinear-Spline Scatter Fusion** (`csr_edge_fused = True`, `dyn_slots: 24 -> 5`, **`9.4×–14.8×`** faster than unfused TensorIR; `LJ Ar` **`266.6 M atom-step/s`** @ `108k` atoms / **`1.17 µs/day`** @ `32k` atoms), exact $O(E)$ spherical-harmonic many-body contractions (`Stillinger-Weber` **`76.8 M atom-step/s`** @ `262k` atoms), and **8-lane Sub-warp Cooperative CUDA** nonbonded kernels + analytical `SETTLE`/`RATTLE` (`SPC/E` water `~1.9B pairs/s`, `34.9 ns/day` @ `32k`, `dt = 2 fs`).
- **Tiny Zero-Dependency Deployment**: Standalone `0.89–3.0 MB` `.so` bundles (**`6.6×–216×`** smaller than `.pt2` / `192 MB` `WPE`) verified with `compute-sanitizer memcheck` (**0 errors**) and `10 ps` NVE conservation. Full tables in **[Benchmarks](docs/guide/benchmarks.md)**.

---

## Repository & Package Architecture

```text
generativemd/
├── include/generativemd/          # Public C ABI (gmd_c_api.h) + bundled GQC MLIP C ABI header
├── src/
│   ├── cli/                       # Standalone zero-Python HPC binary (`gmd`)
│   ├── engine/                    # CUDA & OpenMP MD cores, Subwarp-8 nonbonded, cuFFT PME, SETTLE/RATTLE
│   ├── parallel/                  # MPI + zero-dep TCP communicator, multi-GPU & 3D Brick DD engines
│   ├── sampling/                  # Native C++/CUDA Ring-Polymer PIMD & CV/Bias enhanced sampling
│   └── io/                        # Native C++17 TOML & GPUMD/LAMMPS/GROMACS/AMBER/DCD parsers
├── python/generativemd/
│   ├── core/                      # System/Topology I/O, AOT compiler + hybrid algebra, Simulation, Parallel/DD
│   ├── potentials/
│   │   ├── mlip/                  # 15 SOTA MLIPs (UMA, eSEN, EqV2, Orb-v3, SevenNet, GRACE, MACE, MatterSim, PET, Allegro, unified DeePMD, NEP, NequIP, PaiNN, ANI)
│   │   ├── ff/                    # 15 Empirical/Many-Body/Reactive FFs + compiler CSR-spline fusion helper
│   │   └── dispersion/            # Grimme DFT-D3(BJ/zero + ATM) & DFT-D4(BJ-EEQ + ATM)
│   ├── forcefields/               # DMFF/OpenMM XML, QEq (const-Q/CONP), Thole polarization, Softcore FEP + BAR/MBAR
│   ├── sampling/                  # Algebraic CV DAG, MetaD/OPES/ABF/GaMD/WHAM/SMD, PIMD/RPMD/CMD, CI-NEB
│   ├── workflows/                 # Thermal (NEMD/Kapitza/GK), Mechanics/Phonons, Active Learning, 13 Analyzers
│   └── catalog.py                 # AST + live registry documentation generator (`gmd-py sync-docs`)
├── docs/                          # Bilingual Sphinx + MyST manual (Read the Docs) & benchmark charts
└── examples/                      # Runnable Python workflows, gmd.toml templates & Slurm scripts
```

---

## 30-Second Build & Install

```bash
# 1. Build pure-CUDA / OpenMP / MPI+TCP core (`build/gmd` & `build/libgmd_core.so`)
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
cmake --build build -j

# 2. Install Python frontend & link latest GenerativeQC TensorIR compiler from GitHub master (3s)
python -m pip install -e ".[compiler]"
gmd-py setup-compiler
```

---

## Quickstart

### 1. Hybrid Potentials: MLIP + Dispersion, `pair_style hybrid`, & Linear $\lambda$-Mixing

```python
import generativemd as gmd

# Dispersion-corrected foundation MLIP (`hybrid/overlay`)
pot = gmd.potential("DPA4C-Air.pt", species=["O", "H"], precision="fp16") + gmd.potential("dftd4:r2scan", species=["O", "H"])

# Species-region `pair_style hybrid`, linear alchemical mixing, & JAX-MD-style custom potentials
pot_hybrid = gmd.hybrid(pot_si.on_species("Si"), pot_water.on_species(["O", "H"]))
pot_ti     = (1.0 - 0.25) * pot_a + 0.25 * pot_b

@gmd.custom_potential(rcut=6.0, species=["Ar"])
def soft_sphere(r, xp):
    u = xp.maximum(1.0 - r / 6.0, 0.0)
    return 0.08 * (u * u * u)
```

### 2. Concurrent Multi-Window Sampling, Thermal Transport & Post-Processing

```python
# Run all Umbrella Sampling windows concurrently across GPUs / CUDA streams / MPI ranks + WHAM
wham = gmd.run_umbrella_pmf(
    sys, pot, gmd.CV.distance(0, 1),
    centers=[1.5, 1.7, 1.9, 2.1, 2.3], k_spring=25.0,
    devices=(0, 1), max_workers=5,
)

# Generic multi-window runner (`gmd.run_windows`), GPU NEMD thermal conductivity, & 13 analyzers
kappa = gmd.compute_thermal_conductivity_nemd(sys, pot, axis="z", temp=300.0, delta_temp=60.0)
rdf   = gmd.analyze("prod.extxyz", "rdf", pair=("O", "O"))
```

### 3. Zero-Python HPC Execution (`gmd.toml`)

```bash
srun -N 4 --ntasks-per-node=4 gmd run sim.toml --dist mpi --dd-grid 4,2,2
```

---

## Auto-Generated Supported-Methods Catalog (`generativemd.catalog`)

<!-- GMD-AUTO-CATALOG:START -->
| Subsystem (Auto-Generated via `gmd-py sync-docs`) | Registered Modules & Symbols |
| :--- | :--- |
| **Machine-Learning Potentials (15)** (`potentials.mlip`) | `deepmd`, `nep`, `mace`, `sevennet`, `orb_v3`, `ani`, `nequip`, `painn`, `grace`, `esen`, `uma`, `eqv2`, `mattersim`, `pet`, `allegro` *(unified `deepmd` covers DPA4C, DPA4, DPA-4.5, DPA3 & SeA)* |
| **CSR-Fused Pairwise Potentials (7)** (`potentials.ff`) | `lj`, `mie`, `buckingham`, `morse`, `yukawa`, `zbl`, `born_mayer_tt` |
| **$O(E)$ Many-Body & Reactive FFs (8)** (`potentials.ff`) | `sw`, `eam`, `eam_fs`, `meam`, `vashishta`, `tersoff`, `rebo`, `reaxff` |
| **DFT Dispersion Overlays (2)** (`potentials.dispersion`) | `dftd3`, `dftd4` *(composable with any MLIP: `pot_mlip + gmd.potential("dftd3:pbe")`)* |
| **Subwarp-CUDA MM, Constraints & Polarizable/FEP** | `SETTLE` & `RATTLE`, CHARMM (`Urey-Bradley`, Improper, 2D `CMAP`), Class-II (`9-6` LJ, 6th-power, quartic, cross), `cuFFT` PME, Virtual Sites, `NBFix`, `QEq` (`const_q`/`conp`), `Thole`, Softcore `FEP` + `BAR`/`MBAR` |
| **Collective Variables (8) & Biases (9)** (`sampling`) | `CV.angle`, `CV.com_distance`, `CV.coordination`, `CV.custom`, `CV.dihedral`, `CV.distance`, `CV.gyration_radius`, `CV.rmsd` · `HarmonicRestraint`, `MovingRestraint`, `FlatBottomWall`, `Metadynamics`, `WellTemperedMetadynamics`, `OPES`, `ABF`, `GaMD`, `CustomBias` |
| **Post-Processing Analyzers (13)** (`workflows.analysis`) | `adf`, `density_profile`, `hbonds`, `ionic_conductivity`, `ir_spectrum`, `msd`, `rdf`, `rmsd`, `shape`, `sq`, `steinhardt`, `vdos`, `viscosity` |
<!-- GMD-AUTO-CATALOG:END -->

---

## Documentation

Full English & Chinese documentation is hosted on **[Read the Docs](https://generativemd.readthedocs.io/en/latest/)**:

- **Getting Started**: [Installation](docs/getting-started/installation.md) · [5-Min Quickstart](docs/getting-started/quickstart.md) · [LAMMPS / GPUMD / GROMACS / AMBER Migration](docs/getting-started/ecosystems.md) · [中文完整手册](docs/zh/guide.md)
- **Architecture & Benchmarks**: [GenerativeQC Coupling](docs/guide/gqc-coupling.md) · [Full RTX 5090 Benchmarks](docs/guide/benchmarks.md) · [Auto-Generated Methods Catalog](docs/reference/supported-methods.md)
- **User Guides**: [Potentials & Hybrid Composition](docs/guide/potentials.md) · [Biomolecular / CHARMM / Class-II / DMFF / FEP](docs/guide/dmff-and-fep.md) · [Thermal, Mechanics & CI-NEB](docs/guide/thermal-and-mechanics.md) · [Quantum PIMD](docs/guide/pimd.md) · [Enhanced Sampling](docs/guide/enhanced-sampling.md) · [Post-Processing](docs/guide/post-processing.md) · [Multi-Node HPC Scaling](docs/guide/parallel-and-hpc.md)
- **Reference & Examples**: [CLI & `gmd.toml`](docs/reference/cli-and-toml.md) · [Python API](docs/reference/python-api.md) · [Runnable Examples](examples/README.md)

## License

GNU General Public License v3.0 or later (`GPL-3.0-or-later`), matching [GenerativeQC](https://github.com/jinzhezenggroup/generativeqc). See [LICENSE](LICENSE).
