# GenerativeMD Documentation

**Compiler-Generated, GPU-Resident Molecular Dynamics across Force Fields, MLIPs, and Nuclear Quantum Dynamics.**

`GenerativeMD` (Python package `generativemd`, standalone HPC executable `gmd`) combines a **zero-dependency CUDA / OpenMP / Multi-Node MPI+TCP core (`libgmd_core.so`)** with **{{ n_potentials }} ahead-of-time (AOT) compiled Array-API interatomic potentials**, native **LAMMPS / GPUMD / GROMACS / AMBER / CHARMM / Class-II** compatibility, and an orthogonal scientific property & enhanced-sampling ecosystem.

:::{tip}
中文用户可直接阅读 **[中文完整用户指南（快速上手、生态迁移与全功能手册）](zh/guide.md)**，也可结合下方的分专题英文手册与 API 参考查阅完整参数说明。
:::

---

## Why GenerativeMD?

| Capability | How GenerativeMD Solves It |
| :--- | :--- |
| **Extreme MLIP & FF Speed without Runtime Bloat** | Compiles unmodified PyTorch (`gmd.torch_potential`: MACE, NequIP, Allegro, SevenNet, Orb, MatterSim, PET, FAIRChem, TorchANI) & JAX/Flax (`gmd.jax_potential`: GRACE, Flax Linen, Equinox) MLIPs with **zero Array-API rewrites**, plus {{ n_potentials }} built-in Array-API frontends (`deepmd`, `nep`, 15 pairwise/many-body/reactive FFs, `dftd3`/`dftd4`) into standalone `~1 MB` CUDA `.so` bundles via [`generative-compiler`](https://github.com/jinzhezenggroup/generative-compiler) (**2.0–3.5×** faster than `deepmd/kk .pt2`, **29.4×** faster than eager `mace-torch`, **7.4–15.2×** faster than GPUMD/WPE on RTX 5090). |
| **Two Frontends, One Zero-Overhead Core** | Program interactively with `import generativemd as gmd` (zero Python per-step overhead via `ctypes`) **or** submit zero-Python supercomputer jobs via `srun gmd run sim.toml` / `gmd --model ... --data ...`. |
| **Four-Ecosystem Native I/O** | Direct C++17 & Python readers for **GPUMD/ASE `.extxyz`**, **VASP `POSCAR`**, **LAMMPS `.data`**, **GROMACS `.gro` + `.top`**, **AMBER `.prmtop` + `.inpcrd`**, **`PDB`**, GPUMD `run.in` converter, and `.extxyz` / binary `.dcd` trajectories. |
| **Multi-Core, Multi-GPU & Multi-Node Scaling** | Lock-free OpenMP CPU engine (`13.2×` on 16 cores), single-node Multi-GPU slab DD, and Multi-Node 3D Brick Spatial DD (`Px × Py × Pz` Plimpton 6-way halo + reverse MLIP ghost-force folding) over **native MPI** or **built-in zero-dependency POSIX TCP** with 2D `Replica × Spatial` communicator splitting. |
| **Complete Scientific Ecosystem** | GPU Dual-Bath NEMD & Green-Kubo **thermal conductivity**, **elastic tensor / EOS / harmonic phonons**, **CI-NEB** transition states, **PIMD / RPMD / TRPMD / PA-CMD** quantum dynamics, algebraic **`CV` + `WT-MetaD / OPES / ABF / GaMD / Umbrella-WHAM / SMD`**, **DMFF / `cuFFT` PME / Virtual Sites / `QEq` / `Thole` / Softcore `FEP-MBAR`**, and **13 registered trajectory analyzers**. |

---

## Performance at a Glance (NVIDIA RTX 5090, Uniform $\Delta t = 1.0\text{ fs}$)

![RTX 5090 MLIP Speedup and Artifact Footprint](_static/benchmarks/rtx5090_mlip_speedup_and_footprint.svg)

![RTX 5090 Multi-Scale and Classical FF Throughput](_static/benchmarks/rtx5090_scaling_and_classical_ff.svg)

See [Performance & Footprint Benchmarks](guide/benchmarks.md) for full tables, uniform-timestep conventions, and accuracy verification.

---

## Four-Layer Orthogonal Architecture

Every layer in `GenerativeMD` composes orthogonally — any potential works with any hardware execution backend, any dynamical or quantum sampling protocol, and any post-processing analyzer:

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ L3. User Frontends, Ecosystem I/O & Post-Processing Pipeline               │
│     • Python API (`import generativemd as gmd`) & Declarative `gmd.toml`   │
│     • Native I/O: .extxyz, POSCAR, LAMMPS .data, GROMACS, AMBER, PDB, .dcd │
│     • TrajectoryPipeline + 13 Analyzers (RDF, S(q), IR, VDOS, Viscosity…)  │
├────────────────────────────────────────────────────────────────────────────┤
│ L2. Dynamics, Quantum Path-Integral, Enhanced Sampling & Property Solvers  │
│     • Ensembles: FIRE 2.0, NVE, NVT (CSVR / Langevin), NPT (C-rescale)     │
│     • Ring-Polymer NQE: PIMD (PILE-G/L), RPMD, TRPMD, PA-CMD               │
│     • Algebraic CV DAG + Biases: WT-MetaD, OPES, ABF, GaMD, WHAM, SMD      │
│     • Thermal NEMD/GK, Elastic/EOS/Phonons, CI-NEB, Committee Active Learn │
├────────────────────────────────────────────────────────────────────────────┤
│ L1. Parallel Execution Backends (`libgmd_core.so`)                         │
│     • Single-GPU CUDA  • Multi-Core OpenMP CPU  • Single-Node Multi-GPU DD │
│     • Multi-Node 3D Brick DD & 2D Replica×Spatial (Native MPI + Zero-Dep TCP)│
├────────────────────────────────────────────────────────────────────────────┤
│ L0. Interatomic Potentials & Differentiable Physical Force Fields          │
│     • AOT-Compiled CUDA `.so` Potentials (`<generativeqc/c_api/...>`)      │
│     • MM: SETTLE/RATTLE, CHARMM CMAP, Class-II 9-6, cuFFT PME, VSites, LRC │
│     • DMFF XML, Constant-Q/CONP QEq, Thole Dipoles, Softcore FEP + MBAR    │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## Documentation Roadmap

- **New to GenerativeMD?** Start with [Installation & Building](getting-started/installation.md), the [5-Minute Quickstart](getting-started/quickstart.md), [Coupling Architecture with GenerativeQC](guide/gqc-coupling.md), and [Performance & Footprint Benchmarks](guide/benchmarks.md).
- **Migrating from LAMMPS, GPUMD, GROMACS, or AMBER?** Check the side-by-side [Ecosystem Migration & File Formats Guide](getting-started/ecosystems.md).
- **Running MLIPs, Rigid Constraints, CHARMM/Class-II, or DMFF / PME / FEP?** Read [Interatomic Potentials & Hybrid Composition](guide/potentials.md), [DMFF, PME, Rigid Constraints, CHARMM/Class-II & Alchemical FEP](guide/dmff-and-fep.md), and the [Auto-Generated Supported Methods Catalog](reference/supported-methods.md).
- **Computing Thermal Conductivity, Phonons, or Reaction Barriers?** See [Thermal Transport, Mechanics, Phonons & CI-NEB](guide/thermal-and-mechanics.md).
- **Simulating Nuclear Quantum Effects or Free-Energy Surfaces?** Explore [Path-Integral Quantum Dynamics (`PIMD / RPMD / TRPMD / PA-CMD`)](guide/pimd.md) and [Collective Variables & Enhanced Sampling](guide/enhanced-sampling.md).
- **Analyzing Trajectories or Scaling Across Multi-Node Supercomputers?** Read [Post-Processing Pipeline & 13 Physical Analyzers](guide/post-processing.md) and [Multi-Core, Multi-GPU & Multi-Node HPC Scaling](guide/parallel-and-hpc.md).

```{toctree}
:hidden:
:maxdepth: 2
:caption: Getting Started

getting-started/installation
getting-started/quickstart
getting-started/ecosystems
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: User Guide

guide/gqc-coupling
guide/benchmarks
guide/potentials
guide/dmff-and-fep
guide/thermal-and-mechanics
guide/pimd
guide/enhanced-sampling
guide/post-processing
guide/parallel-and-hpc
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Reference Manual

potentials/index
reference/supported-methods
reference/cli-and-toml
reference/units-and-conventions
reference/python-api
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: 中文文档

zh/guide
```
