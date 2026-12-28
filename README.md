<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/generativemd-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/generativemd-logo.svg">
    <img alt="GenerativeMD" src="assets/generativemd-logo.svg" width="460">
  </picture>
</p>

<p align="center">
  <strong>Compiler-generated, GPU-resident molecular dynamics across MLIPs, empirical/biomolecular force fields, and dispersion corrections.</strong>
</p>

<p align="center">
  <a href="https://md.jinzhezeng.group/en/latest/"><img src="https://img.shields.io/readthedocs/generativemd" alt="Documentation"></a>
  <a href="https://github.com/jinzhezenggroup/generativemd/actions/workflows/ci.yml"><img src="https://github.com/jinzhezenggroup/generativemd/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://codecov.io/gh/jinzhezenggroup/generativemd"><img src="https://codecov.io/gh/jinzhezenggroup/generativemd/graph/badge.svg" alt="Codecov"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg" alt="License: GPL-3.0-or-later"></a>
  <a href="https://md.jinzhezeng.group/en/latest/guide/parallel-and-hpc.html"><img src="https://img.shields.io/badge/Backends-CUDA%2012%2B%20%7C%20OpenMP%20%7C%20MPI%20%7C%20TCP-0D9488.svg" alt="Backends"></a>
</p>

`GenerativeMD` (`generativemd` / `gmd`) pairs a zero-dependency C++17/CUDA/OpenMP/MPI simulation kernel (`gmd` / `libgmd_core.so`) with [`generative-compiler`](https://github.com/jinzhezenggroup/generative-compiler)'s model-agnostic TensorIR compiler, compiling unmodified **PyTorch (`gmd.torch_potential`)** & **JAX/Flax (`gmd.jax_potential`)** MLIPs with zero Array-API rewrites — plus **19 built-in Array-API frontends** (`deepmd`, `nep`, 15 pairwise/many-body/reactive force fields, and `DFT-D3`/`DFT-D4` dispersion) — into standalone `~1 MB` CUDA `.so` bundles with zero PyTorch, JAX, Kokkos, or LAMMPS runtime dependencies.

> **Full Documentation**: **[https://md.jinzhezeng.group/](https://md.jinzhezeng.group/en/latest/)** (alias: **[generativemd.jinzhezeng.group](https://generativemd.jinzhezeng.group/)**) · **[中文完整用户指南](https://md.jinzhezeng.group/en/latest/zh/guide.html)** · **[All Per-Potential Reference Pages](https://md.jinzhezeng.group/en/latest/potentials/index.html)**

---

## Performance Benchmarks (NVIDIA RTX 5090, `sm_120`, Uniform $\Delta t = 1.0\text{ fs}$)

<p align="center">
  <img src="docs/_static/benchmarks/rtx5090_mlip_speedup_and_footprint.svg" alt="GenerativeMD RTX 5090 MLIP Speedup and Artifact Footprint" width="100%">
</p>

<p align="center">
  <img src="docs/_static/benchmarks/rtx5090_scaling_and_classical_ff.svg" alt="GenerativeMD RTX 5090 Multi-Scale and Classical FF Throughput" width="100%">
</p>

- **Foundation MLIPs (Identical Liquid Water Grid `N = 96..65,535`, 300 K, $\Delta t = 1.0\text{ fs}$)**: **`3.55×–4.16×`** faster than `LAMMPS deepmd/kk .pt2` on `DPA4C-Air / Mini` (`828–1,040 ns/day` = **`1.04 µs/day`** @ `N=96`; **`35×–55×`** vs. eager `.pt`), **`7.0×–9.6×`** faster than closed-source `GPUMD-WPE` (**`25.4×`** vs. `GPUMD`) on `NEP89` Liquid Water (`821 -> 72.7 ns/day`, matching `DPA4C-Mini`'s `413 vs 405 ns/day` at `N=6,144`!), and **`5.2×–30.7×`** on `MACE-OFF23`, `DeePMD-SeA`, `SevenNet-0`, `DPA-4.5`, and `Orb-v3`. *(On solid-state Diamond Si, `NEP89` reaches `1.63 µs/day` / `123 M atom-step/s`, `12.1×` vs. WPE.)*
- **Classical & Biomolecular Force Fields**: Compiler-level **CSR Bilinear-Spline Scatter Fusion** (`csr_edge_fused = True`, `dyn_slots: 24 -> 5`, **`9.4×–14.8×`** faster than unfused TensorIR; `LJ Ar` **`266.6 M atom-step/s`** @ `108k` atoms), exact $O(E)$ many-body contractions (`Stillinger-Weber` **`76.8 M atom-step/s`** @ `262k` atoms), and **8-lane Sub-warp Cooperative CUDA** nonbonded kernels + analytical `SETTLE`/`RATTLE` (`SPC/E` water `~1.9B pairs/s`).
- **Tiny Zero-Dependency Deployment**: Standalone `0.89–3.0 MB` `.so` bundles (**`6.6×–216×`** smaller than `.pt2` / `192 MB` `WPE`) verified with `compute-sanitizer memcheck` (**0 errors**) and `10 ps` NVE conservation. Full tables & methodology in **[Performance Benchmarks](https://md.jinzhezeng.group/en/latest/guide/benchmarks.html)**.

---

## 30-Second Install

```bash
# Install the universal multi-arch CUDA + CPU wheel (bundles libgmd_core.so, gmd CLI, & generative-compiler)
python -m pip install generativemd

# Optional: add pip-managed cuFFT for GPU Smooth PME without a system CUDA Toolkit
python -m pip install "generativemd[cuda]"

# Optional: MLIP framework loaders (needed only once at AOT compile time, never at MD runtime)
python -m pip install "generativemd[deepmd]"   # or [torch], [jax], [mace]
```

Verify the installation:

```bash
gmd --version
```

See the **[Installation Guide](https://md.jinzhezeng.group/en/latest/getting-started/installation.html)** and **[GenerativeQC Coupling Architecture](https://md.jinzhezeng.group/en/latest/guide/gqc-coupling.html)** for building from source, CPU-only builds (`CMAKE_ARGS="-DGMD_ENABLE_CUDA=OFF"`), and HPC MPI options.

---

## Quickstart

### 1. Hybrid Potentials, Dispersion Overlays & JAX-MD-Style Custom Potentials

```python
import generativemd as gmd

# Dispersion-corrected foundation MLIP (`hybrid/overlay`)
pot = gmd.potential("DPA4C-Air.pt", species=["O", "H"], precision="fp32") + gmd.potential("dftd4:r2scan", species=["O", "H"])

# Species-region `pair_style hybrid`, linear alchemical mixing, & custom Array-API potentials
pot_hybrid = gmd.hybrid(pot_si.on_species("Si"), pot_water.on_species(["O", "H"]))
pot_ti     = (1.0 - 0.25) * pot_a + 0.25 * pot_b

@gmd.custom_potential(rcut=6.0, species=["Ar"])
def soft_sphere(r, xp):
    u = xp.maximum(1.0 - r / 6.0, 0.0)
    return 0.08 * (u * u * u)
```

### 2. Concurrent Multi-Window Sampling & Standalone HPC CLI

```python
# Run 24 umbrella-sampling windows concurrently across GPUs/CPU cores + WHAM PMF
res = gmd.run_umbrella_pmf(
    system, pot, cv=gmd.CV.distance(0, 1),
    centers=[2.0 + 0.2 * i for i in range(24)], k_ev=5.0,
    steps_equil=2_000, steps_prod=10_000,
    integrator=gmd.NVT(dt_fs=0.5, temp_k=300.0), max_workers=4,
)
```

```bash
# Zero-Python HPC execution on Slurm
srun gmd run sim.toml
```

---

## Supported Methods Catalog

<!-- GMD-AUTO-CATALOG:START -->
| Subsystem (Auto-Generated via `gmd-py sync-docs`) | Registered Modules & Symbols |
| :--- | :--- |
| **Zero-Array-API PyTorch MLIPs** (`gmd.torch_potential`) | `mace`, `nequip`, `allegro`, `sevennet`, `orb`, `mattersim`, `pet`, `fairchem`, `torchani`, `callable` *(compiles unmodified `torch.nn.Module` via Core ATen FX into zero-PyTorch `.so`)* |
| **Zero-Array-API JAX / Flax MLIPs** (`gmd.jax_potential`) | `flax`, `grace`, `callable` *(compiles unmodified JAX/Flax/GRACE via `ClosedJaxpr` into zero-JAX `.so`)* |
| **Native Array-API MLIPs (2)** (`potentials.mlip`) | `deepmd`, `nep` *(unified `deepmd` delegates to upstream `deepmd.dpmodel`: DPA4C, DPA4, DPA-4.5, DPA3 & SeA)* |
| **CSR-Fused Pairwise Potentials (7)** (`potentials.ff`) | `lj`, `mie`, `buckingham`, `morse`, `yukawa`, `zbl`, `born_mayer_tt` |
| **$O(E)$ Many-Body & Reactive FFs (8)** (`potentials.ff`) | `sw`, `eam`, `eam_fs`, `meam`, `vashishta`, `tersoff`, `rebo`, `reaxff` |
| **DFT Dispersion Overlays (2)** (`potentials.dispersion`) | `dftd3`, `dftd4` *(composable with any MLIP: `pot_mlip + gmd.potential("dftd3:pbe")`)* |
| **Subwarp-CUDA MM, Constraints & Polarizable/FEP** | `SETTLE` & `RATTLE`, CHARMM (`Urey-Bradley`, Improper, 2D `CMAP`), Class-II (`9-6` LJ, 6th-power, quartic, cross), `cuFFT` PME, Virtual Sites, `NBFix`, `QEq` (`const_q`/`conp`), `Thole`, Softcore `FEP` + `BAR`/`MBAR` |
| **Collective Variables (9) & Biases (13)** (`sampling`) | `CV.angle`, `CV.com_distance`, `CV.coordination`, `CV.custom`, `CV.dihedral`, `CV.distance`, `CV.energy`, `CV.gyration_radius`, `CV.rmsd` · `HarmonicRestraint`, `MovingRestraint`, `FlatBottomWall`, `Metadynamics`, `WellTemperedMetadynamics`, `OPES`, `OPESExpanded`, `OPESMultithermal`, `OPESMultiumbrella`, `ABF`, `GaMD`, `CustomBias`, `PlumedBias` |
| **Post-Processing Analyzers (13)** (`workflows.analysis`) | `adf`, `density_profile`, `hbonds`, `ionic_conductivity`, `ir_spectrum`, `msd`, `rdf`, `rmsd`, `shape`, `sq`, `steinhardt`, `vdos`, `viscosity` |
<!-- GMD-AUTO-CATALOG:END -->

---

## Documentation (Sphinx / Read the Docs)

All guides, tutorials, benchmarks, and auto-generated API/potential references are published at **[md.jinzhezeng.group](https://md.jinzhezeng.group/en/latest/)** (alias: **[generativemd.jinzhezeng.group](https://generativemd.jinzhezeng.group/)**):

- **[5-Minute Quickstart](https://md.jinzhezeng.group/en/latest/getting-started/quickstart.html)** & **[LAMMPS / GPUMD / GROMACS / AMBER Migration](https://md.jinzhezeng.group/en/latest/getting-started/ecosystems.html)**
- **[Auto-Generated Per-Potential Reference](https://md.jinzhezeng.group/en/latest/potentials/index.html)** & **[PyTorch/JAX, Hybrid & Custom Potentials Guide](https://md.jinzhezeng.group/en/latest/guide/potentials.html)**
- **[Performance & Footprint Benchmarks](https://md.jinzhezeng.group/en/latest/guide/benchmarks.html)** & **[Coupling with GenerativeQC](https://md.jinzhezeng.group/en/latest/guide/gqc-coupling.html)**
- **[DMFF, PME, Rigid Constraints & Alchemical FEP](https://md.jinzhezeng.group/en/latest/guide/dmff-and-fep.html)**
- **[PIMD / RPMD / TRPMD / PA-CMD](https://md.jinzhezeng.group/en/latest/guide/pimd.html)** & **[Enhanced Sampling (WT-MetaD, OPES, ABF, WHAM)](https://md.jinzhezeng.group/en/latest/guide/enhanced-sampling.html)**
- **[Thermal Transport, Mechanics, Phonons & CI-NEB](https://md.jinzhezeng.group/en/latest/guide/thermal-and-mechanics.html)** & **[Post-Processing (13 Analyzers)](https://md.jinzhezeng.group/en/latest/guide/post-processing.html)**
- **[Multi-Core OpenMP, Multi-GPU & Multi-Node MPI/TCP HPC Scaling](https://md.jinzhezeng.group/en/latest/guide/parallel-and-hpc.html)**
- **[中文完整用户指南](https://md.jinzhezeng.group/en/latest/zh/guide.html)**

## License

GNU General Public License v3.0 or later (**GPL-3.0-or-later**) — see [LICENSE](LICENSE).
