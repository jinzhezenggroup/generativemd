# GenerativeMD (`gmd`)

**Compiler-Generated, GPU-Resident Molecular Dynamics across Force Fields, MLIPs, and QM/MM.**

`GenerativeMD` (`generativemd` / CLI `gmd`) unifies high-throughput GPU simulation speed with a complete, production-ready scientific property ecosystem:

1. **Zero-Dependency CUDA + Multi-Core OpenMP + Multi-GPU Domain-Decomposed Engine (`gmd` / `libgmd_core.so`)**: Links only CUDA Runtime / `cuFFT`, OpenMP, and `libdl` (zero PyTorch, zero Kokkos, zero LAMMPS, zero Python required at runtime on HPC clusters).
2. **18 Universal Array-API Potential Frontends (`generativemd.potentials`)**: Machine-learning interatomic potentials (DPA4C, DPA4, DPA-4.5, DeePMD-SeA, NEP/NEP89, MACE, SevenNet, Orb-v3, ANI, NequIP, PaiNN, GRACE, eSEN) + classical, SAPT/DMFF & reactive force fields (Lennard-Jones, Tang-Toennies `born_mayer_tt`, Stillinger-Weber, EAM, Tersoff, ReaxFF), all AOT-compiled via [GenerativeQC](https://github.com/jinzhezenggroup/generativeqc)'s TensorIR compiler into standalone `~1 MB` `<model>.so` bundles.
3. **Dual User Frontends + Four-Ecosystem Native Compatibility**:
   - **Python-First API (`import generativemd as gmd`)**: Intuitive OpenMM/ASE-style programmable interface backed directly by `libgmd_core.so` via `ctypes` (zero Python per-step loop overhead).
   - **Declarative `gmd.toml` HPC Runner (`srun gmd run sim.toml`)**: Clean multi-stage `[[stage]]` workflows (`minimize` → `nvt_csvr` / `nvt_langevin` → `npt_crescale` → `thermal_nemd` → `nve`).
   - **Direct Ecosystem Importers**: Native C++17 and Python readers for **GPUMD / ASE Extended XYZ (`model.xyz`)**, **VASP `POSCAR`**, **LAMMPS `.data`**, **GROMACS `.gro` + `.top`**, **AMBER `prmtop` + `inpcrd`**, plus `.extxyz` and binary CHARMM/NAMD/VMD `.dcd` trajectories.
4. **Five Flagship Functional Ecosystem Suites** (working uniformly across all 17 MLIP/FF families and AMBER/GROMACS topologies):
   - **Thermal Transport (`gmd.thermal` & TOML `thermal_nemd`)**: 100% GPU-resident Dual-Bath Langevin NEMD thermal conductivity $\kappa \pm \sigma_\kappa$ ($\text{W}/(\text{m}\cdot\text{K})$), interfacial Kapitza conductance $G_K$ ($\text{MW}/(\text{m}^2\cdot\text{K})$), and FFT Green-Kubo $\kappa(t)$.
   - **Crystal Mechanics & Phonon Thermodynamics (`gmd.mechanics`)**: Elastic stiffness constants $C_{11}, C_{12}, B_V$ (GPa) with internal sublattice relaxation, 3rd-order Birch-Murnaghan EOS $(V_0, E_0, B_0, B'_0)$, and GPU finite-displacement harmonic phonon modes ($\text{THz}$ / $\text{cm}^{-1}$), $\text{ZPE}$, $F_{\text{vib}}(T)$, $S_{\text{vib}}(T)$, $C_V(T)$.
   - **Transition States & Reaction Barriers (`gmd.neb`)**: Multi-replica GPU Climbing-Image Nudged Elastic Band (`CI-NEB`) with Henkelman-Jónsson improved tangents and global FIRE 2.0 relaxation.
   - **Enhanced Sampling & Free Energy (`gmd.cv`, `gmd.sampling`)**: Universal PLUMED-style algebraic `CV` DAG (`distance`, `angle`, `dihedral`, `coordination`, `com_distance`, `gyration_radius`, Kabsch `rmsd`, `a*cv1 + b*cv2`, and `CV.custom`) paired with composable `BiasPotential`s (`WellTemperedMetadynamics`, `OPES`, `ABF` with Jacobian metric correction, CV-free `GaMD` + 2nd-order cumulant reweighting, `HarmonicRestraint` + log-space `WHAM`, `MovingRestraint` `SMD`, `FlatBottomWall`, and `CustomBias`) executed natively inside `libgmd_core.so`.
   - **Nuclear Quantum Effects (`gmd.pimd` & TOML `pimd/rpmd/trpmd/cmd`)**: Unified Ring-Polymer normal-mode `OBABO` engine supporting **`PIMD`** (`PILE-G`/`PILE-L`), **`RPMD`**, **`TRPMD`**, and **`PA-CMD`** across all MLIPs & force fields on multi-GPU or multi-core OpenMP hardware.
   - **Universal Post-Processing Pipeline & 13 Physical Analyzers (`gmd.analysis`, `gmd.analyze`, `@gmd.register_analyzer`)**: Extensible `TrajectoryView` + `TrajectoryPipeline` covering `rdf`, `sq` ($S(q)$ diffraction), `adf` ($P(\theta)$), `steinhardt` ($Q_l, \bar{Q}_l$), `hbonds` + lifetime $C_{\text{HB}}(t)$, Kabsch `rmsd`/RMSF, `shape` ($R_g, \kappa^2$), `density_profile` + 1D Poisson $\Phi(z)$, `msd` + non-Gaussian $\alpha_2(t)$, `vdos`, `ir_spectrum`, Green-Kubo `viscosity`, and `ionic_conductivity` + Haven ratio, plus DP-GEN-compatible GPU Committee `model_devi` (`gmd.active_learning`).
5. **Multi-Node, Multi-GPU & Multi-Core Parallelism (`gmd.distributed`, `gmd.parallel`, `mpirun`/`srun`, `--dist mpi|tcp`)**:
   - **Dual-Backend Multi-Node Runtime (`gmd.DistributedContext`)**: Native HPC **`MPI`** (`OpenMPI` / `MPICH` / `Slurm PMI`) + built-in **zero-dependency POSIX `TCP` full-mesh socket backend** (`MASTER_ADDR` / `WORLD_SIZE` / `RANK`) with hierarchical 2D `ReplicaGroup × SpatialGroup` communicator splitting (`ctx.split_2d(n_replicas=...)`).
   - **Multi-Node 3D Brick Spatial Domain Decomposition (`gmd.DistributedSimulation`, `--dd-grid Px,Py,Pz`)**: Automatic minimal-surface 3D brick factorization, Plimpton 6-way forward ghost halo exchange, reverse remote-ghost MLIP force folding (exact machine-precision parity vs 1-GPU), dynamic 3-axis atom migration, and configurable multi-hop `halo_layers` for message-passing GNNs.
   - **Multi-Node Ring-Polymer `PIMD`, Multiple-Walkers `WT-MetaD / OPES / ABF`, Temperature-Exchange `REMD` & `CI-NEB`**: Unified `comm=ctx` acceleration across all quantum, free-energy, and transition-state solvers.
   - **Single-Node Multi-Core OpenMP CPU (`--device cpu --threads N`) & Multi-GPU Slab DD (`gmd.DomainDecomposedSimulation`) + `gmd.ReplicaPool`**.
6. **DMFF-Inspired Traditional & Differentiable Force-Field Suite (`gmd.dmff`, `gmd.fep`, `cuFFT` PME)**:
   - **GPU `cuFFT` Smooth PME (4th-Order Cardinal B-Spline) + Dispersion Tail LRC (`coul_method="pme"`, `--pme`)**
   - **Virtual Sites (`colinear` halogen $\sigma$-hole, `bisector` DMFF site, `linear3` TIP4P/OPC M-site) + `NBFix` Pair Tables + OpenMM/DMFF `<ForceField>` XML Loader (`gmd.load_dmff_xml`)**
   - **Tang-Toennies Damped Born-Mayer-Dispersion (`born_mayer_tt`)**: Pure Array-API $A e^{-Br} - \sum_{n\in\{6,8,10\}} f_n(Br) C_n/r^n$ frontend AOT-compiled to CUDA `.so`.
   - **Differentiable `QEq` (Constant-$Q$ & Constant-Potential Electrode `CONP`) + ADMP `Thole` Induced-Dipole Polarizable Electrostatics (`gmd.solve_qeq`, `gmd.eval_thole_polarizable`)**
   - **Beutler Softcore Alchemical $\lambda$-FEP + Log-Space `BAR` / `MBAR` + Differentiable `ForceFieldOptimizer` (`gmd.eval_softcore_alchemical`, `gmd.solve_bar`, `gmd.solve_mbar`, `gmd.ForceFieldOptimizer`)**

---

## Verified RTX 5090 Performance (`sm_120`, CUDA 12.9.1, `compute-sanitizer memcheck`: 0 errors)

> Full multi-scale tables (`N = 96` to `472,392` atoms), baseline methodology, and binary size comparisons are documented in **[Performance & Footprint Benchmarks](docs/guide/benchmarks.md)** ([在线文档](https://generativemd.readthedocs.io/en/latest/guide/benchmarks.html)).
> Note on `ns/day`: $\text{ns/day} = 86\,400 \times \Delta t\text{ (fs)} / t_{\text{step}}\text{ (µs)}$. Water rows use strict flexible-bond $\Delta t = 0.5\text{ fs}$ (`104.4 µs/step` on `DPA4C-Air` = `413.8 ns/day @ 0.5 fs` / `0.83 µs/day @ 1.0 fs` / **`1.66 µs/day @ 2.0 fs`**; `83.1 µs/step` on `DPA4C-Mini` = `520.0 ns/day @ 0.5 fs` / **`1.04 µs/day @ 1.0 fs`** / **`2.08 µs/day @ 2.0 fs`**). DeePMD `1.00×` baselines are compressed `.pt2` + `LAMMPS deepmd/kk` (relative to uncompiled PyTorch/ASE `.pt`, speedups are **`35×–55×`**).

| Model / System | `N` Atoms | `GenerativeMD` Throughput (`t_step`) | Speedup vs Fastest Native Baseline | Bundle Size & Physics Verification |
| :--- | ---: | :--- | :--- | :--- |
| **DPA4C-Air (`fp16`)** Water (`0.5 fs`) | 96 | **`413.8 ns/day`** (`104.4 µs/step`) | **`3.55×`** vs `deepmd/kk .pt2` *(~40× vs eager `.pt`)* | `2.25 MB` (**67×** smaller), `\|ΔE\|=0.38 meV/at` |
| **DPA4C-Air (`fp16`)** Water (`0.5 fs`) | 1,536 | **`298.5 ns/day`** (`144.7 µs/step`) | **`3.30×`** vs `deepmd/kk .pt2` | `F_RMSE=1.05e-3 eV/Å`, `NVE=0.21 meV/at` |
| **DPA4C-Air (`fp16` / `fp16_fast`)** Water | 65,535 | **`19.09 / 19.92 ns/day`** | **`2.00× / 2.09×`** vs `deepmd/kk .pt2` | `memcheck: 0 errors`, `NVE=0.14 meV/at` |
| **DPA4C-Air (Strict `fp32`)** Water (`0.5 fs`) | 96 / 1,536 | **`360.1 / 223.1 ns/day`** | **`3.09× / 2.47×`** vs `deepmd/kk .pt2` *(same FP32!)* | `\|ΔE\|=0.0000 meV/at`, `F_RMSE=6.9e-7 eV/Å` |
| **DPA4C-Mini (`fp16`)** Water (`0.5 fs`) | 96 / 65,535 | **`520.0 / 31.27 ns/day`** (`83.1 µs`) | **`4.16× / 1.69×`** vs `deepmd/kk .pt2` *(`1.04 µs/d @ 1 fs`)* | `3.0 MiB` (118-el, **10.9×** smaller vs `32.1 MiB`) |
| **NEP89** Diamond Si (`1.0 fs`) | 216 / 8,000 | **`1,629.7 / 747.4 ns/day`** *(`1.63 µs/d`)* | **`9.32× / 12.11×`** vs `GPUMD-WPE` (**`23.4× / 26.1×`** vs `GPUMD`) | `0.89 MB .so` (**216×** smaller than `192 MB` WPE) |
| **NEP89** Diamond Si (`1.0 fs`) | 64,000 | **`166.1 ns/day`** (`123.0 M atom-step/s`) | **`7.39×`** vs `GPUMD-WPE` / **`15.19×`** vs `GPUMD` | `\|ΔE\|<=0.0004 meV/at`, `memcheck: 0` |
| **`Si_2022_NEP4_3body`** Si (`1.0 fs`) | 216 / 262,144 | **`1,687.1 / 33.6 ns/day`** (`101.9 M/s`) | **`5.04× / 2.88×`** vs closed-source `GPUMD-WPE` | `F_RMSE=4.0e-6 eV/Å`, `NVE=0.042 meV/at` |
| **`MACE-OFF23-small`** (`L_max=3, ν=3`) | 96 / 768 / 6,144 | **`41.5 / 19.0 / 3.69 ns/day`** | **`30.7× / 14.3× / 6.36×`** vs PyTorch+`e3nn` | `1.09 MB .so`, `\|ΔE\|=0.026 meV/at` |
| **`DeePMD-SeA` (`se_e2_a`)** Water | 96 / 768 / 6,144 | **`86.7 / 48.8 / 16.5 ns/day`** | **`26.6× / 20.1× / 15.5×`** vs DeePMD GPU `.pth` | `0.91 MB .so`, `F_RMSE=2.6e-7 eV/Å` |
| **`SevenNet-0` / `DPA-4.5-Mini` / `Orb-v3-25M`** | 96 | **`7.76 / 7.04 / 4.78 ns/day`** | **`13.0× / 12.4× / 5.23×`** vs native PyTorch | `1.65–2.88 MB .so`, `NVE<=0.038 meV/at` |
| **`DPA4-Air`** (118-el 3-Block SO(3)+Lebedev) | 96 / 1,536 | **`2.76 / 0.20 ns/day`** | **`4.38×`** (`N=96`); **`N=1,536` 0 OOM** *(PyTorch+Triton OOMs)* | `3.56 MB .so`, `\|ΔE\|=0.016 meV/at` |
| **Stillinger-Weber** Si / **OpenMP 16-Core CPU** | 262,144 | **`76.75 M atom-step/s`** / **`13.2×` (16c)** | Pure Array-API $O(E)$ CUDA kernel & lock-free OpenMP | `NVE=0.030 meV/at`, `<1e-12` CPU/GPU parity |

---

## Build & Installation

```bash
# 1. Build standalone pure-CUDA / OpenMP / MPI+TCP HPC engine (`build/gmd` & `build/libgmd_core.so`)
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
cmake --build build -j

# 2. Install Python package + link latest GenerativeQC TensorIR compiler from GitHub master (3s, no C++ QC build needed)
python -m pip install -e ".[compiler]"
gmd-py setup-compiler
# (Or link an existing local GenerativeQC checkout:  gmd-py setup-compiler --src /path/to/generativeqc)
```

---

## Documentation & Runnable Examples

Full user documentation (Sphinx + MyST, English & Chinese) lives under [`docs/`](docs/index.md) and builds with `python -m sphinx -W -b html docs docs/_build/html`:

| Chapter | Link |
| :--- | :--- |
| **Documentation Home, Architecture & Benchmarks** | [`docs/index.md`](docs/index.md) · [`docs/guide/gqc-coupling.md`](docs/guide/gqc-coupling.md) · [`docs/guide/benchmarks.md`](docs/guide/benchmarks.md) |
| **中文完整用户指南（快速上手、生态迁移与全功能手册）** | [`docs/zh/guide.md`](docs/zh/guide.md) |
| **Installation, 5-Minute Quickstart & Ecosystem Migration (LAMMPS / GPUMD / GROMACS / AMBER)** | [`docs/getting-started/installation.md`](docs/getting-started/installation.md) · [`quickstart.md`](docs/getting-started/quickstart.md) · [`ecosystems.md`](docs/getting-started/ecosystems.md) |
| **18 Potentials, Hybrid Composition & DMFF / PME / Polarizable FF / Alchemical FEP** | [`docs/guide/potentials.md`](docs/guide/potentials.md) · [`dmff-and-fep.md`](docs/guide/dmff-and-fep.md) |
| **Thermal Transport (NEMD / Kapitza / GK), Mechanics, Phonons & CI-NEB** | [`docs/guide/thermal-and-mechanics.md`](docs/guide/thermal-and-mechanics.md) |
| **Path-Integral Quantum Dynamics (`PIMD / RPMD / TRPMD / PA-CMD`)** | [`docs/guide/pimd.md`](docs/guide/pimd.md) |
| **Universal `CV` Algebra & Composable Enhanced Sampling (`WT-MetaD / OPES / ABF / GaMD / WHAM`)** | [`docs/guide/enhanced-sampling.md`](docs/guide/enhanced-sampling.md) |
| **Post-Processing Pipeline (`gmd.analyze`) & 13 Physical Analyzers** | [`docs/guide/post-processing.md`](docs/guide/post-processing.md) |
| **Multi-Core OpenMP, Multi-GPU & Multi-Node HPC Scaling (`MPI` + Zero-Dep `TCP`)** | [`docs/guide/parallel-and-hpc.md`](docs/guide/parallel-and-hpc.md) |
| **CLI, `gmd.toml` Schema, Physical Units & Python API Reference** | [`docs/reference/cli-and-toml.md`](docs/reference/cli-and-toml.md) · [`units-and-conventions.md`](docs/reference/units-and-conventions.md) · [`python-api.md`](docs/reference/python-api.md) |
| **Runnable Scripts, `gmd.toml` Templates & Slurm Multi-Node Launchers** | [`examples/`](examples/README.md) |

---

## Flagship Scientific Workflows

### 1. GPU-Native Thermal Conductivity & Kapitza Conductance (`gmd.thermal`)

```python
import generativemd as gmd

sys = gmd.load("silicon_nanowire.xyz")
pot = gmd.potential("nep.txt", precision="fp32")

res = gmd.compute_thermal_conductivity_nemd(
    sys, pot,
    axis="z", geometry="fixed_ends",
    temp=300.0, delta_temp=60.0,
    warmup_steps=50_000, production_steps=200_000, dt_fs=1.0,
)
print(f"kappa = {res.kappa_w_mk:.2f} +- {res.kappa_stderr_w_mk:.2f} W/(m*K)")
```

Or run directly on a supercomputer without Python via `srun gmd run thermal.toml`:

```toml
[system]
file = "silicon_nanowire.xyz"

[potential]
bundle = "nep_si.so"

[[stage]]
name = "nemd_kappa"
ensemble = "thermal_nemd"
axis = "z"
geometry = "fixed_ends"
temp_hot = 330.0
temp_cold = 270.0
dt_fs = 1.0
warmup = 50_000
steps = 200_000
```

### 2. Elastic Tensor, Birch-Murnaghan EOS & Phonon Free Energy (`gmd.mechanics`)

```python
el  = gmd.compute_elastic_constants(sys_unit, pot, relax_internal=True)
eos = gmd.compute_eos_birch_murnaghan(sys_unit, pot)
vib = gmd.compute_vibrational_thermodynamics(sys_unit, pot, temp_k=300.0)
print(f"C11={el.c11_gpa:.1f} GPa, C12={el.c12_gpa:.1f} GPa, B0={eos.b0_gpa:.1f} GPa, ZPE={vib.zpe_ev:.3f} eV")
```

### 3. Transition-State Barriers via GPU CI-NEB (`gmd.neb`)

```python
neb = gmd.run_cineb(reactant, product, pot, n_images=9, climb=True, fmax=0.03)
print(f"Forward barrier = {neb.barrier_forward_ev:.3f} eV ({neb.barrier_forward_kcal_mol:.2f} kcal/mol)")
neb.write_path_extxyz("mep_path.extxyz")
```

### 4. GPU Umbrella Sampling + WHAM Free-Energy PMF & Steered MD (`gmd.sampling`)

```python
cv = gmd.CollectiveVariable.distance(0, 1)
pmf = gmd.run_umbrella_pmf(sys, pot, cv, centers=[1.5, 1.7, 1.9, 2.1, 2.3], k_spring=25.0, temp=300.0)
```

### 5. Liquid Transport (`RDF`, `MSD/D`, `VDOS`) & Committee Active Learning (`model_devi`)

```python
frames = gmd.read_trajectory_extxyz("prod.extxyz")
rdf  = gmd.compute_rdf(frames, pair=("O", "O"))
diff = gmd.compute_msd_diffusion(frames, dt_ps=0.1, species="O")
vdos = gmd.compute_vacf_vdos(frames, dt_ps=0.005)

committee = gmd.CommitteeEvaluator(["m0.so", "m1.so", "m2.so", "m3.so"])
selection = committee.screen_trajectory(frames, lo_sigma=0.05, hi_sigma=0.25)
```

---

## Built-In Array-API Potential Library (`generativemd.potentials`)

| Category | Modules & Entry Points |
| :--- | :--- |
| **DeePMD Family** | `deepmd` (`dpa4c`, `dpa4`), `dpa45` (`DPA-4.5` multi-task), `deepmd_sea` (`se_e2_a`) |
| **Materials & Universal MLIPs** | `nep` (`nep4` / `NEP89`), `mace`, `sevennet`, `orb_v3`, `grace` (`GRACE-1L/2L`), `esen` |
| **Molecular & Equivariant MLIPs** | `ani` (`ANI-1x/2x`), `nequip`, `painn` |
| **Classical, SAPT/DMFF & Reactive Force Fields** | `lj` (12-6), `born_mayer_tt` (`dmff_tt` Tang-Toennies damped Born-Mayer + $C_6/C_8/C_{10}$), `sw` ($O(E)$ Stillinger-Weber), `eam` (EAM-alloy splines), `tersoff` ($O(E)$ bond-order), `reaxff` (differentiable $O(E)$ ReaxFF) |

## License

MIT License.
