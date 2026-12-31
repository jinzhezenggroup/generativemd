# CLI & `gmd.toml` Reference Manual

`GenerativeMD` ships two command-line executables:

1. **`gmd`**: Zero-Python standalone C++17/CUDA/OpenMP/MPI+TCP simulation engine built in `build/gmd`.
2. **`gmd-py`** (`python -m generativemd`): Python driver utility for compiler setup (`gmd-py setup-compiler`), AOT potential compilation (`gmd-py compile`), GPUMD `run.in` translation (`gmd-py from-gpumd`), format conversion (`gmd-py convert`), doc catalog syncing (`gmd-py sync-docs`), and TOML workflow launching (`gmd-py run`).

---

## 1. Standalone `gmd` CLI Reference

### Subcommand Mode (`gmd run <config.toml>`)

```bash
gmd run sim.toml [--dist auto|mpi|tcp|loopback]
# Shorthand (when a single .toml argument is passed):
gmd sim.toml
```

### Direct Flag Mode (`gmd [options]`)

```bash
gmd [--model <model.so>] --data <structure> [options]
```

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model <path>` | string | *(optional if FF)* | Path to compiled GenerativeQC potential `.so` bundle. Omit when running pure GROMACS/AMBER force fields. |
| `--weights <path>` | string | Auto `<stem>.weights.bin` | Explicit binary weights file path if stored separately from `<model>.so`. |
| `--data <path>` | string | *required* | Input structure file (`.extxyz`, `.xyz`, `POSCAR`, `.data`, `.gro`, `.inpcrd`). Alias: `--structure`. |
| `--topology <path>` | string | none | Molecular topology file (GROMACS `.top` or AMBER `.prmtop`). Alias: `--top`. |
| `--elements <E1,E2,...>` | CSV | none | Chemical element symbols corresponding to LAMMPS atom types `1..K` (e.g. `O,H`). |
| `--ensemble <mode>` | string | `nve` | Stage mode: `minimize` \| `nve` \| `nvt_csvr` \| `nvt_langevin` \| `npt_crescale`. |
| `--thermostat <mode>` | string | `none` | Convenience alias when `--ensemble` is omitted: `none` (`nve`), `csvr` (`nvt_csvr`), `langevin` (`nvt_langevin`). |
| `--steps <N>` | int | `100` | Number of production MD or FIRE minimization steps. |
| `--warmup <W>` | int | `0` | Warmup steps executed before starting throughput timers and NVE drift statistics. |
| `--dt <fs>` | float | `0.5` | Integration timestep in **femtoseconds (`fs`)**. |
| `--skin <A>` | float | `1.0` | Verlet neighbor-list skin buffer in **Ångström (`Å`)** ($r_{\text{list}} = r_{\text{cut}} + \text{skin}$). |
| `--temp <K>` | float | `300.0` | Target thermostat temperature (and default Maxwell-Boltzmann initial temperature) in **Kelvin (`K`)**. |
| `--press <bar>` | float | `1.0` | Target isotropic pressure in **`bar`** (used by `npt_crescale`). |
| `--tau <fs>` | float | `100.0` | Thermostat coupling relaxation time in **`fs`**. |
| `--fmax <eV/A>` | float | `0.05` | Maximum per-atom force norm convergence threshold $\max_i \|\mathbf{F}_i\|$ (`eV/Å`) for `minimize`. |
| `--seed <S>` | uint64 | `12345` | Deterministic RNG seed for velocity initialization and stochastic thermostats/barostats. |
| `--thermo <K>` | int | `10` | Print thermodynamic summary every `K` steps (`0` disables periodic stdout logging). |
| `--progress-every <K>` | int | `0` | Emit flushed step-level progress & ETA line every `K` steps (`0` disables; alias `--progress-every-steps`). |
| `--check-every <K>` | int | `5` | Check maximum atomic skin displacement every `K` steps to trigger neighbor-list rebuilds. |
| `--traj <path>` | string | none | Output trajectory path; automatically writes Extended XYZ (`.extxyz`/`.xyz`) or binary CHARMM `.dcd` (`.dcd`). |
| `--traj-every <K>` | int | `100` | Save trajectory frame every `K` production steps. |
| `--dump-forces <path>` | string | none | Dump final step atomic forces (`id fx fy fz` in `eV/Å`) to an ASCII file. |
| `--pme` | flag | off (`DSF`) | Enable Smooth Particle-Mesh Ewald (`cuFFT` 4th-order B-spline on GPU, exact Ewald on CPU) for nonbonded Coulomb. |
| `--pme-spacing <A>` | float | `1.0` | Target PME 3D FFT grid spacing in `Å`. |
| `--disp-lrc` | flag | off | Enable analytical isotropic long-range Lennard-Jones dispersion tail corrections to energy and pressure. |
| `--virial` | flag | off | Compute full 6-component virial tensor on thermo steps. |
| `--zero-vel` | flag | off | Initialize atomic velocities to zero instead of drawing a Maxwell-Boltzmann distribution. |
| `--device <backend>` | string | `auto` | Execution backend: `auto` (CUDA if available, else OpenMP CPU), `cuda`, or `cpu`. |
| `--threads <N>` | int | `0` (max cores) | OpenMP CPU thread count per process when `--device cpu`. |
| `--gpus <id0,id1,...>` | CSV | none | Single-node Multi-GPU slab domain decomposition across listed GPU ordinals (e.g. `--gpus 0,1,2,3`). |
| `--dist <backend>` | string | `auto` | Multi-node distributed communicator: `auto` (MPI if under `mpirun`/`srun`, TCP if `WORLD_SIZE>1`, else single), `mpi`, `tcp`, or `loopback`. |
| `--dd-grid <Px,Py,Pz>` | CSV | `0,0,0` (auto) | Explicit 3D brick processor grid (`Px * Py * Pz == world_size`) for distributed spatial domain decomposition. |
| `--halo-layers <L>` | int | `1` | Multi-hop ghost halo multiplier ($r_{\text{halo}} = L \cdot r_{\text{cut}} + \text{skin}$) for multi-layer message-passing GNNs. |

---

## 2. `gmd-py` Helper CLI Reference

```bash
# 0. One-step setup of the GenerativeQC TensorIR MLIP compiler from GitHub master
#    (clones master or links an existing local checkout via --src into site-packages/*.pth)
gmd-py setup-compiler [--src /path/to/generativeqc] [--update]

# 1. AOT-compile a checkpoint or preset into a standalone .so bundle
gmd-py compile <target> \
  [--frontend deepmd|nep|mace|sevennet|orb_v3|ani|nequip|painn|grace|esen|lj|sw|eam|tersoff|reaxff|born_mayer_tt] \
  [--species O,H] \
  [--precision fp64|fp32|tf32|fp16|fp16_fast] \
  [--target cuda|cpu|both|universal|auto] \
  [--arch 120] \
  [--out-dir ./bundles]

# 2. Convert GPUMD run.in into declarative gmd.toml
gmd-py from-gpumd run.in [--structure model.xyz] [--bundle model.so] [-o gmd.toml]

# 3. Convert atomic structures across file formats
gmd-py convert <input> <output.extxyz|output.data> [--topology topol.top] [--elements O,H]

# 4. Run a declarative gmd.toml file via ctypes
gmd-py run sim.toml
```

---

## 3. Complete `gmd.toml` Schema Reference

A `gmd.toml` workflow contains configuration tables (`[system]`, `[potential]`, optional `[execution]`, optional `[distributed]`) followed by one or more sequential `[[stage]]` blocks. Live atomic positions and velocities carry forward automatically from stage to stage!

### `[system]` Table

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `file` *(or `structure`, `data`)* | string | *required* | Path to structure file (relative paths are resolved relative to the directory containing `gmd.toml`). |
| `topology` *(or `top`, `prmtop`)* | string | `""` | Optional GROMACS `.top` or AMBER `.prmtop` path. |
| `elements` | array of strings | `[]` | Element list for numeric LAMMPS atom types (e.g. `["O", "H"]`). |
| `format` | string | auto | Optional format override (`"extxyz"`, `"poscar"`, `"lammps_data"`, `"gro"`, `"amber"`). |
| `box` | `[Lx, Ly, Lz]` or `[Lx, Ly, Lz, xy, xz, yz]` | from file | Override periodic box diagonal lengths (and optional LAMMPS tilt factors) in `Å`. |
| `tilt` | `[xy, xz, yz]` | `[0, 0, 0]` | Optional LAMMPS upper-triangular triclinic tilt factors in `Å`. |
| `cell` | `[[ax, ay, az], [bx, by, bz], [cx, cy, cz]]` | from file | General 3×3 row-vector lattice matrix in `Å` (auto-canonicalized to LAMMPS upper-triangular frame). |
| `pbc` | `bool` or `[bx, by, bz]` | `[true, true, true]` | Periodic boundary flags along `(x, y, z)`. |

### `[potential]` Table

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `bundle` *(or `model`, `so`)* | string | `""` | Single compiled `<model>.so` path. |
| `models` | array of strings | `[]` | Multiple additive `.so` bundles (e.g. `["mlip.so", "zbl.so"]`). |
| `weights` | string | auto | Explicit `.weights.bin` path for the primary bundle. |
| `skin` | float | `1.0` | Verlet neighbor-list skin buffer in `Å`. |
| `nonbonded` | bool | from topology | Enable/disable classical nonbonded LJ + Coulomb evaluation. |
| `nb_rcut` | float | `10.0` | Classical nonbonded real-space cutoff in `Å`. |
| `coul_method` *(or `coulomb`)* | string | `"dsf"` | `"dsf"` (Wolf/Fennell damped-shifted-force) or `"pme"` (`cuFFT` Smooth PME / CPU Ewald). |
| `coul_alpha` | float | `0.20` | DSF/Ewald electrostatic damping parameter $\alpha$ in `1/Å`. |
| `pme_grid_spacing` | float | `1.0` | Smooth PME real-space mesh spacing in `Å`. |
| `disp_lrc` | bool | `false` | Analytical isotropic long-range LJ dispersion tail correction. |

### `[execution]` & `[distributed]` Tables

```toml
[execution]
device = "auto"          # "auto" | "cuda" | "cpu"
threads = 16             # OpenMP threads per process when device = "cpu"
gpus = [0, 1]            # Single-node multi-GPU DD device list (when running 1 process)

[distributed]
backend = "auto"         # "auto" | "mpi" | "tcp" | "loopback"
grid = [2, 2, 2]         # Optional 3D brick grid [Px, Py, Pz]; [0, 0, 0] auto-factorizes
halo_layers = 1          # Set >= 2 for multi-hop message-passing GNNs in spatial DD
```

### `[[stage]]` Blocks

#### A. Classical MD & Minimization Stages (`minimize`, `nve`, `nvt_csvr`, `nvt_langevin`, `npt_crescale`)

```toml
[[stage]]
name = "equil_npt"
ensemble = "npt_crescale"   # "minimize" | "nve" | "nvt_csvr" | "nvt_langevin" | "npt_crescale"
steps = 20_000
warmup = 1_000
dt_fs = 1.0
temp = 300.0
tau_fs = 100.0
init_temp = 300.0           # Optional override; defaults to `temp` on 1st MD stage, `-1` (keep velocities) thereafter
zero_vel = false
press_bar = 1.0             # Scalar P, [P_xy, P_z], [Px, Py, Pz], or [Pxx, Pyy, Pzz, Pxy, Pxz, Pyz] in bar
barostat_mode = "isotropic" # "isotropic" | "semiisotropic" | "anisotropic" | "triclinic" (alias: `coupling`)
surface_tension = 0.0       # Optional total box surface tension gamma = L_z*(P_zz - P_xy) [mN/m] for semiisotropic
tau_p_fs = 1000.0           # Barostat relaxation time [fs]
compressibility = 4.5e-5    # Isothermal compressibility [1/bar]
fmax = 0.05                 # For minimize [eV/A]
max_step = 0.10             # Max per-step atom move in minimize [A]
min_style = "fire"          # "fire" | "cg" | "lbfgs" (alias: `method`)
relax_cell = false          # false | true/"iso" | "aniso" | "xy" | "z" | "triclinic" | [xx,yy,zz,xy,xz,yz]
relax_cell_couple = "none"  # "none"/"aniso" | "iso" | "xy" (alias: `couple`)
pmax_bar = 1.0              # Cell stress convergence tolerance when relax_cell is active [bar]
lbfgs_memory = 10           # History depth m for min_style = "lbfgs"
thermo = 200
progress_every_steps = 0    # >0 prints flushed stage/step/rate/ETA line every K steps (alias: `progress_every`)
check_every = 5
virial = true
seed = 12345
traj = "npt.dcd"            # Or "npt.extxyz" (also supports inline `dump = { file = "npt.dcd", every = 100 }`)
traj_every = 100
dump_forces = ""
```

#### B. GPU Dual-Bath Thermal Transport Stage (`thermal_nemd`)

```toml
[[stage]]
name = "kappa_z"
ensemble = "thermal_nemd"
axis = "z"                        # "x" | "y" | "z"
geometry = "symmetric_periodic"   # "symmetric_periodic" (2 heat paths) | "fixed_ends" (1 heat path)
dynamic_slabs = false             # false for crystals, true for diffusing fluids
n_bins = 24
bath_width_frac = 0.10
fix_width_frac = 0.05             # Used when geometry = "fixed_ends"
temp_hot = 330.0
temp_cold = 270.0
tau_fs = 50.0
dt_fs = 1.0
warmup = 50_000
steps = 200_000
sample_every = 10
progress_every_steps = 0          # >0 prints flushed warmup/production progress & ETA every K steps
```

#### C. Ring-Polymer Quantum Dynamics Stages (`pimd`, `rpmd`, `trpmd`, `cmd`)

```toml
[[stage]]
name = "quantum_water"
ensemble = "pimd"                 # "pimd" | "rpmd" | "trpmd" | "cmd"
n_beads = 32                      # Trotter ring-polymer bead count P
temp = 300.0                      # Physical temperature T [K] (ring polymer runs at P * T)
dt_fs = 0.25
tau_fs = 50.0                     # Centroid thermostat time [fs] (for "pimd")
cmd_gamma = 4.0                   # Adiabatic separation factor gamma_ad (for "cmd")
warmup = 5_000
steps = 25_000
thermo = 50                       # Observables sampling stride
traj = "centroid.extxyz"          # Saves ring-polymer centroid trajectory!
traj_every = 100
```
