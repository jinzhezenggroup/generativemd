# Ecosystem Compatibility & Migration Guide

`GenerativeMD` natively reads and writes file formats from **four major MD communities** — **GPUMD / ASE**, **LAMMPS**, **GROMACS**, and **AMBER** — plus **VASP `POSCAR`**, **`PDB`**, and binary **CHARMM/NAMD/VMD `.dcd`** trajectories, identically in both C++17 (`gmd`) and Python (`gmd.load`).

---

## Supported Structure, Topology & Trajectory Formats

| Format | Extensions | Python Reader / Writer | C++ `gmd` CLI / TOML | Carries Force-Field Topology? |
| :--- | :--- | :--- | :--- | :--- |
| **Extended XYZ** (ASE / GPUMD) | `.extxyz`, `.xyz` | `gmd.load` / `read_extxyz` / `sys.write_extxyz` | `--data model.xyz` | Coordinates, full 3×3 triclinic `Lattice="..."`, velocities |
| **VASP POSCAR / CONTCAR** | `POSCAR`, `.vasp` | `gmd.load` / `read_poscar` / `sys.write_poscar` | `--data POSCAR` | Full 3×3 triclinic lattice, species, direct/Cartesian coords |
| **LAMMPS Data** (`atomic`, `charge`, `full`) | `.data`, `.lmp` | `gmd.load(..., elements=...)` / `sys.write_lammps_data` | `--data in.data --elements O,H` | Orthorhombic & triclinic (`xy xz yz`) box, masses, charges, velocities |
| **GROMACS Coordinate + Topology** | `.gro` + `.top` | `gmd.load("conf.gro", topology="topol.top")` / `sys.write_gro` | `--data conf.gro --topology topol.top` | Full 9-component triclinic `.gro` box, bonds, angles, proper/RB dihedrals, 1-4 pairs, exclusions, LJ + charges (converted nm/kJ → Å/eV) |
| **AMBER Parm7 + Restart** | `.prmtop` + `.inpcrd`/`.rst7` | `gmd.load("crd.inpcrd", topology="sys.prmtop")` | `--data crd.inpcrd --topology sys.prmtop` | Orthorhombic & triclinic (`a b c alpha beta gamma`), bonds, angles, dihedrals, `SCEE`/`SCNB` 1-4 scaling, exclusions, LJ $A_{ij}/B_{ij}$ + charges (kcal → eV) |
| **Protein Data Bank** | `.pdb` | `gmd.load` / `read_pdb` | Python `gmd-py convert` | Orthorhombic & triclinic `CRYST1` cell, `ATOM`/`HETATM` elements & coords |
| **OpenMM / DMFF XML** | `.xml` | `gmd.load_dmff_xml("ff.xml")` | Python API | Atom types, harmonic bonds/angles, periodic torsions, LJ + `NBFixPair`, charges |
| **CHARMM / NAMD / VMD Binary Trajectory** | `.dcd` | `gmd.read_dcd("traj.dcd", return_cell=True)` | `--traj traj.dcd` | Compact IEEE-754 FP32 coordinates + full triclinic unit-cell records |

### Triclinic Simulation Cells

All four ecosystems support **general 3×3 triclinic cells** (hexagonal, monoclinic, truncated octahedron, sheared crystals). Internally `GenerativeMD` canonicalizes any right-handed 3×3 lattice into the LAMMPS upper-triangular frame (`a = (lx, 0, 0)`, `b = (xy, ly, 0)`, `c = (xz, yz, lz)`), rotating atomic coordinates and velocities by the exact proper `SO(3)` rotation when needed and keeping an orthorhombic zero-overhead fast path whenever `xy == xz == yz == 0`.

---

## Migrating from LAMMPS

### Input Translation

```text
# LAMMPS input script (in.lammps)
units           metal
atom_style      atomic
boundary        p p p
read_data       water.data

pair_style      deepmd DPA4C-Air.pt
pair_coeff      * * O H

neighbor        1.0 bin
neigh_modify    every 1 delay 0 check yes

velocity        all create 300.0 12345
fix             1 all temp/csvr 300.0 300.0 0.1 12345
fix             2 all nve
timestep        0.0005
thermo          100
dump            1 all custom 200 traj.xyz id type x y z
run             10000
```

Equivalent **`gmd.toml`**:

```toml
[system]
file = "water.data"
elements = ["O", "H"]   # maps LAMMPS atom types 1 -> O, 2 -> H

[potential]
bundle = "dpa4c_air_fp16.so"
skin = 1.0

[[stage]]
name = "nvt_water"
ensemble = "nvt_csvr"
dt_fs = 0.5             # GenerativeMD uses fs directly (0.0005 ps = 0.5 fs)
temp = 300.0
tau_fs = 100.0          # 0.1 ps = 100.0 fs
seed = 12345
thermo = 100
traj = "traj.extxyz"
traj_every = 200
steps = 10_000
```

### Key Differences to Keep in Mind

- **Time units**: LAMMPS `units metal` specifies `timestep` and `Tdamp` in **picoseconds (`ps`)**, whereas `GenerativeMD` specifies `dt_fs` and `tau_fs` in **femtoseconds (`fs`)** (`1 ps = 1000 fs`) while keeping energy in `eV`, length in `Å`, pressure in `bar`, and velocities in `Å/ps`.
- **Element mapping**: LAMMPS `.data` files often store numeric atom types `1, 2, ...` without chemical symbols (unless `# O` comments appear in the `Masses` section). Pass `elements=["O", "H"]` in Python / TOML or `--elements O,H` on the CLI.

---

## Migrating from GPUMD

`GenerativeMD` reads GPUMD `model.xyz` (Extended XYZ with `Lattice="..."`) and NEP `nep.txt` potentials natively, and includes an **automatic `run.in` → `gmd.toml` converter**!

### One-Command `run.in` Conversion

```bash
# 1. AOT-compile your GPUMD nep.txt into a TensorIR CUDA .so bundle (7–15x faster on RTX 5090!)
gmd-py compile nep.txt --frontend nep --precision fp32 --out-dir ./bundles

# 2. Convert GPUMD run.in directly into gmd.toml
gmd-py from-gpumd run.in --structure model.xyz --bundle ./bundles/nep_si.so -o gmd.toml

# 3. Execute on GPU
./build/gmd run gmd.toml
```

Or programmatically in Python:

```python
import generativemd as gmd

toml_text = gmd.convert_gpumd_run_in(
    "run.in",
    structure_file="model.xyz",
    compiled_bundle="nep_si.so",
)
```

### GPUMD Thermal Conductivity Workflows

GPUMD users running **NEMD Langevin dual-thermostat** or **equilibrium Green-Kubo** thermal transport can use `gmd.thermal` directly (see [Thermal Transport, Mechanics, Phonons & CI-NEB](../guide/thermal-and-mechanics.md)):

- `ensemble heat_lan ...` in GPUMD $\longrightarrow$ `ensemble = "thermal_nemd"` in `gmd.toml` or `gmd.compute_thermal_conductivity_nemd(...)` in Python (with automatic steady-state linear interior $|dT/dz|$ fitting, heat-bath energy-balance verification, and block-averaged $\kappa \pm \sigma_\kappa$ error bars!).

---

## Migrating from GROMACS & AMBER

`GenerativeMD` parses GROMACS (`.gro` + `.top`) and AMBER (`prmtop` + `inpcrd`) molecular topologies **natively without external AmberTools or GROMACS installations**, converting all internal units automatically to `GenerativeMD`'s `metal` standard (`eV`, `Å`, `amu`, `e`):

```python
import generativemd as gmd
from generativemd.core.system import COUL_PME

# Load GROMACS (.gro + .top)
sys_gmx = gmd.load("solvated.gro", topology="topol.top")

# Or load AMBER (.inpcrd + .prmtop)
sys_amb = gmd.load("system.inpcrd", topology="system.prmtop")

# Enable cuFFT 4th-order B-spline Smooth PME + analytical LJ tail dispersion LRC
assert sys_gmx.topology is not None
sys_gmx.topology.coul_method = COUL_PME
sys_gmx.topology.pme_grid_spacing = 1.0  # Angstrom
sys_gmx.topology.disp_lrc = True

with gmd.Simulation(sys_gmx, "topology") as sim:
    sim.minimize(fmax=0.05, steps=1000)
    sim.run(10_000, integrator=gmd.CRescale(temp=300.0, press_bar=1.0, dt_fs=1.0))
```

### Automatic Unit & Force-Field Conversions Performed by `GenerativeMD`

| Ecosystem | File Convention | Automatic Conversion into GenerativeMD (`eV`, `Å`) |
| :--- | :--- | :--- |
| **GROMACS** | Distances in `nm`, energies in `kJ/mol`, `comb-rule` 2 (Lorentz-Berthelot) or 3 (Geometric), Ryckaert-Bellemans / periodic dihedrals, `[ pairs ]` with `fudgeLJ` / `fudgeQQ` | `1 nm = 10 Å`, `1 kJ/mol = 0.010364269656 eV`, exact RB-to-Fourier expansion, sorted exclusion CSR |
| **AMBER** | Distances in `Å`, energies in `kcal/mol`, `%FLAG CHARGE` scaled by `18.2223`, full `%FLAG LENNARD_JONES_ACOEF / BCOEF` pair matrix (incl. `NBFIX` overrides), per-dihedral `SCEE_SCALE_FACTOR` & `SCNB_SCALE_FACTOR`, negative torsion indices, `CMAP_*` (`ff19SB`) & `CHARMM_CMAP_*` / `CHARMM_UREY_BRADLEY` / `CHARMM_IMPROPERS` (Chamber) | `1 kcal/mol = 0.04336410424 eV`, $q = q_{\text{amber}} / 18.2223$, automatic `NBFix` pair table when off-diagonal $(A_{ij}, B_{ij})$ differs from Lorentz-Berthelot, native 2D periodic bicubic `CMAP` |

---

## Converting Between File Formats (`gmd-py convert`)

Use `gmd-py convert` to translate structures across ecosystems from the command line:

```bash
# Convert VASP POSCAR to Extended XYZ
gmd-py convert POSCAR structure.extxyz

# Convert LAMMPS .data to Extended XYZ
gmd-py convert water.data water.extxyz --elements O,H

# Convert GROMACS .gro to LAMMPS .data
gmd-py convert conf.gro conf.data --topology topol.top
```
