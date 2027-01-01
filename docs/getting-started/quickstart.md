# 5-Minute Quickstart

`GenerativeMD` lets you drive the exact same C++/CUDA/OpenMP engine (`libgmd_core.so`) from **interactive Python**, a **declarative multi-stage `gmd.toml` file**, or a **single CLI command**.

---

## Way 1: Python-First API (`import generativemd as gmd`)

All MD time-integration runs natively inside `libgmd_core.so` in C++/CUDA/OpenMP — there is **zero Python per-step loop overhead**.

```python
import numpy as np
import generativemd as gmd

# 1. Build or load any periodic atomic structure (.extxyz, POSCAR, .data, .gro/.top, prmtop/inpcrd)
a0 = 5.431
basis = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.25, 0.25, 0.25],
        [0.0, 0.5, 0.5],
        [0.25, 0.75, 0.75],
        [0.5, 0.0, 0.5],
        [0.75, 0.25, 0.75],
        [0.5, 0.5, 0.0],
        [0.75, 0.75, 0.25],
    ]
)
coords = np.array(
    [
        (np.array([i, j, k]) + b) * a0
        for i in range(4)
        for j in range(4)
        for k in range(4)
        for b in basis
    ]
)  # 512 Si atoms
system = gmd.System(
    symbols=["Si"] * len(coords),
    positions=coords,
    box=(4 * a0, 4 * a0, 4 * a0),
    pbc=(True, True, True),
)

# 2. AOT-compile (and cache on disk) any MLIP checkpoint or built-in Array-API force field:
#    e.g. gmd.potential("DPA4C-Air.pt", precision="fp32")
#    or   gmd.potential("nep89.txt", precision="fp32")
#    or   built-in Stillinger-Weber silicon:
pot = gmd.potential("si", frontend="sw", precision="fp32")

# 3. Relax, equilibrate (NVT + NPT), and sample production dynamics in one GPU session
with gmd.Simulation(system, pot) as sim:
    # A. FIRE 2.0 energy minimization
    min_res = sim.minimize(fmax=0.01, steps=500)
    print(
        f"Minimized PE = {min_res.final_pe_ev:.4f} eV (converged={min_res.converged})"
    )

    # B. Canonical NVT equilibration (Bussi stochastic velocity rescaling CSVR)
    eq_res = sim.run(
        steps=2_000,
        integrator=gmd.CSVR(temp=300.0, dt_fs=1.0, tau_fs=100.0),
        init_temp=300.0,
        thermo=200,
    )

    # C. Isothermal-isobaric NPT equilibration (Bernetti-Bussi C-rescale barostat)
    npt_res = sim.run(
        steps=2_000,
        integrator=gmd.CRescale(
            temp=300.0, press_bar=1.0, dt_fs=1.0, tau_fs=100.0, tau_p_fs=1000.0
        ),
        thermo=200,
    )

    # D. Microcanonical NVE production with trajectory output (.extxyz or binary .dcd)
    prod_res = sim.run(
        steps=5_000,
        integrator=gmd.NVE(dt_fs=1.0),
        thermo=500,
        traj="si_prod.extxyz",
        traj_every=50,
    )
    print(
        f"Throughput: {prod_res.ns_per_day:.2f} ns/day | "
        f"NVE drift: {prod_res.nve_drift_mev_per_atom:.4f} meV/atom"
    )

# 4. Run multiple post-processing analyzers in one trajectory pass!
results = gmd.analyze(
    "si_prod.extxyz",
    dt_ps=0.05,  # 50 steps * 1.0 fs = 0.05 ps between saved frames
    analyzers={
        "rdf": {"r_max": 8.0, "n_bins": 160},
        "adf": {"rcut_ang": 2.8},
        "msd": {"species": "Si"},
        "sq": {"q_max": 12.0},
    },
)
print("Mean Si-Si-Si tetrahedral angle (deg):", results["adf"].mean_angle_deg)
```

---

## Way 2: Declarative `gmd.toml` Workflow (Zero Python at Runtime)

On supercomputer compute nodes, you can run complete multi-stage workflows (`minimize` → `nvt` → `npt` → `pimd` / `thermal_nemd` → `nve`) directly with the standalone `gmd` C++/CUDA binary — **no Python interpreter or conda environment required**:

1. Compile your checkpoint once on a login node or workstation:
   ```bash
   gmd-py compile DPA4C-Air.pt --species O,H --precision fp32 --arch 120 --out-dir ./bundles
   ```
2. Write `water_sim.toml`:
   ```toml
   [system]
   file = "water_1536.data"
   elements = ["O", "H"]

   [potential]
   bundle = "bundles/gmd_deepmd_a1b2c3d4e5f60718.so"
   skin = 1.0

   [execution]
   device = "cuda"

   [[stage]]
   name = "relax"
   ensemble = "minimize"
   fmax = 0.03
   steps = 500

   [[stage]]
   name = "equil_nvt"
   ensemble = "nvt_csvr"
   temp = 300.0
   tau_fs = 100.0
   dt_fs = 0.5
   steps = 10_000
   thermo = 500

   [[stage]]
   name = "prod_nve"
   ensemble = "nve"
   dt_fs = 0.5
   steps = 50_000
   thermo = 1_000
   traj = "water_prod.dcd"
   traj_every = 100
   ```
3. Launch on single GPU, multi-core CPU, or multi-node Slurm cluster:
   ```bash
   # Single GPU
   srun --gres=gpu:1 ./build/gmd run water_sim.toml

   # Multi-node 3D Brick Domain Decomposition across 8 GPUs via MPI
   srun -N 2 --ntasks-per-node=4 --gres=gpu:4 ./build/gmd run water_sim.toml --dist mpi
   ```

---

## Way 3: Direct One-Line CLI (`gmd --model ... --data ...`)

For quick single-command benchmarks or structure relaxations:

```bash
# Compiled MLIP on LAMMPS .data
./build/gmd \
  --model dpa4c_air_fp32.so \
  --data water_1536.data \
  --elements O,H \
  --ensemble nvt_csvr \
  --temp 300 --dt 0.5 --steps 5000 \
  --traj traj.dcd --traj-every 100

# Classical GROMACS topology with cuFFT Smooth PME on GPU (no --model needed!)
./build/gmd \
  --data solvated.gro \
  --topology topol.top \
  --pme --disp-lrc \
  --ensemble npt_crescale --temp 300 --press 1.0 --dt 1.0 --steps 10000

# Pure multi-core OpenMP CPU execution (16 threads, zero GPU needed)
./build/gmd \
  --data solvated.gro --topology topol.top \
  --device cpu --threads 16 \
  --ensemble nvt_langevin --temp 300 --steps 5000
```
