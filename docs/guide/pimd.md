# Path-Integral Quantum Dynamics (`PIMD`, `RPMD`, `TRPMD`, `PA-CMD`)

Light nuclei (especially $\text{H}$, $\text{D}$, $\text{Li}$, and high-frequency covalent stretches at $T \le 400\text{ K}$) exhibit strong **nuclear quantum effects (NQEs)** — Zero-Point Energy ($\text{ZPE}$), quantum delocalization, isotope fractionation, and tunneling — that classical Newtonian MD misses completely.

`GenerativeMD` implements a **unified normal-mode `OBABO` Feynman Ring-Polymer propagator** (`generativemd.pimd` & TOML `pimd/rpmd/trpmd/cmd`) natively in C++/CUDA/OpenMP, supporting **every** potential and force field across single-GPU, multi-GPU, multi-core OpenMP, and multi-node MPI/TCP clusters.

---

## 1. Choosing Between the Four Ring-Polymer Methods

| `mode` | Full Name | Thermostat on Centroid ($k=0$) | Thermostat on Internal Modes ($k>0$) | Best Scientific Use Cases |
| :--- | :--- | :--- | :--- | :--- |
| `"pimd"` | **Equilibrium Path-Integral MD** (Ceriotti et al. 2010 `PILE-G` / `PILE-L`) | Global Bussi stochastic rescaling (`PILE-G`) or Langevin (`PILE-L`) | Optimal critical Langevin damping ($\gamma_k = 2\omega_k$) | **Static quantum equilibrium properties**: ZPE, quantum RDF $g(r)$, heat capacity, molar volume, H/D isotope effects |
| `"rpmd"` | **Ring-Polymer MD** (Craig & Manolopoulos 2004) | None (microcanonical $H_P$) | None (conserves isomorphic $H_P$) | **Quantum reaction rates & self-diffusion coefficients** |
| `"trpmd"` | **Thermostatted RPMD** (Rossi, Ceriotti & Manolopoulos 2014) | **Free** ($\gamma_0 = 0$) | Critically damped ($\gamma_k = \omega_k$) | **Quantum vibrational IR & VDOS spectra** (eliminates spurious ring-polymer spring resonances!) |
| `"cmd"` | **Partially Adiabatic Centroid MD** (Hone, Rossky & Voth 2006) | **Free** ($\gamma_0 = 0$, physical mass $m_i$) | Adiabatically mass-scaled ($\omega_{\text{prop}} = \gamma_{\text{ad}} \omega_P$) + Langevin | **Quantum centroid dynamics & effective quantum PMFs** |

### Rule of Thumb for Bead Count $P$ and Timestep $\Delta t$

- **Number of Trotter beads $P$**: Choose $P \gtrsim \dfrac{\hbar \omega_{\max}}{k_B T}$ (preferably an even integer such as `16`, `24`, `32`, or `64`):
  - Liquid water / organic O–H & C–H stretches ($\omega_{\max} \approx 3800\text{ cm}^{-1}$) at **$300\text{ K}$**: **`n_beads = 32`** (`16` for fast screening; `64` at $100\text{–}200\text{ K}$).
  - Heavy inorganic crystals (e.g. Si, perovskites, $\omega_{\max} \approx 520\text{ cm}^{-1}$) at **$300\text{ K}$**: **`n_beads = 8`–`16`**.
- **Timestep `dt_fs`**: Because the exact free ring-polymer normal-mode rotation (`A` step in `OBABO`) integrates stiff harmonic bead springs **analytically**, `PIMD`, `RPMD`, and `TRPMD` allow nearly the same physical timestep as classical MD (`dt_fs = 0.25–0.5 fs` for water/organics). For `"cmd"` with adiabatic frequency separation `cmd_gamma = 4.0`, use a smaller timestep (`dt_fs = 0.05–0.10 fs`).

---

## 2. Python API (`gmd.run_pimd` & `gmd.PimdSimulation`)

```python
import generativemd as gmd

water = gmd.load("water_256.extxyz")
pot = gmd.potential("DPA4C-Air.pt", species=["O", "H"], precision="fp32")

# One-call equilibrium PIMD simulation
res = gmd.run_pimd(
    water,
    pot,
    n_beads=32,
    mode="pimd",  # "pimd" | "rpmd" | "trpmd" | "cmd"
    temp=300.0,
    dt_fs=0.25,
    tau_centroid_fs=50.0,
    warmup_steps=4_000,
    production_steps=20_000,
    sample_every=10,
    centroid_traj="water_pimd_centroid.extxyz",
    traj_every=50,
)

print(f"<V>          = {res.mean_potential_ev:.4f} eV")
print(
    f"<K_cv>       = {res.mean_quantum_ke_virial_ev:.4f} eV  (low-variance centroid-virial KE!)"
)
print(f"<K_prim>     = {res.mean_quantum_ke_prim_ev:.4f} eV  (primitive Barker KE)")
print(f"<E_quantum>  = {res.mean_quantum_total_ev:.4f} eV")
print(f"Bead spread  = {res.mean_radius_of_gyration_ang:.4f} A")
```

:::{tip}
Always prefer **`res.mean_quantum_ke_virial_ev`** (the centroid-virial quantum kinetic energy estimator, whose statistical variance is independent of $P$) over `mean_quantum_ke_prim_ev` (whose variance grows linearly with $P$). At convergence, both estimators have the exact same expectation value!
:::

### Inspecting Individual Beads & Quantum IR Spectra via `TRPMD`

```python
with gmd.PimdSimulation(
    water, pot, n_beads=32, mode="trpmd", temp=300.0, dt_fs=0.25
) as psim:
    psim.run(20_000, warmup=4_000, centroid_traj="trpmd_centroid.extxyz", traj_every=4)
    centroid_xyz = psim.centroid_positions
    bead0_xyz = psim.get_bead_positions(0)

# Compute artifact-free quantum IR / VDOS spectrum directly from the TRPMD centroid trajectory!
spec = gmd.analyze("trpmd_centroid.extxyz", ["vdos", "ir_spectrum"], dt_ps=0.001)
```

---

## 3. Multi-GPU & Multi-Node Bead Parallelism

Evaluating $P = 32$ beads per MD step is embarrassingly parallel across beads:

- **Single-node Multi-GPU**: pass `devices=[0, 1, 2, 3]` to distribute `32` beads across 4 GPUs (`8` beads/GPU).
- **Multi-node MPI or Zero-Dep TCP**: pass `comm=ctx` to distribute `32` beads across `R` cluster ranks (`32 / R` beads per GPU):

```python
with gmd.DistributedContext.init("auto") as ctx:
    res = gmd.run_pimd(
        water,
        pot,
        n_beads=32,
        mode="pimd",
        temp=300.0,
        warmup_steps=4_000,
        production_steps=20_000,
        comm=ctx,
    )
```

---

## 4. Declarative `gmd.toml` Quantum Stages

```toml
[system]
file = "water_256.extxyz"

[potential]
bundle = "dpa4c_air_fp32.so"

[[stage]]
name = "classical_warmup"
ensemble = "nvt_csvr"
temp = 300.0
dt_fs = 0.5
steps = 5_000

[[stage]]
name = "quantum_trpmd"
ensemble = "trpmd"      # "pimd" | "rpmd" | "trpmd" | "cmd"
n_beads = 32
temp = 300.0
dt_fs = 0.25
warmup = 2_000
steps = 20_000
thermo = 20
traj = "trpmd_centroid.dcd"
traj_every = 10
```
