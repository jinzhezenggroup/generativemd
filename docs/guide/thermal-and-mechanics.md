# Thermal Transport, Crystal Mechanics, Phonons, CI-NEB & Active Learning

`GenerativeMD` provides high-throughput materials and chemical property workflows that operate **uniformly across all {{ n_potentials }} compiled MLIP/FF `.so` bundles and AMBER/GROMACS/CHARMM/Class-II topologies**.

---

## 1. Thermal Conductivity & Kapitza Conductance (`gmd.thermal`)

Thermal transport is a flagship strength of `GenerativeMD`, implementing **both** 100% GPU-resident Non-Equilibrium MD (**Dual-Bath Langevin NEMD**) and Equilibrium MD (**FFT Green-Kubo**).

### A. GPU Dual-Bath Langevin NEMD (`compute_thermal_conductivity_nemd`)

During NEMD, the GPU kernel accumulates exact cumulative thermostat energy exchange $\Delta E_{\text{hot}}(t)$ and $\Delta E_{\text{cold}}(t)$ on every step, verifying steady-state energy conservation (`energy_imbalance_ratio` $\approx 0$) and computing Fourier thermal conductivity $\kappa \pm \sigma_\kappa$ via block-jackknife error analysis:

$$\kappa = \frac{J_q}{|dT/dz|}, \qquad J_q = \begin{cases} \dfrac{dQ/dt}{2 A_{\perp}} & (\text{symmetric\_periodic: 2 heat paths}) \\[6pt] \dfrac{dQ/dt}{A_{\perp}} & (\text{fixed\_ends: 1 unidirectional path}) \end{cases}$$

```python
import generativemd as gmd

sys = gmd.load("silicon_supercell.extxyz")
pot = gmd.potential("nep89.txt", precision="fp32")

res = gmd.compute_thermal_conductivity_nemd(
    sys,
    pot,
    axis="z",
    geometry="symmetric_periodic",  # or "fixed_ends" for nanowires / heterostructures
    dynamic_slabs=False,  # False for solids, True for diffusing liquids
    temp=300.0,
    delta_temp=60.0,  # T_hot = 330 K, T_cold = 270 K
    equil_steps=20_000,
    warmup_steps=50_000,  # establish steady-state linear dT/dz
    production_steps=200_000,
    dt_fs=1.0,
    tau_fs=50.0,
    n_bins=24,
    n_jackknife_blocks=5,
    progress_every_steps=10_000,  # optional: flushed stdout progress/ETA every 10k steps
)

print(f"kappa = {res.kappa_w_mk:.2f} +- {res.kappa_stderr_w_mk:.2f} W/(m*K)")
print(
    f"Heat flux = {res.heat_flux_w_m2:.3e} W/m^2 | Bath imbalance = {res.energy_imbalance_ratio:.4f}"
)
```

For long HPC/Slurm runs, pass `progress_every_steps` (and optionally `progress_callback`) to either `Simulation.run(...)` or `compute_thermal_conductivity_nemd(...)`. Quiet execution remains the default (`progress_every_steps=None`). When enabled, GenerativeMD synchronizes the GPU stream at each reporting interval and emits structured :class:`~generativemd.ProgressEvent` records across `"equilibration"`, `"warmup"`, and `"production"` stages with completed/total steps, elapsed wall time, throughput (`steps_per_second`, `ns_per_day`), and `eta_seconds`:

```python
import json
from pathlib import Path

status_path = Path("nemd_status.json")


def on_progress(ev: gmd.ProgressEvent) -> None:
    print(ev.format_line(), flush=True)
    status_path.write_text(json.dumps(ev.to_dict(), indent=2), encoding="utf-8")


res = gmd.compute_thermal_conductivity_nemd(
    sys,
    pot,
    geometry="fixed_ends",
    equil_steps=20_000,
    warmup_steps=100_000,
    production_steps=1_000_000,
    progress_every_steps=20_000,
    progress_callback=on_progress,
)
```

### B. Interfacial Kapitza Thermal Conductance ($G_K$)

For solid–solid or solid–liquid heterostructures (e.g. `Si / Ge` or `Graphene / Water`) with an interface located at $z = z_{\text{int}}$, pass `interface_pos_ang=z_int` to automatically extrapolate left/right linear temperature profiles, extract the interfacial temperature jump $\Delta T_K$, and compute Kapitza conductance in $\text{MW/(m}^2\cdot\text{K)}$:

$$G_K = \frac{J_q}{|\Delta T_K|}$$

```python
res_ifc = gmd.compute_thermal_conductivity_nemd(
    heterojunction_sys,
    pot,
    axis="z",
    geometry="fixed_ends",
    temp=300.0,
    delta_temp=50.0,
    interface_pos_ang=54.31,
    warmup_steps=50_000,
    production_steps=200_000,
)
print(f"Kapitza jump = {res_ifc.kapitza_delta_temp_k:.2f} K")
print(f"G_K = {res_ifc.kapitza_conductance_mw_m2k:.1f} MW/(m^2*K)")
```

### C. Equilibrium Green-Kubo Heat-Flux Autocorrelation (`compute_thermal_conductivity_green_kubo`)

Given microscopic heat-current samples $\mathbf{J}(t)$ in $\text{eV}\cdot\text{\AA/ps}$ recorded along an equilibrium NVE trajectory of volume $V$:

$$\kappa_{\alpha\alpha}(t) = \frac{1}{k_B T^2 V} \int_0^t \langle J_\alpha(0)\, J_\alpha(\tau) \rangle\, d\tau$$

```python
gk = gmd.compute_thermal_conductivity_green_kubo(
    heat_currents_ev_ang_ps,  # shape (n_frames, 3)
    dt_ps=0.005,
    temp_k=300.0,
    volume_ang3=sys.volume,
    max_lag_ps=50.0,
)
print("Isotropic Green-Kubo kappa [W/(m*K)]:", gk.kappa_isotropic_w_mk)
```

---

## 2. Elastic Constants, Birch-Murnaghan EOS & Phonon Thermodynamics (`gmd.mechanics`)

```python
import generativemd as gmd

unit_cell = gmd.load("POSCAR")
pot = gmd.potential("si", frontend="sw", precision="fp32")

# 1. Elastic stiffness constants (with internal sublattice relaxation!)
el = gmd.compute_elastic_constants(
    unit_cell,
    pot,
    strain=2e-3,
    relax_initial=True,
    relax_internal=True,  # essential for non-centrosymmetric / diamond sublattices!
    fmax=1e-4,
)
print(
    f"C11 = {el.c11_gpa:.1f} GPa, C12 = {el.c12_gpa:.1f} GPa, B_V = {el.bulk_modulus_voigt_gpa:.1f} GPa"
)

# 2. Third-order Birch-Murnaghan Equation of State (V0, E0, B0, B0')
eos = gmd.compute_eos_birch_murnaghan(unit_cell, pot)
print(
    f"V0 = {eos.v0_ang3:.2f} A^3, B0 = {eos.b0_gpa:.1f} GPa, B0' = {eos.b0_prime:.2f}"
)

# 3. Finite-displacement harmonic phonons & quantum vibrational free energy at 300 K
vib = gmd.compute_vibrational_thermodynamics(unit_cell, pot, temp_k=300.0)
print(
    f"ZPE = {vib.zpe_ev:.4f} eV | F_vib(300K) = {vib.helmholtz_free_energy_vib_ev:.4f} eV"
)
print(
    f"C_V(300K) = {vib.heat_capacity_cv_j_mol_k:.2f} J/(mol*K) | Imaginary modes = {vib.n_imaginary_modes}"
)
```

---

## 3. Reaction Barriers via Climbing-Image NEB (`gmd.neb`)

`gmd.run_cineb` relaxes a chain of `n_images` replicas between reactant and product using Henkelman–Jónsson improved upwind tangents, climbing-image saddle-point force inversion, and global multi-image FIRE 2.0 optimization (on 1 GPU or distributed across multiple nodes via `comm=ctx`):

```python
neb = gmd.run_cineb(
    reactant_sys,
    product_sys,
    pot,
    n_images=9,
    k_spring=5.0,
    climb=True,
    climb_after=15,
    fmax=0.03,
    max_steps=400,
    relax_endpoints=True,
)

print(f"Converged: {neb.converged} in {neb.steps} steps")
print(
    f"Forward barrier: {neb.barrier_forward_ev:.3f} eV ({neb.barrier_forward_kcal_mol:.2f} kcal/mol)"
)
print(
    f"Reverse barrier: {neb.barrier_reverse_ev:.3f} eV ({neb.barrier_reverse_kcal_mol:.2f} kcal/mol)"
)
neb.write_path_extxyz("minimum_energy_path.extxyz")
```

---

## 4. Query-by-Committee Active Learning (`gmd.active_learning`)

Close the **DP-GEN active-learning loop** directly on GPU across $K \ge 2$ independently trained `.so` committee potentials:

$$\sigma_{F,i} = \sqrt{\frac{1}{K} \sum_{k=1}^{K} \left\|\mathbf{F}_i^{(k)} - \langle \mathbf{F}_i \rangle\right\|^2}, \qquad \text{max\_devi\_f} = \max_{1 \le i \le N} \sigma_{F,i}$$

```python
committee = gmd.CommitteeEvaluator(
    ["model_0.so", "model_1.so", "model_2.so", "model_3.so"]
)

frames = gmd.read_trajectory_extxyz("exploration_600K.extxyz")
sel = committee.screen_trajectory(
    frames,
    lo_sigma=0.05,  # < 0.05 eV/A: already accurate
    hi_sigma=0.25,  # [0.05, 0.25) eV/A: select for DFT single-point labeling!
    max_candidates=50,
)
print(
    f"Accurate: {len(sel.accurate_indices)}, DFT Candidates: {len(sel.candidate_systems)}, Failed: {len(sel.failed_indices)}"
)
```
