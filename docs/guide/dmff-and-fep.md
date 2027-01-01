# DMFF, PME, Rigid Constraints, CHARMM/Class-II & Alchemical FEP

Beyond compiled machine-learning potentials, `GenerativeMD` provides a full **biomolecular, polymer, polarizable, and differentiable physical force-field suite** inside `libgmd_core.so` (`CUDA` GPU + `OpenMP` CPU), `generativemd.dmff`, and `generativemd.fep`.

---

## 1. Smooth Particle-Mesh Ewald (`cuFFT` PME) & Dispersion LRC

By default, classical topologies use Wolf/Fennell Damped-Shifted-Force (`COUL_DSF`) electrostatics. For high-accuracy crystal lattices, electrolytes, interfaces, and biomolecular solvation, enable **4th-order Cardinal B-spline Smooth PME** (powered natively by `cuFFT` on GPU and exact reciprocal-space Ewald on OpenMP CPU) plus analytical isotropic **long-range Lennard-Jones dispersion tail corrections (`disp_lrc`)**:

```python
import generativemd as gmd

sys = gmd.load("electrolyte.gro", topology="electrolyte.top")
assert sys.topology is not None

sys.topology.coul_method = (
    gmd.COUL_PME
)  # 4th-order B-spline cuFFT PME (GPU) / Ewald (CPU)
sys.topology.coul_alpha = 0.30  # Ewald splitting parameter beta [1/Angstrom]
sys.topology.pme_grid_spacing = 1.0  # Target 3D FFT mesh spacing [Angstrom]
sys.topology.disp_lrc = (
    True  # Exact multi-component isotropic C6/C12 tail energy & pressure
)

with gmd.Simulation(sys, "topology", device="cuda") as sim:
    pe, forces, vir6 = sim.eval(compute_virial=True)
    sim.run(20_000, integrator=gmd.CRescale(temp=298.15, press_bar=1.0, dt_fs=1.0))
```

In `gmd.toml` or CLI:

```toml
[potential]
coul_method = "pme"
coul_alpha = 0.30
pme_grid_spacing = 1.0
disp_lrc = true
```

---

## 2. Massless Virtual Sites & `NBFix` Pair Overrides

`libgmd_core.so` places massless off-center interaction sites (`mass = 0`) prior to force evaluation and projects all virtual-site forces and virial contributions back onto parent real atoms via the **exact analytical chain-rule Jacobian** on both CUDA GPUs and OpenMP CPUs:

| Constant | Geometry | Typical Applications |
| :--- | :--- | :--- |
| `gmd.VSITE_COLINEAR` (`1`) | $\mathbf{r}_v = \mathbf{r}_0 + d\,\frac{\mathbf{r}_0 - \mathbf{r}_1}{\|\mathbf{r}_0 - \mathbf{r}_1\|}$ | Halogen $\sigma$-hole (Cl/Br/I), linear CO$_2$/N$_2$ lone pairs |
| `gmd.VSITE_BISECTOR` (`2`) | $\mathbf{r}_v = \mathbf{r}_0 + d\,\frac{\hat{\mathbf{u}}_{10} + \hat{\mathbf{u}}_{20}}{\|\hat{\mathbf{u}}_{10} + \hat{\mathbf{u}}_{20}\|}$ | DMFF aromatic / pyridine / furan lone-pair sites |
| `gmd.VSITE_LINEAR3` (`3`) | $\mathbf{r}_v = \mathbf{r}_0 + w_1(\mathbf{r}_1 - \mathbf{r}_0) + w_2(\mathbf{r}_2 - \mathbf{r}_0)$ | 4-site water models (`TIP4P`, `TIP4P/2005`, `TIP4P-Ew`, `OPC` M-site) |

### OpenMM / DMFF `<ForceField>` XML Loader (`gmd.load_dmff_xml`)

Load OpenMM / DMFF XML files (including `<NBFixPair>` pair-specific Lennard-Jones overrides that break standard Lorentz-Berthelot rules for specific ion–water or cation–anion pairs!):

```python
import numpy as np
import generativemd as gmd

xml_ff = """
<ForceField>
  <AtomTypes>
    <Type name="OW" class="OW" element="O" mass="15.999"/>
    <Type name="HW" class="HW" element="H" mass="1.008"/>
    <Type name="MW" class="MW" element="M" mass="0.0"/>
    <Type name="NA" class="NA" element="Na" mass="22.990"/>
  </AtomTypes>
  <HarmonicBondForce>
    <Bond class1="OW" class2="HW" length="0.09572" k="462750.4"/>
  </HarmonicBondForce>
  <HarmonicAngleForce>
    <Angle class1="HW" class2="OW" class3="HW" angle="1.824218" k="836.8"/>
  </HarmonicAngleForce>
  <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
    <Atom type="OW" charge="0.0"     sigma="0.31589" epsilon="0.7749"/>
    <Atom type="HW" charge="0.5564"  sigma="0.10000" epsilon="0.0000"/>
    <Atom type="MW" charge="-1.1128" sigma="0.10000" epsilon="0.0000"/>
    <Atom type="NA" charge="1.0"     sigma="0.24300" epsilon="0.3658"/>
  </NonbondedForce>
  <LennardJonesForce lj14scale="0.5">
    <NBFixPair class1="OW" class2="NA" sigma="0.2720" epsilon="0.5600"/>
  </LennardJonesForce>
</ForceField>
"""

positions = np.array(
    [
        [5.00, 5.00, 5.00],  # 0: OW
        [5.76, 5.59, 5.00],  # 1: HW
        [4.24, 5.59, 5.00],  # 2: HW
        [5.00, 5.13, 5.00],  # 3: MW (TIP4P/2005 M-site)
        [5.00, 2.65, 5.00],  # 4: Na+
    ]
)

sys = gmd.load_dmff_xml(
    xml_ff,
    symbols=["O", "H", "H", "M", "Na"],
    atom_types=["OW", "HW", "HW", "MW", "NA"],
    positions=positions,
    box=(20.0, 20.0, 20.0),
    bonds=[(0, 1), (0, 2)],
    vsites=[
        {
            "type": "linear3",
            "site": 3,
            "parents": (0, 1, 2),
            "w1": 0.13194,
            "w2": 0.13194,
        }
    ],
    coul_method="pme",
)

with gmd.Simulation(sys, "topology") as sim:
    pe, forces, vir = sim.eval()
```

---

## 3. Tang-Toennies Damped Born-Mayer-Dispersion (`born_mayer_tt`)

SAPT-derived first-principles force fields in DMFF represent short-range Pauli exchange repulsion + multipolar dispersion with Tang-Toennies incomplete-gamma damping functions $f_{2n}(B_{ij} r)$:

$$U_{ij}(r) = A_{ij} e^{-B_{ij} r} - \sum_{n \in \{6, 8, 10\}} f_n(B_{ij} r)\,\frac{C_{n,ij}}{r^n}, \qquad f_n(x) = 1 - e^{-x} \sum_{k=0}^{n} \frac{x^k}{k!}$$

In `GenerativeMD`, `born_mayer_tt` is a pure Array-API frontend that AOT-compiles directly into a high-speed GPU `.so` kernel:

```python
# Built-in presets ("ar_sapt" or "nacl") or a custom JSON parameter table
pot_tt = gmd.potential("ar_sapt", frontend="born_mayer_tt", precision="fp32")
```

Custom JSON parameter format (`my_sapt.json`):

```json
{
  "species": ["Ar", "Kr"],
  "rcut": 10.0,
  "pairs": {
    "Ar-Ar": {"A": 2768.5, "B": 3.621, "C6": 64.30,  "C8": 1540.0, "C10": 49000.0},
    "Ar-Kr": {"A": 3890.0, "B": 3.485, "C6": 91.80,  "C8": 2410.0, "C10": 82000.0},
    "Kr-Kr": {"A": 5420.0, "B": 3.352, "C6": 130.10, "C8": 3760.0, "C10": 136000.0}
  }
}
```

---

## 4. Differentiable `QEq` (Constant-$Q$ & Constant-Potential Electrodes) and `Thole` Polarization

### Charge Equilibration (`gmd.solve_qeq`)

Solves Gaussian-shielded variational charge equilibration in **two boundary conditions**, returning equilibrated atomic charges $\mathbf{q}^*$, chemical potential $\mu$, electrostatic energy, and exact analytical Hellmann-Feynman forces:

1. **Insulating / Molecular Constant-$Q$**: enforces $\sum_{i=1}^N q_i = Q_{\text{tot}}$.
2. **Electrochemical Constant-Potential Electrode (`Siepmann-Sprik CONP`)**: fixes electrode atoms (`electrode_mask=True`) at external voltage(s) $\Phi_{\text{ext}}$ (e.g. `+1.0 V` anode, `-1.0 V` cathode) while conserving total electrolyte charge $\sum_{i \notin \text{elec}} q_i = Q_{\text{tot}}$!

```python
import numpy as np
import generativemd as gmd

# 2 electrode atoms held at +1.0 V / -1.0 V + 2 conserved-charge electrolyte ions
pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 8.0], [0.0, 0.0, 3.0], [0.0, 0.0, 5.0]])
chi = np.array([4.8, 4.8, 3.2, 6.1])  # Electronegativity [eV]
eta = np.array([6.5, 6.5, 8.0, 9.2])  # Idempotential / hardness [eV]
rad = np.array([1.1, 1.1, 0.9, 1.0])  # Gaussian charge width [Angstrom]

res_qeq = gmd.solve_qeq(
    pos,
    chi,
    eta,
    rad,
    box=(15.0, 15.0, 15.0),
    total_charge=0.0,
    electrode_mask=[True, True, False, False],
    electrode_potential_v=[+1.0, -1.0, 0.0, 0.0],
)
print("Induced electrode & ion charges [e]:", res_qeq.charges)
print("Exact conservative QEq forces [eV/A]:\n", res_qeq.forces_ev_ang)
```

### ADMP / AMOEBA Thole Polarizable Induced Dipoles (`gmd.eval_thole_polarizable`)

```python
res_pol = gmd.eval_thole_polarizable(
    positions=pos,
    charges=[+0.8, -0.8, +0.5, -0.5],
    polarizabilities_ang3=[
        1.45,
        2.90,
        0.80,
        1.65,
    ],  # isotropic polarizability volume [A^3]
    thole_a=0.39,  # AMOEBA exponential Thole damping parameter
    box=(15.0, 15.0, 15.0),
    excl_pairs=[(0, 1)],
)
print("Polarization energy [eV]:", res_pol.pol_energy_ev)
print("Converged induced dipoles [e*A]:\n", res_pol.induced_dipoles_e_ang)
```

---

## 5. Softcore Alchemical $\lambda$-FEP, `BAR` / `MBAR` & `ForceFieldOptimizer`

### Beutler Softcore Alchemical Decoupling (`gmd.eval_softcore_alchemical`)

Eliminates the $r \to 0$ endpoint catastrophe when inserting or annihilating ligands/solutes via separate steric (`lambda_vdw`) and electrostatic (`lambda_elec`) coupling parameters:

```python
sc = gmd.eval_softcore_alchemical(
    positions=pos,
    alchemical_mask=[True, False, False, False],  # atom 0 is being decoupled
    charges=[0.4, -0.4, 0.2, -0.2],
    sigma=[3.4, 3.2, 3.0, 3.1],
    epsilon=[0.010, 0.008, 0.006, 0.007],
    lambda_vdw=0.5,
    lambda_elec=0.2,
    box=(15.0, 15.0, 15.0),
)
print(f"E={sc.energy_ev:.5f} eV, dU/dlam_vdw={sc.du_dlambda_vdw_ev:.5f} eV")
```

### Log-Space Two-State `BAR` & Multistate `MBAR` (`gmd.solve_bar`, `gmd.solve_mbar`)

```python
kbt_300 = 8.617333262145179e-5 * 300.0  # eV

# Two-state Bennett Acceptance Ratio
bar = gmd.solve_bar(du_forward_ev, du_reverse_ev, kbt_ev=kbt_300)
print(f"Delta F (BAR)  = {bar.delta_f:.4f} +- {bar.uncertainty:.4f} eV")

# Multistate BAR across K lambda windows: u_kn has shape (K_eval, N_total_samples)
mbar = gmd.solve_mbar(u_kn_ev, n_k=[200, 200, 200, 200, 200], kbt_ev=kbt_300)
print(
    f"Delta F (MBAR) = {mbar.delta_f_total:.4f} +- {mbar.delta_f_total_uncertainty:.4f} eV"
)
```

### Differentiable Force-Field Parameter Fitting (`gmd.ForceFieldOptimizer`)

Fit any physical or empirical force-field parameter vector $\boldsymbol{\theta}$ against DFT/QM energies and atomic forces via box-constrained damped Levenberg-Marquardt Gauss-Newton:

```python
def model_eval(theta, coords):
    # Evaluate (energy_ev, forces_N3_ev_ang) at parameter vector theta
    ...


opt = gmd.ForceFieldOptimizer(
    model_eval,
    weight_energy=1.0,
    weight_forces=10.0,
    bounds=[(0.01, 5.0), (2.5, 4.5)],
)
fit_res = opt.fit(
    initial_params=[0.5, 3.4],
    positions_list=train_xyz,
    ref_energies_ev=dft_e,
    ref_forces_list=dft_f,
)
print("Fitted params:", fit_res.params, "Force RMSE:", fit_res.force_rmse_ev_ang)
```

---

## 6. Holonomic Rigid Constraints (`SETTLE` & Coupled-Cluster `RATTLE`)

Biomolecular, electrolyte, and polymer simulations routinely freeze fast O–H and X–H stretching modes to double the Velocity-Verlet timestep from `0.5–1.0 fs` to **`2.0 fs`**. `libgmd_core.so` executes both constraint solvers natively on CUDA GPUs and OpenMP CPUs with **exact constraint virial tensors** and automatic **degree-of-freedom ($N_{\text{dof}}$) thermostat/barostat adjustment**:

1. **Analytical Closed-Form `SETTLE` (Miyamoto & Kollman 1992)**:
   - Non-iterative $O(1)$ triangular geometry projection + exact $3\times 3$ closed-form velocity tangent projection for 3-site & 4-site rigid water (`SPC/E`, `TIP3P`, `TIP4P/2005`, `OPC`, and GROMACS `[ settles ]` blocks). Asymmetric isotope molecules (`HDO`) are automatically routed to a 3-bond `RATTLE` cluster.
2. **Disjoint Connected-Component Coupled-Cluster `RATTLE` (`SHAKE` + Velocity Projection)**:
   - Partitions arbitrary covalent bond constraints (`-CH2-`, `-CH3`, `-NH3+`, or `all-bonds`) into independent connected components (1 GPU thread / OpenMP iteration per cluster, zero atomic contention, tolerance `1e-11`).

```python
import generativemd as gmd

sys = gmd.load("solvated_protein.gro", topology="topol.top")

# Mode options: "none" | "water" (SETTLE only) | "h-bonds" (SETTLE + X-H RATTLE) | "all-bonds"
with gmd.Simulation(sys, "topology", constraints="h-bonds", device="cuda") as sim:
    sim.run(50_000, integrator=gmd.NVT(temp=300.0, dt_fs=2.0, tau_fs=100.0))
```

In `gmd.toml` or CLI (`gmd run sim.toml --constraints h-bonds`):

```toml
[potential]
constraints = "h-bonds"   # "water" | "h-bonds" | "all-bonds"
coul_method = "pme"
```

---

## 7. CHARMM36m (`Urey-Bradley`, Harmonic Improper, 2D `CMAP`) & Class-II (`COMPASS` / `PCFF`)

`gmd.Topology` and `libgmd_core.so` support both **CHARMM36m** biomolecular terms and **Class-II (`COMPASS` / `PCFF`)** polymer/materials force-field terms on CPU and GPU with `< 1e-12` parity:

- **CHARMM36m**:
  - **Urey-Bradley 1-3 Harmonic Springs** (`ub_atoms`, `ub_params`; auto-parsed from GROMACS `[ angles ]` `funct = 5`).
  - **Harmonic Improper Torsions** $E = \frac{1}{2} k_\psi (\psi - \psi_0)^2$ (`improper_atoms`, `improper_params`; auto-parsed from GROMACS `[ dihedrals ]` `funct = 2`).
  - **2D Backbone `CMAP` Grid Correction** (`cmap_atoms`, `cmap_tables`; auto-parsed from OpenMM/DMFF `<CMAPTorsionForce>` XML) via periodic $C^1$ bicubic Catmull-Rom spline interpolation and analytical Blondel-Karplus chain-rule forces/virials.
- **Class-II (`COMPASS` / `PCFF`)**:
  - **Waldman-Hagler 6th-Power Mixing Rule** (`comb_rule=gmd.COMB_RULE_SIXTHPOWER`) & **`9-6` Lennard-Jones** (`lj_form="9-6"`, including analytical `9-6` dispersion tail LRC when `disp_lrc=True`):
    $$\sigma_{ij} = \left(\frac{\sigma_i^6 + \sigma_j^6}{2}\right)^{1/6}, \qquad \epsilon_{ij} = \frac{2\sqrt{\epsilon_i \epsilon_j}\,\sigma_i^3 \sigma_j^3}{\sigma_i^6 + \sigma_j^6}, \qquad U_{9\text{-}6}(r) = \epsilon_{ij}\left[2\left(\frac{\sigma_{ij}}{r}\right)^9 - 3\left(\frac{\sigma_{ij}}{r}\right)^6\right]$$
  - **Quartic Anharmonic Bonds** (`qbond_atoms`, `qbond_params`: $k_2\Delta r^2 + k_3\Delta r^3 + k_4\Delta r^4$) and **Bond-Angle Cross Terms** (`ba_atoms`, `ba_params`: $[k_1(r_{ij}-r_{10}) + k_2(r_{kj}-r_{20})](\theta - \theta_0)$).
