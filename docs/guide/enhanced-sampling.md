# Collective Variables & Enhanced Sampling

Rare events — chemical reactions, conformational isomerizations, nucleation, ion hopping, and ligand unbinding — occur on microsecond-to-second timescales far beyond unbiased MD. `GenerativeMD` provides a **PLUMED-style algebraic Collective Variable (`CV`) DAG** and **composable `BiasPotential` graph** (`generativemd.cv` & `generativemd.sampling`) that execute **natively inside C++/CUDA/OpenMP (`libgmd_core.so`)** with zero per-step Python overhead, while also supporting arbitrary Python/JAX callbacks when prototyping novel CVs.

---

## 1. Universal Collective-Variable (`CV`) Algebra

### Seven Native C++-Compiled CV Primitives

```python
import generativemd as gmd
from generativemd import CV

# 1. Minimum-image interatomic distance r_ij [Angstrom]
cv_dist = CV.distance(0, 1)

# 2. Bond angle theta_ijk [radian] (atom j is the central vertex)
cv_ang  = CV.angle(0, 1, 2)

# 3. Periodic torsion / dihedral angle phi_ijkl in [-pi, pi] [radian]
cv_dih  = CV.dihedral(0, 1, 2, 3)

# 4. Smooth rational coordination number S_AB = sum_{i in A, j in B} [1-(r/r0)^n] / [1-(r/r0)^m]
cv_cn   = CV.coordination(group_a=[0], group_b=[4, 5, 6, 7], r0=2.5, n=6, m=12)

# 5. Mass-weighted center-of-mass distance |R_A - R_B| [Angstrom]
cv_com  = CV.com_distance(group_a=[0, 1, 2], group_b=[10, 11, 12])

# 6. Mass-weighted radius of gyration R_g [Angstrom]
cv_rg   = CV.gyration_radius(atoms=range(20))

# 7. Optimal quaternion Kabsch-aligned RMSD against a reference structure [Angstrom]
cv_rmsd = CV.rmsd(reference=folded_ref_system, atoms=backbone_indices)
```

### Algebraic Linear Combinations (`+`, `-`, `*`)

Combine any native CVs into reaction coordinates — they **remain 100% native C++ DAGs** inside `libgmd_core.so`!

```python
# Classic antisymmetric proton-transfer coordinate: delta = r(O_donor - H) - r(O_acceptor - H)
cv_pt = CV.distance(0, 2) - CV.distance(1, 2)

# Weighted multi-bond reaction coordinate with constant shift
cv_rxn = 0.5 * CV.distance(0, 1) - 0.5 * CV.distance(2, 3) + 0.15
```

### Inspecting CVs on Structures & Trajectories + Custom Python CVs

The exact same `CV` objects evaluate directly on `System` frames or trajectories for post-processing:

```python
val, grad_n3 = cv_pt.evaluate_with_grad(system)
trace = np.array([cv_pt.evaluate(frame) for frame in trajectory])

# Prototype any exotic analytical CV in Python via CV.custom(fn(positions_N3, box_3) -> (val, grad_N3))
cv_z = CV.custom(
    lambda pos, box: (float(pos[0, 2]), np.eye(len(pos))[0:1].T @ np.array([[0.0, 0.0, 1.0]])),
    name="z_coord_atom0",
)
```

---

## 2. Composable Enhanced-Sampling Biases (`bias1 + bias2`)

Any number of `BiasPotential` terms can be added together (`bias = metad + lower_wall + upper_wall`) and executed via `gmd.run_enhanced_md(...)`:

| Bias Class | Method | Key Parameters |
| :--- | :--- | :--- |
| `WellTemperedMetadynamics` | Barducci–Bussi–Parrinello WT-MetaD (1D or multi-CV) | `cvs`, `sigma`, `height_ev`, `bias_factor` ($\gamma$), `pace_steps` |
| `Metadynamics` | Standard non-tempered Metadynamics | `cvs`, `sigma`, `height_ev`, `pace_steps` |
| `OPES` | Invernizzi–Parrinello On-the-fly Probability Enhanced Sampling | `cvs`, `sigma`, `barrier_ev` ($\Delta E$), `bias_factor`, `pace_steps` |
| `ABF` | Darve–Pohorille 1D Adaptive Biasing Force (includes exact $\nabla^2 \xi$ Jacobian curvature metric!) | `cv`, `grid_min`, `grid_max`, `grid_bins`, `full_samples`, `pace_steps` |
| `GaMD` | **CV-free** Miao–McCammon Gaussian Accelerated MD potential boost | `sigma0_ev`, `search_steps`, `monitor_cvs` |
| `HarmonicRestraint` | Static umbrella harmonic window $\frac{1}{2} k (\xi - \xi_0)^2$ | `cvs`, `k_spring`, `centers` |
| `MovingRestraint` | Constant-velocity Steered MD $\xi_0(t) = \xi_{\text{start}} + (t/\tau)(\xi_{\text{end}} - \xi_{\text{start}})$ | `cvs`, `k_spring`, `target_start`, `target_end` |
| `FlatBottomWall` | Half-harmonic confining walls outside $[\xi_{\min}, \xi_{\max}]$ | `cvs`, `k_spring`, `lower`, `upper` |
| `CustomBias` | Arbitrary Python callback `fn(step, system, cv_vals) -> (v_bias, f_bias)` | `fn`, `cvs` |

---

## 3. Complete Enhanced-Sampling Recipes

### A. Well-Tempered Metadynamics + Confining Walls & 1D FES Reconstruction

```python
import generativemd as gmd
from generativemd import CV

cv_pt = CV.distance(0, 2) - CV.distance(1, 2)

wtm  = gmd.WellTemperedMetadynamics(cv_pt, sigma=0.08, height_ev=0.025, bias_factor=12.0, pace_steps=100)
wall = gmd.FlatBottomWall(cv_pt, k_spring=40.0, lower=-1.8, upper=+1.8)

res = gmd.run_enhanced_md(
    system,
    pot,
    bias=wtm + wall,          # composable bias sum!
    steps=100_000,
    warmup_steps=2_000,
    temp=300.0,
    dt_fs=0.5,
    sample_every=10,
)

grid_xi, fes_ev = res.reconstruct_fes_1d(grid_min=-1.5, grid_max=1.5, n_bins=100)
```

### B. OPES (Fast Convergence with Explicit Barrier Cap $\Delta E$)

```python
phi = CV.dihedral(4, 6, 8, 14)
psi = CV.dihedral(6, 8, 14, 16)

opes = gmd.OPES([phi, psi], sigma=[0.25, 0.25], barrier_ev=0.60, pace_steps=200)
res_opes = gmd.run_enhanced_md(alanine_sys, pot, opes, steps=200_000, temp=300.0)
```

### C. Adaptive Biasing Force (`ABF`) with Jacobian Metric Correction

For curved CVs like radial distance $r = \|\mathbf{r}_j - \mathbf{r}_i\|$, `ABF` automatically includes the analytical geometric Jacobian term $k_B T \nabla^2 r = 4 k_B T / r$ so the integrated PMF removes entropic $-2 k_B T \ln r$ artifacts consistently:

```python
cv_r = CV.distance(0, 1)
abf = gmd.ABF(cv_r, grid_min=2.2, grid_max=7.0, grid_bins=60, full_samples=200)

res_abf = gmd.run_enhanced_md(ion_pair_sys, pot, abf, steps=150_000, temp=300.0)
centers, pmf_ev = res_abf.abf_bin_centers, res_abf.abf_pmf_ev
```

### D. CV-Free `GaMD` + 2nd-Order Cumulant Expansion Reweighting

When reaction coordinates are unknown a priori, `GaMD` collects unbiased potential energy statistics $(U_{\min}, U_{\max}, \bar{U}, \sigma_U)$ during `search_steps` and applies a smooth harmonic boost $\Delta V(U)$ below $E_{\text{thresh}}$ while keeping $\sigma_{\Delta V} \le \sigma_0$ for accurate cumulant reweighting:

```python
gamd_bias = gmd.GaMD(sigma0_ev=0.15, search_steps=5_000, monitor_cvs=[CV.dihedral(4, 6, 8, 14)])
res_gamd = gmd.run_enhanced_md(peptide_sys, pot, gamd_bias, steps=100_000, temp=300.0)

xi_grid, pmf_gamd = gmd.reweight_cumulant_2nd_order(
    res_gamd.cv_values[:, 0],
    res_gamd.bias_potential_ev,
    temp_k=300.0,
    n_bins=50,
)
```

### E. Umbrella Sampling + Log-Space `WHAM` & Constant-Velocity Steered MD (`SMD`)

```python
cv_d = gmd.CollectiveVariable.distance(0, 1)

# Multi-window Umbrella Sampling + automatic self-consistent log-space WHAM PMF
wham = gmd.run_umbrella_pmf(
    system, pot, cv_d,
    centers=[1.5, 1.8, 2.1, 2.4, 2.7, 3.0],
    k_spring=20.0,
    temp=300.0,
    warmup_steps=2_000,
    production_steps=20_000,
)
print("Umbrella WHAM PMF [eV]:", wham.pmf_ev)

# Constant-velocity Steered MD with cumulative Jarzynski work W(t)
smd = gmd.run_steered_md(
    system, pot, cv_d,
    target_start=1.5, target_end=4.5, k_spring=30.0,
    temp=300.0, production_steps=40_000,
)
print("Total pulling work [eV]:", smd.cumulative_work_ev[-1])
```

---

## 4. Multi-Node Multiple-Walkers & Parallel-Tempering `REMD`

- **Multiple-Walkers (`WT-MetaD`, `MetaD`, `OPES`, `ABF`, `GaMD`)**: Pass `comm=ctx` (`gmd.DistributedContext`) to `gmd.run_enhanced_md(..., comm=ctx)` so $W$ walkers across multiple nodes/GPUs share deposited kernels and ABF histograms in real time.
- **Parallel-Tempering `REMD`**: Run `M` temperature replicas concurrently on 1 node or across multiple nodes (`comm=ctx`):
  ```python
  remd = gmd.run_replica_exchange_remd(
      system, pot,
      temperatures_k=[300.0, 340.0, 385.0, 435.0, 490.0, 550.0],
      n_exchanges=500,
      steps_per_exchange=400,
  )
  print("Neighbor swap acceptance rates:", remd.acceptance_rates)
  ```
