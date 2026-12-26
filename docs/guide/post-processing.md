# Post-Processing Pipeline & 13 Physical Analyzers

`GenerativeMD` includes a unified, vectorized trajectory post-processing engine (`generativemd.analysis`) built around three abstractions:

1. **`TrajectoryView` & `AtomSelector`**: Lazily unwraps periodic trajectories once (`tv.unwrapped_coords`) and shares coordinates, velocities, masses, charges, and cell vectors across any number of analyzers.
2. **`TrajectoryPipeline` & `gmd.analyze(...)`**: Runs an entire suite of structural, interfacial, spectroscopic, and transport observables in a single declarative call.
3. **`@gmd.register_analyzer(name)`**: Open plugin registry allowing user-defined observables to plug directly into `gmd.analyze(...)`.

---

## 1. Quick Multi-Observable Pipeline (`gmd.analyze`)

`gmd.analyze` accepts a trajectory path (`.extxyz` / `.xyz`), a `list[System]` (e.g. from `gmd.read_dcd("traj.dcd", top_sys)`), a `TrajectoryView`, or raw NumPy coordinates, together with either a **dictionary** or a **list** of analyzer tasks:

```python
import generativemd as gmd

# Load .extxyz directly (or gmd.read_dcd("prod.dcd", reference_system))
res = gmd.analyze(
    "water_prod.extxyz",
    dt_ps=0.01,  # time interval between saved frames [ps]
    analyzers={
        "rdf": {"pair": ("O", "O"), "r_max": 8.0, "n_bins": 160},
        "sq": {"q_min": 0.8, "q_max": 12.0, "n_q": 120},
        "hbonds": {"donor_species": ("O",), "hydrogen_species": "H", "acceptor_species": ("O",)},
        "msd": {"species": "O"},
        "vdos": {},
        "ir_spectrum": {},
    },
)

print("O-O self-diffusion D [cm^2/s]:", res["msd"].diffusion_cm2_s)
print("Average H-bonds per frame:", res["hbonds"].mean_hbonds)
```

To run the **same analyzer multiple times** with different arguments (e.g. `O-O`, `O-H`, and `H-H` partial RDFs), pass a list of `(analyzer_name, {"label": ..., ...})` tuples:

```python
rdfs = gmd.analyze(
    "water_prod.extxyz",
    [
        ("rdf", {"label": "rdf_OO", "pair": ("O", "O"), "r_max": 8.0}),
        ("rdf", {"label": "rdf_OH", "pair": ("O", "H"), "r_max": 8.0}),
        ("rdf", {"label": "rdf_HH", "pair": ("H", "H"), "r_max": 8.0}),
    ],
)
```

---

## 2. All 13 Built-In Physical Analyzers

### A. Structural Order (`rdf`, `sq`, `adf`, `steinhardt`)

| Registry Key | Direct Function | Output Observable & Physical Meaning |
| :--- | :--- | :--- |
| `"rdf"` | `gmd.compute_rdf` | Radial distribution function $g_{\alpha\beta}(r)$ and running coordination number $N_{\alpha\beta}(r)$ |
| `"sq"` | `gmd.compute_static_structure_factor` | Isotropic Debye / reciprocal-lattice static structure factor $S(q)$ ($q$ in $\text{\AA}^{-1}$) for X-ray / neutron diffraction comparison |
| `"adf"` | `gmd.compute_adf` | Bond-angle distribution $P(\theta)$ ($\theta \in [0^\circ, 180^\circ]$) within first coordination shell `rcut_ang` |
| `"steinhardt"` | `gmd.compute_steinhardt_ql` | Rotation-invariant bond-orientational order parameters $Q_l$ and Lechner–Dellago neighbor-averaged $\bar{Q}_l$ ($l=4, 6$, distinguishing FCC/HCP/BCC/liquid phases) |

### B. Biomolecular, Polymer & Interfacial Structure (`hbonds`, `rmsd`, `shape`, `density_profile`)

| Registry Key | Direct Function | Output Observable & Physical Meaning |
| :--- | :--- | :--- |
| `"hbonds"` | `gmd.compute_hydrogen_bonds` | Geometric $\text{D–H}\cdots\text{A}$ hydrogen-bond counts ($r_{\text{DA}} < r_{\text{cut}}$, $\angle\text{DHA} > \theta_{\min}$) + intermittent lifetime autocorrelation $C_{\text{HB}}(t)$ |
| `"rmsd"` | `gmd.compute_rmsd_rmsf` | Optimal Kabsch rotational/translational aligned $\text{RMSD}(t)$ and per-atom root-mean-square fluctuation $\text{RMSF}_i$ ($\text{\AA}$) |
| `"shape"` | `gmd.compute_shape_gyration` | Gyration tensor eigenvalues $(\lambda_1 \le \lambda_2 \le \lambda_3)$, $R_g(t)$, asphericity $b$, acylindricity $c$, and relative shape anisotropy $\kappa^2 \in [0, 1]$ |
| `"density_profile"` | `gmd.compute_density_profile` | Planar slab mass density $\rho_m(z)$ ($\text{g/cm}^3$), number density $\rho_n(z)$, charge density $\rho_q(z)$, and double-integrated **1D Poisson electrostatic potential $\Phi(z)$ ($\text{V}$)** |

### C. Dynamics, Vibrational Spectroscopy & Green-Kubo Transport (`msd`, `vdos`, `ir_spectrum`, `viscosity`, `ionic_conductivity`)

| Registry Key | Direct Function | Output Observable & Physical Meaning |
| :--- | :--- | :--- |
| `"msd"` | `gmd.compute_msd_diffusion` | PBC-unwrapped Einstein $\text{MSD}(t)$, self-diffusion coefficient $D$ ($\text{cm}^2/\text{s}$ & $\text{\AA}^2/\text{ps}$), and **non-Gaussian glassy cage parameter** $\alpha_2(t) = \frac{3\langle \Delta r^4\rangle}{5\langle \Delta r^2\rangle^2} - 1$ |
| `"vdos"` | `gmd.compute_vacf_vdos` | Mass-weighted velocity autocorrelation $\text{VACF}(t)$, Green-Kubo diffusion integral, and phonon vibrational density of states $\text{VDOS}(\nu)$ ($\text{THz}$ & $\text{cm}^{-1}$) |
| `"ir_spectrum"` | `gmd.compute_ir_spectrum` | Total charge-current dipole-derivative autocorrelation $\langle \dot{\mathbf{M}}(0)\cdot\dot{\mathbf{M}}(t)\rangle$ infrared absorption spectrum $I(\nu)$ ($\text{THz}$ & $\text{cm}^{-1}$) |
| `"viscosity"` | `gmd.compute_shear_viscosity_green_kubo` | Off-diagonal pressure-tensor ($P_{xy}, P_{xz}, P_{yz}$) Green-Kubo running shear viscosity $\eta(t)$ in $\text{mPa}\cdot\text{s}$ ($\text{cP}$) |
| `"ionic_conductivity"` | `gmd.compute_ionic_conductivity` | Collective charge-current Green-Kubo ionic conductivity $\sigma_{\text{GK}}$ ($\text{S/m}$), uncorrelated Nernst-Einstein $\sigma_{\text{NE}}$ ($\text{S/m}$), and **Haven ratio** $H_R = \sigma_{\text{NE}} / \sigma_{\text{GK}}$ |

---

## 3. Selecting Subsets with `AtomSelector`

Filter atoms cleanly by chemical species, index list, or boolean mask:

```python
sel_li = gmd.AtomSelector(species="Li")
sel_active_site = gmd.AtomSelector(indices=[12, 13, 14, 48, 49])

tv = gmd.TrajectoryView("electrolyte.extxyz", dt_ps=0.02)
li_idx = sel_li.resolve(tv.n_atoms, tv.symbols)
```

---

## 4. Registering Custom Post-Processing Plugins (`@gmd.register_analyzer`)

Extend `GenerativeMD`'s pipeline in a few lines of Python — your analyzer immediately becomes available in `gmd.available_analyzers()`, `TrajectoryPipeline`, and `gmd.analyze(...)`:

```python
import numpy as np
import generativemd as gmd

@gmd.register_analyzer("box_nematic_s2")
def compute_nematic_order(tv: gmd.TrajectoryView, director=(0.0, 0.0, 1.0)) -> float:
    """Custom analyzer example: P_2 orientation order of bond vectors (0->1, 2->3, ...)."""
    n_hat = np.asarray(director, dtype=np.float64)
    n_hat /= np.linalg.norm(n_hat)
    vecs = tv.unwrapped_coords[:, 1::2, :] - tv.unwrapped_coords[:, 0::2, :]
    vecs /= np.maximum(np.linalg.norm(vecs, axis=-1, keepdims=True), 1e-12)
    cos_th = np.sum(vecs * n_hat[None, None, :], axis=-1)
    return float(np.mean(0.5 * (3.0 * cos_th**2 - 1.0)))

out = gmd.analyze("liquid_crystal.extxyz", ["rdf", ("box_nematic_s2", {"director": (0, 0, 1)})])
```
