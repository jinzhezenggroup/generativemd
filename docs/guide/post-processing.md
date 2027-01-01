# Post-Processing Pipeline & {{ n_analyzers }} Physical Analyzers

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
        "hbonds": {
            "donor_species": ("O",),
            "hydrogen_species": "H",
            "acceptor_species": ("O",),
        },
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

## 2. All {{ n_analyzers }} Built-In Physical Analyzers

The analyzer catalog below is **auto-generated directly from `@gmd.register_analyzer` registrations** in `generativemd.analysis` at Sphinx build time:

```{gmd-catalog} analyzers
```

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


out = gmd.analyze(
    "liquid_crystal.extxyz", ["rdf", ("box_nematic_s2", {"director": (0, 0, 1)})]
)
```
