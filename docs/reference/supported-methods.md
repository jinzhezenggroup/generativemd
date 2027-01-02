# Auto-Generated Supported Methods Catalog

Every table and count on this page (and across the user guides) is **generated automatically at Sphinx build time by live Python, AST, and C-header introspection** (`generativemd.catalog`) — adding a potential module, analyzer, `CV` / `BiasPotential` / `Integrator`, compiled kernel group, or public C ABI function updates this reference automatically with zero manual table maintenance.

- **Canonical Array-API Potential Frontends**: **{{ n_potentials }}** (**{{ n_mlips }}** MLIPs in `potentials.mlip` + **{{ n_forcefields }}** pairwise, many-body, SAPT & reactive force fields in `potentials.ff` + **{{ n_dispersion }}** DFT-D3/D4 dispersion overlays in `potentials.dispersion`)
- **Registered Trajectory Post-Processing Analyzers**: **{{ n_analyzers }}**
- **Collective-Variable Builders & Enhanced-Sampling Biases**: **{{ n_cvs }}** `CV` builders + **{{ n_biases }}** composable `BiasPotential` classes
- **Dynamical Integrators**: **{{ n_integrators }}** (+ `FIRE 2.0` / `CG` / `L-BFGS` minimization, `PIMD / RPMD / TRPMD / PA-CMD` ring-polymer quantum dynamics, and `SETTLE` / `RATTLE` rigid constraints)
- **Compiled GPU & CPU Kernel Codegen Groups**: **{{ n_kernel_groups }}** groups (**{{ n_compiled_kernels }}** declarative kernel/spec definitions; zero hand-written `__global__` kernels in `src/`)
- **Public C ABI**: **{{ n_c_headers }}** headers (`include/generativemd/gmd_*.h`) exporting **{{ n_c_functions }}** C symbols (`libgmd_core.so`)

---

## 1. Interatomic Potential Frontends (`generativemd.potentials`)

```{gmd-catalog} potentials
```

---

## 2. Trajectory Post-Processing Analyzers (`generativemd.analysis`)

```{gmd-catalog} analyzers
```

---

## 3. Collective Variables (`gmd.CV`) & Enhanced-Sampling Biases (`generativemd.sampling`)

```{gmd-catalog} sampling
```

---

## 4. Dynamical Integrators (`generativemd.simulation`)

```{gmd-catalog} integrators
```

---

## 5. Compiled GPU & CPU Kernel Codegen Groups (`generativemd._codegen`)

```{gmd-catalog} kernels
```

---

## 6. Public C ABI Reference (`include/generativemd/gmd_*.h`)

```{gmd-catalog} c-api
```
