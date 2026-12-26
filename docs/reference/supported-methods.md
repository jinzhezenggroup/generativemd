# Auto-Generated Supported Methods Catalog

Every table and method count on this page (and across the user guides) is **generated automatically at Sphinx build time by live Python & AST introspection** (`generativemd.catalog`) — adding a new module to `generativemd.potentials`, registering a new `@gmd.register_analyzer`, or defining a new `CV` / `BiasPotential` / `Integrator` updates the documentation automatically with zero manual table maintenance.

- **Canonical Array-API Potential Frontends**: **{{ n_potentials }}** (**{{ n_mlips }}** MLIPs in `potentials.mlip` + **{{ n_forcefields }}** pairwise, many-body, SAPT & reactive force fields in `potentials.ff` + **{{ n_dispersion }}** DFT-D3/D4 dispersion overlays in `potentials.dispersion`)
- **Registered Trajectory Post-Processing Analyzers**: **{{ n_analyzers }}**
- **Collective-Variable Builders & Enhanced-Sampling Biases**: **{{ n_cvs }}** `CV` builders + **{{ n_biases }}** composable `BiasPotential` classes
- **Dynamical Integrators**: **{{ n_integrators }}** (+ `FIRE 2.0` minimization, `PIMD / RPMD / TRPMD / PA-CMD` ring-polymer quantum dynamics, and `SETTLE` / `RATTLE` rigid constraints)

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
