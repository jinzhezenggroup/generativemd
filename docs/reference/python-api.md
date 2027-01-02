# Python API Reference

All core symbols below are re-exported at the top level (`import generativemd as gmd`), while domain-specific dataclasses and helpers are organized into submodules. Every module's member list is **auto-introspected at Sphinx build time** via `{gmd-automodule}` (`generativemd.catalog.discover_module_api_members`) so newly added public APIs appear automatically without manual doc edits.

---

## 1. Structures, Topologies & Ecosystem File I/O (`generativemd.core.system`, `generativemd.core.toml_io`)

```{gmd-automodule} generativemd.core.system
:undoc-members:
```

```{gmd-automodule} generativemd.core.toml_io
```

---

## 2. Potential Compilation & Hybrid Composition (`generativemd.core.compiler`)

```{gmd-automodule} generativemd.core.compiler
:undoc-members:
```

```{gmd-automodule} generativemd.core.torch_adapters
:undoc-members:
```

```{gmd-automodule} generativemd.core.jax_adapters
:undoc-members:
```

---

## 3. Simulation Engine, Integrators & Declarative Runner (`generativemd.core.simulation`)

```{gmd-automodule} generativemd.core.simulation
:undoc-members:
```

---

## 4. Multi-Core, Multi-GPU & Multi-Node Distributed Runtime (`generativemd.core.parallel`, `generativemd.core.distributed`)

```{gmd-automodule} generativemd.core.parallel
:undoc-members:
```

```{gmd-automodule} generativemd.core.distributed
:undoc-members:
```

---

## 5. Nuclear Quantum Dynamics (`generativemd.sampling.pimd`)

```{gmd-automodule} generativemd.sampling.pimd
:undoc-members:
```

---

## 6. Collective Variables & Enhanced Sampling (`generativemd.sampling.cv`, `generativemd.sampling.bias`)

```{gmd-automodule} generativemd.sampling.cv
:undoc-members:
```

```{gmd-automodule} generativemd.sampling.bias
:undoc-members:
```

```{gmd-automodule} generativemd.sampling.plumed
:undoc-members:
```

---

## 7. Differentiable Force Fields, `QEq`, `Thole` & Alchemical `FEP` (`generativemd.forcefields.dmff`, `generativemd.forcefields.fep`)

```{gmd-automodule} generativemd.forcefields.dmff
:undoc-members:
```

```{gmd-automodule} generativemd.forcefields.fep
:undoc-members:
```

---

## 8. Thermal Transport, Mechanics, Phonons, `CI-NEB` & Active Learning

### Thermal Conductivity (`generativemd.workflows.thermal`)

```{gmd-automodule} generativemd.workflows.thermal
:undoc-members:
```

### Elastic Constants, EOS & Harmonic Phonons (`generativemd.workflows.mechanics`)

```{gmd-automodule} generativemd.workflows.mechanics
:undoc-members:
```

### Climbing-Image Nudged Elastic Band (`generativemd.sampling.neb`)

```{gmd-automodule} generativemd.sampling.neb
:undoc-members:
```

### Committee `model_devi` Active Learning (`generativemd.workflows.active_learning`)

```{gmd-automodule} generativemd.workflows.active_learning
:undoc-members:
```

---

## 9. Post-Processing Pipeline & {{ n_analyzers }} Physical Analyzers (`generativemd.workflows.analysis`)

```{gmd-automodule} generativemd.workflows.analysis
:undoc-members:
```
