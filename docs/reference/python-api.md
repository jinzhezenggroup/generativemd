# Python API Reference

All core symbols below are re-exported at the top level (`import generativemd as gmd`), while domain-specific dataclasses and helpers are also organized into clean submodules.

---

## 1. Structures, Topologies & Ecosystem File I/O (`generativemd.core.system`, `generativemd.core.toml_io`)

```{eval-rst}
.. automodule:: generativemd.core.system
   :members: System, Topology, element_mass, load, read, read_extxyz, read_trajectory_extxyz, read_poscar, read_lammps_data, read_gromacs, read_amber, read_pdb, read_dcd
   :undoc-members:
```

```{eval-rst}
.. automodule:: generativemd.core.toml_io
   :members: convert_gpumd_run_in
```

---

## 2. Potential Compilation & Hybrid Composition (`generativemd.core.compiler`)

```{eval-rst}
.. automodule:: generativemd.core.compiler
   :members: potential, torch_potential, jax_potential, custom_potential, hybrid, PotentialBundle, detect_cuda_arch, setup_gqc_compiler
   :undoc-members:
```

```{eval-rst}
.. automodule:: generativemd.core.torch_adapters
   :members: TORCH_ADAPTERS, adapt_torch_mlip
   :undoc-members:
```

```{eval-rst}
.. automodule:: generativemd.core.jax_adapters
   :members: JAX_ADAPTERS, adapt_jax_mlip
   :undoc-members:
```

---

## 3. Simulation Engine, Integrators & Declarative Runner (`generativemd.core.simulation`)

```{eval-rst}
.. automodule:: generativemd.core.simulation
   :members: Simulation, StageResult, Integrator, NVE, NVT, CSVR, Langevin, NPT, CRescale, run_toml
   :undoc-members:
```

---

## 4. Multi-Core, Multi-GPU & Multi-Node Distributed Runtime (`generativemd.core.parallel`, `generativemd.core.distributed`)

```{eval-rst}
.. automodule:: generativemd.core.parallel
   :members: DomainDecomposedSimulation, ReplicaPool, RemdResult, PtwteWtmResult, remd_metropolis_delta, run_replica_exchange_remd, run_ptwte_wtm
   :undoc-members:
```

```{eval-rst}
.. automodule:: generativemd.core.distributed
   :members: DistributedContext, DistributedSimulation, run_distributed_remd
   :undoc-members:
```

---

## 5. Nuclear Quantum Dynamics (`generativemd.sampling.pimd`)

```{eval-rst}
.. automodule:: generativemd.sampling.pimd
   :members: PimdSimulation, PimdResult, run_pimd
   :undoc-members:
```

---

## 6. Collective Variables & Enhanced Sampling (`generativemd.sampling.cv`, `generativemd.sampling.bias`)

```{eval-rst}
.. automodule:: generativemd.sampling.cv
   :members: CV
   :undoc-members:
```

```{eval-rst}
.. automodule:: generativemd.sampling.bias
   :members: BiasEvaluation, BiasPotential, CompositeBias, CustomBias, HarmonicRestraint, MovingRestraint, FlatBottomWall, Metadynamics, WellTemperedMetadynamics, OPES, OPESExpanded, OPESMultithermal, OPESMultiumbrella, ABF, GaMD, EnhancedSamplingResult, run_enhanced_md, run_umbrella_pmf, run_steered_md, solve_wham_1d, reweight_boltzmann_1d, reweight_cumulant_2nd_order
   :undoc-members:
```

```{eval-rst}
.. automodule:: generativemd.sampling.plumed
   :members: PlumedBias
   :undoc-members:
```

---

## 7. Differentiable Force Fields, `QEq`, `Thole` & Alchemical `FEP` (`generativemd.forcefields.dmff`, `generativemd.forcefields.fep`)

```{eval-rst}
.. automodule:: generativemd.forcefields.dmff
   :members: load_dmff_xml, QEqResult, solve_qeq, TholePolarizableResult, eval_thole_polarizable, ForceFieldFitResult, ForceFieldOptimizer
   :undoc-members:
```

```{eval-rst}
.. automodule:: generativemd.forcefields.fep
   :members: SoftcoreAlchemicalResult, eval_softcore_alchemical, BarResult, solve_bar, MbarResult, solve_mbar
   :undoc-members:
```

---

## 8. Thermal Transport, Mechanics, Phonons, `CI-NEB` & Active Learning

### Thermal Conductivity (`generativemd.workflows.thermal`)

```{eval-rst}
.. automodule:: generativemd.workflows.thermal
   :members: compute_thermal_conductivity_nemd, compute_thermal_conductivity_green_kubo
   :undoc-members:
```

### Elastic Constants, EOS & Harmonic Phonons (`generativemd.workflows.mechanics`)

```{eval-rst}
.. automodule:: generativemd.workflows.mechanics
   :members: compute_elastic_constants, compute_eos_birch_murnaghan, compute_vibrational_thermodynamics
   :undoc-members:
```

### Climbing-Image Nudged Elastic Band (`generativemd.sampling.neb`)

```{eval-rst}
.. automodule:: generativemd.sampling.neb
   :members: run_cineb
   :undoc-members:
```

### Committee `model_devi` Active Learning (`generativemd.workflows.active_learning`)

```{eval-rst}
.. automodule:: generativemd.workflows.active_learning
   :members: CommitteeEvaluator
   :undoc-members:
```

---

## 9. Post-Processing Pipeline & {{ n_analyzers }} Physical Analyzers (`generativemd.workflows.analysis`)

```{eval-rst}
.. automodule:: generativemd.workflows.analysis
   :members: AtomSelector, TrajectoryView, TrajectoryPipeline, analyze, available_analyzers, register_analyzer, compute_rdf, compute_static_structure_factor, compute_adf, compute_steinhardt_ql, compute_hydrogen_bonds, compute_rmsd_rmsf, compute_shape_gyration, compute_density_profile, compute_msd_diffusion, compute_vacf_vdos, compute_ir_spectrum, compute_shear_viscosity_green_kubo, compute_ionic_conductivity
   :undoc-members:
```
