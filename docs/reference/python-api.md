# Python API Reference

All core symbols below are re-exported at the top level (`import generativemd as gmd`), while domain-specific dataclasses and helpers are also organized into clean submodules.

---

## 1. Structures, Topologies & Ecosystem File I/O (`generativemd.system`, `generativemd.toml_io`)

```{eval-rst}
.. automodule:: generativemd.system
   :members: System, Topology, element_mass, load, read, read_extxyz, read_trajectory_extxyz, read_poscar, read_lammps_data, read_gromacs, read_amber, read_pdb, read_dcd
   :undoc-members:
```

```{eval-rst}
.. automodule:: generativemd.toml_io
   :members: convert_gpumd_run_in
```

---

## 2. Potential Compilation & Hybrid Composition (`generativemd.compiler`)

```{eval-rst}
.. automodule:: generativemd.compiler
   :members: potential, PotentialBundle, detect_cuda_arch, setup_gqc_compiler
   :undoc-members:
```

---

## 3. Simulation Engine, Integrators & Declarative Runner (`generativemd.simulation`)

```{eval-rst}
.. automodule:: generativemd.simulation
   :members: Simulation, StageResult, Integrator, NVE, NVT, CSVR, Langevin, NPT, CRescale, run_toml
   :undoc-members:
```

---

## 4. Multi-Core, Multi-GPU & Multi-Node Distributed Runtime (`generativemd.parallel`, `generativemd.distributed`)

```{eval-rst}
.. automodule:: generativemd.parallel
   :members: DomainDecomposedSimulation, ReplicaPool, RemdResult, run_replica_exchange_remd
   :undoc-members:
```

```{eval-rst}
.. automodule:: generativemd.distributed
   :members: DistributedContext, DistributedSimulation, run_distributed_remd
   :undoc-members:
```

---

## 5. Nuclear Quantum Dynamics (`generativemd.pimd`)

```{eval-rst}
.. automodule:: generativemd.pimd
   :members: PimdSimulation, PimdResult, run_pimd
   :undoc-members:
```

---

## 6. Collective Variables & Enhanced Sampling (`generativemd.cv`, `generativemd.sampling`)

```{eval-rst}
.. automodule:: generativemd.cv
   :members: CV
   :undoc-members:
```

```{eval-rst}
.. automodule:: generativemd.sampling
   :members: CollectiveVariable, BiasPotential, CompositeBias, CustomBias, HarmonicRestraint, MovingRestraint, FlatBottomWall, Metadynamics, WellTemperedMetadynamics, OPES, ABF, GaMD, EnhancedSamplingResult, run_enhanced_md, run_umbrella_pmf, run_steered_md, solve_wham_1d, reweight_boltzmann_1d, reweight_cumulant_2nd_order
   :undoc-members:
```

---

## 7. Differentiable Force Fields, `QEq`, `Thole` & Alchemical `FEP` (`generativemd.dmff`, `generativemd.fep`)

```{eval-rst}
.. automodule:: generativemd.dmff
   :members: load_dmff_xml, QEqResult, solve_qeq, TholePolarizableResult, eval_thole_polarizable, ForceFieldFitResult, ForceFieldOptimizer
   :undoc-members:
```

```{eval-rst}
.. automodule:: generativemd.fep
   :members: SoftcoreAlchemicalResult, eval_softcore_alchemical, BarResult, solve_bar, MbarResult, solve_mbar
   :undoc-members:
```

---

## 8. Thermal Transport, Mechanics, Phonons, `CI-NEB` & Active Learning

### Thermal Conductivity (`generativemd.thermal`)

```{eval-rst}
.. automodule:: generativemd.thermal
   :members: compute_thermal_conductivity_nemd, compute_thermal_conductivity_green_kubo
   :undoc-members:
```

### Elastic Constants, EOS & Harmonic Phonons (`generativemd.mechanics`)

```{eval-rst}
.. automodule:: generativemd.mechanics
   :members: compute_elastic_constants, compute_eos_birch_murnaghan, compute_vibrational_thermodynamics
   :undoc-members:
```

### Climbing-Image Nudged Elastic Band (`generativemd.neb`)

```{eval-rst}
.. automodule:: generativemd.neb
   :members: run_cineb
   :undoc-members:
```

### Committee `model_devi` Active Learning (`generativemd.active_learning`)

```{eval-rst}
.. automodule:: generativemd.active_learning
   :members: CommitteeEvaluator
   :undoc-members:
```

---

## 9. Post-Processing Pipeline & 13 Physical Analyzers (`generativemd.analysis`)

```{eval-rst}
.. automodule:: generativemd.analysis
   :members: AtomSelector, TrajectoryView, TrajectoryPipeline, analyze, available_analyzers, register_analyzer, compute_rdf, compute_static_structure_factor, compute_adf, compute_steinhardt_ql, compute_hydrogen_bonds, compute_rmsd_rmsf, compute_shape_gyration, compute_density_profile, compute_msd_diffusion, compute_vacf_vdos, compute_ir_spectrum, compute_shear_viscosity_green_kubo, compute_ionic_conductivity
   :undoc-members:
```
