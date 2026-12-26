# GenerativeMD Runnable Examples & HPC Templates

This directory provides self-contained Python scripts, declarative `gmd.toml` configurations, and multi-node Slurm / MPI / TCP launch templates corresponding to the [GenerativeMD User Documentation](../docs/index.md) ([中文完整用户手册](../docs/zh/guide.md)).

| File | Description | How to Run |
| :--- | :--- | :--- |
| [`01_quickstart_md_and_analysis.py`](01_quickstart_md_and_analysis.py) | Self-contained multi-stage MD (`FIRE` relaxation $\to$ `NVT` equilibration $\to$ `NVE` production) on a periodic Lennard-Jones liquid, followed by one-pass `gmd.analyze` (`rdf`, `sq`, `adf`, `msd`) and a custom `@gmd.register_analyzer` plugin. Runs out-of-the-box on CPU or GPU (`--device cuda`). | `python examples/01_quickstart_md_and_analysis.py` |
| [`02_multistage_workflow.toml`](02_multistage_workflow.toml) | Declarative zero-Python `gmd.toml` workflow (`minimize` $\to$ `nvt_csvr` $\to$ `npt_crescale` $\to$ `nve`) with binary `.dcd` trajectory output. | `gmd run examples/02_multistage_workflow.toml` |
| [`03_thermal_nemd.toml`](03_thermal_nemd.toml) | GPU Dual-Bath Langevin `thermal_nemd` configuration for steady-state Fourier thermal conductivity $\kappa \pm \sigma_\kappa$ and interfacial Kapitza conductance $G_K$. | `gmd run examples/03_thermal_nemd.toml` |
| [`04_pimd_sampling_and_fep.py`](04_pimd_sampling_and_fep.py) | Self-contained showcase of (1) Ring-Polymer Quantum `PIMD` / `TRPMD` zero-point delocalization, (2) Algebraic `CV` + `WellTemperedMetadynamics` + `FlatBottomWall` free-energy sampling, and (3) Beutler softcore alchemical `FEP` + `BAR`/`MBAR` + `QEq` constant-potential electrodes. | `python examples/04_pimd_sampling_and_fep.py` |
| [`05_multinode_hpc_slurm.sh`](05_multinode_hpc_slurm.sh) | Production multi-node Slurm launch recipes covering Native `MPI` 3D Brick Spatial Domain Decomposition, zero-dependency POSIX `TCP` multi-node launch, multi-node `PIMD`, and 2D `Replica × Spatial` communicator splitting. | Adapt `#SBATCH` headers & `sbatch examples/05_multinode_hpc_slurm.sh` |
