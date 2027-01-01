# Multi-Core, Multi-GPU & Multi-Node HPC Scaling

`GenerativeMD` provides a **unified parallel hierarchy** spanning multi-core laptops, multi-GPU workstations, and multi-node supercomputers — without sacrificing single-node zero-dependency simplicity.

---

## 1. Choosing the Right Parallel Strategy

| System Size & Task | Best Parallel Mode | Expected Scaling Regime |
| :--- | :--- | :--- |
| **Classical / DMFF topology without GPU** (`100 – 100,000` atoms) | **Multi-Core OpenMP CPU** (`device="cpu", threads=N` / `--device cpu --threads 16`) | `13.2×` on 16 cores (lock-free thread-local force buffers) |
| **High-throughput sampling on small/medium systems** (`50 – 10,000` atoms: `PIMD`, `REMD`, `CI-NEB`, Umbrella/FEP windows, Multi-Walker `MetaD/OPES/ABF`) | **Replica / Bead / Walker Parallelism** (`ReplicaPool` on 1 node, or `comm=ctx` across multiple nodes!) | Near-linear ($95\text{–}99\%$ parallel efficiency — zero spatial halo traffic!) |
| **Large single trajectory on 1 multi-GPU node** (`10,000 – 500,000` atoms) | **Single-Node Multi-GPU Slab DD** (`gmd.DomainDecomposedSimulation` / `--gpus 0,1,2,3`) | Shared-memory multi-stream OpenMP + CUDA |
| **Massive single trajectory across nodes** (`50,000 – 100,000,000+` atoms) | **Multi-Node 3D Brick Spatial DD** (`gmd.DistributedSimulation` / `srun gmd --dist mpi --dd-grid Px,Py,Pz`) | $O(N/P)$ memory per GPU, $O((N/P)^{2/3})$ Plimpton 6-way surface communication |
| **Massive system + Quantum PIMD or Multi-Walker Free Energy** (e.g. 64+ GPUs) | **2D `ReplicaGroup × SpatialGroup` Split** (`rep_comm, sp_comm = ctx.split_2d(n_replicas=...)`) | Combines spatial DD within each replica and bead/walker scaling across replicas |

Both spatial decomposition engines require an **orthorhombic** cell, even with one domain or one rank.
For a triclinic cell, use `gmd.Simulation` without spatial decomposition. Removing the tilt changes
the periodic images and can change energies and forces.

Because the actual single-GPU vs. multi-GPU crossover depends strongly on model arithmetic intensity,
GPU interconnect (NVLink vs. PCIe), and neighbor-list rebuild frequency, use the reproducible
benchmark runner to measure your target hardware and regenerate scaling tables from raw JSON:

```bash
python scripts/benchmark_dd_crossover.py \
  --workloads sw,mlip --mlip-model path/to/model.so \
  --sizes 64,512,4096,16384,65536 --repeats 3 --steps 500 \
  --output dd_crossover.json --markdown dd_crossover.md
```

---

## 2. Multi-Core OpenMP CPU Execution

Every classical topology, virtual site, NBFix table, dispersion LRC, exact reciprocal Ewald sum, enhanced-sampling CV/bias, and PIMD propagator runs natively on multi-core CPUs with **zero GPU required**:

```python
import generativemd as gmd

sys = gmd.load("protein_water.gro", topology="topol.top")
with gmd.Simulation(sys, "topology", device="cpu", threads=16) as sim:
    sim.run(10_000, integrator=gmd.Langevin(temp=300.0, dt_fs=1.0, tau_fs=100.0))
```

CLI / `gmd.toml`:

```bash
./build/gmd --data protein_water.gro --topology topol.top --device cpu --threads 16 --steps 10000
```

---

## 3. Single-Node Multi-GPU Parallelism (`DomainDecomposedSimulation` & `ReplicaPool`)

### Spatial Domain Decomposition on One Multi-GPU Node

Both slab and brick spatial decomposition require full-system compiled models with unit scale.
For QM/MM embedding, DPRc, weighted models, atom or species subsets, holonomic bond constraints
(SHAKE/RATTLE or SETTLE rigid water), virtual sites, or dihedral/CHARMM/Class-II topology terms,
use `gmd.Simulation` with a compatible backend. The spatial engines reject these options to avoid
dropping terms from the requested energy, forces, or constrained dynamics.

```python
import generativemd as gmd

sys = gmd.load("large_silicon.extxyz")
pot = gmd.potential("nep89.so")

with gmd.DomainDecomposedSimulation(sys, pot, devices=[0, 1, 2, 3], skin=1.0) as dd_sim:
    pe, forces, vir = dd_sim.eval()
    res = dd_sim.run(20_000, integrator=gmd.CSVR(temp=300.0, dt_fs=1.0))
```

### Concurrent Zero-GIL Ensemble Pool (`ReplicaPool`)

Run dozens of independent simulations (e.g., high-throughput materials screening, umbrella windows, or active-learning candidates) concurrently across all GPUs on a node:

```python
pool = gmd.ReplicaPool(max_workers=8, devices=[0, 1, 2, 3], backend="cuda")


def relax_and_score(idx: int, sim: gmd.Simulation) -> float:
    sim.minimize(fmax=0.02, steps=500)
    return sim.potential_energy


energies = pool.map_replicas(candidate_systems, pot, relax_and_score)
```

---

## 4. Multi-Node Distributed Execution (`MPI` & Zero-Dependency `TCP`)

`GenerativeMD` features a dual-backend communicator (`gmd.DistributedContext` / `gmd_comm_*`) supporting **both** native supercomputer **`MPI`** and a **built-in zero-dependency POSIX `TCP` full-mesh transport** (full-duplex non-blocking `poll()` framing with `TCP_NODELAY`).

### Option A: Launch via Native MPI / Slurm (`mpirun` or `srun`)

```bash
# Slurm multi-node launch (4 nodes x 4 GPUs = 16 MPI ranks, auto-bound via local_rank!)
srun --nodes=4 --ntasks-per-node=4 --gres=gpu:4 \
  ./build/gmd run sim.toml --dist mpi

# Or run a Python distributed script across 16 MPI ranks
mpirun -np 16 python run_multinode.py
```

### Option B: Launch via Zero-Dependency TCP (No MPI Library Required!)

On cloud GPU clusters, Kubernetes pods, or bare workstations without MPI installed, set standard `torchrun`-compatible environment variables (`MASTER_ADDR`, `MASTER_PORT`, `WORLD_SIZE`, `RANK`, `LOCAL_RANK`):

```bash
# On Node 0 (IP 10.0.0.1, 2 GPUs -> ranks 0 and 1):
MASTER_ADDR=10.0.0.1 MASTER_PORT=29500 WORLD_SIZE=4 RANK=0 LOCAL_RANK=0 ./build/gmd run sim.toml --dist tcp &
MASTER_ADDR=10.0.0.1 MASTER_PORT=29500 WORLD_SIZE=4 RANK=1 LOCAL_RANK=1 ./build/gmd run sim.toml --dist tcp &

# On Node 1 (2 GPUs -> ranks 2 and 3):
MASTER_ADDR=10.0.0.1 MASTER_PORT=29500 WORLD_SIZE=4 RANK=2 LOCAL_RANK=0 ./build/gmd run sim.toml --dist tcp &
MASTER_ADDR=10.0.0.1 MASTER_PORT=29500 WORLD_SIZE=4 RANK=3 LOCAL_RANK=1 ./build/gmd run sim.toml --dist tcp &
wait
```

---

## 5. Multi-Node 3D Brick Spatial Domain Decomposition (`DistributedSimulation`)

`DistributedSimulation` partitions the orthogonal box into a minimal-surface-area `Px × Py × Pz` 3D brick grid (`Px * Py * Pz == ctx.size`), exchanging forward ghost coordinates and folding reverse remote-ghost MLIP edge forces via Plimpton's 6-way (`-x, +x, -y, +y, -z, +z`) relay:

```python
# run_multinode.py
import generativemd as gmd

with gmd.DistributedContext.init("auto") as ctx:  # auto-detects MPI or TCP!
    sys = gmd.load("water_1M.data", elements=["O", "H"])
    pot = gmd.potential("dpa4c_air_fp32.so")

    with gmd.DistributedSimulation(
        sys,
        pot,
        comm=ctx,
        grid=None,  # auto minimal-surface 3D factorization (or explicit e.g. (2, 2, 4))
        halo_layers=1,  # set to L for L-layer message-passing GNNs!
        device="cuda",  # auto-binds device_id = ctx.local_rank % n_gpus
        skin=1.0,
    ) as dsim:
        if ctx.is_root:
            print("3D Processor Brick Grid:", dsim.grid)

        dsim.minimize(fmax=0.05, steps=500)
        res = dsim.run(
            50_000,
            integrator=gmd.Langevin(temp=300.0, dt_fs=0.5, tau_fs=100.0),
            thermo=500,
            traj="water_1M.dcd",  # written cleanly by root rank 0 only!
            traj_every=200,
        )
```

:::{important}
**Setting `halo_layers` for Message-Passing GNNs**:
- Local descriptor or 1-hop models (**NEP / NEP89**, **DeePMD SeA**, **DPA4C** single-cutoff, **ANI**, **Stillinger-Weber**, **EAM**, **Tersoff**, **LJ**, **Born-Mayer-TT**, **AMBER/GROMACS**): keep `halo_layers = 1` ($r_{\text{halo}} = r_{\text{cut}} + \text{skin}$).
- Multi-layer message-passing GNNs with $L$ graph convolution hops (**MACE-2L**, **NequIP**, **SevenNet**, **PaiNN**): set `halo_layers = L` so each 3D brick receives the full receptive-field halo $L \cdot r_{\text{cut}} + \text{skin}$ and reproduces 1-GPU energies and forces to machine precision!
:::

---

## 6. Multi-Node `PIMD`, Multiple-Walkers Sampling, `REMD`, `CI-NEB` & 2D Splitting

Every ensemble/quantum/free-energy solver in `GenerativeMD` accepts `comm=ctx` directly:

```python
with gmd.DistributedContext.init("auto") as ctx:
    # A. Multi-Node 32-Bead Quantum PIMD (e.g. 8 GPUs -> 4 beads per GPU!)
    pimd_res = gmd.run_pimd(
        sys,
        pot,
        n_beads=32,
        mode="trpmd",
        temp=300.0,
        production_steps=50_000,
        comm=ctx,
    )

    # B. Multi-Node Multiple-Walkers Well-Tempered Metadynamics or ABF
    cv = gmd.CV.dihedral(4, 6, 8, 14)
    bias = gmd.WellTemperedMetadynamics(
        cv, sigma=0.25, height_ev=0.02, bias_factor=10.0
    )
    enh_res = gmd.run_enhanced_md(sys, pot, bias, steps=100_000, temp=300.0, comm=ctx)

    # C. Multi-Node Temperature-Exchange REMD (O(M) scalar network traffic!)
    remd_res = gmd.run_replica_exchange_remd(
        sys,
        pot,
        temperatures_k=[280, 310, 345, 385, 430, 480, 535, 600],
        n_exchanges=500,
        steps_per_exchange=500,
        comm=ctx,
    )

    # D. Multi-Node Climbing-Image NEB across reaction path images
    neb_res = gmd.run_cineb(reactant, product, pot, n_images=10, climb=True, comm=ctx)
```

### 2D Orthogonal `ReplicaGroup × SpatialGroup` Splitting (`ctx.split_2d`)

On large multi-node allocations (e.g. `64 GPUs = 8 walkers × 8 spatial bricks/walker`), split the world communicator orthogonally in one line:

```python
with gmd.DistributedContext.init("mpi") as world:
    replica_comm, spatial_comm = world.split_2d(n_replicas=8)
    with replica_comm, spatial_comm:
        print(
            f"World rank {world.rank} -> Walker {replica_comm.rank}, Brick {spatial_comm.rank}"
        )
```
