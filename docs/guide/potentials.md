# Interatomic Potentials & Hybrid Composition

Every potential in `GenerativeMD` — whether a multi-million-parameter foundation MLIP or a classical bond-order force field — is expressed as a pure **Python Array-API program** in `generativemd.potentials`, traced into [GenerativeQC](https://github.com/jinzhezenggroup/generativeqc)'s dynamic `(N, E)` TensorIR compiler, and ahead-of-time (AOT) compiled into a **zero-dependency native CUDA shared library (`<model>.so`)** (~1 MB).

---

## 1. Using `gmd.potential(...)`

`gmd.potential(...)` handles checkpoint detection, TensorIR compilation, and SHA-256 disk caching (`~/.cache/generativemd` or `$GMD_CACHE_DIR`):

```python
import generativemd as gmd

# 1. Auto-detect frontend from checkpoint extension (.pt -> deepmd, .txt -> nep, .model -> mace)
pot_dpa = gmd.potential("DPA4C-Air.pt", species=["O", "H"], precision="fp16")
pot_nep = gmd.potential("nep89.txt", precision="fp32")
pot_mace = gmd.potential("MACE-MP-0.model", species=["Li", "P", "S"], precision="fp32")

# 2. Load a precompiled .so bundle directly (zero compiler or Python ML packages needed!)
pot_pre = gmd.potential("bundles/dpa4c_air_fp16.so")

# 3. Built-in analytical & reactive Array-API presets
pot_sw   = gmd.potential("si", frontend="sw", precision="fp32")
pot_eam  = gmd.potential("cu", frontend="eam", precision="fp32")
pot_reax = gmd.potential("cho", frontend="reaxff", precision="fp32")
pot_sapt = gmd.potential("ar_sapt", frontend="born_mayer_tt", precision="fp32")

# 4. Classical AMBER / GROMACS / DMFF molecular topology only
pot_mm   = gmd.potential("topology")
```

### Selecting `precision`

:::{important}
Regardless of `precision`, **edge displacements $\mathbf{r}_{ij}$, atomic coordinates, force reductions, virials, and Velocity-Verlet time integration always run in IEEE-754 `FP64`** so energy conservation and translational invariance remain exact. `precision` controls only internal neural-network TensorCore / GEMM math:
:::

| Mode | Description | Recommended Use Case |
| :--- | :--- | :--- |
| `"fp32"` | Strict IEEE-754 FP32 internal activations & GEMMs | Phonons, elastic constants, NEP, classical force fields, tight NVE benchmarks |
| `"tf32"` | TensorFloat-32 TensorCore GEMMs with FP32 accumulation | High-speed equivariant / descriptor MLIPs requiring wide dynamic range |
| `"fp16"` | TensorCore FP16 GEMMs with FP32 accumulation *(default)* | Production DPA4C / DPA4 / MACE MD (`3.3–3.5×` faster than native `deepmd/kk .pt2`, `< 0.4 meV/atom` error) |
| `"fp16_fast"` | Full fused TensorCore FP16 datapath | Large-scale (`> 50,000` atom) screening & exploratory sampling |

---

## 2. All 18 Built-In Array-API Potential Frontends

| `frontend` Key | Module | Family / Architecture | Typical `spec` Input |
| :--- | :--- | :--- | :--- |
| `deepmd` / `dpa4c` / `dpa4` | `generativemd.potentials.deepmd` | DeePMD-kit DPA-2 / DPA-3 / DPA4 / DPA4C attention & repflow descriptors | `.pt`, `.pth`, `.dp`, `.json` |
| `dpa45` | `generativemd.potentials.dpa45` | Multi-task foundation DPA-4.5 | `.pt` / checkpoint path |
| `sea` / `se_e2_a` | `generativemd.potentials.deepmd_sea` | DeePMD two-body embedding (`se_e2_a`) | `.pt` / `.pth` |
| `nep` / `nep4` | `generativemd.potentials.nep` | Neuroevolution Potential (NEP3 / NEP4 / NEP89 Chebyshev radial + Legendre $L \le 4$ + 5-body) | `nep.txt` |
| `mace` | `generativemd.potentials.mace` | Higher-order equivariant message-passing MACE / MACE-MP-0 | `.model` / `.npz` |
| `sevennet` | `generativemd.potentials.sevennet` | Scalable $E(3)$-equivariant SevenNet (`SevenNet-0` / `mf-ompa`) | `.pth` / preset |
| `orb_v3` | `generativemd.potentials.orb_v3` | Orbital Materials Orb-v3 conservative GNN | checkpoint / preset |
| `ani` / `ani2x` | `generativemd.potentials.ani` | Roitberg Behler-Parrinello AEV molecular neural network (`ANI-1x`, `ANI-2x`) | `"ani2x"` or `.npz` |
| `nequip` | `generativemd.potentials.nequip` | $E(3)$-equivariant tensor-product NequIP | `.pth` / `.npz` |
| `painn` | `generativemd.potentials.painn` | Polarizable Atom Interaction Neural Network (Schütt et al.) | `.pth` / `.npz` |
| `grace` | `generativemd.potentials.grace` | Graph Atomic Cluster Expansion (`GRACE-1L`, `GRACE-2L`) | `"grace-1l"` or checkpoint |
| `esen` | `generativemd.potentials.esen` | Smooth Equivariant Network (eSEN / OMat24) | checkpoint / `.npz` |
| `lj` | `generativemd.potentials.lj` | Shifted-force 12-6 Lennard-Jones | `"ar"` or JSON param file |
| `born_mayer_tt` / `dmff_tt` | `generativemd.potentials.born_mayer_tt` | DMFF / SAPT Born-Mayer repulsion $A e^{-Br}$ + Tang-Toennies damped $C_6/C_8/C_{10}$ dispersion | `"ar_sapt"`, `"nacl"`, or JSON |
| `sw` | `generativemd.potentials.sw` | Exact $O(E)$ rank-0/1/2 moment-contracted 2+3-body Stillinger-Weber | `"si"`, `"mw"`, or `.sw` |
| `eam` | `generativemd.potentials.eam` | Embedded-Atom Method (`eam/alloy` cubic splines) | `"cu"` or `.eam.alloy` |
| `tersoff` | `generativemd.potentials.tersoff` | $O(E)$ Tersoff covalent bond-order potential | `"si"`, `"c"`, or `.tersoff` |
| `reaxff` | `generativemd.potentials.reaxff` | Differentiable $O(E)$ Reactive Force Field (bond order, over/under-coordination, valence, EEM) | `"cho"` or `ffield.reax` |

:::{tip}
When compiling a multi-element universal foundation model (e.g., an 89-element NEP89 or 94-element DPA4C-OMol model) for a system containing only a few elements (e.g., `["Li", "P", "S", "Cl"]`), pass **`species=["Li", "P", "S", "Cl"]`** to `gmd.potential(...)`. The compiler slices type-embedding tables to your active chemical subspace at compile time, shrinking SRAM footprint and boosting kernel occupancy!
:::

---

## 3. Additive Hybrid Potentials (`pot1 + pot2`)

`PotentialBundle` supports the `+` operator so multiple compiled `.so` models and/or classical molecular topologies evaluate **additively on the GPU in the same neighbor-list step**:

```python
# Example A: Delta-learning MLIP + short-range repulsive / dispersion baseline
pot_hybrid = gmd.potential("delta_mlip.so") + gmd.potential("ar_sapt", frontend="born_mayer_tt")

# Example B: Hybrid intramolecular GROMACS/AMBER bonded topology + compiled MLIP correction
sys_mm = gmd.load("ligand.gro", topology="ligand.top")
pot_qmmm_like = gmd.potential("ani2x", frontend="ani", precision="fp32") + gmd.potential("topology")

with gmd.Simulation(sys_mm, pot_qmmm_like) as sim:
    pe, forces, vir = sim.eval()
```

In `gmd.toml`, list multiple `.so` bundles under `[potential] models = [...]`:

```toml
[potential]
models = ["mlip_main.so", "short_range_zbl.so"]
skin = 1.0
```

---

## 4. Pre-Compiling Bundles for Air-Gapped Supercomputers

Compute nodes on large HPC clusters often restrict internet access and heavy Python environments. Compile your `.so` bundle once on a login node or workstation:

```bash
# Cross-compile for H100 (sm_90) even from a machine with a different GPU!
gmd-py compile DPA4C-Air.pt \
  --frontend deepmd \
  --species O,H \
  --precision fp16 \
  --arch 90 \
  --out-dir ./hpc_bundles
```

Copy `./hpc_bundles/*.so` (and `.weights.bin` if emitted) alongside your `gmd` binary and structure file — `srun ./gmd run sim.toml` runs immediately with **zero Python**!

---

## 5. Writing a Custom Array-API Potential

Any differentiable energy function over directed edges `g: EdgeGraphInputs` automatically compiles to a fused forward+reverse CUDA `.so` bundle via `generativeqc.mlip.spec.trace_edge_mlip` — **you only write the forward energy expression**, and the TensorIR compiler generates exact analytical forces $-\nabla_{\mathbf{r}} E$ and 6-component stress virials automatically:

```python
# my_morse.py
from generativeqc.mlip.spec import EdgeGraphInputs, trace_edge_mlip

def build_morse(source: str = "pt", **_kw):
    d0, alpha, r0, rcut = 0.7102, 1.6047, 2.8970, 7.5

    def energy_fn(g: EdgeGraphInputs):
        tr = g.xp
        r = g.dist  # (E,) edge lengths in Angstrom
        # Smooth cosine cutoff envelope for r < rcut
        mask = tr.where(r < rcut, 1.0, 0.0)
        env = 0.5 * (1.0 + tr.cos(3.141592653589793 * tr.minimum(r, rcut) / rcut)) * mask
        exp_term = tr.exp(-alpha * (r - r0))
        e_pair = 0.5 * d0 * ((1.0 - exp_term) ** 2 - 1.0) * env
        e_atom = tr.scatter_add(tr.zeros((g.n_atoms,), dtype=r.dtype), g.dst_idx, e_pair, axis=0)
        return tr.sum(e_atom), e_atom

    return trace_edge_mlip(energy_fn, rcut=rcut, species=("Pt",), architecture="custom-morse")
```

Compile and run it directly via the `python:module:function` URI:

```python
from generativeqc.mlip.cuda_export import export_mlip_cuda
import generativemd as gmd

art = export_mlip_cuda("python:my_morse:build_morse", "./out_morse", precision_mode="fp32")
pot = gmd.potential(art.so_path)
```
