# Interatomic Potentials & Hybrid Composition

Every potential in `GenerativeMD` — whether an unmodified PyTorch/JAX foundation MLIP, a native DeePMD/NEP model, an empirical many-body force field, or an *ab initio* dispersion correction — compiles through [`generative-compiler`](https://github.com/jinzhezenggroup/generative-compiler)'s dynamic `(N, E)` TensorIR compiler into a **zero-dependency native CUDA shared library (`<model>.so`)** (~0.8–2 MB):

- **Zero-Array-API PyTorch MLIPs (`gmd.torch_potential`)**: compiles unmodified `torch.nn.Module` models (MACE, NequIP, Allegro, SevenNet, Orb, MatterSim, PET-MAD, FAIRChem `eSEN`/`eqV2`/`UMA`, TorchANI, or custom PyTorch edge models) directly via PyTorch Core ATen FX (`generative_compiler.torch_fx`) — **zero Array-API rewrite required**.
- **Zero-Array-API JAX / Flax MLIPs (`gmd.jax_potential`)**: compiles unmodified JAX/Flax models (GRACE, Flax Linen MPNNs, Equinox, JAX-MD, or custom JAX edge functions) directly via `ClosedJaxpr` (`generative_compiler.jax_jaxpr`) — **zero Array-API rewrite and zero JAX runtime dependency in the `.so`**.
- **Built-in Array-API frontends (`generativemd.potentials`, {{ n_potentials }} canonical modules)**:
  - `generativemd.potentials.mlip` (**{{ n_mlips }}** native frontends: unified `deepmd` delegating to upstream `deepmd.dpmodel`, and GPUMD `nep`)
  - `generativemd.potentials.ff` (**{{ n_forcefields }}** CSR-spline-fused pairwise & exact $O(E)$ many-body/reactive FFs)
  - `generativemd.potentials.dispersion` (**{{ n_dispersion }}** Grimme `dftd3` & `dftd4` semiclassical dispersion corrections)

---

## 1. Using `gmd.potential(...)`

`gmd.potential(...)` handles checkpoint detection, TensorIR compilation, and SHA-256 disk caching (`~/.cache/generativemd` or `$GMD_CACHE_DIR`):

```python
import generativemd as gmd

# 1. Auto-detect built-in Array-API frontend from checkpoint extension (.pt/.pth/.dp -> unified deepmd, .txt -> nep)
pot_dpa = gmd.potential("DPA4C-Air.pt", species=["O", "H"], precision="fp32")
pot_dpa45 = gmd.potential(
    "DPA-4.5-Mini.pt", head="Omat24", species=["Si", "O"], precision="fp32"
)
pot_sea = gmd.potential("water_se_e2_a.pth", precision="fp32")
pot_nep = gmd.potential("nep89.txt", precision="fp32")

# 2. Zero-Array-API PyTorch & JAX/Flax MLIP compilation (see ../potentials/torch_mlip.md & jax_mlip.md for full requirements and concrete MACE / NequIP / Flax / GRACE examples)
from mace.calculators import mace_off

mace_model = mace_off(
    model="small", device="cpu", default_dtype="float32", enable_cueq=False
).models[0]
pot_mace = gmd.torch_potential(
    mace_model, precision="fp32"
)  # rcut & species auto-inferred!
pot_flax = gmd.jax_potential(
    flax_mod, params=variables, rcut=5.0, species=["O", "H"], precision="fp32"
)

# 3. Load a precompiled .so bundle directly (zero compiler or Python ML packages needed!)
pot_pre = gmd.potential("bundles/dpa4c_air_fp32.so")

# 3. Built-in analytical, metal/ceramic many-body & reactive Array-API presets
pot_sw = gmd.potential("si", frontend="sw", precision="fp32")
pot_eam = gmd.potential("cu", frontend="eam", precision="fp32")
pot_fs = gmd.potential("fe", frontend="eam_fs", precision="fp32")
pot_meam = gmd.potential("si", frontend="meam", precision="fp32")
pot_vash = gmd.potential("sio2", frontend="vashishta", precision="fp32")
pot_bks = gmd.potential("buckingham:sio2_bks", species=["Si", "O"], precision="fp32")
pot_zbl = gmd.potential(
    "zbl", species=["Si", "O"], r_inner=0.9, rcut=1.5, precision="fp32"
)
pot_airebo = gmd.potential("rebo:airebo", precision="fp32")
pot_reax = gmd.potential("cho", frontend="reaxff", precision="fp32")
pot_sapt = gmd.potential("ar_sapt", frontend="born_mayer_tt", precision="fp32")

# 4. Grimme DFT-D3(BJ / zero + ATM) & DFT-D4(BJ-EEQ + ATM) dispersion overlays
pot_d3 = gmd.potential("dftd3:pbe", species=["C", "H", "N", "O"], precision="fp32")
pot_d4 = gmd.potential("dftd4:r2scan", species=["Si", "O"], precision="fp32")

# 5. Classical AMBER / GROMACS / CHARMM / Class-II / DMFF molecular topology only
pot_mm = gmd.potential("topology")
```

:::{note}
**DeePMD-kit, PyTorch `.pt2`/`.pte`, & Frozen TensorFlow `.pb` Support**:
`GenerativeMD` loads PyTorch (`.pt`, `.pth`, `.pt2`, `.pte`), JAX (`.jax`), and backend-agnostic `.dp`/`.json`/`.yaml` checkpoints via `deepmd.dpmodel` (`deepmd-kit >= 3.2`), loads **frozen TensorFlow `.pb` graphs directly** via `generative_compiler.tf_graphdef` with **zero TensorFlow runtime dependency**, and supports **native 3-tier `.pt2`/`.pte` loading**:

- **Tier 1 (`torch.export.save` `.pt2` / `.pte` with `models/model.json`)**: parsed and lowered directly via `generative_compiler.pt2_export` with **zero PyTorch runtime dependency** into a standalone zero-LibTorch CPU/CUDA `.so`.
- **Tier 2 (DeePMD `pt_expt` `.pt2` with embedded `extra/model.json`)**: compiles via `deepmd.dpmodel` into an optimized zero-LibTorch `.so` by default (`backend="auto"`), or falls back automatically to Tier 3 AOTI execution when `deepmd-kit` is not installed (or when `backend="aoti"` is passed explicitly).
- **Tier 3 (Pure AOTInductor `.pt2`, e.g. `freeze_pt2.py` without `model.json`)**: runs dense-nlist CPU and CUDA AOTI packages directly via GenerativeMD's lightweight C++17 AOTI adapter, which resolves user-installed `libtorch` lazily via `dlopen` (zero hard link dependency added to `generativemd`; pass `libtorch_dir=...` or set `LIBTORCH_DIR` when `libtorch` lives outside Python's `torch` package). Non-dense `dpa_canonical`, long-range topology, and magnetic spin `.pt2` packages should use Tier 2 (`backend="compiler"`).
- **Supported frozen `.pb` models (v0.12–v3.x)**: `se_atten` / `se_atten_v2` (including models with `smooth_type_embedding=True` that upstream `dp convert-backend` cannot convert), `se_e2_a`, `se_e2_r`, `se_e3`, both uncompressed and `dp --tf compress` tabulated (`TabulateFusion*`), as well as short-range ZBL / `PairTab` hybrids.
- **Older v0.12 `.pb` models without `model_attr/tmap`**: pass `species=[...]` explicitly to `gmd.potential("model.pb", species=["O", "H"])`.
- **New models**: for modern graph-native architectures (`DPA-2`, `DPA-3`, `DPA-4` / `DPA-4C`), training with PyTorch (`dp --pt`) or JAX (`dp --jax`) is recommended.
:::

### Selecting `precision`

:::{important}
Regardless of `precision`, **edge displacements $\mathbf{r}_{ij}$, atomic coordinates, force reductions, virials, and Velocity-Verlet time integration always run in IEEE-754 `FP64`** so energy conservation and translational invariance remain exact. `precision` controls internal potential evaluation precision (GEMMs, radial splines, activations, and weight storage):
:::

| Mode | Description | Recommended Use Case |
| :--- | :--- | :--- |
| `"fp64"` | Full IEEE-754 double-precision (`double`) radial splines, GEMMs, weights, and reductions | Tight 0 K structural relaxations ($F_{\max} \le 10^{-4}\,\text{eV/\AA}$), small energy differences on large ($10^4\text{--}10^5$ atom) systems, finite-difference Hessians, phonons, and LAMMPS `fp64` parity |
| `"fp32"` | Strict IEEE-754 FP32 internal activations & GEMMs *(default)* | General production MD (NVT/NPT/NVE), geometry optimization, phonons, elastic constants, NEP, classical force fields |
| `"tf32"` | TensorFloat-32 TensorCore GEMMs with FP32 exponent range & accumulation | High-speed large equivariant / descriptor MLIPs on Ampere+ GPUs without FP16 overflow risk |
| `"fp16"` | Mixed-precision TensorCore FP16 GEMMs with FP32 accumulation *(opt-in)* | Optional large-scale (`> 10,000` atom) equilibrated NVT/NPT throughput after verifying energy/force accuracy |
| `"fp16_fast"` | Full fused TensorCore FP16 datapath *(opt-in)* | Exploratory screening only after explicit stability & accuracy validation |

### Selecting `target` (CUDA GPU vs. Standalone CPU / OpenMP MLIP)

Pass `target="cuda"` (default), `target="cpu"`, `target="both"` (alias `"universal"`), or `target="auto"` (or set `GMD_COMPILE_TARGET=both`) on `gmd.potential(...)`, `gmd.torch_potential(...)`, `gmd.jax_potential(...)`, `gmd.custom_potential(...)`, or `gmd-py compile --target both`:

- `target="cuda"`: Compiles a CUDA GPU `.so` bundle (`nvcc`) for GPU execution.
- `target="cpu"`: Compiles a zero-CUDA C++17 / OpenMP host `.so` bundle (via `generative_compiler.mlip.cpu_export`, supporting `precision="fp32"` or `"fp64"`) that loads and executes natively inside `CpuEngine` (`gmd.Simulation(sys, pot, device="cpu")` or `device="auto"`), even on CPU-only (`-DGMD_ENABLE_CUDA=OFF`) builds without `nvcc` or an NVIDIA GPU.
- `target="both"` *(alias `"universal"`)*: Compiles **one single self-contained `.so` + one shared `.weights.bin`** (via `generative_compiler.mlip.universal_export`; compiling requires `nvcc` + a C++17 compiler) with **zero CUDA dynamic library dependencies (`DT_NEEDED`)** — copy it to a bare CPU-only machine with no NVIDIA drivers/CUDA installed and it runs natively via OpenMP CPU (`fp64` for `precision="fp64"`, `fp32` for `fp32`/`tf32`/`fp16`/`fp16_fast`), or run the exact same `.so` on an NVIDIA GPU node and it lazily loads the embedded CUDA payload in memory (`memfd_create`) at full GPU speed.
- `target="auto"`: Uses `"cuda"` when `nvcc` is available, and falls back to `"cpu"` on CPU-only hosts.

### Standalone Grimme DFT-D3 Dispersion Parameters

`generativemd.potentials.dispersion.dftd3` bundles the exact 86-element Grimme D3 reference tables (`R0AB` pairwise cutoff radii, `C6` reference grids, covalent radii, and `r2r4` ratios) directly inside the package (`d3_production.bin`). Both BJ damping (`damping="bj"`, default) and original zero-damping (`damping="zero"`) are supported, along with explicit coordination-number cutoff (`r_cn_cut`) and optional unswitched cutoff mode (`switching=False`) for exact numerical parity with LAMMPS `pair_style dispersion/d3` and `s-dftd3`:

```python
pot_d3_zero = gmd.potential(
    "dftd3:pbe",
    species=["C", "H"],
    damping="zero",
    rcut=40.0,
    r_cn_cut=10.0,
    switching=False,
    precision="fp64",
)
```

:::{note}
**PyTorch / JAX module requirements**: `gmd.torch_potential` (`make_fx` / Core ATen) and `gmd.jax_potential` (`make_jaxpr`) compile **pure-energy edge-graph** callables with dynamic axes `(N, E)`, no internal `autograd.grad` / neighbor-list search, no data-dependent Python control flow, and no opaque third-party CUDA/C++ extensions (disable e.g. `enable_cueq=False` on `mace-torch`; `e3nn` TorchScript modules are unscripted automatically). See [PyTorch MLIP Compiler](../potentials/torch_mlip.md) and [JAX / Flax MLIP Compiler](../potentials/jax_mlip.md) for the exact `(edge_vec, dst_idx, src_idx, dst_type)` contract and concrete `mace-torch`, `nequip`, `flax.linen`, and `grace` examples.
:::

---

## 2. All {{ n_potentials }} Built-In Canonical Array-API Potential Frontends

The table below is **auto-generated directly from `generativemd.potentials` at Sphinx build time** via `{gmd-catalog} potentials` (1-to-1 canonical mapping between `frontend` keys and Python modules; a single unified `deepmd` frontend handles the entire DeePMD-kit model family):

```{gmd-catalog} potentials
```

:::{tip}
When compiling a multi-element universal foundation model (e.g., an 89-element NEP89 or 94-element DPA4C-OMol model) for a system containing only a few elements (e.g., `["Li", "P", "S", "Cl"]`), pass **`species=["Li", "P", "S", "Cl"]`** to `gmd.potential(...)`. The compiler slices type-embedding tables to your active chemical subspace at compile time, shrinking SRAM footprint and boosting kernel occupancy!
:::

---

## 3. Additive Hybrid Potentials (`pot1 + pot2`)

`PotentialBundle` supports the `+` operator so multiple compiled `.so` models and/or classical molecular topologies evaluate **additively on the GPU in the same neighbor-list step**:

```python
# Example A: Dispersion-corrected foundation MLIP — PyTorch MACE or DPA4C + Grimme DFT-D3(BJ) / DFT-D4!
pot_mlip_d3 = gmd.torch_potential(
    mace_model, species=["C", "H", "N", "O"], precision="fp32"
) + gmd.potential("dftd3:pbe", species=["C", "H", "N", "O"], precision="fp32")
pot_mlip_d4 = gmd.potential(
    "DPA4C-Air.pt", species=["O", "H"], precision="fp32"
) + gmd.potential("dftd4:r2scan", species=["O", "H"], precision="fp32")

# Example B: High-energy radiation-damage cascade — MLIP or BKS oxide + 118-element ZBL core repulsion!
pot_rad = gmd.potential(
    "buckingham:sio2_bks", species=["Si", "O"], precision="fp32"
) + gmd.potential("zbl", species=["Si", "O"], r_inner=0.9, rcut=1.5, precision="fp32")

# Example C: Hybrid intramolecular GROMACS/AMBER bonded topology + compiled PyTorch/JAX MLIP correction
sys_mm = gmd.load("ligand.gro", topology="ligand.top")
pot_qmmm_like = gmd.torch_potential(
    ani_model, rcut=5.2, species=["C", "H", "N", "O"], precision="fp32"
) + gmd.potential("topology")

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
  --precision fp32 \
  --arch 90 \
  --out-dir ./hpc_bundles
```

Copy `./hpc_bundles/*.so` (and `.weights.bin` if emitted) alongside your `gmd` binary and structure file — `srun ./gmd run sim.toml` runs immediately with **zero Python**!

---

## 5. Writing a Custom JAX-MD-Style Potential (`@gmd.custom_potential`)

Write any pure Python Array-API energy function — pairwise `fn(r, xp)`, multi-species `fn(r, dst_type, src_type, xp)`, or arbitrary many-body graph `fn(g)` — and `@gmd.custom_potential` automatically differentiates it via symbolic reverse-AD and AOT-compiles it into a cached zero-dependency CUDA `.so` `PotentialBundle`:

```python
import generativemd as gmd


# 1. Pairwise JAX-MD-style custom potential (auto-AD forces & virial, compiled to native CUDA .so)
@gmd.custom_potential(rcut=6.0, species=["Ar"])
def soft_sphere(r, xp):
    u = xp.maximum(1.0 - r / 6.0, 0.0)
    return 0.08 * (u * u * u)


# 2. Many-body graph potential (`mode="graph"`) composable with built-in potentials via `+`
@gmd.custom_potential(rcut=5.0, species=["Si"], mode="graph")
def custom_embedding(g):
    xp = g.tracer
    r = xp.sqrt(xp.sum(g.edge_vec * g.edge_vec, axis=-1) + 1e-16)
    u = xp.clip(1.0 - r / 5.0, 0.0, 1.0)
    rho = xp.scatter_add(
        xp.zeros((g.n_atoms,), dtype="float32"), g.dst_idx, u * u, axis=0
    )
    e_atom = -0.4 * xp.sqrt(rho + 1e-4) + 0.05 * rho * rho
    return xp.sum(e_atom), e_atom
```

For lower-level TensorIR control (`trace_edge_mlip`), you can also trace custom `EdgeGraphInputs` graphs directly:

```python
# my_morse.py
from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip


def build_morse(source: str = "pt", **_kw):
    d0, alpha, r0, rcut = 0.7102, 1.6047, 2.8970, 7.5

    def energy_fn(g: EdgeGraphInputs):
        tr = g.xp
        r = g.dist  # (E,) edge lengths in Angstrom
        # Smooth cosine cutoff envelope for r < rcut
        mask = tr.where(r < rcut, 1.0, 0.0)
        env = (
            0.5 * (1.0 + tr.cos(3.141592653589793 * tr.minimum(r, rcut) / rcut)) * mask
        )
        exp_term = tr.exp(-alpha * (r - r0))
        e_pair = 0.5 * d0 * ((1.0 - exp_term) ** 2 - 1.0) * env
        e_atom = tr.scatter_add(
            tr.zeros((g.n_atoms,), dtype=r.dtype), g.dst_idx, e_pair, axis=0
        )
        return tr.sum(e_atom), e_atom

    return trace_edge_mlip(
        energy_fn, rcut=rcut, species=("Pt",), architecture="custom-morse"
    )
```

Compile and run it directly via the `python:module:function` URI:

```python
from generative_compiler.mlip.cuda_export import export_mlip_cuda
import generativemd as gmd

art = export_mlip_cuda(
    "python:my_morse:build_morse", "./out_morse", precision_mode="fp32"
)
pot = gmd.potential(art.so_path)
```
