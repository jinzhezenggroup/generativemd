# gqc-potentials

**Universal, all-inclusive ("海纳百川") Array-API interatomic potential frontends** for the **GenerativeQC** TensorIR AOT CUDA / WASM compiler.

Every potential in this repository — whether a **leaderboard MLIP**, a **classical pair/many-body potential**, or a **reactive bond-order force field** — is written in pure Python Array API (zero C++/CUDA code), traced to GenerativeQC's model-agnostic dynamic `(N, E)` TensorIR IR, automatically differentiated for exact conservative forces, and compiled into a standalone `~1.0–1.4 MB` zero-PyTorch CUDA shared library (`<model>.so`) runnable directly in **[gqc-md](https://github.com/jinzhezenggroup/gqc-md)** and **[lammps-gqc](https://github.com/jinzhezenggroup/lammps-gqc)**.

All compiled potentials below have been verified on **RTX 5090 (`sm_120`, CUDA 12.9.1)** with **`compute-sanitizer --tool memcheck --report-api-errors=no`: 0 GPU memory errors**.

## Supported Potential Families (17 Modules)

### 1. Machine-Learning Interatomic Potentials (MLIPs)
| Module | Potential Family | Entry Point(s) | `.so` Size / RTX 5090 Verification |
| :--- | :--- | :--- | :--- |
| `gqc_potentials.deepmd` | DeePMD unified dispatcher (`DPA4C`, `DPA4`, `DPA-4.5`, `SeA`) | `deepmd`, `dpa4`, `dpa4c` | `1.04–1.23 MB` · **1.69×–4.25×** (`gqc-md`) / **1.36×–1.56×** (`lammps-gqc`) vs `deepmd/kk .pt2` |
| `gqc_potentials.dpa45` | DeePMD `DPA-4.5-Mini` & `DPA-4.5-Plus` multi-task (`pt_expt`) | `dpa45` | `2.80–4.30 MB` · **1.17×–12.38×** (Mini) / **1.25×–3.48×** (Plus) vs `DeepPot pt_expt` |
| `gqc_potentials.deepmd_sea` | Classic DeePMD `se_e2_a` | `sea`, `se_e2_a` | **1.40×–1.71×** vs `deepmd/kk .pt2` |
| `gqc_potentials.nep` | GPUMD NEP4 / NEP89 (4-body/5-body + ZBL) | `nep`, `nep4` | `0.94 MB` · **123.0 M atom-steps/s** (`gqc-md`, **5.5×–12.1×** vs GPUMD-WPE / **10.7×–26.1×** vs GPUMD) |
| `gqc_potentials.mace` | MACE (`MACE-OFF23-small`, equivariant MPNN) | `mace` | `1.07 MB` · **6.36×–17.99×** vs native PyTorch |
| `gqc_potentials.sevennet` | SevenNet (`7net-0`, NequIP-style `lmax=2`) | `sevennet` | `1.84–1.88 MB` · **2.55×–12.98×** vs native PyTorch GPU |
| `gqc_potentials.orb_v3` | Orb-v3 (`orb_v3_conservative_inf_omat`, 25.5M + ZBL) | `orb_v3` | `1.65 MB` · **1.68×–5.23×** vs native PyTorch e2e |
| `gqc_potentials.ani` | ANI (`ANI-1x` / `ANI-2x`, O(E) radial + spherical-harmonic angular AEV + CELU MLPs) | `ani`, `ani2x` | `1.08 MB` · **45.58 ns/d** (`N=1,536`, `gqc-md`, FD `7.0e-13 eV/Å`, `memcheck: 0`) |
| `gqc_potentials.nequip` | NequIP (E(3)-equivariant `l=0,1` Bessel + Clebsch-Gordan message passing) | `nequip` | `1.24 MB` · **10.42 ns/d** (`N=1,536`, `gqc-md`, FD `1.2e-14 eV/Å`, `memcheck: 0`) |
| `gqc_potentials.painn` | PaiNN (scalar + equivariant 3-vector message/update blocks) | `painn` | `1.22 MB` · **6.86 ns/d** (`N=1,536`, `gqc-md`, FD `7.4e-13 eV/Å`, `memcheck: 0`) |
| `gqc_potentials.grace` | GRACE (`GRACE-1L` / `GRACE-2L`, Graph Atomic Cluster Expansion) | `grace` | `1.04 MB` · **14.77 ns/d** (`N=1,536`, `gqc-md`, FD `1.5e-13 eV/Å`, `memcheck: 0`) |
| `gqc_potentials.esen` | eSEN (equivariant `l=0,1,2` RMSNorm + SwiGLU energy network) | `esen` | `1.41 MB` · **4.93 ns/d** (`N=1,536`, `gqc-md`, FD `9.9e-13 eV/Å`, `memcheck: 0`) |

### 2. Classical & Reactive Force Fields (100% Pure Array API, Zero External Dependencies)
| Module | Potential Family | Entry Point | Formulation & RTX 5090 Verification |
| :--- | :--- | :--- | :--- |
| `gqc_potentials.lj` | Multi-species Lennard-Jones 12-6 (`Ar`, `Kr`, `Xe`, JSON) | `lj` | Shifted or $C^2$ quintic switching · FD `7.2e-12 eV/Å` |
| `gqc_potentials.sw` | Stillinger-Weber 2-body + 3-body (`Si`, `mW` water, LAMMPS `.sw`) | `sw` | **Algebraically exact $O(E)$** (`|dE|=3.55e-15 eV` vs $O(Nd^2)$) · `0.99 MB` · **76.75 M atom-steps/s** (`N=262,144`, `NVE=0.030 meV/at`, `memcheck: 0`) |
| `gqc_potentials.eam` | Embedded Atom Method / EAM-alloy (`Cu` preset, LAMMPS `.eam.alloy`) | `eam` | Native GQC 1D cubic splines (`cubic_spline_1d`) · `0.91 MB` · FD `1.4e-10 eV/Å` |
| `gqc_potentials.tersoff` | Tersoff bond-order (`Si`, `C`) | `tersoff` | **Exact $O(E)$** spherical-harmonic addition theorem (`|dE|=7.9e-7 eV` vs $O(Nd^2)$) · `0.99 MB` · **13.99 M atom-steps/s** (`N=8,000`, `NVE=0.021 meV/at`, `memcheck: 0`) |
| `gqc_potentials.reaxff` | Differentiable ReaxFF (`C/H/O` preset) | `reaxff` | Corrected $BO_{ij}$ + $E_{\text{bond}}$ + $E_{\text{lp}}$ + $E_{\text{over/under}}$ + $O(E)$ 3-body $E_{\text{val}}$ + shielded Morse $E_{\text{vdW}}$ · `1.24 MB` · FD `5.6e-10 eV/Å` · `memcheck: 0` |

## Quickstart

```bash
pip install -e .
```

```python
from generativeqc.mlip.cuda_export import export_mlip_cuda

# Compile ANY MLIP, classical potential, or reactive force field through the EXACT same compiler:
art = export_mlip_cuda("si", "out_sw", frontend="sw", model_id="sw_si", cuda_archs=("120",))
art = export_mlip_cuda("grace-2l", "out_grace", frontend="grace", species=("O", "H"), model_id="grace2l", cuda_archs=("120",))
art = export_mlip_cuda("cho", "out_reax", frontend="reaxff", model_id="reaxff_cho", cuda_archs=("120",))
```

All compiled `.so` artifacts expose the exact same `<generativeqc/c_api/mlip_cuda.h>` C ABI and run seamlessly in both **[gqc-md](https://github.com/jinzhezenggroup/gqc-md)** and **[lammps-gqc](https://github.com/jinzhezenggroup/lammps-gqc)**.
