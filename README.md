# gqc-mlip-frontends

Standalone community MLIP Array-API frontends for the **GenerativeQC** universal TensorIR AOT CUDA / WASM compiler.

GenerativeQC's core compiler (`generativeqc_compiler`) is 100% model-agnostic and does not embed third-party MLIP model definitions. This package provides pluggable Array-API frontends that register via standard `generativeqc.mlip.frontends` Python entry points or `python:gqc_mlip_frontends.<mod>:<fn>` specs:

| Frontend Module | Model Family | Verified RTX 5090 Speedup vs Native |
| :--- | :--- | :--- |
| `gqc_mlip_frontends.mace` | MACE (`MACE-OFF23-small`, equivariant MPNN) | **6.36×–17.99×** vs native PyTorch (`memcheck: 0`) |
| `gqc_mlip_frontends.nep` | GPUMD NEP4 / NEP89 (`nep89`, 4-body/5-body + ZBL) | **179.6 ns/d** (`N=1536`), **29.1 ns/d** (`N=65,535`) |
| `gqc_mlip_frontends.deepmd_sea` | DeePMD `se_e2_a` | **1.40×–1.71×** vs `deepmd/kk .pt2` |
| `gqc_mlip_frontends.dpa45` | DeePMD `DPA-4.5-Mini` & `DPA-4.5-Plus` (`pt_expt`) | **1.17×–12.38×** (Mini) / **1.25×–3.48×** (Plus) vs `DeepPot pt_expt` |
| `gqc_mlip_frontends.sevennet` | SevenNet (`7net-0`, NequIP-style `lmax=2`) | **2.55×–12.98×** vs native PyTorch GPU (`memcheck: 0`) |
| `gqc_mlip_frontends.orb_v3` | Orb-v3 (`orb_v3_conservative_inf_omat`, 25.5M + ZBL) | **1.68×–5.23×** vs native e2e (`NVE drift <= 0.05 meV/at`, `memcheck: 0`) |

## Usage

```python
from generativeqc.mlip.cuda_export import export_mlip_cuda

# Option 1: Direct python:module:callable (no registration required)
art = export_mlip_cuda(
    "python:gqc_mlip_frontends.sevennet:load_and_trace_sevennet",
    "out_sevennet",
    model_id="sevennet0_fp16",
    precision_mode="fp16",
    species=("O", "H"),
)

# Option 2: Entry-point auto-discovery (after `pip install -e .`)
art = export_mlip_cuda(
    "path/to/nep.txt",
    "out_nep",
    frontend="nep",
    model_id="nep89",
    species=("O", "H"),
)
```
