# GenerativeMD (`gmd`)

**Compiler-Generated, GPU-Resident Molecular Dynamics across Force Fields, MLIPs, and QM/MM.**

`GenerativeMD` unifies the zero-dependency pure-CUDA MD engine (`gmd` / `libgmd_core.so`) with the universal Array-API interatomic potential library (`generativemd.potentials`) compiled ahead-of-time via GenerativeQC's TensorIR compiler.
