# CLI & `gmd.toml` Reference Manual

`GenerativeMD` ships two command-line executables:

1. **`gmd`**: Zero-Python standalone C++17/CUDA/OpenMP/MPI+TCP simulation engine built in `build/gmd`.
2. **`gmd-py`** (`python -m generativemd`): Python driver utility with **{{ n_py_cli_commands }}** subcommands for compiler setup, AOT potential compilation, GPUMD `run.in` translation, format conversion, doc catalog syncing, and TOML workflow launching.

Every CLI flag table, subcommand summary, and `gmd.toml` schema table below is **auto-generated at Sphinx build time** from `src/cli/main.cu`, `generativemd.cli`, `src/engine/gmd_toml_runner.cpp`, and `generativemd.core.toml_io` via `{gmd-catalog} cli-toml`.

---

## Quick Invocation Patterns

```bash
# Declarative multi-stage TOML workflow (single-node or multi-node MPI/TCP)
gmd run sim.toml [--dist auto|mpi|tcp|loopback]
gmd sim.toml

# Direct single-stage CLI run
gmd [--model <model.so>] --data <structure> [options]

# Python helper CLI (compile, convert, sync-docs, run)
gmd-py compile <target> [--frontend <key>] [--species O,H] [--precision fp32]
gmd-py from-gpumd run.in [--structure model.xyz] [--bundle model.so] [-o gmd.toml]
```

### Multi-Stage `gmd.toml` Example

```toml
[system]
file = "water.extxyz"

[potential]
bundle = "model.so"
skin = 1.0

[execution]
device = "auto"

[[stage]]
name = "equil_npt"
ensemble = "npt_crescale"
steps = 20_000
warmup = 1_000
dt_fs = 1.0
temp = 300.0
press_bar = 1.0
tau_fs = 100.0
tau_p_fs = 1000.0
traj = "npt.dcd"
traj_every = 100
```

---

## Auto-Generated CLI & `gmd.toml` Reference

```{gmd-catalog} cli-toml
```
