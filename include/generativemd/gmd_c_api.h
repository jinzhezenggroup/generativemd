// SPDX-License-Identifier: GPL-3.0-or-later
// Umbrella Public C ABI header for GenerativeMD's zero-dependency GPU-resident MD core (libgmd_core.so).
//
// Consumed identically by:
//   1. The standalone HPC executable `gmd` (`srun gmd run sim.toml` / `gmd --model ...`)
//   2. The Python-First `generativemd.Simulation` API via ctypes (zero per-step Python loop)
//
// Consumers may include this umbrella header or any individual layered sub-header directly:
//   - generativemd/gmd_abi.h          (ABI version, opaque handles, domain enums)
//   - generativemd/gmd_types.h        (system, topology, potential, QM/MM, stage descriptors)
//   - generativemd/gmd_engine_api.h   (single-node engine, batched QM/MM, TOML runner)
//   - generativemd/gmd_parallel_api.h (gmd_comm, multi-GPU DD, multi-node 3D DD)
//   - generativemd/gmd_sampling_api.h (NEMD, CV/MetaD/OPES/ABF/GaMD, PIMD/RPMD/TRPMD/CMD)

#ifndef GENERATIVEMD_GMD_C_API_H
#define GENERATIVEMD_GMD_C_API_H

#include "generativemd/gmd_abi.h"
#include "generativemd/gmd_types.h"
#include "generativemd/gmd_engine_api.h"
#include "generativemd/gmd_parallel_api.h"
#include "generativemd/gmd_sampling_api.h"

#endif /* GENERATIVEMD_GMD_C_API_H */
