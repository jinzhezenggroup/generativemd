// SPDX-License-Identifier: GPL-3.0-or-later
// Single-node engine lifecycle, evaluation, batched QM/MM, and TOML workflow C API.

#ifndef GENERATIVEMD_GMD_ENGINE_API_H
#define GENERATIVEMD_GMD_ENGINE_API_H

#include "generativemd/gmd_types.h"

#ifdef __cplusplus
extern "C" {
#endif

int32_t gmd_engine_create(const gmd_system_desc_t* sys,
                          const gmd_potential_desc_t* pot,
                          gmd_engine_handle_t* out_handle);

int32_t gmd_engine_create_ex(const gmd_system_desc_t* sys,
                             const gmd_potential_desc_t* pot,
                             const gmd_exec_options_t* opts,
                             gmd_engine_handle_t* out_handle);

const char* gmd_engine_backend(gmd_engine_handle_t handle);
int32_t gmd_engine_num_threads(gmd_engine_handle_t handle);

void gmd_engine_destroy(gmd_engine_handle_t handle);

int32_t gmd_engine_eval(gmd_engine_handle_t handle,
                        double* out_pe_ev,
                        double* out_forces_ev_ang,  // nullable; [3 * n_atoms]
                        double* out_virial6_ev);    // nullable; [6]

int32_t gmd_engine_run_stage(gmd_engine_handle_t handle,
                             const gmd_stage_desc_t* stage,
                             gmd_stage_result_t* out_result);

int32_t gmd_engine_n_atoms(gmd_engine_handle_t handle);
int32_t gmd_engine_get_positions(gmd_engine_handle_t handle, double* out_xyz);
int32_t gmd_engine_set_positions(gmd_engine_handle_t handle, const double* xyz);
int32_t gmd_engine_get_velocities(gmd_engine_handle_t handle, double* out_vel);
int32_t gmd_engine_set_velocities(gmd_engine_handle_t handle, const double* vel);
int32_t gmd_engine_get_forces(gmd_engine_handle_t handle, double* out_forces);
int32_t gmd_engine_get_box(gmd_engine_handle_t handle, double out_lo[3], double out_box[3]);
int32_t gmd_engine_set_box(gmd_engine_handle_t handle, const double lo[3], const double box[3]);
int32_t gmd_engine_get_cell(gmd_engine_handle_t handle,
                            double out_lo[3],
                            double out_box[3],
                            double out_tilt[3]);
int32_t gmd_engine_set_cell(gmd_engine_handle_t handle,
                            const double lo[3],
                            const double box[3],
                            const double tilt[3]);

const char* gmd_engine_last_error(gmd_engine_handle_t handle);

// Multi-window batched GPU QM/MM evaluation & lockstep MD (single batched QM solve per step).
int32_t gmd_engine_batch_eval_qmmm(gmd_engine_handle_t* handles,
                                   int32_t n_handles,
                                   double* out_pe_ev,
                                   double** out_forces_ev_ang);

int32_t gmd_engine_batch_run_stage_qmmm(gmd_engine_handle_t* handles,
                                        int32_t n_handles,
                                        const gmd_stage_desc_t* stages,
                                        gmd_stage_result_t* out_results);

// Run a complete declarative `gmd.toml` workflow on single-node or multi-node communicator.
int32_t gmd_run_toml_file(const char* toml_path, int32_t verbose);
int32_t gmd_run_toml_file_dist(const char* toml_path, gmd_comm_handle_t comm, int32_t verbose);

#ifdef __cplusplus
}
#endif

#endif /* GENERATIVEMD_GMD_ENGINE_API_H */
