// SPDX-License-Identifier: GPL-3.0-or-later
// Thin `extern "C"` C ABI wrappers exported by `libgmd_core.so`.

#include "gmd_engine_internal.hpp"
#include "gmd_cpu_engine.hpp"

#include <cstring>
#include <stdexcept>

namespace {

int32_t copy_engine_vec3_api(gmd_engine_handle_t handle,
                             double* host_buf,
                             bool host_to_dev,
                             int which /*0=x, 1=v, 2=f*/) {
  if (!handle || !host_buf) return 1;
  try {
    const size_t count = static_cast<size_t>(handle->nlocal) * 3;
    const size_t bytes = count * sizeof(double);
    if (handle->cpu_eng) {
      double* cpu_ptr = (which == 0) ? handle->cpu_eng->x.data()
                                     : ((which == 1) ? handle->cpu_eng->v.data()
                                                     : handle->cpu_eng->f.data());
      if (host_to_dev) {
        std::memcpy(cpu_ptr, host_buf, bytes);
        if (which == 0) handle->cpu_eng->rebuild_neighbors();
      } else {
        std::memcpy(host_buf, cpu_ptr, bytes);
      }
      return 0;
    }
#ifdef GMD_HAS_GPU
    gmd::dev::set_device(handle->device_id, "engine.vec3_api");
    double* dev_ptr = (which == 0) ? handle->d_x : ((which == 1) ? handle->d_v : handle->d_f);
    if (host_to_dev) {
      gmd::dev::copy_h2d_async(dev_ptr, host_buf, count, handle->stream, "engine.vec3_h2d");
    } else {
      gmd::dev::copy_d2h_async(host_buf, dev_ptr, count, handle->stream, "engine.vec3_d2h");
    }
    gmd::dev::sync_stream(handle->stream, "engine.vec3_sync");
    if (host_to_dev && which == 0) handle->neighbors_valid = false;
    return 0;
#else
    throw std::runtime_error(gmd::kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

}  // namespace

extern "C" {

uint32_t gmd_api_version(void) { return GMD_C_API_VERSION; }

int32_t gmd_has_cuda(void) {
#if defined(GMD_HAS_GPU) && GMD_HAS_GPU
  return 1;
#else
  return 0;
#endif
}

int32_t gmd_engine_create(const gmd_system_desc_t* sys,
                          const gmd_potential_desc_t* pot,
                          gmd_engine_handle_t* out_handle) {
  return gmd_engine_create_ex(sys, pot, nullptr, out_handle);
}

const char* gmd_engine_backend(gmd_engine_handle_t handle) {
  return handle ? handle->backend_name.c_str() : "";
}

int32_t gmd_engine_num_threads(gmd_engine_handle_t handle) {
  if (!handle) return 0;
  return handle->cpu_eng ? handle->cpu_eng->num_threads : 1;
}

int32_t gmd_engine_create_ex(const gmd_system_desc_t* sys,
                             const gmd_potential_desc_t* pot,
                             const gmd_exec_options_t* opts,
                             gmd_engine_handle_t* out_handle) {
  return gmd::engine_create_impl(sys, pot, opts, out_handle);
}

void gmd_engine_destroy(gmd_engine_handle_t handle) { delete handle; }

const char* gmd_engine_last_error(gmd_engine_handle_t handle) {
  return handle ? handle->last_error.c_str() : gmd::last_global_error().c_str();
}

int32_t gmd_engine_n_atoms(gmd_engine_handle_t handle) {
  return handle ? handle->nlocal : 0;
}

int32_t gmd_engine_eval(gmd_engine_handle_t handle,
                        double* out_pe_ev,
                        double* out_forces_ev_ang,
                        double* out_virial6_ev) {
  if (!handle) return 1;
  try {
    if (handle->cpu_eng) {
      handle->cpu_eng->rebuild_neighbors();
      double pe = 0.0;
      double vir6[6] = {};
      handle->cpu_eng->evaluate(/*need_e=*/true, /*need_v=*/(out_virial6_ev != nullptr), pe, vir6);
      if (out_pe_ev) *out_pe_ev = pe;
      if (out_forces_ev_ang) {
        std::memcpy(out_forces_ev_ang, handle->cpu_eng->f.data(),
                    static_cast<size_t>(handle->nlocal) * 3 * sizeof(double));
      }
      if (out_virial6_ev) {
        for (int c = 0; c < 6; ++c) out_virial6_ev[c] = vir6[c];
      }
      return 0;
    }
#ifdef GMD_HAS_GPU
    gmd::dev::set_device(handle->device_id, "engine.eval");
    handle->rebuild_neighbors();
    gmd::dev::zero_async(handle->d_f, static_cast<size_t>(handle->nall) * 3, handle->stream,
                         "engine.eval_zero_f");
    double pe = 0.0;
    double vir6[6] = {};
    handle->evaluate_potential(/*ago=*/0, /*need_e=*/true,
                               /*need_v=*/(out_virial6_ev != nullptr), &pe,
                               out_virial6_ev ? vir6 : nullptr);
    if (out_forces_ev_ang) {
      gmd::dev::copy_d2h_async(out_forces_ev_ang, handle->d_f,
                               static_cast<size_t>(handle->nlocal) * 3, handle->stream,
                               "engine.eval_f");
    }
    gmd::dev::sync_stream(handle->stream, "engine.eval_sync");
    if (out_pe_ev) *out_pe_ev = pe;
    if (out_virial6_ev) {
      for (int c = 0; c < 6; ++c) out_virial6_ev[c] = vir6[c];
    }
    return 0;
#else
    throw std::runtime_error(gmd::kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_engine_get_positions(gmd_engine_handle_t handle, double* out_xyz) {
  return copy_engine_vec3_api(handle, out_xyz, false, 0);
}
int32_t gmd_engine_set_positions(gmd_engine_handle_t handle, const double* xyz) {
  return copy_engine_vec3_api(handle, const_cast<double*>(xyz), true, 0);
}
int32_t gmd_engine_get_velocities(gmd_engine_handle_t handle, double* out_vel) {
  return copy_engine_vec3_api(handle, out_vel, false, 1);
}
int32_t gmd_engine_set_velocities(gmd_engine_handle_t handle, const double* vel) {
  return copy_engine_vec3_api(handle, const_cast<double*>(vel), true, 1);
}
int32_t gmd_engine_get_forces(gmd_engine_handle_t handle, double* out_forces) {
  return copy_engine_vec3_api(handle, out_forces, false, 2);
}

int32_t gmd_engine_get_cell(gmd_engine_handle_t handle,
                            double out_lo[3],
                            double out_box[3],
                            double out_tilt[3]) {
  if (!handle) return 1;
  const double* s_lo = handle->cpu_eng ? handle->cpu_eng->lo : handle->lo;
  const double* s_box = handle->cpu_eng ? handle->cpu_eng->box : handle->box;
  const double* s_tilt = handle->cpu_eng ? handle->cpu_eng->tilt : handle->tilt;
  for (int a = 0; a < 3; ++a) {
    if (out_lo) out_lo[a] = s_lo[a];
    if (out_box) out_box[a] = s_box[a];
    if (out_tilt) out_tilt[a] = s_tilt[a];
  }
  return 0;
}

int32_t gmd_engine_get_box(gmd_engine_handle_t handle, double out_lo[3], double out_box[3]) {
  return gmd_engine_get_cell(handle, out_lo, out_box, nullptr);
}

int32_t gmd_engine_set_cell(gmd_engine_handle_t handle,
                            const double lo[3],
                            const double box[3],
                            const double tilt[3]) {
  if (!handle || !box) return 1;
  try {
    double* d_lo = handle->cpu_eng ? handle->cpu_eng->lo : handle->lo;
    double* d_box = handle->cpu_eng ? handle->cpu_eng->box : handle->box;
    double* d_tilt = handle->cpu_eng ? handle->cpu_eng->tilt : handle->tilt;
    if (!handle->cpu_eng) {
#ifdef GMD_HAS_GPU
      gmd::dev::set_device(handle->device_id, "engine.set_cell");
#else
      throw std::runtime_error(gmd::kNoCudaBuildMsg);
#endif
    }
    for (int a = 0; a < 3; ++a) {
      if (lo) d_lo[a] = lo[a];
      if (box[a] <= 0.0) throw std::runtime_error("Box lengths must be positive");
      d_box[a] = box[a];
      if (tilt) d_tilt[a] = tilt[a];
    }
    if (handle->cpu_eng) {
      handle->cpu_eng->sync_cell();
      handle->cpu_eng->rebuild_neighbors();
    } else {
#ifdef GMD_HAS_GPU
      handle->update_box_grid();
      handle->invalidate_topo_graph();
      handle->has_cell_hold = false;
      handle->neighbors_valid = false;
#endif
    }
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_engine_set_box(gmd_engine_handle_t handle, const double lo[3], const double box[3]) {
  return gmd_engine_set_cell(handle, lo, box, nullptr);
}

int32_t gmd_engine_run_stage(gmd_engine_handle_t handle,
                             const gmd_stage_desc_t* stage,
                             gmd_stage_result_t* out_result) {
  if (!handle || !stage) return 1;
  gmd_stage_result_t res{};
  try {
    if (handle->cpu_eng) {
      handle->cpu_eng->run_stage(*stage, res);
      if (out_result) *out_result = res;
      return 0;
    }
#ifdef GMD_HAS_GPU
    gmd::run_stage_gpu(handle, stage, res);
    if (out_result) *out_result = res;
    return 0;
#else
    throw std::runtime_error(gmd::kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_engine_run_nemd(gmd_engine_handle_t handle,
                            const gmd_nemd_desc_t* desc,
                            double* out_bin_centers_ang,
                            double* out_bin_temp_k,
                            double* out_bin_counts,
                            double* out_flux_times_ps,
                            double* out_e_hot_ev,
                            double* out_e_cold_ev,
                            int64_t max_samples,
                            gmd_nemd_result_t* out_result) {
  if (!handle || !desc || !out_bin_centers_ang || !out_bin_temp_k || !out_bin_counts) return 1;
#ifdef GMD_HAS_GPU
  try {
    gmd::run_nemd_gpu(handle, desc, out_bin_centers_ang, out_bin_temp_k, out_bin_counts,
                      out_flux_times_ps, out_e_hot_ev, out_e_cold_ev, max_samples, out_result);
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
#else
  (void)out_flux_times_ps;
  (void)out_e_hot_ev;
  (void)out_e_cold_ev;
  (void)max_samples;
  (void)out_result;
  handle->last_error = gmd::kNoCudaBuildMsg;
  return 1;
#endif
}

int32_t gmd_engine_run_cv_stage(gmd_engine_handle_t handle,
                                const gmd_cv_stage_desc_t* desc,
                                double* out_cv_values,
                                double* out_target_values,
                                double* out_work_ev,
                                int64_t max_samples,
                                gmd_cv_stage_result_t* out_result) {
  if (!handle || !desc) return 1;
#ifdef GMD_HAS_GPU
  try {
    gmd::run_cv_stage_gpu(handle, desc, out_cv_values, out_target_values, out_work_ev, max_samples,
                          out_result);
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
#else
  (void)out_cv_values;
  (void)out_target_values;
  (void)out_work_ev;
  (void)max_samples;
  (void)out_result;
  handle->last_error = gmd::kNoCudaBuildMsg;
  return 1;
#endif
}

int32_t gmd_engine_run_enhanced(gmd_engine_handle_t handle,
                                const gmd_enhanced_desc_t* desc,
                                double* out_times_ps,
                                double* out_cv_trace,
                                double* out_bias_ev,
                                double* out_pot_ev,
                                int64_t max_samples,
                                double* out_kernel_centers,
                                double* out_kernel_heights,
                                int64_t max_kernels,
                                double* out_abf_centers,
                                double* out_abf_mean_force,
                                double* out_abf_pmf_ev,
                                int32_t abf_bins,
                                gmd_enhanced_result_t* out_result) {
  return gmd_engine_run_enhanced_dist(handle, nullptr, desc, out_times_ps, out_cv_trace,
                                      out_bias_ev, out_pot_ev, max_samples, out_kernel_centers,
                                      out_kernel_heights, max_kernels, out_abf_centers,
                                      out_abf_mean_force, out_abf_pmf_ev, abf_bins, out_result);
}

int32_t gmd_engine_run_enhanced_dist(gmd_engine_handle_t handle,
                                     gmd_comm_handle_t walker_comm,
                                     const gmd_enhanced_desc_t* desc,
                                     double* out_times_ps,
                                     double* out_cv_trace,
                                     double* out_bias_ev,
                                     double* out_pot_ev,
                                     int64_t max_samples,
                                     double* out_kernel_centers,
                                     double* out_kernel_heights,
                                     int64_t max_kernels,
                                     double* out_abf_centers,
                                     double* out_abf_mean_force,
                                     double* out_abf_pmf_ev,
                                     int32_t abf_bins,
                                     gmd_enhanced_result_t* out_result) {
  return gmd::run_enhanced_dist_impl(handle, walker_comm, desc, out_times_ps, out_cv_trace,
                                     out_bias_ev, out_pot_ev, max_samples, out_kernel_centers,
                                     out_kernel_heights, max_kernels, out_abf_centers,
                                     out_abf_mean_force, out_abf_pmf_ev, abf_bins, out_result);
}

int32_t gmd_engine_batch_eval_qmmm(gmd_engine_handle_t* handles,
                                   int32_t n_handles,
                                   double* out_pe_ev,
                                   double** out_forces_ev_ang) {
  if (!handles || n_handles <= 0) return 1;
#ifdef GMD_HAS_GPU
  return gmd::batch_eval_qmmm_gpu(handles, n_handles, out_pe_ev, out_forces_ev_ang);
#else
  (void)out_pe_ev;
  (void)out_forces_ev_ang;
  gmd::last_global_error() = gmd::kNoCudaBuildMsg;
  if (handles[0]) handles[0]->last_error = gmd::kNoCudaBuildMsg;
  return 1;
#endif
}

int32_t gmd_engine_batch_run_stage_qmmm(gmd_engine_handle_t* handles,
                                        int32_t n_handles,
                                        const gmd_stage_desc_t* stages,
                                        gmd_stage_result_t* out_results) {
  if (!handles || n_handles <= 0 || !stages) return 1;
#ifdef GMD_HAS_GPU
  return gmd::batch_run_stage_qmmm_gpu(handles, n_handles, stages, out_results);
#else
  (void)out_results;
  gmd::last_global_error() = gmd::kNoCudaBuildMsg;
  if (handles[0]) handles[0]->last_error = gmd::kNoCudaBuildMsg;
  return 1;
#endif
}

}  // extern "C"
