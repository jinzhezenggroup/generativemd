// SPDX-License-Identifier: GPL-3.0-or-later
// Shared step-level progress reporting and GPU MLIP error diagnostics helpers.

#ifndef GENERATIVEMD_GMD_PROGRESS_HPP
#define GENERATIVEMD_GMD_PROGRESS_HPP

#include "generativemd/gmd_c_api.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>

#ifdef GMD_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace gmd {

// Exception thrown internally when a user progress callback requests early abort
// (for example, after a Python exception inside a ctypes callback).
struct ProgressAbortedError : public std::runtime_error {
  ProgressAbortedError() : std::runtime_error("Stage aborted by progress callback") {}
};

// Lightweight step-level progress reporter with zero overhead when disabled
// (`every_steps <= 0`). When enabled without a custom callback, writes a single
// flushed status line to stdout so batch/Slurm logs update promptly.
struct ProgressReporter {
  int64_t every_steps = 0;
  gmd_progress_callback_fn callback = nullptr;
  void* user_data = nullptr;
  bool active_rank = true;

  static ProgressReporter from_stage(const gmd_stage_desc_t& stage, bool is_active_rank = true) {
    ProgressReporter r;
    r.every_steps = stage.progress_every_steps > 0 ? stage.progress_every_steps : 0;
    r.callback = stage.progress_callback;
    r.user_data = stage.progress_user_data;
    r.active_rank = is_active_rank;
    return r;
  }

  static ProgressReporter from_nemd(const gmd_nemd_desc_t& desc, bool is_active_rank = true) {
    ProgressReporter r;
    r.every_steps = desc.progress_every_steps > 0 ? desc.progress_every_steps : 0;
    r.callback = desc.progress_callback;
    r.user_data = desc.progress_user_data;
    r.active_rank = is_active_rank;
    return r;
  }

  bool enabled() const { return every_steps > 0; }

  bool should_report(int64_t step, int64_t total_steps, bool force_final = false) const {
    if (every_steps <= 0 || step <= 0) return false;
    if (force_final) return true;
    return (step % every_steps == 0) || (total_steps > 0 && step >= total_steps);
  }

  // Emit a progress event on the active rank. Returns true if the callback requested abort.
  bool emit_no_throw(const char* stage_label,
                     int64_t step,
                     int64_t total_steps,
                     double elapsed_seconds,
                     double dt_fs,
                     bool is_final = false) const {
    if (!active_rank || every_steps <= 0) return false;
    const double elapsed = std::max(0.0, elapsed_seconds);
    const double rate = (elapsed > 1e-12 && step > 0) ? (static_cast<double>(step) / elapsed) : 0.0;
    const double ns_day =
        (dt_fs > 0.0 && rate > 0.0) ? (rate * dt_fs * 1e-6 * 86400.0) : 0.0;
    const int64_t rem = (!is_final && total_steps > step) ? (total_steps - step) : 0;
    const double eta = (rem > 0 && rate > 0.0) ? (static_cast<double>(rem) / rate) : 0.0;

    gmd_progress_event_t ev{};
    ev.stage = (stage_label && stage_label[0]) ? stage_label : "production";
    ev.step = step;
    ev.total_steps = total_steps;
    ev.elapsed_seconds = elapsed;
    ev.steps_per_second = rate;
    ev.ns_per_day = ns_day;
    ev.eta_seconds = eta;

    if (callback != nullptr) {
      return callback(&ev, user_data) != 0;
    }

    const double pct =
        (total_steps > 0)
            ? std::min(100.0, 100.0 * static_cast<double>(step) / static_cast<double>(total_steps))
            : 100.0;
    if (dt_fs > 0.0) {
      std::printf(
          "[gmd:progress] stage=%s step=%lld/%lld (%.1f%%) elapsed=%.2fs rate=%.2f steps/s "
          "(%.3f ns/day) eta=%.2fs\n",
          ev.stage, static_cast<long long>(ev.step), static_cast<long long>(ev.total_steps), pct,
          ev.elapsed_seconds, ev.steps_per_second, ev.ns_per_day, ev.eta_seconds);
    } else {
      std::printf(
          "[gmd:progress] stage=%s step=%lld/%lld (%.1f%%) elapsed=%.2fs rate=%.2f steps/s "
          "eta=%.2fs\n",
          ev.stage, static_cast<long long>(ev.step), static_cast<long long>(ev.total_steps), pct,
          ev.elapsed_seconds, ev.steps_per_second, ev.eta_seconds);
    }
    std::fflush(stdout);
    return false;
  }

  void emit(const char* stage_label,
            int64_t step,
            int64_t total_steps,
            double elapsed_seconds,
            double dt_fs,
            bool is_final = false) const {
    if (emit_no_throw(stage_label, step, total_steps, elapsed_seconds, dt_fs, is_final)) {
      throw ProgressAbortedError();
    }
  }
};

// Format an actionable diagnostic string when a compiled MLIP CUDA evaluation fails.
// Includes system/neighbor counts, model metadata, live GPU VRAM availability, any
// sticky CUDA error, and guidance when `cuda_prepare` workspace allocation fails.
inline std::string format_mlip_cuda_eval_error(const char* api_name,
                                               const char* model_msg,
                                               const char* model_id,
                                               const char* architecture,
                                               const char* precision_mode,
                                               int32_t nlocal,
                                               int32_t nall,
                                               int32_t total_edges) {
  const std::string raw = (model_msg && model_msg[0]) ? std::string(model_msg) : std::string("unknown");
  std::ostringstream oss;
  oss << (api_name ? api_name : "gqc_mlip_cuda_eval_device") << " failed: " << raw;
  oss << " [nlocal=" << nlocal << ", nall=" << nall;
  if (total_edges >= 0) oss << ", edges=" << total_edges;
  if (model_id && model_id[0]) oss << ", model=" << model_id;
  if (architecture && architecture[0]) oss << ", arch=" << architecture;
  if (precision_mode && precision_mode[0]) oss << ", prec=" << precision_mode;
#ifdef GMD_HAS_CUDA
  const cudaError_t last_err = cudaGetLastError();
  if (last_err != cudaSuccess) {
    oss << ", cuda_err=" << cudaGetErrorName(last_err) << " (" << cudaGetErrorString(last_err) << ")";
  }
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    char mem_buf[96];
    std::snprintf(mem_buf, sizeof(mem_buf), ", gpu_mem_free=%.2f/%.2f GiB",
                  static_cast<double>(free_b) / kGiB, static_cast<double>(total_b) / kGiB);
    oss << mem_buf;
  }
#endif
  oss << "]";
  if (raw.find("cuda_prepare") != std::string::npos) {
    oss << " — `cuda_prepare` allocates the compiled model's dynamic GPU workspace arena for "
           "(nlocal, nall, edges) and most commonly fails when the required intermediate activation "
           "and autodiff buffers exceed available GPU VRAM (cudaMalloc OOM) or overflow index "
           "bounds. Reduce atom count / cutoff skin, compile with fp32/fp16 precision, or "
           "distribute across multiple GPUs with DomainDecomposedSimulation / DistributedSimulation.";
  }
  return oss.str();
}

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_PROGRESS_HPP
