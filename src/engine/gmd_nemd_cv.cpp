// SPDX-License-Identifier: GPL-3.0-or-later
// GPU thermal NEMD, single-CV steered/umbrella stage, and CPU/GPU enhanced sampling DAG
// (MetaD / OPES / ABF / GaMD / multi-walker).

#include "gmd_engine_internal.hpp"

#include "gmd_comm.hpp"
#include "gmd_cpu_engine.hpp"
#include "gmd_enhanced.hpp"
#include "gmd_formats.hpp"
#include "gmd_progress.hpp"

#ifdef GMD_HAS_GPU
#include "gmd_fused_loops.cuh"
#include "gmd_kernels.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace gmd {

#ifdef GMD_HAS_GPU

void run_nemd_gpu(gmd_engine_handle_t handle,
                  const gmd_nemd_desc_t* desc,
                  double* out_bin_centers_ang,
                  double* out_bin_temp_k,
                  double* out_bin_counts,
                  double* out_flux_times_ps,
                  double* out_e_hot_ev,
                  double* out_e_cold_ev,
                  int64_t max_samples,
                  gmd_nemd_result_t* out_result) {
  gmd::dev::set_device(handle->device_id, "nemd.run");
  const int32_t ax = std::clamp(desc->axis, 0, 2);
  const int32_t geom = (desc->geometry == GMD_NEMD_FIXED_ENDS) ? GMD_NEMD_FIXED_ENDS
                                                               : GMD_NEMD_SYMMETRIC_PERIODIC;
  const int32_t n_bins = std::max<int32_t>(4, desc->n_bins);
  const double bath_w = (desc->bath_width_frac > 0.0) ? desc->bath_width_frac : 0.10;
  const double fix_w =
      (geom == GMD_NEMD_FIXED_ENDS && desc->fix_width_frac > 0.0) ? desc->fix_width_frac : 0.0;
  const double dt_fs = (desc->dt_fs > 0.0) ? desc->dt_fs : 0.5;
  const double dt_ps = dt_fs * 1e-3;
  const double tau_fs = (desc->tau_fs > 0.0) ? desc->tau_fs : 50.0;
  const int64_t sample_every = std::max<int64_t>(1, desc->sample_every);
  const int64_t check_every = std::max<int64_t>(1, desc->check_every > 0 ? desc->check_every : 5);
  const uint64_t seed = (desc->seed != 0) ? desc->seed : 12345ULL;

  // Assign initial static slab roles & snapshot reference positions on host.
  std::vector<double> h_x0(static_cast<size_t>(handle->nlocal) * 3);
  gmd::dev::copy_d2h_sync(h_x0.data(), handle->d_x, h_x0.size(), "nemd.x0");
  std::vector<int32_t> h_role(handle->nlocal, 0);
  std::vector<double> h_inv_m_nemd(handle->nlocal);
  for (int32_t i = 0; i < handle->nlocal; ++i) {
    double u = (h_x0[3 * i + ax] - handle->lo[ax]) / handle->box[ax];
    u -= std::floor(u);
    if (u >= 1.0) u -= 1.0;
    if (geom == GMD_NEMD_FIXED_ENDS) {
      if (u < fix_w || u >= 1.0 - fix_w)
        h_role[i] = 3;
      else if (u < fix_w + bath_w)
        h_role[i] = 1;
      else if (u >= 1.0 - fix_w - bath_w)
        h_role[i] = 2;
    } else {
      if (std::fabs(u - 0.25) < 0.5 * bath_w)
        h_role[i] = 1;
      else if (std::fabs(u - 0.75) < 0.5 * bath_w)
        h_role[i] = 2;
    }
    h_inv_m_nemd[i] =
        (h_role[i] == 3 || handle->h_mass[i] <= 0.0) ? 0.0 : (1.0 / handle->h_mass[i]);
  }

  // Save/override d_inv_mass if fixed end walls are active.
  std::vector<double> h_inv_m_orig(handle->nlocal);
  gmd::dev::copy_d2h_sync(h_inv_m_orig.data(), handle->d_inv_mass, h_inv_m_orig.size(),
                          "nemd.save_inv_m");
  if (geom == GMD_NEMD_FIXED_ENDS) {
    gmd::dev::copy_h2d_sync(handle->d_inv_mass, h_inv_m_nemd.data(), h_inv_m_nemd.size(),
                            "nemd.set_inv_m");
  }

  int32_t* d_role = nullptr;
  double* d_x_ref = nullptr;
  double* d_work2 = nullptr;
  double* d_bin_ke = nullptr;
  double* d_bin_cnt = nullptr;
  double* h_work2 = nullptr;

  auto cleanup_nemd = [&]() {
    if (geom == GMD_NEMD_FIXED_ENDS) {
      gmd::dev::copy_h2d_nothrow(handle->d_inv_mass, h_inv_m_orig.data(), h_inv_m_orig.size());
    }
    gmd::dev::free_dev_all(d_role, d_x_ref, d_work2, d_bin_ke, d_bin_cnt);
    gmd::dev::free_pinned(h_work2);
  };

  try {
    gmd::upload_dev(d_role, h_role.data(), static_cast<size_t>(handle->nlocal));
    gmd::upload_dev(d_x_ref, h_x0.data(), h_x0.size());
    gmd::alloc_dev(d_work2, 2);
    gmd::alloc_dev(d_bin_ke, static_cast<size_t>(n_bins));
    gmd::alloc_dev(d_bin_cnt, static_cast<size_t>(n_bins));
    gmd::alloc_host(h_work2, 2);
    gmd::dev::zero_async(d_work2, 2, handle->stream, "nemd.zero_work2");
    gmd::dev::zero_async(d_bin_ke, static_cast<size_t>(n_bins), handle->stream, "nemd.zero_bin_ke");
    gmd::dev::zero_async(d_bin_cnt, static_cast<size_t>(n_bins), handle->stream,
                         "nemd.zero_bin_cnt");

    // Initial force evaluation
    handle->rebuild_neighbors();
    gmd::dev::zero_async(handle->d_f, static_cast<size_t>(handle->nall) * 3, handle->stream,
                         "nemd.init_zero_f");
    handle->evaluate_potential(/*ago=*/0, /*need_e=*/false, /*need_v=*/false, nullptr, nullptr);

    const double c1 = std::exp(-dt_fs / tau_fs);
    const double c2_hot =
        std::sqrt(std::max(0.0, 1.0 - c1 * c1) * gmd::kBoltzEv * desc->temp_hot_k / gmd::kMvv2e);
    const double c2_cold =
        std::sqrt(std::max(0.0, 1.0 - c1 * c1) * gmd::kBoltzEv * desc->temp_cold_k / gmd::kMvv2e);
    const double half_dt_ftm2v = 0.5 * dt_ps * gmd::kFtm2v;
    const double half_skin_sq = (0.5 * handle->skin) * (0.5 * handle->skin);
    const int blk_n = (handle->nlocal + 255) / 256;

    // Zero fixed-wall initial velocities before starting dynamics.
    GMD_CUDA_TRY(gmd::compiled_aux::launch_nemd_langevin_bath(
        handle->nlocal, ax, desc->dynamic_slabs, geom, handle->lo[ax], handle->box[ax], bath_w,
        fix_w, seed, 1.0, 0.0, 0.0, d_role, handle->d_x, handle->d_mass, handle->d_inv_mass,
        handle->d_v, d_work2, static_cast<uint32_t>(blk_n), 256u, 0, handle->stream));
    gmd::dev::zero_async(d_work2, 2, handle->stream, "nemd.zero_work2");

    int32_t ago = 0;
    int64_t rebuilds = 0;
    int64_t n_rec = 0;
    int64_t n_bin_frames = 0;
    std::vector<double> ts_t, ts_eh, ts_ec;

    const gmd::ProgressReporter prog = gmd::ProgressReporter::from_nemd(*desc);
    auto t_warmup_start = std::chrono::steady_clock::now();
    auto t_prod_start = t_warmup_start;
    const int64_t total_steps = desc->warmup_steps + desc->production_steps;

    for (int64_t step = 1; step <= total_steps; ++step) {
      if (step == desc->warmup_steps + 1) {
        gmd::dev::zero_async(d_work2, 2, handle->stream, "nemd.zero_work2");
        gmd::dev::zero_async(d_bin_ke, static_cast<size_t>(n_bins), handle->stream,
                             "nemd.zero_bin_ke");
        gmd::dev::zero_async(d_bin_cnt, static_cast<size_t>(n_bins), handle->stream,
                             "nemd.zero_bin_cnt");
        gmd::dev::sync_stream(handle->stream, "nemd.warmup_sync");
        rebuilds = 0;
        t_prod_start = std::chrono::steady_clock::now();
      }

      GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half1(
          handle->nlocal, dt_ps, half_dt_ftm2v, half_skin_sq, nullptr, handle->d_inv_mass,
          handle->d_f, handle->d_x_hold, handle->d_x, handle->d_v, nullptr, handle->d_need_rebuild,
          nullptr, handle->stream));

      bool do_rebuild = false;
      if (handle->skin <= 0.0) {
        do_rebuild = true;
      } else if (step % check_every == 0) {
        gmd::dev::copy_d2h_async(handle->h_need_rebuild, handle->d_need_rebuild, 1, handle->stream,
                                 "nemd.skin");
        gmd::dev::sync_stream(handle->stream, "nemd.skin_sync");
        do_rebuild = (*handle->h_need_rebuild != 0);
      }

      if (do_rebuild) {
        handle->rebuild_neighbors();
        gmd::dev::zero_async(handle->d_f, static_cast<size_t>(handle->nall) * 3, handle->stream,
                             "nemd.rb_zero_f");
        ago = 0;
        ++rebuilds;
      } else {
        handle->sync_vsites_and_ghosts_before_eval();
        ++ago;
      }

      handle->evaluate_potential(ago, /*need_e=*/false, /*need_v=*/false, nullptr, nullptr);

      GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2(
          handle->nlocal, half_dt_ftm2v, handle->d_inv_mass, handle->d_f, handle->d_v,
          handle->stream));

      GMD_CUDA_TRY(gmd::compiled_aux::launch_nemd_langevin_bath(
          handle->nlocal, ax, desc->dynamic_slabs, geom, handle->lo[ax], handle->box[ax], bath_w,
          fix_w, seed ^ (static_cast<uint64_t>(step) * 0x517cc1b727220a95ULL), c1, c2_hot, c2_cold,
          d_role, handle->d_x, handle->d_mass, handle->d_inv_mass, handle->d_v, d_work2,
          static_cast<uint32_t>(blk_n), 256u, 0, handle->stream));

      if (step > desc->warmup_steps) {
        const int64_t pstep = step - desc->warmup_steps;
        if (pstep % sample_every == 0) {
          GMD_CUDA_TRY(gmd::compiled_aux::launch_nemd_bin_profile(
              handle->nlocal, ax, n_bins, desc->dynamic_slabs ? 0 : 1, handle->lo[ax],
              handle->box[ax], d_role, desc->dynamic_slabs ? handle->d_x : d_x_ref, handle->d_mass,
              handle->d_v, d_bin_ke, d_bin_cnt, static_cast<uint32_t>(blk_n), 256u, 0,
              handle->stream));
          ++n_bin_frames;

          gmd::dev::copy_d2h_async(h_work2, d_work2, 2, handle->stream, "nemd.work2");
          gmd::dev::sync_stream(handle->stream, "nemd.work2_sync");
          const double t_now_ps = static_cast<double>(pstep) * dt_ps;
          ts_t.push_back(t_now_ps);
          ts_eh.push_back(h_work2[0]);
          ts_ec.push_back(h_work2[1]);
          if (n_rec < max_samples) {
            if (out_flux_times_ps) out_flux_times_ps[n_rec] = t_now_ps;
            if (out_e_hot_ev) out_e_hot_ev[n_rec] = h_work2[0];
            if (out_e_cold_ev) out_e_cold_ev[n_rec] = h_work2[1];
            ++n_rec;
          }
        }
      }

      if (prog.enabled()) {
        const bool in_prod = (step > desc->warmup_steps);
        const int64_t st_cur = in_prod ? (step - desc->warmup_steps) : step;
        const int64_t st_tot = in_prod ? desc->production_steps : desc->warmup_steps;
        if (prog.should_report(st_cur, st_tot)) {
          gmd::dev::sync_stream(handle->stream, "nemd.prog_sync");
          const auto now = std::chrono::steady_clock::now();
          const double elapsed_s =
              std::chrono::duration<double>(now - (in_prod ? t_prod_start : t_warmup_start))
                  .count();
          prog.emit(in_prod ? "production" : "warmup", st_cur, st_tot, elapsed_s, dt_fs);
        }
      }
    }

    gmd::dev::sync_stream(handle->stream, "nemd.final_sync");
    const double wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prod_start).count();

    std::vector<double> h_bin_ke(n_bins), h_bin_cnt(n_bins);
    gmd::dev::copy_d2h_sync(h_bin_ke.data(), d_bin_ke, static_cast<size_t>(n_bins), "nemd.bin_ke");
    gmd::dev::copy_d2h_sync(h_bin_cnt.data(), d_bin_cnt, static_cast<size_t>(n_bins),
                            "nemd.bin_cnt");

    const double dz = handle->box[ax] / static_cast<double>(n_bins);
    for (int32_t b = 0; b < n_bins; ++b) {
      out_bin_centers_ang[b] = handle->lo[ax] + (static_cast<double>(b) + 0.5) * dz;
      out_bin_counts[b] =
          (n_bin_frames > 0) ? (h_bin_cnt[b] / static_cast<double>(n_bin_frames)) : 0.0;
      out_bin_temp_k[b] =
          (h_bin_cnt[b] > 0.0) ? (2.0 * h_bin_ke[b] / (3.0 * h_bin_cnt[b] * gmd::kBoltzEv)) : 0.0;
    }

    // OLS linear slope fit for dE_hot/dt and dE_cold/dt over the steady-state tail.
    auto ols_slope = [](const std::vector<double>& x, const std::vector<double>& y, size_t i0,
                        size_t i1) -> double {
      if (i1 <= i0 + 1) return 0.0;
      double mx = 0.0, my = 0.0;
      const double n = static_cast<double>(i1 - i0);
      for (size_t i = i0; i < i1; ++i) {
        mx += x[i];
        my += y[i];
      }
      mx /= n;
      my /= n;
      double num = 0.0, den = 0.0;
      for (size_t i = i0; i < i1; ++i) {
        num += (x[i] - mx) * (y[i] - my);
        den += (x[i] - mx) * (x[i] - mx);
      }
      return (den > 1e-30) ? (num / den) : 0.0;
    };

    const size_t n_ts = ts_t.size();
    const size_t fit_i0 = n_ts / 4;
    double rate_hot = ols_slope(ts_t, ts_eh, fit_i0, n_ts);
    double rate_cold = ols_slope(ts_t, ts_ec, fit_i0, n_ts);
    if (n_ts == 1 && ts_t[0] > 0.0) {
      rate_hot = ts_eh[0] / ts_t[0];
      rate_cold = ts_ec[0] / ts_t[0];
    }
    const double q_rate_ev_ps = 0.5 * (rate_hot - rate_cold);
    const double imbalance = (std::fabs(q_rate_ev_ps) > 1e-15)
                                 ? (std::fabs(rate_hot + rate_cold) / std::fabs(q_rate_ev_ps))
                                 : 0.0;

    const int ax1 = (ax + 1) % 3, ax2 = (ax + 2) % 3;
    const double area_ang2 = handle->box[ax1] * handle->box[ax2];
    const double path_factor = (geom == GMD_NEMD_SYMMETRIC_PERIODIC) ? 2.0 : 1.0;
    const double jq_ev_ps_ang2 = q_rate_ev_ps / (path_factor * area_ang2);
    // 1 eV / (ps * A^2) = 1.602176634e-19 J / (1e-12 s * 1e-20 m^2) = 1.602176634e13 W/m^2
    const double jq_w_m2 = jq_ev_ps_ang2 * 1.602176634e13;

    // Fit interior linear temperature gradient |dT/dz| excluding bath & boundary bins.
    double grad_t = 0.0;
    if (geom == GMD_NEMD_FIXED_ENDS) {
      std::vector<double> zx, ty;
      const double u_lo = fix_w + bath_w + 0.04;
      const double u_hi = 1.0 - fix_w - bath_w - 0.04;
      for (int32_t b = 0; b < n_bins; ++b) {
        const double ub = (static_cast<double>(b) + 0.5) / static_cast<double>(n_bins);
        if (ub >= u_lo && ub <= u_hi && out_bin_counts[b] > 0.0) {
          zx.push_back(out_bin_centers_ang[b]);
          ty.push_back(out_bin_temp_k[b]);
        }
      }
      grad_t = std::fabs(ols_slope(zx, ty, 0, zx.size()));
    } else {
      std::vector<double> zx1, ty1, zx2, ty2;
      const double pad = 0.5 * bath_w + 0.03;
      for (int32_t b = 0; b < n_bins; ++b) {
        const double ub = (static_cast<double>(b) + 0.5) / static_cast<double>(n_bins);
        if (out_bin_counts[b] <= 0.0) continue;
        if (ub >= 0.25 + pad && ub <= 0.75 - pad) {
          zx1.push_back(out_bin_centers_ang[b]);
          ty1.push_back(out_bin_temp_k[b]);
        } else if (ub >= 0.75 + pad || ub <= 0.25 - pad) {
          double z_unwrap = out_bin_centers_ang[b];
          if (ub <= 0.25 - pad) z_unwrap += handle->box[ax];
          zx2.push_back(z_unwrap);
          ty2.push_back(out_bin_temp_k[b]);
        }
      }
      const double g1 = std::fabs(ols_slope(zx1, ty1, 0, zx1.size()));
      const double g2 = std::fabs(ols_slope(zx2, ty2, 0, zx2.size()));
      if (g1 > 0.0 && g2 > 0.0)
        grad_t = 0.5 * (g1 + g2);
      else
        grad_t = std::max(g1, g2);
    }

    const double kappa_w_mk = (grad_t > 1e-12) ? ((jq_ev_ps_ang2 / grad_t) * 1602.176634) : 0.0;
    const double ns_day =
        (wall_s > 0.0 && desc->production_steps > 0)
            ? (static_cast<double>(desc->production_steps) * dt_fs * 1e-6 * 86400.0 / wall_s)
            : 0.0;

    if (desc->verbose) {
      std::printf(
          "[gmd:thermal_nemd] kappa = %.4f W/(m*K) | J_q = %.4e W/m^2 | |dT/dz| = %.5f K/A | "
          "imbalance = %.3f | %.3f ns/day\n",
          kappa_w_mk, jq_w_m2, grad_t, imbalance, ns_day);
      std::fflush(stdout);
    }

    if (out_result) {
      gmd_nemd_result_t r{};
      r.n_samples_recorded = static_cast<int64_t>(ts_t.size());
      r.rebuilds = rebuilds;
      r.wall_seconds = wall_s;
      r.ns_per_day = ns_day;
      r.heat_rate_ev_ps = q_rate_ev_ps;
      r.energy_imbalance_ratio = imbalance;
      r.heat_flux_w_m2 = jq_w_m2;
      r.grad_temp_k_ang = grad_t;
      r.kappa_w_mk = kappa_w_mk;
      *out_result = r;
    }
    cleanup_nemd();
  } catch (...) {
    cleanup_nemd();
    throw;
  }
}

void run_cv_stage_gpu(gmd_engine_handle_t handle,
                      const gmd_cv_stage_desc_t* desc,
                      double* out_cv_values,
                      double* out_target_values,
                      double* out_work_ev,
                      int64_t max_samples,
                      gmd_cv_stage_result_t* out_result) {
  const int32_t cv_kind = std::clamp(desc->cv_kind, 0, 2);
  const int n_req = (cv_kind == 0) ? 2 : ((cv_kind == 1) ? 3 : 4);
  for (int k = 0; k < n_req; ++k) {
    if (desc->atoms[k] < 0 || desc->atoms[k] >= handle->nlocal) {
      throw std::runtime_error("CV atom index out of range");
    }
  }

  const std::string ens =
      gmd::fmt_detail::to_lower(desc->ensemble ? desc->ensemble : "nvt_langevin");
  const bool use_csvr = (ens == "csvr" || ens == "nvt_csvr" || ens == "nvt");
  const bool use_langevin = (ens == "langevin" || ens == "nvt_langevin");
  const double dt_fs = (desc->dt_fs > 0.0) ? desc->dt_fs : 0.5;
  const double dt_ps = dt_fs * 1e-3;
  const double temp_k = (desc->temp_k >= 0.0) ? desc->temp_k : 300.0;
  const double tau_fs = (desc->tau_fs > 0.0) ? desc->tau_fs : 100.0;
  const int64_t sample_every = std::max<int64_t>(1, desc->sample_every);
  const int64_t check_every = std::max<int64_t>(1, desc->check_every > 0 ? desc->check_every : 5);
  const uint64_t seed = (desc->seed != 0) ? desc->seed : 12345ULL;
  const int64_t ndof = std::max<int64_t>(1, 3LL * handle->nlocal - 3LL);

  const int64_t exp_samples =
      (desc->production_steps > 0) ? (desc->production_steps / sample_every) : 0;
  const int64_t alloc_samples = std::max<int64_t>(1, std::min(max_samples, exp_samples));

  double* d_cum_work = nullptr;
  double* d_cv_buf = nullptr;
  double* d_tgt_buf = nullptr;
  double* d_wrk_buf = nullptr;
  auto cleanup_cv = [&]() { gmd::dev::free_dev_all(d_cum_work, d_cv_buf, d_tgt_buf, d_wrk_buf); };

  try {
    gmd::dev::alloc_dev(d_cum_work, 1, "cv.cum_work");
    gmd::dev::alloc_dev(d_cv_buf, static_cast<size_t>(alloc_samples), "cv.cv_buf");
    gmd::dev::alloc_dev(d_tgt_buf, static_cast<size_t>(alloc_samples), "cv.tgt_buf");
    gmd::dev::alloc_dev(d_wrk_buf, static_cast<size_t>(alloc_samples), "cv.wrk_buf");
    gmd::dev::zero_async(d_cum_work, 1, handle->stream, "cv.zero_work");

    // Initial force + CV bias at target_start
    handle->rebuild_neighbors();
    gmd::dev::zero_async(handle->d_f, static_cast<size_t>(handle->nall) * 3, handle->stream,
                         "cv.init_zero_f");
    handle->evaluate_potential(/*ago=*/0, /*need_e=*/false, /*need_v=*/false, nullptr, nullptr);
    GMD_CUDA_TRY(gmd::compiled_aux::launch_cv_harmonic_bias(
        cv_kind, desc->atoms[0], desc->atoms[1], desc->atoms[2], desc->atoms[3],
        GMD_CELL_ARGS(handle->cell), desc->k_spring, desc->target_start, 0.0, -1, handle->d_x,
        handle->d_f, d_cum_work, nullptr, nullptr, nullptr, 1u, 1u, 0, handle->stream));

    std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
    const double half_dt_ftm2v = 0.5 * dt_ps * gmd::kFtm2v;
    const double half_skin_sq = (0.5 * handle->skin) * (0.5 * handle->skin);
    const double dt_over_tau = (tau_fs > 0.0) ? (dt_fs / tau_fs) : 0.0;
    const double lang_c1 = use_langevin ? std::exp(-dt_over_tau) : 1.0;
    const double lang_c2_base =
        use_langevin ? std::sqrt(std::max(0.0, 1.0 - lang_c1 * lang_c1) * gmd::kBoltzEv * temp_k /
                                 gmd::kMvv2e)
                     : 0.0;
    const double target_ke = 0.5 * static_cast<double>(ndof) * gmd::kBoltzEv * temp_k;

    const double d_target_per_prod_step =
        (desc->production_steps > 0)
            ? ((desc->target_end - desc->target_start) /
               static_cast<double>(desc->production_steps))
            : 0.0;

    int32_t ago = 0;
    int64_t rebuilds = 0;
    int32_t rec_idx = 0;
    auto t_prod_start = std::chrono::steady_clock::now();
    const int64_t total_steps = desc->warmup_steps + desc->production_steps;

    for (int64_t step = 1; step <= total_steps; ++step) {
      if (step == desc->warmup_steps + 1) {
        gmd::dev::zero_async(d_cum_work, 1, handle->stream, "cv.zero_work");
        gmd::dev::sync_stream(handle->stream, "cv.warmup_sync");
        rebuilds = 0;
        t_prod_start = std::chrono::steady_clock::now();
      }

      GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half1(
          handle->nlocal, dt_ps, half_dt_ftm2v, half_skin_sq, nullptr, handle->d_inv_mass,
          handle->d_f, handle->d_x_hold, handle->d_x, handle->d_v, nullptr, handle->d_need_rebuild,
          nullptr, handle->stream));

      bool do_rebuild = false;
      if (handle->skin <= 0.0) {
        do_rebuild = true;
      } else if (step % check_every == 0) {
        gmd::dev::copy_d2h_async(handle->h_need_rebuild, handle->d_need_rebuild, 1, handle->stream,
                                 "cv.skin");
        gmd::dev::sync_stream(handle->stream, "cv.skin_sync");
        do_rebuild = (*handle->h_need_rebuild != 0);
      }

      if (do_rebuild) {
        handle->rebuild_neighbors();
        gmd::dev::zero_async(handle->d_f, static_cast<size_t>(handle->nall) * 3, handle->stream,
                             "cv.rb_zero_f");
        ago = 0;
        ++rebuilds;
      } else {
        handle->sync_vsites_and_ghosts_before_eval();
        ++ago;
      }

      handle->evaluate_potential(ago, /*need_e=*/false, /*need_v=*/false, nullptr, nullptr);

      // Apply GPU CV harmonic bias & record trajectory samples asynchronously on GPU.
      const bool in_prod = (step > desc->warmup_steps);
      const int64_t pstep = in_prod ? (step - desc->warmup_steps) : 0;
      const double tgt_now =
          in_prod ? (desc->target_start + static_cast<double>(pstep) * d_target_per_prod_step)
                  : desc->target_start;
      const double d_tgt = in_prod ? d_target_per_prod_step : 0.0;
      int32_t slot = -1;
      if (in_prod && (pstep % sample_every == 0) && rec_idx < alloc_samples && max_samples > 0) {
        slot = rec_idx++;
      }

      GMD_CUDA_TRY(gmd::compiled_aux::launch_cv_harmonic_bias(
          cv_kind, desc->atoms[0], desc->atoms[1], desc->atoms[2], desc->atoms[3],
          GMD_CELL_ARGS(handle->cell), desc->k_spring, tgt_now, d_tgt, slot, handle->d_x,
          handle->d_f, d_cum_work, d_cv_buf, d_tgt_buf, d_wrk_buf, 1u, 1u, 0, handle->stream));

      GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2(
          handle->nlocal, half_dt_ftm2v, handle->d_inv_mass, handle->d_f, handle->d_v,
          handle->stream));

      if (use_langevin) {
        GMD_CUDA_TRY(gmd::compiled_loops::launch_langevin(
            handle->nlocal, lang_c1, lang_c2_base,
            seed ^ (static_cast<uint64_t>(step) * 0x517cc1b727220a95ULL), nullptr,
            handle->d_inv_mass, handle->d_v, handle->stream));
      } else if (use_csvr) {
        const double ke_now = handle->compute_ke_sync();
        const double alpha = gmd::bussi_csvr_alpha(ke_now, target_ke, ndof, dt_over_tau, rng);
        GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_velocities(
            handle->nlocal, alpha, nullptr, handle->d_v, handle->stream));
      }
    }

    gmd::dev::sync_stream(handle->stream, "cv.final_sync");
    const double wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prod_start).count();

    double h_total_work = 0.0;
    gmd::dev::copy_d2h_sync(&h_total_work, d_cum_work, 1, "cv.total_work");

    double mean_cv = 0.0;
    if (rec_idx > 0) {
      std::vector<double> tmp_cv(rec_idx);
      gmd::dev::copy_d2h_sync(tmp_cv.data(), d_cv_buf, static_cast<size_t>(rec_idx), "cv.vals");
      for (int32_t k = 0; k < rec_idx; ++k) mean_cv += tmp_cv[k];
      mean_cv /= static_cast<double>(rec_idx);
      if (out_cv_values) std::memcpy(out_cv_values, tmp_cv.data(), rec_idx * sizeof(double));
      if (out_target_values) {
        gmd::dev::copy_d2h_sync(out_target_values, d_tgt_buf, static_cast<size_t>(rec_idx),
                                "cv.tgts");
      }
      if (out_work_ev) {
        gmd::dev::copy_d2h_sync(out_work_ev, d_wrk_buf, static_cast<size_t>(rec_idx), "cv.wrks");
      }
    }

    if (out_result) {
      gmd_cv_stage_result_t r{};
      r.n_samples_recorded = rec_idx;
      r.rebuilds = rebuilds;
      r.wall_seconds = wall_s;
      r.ns_per_day =
          (wall_s > 0.0 && desc->production_steps > 0)
              ? (static_cast<double>(desc->production_steps) * dt_fs * 1e-6 * 86400.0 / wall_s)
              : 0.0;
      r.mean_cv = mean_cv;
      r.total_work_ev = h_total_work;
      *out_result = r;
    }
    cleanup_cv();
  } catch (...) {
    cleanup_cv();
    throw;
  }
}

#endif  // GMD_HAS_GPU

int32_t run_enhanced_dist_impl(gmd_engine_handle_t handle,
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
  if (!handle || !desc) return 1;
  try {
    const std::string ens =
        gmd::fmt_detail::to_lower(desc->ensemble ? desc->ensemble : "nvt_langevin");
    const bool use_csvr = (ens == "csvr" || ens == "nvt_csvr" || ens == "nvt");
    const bool use_langevin = (ens == "langevin" || ens == "nvt_langevin");
    const double dt_fs = (desc->dt_fs > 0.0) ? desc->dt_fs : 0.5;
    const double dt_ps = dt_fs * 1e-3;
    const double temp_k = (desc->temp_k >= 0.0) ? desc->temp_k : 300.0;
    const double tau_fs = (desc->tau_fs > 0.0) ? desc->tau_fs : 100.0;
    const int64_t sample_every = std::max<int64_t>(1, desc->sample_every);
    const int64_t check_every =
        std::max<int64_t>(1, desc->check_every > 0 ? desc->check_every : 5);
    const int32_t walker_rank = (walker_comm && walker_comm->impl) ? walker_comm->impl->rank() : 0;
    const uint64_t seed = ((desc->seed != 0) ? desc->seed : 12345ULL) +
                          static_cast<uint64_t>(walker_rank) * 104729ULL;

    const bool is_cpu = (handle->cpu_eng != nullptr);
    const int32_t n = handle->nlocal;
    const int64_t ndof =
        is_cpu ? handle->cpu_eng->constrained_ndof()
#ifdef GMD_HAS_GPU
               : handle->constrained_ndof();
#else
               : std::max<int64_t>(1, 3LL * std::max<int32_t>(1, n - handle->n_vsites) - 3LL);
#endif

    gmd::EnhancedSamplingWorkspace ws;
    if (walker_comm && walker_comm->impl) ws.walker_comm = walker_comm->impl;
    ws.init(n, temp_k, *desc);
    const int32_t n_act = static_cast<int32_t>(ws.active_atoms.size());

    std::unique_ptr<gmd::TrajectoryWriter> traj;
    if (walker_rank == 0 && desc->traj_path && desc->traj_path[0] && desc->traj_every > 0) {
      traj = std::make_unique<gmd::TrajectoryWriter>(desc->traj_path, n, dt_fs, false);
    }

#ifdef GMD_HAS_GPU
    int32_t* d_act_idx = nullptr;
    double* d_act_f = nullptr;
    auto cleanup_enh = [&]() { gmd::dev::free_dev_all(d_act_idx, d_act_f); };
#else
    auto cleanup_enh = [&]() {};
    if (!is_cpu) {
      throw std::runtime_error(kNoCudaBuildMsg);
    }
#endif

    try {
#ifdef GMD_HAS_GPU
      if (!is_cpu) {
        gmd::dev::set_device(handle->device_id, "enh.run");
        if (n_act > 0) {
          gmd::dev::alloc_dev(d_act_idx, static_cast<size_t>(n_act), "enh.act_idx");
          gmd::dev::alloc_dev(d_act_f, static_cast<size_t>(n_act) * 3, "enh.act_f");
          gmd::dev::copy_h2d_async(d_act_idx, ws.active_atoms.data(), static_cast<size_t>(n_act),
                                   handle->stream, "enh.act_idx");
        }
      }

      std::vector<double> hx(static_cast<size_t>(n) * 3, 0.0);
      std::vector<double> hf_sys(static_cast<size_t>(n) * 3, 0.0);
      std::vector<double> h_act_f(static_cast<size_t>(std::max(1, n_act)) * 3, 0.0);
#endif

      auto eval_potential_and_bias = [&](int32_t ago, int64_t step, bool in_prod, int64_t pstep,
                                         bool want_pe, double& out_pe, double& out_vbias) {
        (void)ago;
        const bool need_e = want_pe || ws.need_potential_energy_every_step;
        double pe_val = 0.0;
        const gmd::GmdBox& active_cell = is_cpu ? handle->cpu_eng->cell : handle->cell;
        const double* mass_ptr = is_cpu ? handle->cpu_eng->mass.data() : handle->h_mass.data();

        if (is_cpu) {
          handle->cpu_eng->evaluate(need_e, false, pe_val, nullptr);
          double v_bias = 0.0, f_scale = 1.0;
          ws.evaluate_step(step, in_prod, pstep, desc->production_steps, pe_val,
                           handle->cpu_eng->x.data(),
                           ws.has_abf ? handle->cpu_eng->f.data() : nullptr, mass_ptr, active_cell,
                           v_bias, f_scale);
          if (f_scale != 1.0) {
            for (double& fk : handle->cpu_eng->f) fk *= f_scale;
          }
          for (int32_t ia : ws.active_atoms) {
            handle->cpu_eng->f[3 * ia + 0] += ws.total_bias_f_3n[3 * ia + 0];
            handle->cpu_eng->f[3 * ia + 1] += ws.total_bias_f_3n[3 * ia + 1];
            handle->cpu_eng->f[3 * ia + 2] += ws.total_bias_f_3n[3 * ia + 2];
          }
          if (handle->cpu_eng->n_vsites > 0 && (f_scale != 1.0 || n_act > 0)) {
            handle->cpu_eng->redistribute_virtual_site_forces(nullptr);
          }
          out_pe = pe_val;
          out_vbias = v_bias;
        }
#ifdef GMD_HAS_GPU
        else {
          handle->evaluate_potential(ago, need_e, false, need_e ? &pe_val : nullptr, nullptr);
          if (n_act > 0) {
            gmd::dev::copy_d2h_async(hx.data(), handle->d_x, hx.size(), handle->stream, "enh.x");
            if (ws.has_abf && in_prod) {
              gmd::dev::copy_d2h_async(hf_sys.data(), handle->d_f, hf_sys.size(), handle->stream,
                                       "enh.f");
            }
            gmd::dev::sync_stream(handle->stream, "enh.eval_sync");
          }
          double v_bias = 0.0, f_scale = 1.0;
          ws.evaluate_step(step, in_prod, pstep, desc->production_steps, pe_val, hx.data(),
                           (ws.has_abf && in_prod) ? hf_sys.data() : nullptr, mass_ptr, active_cell,
                           v_bias, f_scale);
          if (n_act > 0 || f_scale != 1.0) {
            for (int32_t k = 0; k < n_act; ++k) {
              const int32_t ia = ws.active_atoms[k];
              h_act_f[3 * k + 0] = ws.total_bias_f_3n[3 * ia + 0];
              h_act_f[3 * k + 1] = ws.total_bias_f_3n[3 * ia + 1];
              h_act_f[3 * k + 2] = ws.total_bias_f_3n[3 * ia + 2];
            }
            if (n_act > 0) {
              gmd::dev::copy_h2d_async(d_act_f, h_act_f.data(), static_cast<size_t>(n_act) * 3,
                                       handle->stream, "enh.act_f");
            }
            if (f_scale != 1.0 && n > 0) {
              GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_velocities(n, f_scale, nullptr,
                                                                        handle->d_f, handle->stream));
            }
            if (n_act > 0) {
              GMD_CUDA_TRY(gmd::compiled_ops::launch_scatter_add_vec3_atomic(
                  n_act, 1.0, d_act_idx, d_act_f, handle->d_f,
                  static_cast<uint32_t>((n_act + 255) / 256), 256u, 0, handle->stream));
            }
          }
          out_pe = pe_val;
          out_vbias = v_bias;
        }
#endif
      };

      // Initial constraint projection + neighbor build + step-0 force & bias evaluation
      if (is_cpu) {
        handle->cpu_eng->project_initial_positions();
        handle->cpu_eng->rebuild_neighbors();
      }
#ifdef GMD_HAS_GPU
      else {
        handle->project_initial_positions();
        handle->rebuild_neighbors();
        gmd::dev::zero_async(handle->d_f, static_cast<size_t>(handle->nall) * 3, handle->stream,
                             "enh.init_zero_f");
      }
#endif
      double pe_now = 0.0, vbias_now = 0.0;
      eval_potential_and_bias(/*ago=*/0, /*step=*/0, /*in_prod=*/false, /*pstep=*/0,
                              /*want_pe=*/true, pe_now, vbias_now);

      std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
      const double half_dt_ftm2v = 0.5 * dt_ps * gmd::kFtm2v;
#ifdef GMD_HAS_GPU
      const double skin_val = is_cpu ? handle->cpu_eng->skin : handle->skin;
      const double half_skin_sq = (0.5 * skin_val) * (0.5 * skin_val);
      const int blk_n = (n + 255) / 256;
      int32_t ago = 0;
#endif
      const double dt_over_tau = (tau_fs > 0.0) ? (dt_fs / tau_fs) : 0.0;
      const double lang_c1 = use_langevin ? std::exp(-dt_over_tau) : 1.0;
      const double lang_c2_base =
          use_langevin
              ? std::sqrt(std::max(0.0, 1.0 - lang_c1 * lang_c1) * gmd::kBoltzEv * temp_k /
                          gmd::kMvv2e)
              : 0.0;
      const double target_ke = 0.5 * static_cast<double>(ndof) * gmd::kBoltzEv * temp_k;

      int64_t rebuilds = 0;
      int64_t n_rec = 0;
      double bias_sum = 0.0;
      const int64_t total_steps = desc->warmup_steps + desc->production_steps;
      auto t_prod_start = std::chrono::steady_clock::now();

      for (int64_t step = 1; step <= total_steps; ++step) {
        if (step == desc->warmup_steps + 1) {
          ws.cumulative_work_ev = 0.0;
#ifdef GMD_HAS_GPU
          if (!is_cpu) gmd::dev::sync_stream(handle->stream, "enh.warmup_sync");
#endif
          rebuilds = 0;
          t_prod_start = std::chrono::steady_clock::now();
        }
        const bool in_prod = (step > desc->warmup_steps);
        const int64_t pstep = in_prod ? (step - desc->warmup_steps) : 0;
        const bool do_sample = in_prod && (pstep % sample_every == 0);
        const bool do_traj = (traj != nullptr) && in_prod && (pstep % desc->traj_every == 0);

        if (is_cpu) {
          auto& ce = *handle->cpu_eng;
          const bool has_cons = ce.has_constraints();
          if (has_cons) ce.x_prev = ce.x;
#pragma omp parallel for num_threads(ce.num_threads) schedule(static)
          for (int32_t i = 0; i < n; ++i) {
            const double im = ce.inv_mass[i];
            if (im <= 0.0) continue;
            ce.v[3 * i + 0] += half_dt_ftm2v * im * ce.f[3 * i + 0];
            ce.v[3 * i + 1] += half_dt_ftm2v * im * ce.f[3 * i + 1];
            ce.v[3 * i + 2] += half_dt_ftm2v * im * ce.f[3 * i + 2];
            ce.x[3 * i + 0] += dt_ps * ce.v[3 * i + 0];
            ce.x[3 * i + 1] += dt_ps * ce.v[3 * i + 1];
            ce.x[3 * i + 2] += dt_ps * ce.v[3 * i + 2];
          }
          if (has_cons) ce.apply_position_constraints(/*update_vel=*/true, dt_ps, /*need_v=*/false);
          if ((ce.skin <= 0.0) || (step % check_every == 0 && ce.check_need_rebuild())) {
            ce.rebuild_neighbors();
            ++rebuilds;
          }
          eval_potential_and_bias(0, step, in_prod, pstep,
                                  (do_sample && out_pot_ev != nullptr) || do_traj, pe_now,
                                  vbias_now);
#pragma omp parallel for num_threads(ce.num_threads) schedule(static)
          for (int32_t i = 0; i < n; ++i) {
            const double im = ce.inv_mass[i];
            if (im <= 0.0) continue;
            ce.v[3 * i + 0] += half_dt_ftm2v * im * ce.f[3 * i + 0];
            ce.v[3 * i + 1] += half_dt_ftm2v * im * ce.f[3 * i + 1];
            ce.v[3 * i + 2] += half_dt_ftm2v * im * ce.f[3 * i + 2];
          }
          if (has_cons) ce.apply_velocity_constraints();
          if (use_langevin) {
            const uint64_t s_step = seed ^ (static_cast<uint64_t>(step) * 0x517cc1b727220a95ULL);
#pragma omp parallel for num_threads(ce.num_threads) schedule(static)
            for (int32_t i = 0; i < n; ++i) {
              if (ce.inv_mass[i] <= 0.0) continue;
              const uint64_t base = s_step ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL);
              const double u1 = gmd::CpuEngine::host_u01(gmd::CpuEngine::host_splitmix64(base + 1));
              const double u2 = gmd::CpuEngine::host_u01(gmd::CpuEngine::host_splitmix64(base + 2));
              const double u3 = gmd::CpuEngine::host_u01(gmd::CpuEngine::host_splitmix64(base + 3));
              const double u4 = gmd::CpuEngine::host_u01(gmd::CpuEngine::host_splitmix64(base + 4));
              const double r1 = std::sqrt(-2.0 * std::log(u1));
              const double r2 = std::sqrt(-2.0 * std::log(u3));
              const double sd = lang_c2_base * std::sqrt(ce.inv_mass[i]);
              ce.v[3 * i + 0] =
                  lang_c1 * ce.v[3 * i + 0] + sd * r1 * std::cos(2.0 * gmd::kPi * u2);
              ce.v[3 * i + 1] =
                  lang_c1 * ce.v[3 * i + 1] + sd * r1 * std::sin(2.0 * gmd::kPi * u2);
              ce.v[3 * i + 2] =
                  lang_c1 * ce.v[3 * i + 2] + sd * r2 * std::cos(2.0 * gmd::kPi * u4);
            }
            if (has_cons) ce.apply_velocity_constraints();
          } else if (use_csvr) {
            const double alpha =
                gmd::bussi_csvr_alpha(ce.compute_ke(), target_ke, ndof, dt_over_tau, rng);
            for (double& vk : ce.v) vk *= alpha;
          }
        }
#ifdef GMD_HAS_GPU
        else {
          const bool has_cons = handle->has_constraints();
          if (has_cons) {
            gmd::dev::copy_d2d_async(handle->d_x_prev, handle->d_x, static_cast<size_t>(n) * 3,
                                     handle->stream, "enh.x_prev");
          }
          GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half1(
              n, dt_ps, half_dt_ftm2v, half_skin_sq, nullptr, handle->d_inv_mass, handle->d_f,
              handle->d_x_hold, handle->d_x, handle->d_v, nullptr,
              has_cons ? nullptr : handle->d_need_rebuild, nullptr, handle->stream));
          if (has_cons) {
            handle->apply_position_constraints(/*update_vel=*/true, dt_ps, /*need_v=*/false);
            GMD_CUDA_TRY(gmd::compiled_ops::launch_check_skin_rebuild_dense(
                n, half_skin_sq, handle->d_inv_mass, handle->d_x_hold, handle->d_x,
                handle->d_need_rebuild, nullptr, nullptr, nullptr, static_cast<uint32_t>(blk_n),
                256u, 0, handle->stream));
          }

          bool do_rebuild = false;
          if (handle->skin <= 0.0) {
            do_rebuild = true;
          } else if (step % check_every == 0) {
            gmd::dev::copy_d2h_async(handle->h_need_rebuild, handle->d_need_rebuild, 1,
                                     handle->stream, "enh.skin");
            gmd::dev::sync_stream(handle->stream, "enh.skin_sync");
            do_rebuild = (*handle->h_need_rebuild != 0);
          }
          if (do_rebuild) {
            handle->rebuild_neighbors();
            gmd::dev::zero_async(handle->d_f, static_cast<size_t>(handle->nall) * 3,
                                 handle->stream, "enh.rb_zero_f");
            ago = 0;
            ++rebuilds;
          } else {
            handle->sync_vsites_and_ghosts_before_eval();
            ++ago;
          }

          eval_potential_and_bias(ago, step, in_prod, pstep,
                                  (do_sample && out_pot_ev != nullptr) || do_traj, pe_now,
                                  vbias_now);

          GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2(
              n, half_dt_ftm2v, handle->d_inv_mass, handle->d_f, handle->d_v, handle->stream));
          if (has_cons) handle->apply_velocity_constraints();

          if (use_langevin) {
            GMD_CUDA_TRY(gmd::compiled_loops::launch_langevin(
                n, lang_c1, lang_c2_base,
                seed ^ (static_cast<uint64_t>(step) * 0x517cc1b727220a95ULL), nullptr,
                handle->d_inv_mass, handle->d_v, handle->stream));
            if (has_cons) handle->apply_velocity_constraints();
          } else if (use_csvr) {
            const double alpha =
                gmd::bussi_csvr_alpha(handle->compute_ke_sync(), target_ke, ndof, dt_over_tau, rng);
            GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_velocities(n, alpha, nullptr,
                                                                      handle->d_v, handle->stream));
          }
        }
#endif

        if (do_traj) {
          if (is_cpu) {
            const auto& ce = *handle->cpu_eng;
            traj->write_frame(pstep, static_cast<double>(pstep) * dt_fs, pe_now, ce.lo, ce.box,
                              ce.pbc, ce.species_names, ce.atom_species, ce.x.data(), ce.v.data(),
                              ce.tilt);
          }
#ifdef GMD_HAS_GPU
          else {
            gmd::dev::copy_d2h_async(hx.data(), handle->d_x, hx.size(), handle->stream,
                                     "enh.traj_x");
            gmd::dev::sync_stream(handle->stream, "enh.traj_sync");
            traj->write_frame(pstep, static_cast<double>(pstep) * dt_fs, pe_now, handle->lo,
                              handle->box, handle->pbc, handle->species_names,
                              handle->h_atom_species, hx.data(), nullptr, handle->tilt);
          }
#endif
        }

        if (do_sample && n_rec < max_samples) {
          if (out_times_ps) out_times_ps[n_rec] = static_cast<double>(pstep) * dt_ps;
          if (out_cv_trace && !ws.cv_vals.empty()) {
            std::memcpy(out_cv_trace + n_rec * static_cast<int64_t>(ws.cv_vals.size()),
                        ws.cv_vals.data(), ws.cv_vals.size() * sizeof(double));
          }
          if (out_bias_ev) out_bias_ev[n_rec] = vbias_now;
          if (out_pot_ev) out_pot_ev[n_rec] = pe_now;
          bias_sum += vbias_now;
          ++n_rec;
        }
      }

#ifdef GMD_HAS_GPU
      if (!is_cpu) gmd::dev::sync_stream(handle->stream, "enh.final_sync");
#endif
      ws.sync_all_multi_walker_abf();
      const double wall_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prod_start).count();

      // Export deposited MetaD / OPES kernels & ABF integrated PMF if requested.
      int64_t n_ker_out = 0;
      double gamd_k = 0.0, gamd_e = 0.0;
      for (const auto& b : ws.biases) {
        if ((b.kind == GMD_BIAS_METAD || b.kind == GMD_BIAS_OPES) && !b.kernel_heights.empty()) {
          n_ker_out = std::min<int64_t>(max_kernels, static_cast<int64_t>(b.kernel_heights.size()));
          const size_t D = b.cv_indices.size();
          if (out_kernel_centers && n_ker_out > 0) {
            std::memcpy(out_kernel_centers, b.kernel_centers.data(),
                        static_cast<size_t>(n_ker_out) * D * sizeof(double));
          }
          if (out_kernel_heights && n_ker_out > 0) {
            std::memcpy(out_kernel_heights, b.kernel_heights.data(),
                        static_cast<size_t>(n_ker_out) * sizeof(double));
          }
        }
        if (b.kind == GMD_BIAS_ABF && abf_bins > 0) {
          const int32_t nb_copy = std::min<int32_t>(abf_bins, b.grid_bins);
          const double dx_b = (b.grid_max - b.grid_min) / static_cast<double>(b.grid_bins);
          std::vector<double> mf(b.grid_bins, 0.0), pmf(b.grid_bins, 0.0);
          for (int32_t k = 0; k < b.grid_bins; ++k) {
            if (b.abf_counts[k] > 0) {
              mf[k] = b.abf_force_sum[k] / static_cast<double>(b.abf_counts[k]);
            }
            if (out_abf_centers && k < nb_copy) {
              out_abf_centers[k] = b.grid_min + (static_cast<double>(k) + 0.5) * dx_b;
            }
          }
          double min_pmf = 0.0;
          for (int32_t k = 1; k < b.grid_bins; ++k) {
            pmf[k] = pmf[k - 1] - 0.5 * (mf[k - 1] + mf[k]) * dx_b;
            min_pmf = std::min(min_pmf, pmf[k]);
          }
          for (int32_t k = 0; k < nb_copy; ++k) {
            if (out_abf_mean_force) out_abf_mean_force[k] = mf[k];
            if (out_abf_pmf_ev) out_abf_pmf_ev[k] = pmf[k] - min_pmf;
          }
        }
        if (b.kind == GMD_BIAS_GAMD) {
          gamd_k = b.gamd_k;
          gamd_e = b.gamd_e_thresh;
        }
      }

      if (out_result) {
        gmd_enhanced_result_t r{};
        r.n_samples_recorded = n_rec;
        r.n_kernels_deposited = n_ker_out;
        r.rebuilds = rebuilds;
        r.wall_seconds = wall_s;
        r.ns_per_day =
            (wall_s > 0.0 && desc->production_steps > 0)
                ? (static_cast<double>(desc->production_steps) * dt_fs * 1e-6 * 86400.0 / wall_s)
                : 0.0;
        r.total_work_ev = ws.cumulative_work_ev;
        r.mean_bias_ev = (n_rec > 0) ? (bias_sum / static_cast<double>(n_rec)) : 0.0;
        r.gamd_k_ev_inv = gamd_k;
        r.gamd_thresh_ev = gamd_e;
        *out_result = r;
      }
      cleanup_enh();
      return 0;
    } catch (...) {
      cleanup_enh();
      throw;
    }
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

}  // namespace gmd
