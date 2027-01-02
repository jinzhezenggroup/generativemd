// SPDX-License-Identifier: GPL-3.0-or-later
// GPU-resident minimization (FIRE / CG / L-BFGS + box/relax), Velocity Verlet MD loop,
// whole-step CUDA/HIP graph capture, async thermo ring readback, and C-Rescale barostat.

#include "gmd_engine_internal.hpp"

#ifdef GMD_HAS_GPU

#include "gmd_formats.hpp"
#include "gmd_fused_loops.cuh"
#include "gmd_kernels.hpp"
#include "gmd_minimize.hpp"
#include "gmd_progress.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

double gmd_engine_t::compute_ke_sync() {
  gmd::dev::zero_async(d_ke, 1, stream, "engine.zero_ke");
  GMD_CUDA_TRY(
      gmd::compiled_loops::launch_kinetic_energy(nlocal, gmd::kMvv2e, d_mass, d_v, d_ke, stream));
  gmd::dev::copy_d2h_async(h_ke, d_ke, 1, stream, "engine.copy_ke");
  gmd::dev::sync_stream(stream, "engine.sync_ke");
  return *h_ke;
}

void gmd_engine_t::compute_ke_tensor6_sync(double out6[6]) {
  gmd::dev::zero_async(d_ke6, 6, stream, "engine.zero_ke6");
  GMD_CUDA_TRY(gmd::compiled_loops::launch_kinetic_tensor6(nlocal, gmd::kMvv2e, d_mass, d_v, d_ke6,
                                                           stream));
  gmd::dev::copy_d2h_async(h_ke6, d_ke6, 6, stream, "engine.copy_ke6");
  gmd::dev::sync_stream(stream, "engine.sync_ke6");
  for (int c = 0; c < 6; ++c) out6[c] = h_ke6[c];
}

void gmd_engine_t::compute_fire_metrics_sync(double out4[4]) {
  gmd::dev::zero_async(d_fire4, 4, stream, "engine.zero_fire4");
  GMD_CUDA_TRY(gmd::compiled_loops::launch_fire_metrics(
      nlocal, d_v, d_f, d_fire4 + 0, d_fire4 + 1, d_fire4 + 2, d_fire4 + 3, stream));
  gmd::dev::copy_d2h_async(h_fire4, d_fire4, 4, stream, "engine.copy_fire4");
  gmd::dev::sync_stream(stream, "engine.sync_fire4");
  for (int k = 0; k < 4; ++k) out4[k] = h_fire4[k];
}

void gmd_engine_t::init_maxwell_boltzmann(double temp_k, uint64_t seed) {
  std::vector<double> hv(static_cast<size_t>(nlocal) * 3, 0.0);
  gmd::init_maxwell_boltzmann_host(nlocal, h_mass.data(), temp_k, seed, hv.data(),
                                   /*rescale_to_temp=*/false);
  gmd::dev::copy_h2d_async(d_v, hv.data(), static_cast<size_t>(nlocal) * 3, stream, "engine.mb_v");
  if (temp_k <= 0.0) {
    gmd::dev::sync_stream(stream, "engine.mb_sync");
    return;
  }
  if (has_constraints()) apply_velocity_constraints();
  const double ke = compute_ke_sync();
  const double target_ke = 0.5 * static_cast<double>(constrained_ndof()) * gmd::kBoltzEv * temp_k;
  if (ke > 0.0) {
    GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_velocities(
        nlocal, std::sqrt(target_ke / ke), nullptr, d_v, stream));
    gmd::dev::sync_stream(stream, "engine.mb_scale_sync");
  }
}

namespace gmd {

void run_stage_gpu(gmd_engine_handle_t handle,
                   const gmd_stage_desc_t* stage,
                   gmd_stage_result_t& res) {
  gmd::dev::set_device(handle->device_id, "engine.run_stage");
  const std::string ens =
      gmd::fmt_detail::to_lower(stage->ensemble ? stage->ensemble : "nve");
  const std::string sname = (stage->name && stage->name[0]) ? stage->name : ens;
  const std::string prod_stage_name =
      (stage->name && stage->name[0]) ? std::string(stage->name) : std::string("production");
  const bool verbose = (stage->verbose != 0);
  const gmd::ProgressReporter prog = gmd::ProgressReporter::from_stage(*stage);
  const int64_t check_every = std::max<int64_t>(1, stage->check_every > 0 ? stage->check_every : 5);
  const uint64_t seed = (stage->seed != 0) ? stage->seed : 12345ULL;
  const int32_t n_real = std::max<int32_t>(1, handle->nlocal - handle->n_vsites);
  const int64_t ndof = handle->constrained_ndof();

  std::unique_ptr<gmd::TrajectoryWriter> traj;
  if (stage->traj_path && stage->traj_path[0] && stage->traj_every > 0) {
    traj = std::make_unique<gmd::TrajectoryWriter>(
        stage->traj_path, handle->nlocal, stage->dt_fs > 0.0 ? stage->dt_fs : 0.5,
        stage->traj_append != 0);
  }
  std::vector<double> h_traj_x, h_traj_v;
  auto dump_traj_frame = [&](int64_t st_idx, double t_fs, double pe_now) {
    if (!traj) return;
    if (h_traj_x.empty()) {
      h_traj_x.resize(static_cast<size_t>(handle->nlocal) * 3);
      h_traj_v.resize(static_cast<size_t>(handle->nlocal) * 3);
    }
    gmd::dev::copy_d2h_async(h_traj_x.data(), handle->d_x, h_traj_x.size(), handle->stream,
                             "engine.traj_x");
    gmd::dev::copy_d2h_async(h_traj_v.data(), handle->d_v, h_traj_v.size(), handle->stream,
                             "engine.traj_v");
    gmd::dev::sync_stream(handle->stream, "engine.traj_sync");
    const bool is_min_ens =
        (ens == "minimize" || ens == "min" || ens == "fire" || ens == "cg" || ens == "lbfgs" ||
         ens == "l-bfgs" || ens == "minimize_cg" || ens == "minimize_lbfgs");
    traj->write_frame(st_idx, t_fs, pe_now, handle->lo, handle->box, handle->pbc,
                      handle->species_names, handle->h_atom_species, h_traj_x.data(),
                      is_min_ens ? nullptr : h_traj_v.data(), handle->tilt);
  };

  // ========================================================================
  // Mode A: GPU Energy Minimization (FIRE / CG / L-BFGS + optional `box/relax`)
  // ========================================================================
  if (ens == "minimize" || ens == "min" || ens == "fire" || ens == "cg" || ens == "lbfgs" ||
      ens == "l-bfgs" || ens == "minimize_cg" || ens == "minimize_lbfgs") {
    const gmd::MinimizeConfig mcfg =
        gmd::min_detail::parse_minimize_config(*stage, ens, handle->pbc);
    if (mcfg.style != "fire" || mcfg.any_cell_relax) {
      gmd::dev::zero_async(handle->d_v, static_cast<size_t>(handle->nlocal) * 3, handle->stream,
                           "min.zero_v");
      std::vector<double> x_opt(static_cast<size_t>(handle->nlocal) * 3);
      gmd::dev::copy_d2h_async(x_opt.data(), handle->d_x, x_opt.size(), handle->stream, "min.x");
      gmd::dev::sync_stream(handle->stream, "min.init_sync");
      double lo_opt[3] = {handle->lo[0], handle->lo[1], handle->lo[2]};
      double box_opt[3] = {handle->box[0], handle->box[1], handle->box[2]};
      double tilt_opt[3] = {handle->tilt[0], handle->tilt[1], handle->tilt[2]};
      std::vector<double> inv_m(handle->nlocal, 1.0);
      for (int32_t i = 0; i < handle->nlocal; ++i) {
        inv_m[i] = (handle->h_mass[i] > 0.0) ? (1.0 / handle->h_mass[i]) : 0.0;
      }
      bool have_prev_box = false;
      double prev_box[3] = {handle->box[0], handle->box[1], handle->box[2]};
      double prev_tilt[3] = {handle->tilt[0], handle->tilt[1], handle->tilt[2]};
      std::vector<double> x_hold_host = x_opt;
      const double half_skin_sq = (0.5 * handle->skin) * (0.5 * handle->skin);
      int32_t ago_g = 0;

      auto eval_cb = [&](const std::vector<double>& x_in, const double lo_in[3],
                         const double box_in[3], const double tilt_in[3], bool need_v,
                         double& pe_out, std::vector<double>& f_out, double vir_out[6],
                         int64_t& rebuilds_ref) {
        bool cell_changed = !have_prev_box;
        for (int a = 0; a < 3; ++a) {
          handle->lo[a] = lo_in[a];
          if (std::fabs(box_in[a] - prev_box[a]) > 1e-12 ||
              std::fabs(tilt_in[a] - prev_tilt[a]) > 1e-12) {
            cell_changed = true;
          }
          handle->box[a] = box_in[a];
          handle->tilt[a] = tilt_in[a];
          prev_box[a] = box_in[a];
          prev_tilt[a] = tilt_in[a];
        }
        have_prev_box = true;
        bool need_rb = cell_changed || (handle->skin <= 0.0);
        if (cell_changed) {
          handle->update_box_grid();
        } else {
          handle->sync_cell();
        }
        if (!need_rb) {
          for (int32_t i = 0; i < handle->nlocal; ++i) {
            const double dx = x_in[3 * i + 0] - x_hold_host[3 * i + 0];
            const double dy = x_in[3 * i + 1] - x_hold_host[3 * i + 1];
            const double dz = x_in[3 * i + 2] - x_hold_host[3 * i + 2];
            if (dx * dx + dy * dy + dz * dz > half_skin_sq) {
              need_rb = true;
              break;
            }
          }
        }
        gmd::dev::copy_h2d_async(handle->d_x, x_in.data(), x_in.size(), handle->stream,
                                 "min.eval_x");
        if (need_rb) {
          handle->rebuild_neighbors();
          gmd::dev::copy_d2h_async(x_hold_host.data(), handle->d_x, x_hold_host.size(),
                                   handle->stream, "min.x_hold");
          ago_g = 0;
          ++rebuilds_ref;
        } else {
          handle->sync_vsites_and_ghosts_before_eval();
          ++ago_g;
        }
        gmd::dev::zero_async(handle->d_f, static_cast<size_t>(handle->nall) * 3, handle->stream,
                             "min.zero_f");
        handle->evaluate_potential(ago_g, /*need_e=*/true, need_v, &pe_out, vir_out);
        f_out.resize(static_cast<size_t>(handle->nlocal) * 3);
        gmd::dev::copy_d2h_async(f_out.data(), handle->d_f, f_out.size(), handle->stream,
                                 "min.eval_f");
        gmd::dev::sync_stream(handle->stream, "min.eval_sync");
      };
      auto traj_cb = [&](int64_t st_idx, double pe_now) {
        if (traj) dump_traj_frame(st_idx, 0.0, pe_now);
      };
      gmd::run_general_minimize(handle->nlocal, inv_m.data(), x_opt, lo_opt, box_opt, tilt_opt,
                                *stage, mcfg, sname, "gpu", eval_cb, traj_cb, res);
      for (int a = 0; a < 3; ++a) {
        handle->lo[a] = lo_opt[a];
        handle->box[a] = box_opt[a];
        handle->tilt[a] = tilt_opt[a];
      }
      handle->update_box_grid();
      gmd::dev::copy_h2d_async(handle->d_x, x_opt.data(), x_opt.size(), handle->stream,
                               "min.final_x");
      gmd::dev::zero_async(handle->d_v, static_cast<size_t>(handle->nlocal) * 3, handle->stream,
                           "min.final_zero_v");
      handle->rebuild_neighbors();
      gmd::dev::sync_stream(handle->stream, "min.final_sync");
      return;
    }

    const double fmax_tol = (stage->fmax_ev_ang > 0.0) ? stage->fmax_ev_ang : 0.05;
    const double max_step = (stage->max_step_ang > 0.0) ? stage->max_step_ang : 0.10;
    double dt_ps = ((stage->dt_fs > 0.0) ? stage->dt_fs : 1.0) * 1e-3;
    const double dt_max_ps = 10.0 * dt_ps;
    const double dt_min_ps = 1e-3 * dt_ps;
    const double alpha_start = 0.25;
    double alpha = alpha_start;
    const double f_inc = 1.10, f_dec = 0.50, f_alpha = 0.99;
    const int n_min_fire = 5;
    // Uniform unit mass (12.0 amu scale) preconditioning so light H and heavy atoms relax equally fast.
    const double inv_m_fire = gmd::kFtm2v / 12.0;
    int n_pos = 0;

    gmd::dev::zero_async(handle->d_v, static_cast<size_t>(handle->nlocal) * 3, handle->stream,
                         "fire.zero_v");
    handle->rebuild_neighbors();
    gmd::dev::zero_async(handle->d_f, static_cast<size_t>(handle->nall) * 3, handle->stream,
                         "fire.zero_f");
    double pe = 0.0;
    double vir6[6] = {};
    handle->evaluate_potential(/*ago=*/0, /*need_e=*/true,
                               /*need_v=*/(stage->compute_virial != 0), &pe, vir6);
    double fm4[4] = {};
    handle->compute_fire_metrics_sync(fm4);
    double fmax = fm4[3];

    if (verbose) {
      std::printf("[gmd:%s] FIRE minimize start: PotEng %.10f eV | Fmax %.6f eV/A (target %.6f)\n",
                  sname.c_str(), pe, fmax, fmax_tol);
      std::fflush(stdout);
    }

    const auto t0 = std::chrono::steady_clock::now();
    const double half_skin_sq = (0.5 * handle->skin) * (0.5 * handle->skin);
    int32_t ago = 0;
    int64_t rebuilds = 0;
    int64_t done_steps = 0;
    bool converged = (fmax <= fmax_tol);

    for (int64_t st = 1; st <= stage->steps && !converged; ++st) {
      handle->compute_fire_metrics_sync(fm4);
      const double P = fm4[0], v2 = fm4[1], f2 = fm4[2];
      fmax = fm4[3];
      if (fmax <= fmax_tol) {
        converged = true;
        break;
      }

      double c_v = 0.0, c_f = 0.0;
      if (st == 1) {
        c_v = 0.0;
        c_f = 0.0;
      } else if (P > 0.0) {
        c_v = 1.0 - alpha;
        c_f = (f2 > 1e-30) ? (alpha * std::sqrt(v2 / f2)) : 0.0;
        ++n_pos;
        if (n_pos > n_min_fire) {
          dt_ps = std::min(dt_ps * f_inc, dt_max_ps);
          alpha *= f_alpha;
        }
      } else {
        n_pos = 0;
        dt_ps = std::max(dt_ps * f_dec, dt_min_ps);
        alpha = alpha_start;
        c_v = 0.0;
        c_f = 0.0;
      }

      const double half_dt_accel = 0.5 * dt_ps * inv_m_fire;
      GMD_CUDA_TRY(gmd::compiled_loops::launch_fire_mix_kick_step(
          handle->nlocal, c_v, c_f, half_dt_accel, dt_ps, max_step, half_skin_sq, handle->d_f,
          handle->d_x_hold, handle->d_x, handle->d_v, handle->d_need_rebuild, handle->stream));

      gmd::dev::copy_d2h_async(handle->h_need_rebuild, handle->d_need_rebuild, 1, handle->stream,
                               "fire.need_rb");
      gmd::dev::sync_stream(handle->stream, "fire.need_rb_sync");
      if (handle->skin <= 0.0 || *handle->h_need_rebuild != 0) {
        handle->rebuild_neighbors();
        gmd::dev::zero_async(handle->d_f, static_cast<size_t>(handle->nall) * 3, handle->stream,
                             "fire.rb_zero_f");
        ago = 0;
        ++rebuilds;
      } else {
        handle->sync_vsites_and_ghosts_before_eval();
        ++ago;
      }

      const bool need_log =
          (stage->thermo_every > 0 && (st % stage->thermo_every == 0 || st == stage->steps)) ||
          (traj && (st % stage->traj_every == 0));
      handle->evaluate_potential(ago, need_log, false, &pe, nullptr);
      GMD_CUDA_TRY(gmd::compiled_loops::launch_fire_kick_unit_mass(
          handle->nlocal, half_dt_accel, handle->d_f, handle->d_v, handle->stream));

      done_steps = st;
      if (traj && (st % stage->traj_every == 0)) dump_traj_frame(st, 0.0, pe);
      if (verbose && stage->thermo_every > 0 && (st % stage->thermo_every == 0)) {
        std::printf("MinStep %lld PotEng %.10f Fmax %.6f dt_fs %.3f\n",
                    static_cast<long long>(st), pe, fmax, dt_ps * 1e3);
        std::fflush(stdout);
      }
      if (prog.should_report(st, stage->steps)) {
        gmd::dev::sync_stream(handle->stream, "fire.prog_sync");
        const double elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (prog.emit_no_throw(sname.c_str(), st, stage->steps, elapsed_s, 0.0)) {
          // Clear fictitious FIRE velocities before aborting so subsequent MD sees zero v.
          gmd::dev::zero_async(handle->d_v, static_cast<size_t>(handle->nlocal) * 3,
                               handle->stream, "fire.abort_zero_v");
          gmd::dev::sync_stream(handle->stream, "fire.abort_sync");
          throw gmd::ProgressAbortedError();
        }
      }
    }

    // Final exact energy + fmax evaluation after loop exit.
    gmd::dev::zero_async(handle->d_f, static_cast<size_t>(handle->nall) * 3, handle->stream,
                         "fire.final_zero_f");
    handle->evaluate_potential(ago, /*need_e=*/true, /*need_v=*/(stage->compute_virial != 0), &pe,
                               vir6);
    handle->compute_fire_metrics_sync(fm4);
    fmax = fm4[3];
    if (fmax <= fmax_tol) converged = true;
    gmd::dev::zero_async(handle->d_v, static_cast<size_t>(handle->nlocal) * 3, handle->stream,
                         "fire.final_zero_v");
    gmd::dev::sync_stream(handle->stream, "fire.final_sync");

    const double wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (prog.enabled() && done_steps > 0 && done_steps < stage->steps &&
        (done_steps % prog.every_steps != 0)) {
      prog.emit(sname.c_str(), done_steps, stage->steps, wall_s, 0.0, /*is_final=*/true);
    }
    if (verbose) {
      std::printf(
          "[gmd:%s] FIRE minimize %s in %lld steps (%.4f s): PotEng %.10f eV | Fmax %.6f eV/A\n",
          sname.c_str(), converged ? "CONVERGED" : "finished", static_cast<long long>(done_steps),
          wall_s, pe, fmax);
      std::fflush(stdout);
    }

    res.steps_completed = done_steps;
    res.rebuilds = rebuilds;
    res.wall_seconds = wall_s;
    res.ms_per_step = (done_steps > 0) ? (wall_s * 1000.0 / done_steps) : 0.0;
    res.final_pe_ev = pe;
    res.final_fmax_ev_ang = fmax;
    res.final_volume_ang3 = handle->cell.volume();
    res.converged = converged ? 1 : 0;
    for (int c = 0; c < 6; ++c) res.virial6_ev[c] = vir6[c];
    for (int a = 0; a < 3; ++a) {
      res.final_box_ang[a] = handle->box[a];
      res.final_tilt_ang[a] = handle->tilt[a];
    }
    return;
  }

  // ========================================================================
  // Mode B: GPU-Resident Molecular Dynamics (NVE / NVT-CSVR / NVT-Langevin / NPT-CRescale)
  // ========================================================================
  if (handle->has_constraints()) {
    handle->project_initial_positions();
  }
  if (stage->init_temp_k == 0.0) {
    handle->init_maxwell_boltzmann(0.0, seed);
  } else if (stage->init_temp_k > 0.0) {
    handle->init_maxwell_boltzmann(stage->init_temp_k, seed);
  } else if (handle->has_constraints()) {
    handle->apply_velocity_constraints();
  }

  const bool use_csvr = (ens == "csvr" || ens == "nvt_csvr" || ens == "nvt" || ens == "npt" ||
                         ens == "npt_crescale");
  const bool use_langevin = (ens == "langevin" || ens == "nvt_langevin");
  const bool use_npt = (ens == "npt" || ens == "npt_crescale");
  const double dt_fs = (stage->dt_fs > 0.0) ? stage->dt_fs : 0.5;
  const double temp_k = (stage->temp_k >= 0.0) ? stage->temp_k : 300.0;
  const double tau_fs = (stage->tau_fs > 0.0) ? stage->tau_fs : 100.0;
  const double tau_p_fs = (stage->tau_p_fs > 0.0) ? stage->tau_p_fs : 1000.0;
  const double beta_t =
      (stage->compressibility_bar_inv > 0.0) ? stage->compressibility_bar_inv : 4.5e-5;

  handle->rebuild_neighbors();
  gmd::dev::zero_async(handle->d_f, static_cast<size_t>(handle->nall) * 3, handle->stream,
                       "md.init_zero_f");
  double pe0 = 0.0;
  double vir6[6] = {};
  const bool want_vir0 = (stage->compute_virial != 0) || use_npt;
  handle->evaluate_potential(/*ago=*/0, /*need_e=*/true, want_vir0, &pe0, vir6);
  double ke6_0[6] = {};
  handle->compute_ke_tensor6_sync(ke6_0);
  const double ke0 = 0.5 * (ke6_0[0] + ke6_0[1] + ke6_0[2]);
  const double temp0 = 2.0 * ke0 / (static_cast<double>(ndof) * gmd::kBoltzEv);
  const double vol0 = handle->cell.volume();
  double press6_bar[6] = {};
  double press_bar = 0.0;
  if (want_vir0) {
    const double conv0 = gmd::kEvAng3ToBar / vol0;
    for (int c = 0; c < 6; ++c) press6_bar[c] = (ke6_0[c] + vir6[c]) * conv0;
    press_bar = (press6_bar[0] + press6_bar[1] + press6_bar[2]) / 3.0;
  }

  if (verbose) {
    if (!handle->models.empty()) {
      const auto* info = handle->models[0].info;
      std::printf("[gmd] model=%s arch=%s prec=%s rcut=%.3f A skin=%.3f A\n",
                  info->model_id ? info->model_id : "?",
                  info->architecture ? info->architecture : "?",
                  info->precision_mode ? info->precision_mode : "?", handle->ghost_rcut,
                  handle->skin);
    } else {
      std::printf(
          "[gmd] classical-topology bonds=%d angles=%d dihedrals=%d pairs14=%d nb_rcut=%.2f A\n",
          handle->n_bonds, handle->n_angles, handle->n_dihedrals, handle->n_pairs14,
          handle->nb_rcut);
    }
    std::printf("[gmd] atoms=%d ghosts=%d edges=%d box=(%.4f, %.4f, %.4f) cells=(%d,%d,%d)\n",
                handle->nlocal, handle->nall - handle->nlocal, handle->total_edges, handle->box[0],
                handle->box[1], handle->box[2], handle->nc[0], handle->nc[1], handle->nc[2]);
    std::printf("Step %lld Temp %.6f PotEng %.10f KinEng %.10f TotEng %.10f\n", 0LL, temp0, pe0,
                ke0, pe0 + ke0);
    std::fflush(stdout);
  }

  if (stage->dump_forces_path && stage->dump_forces_path[0] && stage->steps == 0 &&
      stage->warmup == 0) {
    std::vector<double> hf(static_cast<size_t>(handle->nlocal) * 3);
    gmd::dev::copy_d2h_sync(hf.data(), handle->d_f, hf.size(), "md.dump_f0");
    std::ofstream ofs(stage->dump_forces_path);
    ofs << std::setprecision(16);
    for (int32_t i = 0; i < handle->nlocal; ++i) {
      ofs << handle->h_atom_ids[i] << " " << hf[3 * i + 0] << " " << hf[3 * i + 1] << " "
          << hf[3 * i + 2] << "\n";
    }
  }

  if (stage->steps == 0 && stage->warmup == 0) {
    res.final_pe_ev = pe0;
    res.final_ke_ev = ke0;
    res.final_temp_k = temp0;
    res.final_press_bar = press_bar;
    res.final_volume_ang3 = vol0;
    for (int c = 0; c < 6; ++c) {
      res.virial6_ev[c] = vir6[c];
      res.final_press6_bar[c] = press6_bar[c];
    }
    for (int a = 0; a < 3; ++a) {
      res.final_box_ang[a] = handle->box[a];
      res.final_tilt_ang[a] = handle->tilt[a];
    }
    return;
  }

  std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
  const double dt_ps = dt_fs * 1e-3;
  const double half_dt_ftm2v = 0.5 * dt_ps * gmd::kFtm2v;
  const double half_skin_sq = (0.5 * handle->skin) * (0.5 * handle->skin);
  const int blk_n = (handle->nlocal + 255) / 256;
  const double dt_over_tau = (tau_fs > 0.0) ? (dt_fs / tau_fs) : 0.0;
  const double lang_c1 = use_langevin ? std::exp(-dt_over_tau) : 1.0;
  const double lang_c2_base =
      use_langevin ? std::sqrt(std::max(0.0, 1.0 - lang_c1 * lang_c1) * gmd::kBoltzEv * temp_k /
                               gmd::kMvv2e)
                   : 0.0;
  const double target_ke = 0.5 * static_cast<double>(ndof) * gmd::kBoltzEv * temp_k;

  int32_t ago = 0;
  int64_t rebuild_count = 0;
  double prod_etot_min = 1e300;
  double prod_etot_max = -1e300;
  int64_t prod_thermo_samples = 0;
  double last_pe = pe0, last_ke = ke0, last_temp = temp0;
  int64_t thermo_head = 0;
  int64_t thermo_tail = 0;

  auto consume_thermo_slot = [&](int64_t idx) {
    const auto& sl = handle->thermo_ring[idx % gmd_engine_t::kThermoRingSlots];
    const double* ev13 = sl.h_ev13;
    const double pe_s = sl.host_pe_offset + ev13[0];
    const double* ke6_s = ev13 + 7;
    const double ke_s = 0.5 * (ke6_s[0] + ke6_s[1] + ke6_s[2]);
    const double etot_s = pe_s + ke_s;
    const double temp_s = 2.0 * ke_s / (static_cast<double>(ndof) * gmd::kBoltzEv);
    last_pe = pe_s;
    last_ke = ke_s;
    last_temp = temp_s;
    if (sl.has_virial) {
      const double conv = gmd::kEvAng3ToBar / sl.vol;
      for (int c = 0; c < 6; ++c) {
        vir6[c] = sl.host_vir_offset[c] + ev13[1 + c];
        press6_bar[c] = (ke6_s[c] + vir6[c]) * conv;
      }
      press_bar = (press6_bar[0] + press6_bar[1] + press6_bar[2]) / 3.0;
    }
    if (sl.in_prod) {
      prod_etot_min = std::min(prod_etot_min, etot_s);
      prod_etot_max = std::max(prod_etot_max, etot_s);
      ++prod_thermo_samples;
    }
    if (sl.print_line) {
      std::printf("Step %lld Temp %.6f PotEng %.10f KinEng %.10f TotEng %.10f\n",
                  static_cast<long long>(sl.step), temp_s, pe_s, ke_s, etot_s);
      std::fflush(stdout);
    }
  };
  auto drain_thermo_ready = [&]() {
    while (thermo_tail < thermo_head) {
      const auto& sl = handle->thermo_ring[thermo_tail % gmd_engine_t::kThermoRingSlots];
      if (!gmd::dev::event_query_ready(sl.ev, "md.thermo_query")) break;
      consume_thermo_slot(thermo_tail);
      ++thermo_tail;
    }
  };
  auto flush_thermo_all = [&]() {
    while (thermo_tail < thermo_head) {
      const auto& sl = handle->thermo_ring[thermo_tail % gmd_engine_t::kThermoRingSlots];
      gmd::dev::sync_event(sl.ev, "md.thermo_sync");
      consume_thermo_slot(thermo_tail);
      ++thermo_tail;
    }
  };

  auto t_warmup_start = std::chrono::steady_clock::now();
  auto t_prod_start = t_warmup_start;

  auto maybe_report_md_progress = [&](int64_t step_now, bool in_prod_now, int64_t prod_step_now) {
    if (!prog.enabled()) return;
    const char* st_lbl = in_prod_now ? prod_stage_name.c_str() : "warmup";
    const int64_t st_cur = in_prod_now ? prod_step_now : step_now;
    const int64_t st_tot = in_prod_now ? stage->steps : stage->warmup;
    if (!prog.should_report(st_cur, st_tot)) return;
    gmd::dev::sync_stream(handle->stream, "md.prog_sync");
    drain_thermo_ready();
    const auto now = std::chrono::steady_clock::now();
    const double elapsed_s =
        std::chrono::duration<double>(now - (in_prod_now ? t_prod_start : t_warmup_start)).count();
    prog.emit(st_lbl, st_cur, st_tot, elapsed_s, dt_fs);
  };

  const int64_t total_steps = stage->warmup + stage->steps;
  const int64_t eff_check_every =
      (stage->check_every > 0)
          ? check_every
          : ((handle->water_nb.active && handle->skin >= 1.8 && dt_fs <= 2.5) ? 10 : check_every);
  const int64_t baro_every =
      use_npt ? gmd::compute_crescale_baro_every(stage->check_every, eff_check_every, dt_fs,
                                                 tau_p_fs, total_steps)
              : check_every;
  double eff_half_skin_sq = half_skin_sq;
  bool force_rebuild_next = false;
  bool check_skin_next = false;
  handle->upload_step_cell(eff_half_skin_sq);

  for (int64_t step = 1; step <= total_steps; ++step) {
    if (step == stage->warmup + 1) {
      gmd::dev::sync_stream(handle->stream, "md.warmup_sync");
      flush_thermo_all();
      rebuild_count = 0;
      t_prod_start = std::chrono::steady_clock::now();
    }

    const bool in_prod = (step > stage->warmup);
    const int64_t prod_step = in_prod ? (step - stage->warmup) : 0;
    const bool need_thermo =
        ((stage->thermo_every > 0) &&
         ((in_prod && (prod_step % stage->thermo_every == 0 || prod_step == stage->steps)) ||
          (!in_prod && step == stage->warmup))) ||
        (in_prod && prod_step == stage->steps);
    const bool need_traj =
        (traj != nullptr) && in_prod && (prod_step % stage->traj_every == 0);
    const bool need_baro = use_npt && (step % baro_every == 0);
    const bool need_e = need_thermo || need_traj;
    const bool need_v = (need_thermo && stage->compute_virial != 0) || need_baro;
    const bool async_thermo = need_thermo && !need_traj && !need_baro;
    const bool has_cons = handle->has_constraints();

    // Check skin rebuild flag BEFORE choosing whole-step CapturedGraph vs rebuild path.
    bool pre_need_rebuild = force_rebuild_next;
    bool pre_solute_only = false;
    const bool do_pre_skin_read = !pre_need_rebuild && handle->skin > 0.0 && eff_check_every > 1 &&
                                  ((step % eff_check_every == 0) || check_skin_next);
    check_skin_next = false;
    if (do_pre_skin_read) {
      gmd::dev::copy_d2h_async(handle->h_need_rebuild, handle->d_need_rebuild, 1, handle->stream,
                               "md.pre_skin");
      gmd::dev::sync_stream(handle->stream, "md.pre_skin_sync");
      const int32_t rb_mask = *handle->h_need_rebuild;
      pre_need_rebuild = (rb_mask != 0);
      pre_solute_only = (rb_mask == 2) && handle->water_nb.active &&
                        handle->water_nb.has_water_grid &&
                        gmd_engine_t::boxes_equal(handle->water_nb.cached_w_cell, handle->cell);
    }

    // Whole-step CapturedGraph fast path for pure classical topology NVE / NVT / non-barostat NPT.
    const int graph_mode = use_langevin ? 1 : (use_csvr ? 2 : 0);
    const double graph_p1 = use_langevin ? lang_c1 : (use_csvr ? target_ke : 0.0);
    const double graph_p2 = use_langevin ? lang_c2_base : (use_csvr ? dt_over_tau : 0.0);
    const bool can_whole_step_graph =
        handle->models.empty() && handle->has_topology && !handle->qmmm.active &&
        handle->skin > 0.0 && eff_check_every > 1 && !pre_need_rebuild && !need_thermo &&
        !need_traj && !need_baro && !handle->topo_whole_step_disabled;
    if (can_whole_step_graph) {
      if (handle->topo_whole_step_graph.valid() && !handle->topo_whole_step_dirty &&
          handle->topo_whole_step_mode == graph_mode && handle->topo_whole_step_dt == dt_ps &&
          handle->topo_whole_step_p1 == graph_p1 && handle->topo_whole_step_p2 == graph_p2 &&
          handle->topo_whole_step_seed == seed) {
        handle->topo_whole_step_graph.launch(handle->stream, "md.whole_step_graph_launch");
        ++ago;
        maybe_report_md_progress(step, in_prod, prod_step);
        continue;
      }
      const char* env_tg = std::getenv("GMD_TOPO_GRAPH");
      if (env_tg && (std::string(env_tg) == "0" || std::string(env_tg) == "false")) {
        handle->topo_whole_step_disabled = true;
      } else {
        const gmd::GmdBox* d_cell_ptr = &handle->d_step_cell->cell;
        const double* d_hs2_ptr = &handle->d_step_cell->eff_half_skin_sq;
        double pe_cap = 0.0;
        double vir_cap[6] = {};
        double img_cap = 0.0;
        if (handle->topo_whole_step_graph.capture_or_update(handle->stream, [&]() {
              GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half1(
                  handle->nlocal, dt_ps, half_dt_ftm2v, 0.0, d_hs2_ptr, handle->d_inv_mass,
                  handle->d_f, handle->d_x_hold, handle->d_x, handle->d_v,
                  has_cons ? handle->d_x_prev : nullptr,
                  has_cons ? nullptr : handle->d_need_rebuild, use_csvr ? handle->d_ke : nullptr,
                  handle->stream));
              if (has_cons) {
                const bool skin_done = handle->apply_position_constraints(
                    /*update_vel=*/true, dt_ps, /*need_v=*/false, d_cell_ptr,
                    /*fuse_skin_check=*/true, 0.0, d_hs2_ptr);
                if (!skin_done) {
                  GMD_CUDA_TRY(gmd::compiled_ops::launch_check_skin_rebuild_dense(
                      handle->nlocal, 0.0, handle->d_inv_mass, handle->d_x_hold, handle->d_x,
                      handle->d_need_rebuild,
                      handle->water_nb.active ? handle->water_nb.d_skip_skin : nullptr, d_hs2_ptr,
                      nullptr, static_cast<uint32_t>(blk_n), 256u, 0, handle->stream));
                }
              }
              handle->sync_vsites_and_ghosts_before_eval(d_cell_ptr);
              bool deferred_f32_merge = false;
              handle->evaluate_potential_pre_qmmm(/*ago=*/1, false, false, pe_cap, vir_cap, img_cap,
                                                  nullptr, d_cell_ptr, &deferred_f32_merge);
              handle->evaluate_potential_post_qmmm(false, false, nullptr, img_cap, pe_cap, vir_cap,
                                                   nullptr, d_cell_ptr);
              if (use_langevin) {
                if (deferred_f32_merge) {
                  GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_merge_two_f32_langevin_dev(
                      handle->nlocal, half_dt_ftm2v, lang_c1, lang_c2_base, seed,
                      handle->d_thermo_rng_step, handle->cluster_nb.d_f_f32,
                      handle->pme.d_f_pme_f32, handle->d_f, handle->d_inv_mass, handle->d_v,
                      handle->stream));
                } else {
                  GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_langevin_dev(
                      handle->nlocal, half_dt_ftm2v, lang_c1, lang_c2_base, seed,
                      handle->d_thermo_rng_step, handle->d_inv_mass, handle->d_f, handle->d_v,
                      handle->stream));
                }
                GMD_CUDA_TRY(gmd::compiled_ops::launch_bump_u64(handle->d_thermo_rng_step, 1u, 1u,
                                                                0, handle->stream));
                if (has_cons) handle->apply_velocity_constraints(d_cell_ptr);
              } else {
                const bool fuse_ke = use_csvr && !has_cons;
                if (fuse_ke) {
                  if (deferred_f32_merge) {
                    GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_merge_two_f32_ke(
                        handle->nlocal, half_dt_ftm2v, gmd::kMvv2e, handle->cluster_nb.d_f_f32,
                        handle->pme.d_f_pme_f32, handle->d_f, handle->d_inv_mass, handle->d_v,
                        handle->d_mass, handle->d_ke, handle->stream));
                  } else {
                    GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_ke(
                        handle->nlocal, half_dt_ftm2v, gmd::kMvv2e, handle->d_inv_mass, handle->d_f,
                        handle->d_v, handle->d_mass, handle->d_ke, handle->stream));
                  }
                } else if (deferred_f32_merge) {
                  GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_merge_two_f32(
                      handle->nlocal, half_dt_ftm2v, handle->cluster_nb.d_f_f32,
                      handle->pme.d_f_pme_f32, handle->d_f, handle->d_inv_mass, handle->d_v,
                      handle->stream));
                } else {
                  GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2(
                      handle->nlocal, half_dt_ftm2v, handle->d_inv_mass, handle->d_f, handle->d_v,
                      handle->stream));
                }
                if (has_cons) handle->apply_velocity_constraints(d_cell_ptr);
                if (use_csvr) {
                  if (!fuse_ke) {
                    GMD_CUDA_TRY(gmd::compiled_loops::launch_kinetic_energy(
                        handle->nlocal, gmd::kMvv2e, handle->d_mass, handle->d_v, handle->d_ke,
                        handle->stream));
                  }
                  GMD_CUDA_TRY(gmd::compiled_aux::launch_compute_csvr_alpha(
                      handle->d_ke, target_ke, ndof, dt_over_tau, seed, handle->d_thermo_rng_step,
                      handle->d_csvr_alpha, 1u, 1u, 0, handle->stream));
                  GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_velocities(
                      handle->nlocal, 1.0, handle->d_csvr_alpha, handle->d_v, handle->stream));
                }
              }
            })) {
          handle->topo_whole_step_mode = graph_mode;
          handle->topo_whole_step_dt = dt_ps;
          handle->topo_whole_step_p1 = graph_p1;
          handle->topo_whole_step_p2 = graph_p2;
          handle->topo_whole_step_seed = seed;
          handle->topo_whole_step_dirty = false;
          handle->topo_whole_step_graph.launch(handle->stream, "md.whole_step_graph_launch");
          ++ago;
          maybe_report_md_progress(step, in_prod, prod_step);
          continue;
        }
        handle->topo_whole_step_disabled = true;
      }
    }

    // A. Velocity Verlet first half-step (+ optional SETTLE / RATTLE position constraints).
    GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half1(
        handle->nlocal, dt_ps, half_dt_ftm2v, eff_half_skin_sq, nullptr, handle->d_inv_mass,
        handle->d_f, handle->d_x_hold, handle->d_x, handle->d_v,
        has_cons ? handle->d_x_prev : nullptr, has_cons ? nullptr : handle->d_need_rebuild, nullptr,
        handle->stream));
    if (has_cons) {
      const bool skin_done = handle->apply_position_constraints(
          /*update_vel=*/true, dt_ps, need_v, /*d_cell=*/nullptr,
          /*fuse_skin_check=*/true, eff_half_skin_sq);
      if (!skin_done) {
        GMD_CUDA_TRY(gmd::compiled_ops::launch_check_skin_rebuild_dense(
            handle->nlocal, eff_half_skin_sq, handle->d_inv_mass, handle->d_x_hold, handle->d_x,
            handle->d_need_rebuild,
            handle->water_nb.active ? handle->water_nb.d_skip_skin : nullptr, nullptr, nullptr,
            static_cast<uint32_t>(blk_n), 256u, 0, handle->stream));
      }
    }

    // B. Amortized neighbor rebuild check (zero sync on steady-state steps!).
    bool do_rebuild = false;
    bool post_solute_only = false;
    if (handle->skin <= 0.0) {
      do_rebuild = true;
    } else if (pre_need_rebuild) {
      do_rebuild = true;
    } else if (eff_check_every == 1) {
      gmd::dev::copy_d2h_async(handle->h_need_rebuild, handle->d_need_rebuild, 1, handle->stream,
                               "md.skin");
      gmd::dev::sync_stream(handle->stream, "md.skin_sync");
      const int32_t rb_mask = *handle->h_need_rebuild;
      do_rebuild = (rb_mask != 0);
      post_solute_only = (rb_mask == 2) && handle->water_nb.active &&
                         handle->water_nb.has_water_grid &&
                         gmd_engine_t::boxes_equal(handle->water_nb.cached_w_cell, handle->cell);
    }

    if (do_rebuild) {
      bool do_sol_only = post_solute_only && !force_rebuild_next;
      if (!do_sol_only && pre_solute_only && !force_rebuild_next) {
        gmd::dev::copy_d2h_async(handle->h_need_rebuild, handle->d_need_rebuild, 1, handle->stream,
                                 "md.sol_recheck");
        gmd::dev::sync_stream(handle->stream, "md.sol_recheck_sync");
        do_sol_only = (*handle->h_need_rebuild == 2);
      }
      handle->rebuild_neighbors(do_sol_only);
      gmd::dev::zero_async(handle->d_f, static_cast<size_t>(handle->nall) * 3, handle->stream,
                           "md.rb_zero_f");
      if (!do_sol_only) {
        eff_half_skin_sq = half_skin_sq;
        force_rebuild_next = false;
        handle->upload_step_cell(eff_half_skin_sq);
      }
      ago = 0;
      ++rebuild_count;
    } else {
      handle->sync_vsites_and_ghosts_before_eval();
      ++ago;
    }

    // C. Potential evaluation.
    double pe = 0.0;
    double async_host_pe = 0.0;
    double async_host_vir6[6] = {};
    bool fallback_deferred_f32_merge = false;
    const bool fused_baro_ev13 = need_baro && !async_thermo;
    if (async_thermo || fused_baro_ev13) {
      if (fused_baro_ev13) {
        flush_thermo_all();
      }
      gmd::dev::zero_async(handle->d_thermo_ev13, 13, handle->stream, "md.zero_ev13");
      handle->evaluate_potential_async_ev(ago, need_e, need_v, handle->d_thermo_ev13, async_host_pe,
                                          async_host_vir6, &fallback_deferred_f32_merge);
      if (need_v && has_cons) {
        GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_add_vec(
            6, 1.0, handle->d_cons_vir6, handle->d_thermo_ev13 + 1, handle->stream));
      }
    } else {
      if (need_thermo) {
        flush_thermo_all();
      }
      handle->evaluate_potential(ago, need_e, need_v, need_e ? &pe : nullptr,
                                 need_v ? vir6 : nullptr);
      if (need_v && has_cons) {
        gmd::dev::copy_d2h_async(handle->h_cons_vir6, handle->d_cons_vir6, 6, handle->stream,
                                 "md.cons_vir6");
        gmd::dev::sync_stream(handle->stream, "md.cons_vir6_sync");
        for (int c = 0; c < 6; ++c) vir6[c] += handle->h_cons_vir6[c];
      }
    }

    // D & E. Velocity Verlet second half-step + optional thermostat (+ velocity projection).
    if (use_langevin) {
      if (fallback_deferred_f32_merge) {
        GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_merge_two_f32_langevin_dev(
            handle->nlocal, half_dt_ftm2v, lang_c1, lang_c2_base, seed, handle->d_thermo_rng_step,
            handle->cluster_nb.d_f_f32, handle->pme.d_f_pme_f32, handle->d_f, handle->d_inv_mass,
            handle->d_v, handle->stream));
      } else {
        GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_langevin_dev(
            handle->nlocal, half_dt_ftm2v, lang_c1, lang_c2_base, seed, handle->d_thermo_rng_step,
            handle->d_inv_mass, handle->d_f, handle->d_v, handle->stream));
      }
      GMD_CUDA_TRY(
          gmd::compiled_ops::launch_bump_u64(handle->d_thermo_rng_step, 1u, 1u, 0, handle->stream));
      if (has_cons) handle->apply_velocity_constraints();
    } else {
      const bool fuse_ke = use_csvr && !has_cons;
      if (fuse_ke) {
        gmd::dev::zero_async(handle->d_ke, 1, handle->stream, "md.zero_ke");
        if (fallback_deferred_f32_merge) {
          GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_merge_two_f32_ke(
              handle->nlocal, half_dt_ftm2v, gmd::kMvv2e, handle->cluster_nb.d_f_f32,
              handle->pme.d_f_pme_f32, handle->d_f, handle->d_inv_mass, handle->d_v, handle->d_mass,
              handle->d_ke, handle->stream));
        } else {
          GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_ke(
              handle->nlocal, half_dt_ftm2v, gmd::kMvv2e, handle->d_inv_mass, handle->d_f,
              handle->d_v, handle->d_mass, handle->d_ke, handle->stream));
        }
      } else if (fallback_deferred_f32_merge) {
        GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_merge_two_f32(
            handle->nlocal, half_dt_ftm2v, handle->cluster_nb.d_f_f32, handle->pme.d_f_pme_f32,
            handle->d_f, handle->d_inv_mass, handle->d_v, handle->stream));
      } else {
        GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2(
            handle->nlocal, half_dt_ftm2v, handle->d_inv_mass, handle->d_f, handle->d_v,
            handle->stream));
      }
      if (has_cons) handle->apply_velocity_constraints();
      if (use_csvr) {
        if (!fuse_ke) {
          gmd::dev::zero_async(handle->d_ke, 1, handle->stream, "md.zero_ke");
          GMD_CUDA_TRY(gmd::compiled_loops::launch_kinetic_energy(
              handle->nlocal, gmd::kMvv2e, handle->d_mass, handle->d_v, handle->d_ke,
              handle->stream));
        }
        GMD_CUDA_TRY(gmd::compiled_aux::launch_compute_csvr_alpha(
            handle->d_ke, target_ke, ndof, dt_over_tau, seed, handle->d_thermo_rng_step,
            handle->d_csvr_alpha, 1u, 1u, 0, handle->stream));
        GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_velocities(
            handle->nlocal, 1.0, handle->d_csvr_alpha, handle->d_v, handle->stream));
      }
    }

    if (need_baro) {
      // Fuse PE + virial + constraint virial + KE tensor (+ skin rebuild flag) into ONE readback.
      GMD_CUDA_TRY(gmd::compiled_loops::launch_kinetic_tensor6(
          handle->nlocal, gmd::kMvv2e, handle->d_mass, handle->d_v, handle->d_thermo_ev13 + 7,
          handle->stream));
      double* h_baro_ev13 = handle->thermo_ring[0].h_ev13;
      gmd::dev::copy_d2h_async(h_baro_ev13, handle->d_thermo_ev13, 13, handle->stream,
                               "md.baro_ev13");
      const bool check_skin_here = (handle->skin > 0.0 && eff_check_every > 1 && !do_rebuild);
      if (check_skin_here) {
        gmd::dev::copy_d2h_async(handle->h_need_rebuild, handle->d_need_rebuild, 1, handle->stream,
                                 "md.baro_skin");
      }
      gmd::dev::sync_stream(handle->stream, "md.baro_sync");
      if (need_e) pe = async_host_pe + h_baro_ev13[0];
      for (int c = 0; c < 6; ++c) vir6[c] = async_host_vir6[c] + h_baro_ev13[1 + c];
      double ke6_now[6] = {};
      for (int c = 0; c < 6; ++c) ke6_now[c] = h_baro_ev13[7 + c];
      const bool baro_skin_triggered = check_skin_here && (*handle->h_need_rebuild != 0);

      const double dt_baro_fs = dt_fs * static_cast<double>(baro_every);
      const gmd::CRescaleStep bstep = gmd::compute_crescale_step(
          handle->cell, ke6_now, vir6, *stage, temp_k, dt_baro_fs, tau_p_fs, beta_t, rng);
      handle->sync_arrays_from_cell();
      press_bar = bstep.press_iso_bar;
      for (int c = 0; c < 6; ++c) press6_bar[c] = bstep.press6_bar[c];
      GMD_CUDA_TRY(gmd::compiled_loops::launch_affine_scale_cell(
          handle->nlocal, handle->lo[0], handle->lo[1], handle->lo[2], bstep.m00, bstep.m11,
          bstep.m22, bstep.m01, bstep.m02, bstep.m12, bstep.im00, bstep.im11, bstep.im22,
          bstep.im10, bstep.im20, bstep.im21, handle->d_x, handle->d_v, handle->stream));
      if (has_cons) {
        handle->project_initial_positions();
        handle->apply_velocity_constraints();
      }
      handle->grid_dirty = true;

      bool img_grew = false;
      const double cell_delta = handle->compute_cell_shift_delta(img_grew);
      const double max_strain = std::max({
          std::fabs(bstep.m00 - 1.0),
          std::fabs(bstep.m11 - 1.0),
          std::fabs(bstep.m22 - 1.0),
          std::fabs(bstep.m01),
          std::fabs(bstep.m02),
          std::fabs(bstep.m12),
      });
      const double l_max = std::max({handle->cell.lx, handle->cell.ly, handle->cell.lz});
      const double step_affine_max = max_strain * l_max;
      const double eff_hs = std::max(0.0, 0.5 * (handle->skin - cell_delta));
      eff_half_skin_sq = eff_hs * eff_hs;
      handle->upload_step_cell(eff_half_skin_sq);

      if (handle->skin <= 0.0 || bstep.tilt_flipped || img_grew || baro_skin_triggered ||
          cell_delta >= 0.55 * handle->skin || step_affine_max >= 0.25 * handle->skin) {
        force_rebuild_next = true;
      } else {
        GMD_CUDA_TRY(gmd::compiled_ops::launch_check_skin_rebuild_dense(
            handle->nlocal, eff_half_skin_sq, handle->d_inv_mass, handle->d_x_hold, handle->d_x,
            handle->d_need_rebuild,
            handle->water_nb.active ? handle->water_nb.d_skip_skin : nullptr, nullptr, nullptr,
            static_cast<uint32_t>(blk_n), 256u, 0, handle->stream));
        check_skin_next = true;
      }
    }

    if (need_traj) {
      dump_traj_frame(prod_step, static_cast<double>(prod_step) * dt_fs, pe);
    }

    if (async_thermo) {
      GMD_CUDA_TRY(gmd::compiled_loops::launch_kinetic_tensor6(
          handle->nlocal, gmd::kMvv2e, handle->d_mass, handle->d_v, handle->d_thermo_ev13 + 7,
          handle->stream));
      drain_thermo_ready();
      if (thermo_head - thermo_tail >= gmd_engine_t::kThermoRingSlots) {
        const auto& oldest = handle->thermo_ring[thermo_tail % gmd_engine_t::kThermoRingSlots];
        gmd::dev::sync_event(oldest.ev, "md.thermo_ring_sync");
        consume_thermo_slot(thermo_tail);
        ++thermo_tail;
      }
      auto& sl = handle->thermo_ring[thermo_head % gmd_engine_t::kThermoRingSlots];
      sl.step = step;
      sl.in_prod = in_prod;
      sl.has_virial = need_v;
      sl.vol = handle->cell.volume();
      sl.host_pe_offset = async_host_pe;
      for (int c = 0; c < 6; ++c) sl.host_vir_offset[c] = async_host_vir6[c];
      sl.print_line =
          (verbose && stage->thermo_every > 0 &&
           ((in_prod && (prod_step % stage->thermo_every == 0 || prod_step == stage->steps)) ||
            (!in_prod && step == stage->warmup)));
      gmd::dev::copy_d2h_async(sl.h_ev13, handle->d_thermo_ev13, 13, handle->stream,
                               "md.thermo_ev13");
      gmd::dev::record_event(sl.ev, handle->stream, "md.thermo_record");
      ++thermo_head;
    } else if (need_thermo) {
      flush_thermo_all();
      double ke6_t[6] = {};
      handle->compute_ke_tensor6_sync(ke6_t);
      const double ke = 0.5 * (ke6_t[0] + ke6_t[1] + ke6_t[2]);
      const double etot = pe + ke;
      const double temp = 2.0 * ke / (static_cast<double>(ndof) * gmd::kBoltzEv);
      last_pe = pe;
      last_ke = ke;
      last_temp = temp;
      if (need_v) {
        const double vol = handle->cell.volume();
        const double conv = gmd::kEvAng3ToBar / vol;
        for (int c = 0; c < 6; ++c) press6_bar[c] = (ke6_t[c] + vir6[c]) * conv;
        press_bar = (press6_bar[0] + press6_bar[1] + press6_bar[2]) / 3.0;
      }
      if (in_prod) {
        prod_etot_min = std::min(prod_etot_min, etot);
        prod_etot_max = std::max(prod_etot_max, etot);
        ++prod_thermo_samples;
      }
      if (verbose && stage->thermo_every > 0 &&
          ((in_prod && (prod_step % stage->thermo_every == 0 || prod_step == stage->steps)) ||
           (!in_prod && step == stage->warmup))) {
        std::printf("Step %lld Temp %.6f PotEng %.10f KinEng %.10f TotEng %.10f\n",
                    static_cast<long long>(step), temp, pe, ke, etot);
        std::fflush(stdout);
      }
    } else if (thermo_tail < thermo_head) {
      drain_thermo_ready();
    }
    maybe_report_md_progress(step, in_prod, prod_step);
  }

  if (stage->dump_forces_path && stage->dump_forces_path[0]) {
    std::vector<double> hf(static_cast<size_t>(handle->nlocal) * 3);
    gmd::dev::copy_d2h_async(hf.data(), handle->d_f, hf.size(), handle->stream, "md.dump_f");
    gmd::dev::sync_stream(handle->stream, "md.dump_f_sync");
    std::ofstream ofs(stage->dump_forces_path);
    ofs << std::setprecision(16);
    for (int32_t i = 0; i < handle->nlocal; ++i) {
      ofs << handle->h_atom_ids[i] << " " << hf[3 * i + 0] << " " << hf[3 * i + 1] << " "
          << hf[3 * i + 2] << "\n";
    }
  }

  gmd::dev::sync_stream(handle->stream, "md.final_sync");
  flush_thermo_all();
  const double wall_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prod_start).count();
  const double ms_step =
      (stage->steps > 0) ? (wall_s * 1000.0 / static_cast<double>(stage->steps)) : 0.0;
  const double ns_day =
      (wall_s > 0.0 && stage->steps > 0)
          ? (static_cast<double>(stage->steps) * dt_fs * 1e-6 * 86400.0 / wall_s)
          : 0.0;
  const double drift_mev =
      (prod_thermo_samples >= 2)
          ? ((prod_etot_max - prod_etot_min) / static_cast<double>(n_real) * 1000.0)
          : 0.0;

  if (verbose) {
    std::printf(
        "Performance: %.4f ns/day | %.4f ms/step | wall=%.4f s | steps=%lld | rebuilds=%lld | "
        "NVE_drift=%.6f meV/atom\n",
        ns_day, ms_step, wall_s, static_cast<long long>(stage->steps),
        static_cast<long long>(rebuild_count), drift_mev);
    std::fflush(stdout);
  }

  res.steps_completed = stage->steps;
  res.rebuilds = rebuild_count;
  res.wall_seconds = wall_s;
  res.ms_per_step = ms_step;
  res.ns_per_day = ns_day;
  res.final_pe_ev = last_pe;
  res.final_ke_ev = last_ke;
  res.final_temp_k = last_temp;
  res.final_press_bar = press_bar;
  res.final_volume_ang3 = handle->cell.volume();
  res.nve_drift_mev_per_atom = drift_mev;
  for (int c = 0; c < 6; ++c) {
    res.virial6_ev[c] = vir6[c];
    res.final_press6_bar[c] = press6_bar[c];
  }
  for (int a = 0; a < 3; ++a) {
    res.final_box_ang[a] = handle->box[a];
    res.final_tilt_ang[a] = handle->tilt[a];
  }
}

}  // namespace gmd

#endif  // GMD_HAS_GPU
