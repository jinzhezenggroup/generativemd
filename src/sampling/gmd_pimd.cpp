// SPDX-License-Identifier: GPL-3.0-or-later
// Ring-Polymer Path-Integral MD (`gmd_pimd_*`) C ABI implementation, compiled as pure C++17.

#include "generativemd/gmd_c_api.h"

#include "gmd_comm.hpp"
#include "gmd_formats.hpp"
#include "gmd_internal.hpp"
#include "gmd_pimd.hpp"

#ifdef GMD_HAS_CUDA
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {

// ============================================================================
// Ring-Polymer Path-Integral Molecular Dynamics C ABI Implementation
// ============================================================================
struct gmd_pimd_t {
  gmd::PimdEngine eng;
};

const char* gmd_pimd_last_error(gmd_pimd_handle_t handle) {
  return handle ? handle->eng.last_error.c_str() : gmd::last_global_error().c_str();
}

void gmd_pimd_destroy(gmd_pimd_handle_t handle) { delete handle; }

int32_t gmd_pimd_create(const gmd_system_desc_t* sys,
                        const gmd_potential_desc_t* pot,
                        const gmd_pimd_desc_t* desc,
                        gmd_pimd_handle_t* out_handle) {
  return gmd_pimd_create_dist(sys, pot, desc, nullptr, out_handle);
}

int32_t gmd_pimd_create_dist(const gmd_system_desc_t* sys,
                             const gmd_potential_desc_t* pot,
                             const gmd_pimd_desc_t* desc,
                             gmd_comm_handle_t bead_comm,
                             gmd_pimd_handle_t* out_handle) {
  if (!sys || !pot || !desc || !out_handle || sys->n_atoms <= 0 || desc->n_beads <= 0) {
    gmd::last_global_error() = "Invalid arguments to gmd_pimd_create";
    return 1;
  }
  *out_handle = nullptr;
  auto wrap = std::make_unique<gmd_pimd_t>();
  auto& pe = wrap->eng;

  try {
    pe.n_atoms = sys->n_atoms;
    pe.n_beads = desc->n_beads;
    pe.mode = desc->mode;
    pe.pile_global_centroid = (desc->pile_global_centroid != 0);
    pe.temp_k = (desc->temp_k > 0.0) ? desc->temp_k : 300.0;
    pe.temp_rp_k = static_cast<double>(pe.n_beads) * pe.temp_k;
    pe.dt_fs = (desc->dt_fs > 0.0) ? desc->dt_fs : 0.25;
    pe.dt_ps = pe.dt_fs * 1e-3;
    pe.tau_centroid_fs = (desc->tau_centroid_fs > 0.0) ? desc->tau_centroid_fs : 50.0;
    pe.cmd_gamma = (desc->cmd_adiabatic_gamma > 1.0) ? desc->cmd_adiabatic_gamma : 4.0;
    pe.omega_p = (static_cast<double>(pe.n_beads) * gmd::kBoltzEv * pe.temp_k) /
                 gmd::PimdEngine::kHbarEvPs;
    pe.seed = (desc->seed != 0) ? desc->seed : 12345ULL;

    for (int a = 0; a < 3; ++a) {
      pe.lo[a] = sys->lo[a];
      pe.box[a] = sys->box[a];
      pe.pbc[a] = sys->pbc[a] ? 1 : 0;
    }
    pe.species_names.resize(sys->n_species);
    for (int32_t s = 0; s < sys->n_species; ++s) {
      pe.species_names[s] = sys->species_names[s] ? sys->species_names[s] : "";
    }
    pe.atom_species.assign(sys->atom_species, sys->atom_species + pe.n_atoms);
    pe.mass.assign(sys->masses, sys->masses + pe.n_atoms);
    if (pot->topology && pot->topology->n_vsites > 0 && pot->topology->vsite_atoms) {
      for (int32_t s = 0; s < pot->topology->n_vsites; ++s) {
        const int32_t iv = pot->topology->vsite_atoms[4 * s + 0];
        if (iv >= 0 && iv < pe.n_atoms) pe.mass[iv] = 0.0;
      }
    }
    pe.is_real.assign(pe.n_atoms, 0);
    pe.n_real_atoms = 0;
    for (int32_t i = 0; i < pe.n_atoms; ++i) {
      if (pe.mass[i] > 0.0) {
        pe.is_real[i] = 1;
        ++pe.n_real_atoms;
      }
    }

    pe.build_normal_modes_and_thermostat();

    const int32_t P = pe.n_beads;
    const size_t n3 = static_cast<size_t>(pe.n_atoms) * 3;
    pe.q_nm.assign(P, std::vector<double>(n3, 0.0));
    pe.v_nm.assign(P, std::vector<double>(n3, 0.0));
    pe.f_nm.assign(P, std::vector<double>(n3, 0.0));
    pe.q_bead.assign(P, std::vector<double>(n3, 0.0));
    pe.f_bead.assign(P, std::vector<double>(n3, 0.0));
    pe.pe_bead.assign(P, 0.0);

    std::mt19937_64 rng(pe.seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    const double sqrt_p = std::sqrt(static_cast<double>(P));
    for (size_t idx = 0; idx < n3; ++idx) {
      pe.q_nm[0][idx] = sqrt_p * sys->positions[idx];
    }
    for (int32_t k = 1; k < P; ++k) {
      const double wk = pe.omega_phys_k[k];
      for (int32_t i = 0; i < pe.n_atoms; ++i) {
        if (!pe.is_real[i] || wk <= 0.0) continue;
        const double sigma_q =
            std::sqrt(gmd::kBoltzEv * pe.temp_rp_k / (gmd::kMvv2e * pe.mass[i])) / wk;
        pe.q_nm[k][3 * i + 0] = sigma_q * norm(rng);
        pe.q_nm[k][3 * i + 1] = sigma_q * norm(rng);
        pe.q_nm[k][3 * i + 2] = sigma_q * norm(rng);
      }
    }
    pe.draw_initial_thermal_velocities(rng);

    if (bead_comm && bead_comm->impl && bead_comm->impl->size() > 1) {
      pe.bead_comm = bead_comm->impl;
      const int32_t R = pe.bead_comm->size();
      const int32_t rk = pe.bead_comm->rank();
      const int32_t b_beg = static_cast<int32_t>((static_cast<int64_t>(P) * rk) / R);
      const int32_t b_end = static_cast<int32_t>((static_cast<int64_t>(P) * (rk + 1)) / R);
      for (int32_t j = b_beg; j < b_end; ++j) pe.owned_beads.push_back(j);

      for (int32_t k = 0; k < P; ++k) {
        pe.bead_comm->bcast_raw(pe.q_nm[k].data(), n3 * sizeof(double), 0);
        pe.bead_comm->bcast_raw(pe.v_nm[k].data(), n3 * sizeof(double), 0);
      }
    } else {
      for (int32_t j = 0; j < P; ++j) pe.owned_beads.push_back(j);
    }

    int n_cuda_devs = 0;
#ifdef GMD_HAS_CUDA
    if (cudaGetDeviceCount(&n_cuda_devs) != cudaSuccess) n_cuda_devs = 0;
#endif

    pe.bead_engines.assign(P, nullptr);
    for (size_t local_idx = 0; local_idx < pe.owned_beads.size(); ++local_idx) {
      const int32_t j = pe.owned_beads[local_idx];
      gmd_exec_options_t ex{};
      ex.backend = (desc->backend && desc->backend[0]) ? desc->backend : "auto";
      ex.num_threads = (desc->threads_per_bead > 0) ? desc->threads_per_bead : 1;
      if (desc->n_devices > 0 && desc->device_ids) {
        ex.device_id = desc->device_ids[j % desc->n_devices];
      } else if (pe.bead_comm && n_cuda_devs > 0) {
        ex.device_id = pe.bead_comm->local_rank() % n_cuda_devs;
      } else {
        ex.device_id = 0;
      }
      if (gmd_engine_create_ex(sys, pot, &ex, &pe.bead_engines[j]) != 0) {
        throw std::runtime_error(gmd_engine_last_error(nullptr));
      }
    }

    pe.evaluate_all_beads();
    *out_handle = wrap.release();
    return 0;
  } catch (const std::exception& ex) {
    gmd::last_global_error() = ex.what();
    return 1;
  }
}

int32_t gmd_pimd_get_centroid_positions(gmd_pimd_handle_t handle, double* out_xyz) {
  if (!handle || !out_xyz) return 1;
  const auto& pe = handle->eng;
  const double inv_sqrt_p = 1.0 / std::sqrt(static_cast<double>(pe.n_beads));
  for (int32_t k = 0; k < 3 * pe.n_atoms; ++k) {
    out_xyz[k] = pe.q_nm[0][k] * inv_sqrt_p;
  }
  return 0;
}

int32_t gmd_pimd_get_bead_positions(gmd_pimd_handle_t handle, int32_t bead_idx, double* out_xyz) {
  if (!handle || !out_xyz) return 1;
  auto& pe = handle->eng;
  if (bead_idx < 0 || bead_idx >= pe.n_beads) return 1;
  pe.transform_nm_to_beads(pe.q_nm, pe.q_bead);
  std::memcpy(out_xyz, pe.q_bead[bead_idx].data(),
              static_cast<size_t>(pe.n_atoms) * 3 * sizeof(double));
  return 0;
}

int32_t gmd_pimd_set_bead_positions(gmd_pimd_handle_t handle,
                                    int32_t bead_idx,
                                    const double* xyz) {
  if (!handle || !xyz) return 1;
  auto& pe = handle->eng;
  if (bead_idx < 0 || bead_idx >= pe.n_beads) return 1;
  try {
    pe.transform_nm_to_beads(pe.q_nm, pe.q_bead);
    std::memcpy(pe.q_bead[bead_idx].data(), xyz,
                static_cast<size_t>(pe.n_atoms) * 3 * sizeof(double));
    pe.transform_beads_to_nm(pe.q_bead, pe.q_nm);
    pe.evaluate_all_beads();
    return 0;
  } catch (const std::exception& ex) {
    pe.last_error = ex.what();
    return 1;
  }
}

int32_t gmd_pimd_run(gmd_pimd_handle_t handle,
                     int64_t warmup_steps,
                     int64_t production_steps,
                     int64_t sample_every,
                     const char* centroid_traj_path,
                     int64_t traj_every,
                     double* out_times_ps,
                     double* out_pot_ev,
                     double* out_ke_virial_ev,
                     double* out_ke_prim_ev,
                     double* out_rg_ang,
                     double* out_rp_ham_ev,
                     int64_t max_samples,
                     int32_t verbose,
                     gmd_pimd_result_t* out_result) {
  if (!handle) return 1;
  auto& pe = handle->eng;
  try {
    const int64_t samp_ev = std::max<int64_t>(1, sample_every);
    std::mt19937_64 rng(pe.seed ^ 0x517cc1b727220a95ULL);
    pe.seed = rng();

    const bool is_root = (!pe.bead_comm || pe.bead_comm->rank() == 0);
    if (!is_root) verbose = 0;

    std::unique_ptr<gmd::TrajectoryWriter> traj;
    if (is_root && centroid_traj_path && centroid_traj_path[0] && traj_every > 0) {
      traj = std::make_unique<gmd::TrajectoryWriter>(centroid_traj_path, pe.n_atoms, pe.dt_fs, false);
    }
    std::vector<double> centroid_x(static_cast<size_t>(pe.n_atoms) * 3);
    std::vector<double> centroid_v(static_cast<size_t>(pe.n_atoms) * 3);
    const double inv_sqrt_p = 1.0 / std::sqrt(static_cast<double>(pe.n_beads));

    int64_t n_rec = 0;
    double sum_v = 0.0, sum_kcv = 0.0, sum_kpr = 0.0, sum_rg = 0.0;
    double ham_min = 1e300, ham_max = -1e300;
    int64_t ham_samples = 0;

    auto t_prod_start = std::chrono::steady_clock::now();
    const int64_t total_steps = warmup_steps + production_steps;

    for (int64_t step = 1; step <= total_steps; ++step) {
      if (step == warmup_steps + 1) {
        t_prod_start = std::chrono::steady_clock::now();
      }

      if (is_root) {
        pe.apply_pile_half_step(rng);
        pe.apply_force_kick_half_step();
        pe.apply_free_ring_polymer_step();
      }
      pe.evaluate_all_beads();
      if (is_root) {
        pe.apply_force_kick_half_step();
        pe.apply_pile_half_step(rng);
      }

      if (step > warmup_steps) {
        const int64_t pstep = step - warmup_steps;
        if (traj && (pstep % traj_every == 0)) {
          for (int32_t k = 0; k < 3 * pe.n_atoms; ++k) {
            centroid_x[k] = pe.q_nm[0][k] * inv_sqrt_p;
            centroid_v[k] = pe.v_nm[0][k] * inv_sqrt_p;
          }
          double vb = 0.0;
          for (double eb : pe.pe_bead) vb += eb;
          vb /= static_cast<double>(pe.n_beads);
          traj->write_frame(pstep, static_cast<double>(pstep) * pe.dt_fs, vb,
                            pe.lo, pe.box, pe.pbc, pe.species_names, pe.atom_species,
                            centroid_x.data(), centroid_v.data());
        }

        if (is_root && (pstep % samp_ev == 0)) {
          double v_bar = 0.0, k_cv = 0.0, k_pr = 0.0, rg = 0.0, rp_ham = 0.0;
          pe.compute_quantum_observables(v_bar, k_cv, k_pr, rg, rp_ham);
          sum_v += v_bar;
          sum_kcv += k_cv;
          sum_kpr += k_pr;
          sum_rg += rg;
          ham_min = std::min(ham_min, rp_ham);
          ham_max = std::max(ham_max, rp_ham);
          ++ham_samples;

          if (n_rec < max_samples) {
            if (out_times_ps) out_times_ps[n_rec] = static_cast<double>(pstep) * pe.dt_ps;
            if (out_pot_ev) out_pot_ev[n_rec] = v_bar;
            if (out_ke_virial_ev) out_ke_virial_ev[n_rec] = k_cv;
            if (out_ke_prim_ev) out_ke_prim_ev[n_rec] = k_pr;
            if (out_rg_ang) out_rg_ang[n_rec] = rg;
            if (out_rp_ham_ev) out_rp_ham_ev[n_rec] = rp_ham;
          }
          ++n_rec;
        }
      }
    }

    if (pe.bead_comm && pe.bead_comm->size() > 1) {
      const size_t n3 = static_cast<size_t>(pe.n_atoms) * 3;
      for (int32_t k = 0; k < pe.n_beads; ++k) {
        pe.bead_comm->bcast_raw(pe.q_nm[k].data(), n3 * sizeof(double), 0);
        pe.bead_comm->bcast_raw(pe.v_nm[k].data(), n3 * sizeof(double), 0);
      }
      pe.bead_comm->bcast_raw(&n_rec, sizeof(int64_t), 0);
      pe.bead_comm->bcast_raw(&ham_samples, sizeof(int64_t), 0);
      double stats6[6] = {sum_v, sum_kcv, sum_kpr, sum_rg, ham_min, ham_max};
      pe.bead_comm->bcast_raw(stats6, sizeof(stats6), 0);
      sum_v = stats6[0];
      sum_kcv = stats6[1];
      sum_kpr = stats6[2];
      sum_rg = stats6[3];
      ham_min = stats6[4];
      ham_max = stats6[5];
      const int64_t n_copy =
          std::min<int64_t>(n_rec, max_samples > 0 ? max_samples : static_cast<int64_t>(0));
      if (n_copy > 0) {
        if (out_times_ps) pe.bead_comm->bcast_raw(out_times_ps, n_copy * sizeof(double), 0);
        if (out_pot_ev) pe.bead_comm->bcast_raw(out_pot_ev, n_copy * sizeof(double), 0);
        if (out_ke_virial_ev) pe.bead_comm->bcast_raw(out_ke_virial_ev, n_copy * sizeof(double), 0);
        if (out_ke_prim_ev) pe.bead_comm->bcast_raw(out_ke_prim_ev, n_copy * sizeof(double), 0);
        if (out_rg_ang) pe.bead_comm->bcast_raw(out_rg_ang, n_copy * sizeof(double), 0);
        if (out_rp_ham_ev) pe.bead_comm->bcast_raw(out_rp_ham_ev, n_copy * sizeof(double), 0);
      }
    }

    const double wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prod_start).count();
    const double ns_day =
        (wall_s > 0.0 && production_steps > 0)
            ? (static_cast<double>(production_steps) * pe.dt_fs * 1e-6 * 86400.0 / wall_s)
            : 0.0;
    const double denom = static_cast<double>(std::max<int64_t>(1, ham_samples));
    const double mean_v = sum_v / denom;
    const double mean_kcv = sum_kcv / denom;
    const double mean_kpr = sum_kpr / denom;
    const double mean_rg = sum_rg / denom;
    const double drift_mev =
        (ham_samples >= 2)
            ? ((ham_max - ham_min) / static_cast<double>(std::max(1, pe.n_real_atoms)) * 1000.0)
            : 0.0;

    if (verbose) {
      std::printf(
          "[gmd:pimd] P=%d mode=%d T=%.1f K | <V>=%.6f eV <K_cv>=%.6f eV <E_tot>=%.6f eV "
          "R_g=%.4f A | %.3f ns/day\n",
          pe.n_beads, pe.mode, pe.temp_k, mean_v, mean_kcv, mean_v + mean_kcv, mean_rg, ns_day);
    }

    if (out_result) {
      gmd_pimd_result_t r{};
      r.steps_completed = production_steps;
      r.n_samples_recorded = std::min(n_rec, max_samples > 0 ? max_samples : n_rec);
      r.wall_seconds = wall_s;
      r.ns_per_day = ns_day;
      r.mean_potential_ev = mean_v;
      r.mean_quantum_ke_virial_ev = mean_kcv;
      r.mean_quantum_ke_prim_ev = mean_kpr;
      r.mean_quantum_total_ev = mean_v + mean_kcv;
      r.mean_radius_of_gyration_ang = mean_rg;
      r.rp_hamiltonian_drift_mev_per_atom = drift_mev;
      *out_result = r;
    }
    return 0;
  } catch (const std::exception& ex) {
    pe.last_error = ex.what();
    return 1;
  }
}

}  // extern "C"
