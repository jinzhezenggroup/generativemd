// SPDX-License-Identifier: GPL-3.0-or-later
// Universal Ring-Polymer Path-Integral Molecular Dynamics Engine (`gmd_pimd_*`) for GenerativeMD.
//
// Unifies four nuclear-quantum-effect (NQE) dynamics algorithms in one exact normal-mode OBABO
// propagator (Ceriotti, Parrinello, Markland & Manolopoulos, J. Chem. Phys. 133, 124104 (2010)):
//   1. PIMD  (`GMD_PIMD_THERMOSTATTED`): Equilibrium Path-Integral MD with PILE-L / PILE-G normal-mode
//                                        thermostats (exact quantum ZPE, RDF, heat capacity, isotope effects)
//   2. RPMD  (`GMD_PIMD_RPMD`):          Microcanonical Ring-Polymer MD (Craig & Manolopoulos 2004;
//                                        exact conserved isomorphic Hamiltonian H_P, quantum rates/diffusion)
//   3. TRPMD (`GMD_PIMD_TRPMD`):         Thermostatted RPMD (Rossi, Ceriotti & Manolopoulos 2014;
//                                        critically damped internal modes + free centroid for IR/VDOS)
//   4. CMD   (`GMD_PIMD_CMD`):           Partially Adiabatic Centroid MD (Hone, Rossky & Voth 2006;
//                                        adiabatic mass-scaled internal modes + free physical centroid)
//
// Potential-agnostic: evaluates the P Trotter beads concurrently across multiple GPUs, CUDA streams,
// or multi-core OpenMP threads via `gmd_engine_handle_t`, supporting all 18 compiled MLIP/FF `.so`
// frontends as well as GROMACS/AMBER/DMFF molecular topologies with PME & Virtual Sites.

#ifndef GENERATIVEMD_GMD_PIMD_HPP
#define GENERATIVEMD_GMD_PIMD_HPP

#include <omp.h>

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

#include "generativemd/gmd_c_api.h"
#include "gmd_comm.hpp"
#include "gmd_formats.hpp"
#include "gmd_kernels.cuh"

namespace gmd {

struct PimdEngine {
  // hbar in eV * ps (6.582119569e-16 eV*s = 6.582119569e-4 eV*ps)
  static constexpr double kHbarEvPs = 6.582119569e-4;

  std::string last_error;

  int32_t n_atoms = 0;
  int32_t n_real_atoms = 0;
  int32_t n_beads = 1;
  int32_t mode = GMD_PIMD_THERMOSTATTED;
  bool pile_global_centroid = true;

  double temp_k = 300.0;       // Physical temperature T [K]
  double temp_rp_k = 300.0;    // Ring-polymer isomorphic temperature P * T [K]
  double dt_fs = 0.25;
  double dt_ps = 2.5e-4;
  double tau_centroid_fs = 50.0;
  double cmd_gamma = 4.0;
  double omega_p = 0.0;        // P * k_B * T / hbar [1/ps]

  double lo[3] = {0.0, 0.0, 0.0};
  double box[3] = {100.0, 100.0, 100.0};
  int32_t pbc[3] = {1, 1, 1};
  std::vector<std::string> species_names;
  std::vector<int32_t> atom_species;
  std::vector<double> mass;      // [n_atoms] physical mass [amu]
  std::vector<uint8_t> is_real;  // [n_atoms] 1 if mass > 0 else 0 (virtual site)

  uint64_t seed = 12345ULL;

  // Orthogonal P x P normal-mode matrix C[j * P + k]:
  //   q_nm[k] = sum_j C[j, k] * q_bead[j],   q_bead[j] = sum_k C[j, k] * q_nm[k]
  std::vector<double> c_mat;
  std::vector<double> omega_phys_k;  // [P] physical ring-polymer mode frequencies [1/ps]
  std::vector<double> omega_prop_k;  // [P] dynamical propagation frequencies [1/ps] (= gamma_ad * omega_P in PA-CMD)
  std::vector<double> mass_scale_k;  // [P] dynamical mass multiplier m_{i,k} / m_i (= 1 except PA-CMD k>0)
  std::vector<double> c1_k;          // [P] exp(-0.5 * dt * gamma_k) for half-step O
  std::vector<double> c2_base_k;     // [P] sqrt((1 - c1_k^2) * k_B * T_rp / kMvv2e)

  // State arrays:
  //   q_nm, v_nm, f_nm: [P][3 * n_atoms] in normal-mode coordinates (continuous / PBC-unwrapped!)
  //   q_bead, f_bead:   [P][3 * n_atoms] in Cartesian bead coordinates
  std::vector<std::vector<double>> q_nm;
  std::vector<std::vector<double>> v_nm;
  std::vector<std::vector<double>> f_nm;
  std::vector<std::vector<double>> q_bead;
  std::vector<std::vector<double>> f_bead;
  std::vector<double> pe_bead;

  // P independent force engines (CUDA GPU handles or OpenMP CPU handles; in distributed mode only
  // `owned_beads` are instantiated on each rank in `bead_comm`)
  std::vector<gmd_engine_handle_t> bead_engines;
  std::shared_ptr<CommBackend> bead_comm;
  std::vector<int32_t> owned_beads;

  ~PimdEngine() { destroy(); }

  void destroy() {
    for (auto h : bead_engines) {
      if (h) gmd_engine_destroy(h);
    }
    bead_engines.clear();
  }

  void build_normal_modes_and_thermostat() {
    const int32_t P = n_beads;
    c_mat.assign(static_cast<size_t>(P) * P, 0.0);
    omega_phys_k.assign(P, 0.0);
    omega_prop_k.assign(P, 0.0);
    mass_scale_k.assign(P, 1.0);
    c1_k.assign(P, 1.0);
    c2_base_k.assign(P, 0.0);

    const double inv_sqrt_p = 1.0 / std::sqrt(static_cast<double>(P));
    const double sqrt_2_over_p = std::sqrt(2.0 / static_cast<double>(P));

    // Standard real orthogonal DFT normal-mode basis C_{j, k}:
    //   col 0: centroid (k = 0)
    //   cols 2m-1, 2m: cos/sin pair for mode m = 1 .. (P-1)/2
    //   col P-1 (when P even): Nyquist alternating mode m = P/2
    for (int32_t j = 0; j < P; ++j) {
      c_mat[j * P + 0] = inv_sqrt_p;
    }
    omega_phys_k[0] = 0.0;

    const int32_t n_pairs = (P - 1) / 2;
    for (int32_t m = 1; m <= n_pairs; ++m) {
      const int32_t c_cos = 2 * m - 1;
      const int32_t c_sin = 2 * m;
      const double wk = 2.0 * omega_p * std::sin(kPi * static_cast<double>(m) / static_cast<double>(P));
      omega_phys_k[c_cos] = wk;
      omega_phys_k[c_sin] = wk;
      for (int32_t j = 0; j < P; ++j) {
        const double ang = 2.0 * kPi * static_cast<double>(j * m) / static_cast<double>(P);
        c_mat[j * P + c_cos] = sqrt_2_over_p * std::cos(ang);
        c_mat[j * P + c_sin] = sqrt_2_over_p * std::sin(ang);
      }
    }
    if ((P % 2) == 0 && P >= 2) {
      const int32_t c_nyq = P - 1;
      omega_phys_k[c_nyq] = 2.0 * omega_p;
      for (int32_t j = 0; j < P; ++j) {
        c_mat[j * P + c_nyq] = ((j % 2) == 0 ? 1.0 : -1.0) * inv_sqrt_p;
      }
    }

    // Mode dynamical masses, propagation frequencies, and PILE friction rates gamma_k [1/ps].
    const double omega_ad = std::max(1.5, cmd_gamma) * std::max(omega_p, 1.0);
    for (int32_t k = 0; k < P; ++k) {
      if (k == 0) {
        omega_prop_k[0] = 0.0;
        mass_scale_k[0] = 1.0;
        double gamma0_ps = 0.0;
        if (mode == GMD_PIMD_THERMOSTATTED && !pile_global_centroid) {
          gamma0_ps = (tau_centroid_fs > 0.0) ? (1000.0 / tau_centroid_fs) : 20.0;
        }
        c1_k[0] = (gamma0_ps > 0.0) ? std::exp(-0.5 * dt_ps * gamma0_ps) : 1.0;
      } else {
        if (mode == GMD_PIMD_CMD) {
          // Partially Adiabatic CMD (Hone, Rossky & Voth 2006):
          // Keep spring constant kappa_k = m * omega_phys_k^2 exact, scale dynamical mass
          // m_{i,k} = m_i * (omega_phys_k / omega_ad)^2 so sqrt(kappa_k / m_{i,k}) == omega_ad!
          mass_scale_k[k] = (omega_phys_k[k] / omega_ad) * (omega_phys_k[k] / omega_ad);
          omega_prop_k[k] = omega_ad;
          const double gamma_k = 0.5 * omega_ad;
          c1_k[k] = std::exp(-0.5 * dt_ps * gamma_k);
        } else {
          mass_scale_k[k] = 1.0;
          omega_prop_k[k] = omega_phys_k[k];
          double gamma_k = 0.0;
          if (mode == GMD_PIMD_THERMOSTATTED) {
            gamma_k = 2.0 * omega_phys_k[k];  // Optimal PILE critical damping
          } else if (mode == GMD_PIMD_TRPMD) {
            gamma_k = 1.0 * omega_phys_k[k];  // Rossi-Ceriotti-Manolopoulos lambda=0.5 TRPMD
          }
          c1_k[k] = (gamma_k > 0.0) ? std::exp(-0.5 * dt_ps * gamma_k) : 1.0;
        }
      }
      c2_base_k[k] =
          std::sqrt(std::max(0.0, 1.0 - c1_k[k] * c1_k[k]) * kBoltzEv * temp_rp_k / kMvv2e);
    }
  }

  void transform_beads_to_nm(const std::vector<std::vector<double>>& src_bead,
                             std::vector<std::vector<double>>& dst_nm) const {
    const int32_t P = n_beads;
    const int32_t n3 = 3 * n_atoms;
    #pragma omp parallel for schedule(static)
    for (int32_t idx = 0; idx < n3; ++idx) {
      for (int32_t k = 0; k < P; ++k) {
        double acc = 0.0;
        for (int32_t j = 0; j < P; ++j) {
          acc += c_mat[j * P + k] * src_bead[j][idx];
        }
        dst_nm[k][idx] = acc;
      }
    }
  }

  void transform_nm_to_beads(const std::vector<std::vector<double>>& src_nm,
                             std::vector<std::vector<double>>& dst_bead) const {
    const int32_t P = n_beads;
    const int32_t n3 = 3 * n_atoms;
    #pragma omp parallel for schedule(static)
    for (int32_t idx = 0; idx < n3; ++idx) {
      for (int32_t j = 0; j < P; ++j) {
        double acc = 0.0;
        for (int32_t k = 0; k < P; ++k) {
          acc += c_mat[j * P + k] * src_nm[k][idx];
        }
        dst_bead[j][idx] = acc;
      }
    }
  }

  void evaluate_all_beads() {
    if (!bead_comm || bead_comm->size() <= 1) {
      transform_nm_to_beads(q_nm, q_bead);
      std::string err_msg;

      #pragma omp parallel for num_threads(n_beads) schedule(static)
      for (int32_t j = 0; j < n_beads; ++j) {
        try {
          gmd_engine_handle_t eng = bead_engines[j];
          if (gmd_engine_set_positions(eng, q_bead[j].data()) != 0) {
            throw std::runtime_error(gmd_engine_last_error(eng));
          }
          double pe_j = 0.0;
          if (gmd_engine_eval(eng, &pe_j, f_bead[j].data(), nullptr) != 0) {
            throw std::runtime_error(gmd_engine_last_error(eng));
          }
          pe_bead[j] = pe_j;
        } catch (const std::exception& ex) {
          #pragma omp critical
          {
            if (err_msg.empty()) err_msg = ex.what();
          }
        }
      }
      if (!err_msg.empty()) throw std::runtime_error(err_msg);

      transform_beads_to_nm(f_bead, f_nm);
      return;
    }

    // Multi-node / multi-process distributed bead evaluation across `bead_comm`:
    //   1. Root rank 0 transforms authoritative `q_nm -> q_bead` and broadcasts flat `q_bead`
    //      so every rank evaluates bit-exact coordinates with zero chaotic MPI drift.
    //   2. Each rank concurrently evaluates ONLY its `owned_beads` on its local GPU(s)/CPU cores.
    //   3. One `allreduce_sum_f64` aggregates normal-mode forces `f_nm` and `pe_bead` across ranks.
    const int32_t P = n_beads;
    const size_t n3 = static_cast<size_t>(n_atoms) * 3;
    std::vector<double> flat_q(static_cast<size_t>(P) * n3);
    if (bead_comm->rank() == 0) {
      transform_nm_to_beads(q_nm, q_bead);
      for (int32_t j = 0; j < P; ++j) {
        std::memcpy(flat_q.data() + static_cast<size_t>(j) * n3, q_bead[j].data(),
                    n3 * sizeof(double));
      }
    }
    bead_comm->bcast_raw(flat_q.data(), flat_q.size() * sizeof(double), /*root=*/0);
    if (bead_comm->rank() != 0) {
      for (int32_t j : owned_beads) {
        std::memcpy(q_bead[j].data(), flat_q.data() + static_cast<size_t>(j) * n3,
                    n3 * sizeof(double));
      }
    }

    std::string err_msg;
    const int32_t n_own = static_cast<int32_t>(owned_beads.size());
    if (n_own > 0) {
      #pragma omp parallel for num_threads(n_own) schedule(static)
      for (int32_t idx = 0; idx < n_own; ++idx) {
        const int32_t j = owned_beads[idx];
        try {
          gmd_engine_handle_t eng = bead_engines[j];
          if (gmd_engine_set_positions(eng, q_bead[j].data()) != 0) {
            throw std::runtime_error(gmd_engine_last_error(eng));
          }
          double pe_j = 0.0;
          if (gmd_engine_eval(eng, &pe_j, f_bead[j].data(), nullptr) != 0) {
            throw std::runtime_error(gmd_engine_last_error(eng));
          }
          pe_bead[j] = pe_j;
        } catch (const std::exception& ex) {
          #pragma omp critical
          {
            if (err_msg.empty()) err_msg = ex.what();
          }
        }
      }
    }
    int32_t loc_err = err_msg.empty() ? 0 : 1;
    int32_t glob_err = 0;
    bead_comm->allreduce_max_i32(&loc_err, &glob_err, 1);
    if (glob_err != 0) {
      throw std::runtime_error(err_msg.empty() ? "Remote rank error in distributed PIMD bead eval"
                                               : err_msg);
    }

    const size_t reduce_len = static_cast<size_t>(P) * n3 + static_cast<size_t>(P);
    std::vector<double> partial(reduce_len, 0.0);
    std::vector<double> reduced(reduce_len, 0.0);
    for (int32_t j : owned_beads) {
      partial[static_cast<size_t>(P) * n3 + j] = pe_bead[j];
      const auto& fj = f_bead[j];
      for (int32_t k = 0; k < P; ++k) {
        const double c_jk = c_mat[j * P + k];
        double* dst_k = partial.data() + static_cast<size_t>(k) * n3;
        for (size_t a = 0; a < n3; ++a) {
          dst_k[a] += c_jk * fj[a];
        }
      }
    }
    bead_comm->allreduce_sum_f64(partial.data(), reduced.data(), reduce_len);
    for (int32_t k = 0; k < P; ++k) {
      std::memcpy(f_nm[k].data(), reduced.data() + static_cast<size_t>(k) * n3,
                  n3 * sizeof(double));
    }
    for (int32_t j = 0; j < P; ++j) {
      pe_bead[j] = reduced[static_cast<size_t>(P) * n3 + j];
    }
  }

  void draw_initial_thermal_velocities(std::mt19937_64& rng) {
    std::normal_distribution<double> norm(0.0, 1.0);
    for (int32_t k = 0; k < n_beads; ++k) {
      std::fill(v_nm[k].begin(), v_nm[k].end(), 0.0);
      double px = 0.0, py = 0.0, pz = 0.0, m_tot = 0.0;
      for (int32_t i = 0; i < n_atoms; ++i) {
        if (!is_real[i]) continue;
        const double m_eff = mass[i] * mass_scale_k[k];
        const double sd = std::sqrt(kBoltzEv * temp_rp_k / (kMvv2e * m_eff));
        v_nm[k][3 * i + 0] = sd * norm(rng);
        v_nm[k][3 * i + 1] = sd * norm(rng);
        v_nm[k][3 * i + 2] = sd * norm(rng);
        if (k == 0) {
          px += m_eff * v_nm[0][3 * i + 0];
          py += m_eff * v_nm[0][3 * i + 1];
          pz += m_eff * v_nm[0][3 * i + 2];
          m_tot += m_eff;
        }
      }
      if (k == 0 && n_real_atoms > 1 && m_tot > 0.0) {
        for (int32_t i = 0; i < n_atoms; ++i) {
          if (!is_real[i]) continue;
          v_nm[0][3 * i + 0] -= px / m_tot;
          v_nm[0][3 * i + 1] -= py / m_tot;
          v_nm[0][3 * i + 2] -= pz / m_tot;
        }
      }
    }
  }

  void apply_pile_half_step(std::mt19937_64& rng) {
    if (mode == GMD_PIMD_RPMD) return;
    std::normal_distribution<double> norm(0.0, 1.0);

    // PILE-G global Bussi stochastic velocity rescaling on centroid mode (k = 0) for equilibrium PIMD
    if (mode == GMD_PIMD_THERMOSTATTED && pile_global_centroid) {
      double ke0 = 0.0;
      for (int32_t i = 0; i < n_atoms; ++i) {
        if (!is_real[i]) continue;
        const double vx = v_nm[0][3 * i + 0], vy = v_nm[0][3 * i + 1], vz = v_nm[0][3 * i + 2];
        ke0 += 0.5 * kMvv2e * mass[i] * (vx * vx + vy * vy + vz * vz);
      }
      const int64_t ndof = std::max<int64_t>(1, 3LL * n_real_atoms - (n_real_atoms > 1 ? 3LL : 0LL));
      const double target_ke0 = 0.5 * static_cast<double>(ndof) * kBoltzEv * temp_rp_k;
      const double dt_half_over_tau =
          (tau_centroid_fs > 0.0) ? (0.5 * dt_fs / tau_centroid_fs) : 0.0;
      if (ke0 > 0.0 && dt_half_over_tau > 0.0) {
        const double c = std::exp(-dt_half_over_tau);
        const double r1 = norm(rng);
        double r_sum_sq = 0.0;
        if (ndof > 1) {
          std::gamma_distribution<double> gam(0.5 * static_cast<double>(ndof - 1), 2.0);
          r_sum_sq = gam(rng);
        }
        const double fac = (1.0 - c) * target_ke0 / (static_cast<double>(ndof) * ke0);
        const double ratio = c + fac * (r1 * r1 + r_sum_sq) + 2.0 * r1 * std::sqrt(c * fac);
        const double alpha = std::sqrt(std::max(ratio, 1e-12));
        for (double& val : v_nm[0]) val *= alpha;
      }
    }

    for (int32_t k = 0; k < n_beads; ++k) {
      if (c1_k[k] >= 1.0 - 1e-15) continue;
      const double c1 = c1_k[k];
      const double c2b = c2_base_k[k];
      for (int32_t i = 0; i < n_atoms; ++i) {
        if (!is_real[i]) continue;
        const double m_eff = mass[i] * mass_scale_k[k];
        const double sd = c2b / std::sqrt(m_eff);
        v_nm[k][3 * i + 0] = c1 * v_nm[k][3 * i + 0] + sd * norm(rng);
        v_nm[k][3 * i + 1] = c1 * v_nm[k][3 * i + 1] + sd * norm(rng);
        v_nm[k][3 * i + 2] = c1 * v_nm[k][3 * i + 2] + sd * norm(rng);
      }
    }
  }

  void apply_force_kick_half_step() {
    const double half_dt_ftm2v = 0.5 * dt_ps * kFtm2v;
    for (int32_t k = 0; k < n_beads; ++k) {
      const double ms = mass_scale_k[k];
      auto& vk = v_nm[k];
      const auto& fk = f_nm[k];
      for (int32_t i = 0; i < n_atoms; ++i) {
        if (!is_real[i]) continue;
        const double coef = half_dt_ftm2v / (mass[i] * ms);
        vk[3 * i + 0] += coef * fk[3 * i + 0];
        vk[3 * i + 1] += coef * fk[3 * i + 1];
        vk[3 * i + 2] += coef * fk[3 * i + 2];
      }
    }
  }

  void apply_free_ring_polymer_step() {
    // k = 0: free centroid translation
    for (int32_t i = 0; i < n_atoms; ++i) {
      if (!is_real[i]) continue;
      q_nm[0][3 * i + 0] += dt_ps * v_nm[0][3 * i + 0];
      q_nm[0][3 * i + 1] += dt_ps * v_nm[0][3 * i + 1];
      q_nm[0][3 * i + 2] += dt_ps * v_nm[0][3 * i + 2];
    }
    // k > 0: exact analytical harmonic normal-mode rotation
    for (int32_t k = 1; k < n_beads; ++k) {
      const double w = omega_prop_k[k];
      const double cwt = std::cos(w * dt_ps);
      const double swt = std::sin(w * dt_ps);
      const double swt_over_w = swt / w;
      auto& qk = q_nm[k];
      auto& vk = v_nm[k];
      for (int32_t i = 0; i < n_atoms; ++i) {
        if (!is_real[i]) continue;
        for (int a = 0; a < 3; ++a) {
          const double q0 = qk[3 * i + a];
          const double v0 = vk[3 * i + a];
          vk[3 * i + a] = cwt * v0 - w * swt * q0;
          qk[3 * i + a] = swt_over_w * v0 + cwt * q0;
        }
      }
    }
  }

  void compute_quantum_observables(double& out_v_bar_ev,
                                   double& out_ke_virial_ev,
                                   double& out_ke_prim_ev,
                                   double& out_rg_ang,
                                   double& out_rp_ham_ev) const {
    const double P_d = static_cast<double>(n_beads);
    const double inv_sqrt_p = 1.0 / std::sqrt(P_d);

    double v_sum = 0.0;
    for (int32_t j = 0; j < n_beads; ++j) v_sum += pe_bead[j];
    out_v_bar_ev = v_sum / P_d;

    // 1. Ring-polymer spring energy in normal modes: U_spring = 0.5 * sum_{k>0, i} m_i * omega_k^2 * |q_nm^(k)|^2
    //    (in eV: multiply m [amu] * omega^2 * q^2 [A^2/ps^2] by kMvv2e!)
    double u_spring_rp_ev = 0.0;
    double rg2_sum = 0.0;
    double ke_dyn_rp_ev = 0.0;

    for (int32_t k = 0; k < n_beads; ++k) {
      const double wk2 = omega_phys_k[k] * omega_phys_k[k];
      const double ms = mass_scale_k[k];
      for (int32_t i = 0; i < n_atoms; ++i) {
        if (!is_real[i]) continue;
        const double qx = q_nm[k][3 * i + 0], qy = q_nm[k][3 * i + 1], qz = q_nm[k][3 * i + 2];
        const double q2 = qx * qx + qy * qy + qz * qz;
        if (k > 0) {
          u_spring_rp_ev += 0.5 * kMvv2e * mass[i] * wk2 * q2;
          // By Parseval orthogonality, sum_j |q^(j) - q_bar|^2 == sum_{k>0} |q_nm^(k)|^2!
          rg2_sum += q2 / P_d;
        }
        const double vx = v_nm[k][3 * i + 0], vy = v_nm[k][3 * i + 1], vz = v_nm[k][3 * i + 2];
        ke_dyn_rp_ev += 0.5 * kMvv2e * (mass[i] * ms) * (vx * vx + vy * vy + vz * vz);
      }
    }

    // Primitive quantum kinetic energy: 1.5 * N_real * P * k_B * T - U_spring_rp / P
    out_ke_prim_ev =
        1.5 * static_cast<double>(n_real_atoms) * P_d * kBoltzEv * temp_k - (u_spring_rp_ev / P_d);

    // Centroid-virial quantum kinetic energy:
    //   K_cv = 1.5 * N_real * k_B * T + (1 / (2 P)) * sum_{j, i} (q_i^(j) - q_bar_i) . (-F_i^(j))
    //   By Parseval orthogonality, sum_j (q^(j) - q_bar) . (-F^(j)) == sum_{k>0} q_nm^(k) . (-F_nm^(k))!
    double vir_dot = 0.0;
    for (int32_t k = 1; k < n_beads; ++k) {
      for (int32_t i = 0; i < n_atoms; ++i) {
        if (!is_real[i]) continue;
        vir_dot -= q_nm[k][3 * i + 0] * f_nm[k][3 * i + 0] +
                   q_nm[k][3 * i + 1] * f_nm[k][3 * i + 1] +
                   q_nm[k][3 * i + 2] * f_nm[k][3 * i + 2];
      }
    }
    out_ke_virial_ev = 1.5 * static_cast<double>(n_real_atoms) * kBoltzEv * temp_k +
                       0.5 * vir_dot / P_d;

    out_rg_ang = (n_real_atoms > 0) ? std::sqrt(rg2_sum / static_cast<double>(n_real_atoms)) : 0.0;
    // Isomorphic conserved Ring-Polymer Hamiltonian H_P (divided by P for per-system eV scale)
    (void)inv_sqrt_p;
    out_rp_ham_ev = (ke_dyn_rp_ev + u_spring_rp_ev + v_sum) / P_d;
  }
};

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_PIMD_HPP
