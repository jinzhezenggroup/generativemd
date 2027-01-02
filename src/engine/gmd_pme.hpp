// SPDX-License-Identifier: GPL-3.0-or-later
// GPU Smooth Particle-Mesh Ewald (PME, Order-4 Cardinal B-Spline, Essmann et al. 1995)
// powered natively by CUDA Toolkit's cuFFT and build-time TensorIR-compiled CUDA kernels
// (`gmd_particle_mesh.cuh`, `gmd_pme_excl.cuh`).
//
// Computes exact periodic long-range 1/r electrostatics:
//   E_coul = E_dir(erfc) + E_rec(cuFFT B-spline) + E_self + E_excl(-erf) + E_bg
// together with analytical conservative forces (sum_i F_i == 0) and exact 6-component virial.

#ifndef GENERATIVEMD_GMD_PME_CUH
#define GENERATIVEMD_GMD_PME_CUH

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "gmd_device_buffer.hpp"
#include "gmd_device_runtime.hpp"
#include "gmd_fft_runtime.hpp"
#include "gmd_kernels.hpp"
#include "gmd_particle_mesh.cuh"
#include "gmd_pme_excl.cuh"

namespace gmd {

static_assert(
    offsetof(GmdBox, lo) == 0 &&
        offsetof(GmdBox, hinv_yz) - offsetof(GmdBox, lx) == 11 * sizeof(double) &&
        offsetof(GmdBox, inv_lx) - offsetof(GmdBox, lx) == 6 * sizeof(double),
    "GmdBox layout must expose contiguous lo[3] and 12-double H/H^-1 for compiled PME kernels");

// Reusable GPU Smooth-PME workspace backed by the hardware-agnostic 3D FFT runtime (`gmd::dev::Fft3dPlan`).
struct GpuPmeState {
  int32_t k0 = 0, k1 = 0, k2 = 0;
  double beta = 0.30;
  double self_energy_ev = 0.0;
  double total_q = 0.0;

  dev::Fft3dPlan fft_plan{};
  bool plans_ready = false;
  bool mixed_precision = false;

  // Owned FP64 & FP32 device mesh buffers (RAII-managed).
  dev::DeviceBuffer<double> q_grid_, phi_grid_, bm0_, bm1_, bm2_;
  dev::DeviceBuffer<dev::Complex64> q_hat_;

  dev::DeviceBuffer<float> q_grid_f_, phi_grid_f_, bm0_f_, bm1_f_, bm2_f_, g_cache_f_, f_pme_f32_;
  dev::DeviceBuffer<dev::Complex32> q_hat_f_;

  // Public raw view into `f_pme_f32_` retained for engine/integrator callers.
  float* d_f_pme_f32 = nullptr;
  int32_t cap_f_pme = 0;
  GmdBox cached_g_cell{};
  bool g_cache_valid = false;

  GpuPmeState() = default;
  ~GpuPmeState() noexcept { destroy(); }
  GpuPmeState(const GpuPmeState&) = delete;
  GpuPmeState& operator=(const GpuPmeState&) = delete;

  // Select host-cell vs device-cell pointer views for compiled PME kernels.
  struct CellPtrs {
    const double* h6 = nullptr;
    const double* hinv6 = nullptr;
    const double* orig3 = nullptr;
    const double* d_h12 = nullptr;
    const double* d_orig3 = nullptr;

    static CellPtrs from(const GmdBox& cell, const GmdBox* d_cell) noexcept {
      if (d_cell != nullptr) return {nullptr, nullptr, nullptr, &d_cell->lx, &d_cell->lo[0]};
      return {&cell.lx, &cell.inv_lx, &cell.lo[0], nullptr, nullptr};
    }
  };

  static bool boxes_match_pme(const GmdBox& a, const GmdBox& b) noexcept {
    return a.lx == b.lx && a.ly == b.ly && a.lz == b.lz &&
           a.xy == b.xy && a.xz == b.xz && a.yz == b.yz;
  }

  void refresh_g_cache(const GmdBox& cell, dev::StreamHandle stream) {
    if (!mixed_precision || !plans_ready || !g_cache_f_) return;
    if (g_cache_valid && boxes_match_pme(cached_g_cell, cell)) return;
    const float pref = static_cast<float>(4.0 * kPi * kCoulombEvAng);
    const float decay = static_cast<float>(0.25 / (beta * beta));
    compiled_pm::launch_build_spectral_cache_fp32(
        k0, k1, k2, &cell.lx, &cell.inv_lx, pref, decay,
        bm0_f_.data(), bm1_f_.data(), bm2_f_.data(), g_cache_f_.data(), stream);
    cached_g_cell = cell;
    g_cache_valid = true;
  }

  static int32_t choose_fft_dim(double L, double spacing) {
    int32_t n = std::max<int32_t>(8, static_cast<int32_t>(std::ceil(L / std::max(spacing, 0.25))));
    // Round up to next smooth 2^a * 3^b * 5^c even integer for optimal 3D FFT throughput.
    while (true) {
      if ((n & 1) == 0) {
        int32_t t = n;
        while ((t % 2) == 0) t /= 2;
        while ((t % 3) == 0) t /= 3;
        while ((t % 5) == 0) t /= 5;
        if (t == 1) return n;
      }
      ++n;
    }
  }

  static std::vector<double> compute_bm2(int32_t K) {
    std::vector<double> bm(static_cast<size_t>(K));
    for (int32_t m = 0; m < K; ++m) {
      const double denom = (2.0 / 3.0) + (1.0 / 3.0) * std::cos(2.0 * kPi * m / K);
      bm[static_cast<size_t>(m)] = 1.0 / std::max(denom * denom, 1e-12);
    }
    return bm;
  }

  void init(const GmdBox& cell, double rcut, double ewald_beta, double grid_spacing,
            const std::vector<double>& h_q, dev::StreamHandle stream,
            bool use_mixed_precision = false) {
    double abc[3];
    cell.lattice_lengths(abc);
    init(abc, rcut, ewald_beta, grid_spacing, h_q, stream, use_mixed_precision);
    if (mixed_precision) refresh_g_cache(cell, stream);
  }

  void init(const double box[3], double rcut, double ewald_beta, double grid_spacing,
            const std::vector<double>& h_q, dev::StreamHandle stream,
            bool use_mixed_precision = false) {
    destroy();
    mixed_precision = use_mixed_precision && dev::Fft3dPlan::supports_fp32();
    beta = (ewald_beta > 0.0) ? ewald_beta : (std::sqrt(-std::log(1e-5)) / std::max(rcut, 4.0));
    const double sp = (grid_spacing > 0.0) ? grid_spacing : 1.0;
    k0 = choose_fft_dim(box[0], sp);
    k1 = choose_fft_dim(box[1], sp);
    k2 = choose_fft_dim(box[2], sp);

    double q2_sum = 0.0, q_sum = 0.0;
    for (double q : h_q) {
      q2_sum += q * q;
      q_sum += q;
    }
    total_q = q_sum;
    self_energy_ev = -(beta * 0.5 * kTwoOverSqrtPi) * kCoulombEvAng * q2_sum;

    const size_t n_real = static_cast<size_t>(k0) * k1 * k2;
    const size_t n_cplx = static_cast<size_t>(k0) * k1 * (k2 / 2 + 1);
    auto b0 = compute_bm2(k0), b1 = compute_bm2(k1), b2 = compute_bm2(k2);

    if (mixed_precision) {
      const int32_t n_loc = static_cast<int32_t>(h_q.size());
      q_grid_f_.ensure_capacity(n_real, -1, "pme.q_grid_f");
      phi_grid_f_.ensure_capacity(n_real, -1, "pme.phi_grid_f");
      q_hat_f_.ensure_capacity(n_cplx, -1, "pme.q_hat_f");
      g_cache_f_.ensure_capacity(n_cplx, -1, "pme.g_cache_f");
      if (n_loc > 0) {
        f_pme_f32_.ensure_capacity(static_cast<size_t>(n_loc) * 3, -1, "pme.f_f32");
        d_f_pme_f32 = f_pme_f32_.data();
      }
      cap_f_pme = n_loc;
      g_cache_valid = false;
      std::vector<float> b0f(b0.begin(), b0.end()), b1f(b1.begin(), b1.end()),
          b2f(b2.begin(), b2.end());
      bm0_f_.upload_sync(b0f.data(), b0f.size(), -1, "pme.bm0_f");
      bm1_f_.upload_sync(b1f.data(), b1f.size(), -1, "pme.bm1_f");
      bm2_f_.upload_sync(b2f.data(), b2f.size(), -1, "pme.bm2_f");
    } else {
      q_grid_.ensure_capacity(n_real, -1, "pme.q_grid");
      phi_grid_.ensure_capacity(n_real, -1, "pme.phi_grid");
      q_hat_.ensure_capacity(n_cplx, -1, "pme.q_hat");
      bm0_.upload_sync(b0.data(), b0.size(), -1, "pme.bm0");
      bm1_.upload_sync(b1.data(), b1.size(), -1, "pme.bm1");
      bm2_.upload_sync(b2.data(), b2.size(), -1, "pme.bm2");
    }
    fft_plan.init(k0, k1, k2, mixed_precision, stream);
    plans_ready = true;
  }

  // Phase 1 of reciprocal PME: charge spread + forward FFT + influence convolution + inverse FFT.
  // Does NOT write to `d_f`, so it can safely execute on a dedicated `pme_stream` concurrently
  // with direct nonbonded & bonded kernels on the main stream!
  void eval_reciprocal_grid_phase(int32_t nlocal,
                                  const GmdBox& cell,
                                  const double* d_x,
                                  const double* d_q,
                                  double* d_pe_ptr,
                                  double* d_vir_ptr,
                                  dev::StreamHandle pme_stream,
                                  const GmdBox* d_cell = nullptr) {
    const int32_t n_cplx = k0 * k1 * (k2 / 2 + 1);
    const CellPtrs cp = CellPtrs::from(cell, d_cell);
    const double pref = 4.0 * kPi * kCoulombEvAng;
    const double decay = 0.25 / (beta * beta);

    if (mixed_precision) {
      if (d_cell == nullptr) refresh_g_cache(cell, pme_stream);
      q_grid_f_.zero_async(pme_stream, "pme.zero_q_grid_f");
      compiled_pm::launch_spread_fp32(
          nlocal, k0, k1, k2, cp.h6, cp.hinv6, cp.orig3, cp.d_h12, cp.d_orig3,
          d_x, d_q, q_grid_f_.data(), pme_stream);
      fft_plan.exec_r2c_fp32(q_grid_f_.data(), q_hat_f_.data(), "PME R2C");
      if (d_pe_ptr == nullptr && d_vir_ptr == nullptr && g_cache_valid && g_cache_f_) {
        compiled_pm::launch_spectral_mul_cached_fp32(
            n_cplx, g_cache_f_.data(), q_hat_f_.data(), pme_stream);
      } else {
        compiled_pm::launch_spectral_convolve_fp32(
            k0, k1, k2, cp.h6, cp.hinv6, cp.d_h12, static_cast<float>(pref),
            static_cast<float>(decay), bm0_f_.data(), bm1_f_.data(), bm2_f_.data(),
            q_hat_f_.data(), d_pe_ptr, d_vir_ptr, pme_stream);
      }
      fft_plan.exec_c2r_fp32(q_hat_f_.data(), phi_grid_f_.data(), "PME C2R");
    } else {
      q_grid_.zero_async(pme_stream, "pme.zero_q_grid");
      compiled_pm::launch_spread_fp64(
          nlocal, k0, k1, k2, cp.h6, cp.hinv6, cp.orig3, cp.d_h12, cp.d_orig3,
          d_x, d_q, q_grid_.data(), pme_stream);
      fft_plan.exec_r2c_fp64(q_grid_.data(), q_hat_.data(), "PME D2Z");
      compiled_pm::launch_spectral_convolve_fp64(
          k0, k1, k2, cp.h6, cp.hinv6, cp.d_h12, pref, decay,
          bm0_.data(), bm1_.data(), bm2_.data(), q_hat_.data(), d_pe_ptr, d_vir_ptr, pme_stream);
      fft_plan.exec_c2r_fp64(q_hat_.data(), phi_grid_.data(), "PME Z2D");
    }
  }

  // Fully concurrent SPFP reciprocal PME: spread + R2C + cached conv + C2R + gather into
  // independent `d_f_pme_f32` ALL on `pme_stream`, completely hiding gather behind direct NB!
  void eval_reciprocal_grid_and_gather_f32_phase(int32_t nlocal,
                                                 const GmdBox& cell,
                                                 const double* d_x,
                                                 const double* d_q,
                                                 double* d_pe_ptr,
                                                 double* d_vir_ptr,
                                                 dev::StreamHandle pme_stream,
                                                 const GmdBox* d_cell = nullptr) {
    eval_reciprocal_grid_phase(nlocal, cell, d_x, d_q, d_pe_ptr, d_vir_ptr, pme_stream, d_cell);
    const CellPtrs cp = CellPtrs::from(cell, d_cell);
    compiled_pm::launch_gather_grad_fp32_to_fp32(
        nlocal, k0, k1, k2, cp.h6, cp.hinv6, cp.orig3, cp.d_h12, cp.d_orig3,
        d_x, d_q, phi_grid_f_.data(), d_f_pme_f32, pme_stream);
  }

  void compute_const_offsets(const GmdBox& cell,
                             double& host_const_pe,
                             double host_const_vir6[6]) const {
    const double vol = cell.volume();
    const double e_bg =
        (std::fabs(total_q) > 1e-12)
            ? (-(kPi * kCoulombEvAng / (2.0 * beta * beta * vol)) * (total_q * total_q))
            : 0.0;
    host_const_pe = self_energy_ev + e_bg;
    for (int c = 0; c < 6; ++c) host_const_vir6[c] = 0.0;
    if (std::fabs(e_bg) > 0.0) {
      host_const_vir6[0] = e_bg;
      host_const_vir6[1] = e_bg;
      host_const_vir6[2] = e_bg;
    }
  }

  // Phase 2 of reciprocal PME: gather forces into `d_f`, apply excluded erf correction,
  // and compute constant self + background energy/virial offsets.
  void eval_reciprocal_gather_phase(int32_t nlocal,
                                    const GmdBox& cell,
                                    const double* d_x,
                                    const double* d_q,
                                    int32_t n_excl_pairs,
                                    const int32_t* d_excl_pairs,
                                    double* d_f,
                                    double* d_pe_ptr,
                                    double* d_vir_ptr,
                                    double& host_const_pe,
                                    double host_const_vir6[6],
                                    dev::StreamHandle stream,
                                    const GmdBox* d_cell = nullptr) {
    const CellPtrs cp = CellPtrs::from(cell, d_cell);
    if (mixed_precision) {
      compiled_pm::launch_gather_grad_fp32_to_fp64(
          nlocal, k0, k1, k2, cp.h6, cp.hinv6, cp.orig3, cp.d_h12, cp.d_orig3,
          d_x, d_q, phi_grid_f_.data(), d_f, stream);
    } else {
      compiled_pm::launch_gather_grad_fp64_to_fp64(
          nlocal, k0, k1, k2, cp.h6, cp.hinv6, cp.orig3, cp.d_h12, cp.d_orig3,
          d_x, d_q, phi_grid_.data(), d_f, stream);
    }

    if (n_excl_pairs > 0 && d_excl_pairs != nullptr) {
      auto launch_excl = mixed_precision ? &compiled_pme_excl::launch_pme_excl_erf_fp32_to_fp64
                                         : &compiled_pme_excl::launch_pme_excl_erf_fp64;
      launch_excl(n_excl_pairs, cp.h6, cp.hinv6, 7, cp.d_h12, d_excl_pairs, nullptr, d_x,
                  d_q, beta, kCoulombEvAng, d_f, d_pe_ptr, d_vir_ptr, stream);
    }

    compute_const_offsets(cell, host_const_pe, host_const_vir6);
  }

  void eval_reciprocal(int32_t nlocal,
                       const GmdBox& cell,
                       const double* d_x,
                       const double* d_q,
                       int32_t n_excl_pairs,
                       const int32_t* d_excl_pairs,
                       double* d_f,
                       double* d_pe_ptr,
                       double* d_vir_ptr,
                       double& host_const_pe,
                       double host_const_vir6[6],
                       dev::StreamHandle stream,
                       const GmdBox* d_cell = nullptr) {
    eval_reciprocal_grid_phase(nlocal, cell, d_x, d_q, d_pe_ptr, d_vir_ptr, stream, d_cell);
    eval_reciprocal_gather_phase(nlocal, cell, d_x, d_q, n_excl_pairs, d_excl_pairs, d_f,
                                 d_pe_ptr, d_vir_ptr, host_const_pe, host_const_vir6, stream,
                                 d_cell);
  }

  void eval_reciprocal(int32_t nlocal,
                       const double lo[3],
                       const double box[3],
                       const int32_t pbc[3],
                       const double* d_x,
                       const double* d_q,
                       int32_t n_excl_pairs,
                       const int32_t* d_excl_pairs,
                       double* d_f,
                       double* d_pe_ptr,
                       double* d_vir_ptr,
                       double& host_const_pe,
                       double host_const_vir6[6],
                       dev::StreamHandle stream) {
    eval_reciprocal(nlocal, GmdBox::ortho(lo, box, pbc), d_x, d_q, n_excl_pairs, d_excl_pairs,
                    d_f, d_pe_ptr, d_vir_ptr, host_const_pe, host_const_vir6, stream);
  }

  // Interpolate Phi_MM^rec(r_I) [eV/e] and E_MM^rec(r_I) = -grad Phi_MM^rec(r_I) [eV/(e*A)]
  // directly from `phi_grid_` computed by the immediately preceding `eval_reciprocal(...)`.
  void eval_phi_and_efield_at_sites(int32_t n_sites,
                                    const GmdBox& cell,
                                    const double* d_site_x,
                                    double* d_site_phi,
                                    double* d_site_efield,
                                    dev::StreamHandle stream) const {
    if (n_sites <= 0) return;
    compiled_pm::launch_eval_field_and_grad_fp64(
        n_sites, k0, k1, k2, &cell.lx, &cell.inv_lx, &cell.lo[0],
        d_site_x, phi_grid_.data(), d_site_phi, d_site_efield, stream);
  }

  // Spread QM SCF charges `d_qm_q` onto the PME mesh, solve Phi_QM^rec via one FFT pair,
  // and gather reciprocal reaction forces F_j = -q_j * grad Phi_QM^rec(r_j) onto all MM
  // atoms (including explicit TIP4P virtual M-sites; atoms with d_mm_q[j]==0 are skipped).
  void eval_qm_reaction_forces_on_mm(int32_t n_qm_sites,
                                     const double* d_qm_x,
                                     const double* d_qm_q,
                                     int32_t nlocal,
                                     const GmdBox& cell,
                                     const double* d_mm_x,
                                     const double* d_mm_q,
                                     double* d_f,
                                     dev::StreamHandle stream) {
    if (n_qm_sites <= 0 || nlocal <= 0) return;
    const double pref = 4.0 * kPi * kCoulombEvAng;
    const double decay = 0.25 / (beta * beta);

    q_grid_.zero_async(stream, "pme.qmmm_zero_q_grid");
    compiled_pm::launch_spread_fp64(
        n_qm_sites, k0, k1, k2, &cell.lx, &cell.inv_lx, &cell.lo[0], nullptr, nullptr,
        d_qm_x, d_qm_q, q_grid_.data(), stream);
    fft_plan.exec_r2c_fp64(q_grid_.data(), q_hat_.data(), "QM/MM reaction-field PME D2Z");
    compiled_pm::launch_spectral_convolve_fp64(
        k0, k1, k2, &cell.lx, &cell.inv_lx, nullptr, pref, decay,
        bm0_.data(), bm1_.data(), bm2_.data(), q_hat_.data(), nullptr, nullptr, stream);
    fft_plan.exec_c2r_fp64(q_hat_.data(), phi_grid_.data(), "QM/MM reaction-field PME Z2D");
    compiled_pm::launch_gather_grad_fp64_to_fp64(
        nlocal, k0, k1, k2, &cell.lx, &cell.inv_lx, &cell.lo[0], nullptr, nullptr,
        d_mm_x, d_mm_q, phi_grid_.data(), d_f, stream);
  }

  void destroy() noexcept {
    fft_plan.destroy();
    plans_ready = false;
    dev::reset_all(q_grid_, phi_grid_, q_hat_, bm0_, bm1_, bm2_,
                   q_grid_f_, phi_grid_f_, q_hat_f_, bm0_f_, bm1_f_, bm2_f_,
                   g_cache_f_, f_pme_f32_);
    d_f_pme_f32 = nullptr;
    cap_f_pme = 0;
    g_cache_valid = false;
    mixed_precision = false;
  }
};

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_PME_CUH
