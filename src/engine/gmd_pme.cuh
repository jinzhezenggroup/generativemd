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

#include <cufft.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "gmd_kernels.cuh"
#include "gmd_particle_mesh.cuh"
#include "gmd_pme_excl.cuh"

namespace gmd {

static_assert(
    offsetof(GmdBox, lo) == 0 &&
        offsetof(GmdBox, hinv_yz) - offsetof(GmdBox, lx) == 11 * sizeof(double) &&
        offsetof(GmdBox, inv_lx) - offsetof(GmdBox, lx) == 6 * sizeof(double),
    "GmdBox layout must expose contiguous lo[3] and 12-double H/H^-1 for compiled PME kernels");

// Lazily resolved cuFFT C API symbols via dlopen so libgmd_core.so has ZERO hard DT_NEEDED
// dependency on libcufft.so and loads cleanly on CPU-only hosts (or GPU hosts without cuFFT
// until GPU Smooth PME is explicitly requested).
struct CufftApi {
  using Plan3dFn = cufftResult (*)(cufftHandle*, int, int, int, cufftType);
  using SetStreamFn = cufftResult (*)(cufftHandle, cudaStream_t);
  using ExecD2ZFn = cufftResult (*)(cufftHandle, cufftDoubleReal*, cufftDoubleComplex*);
  using ExecZ2DFn = cufftResult (*)(cufftHandle, cufftDoubleComplex*, cufftDoubleReal*);
  using ExecR2CFn = cufftResult (*)(cufftHandle, cufftReal*, cufftComplex*);
  using ExecC2RFn = cufftResult (*)(cufftHandle, cufftComplex*, cufftReal*);
  using DestroyFn = cufftResult (*)(cufftHandle);

  void* handle = nullptr;
  Plan3dFn plan3d = nullptr;
  SetStreamFn set_stream = nullptr;
  ExecD2ZFn exec_d2z = nullptr;
  ExecZ2DFn exec_z2d = nullptr;
  ExecR2CFn exec_r2c = nullptr;
  ExecC2RFn exec_c2r = nullptr;
  DestroyFn destroy = nullptr;
};

inline const CufftApi& load_cufft_api() {
  static const CufftApi api = []() -> CufftApi {
    CufftApi a{};
    auto bind_from = [&](void* h) -> bool {
      a.plan3d = reinterpret_cast<CufftApi::Plan3dFn>(dlsym(h, "cufftPlan3d"));
      a.set_stream = reinterpret_cast<CufftApi::SetStreamFn>(dlsym(h, "cufftSetStream"));
      a.exec_d2z = reinterpret_cast<CufftApi::ExecD2ZFn>(dlsym(h, "cufftExecD2Z"));
      a.exec_z2d = reinterpret_cast<CufftApi::ExecZ2DFn>(dlsym(h, "cufftExecZ2D"));
      a.exec_r2c = reinterpret_cast<CufftApi::ExecR2CFn>(dlsym(h, "cufftExecR2C"));
      a.exec_c2r = reinterpret_cast<CufftApi::ExecC2RFn>(dlsym(h, "cufftExecC2R"));
      a.destroy = reinterpret_cast<CufftApi::DestroyFn>(dlsym(h, "cufftDestroy"));
      return a.plan3d && a.set_stream && a.exec_d2z && a.exec_z2d && a.destroy;
    };

    // 1. Reuse already-loaded libcufft (e.g. preloaded by Python from `nvidia-cufft-cu12`).
    if (bind_from(RTLD_DEFAULT)) return a;

    std::vector<std::string> candidates;
    if (const char* env = std::getenv("GMD_CUFFT_LIB"); env && env[0]) {
      candidates.emplace_back(env);
    }
    candidates.emplace_back("libcufft.so.11");
    candidates.emplace_back("libcufft.so.12");
    candidates.emplace_back("libcufft.so");
    for (const char* env_cuda : {"CUDA_HOME", "CUDA_PATH"}) {
      if (const char* root = std::getenv(env_cuda); root && root[0]) {
        candidates.emplace_back(std::string(root) + "/lib64/libcufft.so.11");
        candidates.emplace_back(std::string(root) + "/lib64/libcufft.so.12");
        candidates.emplace_back(std::string(root) + "/lib64/libcufft.so");
      }
    }
    candidates.emplace_back("/usr/local/cuda/lib64/libcufft.so.11");
    candidates.emplace_back("/usr/local/cuda/lib64/libcufft.so.12");
    candidates.emplace_back("/usr/local/cuda/lib64/libcufft.so");

    for (const auto& name : candidates) {
      void* h = dlopen(name.c_str(), RTLD_LAZY | RTLD_GLOBAL);
      if (h) {
        if (bind_from(h)) {
          a.handle = h;
          return a;
        }
        dlclose(h);
      }
    }
    return CufftApi{};
  }();

  if (!api.plan3d) {
    throw std::runtime_error(
        "GPU Smooth PME requires libcufft, which could not be loaded via dlopen. "
        "Install it with `pip install \"generativemd[cuda]\"` (provides nvidia-cufft-cu12), "
        "set GMD_CUFFT_LIB=/path/to/libcufft.so.11, or add the CUDA Toolkit lib64 directory "
        "to LD_LIBRARY_PATH.");
  }
  return api;
}

// Reusable GPU cuFFT Smooth-PME workspace.
struct GpuPmeState {
  int32_t k0 = 0, k1 = 0, k2 = 0;
  double beta = 0.30;
  double self_energy_ev = 0.0;
  double total_q = 0.0;

  cufftHandle plan_fwd = 0;
  cufftHandle plan_inv = 0;
  bool plans_ready = false;
  bool mixed_precision = false;

  double* d_q_grid = nullptr;
  double* d_phi_grid = nullptr;
  cufftDoubleComplex* d_q_hat = nullptr;
  double* d_bm0 = nullptr;
  double* d_bm1 = nullptr;
  double* d_bm2 = nullptr;

  float* d_q_grid_f = nullptr;
  float* d_phi_grid_f = nullptr;
  cufftComplex* d_q_hat_f = nullptr;
  float* d_bm0_f = nullptr;
  float* d_bm1_f = nullptr;
  float* d_bm2_f = nullptr;
  float* d_g_cache_f = nullptr;
  float* d_f_pme_f32 = nullptr;
  int32_t cap_f_pme = 0;
  GmdBox cached_g_cell{};
  bool g_cache_valid = false;

  static bool boxes_match_pme(const GmdBox& a, const GmdBox& b) {
    return a.lx == b.lx && a.ly == b.ly && a.lz == b.lz &&
           a.xy == b.xy && a.xz == b.xz && a.yz == b.yz;
  }

  void refresh_g_cache(const GmdBox& cell, cudaStream_t stream) {
    if (!mixed_precision || !plans_ready || d_g_cache_f == nullptr) return;
    if (g_cache_valid && boxes_match_pme(cached_g_cell, cell)) return;
    const float pref = static_cast<float>(4.0 * kPi * kCoulombEvAng);
    const float decay = static_cast<float>(0.25 / (beta * beta));
    compiled_pm::launch_build_spectral_cache_fp32(
        k0, k1, k2, &cell.lx, &cell.inv_lx, pref, decay,
        d_bm0_f, d_bm1_f, d_bm2_f, d_g_cache_f, stream);
    cached_g_cell = cell;
    g_cache_valid = true;
  }

  static int32_t choose_fft_dim(double L, double spacing) {
    int32_t n = std::max<int32_t>(8, static_cast<int32_t>(std::ceil(L / std::max(spacing, 0.25))));
    // Round up to next smooth 2^a * 3^b * 5^c even integer for optimal cuFFT throughput.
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
    std::vector<double> bm(K);
    for (int32_t m = 0; m < K; ++m) {
      const double denom = (2.0 / 3.0) + (1.0 / 3.0) * std::cos(2.0 * kPi * m / K);
      bm[m] = 1.0 / std::max(denom * denom, 1e-12);
    }
    return bm;
  }

  void init(const GmdBox& cell, double rcut, double ewald_beta, double grid_spacing,
            const std::vector<double>& h_q, cudaStream_t stream,
            bool use_mixed_precision = false) {
    double abc[3];
    cell.lattice_lengths(abc);
    init(abc, rcut, ewald_beta, grid_spacing, h_q, stream, use_mixed_precision);
    if (mixed_precision) {
      refresh_g_cache(cell, stream);
    }
  }

  void init(const double box[3], double rcut, double ewald_beta, double grid_spacing,
            const std::vector<double>& h_q, cudaStream_t stream,
            bool use_mixed_precision = false) {
    destroy();
    const auto& cufft = load_cufft_api();
    mixed_precision = use_mixed_precision && (cufft.exec_r2c != nullptr) && (cufft.exec_c2r != nullptr);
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
      if (cudaMalloc(&d_q_grid_f, n_real * sizeof(float)) != cudaSuccess ||
          cudaMalloc(&d_phi_grid_f, n_real * sizeof(float)) != cudaSuccess ||
          cudaMalloc(&d_q_hat_f, n_cplx * sizeof(cufftComplex)) != cudaSuccess ||
          cudaMalloc(&d_bm0_f, k0 * sizeof(float)) != cudaSuccess ||
          cudaMalloc(&d_bm1_f, k1 * sizeof(float)) != cudaSuccess ||
          cudaMalloc(&d_bm2_f, k2 * sizeof(float)) != cudaSuccess ||
          cudaMalloc(&d_g_cache_f, n_cplx * sizeof(float)) != cudaSuccess ||
          (n_loc > 0 && cudaMalloc(&d_f_pme_f32, static_cast<size_t>(n_loc) * 3 * sizeof(float)) != cudaSuccess)) {
        throw std::runtime_error("CUDA allocation failed in GpuPmeState::init (SPFP)");
      }
      cap_f_pme = n_loc;
      g_cache_valid = false;
      std::vector<float> b0f(b0.begin(), b0.end()), b1f(b1.begin(), b1.end()),
          b2f(b2.begin(), b2.end());
      cudaMemcpy(d_bm0_f, b0f.data(), k0 * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(d_bm1_f, b1f.data(), k1 * sizeof(float), cudaMemcpyHostToDevice);
      cudaMemcpy(d_bm2_f, b2f.data(), k2 * sizeof(float), cudaMemcpyHostToDevice);
      if (cufft.plan3d(&plan_fwd, k0, k1, k2, CUFFT_R2C) != CUFFT_SUCCESS ||
          cufft.plan3d(&plan_inv, k0, k1, k2, CUFFT_C2R) != CUFFT_SUCCESS) {
        throw std::runtime_error("cufftPlan3d (SPFP) failed in GpuPmeState::init");
      }
    } else {
      if (cudaMalloc(&d_q_grid, n_real * sizeof(double)) != cudaSuccess ||
          cudaMalloc(&d_phi_grid, n_real * sizeof(double)) != cudaSuccess ||
          cudaMalloc(&d_q_hat, n_cplx * sizeof(cufftDoubleComplex)) != cudaSuccess ||
          cudaMalloc(&d_bm0, k0 * sizeof(double)) != cudaSuccess ||
          cudaMalloc(&d_bm1, k1 * sizeof(double)) != cudaSuccess ||
          cudaMalloc(&d_bm2, k2 * sizeof(double)) != cudaSuccess) {
        throw std::runtime_error("CUDA allocation failed in GpuPmeState::init");
      }
      cudaMemcpy(d_bm0, b0.data(), k0 * sizeof(double), cudaMemcpyHostToDevice);
      cudaMemcpy(d_bm1, b1.data(), k1 * sizeof(double), cudaMemcpyHostToDevice);
      cudaMemcpy(d_bm2, b2.data(), k2 * sizeof(double), cudaMemcpyHostToDevice);
      if (cufft.plan3d(&plan_fwd, k0, k1, k2, CUFFT_D2Z) != CUFFT_SUCCESS ||
          cufft.plan3d(&plan_inv, k0, k1, k2, CUFFT_Z2D) != CUFFT_SUCCESS) {
        throw std::runtime_error("cufftPlan3d failed in GpuPmeState::init");
      }
    }
    cufft.set_stream(plan_fwd, stream);
    cufft.set_stream(plan_inv, stream);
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
                                  cudaStream_t pme_stream,
                                  const GmdBox* d_cell = nullptr) {
    const size_t n_real = static_cast<size_t>(k0) * k1 * k2;
    const int32_t n_cplx = k0 * k1 * (k2 / 2 + 1);
    const auto& cufft = load_cufft_api();
    const double* h6 = (d_cell != nullptr) ? nullptr : &cell.lx;
    const double* hinv6 = (d_cell != nullptr) ? nullptr : &cell.inv_lx;
    const double* orig3 = (d_cell != nullptr) ? nullptr : &cell.lo[0];
    const double* d_h12 = (d_cell != nullptr) ? &d_cell->lx : nullptr;
    const double* d_orig3 = (d_cell != nullptr) ? &d_cell->lo[0] : nullptr;
    const double pref = 4.0 * kPi * kCoulombEvAng;
    const double decay = 0.25 / (beta * beta);

    if (mixed_precision) {
      if (d_cell == nullptr) {
        refresh_g_cache(cell, pme_stream);
      }
      cudaMemsetAsync(d_q_grid_f, 0, n_real * sizeof(float), pme_stream);
      compiled_pm::launch_spread_fp32(
          nlocal, k0, k1, k2, h6, hinv6, orig3, d_h12, d_orig3, d_x, d_q, d_q_grid_f, pme_stream);
      if (cufft.exec_r2c(plan_fwd, d_q_grid_f, d_q_hat_f) != CUFFT_SUCCESS) {
        throw std::runtime_error("cufftExecR2C failed in PME");
      }
      if (d_pe_ptr == nullptr && d_vir_ptr == nullptr && g_cache_valid && d_g_cache_f != nullptr) {
        compiled_pm::launch_spectral_mul_cached_fp32(n_cplx, d_g_cache_f, d_q_hat_f, pme_stream);
      } else {
        compiled_pm::launch_spectral_convolve_fp32(
            k0, k1, k2, h6, hinv6, d_h12, static_cast<float>(pref), static_cast<float>(decay),
            d_bm0_f, d_bm1_f, d_bm2_f, d_q_hat_f, d_pe_ptr, d_vir_ptr, pme_stream);
      }
      if (cufft.exec_c2r(plan_inv, d_q_hat_f, d_phi_grid_f) != CUFFT_SUCCESS) {
        throw std::runtime_error("cufftExecC2R failed in PME");
      }
    } else {
      cudaMemsetAsync(d_q_grid, 0, n_real * sizeof(double), pme_stream);
      compiled_pm::launch_spread_fp64(
          nlocal, k0, k1, k2, h6, hinv6, orig3, d_h12, d_orig3, d_x, d_q, d_q_grid, pme_stream);
      if (cufft.exec_d2z(plan_fwd, d_q_grid, d_q_hat) != CUFFT_SUCCESS) {
        throw std::runtime_error("cufftExecD2Z failed in PME");
      }
      compiled_pm::launch_spectral_convolve_fp64(
          k0, k1, k2, h6, hinv6, d_h12, pref, decay,
          d_bm0, d_bm1, d_bm2, d_q_hat, d_pe_ptr, d_vir_ptr, pme_stream);
      if (cufft.exec_z2d(plan_inv, d_q_hat, d_phi_grid) != CUFFT_SUCCESS) {
        throw std::runtime_error("cufftExecZ2D failed in PME");
      }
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
                                                 cudaStream_t pme_stream,
                                                 const GmdBox* d_cell = nullptr) {
    eval_reciprocal_grid_phase(nlocal, cell, d_x, d_q, d_pe_ptr, d_vir_ptr, pme_stream, d_cell);
    const double* h6 = (d_cell != nullptr) ? nullptr : &cell.lx;
    const double* hinv6 = (d_cell != nullptr) ? nullptr : &cell.inv_lx;
    const double* orig3 = (d_cell != nullptr) ? nullptr : &cell.lo[0];
    const double* d_h12 = (d_cell != nullptr) ? &d_cell->lx : nullptr;
    const double* d_orig3 = (d_cell != nullptr) ? &d_cell->lo[0] : nullptr;
    compiled_pm::launch_gather_grad_fp32_to_fp32(
        nlocal, k0, k1, k2, h6, hinv6, orig3, d_h12, d_orig3,
        d_x, d_q, d_phi_grid_f, d_f_pme_f32, pme_stream);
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
                                    cudaStream_t stream,
                                    const GmdBox* d_cell = nullptr) {
    const double* h6 = (d_cell != nullptr) ? nullptr : &cell.lx;
    const double* hinv6 = (d_cell != nullptr) ? nullptr : &cell.inv_lx;
    const double* orig3 = (d_cell != nullptr) ? nullptr : &cell.lo[0];
    const double* d_h12 = (d_cell != nullptr) ? &d_cell->lx : nullptr;
    const double* d_orig3 = (d_cell != nullptr) ? &d_cell->lo[0] : nullptr;

    if (mixed_precision) {
      compiled_pm::launch_gather_grad_fp32_to_fp64(
          nlocal, k0, k1, k2, h6, hinv6, orig3, d_h12, d_orig3,
          d_x, d_q, d_phi_grid_f, d_f, stream);
    } else {
      compiled_pm::launch_gather_grad_fp64_to_fp64(
          nlocal, k0, k1, k2, h6, hinv6, orig3, d_h12, d_orig3,
          d_x, d_q, d_phi_grid, d_f, stream);
    }

    if (n_excl_pairs > 0 && d_excl_pairs != nullptr) {
      if (mixed_precision) {
        compiled_pme_excl::launch_pme_excl_erf_fp32_to_fp64(
            n_excl_pairs, h6, hinv6, 7, d_h12, d_excl_pairs, nullptr, d_x,
            d_q, beta, kCoulombEvAng, d_f, d_pe_ptr, d_vir_ptr, stream);
      } else {
        compiled_pme_excl::launch_pme_excl_erf_fp64(
            n_excl_pairs, h6, hinv6, 7, d_h12, d_excl_pairs, nullptr, d_x,
            d_q, beta, kCoulombEvAng, d_f, d_pe_ptr, d_vir_ptr, stream);
      }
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
                       cudaStream_t stream,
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
                       cudaStream_t stream) {
    eval_reciprocal(nlocal, GmdBox::ortho(lo, box, pbc), d_x, d_q, n_excl_pairs, d_excl_pairs,
                    d_f, d_pe_ptr, d_vir_ptr, host_const_pe, host_const_vir6, stream);
  }

  // Interpolate Phi_MM^rec(r_I) [eV/e] and E_MM^rec(r_I) = -grad Phi_MM^rec(r_I) [eV/(e*A)]
  // directly from `d_phi_grid` computed by the immediately preceding `eval_reciprocal(...)`.
  void eval_phi_and_efield_at_sites(int32_t n_sites,
                                    const GmdBox& cell,
                                    const double* d_site_x,
                                    double* d_site_phi,
                                    double* d_site_efield,
                                    cudaStream_t stream) const {
    if (n_sites <= 0) return;
    compiled_pm::launch_eval_field_and_grad_fp64(
        n_sites, k0, k1, k2, &cell.lx, &cell.inv_lx, &cell.lo[0],
        d_site_x, d_phi_grid, d_site_phi, d_site_efield, stream);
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
                                     cudaStream_t stream) {
    if (n_qm_sites <= 0 || nlocal <= 0) return;
    const size_t n_real = static_cast<size_t>(k0) * k1 * k2;
    const double pref = 4.0 * kPi * kCoulombEvAng;
    const double decay = 0.25 / (beta * beta);

    cudaMemsetAsync(d_q_grid, 0, n_real * sizeof(double), stream);
    compiled_pm::launch_spread_fp64(
        n_qm_sites, k0, k1, k2, &cell.lx, &cell.inv_lx, &cell.lo[0], nullptr, nullptr,
        d_qm_x, d_qm_q, d_q_grid, stream);

    const auto& cufft = load_cufft_api();
    if (cufft.exec_d2z(plan_fwd, d_q_grid, d_q_hat) != CUFFT_SUCCESS) {
      throw std::runtime_error("cufftExecD2Z failed in QM/MM reaction-field PME");
    }

    compiled_pm::launch_spectral_convolve_fp64(
        k0, k1, k2, &cell.lx, &cell.inv_lx, nullptr, pref, decay,
        d_bm0, d_bm1, d_bm2, d_q_hat, nullptr, nullptr, stream);

    if (cufft.exec_z2d(plan_inv, d_q_hat, d_phi_grid) != CUFFT_SUCCESS) {
      throw std::runtime_error("cufftExecZ2D failed in QM/MM reaction-field PME");
    }

    compiled_pm::launch_gather_grad_fp64_to_fp64(
        nlocal, k0, k1, k2, &cell.lx, &cell.inv_lx, &cell.lo[0], nullptr, nullptr,
        d_mm_x, d_mm_q, d_phi_grid, d_f, stream);
  }

  void destroy() {
    if (plans_ready) {
      const auto& cufft = load_cufft_api();
      cufft.destroy(plan_fwd);
      cufft.destroy(plan_inv);
      plans_ready = false;
    }
    auto fr = [](auto*& p) {
      if (p) cudaFree(p);
      p = nullptr;
    };
    fr(d_q_grid);
    fr(d_phi_grid);
    fr(d_q_hat);
    fr(d_bm0);
    fr(d_bm1);
    fr(d_bm2);
    fr(d_q_grid_f);
    fr(d_phi_grid_f);
    fr(d_q_hat_f);
    fr(d_bm0_f);
    fr(d_bm1_f);
    fr(d_bm2_f);
    fr(d_g_cache_f);
    fr(d_f_pme_f32);
    cap_f_pme = 0;
    g_cache_valid = false;
    mixed_precision = false;
  }
};

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_PME_CUH
