// SPDX-License-Identifier: GPL-3.0-or-later
// GPU Smooth Particle-Mesh Ewald (PME, Order-4 Cardinal B-Spline, Essmann et al. 1995)
// powered natively by CUDA Toolkit's cuFFT (zero third-party library dependencies).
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
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "gmd_kernels.cuh"

namespace gmd {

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

// Order-4 Cardinal B-spline weights M_4(w + k) and derivatives d/dw M_4(w + k) for w in [0, 1), k=0..3.
__host__ __device__ __forceinline__ void bspline4_weights_and_derivs(
    double w, double m[4], double dm[4]) {
  const double w2 = w * w;
  const double w3 = w2 * w;
  const double omw = 1.0 - w;
  m[0] = (1.0 / 6.0) * w3;
  m[1] = (1.0 / 6.0) * (1.0 + 3.0 * w + 3.0 * w2 - 3.0 * w3);
  m[2] = (1.0 / 6.0) * (4.0 - 6.0 * w2 + 3.0 * w3);
  m[3] = (1.0 / 6.0) * omw * omw * omw;

  dm[0] = 0.5 * w2;
  dm[1] = 0.5 * (1.0 + 2.0 * w - 3.0 * w2);
  dm[2] = 0.5 * (-4.0 * w + 3.0 * w2);
  dm[3] = -0.5 * omw * omw;
}

__host__ __device__ __forceinline__ void bspline4_weights_only_f32(
    float w, float m[4]) {
  const float w2 = w * w;
  const float w3 = w2 * w;
  const float omw = 1.0f - w;
  constexpr float kInv6 = 1.0f / 6.0f;
  m[0] = kInv6 * w3;
  m[1] = kInv6 * (1.0f + 3.0f * w + 3.0f * w2 - 3.0f * w3);
  m[2] = kInv6 * (4.0f - 6.0f * w2 + 3.0f * w3);
  m[3] = kInv6 * omw * omw * omw;
}

__host__ __device__ __forceinline__ void bspline4_weights_and_derivs_f32(
    float w, float m[4], float dm[4]) {
  const float w2 = w * w;
  const float w3 = w2 * w;
  const float omw = 1.0f - w;
  constexpr float kInv6 = 1.0f / 6.0f;
  m[0] = kInv6 * w3;
  m[1] = kInv6 * (1.0f + 3.0f * w + 3.0f * w2 - 3.0f * w3);
  m[2] = kInv6 * (4.0f - 6.0f * w2 + 3.0f * w3);
  m[3] = kInv6 * omw * omw * omw;

  dm[0] = 0.5f * w2;
  dm[1] = 0.5f * (1.0f + 2.0f * w - 3.0f * w2);
  dm[2] = 0.5f * (-4.0f * w + 3.0f * w2);
  dm[3] = -0.5f * omw * omw;
}

// SPFP (FP32 mesh + hardware FP32 atomicAdd) B-spline charge spreading:
// 4 threads per atom (`c = threadIdx.x & 3`, coalesced along k2) with strided atom-to-block
// mapping (`i = (threadIdx.x >> 2) * gridDim.x + blockIdx.x`). Striding separates O/H1/H2 of
// every water molecule across distant blocks (eliminating intra-water L2 atomic contention),
// cuts block count 4x so W3-W3 overlaps immediately, runs FP64 cart_to_frac once per 4-lane
// group, and keeps mx[0..3]/my[0..3] compile-time indexed in registers (zero stack/mux overhead).
inline __global__ void pme_spread_bspline4_spfp_kernel(
    int32_t nlocal,
    int32_t k0, int32_t k1, int32_t k2,
    GmdBox cell,
    const double* __restrict__ d_x,
    const double* __restrict__ d_q,
    float* __restrict__ d_q_grid_f,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t c = static_cast<int32_t>(threadIdx.x & 3);
  const int32_t i = static_cast<int32_t>(threadIdx.x >> 2) * static_cast<int32_t>(gridDim.x) +
                    static_cast<int32_t>(blockIdx.x);
  if (i >= nlocal) return;
  const float qi = static_cast<float>(__ldg(d_q + i));
  if (qi == 0.0f) return;

  // All 4 lanes in `qmask` share the exact same atom `i` and `qi != 0`:
  // run FP64 cart_to_frac + floor on lane c==0 only and broadcast via 4-lane shuffle.
  const unsigned qmask = 0xFu << (threadIdx.x & 28);
  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  if (c == 0) {
    double fx_d, fy_d, fz_d;
    cell.cart_to_frac(__ldg(d_x + 3 * i + 0) - cell.lo[0],
                      __ldg(d_x + 3 * i + 1) - cell.lo[1],
                      __ldg(d_x + 3 * i + 2) - cell.lo[2],
                      fx_d, fy_d, fz_d);
    fx = static_cast<float>(fx_d - floor(fx_d));
    fy = static_cast<float>(fy_d - floor(fy_d));
    fz = static_cast<float>(fz_d - floor(fz_d));
    if (fx >= 1.0f) fx -= 1.0f;
    if (fy >= 1.0f) fy -= 1.0f;
    if (fz >= 1.0f) fz -= 1.0f;
  }
  fx = __shfl_sync(qmask, fx, 0, 4);
  fy = __shfl_sync(qmask, fy, 0, 4);
  fz = __shfl_sync(qmask, fz, 0, 4);

  const float ux = fx * static_cast<float>(k0);
  const float uy = fy * static_cast<float>(k1);
  const float uz = fz * static_cast<float>(k2);

  const int32_t g0x = min(k0 - 1, max(0, static_cast<int32_t>(floorf(ux))));
  const int32_t g0y = min(k1 - 1, max(0, static_cast<int32_t>(floorf(uy))));
  const int32_t g0z = min(k2 - 1, max(0, static_cast<int32_t>(floorf(uz))));

  float mx[4], my[4], mz[4];
  bspline4_weights_only_f32(ux - static_cast<float>(g0x), mx);
  bspline4_weights_only_f32(uy - static_cast<float>(g0y), my);
  bspline4_weights_only_f32(uz - static_cast<float>(g0z), mz);

  int32_t nz = g0z - c;
  if (nz < 0) nz += k2;
  const float q_mz = qi * mz[c];

#pragma unroll
  for (int a = 0; a < 4; ++a) {
    int32_t nx = g0x - a;
    if (nx < 0) nx += k0;
    const int32_t x_base = nx * k1;
    const float q_mz_mx = q_mz * mx[a];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      int32_t ny = g0y - b;
      if (ny < 0) ny += k1;
      atomicAdd(d_q_grid_f + ((x_base + ny) * k2 + nz), q_mz_mx * my[b]);
    }
  }
}

// Precompute FP32 reciprocal-space influence function G(k) = (4*pi*k_e / (V*k^2)) * B^2(k) * exp(-k^2 / 4*beta^2)
// into a compact cached table (~363 KiB for 60x50x60) refreshed only when cell/beta changes.
inline __global__ void pme_build_influence_cache_spfp_kernel(
    int32_t k0, int32_t k1, int32_t k2,
    GmdBox cell,
    float beta,
    const float* __restrict__ d_bm0_f,
    const float* __restrict__ d_bm1_f,
    const float* __restrict__ d_bm2_f,
    float* __restrict__ d_g_cache_f) {
  const int32_t k2h = k2 / 2 + 1;
  const int32_t total = k0 * k1 * k2h;
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int32_t m2 = idx % k2h;
  const int32_t tmp = idx / k2h;
  const int32_t m1 = tmp % k1;
  const int32_t m0 = tmp / k1;
  if (m0 == 0 && m1 == 0 && m2 == 0) {
    d_g_cache_f[idx] = 0.0f;
    return;
  }
  const int32_t mp0 = (m0 <= k0 / 2) ? m0 : (m0 - k0);
  const int32_t mp1 = (m1 <= k1 / 2) ? m1 : (m1 - k1);
  const int32_t mp2 = m2;
  const float fm0 = static_cast<float>(mp0);
  const float fm1 = static_cast<float>(mp1);
  const float fm2 = static_cast<float>(mp2);
  const float two_pi = static_cast<float>(2.0 * kPi);
  const float kx = two_pi * (static_cast<float>(cell.inv_lx) * fm0);
  const float ky = two_pi * (static_cast<float>(cell.hinv_xy) * fm0 +
                             static_cast<float>(cell.inv_ly) * fm1);
  const float kz = two_pi * (static_cast<float>(cell.hinv_xz) * fm0 +
                             static_cast<float>(cell.hinv_yz) * fm1 +
                             static_cast<float>(cell.inv_lz) * fm2);
  const float k2_sq = fmaf(kx, kx, fmaf(ky, ky, kz * kz));
  const float vol = static_cast<float>(cell.volume());
  const float b2_prod = __ldg(d_bm0_f + m0) * __ldg(d_bm1_f + m1) * __ldg(d_bm2_f + m2);
  const float inv_4beta2 = 0.25f / (beta * beta);
  d_g_cache_f[idx] =
      (static_cast<float>(4.0 * kPi * kCoulombEvAng) / (vol * k2_sq)) *
      b2_prod * __expf(-k2_sq * inv_4beta2);
}

// Fast cached force-only SPFP reciprocal convolution: single coalesced multiply per mode!
inline __global__ void pme_reciprocal_convolution_cached_spfp_kernel(
    int32_t total,
    const float* __restrict__ d_g_cache_f,
    cufftComplex* __restrict__ d_q_hat_f) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const float g_val = __ldg(d_g_cache_f + idx);
  const cufftComplex qh = d_q_hat_f[idx];
  d_q_hat_f[idx] = make_cuComplex(qh.x * g_val, qh.y * g_val);
}

// SPFP reciprocal-space influence convolution (FP32 spectrum, FP64 energy/virial).
inline __global__ void pme_reciprocal_convolution_spfp_kernel(
    int32_t k0, int32_t k1, int32_t k2,
    GmdBox cell,
    float beta,
    const float* __restrict__ d_bm0_f,
    const float* __restrict__ d_bm1_f,
    const float* __restrict__ d_bm2_f,
    cufftComplex* __restrict__ d_q_hat_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t k2h = k2 / 2 + 1;
  const int32_t total = k0 * k1 * k2h;
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  double e_acc = 0.0;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (idx < total) {
    const int32_t m2 = idx % k2h;
    const int32_t tmp = idx / k2h;
    const int32_t m1 = tmp % k1;
    const int32_t m0 = tmp / k1;

    if (m0 == 0 && m1 == 0 && m2 == 0) {
      d_q_hat_f[idx] = make_cuComplex(0.0f, 0.0f);
    } else {
      const int32_t mp0 = (m0 <= k0 / 2) ? m0 : (m0 - k0);
      const int32_t mp1 = (m1 <= k1 / 2) ? m1 : (m1 - k1);
      const int32_t mp2 = m2;

      const float fm0 = static_cast<float>(mp0);
      const float fm1 = static_cast<float>(mp1);
      const float fm2 = static_cast<float>(mp2);
      const float two_pi = static_cast<float>(2.0 * kPi);
      const float kx = two_pi * (static_cast<float>(cell.inv_lx) * fm0);
      const float ky = two_pi * (static_cast<float>(cell.hinv_xy) * fm0 +
                                 static_cast<float>(cell.inv_ly) * fm1);
      const float kz = two_pi * (static_cast<float>(cell.hinv_xz) * fm0 +
                                 static_cast<float>(cell.hinv_yz) * fm1 +
                                 static_cast<float>(cell.inv_lz) * fm2);
      const float k2_sq = fmaf(kx, kx, fmaf(ky, ky, kz * kz));

      const float vol = static_cast<float>(cell.volume());
      const float b2_prod = __ldg(d_bm0_f + m0) * __ldg(d_bm1_f + m1) * __ldg(d_bm2_f + m2);
      const float inv_4beta2 = 0.25f / (beta * beta);
      const float g_val =
          (static_cast<float>(4.0 * kPi * kCoulombEvAng) / (vol * k2_sq)) *
          b2_prod * __expf(-k2_sq * inv_4beta2);

      const cufftComplex qh = d_q_hat_f[idx];
      d_q_hat_f[idx] = make_cuComplex(qh.x * g_val, qh.y * g_val);

      if (d_pe != nullptr || d_vir6 != nullptr) {
        const float q2_mag = fmaf(qh.x, qh.x, qh.y * qh.y);
        const float mult = (m2 > 0 && (2 * m2 < k2)) ? 2.0f : 1.0f;
        const float em = 0.5f * mult * g_val * q2_mag;
        e_acc = static_cast<double>(em);
        if (d_vir6 != nullptr) {
          const float c_k = 2.0f * (1.0f / k2_sq + inv_4beta2);
          wxx = static_cast<double>(em * fmaf(-c_k * kx, kx, 1.0f));
          wyy = static_cast<double>(em * fmaf(-c_k * ky, ky, 1.0f));
          wzz = static_cast<double>(em * fmaf(-c_k * kz, kz, 1.0f));
          wxy = static_cast<double>(em * (-c_k * kx * ky));
          wxz = static_cast<double>(em * (-c_k * kx * kz));
          wyz = static_cast<double>(em * (-c_k * ky * kz));
        }
      }
    }
  }

  if (d_pe != nullptr) accum_energy_warp(e_acc, d_pe);
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

// SPFP reciprocal B-spline force interpolation: 4 threads per atom (coalesced along k2),
// avoiding 16x redundant fractional-coordinate/B-spline recomputation while reducing
// across 4 lanes in 2 warp shuffles.
inline __global__ void pme_gather_forces_bspline4_spfp_kernel(
    int32_t nlocal,
    int32_t k0, int32_t k1, int32_t k2,
    GmdBox cell,
    const double* __restrict__ d_x,
    const double* __restrict__ d_q,
    const float* __restrict__ d_phi_grid_f,
    double* __restrict__ d_f,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t i = tid >> 2;
  if (i >= nlocal) return;
  const float qi = static_cast<float>(__ldg(d_q + i));
  if (qi == 0.0f) return;

  const int32_t c = tid & 3;

  // All 4 lanes in `qmask` share atom `i` and `qi != 0`: compute FP64 cart_to_frac
  // once on lane c==0 and broadcast via 4-lane shuffle (4x less FP64 pipe traffic).
  const unsigned qmask_f = 0xFu << (threadIdx.x & 28);
  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  if (c == 0) {
    double fx_d, fy_d, fz_d;
    cell.cart_to_frac(__ldg(d_x + 3 * i + 0) - cell.lo[0],
                      __ldg(d_x + 3 * i + 1) - cell.lo[1],
                      __ldg(d_x + 3 * i + 2) - cell.lo[2],
                      fx_d, fy_d, fz_d);
    fx = static_cast<float>(fx_d - floor(fx_d));
    fy = static_cast<float>(fy_d - floor(fy_d));
    fz = static_cast<float>(fz_d - floor(fz_d));
    if (fx >= 1.0f) fx -= 1.0f;
    if (fy >= 1.0f) fy -= 1.0f;
    if (fz >= 1.0f) fz -= 1.0f;
  }
  fx = __shfl_sync(qmask_f, fx, 0, 4);
  fy = __shfl_sync(qmask_f, fy, 0, 4);
  fz = __shfl_sync(qmask_f, fz, 0, 4);

  const float ux = fx * static_cast<float>(k0);
  const float uy = fy * static_cast<float>(k1);
  const float uz = fz * static_cast<float>(k2);

  const int32_t g0x = min(k0 - 1, max(0, static_cast<int32_t>(floorf(ux))));
  const int32_t g0y = min(k1 - 1, max(0, static_cast<int32_t>(floorf(uy))));
  const int32_t g0z = min(k2 - 1, max(0, static_cast<int32_t>(floorf(uz))));

  float mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
  bspline4_weights_and_derivs_f32(ux - static_cast<float>(g0x), mx, dmx);
  bspline4_weights_and_derivs_f32(uy - static_cast<float>(g0y), my, dmy);
  bspline4_weights_and_derivs_f32(uz - static_cast<float>(g0z), mz, dmz);

  int32_t nz = g0z - c;
  if (nz < 0) nz += k2;
  const float mzc = mz[c];
  const float dmzc = dmz[c];

  float dphi_dux = 0.0f, dphi_duy = 0.0f, dphi_duz = 0.0f;
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    int32_t nx = g0x - a;
    if (nx < 0) nx += k0;
    const int32_t x_base = nx * k1;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      int32_t ny = g0y - b;
      if (ny < 0) ny += k1;
      const float phi = __ldg(d_phi_grid_f + ((x_base + ny) * k2 + nz));
      const float phi_mzc = phi * mzc;
      dphi_dux = fmaf(phi_mzc, dmx[a] * my[b], dphi_dux);
      dphi_duy = fmaf(phi_mzc, mx[a] * dmy[b], dphi_duy);
      dphi_duz = fmaf(phi * dmzc, mx[a] * my[b], dphi_duz);
    }
  }

  const unsigned qmask = 0xFu << (threadIdx.x & 28);
  dphi_dux += __shfl_xor_sync(qmask, dphi_dux, 2, 4);
  dphi_dux += __shfl_xor_sync(qmask, dphi_dux, 1, 4);
  dphi_duy += __shfl_xor_sync(qmask, dphi_duy, 2, 4);
  dphi_duy += __shfl_xor_sync(qmask, dphi_duy, 1, 4);
  dphi_duz += __shfl_xor_sync(qmask, dphi_duz, 2, 4);
  dphi_duz += __shfl_xor_sync(qmask, dphi_duz, 1, 4);

  if (c == 0) {
    const float dphi_ds0 = static_cast<float>(k0) * dphi_dux;
    const float dphi_ds1 = static_cast<float>(k1) * dphi_duy;
    const float dphi_ds2 = static_cast<float>(k2) * dphi_duz;
    const double qid = static_cast<double>(qi);
    d_f[3 * i + 0] -= qid * (cell.inv_lx * static_cast<double>(dphi_ds0));
    d_f[3 * i + 1] -= qid * (cell.hinv_xy * static_cast<double>(dphi_ds0) +
                             cell.inv_ly * static_cast<double>(dphi_ds1));
    d_f[3 * i + 2] -= qid * (cell.hinv_xz * static_cast<double>(dphi_ds0) +
                             cell.hinv_yz * static_cast<double>(dphi_ds1) +
                             cell.inv_lz * static_cast<double>(dphi_ds2));
  }
}

// Concurrent SPFP reciprocal B-spline force gather writing into a dedicated FP32 buffer
// `d_f_pme_f32` so it can run on `pme_stream` completely overlapped with direct nonbonded
// & bonded kernels, then merge into `d_f` alongside `d_f_f32` in one coalesced pass.
inline __global__ void pme_gather_forces_bspline4_spfp_f32_kernel(
    int32_t nlocal,
    int32_t k0, int32_t k1, int32_t k2,
    GmdBox cell,
    const double* __restrict__ d_x,
    const double* __restrict__ d_q,
    const float* __restrict__ d_phi_grid_f,
    float* __restrict__ d_f_pme_f32,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t i = tid >> 2;
  if (i >= nlocal) return;
  const int32_t c = tid & 3;
  const float qi = static_cast<float>(__ldg(d_q + i));
  if (qi == 0.0f) {
    if (c == 0) {
      d_f_pme_f32[3 * i + 0] = 0.0f;
      d_f_pme_f32[3 * i + 1] = 0.0f;
      d_f_pme_f32[3 * i + 2] = 0.0f;
    }
    return;
  }

  // All 4 lanes in `qmask` share atom `i` and `qi != 0`: compute FP64 cart_to_frac
  // once on lane c==0 and broadcast via 4-lane shuffle (4x less FP64 pipe traffic).
  const unsigned qmask_f = 0xFu << (threadIdx.x & 28);
  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  if (c == 0) {
    double fx_d, fy_d, fz_d;
    cell.cart_to_frac(__ldg(d_x + 3 * i + 0) - cell.lo[0],
                      __ldg(d_x + 3 * i + 1) - cell.lo[1],
                      __ldg(d_x + 3 * i + 2) - cell.lo[2],
                      fx_d, fy_d, fz_d);
    fx = static_cast<float>(fx_d - floor(fx_d));
    fy = static_cast<float>(fy_d - floor(fy_d));
    fz = static_cast<float>(fz_d - floor(fz_d));
    if (fx >= 1.0f) fx -= 1.0f;
    if (fy >= 1.0f) fy -= 1.0f;
    if (fz >= 1.0f) fz -= 1.0f;
  }
  fx = __shfl_sync(qmask_f, fx, 0, 4);
  fy = __shfl_sync(qmask_f, fy, 0, 4);
  fz = __shfl_sync(qmask_f, fz, 0, 4);

  const float ux = fx * static_cast<float>(k0);
  const float uy = fy * static_cast<float>(k1);
  const float uz = fz * static_cast<float>(k2);

  const int32_t g0x = min(k0 - 1, max(0, static_cast<int32_t>(floorf(ux))));
  const int32_t g0y = min(k1 - 1, max(0, static_cast<int32_t>(floorf(uy))));
  const int32_t g0z = min(k2 - 1, max(0, static_cast<int32_t>(floorf(uz))));

  float mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
  bspline4_weights_and_derivs_f32(ux - static_cast<float>(g0x), mx, dmx);
  bspline4_weights_and_derivs_f32(uy - static_cast<float>(g0y), my, dmy);
  bspline4_weights_and_derivs_f32(uz - static_cast<float>(g0z), mz, dmz);

  int32_t nz = g0z - c;
  if (nz < 0) nz += k2;
  const float mzc = mz[c];
  const float dmzc = dmz[c];

  float dphi_dux = 0.0f, dphi_duy = 0.0f, dphi_duz = 0.0f;
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    int32_t nx = g0x - a;
    if (nx < 0) nx += k0;
    const int32_t x_base = nx * k1;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      int32_t ny = g0y - b;
      if (ny < 0) ny += k1;
      const float phi = __ldg(d_phi_grid_f + ((x_base + ny) * k2 + nz));
      const float phi_mzc = phi * mzc;
      dphi_dux = fmaf(phi_mzc, dmx[a] * my[b], dphi_dux);
      dphi_duy = fmaf(phi_mzc, mx[a] * dmy[b], dphi_duy);
      dphi_duz = fmaf(phi * dmzc, mx[a] * my[b], dphi_duz);
    }
  }

  const unsigned qmask = 0xFu << (threadIdx.x & 28);
  dphi_dux += __shfl_xor_sync(qmask, dphi_dux, 2, 4);
  dphi_dux += __shfl_xor_sync(qmask, dphi_dux, 1, 4);
  dphi_duy += __shfl_xor_sync(qmask, dphi_duy, 2, 4);
  dphi_duy += __shfl_xor_sync(qmask, dphi_duy, 1, 4);
  dphi_duz += __shfl_xor_sync(qmask, dphi_duz, 2, 4);
  dphi_duz += __shfl_xor_sync(qmask, dphi_duz, 1, 4);

  if (c == 0) {
    const float dphi_ds0 = static_cast<float>(k0) * dphi_dux;
    const float dphi_ds1 = static_cast<float>(k1) * dphi_duy;
    const float dphi_ds2 = static_cast<float>(k2) * dphi_duz;
    const float f0 = -qi * (static_cast<float>(cell.inv_lx) * dphi_ds0);
    const float f1 = -qi * (static_cast<float>(cell.hinv_xy) * dphi_ds0 +
                            static_cast<float>(cell.inv_ly) * dphi_ds1);
    const float f2 = -qi * (static_cast<float>(cell.hinv_xz) * dphi_ds0 +
                            static_cast<float>(cell.hinv_yz) * dphi_ds1 +
                            static_cast<float>(cell.inv_lz) * dphi_ds2);
    d_f_pme_f32[3 * i + 0] = f0;
    d_f_pme_f32[3 * i + 1] = f1;
    d_f_pme_f32[3 * i + 2] = f2;
  }
}

// Spread atomic charges q_i onto 3D real mesh Q(n0, n1, n2) of shape (K0, K1, K2)
// in fractional cell coordinates s = H^{-1} (r - lo).
inline __global__ void pme_spread_bspline4_kernel(
    int32_t nlocal,
    int32_t k0, int32_t k1, int32_t k2,
    GmdBox cell,
    const double* __restrict__ d_x,
    const double* __restrict__ d_q,
    double* __restrict__ d_q_grid,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  const double qi = d_q[i];
  if (qi == 0.0) return;

  double fx, fy, fz;
  cell.cart_to_frac(d_x[3 * i + 0] - cell.lo[0],
                    d_x[3 * i + 1] - cell.lo[1],
                    d_x[3 * i + 2] - cell.lo[2],
                    fx, fy, fz);
  fx -= floor(fx);
  fy -= floor(fy);
  fz -= floor(fz);
  if (fx >= 1.0) fx -= 1.0;
  if (fy >= 1.0) fy -= 1.0;
  if (fz >= 1.0) fz -= 1.0;

  const double ux = fx * static_cast<double>(k0);
  const double uy = fy * static_cast<double>(k1);
  const double uz = fz * static_cast<double>(k2);

  const int32_t g0x = min(k0 - 1, max(0, static_cast<int32_t>(floor(ux))));
  const int32_t g0y = min(k1 - 1, max(0, static_cast<int32_t>(floor(uy))));
  const int32_t g0z = min(k2 - 1, max(0, static_cast<int32_t>(floor(uz))));

  double mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
  bspline4_weights_and_derivs(ux - static_cast<double>(g0x), mx, dmx);
  bspline4_weights_and_derivs(uy - static_cast<double>(g0y), my, dmy);
  bspline4_weights_and_derivs(uz - static_cast<double>(g0z), mz, dmz);

  for (int a = 0; a < 4; ++a) {
    int32_t nx = g0x - a;
    if (nx < 0) nx += k0;
    const double q_mx = qi * mx[a];
    for (int b = 0; b < 4; ++b) {
      int32_t ny = g0y - b;
      if (ny < 0) ny += k1;
      const double q_mxy = q_mx * my[b];
      const int32_t row_base = (nx * k1 + ny) * k2;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        int32_t nz = g0z - c;
        if (nz < 0) nz += k2;
        atomicAdd(d_q_grid + (row_base + nz), q_mxy * mz[c]);
      }
    }
  }
}

// Reciprocal-space influence convolution in R2C half-spectrum (K0 x K1 x (K2/2 + 1)):
//   k(m) = 2*pi * (H^{-1})^T * m
//   Q_hat(m) <- G(m) * Q_hat(m)
//   E_rec = 0.5 * sum_{m != 0} mult(m2) * G(m) * |Q_hat(m)|^2
//   W_ab^rec = 0.5 * sum_{m != 0} mult(m2) * G(m) * |Q_hat(m)|^2 * [delta_ab - 2*(1/k^2 + 1/(4*beta^2)) * k_a * k_b]
inline __global__ void pme_reciprocal_convolution_kernel(
    int32_t k0, int32_t k1, int32_t k2,
    GmdBox cell,
    double beta,
    const double* __restrict__ d_bm0,
    const double* __restrict__ d_bm1,
    const double* __restrict__ d_bm2,
    cufftDoubleComplex* __restrict__ d_q_hat,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t k2h = k2 / 2 + 1;
  const int32_t total = k0 * k1 * k2h;
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  double e_acc = 0.0;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (idx < total) {
    const int32_t m2 = idx % k2h;
    const int32_t tmp = idx / k2h;
    const int32_t m1 = tmp % k1;
    const int32_t m0 = tmp / k1;

    if (m0 == 0 && m1 == 0 && m2 == 0) {
      d_q_hat[idx] = make_cuDoubleComplex(0.0, 0.0);
    } else {
      const int32_t mp0 = (m0 <= k0 / 2) ? m0 : (m0 - k0);
      const int32_t mp1 = (m1 <= k1 / 2) ? m1 : (m1 - k1);
      const int32_t mp2 = m2;  // 0 <= m2 <= k2/2

      const double fm0 = static_cast<double>(mp0);
      const double fm1 = static_cast<double>(mp1);
      const double fm2 = static_cast<double>(mp2);
      const double kx = 2.0 * kPi * (cell.inv_lx * fm0);
      const double ky = 2.0 * kPi * (cell.hinv_xy * fm0 + cell.inv_ly * fm1);
      const double kz = 2.0 * kPi * (cell.hinv_xz * fm0 + cell.hinv_yz * fm1 + cell.inv_lz * fm2);
      const double k2_sq = kx * kx + ky * ky + kz * kz;

      const double vol = cell.volume();
      const double b2_prod = d_bm0[m0] * d_bm1[m1] * d_bm2[m2];
      const double inv_4beta2 = 0.25 / (beta * beta);
      const double g_val =
          (4.0 * kPi * kCoulombEvAng / (vol * k2_sq)) * b2_prod * exp(-k2_sq * inv_4beta2);

      const cufftDoubleComplex qh = d_q_hat[idx];
      const double q2_mag = qh.x * qh.x + qh.y * qh.y;
      d_q_hat[idx] = make_cuDoubleComplex(qh.x * g_val, qh.y * g_val);

      // Hermitian symmetry multiplicity along the R2C axis m2.
      const double mult = (m2 > 0 && (2 * m2 < k2)) ? 2.0 : 1.0;
      const double em = 0.5 * mult * g_val * q2_mag;
      e_acc = em;

      if (d_vir6 != nullptr) {
        const double c_k = 2.0 * (1.0 / k2_sq + inv_4beta2);
        wxx = em * (1.0 - c_k * kx * kx);
        wyy = em * (1.0 - c_k * ky * ky);
        wzz = em * (1.0 - c_k * kz * kz);
        wxy = em * (-c_k * kx * ky);
        wxz = em * (-c_k * kx * kz);
        wyz = em * (-c_k * ky * kz);
      }
    }
  }

  if (d_pe != nullptr) accum_energy_warp(e_acc, d_pe);
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

// Interpolate reciprocal electrostatic forces F_i^rec = -q_i * (H^{-1})^T * grad_s Phi(s_i).
inline __global__ void pme_gather_forces_bspline4_kernel(
    int32_t nlocal,
    int32_t k0, int32_t k1, int32_t k2,
    GmdBox cell,
    const double* __restrict__ d_x,
    const double* __restrict__ d_q,
    const double* __restrict__ d_phi_grid,
    double* __restrict__ d_f,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  const double qi = d_q[i];
  if (qi == 0.0) return;

  double fx, fy, fz;
  cell.cart_to_frac(d_x[3 * i + 0] - cell.lo[0],
                    d_x[3 * i + 1] - cell.lo[1],
                    d_x[3 * i + 2] - cell.lo[2],
                    fx, fy, fz);
  fx -= floor(fx);
  fy -= floor(fy);
  fz -= floor(fz);
  if (fx >= 1.0) fx -= 1.0;
  if (fy >= 1.0) fy -= 1.0;
  if (fz >= 1.0) fz -= 1.0;

  const double ux = fx * static_cast<double>(k0);
  const double uy = fy * static_cast<double>(k1);
  const double uz = fz * static_cast<double>(k2);

  const int32_t g0x = min(k0 - 1, max(0, static_cast<int32_t>(floor(ux))));
  const int32_t g0y = min(k1 - 1, max(0, static_cast<int32_t>(floor(uy))));
  const int32_t g0z = min(k2 - 1, max(0, static_cast<int32_t>(floor(uz))));

  double mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
  bspline4_weights_and_derivs(ux - static_cast<double>(g0x), mx, dmx);
  bspline4_weights_and_derivs(uy - static_cast<double>(g0y), my, dmy);
  bspline4_weights_and_derivs(uz - static_cast<double>(g0z), mz, dmz);

  double dphi_dux = 0.0, dphi_duy = 0.0, dphi_duz = 0.0;
  for (int a = 0; a < 4; ++a) {
    int32_t nx = g0x - a;
    if (nx < 0) nx += k0;
    for (int b = 0; b < 4; ++b) {
      int32_t ny = g0y - b;
      if (ny < 0) ny += k1;
      const int32_t row_base = (nx * k1 + ny) * k2;
      const double mx_my = mx[a] * my[b];
      const double dmx_my = dmx[a] * my[b];
      const double mx_dmy = mx[a] * dmy[b];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        int32_t nz = g0z - c;
        if (nz < 0) nz += k2;
        const double phi = d_phi_grid[row_base + nz];
        dphi_dux += phi * dmx_my * mz[c];
        dphi_duy += phi * mx_dmy * mz[c];
        dphi_duz += phi * mx_my * dmz[c];
      }
    }
  }

  const double dphi_ds0 = static_cast<double>(k0) * dphi_dux;
  const double dphi_ds1 = static_cast<double>(k1) * dphi_duy;
  const double dphi_ds2 = static_cast<double>(k2) * dphi_duz;
  d_f[3 * i + 0] -= qi * (cell.inv_lx * dphi_ds0);
  d_f[3 * i + 1] -= qi * (cell.hinv_xy * dphi_ds0 + cell.inv_ly * dphi_ds1);
  d_f[3 * i + 2] -= qi * (cell.hinv_xz * dphi_ds0 + cell.hinv_yz * dphi_ds1 + cell.inv_lz * dphi_ds2);
}

// Interpolate reciprocal electrostatic potential Phi(r_I) [eV/e] and electric field
// E(r_I) = -grad_r Phi(r_I) [eV/(e*A)] at arbitrary site positions using the exact
// 4th-order B-spline weights and derivatives of the already-solved PME mesh `d_phi_grid`.
inline __global__ void pme_eval_phi_and_efield_at_sites_kernel(
    int32_t n_sites,
    int32_t k0, int32_t k1, int32_t k2,
    GmdBox cell,
    const double* __restrict__ d_site_x,
    const double* __restrict__ d_phi_grid,
    double* __restrict__ d_site_phi,
    double* __restrict__ d_site_efield) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_sites) return;

  double fx, fy, fz;
  cell.cart_to_frac(d_site_x[3 * i + 0] - cell.lo[0],
                    d_site_x[3 * i + 1] - cell.lo[1],
                    d_site_x[3 * i + 2] - cell.lo[2],
                    fx, fy, fz);
  fx -= floor(fx);
  fy -= floor(fy);
  fz -= floor(fz);
  if (fx >= 1.0) fx -= 1.0;
  if (fy >= 1.0) fy -= 1.0;
  if (fz >= 1.0) fz -= 1.0;

  const double ux = fx * static_cast<double>(k0);
  const double uy = fy * static_cast<double>(k1);
  const double uz = fz * static_cast<double>(k2);

  const int32_t g0x = min(k0 - 1, max(0, static_cast<int32_t>(floor(ux))));
  const int32_t g0y = min(k1 - 1, max(0, static_cast<int32_t>(floor(uy))));
  const int32_t g0z = min(k2 - 1, max(0, static_cast<int32_t>(floor(uz))));

  double mx[4], my[4], mz[4], dmx[4], dmy[4], dmz[4];
  bspline4_weights_and_derivs(ux - static_cast<double>(g0x), mx, dmx);
  bspline4_weights_and_derivs(uy - static_cast<double>(g0y), my, dmy);
  bspline4_weights_and_derivs(uz - static_cast<double>(g0z), mz, dmz);

  double phi_val = 0.0;
  double dphi_dux = 0.0, dphi_duy = 0.0, dphi_duz = 0.0;
  for (int a = 0; a < 4; ++a) {
    int32_t nx = g0x - a;
    if (nx < 0) nx += k0;
    for (int b = 0; b < 4; ++b) {
      int32_t ny = g0y - b;
      if (ny < 0) ny += k1;
      const int32_t row_base = (nx * k1 + ny) * k2;
      const double mx_my = mx[a] * my[b];
      const double dmx_my = dmx[a] * my[b];
      const double mx_dmy = mx[a] * dmy[b];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        int32_t nz = g0z - c;
        if (nz < 0) nz += k2;
        const double phi = d_phi_grid[row_base + nz];
        phi_val += phi * mx_my * mz[c];
        dphi_dux += phi * dmx_my * mz[c];
        dphi_duy += phi * mx_dmy * mz[c];
        dphi_duz += phi * mx_my * dmz[c];
      }
    }
  }

  const double dphi_ds0 = static_cast<double>(k0) * dphi_dux;
  const double dphi_ds1 = static_cast<double>(k1) * dphi_duy;
  const double dphi_ds2 = static_cast<double>(k2) * dphi_duz;
  d_site_phi[i] = phi_val;
  d_site_efield[3 * i + 0] = -(cell.inv_lx * dphi_ds0);
  d_site_efield[3 * i + 1] = -(cell.hinv_xy * dphi_ds0 + cell.inv_ly * dphi_ds1);
  d_site_efield[3 * i + 2] = -(cell.hinv_xz * dphi_ds0 + cell.hinv_yz * dphi_ds1 + cell.inv_lz * dphi_ds2);
}

// SPFP excluded-pair reciprocal Gaussian subtraction -k_e * q_i * q_j * erf(beta * r) / r.
inline __global__ void pme_excluded_erf_correction_spfp_kernel(
    int32_t n_excl,
    float beta,
    GmdBox cell,
    const int32_t* __restrict__ d_excl_pairs,
    const double* __restrict__ d_q,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t e_idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double e = 0.0;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (e_idx < n_excl) {
    const int32_t i = __ldg(d_excl_pairs + 2 * e_idx + 0);
    const int32_t j = __ldg(d_excl_pairs + 2 * e_idx + 1);
    const float qq = static_cast<float>(kCoulombEvAng) *
                     static_cast<float>(__ldg(d_q + i)) *
                     static_cast<float>(__ldg(d_q + j));
    if (qq != 0.0f) {
      double dxd, dyd, dzd;
      mic_delta(__ldg(d_x + 3 * i + 0), __ldg(d_x + 3 * i + 1), __ldg(d_x + 3 * i + 2),
                __ldg(d_x + 3 * j + 0), __ldg(d_x + 3 * j + 1), __ldg(d_x + 3 * j + 2),
                cell, dxd, dyd, dzd);
      const float dx = static_cast<float>(dxd);
      const float dy = static_cast<float>(dyd);
      const float dz = static_cast<float>(dzd);
      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      const float r = sqrtf(fmaxf(r2, 1e-18f));
      const float br = beta * r;
      float f_over_r = 0.0f;
      if (br >= 0.15f) {
        const float erf_br = erff(br);
        const float inv_r = 1.0f / r;
        if (d_pe != nullptr) e = -static_cast<double>(qq * erf_br * inv_r);
        f_over_r = qq * (static_cast<float>(kTwoOverSqrtPi) * br * __expf(-br * br) - erf_br) *
                   (inv_r * inv_r * inv_r);
      } else {
        // Cancellation-free 4-term Taylor series for small beta*r (e.g. TIP4P O-M or Drude
        // virtual sites): exact to full FP32 precision (< 2e-9 relative error for br < 0.15)
        // with zero division by r^3.
        const float br2 = br * br;
        if (d_pe != nullptr) {
          const float poly_e =
              fmaf(br2, fmaf(br2, fmaf(br2, -1.0f / 42.0f, 0.1f), -1.0f / 3.0f), 1.0f);
          e = -static_cast<double>(qq * static_cast<float>(kTwoOverSqrtPi) * beta * poly_e);
        }
        const float poly_f =
            fmaf(br2, fmaf(br2, fmaf(br2, -1.0f / 27.0f, 1.0f / 7.0f), -0.4f), 2.0f / 3.0f);
        f_over_r = -qq * static_cast<float>(kTwoOverSqrtPi) * (beta * beta * beta) * poly_f;
      }
      const double fjx = static_cast<double>(f_over_r * dx);
      const double fjy = static_cast<double>(f_over_r * dy);
      const double fjz = static_cast<double>(f_over_r * dz);
      atomicAdd(d_f + 3 * i + 0, -fjx);
      atomicAdd(d_f + 3 * i + 1, -fjy);
      atomicAdd(d_f + 3 * i + 2, -fjz);
      atomicAdd(d_f + 3 * j + 0, fjx);
      atomicAdd(d_f + 3 * j + 1, fjy);
      atomicAdd(d_f + 3 * j + 2, fjz);
      if (d_vir6 != nullptr) {
        wxx = dxd * fjx;
        wyy = dyd * fjy;
        wzz = dzd * fjz;
        wxy = dxd * fjy;
        wxz = dxd * fjz;
        wyz = dyd * fjz;
      }
    }
  }
  if (d_pe != nullptr) accum_energy_warp(e, d_pe);
  if (d_vir6 != nullptr) accum_virial6_cta(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

// SPFP PME excluded-pair erf correction writing native FP32 atomics into `d_f_f32` and
// reducing virial at CTA granularity (4x fewer FP64 virial atomics, zero FP64 force CAS).
inline __global__ void pme_excluded_erf_correction_spfp_f32_kernel(
    int32_t n_excl,
    float beta,
    GmdBox cell,
    const int32_t* __restrict__ d_excl_pairs,
    const double* __restrict__ d_q,
    const double* __restrict__ d_x,
    float* __restrict__ d_f_f32,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t e_idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  float e = 0.0f;
  float wxx = 0.0f, wyy = 0.0f, wzz = 0.0f, wxy = 0.0f, wxz = 0.0f, wyz = 0.0f;

  if (e_idx < n_excl) {
    const int32_t i = __ldg(d_excl_pairs + 2 * e_idx + 0);
    const int32_t j = __ldg(d_excl_pairs + 2 * e_idx + 1);
    const float qq = static_cast<float>(kCoulombEvAng) *
                     static_cast<float>(__ldg(d_q + i)) *
                     static_cast<float>(__ldg(d_q + j));
    if (qq != 0.0f) {
      float dx, dy, dz;
      mic_delta_f32(__ldg(d_x + 3 * i + 0), __ldg(d_x + 3 * i + 1), __ldg(d_x + 3 * i + 2),
                    __ldg(d_x + 3 * j + 0), __ldg(d_x + 3 * j + 1), __ldg(d_x + 3 * j + 2),
                    cell, dx, dy, dz);
      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      const float r = sqrtf(fmaxf(r2, 1e-18f));
      const float br = beta * r;
      float f_over_r = 0.0f;
      if (br >= 0.15f) {
        const float erf_br = erff(br);
        const float inv_r = 1.0f / r;
        if (d_pe != nullptr) e = -qq * erf_br * inv_r;
        f_over_r = qq * (static_cast<float>(kTwoOverSqrtPi) * br * __expf(-br * br) - erf_br) *
                   (inv_r * inv_r * inv_r);
      } else {
        const float br2 = br * br;
        if (d_pe != nullptr) {
          const float poly_e =
              fmaf(br2, fmaf(br2, fmaf(br2, -1.0f / 42.0f, 0.1f), -1.0f / 3.0f), 1.0f);
          e = -qq * static_cast<float>(kTwoOverSqrtPi) * beta * poly_e;
        }
        const float poly_f =
            fmaf(br2, fmaf(br2, fmaf(br2, -1.0f / 27.0f, 1.0f / 7.0f), -0.4f), 2.0f / 3.0f);
        f_over_r = -qq * static_cast<float>(kTwoOverSqrtPi) * (beta * beta * beta) * poly_f;
      }
      const float fjx = f_over_r * dx;
      const float fjy = f_over_r * dy;
      const float fjz = f_over_r * dz;
      atomicAdd(d_f_f32 + 3 * i + 0, -fjx);
      atomicAdd(d_f_f32 + 3 * i + 1, -fjy);
      atomicAdd(d_f_f32 + 3 * i + 2, -fjz);
      atomicAdd(d_f_f32 + 3 * j + 0, fjx);
      atomicAdd(d_f_f32 + 3 * j + 1, fjy);
      atomicAdd(d_f_f32 + 3 * j + 2, fjz);
      if (d_vir6 != nullptr) {
        wxx = dx * fjx;
        wyy = dy * fjy;
        wzz = dz * fjz;
        wxy = dx * fjy;
        wxz = dx * fjz;
        wyz = dy * fjz;
      }
    }
  }
  if (d_pe != nullptr) accum_energy_warp(static_cast<double>(e), d_pe);
  if (d_vir6 != nullptr) {
    accum_virial6_cta(static_cast<double>(wxx), static_cast<double>(wyy),
                      static_cast<double>(wzz), static_cast<double>(wxy),
                      static_cast<double>(wxz), static_cast<double>(wyz), d_vir6);
  }
}

// Subtract reciprocal Gaussian interaction -k_e * q_i * q_j * erf(beta * r) / r for excluded pairs.
inline __global__ void pme_excluded_erf_correction_kernel(
    int32_t n_excl,
    double beta,
    GmdBox cell,
    const int32_t* __restrict__ d_excl_pairs,
    const double* __restrict__ d_q,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t e_idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double e = 0.0;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (e_idx < n_excl) {
    const int32_t i = d_excl_pairs[2 * e_idx + 0];
    const int32_t j = d_excl_pairs[2 * e_idx + 1];
    const double qq = kCoulombEvAng * d_q[i] * d_q[j];
    if (qq != 0.0) {
      double dx, dy, dz;
      mic_delta(d_x[3 * i + 0], d_x[3 * i + 1], d_x[3 * i + 2],
                d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
                cell, dx, dy, dz);
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double r = sqrt(fmax(r2, 1e-24));
      double f_over_r = 0.0;
      if (r > 1e-8) {
        const double erf_br = erf(beta * r);
        e = -qq * (erf_br / r);
        // -du/dr / r = +qq * ( (2*beta/sqrt(pi))*r*exp(-beta^2*r^2) - erf(beta*r) ) / r^3
        f_over_r = qq * (kTwoOverSqrtPi * beta * r * exp(-beta * beta * r2) - erf_br) / (r2 * r);
      } else {
        e = -qq * kTwoOverSqrtPi * beta;
        f_over_r = -qq * (2.0 / 3.0) * kTwoOverSqrtPi * (beta * beta * beta);
      }
      const double fjx = f_over_r * dx;
      const double fjy = f_over_r * dy;
      const double fjz = f_over_r * dz;
      atomicAdd(d_f + 3 * i + 0, -fjx);
      atomicAdd(d_f + 3 * i + 1, -fjy);
      atomicAdd(d_f + 3 * i + 2, -fjz);
      atomicAdd(d_f + 3 * j + 0, fjx);
      atomicAdd(d_f + 3 * j + 1, fjy);
      atomicAdd(d_f + 3 * j + 2, fjz);
      if (d_vir6 != nullptr) {
        wxx = dx * fjx;
        wyy = dy * fjy;
        wzz = dz * fjz;
        wxy = dx * fjy;
        wxz = dx * fjz;
        wyz = dy * fjz;
      }
    }
  }
  if (d_pe != nullptr) accum_energy_warp(e, d_pe);
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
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
    const int32_t n_cplx = k0 * k1 * (k2 / 2 + 1);
    pme_build_influence_cache_spfp_kernel<<<(n_cplx + 127) / 128, 128, 0, stream>>>(
        k0, k1, k2, cell, static_cast<float>(beta), d_bm0_f, d_bm1_f, d_bm2_f, d_g_cache_f);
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
    const GmdBox cell_arg = (d_cell != nullptr) ? GmdBox{} : cell;

    if (mixed_precision) {
      if (d_cell == nullptr) {
        refresh_g_cache(cell, pme_stream);
      }
      cudaMemsetAsync(d_q_grid_f, 0, n_real * sizeof(float), pme_stream);
      pme_spread_bspline4_spfp_kernel<<<(nlocal + 31) / 32, 128, 0, pme_stream>>>(
          nlocal, k0, k1, k2, cell_arg, d_x, d_q, d_q_grid_f, d_cell);
      if (cufft.exec_r2c(plan_fwd, d_q_grid_f, d_q_hat_f) != CUFFT_SUCCESS) {
        throw std::runtime_error("cufftExecR2C failed in PME");
      }
      if (d_pe_ptr == nullptr && d_vir_ptr == nullptr && g_cache_valid && d_g_cache_f != nullptr) {
        pme_reciprocal_convolution_cached_spfp_kernel<<<(n_cplx + 127) / 128, 128, 0, pme_stream>>>(
            n_cplx, d_g_cache_f, d_q_hat_f);
      } else {
        pme_reciprocal_convolution_spfp_kernel<<<(n_cplx + 127) / 128, 128, 0, pme_stream>>>(
            k0, k1, k2, cell_arg, static_cast<float>(beta), d_bm0_f, d_bm1_f, d_bm2_f, d_q_hat_f,
            d_pe_ptr, d_vir_ptr, d_cell);
      }
      if (cufft.exec_c2r(plan_inv, d_q_hat_f, d_phi_grid_f) != CUFFT_SUCCESS) {
        throw std::runtime_error("cufftExecC2R failed in PME");
      }
    } else {
      cudaMemsetAsync(d_q_grid, 0, n_real * sizeof(double), pme_stream);
      pme_spread_bspline4_kernel<<<(nlocal + 127) / 128, 128, 0, pme_stream>>>(
          nlocal, k0, k1, k2, cell_arg, d_x, d_q, d_q_grid, d_cell);
      if (cufft.exec_d2z(plan_fwd, d_q_grid, d_q_hat) != CUFFT_SUCCESS) {
        throw std::runtime_error("cufftExecD2Z failed in PME");
      }
      pme_reciprocal_convolution_kernel<<<(n_cplx + 127) / 128, 128, 0, pme_stream>>>(
          k0, k1, k2, cell_arg, beta, d_bm0, d_bm1, d_bm2, d_q_hat, d_pe_ptr, d_vir_ptr, d_cell);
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
    const GmdBox cell_arg = (d_cell != nullptr) ? GmdBox{} : cell;
    pme_gather_forces_bspline4_spfp_f32_kernel<<<(nlocal + 31) / 32, 128, 0, pme_stream>>>(
        nlocal, k0, k1, k2, cell_arg, d_x, d_q, d_phi_grid_f, d_f_pme_f32, d_cell);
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
    const GmdBox cell_arg = (d_cell != nullptr) ? GmdBox{} : cell;
    if (mixed_precision) {
      pme_gather_forces_bspline4_spfp_kernel<<<(nlocal + 31) / 32, 128, 0, stream>>>(
          nlocal, k0, k1, k2, cell_arg, d_x, d_q, d_phi_grid_f, d_f, d_cell);
    } else {
      pme_gather_forces_bspline4_kernel<<<(nlocal + 127) / 128, 128, 0, stream>>>(
          nlocal, k0, k1, k2, cell_arg, d_x, d_q, d_phi_grid, d_f, d_cell);
    }

    if (n_excl_pairs > 0 && d_excl_pairs != nullptr) {
      if (mixed_precision) {
        pme_excluded_erf_correction_spfp_kernel<<<(n_excl_pairs + 127) / 128, 128, 0, stream>>>(
            n_excl_pairs, static_cast<float>(beta), cell_arg, d_excl_pairs, d_q, d_x, d_f, d_pe_ptr,
            d_vir_ptr, d_cell);
      } else {
        pme_excluded_erf_correction_kernel<<<(n_excl_pairs + 127) / 128, 128, 0, stream>>>(
            n_excl_pairs, beta, cell_arg, d_excl_pairs, d_q, d_x, d_f, d_pe_ptr, d_vir_ptr, d_cell);
      }
    }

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
    pme_eval_phi_and_efield_at_sites_kernel<<<(n_sites + 127) / 128, 128, 0, stream>>>(
        n_sites, k0, k1, k2, cell, d_site_x, d_phi_grid, d_site_phi, d_site_efield);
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
    const int32_t n_cplx = k0 * k1 * (k2 / 2 + 1);

    cudaMemsetAsync(d_q_grid, 0, n_real * sizeof(double), stream);
    pme_spread_bspline4_kernel<<<(n_qm_sites + 127) / 128, 128, 0, stream>>>(
        n_qm_sites, k0, k1, k2, cell, d_qm_x, d_qm_q, d_q_grid);

    const auto& cufft = load_cufft_api();
    if (cufft.exec_d2z(plan_fwd, d_q_grid, d_q_hat) != CUFFT_SUCCESS) {
      throw std::runtime_error("cufftExecD2Z failed in QM/MM reaction-field PME");
    }

    pme_reciprocal_convolution_kernel<<<(n_cplx + 127) / 128, 128, 0, stream>>>(
        k0, k1, k2, cell, beta, d_bm0, d_bm1, d_bm2, d_q_hat, nullptr, nullptr);

    if (cufft.exec_z2d(plan_inv, d_q_hat, d_phi_grid) != CUFFT_SUCCESS) {
      throw std::runtime_error("cufftExecZ2D failed in QM/MM reaction-field PME");
    }

    pme_gather_forces_bspline4_kernel<<<(nlocal + 127) / 128, 128, 0, stream>>>(
        nlocal, k0, k1, k2, cell, d_mm_x, d_mm_q, d_phi_grid, d_f);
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
