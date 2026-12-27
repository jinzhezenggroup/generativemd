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
  using DestroyFn = cufftResult (*)(cufftHandle);

  void* handle = nullptr;
  Plan3dFn plan3d = nullptr;
  SetStreamFn set_stream = nullptr;
  ExecD2ZFn exec_d2z = nullptr;
  ExecZ2DFn exec_z2d = nullptr;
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

// Spread atomic charges q_i onto 3D real mesh Q(n0, n1, n2) of shape (K0, K1, K2)
// in fractional cell coordinates s = H^{-1} (r - lo).
inline __global__ void pme_spread_bspline4_kernel(
    int32_t nlocal,
    int32_t k0, int32_t k1, int32_t k2,
    GmdBox cell,
    const double* __restrict__ d_x,
    const double* __restrict__ d_q,
    double* __restrict__ d_q_grid) {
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
    double* __restrict__ d_vir6) {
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
    double* __restrict__ d_f) {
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
    double* __restrict__ d_vir6) {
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

  double* d_q_grid = nullptr;
  double* d_phi_grid = nullptr;
  cufftDoubleComplex* d_q_hat = nullptr;
  double* d_bm0 = nullptr;
  double* d_bm1 = nullptr;
  double* d_bm2 = nullptr;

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
            const std::vector<double>& h_q, cudaStream_t stream) {
    double abc[3];
    cell.lattice_lengths(abc);
    init(abc, rcut, ewald_beta, grid_spacing, h_q, stream);
  }

  void init(const double box[3], double rcut, double ewald_beta, double grid_spacing,
            const std::vector<double>& h_q, cudaStream_t stream) {
    destroy();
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
    if (cudaMalloc(&d_q_grid, n_real * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_phi_grid, n_real * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_q_hat, n_cplx * sizeof(cufftDoubleComplex)) != cudaSuccess ||
        cudaMalloc(&d_bm0, k0 * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_bm1, k1 * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&d_bm2, k2 * sizeof(double)) != cudaSuccess) {
      throw std::runtime_error("CUDA allocation failed in GpuPmeState::init");
    }

    auto b0 = compute_bm2(k0), b1 = compute_bm2(k1), b2 = compute_bm2(k2);
    cudaMemcpy(d_bm0, b0.data(), k0 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bm1, b1.data(), k1 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bm2, b2.data(), k2 * sizeof(double), cudaMemcpyHostToDevice);

    const auto& cufft = load_cufft_api();
    if (cufft.plan3d(&plan_fwd, k0, k1, k2, CUFFT_D2Z) != CUFFT_SUCCESS ||
        cufft.plan3d(&plan_inv, k0, k1, k2, CUFFT_Z2D) != CUFFT_SUCCESS) {
      throw std::runtime_error("cufftPlan3d failed in GpuPmeState::init");
    }
    cufft.set_stream(plan_fwd, stream);
    cufft.set_stream(plan_inv, stream);
    plans_ready = true;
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
                       cudaStream_t stream) {
    const size_t n_real = static_cast<size_t>(k0) * k1 * k2;
    const int32_t n_cplx = k0 * k1 * (k2 / 2 + 1);

    cudaMemsetAsync(d_q_grid, 0, n_real * sizeof(double), stream);
    pme_spread_bspline4_kernel<<<(nlocal + 127) / 128, 128, 0, stream>>>(
        nlocal, k0, k1, k2, cell, d_x, d_q, d_q_grid);

    const auto& cufft = load_cufft_api();
    if (cufft.exec_d2z(plan_fwd, d_q_grid, d_q_hat) != CUFFT_SUCCESS) {
      throw std::runtime_error("cufftExecD2Z failed in PME");
    }

    pme_reciprocal_convolution_kernel<<<(n_cplx + 127) / 128, 128, 0, stream>>>(
        k0, k1, k2, cell, beta, d_bm0, d_bm1, d_bm2, d_q_hat, d_pe_ptr, d_vir_ptr);

    if (cufft.exec_z2d(plan_inv, d_q_hat, d_phi_grid) != CUFFT_SUCCESS) {
      throw std::runtime_error("cufftExecZ2D failed in PME");
    }

    pme_gather_forces_bspline4_kernel<<<(nlocal + 127) / 128, 128, 0, stream>>>(
        nlocal, k0, k1, k2, cell, d_x, d_q, d_phi_grid, d_f);

    if (n_excl_pairs > 0 && d_excl_pairs != nullptr) {
      pme_excluded_erf_correction_kernel<<<(n_excl_pairs + 127) / 128, 128, 0, stream>>>(
          n_excl_pairs, beta, cell, d_excl_pairs, d_q, d_x, d_f, d_pe_ptr, d_vir_ptr);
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
  }
};

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_PME_CUH
