// SPDX-License-Identifier: GPL-3.0-or-later
// Pure-CUDA GPU-resident MD, minimization, barostat, and molecular-topology kernels
// for GenerativeMD (zero Kokkos, zero LAMMPS, zero LibTorch, zero Python).
//
// Implements:
//   1. Periodic coordinate wrapping + x_hold snapshot
//   2. Multi-image periodic ghost halo construction (arbitrary box sizes, incl. L < rcut + skin)
//   3. O(N) counting-sort 3D cell list + 1-warp-per-atom coalesced CSR neighbor builder
//   4. Fused ghost coordinate update + force buffer zeroing for ago > 0 steps
//   5. Strict IEEE-754 FP64 Velocity Verlet integration + inline skin displacement detection
//   6. Kinetic energy reduction + Bussi CSVR / Langevin thermostats + C-rescale barostat scaling
//   7. GPU FIRE (Fast Inertial Relaxation Engine) energy minimization kernels
//   8. GPU molecular topology kernels: harmonic bonds, harmonic angles, periodic/improper
//      dihedrals (singularity-free Blondel-Karplus), 1-4 scaled LJ/Coulomb, and excluded-CSR
//      shifted-force LJ 12-6 + Wolf/Fennell DSF electrostatics

#ifndef GENERATIVEMD_GMD_KERNELS_CUH
#define GENERATIVEMD_GMD_KERNELS_CUH

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <generativeqc/c_api/mlip_cuda.h>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "gmd_cell.hpp"

namespace gmd {

// Shared CUDA lifecycle & allocation primitives reused across single-GPU, multi-GPU DD,
// distributed MPI DD, and cluster/water nonbonded workspaces.
inline void check_cuda_call(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
  }
}

template <typename T>
inline void free_dev_ptr(T*& p) {
  if (p) {
    cudaFree(p);
    p = nullptr;
  }
}

template <typename... Ts>
inline void free_dev_all(Ts*&... ps) {
  (free_dev_ptr(ps), ...);
}

template <typename T>
inline void free_host_ptr(T*& p) {
  if (p) {
    cudaFreeHost(p);
    p = nullptr;
  }
}

template <typename... Ts>
inline void free_host_all(Ts*&... ps) {
  (free_host_ptr(ps), ...);
}

template <typename... Ts>
inline void destroy_events_all(Ts&... evs) {
  auto d = [](cudaEvent_t& ev) {
    if (ev) {
      cudaEventDestroy(ev);
      ev = nullptr;
    }
  };
  (d(evs), ...);
}

template <typename... Ts>
inline void destroy_streams_all(Ts&... strms) {
  auto d = [](cudaStream_t& s) {
    if (s) {
      cudaStreamDestroy(s);
      s = nullptr;
    }
  };
  (d(strms), ...);
}

template <typename T>
inline void alloc_dev(T*& p, size_t count, const char* what = "cudaMalloc") {
  check_cuda_call(cudaMalloc(&p, count * sizeof(T)), what);
}

template <typename T>
inline void alloc_host(T*& p, size_t count, const char* what = "cudaHostAlloc") {
  check_cuda_call(cudaHostAlloc(&p, count * sizeof(T), cudaHostAllocDefault), what);
}

template <typename T>
inline void realloc_dev(T*& p, size_t count, const char* what = "cudaMalloc") {
  free_dev_ptr(p);
  if (count > 0) alloc_dev(p, count, what);
}

template <typename T>
inline void upload_dev(T*& p, const T* src, size_t count, const char* what = "upload_dev") {
  alloc_dev(p, count, what);
  if (count > 0) {
    check_cuda_call(cudaMemcpy(p, src, count * sizeof(T), cudaMemcpyHostToDevice), what);
  }
}

// Minimum-image displacement dr = r_b - r_a under general triclinic or orthogonal PBC.
__device__ __forceinline__ void mic_delta(
    double ax, double ay, double az,
    double bx, double by, double bz,
    const GmdBox& cell,
    double& dx, double& dy, double& dz) {
  cell.mic_delta(ax, ay, az, bx, by, bz, dx, dy, dz);
}

// Wrap local (or subset) coordinates into primary fractional cell [0, 1)^3 on periodic axes,
// snapshot x_hold for skin tracking, and assign 1-based local tags d_tag[i] = i + 1.
inline __global__ void wrap_and_hold_kernel(
    int32_t n_items,
    GmdBox cell,
    double* __restrict__ d_x,
    double* __restrict__ d_x_hold,
    int32_t* __restrict__ d_tag,
    const int32_t* __restrict__ d_subset_atoms = nullptr) {
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= n_items) return;
  const int32_t i = (d_subset_atoms != nullptr) ? __ldg(d_subset_atoms + tid) : tid;

  double x = d_x[3 * i + 0];
  double y = d_x[3 * i + 1];
  double z = d_x[3 * i + 2];
  cell.wrap_point(x, y, z);

  d_x[3 * i + 0] = x;
  d_x[3 * i + 1] = y;
  d_x[3 * i + 2] = z;
  d_x_hold[3 * i + 0] = x;
  d_x_hold[3 * i + 1] = y;
  d_x_hold[3 * i + 2] = z;
  d_tag[i] = i + 1;
}

// Accumulate small device vector `dst[k] += scale * src[k]` (used for async ev7 and virial6).
inline __global__ void add_scaled_vec_kernel(
    int32_t begin_k,
    int32_t end_k,
    double scale,
    const double* __restrict__ d_src,
    double* __restrict__ d_dst) {
  const int k = threadIdx.x;
  if (k >= begin_k && k < end_k) {
    d_dst[k] += scale * d_src[k];
  }
}

// Unified 3D indexed gather with optional per-item shift `d_shift3` or constant `(sx, sy, sz)`.
// Replaces subset coord gather, single-node DD pack, and distributed DD pack kernels.
inline __global__ void gather_shifted_vec3_kernel(
    int32_t count,
    const double* __restrict__ d_src,
    const int32_t* __restrict__ d_src_idx,
    const double* __restrict__ d_shift3,
    double sx,
    double sy,
    double sz,
    double* __restrict__ d_out) {
  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= count) return;
  const int32_t i = d_src_idx[k];
  const double ox = d_shift3 ? d_shift3[3 * k + 0] : sx;
  const double oy = d_shift3 ? d_shift3[3 * k + 1] : sy;
  const double oz = d_shift3 ? d_shift3[3 * k + 2] : sz;
  d_out[3 * k + 0] = d_src[3 * i + 0] + ox;
  d_out[3 * k + 1] = d_src[3 * i + 1] + oy;
  d_out[3 * k + 2] = d_src[3 * i + 2] + oz;
}

// Unified 3D indexed scatter-add (`kAtomic=false` for unique subset indices, `kAtomic=true`
// for reverse DD ghost force folding where multiple ghosts share an owning local atom).
template <bool kAtomic>
inline __global__ void scatter_add_vec3_kernel(
    int32_t count,
    double scale,
    const int32_t* __restrict__ d_dst_idx,
    const double* __restrict__ d_in,
    double* __restrict__ d_dst) {
  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= count) return;
  const int32_t i = d_dst_idx[k];
  const double fx = scale * d_in[3 * k + 0];
  const double fy = scale * d_in[3 * k + 1];
  const double fz = scale * d_in[3 * k + 2];
  if constexpr (kAtomic) {
    atomicAdd(d_dst + 3 * i + 0, fx);
    atomicAdd(d_dst + 3 * i + 1, fy);
    atomicAdd(d_dst + 3 * i + 2, fz);
  } else {
    d_dst[3 * i + 0] += fx;
    d_dst[3 * i + 1] += fy;
    d_dst[3 * i + 2] += fz;
  }
}

__device__ __forceinline__ bool image_in_slab(double u, double L, int s, double r_list) {
  if (s == 0) return true;
  if (s > 0) return (u + static_cast<double>(s - 1) * L) < r_list;
  return ((L - u) + static_cast<double>(-s - 1) * L) < r_list;
}

template <bool kFill>
inline __global__ void ghosts_kernel(
    int32_t nlocal,
    GmdBox cell,
    int32_t nix, int32_t niy, int32_t niz,
    double r_list,
    double* __restrict__ d_x,
    int32_t* __restrict__ d_sys_type,
    int32_t* __restrict__ d_tag,
    int32_t* __restrict__ d_ghost_counts_or_off,
    int32_t* __restrict__ d_ghost_owner,
    int4* __restrict__ d_ghost_shift) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;

  const double xi = d_x[3 * i + 0], yi = d_x[3 * i + 1], zi = d_x[3 * i + 2];
  double ux, uy, uz, hx, hy, hz;
  if (!cell.is_triclinic) {
    ux = xi - cell.lo[0]; uy = yi - cell.lo[1]; uz = zi - cell.lo[2];
    hx = cell.lx; hy = cell.ly; hz = cell.lz;
  } else {
    double sxf, syf, szf;
    cell.cart_to_frac(xi - cell.lo[0], yi - cell.lo[1], zi - cell.lo[2], sxf, syf, szf);
    hx = cell.h_perp[0]; hy = cell.h_perp[1]; hz = cell.h_perp[2];
    ux = sxf * hx; uy = syf * hy; uz = szf * hz;
  }
  const double r_pad = r_list + 1e-6;
  const int32_t ti = kFill ? d_sys_type[i] : 0;
  int32_t pos = kFill ? d_ghost_counts_or_off[i] : 0;

  for (int sz = -niz; sz <= niz; ++sz) {
    if (!image_in_slab(uz, hz, sz, r_pad)) continue;
    for (int sy = -niy; sy <= niy; ++sy) {
      if (!image_in_slab(uy, hy, sy, r_pad)) continue;
      for (int sx = -nix; sx <= nix; ++sx) {
        if (sx == 0 && sy == 0 && sz == 0) continue;
        if (!image_in_slab(ux, hx, sx, r_pad)) continue;
        if constexpr (kFill) {
          const int32_t g = nlocal + pos;
          d_ghost_owner[pos] = i;
          d_ghost_shift[pos] = make_int4(sx, sy, sz, 0);
          double shx, shy, shz;
          cell.frac_to_cart(static_cast<double>(sx), static_cast<double>(sy),
                            static_cast<double>(sz), shx, shy, shz);
          d_x[3 * g + 0] = xi + shx;
          d_x[3 * g + 1] = yi + shy;
          d_x[3 * g + 2] = zi + shz;
          d_sys_type[g] = ti;
          d_tag[g] = i + 1;
        }
        ++pos;
      }
    }
  }
  if constexpr (!kFill) d_ghost_counts_or_off[i] = pos;
}

// Map system species indices [0..n_species-1] -> per-model type indices [0..model_n_types-1]
// over all local + ghost atoms [0..nall).
inline __global__ void remap_model_types_kernel(
    int32_t nall,
    const int32_t* __restrict__ d_sys_type,
    const int32_t* __restrict__ d_sys_to_model,
    int32_t* __restrict__ d_model_type) {
  const int32_t a = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (a >= nall) return;
  d_model_type[a] = d_sys_to_model[d_sys_type[a]];
}

inline __global__ void count_cells_kernel(
    int32_t nall,
    double ox, double oy, double oz,
    double inv_hx, double inv_hy, double inv_hz,
    int32_t ncx, int32_t ncy, int32_t ncz,
    const double* __restrict__ d_x,
    int32_t* __restrict__ d_atom_cell,
    int32_t* __restrict__ d_cell_counts) {
  const int32_t a = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (a >= nall) return;

  int32_t cx = static_cast<int32_t>(floor((d_x[3 * a + 0] - ox) * inv_hx));
  int32_t cy = static_cast<int32_t>(floor((d_x[3 * a + 1] - oy) * inv_hy));
  int32_t cz = static_cast<int32_t>(floor((d_x[3 * a + 2] - oz) * inv_hz));
  cx = max(0, min(ncx - 1, cx));
  cy = max(0, min(ncy - 1, cy));
  cz = max(0, min(ncz - 1, cz));
  const int32_t cid = (cz * ncy + cy) * ncx + cx;
  d_atom_cell[a] = cid;
  atomicAdd(d_cell_counts + cid, 1);
}

// Scatter items [0..n_items) into 3D cell buckets: packs FP32 (x,y,z,a) into `d_cell_x4`
// when non-null (atom CSR cell list), or writes raw item indices into `d_cell_items` (clusters).
inline __global__ void scatter_cells_kernel(
    int32_t n_items,
    const double* __restrict__ d_x,
    const int32_t* __restrict__ d_item_cell,
    int32_t* __restrict__ d_cell_write,
    float4* __restrict__ d_cell_x4,
    int32_t* __restrict__ d_cell_items = nullptr) {
  const int32_t a = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (a >= n_items) return;

  const int32_t cid = d_item_cell[a];
  const int32_t pos = atomicAdd(d_cell_write + cid, 1);
  if (d_cell_x4 != nullptr) {
    d_cell_x4[pos] = make_float4(
        static_cast<float>(d_x[3 * a + 0]),
        static_cast<float>(d_x[3 * a + 1]),
        static_cast<float>(d_x[3 * a + 2]),
        __int_as_float(a));
  } else {
    d_cell_items[pos] = a;
  }
}

template <int kWarpsPerBlk, bool kFill>
inline __global__ void __launch_bounds__(kWarpsPerBlk * 32) nlist_warp_kernel(
    int32_t nlocal,
    int32_t ncx, int32_t ncy, int32_t ncz,
    float r_list_sq_f,
    const double* __restrict__ d_x,
    const int32_t* __restrict__ d_atom_cell,
    const int32_t* __restrict__ d_cell_start,
    const float4* __restrict__ d_cell_x4,
    int32_t* __restrict__ d_counts_or_row_ptr,
    int32_t* __restrict__ d_col_idx) {
  const int lane = threadIdx.x & 31;
  const int warp_in_blk = (kWarpsPerBlk == 1) ? 0 : (threadIdx.x >> 5);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * kWarpsPerBlk + warp_in_blk;
  if (i >= nlocal) return;

  const float xi = static_cast<float>(d_x[3 * i + 0]);
  const float yi = static_cast<float>(d_x[3 * i + 1]);
  const float zi = static_cast<float>(d_x[3 * i + 2]);
  const int32_t cid = d_atom_cell[i];
  const int32_t cx0 = cid % ncx, tmp = cid / ncx, cy0 = tmp % ncy, cz0 = tmp / ncy;
  const int32_t xlo = max(0, cx0 - 1), xhi = min(ncx - 1, cx0 + 1);
  const int32_t ylo = max(0, cy0 - 1), yhi = min(ncy - 1, cy0 + 1);
  const int32_t zlo = max(0, cz0 - 1), zhi = min(ncz - 1, cz0 + 1);

  int32_t acc = kFill ? d_counts_or_row_ptr[i] : 0;
  const uint32_t lane_mask_lt = (1u << lane) - 1u;

  for (int32_t cz = zlo; cz <= zhi; ++cz) {
    for (int32_t cy = ylo; cy <= yhi; ++cy) {
      const int32_t base = (cz * ncy + cy) * ncx;
      const int32_t beg = d_cell_start[base + xlo];
      const int32_t end = d_cell_start[base + xhi + 1];
      for (int32_t k0 = beg; k0 < end; k0 += 32) {
        const int32_t k = k0 + lane;
        int32_t j = -1;
        bool hit = false;
        if (k < end) {
          const float4 p = __ldg(d_cell_x4 + k);
          j = __float_as_int(p.w);
          const float dx = p.x - xi, dy = p.y - yi, dz = p.z - zi;
          hit = (j != i && fmaf(dx, dx, fmaf(dy, dy, dz * dz)) < r_list_sq_f);
        }
        if constexpr (kFill) {
          const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
          if (hit) d_col_idx[acc + __popc(mask & lane_mask_lt)] = j;
          acc += __popc(mask);
        } else {
          if (hit) ++acc;
        }
      }
    }
  }
  if constexpr (!kFill) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0) d_counts_or_row_ptr[i] = acc;
  }
}

// Core per-atom MD integrators, thermostats, barostat affine scaling, and
// kinetic energy/tensor reductions (plus fused multi-stage variants) are
// generated at build time from TensorIR specs in
// python/generativemd/_codegen/integrator_specs.py into ${CMAKE_BINARY_DIR}/generated/gmd_fused_loops.cuh.

// Unified Split-Horizon skin rebuild check:
//   kSubset=false: checks `[0..n)` with optional `d_skin_role` (0=skip, 1=water O, 2=solute).
//   kSubset=true:  checks only `d_subset_atoms[0..n)` and sets solute rebuild bit (2).
template <bool kSubset = false>
inline __global__ void check_skin_rebuild_kernel(
    int32_t n,
    double half_skin_sq,
    const double* __restrict__ d_inv_mass,
    const double* __restrict__ d_x_hold,
    const double* __restrict__ d_x,
    int32_t* __restrict__ d_need_rebuild,
    const uint8_t* __restrict__ d_skin_role = nullptr,
    const double* __restrict__ d_half_skin_sq = nullptr,
    const int32_t* __restrict__ d_subset_atoms = nullptr) {
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  const int32_t i = kSubset ? __ldg(d_subset_atoms + tid) : tid;
  if (__ldg(d_inv_mass + i) <= 0.0) return;
  if (d_half_skin_sq != nullptr) half_skin_sq = *d_half_skin_sq;
  uint8_t role = kSubset ? 2u : 3u;
  if constexpr (!kSubset) {
    if (d_skin_role != nullptr) {
      role = __ldg(d_skin_role + i);
      if (role == 0u) return;
    }
  }
  const double dx = d_x[3 * i + 0] - __ldg(d_x_hold + 3 * i + 0);
  const double dy = d_x[3 * i + 1] - __ldg(d_x_hold + 3 * i + 1);
  const double dz = d_x[3 * i + 2] - __ldg(d_x_hold + 3 * i + 2);
  if (dx * dx + dy * dy + dz * dz > half_skin_sq) {
    if (kSubset || d_skin_role != nullptr) {
      atomicOr(d_need_rebuild, static_cast<int32_t>(role));
    } else {
      *d_need_rebuild = 1;
    }
  }
}

inline __global__ void update_ghosts_and_zero_f_kernel(
    int32_t nlocal,
    int32_t nall,
    GmdBox cell,
    const int32_t* __restrict__ d_ghost_owner,
    const int4* __restrict__ d_ghost_shift,
    double* __restrict__ d_x,
    double* __restrict__ d_f,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t a = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (a >= nall) return;

  d_f[3 * a + 0] = 0.0;
  d_f[3 * a + 1] = 0.0;
  d_f[3 * a + 2] = 0.0;

  if (a >= nlocal) {
    const int32_t g_idx = a - nlocal;
    const int32_t owner = d_ghost_owner[g_idx];
    const int4 s = d_ghost_shift[g_idx];
    double shx, shy, shz;
    cell.frac_to_cart(static_cast<double>(s.x), static_cast<double>(s.y),
                      static_cast<double>(s.z), shx, shy, shz);
    d_x[3 * a + 0] = d_x[3 * owner + 0] + shx;
    d_x[3 * a + 1] = d_x[3 * owner + 1] + shy;
    d_x[3 * a + 2] = d_x[3 * owner + 2] + shz;
  }
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ double u01(uint64_t h) {
  return (static_cast<double>(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

inline __global__ void bump_u64_kernel(uint64_t* __restrict__ d_counter) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    (*d_counter) += 1ULL;
  }
}

// Single-thread GPU Bussi-Donadio-Parrinello (2007) CSVR canonical scaling factor
// via exact Marsaglia-Tsang Gamma(0.5*(ndof-1), 2) sampling (zero host sync,
// 100% CUDA Graph capturable).
inline __global__ void compute_csvr_alpha_kernel(
    const double* __restrict__ d_ke,
    double ke_target,
    int64_t ndof,
    double dt_over_tau,
    uint64_t seed,
    uint64_t* __restrict__ d_rng_step,
    double* __restrict__ d_alpha_out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const uint64_t st = *d_rng_step;
  *d_rng_step = st + 1ULL;
  const double ke = *d_ke;
  if (ke <= 0.0 || dt_over_tau <= 0.0) {
    *d_alpha_out = 1.0;
    return;
  }
  uint64_t state = seed ^ (st * 0x517cc1b727220a95ULL) ^ 0x9e3779b97f4a7c15ULL;
  auto next_u01 = [&]() -> double {
    state += 0x9e3779b97f4a7c15ULL;
    return u01(splitmix64(state));
  };
  auto next_norm = [&]() -> double {
    // Fast FP32 Box-Muller avoids 1:64 FP64 transcendental stalls on single-thread CSVR kernel
    // while keeping exact canonical Gamma/alpha scaling arithmetic in FP64 below.
    const float a = fmaxf(static_cast<float>(next_u01()), 1e-30f);
    const float b = static_cast<float>(next_u01());
    return static_cast<double>(sqrtf(-2.0f * logf(a)) * cosf(6.28318530717958647692f * b));
  };

  const double c = static_cast<double>(expf(static_cast<float>(-dt_over_tau)));
  const double r1 = next_norm();
  double r_sum_sq = 0.0;
  if (ndof == 2) {
    const double z = next_norm();
    r_sum_sq = z * z;
  } else if (ndof > 2) {
    // Marsaglia-Tsang (2000) Gamma(shape, 1) * 2.0 in fast FP32 (avoids 1:64 FP64 rsqrt/log
    // stalls on single-thread CSVR kernel while keeping exact canonical distribution).
    const float shape = 0.5f * static_cast<float>(ndof - 1);
    const float d = shape - (1.0f / 3.0f);
    const float c_mt = rsqrtf(9.0f * d);
    float g_sample = shape;
    for (int iter = 0; iter < 64; ++iter) {
      const float x = static_cast<float>(next_norm());
      const float v_base = fmaf(c_mt, x, 1.0f);
      if (v_base <= 0.0f) continue;
      const float v = v_base * v_base * v_base;
      const float u = static_cast<float>(next_u01());
      const float x2 = x * x;
      if (u < 1.0f - 0.0331f * x2 * x2 || logf(fmaxf(u, 1e-30f)) < 0.5f * x2 + d * (1.0f - v + logf(v))) {
        g_sample = d * v;
        break;
      }
    }
    r_sum_sq = 2.0 * static_cast<double>(g_sample);
  }
  const double factor = (1.0 - c) * ke_target / (static_cast<double>(ndof) * ke);
  const double ke_new_ratio =
      c + factor * (r1 * r1 + r_sum_sq) + 2.0 * r1 * static_cast<double>(sqrtf(static_cast<float>(c * factor)));
  *d_alpha_out = sqrt(fmax(ke_new_ratio, 1e-12));
}

// ============================================================================
// GPU FIRE (Fast Inertial Relaxation Engine) Energy Minimization Kernels
// ============================================================================

// FIRE mix+kick+clamped-step kernel is compiled from TensorIR into gmd_fused_loops.cuh.

// ============================================================================
// GPU Molecular Topology & Classical Force-Field Kernels
// ============================================================================

// Classical bonded force-field kernels (harmonic_bond, harmonic_angle,
// periodic_dihedral, harmonic_improper, quartic_bond, bond_angle_cross — both
// FP64 and SPFP) are generated at build time from TensorIR + AD specs in
// python/generativemd/_codegen/topology_specs.py into ${CMAKE_BINARY_DIR}/generated/gmd_indexed_kernels.cuh.

// Shared singularity-free Blondel-Karplus dihedral angle phi in [-pi, pi] and exact +grad(phi).
// CMAP 2D bicubic splines, virtual-site placement/pullback, and halo force merges
// are compiled from TensorIR into gmd_periodic_spline2d.cuh, gmd_frame_pullback.cuh, and gmd_fused_loops.cuh.

// Shared O(N) GPU 3D cell-list + warp-per-atom CSR neighbor list builder reused across
// single-GPU, multi-GPU DD, and distributed MPI DD engines.
template <typename EnsureEdgeCapFn>
inline int32_t build_gpu_csr_nlist(
    int32_t nlocal, int32_t nall,
    const double cell_origin[3], const double inv_cell_h[3], const int32_t nc[3],
    double r_list,
    const double* d_x,
    int32_t* d_atom_cell, int32_t* d_cell_counts, int32_t* d_cell_start,
    int32_t* d_cell_write, float4* d_cell_x4,
    int32_t* d_nlist_cnt, int32_t* d_row_ptr, int32_t*& d_col_idx,
    void* d_cub_tmp, size_t cub_tmp_bytes,
    int32_t* h_scalar_i32,
    EnsureEdgeCapFn&& ensure_edge_cap,
    cudaStream_t stream) {
  const int32_t ncells = nc[0] * nc[1] * nc[2];
  const int blk_all = (nall + 255) / 256;
  check_cuda_call(cudaMemsetAsync(d_cell_counts, 0,
                                  static_cast<size_t>(ncells + 1) * sizeof(int32_t), stream),
                  "nlist memset cell_counts");
  count_cells_kernel<<<blk_all, 256, 0, stream>>>(
      nall, cell_origin[0], cell_origin[1], cell_origin[2],
      inv_cell_h[0], inv_cell_h[1], inv_cell_h[2],
      nc[0], nc[1], nc[2], d_x, d_atom_cell, d_cell_counts);

  size_t tmp_bytes = cub_tmp_bytes;
  check_cuda_call(cub::DeviceScan::ExclusiveSum(
                      d_cub_tmp, tmp_bytes, d_cell_counts, d_cell_start, ncells + 1, stream),
                  "nlist ExclusiveSum cells");
  check_cuda_call(cudaMemcpyAsync(d_cell_write, d_cell_start,
                                  static_cast<size_t>(ncells) * sizeof(int32_t),
                                  cudaMemcpyDeviceToDevice, stream),
                  "nlist copy cell_write");
  scatter_cells_kernel<<<blk_all, 256, 0, stream>>>(
      nall, d_x, d_atom_cell, d_cell_write, d_cell_x4);

  const float r_csr_f = static_cast<float>(r_list) + 1e-3f;
  const float r_csr_sq_f = r_csr_f * r_csr_f;
  check_cuda_call(cudaMemsetAsync(d_nlist_cnt + nlocal, 0, sizeof(int32_t), stream),
                  "nlist memset sentinel");
  auto launch_nlist = [&](auto fill_tag, int32_t* row_arg, int32_t* col_arg) {
    constexpr bool kFill = decltype(fill_tag)::value;
    if (nlocal <= 512) {
      nlist_warp_kernel<1, kFill><<<nlocal, 32, 0, stream>>>(
          nlocal, nc[0], nc[1], nc[2], r_csr_sq_f,
          d_x, d_atom_cell, d_cell_start, d_cell_x4, row_arg, col_arg);
    } else {
      nlist_warp_kernel<4, kFill><<<(nlocal + 3) / 4, 128, 0, stream>>>(
          nlocal, nc[0], nc[1], nc[2], r_csr_sq_f,
          d_x, d_atom_cell, d_cell_start, d_cell_x4, row_arg, col_arg);
    }
  };
  launch_nlist(std::false_type{}, d_nlist_cnt, nullptr);

  tmp_bytes = cub_tmp_bytes;
  check_cuda_call(cub::DeviceScan::ExclusiveSum(
                      d_cub_tmp, tmp_bytes, d_nlist_cnt, d_row_ptr, nlocal + 1, stream),
                  "nlist ExclusiveSum edges");
  check_cuda_call(cudaMemcpyAsync(h_scalar_i32, d_row_ptr + nlocal, sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, stream),
                  "nlist D2H total_edges");
  check_cuda_call(cudaStreamSynchronize(stream), "nlist sync");
  const int32_t total_edges = *h_scalar_i32;

  ensure_edge_cap(total_edges);
  if (total_edges > 0) {
    launch_nlist(std::true_type{}, d_row_ptr, d_col_idx);
  }
  return total_edges;
}

// Construct a populated `gqc_mlip_cuda_nlist_view_t` for CSR or CELL_AUTO evaluation.
inline gqc_mlip_cuda_nlist_view_t make_csr_nlist_view(
    int32_t nlocal, int32_t nall,
    const int32_t* d_row_ptr, const int32_t* d_col_idx, int32_t total_edges,
    const double* d_x, const int32_t* d_type,
    const int32_t* d_tag, const int32_t* d_map_array, int32_t map_tag_max,
    int32_t ago, bool compute_e, bool compute_v,
    bool use_cell_auto = false, double skin_ang = 0.0) {
  gqc_mlip_cuda_nlist_view_t nv{};
  nv.nlocal = nlocal;
  nv.nall = nall;
  nv.inum = nlocal;
  if (use_cell_auto) {
    nv.neigh_stride = static_cast<int32_t>(std::llround(std::max(0.0, skin_ang) * 1000.0));
    nv.neigh_layout = GQC_MLIP_NLIST_LAYOUT_CELL_AUTO;
  } else {
    nv.d_neighbors = d_col_idx;
    nv.d_row_ptr = d_row_ptr;
    nv.neigh_stride = total_edges;
    nv.neigh_layout = GQC_MLIP_NLIST_LAYOUT_CSR;
  }
  nv.d_x = d_x;
  nv.d_type = d_type;
  nv.d_tag = d_tag;
  nv.d_map_array = d_map_array;
  nv.tag_size = static_cast<int32_t>(sizeof(int32_t));
  nv.map_tag_max = map_tag_max;
  nv.coord_to_angstrom = 1.0;
  nv.energy_from_ev = 1.0;
  nv.force_from_ev_ang = 1.0;
  nv.virial_from_ev = 1.0;
  nv.ago = ago;
  nv.compute_energy = compute_e ? 1 : 0;
  nv.compute_virial = compute_v ? 1 : 0;
  nv.newton_pair = 0;
  return nv;
}

// Shared GQC MLIP CUDA `.so` loader (dlopen + dlsym + ABI verification + create).
// Cleans up `dl` and resets outputs before throwing on any failure.
inline void open_mlip_cuda_so(const char* so_path,
                              const char* weights_path,
                              void*& dl,
                              gqc_mlip_cuda_handle_t& handle,
                              const gqc_mlip_cuda_info_t*& info,
                              gqc_mlip_cuda_destroy_fn& destroy_fn,
                              gqc_mlip_cuda_eval_device_fn& eval_dev,
                              gqc_mlip_cuda_last_error_fn& last_err,
                              gqc_mlip_cuda_eval_device_async_fn* eval_dev_async = nullptr,
                              bool auto_weights_bin = false) {
  auto cleanup = [&]() {
    if (handle && destroy_fn) destroy_fn(handle);
    handle = nullptr;
    if (dl) dlclose(dl);
    dl = nullptr;
    info = nullptr;
    destroy_fn = nullptr;
    eval_dev = nullptr;
    last_err = nullptr;
    if (eval_dev_async) *eval_dev_async = nullptr;
  };
  dl = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!dl) {
    throw std::runtime_error(std::string("Failed to dlopen ") + so_path + ": " +
                             (dlerror() ? dlerror() : "unknown"));
  }
  auto get_info = reinterpret_cast<gqc_mlip_cuda_get_info_fn>(dlsym(dl, "gqc_mlip_cuda_get_info"));
  auto create_fn = reinterpret_cast<gqc_mlip_cuda_create_fn>(dlsym(dl, "gqc_mlip_cuda_create"));
  destroy_fn = reinterpret_cast<gqc_mlip_cuda_destroy_fn>(dlsym(dl, "gqc_mlip_cuda_destroy"));
  eval_dev = reinterpret_cast<gqc_mlip_cuda_eval_device_fn>(dlsym(dl, "gqc_mlip_cuda_eval_device"));
  if (eval_dev_async) {
    *eval_dev_async = reinterpret_cast<gqc_mlip_cuda_eval_device_async_fn>(
        dlsym(dl, "gqc_mlip_cuda_eval_device_async"));
  }
  last_err = reinterpret_cast<gqc_mlip_cuda_last_error_fn>(dlsym(dl, "gqc_mlip_cuda_last_error"));
  if (!get_info || !create_fn || !destroy_fn || !eval_dev) {
    cleanup();
    throw std::runtime_error(std::string("Shared library ") + so_path +
                             " is missing gqc_mlip_cuda_* ABI symbols");
  }
  info = get_info();
  if (!info || info->abi_version != GQC_MLIP_CUDA_ABI_VERSION) {
    cleanup();
    throw std::runtime_error(std::string("Incompatible GQC MLIP CUDA ABI in ") + so_path);
  }
  std::string wpath = (weights_path && weights_path[0]) ? std::string(weights_path) : std::string();
  if (wpath.empty() && auto_weights_bin) {
    std::string sp(so_path);
    if (sp.size() > 3 && sp.substr(sp.size() - 3) == ".so") {
      std::string cand = sp.substr(0, sp.size() - 3) + ".weights.bin";
      std::ifstream ifs(cand, std::ios::binary);
      if (ifs.good()) wpath = cand;
    }
  }
  if (create_fn(wpath.empty() ? nullptr : wpath.c_str(), &handle) != 0 || !handle) {
    std::string diag = last_err ? last_err(nullptr) : "unknown";
    cleanup();
    throw std::runtime_error(std::string("gqc_mlip_cuda_create failed for ") + so_path + ": " +
                             diag);
  }
}

// Map system species names to compiled model type indices.
inline std::vector<int32_t> map_species_to_model_types(
    const std::vector<std::string>& species_names,
    const gqc_mlip_cuda_info_t* info,
    const char* so_path,
    bool strict_t_ordinal) {
  const int32_t n_species = static_cast<int32_t>(species_names.size());
  std::vector<int32_t> mapping(n_species, 0);
  for (int32_t s = 0; s < n_species; ++s) {
    const std::string& sym = species_names[s];
    int found = -1;
    for (int32_t a = 0; a < info->n_types; ++a) {
      if (sym == info->type_names[a]) {
        found = a;
        break;
      }
    }
    if (found < 0 && s < info->n_types) {
      const bool allow_ordinal =
          !strict_t_ordinal ||
          (sym.size() >= 2 && sym[0] == 'T' && std::isdigit(static_cast<unsigned char>(sym[1])));
      if (allow_ordinal) found = s;
    }
    if (found < 0) {
      throw std::runtime_error("Element '" + sym + "' not found in model " +
                               (info->model_id ? info->model_id : so_path));
    }
    mapping[s] = found;
  }
  return mapping;
}

// Bulk CSR nonbonded FP64/SPFP kernels are compiled from TensorIR into gmd_spatial_pairs.cuh.

// ============================================================================
// GPU-Native Dual-Bath Thermal Transport (NEMD) Kernels
// ============================================================================
// Slab roles: 0 = NVE interior, 1 = Hot Langevin bath, 2 = Cold Langevin bath, 3 = Fixed wall.
__device__ __forceinline__ int32_t classify_nemd_slab(
    double u, int32_t geometry, double bath_w, double fix_w) {
  u -= floor(u);
  if (u >= 1.0) u -= 1.0;
  if (geometry == 1) {
    // Fixed ends: [0, fix_w) and [1 - fix_w, 1) are fixed walls (role 3);
    // [fix_w, fix_w + bath_w) is hot (role 1); [1 - fix_w - bath_w, 1 - fix_w) is cold (role 2).
    if (u < fix_w || u >= 1.0 - fix_w) return 3;
    if (u < fix_w + bath_w) return 1;
    if (u >= 1.0 - fix_w - bath_w) return 2;
    return 0;
  }
  // Symmetric periodic: hot centered at 0.25, cold centered at 0.75.
  if (fabs(u - 0.25) < 0.5 * bath_w) return 1;
  if (fabs(u - 0.75) < 0.5 * bath_w) return 2;
  return 0;
}

// Regional Langevin hot/cold thermostat with exact per-step kinetic energy accounting:
//   d_work2[0] += sum_{i in hot}  (KE_after - KE_before) [eV injected into hot slab]
//   d_work2[1] += sum_{i in cold} (KE_after - KE_before) [eV injected into cold slab, < 0]
inline __global__ void nemd_langevin_bath_kernel(
    int32_t nlocal,
    int32_t axis,
    int32_t dynamic_slabs,
    int32_t geometry,
    double lo_ax,
    double box_ax,
    double bath_w,
    double fix_w,
    uint64_t step_seed,
    double c1,
    double c2_hot,
    double c2_cold,
    const int32_t* __restrict__ d_static_role,
    const double* __restrict__ d_x,
    const double* __restrict__ d_mass,
    const double* __restrict__ d_inv_mass,
    double* __restrict__ d_v,
    double* __restrict__ d_work2) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double de_hot = 0.0;
  double de_cold = 0.0;

  if (i < nlocal) {
    int32_t role = 0;
    if (dynamic_slabs) {
      const double u = (d_x[3 * i + axis] - lo_ax) / box_ax;
      role = classify_nemd_slab(u, geometry, bath_w, fix_w);
    } else {
      role = d_static_role[i];
    }

    if (role == 3) {
      d_v[3 * i + 0] = 0.0;
      d_v[3 * i + 1] = 0.0;
      d_v[3 * i + 2] = 0.0;
    } else if (role == 1 || role == 2) {
      const double vx0 = d_v[3 * i + 0];
      const double vy0 = d_v[3 * i + 1];
      const double vz0 = d_v[3 * i + 2];
      const double m = d_mass[i];
      const double ke0 = 0.5 * kMvv2e * m * (vx0 * vx0 + vy0 * vy0 + vz0 * vz0);

      const uint64_t base = step_seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL);
      const double u1 = u01(splitmix64(base + 1));
      const double u2 = u01(splitmix64(base + 2));
      const double u3 = u01(splitmix64(base + 3));
      const double u4 = u01(splitmix64(base + 4));
      const double r1 = sqrt(-2.0 * log(u1));
      const double r2 = sqrt(-2.0 * log(u3));
      const double g0 = r1 * cos(6.28318530717958647692 * u2);
      const double g1 = r1 * sin(6.28318530717958647692 * u2);
      const double g2 = r2 * cos(6.28318530717958647692 * u4);

      const double sigma = ((role == 1) ? c2_hot : c2_cold) * sqrt(d_inv_mass[i]);
      const double vx1 = c1 * vx0 + sigma * g0;
      const double vy1 = c1 * vy0 + sigma * g1;
      const double vz1 = c1 * vz0 + sigma * g2;

      d_v[3 * i + 0] = vx1;
      d_v[3 * i + 1] = vy1;
      d_v[3 * i + 2] = vz1;

      const double ke1 = 0.5 * kMvv2e * m * (vx1 * vx1 + vy1 * vy1 + vz1 * vz1);
      if (role == 1) de_hot = ke1 - ke0;
      else de_cold = ke1 - ke0;
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    de_hot += __shfl_down_sync(0xFFFFFFFFu, de_hot, off);
    de_cold += __shfl_down_sync(0xFFFFFFFFu, de_cold, off);
  }
  if ((threadIdx.x & 31) == 0) {
    if (de_hot != 0.0) atomicAdd(d_work2 + 0, de_hot);
    if (de_cold != 0.0) atomicAdd(d_work2 + 1, de_cold);
  }
}

// Accumulate spatial slab kinetic energy and active atom counts along `axis`.
inline __global__ void nemd_bin_profile_kernel(
    int32_t nlocal,
    int32_t axis,
    int32_t n_bins,
    int32_t use_ref_pos,
    double lo_ax,
    double box_ax,
    const int32_t* __restrict__ d_static_role,
    const double* __restrict__ d_pos_for_bin,
    const double* __restrict__ d_mass,
    const double* __restrict__ d_v,
    double* __restrict__ d_bin_ke_sum,
    double* __restrict__ d_bin_atom_sum) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  if (d_static_role && d_static_role[i] == 3) return;  // Exclude frozen wall atoms from T(z)

  double u = (d_pos_for_bin[3 * i + axis] - lo_ax) / box_ax;
  if (!use_ref_pos) {
    u -= floor(u);
    if (u >= 1.0) u -= 1.0;
  }
  int32_t b = static_cast<int32_t>(floor(u * static_cast<double>(n_bins)));
  b = max(0, min(n_bins - 1, b));

  const double vx = d_v[3 * i + 0];
  const double vy = d_v[3 * i + 1];
  const double vz = d_v[3 * i + 2];
  const double ke = 0.5 * kMvv2e * d_mass[i] * (vx * vx + vy * vy + vz * vz);
  atomicAdd(d_bin_ke_sum + b, ke);
  atomicAdd(d_bin_atom_sum + b, 1.0);
}

// ============================================================================
// GPU Collective-Variable Harmonic Restraint / Umbrella / Steered-MD Kernel
// ============================================================================
inline __global__ void cv_harmonic_bias_kernel(
    int32_t cv_kind,
    int32_t a0, int32_t a1, int32_t a2, int32_t a3,
    GmdBox cell,
    double k_spring,
    double target_now,
    double d_target_step,
    int32_t record_idx,  // >= 0 writes (xi, target_now, cumulative_work) to d_trace
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_cum_work,
    double* __restrict__ d_cv_out,
    double* __restrict__ d_target_out,
    double* __restrict__ d_work_out) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;

  double xi = 0.0;
  double dxi = 0.0;

  if (cv_kind == 0) {
    // Minimum-image pair distance r_01
    double dx, dy, dz;
    mic_delta(d_x[3 * a0 + 0], d_x[3 * a0 + 1], d_x[3 * a0 + 2],
              d_x[3 * a1 + 0], d_x[3 * a1 + 1], d_x[3 * a1 + 2],
              cell, dx, dy, dz);
    xi = sqrt(fmax(dx * dx + dy * dy + dz * dz, 1e-30));
    dxi = xi - target_now;
    const double f_over_r = -k_spring * dxi / xi;
    const double fjx = f_over_r * dx, fjy = f_over_r * dy, fjz = f_over_r * dz;
    d_f[3 * a0 + 0] -= fjx;
    d_f[3 * a0 + 1] -= fjy;
    d_f[3 * a0 + 2] -= fjz;
    d_f[3 * a1 + 0] += fjx;
    d_f[3 * a1 + 1] += fjy;
    d_f[3 * a1 + 2] += fjz;
  } else if (cv_kind == 1) {
    // Bond angle theta_012 around vertex a1
    double ux, uy, uz, wx, wy, wz;
    mic_delta(d_x[3 * a1 + 0], d_x[3 * a1 + 1], d_x[3 * a1 + 2],
              d_x[3 * a0 + 0], d_x[3 * a0 + 1], d_x[3 * a0 + 2],
              cell, ux, uy, uz);
    mic_delta(d_x[3 * a1 + 0], d_x[3 * a1 + 1], d_x[3 * a1 + 2],
              d_x[3 * a2 + 0], d_x[3 * a2 + 1], d_x[3 * a2 + 2],
              cell, wx, wy, wz);
    const double ru = sqrt(fmax(ux * ux + uy * uy + uz * uz, 1e-30));
    const double rw = sqrt(fmax(wx * wx + wy * wy + wz * wz, 1e-30));
    const double inv_ru = 1.0 / ru, inv_rw = 1.0 / rw;
    const double c = fmin(1.0, fmax(-1.0, (ux * wx + uy * wy + uz * wz) * inv_ru * inv_rw));
    xi = acos(c);
    dxi = xi - target_now;
    const double sin_t = fmax(sqrt(fmax(0.0, 1.0 - c * c)), 1e-12);
    const double pre = k_spring * dxi / sin_t;
    const double fix = pre * inv_ru * (wx * inv_rw - c * ux * inv_ru);
    const double fiy = pre * inv_ru * (wy * inv_rw - c * uy * inv_ru);
    const double fiz = pre * inv_ru * (wz * inv_rw - c * uz * inv_ru);
    const double fkx = pre * inv_rw * (ux * inv_ru - c * wx * inv_rw);
    const double fky = pre * inv_rw * (uy * inv_ru - c * wy * inv_rw);
    const double fkz = pre * inv_rw * (uz * inv_ru - c * wz * inv_rw);
    d_f[3 * a0 + 0] += fix;
    d_f[3 * a0 + 1] += fiy;
    d_f[3 * a0 + 2] += fiz;
    d_f[3 * a2 + 0] += fkx;
    d_f[3 * a2 + 1] += fky;
    d_f[3 * a2 + 2] += fkz;
    d_f[3 * a1 + 0] -= (fix + fkx);
    d_f[3 * a1 + 1] -= (fiy + fky);
    d_f[3 * a1 + 2] -= (fiz + fkz);
  } else {
    // Periodic torsion angle phi_0123 with branch-cut-free wrapped difference atan2(sin, cos)
    double b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
    mic_delta(d_x[3 * a0 + 0], d_x[3 * a0 + 1], d_x[3 * a0 + 2],
              d_x[3 * a1 + 0], d_x[3 * a1 + 1], d_x[3 * a1 + 2],
              cell, b1x, b1y, b1z);
    mic_delta(d_x[3 * a1 + 0], d_x[3 * a1 + 1], d_x[3 * a1 + 2],
              d_x[3 * a2 + 0], d_x[3 * a2 + 1], d_x[3 * a2 + 2],
              cell, b2x, b2y, b2z);
    mic_delta(d_x[3 * a2 + 0], d_x[3 * a2 + 1], d_x[3 * a2 + 2],
              d_x[3 * a3 + 0], d_x[3 * a3 + 1], d_x[3 * a3 + 2],
              cell, b3x, b3y, b3z);
    const double mx = b1y * b2z - b1z * b2y;
    const double my = b1z * b2x - b1x * b2z;
    const double mz = b1x * b2y - b1y * b2x;
    const double nx = b2y * b3z - b2z * b3y;
    const double ny = b2z * b3x - b2x * b3z;
    const double nz = b2x * b3y - b2y * b3x;
    const double b2_sq = fmax(b2x * b2x + b2y * b2y + b2z * b2z, 1e-30);
    const double b2_norm = sqrt(b2_sq);
    const double inv_b2_sq = 1.0 / b2_sq;
    const double m_sq = fmax(mx * mx + my * my + mz * mz, 1e-30);
    const double n_sq = fmax(nx * nx + ny * ny + nz * nz, 1e-30);
    xi = atan2(b2_norm * (b1x * nx + b1y * ny + b1z * nz), mx * nx + my * ny + mz * nz);
    const double raw_d = xi - target_now;
    dxi = atan2(sin(raw_d), cos(raw_d));
    const double neg_dedphi = -k_spring * dxi;
    const double sm = -b2_norm / m_sq, sn = b2_norm / n_sq;
    const double gix = sm * mx, giy = sm * my, giz = sm * mz;
    const double glx = sn * nx, gly = sn * ny, glz = sn * nz;
    const double c12 = (b1x * b2x + b1y * b2y + b1z * b2z) * inv_b2_sq;
    const double c32 = (b3x * b2x + b3y * b2y + b3z * b2z) * inv_b2_sq;
    const double gjx = -(1.0 + c12) * gix + c32 * glx;
    const double gjy = -(1.0 + c12) * giy + c32 * gly;
    const double gjz = -(1.0 + c12) * giz + c32 * glz;
    const double gkx = -(gix + gjx + glx);
    const double gky = -(giy + gjy + gly);
    const double gkz = -(giz + gjz + glz);
    d_f[3 * a0 + 0] += neg_dedphi * gix;
    d_f[3 * a0 + 1] += neg_dedphi * giy;
    d_f[3 * a0 + 2] += neg_dedphi * giz;
    d_f[3 * a1 + 0] += neg_dedphi * gjx;
    d_f[3 * a1 + 1] += neg_dedphi * gjy;
    d_f[3 * a1 + 2] += neg_dedphi * gjz;
    d_f[3 * a2 + 0] += neg_dedphi * gkx;
    d_f[3 * a2 + 1] += neg_dedphi * gky;
    d_f[3 * a2 + 2] += neg_dedphi * gkz;
    d_f[3 * a3 + 0] += neg_dedphi * glx;
    d_f[3 * a3 + 1] += neg_dedphi * gly;
    d_f[3 * a3 + 2] += neg_dedphi * glz;
  }

  // Jarzynski work increment dW = (dU_bias / d_target) * d_target = -k * (xi - target) * d_target
  const double w_now = *d_cum_work - k_spring * dxi * d_target_step;
  *d_cum_work = w_now;

  if (record_idx >= 0) {
    if (d_cv_out) d_cv_out[record_idx] = xi;
    if (d_target_out) d_target_out[record_idx] = target_now;
    if (d_work_out) d_work_out[record_idx] = w_now;
  }
}

// ============================================================================
// GPU-Native Dynamic DPRc Center-Group Halo Extraction & Compact CSR Builder
// ============================================================================
// Unwrap `n_center` center atoms continuously around `d_center_atoms[0]` via MIC.
inline __global__ void dprc_unwrap_centers_kernel(
    int32_t n_center,
    GmdBox cell,
    const int32_t* __restrict__ d_center_atoms,
    const double* __restrict__ d_x,
    double* __restrict__ d_center_x) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= n_center) return;
  const int32_t a0 = d_center_atoms[0];
  const double x0 = d_x[3 * a0 + 0];
  const double y0 = d_x[3 * a0 + 1];
  const double z0 = d_x[3 * a0 + 2];
  if (c == 0) {
    d_center_x[0] = x0;
    d_center_x[1] = y0;
    d_center_x[2] = z0;
    return;
  }
  const int32_t ai = d_center_atoms[c];
  double dx, dy, dz;
  mic_delta(x0, y0, z0, d_x[3 * ai + 0], d_x[3 * ai + 1], d_x[3 * ai + 2], cell, dx, dy, dz);
  d_center_x[3 * c + 0] = x0 + dx;
  d_center_x[3 * c + 1] = y0 + dy;
  d_center_x[3 * c + 2] = z0 + dz;
}

// Select every center atom plus every MM atom with `d_dprc_types[i] >= 0` within
// `env_cut_sq` (minimum-image distance) of any center atom, writing unwrapped
// non-periodic cluster coordinates around `d_center_x[0..2]`.
inline __global__ void dprc_select_halo_kernel(
    int32_t nlocal,
    int32_t n_center,
    double env_cut_sq,
    GmdBox cell,
    const double* __restrict__ d_x,
    const double* __restrict__ d_center_x,
    const uint8_t* __restrict__ d_is_center,
    const int32_t* __restrict__ d_dprc_types,
    int32_t* __restrict__ d_halo_count,
    int32_t* __restrict__ d_halo_idx,
    int32_t* __restrict__ d_halo_type,
    double* __restrict__ d_halo_x) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  const int32_t tp = d_dprc_types[i];
  if (tp < 0) return;

  const double x0 = d_center_x[0];
  const double y0 = d_center_x[1];
  const double z0 = d_center_x[2];
  double dx0, dy0, dz0;
  mic_delta(x0, y0, z0, d_x[3 * i + 0], d_x[3 * i + 1], d_x[3 * i + 2], cell, dx0, dy0, dz0);
  const double px = x0 + dx0;
  const double py = y0 + dy0;
  const double pz = z0 + dz0;

  bool keep = (d_is_center[i] != 0);
  if (!keep) {
    for (int32_t c = 0; c < n_center; ++c) {
      const double rx = px - d_center_x[3 * c + 0];
      const double ry = py - d_center_x[3 * c + 1];
      const double rz = pz - d_center_x[3 * c + 2];
      if (rx * rx + ry * ry + rz * rz < env_cut_sq) {
        keep = true;
        break;
      }
    }
  }
  if (!keep) return;

  const int32_t slot = atomicAdd(d_halo_count, 1);
  d_halo_idx[slot] = i;
  d_halo_type[slot] = tp;
  d_halo_x[3 * slot + 0] = px;
  d_halo_x[3 * slot + 1] = py;
  d_halo_x[3 * slot + 2] = pz;
}

// Build exact non-periodic CSR neighbor list over a compact unwrapped DPRc halo [0..nhalo).
template <bool kFill>
inline __global__ void dprc_halo_csr_kernel(
    int32_t nhalo,
    double rcut_sq,
    const double* __restrict__ d_halo_x,
    int32_t* __restrict__ d_counts_or_row_ptr,
    int32_t* __restrict__ d_col_idx) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nhalo) return;
  const double xi = d_halo_x[3 * i + 0], yi = d_halo_x[3 * i + 1], zi = d_halo_x[3 * i + 2];
  int32_t pos = kFill ? d_counts_or_row_ptr[i] : 0;
  for (int32_t j = 0; j < nhalo; ++j) {
    if (j == i) continue;
    const double dx = d_halo_x[3 * j + 0] - xi;
    const double dy = d_halo_x[3 * j + 1] - yi;
    const double dz = d_halo_x[3 * j + 2] - zi;
    if (dx * dx + dy * dy + dz * dz < rcut_sq) {
      if constexpr (kFill) d_col_idx[pos] = j;
      ++pos;
    }
  }
  if constexpr (!kFill) d_counts_or_row_ptr[i] = pos;
}

inline __global__ void dprc_init_identity_tags_kernel(
    int32_t n,
    int32_t* __restrict__ d_tag,
    int32_t* __restrict__ d_map) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i == 0) d_map[0] = -1;
  if (i < n) {
    d_tag[i] = i + 1;
    d_map[i + 1] = i;
  }
}

// ============================================================================
// GPU APCE QM/MM Electrostatic-Embedding Kernels
// ============================================================================
// Units match gmd_qmmm.hpp exactly: Angstrom, eV, e; QM engines use Bohr/Ha.
inline constexpr double kQmmmPi = 3.1415926535897932384626433832795;
inline constexpr double kQmmmSqrtPi = 1.7724538509055160272981674833411;
inline constexpr double kQmmmBohrToAng = 0.529177210903;
inline constexpr double kQmmmHartreeToEv = 27.211386245988;
inline constexpr double kQmmmCoulombEvAng = kQmmmHartreeToEv * kQmmmBohrToAng;
inline constexpr double kQmmmHartreeBohrToEvAng = kQmmmHartreeToEv / kQmmmBohrToAng;

// Unwrap QM atoms continuously around qm_atoms[0], place Link-H virtual sites,
// and compute the maximum QM cluster radius around qm_atoms[0] for fast
// orthogonal bounding-sphere rejection in the MM halo selector.
inline __global__ void qmmm_unwrap_qm_and_links_kernel(
    int32_t n_qm,
    int32_t n_links,
    int32_t link_use_scale,
    double link_distance,
    double link_scale,
    GmdBox cell,
    const double* __restrict__ d_x,
    const int32_t* __restrict__ d_qm_atoms,
    const int32_t* __restrict__ d_link_qm_local,
    const int32_t* __restrict__ d_link_qm_sys,
    const int32_t* __restrict__ d_link_mm_sys,
    double* __restrict__ d_qm_all_x,
    double* __restrict__ d_link_u,
    double* __restrict__ d_link_r,
    double* __restrict__ d_link_alpha,
    double* __restrict__ d_qm_max_rad) {
  const int32_t a0 = d_qm_atoms[0];
  const double x0 = d_x[3 * a0 + 0];
  const double y0 = d_x[3 * a0 + 1];
  const double z0 = d_x[3 * a0 + 2];

  for (int32_t i = threadIdx.x; i < n_qm; i += blockDim.x) {
    if (i == 0) {
      d_qm_all_x[0] = x0;
      d_qm_all_x[1] = y0;
      d_qm_all_x[2] = z0;
    } else {
      const int32_t idx = d_qm_atoms[i];
      double dx, dy, dz;
      mic_delta(x0, y0, z0, d_x[3 * idx + 0], d_x[3 * idx + 1], d_x[3 * idx + 2],
                cell, dx, dy, dz);
      d_qm_all_x[3 * i + 0] = x0 + dx;
      d_qm_all_x[3 * i + 1] = y0 + dy;
      d_qm_all_x[3 * i + 2] = z0 + dz;
    }
  }
  __syncthreads();

  for (int32_t l = threadIdx.x; l < n_links; l += blockDim.x) {
    const int32_t qi = d_link_qm_local[l];
    const int32_t qs = d_link_qm_sys[l];
    const int32_t ms = d_link_mm_sys[l];
    double dx, dy, dz;
    mic_delta(d_x[3 * qs + 0], d_x[3 * qs + 1], d_x[3 * qs + 2],
              d_x[3 * ms + 0], d_x[3 * ms + 1], d_x[3 * ms + 2], cell, dx, dy, dz);
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    const double alpha =
        (link_use_scale != 0) ? link_scale : ((r > 1e-12) ? (link_distance / r) : 0.0);
    d_link_u[3 * l + 0] = dx;
    d_link_u[3 * l + 1] = dy;
    d_link_u[3 * l + 2] = dz;
    d_link_r[l] = r;
    d_link_alpha[l] = alpha;
    const int32_t dst = n_qm + l;
    d_qm_all_x[3 * dst + 0] = d_qm_all_x[3 * qi + 0] + alpha * dx;
    d_qm_all_x[3 * dst + 1] = d_qm_all_x[3 * qi + 1] + alpha * dy;
    d_qm_all_x[3 * dst + 2] = d_qm_all_x[3 * qi + 2] + alpha * dz;
  }
  __syncthreads();

  const int32_t nqt = n_qm + n_links;
  double local_max = 0.0;
  for (int32_t i = threadIdx.x; i < nqt; i += blockDim.x) {
    const double dx = d_qm_all_x[3 * i + 0] - x0;
    const double dy = d_qm_all_x[3 * i + 1] - y0;
    const double dz = d_qm_all_x[3 * i + 2] - z0;
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    if (r > local_max) local_max = r;
  }
  __shared__ double sm_max[128];
  sm_max[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride && sm_max[threadIdx.x + stride] > sm_max[threadIdx.x]) {
      sm_max[threadIdx.x] = sm_max[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) *d_qm_max_rad = sm_max[0];
}

// Select every charged MM atom (not QM or Link-MM host) within `cutoff_ang`
// (exact MIC distance to any QM/Link atom), writing unwrapped coordinates
// continuously around `d_qm_all_x[0..2]` into compact GPU buffers.
inline __global__ void qmmm_select_mm_halo_kernel(
    int32_t nlocal,
    int32_t n_qm_total,
    int32_t use_cut,
    double cutoff_ang,
    double cut2,
    int32_t is_ortho,
    GmdBox cell,
    const double* __restrict__ d_x,
    const double* __restrict__ d_q,
    const double* __restrict__ d_qm_all_x,
    const double* __restrict__ d_qm_max_rad,
    const uint8_t* __restrict__ d_is_qm_or_link,
    int32_t* __restrict__ d_mm_count,
    int32_t* __restrict__ d_mm_idx,
    double* __restrict__ d_mm_x,
    double* __restrict__ d_mm_q) {
  extern __shared__ double sm_qm_x[];
  const bool use_smem = (n_qm_total <= 512);
  if (use_smem) {
    for (int32_t k = threadIdx.x; k < 3 * n_qm_total; k += blockDim.x) {
      sm_qm_x[k] = d_qm_all_x[k];
    }
    __syncthreads();
  }
  const double* qm_ptr = use_smem ? sm_qm_x : d_qm_all_x;

  const int32_t j = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= nlocal) return;
  if (d_is_qm_or_link[j] != 0u) return;
  const double qj = d_q[j];
  if (qj == 0.0) return;

  const double xj = d_x[3 * j + 0];
  const double yj = d_x[3 * j + 1];
  const double zj = d_x[3 * j + 2];
  const double x0 = qm_ptr[0];
  const double y0 = qm_ptr[1];
  const double z0 = qm_ptr[2];

  double dx0, dy0, dz0;
  mic_delta(x0, y0, z0, xj, yj, zj, cell, dx0, dy0, dz0);
  const double px = x0 + dx0;
  const double py = y0 + dy0;
  const double pz = z0 + dz0;

  bool selected = (use_cut == 0);
  if (use_cut != 0) {
    // Exact torus-metric bounding-sphere rejection for orthogonal cells.
    if (is_ortho != 0) {
      const double bound = cutoff_ang + (*d_qm_max_rad) + 1e-4;
      if (dx0 * dx0 + dy0 * dy0 + dz0 * dz0 >= bound * bound) {
        return;
      }
    }
    for (int32_t i = 0; i < n_qm_total; ++i) {
      double rx, ry, rz;
      mic_delta(qm_ptr[3 * i + 0], qm_ptr[3 * i + 1], qm_ptr[3 * i + 2],
                xj, yj, zj, cell, rx, ry, rz);
      if (rx * rx + ry * ry + rz * rz < cut2) {
        selected = true;
        break;
      }
    }
  }
  if (!selected) return;

  const int32_t slot = atomicAdd(d_mm_count, 1);
  d_mm_idx[slot] = j;
  d_mm_x[3 * slot + 0] = px;
  d_mm_x[3 * slot + 1] = py;
  d_mm_x[3 * slot + 2] = pz;
  d_mm_q[slot] = qj;
}

// Compute APCE periodic MM shift b_I [Ha/e] for each QM(+Link) site i:
//   b_I = (Phi_PME(r_I) + bg_ev - sum_{j in MM_near} k_e q_j erf(beta r_Ij)/r_Ij) / kHartreeToEv.
inline __global__ void qmmm_apce_shift_kernel(
    int32_t n_qm_total,
    const int32_t* __restrict__ d_mm_count,
    double pme_beta,
    double bg_ev,
    const double* __restrict__ d_qm_all_x,
    const double* __restrict__ d_pme_phi,
    const double* __restrict__ d_mm_x,
    const double* __restrict__ d_mm_q,
    double* __restrict__ d_shift_ha) {
  const int32_t i = static_cast<int32_t>(blockIdx.x);
  if (i >= n_qm_total) return;
  const int32_t nmm = *d_mm_count;
  const double xi = d_qm_all_x[3 * i + 0];
  const double yi = d_qm_all_x[3 * i + 1];
  const double zi = d_qm_all_x[3 * i + 2];

  double sum = 0.0;
  for (int32_t j = threadIdx.x; j < nmm; j += blockDim.x) {
    const double dx = xi - d_mm_x[3 * j + 0];
    const double dy = yi - d_mm_x[3 * j + 1];
    const double dz = zi - d_mm_x[3 * j + 2];
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    if (r > 1e-12) {
      sum -= kQmmmCoulombEvAng * d_mm_q[j] * erf(pme_beta * r) / r;
    }
  }
  __shared__ double sm[256];
  sm[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) sm[threadIdx.x] += sm[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    d_shift_ha[i] = (d_pme_phi[i] + bg_ev + sm[0]) / kQmmmHartreeToEv;
  }
}

// Precompute cos(k . r_I) and sin(k . r_I) [n_k * n_qm_total] once per step
// for reuse by both DirectEwald response A_{IJ} and force evaluation.
inline __global__ void qmmm_ewald_trig_kernel(
    int32_t n_k,
    int32_t n_qm_total,
    const double* __restrict__ d_kx,
    const double* __restrict__ d_ky,
    const double* __restrict__ d_kz,
    const double* __restrict__ d_qm_all_x,
    double* __restrict__ d_cos,
    double* __restrict__ d_sin) {
  const int32_t t = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t total = n_k * n_qm_total;
  if (t >= total) return;
  const int32_t k = t / n_qm_total;
  const int32_t i = t - k * n_qm_total;
  const double ph = d_kx[k] * d_qm_all_x[3 * i + 0] +
                    d_ky[k] * d_qm_all_x[3 * i + 1] +
                    d_kz[k] * d_qm_all_x[3 * i + 2];
  double s, c;
  sincos(ph, &s, &c);
  d_cos[t] = c;
  d_sin[t] = s;
}

// Compute symmetric DirectEwald periodic QM-QM image response A_{IJ} [Ha/e^2].
// One block per lower-triangular pair (i, j) reduces over all k-vectors.
inline __global__ void qmmm_ewald_response_kernel(
    int32_t n_k,
    int32_t n_qm_total,
    int32_t n_pairs,
    double alpha,
    double bg_term,
    const double* __restrict__ d_two_coeff,
    const double* __restrict__ d_cos,
    const double* __restrict__ d_sin,
    const double* __restrict__ d_qm_all_x,
    double* __restrict__ d_resp_ha) {
  const int32_t p = static_cast<int32_t>(blockIdx.x);
  if (p >= n_pairs) return;
  int32_t i = static_cast<int32_t>(floor((sqrt(8.0 * static_cast<double>(p) + 1.0) - 1.0) * 0.5));
  while ((i + 1) * (i + 2) / 2 <= p) ++i;
  while (i * (i + 1) / 2 > p) --i;
  const int32_t j = p - i * (i + 1) / 2;

  double acc = 0.0;
  for (int32_t k = threadIdx.x; k < n_k; k += blockDim.x) {
    const int32_t base = k * n_qm_total;
    acc += d_two_coeff[k] *
           (d_cos[base + i] * d_cos[base + j] + d_sin[base + i] * d_sin[base + j]);
  }
  __shared__ double sm[128];
  sm[threadIdx.x] = acc;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) sm[threadIdx.x] += sm[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    double val = bg_term + sm[0];
    if (i == j) {
      val -= 2.0 * alpha / kQmmmSqrtPi;
    } else {
      const double dx = d_qm_all_x[3 * i + 0] - d_qm_all_x[3 * j + 0];
      const double dy = d_qm_all_x[3 * i + 1] - d_qm_all_x[3 * j + 1];
      const double dz = d_qm_all_x[3 * i + 2] - d_qm_all_x[3 * j + 2];
      const double r = sqrt(dx * dx + dy * dy + dz * dz);
      if (r > 1e-12) val -= erf(alpha * r) / r;
    }
    val *= kQmmmBohrToAng;
    d_resp_ha[i * n_qm_total + j] = val;
    d_resp_ha[j * n_qm_total + i] = val;
  }
}

// Compute structure factors S_c(k) = sum_i q_i cos(k.r_i), S_s(k) = sum_i q_i sin(k.r_i).
inline __global__ void qmmm_ewald_force_k_reduce_kernel(
    int32_t n_k,
    int32_t n_qm_total,
    const double* __restrict__ d_cos,
    const double* __restrict__ d_sin,
    const double* __restrict__ d_qm_q,
    double* __restrict__ d_sc,
    double* __restrict__ d_ss) {
  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= n_k) return;
  const int32_t base = k * n_qm_total;
  double sc = 0.0;
  double ss = 0.0;
  for (int32_t i = 0; i < n_qm_total; ++i) {
    const double qi = d_qm_q[i];
    sc += qi * d_cos[base + i];
    ss += qi * d_sin[base + i];
  }
  d_sc[k] = sc;
  d_ss[k] = ss;
}

// Assemble complete QM(+Link) forces in eV/A: QM SCF force + PME E-field force +
// DirectEwald reciprocal & real-space QM-QM image force + QM-MM erf subtraction force.
inline __global__ void qmmm_finalize_qm_forces_kernel(
    int32_t n_qm_total,
    int32_t periodic,
    int32_t n_k,
    const int32_t* __restrict__ d_mm_count,
    double img_alpha,
    double pme_beta,
    const double* __restrict__ d_qm_all_x,
    const double* __restrict__ d_qm_q,
    const double* __restrict__ d_f_qm_ha,
    const double* __restrict__ d_pme_efield,
    const double* __restrict__ d_kx,
    const double* __restrict__ d_ky,
    const double* __restrict__ d_kz,
    const double* __restrict__ d_two_coeff,
    const double* __restrict__ d_cos,
    const double* __restrict__ d_sin,
    const double* __restrict__ d_sc,
    const double* __restrict__ d_ss,
    const double* __restrict__ d_mm_x,
    const double* __restrict__ d_mm_q,
    double* __restrict__ d_f_qm_ev) {
  const int32_t i = static_cast<int32_t>(blockIdx.x);
  if (i >= n_qm_total) return;

  if (periodic == 0) {
    if (threadIdx.x == 0) {
      d_f_qm_ev[3 * i + 0] = d_f_qm_ha[3 * i + 0] * kQmmmHartreeBohrToEvAng;
      d_f_qm_ev[3 * i + 1] = d_f_qm_ha[3 * i + 1] * kQmmmHartreeBohrToEvAng;
      d_f_qm_ev[3 * i + 2] = d_f_qm_ha[3 * i + 2] * kQmmmHartreeBohrToEvAng;
    }
    return;
  }

  const double xi = d_qm_all_x[3 * i + 0];
  const double yi = d_qm_all_x[3 * i + 1];
  const double zi = d_qm_all_x[3 * i + 2];
  const double qi = d_qm_q[i];

  double fx = 0.0, fy = 0.0, fz = 0.0;

  // 1. DirectEwald reciprocal QM-QM force
  for (int32_t k = threadIdx.x; k < n_k; k += blockDim.x) {
    const int32_t idx = k * n_qm_total + i;
    const double s =
        d_two_coeff[k] * qi * (d_sin[idx] * d_sc[k] - d_cos[idx] * d_ss[k]) * kQmmmCoulombEvAng;
    fx += s * d_kx[k];
    fy += s * d_ky[k];
    fz += s * d_kz[k];
  }

  // 2. DirectEwald real-space QM-QM erf(img_alpha * r)/r subtraction force
  const double two_a_inv_spi = 2.0 * img_alpha / kQmmmSqrtPi;
  for (int32_t j = threadIdx.x; j < n_qm_total; j += blockDim.x) {
    if (j == i) continue;
    const double dx = xi - d_qm_all_x[3 * j + 0];
    const double dy = yi - d_qm_all_x[3 * j + 1];
    const double dz = zi - d_qm_all_x[3 * j + 2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r = sqrt(r2);
    if (r > 1e-12) {
      const double ar = img_alpha * r;
      const double pref =
          kQmmmCoulombEvAng * qi * d_qm_q[j] *
          (two_a_inv_spi * exp(-ar * ar) / r2 - erf(ar) / (r2 * r));
      fx += pref * dx;
      fy += pref * dy;
      fz += pref * dz;
    }
  }

  // 3. Real-space QM-MM erf(pme_beta * r)/r subtraction force on QM site i
  const int32_t nmm = (d_mm_count != nullptr) ? *d_mm_count : 0;
  const double two_b_inv_spi = 2.0 * pme_beta / kQmmmSqrtPi;
  for (int32_t m = threadIdx.x; m < nmm; m += blockDim.x) {
    const double dx = xi - d_mm_x[3 * m + 0];
    const double dy = yi - d_mm_x[3 * m + 1];
    const double dz = zi - d_mm_x[3 * m + 2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r = sqrt(r2);
    if (r > 1e-12) {
      const double br = pme_beta * r;
      const double pref =
          kQmmmCoulombEvAng * qi * d_mm_q[m] *
          (two_b_inv_spi * exp(-br * br) / r2 - erf(br) / (r2 * r));
      fx += pref * dx;
      fy += pref * dy;
      fz += pref * dz;
    }
  }

  __shared__ double sm_x[256];
  __shared__ double sm_y[256];
  __shared__ double sm_z[256];
  sm_x[threadIdx.x] = fx;
  sm_y[threadIdx.x] = fy;
  sm_z[threadIdx.x] = fz;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      sm_x[threadIdx.x] += sm_x[threadIdx.x + stride];
      sm_y[threadIdx.x] += sm_y[threadIdx.x + stride];
      sm_z[threadIdx.x] += sm_z[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    d_f_qm_ev[3 * i + 0] =
        d_f_qm_ha[3 * i + 0] * kQmmmHartreeBohrToEvAng + qi * d_pme_efield[3 * i + 0] + sm_x[0];
    d_f_qm_ev[3 * i + 1] =
        d_f_qm_ha[3 * i + 1] * kQmmmHartreeBohrToEvAng + qi * d_pme_efield[3 * i + 1] + sm_y[0];
    d_f_qm_ev[3 * i + 2] =
        d_f_qm_ha[3 * i + 2] * kQmmmHartreeBohrToEvAng + qi * d_pme_efield[3 * i + 2] + sm_z[0];
  }
}

// Assemble near-MM forces (QM SCF point-charge force + QM-MM erf subtraction force)
// and scatter directly into global `d_f` without atomics (every `d_mm_idx[m]` is unique).
inline __global__ void qmmm_finalize_mm_forces_kernel(
    int32_t nmm,
    int32_t n_qm_total,
    int32_t periodic,
    double pme_beta,
    const double* __restrict__ d_qm_all_x,
    const double* __restrict__ d_qm_q,
    const int32_t* __restrict__ d_mm_idx,
    const double* __restrict__ d_mm_x,
    const double* __restrict__ d_mm_q,
    const double* __restrict__ d_f_mm_ha,
    double* __restrict__ d_f) {
  const int32_t m = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= nmm) return;
  double fx = d_f_mm_ha[3 * m + 0] * kQmmmHartreeBohrToEvAng;
  double fy = d_f_mm_ha[3 * m + 1] * kQmmmHartreeBohrToEvAng;
  double fz = d_f_mm_ha[3 * m + 2] * kQmmmHartreeBohrToEvAng;

  if (periodic != 0) {
    const double xm = d_mm_x[3 * m + 0];
    const double ym = d_mm_x[3 * m + 1];
    const double zm = d_mm_x[3 * m + 2];
    const double qm_j = d_mm_q[m];
    const double two_b_inv_spi = 2.0 * pme_beta / kQmmmSqrtPi;
    for (int32_t i = 0; i < n_qm_total; ++i) {
      const double dx = d_qm_all_x[3 * i + 0] - xm;
      const double dy = d_qm_all_x[3 * i + 1] - ym;
      const double dz = d_qm_all_x[3 * i + 2] - zm;
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double r = sqrt(r2);
      if (r > 1e-12) {
        const double br = pme_beta * r;
        const double pref =
            kQmmmCoulombEvAng * d_qm_q[i] * qm_j *
            (two_b_inv_spi * exp(-br * br) / r2 - erf(br) / (r2 * r));
        fx -= pref * dx;
        fy -= pref * dy;
        fz -= pref * dz;
      }
    }
  }

  const int32_t sys_idx = d_mm_idx[m];
  d_f[3 * sys_idx + 0] += fx;
  d_f[3 * sys_idx + 1] += fy;
  d_f[3 * sys_idx + 2] += fz;
}

// Project Link-H forces via exact analytical Jacobian onto (QM frontier, MM host)
// and scatter final real QM + Link-MM host forces directly into global `d_f`.
inline __global__ void qmmm_project_links_and_scatter_qm_kernel(
    int32_t n_qm,
    int32_t n_links,
    int32_t link_use_scale,
    const int32_t* __restrict__ d_qm_atoms,
    const int32_t* __restrict__ d_link_qm_local,
    const int32_t* __restrict__ d_link_mm_sys,
    const double* __restrict__ d_link_u,
    const double* __restrict__ d_link_r,
    const double* __restrict__ d_link_alpha,
    double* __restrict__ d_f_qm_ev,
    double* __restrict__ d_f) {
  for (int32_t l = threadIdx.x; l < n_links; l += blockDim.x) {
    const int32_t qi = d_link_qm_local[l];
    const int32_t mm_sys = d_link_mm_sys[l];
    const double flx = d_f_qm_ev[3 * (n_qm + l) + 0];
    const double fly = d_f_qm_ev[3 * (n_qm + l) + 1];
    const double flz = d_f_qm_ev[3 * (n_qm + l) + 2];
    const double alpha = d_link_alpha[l];
    double fmx, fmy, fmz;
    if (link_use_scale != 0) {
      fmx = alpha * flx;
      fmy = alpha * fly;
      fmz = alpha * flz;
    } else {
      const double r = d_link_r[l];
      const double inv_r = (r > 1e-12) ? (1.0 / r) : 0.0;
      const double ux = d_link_u[3 * l + 0] * inv_r;
      const double uy = d_link_u[3 * l + 1] * inv_r;
      const double uz = d_link_u[3 * l + 2] * inv_r;
      const double dot = flx * ux + fly * uy + flz * uz;
      fmx = alpha * (flx - dot * ux);
      fmy = alpha * (fly - dot * uy);
      fmz = alpha * (flz - dot * uz);
    }
    atomicAdd(&d_f_qm_ev[3 * qi + 0], flx - fmx);
    atomicAdd(&d_f_qm_ev[3 * qi + 1], fly - fmy);
    atomicAdd(&d_f_qm_ev[3 * qi + 2], flz - fmz);
    d_f[3 * mm_sys + 0] += fmx;
    d_f[3 * mm_sys + 1] += fmy;
    d_f[3 * mm_sys + 2] += fmz;
  }
  __syncthreads();

  for (int32_t i = threadIdx.x; i < n_qm; i += blockDim.x) {
    const int32_t sys_idx = d_qm_atoms[i];
    d_f[3 * sys_idx + 0] += d_f_qm_ev[3 * i + 0];
    d_f[3 * sys_idx + 1] += d_f_qm_ev[3 * i + 1];
    d_f[3 * sys_idx + 2] += d_f_qm_ev[3 * i + 2];
  }
}

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_KERNELS_CUH
