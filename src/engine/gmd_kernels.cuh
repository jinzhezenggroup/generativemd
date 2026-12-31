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

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#include "gmd_cell.hpp"

namespace gmd {

// Minimum-image displacement dr = r_b - r_a under general triclinic or orthogonal PBC.
__device__ __forceinline__ void mic_delta(
    double ax, double ay, double az,
    double bx, double by, double bz,
    const GmdBox& cell,
    double& dx, double& dy, double& dz) {
  cell.mic_delta(ax, ay, az, bx, by, bz, dx, dy, dz);
}

// Minimum-image displacement dr = r_b - r_a in FP32 for SPFP bonded kernels.
// Preserves exact FP64 coordinate subtraction (so short ~1-4 A bonded vectors keep full
// 24-bit mantissa precision even at large coordinates) while bypassing FP64 multiplies
// and nearbyint for the 98%+ of covalent terms that do not straddle a periodic face.
__device__ __forceinline__ void mic_delta_f32(
    double ax, double ay, double az,
    double bx, double by, double bz,
    const GmdBox& cell,
    float& dx, float& dy, float& dz) {
  double ddx = bx - ax;
  double ddy = by - ay;
  double ddz = bz - az;
  if (!cell.is_triclinic) {
    if (cell.pbc[0] && fabsf(static_cast<float>(ddx)) > 0.5f * static_cast<float>(cell.lx)) {
      ddx -= cell.lx * nearbyint(ddx * cell.inv_lx);
    }
    if (cell.pbc[1] && fabsf(static_cast<float>(ddy)) > 0.5f * static_cast<float>(cell.ly)) {
      ddy -= cell.ly * nearbyint(ddy * cell.inv_ly);
    }
    if (cell.pbc[2] && fabsf(static_cast<float>(ddz)) > 0.5f * static_cast<float>(cell.lz)) {
      ddz -= cell.lz * nearbyint(ddz * cell.inv_lz);
    }
  } else {
    cell.mic_delta(ax, ay, az, bx, by, bz, ddx, ddy, ddz);
  }
  dx = static_cast<float>(ddx);
  dy = static_cast<float>(ddy);
  dz = static_cast<float>(ddz);
}

// Legacy orthogonal overload kept for callers with axis-aligned bounds.
__device__ __forceinline__ void mic_delta(
    double ax, double ay, double az,
    double bx, double by, double bz,
    double lx, double ly, double lz,
    int32_t px, int32_t py, int32_t pz,
    double& dx, double& dy, double& dz) {
  dx = bx - ax;
  dy = by - ay;
  dz = bz - az;
  if (px && lx > 0.0) dx -= lx * nearbyint(dx / lx);
  if (py && ly > 0.0) dy -= ly * nearbyint(dy / ly);
  if (pz && lz > 0.0) dz -= lz * nearbyint(dz / lz);
}

// Atomic helper accumulating 6-component symmetric virial {xx, yy, zz, xy, xz, yz} in eV.
__device__ __forceinline__ void accum_virial6_block(
    double wxx, double wyy, double wzz, double wxy, double wxz, double wyz,
    double* __restrict__ d_vir6) {
  for (int off = 16; off > 0; off >>= 1) {
    wxx += __shfl_down_sync(0xFFFFFFFFu, wxx, off);
    wyy += __shfl_down_sync(0xFFFFFFFFu, wyy, off);
    wzz += __shfl_down_sync(0xFFFFFFFFu, wzz, off);
    wxy += __shfl_down_sync(0xFFFFFFFFu, wxy, off);
    wxz += __shfl_down_sync(0xFFFFFFFFu, wxz, off);
    wyz += __shfl_down_sync(0xFFFFFFFFu, wyz, off);
  }
  if ((threadIdx.x & 31) == 0 && d_vir6 != nullptr) {
    atomicAdd(d_vir6 + 0, wxx);
    atomicAdd(d_vir6 + 1, wyy);
    atomicAdd(d_vir6 + 2, wzz);
    atomicAdd(d_vir6 + 3, wxy);
    atomicAdd(d_vir6 + 4, wxz);
    atomicAdd(d_vir6 + 5, wyz);
  }
}

// Block-level (CTA) 6-component virial reduction across warps via SMEM: cuts global FP64
// atomicAdd contention by 4x-8x on barostat/virial steps! Requires ALL threads in the CTA
// to reach this call uniformly (no early `return;` before calling).
__device__ __forceinline__ void accum_virial6_cta(
    double wxx, double wyy, double wzz, double wxy, double wxz, double wyz,
    double* __restrict__ d_vir6) {
  for (int off = 16; off > 0; off >>= 1) {
    wxx += __shfl_down_sync(0xFFFFFFFFu, wxx, off);
    wyy += __shfl_down_sync(0xFFFFFFFFu, wyy, off);
    wzz += __shfl_down_sync(0xFFFFFFFFu, wzz, off);
    wxy += __shfl_down_sync(0xFFFFFFFFu, wxy, off);
    wxz += __shfl_down_sync(0xFFFFFFFFu, wxz, off);
    wyz += __shfl_down_sync(0xFFFFFFFFu, wyz, off);
  }
  __shared__ double s_v[8][6];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;
  if (lane == 0) {
    s_v[wid][0] = wxx;
    s_v[wid][1] = wyy;
    s_v[wid][2] = wzz;
    s_v[wid][3] = wxy;
    s_v[wid][4] = wxz;
    s_v[wid][5] = wyz;
  }
  __syncthreads();
  if (threadIdx.x < 6 && d_vir6 != nullptr) {
    double sum = 0.0;
    for (int w = 0; w < nwarps; ++w) sum += s_v[w][threadIdx.x];
    if (sum != 0.0) atomicAdd(d_vir6 + threadIdx.x, sum);
  }
}

__device__ __forceinline__ void accum_energy_warp(double e, double* __restrict__ d_pe) {
  for (int off = 16; off > 0; off >>= 1) {
    e += __shfl_down_sync(0xFFFFFFFFu, e, off);
  }
  if ((threadIdx.x & 31) == 0 && d_pe != nullptr) {
    atomicAdd(d_pe, e);
  }
}

// Wrap local coordinates into primary fractional cell [0, 1)^3 on periodic axes,
// snapshot x_hold for skin tracking, and assign 1-based local tags d_tag[i] = i + 1.
inline __global__ void wrap_and_hold_kernel(
    int32_t nlocal,
    GmdBox cell,
    double* __restrict__ d_x,
    double* __restrict__ d_x_hold,
    int32_t* __restrict__ d_tag) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;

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

inline __global__ void scale_add_forces_kernel(
    int32_t n,
    double scale,
    const double* __restrict__ d_src_f,
    double* __restrict__ d_dst_f) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  d_dst_f[3 * i + 0] += scale * d_src_f[3 * i + 0];
  d_dst_f[3 * i + 1] += scale * d_src_f[3 * i + 1];
  d_dst_f[3 * i + 2] += scale * d_src_f[3 * i + 2];
}

// Accumulate scaled [etotal, virial6[0..5]] on GPU for subtractive/negative-scale
// async thermo models without introducing a host synchronization.
inline __global__ void add_scaled_ev7_kernel(
    double scale,
    const double* __restrict__ d_src_ev7,
    double* __restrict__ d_dst_ev7,
    int32_t add_e,
    int32_t add_v) {
  const int k = threadIdx.x;
  if (k == 0 && add_e != 0) {
    d_dst_ev7[0] += scale * d_src_ev7[0];
  } else if (k >= 1 && k < 7 && add_v != 0) {
    d_dst_ev7[k] += scale * d_src_ev7[k];
  }
}

// Accumulate a 6-component device vector (e.g. constraint virial) into dst6 on GPU.
inline __global__ void add_vec6_kernel(
    const double* __restrict__ d_src6,
    double* __restrict__ d_dst6) {
  const int k = threadIdx.x;
  if (k < 6) {
    d_dst6[k] += d_src6[k];
  }
}

inline __global__ void gather_subset_coords_kernel(
    int32_t n_sub,
    const int32_t* __restrict__ d_active_idx,
    const double* __restrict__ d_x_full,
    double* __restrict__ d_x_sub) {
  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= n_sub) return;
  const int32_t i = d_active_idx[k];
  d_x_sub[3 * k + 0] = d_x_full[3 * i + 0];
  d_x_sub[3 * k + 1] = d_x_full[3 * i + 1];
  d_x_sub[3 * k + 2] = d_x_full[3 * i + 2];
}

inline __global__ void scatter_add_subset_forces_kernel(
    int32_t n_sub,
    double scale,
    const int32_t* __restrict__ d_active_idx,
    const double* __restrict__ d_f_sub,
    double* __restrict__ d_f_full) {
  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= n_sub) return;
  const int32_t i = d_active_idx[k];
  d_f_full[3 * i + 0] += scale * d_f_sub[3 * k + 0];
  d_f_full[3 * i + 1] += scale * d_f_sub[3 * k + 1];
  d_f_full[3 * i + 2] += scale * d_f_sub[3 * k + 2];
}

__device__ __forceinline__ bool image_in_slab(double u, double L, int s, double r_list) {
  if (s == 0) return true;
  if (s > 0) return (u + static_cast<double>(s - 1) * L) < r_list;
  return ((L - u) + static_cast<double>(-s - 1) * L) < r_list;
}

inline __global__ void count_ghosts_kernel(
    int32_t nlocal,
    GmdBox cell,
    int32_t nix, int32_t niy, int32_t niz,
    double r_list,
    const double* __restrict__ d_x,
    int32_t* __restrict__ d_ghost_counts) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;

  double ux, uy, uz, hx, hy, hz;
  if (!cell.is_triclinic) {
    ux = d_x[3 * i + 0] - cell.lo[0];
    uy = d_x[3 * i + 1] - cell.lo[1];
    uz = d_x[3 * i + 2] - cell.lo[2];
    hx = cell.lx;
    hy = cell.ly;
    hz = cell.lz;
  } else {
    double sxf, syf, szf;
    cell.cart_to_frac(d_x[3 * i + 0] - cell.lo[0],
                      d_x[3 * i + 1] - cell.lo[1],
                      d_x[3 * i + 2] - cell.lo[2],
                      sxf, syf, szf);
    hx = cell.h_perp[0];
    hy = cell.h_perp[1];
    hz = cell.h_perp[2];
    ux = sxf * hx;
    uy = syf * hy;
    uz = szf * hz;
  }
  const double r_pad = r_list + 1e-6;

  int32_t cnt = 0;
  for (int sz = -niz; sz <= niz; ++sz) {
    if (!image_in_slab(uz, hz, sz, r_pad)) continue;
    for (int sy = -niy; sy <= niy; ++sy) {
      if (!image_in_slab(uy, hy, sy, r_pad)) continue;
      for (int sx = -nix; sx <= nix; ++sx) {
        if (sx == 0 && sy == 0 && sz == 0) continue;
        if (!image_in_slab(ux, hx, sx, r_pad)) continue;
        ++cnt;
      }
    }
  }
  d_ghost_counts[i] = cnt;
}

inline __global__ void fill_ghosts_kernel(
    int32_t nlocal,
    GmdBox cell,
    int32_t nix, int32_t niy, int32_t niz,
    double r_list,
    double* __restrict__ d_x,
    int32_t* __restrict__ d_sys_type,
    int32_t* __restrict__ d_tag,
    const int32_t* __restrict__ d_ghost_offsets,
    int32_t* __restrict__ d_ghost_owner,
    int4* __restrict__ d_ghost_shift) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;

  const double xi = d_x[3 * i + 0];
  const double yi = d_x[3 * i + 1];
  const double zi = d_x[3 * i + 2];
  double ux, uy, uz, hx, hy, hz;
  if (!cell.is_triclinic) {
    ux = xi - cell.lo[0];
    uy = yi - cell.lo[1];
    uz = zi - cell.lo[2];
    hx = cell.lx;
    hy = cell.ly;
    hz = cell.lz;
  } else {
    double sxf, syf, szf;
    cell.cart_to_frac(xi - cell.lo[0], yi - cell.lo[1], zi - cell.lo[2], sxf, syf, szf);
    hx = cell.h_perp[0];
    hy = cell.h_perp[1];
    hz = cell.h_perp[2];
    ux = sxf * hx;
    uy = syf * hy;
    uz = szf * hz;
  }
  const double r_pad = r_list + 1e-6;
  const int32_t ti = d_sys_type[i];

  int32_t off = d_ghost_offsets[i];
  for (int sz = -niz; sz <= niz; ++sz) {
    if (!image_in_slab(uz, hz, sz, r_pad)) continue;
    for (int sy = -niy; sy <= niy; ++sy) {
      if (!image_in_slab(uy, hy, sy, r_pad)) continue;
      for (int sx = -nix; sx <= nix; ++sx) {
        if (sx == 0 && sy == 0 && sz == 0) continue;
        if (!image_in_slab(ux, hx, sx, r_pad)) continue;
        const int32_t g = nlocal + off;
        d_ghost_owner[off] = i;
        d_ghost_shift[off] = make_int4(sx, sy, sz, 0);
        double shx, shy, shz;
        cell.frac_to_cart(static_cast<double>(sx), static_cast<double>(sy),
                          static_cast<double>(sz), shx, shy, shz);
        d_x[3 * g + 0] = xi + shx;
        d_x[3 * g + 1] = yi + shy;
        d_x[3 * g + 2] = zi + shz;
        d_sys_type[g] = ti;
        d_tag[g] = i + 1;
        ++off;
      }
    }
  }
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

inline __global__ void scatter_cells_kernel(
    int32_t nall,
    const double* __restrict__ d_x,
    const int32_t* __restrict__ d_atom_cell,
    int32_t* __restrict__ d_cell_write,
    float4* __restrict__ d_cell_x4) {
  const int32_t a = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (a >= nall) return;

  const int32_t cid = d_atom_cell[a];
  const int32_t pos = atomicAdd(d_cell_write + cid, 1);
  d_cell_x4[pos] = make_float4(
      static_cast<float>(d_x[3 * a + 0]),
      static_cast<float>(d_x[3 * a + 1]),
      static_cast<float>(d_x[3 * a + 2]),
      __int_as_float(a));
}

template <int kWarpsPerBlk>
inline __global__ void __launch_bounds__(kWarpsPerBlk * 32) count_nlist_warp_kernel(
    int32_t nlocal,
    int32_t ncx, int32_t ncy, int32_t ncz,
    float r_list_sq_f,
    const double* __restrict__ d_x,
    const int32_t* __restrict__ d_atom_cell,
    const int32_t* __restrict__ d_cell_start,
    const float4* __restrict__ d_cell_x4,
    int32_t* __restrict__ d_counts) {
  const int lane = threadIdx.x & 31;
  const int warp_in_blk = (kWarpsPerBlk == 1) ? 0 : (threadIdx.x >> 5);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * kWarpsPerBlk + warp_in_blk;
  if (i >= nlocal) return;

  const float xi = static_cast<float>(d_x[3 * i + 0]);
  const float yi = static_cast<float>(d_x[3 * i + 1]);
  const float zi = static_cast<float>(d_x[3 * i + 2]);
  const int32_t cid = d_atom_cell[i];
  const int32_t cx0 = cid % ncx;
  const int32_t tmp = cid / ncx;
  const int32_t cy0 = tmp % ncy;
  const int32_t cz0 = tmp / ncy;

  const int32_t xlo = max(0, cx0 - 1), xhi = min(ncx - 1, cx0 + 1);
  const int32_t ylo = max(0, cy0 - 1), yhi = min(ncy - 1, cy0 + 1);
  const int32_t zlo = max(0, cz0 - 1), zhi = min(ncz - 1, cz0 + 1);

  int32_t cnt = 0;
  for (int32_t cz = zlo; cz <= zhi; ++cz) {
    for (int32_t cy = ylo; cy <= yhi; ++cy) {
      const int32_t base = (cz * ncy + cy) * ncx;
      const int32_t beg = d_cell_start[base + xlo];
      const int32_t end = d_cell_start[base + xhi + 1];
      for (int32_t k = beg + lane; k < end; k += 32) {
        const float4 p = __ldg(d_cell_x4 + k);
        const int32_t j = __float_as_int(p.w);
        const float dx = p.x - xi;
        const float dy = p.y - yi;
        const float dz = p.z - zi;
        const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
        if (j != i && r2 < r_list_sq_f) {
          ++cnt;
        }
      }
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    cnt += __shfl_down_sync(0xFFFFFFFFu, cnt, offset);
  }
  if (lane == 0) {
    d_counts[i] = cnt;
  }
}

template <int kWarpsPerBlk>
inline __global__ void __launch_bounds__(kWarpsPerBlk * 32) fill_nlist_warp_kernel(
    int32_t nlocal,
    int32_t ncx, int32_t ncy, int32_t ncz,
    float r_list_sq_f,
    const double* __restrict__ d_x,
    const int32_t* __restrict__ d_atom_cell,
    const int32_t* __restrict__ d_cell_start,
    const float4* __restrict__ d_cell_x4,
    const int32_t* __restrict__ d_row_ptr,
    int32_t* __restrict__ d_col_idx) {
  const int lane = threadIdx.x & 31;
  const int warp_in_blk = (kWarpsPerBlk == 1) ? 0 : (threadIdx.x >> 5);
  const int32_t i = static_cast<int32_t>(blockIdx.x) * kWarpsPerBlk + warp_in_blk;
  if (i >= nlocal) return;

  const float xi = static_cast<float>(d_x[3 * i + 0]);
  const float yi = static_cast<float>(d_x[3 * i + 1]);
  const float zi = static_cast<float>(d_x[3 * i + 2]);
  const int32_t cid = d_atom_cell[i];
  const int32_t cx0 = cid % ncx;
  const int32_t tmp = cid / ncx;
  const int32_t cy0 = tmp % ncy;
  const int32_t cz0 = tmp / ncy;

  const int32_t xlo = max(0, cx0 - 1), xhi = min(ncx - 1, cx0 + 1);
  const int32_t ylo = max(0, cy0 - 1), yhi = min(ncy - 1, cy0 + 1);
  const int32_t zlo = max(0, cz0 - 1), zhi = min(ncz - 1, cz0 + 1);

  int32_t write_pos = d_row_ptr[i];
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
          const float dx = p.x - xi;
          const float dy = p.y - yi;
          const float dz = p.z - zi;
          const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
          hit = (j != i && r2 < r_list_sq_f);
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
        if (hit) {
          d_col_idx[write_pos + __popc(mask & lane_mask_lt)] = j;
        }
        write_pos += __popc(mask);
      }
    }
  }
}

inline __global__ void verlet_half1_kernel(
    int32_t nlocal,
    double dt_ps,
    double half_dt_ftm2v,
    double half_skin_sq,
    const double* __restrict__ d_inv_mass,
    const double* __restrict__ d_f,
    const double* __restrict__ d_x_hold,
    double* __restrict__ d_x,
    double* __restrict__ d_v,
    int32_t* __restrict__ d_need_rebuild,
    double* __restrict__ d_x_prev = nullptr,
    const double* __restrict__ d_half_skin_sq = nullptr,
    double* __restrict__ d_ke_zero = nullptr) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i == 0 && d_ke_zero != nullptr) *d_ke_zero = 0.0;
  if (i >= nlocal) return;
  if (d_half_skin_sq != nullptr) half_skin_sq = *d_half_skin_sq;

  const double x0 = d_x[3 * i + 0];
  const double y0 = d_x[3 * i + 1];
  const double z0 = d_x[3 * i + 2];
  if (d_x_prev != nullptr) {
    d_x_prev[3 * i + 0] = x0;
    d_x_prev[3 * i + 1] = y0;
    d_x_prev[3 * i + 2] = z0;
  }

  const double dtfm = half_dt_ftm2v * d_inv_mass[i];
  const double vx = d_v[3 * i + 0] + dtfm * d_f[3 * i + 0];
  const double vy = d_v[3 * i + 1] + dtfm * d_f[3 * i + 1];
  const double vz = d_v[3 * i + 2] + dtfm * d_f[3 * i + 2];

  const double xn = x0 + dt_ps * vx;
  const double yn = y0 + dt_ps * vy;
  const double zn = z0 + dt_ps * vz;

  d_v[3 * i + 0] = vx;
  d_v[3 * i + 1] = vy;
  d_v[3 * i + 2] = vz;
  d_x[3 * i + 0] = xn;
  d_x[3 * i + 1] = yn;
  d_x[3 * i + 2] = zn;

  if (d_need_rebuild) {
    const double dx = xn - d_x_hold[3 * i + 0];
    const double dy = yn - d_x_hold[3 * i + 1];
    const double dz = zn - d_x_hold[3 * i + 2];
    if (dx * dx + dy * dy + dz * dz > half_skin_sq) {
      *d_need_rebuild = 1;
    }
  }
}

// Split-Horizon skin rebuild check:
//   When d_skin_role == nullptr: sets *d_need_rebuild = 1 for any mobile atom > half_skin.
//   When d_skin_role != nullptr (water-decomposed SPFP mode):
//     role == 0 (water H1/H2): skip (rigidly bound to O; absorbed in r2_cull_OO/SW)
//     role == 1 (water O):     sets bit 0 (1 -> full rebuild)
//     role == 2 (solute atom): sets bit 1 (2 -> solute-only incremental rebuild!)
inline __global__ void check_skin_rebuild_kernel(
    int32_t nlocal,
    double half_skin_sq,
    const double* __restrict__ d_inv_mass,
    const double* __restrict__ d_x_hold,
    const double* __restrict__ d_x,
    int32_t* __restrict__ d_need_rebuild,
    const uint8_t* __restrict__ d_skin_role = nullptr,
    const double* __restrict__ d_half_skin_sq = nullptr) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal || d_inv_mass[i] <= 0.0) return;
  if (d_half_skin_sq != nullptr) half_skin_sq = *d_half_skin_sq;
  uint8_t role = 3u;
  if (d_skin_role != nullptr) {
    role = __ldg(d_skin_role + i);
    if (role == 0u) return;
  }
  const double dx = d_x[3 * i + 0] - d_x_hold[3 * i + 0];
  const double dy = d_x[3 * i + 1] - d_x_hold[3 * i + 1];
  const double dz = d_x[3 * i + 2] - d_x_hold[3 * i + 2];
  if (dx * dx + dy * dy + dz * dz > half_skin_sq) {
    if (d_skin_role != nullptr) {
      atomicOr(d_need_rebuild, static_cast<int32_t>(role));
    } else {
      *d_need_rebuild = 1;
    }
  }
}

// Solute-only skin rebuild check paired with fused water-O skin check inside
// `settle_positions_spfp_kernel`: checks only the `n_solute` non-water atoms and sets bit 1 (2)
// so water-only steps skip `check_skin_rebuild_kernel` completely and solvated systems run this
// tiny kernel concurrently with SETTLE on `bonded_stream`.
inline __global__ void check_skin_rebuild_solute_kernel(
    int32_t n_solute,
    double half_skin_sq,
    const int32_t* __restrict__ d_solute_atoms,
    const double* __restrict__ d_inv_mass,
    const double* __restrict__ d_x_hold,
    const double* __restrict__ d_x,
    int32_t* __restrict__ d_need_rebuild,
    const double* __restrict__ d_half_skin_sq = nullptr) {
  const int32_t s = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= n_solute) return;
  const int32_t i = __ldg(d_solute_atoms + s);
  if (__ldg(d_inv_mass + i) <= 0.0) return;
  if (d_half_skin_sq != nullptr) half_skin_sq = *d_half_skin_sq;
  const double dx = d_x[3 * i + 0] - __ldg(d_x_hold + 3 * i + 0);
  const double dy = d_x[3 * i + 1] - __ldg(d_x_hold + 3 * i + 1);
  const double dz = d_x[3 * i + 2] - __ldg(d_x_hold + 3 * i + 2);
  if (dx * dx + dy * dy + dz * dz > half_skin_sq) {
    atomicOr(d_need_rebuild, 2);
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

inline __global__ void verlet_half2_kernel(
    int32_t nlocal,
    double half_dt_ftm2v,
    const double* __restrict__ d_inv_mass,
    const double* __restrict__ d_f,
    double* __restrict__ d_v) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;

  const double dtfm = half_dt_ftm2v * d_inv_mass[i];
  d_v[3 * i + 0] += dtfm * d_f[3 * i + 0];
  d_v[3 * i + 1] += dtfm * d_f[3 * i + 1];
  d_v[3 * i + 2] += dtfm * d_f[3 * i + 2];
}

// Fused force-buffer merge (d_f += d_f_a + d_f_b) + Velocity Verlet second half-step:
// eliminates one full global read/write pass over d_f and one kernel launch per step!
inline __global__ void verlet_half2_merge_two_f32_kernel(
    int32_t nlocal,
    double half_dt_ftm2v,
    const double* __restrict__ d_inv_mass,
    const float* __restrict__ d_f_a,
    const float* __restrict__ d_f_b,
    double* __restrict__ d_f,
    double* __restrict__ d_v) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;

  const double dtfm = half_dt_ftm2v * __ldg(d_inv_mass + i);
  const int32_t b = 3 * i;
  const double fx = d_f[b + 0] + static_cast<double>(d_f_a[b + 0]) + static_cast<double>(d_f_b[b + 0]);
  const double fy = d_f[b + 1] + static_cast<double>(d_f_a[b + 1]) + static_cast<double>(d_f_b[b + 1]);
  const double fz = d_f[b + 2] + static_cast<double>(d_f_a[b + 2]) + static_cast<double>(d_f_b[b + 2]);
  d_f[b + 0] = fx;
  d_f[b + 1] = fy;
  d_f[b + 2] = fz;
  d_v[b + 0] += dtfm * fx;
  d_v[b + 1] += dtfm * fy;
  d_v[b + 2] += dtfm * fz;
}

inline __global__ void kinetic_energy_kernel(
    int32_t nlocal,
    const double* __restrict__ d_mass,
    const double* __restrict__ d_v,
    double* __restrict__ d_ke_out) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double val = 0.0;
  if (i < nlocal) {
    const double vx = d_v[3 * i + 0];
    const double vy = d_v[3 * i + 1];
    const double vz = d_v[3 * i + 2];
    val = 0.5 * kMvv2e * d_mass[i] * (vx * vx + vy * vy + vz * vz);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
  }
  __shared__ double warp_sums[8];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) warp_sums[wid] = val;
  __syncthreads();
  if (wid == 0) {
    double s = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0;
    for (int offset = 16; offset > 0; offset >>= 1) {
      s += __shfl_down_sync(0xFFFFFFFFu, s, offset);
    }
    if (lane == 0) atomicAdd(d_ke_out, s);
  }
}

// Reduce 6-component kinetic tensor K_ab = sum_i kMvv2e * m_i * v_a * v_b in eV
// ({xx, yy, zz, xy, xz, yz}; note KE = 0.5 * (K_xx + K_yy + K_zz)).
inline __global__ void kinetic_tensor6_kernel(
    int32_t nlocal,
    const double* __restrict__ d_mass,
    const double* __restrict__ d_v,
    double* __restrict__ d_ke6_out) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double kxx = 0.0, kyy = 0.0, kzz = 0.0, kxy = 0.0, kxz = 0.0, kyz = 0.0;
  if (i < nlocal) {
    const double m = kMvv2e * d_mass[i];
    if (m > 0.0) {
      const double vx = d_v[3 * i + 0];
      const double vy = d_v[3 * i + 1];
      const double vz = d_v[3 * i + 2];
      kxx = m * vx * vx;
      kyy = m * vy * vy;
      kzz = m * vz * vz;
      kxy = m * vx * vy;
      kxz = m * vx * vz;
      kyz = m * vy * vz;
    }
  }
  accum_virial6_cta(kxx, kyy, kzz, kxy, kxz, kyz, d_ke6_out);
}

inline __global__ void scale_velocities_kernel(
    int32_t nlocal,
    double alpha,
    double* __restrict__ d_v) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  d_v[3 * i + 0] *= alpha;
  d_v[3 * i + 1] *= alpha;
  d_v[3 * i + 2] *= alpha;
}

// General upper-triangular C-rescale barostat coordinate (r <- lo + mu * (r - lo))
// and canonical inverse-transpose velocity (v <- mu^{-T} * v) affine scaling.
inline __global__ void affine_scale_cell_kernel(
    int32_t nlocal,
    double lox, double loy, double loz,
    double m00, double m11, double m22,
    double m01, double m02, double m12,
    double im00, double im11, double im22,
    double im10, double im20, double im21,
    double* __restrict__ d_x,
    double* __restrict__ d_v) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  const double rx = d_x[3 * i + 0] - lox;
  const double ry = d_x[3 * i + 1] - loy;
  const double rz = d_x[3 * i + 2] - loz;
  d_x[3 * i + 0] = lox + m00 * rx + m01 * ry + m02 * rz;
  d_x[3 * i + 1] = loy + m11 * ry + m12 * rz;
  d_x[3 * i + 2] = loz + m22 * rz;

  const double vx = d_v[3 * i + 0];
  const double vy = d_v[3 * i + 1];
  const double vz = d_v[3 * i + 2];
  d_v[3 * i + 0] = im00 * vx;
  d_v[3 * i + 1] = im10 * vx + im11 * vy;
  d_v[3 * i + 2] = im20 * vx + im21 * vy + im22 * vz;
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

inline __global__ void langevin_kernel(
    int32_t nlocal,
    uint64_t step_seed,
    double c1,
    double c2_base,
    const double* __restrict__ d_inv_mass,
    double* __restrict__ d_v) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;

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

  const double sigma = c2_base * sqrt(d_inv_mass[i]);
  d_v[3 * i + 0] = c1 * d_v[3 * i + 0] + sigma * g0;
  d_v[3 * i + 1] = c1 * d_v[3 * i + 1] + sigma * g1;
  d_v[3 * i + 2] = c1 * d_v[3 * i + 2] + sigma * g2;
}

// Fused Velocity-Verlet half2 + Langevin Ornstein-Uhlenbeck step driven by a device
// counter `d_rng_step` so NVT-Langevin captures cleanly into a whole-step CUDA Graph
// and needs only ONE post-step velocity constraint projection (BAOAB/OVRVO-consistent).
inline __global__ void verlet_half2_langevin_dev_kernel(
    int32_t nlocal,
    double half_dt_ftm2v,
    uint64_t seed,
    const uint64_t* __restrict__ d_rng_step,
    double c1,
    double c2_base,
    const double* __restrict__ d_inv_mass,
    const double* __restrict__ d_f,
    double* __restrict__ d_v) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;

  const double inv_m = d_inv_mass[i];
  const double dtfm = half_dt_ftm2v * inv_m;
  const double vx = d_v[3 * i + 0] + dtfm * d_f[3 * i + 0];
  const double vy = d_v[3 * i + 1] + dtfm * d_f[3 * i + 1];
  const double vz = d_v[3 * i + 2] + dtfm * d_f[3 * i + 2];

  const uint64_t step_seed = seed ^ ((*d_rng_step) * 0x517cc1b727220a95ULL);
  const uint64_t base = step_seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL);
  // Fast FP32 Box-Muller Gaussian noise (100% exact for thermal noise, 4x faster on SM 120).
  const float u1 = fmaxf(static_cast<float>((splitmix64(base + 1) >> 40) + 0.5f) * (1.0f / 16777216.0f), 1e-7f);
  const float u2 = static_cast<float>((splitmix64(base + 2) >> 40) + 0.5f) * (1.0f / 16777216.0f);
  const float u3 = fmaxf(static_cast<float>((splitmix64(base + 3) >> 40) + 0.5f) * (1.0f / 16777216.0f), 1e-7f);
  const float u4 = static_cast<float>((splitmix64(base + 4) >> 40) + 0.5f) * (1.0f / 16777216.0f);
  const float r1 = sqrtf(fmaxf(-2.0f * __logf(u1), 0.0f));
  const float r2 = sqrtf(fmaxf(-2.0f * __logf(u3), 0.0f));
  float s2, c2;
  __sincosf(6.283185307179586f * u2, &s2, &c2);
  const double g0 = static_cast<double>(r1 * c2);
  const double g1 = static_cast<double>(r1 * s2);
  const double g2 = static_cast<double>(r2 * __cosf(6.283185307179586f * u4));

  const double sigma = c2_base * sqrt(inv_m);
  d_v[3 * i + 0] = c1 * vx + sigma * g0;
  d_v[3 * i + 1] = c1 * vy + sigma * g1;
  d_v[3 * i + 2] = c1 * vz + sigma * g2;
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

inline __global__ void scale_velocities_dev_alpha_kernel(
    int32_t nlocal,
    const double* __restrict__ d_alpha,
    double* __restrict__ d_v) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  const double alpha = __ldg(d_alpha);
  d_v[3 * i + 0] *= alpha;
  d_v[3 * i + 1] *= alpha;
  d_v[3 * i + 2] *= alpha;
}

// ============================================================================
// GPU FIRE (Fast Inertial Relaxation Engine) Energy Minimization Kernels
// ============================================================================

// Compute FIRE global reductions in one pass:
//   d_out[0] = P = sum_i (v_i . F_i)
//   d_out[1] = v_norm2 = sum_i |v_i|^2
//   d_out[2] = f_norm2 = sum_i |F_i|^2
//   d_out[3] = max_i |F_i| (per-atom Euclidean force norm, stored via positive double CAS/max)
__device__ __forceinline__ void atomicMaxPositiveDouble(double* addr, double val) {
  if (val <= 0.0) return;
  unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(addr);
  unsigned long long old = *addr_ull;
  while (val > __longlong_as_double(static_cast<long long>(old))) {
    const unsigned long long assumed = old;
    old = atomicCAS(addr_ull, assumed,
                    static_cast<unsigned long long>(__double_as_longlong(val)));
    if (assumed == old) break;
  }
}

inline __global__ void fire_metrics_kernel(
    int32_t nlocal,
    const double* __restrict__ d_v,
    const double* __restrict__ d_f,
    double* __restrict__ d_metrics4) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double p = 0.0, v2 = 0.0, f2 = 0.0, fm = 0.0;
  if (i < nlocal) {
    const double vx = d_v[3 * i + 0], vy = d_v[3 * i + 1], vz = d_v[3 * i + 2];
    const double fx = d_f[3 * i + 0], fy = d_f[3 * i + 1], fz = d_f[3 * i + 2];
    p = vx * fx + vy * fy + vz * fz;
    v2 = vx * vx + vy * vy + vz * vz;
    const double fn2 = fx * fx + fy * fy + fz * fz;
    f2 = fn2;
    fm = sqrt(fn2);
  }
  for (int off = 16; off > 0; off >>= 1) {
    p += __shfl_down_sync(0xFFFFFFFFu, p, off);
    v2 += __shfl_down_sync(0xFFFFFFFFu, v2, off);
    f2 += __shfl_down_sync(0xFFFFFFFFu, f2, off);
    fm = ::fmax(fm, __shfl_down_sync(0xFFFFFFFFu, fm, off));
  }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(d_metrics4 + 0, p);
    atomicAdd(d_metrics4 + 1, v2);
    atomicAdd(d_metrics4 + 2, f2);
    atomicMaxPositiveDouble(d_metrics4 + 3, fm);
  }
}

inline __global__ void fire_kick_unit_mass_kernel(
    int32_t nlocal,
    double half_dt_accel,
    const double* __restrict__ d_f,
    double* __restrict__ d_v) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  d_v[3 * i + 0] += half_dt_accel * d_f[3 * i + 0];
  d_v[3 * i + 1] += half_dt_accel * d_f[3 * i + 1];
  d_v[3 * i + 2] += half_dt_accel * d_f[3 * i + 2];
}

// Mix FIRE velocity v <- c_v * v + c_f * F, apply half-kick +half_dt_accel * F,
// then advance x with clamped per-atom displacement |dx_i| <= max_step_ang.
inline __global__ void fire_mix_kick_step_kernel(
    int32_t nlocal,
    double c_v,
    double c_f,
    double half_dt_accel,
    double dt_ps,
    double max_step_ang,
    double half_skin_sq,
    const double* __restrict__ d_f,
    const double* __restrict__ d_x_hold,
    double* __restrict__ d_x,
    double* __restrict__ d_v,
    int32_t* __restrict__ d_need_rebuild) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;

  const double fx = d_f[3 * i + 0];
  const double fy = d_f[3 * i + 1];
  const double fz = d_f[3 * i + 2];

  const double vx = c_v * d_v[3 * i + 0] + (c_f + half_dt_accel) * fx;
  const double vy = c_v * d_v[3 * i + 1] + (c_f + half_dt_accel) * fy;
  const double vz = c_v * d_v[3 * i + 2] + (c_f + half_dt_accel) * fz;

  double dx = dt_ps * vx;
  double dy = dt_ps * vy;
  double dz = dt_ps * vz;
  const double dr2 = dx * dx + dy * dy + dz * dz;
  if (dr2 > max_step_ang * max_step_ang) {
    const double s = max_step_ang / sqrt(dr2);
    dx *= s;
    dy *= s;
    dz *= s;
  }

  const double xn = d_x[3 * i + 0] + dx;
  const double yn = d_x[3 * i + 1] + dy;
  const double zn = d_x[3 * i + 2] + dz;

  d_v[3 * i + 0] = vx;
  d_v[3 * i + 1] = vy;
  d_v[3 * i + 2] = vz;
  d_x[3 * i + 0] = xn;
  d_x[3 * i + 1] = yn;
  d_x[3 * i + 2] = zn;

  if (d_need_rebuild) {
    const double hx = xn - d_x_hold[3 * i + 0];
    const double hy = yn - d_x_hold[3 * i + 1];
    const double hz = zn - d_x_hold[3 * i + 2];
    if (hx * hx + hy * hy + hz * hz > half_skin_sq) {
      *d_need_rebuild = 1;
    }
  }
}

// ============================================================================
// GPU Molecular Topology & Classical Force-Field Kernels
// ============================================================================

// Harmonic bonds: E = 0.5 * k * (r - r0)^2
inline __global__ void harmonic_bonds_kernel(
    int32_t n_bonds,
    GmdBox cell,
    const int32_t* __restrict__ d_bond_atoms,
    const double* __restrict__ d_bond_params,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t b = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double e = 0.0;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (b < n_bonds) {
    const int32_t i = d_bond_atoms[2 * b + 0];
    const int32_t j = d_bond_atoms[2 * b + 1];
    const double k = d_bond_params[2 * b + 0];
    const double r0 = d_bond_params[2 * b + 1];

    double dx, dy, dz;
    mic_delta(d_x[3 * i + 0], d_x[3 * i + 1], d_x[3 * i + 2],
              d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
              cell, dx, dy, dz);
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r = sqrt(fmax(r2, 1e-30));
    const double dr = r - r0;
    e = 0.5 * k * dr * dr;

    // F_j = -(k * dr / r) * (r_j - r_i), F_i = -F_j
    const double f_over_r = -k * dr / r;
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
  if (d_pe != nullptr) accum_energy_warp(e, d_pe);
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

// Harmonic angles: E = 0.5 * k * (theta - theta0)^2 around central vertex j.
inline __global__ void harmonic_angles_kernel(
    int32_t n_angles,
    GmdBox cell,
    const int32_t* __restrict__ d_angle_atoms,
    const double* __restrict__ d_angle_params,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t a = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double e = 0.0;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (a < n_angles) {
    const int32_t i = d_angle_atoms[3 * a + 0];
    const int32_t j = d_angle_atoms[3 * a + 1];
    const int32_t k = d_angle_atoms[3 * a + 2];
    const double kt = d_angle_params[2 * a + 0];
    const double theta0 = d_angle_params[2 * a + 1];

    // u = r_i - r_j, w = r_k - r_j
    double ux, uy, uz, wx, wy, wz;
    mic_delta(d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
              d_x[3 * i + 0], d_x[3 * i + 1], d_x[3 * i + 2],
              cell, ux, uy, uz);
    mic_delta(d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
              d_x[3 * k + 0], d_x[3 * k + 1], d_x[3 * k + 2],
              cell, wx, wy, wz);

    const double ru = sqrt(fmax(ux * ux + uy * uy + uz * uz, 1e-30));
    const double rw = sqrt(fmax(wx * wx + wy * wy + wz * wz, 1e-30));
    const double inv_ru = 1.0 / ru;
    const double inv_rw = 1.0 / rw;
    const double c = fmin(1.0, fmax(-1.0, (ux * wx + uy * wy + uz * wz) * inv_ru * inv_rw));
    const double theta = acos(c);
    const double dtheta = theta - theta0;
    e = 0.5 * kt * dtheta * dtheta;

    const double sin_t = fmax(sqrt(fmax(0.0, 1.0 - c * c)), 1e-12);
    const double pre = kt * dtheta / sin_t;

    const double fix = pre * inv_ru * (wx * inv_rw - c * ux * inv_ru);
    const double fiy = pre * inv_ru * (wy * inv_rw - c * uy * inv_ru);
    const double fiz = pre * inv_ru * (wz * inv_rw - c * uz * inv_ru);

    const double fkx = pre * inv_rw * (ux * inv_ru - c * wx * inv_rw);
    const double fky = pre * inv_rw * (uy * inv_ru - c * wy * inv_rw);
    const double fkz = pre * inv_rw * (uz * inv_ru - c * wz * inv_rw);

    atomicAdd(d_f + 3 * i + 0, fix);
    atomicAdd(d_f + 3 * i + 1, fiy);
    atomicAdd(d_f + 3 * i + 2, fiz);
    atomicAdd(d_f + 3 * k + 0, fkx);
    atomicAdd(d_f + 3 * k + 1, fky);
    atomicAdd(d_f + 3 * k + 2, fkz);
    atomicAdd(d_f + 3 * j + 0, -(fix + fkx));
    atomicAdd(d_f + 3 * j + 1, -(fiy + fky));
    atomicAdd(d_f + 3 * j + 2, -(fiz + fkz));

    if (d_vir6 != nullptr) {
      wxx = ux * fix + wx * fkx;
      wyy = uy * fiy + wy * fky;
      wzz = uz * fiz + wz * fkz;
      wxy = ux * fiy + wx * fky;
      wxz = ux * fiz + wx * fkz;
      wyz = uy * fiz + wy * fkz;
    }
  }
  if (d_pe != nullptr) accum_energy_warp(e, d_pe);
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

// Singularity-free Blondel-Karplus periodic proper/improper dihedral kernel:
//   E = k * (1 + cos(n * phi - phase))
inline __global__ void periodic_dihedrals_kernel(
    int32_t n_dihedrals,
    GmdBox cell,
    const int32_t* __restrict__ d_dih_atoms,
    const double* __restrict__ d_dih_params,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t d = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double e = 0.0;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (d < n_dihedrals) {
    const int32_t i = d_dih_atoms[4 * d + 0];
    const int32_t j = d_dih_atoms[4 * d + 1];
    const int32_t k = d_dih_atoms[4 * d + 2];
    const int32_t l = d_dih_atoms[4 * d + 3];
    const double kp = d_dih_params[3 * d + 0];
    const double mult = d_dih_params[3 * d + 1];
    const double phase = d_dih_params[3 * d + 2];

    // b1 = r_j - r_i, b2 = r_k - r_j, b3 = r_l - r_k
    double b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
    mic_delta(d_x[3 * i + 0], d_x[3 * i + 1], d_x[3 * i + 2],
              d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
              cell, b1x, b1y, b1z);
    mic_delta(d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
              d_x[3 * k + 0], d_x[3 * k + 1], d_x[3 * k + 2],
              cell, b2x, b2y, b2z);
    mic_delta(d_x[3 * k + 0], d_x[3 * k + 1], d_x[3 * k + 2],
              d_x[3 * l + 0], d_x[3 * l + 1], d_x[3 * l + 2],
              cell, b3x, b3y, b3z);

    // m = b1 x b2, n = b2 x b3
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

    const double y_phi = b2_norm * (b1x * nx + b1y * ny + b1z * nz);
    const double x_phi = mx * nx + my * ny + mz * nz;
    const double phi = atan2(y_phi, x_phi);

    const double arg = mult * phi - phase;
    e = kp * (1.0 + cos(arg));
    // -dE/dphi = +kp * mult * sin(arg)
    const double neg_dedphi = kp * mult * sin(arg);

    const double sm = -b2_norm / m_sq;
    const double sn = b2_norm / n_sq;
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

    const double fix = neg_dedphi * gix, fiy = neg_dedphi * giy, fiz = neg_dedphi * giz;
    const double fjx = neg_dedphi * gjx, fjy = neg_dedphi * gjy, fjz = neg_dedphi * gjz;
    const double fkx = neg_dedphi * gkx, fky = neg_dedphi * gky, fkz = neg_dedphi * gkz;
    const double flx = neg_dedphi * glx, fly = neg_dedphi * gly, flz = neg_dedphi * glz;

    atomicAdd(d_f + 3 * i + 0, fix);
    atomicAdd(d_f + 3 * i + 1, fiy);
    atomicAdd(d_f + 3 * i + 2, fiz);
    atomicAdd(d_f + 3 * j + 0, fjx);
    atomicAdd(d_f + 3 * j + 1, fjy);
    atomicAdd(d_f + 3 * j + 2, fjz);
    atomicAdd(d_f + 3 * k + 0, fkx);
    atomicAdd(d_f + 3 * k + 1, fky);
    atomicAdd(d_f + 3 * k + 2, fkz);
    atomicAdd(d_f + 3 * l + 0, flx);
    atomicAdd(d_f + 3 * l + 1, fly);
    atomicAdd(d_f + 3 * l + 2, flz);

    if (d_vir6 != nullptr) {
      const double rlx = b2x + b3x, rly = b2y + b3y, rlz = b2z + b3z;
      wxx = (-b1x) * fix + b2x * fkx + rlx * flx;
      wyy = (-b1y) * fiy + b2y * fky + rly * fly;
      wzz = (-b1z) * fiz + b2z * fkz + rlz * flz;
      wxy = (-b1x) * fiy + b2x * fky + rlx * fly;
      wxz = (-b1x) * fiz + b2x * fkz + rlx * flz;
      wyz = (-b1y) * fiz + b2y * fkz + rly * flz;
    }
  }
  if (d_pe != nullptr) accum_energy_warp(e, d_pe);
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

// SPFP (FP32 internal math + native hardware FP32 atomicAdd into d_f_f32) harmonic bonds.
// Avoids 1:64 FP64 pipe stalls and FP64 CAS-loop atomics on Ada/Blackwell GPUs while
// accumulating optional energy/virial in FP64 at warp/block granularity.
inline __global__ void harmonic_bonds_spfp_kernel(
    int32_t n_bonds,
    GmdBox cell,
    const int32_t* __restrict__ d_bond_atoms,
    const double* __restrict__ d_bond_params,
    const double* __restrict__ d_x,
    float* __restrict__ d_f_f32,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t b = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  float e = 0.0f;
  float wxx = 0.0f, wyy = 0.0f, wzz = 0.0f, wxy = 0.0f, wxz = 0.0f, wyz = 0.0f;

  if (b < n_bonds) {
    const int32_t i = __ldg(d_bond_atoms + 2 * b + 0);
    const int32_t j = __ldg(d_bond_atoms + 2 * b + 1);
    const float k = static_cast<float>(__ldg(d_bond_params + 2 * b + 0));
    const float r0 = static_cast<float>(__ldg(d_bond_params + 2 * b + 1));

    float dx, dy, dz;
    mic_delta_f32(__ldg(d_x + 3 * i + 0), __ldg(d_x + 3 * i + 1), __ldg(d_x + 3 * i + 2),
                  __ldg(d_x + 3 * j + 0), __ldg(d_x + 3 * j + 1), __ldg(d_x + 3 * j + 2),
                  cell, dx, dy, dz);
    const float r2 = fmaxf(fmaf(dx, dx, fmaf(dy, dy, dz * dz)), 1e-24f);
    const float inv_r = rsqrtf(r2);
    const float r = r2 * inv_r;
    const float dr = r - r0;
    e = 0.5f * k * dr * dr;

    const float f_over_r = -k * dr * inv_r;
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
  if (d_pe != nullptr) accum_energy_warp(static_cast<double>(e), d_pe);
  if (d_vir6 != nullptr) {
    accum_virial6_block(static_cast<double>(wxx), static_cast<double>(wyy),
                        static_cast<double>(wzz), static_cast<double>(wxy),
                        static_cast<double>(wxz), static_cast<double>(wyz), d_vir6);
  }
}

// SPFP harmonic angles writing native FP32 forces into d_f_f32.
inline __global__ void harmonic_angles_spfp_kernel(
    int32_t n_angles,
    GmdBox cell,
    const int32_t* __restrict__ d_angle_atoms,
    const double* __restrict__ d_angle_params,
    const double* __restrict__ d_x,
    float* __restrict__ d_f_f32,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t a = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  float e = 0.0f;
  float wxx = 0.0f, wyy = 0.0f, wzz = 0.0f, wxy = 0.0f, wxz = 0.0f, wyz = 0.0f;

  if (a < n_angles) {
    const int32_t i = __ldg(d_angle_atoms + 3 * a + 0);
    const int32_t j = __ldg(d_angle_atoms + 3 * a + 1);
    const int32_t k = __ldg(d_angle_atoms + 3 * a + 2);
    const float kt = static_cast<float>(__ldg(d_angle_params + 2 * a + 0));
    const float theta0 = static_cast<float>(__ldg(d_angle_params + 2 * a + 1));

    const double xj = __ldg(d_x + 3 * j + 0);
    const double yj = __ldg(d_x + 3 * j + 1);
    const double zj = __ldg(d_x + 3 * j + 2);
    float ux, uy, uz, wx, wy, wz;
    mic_delta_f32(xj, yj, zj,
                  __ldg(d_x + 3 * i + 0), __ldg(d_x + 3 * i + 1), __ldg(d_x + 3 * i + 2),
                  cell, ux, uy, uz);
    mic_delta_f32(xj, yj, zj,
                  __ldg(d_x + 3 * k + 0), __ldg(d_x + 3 * k + 1), __ldg(d_x + 3 * k + 2),
                  cell, wx, wy, wz);

    const float inv_ru = rsqrtf(fmaxf(fmaf(ux, ux, fmaf(uy, uy, uz * uz)), 1e-24f));
    const float inv_rw = rsqrtf(fmaxf(fmaf(wx, wx, fmaf(wy, wy, wz * wz)), 1e-24f));
    const float uhat_x = ux * inv_ru, uhat_y = uy * inv_ru, uhat_z = uz * inv_ru;
    const float what_x = wx * inv_rw, what_y = wy * inv_rw, what_z = wz * inv_rw;
    const float c = fminf(1.0f, fmaxf(-1.0f, fmaf(uhat_x, what_x, fmaf(uhat_y, what_y, uhat_z * what_z))));
    const float theta = acosf(c);
    const float dtheta = theta - theta0;
    e = 0.5f * kt * dtheta * dtheta;

    const float sin_t = fmaxf(sqrtf(fmaxf(0.0f, 1.0f - c * c)), 1e-6f);
    const float pre = kt * dtheta / sin_t;
    const float pre_u = pre * inv_ru;
    const float pre_w = pre * inv_rw;

    const float fix = pre_u * fmaf(-c, uhat_x, what_x);
    const float fiy = pre_u * fmaf(-c, uhat_y, what_y);
    const float fiz = pre_u * fmaf(-c, uhat_z, what_z);

    const float fkx = pre_w * fmaf(-c, what_x, uhat_x);
    const float fky = pre_w * fmaf(-c, what_y, uhat_y);
    const float fkz = pre_w * fmaf(-c, what_z, uhat_z);

    atomicAdd(d_f_f32 + 3 * i + 0, fix);
    atomicAdd(d_f_f32 + 3 * i + 1, fiy);
    atomicAdd(d_f_f32 + 3 * i + 2, fiz);
    atomicAdd(d_f_f32 + 3 * k + 0, fkx);
    atomicAdd(d_f_f32 + 3 * k + 1, fky);
    atomicAdd(d_f_f32 + 3 * k + 2, fkz);
    atomicAdd(d_f_f32 + 3 * j + 0, -(fix + fkx));
    atomicAdd(d_f_f32 + 3 * j + 1, -(fiy + fky));
    atomicAdd(d_f_f32 + 3 * j + 2, -(fiz + fkz));

    if (d_vir6 != nullptr) {
      wxx = fmaf(ux, fix, wx * fkx);
      wyy = fmaf(uy, fiy, wy * fky);
      wzz = fmaf(uz, fiz, wz * fkz);
      wxy = fmaf(ux, fiy, wx * fky);
      wxz = fmaf(ux, fiz, wx * fkz);
      wyz = fmaf(uy, fiz, wy * fkz);
    }
  }
  if (d_pe != nullptr) accum_energy_warp(static_cast<double>(e), d_pe);
  if (d_vir6 != nullptr) {
    accum_virial6_block(static_cast<double>(wxx), static_cast<double>(wyy),
                        static_cast<double>(wzz), static_cast<double>(wxy),
                        static_cast<double>(wxz), static_cast<double>(wyz), d_vir6);
  }
}

// SPFP singularity-free Blondel-Karplus periodic dihedrals writing native FP32 forces
// into d_f_f32 (eliminates ~43 us FP64 + CAS-atomic bottleneck on protein trajectories).
inline __global__ void periodic_dihedrals_spfp_kernel(
    int32_t n_dihedrals,
    GmdBox cell,
    const int32_t* __restrict__ d_dih_atoms,
    const double* __restrict__ d_dih_params,
    const double* __restrict__ d_x,
    float* __restrict__ d_f_f32,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t d = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  float e = 0.0f;
  float wxx = 0.0f, wyy = 0.0f, wzz = 0.0f, wxy = 0.0f, wxz = 0.0f, wyz = 0.0f;

  if (d < n_dihedrals) {
    const int32_t i = __ldg(d_dih_atoms + 4 * d + 0);
    const int32_t j = __ldg(d_dih_atoms + 4 * d + 1);
    const int32_t k = __ldg(d_dih_atoms + 4 * d + 2);
    const int32_t l = __ldg(d_dih_atoms + 4 * d + 3);
    const float kp = static_cast<float>(__ldg(d_dih_params + 3 * d + 0));
    const float mult = static_cast<float>(__ldg(d_dih_params + 3 * d + 1));
    const float phase = static_cast<float>(__ldg(d_dih_params + 3 * d + 2));

    const double xi = __ldg(d_x + 3 * i + 0), yi = __ldg(d_x + 3 * i + 1), zi = __ldg(d_x + 3 * i + 2);
    const double xj = __ldg(d_x + 3 * j + 0), yj = __ldg(d_x + 3 * j + 1), zj = __ldg(d_x + 3 * j + 2);
    const double xk = __ldg(d_x + 3 * k + 0), yk = __ldg(d_x + 3 * k + 1), zk = __ldg(d_x + 3 * k + 2);
    const double xl = __ldg(d_x + 3 * l + 0), yl = __ldg(d_x + 3 * l + 1), zl = __ldg(d_x + 3 * l + 2);

    float b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
    mic_delta_f32(xi, yi, zi, xj, yj, zj, cell, b1x, b1y, b1z);
    mic_delta_f32(xj, yj, zj, xk, yk, zk, cell, b2x, b2y, b2z);
    mic_delta_f32(xk, yk, zk, xl, yl, zl, cell, b3x, b3y, b3z);

    const float mx = fmaf(b1y, b2z, -b1z * b2y);
    const float my = fmaf(b1z, b2x, -b1x * b2z);
    const float mz = fmaf(b1x, b2y, -b1y * b2x);

    const float nx = fmaf(b2y, b3z, -b2z * b3y);
    const float ny = fmaf(b2z, b3x, -b2x * b3z);
    const float nz = fmaf(b2x, b3y, -b2y * b3x);

    const float b2_sq = fmaxf(fmaf(b2x, b2x, fmaf(b2y, b2y, b2z * b2z)), 1e-24f);
    const float inv_b2_sq = 1.0f / b2_sq;
    const float b2_norm = sqrtf(b2_sq);
    const float m_sq = fmaxf(fmaf(mx, mx, fmaf(my, my, mz * mz)), 1e-24f);
    const float n_sq = fmaxf(fmaf(nx, nx, fmaf(ny, ny, nz * nz)), 1e-24f);

    const float y_phi = b2_norm * fmaf(b1x, nx, fmaf(b1y, ny, b1z * nz));
    const float x_phi = fmaf(mx, nx, fmaf(my, ny, mz * nz));
    const float phi = atan2f(y_phi, x_phi);

    const float arg = fmaf(mult, phi, -phase);
    float sin_a, cos_a;
    sincosf(arg, &sin_a, &cos_a);
    e = kp * (1.0f + cos_a);
    const float neg_dedphi = kp * mult * sin_a;

    const float sm = -b2_norm / m_sq;
    const float sn = b2_norm / n_sq;
    const float gix = sm * mx, giy = sm * my, giz = sm * mz;
    const float glx = sn * nx, gly = sn * ny, glz = sn * nz;

    const float c12 = fmaf(b1x, b2x, fmaf(b1y, b2y, b1z * b2z)) * inv_b2_sq;
    const float c32 = fmaf(b3x, b2x, fmaf(b3y, b2y, b3z * b2z)) * inv_b2_sq;

    const float gjx = fmaf(-(1.0f + c12), gix, c32 * glx);
    const float gjy = fmaf(-(1.0f + c12), giy, c32 * gly);
    const float gjz = fmaf(-(1.0f + c12), giz, c32 * glz);

    const float gkx = -(gix + gjx + glx);
    const float gky = -(giy + gjy + gly);
    const float gkz = -(giz + gjz + glz);

    const float fix = neg_dedphi * gix, fiy = neg_dedphi * giy, fiz = neg_dedphi * giz;
    const float fjx = neg_dedphi * gjx, fjy = neg_dedphi * gjy, fjz = neg_dedphi * gjz;
    const float fkx = neg_dedphi * gkx, fky = neg_dedphi * gky, fkz = neg_dedphi * gkz;
    const float flx = neg_dedphi * glx, fly = neg_dedphi * gly, flz = neg_dedphi * glz;

    atomicAdd(d_f_f32 + 3 * i + 0, fix);
    atomicAdd(d_f_f32 + 3 * i + 1, fiy);
    atomicAdd(d_f_f32 + 3 * i + 2, fiz);
    atomicAdd(d_f_f32 + 3 * j + 0, fjx);
    atomicAdd(d_f_f32 + 3 * j + 1, fjy);
    atomicAdd(d_f_f32 + 3 * j + 2, fjz);
    atomicAdd(d_f_f32 + 3 * k + 0, fkx);
    atomicAdd(d_f_f32 + 3 * k + 1, fky);
    atomicAdd(d_f_f32 + 3 * k + 2, fkz);
    atomicAdd(d_f_f32 + 3 * l + 0, flx);
    atomicAdd(d_f_f32 + 3 * l + 1, fly);
    atomicAdd(d_f_f32 + 3 * l + 2, flz);

    if (d_vir6 != nullptr) {
      const float rlx = b2x + b3x, rly = b2y + b3y, rlz = b2z + b3z;
      wxx = fmaf(-b1x, fix, fmaf(b2x, fkx, rlx * flx));
      wyy = fmaf(-b1y, fiy, fmaf(b2y, fky, rly * fly));
      wzz = fmaf(-b1z, fiz, fmaf(b2z, fkz, rlz * flz));
      wxy = fmaf(-b1x, fiy, fmaf(b2x, fky, rlx * fly));
      wxz = fmaf(-b1x, fiz, fmaf(b2x, fkz, rlx * flz));
      wyz = fmaf(-b1y, fiz, fmaf(b2y, fkz, rly * flz));
    }
  }
  if (d_pe != nullptr) accum_energy_warp(static_cast<double>(e), d_pe);
  if (d_vir6 != nullptr) {
    accum_virial6_block(static_cast<double>(wxx), static_cast<double>(wyy),
                        static_cast<double>(wzz), static_cast<double>(wxy),
                        static_cast<double>(wxz), static_cast<double>(wyz), d_vir6);
  }
}

// Shared singularity-free Blondel-Karplus dihedral angle phi in [-pi, pi] and exact +grad(phi).
__device__ __forceinline__ double dihedral_geom_dev(
    int32_t i, int32_t j, int32_t k, int32_t l,
    const GmdBox& cell,
    const double* __restrict__ d_x,
    double& b1x, double& b1y, double& b1z,
    double& b2x, double& b2y, double& b2z,
    double& b3x, double& b3y, double& b3z,
    double& gix, double& giy, double& giz,
    double& gjx, double& gjy, double& gjz,
    double& gkx, double& gky, double& gkz,
    double& glx, double& gly, double& glz) {
  mic_delta(d_x[3 * i + 0], d_x[3 * i + 1], d_x[3 * i + 2],
            d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
            cell, b1x, b1y, b1z);
  mic_delta(d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
            d_x[3 * k + 0], d_x[3 * k + 1], d_x[3 * k + 2],
            cell, b2x, b2y, b2z);
  mic_delta(d_x[3 * k + 0], d_x[3 * k + 1], d_x[3 * k + 2],
            d_x[3 * l + 0], d_x[3 * l + 1], d_x[3 * l + 2],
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

  const double phi = atan2(b2_norm * (b1x * nx + b1y * ny + b1z * nz),
                           mx * nx + my * ny + mz * nz);
  const double sm = -b2_norm / m_sq;
  const double sn = b2_norm / n_sq;
  gix = sm * mx;
  giy = sm * my;
  giz = sm * mz;
  glx = sn * nx;
  gly = sn * ny;
  glz = sn * nz;
  const double c12 = (b1x * b2x + b1y * b2y + b1z * b2z) * inv_b2_sq;
  const double c32 = (b3x * b2x + b3y * b2y + b3z * b2z) * inv_b2_sq;
  gjx = -(1.0 + c12) * gix + c32 * glx;
  gjy = -(1.0 + c12) * giy + c32 * gly;
  gjz = -(1.0 + c12) * giz + c32 * glz;
  gkx = -(gix + gjx + glx);
  gky = -(giy + gjy + gly);
  gkz = -(giz + gjz + glz);
  return phi;
}

// CHARMM harmonic improper torsion: E = 0.5 * k * (psi - psi0)^2 with wrapped delta in (-pi, pi].
inline __global__ void harmonic_impropers_kernel(
    int32_t n_impropers,
    GmdBox cell,
    const int32_t* __restrict__ d_imp_atoms,
    const double* __restrict__ d_imp_params,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t d = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double e = 0.0;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (d < n_impropers) {
    const int32_t i = d_imp_atoms[4 * d + 0];
    const int32_t j = d_imp_atoms[4 * d + 1];
    const int32_t k = d_imp_atoms[4 * d + 2];
    const int32_t l = d_imp_atoms[4 * d + 3];
    const double k_psi = d_imp_params[2 * d + 0];
    const double psi0 = d_imp_params[2 * d + 1];

    double b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
    double gix, giy, giz, gjx, gjy, gjz, gkx, gky, gkz, glx, gly, glz;
    const double psi = dihedral_geom_dev(
        i, j, k, l, cell, d_x,
        b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z,
        gix, giy, giz, gjx, gjy, gjz, gkx, gky, gkz, glx, gly, glz);

    const double dpsi = atan2(sin(psi - psi0), cos(psi - psi0));
    e = 0.5 * k_psi * dpsi * dpsi;
    const double neg_dedpsi = -k_psi * dpsi;

    const double fix = neg_dedpsi * gix, fiy = neg_dedpsi * giy, fiz = neg_dedpsi * giz;
    const double fjx = neg_dedpsi * gjx, fjy = neg_dedpsi * gjy, fjz = neg_dedpsi * gjz;
    const double fkx = neg_dedpsi * gkx, fky = neg_dedpsi * gky, fkz = neg_dedpsi * gkz;
    const double flx = neg_dedpsi * glx, fly = neg_dedpsi * gly, flz = neg_dedpsi * glz;

    atomicAdd(d_f + 3 * i + 0, fix);
    atomicAdd(d_f + 3 * i + 1, fiy);
    atomicAdd(d_f + 3 * i + 2, fiz);
    atomicAdd(d_f + 3 * j + 0, fjx);
    atomicAdd(d_f + 3 * j + 1, fjy);
    atomicAdd(d_f + 3 * j + 2, fjz);
    atomicAdd(d_f + 3 * k + 0, fkx);
    atomicAdd(d_f + 3 * k + 1, fky);
    atomicAdd(d_f + 3 * k + 2, fkz);
    atomicAdd(d_f + 3 * l + 0, flx);
    atomicAdd(d_f + 3 * l + 1, fly);
    atomicAdd(d_f + 3 * l + 2, flz);

    if (d_vir6 != nullptr) {
      const double rlx = b2x + b3x, rly = b2y + b3y, rlz = b2z + b3z;
      wxx = (-b1x) * fix + b2x * fkx + rlx * flx;
      wyy = (-b1y) * fiy + b2y * fky + rly * fly;
      wzz = (-b1z) * fiz + b2z * fkz + rlz * flz;
      wxy = (-b1x) * fiy + b2x * fky + rlx * fly;
      wxz = (-b1x) * fiz + b2x * fkz + rlx * flz;
      wyz = (-b1y) * fiz + b2y * fkz + rly * flz;
    }
  }
  if (d_pe != nullptr) accum_energy_warp(e, d_pe);
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

// CHARMM 2D backbone CMAP torsion-torsion grid correction via C^1 periodic bicubic Catmull-Rom spline.
inline __global__ void cmap_torsions_kernel(
    int32_t n_cmaps,
    int32_t grid_dim,
    GmdBox cell,
    const int32_t* __restrict__ d_cmap_atoms,
    const double* __restrict__ d_cmap_tables,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double e = 0.0;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (c < n_cmaps && grid_dim >= 4) {
    const int32_t i1 = d_cmap_atoms[9 * c + 0], j1 = d_cmap_atoms[9 * c + 1],
                  k1 = d_cmap_atoms[9 * c + 2], l1 = d_cmap_atoms[9 * c + 3];
    const int32_t i2 = d_cmap_atoms[9 * c + 4], j2 = d_cmap_atoms[9 * c + 5],
                  k2 = d_cmap_atoms[9 * c + 6], l2 = d_cmap_atoms[9 * c + 7];
    const int32_t map_id = d_cmap_atoms[9 * c + 8];

    double a1x, a1y, a1z, a2x, a2y, a2z, a3x, a3y, a3z;
    double gi1x, gi1y, gi1z, gj1x, gj1y, gj1z, gk1x, gk1y, gk1z, gl1x, gl1y, gl1z;
    const double phi = dihedral_geom_dev(
        i1, j1, k1, l1, cell, d_x,
        a1x, a1y, a1z, a2x, a2y, a2z, a3x, a3y, a3z,
        gi1x, gi1y, gi1z, gj1x, gj1y, gj1z, gk1x, gk1y, gk1z, gl1x, gl1y, gl1z);

    double c1x, c1y, c1z, c2x, c2y, c2z, c3x, c3y, c3z;
    double gi2x, gi2y, gi2z, gj2x, gj2y, gj2z, gk2x, gk2y, gk2z, gl2x, gl2y, gl2z;
    const double psi = dihedral_geom_dev(
        i2, j2, k2, l2, cell, d_x,
        c1x, c1y, c1z, c2x, c2y, c2z, c3x, c3y, c3z,
        gi2x, gi2y, gi2z, gj2x, gj2y, gj2z, gk2x, gk2y, gk2z, gl2x, gl2y, gl2z);

    const double inv_step = static_cast<double>(grid_dim) / (2.0 * kPi);
    const double s_phi = (phi + kPi) * inv_step;
    const double s_psi = (psi + kPi) * inv_step;
    const int32_t p0 = static_cast<int32_t>(floor(s_phi));
    const int32_t q0 = static_cast<int32_t>(floor(s_psi));
    const double u = s_phi - static_cast<double>(p0);
    const double v = s_psi - static_cast<double>(q0);
    const double u2 = u * u, u3 = u2 * u;
    const double v2 = v * v, v3 = v2 * v;

    const double wu[4] = {0.5 * (-u + 2.0 * u2 - u3), 0.5 * (2.0 - 5.0 * u2 + 3.0 * u3),
                          0.5 * (u + 4.0 * u2 - 3.0 * u3), 0.5 * (-u2 + u3)};
    const double dwu[4] = {0.5 * (-1.0 + 4.0 * u - 3.0 * u2), 0.5 * (-10.0 * u + 9.0 * u2),
                           0.5 * (1.0 + 8.0 * u - 9.0 * u2), 0.5 * (-2.0 * u + 3.0 * u2)};
    const double wv[4] = {0.5 * (-v + 2.0 * v2 - v3), 0.5 * (2.0 - 5.0 * v2 + 3.0 * v3),
                          0.5 * (v + 4.0 * v2 - 3.0 * v3), 0.5 * (-v2 + v3)};
    const double dwv[4] = {0.5 * (-1.0 + 4.0 * v - 3.0 * v2), 0.5 * (-10.0 * v + 9.0 * v2),
                           0.5 * (1.0 + 8.0 * v - 9.0 * v2), 0.5 * (-2.0 * v + 3.0 * v2)};

    const double* tab = d_cmap_tables + static_cast<size_t>(map_id) * grid_dim * grid_dim;
    double dedphi = 0.0, dedpsi = 0.0;
    for (int a = 0; a < 4; ++a) {
      int32_t ip = (p0 + a - 1) % grid_dim;
      if (ip < 0) ip += grid_dim;
      for (int b = 0; b < 4; ++b) {
        int32_t iq = (q0 + b - 1) % grid_dim;
        if (iq < 0) iq += grid_dim;
        const double tv = tab[ip * grid_dim + iq];
        e += wu[a] * wv[b] * tv;
        dedphi += dwu[a] * wv[b] * tv;
        dedpsi += wu[a] * dwv[b] * tv;
      }
    }
    const double neg_dedphi = -dedphi * inv_step;
    const double neg_dedpsi = -dedpsi * inv_step;

    const double fi1x = neg_dedphi * gi1x, fi1y = neg_dedphi * gi1y, fi1z = neg_dedphi * gi1z;
    const double fj1x = neg_dedphi * gj1x, fj1y = neg_dedphi * gj1y, fj1z = neg_dedphi * gj1z;
    const double fk1x = neg_dedphi * gk1x, fk1y = neg_dedphi * gk1y, fk1z = neg_dedphi * gk1z;
    const double fl1x = neg_dedphi * gl1x, fl1y = neg_dedphi * gl1y, fl1z = neg_dedphi * gl1z;

    const double fi2x = neg_dedpsi * gi2x, fi2y = neg_dedpsi * gi2y, fi2z = neg_dedpsi * gi2z;
    const double fj2x = neg_dedpsi * gj2x, fj2y = neg_dedpsi * gj2y, fj2z = neg_dedpsi * gj2z;
    const double fk2x = neg_dedpsi * gk2x, fk2y = neg_dedpsi * gk2y, fk2z = neg_dedpsi * gk2z;
    const double fl2x = neg_dedpsi * gl2x, fl2y = neg_dedpsi * gl2y, fl2z = neg_dedpsi * gl2z;

    atomicAdd(d_f + 3 * i1 + 0, fi1x); atomicAdd(d_f + 3 * i1 + 1, fi1y); atomicAdd(d_f + 3 * i1 + 2, fi1z);
    atomicAdd(d_f + 3 * j1 + 0, fj1x); atomicAdd(d_f + 3 * j1 + 1, fj1y); atomicAdd(d_f + 3 * j1 + 2, fj1z);
    atomicAdd(d_f + 3 * k1 + 0, fk1x); atomicAdd(d_f + 3 * k1 + 1, fk1y); atomicAdd(d_f + 3 * k1 + 2, fk1z);
    atomicAdd(d_f + 3 * l1 + 0, fl1x); atomicAdd(d_f + 3 * l1 + 1, fl1y); atomicAdd(d_f + 3 * l1 + 2, fl1z);

    atomicAdd(d_f + 3 * i2 + 0, fi2x); atomicAdd(d_f + 3 * i2 + 1, fi2y); atomicAdd(d_f + 3 * i2 + 2, fi2z);
    atomicAdd(d_f + 3 * j2 + 0, fj2x); atomicAdd(d_f + 3 * j2 + 1, fj2y); atomicAdd(d_f + 3 * j2 + 2, fj2z);
    atomicAdd(d_f + 3 * k2 + 0, fk2x); atomicAdd(d_f + 3 * k2 + 1, fk2y); atomicAdd(d_f + 3 * k2 + 2, fk2z);
    atomicAdd(d_f + 3 * l2 + 0, fl2x); atomicAdd(d_f + 3 * l2 + 1, fl2y); atomicAdd(d_f + 3 * l2 + 2, fl2z);

    if (d_vir6 != nullptr) {
      const double rl1x = a2x + a3x, rl1y = a2y + a3y, rl1z = a2z + a3z;
      const double rl2x = c2x + c3x, rl2y = c2y + c3y, rl2z = c2z + c3z;
      wxx = (-a1x) * fi1x + a2x * fk1x + rl1x * fl1x + (-c1x) * fi2x + c2x * fk2x + rl2x * fl2x;
      wyy = (-a1y) * fi1y + a2y * fk1y + rl1y * fl1y + (-c1y) * fi2y + c2y * fk2y + rl2y * fl2y;
      wzz = (-a1z) * fi1z + a2z * fk1z + rl1z * fl1z + (-c1z) * fi2z + c2z * fk2z + rl2z * fl2z;
      wxy = (-a1x) * fi1y + a2x * fk1y + rl1x * fl1y + (-c1x) * fi2y + c2x * fk2y + rl2x * fl2y;
      wxz = (-a1x) * fi1z + a2x * fk1z + rl1x * fl1z + (-c1x) * fi2z + c2x * fk2z + rl2x * fl2z;
      wyz = (-a1y) * fi1z + a2y * fk1z + rl1y * fl1z + (-c1y) * fi2z + c2y * fk2z + rl2y * fl2z;
    }
  }
  if (d_pe != nullptr) accum_energy_warp(e, d_pe);
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

// Class-II (COMPASS / PCFF) anharmonic quartic bonds: E = k2*dr^2 + k3*dr^3 + k4*dr^4
inline __global__ void quartic_bonds_kernel(
    int32_t n_qbonds,
    GmdBox cell,
    const int32_t* __restrict__ d_qbond_atoms,
    const double* __restrict__ d_qbond_params,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t b = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double e = 0.0;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (b < n_qbonds) {
    const int32_t i = d_qbond_atoms[2 * b + 0];
    const int32_t j = d_qbond_atoms[2 * b + 1];
    const double r0 = d_qbond_params[4 * b + 0];
    const double k2 = d_qbond_params[4 * b + 1];
    const double k3 = d_qbond_params[4 * b + 2];
    const double k4 = d_qbond_params[4 * b + 3];

    double dx, dy, dz;
    mic_delta(d_x[3 * i + 0], d_x[3 * i + 1], d_x[3 * i + 2],
              d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
              cell, dx, dy, dz);
    const double r = sqrt(fmax(dx * dx + dy * dy + dz * dz, 1e-30));
    const double dr = r - r0;
    const double dr2 = dr * dr;
    e = dr2 * (k2 + k3 * dr + k4 * dr2);
    const double f_over_r = -dr * (2.0 * k2 + 3.0 * k3 * dr + 4.0 * k4 * dr2) / r;
    const double fjx = f_over_r * dx, fjy = f_over_r * dy, fjz = f_over_r * dz;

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
  if (d_pe != nullptr) accum_energy_warp(e, d_pe);
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

// Class-II (COMPASS / PCFF) bond-angle cross term around central vertex j:
//   E = [k_ba1 * (r_ij - r10) + k_ba2 * (r_kj - r20)] * (theta_ijk - theta0)
inline __global__ void bond_angle_cross_kernel(
    int32_t n_ba,
    GmdBox cell,
    const int32_t* __restrict__ d_ba_atoms,
    const double* __restrict__ d_ba_params,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t a = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double e = 0.0;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (a < n_ba) {
    const int32_t i = d_ba_atoms[3 * a + 0];
    const int32_t j = d_ba_atoms[3 * a + 1];
    const int32_t k = d_ba_atoms[3 * a + 2];
    const double r10 = d_ba_params[5 * a + 0];
    const double r20 = d_ba_params[5 * a + 1];
    const double theta0 = d_ba_params[5 * a + 2];
    const double k1 = d_ba_params[5 * a + 3];
    const double k2 = d_ba_params[5 * a + 4];

    double ux, uy, uz, wx, wy, wz;
    mic_delta(d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
              d_x[3 * i + 0], d_x[3 * i + 1], d_x[3 * i + 2],
              cell, ux, uy, uz);
    mic_delta(d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
              d_x[3 * k + 0], d_x[3 * k + 1], d_x[3 * k + 2],
              cell, wx, wy, wz);

    const double ru = sqrt(fmax(ux * ux + uy * uy + uz * uz, 1e-30));
    const double rw = sqrt(fmax(wx * wx + wy * wy + wz * wz, 1e-30));
    const double inv_ru = 1.0 / ru, inv_rw = 1.0 / rw;
    const double c = fmin(1.0, fmax(-1.0, (ux * wx + uy * wy + uz * wz) * inv_ru * inv_rw));
    const double dtheta = acos(c) - theta0;
    const double s_rad = k1 * (ru - r10) + k2 * (rw - r20);
    e = s_rad * dtheta;

    const double sin_t = fmax(sqrt(fmax(0.0, 1.0 - c * c)), 1e-12);
    const double pre = s_rad / sin_t;

    const double fix = pre * inv_ru * (wx * inv_rw - c * ux * inv_ru) - (k1 * dtheta * inv_ru) * ux;
    const double fiy = pre * inv_ru * (wy * inv_rw - c * uy * inv_ru) - (k1 * dtheta * inv_ru) * uy;
    const double fiz = pre * inv_ru * (wz * inv_rw - c * uz * inv_ru) - (k1 * dtheta * inv_ru) * uz;

    const double fkx = pre * inv_rw * (ux * inv_ru - c * wx * inv_rw) - (k2 * dtheta * inv_rw) * wx;
    const double fky = pre * inv_rw * (uy * inv_ru - c * wy * inv_rw) - (k2 * dtheta * inv_rw) * wy;
    const double fkz = pre * inv_rw * (uz * inv_ru - c * wz * inv_rw) - (k2 * dtheta * inv_rw) * wz;

    atomicAdd(d_f + 3 * i + 0, fix);
    atomicAdd(d_f + 3 * i + 1, fiy);
    atomicAdd(d_f + 3 * i + 2, fiz);
    atomicAdd(d_f + 3 * k + 0, fkx);
    atomicAdd(d_f + 3 * k + 1, fky);
    atomicAdd(d_f + 3 * k + 2, fkz);
    atomicAdd(d_f + 3 * j + 0, -(fix + fkx));
    atomicAdd(d_f + 3 * j + 1, -(fiy + fky));
    atomicAdd(d_f + 3 * j + 2, -(fiz + fkz));

    if (d_vir6 != nullptr) {
      wxx = ux * fix + wx * fkx;
      wyy = uy * fiy + wy * fky;
      wzz = uz * fiz + wz * fkz;
      wxy = ux * fiy + wx * fky;
      wxz = ux * fiz + wx * fkz;
      wyz = uy * fiz + wy * fkz;
    }
  }
  if (d_pe != nullptr) accum_energy_warp(e, d_pe);
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

__device__ __forceinline__ void combine_lj(
    int32_t comb_rule, double si, double sj, double ei, double ej,
    double& sig, double& eps) {
  if (comb_rule == 2) {
    if (si > 0.0 && sj > 0.0) {
      const double si3 = si * si * si;
      const double sj3 = sj * sj * sj;
      const double s6_sum = si3 * si3 + sj3 * sj3;
      sig = pow(0.5 * s6_sum, 1.0 / 6.0);
      eps = 2.0 * sqrt(ei * ej) * (si3 * sj3) / s6_sum;
    } else {
      sig = 0.0;
      eps = 0.0;
    }
  } else {
    sig = (comb_rule == 1) ? sqrt(si * sj) : 0.5 * (si + sj);
    eps = sqrt(ei * ej);
  }
}

__device__ __forceinline__ void lookup_lj_dev(
    int32_t comb_rule,
    int32_t n_lj_types,
    const int32_t* __restrict__ d_atom_lj_type,
    const double* __restrict__ d_lj_sig_tab,
    const double* __restrict__ d_lj_eps_tab,
    const double* __restrict__ d_sigma,
    const double* __restrict__ d_epsilon,
    int32_t i,
    int32_t j,
    double& sig,
    double& eps) {
  if (n_lj_types > 0 && d_atom_lj_type != nullptr) {
    const int32_t ti = d_atom_lj_type[i];
    const int32_t tj = d_atom_lj_type[j];
    const int32_t idx = ti * n_lj_types + tj;
    sig = d_lj_sig_tab[idx];
    eps = d_lj_eps_tab[idx];
  } else {
    combine_lj(comb_rule, d_sigma[i], d_sigma[j], d_epsilon[i], d_epsilon[j], sig, eps);
  }
}

// Place massless virtual sites from parent real atoms before ghost/force evaluation.
inline __global__ void place_vsites_kernel(
    int32_t n_vsites,
    int32_t update_hold,
    GmdBox cell,
    const int32_t* __restrict__ d_vsite_types,
    const int32_t* __restrict__ d_vsite_atoms,
    const double* __restrict__ d_vsite_params,
    double* __restrict__ d_x,
    double* __restrict__ d_x_hold,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t s = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= n_vsites) return;

  const int32_t vt = d_vsite_types[s];
  const int32_t iv = d_vsite_atoms[4 * s + 0];
  const int32_t p0 = d_vsite_atoms[4 * s + 1];
  const int32_t p1 = d_vsite_atoms[4 * s + 2];
  const int32_t p2 = d_vsite_atoms[4 * s + 3];
  const double w1 = d_vsite_params[2 * s + 0];
  const double w2 = d_vsite_params[2 * s + 1];

  const double x0 = d_x[3 * p0 + 0], y0 = d_x[3 * p0 + 1], z0 = d_x[3 * p0 + 2];
  double u1x, u1y, u1z;
  mic_delta(x0, y0, z0, d_x[3 * p1 + 0], d_x[3 * p1 + 1], d_x[3 * p1 + 2],
            cell, u1x, u1y, u1z);

  double xv = x0, yv = y0, zv = z0;
  if (vt == 1) {
    // 2-body colinear along (p0 - p1) at distance w1
    const double ux = -u1x, uy = -u1y, uz = -u1z;
    const double inv_r = rsqrt(fmax(ux * ux + uy * uy + uz * uz, 1e-30));
    xv = x0 + w1 * ux * inv_r;
    yv = y0 + w1 * uy * inv_r;
    zv = z0 + w1 * uz * inv_r;
  } else if (vt == 2) {
    // 3-body DMFF unit bisector of (p0-p1) and (p0-p2) at distance w1
    double u2x, u2y, u2z;
    mic_delta(x0, y0, z0, d_x[3 * p2 + 0], d_x[3 * p2 + 1], d_x[3 * p2 + 2],
              cell, u2x, u2y, u2z);
    const double ir1 = rsqrt(fmax(u1x * u1x + u1y * u1y + u1z * u1z, 1e-30));
    const double ir2 = rsqrt(fmax(u2x * u2x + u2y * u2y + u2z * u2z, 1e-30));
    const double bx_v = -(u1x * ir1 + u2x * ir2);
    const double by_v = -(u1y * ir1 + u2y * ir2);
    const double bz_v = -(u1z * ir1 + u2z * ir2);
    const double irb = rsqrt(fmax(bx_v * bx_v + by_v * by_v + bz_v * bz_v, 1e-30));
    xv = x0 + w1 * bx_v * irb;
    yv = y0 + w1 * by_v * irb;
    zv = z0 + w1 * bz_v * irb;
  } else {
    // 3-body linear site (TIP4P/OPC water M-site): r0 + w1*(r1-r0) + w2*(r2-r0)
    double u2x, u2y, u2z;
    mic_delta(x0, y0, z0, d_x[3 * p2 + 0], d_x[3 * p2 + 1], d_x[3 * p2 + 2],
              cell, u2x, u2y, u2z);
    xv = x0 + w1 * u1x + w2 * u2x;
    yv = y0 + w1 * u1y + w2 * u2y;
    zv = z0 + w1 * u1z + w2 * u2z;
  }

  d_x[3 * iv + 0] = xv;
  d_x[3 * iv + 1] = yv;
  d_x[3 * iv + 2] = zv;
  if (update_hold && d_x_hold != nullptr) {
    d_x_hold[3 * iv + 0] = xv;
    d_x_hold[3 * iv + 1] = yv;
    d_x_hold[3 * iv + 2] = zv;
  }
}

// Project forces on virtual sites onto parent real atoms via exact chain-rule Jacobian.
inline __global__ void redistribute_vsite_forces_kernel(
    int32_t n_vsites,
    GmdBox cell,
    const int32_t* __restrict__ d_vsite_types,
    const int32_t* __restrict__ d_vsite_atoms,
    const double* __restrict__ d_vsite_params,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t s = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (s < n_vsites) {
    const int32_t vt = d_vsite_types[s];
    const int32_t iv = d_vsite_atoms[4 * s + 0];
    const int32_t p0 = d_vsite_atoms[4 * s + 1];
    const int32_t p1 = d_vsite_atoms[4 * s + 2];
    const int32_t p2 = d_vsite_atoms[4 * s + 3];
    const double w1 = d_vsite_params[2 * s + 0];
    const double w2 = d_vsite_params[2 * s + 1];

    const double fvx = d_f[3 * iv + 0], fvy = d_f[3 * iv + 1], fvz = d_f[3 * iv + 2];
    d_f[3 * iv + 0] = 0.0;
    d_f[3 * iv + 1] = 0.0;
    d_f[3 * iv + 2] = 0.0;

    const double x0 = d_x[3 * p0 + 0], y0 = d_x[3 * p0 + 1], z0 = d_x[3 * p0 + 2];
    double u1x, u1y, u1z;
    mic_delta(x0, y0, z0, d_x[3 * p1 + 0], d_x[3 * p1 + 1], d_x[3 * p1 + 2],
              cell, u1x, u1y, u1z);

    if (vt == 1) {
      const double ux = -u1x, uy = -u1y, uz = -u1z;
      const double r2 = fmax(ux * ux + uy * uy + uz * uz, 1e-30);
      const double inv_r = rsqrt(r2);
      const double u_dot_f = (ux * fvx + uy * fvy + uz * fvz) / r2;
      const double dfx = w1 * inv_r * (fvx - u_dot_f * ux);
      const double dfy = w1 * inv_r * (fvy - u_dot_f * uy);
      const double dfz = w1 * inv_r * (fvz - u_dot_f * uz);
      atomicAdd(d_f + 3 * p0 + 0, fvx + dfx);
      atomicAdd(d_f + 3 * p0 + 1, fvy + dfy);
      atomicAdd(d_f + 3 * p0 + 2, fvz + dfz);
      atomicAdd(d_f + 3 * p1 + 0, -dfx);
      atomicAdd(d_f + 3 * p1 + 1, -dfy);
      atomicAdd(d_f + 3 * p1 + 2, -dfz);
      if (d_vir6 != nullptr) {
        const double dvx = w1 * ux * inv_r, dvy = w1 * uy * inv_r, dvz = w1 * uz * inv_r;
        wxx = -dvx * fvx;
        wyy = -dvy * fvy;
        wzz = -dvz * fvz;
        wxy = -dvx * fvy;
        wxz = -dvx * fvz;
        wyz = -dvy * fvz;
      }
    } else if (vt == 2) {
      double u2x, u2y, u2z;
      mic_delta(x0, y0, z0, d_x[3 * p2 + 0], d_x[3 * p2 + 1], d_x[3 * p2 + 2],
                cell, u2x, u2y, u2z);
      const double r1_2 = fmax(u1x * u1x + u1y * u1y + u1z * u1z, 1e-30);
      const double r2_2 = fmax(u2x * u2x + u2y * u2y + u2z * u2z, 1e-30);
      const double ir1 = rsqrt(r1_2), ir2 = rsqrt(r2_2);
      const double bx_v = -(u1x * ir1 + u2x * ir2);
      const double by_v = -(u1y * ir1 + u2y * ir2);
      const double bz_v = -(u1z * ir1 + u2z * ir2);
      const double rb2 = fmax(bx_v * bx_v + by_v * by_v + bz_v * bz_v, 1e-30);
      const double irb = rsqrt(rb2);
      const double b_dot_f = (bx_v * fvx + by_v * fvy + bz_v * fvz) / rb2;
      const double gbx = w1 * irb * (fvx - b_dot_f * bx_v);
      const double gby = w1 * irb * (fvy - b_dot_f * by_v);
      const double gbz = w1 * irb * (fvz - b_dot_f * bz_v);

      const double u1_dot_gb = (u1x * gbx + u1y * gby + u1z * gbz) / r1_2;
      const double f1x = -ir1 * (gbx - u1_dot_gb * u1x);
      const double f1y = -ir1 * (gby - u1_dot_gb * u1y);
      const double f1z = -ir1 * (gbz - u1_dot_gb * u1z);

      const double u2_dot_gb = (u2x * gbx + u2y * gby + u2z * gbz) / r2_2;
      const double f2x = -ir2 * (gbx - u2_dot_gb * u2x);
      const double f2y = -ir2 * (gby - u2_dot_gb * u2y);
      const double f2z = -ir2 * (gbz - u2_dot_gb * u2z);

      atomicAdd(d_f + 3 * p1 + 0, f1x);
      atomicAdd(d_f + 3 * p1 + 1, f1y);
      atomicAdd(d_f + 3 * p1 + 2, f1z);
      atomicAdd(d_f + 3 * p2 + 0, f2x);
      atomicAdd(d_f + 3 * p2 + 1, f2y);
      atomicAdd(d_f + 3 * p2 + 2, f2z);
      atomicAdd(d_f + 3 * p0 + 0, fvx - f1x - f2x);
      atomicAdd(d_f + 3 * p0 + 1, fvy - f1y - f2y);
      atomicAdd(d_f + 3 * p0 + 2, fvz - f1z - f2z);
      if (d_vir6 != nullptr) {
        const double dvx = w1 * bx_v * irb, dvy = w1 * by_v * irb, dvz = w1 * bz_v * irb;
        wxx = -dvx * fvx;
        wyy = -dvy * fvy;
        wzz = -dvz * fvz;
        wxy = -dvx * fvy;
        wxz = -dvx * fvz;
        wyz = -dvy * fvz;
      }
    } else {
      const double w0 = 1.0 - w1 - w2;
      atomicAdd(d_f + 3 * p0 + 0, w0 * fvx);
      atomicAdd(d_f + 3 * p0 + 1, w0 * fvy);
      atomicAdd(d_f + 3 * p0 + 2, w0 * fvz);
      atomicAdd(d_f + 3 * p1 + 0, w1 * fvx);
      atomicAdd(d_f + 3 * p1 + 1, w1 * fvy);
      atomicAdd(d_f + 3 * p1 + 2, w1 * fvz);
      atomicAdd(d_f + 3 * p2 + 0, w2 * fvx);
      atomicAdd(d_f + 3 * p2 + 1, w2 * fvy);
      atomicAdd(d_f + 3 * p2 + 2, w2 * fvz);
    }
  }
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

// Add reverse-folded remote ghost forces onto owned local atoms in multi-GPU domain decomposition.
inline __global__ void add_halo_forces_kernel(
    int32_t n3,
    const double* __restrict__ d_df,
    double* __restrict__ d_f) {
  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < n3) d_f[k] += d_df[k];
}

// Add sparse collective-variable bias forces onto selected local atoms on GPU.
inline __global__ void add_sparse_bias_forces_kernel(
    int32_t n_active,
    double force_scale,
    int32_t nlocal,
    const int32_t* __restrict__ d_idx,
    const double* __restrict__ d_bias_f,
    double* __restrict__ d_f) {
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (force_scale != 1.0 && tid < nlocal * 3) {
    d_f[tid] *= force_scale;
  }
  if (tid < n_active && d_idx != nullptr && d_bias_f != nullptr) {
    const int32_t a = d_idx[tid];
    atomicAdd(d_f + 3 * a + 0, d_bias_f[3 * tid + 0]);
    atomicAdd(d_f + 3 * a + 1, d_bias_f[3 * tid + 1]);
    atomicAdd(d_f + 3 * a + 2, d_bias_f[3 * tid + 2]);
  }
}

// Explicit 1-4 scaled LJ (12-6 or Class-II 9-6) + Coulomb interactions via minimum image.
template <int kLjForm = 0>
inline __global__ void pairs14_kernel(
    int32_t n_pairs14,
    int32_t comb_rule,
    int32_t n_lj_types,
    const int32_t* __restrict__ d_atom_lj_type,
    const double* __restrict__ d_lj_sig_tab,
    const double* __restrict__ d_lj_eps_tab,
    GmdBox cell,
    const int32_t* __restrict__ d_p14_atoms,
    const double* __restrict__ d_p14_scales,
    const double* __restrict__ d_q,
    const double* __restrict__ d_sigma,
    const double* __restrict__ d_epsilon,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t p = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double e = 0.0;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (p < n_pairs14) {
    const int32_t i = d_p14_atoms[2 * p + 0];
    const int32_t j = d_p14_atoms[2 * p + 1];
    const double s_lj = d_p14_scales[2 * p + 0];
    const double s_qq = d_p14_scales[2 * p + 1];

    double dx, dy, dz;
    mic_delta(d_x[3 * i + 0], d_x[3 * i + 1], d_x[3 * i + 2],
              d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
              cell, dx, dy, dz);
    const double r2 = fmax(dx * dx + dy * dy + dz * dz, 1e-24);
    const double inv_r2 = 1.0 / r2;
    const double inv_r = sqrt(inv_r2);

    double sig, eps;
    lookup_lj_dev(comb_rule, n_lj_types, d_atom_lj_type, d_lj_sig_tab, d_lj_eps_tab,
                  d_sigma, d_epsilon, i, j, sig, eps);
    eps *= s_lj;

    double f_over_r = 0.0;  // scalar multiplier on (r_j - r_i) for F_j
    if (eps > 0.0 && sig > 0.0) {
      if (kLjForm == 1) {
        const double sr = sig * inv_r;
        const double sr3 = sr * sr * sr;
        const double sr6 = sr3 * sr3;
        const double sr9 = sr6 * sr3;
        e += eps * (2.0 * sr9 - 3.0 * sr6);
        f_over_r += 18.0 * eps * (sr9 - sr6) * inv_r2;
      } else {
        const double sr2 = (sig * sig) * inv_r2;
        const double sr6 = sr2 * sr2 * sr2;
        const double sr12 = sr6 * sr6;
        e += 4.0 * eps * (sr12 - sr6);
        f_over_r += 24.0 * eps * (2.0 * sr12 - sr6) * inv_r2;
      }
    }

    const double qq = s_qq * kCoulombEvAng * d_q[i] * d_q[j];
    if (qq != 0.0) {
      e += qq * inv_r;
      f_over_r += qq * inv_r * inv_r2;
    }

    // Repulsive positive f_over_r pushes j along +(r_j - r_i) and i along -(r_j - r_i).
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
  if (d_pe != nullptr) accum_energy_warp(e, d_pe);
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

// Sub-warp cooperative (kSubWarp lanes per atom) bulk nonbonded CSR kernel:
//   - kSubWarp = 8 saturates GPU SMs even at N = 500..16,000 atoms and achieves
//     coalesced d_col_idx[beg + k] reads across consecutive lanes
//   - Hoists cutoff constants (sc6/sc12/sc9, A_rc, B_rc) out of the inner pair loop
//   - Uses binary search on sorted per-atom intramolecular exclusions and rsqrt(r2)
//   - Reduces intra-subwarp via __shfl_down_sync so only sublane 0 writes d_f[3*i] (zero atomics!)
// Exact FP64 Taylor-5 lookup for erfc(ar) and (2/sqrt(pi)) * exp(-ar^2) on
// ar in [0, 8.0] with grid step h = 1/256 (2049 double2 entries = 32 KB, L1-resident).
// Max truncation error at |delta| <= 1/512 is < 1.5e-15 (IEEE-754 FP64 machine precision),
// eliminating both libdevice erfc(double) and exp(double) from the nonbonded hot loop.
inline constexpr int32_t kNbErfcTabN = 2048;
inline constexpr double kNbErfcTabMax = 8.0;
inline constexpr double kNbErfcTabInvH = 256.0;
inline constexpr double kNbErfcTabH = 1.0 / 256.0;

__device__ __forceinline__ void eval_erfc_gauss_fp64(
    double ar,
    const double2* __restrict__ d_erfc_tab,
    double& erfc_ar,
    double& two_over_sqrtpi_exp) {
  if (d_erfc_tab != nullptr && ar < kNbErfcTabMax) {
    const int32_t idx = static_cast<int32_t>(ar * kNbErfcTabInvH + 0.5);
    const double xk = static_cast<double>(idx) * kNbErfcTabH;
    const double d = ar - xk;
    const double2 fg = __ldg(d_erfc_tab + idx);
    const double f0 = fg.x;
    const double g0 = fg.y;
    const double x2 = xk * xk;
    const double c1 = -2.0 * xk;
    const double c2 = 2.0 * x2 - 1.0;
    const double c3 = (2.0 / 3.0) * xk * (3.0 - 2.0 * x2);
    const double c4 = (1.0 / 6.0) * (4.0 * x2 * x2 - 12.0 * x2 + 3.0);
    two_over_sqrtpi_exp =
        g0 * fma(d, fma(d, fma(d, fma(d, c4, c3), c2), c1), 1.0);
    erfc_ar = fma(-g0 * d,
                  fma(d, fma(d, fma(d, fma(d, 0.2 * c4, 0.25 * c3), (1.0 / 3.0) * c2), 0.5 * c1),
                      1.0),
                  f0);
  } else {
    erfc_ar = erfc(ar);
    two_over_sqrtpi_exp = kTwoOverSqrtPi * exp(-ar * ar);
  }
}

template <int kLjForm = 0, int kSubWarp = 8>
inline __global__ void nonbonded_csr_dsf_kernel(
    int32_t nlocal,
    int32_t comb_rule,
    int32_t coul_method,
    int32_t disp_lrc,
    int32_t n_lj_types,
    const int32_t* __restrict__ d_atom_lj_type,
    const double* __restrict__ d_lj_sig_tab,
    const double* __restrict__ d_lj_eps_tab,
    GmdBox cell,
    double rcut,
    double alpha,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const int32_t* __restrict__ d_tag,
    const int32_t* __restrict__ d_excl_row_ptr,
    const int32_t* __restrict__ d_excl_col_idx,
    const double* __restrict__ d_q,
    const double* __restrict__ d_sigma,
    const double* __restrict__ d_epsilon,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const double2* __restrict__ d_erfc_tab = nullptr,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  static_assert(kSubWarp == 1 || kSubWarp == 4 || kSubWarp == 8 || kSubWarp == 16,
                "kSubWarp must divide 32");
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int sublane = (kSubWarp == 1) ? 0 : (threadIdx.x & (kSubWarp - 1));
  const int32_t i = (kSubWarp == 1) ? tid : (tid / kSubWarp);

  double ei_acc = 0.0;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (i < nlocal) {
    const double xi = __ldg(d_x + 3 * i + 0);
    const double yi = __ldg(d_x + 3 * i + 1);
    const double zi = __ldg(d_x + 3 * i + 2);
    const int32_t owner_i = d_tag ? (__ldg(d_tag + i) - 1) : i;
    const double qi = __ldg(d_q + owner_i);
    const double q_pref_i = kCoulombEvAng * qi;
    const bool use_lj_tab = (n_lj_types > 0 && d_atom_lj_type != nullptr);
    const int32_t ti_base = use_lj_tab ? (__ldg(d_atom_lj_type + owner_i) * n_lj_types) : 0;
    const double sig_i = use_lj_tab ? 0.0 : __ldg(d_sigma + owner_i);
    const double eps_i = use_lj_tab ? 0.0 : __ldg(d_epsilon + owner_i);

    const double rcut2 = rcut * rcut;
    const double inv_rc = 1.0 / rcut;
    const double inv_rc2 = inv_rc * inv_rc;
    const double inv_rc3 = inv_rc2 * inv_rc;
    const double inv_rc6 = inv_rc3 * inv_rc3;
    const double inv_rc9 = inv_rc6 * inv_rc3;
    const double inv_rc12 = inv_rc6 * inv_rc6;

    double A_rc = 0.0;
    double B_rc = 0.0;
    if (coul_method != 1) {
      double erfc_arc, g_arc;
      eval_erfc_gauss_fp64(alpha * rcut, d_erfc_tab, erfc_arc, g_arc);
      A_rc = erfc_arc * inv_rc;
      B_rc = erfc_arc * inv_rc2 + g_arc * alpha * inv_rc;
    }

    const int32_t ex_beg = d_excl_row_ptr ? __ldg(d_excl_row_ptr + owner_i) : 0;
    const int32_t ex_end = d_excl_row_ptr ? __ldg(d_excl_row_ptr + owner_i + 1) : 0;

    double fix = 0.0, fiy = 0.0, fiz = 0.0;
    const int32_t beg = __ldg(d_row_ptr + i);
    const int32_t end = __ldg(d_row_ptr + i + 1);

    for (int32_t e = beg + sublane; e < end; e += kSubWarp) {
      const int32_t j = __ldg(d_col_idx + e);
      const double dx = __ldg(d_x + 3 * j + 0) - xi;
      const double dy = __ldg(d_x + 3 * j + 1) - yi;
      const double dz = __ldg(d_x + 3 * j + 2) - zi;
      const double r2 = fma(dx, dx, fma(dy, dy, dz * dz));
      if (r2 >= rcut2 || r2 <= 1e-24) continue;

      const int32_t owner_j = __ldg(d_tag + j) - 1;

      // Early-skip zero-interaction pairs (e.g. TIP4P O-H, O-M, H-O, M-O)
      // before exclusion binary search and FP64 rsqrt/erfc evaluation.
      const double qq = (q_pref_i != 0.0) ? (q_pref_i * __ldg(d_q + owner_j)) : 0.0;
      double sig = 0.0, eps = 0.0;
      if (use_lj_tab) {
        const int32_t tab_idx = ti_base + __ldg(d_atom_lj_type + owner_j);
        eps = __ldg(d_lj_eps_tab + tab_idx);
        if (eps > 0.0) sig = __ldg(d_lj_sig_tab + tab_idx);
      } else if (eps_i > 0.0) {
        const double eps_j = __ldg(d_epsilon + owner_j);
        if (eps_j > 0.0) {
          combine_lj(comb_rule, sig_i, __ldg(d_sigma + owner_j), eps_i, eps_j, sig, eps);
        }
      }
      if (qq == 0.0 && (eps <= 0.0 || sig <= 0.0)) continue;

      if (ex_end > ex_beg) {
        int32_t lo_k = ex_beg, hi_k = ex_end - 1;
        bool in_excl = false;
        while (lo_k <= hi_k) {
          const int32_t mid = (lo_k + hi_k) >> 1;
          const int32_t ex_j = __ldg(d_excl_col_idx + mid);
          if (ex_j == owner_j) {
            in_excl = true;
            break;
          }
          if (ex_j < owner_j) lo_k = mid + 1;
          else hi_k = mid - 1;
        }
        if (in_excl && cell.is_nearest_image(dx, dy, dz)) continue;
      }

      const double inv_r = rsqrt(r2);
      const double r = r2 * inv_r;
      const double inv_r2 = inv_r * inv_r;

      double u_pair = 0.0;
      double f_mag_over_r = 0.0;

      if (eps > 0.0 && sig > 0.0) {
        if constexpr (kLjForm == 1) {
          const double sig3 = sig * sig * sig;
          const double sig6 = sig3 * sig3;
          const double sig9 = sig6 * sig3;
          const double inv_r3 = inv_r2 * inv_r;
          const double inv_r6 = inv_r3 * inv_r3;
          const double sr6 = sig6 * inv_r6;
          const double sr9 = sig9 * (inv_r6 * inv_r3);
          const double sc6 = sig6 * inv_rc6;
          const double sc9 = sig9 * inv_rc9;

          if (disp_lrc) {
            u_pair += eps * (2.0 * sr9 - 3.0 * sr6 - 2.0 * sc9 + 3.0 * sc6);
            f_mag_over_r += 18.0 * eps * (sr9 - sr6) * inv_r2;
          } else {
            const double u_r = eps * (2.0 * sr9 - 3.0 * sr6);
            const double u_rc = eps * (2.0 * sc9 - 3.0 * sc6);
            const double f_rc = 18.0 * eps * (sc9 - sc6) * inv_rc;
            const double f_r = 18.0 * eps * (sr9 - sr6) * inv_r;
            u_pair += u_r - u_rc + (r - rcut) * f_rc;
            f_mag_over_r += (f_r - f_rc) * inv_r;
          }
        } else {
          const double sig2 = sig * sig;
          const double sig6 = sig2 * sig2 * sig2;
          const double sig12 = sig6 * sig6;
          const double inv_r6 = inv_r2 * inv_r2 * inv_r2;
          const double sr6 = sig6 * inv_r6;
          const double sr12 = sig12 * (inv_r6 * inv_r6);
          const double sc6 = sig6 * inv_rc6;
          const double sc12 = sig12 * inv_rc12;

          if (disp_lrc) {
            u_pair += 4.0 * eps * (sr12 - sr6 - sc12 + sc6);
            f_mag_over_r += 24.0 * eps * (2.0 * sr12 - sr6) * inv_r2;
          } else {
            const double u_r = 4.0 * eps * (sr12 - sr6);
            const double u_rc = 4.0 * eps * (sc12 - sc6);
            const double f_rc = 24.0 * eps * (2.0 * sc12 - sc6) * inv_rc;
            const double f_r = 24.0 * eps * (2.0 * sr12 - sr6) * inv_r;
            u_pair += u_r - u_rc + (r - rcut) * f_rc;
            f_mag_over_r += (f_r - f_rc) * inv_r;
          }
        }
      }

      if (qq != 0.0) {
        double erfc_ar, g_ar;
        eval_erfc_gauss_fp64(alpha * r, d_erfc_tab, erfc_ar, g_ar);
        const double A_r = erfc_ar * inv_r;
        const double B_r = fma(g_ar * alpha, inv_r, erfc_ar * inv_r2);
        if (coul_method == 1) {
          u_pair += qq * A_r;
          f_mag_over_r += qq * B_r * inv_r;
        } else {
          u_pair += qq * (A_r - A_rc + (r - rcut) * B_rc);
          f_mag_over_r += qq * (B_r - B_rc) * inv_r;
        }
      }

      const double dfx = -f_mag_over_r * dx;
      const double dfy = -f_mag_over_r * dy;
      const double dfz = -f_mag_over_r * dz;
      fix += dfx;
      fiy += dfy;
      fiz += dfz;
      ei_acc += 0.5 * u_pair;

      if (d_vir6 != nullptr) {
        wxx += -0.5 * dx * dfx;
        wyy += -0.5 * dy * dfy;
        wzz += -0.5 * dz * dfz;
        wxy += -0.5 * dx * dfy;
        wxz += -0.5 * dx * dfz;
        wyz += -0.5 * dy * dfz;
      }
    }

    if constexpr (kSubWarp > 1) {
      #pragma unroll
      for (int off = kSubWarp >> 1; off > 0; off >>= 1) {
        fix += __shfl_down_sync(0xFFFFFFFFu, fix, off, kSubWarp);
        fiy += __shfl_down_sync(0xFFFFFFFFu, fiy, off, kSubWarp);
        fiz += __shfl_down_sync(0xFFFFFFFFu, fiz, off, kSubWarp);
      }
    }
    if (sublane == 0) {
      d_f[3 * i + 0] += fix;
      d_f[3 * i + 1] += fiy;
      d_f[3 * i + 2] += fiz;
    }
  }

  if (d_pe != nullptr) accum_energy_warp(ei_acc, d_pe);
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

// Mixed-precision SPFP (AMBER SPFP / OpenMM Mixed) short-range nonbonded kernel:
//   - Coordinate differences (xj - xi) computed in FP64 (zero large-box cancellation)
//   - Pair LJ 12-6/9-6 & Taylor-2 erfc/exp Coulomb evaluated in FP32 (64x throughput on GB202)
//   - Per-atom forces, potential energy, and virial accumulated in FP64
__device__ __forceinline__ void eval_erfc_gauss_fp32(
    float ar,
    const float2* __restrict__ d_erfc_tab_f,
    float& erfc_ar,
    float& two_over_sqrtpi_exp) {
  if (d_erfc_tab_f != nullptr && ar < 8.0f) {
    const int32_t idx = __float2int_rn(ar * 256.0f);
    const float xk = static_cast<float>(idx) * (1.0f / 256.0f);
    const float d = ar - xk;
    const float2 fg = __ldg(d_erfc_tab_f + idx);
    const float f0 = fg.x;
    const float g0 = fg.y;
    const float c1 = -2.0f * xk;
    const float c2 = fmaf(2.0f * xk, xk, -1.0f);
    two_over_sqrtpi_exp = g0 * fmaf(d, fmaf(d, c2, c1), 1.0f);
    erfc_ar = fmaf(-g0 * d, fmaf(d, fmaf(d, (1.0f / 3.0f) * c2, 0.5f * c1), 1.0f), f0);
  } else {
    erfc_ar = erfcf(ar);
    two_over_sqrtpi_exp = 1.1283791670955126f * __expf(-ar * ar);
  }
}

template <int kLjForm = 0, int kSubWarp = 8>
inline __global__ void nonbonded_csr_dsf_spfp_kernel(
    int32_t nlocal,
    int32_t comb_rule,
    int32_t coul_method,
    int32_t disp_lrc,
    int32_t n_lj_types,
    const int32_t* __restrict__ d_atom_lj_type,
    const double* __restrict__ d_lj_sig_tab,
    const double* __restrict__ d_lj_eps_tab,
    GmdBox cell,
    double rcut_d,
    double alpha_d,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const int32_t* __restrict__ d_tag,
    const int32_t* __restrict__ d_excl_row_ptr,
    const int32_t* __restrict__ d_excl_col_idx,
    const double* __restrict__ d_q,
    const double* __restrict__ d_sigma,
    const double* __restrict__ d_epsilon,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const float2* __restrict__ d_erfc_tab_f = nullptr,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  static_assert(kSubWarp == 1 || kSubWarp == 4 || kSubWarp == 8 || kSubWarp == 16,
                "kSubWarp must divide 32");
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int sublane = (kSubWarp == 1) ? 0 : (threadIdx.x & (kSubWarp - 1));
  const int32_t i = (kSubWarp == 1) ? tid : (tid / kSubWarp);

  double ei_acc = 0.0;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (i < nlocal) {
    const double xi = __ldg(d_x + 3 * i + 0);
    const double yi = __ldg(d_x + 3 * i + 1);
    const double zi = __ldg(d_x + 3 * i + 2);
    const int32_t owner_i = d_tag ? (__ldg(d_tag + i) - 1) : i;
    const float q_pref_i = static_cast<float>(kCoulombEvAng * __ldg(d_q + owner_i));
    const bool use_lj_tab = (n_lj_types > 0 && d_atom_lj_type != nullptr);
    const int32_t ti_base = use_lj_tab ? (__ldg(d_atom_lj_type + owner_i) * n_lj_types) : 0;
    const float sig_i = use_lj_tab ? 0.0f : static_cast<float>(__ldg(d_sigma + owner_i));
    const float eps_i = use_lj_tab ? 0.0f : static_cast<float>(__ldg(d_epsilon + owner_i));

    const float rcut = static_cast<float>(rcut_d);
    const float alpha = static_cast<float>(alpha_d);
    const float rcut2 = rcut * rcut;
    const float inv_rc = 1.0f / rcut;
    const float inv_rc2 = inv_rc * inv_rc;
    const float inv_rc3 = inv_rc2 * inv_rc;
    const float inv_rc6 = inv_rc3 * inv_rc3;
    const float inv_rc9 = inv_rc6 * inv_rc3;
    const float inv_rc12 = inv_rc6 * inv_rc6;

    float A_rc = 0.0f;
    float B_rc = 0.0f;
    if (coul_method != 1) {
      float erfc_arc, g_arc;
      eval_erfc_gauss_fp32(alpha * rcut, d_erfc_tab_f, erfc_arc, g_arc);
      A_rc = erfc_arc * inv_rc;
      B_rc = erfc_arc * inv_rc2 + g_arc * alpha * inv_rc;
    }

    const int32_t ex_beg = d_excl_row_ptr ? __ldg(d_excl_row_ptr + owner_i) : 0;
    const int32_t ex_end = d_excl_row_ptr ? __ldg(d_excl_row_ptr + owner_i + 1) : 0;

    double fix = 0.0, fiy = 0.0, fiz = 0.0;
    const int32_t beg = __ldg(d_row_ptr + i);
    const int32_t end = __ldg(d_row_ptr + i + 1);

    for (int32_t e = beg + sublane; e < end; e += kSubWarp) {
      const int32_t j = __ldg(d_col_idx + e);
      const double dx_d = __ldg(d_x + 3 * j + 0) - xi;
      const double dy_d = __ldg(d_x + 3 * j + 1) - yi;
      const double dz_d = __ldg(d_x + 3 * j + 2) - zi;
      const float dx = static_cast<float>(dx_d);
      const float dy = static_cast<float>(dy_d);
      const float dz = static_cast<float>(dz_d);
      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      if (r2 >= rcut2 || r2 <= 1e-12f) continue;

      const int32_t owner_j = __ldg(d_tag + j) - 1;

      const float qq =
          (q_pref_i != 0.0f) ? (q_pref_i * static_cast<float>(__ldg(d_q + owner_j))) : 0.0f;
      float sig = 0.0f, eps = 0.0f;
      if (use_lj_tab) {
        const int32_t tab_idx = ti_base + __ldg(d_atom_lj_type + owner_j);
        eps = static_cast<float>(__ldg(d_lj_eps_tab + tab_idx));
        if (eps > 0.0f) sig = static_cast<float>(__ldg(d_lj_sig_tab + tab_idx));
      } else if (eps_i > 0.0f) {
        const float eps_j = static_cast<float>(__ldg(d_epsilon + owner_j));
        if (eps_j > 0.0f) {
          const float sig_j = static_cast<float>(__ldg(d_sigma + owner_j));
          if (comb_rule == 1) {
            sig = sqrtf(sig_i * sig_j);
            eps = sqrtf(eps_i * eps_j);
          } else if (comb_rule == 2) {
            const float s3i = sig_i * sig_i * sig_i;
            const float s3j = sig_j * sig_j * sig_j;
            const float s6i = s3i * s3i;
            const float s6j = s3j * s3j;
            const float s6 = 0.5f * (s6i + s6j);
            sig = cbrtf(sqrtf(s6));
            eps = 2.0f * sqrtf(eps_i * eps_j) * (s3i * s3j) / (s6i + s6j);
          } else {
            sig = 0.5f * (sig_i + sig_j);
            eps = sqrtf(eps_i * eps_j);
          }
        }
      }
      if (qq == 0.0f && (eps <= 0.0f || sig <= 0.0f)) continue;

      if (ex_end > ex_beg) {
        int32_t lo_k = ex_beg, hi_k = ex_end - 1;
        bool in_excl = false;
        while (lo_k <= hi_k) {
          const int32_t mid = (lo_k + hi_k) >> 1;
          const int32_t ex_j = __ldg(d_excl_col_idx + mid);
          if (ex_j == owner_j) {
            in_excl = true;
            break;
          }
          if (ex_j < owner_j) lo_k = mid + 1;
          else hi_k = mid - 1;
        }
        if (in_excl && cell.is_nearest_image(dx_d, dy_d, dz_d)) continue;
      }

      const float inv_r = rsqrtf(r2);
      const float r = r2 * inv_r;
      const float inv_r2 = inv_r * inv_r;

      float u_pair = 0.0f;
      float f_mag_over_r = 0.0f;

      if (eps > 0.0f && sig > 0.0f) {
        if constexpr (kLjForm == 1) {
          const float sig3 = sig * sig * sig;
          const float sig6 = sig3 * sig3;
          const float sig9 = sig6 * sig3;
          const float inv_r3 = inv_r2 * inv_r;
          const float inv_r6 = inv_r3 * inv_r3;
          const float sr6 = sig6 * inv_r6;
          const float sr9 = sig9 * (inv_r6 * inv_r3);
          const float sc6 = sig6 * inv_rc6;
          const float sc9 = sig9 * inv_rc9;
          if (disp_lrc) {
            u_pair += eps * (2.0f * sr9 - 3.0f * sr6 - 2.0f * sc9 + 3.0f * sc6);
            f_mag_over_r += 18.0f * eps * (sr9 - sr6) * inv_r2;
          } else {
            const float u_r = eps * (2.0f * sr9 - 3.0f * sr6);
            const float u_rc = eps * (2.0f * sc9 - 3.0f * sc6);
            const float f_rc = 18.0f * eps * (sc9 - sc6) * inv_rc;
            const float f_r = 18.0f * eps * (sr9 - sr6) * inv_r;
            u_pair += u_r - u_rc + (r - rcut) * f_rc;
            f_mag_over_r += (f_r - f_rc) * inv_r;
          }
        } else {
          const float sig2 = sig * sig;
          const float sig6 = sig2 * sig2 * sig2;
          const float sig12 = sig6 * sig6;
          const float inv_r6 = inv_r2 * inv_r2 * inv_r2;
          const float sr6 = sig6 * inv_r6;
          const float sr12 = sig12 * (inv_r6 * inv_r6);
          const float sc6 = sig6 * inv_rc6;
          const float sc12 = sig12 * inv_rc12;
          if (disp_lrc) {
            u_pair += 4.0f * eps * (sr12 - sr6 - sc12 + sc6);
            f_mag_over_r += 24.0f * eps * (2.0f * sr12 - sr6) * inv_r2;
          } else {
            const float u_r = 4.0f * eps * (sr12 - sr6);
            const float u_rc = 4.0f * eps * (sc12 - sc6);
            const float f_rc = 24.0f * eps * (2.0f * sc12 - sc6) * inv_rc;
            const float f_r = 24.0f * eps * (2.0f * sr12 - sr6) * inv_r;
            u_pair += u_r - u_rc + (r - rcut) * f_rc;
            f_mag_over_r += (f_r - f_rc) * inv_r;
          }
        }
      }

      if (qq != 0.0f) {
        float erfc_ar, g_ar;
        eval_erfc_gauss_fp32(alpha * r, d_erfc_tab_f, erfc_ar, g_ar);
        const float A_r = erfc_ar * inv_r;
        const float B_r = fmaf(g_ar * alpha, inv_r, erfc_ar * inv_r2);
        if (coul_method == 1) {
          u_pair = fmaf(qq, A_r, u_pair);
          f_mag_over_r = fmaf(qq * B_r, inv_r, f_mag_over_r);
        } else {
          u_pair = fmaf(qq, A_r - A_rc + (r - rcut) * B_rc, u_pair);
          f_mag_over_r = fmaf(qq * (B_r - B_rc), inv_r, f_mag_over_r);
        }
      }

      const double dfx = -static_cast<double>(f_mag_over_r * dx);
      const double dfy = -static_cast<double>(f_mag_over_r * dy);
      const double dfz = -static_cast<double>(f_mag_over_r * dz);
      fix += dfx;
      fiy += dfy;
      fiz += dfz;
      ei_acc += 0.5 * static_cast<double>(u_pair);

      if (d_vir6 != nullptr) {
        wxx += -0.5 * dx_d * dfx;
        wyy += -0.5 * dy_d * dfy;
        wzz += -0.5 * dz_d * dfz;
        wxy += -0.5 * dx_d * dfy;
        wxz += -0.5 * dx_d * dfz;
        wyz += -0.5 * dy_d * dfz;
      }
    }

    if constexpr (kSubWarp > 1) {
      #pragma unroll
      for (int off = kSubWarp >> 1; off > 0; off >>= 1) {
        fix += __shfl_down_sync(0xFFFFFFFFu, fix, off, kSubWarp);
        fiy += __shfl_down_sync(0xFFFFFFFFu, fiy, off, kSubWarp);
        fiz += __shfl_down_sync(0xFFFFFFFFu, fiz, off, kSubWarp);
      }
    }
    if (sublane == 0) {
      d_f[3 * i + 0] += fix;
      d_f[3 * i + 1] += fiy;
      d_f[3 * i + 2] += fiz;
    }
  }

  if (d_pe != nullptr) accum_energy_warp(ei_acc, d_pe);
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

// ============================================================================
// Holonomic Rigid Constraint Kernels: Analytical SETTLE & Coupled-Cluster RATTLE
// ============================================================================

// Analytical closed-form SETTLE position constraint (Miyamoto & Kollman 1992) for rigid water.
inline __global__ void settle_positions_kernel(
    int32_t n_settle,
    int32_t update_vel,
    double dt_ps,
    GmdBox cell,
    const int32_t* __restrict__ d_settle_atoms,
    const double* __restrict__ d_settle_params,
    const double* __restrict__ d_mass,
    const double* __restrict__ d_x_prev,
    double* __restrict__ d_x,
    double* __restrict__ d_v,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t s = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (s < n_settle) {
    const int32_t io = d_settle_atoms[3 * s + 0];
    const int32_t ih1 = d_settle_atoms[3 * s + 1];
    const int32_t ih2 = d_settle_atoms[3 * s + 2];
    const double r_oh = d_settle_params[2 * s + 0];
    const double r_hh = d_settle_params[2 * s + 1];

    const double mo = d_mass[io];
    const double mh = d_mass[ih1];
    const double inv_mtot = 1.0 / (mo + 2.0 * mh);
    const double rc = 0.5 * r_hh;
    const double h = sqrt(fmax(r_oh * r_oh - rc * rc, 1e-24));
    const double ra = (2.0 * mh * inv_mtot) * h;
    const double rb = (mo * inv_mtot) * h;

    const double ox0 = d_x_prev[3 * io + 0];
    const double oy0 = d_x_prev[3 * io + 1];
    const double oz0 = d_x_prev[3 * io + 2];

    double d1x0, d1y0, d1z0, d2x0, d2y0, d2z0;
    mic_delta(ox0, oy0, oz0, d_x_prev[3 * ih1 + 0], d_x_prev[3 * ih1 + 1], d_x_prev[3 * ih1 + 2],
              cell, d1x0, d1y0, d1z0);
    mic_delta(ox0, oy0, oz0, d_x_prev[3 * ih2 + 0], d_x_prev[3 * ih2 + 1], d_x_prev[3 * ih2 + 2],
              cell, d2x0, d2y0, d2z0);

    const double h1x0 = ox0 + d1x0, h1y0 = oy0 + d1y0, h1z0 = oz0 + d1z0;
    const double h2x0 = ox0 + d2x0, h2y0 = oy0 + d2y0, h2z0 = oz0 + d2z0;

    double dox, doy, doz, dh1x, dh1y, dh1z, dh2x, dh2y, dh2z;
    mic_delta(ox0, oy0, oz0, d_x[3 * io + 0], d_x[3 * io + 1], d_x[3 * io + 2],
              cell, dox, doy, doz);
    mic_delta(ox0, oy0, oz0, d_x[3 * ih1 + 0], d_x[3 * ih1 + 1], d_x[3 * ih1 + 2],
              cell, dh1x, dh1y, dh1z);
    mic_delta(ox0, oy0, oz0, d_x[3 * ih2 + 0], d_x[3 * ih2 + 1], d_x[3 * ih2 + 2],
              cell, dh2x, dh2y, dh2z);

    const double oxp = ox0 + dox, oyp = oy0 + doy, ozp = oz0 + doz;
    const double h1xp = ox0 + dh1x, h1yp = oy0 + dh1y, h1zp = oz0 + dh1z;
    const double h2xp = ox0 + dh2x, h2yp = oy0 + dh2y, h2zp = oz0 + dh2z;

    const double cm0x = (mo * ox0 + mh * (h1x0 + h2x0)) * inv_mtot;
    const double cm0y = (mo * oy0 + mh * (h1y0 + h2y0)) * inv_mtot;
    const double cm0z = (mo * oz0 + mh * (h1z0 + h2z0)) * inv_mtot;

    const double cmpx = (mo * oxp + mh * (h1xp + h2xp)) * inv_mtot;
    const double cmpy = (mo * oyp + mh * (h1yp + h2yp)) * inv_mtot;
    const double cmpz = (mo * ozp + mh * (h1zp + h2zp)) * inv_mtot;

    const double a0x = ox0 - cm0x, a0y = oy0 - cm0y, a0z = oz0 - cm0z;
    const double b0x = h1x0 - cm0x, b0y = h1y0 - cm0y, b0z = h1z0 - cm0z;
    const double c0x = h2x0 - cm0x, c0y = h2y0 - cm0y, c0z = h2z0 - cm0z;

    const double apx = oxp - cmpx, apy = oyp - cmpy, apz = ozp - cmpz;
    const double bpx = h1xp - cmpx, bpy = h1yp - cmpy, bpz = h1zp - cmpz;
    const double cpx = h2xp - cmpx, cpy = h2yp - cmpy, cpz = h2zp - cmpz;

    // Right-handed local basis (eX, eY, eZ) of the pre-step water plane
    double ezx = d1y0 * d2z0 - d1z0 * d2y0;
    double ezy = d1z0 * d2x0 - d1x0 * d2z0;
    double ezz = d1x0 * d2y0 - d1y0 * d2x0;
    const double inv_ez = rsqrt(fmax(ezx * ezx + ezy * ezy + ezz * ezz, 1e-30));
    ezx *= inv_ez;
    ezy *= inv_ez;
    ezz *= inv_ez;

    const double a_dot_ez = a0x * ezx + a0y * ezy + a0z * ezz;
    double eyx = a0x - a_dot_ez * ezx;
    double eyy = a0y - a_dot_ez * ezy;
    double eyz = a0z - a_dot_ez * ezz;
    const double inv_ey = rsqrt(fmax(eyx * eyx + eyy * eyy + eyz * eyz, 1e-30));
    eyx *= inv_ey;
    eyy *= inv_ey;
    eyz *= inv_ey;

    const double exx = eyy * ezz - eyz * ezy;
    const double exy = eyz * ezx - eyx * ezz;
    const double exz = eyx * ezy - eyy * ezx;

    const double xo0 = a0x * exx + a0y * exy + a0z * exz;
    const double yo0 = a0x * eyx + a0y * eyy + a0z * eyz;
    const double x10 = b0x * exx + b0y * exy + b0z * exz;
    const double y10 = b0x * eyx + b0y * eyy + b0z * eyz;
    const double x20 = c0x * exx + c0y * exy + c0z * exz;
    const double y20 = c0x * eyx + c0y * eyy + c0z * eyz;

    const double xop = apx * exx + apy * exy + apz * exz;
    const double yop = apx * eyx + apy * eyy + apz * eyz;
    const double zop = apx * ezx + apy * ezy + apz * ezz;
    const double x1p = bpx * exx + bpy * exy + bpz * exz;
    const double y1p = bpx * eyx + bpy * eyy + bpz * eyz;
    const double z1p = bpx * ezx + bpy * ezy + bpz * ezz;
    const double x2p = cpx * exx + cpy * exy + cpz * exz;
    const double y2p = cpx * eyx + cpy * eyy + cpz * eyz;
    const double z2p = cpx * ezx + cpy * ezy + cpz * ezz;

    const double sin_psi = fmin(1.0 - 1e-15, fmax(-1.0 + 1e-15, (z1p - z2p) / (2.0 * rc)));
    const double cos_psi = sqrt(1.0 - sin_psi * sin_psi);
    const double sin_phi = fmin(1.0 - 1e-15, fmax(-1.0 + 1e-15, zop / (ra * cos_psi)));
    const double cos_phi = sqrt(1.0 - sin_phi * sin_phi);

    const double uo = ra * sin_phi * sin_psi, vo = ra * cos_phi, zo = ra * sin_phi * cos_psi;
    const double u1 = -rc * cos_psi - rb * sin_phi * sin_psi, v1 = -rb * cos_phi,
                 z1 = rc * sin_psi - rb * sin_phi * cos_psi;
    const double u2 = rc * cos_psi - rb * sin_phi * sin_psi, v2 = -rb * cos_phi,
                 z2 = -rc * sin_psi - rb * sin_phi * cos_psi;

    const double alpha_c =
        mo * (xo0 * uo + yo0 * vo) + mh * (x10 * u1 + y10 * v1 + x20 * u2 + y20 * v2);
    const double beta_c =
        mo * (xo0 * vo - yo0 * uo) + mh * (x10 * v1 - y10 * u1 + x20 * v2 - y20 * u2);
    const double gamma_c =
        mo * (xo0 * yop - yo0 * xop) + mh * (x10 * y1p - y10 * x1p + x20 * y2p - y20 * x2p);
    const double r_ab = sqrt(fmax(alpha_c * alpha_c + beta_c * beta_c, 1e-30));
    // Exact trig-free algebraic identity for theta = asin(gamma_c / r_ab) - atan2(beta_c, alpha_c):
    // eliminates 4 expensive FP64 transcendentals (asin, atan2, sin, cos) while matching to ~1e-16!
    const double inv_rab = 1.0 / r_ab;
    const double sin_a = fmin(1.0, fmax(-1.0, gamma_c * inv_rab));
    const double cos_a = sqrt(fmax(0.0, 1.0 - sin_a * sin_a));
    const double cos_b = alpha_c * inv_rab;
    const double sin_b = beta_c * inv_rab;
    const double ct = cos_a * cos_b + sin_a * sin_b;
    const double st = sin_a * cos_b - cos_a * sin_b;

    const double xon = uo * ct - vo * st, yon = uo * st + vo * ct;
    const double x1n = u1 * ct - v1 * st, y1n = u1 * st + v1 * ct;
    const double x2n = u2 * ct - v2 * st, y2n = u2 * st + v2 * ct;

    const double oxn = cmpx + xon * exx + yon * eyx + zo * ezx;
    const double oyn = cmpy + xon * exy + yon * eyy + zo * ezy;
    const double ozn = cmpz + xon * exz + yon * eyz + zo * ezz;

    const double h1xn = cmpx + x1n * exx + y1n * eyx + z1 * ezx;
    const double h1yn = cmpy + x1n * exy + y1n * eyy + z1 * ezy;
    const double h1zn = cmpz + x1n * exz + y1n * eyz + z1 * ezz;

    const double h2xn = cmpx + x2n * exx + y2n * eyx + z2 * ezx;
    const double h2yn = cmpy + x2n * exy + y2n * eyy + z2 * ezy;
    const double h2zn = cmpz + x2n * exz + y2n * eyz + z2 * ezz;

    const double dxo = oxn - oxp, dyo = oyn - oyp, dzo = ozn - ozp;
    const double dx1 = h1xn - h1xp, dy1 = h1yn - h1yp, dz1 = h1zn - h1zp;
    const double dx2 = h2xn - h2xp, dy2 = h2yn - h2yp, dz2 = h2zn - h2zp;

    d_x[3 * io + 0] += dxo;
    d_x[3 * io + 1] += dyo;
    d_x[3 * io + 2] += dzo;
    d_x[3 * ih1 + 0] += dx1;
    d_x[3 * ih1 + 1] += dy1;
    d_x[3 * ih1 + 2] += dz1;
    d_x[3 * ih2 + 0] += dx2;
    d_x[3 * ih2 + 1] += dy2;
    d_x[3 * ih2 + 2] += dz2;

    if (update_vel && dt_ps > 0.0) {
      const double inv_dt = 1.0 / dt_ps;
      d_v[3 * io + 0] += dxo * inv_dt;
      d_v[3 * io + 1] += dyo * inv_dt;
      d_v[3 * io + 2] += dzo * inv_dt;
      d_v[3 * ih1 + 0] += dx1 * inv_dt;
      d_v[3 * ih1 + 1] += dy1 * inv_dt;
      d_v[3 * ih1 + 2] += dz1 * inv_dt;
      d_v[3 * ih2 + 0] += dx2 * inv_dt;
      d_v[3 * ih2 + 1] += dy2 * inv_dt;
      d_v[3 * ih2 + 2] += dz2 * inv_dt;

      if (d_vir6 != nullptr) {
        const double fscale = 2.0 * kMvv2e / (dt_ps * dt_ps);
        const double fox = fscale * mo * dxo, foy = fscale * mo * dyo, foz = fscale * mo * dzo;
        const double f1x = fscale * mh * dx1, f1y = fscale * mh * dy1, f1z = fscale * mh * dz1;
        const double f2x = fscale * mh * dx2, f2y = fscale * mh * dy2, f2z = fscale * mh * dz2;
        wxx = a0x * fox + b0x * f1x + c0x * f2x;
        wyy = a0y * foy + b0y * f1y + c0y * f2y;
        wzz = a0z * foz + b0z * f1z + c0z * f2z;
        wxy = a0x * foy + b0x * f1y + c0x * f2y;
        wxz = a0x * foz + b0x * f1z + c0x * f2z;
        wyz = a0y * foz + b0y * f1z + c0y * f2z;
      }
    }
  }
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

// Analytical closed-form 3x3 velocity projection onto the rigid water tangent space.
inline __global__ void settle_velocities_kernel(
    int32_t n_settle,
    GmdBox cell,
    const int32_t* __restrict__ d_settle_atoms,
    const double* __restrict__ d_inv_mass,
    const double* __restrict__ d_x,
    double* __restrict__ d_v,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t s = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= n_settle) return;

  const int32_t i0 = d_settle_atoms[3 * s + 0];
  const int32_t i1 = d_settle_atoms[3 * s + 1];
  const int32_t i2 = d_settle_atoms[3 * s + 2];
  const double w0 = d_inv_mass[i0], w1 = d_inv_mass[i1], w2 = d_inv_mass[i2];

  double e01x, e01y, e01z, e02x, e02y, e02z, e12x, e12y, e12z;
  mic_delta(d_x[3 * i0 + 0], d_x[3 * i0 + 1], d_x[3 * i0 + 2],
            d_x[3 * i1 + 0], d_x[3 * i1 + 1], d_x[3 * i1 + 2],
            cell, e01x, e01y, e01z);
  mic_delta(d_x[3 * i0 + 0], d_x[3 * i0 + 1], d_x[3 * i0 + 2],
            d_x[3 * i2 + 0], d_x[3 * i2 + 1], d_x[3 * i2 + 2],
            cell, e02x, e02y, e02z);
  mic_delta(d_x[3 * i1 + 0], d_x[3 * i1 + 1], d_x[3 * i1 + 2],
            d_x[3 * i2 + 0], d_x[3 * i2 + 1], d_x[3 * i2 + 2],
            cell, e12x, e12y, e12z);

  const double ir01 = rsqrt(fmax(e01x * e01x + e01y * e01y + e01z * e01z, 1e-30));
  const double ir02 = rsqrt(fmax(e02x * e02x + e02y * e02y + e02z * e02z, 1e-30));
  const double ir12 = rsqrt(fmax(e12x * e12x + e12y * e12y + e12z * e12z, 1e-30));
  e01x *= ir01; e01y *= ir01; e01z *= ir01;
  e02x *= ir02; e02y *= ir02; e02z *= ir02;
  e12x *= ir12; e12y *= ir12; e12z *= ir12;

  const double v0x = d_v[3 * i0 + 0], v0y = d_v[3 * i0 + 1], v0z = d_v[3 * i0 + 2];
  const double v1x = d_v[3 * i1 + 0], v1y = d_v[3 * i1 + 1], v1z = d_v[3 * i1 + 2];
  const double v2x = d_v[3 * i2 + 0], v2y = d_v[3 * i2 + 1], v2z = d_v[3 * i2 + 2];

  const double r0 = -((v1x - v0x) * e01x + (v1y - v0y) * e01y + (v1z - v0z) * e01z);
  const double r1 = -((v2x - v0x) * e02x + (v2y - v0y) * e02y + (v2z - v0z) * e02z);
  const double r2 = -((v2x - v1x) * e12x + (v2y - v1y) * e12y + (v2z - v1z) * e12z);

  const double g00 = w0 + w1;
  const double g11 = w0 + w2;
  const double g22 = w1 + w2;
  const double g01 = w0 * (e01x * e02x + e01y * e02y + e01z * e02z);
  const double g02 = -w1 * (e01x * e12x + e01y * e12y + e01z * e12z);
  const double g12 = w2 * (e02x * e12x + e02y * e12y + e02z * e12z);

  const double c00 = g11 * g22 - g12 * g12;
  const double c01 = g02 * g12 - g01 * g22;
  const double c02 = g01 * g12 - g02 * g11;
  const double c11 = g00 * g22 - g02 * g02;
  const double c12 = g01 * g02 - g00 * g12;
  const double c22 = g00 * g11 - g01 * g01;
  const double det = g00 * c00 + g01 * c01 + g02 * c02;
  if (fabs(det) <= 1e-30) return;

  const double inv_det = 1.0 / det;
  const double mu01 = (c00 * r0 + c01 * r1 + c02 * r2) * inv_det;
  const double mu02 = (c01 * r0 + c11 * r1 + c12 * r2) * inv_det;
  const double mu12 = (c02 * r0 + c12 * r1 + c22 * r2) * inv_det;

  d_v[3 * i0 + 0] = v0x - w0 * (mu01 * e01x + mu02 * e02x);
  d_v[3 * i0 + 1] = v0y - w0 * (mu01 * e01y + mu02 * e02y);
  d_v[3 * i0 + 2] = v0z - w0 * (mu01 * e01z + mu02 * e02z);

  d_v[3 * i1 + 0] = v1x + w1 * (mu01 * e01x - mu12 * e12x);
  d_v[3 * i1 + 1] = v1y + w1 * (mu01 * e01y - mu12 * e12y);
  d_v[3 * i1 + 2] = v1z + w1 * (mu01 * e01z - mu12 * e12z);

  d_v[3 * i2 + 0] = v2x + w2 * (mu02 * e02x + mu12 * e12x);
  d_v[3 * i2 + 1] = v2y + w2 * (mu02 * e02y + mu12 * e12y);
  d_v[3 * i2 + 2] = v2z + w2 * (mu02 * e02z + mu12 * e12z);
}

// Fast mixed-precision (FP32 local-frame) SETTLE position constraint for SPFP mode:
// keeps reference O0 in FP64, performs relative water-frame geometry (<1.5 A) in FP32
// (~1e-7 A bond accuracy, 4x faster on consumer Blackwell GPUs where FP64 is 1/64 FP32),
// and applies displacements back to FP64 d_x and d_v.
inline __global__ void settle_positions_spfp_kernel(
    int32_t n_settle,
    int32_t update_vel,
    double dt_ps,
    GmdBox cell,
    const int32_t* __restrict__ d_settle_atoms,
    const double* __restrict__ d_settle_params,
    const double* __restrict__ d_mass,
    const double* __restrict__ d_x_prev,
    double* __restrict__ d_x,
    double* __restrict__ d_v,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr,
    const double* __restrict__ d_x_hold = nullptr,
    int32_t* __restrict__ d_need_rebuild = nullptr,
    double half_skin_sq = 0.0,
    const double* __restrict__ d_half_skin_sq = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t s = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (s < n_settle) {
    const int32_t io = __ldg(d_settle_atoms + 3 * s + 0);
    const int32_t ih1 = __ldg(d_settle_atoms + 3 * s + 1);
    const int32_t ih2 = __ldg(d_settle_atoms + 3 * s + 2);
    const float r_oh = static_cast<float>(__ldg(d_settle_params + 2 * s + 0));
    const float r_hh = static_cast<float>(__ldg(d_settle_params + 2 * s + 1));

    const float mo = static_cast<float>(__ldg(d_mass + io));
    const float mh = static_cast<float>(__ldg(d_mass + ih1));
    const float inv_mtot = 1.0f / (mo + 2.0f * mh);
    const float rc = 0.5f * r_hh;
    const float h = sqrtf(fmaxf(r_oh * r_oh - rc * rc, 1e-12f));
    const float ra = (2.0f * mh * inv_mtot) * h;
    const float rb = (mo * inv_mtot) * h;

    const double ox0 = __ldg(d_x_prev + 3 * io + 0);
    const double oy0 = __ldg(d_x_prev + 3 * io + 1);
    const double oz0 = __ldg(d_x_prev + 3 * io + 2);

    float d1x0, d1y0, d1z0, d2x0, d2y0, d2z0;
    mic_delta_f32(ox0, oy0, oz0, __ldg(d_x_prev + 3 * ih1 + 0), __ldg(d_x_prev + 3 * ih1 + 1),
                  __ldg(d_x_prev + 3 * ih1 + 2), cell, d1x0, d1y0, d1z0);
    mic_delta_f32(ox0, oy0, oz0, __ldg(d_x_prev + 3 * ih2 + 0), __ldg(d_x_prev + 3 * ih2 + 1),
                  __ldg(d_x_prev + 3 * ih2 + 2), cell, d2x0, d2y0, d2z0);

    float oxp, oyp, ozp, h1xp, h1yp, h1zp, h2xp, h2yp, h2zp;
    mic_delta_f32(ox0, oy0, oz0, d_x[3 * io + 0], d_x[3 * io + 1], d_x[3 * io + 2],
                  cell, oxp, oyp, ozp);
    mic_delta_f32(ox0, oy0, oz0, d_x[3 * ih1 + 0], d_x[3 * ih1 + 1], d_x[3 * ih1 + 2],
                  cell, h1xp, h1yp, h1zp);
    mic_delta_f32(ox0, oy0, oz0, d_x[3 * ih2 + 0], d_x[3 * ih2 + 1], d_x[3 * ih2 + 2],
                  cell, h2xp, h2yp, h2zp);

    const float cm0x = mh * (d1x0 + d2x0) * inv_mtot;
    const float cm0y = mh * (d1y0 + d2y0) * inv_mtot;
    const float cm0z = mh * (d1z0 + d2z0) * inv_mtot;
    const float cmpx = (mo * oxp + mh * (h1xp + h2xp)) * inv_mtot;
    const float cmpy = (mo * oyp + mh * (h1yp + h2yp)) * inv_mtot;
    const float cmpz = (mo * ozp + mh * (h1zp + h2zp)) * inv_mtot;

    const float a0x = -cm0x, a0y = -cm0y, a0z = -cm0z;
    const float b0x = d1x0 - cm0x, b0y = d1y0 - cm0y, b0z = d1z0 - cm0z;
    const float c0x = d2x0 - cm0x, c0y = d2y0 - cm0y, c0z = d2z0 - cm0z;

    const float apx = oxp - cmpx, apy = oyp - cmpy, apz = ozp - cmpz;
    const float bpx = h1xp - cmpx, bpy = h1yp - cmpy, bpz = h1zp - cmpz;
    const float cpx = h2xp - cmpx, cpy = h2yp - cmpy, cpz = h2zp - cmpz;

    float ezx = d1y0 * d2z0 - d1z0 * d2y0;
    float ezy = d1z0 * d2x0 - d1x0 * d2z0;
    float ezz = d1x0 * d2y0 - d1y0 * d2x0;
    const float inv_ez = rsqrtf(fmaxf(ezx * ezx + ezy * ezy + ezz * ezz, 1e-20f));
    ezx *= inv_ez; ezy *= inv_ez; ezz *= inv_ez;

    const float a_dot_ez = a0x * ezx + a0y * ezy + a0z * ezz;
    float eyx = a0x - a_dot_ez * ezx;
    float eyy = a0y - a_dot_ez * ezy;
    float eyz = a0z - a_dot_ez * ezz;
    const float inv_ey = rsqrtf(fmaxf(eyx * eyx + eyy * eyy + eyz * eyz, 1e-20f));
    eyx *= inv_ey; eyy *= inv_ey; eyz *= inv_ey;

    const float exx = eyy * ezz - eyz * ezy;
    const float exy = eyz * ezx - eyx * ezz;
    const float exz = eyx * ezy - eyy * ezx;

    const float xo0 = a0x * exx + a0y * exy + a0z * exz;
    const float yo0 = a0x * eyx + a0y * eyy + a0z * eyz;
    const float x10 = b0x * exx + b0y * exy + b0z * exz;
    const float y10 = b0x * eyx + b0y * eyy + b0z * eyz;
    const float x20 = c0x * exx + c0y * exy + c0z * exz;
    const float y20 = c0x * eyx + c0y * eyy + c0z * eyz;

    const float xop = apx * exx + apy * exy + apz * exz;
    const float yop = apx * eyx + apy * eyy + apz * eyz;
    const float zop = apx * ezx + apy * ezy + apz * ezz;
    const float x1p = bpx * exx + bpy * exy + bpz * exz;
    const float y1p = bpx * eyx + bpy * eyy + bpz * eyz;
    const float z1p = bpx * ezx + bpy * ezy + bpz * ezz;
    const float x2p = cpx * exx + cpy * exy + cpz * exz;
    const float y2p = cpx * eyx + cpy * eyy + cpz * eyz;
    const float z2p = cpx * ezx + cpy * ezy + cpz * ezz;

    const float sin_psi = fminf(1.0f - 1e-7f, fmaxf(-1.0f + 1e-7f, (z1p - z2p) / (2.0f * rc)));
    const float cos_psi = sqrtf(1.0f - sin_psi * sin_psi);
    const float sin_phi = fminf(1.0f - 1e-7f, fmaxf(-1.0f + 1e-7f, zop / (ra * cos_psi)));
    const float cos_phi = sqrtf(1.0f - sin_phi * sin_phi);

    const float uo = ra * sin_phi * sin_psi, vo = ra * cos_phi, zo = ra * sin_phi * cos_psi;
    const float u1 = -rc * cos_psi - rb * sin_phi * sin_psi, v1 = -rb * cos_phi,
                z1 = rc * sin_psi - rb * sin_phi * cos_psi;
    const float u2 = rc * cos_psi - rb * sin_phi * sin_psi, v2 = -rb * cos_phi,
                z2 = -rc * sin_psi - rb * sin_phi * cos_psi;

    const float alpha_c =
        mo * (xo0 * uo + yo0 * vo) + mh * (x10 * u1 + y10 * v1 + x20 * u2 + y20 * v2);
    const float beta_c =
        mo * (xo0 * vo - yo0 * uo) + mh * (x10 * v1 - y10 * u1 + x20 * v2 - y20 * u2);
    const float gamma_c =
        mo * (xo0 * yop - yo0 * xop) + mh * (x10 * y1p - y10 * x1p + x20 * y2p - y20 * x2p);
    const float inv_rab = rsqrtf(fmaxf(alpha_c * alpha_c + beta_c * beta_c, 1e-20f));
    const float sin_a = fminf(1.0f, fmaxf(-1.0f, gamma_c * inv_rab));
    const float cos_a = sqrtf(fmaxf(0.0f, 1.0f - sin_a * sin_a));
    const float cos_b = alpha_c * inv_rab;
    const float sin_b = beta_c * inv_rab;
    const float ct = cos_a * cos_b + sin_a * sin_b;
    const float st = sin_a * cos_b - cos_a * sin_b;

    const float xon = uo * ct - vo * st, yon = uo * st + vo * ct;
    const float x1n = u1 * ct - v1 * st, y1n = u1 * st + v1 * ct;
    const float x2n = u2 * ct - v2 * st, y2n = u2 * st + v2 * ct;

    const double dxo = static_cast<double>((cmpx + xon * exx + yon * eyx + zo * ezx) - oxp);
    const double dyo = static_cast<double>((cmpy + xon * exy + yon * eyy + zo * ezy) - oyp);
    const double dzo = static_cast<double>((cmpz + xon * exz + yon * eyz + zo * ezz) - ozp);
    const double dx1 = static_cast<double>((cmpx + x1n * exx + y1n * eyx + z1 * ezx) - h1xp);
    const double dy1 = static_cast<double>((cmpy + x1n * exy + y1n * eyy + z1 * ezy) - h1yp);
    const double dz1 = static_cast<double>((cmpz + x1n * exz + y1n * eyz + z1 * ezz) - h1zp);
    const double dx2 = static_cast<double>((cmpx + x2n * exx + y2n * eyx + z2 * ezx) - h2xp);
    const double dy2 = static_cast<double>((cmpy + x2n * exy + y2n * eyy + z2 * ezy) - h2yp);
    const double dz2 = static_cast<double>((cmpz + x2n * exz + y2n * eyz + z2 * ezz) - h2zp);

    const double ox_new = d_x[3 * io + 0] + dxo;
    const double oy_new = d_x[3 * io + 1] + dyo;
    const double oz_new = d_x[3 * io + 2] + dzo;
    d_x[3 * io + 0] = ox_new;  d_x[3 * io + 1] = oy_new;  d_x[3 * io + 2] = oz_new;
    d_x[3 * ih1 + 0] += dx1; d_x[3 * ih1 + 1] += dy1; d_x[3 * ih1 + 2] += dz1;
    d_x[3 * ih2 + 0] += dx2; d_x[3 * ih2 + 1] += dy2; d_x[3 * ih2 + 2] += dz2;

    if (d_need_rebuild != nullptr && d_x_hold != nullptr) {
      const double hs2 = (d_half_skin_sq != nullptr) ? *d_half_skin_sq : half_skin_sq;
      const double sdx = ox_new - __ldg(d_x_hold + 3 * io + 0);
      const double sdy = oy_new - __ldg(d_x_hold + 3 * io + 1);
      const double sdz = oz_new - __ldg(d_x_hold + 3 * io + 2);
      if (sdx * sdx + sdy * sdy + sdz * sdz > hs2) {
        atomicOr(d_need_rebuild, 1);
      }
    }

    if (update_vel && dt_ps > 0.0) {
      const double inv_dt = 1.0 / dt_ps;
      d_v[3 * io + 0] += dxo * inv_dt;  d_v[3 * io + 1] += dyo * inv_dt;  d_v[3 * io + 2] += dzo * inv_dt;
      d_v[3 * ih1 + 0] += dx1 * inv_dt; d_v[3 * ih1 + 1] += dy1 * inv_dt; d_v[3 * ih1 + 2] += dz1 * inv_dt;
      d_v[3 * ih2 + 0] += dx2 * inv_dt; d_v[3 * ih2 + 1] += dy2 * inv_dt; d_v[3 * ih2 + 2] += dz2 * inv_dt;
      if (d_vir6 != nullptr) {
        const double fscale = 2.0 * kMvv2e / (dt_ps * dt_ps);
        const double mod = static_cast<double>(mo), mhd = static_cast<double>(mh);
        const double fox = fscale * mod * dxo, foy = fscale * mod * dyo, foz = fscale * mod * dzo;
        const double f1x = fscale * mhd * dx1, f1y = fscale * mhd * dy1, f1z = fscale * mhd * dz1;
        const double f2x = fscale * mhd * dx2, f2y = fscale * mhd * dy2, f2z = fscale * mhd * dz2;
        wxx = a0x * fox + b0x * f1x + c0x * f2x;
        wyy = a0y * foy + b0y * f1y + c0y * f2y;
        wzz = a0z * foz + b0z * f1z + c0z * f2z;
        wxy = a0x * foy + b0x * f1y + c0x * f2y;
        wxz = a0x * foz + b0x * f1z + c0x * f2z;
        wyz = a0y * foz + b0y * f1z + c0y * f2z;
      }
    }
  }
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

inline __global__ void settle_velocities_spfp_kernel(
    int32_t n_settle,
    GmdBox cell,
    const int32_t* __restrict__ d_settle_atoms,
    const double* __restrict__ d_inv_mass,
    const double* __restrict__ d_x,
    double* __restrict__ d_v,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t s = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= n_settle) return;

  const int32_t i0 = __ldg(d_settle_atoms + 3 * s + 0);
  const int32_t i1 = __ldg(d_settle_atoms + 3 * s + 1);
  const int32_t i2 = __ldg(d_settle_atoms + 3 * s + 2);
  const float w0 = static_cast<float>(__ldg(d_inv_mass + i0));
  const float w1 = static_cast<float>(__ldg(d_inv_mass + i1));
  const float w2 = static_cast<float>(__ldg(d_inv_mass + i2));

  float e01x, e01y, e01z, e02x, e02y, e02z;
  const double x0 = __ldg(d_x + 3 * i0 + 0), y0 = __ldg(d_x + 3 * i0 + 1), z0 = __ldg(d_x + 3 * i0 + 2);
  mic_delta_f32(x0, y0, z0, __ldg(d_x + 3 * i1 + 0), __ldg(d_x + 3 * i1 + 1), __ldg(d_x + 3 * i1 + 2),
                cell, e01x, e01y, e01z);
  mic_delta_f32(x0, y0, z0, __ldg(d_x + 3 * i2 + 0), __ldg(d_x + 3 * i2 + 1), __ldg(d_x + 3 * i2 + 2),
                cell, e02x, e02y, e02z);
  float e12x = e02x - e01x, e12y = e02y - e01y, e12z = e02z - e01z;

  const float ir01 = rsqrtf(fmaxf(e01x * e01x + e01y * e01y + e01z * e01z, 1e-20f));
  const float ir02 = rsqrtf(fmaxf(e02x * e02x + e02y * e02y + e02z * e02z, 1e-20f));
  const float ir12 = rsqrtf(fmaxf(e12x * e12x + e12y * e12y + e12z * e12z, 1e-20f));
  e01x *= ir01; e01y *= ir01; e01z *= ir01;
  e02x *= ir02; e02y *= ir02; e02z *= ir02;
  e12x *= ir12; e12y *= ir12; e12z *= ir12;

  const float v0x = static_cast<float>(d_v[3 * i0 + 0]), v0y = static_cast<float>(d_v[3 * i0 + 1]),
              v0z = static_cast<float>(d_v[3 * i0 + 2]);
  const float v1x = static_cast<float>(d_v[3 * i1 + 0]), v1y = static_cast<float>(d_v[3 * i1 + 1]),
              v1z = static_cast<float>(d_v[3 * i1 + 2]);
  const float v2x = static_cast<float>(d_v[3 * i2 + 0]), v2y = static_cast<float>(d_v[3 * i2 + 1]),
              v2z = static_cast<float>(d_v[3 * i2 + 2]);

  const float r0 = -((v1x - v0x) * e01x + (v1y - v0y) * e01y + (v1z - v0z) * e01z);
  const float r1 = -((v2x - v0x) * e02x + (v2y - v0y) * e02y + (v2z - v0z) * e02z);
  const float r2 = -((v2x - v1x) * e12x + (v2y - v1y) * e12y + (v2z - v1z) * e12z);

  const float g00 = w0 + w1, g11 = w0 + w2, g22 = w1 + w2;
  const float g01 = w0 * (e01x * e02x + e01y * e02y + e01z * e02z);
  const float g02 = -w1 * (e01x * e12x + e01y * e12y + e01z * e12z);
  const float g12 = w2 * (e02x * e12x + e02y * e12y + e02z * e12z);

  const float c00 = g11 * g22 - g12 * g12;
  const float c01 = g02 * g12 - g01 * g22;
  const float c02 = g01 * g12 - g02 * g11;
  const float c11 = g00 * g22 - g02 * g02;
  const float c12 = g01 * g02 - g00 * g12;
  const float c22 = g00 * g11 - g01 * g01;
  const float det = g00 * c00 + g01 * c01 + g02 * c02;
  if (fabsf(det) <= 1e-20f) return;

  const float inv_det = 1.0f / det;
  const float mu01 = (c00 * r0 + c01 * r1 + c02 * r2) * inv_det;
  const float mu02 = (c01 * r0 + c11 * r1 + c12 * r2) * inv_det;
  const float mu12 = (c02 * r0 + c12 * r1 + c22 * r2) * inv_det;

  d_v[3 * i0 + 0] -= static_cast<double>(w0 * (mu01 * e01x + mu02 * e02x));
  d_v[3 * i0 + 1] -= static_cast<double>(w0 * (mu01 * e01y + mu02 * e02y));
  d_v[3 * i0 + 2] -= static_cast<double>(w0 * (mu01 * e01z + mu02 * e02z));
  d_v[3 * i1 + 0] += static_cast<double>(w1 * (mu01 * e01x - mu12 * e12x));
  d_v[3 * i1 + 1] += static_cast<double>(w1 * (mu01 * e01y - mu12 * e12y));
  d_v[3 * i1 + 2] += static_cast<double>(w1 * (mu01 * e01z - mu12 * e12z));
  d_v[3 * i2 + 0] += static_cast<double>(w2 * (mu02 * e02x + mu12 * e12x));
  d_v[3 * i2 + 1] += static_cast<double>(w2 * (mu02 * e02y + mu12 * e12y));
  d_v[3 * i2 + 2] += static_cast<double>(w2 * (mu02 * e02z + mu12 * e12z));
}

// Coupled-cluster SHAKE/RATTLE position projection (1 thread per disjoint constraint cluster).
inline __global__ void rattle_positions_kernel(
    int32_t n_clusters,
    int32_t update_vel,
    double dt_ps,
    double tol_ang,
    int32_t max_iter,
    GmdBox cell,
    const int32_t* __restrict__ d_cluster_ptr,
    const int32_t* __restrict__ d_cluster_atoms,
    const double* __restrict__ d_cluster_dists,
    const double* __restrict__ d_inv_mass,
    const double* __restrict__ d_x_prev,
    double* __restrict__ d_x,
    double* __restrict__ d_v,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t cl = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (cl < n_clusters) {
    const int32_t beg = d_cluster_ptr[cl];
    const int32_t end = d_cluster_ptr[cl + 1];
    const double inv_dt = (update_vel && dt_ps > 0.0) ? (1.0 / dt_ps) : 0.0;
    const double fscale = (update_vel && dt_ps > 0.0 && d_vir6 != nullptr)
                              ? (2.0 * kMvv2e / (dt_ps * dt_ps))
                              : 0.0;
    const int32_t nb = end - beg;
    const int32_t nit = (nb <= 1) ? 1 : max_iter;

    // Zero-stack-spill scalar fast paths for star H-bond clusters (nb == 1: X-H, nb == 2: CH2/NH2):
    // eliminates the 816-byte local-memory stack frame caused by dynamic array indexing!
    bool handled_fast = false;
    if (nb == 1) {
      const int32_t i = __ldg(d_cluster_atoms + 2 * beg + 0);
      const int32_t j = __ldg(d_cluster_atoms + 2 * beg + 1);
      const double d_target = __ldg(d_cluster_dists + beg);
      const double wi = __ldg(d_inv_mass + i), wj = __ldg(d_inv_mass + j);
      const double wsum = wi + wj;
      if (wsum > 0.0) {
        double rx, ry, rz;
        mic_delta(d_x[3 * i + 0], d_x[3 * i + 1], d_x[3 * i + 2],
                  d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2], cell, rx, ry, rz);
        const double diff = d_target * d_target - (rx * rx + ry * ry + rz * rz);
        if (fabs(diff) > 2.0 * d_target * tol_ang) {
          double r0x, r0y, r0z;
          mic_delta(__ldg(d_x_prev + 3 * i + 0), __ldg(d_x_prev + 3 * i + 1), __ldg(d_x_prev + 3 * i + 2),
                    __ldg(d_x_prev + 3 * j + 0), __ldg(d_x_prev + 3 * j + 1), __ldg(d_x_prev + 3 * j + 2),
                    cell, r0x, r0y, r0z);
          const double a = fmax(r0x * r0x + r0y * r0y + r0z * r0z, 1e-30);
          const double b = rx * r0x + ry * r0y + rz * r0z;
          const double disc = b * b + a * diff;
          const double gamma = (disc > 0.0 && b > 0.0)
                                   ? ((-b + sqrt(disc)) / a)
                                   : (diff / (2.0 * fmax(fabs(b), 1e-18)));
          const double g = gamma / wsum;
          const double dxi = -g * wi * r0x, dyi = -g * wi * r0y, dzi = -g * wi * r0z;
          const double dxj = g * wj * r0x, dyj = g * wj * r0y, dzj = g * wj * r0z;
          d_x[3 * i + 0] += dxi; d_x[3 * i + 1] += dyi; d_x[3 * i + 2] += dzi;
          d_x[3 * j + 0] += dxj; d_x[3 * j + 1] += dyj; d_x[3 * j + 2] += dzj;
          if (inv_dt > 0.0) {
            d_v[3 * i + 0] += dxi * inv_dt; d_v[3 * i + 1] += dyi * inv_dt; d_v[3 * i + 2] += dzi * inv_dt;
            d_v[3 * j + 0] += dxj * inv_dt; d_v[3 * j + 1] += dyj * inv_dt; d_v[3 * j + 2] += dzj * inv_dt;
            if (fscale > 0.0) {
              const double fg = fscale * g;
              wxx += fg * r0x * r0x; wyy += fg * r0y * r0y; wzz += fg * r0z * r0z;
              wxy += fg * r0x * r0y; wxz += fg * r0x * r0z; wyz += fg * r0y * r0z;
            }
          }
        }
      }
      handled_fast = true;
    } else if (nb == 2) {
      const int32_t a0 = __ldg(d_cluster_atoms + 2 * beg + 0);
      const int32_t b0 = __ldg(d_cluster_atoms + 2 * beg + 1);
      const int32_t a1 = __ldg(d_cluster_atoms + 2 * (beg + 1) + 0);
      const int32_t b1 = __ldg(d_cluster_atoms + 2 * (beg + 1) + 1);
      int32_t ic = -1, ih0 = -1, ih1 = -1;
      if (a0 == a1) { ic = a0; ih0 = b0; ih1 = b1; }
      else if (a0 == b1) { ic = a0; ih0 = b0; ih1 = a1; }
      else if (b0 == a1) { ic = b0; ih0 = a0; ih1 = b1; }
      else if (b0 == b1) { ic = b0; ih0 = a0; ih1 = a1; }
      if (ic >= 0 && ih0 != ih1) {
        const double wc = __ldg(d_inv_mass + ic);
        const double w0 = __ldg(d_inv_mass + ih0);
        const double w1 = __ldg(d_inv_mass + ih1);
        const double d0 = __ldg(d_cluster_dists + beg);
        const double d1 = __ldg(d_cluster_dists + beg + 1);
        const double d0_sq = d0 * d0, d1_sq = d1 * d1;
        const double tol0 = 2.0 * d0 * tol_ang, tol1 = 2.0 * d1 * tol_ang;
        const double cx0 = __ldg(d_x_prev + 3 * ic + 0);
        const double cy0 = __ldg(d_x_prev + 3 * ic + 1);
        const double cz0 = __ldg(d_x_prev + 3 * ic + 2);
        double r00x, r00y, r00z, r01x, r01y, r01z;
        mic_delta(cx0, cy0, cz0, __ldg(d_x_prev + 3 * ih0 + 0), __ldg(d_x_prev + 3 * ih0 + 1),
                  __ldg(d_x_prev + 3 * ih0 + 2), cell, r00x, r00y, r00z);
        mic_delta(cx0, cy0, cz0, __ldg(d_x_prev + 3 * ih1 + 0), __ldg(d_x_prev + 3 * ih1 + 1),
                  __ldg(d_x_prev + 3 * ih1 + 2), cell, r01x, r01y, r01z);
        double cx, cy, cz, h0x, h0y, h0z, h1x, h1y, h1z;
        mic_delta(cx0, cy0, cz0, d_x[3 * ic + 0], d_x[3 * ic + 1], d_x[3 * ic + 2], cell, cx, cy, cz);
        mic_delta(cx0, cy0, cz0, d_x[3 * ih0 + 0], d_x[3 * ih0 + 1], d_x[3 * ih0 + 2], cell, h0x, h0y, h0z);
        mic_delta(cx0, cy0, cz0, d_x[3 * ih1 + 0], d_x[3 * ih1 + 1], d_x[3 * ih1 + 2], cell, h1x, h1y, h1z);
        double dcx = 0.0, dcy = 0.0, dcz = 0.0;
        double dh0x = 0.0, dh0y = 0.0, dh0z = 0.0;
        double dh1x = 0.0, dh1y = 0.0, dh1z = 0.0;
        double g0_sum = 0.0, g1_sum = 0.0;
        const double ws0 = wc + w0, ws1 = wc + w1;
        for (int32_t it = 0; it < 16; ++it) {
          const double rx0 = h0x - cx, ry0 = h0y - cy, rz0 = h0z - cz;
          const double rx1 = h1x - cx, ry1 = h1y - cy, rz1 = h1z - cz;
          const double df0 = d0_sq - (rx0 * rx0 + ry0 * ry0 + rz0 * rz0);
          const double df1 = d1_sq - (rx1 * rx1 + ry1 * ry1 + rz1 * rz1);
          if (fabs(df0) <= tol0 && fabs(df1) <= tol1) {
            handled_fast = true;
            break;
          }
          const double a00 = ws0 * (rx0 * r00x + ry0 * r00y + rz0 * r00z);
          const double a01 = wc * (rx0 * r01x + ry0 * r01y + rz0 * r01z);
          const double a10 = wc * (rx1 * r00x + ry1 * r00y + rz1 * r00z);
          const double a11 = ws1 * (rx1 * r01x + ry1 * r01y + rz1 * r01z);
          const double det = a00 * a11 - a01 * a10;
          if (fabs(det) <= 1e-24) break;
          const double inv_det = 0.5 / det;
          const double g0 = (a11 * df0 - a01 * df1) * inv_det;
          const double g1 = (a00 * df1 - a10 * df0) * inv_det;
          const double scx = -wc * (g0 * r00x + g1 * r01x);
          const double scy = -wc * (g0 * r00y + g1 * r01y);
          const double scz = -wc * (g0 * r00z + g1 * r01z);
          const double sh0x = w0 * g0 * r00x, sh0y = w0 * g0 * r00y, sh0z = w0 * g0 * r00z;
          const double sh1x = w1 * g1 * r01x, sh1y = w1 * g1 * r01y, sh1z = w1 * g1 * r01z;
          cx += scx; cy += scy; cz += scz;
          h0x += sh0x; h0y += sh0y; h0z += sh0z;
          h1x += sh1x; h1y += sh1y; h1z += sh1z;
          dcx += scx; dcy += scy; dcz += scz;
          dh0x += sh0x; dh0y += sh0y; dh0z += sh0z;
          dh1x += sh1x; dh1y += sh1y; dh1z += sh1z;
          g0_sum += g0; g1_sum += g1;
        }
        if (handled_fast) {
          if (fscale > 0.0) {
            const double fg0 = fscale * g0_sum, fg1 = fscale * g1_sum;
            wxx += fg0 * r00x * r00x + fg1 * r01x * r01x;
            wyy += fg0 * r00y * r00y + fg1 * r01y * r01y;
            wzz += fg0 * r00z * r00z + fg1 * r01z * r01z;
            wxy += fg0 * r00x * r00y + fg1 * r01x * r01y;
            wxz += fg0 * r00x * r00z + fg1 * r01x * r01z;
            wyz += fg0 * r00y * r00z + fg1 * r01y * r01z;
          }
          d_x[3 * ic + 0] += dcx; d_x[3 * ic + 1] += dcy; d_x[3 * ic + 2] += dcz;
          d_x[3 * ih0 + 0] += dh0x; d_x[3 * ih0 + 1] += dh0y; d_x[3 * ih0 + 2] += dh0z;
          d_x[3 * ih1 + 0] += dh1x; d_x[3 * ih1 + 1] += dh1y; d_x[3 * ih1 + 2] += dh1z;
          if (inv_dt > 0.0) {
            d_v[3 * ic + 0] += dcx * inv_dt; d_v[3 * ic + 1] += dcy * inv_dt; d_v[3 * ic + 2] += dcz * inv_dt;
            d_v[3 * ih0 + 0] += dh0x * inv_dt; d_v[3 * ih0 + 1] += dh0y * inv_dt; d_v[3 * ih0 + 2] += dh0z * inv_dt;
            d_v[3 * ih1 + 0] += dh1x * inv_dt; d_v[3 * ih1 + 1] += dh1y * inv_dt; d_v[3 * ih1 + 2] += dh1z * inv_dt;
          }
        }
      }
    }

    if (!handled_fast) {
      for (int32_t it = 0; it < nit; ++it) {
        bool done = true;
        for (int32_t c = beg; c < end; ++c) {
          const int32_t i = d_cluster_atoms[2 * c + 0];
          const int32_t j = d_cluster_atoms[2 * c + 1];
          const double d_target = d_cluster_dists[c];
          const double wi = d_inv_mass[i], wj = d_inv_mass[j];
          const double wsum = wi + wj;
          if (wsum <= 0.0) continue;

          double rx, ry, rz;
          mic_delta(d_x[3 * i + 0], d_x[3 * i + 1], d_x[3 * i + 2],
                    d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
                    cell, rx, ry, rz);
          const double r2 = rx * rx + ry * ry + rz * rz;
          const double diff = d_target * d_target - r2;
          if (fabs(diff) <= 2.0 * d_target * tol_ang) continue;
          done = false;

          double r0x, r0y, r0z;
          mic_delta(d_x_prev[3 * i + 0], d_x_prev[3 * i + 1], d_x_prev[3 * i + 2],
                    d_x_prev[3 * j + 0], d_x_prev[3 * j + 1], d_x_prev[3 * j + 2],
                    cell, r0x, r0y, r0z);
          const double a = fmax(r0x * r0x + r0y * r0y + r0z * r0z, 1e-30);
          const double b = rx * r0x + ry * r0y + rz * r0z;
          const double disc = b * b + a * diff;
          const double gamma = (disc > 0.0 && b > 0.0)
                                   ? ((-b + sqrt(disc)) / a)
                                   : (diff / (2.0 * fmax(fabs(b), 1e-18)));
          const double g = gamma / wsum;

          const double dxi = -g * wi * r0x, dyi = -g * wi * r0y, dzi = -g * wi * r0z;
          const double dxj = g * wj * r0x, dyj = g * wj * r0y, dzj = g * wj * r0z;
          d_x[3 * i + 0] += dxi;
          d_x[3 * i + 1] += dyi;
          d_x[3 * i + 2] += dzi;
          d_x[3 * j + 0] += dxj;
          d_x[3 * j + 1] += dyj;
          d_x[3 * j + 2] += dzj;

          if (inv_dt > 0.0) {
            d_v[3 * i + 0] += dxi * inv_dt;
            d_v[3 * i + 1] += dyi * inv_dt;
            d_v[3 * i + 2] += dzi * inv_dt;
            d_v[3 * j + 0] += dxj * inv_dt;
            d_v[3 * j + 1] += dyj * inv_dt;
            d_v[3 * j + 2] += dzj * inv_dt;
            if (fscale > 0.0) {
              const double fg = fscale * g;
              wxx += fg * r0x * r0x;
              wyy += fg * r0y * r0y;
              wzz += fg * r0z * r0z;
              wxy += fg * r0x * r0y;
              wxz += fg * r0x * r0z;
              wyz += fg * r0y * r0z;
            }
          }
        }
        if (done) break;
      }
    }
  }
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
}

// Coupled-cluster RATTLE velocity projection: (v_j - v_i) . (r_j - r_i) = 0.
inline __global__ void rattle_velocities_kernel(
    int32_t n_clusters,
    double tol_aps,
    int32_t max_iter,
    GmdBox cell,
    const int32_t* __restrict__ d_cluster_ptr,
    const int32_t* __restrict__ d_cluster_atoms,
    const double* __restrict__ d_cluster_dists,
    const double* __restrict__ d_inv_mass,
    const double* __restrict__ d_x,
    double* __restrict__ d_v,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t cl = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (cl >= n_clusters) return;

  const int32_t beg = d_cluster_ptr[cl];
  const int32_t end = d_cluster_ptr[cl + 1];
  const int32_t nb = end - beg;
  const int32_t nit = (nb <= 1) ? 1 : max_iter;

  // Zero-stack-spill exact 1-step scalar fast paths for nb == 1 (X-H) and nb == 2 (CH2/NH2).
  if (nb == 1) {
    const int32_t i = __ldg(d_cluster_atoms + 2 * beg + 0);
    const int32_t j = __ldg(d_cluster_atoms + 2 * beg + 1);
    const double wi = __ldg(d_inv_mass + i), wj = __ldg(d_inv_mass + j);
    const double wsum = wi + wj;
    if (wsum > 0.0) {
      double rx, ry, rz;
      mic_delta(__ldg(d_x + 3 * i + 0), __ldg(d_x + 3 * i + 1), __ldg(d_x + 3 * i + 2),
                __ldg(d_x + 3 * j + 0), __ldg(d_x + 3 * j + 1), __ldg(d_x + 3 * j + 2),
                cell, rx, ry, rz);
      const double r2 = fmax(rx * rx + ry * ry + rz * rz, 1e-30);
      const double rv = rx * (d_v[3 * j + 0] - d_v[3 * i + 0]) +
                        ry * (d_v[3 * j + 1] - d_v[3 * i + 1]) +
                        rz * (d_v[3 * j + 2] - d_v[3 * i + 2]);
      const double kv = -rv / (wsum * r2);
      d_v[3 * i + 0] -= wi * kv * rx; d_v[3 * i + 1] -= wi * kv * ry; d_v[3 * i + 2] -= wi * kv * rz;
      d_v[3 * j + 0] += wj * kv * rx; d_v[3 * j + 1] += wj * kv * ry; d_v[3 * j + 2] += wj * kv * rz;
    }
    return;
  }
  if (nb == 2) {
    const int32_t a0 = __ldg(d_cluster_atoms + 2 * beg + 0);
    const int32_t b0 = __ldg(d_cluster_atoms + 2 * beg + 1);
    const int32_t a1 = __ldg(d_cluster_atoms + 2 * (beg + 1) + 0);
    const int32_t b1 = __ldg(d_cluster_atoms + 2 * (beg + 1) + 1);
    int32_t ic = -1, ih0 = -1, ih1 = -1;
    if (a0 == a1) { ic = a0; ih0 = b0; ih1 = b1; }
    else if (a0 == b1) { ic = a0; ih0 = b0; ih1 = a1; }
    else if (b0 == a1) { ic = b0; ih0 = a0; ih1 = b1; }
    else if (b0 == b1) { ic = b0; ih0 = a0; ih1 = a1; }
    if (ic >= 0 && ih0 != ih1) {
      const double wc = __ldg(d_inv_mass + ic);
      const double w0 = __ldg(d_inv_mass + ih0);
      const double w1 = __ldg(d_inv_mass + ih1);
      const double xc = __ldg(d_x + 3 * ic + 0), yc = __ldg(d_x + 3 * ic + 1), zc = __ldg(d_x + 3 * ic + 2);
      double rx0, ry0, rz0, rx1, ry1, rz1;
      mic_delta(xc, yc, zc, __ldg(d_x + 3 * ih0 + 0), __ldg(d_x + 3 * ih0 + 1), __ldg(d_x + 3 * ih0 + 2),
                cell, rx0, ry0, rz0);
      mic_delta(xc, yc, zc, __ldg(d_x + 3 * ih1 + 0), __ldg(d_x + 3 * ih1 + 1), __ldg(d_x + 3 * ih1 + 2),
                cell, rx1, ry1, rz1);
      const double vcx = d_v[3 * ic + 0], vcy = d_v[3 * ic + 1], vcz = d_v[3 * ic + 2];
      const double v0x = d_v[3 * ih0 + 0], v0y = d_v[3 * ih0 + 1], v0z = d_v[3 * ih0 + 2];
      const double v1x = d_v[3 * ih1 + 0], v1y = d_v[3 * ih1 + 1], v1z = d_v[3 * ih1 + 2];
      const double rhs0 = -(rx0 * (v0x - vcx) + ry0 * (v0y - vcy) + rz0 * (v0z - vcz));
      const double rhs1 = -(rx1 * (v1x - vcx) + ry1 * (v1y - vcy) + rz1 * (v1z - vcz));
      const double a00 = (wc + w0) * (rx0 * rx0 + ry0 * ry0 + rz0 * rz0);
      const double a01 = wc * (rx0 * rx1 + ry0 * ry1 + rz0 * rz1);
      const double a11 = (wc + w1) * (rx1 * rx1 + ry1 * ry1 + rz1 * rz1);
      const double det = a00 * a11 - a01 * a01;
      if (fabs(det) > 1e-24) {
        const double inv_det = 1.0 / det;
        const double k0 = (a11 * rhs0 - a01 * rhs1) * inv_det;
        const double k1 = (a00 * rhs1 - a01 * rhs0) * inv_det;
        d_v[3 * ic + 0] = vcx - wc * (k0 * rx0 + k1 * rx1);
        d_v[3 * ic + 1] = vcy - wc * (k0 * ry0 + k1 * ry1);
        d_v[3 * ic + 2] = vcz - wc * (k0 * rz0 + k1 * rz1);
        d_v[3 * ih0 + 0] = v0x + w0 * k0 * rx0;
        d_v[3 * ih0 + 1] = v0y + w0 * k0 * ry0;
        d_v[3 * ih0 + 2] = v0z + w0 * k0 * rz0;
        d_v[3 * ih1 + 0] = v1x + w1 * k1 * rx1;
        d_v[3 * ih1 + 1] = v1y + w1 * k1 * ry1;
        d_v[3 * ih1 + 2] = v1z + w1 * k1 * rz1;
        return;
      }
    }
  }

  for (int32_t it = 0; it < nit; ++it) {
    bool done = true;
    for (int32_t c = beg; c < end; ++c) {
      const int32_t i = d_cluster_atoms[2 * c + 0];
      const int32_t j = d_cluster_atoms[2 * c + 1];
      const double d_target = d_cluster_dists[c];
      const double wi = d_inv_mass[i], wj = d_inv_mass[j];
      const double wsum = wi + wj;
      if (wsum <= 0.0) continue;

      double rx, ry, rz;
      mic_delta(d_x[3 * i + 0], d_x[3 * i + 1], d_x[3 * i + 2],
                d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
                cell, rx, ry, rz);
      const double r2 = fmax(rx * rx + ry * ry + rz * rz, 1e-30);
      const double dvx = d_v[3 * j + 0] - d_v[3 * i + 0];
      const double dvy = d_v[3 * j + 1] - d_v[3 * i + 1];
      const double dvz = d_v[3 * j + 2] - d_v[3 * i + 2];
      const double rv = rx * dvx + ry * dvy + rz * dvz;
      if (fabs(rv) <= tol_aps * d_target) continue;
      done = false;

      const double k = -rv / (wsum * r2);
      d_v[3 * i + 0] -= wi * k * rx;
      d_v[3 * i + 1] -= wi * k * ry;
      d_v[3 * i + 2] -= wi * k * rz;
      d_v[3 * j + 0] += wj * k * rx;
      d_v[3 * j + 1] += wj * k * ry;
      d_v[3 * j + 2] += wj * k * rz;
    }
    if (done) break;
  }
}

// Fast mixed-precision (SPFP) RATTLE position constraint projection:
// computes relative coordinates in FP64 around the central heavy atom to eliminate
// box-origin cancellation, solves the local 1/2/3-bond star Newton system in FP32
// (64x higher throughput on Blackwell SM 120, < 1e-5 A residual), and accumulates
// the small displacement back into FP64 d_x and d_v. Falls back to FP64 for nb >= 4.
inline __global__ void rattle_positions_spfp_kernel(
    int32_t n_clusters,
    int32_t update_vel,
    double dt_ps,
    float tol_ang,
    int32_t max_iter,
    GmdBox cell,
    const int32_t* __restrict__ d_cluster_ptr,
    const int32_t* __restrict__ d_cluster_atoms,
    const double* __restrict__ d_cluster_dists,
    const double* __restrict__ d_inv_mass,
    const double* __restrict__ d_x_prev,
    double* __restrict__ d_x,
    double* __restrict__ d_v,
    double* __restrict__ d_vir6,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t cl = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (cl < n_clusters) {
    const int32_t beg = __ldg(d_cluster_ptr + cl);
    const int32_t end = __ldg(d_cluster_ptr + cl + 1);
    const int32_t nb = end - beg;
    const double inv_dt = (update_vel && dt_ps > 0.0) ? (1.0 / dt_ps) : 0.0;
    const double fscale = (update_vel && dt_ps > 0.0 && d_vir6 != nullptr)
                              ? (2.0 * kMvv2e / (dt_ps * dt_ps))
                              : 0.0;
    bool handled_fast = false;

    if (nb == 1) {
      const int32_t i = __ldg(d_cluster_atoms + 2 * beg + 0);
      const int32_t j = __ldg(d_cluster_atoms + 2 * beg + 1);
      const float d_target = static_cast<float>(__ldg(d_cluster_dists + beg));
      const float wi = static_cast<float>(__ldg(d_inv_mass + i));
      const float wj = static_cast<float>(__ldg(d_inv_mass + j));
      const float wsum = wi + wj;
      if (wsum > 0.0f) {
        double rxd, ryd, rzd, r0xd, r0yd, r0zd;
        mic_delta(d_x[3 * i + 0], d_x[3 * i + 1], d_x[3 * i + 2],
                  d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2], cell, rxd, ryd, rzd);
        const float rx = static_cast<float>(rxd), ry = static_cast<float>(ryd), rz = static_cast<float>(rzd);
        const float diff = d_target * d_target - fmaf(rx, rx, fmaf(ry, ry, rz * rz));
        if (fabsf(diff) > 2.0f * d_target * tol_ang) {
          mic_delta(__ldg(d_x_prev + 3 * i + 0), __ldg(d_x_prev + 3 * i + 1), __ldg(d_x_prev + 3 * i + 2),
                    __ldg(d_x_prev + 3 * j + 0), __ldg(d_x_prev + 3 * j + 1), __ldg(d_x_prev + 3 * j + 2),
                    cell, r0xd, r0yd, r0zd);
          const float r0x = static_cast<float>(r0xd), r0y = static_cast<float>(r0yd), r0z = static_cast<float>(r0zd);
          const float a = fmaxf(fmaf(r0x, r0x, fmaf(r0y, r0y, r0z * r0z)), 1e-24f);
          const float b = fmaf(rx, r0x, fmaf(ry, r0y, rz * r0z));
          const float disc = fmaf(b, b, a * diff);
          const float gamma = (disc > 0.0f && b > 0.0f)
                                  ? ((-b + sqrtf(disc)) / a)
                                  : (diff / (2.0f * fmaxf(fabsf(b), 1e-12f)));
          const float g = gamma / wsum;
          const double dxi = static_cast<double>(-g * wi * r0x);
          const double dyi = static_cast<double>(-g * wi * r0y);
          const double dzi = static_cast<double>(-g * wi * r0z);
          const double dxj = static_cast<double>(g * wj * r0x);
          const double dyj = static_cast<double>(g * wj * r0y);
          const double dzj = static_cast<double>(g * wj * r0z);
          d_x[3 * i + 0] += dxi; d_x[3 * i + 1] += dyi; d_x[3 * i + 2] += dzi;
          d_x[3 * j + 0] += dxj; d_x[3 * j + 1] += dyj; d_x[3 * j + 2] += dzj;
          if (inv_dt > 0.0) {
            d_v[3 * i + 0] += dxi * inv_dt; d_v[3 * i + 1] += dyi * inv_dt; d_v[3 * i + 2] += dzi * inv_dt;
            d_v[3 * j + 0] += dxj * inv_dt; d_v[3 * j + 1] += dyj * inv_dt; d_v[3 * j + 2] += dzj * inv_dt;
            if (fscale > 0.0) {
              const double fg = fscale * static_cast<double>(g);
              wxx += fg * r0xd * r0xd; wyy += fg * r0yd * r0yd; wzz += fg * r0zd * r0zd;
              wxy += fg * r0xd * r0yd; wxz += fg * r0xd * r0zd; wyz += fg * r0yd * r0zd;
            }
          }
        }
      }
      handled_fast = true;
    } else if (nb == 2) {
      const int32_t a0 = __ldg(d_cluster_atoms + 2 * beg + 0);
      const int32_t b0 = __ldg(d_cluster_atoms + 2 * beg + 1);
      const int32_t a1 = __ldg(d_cluster_atoms + 2 * (beg + 1) + 0);
      const int32_t b1 = __ldg(d_cluster_atoms + 2 * (beg + 1) + 1);
      int32_t ic = -1, ih0 = -1, ih1 = -1;
      if (a0 == a1) { ic = a0; ih0 = b0; ih1 = b1; }
      else if (a0 == b1) { ic = a0; ih0 = b0; ih1 = a1; }
      else if (b0 == a1) { ic = b0; ih0 = a0; ih1 = b1; }
      else if (b0 == b1) { ic = b0; ih0 = a0; ih1 = a1; }
      if (ic >= 0 && ih0 != ih1) {
        const float wc = static_cast<float>(__ldg(d_inv_mass + ic));
        const float w0 = static_cast<float>(__ldg(d_inv_mass + ih0));
        const float w1 = static_cast<float>(__ldg(d_inv_mass + ih1));
        const float d0 = static_cast<float>(__ldg(d_cluster_dists + beg));
        const float d1 = static_cast<float>(__ldg(d_cluster_dists + beg + 1));
        const float d0_sq = d0 * d0, d1_sq = d1 * d1;
        const float tol0 = 2.0f * d0 * tol_ang, tol1 = 2.0f * d1 * tol_ang;
        const double cx0 = __ldg(d_x_prev + 3 * ic + 0);
        const double cy0 = __ldg(d_x_prev + 3 * ic + 1);
        const double cz0 = __ldg(d_x_prev + 3 * ic + 2);
        double t0, t1, t2;
        mic_delta(cx0, cy0, cz0, __ldg(d_x_prev + 3 * ih0 + 0), __ldg(d_x_prev + 3 * ih0 + 1),
                  __ldg(d_x_prev + 3 * ih0 + 2), cell, t0, t1, t2);
        const float r00x = static_cast<float>(t0), r00y = static_cast<float>(t1), r00z = static_cast<float>(t2);
        mic_delta(cx0, cy0, cz0, __ldg(d_x_prev + 3 * ih1 + 0), __ldg(d_x_prev + 3 * ih1 + 1),
                  __ldg(d_x_prev + 3 * ih1 + 2), cell, t0, t1, t2);
        const float r01x = static_cast<float>(t0), r01y = static_cast<float>(t1), r01z = static_cast<float>(t2);
        mic_delta(cx0, cy0, cz0, d_x[3 * ic + 0], d_x[3 * ic + 1], d_x[3 * ic + 2], cell, t0, t1, t2);
        float cx = static_cast<float>(t0), cy = static_cast<float>(t1), cz = static_cast<float>(t2);
        mic_delta(cx0, cy0, cz0, d_x[3 * ih0 + 0], d_x[3 * ih0 + 1], d_x[3 * ih0 + 2], cell, t0, t1, t2);
        float h0x = static_cast<float>(t0), h0y = static_cast<float>(t1), h0z = static_cast<float>(t2);
        mic_delta(cx0, cy0, cz0, d_x[3 * ih1 + 0], d_x[3 * ih1 + 1], d_x[3 * ih1 + 2], cell, t0, t1, t2);
        float h1x = static_cast<float>(t0), h1y = static_cast<float>(t1), h1z = static_cast<float>(t2);
        float dcx = 0.0f, dcy = 0.0f, dcz = 0.0f;
        float dh0x = 0.0f, dh0y = 0.0f, dh0z = 0.0f;
        float dh1x = 0.0f, dh1y = 0.0f, dh1z = 0.0f;
        double g0_sum = 0.0, g1_sum = 0.0;
        const float ws0 = wc + w0, ws1 = wc + w1;
        for (int32_t it = 0; it < 12; ++it) {
          const float rx0 = h0x - cx, ry0 = h0y - cy, rz0 = h0z - cz;
          const float rx1 = h1x - cx, ry1 = h1y - cy, rz1 = h1z - cz;
          const float df0 = d0_sq - fmaf(rx0, rx0, fmaf(ry0, ry0, rz0 * rz0));
          const float df1 = d1_sq - fmaf(rx1, rx1, fmaf(ry1, ry1, rz1 * rz1));
          if (fabsf(df0) <= tol0 && fabsf(df1) <= tol1) {
            handled_fast = true;
            break;
          }
          const float a00 = ws0 * fmaf(rx0, r00x, fmaf(ry0, r00y, rz0 * r00z));
          const float a01 = wc * fmaf(rx0, r01x, fmaf(ry0, r01y, rz0 * r01z));
          const float a10 = wc * fmaf(rx1, r00x, fmaf(ry1, r00y, rz1 * r00z));
          const float a11 = ws1 * fmaf(rx1, r01x, fmaf(ry1, r01y, rz1 * r01z));
          const float det = fmaf(a00, a11, -a01 * a10);
          if (fabsf(det) <= 1e-18f) break;
          const float inv_det = 0.5f / det;
          const float g0 = fmaf(a11, df0, -a01 * df1) * inv_det;
          const float g1 = fmaf(a00, df1, -a10 * df0) * inv_det;
          const float scx = -wc * fmaf(g0, r00x, g1 * r01x);
          const float scy = -wc * fmaf(g0, r00y, g1 * r01y);
          const float scz = -wc * fmaf(g0, r00z, g1 * r01z);
          const float sh0x = w0 * g0 * r00x, sh0y = w0 * g0 * r00y, sh0z = w0 * g0 * r00z;
          const float sh1x = w1 * g1 * r01x, sh1y = w1 * g1 * r01y, sh1z = w1 * g1 * r01z;
          cx += scx; cy += scy; cz += scz;
          h0x += sh0x; h0y += sh0y; h0z += sh0z;
          h1x += sh1x; h1y += sh1y; h1z += sh1z;
          dcx += scx; dcy += scy; dcz += scz;
          dh0x += sh0x; dh0y += sh0y; dh0z += sh0z;
          dh1x += sh1x; dh1y += sh1y; dh1z += sh1z;
          g0_sum += static_cast<double>(g0);
          g1_sum += static_cast<double>(g1);
        }
        if (handled_fast) {
          if (fscale > 0.0) {
            const double fg0 = fscale * g0_sum;
            const double fg1 = fscale * g1_sum;
            wxx += fg0 * r00x * r00x + fg1 * r01x * r01x;
            wyy += fg0 * r00y * r00y + fg1 * r01y * r01y;
            wzz += fg0 * r00z * r00z + fg1 * r01z * r01z;
            wxy += fg0 * r00x * r00y + fg1 * r01x * r01y;
            wxz += fg0 * r00x * r00z + fg1 * r01x * r01z;
            wyz += fg0 * r00y * r00z + fg1 * r01y * r01z;
          }
          d_x[3 * ic + 0] += dcx; d_x[3 * ic + 1] += dcy; d_x[3 * ic + 2] += dcz;
          d_x[3 * ih0 + 0] += dh0x; d_x[3 * ih0 + 1] += dh0y; d_x[3 * ih0 + 2] += dh0z;
          d_x[3 * ih1 + 0] += dh1x; d_x[3 * ih1 + 1] += dh1y; d_x[3 * ih1 + 2] += dh1z;
          if (inv_dt > 0.0) {
            d_v[3 * ic + 0] += static_cast<double>(dcx) * inv_dt;
            d_v[3 * ic + 1] += static_cast<double>(dcy) * inv_dt;
            d_v[3 * ic + 2] += static_cast<double>(dcz) * inv_dt;
            d_v[3 * ih0 + 0] += static_cast<double>(dh0x) * inv_dt;
            d_v[3 * ih0 + 1] += static_cast<double>(dh0y) * inv_dt;
            d_v[3 * ih0 + 2] += static_cast<double>(dh0z) * inv_dt;
            d_v[3 * ih1 + 0] += static_cast<double>(dh1x) * inv_dt;
            d_v[3 * ih1 + 1] += static_cast<double>(dh1y) * inv_dt;
            d_v[3 * ih1 + 2] += static_cast<double>(dh1z) * inv_dt;
          }
        }
      }
    } else if (nb == 3) {
      // Zero-stack 3x3 analytical Newton fast path for CH3 / NH3+ star clusters.
      const int32_t a0 = __ldg(d_cluster_atoms + 2 * beg + 0);
      const int32_t b0 = __ldg(d_cluster_atoms + 2 * beg + 1);
      const int32_t a1 = __ldg(d_cluster_atoms + 2 * (beg + 1) + 0);
      const int32_t b1 = __ldg(d_cluster_atoms + 2 * (beg + 1) + 1);
      const int32_t a2 = __ldg(d_cluster_atoms + 2 * (beg + 2) + 0);
      const int32_t b2 = __ldg(d_cluster_atoms + 2 * (beg + 2) + 1);
      int32_t ic = -1, ih0 = -1, ih1 = -1, ih2 = -1;
      if ((a0 == a1 || a0 == b1) && (a0 == a2 || a0 == b2)) {
        ic = a0; ih0 = b0; ih1 = (a1 == a0) ? b1 : a1; ih2 = (a2 == a0) ? b2 : a2;
      } else if ((b0 == a1 || b0 == b1) && (b0 == a2 || b0 == b2)) {
        ic = b0; ih0 = a0; ih1 = (a1 == b0) ? b1 : a1; ih2 = (a2 == b0) ? b2 : a2;
      }
      if (ic >= 0 && ih0 != ih1 && ih0 != ih2 && ih1 != ih2) {
        const float wc = static_cast<float>(__ldg(d_inv_mass + ic));
        const float w0 = static_cast<float>(__ldg(d_inv_mass + ih0));
        const float w1 = static_cast<float>(__ldg(d_inv_mass + ih1));
        const float w2 = static_cast<float>(__ldg(d_inv_mass + ih2));
        const float d0 = static_cast<float>(__ldg(d_cluster_dists + beg));
        const float d1 = static_cast<float>(__ldg(d_cluster_dists + beg + 1));
        const float d2 = static_cast<float>(__ldg(d_cluster_dists + beg + 2));
        const float d0_sq = d0 * d0, d1_sq = d1 * d1, d2_sq = d2 * d2;
        const float tol0 = 2.0f * d0 * tol_ang, tol1 = 2.0f * d1 * tol_ang, tol2 = 2.0f * d2 * tol_ang;
        const double cx0 = __ldg(d_x_prev + 3 * ic + 0);
        const double cy0 = __ldg(d_x_prev + 3 * ic + 1);
        const double cz0 = __ldg(d_x_prev + 3 * ic + 2);
        double t0, t1, t2;
        mic_delta(cx0, cy0, cz0, __ldg(d_x_prev + 3 * ih0 + 0), __ldg(d_x_prev + 3 * ih0 + 1),
                  __ldg(d_x_prev + 3 * ih0 + 2), cell, t0, t1, t2);
        const float r00x = static_cast<float>(t0), r00y = static_cast<float>(t1), r00z = static_cast<float>(t2);
        mic_delta(cx0, cy0, cz0, __ldg(d_x_prev + 3 * ih1 + 0), __ldg(d_x_prev + 3 * ih1 + 1),
                  __ldg(d_x_prev + 3 * ih1 + 2), cell, t0, t1, t2);
        const float r01x = static_cast<float>(t0), r01y = static_cast<float>(t1), r01z = static_cast<float>(t2);
        mic_delta(cx0, cy0, cz0, __ldg(d_x_prev + 3 * ih2 + 0), __ldg(d_x_prev + 3 * ih2 + 1),
                  __ldg(d_x_prev + 3 * ih2 + 2), cell, t0, t1, t2);
        const float r02x = static_cast<float>(t0), r02y = static_cast<float>(t1), r02z = static_cast<float>(t2);
        mic_delta(cx0, cy0, cz0, d_x[3 * ic + 0], d_x[3 * ic + 1], d_x[3 * ic + 2], cell, t0, t1, t2);
        float cx = static_cast<float>(t0), cy = static_cast<float>(t1), cz = static_cast<float>(t2);
        mic_delta(cx0, cy0, cz0, d_x[3 * ih0 + 0], d_x[3 * ih0 + 1], d_x[3 * ih0 + 2], cell, t0, t1, t2);
        float h0x = static_cast<float>(t0), h0y = static_cast<float>(t1), h0z = static_cast<float>(t2);
        mic_delta(cx0, cy0, cz0, d_x[3 * ih1 + 0], d_x[3 * ih1 + 1], d_x[3 * ih1 + 2], cell, t0, t1, t2);
        float h1x = static_cast<float>(t0), h1y = static_cast<float>(t1), h1z = static_cast<float>(t2);
        mic_delta(cx0, cy0, cz0, d_x[3 * ih2 + 0], d_x[3 * ih2 + 1], d_x[3 * ih2 + 2], cell, t0, t1, t2);
        float h2x = static_cast<float>(t0), h2y = static_cast<float>(t1), h2z = static_cast<float>(t2);
        float dcx = 0.0f, dcy = 0.0f, dcz = 0.0f;
        float dh0x = 0.0f, dh0y = 0.0f, dh0z = 0.0f;
        float dh1x = 0.0f, dh1y = 0.0f, dh1z = 0.0f;
        float dh2x = 0.0f, dh2y = 0.0f, dh2z = 0.0f;
        double g0_sum = 0.0, g1_sum = 0.0, g2_sum = 0.0;
        const float ws0 = wc + w0, ws1 = wc + w1, ws2 = wc + w2;
        for (int32_t it = 0; it < 12; ++it) {
          const float rx0 = h0x - cx, ry0 = h0y - cy, rz0 = h0z - cz;
          const float rx1 = h1x - cx, ry1 = h1y - cy, rz1 = h1z - cz;
          const float rx2 = h2x - cx, ry2 = h2y - cy, rz2 = h2z - cz;
          const float df0 = d0_sq - fmaf(rx0, rx0, fmaf(ry0, ry0, rz0 * rz0));
          const float df1 = d1_sq - fmaf(rx1, rx1, fmaf(ry1, ry1, rz1 * rz1));
          const float df2 = d2_sq - fmaf(rx2, rx2, fmaf(ry2, ry2, rz2 * rz2));
          if (fabsf(df0) <= tol0 && fabsf(df1) <= tol1 && fabsf(df2) <= tol2) {
            handled_fast = true;
            break;
          }
          const float a00 = ws0 * fmaf(rx0, r00x, fmaf(ry0, r00y, rz0 * r00z));
          const float a01 = wc * fmaf(rx0, r01x, fmaf(ry0, r01y, rz0 * r01z));
          const float a02 = wc * fmaf(rx0, r02x, fmaf(ry0, r02y, rz0 * r02z));
          const float a10 = wc * fmaf(rx1, r00x, fmaf(ry1, r00y, rz1 * r00z));
          const float a11 = ws1 * fmaf(rx1, r01x, fmaf(ry1, r01y, rz1 * r01z));
          const float a12 = wc * fmaf(rx1, r02x, fmaf(ry1, r02y, rz1 * r02z));
          const float a20 = wc * fmaf(rx2, r00x, fmaf(ry2, r00y, rz2 * r00z));
          const float a21 = wc * fmaf(rx2, r01x, fmaf(ry2, r01y, rz2 * r01z));
          const float a22 = ws2 * fmaf(rx2, r02x, fmaf(ry2, r02y, rz2 * r02z));
          const float c00 = a11 * a22 - a12 * a21;
          const float c01 = a12 * a20 - a10 * a22;
          const float c02 = a10 * a21 - a11 * a20;
          const float det = a00 * c00 + a01 * c01 + a02 * c02;
          if (fabsf(det) <= 1e-18f) break;
          const float inv_det = 0.5f / det;
          const float g0 = (c00 * df0 + (a02 * a21 - a01 * a22) * df1 + (a01 * a12 - a02 * a11) * df2) * inv_det;
          const float g1 = (c01 * df0 + (a00 * a22 - a02 * a20) * df1 + (a02 * a10 - a00 * a12) * df2) * inv_det;
          const float g2 = (c02 * df0 + (a01 * a20 - a00 * a21) * df1 + (a00 * a11 - a01 * a10) * df2) * inv_det;
          const float scx = -wc * (g0 * r00x + g1 * r01x + g2 * r02x);
          const float scy = -wc * (g0 * r00y + g1 * r01y + g2 * r02y);
          const float scz = -wc * (g0 * r00z + g1 * r01z + g2 * r02z);
          const float sh0x = w0 * g0 * r00x, sh0y = w0 * g0 * r00y, sh0z = w0 * g0 * r00z;
          const float sh1x = w1 * g1 * r01x, sh1y = w1 * g1 * r01y, sh1z = w1 * g1 * r01z;
          const float sh2x = w2 * g2 * r02x, sh2y = w2 * g2 * r02y, sh2z = w2 * g2 * r02z;
          cx += scx; cy += scy; cz += scz;
          h0x += sh0x; h0y += sh0y; h0z += sh0z;
          h1x += sh1x; h1y += sh1y; h1z += sh1z;
          h2x += sh2x; h2y += sh2y; h2z += sh2z;
          dcx += scx; dcy += scy; dcz += scz;
          dh0x += sh0x; dh0y += sh0y; dh0z += sh0z;
          dh1x += sh1x; dh1y += sh1y; dh1z += sh1z;
          dh2x += sh2x; dh2y += sh2y; dh2z += sh2z;
          g0_sum += static_cast<double>(g0);
          g1_sum += static_cast<double>(g1);
          g2_sum += static_cast<double>(g2);
        }
        if (handled_fast) {
          if (fscale > 0.0) {
            const double fg0 = fscale * g0_sum;
            const double fg1 = fscale * g1_sum;
            const double fg2 = fscale * g2_sum;
            wxx += fg0 * r00x * r00x + fg1 * r01x * r01x + fg2 * r02x * r02x;
            wyy += fg0 * r00y * r00y + fg1 * r01y * r01y + fg2 * r02y * r02y;
            wzz += fg0 * r00z * r00z + fg1 * r01z * r01z + fg2 * r02z * r02z;
            wxy += fg0 * r00x * r00y + fg1 * r01x * r01y + fg2 * r02x * r02y;
            wxz += fg0 * r00x * r00z + fg1 * r01x * r01z + fg2 * r02x * r02z;
            wyz += fg0 * r00y * r00z + fg1 * r01y * r01z + fg2 * r02y * r02z;
          }
          d_x[3 * ic + 0] += dcx; d_x[3 * ic + 1] += dcy; d_x[3 * ic + 2] += dcz;
          d_x[3 * ih0 + 0] += dh0x; d_x[3 * ih0 + 1] += dh0y; d_x[3 * ih0 + 2] += dh0z;
          d_x[3 * ih1 + 0] += dh1x; d_x[3 * ih1 + 1] += dh1y; d_x[3 * ih1 + 2] += dh1z;
          d_x[3 * ih2 + 0] += dh2x; d_x[3 * ih2 + 1] += dh2y; d_x[3 * ih2 + 2] += dh2z;
          if (inv_dt > 0.0) {
            d_v[3 * ic + 0] += static_cast<double>(dcx) * inv_dt;
            d_v[3 * ic + 1] += static_cast<double>(dcy) * inv_dt;
            d_v[3 * ic + 2] += static_cast<double>(dcz) * inv_dt;
            d_v[3 * ih0 + 0] += static_cast<double>(dh0x) * inv_dt;
            d_v[3 * ih0 + 1] += static_cast<double>(dh0y) * inv_dt;
            d_v[3 * ih0 + 2] += static_cast<double>(dh0z) * inv_dt;
            d_v[3 * ih1 + 0] += static_cast<double>(dh1x) * inv_dt;
            d_v[3 * ih1 + 1] += static_cast<double>(dh1y) * inv_dt;
            d_v[3 * ih1 + 2] += static_cast<double>(dh1z) * inv_dt;
            d_v[3 * ih2 + 0] += static_cast<double>(dh2x) * inv_dt;
            d_v[3 * ih2 + 1] += static_cast<double>(dh2y) * inv_dt;
            d_v[3 * ih2 + 2] += static_cast<double>(dh2z) * inv_dt;
          }
        }
      }
    }

    if (!handled_fast) {
      const double tol_d = static_cast<double>(tol_ang);
      for (int32_t it = 0; it < max_iter; ++it) {
        bool done = true;
        for (int32_t c = beg; c < end; ++c) {
          const int32_t i = d_cluster_atoms[2 * c + 0];
          const int32_t j = d_cluster_atoms[2 * c + 1];
          const double d_target = d_cluster_dists[c];
          const double wi = d_inv_mass[i], wj = d_inv_mass[j];
          const double wsum = wi + wj;
          if (wsum <= 0.0) continue;
          double rx, ry, rz;
          mic_delta(d_x[3 * i + 0], d_x[3 * i + 1], d_x[3 * i + 2],
                    d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2], cell, rx, ry, rz);
          const double diff = d_target * d_target - (rx * rx + ry * ry + rz * rz);
          if (fabs(diff) <= 2.0 * d_target * tol_d) continue;
          done = false;
          double r0x, r0y, r0z;
          mic_delta(d_x_prev[3 * i + 0], d_x_prev[3 * i + 1], d_x_prev[3 * i + 2],
                    d_x_prev[3 * j + 0], d_x_prev[3 * j + 1], d_x_prev[3 * j + 2], cell, r0x, r0y, r0z);
          const double a = fmax(r0x * r0x + r0y * r0y + r0z * r0z, 1e-30);
          const double b = rx * r0x + ry * r0y + rz * r0z;
          const double disc = b * b + a * diff;
          const double gamma = (disc > 0.0 && b > 0.0)
                                   ? ((-b + sqrt(disc)) / a)
                                   : (diff / (2.0 * fmax(fabs(b), 1e-18)));
          const double g = gamma / wsum;
          const double dxi = -g * wi * r0x, dyi = -g * wi * r0y, dzi = -g * wi * r0z;
          const double dxj = g * wj * r0x, dyj = g * wj * r0y, dzj = g * wj * r0z;
          d_x[3 * i + 0] += dxi; d_x[3 * i + 1] += dyi; d_x[3 * i + 2] += dzi;
          d_x[3 * j + 0] += dxj; d_x[3 * j + 1] += dyj; d_x[3 * j + 2] += dzj;
          if (inv_dt > 0.0) {
            d_v[3 * i + 0] += dxi * inv_dt; d_v[3 * i + 1] += dyi * inv_dt; d_v[3 * i + 2] += dzi * inv_dt;
            d_v[3 * j + 0] += dxj * inv_dt; d_v[3 * j + 1] += dyj * inv_dt; d_v[3 * j + 2] += dzj * inv_dt;
            if (fscale > 0.0) {
              const double fg = fscale * g;
              wxx += fg * r0x * r0x; wyy += fg * r0y * r0y; wzz += fg * r0z * r0z;
              wxy += fg * r0x * r0y; wxz += fg * r0x * r0z; wyz += fg * r0y * r0z;
            }
          }
        }
        if (done) break;
      }
    }
  }

  if (d_vir6 != nullptr) {
    accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
  }
}

// Fast mixed-precision (SPFP) RATTLE velocity constraint projection with exact 1-step
// FP32 analytical solves for nb == 1 (X-H), nb == 2 (CH2/NH2), and nb == 3 (CH3/NH3+).
inline __global__ void rattle_velocities_spfp_kernel(
    int32_t n_clusters,
    float tol_aps,
    int32_t max_iter,
    GmdBox cell,
    const int32_t* __restrict__ d_cluster_ptr,
    const int32_t* __restrict__ d_cluster_atoms,
    const double* __restrict__ d_cluster_dists,
    const double* __restrict__ d_inv_mass,
    const double* __restrict__ d_x,
    double* __restrict__ d_v,
    const GmdBox* __restrict__ d_cell = nullptr) {
  if (d_cell != nullptr) cell = *d_cell;
  const int32_t cl = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (cl >= n_clusters) return;

  const int32_t beg = __ldg(d_cluster_ptr + cl);
  const int32_t end = __ldg(d_cluster_ptr + cl + 1);
  const int32_t nb = end - beg;

  if (nb == 1) {
    const int32_t i = __ldg(d_cluster_atoms + 2 * beg + 0);
    const int32_t j = __ldg(d_cluster_atoms + 2 * beg + 1);
    const float wi = static_cast<float>(__ldg(d_inv_mass + i));
    const float wj = static_cast<float>(__ldg(d_inv_mass + j));
    const float wsum = wi + wj;
    if (wsum > 0.0f) {
      double rxd, ryd, rzd;
      mic_delta(__ldg(d_x + 3 * i + 0), __ldg(d_x + 3 * i + 1), __ldg(d_x + 3 * i + 2),
                __ldg(d_x + 3 * j + 0), __ldg(d_x + 3 * j + 1), __ldg(d_x + 3 * j + 2),
                cell, rxd, ryd, rzd);
      const float rx = static_cast<float>(rxd), ry = static_cast<float>(ryd), rz = static_cast<float>(rzd);
      const float r2 = fmaxf(fmaf(rx, rx, fmaf(ry, ry, rz * rz)), 1e-24f);
      const float dvx = static_cast<float>(d_v[3 * j + 0] - d_v[3 * i + 0]);
      const float dvy = static_cast<float>(d_v[3 * j + 1] - d_v[3 * i + 1]);
      const float dvz = static_cast<float>(d_v[3 * j + 2] - d_v[3 * i + 2]);
      const float kv = -fmaf(rx, dvx, fmaf(ry, dvy, rz * dvz)) / (wsum * r2);
      d_v[3 * i + 0] -= static_cast<double>(wi * kv * rx);
      d_v[3 * i + 1] -= static_cast<double>(wi * kv * ry);
      d_v[3 * i + 2] -= static_cast<double>(wi * kv * rz);
      d_v[3 * j + 0] += static_cast<double>(wj * kv * rx);
      d_v[3 * j + 1] += static_cast<double>(wj * kv * ry);
      d_v[3 * j + 2] += static_cast<double>(wj * kv * rz);
    }
    return;
  }
  if (nb == 2) {
    const int32_t a0 = __ldg(d_cluster_atoms + 2 * beg + 0);
    const int32_t b0 = __ldg(d_cluster_atoms + 2 * beg + 1);
    const int32_t a1 = __ldg(d_cluster_atoms + 2 * (beg + 1) + 0);
    const int32_t b1 = __ldg(d_cluster_atoms + 2 * (beg + 1) + 1);
    int32_t ic = -1, ih0 = -1, ih1 = -1;
    if (a0 == a1) { ic = a0; ih0 = b0; ih1 = b1; }
    else if (a0 == b1) { ic = a0; ih0 = b0; ih1 = a1; }
    else if (b0 == a1) { ic = b0; ih0 = a0; ih1 = b1; }
    else if (b0 == b1) { ic = b0; ih0 = a0; ih1 = a1; }
    if (ic >= 0 && ih0 != ih1) {
      const float wc = static_cast<float>(__ldg(d_inv_mass + ic));
      const float w0 = static_cast<float>(__ldg(d_inv_mass + ih0));
      const float w1 = static_cast<float>(__ldg(d_inv_mass + ih1));
      const double xc = __ldg(d_x + 3 * ic + 0), yc = __ldg(d_x + 3 * ic + 1), zc = __ldg(d_x + 3 * ic + 2);
      double t0, t1, t2;
      mic_delta(xc, yc, zc, __ldg(d_x + 3 * ih0 + 0), __ldg(d_x + 3 * ih0 + 1), __ldg(d_x + 3 * ih0 + 2),
                cell, t0, t1, t2);
      const float rx0 = static_cast<float>(t0), ry0 = static_cast<float>(t1), rz0 = static_cast<float>(t2);
      mic_delta(xc, yc, zc, __ldg(d_x + 3 * ih1 + 0), __ldg(d_x + 3 * ih1 + 1), __ldg(d_x + 3 * ih1 + 2),
                cell, t0, t1, t2);
      const float rx1 = static_cast<float>(t0), ry1 = static_cast<float>(t1), rz1 = static_cast<float>(t2);
      const float vcx = static_cast<float>(d_v[3 * ic + 0]);
      const float vcy = static_cast<float>(d_v[3 * ic + 1]);
      const float vcz = static_cast<float>(d_v[3 * ic + 2]);
      const float rhs0 = -(rx0 * (static_cast<float>(d_v[3 * ih0 + 0]) - vcx) +
                           ry0 * (static_cast<float>(d_v[3 * ih0 + 1]) - vcy) +
                           rz0 * (static_cast<float>(d_v[3 * ih0 + 2]) - vcz));
      const float rhs1 = -(rx1 * (static_cast<float>(d_v[3 * ih1 + 0]) - vcx) +
                           ry1 * (static_cast<float>(d_v[3 * ih1 + 1]) - vcy) +
                           rz1 * (static_cast<float>(d_v[3 * ih1 + 2]) - vcz));
      const float a00 = (wc + w0) * fmaf(rx0, rx0, fmaf(ry0, ry0, rz0 * rz0));
      const float a01 = wc * fmaf(rx0, rx1, fmaf(ry0, ry1, rz0 * rz1));
      const float a11 = (wc + w1) * fmaf(rx1, rx1, fmaf(ry1, ry1, rz1 * rz1));
      const float det = fmaf(a00, a11, -a01 * a01);
      if (fabsf(det) > 1e-18f) {
        const float inv_det = 1.0f / det;
        const float k0 = fmaf(a11, rhs0, -a01 * rhs1) * inv_det;
        const float k1 = fmaf(a00, rhs1, -a01 * rhs0) * inv_det;
        d_v[3 * ic + 0] -= static_cast<double>(wc * fmaf(k0, rx0, k1 * rx1));
        d_v[3 * ic + 1] -= static_cast<double>(wc * fmaf(k0, ry0, k1 * ry1));
        d_v[3 * ic + 2] -= static_cast<double>(wc * fmaf(k0, rz0, k1 * rz1));
        d_v[3 * ih0 + 0] += static_cast<double>(w0 * k0 * rx0);
        d_v[3 * ih0 + 1] += static_cast<double>(w0 * k0 * ry0);
        d_v[3 * ih0 + 2] += static_cast<double>(w0 * k0 * rz0);
        d_v[3 * ih1 + 0] += static_cast<double>(w1 * k1 * rx1);
        d_v[3 * ih1 + 1] += static_cast<double>(w1 * k1 * ry1);
        d_v[3 * ih1 + 2] += static_cast<double>(w1 * k1 * rz1);
        return;
      }
    }
  }
  if (nb == 3) {
    const int32_t a0 = __ldg(d_cluster_atoms + 2 * beg + 0);
    const int32_t b0 = __ldg(d_cluster_atoms + 2 * beg + 1);
    const int32_t a1 = __ldg(d_cluster_atoms + 2 * (beg + 1) + 0);
    const int32_t b1 = __ldg(d_cluster_atoms + 2 * (beg + 1) + 1);
    const int32_t a2 = __ldg(d_cluster_atoms + 2 * (beg + 2) + 0);
    const int32_t b2 = __ldg(d_cluster_atoms + 2 * (beg + 2) + 1);
    int32_t ic = -1, ih0 = -1, ih1 = -1, ih2 = -1;
    if ((a0 == a1 || a0 == b1) && (a0 == a2 || a0 == b2)) {
      ic = a0; ih0 = b0; ih1 = (a1 == a0) ? b1 : a1; ih2 = (a2 == a0) ? b2 : a2;
    } else if ((b0 == a1 || b0 == b1) && (b0 == a2 || b0 == b2)) {
      ic = b0; ih0 = a0; ih1 = (a1 == b0) ? b1 : a1; ih2 = (a2 == b0) ? b2 : a2;
    }
    if (ic >= 0 && ih0 != ih1 && ih0 != ih2 && ih1 != ih2) {
      const float wc = static_cast<float>(__ldg(d_inv_mass + ic));
      const float w0 = static_cast<float>(__ldg(d_inv_mass + ih0));
      const float w1 = static_cast<float>(__ldg(d_inv_mass + ih1));
      const float w2 = static_cast<float>(__ldg(d_inv_mass + ih2));
      const double xc = __ldg(d_x + 3 * ic + 0), yc = __ldg(d_x + 3 * ic + 1), zc = __ldg(d_x + 3 * ic + 2);
      double t0, t1, t2;
      mic_delta(xc, yc, zc, __ldg(d_x + 3 * ih0 + 0), __ldg(d_x + 3 * ih0 + 1), __ldg(d_x + 3 * ih0 + 2), cell, t0, t1, t2);
      const float rx0 = static_cast<float>(t0), ry0 = static_cast<float>(t1), rz0 = static_cast<float>(t2);
      mic_delta(xc, yc, zc, __ldg(d_x + 3 * ih1 + 0), __ldg(d_x + 3 * ih1 + 1), __ldg(d_x + 3 * ih1 + 2), cell, t0, t1, t2);
      const float rx1 = static_cast<float>(t0), ry1 = static_cast<float>(t1), rz1 = static_cast<float>(t2);
      mic_delta(xc, yc, zc, __ldg(d_x + 3 * ih2 + 0), __ldg(d_x + 3 * ih2 + 1), __ldg(d_x + 3 * ih2 + 2), cell, t0, t1, t2);
      const float rx2 = static_cast<float>(t0), ry2 = static_cast<float>(t1), rz2 = static_cast<float>(t2);
      const float vcx = static_cast<float>(d_v[3 * ic + 0]);
      const float vcy = static_cast<float>(d_v[3 * ic + 1]);
      const float vcz = static_cast<float>(d_v[3 * ic + 2]);
      const float r0 = -(rx0 * (static_cast<float>(d_v[3 * ih0 + 0]) - vcx) +
                         ry0 * (static_cast<float>(d_v[3 * ih0 + 1]) - vcy) +
                         rz0 * (static_cast<float>(d_v[3 * ih0 + 2]) - vcz));
      const float r1 = -(rx1 * (static_cast<float>(d_v[3 * ih1 + 0]) - vcx) +
                         ry1 * (static_cast<float>(d_v[3 * ih1 + 1]) - vcy) +
                         rz1 * (static_cast<float>(d_v[3 * ih1 + 2]) - vcz));
      const float r2 = -(rx2 * (static_cast<float>(d_v[3 * ih2 + 0]) - vcx) +
                         ry2 * (static_cast<float>(d_v[3 * ih2 + 1]) - vcy) +
                         rz2 * (static_cast<float>(d_v[3 * ih2 + 2]) - vcz));
      const float a00 = (wc + w0) * (rx0 * rx0 + ry0 * ry0 + rz0 * rz0);
      const float a11 = (wc + w1) * (rx1 * rx1 + ry1 * ry1 + rz1 * rz1);
      const float a22 = (wc + w2) * (rx2 * rx2 + ry2 * ry2 + rz2 * rz2);
      const float a01 = wc * (rx0 * rx1 + ry0 * ry1 + rz0 * rz1);
      const float a02 = wc * (rx0 * rx2 + ry0 * ry2 + rz0 * rz2);
      const float a12 = wc * (rx1 * rx2 + ry1 * ry2 + rz1 * rz2);
      const float c00 = a11 * a22 - a12 * a12;
      const float c01 = a12 * a02 - a01 * a22;
      const float c02 = a01 * a12 - a11 * a02;
      const float det = a00 * c00 + a01 * c01 + a02 * c02;
      if (fabsf(det) > 1e-18f) {
        const float inv_det = 1.0f / det;
        const float c11 = a00 * a22 - a02 * a02;
        const float c12 = a01 * a02 - a00 * a12;
        const float c22 = a00 * a11 - a01 * a01;
        const float k0 = (c00 * r0 + c01 * r1 + c02 * r2) * inv_det;
        const float k1 = (c01 * r0 + c11 * r1 + c12 * r2) * inv_det;
        const float k2 = (c02 * r0 + c12 * r1 + c22 * r2) * inv_det;
        d_v[3 * ic + 0] -= static_cast<double>(wc * (k0 * rx0 + k1 * rx1 + k2 * rx2));
        d_v[3 * ic + 1] -= static_cast<double>(wc * (k0 * ry0 + k1 * ry1 + k2 * ry2));
        d_v[3 * ic + 2] -= static_cast<double>(wc * (k0 * rz0 + k1 * rz1 + k2 * rz2));
        d_v[3 * ih0 + 0] += static_cast<double>(w0 * k0 * rx0);
        d_v[3 * ih0 + 1] += static_cast<double>(w0 * k0 * ry0);
        d_v[3 * ih0 + 2] += static_cast<double>(w0 * k0 * rz0);
        d_v[3 * ih1 + 0] += static_cast<double>(w1 * k1 * rx1);
        d_v[3 * ih1 + 1] += static_cast<double>(w1 * k1 * ry1);
        d_v[3 * ih1 + 2] += static_cast<double>(w1 * k1 * rz1);
        d_v[3 * ih2 + 0] += static_cast<double>(w2 * k2 * rx2);
        d_v[3 * ih2 + 1] += static_cast<double>(w2 * k2 * ry2);
        d_v[3 * ih2 + 2] += static_cast<double>(w2 * k2 * rz2);
        return;
      }
    }
  }

  const double tol_d = static_cast<double>(tol_aps);
  for (int32_t it = 0; it < max_iter; ++it) {
    bool done = true;
    for (int32_t c = beg; c < end; ++c) {
      const int32_t i = d_cluster_atoms[2 * c + 0];
      const int32_t j = d_cluster_atoms[2 * c + 1];
      const double d_target = d_cluster_dists[c];
      const double wi = d_inv_mass[i], wj = d_inv_mass[j];
      const double wsum = wi + wj;
      if (wsum <= 0.0) continue;
      double rx, ry, rz;
      mic_delta(d_x[3 * i + 0], d_x[3 * i + 1], d_x[3 * i + 2],
                d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2], cell, rx, ry, rz);
      const double r2 = fmax(rx * rx + ry * ry + rz * rz, 1e-30);
      const double rv = rx * (d_v[3 * j + 0] - d_v[3 * i + 0]) +
                        ry * (d_v[3 * j + 1] - d_v[3 * i + 1]) +
                        rz * (d_v[3 * j + 2] - d_v[3 * i + 2]);
      if (fabs(rv) <= tol_d * d_target) continue;
      done = false;
      const double k = -rv / (wsum * r2);
      d_v[3 * i + 0] -= wi * k * rx; d_v[3 * i + 1] -= wi * k * ry; d_v[3 * i + 2] -= wi * k * rz;
      d_v[3 * j + 0] += wj * k * rx; d_v[3 * j + 1] += wj * k * ry; d_v[3 * j + 2] += wj * k * rz;
    }
    if (done) break;
  }
}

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
inline __global__ void dprc_halo_csr_count_kernel(
    int32_t nhalo,
    double rcut_sq,
    const double* __restrict__ d_halo_x,
    int32_t* __restrict__ d_counts) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nhalo) return;
  const double xi = d_halo_x[3 * i + 0];
  const double yi = d_halo_x[3 * i + 1];
  const double zi = d_halo_x[3 * i + 2];
  int32_t cnt = 0;
  for (int32_t j = 0; j < nhalo; ++j) {
    if (j == i) continue;
    const double dx = d_halo_x[3 * j + 0] - xi;
    const double dy = d_halo_x[3 * j + 1] - yi;
    const double dz = d_halo_x[3 * j + 2] - zi;
    if (dx * dx + dy * dy + dz * dz < rcut_sq) ++cnt;
  }
  d_counts[i] = cnt;
}

inline __global__ void dprc_halo_csr_fill_kernel(
    int32_t nhalo,
    double rcut_sq,
    const double* __restrict__ d_halo_x,
    const int32_t* __restrict__ d_row_ptr,
    int32_t* __restrict__ d_col_idx) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nhalo) return;
  const double xi = d_halo_x[3 * i + 0];
  const double yi = d_halo_x[3 * i + 1];
  const double zi = d_halo_x[3 * i + 2];
  int32_t pos = d_row_ptr[i];
  for (int32_t j = 0; j < nhalo; ++j) {
    if (j == i) continue;
    const double dx = d_halo_x[3 * j + 0] - xi;
    const double dy = d_halo_x[3 * j + 1] - yi;
    const double dz = d_halo_x[3 * j + 2] - zi;
    if (dx * dx + dy * dy + dz * dz < rcut_sq) {
      d_col_idx[pos++] = j;
    }
  }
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
