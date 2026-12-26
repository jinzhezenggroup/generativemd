// SPDX-License-Identifier: MIT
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

namespace gmd {

// Exact CODATA 2018 `metal` unit conversion constants:
//   Length: Angstrom, Energy: eV, Force: eV/Angstrom, Mass: amu (g/mol),
//   Time: ps, Velocity: Angstrom/ps, Charge: elementary charge e.
constexpr double kMvv2e = 1.0364269656262174e-4;
constexpr double kFtm2v = 1.0 / kMvv2e;            // 9648.533212331002
constexpr double kBoltzEv = 8.617333262145179e-5;  // eV / K
constexpr double kCoulombEvAng = 14.39964547842567;
constexpr double kEvAng3ToBar = 1602176.634;       // 1 eV / A^3 in bar
constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoOverSqrtPi = 1.12837916709551257390;

// Minimum-image displacement dr = r_b - r_a under orthogonal PBC flags.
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

__device__ __forceinline__ void accum_energy_warp(double e, double* __restrict__ d_pe) {
  for (int off = 16; off > 0; off >>= 1) {
    e += __shfl_down_sync(0xFFFFFFFFu, e, off);
  }
  if ((threadIdx.x & 31) == 0 && d_pe != nullptr) {
    atomicAdd(d_pe, e);
  }
}

// Wrap local coordinates into [lo, hi) on periodic axes, snapshot x_hold for skin tracking,
// and assign 1-based local tags d_tag[i] = i + 1 for single-rank ghost force folding.
inline __global__ void wrap_and_hold_kernel(
    int32_t nlocal,
    double lx, double ly, double lz,
    double lox, double loy, double loz,
    int32_t px, int32_t py, int32_t pz,
    double* __restrict__ d_x,
    double* __restrict__ d_x_hold,
    int32_t* __restrict__ d_tag) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;

  double x = d_x[3 * i + 0];
  double y = d_x[3 * i + 1];
  double z = d_x[3 * i + 2];

  if (px && lx > 0.0) {
    x -= lx * floor((x - lox) / lx);
    if (x >= lox + lx) x -= lx;
  }
  if (py && ly > 0.0) {
    y -= ly * floor((y - loy) / ly);
    if (y >= loy + ly) y -= ly;
  }
  if (pz && lz > 0.0) {
    z -= lz * floor((z - loz) / lz);
    if (z >= loz + lz) z -= lz;
  }

  d_x[3 * i + 0] = x;
  d_x[3 * i + 1] = y;
  d_x[3 * i + 2] = z;
  d_x_hold[3 * i + 0] = x;
  d_x_hold[3 * i + 1] = y;
  d_x_hold[3 * i + 2] = z;
  d_tag[i] = i + 1;
}

__device__ __forceinline__ bool image_in_slab(double u, double L, int s, double r_list) {
  if (s == 0) return true;
  if (s > 0) return (u + static_cast<double>(s - 1) * L) < r_list;
  return ((L - u) + static_cast<double>(-s - 1) * L) < r_list;
}

inline __global__ void count_ghosts_kernel(
    int32_t nlocal,
    double lx, double ly, double lz,
    double lox, double loy, double loz,
    int32_t nix, int32_t niy, int32_t niz,
    double r_list,
    const double* __restrict__ d_x,
    int32_t* __restrict__ d_ghost_counts) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;

  const double ux = d_x[3 * i + 0] - lox;
  const double uy = d_x[3 * i + 1] - loy;
  const double uz = d_x[3 * i + 2] - loz;
  const double r_pad = r_list + 1e-6;

  int32_t cnt = 0;
  for (int sz = -niz; sz <= niz; ++sz) {
    if (!image_in_slab(uz, lz, sz, r_pad)) continue;
    for (int sy = -niy; sy <= niy; ++sy) {
      if (!image_in_slab(uy, ly, sy, r_pad)) continue;
      for (int sx = -nix; sx <= nix; ++sx) {
        if (sx == 0 && sy == 0 && sz == 0) continue;
        if (!image_in_slab(ux, lx, sx, r_pad)) continue;
        ++cnt;
      }
    }
  }
  d_ghost_counts[i] = cnt;
}

inline __global__ void fill_ghosts_kernel(
    int32_t nlocal,
    double lx, double ly, double lz,
    double lox, double loy, double loz,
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
  const double ux = xi - lox;
  const double uy = yi - loy;
  const double uz = zi - loz;
  const double r_pad = r_list + 1e-6;
  const int32_t ti = d_sys_type[i];

  int32_t off = d_ghost_offsets[i];
  for (int sz = -niz; sz <= niz; ++sz) {
    if (!image_in_slab(uz, lz, sz, r_pad)) continue;
    for (int sy = -niy; sy <= niy; ++sy) {
      if (!image_in_slab(uy, ly, sy, r_pad)) continue;
      for (int sx = -nix; sx <= nix; ++sx) {
        if (sx == 0 && sy == 0 && sz == 0) continue;
        if (!image_in_slab(ux, lx, sx, r_pad)) continue;
        const int32_t g = nlocal + off;
        d_ghost_owner[off] = i;
        d_ghost_shift[off] = make_int4(sx, sy, sz, 0);
        d_x[3 * g + 0] = xi + static_cast<double>(sx) * lx;
        d_x[3 * g + 1] = yi + static_cast<double>(sy) * ly;
        d_x[3 * g + 2] = zi + static_cast<double>(sz) * lz;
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
    int32_t* __restrict__ d_need_rebuild) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;

  const double dtfm = half_dt_ftm2v * d_inv_mass[i];
  const double vx = d_v[3 * i + 0] + dtfm * d_f[3 * i + 0];
  const double vy = d_v[3 * i + 1] + dtfm * d_f[3 * i + 1];
  const double vz = d_v[3 * i + 2] + dtfm * d_f[3 * i + 2];

  const double xn = d_x[3 * i + 0] + dt_ps * vx;
  const double yn = d_x[3 * i + 1] + dt_ps * vy;
  const double zn = d_x[3 * i + 2] + dt_ps * vz;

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

inline __global__ void update_ghosts_and_zero_f_kernel(
    int32_t nlocal,
    int32_t nall,
    double lx, double ly, double lz,
    const int32_t* __restrict__ d_ghost_owner,
    const int4* __restrict__ d_ghost_shift,
    double* __restrict__ d_x,
    double* __restrict__ d_f) {
  const int32_t a = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (a >= nall) return;

  d_f[3 * a + 0] = 0.0;
  d_f[3 * a + 1] = 0.0;
  d_f[3 * a + 2] = 0.0;

  if (a >= nlocal) {
    const int32_t g_idx = a - nlocal;
    const int32_t owner = d_ghost_owner[g_idx];
    const int4 s = d_ghost_shift[g_idx];
    d_x[3 * a + 0] = d_x[3 * owner + 0] + static_cast<double>(s.x) * lx;
    d_x[3 * a + 1] = d_x[3 * owner + 1] + static_cast<double>(s.y) * ly;
    d_x[3 * a + 2] = d_x[3 * owner + 2] + static_cast<double>(s.z) * lz;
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

// Isotropic C-rescale barostat coordinate + velocity affine scaling around box origin lo.
inline __global__ void affine_scale_box_kernel(
    int32_t nlocal,
    double lox, double loy, double loz,
    double mu,
    double inv_mu,
    double* __restrict__ d_x,
    double* __restrict__ d_v) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  d_x[3 * i + 0] = lox + mu * (d_x[3 * i + 0] - lox);
  d_x[3 * i + 1] = loy + mu * (d_x[3 * i + 1] - loy);
  d_x[3 * i + 2] = loz + mu * (d_x[3 * i + 2] - loz);
  d_v[3 * i + 0] *= inv_mu;
  d_v[3 * i + 1] *= inv_mu;
  d_v[3 * i + 2] *= inv_mu;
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
    double lx, double ly, double lz,
    int32_t px, int32_t py, int32_t pz,
    const int32_t* __restrict__ d_bond_atoms,
    const double* __restrict__ d_bond_params,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6) {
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
              lx, ly, lz, px, py, pz, dx, dy, dz);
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
    double lx, double ly, double lz,
    int32_t px, int32_t py, int32_t pz,
    const int32_t* __restrict__ d_angle_atoms,
    const double* __restrict__ d_angle_params,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6) {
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
              lx, ly, lz, px, py, pz, ux, uy, uz);
    mic_delta(d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
              d_x[3 * k + 0], d_x[3 * k + 1], d_x[3 * k + 2],
              lx, ly, lz, px, py, pz, wx, wy, wz);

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
    double lx, double ly, double lz,
    int32_t px, int32_t py, int32_t pz,
    const int32_t* __restrict__ d_dih_atoms,
    const double* __restrict__ d_dih_params,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6) {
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
              lx, ly, lz, px, py, pz, b1x, b1y, b1z);
    mic_delta(d_x[3 * j + 0], d_x[3 * j + 1], d_x[3 * j + 2],
              d_x[3 * k + 0], d_x[3 * k + 1], d_x[3 * k + 2],
              lx, ly, lz, px, py, pz, b2x, b2y, b2z);
    mic_delta(d_x[3 * k + 0], d_x[3 * k + 1], d_x[3 * k + 2],
              d_x[3 * l + 0], d_x[3 * l + 1], d_x[3 * l + 2],
              lx, ly, lz, px, py, pz, b3x, b3y, b3z);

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

__device__ __forceinline__ void combine_lj(
    int32_t comb_rule, double si, double sj, double ei, double ej,
    double& sig, double& eps) {
  sig = (comb_rule == 1) ? sqrt(si * sj) : 0.5 * (si + sj);
  eps = sqrt(ei * ej);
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
    double lx, double ly, double lz,
    int32_t px, int32_t py, int32_t pz,
    const int32_t* __restrict__ d_vsite_types,
    const int32_t* __restrict__ d_vsite_atoms,
    const double* __restrict__ d_vsite_params,
    double* __restrict__ d_x,
    double* __restrict__ d_x_hold) {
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
            lx, ly, lz, px, py, pz, u1x, u1y, u1z);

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
              lx, ly, lz, px, py, pz, u2x, u2y, u2z);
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
              lx, ly, lz, px, py, pz, u2x, u2y, u2z);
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
    double lx, double ly, double lz,
    int32_t px, int32_t py, int32_t pz,
    const int32_t* __restrict__ d_vsite_types,
    const int32_t* __restrict__ d_vsite_atoms,
    const double* __restrict__ d_vsite_params,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_vir6) {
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
              lx, ly, lz, px, py, pz, u1x, u1y, u1z);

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
                lx, ly, lz, px, py, pz, u2x, u2y, u2z);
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

// Explicit 1-4 scaled LJ 12-6 + Coulomb interactions via minimum image.
inline __global__ void pairs14_kernel(
    int32_t n_pairs14,
    int32_t comb_rule,
    int32_t n_lj_types,
    const int32_t* __restrict__ d_atom_lj_type,
    const double* __restrict__ d_lj_sig_tab,
    const double* __restrict__ d_lj_eps_tab,
    double lx, double ly, double lz,
    int32_t px, int32_t py, int32_t pz,
    const int32_t* __restrict__ d_p14_atoms,
    const double* __restrict__ d_p14_scales,
    const double* __restrict__ d_q,
    const double* __restrict__ d_sigma,
    const double* __restrict__ d_epsilon,
    const double* __restrict__ d_x,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6) {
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
              lx, ly, lz, px, py, pz, dx, dy, dz);
    const double r2 = fmax(dx * dx + dy * dy + dz * dz, 1e-24);
    const double inv_r2 = 1.0 / r2;
    const double inv_r = sqrt(inv_r2);

    double sig, eps;
    lookup_lj_dev(comb_rule, n_lj_types, d_atom_lj_type, d_lj_sig_tab, d_lj_eps_tab,
                  d_sigma, d_epsilon, i, j, sig, eps);
    eps *= s_lj;

    double f_over_r = 0.0;  // scalar multiplier on (r_j - r_i) for F_j
    if (eps > 0.0 && sig > 0.0) {
      const double sr2 = (sig * sig) * inv_r2;
      const double sr6 = sr2 * sr2 * sr2;
      const double sr12 = sr6 * sr6;
      e += 4.0 * eps * (sr12 - sr6);
      f_over_r += 24.0 * eps * (2.0 * sr12 - sr6) * inv_r2;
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

// Bulk nonbonded full-CSR kernel: C^1 shifted-force LJ 12-6 + Wolf/Fennell DSF electrostatics
// with sorted per-atom intramolecular exclusion CSR (skips 1-2, 1-3, and 1-4 pairs).
// Because our CSR neighbor list is full (both i->j and j->i over local+ghost), each central
// local atom i accumulates 0.5 * u_ij, 1.0 * F_i (no atomicAdd contention!), and 0.5 * virial!
inline __global__ void nonbonded_csr_dsf_kernel(
    int32_t nlocal,
    int32_t comb_rule,
    int32_t coul_method,
    int32_t disp_lrc,
    int32_t n_lj_types,
    const int32_t* __restrict__ d_atom_lj_type,
    const double* __restrict__ d_lj_sig_tab,
    const double* __restrict__ d_lj_eps_tab,
    double lx, double ly, double lz,
    int32_t px, int32_t py, int32_t pz,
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
    double* __restrict__ d_vir6) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double ei_acc = 0.0;
  double wxx = 0.0, wyy = 0.0, wzz = 0.0, wxy = 0.0, wxz = 0.0, wyz = 0.0;

  if (i < nlocal) {
    const double xi = d_x[3 * i + 0];
    const double yi = d_x[3 * i + 1];
    const double zi = d_x[3 * i + 2];
    const int32_t owner_i = d_tag ? (d_tag[i] - 1) : i;
    const double qi = d_q[owner_i];

    const double rcut2 = rcut * rcut;
    const double inv_rc = 1.0 / rcut;
    const double inv_rc2 = inv_rc * inv_rc;
    const double erfc_arc = (coul_method == 1) ? 0.0 : erfc(alpha * rcut);
    const double A_rc = (coul_method == 1) ? 0.0 : (erfc_arc * inv_rc);
    const double B_rc =
        (coul_method == 1)
            ? 0.0
            : (erfc_arc * inv_rc2 +
               kTwoOverSqrtPi * alpha * exp(-alpha * alpha * rcut2) * inv_rc);

    const int32_t ex_beg = d_excl_row_ptr ? d_excl_row_ptr[owner_i] : 0;
    const int32_t ex_end = d_excl_row_ptr ? d_excl_row_ptr[owner_i + 1] : 0;

    double fix = 0.0, fiy = 0.0, fiz = 0.0;
    const int32_t beg = d_row_ptr[i];
    const int32_t end = d_row_ptr[i + 1];

    for (int32_t e = beg; e < end; ++e) {
      const int32_t j = d_col_idx[e];
      const double dx = d_x[3 * j + 0] - xi;
      const double dy = d_x[3 * j + 1] - yi;
      const double dz = d_x[3 * j + 2] - zi;
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 >= rcut2 || r2 <= 1e-24) continue;

      const int32_t owner_j = d_tag[j] - 1;
      // Exclude intramolecular 1-2, 1-3, and 1-4 partners on the nearest periodic image only.
      const bool nearest_img =
          (!px || fabs(dx) <= 0.5 * lx + 1e-6) &&
          (!py || fabs(dy) <= 0.5 * ly + 1e-6) &&
          (!pz || fabs(dz) <= 0.5 * lz + 1e-6);
      bool excluded = false;
      if (nearest_img) {
        for (int32_t k = ex_beg; k < ex_end; ++k) {
          const int32_t ex_j = d_excl_col_idx[k];
          if (ex_j == owner_j) {
            excluded = true;
            break;
          }
          if (ex_j > owner_j) break;
        }
      }
      if (excluded) continue;

      const double r = sqrt(r2);
      const double inv_r = 1.0 / r;
      const double inv_r2 = inv_r * inv_r;

      double sig, eps;
      lookup_lj_dev(comb_rule, n_lj_types, d_atom_lj_type, d_lj_sig_tab, d_lj_eps_tab,
                    d_sigma, d_epsilon, owner_i, owner_j, sig, eps);

      double u_pair = 0.0;
      double f_mag_over_r = 0.0;  // (-du/dr) / r (positive = repulsive)

      if (eps > 0.0 && sig > 0.0) {
        const double sr2 = (sig * sig) * inv_r2;
        const double sr6 = sr2 * sr2 * sr2;
        const double sr12 = sr6 * sr6;

        const double sc2 = (sig * sig) * inv_rc2;
        const double sc6 = sc2 * sc2 * sc2;
        const double sc12 = sc6 * sc6;

        if (disp_lrc) {
          u_pair += 4.0 * eps * (sr12 - sr6 - sc12 + sc6);
          f_mag_over_r += 24.0 * eps * (2.0 * sr12 - sr6) * inv_r2;
        } else {
          const double u_r = 4.0 * eps * (sr12 - sr6);
          const double u_rc = 4.0 * eps * (sc12 - sc6);
          const double f_rc = 24.0 * eps * (2.0 * sc12 - sc6) * inv_rc;  // -du/dr at r_c
          const double f_r = 24.0 * eps * (2.0 * sr12 - sr6) * inv_r;
          u_pair += u_r - u_rc + (r - rcut) * f_rc;
          f_mag_over_r += (f_r - f_rc) * inv_r;
        }
      }

      const double qq = kCoulombEvAng * qi * d_q[owner_j];
      if (qq != 0.0) {
        const double erfc_ar = erfc(alpha * r);
        const double A_r = erfc_ar * inv_r;
        const double B_r =
            erfc_ar * inv_r2 + kTwoOverSqrtPi * alpha * exp(-alpha * alpha * r2) * inv_r;
        u_pair += qq * (A_r - A_rc + (r - rcut) * B_rc);
        f_mag_over_r += qq * (B_r - B_rc) * inv_r;
      }

      // dx = x_j - x_i, so repulsive force on i points along -dx:
      const double dfx = -f_mag_over_r * dx;
      const double dfy = -f_mag_over_r * dy;
      const double dfz = -f_mag_over_r * dz;
      fix += dfx;
      fiy += dfy;
      fiz += dfz;
      ei_acc += 0.5 * u_pair;

      if (d_vir6 != nullptr) {
        // r_ij = r_i - r_j = -dx, so 0.5 * (r_i - r_j) x F_i = 0.5 * (-dx) * dfx
        wxx += -0.5 * dx * dfx;
        wyy += -0.5 * dy * dfy;
        wzz += -0.5 * dz * dfz;
        wxy += -0.5 * dx * dfy;
        wxz += -0.5 * dx * dfz;
        wyz += -0.5 * dy * dfz;
      }
    }

    d_f[3 * i + 0] += fix;
    d_f[3 * i + 1] += fiy;
    d_f[3 * i + 2] += fiz;
  }

  if (d_pe != nullptr) accum_energy_warp(ei_acc, d_pe);
  if (d_vir6 != nullptr) accum_virial6_block(wxx, wyy, wzz, wxy, wxz, wyz, d_vir6);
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
    double lx, double ly, double lz,
    int32_t px, int32_t py, int32_t pz,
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
              lx, ly, lz, px, py, pz, dx, dy, dz);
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
              lx, ly, lz, px, py, pz, ux, uy, uz);
    mic_delta(d_x[3 * a1 + 0], d_x[3 * a1 + 1], d_x[3 * a1 + 2],
              d_x[3 * a2 + 0], d_x[3 * a2 + 1], d_x[3 * a2 + 2],
              lx, ly, lz, px, py, pz, wx, wy, wz);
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
              lx, ly, lz, px, py, pz, b1x, b1y, b1z);
    mic_delta(d_x[3 * a1 + 0], d_x[3 * a1 + 1], d_x[3 * a1 + 2],
              d_x[3 * a2 + 0], d_x[3 * a2 + 1], d_x[3 * a2 + 2],
              lx, ly, lz, px, py, pz, b2x, b2y, b2z);
    mic_delta(d_x[3 * a2 + 0], d_x[3 * a2 + 1], d_x[3 * a2 + 2],
              d_x[3 * a3 + 0], d_x[3 * a3 + 1], d_x[3 * a3 + 2],
              lx, ly, lz, px, py, pz, b3x, b3y, b3z);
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

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_KERNELS_CUH
