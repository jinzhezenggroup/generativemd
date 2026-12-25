// SPDX-License-Identifier: MIT
// Pure-CUDA GPU-resident MD kernels for gqc-md (zero Kokkos, zero LAMMPS, zero LibTorch).
// Implements:
//   1. Periodic coordinate wrapping + x_hold snapshot
//   2. Multi-image periodic ghost halo construction (exact for both large and small boxes)
//   3. O(N) counting-sort 3D cell list + 1-warp-per-atom coalesced CSR neighbor builder
//   4. Fused ghost coordinate update + force buffer zeroing for ago > 0 steps
//   5. Strict FP64 Velocity Verlet integration + inline skin displacement detection
//   6. Kinetic energy reduction + Bussi CSVR / Langevin thermostats

#ifndef GQC_MD_KERNELS_CUH
#define GQC_MD_KERNELS_CUH

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace gqc_md {

// Exact LAMMPS `metal` unit conversion constants (CODATA 2018):
//   Force: eV / Angstrom, Mass: g/mol (amu), Time: ps, Length: Angstrom, Velocity: Angstrom/ps.
//   dv = (dt_ps * kFtm2v / mass) * force
//   KE = 0.5 * kMvv2e * sum(mass * v^2) [eV]
constexpr double kMvv2e = 1.0364269656262174e-4;
constexpr double kFtm2v = 1.0 / kMvv2e;  // 9648.533212331002
constexpr double kBoltzEv = 8.617333262145179e-5;

// Wrap local coordinates into [lo, hi), snapshot x_hold for skin tracking,
// and ensure 1-based local tags d_tag[i] = i + 1 for single-rank force folding.
__global__ void wrap_and_hold_kernel(
    int32_t nlocal,
    double lx, double ly, double lz,
    double lox, double loy, double loz,
    double* __restrict__ d_x,
    double* __restrict__ d_x_hold,
    int32_t* __restrict__ d_tag) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;

  double x = d_x[3 * i + 0];
  double y = d_x[3 * i + 1];
  double z = d_x[3 * i + 2];

  x -= lx * floor((x - lox) / lx);
  y -= ly * floor((y - loy) / ly);
  z -= lz * floor((z - loz) / lz);

  // Guard floating-point edge case where floor rounding lands at exactly hi.
  if (x >= lox + lx) x -= lx;
  if (y >= loy + ly) y -= ly;
  if (z >= loz + lz) z -= lz;

  d_x[3 * i + 0] = x;
  d_x[3 * i + 1] = y;
  d_x[3 * i + 2] = z;
  d_x_hold[3 * i + 0] = x;
  d_x_hold[3 * i + 1] = y;
  d_x_hold[3 * i + 2] = z;
  d_tag[i] = i + 1;
}

// Helper: test whether an atom at u = x - lo in [0, L) shifted by s*L lies
// within r_list of the primary periodic box [0, L).
__device__ __forceinline__ bool image_in_slab(double u, double L, int s, double r_list) {
  if (s == 0) return true;
  if (s > 0) return (u + static_cast<double>(s - 1) * L) < r_list;
  return ((L - u) + static_cast<double>(-s - 1) * L) < r_list;
}

// Pass 1 of periodic ghost builder: count periodic images needed per local atom.
__global__ void count_ghosts_kernel(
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

// Pass 2 of periodic ghost builder: populate ghost coords, types, tags, and owner/shift metadata.
__global__ void fill_ghosts_kernel(
    int32_t nlocal,
    double lx, double ly, double lz,
    double lox, double loy, double loz,
    int32_t nix, int32_t niy, int32_t niz,
    double r_list,
    double* __restrict__ d_x,
    int32_t* __restrict__ d_type,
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
  const int32_t ti = d_type[i];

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
        d_type[g] = ti;
        d_tag[g] = i + 1;
        ++off;
      }
    }
  }
}

// Fast O(N) cell-list counting pass over all local + ghost atoms.
__global__ void count_cells_kernel(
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

// Scatter atoms into contiguous cell-ordered float4 buffer (x, y, z, orig_idx_bits)
// for 100% coalesced 128-byte warp reads during CSR neighbor construction.
__global__ void scatter_cells_kernel(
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

// 1-warp-per-atom Pass 1: count candidate neighbors within r_list_f across 27 cells.
// Coalesced float4 reads + warp ballot eliminate atomic contention completely.
template <int kWarpsPerBlk>
__global__ void __launch_bounds__(kWarpsPerBlk * 32) count_nlist_warp_kernel(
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
      // Cells along x in [xlo..xhi] are contiguous in memory, so we inspect
      // the merged range [d_cell_start[base+xlo], d_cell_start[base+xhi+1]) in ONE loop!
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
  // Warp reduction
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    cnt += __shfl_down_sync(0xFFFFFFFFu, cnt, offset);
  }
  if (lane == 0) {
    d_counts[i] = cnt;
  }
}

// 1-warp-per-atom Pass 2: fill CSR d_col_idx with warp ballot prefix sums.
template <int kWarpsPerBlk>
__global__ void __launch_bounds__(kWarpsPerBlk * 32) fill_nlist_warp_kernel(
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

// Velocity Verlet first half-step + inline neighbor-list skin displacement check.
// Sets *d_need_rebuild = 1 if any atom moved farther than half_skin since last rebuild.
__global__ void verlet_half1_kernel(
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
      // Non-atomic store of 1 is race-free on CUDA when every writer writes the same value.
      *d_need_rebuild = 1;
    }
  }
}

// Fused ago > 0 step preparation:
//   - Updates periodic ghost positions from local owners + saved box image shifts
//   - Zeroes the entire force buffer d_f[0..3*nall) prior to eval_device accumulation
__global__ void update_ghosts_and_zero_f_kernel(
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

// Velocity Verlet second half-step: v += 0.5 * dt * FTM2V / m * f.
__global__ void verlet_half2_kernel(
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

// Compute total kinetic energy in eV via warp + block reduction into *d_ke_out.
__global__ void kinetic_energy_kernel(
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

// Uniform velocity rescaling (used by Bussi CSVR thermostat).
__global__ void scale_velocities_kernel(
    int32_t nlocal,
    double alpha,
    double* __restrict__ d_v) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  d_v[3 * i + 0] *= alpha;
  d_v[3 * i + 1] *= alpha;
  d_v[3 * i + 2] *= alpha;
}

// Fast counter-based SplitMix64 hash -> uniform (0, 1] for Langevin thermostat.
__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__device__ __forceinline__ double u01(uint64_t h) {
  return (static_cast<double>(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

// Ornstein-Uhlenbeck Langevin velocity update (full step friction exp(-dt/tau)).
__global__ void langevin_kernel(
    int32_t nlocal,
    uint64_t step_seed,
    double c1,         // exp(-dt / tau)
    double c2_base,    // sqrt((1 - c1^2) * kB * T / kMvv2e)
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

}  // namespace gqc_md

#endif  // GQC_MD_KERNELS_CUH
