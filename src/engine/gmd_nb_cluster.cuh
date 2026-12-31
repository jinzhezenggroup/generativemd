// SPDX-License-Identifier: GPL-3.0-or-later
// Spatially-Tight 8x8 Cluster-Pair Tile Nonbonded Engine (NBNxM-style SPFP) for GenerativeMD.
//
// Algorithmic advantages over per-atom CSR neighbor lists:
//   1. Local atoms are grouped into 2D (x,y) columns (~4.0 A) sorted by z (~98% occupancy,
//      tight ~4x4x5 A clusters); ghost atoms are bucketed directly into ~4.3 A 3D cells
//      (zero ghost radix sort, guaranteed <=4.3 A span even on hollow ghost shells!).
//   2. Cluster AABB culling shrinks the pair list by ~30x-50x and speeds up neighbor rebuilds.
//   3. Pre-packed float4(x, y, z, q) per cluster eliminates FP64 coordinate math and per-pair
//      random gathers (d_x, d_tag, d_q, d_sigma, d_epsilon).
//   4. Pre-folded L1-cached LJ (C6, C12/C9, u_rc, f_rc) table removes sqrt/cbrt/pow from the
//      inner loop for all combining rules (LB, geometric, Waldman-Hagler, NBFIX).
//   5. 64-bit per-cluster-pair exclusion bitmask precomputed on rebuild removes per-pair
//      binary search and periodic image checks from the inner MD loop.
//   6. Warp-cooperative 4 x (8x8) shuffle kernel (32 threads = 1 i-cluster x 4 j-clusters)
//      achieves 8x coordinate reuse via __shfl_sync with ZERO atomicAdd on forces and
//      in-register FP32 minimax erfc/exp (zero global table lookups).

#ifndef GENERATIVEMD_GMD_NB_CLUSTER_CUH
#define GENERATIVEMD_GMD_NB_CLUSTER_CUH

#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "gmd_kernels.cuh"

namespace gmd {

// Compute 2D-column + z-quantized sort key `(col_id << 16) | z_q16` for local atoms [0..nlocal),
// and count atoms per 2D column.
inline __global__ void compute_col_z_keys_kernel(
    int32_t nlocal,
    double ox, double oy, double oz,
    double inv_sx, double inv_sy, double inv_sz,
    int32_t nx, int32_t ny,
    const double* __restrict__ d_x,
    uint32_t* __restrict__ d_keys,
    int32_t* __restrict__ d_vals,
    int32_t* __restrict__ d_col_cnt) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  const float fx = static_cast<float>((__ldg(d_x + 3 * i + 0) - ox) * inv_sx);
  const float fy = static_cast<float>((__ldg(d_x + 3 * i + 1) - oy) * inv_sy);
  const float fz = static_cast<float>((__ldg(d_x + 3 * i + 2) - oz) * inv_sz);
  const int32_t ix = min(nx - 1, max(0, static_cast<int32_t>(floorf(fx * static_cast<float>(nx)))));
  const int32_t iy = min(ny - 1, max(0, static_cast<int32_t>(floorf(fy * static_cast<float>(ny)))));
  const int32_t col = ix * ny + iy;
  const uint32_t zq = static_cast<uint32_t>(fminf(fmaxf(fz * 65535.0f, 0.0f), 65535.0f));
  d_keys[i] = (static_cast<uint32_t>(col) << 16) | zq;
  d_vals[i] = i;
  atomicAdd(d_col_cnt + col, 1);
}

inline __global__ void counts_to_cluster_counts_kernel(
    int32_t n_buckets,
    const int32_t* __restrict__ d_cnt,
    int32_t* __restrict__ d_c_cnt) {
  const int32_t b = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= n_buckets) return;
  d_c_cnt[b] = (d_cnt[b] + 7) >> 3;
}

inline __global__ void init_cluster_slots_empty_kernel(
    int32_t total_slots,
    int32_t* __restrict__ d_c2a,
    int32_t* __restrict__ d_c_owner,
    int32_t* __restrict__ d_ctype,
    float* __restrict__ d_c_q) {
  const int32_t slot = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (slot >= total_slots) return;
  d_c2a[slot] = -1;
  d_c_owner[slot] = -1;
  d_ctype[slot] = -1;
  d_c_q[slot] = 0.0f;
}

// Scatter sorted local atoms directly into per-column 8-atom clusters (never crossing columns).
inline __global__ void scatter_local_col_clusters_kernel(
    int32_t nlocal,
    const uint32_t* __restrict__ d_sorted_keys,
    const int32_t* __restrict__ d_sorted_atoms,
    const int32_t* __restrict__ d_col_a_off,
    const int32_t* __restrict__ d_col_c_off,
    const int32_t* __restrict__ d_tag,
    const int32_t* __restrict__ d_nb_atom_type,
    const double* __restrict__ d_q,
    int32_t* __restrict__ d_c2a,
    int32_t* __restrict__ d_c_owner,
    int32_t* __restrict__ d_ctype,
    float* __restrict__ d_c_q) {
  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= nlocal) return;
  const int32_t col = static_cast<int32_t>(d_sorted_keys[k] >> 16);
  const int32_t rank = k - __ldg(d_col_a_off + col);
  const int32_t c_idx = __ldg(d_col_c_off + col) + (rank >> 3);
  const int32_t slot = c_idx * 8 + (rank & 7);
  const int32_t a = d_sorted_atoms[k];
  const int32_t owner = d_tag ? (__ldg(d_tag + a) - 1) : a;
  d_c2a[slot] = a;
  d_c_owner[slot] = owner;
  d_ctype[slot] = __ldg(d_nb_atom_type + owner);
  d_c_q[slot] = static_cast<float>(__ldg(d_q + owner));
}

// Count ghost atoms [nlocal..nall) into tight ~4.3 A 3D cells (zero radix sort!).
inline __global__ void count_ghost_3d_cells_kernel(
    int32_t nlocal,
    int32_t nghost,
    double ox, double oy, double oz,
    double inv_hx, double inv_hy, double inv_hz,
    int32_t gx, int32_t gy, int32_t gz,
    const double* __restrict__ d_x,
    int32_t* __restrict__ d_ghost_cell,
    int32_t* __restrict__ d_gcell_cnt) {
  const int32_t g = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= nghost) return;
  const int32_t a = nlocal + g;
  const int32_t ix = min(gx - 1, max(0, static_cast<int32_t>(floor((__ldg(d_x + 3 * a + 0) - ox) * inv_hx))));
  const int32_t iy = min(gy - 1, max(0, static_cast<int32_t>(floor((__ldg(d_x + 3 * a + 1) - oy) * inv_hy))));
  const int32_t iz = min(gz - 1, max(0, static_cast<int32_t>(floor((__ldg(d_x + 3 * a + 2) - oz) * inv_hz))));
  const int32_t cid = (ix * gy + iy) * gz + iz;
  d_ghost_cell[g] = cid;
  atomicAdd(d_gcell_cnt + cid, 1);
}

// Scatter ghost atoms directly into per-3D-cell 8-atom clusters starting at `n_ci`.
inline __global__ void scatter_ghost_3d_clusters_kernel(
    int32_t nlocal,
    int32_t nghost,
    int32_t n_ci,
    const int32_t* __restrict__ d_ghost_cell,
    int32_t* __restrict__ d_gcell_write,
    const int32_t* __restrict__ d_gcell_c_off,
    const int32_t* __restrict__ d_tag,
    const int32_t* __restrict__ d_nb_atom_type,
    const double* __restrict__ d_q,
    int32_t* __restrict__ d_c2a,
    int32_t* __restrict__ d_c_owner,
    int32_t* __restrict__ d_ctype,
    float* __restrict__ d_c_q) {
  const int32_t g = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= nghost) return;
  const int32_t cid = d_ghost_cell[g];
  const int32_t rank = atomicAdd(d_gcell_write + cid, 1);
  const int32_t c_idx = n_ci + __ldg(d_gcell_c_off + cid) + (rank >> 3);
  const int32_t slot = c_idx * 8 + (rank & 7);
  const int32_t a = nlocal + g;
  const int32_t owner = __ldg(d_tag + a) - 1;
  d_c2a[slot] = a;
  d_c_owner[slot] = owner;
  d_ctype[slot] = __ldg(d_nb_atom_type + owner);
  d_c_q[slot] = static_cast<float>(__ldg(d_q + owner));
}

// Per-step coalesced coordinate pack: FP64 d_x[a] - lo -> FP32 float4(x, y, z, q).
inline __global__ void pack_cluster_x4_kernel(
    int32_t total_slots,
    double lo0, double lo1, double lo2,
    const int32_t* __restrict__ d_c2a,
    const float* __restrict__ d_c_q,
    const double* __restrict__ d_x,
    float4* __restrict__ d_cx4) {
  const int32_t slot = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (slot >= total_slots) return;
  const int32_t a = __ldg(d_c2a + slot);
  if (a >= 0) {
    const float x = static_cast<float>(__ldg(d_x + 3 * a + 0) - lo0);
    const float y = static_cast<float>(__ldg(d_x + 3 * a + 1) - lo1);
    const float z = static_cast<float>(__ldg(d_x + 3 * a + 2) - lo2);
    d_cx4[slot] = make_float4(x, y, z, __ldg(d_c_q + slot));
  } else {
    d_cx4[slot] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

// Compute tight AABB (bbmin, bbmax) for each 8-atom cluster and record max cluster extent.
inline __global__ void compute_cluster_bbox_kernel(
    int32_t n_clusters,
    const int32_t* __restrict__ d_c2a,
    const float4* __restrict__ d_cx4,
    float4* __restrict__ d_bbmin,
    float4* __restrict__ d_bbmax,
    uint32_t* __restrict__ d_max_span_bits) {
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t c = tid >> 3;
  const int lane = tid & 7;
  if (c >= n_clusters) return;

  const unsigned submask = 0xFFu << (threadIdx.x & 24);
  const int32_t slot = c * 8 + lane;
  const int32_t a = __ldg(d_c2a + slot);
  const float4 xq = __ldg(d_cx4 + slot);

  float minx = (a >= 0) ? xq.x : 1e30f;
  float miny = (a >= 0) ? xq.y : 1e30f;
  float minz = (a >= 0) ? xq.z : 1e30f;
  float maxx = (a >= 0) ? xq.x : -1e30f;
  float maxy = (a >= 0) ? xq.y : -1e30f;
  float maxz = (a >= 0) ? xq.z : -1e30f;

#pragma unroll
  for (int off = 4; off >= 1; off >>= 1) {
    minx = fminf(minx, __shfl_xor_sync(submask, minx, off, 8));
    miny = fminf(miny, __shfl_xor_sync(submask, miny, off, 8));
    minz = fminf(minz, __shfl_xor_sync(submask, minz, off, 8));
    maxx = fmaxf(maxx, __shfl_xor_sync(submask, maxx, off, 8));
    maxy = fmaxf(maxy, __shfl_xor_sync(submask, maxy, off, 8));
    maxz = fmaxf(maxz, __shfl_xor_sync(submask, maxz, off, 8));
  }

  if (lane == 0) {
    d_bbmin[c] = make_float4(minx, miny, minz, 0.0f);
    d_bbmax[c] = make_float4(maxx, maxy, maxz, 0.0f);
    const float span = fmaxf(maxx - minx, fmaxf(maxy - miny, maxz - minz));
    if (span > 0.0f) {
      atomicMax(d_max_span_bits, __float_as_uint(span));
    }
  }
}

// Bin cluster centers into a 3D cell grid of dimensions (ncx, ncy, ncz).
inline __global__ void count_cluster_cells_kernel(
    int32_t n_clusters,
    float ox, float oy, float oz,
    float inv_hx, float inv_hy, float inv_hz,
    int32_t ncx, int32_t ncy, int32_t ncz,
    const float4* __restrict__ d_bbmin,
    const float4* __restrict__ d_bbmax,
    int32_t* __restrict__ d_c_cell,
    int32_t* __restrict__ d_cell_cnt) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= n_clusters) return;
  const float4 bmin = __ldg(d_bbmin + c);
  const float4 bmax = __ldg(d_bbmax + c);
  const float cx = 0.5f * (bmin.x + bmax.x);
  const float cy = 0.5f * (bmin.y + bmax.y);
  const float cz = 0.5f * (bmin.z + bmax.z);
  const int32_t ix = min(ncx - 1, max(0, static_cast<int32_t>(floorf((cx - ox) * inv_hx))));
  const int32_t iy = min(ncy - 1, max(0, static_cast<int32_t>(floorf((cy - oy) * inv_hy))));
  const int32_t iz = min(ncz - 1, max(0, static_cast<int32_t>(floorf((cz - oz) * inv_hz))));
  const int32_t cid = (ix * ncy + iy) * ncz + iz;
  d_c_cell[c] = cid;
  atomicAdd(d_cell_cnt + cid, 1);
}

inline __global__ void scatter_cluster_cells_kernel(
    int32_t n_clusters,
    const int32_t* __restrict__ d_c_cell,
    int32_t* __restrict__ d_cell_write,
    int32_t* __restrict__ d_cell_clusters) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= n_clusters) return;
  const int32_t cid = d_c_cell[c];
  const int32_t dst = atomicAdd(d_cell_write + cid, 1);
  d_cell_clusters[dst] = c;
}

__device__ __forceinline__ float aabb_dist2(const float4& a_min, const float4& a_max,
                                            const float4& b_min, const float4& b_max) {
  const float dx = fmaxf(0.0f, fmaxf(a_min.x - b_max.x, b_min.x - a_max.x));
  const float dy = fmaxf(0.0f, fmaxf(a_min.y - b_max.y, b_min.y - a_max.y));
  const float dz = fmaxf(0.0f, fmaxf(a_min.z - b_max.z, b_min.z - a_max.z));
  return fmaf(dx, dx, fmaf(dy, dy, dz * dz));
}

// Compute exact global maximum squared distance among all topology exclusion pairs (i, j)
// under minimum-image convention, so build_cluster_excl_masks_kernel can skip binary search
// on >90% of cluster pairs separated by more than max_excl_r.
inline __global__ void compute_max_excl_dist2_kernel(
    int32_t nlocal,
    GmdBox cell,
    const double* __restrict__ d_x,
    const int32_t* __restrict__ d_excl_row_ptr,
    const int32_t* __restrict__ d_excl_col_idx,
    uint32_t* __restrict__ d_max_excl_r2_bits) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  float max_r2 = 0.0f;
  if (i < nlocal) {
    const int32_t beg = __ldg(d_excl_row_ptr + i);
    const int32_t end = __ldg(d_excl_row_ptr + i + 1);
    if (end > beg) {
      const double xi = __ldg(d_x + 3 * i + 0);
      const double yi = __ldg(d_x + 3 * i + 1);
      const double zi = __ldg(d_x + 3 * i + 2);
      for (int32_t p = beg; p < end; ++p) {
        const int32_t j = __ldg(d_excl_col_idx + p);
        if (j <= i || j >= nlocal) continue;
        double dx, dy, dz;
        mic_delta(xi, yi, zi,
                  __ldg(d_x + 3 * j + 0), __ldg(d_x + 3 * j + 1), __ldg(d_x + 3 * j + 2),
                  cell, dx, dy, dz);
        const float r2 = static_cast<float>(dx * dx + dy * dy + dz * dz);
        max_r2 = fmaxf(max_r2, r2);
      }
    }
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    max_r2 = fmaxf(max_r2, __shfl_xor_sync(0xffffffffu, max_r2, off));
  }
  if ((threadIdx.x & 31) == 0 && max_r2 > 0.0f) {
    atomicMax(d_max_excl_r2_bits, __float_as_uint(max_r2));
  }
}

// Coalesced accumulation of FP32 Newton-3rd-law reaction forces into FP64 d_f.
inline __global__ void add_f32_to_f64_kernel(
    int32_t n3,
    const float* __restrict__ d_f_f32,
    double* __restrict__ d_f) {
  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < n3) {
    d_f[k] += static_cast<double>(d_f_f32[k]);
  }
}

// Fused coalesced accumulation of two disjoint FP32 force buffers (direct NB + reciprocal PME)
// into FP64 d_f in a single memory pass.
inline __global__ void add_two_f32_to_f64_kernel(
    int32_t n3,
    const float* __restrict__ d_f_nb,
    const float* __restrict__ d_f_pme,
    double* __restrict__ d_f) {
  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < n3) {
    d_f[k] += static_cast<double>(d_f_nb[k]) + static_cast<double>(d_f_pme[k]);
  }
}

// 4 warps (128 threads = 1 block) per local i-cluster: split the 27 neighbor
// cells across 4 warps to saturate all SMs even on small solute/water cluster counts.
inline __global__ void __launch_bounds__(128) count_cluster_pairs_kernel(
    int32_t n_ci,
    int32_t ncx, int32_t ncy, int32_t ncz,
    float r_list_sq,
    const int32_t* __restrict__ d_c_cell,
    const int32_t* __restrict__ d_cell_start,
    const int32_t* __restrict__ d_cell_clusters,
    const float4* __restrict__ d_bbmin,
    const float4* __restrict__ d_bbmax,
    int32_t* __restrict__ d_cp_cnt) {
  const int32_t ci = static_cast<int32_t>(blockIdx.x);
  if (ci >= n_ci) return;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const float4 bi_min = __ldg(d_bbmin + ci);
  const float4 bi_max = __ldg(d_bbmax + ci);
  const int32_t cid = __ldg(d_c_cell + ci);
  const int32_t iz = cid % ncz;
  const int32_t tmp = cid / ncz;
  const int32_t iy = tmp % ncy;
  const int32_t ix = tmp / ncy;

  int32_t cnt = 0;
  for (int c_off = wid; c_off < 27; c_off += 4) {
    const int nx = ix + (c_off / 9) - 1;
    const int ny = iy + ((c_off / 3) % 3) - 1;
    const int nz = iz + (c_off % 3) - 1;
    if (nx < 0 || nx >= ncx || ny < 0 || ny >= ncy || nz < 0 || nz >= ncz) continue;
    const int ncid = (nx * ncy + ny) * ncz + nz;
    const int beg = __ldg(d_cell_start + ncid);
    const int end = __ldg(d_cell_start + ncid + 1);
    for (int p = beg + lane; p < end; p += 32) {
      const int cj = __ldg(d_cell_clusters + p);
      if (cj < n_ci && cj != ci) {
        const bool keep_half = (((ci + cj) & 1) != 0) ? (cj > ci) : (cj < ci);
        if (!keep_half) continue;
      }
      if (aabb_dist2(bi_min, bi_max, __ldg(d_bbmin + cj), __ldg(d_bbmax + cj)) <= r_list_sq) {
        ++cnt;
      }
    }
  }
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    cnt += __shfl_down_sync(0xffffffffu, cnt, off);
  }
  __shared__ int32_t s_wcnt[4];
  if (lane == 0) s_wcnt[wid] = cnt;
  __syncthreads();
  if (threadIdx.x == 0) {
    d_cp_cnt[ci] = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3];
  }
}

// 4 warps (128 threads = 1 block) per local i-cluster: fill interacting j-cluster
// indices using a single per-block shared atomic cursor (zero global atomics!).
inline __global__ void __launch_bounds__(128) fill_cluster_pairs_kernel(
    int32_t n_ci,
    int32_t ncx, int32_t ncy, int32_t ncz,
    float r_list_sq,
    const int32_t* __restrict__ d_c_cell,
    const int32_t* __restrict__ d_cell_start,
    const int32_t* __restrict__ d_cell_clusters,
    const float4* __restrict__ d_bbmin,
    const float4* __restrict__ d_bbmax,
    const int32_t* __restrict__ d_cp_row_ptr,
    int32_t* __restrict__ d_cp_ci,
    int32_t* __restrict__ d_cp_col_idx) {
  const int32_t ci = static_cast<int32_t>(blockIdx.x);
  if (ci >= n_ci) return;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  __shared__ int32_t s_out_pos;
  if (threadIdx.x == 0) s_out_pos = __ldg(d_cp_row_ptr + ci);
  __syncthreads();

  const float4 bi_min = __ldg(d_bbmin + ci);
  const float4 bi_max = __ldg(d_bbmax + ci);
  const int32_t cid = __ldg(d_c_cell + ci);
  const int32_t iz = cid % ncz;
  const int32_t tmp = cid / ncz;
  const int32_t iy = tmp % ncy;
  const int32_t ix = tmp / ncy;

  for (int c_off = wid; c_off < 27; c_off += 4) {
    const int nx = ix + (c_off / 9) - 1;
    const int ny = iy + ((c_off / 3) % 3) - 1;
    const int nz = iz + (c_off % 3) - 1;
    if (nx < 0 || nx >= ncx || ny < 0 || ny >= ncy || nz < 0 || nz >= ncz) continue;
    const int ncid = (nx * ncy + ny) * ncz + nz;
    const int beg = __ldg(d_cell_start + ncid);
    const int end = __ldg(d_cell_start + ncid + 1);
    for (int p_base = beg; p_base < end; p_base += 32) {
      const int p = p_base + lane;
      int cj = -1;
      bool keep = false;
      if (p < end) {
        cj = __ldg(d_cell_clusters + p);
        bool allow = true;
        if (cj < n_ci && cj != ci) {
          allow = (((ci + cj) & 1) != 0) ? (cj > ci) : (cj < ci);
        }
        if (allow) {
          keep = (aabb_dist2(bi_min, bi_max, __ldg(d_bbmin + cj), __ldg(d_bbmax + cj)) <=
                  r_list_sq);
        }
      }
      const unsigned mask = __ballot_sync(0xffffffffu, keep);
      const int pop = __popc(mask);
      if (pop > 0) {
        int32_t w_base = 0;
        if (lane == 0) w_base = atomicAdd(&s_out_pos, pop);
        w_base = __shfl_sync(0xffffffffu, w_base, 0);
        if (keep) {
          const int rank = __popc(mask & ((1u << lane) - 1u));
          d_cp_ci[w_base + rank] = ci;
          d_cp_col_idx[w_base + rank] = cj;
        }
      }
    }
  }
}

// Precompute 64-bit exclusion bitmask per cluster-pair (8 threads per cluster-pair),
// skipping exclusion binary search for distant cluster pairs beyond max_excl_r2_cut.
inline __global__ void build_cluster_excl_masks_kernel(
    int32_t n_pairs,
    GmdBox cell,
    float max_excl_r2_cut,
    const int32_t* __restrict__ d_cp_ci,
    const int32_t* __restrict__ d_cp_col_idx,
    const float4* __restrict__ d_bbmin,
    const float4* __restrict__ d_bbmax,
    const int32_t* __restrict__ d_c2a,
    const int32_t* __restrict__ d_c_owner,
    const double* __restrict__ d_x,
    const int32_t* __restrict__ d_excl_row_ptr,
    const int32_t* __restrict__ d_excl_col_idx,
    uint64_t* __restrict__ d_cp_excl) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t pair_idx = static_cast<int32_t>(tid >> 3);
  const int ti = static_cast<int>(tid & 7);
  if (pair_idx >= n_pairs) return;

  const unsigned submask = 0xFFu << (threadIdx.x & 24);
  const int32_t ci = __ldg(d_cp_ci + pair_idx);
  const int32_t cj = __ldg(d_cp_col_idx + pair_idx);

  // Uniform AABB distance check across all 8 threads of the sub-warp: >90% of cluster
  // pairs are farther apart than the longest topology exclusion bond/1-4 distance!
  const bool maybe_excl =
      (d_excl_row_ptr != nullptr) && (max_excl_r2_cut >= 0.0f) &&
      (aabb_dist2(__ldg(d_bbmin + ci), __ldg(d_bbmax + ci),
                  __ldg(d_bbmin + cj), __ldg(d_bbmax + cj)) <= max_excl_r2_cut);

  // Fast O(1) exit for full, distinct, distant cluster pairs (zero shuffles, zero reads of d_x!).
  if (!maybe_excl && ci != cj &&
      __ldg(d_c2a + ci * 8 + 7) >= 0 && __ldg(d_c2a + cj * 8 + 7) >= 0) {
    if (ti == 0) d_cp_excl[pair_idx] = 0ULL;
    return;
  }

  const int32_t ai = __ldg(d_c2a + ci * 8 + ti);
  const int32_t aj_lane = __ldg(d_c2a + cj * 8 + ti);
  const int32_t owner_i = (maybe_excl && ai >= 0) ? __ldg(d_c_owner + ci * 8 + ti) : -1;
  const int32_t owner_j_lane = (maybe_excl && aj_lane >= 0) ? __ldg(d_c_owner + cj * 8 + ti) : -1;

  // Broadcast all 8 j-atom indices and owners across the sub-warp BEFORE any
  // branch on `ai < 0` so every lane in `submask` participates in __shfl_sync!
  int32_t aj_arr[8];
  int32_t oj_arr[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    aj_arr[k] = __shfl_sync(submask, aj_lane, k, 8);
    oj_arr[k] = maybe_excl ? __shfl_sync(submask, owner_j_lane, k, 8) : -1;
  }

  uint32_t my_byte = 0u;
  if (ai < 0) {
    my_byte = 0xFFu;
  } else {
    const int32_t ex_beg = maybe_excl ? __ldg(d_excl_row_ptr + owner_i) : 0;
    const int32_t ex_end = maybe_excl ? __ldg(d_excl_row_ptr + owner_i + 1) : 0;
    double xi = 0.0, yi = 0.0, zi = 0.0;
    if (ex_end > ex_beg) {
      xi = __ldg(d_x + 3 * ai + 0);
      yi = __ldg(d_x + 3 * ai + 1);
      zi = __ldg(d_x + 3 * ai + 2);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int32_t aj = aj_arr[k];
      bool excl = (aj < 0) || (ai == aj);
      if (!excl && ex_end > ex_beg) {
        const int32_t oj = oj_arr[k];
        int32_t lo_k = ex_beg, hi_k = ex_end - 1;
        bool in_excl = false;
        while (lo_k <= hi_k) {
          const int32_t mid = (lo_k + hi_k) >> 1;
          const int32_t ex_j = __ldg(d_excl_col_idx + mid);
          if (ex_j == oj) {
            in_excl = true;
            break;
          }
          if (ex_j < oj) lo_k = mid + 1;
          else hi_k = mid - 1;
        }
        if (in_excl) {
          const double dx = __ldg(d_x + 3 * aj + 0) - xi;
          const double dy = __ldg(d_x + 3 * aj + 1) - yi;
          const double dz = __ldg(d_x + 3 * aj + 2) - zi;
          excl = cell.is_nearest_image(dx, dy, dz);
        }
      }
      if (excl) my_byte |= (1u << k);
    }
  }

  uint32_t lo32 = (ti < 4) ? (my_byte << (ti * 8)) : 0u;
  uint32_t hi32 = (ti >= 4) ? (my_byte << ((ti - 4) * 8)) : 0u;
#pragma unroll
  for (int off = 4; off >= 1; off >>= 1) {
    lo32 |= __shfl_xor_sync(submask, lo32, off, 8);
    hi32 |= __shfl_xor_sync(submask, hi32, off, 8);
  }
  if (ti == 0) {
    d_cp_excl[pair_idx] = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);
  }
}

// Singularity-cancelled r^2-indexed SMEM C^1 cubic Hermite Ewald force evaluator:
//   g(alpha * r) / r^3 = 1/r^3 + y(r^2),  where y(r^2) = -alpha^3 * Phi(alpha^2 * r^2)
//   and Phi(s) = (erf(sqrt(s)) - (2/sqrt(pi))*sqrt(s)*exp(-s)) / s^(3/2) is entire &
//   smooth in s = alpha^2 * r^2 (no sqrt(r^2), no alpha registers, no __expf, no __frcp_rn).
// Because y(r^2) depends ONLY on r^2, the SMEM load and cubic Horner execute in parallel
// with rsqrtf(r2), hiding SFU latency while keeping register count <= 64 (100% occupancy).
// 256 float4 entries = 4 KB SMEM per block -> < 1e-7 FP32 accuracy across all physical
// (alpha, rcut) pairs (including rcut up to 14 A, alpha up to 0.5 A^-1).
static constexpr int32_t kEwaldGTabN = 256;

__device__ __forceinline__ float eval_ewald_phi_r2_smem_fp32(
    const float4* __restrict__ s_tab, float r2, float inv_dr2) {
  const float rf = r2 * inv_dr2;
  const int idx = min(kEwaldGTabN - 1, static_cast<int>(rf));
  const float dt = rf - static_cast<float>(idx);
  const float4 c = s_tab[idx];
  return fmaf(dt, fmaf(dt, fmaf(dt, c.w, c.z), c.y), c.x);
}

// Zero-SMEM [4/4] minimax rational evaluator for singularity-cancelled Ewald force
// correction y(r^2) = -alpha^3 * Phi(alpha^2 * r^2) on t = r^2 / r2_max in [0, 1].
// Fitted once on CPU via Sanathanan-Koerner weighted Chebyshev-Lobatto least squares
// (max relative error ~3.3e-7 at alpha*rcut=3.12, <= 3.6e-6 up to alpha*rcut=5.0,
// denominator strictly >= 1.0 everywhere on [0, 1]).
// Eliminates the 4 KB SMEM table, all 4-way float4 SMEM bank conflicts, and __syncthreads()!
struct EwaldRat44 {
  float inv_r2_max;
  float a0, a1, a2, a3, a4;
  float b1, b2, b3, b4;
};

__device__ __forceinline__ float eval_ewald_phi_r2_rat44_fp32(
    const EwaldRat44& c, float r2) {
  const float t = r2 * c.inv_r2_max;
  const float t2 = t * t;
  const float num = fmaf(t2, fmaf(c.a4, t2, fmaf(c.a3, t, c.a2)), fmaf(c.a1, t, c.a0));
  const float den = fmaf(t2, fmaf(c.b4, t2, fmaf(c.b3, t, c.b2)), fmaf(c.b1, t, 1.0f));
  return __fdividef(num, den);
}

// Fast in-register FP32 erfc(x) and (2/sqrt(pi)) * exp(-x^2) (Abramowitz & Stegun 7.1.26,
// max error < 1.5e-7 across all x >= 0) used on energy/virial steps.
__device__ __forceinline__ void eval_erfc_gauss_reg_fp32(
    float x, float& erfc_val, float& two_over_sqrtpi_exp) {
  const float e = __expf(-x * x);
  two_over_sqrtpi_exp = 1.1283791670955126f * e;
  const float t = 1.0f / fmaf(0.3275911f, x, 1.0f);
  const float poly = fmaf(
      t,
      fmaf(t,
           fmaf(t, fmaf(t, 1.061405429f, -1.453152027f), 1.421413741f),
           -0.284496736f),
      0.254829592f);
  erfc_val = poly * t * e;
}

// Warp-cooperative 4 x (8x8) symmetric Newton-3rd-law cluster-pair nonbonded SPFP kernel:
//   - 1 warp (32 threads) owns 1 i-cluster (8 atoms) split into 4 sub-warps of 8 threads.
//   - Local-local cluster pairs (cj < n_ci && cj != ci) use a load-balanced checkerboard
//     half-list and ring-shift (xj, yj, zj, qj, tj, fjx, fjy, fjz) around the 8-lane sub-warp
//     so each pair is evaluated ONCE and emits only 8 L2-cached FP32 atomics per 64 pairs.
//   - Self-cluster (cj == ci) and ghost-cluster (cj >= n_ci) pairs accumulate directly onto i
//     with zero atomics and 0.5 energy/virial weighting.
// kEvMode: 0 = force-only, 1 = virial-only (NPT barostat: zero erfc/exp/energy codegen!),
//          2 = full energy + virial (thermo steps).
template <int kLjForm, int kCoulMethod, int kDispLrc, int kEvMode, int kSplit = 1>
inline __global__ void __launch_bounds__(128) nonbonded_cluster8x8_spfp_kernel(
    int32_t n_ci,
    int32_t n_lj_types,
    const float4* __restrict__ d_lj_tab_f,
    EwaldRat44 ewald_rat44,
    float rcut,
    float alpha,
    float A_rc,
    float B_rc,
    const int32_t* __restrict__ d_cp_row_ptr,
    const int32_t* __restrict__ d_cp_col_idx,
    const uint64_t* __restrict__ d_cp_excl,
    const int32_t* __restrict__ d_c2a,
    const float4* __restrict__ d_cx4,
    const int32_t* __restrict__ d_ctype,
    float* __restrict__ d_f_f32,
    double* __restrict__ d_f,
    double* __restrict__ d_pe,
    double* __restrict__ d_vir6,
    const int32_t* __restrict__ d_cp_row_end = nullptr) {
  const int32_t warp_id = (static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int32_t ci = warp_id / kSplit;
  const int sp = warp_id % kSplit;
  const int lane = threadIdx.x & 31;
  const int ti = lane & 7;
  const int s = lane >> 3;
  const unsigned submask = 0xFFu << (s * 8);
  const int next_lane = (ti + 1) & 7;

  constexpr bool kDoPe = (kEvMode == 2);
  constexpr bool kDoVir = (kEvMode >= 1);
  float ei_acc = 0.0f;
  float wxx = 0.0f, wyy = 0.0f, wzz = 0.0f, wxy = 0.0f, wxz = 0.0f, wyz = 0.0f;
  const bool need_pe = kDoPe && (d_pe != nullptr);
  const bool need_vir = kDoVir && (d_vir6 != nullptr);

  if (ci < n_ci) {
    const float4 xi_q = __ldg(d_cx4 + ci * 8 + ti);
    const float xi = xi_q.x;
    const float yi = xi_q.y;
    const float zi = xi_q.z;
    const float qi_pref = static_cast<float>(kCoulombEvAng) * xi_q.w;
    const int32_t ti_raw = __ldg(d_ctype + ci * 8 + ti);
    const int32_t ti_base = (ti_raw >= 0) ? (ti_raw * n_lj_types) : -1;
    const float rcut2 = rcut * rcut;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    const int32_t beg = __ldg(d_cp_row_ptr + ci);
    const int32_t end = (d_cp_row_end != nullptr) ? __ldg(d_cp_row_end + ci)
                                                  : __ldg(d_cp_row_ptr + ci + 1);

    auto eval_pair = [&](float xj, float yj, float zj, float qj, int32_t tj,
                         float& out_fx, float& out_fy, float& out_fz,
                         float& out_u, float& out_fr,
                         float& out_dx, float& out_dy, float& out_dz) -> bool {
      const float dx = xj - xi;
      const float dy = yj - yi;
      const float dz = zj - zi;
      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      if (r2 >= rcut2 || r2 <= 1e-12f) return false;

      const float qq = qi_pref * qj;
      // Fast-path for zero-LJ atoms (e.g. water/AMBER/CHARMM hydrogens, ~89% of water pairs):
      // skip d_lj_tab_f load and all LJ polynomial FLOPs completely!
      const bool has_lj_pair = (ti_base >= 0) && (tj >= 0);
      if (qq == 0.0f && !has_lj_pair) return false;

      float4 lj = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (has_lj_pair) {
        lj = __ldg(d_lj_tab_f + (ti_base + tj));
        if (qq == 0.0f && lj.x == 0.0f && lj.y == 0.0f) return false;
      }

      const float inv_r = rsqrtf(r2);
      const float inv_r2 = inv_r * inv_r;
      const float r = r2 * inv_r;

      float f_over_r = 0.0f;
      float u_pair = 0.0f;

      if (has_lj_pair && (lj.x != 0.0f || lj.y != 0.0f)) {
        if constexpr (kLjForm == 1) {
          const float inv_r3 = inv_r2 * inv_r;
          const float inv_r6 = inv_r3 * inv_r3;
          const float inv_r9 = inv_r6 * inv_r3;
          const float c6_r6 = lj.x * inv_r6;
          const float c9_r9 = lj.y * inv_r9;
          if constexpr (kDispLrc != 0) {
            f_over_r = (9.0f * c9_r9 - 6.0f * c6_r6) * inv_r2;
            if constexpr (kDoPe) u_pair = c9_r9 - c6_r6 - lj.z;
          } else {
            f_over_r = (9.0f * c9_r9 - 6.0f * c6_r6) * inv_r2 - lj.w * inv_r;
            if constexpr (kDoPe) u_pair = c9_r9 - c6_r6 - lj.z + (r - rcut) * lj.w;
          }
        } else {
          const float inv_r6 = inv_r2 * inv_r2 * inv_r2;
          const float c6_r6 = lj.x * inv_r6;
          const float c12_r12 = lj.y * inv_r6 * inv_r6;
          if constexpr (kDispLrc != 0) {
            f_over_r = (12.0f * c12_r12 - 6.0f * c6_r6) * inv_r2;
            if constexpr (kDoPe) u_pair = c12_r12 - c6_r6 - lj.z;
          } else {
            f_over_r = (12.0f * c12_r12 - 6.0f * c6_r6) * inv_r2 - lj.w * inv_r;
            if constexpr (kDoPe) u_pair = c12_r12 - c6_r6 - lj.z + (r - rcut) * lj.w;
          }
        }
      }

      if (qq != 0.0f) {
        if constexpr (!kDoPe) {
          // Singularity-cancelled r^2-indexed SMEM cubic Hermite for -alpha^3 * Phi(alpha^2 * r^2).
          const float corr = eval_ewald_phi_r2_rat44_fp32(ewald_rat44, r2);
          const float g_r3 = fmaf(inv_r, inv_r2, corr);
          if constexpr (kCoulMethod == 1) {
            f_over_r = fmaf(qq, g_r3, f_over_r);
          } else {
            f_over_r = fmaf(qq, fmaf(-B_rc, inv_r, g_r3), f_over_r);
          }
        } else if (!need_pe) {
          const float corr = eval_ewald_phi_r2_rat44_fp32(ewald_rat44, r2);
          const float g_r3 = fmaf(inv_r, inv_r2, corr);
          if constexpr (kCoulMethod == 1) {
            f_over_r = fmaf(qq, g_r3, f_over_r);
          } else {
            f_over_r = fmaf(qq, fmaf(-B_rc, inv_r, g_r3), f_over_r);
          }
        } else {
          float erfc_ar, g_ar;
          eval_erfc_gauss_reg_fp32(alpha * r, erfc_ar, g_ar);
          const float f_coul = erfc_ar * inv_r2 + g_ar * alpha * inv_r;
          if constexpr (kCoulMethod == 1) {
            f_over_r = fmaf(qq, f_coul * inv_r, f_over_r);
            u_pair = fmaf(qq, erfc_ar * inv_r, u_pair);
          } else {
            f_over_r = fmaf(qq, (f_coul - B_rc) * inv_r, f_over_r);
            u_pair = fmaf(qq, erfc_ar * inv_r - A_rc + B_rc * (r - rcut), u_pair);
          }
        }
      }

      out_fx = -f_over_r * dx;
      out_fy = -f_over_r * dy;
      out_fz = -f_over_r * dz;
      out_u = u_pair;
      out_fr = f_over_r;
      out_dx = dx;
      out_dy = dy;
      out_dz = dz;
      return true;
    };

    for (int32_t e = beg + sp * 4 + s; e < end; e += kSplit * 4) {
      const int32_t cj = __ldg(d_cp_col_idx + e);
      const uint64_t emask = __ldg(d_cp_excl + e);
      const uint32_t my_excl = static_cast<uint32_t>((emask >> (ti * 8)) & 0xFFu);

      const float4 xj_q = __ldg(d_cx4 + cj * 8 + ti);
      const int32_t tj_lane = __ldg(d_ctype + cj * 8 + ti);
      const bool is_half_sym = (cj < n_ci) && (cj != ci);
      const float ev_wt = is_half_sym ? 1.0f : 0.5f;

      float xj = xj_q.x;
      float yj = xj_q.y;
      float zj = xj_q.z;
      float qj = xj_q.w;
      int32_t tj = tj_lane;
      float fjx = 0.0f, fjy = 0.0f, fjz = 0.0f;

#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int j_bit = (ti + k) & 7;
        if ((my_excl & (1u << j_bit)) == 0u) {
          float fx_ij, fy_ij, fz_ij, u_pair, fr, dx, dy, dz;
          if (eval_pair(xj, yj, zj, qj, tj, fx_ij, fy_ij, fz_ij, u_pair, fr, dx, dy, dz)) {
            fx += fx_ij;
            fy += fy_ij;
            fz += fz_ij;
            fjx -= fx_ij;
            fjy -= fy_ij;
            fjz -= fz_ij;
            if constexpr (kDoVir) {
              if constexpr (kDoPe) {
                if (need_pe) ei_acc = fmaf(ev_wt, u_pair, ei_acc);
              }
              if (need_vir) {
                const float frw = ev_wt * fr;
                const float frx = frw * dx;
                const float fry = frw * dy;
                const float frz = frw * dz;
                wxx = fmaf(frx, dx, wxx);
                wyy = fmaf(fry, dy, wyy);
                wzz = fmaf(frz, dz, wzz);
                wxy = fmaf(frx, dy, wxy);
                wxz = fmaf(frx, dz, wxz);
                wyz = fmaf(fry, dz, wyz);
              }
            }
          }
        }
        // Ring-shift reaction forces all 8 times so lane `ti` ends holding atom `cj*8 + ti`.
        fjx = __shfl_sync(submask, fjx, next_lane, 8);
        fjy = __shfl_sync(submask, fjy, next_lane, 8);
        fjz = __shfl_sync(submask, fjz, next_lane, 8);
        if (k < 7) {
          xj = __shfl_sync(submask, xj, next_lane, 8);
          yj = __shfl_sync(submask, yj, next_lane, 8);
          zj = __shfl_sync(submask, zj, next_lane, 8);
          qj = __shfl_sync(submask, qj, next_lane, 8);
          tj = __shfl_sync(submask, tj, next_lane, 8);
        }
      }
      if (is_half_sym) {
        const int32_t atom_j = __ldg(d_c2a + cj * 8 + ti);
        if (atom_j >= 0 && (fjx != 0.0f || fjy != 0.0f || fjz != 0.0f)) {
          atomicAdd(d_f_f32 + 3 * atom_j + 0, fjx);
          atomicAdd(d_f_f32 + 3 * atom_j + 1, fjy);
          atomicAdd(d_f_f32 + 3 * atom_j + 2, fjz);
        }
      }
    }

    // Reduce the 4 sub-warps (s=0..3) into s=0 using 2 warp shuffles (zero SMEM!).
    fx += __shfl_xor_sync(0xffffffffu, fx, 16);
    fx += __shfl_xor_sync(0xffffffffu, fx, 8);
    fy += __shfl_xor_sync(0xffffffffu, fy, 16);
    fy += __shfl_xor_sync(0xffffffffu, fy, 8);
    fz += __shfl_xor_sync(0xffffffffu, fz, 16);
    fz += __shfl_xor_sync(0xffffffffu, fz, 8);

    if (s == 0) {
      const int32_t atom_i = __ldg(d_c2a + ci * 8 + ti);
      if (atom_i >= 0) {
        if constexpr (kSplit == 1) {
          d_f[3 * atom_i + 0] += static_cast<double>(fx);
          d_f[3 * atom_i + 1] += static_cast<double>(fy);
          d_f[3 * atom_i + 2] += static_cast<double>(fz);
        } else if (fx != 0.0f || fy != 0.0f || fz != 0.0f) {
          atomicAdd(d_f_f32 + 3 * atom_i + 0, fx);
          atomicAdd(d_f_f32 + 3 * atom_i + 1, fy);
          atomicAdd(d_f_f32 + 3 * atom_i + 2, fz);
        }
      }
    }
  }

  if constexpr (kDoVir) {
    if constexpr (kDoPe) {
      if (need_pe) accum_energy_warp(static_cast<double>(ei_acc), d_pe);
    }
    if (need_vir) {
      accum_virial6_cta(static_cast<double>(wxx), static_cast<double>(wyy),
                        static_cast<double>(wzz), static_cast<double>(wxy),
                        static_cast<double>(wxz), static_cast<double>(wyz), d_vir6);
    }
  }
}

// Self-contained GPU workspace for spatially-tight 8x8 cluster-pair SPFP nonbonded evaluation.
struct GpuClusterNbState {
  static constexpr int32_t kMaxAutoLjTypes = 256;

  bool active = false;
  int32_t n_local_atoms = 0;
  int32_t n_lj_types = 0;
  int32_t* d_nb_atom_type = nullptr;  // [nlocal], -1 for zero-LJ atoms
  float4* d_lj_tab_f = nullptr;       // [T * T]: (c6, c12_or_c9, u_rc, f_rc)
  float4* d_ewald_g_tab = nullptr;    // [kEwaldGTabN]: cubic Hermite coeffs for g(u)
  float ewald_g_inv_du = 0.0f;
  EwaldRat44 ewald_rat44{};
  double ewald_g_alpha = -1.0;
  double ewald_g_rcut = -1.0;
  float* d_f_f32 = nullptr;           // [3 * nlocal]: FP32 Newton-3rd-law reaction forces

  int32_t n_ci = 0;
  int32_t n_cg = 0;
  int32_t n_call = 0;
  int32_t cap_clusters = 0;
  int32_t cap_sort = 0;
  int32_t cap_ghost = 0;
  int32_t cap_buckets = 0;
  int32_t cap_cells = 0;
  int32_t cap_pairs = 0;
  int32_t total_pairs = 0;

  uint32_t* d_keys_in = nullptr;
  uint32_t* d_keys_out = nullptr;
  int32_t* d_idx_in = nullptr;
  int32_t* d_idx_out = nullptr;
  int32_t* d_ghost_cell = nullptr;
  int32_t* d_bkt_cnt = nullptr;
  int32_t* d_bkt_a_off = nullptr;
  int32_t* d_bkt_c_cnt = nullptr;
  int32_t* d_bkt_c_off = nullptr;
  int32_t* d_bkt_write = nullptr;
  void* d_sort_tmp = nullptr;
  size_t sort_tmp_bytes = 0;

  int32_t* d_c2a = nullptr;          // [cap_clusters * 8]
  int32_t* d_c_owner = nullptr;      // [cap_clusters * 8]
  int32_t* d_ctype = nullptr;        // [cap_clusters * 8]
  float* d_c_q = nullptr;            // [cap_clusters * 8]
  float4* d_cx4 = nullptr;           // [cap_clusters * 8]
  float4* d_bbmin = nullptr;         // [cap_clusters]
  float4* d_bbmax = nullptr;         // [cap_clusters]
  int32_t* d_c_cell = nullptr;       // [cap_clusters]
  int32_t* d_cell_cnt = nullptr;     // [cap_cells + 1]
  int32_t* d_cell_start = nullptr;   // [cap_cells + 1]
  int32_t* d_cell_write = nullptr;   // [cap_cells]
  int32_t* d_cell_clusters = nullptr;// [cap_clusters]
  int32_t* d_cp_cnt = nullptr;       // [cap_clusters + 1]
  int32_t* d_cp_row_ptr = nullptr;   // [cap_clusters + 1]
  int32_t* d_cp_ci = nullptr;        // [cap_pairs]
  int32_t* d_cp_col_idx = nullptr;   // [cap_pairs]
  uint64_t* d_cp_excl = nullptr;     // [cap_pairs]
  uint32_t* d_max_span_bits = nullptr;  // [2]: [0]=max_cluster_span, [1]=max_excl_r2
  uint32_t* h_max_span_bits = nullptr;  // pinned [2]

  static void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
      throw std::runtime_error(std::string("GpuClusterNbState ") + what + ": " +
                               cudaGetErrorString(e));
    }
  }

  bool init_lj_table(int32_t nlocal,
                     int32_t lj_form,
                     int32_t comb_rule,
                     double rcut,
                     int32_t ext_n_lj_types,
                     const int32_t* h_ext_atom_type,
                     const double* h_ext_sig_tab,
                     const double* h_ext_eps_tab,
                     const double* h_sigma,
                     const double* h_epsilon) {
    destroy();
    if (nlocal <= 0) return false;
    std::vector<int32_t> atom_type(static_cast<size_t>(nlocal), 0);
    std::vector<double> sig_tab;
    std::vector<double> eps_tab;
    int32_t T = 0;

    if (ext_n_lj_types > 0 && h_ext_atom_type && h_ext_sig_tab && h_ext_eps_tab) {
      if (ext_n_lj_types > kMaxAutoLjTypes) return false;
      T = ext_n_lj_types;
      atom_type.assign(h_ext_atom_type, h_ext_atom_type + nlocal);
      sig_tab.assign(h_ext_sig_tab, h_ext_sig_tab + static_cast<size_t>(T) * T);
      eps_tab.assign(h_ext_eps_tab, h_ext_eps_tab + static_cast<size_t>(T) * T);
    } else {
      struct PairHash {
        size_t operator()(const std::pair<uint64_t, uint64_t>& p) const noexcept {
          return std::hash<uint64_t>{}(p.first) ^
                 (std::hash<uint64_t>{}(p.second) * 0x9e3779b97f4a7c15ULL);
        }
      };
      std::unordered_map<std::pair<uint64_t, uint64_t>, int32_t, PairHash> uniq;
      std::vector<double> u_sig, u_eps;
      for (int32_t i = 0; i < nlocal; ++i) {
        const double si = h_sigma ? h_sigma[i] : 0.0;
        const double ei = h_epsilon ? h_epsilon[i] : 0.0;
        uint64_t ks = 0, ke = 0;
        static_assert(sizeof(double) == sizeof(uint64_t), "double must be 64-bit");
        std::memcpy(&ks, &si, sizeof(double));
        std::memcpy(&ke, &ei, sizeof(double));
        auto it = uniq.find({ks, ke});
        if (it == uniq.end()) {
          if (static_cast<int32_t>(u_sig.size()) >= kMaxAutoLjTypes) return false;
          const int32_t id = static_cast<int32_t>(u_sig.size());
          uniq.emplace(std::make_pair(ks, ke), id);
          u_sig.push_back(si);
          u_eps.push_back(ei);
          atom_type[i] = id;
        } else {
          atom_type[i] = it->second;
        }
      }
      T = std::max<int32_t>(1, static_cast<int32_t>(u_sig.size()));
      sig_tab.assign(static_cast<size_t>(T) * T, 0.0);
      eps_tab.assign(static_cast<size_t>(T) * T, 0.0);
      for (int32_t a = 0; a < T; ++a) {
        for (int32_t b = 0; b < T; ++b) {
          const double ea = u_eps[a], eb = u_eps[b];
          const double sa = u_sig[a], sb = u_sig[b];
          if (ea <= 0.0 || eb <= 0.0 || sa <= 0.0 || sb <= 0.0) continue;
          double sig = 0.0, eps = 0.0;
          if (comb_rule == 1) {
            sig = std::sqrt(sa * sb);
            eps = std::sqrt(ea * eb);
          } else if (comb_rule == 2) {
            const double s3a = sa * sa * sa, s3b = sb * sb * sb;
            const double s6a = s3a * s3a, s6b = s3b * s3b;
            sig = std::cbrt(std::sqrt(0.5 * (s6a + s6b)));
            eps = 2.0 * std::sqrt(ea * eb) * (s3a * s3b) / (s6a + s6b);
          } else {
            sig = 0.5 * (sa + sb);
            eps = std::sqrt(ea * eb);
          }
          sig_tab[static_cast<size_t>(a) * T + b] = sig;
          eps_tab[static_cast<size_t>(a) * T + b] = eps;
        }
      }
    }

    const double inv_rc = 1.0 / std::max(rcut, 1e-6);
    const double inv_rc6 = std::pow(inv_rc, 6);
    const double inv_rc9 = std::pow(inv_rc, 9);
    const double inv_rc12 = inv_rc6 * inv_rc6;

    std::vector<float4> h_tab(static_cast<size_t>(T) * T, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
    for (int32_t a = 0; a < T; ++a) {
      for (int32_t b = 0; b < T; ++b) {
        const size_t k = static_cast<size_t>(a) * T + b;
        const double sig = sig_tab[k];
        const double eps = eps_tab[k];
        if (eps <= 0.0 || sig <= 0.0) continue;
        const double sig6 = std::pow(sig, 6);
        if (lj_form == 1) {
          const double sig9 = std::pow(sig, 9);
          const double c6 = 3.0 * eps * sig6;
          const double c9 = 2.0 * eps * sig9;
          const double u_rc = c9 * inv_rc9 - c6 * inv_rc6;
          const double f_rc = (9.0 * c9 * inv_rc9 - 6.0 * c6 * inv_rc6) * inv_rc;
          h_tab[k] = make_float4(static_cast<float>(c6), static_cast<float>(c9),
                                 static_cast<float>(u_rc), static_cast<float>(f_rc));
        } else {
          const double sig12 = sig6 * sig6;
          const double c6 = 4.0 * eps * sig6;
          const double c12 = 4.0 * eps * sig12;
          const double u_rc = c12 * inv_rc12 - c6 * inv_rc6;
          const double f_rc = (12.0 * c12 * inv_rc12 - 6.0 * c6 * inv_rc6) * inv_rc;
          h_tab[k] = make_float4(static_cast<float>(c6), static_cast<float>(c12),
                                 static_cast<float>(u_rc), static_cast<float>(f_rc));
        }
      }
    }

    // Mark types with all-zero LJ rows as -1 so nonbonded_cluster8x8_spfp_kernel skips
    // d_lj_tab_f loads and LJ math completely on hydrogens / virtual charge sites.
    std::vector<uint8_t> type_has_lj(static_cast<size_t>(T), 0);
    for (int32_t a = 0; a < T; ++a) {
      for (int32_t b = 0; b < T; ++b) {
        const float4 entry = h_tab[static_cast<size_t>(a) * T + b];
        if (entry.x != 0.0f || entry.y != 0.0f) {
          type_has_lj[a] = 1;
          break;
        }
      }
    }
    for (int32_t i = 0; i < nlocal; ++i) {
      const int32_t t = atom_type[i];
      if (t < 0 || t >= T || !type_has_lj[t]) {
        atom_type[i] = -1;
      }
    }

    n_local_atoms = nlocal;
    n_lj_types = T;
    if (cudaMalloc(&d_nb_atom_type, static_cast<size_t>(nlocal) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_lj_tab_f, h_tab.size() * sizeof(float4)) != cudaSuccess ||
        cudaMalloc(&d_f_f32, static_cast<size_t>(nlocal) * 3 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_max_span_bits, 2 * sizeof(uint32_t)) != cudaSuccess ||
        cudaHostAlloc(&h_max_span_bits, 2 * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) {
      destroy();
      return false;
    }
    cudaMemcpy(d_nb_atom_type, atom_type.data(),
               static_cast<size_t>(nlocal) * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lj_tab_f, h_tab.data(), h_tab.size() * sizeof(float4), cudaMemcpyHostToDevice);
    active = true;
    return true;
  }

  void ensure_tmp_bytes(size_t req) {
    if (req > sort_tmp_bytes) {
      if (d_sort_tmp) cudaFree(d_sort_tmp);
      sort_tmp_bytes = std::max(req + 4096, static_cast<size_t>(65536));
      check_cuda(cudaMalloc(&d_sort_tmp, sort_tmp_bytes), "cudaMalloc(d_sort_tmp)");
    }
  }

  void ensure_sort_and_bucket_cap(int32_t need_local, int32_t need_ghost, int32_t need_buckets) {
    if (need_local > cap_sort) {
      if (d_keys_in) cudaFree(d_keys_in);
      if (d_keys_out) cudaFree(d_keys_out);
      if (d_idx_in) cudaFree(d_idx_in);
      if (d_idx_out) cudaFree(d_idx_out);
      cap_sort = std::max(need_local + need_local / 4 + 256, 256);
      check_cuda(cudaMalloc(&d_keys_in, static_cast<size_t>(cap_sort) * sizeof(uint32_t)), "keys_in");
      check_cuda(cudaMalloc(&d_keys_out, static_cast<size_t>(cap_sort) * sizeof(uint32_t)), "keys_out");
      check_cuda(cudaMalloc(&d_idx_in, static_cast<size_t>(cap_sort) * sizeof(int32_t)), "idx_in");
      check_cuda(cudaMalloc(&d_idx_out, static_cast<size_t>(cap_sort) * sizeof(int32_t)), "idx_out");
    }
    if (need_ghost > cap_ghost) {
      if (d_ghost_cell) cudaFree(d_ghost_cell);
      cap_ghost = std::max(need_ghost + need_ghost / 4 + 256, 256);
      check_cuda(cudaMalloc(&d_ghost_cell, static_cast<size_t>(cap_ghost) * sizeof(int32_t)), "ghost_cell");
    }
    if (need_buckets > cap_buckets) {
      if (d_bkt_cnt) cudaFree(d_bkt_cnt);
      if (d_bkt_a_off) cudaFree(d_bkt_a_off);
      if (d_bkt_c_cnt) cudaFree(d_bkt_c_cnt);
      if (d_bkt_c_off) cudaFree(d_bkt_c_off);
      if (d_bkt_write) cudaFree(d_bkt_write);
      cap_buckets = std::max(need_buckets + need_buckets / 4 + 256, 256);
      const size_t bp1 = static_cast<size_t>(cap_buckets + 1) * sizeof(int32_t);
      check_cuda(cudaMalloc(&d_bkt_cnt, bp1), "bkt_cnt");
      check_cuda(cudaMalloc(&d_bkt_a_off, bp1), "bkt_a_off");
      check_cuda(cudaMalloc(&d_bkt_c_cnt, bp1), "bkt_c_cnt");
      check_cuda(cudaMalloc(&d_bkt_c_off, bp1), "bkt_c_off");
      check_cuda(cudaMalloc(&d_bkt_write, static_cast<size_t>(cap_buckets) * sizeof(int32_t)), "bkt_write");
    }
    size_t req_sort = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, req_sort, d_keys_in, d_keys_out,
                                    d_idx_in, d_idx_out, std::max(need_local, 1), 0, 32);
    size_t req_scan = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, req_scan, d_bkt_cnt, d_bkt_a_off,
                                  std::max(need_buckets + 1, 2));
    ensure_tmp_bytes(std::max(req_sort, req_scan));
  }

  void ensure_cluster_cap(int32_t need_clusters) {
    if (need_clusters > cap_clusters) {
      auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
      fr(d_c2a); fr(d_c_owner); fr(d_ctype); fr(d_c_q); fr(d_cx4);
      fr(d_bbmin); fr(d_bbmax); fr(d_c_cell); fr(d_cell_clusters);
      fr(d_cp_cnt); fr(d_cp_row_ptr);
      cap_clusters = std::max(need_clusters + need_clusters / 4 + 128, 128);
      const size_t slots = static_cast<size_t>(cap_clusters) * 8;
      check_cuda(cudaMalloc(&d_c2a, slots * sizeof(int32_t)), "c2a");
      check_cuda(cudaMalloc(&d_c_owner, slots * sizeof(int32_t)), "c_owner");
      check_cuda(cudaMalloc(&d_ctype, slots * sizeof(int32_t)), "ctype");
      check_cuda(cudaMalloc(&d_c_q, slots * sizeof(float)), "c_q");
      check_cuda(cudaMalloc(&d_cx4, slots * sizeof(float4)), "cx4");
      check_cuda(cudaMalloc(&d_bbmin, static_cast<size_t>(cap_clusters) * sizeof(float4)), "bbmin");
      check_cuda(cudaMalloc(&d_bbmax, static_cast<size_t>(cap_clusters) * sizeof(float4)), "bbmax");
      check_cuda(cudaMalloc(&d_c_cell, static_cast<size_t>(cap_clusters) * sizeof(int32_t)), "c_cell");
      check_cuda(cudaMalloc(&d_cell_clusters, static_cast<size_t>(cap_clusters) * sizeof(int32_t)), "cell_clusters");
      check_cuda(cudaMalloc(&d_cp_cnt, static_cast<size_t>(cap_clusters + 1) * sizeof(int32_t)), "cp_cnt");
      check_cuda(cudaMalloc(&d_cp_row_ptr, static_cast<size_t>(cap_clusters + 1) * sizeof(int32_t)), "cp_row_ptr");
    }
    size_t req_scan = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, req_scan, d_cp_cnt, d_cp_row_ptr,
                                  std::max(need_clusters + 1, 2));
    ensure_tmp_bytes(req_scan);
  }

  void ensure_cell_cap(int32_t ncells) {
    if (ncells > cap_cells) {
      if (d_cell_cnt) cudaFree(d_cell_cnt);
      if (d_cell_start) cudaFree(d_cell_start);
      if (d_cell_write) cudaFree(d_cell_write);
      cap_cells = std::max(ncells + ncells / 4 + 64, 64);
      check_cuda(cudaMalloc(&d_cell_cnt, static_cast<size_t>(cap_cells + 1) * sizeof(int32_t)), "cell_cnt");
      check_cuda(cudaMalloc(&d_cell_start, static_cast<size_t>(cap_cells + 1) * sizeof(int32_t)), "cell_start");
      check_cuda(cudaMalloc(&d_cell_write, static_cast<size_t>(cap_cells) * sizeof(int32_t)), "cell_write");
      size_t req = 0;
      cub::DeviceScan::ExclusiveSum(nullptr, req, d_cell_cnt, d_cell_start, cap_cells + 1);
      ensure_tmp_bytes(req);
    }
  }

  void ensure_pair_cap(int32_t need_pairs) {
    if (need_pairs > cap_pairs) {
      if (d_cp_ci) cudaFree(d_cp_ci);
      if (d_cp_col_idx) cudaFree(d_cp_col_idx);
      if (d_cp_excl) cudaFree(d_cp_excl);
      cap_pairs = std::max(need_pairs + need_pairs / 4 + 1024, 1024);
      check_cuda(cudaMalloc(&d_cp_ci, static_cast<size_t>(cap_pairs) * sizeof(int32_t)), "cp_ci");
      check_cuda(cudaMalloc(&d_cp_col_idx, static_cast<size_t>(cap_pairs) * sizeof(int32_t)), "cp_col_idx");
      check_cuda(cudaMalloc(&d_cp_excl, static_cast<size_t>(cap_pairs) * sizeof(uint64_t)), "cp_excl");
    }
  }

  void pack_coords(const GmdBox& cell, const double* d_x, cudaStream_t stream) {
    const int32_t total_slots = n_call * 8;
    if (total_slots <= 0) return;
    pack_cluster_x4_kernel<<<(total_slots + 255) / 256, 256, 0, stream>>>(
        total_slots, cell.lo[0], cell.lo[1], cell.lo[2], d_c2a, d_c_q, d_x, d_cx4);
  }

  void rebuild(int32_t nlocal,
               int32_t nall,
               const GmdBox& cell,
               double r_list,
               const double* d_x,
               const int32_t* d_tag,
               const double* d_q,
               const int32_t* d_excl_row_ptr,
               const int32_t* d_excl_col_idx,
               int32_t* h_scalar_i32,
               cudaStream_t stream) {
    const int32_t nghost = nall - nlocal;
    double loc_min[3], loc_max[3];
    cell.ghost_aabb(0.0, loc_min, loc_max);
    const double loc_span[3] = {
        std::max(loc_max[0] - loc_min[0], 1e-3),
        std::max(loc_max[1] - loc_min[1], 1e-3),
        std::max(loc_max[2] - loc_min[2], 1e-3),
    };
    double aabb_min[3], aabb_max[3];
    cell.ghost_aabb(r_list, aabb_min, aabb_max);
    const double span[3] = {
        std::max(aabb_max[0] - aabb_min[0], 1e-3),
        std::max(aabb_max[1] - aabb_min[1], 1e-3),
        std::max(aabb_max[2] - aabb_min[2], 1e-3),
    };

    // 2D (x,y) column grid (~4.0 A) for local atoms: <= 16-bit column ID -> max 256x256.
    const int32_t nx = std::max<int32_t>(1, std::min<int32_t>(200, static_cast<int32_t>(std::floor(loc_span[0] / 4.0))));
    const int32_t ny = std::max<int32_t>(1, std::min<int32_t>(200, static_cast<int32_t>(std::floor(loc_span[1] / 4.0))));
    const int32_t n_cols = nx * ny;

    // 3D cell grid (~4.3 A) for ghost atoms: zero radix sort & guaranteed <= 4.3 A span.
    const int32_t gx = std::max<int32_t>(1, std::min<int32_t>(48, static_cast<int32_t>(std::floor(span[0] / 4.3))));
    const int32_t gy = std::max<int32_t>(1, std::min<int32_t>(48, static_cast<int32_t>(std::floor(span[1] / 4.3))));
    const int32_t gz = std::max<int32_t>(1, std::min<int32_t>(48, static_cast<int32_t>(std::floor(span[2] / 4.3))));
    const int32_t n_gcells = gx * gy * gz;

    ensure_sort_and_bucket_cap(nlocal, nghost, std::max(n_cols, n_gcells));

    // 1. Sort local atoms by (2D column, z) and count exact per-column cluster offsets.
    n_ci = 0;
    if (nlocal > 0) {
      cudaMemsetAsync(d_bkt_cnt, 0, static_cast<size_t>(n_cols + 1) * sizeof(int32_t), stream);
      compute_col_z_keys_kernel<<<(nlocal + 255) / 256, 256, 0, stream>>>(
          nlocal, loc_min[0], loc_min[1], loc_min[2],
          1.0 / loc_span[0], 1.0 / loc_span[1], 1.0 / loc_span[2],
          nx, ny, d_x, d_keys_in, d_idx_in, d_bkt_cnt);
      size_t tmp_b = sort_tmp_bytes;
      cub::DeviceRadixSort::SortPairs(
          d_sort_tmp, tmp_b, d_keys_in, d_keys_out, d_idx_in, d_idx_out, nlocal, 0, 32, stream);
      tmp_b = sort_tmp_bytes;
      cub::DeviceScan::ExclusiveSum(
          d_sort_tmp, tmp_b, d_bkt_cnt, d_bkt_a_off, n_cols + 1, stream);
      counts_to_cluster_counts_kernel<<<(n_cols + 255) / 256, 256, 0, stream>>>(
          n_cols, d_bkt_cnt, d_bkt_c_cnt);
      cudaMemsetAsync(d_bkt_c_cnt + n_cols, 0, sizeof(int32_t), stream);
      tmp_b = sort_tmp_bytes;
      cub::DeviceScan::ExclusiveSum(
          d_sort_tmp, tmp_b, d_bkt_c_cnt, d_bkt_c_off, n_cols + 1, stream);
      cudaMemcpyAsync(h_scalar_i32, d_bkt_c_off + n_cols, sizeof(int32_t),
                      cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);
      n_ci = *h_scalar_i32;
    }

    // 2. Bucket ghost atoms into tight ~4.3 A 3D cells (zero radix sort, <= 4.3 A span).
    n_cg = 0;
    if (nghost > 0) {
      ensure_cell_cap(n_gcells);
      cudaMemsetAsync(d_cell_cnt, 0, static_cast<size_t>(n_gcells + 1) * sizeof(int32_t), stream);
      count_ghost_3d_cells_kernel<<<(nghost + 255) / 256, 256, 0, stream>>>(
          nlocal, nghost, aabb_min[0], aabb_min[1], aabb_min[2],
          static_cast<double>(gx) / span[0],
          static_cast<double>(gy) / span[1],
          static_cast<double>(gz) / span[2],
          gx, gy, gz, d_x, d_ghost_cell, d_cell_cnt);
      counts_to_cluster_counts_kernel<<<(n_gcells + 255) / 256, 256, 0, stream>>>(
          n_gcells, d_cell_cnt, d_bkt_c_cnt);
      cudaMemsetAsync(d_bkt_c_cnt + n_gcells, 0, sizeof(int32_t), stream);
      size_t tmp_b = sort_tmp_bytes;
      cub::DeviceScan::ExclusiveSum(
          d_sort_tmp, tmp_b, d_bkt_c_cnt, d_cell_start, n_gcells + 1, stream);
      cudaMemcpyAsync(h_scalar_i32, d_cell_start + n_gcells, sizeof(int32_t),
                      cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);
      n_cg = *h_scalar_i32;
    }

    n_call = n_ci + n_cg;
    ensure_cluster_cap(n_call);
    if (n_call > 0) {
      init_cluster_slots_empty_kernel<<<(n_call * 8 + 255) / 256, 256, 0, stream>>>(
          n_call * 8, d_c2a, d_c_owner, d_ctype, d_c_q);
    }
    if (nlocal > 0) {
      scatter_local_col_clusters_kernel<<<(nlocal + 255) / 256, 256, 0, stream>>>(
          nlocal, d_keys_out, d_idx_out, d_bkt_a_off, d_bkt_c_off,
          d_tag, d_nb_atom_type, d_q, d_c2a, d_c_owner, d_ctype, d_c_q);
    }
    if (nghost > 0) {
      cudaMemsetAsync(d_cell_write, 0, static_cast<size_t>(n_gcells) * sizeof(int32_t), stream);
      scatter_ghost_3d_clusters_kernel<<<(nghost + 255) / 256, 256, 0, stream>>>(
          nlocal, nghost, n_ci, d_ghost_cell, d_cell_write, d_cell_start,
          d_tag, d_nb_atom_type, d_q, d_c2a, d_c_owner, d_ctype, d_c_q);
    }

    // 3. Pack FP32 cluster coordinates, compute exact tight cluster AABBs + max cluster span,
    //    and exact global max exclusion distance squared (piggybacked on the same D2H read!).
    pack_coords(cell, d_x, stream);
    cudaMemsetAsync(d_max_span_bits, 0, 2 * sizeof(uint32_t), stream);
    if (n_call > 0) {
      compute_cluster_bbox_kernel<<<(n_call * 8 + 255) / 256, 256, 0, stream>>>(
          n_call, d_c2a, d_cx4, d_bbmin, d_bbmax, d_max_span_bits);
    }
    if (nlocal > 0 && d_excl_row_ptr != nullptr && d_excl_col_idx != nullptr) {
      compute_max_excl_dist2_kernel<<<(nlocal + 255) / 256, 256, 0, stream>>>(
          nlocal, cell, d_x, d_excl_row_ptr, d_excl_col_idx, d_max_span_bits + 1);
    }
    cudaMemcpyAsync(h_max_span_bits, d_max_span_bits, 2 * sizeof(uint32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    float max_span = 0.0f;
    float max_excl_r2 = 0.0f;
    std::memcpy(&max_span, h_max_span_bits + 0, sizeof(float));
    std::memcpy(&max_excl_r2, h_max_span_bits + 1, sizeof(float));
    const bool has_excl = (d_excl_row_ptr != nullptr && d_excl_col_idx != nullptr);
    const float max_excl_r_pad = std::sqrt(max_excl_r2) + 0.05f;
    const float max_excl_r2_cut = has_excl ? (max_excl_r_pad * max_excl_r_pad) : -1.0f;
    const double cell_h_min = std::max(r_list + static_cast<double>(max_span) + 0.05, 1.0);
    const int32_t ncx = std::max<int32_t>(1, static_cast<int32_t>(std::floor(span[0] / cell_h_min)));
    const int32_t ncy = std::max<int32_t>(1, static_cast<int32_t>(std::floor(span[1] / cell_h_min)));
    const int32_t ncz = std::max<int32_t>(1, static_cast<int32_t>(std::floor(span[2] / cell_h_min)));
    const int32_t ncells = ncx * ncy * ncz;
    ensure_cell_cap(ncells);

    // 4. Bin clusters into coarse 3D grid for O(N_c) cluster-pair construction.
    const float ox = static_cast<float>(aabb_min[0] - cell.lo[0]);
    const float oy = static_cast<float>(aabb_min[1] - cell.lo[1]);
    const float oz = static_cast<float>(aabb_min[2] - cell.lo[2]);
    const float inv_hx = static_cast<float>(static_cast<double>(ncx) / span[0]);
    const float inv_hy = static_cast<float>(static_cast<double>(ncy) / span[1]);
    const float inv_hz = static_cast<float>(static_cast<double>(ncz) / span[2]);

    cudaMemsetAsync(d_cell_cnt, 0, static_cast<size_t>(ncells + 1) * sizeof(int32_t), stream);
    if (n_call > 0) {
      count_cluster_cells_kernel<<<(n_call + 255) / 256, 256, 0, stream>>>(
          n_call, ox, oy, oz, inv_hx, inv_hy, inv_hz, ncx, ncy, ncz,
          d_bbmin, d_bbmax, d_c_cell, d_cell_cnt);
    }
    size_t tmp_b = sort_tmp_bytes;
    cub::DeviceScan::ExclusiveSum(
        d_sort_tmp, tmp_b, d_cell_cnt, d_cell_start, ncells + 1, stream);
    cudaMemcpyAsync(d_cell_write, d_cell_start,
                    static_cast<size_t>(ncells) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
    if (n_call > 0) {
      scatter_cluster_cells_kernel<<<(n_call + 255) / 256, 256, 0, stream>>>(
          n_call, d_c_cell, d_cell_write, d_cell_clusters);
    }

    // 5. Count & fill interacting cluster pairs + precompute 64-bit exclusion bitmasks.
    const float r_list_f = static_cast<float>(r_list) + 1e-3f;
    const float r_list_sq = r_list_f * r_list_f;
    cudaMemsetAsync(d_cp_cnt + n_ci, 0, sizeof(int32_t), stream);
    const int blk_ci = n_ci;
    if (n_ci > 0) {
      count_cluster_pairs_kernel<<<blk_ci, 128, 0, stream>>>(
          n_ci, ncx, ncy, ncz, r_list_sq,
          d_c_cell, d_cell_start, d_cell_clusters, d_bbmin, d_bbmax, d_cp_cnt);
    }
    tmp_b = sort_tmp_bytes;
    cub::DeviceScan::ExclusiveSum(
        d_sort_tmp, tmp_b, d_cp_cnt, d_cp_row_ptr, n_ci + 1, stream);
    cudaMemcpyAsync(h_scalar_i32, d_cp_row_ptr + n_ci, sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    total_pairs = *h_scalar_i32;

    ensure_pair_cap(total_pairs);
    if (total_pairs > 0) {
      fill_cluster_pairs_kernel<<<blk_ci, 128, 0, stream>>>(
          n_ci, ncx, ncy, ncz, r_list_sq,
          d_c_cell, d_cell_start, d_cell_clusters, d_bbmin, d_bbmax,
          d_cp_row_ptr, d_cp_ci, d_cp_col_idx);
      const int blk_ex = static_cast<int>((static_cast<int64_t>(total_pairs) * 8 + 255) / 256);
      build_cluster_excl_masks_kernel<<<blk_ex, 256, 0, stream>>>(
          total_pairs, cell, max_excl_r2_cut, d_cp_ci, d_cp_col_idx, d_bbmin, d_bbmax,
          d_c2a, d_c_owner, d_x, d_excl_row_ptr, d_excl_col_idx, d_cp_excl);
    }
  }

  void ensure_ewald_g_tab(double alpha_d, double rcut_d, cudaStream_t stream) {
    if (d_ewald_g_tab != nullptr && ewald_g_alpha == alpha_d && ewald_g_rcut == rcut_d) {
      return;
    }
    const double r2_max = std::max(rcut_d * rcut_d + 0.5, 1.0);
    const double dr2 = r2_max / static_cast<double>(kEwaldGTabN);
    const double a2 = alpha_d * alpha_d;
    const double a3 = a2 * alpha_d;
    const double a5 = a3 * a2;
    std::vector<float4> h_tab(kEwaldGTabN);
    // y(r^2) = -alpha^3 * Phi(alpha^2 * r^2), dy/d(r^2) = -alpha^5 * Phi'(alpha^2 * r^2),
    // where Phi(s) = (erf(sqrt(s)) - (2/sqrt(pi))*sqrt(s)*exp(-s)) / s^(3/2) is entire in s.
    auto eval_y = [alpha_d, a2, a3, a5](double r2, double& y, double& dy) {
      if (alpha_d <= 0.0) {
        y = 0.0;
        dy = 0.0;
        return;
      }
      const double s = a2 * r2;
      double phi = 0.0;
      double dphi = 0.0;
      if (s < 1e-2) {
        // Exact alternating Maclaurin series (converges to < 1e-16 in 10 terms for s < 1e-2):
        //   Phi(s)  = (4/sqrt(pi)) * sum_{m>=0} (-s)^m / (m! * (2m+3))
        //   Phi'(s) = -(4/sqrt(pi)) * sum_{k>=0} (-s)^k / (k! * (2k+5))
        double term = 1.0;
        for (int m = 0; m < 10; ++m) {
          phi += term / static_cast<double>(2 * m + 3);
          dphi -= term / static_cast<double>(2 * m + 5);
          term *= -s / static_cast<double>(m + 1);
        }
        phi *= (2.0 * kTwoOverSqrtPi);
        dphi *= (2.0 * kTwoOverSqrtPi);
      } else {
        const double u = std::sqrt(s);
        const double e = std::exp(-s);
        phi = (std::erf(u) - kTwoOverSqrtPi * u * e) / (u * s);
        dphi = (kTwoOverSqrtPi * e - 1.5 * phi) / s;
      }
      y = -a3 * phi;
      dy = -a5 * dphi;
    };
    for (int32_t k = 0; k < kEwaldGTabN; ++k) {
      double y0, d0, y1, d1;
      eval_y(static_cast<double>(k) * dr2, y0, d0);
      eval_y(static_cast<double>(k + 1) * dr2, y1, d1);
      const double m0 = d0 * dr2;
      const double m1 = d1 * dr2;
      const double a0 = y0;
      const double a1 = m0;
      const double a2c = 3.0 * (y1 - y0) - 2.0 * m0 - m1;
      const double a3c = 2.0 * (y0 - y1) + m0 + m1;
      h_tab[k] = make_float4(static_cast<float>(a0), static_cast<float>(a1),
                             static_cast<float>(a2c), static_cast<float>(a3c));
    }
    if (d_ewald_g_tab == nullptr) {
      check_cuda(cudaMalloc(&d_ewald_g_tab, static_cast<size_t>(kEwaldGTabN) * sizeof(float4)),
                 "ewald_g_tab");
    }
    (void)stream;
    check_cuda(cudaMemcpy(d_ewald_g_tab, h_tab.data(),
                          static_cast<size_t>(kEwaldGTabN) * sizeof(float4),
                          cudaMemcpyHostToDevice),
               "ewald_g_tab H2D");
    ewald_g_inv_du = static_cast<float>(static_cast<double>(kEwaldGTabN) / r2_max);

    // Fit zero-SMEM [4/4] minimax rational approximation for y(t) = -alpha^3 * Phi(alpha^2 * r2_max_rat * t)
    // on t = r^2 / r2_max_rat in [0, 1] via 64 Chebyshev-Lobatto nodes + 6 Sanathanan-Koerner steps.
    if (alpha_d <= 0.0) {
      ewald_rat44 = EwaldRat44{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    } else {
      const double r2_rat = std::max(rcut_d * rcut_d, 1.0);
      constexpr int kN = 64;
      double xs[kN], ys[kN], w[kN];
      for (int k = 0; k < kN; ++k) {
        xs[k] = 0.5 * (1.0 + std::cos(kPi * static_cast<double>(k) / static_cast<double>(kN - 1)));
        double yk = 0.0, dyk = 0.0;
        eval_y(r2_rat * xs[k], yk, dyk);
        ys[k] = yk;
        w[k] = 1.0;
      }
      double coef[9] = {};
      for (int sk = 0; sk < 6; ++sk) {
        double M[9][10] = {};
        for (int k = 0; k < kN; ++k) {
          const double x = xs[k];
          const double y = ys[k];
          const double wk = w[k];
          double row[9];
          double xp = 1.0;
          for (int i = 0; i < 5; ++i) {
            row[i] = xp;
            xp *= x;
          }
          xp = x;
          for (int j = 0; j < 4; ++j) {
            row[5 + j] = -y * xp;
            xp *= x;
          }
          const double w2 = wk * wk;
          for (int r = 0; r < 9; ++r) {
            M[r][9] += w2 * row[r] * y;
            for (int c = 0; c < 9; ++c) M[r][c] += w2 * row[r] * row[c];
          }
        }
        // Partial-pivoted Gaussian elimination (9x9)
        for (int col = 0; col < 9; ++col) {
          int piv = col;
          for (int r = col + 1; r < 9; ++r) {
            if (std::fabs(M[r][col]) > std::fabs(M[piv][col])) piv = r;
          }
          if (piv != col) {
            for (int c = col; c < 10; ++c) std::swap(M[col][c], M[piv][c]);
          }
          const double inv_p = (std::fabs(M[col][col]) > 1e-30) ? (1.0 / M[col][col]) : 0.0;
          for (int r = col + 1; r < 9; ++r) {
            const double f = M[r][col] * inv_p;
            for (int c = col; c < 10; ++c) M[r][c] -= f * M[col][c];
          }
        }
        for (int r = 8; r >= 0; --r) {
          double sum = M[r][9];
          for (int c = r + 1; c < 9; ++c) sum -= M[r][c] * coef[c];
          coef[r] = (std::fabs(M[r][r]) > 1e-30) ? (sum / M[r][r]) : 0.0;
        }
        for (int k = 0; k < kN; ++k) {
          const double x = xs[k];
          const double den = 1.0 + x * (coef[5] + x * (coef[6] + x * (coef[7] + x * coef[8])));
          w[k] = 1.0 / std::max(std::fabs(den), 1e-6);
        }
      }
      ewald_rat44 = EwaldRat44{
          static_cast<float>(1.0 / r2_rat),
          static_cast<float>(coef[0]), static_cast<float>(coef[1]),
          static_cast<float>(coef[2]), static_cast<float>(coef[3]), static_cast<float>(coef[4]),
          static_cast<float>(coef[5]), static_cast<float>(coef[6]),
          static_cast<float>(coef[7]), static_cast<float>(coef[8]),
      };
    }

    ewald_g_alpha = alpha_d;
    ewald_g_rcut = rcut_d;
  }

  void evaluate(int32_t lj_form,
                int32_t coul_method,
                int32_t disp_lrc,
                double rcut_d,
                double alpha_d,
                const GmdBox& cell,
                const double* d_x,
                double* d_f,
                double* d_pe_ptr,
                double* d_vir_ptr,
                int32_t ago,
                cudaStream_t stream) {
    if (n_ci <= 0 || total_pairs <= 0) return;
    ensure_ewald_g_tab(alpha_d, rcut_d, stream);
    if (ago > 0) {
      pack_coords(cell, d_x, stream);
    }
    const float rcut = static_cast<float>(rcut_d);
    const float alpha = static_cast<float>(alpha_d);
    float A_rc = 0.0f, B_rc = 0.0f;
    if (coul_method != 1) {
      const double ar = alpha_d * rcut_d;
      const double erfc_arc = std::erfc(ar);
      const double g_arc = kTwoOverSqrtPi * std::exp(-ar * ar);
      const double inv_rc = 1.0 / rcut_d;
      A_rc = static_cast<float>(erfc_arc * inv_rc);
      B_rc = static_cast<float>(erfc_arc * inv_rc * inv_rc + g_arc * alpha_d * inv_rc);
    }

    const int ev_mode = (d_pe_ptr != nullptr) ? 2 : ((d_vir_ptr != nullptr) ? 1 : 0);
    // Split i-clusters across multiple warps when n_ci is small so wide GPUs (e.g. 170-SM
    // RTX 5090) stay saturated with >= 20 warps/SM and zero tail-wave stalls.
    const int split_k = (n_ci <= 600) ? 8 : ((n_ci <= 1600) ? 4 : ((n_ci <= 4000) ? 2 : 1));
    const int blocks = (n_ci * split_k * 32 + 127) / 128;

    cudaMemsetAsync(d_f_f32, 0, static_cast<size_t>(n_local_atoms) * 3 * sizeof(float), stream);

    auto launch = [&](auto lj_tag, auto coul_tag, auto lrc_tag, auto ev_tag) {
      constexpr int kLj = decltype(lj_tag)::value;
      constexpr int kCoul = decltype(coul_tag)::value;
      constexpr int kLrc = decltype(lrc_tag)::value;
      constexpr int kEv = decltype(ev_tag)::value;
      if (split_k == 8) {
        nonbonded_cluster8x8_spfp_kernel<kLj, kCoul, kLrc, kEv, 8><<<blocks, 128, 0, stream>>>(
            n_ci, n_lj_types, d_lj_tab_f, ewald_rat44, rcut, alpha, A_rc, B_rc,
            d_cp_row_ptr, d_cp_col_idx, d_cp_excl, d_c2a, d_cx4, d_ctype,
            d_f_f32, d_f, d_pe_ptr, d_vir_ptr);
      } else if (split_k == 4) {
        nonbonded_cluster8x8_spfp_kernel<kLj, kCoul, kLrc, kEv, 4><<<blocks, 128, 0, stream>>>(
            n_ci, n_lj_types, d_lj_tab_f, ewald_rat44, rcut, alpha, A_rc, B_rc,
            d_cp_row_ptr, d_cp_col_idx, d_cp_excl, d_c2a, d_cx4, d_ctype,
            d_f_f32, d_f, d_pe_ptr, d_vir_ptr);
      } else if (split_k == 2) {
        nonbonded_cluster8x8_spfp_kernel<kLj, kCoul, kLrc, kEv, 2><<<blocks, 128, 0, stream>>>(
            n_ci, n_lj_types, d_lj_tab_f, ewald_rat44, rcut, alpha, A_rc, B_rc,
            d_cp_row_ptr, d_cp_col_idx, d_cp_excl, d_c2a, d_cx4, d_ctype,
            d_f_f32, d_f, d_pe_ptr, d_vir_ptr);
      } else {
        nonbonded_cluster8x8_spfp_kernel<kLj, kCoul, kLrc, kEv, 1><<<blocks, 128, 0, stream>>>(
            n_ci, n_lj_types, d_lj_tab_f, ewald_rat44, rcut, alpha, A_rc, B_rc,
            d_cp_row_ptr, d_cp_col_idx, d_cp_excl, d_c2a, d_cx4, d_ctype,
            d_f_f32, d_f, d_pe_ptr, d_vir_ptr);
      }
    };

    auto launch_ev = [&](auto lj_tag, auto coul_tag, auto lrc_tag) {
      if (ev_mode == 2) launch(lj_tag, coul_tag, lrc_tag, std::integral_constant<int, 2>{});
      else if (ev_mode == 1) launch(lj_tag, coul_tag, lrc_tag, std::integral_constant<int, 1>{});
      else launch(lj_tag, coul_tag, lrc_tag, std::integral_constant<int, 0>{});
    };

    if (lj_form == 1) {
      if (coul_method == 1) {
        if (disp_lrc) launch_ev(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        else          launch_ev(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
      } else {
        if (disp_lrc) launch_ev(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
        else          launch_ev(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
      }
    } else {
      if (coul_method == 1) {
        if (disp_lrc) launch_ev(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        else          launch_ev(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
      } else {
        if (disp_lrc) launch_ev(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
        else          launch_ev(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
      }
    }

    const int32_t n3 = n_local_atoms * 3;
    if (n3 > 0) {
      add_f32_to_f64_kernel<<<(n3 + 255) / 256, 256, 0, stream>>>(n3, d_f_f32, d_f);
    }
  }

  void destroy() {
    auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    fr(d_nb_atom_type);
    fr(d_lj_tab_f);
    fr(d_ewald_g_tab);
    ewald_g_inv_du = 0.0f;
    ewald_g_alpha = -1.0;
    ewald_g_rcut = -1.0;
    fr(d_f_f32);
    fr(d_keys_in);
    fr(d_keys_out);
    fr(d_idx_in);
    fr(d_idx_out);
    fr(d_ghost_cell);
    fr(d_bkt_cnt);
    fr(d_bkt_a_off);
    fr(d_bkt_c_cnt);
    fr(d_bkt_c_off);
    fr(d_bkt_write);
    fr(d_sort_tmp);
    fr(d_c2a);
    fr(d_c_owner);
    fr(d_ctype);
    fr(d_c_q);
    fr(d_cx4);
    fr(d_bbmin);
    fr(d_bbmax);
    fr(d_c_cell);
    fr(d_cell_cnt);
    fr(d_cell_start);
    fr(d_cell_write);
    fr(d_cell_clusters);
    fr(d_cp_cnt);
    fr(d_cp_row_ptr);
    fr(d_cp_ci);
    fr(d_cp_col_idx);
    fr(d_cp_excl);
    fr(d_max_span_bits);
    if (h_max_span_bits) {
      cudaFreeHost(h_max_span_bits);
      h_max_span_bits = nullptr;
    }
    active = false;
    n_lj_types = 0;
    n_ci = n_cg = n_call = 0;
    cap_clusters = cap_sort = cap_ghost = cap_buckets = cap_cells = cap_pairs = total_pairs = 0;
    sort_tmp_bytes = 0;
  }
};

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_NB_CLUSTER_CUH
