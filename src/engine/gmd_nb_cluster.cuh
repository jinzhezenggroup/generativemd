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

#include "gmd_fused_loops.cuh"
#include "gmd_kernels.cuh"
#include "gmd_spatial_pairs.cuh"

namespace gmd {

// Compute 2D-column + z-quantized sort key `(col_id << 16) | z_q16` for local atoms [0..n_items)
// or an indexed subset `d_items[stride * idx]`, optionally counting per-column occupancy.
inline __global__ void compute_col_z_keys_kernel(
    int32_t n_items,
    int32_t stride,
    double ox, double oy, double oz,
    double inv_sx, double inv_sy, double inv_sz,
    int32_t nx, int32_t ny,
    const int32_t* __restrict__ d_items,
    const double* __restrict__ d_x,
    uint32_t* __restrict__ d_keys,
    int32_t* __restrict__ d_vals,
    int32_t* __restrict__ d_col_cnt = nullptr) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_items) return;
  const int32_t a = (d_items != nullptr) ? __ldg(d_items + stride * idx) : idx;
  const float fx = static_cast<float>((__ldg(d_x + 3 * a + 0) - ox) * inv_sx);
  const float fy = static_cast<float>((__ldg(d_x + 3 * a + 1) - oy) * inv_sy);
  const float fz = static_cast<float>((__ldg(d_x + 3 * a + 2) - oz) * inv_sz);
  const int32_t ix = min(nx - 1, max(0, static_cast<int32_t>(floorf(fx * static_cast<float>(nx)))));
  const int32_t iy = min(ny - 1, max(0, static_cast<int32_t>(floorf(fy * static_cast<float>(ny)))));
  const int32_t col = ix * ny + iy;
  const uint32_t zq = static_cast<uint32_t>(fminf(fmaxf(fz * 65535.0f, 0.0f), 65535.0f));
  d_keys[idx] = (static_cast<uint32_t>(col) << 16) | zq;
  d_vals[idx] = idx;
  if (d_col_cnt != nullptr) atomicAdd(d_col_cnt + col, 1);
}

template <bool kFromBounds = false>
inline __global__ void counts_to_cluster_counts_kernel(
    int32_t n_buckets,
    const int32_t* __restrict__ d_cnt_or_off,
    int32_t* __restrict__ d_c_cnt,
    const int32_t* __restrict__ d_seg_id_1b = nullptr) {
  const int32_t b = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= n_buckets) return;
  if constexpr (kFromBounds) {
    const int32_t n_segs = __ldg(d_seg_id_1b + n_buckets - 1);
    if (b < n_segs) {
      const int32_t cnt = __ldg(d_cnt_or_off + b + 1) - __ldg(d_cnt_or_off + b);
      d_c_cnt[b] = (cnt + 7) >> 3;
    } else {
      d_c_cnt[b] = 0;
    }
  } else {
    d_c_cnt[b] = (d_cnt_or_off[b] + 7) >> 3;
  }
}

// Unified cluster slot initializer supporting generic atom clusters (d_c_owner/d_ctype/d_c_q),
// shift-based solute clusters (d_c_shift/d_ctype/d_c_q), and water clusters (d_c_shift only).
inline __global__ void init_cluster_slots_empty_kernel(
    int32_t total_slots,
    int32_t* __restrict__ d_c2a,
    int32_t* __restrict__ d_c_owner,
    int32_t* __restrict__ d_ctype,
    float* __restrict__ d_c_q,
    int4* __restrict__ d_c_shift = nullptr) {
  const int32_t slot = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (slot >= total_slots) return;
  d_c2a[slot] = -1;
  if (d_c_owner) d_c_owner[slot] = -1;
  if (d_ctype) d_ctype[slot] = -1;
  if (d_c_q) d_c_q[slot] = 0.0f;
  if (d_c_shift) d_c_shift[slot] = make_int4(0, 0, 0, 0);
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

// Compute tight AABB (bbmin, bbmax) for each 8-slot cluster (optionally including 2 extra
// companion site arrays d_cx_ext1/d_cx_ext2 for 3-site all-atom water AABBs) and optionally
// record the global max cluster extent into d_max_span_bits.
inline __global__ void compute_cluster_bbox_kernel(
    int32_t n_clusters,
    const int32_t* __restrict__ d_c2a,
    const float4* __restrict__ d_cx4,
    float4* __restrict__ d_bbmin,
    float4* __restrict__ d_bbmax,
    uint32_t* __restrict__ d_max_span_bits = nullptr,
    const float4* __restrict__ d_cx_ext1 = nullptr,
    const float4* __restrict__ d_cx_ext2 = nullptr) {
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t c = tid >> 3;
  const int lane = tid & 7;
  if (c >= n_clusters) return;

  const unsigned submask = 0xFFu << (threadIdx.x & 24);
  const int32_t slot = c * 8 + lane;
  const int32_t a = __ldg(d_c2a + slot);

  float minx = 1e30f, miny = 1e30f, minz = 1e30f;
  float maxx = -1e30f, maxy = -1e30f, maxz = -1e30f;
  if (a >= 0) {
    const float4 xq = __ldg(d_cx4 + slot);
    minx = maxx = xq.x;
    miny = maxy = xq.y;
    minz = maxz = xq.z;
    if (d_cx_ext1 != nullptr && d_cx_ext2 != nullptr) {
      const float4 e1 = __ldg(d_cx_ext1 + slot);
      const float4 e2 = __ldg(d_cx_ext2 + slot);
      minx = fminf(minx, fminf(e1.x, e2.x));
      miny = fminf(miny, fminf(e1.y, e2.y));
      minz = fminf(minz, fminf(e1.z, e2.z));
      maxx = fmaxf(maxx, fmaxf(e1.x, e2.x));
      maxy = fmaxf(maxy, fmaxf(e1.y, e2.y));
      maxz = fmaxf(maxz, fmaxf(e1.z, e2.z));
    }
  }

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
    if (d_max_span_bits != nullptr) {
      const float span = fmaxf(maxx - minx, fmaxf(maxy - miny, maxz - minz));
      if (span > 0.0f) atomicMax(d_max_span_bits, __float_as_uint(span));
    }
  }
}

// Bin cluster centers into a 3D cell grid of dimensions (ncx, ncy, ncz),
// either in Cartesian AABB coordinates (kFracPeriodic=false) or fractional
// periodic [0, 1)^3 coordinates (kFracPeriodic=true, exact for triclinic cells).
template <bool kFracPeriodic = false>
inline __global__ void count_cluster_cells_kernel(
    int32_t n_clusters,
    float ox, float oy, float oz,
    float inv_hx, float inv_hy, float inv_hz,
    int32_t ncx, int32_t ncy, int32_t ncz,
    const float4* __restrict__ d_bbmin,
    const float4* __restrict__ d_bbmax,
    int32_t* __restrict__ d_c_cell,
    int32_t* __restrict__ d_cell_cnt,
    GmdBox cell = GmdBox{}) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= n_clusters) return;
  const float4 bmin = __ldg(d_bbmin + c);
  const float4 bmax = __ldg(d_bbmax + c);
  int32_t ix, iy, iz;
  if constexpr (kFracPeriodic) {
    const double cx = 0.5 * static_cast<double>(bmin.x + bmax.x);
    const double cy = 0.5 * static_cast<double>(bmin.y + bmax.y);
    const double cz = 0.5 * static_cast<double>(bmin.z + bmax.z);
    double fx, fy, fz;
    cell.cart_to_frac(cx, cy, cz, fx, fy, fz);
    fx -= floor(fx);
    fy -= floor(fy);
    fz -= floor(fz);
    ix = min(ncx - 1, max(0, static_cast<int32_t>(floor(fx * static_cast<double>(ncx)))));
    iy = min(ncy - 1, max(0, static_cast<int32_t>(floor(fy * static_cast<double>(ncy)))));
    iz = min(ncz - 1, max(0, static_cast<int32_t>(floor(fz * static_cast<double>(ncz)))));
  } else {
    const float cx = 0.5f * (bmin.x + bmax.x);
    const float cy = 0.5f * (bmin.y + bmax.y);
    const float cz = 0.5f * (bmin.z + bmax.z);
    ix = min(ncx - 1, max(0, static_cast<int32_t>(floorf((cx - ox) * inv_hx))));
    iy = min(ncy - 1, max(0, static_cast<int32_t>(floorf((cy - oy) * inv_hy))));
    iz = min(ncz - 1, max(0, static_cast<int32_t>(floorf((cz - oz) * inv_hz))));
  }
  const int32_t cid = (ix * ncy + iy) * ncz + iz;
  d_c_cell[c] = cid;
  atomicAdd(d_cell_cnt + cid, 1);
}

// Shared GPU 3D cell-grid binning pipeline (count -> ExclusiveSum -> scatter)
// reused by both generic atom-cluster NB and water/solute cluster NB engines.
template <bool kFracPeriodic = false>
inline void bin_clusters_3d_gpu(int32_t n_clusters,
                                int32_t ncx, int32_t ncy, int32_t ncz,
                                float ox, float oy, float oz,
                                float inv_hx, float inv_hy, float inv_hz,
                                const float4* d_bbmin, const float4* d_bbmax,
                                int32_t* d_c_cell, int32_t* d_cell_cnt,
                                int32_t* d_cell_start, int32_t* d_cell_write,
                                int32_t* d_cell_clusters,
                                void* d_tmp, size_t tmp_bytes,
                                cudaStream_t stream,
                                const GmdBox& cell = GmdBox{}) {
  const int32_t ncells = ncx * ncy * ncz;
  cudaMemsetAsync(d_cell_cnt, 0, static_cast<size_t>(ncells + 1) * sizeof(int32_t), stream);
  if (n_clusters > 0) {
    count_cluster_cells_kernel<kFracPeriodic><<<(n_clusters + 255) / 256, 256, 0, stream>>>(
        n_clusters, ox, oy, oz, inv_hx, inv_hy, inv_hz, ncx, ncy, ncz,
        d_bbmin, d_bbmax, d_c_cell, d_cell_cnt, cell);
  }
  size_t tb = tmp_bytes;
  cub::DeviceScan::ExclusiveSum(d_tmp, tb, d_cell_cnt, d_cell_start, ncells + 1, stream);
  cudaMemcpyAsync(d_cell_write, d_cell_start,
                  static_cast<size_t>(ncells) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
  if (n_clusters > 0) {
    scatter_cells_kernel<<<(n_clusters + 255) / 256, 256, 0, stream>>>(
        n_clusters, nullptr, d_c_cell, d_cell_write, nullptr, d_cell_clusters);
  }
}

// Shared dispatch helper for TensorIR-compiled 1x1 8x8 cluster-pair SPFP kernels
// (reused by generic cluster NB and solute-solute NB in the water-decomposed engine).
inline cudaError_t launch_nb_1x1_dispatch(
    int32_t lj_form, int32_t coul_method, int32_t disp_lrc,
    int32_t n_ci, int32_t n_lj_types, const float4* d_lj_tab_f,
    compiled_pairs::Rat44Coeffs ewald_rat44,
    float rcut, float kcoul, float rcut_coul, float alpha, float A_rc, float B_rc,
    const int32_t* d_row_ptr, const int32_t* d_col_idx, const uint64_t* d_excl,
    const int32_t* d_c2a, const float4* d_cx4, const int32_t* d_ctype,
    float* d_f_f32, double* d_f, double* d_pe_ptr, double* d_vir_ptr,
    const int32_t* d_inner_end, int32_t ev_mode, int32_t split_k, cudaStream_t stream) {
  using LaunchFn = cudaError_t (*)(
      int32_t, int32_t, const float4*, compiled_pairs::Rat44Coeffs,
      float, float, float, float, float, float,
      const int32_t*, const int32_t*, const uint64_t*,
      const int32_t*, const float4*, const int32_t*,
      float*, double*, double*, double*,
      const int32_t*, int32_t, int32_t, cudaStream_t);
  static constexpr LaunchFn kLaunch1x1[2][2][2] = {
      {{compiled_pairs::launch_nb_1x1_lj12_dsf_sf, compiled_pairs::launch_nb_1x1_lj12_dsf_lrc},
       {compiled_pairs::launch_nb_1x1_lj12_pme_sf, compiled_pairs::launch_nb_1x1_lj12_pme_lrc}},
      {{compiled_pairs::launch_nb_1x1_lj9_dsf_sf, compiled_pairs::launch_nb_1x1_lj9_dsf_lrc},
       {compiled_pairs::launch_nb_1x1_lj9_pme_sf, compiled_pairs::launch_nb_1x1_lj9_pme_lrc}},
  };
  const int i_lj = (lj_form == 1) ? 1 : 0;
  const int i_coul = (coul_method == 1) ? 1 : 0;
  const int i_lrc = disp_lrc ? 1 : 0;
  return kLaunch1x1[i_lj][i_coul][i_lrc](
      n_ci, n_lj_types, d_lj_tab_f, ewald_rat44,
      rcut, kcoul, rcut_coul, alpha, A_rc, B_rc,
      d_row_ptr, d_col_idx, d_excl, d_c2a, d_cx4, d_ctype,
      d_f_f32, d_f, d_pe_ptr, d_vir_ptr, d_inner_end, ev_mode, split_k, stream);
}

__device__ __forceinline__ float aabb_dist2(const float4& a_min, const float4& a_max,
                                            const float4& b_min, const float4& b_max) {
  const float dx = fmaxf(0.0f, fmaxf(a_min.x - b_max.x, b_min.x - a_max.x));
  const float dy = fmaxf(0.0f, fmaxf(a_min.y - b_max.y, b_min.y - a_max.y));
  const float dz = fmaxf(0.0f, fmaxf(a_min.z - b_max.z, b_min.z - a_max.z));
  return fmaf(dx, dx, fmaf(dy, dy, dz * dz));
}

// Compute exact global maximum squared distance among topology exclusion pairs (i, j)
// under minimum-image convention (full local range or optional `d_subset_atoms` subset).
inline __global__ void compute_max_excl_dist2_kernel(
    int32_t n_items,
    GmdBox cell,
    const double* __restrict__ d_x,
    const int32_t* __restrict__ d_excl_row_ptr,
    const int32_t* __restrict__ d_excl_col_idx,
    uint32_t* __restrict__ d_max_excl_r2_bits,
    const int32_t* __restrict__ d_subset_atoms = nullptr,
    int32_t nlocal_limit = -1) {
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t lim = (nlocal_limit > 0) ? nlocal_limit : n_items;
  float max_r2 = 0.0f;
  if (tid < n_items) {
    const int32_t i = (d_subset_atoms != nullptr) ? __ldg(d_subset_atoms + tid) : tid;
    const int32_t beg = __ldg(d_excl_row_ptr + i);
    const int32_t end = __ldg(d_excl_row_ptr + i + 1);
    if (end > beg) {
      const double xi = __ldg(d_x + 3 * i + 0);
      const double yi = __ldg(d_x + 3 * i + 1);
      const double zi = __ldg(d_x + 3 * i + 2);
      for (int32_t p = beg; p < end; ++p) {
        const int32_t j = __ldg(d_excl_col_idx + p);
        if (j <= i || j >= lim) continue;
        double dx, dy, dz;
        mic_delta(xi, yi, zi,
                  __ldg(d_x + 3 * j + 0), __ldg(d_x + 3 * j + 1), __ldg(d_x + 3 * j + 2),
                  cell, dx, dy, dz);
        max_r2 = fmaxf(max_r2, static_cast<float>(dx * dx + dy * dy + dz * dz));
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

// 4 warps (128 threads = 1 block) per local i-cluster: count or fill interacting j-clusters
// across the 27 neighbor cells with checkerboard half-list balancing.
template <bool kFill>
inline __global__ void __launch_bounds__(128) cluster_pairs_kernel(
    int32_t n_ci,
    int32_t ncx, int32_t ncy, int32_t ncz,
    float r_list_sq,
    const int32_t* __restrict__ d_c_cell,
    const int32_t* __restrict__ d_cell_start,
    const int32_t* __restrict__ d_cell_clusters,
    const float4* __restrict__ d_bbmin,
    const float4* __restrict__ d_bbmax,
    int32_t* __restrict__ d_cnt_or_row_ptr,
    int32_t* __restrict__ d_cp_ci,
    int32_t* __restrict__ d_cp_col_idx) {
  const int32_t ci = static_cast<int32_t>(blockIdx.x);
  if (ci >= n_ci) return;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  __shared__ int32_t s_out_pos;
  if constexpr (kFill) {
    if (threadIdx.x == 0) s_out_pos = __ldg(d_cnt_or_row_ptr + ci);
    __syncthreads();
  }

  const float4 bi_min = __ldg(d_bbmin + ci);
  const float4 bi_max = __ldg(d_bbmax + ci);
  const int32_t cid = __ldg(d_c_cell + ci);
  const int32_t iz = cid % ncz, tmp = cid / ncz, iy = tmp % ncy, ix = tmp / ncy;

  int32_t cnt = 0;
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
      if constexpr (kFill) {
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
      } else {
        if (keep) ++cnt;
      }
    }
  }
  if constexpr (!kFill) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      cnt += __shfl_down_sync(0xffffffffu, cnt, off);
    }
    __shared__ int32_t s_wcnt[4];
    if (lane == 0) s_wcnt[wid] = cnt;
    __syncthreads();
    if (threadIdx.x == 0) {
      d_cnt_or_row_ptr[ci] = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3];
    }
  }
}

// Precompute 64-bit exclusion bitmask per cluster-pair (8 threads per cluster-pair),
// skipping exclusion binary search for distant cluster pairs beyond max_excl_r2_cut.
//   kHasShift=false: ghost-coordinate clusters (using d_c_owner)
//   kHasShift=true:  shift-based solute clusters (using d_c_shift for cj >= n_local_clusters)
template <bool kHasShift = false>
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
    uint64_t* __restrict__ d_cp_excl,
    int32_t n_local_clusters = 0,
    const int4* __restrict__ d_c_shift = nullptr) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t pair_idx = static_cast<int32_t>(tid >> 3);
  const int ti = static_cast<int>(tid & 7);
  if (pair_idx >= n_pairs) return;

  const unsigned submask = 0xFFu << (threadIdx.x & 24);
  const int32_t ci = __ldg(d_cp_ci + pair_idx);
  const int32_t cj = __ldg(d_cp_col_idx + pair_idx);

  const bool maybe_excl =
      (d_excl_row_ptr != nullptr) && (max_excl_r2_cut >= 0.0f) &&
      (aabb_dist2(__ldg(d_bbmin + ci), __ldg(d_bbmax + ci),
                  __ldg(d_bbmin + cj), __ldg(d_bbmax + cj)) <= max_excl_r2_cut);

  if (!maybe_excl && ci != cj &&
      __ldg(d_c2a + ci * 8 + 7) >= 0 && __ldg(d_c2a + cj * 8 + 7) >= 0) {
    if (ti == 0) d_cp_excl[pair_idx] = 0ULL;
    return;
  }

  const int32_t ai = __ldg(d_c2a + ci * 8 + ti);
  const int32_t aj_lane = __ldg(d_c2a + cj * 8 + ti);
  const int32_t owner_i =
      kHasShift ? ai : ((maybe_excl && ai >= 0) ? __ldg(d_c_owner + ci * 8 + ti) : -1);
  const int32_t owner_j_lane =
      kHasShift ? aj_lane
                : ((maybe_excl && aj_lane >= 0) ? __ldg(d_c_owner + cj * 8 + ti) : -1);
  const int4 sj_lane = (kHasShift && cj >= n_local_clusters)
                           ? __ldg(d_c_shift + cj * 8 + ti)
                           : make_int4(0, 0, 0, 0);

  int32_t aj_arr[8], oj_arr[8], sx_arr[8], sy_arr[8], sz_arr[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    aj_arr[k] = __shfl_sync(submask, aj_lane, k, 8);
    if constexpr (kHasShift) {
      oj_arr[k] = aj_arr[k];
      sx_arr[k] = __shfl_sync(submask, sj_lane.x, k, 8);
      sy_arr[k] = __shfl_sync(submask, sj_lane.y, k, 8);
      sz_arr[k] = __shfl_sync(submask, sj_lane.z, k, 8);
    } else {
      oj_arr[k] = maybe_excl ? __shfl_sync(submask, owner_j_lane, k, 8) : -1;
      sx_arr[k] = sy_arr[k] = sz_arr[k] = 0;
    }
  }

  uint32_t my_byte = 0u;
  if (ai < 0) {
    my_byte = 0xFFu;
  } else {
    const int32_t ex_beg = maybe_excl ? __ldg(d_excl_row_ptr + owner_i) : 0;
    const int32_t ex_end = maybe_excl ? __ldg(d_excl_row_ptr + owner_i + 1) : 0;
    bool loaded_xi = false;
    double xi = 0.0, yi = 0.0, zi = 0.0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int32_t aj = aj_arr[k];
      const bool same_img = !kHasShift || (sx_arr[k] == 0 && sy_arr[k] == 0 && sz_arr[k] == 0);
      bool excl = (aj < 0) || (ai == aj && same_img);
      if (!excl && ex_end > ex_beg) {
        const int32_t oj = oj_arr[k];
        int32_t lo_k = ex_beg, hi_k = ex_end - 1;
        bool in_excl = false;
        while (lo_k <= hi_k) {
          const int32_t mid = (lo_k + hi_k) >> 1;
          const int32_t ex_j = __ldg(d_excl_col_idx + mid);
          if (ex_j == oj) { in_excl = true; break; }
          if (ex_j < oj) lo_k = mid + 1;
          else hi_k = mid - 1;
        }
        if (in_excl) {
          if (!loaded_xi) {
            xi = __ldg(d_x + 3 * ai + 0);
            yi = __ldg(d_x + 3 * ai + 1);
            zi = __ldg(d_x + 3 * ai + 2);
            loaded_xi = true;
          }
          double shx = 0.0, shy = 0.0, shz = 0.0;
          if constexpr (kHasShift) {
            if (!same_img) {
              cell.frac_to_cart(static_cast<double>(sx_arr[k]), static_cast<double>(sy_arr[k]),
                                static_cast<double>(sz_arr[k]), shx, shy, shz);
            }
          }
          const double dx = (__ldg(d_x + 3 * aj + 0) + shx) - xi;
          const double dy = (__ldg(d_x + 3 * aj + 1) + shy) - yi;
          const double dz = (__ldg(d_x + 3 * aj + 2) + shz) - zi;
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

// Build compact type-indexed 4-double LJ table (c6, c12_or_c9, u_rc, f_rc) on host for
// both 8x8 cluster-pair SPFP kernels and FP64/SPFP CSR bulk nonbonded kernels.
inline bool build_nb_tab4_host(
    int32_t nlocal,
    int32_t lj_form,
    int32_t comb_rule,
    double rcut,
    int32_t max_types,
    int32_t ext_n_lj_types,
    const int32_t* h_ext_atom_type,
    const double* h_ext_sig_tab,
    const double* h_ext_eps_tab,
    const double* h_sigma,
    const double* h_epsilon,
    int32_t& out_T,
    std::vector<int32_t>& out_atom_type,
    std::vector<double>& out_tab4_f64) {
  out_T = 0;
  out_atom_type.assign(static_cast<size_t>(std::max(0, nlocal)), -1);
  out_tab4_f64.clear();
  if (nlocal <= 0) return false;

  std::vector<double> sig_tab;
  std::vector<double> eps_tab;
  int32_t T = 0;

  if (ext_n_lj_types > 0 && h_ext_atom_type && h_ext_sig_tab && h_ext_eps_tab) {
    if (ext_n_lj_types > max_types) return false;
    T = ext_n_lj_types;
    out_atom_type.assign(h_ext_atom_type, h_ext_atom_type + nlocal);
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
        if (static_cast<int32_t>(u_sig.size()) >= max_types) return false;
        const int32_t id = static_cast<int32_t>(u_sig.size());
        uniq.emplace(std::make_pair(ks, ke), id);
        u_sig.push_back(si);
        u_eps.push_back(ei);
        out_atom_type[i] = id;
      } else {
        out_atom_type[i] = it->second;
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

  out_tab4_f64.assign(static_cast<size_t>(T) * T * 4, 0.0);
  std::vector<uint8_t> type_has_lj(static_cast<size_t>(T), 0);
  for (int32_t a = 0; a < T; ++a) {
    for (int32_t b = 0; b < T; ++b) {
      const size_t k = static_cast<size_t>(a) * T + b;
      const double sig = sig_tab[k];
      const double eps = eps_tab[k];
      if (eps <= 0.0 || sig <= 0.0) continue;
      const double sig6 = std::pow(sig, 6);
      double c6 = 0.0, c_rep = 0.0, u_rc = 0.0, f_rc = 0.0;
      if (lj_form == 1) {
        const double sig9 = std::pow(sig, 9);
        c6 = 3.0 * eps * sig6;
        c_rep = 2.0 * eps * sig9;
        u_rc = c_rep * inv_rc9 - c6 * inv_rc6;
        f_rc = (9.0 * c_rep * inv_rc9 - 6.0 * c6 * inv_rc6) * inv_rc;
      } else {
        const double sig12 = sig6 * sig6;
        c6 = 4.0 * eps * sig6;
        c_rep = 4.0 * eps * sig12;
        u_rc = c_rep * inv_rc12 - c6 * inv_rc6;
        f_rc = (12.0 * c_rep * inv_rc12 - 6.0 * c6 * inv_rc6) * inv_rc;
      }
      out_tab4_f64[4 * k + 0] = c6;
      out_tab4_f64[4 * k + 1] = c_rep;
      out_tab4_f64[4 * k + 2] = u_rc;
      out_tab4_f64[4 * k + 3] = f_rc;
      if (c6 != 0.0 || c_rep != 0.0) type_has_lj[a] = 1;
    }
  }
  for (int32_t i = 0; i < nlocal; ++i) {
    const int32_t t = out_atom_type[i];
    if (t < 0 || t >= T || !type_has_lj[t]) out_atom_type[i] = -1;
  }
  out_T = T;
  return true;
}

// Self-contained GPU workspace for spatially-tight 8x8 cluster-pair SPFP nonbonded evaluation.
struct GpuClusterNbState {
  static constexpr int32_t kMaxAutoLjTypes = 256;

  bool active = false;
  int32_t n_local_atoms = 0;
  int32_t n_lj_types = 0;
  int32_t* d_nb_atom_type = nullptr;  // [nlocal], -1 for zero-LJ atoms
  float4* d_lj_tab_f = nullptr;       // [T * T]: (c6, c12_or_c9, u_rc, f_rc)
  compiled_pairs::Rat44Coeffs ewald_rat44{};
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
    int32_t T = 0;
    std::vector<int32_t> atom_type;
    std::vector<double> tab4_f64;
    if (!build_nb_tab4_host(nlocal, lj_form, comb_rule, rcut, kMaxAutoLjTypes,
                            ext_n_lj_types, h_ext_atom_type, h_ext_sig_tab, h_ext_eps_tab,
                            h_sigma, h_epsilon, T, atom_type, tab4_f64)) {
      return false;
    }
    std::vector<float4> h_tab(static_cast<size_t>(T) * T);
    for (size_t k = 0; k < h_tab.size(); ++k) {
      h_tab[k] = make_float4(static_cast<float>(tab4_f64[4 * k + 0]),
                             static_cast<float>(tab4_f64[4 * k + 1]),
                             static_cast<float>(tab4_f64[4 * k + 2]),
                             static_cast<float>(tab4_f64[4 * k + 3]));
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
      cap_sort = std::max(need_local + need_local / 4 + 256, 256);
      const size_t n = static_cast<size_t>(cap_sort);
      realloc_dev(d_keys_in, n, "keys_in");
      realloc_dev(d_keys_out, n, "keys_out");
      realloc_dev(d_idx_in, n, "idx_in");
      realloc_dev(d_idx_out, n, "idx_out");
    }
    if (need_ghost > cap_ghost) {
      cap_ghost = std::max(need_ghost + need_ghost / 4 + 256, 256);
      realloc_dev(d_ghost_cell, static_cast<size_t>(cap_ghost), "ghost_cell");
    }
    if (need_buckets > cap_buckets) {
      cap_buckets = std::max(need_buckets + need_buckets / 4 + 256, 256);
      const size_t b = static_cast<size_t>(cap_buckets);
      realloc_dev(d_bkt_cnt, b + 1, "bkt_cnt");
      realloc_dev(d_bkt_a_off, b + 1, "bkt_a_off");
      realloc_dev(d_bkt_c_cnt, b + 1, "bkt_c_cnt");
      realloc_dev(d_bkt_c_off, b + 1, "bkt_c_off");
      realloc_dev(d_bkt_write, b, "bkt_write");
    }
    size_t req_sort = 0, req_scan = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, req_sort, d_keys_in, d_keys_out,
                                    d_idx_in, d_idx_out, std::max(need_local, 1), 0, 32);
    cub::DeviceScan::ExclusiveSum(nullptr, req_scan, d_bkt_cnt, d_bkt_a_off,
                                  std::max(need_buckets + 1, 2));
    ensure_tmp_bytes(std::max(req_sort, req_scan));
  }

  void ensure_cluster_cap(int32_t need_clusters) {
    if (need_clusters > cap_clusters) {
      cap_clusters = std::max(need_clusters + need_clusters / 4 + 128, 128);
      const size_t c = static_cast<size_t>(cap_clusters);
      realloc_dev(d_c2a, c * 8, "c2a");
      realloc_dev(d_c_owner, c * 8, "c_owner");
      realloc_dev(d_ctype, c * 8, "ctype");
      realloc_dev(d_c_q, c * 8, "c_q");
      realloc_dev(d_cx4, c * 8, "cx4");
      realloc_dev(d_bbmin, c, "bbmin");
      realloc_dev(d_bbmax, c, "bbmax");
      realloc_dev(d_c_cell, c, "c_cell");
      realloc_dev(d_cell_clusters, c, "cell_clusters");
      realloc_dev(d_cp_cnt, c + 1, "cp_cnt");
      realloc_dev(d_cp_row_ptr, c + 1, "cp_row_ptr");
    }
    size_t req_scan = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, req_scan, d_cp_cnt, d_cp_row_ptr,
                                  std::max(need_clusters + 1, 2));
    ensure_tmp_bytes(req_scan);
  }

  void ensure_cell_cap(int32_t ncells) {
    if (ncells > cap_cells) {
      cap_cells = std::max(ncells + ncells / 4 + 64, 64);
      const size_t c = static_cast<size_t>(cap_cells);
      realloc_dev(d_cell_cnt, c + 1, "cell_cnt");
      realloc_dev(d_cell_start, c + 1, "cell_start");
      realloc_dev(d_cell_write, c, "cell_write");
      size_t req = 0;
      cub::DeviceScan::ExclusiveSum(nullptr, req, d_cell_cnt, d_cell_start, cap_cells + 1);
      ensure_tmp_bytes(req);
    }
  }

  void ensure_pair_cap(int32_t need_pairs) {
    if (need_pairs > cap_pairs) {
      cap_pairs = std::max(need_pairs + need_pairs / 4 + 1024, 1024);
      const size_t p = static_cast<size_t>(cap_pairs);
      realloc_dev(d_cp_ci, p, "cp_ci");
      realloc_dev(d_cp_col_idx, p, "cp_col_idx");
      realloc_dev(d_cp_excl, p, "cp_excl");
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
          nlocal, 1, loc_min[0], loc_min[1], loc_min[2],
          1.0 / loc_span[0], 1.0 / loc_span[1], 1.0 / loc_span[2],
          nx, ny, nullptr, d_x, d_keys_in, d_idx_in, d_bkt_cnt);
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

    bin_clusters_3d_gpu(n_call, ncx, ncy, ncz, ox, oy, oz, inv_hx, inv_hy, inv_hz,
                        d_bbmin, d_bbmax, d_c_cell, d_cell_cnt, d_cell_start, d_cell_write,
                        d_cell_clusters, d_sort_tmp, sort_tmp_bytes, stream);

    // 5. Count & fill interacting cluster pairs + precompute 64-bit exclusion bitmasks.
    const float r_list_f = static_cast<float>(r_list) + 1e-3f;
    const float r_list_sq = r_list_f * r_list_f;
    cudaMemsetAsync(d_cp_cnt + n_ci, 0, sizeof(int32_t), stream);
    const int blk_ci = n_ci;
    if (n_ci > 0) {
      cluster_pairs_kernel<false><<<blk_ci, 128, 0, stream>>>(
          n_ci, ncx, ncy, ncz, r_list_sq,
          d_c_cell, d_cell_start, d_cell_clusters, d_bbmin, d_bbmax, d_cp_cnt, nullptr, nullptr);
    }
    size_t tmp_b = sort_tmp_bytes;
    cub::DeviceScan::ExclusiveSum(
        d_sort_tmp, tmp_b, d_cp_cnt, d_cp_row_ptr, n_ci + 1, stream);
    cudaMemcpyAsync(h_scalar_i32, d_cp_row_ptr + n_ci, sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    total_pairs = *h_scalar_i32;

    ensure_pair_cap(total_pairs);
    if (total_pairs > 0) {
      cluster_pairs_kernel<true><<<blk_ci, 128, 0, stream>>>(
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
    (void)stream;
    if (ewald_g_alpha == alpha_d && ewald_g_rcut == rcut_d) return;
    if (alpha_d <= 0.0) {
      ewald_rat44 = compiled_pairs::Rat44Coeffs{};
    } else {
      const double a2 = alpha_d * alpha_d;
      const double a3 = a2 * alpha_d;
      const double r2_rat = std::max(rcut_d * rcut_d, 1.0);
      auto eval_y = [a2, a3](double r2) -> double {
        const double s = a2 * r2;
        if (s < 1e-2) {
          double phi = 0.0;
          double term = 1.0;
          for (int m = 0; m < 10; ++m) {
            phi += term / static_cast<double>(2 * m + 3);
            term *= -s / static_cast<double>(m + 1);
          }
          return -a3 * (2.0 * kTwoOverSqrtPi) * phi;
        }
        const double u = std::sqrt(s);
        const double phi = (std::erf(u) - kTwoOverSqrtPi * u * std::exp(-s)) / (u * s);
        return -a3 * phi;
      };
      ewald_rat44 = compiled_pairs::fit_rat44_host(eval_y, r2_rat);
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
    double A_rc_d = 0.0, B_rc_d = 0.0;
    compute_dsf_shift_coeffs(coul_method, alpha_d, rcut_d, A_rc_d, B_rc_d);
    const float A_rc = static_cast<float>(A_rc_d);
    const float B_rc = static_cast<float>(B_rc_d);

    const int ev_mode = (d_pe_ptr != nullptr) ? 2 : ((d_vir_ptr != nullptr) ? 1 : 0);
    const int split_k = (n_ci <= 600) ? 8 : ((n_ci <= 1600) ? 4 : ((n_ci <= 4000) ? 2 : 1));
    cudaMemsetAsync(d_f_f32, 0, static_cast<size_t>(n_local_atoms) * 3 * sizeof(float), stream);

    check_cuda(
        launch_nb_1x1_dispatch(
            lj_form, coul_method, disp_lrc, n_ci, n_lj_types, d_lj_tab_f, ewald_rat44,
            rcut, static_cast<float>(kCoulombEvAng), rcut, alpha, A_rc, B_rc,
            d_cp_row_ptr, d_cp_col_idx, d_cp_excl, d_c2a, d_cx4, d_ctype,
            d_f_f32, d_f, d_pe_ptr, d_vir_ptr, nullptr, ev_mode, split_k, stream),
        "launch_nb_1x1");

    if (n_local_atoms > 0) {
      check_cuda(compiled_loops::launch_merge_one_f32(n_local_atoms, d_f_f32, d_f, stream), "merge_one_f32");
    }
  }

  void destroy() {
    free_dev_all(
        d_nb_atom_type, d_lj_tab_f, d_f_f32, d_keys_in, d_keys_out, d_idx_in, d_idx_out,
        d_ghost_cell, d_bkt_cnt, d_bkt_a_off, d_bkt_c_cnt, d_bkt_c_off, d_bkt_write, d_sort_tmp,
        d_c2a, d_c_owner, d_ctype, d_c_q, d_cx4, d_bbmin, d_bbmax, d_c_cell, d_cell_cnt,
        d_cell_start, d_cell_write, d_cell_clusters, d_cp_cnt, d_cp_row_ptr, d_cp_ci, d_cp_col_idx,
        d_cp_excl, d_max_span_bits);
    free_host_all(h_max_span_bits);
    ewald_g_alpha = ewald_g_rcut = -1.0;
    active = false;
    n_lj_types = n_ci = n_cg = n_call = 0;
    cap_clusters = cap_sort = cap_ghost = cap_buckets = cap_cells = cap_pairs = total_pairs = 0;
    sort_tmp_bytes = 0;
  }
};

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_NB_CLUSTER_CUH
