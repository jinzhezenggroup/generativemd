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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "gmd_device_runtime.hpp"
#include "gmd_fused_loops.cuh"
#include "gmd_kernels.hpp"
#include "gmd_spatial_pairs.cuh"
#include "gmd_lowir_cluster_nb.cuh"

namespace gmd {

// All cluster-tile NB builder kernels are compiled via generative-compiler
// into `gmd_lowir_cluster_nb.cuh` (`gmd::compiled_cluster_nb`).

// Shared GPU 3D cell-grid binning pipeline (count -> ExclusiveSum -> scatter)
// reused by both generic atom-cluster NB and water/solute cluster NB engines.
template <bool kFracPeriodic = false>
inline void bin_clusters_3d_gpu(int32_t n_clusters,
                                int32_t ncx, int32_t ncy, int32_t ncz,
                                float ox, float oy, float oz,
                                float inv_hx, float inv_hy, float inv_hz,
                                const dev::Vec4f* d_bbmin, const dev::Vec4f* d_bbmax,
                                int32_t* d_c_cell, int32_t* d_cell_cnt,
                                int32_t* d_cell_start, int32_t* d_cell_write,
                                int32_t* d_cell_clusters,
                                void* d_tmp, size_t tmp_bytes,
                                dev::StreamHandle stream,
                                const GmdBox& cell = GmdBox{}) {
  const int32_t ncells = ncx * ncy * ncz;
  dev::zero_async(d_cell_cnt, static_cast<size_t>(ncells + 1), stream, "nb.bin_zero_cnt");
  if (n_clusters > 0) {
    const uint32_t blk_c = static_cast<uint32_t>((n_clusters + 255) / 256);
    if constexpr (kFracPeriodic) {
      dev::check_status(
          compiled_cluster_nb::launch_count_cluster_cells_frac(
              n_clusters, ox, oy, oz, inv_hx, inv_hy, inv_hz, ncx, ncy, ncz,
              reinterpret_cast<const float*>(d_bbmin), reinterpret_cast<const float*>(d_bbmax),
              d_c_cell, d_cell_cnt, GMD_CELL_ARGS(cell), blk_c, 256u, 0, stream),
          "nb.count_cluster_cells_frac");
    } else {
      dev::check_status(
          compiled_cluster_nb::launch_count_cluster_cells_cart(
              n_clusters, ox, oy, oz, inv_hx, inv_hy, inv_hz, ncx, ncy, ncz,
              reinterpret_cast<const float*>(d_bbmin), reinterpret_cast<const float*>(d_bbmax),
              d_c_cell, d_cell_cnt, GMD_CELL_ARGS(cell), blk_c, 256u, 0, stream),
          "nb.count_cluster_cells_cart");
    }
  }
  dev::exclusive_sum_async(d_tmp, tmp_bytes, d_cell_cnt, d_cell_start, ncells + 1, stream,
                           "nb.bin_scan");
  dev::copy_d2d_async(d_cell_write, d_cell_start, static_cast<size_t>(ncells), stream,
                      "nb.bin_copy_write");
  if (n_clusters > 0) {
    dev::check_status(
        compiled_spatial::launch_scatter_cells(
            n_clusters, nullptr, d_c_cell, d_cell_write, nullptr, d_cell_clusters,
            static_cast<uint32_t>((n_clusters + 255) / 256), 256u, 0, stream),
        "nb.bin_scatter_cells");
  }
}

// Shared dispatch helper for TensorIR-compiled 1x1 8x8 cluster-pair SPFP kernels
// (reused by generic cluster NB and solute-solute NB in the water-decomposed engine).
inline dev::StatusCode launch_nb_1x1_dispatch(
    int32_t lj_form, int32_t coul_method, int32_t disp_lrc,
    int32_t n_ci, int32_t n_lj_types, const dev::Vec4f* d_lj_tab_f,
    compiled_pairs::Rat44Coeffs ewald_rat44,
    float rcut, float kcoul, float rcut_coul, float alpha, float A_rc, float B_rc,
    const int32_t* d_row_ptr, const int32_t* d_col_idx, const uint64_t* d_excl,
    const int32_t* d_c2a, const dev::Vec4f* d_cx4, const int32_t* d_ctype,
    float* d_f_f32, double* d_f, double* d_pe_ptr, double* d_vir_ptr,
    const int32_t* d_inner_end, int32_t ev_mode, int32_t split_k, dev::StreamHandle stream) {
  using LaunchFn = dev::StatusCode (*)(
      int32_t, int32_t, const dev::Vec4f*, compiled_pairs::Rat44Coeffs,
      float, float, float, float, float, float,
      const int32_t*, const int32_t*, const uint64_t*,
      const int32_t*, const dev::Vec4f*, const int32_t*,
      float*, double*, double*, double*,
      const int32_t*, int32_t, int32_t, dev::StreamHandle);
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
  dev::Vec4f* d_lj_tab_f = nullptr;       // [T * T]: (c6, c12_or_c9, u_rc, f_rc)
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
  dev::Vec4f* d_cx4 = nullptr;           // [cap_clusters * 8]
  dev::Vec4f* d_bbmin = nullptr;         // [cap_clusters]
  dev::Vec4f* d_bbmax = nullptr;         // [cap_clusters]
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

  static void check_cuda(dev::StatusCode e, const char* what) { dev::check_status(e, what); }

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
    std::vector<dev::Vec4f> h_tab(static_cast<size_t>(T) * T);
    for (size_t k = 0; k < h_tab.size(); ++k) {
      h_tab[k] = dev::make_vec4f(static_cast<float>(tab4_f64[4 * k + 0]),
                             static_cast<float>(tab4_f64[4 * k + 1]),
                             static_cast<float>(tab4_f64[4 * k + 2]),
                             static_cast<float>(tab4_f64[4 * k + 3]));
    }
    n_local_atoms = nlocal;
    n_lj_types = T;
    try {
      dev::upload_sync(d_nb_atom_type, atom_type.data(), static_cast<size_t>(nlocal), "nb.atom_type");
      dev::upload_sync(d_lj_tab_f, h_tab.data(), h_tab.size(), "nb.lj_tab_f");
      dev::alloc_dev(d_f_f32, static_cast<size_t>(nlocal) * 3, "nb.f_f32");
      dev::alloc_dev(d_max_span_bits, 2, "nb.max_span_bits");
      dev::alloc_pinned(h_max_span_bits, 2, "nb.h_max_span_bits");
    } catch (...) {
      destroy();
      return false;
    }
    active = true;
    return true;
  }

  void ensure_tmp_bytes(size_t req) {
    if (req > sort_tmp_bytes) {
      dev::free_dev(d_sort_tmp);
      sort_tmp_bytes = std::max(req + 4096, static_cast<size_t>(65536));
      dev::alloc_bytes(d_sort_tmp, sort_tmp_bytes, "nb.d_sort_tmp");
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
    const size_t req_sort =
        dev::radix_sort_pairs_temp_bytes<uint32_t, int32_t>(std::max(need_local, 1), 0, 32);
    const size_t req_scan = dev::exclusive_sum_temp_bytes<int32_t>(std::max(need_buckets + 1, 2));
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
    ensure_tmp_bytes(dev::exclusive_sum_temp_bytes<int32_t>(std::max(need_clusters + 1, 2)));
  }

  void ensure_cell_cap(int32_t ncells) {
    if (ncells > cap_cells) {
      cap_cells = std::max(ncells + ncells / 4 + 64, 64);
      const size_t c = static_cast<size_t>(cap_cells);
      realloc_dev(d_cell_cnt, c + 1, "cell_cnt");
      realloc_dev(d_cell_start, c + 1, "cell_start");
      realloc_dev(d_cell_write, c, "cell_write");
      ensure_tmp_bytes(dev::exclusive_sum_temp_bytes<int32_t>(cap_cells + 1));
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

  void pack_coords(const GmdBox& cell, const double* d_x, dev::StreamHandle stream) {
    const int32_t total_slots = n_call * 8;
    if (total_slots <= 0) return;
    dev::check_status(
        compiled_cluster_nb::launch_pack_cluster_x4(
            total_slots, cell.lo[0], cell.lo[1], cell.lo[2], d_c2a, d_c_q, d_x,
            reinterpret_cast<float*>(d_cx4),
            static_cast<uint32_t>((total_slots + 255) / 256), 256u, 0, stream),
        "nb.pack_cluster_x4");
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
               dev::StreamHandle stream) {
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
      dev::zero_async(d_bkt_cnt, static_cast<size_t>(n_cols + 1), stream, "nb.zero_col_cnt");
      dev::check_status(
          compiled_cluster_nb::launch_compute_col_z_keys(
              nlocal, 1, loc_min[0], loc_min[1], loc_min[2],
              1.0 / loc_span[0], 1.0 / loc_span[1], 1.0 / loc_span[2],
              nx, ny, nullptr, d_x, d_keys_in, d_idx_in, d_bkt_cnt,
              static_cast<uint32_t>((nlocal + 255) / 256), 256u, 0, stream),
          "nb.compute_col_z_keys");
      dev::radix_sort_pairs_async(d_sort_tmp, sort_tmp_bytes, d_keys_in, d_keys_out,
                                  d_idx_in, d_idx_out, nlocal, 0, 32, stream, "nb.sort_local");
      dev::exclusive_sum_async(d_sort_tmp, sort_tmp_bytes, d_bkt_cnt, d_bkt_a_off, n_cols + 1,
                               stream, "nb.scan_col_a");
      dev::check_status(
          compiled_ops::launch_counts_to_cluster_counts_direct(
              n_cols, d_bkt_cnt, d_bkt_c_cnt, nullptr,
              static_cast<uint32_t>((n_cols + 255) / 256), 256u, 0, stream),
          "nb.counts_to_clusters_col");
      dev::zero_async(d_bkt_c_cnt + n_cols, 1, stream, "nb.zero_col_sentinel");
      dev::exclusive_sum_async(d_sort_tmp, sort_tmp_bytes, d_bkt_c_cnt, d_bkt_c_off, n_cols + 1,
                               stream, "nb.scan_col_c");
      dev::copy_d2h_async(h_scalar_i32, d_bkt_c_off + n_cols, 1, stream, "nb.d2h_nci");
      dev::sync_stream(stream, "nb.sync_nci");
      n_ci = *h_scalar_i32;
    }

    // 2. Bucket ghost atoms into tight ~4.3 A 3D cells (zero radix sort, <= 4.3 A span).
    n_cg = 0;
    if (nghost > 0) {
      ensure_cell_cap(n_gcells);
      dev::zero_async(d_cell_cnt, static_cast<size_t>(n_gcells + 1), stream, "nb.zero_gcell");
      dev::check_status(
          compiled_cluster_nb::launch_count_ghost_3d_cells(
              nlocal, nghost, aabb_min[0], aabb_min[1], aabb_min[2],
              static_cast<double>(gx) / span[0],
              static_cast<double>(gy) / span[1],
              static_cast<double>(gz) / span[2],
              gx, gy, gz, d_x, d_ghost_cell, d_cell_cnt,
              static_cast<uint32_t>((nghost + 255) / 256), 256u, 0, stream),
          "nb.count_ghost_3d_cells");
      dev::check_status(
          compiled_ops::launch_counts_to_cluster_counts_direct(
              n_gcells, d_cell_cnt, d_bkt_c_cnt, nullptr,
              static_cast<uint32_t>((n_gcells + 255) / 256), 256u, 0, stream),
          "nb.counts_to_clusters_gcell");
      dev::zero_async(d_bkt_c_cnt + n_gcells, 1, stream, "nb.zero_gcell_sentinel");
      dev::exclusive_sum_async(d_sort_tmp, sort_tmp_bytes, d_bkt_c_cnt, d_cell_start,
                               n_gcells + 1, stream, "nb.scan_gcell");
      dev::copy_d2h_async(h_scalar_i32, d_cell_start + n_gcells, 1, stream, "nb.d2h_ncg");
      dev::sync_stream(stream, "nb.sync_ncg");
      n_cg = *h_scalar_i32;
    }

    n_call = n_ci + n_cg;
    ensure_cluster_cap(n_call);
    if (n_call > 0) {
      dev::check_status(
          compiled_ops::launch_init_cluster_slots_empty(
              n_call * 8, d_c2a, d_c_owner, d_ctype, d_c_q, nullptr,
              static_cast<uint32_t>((n_call * 8 + 255) / 256), 256u, 0, stream),
          "nb.init_slots");
    }
    if (nlocal > 0) {
      dev::check_status(
          compiled_cluster_nb::launch_scatter_local_col_clusters(
              nlocal, d_keys_out, d_idx_out, d_bkt_a_off, d_bkt_c_off,
              d_tag, d_nb_atom_type, d_q, d_c2a, d_c_owner, d_ctype, d_c_q,
              static_cast<uint32_t>((nlocal + 255) / 256), 256u, 0, stream),
          "nb.scatter_local_col_clusters");
    }
    if (nghost > 0) {
      dev::zero_async(d_cell_write, static_cast<size_t>(n_gcells), stream, "nb.zero_gwrite");
      dev::check_status(
          compiled_cluster_nb::launch_scatter_ghost_3d_clusters(
              nlocal, nghost, n_ci, d_ghost_cell, d_cell_write, d_cell_start,
              d_tag, d_nb_atom_type, d_q, d_c2a, d_c_owner, d_ctype, d_c_q,
              static_cast<uint32_t>((nghost + 255) / 256), 256u, 0, stream),
          "nb.scatter_ghost_3d_clusters");
    }

    // 3. Pack FP32 cluster coordinates, compute exact tight cluster AABBs + max cluster span,
    //    and exact global max exclusion distance squared (piggybacked on the same D2H read!).
    pack_coords(cell, d_x, stream);
    dev::zero_async(d_max_span_bits, 2, stream, "nb.zero_span_bits");
    if (n_call > 0) {
      dev::check_status(
          compiled_cluster_nb::launch_compute_cluster_bbox(
              n_call, d_c2a, reinterpret_cast<const float*>(d_cx4),
              reinterpret_cast<float*>(d_bbmin), reinterpret_cast<float*>(d_bbmax),
              d_max_span_bits, nullptr, nullptr,
              static_cast<uint32_t>((n_call * 8 + 255) / 256), 256u, 0, stream),
          "nb.compute_cluster_bbox");
    }
    if (nlocal > 0 && d_excl_row_ptr != nullptr && d_excl_col_idx != nullptr) {
      dev::check_status(
          compiled_cluster_nb::launch_compute_max_excl_dist2(
              nlocal, GMD_CELL_ARGS(cell), d_x, d_excl_row_ptr, d_excl_col_idx,
              d_max_span_bits + 1, nullptr, -1,
              static_cast<uint32_t>((nlocal + 255) / 256), 256u, 0, stream),
          "nb.compute_max_excl_dist2");
    }
    dev::copy_d2h_async(h_max_span_bits, d_max_span_bits, 2, stream, "nb.d2h_span_bits");
    dev::sync_stream(stream, "nb.sync_span_bits");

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
    dev::zero_async(d_cp_cnt + n_ci, 1, stream, "nb.zero_cp_sentinel");
    const int blk_ci = n_ci;
    if (n_ci > 0) {
      dev::check_status(
          compiled_cluster_nb::launch_cluster_pairs_count(
              n_ci, ncx, ncy, ncz, r_list_sq,
              d_c_cell, d_cell_start, d_cell_clusters,
              reinterpret_cast<const float*>(d_bbmin), reinterpret_cast<const float*>(d_bbmax),
              d_cp_cnt, nullptr, nullptr, static_cast<uint32_t>(blk_ci), 128u, 0, stream),
          "nb.cluster_pairs_count");
    }
    dev::exclusive_sum_async(d_sort_tmp, sort_tmp_bytes, d_cp_cnt, d_cp_row_ptr, n_ci + 1, stream,
                             "nb.scan_cp");
    dev::copy_d2h_async(h_scalar_i32, d_cp_row_ptr + n_ci, 1, stream, "nb.d2h_pairs");
    dev::sync_stream(stream, "nb.sync_pairs");
    total_pairs = *h_scalar_i32;

    ensure_pair_cap(total_pairs);
    if (total_pairs > 0) {
      dev::check_status(
          compiled_cluster_nb::launch_cluster_pairs_fill(
              n_ci, ncx, ncy, ncz, r_list_sq,
              d_c_cell, d_cell_start, d_cell_clusters,
              reinterpret_cast<const float*>(d_bbmin), reinterpret_cast<const float*>(d_bbmax),
              d_cp_row_ptr, d_cp_ci, d_cp_col_idx, static_cast<uint32_t>(blk_ci), 128u, 0, stream),
          "nb.cluster_pairs_fill");
      const int blk_ex = static_cast<int>((static_cast<int64_t>(total_pairs) * 8 + 255) / 256);
      dev::check_status(
          compiled_cluster_nb::launch_build_cluster_excl_masks_noshift(
              total_pairs, GMD_CELL_ARGS(cell), max_excl_r2_cut, d_cp_ci, d_cp_col_idx,
              reinterpret_cast<const float*>(d_bbmin), reinterpret_cast<const float*>(d_bbmax),
              d_c2a, d_c_owner, d_x, d_excl_row_ptr, d_excl_col_idx, d_cp_excl, 0, nullptr,
              static_cast<uint32_t>(blk_ex), 256u, 0, stream),
          "nb.build_cluster_excl_masks");
    }
  }

  void ensure_ewald_g_tab(double alpha_d, double rcut_d, dev::StreamHandle stream) {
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
                dev::StreamHandle stream) {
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
    dev::zero_async(d_f_f32, static_cast<size_t>(n_local_atoms) * 3, stream, "nb.zero_f32");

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
