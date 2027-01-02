// SPDX-License-Identifier: GPL-3.0-or-later
// Shared Spatial Domain Decomposition Core (`gmd_dd_core.cuh`) for GenerativeMD.
//
// Consolidates the common GPU subdomain memory lifecycle, MLIP `.so` bundle loading,
// nonbonded CSR table upload, 3D cell-list neighbor construction, and MLIP + CSR
// nonbonded evaluation shared by both single-node multi-GPU slab DD (`gmd_dd_engine.cu`)
// and multi-node distributed 3D brick DD (`gmd_dist_dd.cu`).

#ifndef GENERATIVEMD_GMD_DD_CORE_CUH
#define GENERATIVEMD_GMD_DD_CORE_CUH

#include "generativemd/gmd_c_api.h"
#include "gmd_cell.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef GMD_HAS_CUDA
#include <generativeqc/c_api/mlip_cuda.h>
#include "gmd_kernels.cuh"
#include "gmd_nb_cluster.cuh"
#include "gmd_progress.hpp"
#include "gmd_spatial_pairs.cuh"

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <dlfcn.h>
#endif

namespace gmd {

// Shared host-side classical nonbonded parameter table and exclusion CSR parsed
// from `gmd_topology_desc_t` for both slab DD and distributed 3D brick DD.
struct DdNonbondedHostData {
  bool enable_nonbonded = false;
  double nb_rcut = 0.0;
  double coul_alpha = 0.20;
  int32_t comb_rule = GMD_COMB_RULE_LORENTZ_BERTHELOT;
  int32_t coul_method = GMD_COUL_DSF;
  double pme_grid_spacing = 1.0;
  int32_t disp_lrc = 0;

  std::vector<double> h_q;
  std::vector<double> h_sigma;
  std::vector<double> h_epsilon;
  std::vector<int32_t> excl_row_ptr;
  std::vector<int32_t> excl_col_idx;
  int32_t n_lj_types = 0;
  std::vector<int32_t> h_atom_lj_type;
  std::vector<double> h_lj_sig_tab;
  std::vector<double> h_lj_eps_tab;

  // Populate nonbonded parameters and build the global sorted exclusion CSR.
  void parse_topology(int32_t n_total,
                      const gmd_topology_desc_t& tp,
                      double default_rcut,
                      bool allow_zero_alpha,
                      std::vector<int32_t>* out_pme_excl_pairs = nullptr) {
    enable_nonbonded = true;
    comb_rule = tp.comb_rule;
    coul_method = tp.coul_method;
    disp_lrc = tp.disp_lrc;
    nb_rcut = (tp.nb_rcut_ang > 0.0) ? tp.nb_rcut_ang : default_rcut;
    coul_alpha =
        allow_zero_alpha ? ((tp.coul_alpha >= 0.0) ? tp.coul_alpha : 0.20)
                         : ((tp.coul_alpha > 0.0) ? tp.coul_alpha : 0.20);
    pme_grid_spacing = (tp.pme_grid_spacing > 0.0) ? tp.pme_grid_spacing : 1.0;

    h_q.assign(n_total, 0.0);
    h_sigma.assign(n_total, 0.0);
    h_epsilon.assign(n_total, 0.0);
    if (tp.charges) h_q.assign(tp.charges, tp.charges + n_total);
    if (tp.sigma) h_sigma.assign(tp.sigma, tp.sigma + n_total);
    if (tp.epsilon) h_epsilon.assign(tp.epsilon, tp.epsilon + n_total);

    if (tp.n_lj_types > 0 && tp.atom_lj_types && tp.lj_sigma_table && tp.lj_epsilon_table) {
      n_lj_types = tp.n_lj_types;
      h_atom_lj_type.assign(tp.atom_lj_types, tp.atom_lj_types + n_total);
      const size_t t2 = static_cast<size_t>(tp.n_lj_types) * tp.n_lj_types;
      h_lj_sig_tab.assign(tp.lj_sigma_table, tp.lj_sigma_table + t2);
      h_lj_eps_tab.assign(tp.lj_epsilon_table, tp.lj_epsilon_table + t2);
    }

    if (out_pme_excl_pairs && tp.n_exclusions > 0 && tp.excl_pairs) {
      out_pme_excl_pairs->assign(tp.excl_pairs, tp.excl_pairs + 2 * tp.n_exclusions);
    }
    build_excl_csr_host(n_total, tp.n_exclusions, tp.excl_pairs, excl_row_ptr, excl_col_idx);
  }

  // Resolve pairwise LJ (sigma, epsilon) using NBFIX lookup table or combining rule.
  void resolve_lj_pair(int32_t gi, int32_t gj, double& out_sig, double& out_eps) const {
    if (n_lj_types > 0) {
      const int32_t ti = h_atom_lj_type[gi];
      const int32_t tj = h_atom_lj_type[gj];
      out_sig = h_lj_sig_tab[ti * n_lj_types + tj];
      out_eps = h_lj_eps_tab[ti * n_lj_types + tj];
    } else {
      combine_lj_pair(comb_rule, h_sigma[gi], h_sigma[gj], h_epsilon[gi], h_epsilon[gj],
                      out_sig, out_eps);
    }
  }
};

#ifdef GMD_HAS_CUDA

inline void dd_cuda_check(cudaError_t err, const char* ctx, const char* file, int line) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error in ") + ctx + " at " + file + ":" +
                             std::to_string(line) + ": " + cudaGetErrorString(err));
  }
}

// Compiled GQC MLIP CUDA shared-library handle and device type-remap table
// bound to a specific subdomain GPU context.
struct DdModelBundle {
  void* dl = nullptr;
  const gqc_mlip_cuda_info_t* info = nullptr;
  gqc_mlip_cuda_handle_t handle = nullptr;
  gqc_mlip_cuda_destroy_fn destroy_fn = nullptr;
  gqc_mlip_cuda_eval_device_fn eval_dev = nullptr;
  gqc_mlip_cuda_last_error_fn last_err = nullptr;
  std::vector<int32_t> sys_to_model;
  int32_t* d_sys_to_model = nullptr;
  int32_t* d_model_type = nullptr;

  // Open a compiled GQC MLIP `.so` on `dev_id`, map system species, and upload the remap table.
  void open_and_map(const char* so_path,
                    const char* weights_path,
                    const std::vector<std::string>& species_names,
                    int32_t dev_id,
                    bool auto_weights_bin) {
    if (!so_path || !so_path[0]) {
      throw std::runtime_error("Empty model so_path in spatial DD engine");
    }
    dd_cuda_check(cudaSetDevice(dev_id), "DdModelBundle::open", __FILE__, __LINE__);
    open_mlip_cuda_so(so_path, weights_path, dl, handle, info, destroy_fn, eval_dev, last_err,
                      nullptr, auto_weights_bin);
    try {
      sys_to_model = map_species_to_model_types(species_names, info, so_path,
                                                /*strict_t_ordinal=*/false);
      upload_dev(d_sys_to_model, sys_to_model.data(),
                 static_cast<size_t>(std::max<size_t>(1, species_names.size())));
    } catch (...) {
      close(dev_id, /*use_cuda=*/true);
      throw;
    }
  }

  void close(int32_t dev_id, bool use_cuda = true) {
    if (use_cuda) {
      cudaSetDevice(dev_id);
      if (d_sys_to_model) cudaFree(d_sys_to_model);
      if (d_model_type) cudaFree(d_model_type);
      d_sys_to_model = nullptr;
      d_model_type = nullptr;
      if (handle && destroy_fn) destroy_fn(handle);
      handle = nullptr;
    }
    if (dl) dlclose(dl);
    dl = nullptr;
  }
};

// Shared GPU subdomain buffers, 3D cell-list CSR builder, and MLIP + CSR nonbonded
// force evaluator inherited by both `SubdomainGpu` (multi-GPU slab DD) and
// `gmd_dist_dd_t` (multi-node distributed 3D brick DD).
struct DdGpuSubdomain {
  int32_t cap_local = 0;
  int32_t cap_nall = 0;
  int32_t cap_cells = 0;
  int32_t cap_edges = 0;

  int32_t nc[3] = {1, 1, 1};
  double cell_origin[3] = {};
  double inv_cell_h[3] = {};
  int32_t total_edges = 0;

  std::vector<DdModelBundle> models;

  // Device local buffers [cap_local]
  double* d_v = nullptr;
  double* d_x_hold = nullptr;
  double* d_mass = nullptr;
  double* d_inv_mass = nullptr;
  double* d_halo_df = nullptr;
  int32_t* d_nlist_cnt = nullptr;
  int32_t* d_row_ptr = nullptr;

  // Device global tag->local map [n_total + 1]
  int32_t* d_map_array = nullptr;

  // Device local + ghost buffers [cap_nall]
  double* d_x = nullptr;
  double* d_f = nullptr;
  int32_t* d_sys_type = nullptr;
  int32_t* d_tag = nullptr;
  int32_t* d_atom_cell = nullptr;
  float4* d_cell_x4 = nullptr;

  // Device cell-list CSR buffers
  int32_t* d_cell_counts = nullptr;
  int32_t* d_cell_start = nullptr;
  int32_t* d_cell_write = nullptr;
  int32_t* d_col_idx = nullptr;

  // Optional nonbonded tables [n_total] on this GPU
  double* d_q = nullptr;
  double* d_sigma = nullptr;
  double* d_epsilon = nullptr;
  int32_t* d_excl_row_ptr = nullptr;
  int32_t* d_excl_col_idx = nullptr;
  int32_t nb_csr_n_types = 0;
  int32_t* d_nb_csr_type = nullptr;
  double* d_nb_csr_tab4 = nullptr;

  // Scratch CUB scan workspace & scalar device/pinned reduction buffers
  void* d_cub_tmp = nullptr;
  size_t cub_tmp_bytes = 0;
  int32_t* d_need_rebuild = nullptr;
  double* d_ke = nullptr;
  double* d_topo_ev7 = nullptr;
  double* d_fire4 = nullptr;

  int32_t* h_need_rebuild = nullptr;
  int32_t* h_scalar_i32 = nullptr;
  double* h_ke = nullptr;
  double* h_topo_ev7 = nullptr;
  double* h_fire4 = nullptr;

  // Allocate persistent global map & scalar reduction buffers once on the active CUDA device.
  void init_common_scalars(int32_t n_total, size_t ke_count) {
    alloc_dev(d_map_array, static_cast<size_t>(n_total + 1));
    alloc_dev(d_need_rebuild, 1);
    alloc_dev(d_ke, ke_count);
    alloc_dev(d_topo_ev7, 7);
    alloc_dev(d_fire4, 4);

    alloc_host(h_need_rebuild, 1);
    alloc_host(h_scalar_i32, 1);
    alloc_host(h_ke, ke_count);
    alloc_host(h_topo_ev7, 7);
    alloc_host(h_fire4, 4);
  }

  void ensure_cub_cap(int32_t max_items) {
    size_t need = 0;
    dd_cuda_check(
        cub::DeviceScan::ExclusiveSum(nullptr, need, static_cast<int32_t*>(nullptr),
                                      static_cast<int32_t*>(nullptr), max_items),
        "DD ExclusiveSum size", __FILE__, __LINE__);
    if (need > cub_tmp_bytes) {
      cub_tmp_bytes = std::max<size_t>(need, 4096);
      free_dev_ptr(d_cub_tmp);
      dd_cuda_check(cudaMalloc(&d_cub_tmp, cub_tmp_bytes), "DD cudaMalloc(d_cub_tmp)",
                    __FILE__, __LINE__);
    }
  }

  void ensure_local_cap(int32_t req_local, const char* tag = "dd") {
    if (req_local <= cap_local) return;
    cap_local = req_local + req_local / 4 + 128;
    const size_t n = static_cast<size_t>(cap_local);
    realloc_dev(d_v, n * 3, tag);
    realloc_dev(d_x_hold, n * 3, tag);
    realloc_dev(d_mass, n, tag);
    realloc_dev(d_inv_mass, n, tag);
    realloc_dev(d_halo_df, n * 3, tag);
    realloc_dev(d_nlist_cnt, n + 1, tag);
    realloc_dev(d_row_ptr, n + 1, tag);
  }

  void ensure_nall_cap(int32_t req_nall, bool single_model_direct_types, const char* tag = "dd") {
    if (req_nall <= cap_nall) return;
    cap_nall = req_nall + req_nall / 4 + 256;
    const size_t n = static_cast<size_t>(cap_nall);
    realloc_dev(d_x, n * 3, tag);
    realloc_dev(d_f, n * 3, tag);
    realloc_dev(d_sys_type, n, tag);
    realloc_dev(d_tag, n, tag);
    realloc_dev(d_atom_cell, n, tag);
    realloc_dev(d_cell_x4, n, tag);
    if (!single_model_direct_types) {
      for (auto& m : models) realloc_dev(m.d_model_type, n, tag);
    }
  }

  void ensure_cell_cap(int32_t ncells, const char* tag = "dd") {
    if (ncells <= cap_cells) return;
    cap_cells = ncells + 64;
    const size_t c = static_cast<size_t>(cap_cells) + 1;
    realloc_dev(d_cell_counts, c, tag);
    realloc_dev(d_cell_start, c, tag);
    realloc_dev(d_cell_write, c, tag);
  }

  void ensure_edge_cap(int32_t req_edges, const char* tag = "dd") {
    if (req_edges <= cap_edges) return;
    cap_edges = req_edges + req_edges / 4 + 1024;
    realloc_dev(d_col_idx, static_cast<size_t>(cap_edges), tag);
  }

  // Upload classical nonbonded charges, LJ parameters, exclusion CSR, and pre-folded tab4 table.
  void upload_nonbonded_tables(int32_t n_total, const DdNonbondedHostData& nb) {
    const size_t nt = static_cast<size_t>(n_total);
    upload_dev(d_q, nb.h_q.data(), nt);
    upload_dev(d_sigma, nb.h_sigma.data(), nt);
    upload_dev(d_epsilon, nb.h_epsilon.data(), nt);
    upload_dev(d_excl_row_ptr, nb.excl_row_ptr.data(), nb.excl_row_ptr.size());
    if (!nb.excl_col_idx.empty()) {
      upload_dev(d_excl_col_idx, nb.excl_col_idx.data(), nb.excl_col_idx.size());
    }
    int32_t csr_T = 0;
    std::vector<int32_t> csr_types;
    std::vector<double> csr_tab4;
    if (build_nb_tab4_host(
            n_total, 0, nb.comb_rule, nb.nb_rcut, 1024, nb.n_lj_types,
            nb.h_atom_lj_type.empty() ? nullptr : nb.h_atom_lj_type.data(),
            nb.h_lj_sig_tab.empty() ? nullptr : nb.h_lj_sig_tab.data(),
            nb.h_lj_eps_tab.empty() ? nullptr : nb.h_lj_eps_tab.data(),
            nb.h_sigma.empty() ? nullptr : nb.h_sigma.data(),
            nb.h_epsilon.empty() ? nullptr : nb.h_epsilon.data(),
            csr_T, csr_types, csr_tab4)) {
      nb_csr_n_types = csr_T;
      upload_dev(d_nb_csr_type, csr_types.data(), nt);
      upload_dev(d_nb_csr_tab4, csr_tab4.data(), csr_tab4.size());
    }
  }

  // Remap multi-model species types and build the GPU O(N/P) 3D cell-list CSR neighbor list.
  void remap_types_and_build_nlist_gpu(int32_t nlocal,
                                       int32_t nall,
                                       double r_list,
                                       bool build_nlist,
                                       const double bmin[3],
                                       const double bmax[3],
                                       bool single_model_direct_types,
                                       cudaStream_t stream) {
    if (!single_model_direct_types && !models.empty() && nall > 0) {
      const int blk_all = (nall + 255) / 256;
      for (auto& m : models) {
        remap_model_types_kernel<<<blk_all, 256, 0, stream>>>(
            nall, d_sys_type, m.d_sys_to_model, m.d_model_type);
      }
    }
    if (nlocal > 0 && build_nlist) {
      const double cell_rc = std::max(r_list, 1.0);
      for (int a = 0; a < 3; ++a) {
        const double pad_c = r_list + 1.0;
        cell_origin[a] = bmin[a] - pad_c;
        const double span = (bmax[a] - bmin[a]) + 2.0 * pad_c;
        nc[a] = std::max(1, static_cast<int32_t>(std::floor(span / cell_rc)));
        inv_cell_h[a] = static_cast<double>(nc[a]) / span;
      }
      const int32_t ncells = nc[0] * nc[1] * nc[2];
      ensure_cell_cap(ncells);
      ensure_cub_cap(std::max(nlocal + 1, ncells + 1));

      total_edges = build_gpu_csr_nlist(
          nlocal, nall, cell_origin, inv_cell_h, nc, r_list, d_x, d_atom_cell, d_cell_counts,
          d_cell_start, d_cell_write, d_cell_x4, d_nlist_cnt, d_row_ptr, d_col_idx, d_cub_tmp,
          cub_tmp_bytes, h_scalar_i32, [this](int32_t req) { ensure_edge_cap(req); }, stream);
    } else {
      total_edges = 0;
    }
  }

  // Evaluate all compiled GQC MLIP `.so` models + TensorIR-compiled CSR nonbonded kernel
  // for this subdomain on the active GPU stream, accumulating local energy and virial.
  void eval_models_and_nb_gpu(const char* engine_label,
                              int32_t nlocal,
                              int32_t nall,
                              int32_t n_total,
                              int32_t ago,
                              bool need_e,
                              bool need_v,
                              bool single_model_direct_types,
                              const DdNonbondedHostData& nb,
                              const double lo[3],
                              const double box[3],
                              const int32_t pbc[3],
                              double& pe_acc,
                              double vir_acc[6],
                              cudaStream_t stream) {
    if (nlocal <= 0) return;
    for (auto& m : models) {
      const auto nv = make_csr_nlist_view(
          nlocal, nall, d_row_ptr, d_col_idx, total_edges, d_x,
          single_model_direct_types ? d_sys_type : m.d_model_type, d_tag, d_map_array, n_total,
          ago, need_e, need_v);

      double pe_m = 0.0;
      double vir_m[6] = {};
      const int32_t rc = m.eval_dev(m.handle, &nv, d_f, nullptr, need_e ? &pe_m : nullptr,
                                    need_v ? vir_m : nullptr, stream);
      if (rc != 0) {
        const char* msg = m.last_err ? m.last_err(m.handle) : "unknown";
        throw std::runtime_error(format_mlip_cuda_eval_error(
            engine_label, msg, m.info ? m.info->model_id : nullptr,
            m.info ? m.info->architecture : nullptr, m.info ? m.info->precision_mode : nullptr,
            nlocal, nall, total_edges));
      }
      if (need_e) pe_acc += pe_m;
      if (need_v) {
        for (int c = 0; c < 6; ++c) vir_acc[c] += vir_m[c];
      }
    }

    if (nb.enable_nonbonded) {
      double* d_pe_ptr = nullptr;
      double* d_vir_ptr = nullptr;
      if (need_e || need_v) {
        dd_cuda_check(cudaMemsetAsync(d_topo_ev7, 0, 7 * sizeof(double), stream),
                      "DD memset(d_topo_ev7)", __FILE__, __LINE__);
        if (need_e) d_pe_ptr = d_topo_ev7;
        if (need_v) d_vir_ptr = d_topo_ev7 + 1;
      }
      const auto box_nb = GmdBox::ortho(lo, box, pbc);
      const int32_t pbc_mask = (pbc[0] ? 1 : 0) | (pbc[1] ? 2 : 0) | (pbc[2] ? 4 : 0);
      double A_rc = 0.0, B_rc = 0.0;
      compute_dsf_shift_coeffs(nb.coul_method, nb.coul_alpha, nb.nb_rcut, A_rc, B_rc);
      const double sf_flag = nb.disp_lrc ? 0.0 : 1.0;
      dd_cuda_check(
          compiled_pairs::launch_nb_csr_lj12_fp64(
              nlocal, nb_csr_n_types, &box_nb.lx, &box_nb.inv_lx, pbc_mask, nullptr, nb.nb_rcut,
              kCoulombEvAng, nb.nb_rcut, nb.coul_alpha, A_rc, B_rc, sf_flag, d_row_ptr, d_col_idx,
              d_tag, d_excl_row_ptr, d_excl_col_idx, d_nb_csr_type, d_nb_csr_tab4, d_q, d_x, d_f,
              d_pe_ptr, d_vir_ptr, stream),
          "DD launch_nb_csr_lj12_fp64", __FILE__, __LINE__);
      if (need_e || need_v) {
        dd_cuda_check(cudaMemcpyAsync(h_topo_ev7, d_topo_ev7, 7 * sizeof(double),
                                      cudaMemcpyDeviceToHost, stream),
                      "DD memcpy(h_topo_ev7)", __FILE__, __LINE__);
        dd_cuda_check(cudaStreamSynchronize(stream), "DD sync(h_topo_ev7)", __FILE__, __LINE__);
        if (need_e) pe_acc += h_topo_ev7[0];
        if (need_v) {
          for (int c = 0; c < 6; ++c) vir_acc[c] += h_topo_ev7[1 + c];
        }
      }
    }
  }

  void destroy_common(int32_t dev_id, bool use_cuda = true) {
    for (auto& m : models) m.close(dev_id, use_cuda);
    models.clear();
    if (use_cuda) {
      cudaSetDevice(dev_id);
      free_dev_all(
          d_v, d_x_hold, d_mass, d_inv_mass, d_halo_df, d_nlist_cnt, d_row_ptr, d_map_array, d_x,
          d_f, d_sys_type, d_tag, d_atom_cell, d_cell_x4, d_cell_counts, d_cell_start,
          d_cell_write, d_col_idx, d_q, d_sigma, d_epsilon, d_excl_row_ptr, d_excl_col_idx,
          d_nb_csr_type, d_nb_csr_tab4, d_cub_tmp, d_need_rebuild, d_ke, d_topo_ev7, d_fire4);
      nb_csr_n_types = 0;
      free_host_all(h_need_rebuild, h_scalar_i32, h_ke, h_topo_ev7, h_fire4);
    }
  }
};

#endif  // GMD_HAS_CUDA

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_DD_CORE_CUH
