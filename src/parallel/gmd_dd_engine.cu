// SPDX-License-Identifier: GPL-3.0-or-later
// Multi-GPU Spatial Domain Decomposition Engine (`gmd_dd_engine_*`) for GenerativeMD.
//
// Partitions the 3D simulation box into spatial slabs across P GPUs (or P concurrent CUDA
// contexts/streams on 1+ GPUs) using OpenMP + CUDA Runtime:
//   1. Spatial slab partitioning along the longest periodic box axis (`dd_axis`)
//   2. Per-domain GPU O(N/P) 3D cell-list CSR neighbor list + compiled GQC MLIP `.so` handle
//   3. Forward 1-hop periodic + inter-domain ghost halo exchange (`r_list = r_cut + skin`)
//   4. Concurrent multi-GPU force evaluation (`#pragma omp parallel for num_threads(n_domains)`)
//   5. Reverse remote-ghost force folding (`d_map_array[remote_tag] == -1`) for exact machine-precision
//      energy, force, and virial parity against 1-GPU execution across DPA4C, NEP89, SW, EAM, LJ, ANI,
//      and classical nonbonded force fields
//   6. GPU-local Velocity Verlet / FIRE / CSVR / Langevin integration + automatic atom migration

#include "generativemd/gmd_c_api.h"
#include "gmd_dd_potential.hpp"

#ifdef GMD_HAS_CUDA

#include <generativeqc/c_api/mlip_cuda.h>
#include "gmd_cell.hpp"
#include "gmd_formats.hpp"
#include "gmd_fused_loops.cuh"
#include "gmd_kernels.cuh"
#include "gmd_nb_cluster.cuh"
#include "gmd_progress.hpp"

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define GMD_DD_CUDA_TRY(call)                                                                  \
  do {                                                                                         \
    cudaError_t _e = (call);                                                                   \
    if (_e != cudaSuccess) {                                                                   \
      throw std::runtime_error(std::string("CUDA error in DD engine at ") + __FILE__ + ":" +   \
                               std::to_string(__LINE__) + ": " + cudaGetErrorString(_e));      \
    }                                                                                          \
  } while (0)

namespace {

thread_local std::string g_dd_last_global_error;

// Pack shifted coordinates `d_x[d_src_idx[k]] + d_shift3[k]` contiguously on GPU.
inline __global__ void dd_pack_shifted_pos_kernel(
    int32_t count,
    const double* __restrict__ d_x,
    const int32_t* __restrict__ d_src_idx,
    const double* __restrict__ d_shift3,
    double* __restrict__ d_out) {
  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= count) return;
  const int32_t src = d_src_idx[k];
  d_out[3 * k + 0] = d_x[3 * src + 0] + d_shift3[3 * k + 0];
  d_out[3 * k + 1] = d_x[3 * src + 1] + d_shift3[3 * k + 1];
  d_out[3 * k + 2] = d_x[3 * src + 2] + d_shift3[3 * k + 2];
}

// Scatter-add incoming reverse ghost forces into owning local slots on GPU.
inline __global__ void dd_scatter_add_force_kernel(
    int32_t count,
    const double* __restrict__ d_in_f,
    const int32_t* __restrict__ d_dst_idx,
    double* __restrict__ d_f) {
  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= count) return;
  const int32_t dst = d_dst_idx[k];
  atomicAdd(d_f + 3 * dst + 0, d_in_f[3 * k + 0]);
  atomicAdd(d_f + 3 * dst + 1, d_in_f[3 * k + 1]);
  atomicAdd(d_f + 3 * dst + 2, d_in_f[3 * k + 2]);
}

struct PeerSendPlan {
  int32_t dst_dom = 0;          // destination subdomain receiving these ghosts
  int32_t src_offset = 0;       // contiguous offset into sender's flat d_out_* pool
  int32_t dst_slot_offset = 0;  // contiguous slot offset in receiver's [nlocal..nall)
  int32_t count = 0;
};

struct PeerRecvRef {
  int32_t src_dom = 0;
  int32_t plan_idx = 0;
};

struct DdLoadedBundle {
  void* dl = nullptr;
  const gqc_mlip_cuda_info_t* info = nullptr;
  gqc_mlip_cuda_handle_t handle = nullptr;
  gqc_mlip_cuda_destroy_fn destroy_fn = nullptr;
  gqc_mlip_cuda_eval_device_fn eval_dev = nullptr;
  gqc_mlip_cuda_last_error_fn last_err = nullptr;
  std::vector<int32_t> sys_to_model;
  int32_t* d_sys_to_model = nullptr;
  int32_t* d_model_type = nullptr;

  void close(int32_t dev_id) {
    cudaSetDevice(dev_id);
    if (d_sys_to_model) cudaFree(d_sys_to_model);
    if (d_model_type) cudaFree(d_model_type);
    d_sys_to_model = nullptr;
    d_model_type = nullptr;
    if (handle && destroy_fn) destroy_fn(handle);
    handle = nullptr;
    if (dl) dlclose(dl);
    dl = nullptr;
  }
};

struct GhostRoute {
  int32_t global_idx;       // 0-based global atom ID in [0..n_total)
  int32_t owner_dom;        // owning subdomain in [0..n_domains)
  int32_t owner_local_idx;  // local slot in owner_dom in [0..owner.nlocal)
  double shift[3];          // periodic coordinate shift (sx*Lx, sy*Ly, sz*Lz)
};

double dd_bussi_alpha(double ke, double ke_target, int64_t ndof, double dt_over_tau,
                      std::mt19937_64& rng) {
  if (ke <= 0.0 || dt_over_tau <= 0.0) return 1.0;
  const double c = std::exp(-dt_over_tau);
  std::normal_distribution<double> norm(0.0, 1.0);
  const double r1 = norm(rng);
  double r_sum_sq = 0.0;
  if (ndof > 1) {
    std::gamma_distribution<double> gam(0.5 * static_cast<double>(ndof - 1), 2.0);
    r_sum_sq = gam(rng);
  }
  const double factor = (1.0 - c) * ke_target / (static_cast<double>(ndof) * ke);
  const double ratio = c + factor * (r1 * r1 + r_sum_sq) + 2.0 * r1 * std::sqrt(c * factor);
  return std::sqrt(std::max(ratio, 1e-12));
}

struct SubdomainGpu {
  int32_t dom_id = 0;
  int32_t device_id = 0;
  cudaStream_t stream = nullptr;
  cudaEvent_t ev_pack = nullptr;
  cudaEvent_t ev_fwd_done = nullptr;
  cudaEvent_t ev_eval = nullptr;
  cudaEvent_t ev_rev_done = nullptr;

  int32_t nlocal = 0;
  int32_t nghost = 0;
  int32_t nall = 0;
  int32_t cap_local = 0;
  int32_t cap_nall = 0;
  int32_t cap_cells = 0;
  int32_t cap_edges = 0;

  // GPU-resident self-periodic ghost table (contiguous slice in [nlocal..nall))
  int32_t self_slot_offset = 0;
  int32_t self_count = 0;
  int32_t cap_self = 0;
  int32_t* d_self_src_idx = nullptr;
  double* d_self_shift = nullptr;

  // GPU-resident cross-domain peer halo pool (concatenated across all out_links)
  int32_t out_total = 0;
  int32_t cap_out = 0;
  int32_t* d_out_src_idx = nullptr;
  double* d_out_shift = nullptr;
  double* d_out_send_x = nullptr;
  double* d_out_recv_f = nullptr;
  std::vector<PeerSendPlan> out_links;
  std::vector<PeerRecvRef> in_links;

  std::vector<int32_t> local_to_global;  // [nlocal] -> 0-based global atom index
  std::vector<GhostRoute> ghost_routes;  // [nghost], sorted by (owner_dom, owner_local_idx)

  int32_t nc[3] = {1, 1, 1};
  double cell_origin[3] = {};
  double inv_cell_h[3] = {};
  int32_t total_edges = 0;

  std::vector<DdLoadedBundle> models;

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

  // Host halo communication scratch
  std::vector<double> h_x_local;
  std::vector<double> h_v_local;
  std::vector<double> h_x_ghost;
  std::vector<double> h_f_ghost;
  std::vector<double> h_halo_df;

  void ensure_cub_cap(int32_t max_items) {
    size_t need = 0;
    GMD_DD_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
        nullptr, need, static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), max_items));
    if (need > cub_tmp_bytes) {
      if (d_cub_tmp) cudaFree(d_cub_tmp);
      cub_tmp_bytes = std::max<size_t>(need, 4096);
      GMD_DD_CUDA_TRY(cudaMalloc(&d_cub_tmp, cub_tmp_bytes));
    }
  }

  void ensure_local_cap(int32_t req_local) {
    if (req_local <= cap_local) return;
    auto fr = [](auto*& p) {
      if (p) cudaFree(p);
      p = nullptr;
    };
    fr(d_v);
    fr(d_x_hold);
    fr(d_mass);
    fr(d_inv_mass);
    fr(d_halo_df);
    fr(d_nlist_cnt);
    fr(d_row_ptr);
    cap_local = req_local + req_local / 4 + 128;
    GMD_DD_CUDA_TRY(cudaMalloc(&d_v, static_cast<size_t>(cap_local) * 3 * sizeof(double)));
    GMD_DD_CUDA_TRY(cudaMalloc(&d_x_hold, static_cast<size_t>(cap_local) * 3 * sizeof(double)));
    GMD_DD_CUDA_TRY(cudaMalloc(&d_mass, static_cast<size_t>(cap_local) * sizeof(double)));
    GMD_DD_CUDA_TRY(cudaMalloc(&d_inv_mass, static_cast<size_t>(cap_local) * sizeof(double)));
    GMD_DD_CUDA_TRY(cudaMalloc(&d_halo_df, static_cast<size_t>(cap_local) * 3 * sizeof(double)));
    GMD_DD_CUDA_TRY(cudaMalloc(&d_nlist_cnt, static_cast<size_t>(cap_local + 1) * sizeof(int32_t)));
    GMD_DD_CUDA_TRY(cudaMalloc(&d_row_ptr, static_cast<size_t>(cap_local + 1) * sizeof(int32_t)));
  }

  void ensure_nall_cap(int32_t req_nall, bool single_model_direct_types) {
    if (req_nall <= cap_nall) return;
    auto fr = [](auto*& p) {
      if (p) cudaFree(p);
      p = nullptr;
    };
    fr(d_x);
    fr(d_f);
    fr(d_sys_type);
    fr(d_tag);
    fr(d_atom_cell);
    fr(d_cell_x4);
    cap_nall = req_nall + req_nall / 4 + 256;
    GMD_DD_CUDA_TRY(cudaMalloc(&d_x, static_cast<size_t>(cap_nall) * 3 * sizeof(double)));
    GMD_DD_CUDA_TRY(cudaMalloc(&d_f, static_cast<size_t>(cap_nall) * 3 * sizeof(double)));
    GMD_DD_CUDA_TRY(cudaMalloc(&d_sys_type, static_cast<size_t>(cap_nall) * sizeof(int32_t)));
    GMD_DD_CUDA_TRY(cudaMalloc(&d_tag, static_cast<size_t>(cap_nall) * sizeof(int32_t)));
    GMD_DD_CUDA_TRY(cudaMalloc(&d_atom_cell, static_cast<size_t>(cap_nall) * sizeof(int32_t)));
    GMD_DD_CUDA_TRY(cudaMalloc(&d_cell_x4, static_cast<size_t>(cap_nall) * sizeof(float4)));
    if (!single_model_direct_types) {
      for (auto& m : models) {
        if (m.d_model_type) cudaFree(m.d_model_type);
        GMD_DD_CUDA_TRY(
            cudaMalloc(&m.d_model_type, static_cast<size_t>(cap_nall) * sizeof(int32_t)));
      }
    }
  }

  void ensure_cell_cap(int32_t ncells) {
    if (ncells <= cap_cells) return;
    if (d_cell_counts) cudaFree(d_cell_counts);
    if (d_cell_start) cudaFree(d_cell_start);
    if (d_cell_write) cudaFree(d_cell_write);
    cap_cells = ncells + 64;
    GMD_DD_CUDA_TRY(
        cudaMalloc(&d_cell_counts, static_cast<size_t>(cap_cells + 1) * sizeof(int32_t)));
    GMD_DD_CUDA_TRY(
        cudaMalloc(&d_cell_start, static_cast<size_t>(cap_cells + 1) * sizeof(int32_t)));
    GMD_DD_CUDA_TRY(
        cudaMalloc(&d_cell_write, static_cast<size_t>(cap_cells + 1) * sizeof(int32_t)));
  }

  void ensure_edge_cap(int32_t req_edges) {
    if (req_edges <= cap_edges) return;
    if (d_col_idx) cudaFree(d_col_idx);
    cap_edges = req_edges + req_edges / 4 + 1024;
    GMD_DD_CUDA_TRY(cudaMalloc(&d_col_idx, static_cast<size_t>(cap_edges) * sizeof(int32_t)));
  }

  void ensure_self_cap(int32_t req_self) {
    if (req_self <= cap_self) return;
    if (d_self_src_idx) cudaFree(d_self_src_idx);
    if (d_self_shift) cudaFree(d_self_shift);
    cap_self = req_self + req_self / 4 + 128;
    GMD_DD_CUDA_TRY(cudaMalloc(&d_self_src_idx, static_cast<size_t>(cap_self) * sizeof(int32_t)));
    GMD_DD_CUDA_TRY(cudaMalloc(&d_self_shift, static_cast<size_t>(cap_self) * 3 * sizeof(double)));
  }

  void ensure_out_cap(int32_t req_out) {
    if (req_out <= cap_out) return;
    if (d_out_src_idx) cudaFree(d_out_src_idx);
    if (d_out_shift) cudaFree(d_out_shift);
    if (d_out_send_x) cudaFree(d_out_send_x);
    if (d_out_recv_f) cudaFree(d_out_recv_f);
    cap_out = req_out + req_out / 4 + 128;
    GMD_DD_CUDA_TRY(cudaMalloc(&d_out_src_idx, static_cast<size_t>(cap_out) * sizeof(int32_t)));
    GMD_DD_CUDA_TRY(cudaMalloc(&d_out_shift, static_cast<size_t>(cap_out) * 3 * sizeof(double)));
    GMD_DD_CUDA_TRY(cudaMalloc(&d_out_send_x, static_cast<size_t>(cap_out) * 3 * sizeof(double)));
    GMD_DD_CUDA_TRY(cudaMalloc(&d_out_recv_f, static_cast<size_t>(cap_out) * 3 * sizeof(double)));
  }

  void destroy() {
    cudaSetDevice(device_id);
    for (auto& m : models) m.close(device_id);
    models.clear();
    auto fr = [](auto*& p) {
      if (p) cudaFree(p);
      p = nullptr;
    };
    fr(d_self_src_idx);
    fr(d_self_shift);
    fr(d_out_src_idx);
    fr(d_out_shift);
    fr(d_out_send_x);
    fr(d_out_recv_f);
    fr(d_v);
    fr(d_x_hold);
    fr(d_mass);
    fr(d_inv_mass);
    fr(d_halo_df);
    fr(d_nlist_cnt);
    fr(d_row_ptr);
    fr(d_map_array);
    fr(d_x);
    fr(d_f);
    fr(d_sys_type);
    fr(d_tag);
    fr(d_atom_cell);
    fr(d_cell_x4);
    fr(d_cell_counts);
    fr(d_cell_start);
    fr(d_cell_write);
    fr(d_col_idx);
    fr(d_q);
    fr(d_sigma);
    fr(d_epsilon);
    fr(d_excl_row_ptr);
    fr(d_excl_col_idx);
    fr(d_nb_csr_type);
    fr(d_nb_csr_tab4);
    nb_csr_n_types = 0;
    fr(d_cub_tmp);
    fr(d_need_rebuild);
    fr(d_ke);
    fr(d_topo_ev7);
    fr(d_fire4);

    if (h_need_rebuild) cudaFreeHost(h_need_rebuild);
    if (h_scalar_i32) cudaFreeHost(h_scalar_i32);
    if (h_ke) cudaFreeHost(h_ke);
    if (h_topo_ev7) cudaFreeHost(h_topo_ev7);
    if (h_fire4) cudaFreeHost(h_fire4);
    h_need_rebuild = nullptr;
    h_scalar_i32 = nullptr;
    h_ke = nullptr;
    h_topo_ev7 = nullptr;
    h_fire4 = nullptr;

    if (ev_pack) cudaEventDestroy(ev_pack);
    if (ev_fwd_done) cudaEventDestroy(ev_fwd_done);
    if (ev_eval) cudaEventDestroy(ev_eval);
    if (ev_rev_done) cudaEventDestroy(ev_rev_done);
    ev_pack = ev_fwd_done = ev_eval = ev_rev_done = nullptr;

    if (stream) cudaStreamDestroy(stream);
    stream = nullptr;
  }
};

}  // namespace

struct gmd_dd_engine_t {
  std::string last_error;

  int32_t n_total = 0;
  int32_t n_domains = 1;
  int32_t dd_axis = 2;
  std::vector<int32_t> device_ids;
  std::vector<std::unique_ptr<SubdomainGpu>> doms;

  double lo[3] = {0.0, 0.0, 0.0};
  double box[3] = {100.0, 100.0, 100.0};
  int32_t pbc[3] = {1, 1, 1};
  double skin = 1.0;
  double ghost_rcut = 0.0;
  bool single_model_direct_types = false;
  bool has_mlip_models = false;
  bool has_fwd_event = false;
  bool has_rev_event = false;

  std::vector<std::string> species_names;
  std::vector<int32_t> h_atom_species;
  std::vector<int32_t> h_init_type;
  std::vector<int32_t> h_atom_ids;
  std::vector<double> h_mass;
  std::vector<double> h_inv_mass;
  std::vector<double> h_x;  // [3 * n_total] canonical global coordinates
  std::vector<double> h_v;  // [3 * n_total] canonical global velocities

  // Global atom -> (owner_dom, owner_local_idx)
  std::vector<int32_t> atom_owner_dom;
  std::vector<int32_t> atom_owner_loc;

  // Optional classical nonbonded + host bonded terms
  bool enable_nonbonded = false;
  int32_t comb_rule = GMD_COMB_RULE_LORENTZ_BERTHELOT;
  int32_t coul_method = GMD_COUL_DSF;
  int32_t disp_lrc = 0;
  int32_t n_lj_types = 0;
  double nb_rcut = 10.0;
  double coul_alpha = 0.20;
  bool has_bonded_host = false;
  std::vector<int32_t> bond_atoms;
  std::vector<double> bond_params;
  std::vector<int32_t> angle_atoms;
  std::vector<double> angle_params;
  std::vector<int32_t> dih_atoms;
  std::vector<double> dih_params;
  std::vector<int32_t> p14_atoms;
  std::vector<double> p14_scales;
  std::vector<double> h_q, h_sigma, h_epsilon;
  std::vector<int32_t> h_atom_lj_type;
  std::vector<double> h_lj_sig_tab, h_lj_eps_tab;

  ~gmd_dd_engine_t() {
    for (auto& d : doms) {
      if (d) d->destroy();
    }
  }

  void wrap_global_positions() {
    #pragma omp parallel for schedule(static)
    for (int32_t g = 0; g < n_total; ++g) {
      for (int a = 0; a < 3; ++a) {
        if (pbc[a] && box[a] > 0.0) {
          h_x[3 * g + a] -= box[a] * std::floor((h_x[3 * g + a] - lo[a]) / box[a]);
          if (h_x[3 * g + a] >= lo[a] + box[a]) h_x[3 * g + a] -= box[a];
        }
      }
    }
  }

  void gather_state_to_host(bool sync_v) {
    #pragma omp parallel for num_threads(n_domains) schedule(static)
    for (int32_t d = 0; d < n_domains; ++d) {
      auto& dom = *doms[d];
      GMD_DD_CUDA_TRY(cudaSetDevice(dom.device_id));
      if (dom.nlocal > 0) {
        dom.h_x_local.resize(static_cast<size_t>(dom.nlocal) * 3);
        GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.h_x_local.data(), dom.d_x,
                                        static_cast<size_t>(dom.nlocal) * 3 * sizeof(double),
                                        cudaMemcpyDeviceToHost, dom.stream));
        if (sync_v) {
          dom.h_v_local.resize(static_cast<size_t>(dom.nlocal) * 3);
          GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.h_v_local.data(), dom.d_v,
                                          static_cast<size_t>(dom.nlocal) * 3 * sizeof(double),
                                          cudaMemcpyDeviceToHost, dom.stream));
        }
        GMD_DD_CUDA_TRY(cudaStreamSynchronize(dom.stream));
        for (int32_t i = 0; i < dom.nlocal; ++i) {
          const int32_t g = dom.local_to_global[i];
          h_x[3 * g + 0] = dom.h_x_local[3 * i + 0];
          h_x[3 * g + 1] = dom.h_x_local[3 * i + 1];
          h_x[3 * g + 2] = dom.h_x_local[3 * i + 2];
          if (sync_v) {
            h_v[3 * g + 0] = dom.h_v_local[3 * i + 0];
            h_v[3 * g + 1] = dom.h_v_local[3 * i + 1];
            h_v[3 * g + 2] = dom.h_v_local[3 * i + 2];
          }
        }
      }
    }
  }

  // Partition global atoms into `n_domains` spatial slabs, build exact 3D periodic + inter-domain
  // ghost routes, upload to all GPUs concurrently, and build per-GPU cell-list CSR neighbor lists.
  void partition_and_rebuild_all() {
    wrap_global_positions();

    const double slab_w = box[dd_axis] / static_cast<double>(n_domains);
    for (int32_t d = 0; d < n_domains; ++d) {
      doms[d]->local_to_global.clear();
      doms[d]->ghost_routes.clear();
    }

    for (int32_t g = 0; g < n_total; ++g) {
      double u = (h_x[3 * g + dd_axis] - lo[dd_axis]) / slab_w;
      int32_t d = std::clamp(static_cast<int32_t>(std::floor(u)), 0, n_domains - 1);
      const int32_t loc = static_cast<int32_t>(doms[d]->local_to_global.size());
      doms[d]->local_to_global.push_back(g);
      atom_owner_dom[g] = d;
      atom_owner_loc[g] = loc;
    }

    const double r_list = ghost_rcut + skin;
    int32_t n_img[3] = {0, 0, 0};
    for (int a = 0; a < 3; ++a) {
      if (pbc[a] && ghost_rcut > 0.0) {
        n_img[a] = std::max(1, static_cast<int32_t>(std::ceil((r_list + 1e-6) / box[a])));
      }
    }

    // Build per-domain ghost halo routes in parallel over domains.
    #pragma omp parallel for num_threads(n_domains) schedule(static)
    for (int32_t d = 0; d < n_domains; ++d) {
      auto& dom = *doms[d];
      dom.nlocal = static_cast<int32_t>(dom.local_to_global.size());

      double bmin[3] = {lo[0], lo[1], lo[2]};
      double bmax[3] = {lo[0] + box[0], lo[1] + box[1], lo[2] + box[2]};
      bmin[dd_axis] = lo[dd_axis] + static_cast<double>(d) * slab_w;
      bmax[dd_axis] = lo[dd_axis] + static_cast<double>(d + 1) * slab_w;

      if (ghost_rcut > 0.0 && dom.nlocal > 0) {
        const double pad = r_list + 1e-3;
        for (int32_t g = 0; g < n_total; ++g) {
          const int32_t g_dom = atom_owner_dom[g];
          const int32_t g_loc = atom_owner_loc[g];
          const double xg = h_x[3 * g + 0], yg = h_x[3 * g + 1], zg = h_x[3 * g + 2];

          for (int sz = -n_img[2]; sz <= n_img[2]; ++sz) {
            const double pz = zg + static_cast<double>(sz) * box[2];
            if (pz < bmin[2] - pad || pz > bmax[2] + pad) continue;
            for (int sy = -n_img[1]; sy <= n_img[1]; ++sy) {
              const double py = yg + static_cast<double>(sy) * box[1];
              if (py < bmin[1] - pad || py > bmax[1] + pad) continue;
              for (int sx = -n_img[0]; sx <= n_img[0]; ++sx) {
                if (g_dom == d && sx == 0 && sy == 0 && sz == 0) continue;
                const double px = xg + static_cast<double>(sx) * box[0];
                if (px < bmin[0] - pad || px > bmax[0] + pad) continue;
                dom.ghost_routes.push_back(
                    {g, g_dom, g_loc,
                     {static_cast<double>(sx) * box[0],
                      static_cast<double>(sy) * box[1],
                      static_cast<double>(sz) * box[2]}});
              }
            }
          }
        }
      }

      // Sort ghost routes by `(owner_dom, owner_local_idx)` so every `(src_dom -> dst_dom)`
      // halo maps to a single contiguous range in `dom.d_x[nlocal..nall)` and `dom.d_f[nlocal..nall)`.
      std::sort(dom.ghost_routes.begin(), dom.ghost_routes.end(),
                [](const GhostRoute& a, const GhostRoute& b) {
                  if (a.owner_dom != b.owner_dom) return a.owner_dom < b.owner_dom;
                  if (a.owner_local_idx != b.owner_local_idx) {
                    return a.owner_local_idx < b.owner_local_idx;
                  }
                  if (a.shift[0] != b.shift[0]) return a.shift[0] < b.shift[0];
                  if (a.shift[1] != b.shift[1]) return a.shift[1] < b.shift[1];
                  return a.shift[2] < b.shift[2];
                });

      dom.nghost = static_cast<int32_t>(dom.ghost_routes.size());
      dom.nall = dom.nlocal + dom.nghost;

      GMD_DD_CUDA_TRY(cudaSetDevice(dom.device_id));
      dom.ensure_local_cap(std::max(1, dom.nlocal));
      dom.ensure_nall_cap(std::max(1, dom.nall), single_model_direct_types);

      // Prepare packed local + ghost host arrays and global tag->local map.
      std::vector<double> hx_all(static_cast<size_t>(std::max(1, dom.nall)) * 3, 0.0);
      std::vector<int32_t> htype_all(std::max(1, dom.nall), 0);
      std::vector<int32_t> htag_all(std::max(1, dom.nall), 1);
      std::vector<double> hv_loc(static_cast<size_t>(std::max(1, dom.nlocal)) * 3, 0.0);
      std::vector<double> hm_loc(std::max(1, dom.nlocal), 1.0);
      std::vector<double> him_loc(std::max(1, dom.nlocal), 0.0);
      std::vector<int32_t> h_map(n_total + 1, -1);

      for (int32_t i = 0; i < dom.nlocal; ++i) {
        const int32_t g = dom.local_to_global[i];
        hx_all[3 * i + 0] = h_x[3 * g + 0];
        hx_all[3 * i + 1] = h_x[3 * g + 1];
        hx_all[3 * i + 2] = h_x[3 * g + 2];
        hv_loc[3 * i + 0] = h_v[3 * g + 0];
        hv_loc[3 * i + 1] = h_v[3 * g + 1];
        hv_loc[3 * i + 2] = h_v[3 * g + 2];
        hm_loc[i] = h_mass[g];
        him_loc[i] = h_inv_mass[g];
        htype_all[i] = h_init_type[g];
        htag_all[i] = g + 1;
        h_map[g + 1] = i;
      }
      for (int32_t k = 0; k < dom.nghost; ++k) {
        const auto& gr = dom.ghost_routes[k];
        const int32_t slot = dom.nlocal + k;
        hx_all[3 * slot + 0] = h_x[3 * gr.global_idx + 0] + gr.shift[0];
        hx_all[3 * slot + 1] = h_x[3 * gr.global_idx + 1] + gr.shift[1];
        hx_all[3 * slot + 2] = h_x[3 * gr.global_idx + 2] + gr.shift[2];
        htype_all[slot] = h_init_type[gr.global_idx];
        htag_all[slot] = gr.global_idx + 1;
      }

      if (dom.nlocal > 0) {
        GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.d_x_hold, hx_all.data(),
                                        static_cast<size_t>(dom.nlocal) * 3 * sizeof(double),
                                        cudaMemcpyHostToDevice, dom.stream));
        GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.d_v, hv_loc.data(),
                                        static_cast<size_t>(dom.nlocal) * 3 * sizeof(double),
                                        cudaMemcpyHostToDevice, dom.stream));
        GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.d_mass, hm_loc.data(),
                                        static_cast<size_t>(dom.nlocal) * sizeof(double),
                                        cudaMemcpyHostToDevice, dom.stream));
        GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.d_inv_mass, him_loc.data(),
                                        static_cast<size_t>(dom.nlocal) * sizeof(double),
                                        cudaMemcpyHostToDevice, dom.stream));
      }
      if (dom.nall > 0) {
        GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.d_x, hx_all.data(),
                                        static_cast<size_t>(dom.nall) * 3 * sizeof(double),
                                        cudaMemcpyHostToDevice, dom.stream));
        GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.d_sys_type, htype_all.data(),
                                        static_cast<size_t>(dom.nall) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, dom.stream));
        GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.d_tag, htag_all.data(),
                                        static_cast<size_t>(dom.nall) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, dom.stream));
      }
      GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.d_map_array, h_map.data(),
                                      static_cast<size_t>(n_total + 1) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, dom.stream));
      GMD_DD_CUDA_TRY(cudaMemsetAsync(dom.d_need_rebuild, 0, sizeof(int32_t), dom.stream));

      if (!single_model_direct_types && !dom.models.empty() && dom.nall > 0) {
        const int blk_all = (dom.nall + 255) / 256;
        for (auto& m : dom.models) {
          gmd::remap_model_types_kernel<<<blk_all, 256, 0, dom.stream>>>(
              dom.nall, dom.d_sys_type, m.d_sys_to_model, m.d_model_type);
        }
      }

      // Build GPU O(N/P) 3D cell-list CSR over [0..dom.nall) for this subdomain.
      if (dom.nlocal > 0 && ghost_rcut > 0.0) {
        const double cell_rc = std::max(r_list, 1.0);
        for (int a = 0; a < 3; ++a) {
          const double pad_c = r_list + 1.0;
          dom.cell_origin[a] = bmin[a] - pad_c;
          const double span = (bmax[a] - bmin[a]) + 2.0 * pad_c;
          dom.nc[a] = std::max(1, static_cast<int32_t>(std::floor(span / cell_rc)));
          dom.inv_cell_h[a] = static_cast<double>(dom.nc[a]) / span;
        }
        const int32_t ncells = dom.nc[0] * dom.nc[1] * dom.nc[2];
        dom.ensure_cell_cap(ncells);
        dom.ensure_cub_cap(std::max(dom.nlocal + 1, ncells + 1));

        const int blk_all = (dom.nall + 255) / 256;
        GMD_DD_CUDA_TRY(cudaMemsetAsync(
            dom.d_cell_counts, 0, static_cast<size_t>(ncells + 1) * sizeof(int32_t), dom.stream));
        gmd::count_cells_kernel<<<blk_all, 256, 0, dom.stream>>>(
            dom.nall, dom.cell_origin[0], dom.cell_origin[1], dom.cell_origin[2],
            dom.inv_cell_h[0], dom.inv_cell_h[1], dom.inv_cell_h[2],
            dom.nc[0], dom.nc[1], dom.nc[2], dom.d_x, dom.d_atom_cell, dom.d_cell_counts);

        size_t tmp_bytes = dom.cub_tmp_bytes;
        GMD_DD_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
            dom.d_cub_tmp, tmp_bytes, dom.d_cell_counts, dom.d_cell_start, ncells + 1, dom.stream));
        GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.d_cell_write, dom.d_cell_start,
                                        static_cast<size_t>(ncells) * sizeof(int32_t),
                                        cudaMemcpyDeviceToDevice, dom.stream));
        gmd::scatter_cells_kernel<<<blk_all, 256, 0, dom.stream>>>(
            dom.nall, dom.d_x, dom.d_atom_cell, dom.d_cell_write, dom.d_cell_x4);

        const float r_csr_f = static_cast<float>(r_list) + 1e-3f;
        const float r_csr_sq = r_csr_f * r_csr_f;
        GMD_DD_CUDA_TRY(cudaMemsetAsync(dom.d_nlist_cnt + dom.nlocal, 0, sizeof(int32_t), dom.stream));
        if (dom.nlocal <= 512) {
          gmd::nlist_warp_kernel<1, false><<<dom.nlocal, 32, 0, dom.stream>>>(
              dom.nlocal, dom.nc[0], dom.nc[1], dom.nc[2], r_csr_sq,
              dom.d_x, dom.d_atom_cell, dom.d_cell_start, dom.d_cell_x4, dom.d_nlist_cnt, nullptr);
        } else {
          gmd::nlist_warp_kernel<4, false><<<(dom.nlocal + 3) / 4, 128, 0, dom.stream>>>(
              dom.nlocal, dom.nc[0], dom.nc[1], dom.nc[2], r_csr_sq,
              dom.d_x, dom.d_atom_cell, dom.d_cell_start, dom.d_cell_x4, dom.d_nlist_cnt, nullptr);
        }

        tmp_bytes = dom.cub_tmp_bytes;
        GMD_DD_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
            dom.d_cub_tmp, tmp_bytes, dom.d_nlist_cnt, dom.d_row_ptr, dom.nlocal + 1, dom.stream));
        GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.h_scalar_i32, dom.d_row_ptr + dom.nlocal,
                                        sizeof(int32_t), cudaMemcpyDeviceToHost, dom.stream));
        GMD_DD_CUDA_TRY(cudaStreamSynchronize(dom.stream));
        dom.total_edges = *dom.h_scalar_i32;
        dom.ensure_edge_cap(dom.total_edges);
        if (dom.total_edges > 0) {
          if (dom.nlocal <= 512) {
            gmd::nlist_warp_kernel<1, true><<<dom.nlocal, 32, 0, dom.stream>>>(
                dom.nlocal, dom.nc[0], dom.nc[1], dom.nc[2], r_csr_sq,
                dom.d_x, dom.d_atom_cell, dom.d_cell_start, dom.d_cell_x4,
                dom.d_row_ptr, dom.d_col_idx);
          } else {
            gmd::nlist_warp_kernel<4, true><<<(dom.nlocal + 3) / 4, 128, 0, dom.stream>>>(
                dom.nlocal, dom.nc[0], dom.nc[1], dom.nc[2], r_csr_sq,
                dom.d_x, dom.d_atom_cell, dom.d_cell_start, dom.d_cell_x4,
                dom.d_row_ptr, dom.d_col_idx);
          }
        }
      } else {
        dom.total_edges = 0;
      }
      GMD_DD_CUDA_TRY(cudaStreamSynchronize(dom.stream));
    }

    // Build GPU-resident self-periodic and cross-domain P2P halo routing tables once per rebuild.
    std::vector<std::vector<int32_t>> out_idx_host(n_domains);
    std::vector<std::vector<double>> out_shift_host(n_domains);
    for (int32_t d = 0; d < n_domains; ++d) {
      doms[d]->self_slot_offset = doms[d]->nlocal;
      doms[d]->self_count = 0;
      doms[d]->out_total = 0;
      doms[d]->out_links.clear();
      doms[d]->in_links.clear();
    }

    for (int32_t dst = 0; dst < n_domains; ++dst) {
      auto& ddom = *doms[dst];
      const int32_t ng = ddom.nghost;
      int32_t k = 0;
      while (k < ng) {
        const int32_t src = ddom.ghost_routes[k].owner_dom;
        int32_t end = k + 1;
        while (end < ng && ddom.ghost_routes[end].owner_dom == src) ++end;
        const int32_t cnt = end - k;
        const int32_t dst_slot_off = ddom.nlocal + k;
        if (src == dst) {
          ddom.self_slot_offset = dst_slot_off;
          ddom.self_count = cnt;
          std::vector<int32_t> s_idx(cnt);
          std::vector<double> s_sh(static_cast<size_t>(cnt) * 3);
          for (int32_t j = 0; j < cnt; ++j) {
            const auto& gr = ddom.ghost_routes[k + j];
            s_idx[j] = gr.owner_local_idx;
            s_sh[3 * j + 0] = gr.shift[0];
            s_sh[3 * j + 1] = gr.shift[1];
            s_sh[3 * j + 2] = gr.shift[2];
          }
          GMD_DD_CUDA_TRY(cudaSetDevice(ddom.device_id));
          ddom.ensure_self_cap(cnt);
          GMD_DD_CUDA_TRY(cudaMemcpyAsync(ddom.d_self_src_idx, s_idx.data(),
                                          static_cast<size_t>(cnt) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, ddom.stream));
          GMD_DD_CUDA_TRY(cudaMemcpyAsync(ddom.d_self_shift, s_sh.data(),
                                          static_cast<size_t>(cnt) * 3 * sizeof(double),
                                          cudaMemcpyHostToDevice, ddom.stream));
        } else {
          auto& sdom = *doms[src];
          const int32_t src_off = sdom.out_total;
          const int32_t plan_idx = static_cast<int32_t>(sdom.out_links.size());
          sdom.out_links.push_back({dst, src_off, dst_slot_off, cnt});
          ddom.in_links.push_back({src, plan_idx});
          sdom.out_total += cnt;
          auto& oi = out_idx_host[src];
          auto& os = out_shift_host[src];
          oi.reserve(oi.size() + cnt);
          os.reserve(os.size() + static_cast<size_t>(cnt) * 3);
          for (int32_t j = 0; j < cnt; ++j) {
            const auto& gr = ddom.ghost_routes[k + j];
            oi.push_back(gr.owner_local_idx);
            os.push_back(gr.shift[0]);
            os.push_back(gr.shift[1]);
            os.push_back(gr.shift[2]);
          }
        }
        k = end;
      }
    }

    for (int32_t src = 0; src < n_domains; ++src) {
      auto& sdom = *doms[src];
      GMD_DD_CUDA_TRY(cudaSetDevice(sdom.device_id));
      if (sdom.out_total > 0) {
        sdom.ensure_out_cap(sdom.out_total);
        GMD_DD_CUDA_TRY(cudaMemcpyAsync(sdom.d_out_src_idx, out_idx_host[src].data(),
                                        static_cast<size_t>(sdom.out_total) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, sdom.stream));
        GMD_DD_CUDA_TRY(cudaMemcpyAsync(sdom.d_out_shift, out_shift_host[src].data(),
                                        static_cast<size_t>(sdom.out_total) * 3 * sizeof(double),
                                        cudaMemcpyHostToDevice, sdom.stream));
      }
      GMD_DD_CUDA_TRY(cudaStreamSynchronize(sdom.stream));
    }
    has_fwd_event = false;
    has_rev_event = false;
  }

  // GPU-resident forward halo exchange on non-rebuild steps:
  //   - Same-domain periodic ghosts pack directly on-GPU into `d_x[self_slot_offset..]`.
  //   - Cross-domain ghosts pack on sender GPU into `d_out_send_x` and transfer directly into
  //     receiver's contiguous `d_x[dst_slot_offset..]` via `cudaMemcpyPeerAsync` (or D2D copy
  //     when domains share a GPU), synchronized purely with CUDA events (zero host roundtrip).
  void exchange_forward_ghost_positions() {
    #pragma omp parallel for num_threads(n_domains) schedule(static)
    for (int32_t d = 0; d < n_domains; ++d) {
      auto& dom = *doms[d];
      GMD_DD_CUDA_TRY(cudaSetDevice(dom.device_id));
      if (has_fwd_event && !dom.out_links.empty()) {
        for (const auto& L : dom.out_links) {
          GMD_DD_CUDA_TRY(cudaStreamWaitEvent(dom.stream, doms[L.dst_dom]->ev_fwd_done, 0));
        }
      }
      if (dom.self_count > 0) {
        dd_pack_shifted_pos_kernel<<<(dom.self_count + 255) / 256, 256, 0, dom.stream>>>(
            dom.self_count, dom.d_x, dom.d_self_src_idx, dom.d_self_shift,
            dom.d_x + static_cast<size_t>(dom.self_slot_offset) * 3);
      }
      if (dom.out_total > 0) {
        dd_pack_shifted_pos_kernel<<<(dom.out_total + 255) / 256, 256, 0, dom.stream>>>(
            dom.out_total, dom.d_x, dom.d_out_src_idx, dom.d_out_shift, dom.d_out_send_x);
        GMD_DD_CUDA_TRY(cudaEventRecord(dom.ev_pack, dom.stream));
      }
    }

    if (n_domains > 1) {
      #pragma omp parallel for num_threads(n_domains) schedule(static)
      for (int32_t dst = 0; dst < n_domains; ++dst) {
        auto& ddom = *doms[dst];
        GMD_DD_CUDA_TRY(cudaSetDevice(ddom.device_id));
        for (const auto& ref : ddom.in_links) {
          const auto& sdom = *doms[ref.src_dom];
          const auto& L = sdom.out_links[ref.plan_idx];
          GMD_DD_CUDA_TRY(cudaStreamWaitEvent(ddom.stream, sdom.ev_pack, 0));
          double* dst_ptr = ddom.d_x + static_cast<size_t>(L.dst_slot_offset) * 3;
          const double* src_ptr = sdom.d_out_send_x + static_cast<size_t>(L.src_offset) * 3;
          const size_t bytes = static_cast<size_t>(L.count) * 3 * sizeof(double);
          if (ddom.device_id == sdom.device_id) {
            GMD_DD_CUDA_TRY(
                cudaMemcpyAsync(dst_ptr, src_ptr, bytes, cudaMemcpyDeviceToDevice, ddom.stream));
          } else {
            GMD_DD_CUDA_TRY(cudaMemcpyPeerAsync(dst_ptr, ddom.device_id, src_ptr, sdom.device_id,
                                                bytes, ddom.stream));
          }
        }
        GMD_DD_CUDA_TRY(cudaEventRecord(ddom.ev_fwd_done, ddom.stream));
      }
      has_fwd_event = true;
    }
  }

  // Concurrent multi-GPU potential evaluation + reverse ghost-force folding across subdomains.
  void evaluate_all_domains(int32_t ago, bool need_e, bool need_v,
                            double* out_pe, double out_vir6[6]) {
    double pe_total = 0.0;
    double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;
    std::string thread_err;

    // 1. Concurrent force kernel execution across all `n_domains` GPUs/streams.
    #pragma omp parallel for num_threads(n_domains) \
        reduction(+ : pe_total, v0, v1, v2, v3, v4, v5) schedule(static)
    for (int32_t d = 0; d < n_domains; ++d) {
      try {
        auto& dom = *doms[d];
        if (dom.nlocal == 0) continue;
        GMD_DD_CUDA_TRY(cudaSetDevice(dom.device_id));
        if (has_rev_event && has_mlip_models && n_domains > 1 && !dom.in_links.empty()) {
          for (const auto& ref : dom.in_links) {
            GMD_DD_CUDA_TRY(cudaStreamWaitEvent(dom.stream, doms[ref.src_dom]->ev_rev_done, 0));
          }
        }
        GMD_DD_CUDA_TRY(cudaMemsetAsync(dom.d_f, 0,
                                        static_cast<size_t>(dom.nall) * 3 * sizeof(double),
                                        dom.stream));

        for (auto& m : dom.models) {
          gqc_mlip_cuda_nlist_view_t nv{};
          nv.nlocal = dom.nlocal;
          nv.nall = dom.nall;
          nv.inum = dom.nlocal;
          nv.d_neighbors = dom.d_col_idx;
          nv.d_row_ptr = dom.d_row_ptr;
          nv.neigh_stride = dom.total_edges;
          nv.neigh_layout = GQC_MLIP_NLIST_LAYOUT_CSR;
          nv.d_x = dom.d_x;
          nv.x_is_f32 = 0;
          nv.d_type = single_model_direct_types ? dom.d_sys_type : m.d_model_type;
          nv.d_tag = dom.d_tag;
          nv.d_map_array = dom.d_map_array;
          nv.tag_size = static_cast<int32_t>(sizeof(int32_t));
          nv.map_tag_max = n_total;
          nv.coord_to_angstrom = 1.0;
          nv.energy_from_ev = 1.0;
          nv.force_from_ev_ang = 1.0;
          nv.virial_from_ev = 1.0;
          nv.ago = ago;
          nv.compute_energy = need_e ? 1 : 0;
          nv.compute_virial = need_v ? 1 : 0;
          nv.newton_pair = 0;

          double pe_m = 0.0;
          double vir_m[6] = {};
          const int32_t rc = m.eval_dev(m.handle, &nv, dom.d_f, nullptr,
                                        need_e ? &pe_m : nullptr,
                                        need_v ? vir_m : nullptr, dom.stream);
          if (rc != 0) {
            const char* msg = m.last_err ? m.last_err(m.handle) : "unknown";
            throw std::runtime_error(gmd::format_mlip_cuda_eval_error(
                "DD gqc_mlip_cuda_eval_device", msg,
                m.info ? m.info->model_id : nullptr,
                m.info ? m.info->architecture : nullptr,
                m.info ? m.info->precision_mode : nullptr,
                dom.nlocal, dom.nall, dom.total_edges));
          }
          if (need_e) pe_total += pe_m;
          if (need_v) {
            v0 += vir_m[0];
            v1 += vir_m[1];
            v2 += vir_m[2];
            v3 += vir_m[3];
            v4 += vir_m[4];
            v5 += vir_m[5];
          }
        }

        if (enable_nonbonded) {
          double* d_pe_ptr = nullptr;
          double* d_vir_ptr = nullptr;
          if (need_e || need_v) {
            GMD_DD_CUDA_TRY(cudaMemsetAsync(dom.d_topo_ev7, 0, 7 * sizeof(double), dom.stream));
            if (need_e) d_pe_ptr = dom.d_topo_ev7;
            if (need_v) d_vir_ptr = dom.d_topo_ev7 + 1;
          }
          const auto box_nb = gmd::GmdBox::ortho(lo, box, pbc);
          const int32_t pbc_mask = (pbc[0] ? 1 : 0) | (pbc[1] ? 2 : 0) | (pbc[2] ? 4 : 0);
          double A_rc = 0.0, B_rc = 0.0;
          if (coul_method != 1) {
            const double ar = coul_alpha * nb_rcut;
            const double erfc_arc = std::erfc(ar);
            const double g_arc = gmd::kTwoOverSqrtPi * std::exp(-ar * ar);
            const double inv_rc = 1.0 / nb_rcut;
            A_rc = erfc_arc * inv_rc;
            B_rc = erfc_arc * inv_rc * inv_rc + g_arc * coul_alpha * inv_rc;
          }
          const double sf_flag = disp_lrc ? 0.0 : 1.0;
          GMD_DD_CUDA_TRY(gmd::compiled_pairs::launch_nb_csr_lj12_fp64(
              dom.nlocal, dom.nb_csr_n_types, &box_nb.lx, &box_nb.inv_lx, pbc_mask, nullptr,
              nb_rcut, gmd::kCoulombEvAng, nb_rcut, coul_alpha, A_rc, B_rc, sf_flag,
              dom.d_row_ptr, dom.d_col_idx, dom.d_tag, dom.d_excl_row_ptr, dom.d_excl_col_idx,
              dom.d_nb_csr_type, dom.d_nb_csr_tab4, dom.d_q, dom.d_x, dom.d_f,
              d_pe_ptr, d_vir_ptr, dom.stream));
          if (need_e || need_v) {
            GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.h_topo_ev7, dom.d_topo_ev7, 7 * sizeof(double),
                                            cudaMemcpyDeviceToHost, dom.stream));
            GMD_DD_CUDA_TRY(cudaStreamSynchronize(dom.stream));
            if (need_e) pe_total += dom.h_topo_ev7[0];
            if (need_v) {
              v0 += dom.h_topo_ev7[1];
              v1 += dom.h_topo_ev7[2];
              v2 += dom.h_topo_ev7[3];
              v3 += dom.h_topo_ev7[4];
              v4 += dom.h_topo_ev7[5];
              v5 += dom.h_topo_ev7[6];
            }
          }
        }

        if (has_mlip_models && n_domains > 1 && !dom.in_links.empty()) {
          GMD_DD_CUDA_TRY(cudaEventRecord(dom.ev_eval, dom.stream));
        }
      } catch (const std::exception& ex) {
        #pragma omp critical
        {
          if (thread_err.empty()) thread_err = ex.what();
        }
      }
    }
    if (!thread_err.empty()) throw std::runtime_error(thread_err);

    // 2. GPU-resident reverse ghost-force folding (remote-domain MLIP edge gradients via P2P +
    //    scatter-add on owning GPU; zero host roundtrip and zero cudaStreamSynchronize).
    if (has_mlip_models && n_domains > 1) {
      #pragma omp parallel for num_threads(n_domains) schedule(static)
      for (int32_t src = 0; src < n_domains; ++src) {
        auto& sdom = *doms[src];
        GMD_DD_CUDA_TRY(cudaSetDevice(sdom.device_id));
        if (sdom.out_total > 0) {
          for (const auto& L : sdom.out_links) {
            const auto& ddom = *doms[L.dst_dom];
            GMD_DD_CUDA_TRY(cudaStreamWaitEvent(sdom.stream, ddom.ev_eval, 0));
            double* dst_ptr = sdom.d_out_recv_f + static_cast<size_t>(L.src_offset) * 3;
            const double* src_ptr = ddom.d_f + static_cast<size_t>(L.dst_slot_offset) * 3;
            const size_t bytes = static_cast<size_t>(L.count) * 3 * sizeof(double);
            if (sdom.device_id == ddom.device_id) {
              GMD_DD_CUDA_TRY(cudaMemcpyAsync(dst_ptr, src_ptr, bytes, cudaMemcpyDeviceToDevice,
                                              sdom.stream));
            } else {
              GMD_DD_CUDA_TRY(cudaMemcpyPeerAsync(dst_ptr, sdom.device_id, src_ptr, ddom.device_id,
                                                  bytes, sdom.stream));
            }
          }
          dd_scatter_add_force_kernel<<<(sdom.out_total + 255) / 256, 256, 0, sdom.stream>>>(
              sdom.out_total, sdom.d_out_recv_f, sdom.d_out_src_idx, sdom.d_f);
        }
        GMD_DD_CUDA_TRY(cudaEventRecord(sdom.ev_rev_done, sdom.stream));
      }
      has_rev_event = true;
    }

    // 3. Optional host-side intramolecular bonded terms (only active for bonded MM topologies).
    if (has_bonded_host) {
      for (int32_t d = 0; d < n_domains; ++d) {
        doms[d]->h_halo_df.assign(static_cast<size_t>(doms[d]->nlocal) * 3, 0.0);
      }

      // Gather fresh coordinates into h_x and evaluate intramolecular bonds/angles/dihedrals/1-4.
      for (int32_t d = 0; d < n_domains; ++d) {
        auto& dom = *doms[d];
        if (dom.nlocal == 0) continue;
        GMD_DD_CUDA_TRY(cudaSetDevice(dom.device_id));
        dom.h_x_local.resize(static_cast<size_t>(dom.nlocal) * 3);
        GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.h_x_local.data(), dom.d_x,
                                        static_cast<size_t>(dom.nlocal) * 3 * sizeof(double),
                                        cudaMemcpyDeviceToHost, dom.stream));
        GMD_DD_CUDA_TRY(cudaStreamSynchronize(dom.stream));
        for (int32_t i = 0; i < dom.nlocal; ++i) {
          const int32_t g = dom.local_to_global[i];
          h_x[3 * g + 0] = dom.h_x_local[3 * i + 0];
          h_x[3 * g + 1] = dom.h_x_local[3 * i + 1];
          h_x[3 * g + 2] = dom.h_x_local[3 * i + 2];
        }
      }
      auto add_g_force = [&](int32_t g, double fx, double fy, double fz) {
        const int32_t od = atom_owner_dom[g];
        const int32_t ol = atom_owner_loc[g];
        doms[od]->h_halo_df[3 * ol + 0] += fx;
        doms[od]->h_halo_df[3 * ol + 1] += fy;
        doms[od]->h_halo_df[3 * ol + 2] += fz;
      };
      auto mic = [&](int32_t a, int32_t b, double& dx, double& dy, double& dz) {
        dx = h_x[3 * b + 0] - h_x[3 * a + 0];
        dy = h_x[3 * b + 1] - h_x[3 * a + 1];
        dz = h_x[3 * b + 2] - h_x[3 * a + 2];
        if (pbc[0]) dx -= box[0] * std::nearbyint(dx / box[0]);
        if (pbc[1]) dy -= box[1] * std::nearbyint(dy / box[1]);
        if (pbc[2]) dz -= box[2] * std::nearbyint(dz / box[2]);
      };
      const int32_t nb = static_cast<int32_t>(bond_atoms.size() / 2);
      for (int32_t b = 0; b < nb; ++b) {
        const int32_t i = bond_atoms[2 * b + 0], j = bond_atoms[2 * b + 1];
        const double k = bond_params[2 * b + 0], r0 = bond_params[2 * b + 1];
        double dx, dy, dz;
        mic(i, j, dx, dy, dz);
        const double r = std::sqrt(std::max(dx * dx + dy * dy + dz * dz, 1e-30));
        const double dr = r - r0;
        if (need_e) pe_total += 0.5 * k * dr * dr;
        const double fr = -k * dr / r;
        const double fjx = fr * dx, fjy = fr * dy, fjz = fr * dz;
        add_g_force(i, -fjx, -fjy, -fjz);
        add_g_force(j, fjx, fjy, fjz);
        if (need_v) {
          v0 += dx * fjx;
          v1 += dy * fjy;
          v2 += dz * fjz;
          v3 += dx * fjy;
          v4 += dx * fjz;
          v5 += dy * fjz;
        }
      }

      #pragma omp parallel for num_threads(n_domains) schedule(static)
      for (int32_t d = 0; d < n_domains; ++d) {
        auto& dom = *doms[d];
        if (dom.nlocal == 0) continue;
        GMD_DD_CUDA_TRY(cudaSetDevice(dom.device_id));
        const int32_t n3 = dom.nlocal * 3;
        GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.d_halo_df, dom.h_halo_df.data(),
                                        static_cast<size_t>(n3) * sizeof(double),
                                        cudaMemcpyHostToDevice, dom.stream));
        GMD_DD_CUDA_TRY(gmd::compiled_loops::launch_add_halo_forces(
            dom.nlocal, dom.d_halo_df, dom.d_f, dom.stream));
        GMD_DD_CUDA_TRY(cudaStreamSynchronize(dom.stream));
      }
    }

    if (out_pe) *out_pe = pe_total;
    if (out_vir6) {
      out_vir6[0] = v0;
      out_vir6[1] = v1;
      out_vir6[2] = v2;
      out_vir6[3] = v3;
      out_vir6[4] = v4;
      out_vir6[5] = v5;
    }
  }

  double compute_total_ke() {
    double ke_tot = 0.0;
    #pragma omp parallel for num_threads(n_domains) reduction(+ : ke_tot) schedule(static)
    for (int32_t d = 0; d < n_domains; ++d) {
      auto& dom = *doms[d];
      if (dom.nlocal == 0) continue;
      GMD_DD_CUDA_TRY(cudaSetDevice(dom.device_id));
      GMD_DD_CUDA_TRY(cudaMemsetAsync(dom.d_ke, 0, sizeof(double), dom.stream));
      GMD_DD_CUDA_TRY(gmd::compiled_loops::launch_kinetic_energy(
          dom.nlocal, gmd::kMvv2e, dom.d_mass, dom.d_v, dom.d_ke, dom.stream));
      GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.h_ke, dom.d_ke, sizeof(double),
                                      cudaMemcpyDeviceToHost, dom.stream));
      GMD_DD_CUDA_TRY(cudaStreamSynchronize(dom.stream));
      ke_tot += *dom.h_ke;
    }
    return ke_tot;
  }

  void init_maxwell_boltzmann_global(double temp_k, uint64_t seed) {
    std::fill(h_v.begin(), h_v.end(), 0.0);
    if (temp_k > 0.0) {
      std::mt19937_64 rng(seed);
      std::normal_distribution<double> norm(0.0, 1.0);
      double px = 0.0, py = 0.0, pz = 0.0, m_tot = 0.0;
      int32_t n_real = 0;
      for (int32_t g = 0; g < n_total; ++g) {
        if (h_mass[g] <= 0.0) continue;
        ++n_real;
        const double sd = std::sqrt(gmd::kBoltzEv * temp_k / (gmd::kMvv2e * h_mass[g]));
        h_v[3 * g + 0] = sd * norm(rng);
        h_v[3 * g + 1] = sd * norm(rng);
        h_v[3 * g + 2] = sd * norm(rng);
        px += h_mass[g] * h_v[3 * g + 0];
        py += h_mass[g] * h_v[3 * g + 1];
        pz += h_mass[g] * h_v[3 * g + 2];
        m_tot += h_mass[g];
      }
      const int64_t ndof = std::max<int64_t>(1, 3LL * n_real - 3LL);
      double ke = 0.0;
      for (int32_t g = 0; g < n_total; ++g) {
        if (h_mass[g] <= 0.0) continue;
        if (n_real > 1 && m_tot > 0.0) {
          h_v[3 * g + 0] -= px / m_tot;
          h_v[3 * g + 1] -= py / m_tot;
          h_v[3 * g + 2] -= pz / m_tot;
        }
        const double v2 =
            h_v[3 * g + 0] * h_v[3 * g + 0] + h_v[3 * g + 1] * h_v[3 * g + 1] +
            h_v[3 * g + 2] * h_v[3 * g + 2];
        ke += 0.5 * gmd::kMvv2e * h_mass[g] * v2;
      }
      const double target_ke = 0.5 * static_cast<double>(ndof) * gmd::kBoltzEv * temp_k;
      if (ke > 0.0) {
        const double sc = std::sqrt(target_ke / ke);
        for (double& vi : h_v) vi *= sc;
      }
    }
    // Scatter velocities to each owning subdomain GPU
    #pragma omp parallel for num_threads(n_domains) schedule(static)
    for (int32_t d = 0; d < n_domains; ++d) {
      auto& dom = *doms[d];
      if (dom.nlocal == 0) continue;
      GMD_DD_CUDA_TRY(cudaSetDevice(dom.device_id));
      dom.h_v_local.resize(static_cast<size_t>(dom.nlocal) * 3);
      for (int32_t i = 0; i < dom.nlocal; ++i) {
        const int32_t g = dom.local_to_global[i];
        dom.h_v_local[3 * i + 0] = h_v[3 * g + 0];
        dom.h_v_local[3 * i + 1] = h_v[3 * g + 1];
        dom.h_v_local[3 * i + 2] = h_v[3 * g + 2];
      }
      GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.d_v, dom.h_v_local.data(),
                                      static_cast<size_t>(dom.nlocal) * 3 * sizeof(double),
                                      cudaMemcpyHostToDevice, dom.stream));
      GMD_DD_CUDA_TRY(cudaStreamSynchronize(dom.stream));
    }
  }
};

extern "C" {

const char* gmd_dd_engine_last_error(gmd_dd_engine_handle_t handle) {
  return handle ? handle->last_error.c_str() : g_dd_last_global_error.c_str();
}

void gmd_dd_engine_destroy(gmd_dd_engine_handle_t handle) { delete handle; }

int32_t gmd_dd_engine_create(const gmd_system_desc_t* sys,
                             const gmd_potential_desc_t* pot,
                             int32_t n_domains,
                             const int32_t* device_ids,
                             gmd_dd_engine_handle_t* out_handle) {
  if (!sys || !pot || !out_handle || sys->n_atoms <= 0 || n_domains <= 0) {
    g_dd_last_global_error = "Invalid arguments to gmd_dd_engine_create";
    return 1;
  }
  *out_handle = nullptr;
  auto dd = std::make_unique<gmd_dd_engine_t>();

  try {
    // Ownership and periodic halo shifts use the diagonal box lengths.
    if (gmd::GmdBox::make(sys->lo, sys->box, sys->tilt, sys->pbc).is_triclinic) {
      throw std::runtime_error(
          "Spatial domain decomposition requires an orthorhombic cell. "
          "Use the single-system engine for triclinic cells.");
    }
    gmd::validate_dd_potential(*pot, /*is_slab_dd=*/true);
    int ngpu = 0;
    GMD_DD_CUDA_TRY(cudaGetDeviceCount(&ngpu));
    if (ngpu <= 0) throw std::runtime_error("No CUDA GPUs available for gmd_dd_engine_create");

    dd->n_total = sys->n_atoms;
    dd->n_domains = n_domains;
    dd->skin = (pot->skin_ang >= 0.0) ? pot->skin_ang : 1.0;
    for (int a = 0; a < 3; ++a) {
      dd->lo[a] = sys->lo[a];
      dd->box[a] = sys->box[a];
      dd->pbc[a] = sys->pbc[a] ? 1 : 0;
      if (dd->box[a] <= 0.0) throw std::runtime_error("System box dimensions must be positive");
    }
    // Choose longest periodic axis (or longest axis overall) for slab decomposition.
    int best_ax = 2;
    double best_L = -1.0;
    for (int a = 0; a < 3; ++a) {
      if (dd->pbc[a] && dd->box[a] > best_L) {
        best_L = dd->box[a];
        best_ax = a;
      }
    }
    if (best_L < 0.0) {
      for (int a = 0; a < 3; ++a) {
        if (dd->box[a] > best_L) {
          best_L = dd->box[a];
          best_ax = a;
        }
      }
    }
    dd->dd_axis = best_ax;

    dd->device_ids.resize(n_domains);
    for (int32_t d = 0; d < n_domains; ++d) {
      dd->device_ids[d] = device_ids ? device_ids[d] : (d % ngpu);
      if (dd->device_ids[d] < 0 || dd->device_ids[d] >= ngpu) {
        throw std::runtime_error("CUDA device ID out of range in gmd_dd_engine_create");
      }
    }

    dd->species_names.resize(sys->n_species);
    for (int32_t s = 0; s < sys->n_species; ++s) {
      dd->species_names[s] = sys->species_names[s] ? sys->species_names[s] : "";
    }
    dd->h_atom_species.assign(sys->atom_species, sys->atom_species + dd->n_total);
    dd->h_mass.assign(sys->masses, sys->masses + dd->n_total);
    dd->h_inv_mass.resize(dd->n_total);
    for (int32_t g = 0; g < dd->n_total; ++g) {
      dd->h_inv_mass[g] = (dd->h_mass[g] > 0.0) ? (1.0 / dd->h_mass[g]) : 0.0;
    }
    if (sys->atom_ids) {
      dd->h_atom_ids.assign(sys->atom_ids, sys->atom_ids + dd->n_total);
    } else {
      dd->h_atom_ids.resize(dd->n_total);
      for (int32_t g = 0; g < dd->n_total; ++g) dd->h_atom_ids[g] = g + 1;
    }
    dd->h_x.assign(sys->positions, sys->positions + 3 * dd->n_total);
    if (sys->velocities) {
      dd->h_v.assign(sys->velocities, sys->velocities + 3 * dd->n_total);
    } else {
      dd->h_v.assign(static_cast<size_t>(dd->n_total) * 3, 0.0);
    }
    dd->atom_owner_dom.assign(dd->n_total, 0);
    dd->atom_owner_loc.assign(dd->n_total, 0);

    std::vector<int32_t> ex_rp, ex_ci;
    if (pot->topology) {
      const auto& tp = *pot->topology;
      if (tp.n_bonds > 0) {
        dd->has_bonded_host = true;
        dd->bond_atoms.assign(tp.bond_atoms, tp.bond_atoms + 2 * tp.n_bonds);
        dd->bond_params.assign(tp.bond_params, tp.bond_params + 2 * tp.n_bonds);
      }
      if (tp.enable_nonbonded) {
        dd->enable_nonbonded = true;
        dd->comb_rule = tp.comb_rule;
        dd->coul_method = tp.coul_method;
        dd->disp_lrc = tp.disp_lrc;
        dd->nb_rcut = (tp.nb_rcut_ang > 0.0) ? tp.nb_rcut_ang : 10.0;
        dd->coul_alpha = (tp.coul_alpha >= 0.0) ? tp.coul_alpha : 0.20;
        dd->h_q.assign(dd->n_total, 0.0);
        dd->h_sigma.assign(dd->n_total, 0.0);
        dd->h_epsilon.assign(dd->n_total, 0.0);
        if (tp.charges) dd->h_q.assign(tp.charges, tp.charges + dd->n_total);
        if (tp.sigma) dd->h_sigma.assign(tp.sigma, tp.sigma + dd->n_total);
        if (tp.epsilon) dd->h_epsilon.assign(tp.epsilon, tp.epsilon + dd->n_total);
        if (tp.n_lj_types > 0 && tp.atom_lj_types && tp.lj_sigma_table && tp.lj_epsilon_table) {
          dd->n_lj_types = tp.n_lj_types;
          dd->h_atom_lj_type.assign(tp.atom_lj_types, tp.atom_lj_types + dd->n_total);
          const size_t t2 = static_cast<size_t>(tp.n_lj_types) * tp.n_lj_types;
          dd->h_lj_sig_tab.assign(tp.lj_sigma_table, tp.lj_sigma_table + t2);
          dd->h_lj_eps_tab.assign(tp.lj_epsilon_table, tp.lj_epsilon_table + t2);
        }

        std::vector<std::vector<int32_t>> adj(dd->n_total);
        for (int32_t e = 0; e < tp.n_exclusions; ++e) {
          int32_t u = tp.excl_pairs[2 * e + 0], w = tp.excl_pairs[2 * e + 1];
          if (u >= 0 && u < dd->n_total && w >= 0 && w < dd->n_total && u != w) {
            adj[u].push_back(w);
            adj[w].push_back(u);
          }
        }
        ex_rp.assign(dd->n_total + 1, 0);
        for (int32_t i = 0; i < dd->n_total; ++i) {
          std::sort(adj[i].begin(), adj[i].end());
          adj[i].erase(std::unique(adj[i].begin(), adj[i].end()), adj[i].end());
          ex_rp[i] = static_cast<int32_t>(ex_ci.size());
          ex_ci.insert(ex_ci.end(), adj[i].begin(), adj[i].end());
        }
        ex_rp[dd->n_total] = static_cast<int32_t>(ex_ci.size());
      }
    }

    double max_rcut = dd->enable_nonbonded ? dd->nb_rcut : 0.0;
    dd->has_mlip_models = (pot->n_models > 0);
    dd->single_model_direct_types = (pot->n_models == 1);

    // Enable direct GPU-to-GPU P2P access across distinct physical devices when supported.
    for (int32_t i = 0; i < n_domains; ++i) {
      for (int32_t j = 0; j < n_domains; ++j) {
        const int32_t dev_i = dd->device_ids[i];
        const int32_t dev_j = dd->device_ids[j];
        if (dev_i == dev_j) continue;
        int can_access = 0;
        if (cudaDeviceCanAccessPeer(&can_access, dev_i, dev_j) == cudaSuccess && can_access) {
          cudaSetDevice(dev_i);
          cudaError_t perr = cudaDeviceEnablePeerAccess(dev_j, 0);
          if (perr == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
        }
      }
    }

    // Initialize each subdomain GPU context, stream, events, and compiled GQC model handle.
    dd->doms.resize(n_domains);
    for (int32_t d = 0; d < n_domains; ++d) {
      auto dom = std::make_unique<SubdomainGpu>();
      dom->dom_id = d;
      dom->device_id = dd->device_ids[d];
      GMD_DD_CUDA_TRY(cudaSetDevice(dom->device_id));
      GMD_DD_CUDA_TRY(cudaStreamCreateWithFlags(&dom->stream, cudaStreamNonBlocking));
      GMD_DD_CUDA_TRY(cudaEventCreateWithFlags(&dom->ev_pack, cudaEventDisableTiming));
      GMD_DD_CUDA_TRY(cudaEventCreateWithFlags(&dom->ev_fwd_done, cudaEventDisableTiming));
      GMD_DD_CUDA_TRY(cudaEventCreateWithFlags(&dom->ev_eval, cudaEventDisableTiming));
      GMD_DD_CUDA_TRY(cudaEventCreateWithFlags(&dom->ev_rev_done, cudaEventDisableTiming));
      GMD_DD_CUDA_TRY(
          cudaMalloc(&dom->d_map_array, static_cast<size_t>(dd->n_total + 1) * sizeof(int32_t)));
      GMD_DD_CUDA_TRY(cudaMalloc(&dom->d_need_rebuild, sizeof(int32_t)));
      GMD_DD_CUDA_TRY(cudaMalloc(&dom->d_ke, sizeof(double)));
      GMD_DD_CUDA_TRY(cudaMalloc(&dom->d_topo_ev7, 7 * sizeof(double)));
      GMD_DD_CUDA_TRY(cudaMalloc(&dom->d_fire4, 4 * sizeof(double)));
      GMD_DD_CUDA_TRY(cudaHostAlloc(&dom->h_need_rebuild, sizeof(int32_t), cudaHostAllocDefault));
      GMD_DD_CUDA_TRY(cudaHostAlloc(&dom->h_scalar_i32, sizeof(int32_t), cudaHostAllocDefault));
      GMD_DD_CUDA_TRY(cudaHostAlloc(&dom->h_ke, sizeof(double), cudaHostAllocDefault));
      GMD_DD_CUDA_TRY(cudaHostAlloc(&dom->h_topo_ev7, 7 * sizeof(double), cudaHostAllocDefault));
      GMD_DD_CUDA_TRY(cudaHostAlloc(&dom->h_fire4, 4 * sizeof(double), cudaHostAllocDefault));

      for (int32_t m = 0; m < pot->n_models; ++m) {
        const char* so_path = pot->models[m].so_path;
        DdLoadedBundle lb;
        lb.dl = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
        if (!lb.dl) {
          throw std::runtime_error(std::string("Failed to dlopen ") + so_path);
        }
        auto get_info =
            reinterpret_cast<gqc_mlip_cuda_get_info_fn>(dlsym(lb.dl, "gqc_mlip_cuda_get_info"));
        auto create_fn =
            reinterpret_cast<gqc_mlip_cuda_create_fn>(dlsym(lb.dl, "gqc_mlip_cuda_create"));
        lb.destroy_fn =
            reinterpret_cast<gqc_mlip_cuda_destroy_fn>(dlsym(lb.dl, "gqc_mlip_cuda_destroy"));
        lb.eval_dev = reinterpret_cast<gqc_mlip_cuda_eval_device_fn>(
            dlsym(lb.dl, "gqc_mlip_cuda_eval_device"));
        lb.last_err =
            reinterpret_cast<gqc_mlip_cuda_last_error_fn>(dlsym(lb.dl, "gqc_mlip_cuda_last_error"));
        lb.info = get_info ? get_info() : nullptr;
        if (!lb.info || !create_fn || !lb.destroy_fn || !lb.eval_dev) {
          lb.close(dom->device_id);
          throw std::runtime_error(std::string("Invalid GQC MLIP CUDA .so: ") + so_path);
        }
        const char* wpath =
            (pot->models[m].weights_path && pot->models[m].weights_path[0])
                ? pot->models[m].weights_path
                : nullptr;
        if (create_fn(wpath, &lb.handle) != 0 || !lb.handle) {
          std::string diag = lb.last_err ? lb.last_err(nullptr) : "unknown";
          lb.close(dom->device_id);
          throw std::runtime_error(std::string("gqc_mlip_cuda_create failed: ") + diag);
        }

        lb.sys_to_model.assign(sys->n_species, 0);
        for (int32_t s = 0; s < sys->n_species; ++s) {
          const std::string& sym = dd->species_names[s];
          int found = -1;
          for (int32_t a = 0; a < lb.info->n_types; ++a) {
            if (sym == lb.info->type_names[a]) {
              found = a;
              break;
            }
          }
          if (found < 0 && s < lb.info->n_types) found = s;
          if (found < 0) {
            lb.close(dom->device_id);
            throw std::runtime_error("Element '" + sym + "' not found in model");
          }
          lb.sys_to_model[s] = found;
        }
        max_rcut = std::max(max_rcut, lb.info->rcut_angstrom);
        GMD_DD_CUDA_TRY(cudaMalloc(&lb.d_sys_to_model,
                                   static_cast<size_t>(std::max(1, sys->n_species)) *
                                       sizeof(int32_t)));
        GMD_DD_CUDA_TRY(cudaMemcpy(lb.d_sys_to_model, lb.sys_to_model.data(),
                                   static_cast<size_t>(sys->n_species) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice));
        dom->models.push_back(lb);
      }

      if (dd->enable_nonbonded) {
        GMD_DD_CUDA_TRY(
            cudaMalloc(&dom->d_q, static_cast<size_t>(dd->n_total) * sizeof(double)));
        GMD_DD_CUDA_TRY(
            cudaMalloc(&dom->d_sigma, static_cast<size_t>(dd->n_total) * sizeof(double)));
        GMD_DD_CUDA_TRY(
            cudaMalloc(&dom->d_epsilon, static_cast<size_t>(dd->n_total) * sizeof(double)));
        GMD_DD_CUDA_TRY(cudaMemcpy(dom->d_q, dd->h_q.data(),
                                   static_cast<size_t>(dd->n_total) * sizeof(double),
                                   cudaMemcpyHostToDevice));
        GMD_DD_CUDA_TRY(cudaMemcpy(dom->d_sigma, dd->h_sigma.data(),
                                   static_cast<size_t>(dd->n_total) * sizeof(double),
                                   cudaMemcpyHostToDevice));
        GMD_DD_CUDA_TRY(cudaMemcpy(dom->d_epsilon, dd->h_epsilon.data(),
                                   static_cast<size_t>(dd->n_total) * sizeof(double),
                                   cudaMemcpyHostToDevice));
        GMD_DD_CUDA_TRY(cudaMalloc(&dom->d_excl_row_ptr, ex_rp.size() * sizeof(int32_t)));
        GMD_DD_CUDA_TRY(cudaMemcpy(dom->d_excl_row_ptr, ex_rp.data(),
                                   ex_rp.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        if (!ex_ci.empty()) {
          GMD_DD_CUDA_TRY(cudaMalloc(&dom->d_excl_col_idx, ex_ci.size() * sizeof(int32_t)));
          GMD_DD_CUDA_TRY(cudaMemcpy(dom->d_excl_col_idx, ex_ci.data(),
                                     ex_ci.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        int32_t csr_T = 0;
        std::vector<int32_t> csr_types;
        std::vector<double> csr_tab4;
        if (gmd::build_nb_tab4_host(
                dd->n_total, 0, dd->comb_rule, dd->nb_rcut, 1024,
                dd->n_lj_types,
                dd->h_atom_lj_type.empty() ? nullptr : dd->h_atom_lj_type.data(),
                dd->h_lj_sig_tab.empty() ? nullptr : dd->h_lj_sig_tab.data(),
                dd->h_lj_eps_tab.empty() ? nullptr : dd->h_lj_eps_tab.data(),
                dd->h_sigma.empty() ? nullptr : dd->h_sigma.data(),
                dd->h_epsilon.empty() ? nullptr : dd->h_epsilon.data(),
                csr_T, csr_types, csr_tab4)) {
          dom->nb_csr_n_types = csr_T;
          GMD_DD_CUDA_TRY(cudaMalloc(&dom->d_nb_csr_type,
                                     static_cast<size_t>(dd->n_total) * sizeof(int32_t)));
          GMD_DD_CUDA_TRY(cudaMalloc(&dom->d_nb_csr_tab4, csr_tab4.size() * sizeof(double)));
          GMD_DD_CUDA_TRY(cudaMemcpy(dom->d_nb_csr_type, csr_types.data(),
                                     static_cast<size_t>(dd->n_total) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice));
          GMD_DD_CUDA_TRY(cudaMemcpy(dom->d_nb_csr_tab4, csr_tab4.data(),
                                     csr_tab4.size() * sizeof(double), cudaMemcpyHostToDevice));
        }
      }

      dd->doms[d] = std::move(dom);
    }

    if (!dd->has_mlip_models && !dd->enable_nonbonded && !dd->has_bonded_host) {
      throw std::runtime_error("Potential has neither compiled model .so nor topology");
    }

    dd->ghost_rcut = max_rcut;
    dd->h_init_type.resize(dd->n_total);
    if (dd->single_model_direct_types) {
      for (int32_t g = 0; g < dd->n_total; ++g) {
        dd->h_init_type[g] = dd->doms[0]->models[0].sys_to_model[dd->h_atom_species[g]];
      }
    } else {
      dd->h_init_type = dd->h_atom_species;
    }

    dd->partition_and_rebuild_all();
    *out_handle = dd.release();
    return 0;
  } catch (const std::exception& ex) {
    g_dd_last_global_error = ex.what();
    return 1;
  }
}

int32_t gmd_dd_engine_eval(gmd_dd_engine_handle_t handle,
                           double* out_pe_ev,
                           double* out_forces_ev_ang,
                           double* out_virial6_ev) {
  if (!handle) return 1;
  try {
    handle->gather_state_to_host(/*sync_v=*/false);
    handle->partition_and_rebuild_all();
    double pe = 0.0;
    double vir6[6] = {};
    handle->evaluate_all_domains(/*ago=*/0, /*need_e=*/true,
                                 /*need_v=*/(out_virial6_ev != nullptr), &pe, vir6);
    if (out_pe_ev) *out_pe_ev = pe;
    if (out_virial6_ev) {
      for (int c = 0; c < 6; ++c) out_virial6_ev[c] = vir6[c];
    }
    if (out_forces_ev_ang) {
      gmd_dd_engine_get_forces(handle, out_forces_ev_ang);
    }
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_dd_engine_get_positions(gmd_dd_engine_handle_t handle, double* out_xyz) {
  if (!handle || !out_xyz) return 1;
  try {
    handle->gather_state_to_host(/*sync_v=*/false);
    std::memcpy(out_xyz, handle->h_x.data(),
                static_cast<size_t>(handle->n_total) * 3 * sizeof(double));
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_dd_engine_set_positions(gmd_dd_engine_handle_t handle, const double* xyz) {
  if (!handle || !xyz) return 1;
  try {
    handle->gather_state_to_host(/*sync_v=*/true);
    std::memcpy(handle->h_x.data(), xyz,
                static_cast<size_t>(handle->n_total) * 3 * sizeof(double));
    handle->partition_and_rebuild_all();
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_dd_engine_get_velocities(gmd_dd_engine_handle_t handle, double* out_vel) {
  if (!handle || !out_vel) return 1;
  try {
    handle->gather_state_to_host(/*sync_v=*/true);
    std::memcpy(out_vel, handle->h_v.data(),
                static_cast<size_t>(handle->n_total) * 3 * sizeof(double));
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_dd_engine_set_velocities(gmd_dd_engine_handle_t handle, const double* vel) {
  if (!handle || !vel) return 1;
  try {
    std::memcpy(handle->h_v.data(), vel,
                static_cast<size_t>(handle->n_total) * 3 * sizeof(double));
    #pragma omp parallel for num_threads(handle->n_domains) schedule(static)
    for (int32_t d = 0; d < handle->n_domains; ++d) {
      auto& dom = *handle->doms[d];
      if (dom.nlocal == 0) continue;
      GMD_DD_CUDA_TRY(cudaSetDevice(dom.device_id));
      dom.h_v_local.resize(static_cast<size_t>(dom.nlocal) * 3);
      for (int32_t i = 0; i < dom.nlocal; ++i) {
        const int32_t g = dom.local_to_global[i];
        dom.h_v_local[3 * i + 0] = handle->h_v[3 * g + 0];
        dom.h_v_local[3 * i + 1] = handle->h_v[3 * g + 1];
        dom.h_v_local[3 * i + 2] = handle->h_v[3 * g + 2];
      }
      GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.d_v, dom.h_v_local.data(),
                                      static_cast<size_t>(dom.nlocal) * 3 * sizeof(double),
                                      cudaMemcpyHostToDevice, dom.stream));
      GMD_DD_CUDA_TRY(cudaStreamSynchronize(dom.stream));
    }
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_dd_engine_get_forces(gmd_dd_engine_handle_t handle, double* out_forces) {
  if (!handle || !out_forces) return 1;
  try {
    #pragma omp parallel for num_threads(handle->n_domains) schedule(static)
    for (int32_t d = 0; d < handle->n_domains; ++d) {
      auto& dom = *handle->doms[d];
      if (dom.nlocal == 0) continue;
      GMD_DD_CUDA_TRY(cudaSetDevice(dom.device_id));
      std::vector<double> lf(static_cast<size_t>(dom.nlocal) * 3);
      GMD_DD_CUDA_TRY(cudaMemcpyAsync(lf.data(), dom.d_f, lf.size() * sizeof(double),
                                      cudaMemcpyDeviceToHost, dom.stream));
      GMD_DD_CUDA_TRY(cudaStreamSynchronize(dom.stream));
      for (int32_t i = 0; i < dom.nlocal; ++i) {
        const int32_t g = dom.local_to_global[i];
        out_forces[3 * g + 0] = lf[3 * i + 0];
        out_forces[3 * g + 1] = lf[3 * i + 1];
        out_forces[3 * g + 2] = lf[3 * i + 2];
      }
    }
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_dd_engine_run_stage(gmd_dd_engine_handle_t handle,
                                const gmd_stage_desc_t* stage,
                                gmd_stage_result_t* out_result) {
  if (!handle || !stage) return 1;
  gmd_stage_result_t res{};
  try {
    const std::string ens =
        gmd::fmt_detail::to_lower(stage->ensemble ? stage->ensemble : "nve");
    const bool use_nve = (ens == "nve");
    const bool use_csvr = (ens == "csvr" || ens == "nvt_csvr" || ens == "nvt");
    const bool use_langevin = (ens == "langevin" || ens == "nvt_langevin");
    // Validate ensemble before mutating state, velocities, or trajectory files.
    if (!use_nve && !use_csvr && !use_langevin) {
      throw std::runtime_error(
          "Slab domain decomposition (gmd_dd_engine) does not support ensemble '" + ens +
          "'; supported ensembles are nve, nvt_csvr, and nvt_langevin. "
          "Use gmd.Simulation or gmd.DistributedSimulation for barostats or minimization.");
    }
    const bool verbose = (stage->verbose != 0);
    const std::string prod_stage_name =
        (stage->name && stage->name[0]) ? std::string(stage->name) : std::string("production");
    const gmd::ProgressReporter prog = gmd::ProgressReporter::from_stage(*stage);
    const int64_t check_every = std::max<int64_t>(1, stage->check_every > 0 ? stage->check_every : 5);
    const uint64_t seed = (stage->seed != 0) ? stage->seed : 12345ULL;

    int32_t n_real = 0;
    for (int32_t g = 0; g < handle->n_total; ++g) {
      if (handle->h_mass[g] > 0.0) ++n_real;
    }
    const int64_t ndof = std::max<int64_t>(1, 3LL * std::max(1, n_real) - 3LL);

    std::unique_ptr<gmd::TrajectoryWriter> traj;
    if (stage->traj_path && stage->traj_path[0] && stage->traj_every > 0) {
      traj = std::make_unique<gmd::TrajectoryWriter>(
          stage->traj_path, handle->n_total, stage->dt_fs > 0.0 ? stage->dt_fs : 0.5,
          stage->traj_append != 0);
    }

    handle->gather_state_to_host(/*sync_v=*/true);
    handle->partition_and_rebuild_all();

    if (stage->init_temp_k == 0.0) handle->init_maxwell_boltzmann_global(0.0, seed);
    else if (stage->init_temp_k > 0.0) {
      handle->init_maxwell_boltzmann_global(stage->init_temp_k, seed);
    }

    const double dt_fs = (stage->dt_fs > 0.0) ? stage->dt_fs : 0.5;
    const double dt_ps = dt_fs * 1e-3;
    const double temp_k = (stage->temp_k >= 0.0) ? stage->temp_k : 300.0;
    const double tau_fs = (stage->tau_fs > 0.0) ? stage->tau_fs : 100.0;

    double pe0 = 0.0, vir6[6] = {};
    handle->evaluate_all_domains(/*ago=*/0, /*need_e=*/true,
                                 /*need_v=*/(stage->compute_virial != 0), &pe0, vir6);
    const double ke0 = handle->compute_total_ke();
    const double temp0 = 2.0 * ke0 / (static_cast<double>(ndof) * gmd::kBoltzEv);
    const double vol0 = handle->box[0] * handle->box[1] * handle->box[2];
    double press_bar =
        (stage->compute_virial != 0)
            ? ((2.0 * ke0 + vir6[0] + vir6[1] + vir6[2]) / (3.0 * vol0) * gmd::kEvAng3ToBar)
            : 0.0;

    if (verbose) {
      std::printf("[gmd:dd] domains=%d axis=%d atoms=%d rcut=%.3f A skin=%.3f A\n",
                  handle->n_domains, handle->dd_axis, handle->n_total,
                  handle->ghost_rcut, handle->skin);
      std::printf("Step %lld Temp %.6f PotEng %.10f KinEng %.10f TotEng %.10f\n",
                  0LL, temp0, pe0, ke0, pe0 + ke0);
      std::fflush(stdout);
    }

    if (stage->steps == 0 && stage->warmup == 0) {
      res.final_pe_ev = pe0;
      res.final_ke_ev = ke0;
      res.final_temp_k = temp0;
      res.final_press_bar = press_bar;
      res.final_volume_ang3 = vol0;
      for (int c = 0; c < 6; ++c) res.virial6_ev[c] = vir6[c];
      for (int a = 0; a < 3; ++a) {
        res.final_box_ang[a] = handle->box[a];
        res.final_tilt_ang[a] = 0.0;
      }
      if (out_result) *out_result = res;
      return 0;
    }

    std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
    const double half_dt_ftm2v = 0.5 * dt_ps * gmd::kFtm2v;
    const double half_skin_sq = (0.5 * handle->skin) * (0.5 * handle->skin);
    const double dt_over_tau = (tau_fs > 0.0) ? (dt_fs / tau_fs) : 0.0;
    const double lang_c1 = use_langevin ? std::exp(-dt_over_tau) : 1.0;
    const double lang_c2_base =
        use_langevin
            ? std::sqrt(std::max(0.0, 1.0 - lang_c1 * lang_c1) * gmd::kBoltzEv * temp_k /
                        gmd::kMvv2e)
            : 0.0;
    const double target_ke = 0.5 * static_cast<double>(ndof) * gmd::kBoltzEv * temp_k;

    int32_t ago = 0;
    int64_t rebuild_count = 0, prod_thermo_samples = 0;
    double prod_etot_min = 1e300, prod_etot_max = -1e300;
    double last_pe = pe0, last_ke = ke0, last_temp = temp0;
    auto t_warmup_start = std::chrono::steady_clock::now();
    auto t_prod_start = t_warmup_start;

    const int64_t total_steps = stage->warmup + stage->steps;
    for (int64_t step = 1; step <= total_steps; ++step) {
      if (step == stage->warmup + 1) {
        for (int32_t d = 0; d < handle->n_domains; ++d) {
          GMD_DD_CUDA_TRY(cudaSetDevice(handle->doms[d]->device_id));
          GMD_DD_CUDA_TRY(cudaStreamSynchronize(handle->doms[d]->stream));
        }
        rebuild_count = 0;
        t_prod_start = std::chrono::steady_clock::now();
      }
      const bool in_prod = (step > stage->warmup);
      const int64_t prod_step = in_prod ? (step - stage->warmup) : 0;
      const bool need_thermo =
          ((stage->thermo_every > 0) &&
           ((in_prod && (prod_step % stage->thermo_every == 0 || prod_step == stage->steps)) ||
            (!in_prod && step == stage->warmup))) ||
          (in_prod && prod_step == stage->steps);
      const bool need_traj = (traj != nullptr) && in_prod && (prod_step % stage->traj_every == 0);
      const bool need_e = need_thermo || need_traj;
      const bool need_v = need_thermo && (stage->compute_virial != 0);

      // A. Concurrent Verlet first half-step across all GPUs.
      int32_t any_rebuild = (handle->skin <= 0.0) ? 1 : 0;
      #pragma omp parallel for num_threads(handle->n_domains) reduction(| : any_rebuild) \
          schedule(static)
      for (int32_t d = 0; d < handle->n_domains; ++d) {
        auto& dom = *handle->doms[d];
        if (dom.nlocal == 0) continue;
        GMD_DD_CUDA_TRY(cudaSetDevice(dom.device_id));
        GMD_DD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half1(
            dom.nlocal, dt_ps, half_dt_ftm2v, half_skin_sq, nullptr,
            dom.d_inv_mass, dom.d_f, dom.d_x_hold, dom.d_x, dom.d_v,
            nullptr, dom.d_need_rebuild, nullptr, dom.stream));
        if (step % check_every == 0) {
          GMD_DD_CUDA_TRY(cudaMemcpyAsync(dom.h_need_rebuild, dom.d_need_rebuild,
                                          sizeof(int32_t), cudaMemcpyDeviceToHost, dom.stream));
          GMD_DD_CUDA_TRY(cudaStreamSynchronize(dom.stream));
          if (*dom.h_need_rebuild != 0) any_rebuild = 1;
        }
      }

      // B. Either migrate atoms & rebuild subdomains, or exchange forward ghost coordinates.
      if (any_rebuild) {
        handle->gather_state_to_host(/*sync_v=*/true);
        handle->partition_and_rebuild_all();
        ago = 0;
        ++rebuild_count;
      } else {
        handle->exchange_forward_ghost_positions();
        ++ago;
      }

      // C. Concurrent multi-GPU force evaluation + reverse ghost-force folding.
      double pe = 0.0;
      handle->evaluate_all_domains(ago, need_e, need_v, need_e ? &pe : nullptr,
                                   need_v ? vir6 : nullptr);

      // D. Concurrent Verlet second half-step + optional Langevin thermostat across all GPUs.
      #pragma omp parallel for num_threads(handle->n_domains) schedule(static)
      for (int32_t d = 0; d < handle->n_domains; ++d) {
        auto& dom = *handle->doms[d];
        if (dom.nlocal == 0) continue;
        GMD_DD_CUDA_TRY(cudaSetDevice(dom.device_id));
        GMD_DD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2(
            dom.nlocal, half_dt_ftm2v, dom.d_inv_mass, dom.d_f, dom.d_v, dom.stream));
        if (use_langevin) {
          const uint64_t dom_seed =
              seed ^ (static_cast<uint64_t>(step) * 0x517cc1b727220a95ULL) ^
              (static_cast<uint64_t>(d + 1) * 0x94d049bb133111ebULL);
          GMD_DD_CUDA_TRY(gmd::compiled_loops::launch_langevin(
              dom.nlocal, lang_c1, lang_c2_base, dom_seed, nullptr,
              dom.d_inv_mass, dom.d_v, dom.stream));
        }
      }

      if (use_csvr) {
        const double alpha =
            dd_bussi_alpha(handle->compute_total_ke(), target_ke, ndof, dt_over_tau, rng);
        #pragma omp parallel for num_threads(handle->n_domains) schedule(static)
        for (int32_t d = 0; d < handle->n_domains; ++d) {
          auto& dom = *handle->doms[d];
          if (dom.nlocal == 0) continue;
          GMD_DD_CUDA_TRY(cudaSetDevice(dom.device_id));
          GMD_DD_CUDA_TRY(gmd::compiled_loops::launch_scale_velocities(
              dom.nlocal, alpha, nullptr, dom.d_v, dom.stream));
        }
      }

      if (need_traj) {
        handle->gather_state_to_host(/*sync_v=*/true);
        traj->write_frame(prod_step, static_cast<double>(prod_step) * dt_fs, pe,
                          handle->lo, handle->box, handle->pbc,
                          handle->species_names, handle->h_atom_species,
                          handle->h_x.data(), handle->h_v.data());
      }

      if (need_thermo) {
        const double ke = handle->compute_total_ke();
        const double etot = pe + ke;
        const double temp = 2.0 * ke / (static_cast<double>(ndof) * gmd::kBoltzEv);
        last_pe = pe;
        last_ke = ke;
        last_temp = temp;
        if (need_v) {
          const double vol = handle->box[0] * handle->box[1] * handle->box[2];
          press_bar =
              (2.0 * ke + vir6[0] + vir6[1] + vir6[2]) / (3.0 * vol) * gmd::kEvAng3ToBar;
        }
        if (in_prod) {
          prod_etot_min = std::min(prod_etot_min, etot);
          prod_etot_max = std::max(prod_etot_max, etot);
          ++prod_thermo_samples;
        }
        if (verbose && stage->thermo_every > 0 &&
            ((in_prod && (prod_step % stage->thermo_every == 0 || prod_step == stage->steps)) ||
             (!in_prod && step == stage->warmup))) {
          std::printf("Step %lld Temp %.6f PotEng %.10f KinEng %.10f TotEng %.10f\n",
                      static_cast<long long>(step), temp, pe, ke, etot);
          std::fflush(stdout);
        }
      }
      if (prog.enabled()) {
        const char* st_lbl = in_prod ? prod_stage_name.c_str() : "warmup";
        const int64_t st_cur = in_prod ? prod_step : step;
        const int64_t st_tot = in_prod ? stage->steps : stage->warmup;
        if (prog.should_report(st_cur, st_tot)) {
          for (int32_t d = 0; d < handle->n_domains; ++d) {
            GMD_DD_CUDA_TRY(cudaSetDevice(handle->doms[d]->device_id));
            GMD_DD_CUDA_TRY(cudaStreamSynchronize(handle->doms[d]->stream));
          }
          const auto now = std::chrono::steady_clock::now();
          const double elapsed_s = std::chrono::duration<double>(
              now - (in_prod ? t_prod_start : t_warmup_start)).count();
          prog.emit(st_lbl, st_cur, st_tot, elapsed_s, dt_fs);
        }
      }
    }

    for (int32_t d = 0; d < handle->n_domains; ++d) {
      GMD_DD_CUDA_TRY(cudaSetDevice(handle->doms[d]->device_id));
      GMD_DD_CUDA_TRY(cudaStreamSynchronize(handle->doms[d]->stream));
    }
    const double wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prod_start).count();
    const double ms_step =
        (stage->steps > 0) ? (wall_s * 1000.0 / static_cast<double>(stage->steps)) : 0.0;
    const double ns_day =
        (wall_s > 0.0 && stage->steps > 0)
            ? (static_cast<double>(stage->steps) * dt_fs * 1e-6 * 86400.0 / wall_s)
            : 0.0;
    const double drift_mev =
        (prod_thermo_samples >= 2)
            ? ((prod_etot_max - prod_etot_min) / std::max(1, n_real) * 1000.0)
            : 0.0;

    if (stage->dump_forces_path && stage->dump_forces_path[0]) {
      std::vector<double> hf(static_cast<size_t>(handle->n_total) * 3);
      gmd_dd_engine_get_forces(handle, hf.data());
      std::ofstream ofs(stage->dump_forces_path);
      ofs << std::setprecision(16);
      for (int32_t g = 0; g < handle->n_total; ++g) {
        ofs << handle->h_atom_ids[g] << " " << hf[3 * g + 0] << " "
            << hf[3 * g + 1] << " " << hf[3 * g + 2] << "\n";
      }
    }

    if (verbose) {
      std::printf(
          "[gmd:dd:%d-domains] %.4f ns/day | %.4f ms/step | wall=%.4f s | steps=%lld | "
          "rebuilds=%lld | NVE_drift=%.6f meV/atom\n",
          handle->n_domains, ns_day, ms_step, wall_s, static_cast<long long>(stage->steps),
          static_cast<long long>(rebuild_count), drift_mev);
      std::fflush(stdout);
    }

    res.steps_completed = stage->steps;
    res.rebuilds = rebuild_count;
    res.wall_seconds = wall_s;
    res.ms_per_step = ms_step;
    res.ns_per_day = ns_day;
    res.final_pe_ev = last_pe;
    res.final_ke_ev = last_ke;
    res.final_temp_k = last_temp;
    res.final_press_bar = press_bar;
    res.final_volume_ang3 = handle->box[0] * handle->box[1] * handle->box[2];
    res.nve_drift_mev_per_atom = drift_mev;
    for (int c = 0; c < 6; ++c) res.virial6_ev[c] = vir6[c];
    for (int a = 0; a < 3; ++a) {
      res.final_box_ang[a] = handle->box[a];
      res.final_tilt_ang[a] = 0.0;
    }
    if (out_result) *out_result = res;
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

}  // extern "C"

#else  // !GMD_HAS_CUDA

#include <string>

namespace {

thread_local std::string g_dd_last_global_error;
constexpr const char* kDdNoCudaMsg =
    "CUDA backend was not enabled in this CPU-only build of libgmd_core";

}  // namespace

struct gmd_dd_engine_t {
  std::string last_error;
};

extern "C" {

const char* gmd_dd_engine_last_error(gmd_dd_engine_handle_t handle) {
  return handle ? handle->last_error.c_str() : g_dd_last_global_error.c_str();
}

void gmd_dd_engine_destroy(gmd_dd_engine_handle_t handle) { delete handle; }

int32_t gmd_dd_engine_create(const gmd_system_desc_t* sys,
                             const gmd_potential_desc_t* pot,
                             int32_t n_domains,
                             const int32_t* device_ids,
                             gmd_dd_engine_handle_t* out_handle) {
  (void)sys;
  (void)pot;
  (void)n_domains;
  (void)device_ids;
  if (out_handle) *out_handle = nullptr;
  g_dd_last_global_error = kDdNoCudaMsg;
  return 1;
}

int32_t gmd_dd_engine_eval(gmd_dd_engine_handle_t handle,
                           double* out_pe_ev,
                           double* out_forces_ev_ang,
                           double* out_virial6_ev) {
  (void)out_pe_ev;
  (void)out_forces_ev_ang;
  (void)out_virial6_ev;
  if (handle) handle->last_error = kDdNoCudaMsg;
  else g_dd_last_global_error = kDdNoCudaMsg;
  return 1;
}

int32_t gmd_dd_engine_get_positions(gmd_dd_engine_handle_t handle, double* out_xyz) {
  (void)out_xyz;
  if (handle) handle->last_error = kDdNoCudaMsg;
  else g_dd_last_global_error = kDdNoCudaMsg;
  return 1;
}

int32_t gmd_dd_engine_set_positions(gmd_dd_engine_handle_t handle, const double* xyz) {
  (void)xyz;
  if (handle) handle->last_error = kDdNoCudaMsg;
  else g_dd_last_global_error = kDdNoCudaMsg;
  return 1;
}

int32_t gmd_dd_engine_get_velocities(gmd_dd_engine_handle_t handle, double* out_vel) {
  (void)out_vel;
  if (handle) handle->last_error = kDdNoCudaMsg;
  else g_dd_last_global_error = kDdNoCudaMsg;
  return 1;
}

int32_t gmd_dd_engine_set_velocities(gmd_dd_engine_handle_t handle, const double* vel) {
  (void)vel;
  if (handle) handle->last_error = kDdNoCudaMsg;
  else g_dd_last_global_error = kDdNoCudaMsg;
  return 1;
}

int32_t gmd_dd_engine_get_forces(gmd_dd_engine_handle_t handle, double* out_forces) {
  (void)out_forces;
  if (handle) handle->last_error = kDdNoCudaMsg;
  else g_dd_last_global_error = kDdNoCudaMsg;
  return 1;
}

int32_t gmd_dd_engine_run_stage(gmd_dd_engine_handle_t handle,
                                const gmd_stage_desc_t* stage,
                                gmd_stage_result_t* out_result) {
  (void)stage;
  (void)out_result;
  if (handle) handle->last_error = kDdNoCudaMsg;
  else g_dd_last_global_error = kDdNoCudaMsg;
  return 1;
}

}  // extern "C"

#endif  // GMD_HAS_CUDA
