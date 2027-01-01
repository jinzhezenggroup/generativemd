// SPDX-License-Identifier: GPL-3.0-or-later
// Multi-Node Distributed 3D Brick Spatial Domain Decomposition Engine (`gmd_dist_dd_*`)
// & Public C ABI for `gmd_comm_*` in GenerativeMD.
//
// Architecture:
//   - Orthogonal 3D processor grid `Px x Py x Pz == comm->size()` chosen automatically to
//     minimize subdomain surface area `2*(Lx*Ly/(Px*Py) + Lx*Lz/(Px*Pz) + Ly*Lz/(Py*Pz))`
//     (or specified explicitly by the user).
//   - Plimpton 6-way (`-x, +x, -y, +y, -z, +z`) multi-hop border discovery, fixed-size
//     non-rebuild forward halo coordinate exchange (`O((N/P)^{2/3})` surface area), reverse
//     remote-ghost MLIP force folding, and dynamic 3-axis atom migration.
//   - Configurable multi-layer halo depth `r_list = halo_layers * r_cut + skin` supporting
//     multi-hop message-passing equivariant GNNs (MACE, NequIP, DPA4, SevenNet, eSEN) as well
//     as local pair/many-body potentials (NEP89, SW, EAM, Tersoff, Born-Mayer-TT) and classical
//     molecular topologies (LJ + DSF/PME + NBFix + LRC + bonds/angles/dihedrals/1-4 pairs).
//   - Supports BOTH GPU (`backend="cuda"`, 1 GPU per rank via `local_rank % n_gpus`) and
//     multi-core OpenMP CPU (`backend="cpu"`, hybrid MPI/TCP + OpenMP) execution per rank.

#include "generativemd/gmd_c_api.h"
#include "gmd_dd_potential.hpp"

#include "gmd_cell.hpp"
#include "gmd_comm.hpp"
#include "gmd_cpu_engine.hpp"
#include "gmd_formats.hpp"
#include "gmd_progress.hpp"
#ifdef GMD_HAS_CUDA
#include <generativeqc/c_api/mlip_cuda.h>
#include "gmd_fused_loops.cuh"
#include "gmd_kernels.cuh"
#include "gmd_nb_cluster.cuh"
#include "gmd_pme.cuh"

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <dlfcn.h>
#endif
#include <omp.h>

#include <algorithm>
#include <array>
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
#include <unordered_map>
#include <vector>

#ifdef GMD_HAS_CUDA
#define GMD_DIST_CUDA_TRY(call)                                                                \
  do {                                                                                         \
    cudaError_t _e = (call);                                                                   \
    if (_e != cudaSuccess) {                                                                   \
      throw std::runtime_error(std::string("CUDA error in DistDD engine at ") + __FILE__ +     \
                               ":" + std::to_string(__LINE__) + ": " +                         \
                               cudaGetErrorString(_e));                                        \
    }                                                                                          \
  } while (0)
#endif

namespace {

thread_local std::string g_comm_last_error;
thread_local std::string g_dist_dd_last_error;

#ifdef GMD_HAS_CUDA
// Pack shifted coordinates `d_x[d_idx[k]] + (sx, sy, sz)` contiguously on GPU.
inline __global__ void dist_pack_pos_kernel(
    int32_t count,
    const double* __restrict__ d_x,
    const int32_t* __restrict__ d_idx,
    double sx,
    double sy,
    double sz,
    double* __restrict__ d_out) {
  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= count) return;
  const int32_t src = d_idx[k];
  d_out[3 * k + 0] = d_x[3 * src + 0] + sx;
  d_out[3 * k + 1] = d_x[3 * src + 1] + sy;
  d_out[3 * k + 2] = d_x[3 * src + 2] + sz;
}

// Scatter-add incoming reverse ghost forces directly into `d_f[d_idx[k]]` on GPU.
inline __global__ void dist_scatter_add_force_kernel(
    int32_t count,
    const double* __restrict__ d_in_f,
    const int32_t* __restrict__ d_idx,
    double* __restrict__ d_f) {
  const int32_t k = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= count) return;
  const int32_t dst = d_idx[k];
  atomicAdd(d_f + 3 * dst + 0, d_in_f[3 * k + 0]);
  atomicAdd(d_f + 3 * dst + 1, d_in_f[3 * k + 1]);
  atomicAdd(d_f + 3 * dst + 2, d_in_f[3 * k + 2]);
}

// Tag-seeded Langevin thermostat kernel so stochastic thermal noise depends ONLY on
// `(seed, step, global_atom_tag)` — making distributed trajectories invariant to brick count!
inline __global__ void langevin_global_tag_kernel(
    int32_t nlocal,
    uint64_t step_seed,
    double c1,
    double c2_base,
    const int32_t* __restrict__ d_tag,
    const double* __restrict__ d_inv_mass,
    double* __restrict__ d_v) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= nlocal) return;
  const double inv_m = d_inv_mass[i];
  if (inv_m <= 0.0) return;

  const uint64_t gid = static_cast<uint64_t>(d_tag[i] - 1);
  const uint64_t base = step_seed ^ (gid * 0x9e3779b97f4a7c15ULL);
  const double u1 = gmd::u01(gmd::splitmix64(base + 1ULL));
  const double u2 = gmd::u01(gmd::splitmix64(base + 2ULL));
  const double u3 = gmd::u01(gmd::splitmix64(base + 3ULL));
  const double u4 = gmd::u01(gmd::splitmix64(base + 4ULL));
  const double r1 = sqrt(-2.0 * log(u1));
  const double r2 = sqrt(-2.0 * log(u3));
  const double g0 = r1 * cos(2.0 * gmd::kPi * u2);
  const double g1 = r1 * sin(2.0 * gmd::kPi * u2);
  const double g2 = r2 * cos(2.0 * gmd::kPi * u4);

  const double sd = c2_base * sqrt(inv_m);
  d_v[3 * i + 0] = c1 * d_v[3 * i + 0] + sd * g0;
  d_v[3 * i + 1] = c1 * d_v[3 * i + 1] + sd * g1;
  d_v[3 * i + 2] = c1 * d_v[3 * i + 2] + sd * g2;
}
#endif

double dist_bussi_alpha(double ke,
                        double ke_target,
                        int64_t ndof,
                        double dt_over_tau,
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

#ifdef GMD_HAS_CUDA
struct DistLoadedModel {
  void* dl = nullptr;
  const gqc_mlip_cuda_info_t* info = nullptr;
  gqc_mlip_cuda_handle_t handle = nullptr;
  gqc_mlip_cuda_destroy_fn destroy_fn = nullptr;
  gqc_mlip_cuda_eval_device_fn eval_dev = nullptr;
  gqc_mlip_cuda_last_error_fn last_err = nullptr;
  std::vector<int32_t> sys_to_model;
  int32_t* d_sys_to_model = nullptr;
  int32_t* d_model_type = nullptr;

  void close(int32_t dev_id, bool use_cuda) {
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
#endif

struct OwnedAtomRecord {
  int32_t global_idx;  // 0-based global index in [0 .. n_total)
  int32_t species;     // 0-based species index (or direct model type for single-model)
  double mass;
  double inv_mass;
  double x[3];
  double v[3];
};

struct BorderAtomPacket {
  int32_t global_idx;
  int32_t species;
  double x[3];
};

struct PlimptonSwap {
  int32_t axis = 0;
  int32_t dir = 0;
  int32_t dst_rank = -1;
  int32_t src_rank = -1;
  double shift[3] = {0.0, 0.0, 0.0};
  std::vector<int32_t> send_indices;  // indices in `[0 .. nall)` packed during forward pass
  int32_t gpu_idx_offset = 0;         // offset into flat `d_swap_send_idx` on GPU
  int32_t recv_start = 0;
  int32_t recv_count = 0;
  std::vector<double> send_pos_buf;
  std::vector<double> recv_force_buf;
};

void choose_3d_brick_grid(int32_t P,
                          const double box[3],
                          const int32_t pbc[3],
                          const int32_t req[3],
                          int32_t out_grid[3]) {
  if (req && (req[0] > 0 || req[1] > 0 || req[2] > 0)) {
    if (req[0] <= 0 || req[1] <= 0 || req[2] <= 0 ||
        static_cast<int64_t>(req[0]) * req[1] * req[2] != P) {
      throw std::runtime_error("Requested 3D DD grid (" + std::to_string(req[0]) + "x" +
                               std::to_string(req[1]) + "x" + std::to_string(req[2]) +
                               ") product must equal communicator size " + std::to_string(P));
    }
    out_grid[0] = req[0];
    out_grid[1] = req[1];
    out_grid[2] = req[2];
    return;
  }

  double best_cost = 1e300;
  out_grid[0] = 1;
  out_grid[1] = 1;
  out_grid[2] = P;

  for (int32_t px = 1; px <= P; ++px) {
    if (P % px != 0) continue;
    const int32_t rem = P / px;
    for (int32_t py = 1; py <= rem; ++py) {
      if (rem % py != 0) continue;
      const int32_t pz = rem / py;
      // Penalize decomposing non-periodic dimensions unless all dimensions are non-periodic
      double penalty = 1.0;
      if (!pbc[0] && px > 1) penalty *= 100.0;
      if (!pbc[1] && py > 1) penalty *= 100.0;
      if (!pbc[2] && pz > 1) penalty *= 100.0;

      const double sx = box[0] / static_cast<double>(px);
      const double sy = box[1] / static_cast<double>(py);
      const double sz = box[2] / static_cast<double>(pz);
      const double surface = 2.0 * (sx * sy + sx * sz + sy * sz) * penalty;
      if (surface < best_cost) {
        best_cost = surface;
        out_grid[0] = px;
        out_grid[1] = py;
        out_grid[2] = pz;
      }
    }
  }
}

}  // namespace

// ============================================================================
// Public C ABI: `gmd_comm_*`
// ============================================================================
extern "C" {

int32_t gmd_comm_has_mpi(void) {
#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
  return 1;
#else
  return 0;
#endif
}

int32_t gmd_comm_create(const gmd_comm_desc_t* desc, gmd_comm_handle_t* out_comm) {
  if (!out_comm) {
    g_comm_last_error = "out_comm is null";
    return 1;
  }
  *out_comm = nullptr;
  try {
    std::string backend = (desc && desc->backend) ? desc->backend : "auto";
    const int32_t rank = desc ? desc->rank : -1;
    const int32_t ws = desc ? desc->world_size : 0;
    const int32_t lr = desc ? desc->local_rank : -1;
    std::string addr = (desc && desc->master_addr) ? desc->master_addr : "";
    const int32_t port = desc ? desc->master_port : 0;
    const int32_t timeout = desc ? desc->timeout_sec : 60;

    auto impl = gmd::CommBackend::create(backend, rank, ws, lr, addr, port, timeout);
    auto* wrap = new gmd_comm_t{std::move(impl)};
    *out_comm = wrap;
    return 0;
  } catch (const std::exception& ex) {
    g_comm_last_error = ex.what();
    return 1;
  }
}

void gmd_comm_destroy(gmd_comm_handle_t comm) {
  delete comm;
}

const char* gmd_comm_backend(gmd_comm_handle_t comm) {
  return (comm && comm->impl) ? comm->impl->backend_name() : "none";
}

int32_t gmd_comm_rank(gmd_comm_handle_t comm) {
  return (comm && comm->impl) ? comm->impl->rank() : 0;
}

int32_t gmd_comm_size(gmd_comm_handle_t comm) {
  return (comm && comm->impl) ? comm->impl->size() : 1;
}

int32_t gmd_comm_local_rank(gmd_comm_handle_t comm) {
  return (comm && comm->impl) ? comm->impl->local_rank() : 0;
}

int32_t gmd_comm_split(gmd_comm_handle_t comm,
                       int32_t color,
                       int32_t key,
                       gmd_comm_handle_t* out_sub) {
  if (!comm || !comm->impl || !out_sub) return 1;
  *out_sub = nullptr;
  try {
    auto sub = comm->impl->split(color, key);
    *out_sub = new gmd_comm_t{std::move(sub)};
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_comm_barrier(gmd_comm_handle_t comm) {
  if (!comm || !comm->impl) return 1;
  try {
    comm->impl->barrier();
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_comm_bcast_f64(gmd_comm_handle_t comm, double* buf, int64_t count, int32_t root) {
  if (!comm || !comm->impl || (count > 0 && !buf)) return 1;
  try {
    comm->impl->bcast_raw(buf, static_cast<size_t>(std::max<int64_t>(0, count)) * sizeof(double),
                          root);
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_comm_allreduce_sum_f64(gmd_comm_handle_t comm,
                                   const double* send_buf,
                                   double* recv_buf,
                                   int64_t count) {
  if (!comm || !comm->impl || (count > 0 && (!send_buf || !recv_buf))) return 1;
  try {
    comm->impl->allreduce_sum_f64(send_buf, recv_buf,
                                  static_cast<size_t>(std::max<int64_t>(0, count)));
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_comm_allreduce_sum_i64(gmd_comm_handle_t comm,
                                   const int64_t* send_buf,
                                   int64_t* recv_buf,
                                   int64_t count) {
  if (!comm || !comm->impl || (count > 0 && (!send_buf || !recv_buf))) return 1;
  try {
    comm->impl->allreduce_sum_i64(send_buf, recv_buf,
                                  static_cast<size_t>(std::max<int64_t>(0, count)));
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_comm_allreduce_max_f64(gmd_comm_handle_t comm,
                                   const double* send_buf,
                                   double* recv_buf,
                                   int64_t count) {
  if (!comm || !comm->impl || (count > 0 && (!send_buf || !recv_buf))) return 1;
  try {
    comm->impl->allreduce_max_f64(send_buf, recv_buf,
                                  static_cast<size_t>(std::max<int64_t>(0, count)));
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_comm_allgather_f64(gmd_comm_handle_t comm,
                               const double* send_buf,
                               int64_t count_per_rank,
                               double* recv_buf) {
  if (!comm || !comm->impl || (count_per_rank > 0 && (!send_buf || !recv_buf))) return 1;
  try {
    comm->impl->allgather_raw(
        send_buf, static_cast<size_t>(std::max<int64_t>(0, count_per_rank)) * sizeof(double),
        recv_buf);
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_comm_sendrecv_f64(gmd_comm_handle_t comm,
                              const double* send_buf,
                              int64_t send_count,
                              int32_t dst_rank,
                              double* recv_buf,
                              int64_t recv_count,
                              int32_t src_rank,
                              int32_t tag) {
  if (!comm || !comm->impl) return 1;
  try {
    comm->impl->sendrecv_fixed(
        send_buf, static_cast<size_t>(std::max<int64_t>(0, send_count)) * sizeof(double), dst_rank,
        recv_buf, static_cast<size_t>(std::max<int64_t>(0, recv_count)) * sizeof(double), src_rank,
        tag);
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

const char* gmd_comm_last_error(gmd_comm_handle_t comm) {
  if (comm && comm->impl) return comm->impl->last_error.c_str();
  return g_comm_last_error.c_str();
}

}  // extern "C"

// ============================================================================
// Multi-Node 3D Brick Spatial Domain Decomposition Engine (`gmd_dist_dd_t`)
// ============================================================================
struct gmd_dist_dd_t {
  std::string last_error;
  std::shared_ptr<gmd::CommBackend> comm;

  bool use_cuda = false;
  int32_t device_id = 0;
  int32_t num_threads = 1;
#ifdef GMD_HAS_CUDA
  cudaStream_t stream = nullptr;
#endif

  int32_t grid[3] = {1, 1, 1};
  int32_t coords[3] = {0, 0, 0};
  int32_t neigh_lo[3] = {0, 0, 0};
  int32_t neigh_hi[3] = {0, 0, 0};
  double sub_len[3] = {1.0, 1.0, 1.0};
  double sub_lo[3] = {0.0, 0.0, 0.0};
  double sub_hi[3] = {1.0, 1.0, 1.0};

  int32_t n_total = 0;
  int32_t n_real_total = 0;
  int32_t n_species = 0;
  std::vector<std::string> species_names;
  std::vector<int32_t> h_atom_ids;
  std::vector<int32_t> h_atom_species;
  std::vector<double> h_global_mass;
  double lo[3] = {0.0, 0.0, 0.0};
  double box[3] = {100.0, 100.0, 100.0};
  int32_t pbc[3] = {1, 1, 1};

  double skin = 1.0;
  int32_t halo_layers = 1;
  double base_rcut = 0.0;
  double ghost_rcut = 0.0;  // halo_layers * base_rcut
  double r_list = 0.0;      // ghost_rcut + skin

  bool has_mlip_models = false;
  bool single_model_direct_types = false;
#ifdef GMD_HAS_CUDA
  std::vector<DistLoadedModel> models;
#endif

  // Classical nonbonded + intramolecular topology metadata
  bool enable_nonbonded = false;
  double nb_rcut = 0.0;
  double coul_alpha = 0.20;
  int32_t comb_rule = GMD_COMB_RULE_LORENTZ_BERTHELOT;
  int32_t coul_method = GMD_COUL_DSF;
  double pme_grid_spacing = 1.0;
  int32_t disp_lrc = 0;
  double lrc_pe_coeff = 0.0;  // E_lrc = lrc_pe_coeff / V
  double lrc_vir_coeff = 0.0; // W_lrc_trace = 2 * E_lrc (Wait: dE/dV = -E/V => P_lrc*V = -V dE/dV = E_lrc => each diag virial = +2*E_lrc/3? Let's match exact `gmd_engine.cu` LRC!)

  std::vector<double> h_q;
  std::vector<double> h_sigma;
  std::vector<double> h_epsilon;
  std::vector<int32_t> excl_row_ptr;
  std::vector<int32_t> excl_col_idx;
  int32_t n_lj_types = 0;
  std::vector<int32_t> h_atom_lj_type;
  std::vector<double> h_lj_sig_tab;
  std::vector<double> h_lj_eps_tab;

  bool has_bonded = false;
  std::vector<int32_t> bond_atoms;
  std::vector<double> bond_params;
  std::vector<int32_t> angle_atoms;
  std::vector<double> angle_params;
  std::vector<int32_t> dihedral_atoms;
  std::vector<double> dihedral_params;
  std::vector<int32_t> pairs14_atoms;
  std::vector<double> pairs14_scales;

  // Adjacency lists mapping `global_atom_idx` -> incident bond/angle/dihedral/1-4 IDs
  // so each rank builds its local active bonded lists in O(nlocal) time!
  std::vector<std::vector<int32_t>> atom_to_bonds;
  std::vector<std::vector<int32_t>> atom_to_angles;
  std::vector<std::vector<int32_t>> atom_to_dihedrals;
  std::vector<std::vector<int32_t>> atom_to_pairs14;
  std::vector<int32_t> active_bonds;
  std::vector<int32_t> active_angles;
  std::vector<int32_t> active_dihedrals;
  std::vector<int32_t> active_pairs14;

  // Optional PME reciprocal engine on root rank (PP-PME offload for exact Smooth PME parity)
#ifdef GMD_HAS_CUDA
  std::unique_ptr<gmd::GpuPmeState> root_pme_gpu;
#endif
  std::vector<int32_t> pme_excl_pairs;

  // Rank-owned dynamic local atoms & Plimpton border state
  std::vector<OwnedAtomRecord> owned;
  int32_t nlocal = 0;
  int32_t nghost = 0;
  int32_t nall = 0;
  std::vector<PlimptonSwap> swaps;

  // Local + ghost host state (`[0 .. nall)`)
  std::vector<double> h_x_all;       // [3 * nall]
  std::vector<double> h_x_hold_cpu;  // [3 * nlocal] (for CPU skin displacement check)
  std::vector<double> h_v_loc;       // [3 * nlocal]
  std::vector<double> h_f_loc;       // [3 * nlocal] (used on CPU backend)
  std::vector<double> h_df_all;      // [3 * nall] reverse halo + local bonded delta forces
  std::vector<int32_t> h_type_all;   // [nall]
  std::vector<int32_t> h_tag_all;    // [nall] 1-based global tag `global_idx + 1`
  std::vector<int32_t> h_map;        // [n_total + 1] 1-based tag -> local index in [0..nlocal) or -1
  // Fast lookup of all local+ghost slots for a given global atom index (for local bonded MIC lookup)
  std::unordered_map<int32_t, int32_t> local_or_first_ghost_slot;

  // CPU cell-list CSR neighbor list (when `!use_cuda`)
  std::vector<int32_t> cpu_row_ptr;
  std::vector<int32_t> cpu_col_idx;

#ifdef GMD_HAS_CUDA
  // GPU device buffers (when `use_cuda`)
  bool use_gpu_direct_mpi = false;
  int32_t cap_local = 0;
  int32_t cap_nall = 0;
  int32_t cap_cells = 0;
  int32_t cap_edges = 0;
  int32_t cap_swap_idx = 0;
  int32_t cap_swap_atoms = 0;
  int32_t cap_pin_atoms = 0;
  int32_t* d_swap_send_idx = nullptr;
  double* d_swap_send_buf = nullptr;
  double* d_swap_recv_buf = nullptr;
  double* h_pin_send_buf = nullptr;
  double* h_pin_recv_buf = nullptr;
  int32_t nc[3] = {1, 1, 1};
  double cell_origin[3] = {};
  double inv_cell_h[3] = {};
  int32_t total_edges = 0;

  double* d_v = nullptr;
  double* d_x_hold = nullptr;
  double* d_mass = nullptr;
  double* d_inv_mass = nullptr;
  double* d_halo_df = nullptr;
  int32_t* d_nlist_cnt = nullptr;
  int32_t* d_row_ptr = nullptr;
  int32_t* d_map_array = nullptr;

  double* d_x = nullptr;
  double* d_f = nullptr;
  int32_t* d_sys_type = nullptr;
  int32_t* d_tag = nullptr;
  int32_t* d_atom_cell = nullptr;
  float4* d_cell_x4 = nullptr;

  int32_t* d_cell_counts = nullptr;
  int32_t* d_cell_start = nullptr;
  int32_t* d_cell_write = nullptr;
  int32_t* d_col_idx = nullptr;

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
#endif

  ~gmd_dist_dd_t() { destroy(); }

  int32_t rank_of(int32_t ix, int32_t iy, int32_t iz) const {
    return (ix * grid[1] + iy) * grid[2] + iz;
  }

  void update_subbox_geometry() {
    for (int a = 0; a < 3; ++a) {
      sub_len[a] = box[a] / static_cast<double>(grid[a]);
      sub_lo[a] = lo[a] + static_cast<double>(coords[a]) * sub_len[a];
      sub_hi[a] = (coords[a] + 1 == grid[a])
                      ? (lo[a] + box[a])
                      : (lo[a] + static_cast<double>(coords[a] + 1) * sub_len[a]);
    }
  }

  int32_t owner_coord(int a, double pos_a) const {
    if (grid[a] <= 1) return 0;
    const double rel = (pos_a - lo[a]) / sub_len[a];
    return std::clamp(static_cast<int32_t>(std::floor(rel)), 0, grid[a] - 1);
  }

  void wrap_coord_primary(double x[3]) const {
    for (int a = 0; a < 3; ++a) {
      if (!pbc[a] || box[a] <= 0.0) continue;
      double rel = (x[a] - lo[a]) / box[a];
      rel -= std::floor(rel);
      if (rel >= 1.0) rel -= 1.0;
      if (rel < 0.0) rel += 1.0;
      x[a] = lo[a] + rel * box[a];
    }
  }

#ifdef GMD_HAS_CUDA
  void ensure_gpu_local_cap(int32_t req_local) {
    if (!use_cuda || req_local <= cap_local) return;
    GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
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
    GMD_DIST_CUDA_TRY(cudaMalloc(&d_v, static_cast<size_t>(cap_local) * 3 * sizeof(double)));
    GMD_DIST_CUDA_TRY(cudaMalloc(&d_x_hold, static_cast<size_t>(cap_local) * 3 * sizeof(double)));
    GMD_DIST_CUDA_TRY(cudaMalloc(&d_mass, static_cast<size_t>(cap_local) * sizeof(double)));
    GMD_DIST_CUDA_TRY(cudaMalloc(&d_inv_mass, static_cast<size_t>(cap_local) * sizeof(double)));
    GMD_DIST_CUDA_TRY(cudaMalloc(&d_halo_df, static_cast<size_t>(cap_local) * 3 * sizeof(double)));
    GMD_DIST_CUDA_TRY(
        cudaMalloc(&d_nlist_cnt, static_cast<size_t>(cap_local + 1) * sizeof(int32_t)));
    GMD_DIST_CUDA_TRY(cudaMalloc(&d_row_ptr, static_cast<size_t>(cap_local + 1) * sizeof(int32_t)));
  }

  void ensure_gpu_nall_cap(int32_t req_nall) {
    if (!use_cuda || req_nall <= cap_nall) return;
    GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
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
    GMD_DIST_CUDA_TRY(cudaMalloc(&d_x, static_cast<size_t>(cap_nall) * 3 * sizeof(double)));
    GMD_DIST_CUDA_TRY(cudaMalloc(&d_f, static_cast<size_t>(cap_nall) * 3 * sizeof(double)));
    GMD_DIST_CUDA_TRY(cudaMalloc(&d_sys_type, static_cast<size_t>(cap_nall) * sizeof(int32_t)));
    GMD_DIST_CUDA_TRY(cudaMalloc(&d_tag, static_cast<size_t>(cap_nall) * sizeof(int32_t)));
    GMD_DIST_CUDA_TRY(cudaMalloc(&d_atom_cell, static_cast<size_t>(cap_nall) * sizeof(int32_t)));
    GMD_DIST_CUDA_TRY(cudaMalloc(&d_cell_x4, static_cast<size_t>(cap_nall) * sizeof(float4)));
    if (!single_model_direct_types) {
      for (auto& m : models) {
        if (m.d_model_type) cudaFree(m.d_model_type);
        GMD_DIST_CUDA_TRY(
            cudaMalloc(&m.d_model_type, static_cast<size_t>(cap_nall) * sizeof(int32_t)));
      }
    }
  }

  void ensure_gpu_cell_cap(int32_t ncells) {
    if (!use_cuda || ncells <= cap_cells) return;
    GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
    if (d_cell_counts) cudaFree(d_cell_counts);
    if (d_cell_start) cudaFree(d_cell_start);
    if (d_cell_write) cudaFree(d_cell_write);
    cap_cells = ncells + 64;
    GMD_DIST_CUDA_TRY(
        cudaMalloc(&d_cell_counts, static_cast<size_t>(cap_cells + 1) * sizeof(int32_t)));
    GMD_DIST_CUDA_TRY(
        cudaMalloc(&d_cell_start, static_cast<size_t>(cap_cells + 1) * sizeof(int32_t)));
    GMD_DIST_CUDA_TRY(
        cudaMalloc(&d_cell_write, static_cast<size_t>(cap_cells + 1) * sizeof(int32_t)));
  }

  void ensure_gpu_cub_cap(int32_t max_items) {
    if (!use_cuda) return;
    size_t need = 0;
    GMD_DIST_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
        nullptr, need, static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr), max_items));
    if (need > cub_tmp_bytes) {
      if (d_cub_tmp) cudaFree(d_cub_tmp);
      cub_tmp_bytes = std::max<size_t>(need, 4096);
      GMD_DIST_CUDA_TRY(cudaMalloc(&d_cub_tmp, cub_tmp_bytes));
    }
  }

  void ensure_gpu_edge_cap(int32_t req_edges) {
    if (!use_cuda || req_edges <= cap_edges) return;
    GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
    if (d_col_idx) cudaFree(d_col_idx);
    cap_edges = req_edges + req_edges / 4 + 1024;
    GMD_DIST_CUDA_TRY(cudaMalloc(&d_col_idx, static_cast<size_t>(cap_edges) * sizeof(int32_t)));
  }

  void ensure_gpu_swap_caps(int32_t req_idx, int32_t req_dev_atoms, int32_t req_pin_atoms) {
    if (!use_cuda) return;
    GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
    if (req_idx > cap_swap_idx) {
      if (d_swap_send_idx) cudaFree(d_swap_send_idx);
      cap_swap_idx = req_idx + req_idx / 4 + 256;
      GMD_DIST_CUDA_TRY(
          cudaMalloc(&d_swap_send_idx, static_cast<size_t>(cap_swap_idx) * sizeof(int32_t)));
    }
    if (req_dev_atoms > cap_swap_atoms) {
      if (d_swap_send_buf) cudaFree(d_swap_send_buf);
      if (d_swap_recv_buf) cudaFree(d_swap_recv_buf);
      cap_swap_atoms = req_dev_atoms + req_dev_atoms / 4 + 128;
      GMD_DIST_CUDA_TRY(
          cudaMalloc(&d_swap_send_buf, static_cast<size_t>(cap_swap_atoms) * 3 * sizeof(double)));
      GMD_DIST_CUDA_TRY(
          cudaMalloc(&d_swap_recv_buf, static_cast<size_t>(cap_swap_atoms) * 3 * sizeof(double)));
    }
    if (req_pin_atoms > cap_pin_atoms) {
      if (h_pin_send_buf) cudaFreeHost(h_pin_send_buf);
      if (h_pin_recv_buf) cudaFreeHost(h_pin_recv_buf);
      cap_pin_atoms = req_pin_atoms + req_pin_atoms / 4 + 128;
      GMD_DIST_CUDA_TRY(cudaHostAlloc(&h_pin_send_buf,
                                      static_cast<size_t>(cap_pin_atoms) * 3 * sizeof(double),
                                      cudaHostAllocDefault));
      GMD_DIST_CUDA_TRY(cudaHostAlloc(&h_pin_recv_buf,
                                      static_cast<size_t>(cap_pin_atoms) * 3 * sizeof(double),
                                      cudaHostAllocDefault));
    }
  }
#endif

  void destroy() {
#ifdef GMD_HAS_CUDA
    root_pme_gpu.reset();
    for (auto& m : models) m.close(device_id, use_cuda);
    models.clear();
    if (use_cuda) {
      cudaSetDevice(device_id);
      auto fr = [](auto*& p) {
        if (p) cudaFree(p);
        p = nullptr;
      };
      fr(d_swap_send_idx);
      fr(d_swap_send_buf);
      fr(d_swap_recv_buf);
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

      if (h_pin_send_buf) cudaFreeHost(h_pin_send_buf);
      if (h_pin_recv_buf) cudaFreeHost(h_pin_recv_buf);
      h_pin_send_buf = nullptr;
      h_pin_recv_buf = nullptr;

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

      if (stream) cudaStreamDestroy(stream);
      stream = nullptr;
    }
#endif
  }

  // Pull live local `x, v` from GPU (or CPU arrays) back into `owned[0..nlocal)` prior to migration.
  void pull_local_state_into_owned(bool sync_v) {
    if (nlocal <= 0) return;
#ifdef GMD_HAS_CUDA
    if (use_cuda) {
      GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
      GMD_DIST_CUDA_TRY(cudaMemcpyAsync(h_x_all.data(), d_x,
                                        static_cast<size_t>(nlocal) * 3 * sizeof(double),
                                        cudaMemcpyDeviceToHost, stream));
      if (sync_v) {
        GMD_DIST_CUDA_TRY(cudaMemcpyAsync(h_v_loc.data(), d_v,
                                          static_cast<size_t>(nlocal) * 3 * sizeof(double),
                                          cudaMemcpyDeviceToHost, stream));
      }
      GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
    }
#endif
    for (int32_t i = 0; i < nlocal; ++i) {
      owned[i].x[0] = h_x_all[3 * i + 0];
      owned[i].x[1] = h_x_all[3 * i + 1];
      owned[i].x[2] = h_x_all[3 * i + 2];
      if (sync_v) {
        owned[i].v[0] = h_v_loc[3 * i + 0];
        owned[i].v[1] = h_v_loc[3 * i + 1];
        owned[i].v[2] = h_v_loc[3 * i + 2];
      }
    }
  }

  // Initial partition from a global coordinate/velocity snapshot `[3 * n_total]` (must match on all ranks).
  void assign_initial_from_global(const double* global_x, const double* global_v) {
    update_subbox_geometry();
    owned.clear();
    owned.reserve(static_cast<size_t>(n_total / std::max(1, comm->size())) + 64);

    for (int32_t g = 0; g < n_total; ++g) {
      double wx[3] = {global_x[3 * g + 0], global_x[3 * g + 1], global_x[3 * g + 2]};
      wrap_coord_primary(wx);
      if (owner_coord(0, wx[0]) == coords[0] &&
          owner_coord(1, wx[1]) == coords[1] &&
          owner_coord(2, wx[2]) == coords[2]) {
        OwnedAtomRecord rec{};
        rec.global_idx = g;
#ifdef GMD_HAS_CUDA
        rec.species = single_model_direct_types ? models[0].sys_to_model[h_atom_species[g]]
                                                : h_atom_species[g];
#else
        rec.species = h_atom_species[g];
#endif
        rec.mass = h_global_mass[g];
        rec.inv_mass = (rec.mass > 0.0) ? (1.0 / rec.mass) : 0.0;
        rec.x[0] = wx[0];
        rec.x[1] = wx[1];
        rec.x[2] = wx[2];
        if (global_v) {
          rec.v[0] = global_v[3 * g + 0];
          rec.v[1] = global_v[3 * g + 1];
          rec.v[2] = global_v[3 * g + 2];
        } else {
          rec.v[0] = rec.v[1] = rec.v[2] = 0.0;
        }
        owned.push_back(rec);
      }
    }
    rebuild_borders_and_neighbors();
  }

  // Dynamic 3-axis atom migration across neighboring 3D bricks (`x -> y -> z`).
  // Pass `pull_first=false` when the caller has already updated `owned` directly (e.g. barostat).
  void migrate_and_rebuild(bool pull_first = true) {
    if (pull_first) {
      pull_local_state_into_owned(/*sync_v=*/true);
    }
    update_subbox_geometry();
    for (auto& rec : owned) wrap_coord_primary(rec.x);

    std::vector<OwnedAtomRecord> stay;
    std::vector<OwnedAtomRecord> send_lo;
    std::vector<OwnedAtomRecord> send_hi;
    std::vector<uint8_t> recv_bytes;

    for (int d = 0; d < 3; ++d) {
      if (grid[d] <= 1) continue;
      for (int32_t hop = 0; hop < grid[d]; ++hop) {
        stay.clear();
        send_lo.clear();
        send_hi.clear();
        for (const auto& rec : owned) {
          const int32_t tc = owner_coord(d, rec.x[d]);
          if (tc == coords[d]) {
            stay.push_back(rec);
          } else {
            int32_t delta = tc - coords[d];
            if (pbc[d]) {
              if (delta > grid[d] / 2) delta -= grid[d];
              else if (delta < -grid[d] / 2) delta += grid[d];
            }
            if (delta < 0) send_lo.push_back(rec);
            else send_hi.push_back(rec);
          }
        }
        owned.swap(stay);

        // 1. Send `send_lo` to `neigh_lo[d]`, receive from `neigh_hi[d]`
        comm->sendrecv_var(send_lo.data(), send_lo.size() * sizeof(OwnedAtomRecord), neigh_lo[d],
                           recv_bytes, neigh_hi[d], 1100 + d * 16 + hop * 2);
        if (!recv_bytes.empty()) {
          const size_t n_in = recv_bytes.size() / sizeof(OwnedAtomRecord);
          const auto* ptr = reinterpret_cast<const OwnedAtomRecord*>(recv_bytes.data());
          owned.insert(owned.end(), ptr, ptr + n_in);
        }

        // 2. Send `send_hi` to `neigh_hi[d]`, receive from `neigh_lo[d]`
        comm->sendrecv_var(send_hi.data(), send_hi.size() * sizeof(OwnedAtomRecord), neigh_hi[d],
                           recv_bytes, neigh_lo[d], 1101 + d * 16 + hop * 2);
        if (!recv_bytes.empty()) {
          const size_t n_in = recv_bytes.size() / sizeof(OwnedAtomRecord);
          const auto* ptr = reinterpret_cast<const OwnedAtomRecord*>(recv_bytes.data());
          owned.insert(owned.end(), ptr, ptr + n_in);
        }

        if (grid[d] <= 2) break;
        int32_t local_more = 0;
        for (const auto& rec : owned) {
          if (owner_coord(d, rec.x[d]) != coords[d]) {
            local_more = 1;
            break;
          }
        }
        int32_t global_more = 0;
        comm->allreduce_max_i32(&local_more, &global_more, 1);
        if (global_more == 0) break;
      }
    }

    // Keep owned local atoms sorted by global_idx for deterministic force accumulation order!
    std::sort(owned.begin(), owned.end(), [](const OwnedAtomRecord& a, const OwnedAtomRecord& b) {
      return a.global_idx < b.global_idx;
    });

    rebuild_borders_and_neighbors();
  }

  // Plimpton 6-way border ghost discovery + local O(N/P) cell-list CSR neighbor build.
  void rebuild_borders_and_neighbors() {
    update_subbox_geometry();
    r_list = (ghost_rcut > 0.0) ? (ghost_rcut + std::max(0.0, skin)) : 0.0;
    nlocal = static_cast<int32_t>(owned.size());

    std::vector<BorderAtomPacket> all_pkts;
    all_pkts.reserve(static_cast<size_t>(nlocal) * 4 + 64);
    for (int32_t i = 0; i < nlocal; ++i) {
      BorderAtomPacket p{};
      p.global_idx = owned[i].global_idx;
      p.species = owned[i].species;
      p.x[0] = owned[i].x[0];
      p.x[1] = owned[i].x[1];
      p.x[2] = owned[i].x[2];
      all_pkts.push_back(p);
    }

    swaps.clear();
    if (r_list > 0.0) {
      std::vector<BorderAtomPacket> send_pkts;
      std::vector<uint8_t> recv_bytes;

      for (int d = 0; d < 3; ++d) {
        if (!pbc[d] && grid[d] == 1) continue;
        const int32_t n_need =
            std::max<int32_t>(1, static_cast<int32_t>(std::ceil(r_list / std::max(sub_len[d], 1e-6))));
        const int32_t axis_scan_end = static_cast<int32_t>(all_pkts.size());

        for (int dir = 0; dir < 2; ++dir) {
          int32_t scan_beg = 0;
          int32_t scan_end = axis_scan_end;

          for (int32_t m = 0; m < n_need; ++m) {
            PlimptonSwap sw{};
            sw.axis = d;
            sw.dir = dir;
            if (dir == 0) {
              // Send toward -d (`neigh_lo`), receive from +d (`neigh_hi`)
              const bool wrap_send = (coords[d] == 0);
              const bool open_recv = (!pbc[d] && coords[d] == grid[d] - 1);
              sw.dst_rank = (!pbc[d] && wrap_send) ? -1 : neigh_lo[d];
              sw.src_rank = open_recv ? -1 : neigh_hi[d];
              sw.shift[d] = (pbc[d] && wrap_send) ? (+box[d]) : 0.0;
            } else {
              // Send toward +d (`neigh_hi`), receive from -d (`neigh_lo`)
              const bool wrap_send = (coords[d] == grid[d] - 1);
              const bool open_recv = (!pbc[d] && coords[d] == 0);
              sw.dst_rank = (!pbc[d] && wrap_send) ? -1 : neigh_hi[d];
              sw.src_rank = open_recv ? -1 : neigh_lo[d];
              sw.shift[d] = (pbc[d] && wrap_send) ? (-box[d]) : 0.0;
            }

            send_pkts.clear();
            if (sw.dst_rank >= 0) {
              const double thresh_lo = sub_lo[d] + r_list;
              const double thresh_hi = sub_hi[d] - r_list;
              for (int32_t idx = scan_beg; idx < scan_end; ++idx) {
                const double xd = all_pkts[idx].x[d];
                const bool hit = (dir == 0) ? (xd < thresh_lo) : (xd >= thresh_hi);
                if (hit) {
                  sw.send_indices.push_back(idx);
                  BorderAtomPacket sp = all_pkts[idx];
                  sp.x[0] += sw.shift[0];
                  sp.x[1] += sw.shift[1];
                  sp.x[2] += sw.shift[2];
                  send_pkts.push_back(sp);
                }
              }
            }

            const int32_t tag = 1500 + d * 64 + dir * 32 + (m & 31);
            comm->sendrecv_var(send_pkts.data(), send_pkts.size() * sizeof(BorderAtomPacket),
                               sw.dst_rank, recv_bytes, sw.src_rank, tag);

            sw.recv_start = static_cast<int32_t>(all_pkts.size());
            sw.recv_count =
                static_cast<int32_t>(recv_bytes.size() / sizeof(BorderAtomPacket));
            if (sw.recv_count > 0) {
              const auto* rptr = reinterpret_cast<const BorderAtomPacket*>(recv_bytes.data());
              all_pkts.insert(all_pkts.end(), rptr, rptr + sw.recv_count);
            }
            sw.send_pos_buf.resize(sw.send_indices.size() * 3);
            sw.recv_force_buf.resize(sw.send_indices.size() * 3);

            scan_beg = sw.recv_start;
            scan_end = sw.recv_start + sw.recv_count;
            swaps.push_back(std::move(sw));
          }
        }
      }
    }

    nall = static_cast<int32_t>(all_pkts.size());
    nghost = nall - nlocal;

    // Populate host local+ghost arrays and `h_map` (`tag -> local_slot` or `-1`)
    h_x_all.assign(static_cast<size_t>(std::max(1, nall)) * 3, 0.0);
    h_x_hold_cpu.assign(static_cast<size_t>(std::max(1, nlocal)) * 3, 0.0);
    h_v_loc.assign(static_cast<size_t>(std::max(1, nlocal)) * 3, 0.0);
    h_f_loc.assign(static_cast<size_t>(std::max(1, nlocal)) * 3, 0.0);
    h_df_all.assign(static_cast<size_t>(std::max(1, nall)) * 3, 0.0);
    h_type_all.assign(std::max(1, nall), 0);
    h_tag_all.assign(std::max(1, nall), 1);
    std::fill(h_map.begin(), h_map.end(), -1);
    local_or_first_ghost_slot.clear();
    if (has_bonded) local_or_first_ghost_slot.reserve(static_cast<size_t>(nall) * 2 + 16);

    std::vector<double> hm_loc(std::max(1, nlocal), 1.0);
    std::vector<double> him_loc(std::max(1, nlocal), 0.0);

    double bmin[3] = {sub_lo[0], sub_lo[1], sub_lo[2]};
    double bmax[3] = {sub_hi[0], sub_hi[1], sub_hi[2]};

    for (int32_t i = 0; i < nlocal; ++i) {
      const int32_t g = owned[i].global_idx;
      h_x_all[3 * i + 0] = owned[i].x[0];
      h_x_all[3 * i + 1] = owned[i].x[1];
      h_x_all[3 * i + 2] = owned[i].x[2];
      h_x_hold_cpu[3 * i + 0] = owned[i].x[0];
      h_x_hold_cpu[3 * i + 1] = owned[i].x[1];
      h_x_hold_cpu[3 * i + 2] = owned[i].x[2];
      h_v_loc[3 * i + 0] = owned[i].v[0];
      h_v_loc[3 * i + 1] = owned[i].v[1];
      h_v_loc[3 * i + 2] = owned[i].v[2];
      hm_loc[i] = owned[i].mass;
      him_loc[i] = owned[i].inv_mass;
      h_type_all[i] = owned[i].species;
      h_tag_all[i] = g + 1;
      h_map[g + 1] = i;
      if (has_bonded) local_or_first_ghost_slot[g] = i;
      for (int a = 0; a < 3; ++a) {
        bmin[a] = std::min(bmin[a], owned[i].x[a]);
        bmax[a] = std::max(bmax[a], owned[i].x[a]);
      }
    }
    for (int32_t slot = nlocal; slot < nall; ++slot) {
      const auto& pkt = all_pkts[slot];
      h_x_all[3 * slot + 0] = pkt.x[0];
      h_x_all[3 * slot + 1] = pkt.x[1];
      h_x_all[3 * slot + 2] = pkt.x[2];
      h_type_all[slot] = pkt.species;
      h_tag_all[slot] = pkt.global_idx + 1;
      if (has_bonded && local_or_first_ghost_slot.find(pkt.global_idx) ==
                            local_or_first_ghost_slot.end()) {
        local_or_first_ghost_slot[pkt.global_idx] = slot;
      }
      for (int a = 0; a < 3; ++a) {
        bmin[a] = std::min(bmin[a], pkt.x[a]);
        bmax[a] = std::max(bmax[a], pkt.x[a]);
      }
    }

    // Build local O(nlocal) active bonded lists (bonds/angles/dihedrals/1-4 with >=1 owned atom)
    if (has_bonded) {
      active_bonds.clear();
      active_angles.clear();
      active_dihedrals.clear();
      active_pairs14.clear();
      for (int32_t i = 0; i < nlocal; ++i) {
        const int32_t g = owned[i].global_idx;
        for (int32_t bid : atom_to_bonds[g]) active_bonds.push_back(bid);
        for (int32_t aid : atom_to_angles[g]) active_angles.push_back(aid);
        for (int32_t did : atom_to_dihedrals[g]) active_dihedrals.push_back(did);
        for (int32_t pid : atom_to_pairs14[g]) active_pairs14.push_back(pid);
      }
      auto sort_uniq = [](std::vector<int32_t>& v) {
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
      };
      sort_uniq(active_bonds);
      sort_uniq(active_angles);
      sort_uniq(active_dihedrals);
      sort_uniq(active_pairs14);
    }

#ifdef GMD_HAS_CUDA
    if (use_cuda) {
      GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
      ensure_gpu_local_cap(std::max(1, nlocal));
      ensure_gpu_nall_cap(std::max(1, nall));

      if (nlocal > 0) {
        GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_x_hold, h_x_all.data(),
                                          static_cast<size_t>(nlocal) * 3 * sizeof(double),
                                          cudaMemcpyHostToDevice, stream));
        GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_v, h_v_loc.data(),
                                          static_cast<size_t>(nlocal) * 3 * sizeof(double),
                                          cudaMemcpyHostToDevice, stream));
        GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_mass, hm_loc.data(),
                                          static_cast<size_t>(nlocal) * sizeof(double),
                                          cudaMemcpyHostToDevice, stream));
        GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_inv_mass, him_loc.data(),
                                          static_cast<size_t>(nlocal) * sizeof(double),
                                          cudaMemcpyHostToDevice, stream));
      }
      if (nall > 0) {
        GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_x, h_x_all.data(),
                                          static_cast<size_t>(nall) * 3 * sizeof(double),
                                          cudaMemcpyHostToDevice, stream));
        GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_sys_type, h_type_all.data(),
                                          static_cast<size_t>(nall) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
        GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_tag, h_tag_all.data(),
                                          static_cast<size_t>(nall) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
      }
      GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_map_array, h_map.data(),
                                        static_cast<size_t>(n_total + 1) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream));
      GMD_DIST_CUDA_TRY(cudaMemsetAsync(d_need_rebuild, 0, sizeof(int32_t), stream));

      if (!single_model_direct_types && !models.empty() && nall > 0) {
        const int blk_all = (nall + 255) / 256;
        for (auto& m : models) {
          gmd::remap_model_types_kernel<<<blk_all, 256, 0, stream>>>(
              nall, d_sys_type, m.d_sys_to_model, m.d_model_type);
        }
      }

      if (nlocal > 0 && r_list > 0.0) {
        const double cell_rc = std::max(r_list, 1.0);
        for (int a = 0; a < 3; ++a) {
          const double pad_c = r_list + 1.0;
          cell_origin[a] = bmin[a] - pad_c;
          const double span = (bmax[a] - bmin[a]) + 2.0 * pad_c;
          nc[a] = std::max(1, static_cast<int32_t>(std::floor(span / cell_rc)));
          inv_cell_h[a] = static_cast<double>(nc[a]) / span;
        }
        const int32_t ncells = nc[0] * nc[1] * nc[2];
        ensure_gpu_cell_cap(ncells);
        ensure_gpu_cub_cap(std::max(nlocal + 1, ncells + 1));

        const int blk_all = (nall + 255) / 256;
        GMD_DIST_CUDA_TRY(cudaMemsetAsync(
            d_cell_counts, 0, static_cast<size_t>(ncells + 1) * sizeof(int32_t), stream));
        gmd::count_cells_kernel<<<blk_all, 256, 0, stream>>>(
            nall, cell_origin[0], cell_origin[1], cell_origin[2],
            inv_cell_h[0], inv_cell_h[1], inv_cell_h[2],
            nc[0], nc[1], nc[2], d_x, d_atom_cell, d_cell_counts);

        size_t tmp_bytes = cub_tmp_bytes;
        GMD_DIST_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
            d_cub_tmp, tmp_bytes, d_cell_counts, d_cell_start, ncells + 1, stream));
        GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_cell_write, d_cell_start,
                                          static_cast<size_t>(ncells) * sizeof(int32_t),
                                          cudaMemcpyDeviceToDevice, stream));
        gmd::scatter_cells_kernel<<<blk_all, 256, 0, stream>>>(
            nall, d_x, d_atom_cell, d_cell_write, d_cell_x4);

        const float r_csr_f = static_cast<float>(r_list) + 1e-3f;
        const float r_csr_sq = r_csr_f * r_csr_f;
        GMD_DIST_CUDA_TRY(cudaMemsetAsync(d_nlist_cnt + nlocal, 0, sizeof(int32_t), stream));
        if (nlocal <= 512) {
          gmd::nlist_warp_kernel<1, false><<<nlocal, 32, 0, stream>>>(
              nlocal, nc[0], nc[1], nc[2], r_csr_sq,
              d_x, d_atom_cell, d_cell_start, d_cell_x4, d_nlist_cnt, nullptr);
        } else {
          gmd::nlist_warp_kernel<4, false><<<(nlocal + 3) / 4, 128, 0, stream>>>(
              nlocal, nc[0], nc[1], nc[2], r_csr_sq,
              d_x, d_atom_cell, d_cell_start, d_cell_x4, d_nlist_cnt, nullptr);
        }

        tmp_bytes = cub_tmp_bytes;
        GMD_DIST_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
            d_cub_tmp, tmp_bytes, d_nlist_cnt, d_row_ptr, nlocal + 1, stream));
        GMD_DIST_CUDA_TRY(cudaMemcpyAsync(h_scalar_i32, d_row_ptr + nlocal,
                                          sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
        total_edges = *h_scalar_i32;
        ensure_gpu_edge_cap(total_edges);
        if (total_edges > 0) {
          if (nlocal <= 512) {
            gmd::nlist_warp_kernel<1, true><<<nlocal, 32, 0, stream>>>(
                nlocal, nc[0], nc[1], nc[2], r_csr_sq,
                d_x, d_atom_cell, d_cell_start, d_cell_x4, d_row_ptr, d_col_idx);
          } else {
            gmd::nlist_warp_kernel<4, true><<<(nlocal + 3) / 4, 128, 0, stream>>>(
                nlocal, nc[0], nc[1], nc[2], r_csr_sq,
                d_x, d_atom_cell, d_cell_start, d_cell_x4, d_row_ptr, d_col_idx);
          }
        }
      } else {
        total_edges = 0;
      }

      // Upload flat Plimpton swap send-index table once per rebuild for GPU-resident halo exchange.
      std::vector<int32_t> flat_swap_idx;
      int32_t max_remote_dev = 0;
      int32_t max_remote_pin = 0;
      const int32_t my_rank = comm->rank();
      for (auto& sw : swaps) {
        sw.gpu_idx_offset = static_cast<int32_t>(flat_swap_idx.size());
        flat_swap_idx.insert(flat_swap_idx.end(), sw.send_indices.begin(), sw.send_indices.end());
        const bool is_self = (sw.dst_rank == my_rank && sw.src_rank == my_rank);
        if (!is_self) {
          const int32_t ns = static_cast<int32_t>(sw.send_indices.size());
          const int32_t nr = sw.recv_count;
          max_remote_dev = std::max(max_remote_dev, ns);
          if (!use_gpu_direct_mpi) {
            max_remote_pin = std::max(max_remote_pin, std::max(ns, nr));
          }
        }
      }
      ensure_gpu_swap_caps(static_cast<int32_t>(flat_swap_idx.size()), max_remote_dev,
                           max_remote_pin);
      if (!flat_swap_idx.empty()) {
        GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_swap_send_idx, flat_swap_idx.data(),
                                          flat_swap_idx.size() * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
      }
      GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
    } else
#endif
    {
      // OpenMP CPU 3D cell-list CSR neighbor build over `[0 .. nall)` for local `[0 .. nlocal)`
      cpu_row_ptr.assign(nlocal + 1, 0);
      cpu_col_idx.clear();
      if (nlocal > 0 && r_list > 0.0) {
        const double cell_rc = std::max(r_list, 1.0);
        double orig[3], inv_h[3];
        int32_t cdim[3];
        for (int a = 0; a < 3; ++a) {
          const double pad_c = r_list + 1.0;
          orig[a] = bmin[a] - pad_c;
          const double span = (bmax[a] - bmin[a]) + 2.0 * pad_c;
          cdim[a] = std::max(1, static_cast<int32_t>(std::floor(span / cell_rc)));
          inv_h[a] = static_cast<double>(cdim[a]) / span;
        }
        const int32_t ncells = cdim[0] * cdim[1] * cdim[2];
        std::vector<int32_t> cell_head(ncells, -1);
        std::vector<int32_t> cell_next(nall, -1);
        std::vector<int32_t> atom_cx(nall), atom_cy(nall), atom_cz(nall);

        for (int32_t j = 0; j < nall; ++j) {
          const int32_t cx = std::clamp(
              static_cast<int32_t>(std::floor((h_x_all[3 * j + 0] - orig[0]) * inv_h[0])),
              0, cdim[0] - 1);
          const int32_t cy = std::clamp(
              static_cast<int32_t>(std::floor((h_x_all[3 * j + 1] - orig[1]) * inv_h[1])),
              0, cdim[1] - 1);
          const int32_t cz = std::clamp(
              static_cast<int32_t>(std::floor((h_x_all[3 * j + 2] - orig[2]) * inv_h[2])),
              0, cdim[2] - 1);
          atom_cx[j] = cx;
          atom_cy[j] = cy;
          atom_cz[j] = cz;
          const int32_t cid = (cz * cdim[1] + cy) * cdim[0] + cx;
          cell_next[j] = cell_head[cid];
          cell_head[cid] = j;
        }

        const double r_sq = (r_list + 1e-4) * (r_list + 1e-4);
        std::vector<std::vector<int32_t>> per_atom(nlocal);
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int32_t i = 0; i < nlocal; ++i) {
          const double xi = h_x_all[3 * i + 0], yi = h_x_all[3 * i + 1], zi = h_x_all[3 * i + 2];
          const int32_t xlo = std::max(0, atom_cx[i] - 1), xhi = std::min(cdim[0] - 1, atom_cx[i] + 1);
          const int32_t ylo = std::max(0, atom_cy[i] - 1), yhi = std::min(cdim[1] - 1, atom_cy[i] + 1);
          const int32_t zlo = std::max(0, atom_cz[i] - 1), zhi = std::min(cdim[2] - 1, atom_cz[i] + 1);
          auto& nbrs = per_atom[i];
          for (int32_t cz = zlo; cz <= zhi; ++cz) {
            for (int32_t cy = ylo; cy <= yhi; ++cy) {
              for (int32_t cx = xlo; cx <= xhi; ++cx) {
                for (int32_t j = cell_head[(cz * cdim[1] + cy) * cdim[0] + cx]; j >= 0;
                     j = cell_next[j]) {
                  if (j == i) continue;
                  const double dx = h_x_all[3 * j + 0] - xi;
                  const double dy = h_x_all[3 * j + 1] - yi;
                  const double dz = h_x_all[3 * j + 2] - zi;
                  if (dx * dx + dy * dy + dz * dz < r_sq) nbrs.push_back(j);
                }
              }
            }
          }
        }
        int32_t tot = 0;
        for (int32_t i = 0; i < nlocal; ++i) {
          cpu_row_ptr[i] = tot;
          tot += static_cast<int32_t>(per_atom[i].size());
        }
        cpu_row_ptr[nlocal] = tot;
        cpu_col_idx.resize(tot);
        for (int32_t i = 0; i < nlocal; ++i) {
          if (!per_atom[i].empty()) {
            std::memcpy(cpu_col_idx.data() + cpu_row_ptr[i], per_atom[i].data(),
                        per_atom[i].size() * sizeof(int32_t));
          }
        }
      }
    }
  }

  // Plimpton 6-way fixed-size forward ghost position exchange on non-rebuild MD steps.
  // On CUDA:
  //   - Self-periodic swaps (same rank) run 100% on-GPU with zero PCIe traffic or host sync.
  //   - Remote cross-rank swaps pack ONLY the O((N/P)^{2/3}) boundary surface on GPU and transfer
  //     either directly via CUDA-aware MPI (zero host staging) or via pinned surface-only staging.
  void exchange_forward_ghost_positions() {
#ifdef GMD_HAS_CUDA
    if (use_cuda) {
      if (swaps.empty()) return;
      GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
      const int32_t my_rank = comm->rank();
      for (size_t s_idx = 0; s_idx < swaps.size(); ++s_idx) {
        const auto& sw = swaps[s_idx];
        const int32_t n_send = static_cast<int32_t>(sw.send_indices.size());
        const int32_t n_recv = sw.recv_count;
        const bool is_self = (sw.dst_rank == my_rank && sw.src_rank == my_rank);
        if (is_self) {
          if (n_send > 0) {
            dist_pack_pos_kernel<<<(n_send + 255) / 256, 256, 0, stream>>>(
                n_send, d_x, d_swap_send_idx + sw.gpu_idx_offset, sw.shift[0], sw.shift[1],
                sw.shift[2], d_x + static_cast<size_t>(sw.recv_start) * 3);
          }
          continue;
        }
        if (n_send > 0) {
          dist_pack_pos_kernel<<<(n_send + 255) / 256, 256, 0, stream>>>(
              n_send, d_x, d_swap_send_idx + sw.gpu_idx_offset, sw.shift[0], sw.shift[1],
              sw.shift[2], d_swap_send_buf);
        }
        const size_t send_bytes = static_cast<size_t>(n_send) * 3 * sizeof(double);
        const size_t recv_bytes = static_cast<size_t>(n_recv) * 3 * sizeof(double);
        double* dst_dev_ptr =
            (n_recv > 0) ? (d_x + static_cast<size_t>(sw.recv_start) * 3) : nullptr;
        if (use_gpu_direct_mpi) {
          GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
          comm->sendrecv_fixed(n_send > 0 ? d_swap_send_buf : nullptr, send_bytes, sw.dst_rank,
                               dst_dev_ptr, recv_bytes, sw.src_rank,
                               2000 + static_cast<int32_t>(s_idx));
        } else {
          if (n_send > 0) {
            GMD_DIST_CUDA_TRY(cudaMemcpyAsync(h_pin_send_buf, d_swap_send_buf, send_bytes,
                                              cudaMemcpyDeviceToHost, stream));
          }
          GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
          comm->sendrecv_fixed(n_send > 0 ? h_pin_send_buf : nullptr, send_bytes, sw.dst_rank,
                               n_recv > 0 ? h_pin_recv_buf : nullptr, recv_bytes, sw.src_rank,
                               2000 + static_cast<int32_t>(s_idx));
          if (n_recv > 0) {
            GMD_DIST_CUDA_TRY(cudaMemcpyAsync(dst_dev_ptr, h_pin_recv_buf, recv_bytes,
                                              cudaMemcpyHostToDevice, stream));
          }
        }
      }
      return;
    }
#endif

    for (size_t s_idx = 0; s_idx < swaps.size(); ++s_idx) {
      auto& sw = swaps[s_idx];
      const size_t n_send = sw.send_indices.size();
      for (size_t k = 0; k < n_send; ++k) {
        const int32_t idx = sw.send_indices[k];
        sw.send_pos_buf[3 * k + 0] = h_x_all[3 * idx + 0] + sw.shift[0];
        sw.send_pos_buf[3 * k + 1] = h_x_all[3 * idx + 1] + sw.shift[1];
        sw.send_pos_buf[3 * k + 2] = h_x_all[3 * idx + 2] + sw.shift[2];
      }
      double* recv_ptr = (sw.recv_count > 0) ? (h_x_all.data() + 3 * sw.recv_start) : nullptr;
      comm->sendrecv_fixed(sw.send_pos_buf.data(), n_send * 3 * sizeof(double), sw.dst_rank,
                           recv_ptr, static_cast<size_t>(sw.recv_count) * 3 * sizeof(double),
                           sw.src_rank, 2000 + static_cast<int32_t>(s_idx));
    }
  }

  void evaluate_local_bonded(bool need_e,
                             bool need_v,
                             double* accum_df_local,
                             double& pe_acc,
                             double vir_acc[6]) {
    if (!has_bonded || nlocal == 0) return;
    if (use_cuda) {
      // Ensure h_x_all[0..nall) is fresh (already fresh on rebuild OR after exchange_forward_ghost_positions!)
    }

    auto slot_of = [&](int32_t g) -> int32_t {
      const int32_t loc = h_map[g + 1];
      if (loc >= 0) return loc;
      auto it = local_or_first_ghost_slot.find(g);
      if (it == local_or_first_ghost_slot.end()) {
        throw std::runtime_error(
            "Bonded partner atom missing from brick halo; increase skin or halo_layers");
      }
      return it->second;
    };

    auto mic_slots = [&](int32_t sa, int32_t sb, double& dx, double& dy, double& dz) {
      dx = h_x_all[3 * sb + 0] - h_x_all[3 * sa + 0];
      dy = h_x_all[3 * sb + 1] - h_x_all[3 * sa + 1];
      dz = h_x_all[3 * sb + 2] - h_x_all[3 * sa + 2];
      if (pbc[0]) dx -= box[0] * std::nearbyint(dx / box[0]);
      if (pbc[1]) dy -= box[1] * std::nearbyint(dy / box[1]);
      if (pbc[2]) dz -= box[2] * std::nearbyint(dz / box[2]);
    };

    auto add_owned_f = [&](int32_t g, double fx, double fy, double fz) -> int32_t {
      const int32_t loc = h_map[g + 1];
      if (loc >= 0) {
        accum_df_local[3 * loc + 0] += fx;
        accum_df_local[3 * loc + 1] += fy;
        accum_df_local[3 * loc + 2] += fz;
        return 1;
      }
      return 0;
    };

    // 1. Harmonic bonds (K = 2 vertices)
    for (int32_t bid : active_bonds) {
      const int32_t ga = bond_atoms[2 * bid + 0], gb = bond_atoms[2 * bid + 1];
      const double k = bond_params[2 * bid + 0], r0 = bond_params[2 * bid + 1];
      double dx, dy, dz;
      mic_slots(slot_of(ga), slot_of(gb), dx, dy, dz);
      const double r = std::sqrt(std::max(dx * dx + dy * dy + dz * dz, 1e-30));
      const double dr = r - r0;
      const double fr = -k * dr / r;
      const double fjx = fr * dx, fjy = fr * dy, fjz = fr * dz;
      int32_t m_owned = 0;
      m_owned += add_owned_f(ga, -fjx, -fjy, -fjz);
      m_owned += add_owned_f(gb, fjx, fjy, fjz);
      const double frac = 0.5 * static_cast<double>(m_owned);
      if (need_e) pe_acc += frac * (0.5 * k * dr * dr);
      if (need_v) {
        vir_acc[0] += frac * dx * fjx;
        vir_acc[1] += frac * dy * fjy;
        vir_acc[2] += frac * dz * fjz;
        vir_acc[3] += frac * dx * fjy;
        vir_acc[4] += frac * dx * fjz;
        vir_acc[5] += frac * dy * fjz;
      }
    }

    // 2. Harmonic angles (K = 3 vertices, gb is central vertex)
    for (int32_t aid : active_angles) {
      const int32_t ga = angle_atoms[3 * aid + 0];
      const int32_t gb = angle_atoms[3 * aid + 1];
      const int32_t gc = angle_atoms[3 * aid + 2];
      const double k = angle_params[2 * aid + 0], th0 = angle_params[2 * aid + 1];
      const int32_t sb = slot_of(gb);
      double r1x, r1y, r1z, r2x, r2y, r2z;
      mic_slots(sb, slot_of(ga), r1x, r1y, r1z);
      mic_slots(sb, slot_of(gc), r2x, r2y, r2z);
      const double d1 = std::sqrt(std::max(r1x * r1x + r1y * r1y + r1z * r1z, 1e-24));
      const double d2 = std::sqrt(std::max(r2x * r2x + r2y * r2y + r2z * r2z, 1e-24));
      const double inv_d1 = 1.0 / d1, inv_d2 = 1.0 / d2;
      const double cos_th =
          std::clamp((r1x * r2x + r1y * r2y + r1z * r2z) * inv_d1 * inv_d2, -0.999999999999,
                     0.999999999999);
      const double sin_th = std::sqrt(std::max(1.0 - cos_th * cos_th, 1e-18));
      const double dth = std::acos(cos_th) - th0;
      const double pref = k * dth / sin_th;

      const double fax = pref * (r2x * inv_d1 * inv_d2 - cos_th * r1x * inv_d1 * inv_d1);
      const double fay = pref * (r2y * inv_d1 * inv_d2 - cos_th * r1y * inv_d1 * inv_d1);
      const double faz = pref * (r2z * inv_d1 * inv_d2 - cos_th * r1z * inv_d1 * inv_d1);
      const double fcx = pref * (r1x * inv_d1 * inv_d2 - cos_th * r2x * inv_d2 * inv_d2);
      const double fcy = pref * (r1y * inv_d1 * inv_d2 - cos_th * r2y * inv_d2 * inv_d2);
      const double fcz = pref * (r1z * inv_d1 * inv_d2 - cos_th * r2z * inv_d2 * inv_d2);

      int32_t m_owned = 0;
      m_owned += add_owned_f(ga, fax, fay, faz);
      m_owned += add_owned_f(gb, -(fax + fcx), -(fay + fcy), -(faz + fcz));
      m_owned += add_owned_f(gc, fcx, fcy, fcz);
      const double frac = static_cast<double>(m_owned) / 3.0;
      if (need_e) pe_acc += frac * (0.5 * k * dth * dth);
      if (need_v) {
        vir_acc[0] += frac * (r1x * fax + r2x * fcx);
        vir_acc[1] += frac * (r1y * fay + r2y * fcy);
        vir_acc[2] += frac * (r1z * faz + r2z * fcz);
        vir_acc[3] += frac * (r1x * fay + r2x * fcy);
        vir_acc[4] += frac * (r1x * faz + r2x * fcz);
        vir_acc[5] += frac * (r1y * faz + r2y * fcz);
      }
    }

    // 3. Explicit 1-4 scaled LJ + Coulomb pairs (K = 2 vertices)
    for (int32_t pid : active_pairs14) {
      const int32_t ga = pairs14_atoms[2 * pid + 0], gb = pairs14_atoms[2 * pid + 1];
      const double s_lj = pairs14_scales[2 * pid + 0], s_qq = pairs14_scales[2 * pid + 1];
      double dx, dy, dz;
      mic_slots(slot_of(ga), slot_of(gb), dx, dy, dz);
      const double r2 = std::max(dx * dx + dy * dy + dz * dz, 1e-24);
      const double inv_r2 = 1.0 / r2;
      const double inv_r = std::sqrt(inv_r2);

      double sig = 0.0, eps = 0.0;
      if (n_lj_types > 0) {
        const int32_t ta = h_atom_lj_type[ga], tb = h_atom_lj_type[gb];
        sig = h_lj_sig_tab[ta * n_lj_types + tb];
        eps = h_lj_eps_tab[ta * n_lj_types + tb];
      } else if (comb_rule == GMD_COMB_RULE_GEOMETRIC) {
        sig = std::sqrt(h_sigma[ga] * h_sigma[gb]);
        eps = std::sqrt(h_epsilon[ga] * h_epsilon[gb]);
      } else {
        sig = 0.5 * (h_sigma[ga] + h_sigma[gb]);
        eps = std::sqrt(h_epsilon[ga] * h_epsilon[gb]);
      }
      eps *= s_lj;

      double e_pair = 0.0, f_over_r = 0.0;
      if (eps > 0.0 && sig > 0.0) {
        const double sr2 = (sig * sig) * inv_r2;
        const double sr6 = sr2 * sr2 * sr2;
        const double sr12 = sr6 * sr6;
        e_pair += 4.0 * eps * (sr12 - sr6);
        f_over_r += 24.0 * eps * (2.0 * sr12 - sr6) * inv_r2;
      }
      const double qq = s_qq * gmd::kCoulombEvAng * h_q[ga] * h_q[gb];
      if (qq != 0.0) {
        e_pair += qq * inv_r;
        f_over_r += qq * inv_r * inv_r2;
      }
      const double fjx = f_over_r * dx, fjy = f_over_r * dy, fjz = f_over_r * dz;
      int32_t m_owned = 0;
      m_owned += add_owned_f(ga, -fjx, -fjy, -fjz);
      m_owned += add_owned_f(gb, fjx, fjy, fjz);
      const double frac = 0.5 * static_cast<double>(m_owned);
      if (need_e) pe_acc += frac * e_pair;
      if (need_v) {
        vir_acc[0] += frac * dx * fjx;
        vir_acc[1] += frac * dy * fjy;
        vir_acc[2] += frac * dz * fjz;
        vir_acc[3] += frac * dx * fjy;
        vir_acc[4] += frac * dx * fjz;
        vir_acc[5] += frac * dy * fjz;
      }
    }
  }

  // Evaluate distributed forces, energy, and 6-component virial across all 3D bricks.
  void evaluate_distributed(int32_t ago,
                            bool need_e,
                            bool need_v,
                            double* out_pe,
                            double out_vir6[6]) {
    (void)ago;
    double pe_local = 0.0;
    double vir_local[6] = {};

#ifdef GMD_HAS_CUDA
    if (use_cuda) {
      GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
      if (nall > 0) {
        GMD_DIST_CUDA_TRY(cudaMemsetAsync(d_f, 0,
                                          static_cast<size_t>(nall) * 3 * sizeof(double), stream));
      }

      if (nlocal > 0) {
        for (auto& m : models) {
          gqc_mlip_cuda_nlist_view_t nv{};
          nv.nlocal = nlocal;
          nv.nall = nall;
          nv.inum = nlocal;
          nv.d_neighbors = d_col_idx;
          nv.d_row_ptr = d_row_ptr;
          nv.neigh_stride = total_edges;
          nv.neigh_layout = GQC_MLIP_NLIST_LAYOUT_CSR;
          nv.d_x = d_x;
          nv.x_is_f32 = 0;
          nv.d_type = single_model_direct_types ? d_sys_type : m.d_model_type;
          nv.d_tag = d_tag;
          nv.d_map_array = d_map_array;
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
          const int32_t rc = m.eval_dev(m.handle, &nv, d_f, nullptr,
                                        need_e ? &pe_m : nullptr,
                                        need_v ? vir_m : nullptr, stream);
          if (rc != 0) {
            const char* msg = m.last_err ? m.last_err(m.handle) : "unknown";
            throw std::runtime_error(gmd::format_mlip_cuda_eval_error(
                "DistDD gqc_mlip_cuda_eval_device", msg,
                m.info ? m.info->model_id : nullptr,
                m.info ? m.info->architecture : nullptr,
                m.info ? m.info->precision_mode : nullptr,
                nlocal, nall, total_edges));
          }
          if (need_e) pe_local += pe_m;
          if (need_v) {
            for (int c = 0; c < 6; ++c) vir_local[c] += vir_m[c];
          }
        }

        if (enable_nonbonded) {
          double* d_pe_ptr = nullptr;
          double* d_vir_ptr = nullptr;
          if (need_e || need_v) {
            GMD_DIST_CUDA_TRY(cudaMemsetAsync(d_topo_ev7, 0, 7 * sizeof(double), stream));
            if (need_e) d_pe_ptr = d_topo_ev7;
            if (need_v) d_vir_ptr = d_topo_ev7 + 1;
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
          GMD_DIST_CUDA_TRY(gmd::compiled_pairs::launch_nb_csr_lj12_fp64(
              nlocal, nb_csr_n_types, &box_nb.lx, &box_nb.inv_lx, pbc_mask, nullptr,
              nb_rcut, gmd::kCoulombEvAng, nb_rcut, coul_alpha, A_rc, B_rc, sf_flag,
              d_row_ptr, d_col_idx, d_tag, d_excl_row_ptr, d_excl_col_idx,
              d_nb_csr_type, d_nb_csr_tab4, d_q, d_x, d_f,
              d_pe_ptr, d_vir_ptr, stream));
          if (need_e || need_v) {
            GMD_DIST_CUDA_TRY(cudaMemcpyAsync(h_topo_ev7, d_topo_ev7, 7 * sizeof(double),
                                              cudaMemcpyDeviceToHost, stream));
            GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
            if (need_e) pe_local += h_topo_ev7[0];
            if (need_v) {
              for (int c = 0; c < 6; ++c) vir_local[c] += h_topo_ev7[1 + c];
            }
          }
        }
      }

      // GPU-resident Plimpton 6-way reverse remote-ghost force folding directly into `d_f`.
      if (has_mlip_models && !swaps.empty()) {
        const int32_t my_rank = comm->rank();
        for (int s_idx = static_cast<int>(swaps.size()) - 1; s_idx >= 0; --s_idx) {
          const auto& sw = swaps[s_idx];
          const int32_t n_send_back = sw.recv_count;
          const int32_t n_recv_back = static_cast<int32_t>(sw.send_indices.size());
          const bool is_self = (sw.dst_rank == my_rank && sw.src_rank == my_rank);
          const double* src_f_dev =
              (n_send_back > 0) ? (d_f + static_cast<size_t>(sw.recv_start) * 3) : nullptr;
          if (is_self) {
            if (n_recv_back > 0) {
              dist_scatter_add_force_kernel<<<(n_recv_back + 255) / 256, 256, 0, stream>>>(
                  n_recv_back, src_f_dev, d_swap_send_idx + sw.gpu_idx_offset, d_f);
            }
            continue;
          }
          const size_t send_bytes = static_cast<size_t>(n_send_back) * 3 * sizeof(double);
          const size_t recv_bytes = static_cast<size_t>(n_recv_back) * 3 * sizeof(double);
          if (use_gpu_direct_mpi) {
            GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
            comm->sendrecv_fixed(src_f_dev, send_bytes, sw.src_rank,
                                 n_recv_back > 0 ? d_swap_recv_buf : nullptr, recv_bytes,
                                 sw.dst_rank, 2500 + s_idx);
            if (n_recv_back > 0) {
              dist_scatter_add_force_kernel<<<(n_recv_back + 255) / 256, 256, 0, stream>>>(
                  n_recv_back, d_swap_recv_buf, d_swap_send_idx + sw.gpu_idx_offset, d_f);
            }
          } else {
            if (n_send_back > 0) {
              GMD_DIST_CUDA_TRY(cudaMemcpyAsync(h_pin_send_buf, src_f_dev, send_bytes,
                                                cudaMemcpyDeviceToHost, stream));
            }
            GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
            comm->sendrecv_fixed(n_send_back > 0 ? h_pin_send_buf : nullptr, send_bytes,
                                 sw.src_rank, n_recv_back > 0 ? h_pin_recv_buf : nullptr,
                                 recv_bytes, sw.dst_rank, 2500 + s_idx);
            if (n_recv_back > 0) {
              GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_swap_recv_buf, h_pin_recv_buf, recv_bytes,
                                                cudaMemcpyHostToDevice, stream));
              dist_scatter_add_force_kernel<<<(n_recv_back + 255) / 256, 256, 0, stream>>>(
                  n_recv_back, d_swap_recv_buf, d_swap_send_idx + sw.gpu_idx_offset, d_f);
            }
          }
        }
      }
    } else
#endif
    {
      // OpenMP CPU local nonbonded CSR evaluation
      std::fill(h_f_loc.begin(), h_f_loc.begin() + static_cast<size_t>(nlocal) * 3, 0.0);
      if (enable_nonbonded && nlocal > 0) {
        const double rcut2 = nb_rcut * nb_rcut;
        const double inv_rc = 1.0 / nb_rcut;
        const double inv_rc2 = inv_rc * inv_rc;
        const double erfc_arc = (coul_method == GMD_COUL_PME) ? 0.0 : std::erfc(coul_alpha * nb_rcut);
        const double a_rc = (coul_method == GMD_COUL_PME) ? 0.0 : (erfc_arc * inv_rc);
        const double b_rc =
            (coul_method == GMD_COUL_PME)
                ? 0.0
                : (erfc_arc * inv_rc2 + gmd::kTwoOverSqrtPi * coul_alpha *
                                            std::exp(-coul_alpha * coul_alpha * rcut2) * inv_rc);

        double pe_omp = 0.0;
        double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;

        #pragma omp parallel for num_threads(num_threads) \
            reduction(+ : pe_omp, v0, v1, v2, v3, v4, v5) schedule(static)
        for (int32_t i = 0; i < nlocal; ++i) {
          const int32_t gi = h_tag_all[i] - 1;
          const double xi = h_x_all[3 * i + 0], yi = h_x_all[3 * i + 1], zi = h_x_all[3 * i + 2];
          const double qi = h_q[gi];
          const int32_t ex_beg = excl_row_ptr.empty() ? 0 : excl_row_ptr[gi];
          const int32_t ex_end = excl_row_ptr.empty() ? 0 : excl_row_ptr[gi + 1];
          double fix = 0.0, fiy = 0.0, fiz = 0.0;

          for (int32_t e = cpu_row_ptr[i]; e < cpu_row_ptr[i + 1]; ++e) {
            const int32_t j = cpu_col_idx[e];
            const int32_t gj = h_tag_all[j] - 1;
            const double dx = h_x_all[3 * j + 0] - xi;
            const double dy = h_x_all[3 * j + 1] - yi;
            const double dz = h_x_all[3 * j + 2] - zi;
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= rcut2 || r2 <= 1e-24) continue;

            if (ex_end > ex_beg) {
              const bool nearest =
                  (!pbc[0] || std::fabs(dx) <= 0.5 * box[0] + 1e-6) &&
                  (!pbc[1] || std::fabs(dy) <= 0.5 * box[1] + 1e-6) &&
                  (!pbc[2] || std::fabs(dz) <= 0.5 * box[2] + 1e-6);
              if (nearest && std::binary_search(excl_col_idx.begin() + ex_beg,
                                                excl_col_idx.begin() + ex_end, gj)) {
                continue;
              }
            }

            const double r = std::sqrt(r2);
            const double inv_r = 1.0 / r;
            const double inv_r2 = inv_r * inv_r;

            double sig = 0.0, eps = 0.0;
            if (n_lj_types > 0) {
              const int32_t ti = h_atom_lj_type[gi], tj = h_atom_lj_type[gj];
              sig = h_lj_sig_tab[ti * n_lj_types + tj];
              eps = h_lj_eps_tab[ti * n_lj_types + tj];
            } else if (comb_rule == GMD_COMB_RULE_GEOMETRIC) {
              sig = std::sqrt(h_sigma[gi] * h_sigma[gj]);
              eps = std::sqrt(h_epsilon[gi] * h_epsilon[gj]);
            } else {
              sig = 0.5 * (h_sigma[gi] + h_sigma[gj]);
              eps = std::sqrt(h_epsilon[gi] * h_epsilon[gj]);
            }

            double e_ij = 0.0, f_over_r = 0.0;
            if (eps > 0.0 && sig > 0.0) {
              const double sr2 = (sig * sig) * inv_r2;
              const double sr6 = sr2 * sr2 * sr2;
              const double sr12 = sr6 * sr6;
              const double src2 = (sig * sig) * inv_rc2;
              const double src6 = src2 * src2 * src2;
              const double src12 = src6 * src6;
              if (disp_lrc != 0) {
                e_ij += 4.0 * eps * (sr12 - sr6 - src12 + src6);
                f_over_r += 24.0 * eps * (2.0 * sr12 - sr6) * inv_r2;
              } else {
                const double u_rc = 4.0 * eps * (src12 - src6);
                const double du_rc = -24.0 * eps * (2.0 * src12 - src6) * inv_rc;
                e_ij += 4.0 * eps * (sr12 - sr6) - u_rc - (r - nb_rcut) * du_rc;
                f_over_r += (24.0 * eps * (2.0 * sr12 - sr6) * inv_r + du_rc) * inv_r;
              }
            }

            const double qq = gmd::kCoulombEvAng * qi * h_q[gj];
            if (qq != 0.0) {
              const double erfc_ar = std::erfc(coul_alpha * r);
              const double exp_ar2 = std::exp(-coul_alpha * coul_alpha * r2);
              if (coul_method == GMD_COUL_PME) {
                e_ij += qq * erfc_ar * inv_r;
                f_over_r += qq * (erfc_ar * inv_r2 +
                                  gmd::kTwoOverSqrtPi * coul_alpha * exp_ar2 * inv_r) *
                            inv_r;
              } else {
                e_ij += qq * (erfc_ar * inv_r - a_rc + B_rc_term(b_rc, r, nb_rcut));
                f_over_r += qq * ((erfc_ar * inv_r2 +
                                   gmd::kTwoOverSqrtPi * coul_alpha * exp_ar2 * inv_r) -
                                  b_rc) *
                            inv_r;
              }
            }

            fix -= f_over_r * dx;
            fiy -= f_over_r * dy;
            fiz -= f_over_r * dz;
            if (need_e) pe_omp += 0.5 * e_ij;
            if (need_v) {
              v0 += 0.5 * dx * (f_over_r * dx);
              v1 += 0.5 * dy * (f_over_r * dy);
              v2 += 0.5 * dz * (f_over_r * dz);
              v3 += 0.5 * dx * (f_over_r * dy);
              v4 += 0.5 * dx * (f_over_r * dz);
              v5 += 0.5 * dy * (f_over_r * dz);
            }
          }
          h_f_loc[3 * i + 0] = fix;
          h_f_loc[3 * i + 1] = fiy;
          h_f_loc[3 * i + 2] = fiz;
        }
        pe_local += pe_omp;
        vir_local[0] += v0;
        vir_local[1] += v1;
        vir_local[2] += v2;
        vir_local[3] += v3;
        vir_local[4] += v4;
        vir_local[5] += v5;
      }
    }

    // Host-side bonded / PME offload (and CPU-only MLIP reverse folding fallback when `!use_cuda`)
    const bool need_host_bonded_or_pme =
        has_bonded || (enable_nonbonded && coul_method == GMD_COUL_PME);
    const bool need_cpu_mlip_reverse = (!use_cuda && has_mlip_models);
    if (need_cpu_mlip_reverse || need_host_bonded_or_pme) {
#ifdef GMD_HAS_CUDA
      if (use_cuda && nall > 0) {
        GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
        GMD_DIST_CUDA_TRY(cudaMemcpyAsync(h_x_all.data(), d_x,
                                          static_cast<size_t>(nall) * 3 * sizeof(double),
                                          cudaMemcpyDeviceToHost, stream));
        GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
      }
#endif
      std::fill(h_df_all.begin(), h_df_all.begin() + static_cast<size_t>(nlocal) * 3, 0.0);

      if (need_cpu_mlip_reverse) {
        for (int s_idx = static_cast<int>(swaps.size()) - 1; s_idx >= 0; --s_idx) {
          auto& sw = swaps[s_idx];
          const size_t n_send_back = static_cast<size_t>(sw.recv_count);
          const size_t n_recv_back = sw.send_indices.size();
          const double* send_ptr =
              (n_send_back > 0) ? (h_df_all.data() + 3 * sw.recv_start) : nullptr;
          double* recv_ptr = (n_recv_back > 0) ? sw.recv_force_buf.data() : nullptr;

          comm->sendrecv_fixed(send_ptr, n_send_back * 3 * sizeof(double), sw.src_rank,
                               recv_ptr, n_recv_back * 3 * sizeof(double), sw.dst_rank,
                               2500 + s_idx);

          for (size_t k = 0; k < n_recv_back; ++k) {
            const int32_t dst_slot = sw.send_indices[k];
            h_df_all[3 * dst_slot + 0] += sw.recv_force_buf[3 * k + 0];
            h_df_all[3 * dst_slot + 1] += sw.recv_force_buf[3 * k + 1];
            h_df_all[3 * dst_slot + 2] += sw.recv_force_buf[3 * k + 2];
          }
        }
      }

      if (has_bonded) {
        evaluate_local_bonded(need_e, need_v, h_df_all.data(), pe_local, vir_local);
      }

      // Optional reciprocal-space PME evaluation via dedicated PME rank 0 offload
      if (enable_nonbonded && coul_method == GMD_COUL_PME) {
        evaluate_pme_reciprocal_offload(need_e, need_v, h_df_all.data(), pe_local, vir_local);
      }

      if (nlocal > 0) {
#ifdef GMD_HAS_CUDA
        if (use_cuda) {
          const int32_t n3 = nlocal * 3;
          GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_halo_df, h_df_all.data(),
                                            static_cast<size_t>(n3) * sizeof(double),
                                            cudaMemcpyHostToDevice, stream));
          GMD_DIST_CUDA_TRY(gmd::compiled_loops::launch_add_halo_forces(
              nlocal, d_halo_df, d_f, stream));
          GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
        } else
#endif
        {
          for (int32_t k = 0; k < 3 * nlocal; ++k) h_f_loc[k] += h_df_all[k];
        }
      }
    }

    // Add analytical isotropic long-range dispersion LRC once on rank 0 before global Allreduce
    if (enable_nonbonded && disp_lrc != 0 && comm->rank() == 0 && (need_e || need_v)) {
      const double vol = box[0] * box[1] * box[2];
      if (vol > 0.0) {
        if (need_e) pe_local += lrc_pe_coeff / vol;
        if (need_v) {
          const double w_diag = lrc_vir_coeff / vol;
          vir_local[0] += w_diag;
          vir_local[1] += w_diag;
          vir_local[2] += w_diag;
        }
      }
    }

    if (need_e || need_v) {
      double send7[7] = {pe_local,     vir_local[0], vir_local[1], vir_local[2],
                         vir_local[3], vir_local[4], vir_local[5]};
      double recv7[7] = {};
      comm->allreduce_sum_f64(send7, recv7, 7);
      if (out_pe && need_e) *out_pe = recv7[0];
      if (out_vir6 && need_v) {
        for (int c = 0; c < 6; ++c) out_vir6[c] = recv7[1 + c];
      }
    }
  }

  static double B_rc_term(double b_rc, double r, double rcut) {
    return b_rc * (r - rcut);
  }

  void evaluate_pme_reciprocal_offload(bool need_e,
                                       bool need_v,
                                       double* accum_df_local,
                                       double& pe_local,
                                       double vir_local[6]) {
    // Gather `(global_idx, x, y, z)` to all/root, evaluate reciprocal PME on rank 0, broadcast forces
    struct IdXyz {
      int32_t g;
      int32_t pad;
      double x[3];
    };
    std::vector<IdXyz> my_pts(nlocal);
    for (int32_t i = 0; i < nlocal; ++i) {
      my_pts[i].g = owned[i].global_idx;
      my_pts[i].pad = 0;
      my_pts[i].x[0] = h_x_all[3 * i + 0];
      my_pts[i].x[1] = h_x_all[3 * i + 1];
      my_pts[i].x[2] = h_x_all[3 * i + 2];
    }
    std::vector<uint8_t> raw_all;
    std::vector<size_t> cnts, displs;
    comm->allgatherv_bytes(my_pts.data(), my_pts.size() * sizeof(IdXyz), raw_all, cnts, displs);

    std::vector<double> pme_f_global(static_cast<size_t>(n_total) * 3, 0.0);
    if (comm->rank() == 0) {
      std::vector<double> gx(static_cast<size_t>(n_total) * 3, 0.0);
      const size_t n_pts = raw_all.size() / sizeof(IdXyz);
      const auto* pts = reinterpret_cast<const IdXyz*>(raw_all.data());
      for (size_t k = 0; k < n_pts; ++k) {
        const int32_t g = pts[k].g;
        gx[3 * g + 0] = pts[k].x[0];
        gx[3 * g + 1] = pts[k].x[1];
        gx[3 * g + 2] = pts[k].x[2];
      }

#ifdef GMD_HAS_CUDA
      if (use_cuda && root_pme_gpu) {
        GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
        double* d_px = nullptr;
        double* d_pf = nullptr;
        double* d_pq = nullptr;
        int32_t* d_pexcl = nullptr;
        double* d_pe_pme = nullptr;
        double* d_vir_pme = nullptr;
        const int32_t n_ex_pairs = static_cast<int32_t>(pme_excl_pairs.size() / 2);
        GMD_DIST_CUDA_TRY(cudaMalloc(&d_px, gx.size() * sizeof(double)));
        GMD_DIST_CUDA_TRY(cudaMalloc(&d_pf, gx.size() * sizeof(double)));
        GMD_DIST_CUDA_TRY(cudaMalloc(&d_pq, h_q.size() * sizeof(double)));
        if (n_ex_pairs > 0) {
          GMD_DIST_CUDA_TRY(cudaMalloc(&d_pexcl, pme_excl_pairs.size() * sizeof(int32_t)));
        }
        GMD_DIST_CUDA_TRY(cudaMalloc(&d_pe_pme, sizeof(double)));
        GMD_DIST_CUDA_TRY(cudaMalloc(&d_vir_pme, 6 * sizeof(double)));
        try {
          GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_px, gx.data(), gx.size() * sizeof(double),
                                            cudaMemcpyHostToDevice, stream));
          GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_pq, h_q.data(), h_q.size() * sizeof(double),
                                            cudaMemcpyHostToDevice, stream));
          if (n_ex_pairs > 0) {
            GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_pexcl, pme_excl_pairs.data(),
                                              pme_excl_pairs.size() * sizeof(int32_t),
                                              cudaMemcpyHostToDevice, stream));
          }
          GMD_DIST_CUDA_TRY(cudaMemsetAsync(d_pf, 0, gx.size() * sizeof(double), stream));
          GMD_DIST_CUDA_TRY(cudaMemsetAsync(d_pe_pme, 0, sizeof(double), stream));
          GMD_DIST_CUDA_TRY(cudaMemsetAsync(d_vir_pme, 0, 6 * sizeof(double), stream));

          double h_const_pe = 0.0, h_const_vir6[6] = {};
          root_pme_gpu->eval_reciprocal(n_total, lo, box, pbc, d_px, d_pq,
                                        n_ex_pairs, d_pexcl, d_pf,
                                        need_e ? d_pe_pme : nullptr,
                                        need_v ? d_vir_pme : nullptr,
                                        h_const_pe, h_const_vir6, stream);

          GMD_DIST_CUDA_TRY(cudaMemcpyAsync(pme_f_global.data(), d_pf,
                                            pme_f_global.size() * sizeof(double),
                                            cudaMemcpyDeviceToHost, stream));
          double h_pe_r = 0.0, h_vir_r[6] = {};
          if (need_e) {
            GMD_DIST_CUDA_TRY(cudaMemcpyAsync(&h_pe_r, d_pe_pme, sizeof(double),
                                              cudaMemcpyDeviceToHost, stream));
          }
          if (need_v) {
            GMD_DIST_CUDA_TRY(cudaMemcpyAsync(h_vir_r, d_vir_pme, 6 * sizeof(double),
                                              cudaMemcpyDeviceToHost, stream));
          }
          GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
          if (need_e) pe_local += h_pe_r + h_const_pe;
          if (need_v) {
            for (int c = 0; c < 6; ++c) vir_local[c] += h_vir_r[c] + h_const_vir6[c];
          }
          cudaFree(d_px);
          cudaFree(d_pf);
          cudaFree(d_pq);
          if (d_pexcl) cudaFree(d_pexcl);
          cudaFree(d_pe_pme);
          cudaFree(d_vir_pme);
        } catch (...) {
          cudaFree(d_px);
          cudaFree(d_pf);
          cudaFree(d_pq);
          if (d_pexcl) cudaFree(d_pexcl);
          cudaFree(d_pe_pme);
          cudaFree(d_vir_pme);
          throw;
        }
      } else
#endif
      {
        // CPU exact reciprocal-space Ewald summation on rank 0
        gmd::CpuEngine tmp_cpu;
        tmp_cpu.n_atoms = n_total;
        for (int a = 0; a < 3; ++a) {
          tmp_cpu.lo[a] = lo[a];
          tmp_cpu.box[a] = box[a];
          tmp_cpu.pbc[a] = pbc[a];
        }
        tmp_cpu.sync_cell();
        tmp_cpu.nb_rcut = nb_rcut;
        tmp_cpu.coul_alpha = coul_alpha;
        tmp_cpu.q = h_q;
        tmp_cpu.x = gx;
        tmp_cpu.excl_pairs = pme_excl_pairs;
        tmp_cpu.num_threads = std::max(1, num_threads);
        tmp_cpu.tls_f.assign(tmp_cpu.num_threads,
                             std::vector<double>(static_cast<size_t>(n_total) * 3, 0.0));
        double e_rec = 0.0, v_rec[6] = {};
        tmp_cpu.evaluate_cpu_ewald_reciprocal(e_rec, v_rec, need_v);
        for (int t = 0; t < tmp_cpu.num_threads; ++t) {
          for (size_t idx = 0; idx < pme_f_global.size(); ++idx) {
            pme_f_global[idx] += tmp_cpu.tls_f[t][idx];
          }
        }
        if (need_e) pe_local += e_rec;
        if (need_v) {
          for (int c = 0; c < 6; ++c) vir_local[c] += v_rec[c];
        }
      }
    }

    comm->bcast_raw(pme_f_global.data(), pme_f_global.size() * sizeof(double), /*root=*/0);
    for (int32_t i = 0; i < nlocal; ++i) {
      const int32_t g = owned[i].global_idx;
      accum_df_local[3 * i + 0] += pme_f_global[3 * g + 0];
      accum_df_local[3 * i + 1] += pme_f_global[3 * g + 1];
      accum_df_local[3 * i + 2] += pme_f_global[3 * g + 2];
    }
  }

  void compute_global_ke_tensor6(double ke6_glob[6]) {
    double ke6_loc[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
#ifdef GMD_HAS_CUDA
    if (use_cuda) {
      if (nlocal > 0) {
        GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
        GMD_DIST_CUDA_TRY(cudaMemsetAsync(d_ke, 0, 6 * sizeof(double), stream));
        GMD_DIST_CUDA_TRY(gmd::compiled_loops::launch_kinetic_tensor6(
            nlocal, gmd::kMvv2e, d_mass, d_v, d_ke, stream));
        GMD_DIST_CUDA_TRY(cudaMemcpyAsync(h_ke, d_ke, 6 * sizeof(double),
                                          cudaMemcpyDeviceToHost, stream));
        GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
        for (int c = 0; c < 6; ++c) ke6_loc[c] = h_ke[c];
      }
    } else
#endif
    {
      double k0 = 0.0, k1 = 0.0, k2 = 0.0, k3 = 0.0, k4 = 0.0, k5 = 0.0;
      #pragma omp parallel for num_threads(num_threads) reduction(+ : k0, k1, k2, k3, k4, k5) schedule(static)
      for (int32_t i = 0; i < nlocal; ++i) {
        const double m = gmd::kMvv2e * owned[i].mass;
        if (m <= 0.0) continue;
        const double vx = h_v_loc[3 * i + 0], vy = h_v_loc[3 * i + 1], vz = h_v_loc[3 * i + 2];
        k0 += m * vx * vx;
        k1 += m * vy * vy;
        k2 += m * vz * vz;
        k3 += m * vx * vy;
        k4 += m * vx * vz;
        k5 += m * vy * vz;
      }
      ke6_loc[0] = k0;
      ke6_loc[1] = k1;
      ke6_loc[2] = k2;
      ke6_loc[3] = k3;
      ke6_loc[4] = k4;
      ke6_loc[5] = k5;
    }
    comm->allreduce_sum_f64(ke6_loc, ke6_glob, 6);
  }

  double compute_global_ke() {
    double ke_loc = 0.0;
#ifdef GMD_HAS_CUDA
    if (use_cuda) {
      if (nlocal > 0) {
        GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
        GMD_DIST_CUDA_TRY(cudaMemsetAsync(d_ke, 0, sizeof(double), stream));
        GMD_DIST_CUDA_TRY(gmd::compiled_loops::launch_kinetic_energy(
            nlocal, gmd::kMvv2e, d_mass, d_v, d_ke, stream));
        GMD_DIST_CUDA_TRY(cudaMemcpyAsync(h_ke, d_ke, sizeof(double),
                                          cudaMemcpyDeviceToHost, stream));
        GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
        ke_loc = *h_ke;
      }
    } else
#endif
    {
      #pragma omp parallel for num_threads(num_threads) reduction(+ : ke_loc) schedule(static)
      for (int32_t i = 0; i < nlocal; ++i) {
        const double vx = h_v_loc[3 * i + 0], vy = h_v_loc[3 * i + 1], vz = h_v_loc[3 * i + 2];
        ke_loc += 0.5 * gmd::kMvv2e * owned[i].mass * (vx * vx + vy * vy + vz * vz);
      }
    }
    double ke_glob = 0.0;
    comm->allreduce_sum_f64(&ke_loc, &ke_glob, 1);
    return ke_glob;
  }

  void gather_global_array(int mode_xvf, double* out_3n) {
    // mode_xvf: 0 = positions, 1 = velocities, 2 = forces
    struct IdVec3 {
      int32_t g;
      int32_t pad;
      double v[3];
    };
    std::vector<IdVec3> my_items(nlocal);
#ifdef GMD_HAS_CUDA
    if (use_cuda && nlocal > 0) {
      GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
      const double* src_d = (mode_xvf == 0) ? d_x : ((mode_xvf == 1) ? d_v : d_f);
      std::vector<double> tmp(static_cast<size_t>(nlocal) * 3);
      GMD_DIST_CUDA_TRY(cudaMemcpyAsync(tmp.data(), src_d, tmp.size() * sizeof(double),
                                        cudaMemcpyDeviceToHost, stream));
      GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
      for (int32_t i = 0; i < nlocal; ++i) {
        my_items[i].g = owned[i].global_idx;
        my_items[i].pad = 0;
        my_items[i].v[0] = tmp[3 * i + 0];
        my_items[i].v[1] = tmp[3 * i + 1];
        my_items[i].v[2] = tmp[3 * i + 2];
      }
    } else
#endif
    {
      const auto& src_h = (mode_xvf == 0) ? h_x_all : ((mode_xvf == 1) ? h_v_loc : h_f_loc);
      for (int32_t i = 0; i < nlocal; ++i) {
        my_items[i].g = owned[i].global_idx;
        my_items[i].pad = 0;
        my_items[i].v[0] = src_h[3 * i + 0];
        my_items[i].v[1] = src_h[3 * i + 1];
        my_items[i].v[2] = src_h[3 * i + 2];
      }
    }

    std::vector<uint8_t> raw_all;
    std::vector<size_t> cnts, displs;
    comm->allgatherv_bytes(my_items.data(), my_items.size() * sizeof(IdVec3),
                           raw_all, cnts, displs);

    std::memset(out_3n, 0, static_cast<size_t>(n_total) * 3 * sizeof(double));
    const size_t n_got = raw_all.size() / sizeof(IdVec3);
    const auto* arr = reinterpret_cast<const IdVec3*>(raw_all.data());
    for (size_t k = 0; k < n_got; ++k) {
      const int32_t g = arr[k].g;
      if (g >= 0 && g < n_total) {
        out_3n[3 * g + 0] = arr[k].v[0];
        out_3n[3 * g + 1] = arr[k].v[1];
        out_3n[3 * g + 2] = arr[k].v[2];
      }
    }
  }

  void init_maxwell_boltzmann_distributed(double temp_k, uint64_t seed) {
    if (temp_k <= 0.0) {
      for (int32_t i = 0; i < nlocal; ++i) {
        owned[i].v[0] = owned[i].v[1] = owned[i].v[2] = 0.0;
        h_v_loc[3 * i + 0] = h_v_loc[3 * i + 1] = h_v_loc[3 * i + 2] = 0.0;
      }
#ifdef GMD_HAS_CUDA
      if (use_cuda && nlocal > 0) {
        GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
        GMD_DIST_CUDA_TRY(cudaMemsetAsync(d_v, 0,
                                          static_cast<size_t>(nlocal) * 3 * sizeof(double), stream));
        GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
      }
#endif
      return;
    }

    // Draw identical global velocity vector on all ranks (seeded deterministically) so COM
    // drift removal and exact temperature scaling match single-node execution bit-for-bit!
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    std::vector<double> gv(static_cast<size_t>(n_total) * 3, 0.0);
    double px = 0.0, py = 0.0, pz = 0.0, m_sum = 0.0;
    for (int32_t g = 0; g < n_total; ++g) {
      const double m = h_global_mass[g];
      if (m <= 0.0) continue;
      const double sd = std::sqrt(gmd::kBoltzEv * temp_k / (gmd::kMvv2e * m));
      gv[3 * g + 0] = sd * norm(rng);
      gv[3 * g + 1] = sd * norm(rng);
      gv[3 * g + 2] = sd * norm(rng);
      px += m * gv[3 * g + 0];
      py += m * gv[3 * g + 1];
      pz += m * gv[3 * g + 2];
      m_sum += m;
    }
    if (n_real_total > 1 && m_sum > 0.0) {
      for (int32_t g = 0; g < n_total; ++g) {
        if (h_global_mass[g] <= 0.0) continue;
        gv[3 * g + 0] -= px / m_sum;
        gv[3 * g + 1] -= py / m_sum;
        gv[3 * g + 2] -= pz / m_sum;
      }
    }
    double ke = 0.0;
    for (int32_t g = 0; g < n_total; ++g) {
      const double m = h_global_mass[g];
      if (m <= 0.0) continue;
      ke += 0.5 * gmd::kMvv2e * m *
            (gv[3 * g + 0] * gv[3 * g + 0] + gv[3 * g + 1] * gv[3 * g + 1] +
             gv[3 * g + 2] * gv[3 * g + 2]);
    }
    const int64_t ndof = std::max<int64_t>(1, 3LL * n_real_total - (n_real_total > 1 ? 3LL : 0LL));
    const double t_now = 2.0 * ke / (static_cast<double>(ndof) * gmd::kBoltzEv);
    if (t_now > 0.0) {
      const double sc = std::sqrt(temp_k / t_now);
      for (double& val : gv) val *= sc;
    }

    for (int32_t i = 0; i < nlocal; ++i) {
      const int32_t g = owned[i].global_idx;
      for (int a = 0; a < 3; ++a) {
        owned[i].v[a] = gv[3 * g + a];
        h_v_loc[3 * i + a] = gv[3 * g + a];
      }
    }
#ifdef GMD_HAS_CUDA
    if (use_cuda && nlocal > 0) {
      GMD_DIST_CUDA_TRY(cudaSetDevice(device_id));
      GMD_DIST_CUDA_TRY(cudaMemcpyAsync(d_v, h_v_loc.data(),
                                        static_cast<size_t>(nlocal) * 3 * sizeof(double),
                                        cudaMemcpyHostToDevice, stream));
      GMD_DIST_CUDA_TRY(cudaStreamSynchronize(stream));
    }
#endif
  }
};

// ============================================================================
// Public C ABI: `gmd_dist_dd_*`
// ============================================================================
extern "C" {

int32_t gmd_dist_dd_create(const gmd_system_desc_t* sys,
                           const gmd_potential_desc_t* pot,
                           gmd_comm_handle_t comm_h,
                           const gmd_dist_dd_desc_t* desc,
                           gmd_dist_dd_handle_t* out_handle) {
  if (!out_handle) {
    g_dist_dd_last_error = "out_handle is null";
    return 1;
  }
  *out_handle = nullptr;
  if (!sys || !pot || sys->n_atoms <= 0) {
    g_dist_dd_last_error = "Invalid system/potential descriptor for DistDD";
    return 1;
  }

  try {
    // Ownership and periodic halo shifts use the diagonal box lengths.
    if (gmd::GmdBox::make(sys->lo, sys->box, sys->tilt, sys->pbc).is_triclinic) {
      throw std::runtime_error(
          "Spatial domain decomposition requires an orthorhombic cell. "
          "Use the single-system engine for triclinic cells.");
    }
    auto eng = std::make_unique<gmd_dist_dd_t>();
    if (comm_h && comm_h->impl) {
      eng->comm = comm_h->impl;
    } else {
      eng->comm = gmd::CommBackend::create_loopback();
    }

    gmd::validate_dd_potential(*pot);
    std::string req_be = (desc && desc->backend && desc->backend[0])
                             ? gmd::fmt_detail::to_lower(desc->backend)
                             : "auto";
#ifdef GMD_HAS_CUDA
    int n_cuda_devs = 0;
    const cudaError_t cerr = cudaGetDeviceCount(&n_cuda_devs);
    if (cerr != cudaSuccess) n_cuda_devs = 0;

    if (req_be == "auto") {
      eng->use_cuda = (n_cuda_devs > 0);
    } else if (req_be == "cuda" || req_be == "gpu") {
      if (n_cuda_devs <= 0) {
        throw std::runtime_error("Requested CUDA backend for DistDD, but no CUDA GPU is visible");
      }
      eng->use_cuda = true;
    } else if (req_be == "cpu" || req_be == "openmp") {
      if (pot->n_models > 0) {
        throw std::runtime_error(
            "Compiled CUDA MLIP .so bundles require backend='cuda' (or 'auto' on GPU nodes)");
      }
      eng->use_cuda = false;
    } else {
      throw std::runtime_error("Unknown DistDD backend: " + req_be);
    }

    eng->num_threads =
        (desc && desc->num_threads > 0) ? desc->num_threads : std::max(1, omp_get_max_threads());
    if (eng->use_cuda) {
      eng->device_id = (desc && desc->device_id >= 0)
                           ? (desc->device_id % n_cuda_devs)
                           : (eng->comm->local_rank() % n_cuda_devs);
      GMD_DIST_CUDA_TRY(cudaSetDevice(eng->device_id));
      GMD_DIST_CUDA_TRY(cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking));
      eng->use_gpu_direct_mpi = eng->comm->cuda_aware_mpi();
    }
#else
    if (req_be == "cuda" || req_be == "gpu") {
      throw std::runtime_error(
          "CUDA backend was not enabled in this CPU-only build of libgmd_core");
    } else if (req_be == "auto" || req_be == "cpu" || req_be == "openmp") {
      if (pot->n_models > 0) {
        throw std::runtime_error(
            "CUDA backend was not enabled in this CPU-only build of libgmd_core");
      }
      eng->use_cuda = false;
    } else {
      throw std::runtime_error("Unknown DistDD backend: " + req_be);
    }
    eng->num_threads =
        (desc && desc->num_threads > 0) ? desc->num_threads : std::max(1, omp_get_max_threads());
#endif

    eng->n_total = sys->n_atoms;
    eng->n_species = sys->n_species;
    eng->species_names.resize(sys->n_species);
    for (int32_t s = 0; s < sys->n_species; ++s) {
      eng->species_names[s] = sys->species_names[s] ? sys->species_names[s] : "";
    }
    eng->h_atom_species.assign(sys->atom_species, sys->atom_species + sys->n_atoms);
    eng->h_global_mass.assign(sys->masses, sys->masses + sys->n_atoms);
    eng->n_real_total = 0;
    for (double m : eng->h_global_mass) {
      if (m > 0.0) ++eng->n_real_total;
    }
    eng->h_atom_ids.resize(sys->n_atoms);
    for (int32_t i = 0; i < sys->n_atoms; ++i) {
      eng->h_atom_ids[i] = sys->atom_ids ? sys->atom_ids[i] : (i + 1);
    }
    for (int a = 0; a < 3; ++a) {
      eng->lo[a] = sys->lo[a];
      eng->box[a] = sys->box[a];
      eng->pbc[a] = sys->pbc[a] ? 1 : 0;
    }
    eng->skin = (pot->skin_ang >= 0.0) ? pot->skin_ang : 1.0;
    eng->halo_layers = (desc && desc->halo_layers > 0) ? desc->halo_layers : 1;
    eng->h_map.assign(eng->n_total + 1, -1);

    // 3D processor grid & neighbor topology
    const int32_t* req_grid = desc ? desc->grid : nullptr;
    choose_3d_brick_grid(eng->comm->size(), eng->box, eng->pbc, req_grid, eng->grid);
    const int32_t rk = eng->comm->rank();
    eng->coords[0] = rk / (eng->grid[1] * eng->grid[2]);
    eng->coords[1] = (rk / eng->grid[2]) % eng->grid[1];
    eng->coords[2] = rk % eng->grid[2];
    for (int d = 0; d < 3; ++d) {
      int32_t c_lo[3] = {eng->coords[0], eng->coords[1], eng->coords[2]};
      int32_t c_hi[3] = {eng->coords[0], eng->coords[1], eng->coords[2]};
      c_lo[d] = (eng->coords[d] - 1 + eng->grid[d]) % eng->grid[d];
      c_hi[d] = (eng->coords[d] + 1) % eng->grid[d];
      eng->neigh_lo[d] = eng->rank_of(c_lo[0], c_lo[1], c_lo[2]);
      eng->neigh_hi[d] = eng->rank_of(c_hi[0], c_hi[1], c_hi[2]);
    }

    // Load compiled GQC MLIP `.so` models on rank GPU
    double max_rcut = 0.0;
#ifdef GMD_HAS_CUDA
    if (pot->n_models > 0 && pot->models) {
      eng->has_mlip_models = true;
      eng->models.resize(pot->n_models);
      for (int32_t m_idx = 0; m_idx < pot->n_models; ++m_idx) {
        auto& mb = eng->models[m_idx];
        const char* so_p = pot->models[m_idx].so_path;
        if (!so_p || !so_p[0]) throw std::runtime_error("Empty model so_path in DistDD");
        mb.dl = dlopen(so_p, RTLD_NOW | RTLD_LOCAL);
        if (!mb.dl) {
          throw std::runtime_error(std::string("dlopen(") + so_p + ") failed: " + dlerror());
        }
        auto get_info =
            reinterpret_cast<gqc_mlip_cuda_get_info_fn>(dlsym(mb.dl, "gqc_mlip_cuda_get_info"));
        auto create_fn =
            reinterpret_cast<gqc_mlip_cuda_create_fn>(dlsym(mb.dl, "gqc_mlip_cuda_create"));
        mb.destroy_fn =
            reinterpret_cast<gqc_mlip_cuda_destroy_fn>(dlsym(mb.dl, "gqc_mlip_cuda_destroy"));
        mb.eval_dev = reinterpret_cast<gqc_mlip_cuda_eval_device_fn>(
            dlsym(mb.dl, "gqc_mlip_cuda_eval_device"));
        mb.last_err =
            reinterpret_cast<gqc_mlip_cuda_last_error_fn>(dlsym(mb.dl, "gqc_mlip_cuda_last_error"));
        if (!get_info || !create_fn || !mb.destroy_fn || !mb.eval_dev) {
          throw std::runtime_error(std::string("Missing gqc_mlip_cuda symbols in ") + so_p);
        }
        mb.info = get_info();
        if (!mb.info) throw std::runtime_error("Null model_info in " + std::string(so_p));
        max_rcut = std::max(max_rcut, mb.info->rcut_angstrom);

        mb.sys_to_model.assign(eng->n_species, -1);
        for (int32_t s = 0; s < eng->n_species; ++s) {
          for (int32_t mt = 0; mt < mb.info->n_types; ++mt) {
            if (eng->species_names[s] == mb.info->type_names[mt]) {
              mb.sys_to_model[s] = mt;
              break;
            }
          }
          if (mb.sys_to_model[s] < 0 && s < mb.info->n_types) mb.sys_to_model[s] = s;
          if (mb.sys_to_model[s] < 0) {
            throw std::runtime_error("Species '" + eng->species_names[s] +
                                     "' not supported by compiled model " + so_p);
          }
        }

        std::string wpath =
            (pot->models[m_idx].weights_path && pot->models[m_idx].weights_path[0])
                ? pot->models[m_idx].weights_path
                : "";
        if (wpath.empty()) {
          std::string sp(so_p);
          if (sp.size() > 3 && sp.substr(sp.size() - 3) == ".so") {
            std::string cand = sp.substr(0, sp.size() - 3) + ".weights.bin";
            std::ifstream ifs(cand, std::ios::binary);
            if (ifs.good()) wpath = cand;
          }
        }

        GMD_DIST_CUDA_TRY(cudaSetDevice(eng->device_id));
        if (create_fn(wpath.empty() ? nullptr : wpath.c_str(), &mb.handle) != 0 || !mb.handle) {
          const char* em = mb.last_err ? mb.last_err(nullptr) : "create failed";
          throw std::runtime_error(std::string("gqc_mlip_cuda_create failed: ") + (em ? em : ""));
        }
        GMD_DIST_CUDA_TRY(
            cudaMalloc(&mb.d_sys_to_model, static_cast<size_t>(eng->n_species) * sizeof(int32_t)));
        GMD_DIST_CUDA_TRY(cudaMemcpy(mb.d_sys_to_model, mb.sys_to_model.data(),
                                     static_cast<size_t>(eng->n_species) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice));
      }
      eng->single_model_direct_types = (pot->n_models == 1);
    }
#endif

    // Parse optional classical topology & nonbonded terms
    if (pot->topology) {
      const auto& tp = *pot->topology;
      if (tp.n_vsites > 0) {
        throw std::runtime_error(
            "Virtual sites in DistDD should use single-node engine or ReplicaPool; general FF/MLIP supported");
      }
      if (tp.enable_nonbonded && tp.nb_rcut_ang > 0.0) {
        eng->enable_nonbonded = true;
        eng->nb_rcut = tp.nb_rcut_ang;
        eng->coul_alpha = (tp.coul_alpha > 0.0) ? tp.coul_alpha : 0.20;
        eng->comb_rule = tp.comb_rule;
        eng->coul_method = tp.coul_method;
        eng->pme_grid_spacing = (tp.pme_grid_spacing > 0.0) ? tp.pme_grid_spacing : 1.0;
        eng->disp_lrc = tp.disp_lrc;
        max_rcut = std::max(max_rcut, eng->nb_rcut);

        eng->h_q.assign(eng->n_total, 0.0);
        eng->h_sigma.assign(eng->n_total, 0.0);
        eng->h_epsilon.assign(eng->n_total, 0.0);
        if (tp.charges) eng->h_q.assign(tp.charges, tp.charges + eng->n_total);
        if (tp.sigma) eng->h_sigma.assign(tp.sigma, tp.sigma + eng->n_total);
        if (tp.epsilon) eng->h_epsilon.assign(tp.epsilon, tp.epsilon + eng->n_total);

        if (tp.n_lj_types > 0 && tp.atom_lj_types && tp.lj_sigma_table && tp.lj_epsilon_table) {
          eng->n_lj_types = tp.n_lj_types;
          eng->h_atom_lj_type.assign(tp.atom_lj_types, tp.atom_lj_types + eng->n_total);
          const size_t t2 = static_cast<size_t>(tp.n_lj_types) * tp.n_lj_types;
          eng->h_lj_sig_tab.assign(tp.lj_sigma_table, tp.lj_sigma_table + t2);
          eng->h_lj_eps_tab.assign(tp.lj_epsilon_table, tp.lj_epsilon_table + t2);
        }

        // Build global exclusion CSR (sorted 0-based partner IDs per atom)
        std::vector<std::vector<int32_t>> adj(eng->n_total);
        if (tp.n_exclusions > 0 && tp.excl_pairs) {
          eng->pme_excl_pairs.assign(tp.excl_pairs, tp.excl_pairs + 2 * tp.n_exclusions);
          for (int32_t k = 0; k < tp.n_exclusions; ++k) {
            const int32_t a = tp.excl_pairs[2 * k + 0];
            const int32_t b = tp.excl_pairs[2 * k + 1];
            if (a >= 0 && a < eng->n_total && b >= 0 && b < eng->n_total && a != b) {
              adj[a].push_back(b);
              adj[b].push_back(a);
            }
          }
        }
        eng->excl_row_ptr.assign(eng->n_total + 1, 0);
        for (int32_t i = 0; i < eng->n_total; ++i) {
          auto& v = adj[i];
          std::sort(v.begin(), v.end());
          v.erase(std::unique(v.begin(), v.end()), v.end());
          eng->excl_row_ptr[i + 1] = eng->excl_row_ptr[i] + static_cast<int32_t>(v.size());
        }
        eng->excl_col_idx.resize(eng->excl_row_ptr[eng->n_total]);
        for (int32_t i = 0; i < eng->n_total; ++i) {
          if (!adj[i].empty()) {
            std::memcpy(eng->excl_col_idx.data() + eng->excl_row_ptr[i], adj[i].data(),
                        adj[i].size() * sizeof(int32_t));
          }
        }

        // Precompute exact multi-component isotropic LJ dispersion LRC coefficient `lrc_pe_coeff`
        if (eng->disp_lrc != 0) {
          // Group atoms by `(sigma, epsilon)` or `lj_type` so computation is O(T^2)
          double sum_c12 = 0.0, sum_c6 = 0.0;
          if (eng->n_lj_types > 0) {
            std::vector<int64_t> tcnt(eng->n_lj_types, 0);
            for (int32_t i = 0; i < eng->n_total; ++i) ++tcnt[eng->h_atom_lj_type[i]];
            for (int32_t a = 0; a < eng->n_lj_types; ++a) {
              for (int32_t b = 0; b < eng->n_lj_types; ++b) {
                const double nij = static_cast<double>(tcnt[a]) * static_cast<double>(tcnt[b]);
                const double s = eng->h_lj_sig_tab[a * eng->n_lj_types + b];
                const double e = eng->h_lj_eps_tab[a * eng->n_lj_types + b];
                if (s > 0.0 && e > 0.0 && nij > 0.0) {
                  const double s3 = s * s * s;
                  const double s6 = s3 * s3;
                  sum_c6 += nij * e * s6;
                  sum_c12 += nij * e * s6 * s6;
                }
              }
            }
          } else {
            // Group by species
            std::vector<int64_t> scnt(eng->n_species, 0);
            std::vector<double> s_sig(eng->n_species, 0.0), s_eps(eng->n_species, 0.0);
            for (int32_t i = 0; i < eng->n_total; ++i) {
              const int32_t sp = eng->h_atom_species[i];
              ++scnt[sp];
              s_sig[sp] = eng->h_sigma[i];
              s_eps[sp] = eng->h_epsilon[i];
            }
            for (int32_t a = 0; a < eng->n_species; ++a) {
              for (int32_t b = 0; b < eng->n_species; ++b) {
                const double nij = static_cast<double>(scnt[a]) * static_cast<double>(scnt[b]);
                const double s = (eng->comb_rule == GMD_COMB_RULE_GEOMETRIC)
                                     ? std::sqrt(s_sig[a] * s_sig[b])
                                     : (0.5 * (s_sig[a] + s_sig[b]));
                const double e = std::sqrt(s_eps[a] * s_eps[b]);
                if (s > 0.0 && e > 0.0 && nij > 0.0) {
                  const double s3 = s * s * s;
                  const double s6 = s3 * s3;
                  sum_c6 += nij * e * s6;
                  sum_c12 += nij * e * s6 * s6;
                }
              }
            }
          }
          const double rc3 = eng->nb_rcut * eng->nb_rcut * eng->nb_rcut;
          const double rc9 = rc3 * rc3 * rc3;
          eng->lrc_pe_coeff =
              (8.0 * gmd::kPi / 3.0) * (sum_c12 / (3.0 * rc9) - sum_c6 / rc3);
          eng->lrc_vir_coeff =
              (16.0 * gmd::kPi / 9.0) * (2.0 * sum_c12 / (3.0 * rc9) - sum_c6 / rc3);
        }

#ifdef GMD_HAS_CUDA
        if (eng->coul_method == GMD_COUL_PME && eng->use_cuda && eng->comm->rank() == 0) {
          eng->root_pme_gpu = std::make_unique<gmd::GpuPmeState>();
          eng->root_pme_gpu->init(eng->box, eng->nb_rcut, eng->coul_alpha,
                                  eng->pme_grid_spacing, eng->h_q, eng->stream);
        }
#endif
      }

      if (tp.n_bonds > 0 || tp.n_angles > 0 || tp.n_dihedrals > 0 || tp.n_pairs14 > 0) {
        eng->has_bonded = true;
        max_rcut = std::max(max_rcut, 5.5);  // Guarantee bonded partners reside in border halo
        eng->atom_to_bonds.resize(eng->n_total);
        eng->atom_to_angles.resize(eng->n_total);
        eng->atom_to_dihedrals.resize(eng->n_total);
        eng->atom_to_pairs14.resize(eng->n_total);

        if (tp.n_bonds > 0 && tp.bond_atoms && tp.bond_params) {
          eng->bond_atoms.assign(tp.bond_atoms, tp.bond_atoms + 2 * tp.n_bonds);
          eng->bond_params.assign(tp.bond_params, tp.bond_params + 2 * tp.n_bonds);
          for (int32_t b = 0; b < tp.n_bonds; ++b) {
            eng->atom_to_bonds[tp.bond_atoms[2 * b + 0]].push_back(b);
            eng->atom_to_bonds[tp.bond_atoms[2 * b + 1]].push_back(b);
          }
        }
        if (tp.n_angles > 0 && tp.angle_atoms && tp.angle_params) {
          eng->angle_atoms.assign(tp.angle_atoms, tp.angle_atoms + 3 * tp.n_angles);
          eng->angle_params.assign(tp.angle_params, tp.angle_params + 2 * tp.n_angles);
          for (int32_t a = 0; a < tp.n_angles; ++a) {
            eng->atom_to_angles[tp.angle_atoms[3 * a + 0]].push_back(a);
            eng->atom_to_angles[tp.angle_atoms[3 * a + 1]].push_back(a);
            eng->atom_to_angles[tp.angle_atoms[3 * a + 2]].push_back(a);
          }
        }
        if (tp.n_pairs14 > 0 && tp.pairs14_atoms && tp.pairs14_scales) {
          eng->pairs14_atoms.assign(tp.pairs14_atoms, tp.pairs14_atoms + 2 * tp.n_pairs14);
          eng->pairs14_scales.assign(tp.pairs14_scales, tp.pairs14_scales + 2 * tp.n_pairs14);
          for (int32_t p = 0; p < tp.n_pairs14; ++p) {
            eng->atom_to_pairs14[tp.pairs14_atoms[2 * p + 0]].push_back(p);
            eng->atom_to_pairs14[tp.pairs14_atoms[2 * p + 1]].push_back(p);
          }
        }
      }
    }

    eng->base_rcut = max_rcut;
    eng->ghost_rcut = static_cast<double>(eng->halo_layers) * max_rcut;

    // Allocate persistent GPU metadata & scalar reduction buffers
#ifdef GMD_HAS_CUDA
    if (eng->use_cuda) {
      GMD_DIST_CUDA_TRY(cudaSetDevice(eng->device_id));
      GMD_DIST_CUDA_TRY(cudaMalloc(&eng->d_map_array,
                                   static_cast<size_t>(eng->n_total + 1) * sizeof(int32_t)));
      GMD_DIST_CUDA_TRY(cudaMalloc(&eng->d_need_rebuild, sizeof(int32_t)));
      GMD_DIST_CUDA_TRY(cudaMalloc(&eng->d_ke, 6 * sizeof(double)));
      GMD_DIST_CUDA_TRY(cudaMalloc(&eng->d_topo_ev7, 7 * sizeof(double)));
      GMD_DIST_CUDA_TRY(cudaMalloc(&eng->d_fire4, 4 * sizeof(double)));

      GMD_DIST_CUDA_TRY(cudaHostAlloc(&eng->h_need_rebuild, sizeof(int32_t), cudaHostAllocDefault));
      GMD_DIST_CUDA_TRY(cudaHostAlloc(&eng->h_scalar_i32, sizeof(int32_t), cudaHostAllocDefault));
      GMD_DIST_CUDA_TRY(cudaHostAlloc(&eng->h_ke, 6 * sizeof(double), cudaHostAllocDefault));
      GMD_DIST_CUDA_TRY(cudaHostAlloc(&eng->h_topo_ev7, 7 * sizeof(double), cudaHostAllocDefault));
      GMD_DIST_CUDA_TRY(cudaHostAlloc(&eng->h_fire4, 4 * sizeof(double), cudaHostAllocDefault));

      if (eng->enable_nonbonded) {
        const size_t nt = static_cast<size_t>(eng->n_total);
        GMD_DIST_CUDA_TRY(cudaMalloc(&eng->d_q, nt * sizeof(double)));
        GMD_DIST_CUDA_TRY(cudaMalloc(&eng->d_sigma, nt * sizeof(double)));
        GMD_DIST_CUDA_TRY(cudaMalloc(&eng->d_epsilon, nt * sizeof(double)));
        GMD_DIST_CUDA_TRY(
            cudaMemcpy(eng->d_q, eng->h_q.data(), nt * sizeof(double), cudaMemcpyHostToDevice));
        GMD_DIST_CUDA_TRY(cudaMemcpy(eng->d_sigma, eng->h_sigma.data(), nt * sizeof(double),
                                     cudaMemcpyHostToDevice));
        GMD_DIST_CUDA_TRY(cudaMemcpy(eng->d_epsilon, eng->h_epsilon.data(), nt * sizeof(double),
                                     cudaMemcpyHostToDevice));

        GMD_DIST_CUDA_TRY(cudaMalloc(&eng->d_excl_row_ptr, (nt + 1) * sizeof(int32_t)));
        GMD_DIST_CUDA_TRY(cudaMemcpy(eng->d_excl_row_ptr, eng->excl_row_ptr.data(),
                                     (nt + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
        if (!eng->excl_col_idx.empty()) {
          GMD_DIST_CUDA_TRY(
              cudaMalloc(&eng->d_excl_col_idx, eng->excl_col_idx.size() * sizeof(int32_t)));
          GMD_DIST_CUDA_TRY(cudaMemcpy(eng->d_excl_col_idx, eng->excl_col_idx.data(),
                                       eng->excl_col_idx.size() * sizeof(int32_t),
                                       cudaMemcpyHostToDevice));
        }
        int32_t csr_T = 0;
        std::vector<int32_t> csr_types;
        std::vector<double> csr_tab4;
        if (gmd::build_nb_tab4_host(
                eng->n_total, 0, eng->comb_rule, eng->nb_rcut, 1024,
                eng->n_lj_types,
                eng->h_atom_lj_type.empty() ? nullptr : eng->h_atom_lj_type.data(),
                eng->h_lj_sig_tab.empty() ? nullptr : eng->h_lj_sig_tab.data(),
                eng->h_lj_eps_tab.empty() ? nullptr : eng->h_lj_eps_tab.data(),
                eng->h_sigma.empty() ? nullptr : eng->h_sigma.data(),
                eng->h_epsilon.empty() ? nullptr : eng->h_epsilon.data(),
                csr_T, csr_types, csr_tab4)) {
          eng->nb_csr_n_types = csr_T;
          GMD_DIST_CUDA_TRY(cudaMalloc(&eng->d_nb_csr_type, nt * sizeof(int32_t)));
          GMD_DIST_CUDA_TRY(cudaMalloc(&eng->d_nb_csr_tab4, csr_tab4.size() * sizeof(double)));
          GMD_DIST_CUDA_TRY(cudaMemcpy(eng->d_nb_csr_type, csr_types.data(),
                                       nt * sizeof(int32_t), cudaMemcpyHostToDevice));
          GMD_DIST_CUDA_TRY(cudaMemcpy(eng->d_nb_csr_tab4, csr_tab4.data(),
                                       csr_tab4.size() * sizeof(double), cudaMemcpyHostToDevice));
        }
      }
    }
#endif

    // Broadcast rank 0 initial coordinates/velocities so all ranks start from exact identical snapshot
    std::vector<double> gx(static_cast<size_t>(eng->n_total) * 3);
    std::memcpy(gx.data(), sys->positions, gx.size() * sizeof(double));
    eng->comm->bcast_raw(gx.data(), gx.size() * sizeof(double), /*root=*/0);

    std::vector<double> gv;
    int32_t has_v = (sys->velocities != nullptr) ? 1 : 0;
    eng->comm->bcast_raw(&has_v, sizeof(int32_t), /*root=*/0);
    if (has_v) {
      gv.resize(static_cast<size_t>(eng->n_total) * 3, 0.0);
      if (sys->velocities) std::memcpy(gv.data(), sys->velocities, gv.size() * sizeof(double));
      eng->comm->bcast_raw(gv.data(), gv.size() * sizeof(double), /*root=*/0);
    }

    eng->assign_initial_from_global(gx.data(), has_v ? gv.data() : nullptr);
    *out_handle = eng.release();
    return 0;
  } catch (const std::exception& ex) {
    g_dist_dd_last_error = ex.what();
    return 1;
  }
}

void gmd_dist_dd_destroy(gmd_dist_dd_handle_t handle) {
  delete handle;
}

int32_t gmd_dist_dd_grid(gmd_dist_dd_handle_t handle,
                         int32_t out_grid[3],
                         int32_t out_coords[3]) {
  if (!handle) return 1;
  if (out_grid) {
    for (int a = 0; a < 3; ++a) out_grid[a] = handle->grid[a];
  }
  if (out_coords) {
    for (int a = 0; a < 3; ++a) out_coords[a] = handle->coords[a];
  }
  return 0;
}

int32_t gmd_dist_dd_local_counts(gmd_dist_dd_handle_t handle,
                                 int32_t* out_nlocal,
                                 int32_t* out_nghost) {
  if (!handle) return 1;
  if (out_nlocal) *out_nlocal = handle->nlocal;
  if (out_nghost) *out_nghost = handle->nghost;
  return 0;
}

int32_t gmd_dist_dd_eval(gmd_dist_dd_handle_t handle,
                         double* out_pe_ev,
                         double* out_forces_ev_ang,
                         double* out_virial6_ev) {
  if (!handle) return 1;
  try {
    handle->migrate_and_rebuild();
    double pe = 0.0, vir6[6] = {};
    handle->evaluate_distributed(/*ago=*/0, /*need_e=*/(out_pe_ev != nullptr),
                                 /*need_v=*/(out_virial6_ev != nullptr), &pe, vir6);
    if (out_pe_ev) *out_pe_ev = pe;
    if (out_virial6_ev) {
      for (int c = 0; c < 6; ++c) out_virial6_ev[c] = vir6[c];
    }
    if (out_forces_ev_ang) {
      handle->gather_global_array(/*mode_xvf=*/2, out_forces_ev_ang);
    }
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_dist_dd_get_positions(gmd_dist_dd_handle_t handle, double* out_xyz) {
  if (!handle || !out_xyz) return 1;
  try {
    handle->gather_global_array(/*mode_xvf=*/0, out_xyz);
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_dist_dd_set_positions(gmd_dist_dd_handle_t handle, const double* xyz) {
  if (!handle || !xyz) return 1;
  try {
    std::vector<double> gv(static_cast<size_t>(handle->n_total) * 3);
    handle->gather_global_array(/*mode_xvf=*/1, gv.data());
    std::vector<double> gx(xyz, xyz + static_cast<size_t>(handle->n_total) * 3);
    handle->comm->bcast_raw(gx.data(), gx.size() * sizeof(double), /*root=*/0);
    handle->assign_initial_from_global(gx.data(), gv.data());
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_dist_dd_get_velocities(gmd_dist_dd_handle_t handle, double* out_vel) {
  if (!handle || !out_vel) return 1;
  try {
    handle->gather_global_array(/*mode_xvf=*/1, out_vel);
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_dist_dd_set_velocities(gmd_dist_dd_handle_t handle, const double* vel) {
  if (!handle || !vel) return 1;
  try {
    std::vector<double> gv(vel, vel + static_cast<size_t>(handle->n_total) * 3);
    handle->comm->bcast_raw(gv.data(), gv.size() * sizeof(double), /*root=*/0);
    for (int32_t i = 0; i < handle->nlocal; ++i) {
      const int32_t g = handle->owned[i].global_idx;
      for (int a = 0; a < 3; ++a) {
        handle->owned[i].v[a] = gv[3 * g + a];
        handle->h_v_loc[3 * i + a] = gv[3 * g + a];
      }
    }
#ifdef GMD_HAS_CUDA
    if (handle->use_cuda && handle->nlocal > 0) {
      GMD_DIST_CUDA_TRY(cudaSetDevice(handle->device_id));
      GMD_DIST_CUDA_TRY(cudaMemcpyAsync(handle->d_v, handle->h_v_loc.data(),
                                        static_cast<size_t>(handle->nlocal) * 3 * sizeof(double),
                                        cudaMemcpyHostToDevice, handle->stream));
      GMD_DIST_CUDA_TRY(cudaStreamSynchronize(handle->stream));
    }
#endif
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_dist_dd_get_forces(gmd_dist_dd_handle_t handle, double* out_forces) {
  if (!handle || !out_forces) return 1;
  try {
    handle->gather_global_array(/*mode_xvf=*/2, out_forces);
    return 0;
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

const char* gmd_dist_dd_last_error(gmd_dist_dd_handle_t handle) {
  if (handle) return handle->last_error.c_str();
  return g_dist_dd_last_error.c_str();
}

int32_t gmd_dist_dd_run_stage(gmd_dist_dd_handle_t handle,
                              const gmd_stage_desc_t* stage,
                              gmd_stage_result_t* out_result) {
  if (!handle || !stage) return 1;
  try {
    gmd_stage_result_t res{};
    const bool is_root = (handle->comm->rank() == 0);
    const bool verbose = (stage->verbose != 0) && is_root;
    const std::string prod_stage_name =
        (stage->name && stage->name[0]) ? std::string(stage->name) : std::string("production");
    // Synchronize progress reporting cadence from rank 0 so all ranks participate in the
    // exact same barrier/abort collectives even if callers only pass progress options on rank 0.
    int64_t root_progress_every =
        (is_root && stage->progress_every_steps > 0) ? stage->progress_every_steps : 0;
    handle->comm->bcast_raw(&root_progress_every, sizeof(int64_t), /*root=*/0);
    gmd::ProgressReporter prog = gmd::ProgressReporter::from_stage(*stage, is_root);
    prog.every_steps = root_progress_every;
    const std::string ens =
        gmd::fmt_detail::to_lower(stage->ensemble ? stage->ensemble : "nve");
    const bool use_min = (ens == "minimize" || ens == "min" || ens == "fire");
    const bool use_nve = (ens == "nve");
    const bool use_csvr = (ens == "csvr" || ens == "nvt_csvr" || ens == "nvt");
    const bool use_langevin = (ens == "langevin" || ens == "nvt_langevin");
    const bool use_npt = (ens == "npt" || ens == "npt_crescale" || ens == "crescale");

    // Validate ensemble and barostat options before mutating velocities, box, or trajectory files.
    if (!use_min && !use_nve && !use_csvr && !use_langevin && !use_npt) {
      throw std::runtime_error("Unsupported DistDD ensemble '" + ens +
                               "'; expected nve, nvt_csvr, nvt_langevin, npt_crescale, or minimize");
    }
    if (use_min) {
      if (stage->min_style && stage->min_style[0]) {
        const std::string ms = gmd::fmt_detail::to_lower(stage->min_style);
        if (ms != "fire") {
          throw std::runtime_error(
              "Distributed minimization only supports min_style='fire' (got '" + ms +
              "'); use the single-system Simulation engine for CG or L-BFGS.");
        }
      }
      bool any_cell_relax = (stage->relax_cell_couple != 0);
      for (int c = 0; c < 6; ++c) {
        if (stage->relax_cell_mask[c] != 0) any_cell_relax = true;
      }
      if (any_cell_relax) {
        throw std::runtime_error(
            "Distributed minimization does not support variable-cell relaxation (`relax_cell`); "
            "use the single-system Simulation engine instead.");
      }
    }
    if (use_npt) {
      const int32_t bmode = stage->barostat_mode;
      if (bmode == GMD_BARO_TRICLINIC) {
        throw std::runtime_error(
            "Distributed C-rescale does not support triclinic barostat mode "
            "(spatial domain decomposition requires an orthorhombic cell); "
            "use the single-system Simulation engine instead.");
      }
      if (bmode != GMD_BARO_ISOTROPIC && bmode != GMD_BARO_SEMIISOTROPIC &&
          bmode != GMD_BARO_ANISOTROPIC) {
        throw std::runtime_error("Unknown DistDD barostat_mode code: " + std::to_string(bmode));
      }
      if (std::fabs(stage->surface_tension_bar_ang) > 0.0 && bmode != GMD_BARO_SEMIISOTROPIC) {
        throw std::runtime_error(
            "Distributed C-rescale surface tension requires semiisotropic barostat mode.");
      }
      if (stage->has_press_tensor != 0) {
        if (std::fabs(stage->press_target6_bar[3]) > 1e-12 ||
            std::fabs(stage->press_target6_bar[4]) > 1e-12 ||
            std::fabs(stage->press_target6_bar[5]) > 1e-12) {
          throw std::runtime_error(
              "Distributed C-rescale does not support off-diagonal shear pressure targets "
              "(spatial domain decomposition requires an orthorhombic cell).");
        }
        if (bmode == GMD_BARO_ISOTROPIC &&
            (std::fabs(stage->press_target6_bar[0] - stage->press_target6_bar[1]) > 1e-12 ||
             std::fabs(stage->press_target6_bar[0] - stage->press_target6_bar[2]) > 1e-12)) {
          throw std::runtime_error(
              "Isotropic distributed C-rescale cannot accept unequal diagonal pressure targets; "
              "use coupling='anisotropic' or 'semiisotropic'.");
        }
        if (bmode == GMD_BARO_SEMIISOTROPIC &&
            std::fabs(stage->press_target6_bar[0] - stage->press_target6_bar[1]) > 1e-12) {
          throw std::runtime_error(
              "Semi-isotropic distributed C-rescale requires equal P_xx and P_yy targets.");
        }
      }
    }

    const uint64_t seed = (stage->seed != 0) ? stage->seed : 12345ULL;
    const int64_t check_every =
        std::max<int64_t>(1, stage->check_every > 0 ? stage->check_every : 5);
    const int32_t n_real = std::max(1, handle->n_real_total);
    const int64_t ndof = std::max<int64_t>(1, 3LL * n_real - (n_real > 1 ? 3LL : 0LL));

    std::unique_ptr<gmd::TrajectoryWriter> traj;
    if (is_root && stage->traj_path && stage->traj_path[0] && stage->traj_every > 0) {
      traj = std::make_unique<gmd::TrajectoryWriter>(
          stage->traj_path, handle->n_total, stage->dt_fs > 0.0 ? stage->dt_fs : 0.5,
          stage->traj_append != 0);
    }

    handle->migrate_and_rebuild();

    // Distributed FIRE 2.0 energy minimization across 3D bricks
    if (ens == "minimize" || ens == "min" || ens == "fire") {
      handle->init_maxwell_boltzmann_distributed(0.0, seed);
      double dt_fs = (stage->dt_fs > 0.0) ? stage->dt_fs : 1.0;
      const double dt_max_fs = dt_fs * 10.0;
      const double dt_min_fs = dt_fs * 0.02;
      const double fmax_target = (stage->fmax_ev_ang > 0.0) ? stage->fmax_ev_ang : 0.05;
      const double max_step = (stage->max_step_ang > 0.0) ? stage->max_step_ang : 0.10;
      double alpha = 0.10;
      int32_t n_pos = 0;

      double pe = 0.0, vir6[6] = {};
      handle->evaluate_distributed(/*ago=*/0, /*need_e=*/true,
                                   /*need_v=*/(stage->compute_virial != 0), &pe, vir6);

      auto compute_global_fmax = [&]() -> double {
        double loc_fmax = 0.0;
#ifdef GMD_HAS_CUDA
        if (handle->use_cuda && handle->nlocal > 0) {
          GMD_DIST_CUDA_TRY(cudaSetDevice(handle->device_id));
          std::vector<double> hf(static_cast<size_t>(handle->nlocal) * 3);
          GMD_DIST_CUDA_TRY(cudaMemcpy(hf.data(), handle->d_f, hf.size() * sizeof(double),
                                       cudaMemcpyDeviceToHost));
          for (int32_t i = 0; i < handle->nlocal; ++i) {
            const double fm = std::sqrt(hf[3 * i + 0] * hf[3 * i + 0] +
                                        hf[3 * i + 1] * hf[3 * i + 1] +
                                        hf[3 * i + 2] * hf[3 * i + 2]);
            loc_fmax = std::max(loc_fmax, fm);
          }
        } else
#endif
        {
          for (int32_t i = 0; i < handle->nlocal; ++i) {
            const double fm =
                std::sqrt(handle->h_f_loc[3 * i + 0] * handle->h_f_loc[3 * i + 0] +
                          handle->h_f_loc[3 * i + 1] * handle->h_f_loc[3 * i + 1] +
                          handle->h_f_loc[3 * i + 2] * handle->h_f_loc[3 * i + 2]);
            loc_fmax = std::max(loc_fmax, fm);
          }
        }
        double glob_fmax = 0.0;
        handle->comm->allreduce_max_f64(&loc_fmax, &glob_fmax, 1);
        return glob_fmax;
      };

      double fmax_now = compute_global_fmax();
      int32_t converged = (fmax_now <= fmax_target) ? 1 : 0;
      auto t_start = std::chrono::steady_clock::now();
      int64_t steps_done = 0, rebuilds = 0, last_reported_step = 0;

      for (int64_t step = 1; step <= stage->steps && !converged; ++step) {
        // Pull forces to host on GPU for clean exact global FIRE dot-products & step clamp
        std::vector<double> hf_loc;
#ifdef GMD_HAS_CUDA
        if (handle->use_cuda && handle->nlocal > 0) {
          hf_loc.resize(static_cast<size_t>(handle->nlocal) * 3);
          GMD_DIST_CUDA_TRY(cudaSetDevice(handle->device_id));
          GMD_DIST_CUDA_TRY(cudaMemcpy(hf_loc.data(), handle->d_f, hf_loc.size() * sizeof(double),
                                       cudaMemcpyDeviceToHost));
        }
#endif
        const double* f_ptr = handle->use_cuda ? hf_loc.data() : handle->h_f_loc.data();

        double loc_dots[3] = {0.0, 0.0, 0.0};  // P = v.f, v2, f2
        double loc_fmax = 0.0;
        for (int32_t i = 0; i < handle->nlocal; ++i) {
          if (handle->owned[i].inv_mass <= 0.0) continue;
          const double fx = f_ptr[3 * i + 0], fy = f_ptr[3 * i + 1], fz = f_ptr[3 * i + 2];
          const double vx = handle->h_v_loc[3 * i + 0], vy = handle->h_v_loc[3 * i + 1],
                       vz = handle->h_v_loc[3 * i + 2];
          loc_dots[0] += vx * fx + vy * fy + vz * fz;
          loc_dots[1] += vx * vx + vy * vy + vz * vz;
          const double f2 = fx * fx + fy * fy + fz * fz;
          loc_dots[2] += f2;
          loc_fmax = std::max(loc_fmax, std::sqrt(f2));
        }
        double glob_dots[3] = {};
        handle->comm->allreduce_sum_f64(loc_dots, glob_dots, 3);
        handle->comm->allreduce_max_f64(&loc_fmax, &fmax_now, 1);
        if (fmax_now <= fmax_target) {
          converged = 1;
          break;
        }

        if (glob_dots[0] > 0.0) {
          ++n_pos;
          if (n_pos > 5) {
            dt_fs = std::min(dt_fs * 1.1, dt_max_fs);
            alpha *= 0.99;
          }
        } else {
          n_pos = 0;
          dt_fs = std::max(dt_fs * 0.5, dt_min_fs);
          alpha = 0.10;
          std::fill(handle->h_v_loc.begin(),
                    handle->h_v_loc.begin() + static_cast<size_t>(handle->nlocal) * 3, 0.0);
          glob_dots[1] = 0.0;
        }

        const double dt_ps = dt_fs * 1e-3;
        const double half_dt_ftm2v = 0.5 * dt_ps * gmd::kFtm2v;
        const double mix_scale =
            (glob_dots[2] > 1e-30 && glob_dots[1] > 0.0)
                ? (alpha * std::sqrt(glob_dots[1] / glob_dots[2]))
                : 0.0;

        for (int32_t i = 0; i < handle->nlocal; ++i) {
          const double im = handle->owned[i].inv_mass;
          if (im <= 0.0) continue;
          for (int a = 0; a < 3; ++a) {
            double v_a = (1.0 - alpha) * handle->h_v_loc[3 * i + a] +
                         mix_scale * f_ptr[3 * i + a] +
                         half_dt_ftm2v * im * f_ptr[3 * i + a];
            double dx_a = dt_ps * v_a;
            handle->h_v_loc[3 * i + a] = v_a;
            handle->owned[i].v[a] = v_a;
            handle->h_x_all[3 * i + a] += dx_a;
          }
          // Clamp displacement magnitude to `max_step`
          double dx0 = handle->h_x_all[3 * i + 0] - handle->owned[i].x[0];
          double dx1 = handle->h_x_all[3 * i + 1] - handle->owned[i].x[1];
          double dx2 = handle->h_x_all[3 * i + 2] - handle->owned[i].x[2];
          const double dr = std::sqrt(dx0 * dx0 + dx1 * dx1 + dx2 * dx2);
          if (dr > max_step) {
            const double sc = max_step / dr;
            dx0 *= sc;
            dx1 *= sc;
            dx2 *= sc;
          }
          handle->owned[i].x[0] += dx0;
          handle->owned[i].x[1] += dx1;
          handle->owned[i].x[2] += dx2;
          handle->h_x_all[3 * i + 0] = handle->owned[i].x[0];
          handle->h_x_all[3 * i + 1] = handle->owned[i].x[1];
          handle->h_x_all[3 * i + 2] = handle->owned[i].x[2];
        }

#ifdef GMD_HAS_CUDA
        if (handle->use_cuda && handle->nlocal > 0) {
          GMD_DIST_CUDA_TRY(cudaSetDevice(handle->device_id));
          GMD_DIST_CUDA_TRY(cudaMemcpyAsync(handle->d_x, handle->h_x_all.data(),
                                            static_cast<size_t>(handle->nlocal) * 3 * sizeof(double),
                                            cudaMemcpyHostToDevice, handle->stream));
          GMD_DIST_CUDA_TRY(cudaMemcpyAsync(handle->d_v, handle->h_v_loc.data(),
                                            static_cast<size_t>(handle->nlocal) * 3 * sizeof(double),
                                            cudaMemcpyHostToDevice, handle->stream));
          GMD_DIST_CUDA_TRY(cudaStreamSynchronize(handle->stream));
        }
#endif

        handle->migrate_and_rebuild();
        ++rebuilds;
        handle->evaluate_distributed(/*ago=*/0, /*need_e=*/true,
                                     /*need_v=*/(stage->compute_virial != 0), &pe, vir6);
        steps_done = step;
        if (prog.should_report(step, stage->steps)) {
          int32_t abort_flag = 0;
          if (is_root) {
            const double elapsed_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            const char* min_lbl = (stage->name && stage->name[0]) ? stage->name : "minimize";
            abort_flag = prog.emit_no_throw(min_lbl, step, stage->steps, elapsed_s, 0.0) ? 1 : 0;
          }
          handle->comm->bcast_raw(&abort_flag, sizeof(int32_t), /*root=*/0);
          if (abort_flag != 0) throw gmd::ProgressAbortedError();
          last_reported_step = step;
        }
      }

      fmax_now = compute_global_fmax();
      if (fmax_now <= fmax_target) converged = 1;
      const double wall_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
      if (prog.enabled() && steps_done > 0 && steps_done != last_reported_step) {
        int32_t abort_flag = 0;
        if (is_root) {
          const char* min_lbl = (stage->name && stage->name[0]) ? stage->name : "minimize";
          abort_flag =
              prog.emit_no_throw(min_lbl, steps_done, stage->steps, wall_s, 0.0, /*is_final=*/true)
                  ? 1
                  : 0;
        }
        handle->comm->bcast_raw(&abort_flag, sizeof(int32_t), /*root=*/0);
        if (abort_flag != 0) throw gmd::ProgressAbortedError();
      }
      res.steps_completed = steps_done;
      res.rebuilds = rebuilds;
      res.wall_seconds = wall_s;
      res.ms_per_step = (steps_done > 0) ? (wall_s * 1000.0 / static_cast<double>(steps_done)) : 0.0;
      res.final_pe_ev = pe;
      res.final_fmax_ev_ang = fmax_now;
      res.final_volume_ang3 = handle->box[0] * handle->box[1] * handle->box[2];
      res.converged = converged;
      for (int c = 0; c < 6; ++c) res.virial6_ev[c] = vir6[c];
      for (int a = 0; a < 3; ++a) {
        res.final_box_ang[a] = handle->box[a];
        res.final_tilt_ang[a] = 0.0;
      }
      if (out_result) *out_result = res;
      return 0;
    }

    if (stage->init_temp_k == 0.0) {
      handle->init_maxwell_boltzmann_distributed(0.0, seed);
    } else if (stage->init_temp_k > 0.0) {
      handle->init_maxwell_boltzmann_distributed(stage->init_temp_k, seed);
    }

    const double dt_fs = (stage->dt_fs > 0.0) ? stage->dt_fs : 0.5;
    const double dt_ps = dt_fs * 1e-3;
    const double temp_k = (stage->temp_k >= 0.0) ? stage->temp_k : 300.0;
    const double tau_fs = (stage->tau_fs > 0.0) ? stage->tau_fs : 100.0;
    const double tau_p_fs = (stage->tau_p_fs > 0.0) ? stage->tau_p_fs : 1000.0;
    const double beta_t =
        (stage->compressibility_bar_inv > 0.0) ? stage->compressibility_bar_inv : 4.5e-5;

    double pe0 = 0.0, vir6[6] = {};
    handle->evaluate_distributed(/*ago=*/0, /*need_e=*/true,
                                 /*need_v=*/(stage->compute_virial != 0 || use_npt), &pe0, vir6);
    double ke6_0[6] = {};
    handle->compute_global_ke_tensor6(ke6_0);
    const double ke0 = 0.5 * (ke6_0[0] + ke6_0[1] + ke6_0[2]);
    const double temp0 = 2.0 * ke0 / (static_cast<double>(ndof) * gmd::kBoltzEv);
    const double vol0 = handle->box[0] * handle->box[1] * handle->box[2];
    double press6_bar[6] = {};
    double press_bar = 0.0;
    if ((stage->compute_virial != 0 || use_npt) && vol0 > 0.0) {
      const double conv0 = gmd::kEvAng3ToBar / vol0;
      for (int c = 0; c < 6; ++c) press6_bar[c] = (ke6_0[c] + vir6[c]) * conv0;
      press_bar = (press6_bar[0] + press6_bar[1] + press6_bar[2]) / 3.0;
    }

    if (verbose) {
      std::printf(
          "[gmd:dist_dd] ranks=%d (%s) grid=%dx%dx%d backend=%s atoms=%d rcut=%.3f A "
          "halo_layers=%d skin=%.3f A\n",
          handle->comm->size(), handle->comm->backend_name(),
          handle->grid[0], handle->grid[1], handle->grid[2],
          handle->use_cuda ? "cuda" : "cpu", handle->n_total,
          handle->base_rcut, handle->halo_layers, handle->skin);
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
      for (int c = 0; c < 6; ++c) {
        res.virial6_ev[c] = vir6[c];
        res.final_press6_bar[c] = press6_bar[c];
      }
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
    auto t_prod_start = std::chrono::steady_clock::now();

    std::vector<double> traj_gx, traj_gv;
    if (stage->traj_path && stage->traj_path[0] && stage->traj_every > 0) {
      traj_gx.resize(static_cast<size_t>(handle->n_total) * 3);
      traj_gv.resize(static_cast<size_t>(handle->n_total) * 3);
    }

    const int64_t total_steps = stage->warmup + stage->steps;
    const int64_t baro_every =
        use_npt ? gmd::compute_crescale_baro_every(stage->check_every, check_every, dt_fs, tau_p_fs,
                                                   total_steps)
                : check_every;
    double box_hold[3] = {handle->box[0], handle->box[1], handle->box[2]};
    int32_t n_img_hold[3] = {0, 0, 0};
    int32_t n_need_hold[3] = {0, 0, 0};
    auto snapshot_dd_hold = [&]() {
      const double halo_need =
          handle->base_rcut * static_cast<double>(handle->halo_layers) + handle->skin;
      for (int a = 0; a < 3; ++a) {
        box_hold[a] = handle->box[a];
        if (handle->pbc[a] && halo_need > 0.0) {
          n_img_hold[a] = std::max<int32_t>(
              1, static_cast<int32_t>(std::ceil((halo_need + 1e-6) / handle->box[a])));
        } else {
          n_img_hold[a] = 0;
        }
        if ((handle->pbc[a] || handle->grid[a] > 1) && halo_need > 0.0) {
          const double sub_a = handle->box[a] / static_cast<double>(handle->grid[a]);
          n_need_hold[a] = std::max<int32_t>(
              1, static_cast<int32_t>(std::ceil((halo_need + 1e-6) / sub_a)));
        } else {
          n_need_hold[a] = 0;
        }
      }
    };
    snapshot_dd_hold();
    double eff_half_skin_sq = half_skin_sq;
    bool force_rebuild_next = false;
    bool check_skin_next = false;
    auto t_warmup_start = std::chrono::steady_clock::now();

    for (int64_t step = 1; step <= total_steps; ++step) {
      if (step == stage->warmup + 1) {
#ifdef GMD_HAS_CUDA
        if (handle->use_cuda) {
          GMD_DIST_CUDA_TRY(cudaSetDevice(handle->device_id));
          GMD_DIST_CUDA_TRY(cudaStreamSynchronize(handle->stream));
        }
#endif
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
      const bool need_traj =
          !traj_gx.empty() && in_prod && (prod_step % stage->traj_every == 0);
      const bool need_baro = use_npt && (step % baro_every == 0);
      const bool need_e = need_thermo || need_traj;
      const bool need_v = (need_thermo && (stage->compute_virial != 0)) || need_baro;

      // A. First half-step velocity kick + full position drift + local skin displacement check.
      const bool do_skin_check = (step % check_every == 0) || need_baro || check_skin_next;
      check_skin_next = false;
      int32_t local_rebuild = (handle->skin <= 0.0 || force_rebuild_next) ? 1 : 0;
#ifdef GMD_HAS_CUDA
      if (handle->use_cuda) {
        if (handle->nlocal > 0) {
          GMD_DIST_CUDA_TRY(cudaSetDevice(handle->device_id));
          GMD_DIST_CUDA_TRY(gmd::compiled_loops::launch_verlet_half1(
              handle->nlocal, dt_ps, half_dt_ftm2v, eff_half_skin_sq, nullptr,
              handle->d_inv_mass, handle->d_f, handle->d_x_hold,
              handle->d_x, handle->d_v, nullptr, handle->d_need_rebuild, nullptr,
              handle->stream));
          if (!local_rebuild && do_skin_check) {
            GMD_DIST_CUDA_TRY(cudaMemcpyAsync(handle->h_need_rebuild, handle->d_need_rebuild,
                                              sizeof(int32_t), cudaMemcpyDeviceToHost,
                                              handle->stream));
            GMD_DIST_CUDA_TRY(cudaStreamSynchronize(handle->stream));
            if (*handle->h_need_rebuild != 0) local_rebuild = 1;
          }
        }
      } else
#endif
      {
        #pragma omp parallel for num_threads(handle->num_threads) reduction(| : local_rebuild) \
            schedule(static)
        for (int32_t i = 0; i < handle->nlocal; ++i) {
          const double im = handle->owned[i].inv_mass;
          if (im <= 0.0) continue;
          handle->h_v_loc[3 * i + 0] += half_dt_ftm2v * im * handle->h_f_loc[3 * i + 0];
          handle->h_v_loc[3 * i + 1] += half_dt_ftm2v * im * handle->h_f_loc[3 * i + 1];
          handle->h_v_loc[3 * i + 2] += half_dt_ftm2v * im * handle->h_f_loc[3 * i + 2];
          handle->h_x_all[3 * i + 0] += dt_ps * handle->h_v_loc[3 * i + 0];
          handle->h_x_all[3 * i + 1] += dt_ps * handle->h_v_loc[3 * i + 1];
          handle->h_x_all[3 * i + 2] += dt_ps * handle->h_v_loc[3 * i + 2];
          if (!local_rebuild && do_skin_check) {
            const double dx = handle->h_x_all[3 * i + 0] - handle->h_x_hold_cpu[3 * i + 0];
            const double dy = handle->h_x_all[3 * i + 1] - handle->h_x_hold_cpu[3 * i + 1];
            const double dz = handle->h_x_all[3 * i + 2] - handle->h_x_hold_cpu[3 * i + 2];
            if (dx * dx + dy * dy + dz * dz > eff_half_skin_sq) local_rebuild = 1;
          }
        }
      }

      int32_t any_rebuild = local_rebuild;
      if ((handle->skin <= 0.0) || force_rebuild_next || do_skin_check) {
        handle->comm->allreduce_max_i32(&local_rebuild, &any_rebuild, 1);
      }

      // B. Dynamic 3-axis atom migration + border rebuild OR fast 6-way forward ghost exchange.
      if (any_rebuild) {
        handle->migrate_and_rebuild();
        snapshot_dd_hold();
        eff_half_skin_sq = half_skin_sq;
        force_rebuild_next = false;
        ago = 0;
        ++rebuild_count;
      } else {
        handle->exchange_forward_ghost_positions();
        ++ago;
      }

      // C. Distributed force evaluation + reverse ghost-force folding.
      double pe = 0.0;
      handle->evaluate_distributed(ago, need_e, need_v, need_e ? &pe : nullptr,
                                   need_v ? vir6 : nullptr);

      // D. Second half-step velocity kick + optional tag-seeded Langevin / global CSVR / C-rescale NPT.
      const uint64_t step_seed = seed ^ (static_cast<uint64_t>(step) * 0x517cc1b727220a95ULL);
#ifdef GMD_HAS_CUDA
      if (handle->use_cuda) {
        if (handle->nlocal > 0) {
          GMD_DIST_CUDA_TRY(cudaSetDevice(handle->device_id));
          const int blk = (handle->nlocal + 255) / 256;
          GMD_DIST_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2(
              handle->nlocal, half_dt_ftm2v, handle->d_inv_mass, handle->d_f, handle->d_v,
              handle->stream));
          if (use_langevin) {
            langevin_global_tag_kernel<<<blk, 256, 0, handle->stream>>>(
                handle->nlocal, step_seed, lang_c1, lang_c2_base,
                handle->d_tag, handle->d_inv_mass, handle->d_v);
          }
        }
      } else
#endif
      {
        #pragma omp parallel for num_threads(handle->num_threads) schedule(static)
        for (int32_t i = 0; i < handle->nlocal; ++i) {
          const double im = handle->owned[i].inv_mass;
          if (im <= 0.0) continue;
          handle->h_v_loc[3 * i + 0] += half_dt_ftm2v * im * handle->h_f_loc[3 * i + 0];
          handle->h_v_loc[3 * i + 1] += half_dt_ftm2v * im * handle->h_f_loc[3 * i + 1];
          handle->h_v_loc[3 * i + 2] += half_dt_ftm2v * im * handle->h_f_loc[3 * i + 2];
          if (use_langevin) {
            const uint64_t gid = static_cast<uint64_t>(handle->owned[i].global_idx);
            const uint64_t base = step_seed ^ (gid * 0x9e3779b97f4a7c15ULL);
            const double u1 = gmd::CpuEngine::host_u01(gmd::CpuEngine::host_splitmix64(base + 1));
            const double u2 = gmd::CpuEngine::host_u01(gmd::CpuEngine::host_splitmix64(base + 2));
            const double u3 = gmd::CpuEngine::host_u01(gmd::CpuEngine::host_splitmix64(base + 3));
            const double u4 = gmd::CpuEngine::host_u01(gmd::CpuEngine::host_splitmix64(base + 4));
            const double r1 = std::sqrt(-2.0 * std::log(u1));
            const double r2 = std::sqrt(-2.0 * std::log(u3));
            const double sd = lang_c2_base * std::sqrt(im);
            handle->h_v_loc[3 * i + 0] =
                lang_c1 * handle->h_v_loc[3 * i + 0] + sd * r1 * std::cos(2.0 * gmd::kPi * u2);
            handle->h_v_loc[3 * i + 1] =
                lang_c1 * handle->h_v_loc[3 * i + 1] + sd * r1 * std::sin(2.0 * gmd::kPi * u2);
            handle->h_v_loc[3 * i + 2] =
                lang_c1 * handle->h_v_loc[3 * i + 2] + sd * r2 * std::cos(2.0 * gmd::kPi * u4);
          }
        }
      }

      if (use_csvr || use_npt) {
        double ke6_now[6] = {};
        double ke_now = 0.0;
        if (need_baro) {
          handle->compute_global_ke_tensor6(ke6_now);
          ke_now = 0.5 * (ke6_now[0] + ke6_now[1] + ke6_now[2]);
        } else {
          ke_now = handle->compute_global_ke();
        }
        double alpha = 1.0;
        if (is_root) {
          alpha = dist_bussi_alpha(ke_now, target_ke, ndof, dt_over_tau, rng);
        }
        handle->comm->bcast_raw(&alpha, sizeof(double), /*root=*/0);
#ifdef GMD_HAS_CUDA
        if (handle->use_cuda) {
          if (handle->nlocal > 0) {
            GMD_DIST_CUDA_TRY(cudaSetDevice(handle->device_id));
            GMD_DIST_CUDA_TRY(gmd::compiled_loops::launch_scale_velocities(
                handle->nlocal, alpha, nullptr, handle->d_v, handle->stream));
          }
        } else
#endif
        {
          for (int32_t k = 0; k < 3 * handle->nlocal; ++k) handle->h_v_loc[k] *= alpha;
        }

        if (need_baro) {
          const double alpha2 = alpha * alpha;
          for (int c = 0; c < 6; ++c) ke6_now[c] *= alpha2;

          // Compute orthorhombic C-rescale factors on rank 0 using the shared cell barostat helper
          // (supports isotropic, semi-isotropic with optional surface tension, and anisotropic).
          double mu3[3] = {1.0, 1.0, 1.0};
          if (is_root) {
            const double zero_tilt[3] = {0.0, 0.0, 0.0};
            gmd::GmdBox cell = gmd::GmdBox::make(handle->lo, handle->box, zero_tilt, handle->pbc);
            const double dt_baro_fs = dt_fs * static_cast<double>(baro_every);
            const gmd::CRescaleStep bstep = gmd::compute_crescale_step(
                cell, ke6_now, vir6, *stage, temp_k, dt_baro_fs, tau_p_fs, beta_t, rng);
            mu3[0] = bstep.m00;
            mu3[1] = bstep.m11;
            mu3[2] = bstep.m22;
            press_bar = bstep.press_iso_bar;
            for (int c = 0; c < 6; ++c) press6_bar[c] = bstep.press6_bar[c];
          }
          handle->comm->bcast_raw(mu3, 3 * sizeof(double), /*root=*/0);

          // Uniform orthorhombic affine scaling preserves fractional coordinates (r - lo) / box,
          // so atoms stay inside their owning 3D brick without per-step GPU->CPU migration!
          for (int a = 0; a < 3; ++a) handle->box[a] *= mu3[a];
          handle->update_subbox_geometry();
          for (auto& sw : handle->swaps) {
            for (int a = 0; a < 3; ++a) sw.shift[a] *= mu3[a];
          }
          const double im0 = 1.0 / mu3[0], im1 = 1.0 / mu3[1], im2 = 1.0 / mu3[2];
#ifdef GMD_HAS_CUDA
          if (handle->use_cuda) {
            if (handle->nlocal > 0) {
              GMD_DIST_CUDA_TRY(cudaSetDevice(handle->device_id));
              GMD_DIST_CUDA_TRY(gmd::compiled_loops::launch_affine_scale_cell(
                  handle->nlocal, handle->lo[0], handle->lo[1], handle->lo[2],
                  mu3[0], mu3[1], mu3[2], 0.0, 0.0, 0.0,
                  im0, im1, im2, 0.0, 0.0, 0.0,
                  handle->d_x, handle->d_v, handle->stream));
            }
          } else
#endif
          {
            #pragma omp parallel for num_threads(handle->num_threads) schedule(static)
            for (int32_t i = 0; i < handle->nlocal; ++i) {
              handle->h_x_all[3 * i + 0] =
                  handle->lo[0] + (handle->h_x_all[3 * i + 0] - handle->lo[0]) * mu3[0];
              handle->h_x_all[3 * i + 1] =
                  handle->lo[1] + (handle->h_x_all[3 * i + 1] - handle->lo[1]) * mu3[1];
              handle->h_x_all[3 * i + 2] =
                  handle->lo[2] + (handle->h_x_all[3 * i + 2] - handle->lo[2]) * mu3[2];
              handle->h_v_loc[3 * i + 0] *= im0;
              handle->h_v_loc[3 * i + 1] *= im1;
              handle->h_v_loc[3 * i + 2] *= im2;
            }
          }

          double cell_delta_sq = 0.0;
          bool dom_too_narrow = false;
          const double halo_need =
              handle->base_rcut * static_cast<double>(handle->halo_layers) + handle->skin;
          for (int a = 0; a < 3; ++a) {
            if (handle->pbc[a]) {
              const double da = static_cast<double>(n_img_hold[a]) *
                                std::fabs(handle->box[a] - box_hold[a]);
              cell_delta_sq += da * da;
            }
            if ((handle->pbc[a] || handle->grid[a] > 1) && halo_need > 0.0) {
              const double sub_a = handle->box[a] / static_cast<double>(handle->grid[a]);
              const int32_t req_need = std::max<int32_t>(
                  1, static_cast<int32_t>(std::ceil((halo_need + 1e-6) / sub_a)));
              if (req_need > n_need_hold[a]) {
                dom_too_narrow = true;
              }
            }
          }
          const double cell_delta = std::sqrt(cell_delta_sq);
          const double max_strain = std::max({
              std::fabs(mu3[0] - 1.0),
              std::fabs(mu3[1] - 1.0),
              std::fabs(mu3[2] - 1.0),
          });
          const double l_max = std::max({handle->box[0], handle->box[1], handle->box[2]});
          const double eff_hs = std::max(0.0, 0.5 * (handle->skin - cell_delta));
          eff_half_skin_sq = eff_hs * eff_hs;
          if (handle->skin <= 0.0 || dom_too_narrow || cell_delta >= 0.55 * handle->skin ||
              (max_strain * l_max) >= 0.25 * handle->skin) {
            force_rebuild_next = true;
          } else {
            // Flag the immediately following step to check skin displacement against the
            // tightened `eff_half_skin_sq` before force evaluation on every rank.
            check_skin_next = true;
          }
        }
      }

      if (need_traj) {
        handle->gather_global_array(/*mode_xvf=*/0, traj_gx.data());
        handle->gather_global_array(/*mode_xvf=*/1, traj_gv.data());
        if (traj) {
          traj->write_frame(prod_step, static_cast<double>(prod_step) * dt_fs, pe,
                            handle->lo, handle->box, handle->pbc,
                            handle->species_names, handle->h_atom_species,
                            traj_gx.data(), traj_gv.data());
        }
      }

      if (need_thermo) {
        double ke = 0.0;
        if (need_v) {
          double ke6[6] = {};
          handle->compute_global_ke_tensor6(ke6);
          ke = 0.5 * (ke6[0] + ke6[1] + ke6[2]);
          const double vol = handle->box[0] * handle->box[1] * handle->box[2];
          if (vol > 0.0) {
            const double conv = gmd::kEvAng3ToBar / vol;
            for (int c = 0; c < 6; ++c) press6_bar[c] = (ke6[c] + vir6[c]) * conv;
            press_bar = (press6_bar[0] + press6_bar[1] + press6_bar[2]) / 3.0;
          }
        } else {
          ke = handle->compute_global_ke();
        }
        const double etot = pe + ke;
        const double temp = 2.0 * ke / (static_cast<double>(ndof) * gmd::kBoltzEv);
        last_pe = pe;
        last_ke = ke;
        last_temp = temp;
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
#ifdef GMD_HAS_CUDA
          if (handle->use_cuda) {
            GMD_DIST_CUDA_TRY(cudaSetDevice(handle->device_id));
            GMD_DIST_CUDA_TRY(cudaStreamSynchronize(handle->stream));
          }
#endif
          handle->comm->barrier();
          int32_t abort_flag = 0;
          if (is_root) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed_s = std::chrono::duration<double>(
                now - (in_prod ? t_prod_start : t_warmup_start)).count();
            abort_flag = prog.emit_no_throw(st_lbl, st_cur, st_tot, elapsed_s, dt_fs) ? 1 : 0;
          }
          handle->comm->bcast_raw(&abort_flag, sizeof(int32_t), /*root=*/0);
          if (abort_flag != 0) throw gmd::ProgressAbortedError();
        }
      }
    }

#ifdef GMD_HAS_CUDA
    if (handle->use_cuda) {
      GMD_DIST_CUDA_TRY(cudaSetDevice(handle->device_id));
      GMD_DIST_CUDA_TRY(cudaStreamSynchronize(handle->stream));
    }
#endif
    handle->comm->barrier();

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
            ? ((prod_etot_max - prod_etot_min) / static_cast<double>(n_real) * 1000.0)
            : 0.0;

    if (stage->dump_forces_path && stage->dump_forces_path[0]) {
      std::vector<double> gf(static_cast<size_t>(handle->n_total) * 3);
      handle->gather_global_array(/*mode_xvf=*/2, gf.data());
      if (is_root) {
        std::ofstream ofs(stage->dump_forces_path);
        ofs << std::setprecision(16);
        for (int32_t g = 0; g < handle->n_total; ++g) {
          ofs << handle->h_atom_ids[g] << " " << gf[3 * g + 0] << " "
              << gf[3 * g + 1] << " " << gf[3 * g + 2] << "\n";
        }
      }
    }

    if (verbose) {
      std::printf(
          "[gmd:dist_dd:%d-ranks] %.4f ns/day | %.4f ms/step | wall=%.4f s | steps=%lld | "
          "rebuilds=%lld | NVE_drift=%.6f meV/atom\n",
          handle->comm->size(), ns_day, ms_step, wall_s,
          static_cast<long long>(stage->steps), static_cast<long long>(rebuild_count), drift_mev);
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
    for (int c = 0; c < 6; ++c) {
      res.virial6_ev[c] = vir6[c];
      res.final_press6_bar[c] = press6_bar[c];
    }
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
