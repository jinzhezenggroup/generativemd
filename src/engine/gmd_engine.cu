// SPDX-License-Identifier: GPL-3.0-or-later
// Core GPU-resident simulation engine and C ABI implementation for GenerativeMD (libgmd_core.so).
//
// Dependencies: libcudart + libdl ONLY (zero Python, zero PyTorch, zero Kokkos, zero LAMMPS).

#include "generativemd/gmd_c_api.h"

#include "gmd_cell.hpp"
#include "gmd_comm.hpp"
#include "gmd_cpu_engine.hpp"
#include "gmd_enhanced.hpp"
#include "gmd_formats.hpp"
#include "gmd_minimize.hpp"
#include "gmd_pimd.hpp"
#include "gmd_progress.hpp"
#include "gmd_qmmm.hpp"
#include "gmd_toml.hpp"
#include <generativeqc/c_api/mlip_cuda.h>
#include <dlfcn.h>
#ifdef GMD_HAS_CUDA
#include "gmd_constraints.cuh"
#include "gmd_frame_pullback.cuh"
#include "gmd_fused_loops.cuh"
#include "gmd_indexed_kernels.cuh"
#include "gmd_kernels.cuh"
#include "gmd_nb_cluster.cuh"
#include "gmd_nb_water.cuh"
#include "gmd_periodic_spline2d.cuh"
#include "gmd_pme.cuh"
#include "gmd_pme_excl.cuh"

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <cstddef>

static_assert(
    offsetof(gmd::GmdBox, hinv_yz) - offsetof(gmd::GmdBox, lx) == 11 * sizeof(double) &&
        offsetof(gmd::GmdBox, inv_lx) - offsetof(gmd::GmdBox, lx) == 6 * sizeof(double),
    "GmdBox H/H^-1 fields must remain 12 contiguous doubles for compiler bonded kernels");
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef GMD_HAS_CUDA
#define GMD_CUDA_TRY(call)                                                                     \
  do {                                                                                         \
    cudaError_t _e = (call);                                                                   \
    if (_e != cudaSuccess) {                                                                   \
      throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +                \
                               std::to_string(__LINE__) + ": " + cudaGetErrorString(_e));      \
    }                                                                                          \
  } while (0)
#endif

namespace {

thread_local std::string g_last_global_error;
#ifndef GMD_HAS_CUDA
constexpr const char* kNoCudaBuildMsg =
    "CUDA backend was not enabled in this CPU-only build of libgmd_core";
#endif

#ifdef GMD_HAS_CUDA
struct LoadedBundle {
  void* dl = nullptr;
  const gqc_mlip_cuda_info_t* info = nullptr;
  gqc_mlip_cuda_handle_t handle = nullptr;
  gqc_mlip_cuda_destroy_fn destroy_fn = nullptr;
  gqc_mlip_cuda_eval_device_fn eval_dev = nullptr;
  gqc_mlip_cuda_eval_device_async_fn eval_dev_async = nullptr;
  gqc_mlip_cuda_last_error_fn last_err = nullptr;
  bool use_cell_auto = false;
  double scale = 1.0;

  // Optional active-atom subset sub-engine (pair_style hybrid / species-region / ONIOM ML-MM)
  bool has_subset = false;
  int32_t n_active = 0;
  int32_t* d_active_atoms = nullptr;
  gmd_engine_handle_t sub_eng = nullptr;

  // Optional dynamic DPRc center_group halo state (evaluates AOT MLIP on QM + env_cutoff halo)
  bool dprc_mode = false;
  double dprc_env_cutoff = 6.0;
  int32_t dprc_n_center = 0;
  int32_t* d_dprc_centers = nullptr;
  double* d_dprc_center_x = nullptr;
  uint8_t* d_dprc_is_center = nullptr;
  int32_t* d_dprc_types = nullptr;
  int32_t* d_dprc_count = nullptr;
  int32_t* d_halo_idx = nullptr;
  int32_t* d_halo_type = nullptr;
  double* d_halo_x = nullptr;
  double* d_halo_f = nullptr;
  int32_t* d_halo_tag = nullptr;
  int32_t* d_halo_map = nullptr;
  int32_t* d_halo_cnt = nullptr;
  int32_t* d_halo_row_ptr = nullptr;
  int32_t* d_halo_col_idx = nullptr;
  int32_t cap_halo_edges = 0;

  // Scratch force buffer used only for negative-scale subtractive potentials (e.g. ONIOM A - B)
  double* d_tmp_f = nullptr;
  int32_t cap_tmp_f = 0;

  std::vector<int32_t> sys_to_model;
  int32_t* d_sys_to_model = nullptr;
  int32_t* d_model_type = nullptr;  // allocated only when n_models > 1

  void close() {
    auto fr = [](auto*& p) {
      if (p) cudaFree(p);
      p = nullptr;
    };
    fr(d_sys_to_model);
    fr(d_model_type);
    fr(d_active_atoms);
    fr(d_tmp_f);
    fr(d_dprc_centers);
    fr(d_dprc_center_x);
    fr(d_dprc_is_center);
    fr(d_dprc_types);
    fr(d_dprc_count);
    fr(d_halo_idx);
    fr(d_halo_type);
    fr(d_halo_x);
    fr(d_halo_f);
    fr(d_halo_tag);
    fr(d_halo_map);
    fr(d_halo_cnt);
    fr(d_halo_row_ptr);
    fr(d_halo_col_idx);
    cap_tmp_f = 0;
    cap_halo_edges = 0;
    if (sub_eng) {
      gmd_engine_destroy(sub_eng);
      sub_eng = nullptr;
    }
    if (handle && destroy_fn) destroy_fn(handle);
    handle = nullptr;
    if (dl) dlclose(dl);
    dl = nullptr;
  }
};
#endif

double bussi_csvr_alpha(double ke, double ke_target, int64_t ndof, double dt_over_tau,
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
  const double ke_new_ratio =
      c + factor * (r1 * r1 + r_sum_sq) + 2.0 * r1 * std::sqrt(c * factor);
  return std::sqrt(std::max(ke_new_ratio, 1e-12));
}

std::string resolve_rel_path(const std::string& base_dir, const std::string& p) {
  if (p.empty() || p[0] == '/') return p;
  if (base_dir.empty()) return p;
  return base_dir + "/" + p;
}

}  // namespace

struct gmd_engine_t {
  std::string last_error;
  std::string backend_name = "cuda";
  int32_t device_id = 0;
  std::unique_ptr<gmd::CpuEngine> cpu_eng;

  int32_t nlocal = 0;
  int32_t nall = 0;
  int32_t cap_nall = 0;
  int32_t cap_ghosts = 0;
  int32_t cap_cells = 0;
  int32_t cap_edges = 0;

  std::vector<std::string> species_names;
  std::vector<int32_t> h_atom_species;
  std::vector<int32_t> h_atom_ids;
  std::vector<double> h_mass;

  double lo[3] = {0.0, 0.0, 0.0};
  double box[3] = {100.0, 100.0, 100.0};
  double tilt[3] = {0.0, 0.0, 0.0};
  int32_t pbc[3] = {1, 1, 1};
  gmd::GmdBox cell = gmd::GmdBox::ortho(lo, box, pbc);
  double skin = 1.0;

  void sync_cell() {
    cell = gmd::GmdBox::make(lo, box, tilt, pbc);
  }

  void sync_arrays_from_cell() {
    for (int a = 0; a < 3; ++a) lo[a] = cell.lo[a];
    box[0] = cell.lx;
    box[1] = cell.ly;
    box[2] = cell.lz;
    tilt[0] = cell.xy;
    tilt[1] = cell.xz;
    tilt[2] = cell.yz;
  }
  double ghost_rcut = 0.0;       // max cutoff across all models + nonbonded
  double engine_csr_rcut = 0.0;  // max cutoff requiring engine CSR
  bool need_engine_csr = false;
  bool single_model_direct_types = false;
  int32_t n_vsites = 0;

#ifdef GMD_HAS_CUDA
  int32_t n_img[3] = {0, 0, 0};
  int32_t nc[3] = {1, 1, 1};
  double cell_origin[3] = {};
  double inv_cell_h[3] = {};

  std::vector<LoadedBundle> models;

  // Device local-atom buffers [nlocal]
  double* d_v = nullptr;
  double* d_x_hold = nullptr;
  double* d_mass = nullptr;
  double* d_inv_mass = nullptr;
  int32_t* d_map_array = nullptr;
  int32_t* d_ghost_counts = nullptr;
  int32_t* d_ghost_off = nullptr;
  int32_t* d_nlist_cnt = nullptr;
  int32_t* d_row_ptr = nullptr;

  // Device local + ghost buffers [cap_nall]
  double* d_x = nullptr;
  double* d_f = nullptr;
  int32_t* d_sys_type = nullptr;  // directly holds model-0 type when single_model_direct_types
  int32_t* d_tag = nullptr;
  int32_t* d_atom_cell = nullptr;
  float4* d_cell_x4 = nullptr;

  // Ghost metadata [cap_ghosts]
  int32_t* d_ghost_owner = nullptr;
  int4* d_ghost_shift = nullptr;

  // Cell-list & CSR neighbor list
  int32_t* d_cell_counts = nullptr;
  int32_t* d_cell_start = nullptr;
  int32_t* d_cell_write = nullptr;
  int32_t* d_col_idx = nullptr;
  int32_t total_edges = 0;

  // Optional GPU molecular topology & nonbonded buffers
  bool has_topology = false;
  int32_t n_bonds = 0;
  int32_t* d_bond_atoms = nullptr;
  double* d_bond_params = nullptr;

  int32_t n_angles = 0;
  int32_t* d_angle_atoms = nullptr;
  double* d_angle_params = nullptr;

  int32_t n_dihedrals = 0;
  int32_t* d_dih_atoms = nullptr;
  double* d_dih_params = nullptr;

  int32_t n_urey_bradley = 0;
  int32_t* d_ub_atoms = nullptr;
  double* d_ub_params = nullptr;

  int32_t n_impropers = 0;
  int32_t* d_imp_atoms = nullptr;
  double* d_imp_params = nullptr;

  int32_t n_cmaps = 0;
  int32_t cmap_grid_dim = 0;
  int32_t* d_cmap_atoms = nullptr;
  double* d_cmap_tables = nullptr;

  int32_t n_quartic_bonds = 0;
  int32_t* d_qbond_atoms = nullptr;
  double* d_qbond_params = nullptr;

  int32_t n_bond_angle_cross = 0;
  int32_t* d_ba_atoms = nullptr;
  double* d_ba_params = nullptr;

  int32_t n_settle = 0;
  int32_t* d_settle_atoms = nullptr;
  double* d_settle_params = nullptr;

  int32_t n_constraints = 0;
  int32_t n_clusters = 0;
  int32_t* d_cluster_ptr = nullptr;
  int32_t* d_cluster_atoms = nullptr;
  double* d_cluster_dists = nullptr;
  double* d_x_prev = nullptr;
  double* d_cons_vir6 = nullptr;
  double* h_cons_vir6 = nullptr;

  bool enable_nonbonded = false;
  int32_t coul_method = GMD_COUL_DSF;
  double pme_grid_spacing = 1.0;
  int32_t disp_lrc = 0;
  double lrc_c6_sum = 0.0;
  double lrc_c12_sum = 0.0;
  double nb_rcut = 10.0;
  double coul_alpha = 0.20;
  int32_t comb_rule = GMD_COMB_RULE_LORENTZ_BERTHELOT;
  int32_t lj_form = GMD_LJ_12_6;
  double* d_q = nullptr;
  double* d_sigma = nullptr;
  double* d_epsilon = nullptr;
  int32_t* d_excl_row_ptr = nullptr;
  int32_t* d_excl_col_idx = nullptr;
  int32_t n_excl_pairs_pme = 0;
  int32_t* d_excl_pairs_pme = nullptr;
  int32_t nb_csr_n_types = 0;
  int32_t* d_nb_csr_type = nullptr;
  double* d_nb_csr_tab4 = nullptr;
  bool nb_mixed_precision = false;
  gmd::GpuClusterNbState cluster_nb;
  gmd::GpuWaterClusterNbState water_nb;
  gmd::GpuPmeState pme;
  cudaStream_t pme_stream = nullptr;
  cudaStream_t bonded_stream = nullptr;
  cudaEvent_t ev_pme_start = nullptr;
  cudaEvent_t ev_pme_done = nullptr;
  cudaEvent_t ev_bonded_done = nullptr;
  cudaGraphExec_t topo_steady_graph_exec = nullptr;
  bool topo_steady_graph_dirty = true;
  bool topo_steady_graph_disabled = false;
  gmd::GmdBox topo_steady_graph_cell{};
  cudaGraphExec_t topo_whole_step_graph_exec = nullptr;
  bool topo_whole_step_dirty = true;
  bool topo_whole_step_disabled = false;
  int topo_whole_step_mode = -1;  // 0=NVE, 1=Langevin, 2=CSVR
  double topo_whole_step_dt = 0.0;
  double topo_whole_step_p1 = 0.0;
  double topo_whole_step_p2 = 0.0;
  uint64_t topo_whole_step_seed = 0;
  // Device-resident cell & effective half-skin^2 updated via a 200-byte async H2D copy on
  // NPT barostat steps so `topo_whole_step_graph_exec` NEVER re-captures or re-instantiates
  // when the simulation box rescales between neighbor rebuilds.
  struct GmdStepCellDev {
    gmd::GmdBox cell;
    double eff_half_skin_sq;
  };
  GmdStepCellDev* d_step_cell = nullptr;
  // Reference cell & periodic image bounds captured at the last full neighbor rebuild,
  // enabling skin-aware NPT stepping without forced rebuilds on small barostat strains.
  gmd::GmdBox cell_hold{};
  int32_t n_img_hold[3] = {0, 0, 0};
  bool has_cell_hold = false;
  bool grid_dirty = true;

  void upload_step_cell(double eff_hs_sq) {
    if (d_step_cell) {
      // Stage through a stack-local pageable struct: for ~176 bytes CUDA copies into its
      // host command buffer synchronously before returning, preventing pinned-buffer races
      // across consecutive async updates with zero GPU stream stall.
      GmdStepCellDev tmp{};
      tmp.cell = cell;
      tmp.eff_half_skin_sq = eff_hs_sq;
      GMD_CUDA_TRY(cudaMemcpyAsync(d_step_cell, &tmp, sizeof(GmdStepCellDev),
                                   cudaMemcpyHostToDevice, stream));
    }
    if (coul_method == GMD_COUL_PME && pme.plans_ready && pme.mixed_precision) {
      pme.refresh_g_cache(cell, stream);
    }
  }
  uint64_t* d_thermo_rng_step = nullptr;
  double* d_csvr_alpha = nullptr;
  std::vector<double> h_q;  // Host copy of atomic charges for QM/MM embedding

  // Optional native QM/MM electrostatic-embedding manager & GPU-resident APCE buffers
  gmd::qmmm::QmmmManager qmmm;
  int32_t* d_qmmm_atoms = nullptr;
  uint8_t* d_qmmm_is_qm_or_link = nullptr;
  int32_t* d_qmmm_link_qm_local = nullptr;
  int32_t* d_qmmm_link_qm_sys = nullptr;
  int32_t* d_qmmm_link_mm_sys = nullptr;
  double* d_qmmm_link_u = nullptr;
  double* d_qmmm_link_r = nullptr;
  double* d_qmmm_link_alpha = nullptr;
  double* d_qmmm_max_rad = nullptr;
  double* d_qmmm_qm_x = nullptr;
  double* d_qmmm_qm_q = nullptr;
  double* d_qmmm_phi = nullptr;
  double* d_qmmm_efield = nullptr;
  double* d_qmmm_shift_ha = nullptr;
  double* d_qmmm_resp_ha = nullptr;
  double* d_qmmm_f_qm_ha = nullptr;
  double* d_qmmm_f_qm_ev = nullptr;
  int32_t* d_qmmm_mm_count = nullptr;
  int32_t* h_qmmm_mm_count = nullptr;
  int32_t* d_qmmm_mm_idx = nullptr;
  double* d_qmmm_mm_x = nullptr;
  double* d_qmmm_mm_q = nullptr;
  double* d_qmmm_f_mm_ha = nullptr;
  int32_t cap_qmmm_f_mm = 0;
  double* d_qmmm_ewald_kx = nullptr;
  double* d_qmmm_ewald_ky = nullptr;
  double* d_qmmm_ewald_kz = nullptr;
  double* d_qmmm_ewald_2c = nullptr;
  double* d_qmmm_ewald_cos = nullptr;
  double* d_qmmm_ewald_sin = nullptr;
  double* d_qmmm_ewald_sc = nullptr;
  double* d_qmmm_ewald_ss = nullptr;
  int32_t cap_qmmm_ewald_k = 0;
  int32_t n_qmmm_ewald_k = 0;
  std::vector<double> h_qmmm_qm_x;
  std::vector<double> h_qmmm_mm_x;
  std::vector<double> h_qmmm_mm_q;
  std::vector<double> h_qmmm_shift_ha;
  std::vector<double> h_qmmm_resp_ha;

  int32_t n_lj_types = 0;

  int32_t* d_vsite_types = nullptr;
  int32_t* d_vsite_atoms = nullptr;
  double* d_vsite_params = nullptr;

  int32_t n_pairs14 = 0;
  int32_t* d_p14_atoms = nullptr;
  double* d_p14_params = nullptr;  // [3 * n_pairs14]: (sig_ij, s_lj * eps_ij, s_qq * kCoulombEvAng)

  // CUB scratch + device/pinned reduction scalars
  void* d_cub_tmp = nullptr;
  size_t cub_tmp_bytes = 0;
  int32_t* d_need_rebuild = nullptr;
  int32_t* h_need_rebuild = nullptr;
  double* d_ke = nullptr;
  double* h_ke = nullptr;
  double* d_ke6 = nullptr;
  double* h_ke6 = nullptr;
  int32_t* h_scalar_i32 = nullptr;
  double* d_topo_ev7 = nullptr;  // [pe, vir0..5]
  double* h_topo_ev7 = nullptr;
  double* d_fire4 = nullptr;     // [P, v2, f2, fmax]
  double* h_fire4 = nullptr;

  // Asynchronous thermo readback state: a single 13-double device accumulator
  // ([pe, vir0..5, ke0..5]) copied via cudaMemcpyAsync into a pinned ring buffer
  // and tracked with non-timing CUDA events so thermo steps never stall the GPU stream.
  static constexpr int kThermoRingSlots = 64;
  struct AsyncThermoSlot {
    cudaEvent_t ev = nullptr;
    double* h_ev13 = nullptr;
    int64_t step = 0;
    bool in_prod = false;
    bool print_line = false;
    bool has_virial = false;
    double vol = 0.0;
    double host_pe_offset = 0.0;
    double host_vir_offset[6] = {};
  };
  double* d_thermo_ev13 = nullptr;
  double* d_mlip_ev7_tmp = nullptr;
  double* h_thermo_ring_ev13 = nullptr;
  AsyncThermoSlot thermo_ring[kThermoRingSlots]{};

  bool neighbors_valid = false;
  bool owns_stream = true;
  cudaStream_t stream = nullptr;
#endif  // GMD_HAS_CUDA

  ~gmd_engine_t() { destroy(); }

#ifdef GMD_HAS_CUDA
  void update_box_grid() {
    sync_cell();
    const double r_list = ghost_rcut + skin;
    double aabb_min[3], aabb_max[3];
    cell.ghost_aabb(r_list, aabb_min, aabb_max);
    const double cell_rc = std::max(engine_csr_rcut + skin, 1.0);
    for (int a = 0; a < 3; ++a) {
      if (pbc[a] && ghost_rcut > 0.0) {
        n_img[a] = std::max(1, static_cast<int32_t>(std::ceil((r_list + 1e-6) / cell.h_perp[a])));
      } else {
        n_img[a] = 0;
      }
      cell_origin[a] = aabb_min[a];
      const double span = std::max(aabb_max[a] - aabb_min[a], 1e-3);
      nc[a] = std::max(1, static_cast<int32_t>(std::floor(span / cell_rc)));
      inv_cell_h[a] = static_cast<double>(nc[a]) / span;
    }
    const int32_t ncells = nc[0] * nc[1] * nc[2];
    if (need_engine_csr) {
      ensure_cell_cap(ncells);
      ensure_cub_cap(std::max(nlocal + 1, ncells + 1));
    } else {
      ensure_cub_cap(nlocal + 1);
    }
    grid_dirty = false;
  }

  void snapshot_cell_hold() {
    cell_hold = cell;
    const double r_list = ghost_rcut + skin;
    const double r_list_w = water_nb.active ? (nb_rcut + 2.0 * water_nb.r_oh + skin) : 0.0;
    const double r_max = std::max(r_list, r_list_w);
    for (int a = 0; a < 3; ++a) {
      if (pbc[a] && r_max > 0.0) {
        const int32_t req =
            std::max<int32_t>(1, static_cast<int32_t>(std::ceil((r_max + 1e-6) / cell.h_perp[a])));
        n_img_hold[a] = std::max(n_img[a], req);
      } else {
        n_img_hold[a] = 0;
      }
    }
    has_cell_hold = true;
  }

  double compute_cell_shift_delta(bool& image_count_grew) const {
    image_count_grew = false;
    if (!has_cell_hold) {
      image_count_grew = true;
      return 1e30;
    }
    const double r_list = ghost_rcut + skin;
    const double r_list_w = water_nb.active ? (nb_rcut + 2.0 * water_nb.r_oh + skin) : 0.0;
    const double r_max = std::max(r_list, r_list_w);
    for (int a = 0; a < 3; ++a) {
      if (pbc[a] && r_max > 0.0) {
        const int32_t req =
            std::max<int32_t>(1, static_cast<int32_t>(std::ceil((r_max + 1e-6) / cell.h_perp[a])));
        if (req > n_img_hold[a]) image_count_grew = true;
      }
    }
    return gmd::compute_box_shift_delta(cell, cell_hold, n_img_hold);
  }

  void ensure_cub_cap(int32_t max_items) {
    size_t need = 0;
    GMD_CUDA_TRY(cub::DeviceScan::ExclusiveSum(nullptr, need, static_cast<int32_t*>(nullptr),
                                               static_cast<int32_t*>(nullptr), max_items));
    if (need > cub_tmp_bytes) {
      if (d_cub_tmp) cudaFree(d_cub_tmp);
      cub_tmp_bytes = std::max<size_t>(need, 4096);
      GMD_CUDA_TRY(cudaMalloc(&d_cub_tmp, cub_tmp_bytes));
    }
  }

  void ensure_cell_cap(int32_t ncells) {
    if (ncells <= cap_cells) return;
    if (d_cell_counts) cudaFree(d_cell_counts);
    if (d_cell_start) cudaFree(d_cell_start);
    if (d_cell_write) cudaFree(d_cell_write);
    cap_cells = ncells + 64;
    GMD_CUDA_TRY(cudaMalloc(&d_cell_counts, static_cast<size_t>(cap_cells + 1) * sizeof(int32_t)));
    GMD_CUDA_TRY(cudaMalloc(&d_cell_start, static_cast<size_t>(cap_cells + 1) * sizeof(int32_t)));
    GMD_CUDA_TRY(cudaMalloc(&d_cell_write, static_cast<size_t>(cap_cells + 1) * sizeof(int32_t)));
  }

  void ensure_nall_cap(int32_t req_nall, bool preserve_local) {
    if (req_nall <= cap_nall) return;
    const int32_t new_cap = req_nall + req_nall / 4 + 256;
    double* nx = nullptr;
    double* nf = nullptr;
    int32_t* ntype = nullptr;
    int32_t* ntag = nullptr;
    int32_t* nac = nullptr;
    float4* ncx4 = nullptr;
    GMD_CUDA_TRY(cudaMalloc(&nx, static_cast<size_t>(new_cap) * 3 * sizeof(double)));
    GMD_CUDA_TRY(cudaMalloc(&nf, static_cast<size_t>(new_cap) * 3 * sizeof(double)));
    GMD_CUDA_TRY(cudaMalloc(&ntype, static_cast<size_t>(new_cap) * sizeof(int32_t)));
    GMD_CUDA_TRY(cudaMalloc(&ntag, static_cast<size_t>(new_cap) * sizeof(int32_t)));
    if (need_engine_csr) {
      GMD_CUDA_TRY(cudaMalloc(&nac, static_cast<size_t>(new_cap) * sizeof(int32_t)));
      GMD_CUDA_TRY(cudaMalloc(&ncx4, static_cast<size_t>(new_cap) * sizeof(float4)));
    }
    if (preserve_local && d_x) {
      GMD_CUDA_TRY(cudaMemcpyAsync(nx, d_x, static_cast<size_t>(nlocal) * 3 * sizeof(double),
                                   cudaMemcpyDeviceToDevice, stream));
      GMD_CUDA_TRY(cudaMemcpyAsync(ntype, d_sys_type,
                                   static_cast<size_t>(nlocal) * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, stream));
      GMD_CUDA_TRY(cudaMemcpyAsync(ntag, d_tag, static_cast<size_t>(nlocal) * sizeof(int32_t),
                                   cudaMemcpyDeviceToDevice, stream));
      GMD_CUDA_TRY(cudaStreamSynchronize(stream));
    }
    if (d_x) cudaFree(d_x);
    if (d_f) cudaFree(d_f);
    if (d_sys_type) cudaFree(d_sys_type);
    if (d_tag) cudaFree(d_tag);
    if (d_atom_cell) cudaFree(d_atom_cell);
    if (d_cell_x4) cudaFree(d_cell_x4);
    d_x = nx;
    d_f = nf;
    d_sys_type = ntype;
    d_tag = ntag;
    d_atom_cell = nac;
    d_cell_x4 = ncx4;
    cap_nall = new_cap;

    if (!single_model_direct_types) {
      for (auto& m : models) {
        if (m.has_subset) continue;
        if (m.d_model_type) cudaFree(m.d_model_type);
        GMD_CUDA_TRY(cudaMalloc(&m.d_model_type, static_cast<size_t>(cap_nall) * sizeof(int32_t)));
      }
    }
  }

  void ensure_ghost_cap(int32_t req_ghosts) {
    if (req_ghosts <= cap_ghosts) return;
    if (d_ghost_owner) cudaFree(d_ghost_owner);
    if (d_ghost_shift) cudaFree(d_ghost_shift);
    cap_ghosts = req_ghosts + req_ghosts / 4 + 256;
    GMD_CUDA_TRY(cudaMalloc(&d_ghost_owner, static_cast<size_t>(cap_ghosts) * sizeof(int32_t)));
    GMD_CUDA_TRY(cudaMalloc(&d_ghost_shift, static_cast<size_t>(cap_ghosts) * sizeof(int4)));
  }

  void ensure_edge_cap(int32_t req_edges) {
    if (req_edges <= cap_edges) return;
    if (d_col_idx) cudaFree(d_col_idx);
    cap_edges = req_edges + req_edges / 4 + 1024;
    GMD_CUDA_TRY(cudaMalloc(&d_col_idx, static_cast<size_t>(cap_edges) * sizeof(int32_t)));
  }

  void destroy_topo_graph() {
    if (topo_steady_graph_exec) {
      cudaGraphExecDestroy(topo_steady_graph_exec);
      topo_steady_graph_exec = nullptr;
    }
    if (topo_whole_step_graph_exec) {
      cudaGraphExecDestroy(topo_whole_step_graph_exec);
      topo_whole_step_graph_exec = nullptr;
    }
    topo_steady_graph_dirty = true;
    topo_whole_step_dirty = true;
  }

  void invalidate_topo_graph() {
    topo_steady_graph_dirty = true;
    topo_whole_step_dirty = true;
  }

  static bool boxes_equal(const gmd::GmdBox& a, const gmd::GmdBox& b) {
    return a.lo[0] == b.lo[0] && a.lo[1] == b.lo[1] && a.lo[2] == b.lo[2] &&
           a.lx == b.lx && a.ly == b.ly && a.lz == b.lz &&
           a.xy == b.xy && a.xz == b.xz && a.yz == b.yz &&
           a.pbc[0] == b.pbc[0] && a.pbc[1] == b.pbc[1] && a.pbc[2] == b.pbc[2];
  }

  void rebuild_neighbors(bool solute_only = false) {
    invalidate_topo_graph();
    if (!solute_only && grid_dirty) {
      update_box_grid();
    } else {
      sync_cell();
    }
    const double r_list = ghost_rcut + skin;
    const int blk_n = (nlocal + 255) / 256;

    // Fast path for specialized W3-W3 + S-S + S-W decomposed classical SPFP engine:
    // molecule-coherent PBC wrapping keeps every water intact and avoids atom-level ghost halos.
    if (water_nb.active) {
      if (solute_only && water_nb.has_water_grid && n_vsites == 0 && models.empty() &&
          !qmmm.active && boxes_equal(water_nb.cached_w_cell, cell)) {
        water_nb.wrap_and_hold_solute_only(cell, d_x, d_x_hold, d_tag, stream);
        GMD_CUDA_TRY(cudaMemsetAsync(d_need_rebuild, 0, sizeof(int32_t), stream));
        nall = nlocal;
        if (water_nb.rebuild_solute_only(cell, nb_rcut, skin, d_x, d_q,
                                         cluster_nb.d_nb_atom_type, d_excl_row_ptr,
                                         d_excl_col_idx, h_scalar_i32, stream)) {
          total_edges = -1;
          neighbors_valid = true;
          return;
        }
      }
      water_nb.wrap_and_hold(cell, d_x, d_x_hold, d_tag, stream);
      GMD_CUDA_TRY(cudaMemsetAsync(d_need_rebuild, 0, sizeof(int32_t), stream));
      nall = nlocal;
      water_nb.rebuild(cell, nb_rcut, skin, d_x, d_q, cluster_nb.d_nb_atom_type,
                       d_excl_row_ptr, d_excl_col_idx, h_scalar_i32, stream);
      total_edges = -1;
      neighbors_valid = true;
      snapshot_cell_hold();
      return;
    }

    // 1. Wrap periodic coordinates & snapshot x_hold, then place virtual sites.
    gmd::wrap_and_hold_kernel<<<blk_n, 256, 0, stream>>>(
        nlocal, cell, d_x, d_x_hold, d_tag);
    if (n_vsites > 0) {
      const int32_t pmask = (cell.pbc[0] ? 1 : 0) | (cell.pbc[1] ? 2 : 0) | (cell.pbc[2] ? 4 : 0);
      GMD_CUDA_TRY(gmd::compiled_frames::launch_place_virtual_sites(
          n_vsites, /*update_hold=*/1, &cell.lx, &cell.inv_lx, pmask, nullptr,
          d_vsite_types, d_vsite_atoms, d_vsite_params, d_x, d_x_hold, stream));
    }
    GMD_CUDA_TRY(cudaMemsetAsync(d_need_rebuild, 0, sizeof(int32_t), stream));

    // 2. Build periodic ghost halo when PBC and cutoff > 0.
    int32_t nghost = 0;
    if (ghost_rcut > 0.0 && (n_img[0] > 0 || n_img[1] > 0 || n_img[2] > 0)) {
      GMD_CUDA_TRY(cudaMemsetAsync(d_ghost_counts + nlocal, 0, sizeof(int32_t), stream));
      gmd::ghosts_kernel<false><<<blk_n, 256, 0, stream>>>(
          nlocal, cell, n_img[0], n_img[1], n_img[2], r_list, d_x,
          nullptr, nullptr, d_ghost_counts, nullptr, nullptr);

      size_t tmp_bytes = cub_tmp_bytes;
      GMD_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
          d_cub_tmp, tmp_bytes, d_ghost_counts, d_ghost_off, nlocal + 1, stream));
      GMD_CUDA_TRY(cudaMemcpyAsync(h_scalar_i32, d_ghost_off + nlocal, sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
      GMD_CUDA_TRY(cudaStreamSynchronize(stream));
      nghost = *h_scalar_i32;

      nall = nlocal + nghost;
      ensure_nall_cap(nall, /*preserve_local=*/true);
      ensure_ghost_cap(nghost);

      if (nghost > 0) {
        gmd::ghosts_kernel<true><<<blk_n, 256, 0, stream>>>(
            nlocal, cell, n_img[0], n_img[1], n_img[2], r_list,
            d_x, d_sys_type, d_tag, d_ghost_off, d_ghost_owner, d_ghost_shift);
      }
    } else {
      nall = nlocal;
    }

    if (!single_model_direct_types && !models.empty()) {
      const int blk_all = (nall + 255) / 256;
      for (auto& m : models) {
        if (m.has_subset || m.dprc_mode) continue;
        gmd::remap_model_types_kernel<<<blk_all, 256, 0, stream>>>(
            nall, d_sys_type, m.d_sys_to_model, m.d_model_type);
      }
    }

    if (cluster_nb.active) {
      cluster_nb.rebuild(nlocal, nall, cell, nb_rcut + skin, d_x, d_tag, d_q,
                         d_excl_row_ptr, d_excl_col_idx, h_scalar_i32, stream);
    }

    if (!need_engine_csr) {
      total_edges = -1;
      neighbors_valid = true;
      snapshot_cell_hold();
      return;
    }

    // 3. Build engine O(N) 3D cell-list CSR neighbor list over [0..nall).
    const int32_t ncells = nc[0] * nc[1] * nc[2];
    const int blk_all = (nall + 255) / 256;
    GMD_CUDA_TRY(cudaMemsetAsync(d_cell_counts, 0,
                                 static_cast<size_t>(ncells + 1) * sizeof(int32_t), stream));
    gmd::count_cells_kernel<<<blk_all, 256, 0, stream>>>(
        nall, cell_origin[0], cell_origin[1], cell_origin[2],
        inv_cell_h[0], inv_cell_h[1], inv_cell_h[2],
        nc[0], nc[1], nc[2], d_x, d_atom_cell, d_cell_counts);

    size_t tmp_bytes = cub_tmp_bytes;
    GMD_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
        d_cub_tmp, tmp_bytes, d_cell_counts, d_cell_start, ncells + 1, stream));
    GMD_CUDA_TRY(cudaMemcpyAsync(d_cell_write, d_cell_start,
                                 static_cast<size_t>(ncells) * sizeof(int32_t),
                                 cudaMemcpyDeviceToDevice, stream));
    gmd::scatter_cells_kernel<<<blk_all, 256, 0, stream>>>(
        nall, d_x, d_atom_cell, d_cell_write, d_cell_x4);

    const float r_csr_f = static_cast<float>(engine_csr_rcut + skin) + 1e-3f;
    const float r_csr_sq_f = r_csr_f * r_csr_f;
    GMD_CUDA_TRY(cudaMemsetAsync(d_nlist_cnt + nlocal, 0, sizeof(int32_t), stream));
    if (nlocal <= 512) {
      gmd::nlist_warp_kernel<1, false><<<nlocal, 32, 0, stream>>>(
          nlocal, nc[0], nc[1], nc[2], r_csr_sq_f,
          d_x, d_atom_cell, d_cell_start, d_cell_x4, d_nlist_cnt, nullptr);
    } else {
      const int blk_w = (nlocal + 3) / 4;
      gmd::nlist_warp_kernel<4, false><<<blk_w, 128, 0, stream>>>(
          nlocal, nc[0], nc[1], nc[2], r_csr_sq_f,
          d_x, d_atom_cell, d_cell_start, d_cell_x4, d_nlist_cnt, nullptr);
    }

    tmp_bytes = cub_tmp_bytes;
    GMD_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
        d_cub_tmp, tmp_bytes, d_nlist_cnt, d_row_ptr, nlocal + 1, stream));
    GMD_CUDA_TRY(cudaMemcpyAsync(h_scalar_i32, d_row_ptr + nlocal, sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream));
    GMD_CUDA_TRY(cudaStreamSynchronize(stream));
    total_edges = *h_scalar_i32;

    ensure_edge_cap(total_edges);
    if (total_edges > 0) {
      if (nlocal <= 512) {
        gmd::nlist_warp_kernel<1, true><<<nlocal, 32, 0, stream>>>(
            nlocal, nc[0], nc[1], nc[2], r_csr_sq_f,
            d_x, d_atom_cell, d_cell_start, d_cell_x4, d_row_ptr, d_col_idx);
      } else {
        const int blk_w = (nlocal + 3) / 4;
        gmd::nlist_warp_kernel<4, true><<<blk_w, 128, 0, stream>>>(
            nlocal, nc[0], nc[1], nc[2], r_csr_sq_f,
            d_x, d_atom_cell, d_cell_start, d_cell_x4, d_row_ptr, d_col_idx);
      }
    }
    neighbors_valid = true;
    snapshot_cell_hold();
  }

  gqc_mlip_cuda_nlist_view_t make_view(const LoadedBundle& m, int32_t ago,
                                       bool compute_e, bool compute_v) const {
    gqc_mlip_cuda_nlist_view_t nv{};
    nv.nlocal = nlocal;
    nv.nall = nall;
    nv.inum = nlocal;
    nv.d_ilist = nullptr;
    nv.d_numneigh = nullptr;
    if (m.use_cell_auto) {
      nv.d_neighbors = nullptr;
      nv.d_row_ptr = nullptr;
      nv.neigh_stride = static_cast<int32_t>(std::llround(std::max(0.0, skin) * 1000.0));
      nv.neigh_layout = GQC_MLIP_NLIST_LAYOUT_CELL_AUTO;
    } else {
      nv.d_neighbors = d_col_idx;
      nv.d_row_ptr = d_row_ptr;
      nv.neigh_stride = total_edges;
      nv.neigh_layout = GQC_MLIP_NLIST_LAYOUT_CSR;
    }
    nv.neigh_mask = 0;
    nv.d_x = d_x;
    nv.x_is_f32 = 0;
    nv.d_type = single_model_direct_types ? d_sys_type : m.d_model_type;
    nv.d_type_remap = nullptr;
    nv.type_remap_len = 0;
    nv.d_tag = d_tag;
    nv.d_map_array = d_map_array;
    nv.tag_size = static_cast<int32_t>(sizeof(int32_t));
    nv.map_tag_max = nlocal;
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

  void sync_vsites_and_ghosts_before_eval(const gmd::GmdBox* d_cell = nullptr) {
    if (water_nb.active) {
      GMD_CUDA_TRY(cudaMemsetAsync(d_f, 0, static_cast<size_t>(nlocal) * 3 * sizeof(double),
                                   stream));
      return;
    }
    const gmd::GmdBox cell_arg = (d_cell != nullptr) ? gmd::GmdBox{} : cell;
    if (n_vsites > 0) {
      const double* cell_h6 = (d_cell != nullptr) ? nullptr : &cell.lx;
      const double* cell_hinv6 = (d_cell != nullptr) ? nullptr : &cell.inv_lx;
      const int32_t pmask = (cell.pbc[0] ? 1 : 0) | (cell.pbc[1] ? 2 : 0) | (cell.pbc[2] ? 4 : 0);
      const double* d_cell_h12 = (d_cell != nullptr) ? &d_cell->lx : nullptr;
      GMD_CUDA_TRY(gmd::compiled_frames::launch_place_virtual_sites(
          n_vsites, /*update_hold=*/0, cell_h6, cell_hinv6, pmask, d_cell_h12,
          d_vsite_types, d_vsite_atoms, d_vsite_params, d_x, nullptr, stream));
    }
    const int blk_all = (nall + 255) / 256;
    gmd::update_ghosts_and_zero_f_kernel<<<blk_all, 256, 0, stream>>>(
        nlocal, nall, cell_arg, d_ghost_owner, d_ghost_shift, d_x, d_f, d_cell);
  }

  double compute_dispersion_lrc(double& vir_diag_add) const {
    vir_diag_add = 0.0;
    if (!disp_lrc || !enable_nonbonded || nb_rcut <= 0.0) return 0.0;
    const double vol = box[0] * box[1] * box[2];
    const double rc3 = nb_rcut * nb_rcut * nb_rcut;
    if (lj_form == GMD_LJ_9_6) {
      const double rc6 = rc3 * rc3;
      const double e_lrc =
          (2.0 * gmd::kPi / vol) * (lrc_c12_sum / (6.0 * rc6) - lrc_c6_sum / (3.0 * rc3));
      const double w_tot =
          (4.0 * gmd::kPi / vol) * (0.75 * lrc_c12_sum / rc6 - lrc_c6_sum / rc3);
      vir_diag_add = w_tot / 3.0;
      return e_lrc;
    }
    const double rc9 = rc3 * rc3 * rc3;
    const double e_lrc =
        (2.0 * gmd::kPi / vol) * (lrc_c12_sum / (9.0 * rc9) - lrc_c6_sum / (3.0 * rc3));
    const double w_tot =
        (4.0 * gmd::kPi / vol) * (2.0 * lrc_c12_sum / (9.0 * rc9) - lrc_c6_sum / (3.0 * rc3));
    vir_diag_add = w_tot / 3.0;
    return e_lrc;
  }

  bool has_constraints() const { return n_settle > 0 || n_clusters > 0; }

  int64_t constrained_ndof() const {
    const int32_t n_real = std::max<int32_t>(1, nlocal - n_vsites);
    const int64_t c_dof = 3LL * n_settle + static_cast<int64_t>(n_constraints);
    return std::max<int64_t>(1, 3LL * n_real - 3LL - c_dof);
  }

  // Returns true when the skin displacement check was fused into SETTLE + solute-subset check
  // (avoiding a separate full-system `check_skin_rebuild_kernel` pass over all 65k atoms).
  bool apply_position_constraints(bool update_vel,
                                  double dt_ps,
                                  bool need_v,
                                  const gmd::GmdBox* d_cell = nullptr,
                                  bool fuse_skin_check = false,
                                  double half_skin_sq = 0.0,
                                  const double* d_half_skin_sq = nullptr) {
    if (!has_constraints()) return false;
    double* d_cvir = nullptr;
    if (need_v && update_vel && dt_ps > 0.0) {
      GMD_CUDA_TRY(cudaMemsetAsync(d_cons_vir6, 0, 6 * sizeof(double), stream));
      d_cvir = d_cons_vir6;
    }
    const double* cell_h6 = (d_cell != nullptr) ? nullptr : &cell.lx;
    const double* cell_hinv6 = (d_cell != nullptr) ? nullptr : &cell.inv_lx;
    const double* d_cell_h12 = (d_cell != nullptr) ? &d_cell->lx : nullptr;
    const int32_t pbc_mask = (cell.pbc[0] ? 1 : 0) | (cell.pbc[1] ? 2 : 0) | (cell.pbc[2] ? 4 : 0);
    const double cons_stress_pref = 2.0 * gmd::kMvv2e;
    // When water_nb is active in SPFP mode, n_settle == water_nb.n_water and all local atoms
    // partition cleanly into water (O checked inside SETTLE, H skipped) + solute (checked on
    // bonded_stream right after RATTLE while SETTLE runs concurrently on main stream).
    const bool do_fused_skin =
        fuse_skin_check && nb_mixed_precision && water_nb.active && n_settle > 0 &&
        water_nb.n_water == n_settle;
    const bool need_solute_skin = do_fused_skin && water_nb.n_solute > 0;
    const bool overlap_rattle =
        (n_settle > 0 && (n_clusters > 0 || need_solute_skin) && d_cvir == nullptr &&
         bonded_stream != nullptr);
    if (overlap_rattle) {
      GMD_CUDA_TRY(cudaEventRecord(ev_pme_start, stream));
      GMD_CUDA_TRY(cudaStreamWaitEvent(bonded_stream, ev_pme_start, 0));
    }
    if (n_settle > 0) {
      if (nb_mixed_precision) {
        GMD_CUDA_TRY(gmd::compiled_constraints::launch_rigid_triangle_pos_fp32_local_frame(
            n_settle, update_vel ? 1 : 0, dt_ps, cons_stress_pref,
            cell_h6, cell_hinv6, pbc_mask, d_cell_h12,
            d_settle_atoms, d_settle_params, d_mass, d_x_prev, d_x, d_v, d_cvir,
            do_fused_skin ? d_x_hold : nullptr, half_skin_sq, d_half_skin_sq,
            do_fused_skin ? d_need_rebuild : nullptr, 1, stream));
      } else {
        GMD_CUDA_TRY(gmd::compiled_constraints::launch_rigid_triangle_pos_fp64(
            n_settle, update_vel ? 1 : 0, dt_ps, cons_stress_pref,
            cell_h6, cell_hinv6, pbc_mask, d_cell_h12,
            d_settle_atoms, d_settle_params, d_mass, d_x_prev, d_x, d_v, d_cvir,
            nullptr, 0.0, nullptr, nullptr, 1, stream));
      }
    }
    cudaStream_t r_stream = overlap_rattle ? bonded_stream : stream;
    if (n_clusters > 0) {
      if (nb_mixed_precision) {
        GMD_CUDA_TRY(gmd::compiled_constraints::launch_distance_graph_pos_fp32_local_frame(
            n_clusters, update_vel ? 1 : 0, dt_ps, cons_stress_pref, 1e-5, 128,
            cell_h6, cell_hinv6, pbc_mask, d_cell_h12,
            d_cluster_ptr, d_cluster_atoms, d_cluster_dists,
            d_inv_mass, d_x_prev, d_x, d_v, d_cvir, r_stream));
      } else {
        GMD_CUDA_TRY(gmd::compiled_constraints::launch_distance_graph_pos_fp64(
            n_clusters, update_vel ? 1 : 0, dt_ps, cons_stress_pref, 1e-11, 128,
            cell_h6, cell_hinv6, pbc_mask, d_cell_h12,
            d_cluster_ptr, d_cluster_atoms, d_cluster_dists,
            d_inv_mass, d_x_prev, d_x, d_v, d_cvir, r_stream));
      }
    }
    if (need_solute_skin) {
      gmd::check_skin_rebuild_solute_kernel<<<(water_nb.n_solute + 255) / 256, 256, 0, r_stream>>>(
          water_nb.n_solute, half_skin_sq, water_nb.d_solute_atoms, d_inv_mass,
          d_x_hold, d_x, d_need_rebuild, d_half_skin_sq);
    }
    if (overlap_rattle) {
      GMD_CUDA_TRY(cudaEventRecord(ev_bonded_done, bonded_stream));
      GMD_CUDA_TRY(cudaStreamWaitEvent(stream, ev_bonded_done, 0));
    }
    return do_fused_skin;
  }

  void apply_velocity_constraints(const gmd::GmdBox* d_cell = nullptr) {
    if (!has_constraints()) return;
    const double* cell_h6 = (d_cell != nullptr) ? nullptr : &cell.lx;
    const double* cell_hinv6 = (d_cell != nullptr) ? nullptr : &cell.inv_lx;
    const double* d_cell_h12 = (d_cell != nullptr) ? &d_cell->lx : nullptr;
    const int32_t pbc_mask = (cell.pbc[0] ? 1 : 0) | (cell.pbc[1] ? 2 : 0) | (cell.pbc[2] ? 4 : 0);
    const bool overlap_rattle =
        (n_settle > 0 && n_clusters > 0 && bonded_stream != nullptr);
    if (overlap_rattle) {
      GMD_CUDA_TRY(cudaEventRecord(ev_pme_start, stream));
      GMD_CUDA_TRY(cudaStreamWaitEvent(bonded_stream, ev_pme_start, 0));
    }
    if (n_settle > 0) {
      if (nb_mixed_precision) {
        GMD_CUDA_TRY(gmd::compiled_constraints::launch_rigid_triangle_vel_fp32_local_frame(
            n_settle, cell_h6, cell_hinv6, pbc_mask, d_cell_h12,
            d_settle_atoms, d_inv_mass, d_x, d_v, stream));
      } else {
        GMD_CUDA_TRY(gmd::compiled_constraints::launch_rigid_triangle_vel_fp64(
            n_settle, cell_h6, cell_hinv6, pbc_mask, d_cell_h12,
            d_settle_atoms, d_inv_mass, d_x, d_v, stream));
      }
    }
    if (n_clusters > 0) {
      cudaStream_t r_stream = overlap_rattle ? bonded_stream : stream;
      if (nb_mixed_precision) {
        GMD_CUDA_TRY(gmd::compiled_constraints::launch_distance_graph_vel_fp32_local_frame(
            n_clusters, 1e-5, 128, cell_h6, cell_hinv6, pbc_mask, d_cell_h12,
            d_cluster_ptr, d_cluster_atoms, d_cluster_dists, d_inv_mass, d_x, d_v, r_stream));
      } else {
        GMD_CUDA_TRY(gmd::compiled_constraints::launch_distance_graph_vel_fp64(
            n_clusters, 1e-11, 128, cell_h6, cell_hinv6, pbc_mask, d_cell_h12,
            d_cluster_ptr, d_cluster_atoms, d_cluster_dists, d_inv_mass, d_x, d_v, r_stream));
      }
    }
    if (overlap_rattle) {
      GMD_CUDA_TRY(cudaEventRecord(ev_bonded_done, bonded_stream));
      GMD_CUDA_TRY(cudaStreamWaitEvent(stream, ev_bonded_done, 0));
    }
  }

  void project_initial_positions() {
    if (!has_constraints()) return;
    GMD_CUDA_TRY(cudaMemcpyAsync(d_x_prev, d_x, static_cast<size_t>(nlocal) * 3 * sizeof(double),
                                 cudaMemcpyDeviceToDevice, stream));
    apply_position_constraints(/*update_vel=*/false, 0.0, /*need_v=*/false);
    if (n_vsites > 0) {
      const int32_t pmask = (cell.pbc[0] ? 1 : 0) | (cell.pbc[1] ? 2 : 0) | (cell.pbc[2] ? 4 : 0);
      GMD_CUDA_TRY(gmd::compiled_frames::launch_place_virtual_sites(
          n_vsites, /*update_hold=*/0, &cell.lx, &cell.inv_lx, pmask, nullptr,
          d_vsite_types, d_vsite_atoms, d_vsite_params, d_x, nullptr, stream));
    }
  }

  // Evaluate total potential energy, forces into d_f, and optional 6-component virial.
  // When `!need_e && !need_v`, executes 100% asynchronously on `stream` with ZERO host sync!
  // For pure classical topology MD on steady-state steps (`ago > 0 && !need_e && !need_v`),
  // captures the entire multi-stream force graph (bonded + 1-4 + NBNxM + overlapped cuFFT PME
  // + virtual-site redistribution) into a reusable `cudaGraphExec_t` so each step launches
  // with a single driver call.
  void evaluate_potential(int32_t ago, bool need_e, bool need_v, double* out_pe,
                          double* out_vir6) {
    if (models.empty() && has_topology && !qmmm.active && ago > 0 && !need_e && !need_v &&
        !topo_steady_graph_disabled) {
      if (topo_steady_graph_exec != nullptr && !topo_steady_graph_dirty &&
          boxes_equal(topo_steady_graph_cell, cell)) {
        GMD_CUDA_TRY(cudaGraphLaunch(topo_steady_graph_exec, stream));
        return;
      }
      const char* env_tg = std::getenv("GMD_TOPO_GRAPH");
      if (env_tg && (std::string(env_tg) == "0" || std::string(env_tg) == "false")) {
        topo_steady_graph_disabled = true;
      } else {
        double pe_cap = 0.0;
        double vir_cap[6] = {};
        double img_cap = 0.0;
        cudaError_t cap_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (cap_err == cudaSuccess) {
          try {
            evaluate_potential_pre_qmmm(ago, false, false, pe_cap, vir_cap, img_cap);
            evaluate_potential_post_qmmm(false, false, nullptr, img_cap, pe_cap, vir_cap);
          } catch (...) {
            cudaGraph_t bad_g = nullptr;
            cudaStreamEndCapture(stream, &bad_g);
            if (bad_g) cudaGraphDestroy(bad_g);
            cudaGetLastError();
            destroy_topo_graph();
            topo_steady_graph_disabled = true;
            goto fallback_direct_eval;
          }
          cudaGraph_t g = nullptr;
          cap_err = cudaStreamEndCapture(stream, &g);
          if (cap_err == cudaSuccess && g != nullptr) {
            bool ready = false;
            if (topo_steady_graph_exec != nullptr) {
              cudaGraphExecUpdateResultInfo upd_info{};
              if (cudaGraphExecUpdate(topo_steady_graph_exec, g, &upd_info) == cudaSuccess &&
                  upd_info.result == cudaGraphExecUpdateSuccess) {
                ready = true;
              } else {
                cudaGetLastError();
                destroy_topo_graph();
              }
            }
            if (!ready) {
              if (cudaGraphInstantiate(&topo_steady_graph_exec, g, nullptr, nullptr, 0) ==
                      cudaSuccess &&
                  topo_steady_graph_exec != nullptr) {
                ready = true;
              }
            }
            cudaGraphDestroy(g);
            if (ready) {
              topo_steady_graph_cell = cell;
              topo_steady_graph_dirty = false;
              GMD_CUDA_TRY(cudaGraphLaunch(topo_steady_graph_exec, stream));
              return;
            }
          } else if (g != nullptr) {
            cudaGraphDestroy(g);
          }
        }
        cudaGetLastError();
        destroy_topo_graph();
        topo_steady_graph_disabled = true;
      }
    }
  fallback_direct_eval:
    double pe_sum = 0.0;
    double vir_sum[6] = {};
    double img_alpha = 0.0;
    evaluate_potential_pre_qmmm(ago, need_e, need_v, pe_sum, vir_sum, img_alpha);
    if (qmmm.active) {
      const auto qout = qmmm.eval_qm_only(
          h_qmmm_qm_x, h_qmmm_mm_x, h_qmmm_mm_q, h_qmmm_shift_ha, h_qmmm_resp_ha);
      evaluate_potential_post_qmmm(need_e, need_v, &qout, img_alpha, pe_sum, vir_sum);
    } else {
      evaluate_potential_post_qmmm(need_e, need_v, nullptr, img_alpha, pe_sum, vir_sum);
    }
    if (out_pe) *out_pe = pe_sum;
    if (out_vir6) {
      for (int c = 0; c < 6; ++c) out_vir6[c] = vir_sum[c];
    }
  }

  // Zero-sync device-side variant for asynchronous thermo steps: GPU-resident MLIPs
  // (when compiled with gqc_mlip_cuda_eval_device_async) and classical topology kernels
  // accumulate [pe, vir6] directly into caller-zeroed `d_ev7_accum` on `stream` with
  // zero host sync, while host-side constants (PME self/bg, LRC, QM/MM, legacy .so)
  // are returned in `host_pe_out` and `host_vir_out`.
  void evaluate_potential_async_ev(int32_t ago, bool need_e, bool need_v, double* d_ev7_accum,
                                   double& host_pe_out, double host_vir_out[6],
                                   bool* out_deferred_f32_merge = nullptr) {
    double img_alpha = 0.0;
    evaluate_potential_pre_qmmm(ago, need_e, need_v, host_pe_out, host_vir_out, img_alpha,
                                d_ev7_accum, nullptr, out_deferred_f32_merge);
    if (qmmm.active) {
      const auto qout = qmmm.eval_qm_only(
          h_qmmm_qm_x, h_qmmm_mm_x, h_qmmm_mm_q, h_qmmm_shift_ha, h_qmmm_resp_ha);
      evaluate_potential_post_qmmm(need_e, need_v, &qout, img_alpha, host_pe_out, host_vir_out,
                                   d_ev7_accum);
    } else {
      evaluate_potential_post_qmmm(need_e, need_v, nullptr, img_alpha, host_pe_out, host_vir_out,
                                   d_ev7_accum);
    }
  }

  // First half of potential evaluation: MLIPs/DPRc + classical topology/PME + GPU APCE QM/MM pre-stage.
  void evaluate_potential_pre_qmmm(int32_t ago, bool need_e, bool need_v,
                                   double& pe_sum, double vir_sum[6], double& out_img_alpha,
                                   double* d_ev7_accum = nullptr,
                                   const gmd::GmdBox* d_cell = nullptr,
                                   bool* out_deferred_f32_merge = nullptr) {
    if (out_deferred_f32_merge != nullptr) *out_deferred_f32_merge = false;
    pe_sum = 0.0;
    for (int c = 0; c < 6; ++c) vir_sum[c] = 0.0;
    out_img_alpha = 0.0;

    for (auto& m : models) {
      if (m.scale == 0.0) continue;
      double pe_m = 0.0;
      double vir_m[6] = {};
      if (m.dprc_mode) {
        // Dynamic DPRc center_group halo: extract QM center + MM atoms within env_cutoff
        // unwrapped around center[0], build exact compact CSR, run AOT CUDA MLIP, scatter forces.
        GMD_CUDA_TRY(cudaMemsetAsync(m.d_dprc_count, 0, sizeof(int32_t), stream));
        gmd::dprc_unwrap_centers_kernel<<<(m.dprc_n_center + 63) / 64, 64, 0, stream>>>(
            m.dprc_n_center, cell, m.d_dprc_centers, d_x, m.d_dprc_center_x);
        gmd::dprc_select_halo_kernel<<<(nlocal + 255) / 256, 256, 0, stream>>>(
            nlocal, m.dprc_n_center, m.dprc_env_cutoff * m.dprc_env_cutoff, cell,
            d_x, m.d_dprc_center_x, m.d_dprc_is_center, m.d_dprc_types,
            m.d_dprc_count, m.d_halo_idx, m.d_halo_type, m.d_halo_x);
        GMD_CUDA_TRY(cudaMemcpyAsync(h_scalar_i32, m.d_dprc_count, sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
        GMD_CUDA_TRY(cudaStreamSynchronize(stream));
        const int32_t nhalo = *h_scalar_i32;
        if (nhalo <= 0) continue;

        const double rc_m = m.info->rcut_angstrom + 1e-4;
        const double rc_m2 = rc_m * rc_m;
        const int blk_h = (nhalo + 127) / 128;
        GMD_CUDA_TRY(cudaMemsetAsync(m.d_halo_cnt + nhalo, 0, sizeof(int32_t), stream));
        gmd::dprc_halo_csr_kernel<false><<<blk_h, 128, 0, stream>>>(
            nhalo, rc_m2, m.d_halo_x, m.d_halo_cnt, nullptr);
        ensure_cub_cap(nhalo + 1);
        size_t tmp_bytes = cub_tmp_bytes;
        GMD_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
            d_cub_tmp, tmp_bytes, m.d_halo_cnt, m.d_halo_row_ptr, nhalo + 1, stream));
        GMD_CUDA_TRY(cudaMemcpyAsync(h_scalar_i32, m.d_halo_row_ptr + nhalo, sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
        GMD_CUDA_TRY(cudaStreamSynchronize(stream));
        const int32_t halo_edges = *h_scalar_i32;
        if (halo_edges > m.cap_halo_edges) {
          if (m.d_halo_col_idx) {
            cudaFree(m.d_halo_col_idx);
            m.d_halo_col_idx = nullptr;
            m.cap_halo_edges = 0;
          }
          const int32_t new_cap = std::max(halo_edges + halo_edges / 4 + 256, 256);
          GMD_CUDA_TRY(cudaMalloc(&m.d_halo_col_idx,
                                  static_cast<size_t>(new_cap) * sizeof(int32_t)));
          m.cap_halo_edges = new_cap;
        }
        if (halo_edges > 0) {
          gmd::dprc_halo_csr_kernel<true><<<blk_h, 128, 0, stream>>>(
              nhalo, rc_m2, m.d_halo_x, m.d_halo_row_ptr, m.d_halo_col_idx);
        }
        GMD_CUDA_TRY(cudaMemsetAsync(m.d_halo_f, 0,
                                     static_cast<size_t>(nhalo) * 3 * sizeof(double), stream));

        gqc_mlip_cuda_nlist_view_t nv{};
        nv.nlocal = nhalo;
        nv.nall = nhalo;
        nv.inum = nhalo;
        nv.d_neighbors = m.d_halo_col_idx;
        nv.d_row_ptr = m.d_halo_row_ptr;
        nv.neigh_stride = halo_edges;
        nv.neigh_layout = GQC_MLIP_NLIST_LAYOUT_CSR;
        nv.d_x = m.d_halo_x;
        nv.x_is_f32 = 0;
        nv.d_type = m.d_halo_type;
        nv.d_tag = m.d_halo_tag;
        nv.d_map_array = m.d_halo_map;
        nv.tag_size = static_cast<int32_t>(sizeof(int32_t));
        nv.map_tag_max = nhalo;
        nv.coord_to_angstrom = 1.0;
        nv.energy_from_ev = 1.0;
        nv.force_from_ev_ang = 1.0;
        nv.virial_from_ev = 1.0;
        nv.ago = 0;
        nv.compute_energy = need_e ? 1 : 0;
        nv.compute_virial = need_v ? 1 : 0;
        nv.newton_pair = 0;

        // Synchronize `stream` before calling `m.eval_dev` on the default stream (nullptr):
        // AOT-compiled DPRc libraries perform dynamic offset table H2D updates (`cudaMemcpy`)
        // on the legacy default stream, which does not implicitly order with `cudaStreamNonBlocking`
        // handles when multiple concurrent windows saturate the GPU. Running the compact DPRc halo
        // evaluation on stream 0 guarantees strict hardware ordering between `cudaMemcpy` and kernels.
        GMD_CUDA_TRY(cudaStreamSynchronize(stream));
        const int32_t rc = m.eval_dev(m.handle, &nv, m.d_halo_f, nullptr,
                                      need_e ? &pe_m : nullptr,
                                      need_v ? vir_m : nullptr,
                                      nullptr);
        if (rc != 0) {
          const char* msg = m.last_err ? m.last_err(m.handle) : "unknown";
          throw std::runtime_error(gmd::format_mlip_cuda_eval_error(
              "DPRc gqc_mlip_cuda_eval_device", msg,
              m.info ? m.info->model_id : nullptr,
              m.info ? m.info->architecture : nullptr,
              m.info ? m.info->precision_mode : nullptr,
              nhalo, nhalo, -1));
        }
        GMD_CUDA_TRY(cudaStreamSynchronize(nullptr));
        gmd::scatter_add_subset_forces_kernel<<<blk_h, 128, 0, stream>>>(
            nhalo, m.scale, m.d_halo_idx, m.d_halo_f, d_f);
        if (need_e) pe_sum += m.scale * pe_m;
        if (need_v) {
          for (int c = 0; c < 6; ++c) vir_sum[c] += m.scale * vir_m[c];
        }
        continue;
      }
      if (m.has_subset && m.sub_eng) {
        auto* se = m.sub_eng;
        bool box_changed = false;
        for (int a = 0; a < 3; ++a) {
          if (se->lo[a] != lo[a] || se->box[a] != box[a] || se->tilt[a] != tilt[a]) {
            se->lo[a] = lo[a];
            se->box[a] = box[a];
            se->tilt[a] = tilt[a];
            box_changed = true;
          }
        }
        if (box_changed) {
          se->update_box_grid();
          se->neighbors_valid = false;
        }
        gmd::gather_subset_coords_kernel<<<(m.n_active + 127) / 128, 128, 0, stream>>>(
            m.n_active, m.d_active_atoms, d_x, se->d_x);
        int32_t sub_ago = ago;
        if (!se->neighbors_valid || ago == 0) {
          se->rebuild_neighbors();
          sub_ago = 0;
        }
        se->sync_vsites_and_ghosts_before_eval();
        se->evaluate_potential(sub_ago, need_e, need_v,
                               need_e ? &pe_m : nullptr,
                               need_v ? vir_m : nullptr);
        gmd::scatter_add_subset_forces_kernel<<<(m.n_active + 127) / 128, 128, 0, stream>>>(
            m.n_active, m.scale, m.d_active_atoms, se->d_f, d_f);
        if (need_e) pe_sum += m.scale * pe_m;
        if (need_v) {
          for (int c = 0; c < 6; ++c) vir_sum[c] += m.scale * vir_m[c];
        }
        continue;
      }
      if (m.scale < 0.0) {
        if (nall > m.cap_tmp_f) {
          if (m.d_tmp_f) cudaFree(m.d_tmp_f);
          m.cap_tmp_f = std::max(nall, 64);
          GMD_CUDA_TRY(
              cudaMalloc(&m.d_tmp_f, static_cast<size_t>(m.cap_tmp_f) * 3 * sizeof(double)));
        }
        GMD_CUDA_TRY(
            cudaMemsetAsync(m.d_tmp_f, 0, static_cast<size_t>(nall) * 3 * sizeof(double), stream));
        auto nv = make_view(m, ago, need_e, need_v);
        if (d_ev7_accum != nullptr && (need_e || need_v) && m.eval_dev_async != nullptr) {
          const int32_t rc = m.eval_dev_async(m.handle, &nv, m.d_tmp_f, nullptr,
                                              d_mlip_ev7_tmp, /*ev7_accumulate=*/0, nullptr, stream);
          if (rc != 0) {
            const char* msg = m.last_err ? m.last_err(m.handle) : "unknown";
            throw std::runtime_error(gmd::format_mlip_cuda_eval_error(
                "gqc_mlip_cuda_eval_device_async", msg,
                m.info ? m.info->model_id : nullptr,
                m.info ? m.info->architecture : nullptr,
                m.info ? m.info->precision_mode : nullptr,
                nlocal, nall, m.use_cell_auto ? -1 : total_edges));
          }
          GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_add_forces(
              nlocal, m.scale, m.d_tmp_f, d_f, stream));
          gmd::add_scaled_ev7_kernel<<<1, 32, 0, stream>>>(
              m.scale, d_mlip_ev7_tmp, d_ev7_accum, need_e ? 1 : 0, need_v ? 1 : 0);
        } else {
          const int32_t rc = m.eval_dev(m.handle, &nv, m.d_tmp_f, nullptr,
                                        need_e ? &pe_m : nullptr,
                                        need_v ? vir_m : nullptr,
                                        stream);
          if (rc != 0) {
            const char* msg = m.last_err ? m.last_err(m.handle) : "unknown";
            throw std::runtime_error(gmd::format_mlip_cuda_eval_error(
                "gqc_mlip_cuda_eval_device", msg,
                m.info ? m.info->model_id : nullptr,
                m.info ? m.info->architecture : nullptr,
                m.info ? m.info->precision_mode : nullptr,
                nlocal, nall, m.use_cell_auto ? -1 : total_edges));
          }
          GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_add_forces(
              nlocal, m.scale, m.d_tmp_f, d_f, stream));
          if (need_e) pe_sum += m.scale * pe_m;
          if (need_v) {
            for (int c = 0; c < 6; ++c) vir_sum[c] += m.scale * vir_m[c];
          }
        }
        continue;
      }
      auto nv = make_view(m, ago, need_e, need_v);
      nv.energy_from_ev = m.scale;
      nv.force_from_ev_ang = m.scale;
      nv.virial_from_ev = m.scale;
      if (d_ev7_accum != nullptr && (need_e || need_v) && m.eval_dev_async != nullptr) {
        const int32_t rc = m.eval_dev_async(m.handle, &nv, d_f, nullptr,
                                            d_ev7_accum, /*ev7_accumulate=*/1, nullptr, stream);
        if (rc != 0) {
          const char* msg = m.last_err ? m.last_err(m.handle) : "unknown";
          throw std::runtime_error(gmd::format_mlip_cuda_eval_error(
              "gqc_mlip_cuda_eval_device_async", msg,
              m.info ? m.info->model_id : nullptr,
              m.info ? m.info->architecture : nullptr,
              m.info ? m.info->precision_mode : nullptr,
              nlocal, nall, m.use_cell_auto ? -1 : total_edges));
        }
      } else {
        const int32_t rc = m.eval_dev(m.handle, &nv, d_f, nullptr,
                                      need_e ? &pe_m : nullptr,
                                      need_v ? vir_m : nullptr,
                                      stream);
        if (rc != 0) {
          const char* msg = m.last_err ? m.last_err(m.handle) : "unknown";
          throw std::runtime_error(gmd::format_mlip_cuda_eval_error(
              "gqc_mlip_cuda_eval_device", msg,
              m.info ? m.info->model_id : nullptr,
              m.info ? m.info->architecture : nullptr,
              m.info ? m.info->precision_mode : nullptr,
              nlocal, nall, m.use_cell_auto ? -1 : total_edges));
        }
        if (need_e) pe_sum += pe_m;
        if (need_v) {
          for (int c = 0; c < 6; ++c) vir_sum[c] += vir_m[c];
        }
      }
    }

    if (has_topology) {
      double* d_pe_ptr = nullptr;
      double* d_vir_ptr = nullptr;
      if (need_e || need_v) {
        double* ev7_target = (d_ev7_accum != nullptr) ? d_ev7_accum : d_topo_ev7;
        if (d_ev7_accum == nullptr) {
          GMD_CUDA_TRY(cudaMemsetAsync(d_topo_ev7, 0, 7 * sizeof(double), stream));
        }
        if (need_e) d_pe_ptr = ev7_target;
        if (need_v) d_vir_ptr = ev7_target + 1;
      }

      // 3-way concurrent stream overlap in SPFP water-decomposed mode:
      //   - `stream`        : W3-W3 + S-S + S-W nonbonded (atomicAdd into d_f_f32)
      //   - `pme_stream`    : PME spread + R2C + conv + C2R + gather into d_f_pme_f32
      //   - `bonded_stream` : SPFP bonds/angles/dihedrals (atomicAdd into d_f_f32) +
      //                       other bonded terms/pairs14/PME excl_erf (atomicAdd into d_f)
      // Zeroing d_f_f32 BEFORE ev_pme_start guarantees bonded_stream & nonbonded streams
      // safely share d_f_f32 via hardware FP32 atomicAdd with zero data race!
      const bool overlap_bonded =
          enable_nonbonded && nlocal > 0 && nb_mixed_precision && water_nb.active &&
          (bonded_stream != nullptr) && !qmmm.active;
      const bool overlap_pme =
          enable_nonbonded && nlocal > 0 && (coul_method == GMD_COUL_PME) &&
          (pme_stream != nullptr) && !qmmm.active;
      const bool overlap_pme_gather_f32 =
          overlap_pme && overlap_bonded && pme.mixed_precision &&
          (pme.d_f_pme_f32 != nullptr) && (pme.cap_f_pme >= nlocal);
      const gmd::GmdBox cell_arg = (d_cell != nullptr) ? gmd::GmdBox{} : cell;
      cudaStream_t b_stream = overlap_bonded ? bonded_stream : stream;
      if (overlap_bonded) {
        GMD_CUDA_TRY(cudaMemsetAsync(cluster_nb.d_f_f32, 0,
                                     static_cast<size_t>(nlocal) * 3 * sizeof(float), stream));
      }
      // Submit direct water_nb FIRST on `stream` (before cuFFT host setup on `pme_stream` and
      // bonded kernels on `bonded_stream`) so non-graph barostat/rebuild steps overlap cuFFT
      // CPU submission latency (~70 us) with GPU W3-W3/S-S/S-W execution instead of stalling!
      const bool early_water_nb =
          overlap_bonded && enable_nonbonded && nlocal > 0 && nb_mixed_precision && water_nb.active;
      if (overlap_bonded || overlap_pme) {
        GMD_CUDA_TRY(cudaEventRecord(ev_pme_start, stream));
        if (early_water_nb) {
          const double alpha_eff = (coul_method == GMD_COUL_PME) ? pme.beta : coul_alpha;
          water_nb.evaluate(cluster_nb, coul_method, disp_lrc, nb_rcut, alpha_eff, cell_arg, d_x,
                            d_f, d_pe_ptr, d_vir_ptr, ago, stream,
                            /*defer_add_f32=*/true, d_cell,
                            /*skip_memset_f32=*/true);
        }
        if (overlap_bonded) {
          GMD_CUDA_TRY(cudaStreamWaitEvent(bonded_stream, ev_pme_start, 0));
        }
        if (overlap_pme) {
          GMD_CUDA_TRY(cudaStreamWaitEvent(pme_stream, ev_pme_start, 0));
          if (overlap_pme_gather_f32) {
            pme.eval_reciprocal_grid_and_gather_f32_phase(
                nlocal, cell_arg, d_x, d_q, d_pe_ptr, d_vir_ptr, pme_stream, d_cell);
          } else {
            pme.eval_reciprocal_grid_phase(
                nlocal, cell_arg, d_x, d_q, d_pe_ptr, d_vir_ptr, pme_stream, d_cell);
          }
        }
      }

      const double* cell_h6 = (d_cell != nullptr) ? nullptr : &cell.lx;
      const double* cell_hinv6 = (d_cell != nullptr) ? nullptr : &cell.inv_lx;
      const double* d_cell_h12 = (d_cell != nullptr) ? &d_cell->lx : nullptr;
      const int32_t pbc_mask =
          (cell.pbc[0] ? 1 : 0) | (cell.pbc[1] ? 2 : 0) | (cell.pbc[2] ? 4 : 0);

      if (n_bonds > 0) {
        if (overlap_bonded) {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_harmonic_bond_fp32_accum_fp64(
              n_bonds, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_bond_atoms, d_bond_params,
              d_x, cluster_nb.d_f_f32, d_pe_ptr, d_vir_ptr, b_stream));
        } else {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_harmonic_bond_fp64(
              n_bonds, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_bond_atoms, d_bond_params,
              d_x, d_f, d_pe_ptr, d_vir_ptr, b_stream));
        }
      }
      if (n_angles > 0) {
        if (overlap_bonded) {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_harmonic_angle_fp32_accum_fp64(
              n_angles, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_angle_atoms, d_angle_params,
              d_x, cluster_nb.d_f_f32, d_pe_ptr, d_vir_ptr, b_stream));
        } else {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_harmonic_angle_fp64(
              n_angles, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_angle_atoms, d_angle_params,
              d_x, d_f, d_pe_ptr, d_vir_ptr, b_stream));
        }
      }
      if (n_dihedrals > 0) {
        if (overlap_bonded) {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_periodic_dihedral_fp32_accum_fp64(
              n_dihedrals, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_dih_atoms, d_dih_params,
              d_x, cluster_nb.d_f_f32, d_pe_ptr, d_vir_ptr, b_stream));
        } else {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_periodic_dihedral_fp64(
              n_dihedrals, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_dih_atoms, d_dih_params,
              d_x, d_f, d_pe_ptr, d_vir_ptr, b_stream));
        }
      }
      if (n_urey_bradley > 0) {
        if (overlap_bonded) {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_harmonic_bond_fp32_accum_fp64(
              n_urey_bradley, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_ub_atoms, d_ub_params,
              d_x, cluster_nb.d_f_f32, d_pe_ptr, d_vir_ptr, b_stream));
        } else {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_harmonic_bond_fp64(
              n_urey_bradley, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_ub_atoms, d_ub_params,
              d_x, d_f, d_pe_ptr, d_vir_ptr, b_stream));
        }
      }
      if (n_impropers > 0) {
        if (overlap_bonded) {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_harmonic_improper_fp32_accum_fp64(
              n_impropers, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_imp_atoms, d_imp_params,
              d_x, cluster_nb.d_f_f32, d_pe_ptr, d_vir_ptr, b_stream));
        } else {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_harmonic_improper_fp64(
              n_impropers, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_imp_atoms, d_imp_params,
              d_x, d_f, d_pe_ptr, d_vir_ptr, b_stream));
        }
      }
      if (n_cmaps > 0 && cmap_grid_dim >= 4) {
        GMD_CUDA_TRY(gmd::compiled_spline2d::launch_cmap_spline_fp64(
            n_cmaps, cmap_grid_dim, cell_h6, cell_hinv6, pbc_mask, d_cell_h12,
            d_cmap_atoms, d_cmap_tables, d_x, d_f, d_pe_ptr, d_vir_ptr, b_stream));
      }
      if (n_quartic_bonds > 0) {
        if (overlap_bonded) {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_quartic_bond_fp32_accum_fp64(
              n_quartic_bonds, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_qbond_atoms,
              d_qbond_params, d_x, cluster_nb.d_f_f32, d_pe_ptr, d_vir_ptr, b_stream));
        } else {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_quartic_bond_fp64(
              n_quartic_bonds, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_qbond_atoms,
              d_qbond_params, d_x, d_f, d_pe_ptr, d_vir_ptr, b_stream));
        }
      }
      if (n_bond_angle_cross > 0) {
        if (overlap_bonded) {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_bond_angle_cross_fp32_accum_fp64(
              n_bond_angle_cross, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_ba_atoms,
              d_ba_params, d_x, cluster_nb.d_f_f32, d_pe_ptr, d_vir_ptr, b_stream));
        } else {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_bond_angle_cross_fp64(
              n_bond_angle_cross, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_ba_atoms,
              d_ba_params, d_x, d_f, d_pe_ptr, d_vir_ptr, b_stream));
        }
      }
      if (n_pairs14 > 0) {
        if (lj_form == GMD_LJ_9_6) {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_pairs14_9_6_fp64(
              n_pairs14, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_p14_atoms, d_p14_params,
              d_x, d_q, d_f, d_pe_ptr, d_vir_ptr, b_stream));
        } else {
          GMD_CUDA_TRY(gmd::compiled_stencils::launch_pairs14_12_6_fp64(
              n_pairs14, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_p14_atoms, d_p14_params,
              d_x, d_q, d_f, d_pe_ptr, d_vir_ptr, b_stream));
        }
      }
      if (overlap_bonded && overlap_pme && coul_method == GMD_COUL_PME &&
          n_excl_pairs_pme > 0 && d_excl_pairs_pme != nullptr) {
        GMD_CUDA_TRY(gmd::compiled_pme_excl::launch_pme_excl_erf_fp32_accum_fp64(
            n_excl_pairs_pme, cell_h6, cell_hinv6, 7, d_cell_h12, d_excl_pairs_pme, nullptr,
            d_x, d_q, pme.beta, gmd::kCoulombEvAng, cluster_nb.d_f_f32, d_pe_ptr, d_vir_ptr,
            b_stream));
      }
      if (overlap_bonded) {
        GMD_CUDA_TRY(cudaEventRecord(ev_bonded_done, bonded_stream));
      }
      if (enable_nonbonded && nlocal > 0) {
        const double alpha_eff = (coul_method == GMD_COUL_PME) ? pme.beta : coul_alpha;
        if (early_water_nb) {
          // Already launched immediately after ev_pme_start above to hide cuFFT host latency.
        } else if (nb_mixed_precision && water_nb.active) {
          water_nb.evaluate(cluster_nb, coul_method, disp_lrc, nb_rcut, alpha_eff, cell_arg, d_x,
                            d_f, d_pe_ptr, d_vir_ptr, ago, stream,
                            /*defer_add_f32=*/overlap_bonded, d_cell,
                            /*skip_memset_f32=*/overlap_bonded);
        } else if (nb_mixed_precision && cluster_nb.active) {
          cluster_nb.evaluate(lj_form, coul_method, disp_lrc, nb_rcut, alpha_eff, cell, d_x, d_f,
                              d_pe_ptr, d_vir_ptr, ago, stream);
        } else {
          const double* cell_h6 = (d_cell != nullptr) ? nullptr : &cell.lx;
          const double* cell_hinv6 = (d_cell != nullptr) ? nullptr : &cell.inv_lx;
          const int32_t pbc_mask = (cell.pbc[0] ? 1 : 0) | (cell.pbc[1] ? 2 : 0) | (cell.pbc[2] ? 4 : 0);
          const double* d_cell_h12 = (d_cell != nullptr) ? &d_cell->lx : nullptr;
          double A_rc = 0.0, B_rc = 0.0;
          if (coul_method != GMD_COUL_PME) {
            const double ar = alpha_eff * nb_rcut;
            const double erfc_arc = std::erfc(ar);
            const double g_arc = gmd::kTwoOverSqrtPi * std::exp(-ar * ar);
            const double inv_rc = 1.0 / nb_rcut;
            A_rc = erfc_arc * inv_rc;
            B_rc = erfc_arc * inv_rc * inv_rc + g_arc * alpha_eff * inv_rc;
          }
          const double sf_flag = disp_lrc ? 0.0 : 1.0;
          if (nb_mixed_precision) {
            if (lj_form == GMD_LJ_9_6) {
              GMD_CUDA_TRY(gmd::compiled_pairs::launch_nb_csr_lj9_fp32_accum_fp64(
                  nlocal, nb_csr_n_types, cell_h6, cell_hinv6, pbc_mask, d_cell_h12,
                  nb_rcut, gmd::kCoulombEvAng, nb_rcut, alpha_eff, A_rc, B_rc, sf_flag,
                  d_row_ptr, d_col_idx, d_tag, d_excl_row_ptr, d_excl_col_idx,
                  d_nb_csr_type, d_nb_csr_tab4, d_q, d_x, d_f, d_pe_ptr, d_vir_ptr, stream));
            } else {
              GMD_CUDA_TRY(gmd::compiled_pairs::launch_nb_csr_lj12_fp32_accum_fp64(
                  nlocal, nb_csr_n_types, cell_h6, cell_hinv6, pbc_mask, d_cell_h12,
                  nb_rcut, gmd::kCoulombEvAng, nb_rcut, alpha_eff, A_rc, B_rc, sf_flag,
                  d_row_ptr, d_col_idx, d_tag, d_excl_row_ptr, d_excl_col_idx,
                  d_nb_csr_type, d_nb_csr_tab4, d_q, d_x, d_f, d_pe_ptr, d_vir_ptr, stream));
            }
          } else if (lj_form == GMD_LJ_9_6) {
            GMD_CUDA_TRY(gmd::compiled_pairs::launch_nb_csr_lj9_fp64(
                nlocal, nb_csr_n_types, cell_h6, cell_hinv6, pbc_mask, d_cell_h12,
                nb_rcut, gmd::kCoulombEvAng, nb_rcut, alpha_eff, A_rc, B_rc, sf_flag,
                d_row_ptr, d_col_idx, d_tag, d_excl_row_ptr, d_excl_col_idx,
                d_nb_csr_type, d_nb_csr_tab4, d_q, d_x, d_f, d_pe_ptr, d_vir_ptr, stream));
          } else {
            GMD_CUDA_TRY(gmd::compiled_pairs::launch_nb_csr_lj12_fp64(
                nlocal, nb_csr_n_types, cell_h6, cell_hinv6, pbc_mask, d_cell_h12,
                nb_rcut, gmd::kCoulombEvAng, nb_rcut, alpha_eff, A_rc, B_rc, sf_flag,
                d_row_ptr, d_col_idx, d_tag, d_excl_row_ptr, d_excl_col_idx,
                d_nb_csr_type, d_nb_csr_tab4, d_q, d_x, d_f, d_pe_ptr, d_vir_ptr, stream));
          }
        }
        if (overlap_bonded && !overlap_pme_gather_f32) {
          GMD_CUDA_TRY(cudaStreamWaitEvent(stream, ev_bonded_done, 0));
          if (nlocal > 0) {
            GMD_CUDA_TRY(gmd::compiled_loops::launch_merge_one_f32(
                nlocal, cluster_nb.d_f_f32, d_f, stream));
          }
        }
        if (coul_method == GMD_COUL_PME) {
          double pme_const_pe = 0.0;
          double pme_const_vir[6] = {};
          if (overlap_pme_gather_f32) {
            // Wait for bonded_stream (d_f) and pme_stream (d_f_pme_f32), then merge BOTH
            // direct NB and reciprocal PME FP32 force buffers into FP64 d_f in ONE pass!
            GMD_CUDA_TRY(cudaEventRecord(ev_pme_done, pme_stream));
            GMD_CUDA_TRY(cudaStreamWaitEvent(stream, ev_bonded_done, 0));
            GMD_CUDA_TRY(cudaStreamWaitEvent(stream, ev_pme_done, 0));
            if (out_deferred_f32_merge != nullptr) {
              *out_deferred_f32_merge = true;
            } else {
              if (nlocal > 0) {
                GMD_CUDA_TRY(gmd::compiled_loops::launch_merge_two_f32(
                    nlocal, cluster_nb.d_f_f32, pme.d_f_pme_f32, d_f, stream));
              }
            }
            pme.compute_const_offsets(cell, pme_const_pe, pme_const_vir);
          } else if (overlap_pme) {
            GMD_CUDA_TRY(cudaEventRecord(ev_pme_done, pme_stream));
            GMD_CUDA_TRY(cudaStreamWaitEvent(stream, ev_pme_done, 0));
            pme.eval_reciprocal_gather_phase(
                nlocal, cell, d_x, d_q,
                overlap_bonded ? 0 : n_excl_pairs_pme,
                overlap_bonded ? nullptr : d_excl_pairs_pme,
                d_f, d_pe_ptr, d_vir_ptr,
                pme_const_pe, pme_const_vir, stream, d_cell);
          } else {
            pme.eval_reciprocal(nlocal, cell, d_x, d_q,
                                n_excl_pairs_pme, d_excl_pairs_pme,
                                d_f, d_pe_ptr, d_vir_ptr,
                                pme_const_pe, pme_const_vir, stream, d_cell);
          }
          if (need_e) pe_sum += pme_const_pe;
          if (need_v) {
            for (int c = 0; c < 6; ++c) vir_sum[c] += pme_const_vir[c];
          }
        }
        if (disp_lrc) {
          double v_lrc = 0.0;
          const double e_lrc = compute_dispersion_lrc(v_lrc);
          if (need_e) pe_sum += e_lrc;
          if (need_v) {
            vir_sum[0] += v_lrc;
            vir_sum[1] += v_lrc;
            vir_sum[2] += v_lrc;
          }
        }
      }
      if (qmmm.active) {
        qmmm_prepare_gpu(out_img_alpha);
      }
    } else {
      if (qmmm.active) {
        qmmm_prepare_gpu(out_img_alpha);
      }
    }
  }

  // Second half of potential evaluation: apply QM/MM forces & PME reaction field, redistribute
  // virtual-site forces (e.g. TIP4P M-sites), and collect GPU topology energy/virial.
  void evaluate_potential_post_qmmm(bool need_e, bool need_v,
                                    const gmd::qmmm::QmEvalOutput* qout, double img_alpha,
                                    double& pe_sum, double vir_sum[6],
                                    double* d_ev7_accum = nullptr,
                                    const gmd::GmdBox* d_cell = nullptr) {
    if (qmmm.active && qout != nullptr) {
      qmmm_apply_gpu(*qout, img_alpha, pe_sum);
    }
    if (n_vsites > 0) {
      double* ev7_target = (d_ev7_accum != nullptr) ? d_ev7_accum : d_topo_ev7;
      double* d_vir_ptr = (has_topology && need_v) ? (ev7_target + 1) : nullptr;
      const double* cell_h6 = (d_cell != nullptr) ? nullptr : &cell.lx;
      const double* cell_hinv6 = (d_cell != nullptr) ? nullptr : &cell.inv_lx;
      const int32_t pmask = (cell.pbc[0] ? 1 : 0) | (cell.pbc[1] ? 2 : 0) | (cell.pbc[2] ? 4 : 0);
      const double* d_cell_h12 = (d_cell != nullptr) ? &d_cell->lx : nullptr;
      GMD_CUDA_TRY(gmd::compiled_frames::launch_pullback_virtual_sites(
          n_vsites, cell_h6, cell_hinv6, pmask, d_cell_h12,
          d_vsite_types, d_vsite_atoms, d_vsite_params, d_x, d_f, d_vir_ptr, stream));
    }
    if (has_topology && (need_e || need_v) && d_ev7_accum == nullptr) {
      GMD_CUDA_TRY(cudaMemcpyAsync(h_topo_ev7, d_topo_ev7, 7 * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
      GMD_CUDA_TRY(cudaStreamSynchronize(stream));
      if (need_e) pe_sum += h_topo_ev7[0];
      if (need_v) {
        for (int c = 0; c < 6; ++c) vir_sum[c] += h_topo_ev7[1 + c];
      }
    }
  }

  void qmmm_prepare_gpu(double& out_img_alpha) {
    const int32_t nqt = qmmm.n_qm_total;
    const int32_t use_cut = (qmmm.cutoff_ang > 0.0) ? 1 : 0;
    const double cut2 = qmmm.cutoff_ang * qmmm.cutoff_ang;
    const int32_t is_ortho = (cell.xy == 0.0 && cell.xz == 0.0 && cell.yz == 0.0) ? 1 : 0;

    // 1. Unwrap QM atoms + place Link-H virtual sites directly on GPU (zero full-box D2H copy).
    gmd::qmmm_unwrap_qm_and_links_kernel<<<1, 128, 0, stream>>>(
        qmmm.n_qm, qmmm.n_links, qmmm.link_use_scale ? 1 : 0, qmmm.link_distance, qmmm.link_scale,
        cell, d_x, d_qmmm_atoms, d_qmmm_link_qm_local, d_qmmm_link_qm_sys, d_qmmm_link_mm_sys,
        d_qmmm_qm_x, d_qmmm_link_u, d_qmmm_link_r, d_qmmm_link_alpha, d_qmmm_max_rad);

    // 2. Select near-MM point charges on GPU into compact unwrapped buffers.
    GMD_CUDA_TRY(cudaMemsetAsync(d_qmmm_mm_count, 0, sizeof(int32_t), stream));
    if (d_q != nullptr) {
      const size_t smem_bytes =
          (nqt <= 512) ? (static_cast<size_t>(3 * nqt) * sizeof(double)) : 0u;
      gmd::qmmm_select_mm_halo_kernel<<<(nlocal + 255) / 256, 256, smem_bytes, stream>>>(
          nlocal, nqt, use_cut, qmmm.cutoff_ang, cut2, is_ortho, cell, d_x, d_q, d_qmmm_qm_x,
          d_qmmm_max_rad, d_qmmm_is_qm_or_link, d_qmmm_mm_count, d_qmmm_mm_idx, d_qmmm_mm_x,
          d_qmmm_mm_q);
    }

    // 3. If periodic APCE, compute PME potential/E-field, erf-subtracted b_I shifts,
    //    and DirectEwald QM-QM image response A_{IJ} entirely on GPU.
    double img_alpha = 0.0;
    if (qmmm.periodic) {
      if (!enable_nonbonded || coul_method != GMD_COUL_PME) {
        throw std::runtime_error(
            "Periodic QM/MM requires classical nonbonded topology with coul_method=PME");
      }
      const double vol = cell.volume();
      const double bg_ev =
          -(gmd::qmmm::kPi * gmd::qmmm::kCoulombEvAng * pme.total_q) / (pme.beta * pme.beta * vol);
      pme.eval_phi_and_efield_at_sites(nqt, cell, d_qmmm_qm_x, d_qmmm_phi, d_qmmm_efield, stream);
      gmd::qmmm_apce_shift_kernel<<<nqt, 256, 0, stream>>>(
          nqt, d_qmmm_mm_count, pme.beta, bg_ev, d_qmmm_qm_x, d_qmmm_phi, d_qmmm_mm_x, d_qmmm_mm_q,
          d_qmmm_shift_ha);

      img_alpha = (qmmm.image_alpha_override > 0.0) ? qmmm.image_alpha_override
                                                    : (10.0 / std::cbrt(vol));
      const gmd::qmmm::DirectEwald::CellMatrix cmat = {cell.lx, cell.xy, cell.xz,
                                                       0.0,     cell.ly, cell.yz,
                                                       0.0,     0.0,     cell.lz};
      const bool rebuilt =
          qmmm.ewald_cache.setup(cmat, img_alpha, qmmm.image_kmax, qmmm.image_ksqmax);
      const int32_t nk = qmmm.ewald_cache.num_k();
      if (rebuilt || nk != n_qmmm_ewald_k || d_qmmm_ewald_kx == nullptr) {
        if (nk > cap_qmmm_ewald_k) {
          auto re_free = [](double*& p) { if (p) { cudaFree(p); p = nullptr; } };
          re_free(d_qmmm_ewald_kx);
          re_free(d_qmmm_ewald_ky);
          re_free(d_qmmm_ewald_kz);
          re_free(d_qmmm_ewald_2c);
          re_free(d_qmmm_ewald_cos);
          re_free(d_qmmm_ewald_sin);
          re_free(d_qmmm_ewald_sc);
          re_free(d_qmmm_ewald_ss);
          cap_qmmm_ewald_k = 0;
          const size_t kb = static_cast<size_t>(nk) * sizeof(double);
          GMD_CUDA_TRY(cudaMalloc(&d_qmmm_ewald_kx, kb));
          GMD_CUDA_TRY(cudaMalloc(&d_qmmm_ewald_ky, kb));
          GMD_CUDA_TRY(cudaMalloc(&d_qmmm_ewald_kz, kb));
          GMD_CUDA_TRY(cudaMalloc(&d_qmmm_ewald_2c, kb));
          GMD_CUDA_TRY(cudaMalloc(&d_qmmm_ewald_cos, static_cast<size_t>(nk) * nqt * sizeof(double)));
          GMD_CUDA_TRY(cudaMalloc(&d_qmmm_ewald_sin, static_cast<size_t>(nk) * nqt * sizeof(double)));
          GMD_CUDA_TRY(cudaMalloc(&d_qmmm_ewald_sc, kb));
          GMD_CUDA_TRY(cudaMalloc(&d_qmmm_ewald_ss, kb));
          cap_qmmm_ewald_k = nk;
        }
        const size_t kb = static_cast<size_t>(nk) * sizeof(double);
        GMD_CUDA_TRY(cudaMemcpyAsync(d_qmmm_ewald_kx, qmmm.ewald_cache.kx().data(), kb,
                                     cudaMemcpyHostToDevice, stream));
        GMD_CUDA_TRY(cudaMemcpyAsync(d_qmmm_ewald_ky, qmmm.ewald_cache.ky().data(), kb,
                                     cudaMemcpyHostToDevice, stream));
        GMD_CUDA_TRY(cudaMemcpyAsync(d_qmmm_ewald_kz, qmmm.ewald_cache.kz().data(), kb,
                                     cudaMemcpyHostToDevice, stream));
        GMD_CUDA_TRY(cudaMemcpyAsync(d_qmmm_ewald_2c, qmmm.ewald_cache.two_coeff().data(), kb,
                                     cudaMemcpyHostToDevice, stream));
        n_qmmm_ewald_k = nk;
      }

      const int32_t nk_qm = n_qmmm_ewald_k * nqt;
      gmd::qmmm_ewald_trig_kernel<<<(nk_qm + 255) / 256, 256, 0, stream>>>(
          n_qmmm_ewald_k, nqt, d_qmmm_ewald_kx, d_qmmm_ewald_ky, d_qmmm_ewald_kz, d_qmmm_qm_x,
          d_qmmm_ewald_cos, d_qmmm_ewald_sin);

      const int32_t n_pairs = nqt * (nqt + 1) / 2;
      const double bg_term = -gmd::qmmm::kPi / (img_alpha * img_alpha * vol);
      gmd::qmmm_ewald_response_kernel<<<n_pairs, 128, 0, stream>>>(
          n_qmmm_ewald_k, nqt, n_pairs, img_alpha, bg_term, d_qmmm_ewald_2c, d_qmmm_ewald_cos,
          d_qmmm_ewald_sin, d_qmmm_qm_x, d_qmmm_resp_ha);
    }
    out_img_alpha = img_alpha;

    // 4. Compact D2H copy of ONLY QM coordinates, near-MM count, and periodic APCE arrays.
    h_qmmm_qm_x.resize(static_cast<size_t>(3 * nqt));
    GMD_CUDA_TRY(cudaMemcpyAsync(h_qmmm_mm_count, d_qmmm_mm_count, sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, stream));
    GMD_CUDA_TRY(cudaMemcpyAsync(h_qmmm_qm_x.data(), d_qmmm_qm_x,
                                 static_cast<size_t>(3 * nqt) * sizeof(double),
                                 cudaMemcpyDeviceToHost, stream));
    if (qmmm.periodic) {
      h_qmmm_shift_ha.resize(static_cast<size_t>(nqt));
      h_qmmm_resp_ha.resize(static_cast<size_t>(nqt) * nqt);
      GMD_CUDA_TRY(cudaMemcpyAsync(h_qmmm_shift_ha.data(), d_qmmm_shift_ha,
                                   static_cast<size_t>(nqt) * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
      GMD_CUDA_TRY(cudaMemcpyAsync(h_qmmm_resp_ha.data(), d_qmmm_resp_ha,
                                   static_cast<size_t>(nqt) * nqt * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
    } else {
      h_qmmm_shift_ha.clear();
      h_qmmm_resp_ha.clear();
    }
    GMD_CUDA_TRY(cudaStreamSynchronize(stream));

    const int32_t nmm = *h_qmmm_mm_count;
    h_qmmm_mm_x.resize(static_cast<size_t>(3 * nmm));
    h_qmmm_mm_q.resize(static_cast<size_t>(nmm));
    if (nmm > 0) {
      GMD_CUDA_TRY(cudaMemcpyAsync(h_qmmm_mm_x.data(), d_qmmm_mm_x,
                                   static_cast<size_t>(3 * nmm) * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
      GMD_CUDA_TRY(cudaMemcpyAsync(h_qmmm_mm_q.data(), d_qmmm_mm_q,
                                   static_cast<size_t>(nmm) * sizeof(double),
                                   cudaMemcpyDeviceToHost, stream));
      GMD_CUDA_TRY(cudaStreamSynchronize(stream));
    }
  }

  void qmmm_apply_gpu(const gmd::qmmm::QmEvalOutput& qout, double img_alpha, double& pe_sum) {
    const int32_t nqt = qmmm.n_qm_total;
    const int32_t nmm = *h_qmmm_mm_count;
    pe_sum += qout.energy_hartree * gmd::qmmm::kHartreeToEv;

    // 6. Upload compact QM/MM SCF forces + QM charges and assemble all periodic,
    //    real-space erf, Link-H Jacobian, and PME reaction forces entirely on GPU.
    GMD_CUDA_TRY(cudaMemcpyAsync(d_qmmm_f_qm_ha, qout.qm_forces_ha_bohr.data(),
                                 static_cast<size_t>(3 * nqt) * sizeof(double),
                                 cudaMemcpyHostToDevice, stream));
    if (qmmm.periodic) {
      GMD_CUDA_TRY(cudaMemcpyAsync(d_qmmm_qm_q, qout.scf_charges.data(),
                                   static_cast<size_t>(nqt) * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
      gmd::qmmm_ewald_force_k_reduce_kernel<<<(n_qmmm_ewald_k + 255) / 256, 256, 0, stream>>>(
          n_qmmm_ewald_k, nqt, d_qmmm_ewald_cos, d_qmmm_ewald_sin, d_qmmm_qm_q,
          d_qmmm_ewald_sc, d_qmmm_ewald_ss);
    }

    gmd::qmmm_finalize_qm_forces_kernel<<<nqt, 256, 0, stream>>>(
        nqt, qmmm.periodic ? 1 : 0, n_qmmm_ewald_k, d_qmmm_mm_count, img_alpha,
        qmmm.periodic ? pme.beta : 0.0, d_qmmm_qm_x, d_qmmm_qm_q, d_qmmm_f_qm_ha, d_qmmm_efield,
        d_qmmm_ewald_kx, d_qmmm_ewald_ky, d_qmmm_ewald_kz, d_qmmm_ewald_2c, d_qmmm_ewald_cos,
        d_qmmm_ewald_sin, d_qmmm_ewald_sc, d_qmmm_ewald_ss, d_qmmm_mm_x, d_qmmm_mm_q,
        d_qmmm_f_qm_ev);

    if (nmm > 0) {
      if (nmm > cap_qmmm_f_mm) {
        if (d_qmmm_f_mm_ha) {
          cudaFree(d_qmmm_f_mm_ha);
          d_qmmm_f_mm_ha = nullptr;
          cap_qmmm_f_mm = 0;
        }
        const int32_t new_cap = std::max(nmm + nmm / 4 + 64, 64);
        GMD_CUDA_TRY(
            cudaMalloc(&d_qmmm_f_mm_ha, static_cast<size_t>(new_cap) * 3 * sizeof(double)));
        cap_qmmm_f_mm = new_cap;
      }
      GMD_CUDA_TRY(cudaMemcpyAsync(d_qmmm_f_mm_ha, qout.mm_forces_ha_bohr.data(),
                                   static_cast<size_t>(3 * nmm) * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
      gmd::qmmm_finalize_mm_forces_kernel<<<(nmm + 255) / 256, 256, 0, stream>>>(
          nmm, nqt, qmmm.periodic ? 1 : 0, qmmm.periodic ? pme.beta : 0.0, d_qmmm_qm_x,
          d_qmmm_qm_q, d_qmmm_mm_idx, d_qmmm_mm_x, d_qmmm_mm_q, d_qmmm_f_mm_ha, d_f);
    }

    gmd::qmmm_project_links_and_scatter_qm_kernel<<<1, 128, 0, stream>>>(
        qmmm.n_qm, qmmm.n_links, qmmm.link_use_scale ? 1 : 0, d_qmmm_atoms, d_qmmm_link_qm_local,
        d_qmmm_link_mm_sys, d_qmmm_link_u, d_qmmm_link_r, d_qmmm_link_alpha, d_qmmm_f_qm_ev, d_f);

    if (qmmm.periodic) {
      pme.eval_qm_reaction_forces_on_mm(nqt, d_qmmm_qm_x, d_qmmm_qm_q, nlocal, cell, d_x, d_q, d_f,
                                        stream);
    }
  }

  double compute_ke_sync() {
    GMD_CUDA_TRY(cudaMemsetAsync(d_ke, 0, sizeof(double), stream));
    GMD_CUDA_TRY(gmd::compiled_loops::launch_kinetic_energy(
        nlocal, gmd::kMvv2e, d_mass, d_v, d_ke, stream));
    GMD_CUDA_TRY(cudaMemcpyAsync(h_ke, d_ke, sizeof(double), cudaMemcpyDeviceToHost, stream));
    GMD_CUDA_TRY(cudaStreamSynchronize(stream));
    return *h_ke;
  }

  void compute_ke_tensor6_sync(double out6[6]) {
    GMD_CUDA_TRY(cudaMemsetAsync(d_ke6, 0, 6 * sizeof(double), stream));
    GMD_CUDA_TRY(gmd::compiled_loops::launch_kinetic_tensor6(
        nlocal, gmd::kMvv2e, d_mass, d_v, d_ke6, stream));
    GMD_CUDA_TRY(cudaMemcpyAsync(h_ke6, d_ke6, 6 * sizeof(double), cudaMemcpyDeviceToHost, stream));
    GMD_CUDA_TRY(cudaStreamSynchronize(stream));
    for (int c = 0; c < 6; ++c) out6[c] = h_ke6[c];
  }

  void compute_fire_metrics_sync(double out4[4]) {
    GMD_CUDA_TRY(cudaMemsetAsync(d_fire4, 0, 4 * sizeof(double), stream));
    GMD_CUDA_TRY(gmd::compiled_loops::launch_fire_metrics(
        nlocal, d_v, d_f, d_fire4 + 0, d_fire4 + 1, d_fire4 + 2, d_fire4 + 3, stream));
    GMD_CUDA_TRY(cudaMemcpyAsync(h_fire4, d_fire4, 4 * sizeof(double),
                                 cudaMemcpyDeviceToHost, stream));
    GMD_CUDA_TRY(cudaStreamSynchronize(stream));
    for (int k = 0; k < 4; ++k) out4[k] = h_fire4[k];
  }

  void init_maxwell_boltzmann(double temp_k, uint64_t seed) {
    std::vector<double> hv(static_cast<size_t>(nlocal) * 3, 0.0);
    if (temp_k <= 0.0) {
      GMD_CUDA_TRY(cudaMemcpyAsync(d_v, hv.data(),
                                   static_cast<size_t>(nlocal) * 3 * sizeof(double),
                                   cudaMemcpyHostToDevice, stream));
      GMD_CUDA_TRY(cudaStreamSynchronize(stream));
      return;
    }
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    double px = 0.0, py = 0.0, pz = 0.0, m_tot = 0.0;
    int32_t n_real = 0;
    for (int32_t i = 0; i < nlocal; ++i) {
      if (h_mass[i] <= 0.0) continue;
      ++n_real;
      const double sigma =
          std::sqrt(gmd::kBoltzEv * temp_k / (gmd::kMvv2e * h_mass[i]));
      hv[3 * i + 0] = sigma * norm(rng);
      hv[3 * i + 1] = sigma * norm(rng);
      hv[3 * i + 2] = sigma * norm(rng);
      px += h_mass[i] * hv[3 * i + 0];
      py += h_mass[i] * hv[3 * i + 1];
      pz += h_mass[i] * hv[3 * i + 2];
      m_tot += h_mass[i];
    }
    if (n_real > 1 && m_tot > 0.0) {
      for (int32_t i = 0; i < nlocal; ++i) {
        if (h_mass[i] <= 0.0) continue;
        hv[3 * i + 0] -= px / m_tot;
        hv[3 * i + 1] -= py / m_tot;
        hv[3 * i + 2] -= pz / m_tot;
      }
    }
    GMD_CUDA_TRY(cudaMemcpyAsync(d_v, hv.data(),
                                 static_cast<size_t>(nlocal) * 3 * sizeof(double),
                                 cudaMemcpyHostToDevice, stream));
    if (has_constraints()) apply_velocity_constraints();
    const double ke = compute_ke_sync();
    const int64_t ndof = constrained_ndof();
    const double target_ke = 0.5 * static_cast<double>(ndof) * gmd::kBoltzEv * temp_k;
    if (ke > 0.0) {
      GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_velocities(
          nlocal, std::sqrt(target_ke / ke), nullptr, d_v, stream));
      GMD_CUDA_TRY(cudaStreamSynchronize(stream));
    }
  }
#endif  // GMD_HAS_CUDA

  void destroy() {
    cpu_eng.reset();
#ifdef GMD_HAS_CUDA
    destroy_topo_graph();
    pme.destroy();
    water_nb.destroy();
    cluster_nb.destroy();
    if (ev_pme_start) cudaEventDestroy(ev_pme_start);
    if (ev_pme_done) cudaEventDestroy(ev_pme_done);
    if (ev_bonded_done) cudaEventDestroy(ev_bonded_done);
    if (pme_stream) cudaStreamDestroy(pme_stream);
    if (bonded_stream) cudaStreamDestroy(bonded_stream);
    ev_pme_start = nullptr;
    ev_pme_done = nullptr;
    ev_bonded_done = nullptr;
    pme_stream = nullptr;
    bonded_stream = nullptr;
    for (auto& m : models) m.close();
    models.clear();

    auto free_dev = [](auto*& p) {
      if (p) cudaFree(p);
      p = nullptr;
    };
    free_dev(d_v);
    free_dev(d_x_hold);
    free_dev(d_mass);
    free_dev(d_inv_mass);
    free_dev(d_map_array);
    free_dev(d_ghost_counts);
    free_dev(d_ghost_off);
    free_dev(d_nlist_cnt);
    free_dev(d_row_ptr);
    free_dev(d_x);
    free_dev(d_f);
    free_dev(d_sys_type);
    free_dev(d_tag);
    free_dev(d_atom_cell);
    free_dev(d_cell_x4);
    free_dev(d_ghost_owner);
    free_dev(d_ghost_shift);
    free_dev(d_cell_counts);
    free_dev(d_cell_start);
    free_dev(d_cell_write);
    free_dev(d_col_idx);
    free_dev(d_bond_atoms);
    free_dev(d_bond_params);
    free_dev(d_angle_atoms);
    free_dev(d_angle_params);
    free_dev(d_dih_atoms);
    free_dev(d_dih_params);
    free_dev(d_ub_atoms);
    free_dev(d_ub_params);
    free_dev(d_imp_atoms);
    free_dev(d_imp_params);
    free_dev(d_cmap_atoms);
    free_dev(d_cmap_tables);
    free_dev(d_qbond_atoms);
    free_dev(d_qbond_params);
    free_dev(d_ba_atoms);
    free_dev(d_ba_params);
    free_dev(d_settle_atoms);
    free_dev(d_settle_params);
    free_dev(d_cluster_ptr);
    free_dev(d_cluster_atoms);
    free_dev(d_cluster_dists);
    free_dev(d_x_prev);
    free_dev(d_cons_vir6);
    free_dev(d_q);
    free_dev(d_sigma);
    free_dev(d_epsilon);
    free_dev(d_excl_row_ptr);
    free_dev(d_excl_col_idx);
    free_dev(d_excl_pairs_pme);
    free_dev(d_nb_csr_type);
    free_dev(d_nb_csr_tab4);
    nb_csr_n_types = 0;
    free_dev(d_vsite_types);
    free_dev(d_vsite_atoms);
    free_dev(d_vsite_params);
    free_dev(d_p14_atoms);
    free_dev(d_p14_params);
    free_dev(d_cub_tmp);
    free_dev(d_need_rebuild);
    free_dev(d_ke);
    free_dev(d_thermo_rng_step);
    free_dev(d_csvr_alpha);
    free_dev(d_ke6);
    free_dev(d_topo_ev7);
    free_dev(d_fire4);
    free_dev(d_thermo_ev13);
    free_dev(d_mlip_ev7_tmp);
    free_dev(d_step_cell);
    free_dev(d_qmmm_atoms);
    free_dev(d_qmmm_is_qm_or_link);
    free_dev(d_qmmm_link_qm_local);
    free_dev(d_qmmm_link_qm_sys);
    free_dev(d_qmmm_link_mm_sys);
    free_dev(d_qmmm_link_u);
    free_dev(d_qmmm_link_r);
    free_dev(d_qmmm_link_alpha);
    free_dev(d_qmmm_max_rad);
    free_dev(d_qmmm_qm_x);
    free_dev(d_qmmm_qm_q);
    free_dev(d_qmmm_phi);
    free_dev(d_qmmm_efield);
    free_dev(d_qmmm_shift_ha);
    free_dev(d_qmmm_resp_ha);
    free_dev(d_qmmm_f_qm_ha);
    free_dev(d_qmmm_f_qm_ev);
    free_dev(d_qmmm_mm_count);
    free_dev(d_qmmm_mm_idx);
    free_dev(d_qmmm_mm_x);
    free_dev(d_qmmm_mm_q);
    free_dev(d_qmmm_f_mm_ha);
    cap_qmmm_f_mm = 0;
    free_dev(d_qmmm_ewald_kx);
    free_dev(d_qmmm_ewald_ky);
    free_dev(d_qmmm_ewald_kz);
    free_dev(d_qmmm_ewald_2c);
    free_dev(d_qmmm_ewald_cos);
    free_dev(d_qmmm_ewald_sin);
    free_dev(d_qmmm_ewald_sc);
    free_dev(d_qmmm_ewald_ss);
    cap_qmmm_ewald_k = 0;
    n_qmmm_ewald_k = 0;

    if (h_qmmm_mm_count) cudaFreeHost(h_qmmm_mm_count);
    h_qmmm_mm_count = nullptr;

    for (int k = 0; k < kThermoRingSlots; ++k) {
      if (thermo_ring[k].ev) cudaEventDestroy(thermo_ring[k].ev);
      thermo_ring[k].ev = nullptr;
      thermo_ring[k].h_ev13 = nullptr;
    }
    if (h_thermo_ring_ev13) cudaFreeHost(h_thermo_ring_ev13);
    h_thermo_ring_ev13 = nullptr;

    if (h_need_rebuild) cudaFreeHost(h_need_rebuild);
    if (h_ke) cudaFreeHost(h_ke);
    if (h_ke6) cudaFreeHost(h_ke6);
    if (h_scalar_i32) cudaFreeHost(h_scalar_i32);
    if (h_topo_ev7) cudaFreeHost(h_topo_ev7);
    if (h_fire4) cudaFreeHost(h_fire4);
    if (h_cons_vir6) cudaFreeHost(h_cons_vir6);
    h_need_rebuild = nullptr;
    h_ke = nullptr;
    h_ke6 = nullptr;
    h_scalar_i32 = nullptr;
    h_topo_ev7 = nullptr;
    h_fire4 = nullptr;
    h_cons_vir6 = nullptr;

    if (owns_stream && stream) cudaStreamDestroy(stream);
    stream = nullptr;
#endif  // GMD_HAS_CUDA
  }
};

extern "C" {

uint32_t gmd_api_version(void) { return GMD_C_API_VERSION; }

int32_t gmd_has_cuda(void) {
#if defined(GMD_HAS_CUDA) && GMD_HAS_CUDA
  return 1;
#else
  return 0;
#endif
}

int32_t gmd_engine_create(const gmd_system_desc_t* sys,
                          const gmd_potential_desc_t* pot,
                          gmd_engine_handle_t* out_handle) {
  return gmd_engine_create_ex(sys, pot, nullptr, out_handle);
}

const char* gmd_engine_backend(gmd_engine_handle_t handle) {
  return handle ? handle->backend_name.c_str() : "";
}

int32_t gmd_engine_num_threads(gmd_engine_handle_t handle) {
  if (!handle) return 0;
  return handle->cpu_eng ? handle->cpu_eng->num_threads : 1;
}

int32_t gmd_engine_create_ex(const gmd_system_desc_t* sys,
                             const gmd_potential_desc_t* pot,
                             const gmd_exec_options_t* opts,
                             gmd_engine_handle_t* out_handle) {
  if (!sys || !pot || !out_handle || sys->n_atoms <= 0) {
    g_last_global_error = "Invalid arguments to gmd_engine_create_ex";
    return 1;
  }
  *out_handle = nullptr;
  auto eng = std::make_unique<gmd_engine_t>();

  try {
    std::string req_backend = "auto";
    int32_t req_threads = 0;
    int32_t req_dev = 0;
    if (opts) {
      if (opts->backend && opts->backend[0]) {
        req_backend = gmd::fmt_detail::to_lower(opts->backend);
      }
      req_threads = opts->num_threads;
      req_dev = opts->device_id;
    }

    if (pot->n_models > 0 && pot->models == nullptr) {
      throw std::runtime_error("pot->n_models > 0 but pot->models is null");
    }

    bool use_cpu = false;
#ifdef GMD_HAS_CUDA
    // Probe whether any supplied MLIP .so is CPU-only (HOST_EVAL without DEVICE_EVAL)
    // so `backend="auto"` transparently dispatches CPU-compiled MLIPs to CpuEngine.
    bool any_cpu_only_mlip = false;
    std::string cpu_only_mlip_path;
    const bool explicit_cpu =
        (req_backend == "cpu" || req_backend == "omp" || req_backend == "openmp");
    if (!explicit_cpu) {
      for (int32_t m = 0; m < pot->n_models; ++m) {
        const char* so_p = pot->models[m].so_path;
        if (!so_p || !so_p[0]) continue;
        void* probe_dl = dlopen(so_p, RTLD_NOW | RTLD_LOCAL);
        if (probe_dl) {
          auto fn_info = reinterpret_cast<gqc_mlip_cuda_get_info_fn>(
              dlsym(probe_dl, "gqc_mlip_cuda_get_info"));
          if (fn_info) {
            const gqc_mlip_cuda_info_t* info = fn_info();
            if (info && (info->capabilities & GQC_MLIP_CUDA_CAP_HOST_EVAL) != 0u &&
                (info->capabilities & GQC_MLIP_CUDA_CAP_DEVICE_EVAL) == 0u) {
              any_cpu_only_mlip = true;
              cpu_only_mlip_path = so_p;
            }
          }
          dlclose(probe_dl);
        }
        if (any_cpu_only_mlip) break;
      }
    }

    if (explicit_cpu) {
      use_cpu = true;
    } else if (req_backend == "cuda" || req_backend == "gpu") {
      if (any_cpu_only_mlip) {
        throw std::runtime_error(
            "MLIP bundle '" + cpu_only_mlip_path +
            "' was compiled for CPU host execution only; use device='cpu' (or recompile with target='cuda' or target='both')");
      }
      use_cpu = false;
    } else if (req_backend == "auto") {
      if (any_cpu_only_mlip) {
        if (pot->qmmm != nullptr) {
          throw std::runtime_error(
              "MLIP bundle '" + cpu_only_mlip_path +
              "' was compiled for CPU host execution only, which cannot be combined with "
              "GPU-only QM/MM embedding; recompile the MLIP with target='cuda' or target='both'.");
        }
        use_cpu = true;
      } else {
        int dev_count = 0;
        const cudaError_t ce = cudaGetDeviceCount(&dev_count);
        if (ce != cudaSuccess || dev_count <= 0) {
          cudaGetLastError();
          if (pot->qmmm == nullptr) {
            use_cpu = true;
          }
        }
      }
    } else {
      throw std::runtime_error("Unknown execution backend '" + req_backend +
                               "' (expected 'auto', 'cuda', or 'cpu')");
    }
#else
    (void)req_dev;
    if (req_backend == "cuda" || req_backend == "gpu") {
      throw std::runtime_error(kNoCudaBuildMsg);
    } else if (req_backend == "auto" || req_backend == "cpu" || req_backend == "omp" ||
               req_backend == "openmp") {
      use_cpu = true;
    } else {
      throw std::runtime_error("Unknown execution backend '" + req_backend +
                               "' (expected 'auto', 'cuda', or 'cpu')");
    }
#endif

    eng->nlocal = sys->n_atoms;
    if (use_cpu) {
      eng->backend_name = "cpu";
      eng->cpu_eng = std::make_unique<gmd::CpuEngine>();
      eng->cpu_eng->init(*sys, *pot, req_threads);
      *out_handle = eng.release();
      return 0;
    }

#ifdef GMD_HAS_CUDA
    eng->backend_name = "cuda";
    eng->device_id = req_dev;
    GMD_CUDA_TRY(cudaSetDevice(eng->device_id));
    eng->skin = (pot->skin_ang >= 0.0) ? pot->skin_ang : 1.0;
    for (int a = 0; a < 3; ++a) {
      eng->lo[a] = sys->lo[a];
      eng->box[a] = sys->box[a];
      eng->tilt[a] = sys->tilt[a];
      eng->pbc[a] = sys->pbc[a] ? 1 : 0;
      if (eng->box[a] <= 0.0) {
        throw std::runtime_error("System box dimensions must be positive");
      }
    }
    eng->sync_cell();

    eng->species_names.resize(sys->n_species);
    for (int32_t s = 0; s < sys->n_species; ++s) {
      eng->species_names[s] = sys->species_names[s] ? sys->species_names[s] : "";
    }
    eng->h_atom_species.assign(sys->atom_species, sys->atom_species + sys->n_atoms);
    eng->h_mass.assign(sys->masses, sys->masses + sys->n_atoms);
    if (sys->atom_ids) {
      eng->h_atom_ids.assign(sys->atom_ids, sys->atom_ids + sys->n_atoms);
    } else {
      eng->h_atom_ids.resize(sys->n_atoms);
      for (int32_t i = 0; i < sys->n_atoms; ++i) eng->h_atom_ids[i] = i + 1;
    }

    GMD_CUDA_TRY(cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking));

    // 1. Load compiled GQC potential .so bundle(s) if any.
    double max_rcut = 0.0;
    double max_csr_rcut = 0.0;
    eng->need_engine_csr = false;

    for (int32_t m = 0; m < pot->n_models; ++m) {
      const char* so_path = pot->models[m].so_path;
      if (!so_path || !so_path[0]) {
        throw std::runtime_error("Empty model so_path in gmd_potential_desc_t");
      }
      LoadedBundle lb;
      lb.scale = (pot->models[m].has_scale != 0) ? pot->models[m].scale : 1.0;

      // Active-atom subset hybrid path (pair_style hybrid / species-region / ONIOM ML-MM):
      // Spin up a compact sub-engine on the exact active subset sharing `eng->stream`.
      if (pot->models[m].dprc_mode == 0 && pot->models[m].n_active_atoms > 0 &&
          pot->models[m].active_atoms != nullptr) {
        const int32_t n_act = pot->models[m].n_active_atoms;
        std::vector<int32_t> act(pot->models[m].active_atoms,
                                 pot->models[m].active_atoms + n_act);
        std::vector<std::string> sub_sp_names;
        std::vector<int32_t> sys_sp_to_sub(sys->n_species, -1);
        std::vector<int32_t> sub_atom_sp(n_act);
        std::vector<double> sub_mass(n_act);
        std::vector<double> sub_pos(static_cast<size_t>(n_act) * 3);
        for (int32_t k = 0; k < n_act; ++k) {
          const int32_t idx = act[k];
          if (idx < 0 || idx >= eng->nlocal) {
            throw std::runtime_error("active_atoms index out of range in gmd_model_bundle_t");
          }
          const int32_t sp_i = eng->h_atom_species[idx];
          if (sys_sp_to_sub[sp_i] < 0) {
            sys_sp_to_sub[sp_i] = static_cast<int32_t>(sub_sp_names.size());
            sub_sp_names.push_back(eng->species_names[sp_i]);
          }
          sub_atom_sp[k] = sys_sp_to_sub[sp_i];
          sub_mass[k] = eng->h_mass[idx];
          sub_pos[3 * k + 0] = sys->positions[3 * idx + 0];
          sub_pos[3 * k + 1] = sys->positions[3 * idx + 1];
          sub_pos[3 * k + 2] = sys->positions[3 * idx + 2];
        }
        std::vector<const char*> sub_sp_cstr(sub_sp_names.size());
        for (size_t s = 0; s < sub_sp_names.size(); ++s) sub_sp_cstr[s] = sub_sp_names[s].c_str();

        gmd_system_desc_t sub_sys{};
        sub_sys.n_atoms = n_act;
        sub_sys.n_species = static_cast<int32_t>(sub_sp_cstr.size());
        sub_sys.species_names = sub_sp_cstr.data();
        sub_sys.atom_species = sub_atom_sp.data();
        sub_sys.masses = sub_mass.data();
        sub_sys.positions = sub_pos.data();
        for (int a = 0; a < 3; ++a) {
          sub_sys.lo[a] = eng->lo[a];
          sub_sys.box[a] = eng->box[a];
          sub_sys.tilt[a] = eng->tilt[a];
          sub_sys.pbc[a] = eng->pbc[a];
        }
        gmd_model_bundle_t sub_mb{};
        sub_mb.so_path = so_path;
        sub_mb.weights_path = pot->models[m].weights_path;
        gmd_potential_desc_t sub_pot{};
        sub_pot.n_models = 1;
        sub_pot.models = &sub_mb;
        sub_pot.skin_ang = eng->skin;
        gmd_exec_options_t sub_opts{};
        sub_opts.backend = "cuda";
        sub_opts.device_id = eng->device_id;

        if (gmd_engine_create_ex(&sub_sys, &sub_pot, &sub_opts, &lb.sub_eng) != 0 || !lb.sub_eng) {
          throw std::runtime_error("Failed to create hybrid subset sub-engine: " +
                                   g_last_global_error);
        }
        if (lb.sub_eng->stream) cudaStreamDestroy(lb.sub_eng->stream);
        lb.sub_eng->stream = eng->stream;
        lb.sub_eng->owns_stream = false;

        lb.has_subset = true;
        lb.n_active = n_act;
        GMD_CUDA_TRY(cudaMalloc(&lb.d_active_atoms, static_cast<size_t>(n_act) * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMemcpy(lb.d_active_atoms, act.data(),
                                static_cast<size_t>(n_act) * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
        eng->models.push_back(lb);
        continue;
      }
      lb.dl = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
      if (!lb.dl) {
        throw std::runtime_error(std::string("Failed to dlopen ") + so_path + ": " +
                                 (dlerror() ? dlerror() : "unknown"));
      }
      auto get_info =
          reinterpret_cast<gqc_mlip_cuda_get_info_fn>(dlsym(lb.dl, "gqc_mlip_cuda_get_info"));
      auto create_fn =
          reinterpret_cast<gqc_mlip_cuda_create_fn>(dlsym(lb.dl, "gqc_mlip_cuda_create"));
      lb.destroy_fn =
          reinterpret_cast<gqc_mlip_cuda_destroy_fn>(dlsym(lb.dl, "gqc_mlip_cuda_destroy"));
      lb.eval_dev =
          reinterpret_cast<gqc_mlip_cuda_eval_device_fn>(dlsym(lb.dl, "gqc_mlip_cuda_eval_device"));
      lb.eval_dev_async = reinterpret_cast<gqc_mlip_cuda_eval_device_async_fn>(
          dlsym(lb.dl, "gqc_mlip_cuda_eval_device_async"));
      lb.last_err =
          reinterpret_cast<gqc_mlip_cuda_last_error_fn>(dlsym(lb.dl, "gqc_mlip_cuda_last_error"));
      if (!get_info || !create_fn || !lb.destroy_fn || !lb.eval_dev) {
        lb.close();
        throw std::runtime_error(std::string("Shared library ") + so_path +
                                 " is missing gqc_mlip_cuda_* ABI symbols");
      }
      lb.info = get_info();
      if (!lb.info || lb.info->abi_version != GQC_MLIP_CUDA_ABI_VERSION) {
        lb.close();
        throw std::runtime_error(std::string("Incompatible GQC MLIP CUDA ABI in ") + so_path);
      }
      const char* wpath =
          (pot->models[m].weights_path && pot->models[m].weights_path[0])
              ? pot->models[m].weights_path
              : nullptr;
      if (create_fn(wpath, &lb.handle) != 0 || !lb.handle) {
        std::string diag = lb.last_err ? lb.last_err(nullptr) : "unknown";
        lb.close();
        throw std::runtime_error(std::string("gqc_mlip_cuda_create failed for ") + so_path +
                                 ": " + diag);
      }

      if (pot->models[m].dprc_mode != 0) {
        struct LbGuard {
          LoadedBundle* b;
          bool committed = false;
          ~LbGuard() {
            if (!committed && b) b->close();
          }
        } lb_guard{&lb, false};
        if (pot->models[m].n_active_atoms <= 0 || !pot->models[m].active_atoms) {
          throw std::runtime_error("dprc_mode=1 requires n_active_atoms > 0 (center_group)");
        }
        lb.dprc_mode = true;
        lb.dprc_n_center = pot->models[m].n_active_atoms;
        lb.dprc_env_cutoff = (pot->models[m].dprc_env_cutoff > 0.0)
                                 ? pot->models[m].dprc_env_cutoff
                                 : lb.info->rcut_angstrom;
        std::vector<int32_t> h_centers(pot->models[m].active_atoms,
                                       pot->models[m].active_atoms + lb.dprc_n_center);
        std::vector<uint8_t> h_is_c(eng->nlocal, 0u);
        for (int32_t idx : h_centers) {
          if (idx < 0 || idx >= eng->nlocal) {
            throw std::runtime_error("DPRc center_group atom index out of range");
          }
          h_is_c[idx] = 1u;
        }
        std::vector<int32_t> h_dt(eng->nlocal, -1);
        if (pot->models[m].dprc_atom_types != nullptr) {
          for (int32_t i = 0; i < eng->nlocal; ++i) {
            const int32_t t = pot->models[m].dprc_atom_types[i];
            if (t >= lb.info->n_types) {
              throw std::runtime_error("dprc_atom_types entry out of range for model");
            }
            h_dt[i] = t;
          }
        } else {
          for (int32_t i = 0; i < eng->nlocal; ++i) {
            const std::string& sym = eng->species_names[eng->h_atom_species[i]];
            int found = -1;
            for (int32_t a = 0; a < lb.info->n_types; ++a) {
              if (sym == lb.info->type_names[a]) {
                found = a;
                break;
              }
            }
            h_dt[i] = found;  // -1 skips virtual sites (e.g. TIP4P M-sites)
          }
        }
        const int32_t nloc = eng->nlocal;
        GMD_CUDA_TRY(
            cudaMalloc(&lb.d_dprc_centers, static_cast<size_t>(lb.dprc_n_center) * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&lb.d_dprc_center_x,
                                static_cast<size_t>(lb.dprc_n_center) * 3 * sizeof(double)));
        GMD_CUDA_TRY(cudaMalloc(&lb.d_dprc_is_center, static_cast<size_t>(nloc) * sizeof(uint8_t)));
        GMD_CUDA_TRY(cudaMalloc(&lb.d_dprc_types, static_cast<size_t>(nloc) * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&lb.d_dprc_count, sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&lb.d_halo_idx, static_cast<size_t>(nloc) * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&lb.d_halo_type, static_cast<size_t>(nloc) * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&lb.d_halo_x, static_cast<size_t>(nloc) * 3 * sizeof(double)));
        GMD_CUDA_TRY(cudaMalloc(&lb.d_halo_f, static_cast<size_t>(nloc) * 3 * sizeof(double)));
        GMD_CUDA_TRY(cudaMalloc(&lb.d_halo_tag, static_cast<size_t>(nloc) * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&lb.d_halo_map, static_cast<size_t>(nloc + 1) * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&lb.d_halo_cnt, static_cast<size_t>(nloc + 1) * sizeof(int32_t)));
        GMD_CUDA_TRY(
            cudaMalloc(&lb.d_halo_row_ptr, static_cast<size_t>(nloc + 1) * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMemcpy(lb.d_dprc_centers, h_centers.data(),
                                static_cast<size_t>(lb.dprc_n_center) * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(lb.d_dprc_is_center, h_is_c.data(),
                                static_cast<size_t>(nloc) * sizeof(uint8_t),
                                cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(lb.d_dprc_types, h_dt.data(),
                                static_cast<size_t>(nloc) * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
        gmd::dprc_init_identity_tags_kernel<<<(nloc + 255) / 256, 256, 0, eng->stream>>>(
            nloc, lb.d_halo_tag, lb.d_halo_map);
        eng->models.push_back(lb);
        lb_guard.committed = true;
        continue;
      }

      // Map system species -> model type indices (fall back to ordinal if species names unspecified).
      lb.sys_to_model.assign(sys->n_species, 0);
      for (int32_t s = 0; s < sys->n_species; ++s) {
        const std::string& sym = eng->species_names[s];
        int found = -1;
        for (int32_t a = 0; a < lb.info->n_types; ++a) {
          if (sym == lb.info->type_names[a]) {
            found = a;
            break;
          }
        }
        if (found < 0) {
          if (sym.size() >= 2 && sym[0] == 'T' && std::isdigit(static_cast<unsigned char>(sym[1])) &&
              s < lb.info->n_types) {
            found = s;
          } else {
            lb.close();
            throw std::runtime_error("Element '" + sym + "' not found in model " +
                                     (lb.info->model_id ? lb.info->model_id : so_path));
          }
        }
        lb.sys_to_model[s] = found;
      }

      // Only use CELL_AUTO on 3D periodic boxes (its 3D cell builder assumes periodic box).
      const bool all_pbc = (eng->pbc[0] && eng->pbc[1] && eng->pbc[2]);
      lb.use_cell_auto =
          all_pbc && ((lb.info->capabilities & GQC_MLIP_CUDA_CAP_CELL_AUTO) != 0);
      max_rcut = std::max(max_rcut, lb.info->rcut_angstrom);
      if (!lb.use_cell_auto) {
        eng->need_engine_csr = true;
        max_csr_rcut = std::max(max_csr_rcut, lb.info->rcut_angstrom);
      }

      GMD_CUDA_TRY(cudaMalloc(&lb.d_sys_to_model,
                              static_cast<size_t>(std::max(1, sys->n_species)) * sizeof(int32_t)));
      GMD_CUDA_TRY(cudaMemcpy(lb.d_sys_to_model, lb.sys_to_model.data(),
                              static_cast<size_t>(sys->n_species) * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
      eng->models.push_back(lb);
    }

    // 2. Upload optional GPU molecular topology & nonbonded force field.
    if (pot->topology) {
      const auto& tp = *pot->topology;
      if (tp.n_bonds > 0) {
        eng->n_bonds = tp.n_bonds;
        eng->has_topology = true;
        GMD_CUDA_TRY(cudaMalloc(&eng->d_bond_atoms,
                                static_cast<size_t>(tp.n_bonds) * 2 * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_bond_params,
                                static_cast<size_t>(tp.n_bonds) * 2 * sizeof(double)));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_bond_atoms, tp.bond_atoms,
                                static_cast<size_t>(tp.n_bonds) * 2 * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_bond_params, tp.bond_params,
                                static_cast<size_t>(tp.n_bonds) * 2 * sizeof(double),
                                cudaMemcpyHostToDevice));
      }
      if (tp.n_angles > 0) {
        eng->n_angles = tp.n_angles;
        eng->has_topology = true;
        GMD_CUDA_TRY(cudaMalloc(&eng->d_angle_atoms,
                                static_cast<size_t>(tp.n_angles) * 3 * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_angle_params,
                                static_cast<size_t>(tp.n_angles) * 2 * sizeof(double)));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_angle_atoms, tp.angle_atoms,
                                static_cast<size_t>(tp.n_angles) * 3 * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_angle_params, tp.angle_params,
                                static_cast<size_t>(tp.n_angles) * 2 * sizeof(double),
                                cudaMemcpyHostToDevice));
      }
      if (tp.n_dihedrals > 0) {
        eng->n_dihedrals = tp.n_dihedrals;
        eng->has_topology = true;
        GMD_CUDA_TRY(cudaMalloc(&eng->d_dih_atoms,
                                static_cast<size_t>(tp.n_dihedrals) * 4 * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_dih_params,
                                static_cast<size_t>(tp.n_dihedrals) * 3 * sizeof(double)));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_dih_atoms, tp.dihedral_atoms,
                                static_cast<size_t>(tp.n_dihedrals) * 4 * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_dih_params, tp.dihedral_params,
                                static_cast<size_t>(tp.n_dihedrals) * 3 * sizeof(double),
                                cudaMemcpyHostToDevice));
      }
      if (tp.n_urey_bradley > 0 && tp.ub_atoms && tp.ub_params) {
        eng->n_urey_bradley = tp.n_urey_bradley;
        eng->has_topology = true;
        GMD_CUDA_TRY(cudaMalloc(&eng->d_ub_atoms,
                                static_cast<size_t>(tp.n_urey_bradley) * 2 * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_ub_params,
                                static_cast<size_t>(tp.n_urey_bradley) * 2 * sizeof(double)));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_ub_atoms, tp.ub_atoms,
                                static_cast<size_t>(tp.n_urey_bradley) * 2 * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_ub_params, tp.ub_params,
                                static_cast<size_t>(tp.n_urey_bradley) * 2 * sizeof(double),
                                cudaMemcpyHostToDevice));
      }
      if (tp.n_impropers > 0 && tp.improper_atoms && tp.improper_params) {
        eng->n_impropers = tp.n_impropers;
        eng->has_topology = true;
        GMD_CUDA_TRY(cudaMalloc(&eng->d_imp_atoms,
                                static_cast<size_t>(tp.n_impropers) * 4 * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_imp_params,
                                static_cast<size_t>(tp.n_impropers) * 2 * sizeof(double)));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_imp_atoms, tp.improper_atoms,
                                static_cast<size_t>(tp.n_impropers) * 4 * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_imp_params, tp.improper_params,
                                static_cast<size_t>(tp.n_impropers) * 2 * sizeof(double),
                                cudaMemcpyHostToDevice));
      }
      if (tp.n_cmaps > 0 && tp.n_cmap_tables > 0 && tp.cmap_grid_dim >= 4 &&
          tp.cmap_atoms && tp.cmap_tables) {
        eng->n_cmaps = tp.n_cmaps;
        eng->cmap_grid_dim = tp.cmap_grid_dim;
        eng->has_topology = true;
        const size_t ntab =
            static_cast<size_t>(tp.n_cmap_tables) * tp.cmap_grid_dim * tp.cmap_grid_dim;
        GMD_CUDA_TRY(cudaMalloc(&eng->d_cmap_atoms,
                                static_cast<size_t>(tp.n_cmaps) * 9 * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_cmap_tables, ntab * sizeof(double)));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_cmap_atoms, tp.cmap_atoms,
                                static_cast<size_t>(tp.n_cmaps) * 9 * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_cmap_tables, tp.cmap_tables,
                                ntab * sizeof(double), cudaMemcpyHostToDevice));
      }
      if (tp.n_quartic_bonds > 0 && tp.qbond_atoms && tp.qbond_params) {
        eng->n_quartic_bonds = tp.n_quartic_bonds;
        eng->has_topology = true;
        GMD_CUDA_TRY(cudaMalloc(&eng->d_qbond_atoms,
                                static_cast<size_t>(tp.n_quartic_bonds) * 2 * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_qbond_params,
                                static_cast<size_t>(tp.n_quartic_bonds) * 4 * sizeof(double)));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_qbond_atoms, tp.qbond_atoms,
                                static_cast<size_t>(tp.n_quartic_bonds) * 2 * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_qbond_params, tp.qbond_params,
                                static_cast<size_t>(tp.n_quartic_bonds) * 4 * sizeof(double),
                                cudaMemcpyHostToDevice));
      }
      if (tp.n_bond_angle_cross > 0 && tp.ba_atoms && tp.ba_params) {
        eng->n_bond_angle_cross = tp.n_bond_angle_cross;
        eng->has_topology = true;
        GMD_CUDA_TRY(cudaMalloc(&eng->d_ba_atoms,
                                static_cast<size_t>(tp.n_bond_angle_cross) * 3 * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_ba_params,
                                static_cast<size_t>(tp.n_bond_angle_cross) * 5 * sizeof(double)));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_ba_atoms, tp.ba_atoms,
                                static_cast<size_t>(tp.n_bond_angle_cross) * 3 * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_ba_params, tp.ba_params,
                                static_cast<size_t>(tp.n_bond_angle_cross) * 5 * sizeof(double),
                                cudaMemcpyHostToDevice));
      }
      eng->lj_form = tp.lj_form;
      if (tp.enable_nonbonded || tp.n_pairs14 > 0) {
        eng->has_topology = true;
        GMD_CUDA_TRY(cudaMalloc(&eng->d_q, static_cast<size_t>(eng->nlocal) * sizeof(double)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_sigma, static_cast<size_t>(eng->nlocal) * sizeof(double)));
        GMD_CUDA_TRY(
            cudaMalloc(&eng->d_epsilon, static_cast<size_t>(eng->nlocal) * sizeof(double)));
        std::vector<double> zeros(eng->nlocal, 0.0);
        eng->h_q.assign(tp.charges ? tp.charges : zeros.data(),
                        (tp.charges ? tp.charges : zeros.data()) + eng->nlocal);
        GMD_CUDA_TRY(cudaMemcpy(eng->d_q, eng->h_q.data(),
                                static_cast<size_t>(eng->nlocal) * sizeof(double),
                                cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_sigma, tp.sigma ? tp.sigma : zeros.data(),
                                static_cast<size_t>(eng->nlocal) * sizeof(double),
                                cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_epsilon, tp.epsilon ? tp.epsilon : zeros.data(),
                                static_cast<size_t>(eng->nlocal) * sizeof(double),
                                cudaMemcpyHostToDevice));
        eng->comb_rule = tp.comb_rule;
        const char* nb_prec_env = std::getenv("GMD_NONBONDED_PRECISION");
        bool env_spfp = false;
        if (nb_prec_env != nullptr) {
          std::string s(nb_prec_env);
          for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
          env_spfp = (s == "spfp" || s == "mixed" || s == "fp32");
        }
        eng->nb_mixed_precision = (tp.mixed_precision != 0) || env_spfp;
      }
      if (tp.n_pairs14 > 0) {
        eng->n_pairs14 = tp.n_pairs14;
        std::vector<double> h_p14_params(static_cast<size_t>(tp.n_pairs14) * 3, 0.0);
        const bool has_lj_tab =
            (tp.n_lj_types > 0 && tp.atom_lj_types && tp.lj_sigma_table && tp.lj_epsilon_table);
        for (int32_t p = 0; p < tp.n_pairs14; ++p) {
          const int32_t i = tp.pairs14_atoms[2 * p + 0];
          const int32_t j = tp.pairs14_atoms[2 * p + 1];
          const double s_lj = tp.pairs14_scales[2 * p + 0];
          const double s_qq = tp.pairs14_scales[2 * p + 1];
          double sig = 0.0, eps = 0.0;
          if (has_lj_tab) {
            const size_t idx =
                static_cast<size_t>(tp.atom_lj_types[i]) * tp.n_lj_types + tp.atom_lj_types[j];
            sig = tp.lj_sigma_table[idx];
            eps = tp.lj_epsilon_table[idx];
          } else if (tp.sigma && tp.epsilon) {
            gmd::CpuEngine::combine_lj_host(
                tp.comb_rule, tp.sigma[i], tp.sigma[j], tp.epsilon[i], tp.epsilon[j], sig, eps);
          }
          eps *= s_lj;
          if (eps <= 0.0 || sig <= 0.0) {
            sig = 0.0;
            eps = 0.0;
          }
          h_p14_params[3 * p + 0] = sig;
          h_p14_params[3 * p + 1] = eps;
          h_p14_params[3 * p + 2] = s_qq * gmd::kCoulombEvAng;
        }
        GMD_CUDA_TRY(cudaMalloc(&eng->d_p14_atoms,
                                static_cast<size_t>(tp.n_pairs14) * 2 * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_p14_params,
                                static_cast<size_t>(tp.n_pairs14) * 3 * sizeof(double)));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_p14_atoms, tp.pairs14_atoms,
                                static_cast<size_t>(tp.n_pairs14) * 2 * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_p14_params, h_p14_params.data(),
                                static_cast<size_t>(tp.n_pairs14) * 3 * sizeof(double),
                                cudaMemcpyHostToDevice));
      }
      if (tp.n_lj_types > 0 && tp.atom_lj_types && tp.lj_sigma_table && tp.lj_epsilon_table) {
        eng->n_lj_types = tp.n_lj_types;
        eng->has_topology = true;
      }
      if (tp.enable_nonbonded) {
        int32_t csr_T = 0;
        std::vector<int32_t> csr_types;
        std::vector<double> csr_tab4;
        if (gmd::build_nb_tab4_host(
                eng->nlocal, tp.lj_form, tp.comb_rule,
                (tp.nb_rcut_ang > 0.0) ? tp.nb_rcut_ang : 10.0, 1024,
                tp.n_lj_types, tp.atom_lj_types, tp.lj_sigma_table, tp.lj_epsilon_table,
                tp.sigma, tp.epsilon, csr_T, csr_types, csr_tab4)) {
          eng->nb_csr_n_types = csr_T;
          GMD_CUDA_TRY(cudaMalloc(&eng->d_nb_csr_type,
                                  static_cast<size_t>(eng->nlocal) * sizeof(int32_t)));
          GMD_CUDA_TRY(cudaMalloc(&eng->d_nb_csr_tab4, csr_tab4.size() * sizeof(double)));
          GMD_CUDA_TRY(cudaMemcpy(eng->d_nb_csr_type, csr_types.data(),
                                  static_cast<size_t>(eng->nlocal) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice));
          GMD_CUDA_TRY(cudaMemcpy(eng->d_nb_csr_tab4, csr_tab4.data(),
                                  csr_tab4.size() * sizeof(double), cudaMemcpyHostToDevice));
        }
      }
      if (tp.n_vsites > 0 && tp.vsite_types && tp.vsite_atoms && tp.vsite_params) {
        eng->n_vsites = tp.n_vsites;
        eng->has_topology = true;
        GMD_CUDA_TRY(cudaMalloc(&eng->d_vsite_types,
                                static_cast<size_t>(tp.n_vsites) * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_vsite_atoms,
                                static_cast<size_t>(tp.n_vsites) * 4 * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_vsite_params,
                                static_cast<size_t>(tp.n_vsites) * 2 * sizeof(double)));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_vsite_types, tp.vsite_types,
                                static_cast<size_t>(tp.n_vsites) * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_vsite_atoms, tp.vsite_atoms,
                                static_cast<size_t>(tp.n_vsites) * 4 * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_vsite_params, tp.vsite_params,
                                static_cast<size_t>(tp.n_vsites) * 2 * sizeof(double),
                                cudaMemcpyHostToDevice));
        for (int32_t s = 0; s < tp.n_vsites; ++s) {
          const int32_t iv = tp.vsite_atoms[4 * s + 0];
          if (iv >= 0 && iv < eng->nlocal) eng->h_mass[iv] = 0.0;
        }
      }
      std::vector<int32_t> ex_rp;
      std::vector<int32_t> ex_ci;
      if (tp.enable_nonbonded) {
        eng->enable_nonbonded = true;
        eng->coul_method = tp.coul_method;
        eng->pme_grid_spacing = (tp.pme_grid_spacing > 0.0) ? tp.pme_grid_spacing : 1.0;
        eng->disp_lrc = tp.disp_lrc;
        eng->nb_rcut = (tp.nb_rcut_ang > 0.0) ? tp.nb_rcut_ang : 10.0;
        eng->coul_alpha = (tp.coul_alpha >= 0.0) ? tp.coul_alpha : 0.20;
        max_rcut = std::max(max_rcut, eng->nb_rcut);

        // Enable Morton-sorted 8x8 cluster-pair tile nonbonded in SPFP mode unless disabled.
        bool allow_cluster_nb = eng->nb_mixed_precision;
        if (const char* cl_env = std::getenv("GMD_NB_CLUSTER"); cl_env && cl_env[0] == '0') {
          allow_cluster_nb = false;
        }
        if (allow_cluster_nb) {
          eng->cluster_nb.init_lj_table(
              eng->nlocal, eng->lj_form, eng->comb_rule, eng->nb_rcut,
              eng->n_lj_types,
              (eng->n_lj_types > 0) ? tp.atom_lj_types : nullptr,
              (eng->n_lj_types > 0) ? tp.lj_sigma_table : nullptr,
              (eng->n_lj_types > 0) ? tp.lj_epsilon_table : nullptr,
              tp.sigma, tp.epsilon);
        }
        if (!eng->cluster_nb.active) {
          eng->need_engine_csr = true;
          max_csr_rcut = std::max(max_csr_rcut, eng->nb_rcut);
        }

        if (eng->coul_method == GMD_COUL_PME) {
          std::vector<double> h_q_vec(eng->nlocal, 0.0);
          if (tp.charges) h_q_vec.assign(tp.charges, tp.charges + eng->nlocal);
          const bool use_spfp_pme = eng->nb_mixed_precision && (pot->qmmm == nullptr);
          cudaStream_t pme_s = eng->stream;
          if (use_spfp_pme) {
            const char* hp_env = std::getenv("GMD_PME_HI_PRIO");
            const bool pme_hi_prio = !(hp_env && hp_env[0] == '0');
            int lo_prio = 0, hi_prio = 0;
            if (pme_hi_prio &&
                cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio) == cudaSuccess &&
                hi_prio < lo_prio) {
              GMD_CUDA_TRY(cudaStreamCreateWithPriority(&eng->pme_stream, cudaStreamNonBlocking,
                                                        hi_prio));
            } else {
              GMD_CUDA_TRY(cudaStreamCreateWithFlags(&eng->pme_stream, cudaStreamNonBlocking));
            }
            GMD_CUDA_TRY(cudaEventCreateWithFlags(&eng->ev_pme_start, cudaEventDisableTiming));
            GMD_CUDA_TRY(cudaEventCreateWithFlags(&eng->ev_pme_done, cudaEventDisableTiming));
            pme_s = eng->pme_stream;
          }
          eng->pme.init(eng->cell, eng->nb_rcut, tp.coul_alpha, eng->pme_grid_spacing,
                        h_q_vec, pme_s, use_spfp_pme);
          if (tp.n_exclusions > 0 && tp.excl_pairs) {
            eng->n_excl_pairs_pme = tp.n_exclusions;
            GMD_CUDA_TRY(cudaMalloc(&eng->d_excl_pairs_pme,
                                    static_cast<size_t>(tp.n_exclusions) * 2 * sizeof(int32_t)));
            GMD_CUDA_TRY(cudaMemcpy(eng->d_excl_pairs_pme, tp.excl_pairs,
                                    static_cast<size_t>(tp.n_exclusions) * 2 * sizeof(int32_t),
                                    cudaMemcpyHostToDevice));
          }
        }

        if (eng->disp_lrc) {
          // Reuse CpuEngine's exact multi-component / NBFix LRC precomputation
          gmd::CpuEngine lrc_helper;
          lrc_helper.n_atoms = eng->nlocal;
          lrc_helper.enable_nonbonded = true;
          lrc_helper.disp_lrc = 1;
          lrc_helper.comb_rule = eng->comb_rule;
          lrc_helper.lj_form = eng->lj_form;
          lrc_helper.n_lj_types = eng->n_lj_types;
          if (eng->n_lj_types > 0) {
            lrc_helper.atom_lj_type.assign(tp.atom_lj_types, tp.atom_lj_types + eng->nlocal);
            const size_t t2 = static_cast<size_t>(eng->n_lj_types) * eng->n_lj_types;
            lrc_helper.lj_sig_tab.assign(tp.lj_sigma_table, tp.lj_sigma_table + t2);
            lrc_helper.lj_eps_tab.assign(tp.lj_epsilon_table, tp.lj_epsilon_table + t2);
          } else {
            lrc_helper.sigma.assign(eng->nlocal, 0.0);
            lrc_helper.epsilon.assign(eng->nlocal, 0.0);
            if (tp.sigma) lrc_helper.sigma.assign(tp.sigma, tp.sigma + eng->nlocal);
            if (tp.epsilon) lrc_helper.epsilon.assign(tp.epsilon, tp.epsilon + eng->nlocal);
          }
          lrc_helper.precompute_lrc_sums();
          eng->lrc_c6_sum = lrc_helper.lrc_c6_sum;
          eng->lrc_c12_sum = lrc_helper.lrc_c12_sum;
        }

        // Build symmetric sorted per-atom exclusion CSR.
        std::vector<std::vector<int32_t>> adj(eng->nlocal);
        for (int32_t e = 0; e < tp.n_exclusions; ++e) {
          int32_t u = tp.excl_pairs[2 * e + 0];
          int32_t v = tp.excl_pairs[2 * e + 1];
          if (u >= 0 && u < eng->nlocal && v >= 0 && v < eng->nlocal && u != v) {
            adj[u].push_back(v);
            adj[v].push_back(u);
          }
        }
        ex_rp.assign(eng->nlocal + 1, 0);
        ex_ci.clear();
        for (int32_t i = 0; i < eng->nlocal; ++i) {
          auto& v = adj[i];
          std::sort(v.begin(), v.end());
          v.erase(std::unique(v.begin(), v.end()), v.end());
          ex_rp[i] = static_cast<int32_t>(ex_ci.size());
          ex_ci.insert(ex_ci.end(), v.begin(), v.end());
        }
        ex_rp[eng->nlocal] = static_cast<int32_t>(ex_ci.size());
        GMD_CUDA_TRY(cudaMalloc(&eng->d_excl_row_ptr,
                                static_cast<size_t>(eng->nlocal + 1) * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_excl_row_ptr, ex_rp.data(),
                                static_cast<size_t>(eng->nlocal + 1) * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
        if (!ex_ci.empty()) {
          GMD_CUDA_TRY(cudaMalloc(&eng->d_excl_col_idx, ex_ci.size() * sizeof(int32_t)));
          GMD_CUDA_TRY(cudaMemcpy(eng->d_excl_col_idx, ex_ci.data(),
                                  ex_ci.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
      }

      // Upload holonomic rigid constraints (SETTLE + coupled-cluster RATTLE).
      std::vector<int32_t> h_settle_atoms;
      std::vector<double> h_settle_params;
      std::vector<int32_t> raw_cons_atoms;
      std::vector<double> raw_cons_dists;
      if (tp.n_settle > 0 && tp.settle_atoms && tp.settle_params) {
        for (int32_t s = 0; s < tp.n_settle; ++s) {
          const int32_t io = tp.settle_atoms[3 * s + 0];
          const int32_t ih1 = tp.settle_atoms[3 * s + 1];
          const int32_t ih2 = tp.settle_atoms[3 * s + 2];
          const double roh = tp.settle_params[2 * s + 0];
          const double rhh = tp.settle_params[2 * s + 1];
          if (std::fabs(eng->h_mass[ih1] - eng->h_mass[ih2]) <=
              1e-6 * std::max(1.0, eng->h_mass[ih1])) {
            h_settle_atoms.insert(h_settle_atoms.end(), {io, ih1, ih2});
            h_settle_params.insert(h_settle_params.end(), {roh, rhh});
            ++eng->n_settle;
          } else {
            raw_cons_atoms.insert(raw_cons_atoms.end(), {io, ih1, io, ih2, ih1, ih2});
            raw_cons_dists.insert(raw_cons_dists.end(), {roh, roh, rhh});
          }
        }
      }
      if (tp.n_constraints > 0 && tp.constraint_atoms && tp.constraint_dists) {
        raw_cons_atoms.insert(raw_cons_atoms.end(), tp.constraint_atoms,
                              tp.constraint_atoms + 2 * tp.n_constraints);
        raw_cons_dists.insert(raw_cons_dists.end(), tp.constraint_dists,
                              tp.constraint_dists + tp.n_constraints);
      }
      eng->n_constraints = static_cast<int32_t>(raw_cons_dists.size());
      if (eng->n_settle > 0) {
        eng->has_topology = true;
        GMD_CUDA_TRY(cudaMalloc(&eng->d_settle_atoms, h_settle_atoms.size() * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_settle_params, h_settle_params.size() * sizeof(double)));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_settle_atoms, h_settle_atoms.data(),
                                h_settle_atoms.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_settle_params, h_settle_params.data(),
                                h_settle_params.size() * sizeof(double), cudaMemcpyHostToDevice));
        if (eng->enable_nonbonded && eng->nb_mixed_precision && eng->cluster_nb.active &&
            eng->models.empty() && pot->qmmm == nullptr && !eng->need_engine_csr &&
            eng->n_vsites == 0) {
          if (eng->water_nb.try_init(eng->nlocal, eng->lj_form, eng->n_settle,
                                     h_settle_atoms, h_settle_params, eng->h_q,
                                     ex_rp, ex_ci, eng->cluster_nb)) {
            if (!eng->ev_pme_start) {
              GMD_CUDA_TRY(cudaEventCreateWithFlags(&eng->ev_pme_start, cudaEventDisableTiming));
            }
            GMD_CUDA_TRY(cudaStreamCreateWithFlags(&eng->bonded_stream, cudaStreamNonBlocking));
            GMD_CUDA_TRY(cudaEventCreateWithFlags(&eng->ev_bonded_done, cudaEventDisableTiming));
          }
        }
      }
      if (eng->n_constraints > 0) {
        eng->has_topology = true;
        std::vector<int32_t> c_ptr, c_atoms;
        std::vector<double> c_dists;
        gmd::build_constraint_clusters(eng->nlocal, eng->n_constraints, raw_cons_atoms.data(),
                                       raw_cons_dists.data(), c_ptr, c_atoms, c_dists);
        eng->n_clusters = static_cast<int32_t>(c_ptr.size()) - 1;
        GMD_CUDA_TRY(cudaMalloc(&eng->d_cluster_ptr, c_ptr.size() * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_cluster_atoms, c_atoms.size() * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_cluster_dists, c_dists.size() * sizeof(double)));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_cluster_ptr, c_ptr.data(),
                                c_ptr.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_cluster_atoms, c_atoms.data(),
                                c_atoms.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_cluster_dists, c_dists.data(),
                                c_dists.size() * sizeof(double), cudaMemcpyHostToDevice));
      }
      if (eng->has_constraints()) {
        GMD_CUDA_TRY(cudaMalloc(&eng->d_x_prev,
                                static_cast<size_t>(eng->nlocal) * 3 * sizeof(double)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_cons_vir6, 6 * sizeof(double)));
        GMD_CUDA_TRY(cudaHostAlloc(&eng->h_cons_vir6, 6 * sizeof(double), cudaHostAllocDefault));
      }
    }

    if (pot->qmmm != nullptr) {
      eng->qmmm.init(*pot->qmmm, eng->nlocal, eng->h_q, /*engine_is_cuda=*/true, eng->device_id);
      if (eng->qmmm.periodic && (!eng->enable_nonbonded || eng->coul_method != GMD_COUL_PME)) {
        throw std::runtime_error(
            "Periodic QM/MM requires classical nonbonded topology with coul_method=PME");
      }
      const int32_t nqt = eng->qmmm.n_qm_total;
      const int32_t nqm = eng->qmmm.n_qm;
      const int32_t nlk = eng->qmmm.n_links;
      GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_atoms, static_cast<size_t>(nqm) * sizeof(int32_t)));
      GMD_CUDA_TRY(cudaMemcpy(eng->d_qmmm_atoms, eng->qmmm.qm_atoms.data(),
                              static_cast<size_t>(nqm) * sizeof(int32_t), cudaMemcpyHostToDevice));
      GMD_CUDA_TRY(
          cudaMalloc(&eng->d_qmmm_is_qm_or_link, static_cast<size_t>(eng->nlocal) * sizeof(uint8_t)));
      GMD_CUDA_TRY(cudaMemcpy(eng->d_qmmm_is_qm_or_link, eng->qmmm.is_qm_or_link_mm.data(),
                              static_cast<size_t>(eng->nlocal) * sizeof(uint8_t),
                              cudaMemcpyHostToDevice));
      if (nlk > 0) {
        std::vector<int32_t> lk_ql(static_cast<size_t>(nlk));
        std::vector<int32_t> lk_qs(static_cast<size_t>(nlk));
        std::vector<int32_t> lk_ms(static_cast<size_t>(nlk));
        for (int32_t l = 0; l < nlk; ++l) {
          lk_ql[l] = eng->qmmm.links[l].qm_local_pos;
          lk_qs[l] = eng->qmmm.links[l].qm_sys_idx;
          lk_ms[l] = eng->qmmm.links[l].mm_sys_idx;
        }
        GMD_CUDA_TRY(
            cudaMalloc(&eng->d_qmmm_link_qm_local, static_cast<size_t>(nlk) * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_link_qm_sys, static_cast<size_t>(nlk) * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_link_mm_sys, static_cast<size_t>(nlk) * sizeof(int32_t)));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_qmmm_link_qm_local, lk_ql.data(),
                                static_cast<size_t>(nlk) * sizeof(int32_t), cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_qmmm_link_qm_sys, lk_qs.data(),
                                static_cast<size_t>(nlk) * sizeof(int32_t), cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMemcpy(eng->d_qmmm_link_mm_sys, lk_ms.data(),
                                static_cast<size_t>(nlk) * sizeof(int32_t), cudaMemcpyHostToDevice));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_link_u, static_cast<size_t>(3 * nlk) * sizeof(double)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_link_r, static_cast<size_t>(nlk) * sizeof(double)));
        GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_link_alpha, static_cast<size_t>(nlk) * sizeof(double)));
      }
      GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_max_rad, sizeof(double)));
      GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_qm_x, static_cast<size_t>(3 * nqt) * sizeof(double)));
      GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_qm_q, static_cast<size_t>(nqt) * sizeof(double)));
      GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_phi, static_cast<size_t>(nqt) * sizeof(double)));
      GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_efield, static_cast<size_t>(3 * nqt) * sizeof(double)));
      GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_shift_ha, static_cast<size_t>(nqt) * sizeof(double)));
      GMD_CUDA_TRY(
          cudaMalloc(&eng->d_qmmm_resp_ha, static_cast<size_t>(nqt) * nqt * sizeof(double)));
      GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_f_qm_ha, static_cast<size_t>(3 * nqt) * sizeof(double)));
      GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_f_qm_ev, static_cast<size_t>(3 * nqt) * sizeof(double)));
      GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_mm_count, sizeof(int32_t)));
      GMD_CUDA_TRY(cudaHostAlloc(&eng->h_qmmm_mm_count, sizeof(int32_t), cudaHostAllocDefault));
      GMD_CUDA_TRY(
          cudaMalloc(&eng->d_qmmm_mm_idx, static_cast<size_t>(eng->nlocal) * sizeof(int32_t)));
      GMD_CUDA_TRY(
          cudaMalloc(&eng->d_qmmm_mm_x, static_cast<size_t>(3 * eng->nlocal) * sizeof(double)));
      GMD_CUDA_TRY(cudaMalloc(&eng->d_qmmm_mm_q, static_cast<size_t>(eng->nlocal) * sizeof(double)));
    }

    if (eng->models.empty() && !eng->has_topology && !eng->qmmm.active) {
      throw std::runtime_error(
          "Potential specification has neither compiled model .so, molecular topology, nor QM/MM");
    }

    eng->ghost_rcut = max_rcut;
    eng->engine_csr_rcut = max_csr_rcut;
    eng->single_model_direct_types =
        (eng->models.size() == 1 && !eng->models[0].has_subset && !eng->models[0].dprc_mode);

    // 3. Allocate local GPU buffers & upload initial coordinates/velocities/masses.
    const int32_t n = eng->nlocal;
    GMD_CUDA_TRY(cudaMalloc(&eng->d_v, static_cast<size_t>(n) * 3 * sizeof(double)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_x_hold, static_cast<size_t>(n) * 3 * sizeof(double)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_mass, static_cast<size_t>(n) * sizeof(double)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_inv_mass, static_cast<size_t>(n) * sizeof(double)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_map_array, static_cast<size_t>(n + 1) * sizeof(int32_t)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_ghost_counts, static_cast<size_t>(n + 1) * sizeof(int32_t)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_ghost_off, static_cast<size_t>(n + 1) * sizeof(int32_t)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_nlist_cnt, static_cast<size_t>(n + 1) * sizeof(int32_t)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_row_ptr, static_cast<size_t>(n + 1) * sizeof(int32_t)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_need_rebuild, sizeof(int32_t)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_ke, sizeof(double)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_thermo_rng_step, sizeof(uint64_t)));
    GMD_CUDA_TRY(cudaMemset(eng->d_thermo_rng_step, 0, sizeof(uint64_t)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_csvr_alpha, sizeof(double)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_ke6, 6 * sizeof(double)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_topo_ev7, 7 * sizeof(double)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_fire4, 4 * sizeof(double)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_thermo_ev13, 13 * sizeof(double)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_mlip_ev7_tmp, 7 * sizeof(double)));
    GMD_CUDA_TRY(cudaMalloc(&eng->d_step_cell, sizeof(gmd_engine_t::GmdStepCellDev)));
    GMD_CUDA_TRY(cudaHostAlloc(&eng->h_need_rebuild, sizeof(int32_t), cudaHostAllocDefault));
    GMD_CUDA_TRY(cudaHostAlloc(&eng->h_ke, sizeof(double), cudaHostAllocDefault));
    GMD_CUDA_TRY(cudaHostAlloc(&eng->h_ke6, 6 * sizeof(double), cudaHostAllocDefault));
    GMD_CUDA_TRY(cudaHostAlloc(&eng->h_scalar_i32, sizeof(int32_t), cudaHostAllocDefault));
    GMD_CUDA_TRY(cudaHostAlloc(&eng->h_topo_ev7, 7 * sizeof(double), cudaHostAllocDefault));
    GMD_CUDA_TRY(cudaHostAlloc(&eng->h_fire4, 4 * sizeof(double), cudaHostAllocDefault));
    GMD_CUDA_TRY(cudaHostAlloc(
        &eng->h_thermo_ring_ev13,
        static_cast<size_t>(gmd_engine_t::kThermoRingSlots) * 13 * sizeof(double),
        cudaHostAllocDefault));
    for (int k = 0; k < gmd_engine_t::kThermoRingSlots; ++k) {
      eng->thermo_ring[k].h_ev13 = eng->h_thermo_ring_ev13 + k * 13;
      GMD_CUDA_TRY(cudaEventCreateWithFlags(&eng->thermo_ring[k].ev, cudaEventDisableTiming));
    }

    std::vector<double> h_inv_m(n);
    for (int32_t i = 0; i < n; ++i) {
      h_inv_m[i] = (eng->h_mass[i] > 0.0) ? (1.0 / eng->h_mass[i]) : 0.0;
    }
    std::vector<int32_t> h_map(n + 1, -1);
    for (int32_t t = 1; t <= n; ++t) h_map[t] = t - 1;

    GMD_CUDA_TRY(cudaMemcpy(eng->d_mass, eng->h_mass.data(),
                            static_cast<size_t>(n) * sizeof(double), cudaMemcpyHostToDevice));
    GMD_CUDA_TRY(cudaMemcpy(eng->d_inv_mass, h_inv_m.data(),
                            static_cast<size_t>(n) * sizeof(double), cudaMemcpyHostToDevice));
    GMD_CUDA_TRY(cudaMemcpy(eng->d_map_array, h_map.data(),
                            static_cast<size_t>(n + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));

    if (sys->velocities) {
      GMD_CUDA_TRY(cudaMemcpy(eng->d_v, sys->velocities,
                              static_cast<size_t>(n) * 3 * sizeof(double),
                              cudaMemcpyHostToDevice));
    } else {
      GMD_CUDA_TRY(cudaMemset(eng->d_v, 0, static_cast<size_t>(n) * 3 * sizeof(double)));
    }

    eng->ensure_nall_cap(n * 2 + 256, /*preserve_local=*/false);
    GMD_CUDA_TRY(cudaMemcpy(eng->d_x, sys->positions,
                            static_cast<size_t>(n) * 3 * sizeof(double), cudaMemcpyHostToDevice));

    std::vector<int32_t> init_types(n);
    if (eng->single_model_direct_types) {
      for (int32_t i = 0; i < n; ++i) {
        init_types[i] = eng->models[0].sys_to_model[eng->h_atom_species[i]];
      }
    } else {
      init_types = eng->h_atom_species;
    }
    GMD_CUDA_TRY(cudaMemcpy(eng->d_sys_type, init_types.data(),
                            static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice));

    eng->update_box_grid();
    *out_handle = eng.release();
    return 0;
#else
    throw std::runtime_error(kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    g_last_global_error = ex.what();
    return 1;
  }
}

void gmd_engine_destroy(gmd_engine_handle_t handle) { delete handle; }

const char* gmd_engine_last_error(gmd_engine_handle_t handle) {
  return handle ? handle->last_error.c_str() : g_last_global_error.c_str();
}

int32_t gmd_engine_n_atoms(gmd_engine_handle_t handle) {
  return handle ? handle->nlocal : 0;
}

int32_t gmd_engine_eval(gmd_engine_handle_t handle,
                        double* out_pe_ev,
                        double* out_forces_ev_ang,
                        double* out_virial6_ev) {
  if (!handle) return 1;
  try {
    if (handle->cpu_eng) {
      handle->cpu_eng->rebuild_neighbors();
      double pe = 0.0;
      double vir6[6] = {};
      handle->cpu_eng->evaluate(/*need_e=*/true, /*need_v=*/(out_virial6_ev != nullptr), pe, vir6);
      if (out_pe_ev) *out_pe_ev = pe;
      if (out_forces_ev_ang) {
        std::memcpy(out_forces_ev_ang, handle->cpu_eng->f.data(),
                    static_cast<size_t>(handle->nlocal) * 3 * sizeof(double));
      }
      if (out_virial6_ev) {
        for (int c = 0; c < 6; ++c) out_virial6_ev[c] = vir6[c];
      }
      return 0;
    }
#ifdef GMD_HAS_CUDA
    GMD_CUDA_TRY(cudaSetDevice(handle->device_id));
    handle->rebuild_neighbors();
    GMD_CUDA_TRY(cudaMemsetAsync(handle->d_f, 0,
                                 static_cast<size_t>(handle->nall) * 3 * sizeof(double),
                                 handle->stream));
    double pe = 0.0;
    double vir6[6] = {};
    handle->evaluate_potential(/*ago=*/0, /*need_e=*/true,
                               /*need_v=*/(out_virial6_ev != nullptr), &pe,
                               out_virial6_ev ? vir6 : nullptr);
    if (out_forces_ev_ang) {
      GMD_CUDA_TRY(cudaMemcpyAsync(out_forces_ev_ang, handle->d_f,
                                   static_cast<size_t>(handle->nlocal) * 3 * sizeof(double),
                                   cudaMemcpyDeviceToHost, handle->stream));
    }
    GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
    if (out_pe_ev) *out_pe_ev = pe;
    if (out_virial6_ev) {
      for (int c = 0; c < 6; ++c) out_virial6_ev[c] = vir6[c];
    }
    return 0;
#else
    throw std::runtime_error(kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_engine_get_positions(gmd_engine_handle_t handle, double* out_xyz) {
  if (!handle || !out_xyz) return 1;
  try {
    if (handle->cpu_eng) {
      std::memcpy(out_xyz, handle->cpu_eng->x.data(),
                  static_cast<size_t>(handle->nlocal) * 3 * sizeof(double));
      return 0;
    }
#ifdef GMD_HAS_CUDA
    GMD_CUDA_TRY(cudaSetDevice(handle->device_id));
    GMD_CUDA_TRY(cudaMemcpyAsync(out_xyz, handle->d_x,
                                 static_cast<size_t>(handle->nlocal) * 3 * sizeof(double),
                                 cudaMemcpyDeviceToHost, handle->stream));
    GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
    return 0;
#else
    throw std::runtime_error(kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_engine_set_positions(gmd_engine_handle_t handle, const double* xyz) {
  if (!handle || !xyz) return 1;
  try {
    if (handle->cpu_eng) {
      std::memcpy(handle->cpu_eng->x.data(), xyz,
                  static_cast<size_t>(handle->nlocal) * 3 * sizeof(double));
      handle->cpu_eng->rebuild_neighbors();
      return 0;
    }
#ifdef GMD_HAS_CUDA
    GMD_CUDA_TRY(cudaSetDevice(handle->device_id));
    GMD_CUDA_TRY(cudaMemcpyAsync(handle->d_x, xyz,
                                 static_cast<size_t>(handle->nlocal) * 3 * sizeof(double),
                                 cudaMemcpyHostToDevice, handle->stream));
    GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
    handle->neighbors_valid = false;
    return 0;
#else
    throw std::runtime_error(kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_engine_get_velocities(gmd_engine_handle_t handle, double* out_vel) {
  if (!handle || !out_vel) return 1;
  try {
    if (handle->cpu_eng) {
      std::memcpy(out_vel, handle->cpu_eng->v.data(),
                  static_cast<size_t>(handle->nlocal) * 3 * sizeof(double));
      return 0;
    }
#ifdef GMD_HAS_CUDA
    GMD_CUDA_TRY(cudaSetDevice(handle->device_id));
    GMD_CUDA_TRY(cudaMemcpyAsync(out_vel, handle->d_v,
                                 static_cast<size_t>(handle->nlocal) * 3 * sizeof(double),
                                 cudaMemcpyDeviceToHost, handle->stream));
    GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
    return 0;
#else
    throw std::runtime_error(kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_engine_set_velocities(gmd_engine_handle_t handle, const double* vel) {
  if (!handle || !vel) return 1;
  try {
    if (handle->cpu_eng) {
      std::memcpy(handle->cpu_eng->v.data(), vel,
                  static_cast<size_t>(handle->nlocal) * 3 * sizeof(double));
      return 0;
    }
#ifdef GMD_HAS_CUDA
    GMD_CUDA_TRY(cudaSetDevice(handle->device_id));
    GMD_CUDA_TRY(cudaMemcpyAsync(handle->d_v, vel,
                                 static_cast<size_t>(handle->nlocal) * 3 * sizeof(double),
                                 cudaMemcpyHostToDevice, handle->stream));
    GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
    return 0;
#else
    throw std::runtime_error(kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_engine_get_forces(gmd_engine_handle_t handle, double* out_forces) {
  if (!handle || !out_forces) return 1;
  try {
    if (handle->cpu_eng) {
      std::memcpy(out_forces, handle->cpu_eng->f.data(),
                  static_cast<size_t>(handle->nlocal) * 3 * sizeof(double));
      return 0;
    }
#ifdef GMD_HAS_CUDA
    GMD_CUDA_TRY(cudaSetDevice(handle->device_id));
    GMD_CUDA_TRY(cudaMemcpyAsync(out_forces, handle->d_f,
                                 static_cast<size_t>(handle->nlocal) * 3 * sizeof(double),
                                 cudaMemcpyDeviceToHost, handle->stream));
    GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
    return 0;
#else
    throw std::runtime_error(kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_engine_get_box(gmd_engine_handle_t handle, double out_lo[3], double out_box[3]) {
  if (!handle) return 1;
  if (handle->cpu_eng) {
    for (int a = 0; a < 3; ++a) {
      if (out_lo) out_lo[a] = handle->cpu_eng->lo[a];
      if (out_box) out_box[a] = handle->cpu_eng->box[a];
    }
    return 0;
  }
  for (int a = 0; a < 3; ++a) {
    if (out_lo) out_lo[a] = handle->lo[a];
    if (out_box) out_box[a] = handle->box[a];
  }
  return 0;
}

int32_t gmd_engine_set_box(gmd_engine_handle_t handle, const double lo[3], const double box[3]) {
  if (!handle || !box) return 1;
  try {
    if (handle->cpu_eng) {
      for (int a = 0; a < 3; ++a) {
        if (lo) handle->cpu_eng->lo[a] = lo[a];
        if (box[a] <= 0.0) throw std::runtime_error("Box lengths must be positive");
        handle->cpu_eng->box[a] = box[a];
      }
      handle->cpu_eng->sync_cell();
      handle->cpu_eng->rebuild_neighbors();
      return 0;
    }
#ifdef GMD_HAS_CUDA
    GMD_CUDA_TRY(cudaSetDevice(handle->device_id));
    for (int a = 0; a < 3; ++a) {
      if (lo) handle->lo[a] = lo[a];
      if (box[a] <= 0.0) throw std::runtime_error("Box lengths must be positive");
      handle->box[a] = box[a];
    }
    handle->update_box_grid();
    handle->invalidate_topo_graph();
    handle->has_cell_hold = false;
    handle->neighbors_valid = false;
    return 0;
#else
    throw std::runtime_error(kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_engine_get_cell(gmd_engine_handle_t handle,
                            double out_lo[3],
                            double out_box[3],
                            double out_tilt[3]) {
  if (!handle) return 1;
  if (handle->cpu_eng) {
    for (int a = 0; a < 3; ++a) {
      if (out_lo) out_lo[a] = handle->cpu_eng->lo[a];
      if (out_box) out_box[a] = handle->cpu_eng->box[a];
      if (out_tilt) out_tilt[a] = handle->cpu_eng->tilt[a];
    }
    return 0;
  }
  for (int a = 0; a < 3; ++a) {
    if (out_lo) out_lo[a] = handle->lo[a];
    if (out_box) out_box[a] = handle->box[a];
    if (out_tilt) out_tilt[a] = handle->tilt[a];
  }
  return 0;
}

int32_t gmd_engine_set_cell(gmd_engine_handle_t handle,
                            const double lo[3],
                            const double box[3],
                            const double tilt[3]) {
  if (!handle || !box) return 1;
  try {
    if (handle->cpu_eng) {
      for (int a = 0; a < 3; ++a) {
        if (lo) handle->cpu_eng->lo[a] = lo[a];
        if (box[a] <= 0.0) throw std::runtime_error("Box lengths must be positive");
        handle->cpu_eng->box[a] = box[a];
        if (tilt) handle->cpu_eng->tilt[a] = tilt[a];
      }
      handle->cpu_eng->sync_cell();
      handle->cpu_eng->rebuild_neighbors();
      return 0;
    }
#ifdef GMD_HAS_CUDA
    GMD_CUDA_TRY(cudaSetDevice(handle->device_id));
    for (int a = 0; a < 3; ++a) {
      if (lo) handle->lo[a] = lo[a];
      if (box[a] <= 0.0) throw std::runtime_error("Box lengths must be positive");
      handle->box[a] = box[a];
      if (tilt) handle->tilt[a] = tilt[a];
    }
    handle->update_box_grid();
    handle->invalidate_topo_graph();
    handle->has_cell_hold = false;
    handle->neighbors_valid = false;
    return 0;
#else
    throw std::runtime_error(kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_engine_run_stage(gmd_engine_handle_t handle,
                             const gmd_stage_desc_t* stage,
                             gmd_stage_result_t* out_result) {
  if (!handle || !stage) return 1;
  gmd_stage_result_t res{};
  try {
    if (handle->cpu_eng) {
      handle->cpu_eng->run_stage(*stage, res);
      if (out_result) *out_result = res;
      return 0;
    }
#ifdef GMD_HAS_CUDA
    GMD_CUDA_TRY(cudaSetDevice(handle->device_id));
    const std::string ens =
        gmd::fmt_detail::to_lower(stage->ensemble ? stage->ensemble : "nve");
    const std::string sname = (stage->name && stage->name[0]) ? stage->name : ens;
    const std::string prod_stage_name =
        (stage->name && stage->name[0]) ? std::string(stage->name) : std::string("production");
    const bool verbose = (stage->verbose != 0);
    const gmd::ProgressReporter prog = gmd::ProgressReporter::from_stage(*stage);
    const int64_t check_every = std::max<int64_t>(1, stage->check_every > 0 ? stage->check_every : 5);
    const uint64_t seed = (stage->seed != 0) ? stage->seed : 12345ULL;
    const int32_t n_real = std::max<int32_t>(1, handle->nlocal - handle->n_vsites);
    const int64_t ndof = handle->constrained_ndof();

    std::unique_ptr<gmd::TrajectoryWriter> traj;
    if (stage->traj_path && stage->traj_path[0] && stage->traj_every > 0) {
      traj = std::make_unique<gmd::TrajectoryWriter>(
          stage->traj_path, handle->nlocal, stage->dt_fs > 0.0 ? stage->dt_fs : 0.5,
          stage->traj_append != 0);
    }
    std::vector<double> h_traj_x, h_traj_v;
    auto dump_traj_frame = [&](int64_t st_idx, double t_fs, double pe_now) {
      if (!traj) return;
      if (h_traj_x.empty()) {
        h_traj_x.resize(static_cast<size_t>(handle->nlocal) * 3);
        h_traj_v.resize(static_cast<size_t>(handle->nlocal) * 3);
      }
      GMD_CUDA_TRY(cudaMemcpyAsync(h_traj_x.data(), handle->d_x,
                                   h_traj_x.size() * sizeof(double),
                                   cudaMemcpyDeviceToHost, handle->stream));
      GMD_CUDA_TRY(cudaMemcpyAsync(h_traj_v.data(), handle->d_v,
                                   h_traj_v.size() * sizeof(double),
                                   cudaMemcpyDeviceToHost, handle->stream));
      GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
      const bool is_min_ens =
          (ens == "minimize" || ens == "min" || ens == "fire" || ens == "cg" ||
           ens == "lbfgs" || ens == "l-bfgs" || ens == "minimize_cg" ||
           ens == "minimize_lbfgs");
      traj->write_frame(st_idx, t_fs, pe_now, handle->lo, handle->box, handle->pbc,
                        handle->species_names, handle->h_atom_species,
                        h_traj_x.data(), is_min_ens ? nullptr : h_traj_v.data(),
                        handle->tilt);
    };

    // ========================================================================
    // Mode A: GPU Energy Minimization (FIRE / CG / L-BFGS + optional `box/relax`)
    // ========================================================================
    if (ens == "minimize" || ens == "min" || ens == "fire" ||
        ens == "cg" || ens == "lbfgs" || ens == "l-bfgs" ||
        ens == "minimize_cg" || ens == "minimize_lbfgs") {
      const gmd::MinimizeConfig mcfg =
          gmd::min_detail::parse_minimize_config(*stage, ens, handle->pbc);
      if (mcfg.style != "fire" || mcfg.any_cell_relax) {
        GMD_CUDA_TRY(cudaMemsetAsync(handle->d_v, 0,
                                     static_cast<size_t>(handle->nlocal) * 3 * sizeof(double),
                                     handle->stream));
        std::vector<double> x_opt(static_cast<size_t>(handle->nlocal) * 3);
        GMD_CUDA_TRY(cudaMemcpyAsync(x_opt.data(), handle->d_x,
                                     x_opt.size() * sizeof(double),
                                     cudaMemcpyDeviceToHost, handle->stream));
        GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
        double lo_opt[3] = {handle->lo[0], handle->lo[1], handle->lo[2]};
        double box_opt[3] = {handle->box[0], handle->box[1], handle->box[2]};
        double tilt_opt[3] = {handle->tilt[0], handle->tilt[1], handle->tilt[2]};
        std::vector<double> inv_m(handle->nlocal, 1.0);
        for (int32_t i = 0; i < handle->nlocal; ++i) {
          inv_m[i] = (handle->h_mass[i] > 0.0) ? (1.0 / handle->h_mass[i]) : 0.0;
        }
        bool have_prev_box = false;
        double prev_box[3] = {handle->box[0], handle->box[1], handle->box[2]};
        double prev_tilt[3] = {handle->tilt[0], handle->tilt[1], handle->tilt[2]};
        std::vector<double> x_hold_host = x_opt;
        const double half_skin_sq = (0.5 * handle->skin) * (0.5 * handle->skin);
        int32_t ago_g = 0;

        auto eval_cb = [&](const std::vector<double>& x_in, const double lo_in[3],
                           const double box_in[3], const double tilt_in[3], bool need_v,
                           double& pe_out, std::vector<double>& f_out, double vir_out[6],
                           int64_t& rebuilds_ref) {
          bool cell_changed = !have_prev_box;
          for (int a = 0; a < 3; ++a) {
            handle->lo[a] = lo_in[a];
            if (std::fabs(box_in[a] - prev_box[a]) > 1e-12 ||
                std::fabs(tilt_in[a] - prev_tilt[a]) > 1e-12) {
              cell_changed = true;
            }
            handle->box[a] = box_in[a];
            handle->tilt[a] = tilt_in[a];
            prev_box[a] = box_in[a];
            prev_tilt[a] = tilt_in[a];
          }
          have_prev_box = true;
          bool need_rb = cell_changed || (handle->skin <= 0.0);
          if (cell_changed) {
            // Recompute n_img, ghost_aabb, cell grid dimensions & CUB buffers for new cell!
            handle->update_box_grid();
          } else {
            handle->sync_cell();
          }
          if (!need_rb) {
            for (int32_t i = 0; i < handle->nlocal; ++i) {
              const double dx = x_in[3 * i + 0] - x_hold_host[3 * i + 0];
              const double dy = x_in[3 * i + 1] - x_hold_host[3 * i + 1];
              const double dz = x_in[3 * i + 2] - x_hold_host[3 * i + 2];
              if (dx * dx + dy * dy + dz * dz > half_skin_sq) {
                need_rb = true;
                break;
              }
            }
          }
          GMD_CUDA_TRY(cudaMemcpyAsync(handle->d_x, x_in.data(),
                                       x_in.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, handle->stream));
          if (need_rb) {
            handle->rebuild_neighbors();
            GMD_CUDA_TRY(cudaMemcpyAsync(x_hold_host.data(), handle->d_x,
                                         x_hold_host.size() * sizeof(double),
                                         cudaMemcpyDeviceToHost, handle->stream));
            ago_g = 0;
            ++rebuilds_ref;
          } else {
            handle->sync_vsites_and_ghosts_before_eval();
            ++ago_g;
          }
          GMD_CUDA_TRY(cudaMemsetAsync(handle->d_f, 0,
                                       static_cast<size_t>(handle->nall) * 3 * sizeof(double),
                                       handle->stream));
          handle->evaluate_potential(ago_g, /*need_e=*/true, need_v, &pe_out, vir_out);
          f_out.resize(static_cast<size_t>(handle->nlocal) * 3);
          GMD_CUDA_TRY(cudaMemcpyAsync(f_out.data(), handle->d_f,
                                       f_out.size() * sizeof(double),
                                       cudaMemcpyDeviceToHost, handle->stream));
          GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
        };
        auto traj_cb = [&](int64_t st_idx, double pe_now) {
          if (traj) dump_traj_frame(st_idx, 0.0, pe_now);
        };
        gmd::run_general_minimize(handle->nlocal, inv_m.data(), x_opt, lo_opt, box_opt, tilt_opt,
                                  *stage, mcfg, sname, "gpu", eval_cb, traj_cb, res);
        for (int a = 0; a < 3; ++a) {
          handle->lo[a] = lo_opt[a];
          handle->box[a] = box_opt[a];
          handle->tilt[a] = tilt_opt[a];
        }
        handle->update_box_grid();
        GMD_CUDA_TRY(cudaMemcpyAsync(handle->d_x, x_opt.data(),
                                     x_opt.size() * sizeof(double),
                                     cudaMemcpyHostToDevice, handle->stream));
        GMD_CUDA_TRY(cudaMemsetAsync(handle->d_v, 0,
                                     static_cast<size_t>(handle->nlocal) * 3 * sizeof(double),
                                     handle->stream));
        handle->rebuild_neighbors();
        GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
        if (out_result) *out_result = res;
        return 0;
      }
      const double fmax_tol = (stage->fmax_ev_ang > 0.0) ? stage->fmax_ev_ang : 0.05;
      const double max_step = (stage->max_step_ang > 0.0) ? stage->max_step_ang : 0.10;
      double dt_ps = ((stage->dt_fs > 0.0) ? stage->dt_fs : 1.0) * 1e-3;
      const double dt_max_ps = 10.0 * dt_ps;
      const double dt_min_ps = 1e-3 * dt_ps;
      const double alpha_start = 0.25;
      double alpha = alpha_start;
      const double f_inc = 1.10, f_dec = 0.50, f_alpha = 0.99;
      const int n_min_fire = 5;
      // Uniform unit mass (12.0 amu scale) preconditioning so light H and heavy atoms relax equally fast.
      const double inv_m_fire = gmd::kFtm2v / 12.0;
      int n_pos = 0;

      GMD_CUDA_TRY(cudaMemsetAsync(handle->d_v, 0,
                                   static_cast<size_t>(handle->nlocal) * 3 * sizeof(double),
                                   handle->stream));
      handle->rebuild_neighbors();
      GMD_CUDA_TRY(cudaMemsetAsync(handle->d_f, 0,
                                   static_cast<size_t>(handle->nall) * 3 * sizeof(double),
                                   handle->stream));
      double pe = 0.0;
      double vir6[6] = {};
      handle->evaluate_potential(/*ago=*/0, /*need_e=*/true,
                                 /*need_v=*/(stage->compute_virial != 0), &pe, vir6);
      double fm4[4] = {};
      handle->compute_fire_metrics_sync(fm4);
      double fmax = fm4[3];

      if (verbose) {
        std::printf("[gmd:%s] FIRE minimize start: PotEng %.10f eV | Fmax %.6f eV/A (target %.6f)\n",
                    sname.c_str(), pe, fmax, fmax_tol);
        std::fflush(stdout);
      }

      const auto t0 = std::chrono::steady_clock::now();
      const double half_skin_sq = (0.5 * handle->skin) * (0.5 * handle->skin);
      int32_t ago = 0;
      int64_t rebuilds = 0;
      int64_t done_steps = 0;
      bool converged = (fmax <= fmax_tol);

      for (int64_t st = 1; st <= stage->steps && !converged; ++st) {
        handle->compute_fire_metrics_sync(fm4);
        const double P = fm4[0], v2 = fm4[1], f2 = fm4[2];
        fmax = fm4[3];
        if (fmax <= fmax_tol) {
          converged = true;
          break;
        }

        double c_v = 0.0, c_f = 0.0;
        if (st == 1) {
          c_v = 0.0;
          c_f = 0.0;
        } else if (P > 0.0) {
          c_v = 1.0 - alpha;
          c_f = (f2 > 1e-30) ? (alpha * std::sqrt(v2 / f2)) : 0.0;
          ++n_pos;
          if (n_pos > n_min_fire) {
            dt_ps = std::min(dt_ps * f_inc, dt_max_ps);
            alpha *= f_alpha;
          }
        } else {
          n_pos = 0;
          dt_ps = std::max(dt_ps * f_dec, dt_min_ps);
          alpha = alpha_start;
          c_v = 0.0;
          c_f = 0.0;
        }

        const double half_dt_accel = 0.5 * dt_ps * inv_m_fire;
        GMD_CUDA_TRY(gmd::compiled_loops::launch_fire_mix_kick_step(
            handle->nlocal, c_v, c_f, half_dt_accel, dt_ps, max_step, half_skin_sq,
            handle->d_f, handle->d_x_hold, handle->d_x, handle->d_v, handle->d_need_rebuild,
            handle->stream));

        GMD_CUDA_TRY(cudaMemcpyAsync(handle->h_need_rebuild, handle->d_need_rebuild,
                                     sizeof(int32_t), cudaMemcpyDeviceToHost, handle->stream));
        GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
        if (handle->skin <= 0.0 || *handle->h_need_rebuild != 0) {
          handle->rebuild_neighbors();
          GMD_CUDA_TRY(cudaMemsetAsync(handle->d_f, 0,
                                       static_cast<size_t>(handle->nall) * 3 * sizeof(double),
                                       handle->stream));
          ago = 0;
          ++rebuilds;
        } else {
          handle->sync_vsites_and_ghosts_before_eval();
          ++ago;
        }

        const bool need_log =
            (stage->thermo_every > 0 && (st % stage->thermo_every == 0 || st == stage->steps)) ||
            (traj && (st % stage->traj_every == 0));
        handle->evaluate_potential(ago, need_log, false, &pe, nullptr);
        GMD_CUDA_TRY(gmd::compiled_loops::launch_fire_kick_unit_mass(
            handle->nlocal, half_dt_accel, handle->d_f, handle->d_v, handle->stream));

        done_steps = st;
        if (traj && (st % stage->traj_every == 0)) dump_traj_frame(st, 0.0, pe);
        if (verbose && stage->thermo_every > 0 && (st % stage->thermo_every == 0)) {
          std::printf("MinStep %lld PotEng %.10f Fmax %.6f dt_fs %.3f\n",
                      static_cast<long long>(st), pe, fmax, dt_ps * 1e3);
          std::fflush(stdout);
        }
        if (prog.should_report(st, stage->steps)) {
          GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
          const double elapsed_s =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          if (prog.emit_no_throw(sname.c_str(), st, stage->steps, elapsed_s, 0.0)) {
            // Clear fictitious FIRE velocities before aborting so subsequent MD sees zero v.
            GMD_CUDA_TRY(cudaMemsetAsync(handle->d_v, 0,
                                         static_cast<size_t>(handle->nlocal) * 3 * sizeof(double),
                                         handle->stream));
            GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
            throw gmd::ProgressAbortedError();
          }
        }
      }

      // Final exact energy + fmax evaluation after loop exit.
      GMD_CUDA_TRY(cudaMemsetAsync(handle->d_f, 0,
                                   static_cast<size_t>(handle->nall) * 3 * sizeof(double),
                                   handle->stream));
      handle->evaluate_potential(ago, /*need_e=*/true,
                                 /*need_v=*/(stage->compute_virial != 0), &pe, vir6);
      handle->compute_fire_metrics_sync(fm4);
      fmax = fm4[3];
      if (fmax <= fmax_tol) converged = true;
      GMD_CUDA_TRY(cudaMemsetAsync(handle->d_v, 0,
                                   static_cast<size_t>(handle->nlocal) * 3 * sizeof(double),
                                   handle->stream));
      GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));

      const double wall_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (prog.enabled() && done_steps > 0 && done_steps < stage->steps &&
          (done_steps % prog.every_steps != 0)) {
        prog.emit(sname.c_str(), done_steps, stage->steps, wall_s, 0.0, /*is_final=*/true);
      }
      if (verbose) {
        std::printf("[gmd:%s] FIRE minimize %s in %lld steps (%.4f s): PotEng %.10f eV | Fmax %.6f eV/A\n",
                    sname.c_str(), converged ? "CONVERGED" : "finished",
                    static_cast<long long>(done_steps), wall_s, pe, fmax);
        std::fflush(stdout);
      }

      res.steps_completed = done_steps;
      res.rebuilds = rebuilds;
      res.wall_seconds = wall_s;
      res.ms_per_step = (done_steps > 0) ? (wall_s * 1000.0 / done_steps) : 0.0;
      res.final_pe_ev = pe;
      res.final_fmax_ev_ang = fmax;
      res.final_volume_ang3 = handle->cell.volume();
      res.converged = converged ? 1 : 0;
      for (int c = 0; c < 6; ++c) res.virial6_ev[c] = vir6[c];
      for (int a = 0; a < 3; ++a) {
        res.final_box_ang[a] = handle->box[a];
        res.final_tilt_ang[a] = handle->tilt[a];
      }
      if (out_result) *out_result = res;
      return 0;
    }

    // ========================================================================
    // Mode B: GPU-Resident Molecular Dynamics (NVE / NVT-CSVR / NVT-Langevin / NPT-CRescale)
    // ========================================================================
    if (handle->has_constraints()) {
      handle->project_initial_positions();
    }
    if (stage->init_temp_k == 0.0) {
      handle->init_maxwell_boltzmann(0.0, seed);
    } else if (stage->init_temp_k > 0.0) {
      handle->init_maxwell_boltzmann(stage->init_temp_k, seed);
    } else if (handle->has_constraints()) {
      handle->apply_velocity_constraints();
    }

    const bool use_csvr = (ens == "csvr" || ens == "nvt_csvr" || ens == "nvt" ||
                           ens == "npt" || ens == "npt_crescale");
    const bool use_langevin = (ens == "langevin" || ens == "nvt_langevin");
    const bool use_npt = (ens == "npt" || ens == "npt_crescale");
    const double dt_fs = (stage->dt_fs > 0.0) ? stage->dt_fs : 0.5;
    const double temp_k = (stage->temp_k >= 0.0) ? stage->temp_k : 300.0;
    const double tau_fs = (stage->tau_fs > 0.0) ? stage->tau_fs : 100.0;
    const double tau_p_fs = (stage->tau_p_fs > 0.0) ? stage->tau_p_fs : 1000.0;
    const double beta_t =
        (stage->compressibility_bar_inv > 0.0) ? stage->compressibility_bar_inv : 4.5e-5;

    handle->rebuild_neighbors();
    GMD_CUDA_TRY(cudaMemsetAsync(handle->d_f, 0,
                                 static_cast<size_t>(handle->nall) * 3 * sizeof(double),
                                 handle->stream));
    double pe0 = 0.0;
    double vir6[6] = {};
    const bool want_vir0 = (stage->compute_virial != 0) || use_npt;
    handle->evaluate_potential(/*ago=*/0, /*need_e=*/true, want_vir0, &pe0, vir6);
    double ke6_0[6] = {};
    handle->compute_ke_tensor6_sync(ke6_0);
    const double ke0 = 0.5 * (ke6_0[0] + ke6_0[1] + ke6_0[2]);
    const double temp0 = 2.0 * ke0 / (static_cast<double>(ndof) * gmd::kBoltzEv);
    const double vol0 = handle->cell.volume();
    double press6_bar[6] = {};
    double press_bar = 0.0;
    if (want_vir0) {
      const double conv0 = gmd::kEvAng3ToBar / vol0;
      for (int c = 0; c < 6; ++c) press6_bar[c] = (ke6_0[c] + vir6[c]) * conv0;
      press_bar = (press6_bar[0] + press6_bar[1] + press6_bar[2]) / 3.0;
    }

    if (verbose) {
      if (!handle->models.empty()) {
        const auto* info = handle->models[0].info;
        std::printf("[gmd] model=%s arch=%s prec=%s rcut=%.3f A skin=%.3f A\n",
                    info->model_id ? info->model_id : "?",
                    info->architecture ? info->architecture : "?",
                    info->precision_mode ? info->precision_mode : "?",
                    handle->ghost_rcut, handle->skin);
      } else {
        std::printf("[gmd] classical-topology bonds=%d angles=%d dihedrals=%d pairs14=%d nb_rcut=%.2f A\n",
                    handle->n_bonds, handle->n_angles, handle->n_dihedrals,
                    handle->n_pairs14, handle->nb_rcut);
      }
      std::printf("[gmd] atoms=%d ghosts=%d edges=%d box=(%.4f, %.4f, %.4f) cells=(%d,%d,%d)\n",
                  handle->nlocal, handle->nall - handle->nlocal, handle->total_edges,
                  handle->box[0], handle->box[1], handle->box[2],
                  handle->nc[0], handle->nc[1], handle->nc[2]);
      std::printf("Step %lld Temp %.6f PotEng %.10f KinEng %.10f TotEng %.10f\n",
                  0LL, temp0, pe0, ke0, pe0 + ke0);
      std::fflush(stdout);
    }

    if (stage->dump_forces_path && stage->dump_forces_path[0] &&
        stage->steps == 0 && stage->warmup == 0) {
      std::vector<double> hf(static_cast<size_t>(handle->nlocal) * 3);
      GMD_CUDA_TRY(cudaMemcpy(hf.data(), handle->d_f, hf.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
      std::ofstream ofs(stage->dump_forces_path);
      ofs << std::setprecision(16);
      for (int32_t i = 0; i < handle->nlocal; ++i) {
        ofs << handle->h_atom_ids[i] << " " << hf[3 * i + 0] << " "
            << hf[3 * i + 1] << " " << hf[3 * i + 2] << "\n";
      }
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
        res.final_tilt_ang[a] = handle->tilt[a];
      }
      if (out_result) *out_result = res;
      return 0;
    }

    std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
    std::normal_distribution<double> std_norm(0.0, 1.0);
    const double dt_ps = dt_fs * 1e-3;
    const double half_dt_ftm2v = 0.5 * dt_ps * gmd::kFtm2v;
    const double half_skin_sq = (0.5 * handle->skin) * (0.5 * handle->skin);
    const int blk_n = (handle->nlocal + 255) / 256;
    const double dt_over_tau = (tau_fs > 0.0) ? (dt_fs / tau_fs) : 0.0;
    const double lang_c1 = use_langevin ? std::exp(-dt_over_tau) : 1.0;
    const double lang_c2_base =
        use_langevin ? std::sqrt(std::max(0.0, 1.0 - lang_c1 * lang_c1) *
                                 gmd::kBoltzEv * temp_k / gmd::kMvv2e)
                     : 0.0;
    const double target_ke = 0.5 * static_cast<double>(ndof) * gmd::kBoltzEv * temp_k;

    int32_t ago = 0;
    int64_t rebuild_count = 0;
    double prod_etot_min = 1e300;
    double prod_etot_max = -1e300;
    int64_t prod_thermo_samples = 0;
    double last_pe = pe0, last_ke = ke0, last_temp = temp0;
    int64_t thermo_head = 0;
    int64_t thermo_tail = 0;

    auto consume_thermo_slot = [&](int64_t idx) {
      const auto& sl = handle->thermo_ring[idx % gmd_engine_t::kThermoRingSlots];
      const double* ev13 = sl.h_ev13;
      const double pe_s = sl.host_pe_offset + ev13[0];
      const double* ke6_s = ev13 + 7;
      const double ke_s = 0.5 * (ke6_s[0] + ke6_s[1] + ke6_s[2]);
      const double etot_s = pe_s + ke_s;
      const double temp_s = 2.0 * ke_s / (static_cast<double>(ndof) * gmd::kBoltzEv);
      last_pe = pe_s;
      last_ke = ke_s;
      last_temp = temp_s;
      if (sl.has_virial) {
        const double conv = gmd::kEvAng3ToBar / sl.vol;
        for (int c = 0; c < 6; ++c) {
          vir6[c] = sl.host_vir_offset[c] + ev13[1 + c];
          press6_bar[c] = (ke6_s[c] + vir6[c]) * conv;
        }
        press_bar = (press6_bar[0] + press6_bar[1] + press6_bar[2]) / 3.0;
      }
      if (sl.in_prod) {
        prod_etot_min = std::min(prod_etot_min, etot_s);
        prod_etot_max = std::max(prod_etot_max, etot_s);
        ++prod_thermo_samples;
      }
      if (sl.print_line) {
        std::printf("Step %lld Temp %.6f PotEng %.10f KinEng %.10f TotEng %.10f\n",
                    static_cast<long long>(sl.step), temp_s, pe_s, ke_s, etot_s);
        std::fflush(stdout);
      }
    };
    auto drain_thermo_ready = [&]() {
      while (thermo_tail < thermo_head) {
        const auto& sl = handle->thermo_ring[thermo_tail % gmd_engine_t::kThermoRingSlots];
        const cudaError_t q = cudaEventQuery(sl.ev);
        if (q == cudaErrorNotReady) break;
        GMD_CUDA_TRY(q);
        consume_thermo_slot(thermo_tail);
        ++thermo_tail;
      }
    };
    auto flush_thermo_all = [&]() {
      while (thermo_tail < thermo_head) {
        const auto& sl = handle->thermo_ring[thermo_tail % gmd_engine_t::kThermoRingSlots];
        GMD_CUDA_TRY(cudaEventSynchronize(sl.ev));
        consume_thermo_slot(thermo_tail);
        ++thermo_tail;
      }
    };

    auto t_warmup_start = std::chrono::steady_clock::now();
    auto t_prod_start = t_warmup_start;

    auto maybe_report_md_progress = [&](int64_t step_now, bool in_prod_now, int64_t prod_step_now) {
      if (!prog.enabled()) return;
      const char* st_lbl = in_prod_now ? prod_stage_name.c_str() : "warmup";
      const int64_t st_cur = in_prod_now ? prod_step_now : step_now;
      const int64_t st_tot = in_prod_now ? stage->steps : stage->warmup;
      if (!prog.should_report(st_cur, st_tot)) return;
      GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
      drain_thermo_ready();
      const auto now = std::chrono::steady_clock::now();
      const double elapsed_s = std::chrono::duration<double>(
          now - (in_prod_now ? t_prod_start : t_warmup_start)).count();
      prog.emit(st_lbl, st_cur, st_tot, elapsed_s, dt_fs);
    };

    const int64_t total_steps = stage->warmup + stage->steps;
    const int64_t eff_check_every =
        (stage->check_every > 0)
            ? check_every
            : ((handle->water_nb.active && handle->skin >= 1.8 && dt_fs <= 2.5) ? 10 : check_every);
    const int64_t baro_every =
        use_npt ? gmd::compute_crescale_baro_every(stage->check_every, eff_check_every, dt_fs,
                                                   tau_p_fs, total_steps)
                : check_every;
    double eff_half_skin_sq = half_skin_sq;
    bool force_rebuild_next = false;
    bool check_skin_next = false;
    handle->upload_step_cell(eff_half_skin_sq);

    for (int64_t step = 1; step <= total_steps; ++step) {
      if (step == stage->warmup + 1) {
        GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
        flush_thermo_all();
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
          (traj != nullptr) && in_prod && (prod_step % stage->traj_every == 0);
      const bool need_baro = use_npt && (step % baro_every == 0);
      const bool need_e = need_thermo || need_traj;
      const bool need_v = (need_thermo && stage->compute_virial != 0) || need_baro;
      const bool async_thermo = need_thermo && !need_traj && !need_baro;
      const bool has_cons = handle->has_constraints();

      // Check skin rebuild flag BEFORE choosing whole-step CUDA Graph vs rebuild path:
      // when *h_need_rebuild == 0 on a check_every step (or immediately after a barostat
      // rescale via `check_skin_next`), this step STILL runs inside the whole-step CUDA
      // Graph with zero stale neighbor steps!
      bool pre_need_rebuild = force_rebuild_next;
      bool pre_solute_only = false;
      const bool do_pre_skin_read =
          !pre_need_rebuild && handle->skin > 0.0 && eff_check_every > 1 &&
          ((step % eff_check_every == 0) || check_skin_next);
      check_skin_next = false;
      if (do_pre_skin_read) {
        GMD_CUDA_TRY(cudaMemcpyAsync(handle->h_need_rebuild, handle->d_need_rebuild,
                                     sizeof(int32_t), cudaMemcpyDeviceToHost, handle->stream));
        GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
        const int32_t rb_mask = *handle->h_need_rebuild;
        pre_need_rebuild = (rb_mask != 0);
        pre_solute_only = (rb_mask == 2) && handle->water_nb.active &&
                          handle->water_nb.has_water_grid &&
                          gmd_engine_t::boxes_equal(handle->water_nb.cached_w_cell, handle->cell);
      }

      // Whole-step CUDA Graph fast path for pure classical topology NVE / NVT / non-barostat NPT
      // steady-state steps: collapses all ~22 kernels (Verlet1 + SETTLE/RATTLE + skin check +
      // ghosts + NBNxM + overlapped cuFFT PME + bonded + Verlet2 + thermostat + velocity cons)
      // into ONE single cudaGraphLaunch per step with ZERO host synchronizations!
      // On NPT barostat steps, `upload_step_cell` updates device-resident `d_step_cell` via a
      // tiny async H2D copy so the captured graph stays hot without re-capture or instantiation.
      const int graph_mode = use_langevin ? 1 : (use_csvr ? 2 : 0);
      const double graph_p1 = use_langevin ? lang_c1 : (use_csvr ? target_ke : 0.0);
      const double graph_p2 = use_langevin ? lang_c2_base : (use_csvr ? dt_over_tau : 0.0);
      const bool can_whole_step_graph =
          handle->models.empty() && handle->has_topology && !handle->qmmm.active &&
          handle->skin > 0.0 && eff_check_every > 1 && !pre_need_rebuild &&
          !need_thermo && !need_traj && !need_baro &&
          !handle->topo_whole_step_disabled;
      if (can_whole_step_graph) {
        if (handle->topo_whole_step_graph_exec != nullptr && !handle->topo_whole_step_dirty &&
            handle->topo_whole_step_mode == graph_mode &&
            handle->topo_whole_step_dt == dt_ps &&
            handle->topo_whole_step_p1 == graph_p1 &&
            handle->topo_whole_step_p2 == graph_p2 &&
            handle->topo_whole_step_seed == seed) {
          GMD_CUDA_TRY(cudaGraphLaunch(handle->topo_whole_step_graph_exec, handle->stream));
          ++ago;
          maybe_report_md_progress(step, in_prod, prod_step);
          continue;
        }
        const char* env_tg = std::getenv("GMD_TOPO_GRAPH");
        if (env_tg && (std::string(env_tg) == "0" || std::string(env_tg) == "false")) {
          handle->topo_whole_step_disabled = true;
        } else {
          const gmd::GmdBox* d_cell_ptr = &handle->d_step_cell->cell;
          const double* d_hs2_ptr = &handle->d_step_cell->eff_half_skin_sq;
          double pe_cap = 0.0;
          double vir_cap[6] = {};
          double img_cap = 0.0;
          cudaError_t cap_err =
              cudaStreamBeginCapture(handle->stream, cudaStreamCaptureModeThreadLocal);
          if (cap_err == cudaSuccess) {
            try {
              GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half1(
                  handle->nlocal, dt_ps, half_dt_ftm2v, 0.0, d_hs2_ptr,
                  handle->d_inv_mass, handle->d_f, handle->d_x_hold, handle->d_x, handle->d_v,
                  has_cons ? handle->d_x_prev : nullptr,
                  has_cons ? nullptr : handle->d_need_rebuild,
                  use_csvr ? handle->d_ke : nullptr, handle->stream));
              if (has_cons) {
                const bool skin_done = handle->apply_position_constraints(
                    /*update_vel=*/true, dt_ps, /*need_v=*/false, d_cell_ptr,
                    /*fuse_skin_check=*/true, 0.0, d_hs2_ptr);
                if (!skin_done) {
                  gmd::check_skin_rebuild_kernel<<<blk_n, 256, 0, handle->stream>>>(
                      handle->nlocal, 0.0, handle->d_inv_mass,
                      handle->d_x_hold, handle->d_x, handle->d_need_rebuild,
                      handle->water_nb.active ? handle->water_nb.d_skip_skin : nullptr, d_hs2_ptr);
                }
              }
              handle->sync_vsites_and_ghosts_before_eval(d_cell_ptr);
              bool deferred_f32_merge = false;
              handle->evaluate_potential_pre_qmmm(/*ago=*/1, false, false, pe_cap, vir_cap,
                                                  img_cap, nullptr, d_cell_ptr,
                                                  &deferred_f32_merge);
              handle->evaluate_potential_post_qmmm(false, false, nullptr, img_cap, pe_cap, vir_cap,
                                                   nullptr, d_cell_ptr);
              if (use_langevin) {
                if (deferred_f32_merge) {
                  GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_merge_two_f32_langevin_dev(
                      handle->nlocal, half_dt_ftm2v, lang_c1, lang_c2_base, seed,
                      handle->d_thermo_rng_step, handle->cluster_nb.d_f_f32,
                      handle->pme.d_f_pme_f32, handle->d_f, handle->d_inv_mass, handle->d_v,
                      handle->stream));
                } else {
                  GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_langevin_dev(
                      handle->nlocal, half_dt_ftm2v, lang_c1, lang_c2_base, seed,
                      handle->d_thermo_rng_step, handle->d_inv_mass, handle->d_f, handle->d_v,
                      handle->stream));
                }
                gmd::bump_u64_kernel<<<1, 1, 0, handle->stream>>>(handle->d_thermo_rng_step);
                if (has_cons) handle->apply_velocity_constraints(d_cell_ptr);
              } else {
                const bool fuse_ke = use_csvr && !has_cons;
                if (fuse_ke) {
                  // d_ke was zeroed at t=0 by verlet_half1 (zero cudaMemsetAsync gap!).
                  if (deferred_f32_merge) {
                    GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_merge_two_f32_ke(
                        handle->nlocal, half_dt_ftm2v, gmd::kMvv2e,
                        handle->cluster_nb.d_f_f32, handle->pme.d_f_pme_f32,
                        handle->d_f, handle->d_inv_mass, handle->d_v, handle->d_mass,
                        handle->d_ke, handle->stream));
                  } else {
                    GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_ke(
                        handle->nlocal, half_dt_ftm2v, gmd::kMvv2e, handle->d_inv_mass,
                        handle->d_f, handle->d_v, handle->d_mass, handle->d_ke, handle->stream));
                  }
                } else if (deferred_f32_merge) {
                  GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_merge_two_f32(
                      handle->nlocal, half_dt_ftm2v, handle->cluster_nb.d_f_f32,
                      handle->pme.d_f_pme_f32, handle->d_f, handle->d_inv_mass, handle->d_v,
                      handle->stream));
                } else {
                  GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2(
                      handle->nlocal, half_dt_ftm2v, handle->d_inv_mass, handle->d_f, handle->d_v,
                      handle->stream));
                }
                if (has_cons) handle->apply_velocity_constraints(d_cell_ptr);
                if (use_csvr) {
                  if (!fuse_ke) {
                    // d_ke was zeroed at t=0 by verlet_half1 (zero cudaMemsetAsync gap!).
                    GMD_CUDA_TRY(gmd::compiled_loops::launch_kinetic_energy(
                        handle->nlocal, gmd::kMvv2e, handle->d_mass, handle->d_v, handle->d_ke,
                        handle->stream));
                  }
                  gmd::compute_csvr_alpha_kernel<<<1, 1, 0, handle->stream>>>(
                      handle->d_ke, target_ke, ndof, dt_over_tau, seed,
                      handle->d_thermo_rng_step, handle->d_csvr_alpha);
                  GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_velocities(
                      handle->nlocal, 1.0, handle->d_csvr_alpha, handle->d_v, handle->stream));
                }
              }
            } catch (...) {
              cudaGraph_t bad_g = nullptr;
              cudaStreamEndCapture(handle->stream, &bad_g);
              if (bad_g) cudaGraphDestroy(bad_g);
              cudaGetLastError();
              handle->topo_whole_step_disabled = true;
              goto whole_step_fallback;
            }
            cudaGraph_t g = nullptr;
            cap_err = cudaStreamEndCapture(handle->stream, &g);
            if (cap_err == cudaSuccess && g != nullptr) {
              bool ready = false;
              if (handle->topo_whole_step_graph_exec != nullptr) {
                cudaGraphExecUpdateResultInfo upd_info{};
                if (cudaGraphExecUpdate(handle->topo_whole_step_graph_exec, g, &upd_info) ==
                        cudaSuccess &&
                    upd_info.result == cudaGraphExecUpdateSuccess) {
                  ready = true;
                } else {
                  cudaGetLastError();
                  cudaGraphExecDestroy(handle->topo_whole_step_graph_exec);
                  handle->topo_whole_step_graph_exec = nullptr;
                }
              }
              if (!ready) {
                if (cudaGraphInstantiate(&handle->topo_whole_step_graph_exec, g, nullptr, nullptr,
                                         0) == cudaSuccess &&
                    handle->topo_whole_step_graph_exec != nullptr) {
                  ready = true;
                }
              }
              cudaGraphDestroy(g);
              if (ready) {
                handle->topo_whole_step_mode = graph_mode;
                handle->topo_whole_step_dt = dt_ps;
                handle->topo_whole_step_p1 = graph_p1;
                handle->topo_whole_step_p2 = graph_p2;
                handle->topo_whole_step_seed = seed;
                handle->topo_whole_step_dirty = false;
                GMD_CUDA_TRY(cudaGraphLaunch(handle->topo_whole_step_graph_exec, handle->stream));
                ++ago;
                maybe_report_md_progress(step, in_prod, prod_step);
                continue;
              }
            } else if (g != nullptr) {
              cudaGraphDestroy(g);
            }
          }
          cudaGetLastError();
          handle->topo_whole_step_disabled = true;
        }
      }
    whole_step_fallback:

      // A. Velocity Verlet first half-step (+ optional SETTLE / RATTLE position constraints).
      GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half1(
          handle->nlocal, dt_ps, half_dt_ftm2v, eff_half_skin_sq, nullptr,
          handle->d_inv_mass, handle->d_f, handle->d_x_hold, handle->d_x, handle->d_v,
          has_cons ? handle->d_x_prev : nullptr,
          has_cons ? nullptr : handle->d_need_rebuild,
          nullptr, handle->stream));
      if (has_cons) {
        const bool skin_done = handle->apply_position_constraints(
            /*update_vel=*/true, dt_ps, need_v, /*d_cell=*/nullptr,
            /*fuse_skin_check=*/true, eff_half_skin_sq);
        if (!skin_done) {
          gmd::check_skin_rebuild_kernel<<<blk_n, 256, 0, handle->stream>>>(
              handle->nlocal, eff_half_skin_sq, handle->d_inv_mass,
              handle->d_x_hold, handle->d_x, handle->d_need_rebuild,
              handle->water_nb.active ? handle->water_nb.d_skip_skin : nullptr);
        }
      }

      // B. Amortized neighbor rebuild check (zero sync on steady-state steps!).
      bool do_rebuild = false;
      bool post_solute_only = false;
      if (handle->skin <= 0.0) {
        do_rebuild = true;
      } else if (pre_need_rebuild) {
        do_rebuild = true;
      } else if (eff_check_every == 1) {
        GMD_CUDA_TRY(cudaMemcpyAsync(handle->h_need_rebuild, handle->d_need_rebuild,
                                     sizeof(int32_t), cudaMemcpyDeviceToHost, handle->stream));
        GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
        const int32_t rb_mask = *handle->h_need_rebuild;
        do_rebuild = (rb_mask != 0);
        post_solute_only = (rb_mask == 2) && handle->water_nb.active &&
                           handle->water_nb.has_water_grid &&
                           gmd_engine_t::boxes_equal(handle->water_nb.cached_w_cell, handle->cell);
      }

      if (do_rebuild) {
        // Re-check d_need_rebuild after this step's skin check when attempting solute-only
        // rebuild from a pre-step check so a water O crossing half_skin on THIS step upgrades
        // cleanly to a full rebuild!
        bool do_sol_only = post_solute_only && !force_rebuild_next;
        if (!do_sol_only && pre_solute_only && !force_rebuild_next) {
          GMD_CUDA_TRY(cudaMemcpyAsync(handle->h_need_rebuild, handle->d_need_rebuild,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, handle->stream));
          GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
          do_sol_only = (*handle->h_need_rebuild == 2);
        }
        handle->rebuild_neighbors(do_sol_only);
        GMD_CUDA_TRY(cudaMemsetAsync(handle->d_f, 0,
                                     static_cast<size_t>(handle->nall) * 3 * sizeof(double),
                                     handle->stream));
        if (!do_sol_only) {
          eff_half_skin_sq = half_skin_sq;
          force_rebuild_next = false;
          handle->upload_step_cell(eff_half_skin_sq);
        }
        ago = 0;
        ++rebuild_count;
      } else {
        handle->sync_vsites_and_ghosts_before_eval();
        ++ago;
      }

      // C. Potential evaluation (single CUDA Graph launch on ago > 0; zero host sync on
      //    non-thermo steps, async thermo steps, AND fused barostat evaluation!).
      double pe = 0.0;
      double async_host_pe = 0.0;
      double async_host_vir6[6] = {};
      bool fallback_deferred_f32_merge = false;
      const bool fused_baro_ev13 = need_baro && !async_thermo;
      if (async_thermo || fused_baro_ev13) {
        if (fused_baro_ev13) {
          flush_thermo_all();
        }
        GMD_CUDA_TRY(
            cudaMemsetAsync(handle->d_thermo_ev13, 0, 13 * sizeof(double), handle->stream));
        handle->evaluate_potential_async_ev(
            ago, need_e, need_v, handle->d_thermo_ev13, async_host_pe, async_host_vir6,
            &fallback_deferred_f32_merge);
        if (need_v && has_cons) {
          gmd::add_vec6_kernel<<<1, 32, 0, handle->stream>>>(handle->d_cons_vir6,
                                                             handle->d_thermo_ev13 + 1);
        }
      } else {
        if (need_thermo) {
          flush_thermo_all();
        }
        handle->evaluate_potential(ago, need_e, need_v, need_e ? &pe : nullptr,
                                   need_v ? vir6 : nullptr);
        if (need_v && has_cons) {
          GMD_CUDA_TRY(cudaMemcpyAsync(handle->h_cons_vir6, handle->d_cons_vir6,
                                       6 * sizeof(double), cudaMemcpyDeviceToHost, handle->stream));
          GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
          for (int c = 0; c < 6; ++c) vir6[c] += handle->h_cons_vir6[c];
        }
      }

      // D & E. Velocity Verlet second half-step + optional thermostat (+ velocity projection).
      if (use_langevin) {
        if (fallback_deferred_f32_merge) {
          GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_merge_two_f32_langevin_dev(
              handle->nlocal, half_dt_ftm2v, lang_c1, lang_c2_base, seed,
              handle->d_thermo_rng_step, handle->cluster_nb.d_f_f32, handle->pme.d_f_pme_f32,
              handle->d_f, handle->d_inv_mass, handle->d_v, handle->stream));
        } else {
          GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_langevin_dev(
              handle->nlocal, half_dt_ftm2v, lang_c1, lang_c2_base, seed,
              handle->d_thermo_rng_step, handle->d_inv_mass, handle->d_f, handle->d_v,
              handle->stream));
        }
        gmd::bump_u64_kernel<<<1, 1, 0, handle->stream>>>(handle->d_thermo_rng_step);
        if (has_cons) handle->apply_velocity_constraints();
      } else {
        const bool fuse_ke = use_csvr && !has_cons;
        if (fuse_ke) {
          GMD_CUDA_TRY(cudaMemsetAsync(handle->d_ke, 0, sizeof(double), handle->stream));
          if (fallback_deferred_f32_merge) {
            GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_merge_two_f32_ke(
                handle->nlocal, half_dt_ftm2v, gmd::kMvv2e,
                handle->cluster_nb.d_f_f32, handle->pme.d_f_pme_f32,
                handle->d_f, handle->d_inv_mass, handle->d_v, handle->d_mass,
                handle->d_ke, handle->stream));
          } else {
            GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_ke(
                handle->nlocal, half_dt_ftm2v, gmd::kMvv2e, handle->d_inv_mass,
                handle->d_f, handle->d_v, handle->d_mass, handle->d_ke, handle->stream));
          }
        } else if (fallback_deferred_f32_merge) {
          GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2_merge_two_f32(
              handle->nlocal, half_dt_ftm2v, handle->cluster_nb.d_f_f32,
              handle->pme.d_f_pme_f32, handle->d_f, handle->d_inv_mass, handle->d_v,
              handle->stream));
        } else {
          GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2(
              handle->nlocal, half_dt_ftm2v, handle->d_inv_mass, handle->d_f, handle->d_v,
              handle->stream));
        }
        if (has_cons) handle->apply_velocity_constraints();
        if (use_csvr) {
          if (!fuse_ke) {
            GMD_CUDA_TRY(cudaMemsetAsync(handle->d_ke, 0, sizeof(double), handle->stream));
            GMD_CUDA_TRY(gmd::compiled_loops::launch_kinetic_energy(
                handle->nlocal, gmd::kMvv2e, handle->d_mass, handle->d_v, handle->d_ke,
                handle->stream));
          }
          gmd::compute_csvr_alpha_kernel<<<1, 1, 0, handle->stream>>>(
              handle->d_ke, target_ke, ndof, dt_over_tau, seed,
              handle->d_thermo_rng_step, handle->d_csvr_alpha);
          GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_velocities(
              handle->nlocal, 1.0, handle->d_csvr_alpha, handle->d_v, handle->stream));
        }
      }

      if (need_baro) {
        // Fuse PE + virial + constraint virial + KE tensor (+ skin rebuild flag) into ONE
        // single device-to-host readback and stream synchronization for the barostat step.
        GMD_CUDA_TRY(gmd::compiled_loops::launch_kinetic_tensor6(
            handle->nlocal, gmd::kMvv2e, handle->d_mass, handle->d_v,
            handle->d_thermo_ev13 + 7, handle->stream));
        double* h_baro_ev13 = handle->thermo_ring[0].h_ev13;
        GMD_CUDA_TRY(cudaMemcpyAsync(h_baro_ev13, handle->d_thermo_ev13, 13 * sizeof(double),
                                     cudaMemcpyDeviceToHost, handle->stream));
        const bool check_skin_here =
            (handle->skin > 0.0 && eff_check_every > 1 && !do_rebuild);
        if (check_skin_here) {
          GMD_CUDA_TRY(cudaMemcpyAsync(handle->h_need_rebuild, handle->d_need_rebuild,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, handle->stream));
        }
        GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
        if (need_e) pe = async_host_pe + h_baro_ev13[0];
        for (int c = 0; c < 6; ++c) vir6[c] = async_host_vir6[c] + h_baro_ev13[1 + c];
        double ke6_now[6] = {};
        for (int c = 0; c < 6; ++c) ke6_now[c] = h_baro_ev13[7 + c];
        const bool baro_skin_triggered = check_skin_here && (*handle->h_need_rebuild != 0);

        const double dt_baro_fs = dt_fs * static_cast<double>(baro_every);
        const gmd::CRescaleStep bstep = gmd::compute_crescale_step(
            handle->cell, ke6_now, vir6, *stage, temp_k, dt_baro_fs, tau_p_fs, beta_t, rng);
        handle->sync_arrays_from_cell();
        press_bar = bstep.press_iso_bar;
        for (int c = 0; c < 6; ++c) press6_bar[c] = bstep.press6_bar[c];
        GMD_CUDA_TRY(gmd::compiled_loops::launch_affine_scale_cell(
            handle->nlocal, handle->lo[0], handle->lo[1], handle->lo[2],
            bstep.m00, bstep.m11, bstep.m22, bstep.m01, bstep.m02, bstep.m12,
            bstep.im00, bstep.im11, bstep.im22, bstep.im10, bstep.im20, bstep.im21,
            handle->d_x, handle->d_v, handle->stream));
        if (has_cons) {
          handle->project_initial_positions();
          handle->apply_velocity_constraints();
        }
        handle->grid_dirty = true;

        bool img_grew = false;
        const double cell_delta = handle->compute_cell_shift_delta(img_grew);
        const double max_strain = std::max({
            std::fabs(bstep.m00 - 1.0),
            std::fabs(bstep.m11 - 1.0),
            std::fabs(bstep.m22 - 1.0),
            std::fabs(bstep.m01),
            std::fabs(bstep.m02),
            std::fabs(bstep.m12),
        });
        const double l_max = std::max({handle->cell.lx, handle->cell.ly, handle->cell.lz});
        const double step_affine_max = max_strain * l_max;
        const double eff_hs = std::max(0.0, 0.5 * (handle->skin - cell_delta));
        eff_half_skin_sq = eff_hs * eff_hs;
        handle->upload_step_cell(eff_half_skin_sq);

        if (handle->skin <= 0.0 || bstep.tilt_flipped || img_grew || baro_skin_triggered ||
            cell_delta >= 0.55 * handle->skin || step_affine_max >= 0.25 * handle->skin) {
          force_rebuild_next = true;
        } else {
          // Check asynchronously whether affine coordinate scaling pushed any atom past
          // the tightened effective half-skin and verify on the very next step before forces.
          gmd::check_skin_rebuild_kernel<<<blk_n, 256, 0, handle->stream>>>(
              handle->nlocal, eff_half_skin_sq, handle->d_inv_mass,
              handle->d_x_hold, handle->d_x, handle->d_need_rebuild,
              handle->water_nb.active ? handle->water_nb.d_skip_skin : nullptr);
          check_skin_next = true;
        }
      }

      if (need_traj) {
        dump_traj_frame(prod_step, static_cast<double>(prod_step) * dt_fs, pe);
      }

      if (async_thermo) {
        // Compute kinetic tensor on GPU into d_thermo_ev13[7..12], copy all 13 doubles
        // asynchronously into the next pinned ring slot, and record a lightweight event.
        GMD_CUDA_TRY(gmd::compiled_loops::launch_kinetic_tensor6(
            handle->nlocal, gmd::kMvv2e, handle->d_mass, handle->d_v,
            handle->d_thermo_ev13 + 7, handle->stream));
        drain_thermo_ready();
        if (thermo_head - thermo_tail >= gmd_engine_t::kThermoRingSlots) {
          const auto& oldest = handle->thermo_ring[thermo_tail % gmd_engine_t::kThermoRingSlots];
          GMD_CUDA_TRY(cudaEventSynchronize(oldest.ev));
          consume_thermo_slot(thermo_tail);
          ++thermo_tail;
        }
        auto& sl = handle->thermo_ring[thermo_head % gmd_engine_t::kThermoRingSlots];
        sl.step = step;
        sl.in_prod = in_prod;
        sl.has_virial = need_v;
        sl.vol = handle->cell.volume();
        sl.host_pe_offset = async_host_pe;
        for (int c = 0; c < 6; ++c) sl.host_vir_offset[c] = async_host_vir6[c];
        sl.print_line =
            (verbose && stage->thermo_every > 0 &&
             ((in_prod && (prod_step % stage->thermo_every == 0 || prod_step == stage->steps)) ||
              (!in_prod && step == stage->warmup)));
        GMD_CUDA_TRY(cudaMemcpyAsync(sl.h_ev13, handle->d_thermo_ev13, 13 * sizeof(double),
                                     cudaMemcpyDeviceToHost, handle->stream));
        GMD_CUDA_TRY(cudaEventRecord(sl.ev, handle->stream));
        ++thermo_head;
      } else if (need_thermo) {
        flush_thermo_all();
        double ke6_t[6] = {};
        handle->compute_ke_tensor6_sync(ke6_t);
        const double ke = 0.5 * (ke6_t[0] + ke6_t[1] + ke6_t[2]);
        const double etot = pe + ke;
        const double temp = 2.0 * ke / (static_cast<double>(ndof) * gmd::kBoltzEv);
        last_pe = pe;
        last_ke = ke;
        last_temp = temp;
        if (need_v) {
          const double vol = handle->cell.volume();
          const double conv = gmd::kEvAng3ToBar / vol;
          for (int c = 0; c < 6; ++c) press6_bar[c] = (ke6_t[c] + vir6[c]) * conv;
          press_bar = (press6_bar[0] + press6_bar[1] + press6_bar[2]) / 3.0;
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
      } else if (thermo_tail < thermo_head) {
        drain_thermo_ready();
      }
      maybe_report_md_progress(step, in_prod, prod_step);
    }

    if (stage->dump_forces_path && stage->dump_forces_path[0]) {
      std::vector<double> hf(static_cast<size_t>(handle->nlocal) * 3);
      GMD_CUDA_TRY(cudaMemcpyAsync(hf.data(), handle->d_f, hf.size() * sizeof(double),
                                   cudaMemcpyDeviceToHost, handle->stream));
      GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
      std::ofstream ofs(stage->dump_forces_path);
      ofs << std::setprecision(16);
      for (int32_t i = 0; i < handle->nlocal; ++i) {
        ofs << handle->h_atom_ids[i] << " " << hf[3 * i + 0] << " "
            << hf[3 * i + 1] << " " << hf[3 * i + 2] << "\n";
      }
    }

    GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
    flush_thermo_all();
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

    if (verbose) {
      std::printf(
          "Performance: %.4f ns/day | %.4f ms/step | wall=%.4f s | steps=%lld | rebuilds=%lld | "
          "NVE_drift=%.6f meV/atom\n",
          ns_day, ms_step, wall_s, static_cast<long long>(stage->steps),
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
    res.final_volume_ang3 = handle->cell.volume();
    res.nve_drift_mev_per_atom = drift_mev;
    for (int c = 0; c < 6; ++c) {
      res.virial6_ev[c] = vir6[c];
      res.final_press6_bar[c] = press6_bar[c];
    }
    for (int a = 0; a < 3; ++a) {
      res.final_box_ang[a] = handle->box[a];
      res.final_tilt_ang[a] = handle->tilt[a];
    }
    if (out_result) *out_result = res;
    return 0;
#else
    throw std::runtime_error(kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_run_toml_file(const char* toml_path, int32_t verbose) {
  return gmd_run_toml_file_dist(toml_path, nullptr, verbose);
}

int32_t gmd_run_toml_file_dist(const char* toml_path, gmd_comm_handle_t ext_comm, int32_t verbose) {
  if (!toml_path || !toml_path[0]) {
    g_last_global_error = "Empty TOML config path";
    return 1;
  }
  try {
    const std::string tpath(toml_path);
    std::string base_dir;
    auto slash = tpath.find_last_of("/\\");
    if (slash != std::string::npos) base_dir = tpath.substr(0, slash);

    gmd::TomlDocument doc = gmd::parse_toml_file(tpath);
    const auto& sys_tbl = doc.tables["system"];
    const auto& pot_tbl = doc.tables["potential"];

    auto get_str = [&](const gmd::TomlTable& tb, std::initializer_list<const char*> keys,
                       const std::string& def = "") {
      for (const char* k : keys) {
        auto it = tb.find(k);
        if (it != tb.end() && it->second.kind == gmd::TomlValue::kString) return it->second.s;
      }
      return def;
    };

    std::string struct_file = get_str(sys_tbl, {"file", "structure", "data", "coordinates"});
    if (struct_file.empty()) {
      throw std::runtime_error("[system] in " + tpath + " must specify `file` or `structure`");
    }
    struct_file = resolve_rel_path(base_dir, struct_file);
    std::string topo_file = resolve_rel_path(base_dir, get_str(sys_tbl, {"topology", "top", "prmtop"}));
    std::string fmt_hint = get_str(sys_tbl, {"format"});

    std::vector<std::string> elems;
    if (auto it = sys_tbl.find("elements"); it != sys_tbl.end() &&
                                            it->second.kind == gmd::TomlValue::kArray) {
      for (const auto& v : it->second.arr) elems.push_back(v.as_string());
    }

    gmd::SystemData sdata = gmd::load_system_auto(struct_file, topo_file, elems, fmt_hint);
    if (auto it = sys_tbl.find("pbc"); it != sys_tbl.end()) {
      if (it->second.kind == gmd::TomlValue::kBool) {
        sdata.pbc[0] = sdata.pbc[1] = sdata.pbc[2] = it->second.b ? 1 : 0;
      } else if (it->second.kind == gmd::TomlValue::kArray && it->second.arr.size() == 3) {
        for (int a = 0; a < 3; ++a) sdata.pbc[a] = it->second.arr[a].as_bool(true) ? 1 : 0;
      }
    }
    if (auto it = sys_tbl.find("box");
        it != sys_tbl.end() && it->second.kind == gmd::TomlValue::kArray) {
      if (it->second.arr.size() == 3) {
        for (int a = 0; a < 3; ++a) sdata.box[a] = it->second.arr[a].as_float(sdata.box[a]);
      } else if (it->second.arr.size() == 6) {
        for (int a = 0; a < 3; ++a) sdata.box[a] = it->second.arr[a].as_float(sdata.box[a]);
        for (int a = 0; a < 3; ++a) sdata.tilt[a] = it->second.arr[3 + a].as_float(0.0);
      }
    }
    if (auto it = sys_tbl.find("tilt");
        it != sys_tbl.end() && it->second.kind == gmd::TomlValue::kArray &&
        it->second.arr.size() == 3) {
      for (int a = 0; a < 3; ++a) sdata.tilt[a] = it->second.arr[a].as_float(0.0);
    }
    if (auto it = sys_tbl.find("cell");
        it != sys_tbl.end() && it->second.kind == gmd::TomlValue::kArray &&
        it->second.arr.size() == 3) {
      double lat[3][3] = {};
      bool ok = true;
      for (int r = 0; r < 3; ++r) {
        if (it->second.arr[r].kind != gmd::TomlValue::kArray ||
            it->second.arr[r].arr.size() != 3) {
          ok = false;
          break;
        }
        for (int c = 0; c < 3; ++c) lat[r][c] = it->second.arr[r].arr[c].as_float(0.0);
      }
      if (ok) {
        double rot[3][3] = {};
        if (gmd::canonicalize_lattice_rows(lat, sdata.box, sdata.tilt, rot)) {
          auto apply_r = [&](double v[3]) {
            const double x0 = v[0], y0 = v[1], z0 = v[2];
            v[0] = rot[0][0] * x0 + rot[0][1] * y0 + rot[0][2] * z0;
            v[1] = rot[1][0] * x0 + rot[1][1] * y0 + rot[1][2] * z0;
            v[2] = rot[2][0] * x0 + rot[2][1] * y0 + rot[2][2] * z0;
          };
          apply_r(sdata.lo);
          for (int32_t i = 0; i < sdata.n_atoms; ++i) {
            apply_r(&sdata.positions[3 * i]);
            if (!sdata.velocities.empty()) apply_r(&sdata.velocities[3 * i]);
          }
        }
      }
    }

    // Build potential descriptor.
    std::vector<std::string> so_paths;
    std::string single_so = get_str(pot_tbl, {"bundle", "model", "so"});
    if (!single_so.empty()) so_paths.push_back(resolve_rel_path(base_dir, single_so));
    if (auto it = pot_tbl.find("models");
        it != pot_tbl.end() && it->second.kind == gmd::TomlValue::kArray) {
      for (const auto& v : it->second.arr) {
        if (!v.s.empty()) so_paths.push_back(resolve_rel_path(base_dir, v.s));
      }
    }
    std::string wpath = resolve_rel_path(base_dir, get_str(pot_tbl, {"weights"}));
    std::vector<gmd_model_bundle_t> c_models(so_paths.size());
    for (size_t m = 0; m < so_paths.size(); ++m) {
      c_models[m].so_path = so_paths[m].c_str();
      c_models[m].weights_path = (m == 0 && !wpath.empty()) ? wpath.c_str() : nullptr;
    }

    if (auto it = pot_tbl.find("nb_rcut"); it != pot_tbl.end()) {
      sdata.nb_rcut_ang = it->second.as_float(sdata.nb_rcut_ang);
    }
    if (auto it = pot_tbl.find("coul_alpha"); it != pot_tbl.end()) {
      sdata.coul_alpha = it->second.as_float(sdata.coul_alpha);
    }
    if (auto it = pot_tbl.find("nonbonded"); it != pot_tbl.end()) {
      sdata.enable_nonbonded = it->second.as_bool(sdata.enable_nonbonded);
    }
    const std::string cons_mode = get_str(pot_tbl, {"constraints", "constraint"}, "");
    if (!cons_mode.empty()) {
      gmd::apply_topology_constraints(sdata, cons_mode);
    }

    std::vector<const char*> sp_ptrs(sdata.species_names.size());
    for (size_t s = 0; s < sdata.species_names.size(); ++s) {
      sp_ptrs[s] = sdata.species_names[s].c_str();
    }
    gmd_system_desc_t c_sys{};
    c_sys.n_atoms = sdata.n_atoms;
    c_sys.n_species = static_cast<int32_t>(sp_ptrs.size());
    c_sys.species_names = sp_ptrs.data();
    c_sys.atom_species = sdata.atom_species.data();
    c_sys.masses = sdata.masses.data();
    c_sys.positions = sdata.positions.data();
    c_sys.velocities = sdata.velocities.empty() ? nullptr : sdata.velocities.data();
    c_sys.atom_ids = sdata.atom_ids.data();
    for (int a = 0; a < 3; ++a) {
      c_sys.lo[a] = sdata.lo[a];
      c_sys.box[a] = sdata.box[a];
      c_sys.tilt[a] = sdata.tilt[a];
      c_sys.pbc[a] = sdata.pbc[a];
    }

    gmd_topology_desc_t c_topo{};
    if (sdata.has_topology) {
      c_topo.n_bonds = static_cast<int32_t>(sdata.bond_atoms.size() / 2);
      c_topo.bond_atoms = sdata.bond_atoms.data();
      c_topo.bond_params = sdata.bond_params.data();
      c_topo.n_angles = static_cast<int32_t>(sdata.angle_atoms.size() / 3);
      c_topo.angle_atoms = sdata.angle_atoms.data();
      c_topo.angle_params = sdata.angle_params.data();
      c_topo.n_dihedrals = static_cast<int32_t>(sdata.dihedral_atoms.size() / 4);
      c_topo.dihedral_atoms = sdata.dihedral_atoms.data();
      c_topo.dihedral_params = sdata.dihedral_params.data();
      c_topo.enable_nonbonded = sdata.enable_nonbonded ? 1 : 0;
      c_topo.nb_rcut_ang = sdata.nb_rcut_ang;
      c_topo.coul_alpha = sdata.coul_alpha;
      c_topo.comb_rule = sdata.comb_rule;
      c_topo.charges = sdata.charges.empty() ? nullptr : sdata.charges.data();
      c_topo.sigma = sdata.sigma.empty() ? nullptr : sdata.sigma.data();
      c_topo.epsilon = sdata.epsilon.empty() ? nullptr : sdata.epsilon.data();
      c_topo.n_exclusions = static_cast<int32_t>(sdata.excl_pairs.size() / 2);
      c_topo.excl_pairs = sdata.excl_pairs.data();
      c_topo.n_pairs14 = static_cast<int32_t>(sdata.pairs14_atoms.size() / 2);
      c_topo.pairs14_atoms = sdata.pairs14_atoms.data();
      c_topo.pairs14_scales = sdata.pairs14_scales.data();
      std::string cm = gmd::fmt_detail::to_lower(get_str(pot_tbl, {"coul_method", "coulomb"}, "dsf"));
      c_topo.coul_method = (cm == "pme" || cm == "ewald") ? GMD_COUL_PME : GMD_COUL_DSF;
      if (auto it = pot_tbl.find("pme_grid_spacing"); it != pot_tbl.end()) {
        c_topo.pme_grid_spacing = it->second.as_float(1.0);
      }
      if (auto it = pot_tbl.find("disp_lrc"); it != pot_tbl.end()) {
        c_topo.disp_lrc = it->second.as_bool(false) ? 1 : 0;
      }
      const std::string ljf = gmd::fmt_detail::to_lower(get_str(pot_tbl, {"lj_form"}, "12-6"));
      c_topo.lj_form = (ljf == "9-6" || ljf == "9_6" || ljf == "class2") ? GMD_LJ_9_6 : GMD_LJ_12_6;
      const std::string crule = gmd::fmt_detail::to_lower(get_str(pot_tbl, {"comb_rule"}, ""));
      if (crule == "sixthpower" || crule == "sixth-power" || crule == "class2") {
        c_topo.comb_rule = GMD_COMB_RULE_SIXTHPOWER;
      } else if (crule == "geometric") {
        c_topo.comb_rule = GMD_COMB_RULE_GEOMETRIC;
      }
      c_topo.n_urey_bradley = static_cast<int32_t>(sdata.ub_atoms.size() / 2);
      c_topo.ub_atoms = sdata.ub_atoms.empty() ? nullptr : sdata.ub_atoms.data();
      c_topo.ub_params = sdata.ub_params.empty() ? nullptr : sdata.ub_params.data();
      c_topo.n_impropers = static_cast<int32_t>(sdata.improper_atoms.size() / 4);
      c_topo.improper_atoms = sdata.improper_atoms.empty() ? nullptr : sdata.improper_atoms.data();
      c_topo.improper_params =
          sdata.improper_params.empty() ? nullptr : sdata.improper_params.data();
      c_topo.n_cmaps = static_cast<int32_t>(sdata.cmap_atoms.size() / 9);
      c_topo.n_cmap_tables = sdata.n_cmap_tables;
      c_topo.cmap_grid_dim = sdata.cmap_grid_dim;
      c_topo.cmap_atoms = sdata.cmap_atoms.empty() ? nullptr : sdata.cmap_atoms.data();
      c_topo.cmap_tables = sdata.cmap_tables.empty() ? nullptr : sdata.cmap_tables.data();
      c_topo.n_lj_types = sdata.n_lj_types;
      c_topo.atom_lj_types = sdata.atom_lj_types.empty() ? nullptr : sdata.atom_lj_types.data();
      c_topo.lj_sigma_table = sdata.lj_sigma_table.empty() ? nullptr : sdata.lj_sigma_table.data();
      c_topo.lj_epsilon_table =
          sdata.lj_epsilon_table.empty() ? nullptr : sdata.lj_epsilon_table.data();
      c_topo.n_settle = static_cast<int32_t>(sdata.settle_atoms.size() / 3);
      c_topo.settle_atoms = sdata.settle_atoms.empty() ? nullptr : sdata.settle_atoms.data();
      c_topo.settle_params = sdata.settle_params.empty() ? nullptr : sdata.settle_params.data();
      c_topo.n_constraints = static_cast<int32_t>(sdata.constraint_dists.size());
      c_topo.constraint_atoms =
          sdata.constraint_atoms.empty() ? nullptr : sdata.constraint_atoms.data();
      c_topo.constraint_dists =
          sdata.constraint_dists.empty() ? nullptr : sdata.constraint_dists.data();
    }

    gmd_potential_desc_t c_pot{};
    c_pot.n_models = static_cast<int32_t>(c_models.size());
    c_pot.models = c_models.empty() ? nullptr : c_models.data();
    c_pot.topology = sdata.has_topology ? &c_topo : nullptr;
    c_pot.skin_ang = 1.0;
    if (auto it = pot_tbl.find("skin"); it != pot_tbl.end()) {
      c_pot.skin_ang = it->second.as_float(1.0);
    }

    const auto& exec_tbl = doc.tables["execution"];
    std::string dev_backend = get_str(exec_tbl, {"device", "backend"},
                                      get_str(sys_tbl, {"device", "backend"}, "auto"));
    int32_t num_threads = 0;
    if (auto it = exec_tbl.find("threads"); it != exec_tbl.end()) {
      num_threads = static_cast<int32_t>(it->second.as_int(0));
    } else if (auto it2 = sys_tbl.find("threads"); it2 != sys_tbl.end()) {
      num_threads = static_cast<int32_t>(it2->second.as_int(0));
    }
    std::vector<int32_t> gpu_ids;
    if (auto it = exec_tbl.find("gpus");
        it != exec_tbl.end() && it->second.kind == gmd::TomlValue::kArray) {
      for (const auto& v : it->second.arr) gpu_ids.push_back(static_cast<int32_t>(v.as_int(0)));
    }

    // Optional `[distributed]` / `[execution]` multi-node settings
    const auto& dist_tbl = doc.tables["distributed"];
    std::string dist_mode =
        get_str(dist_tbl, {"backend", "mode"}, get_str(exec_tbl, {"distributed"}, "auto"));
    int32_t dd_grid[3] = {0, 0, 0};
    if (auto it = dist_tbl.find("grid");
        it != dist_tbl.end() && it->second.kind == gmd::TomlValue::kArray &&
        it->second.arr.size() == 3) {
      for (int k = 0; k < 3; ++k) dd_grid[k] = static_cast<int32_t>(it->second.arr[k].as_int(0));
    } else if (auto it2 = exec_tbl.find("grid");
               it2 != exec_tbl.end() && it2->second.kind == gmd::TomlValue::kArray &&
               it2->second.arr.size() == 3) {
      for (int k = 0; k < 3; ++k) dd_grid[k] = static_cast<int32_t>(it2->second.arr[k].as_int(0));
    }
    int32_t halo_layers = 1;
    if (auto it = dist_tbl.find("halo_layers"); it != dist_tbl.end()) {
      halo_layers = static_cast<int32_t>(it->second.as_int(1));
    } else if (auto it2 = exec_tbl.find("halo_layers"); it2 != exec_tbl.end()) {
      halo_layers = static_cast<int32_t>(it2->second.as_int(1));
    }

    gmd_comm_handle_t owned_comm = nullptr;
    gmd_comm_handle_t active_comm = ext_comm;
    if (!active_comm) {
      gmd_comm_desc_t cd{};
      cd.backend = dist_mode.c_str();
      cd.rank = -1;
      cd.world_size = 0;
      cd.local_rank = -1;
      if (gmd_comm_create(&cd, &owned_comm) != 0) {
        throw std::runtime_error(gmd_comm_last_error(nullptr));
      }
      active_comm = owned_comm;
    }
    std::unique_ptr<gmd_comm_t, void (*)(gmd_comm_handle_t)> comm_guard(owned_comm,
                                                                        gmd_comm_destroy);
    const int32_t comm_size = gmd_comm_size(active_comm);
    const int32_t comm_rank = gmd_comm_rank(active_comm);
    if (comm_rank != 0) verbose = 0;

    bool has_non_pimd_stage = false;
    for (const auto& st_chk : doc.table_arrays["stage"]) {
      const std::string el =
          gmd::fmt_detail::to_lower(get_str(st_chk, {"ensemble", "mode"}, "nve"));
      if (el != "pimd" && el != "rpmd" && el != "trpmd" && el != "cmd") {
        has_non_pimd_stage = true;
        break;
      }
    }

    gmd_exec_options_t ex_opts{};
    ex_opts.backend = dev_backend.c_str();
    ex_opts.num_threads = num_threads;
    ex_opts.device_id =
        gpu_ids.empty() ? (comm_size > 1 ? gmd_comm_local_rank(active_comm) : 0)
                        : gpu_ids[gmd_comm_local_rank(active_comm) % gpu_ids.size()];

    gmd_engine_handle_t eng = nullptr;
    gmd_dd_engine_handle_t dd_eng = nullptr;
    gmd_dist_dd_handle_t dist_dd_eng = nullptr;
    if ((comm_size > 1 || dd_grid[0] > 0) && has_non_pimd_stage) {
      gmd_dist_dd_desc_t ddd{};
      ddd.backend = dev_backend.c_str();
      ddd.device_id =
          gpu_ids.empty() ? -1 : gpu_ids[gmd_comm_local_rank(active_comm) % gpu_ids.size()];
      ddd.num_threads = num_threads;
      ddd.grid[0] = dd_grid[0];
      ddd.grid[1] = dd_grid[1];
      ddd.grid[2] = dd_grid[2];
      ddd.halo_layers = halo_layers;
      if (gmd_dist_dd_create(&c_sys, &c_pot, active_comm, &ddd, &dist_dd_eng) != 0) {
        throw std::runtime_error(gmd_dist_dd_last_error(nullptr));
      }
    } else if (gpu_ids.size() >= 2 && comm_size <= 1) {
      if (gmd_dd_engine_create(&c_sys, &c_pot, static_cast<int32_t>(gpu_ids.size()),
                               gpu_ids.data(), &dd_eng) != 0) {
        throw std::runtime_error(gmd_dd_engine_last_error(nullptr));
      }
    } else if (has_non_pimd_stage) {
      if (gmd_engine_create_ex(&c_sys, &c_pot, &ex_opts, &eng) != 0) {
        throw std::runtime_error(gmd_engine_last_error(nullptr));
      }
    }
    std::unique_ptr<gmd_engine_t, void (*)(gmd_engine_handle_t)> guard(eng, gmd_engine_destroy);
    std::unique_ptr<gmd_dd_engine_t, void (*)(gmd_dd_engine_handle_t)> dd_guard(
        dd_eng, gmd_dd_engine_destroy);
    std::unique_ptr<gmd_dist_dd_t, void (*)(gmd_dist_dd_handle_t)> dist_dd_guard(
        dist_dd_eng, gmd_dist_dd_destroy);

    const auto& stages = doc.table_arrays["stage"];
    if (stages.empty()) {
      throw std::runtime_error("TOML config " + tpath + " contains no [[stage]] blocks");
    }

    bool first_md_stage = true;
    for (size_t idx = 0; idx < stages.size(); ++idx) {
      const auto& st = stages[idx];
      auto get_num = [&](std::initializer_list<const char*> keys, double def) {
        for (const char* k : keys) {
          auto it = st.find(k);
          if (it != st.end()) return it->second.as_float(def);
        }
        return def;
      };
      auto get_i64 = [&](std::initializer_list<const char*> keys, int64_t def) {
        for (const char* k : keys) {
          auto it = st.find(k);
          if (it != st.end()) return it->second.as_int(def);
        }
        return def;
      };

      std::string name = get_str(st, {"name"}, "stage_" + std::to_string(idx + 1));
      std::string ens = get_str(st, {"ensemble", "mode"}, "nve");
      std::string traj_file = get_str(st, {"traj", "traj_file"});
      int64_t traj_every = get_i64({"traj_every"}, 0);
      if (auto it = st.find("dump");
          it != st.end() && it->second.kind == gmd::TomlValue::kInlineTable) {
        auto fit = it->second.tbl.find("file");
        if (fit != it->second.tbl.end()) traj_file = fit->second.as_string();
        auto eit = it->second.tbl.find("every");
        if (eit != it->second.tbl.end()) traj_every = eit->second.as_int(100);
      }
      if (!traj_file.empty()) {
        traj_file = resolve_rel_path(base_dir, traj_file);
        if (traj_every <= 0) traj_every = 100;
      }
      std::string dump_f = resolve_rel_path(base_dir, get_str(st, {"dump_forces"}));

      gmd_stage_desc_t sd{};
      sd.name = name.c_str();
      sd.ensemble = ens.c_str();
      sd.steps = get_i64({"steps"}, 100);
      sd.warmup = get_i64({"warmup"}, 0);
      sd.dt_fs = get_num({"dt_fs", "dt"}, 0.5);
      sd.temp_k = get_num({"temp", "temp_k"}, 300.0);
      sd.tau_fs = get_num({"tau_fs", "tau"}, 100.0);

      // Default velocity initialization: first MD stage draws Maxwell-Boltzmann at temp_k
      // if input file had no velocities; subsequent stages preserve live GPU velocities!
      double default_init_t = -1.0;
      const std::string ens_low_min = gmd::fmt_detail::to_lower(ens);
      const bool is_min = (ens_low_min == "minimize" || ens_low_min == "min" ||
                           ens_low_min == "fire" || ens_low_min == "cg" ||
                           ens_low_min == "lbfgs" || ens_low_min == "l-bfgs" ||
                           ens_low_min == "minimize_cg" || ens_low_min == "minimize_lbfgs");
      if (!is_min && first_md_stage) {
        if (sdata.velocities.empty()) default_init_t = sd.temp_k;
        first_md_stage = false;
      }
      sd.init_temp_k = get_num({"init_temp", "init_temp_k"}, default_init_t);
      if (auto it = st.find("zero_vel"); it != st.end() && it->second.as_bool(false)) {
        sd.init_temp_k = 0.0;
      }
      sd.press_bar = get_num({"press_bar", "pressure"}, is_min ? 0.0 : 1.0);
      sd.barostat_mode = GMD_BARO_ISOTROPIC;
      {
        const std::string bmode =
            gmd::fmt_detail::to_lower(get_str(st, {"barostat_mode", "coupling"}, "isotropic"));
        if (bmode == "semiisotropic" || bmode == "semi-isotropic" || bmode == "semi") {
          sd.barostat_mode = GMD_BARO_SEMIISOTROPIC;
        } else if (bmode == "anisotropic" || bmode == "aniso") {
          sd.barostat_mode = GMD_BARO_ANISOTROPIC;
        } else if (bmode == "triclinic" || bmode == "tri") {
          sd.barostat_mode = GMD_BARO_TRICLINIC;
        }
      }
      for (const char* pk : {"pressure", "press_bar"}) {
        auto it = st.find(pk);
        if (it != st.end() && it->second.kind == gmd::TomlValue::kArray) {
          const auto& arr = it->second.arr;
          sd.has_press_tensor = 1;
          if (arr.size() == 2) {
            const double pxy = arr[0].as_float(1.0), pz = arr[1].as_float(1.0);
            sd.press_target6_bar[0] = pxy;
            sd.press_target6_bar[1] = pxy;
            sd.press_target6_bar[2] = pz;
            sd.press_bar = (2.0 * pxy + pz) / 3.0;
          } else if (arr.size() == 3) {
            for (int a = 0; a < 3; ++a) sd.press_target6_bar[a] = arr[a].as_float(1.0);
            sd.press_bar =
                (sd.press_target6_bar[0] + sd.press_target6_bar[1] + sd.press_target6_bar[2]) / 3.0;
          } else if (arr.size() == 6) {
            for (int a = 0; a < 6; ++a) sd.press_target6_bar[a] = arr[a].as_float(0.0);
            sd.press_bar =
                (sd.press_target6_bar[0] + sd.press_target6_bar[1] + sd.press_target6_bar[2]) / 3.0;
          }
          break;
        }
      }
      // Surface tension in TOML is specified in mN/m (1 mN/m = 100 bar*Angstrom).
      sd.surface_tension_bar_ang = get_num({"surface_tension"}, 0.0) * 100.0;
      sd.tau_p_fs = get_num({"tau_p_fs", "tau_p"}, 1000.0);
      sd.compressibility_bar_inv = get_num({"compressibility"}, 4.5e-5);
      sd.fmax_ev_ang = get_num({"fmax", "fmax_ev_ang"}, 0.05);
      sd.max_step_ang = get_num({"max_step"}, 0.10);
      const std::string min_style_s = get_str(st, {"min_style", "method"}, "");
      sd.min_style = min_style_s.empty() ? nullptr : min_style_s.c_str();
      sd.pmax_bar = get_num({"pmax_bar", "pmax"}, 1.0);
      sd.lbfgs_memory = static_cast<int32_t>(get_i64({"lbfgs_memory", "memory"}, 10));
      sd.relax_cell_couple = 0;
      if (auto it = st.find("relax_cell"); it != st.end()) {
        if (it->second.kind == gmd::TomlValue::kBool) {
          if (it->second.as_bool(false)) {
            sd.relax_cell_mask[0] = sd.relax_cell_mask[1] = sd.relax_cell_mask[2] = 1;
            sd.relax_cell_couple = 1;
          }
        } else if (it->second.kind == gmd::TomlValue::kString) {
          const std::string rc = gmd::fmt_detail::to_lower(it->second.as_string(""));
          if (rc.empty() || rc == "none" || rc == "false" || rc == "fixed") {
            // Fixed cell
          } else if (rc == "iso" || rc == "isotropic") {
            sd.relax_cell_mask[0] = sd.relax_cell_mask[1] = sd.relax_cell_mask[2] = 1;
            sd.relax_cell_couple = 1;
          } else if (rc == "aniso" || rc == "anisotropic") {
            sd.relax_cell_mask[0] = sd.relax_cell_mask[1] = sd.relax_cell_mask[2] = 1;
          } else if (rc == "xy") {
            sd.relax_cell_mask[0] = sd.relax_cell_mask[1] = 1;
            sd.relax_cell_couple = 2;
          } else if (rc == "z" || rc == "1d") {
            sd.relax_cell_mask[2] = 1;
          } else if (rc == "triclinic" || rc == "full") {
            for (int c = 0; c < 6; ++c) sd.relax_cell_mask[c] = 1;
          } else {
            throw std::runtime_error("Unknown TOML relax_cell preset '" + rc +
                                     "' (expected false, true, 'iso', 'aniso', 'xy', 'z', "
                                     "'triclinic', or a 3-/6-bool array)");
          }
        } else if (it->second.kind == gmd::TomlValue::kArray) {
          const auto& arr = it->second.arr;
          if (arr.size() != 3 && arr.size() != 6) {
            throw std::runtime_error("TOML relax_cell array must have length 3 or 6, got " +
                                     std::to_string(arr.size()));
          }
          for (size_t c = 0; c < arr.size(); ++c) {
            sd.relax_cell_mask[c] = arr[c].as_bool(false) ? 1 : 0;
          }
        } else {
          throw std::runtime_error("TOML relax_cell must be a bool, string preset, or 3-/6-bool array");
        }
      }
      {
        const std::string rc_c =
            gmd::fmt_detail::to_lower(get_str(st, {"relax_cell_couple", "couple"}, ""));
        if (rc_c == "iso" || rc_c == "isotropic") sd.relax_cell_couple = 1;
        else if (rc_c == "xy") sd.relax_cell_couple = 2;
        else if (rc_c == "aniso" || rc_c == "anisotropic" || rc_c == "none") sd.relax_cell_couple = 0;
        else if (!rc_c.empty()) {
          throw std::runtime_error("Unknown TOML relax_cell_couple '" + rc_c +
                                   "' (expected 'none', 'aniso', 'iso', or 'xy')");
        }
      }
      sd.seed = static_cast<uint64_t>(get_i64({"seed"}, 12345));
      sd.thermo_every = get_i64({"thermo_every", "thermo"}, 10);
      sd.check_every = get_i64({"check_every"}, 5);
      sd.compute_virial = 0;
      if (auto it = st.find("virial"); it != st.end() && it->second.as_bool(false)) {
        sd.compute_virial = 1;
      }
      sd.traj_path = traj_file.empty() ? nullptr : traj_file.c_str();
      sd.traj_every = traj_every;
      sd.traj_append = 0;
      sd.dump_forces_path = dump_f.empty() ? nullptr : dump_f.c_str();
      sd.verbose = verbose;
      sd.progress_every_steps = get_i64({"progress_every_steps", "progress_every"}, 0);

      if (gmd::fmt_detail::to_lower(ens) == "thermal_nemd" ||
          gmd::fmt_detail::to_lower(ens) == "nemd") {
        gmd_nemd_desc_t nd{};
        std::string ax_s = gmd::fmt_detail::to_lower(get_str(st, {"axis"}, "z"));
        nd.axis = (ax_s == "x") ? 0 : ((ax_s == "y") ? 1 : 2);
        std::string gm_s = gmd::fmt_detail::to_lower(get_str(st, {"geometry"}, "symmetric_periodic"));
        nd.geometry = (gm_s == "fixed_ends" || gm_s == "fixed")
                          ? GMD_NEMD_FIXED_ENDS
                          : GMD_NEMD_SYMMETRIC_PERIODIC;
        nd.dynamic_slabs = 0;
        if (auto it = st.find("dynamic_slabs"); it != st.end() && it->second.as_bool(false)) {
          nd.dynamic_slabs = 1;
        }
        nd.n_bins = static_cast<int32_t>(get_i64({"n_bins", "bins"}, 20));
        nd.bath_width_frac = get_num({"bath_width_frac", "bath_width"}, 0.10);
        nd.fix_width_frac = get_num({"fix_width_frac", "fix_width"}, 0.05);
        nd.temp_hot_k = get_num({"temp_hot", "temp_hot_k"}, 330.0);
        nd.temp_cold_k = get_num({"temp_cold", "temp_cold_k"}, 270.0);
        nd.tau_fs = get_num({"tau_fs", "tau"}, 50.0);
        nd.dt_fs = get_num({"dt_fs", "dt"}, 0.5);
        nd.warmup_steps = get_i64({"warmup", "warmup_steps"}, 0);
        nd.production_steps = get_i64({"steps", "production_steps"}, 1000);
        nd.sample_every = get_i64({"sample_every"}, 10);
        nd.check_every = get_i64({"check_every"}, 5);
        nd.seed = static_cast<uint64_t>(get_i64({"seed"}, 12345));
        nd.verbose = verbose;
        nd.progress_every_steps = get_i64({"progress_every_steps", "progress_every"}, 0);
        first_md_stage = false;

        std::vector<double> b_z(nd.n_bins), b_t(nd.n_bins), b_c(nd.n_bins);
        gmd_nemd_result_t nr{};
        if (gmd_engine_run_nemd(eng, &nd, b_z.data(), b_t.data(), b_c.data(),
                                nullptr, nullptr, nullptr, 0, &nr) != 0) {
          throw std::runtime_error(gmd_engine_last_error(eng));
        }
        continue;
      }

      const std::string ens_low = gmd::fmt_detail::to_lower(ens);
      if (ens_low == "pimd" || ens_low == "rpmd" || ens_low == "trpmd" || ens_low == "cmd") {
        // Sync latest positions from active engine into c_sys before starting ring-polymer stage
        std::vector<double> cur_xyz(static_cast<size_t>(sdata.n_atoms) * 3);
        if (dist_dd_eng) gmd_dist_dd_get_positions(dist_dd_eng, cur_xyz.data());
        else if (dd_eng) gmd_dd_engine_get_positions(dd_eng, cur_xyz.data());
        else if (eng) gmd_engine_get_positions(eng, cur_xyz.data());
        else std::memcpy(cur_xyz.data(), sdata.positions.data(), cur_xyz.size() * sizeof(double));
        c_sys.positions = cur_xyz.data();

        gmd_pimd_desc_t pd{};
        pd.n_beads = static_cast<int32_t>(get_i64({"n_beads", "beads"}, 16));
        pd.mode = (ens_low == "rpmd")
                      ? GMD_PIMD_RPMD
                      : ((ens_low == "trpmd")
                             ? GMD_PIMD_TRPMD
                             : ((ens_low == "cmd") ? GMD_PIMD_CMD : GMD_PIMD_THERMOSTATTED));
        pd.temp_k = sd.temp_k;
        pd.dt_fs = sd.dt_fs;
        pd.tau_centroid_fs = sd.tau_fs;
        pd.cmd_adiabatic_gamma = get_num({"cmd_gamma"}, 4.0);
        pd.pile_global_centroid = 1;
        pd.backend = dev_backend.c_str();
        pd.n_devices = static_cast<int32_t>(gpu_ids.size());
        pd.device_ids = gpu_ids.empty() ? nullptr : gpu_ids.data();
        pd.threads_per_bead = std::max(1, num_threads);
        pd.seed = sd.seed;

        gmd_pimd_handle_t pimd_h = nullptr;
        if (gmd_pimd_create_dist(&c_sys, &c_pot, &pd, (comm_size > 1 ? active_comm : nullptr),
                                 &pimd_h) != 0) {
          throw std::runtime_error(gmd_pimd_last_error(nullptr));
        }
        std::unique_ptr<gmd_pimd_t, void (*)(gmd_pimd_handle_t)> pimd_guard(
            pimd_h, gmd_pimd_destroy);
        gmd_pimd_result_t pr{};
        if (gmd_pimd_run(pimd_h, sd.warmup, sd.steps, std::max<int64_t>(1, sd.thermo_every),
                         sd.traj_path, sd.traj_every, nullptr, nullptr, nullptr,
                         nullptr, nullptr, nullptr, 0, verbose, &pr) != 0) {
          throw std::runtime_error(gmd_pimd_last_error(pimd_h));
        }
        gmd_pimd_get_centroid_positions(pimd_h, cur_xyz.data());
        if (dist_dd_eng) gmd_dist_dd_set_positions(dist_dd_eng, cur_xyz.data());
        else if (dd_eng) gmd_dd_engine_set_positions(dd_eng, cur_xyz.data());
        else if (eng) gmd_engine_set_positions(eng, cur_xyz.data());
        first_md_stage = false;
        continue;
      }

      gmd_stage_result_t sr{};
      if (dist_dd_eng) {
        if (gmd_dist_dd_run_stage(dist_dd_eng, &sd, &sr) != 0) {
          throw std::runtime_error(gmd_dist_dd_last_error(dist_dd_eng));
        }
      } else if (dd_eng) {
        if (gmd_dd_engine_run_stage(dd_eng, &sd, &sr) != 0) {
          throw std::runtime_error(gmd_dd_engine_last_error(dd_eng));
        }
      } else {
        if (gmd_engine_run_stage(eng, &sd, &sr) != 0) {
          throw std::runtime_error(gmd_engine_last_error(eng));
        }
      }
    }
    return 0;
  } catch (const std::exception& ex) {
    g_last_global_error = ex.what();
    if (verbose) std::fprintf(stderr, "[gmd] Error: %s\n", ex.what());
    return 1;
  }
}

int32_t gmd_engine_run_nemd(gmd_engine_handle_t handle,
                            const gmd_nemd_desc_t* desc,
                            double* out_bin_centers_ang,
                            double* out_bin_temp_k,
                            double* out_bin_counts,
                            double* out_flux_times_ps,
                            double* out_e_hot_ev,
                            double* out_e_cold_ev,
                            int64_t max_samples,
                            gmd_nemd_result_t* out_result) {
  if (!handle || !desc || !out_bin_centers_ang || !out_bin_temp_k || !out_bin_counts) return 1;
#ifdef GMD_HAS_CUDA
  try {
    GMD_CUDA_TRY(cudaSetDevice(handle->device_id));
    const int32_t ax = std::clamp(desc->axis, 0, 2);
    const int32_t geom = (desc->geometry == GMD_NEMD_FIXED_ENDS)
                             ? GMD_NEMD_FIXED_ENDS
                             : GMD_NEMD_SYMMETRIC_PERIODIC;
    const int32_t n_bins = std::max<int32_t>(4, desc->n_bins);
    const double bath_w = (desc->bath_width_frac > 0.0) ? desc->bath_width_frac : 0.10;
    const double fix_w = (geom == GMD_NEMD_FIXED_ENDS && desc->fix_width_frac > 0.0)
                             ? desc->fix_width_frac
                             : 0.0;
    const double dt_fs = (desc->dt_fs > 0.0) ? desc->dt_fs : 0.5;
    const double dt_ps = dt_fs * 1e-3;
    const double tau_fs = (desc->tau_fs > 0.0) ? desc->tau_fs : 50.0;
    const int64_t sample_every = std::max<int64_t>(1, desc->sample_every);
    const int64_t check_every = std::max<int64_t>(1, desc->check_every > 0 ? desc->check_every : 5);
    const uint64_t seed = (desc->seed != 0) ? desc->seed : 12345ULL;

    // Assign initial static slab roles & snapshot reference positions on host.
    std::vector<double> h_x0(static_cast<size_t>(handle->nlocal) * 3);
    GMD_CUDA_TRY(cudaMemcpy(h_x0.data(), handle->d_x, h_x0.size() * sizeof(double),
                            cudaMemcpyDeviceToHost));
    std::vector<int32_t> h_role(handle->nlocal, 0);
    std::vector<double> h_inv_m_nemd(handle->nlocal);
    for (int32_t i = 0; i < handle->nlocal; ++i) {
      double u = (h_x0[3 * i + ax] - handle->lo[ax]) / handle->box[ax];
      u -= std::floor(u);
      if (u >= 1.0) u -= 1.0;
      if (geom == GMD_NEMD_FIXED_ENDS) {
        if (u < fix_w || u >= 1.0 - fix_w) h_role[i] = 3;
        else if (u < fix_w + bath_w) h_role[i] = 1;
        else if (u >= 1.0 - fix_w - bath_w) h_role[i] = 2;
      } else {
        if (std::fabs(u - 0.25) < 0.5 * bath_w) h_role[i] = 1;
        else if (std::fabs(u - 0.75) < 0.5 * bath_w) h_role[i] = 2;
      }
      h_inv_m_nemd[i] = (h_role[i] == 3 || handle->h_mass[i] <= 0.0)
                            ? 0.0
                            : (1.0 / handle->h_mass[i]);
    }

    // Save/override d_inv_mass if fixed end walls are active, and zero velocities on fixed walls.
    std::vector<double> h_inv_m_orig(handle->nlocal);
    GMD_CUDA_TRY(cudaMemcpy(h_inv_m_orig.data(), handle->d_inv_mass,
                            h_inv_m_orig.size() * sizeof(double), cudaMemcpyDeviceToHost));
    if (geom == GMD_NEMD_FIXED_ENDS) {
      GMD_CUDA_TRY(cudaMemcpy(handle->d_inv_mass, h_inv_m_nemd.data(),
                              h_inv_m_nemd.size() * sizeof(double), cudaMemcpyHostToDevice));
    }

    int32_t* d_role = nullptr;
    double* d_x_ref = nullptr;
    double* d_work2 = nullptr;
    double* d_bin_ke = nullptr;
    double* d_bin_cnt = nullptr;
    double* h_work2 = nullptr;

    auto cleanup_nemd = [&]() {
      if (geom == GMD_NEMD_FIXED_ENDS) {
        cudaMemcpy(handle->d_inv_mass, h_inv_m_orig.data(),
                   h_inv_m_orig.size() * sizeof(double), cudaMemcpyHostToDevice);
      }
      if (d_role) cudaFree(d_role);
      if (d_x_ref) cudaFree(d_x_ref);
      if (d_work2) cudaFree(d_work2);
      if (d_bin_ke) cudaFree(d_bin_ke);
      if (d_bin_cnt) cudaFree(d_bin_cnt);
      if (h_work2) cudaFreeHost(h_work2);
    };

    try {
      GMD_CUDA_TRY(cudaMalloc(&d_role, static_cast<size_t>(handle->nlocal) * sizeof(int32_t)));
      GMD_CUDA_TRY(cudaMalloc(&d_x_ref, static_cast<size_t>(handle->nlocal) * 3 * sizeof(double)));
      GMD_CUDA_TRY(cudaMalloc(&d_work2, 2 * sizeof(double)));
      GMD_CUDA_TRY(cudaMalloc(&d_bin_ke, static_cast<size_t>(n_bins) * sizeof(double)));
      GMD_CUDA_TRY(cudaMalloc(&d_bin_cnt, static_cast<size_t>(n_bins) * sizeof(double)));
      GMD_CUDA_TRY(cudaHostAlloc(&h_work2, 2 * sizeof(double), cudaHostAllocDefault));

      GMD_CUDA_TRY(cudaMemcpy(d_role, h_role.data(),
                              static_cast<size_t>(handle->nlocal) * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
      GMD_CUDA_TRY(cudaMemcpy(d_x_ref, h_x0.data(), h_x0.size() * sizeof(double),
                              cudaMemcpyHostToDevice));
      GMD_CUDA_TRY(cudaMemsetAsync(d_work2, 0, 2 * sizeof(double), handle->stream));
      GMD_CUDA_TRY(cudaMemsetAsync(d_bin_ke, 0, static_cast<size_t>(n_bins) * sizeof(double),
                                   handle->stream));
      GMD_CUDA_TRY(cudaMemsetAsync(d_bin_cnt, 0, static_cast<size_t>(n_bins) * sizeof(double),
                                   handle->stream));

      // Initial force evaluation
      handle->rebuild_neighbors();
      GMD_CUDA_TRY(cudaMemsetAsync(handle->d_f, 0,
                                   static_cast<size_t>(handle->nall) * 3 * sizeof(double),
                                   handle->stream));
      handle->evaluate_potential(/*ago=*/0, /*need_e=*/false, /*need_v=*/false, nullptr, nullptr);

      const double c1 = std::exp(-dt_fs / tau_fs);
      const double c2_hot = std::sqrt(std::max(0.0, 1.0 - c1 * c1) * gmd::kBoltzEv *
                                      desc->temp_hot_k / gmd::kMvv2e);
      const double c2_cold = std::sqrt(std::max(0.0, 1.0 - c1 * c1) * gmd::kBoltzEv *
                                       desc->temp_cold_k / gmd::kMvv2e);
      const double half_dt_ftm2v = 0.5 * dt_ps * gmd::kFtm2v;
      const double half_skin_sq = (0.5 * handle->skin) * (0.5 * handle->skin);
      const int blk_n = (handle->nlocal + 255) / 256;

      // Zero fixed-wall initial velocities before starting dynamics.
      gmd::nemd_langevin_bath_kernel<<<blk_n, 256, 0, handle->stream>>>(
          handle->nlocal, ax, desc->dynamic_slabs, geom,
          handle->lo[ax], handle->box[ax], bath_w, fix_w, seed,
          1.0, 0.0, 0.0, d_role, handle->d_x, handle->d_mass, handle->d_inv_mass,
          handle->d_v, d_work2);
      GMD_CUDA_TRY(cudaMemsetAsync(d_work2, 0, 2 * sizeof(double), handle->stream));

      int32_t ago = 0;
      int64_t rebuilds = 0;
      int64_t n_rec = 0;
      int64_t n_bin_frames = 0;
      std::vector<double> ts_t, ts_eh, ts_ec;

      const gmd::ProgressReporter prog = gmd::ProgressReporter::from_nemd(*desc);
      auto t_warmup_start = std::chrono::steady_clock::now();
      auto t_prod_start = t_warmup_start;
      const int64_t total_steps = desc->warmup_steps + desc->production_steps;

      for (int64_t step = 1; step <= total_steps; ++step) {
        if (step == desc->warmup_steps + 1) {
          GMD_CUDA_TRY(cudaMemsetAsync(d_work2, 0, 2 * sizeof(double), handle->stream));
          GMD_CUDA_TRY(cudaMemsetAsync(d_bin_ke, 0, static_cast<size_t>(n_bins) * sizeof(double),
                                       handle->stream));
          GMD_CUDA_TRY(cudaMemsetAsync(d_bin_cnt, 0, static_cast<size_t>(n_bins) * sizeof(double),
                                       handle->stream));
          GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
          rebuilds = 0;
          t_prod_start = std::chrono::steady_clock::now();
        }

        GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half1(
            handle->nlocal, dt_ps, half_dt_ftm2v, half_skin_sq, nullptr,
            handle->d_inv_mass, handle->d_f, handle->d_x_hold, handle->d_x, handle->d_v,
            nullptr, handle->d_need_rebuild, nullptr, handle->stream));

        bool do_rebuild = false;
        if (handle->skin <= 0.0) {
          do_rebuild = true;
        } else if (step % check_every == 0) {
          GMD_CUDA_TRY(cudaMemcpyAsync(handle->h_need_rebuild, handle->d_need_rebuild,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, handle->stream));
          GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
          do_rebuild = (*handle->h_need_rebuild != 0);
        }

        if (do_rebuild) {
          handle->rebuild_neighbors();
          GMD_CUDA_TRY(cudaMemsetAsync(handle->d_f, 0,
                                       static_cast<size_t>(handle->nall) * 3 * sizeof(double),
                                       handle->stream));
          ago = 0;
          ++rebuilds;
        } else {
          handle->sync_vsites_and_ghosts_before_eval();
          ++ago;
        }

        handle->evaluate_potential(ago, /*need_e=*/false, /*need_v=*/false, nullptr, nullptr);

        GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2(
            handle->nlocal, half_dt_ftm2v, handle->d_inv_mass, handle->d_f, handle->d_v,
            handle->stream));

        gmd::nemd_langevin_bath_kernel<<<blk_n, 256, 0, handle->stream>>>(
            handle->nlocal, ax, desc->dynamic_slabs, geom,
            handle->lo[ax], handle->box[ax], bath_w, fix_w,
            seed ^ (static_cast<uint64_t>(step) * 0x517cc1b727220a95ULL),
            c1, c2_hot, c2_cold, d_role, handle->d_x, handle->d_mass, handle->d_inv_mass,
            handle->d_v, d_work2);

        if (step > desc->warmup_steps) {
          const int64_t pstep = step - desc->warmup_steps;
          if (pstep % sample_every == 0) {
            gmd::nemd_bin_profile_kernel<<<blk_n, 256, 0, handle->stream>>>(
                handle->nlocal, ax, n_bins, desc->dynamic_slabs ? 0 : 1,
                handle->lo[ax], handle->box[ax], d_role,
                desc->dynamic_slabs ? handle->d_x : d_x_ref,
                handle->d_mass, handle->d_v, d_bin_ke, d_bin_cnt);
            ++n_bin_frames;

            GMD_CUDA_TRY(cudaMemcpyAsync(h_work2, d_work2, 2 * sizeof(double),
                                         cudaMemcpyDeviceToHost, handle->stream));
            GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
            const double t_now_ps = static_cast<double>(pstep) * dt_ps;
            ts_t.push_back(t_now_ps);
            ts_eh.push_back(h_work2[0]);
            ts_ec.push_back(h_work2[1]);
            if (n_rec < max_samples) {
              if (out_flux_times_ps) out_flux_times_ps[n_rec] = t_now_ps;
              if (out_e_hot_ev) out_e_hot_ev[n_rec] = h_work2[0];
              if (out_e_cold_ev) out_e_cold_ev[n_rec] = h_work2[1];
              ++n_rec;
            }
          }
        }

        if (prog.enabled()) {
          const bool in_prod = (step > desc->warmup_steps);
          const int64_t st_cur = in_prod ? (step - desc->warmup_steps) : step;
          const int64_t st_tot = in_prod ? desc->production_steps : desc->warmup_steps;
          if (prog.should_report(st_cur, st_tot)) {
            GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
            const auto now = std::chrono::steady_clock::now();
            const double elapsed_s = std::chrono::duration<double>(
                now - (in_prod ? t_prod_start : t_warmup_start)).count();
            prog.emit(in_prod ? "production" : "warmup", st_cur, st_tot, elapsed_s, dt_fs);
          }
        }
      }

      GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
      const double wall_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prod_start).count();

      std::vector<double> h_bin_ke(n_bins), h_bin_cnt(n_bins);
      GMD_CUDA_TRY(cudaMemcpy(h_bin_ke.data(), d_bin_ke, n_bins * sizeof(double),
                              cudaMemcpyDeviceToHost));
      GMD_CUDA_TRY(cudaMemcpy(h_bin_cnt.data(), d_bin_cnt, n_bins * sizeof(double),
                              cudaMemcpyDeviceToHost));

      const double dz = handle->box[ax] / static_cast<double>(n_bins);
      for (int32_t b = 0; b < n_bins; ++b) {
        out_bin_centers_ang[b] = handle->lo[ax] + (static_cast<double>(b) + 0.5) * dz;
        out_bin_counts[b] =
            (n_bin_frames > 0) ? (h_bin_cnt[b] / static_cast<double>(n_bin_frames)) : 0.0;
        out_bin_temp_k[b] =
            (h_bin_cnt[b] > 0.0) ? (2.0 * h_bin_ke[b] / (3.0 * h_bin_cnt[b] * gmd::kBoltzEv)) : 0.0;
      }

      // OLS linear slope fit for dE_hot/dt and dE_cold/dt over the steady-state second half of ts.
      auto ols_slope = [](const std::vector<double>& x, const std::vector<double>& y,
                          size_t i0, size_t i1) -> double {
        if (i1 <= i0 + 1) return 0.0;
        double mx = 0.0, my = 0.0;
        const double n = static_cast<double>(i1 - i0);
        for (size_t i = i0; i < i1; ++i) {
          mx += x[i];
          my += y[i];
        }
        mx /= n;
        my /= n;
        double num = 0.0, den = 0.0;
        for (size_t i = i0; i < i1; ++i) {
          num += (x[i] - mx) * (y[i] - my);
          den += (x[i] - mx) * (x[i] - mx);
        }
        return (den > 1e-30) ? (num / den) : 0.0;
      };

      const size_t n_ts = ts_t.size();
      const size_t fit_i0 = n_ts / 4;
      double rate_hot = ols_slope(ts_t, ts_eh, fit_i0, n_ts);
      double rate_cold = ols_slope(ts_t, ts_ec, fit_i0, n_ts);
      if (n_ts == 1 && ts_t[0] > 0.0) {
        rate_hot = ts_eh[0] / ts_t[0];
        rate_cold = ts_ec[0] / ts_t[0];
      }
      const double q_rate_ev_ps = 0.5 * (rate_hot - rate_cold);
      const double imbalance =
          (std::fabs(q_rate_ev_ps) > 1e-15)
              ? (std::fabs(rate_hot + rate_cold) / std::fabs(q_rate_ev_ps))
              : 0.0;

      const int ax1 = (ax + 1) % 3, ax2 = (ax + 2) % 3;
      const double area_ang2 = handle->box[ax1] * handle->box[ax2];
      const double path_factor = (geom == GMD_NEMD_SYMMETRIC_PERIODIC) ? 2.0 : 1.0;
      const double jq_ev_ps_ang2 = q_rate_ev_ps / (path_factor * area_ang2);
      // 1 eV / (ps * A^2) = 1.602176634e-19 J / (1e-12 s * 1e-20 m^2) = 1.602176634e13 W/m^2
      const double jq_w_m2 = jq_ev_ps_ang2 * 1.602176634e13;

      // Fit interior linear temperature gradient |dT/dz| excluding bath & boundary bins.
      double grad_t = 0.0;
      if (geom == GMD_NEMD_FIXED_ENDS) {
        std::vector<double> zx, ty;
        const double u_lo = fix_w + bath_w + 0.04;
        const double u_hi = 1.0 - fix_w - bath_w - 0.04;
        for (int32_t b = 0; b < n_bins; ++b) {
          const double ub = (static_cast<double>(b) + 0.5) / static_cast<double>(n_bins);
          if (ub >= u_lo && ub <= u_hi && out_bin_counts[b] > 0.0) {
            zx.push_back(out_bin_centers_ang[b]);
            ty.push_back(out_bin_temp_k[b]);
          }
        }
        grad_t = std::fabs(ols_slope(zx, ty, 0, zx.size()));
      } else {
        // Branch 1: u in (0.25 + bath_w/2 + 0.03, 0.75 - bath_w/2 - 0.03)
        std::vector<double> zx1, ty1, zx2, ty2;
        const double pad = 0.5 * bath_w + 0.03;
        for (int32_t b = 0; b < n_bins; ++b) {
          const double ub = (static_cast<double>(b) + 0.5) / static_cast<double>(n_bins);
          if (out_bin_counts[b] <= 0.0) continue;
          if (ub >= 0.25 + pad && ub <= 0.75 - pad) {
            zx1.push_back(out_bin_centers_ang[b]);
            ty1.push_back(out_bin_temp_k[b]);
          } else if (ub >= 0.75 + pad || ub <= 0.25 - pad) {
            double z_unwrap = out_bin_centers_ang[b];
            if (ub <= 0.25 - pad) z_unwrap += handle->box[ax];
            zx2.push_back(z_unwrap);
            ty2.push_back(out_bin_temp_k[b]);
          }
        }
        const double g1 = std::fabs(ols_slope(zx1, ty1, 0, zx1.size()));
        const double g2 = std::fabs(ols_slope(zx2, ty2, 0, zx2.size()));
        if (g1 > 0.0 && g2 > 0.0) grad_t = 0.5 * (g1 + g2);
        else grad_t = std::max(g1, g2);
      }

      const double kappa_w_mk =
          (grad_t > 1e-12) ? ((jq_ev_ps_ang2 / grad_t) * 1602.176634) : 0.0;
      const double ns_day =
          (wall_s > 0.0 && desc->production_steps > 0)
              ? (static_cast<double>(desc->production_steps) * dt_fs * 1e-6 * 86400.0 / wall_s)
              : 0.0;

      if (desc->verbose) {
        std::printf(
            "[gmd:thermal_nemd] kappa = %.4f W/(m*K) | J_q = %.4e W/m^2 | |dT/dz| = %.5f K/A | "
            "imbalance = %.3f | %.3f ns/day\n",
            kappa_w_mk, jq_w_m2, grad_t, imbalance, ns_day);
        std::fflush(stdout);
      }

      if (out_result) {
        gmd_nemd_result_t r{};
        r.n_samples_recorded = static_cast<int64_t>(ts_t.size());
        r.rebuilds = rebuilds;
        r.wall_seconds = wall_s;
        r.ns_per_day = ns_day;
        r.heat_rate_ev_ps = q_rate_ev_ps;
        r.energy_imbalance_ratio = imbalance;
        r.heat_flux_w_m2 = jq_w_m2;
        r.grad_temp_k_ang = grad_t;
        r.kappa_w_mk = kappa_w_mk;
        *out_result = r;
      }
      cleanup_nemd();
      return 0;
    } catch (...) {
      cleanup_nemd();
      throw;
    }
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
#else
  (void)out_flux_times_ps;
  (void)out_e_hot_ev;
  (void)out_e_cold_ev;
  (void)max_samples;
  (void)out_result;
  handle->last_error = kNoCudaBuildMsg;
  return 1;
#endif
}

int32_t gmd_engine_run_cv_stage(gmd_engine_handle_t handle,
                                const gmd_cv_stage_desc_t* desc,
                                double* out_cv_values,
                                double* out_target_values,
                                double* out_work_ev,
                                int64_t max_samples,
                                gmd_cv_stage_result_t* out_result) {
  if (!handle || !desc) return 1;
#ifdef GMD_HAS_CUDA
  try {
    const int32_t cv_kind = std::clamp(desc->cv_kind, 0, 2);
    const int n_req = (cv_kind == 0) ? 2 : ((cv_kind == 1) ? 3 : 4);
    for (int k = 0; k < n_req; ++k) {
      if (desc->atoms[k] < 0 || desc->atoms[k] >= handle->nlocal) {
        throw std::runtime_error("CV atom index out of range");
      }
    }

    const std::string ens =
        gmd::fmt_detail::to_lower(desc->ensemble ? desc->ensemble : "nvt_langevin");
    const bool use_csvr = (ens == "csvr" || ens == "nvt_csvr" || ens == "nvt");
    const bool use_langevin = (ens == "langevin" || ens == "nvt_langevin");
    const double dt_fs = (desc->dt_fs > 0.0) ? desc->dt_fs : 0.5;
    const double dt_ps = dt_fs * 1e-3;
    const double temp_k = (desc->temp_k >= 0.0) ? desc->temp_k : 300.0;
    const double tau_fs = (desc->tau_fs > 0.0) ? desc->tau_fs : 100.0;
    const int64_t sample_every = std::max<int64_t>(1, desc->sample_every);
    const int64_t check_every = std::max<int64_t>(1, desc->check_every > 0 ? desc->check_every : 5);
    const uint64_t seed = (desc->seed != 0) ? desc->seed : 12345ULL;
    const int64_t ndof = std::max<int64_t>(1, 3LL * handle->nlocal - 3LL);

    const int64_t exp_samples =
        (desc->production_steps > 0) ? (desc->production_steps / sample_every) : 0;
    const int64_t alloc_samples = std::max<int64_t>(1, std::min(max_samples, exp_samples));

    double* d_cum_work = nullptr;
    double* d_cv_buf = nullptr;
    double* d_tgt_buf = nullptr;
    double* d_wrk_buf = nullptr;
    auto cleanup_cv = [&]() {
      if (d_cum_work) cudaFree(d_cum_work);
      if (d_cv_buf) cudaFree(d_cv_buf);
      if (d_tgt_buf) cudaFree(d_tgt_buf);
      if (d_wrk_buf) cudaFree(d_wrk_buf);
    };

    try {
      GMD_CUDA_TRY(cudaMalloc(&d_cum_work, sizeof(double)));
      GMD_CUDA_TRY(cudaMalloc(&d_cv_buf, static_cast<size_t>(alloc_samples) * sizeof(double)));
      GMD_CUDA_TRY(cudaMalloc(&d_tgt_buf, static_cast<size_t>(alloc_samples) * sizeof(double)));
      GMD_CUDA_TRY(cudaMalloc(&d_wrk_buf, static_cast<size_t>(alloc_samples) * sizeof(double)));
      GMD_CUDA_TRY(cudaMemsetAsync(d_cum_work, 0, sizeof(double), handle->stream));

      // Initial force + CV bias at target_start
      handle->rebuild_neighbors();
      GMD_CUDA_TRY(cudaMemsetAsync(handle->d_f, 0,
                                   static_cast<size_t>(handle->nall) * 3 * sizeof(double),
                                   handle->stream));
      handle->evaluate_potential(/*ago=*/0, /*need_e=*/false, /*need_v=*/false, nullptr, nullptr);
      gmd::cv_harmonic_bias_kernel<<<1, 1, 0, handle->stream>>>(
          cv_kind, desc->atoms[0], desc->atoms[1], desc->atoms[2], desc->atoms[3],
          handle->cell, desc->k_spring, desc->target_start, 0.0, -1,
          handle->d_x, handle->d_f, d_cum_work, nullptr, nullptr, nullptr);

      std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
      const double half_dt_ftm2v = 0.5 * dt_ps * gmd::kFtm2v;
      const double half_skin_sq = (0.5 * handle->skin) * (0.5 * handle->skin);
      const double dt_over_tau = (tau_fs > 0.0) ? (dt_fs / tau_fs) : 0.0;
      const double lang_c1 = use_langevin ? std::exp(-dt_over_tau) : 1.0;
      const double lang_c2_base =
          use_langevin ? std::sqrt(std::max(0.0, 1.0 - lang_c1 * lang_c1) *
                                   gmd::kBoltzEv * temp_k / gmd::kMvv2e)
                       : 0.0;
      const double target_ke = 0.5 * static_cast<double>(ndof) * gmd::kBoltzEv * temp_k;

      const double d_target_per_prod_step =
          (desc->production_steps > 0)
              ? ((desc->target_end - desc->target_start) /
                 static_cast<double>(desc->production_steps))
              : 0.0;

      int32_t ago = 0;
      int64_t rebuilds = 0;
      int32_t rec_idx = 0;
      auto t_prod_start = std::chrono::steady_clock::now();
      const int64_t total_steps = desc->warmup_steps + desc->production_steps;

      for (int64_t step = 1; step <= total_steps; ++step) {
        if (step == desc->warmup_steps + 1) {
          GMD_CUDA_TRY(cudaMemsetAsync(d_cum_work, 0, sizeof(double), handle->stream));
          GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
          rebuilds = 0;
          t_prod_start = std::chrono::steady_clock::now();
        }

        GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half1(
            handle->nlocal, dt_ps, half_dt_ftm2v, half_skin_sq, nullptr,
            handle->d_inv_mass, handle->d_f, handle->d_x_hold, handle->d_x, handle->d_v,
            nullptr, handle->d_need_rebuild, nullptr, handle->stream));

        bool do_rebuild = false;
        if (handle->skin <= 0.0) {
          do_rebuild = true;
        } else if (step % check_every == 0) {
          GMD_CUDA_TRY(cudaMemcpyAsync(handle->h_need_rebuild, handle->d_need_rebuild,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, handle->stream));
          GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
          do_rebuild = (*handle->h_need_rebuild != 0);
        }

        if (do_rebuild) {
          handle->rebuild_neighbors();
          GMD_CUDA_TRY(cudaMemsetAsync(handle->d_f, 0,
                                       static_cast<size_t>(handle->nall) * 3 * sizeof(double),
                                       handle->stream));
          ago = 0;
          ++rebuilds;
        } else {
          handle->sync_vsites_and_ghosts_before_eval();
          ++ago;
        }

        handle->evaluate_potential(ago, /*need_e=*/false, /*need_v=*/false, nullptr, nullptr);

        // Apply GPU CV harmonic bias & record trajectory samples asynchronously on GPU!
        const bool in_prod = (step > desc->warmup_steps);
        const int64_t pstep = in_prod ? (step - desc->warmup_steps) : 0;
        const double tgt_now =
            in_prod ? (desc->target_start + static_cast<double>(pstep) * d_target_per_prod_step)
                    : desc->target_start;
        const double d_tgt = in_prod ? d_target_per_prod_step : 0.0;
        int32_t slot = -1;
        if (in_prod && (pstep % sample_every == 0) && rec_idx < alloc_samples && max_samples > 0) {
          slot = rec_idx++;
        }

        gmd::cv_harmonic_bias_kernel<<<1, 1, 0, handle->stream>>>(
            cv_kind, desc->atoms[0], desc->atoms[1], desc->atoms[2], desc->atoms[3],
            handle->cell, desc->k_spring, tgt_now, d_tgt, slot,
            handle->d_x, handle->d_f, d_cum_work, d_cv_buf, d_tgt_buf, d_wrk_buf);

        GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2(
            handle->nlocal, half_dt_ftm2v, handle->d_inv_mass, handle->d_f, handle->d_v,
            handle->stream));

        if (use_langevin) {
          GMD_CUDA_TRY(gmd::compiled_loops::launch_langevin(
              handle->nlocal, lang_c1, lang_c2_base,
              seed ^ (static_cast<uint64_t>(step) * 0x517cc1b727220a95ULL), nullptr,
              handle->d_inv_mass, handle->d_v, handle->stream));
        } else if (use_csvr) {
          const double ke_now = handle->compute_ke_sync();
          const double alpha = bussi_csvr_alpha(ke_now, target_ke, ndof, dt_over_tau, rng);
          GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_velocities(
              handle->nlocal, alpha, nullptr, handle->d_v, handle->stream));
        }
      }

      GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
      const double wall_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prod_start).count();

      double h_total_work = 0.0;
      GMD_CUDA_TRY(cudaMemcpy(&h_total_work, d_cum_work, sizeof(double), cudaMemcpyDeviceToHost));

      double mean_cv = 0.0;
      if (rec_idx > 0) {
        std::vector<double> tmp_cv(rec_idx);
        GMD_CUDA_TRY(cudaMemcpy(tmp_cv.data(), d_cv_buf, rec_idx * sizeof(double),
                                cudaMemcpyDeviceToHost));
        for (int32_t k = 0; k < rec_idx; ++k) mean_cv += tmp_cv[k];
        mean_cv /= static_cast<double>(rec_idx);
        if (out_cv_values) std::memcpy(out_cv_values, tmp_cv.data(), rec_idx * sizeof(double));
        if (out_target_values) {
          GMD_CUDA_TRY(cudaMemcpy(out_target_values, d_tgt_buf, rec_idx * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        }
        if (out_work_ev) {
          GMD_CUDA_TRY(cudaMemcpy(out_work_ev, d_wrk_buf, rec_idx * sizeof(double),
                                  cudaMemcpyDeviceToHost));
        }
      }

      if (out_result) {
        gmd_cv_stage_result_t r{};
        r.n_samples_recorded = rec_idx;
        r.rebuilds = rebuilds;
        r.wall_seconds = wall_s;
        r.ns_per_day =
            (wall_s > 0.0 && desc->production_steps > 0)
                ? (static_cast<double>(desc->production_steps) * dt_fs * 1e-6 * 86400.0 / wall_s)
                : 0.0;
        r.mean_cv = mean_cv;
        r.total_work_ev = h_total_work;
        *out_result = r;
      }
      cleanup_cv();
      return 0;
    } catch (...) {
      cleanup_cv();
      throw;
    }
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
#else
  (void)out_cv_values;
  (void)out_target_values;
  (void)out_work_ev;
  (void)max_samples;
  (void)out_result;
  handle->last_error = kNoCudaBuildMsg;
  return 1;
#endif
}

// ============================================================================
// Universal Collective-Variable DAG & Enhanced Sampling C ABI Implementation
// ============================================================================
int32_t gmd_engine_run_enhanced(gmd_engine_handle_t handle,
                                const gmd_enhanced_desc_t* desc,
                                double* out_times_ps,
                                double* out_cv_trace,
                                double* out_bias_ev,
                                double* out_pot_ev,
                                int64_t max_samples,
                                double* out_kernel_centers,
                                double* out_kernel_heights,
                                int64_t max_kernels,
                                double* out_abf_centers,
                                double* out_abf_mean_force,
                                double* out_abf_pmf_ev,
                                int32_t abf_bins,
                                gmd_enhanced_result_t* out_result) {
  return gmd_engine_run_enhanced_dist(handle, nullptr, desc, out_times_ps, out_cv_trace,
                                      out_bias_ev, out_pot_ev, max_samples,
                                      out_kernel_centers, out_kernel_heights, max_kernels,
                                      out_abf_centers, out_abf_mean_force, out_abf_pmf_ev,
                                      abf_bins, out_result);
}

int32_t gmd_engine_run_enhanced_dist(gmd_engine_handle_t handle,
                                     gmd_comm_handle_t walker_comm,
                                     const gmd_enhanced_desc_t* desc,
                                     double* out_times_ps,
                                     double* out_cv_trace,
                                     double* out_bias_ev,
                                     double* out_pot_ev,
                                     int64_t max_samples,
                                     double* out_kernel_centers,
                                     double* out_kernel_heights,
                                     int64_t max_kernels,
                                     double* out_abf_centers,
                                     double* out_abf_mean_force,
                                     double* out_abf_pmf_ev,
                                     int32_t abf_bins,
                                     gmd_enhanced_result_t* out_result) {
  if (!handle || !desc) return 1;
  try {
    const std::string ens =
        gmd::fmt_detail::to_lower(desc->ensemble ? desc->ensemble : "nvt_langevin");
    const bool use_csvr = (ens == "csvr" || ens == "nvt_csvr" || ens == "nvt");
    const bool use_langevin = (ens == "langevin" || ens == "nvt_langevin");
    const double dt_fs = (desc->dt_fs > 0.0) ? desc->dt_fs : 0.5;
    const double dt_ps = dt_fs * 1e-3;
    const double temp_k = (desc->temp_k >= 0.0) ? desc->temp_k : 300.0;
    const double tau_fs = (desc->tau_fs > 0.0) ? desc->tau_fs : 100.0;
    const int64_t sample_every = std::max<int64_t>(1, desc->sample_every);
    const int64_t check_every = std::max<int64_t>(1, desc->check_every > 0 ? desc->check_every : 5);
    const int32_t walker_rank = (walker_comm && walker_comm->impl) ? walker_comm->impl->rank() : 0;
    const uint64_t seed =
        ((desc->seed != 0) ? desc->seed : 12345ULL) + static_cast<uint64_t>(walker_rank) * 104729ULL;

    const bool is_cpu = (handle->cpu_eng != nullptr);
    const int32_t n = handle->nlocal;
    const int64_t ndof =
        is_cpu ? handle->cpu_eng->constrained_ndof()
#ifdef GMD_HAS_CUDA
               : handle->constrained_ndof();
#else
               : std::max<int64_t>(1, 3LL * std::max<int32_t>(1, n - handle->n_vsites) - 3LL);
#endif

    gmd::EnhancedSamplingWorkspace ws;
    if (walker_comm && walker_comm->impl) ws.walker_comm = walker_comm->impl;
    ws.init(n, temp_k, *desc);
    const int32_t n_act = static_cast<int32_t>(ws.active_atoms.size());

    std::unique_ptr<gmd::TrajectoryWriter> traj;
    if (walker_rank == 0 && desc->traj_path && desc->traj_path[0] && desc->traj_every > 0) {
      traj = std::make_unique<gmd::TrajectoryWriter>(desc->traj_path, n, dt_fs, false);
    }

#ifdef GMD_HAS_CUDA
    int32_t* d_act_idx = nullptr;
    double* d_act_f = nullptr;
    auto cleanup_enh = [&]() {
      if (d_act_idx) cudaFree(d_act_idx);
      if (d_act_f) cudaFree(d_act_f);
    };
#else
    auto cleanup_enh = [&]() {};
    if (!is_cpu) {
      throw std::runtime_error(kNoCudaBuildMsg);
    }
#endif

    try {
#ifdef GMD_HAS_CUDA
      if (!is_cpu) {
        GMD_CUDA_TRY(cudaSetDevice(handle->device_id));
        if (n_act > 0) {
          GMD_CUDA_TRY(cudaMalloc(&d_act_idx, static_cast<size_t>(n_act) * sizeof(int32_t)));
          GMD_CUDA_TRY(cudaMalloc(&d_act_f, static_cast<size_t>(n_act) * 3 * sizeof(double)));
          GMD_CUDA_TRY(cudaMemcpyAsync(d_act_idx, ws.active_atoms.data(),
                                       static_cast<size_t>(n_act) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, handle->stream));
        }
      }

      std::vector<double> hx(static_cast<size_t>(n) * 3, 0.0);
      std::vector<double> hf_sys(static_cast<size_t>(n) * 3, 0.0);
      std::vector<double> h_act_f(static_cast<size_t>(std::max(1, n_act)) * 3, 0.0);
#endif

      auto eval_potential_and_bias = [&](int32_t ago, int64_t step, bool in_prod,
                                         int64_t pstep, bool want_pe,
                                         double& out_pe, double& out_vbias) {
        (void)ago;
        const bool need_e = want_pe || ws.need_potential_energy_every_step;
        double pe_val = 0.0;
        const gmd::GmdBox& active_cell = is_cpu ? handle->cpu_eng->cell : handle->cell;
        const double* mass_ptr = is_cpu ? handle->cpu_eng->mass.data() : handle->h_mass.data();

        if (is_cpu) {
          handle->cpu_eng->evaluate(need_e, false, pe_val, nullptr);
          double v_bias = 0.0, f_scale = 1.0;
          ws.evaluate_step(step, in_prod, pstep, desc->production_steps, pe_val,
                           handle->cpu_eng->x.data(),
                           ws.has_abf ? handle->cpu_eng->f.data() : nullptr,
                           mass_ptr, active_cell, v_bias, f_scale);
          if (f_scale != 1.0) {
            for (double& fk : handle->cpu_eng->f) fk *= f_scale;
          }
          for (int32_t ia : ws.active_atoms) {
            handle->cpu_eng->f[3 * ia + 0] += ws.total_bias_f_3n[3 * ia + 0];
            handle->cpu_eng->f[3 * ia + 1] += ws.total_bias_f_3n[3 * ia + 1];
            handle->cpu_eng->f[3 * ia + 2] += ws.total_bias_f_3n[3 * ia + 2];
          }
          if (handle->cpu_eng->n_vsites > 0 && (f_scale != 1.0 || n_act > 0)) {
            handle->cpu_eng->redistribute_virtual_site_forces(nullptr);
          }
          out_pe = pe_val;
          out_vbias = v_bias;
        }
#ifdef GMD_HAS_CUDA
        else {
          handle->evaluate_potential(ago, need_e, false, need_e ? &pe_val : nullptr, nullptr);
          if (n_act > 0) {
            GMD_CUDA_TRY(cudaMemcpyAsync(hx.data(), handle->d_x, hx.size() * sizeof(double),
                                         cudaMemcpyDeviceToHost, handle->stream));
            if (ws.has_abf && in_prod) {
              GMD_CUDA_TRY(cudaMemcpyAsync(hf_sys.data(), handle->d_f,
                                           hf_sys.size() * sizeof(double),
                                           cudaMemcpyDeviceToHost, handle->stream));
            }
            GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
          }
          double v_bias = 0.0, f_scale = 1.0;
          ws.evaluate_step(step, in_prod, pstep, desc->production_steps, pe_val,
                           hx.data(), (ws.has_abf && in_prod) ? hf_sys.data() : nullptr,
                           mass_ptr, active_cell, v_bias, f_scale);
          if (n_act > 0 || f_scale != 1.0) {
            for (int32_t k = 0; k < n_act; ++k) {
              const int32_t ia = ws.active_atoms[k];
              h_act_f[3 * k + 0] = ws.total_bias_f_3n[3 * ia + 0];
              h_act_f[3 * k + 1] = ws.total_bias_f_3n[3 * ia + 1];
              h_act_f[3 * k + 2] = ws.total_bias_f_3n[3 * ia + 2];
            }
            if (n_act > 0) {
              GMD_CUDA_TRY(cudaMemcpyAsync(d_act_f, h_act_f.data(),
                                           static_cast<size_t>(n_act) * 3 * sizeof(double),
                                           cudaMemcpyHostToDevice, handle->stream));
            }
            const int32_t span = (f_scale != 1.0) ? std::max(n_act, 3 * n) : n_act;
            if (span > 0) {
              gmd::add_sparse_bias_forces_kernel<<<(span + 255) / 256, 256, 0, handle->stream>>>(
                  n_act, f_scale, n, d_act_idx, d_act_f, handle->d_f);
            }
          }
          out_pe = pe_val;
          out_vbias = v_bias;
        }
#endif
      };

      // Initial constraint projection + neighbor build + step-0 force & bias evaluation
      if (is_cpu) {
        handle->cpu_eng->project_initial_positions();
        handle->cpu_eng->rebuild_neighbors();
      }
#ifdef GMD_HAS_CUDA
      else {
        handle->project_initial_positions();
        handle->rebuild_neighbors();
        GMD_CUDA_TRY(cudaMemsetAsync(handle->d_f, 0,
                                     static_cast<size_t>(handle->nall) * 3 * sizeof(double),
                                     handle->stream));
      }
#endif
      double pe_now = 0.0, vbias_now = 0.0;
      eval_potential_and_bias(/*ago=*/0, /*step=*/0, /*in_prod=*/false, /*pstep=*/0,
                              /*want_pe=*/true, pe_now, vbias_now);

      std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
      const double half_dt_ftm2v = 0.5 * dt_ps * gmd::kFtm2v;
#ifdef GMD_HAS_CUDA
      const double skin_val = is_cpu ? handle->cpu_eng->skin : handle->skin;
      const double half_skin_sq = (0.5 * skin_val) * (0.5 * skin_val);
      const int blk_n = (n + 255) / 256;
      int32_t ago = 0;
#endif
      const double dt_over_tau = (tau_fs > 0.0) ? (dt_fs / tau_fs) : 0.0;
      const double lang_c1 = use_langevin ? std::exp(-dt_over_tau) : 1.0;
      const double lang_c2_base =
          use_langevin
              ? std::sqrt(std::max(0.0, 1.0 - lang_c1 * lang_c1) * gmd::kBoltzEv * temp_k /
                          gmd::kMvv2e)
              : 0.0;
      const double target_ke = 0.5 * static_cast<double>(ndof) * gmd::kBoltzEv * temp_k;

      int64_t rebuilds = 0;
      int64_t n_rec = 0;
      double bias_sum = 0.0;
      const int64_t total_steps = desc->warmup_steps + desc->production_steps;
      auto t_prod_start = std::chrono::steady_clock::now();

      for (int64_t step = 1; step <= total_steps; ++step) {
        if (step == desc->warmup_steps + 1) {
          ws.cumulative_work_ev = 0.0;
#ifdef GMD_HAS_CUDA
          if (!is_cpu) GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
#endif
          rebuilds = 0;
          t_prod_start = std::chrono::steady_clock::now();
        }
        const bool in_prod = (step > desc->warmup_steps);
        const int64_t pstep = in_prod ? (step - desc->warmup_steps) : 0;
        const bool do_sample = in_prod && (pstep % sample_every == 0);
        const bool do_traj = (traj != nullptr) && in_prod && (pstep % desc->traj_every == 0);

        if (is_cpu) {
          auto& ce = *handle->cpu_eng;
          const bool has_cons = ce.has_constraints();
          if (has_cons) ce.x_prev = ce.x;
          #pragma omp parallel for num_threads(ce.num_threads) schedule(static)
          for (int32_t i = 0; i < n; ++i) {
            const double im = ce.inv_mass[i];
            if (im <= 0.0) continue;
            ce.v[3 * i + 0] += half_dt_ftm2v * im * ce.f[3 * i + 0];
            ce.v[3 * i + 1] += half_dt_ftm2v * im * ce.f[3 * i + 1];
            ce.v[3 * i + 2] += half_dt_ftm2v * im * ce.f[3 * i + 2];
            ce.x[3 * i + 0] += dt_ps * ce.v[3 * i + 0];
            ce.x[3 * i + 1] += dt_ps * ce.v[3 * i + 1];
            ce.x[3 * i + 2] += dt_ps * ce.v[3 * i + 2];
          }
          if (has_cons) ce.apply_position_constraints(/*update_vel=*/true, dt_ps, /*need_v=*/false);
          if ((ce.skin <= 0.0) || (step % check_every == 0 && ce.check_need_rebuild())) {
            ce.rebuild_neighbors();
            ++rebuilds;
          }
          eval_potential_and_bias(0, step, in_prod, pstep,
                                  (do_sample && out_pot_ev != nullptr) || do_traj,
                                  pe_now, vbias_now);
          #pragma omp parallel for num_threads(ce.num_threads) schedule(static)
          for (int32_t i = 0; i < n; ++i) {
            const double im = ce.inv_mass[i];
            if (im <= 0.0) continue;
            ce.v[3 * i + 0] += half_dt_ftm2v * im * ce.f[3 * i + 0];
            ce.v[3 * i + 1] += half_dt_ftm2v * im * ce.f[3 * i + 1];
            ce.v[3 * i + 2] += half_dt_ftm2v * im * ce.f[3 * i + 2];
          }
          if (has_cons) ce.apply_velocity_constraints();
          if (use_langevin) {
            const uint64_t s_step = seed ^ (static_cast<uint64_t>(step) * 0x517cc1b727220a95ULL);
            #pragma omp parallel for num_threads(ce.num_threads) schedule(static)
            for (int32_t i = 0; i < n; ++i) {
              if (ce.inv_mass[i] <= 0.0) continue;
              const uint64_t base = s_step ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL);
              const double u1 = gmd::CpuEngine::host_u01(gmd::CpuEngine::host_splitmix64(base + 1));
              const double u2 = gmd::CpuEngine::host_u01(gmd::CpuEngine::host_splitmix64(base + 2));
              const double u3 = gmd::CpuEngine::host_u01(gmd::CpuEngine::host_splitmix64(base + 3));
              const double u4 = gmd::CpuEngine::host_u01(gmd::CpuEngine::host_splitmix64(base + 4));
              const double r1 = std::sqrt(-2.0 * std::log(u1));
              const double r2 = std::sqrt(-2.0 * std::log(u3));
              const double sd = lang_c2_base * std::sqrt(ce.inv_mass[i]);
              ce.v[3 * i + 0] = lang_c1 * ce.v[3 * i + 0] + sd * r1 * std::cos(2.0 * gmd::kPi * u2);
              ce.v[3 * i + 1] = lang_c1 * ce.v[3 * i + 1] + sd * r1 * std::sin(2.0 * gmd::kPi * u2);
              ce.v[3 * i + 2] = lang_c1 * ce.v[3 * i + 2] + sd * r2 * std::cos(2.0 * gmd::kPi * u4);
            }
            if (has_cons) ce.apply_velocity_constraints();
          } else if (use_csvr) {
            const double alpha =
                bussi_csvr_alpha(ce.compute_ke(), target_ke, ndof, dt_over_tau, rng);
            for (double& vk : ce.v) vk *= alpha;
          }
        }
#ifdef GMD_HAS_CUDA
        else {
          const bool has_cons = handle->has_constraints();
          if (has_cons) {
            GMD_CUDA_TRY(cudaMemcpyAsync(handle->d_x_prev, handle->d_x,
                                         static_cast<size_t>(n) * 3 * sizeof(double),
                                         cudaMemcpyDeviceToDevice, handle->stream));
          }
          GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half1(
              n, dt_ps, half_dt_ftm2v, half_skin_sq, nullptr, handle->d_inv_mass, handle->d_f,
              handle->d_x_hold, handle->d_x, handle->d_v, nullptr,
              has_cons ? nullptr : handle->d_need_rebuild, nullptr, handle->stream));
          if (has_cons) {
            handle->apply_position_constraints(/*update_vel=*/true, dt_ps, /*need_v=*/false);
            gmd::check_skin_rebuild_kernel<<<blk_n, 256, 0, handle->stream>>>(
                n, half_skin_sq, handle->d_inv_mass,
                handle->d_x_hold, handle->d_x, handle->d_need_rebuild);
          }

          bool do_rebuild = false;
          if (handle->skin <= 0.0) {
            do_rebuild = true;
          } else if (step % check_every == 0) {
            GMD_CUDA_TRY(cudaMemcpyAsync(handle->h_need_rebuild, handle->d_need_rebuild,
                                         sizeof(int32_t), cudaMemcpyDeviceToHost, handle->stream));
            GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
            do_rebuild = (*handle->h_need_rebuild != 0);
          }
          if (do_rebuild) {
            handle->rebuild_neighbors();
            GMD_CUDA_TRY(cudaMemsetAsync(handle->d_f, 0,
                                         static_cast<size_t>(handle->nall) * 3 * sizeof(double),
                                         handle->stream));
            ago = 0;
            ++rebuilds;
          } else {
            handle->sync_vsites_and_ghosts_before_eval();
            ++ago;
          }

          eval_potential_and_bias(ago, step, in_prod, pstep,
                                  (do_sample && out_pot_ev != nullptr) || do_traj,
                                  pe_now, vbias_now);

          GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2(
              n, half_dt_ftm2v, handle->d_inv_mass, handle->d_f, handle->d_v, handle->stream));
          if (has_cons) handle->apply_velocity_constraints();

          if (use_langevin) {
            GMD_CUDA_TRY(gmd::compiled_loops::launch_langevin(
                n, lang_c1, lang_c2_base,
                seed ^ (static_cast<uint64_t>(step) * 0x517cc1b727220a95ULL), nullptr,
                handle->d_inv_mass, handle->d_v, handle->stream));
            if (has_cons) handle->apply_velocity_constraints();
          } else if (use_csvr) {
            const double alpha =
                bussi_csvr_alpha(handle->compute_ke_sync(), target_ke, ndof, dt_over_tau, rng);
            GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_velocities(
                n, alpha, nullptr, handle->d_v, handle->stream));
          }
        }
#endif

        if (do_traj) {
          if (is_cpu) {
            const auto& ce = *handle->cpu_eng;
            traj->write_frame(pstep, static_cast<double>(pstep) * dt_fs, pe_now,
                              ce.lo, ce.box, ce.pbc, ce.species_names, ce.atom_species,
                              ce.x.data(), ce.v.data(), ce.tilt);
          }
#ifdef GMD_HAS_CUDA
          else {
            GMD_CUDA_TRY(cudaMemcpyAsync(hx.data(), handle->d_x, hx.size() * sizeof(double),
                                         cudaMemcpyDeviceToHost, handle->stream));
            GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
            traj->write_frame(pstep, static_cast<double>(pstep) * dt_fs, pe_now,
                              handle->lo, handle->box, handle->pbc,
                              handle->species_names, handle->h_atom_species, hx.data(), nullptr,
                              handle->tilt);
          }
#endif
        }

        if (do_sample && n_rec < max_samples) {
          if (out_times_ps) out_times_ps[n_rec] = static_cast<double>(pstep) * dt_ps;
          if (out_cv_trace && !ws.cv_vals.empty()) {
            std::memcpy(out_cv_trace + n_rec * static_cast<int64_t>(ws.cv_vals.size()),
                        ws.cv_vals.data(), ws.cv_vals.size() * sizeof(double));
          }
          if (out_bias_ev) out_bias_ev[n_rec] = vbias_now;
          if (out_pot_ev) out_pot_ev[n_rec] = pe_now;
          bias_sum += vbias_now;
          ++n_rec;
        }
      }

#ifdef GMD_HAS_CUDA
      if (!is_cpu) GMD_CUDA_TRY(cudaStreamSynchronize(handle->stream));
#endif
      ws.sync_all_multi_walker_abf();
      const double wall_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prod_start).count();

      // Export deposited MetaD / OPES kernels & ABF integrated PMF if requested.
      int64_t n_ker_out = 0;
      double gamd_k = 0.0, gamd_e = 0.0;
      for (const auto& b : ws.biases) {
        if ((b.kind == GMD_BIAS_METAD || b.kind == GMD_BIAS_OPES) &&
            !b.kernel_heights.empty()) {
          n_ker_out = std::min<int64_t>(max_kernels, static_cast<int64_t>(b.kernel_heights.size()));
          const size_t D = b.cv_indices.size();
          if (out_kernel_centers && n_ker_out > 0) {
            std::memcpy(out_kernel_centers, b.kernel_centers.data(),
                        static_cast<size_t>(n_ker_out) * D * sizeof(double));
          }
          if (out_kernel_heights && n_ker_out > 0) {
            std::memcpy(out_kernel_heights, b.kernel_heights.data(),
                        static_cast<size_t>(n_ker_out) * sizeof(double));
          }
        }
        if (b.kind == GMD_BIAS_ABF && abf_bins > 0) {
          const int32_t nb_copy = std::min<int32_t>(abf_bins, b.grid_bins);
          const double dx_b = (b.grid_max - b.grid_min) / static_cast<double>(b.grid_bins);
          std::vector<double> mf(b.grid_bins, 0.0), pmf(b.grid_bins, 0.0);
          for (int32_t k = 0; k < b.grid_bins; ++k) {
            if (b.abf_counts[k] > 0) {
              mf[k] = b.abf_force_sum[k] / static_cast<double>(b.abf_counts[k]);
            }
            if (out_abf_centers && k < nb_copy) {
              out_abf_centers[k] = b.grid_min + (static_cast<double>(k) + 0.5) * dx_b;
            }
          }
          double min_pmf = 0.0;
          for (int32_t k = 1; k < b.grid_bins; ++k) {
            pmf[k] = pmf[k - 1] - 0.5 * (mf[k - 1] + mf[k]) * dx_b;
            min_pmf = std::min(min_pmf, pmf[k]);
          }
          for (int32_t k = 0; k < nb_copy; ++k) {
            if (out_abf_mean_force) out_abf_mean_force[k] = mf[k];
            if (out_abf_pmf_ev) out_abf_pmf_ev[k] = pmf[k] - min_pmf;
          }
        }
        if (b.kind == GMD_BIAS_GAMD) {
          gamd_k = b.gamd_k;
          gamd_e = b.gamd_e_thresh;
        }
      }

      if (out_result) {
        gmd_enhanced_result_t r{};
        r.n_samples_recorded = n_rec;
        r.n_kernels_deposited = n_ker_out;
        r.rebuilds = rebuilds;
        r.wall_seconds = wall_s;
        r.ns_per_day =
            (wall_s > 0.0 && desc->production_steps > 0)
                ? (static_cast<double>(desc->production_steps) * dt_fs * 1e-6 * 86400.0 / wall_s)
                : 0.0;
        r.total_work_ev = ws.cumulative_work_ev;
        r.mean_bias_ev = (n_rec > 0) ? (bias_sum / static_cast<double>(n_rec)) : 0.0;
        r.gamd_k_ev_inv = gamd_k;
        r.gamd_thresh_ev = gamd_e;
        *out_result = r;
      }
      cleanup_enh();
      return 0;
    } catch (...) {
      cleanup_enh();
      throw;
    }
  } catch (const std::exception& ex) {
    handle->last_error = ex.what();
    return 1;
  }
}

// ============================================================================
// Ring-Polymer Path-Integral Molecular Dynamics C ABI Implementation
// ============================================================================
struct gmd_pimd_t {
  gmd::PimdEngine eng;
};

const char* gmd_pimd_last_error(gmd_pimd_handle_t handle) {
  return handle ? handle->eng.last_error.c_str() : g_last_global_error.c_str();
}

void gmd_pimd_destroy(gmd_pimd_handle_t handle) { delete handle; }

int32_t gmd_pimd_create(const gmd_system_desc_t* sys,
                        const gmd_potential_desc_t* pot,
                        const gmd_pimd_desc_t* desc,
                        gmd_pimd_handle_t* out_handle) {
  return gmd_pimd_create_dist(sys, pot, desc, nullptr, out_handle);
}

int32_t gmd_pimd_create_dist(const gmd_system_desc_t* sys,
                             const gmd_potential_desc_t* pot,
                             const gmd_pimd_desc_t* desc,
                             gmd_comm_handle_t bead_comm,
                             gmd_pimd_handle_t* out_handle) {
  if (!sys || !pot || !desc || !out_handle || sys->n_atoms <= 0 || desc->n_beads <= 0) {
    g_last_global_error = "Invalid arguments to gmd_pimd_create";
    return 1;
  }
  *out_handle = nullptr;
  auto wrap = std::make_unique<gmd_pimd_t>();
  auto& pe = wrap->eng;

  try {
    pe.n_atoms = sys->n_atoms;
    pe.n_beads = desc->n_beads;
    pe.mode = desc->mode;
    pe.pile_global_centroid = (desc->pile_global_centroid != 0);
    pe.temp_k = (desc->temp_k > 0.0) ? desc->temp_k : 300.0;
    pe.temp_rp_k = static_cast<double>(pe.n_beads) * pe.temp_k;
    pe.dt_fs = (desc->dt_fs > 0.0) ? desc->dt_fs : 0.25;
    pe.dt_ps = pe.dt_fs * 1e-3;
    pe.tau_centroid_fs = (desc->tau_centroid_fs > 0.0) ? desc->tau_centroid_fs : 50.0;
    pe.cmd_gamma = (desc->cmd_adiabatic_gamma > 1.0) ? desc->cmd_adiabatic_gamma : 4.0;
    pe.omega_p = (static_cast<double>(pe.n_beads) * gmd::kBoltzEv * pe.temp_k) /
                 gmd::PimdEngine::kHbarEvPs;
    pe.seed = (desc->seed != 0) ? desc->seed : 12345ULL;

    for (int a = 0; a < 3; ++a) {
      pe.lo[a] = sys->lo[a];
      pe.box[a] = sys->box[a];
      pe.pbc[a] = sys->pbc[a] ? 1 : 0;
    }
    pe.species_names.resize(sys->n_species);
    for (int32_t s = 0; s < sys->n_species; ++s) {
      pe.species_names[s] = sys->species_names[s] ? sys->species_names[s] : "";
    }
    pe.atom_species.assign(sys->atom_species, sys->atom_species + pe.n_atoms);
    pe.mass.assign(sys->masses, sys->masses + pe.n_atoms);
    if (pot->topology && pot->topology->n_vsites > 0 && pot->topology->vsite_atoms) {
      for (int32_t s = 0; s < pot->topology->n_vsites; ++s) {
        const int32_t iv = pot->topology->vsite_atoms[4 * s + 0];
        if (iv >= 0 && iv < pe.n_atoms) pe.mass[iv] = 0.0;
      }
    }
    pe.is_real.assign(pe.n_atoms, 0);
    pe.n_real_atoms = 0;
    for (int32_t i = 0; i < pe.n_atoms; ++i) {
      if (pe.mass[i] > 0.0) {
        pe.is_real[i] = 1;
        ++pe.n_real_atoms;
      }
    }

    pe.build_normal_modes_and_thermostat();

    const int32_t P = pe.n_beads;
    const size_t n3 = static_cast<size_t>(pe.n_atoms) * 3;
    pe.q_nm.assign(P, std::vector<double>(n3, 0.0));
    pe.v_nm.assign(P, std::vector<double>(n3, 0.0));
    pe.f_nm.assign(P, std::vector<double>(n3, 0.0));
    pe.q_bead.assign(P, std::vector<double>(n3, 0.0));
    pe.f_bead.assign(P, std::vector<double>(n3, 0.0));
    pe.pe_bead.assign(P, 0.0);

    std::mt19937_64 rng(pe.seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    const double sqrt_p = std::sqrt(static_cast<double>(P));
    for (size_t idx = 0; idx < n3; ++idx) {
      pe.q_nm[0][idx] = sqrt_p * sys->positions[idx];
    }
    for (int32_t k = 1; k < P; ++k) {
      const double wk = pe.omega_phys_k[k];
      for (int32_t i = 0; i < pe.n_atoms; ++i) {
        if (!pe.is_real[i] || wk <= 0.0) continue;
        const double sigma_q =
            std::sqrt(gmd::kBoltzEv * pe.temp_rp_k / (gmd::kMvv2e * pe.mass[i])) / wk;
        pe.q_nm[k][3 * i + 0] = sigma_q * norm(rng);
        pe.q_nm[k][3 * i + 1] = sigma_q * norm(rng);
        pe.q_nm[k][3 * i + 2] = sigma_q * norm(rng);
      }
    }
    pe.draw_initial_thermal_velocities(rng);

    if (bead_comm && bead_comm->impl && bead_comm->impl->size() > 1) {
      pe.bead_comm = bead_comm->impl;
      const int32_t R = pe.bead_comm->size();
      const int32_t rk = pe.bead_comm->rank();
      const int32_t b_beg = static_cast<int32_t>((static_cast<int64_t>(P) * rk) / R);
      const int32_t b_end = static_cast<int32_t>((static_cast<int64_t>(P) * (rk + 1)) / R);
      for (int32_t j = b_beg; j < b_end; ++j) pe.owned_beads.push_back(j);

      for (int32_t k = 0; k < P; ++k) {
        pe.bead_comm->bcast_raw(pe.q_nm[k].data(), n3 * sizeof(double), 0);
        pe.bead_comm->bcast_raw(pe.v_nm[k].data(), n3 * sizeof(double), 0);
      }
    } else {
      for (int32_t j = 0; j < P; ++j) pe.owned_beads.push_back(j);
    }

    int n_cuda_devs = 0;
#ifdef GMD_HAS_CUDA
    if (cudaGetDeviceCount(&n_cuda_devs) != cudaSuccess) n_cuda_devs = 0;
#endif

    pe.bead_engines.assign(P, nullptr);
    for (size_t local_idx = 0; local_idx < pe.owned_beads.size(); ++local_idx) {
      const int32_t j = pe.owned_beads[local_idx];
      gmd_exec_options_t ex{};
      ex.backend = (desc->backend && desc->backend[0]) ? desc->backend : "auto";
      ex.num_threads = (desc->threads_per_bead > 0) ? desc->threads_per_bead : 1;
      if (desc->n_devices > 0 && desc->device_ids) {
        ex.device_id = desc->device_ids[j % desc->n_devices];
      } else if (pe.bead_comm && n_cuda_devs > 0) {
        ex.device_id = pe.bead_comm->local_rank() % n_cuda_devs;
      } else {
        ex.device_id = 0;
      }
      if (gmd_engine_create_ex(sys, pot, &ex, &pe.bead_engines[j]) != 0) {
        throw std::runtime_error(gmd_engine_last_error(nullptr));
      }
    }

    pe.evaluate_all_beads();
    *out_handle = wrap.release();
    return 0;
  } catch (const std::exception& ex) {
    g_last_global_error = ex.what();
    return 1;
  }
}

int32_t gmd_pimd_get_centroid_positions(gmd_pimd_handle_t handle, double* out_xyz) {
  if (!handle || !out_xyz) return 1;
  const auto& pe = handle->eng;
  const double inv_sqrt_p = 1.0 / std::sqrt(static_cast<double>(pe.n_beads));
  for (int32_t k = 0; k < 3 * pe.n_atoms; ++k) {
    out_xyz[k] = pe.q_nm[0][k] * inv_sqrt_p;
  }
  return 0;
}

int32_t gmd_pimd_get_bead_positions(gmd_pimd_handle_t handle, int32_t bead_idx, double* out_xyz) {
  if (!handle || !out_xyz) return 1;
  auto& pe = handle->eng;
  if (bead_idx < 0 || bead_idx >= pe.n_beads) return 1;
  pe.transform_nm_to_beads(pe.q_nm, pe.q_bead);
  std::memcpy(out_xyz, pe.q_bead[bead_idx].data(),
              static_cast<size_t>(pe.n_atoms) * 3 * sizeof(double));
  return 0;
}

int32_t gmd_pimd_set_bead_positions(gmd_pimd_handle_t handle,
                                    int32_t bead_idx,
                                    const double* xyz) {
  if (!handle || !xyz) return 1;
  auto& pe = handle->eng;
  if (bead_idx < 0 || bead_idx >= pe.n_beads) return 1;
  try {
    pe.transform_nm_to_beads(pe.q_nm, pe.q_bead);
    std::memcpy(pe.q_bead[bead_idx].data(), xyz,
                static_cast<size_t>(pe.n_atoms) * 3 * sizeof(double));
    pe.transform_beads_to_nm(pe.q_bead, pe.q_nm);
    pe.evaluate_all_beads();
    return 0;
  } catch (const std::exception& ex) {
    pe.last_error = ex.what();
    return 1;
  }
}

int32_t gmd_pimd_run(gmd_pimd_handle_t handle,
                     int64_t warmup_steps,
                     int64_t production_steps,
                     int64_t sample_every,
                     const char* centroid_traj_path,
                     int64_t traj_every,
                     double* out_times_ps,
                     double* out_pot_ev,
                     double* out_ke_virial_ev,
                     double* out_ke_prim_ev,
                     double* out_rg_ang,
                     double* out_rp_ham_ev,
                     int64_t max_samples,
                     int32_t verbose,
                     gmd_pimd_result_t* out_result) {
  if (!handle) return 1;
  auto& pe = handle->eng;
  try {
    const int64_t samp_ev = std::max<int64_t>(1, sample_every);
    std::mt19937_64 rng(pe.seed ^ 0x517cc1b727220a95ULL);
    pe.seed = rng();

    const bool is_root = (!pe.bead_comm || pe.bead_comm->rank() == 0);
    if (!is_root) verbose = 0;

    std::unique_ptr<gmd::TrajectoryWriter> traj;
    if (is_root && centroid_traj_path && centroid_traj_path[0] && traj_every > 0) {
      traj = std::make_unique<gmd::TrajectoryWriter>(centroid_traj_path, pe.n_atoms, pe.dt_fs, false);
    }
    std::vector<double> centroid_x(static_cast<size_t>(pe.n_atoms) * 3);
    std::vector<double> centroid_v(static_cast<size_t>(pe.n_atoms) * 3);
    const double inv_sqrt_p = 1.0 / std::sqrt(static_cast<double>(pe.n_beads));

    int64_t n_rec = 0;
    double sum_v = 0.0, sum_kcv = 0.0, sum_kpr = 0.0, sum_rg = 0.0;
    double ham_min = 1e300, ham_max = -1e300;
    int64_t ham_samples = 0;

    auto t_prod_start = std::chrono::steady_clock::now();
    const int64_t total_steps = warmup_steps + production_steps;

    for (int64_t step = 1; step <= total_steps; ++step) {
      if (step == warmup_steps + 1) {
        t_prod_start = std::chrono::steady_clock::now();
      }

      if (is_root) {
        pe.apply_pile_half_step(rng);
        pe.apply_force_kick_half_step();
        pe.apply_free_ring_polymer_step();
      }
      pe.evaluate_all_beads();
      if (is_root) {
        pe.apply_force_kick_half_step();
        pe.apply_pile_half_step(rng);
      }

      if (step > warmup_steps) {
        const int64_t pstep = step - warmup_steps;
        if (traj && (pstep % traj_every == 0)) {
          for (int32_t k = 0; k < 3 * pe.n_atoms; ++k) {
            centroid_x[k] = pe.q_nm[0][k] * inv_sqrt_p;
            centroid_v[k] = pe.v_nm[0][k] * inv_sqrt_p;
          }
          double vb = 0.0;
          for (double eb : pe.pe_bead) vb += eb;
          vb /= static_cast<double>(pe.n_beads);
          traj->write_frame(pstep, static_cast<double>(pstep) * pe.dt_fs, vb,
                            pe.lo, pe.box, pe.pbc, pe.species_names, pe.atom_species,
                            centroid_x.data(), centroid_v.data());
        }

        if (is_root && (pstep % samp_ev == 0)) {
          double v_bar = 0.0, k_cv = 0.0, k_pr = 0.0, rg = 0.0, rp_ham = 0.0;
          pe.compute_quantum_observables(v_bar, k_cv, k_pr, rg, rp_ham);
          sum_v += v_bar;
          sum_kcv += k_cv;
          sum_kpr += k_pr;
          sum_rg += rg;
          ham_min = std::min(ham_min, rp_ham);
          ham_max = std::max(ham_max, rp_ham);
          ++ham_samples;

          if (n_rec < max_samples) {
            if (out_times_ps) out_times_ps[n_rec] = static_cast<double>(pstep) * pe.dt_ps;
            if (out_pot_ev) out_pot_ev[n_rec] = v_bar;
            if (out_ke_virial_ev) out_ke_virial_ev[n_rec] = k_cv;
            if (out_ke_prim_ev) out_ke_prim_ev[n_rec] = k_pr;
            if (out_rg_ang) out_rg_ang[n_rec] = rg;
            if (out_rp_ham_ev) out_rp_ham_ev[n_rec] = rp_ham;
          }
          ++n_rec;
        }
      }
    }

    if (pe.bead_comm && pe.bead_comm->size() > 1) {
      const size_t n3 = static_cast<size_t>(pe.n_atoms) * 3;
      for (int32_t k = 0; k < pe.n_beads; ++k) {
        pe.bead_comm->bcast_raw(pe.q_nm[k].data(), n3 * sizeof(double), 0);
        pe.bead_comm->bcast_raw(pe.v_nm[k].data(), n3 * sizeof(double), 0);
      }
      pe.bead_comm->bcast_raw(&n_rec, sizeof(int64_t), 0);
      pe.bead_comm->bcast_raw(&ham_samples, sizeof(int64_t), 0);
      double stats6[6] = {sum_v, sum_kcv, sum_kpr, sum_rg, ham_min, ham_max};
      pe.bead_comm->bcast_raw(stats6, sizeof(stats6), 0);
      sum_v = stats6[0];
      sum_kcv = stats6[1];
      sum_kpr = stats6[2];
      sum_rg = stats6[3];
      ham_min = stats6[4];
      ham_max = stats6[5];
      const int64_t n_copy =
          std::min<int64_t>(n_rec, max_samples > 0 ? max_samples : static_cast<int64_t>(0));
      if (n_copy > 0) {
        if (out_times_ps) pe.bead_comm->bcast_raw(out_times_ps, n_copy * sizeof(double), 0);
        if (out_pot_ev) pe.bead_comm->bcast_raw(out_pot_ev, n_copy * sizeof(double), 0);
        if (out_ke_virial_ev) pe.bead_comm->bcast_raw(out_ke_virial_ev, n_copy * sizeof(double), 0);
        if (out_ke_prim_ev) pe.bead_comm->bcast_raw(out_ke_prim_ev, n_copy * sizeof(double), 0);
        if (out_rg_ang) pe.bead_comm->bcast_raw(out_rg_ang, n_copy * sizeof(double), 0);
        if (out_rp_ham_ev) pe.bead_comm->bcast_raw(out_rp_ham_ev, n_copy * sizeof(double), 0);
      }
    }

    const double wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prod_start).count();
    const double ns_day =
        (wall_s > 0.0 && production_steps > 0)
            ? (static_cast<double>(production_steps) * pe.dt_fs * 1e-6 * 86400.0 / wall_s)
            : 0.0;
    const double denom = static_cast<double>(std::max<int64_t>(1, ham_samples));
    const double mean_v = sum_v / denom;
    const double mean_kcv = sum_kcv / denom;
    const double mean_kpr = sum_kpr / denom;
    const double mean_rg = sum_rg / denom;
    const double drift_mev =
        (ham_samples >= 2)
            ? ((ham_max - ham_min) / static_cast<double>(std::max(1, pe.n_real_atoms)) * 1000.0)
            : 0.0;

    if (verbose) {
      std::printf(
          "[gmd:pimd] P=%d mode=%d T=%.1f K | <V>=%.6f eV <K_cv>=%.6f eV <E_tot>=%.6f eV "
          "R_g=%.4f A | %.3f ns/day\n",
          pe.n_beads, pe.mode, pe.temp_k, mean_v, mean_kcv, mean_v + mean_kcv, mean_rg, ns_day);
    }

    if (out_result) {
      gmd_pimd_result_t r{};
      r.steps_completed = production_steps;
      r.n_samples_recorded = std::min(n_rec, max_samples > 0 ? max_samples : n_rec);
      r.wall_seconds = wall_s;
      r.ns_per_day = ns_day;
      r.mean_potential_ev = mean_v;
      r.mean_quantum_ke_virial_ev = mean_kcv;
      r.mean_quantum_ke_prim_ev = mean_kpr;
      r.mean_quantum_total_ev = mean_v + mean_kcv;
      r.mean_radius_of_gyration_ang = mean_rg;
      r.rp_hamiltonian_drift_mev_per_atom = drift_mev;
      *out_result = r;
    }
    return 0;
  } catch (const std::exception& ex) {
    pe.last_error = ex.what();
    return 1;
  }
}

// ============================================================================
// Multi-Window Batched GPU QM/MM Evaluation & Lockstep MD
// ============================================================================
int32_t gmd_engine_batch_eval_qmmm(gmd_engine_handle_t* handles,
                                   int32_t n_handles,
                                   double* out_pe_ev,
                                   double** out_forces_ev_ang) {
  if (!handles || n_handles <= 0) return 1;
  try {
#ifdef GMD_HAS_CUDA
    const int32_t B = n_handles;
    const int32_t dev_id = handles[0] ? handles[0]->device_id : 0;
    const auto* ref_drv = handles[0] ? handles[0]->qmmm.gqc_driver() : nullptr;
    for (int32_t b = 0; b < B; ++b) {
      if (!handles[b]) throw std::runtime_error("Null engine handle in batch_eval_qmmm");
      for (int32_t k = 0; k < b; ++k) {
        if (handles[k] == handles[b]) {
          throw std::runtime_error("Duplicate engine handle in batch_eval_qmmm");
        }
      }
      if (handles[b]->cpu_eng) {
        throw std::runtime_error("batch_eval_qmmm requires CUDA GPU engines");
      }
      if (!handles[b]->qmmm.active || !handles[b]->qmmm.supports_gqc_batch()) {
        throw std::runtime_error(
            "batch_eval_qmmm requires active GenerativeQC GFN2-xTB QM/MM on all windows");
      }
      if (handles[b]->device_id != dev_id) {
        throw std::runtime_error("All handles in batch_eval_qmmm must share one CUDA device");
      }
      const auto* drv = handles[b]->qmmm.gqc_driver();
      if (!ref_drv || !drv || drv->carrier() != ref_drv->carrier() ||
          drv->use_cuda() != ref_drv->use_cuda()) {
        throw std::runtime_error(
            "All windows in batch_eval_qmmm must share the same QM method and backend");
      }
    }
    GMD_CUDA_TRY(cudaSetDevice(dev_id));

    std::vector<double> pe_vec(B, 0.0);
    std::vector<std::array<double, 6>> vir_vec(B);
    std::vector<double> img_alpha_vec(B, 0.0);
    std::vector<gmd::qmmm::BatchQmInput> qm_inputs(B);

    for (int32_t b = 0; b < B; ++b) {
      auto* h = handles[b];
      h->rebuild_neighbors();
      GMD_CUDA_TRY(cudaMemsetAsync(h->d_f, 0, static_cast<size_t>(h->nall) * 3 * sizeof(double),
                                   h->stream));
      h->evaluate_potential_pre_qmmm(/*ago=*/0, /*need_e=*/true, /*need_v=*/false,
                                     pe_vec[b], vir_vec[b].data(), img_alpha_vec[b]);
      auto* drv = h->qmmm.gqc_driver();
      qm_inputs[b] = {&h->qmmm.qm_all_z, &h->h_qmmm_qm_x, &h->h_qmmm_mm_x, &h->h_qmmm_mm_q,
                      &h->h_qmmm_shift_ha, &h->h_qmmm_resp_ha,
                      drv ? drv->charge() : 0, drv ? drv->multiplicity() : 1u};
    }

    gmd::qmmm::GenerativeQcBatchSession session(*handles[0]->qmmm.gqc_driver(), qm_inputs);
    std::vector<gmd::qmmm::QmEvalOutput> qm_outputs;
    session.eval(qm_inputs, qm_outputs);

    for (int32_t b = 0; b < B; ++b) {
      auto* h = handles[b];
      h->evaluate_potential_post_qmmm(/*need_e=*/true, /*need_v=*/false,
                                      &qm_outputs[b], img_alpha_vec[b],
                                      pe_vec[b], vir_vec[b].data());
      if (out_pe_ev) out_pe_ev[b] = pe_vec[b];
      if (out_forces_ev_ang && out_forces_ev_ang[b]) {
        GMD_CUDA_TRY(cudaMemcpyAsync(out_forces_ev_ang[b], h->d_f,
                                     static_cast<size_t>(h->nlocal) * 3 * sizeof(double),
                                     cudaMemcpyDeviceToHost, h->stream));
      }
    }
    for (int32_t b = 0; b < B; ++b) {
      GMD_CUDA_TRY(cudaStreamSynchronize(handles[b]->stream));
    }
    return 0;
#else
    (void)out_pe_ev;
    (void)out_forces_ev_ang;
    throw std::runtime_error(kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    g_last_global_error = ex.what();
    if (handles && handles[0]) handles[0]->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_engine_batch_run_stage_qmmm(gmd_engine_handle_t* handles,
                                        int32_t n_handles,
                                        const gmd_stage_desc_t* stages,
                                        gmd_stage_result_t* out_results) {
  if (!handles || n_handles <= 0 || !stages) return 1;
  try {
#ifdef GMD_HAS_CUDA
    const int32_t B = n_handles;
    const int32_t dev_id = handles[0] ? handles[0]->device_id : 0;
    const auto* ref_drv = handles[0] ? handles[0]->qmmm.gqc_driver() : nullptr;
    const std::string ens =
        gmd::fmt_detail::to_lower(stages[0].ensemble ? stages[0].ensemble : "nve");
    const bool use_nve = (ens == "nve");
    const bool use_csvr = (ens == "csvr" || ens == "nvt_csvr" || ens == "nvt");
    const bool use_langevin = (ens == "langevin" || ens == "nvt_langevin");
    if (!use_nve && !use_csvr && !use_langevin) {
      throw std::runtime_error(
          "batch_run_stage_qmmm supports only 'nve', 'nvt_langevin'/'langevin', and "
          "'nvt_csvr'/'csvr'/'nvt' ensembles (got '" + ens + "')");
    }
    const int64_t warmup = stages[0].warmup;
    const int64_t steps = stages[0].steps;
    const double dt_fs = (stages[0].dt_fs > 0.0) ? stages[0].dt_fs : 0.5;
    const int64_t check_every =
        std::max<int64_t>(1, stages[0].check_every > 0 ? stages[0].check_every : 5);
    const double dt_ps = dt_fs * 1e-3;
    const double half_dt_ftm2v = 0.5 * dt_ps * gmd::kFtm2v;

    for (int32_t b = 0; b < B; ++b) {
      if (!handles[b]) throw std::runtime_error("Null engine handle in batch_run_stage_qmmm");
      for (int32_t k = 0; k < b; ++k) {
        if (handles[k] == handles[b]) {
          throw std::runtime_error("Duplicate engine handle in batch_run_stage_qmmm");
        }
      }
      if (handles[b]->cpu_eng) {
        throw std::runtime_error("batch_run_stage_qmmm requires CUDA GPU engines");
      }
      if (!handles[b]->qmmm.active || !handles[b]->qmmm.supports_gqc_batch()) {
        throw std::runtime_error(
            "batch_run_stage_qmmm requires active GenerativeQC GFN2-xTB QM/MM on all windows");
      }
      if (handles[b]->device_id != dev_id) {
        throw std::runtime_error("All handles in batch_run_stage_qmmm must share one CUDA device");
      }
      const auto* drv = handles[b]->qmmm.gqc_driver();
      if (!ref_drv || !drv || drv->carrier() != ref_drv->carrier() ||
          drv->use_cuda() != ref_drv->use_cuda()) {
        throw std::runtime_error(
            "All windows in batch_run_stage_qmmm must share the same QM method and backend");
      }
      const std::string ens_b =
          gmd::fmt_detail::to_lower(stages[b].ensemble ? stages[b].ensemble : "nve");
      const double dt_b = (stages[b].dt_fs > 0.0) ? stages[b].dt_fs : 0.5;
      const int64_t chk_b =
          std::max<int64_t>(1, stages[b].check_every > 0 ? stages[b].check_every : 5);
      if (stages[b].warmup != warmup || stages[b].steps != steps || ens_b != ens ||
          dt_b != dt_fs || chk_b != check_every) {
        throw std::runtime_error(
            "All windows in batch_run_stage_qmmm must share identical ensemble, dt_fs, "
            "check_every, warmup, and steps");
      }
    }
    GMD_CUDA_TRY(cudaSetDevice(dev_id));

    struct WinState {
      gmd_engine_handle_t h = nullptr;
      uint64_t seed = 12345ULL;
      double temp_k = 300.0;
      double tau_fs = 100.0;
      double dt_over_tau = 0.0;
      double lang_c1 = 1.0;
      double lang_c2_base = 0.0;
      int64_t ndof = 1;
      double target_ke = 0.0;
      double half_skin_sq = 0.0;
      int blk_n = 1;
      int32_t ago = 0;
      int64_t rebuilds = 0;
      double pe = 0.0;
      double ke = 0.0;
      double temp = 0.0;
      double img_alpha = 0.0;
      double vir6[6] = {};
      double prod_etot_min = 1e300;
      double prod_etot_max = -1e300;
      int64_t prod_thermo_samples = 0;
      std::mt19937_64 rng;
      std::unique_ptr<gmd::TrajectoryWriter> traj;
      std::vector<double> h_traj_x, h_traj_v;
    };

    std::vector<WinState> ws(B);
    std::vector<gmd::qmmm::BatchQmInput> qm_inputs(B);
    std::vector<gmd::qmmm::QmEvalOutput> qm_outputs(B);

    // 1. Initialize per-window constraints, velocities, neighbors, and step-0 pre-QM/MM.
    for (int32_t b = 0; b < B; ++b) {
      auto& w = ws[b];
      auto* h = handles[b];
      w.h = h;
      w.seed = (stages[b].seed != 0) ? stages[b].seed : (12345ULL + static_cast<uint64_t>(b) * 7919ULL);
      w.temp_k = (stages[b].temp_k >= 0.0) ? stages[b].temp_k : 300.0;
      w.tau_fs = (stages[b].tau_fs > 0.0) ? stages[b].tau_fs : 100.0;
      w.dt_over_tau = (w.tau_fs > 0.0) ? (dt_fs / w.tau_fs) : 0.0;
      w.lang_c1 = use_langevin ? std::exp(-w.dt_over_tau) : 1.0;
      w.lang_c2_base = use_langevin
                           ? std::sqrt(std::max(0.0, 1.0 - w.lang_c1 * w.lang_c1) *
                                       gmd::kBoltzEv * w.temp_k / gmd::kMvv2e)
                           : 0.0;
      w.ndof = h->constrained_ndof();
      w.target_ke = 0.5 * static_cast<double>(w.ndof) * gmd::kBoltzEv * w.temp_k;
      w.half_skin_sq = (0.5 * h->skin) * (0.5 * h->skin);
      w.blk_n = (h->nlocal + 255) / 256;
      w.rng.seed(w.seed ^ 0x9e3779b97f4a7c15ULL);

      if (stages[b].traj_path && stages[b].traj_path[0] && stages[b].traj_every > 0) {
        w.traj = std::make_unique<gmd::TrajectoryWriter>(
            stages[b].traj_path, h->nlocal, dt_fs, stages[b].traj_append != 0);
      }

      if (h->has_constraints()) h->project_initial_positions();
      if (stages[b].init_temp_k == 0.0) {
        h->init_maxwell_boltzmann(0.0, w.seed);
      } else if (stages[b].init_temp_k > 0.0) {
        h->init_maxwell_boltzmann(stages[b].init_temp_k, w.seed);
      } else if (h->has_constraints()) {
        h->apply_velocity_constraints();
      }

      h->rebuild_neighbors();
      GMD_CUDA_TRY(cudaMemsetAsync(h->d_f, 0, static_cast<size_t>(h->nall) * 3 * sizeof(double),
                                   h->stream));
      h->evaluate_potential_pre_qmmm(/*ago=*/0, /*need_e=*/true, /*need_v=*/false,
                                     w.pe, w.vir6, w.img_alpha);
      auto* drv = h->qmmm.gqc_driver();
      qm_inputs[b] = {&h->qmmm.qm_all_z, &h->h_qmmm_qm_x, &h->h_qmmm_mm_x, &h->h_qmmm_mm_q,
                      &h->h_qmmm_shift_ha, &h->h_qmmm_resp_ha,
                      drv ? drv->charge() : 0, drv ? drv->multiplicity() : 1u};
    }

    // Prepare ONE persistent warm-started GenerativeQC GFN2-xTB batch across all B windows.
    gmd::qmmm::GenerativeQcBatchSession session(*handles[0]->qmmm.gqc_driver(), qm_inputs);
    session.eval(qm_inputs, qm_outputs);

    for (int32_t b = 0; b < B; ++b) {
      auto& w = ws[b];
      w.h->evaluate_potential_post_qmmm(/*need_e=*/true, /*need_v=*/false,
                                        &qm_outputs[b], w.img_alpha, w.pe, w.vir6);
      w.ke = w.h->compute_ke_sync();
      w.temp = 2.0 * w.ke / (static_cast<double>(w.ndof) * gmd::kBoltzEv);
    }

    // 2. Lockstep Velocity-Verlet MD loop with ONE batched GPU QM/MM solve per step.
    auto t_prod_start = std::chrono::steady_clock::now();
    const int64_t total_steps = warmup + steps;
    for (int64_t step = 1; step <= total_steps; ++step) {
      if (step == warmup + 1) {
        for (int32_t b = 0; b < B; ++b) {
          GMD_CUDA_TRY(cudaStreamSynchronize(ws[b].h->stream));
          ws[b].rebuilds = 0;
        }
        t_prod_start = std::chrono::steady_clock::now();
      }
      const bool in_prod = (step > warmup);
      const int64_t prod_step = in_prod ? (step - warmup) : 0;

      // Phase A+B+C1: Verlet half-step 1 + constraints + neighbor check + MM/PME/DPRc + APCE pre-stage.
      std::vector<uint8_t> need_thermo_v(B, 0u);
      std::vector<uint8_t> need_traj_v(B, 0u);
      std::vector<uint8_t> need_e_v(B, 0u);
      for (int32_t b = 0; b < B; ++b) {
        auto& w = ws[b];
        auto* h = w.h;
        const bool need_thermo =
            ((stages[b].thermo_every > 0) &&
             ((in_prod && (prod_step % stages[b].thermo_every == 0 || prod_step == steps)) ||
              (!in_prod && step == warmup))) ||
            (in_prod && prod_step == steps);
        const bool need_traj =
            (w.traj != nullptr) && in_prod && (prod_step % stages[b].traj_every == 0);
        const bool need_e = need_thermo || need_traj;
        need_thermo_v[b] = need_thermo ? 1u : 0u;
        need_traj_v[b] = need_traj ? 1u : 0u;
        need_e_v[b] = need_e ? 1u : 0u;

        const bool has_cons = h->has_constraints();
        if (has_cons) {
          GMD_CUDA_TRY(cudaMemcpyAsync(h->d_x_prev, h->d_x,
                                       static_cast<size_t>(h->nlocal) * 3 * sizeof(double),
                                       cudaMemcpyDeviceToDevice, h->stream));
        }
        GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half1(
            h->nlocal, dt_ps, half_dt_ftm2v, w.half_skin_sq, nullptr, h->d_inv_mass, h->d_f,
            h->d_x_hold, h->d_x, h->d_v, nullptr, has_cons ? nullptr : h->d_need_rebuild,
            nullptr, h->stream));
        if (has_cons) {
          h->apply_position_constraints(/*update_vel=*/true, dt_ps, /*need_v=*/false);
          gmd::check_skin_rebuild_kernel<<<w.blk_n, 256, 0, h->stream>>>(
              h->nlocal, w.half_skin_sq, h->d_inv_mass, h->d_x_hold, h->d_x, h->d_need_rebuild);
        }

        bool do_rebuild = false;
        if (h->skin <= 0.0) {
          do_rebuild = true;
        } else if (step % check_every == 0) {
          GMD_CUDA_TRY(cudaMemcpyAsync(h->h_need_rebuild, h->d_need_rebuild,
                                       sizeof(int32_t), cudaMemcpyDeviceToHost, h->stream));
          GMD_CUDA_TRY(cudaStreamSynchronize(h->stream));
          do_rebuild = (*h->h_need_rebuild != 0);
        }

        if (do_rebuild) {
          h->rebuild_neighbors();
          GMD_CUDA_TRY(cudaMemsetAsync(h->d_f, 0, static_cast<size_t>(h->nall) * 3 * sizeof(double),
                                       h->stream));
          w.ago = 0;
          ++w.rebuilds;
        } else {
          h->sync_vsites_and_ghosts_before_eval();
          ++w.ago;
        }

        h->evaluate_potential_pre_qmmm(w.ago, need_e, /*need_v=*/false, w.pe, w.vir6, w.img_alpha);
      }

      // Phase C2: ONE batched GPU GFN2-xTB QM/MM solve across all B windows!
      session.eval(qm_inputs, qm_outputs);

      // Phase C3+D+E: Post-QM/MM + vsite projection + Verlet half-step 2 + thermostat.
      for (int32_t b = 0; b < B; ++b) {
        auto& w = ws[b];
        auto* h = w.h;
        const bool need_e = (need_e_v[b] != 0u);
        const bool need_thermo = (need_thermo_v[b] != 0u);
        const bool need_traj = (need_traj_v[b] != 0u);
        const bool has_cons = h->has_constraints();

        h->evaluate_potential_post_qmmm(need_e, /*need_v=*/false, &qm_outputs[b], w.img_alpha,
                                        w.pe, w.vir6);

        GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2(
            h->nlocal, half_dt_ftm2v, h->d_inv_mass, h->d_f, h->d_v, h->stream));
        if (has_cons) h->apply_velocity_constraints();

        if (use_langevin) {
          GMD_CUDA_TRY(gmd::compiled_loops::launch_langevin(
              h->nlocal, w.lang_c1, w.lang_c2_base,
              w.seed ^ (static_cast<uint64_t>(step) * 0x517cc1b727220a95ULL), nullptr,
              h->d_inv_mass, h->d_v, h->stream));
          if (has_cons) h->apply_velocity_constraints();
        } else if (use_csvr) {
          const double ke_now = h->compute_ke_sync();
          const double alpha = bussi_csvr_alpha(ke_now, w.target_ke, w.ndof, w.dt_over_tau, w.rng);
          GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_velocities(
              h->nlocal, alpha, nullptr, h->d_v, h->stream));
        }

        if (need_traj) {
          if (w.h_traj_x.empty()) {
            w.h_traj_x.resize(static_cast<size_t>(h->nlocal) * 3);
            w.h_traj_v.resize(static_cast<size_t>(h->nlocal) * 3);
          }
          GMD_CUDA_TRY(cudaMemcpyAsync(w.h_traj_x.data(), h->d_x,
                                       w.h_traj_x.size() * sizeof(double),
                                       cudaMemcpyDeviceToHost, h->stream));
          GMD_CUDA_TRY(cudaMemcpyAsync(w.h_traj_v.data(), h->d_v,
                                       w.h_traj_v.size() * sizeof(double),
                                       cudaMemcpyDeviceToHost, h->stream));
          GMD_CUDA_TRY(cudaStreamSynchronize(h->stream));
          w.traj->write_frame(prod_step, static_cast<double>(prod_step) * dt_fs, w.pe,
                              h->lo, h->box, h->pbc, h->species_names, h->h_atom_species,
                              w.h_traj_x.data(), w.h_traj_v.data(), h->tilt);
        }

        if (need_thermo) {
          const double ke = h->compute_ke_sync();
          const double etot = w.pe + ke;
          w.ke = ke;
          w.temp = 2.0 * ke / (static_cast<double>(w.ndof) * gmd::kBoltzEv);
          if (in_prod) {
            w.prod_etot_min = std::min(w.prod_etot_min, etot);
            w.prod_etot_max = std::max(w.prod_etot_max, etot);
            ++w.prod_thermo_samples;
          }
        }
      }
    }

    for (int32_t b = 0; b < B; ++b) {
      GMD_CUDA_TRY(cudaStreamSynchronize(ws[b].h->stream));
    }
    const double wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prod_start).count();
    const double ms_step =
        (steps > 0) ? (wall_s * 1000.0 / static_cast<double>(steps)) : 0.0;
    const double ns_day =
        (wall_s > 0.0 && steps > 0)
            ? (static_cast<double>(steps) * dt_fs * 1e-6 * 86400.0 / wall_s)
            : 0.0;

    if (out_results) {
      for (int32_t b = 0; b < B; ++b) {
        auto& w = ws[b];
        auto* h = w.h;
        const int32_t n_real = std::max<int32_t>(1, h->nlocal - h->n_vsites);
        gmd_stage_result_t r{};
        r.steps_completed = steps;
        r.rebuilds = w.rebuilds;
        r.wall_seconds = wall_s;
        r.ms_per_step = ms_step;
        r.ns_per_day = ns_day;
        r.final_pe_ev = w.pe;
        r.final_ke_ev = w.ke;
        r.final_temp_k = w.temp;
        r.final_volume_ang3 = h->cell.volume();
        r.nve_drift_mev_per_atom =
            (w.prod_thermo_samples >= 2)
                ? ((w.prod_etot_max - w.prod_etot_min) / static_cast<double>(n_real) * 1000.0)
                : 0.0;
        for (int a = 0; a < 3; ++a) {
          r.final_box_ang[a] = h->box[a];
          r.final_tilt_ang[a] = h->tilt[a];
        }
        out_results[b] = r;
      }
    }
    return 0;
#else
    (void)out_results;
    throw std::runtime_error(kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    g_last_global_error = ex.what();
    if (handles && handles[0]) handles[0]->last_error = ex.what();
    return 1;
  }
}

}  // extern "C"
