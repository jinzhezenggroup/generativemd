// SPDX-License-Identifier: GPL-3.0-or-later
// Shared internal engine state and cross-TU declarations for `libgmd_core`.
//
// Splits the core MD engine across 5 pure-C++17 translation units:
//   - `gmd_engine_core.cpp`  : lifecycle, grid/neighbor/constraint/potential evaluation, create
//   - `gmd_md_loop.cpp`      : GPU FIRE/CG/L-BFGS minimization, MD loop, graph capture, barostat
//   - `gmd_nemd_cv.cpp`      : GPU thermal NEMD, steered/umbrella CV, enhanced sampling DAG
//   - `gmd_qmmm_batch.cpp`   : DPRc halo, GPU APCE QM/MM, batched multi-window QM/MM lockstep MD
//   - `gmd_engine_c_api.cpp` : thin `extern "C"` C ABI wrappers exported by `libgmd_core.so`

#ifndef GENERATIVEMD_GMD_ENGINE_INTERNAL_HPP
#define GENERATIVEMD_GMD_ENGINE_INTERNAL_HPP

#include "generativemd/gmd_c_api.h"
#include "gmd_cell.hpp"
#include "gmd_internal.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifdef GMD_HAS_GPU
#include <generativeqc/c_api/mlip_cuda.h>

#include "gmd_device_runtime.hpp"
#include "gmd_dynamic_library.hpp"
#include "gmd_nb_cluster.hpp"
#include "gmd_nb_water.hpp"
#include "gmd_pme.hpp"
#include "gmd_qmmm.hpp"

#define GMD_CUDA_TRY(call) gmd::dev::check_status_at((call), "engine", __FILE__, __LINE__)
#endif

namespace gmd {

struct CpuEngine;

inline constexpr const char* kNoCudaBuildMsg =
    "CUDA backend was not enabled in this CPU-only build of libgmd_core";

#ifdef GMD_HAS_GPU
// Move-only handle for a dynamically loaded GQC MLIP CUDA shared library and its
// optional subset sub-engine or DPRc center-group halo buffers.
// `dl` is declared BEFORE the opaque C ABI handles so `close()` always destroys
// `handle` before unloading the shared object.
struct LoadedBundle {
  gmd::dev::DynamicLibrary dl;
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

  LoadedBundle() = default;
  LoadedBundle(LoadedBundle&&) noexcept = default;
  LoadedBundle& operator=(LoadedBundle&&) noexcept = default;
  LoadedBundle(const LoadedBundle&) = delete;
  LoadedBundle& operator=(const LoadedBundle&) = delete;

  void close();
};
#endif

}  // namespace gmd

// Global-namespace opaque struct backing `gmd_engine_handle_t` (declared in `gmd_abi.h`).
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

  double ghost_rcut = 0.0;       // max cutoff across all models + nonbonded
  double engine_csr_rcut = 0.0;  // max cutoff requiring engine CSR
  bool need_engine_csr = false;
  bool single_model_direct_types = false;
  int32_t n_vsites = 0;

  void sync_cell() { cell = gmd::GmdBox::make(lo, box, tilt, pbc); }

  void sync_arrays_from_cell() {
    for (int a = 0; a < 3; ++a) lo[a] = cell.lo[a];
    box[0] = cell.lx;
    box[1] = cell.ly;
    box[2] = cell.lz;
    tilt[0] = cell.xy;
    tilt[1] = cell.xz;
    tilt[2] = cell.yz;
  }

#ifdef GMD_HAS_GPU
  int32_t n_img[3] = {0, 0, 0};
  int32_t nc[3] = {1, 1, 1};
  double cell_origin[3] = {};
  double inv_cell_h[3] = {};

  std::vector<gmd::LoadedBundle> models;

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
  gmd::dev::Vec4f* d_cell_x4 = nullptr;

  // Ghost metadata [cap_ghosts]
  int32_t* d_ghost_owner = nullptr;
  gmd::dev::Vec4i* d_ghost_shift = nullptr;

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
  gmd::dev::StreamHandle pme_stream = nullptr;
  gmd::dev::StreamHandle bonded_stream = nullptr;
  gmd::dev::EventHandle ev_pme_start = nullptr;
  gmd::dev::EventHandle ev_pme_done = nullptr;
  gmd::dev::EventHandle ev_bonded_done = nullptr;
  gmd::dev::CapturedGraph topo_steady_graph;
  bool topo_steady_graph_dirty = true;
  bool topo_steady_graph_disabled = false;
  gmd::GmdBox topo_steady_graph_cell{};
  gmd::dev::CapturedGraph topo_whole_step_graph;
  bool topo_whole_step_dirty = true;
  bool topo_whole_step_disabled = false;
  int topo_whole_step_mode = -1;  // 0=NVE, 1=Langevin, 2=CSVR
  double topo_whole_step_dt = 0.0;
  double topo_whole_step_p1 = 0.0;
  double topo_whole_step_p2 = 0.0;
  uint64_t topo_whole_step_seed = 0;

  // Device-resident cell & effective half-skin^2 updated via a ~200-byte async H2D copy on
  // NPT barostat steps so `topo_whole_step_graph` never re-captures when the box rescales
  // between neighbor rebuilds.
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

  // Device scan scratch + device/pinned reduction scalars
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

  // Asynchronous thermo readback ring buffer ([pe, vir0..5, ke0..5]).
  static constexpr int kThermoRingSlots = 64;
  struct AsyncThermoSlot {
    gmd::dev::EventHandle ev = nullptr;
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
  gmd::dev::StreamHandle stream = nullptr;

  void upload_step_cell(double eff_hs_sq) {
    if (d_step_cell) {
      // Stage through a stack-local pageable struct: for ~176 bytes the runtime copies into
      // its host command buffer synchronously before returning, avoiding pinned-buffer races.
      GmdStepCellDev tmp{};
      tmp.cell = cell;
      tmp.eff_half_skin_sq = eff_hs_sq;
      gmd::dev::copy_h2d_async(d_step_cell, &tmp, 1, stream, "engine.step_cell");
    }
    if (coul_method == GMD_COUL_PME && pme.plans_ready && pme.mixed_precision) {
      pme.refresh_g_cache(cell, stream);
    }
  }

  void destroy_topo_graph() {
    topo_steady_graph.reset();
    topo_whole_step_graph.reset();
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

  bool has_constraints() const { return n_settle > 0 || n_clusters > 0; }

  int64_t constrained_ndof() const {
    const int32_t n_real = std::max<int32_t>(1, nlocal - n_vsites);
    const int64_t c_dof = 3LL * n_settle + static_cast<int64_t>(n_constraints);
    return std::max<int64_t>(1, 3LL * n_real - 3LL - c_dof);
  }

  // Core grid / capacity / neighbor / constraint / force methods (defined in `gmd_engine_core.cpp`)
  void update_box_grid();
  void snapshot_cell_hold();
  double compute_cell_shift_delta(bool& image_count_grew) const;
  void ensure_cub_cap(int32_t max_items);
  void ensure_cell_cap(int32_t ncells);
  void ensure_nall_cap(int32_t req_nall, bool preserve_local);
  void ensure_ghost_cap(int32_t req_ghosts);
  void ensure_edge_cap(int32_t req_edges);
  void rebuild_neighbors(bool solute_only = false);
  gqc_mlip_cuda_nlist_view_t make_view(const gmd::LoadedBundle& m, int32_t ago,
                                       bool compute_e, bool compute_v) const;
  void sync_vsites_and_ghosts_before_eval(const gmd::GmdBox* d_cell = nullptr);
  double compute_dispersion_lrc(double& vir_diag_add) const;
  bool apply_position_constraints(bool update_vel,
                                  double dt_ps,
                                  bool need_v,
                                  const gmd::GmdBox* d_cell = nullptr,
                                  bool fuse_skin_check = false,
                                  double half_skin_sq = 0.0,
                                  const double* d_half_skin_sq = nullptr);
  void apply_velocity_constraints(const gmd::GmdBox* d_cell = nullptr);
  void project_initial_positions();
  void evaluate_potential(int32_t ago, bool need_e, bool need_v, double* out_pe,
                          double* out_vir6);
  void evaluate_potential_async_ev(int32_t ago, bool need_e, bool need_v, double* d_ev7_accum,
                                   double& host_pe_out, double host_vir_out[6],
                                   bool* out_deferred_f32_merge = nullptr);
  void evaluate_potential_pre_qmmm(int32_t ago, bool need_e, bool need_v,
                                   double& pe_sum, double vir_sum[6], double& out_img_alpha,
                                   double* d_ev7_accum = nullptr,
                                   const gmd::GmdBox* d_cell = nullptr,
                                   bool* out_deferred_f32_merge = nullptr);
  void evaluate_potential_post_qmmm(bool need_e, bool need_v,
                                    const gmd::qmmm::QmEvalOutput* qout, double img_alpha,
                                    double& pe_sum, double vir_sum[6],
                                    double* d_ev7_accum = nullptr,
                                    const gmd::GmdBox* d_cell = nullptr);

  // MD helper reductions & velocity init (defined in `gmd_md_loop.cpp`)
  double compute_ke_sync();
  void compute_ke_tensor6_sync(double out6[6]);
  void compute_fire_metrics_sync(double out4[4]);
  void init_maxwell_boltzmann(double temp_k, uint64_t seed);

  // GPU APCE QM/MM pre-stage and force application (defined in `gmd_qmmm_batch.cpp`)
  void qmmm_prepare_gpu(double& out_img_alpha);
  void qmmm_apply_gpu(const gmd::qmmm::QmEvalOutput& qout, double img_alpha, double& pe_sum);
#endif  // GMD_HAS_GPU

  gmd_engine_t();
  ~gmd_engine_t();
  void destroy();
};

namespace gmd {

// Engine creation implementation (`gmd_engine_core.cpp`)
int32_t engine_create_impl(const gmd_system_desc_t* sys,
                           const gmd_potential_desc_t* pot,
                           const gmd_exec_options_t* opts,
                           gmd_engine_handle_t* out_handle);

#ifdef GMD_HAS_GPU
// GPU minimization + MD stage driver (`gmd_md_loop.cpp`)
void run_stage_gpu(gmd_engine_handle_t handle,
                   const gmd_stage_desc_t* stage,
                   gmd_stage_result_t& res);

// GPU thermal NEMD & single-CV stage drivers (`gmd_nemd_cv.cpp`)
void run_nemd_gpu(gmd_engine_handle_t handle,
                  const gmd_nemd_desc_t* desc,
                  double* out_bin_centers_ang,
                  double* out_bin_temp_k,
                  double* out_bin_counts,
                  double* out_flux_times_ps,
                  double* out_e_hot_ev,
                  double* out_e_cold_ev,
                  int64_t max_samples,
                  gmd_nemd_result_t* out_result);

void run_cv_stage_gpu(gmd_engine_handle_t handle,
                      const gmd_cv_stage_desc_t* desc,
                      double* out_cv_values,
                      double* out_target_values,
                      double* out_work_ev,
                      int64_t max_samples,
                      gmd_cv_stage_result_t* out_result);

// DPRc halo & QM/MM GPU initialization / evaluation / batched lockstep (`gmd_qmmm_batch.cpp`)
void init_dprc_bundle_gpu(gmd_engine_t& eng,
                          LoadedBundle& lb,
                          const gmd_model_bundle_t& mb);
void init_qmmm_gpu(gmd_engine_t& eng, const gmd_qmmm_desc_t& qm_desc);
void evaluate_dprc_model_gpu(gmd_engine_t& eng,
                             LoadedBundle& m,
                             bool need_e,
                             bool need_v,
                             double& pe_sum,
                             double vir_sum[6]);
int32_t batch_eval_qmmm_gpu(gmd_engine_handle_t* handles,
                            int32_t n_handles,
                            double* out_pe_ev,
                            double** out_forces_ev_ang);
int32_t batch_run_stage_qmmm_gpu(gmd_engine_handle_t* handles,
                                 int32_t n_handles,
                                 const gmd_stage_desc_t* stages,
                                 gmd_stage_result_t* out_results);
#endif  // GMD_HAS_GPU

// Universal CV DAG & enhanced sampling implementation for CPU/GPU (`gmd_nemd_cv.cpp`)
int32_t run_enhanced_dist_impl(gmd_engine_handle_t handle,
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
                               gmd_enhanced_result_t* out_result);

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_ENGINE_INTERNAL_HPP
