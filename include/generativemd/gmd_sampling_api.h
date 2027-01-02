// SPDX-License-Identifier: GPL-3.0-or-later
// Thermal Transport (NEMD), Enhanced Sampling (MetaD/OPES/ABF/GaMD/Umbrella/SMD), and PIMD C API.

#ifndef GENERATIVEMD_GMD_SAMPLING_API_H
#define GENERATIVEMD_GMD_SAMPLING_API_H

#include "generativemd/gmd_types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// GPU-Native Dual-Bath Thermal Transport (NEMD) & Single-CV Sampling
// ============================================================================
typedef struct gmd_nemd_desc_t {
  int32_t axis;              // Transport axis: 0=x, 1=y, 2=z
  int32_t geometry;          // GMD_NEMD_SYMMETRIC_PERIODIC or GMD_NEMD_FIXED_ENDS
  int32_t dynamic_slabs;     // 0=static group assignment (solids), 1=spatial coordinate (fluids)
  int32_t n_bins;            // Number of spatial temperature profile slabs (e.g. 20)
  double bath_width_frac;    // Fractional width of hot and cold thermostat slabs (e.g. 0.10)
  double fix_width_frac;     // Fractional width of each fixed end wall when geometry == FIXED_ENDS
  double temp_hot_k;         // Hot thermostat target temperature [K]
  double temp_cold_k;        // Cold thermostat target temperature [K]
  double tau_fs;             // Langevin thermostat coupling time [fs]
  double dt_fs;              // MD timestep [fs]
  int64_t warmup_steps;      // Steps to establish steady-state gradient prior to averaging
  int64_t production_steps;  // Production averaging steps
  int64_t sample_every;      // Binning & cumulative heat-work recording stride
  int64_t check_every;       // Neighbor-list skin check stride
  uint64_t seed;
  int32_t verbose;
  int64_t progress_every_steps;     // >0: emit progress every K steps in warmup & production (0 = quiet)
  gmd_progress_callback_fn progress_callback;  // nullable; if NULL, flushes progress line to stdout
  void* progress_user_data;         // nullable opaque pointer forwarded to progress_callback
} gmd_nemd_desc_t;

typedef struct gmd_nemd_result_t {
  int64_t n_samples_recorded;
  int64_t rebuilds;
  double wall_seconds;
  double ns_per_day;
  double heat_rate_ev_ps;         // Steady-state dQ/dt [eV/ps]
  double energy_imbalance_ratio;  // |dE_hot/dt + dE_cold/dt| / (dQ/dt)
  double heat_flux_w_m2;          // Cross-sectional heat flux J_q [W/m^2]
  double grad_temp_k_ang;         // Linear interior |dT/dz| [K/Angstrom]
  double kappa_w_mk;              // Thermal conductivity kappa [W/(m*K)]
} gmd_nemd_result_t;

typedef struct gmd_cv_stage_desc_t {
  int32_t cv_kind;      // GMD_CV_DISTANCE | GMD_CV_ANGLE | GMD_CV_DIHEDRAL
  int32_t atoms[4];     // 0-based atom indices (2, 3, or 4 atoms)
  double k_spring;      // Harmonic constant [eV/A^2 or eV/rad^2] for U = 0.5 * k * (xi - xi0)^2
  double target_start;  // Initial target xi0(0) [A or rad]
  double target_end;    // Final target xi0(steps) [A or rad] (== start for Umbrella, != for SMD)
  const char* ensemble;
  int64_t warmup_steps;
  int64_t production_steps;
  int64_t sample_every;
  int64_t check_every;
  double dt_fs;
  double temp_k;
  double tau_fs;
  uint64_t seed;
  int32_t verbose;
} gmd_cv_stage_desc_t;

typedef struct gmd_cv_stage_result_t {
  int64_t n_samples_recorded;
  int64_t rebuilds;
  double wall_seconds;
  double ns_per_day;
  double mean_cv;
  double total_work_ev;
} gmd_cv_stage_result_t;

int32_t gmd_engine_run_nemd(gmd_engine_handle_t handle,
                            const gmd_nemd_desc_t* desc,
                            double* out_bin_centers_ang,  // [n_bins]
                            double* out_bin_temp_k,       // [n_bins]
                            double* out_bin_counts,       // [n_bins]
                            double* out_flux_times_ps,    // nullable; [max_samples]
                            double* out_e_hot_ev,         // nullable; [max_samples]
                            double* out_e_cold_ev,        // nullable; [max_samples]
                            int64_t max_samples,
                            gmd_nemd_result_t* out_result);

int32_t gmd_engine_run_cv_stage(gmd_engine_handle_t handle,
                                const gmd_cv_stage_desc_t* desc,
                                double* out_cv_values,      // [max_samples]
                                double* out_target_values,  // nullable; [max_samples]
                                double* out_work_ev,        // nullable; [max_samples]
                                int64_t max_samples,
                                gmd_cv_stage_result_t* out_result);

// ============================================================================
// Universal Collective-Variable DAG & Enhanced Sampling Engine (`gmd_engine_run_enhanced`)
// ============================================================================
typedef struct gmd_cv_prim_desc_t {
  int32_t kind;                 // GMD_CV_*
  int32_t n_group_a;
  const int32_t* group_a;       // [n_group_a] 0-based atom indices (holds 2/3/4 atoms for dist/ang/dih)
  int32_t n_group_b;
  const int32_t* group_b;       // [n_group_b] 0-based atom indices (for COORDINATION / COM_DISTANCE)
  double r0_ang;                // Switching cutoff r0 [Angstrom] for COORDINATION
  int32_t nn_power;             // Numerator exponent n (default 6) for COORDINATION
  int32_t mm_power;             // Denominator exponent m (default 12) for COORDINATION
  const double* ref_positions;  // [3 * n_group_a] reference xyz [Angstrom] for GMD_CV_RMSD
} gmd_cv_prim_desc_t;

typedef struct gmd_macro_cv_desc_t {
  int32_t n_terms;
  const int32_t* prim_indices;  // [n_terms] indices into primitives array
  const double* weights;        // [n_terms] linear combination weights
  double offset;                // Constant shift c0
  int32_t is_periodic;          // 1 if periodic (e.g. single torsion [-pi, pi])
  double period;                // Period length (e.g. 2*pi)
} gmd_macro_cv_desc_t;

typedef struct gmd_bias_spec_t {
  int32_t kind;              // GMD_BIAS_*
  int32_t n_cvs;             // Number of macro-CVs coupled to this bias (0 for GaMD)
  const int32_t* cv_indices; // [n_cvs] indices into macro_cvs

  // Harmonic / SMD / Walls parameters ([n_cvs] each when applicable)
  const double* k_spring;
  const double* target_start;
  const double* target_end;
  const double* lower_wall;
  const double* upper_wall;

  // Metadynamics / WT-MetaD / OPES parameters
  const double* sigma;       // [n_cvs] Gaussian kernel widths
  double height_ev;          // Initial hill height w0 [eV] (MetaD)
  double bias_factor;        // Well-tempered gamma = (T + dT)/T (<=1 means standard non-WT MetaD)
  double barrier_ev;         // OPES barrier parameter Delta E [eV]
  int64_t pace_steps;        // Kernel deposition stride in MD steps

  // ABF 1D histogram grid parameters
  double grid_min;
  double grid_max;
  int32_t grid_bins;
  int32_t full_samples;      // Smooth ramp threshold N_full (default 100)

  // GaMD parameters
  double sigma0_ev;          // Upper bound on boost std-dev (default 6 * k_B * T)
  int64_t search_steps;      // Initial statistics collection steps before activating GaMD boost
} gmd_bias_spec_t;

typedef struct gmd_enhanced_desc_t {
  int32_t n_primitives;
  const gmd_cv_prim_desc_t* primitives;
  int32_t n_macro_cvs;
  const gmd_macro_cv_desc_t* macro_cvs;
  int32_t n_biases;
  const gmd_bias_spec_t* biases;

  const char* ensemble;      // "nvt_langevin" | "nvt_csvr" | "nve"
  int64_t warmup_steps;
  int64_t production_steps;
  int64_t sample_every;
  int64_t check_every;
  double dt_fs;
  double temp_k;
  double tau_fs;
  uint64_t seed;
  const char* traj_path;
  int64_t traj_every;
  int32_t verbose;
} gmd_enhanced_desc_t;

typedef struct gmd_enhanced_result_t {
  int64_t n_samples_recorded;
  int64_t n_kernels_deposited;
  int64_t rebuilds;
  double wall_seconds;
  double ns_per_day;
  double total_work_ev;
  double mean_bias_ev;
  double gamd_k_ev_inv;
  double gamd_thresh_ev;
} gmd_enhanced_result_t;

int32_t gmd_engine_run_enhanced(gmd_engine_handle_t handle,
                                const gmd_enhanced_desc_t* desc,
                                double* out_times_ps,        // nullable; [max_samples]
                                double* out_cv_trace,        // nullable; [max_samples * n_macro_cvs]
                                double* out_bias_ev,         // nullable; [max_samples]
                                double* out_pot_ev,          // nullable; [max_samples]
                                int64_t max_samples,
                                double* out_kernel_centers,  // nullable; [max_kernels * n_bias_cvs]
                                double* out_kernel_heights,  // nullable; [max_kernels]
                                int64_t max_kernels,
                                double* out_abf_centers,     // nullable; [abf_bins]
                                double* out_abf_mean_force,  // nullable; [abf_bins]
                                double* out_abf_pmf_ev,      // nullable; [abf_bins]
                                int32_t abf_bins,
                                gmd_enhanced_result_t* out_result);

// Multi-Node Multiple-Walker Enhanced Sampling (WT-MetaD, MetaD, OPES, ABF) across `walker_comm`.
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
                                     gmd_enhanced_result_t* out_result);

// ============================================================================
// Ring-Polymer Path-Integral Molecular Dynamics (`PIMD` / `RPMD` / `TRPMD` / `CMD`)
// ============================================================================
typedef struct gmd_pimd_desc_t {
  int32_t n_beads;             // Number of imaginary-time Trotter beads P (>= 1)
  int32_t mode;                // GMD_PIMD_THERMOSTATTED | RPMD | TRPMD | CMD
  double temp_k;               // Physical target temperature T [K] (ring polymer runs at P * T)
  double dt_fs;                // Integration timestep [fs]
  double tau_centroid_fs;      // Centroid thermostat relaxation time [fs] (for PIMD)
  double cmd_adiabatic_gamma;  // PA-CMD frequency separation factor gamma_ad (default 4.0)
  int32_t pile_global_centroid;// 1 = Bussi stochastic global centroid KE thermostat (PILE-G)
  const char* backend;         // "auto" | "cuda" | "cpu"
  int32_t n_devices;           // Number of GPU device ordinals in `device_ids` (0 = auto)
  const int32_t* device_ids;   // nullable; distributes beads across GPUs `device_ids[b % n_devices]`
  int32_t threads_per_bead;    // OpenMP threads per bead when backend == "cpu"
  uint64_t seed;
} gmd_pimd_desc_t;

typedef struct gmd_pimd_result_t {
  int64_t steps_completed;
  int64_t n_samples_recorded;
  double wall_seconds;
  double ns_per_day;
  double mean_potential_ev;                  // < 1/P sum_j V(q^(j)) > [eV]
  double mean_quantum_ke_virial_ev;          // Centroid-virial quantum kinetic energy <K_cv> [eV]
  double mean_quantum_ke_prim_ev;            // Primitive quantum kinetic energy <K_prim> [eV]
  double mean_quantum_total_ev;              // <K_cv + V_bar> [eV] (includes Zero-Point Energy!)
  double mean_radius_of_gyration_ang;        // Mean imaginary-time bead spread R_g [Angstrom]
  double rp_hamiltonian_drift_mev_per_atom;  // Ring-polymer H_P conservation drift (for RPMD)
} gmd_pimd_result_t;

int32_t gmd_pimd_create(const gmd_system_desc_t* sys,
                        const gmd_potential_desc_t* pot,
                        const gmd_pimd_desc_t* desc,
                        gmd_pimd_handle_t* out_handle);

// Multi-Node Distributed Ring-Polymer PIMD/RPMD/TRPMD/PA-CMD across `bead_comm` ranks.
int32_t gmd_pimd_create_dist(const gmd_system_desc_t* sys,
                             const gmd_potential_desc_t* pot,
                             const gmd_pimd_desc_t* desc,
                             gmd_comm_handle_t bead_comm,
                             gmd_pimd_handle_t* out_handle);

void gmd_pimd_destroy(gmd_pimd_handle_t handle);

int32_t gmd_pimd_run(gmd_pimd_handle_t handle,
                     int64_t warmup_steps,
                     int64_t production_steps,
                     int64_t sample_every,
                     const char* centroid_traj_path,  // nullable; .extxyz or .dcd
                     int64_t traj_every,
                     double* out_times_ps,            // nullable; [max_samples]
                     double* out_pot_ev,              // nullable; [max_samples]
                     double* out_ke_virial_ev,        // nullable; [max_samples]
                     double* out_ke_prim_ev,          // nullable; [max_samples]
                     double* out_rg_ang,              // nullable; [max_samples]
                     double* out_rp_ham_ev,           // nullable; [max_samples]
                     int64_t max_samples,
                     int32_t verbose,
                     gmd_pimd_result_t* out_result);

int32_t gmd_pimd_get_centroid_positions(gmd_pimd_handle_t handle, double* out_xyz);
int32_t gmd_pimd_get_bead_positions(gmd_pimd_handle_t handle, int32_t bead_idx, double* out_xyz);
int32_t gmd_pimd_set_bead_positions(gmd_pimd_handle_t handle, int32_t bead_idx, const double* xyz);
const char* gmd_pimd_last_error(gmd_pimd_handle_t handle);

#ifdef __cplusplus
}
#endif

#endif /* GENERATIVEMD_GMD_SAMPLING_API_H */
