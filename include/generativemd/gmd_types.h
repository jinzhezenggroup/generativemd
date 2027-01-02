// SPDX-License-Identifier: GPL-3.0-or-later
// Core C data descriptors for GenerativeMD systems, potentials, topologies, QM/MM, and stages.

#ifndef GENERATIVEMD_GMD_TYPES_H
#define GENERATIVEMD_GMD_TYPES_H

#include "generativemd/gmd_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct gmd_system_desc_t {
  int32_t n_atoms;
  int32_t n_species;
  const char* const* species_names;  // [n_species], e.g. {"O", "H"}
  const int32_t* atom_species;       // [n_atoms] in [0..n_species-1]
  const double* masses;              // [n_atoms] in amu (g/mol)
  const double* positions;           // [3 * n_atoms] in Angstrom
  const double* velocities;          // nullable; [3 * n_atoms] in Angstrom/ps
  const int32_t* atom_ids;           // nullable; [n_atoms] 1-based tags
  double lo[3];                      // box origin in Angstrom
  double box[3];                     // diagonal box lengths (lx, ly, lz) in Angstrom
  int32_t pbc[3];                    // {1, 1, 1} for 3D periodic
  double tilt[3];                    // LAMMPS upper-triangular tilt factors (xy, xz, yz) in Angstrom
} gmd_system_desc_t;

typedef struct gmd_model_bundle_t {
  const char* so_path;
  const char* weights_path;     // nullable (auto-discovers <stem>.weights.bin next to .so)
  double scale;                 // energy/force/virial multiplier when has_scale != 0 (e.g. lambda or -1.0)
  int32_t has_scale;            // 0 = 1.0 (default), 1 = apply `scale` (supports fractional, 0, or negative)
  int32_t n_active_atoms;       // 0 = all atoms; >0 = restrict to active_atoms[0..n_active_atoms-1] (pair_style hybrid / ML-MM)
  const int32_t* active_atoms;  // nullable; 0-based local atom indices active in this sub-potential
  // Optional dynamic DPRc halo around `active_atoms` (0 = disabled; 1 = dynamic center_group halo)
  int32_t dprc_mode;
  double dprc_env_cutoff;          // halo cutoff in Angstrom (<=0 defaults to model rcut)
  const int32_t* dprc_atom_types;  // nullable; [n_atoms] model type index per system atom (<0 skips atom, e.g. virtual M-site)
} gmd_model_bundle_t;

// Optional classical molecular topology & nonbonded terms (AMBER / GROMACS / hybrid MM+MLIP).
typedef struct gmd_topology_desc_t {
  // Harmonic bonds: E = 0.5 * k * (r - r0)^2
  int32_t n_bonds;
  const int32_t* bond_atoms;  // [2 * n_bonds]: (i, j) 0-based
  const double* bond_params;  // [2 * n_bonds]: (k_ev_ang2, r0_ang)

  // Harmonic angles: E = 0.5 * k * (theta - theta0)^2 (j is central vertex)
  int32_t n_angles;
  const int32_t* angle_atoms;  // [3 * n_angles]: (i, j, k) 0-based
  const double* angle_params;  // [2 * n_angles]: (k_ev_rad2, theta0_rad)

  // Periodic proper/improper dihedrals: E = k * (1 + cos(n * phi - phase))
  int32_t n_dihedrals;
  const int32_t* dihedral_atoms;  // [4 * n_dihedrals]: (i, j, k, l) 0-based
  const double* dihedral_params;  // [3 * n_dihedrals]: (k_ev, n_periodicity, phase_rad)

  // Optional nonbonded LJ 12-6 + DSF Coulomb
  int32_t enable_nonbonded;
  double nb_rcut_ang;     // e.g. 9.0 - 12.0 Angstrom
  double coul_alpha;      // DSF damping alpha in 1/Angstrom (e.g. 0.20)
  int32_t comb_rule;      // GMD_COMB_RULE_*
  const double* charges;  // [n_atoms] in elementary charge e
  const double* sigma;    // [n_atoms] in Angstrom
  const double* epsilon;  // [n_atoms] in eV

  // Excluded pairs (1-2, 1-3, and 1-4 pairs skipped from bulk CSR nonbonded loop)
  int32_t n_exclusions;
  const int32_t* excl_pairs;  // [2 * n_exclusions]: (i, j) 0-based

  // Explicit 1-4 scaled pairs evaluated via minimum image
  int32_t n_pairs14;
  const int32_t* pairs14_atoms;  // [2 * n_pairs14]: (i, j) 0-based
  const double* pairs14_scales;  // [2 * n_pairs14]: (scale_lj, scale_qq)

  // Long-range electrostatics & dispersion tail options (0/default = DSF, no LRC)
  int32_t coul_method;       // GMD_COUL_DSF (0) or GMD_COUL_PME (1)
  double pme_grid_spacing;   // PME FFT mesh spacing in Angstrom (<=0 defaults to 1.0 A)
  int32_t disp_lrc;          // 1 = analytical isotropic long-range LJ dispersion tail correction

  // Optional NBFix pair-specific LJ override table (0 = standard combination rules)
  int32_t n_lj_types;
  const int32_t* atom_lj_types;    // [n_atoms] in [0..n_lj_types-1]
  const double* lj_sigma_table;    // [n_lj_types * n_lj_types] in Angstrom
  const double* lj_epsilon_table;  // [n_lj_types * n_lj_types] in eV

  // Optional massless virtual sites (placed before force eval, projected back via Jacobian)
  int32_t n_vsites;
  const int32_t* vsite_types;   // [n_vsites]: GMD_VSITE_*
  const int32_t* vsite_atoms;   // [4 * n_vsites]: (v, p0, p1, p2) 0-based
  const double* vsite_params;   // [2 * n_vsites]: (w1, w2)

  // Nonbonded LJ functional form (0 = GMD_LJ_12_6, 1 = GMD_LJ_9_6 Class-II)
  int32_t lj_form;

  // CHARMM Urey-Bradley 1-3 harmonic distance terms: E = 0.5 * k * (r_ik - r0)^2
  int32_t n_urey_bradley;
  const int32_t* ub_atoms;   // [2 * n_urey_bradley]: (i, k) 0-based
  const double* ub_params;   // [2 * n_urey_bradley]: (k_ev_ang2, r0_ang)

  // CHARMM harmonic improper torsions: E = 0.5 * k * (psi - psi0)^2
  int32_t n_impropers;
  const int32_t* improper_atoms;   // [4 * n_impropers]: (i, j, k, l) 0-based
  const double* improper_params;   // [2 * n_impropers]: (k_ev_rad2, psi0_rad)

  // CHARMM 2D backbone CMAP torsion-torsion grid corrections
  int32_t n_cmaps;
  int32_t n_cmap_tables;
  int32_t cmap_grid_dim;       // e.g. 24 (15-deg grid over [-pi, pi))
  const int32_t* cmap_atoms;   // [9 * n_cmaps]: (i1,j1,k1,l1, i2,j2,k2,l2, map_id)
  const double* cmap_tables;   // [n_cmap_tables * cmap_grid_dim * cmap_grid_dim] in eV

  // Class-II (COMPASS / PCFF) anharmonic quartic bonds: E = k2*dr^2 + k3*dr^3 + k4*dr^4
  int32_t n_quartic_bonds;
  const int32_t* qbond_atoms;   // [2 * n_quartic_bonds]: (i, j) 0-based
  const double* qbond_params;   // [4 * n_quartic_bonds]: (r0_ang, k2, k3, k4)

  // Class-II (COMPASS / PCFF) bond-angle cross terms around central vertex j:
  //   E = [k_ba1 * (r_ij - r10) + k_ba2 * (r_kj - r20)] * (theta_ijk - theta0)
  int32_t n_bond_angle_cross;
  const int32_t* ba_atoms;      // [3 * n_bond_angle_cross]: (i, j, k) 0-based
  const double* ba_params;      // [5 * n_bond_angle_cross]: (r10, r20, theta0, k_ba1, k_ba2)

  // Holonomic rigid water triangles solved analytically via SETTLE (Miyamoto & Kollman 1992)
  int32_t n_settle;
  const int32_t* settle_atoms;   // [3 * n_settle]: (O, H1, H2) 0-based
  const double* settle_params;   // [2 * n_settle]: (r_OH_ang, r_HH_ang)

  // Holonomic covalent bond distance constraints solved via coupled-cluster RATTLE/SHAKE
  int32_t n_constraints;
  const int32_t* constraint_atoms;   // [2 * n_constraints]: (i, j) 0-based
  const double* constraint_dists;    // [n_constraints]: d_ij [Angstrom]

  // Optional mixed-precision short-range nonbonded evaluation (AMBER SPFP / OpenMM Mixed):
  // 0 = pure FP64 (default); 1 = FP64 coord diff + FP32 pair LJ/erfc + FP64 force/energy accum.
  int32_t mixed_precision;
} gmd_topology_desc_t;

// Optional native QM/MM electrostatic-embedding descriptor (APCE periodic PBC or open boundary).
// External QM engines (libxtbloom.so, libgenerativeqc.so) are loaded lazily via dlopen so
// libgmd_core.so preserves zero hard runtime dependencies.
typedef struct gmd_qmmm_desc_t {
  const char* engine;             // "xtbloom" or "generativeqc"
  const char* lib_path;           // nullable; explicit shared library path (else env / LD_LIBRARY_PATH)
  const char* method;             // e.g. "gfn2-xtb", "gfn1-xtb", or any GenerativeQC method/functional name
  const char* basis;              // nullable; GenerativeQC built-in basis name or MolSSI BSE .json path
  const char* aux_basis;          // nullable; GenerativeQC DF auxiliary basis name or .json path
  const char* df_mode;            // nullable; "none" | "cpu" | "cuda" | "auto"
  const char* precision;          // nullable; "fp64" | "auto"
  const char* initial_guess;      // nullable; "core" | "minao" | "huckel"
  const char* backend;            // nullable; "auto" | "cuda" | "cpu"
  int32_t device_id;              // CUDA device ordinal (default 0)
  int32_t charge;                 // net QM region charge in elementary charge e
  int32_t multiplicity;           // spin multiplicity 2S+1 (default 1)
  double etemp_k;                 // electronic temperature in K (xtbloom, default 300.0)
  int32_t max_iterations;         // SCF max iterations (<=0 -> engine default)
  double energy_tol;              // SCF energy tolerance in Hartree (<=0 -> engine default)
  double density_tol;             // SCF charge/density tolerance (<=0 -> engine default)
  double mm_hardness;             // xtbloom point-charge screening gamma in Hartree (<=0 -> GFN2/GFN1 H hardness default)
  double cutoff_ang;              // real-space MM embedding cutoff in Angstrom (<=0 -> all MM charges)
  int32_t periodic;               // 0 = non-periodic open boundary; 1 = APCE periodic PBC via PME + direct Ewald
  double image_alpha;             // direct-Ewald alpha in 1/Angstrom (<=0 -> 10 / V^(1/3))
  int32_t image_kmax[3];          // direct-Ewald integer kmax (<=0 -> {8, 8, 8})
  int32_t image_ksqmax;           // direct-Ewald max |k|^2 integer cutoff (<=0 -> 64)
  int32_t n_qm_atoms;             // number of real QM atoms
  const int32_t* qm_atoms;        // [n_qm_atoms] 0-based atom indices in system
  const int32_t* qm_atomic_numbers;  // [n_qm_atoms] atomic numbers Z (1..118)
  int32_t n_links;                // number of covalent QM-MM link-atom boundaries (0 if none)
  const int32_t* link_qm_atoms;   // [n_links] 0-based system indices of QM frontier atoms
  const int32_t* link_mm_atoms;   // [n_links] 0-based system indices of MM host atoms (must have q_MM == 0)
  int32_t link_atomic_number;     // atomic number of link atom (<=0 defaults to 1 = H)
  int32_t link_use_scale;         // 0 = fixed distance `link_distance`; 1 = scale factor `link_scale`
  double link_distance;           // fixed QM-L distance in Angstrom (<=0 defaults to 1.09)
  double link_scale;              // scale factor g = |r_L - r_Q| / |r_M - r_Q| (default 0.723)
} gmd_qmmm_desc_t;

typedef struct gmd_potential_desc_t {
  int32_t n_models;
  const gmd_model_bundle_t* models;     // [n_models] (may be 0 when topology or qmmm provides forces)
  const gmd_topology_desc_t* topology;  // nullable
  double skin_ang;                      // neighbor-list skin in Angstrom (default 1.0)
  const gmd_qmmm_desc_t* qmmm;          // nullable; optional native QM/MM electrostatic embedding
} gmd_potential_desc_t;

// Structured step-level progress event emitted periodically during long MD,
// minimization, or NEMD runs when `progress_every_steps > 0`.
typedef struct gmd_progress_event_t {
  const char* stage;        // Stage label (e.g. "equilibration", "warmup", "production", "minimize")
  int64_t step;             // Completed steps within the current stage (1..total_steps)
  int64_t total_steps;      // Total planned steps for the current stage
  double elapsed_seconds;   // Wall-clock seconds elapsed since the start of the current stage
  double steps_per_second;  // Throughput in completed steps per second
  double ns_per_day;        // Throughput in simulated ns/day (0.0 for adaptive-dt minimization)
  double eta_seconds;       // Estimated remaining wall-clock seconds for the current stage
} gmd_progress_event_t;

// Optional progress callback invoked every `progress_every_steps` steps and on stage completion.
// Return 0 to continue execution, or any non-zero value to abort the stage cleanly.
typedef int32_t (*gmd_progress_callback_fn)(const gmd_progress_event_t* event, void* user_data);

typedef struct gmd_stage_desc_t {
  const char* name;      // stage label (e.g. "equil_nvt")
  const char* ensemble;  // "minimize" | "nve" | "nvt_csvr" | "nvt_langevin" | "npt_crescale"
  int64_t steps;
  int64_t warmup;
  double dt_fs;
  double temp_k;
  double tau_fs;
  double init_temp_k;              // <0: keep velocities; ==0: zero velocities; >0: Maxwell-Boltzmann
  double press_bar;                // target isotropic pressure in bar (for npt_crescale)
  double tau_p_fs;                 // barostat relaxation time in fs (default 1000.0)
  double compressibility_bar_inv;  // isothermal compressibility in 1/bar (default 4.5e-5)
  double fmax_ev_ang;              // convergence threshold max|F_i| for "minimize" (default 0.05)
  double max_step_ang;             // max per-step atom displacement in minimize (default 0.1)
  uint64_t seed;
  int64_t thermo_every;
  int64_t check_every;
  int32_t compute_virial;
  const char* traj_path;           // nullable; supports .extxyz / .xyz and binary .dcd
  int64_t traj_every;
  int32_t traj_append;
  const char* dump_forces_path;    // nullable; writes step-end forces "id fx fy fz"
  int32_t verbose;
  int32_t barostat_mode;            // GMD_BARO_ISOTROPIC..GMD_BARO_TRICLINIC
  int32_t has_press_tensor;         // 0 = use scalar press_bar; 1 = use press_target6_bar
  double press_target6_bar[6];      // {Pxx, Pyy, Pzz, Pxy, Pxz, Pyz} in bar
  double surface_tension_bar_ang;   // Optional total box surface tension gamma in bar*A (1 mN/m = 100 bar*A)
  const char* min_style;            // nullable/"fire" | "cg" | "lbfgs" (for minimize stages)
  int32_t relax_cell_mask[6];       // {xx, yy, zz, xy, xz, yz}: 0=fixed, 1=relax (`fix box/relax`)
  int32_t relax_cell_couple;        // 0=aniso/none, 1=iso, 2=xy
  double pmax_bar;                  // cell stress convergence tolerance in bar (<=0 defaults to 1.0)
  int32_t lbfgs_memory;             // L-BFGS history depth m (<=0 defaults to 10)
  int64_t progress_every_steps;     // >0: emit progress every K steps and at stage end (0 = quiet)
  gmd_progress_callback_fn progress_callback;  // nullable; if NULL, flushes progress line to stdout
  void* progress_user_data;         // nullable opaque pointer forwarded to progress_callback
} gmd_stage_desc_t;

typedef struct gmd_stage_result_t {
  int64_t steps_completed;
  int64_t rebuilds;
  double wall_seconds;
  double ms_per_step;
  double ns_per_day;
  double final_pe_ev;
  double final_ke_ev;
  double final_temp_k;
  double final_press_bar;
  double final_fmax_ev_ang;
  double final_volume_ang3;
  double nve_drift_mev_per_atom;
  double virial6_ev[6];
  int32_t converged;           // 1 if minimize hit fmax_ev_ang
  double final_press6_bar[6];  // {Pxx, Pyy, Pzz, Pxy, Pxz, Pyz} in bar
  double final_box_ang[3];     // {lx, ly, lz} in Angstrom
  double final_tilt_ang[3];    // {xy, xz, yz} in Angstrom
} gmd_stage_result_t;

typedef struct gmd_exec_options_t {
  const char* backend;  // nullable/"auto" (CUDA if available else CPU), "cuda", or "cpu"
  int32_t num_threads;  // OpenMP thread count for CPU backend (<=0 uses omp_get_max_threads())
  int32_t device_id;    // CUDA device ordinal for single-GPU backend (default 0)
} gmd_exec_options_t;

#ifdef __cplusplus
}
#endif

#endif /* GENERATIVEMD_GMD_TYPES_H */
