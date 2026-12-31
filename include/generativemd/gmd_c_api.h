// SPDX-License-Identifier: GPL-3.0-or-later
// Public C ABI for GenerativeMD's zero-dependency GPU-resident MD core (libgmd_core.so).
//
// Consumed identically by:
//   1. The standalone HPC executable `gmd` (`srun gmd run sim.toml` / `gmd --model ...`)
//   2. The Python-First `generativemd.Simulation` API via ctypes (zero per-step Python loop)

#ifndef GENERATIVEMD_GMD_C_API_H
#define GENERATIVEMD_GMD_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GMD_C_API_VERSION 1u

enum {
  GMD_COMB_RULE_LORENTZ_BERTHELOT = 0,  // AMBER, CHARMM & GROMACS comb-rule 2
  GMD_COMB_RULE_GEOMETRIC = 1,          // OPLS-AA & GROMACS comb-rule 3
  GMD_COMB_RULE_SIXTHPOWER = 2          // Class-II (COMPASS / PCFF) Waldman-Hagler 6th-power
};

enum {
  GMD_LJ_12_6 = 0,  // Standard Lennard-Jones 12-6: 4*eps*((sig/r)^12 - (sig/r)^6)
  GMD_LJ_9_6 = 1    // Class-II (COMPASS / PCFF) LJ 9-6: eps*(2*(sig/r)^9 - 3*(sig/r)^6)
};

enum {
  GMD_COUL_DSF = 0,  // Wolf / Fennell damped-shifted-force Coulomb
  GMD_COUL_PME = 1   // Smooth Particle-Mesh Ewald (cuFFT B-spline on GPU, exact Ewald on CPU)
};

enum {
  GMD_VSITE_COLINEAR = 1,  // 2-body colinear along (p0 - p1) at distance w1 (e.g. halogen sigma-hole)
  GMD_VSITE_BISECTOR = 2,  // 3-body unit bisector of (p0-p1, p0-p2) at distance w1 (DMFF vsite)
  GMD_VSITE_LINEAR3 = 3    // 3-body linear combination r0 + w1*(r1-r0) + w2*(r2-r0) (TIP4P/OPC M-site)
};

enum {
  GMD_NEMD_SYMMETRIC_PERIODIC = 0,  // Hot slab at 0.25*L, Cold slab at 0.75*L (2 symmetric paths)
  GMD_NEMD_FIXED_ENDS = 1           // Fixed walls at ends + Hot/Cold baths (1 unidirectional path)
};

enum {
  GMD_CV_DISTANCE = 0,      // Minimum-image pair distance r_ij [Angstrom]
  GMD_CV_ANGLE = 1,         // Bond angle theta_ijk [radian]
  GMD_CV_DIHEDRAL = 2,      // Periodic torsion angle phi_ijkl [radian]
  GMD_CV_COORDINATION = 3,  // Smooth rational coordination number S_AB
  GMD_CV_COM_DISTANCE = 4,  // Mass-weighted center-of-mass distance |R_A - R_B| [Angstrom]
  GMD_CV_GYRATION = 5,      // Mass-weighted radius of gyration R_g [Angstrom]
  GMD_CV_RMSD = 6           // Optimal Kabsch-aligned minimum RMSD to reference [Angstrom]
};

enum {
  GMD_BIAS_NONE = 0,
  GMD_BIAS_HARMONIC = 1,  // Static / moving harmonic restraint (Umbrella & SMD)
  GMD_BIAS_WALLS = 2,     // Lower + upper half-harmonic confining walls
  GMD_BIAS_METAD = 3,     // Standard & Well-Tempered Metadynamics (1D..ND)
  GMD_BIAS_OPES = 4,      // On-the-fly Probability Enhanced Sampling (Invernizzi-Parrinello)
  GMD_BIAS_ABF = 5,       // Adaptive Biasing Force (Darve-Pohorille with Jacobian correction)
  GMD_BIAS_GAMD = 6       // CV-free Gaussian Accelerated MD potential-energy boost
};

enum {
  GMD_PIMD_THERMOSTATTED = 0,  // Equilibrium PIMD with PILE-L / PILE-G mode thermostat
  GMD_PIMD_RPMD = 1,           // Microcanonical Ring-Polymer MD (Craig & Manolopoulos 2004)
  GMD_PIMD_TRPMD = 2,          // Thermostatted RPMD (Rossi, Ceriotti & Manolopoulos 2014)
  GMD_PIMD_CMD = 3             // Partially Adiabatic Centroid MD (Hone, Rossky & Voth 2006)
};

enum {
  GMD_BARO_ISOTROPIC = 0,      // Scalar mu from Tr(P)/3
  GMD_BARO_SEMIISOTROPIC = 1,  // Coupled xy from (Pxx+Pyy)/2 + independent z (+ optional surface tension)
  GMD_BARO_ANISOTROPIC = 2,    // Independent diagonal mu_x, mu_y, mu_z from Pxx, Pyy, Pzz
  GMD_BARO_TRICLINIC = 3       // Full upper-triangular 3x3 cell scaling from 6-component P tensor
};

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
  int32_t converged;  // 1 if minimize hit fmax_ev_ang
  double final_press6_bar[6];  // {Pxx, Pyy, Pzz, Pxy, Pxz, Pyz} in bar
  double final_box_ang[3];     // {lx, ly, lz} in Angstrom
  double final_tilt_ang[3];    // {xy, xz, yz} in Angstrom
} gmd_stage_result_t;

typedef struct gmd_exec_options_t {
  const char* backend;  // nullable/"auto" (CUDA if available else CPU), "cuda", or "cpu"
  int32_t num_threads;  // OpenMP thread count for CPU backend (<=0 uses omp_get_max_threads())
  int32_t device_id;    // CUDA device ordinal for single-GPU backend (default 0)
} gmd_exec_options_t;

typedef struct gmd_engine_t* gmd_engine_handle_t;
typedef struct gmd_dd_engine_t* gmd_dd_engine_handle_t;

uint32_t gmd_api_version(void);
int32_t gmd_has_cuda(void);

int32_t gmd_engine_create(const gmd_system_desc_t* sys,
                          const gmd_potential_desc_t* pot,
                          gmd_engine_handle_t* out_handle);

int32_t gmd_engine_create_ex(const gmd_system_desc_t* sys,
                             const gmd_potential_desc_t* pot,
                             const gmd_exec_options_t* opts,
                             gmd_engine_handle_t* out_handle);

const char* gmd_engine_backend(gmd_engine_handle_t handle);
int32_t gmd_engine_num_threads(gmd_engine_handle_t handle);

void gmd_engine_destroy(gmd_engine_handle_t handle);

int32_t gmd_engine_eval(gmd_engine_handle_t handle,
                        double* out_pe_ev,
                        double* out_forces_ev_ang,  // nullable; [3 * n_atoms]
                        double* out_virial6_ev);    // nullable; [6]

int32_t gmd_engine_run_stage(gmd_engine_handle_t handle,
                             const gmd_stage_desc_t* stage,
                             gmd_stage_result_t* out_result);

int32_t gmd_engine_n_atoms(gmd_engine_handle_t handle);
int32_t gmd_engine_get_positions(gmd_engine_handle_t handle, double* out_xyz);
int32_t gmd_engine_set_positions(gmd_engine_handle_t handle, const double* xyz);
int32_t gmd_engine_get_velocities(gmd_engine_handle_t handle, double* out_vel);
int32_t gmd_engine_set_velocities(gmd_engine_handle_t handle, const double* vel);
int32_t gmd_engine_get_forces(gmd_engine_handle_t handle, double* out_forces);
int32_t gmd_engine_get_box(gmd_engine_handle_t handle, double out_lo[3], double out_box[3]);
int32_t gmd_engine_set_box(gmd_engine_handle_t handle, const double lo[3], const double box[3]);
int32_t gmd_engine_get_cell(gmd_engine_handle_t handle,
                            double out_lo[3],
                            double out_box[3],
                            double out_tilt[3]);
int32_t gmd_engine_set_cell(gmd_engine_handle_t handle,
                            const double lo[3],
                            const double box[3],
                            const double tilt[3]);

const char* gmd_engine_last_error(gmd_engine_handle_t handle);

// ============================================================================
// GPU-Native Dual-Bath Thermal Transport (NEMD) & Collective-Variable Sampling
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
  int32_t cv_kind;     // GMD_CV_DISTANCE | GMD_CV_ANGLE | GMD_CV_DIHEDRAL
  int32_t atoms[4];    // 0-based atom indices (2, 3, or 4 atoms)
  double k_spring;     // Harmonic constant [eV/A^2 or eV/rad^2] for U = 0.5 * k * (xi - xi0)^2
  double target_start; // Initial target xi0(0) [A or rad]
  double target_end;   // Final target xi0(steps) [A or rad] (== start for Umbrella, != for SMD)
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
// Multi-GPU Spatial Domain Decomposition Engine (`gmd_dd_engine_*`)
// ============================================================================
// Spatial decomposition requires an orthorhombic cell, including for one domain.
int32_t gmd_dd_engine_create(const gmd_system_desc_t* sys,
                             const gmd_potential_desc_t* pot,
                             int32_t n_domains,
                             const int32_t* device_ids,  // nullable; [n_domains] CUDA device IDs
                             gmd_dd_engine_handle_t* out_handle);

void gmd_dd_engine_destroy(gmd_dd_engine_handle_t handle);

int32_t gmd_dd_engine_eval(gmd_dd_engine_handle_t handle,
                           double* out_pe_ev,
                           double* out_forces_ev_ang,
                           double* out_virial6_ev);

int32_t gmd_dd_engine_run_stage(gmd_dd_engine_handle_t handle,
                                const gmd_stage_desc_t* stage,
                                gmd_stage_result_t* out_result);

int32_t gmd_dd_engine_get_positions(gmd_dd_engine_handle_t handle, double* out_xyz);
int32_t gmd_dd_engine_set_positions(gmd_dd_engine_handle_t handle, const double* xyz);
int32_t gmd_dd_engine_get_velocities(gmd_dd_engine_handle_t handle, double* out_vel);
int32_t gmd_dd_engine_set_velocities(gmd_dd_engine_handle_t handle, const double* vel);
int32_t gmd_dd_engine_get_forces(gmd_dd_engine_handle_t handle, double* out_forces);
const char* gmd_dd_engine_last_error(gmd_dd_engine_handle_t handle);

// ============================================================================
// Universal Collective-Variable DAG & Enhanced Sampling Engine (`gmd_engine_run_enhanced`)
// ============================================================================
typedef struct gmd_cv_prim_desc_t {
  int32_t kind;              // GMD_CV_*
  int32_t n_group_a;
  const int32_t* group_a;    // [n_group_a] 0-based atom indices (holds 2/3/4 atoms for dist/ang/dih)
  int32_t n_group_b;
  const int32_t* group_b;    // [n_group_b] 0-based atom indices (for COORDINATION / COM_DISTANCE)
  double r0_ang;             // Switching cutoff r0 [Angstrom] for COORDINATION
  int32_t nn_power;          // Numerator exponent n (default 6) for COORDINATION
  int32_t mm_power;          // Denominator exponent m (default 12) for COORDINATION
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

// ============================================================================
// Ring-Polymer Path-Integral Molecular Dynamics (`PIMD` / `RPMD` / `TRPMD` / `CMD`)
// ============================================================================
typedef struct gmd_pimd_t* gmd_pimd_handle_t;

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
  double mean_potential_ev;          // < 1/P sum_j V(q^(j)) > [eV]
  double mean_quantum_ke_virial_ev;  // Centroid-virial quantum kinetic energy <K_cv> [eV]
  double mean_quantum_ke_prim_ev;    // Primitive quantum kinetic energy <K_prim> [eV]
  double mean_quantum_total_ev;      // <K_cv + V_bar> [eV] (includes Zero-Point Energy!)
  double mean_radius_of_gyration_ang;// Mean imaginary-time bead spread R_g [Angstrom]
  double rp_hamiltonian_drift_mev_per_atom; // Ring-polymer H_P conservation drift (for RPMD)
} gmd_pimd_result_t;

int32_t gmd_pimd_create(const gmd_system_desc_t* sys,
                        const gmd_potential_desc_t* pot,
                        const gmd_pimd_desc_t* desc,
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

// ============================================================================
// Multi-Node Distributed Communication Layer (`MPI` + Zero-Dependency `TCP`)
// & 2D Orthogonal Parallelism (`ReplicaGroup x SpatialGroup`)
// ============================================================================
typedef struct gmd_comm_t* gmd_comm_handle_t;
typedef struct gmd_dist_dd_t* gmd_dist_dd_handle_t;

typedef struct gmd_comm_desc_t {
  const char* backend;      // nullable/"auto" (MPI if active, TCP if WORLD_SIZE>1, else loopback),
                            // "mpi", "tcp", or "loopback"
  int32_t rank;             // <0: auto-detect from MPI or RANK / SLURM_PROCID / PMI_RANK
  int32_t world_size;       // <=0: auto-detect from MPI or WORLD_SIZE / SLURM_NTASKS / PMI_SIZE
  int32_t local_rank;       // <0: auto-detect from LOCAL_RANK / SLURM_LOCALID / OMPI_COMM_WORLD_LOCAL_RANK
  const char* master_addr;  // nullable; TCP rendezvous host/IP (defaults to MASTER_ADDR or "127.0.0.1")
  int32_t master_port;      // <=0: TCP rendezvous port (defaults to MASTER_PORT or 29500)
  int32_t timeout_sec;      // <=0: TCP bootstrap/socket timeout in seconds (default 60)
} gmd_comm_desc_t;

int32_t gmd_comm_has_mpi(void);

int32_t gmd_comm_create(const gmd_comm_desc_t* desc, gmd_comm_handle_t* out_comm);
void gmd_comm_destroy(gmd_comm_handle_t comm);

const char* gmd_comm_backend(gmd_comm_handle_t comm);
int32_t gmd_comm_rank(gmd_comm_handle_t comm);
int32_t gmd_comm_size(gmd_comm_handle_t comm);
int32_t gmd_comm_local_rank(gmd_comm_handle_t comm);

// Split `comm` into disjoint sub-communicators grouped by `color` and ordered by `key`
// (enables 2D `ReplicaGroup x SpatialGroup` decomposition across multi-node supercomputers).
int32_t gmd_comm_split(gmd_comm_handle_t comm,
                       int32_t color,
                       int32_t key,
                       gmd_comm_handle_t* out_sub);

int32_t gmd_comm_barrier(gmd_comm_handle_t comm);
int32_t gmd_comm_bcast_f64(gmd_comm_handle_t comm, double* buf, int64_t count, int32_t root);
int32_t gmd_comm_allreduce_sum_f64(gmd_comm_handle_t comm,
                                   const double* send_buf,
                                   double* recv_buf,
                                   int64_t count);
int32_t gmd_comm_allreduce_sum_i64(gmd_comm_handle_t comm,
                                   const int64_t* send_buf,
                                   int64_t* recv_buf,
                                   int64_t count);
int32_t gmd_comm_allreduce_max_f64(gmd_comm_handle_t comm,
                                   const double* send_buf,
                                   double* recv_buf,
                                   int64_t count);
int32_t gmd_comm_allgather_f64(gmd_comm_handle_t comm,
                               const double* send_buf,
                               int64_t count_per_rank,
                               double* recv_buf);
int32_t gmd_comm_sendrecv_f64(gmd_comm_handle_t comm,
                              const double* send_buf,
                              int64_t send_count,
                              int32_t dst_rank,
                              double* recv_buf,
                              int64_t recv_count,
                              int32_t src_rank,
                              int32_t tag);
const char* gmd_comm_last_error(gmd_comm_handle_t comm);

// ============================================================================
// Multi-Node 3D Brick Spatial Domain Decomposition Engine (`gmd_dist_dd_*`)
// ============================================================================
typedef struct gmd_dist_dd_desc_t {
  const char* backend;  // nullable/"auto" (CUDA if available else OpenMP CPU), "cuda", or "cpu"
  int32_t device_id;    // <0: auto-bind `local_rank % cuda_device_count`
  int32_t num_threads;  // <=0: OpenMP threads per rank (default omp_get_max_threads())
  int32_t grid[3];      // {Px, Py, Pz}; {0,0,0} auto-factorizes minimal-surface 3D brick grid
  int32_t halo_layers;  // <=0 defaults to 1; L>=1 sets ghost depth L*r_cut + skin (multi-hop GNNs)
} gmd_dist_dd_desc_t;

// Spatial decomposition requires an orthorhombic cell, including for one domain.
int32_t gmd_dist_dd_create(const gmd_system_desc_t* sys,
                           const gmd_potential_desc_t* pot,
                           gmd_comm_handle_t comm,
                           const gmd_dist_dd_desc_t* desc,
                           gmd_dist_dd_handle_t* out_handle);

void gmd_dist_dd_destroy(gmd_dist_dd_handle_t handle);

int32_t gmd_dist_dd_grid(gmd_dist_dd_handle_t handle,
                         int32_t out_grid[3],
                         int32_t out_coords[3]);

int32_t gmd_dist_dd_local_counts(gmd_dist_dd_handle_t handle,
                                 int32_t* out_nlocal,
                                 int32_t* out_nghost);

int32_t gmd_dist_dd_eval(gmd_dist_dd_handle_t handle,
                         double* out_pe_ev,
                         double* out_forces_ev_ang,  // nullable; [3 * n_atoms] gathered across ranks
                         double* out_virial6_ev);    // nullable; [6]

int32_t gmd_dist_dd_run_stage(gmd_dist_dd_handle_t handle,
                              const gmd_stage_desc_t* stage,
                              gmd_stage_result_t* out_result);

int32_t gmd_dist_dd_get_positions(gmd_dist_dd_handle_t handle, double* out_xyz);
int32_t gmd_dist_dd_set_positions(gmd_dist_dd_handle_t handle, const double* xyz);
int32_t gmd_dist_dd_get_velocities(gmd_dist_dd_handle_t handle, double* out_vel);
int32_t gmd_dist_dd_set_velocities(gmd_dist_dd_handle_t handle, const double* vel);
int32_t gmd_dist_dd_get_forces(gmd_dist_dd_handle_t handle, double* out_forces);
const char* gmd_dist_dd_last_error(gmd_dist_dd_handle_t handle);

// Multi-Node Distributed Ring-Polymer PIMD/RPMD/TRPMD/PA-CMD across `bead_comm` ranks.
int32_t gmd_pimd_create_dist(const gmd_system_desc_t* sys,
                             const gmd_potential_desc_t* pot,
                             const gmd_pimd_desc_t* desc,
                             gmd_comm_handle_t bead_comm,
                             gmd_pimd_handle_t* out_handle);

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

// Multi-window batched GPU QM/MM evaluation & lockstep MD (single batched QM solve per step).
int32_t gmd_engine_batch_eval_qmmm(gmd_engine_handle_t* handles,
                                   int32_t n_handles,
                                   double* out_pe_ev,
                                   double** out_forces_ev_ang);

int32_t gmd_engine_batch_run_stage_qmmm(gmd_engine_handle_t* handles,
                                        int32_t n_handles,
                                        const gmd_stage_desc_t* stages,
                                        gmd_stage_result_t* out_results);

// Run a complete declarative `gmd.toml` workflow on single-node or multi-node communicator.
int32_t gmd_run_toml_file(const char* toml_path, int32_t verbose);
int32_t gmd_run_toml_file_dist(const char* toml_path, gmd_comm_handle_t comm, int32_t verbose);

#ifdef __cplusplus
}
#endif

#endif /* GENERATIVEMD_GMD_C_API_H */
