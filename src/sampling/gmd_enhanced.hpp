// SPDX-License-Identifier: GPL-3.0-or-later
// Universal Collective-Variable DAG & Composable Enhanced-Sampling declarations.

#ifndef GENERATIVEMD_GMD_ENHANCED_HPP
#define GENERATIVEMD_GMD_ENHANCED_HPP

#include <cstdint>
#include <memory>
#include <vector>

#include "generativemd/gmd_c_api.h"
#include "../engine/gmd_cell.hpp"
#include "../parallel/gmd_comm.hpp"

namespace gmd {

struct CvPrimitive {
  int32_t kind = GMD_CV_DISTANCE;
  std::vector<int32_t> group_a;
  std::vector<int32_t> group_b;
  double r0_ang = 2.5;
  int32_t nn = 6;
  int32_t mm = 12;
  std::vector<double> ref_centered;  // [3 * group_a.size()] centered reference coords for RMSD

  double evaluate(int32_t n_atoms,
                  const double* x,
                  const double* mass,
                  const GmdBox& cell,
                  double scale,
                  double* grad_3n,
                  double& out_laplacian) const;
};

struct MacroCv {
  std::vector<int32_t> prim_indices;
  std::vector<double> weights;
  double offset = 0.0;
  bool is_periodic = false;
  double period = 2.0 * kPi;
};

struct BiasInstance {
  int32_t kind = GMD_BIAS_NONE;
  std::vector<int32_t> cv_indices;
  std::vector<double> k_spring;
  std::vector<double> target_start;
  std::vector<double> target_end;
  std::vector<double> lower_wall;
  std::vector<double> upper_wall;

  std::vector<double> sigma;
  double height_ev = 0.01;
  double bias_factor = 10.0;
  double barrier_ev = 0.50;
  int64_t pace_steps = 100;
  std::vector<double> kernel_centers;
  std::vector<double> kernel_heights;
  double opes_sum_weights = 0.0;
  double opes_zed = 1.0;

  double grid_min = 0.0;
  double grid_max = 5.0;
  int32_t grid_bins = 50;
  int32_t full_samples = 100;
  std::vector<int64_t> abf_counts;
  std::vector<double> abf_force_sum;
  std::vector<int64_t> abf_pending_counts;
  std::vector<double> abf_pending_force_sum;

  double sigma0_ev = 0.15;
  int64_t search_steps = 500;
  int64_t gamd_n = 0;
  double gamd_u_min = 1e300;
  double gamd_u_max = -1e300;
  double gamd_u_sum = 0.0;
  double gamd_u_sq_sum = 0.0;
  bool gamd_active = false;
  double gamd_e_thresh = 0.0;
  double gamd_k = 0.0;
};

struct EnhancedSamplingWorkspace {
  int32_t n_atoms = 0;
  double kbt_ev = 0.02585199;
  std::shared_ptr<CommBackend> walker_comm;
  std::vector<CvPrimitive> prims;
  std::vector<MacroCv> macro_cvs;
  std::vector<BiasInstance> biases;
  std::vector<int32_t> active_atoms;
  bool need_potential_energy_every_step = false;
  bool has_abf = false;

  std::vector<double> prim_vals;
  std::vector<double> prim_laps;
  std::vector<double> cv_vals;
  std::vector<std::vector<double>> cv_grads;
  std::vector<double> total_bias_f_3n;
  double cumulative_work_ev = 0.0;

  void init(int32_t n_at, double temp_k, const gmd_enhanced_desc_t& desc);

  void evaluate_step(int64_t step,
                     bool in_prod,
                     int64_t prod_step,
                     int64_t total_prod_steps,
                     double sys_pe_ev,
                     const double* x,
                     const double* sys_f,
                     const double* mass,
                     const GmdBox& cell,
                     double& out_v_bias_ev,
                     double& out_force_scale);

  void sync_single_abf_bias(BiasInstance& b);
  void sync_all_multi_walker_abf();
};

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_ENHANCED_HPP
