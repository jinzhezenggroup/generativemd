// SPDX-License-Identifier: GPL-3.0-or-later
// Shared FP64 structural minimization algorithms (FIRE 2.0, Polak-Ribiere+ CG,
// and Nocedal two-loop L-BFGS) with optional selective / anisotropic / coupled
// / triclinic variable-cell relaxation (`fix box/relax` equivalent).
//
// Consumed identically by both the CUDA GPU engine (`gmd_engine.cu`) and the
// multi-core OpenMP CPU engine (`gmd_cpu_engine.hpp`) via an engine-provided
// evaluation callback so fixed-box and variable-cell relaxation exhibit exact
// parity across GPU and CPU backends.

#ifndef GENERATIVEMD_GMD_MINIMIZE_HPP
#define GENERATIVEMD_GMD_MINIMIZE_HPP

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <stdexcept>
#include <string>
#include <vector>

#include "generativemd/gmd_c_api.h"
#include "gmd_progress.hpp"

namespace gmd {

struct MinimizeConfig {
  std::string style;          // "fire" | "cg" | "lbfgs"
  double fmax_tol = 0.05;     // eV/A
  double pmax_bar = 1.0;      // bar (used when any_cell_relax)
  double max_step_ang = 0.10; // max per-step atomic displacement (A)
  double max_strain = 0.05;   // max per-step relative cell strain
  double dt_fs = 1.0;         // FIRE initial timestep (fs)
  int32_t lbfgs_memory = 10;  // L-BFGS history depth m
  int32_t relax_mask[6] = {0, 0, 0, 0, 0, 0};  // xx, yy, zz, xy, xz, yz
  int32_t relax_couple = 0;   // 0=aniso/none, 1=iso, 2=xy
  double target_p_ev_ang3[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  bool any_cell_relax = false;
  bool use_exact_pv = true;   // true when E + P_iso * V is exact potential
  double p_iso_ev_ang3 = 0.0;
};

namespace min_detail {

static constexpr double kMinEvAng3ToBar = 1602176.634;
static constexpr double kMinMvv2e = 1.0364269656262174e-4;
static constexpr double kMinFtm2v = 1.0 / kMinMvv2e;

inline std::string lower_ascii(const char* s) {
  std::string out;
  if (!s) return out;
  for (const char* p = s; *p; ++p) {
    char c = *p;
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    out.push_back(c);
  }
  return out;
}

inline MinimizeConfig parse_minimize_config(const gmd_stage_desc_t& stage,
                                            const std::string& ens_lower,
                                            const int32_t* pbc = nullptr) {
  MinimizeConfig cfg;
  std::string st = lower_ascii(stage.min_style);
  if (st.empty()) {
    if (ens_lower == "cg" || ens_lower == "minimize_cg") {
      st = "cg";
    } else if (ens_lower == "lbfgs" || ens_lower == "l-bfgs" || ens_lower == "minimize_lbfgs") {
      st = "lbfgs";
    } else {
      st = "fire";
    }
  }
  if (st == "l-bfgs" || st == "l_bfgs") st = "lbfgs";
  if (st != "fire" && st != "cg" && st != "lbfgs") {
    throw std::runtime_error("Unknown minimize style '" + st +
                             "' (expected 'fire', 'cg', or 'lbfgs')");
  }
  cfg.style = st;
  cfg.fmax_tol = (stage.fmax_ev_ang > 0.0) ? stage.fmax_ev_ang : 0.05;
  cfg.pmax_bar = (stage.pmax_bar > 0.0) ? stage.pmax_bar : 1.0;
  cfg.max_step_ang = (stage.max_step_ang > 0.0) ? stage.max_step_ang : 0.10;
  cfg.dt_fs = (stage.dt_fs > 0.0) ? stage.dt_fs : 1.0;
  cfg.lbfgs_memory = (stage.lbfgs_memory > 0) ? stage.lbfgs_memory : 10;
  cfg.relax_couple = stage.relax_cell_couple;
  if (cfg.relax_couple < 0 || cfg.relax_couple > 2) {
    throw std::runtime_error("Invalid relax_cell_couple (expected 0=aniso, 1=iso, or 2=xy)");
  }
  for (int c = 0; c < 6; ++c) {
    cfg.relax_mask[c] = (stage.relax_cell_mask[c] != 0) ? 1 : 0;
    if (cfg.relax_mask[c]) cfg.any_cell_relax = true;
  }
  if (cfg.any_cell_relax && pbc != nullptr) {
    static constexpr const char* kAxisNames[3] = {"x", "y", "z"};
    for (int a = 0; a < 3; ++a) {
      if (cfg.relax_mask[a] && !pbc[a]) {
        throw std::runtime_error(
            std::string("Cannot relax non-periodic cell axis '") + kAxisNames[a] +
            "' (pbc[" + std::to_string(a) + "]=0); set relax_cell mask to false on non-periodic axes.");
      }
    }
    if (cfg.relax_mask[3] && (!pbc[0] || !pbc[1])) {
      throw std::runtime_error(
          "Cannot relax triclinic xy shear component when x or y is non-periodic.");
    }
    if (cfg.relax_mask[4] && (!pbc[0] || !pbc[2])) {
      throw std::runtime_error(
          "Cannot relax triclinic xz shear component when x or z is non-periodic.");
    }
    if (cfg.relax_mask[5] && (!pbc[1] || !pbc[2])) {
      throw std::runtime_error(
          "Cannot relax triclinic yz shear component when y or z is non-periodic.");
    }
  }

  double p_bar[6] = {stage.press_bar, stage.press_bar, stage.press_bar, 0.0, 0.0, 0.0};
  if (stage.has_press_tensor != 0) {
    for (int c = 0; c < 6; ++c) p_bar[c] = stage.press_target6_bar[c];
  }
  for (int c = 0; c < 6; ++c) {
    cfg.target_p_ev_ang3[c] = p_bar[c] / kMinEvAng3ToBar;
  }

  // Check whether E + P_iso * V is an exact conservative potential for the active components.
  bool any_active_shear_p = false;
  for (int c = 3; c < 6; ++c) {
    if (cfg.relax_mask[c] && std::fabs(cfg.target_p_ev_ang3[c]) > 1e-15) {
      any_active_shear_p = true;
    }
  }
  bool first_diag = true;
  double p_diag_ref = 0.0;
  bool diag_equal = true;
  for (int a = 0; a < 3; ++a) {
    if (!cfg.relax_mask[a]) continue;
    if (first_diag) {
      p_diag_ref = cfg.target_p_ev_ang3[a];
      first_diag = false;
    } else if (std::fabs(cfg.target_p_ev_ang3[a] - p_diag_ref) > 1e-15) {
      diag_equal = false;
    }
  }
  cfg.use_exact_pv = (!any_active_shear_p) && diag_equal;
  cfg.p_iso_ev_ang3 = first_diag ? 0.0 : p_diag_ref;
  return cfg;
}

// Active cell-DOF mapping between compact cell variables c[0..n_cell_dof-1] and the
// 6 upper-triangular deformation components D = {D00, D11, D22, D01, D02, D12}.
struct CellDofMap {
  // Each DOF controls a subset of {0..5}:
  //   aniso: each active component is 1 DOF.
  //   iso:   all active diagonal components share 1 DOF; active shears remain independent.
  //   xy:    if xx & yy are both active, they share 1 DOF; zz and shears independent.
  int32_t n_dof = 0;
  int32_t comp_to_dof[6] = {-1, -1, -1, -1, -1, -1};
  int32_t dof_mult[6] = {0, 0, 0, 0, 0, 0};

  static CellDofMap build(const MinimizeConfig& cfg) {
    CellDofMap m;
    if (!cfg.any_cell_relax) return m;
    if (cfg.relax_couple == 1) {
      int32_t diag_dof = -1;
      for (int a = 0; a < 3; ++a) {
        if (cfg.relax_mask[a]) {
          if (diag_dof < 0) diag_dof = m.n_dof++;
          m.comp_to_dof[a] = diag_dof;
          m.dof_mult[diag_dof] += 1;
        }
      }
      for (int c = 3; c < 6; ++c) {
        if (cfg.relax_mask[c]) {
          const int32_t d = m.n_dof++;
          m.comp_to_dof[c] = d;
          m.dof_mult[d] = 1;
        }
      }
    } else if (cfg.relax_couple == 2) {
      if (cfg.relax_mask[0] && cfg.relax_mask[1]) {
        const int32_t d = m.n_dof++;
        m.comp_to_dof[0] = d;
        m.comp_to_dof[1] = d;
        m.dof_mult[d] = 2;
      } else {
        for (int a = 0; a < 2; ++a) {
          if (cfg.relax_mask[a]) {
            const int32_t d = m.n_dof++;
            m.comp_to_dof[a] = d;
            m.dof_mult[d] = 1;
          }
        }
      }
      for (int c = 2; c < 6; ++c) {
        if (cfg.relax_mask[c]) {
          const int32_t d = m.n_dof++;
          m.comp_to_dof[c] = d;
          m.dof_mult[d] = 1;
        }
      }
    } else {
      for (int c = 0; c < 6; ++c) {
        if (cfg.relax_mask[c]) {
          const int32_t d = m.n_dof++;
          m.comp_to_dof[c] = d;
          m.dof_mult[d] = 1;
        }
      }
    }
    return m;
  }
};

// Reference-cell affine deformation helper:
//   H = D * H0,  r_i = lo0 + D * r_tilde_i
// where D is upper-triangular with entries {d00, d11, d22, d01, d02, d12}.
struct CellDeformState {
  double lo0[3] = {0.0, 0.0, 0.0};
  double box0[3] = {1.0, 1.0, 1.0};
  double tilt0[3] = {0.0, 0.0, 0.0};
  double vol0 = 1.0;
  double alpha_cell = 1.0;  // scaling [A] from dimensionless strain to length-like DOF

  void reset_reference(int32_t n_atoms, const double lo[3], const double box[3],
                       const double tilt[3]) {
    for (int a = 0; a < 3; ++a) {
      lo0[a] = lo[a];
      box0[a] = box[a];
      tilt0[a] = tilt[a];
    }
    vol0 = box0[0] * box0[1] * box0[2];
    // Per-atom length scale keeps cell-vs-atom Hessian conditioning O(1) independent of N.
    const double n_d = static_cast<double>(std::max<int32_t>(1, n_atoms));
    const double l_atom = std::cbrt(std::max(vol0 / n_d, 1.0));
    alpha_cell = std::sqrt(n_d) * l_atom;
  }

  void unpack_D(const CellDofMap& dmap, const double* c_dof, double D[6]) const {
    D[0] = 1.0; D[1] = 1.0; D[2] = 1.0;
    D[3] = 0.0; D[4] = 0.0; D[5] = 0.0;
    const double inv_a = 1.0 / alpha_cell;
    for (int c = 0; c < 6; ++c) {
      const int32_t d = dmap.comp_to_dof[c];
      if (d >= 0) D[c] += c_dof[d] * inv_a;
    }
  }

  void apply_to_cell_and_coords(int32_t n_atoms, const double D[6], const double* r_tilde,
                                double out_lo[3], double out_box[3], double out_tilt[3],
                                double* out_x) const {
    const double d00 = D[0], d11 = D[1], d22 = D[2];
    const double d01 = D[3], d02 = D[4], d12 = D[5];
    for (int a = 0; a < 3; ++a) out_lo[a] = lo0[a];
    // H = D * H0 (upper triangular x upper triangular = upper triangular)
    out_box[0] = d00 * box0[0];
    out_box[1] = d11 * box0[1];
    out_box[2] = d22 * box0[2];
    out_tilt[0] = d00 * tilt0[0] + d01 * box0[1];
    out_tilt[1] = d00 * tilt0[1] + d01 * tilt0[2] + d02 * box0[2];
    out_tilt[2] = d11 * tilt0[2] + d12 * box0[2];
    for (int32_t i = 0; i < n_atoms; ++i) {
      const double rx = r_tilde[3 * i + 0];
      const double ry = r_tilde[3 * i + 1];
      const double rz = r_tilde[3 * i + 2];
      out_x[3 * i + 0] = lo0[0] + d00 * rx + d01 * ry + d02 * rz;
      out_x[3 * i + 1] = lo0[1] + d11 * ry + d12 * rz;
      out_x[3 * i + 2] = lo0[2] + d22 * rz;
    }
  }

  // Compute exact enthalpy objective Phi and generalized gradient g = dPhi/dq:
  //   g_tilde_i = -D^T * f_i
  //   g_c_d     = (1 / alpha_cell) * sum_{c in d} dPhi/dD_c
  double compute_objective_and_grad(int32_t n_atoms, const MinimizeConfig& cfg,
                                    const CellDofMap& dmap, const double D[6],
                                    double pe, const double* f_cart, const double vir6[6],
                                    const double* inv_mass, double* g_out,
                                    double& out_fmax, double& out_pmax_bar) const {
    const double d00 = D[0], d11 = D[1], d22 = D[2];
    const double d01 = D[3], d02 = D[4], d12 = D[5];
    const double vol = vol0 * d00 * d11 * d22;

    double fmax2 = 0.0;
    for (int32_t i = 0; i < n_atoms; ++i) {
      if (inv_mass && inv_mass[i] <= 0.0) {
        g_out[3 * i + 0] = 0.0;
        g_out[3 * i + 1] = 0.0;
        g_out[3 * i + 2] = 0.0;
        continue;
      }
      const double fx = f_cart[3 * i + 0];
      const double fy = f_cart[3 * i + 1];
      const double fz = f_cart[3 * i + 2];
      const double f2 = fx * fx + fy * fy + fz * fz;
      if (f2 > fmax2) fmax2 = f2;
      // -D^T * f_cart
      g_out[3 * i + 0] = -(d00 * fx);
      g_out[3 * i + 1] = -(d01 * fx + d11 * fy);
      g_out[3 * i + 2] = -(d02 * fx + d12 * fy + d22 * fz);
    }
    out_fmax = std::sqrt(fmax2);
    out_pmax_bar = 0.0;

    if (!cfg.any_cell_relax) return pe;

    // Exact inverse of upper-triangular D:
    //   invD = [[id00, id01, id02], [0, id11, id12], [0, 0, id22]]
    const double id00 = 1.0 / d00;
    const double id11 = 1.0 / d11;
    const double id22 = 1.0 / d22;
    const double id01 = -d01 * id00 * id11;
    const double id12 = -d12 * id11 * id22;
    const double id02 = (d01 * d12 - d02 * d11) * id00 * id11 * id22;

    // Symmetric virial matrix W from vir6 = {xx, yy, zz, xy, xz, yz}
    const double W[3][3] = {
        {vir6[0], vir6[3], vir6[4]},
        {vir6[3], vir6[1], vir6[5]},
        {vir6[4], vir6[5], vir6[2]},
    };
    const double invD[3][3] = {
        {id00, id01, id02},
        {0.0, id11, id12},
        {0.0, 0.0, id22},
    };

    // dE/dD_ab = -(W * D^{-T})_ab = -sum_k W[a][k] * invD[b][k]
    auto dEdD = [&](int a, int b) -> double {
      return -(W[a][0] * invD[b][0] + W[a][1] * invD[b][1] + W[a][2] * invD[b][2]);
    };

    double dPhi_dD[6] = {
        dEdD(0, 0), dEdD(1, 1), dEdD(2, 2),
        dEdD(0, 1), dEdD(0, 2), dEdD(1, 2),
    };

    double phi = pe;
    if (cfg.use_exact_pv) {
      phi += cfg.p_iso_ev_ang3 * vol;
      // d(P_iso * V) / dD_aa = P_iso * V / D_aa
      dPhi_dD[0] += cfg.p_iso_ev_ang3 * vol * id00;
      dPhi_dD[1] += cfg.p_iso_ev_ang3 * vol * id11;
      dPhi_dD[2] += cfg.p_iso_ev_ang3 * vol * id22;
    } else {
      // Exact linear work potential around reference cell H0 (re-anchored when |D - I| > 2%).
      const double d_shift[6] = {d00 - 1.0, d11 - 1.0, d22 - 1.0, d01, d02, d12};
      for (int c = 0; c < 6; ++c) {
        if (!cfg.relax_mask[c]) continue;
        phi += vol0 * cfg.target_p_ev_ang3[c] * d_shift[c];
        dPhi_dD[c] += vol0 * cfg.target_p_ev_ang3[c];
      }
    }

    const int32_t base = 3 * n_atoms;
    for (int32_t d = 0; d < dmap.n_dof; ++d) g_out[base + d] = 0.0;
    const double inv_a = 1.0 / alpha_cell;
    for (int c = 0; c < 6; ++c) {
      const int32_t d = dmap.comp_to_dof[c];
      if (d >= 0) g_out[base + d] += dPhi_dD[c] * inv_a;
    }

    // Stress convergence metric (bar) matching coupling mode
    double p_err_bar[6] = {};
    for (int c = 0; c < 6; ++c) {
      const double p_int = vir6[c] / std::max(vol, 1e-30);
      p_err_bar[c] = (p_int - cfg.target_p_ev_ang3[c]) * kMinEvAng3ToBar;
    }
    if (cfg.relax_couple == 1) {
      double s = 0.0;
      int cnt = 0;
      for (int a = 0; a < 3; ++a) {
        if (cfg.relax_mask[a]) {
          s += p_err_bar[a];
          ++cnt;
        }
      }
      if (cnt > 0) out_pmax_bar = std::max(out_pmax_bar, std::fabs(s / cnt));
      for (int c = 3; c < 6; ++c) {
        if (cfg.relax_mask[c]) out_pmax_bar = std::max(out_pmax_bar, std::fabs(p_err_bar[c]));
      }
    } else if (cfg.relax_couple == 2 && cfg.relax_mask[0] && cfg.relax_mask[1]) {
      out_pmax_bar = std::max(out_pmax_bar, std::fabs(0.5 * (p_err_bar[0] + p_err_bar[1])));
      for (int c = 2; c < 6; ++c) {
        if (cfg.relax_mask[c]) out_pmax_bar = std::max(out_pmax_bar, std::fabs(p_err_bar[c]));
      }
    } else {
      for (int c = 0; c < 6; ++c) {
        if (cfg.relax_mask[c]) out_pmax_bar = std::max(out_pmax_bar, std::fabs(p_err_bar[c]));
      }
    }
    return phi;
  }
};

inline double dot_vec(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}

// Compute safe step scaling factor so no atom moves > max_step_ang and no cell
// strain component changes > max_strain (and diagonal D stays in [0.5, 2.0]).
inline double clamp_step_scale(int32_t n_atoms, const CellDofMap& dmap,
                               const CellDeformState& cstate, const MinimizeConfig& cfg,
                               const std::vector<double>& q, const std::vector<double>& dir,
                               double alpha_try) {
  double max_disp = 0.0;
  for (int32_t i = 0; i < n_atoms; ++i) {
    const double dx = dir[3 * i + 0] * alpha_try;
    const double dy = dir[3 * i + 1] * alpha_try;
    const double dz = dir[3 * i + 2] * alpha_try;
    const double dr = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (dr > max_disp) max_disp = dr;
  }
  double scale = 1.0;
  if (max_disp > cfg.max_step_ang && max_disp > 1e-30) {
    scale = std::min(scale, cfg.max_step_ang / max_disp);
  }
  if (dmap.n_dof > 0) {
    const int32_t base = 3 * n_atoms;
    const double max_dc = cfg.max_strain * cstate.alpha_cell;
    for (int32_t d = 0; d < dmap.n_dof; ++d) {
      const double dc = std::fabs(dir[base + d] * alpha_try);
      if (dc > max_dc && dc > 1e-30) {
        scale = std::min(scale, max_dc / dc);
      }
      // Keep diagonal stretches strictly positive (D_aa >= 0.5)
      bool is_diag = false;
      for (int a = 0; a < 3; ++a) {
        if (dmap.comp_to_dof[a] == d) is_diag = true;
      }
      if (is_diag) {
        const double cur_d = 1.0 + q[base + d] / cstate.alpha_cell;
        const double step_d = (dir[base + d] * alpha_try * scale) / cstate.alpha_cell;
        if (cur_d + step_d < 0.5 && step_d < -1e-30) {
          scale *= std::max(0.0, (0.5 - cur_d) / step_d);
        }
      }
    }
  }
  return alpha_try * scale;
}

}  // namespace min_detail

// Generic host-orchestrated FP64 structural minimizer (FIRE / CG / L-BFGS) with
// optional selective/anisotropic/coupled/triclinic cell relaxation (`box/relax`).
//
// `eval_cb(x, lo, box, tilt, need_virial, out_pe, out_f, out_vir6, rebuilds_ref)`
// updates coordinates & cell inside the underlying engine (GPU or CPU), rebuilds
// neighbors if needed, and returns exact potential energy, Cartesian forces, and
// optional 6-component virial.
// `traj_cb(step, pe)` optionally writes a trajectory frame.
template <typename EvalCb, typename TrajCb>
inline void run_general_minimize(
    int32_t n_atoms,
    const double* inv_mass,
    std::vector<double>& x_cur,
    double lo_cur[3],
    double box_cur[3],
    double tilt_cur[3],
    const gmd_stage_desc_t& stage,
    const MinimizeConfig& cfg,
    const std::string& sname,
    const char* backend_tag,
    EvalCb&& eval_cb,
    TrajCb&& traj_cb,
    gmd_stage_result_t& res) {
  using namespace min_detail;
  const bool verbose = (stage.verbose != 0);
  const ProgressReporter prog = ProgressReporter::from_stage(stage);
  const auto t0 = std::chrono::steady_clock::now();

  const CellDofMap dmap = CellDofMap::build(cfg);
  CellDeformState cstate;
  cstate.reset_reference(n_atoms, lo_cur, box_cur, tilt_cur);

  const int32_t n_dof = 3 * n_atoms + dmap.n_dof;
  std::vector<double> q(n_dof, 0.0);
  for (int32_t i = 0; i < n_atoms; ++i) {
    q[3 * i + 0] = x_cur[3 * i + 0] - cstate.lo0[0];
    q[3 * i + 1] = x_cur[3 * i + 1] - cstate.lo0[1];
    q[3 * i + 2] = x_cur[3 * i + 2] - cstate.lo0[2];
  }

  std::vector<double> f_cart(static_cast<size_t>(n_atoms) * 3, 0.0);
  std::vector<double> g(n_dof, 0.0);
  std::vector<double> x_work(static_cast<size_t>(n_atoms) * 3, 0.0);
  double lo_w[3] = {}, box_w[3] = {}, tilt_w[3] = {};
  double pe = 0.0, vir6[6] = {};
  int64_t rebuilds = 0;
  const bool need_v = cfg.any_cell_relax || (stage.compute_virial != 0);

  auto eval_at_q = [&](const std::vector<double>& q_in,
                       std::vector<double>& g_out,
                       double& pe_out,
                       double vir_out[6],
                       double& fmax_out,
                       double& pmax_out) -> double {
    double D[6];
    cstate.unpack_D(dmap, q_in.data() + 3 * n_atoms, D);
    cstate.apply_to_cell_and_coords(n_atoms, D, q_in.data(), lo_w, box_w, tilt_w, x_work.data());
    eval_cb(x_work, lo_w, box_w, tilt_w, need_v, pe_out, f_cart, vir_out, rebuilds);
    return cstate.compute_objective_and_grad(n_atoms, cfg, dmap, D, pe_out, f_cart.data(),
                                             vir_out, inv_mass, g_out.data(), fmax_out, pmax_out);
  };

  auto reanchor_reference = [&]() {
    if (!cfg.any_cell_relax) return;
    double D[6];
    cstate.unpack_D(dmap, q.data() + 3 * n_atoms, D);
    cstate.apply_to_cell_and_coords(n_atoms, D, q.data(), lo_cur, box_cur, tilt_cur, x_cur.data());
    cstate.reset_reference(n_atoms, lo_cur, box_cur, tilt_cur);
    for (int32_t i = 0; i < n_atoms; ++i) {
      q[3 * i + 0] = x_cur[3 * i + 0] - cstate.lo0[0];
      q[3 * i + 1] = x_cur[3 * i + 1] - cstate.lo0[1];
      q[3 * i + 2] = x_cur[3 * i + 2] - cstate.lo0[2];
    }
    for (int32_t d = 0; d < dmap.n_dof; ++d) q[3 * n_atoms + d] = 0.0;
  };

  double fmax = 0.0, pmax_bar = 0.0;
  double phi = eval_at_q(q, g, pe, vir6, fmax, pmax_bar);
  auto is_converged = [&](double fm, double pm) -> bool {
    return (fm <= cfg.fmax_tol) && (!cfg.any_cell_relax || pm <= cfg.pmax_bar);
  };

  if (verbose) {
    std::printf("[gmd:%s:%s] %s minimize start: PotEng %.10f eV | Fmax %.6f eV/A (tol %.6f)",
                backend_tag, sname.c_str(), cfg.style.c_str(), pe, fmax, cfg.fmax_tol);
    if (cfg.any_cell_relax) {
      std::printf(" | PmaxErr %.3f bar (tol %.3f)", pmax_bar, cfg.pmax_bar);
    }
    std::printf("\n");
    std::fflush(stdout);
  }

  double max_target_p_bar = 0.0;
  for (int c = 0; c < 6; ++c) {
    if (cfg.relax_mask[c]) {
      max_target_p_bar =
          std::max(max_target_p_bar, std::fabs(cfg.target_p_ev_ang3[c]) * kMinEvAng3ToBar);
    }
  }
  auto compute_max_strain = [&](double& min_diag_out, double& max_diag_out) -> double {
    double D_now[6];
    cstate.unpack_D(dmap, q.data() + 3 * n_atoms, D_now);
    min_diag_out = std::min({D_now[0], D_now[1], D_now[2]});
    max_diag_out = std::max({D_now[0], D_now[1], D_now[2]});
    double max_d = 0.0;
    for (int32_t d = 0; d < dmap.n_dof; ++d) {
      max_d = std::max(max_d, std::fabs(q[3 * n_atoms + d]) / cstate.alpha_cell);
    }
    return max_d;
  };
  auto should_reanchor = [&]() -> bool {
    if (!cfg.any_cell_relax) return false;
    double d_min = 1.0, d_max = 1.0;
    const double max_d = compute_max_strain(d_min, d_max);
    // Keep diagonal deformation well away from the clamp_step_scale floor [0.5, 2.0].
    if (d_min < 0.65 || d_max > 1.60) return true;
    if (!cfg.use_exact_pv) {
      if (max_d > 0.02) return true;
      // Only re-anchor for small strain bias once the actual stress error approaches the
      // reference-drift bias, so L-BFGS/CG keeps full curvature history while far from equilibrium.
      const double est_bias_bar = 2.0 * max_d * max_target_p_bar;
      if (max_d > 1e-7 && est_bias_bar > 0.2 * cfg.pmax_bar &&
          pmax_bar < 4.0 * (est_bias_bar + cfg.pmax_bar)) {
        return true;
      }
    }
    return false;
  };

  int64_t done_steps = 0;
  int64_t last_reported_step = 0;
  bool converged = is_converged(fmax, pmax_bar);

  if (cfg.style == "fire") {
    // FIRE 2.0 on generalized coordinates q (atoms + optional cell DOFs)
    double dt_ps = cfg.dt_fs * 1e-3;
    const double dt_max_ps = 10.0 * dt_ps;
    const double dt_min_ps = 1e-3 * dt_ps;
    const double alpha_start = 0.25;
    double alpha = alpha_start;
    const double f_inc = 1.10, f_dec = 0.50, f_alpha = 0.99;
    const double inv_m_fire = min_detail::kMinFtm2v / 12.0;
    int n_pos = 0;
    std::vector<double> vel(n_dof, 0.0);

    for (int64_t st = 1; st <= stage.steps && !converged; ++st) {
      double P = 0.0, v2 = 0.0, f2 = 0.0;
      for (int32_t k = 0; k < n_dof; ++k) {
        const double fk = -g[k];
        P += fk * vel[k];
        v2 += vel[k] * vel[k];
        f2 += fk * fk;
      }
      double c_v = 0.0, c_f = 0.0;
      if (st > 1 && P > 0.0) {
        c_v = 1.0 - alpha;
        c_f = (f2 > 1e-30) ? (alpha * std::sqrt(v2 / f2)) : 0.0;
        if (++n_pos > 5) {
          dt_ps = std::min(dt_ps * f_inc, dt_max_ps);
          alpha *= f_alpha;
        }
      } else if (st > 1) {
        n_pos = 0;
        dt_ps = std::max(dt_ps * f_dec, dt_min_ps);
        alpha = alpha_start;
      }

      const double half_acc = 0.5 * dt_ps * inv_m_fire;
      std::vector<double> dq(n_dof, 0.0);
      for (int32_t k = 0; k < n_dof; ++k) {
        const double fk = -g[k];
        vel[k] = c_v * vel[k] + (c_f + half_acc) * fk;
        dq[k] = dt_ps * vel[k];
      }
      // Cap per-step atomic displacement and cell strain uniformly
      const double sc = clamp_step_scale(n_atoms, dmap, cstate, cfg, q, dq, 1.0);
      for (int32_t k = 0; k < n_dof; ++k) {
        q[k] += sc * dq[k];
        vel[k] *= sc;
      }

      phi = eval_at_q(q, g, pe, vir6, fmax, pmax_bar);
      for (int32_t k = 0; k < n_dof; ++k) {
        vel[k] += half_acc * (-g[k]);
      }

      if (should_reanchor()) {
        reanchor_reference();
        phi = eval_at_q(q, g, pe, vir6, fmax, pmax_bar);
      }

      done_steps = st;
      converged = is_converged(fmax, pmax_bar);
      if (stage.traj_every > 0 && (st % stage.traj_every == 0)) traj_cb(st, pe);
      if (verbose && stage.thermo_every > 0 && (st % stage.thermo_every == 0)) {
        std::printf("MinStep %lld PotEng %.10f Fmax %.6f", static_cast<long long>(st), pe, fmax);
        if (cfg.any_cell_relax) std::printf(" PmaxErr %.3f", pmax_bar);
        std::printf("\n");
        std::fflush(stdout);
      }
      if (prog.should_report(st, stage.steps, converged)) {
        const double elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        prog.emit(sname.c_str(), st, stage.steps, elapsed_s, 0.0, converged);
        last_reported_step = st;
      }
    }
  } else {
    // Polak-Ribiere+ CG or Nocedal two-loop L-BFGS with Armijo backtracking line search
    const bool is_lbfgs = (cfg.style == "lbfgs");
    const size_t m_hist = static_cast<size_t>(std::max<int32_t>(1, cfg.lbfgs_memory));
    std::deque<std::vector<double>> s_hist, y_hist;
    std::deque<double> rho_hist;

    std::vector<double> g_prev(n_dof, 0.0);
    std::vector<double> dir(n_dof, 0.0);
    std::vector<double> q_try(n_dof, 0.0);
    std::vector<double> g_try(n_dof, 0.0);
    double cg_step_guess = 1.0;
    bool cg_restart = true;
    bool retried_reanchor = false;

    for (int64_t st = 1; st <= stage.steps && !converged; ++st) {
      // 1. Compute search direction `dir`
      if (is_lbfgs) {
        if (s_hist.empty()) {
          for (int32_t k = 0; k < n_dof; ++k) dir[k] = -g[k];
        } else {
          std::vector<double> r = g;
          const size_t k_len = s_hist.size();
          std::vector<double> a_coef(k_len, 0.0);
          for (size_t idx = k_len; idx-- > 0;) {
            const double a = rho_hist[idx] * dot_vec(s_hist[idx], r);
            a_coef[idx] = a;
            for (int32_t j = 0; j < n_dof; ++j) r[j] -= a * y_hist[idx][j];
          }
          const double sy = dot_vec(s_hist.back(), y_hist.back());
          const double yy = dot_vec(y_hist.back(), y_hist.back());
          const double gamma = (yy > 1e-30 && sy > 0.0) ? std::clamp(sy / yy, 1e-6, 1e6) : 1.0;
          for (int32_t j = 0; j < n_dof; ++j) r[j] *= gamma;
          for (size_t idx = 0; idx < k_len; ++idx) {
            const double b = rho_hist[idx] * dot_vec(y_hist[idx], r);
            const double diff = a_coef[idx] - b;
            for (int32_t j = 0; j < n_dof; ++j) r[j] += s_hist[idx][j] * diff;
          }
          for (int32_t j = 0; j < n_dof; ++j) dir[j] = -r[j];
        }
        if (dot_vec(g, dir) >= 0.0) {
          s_hist.clear();
          y_hist.clear();
          rho_hist.clear();
          for (int32_t k = 0; k < n_dof; ++k) dir[k] = -g[k];
        }
      } else {
        // Polak-Ribiere+ CG
        if (cg_restart || ((st - 1) % std::max<int64_t>(1, n_dof) == 0)) {
          for (int32_t k = 0; k < n_dof; ++k) dir[k] = -g[k];
          cg_restart = false;
        } else {
          double gg_prev = dot_vec(g_prev, g_prev);
          double num = 0.0;
          for (int32_t k = 0; k < n_dof; ++k) num += g[k] * (g[k] - g_prev[k]);
          const double beta = (gg_prev > 1e-30) ? std::max(0.0, num / gg_prev) : 0.0;
          for (int32_t k = 0; k < n_dof; ++k) dir[k] = -g[k] + beta * dir[k];
          if (dot_vec(g, dir) >= 0.0) {
            for (int32_t k = 0; k < n_dof; ++k) dir[k] = -g[k];
          }
        }
      }

      double g_dot_d = dot_vec(g, dir);
      if (g_dot_d >= 0.0) {
        for (int32_t k = 0; k < n_dof; ++k) dir[k] = -g[k];
        g_dot_d = dot_vec(g, dir);
        if (g_dot_d >= 0.0) {
          double d_min = 1.0, d_max = 1.0;
          if (cfg.any_cell_relax && !retried_reanchor &&
              compute_max_strain(d_min, d_max) > 1e-7) {
            reanchor_reference();
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            cg_restart = true;
            retried_reanchor = true;
            phi = eval_at_q(q, g, pe, vir6, fmax, pmax_bar);
            converged = is_converged(fmax, pmax_bar);
            continue;
          }
          break;
        }
      }

      // 2. Backtracking Armijo line search with step-size cap
      const double init_alpha = is_lbfgs ? (s_hist.empty() ? 0.05 : 1.0) : cg_step_guess;
      double alpha = clamp_step_scale(n_atoms, dmap, cstate, cfg, q, dir, init_alpha);
      if (alpha <= 1e-16) {
        alpha = clamp_step_scale(n_atoms, dmap, cstate, cfg, q, dir, 1.0);
      }

      constexpr double c1 = 1e-4;
      bool accepted = false;
      double phi_try = phi, pe_try = pe, fmax_try = fmax, pmax_try = pmax_bar;
      double vir_try[6] = {};

      if (alpha > 1e-16) {
        for (int ls = 0; ls < 16; ++ls) {
          for (int32_t k = 0; k < n_dof; ++k) q_try[k] = q[k] + alpha * dir[k];
          phi_try = eval_at_q(q_try, g_try, pe_try, vir_try, fmax_try, pmax_try);
          if (std::isfinite(phi_try) &&
              phi_try <= phi + c1 * alpha * g_dot_d + 1e-14 * (1.0 + std::fabs(phi))) {
            accepted = true;
            break;
          }
          // Quadratic interpolation safeguard within [0.1, 0.5]
          const double denom = 2.0 * (phi_try - phi - alpha * g_dot_d);
          double next_a = 0.5 * alpha;
          if (std::isfinite(denom) && denom > 1e-30) {
            const double q_a = -(g_dot_d * alpha * alpha) / denom;
            if (std::isfinite(q_a) && q_a >= 0.1 * alpha && q_a <= 0.5 * alpha) next_a = q_a;
          }
          alpha = next_a;
          if (alpha < 1e-14) break;
        }
      }

      // If quasi-Newton / CG line search failed, reset to steepest descent and try once more
      if (!accepted) {
        bool was_steepest = true;
        for (int32_t k = 0; k < n_dof; ++k) {
          if (std::fabs(dir[k] + g[k]) > 1e-12 * (1.0 + std::fabs(g[k]))) {
            was_steepest = false;
            break;
          }
        }
        if (is_lbfgs) {
          s_hist.clear();
          y_hist.clear();
          rho_hist.clear();
        }
        if (!was_steepest) {
          for (int32_t k = 0; k < n_dof; ++k) dir[k] = -g[k];
          g_dot_d = dot_vec(g, dir);
          alpha = clamp_step_scale(n_atoms, dmap, cstate, cfg, q, dir, 0.05);
          if (alpha > 1e-16) {
            for (int ls = 0; ls < 12; ++ls) {
              for (int32_t k = 0; k < n_dof; ++k) q_try[k] = q[k] + alpha * dir[k];
              phi_try = eval_at_q(q_try, g_try, pe_try, vir_try, fmax_try, pmax_try);
              if (std::isfinite(phi_try) &&
                  phi_try <= phi + c1 * alpha * g_dot_d + 1e-14 * (1.0 + std::fabs(phi))) {
                accepted = true;
                break;
              }
              alpha *= 0.35;
              if (alpha < 1e-14) break;
            }
          }
        }
      }

      if (!accepted) {
        double d_min = 1.0, d_max = 1.0;
        if (cfg.any_cell_relax && !retried_reanchor &&
            compute_max_strain(d_min, d_max) > 1e-7) {
          reanchor_reference();
          s_hist.clear();
          y_hist.clear();
          rho_hist.clear();
          cg_restart = true;
          retried_reanchor = true;
          phi = eval_at_q(q, g, pe, vir6, fmax, pmax_bar);
          converged = is_converged(fmax, pmax_bar);
          continue;
        }
        // Restore engine state to best accepted q before exiting
        phi = eval_at_q(q, g, pe, vir6, fmax, pmax_bar);
        break;
      }
      retried_reanchor = false;

      // 3. Update history & state
      if (is_lbfgs) {
        std::vector<double> s_vec(n_dof), y_vec(n_dof);
        for (int32_t k = 0; k < n_dof; ++k) {
          s_vec[k] = q_try[k] - q[k];
          y_vec[k] = g_try[k] - g[k];
        }
        const double sy = dot_vec(s_vec, y_vec);
        const double sn = std::sqrt(dot_vec(s_vec, s_vec));
        const double yn = std::sqrt(dot_vec(y_vec, y_vec));
        if (sy > 1e-14 * sn * yn && sy > 1e-30) {
          if (s_hist.size() >= m_hist) {
            s_hist.pop_front();
            y_hist.pop_front();
            rho_hist.pop_front();
          }
          s_hist.push_back(std::move(s_vec));
          y_hist.push_back(std::move(y_vec));
          rho_hist.push_back(1.0 / sy);
        }
      } else {
        g_prev = g;
        cg_step_guess = std::clamp(alpha * 1.5, 1e-4, 2.0);
      }

      q.swap(q_try);
      g.swap(g_try);
      phi = phi_try;
      pe = pe_try;
      fmax = fmax_try;
      pmax_bar = pmax_try;
      for (int c = 0; c < 6; ++c) vir6[c] = vir_try[c];

      // Re-anchor reference cell when strain grows large or non-hydrostatic bias exceeds tol
      if (should_reanchor()) {
        reanchor_reference();
        if (is_lbfgs) {
          s_hist.clear();
          y_hist.clear();
          rho_hist.clear();
        } else {
          cg_restart = true;
        }
        phi = eval_at_q(q, g, pe, vir6, fmax, pmax_bar);
      }

      done_steps = st;
      converged = is_converged(fmax, pmax_bar);
      if (stage.traj_every > 0 && (st % stage.traj_every == 0)) traj_cb(st, pe);
      if (verbose && stage.thermo_every > 0 && (st % stage.thermo_every == 0)) {
        std::printf("MinStep %lld PotEng %.10f Fmax %.6f alpha %.3e",
                    static_cast<long long>(st), pe, fmax, alpha);
        if (cfg.any_cell_relax) std::printf(" PmaxErr %.3f", pmax_bar);
        std::printf("\n");
        std::fflush(stdout);
      }
      if (prog.should_report(st, stage.steps, converged)) {
        const double elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        prog.emit(sname.c_str(), st, stage.steps, elapsed_s, 0.0, converged);
        last_reported_step = st;
      }
    }
  }

  // Finalize coordinates and cell into caller's buffers and perform final exact evaluation
  double D_final[6];
  cstate.unpack_D(dmap, q.data() + 3 * n_atoms, D_final);
  cstate.apply_to_cell_and_coords(n_atoms, D_final, q.data(), lo_cur, box_cur, tilt_cur, x_cur.data());
  eval_cb(x_cur, lo_cur, box_cur, tilt_cur, need_v, pe, f_cart, vir6, rebuilds);
  double fmax_fin = 0.0, pmax_fin = 0.0;
  cstate.compute_objective_and_grad(n_atoms, cfg, dmap, D_final, pe, f_cart.data(),
                                    vir6, inv_mass, g.data(), fmax_fin, pmax_fin);
  fmax = fmax_fin;
  pmax_bar = pmax_fin;
  if (is_converged(fmax, pmax_bar)) converged = true;

  const double wall_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (prog.enabled() && done_steps > 0 && done_steps != last_reported_step) {
    prog.emit(sname.c_str(), done_steps, stage.steps, wall_s, 0.0, /*is_final=*/true);
  }
  if (verbose) {
    std::printf("[gmd:%s:%s] %s minimize %s in %lld steps (%.4f s): PotEng %.10f eV | Fmax %.6f eV/A",
                backend_tag, sname.c_str(), cfg.style.c_str(),
                converged ? "CONVERGED" : "finished",
                static_cast<long long>(done_steps), wall_s, pe, fmax);
    if (cfg.any_cell_relax) std::printf(" | PmaxErr %.3f bar", pmax_bar);
    std::printf("\n");
    std::fflush(stdout);
  }

  const double vol_fin = box_cur[0] * box_cur[1] * box_cur[2];
  res.steps_completed = done_steps;
  res.rebuilds = rebuilds;
  res.wall_seconds = wall_s;
  res.ms_per_step = (done_steps > 0) ? (wall_s * 1000.0 / done_steps) : 0.0;
  res.final_pe_ev = pe;
  res.final_fmax_ev_ang = fmax;
  res.final_volume_ang3 = vol_fin;
  res.converged = converged ? 1 : 0;
  for (int c = 0; c < 6; ++c) {
    res.virial6_ev[c] = vir6[c];
    res.final_press6_bar[c] = (vol_fin > 0.0) ? (vir6[c] / vol_fin * min_detail::kMinEvAng3ToBar) : 0.0;
  }
  res.final_press_bar =
      (res.final_press6_bar[0] + res.final_press6_bar[1] + res.final_press6_bar[2]) / 3.0;
  for (int a = 0; a < 3; ++a) {
    res.final_box_ang[a] = box_cur[a];
    res.final_tilt_ang[a] = tilt_cur[a];
  }
}

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_MINIMIZE_HPP
