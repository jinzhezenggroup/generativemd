// SPDX-License-Identifier: GPL-3.0-or-later
// Multi-Core OpenMP C++17 CPU Engine for GenerativeMD (`device = "cpu"`, `omp_threads = N`).
//
// Runs 100% on multi-core CPUs with zero GPU required, using thread-local force accumulation
// buffers (`#pragma omp parallel`) to eliminate lock/atomic contention across 48+ cores.
// Supports:
//   - O(N) 3D cell-list neighbor list + periodic minimum-image wrapping
//   - Harmonic bonds, harmonic angles, periodic/RB dihedrals, 1-4 scaled pairs
//   - Virtual sites (2-body colinear, 3-body bisector, 3-body linear TIP4P) + chain-rule projection
//   - NBFix pair-specific LJ table overrides + isotropic long-range dispersion tail correction
//   - Shifted-force LJ 12-6 + Wolf/Fennell DSF or exact Ewald reciprocal-lattice electrostatics
//   - Strict FP64 Velocity Verlet, FIRE 2.0 minimizer, Bussi CSVR, and Langevin thermostats

#ifndef GENERATIVEMD_GMD_CPU_ENGINE_HPP
#define GENERATIVEMD_GMD_CPU_ENGINE_HPP

#include <dlfcn.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <stdexcept>

#include "gmd_progress.hpp"
#include <string>
#include <vector>

#include "generativeqc/c_api/mlip_cuda.h"
#include "generativemd/gmd_c_api.h"
#include "gmd_formats.hpp"
#include "gmd_minimize.hpp"

namespace gmd {

// Partition bond constraints into disjoint connected components so each cluster is solved
// independently by 1 GPU thread or 1 OpenMP task with zero atomic contention.
inline void build_constraint_clusters(
    int32_t n_atoms,
    int32_t n_cons,
    const int32_t* cons_atoms,
    const double* cons_dists,
    std::vector<int32_t>& out_cluster_ptr,
    std::vector<int32_t>& out_cluster_atoms,
    std::vector<double>& out_cluster_dists) {
  out_cluster_ptr.clear();
  out_cluster_atoms.clear();
  out_cluster_dists.clear();
  if (n_cons <= 0) {
    out_cluster_ptr.push_back(0);
    return;
  }
  std::vector<int32_t> parent(n_atoms);
  for (int32_t i = 0; i < n_atoms; ++i) parent[i] = i;
  auto find_root = [&](int32_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  for (int32_t c = 0; c < n_cons; ++c) {
    const int32_t ra = find_root(cons_atoms[2 * c + 0]);
    const int32_t rb = find_root(cons_atoms[2 * c + 1]);
    if (ra != rb) parent[rb] = ra;
  }
  std::vector<int32_t> root_to_cid(n_atoms, -1);
  int32_t n_clusters = 0;
  std::vector<int32_t> cons_cid(n_cons);
  for (int32_t c = 0; c < n_cons; ++c) {
    const int32_t r = find_root(cons_atoms[2 * c + 0]);
    if (root_to_cid[r] < 0) root_to_cid[r] = n_clusters++;
    cons_cid[c] = root_to_cid[r];
  }
  std::vector<int32_t> counts(n_clusters, 0);
  for (int32_t c = 0; c < n_cons; ++c) ++counts[cons_cid[c]];
  out_cluster_ptr.resize(n_clusters + 1, 0);
  for (int32_t cl = 0; cl < n_clusters; ++cl) {
    out_cluster_ptr[cl + 1] = out_cluster_ptr[cl] + counts[cl];
  }
  std::vector<int32_t> cursor = out_cluster_ptr;
  out_cluster_atoms.resize(static_cast<size_t>(n_cons) * 2);
  out_cluster_dists.resize(n_cons);
  for (int32_t c = 0; c < n_cons; ++c) {
    const int32_t pos = cursor[cons_cid[c]]++;
    out_cluster_atoms[2 * pos + 0] = cons_atoms[2 * c + 0];
    out_cluster_atoms[2 * pos + 1] = cons_atoms[2 * c + 1];
    out_cluster_dists[pos] = cons_dists[c];
  }
}

struct CpuEngine {
  static constexpr double kCpuMvv2e = 1.0364269656262174e-4;
  static constexpr double kCpuFtm2v = 1.0 / kCpuMvv2e;
  static constexpr double kCpuBoltzEv = 8.617333262145179e-5;
  static constexpr double kCpuCoulEvAng = 14.39964547842567;
  static constexpr double kCpuEvAng3ToBar = 1602176.634;
  static constexpr double kCpuPi = 3.14159265358979323846;
  static constexpr double kCpuTwoOverSqrtPi = 1.12837916709551257390;

  int32_t n_atoms = 0;
  int32_t num_threads = 1;
  double lo[3] = {0.0, 0.0, 0.0};
  double box[3] = {100.0, 100.0, 100.0};
  double tilt[3] = {0.0, 0.0, 0.0};
  int32_t pbc[3] = {1, 1, 1};
  GmdBox cell = GmdBox::ortho(lo, box, pbc);
  double skin = 1.0;

  void sync_cell() {
    cell = GmdBox::make(lo, box, tilt, pbc);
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

  std::vector<std::string> species_names;
  std::vector<int32_t> atom_species;
  std::vector<int32_t> atom_ids;
  std::vector<double> mass;
  std::vector<double> inv_mass;
  std::vector<double> x;
  std::vector<double> x_hold;
  GmdBox cell_hold{};
  int32_t n_img_hold[3] = {0, 0, 0};
  bool has_cell_hold = false;
  std::vector<double> v;
  std::vector<double> f;

  // Topology & classical/DMFF/CHARMM/Class-II force-field tables
  std::vector<int32_t> bond_atoms;
  std::vector<double> bond_params;
  std::vector<int32_t> ub_atoms;
  std::vector<double> ub_params;
  std::vector<int32_t> angle_atoms;
  std::vector<double> angle_params;
  std::vector<int32_t> dih_atoms;
  std::vector<double> dih_params;
  std::vector<int32_t> imp_atoms;
  std::vector<double> imp_params;

  int32_t cmap_grid_dim = 0;
  std::vector<int32_t> cmap_atoms;   // [9 * n_cmaps]
  std::vector<double> cmap_tables;   // [n_cmap_tables * dim * dim]

  std::vector<int32_t> qbond_atoms;  // [2 * n_qbonds]
  std::vector<double> qbond_params;  // [4 * n_qbonds]: (r0, k2, k3, k4)
  std::vector<int32_t> ba_atoms;     // [3 * n_ba]
  std::vector<double> ba_params;     // [5 * n_ba]: (r10, r20, theta0, k1, k2)

  // Holonomic rigid constraints (SETTLE + coupled-cluster RATTLE)
  int32_t n_settle = 0;
  std::vector<int32_t> settle_atoms;  // [3 * n_settle]
  std::vector<double> settle_params;  // [2 * n_settle]: (r_OH, r_HH)
  int32_t n_constraints = 0;
  int32_t n_clusters = 0;
  std::vector<int32_t> cluster_ptr;
  std::vector<int32_t> cluster_atoms;
  std::vector<double> cluster_dists;
  std::vector<double> x_prev;
  double cons_vir6[6] = {};

  bool enable_nonbonded = false;
  int32_t coul_method = 0;  // 0 = DSF, 1 = Ewald/PME
  int32_t disp_lrc = 0;
  double nb_rcut = 10.0;
  double coul_alpha = 0.20;
  int32_t comb_rule = 0;
  int32_t lj_form = 0;  // 0 = 12-6, 1 = Class-II 9-6
  std::vector<double> q;
  std::vector<double> sigma;
  std::vector<double> epsilon;

  // Optional NBFix pair-type lookup table & precomputed exact LRC sums
  int32_t n_lj_types = 0;
  std::vector<int32_t> atom_lj_type;
  std::vector<double> lj_sig_tab;
  std::vector<double> lj_eps_tab;
  double lrc_c6_sum = 0.0;
  double lrc_c12_sum = 0.0;

  // Virtual sites: type (1=colinear_dist, 2=bisector_dist, 3=linear3), atoms (v, p0, p1, p2), params (p0, p1)
  int32_t n_vsites = 0;
  std::vector<int32_t> vsite_types;
  std::vector<int32_t> vsite_atoms;   // [4 * n_vsites]
  std::vector<double> vsite_params;   // [2 * n_vsites]

  std::vector<int32_t> excl_pairs;
  std::vector<std::vector<int32_t>> excl_adj;
  std::vector<int32_t> p14_atoms;
  std::vector<double> p14_scales;

  // Half-list / full-list CPU CSR neighbor list over minimum-image pairs (i < j when large box, or general image shifts)
  struct NeighEdge {
    int32_t j;
    int8_t sx, sy, sz;
  };
  std::vector<int32_t> nlist_row_ptr;
  std::vector<NeighEdge> nlist_edges;

  // Thread-local scratch [num_threads][3 * n_atoms]
  std::vector<std::vector<double>> tls_f;

  // Optional compiled CPU/host MLIP bundles loaded via dlopen (`mlip_cuda.h` host C ABI)
  struct CpuMlipModel {
    void* dl = nullptr;
    gqc_mlip_cuda_handle_t handle = nullptr;
    gqc_mlip_cuda_get_info_fn get_info = nullptr;
    gqc_mlip_cuda_create_fn create = nullptr;
    gqc_mlip_cuda_destroy_fn destroy = nullptr;
    gqc_mlip_cuda_eval_host_fn eval_host = nullptr;
    gqc_mlip_cuda_last_error_fn last_error = nullptr;
    double rcut = 0.0;
    double scale = 1.0;
    std::vector<int32_t> sys_to_model_type;
    std::vector<int32_t> active_atoms;  // empty -> all atoms
  };
  std::vector<CpuMlipModel> cpu_mlip_models;
  double max_mlip_rcut = 0.0;

  CpuEngine() = default;
  CpuEngine(const CpuEngine&) = delete;
  CpuEngine& operator=(const CpuEngine&) = delete;

  ~CpuEngine() {
    for (auto& m : cpu_mlip_models) {
      if (m.handle && m.destroy) m.destroy(m.handle);
      if (m.dl) dlclose(m.dl);
    }
    cpu_mlip_models.clear();
  }

  void evaluate_cpu_mlips(bool need_e, bool need_v, double& pe, double vir6_loc[6]) {
    if (cpu_mlip_models.empty()) return;
    sync_cell();
    for (auto& m : cpu_mlip_models) {
      const bool has_subset = !m.active_atoms.empty();
      const int32_t nloc = has_subset ? static_cast<int32_t>(m.active_atoms.size()) : n_atoms;
      if (nloc <= 0) continue;

      const double rc = m.rcut;
      const double rc2 = rc * rc;
      // Build local + periodic ghost atoms within rc of the primary cell
      std::vector<double> x_all;
      std::vector<int32_t> type_all;
      std::vector<int32_t> ghost_owner;
      x_all.reserve(static_cast<size_t>(nloc) * 3 * 2);
      type_all.reserve(static_cast<size_t>(nloc) * 2);
      ghost_owner.reserve(static_cast<size_t>(nloc) * 2);

      std::vector<double> frac_loc(static_cast<size_t>(nloc) * 3);
      for (int32_t k = 0; k < nloc; ++k) {
        const int32_t gi = has_subset ? m.active_atoms[k] : k;
        double xi = x[3 * gi + 0], yi = x[3 * gi + 1], zi = x[3 * gi + 2];
        cell.wrap_point(xi, yi, zi);
        x_all.push_back(xi);
        x_all.push_back(yi);
        x_all.push_back(zi);
        const int32_t sp = atom_species[gi];
        const int32_t mt = (sp >= 0 && sp < static_cast<int32_t>(m.sys_to_model_type.size()))
                               ? m.sys_to_model_type[sp]
                               : -1;
        if (mt < 0) {
          throw std::runtime_error("CPU MLIP model does not cover system species '" +
                                   species_names[sp] + "'");
        }
        type_all.push_back(mt);
        ghost_owner.push_back(k);
        double s0, s1, s2;
        cell.cart_to_frac(xi - lo[0], yi - lo[1], zi - lo[2], s0, s1, s2);
        frac_loc[3 * k + 0] = s0;
        frac_loc[3 * k + 1] = s1;
        frac_loc[3 * k + 2] = s2;
      }

      int32_t n_img[3] = {0, 0, 0};
      double margin_f[3] = {0.0, 0.0, 0.0};
      for (int a = 0; a < 3; ++a) {
        if (pbc[a]) {
          margin_f[a] = (rc + 1e-4) / std::max(cell.h_perp[a], 1e-6);
          n_img[a] = std::max(1, static_cast<int32_t>(std::ceil(margin_f[a])));
        }
      }
      for (int sz = -n_img[2]; sz <= n_img[2]; ++sz) {
        for (int sy = -n_img[1]; sy <= n_img[1]; ++sy) {
          for (int sx = -n_img[0]; sx <= n_img[0]; ++sx) {
            if (sx == 0 && sy == 0 && sz == 0) continue;
            double shx, shy, shz;
            cell.frac_to_cart(static_cast<double>(sx), static_cast<double>(sy),
                              static_cast<double>(sz), shx, shy, shz);
            for (int32_t k = 0; k < nloc; ++k) {
              const double fs0 = frac_loc[3 * k + 0] + sx;
              const double fs1 = frac_loc[3 * k + 1] + sy;
              const double fs2 = frac_loc[3 * k + 2] + sz;
              if (pbc[0] && (fs0 < -margin_f[0] || fs0 > 1.0 + margin_f[0])) continue;
              if (pbc[1] && (fs1 < -margin_f[1] || fs1 > 1.0 + margin_f[1])) continue;
              if (pbc[2] && (fs2 < -margin_f[2] || fs2 > 1.0 + margin_f[2])) continue;
              x_all.push_back(x_all[3 * k + 0] + shx);
              x_all.push_back(x_all[3 * k + 1] + shy);
              x_all.push_back(x_all[3 * k + 2] + shz);
              type_all.push_back(type_all[k]);
              ghost_owner.push_back(k);
            }
          }
        }
      }
      const int32_t nall = static_cast<int32_t>(type_all.size());

      // Build exact neighbor list for all local atoms (O(N) 3D spatial grid for large systems)
      std::vector<std::vector<int32_t>> nbr_rows(nloc);
      if (nall <= 192) {
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int32_t i = 0; i < nloc; ++i) {
          const double xi = x_all[3 * i + 0], yi = x_all[3 * i + 1], zi = x_all[3 * i + 2];
          auto& row = nbr_rows[i];
          for (int32_t j = 0; j < nall; ++j) {
            if (j == i) continue;
            const double dx = x_all[3 * j + 0] - xi;
            const double dy = x_all[3 * j + 1] - yi;
            const double dz = x_all[3 * j + 2] - zi;
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > 0.0 && r2 < rc2) row.push_back(j);
          }
        }
      } else {
        double bmin[3] = {x_all[0], x_all[1], x_all[2]};
        double bmax[3] = {x_all[0], x_all[1], x_all[2]};
        for (int32_t k = 1; k < nall; ++k) {
          for (int a = 0; a < 3; ++a) {
            const double v_a = x_all[3 * k + a];
            if (v_a < bmin[a]) bmin[a] = v_a;
            if (v_a > bmax[a]) bmax[a] = v_a;
          }
        }
        const double inv_h = 1.0 / std::max(rc, 1e-3);
        int32_t gn[3] = {1, 1, 1};
        for (int a = 0; a < 3; ++a) {
          gn[a] = std::clamp(static_cast<int32_t>(std::floor((bmax[a] - bmin[a]) * inv_h)) + 1, 1, 256);
        }
        const double step[3] = {
            std::max(rc, (bmax[0] - bmin[0] + 1e-3) / gn[0]),
            std::max(rc, (bmax[1] - bmin[1] + 1e-3) / gn[1]),
            std::max(rc, (bmax[2] - bmin[2] + 1e-3) / gn[2]),
        };
        const int32_t ncells = gn[0] * gn[1] * gn[2];
        std::vector<int32_t> head(ncells, -1), next(nall, -1), cid(nall, 0);
        for (int32_t k = 0; k < nall; ++k) {
          const int32_t cx = std::clamp(static_cast<int32_t>((x_all[3 * k + 0] - bmin[0]) / step[0]), 0, gn[0] - 1);
          const int32_t cy = std::clamp(static_cast<int32_t>((x_all[3 * k + 1] - bmin[1]) / step[1]), 0, gn[1] - 1);
          const int32_t cz = std::clamp(static_cast<int32_t>((x_all[3 * k + 2] - bmin[2]) / step[2]), 0, gn[2] - 1);
          const int32_t c = (cz * gn[1] + cy) * gn[0] + cx;
          cid[k] = c;
          next[k] = head[c];
          head[c] = k;
        }
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int32_t i = 0; i < nloc; ++i) {
          const double xi = x_all[3 * i + 0], yi = x_all[3 * i + 1], zi = x_all[3 * i + 2];
          const int32_t c0 = cid[i];
          const int32_t cx0 = c0 % gn[0], tmp = c0 / gn[0], cy0 = tmp % gn[1], cz0 = tmp / gn[1];
          auto& row = nbr_rows[i];
          for (int dz = -1; dz <= 1; ++dz) {
            const int32_t cz = cz0 + dz;
            if (cz < 0 || cz >= gn[2]) continue;
            for (int dy = -1; dy <= 1; ++dy) {
              const int32_t cy = cy0 + dy;
              if (cy < 0 || cy >= gn[1]) continue;
              for (int dx = -1; dx <= 1; ++dx) {
                const int32_t cx = cx0 + dx;
                if (cx < 0 || cx >= gn[0]) continue;
                const int32_t nc = (cz * gn[1] + cy) * gn[0] + cx;
                for (int32_t j = head[nc]; j >= 0; j = next[j]) {
                  if (j == i) continue;
                  const double rx = x_all[3 * j + 0] - xi;
                  const double ry = x_all[3 * j + 1] - yi;
                  const double rz = x_all[3 * j + 2] - zi;
                  const double r2 = rx * rx + ry * ry + rz * rz;
                  if (r2 > 0.0 && r2 < rc2) row.push_back(j);
                }
              }
            }
          }
        }
      }

      std::vector<int32_t> ilist(nloc), numneigh(nloc);
      std::vector<const int32_t*> firstneigh(nloc);
      for (int32_t i = 0; i < nloc; ++i) {
        ilist[i] = i;
        numneigh[i] = static_cast<int32_t>(nbr_rows[i].size());
        firstneigh[i] = nbr_rows[i].empty() ? nullptr : nbr_rows[i].data();
      }

      gqc_mlip_cuda_host_view_t hv{};
      hv.nlocal = nloc;
      hv.nall = nall;
      hv.inum = nloc;
      hv.ilist = ilist.data();
      hv.numneigh = numneigh.data();
      hv.firstneigh = firstneigh.data();
      hv.neigh_mask = 0;
      hv.x = x_all.data();
      hv.type = type_all.data();
      hv.ghost_owner = ghost_owner.data();
      hv.coord_to_angstrom = 1.0;
      hv.energy_from_ev = 1.0;
      hv.force_from_ev_ang = 1.0;
      hv.virial_from_ev = 1.0;
      hv.compute_energy = need_e ? 1 : 0;
      hv.compute_virial = need_v ? 1 : 0;
      hv.newton_pair = 1;
      hv.total_charge = 0.0;
      hv.spin_multiplicity = 1.0;

      std::vector<double> f_m(static_cast<size_t>(nall) * 3, 0.0);
      double e_m = 0.0;
      double v_m[6] = {};
      const int32_t rc_eval =
          m.eval_host(m.handle, &hv, f_m.data(), nullptr, need_e ? &e_m : nullptr,
                      need_v ? v_m : nullptr);
      if (rc_eval != 0) {
        const char* err_s = m.last_error ? m.last_error(m.handle) : "eval_host failed";
        throw std::runtime_error(std::string("CPU MLIP eval_host failed (rc=") +
                                 std::to_string(rc_eval) + "): " + (err_s ? err_s : ""));
      }
      // Fold any residual unfolded ghost forces (safe no-op when bridge already folds via ghost_owner)
      for (int32_t k = nloc; k < nall; ++k) {
        const int32_t own = ghost_owner[k];
        f_m[3 * own + 0] += f_m[3 * k + 0];
        f_m[3 * own + 1] += f_m[3 * k + 1];
        f_m[3 * own + 2] += f_m[3 * k + 2];
      }
      const double sc = m.scale;
      if (need_e) pe += sc * e_m;
      if (need_v) {
        for (int c = 0; c < 6; ++c) vir6_loc[c] += sc * v_m[c];
      }
      for (int32_t k = 0; k < nloc; ++k) {
        const int32_t gi = has_subset ? m.active_atoms[k] : k;
        f[3 * gi + 0] += sc * f_m[3 * k + 0];
        f[3 * gi + 1] += sc * f_m[3 * k + 1];
        f[3 * gi + 2] += sc * f_m[3 * k + 2];
      }
    }
  }

  inline void host_mic(double ax, double ay, double az,
                       double bx, double by, double bz,
                       const double /*box*/[3], const int32_t /*pbc*/[3],
                       double& dx, double& dy, double& dz) const {
    cell.mic_delta(ax, ay, az, bx, by, bz, dx, dy, dz);
  }

  void place_virtual_sites() {
    for (int32_t s = 0; s < n_vsites; ++s) {
      const int32_t vt = vsite_types[s];
      const int32_t iv = vsite_atoms[4 * s + 0];
      const int32_t p0 = vsite_atoms[4 * s + 1];
      const int32_t p1 = vsite_atoms[4 * s + 2];
      const int32_t p2 = vsite_atoms[4 * s + 3];
      const double w1 = vsite_params[2 * s + 0];
      const double w2 = vsite_params[2 * s + 1];

      const double x0 = x[3 * p0 + 0], y0 = x[3 * p0 + 1], z0 = x[3 * p0 + 2];
      double u1x, u1y, u1z;
      host_mic(x0, y0, z0, x[3 * p1 + 0], x[3 * p1 + 1], x[3 * p1 + 2], box, pbc, u1x, u1y, u1z);

      if (vt == 1) {
        // DMFF colinear along (p0 - p1): u = r_p0 - r_p1 = -u1
        const double ux = -u1x, uy = -u1y, uz = -u1z;
        const double inv_r = 1.0 / std::sqrt(std::max(ux * ux + uy * uy + uz * uz, 1e-30));
        x[3 * iv + 0] = x0 + w1 * ux * inv_r;
        x[3 * iv + 1] = y0 + w1 * uy * inv_r;
        x[3 * iv + 2] = z0 + w1 * uz * inv_r;
      } else if (vt == 2) {
        // DMFF unit-bisector along norm(norm(p0-p1) + norm(p0-p2)) * d
        double u2x, u2y, u2z;
        host_mic(x0, y0, z0, x[3 * p2 + 0], x[3 * p2 + 1], x[3 * p2 + 2], box, pbc, u2x, u2y, u2z);
        const double ir1 = 1.0 / std::sqrt(std::max(u1x * u1x + u1y * u1y + u1z * u1z, 1e-30));
        const double ir2 = 1.0 / std::sqrt(std::max(u2x * u2x + u2y * u2y + u2z * u2z, 1e-30));
        const double bx_v = -(u1x * ir1 + u2x * ir2);
        const double by_v = -(u1y * ir1 + u2y * ir2);
        const double bz_v = -(u1z * ir1 + u2z * ir2);
        const double irb = 1.0 / std::sqrt(std::max(bx_v * bx_v + by_v * by_v + bz_v * bz_v, 1e-30));
        x[3 * iv + 0] = x0 + w1 * bx_v * irb;
        x[3 * iv + 1] = y0 + w1 * by_v * irb;
        x[3 * iv + 2] = z0 + w1 * bz_v * irb;
      } else {
        // Linear 3-particle site (TIP4P / OPC water M-site): r_v = r_0 + w1*(r_1 - r_0) + w2*(r_2 - r_0)
        double u2x, u2y, u2z;
        host_mic(x0, y0, z0, x[3 * p2 + 0], x[3 * p2 + 1], x[3 * p2 + 2], box, pbc, u2x, u2y, u2z);
        x[3 * iv + 0] = x0 + w1 * u1x + w2 * u2x;
        x[3 * iv + 1] = y0 + w1 * u1y + w2 * u2y;
        x[3 * iv + 2] = z0 + w1 * u1z + w2 * u2z;
      }
    }
  }

  void redistribute_virtual_site_forces(double vir6[6]) {
    for (int32_t s = 0; s < n_vsites; ++s) {
      const int32_t vt = vsite_types[s];
      const int32_t iv = vsite_atoms[4 * s + 0];
      const int32_t p0 = vsite_atoms[4 * s + 1];
      const int32_t p1 = vsite_atoms[4 * s + 2];
      const int32_t p2 = vsite_atoms[4 * s + 3];
      const double w1 = vsite_params[2 * s + 0];
      const double w2 = vsite_params[2 * s + 1];

      const double fvx = f[3 * iv + 0], fvy = f[3 * iv + 1], fvz = f[3 * iv + 2];
      f[3 * iv + 0] = 0.0;
      f[3 * iv + 1] = 0.0;
      f[3 * iv + 2] = 0.0;

      const double x0 = x[3 * p0 + 0], y0 = x[3 * p0 + 1], z0 = x[3 * p0 + 2];
      double u1x, u1y, u1z;
      host_mic(x0, y0, z0, x[3 * p1 + 0], x[3 * p1 + 1], x[3 * p1 + 2], box, pbc, u1x, u1y, u1z);

      if (vt == 1) {
        const double ux = -u1x, uy = -u1y, uz = -u1z;
        const double r2 = std::max(ux * ux + uy * uy + uz * uz, 1e-30);
        const double inv_r = 1.0 / std::sqrt(r2);
        const double u_dot_f = (ux * fvx + uy * fvy + uz * fvz) / r2;
        const double dfx = w1 * inv_r * (fvx - u_dot_f * ux);
        const double dfy = w1 * inv_r * (fvy - u_dot_f * uy);
        const double dfz = w1 * inv_r * (fvz - u_dot_f * uz);
        f[3 * p0 + 0] += fvx + dfx;
        f[3 * p0 + 1] += fvy + dfy;
        f[3 * p0 + 2] += fvz + dfz;
        f[3 * p1 + 0] -= dfx;
        f[3 * p1 + 1] -= dfy;
        f[3 * p1 + 2] -= dfz;
        if (vir6) {
          const double dvx = w1 * ux * inv_r, dvy = w1 * uy * inv_r, dvz = w1 * uz * inv_r;
          vir6[0] -= dvx * fvx;
          vir6[1] -= dvy * fvy;
          vir6[2] -= dvz * fvz;
          vir6[3] -= dvx * fvy;
          vir6[4] -= dvx * fvz;
          vir6[5] -= dvy * fvz;
        }
      } else if (vt == 2) {
        double u2x, u2y, u2z;
        host_mic(x0, y0, z0, x[3 * p2 + 0], x[3 * p2 + 1], x[3 * p2 + 2], box, pbc, u2x, u2y, u2z);
        const double r1_2 = std::max(u1x * u1x + u1y * u1y + u1z * u1z, 1e-30);
        const double r2_2 = std::max(u2x * u2x + u2y * u2y + u2z * u2z, 1e-30);
        const double ir1 = 1.0 / std::sqrt(r1_2), ir2 = 1.0 / std::sqrt(r2_2);
        const double bx_v = -(u1x * ir1 + u2x * ir2);
        const double by_v = -(u1y * ir1 + u2y * ir2);
        const double bz_v = -(u1z * ir1 + u2z * ir2);
        const double rb2 = std::max(bx_v * bx_v + by_v * by_v + bz_v * bz_v, 1e-30);
        const double irb = 1.0 / std::sqrt(rb2);
        const double b_dot_f = (bx_v * fvx + by_v * fvy + bz_v * fvz) / rb2;
        const double gbx = w1 * irb * (fvx - b_dot_f * bx_v);
        const double gby = w1 * irb * (fvy - b_dot_f * by_v);
        const double gbz = w1 * irb * (fvz - b_dot_f * bz_v);

        const double u1_dot_gb = (u1x * gbx + u1y * gby + u1z * gbz) / r1_2;
        const double f1x = -ir1 * (gbx - u1_dot_gb * u1x);
        const double f1y = -ir1 * (gby - u1_dot_gb * u1y);
        const double f1z = -ir1 * (gbz - u1_dot_gb * u1z);

        const double u2_dot_gb = (u2x * gbx + u2y * gby + u2z * gbz) / r2_2;
        const double f2x = -ir2 * (gbx - u2_dot_gb * u2x);
        const double f2y = -ir2 * (gby - u2_dot_gb * u2y);
        const double f2z = -ir2 * (gbz - u2_dot_gb * u2z);

        f[3 * p1 + 0] += f1x;
        f[3 * p1 + 1] += f1y;
        f[3 * p1 + 2] += f1z;
        f[3 * p2 + 0] += f2x;
        f[3 * p2 + 1] += f2y;
        f[3 * p2 + 2] += f2z;
        f[3 * p0 + 0] += fvx - f1x - f2x;
        f[3 * p0 + 1] += fvy - f1y - f2y;
        f[3 * p0 + 2] += fvz - f1z - f2z;
        if (vir6) {
          const double dvx = w1 * bx_v * irb, dvy = w1 * by_v * irb, dvz = w1 * bz_v * irb;
          vir6[0] -= dvx * fvx;
          vir6[1] -= dvy * fvy;
          vir6[2] -= dvz * fvz;
          vir6[3] -= dvx * fvy;
          vir6[4] -= dvx * fvz;
          vir6[5] -= dvy * fvz;
        }
      } else {
        const double w0 = 1.0 - w1 - w2;
        f[3 * p0 + 0] += w0 * fvx;
        f[3 * p0 + 1] += w0 * fvy;
        f[3 * p0 + 2] += w0 * fvz;
        f[3 * p1 + 0] += w1 * fvx;
        f[3 * p1 + 1] += w1 * fvy;
        f[3 * p1 + 2] += w1 * fvz;
        f[3 * p2 + 0] += w2 * fvx;
        f[3 * p2 + 1] += w2 * fvy;
        f[3 * p2 + 2] += w2 * fvz;
      }
    }
  }

  void rebuild_neighbors() {
    sync_cell();
    #pragma omp parallel for num_threads(num_threads) schedule(static)
    for (int32_t i = 0; i < n_atoms; ++i) {
      double xi = x[3 * i + 0], yi = x[3 * i + 1], zi = x[3 * i + 2];
      cell.wrap_point(xi, yi, zi);
      x[3 * i + 0] = xi;
      x[3 * i + 1] = yi;
      x[3 * i + 2] = zi;
      x_hold[3 * i + 0] = xi;
      x_hold[3 * i + 1] = yi;
      x_hold[3 * i + 2] = zi;
    }
    place_virtual_sites();

    if (!enable_nonbonded) {
      nlist_row_ptr.assign(n_atoms + 1, 0);
      nlist_edges.clear();
      cell_hold = cell;
      n_img_hold[0] = n_img_hold[1] = n_img_hold[2] = 0;
      has_cell_hold = true;
      return;
    }

    const double r_list = nb_rcut + skin;
    const double r_list2 = (r_list + 1e-3) * (r_list + 1e-3);
    int32_t n_img[3] = {0, 0, 0};
    int32_t nc[3] = {1, 1, 1};
    for (int a = 0; a < 3; ++a) {
      if (pbc[a]) {
        n_img[a] = std::max(1, static_cast<int32_t>(std::ceil((r_list + 1e-6) / cell.h_perp[a])));
      }
      nc[a] = std::max(1, static_cast<int32_t>(std::floor(cell.h_perp[a] / std::max(r_list, 1.0))));
    }
    cell_hold = cell;
    for (int a = 0; a < 3; ++a) n_img_hold[a] = n_img[a];
    has_cell_hold = true;

    const int32_t ncells = nc[0] * nc[1] * nc[2];
    std::vector<int32_t> head(ncells, -1), next(n_atoms, -1), atom_cid(n_atoms, 0);
    for (int32_t i = 0; i < n_atoms; ++i) {
      double s0, s1, s2;
      cell.cart_to_frac(x[3 * i + 0] - lo[0], x[3 * i + 1] - lo[1], x[3 * i + 2] - lo[2],
                        s0, s1, s2);
      int32_t cx = std::clamp(static_cast<int32_t>(std::floor(s0 * nc[0])), 0, nc[0] - 1);
      int32_t cy = std::clamp(static_cast<int32_t>(std::floor(s1 * nc[1])), 0, nc[1] - 1);
      int32_t cz = std::clamp(static_cast<int32_t>(std::floor(s2 * nc[2])), 0, nc[2] - 1);
      int32_t cid = (cz * nc[1] + cy) * nc[0] + cx;
      atom_cid[i] = cid;
      next[i] = head[cid];
      head[cid] = i;
    }

    std::vector<std::vector<NeighEdge>> per_atom(n_atoms);
    const bool use_cell_fast =
        (nc[0] >= 3 && nc[1] >= 3 && nc[2] >= 3 && n_img[0] <= 1 && n_img[1] <= 1 && n_img[2] <= 1);

    #pragma omp parallel for num_threads(num_threads) schedule(static)
    for (int32_t i = 0; i < n_atoms; ++i) {
      auto& row = per_atom[i];
      const double xi = x[3 * i + 0], yi = x[3 * i + 1], zi = x[3 * i + 2];
      if (use_cell_fast) {
        int32_t cid = atom_cid[i];
        int32_t cx0 = cid % nc[0];
        int32_t tmp = cid / nc[0];
        int32_t cy0 = tmp % nc[1];
        int32_t cz0 = tmp / nc[1];
        for (int dz = -1; dz <= 1; ++dz) {
          int32_t cz = cz0 + dz;
          int8_t sz = 0;
          if (cz < 0) {
            if (!pbc[2]) continue;
            cz += nc[2];
            sz = -1;
          } else if (cz >= nc[2]) {
            if (!pbc[2]) continue;
            cz -= nc[2];
            sz = 1;
          }
          for (int dy = -1; dy <= 1; ++dy) {
            int32_t cy = cy0 + dy;
            int8_t sy = 0;
            if (cy < 0) {
              if (!pbc[1]) continue;
              cy += nc[1];
              sy = -1;
            } else if (cy >= nc[1]) {
              if (!pbc[1]) continue;
              cy -= nc[1];
              sy = 1;
            }
            for (int dx = -1; dx <= 1; ++dx) {
              int32_t cx = cx0 + dx;
              int8_t sx = 0;
              if (cx < 0) {
                if (!pbc[0]) continue;
                cx += nc[0];
                sx = -1;
              } else if (cx >= nc[0]) {
                if (!pbc[0]) continue;
                cx -= nc[0];
                sx = 1;
              }
              double shx, shy, shz;
              cell.frac_to_cart(static_cast<double>(sx), static_cast<double>(sy),
                                static_cast<double>(sz), shx, shy, shz);
              int32_t ncid = (cz * nc[1] + cy) * nc[0] + cx;
              for (int32_t j = head[ncid]; j >= 0; j = next[j]) {
                if (j == i && sx == 0 && sy == 0 && sz == 0) continue;
                const double rx = (x[3 * j + 0] + shx) - xi;
                const double ry = (x[3 * j + 1] + shy) - yi;
                const double rz = (x[3 * j + 2] + shz) - zi;
                if (rx * rx + ry * ry + rz * rz < r_list2) {
                  row.push_back({j, sx, sy, sz});
                }
              }
            }
          }
        }
      } else {
        for (int sz = -n_img[2]; sz <= n_img[2]; ++sz) {
          for (int sy = -n_img[1]; sy <= n_img[1]; ++sy) {
            for (int sx = -n_img[0]; sx <= n_img[0]; ++sx) {
              double shx, shy, shz;
              cell.frac_to_cart(static_cast<double>(sx), static_cast<double>(sy),
                                static_cast<double>(sz), shx, shy, shz);
              for (int32_t j = 0; j < n_atoms; ++j) {
                if (j == i && sx == 0 && sy == 0 && sz == 0) continue;
                const double rx = (x[3 * j + 0] + shx) - xi;
                const double ry = (x[3 * j + 1] + shy) - yi;
                const double rz = (x[3 * j + 2] + shz) - zi;
                if (rx * rx + ry * ry + rz * rz < r_list2) {
                  row.push_back({j, static_cast<int8_t>(sx), static_cast<int8_t>(sy),
                                 static_cast<int8_t>(sz)});
                }
              }
            }
          }
        }
      }
    }

    nlist_row_ptr.resize(n_atoms + 1);
    int32_t cur = 0;
    for (int32_t i = 0; i < n_atoms; ++i) {
      nlist_row_ptr[i] = cur;
      cur += static_cast<int32_t>(per_atom[i].size());
    }
    nlist_row_ptr[n_atoms] = cur;
    nlist_edges.resize(cur);
    #pragma omp parallel for num_threads(num_threads) schedule(static)
    for (int32_t i = 0; i < n_atoms; ++i) {
      if (!per_atom[i].empty()) {
        std::memcpy(nlist_edges.data() + nlist_row_ptr[i], per_atom[i].data(),
                    per_atom[i].size() * sizeof(NeighEdge));
      }
    }
  }

  static inline void combine_lj_host(int32_t rule, double si, double sj, double ei, double ej,
                                     double& sig, double& eps) {
    if (rule == 2) {
      if (si > 0.0 && sj > 0.0) {
        const double si3 = si * si * si, sj3 = sj * sj * sj;
        const double s6_sum = si3 * si3 + sj3 * sj3;
        sig = std::pow(0.5 * s6_sum, 1.0 / 6.0);
        eps = 2.0 * std::sqrt(ei * ej) * (si3 * sj3) / s6_sum;
      } else {
        sig = 0.0;
        eps = 0.0;
      }
    } else {
      sig = (rule == 1) ? std::sqrt(si * sj) : 0.5 * (si + sj);
      eps = std::sqrt(ei * ej);
    }
  }

  inline void lookup_lj(int32_t i, int32_t j, double& sig, double& eps) const {
    if (n_lj_types > 0) {
      const int32_t ti = atom_lj_type[i];
      const int32_t tj = atom_lj_type[j];
      const size_t idx = static_cast<size_t>(ti) * n_lj_types + tj;
      sig = lj_sig_tab[idx];
      eps = lj_eps_tab[idx];
    } else {
      combine_lj_host(comb_rule, sigma[i], sigma[j], epsilon[i], epsilon[j], sig, eps);
    }
  }

  void precompute_lrc_sums() {
    lrc_c6_sum = 0.0;
    lrc_c12_sum = 0.0;
    if (!disp_lrc || !enable_nonbonded) return;
    auto accum_pair = [&](double w, double sig, double eps) {
      if (sig <= 0.0 || eps <= 0.0 || w <= 0.0) return;
      const double s3 = sig * sig * sig;
      const double s6 = s3 * s3;
      if (lj_form == 1) {
        lrc_c6_sum += w * 3.0 * eps * s6;
        lrc_c12_sum += w * 2.0 * eps * s6 * s3;  // stores C9 sum when lj_form == 1
      } else {
        lrc_c6_sum += w * 4.0 * eps * s6;
        lrc_c12_sum += w * 4.0 * eps * s6 * s6;
      }
    };
    if (n_lj_types > 0) {
      std::vector<double> counts(n_lj_types, 0.0);
      for (int32_t i = 0; i < n_atoms; ++i) counts[atom_lj_type[i]] += 1.0;
      for (int32_t a = 0; a < n_lj_types; ++a) {
        for (int32_t b = 0; b < n_lj_types; ++b) {
          accum_pair(counts[a] * counts[b],
                     lj_sig_tab[a * n_lj_types + b],
                     lj_eps_tab[a * n_lj_types + b]);
        }
      }
      return;
    }
    struct SigEpsClass {
      double sig, eps, cnt;
    };
    std::vector<SigEpsClass> classes;
    for (int32_t i = 0; i < n_atoms; ++i) {
      if (epsilon[i] <= 0.0 || sigma[i] <= 0.0) continue;
      bool found = false;
      for (auto& c : classes) {
        if (std::fabs(c.sig - sigma[i]) <= 1e-12 && std::fabs(c.eps - epsilon[i]) <= 1e-12) {
          c.cnt += 1.0;
          found = true;
          break;
        }
      }
      if (!found) classes.push_back({sigma[i], epsilon[i], 1.0});
    }
    for (const auto& ca : classes) {
      for (const auto& cb : classes) {
        double sig = 0.0, eps = 0.0;
        combine_lj_host(comb_rule, ca.sig, cb.sig, ca.eps, cb.eps, sig, eps);
        accum_pair(ca.cnt * cb.cnt, sig, eps);
      }
    }
  }

  double compute_dispersion_lrc(double& vir_diag_add) const {
    vir_diag_add = 0.0;
    if (!disp_lrc || !enable_nonbonded || nb_rcut <= 0.0) return 0.0;
    const double vol = box[0] * box[1] * box[2];
    const double rc3 = nb_rcut * nb_rcut * nb_rcut;
    if (lj_form == 1) {
      const double rc6 = rc3 * rc3;
      const double e_lrc =
          (2.0 * kCpuPi / vol) * (lrc_c12_sum / (6.0 * rc6) - lrc_c6_sum / (3.0 * rc3));
      const double w_tot =
          (4.0 * kCpuPi / vol) * (0.75 * lrc_c12_sum / rc6 - lrc_c6_sum / rc3);
      vir_diag_add = w_tot / 3.0;
      return e_lrc;
    }
    const double rc9 = rc3 * rc3 * rc3;
    const double e_lrc = (2.0 * kCpuPi / vol) * (lrc_c12_sum / (9.0 * rc9) - lrc_c6_sum / (3.0 * rc3));
    const double w_tot =
        (4.0 * kCpuPi / vol) * (2.0 * lrc_c12_sum / (9.0 * rc9) - lrc_c6_sum / (3.0 * rc3));
    vir_diag_add = w_tot / 3.0;
    return e_lrc;
  }

  // Exact OpenMP reciprocal Ewald sum for CPU PME/Ewald mode (`coul_method == 1`),
  // generalized to arbitrary triclinic cells via k(m) = 2*pi * (H^{-1})^T * m.
  void evaluate_cpu_ewald_reciprocal(double& pe_out, double vir6_out[6], bool need_v) {
    const double beta =
        (coul_alpha > 0.0) ? coul_alpha : (std::sqrt(-std::log(1e-5)) / std::max(nb_rcut, 4.0));
    const double vol = cell.volume();
    // K_max such that exp(-k^2 / (4*beta^2)) < 1e-6 -> k_max ~ 2 * beta * 3.8
    const double k_cut = 2.0 * beta * 3.8;
    double abc[3];
    cell.lattice_lengths(abc);
    const int32_t m0_max = std::max(1, static_cast<int32_t>(std::ceil(k_cut * abc[0] / (2.0 * kCpuPi))));
    const int32_t m1_max = std::max(1, static_cast<int32_t>(std::ceil(k_cut * abc[1] / (2.0 * kCpuPi))));
    const int32_t m2_max = std::max(1, static_cast<int32_t>(std::ceil(k_cut * abc[2] / (2.0 * kCpuPi))));

    struct KVec {
      double kx, ky, kz, g_val, mult;
    };
    std::vector<KVec> kvecs;
    const double inv_4b2 = 0.25 / (beta * beta);
    for (int32_t m0 = -m0_max; m0 <= m0_max; ++m0) {
      for (int32_t m1 = -m1_max; m1 <= m1_max; ++m1) {
        for (int32_t m2 = 0; m2 <= m2_max; ++m2) {
          if (m0 == 0 && m1 == 0 && m2 == 0) continue;
          if (m2 == 0 && (m0 < 0 || (m0 == 0 && m1 < 0))) continue;
          const double fm0 = static_cast<double>(m0);
          const double fm1 = static_cast<double>(m1);
          const double fm2 = static_cast<double>(m2);
          const double kx = 2.0 * kCpuPi * (cell.inv_lx * fm0);
          const double ky = 2.0 * kCpuPi * (cell.hinv_xy * fm0 + cell.inv_ly * fm1);
          const double kz =
              2.0 * kCpuPi * (cell.hinv_xz * fm0 + cell.hinv_yz * fm1 + cell.inv_lz * fm2);
          const double k2 = kx * kx + ky * ky + kz * kz;
          if (k2 > k_cut * k_cut) continue;
          const double g = (4.0 * kCpuPi * kCpuCoulEvAng / (vol * k2)) * std::exp(-k2 * inv_4b2);
          kvecs.push_back({kx, ky, kz, g, 2.0});
        }
      }
    }

    double pe_rec = 0.0;
    double w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0, w4 = 0.0, w5 = 0.0;

    #pragma omp parallel num_threads(num_threads) reduction(+ : pe_rec, w0, w1, w2, w3, w4, w5)
    {
      const int tid = omp_get_thread_num();
      auto& tf = tls_f[tid];
      #pragma omp for schedule(static)
      for (size_t ki = 0; ki < kvecs.size(); ++ki) {
        const auto& kv = kvecs[ki];
        double re = 0.0, im = 0.0;
        for (int32_t i = 0; i < n_atoms; ++i) {
          if (q[i] == 0.0) continue;
          const double kr = kv.kx * x[3 * i + 0] + kv.ky * x[3 * i + 1] + kv.kz * x[3 * i + 2];
          re += q[i] * std::cos(kr);
          im -= q[i] * std::sin(kr);
        }
        const double q2_mag = re * re + im * im;
        const double em = 0.5 * kv.mult * kv.g_val * q2_mag;
        pe_rec += em;
        if (need_v) {
          const double k2 = kv.kx * kv.kx + kv.ky * kv.ky + kv.kz * kv.kz;
          const double ck = 2.0 * (1.0 / k2 + inv_4b2);
          w0 += em * (1.0 - ck * kv.kx * kv.kx);
          w1 += em * (1.0 - ck * kv.ky * kv.ky);
          w2 += em * (1.0 - ck * kv.kz * kv.kz);
          w3 += em * (-ck * kv.kx * kv.ky);
          w4 += em * (-ck * kv.kx * kv.kz);
          w5 += em * (-ck * kv.ky * kv.kz);
        }
        // F_i = +mult * g_val * q_i * Im(e^{i k.r_i} * Q_hat(k)) * k
        // Since Q_hat = re + i*im and e^{i kr} = cos(kr) + i*sin(kr), Im(...) = sin(kr)*re + cos(kr)*im
        for (int32_t i = 0; i < n_atoms; ++i) {
          if (q[i] == 0.0) continue;
          const double kr = kv.kx * x[3 * i + 0] + kv.ky * x[3 * i + 1] + kv.kz * x[3 * i + 2];
          const double coeff = kv.mult * kv.g_val * q[i] * (std::sin(kr) * re + std::cos(kr) * im);
          tf[3 * i + 0] += coeff * kv.kx;
          tf[3 * i + 1] += coeff * kv.ky;
          tf[3 * i + 2] += coeff * kv.kz;
        }
      }
    }

    // Self energy + background + excluded erf subtraction
    double q2_sum = 0.0, q_sum = 0.0;
    for (int32_t i = 0; i < n_atoms; ++i) {
      q2_sum += q[i] * q[i];
      q_sum += q[i];
    }
    const double e_self = -(beta * 0.5 * kCpuTwoOverSqrtPi) * kCpuCoulEvAng * q2_sum;
    const double e_bg =
        (std::fabs(q_sum) > 1e-12)
            ? (-(kCpuPi * kCpuCoulEvAng / (2.0 * beta * beta * vol)) * (q_sum * q_sum))
            : 0.0;
    pe_rec += e_self + e_bg;
    if (need_v && std::fabs(e_bg) > 0.0) {
      w0 += e_bg;
      w1 += e_bg;
      w2 += e_bg;
    }

    const int32_t n_ex = static_cast<int32_t>(excl_pairs.size() / 2);
    for (int32_t e = 0; e < n_ex; ++e) {
      const int32_t i = excl_pairs[2 * e + 0];
      const int32_t j = excl_pairs[2 * e + 1];
      const double qq = kCpuCoulEvAng * q[i] * q[j];
      if (qq == 0.0) continue;
      double dx, dy, dz;
      host_mic(x[3 * i + 0], x[3 * i + 1], x[3 * i + 2],
               x[3 * j + 0], x[3 * j + 1], x[3 * j + 2], box, pbc, dx, dy, dz);
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double r = std::sqrt(std::max(r2, 1e-24));
      double f_over_r = 0.0;
      if (r > 1e-8) {
        const double erf_br = std::erf(beta * r);
        pe_rec -= qq * (erf_br / r);
        f_over_r =
            qq * (kCpuTwoOverSqrtPi * beta * r * std::exp(-beta * beta * r2) - erf_br) / (r2 * r);
      } else {
        pe_rec -= qq * kCpuTwoOverSqrtPi * beta;
      }
      const double fjx = f_over_r * dx, fjy = f_over_r * dy, fjz = f_over_r * dz;
      tls_f[0][3 * i + 0] -= fjx;
      tls_f[0][3 * i + 1] -= fjy;
      tls_f[0][3 * i + 2] -= fjz;
      tls_f[0][3 * j + 0] += fjx;
      tls_f[0][3 * j + 1] += fjy;
      tls_f[0][3 * j + 2] += fjz;
      if (need_v) {
        w0 += dx * fjx;
        w1 += dy * fjy;
        w2 += dz * fjz;
        w3 += dx * fjy;
        w4 += dx * fjz;
        w5 += dy * fjz;
      }
    }

    pe_out += pe_rec;
    if (need_v) {
      vir6_out[0] += w0;
      vir6_out[1] += w1;
      vir6_out[2] += w2;
      vir6_out[3] += w3;
      vir6_out[4] += w4;
      vir6_out[5] += w5;
    }
  }

  void evaluate(bool need_e, bool need_v, double& out_pe, double out_vir6[6]) {
    place_virtual_sites();

    if (static_cast<int32_t>(tls_f.size()) != num_threads) {
      tls_f.assign(num_threads, std::vector<double>(static_cast<size_t>(n_atoms) * 3, 0.0));
    }
    #pragma omp parallel num_threads(num_threads)
    {
      const int tid = omp_get_thread_num();
      std::fill(tls_f[tid].begin(), tls_f[tid].end(), 0.0);
    }

    double pe = 0.0;
    double w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0, w4 = 0.0, w5 = 0.0;

    const int32_t nb = static_cast<int32_t>(bond_atoms.size() / 2);
    const int32_t nub = static_cast<int32_t>(ub_atoms.size() / 2);
    const int32_t na = static_cast<int32_t>(angle_atoms.size() / 3);
    const int32_t nd = static_cast<int32_t>(dih_atoms.size() / 4);
    const int32_t nimp = static_cast<int32_t>(imp_atoms.size() / 4);
    const int32_t ncmap = static_cast<int32_t>(cmap_atoms.size() / 9);
    const int32_t nqb = static_cast<int32_t>(qbond_atoms.size() / 2);
    const int32_t nba = static_cast<int32_t>(ba_atoms.size() / 3);
    const int32_t np14 = static_cast<int32_t>(p14_atoms.size() / 2);
    const double beta_eff =
        (coul_method == 1 && coul_alpha <= 0.0)
            ? (std::sqrt(-std::log(1e-5)) / std::max(nb_rcut, 4.0))
            : coul_alpha;

    #pragma omp parallel num_threads(num_threads) reduction(+ : pe, w0, w1, w2, w3, w4, w5)
    {
      const int tid = omp_get_thread_num();
      double* tf = tls_f[tid].data();

      // 1. Harmonic bonds
      #pragma omp for schedule(static) nowait
      for (int32_t b = 0; b < nb; ++b) {
        const int32_t i = bond_atoms[2 * b + 0], j = bond_atoms[2 * b + 1];
        const double k = bond_params[2 * b + 0], r0 = bond_params[2 * b + 1];
        double dx, dy, dz;
        host_mic(x[3 * i + 0], x[3 * i + 1], x[3 * i + 2],
                 x[3 * j + 0], x[3 * j + 1], x[3 * j + 2], box, pbc, dx, dy, dz);
        const double r = std::sqrt(std::max(dx * dx + dy * dy + dz * dz, 1e-30));
        const double dr = r - r0;
        if (need_e) pe += 0.5 * k * dr * dr;
        const double fr = -k * dr / r;
        const double fjx = fr * dx, fjy = fr * dy, fjz = fr * dz;
        tf[3 * i + 0] -= fjx;
        tf[3 * i + 1] -= fjy;
        tf[3 * i + 2] -= fjz;
        tf[3 * j + 0] += fjx;
        tf[3 * j + 1] += fjy;
        tf[3 * j + 2] += fjz;
        if (need_v) {
          w0 += dx * fjx;
          w1 += dy * fjy;
          w2 += dz * fjz;
          w3 += dx * fjy;
          w4 += dx * fjz;
          w5 += dy * fjz;
        }
      }

      // 2. Harmonic angles
      #pragma omp for schedule(static) nowait
      for (int32_t a = 0; a < na; ++a) {
        const int32_t i = angle_atoms[3 * a + 0], j = angle_atoms[3 * a + 1], k = angle_atoms[3 * a + 2];
        const double kt = angle_params[2 * a + 0], th0 = angle_params[2 * a + 1];
        double ux, uy, uz, wx, wy, wz;
        host_mic(x[3 * j + 0], x[3 * j + 1], x[3 * j + 2],
                 x[3 * i + 0], x[3 * i + 1], x[3 * i + 2], box, pbc, ux, uy, uz);
        host_mic(x[3 * j + 0], x[3 * j + 1], x[3 * j + 2],
                 x[3 * k + 0], x[3 * k + 1], x[3 * k + 2], box, pbc, wx, wy, wz);
        const double iru = 1.0 / std::sqrt(std::max(ux * ux + uy * uy + uz * uz, 1e-30));
        const double irw = 1.0 / std::sqrt(std::max(wx * wx + wy * wy + wz * wz, 1e-30));
        const double c = std::clamp((ux * wx + uy * wy + uz * wz) * iru * irw, -1.0, 1.0);
        const double dth = std::acos(c) - th0;
        if (need_e) pe += 0.5 * kt * dth * dth;
        const double pre = kt * dth / std::max(std::sqrt(std::max(0.0, 1.0 - c * c)), 1e-12);
        const double fix = pre * iru * (wx * irw - c * ux * iru);
        const double fiy = pre * iru * (wy * irw - c * uy * iru);
        const double fiz = pre * iru * (wz * irw - c * uz * iru);
        const double fkx = pre * irw * (ux * iru - c * wx * irw);
        const double fky = pre * irw * (uy * iru - c * wy * irw);
        const double fkz = pre * irw * (uz * iru - c * wz * irw);
        tf[3 * i + 0] += fix;
        tf[3 * i + 1] += fiy;
        tf[3 * i + 2] += fiz;
        tf[3 * k + 0] += fkx;
        tf[3 * k + 1] += fky;
        tf[3 * k + 2] += fkz;
        tf[3 * j + 0] -= (fix + fkx);
        tf[3 * j + 1] -= (fiy + fky);
        tf[3 * j + 2] -= (fiz + fkz);
        if (need_v) {
          w0 += ux * fix + wx * fkx;
          w1 += uy * fiy + wy * fky;
          w2 += uz * fiz + wz * fkz;
          w3 += ux * fiy + wx * fky;
          w4 += ux * fiz + wx * fkz;
          w5 += uy * fiz + wy * fkz;
        }
      }

      // 3. Periodic dihedrals
      #pragma omp for schedule(static) nowait
      for (int32_t d = 0; d < nd; ++d) {
        const int32_t i = dih_atoms[4 * d + 0], j = dih_atoms[4 * d + 1],
                      k = dih_atoms[4 * d + 2], l = dih_atoms[4 * d + 3];
        const double kp = dih_params[3 * d + 0], mult = dih_params[3 * d + 1],
                     ph = dih_params[3 * d + 2];
        double b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
        host_mic(x[3 * i + 0], x[3 * i + 1], x[3 * i + 2],
                 x[3 * j + 0], x[3 * j + 1], x[3 * j + 2], box, pbc, b1x, b1y, b1z);
        host_mic(x[3 * j + 0], x[3 * j + 1], x[3 * j + 2],
                 x[3 * k + 0], x[3 * k + 1], x[3 * k + 2], box, pbc, b2x, b2y, b2z);
        host_mic(x[3 * k + 0], x[3 * k + 1], x[3 * k + 2],
                 x[3 * l + 0], x[3 * l + 1], x[3 * l + 2], box, pbc, b3x, b3y, b3z);
        const double mx = b1y * b2z - b1z * b2y, my = b1z * b2x - b1x * b2z,
                     mz = b1x * b2y - b1y * b2x;
        const double nx = b2y * b3z - b2z * b3y, ny = b2z * b3x - b2x * b3z,
                     nz = b2x * b3y - b2y * b3x;
        const double b2_sq = std::max(b2x * b2x + b2y * b2y + b2z * b2z, 1e-30);
        const double b2_n = std::sqrt(b2_sq);
        const double m_sq = std::max(mx * mx + my * my + mz * mz, 1e-30);
        const double n_sq = std::max(nx * nx + ny * ny + nz * nz, 1e-30);
        const double phi = std::atan2(b2_n * (b1x * nx + b1y * ny + b1z * nz),
                                      mx * nx + my * ny + mz * nz);
        const double arg = mult * phi - ph;
        if (need_e) pe += kp * (1.0 + std::cos(arg));
        const double ndedp = kp * mult * std::sin(arg);
        const double sm = -b2_n / m_sq, sn = b2_n / n_sq;
        const double gix = sm * mx, giy = sm * my, giz = sm * mz;
        const double glx = sn * nx, gly = sn * ny, glz = sn * nz;
        const double c12 = (b1x * b2x + b1y * b2y + b1z * b2z) / b2_sq;
        const double c32 = (b3x * b2x + b3y * b2y + b3z * b2z) / b2_sq;
        const double gjx = -(1.0 + c12) * gix + c32 * glx;
        const double gjy = -(1.0 + c12) * giy + c32 * gly;
        const double gjz = -(1.0 + c12) * giz + c32 * glz;
        const double fix = ndedp * gix, fiy = ndedp * giy, fiz = ndedp * giz;
        const double fjx = ndedp * gjx, fjy = ndedp * gjy, fjz = ndedp * gjz;
        const double flx = ndedp * glx, fly = ndedp * gly, flz = ndedp * glz;
        const double fkx = -(fix + fjx + flx), fky = -(fiy + fjy + fly),
                     fkz = -(fiz + fjz + flz);
        tf[3 * i + 0] += fix;
        tf[3 * i + 1] += fiy;
        tf[3 * i + 2] += fiz;
        tf[3 * j + 0] += fjx;
        tf[3 * j + 1] += fjy;
        tf[3 * j + 2] += fjz;
        tf[3 * k + 0] += fkx;
        tf[3 * k + 1] += fky;
        tf[3 * k + 2] += fkz;
        tf[3 * l + 0] += flx;
        tf[3 * l + 1] += fly;
        tf[3 * l + 2] += flz;
        if (need_v) {
          const double rlx = b2x + b3x, rly = b2y + b3y, rlz = b2z + b3z;
          w0 += (-b1x) * fix + b2x * fkx + rlx * flx;
          w1 += (-b1y) * fiy + b2y * fky + rly * fly;
          w2 += (-b1z) * fiz + b2z * fkz + rlz * flz;
          w3 += (-b1x) * fiy + b2x * fky + rlx * fly;
          w4 += (-b1x) * fiz + b2x * fkz + rlx * flz;
          w5 += (-b1y) * fiz + b2y * fkz + rly * flz;
        }
      }

      // 3b. CHARMM Urey-Bradley 1-3 harmonic bonds
      #pragma omp for schedule(static) nowait
      for (int32_t b = 0; b < nub; ++b) {
        const int32_t i = ub_atoms[2 * b + 0], j = ub_atoms[2 * b + 1];
        const double k = ub_params[2 * b + 0], r0 = ub_params[2 * b + 1];
        double dx, dy, dz;
        host_mic(x[3 * i + 0], x[3 * i + 1], x[3 * i + 2],
                 x[3 * j + 0], x[3 * j + 1], x[3 * j + 2], box, pbc, dx, dy, dz);
        const double r = std::sqrt(std::max(dx * dx + dy * dy + dz * dz, 1e-30));
        const double dr = r - r0;
        if (need_e) pe += 0.5 * k * dr * dr;
        const double fr = -k * dr / r;
        const double fjx = fr * dx, fjy = fr * dy, fjz = fr * dz;
        tf[3 * i + 0] -= fjx; tf[3 * i + 1] -= fjy; tf[3 * i + 2] -= fjz;
        tf[3 * j + 0] += fjx; tf[3 * j + 1] += fjy; tf[3 * j + 2] += fjz;
        if (need_v) {
          w0 += dx * fjx; w1 += dy * fjy; w2 += dz * fjz;
          w3 += dx * fjy; w4 += dx * fjz; w5 += dy * fjz;
        }
      }

      // 3c. CHARMM Harmonic Impropers: E = 0.5 * k * (psi - psi0)^2
      #pragma omp for schedule(static) nowait
      for (int32_t d = 0; d < nimp; ++d) {
        const int32_t i = imp_atoms[4 * d + 0], j = imp_atoms[4 * d + 1],
                      k = imp_atoms[4 * d + 2], l = imp_atoms[4 * d + 3];
        const double kpsi = imp_params[2 * d + 0], psi0 = imp_params[2 * d + 1];
        double b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
        host_mic(x[3 * i + 0], x[3 * i + 1], x[3 * i + 2],
                 x[3 * j + 0], x[3 * j + 1], x[3 * j + 2], box, pbc, b1x, b1y, b1z);
        host_mic(x[3 * j + 0], x[3 * j + 1], x[3 * j + 2],
                 x[3 * k + 0], x[3 * k + 1], x[3 * k + 2], box, pbc, b2x, b2y, b2z);
        host_mic(x[3 * k + 0], x[3 * k + 1], x[3 * k + 2],
                 x[3 * l + 0], x[3 * l + 1], x[3 * l + 2], box, pbc, b3x, b3y, b3z);
        const double mx = b1y * b2z - b1z * b2y, my = b1z * b2x - b1x * b2z,
                     mz = b1x * b2y - b1y * b2x;
        const double nx = b2y * b3z - b2z * b3y, ny = b2z * b3x - b2x * b3z,
                     nz = b2x * b3y - b2y * b3x;
        const double b2_sq = std::max(b2x * b2x + b2y * b2y + b2z * b2z, 1e-30);
        const double b2_n = std::sqrt(b2_sq);
        const double m_sq = std::max(mx * mx + my * my + mz * mz, 1e-30);
        const double n_sq = std::max(nx * nx + ny * ny + nz * nz, 1e-30);
        const double psi = std::atan2(b2_n * (b1x * nx + b1y * ny + b1z * nz),
                                      mx * nx + my * ny + mz * nz);
        const double dpsi = std::atan2(std::sin(psi - psi0), std::cos(psi - psi0));
        if (need_e) pe += 0.5 * kpsi * dpsi * dpsi;
        const double ndedp = -kpsi * dpsi;
        const double sm = -b2_n / m_sq, sn = b2_n / n_sq;
        const double gix = sm * mx, giy = sm * my, giz = sm * mz;
        const double glx = sn * nx, gly = sn * ny, glz = sn * nz;
        const double c12 = (b1x * b2x + b1y * b2y + b1z * b2z) / b2_sq;
        const double c32 = (b3x * b2x + b3y * b2y + b3z * b2z) / b2_sq;
        const double gjx = -(1.0 + c12) * gix + c32 * glx;
        const double gjy = -(1.0 + c12) * giy + c32 * gly;
        const double gjz = -(1.0 + c12) * giz + c32 * glz;
        const double fix = ndedp * gix, fiy = ndedp * giy, fiz = ndedp * giz;
        const double fjx = ndedp * gjx, fjy = ndedp * gjy, fjz = ndedp * gjz;
        const double flx = ndedp * glx, fly = ndedp * gly, flz = ndedp * glz;
        const double fkx = -(fix + fjx + flx), fky = -(fiy + fjy + fly),
                     fkz = -(fiz + fjz + flz);
        tf[3 * i + 0] += fix; tf[3 * i + 1] += fiy; tf[3 * i + 2] += fiz;
        tf[3 * j + 0] += fjx; tf[3 * j + 1] += fjy; tf[3 * j + 2] += fjz;
        tf[3 * k + 0] += fkx; tf[3 * k + 1] += fky; tf[3 * k + 2] += fkz;
        tf[3 * l + 0] += flx; tf[3 * l + 1] += fly; tf[3 * l + 2] += flz;
        if (need_v) {
          const double rlx = b2x + b3x, rly = b2y + b3y, rlz = b2z + b3z;
          w0 += (-b1x) * fix + b2x * fkx + rlx * flx;
          w1 += (-b1y) * fiy + b2y * fky + rly * fly;
          w2 += (-b1z) * fiz + b2z * fkz + rlz * flz;
          w3 += (-b1x) * fiy + b2x * fky + rlx * fly;
          w4 += (-b1x) * fiz + b2x * fkz + rlx * flz;
          w5 += (-b1y) * fiz + b2y * fkz + rly * flz;
        }
      }

      // 3d. CHARMM 2D CMAP Backbone Grid Correction
      if (cmap_grid_dim >= 4) {
        #pragma omp for schedule(static) nowait
        for (int32_t c = 0; c < ncmap; ++c) {
          auto dih_eval = [&](int32_t ia, int32_t ja, int32_t ka, int32_t la,
                              double b1[3], double b2[3], double b3[3],
                              double gi[3], double gj[3], double gk[3], double gl[3]) {
            host_mic(x[3 * ia + 0], x[3 * ia + 1], x[3 * ia + 2],
                     x[3 * ja + 0], x[3 * ja + 1], x[3 * ja + 2], box, pbc, b1[0], b1[1], b1[2]);
            host_mic(x[3 * ja + 0], x[3 * ja + 1], x[3 * ja + 2],
                     x[3 * ka + 0], x[3 * ka + 1], x[3 * ka + 2], box, pbc, b2[0], b2[1], b2[2]);
            host_mic(x[3 * ka + 0], x[3 * ka + 1], x[3 * ka + 2],
                     x[3 * la + 0], x[3 * la + 1], x[3 * la + 2], box, pbc, b3[0], b3[1], b3[2]);
            const double mx = b1[1] * b2[2] - b1[2] * b2[1];
            const double my = b1[2] * b2[0] - b1[0] * b2[2];
            const double mz = b1[0] * b2[1] - b1[1] * b2[0];
            const double nx = b2[1] * b3[2] - b2[2] * b3[1];
            const double ny = b2[2] * b3[0] - b2[0] * b3[2];
            const double nz = b2[0] * b3[1] - b2[1] * b3[0];
            const double b2_sq = std::max(b2[0] * b2[0] + b2[1] * b2[1] + b2[2] * b2[2], 1e-30);
            const double b2_n = std::sqrt(b2_sq);
            const double m_sq = std::max(mx * mx + my * my + mz * mz, 1e-30);
            const double n_sq = std::max(nx * nx + ny * ny + nz * nz, 1e-30);
            const double sm = -b2_n / m_sq, sn = b2_n / n_sq;
            gi[0] = sm * mx; gi[1] = sm * my; gi[2] = sm * mz;
            gl[0] = sn * nx; gl[1] = sn * ny; gl[2] = sn * nz;
            const double c12 = (b1[0] * b2[0] + b1[1] * b2[1] + b1[2] * b2[2]) / b2_sq;
            const double c32 = (b3[0] * b2[0] + b3[1] * b2[1] + b3[2] * b2[2]) / b2_sq;
            for (int q = 0; q < 3; ++q) {
              gj[q] = -(1.0 + c12) * gi[q] + c32 * gl[q];
              gk[q] = -(gi[q] + gj[q] + gl[q]);
            }
            return std::atan2(b2_n * (b1[0] * nx + b1[1] * ny + b1[2] * nz),
                              mx * nx + my * ny + mz * nz);
          };

          const int32_t i1 = cmap_atoms[9 * c + 0], j1 = cmap_atoms[9 * c + 1],
                        k1 = cmap_atoms[9 * c + 2], l1 = cmap_atoms[9 * c + 3];
          const int32_t i2 = cmap_atoms[9 * c + 4], j2 = cmap_atoms[9 * c + 5],
                        k2 = cmap_atoms[9 * c + 6], l2 = cmap_atoms[9 * c + 7];
          const int32_t map_id = cmap_atoms[9 * c + 8];
          double a1[3], a2[3], a3[3], gi1[3], gj1[3], gk1[3], gl1[3];
          double c1[3], c2[3], c3[3], gi2[3], gj2[3], gk2[3], gl2[3];
          const double phi = dih_eval(i1, j1, k1, l1, a1, a2, a3, gi1, gj1, gk1, gl1);
          const double psi = dih_eval(i2, j2, k2, l2, c1, c2, c3, gi2, gj2, gk2, gl2);

          const double inv_step = static_cast<double>(cmap_grid_dim) / (2.0 * kCpuPi);
          const double s_phi = (phi + kCpuPi) * inv_step;
          const double s_psi = (psi + kCpuPi) * inv_step;
          const int32_t p0 = static_cast<int32_t>(std::floor(s_phi));
          const int32_t q0 = static_cast<int32_t>(std::floor(s_psi));
          const double u = s_phi - static_cast<double>(p0);
          const double v_f = s_psi - static_cast<double>(q0);
          const double u2 = u * u, u3 = u2 * u, v2 = v_f * v_f, v3 = v2 * v_f;
          const double wu[4] = {0.5 * (-u + 2.0 * u2 - u3), 0.5 * (2.0 - 5.0 * u2 + 3.0 * u3),
                                0.5 * (u + 4.0 * u2 - 3.0 * u3), 0.5 * (-u2 + u3)};
          const double dwu[4] = {0.5 * (-1.0 + 4.0 * u - 3.0 * u2), 0.5 * (-10.0 * u + 9.0 * u2),
                                 0.5 * (1.0 + 8.0 * u - 9.0 * u2), 0.5 * (-2.0 * u + 3.0 * u2)};
          const double wv[4] = {0.5 * (-v_f + 2.0 * v2 - v3), 0.5 * (2.0 - 5.0 * v2 + 3.0 * v3),
                                0.5 * (v_f + 4.0 * v2 - 3.0 * v3), 0.5 * (-v2 + v3)};
          const double dwv[4] = {0.5 * (-1.0 + 4.0 * v_f - 3.0 * v2), 0.5 * (-10.0 * v_f + 9.0 * v2),
                                 0.5 * (1.0 + 8.0 * v_f - 9.0 * v2), 0.5 * (-2.0 * v_f + 3.0 * v2)};
          const double* tab = cmap_tables.data() + static_cast<size_t>(map_id) * cmap_grid_dim * cmap_grid_dim;
          double ec = 0.0, dedphi = 0.0, dedpsi = 0.0;
          for (int a = 0; a < 4; ++a) {
            int32_t ip = (p0 + a - 1) % cmap_grid_dim;
            if (ip < 0) ip += cmap_grid_dim;
            for (int b = 0; b < 4; ++b) {
              int32_t iq = (q0 + b - 1) % cmap_grid_dim;
              if (iq < 0) iq += cmap_grid_dim;
              const double tv = tab[ip * cmap_grid_dim + iq];
              ec += wu[a] * wv[b] * tv;
              dedphi += dwu[a] * wv[b] * tv;
              dedpsi += wu[a] * dwv[b] * tv;
            }
          }
          if (need_e) pe += ec;
          const double n1 = -dedphi * inv_step, n2 = -dedpsi * inv_step;
          for (int q = 0; q < 3; ++q) {
            tf[3 * i1 + q] += n1 * gi1[q]; tf[3 * j1 + q] += n1 * gj1[q];
            tf[3 * k1 + q] += n1 * gk1[q]; tf[3 * l1 + q] += n1 * gl1[q];
            tf[3 * i2 + q] += n2 * gi2[q]; tf[3 * j2 + q] += n2 * gj2[q];
            tf[3 * k2 + q] += n2 * gk2[q]; tf[3 * l2 + q] += n2 * gl2[q];
          }
          if (need_v) {
            const double rl1[3] = {a2[0] + a3[0], a2[1] + a3[1], a2[2] + a3[2]};
            const double rl2[3] = {c2[0] + c3[0], c2[1] + c3[1], c2[2] + c3[2]};
            w0 += n1 * (-a1[0] * gi1[0] + a2[0] * gk1[0] + rl1[0] * gl1[0]) +
                  n2 * (-c1[0] * gi2[0] + c2[0] * gk2[0] + rl2[0] * gl2[0]);
            w1 += n1 * (-a1[1] * gi1[1] + a2[1] * gk1[1] + rl1[1] * gl1[1]) +
                  n2 * (-c1[1] * gi2[1] + c2[1] * gk2[1] + rl2[1] * gl2[1]);
            w2 += n1 * (-a1[2] * gi1[2] + a2[2] * gk1[2] + rl1[2] * gl1[2]) +
                  n2 * (-c1[2] * gi2[2] + c2[2] * gk2[2] + rl2[2] * gl2[2]);
            w3 += n1 * (-a1[0] * gi1[1] + a2[0] * gk1[1] + rl1[0] * gl1[1]) +
                  n2 * (-c1[0] * gi2[1] + c2[0] * gk2[1] + rl2[0] * gl2[1]);
            w4 += n1 * (-a1[0] * gi1[2] + a2[0] * gk1[2] + rl1[0] * gl1[2]) +
                  n2 * (-c1[0] * gi2[2] + c2[0] * gk2[2] + rl2[0] * gl2[2]);
            w5 += n1 * (-a1[1] * gi1[2] + a2[1] * gk1[2] + rl1[1] * gl1[2]) +
                  n2 * (-c1[1] * gi2[2] + c2[1] * gk2[2] + rl2[1] * gl2[2]);
          }
        }
      }

      // 3e. Class-II Quartic Bonds & Bond-Angle Cross Terms
      #pragma omp for schedule(static) nowait
      for (int32_t b = 0; b < nqb; ++b) {
        const int32_t i = qbond_atoms[2 * b + 0], j = qbond_atoms[2 * b + 1];
        const double r0 = qbond_params[4 * b + 0], k2 = qbond_params[4 * b + 1],
                     k3 = qbond_params[4 * b + 2], k4 = qbond_params[4 * b + 3];
        double dx, dy, dz;
        host_mic(x[3 * i + 0], x[3 * i + 1], x[3 * i + 2],
                 x[3 * j + 0], x[3 * j + 1], x[3 * j + 2], box, pbc, dx, dy, dz);
        const double r = std::sqrt(std::max(dx * dx + dy * dy + dz * dz, 1e-30));
        const double dr = r - r0, dr2 = dr * dr;
        if (need_e) pe += dr2 * (k2 + k3 * dr + k4 * dr2);
        const double fr = -dr * (2.0 * k2 + 3.0 * k3 * dr + 4.0 * k4 * dr2) / r;
        const double fjx = fr * dx, fjy = fr * dy, fjz = fr * dz;
        tf[3 * i + 0] -= fjx; tf[3 * i + 1] -= fjy; tf[3 * i + 2] -= fjz;
        tf[3 * j + 0] += fjx; tf[3 * j + 1] += fjy; tf[3 * j + 2] += fjz;
        if (need_v) {
          w0 += dx * fjx; w1 += dy * fjy; w2 += dz * fjz;
          w3 += dx * fjy; w4 += dx * fjz; w5 += dy * fjz;
        }
      }

      #pragma omp for schedule(static) nowait
      for (int32_t a = 0; a < nba; ++a) {
        const int32_t i = ba_atoms[3 * a + 0], j = ba_atoms[3 * a + 1], k = ba_atoms[3 * a + 2];
        const double r10 = ba_params[5 * a + 0], r20 = ba_params[5 * a + 1],
                     th0 = ba_params[5 * a + 2], k1 = ba_params[5 * a + 3], k2 = ba_params[5 * a + 4];
        double ux, uy, uz, wx, wy, wz;
        host_mic(x[3 * j + 0], x[3 * j + 1], x[3 * j + 2],
                 x[3 * i + 0], x[3 * i + 1], x[3 * i + 2], box, pbc, ux, uy, uz);
        host_mic(x[3 * j + 0], x[3 * j + 1], x[3 * j + 2],
                 x[3 * k + 0], x[3 * k + 1], x[3 * k + 2], box, pbc, wx, wy, wz);
        const double ru = std::sqrt(std::max(ux * ux + uy * uy + uz * uz, 1e-30));
        const double rw = std::sqrt(std::max(wx * wx + wy * wy + wz * wz, 1e-30));
        const double iru = 1.0 / ru, irw = 1.0 / rw;
        const double c = std::clamp((ux * wx + uy * wy + uz * wz) * iru * irw, -1.0, 1.0);
        const double dth = std::acos(c) - th0;
        const double s_rad = k1 * (ru - r10) + k2 * (rw - r20);
        if (need_e) pe += s_rad * dth;
        const double pre = s_rad / std::max(std::sqrt(std::max(0.0, 1.0 - c * c)), 1e-12);
        const double fix = pre * iru * (wx * irw - c * ux * iru) - (k1 * dth * iru) * ux;
        const double fiy = pre * iru * (wy * irw - c * uy * iru) - (k1 * dth * iru) * uy;
        const double fiz = pre * iru * (wz * irw - c * uz * iru) - (k1 * dth * iru) * uz;
        const double fkx = pre * irw * (ux * iru - c * wx * irw) - (k2 * dth * irw) * wx;
        const double fky = pre * irw * (uy * iru - c * wy * irw) - (k2 * dth * irw) * wy;
        const double fkz = pre * irw * (uz * iru - c * wz * irw) - (k2 * dth * irw) * wz;
        tf[3 * i + 0] += fix; tf[3 * i + 1] += fiy; tf[3 * i + 2] += fiz;
        tf[3 * k + 0] += fkx; tf[3 * k + 1] += fky; tf[3 * k + 2] += fkz;
        tf[3 * j + 0] -= (fix + fkx); tf[3 * j + 1] -= (fiy + fky); tf[3 * j + 2] -= (fiz + fkz);
        if (need_v) {
          w0 += ux * fix + wx * fkx; w1 += uy * fiy + wy * fky; w2 += uz * fiz + wz * fkz;
          w3 += ux * fiy + wx * fky; w4 += ux * fiz + wx * fkz; w5 += uy * fiz + wy * fkz;
        }
      }

      // 4. 1-4 scaled pairs
      #pragma omp for schedule(static) nowait
      for (int32_t p = 0; p < np14; ++p) {
        const int32_t i = p14_atoms[2 * p + 0], j = p14_atoms[2 * p + 1];
        const double slj = p14_scales[2 * p + 0], sqq = p14_scales[2 * p + 1];
        double dx, dy, dz;
        host_mic(x[3 * i + 0], x[3 * i + 1], x[3 * i + 2],
                 x[3 * j + 0], x[3 * j + 1], x[3 * j + 2], box, pbc, dx, dy, dz);
        const double r2 = std::max(dx * dx + dy * dy + dz * dz, 1e-24);
        const double ir2 = 1.0 / r2, ir = std::sqrt(ir2);
        double sig, eps;
        lookup_lj(i, j, sig, eps);
        eps *= slj;
        double fr = 0.0;
        if (eps > 0.0 && sig > 0.0) {
          if (lj_form == 1) {
            const double sr = sig * ir, sr3 = sr * sr * sr, sr6 = sr3 * sr3, sr9 = sr6 * sr3;
            if (need_e) pe += eps * (2.0 * sr9 - 3.0 * sr6);
            fr += 18.0 * eps * (sr9 - sr6) * ir2;
          } else {
            const double sr2 = sig * sig * ir2;
            const double sr6 = sr2 * sr2 * sr2, sr12 = sr6 * sr6;
            if (need_e) pe += 4.0 * eps * (sr12 - sr6);
            fr += 24.0 * eps * (2.0 * sr12 - sr6) * ir2;
          }
        }
        const double qq = sqq * kCpuCoulEvAng * q[i] * q[j];
        if (qq != 0.0) {
          if (need_e) pe += qq * ir;
          fr += qq * ir * ir2;
        }
        const double fjx = fr * dx, fjy = fr * dy, fjz = fr * dz;
        tf[3 * i + 0] -= fjx;
        tf[3 * i + 1] -= fjy;
        tf[3 * i + 2] -= fjz;
        tf[3 * j + 0] += fjx;
        tf[3 * j + 1] += fjy;
        tf[3 * j + 2] += fjz;
        if (need_v) {
          w0 += dx * fjx;
          w1 += dy * fjy;
          w2 += dz * fjz;
          w3 += dx * fjy;
          w4 += dx * fjz;
          w5 += dy * fjz;
        }
      }

      // 5. Bulk nonbonded CSR loop (1 atom per iteration -> thread-local direct write!)
      if (enable_nonbonded) {
        const double rc2 = nb_rcut * nb_rcut;
        const double irc = 1.0 / nb_rcut, irc2 = irc * irc;
        const double erfc_arc = (coul_method == 1) ? 0.0 : std::erfc(beta_eff * nb_rcut);
        const double A_rc = (coul_method == 1) ? 0.0 : (erfc_arc * irc);
        const double B_rc =
            (coul_method == 1)
                ? 0.0
                : (erfc_arc * irc2 +
                   kCpuTwoOverSqrtPi * beta_eff * std::exp(-beta_eff * beta_eff * rc2) * irc);

        #pragma omp for schedule(dynamic, 16) nowait
        for (int32_t i = 0; i < n_atoms; ++i) {
          const double xi = x[3 * i + 0], yi = x[3 * i + 1], zi = x[3 * i + 2];
          const double qi = q[i];
          const auto& ex_row = excl_adj[i];
          double fix = 0.0, fiy = 0.0, fiz = 0.0;

          for (int32_t e = nlist_row_ptr[i]; e < nlist_row_ptr[i + 1]; ++e) {
            const auto& ed = nlist_edges[e];
            const int32_t j = ed.j;
            double shx, shy, shz;
            cell.frac_to_cart(static_cast<double>(ed.sx), static_cast<double>(ed.sy),
                              static_cast<double>(ed.sz), shx, shy, shz);
            const double dx = (x[3 * j + 0] + shx) - xi;
            const double dy = (x[3 * j + 1] + shy) - yi;
            const double dz = (x[3 * j + 2] + shz) - zi;
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= rc2 || r2 <= 1e-24) continue;

            if (!ex_row.empty() && std::binary_search(ex_row.begin(), ex_row.end(), j) &&
                cell.is_nearest_image(dx, dy, dz)) {
              continue;
            }

            const double r = std::sqrt(r2);
            const double ir = 1.0 / r, ir2 = ir * ir;
            double sig, eps;
            lookup_lj(i, j, sig, eps);

            double up = 0.0, fmr = 0.0;
            if (eps > 0.0 && sig > 0.0) {
              if (lj_form == 1) {
                const double sr = sig * ir, sr3 = sr * sr * sr, sr6 = sr3 * sr3, sr9 = sr6 * sr3;
                const double sc = sig * irc, sc3 = sc * sc * sc, sc6 = sc3 * sc3, sc9 = sc6 * sc3;
                if (disp_lrc) {
                  up += eps * (2.0 * sr9 - 3.0 * sr6 - 2.0 * sc9 + 3.0 * sc6);
                  fmr += 18.0 * eps * (sr9 - sr6) * ir2;
                } else {
                  const double f_rc = 18.0 * eps * (sc9 - sc6) * irc;
                  const double f_r = 18.0 * eps * (sr9 - sr6) * ir;
                  up += eps * (2.0 * sr9 - 3.0 * sr6 - 2.0 * sc9 + 3.0 * sc6) + (r - nb_rcut) * f_rc;
                  fmr += (f_r - f_rc) * ir;
                }
              } else {
                const double sr2 = sig * sig * ir2, sr6 = sr2 * sr2 * sr2, sr12 = sr6 * sr6;
                if (disp_lrc) {
                  // Standard cutoff LJ (paired with exact analytical LRC tail)
                  const double sc2 = sig * sig * irc2, sc6 = sc2 * sc2 * sc2, sc12 = sc6 * sc6;
                  up += 4.0 * eps * (sr12 - sr6 - sc12 + sc6);
                  fmr += 24.0 * eps * (2.0 * sr12 - sr6) * ir2;
                } else {
                  const double sc2 = sig * sig * irc2, sc6 = sc2 * sc2 * sc2, sc12 = sc6 * sc6;
                  const double f_rc = 24.0 * eps * (2.0 * sc12 - sc6) * irc;
                  const double f_r = 24.0 * eps * (2.0 * sr12 - sr6) * ir;
                  up += 4.0 * eps * (sr12 - sr6 - sc12 + sc6) + (r - nb_rcut) * f_rc;
                  fmr += (f_r - f_rc) * ir;
                }
              }
            }

            const double qq = kCpuCoulEvAng * qi * q[j];
            if (qq != 0.0) {
              const double erfc_ar = std::erfc(beta_eff * r);
              const double A_r = erfc_ar * ir;
              const double B_r =
                  erfc_ar * ir2 +
                  kCpuTwoOverSqrtPi * beta_eff * std::exp(-beta_eff * beta_eff * r2) * ir;
              up += qq * (A_r - A_rc + (r - nb_rcut) * B_rc);
              fmr += qq * (B_r - B_rc) * ir;
            }

            const double dfx = -fmr * dx, dfy = -fmr * dy, dfz = -fmr * dz;
            fix += dfx;
            fiy += dfy;
            fiz += dfz;
            if (need_e) pe += 0.5 * up;
            if (need_v) {
              w0 += -0.5 * dx * dfx;
              w1 += -0.5 * dy * dfy;
              w2 += -0.5 * dz * dfz;
              w3 += -0.5 * dx * dfy;
              w4 += -0.5 * dx * dfz;
              w5 += -0.5 * dy * dfz;
            }
          }
          tf[3 * i + 0] += fix;
          tf[3 * i + 1] += fiy;
          tf[3 * i + 2] += fiz;
        }
      }
    }

    double vir6_loc[6] = {w0, w1, w2, w3, w4, w5};
    if (enable_nonbonded && coul_method == 1) {
      evaluate_cpu_ewald_reciprocal(pe, vir6_loc, need_v);
    }
    if (enable_nonbonded && disp_lrc) {
      double v_lrc = 0.0;
      const double e_lrc = compute_dispersion_lrc(v_lrc);
      if (need_e) pe += e_lrc;
      if (need_v) {
        vir6_loc[0] += v_lrc;
        vir6_loc[1] += v_lrc;
        vir6_loc[2] += v_lrc;
      }
    }

    // Parallel reduction of thread-local force buffers into f[0..3*n_atoms)
    #pragma omp parallel for num_threads(num_threads) schedule(static)
    for (int32_t k = 0; k < 3 * n_atoms; ++k) {
      double s = 0.0;
      for (int32_t t = 0; t < num_threads; ++t) s += tls_f[t][k];
      f[k] = s;
    }

    if (!cpu_mlip_models.empty()) {
      evaluate_cpu_mlips(need_e, need_v, pe, vir6_loc);
    }

    if (n_vsites > 0) {
      redistribute_virtual_site_forces(need_v ? vir6_loc : nullptr);
    }

    if (need_e) out_pe = pe;
    if (need_v && out_vir6) {
      for (int c = 0; c < 6; ++c) out_vir6[c] = vir6_loc[c];
    }
  }

  void init(const gmd_system_desc_t& sys, const gmd_potential_desc_t& pot, int32_t req_threads) {
    if (pot.qmmm != nullptr) {
      throw std::runtime_error(
          "QM/MM electrostatic embedding requires backend='cuda' (the external QM engine itself "
          "can still run on CPU via qmmm(..., backend='cpu'))");
    }
    if (!pot.topology && pot.n_models <= 0) {
      throw std::runtime_error(
          "CPU OpenMP engine requires at least one compiled CPU MLIP bundle or molecular topology");
    }
    n_atoms = sys.n_atoms;
    num_threads = std::max<int32_t>(1, req_threads > 0 ? req_threads : omp_get_max_threads());
    skin = (pot.skin_ang >= 0.0) ? pot.skin_ang : 1.0;
    for (int a = 0; a < 3; ++a) {
      lo[a] = sys.lo[a];
      box[a] = sys.box[a];
      tilt[a] = sys.tilt[a];
      pbc[a] = sys.pbc[a] ? 1 : 0;
      if (box[a] <= 0.0) throw std::runtime_error("System box dimensions must be positive");
    }
    sync_cell();
    species_names.resize(sys.n_species);
    for (int32_t s = 0; s < sys.n_species; ++s) {
      species_names[s] = sys.species_names[s] ? sys.species_names[s] : "";
    }
    atom_species.assign(sys.atom_species, sys.atom_species + n_atoms);
    if (sys.atom_ids) {
      atom_ids.assign(sys.atom_ids, sys.atom_ids + n_atoms);
    } else {
      atom_ids.resize(n_atoms);
      for (int32_t i = 0; i < n_atoms; ++i) atom_ids[i] = i + 1;
    }
    mass.assign(sys.masses, sys.masses + n_atoms);
    inv_mass.resize(n_atoms);
    for (int32_t i = 0; i < n_atoms; ++i) {
      inv_mass[i] = (mass[i] > 0.0) ? (1.0 / mass[i]) : 0.0;
    }
    x.assign(sys.positions, sys.positions + 3 * n_atoms);
    x_hold = x;
    if (sys.velocities) {
      v.assign(sys.velocities, sys.velocities + 3 * n_atoms);
    } else {
      v.assign(static_cast<size_t>(n_atoms) * 3, 0.0);
    }
    f.assign(static_cast<size_t>(n_atoms) * 3, 0.0);

    // Load compiled CPU/host-capable MLIP bundle(s) if provided.
    max_mlip_rcut = 0.0;
    if (pot.n_models > 0 && pot.models == nullptr) {
      throw std::runtime_error("pot.n_models > 0 but pot.models is null");
    }
    for (int32_t m = 0; m < pot.n_models; ++m) {
      const auto& mb = pot.models[m];
      if (mb.dprc_mode != 0) {
        throw std::runtime_error("Dynamic DPRc halo mode currently requires backend='cuda'");
      }
      if (!mb.so_path || !mb.so_path[0]) {
        throw std::runtime_error("Empty model so_path in gmd_potential_desc_t");
      }
      CpuMlipModel cm;
      cm.scale = (mb.has_scale != 0) ? mb.scale : 1.0;
      if (mb.n_active_atoms > 0) {
        if (mb.active_atoms == nullptr) {
          throw std::runtime_error("n_active_atoms > 0 but active_atoms is null in CPU MLIP bundle");
        }
        cm.active_atoms.assign(mb.active_atoms, mb.active_atoms + mb.n_active_atoms);
        for (int32_t idx : cm.active_atoms) {
          if (idx < 0 || idx >= n_atoms) {
            throw std::runtime_error("active_atoms index out of range in CPU MLIP bundle");
          }
        }
      }
      cm.dl = dlopen(mb.so_path, RTLD_NOW | RTLD_LOCAL);
      if (!cm.dl) {
        const char* dlerr = dlerror();
        throw std::runtime_error(std::string("Failed to dlopen MLIP bundle '") + mb.so_path +
                                 "': " + (dlerr ? dlerr : "unknown error"));
      }
      auto fail_load = [&](const std::string& msg) {
        if (cm.handle && cm.destroy) cm.destroy(cm.handle);
        if (cm.dl) dlclose(cm.dl);
        throw std::runtime_error(msg);
      };
      cm.get_info = reinterpret_cast<gqc_mlip_cuda_get_info_fn>(dlsym(cm.dl, "gqc_mlip_cuda_get_info"));
      cm.create = reinterpret_cast<gqc_mlip_cuda_create_fn>(dlsym(cm.dl, "gqc_mlip_cuda_create"));
      cm.destroy = reinterpret_cast<gqc_mlip_cuda_destroy_fn>(dlsym(cm.dl, "gqc_mlip_cuda_destroy"));
      cm.eval_host = reinterpret_cast<gqc_mlip_cuda_eval_host_fn>(dlsym(cm.dl, "gqc_mlip_cuda_eval_host"));
      cm.last_error = reinterpret_cast<gqc_mlip_cuda_last_error_fn>(dlsym(cm.dl, "gqc_mlip_cuda_last_error"));
      if (!cm.get_info || !cm.create || !cm.destroy || !cm.eval_host) {
        fail_load(std::string("Shared library '") + mb.so_path +
                  "' does not export required gqc_mlip_cuda_* host C ABI symbols");
      }
      const gqc_mlip_cuda_info_t* info = cm.get_info();
      if (!info || info->abi_version != GQC_MLIP_CUDA_ABI_VERSION) {
        fail_load(std::string("Unsupported MLIP C ABI version in '") + mb.so_path + "'");
      }
      if ((info->capabilities & GQC_MLIP_CUDA_CAP_HOST_EVAL) == 0u) {
        fail_load(std::string("MLIP bundle '") + mb.so_path +
                  "' does not advertise GQC_MLIP_CUDA_CAP_HOST_EVAL; recompile with target='cpu' or target='both'");
      }
      // Reject CUDA-only bundles whose eval_host copies to GPU rather than executing natively on CPU.
      if ((info->capabilities & GQC_MLIP_CUDA_CAP_DEVICE_EVAL) != 0u &&
          (info->capabilities & GQC_MLIP_CUDA_CAP_NATIVE_CPU) == 0u) {
        fail_load(std::string("MLIP bundle '") + mb.so_path +
                  "' was compiled for CUDA only (eval_host requires a GPU); "
                  "recompile with target='cpu' or target='both' for native CPU execution.");
      }
      const int32_t crc = cm.create(mb.weights_path, &cm.handle);
      if (crc != 0 || !cm.handle) {
        const char* err_s = cm.last_error ? cm.last_error(nullptr) : "create failed";
        fail_load(std::string("gqc_mlip_cuda_create failed for '") + mb.so_path + "': " +
                  (err_s ? err_s : ""));
      }
      if (info->rcut_angstrom <= 0.0 || !std::isfinite(info->rcut_angstrom)) {
        fail_load(std::string("Invalid rcut_angstrom in CPU MLIP bundle '") + mb.so_path + "'");
      }
      cm.rcut = info->rcut_angstrom;
      if (cm.rcut > max_mlip_rcut) max_mlip_rcut = cm.rcut;
      cm.sys_to_model_type.assign(sys.n_species, -1);
      for (int32_t s = 0; s < sys.n_species; ++s) {
        for (int32_t t = 0; t < info->n_types; ++t) {
          if (info->type_names && info->type_names[t] &&
              species_names[s] == info->type_names[t]) {
            cm.sys_to_model_type[s] = t;
            break;
          }
        }
      }
      cpu_mlip_models.push_back(std::move(cm));
    }

    if (pot.topology) {
    const auto& tp = *pot.topology;
    if (tp.n_bonds > 0) {
      bond_atoms.assign(tp.bond_atoms, tp.bond_atoms + 2 * tp.n_bonds);
      bond_params.assign(tp.bond_params, tp.bond_params + 2 * tp.n_bonds);
    }
    if (tp.n_angles > 0) {
      angle_atoms.assign(tp.angle_atoms, tp.angle_atoms + 3 * tp.n_angles);
      angle_params.assign(tp.angle_params, tp.angle_params + 2 * tp.n_angles);
    }
    if (tp.n_dihedrals > 0) {
      dih_atoms.assign(tp.dihedral_atoms, tp.dihedral_atoms + 4 * tp.n_dihedrals);
      dih_params.assign(tp.dihedral_params, tp.dihedral_params + 3 * tp.n_dihedrals);
    }
    enable_nonbonded = (tp.enable_nonbonded != 0);
    coul_method = tp.coul_method;
    disp_lrc = tp.disp_lrc;
    nb_rcut = (tp.nb_rcut_ang > 0.0) ? tp.nb_rcut_ang : 10.0;
    coul_alpha = (tp.coul_alpha >= 0.0) ? tp.coul_alpha : 0.20;
    comb_rule = tp.comb_rule;
    lj_form = tp.lj_form;

    if (tp.n_urey_bradley > 0 && tp.ub_atoms && tp.ub_params) {
      ub_atoms.assign(tp.ub_atoms, tp.ub_atoms + 2 * tp.n_urey_bradley);
      ub_params.assign(tp.ub_params, tp.ub_params + 2 * tp.n_urey_bradley);
    }
    if (tp.n_impropers > 0 && tp.improper_atoms && tp.improper_params) {
      imp_atoms.assign(tp.improper_atoms, tp.improper_atoms + 4 * tp.n_impropers);
      imp_params.assign(tp.improper_params, tp.improper_params + 2 * tp.n_impropers);
    }
    if (tp.n_cmaps > 0 && tp.n_cmap_tables > 0 && tp.cmap_grid_dim >= 4 &&
        tp.cmap_atoms && tp.cmap_tables) {
      cmap_grid_dim = tp.cmap_grid_dim;
      cmap_atoms.assign(tp.cmap_atoms, tp.cmap_atoms + 9 * tp.n_cmaps);
      const size_t ntab =
          static_cast<size_t>(tp.n_cmap_tables) * tp.cmap_grid_dim * tp.cmap_grid_dim;
      cmap_tables.assign(tp.cmap_tables, tp.cmap_tables + ntab);
    }
    if (tp.n_quartic_bonds > 0 && tp.qbond_atoms && tp.qbond_params) {
      qbond_atoms.assign(tp.qbond_atoms, tp.qbond_atoms + 2 * tp.n_quartic_bonds);
      qbond_params.assign(tp.qbond_params, tp.qbond_params + 4 * tp.n_quartic_bonds);
    }
    if (tp.n_bond_angle_cross > 0 && tp.ba_atoms && tp.ba_params) {
      ba_atoms.assign(tp.ba_atoms, tp.ba_atoms + 3 * tp.n_bond_angle_cross);
      ba_params.assign(tp.ba_params, tp.ba_params + 5 * tp.n_bond_angle_cross);
    }

    std::vector<int32_t> raw_cons_atoms;
    std::vector<double> raw_cons_dists;
    if (tp.n_settle > 0 && tp.settle_atoms && tp.settle_params) {
      for (int32_t s = 0; s < tp.n_settle; ++s) {
        const int32_t io = tp.settle_atoms[3 * s + 0];
        const int32_t ih1 = tp.settle_atoms[3 * s + 1];
        const int32_t ih2 = tp.settle_atoms[3 * s + 2];
        const double roh = tp.settle_params[2 * s + 0];
        const double rhh = tp.settle_params[2 * s + 1];
        if (std::fabs(mass[ih1] - mass[ih2]) <= 1e-6 * std::max(1.0, mass[ih1])) {
          settle_atoms.push_back(io);
          settle_atoms.push_back(ih1);
          settle_atoms.push_back(ih2);
          settle_params.push_back(roh);
          settle_params.push_back(rhh);
          ++n_settle;
        } else {
          // Asymmetric isotope water (e.g. HDO): route to 3-bond coupled RATTLE cluster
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
    n_constraints = static_cast<int32_t>(raw_cons_dists.size());
    if (n_constraints > 0) {
      build_constraint_clusters(n_atoms, n_constraints, raw_cons_atoms.data(),
                                raw_cons_dists.data(), cluster_ptr, cluster_atoms, cluster_dists);
      n_clusters = static_cast<int32_t>(cluster_ptr.size()) - 1;
    }
    if (n_settle > 0 || n_clusters > 0) {
      x_prev = x;
    }

    q.assign(n_atoms, 0.0);
    sigma.assign(n_atoms, 0.0);
    epsilon.assign(n_atoms, 0.0);
    if (tp.charges) q.assign(tp.charges, tp.charges + n_atoms);
    if (tp.sigma) sigma.assign(tp.sigma, tp.sigma + n_atoms);
    if (tp.epsilon) epsilon.assign(tp.epsilon, tp.epsilon + n_atoms);

    if (tp.n_lj_types > 0 && tp.atom_lj_types && tp.lj_sigma_table && tp.lj_epsilon_table) {
      n_lj_types = tp.n_lj_types;
      atom_lj_type.assign(tp.atom_lj_types, tp.atom_lj_types + n_atoms);
      lj_sig_tab.assign(tp.lj_sigma_table, tp.lj_sigma_table + n_lj_types * n_lj_types);
      lj_eps_tab.assign(tp.lj_epsilon_table, tp.lj_epsilon_table + n_lj_types * n_lj_types);
    }

    if (tp.n_vsites > 0 && tp.vsite_types && tp.vsite_atoms && tp.vsite_params) {
      n_vsites = tp.n_vsites;
      vsite_types.assign(tp.vsite_types, tp.vsite_types + n_vsites);
      vsite_atoms.assign(tp.vsite_atoms, tp.vsite_atoms + 4 * n_vsites);
      vsite_params.assign(tp.vsite_params, tp.vsite_params + 2 * n_vsites);
      for (int32_t s = 0; s < n_vsites; ++s) {
        const int32_t iv = vsite_atoms[4 * s + 0];
        inv_mass[iv] = 0.0;
        mass[iv] = 0.0;
      }
    }

    excl_adj.assign(n_atoms, {});
    if (tp.n_exclusions > 0 && tp.excl_pairs) {
      excl_pairs.assign(tp.excl_pairs, tp.excl_pairs + 2 * tp.n_exclusions);
      for (int32_t e = 0; e < tp.n_exclusions; ++e) {
        int32_t u = tp.excl_pairs[2 * e + 0], w = tp.excl_pairs[2 * e + 1];
        if (u >= 0 && u < n_atoms && w >= 0 && w < n_atoms && u != w) {
          excl_adj[u].push_back(w);
          excl_adj[w].push_back(u);
        }
      }
      for (auto& row : excl_adj) {
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
      }
    }
    if (tp.n_pairs14 > 0 && tp.pairs14_atoms && tp.pairs14_scales) {
      p14_atoms.assign(tp.pairs14_atoms, tp.pairs14_atoms + 2 * tp.n_pairs14);
      p14_scales.assign(tp.pairs14_scales, tp.pairs14_scales + 2 * tp.n_pairs14);
    }
    }  // if (pot.topology)

    precompute_lrc_sums();
    tls_f.assign(num_threads, std::vector<double>(static_cast<size_t>(n_atoms) * 3, 0.0));
    rebuild_neighbors();
  }

  double compute_ke() const {
    double ke = 0.0;
    #pragma omp parallel for num_threads(num_threads) reduction(+ : ke) schedule(static)
    for (int32_t i = 0; i < n_atoms; ++i) {
      if (mass[i] <= 0.0) continue;
      const double v2 =
          v[3 * i + 0] * v[3 * i + 0] + v[3 * i + 1] * v[3 * i + 1] + v[3 * i + 2] * v[3 * i + 2];
      ke += 0.5 * kCpuMvv2e * mass[i] * v2;
    }
    return ke;
  }

  void compute_ke_tensor6(double ke6[6]) const {
    double k0 = 0.0, k1 = 0.0, k2 = 0.0, k3 = 0.0, k4 = 0.0, k5 = 0.0;
    #pragma omp parallel for num_threads(num_threads) reduction(+ : k0, k1, k2, k3, k4, k5) schedule(static)
    for (int32_t i = 0; i < n_atoms; ++i) {
      if (mass[i] <= 0.0) continue;
      const double m = kCpuMvv2e * mass[i];
      const double vx = v[3 * i + 0], vy = v[3 * i + 1], vz = v[3 * i + 2];
      k0 += m * vx * vx;
      k1 += m * vy * vy;
      k2 += m * vz * vz;
      k3 += m * vx * vy;
      k4 += m * vx * vz;
      k5 += m * vy * vz;
    }
    ke6[0] = k0; ke6[1] = k1; ke6[2] = k2;
    ke6[3] = k3; ke6[4] = k4; ke6[5] = k5;
  }

  double compute_cell_shift_delta(bool& image_count_grew) const {
    image_count_grew = false;
    if (!has_cell_hold) {
      image_count_grew = true;
      return 1e30;
    }
    if (enable_nonbonded) {
      const double r_list = nb_rcut + skin;
      for (int a = 0; a < 3; ++a) {
        if (pbc[a] && r_list > 0.0) {
          const int32_t req =
              std::max(1, static_cast<int32_t>(std::ceil((r_list + 1e-6) / cell.h_perp[a])));
          if (req > n_img_hold[a]) image_count_grew = true;
        }
      }
    }
    return compute_box_shift_delta(cell, cell_hold, n_img_hold);
  }

  bool check_need_rebuild(double eff_half_skin = -1.0) const {
    if (skin <= 0.0) return true;
    const double hs = (eff_half_skin >= 0.0) ? eff_half_skin : (0.5 * skin);
    const double half_skin_sq = hs * hs;
    int32_t flag = 0;
    #pragma omp parallel for num_threads(num_threads) reduction(| : flag) schedule(static)
    for (int32_t i = 0; i < n_atoms; ++i) {
      if (inv_mass[i] <= 0.0) continue;
      const double dx = x[3 * i + 0] - x_hold[3 * i + 0];
      const double dy = x[3 * i + 1] - x_hold[3 * i + 1];
      const double dz = x[3 * i + 2] - x_hold[3 * i + 2];
      if (dx * dx + dy * dy + dz * dz > half_skin_sq) flag = 1;
    }
    return flag != 0;
  }

  bool has_constraints() const { return n_settle > 0 || n_clusters > 0; }

  int64_t constrained_ndof() const {
    const int32_t n_real = std::max<int32_t>(1, n_atoms - n_vsites);
    const int64_t c_dof = 3LL * n_settle + static_cast<int64_t>(n_constraints);
    return std::max<int64_t>(1, 3LL * n_real - 3LL - c_dof);
  }

  void apply_position_constraints(bool update_vel, double dt_ps, bool need_v) {
    for (int c = 0; c < 6; ++c) cons_vir6[c] = 0.0;
    if (!has_constraints()) return;

    double w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0, w4 = 0.0, w5 = 0.0;

    if (n_settle > 0) {
      #pragma omp parallel for num_threads(num_threads) reduction(+ : w0, w1, w2, w3, w4, w5) schedule(static)
      for (int32_t s = 0; s < n_settle; ++s) {
        const int32_t io = settle_atoms[3 * s + 0];
        const int32_t ih1 = settle_atoms[3 * s + 1];
        const int32_t ih2 = settle_atoms[3 * s + 2];
        const double r_oh = settle_params[2 * s + 0], r_hh = settle_params[2 * s + 1];
        const double mo = mass[io], mh = mass[ih1];
        const double inv_mtot = 1.0 / (mo + 2.0 * mh);
        const double rc = 0.5 * r_hh;
        const double h = std::sqrt(std::max(r_oh * r_oh - rc * rc, 1e-24));
        const double ra = (2.0 * mh * inv_mtot) * h;
        const double rb = (mo * inv_mtot) * h;

        const double ox0 = x_prev[3 * io + 0], oy0 = x_prev[3 * io + 1], oz0 = x_prev[3 * io + 2];
        double d1x0, d1y0, d1z0, d2x0, d2y0, d2z0;
        host_mic(ox0, oy0, oz0, x_prev[3 * ih1 + 0], x_prev[3 * ih1 + 1], x_prev[3 * ih1 + 2],
                 box, pbc, d1x0, d1y0, d1z0);
        host_mic(ox0, oy0, oz0, x_prev[3 * ih2 + 0], x_prev[3 * ih2 + 1], x_prev[3 * ih2 + 2],
                 box, pbc, d2x0, d2y0, d2z0);
        const double h1x0 = ox0 + d1x0, h1y0 = oy0 + d1y0, h1z0 = oz0 + d1z0;
        const double h2x0 = ox0 + d2x0, h2y0 = oy0 + d2y0, h2z0 = oz0 + d2z0;

        double dox, doy, doz, dh1x, dh1y, dh1z, dh2x, dh2y, dh2z;
        host_mic(ox0, oy0, oz0, x[3 * io + 0], x[3 * io + 1], x[3 * io + 2], box, pbc, dox, doy, doz);
        host_mic(ox0, oy0, oz0, x[3 * ih1 + 0], x[3 * ih1 + 1], x[3 * ih1 + 2], box, pbc, dh1x, dh1y, dh1z);
        host_mic(ox0, oy0, oz0, x[3 * ih2 + 0], x[3 * ih2 + 1], x[3 * ih2 + 2], box, pbc, dh2x, dh2y, dh2z);
        const double oxp = ox0 + dox, oyp = oy0 + doy, ozp = oz0 + doz;
        const double h1xp = ox0 + dh1x, h1yp = oy0 + dh1y, h1zp = oz0 + dh1z;
        const double h2xp = ox0 + dh2x, h2yp = oy0 + dh2y, h2zp = oz0 + dh2z;

        const double cm0x = (mo * ox0 + mh * (h1x0 + h2x0)) * inv_mtot;
        const double cm0y = (mo * oy0 + mh * (h1y0 + h2y0)) * inv_mtot;
        const double cm0z = (mo * oz0 + mh * (h1z0 + h2z0)) * inv_mtot;
        const double cmpx = (mo * oxp + mh * (h1xp + h2xp)) * inv_mtot;
        const double cmpy = (mo * oyp + mh * (h1yp + h2yp)) * inv_mtot;
        const double cmpz = (mo * ozp + mh * (h1zp + h2zp)) * inv_mtot;

        const double a0x = ox0 - cm0x, a0y = oy0 - cm0y, a0z = oz0 - cm0z;
        const double b0x = h1x0 - cm0x, b0y = h1y0 - cm0y, b0z = h1z0 - cm0z;
        const double c0x = h2x0 - cm0x, c0y = h2y0 - cm0y, c0z = h2z0 - cm0z;
        const double apx = oxp - cmpx, apy = oyp - cmpy, apz = ozp - cmpz;
        const double bpx = h1xp - cmpx, bpy = h1yp - cmpy, bpz = h1zp - cmpz;
        const double cpx = h2xp - cmpx, cpy = h2yp - cmpy, cpz = h2zp - cmpz;

        double ezx = d1y0 * d2z0 - d1z0 * d2y0;
        double ezy = d1z0 * d2x0 - d1x0 * d2z0;
        double ezz = d1x0 * d2y0 - d1y0 * d2x0;
        const double inv_ez = 1.0 / std::sqrt(std::max(ezx * ezx + ezy * ezy + ezz * ezz, 1e-30));
        ezx *= inv_ez; ezy *= inv_ez; ezz *= inv_ez;

        const double adz = a0x * ezx + a0y * ezy + a0z * ezz;
        double eyx = a0x - adz * ezx, eyy = a0y - adz * ezy, eyz = a0z - adz * ezz;
        const double inv_ey = 1.0 / std::sqrt(std::max(eyx * eyx + eyy * eyy + eyz * eyz, 1e-30));
        eyx *= inv_ey; eyy *= inv_ey; eyz *= inv_ey;

        const double exx = eyy * ezz - eyz * ezy;
        const double exy = eyz * ezx - eyx * ezz;
        const double exz = eyx * ezy - eyy * ezx;

        const double xo0 = a0x * exx + a0y * exy + a0z * exz, yo0 = a0x * eyx + a0y * eyy + a0z * eyz;
        const double x10 = b0x * exx + b0y * exy + b0z * exz, y10 = b0x * eyx + b0y * eyy + b0z * eyz;
        const double x20 = c0x * exx + c0y * exy + c0z * exz, y20 = c0x * eyx + c0y * eyy + c0z * eyz;

        const double xop = apx * exx + apy * exy + apz * exz, yop = apx * eyx + apy * eyy + apz * eyz,
                     zop = apx * ezx + apy * ezy + apz * ezz;
        const double x1p = bpx * exx + bpy * exy + bpz * exz, y1p = bpx * eyx + bpy * eyy + bpz * eyz,
                     z1p = bpx * ezx + bpy * ezy + bpz * ezz;
        const double x2p = cpx * exx + cpy * exy + cpz * exz, y2p = cpx * eyx + cpy * eyy + cpz * eyz,
                     z2p = cpx * ezx + cpy * ezy + cpz * ezz;

        const double sin_psi = std::clamp((z1p - z2p) / (2.0 * rc), -1.0 + 1e-15, 1.0 - 1e-15);
        const double cos_psi = std::sqrt(1.0 - sin_psi * sin_psi);
        const double sin_phi = std::clamp(zop / (ra * cos_psi), -1.0 + 1e-15, 1.0 - 1e-15);
        const double cos_phi = std::sqrt(1.0 - sin_phi * sin_phi);

        const double uo = ra * sin_phi * sin_psi, vo = ra * cos_phi, zo = ra * sin_phi * cos_psi;
        const double u1 = -rc * cos_psi - rb * sin_phi * sin_psi, v1 = -rb * cos_phi,
                     z1 = rc * sin_psi - rb * sin_phi * cos_psi;
        const double u2 = rc * cos_psi - rb * sin_phi * sin_psi, v2 = -rb * cos_phi,
                     z2 = -rc * sin_psi - rb * sin_phi * cos_psi;

        const double alpha_c =
            mo * (xo0 * uo + yo0 * vo) + mh * (x10 * u1 + y10 * v1 + x20 * u2 + y20 * v2);
        const double beta_c =
            mo * (xo0 * vo - yo0 * uo) + mh * (x10 * v1 - y10 * u1 + x20 * v2 - y20 * u2);
        const double gamma_c =
            mo * (xo0 * yop - yo0 * xop) + mh * (x10 * y1p - y10 * x1p + x20 * y2p - y20 * x2p);
        const double r_ab = std::sqrt(std::max(alpha_c * alpha_c + beta_c * beta_c, 1e-30));
        const double theta =
            std::asin(std::clamp(gamma_c / r_ab, -1.0, 1.0)) - std::atan2(beta_c, alpha_c);
        const double ct = std::cos(theta), st = std::sin(theta);

        const double xon = uo * ct - vo * st, yon = uo * st + vo * ct;
        const double x1n = u1 * ct - v1 * st, y1n = u1 * st + v1 * ct;
        const double x2n = u2 * ct - v2 * st, y2n = u2 * st + v2 * ct;

        const double dxo = (cmpx + xon * exx + yon * eyx + zo * ezx) - oxp;
        const double dyo = (cmpy + xon * exy + yon * eyy + zo * ezy) - oyp;
        const double dzo = (cmpz + xon * exz + yon * eyz + zo * ezz) - ozp;
        const double dx1 = (cmpx + x1n * exx + y1n * eyx + z1 * ezx) - h1xp;
        const double dy1 = (cmpy + x1n * exy + y1n * eyy + z1 * ezy) - h1yp;
        const double dz1 = (cmpz + x1n * exz + y1n * eyz + z1 * ezz) - h1zp;
        const double dx2 = (cmpx + x2n * exx + y2n * eyx + z2 * ezx) - h2xp;
        const double dy2 = (cmpy + x2n * exy + y2n * eyy + z2 * ezy) - h2yp;
        const double dz2 = (cmpz + x2n * exz + y2n * eyz + z2 * ezz) - h2zp;

        x[3 * io + 0] += dxo; x[3 * io + 1] += dyo; x[3 * io + 2] += dzo;
        x[3 * ih1 + 0] += dx1; x[3 * ih1 + 1] += dy1; x[3 * ih1 + 2] += dz1;
        x[3 * ih2 + 0] += dx2; x[3 * ih2 + 1] += dy2; x[3 * ih2 + 2] += dz2;

        if (update_vel && dt_ps > 0.0) {
          const double inv_dt = 1.0 / dt_ps;
          v[3 * io + 0] += dxo * inv_dt; v[3 * io + 1] += dyo * inv_dt; v[3 * io + 2] += dzo * inv_dt;
          v[3 * ih1 + 0] += dx1 * inv_dt; v[3 * ih1 + 1] += dy1 * inv_dt; v[3 * ih1 + 2] += dz1 * inv_dt;
          v[3 * ih2 + 0] += dx2 * inv_dt; v[3 * ih2 + 1] += dy2 * inv_dt; v[3 * ih2 + 2] += dz2 * inv_dt;
          if (need_v) {
            const double fsc = 2.0 * kCpuMvv2e / (dt_ps * dt_ps);
            const double fox = fsc * mo * dxo, foy = fsc * mo * dyo, foz = fsc * mo * dzo;
            const double f1x = fsc * mh * dx1, f1y = fsc * mh * dy1, f1z = fsc * mh * dz1;
            const double f2x = fsc * mh * dx2, f2y = fsc * mh * dy2, f2z = fsc * mh * dz2;
            w0 += a0x * fox + b0x * f1x + c0x * f2x;
            w1 += a0y * foy + b0y * f1y + c0y * f2y;
            w2 += a0z * foz + b0z * f1z + c0z * f2z;
            w3 += a0x * foy + b0x * f1y + c0x * f2y;
            w4 += a0x * foz + b0x * f1z + c0x * f2z;
            w5 += a0y * foz + b0y * f1z + c0y * f2z;
          }
        }
      }
    }

    if (n_clusters > 0) {
      const double inv_dt = (update_vel && dt_ps > 0.0) ? (1.0 / dt_ps) : 0.0;
      const double fsc = (update_vel && dt_ps > 0.0 && need_v) ? (2.0 * kCpuMvv2e / (dt_ps * dt_ps)) : 0.0;
      #pragma omp parallel for num_threads(num_threads) reduction(+ : w0, w1, w2, w3, w4, w5) schedule(dynamic, 4)
      for (int32_t cl = 0; cl < n_clusters; ++cl) {
        const int32_t beg = cluster_ptr[cl], end = cluster_ptr[cl + 1];
        const int32_t nit = (end - beg <= 1) ? 1 : 128;
        for (int32_t it = 0; it < nit; ++it) {
          bool done = true;
          for (int32_t c = beg; c < end; ++c) {
            const int32_t i = cluster_atoms[2 * c + 0], j = cluster_atoms[2 * c + 1];
            const double dtgt = cluster_dists[c];
            const double wi = inv_mass[i], wj = inv_mass[j], wsum = wi + wj;
            if (wsum <= 0.0) continue;
            double rx, ry, rz;
            host_mic(x[3 * i + 0], x[3 * i + 1], x[3 * i + 2],
                     x[3 * j + 0], x[3 * j + 1], x[3 * j + 2], box, pbc, rx, ry, rz);
            const double diff = dtgt * dtgt - (rx * rx + ry * ry + rz * rz);
            if (std::fabs(diff) <= 2.0 * dtgt * 1e-11) continue;
            done = false;
            double r0x, r0y, r0z;
            host_mic(x_prev[3 * i + 0], x_prev[3 * i + 1], x_prev[3 * i + 2],
                     x_prev[3 * j + 0], x_prev[3 * j + 1], x_prev[3 * j + 2], box, pbc, r0x, r0y, r0z);
            const double a = std::max(r0x * r0x + r0y * r0y + r0z * r0z, 1e-30);
            const double b = rx * r0x + ry * r0y + rz * r0z;
            const double disc = b * b + a * diff;
            const double gamma = (disc > 0.0 && b > 0.0)
                                     ? ((-b + std::sqrt(disc)) / a)
                                     : (diff / (2.0 * std::max(std::fabs(b), 1e-18)));
            const double g = gamma / wsum;
            const double dxi = -g * wi * r0x, dyi = -g * wi * r0y, dzi = -g * wi * r0z;
            const double dxj = g * wj * r0x, dyj = g * wj * r0y, dzj = g * wj * r0z;
            x[3 * i + 0] += dxi; x[3 * i + 1] += dyi; x[3 * i + 2] += dzi;
            x[3 * j + 0] += dxj; x[3 * j + 1] += dyj; x[3 * j + 2] += dzj;
            if (inv_dt > 0.0) {
              v[3 * i + 0] += dxi * inv_dt; v[3 * i + 1] += dyi * inv_dt; v[3 * i + 2] += dzi * inv_dt;
              v[3 * j + 0] += dxj * inv_dt; v[3 * j + 1] += dyj * inv_dt; v[3 * j + 2] += dzj * inv_dt;
              if (fsc > 0.0) {
                const double fg = fsc * g;
                w0 += fg * r0x * r0x; w1 += fg * r0y * r0y; w2 += fg * r0z * r0z;
                w3 += fg * r0x * r0y; w4 += fg * r0x * r0z; w5 += fg * r0y * r0z;
              }
            }
          }
          if (done) break;
        }
      }
    }

    if (need_v) {
      cons_vir6[0] = w0; cons_vir6[1] = w1; cons_vir6[2] = w2;
      cons_vir6[3] = w3; cons_vir6[4] = w4; cons_vir6[5] = w5;
    }
  }

  void apply_velocity_constraints() {
    if (!has_constraints()) return;

    if (n_settle > 0) {
      #pragma omp parallel for num_threads(num_threads) schedule(static)
      for (int32_t s = 0; s < n_settle; ++s) {
        const int32_t i0 = settle_atoms[3 * s + 0], i1 = settle_atoms[3 * s + 1], i2 = settle_atoms[3 * s + 2];
        const double w0 = inv_mass[i0], w1 = inv_mass[i1], w2 = inv_mass[i2];
        double e01x, e01y, e01z, e02x, e02y, e02z, e12x, e12y, e12z;
        host_mic(x[3 * i0 + 0], x[3 * i0 + 1], x[3 * i0 + 2],
                 x[3 * i1 + 0], x[3 * i1 + 1], x[3 * i1 + 2], box, pbc, e01x, e01y, e01z);
        host_mic(x[3 * i0 + 0], x[3 * i0 + 1], x[3 * i0 + 2],
                 x[3 * i2 + 0], x[3 * i2 + 1], x[3 * i2 + 2], box, pbc, e02x, e02y, e02z);
        host_mic(x[3 * i1 + 0], x[3 * i1 + 1], x[3 * i1 + 2],
                 x[3 * i2 + 0], x[3 * i2 + 1], x[3 * i2 + 2], box, pbc, e12x, e12y, e12z);
        const double ir01 = 1.0 / std::sqrt(std::max(e01x * e01x + e01y * e01y + e01z * e01z, 1e-30));
        const double ir02 = 1.0 / std::sqrt(std::max(e02x * e02x + e02y * e02y + e02z * e02z, 1e-30));
        const double ir12 = 1.0 / std::sqrt(std::max(e12x * e12x + e12y * e12y + e12z * e12z, 1e-30));
        e01x *= ir01; e01y *= ir01; e01z *= ir01;
        e02x *= ir02; e02y *= ir02; e02z *= ir02;
        e12x *= ir12; e12y *= ir12; e12z *= ir12;

        const double v0x = v[3 * i0 + 0], v0y = v[3 * i0 + 1], v0z = v[3 * i0 + 2];
        const double v1x = v[3 * i1 + 0], v1y = v[3 * i1 + 1], v1z = v[3 * i1 + 2];
        const double v2x = v[3 * i2 + 0], v2y = v[3 * i2 + 1], v2z = v[3 * i2 + 2];

        const double r0 = -((v1x - v0x) * e01x + (v1y - v0y) * e01y + (v1z - v0z) * e01z);
        const double r1 = -((v2x - v0x) * e02x + (v2y - v0y) * e02y + (v2z - v0z) * e02z);
        const double r2 = -((v2x - v1x) * e12x + (v2y - v1y) * e12y + (v2z - v1z) * e12z);

        const double g00 = w0 + w1, g11 = w0 + w2, g22 = w1 + w2;
        const double g01 = w0 * (e01x * e02x + e01y * e02y + e01z * e02z);
        const double g02 = -w1 * (e01x * e12x + e01y * e12y + e01z * e12z);
        const double g12 = w2 * (e02x * e12x + e02y * e12y + e02z * e12z);

        const double c00 = g11 * g22 - g12 * g12, c01 = g02 * g12 - g01 * g22,
                     c02 = g01 * g12 - g02 * g11;
        const double c11 = g00 * g22 - g02 * g02, c12 = g01 * g02 - g00 * g12,
                     c22 = g00 * g11 - g01 * g01;
        const double det = g00 * c00 + g01 * c01 + g02 * c02;
        if (std::fabs(det) <= 1e-30) continue;
        const double idet = 1.0 / det;
        const double mu01 = (c00 * r0 + c01 * r1 + c02 * r2) * idet;
        const double mu02 = (c01 * r0 + c11 * r1 + c12 * r2) * idet;
        const double mu12 = (c02 * r0 + c12 * r1 + c22 * r2) * idet;

        v[3 * i0 + 0] = v0x - w0 * (mu01 * e01x + mu02 * e02x);
        v[3 * i0 + 1] = v0y - w0 * (mu01 * e01y + mu02 * e02y);
        v[3 * i0 + 2] = v0z - w0 * (mu01 * e01z + mu02 * e02z);
        v[3 * i1 + 0] = v1x + w1 * (mu01 * e01x - mu12 * e12x);
        v[3 * i1 + 1] = v1y + w1 * (mu01 * e01y - mu12 * e12y);
        v[3 * i1 + 2] = v1z + w1 * (mu01 * e01z - mu12 * e12z);
        v[3 * i2 + 0] = v2x + w2 * (mu02 * e02x + mu12 * e12x);
        v[3 * i2 + 1] = v2y + w2 * (mu02 * e02y + mu12 * e12y);
        v[3 * i2 + 2] = v2z + w2 * (mu02 * e02z + mu12 * e12z);
      }
    }

    if (n_clusters > 0) {
      #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 4)
      for (int32_t cl = 0; cl < n_clusters; ++cl) {
        const int32_t beg = cluster_ptr[cl], end = cluster_ptr[cl + 1];
        const int32_t nit = (end - beg <= 1) ? 1 : 128;
        for (int32_t it = 0; it < nit; ++it) {
          bool done = true;
          for (int32_t c = beg; c < end; ++c) {
            const int32_t i = cluster_atoms[2 * c + 0], j = cluster_atoms[2 * c + 1];
            const double dtgt = cluster_dists[c];
            const double wi = inv_mass[i], wj = inv_mass[j], wsum = wi + wj;
            if (wsum <= 0.0) continue;
            double rx, ry, rz;
            host_mic(x[3 * i + 0], x[3 * i + 1], x[3 * i + 2],
                     x[3 * j + 0], x[3 * j + 1], x[3 * j + 2], box, pbc, rx, ry, rz);
            const double r2 = std::max(rx * rx + ry * ry + rz * rz, 1e-30);
            const double rv = rx * (v[3 * j + 0] - v[3 * i + 0]) +
                              ry * (v[3 * j + 1] - v[3 * i + 1]) +
                              rz * (v[3 * j + 2] - v[3 * i + 2]);
            if (std::fabs(rv) <= 1e-11 * dtgt) continue;
            done = false;
            const double k = -rv / (wsum * r2);
            v[3 * i + 0] -= wi * k * rx; v[3 * i + 1] -= wi * k * ry; v[3 * i + 2] -= wi * k * rz;
            v[3 * j + 0] += wj * k * rx; v[3 * j + 1] += wj * k * ry; v[3 * j + 2] += wj * k * rz;
          }
          if (done) break;
        }
      }
    }
  }

  void project_initial_positions() {
    if (!has_constraints()) return;
    x_prev = x;
    apply_position_constraints(/*update_vel=*/false, 0.0, /*need_v=*/false);
    place_virtual_sites();
  }

  void init_maxwell_boltzmann(double temp_k, uint64_t seed) {
    std::fill(v.begin(), v.end(), 0.0);
    if (temp_k <= 0.0) return;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm(0.0, 1.0);
    double px = 0.0, py = 0.0, pz = 0.0, m_tot = 0.0;
    int32_t n_real = 0;
    for (int32_t i = 0; i < n_atoms; ++i) {
      if (mass[i] <= 0.0) continue;
      ++n_real;
      const double sd = std::sqrt(kCpuBoltzEv * temp_k / (kCpuMvv2e * mass[i]));
      v[3 * i + 0] = sd * norm(rng);
      v[3 * i + 1] = sd * norm(rng);
      v[3 * i + 2] = sd * norm(rng);
      px += mass[i] * v[3 * i + 0];
      py += mass[i] * v[3 * i + 1];
      pz += mass[i] * v[3 * i + 2];
      m_tot += mass[i];
    }
    const int64_t ndof = constrained_ndof();
    if (n_real > 1 && m_tot > 0.0) {
      for (int32_t i = 0; i < n_atoms; ++i) {
        if (mass[i] <= 0.0) continue;
        v[3 * i + 0] -= px / m_tot;
        v[3 * i + 1] -= py / m_tot;
        v[3 * i + 2] -= pz / m_tot;
      }
    }
    apply_velocity_constraints();
    const double ke = compute_ke();
    const double target_ke = 0.5 * static_cast<double>(ndof) * kCpuBoltzEv * temp_k;
    if (ke > 0.0) {
      const double sc = std::sqrt(target_ke / ke);
      for (double& vi : v) vi *= sc;
    }
  }

  static uint64_t host_splitmix64(uint64_t z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  static double host_u01(uint64_t z) {
    const double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
    return std::max(u, 1e-16);
  }

  static double host_bussi_alpha(double ke, double ke_target, int64_t ndof, double dt_over_tau,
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

  void compute_fire_metrics(double& P, double& v2, double& f2, double& fmax_out) const {
    double p_acc = 0.0, v2_acc = 0.0, f2_acc = 0.0, fm_acc = 0.0;
    #pragma omp parallel for num_threads(num_threads) \
        reduction(+ : p_acc, v2_acc, f2_acc) reduction(max : fm_acc) schedule(static)
    for (int32_t i = 0; i < n_atoms; ++i) {
      if (inv_mass[i] <= 0.0) continue;
      const double vx = v[3 * i + 0], vy = v[3 * i + 1], vz = v[3 * i + 2];
      const double fx = f[3 * i + 0], fy = f[3 * i + 1], fz = f[3 * i + 2];
      p_acc += vx * fx + vy * fy + vz * fz;
      v2_acc += vx * vx + vy * vy + vz * vz;
      const double fi2 = fx * fx + fy * fy + fz * fz;
      f2_acc += fi2;
      fm_acc = std::max(fm_acc, std::sqrt(fi2));
    }
    P = p_acc;
    v2 = v2_acc;
    f2 = f2_acc;
    fmax_out = fm_acc;
  }

  void run_stage(const gmd_stage_desc_t& stage, gmd_stage_result_t& res) {
    res = gmd_stage_result_t{};
    const std::string ens = fmt_detail::to_lower(stage.ensemble ? stage.ensemble : "nve");
    const std::string sname = (stage.name && stage.name[0]) ? stage.name : ens;
    const std::string prod_stage_name =
        (stage.name && stage.name[0]) ? std::string(stage.name) : std::string("production");
    const bool verbose = (stage.verbose != 0);
    const ProgressReporter prog = ProgressReporter::from_stage(stage);
    const int64_t check_every = std::max<int64_t>(1, stage.check_every > 0 ? stage.check_every : 5);
    const uint64_t seed = (stage.seed != 0) ? stage.seed : 12345ULL;
    const int32_t n_real = std::max<int32_t>(1, n_atoms - n_vsites);
    const int64_t ndof = constrained_ndof();

    std::unique_ptr<TrajectoryWriter> traj;
    if (stage.traj_path && stage.traj_path[0] && stage.traj_every > 0) {
      traj = std::make_unique<TrajectoryWriter>(
          stage.traj_path, n_atoms, stage.dt_fs > 0.0 ? stage.dt_fs : 0.5, stage.traj_append != 0);
    }

    // Mode A: OpenMP CPU Structural Minimization (FIRE 2.0 / CG / L-BFGS + optional `box/relax`)
    if (ens == "minimize" || ens == "min" || ens == "fire" ||
        ens == "cg" || ens == "lbfgs" || ens == "l-bfgs" ||
        ens == "minimize_cg" || ens == "minimize_lbfgs") {
      const MinimizeConfig mcfg = min_detail::parse_minimize_config(stage, ens, pbc);
      if (mcfg.style != "fire" || mcfg.any_cell_relax) {
        std::fill(v.begin(), v.end(), 0.0);
        rebuild_neighbors();
        bool have_prev_box = false;
        double prev_box[3] = {box[0], box[1], box[2]};
        double prev_tilt[3] = {tilt[0], tilt[1], tilt[2]};
        auto eval_cb = [&](const std::vector<double>& x_in, const double lo_in[3],
                           const double box_in[3], const double tilt_in[3], bool need_v,
                           double& pe_out, std::vector<double>& f_out, double vir_out[6],
                           int64_t& rebuilds_ref) {
          x = x_in;
          bool cell_changed = !have_prev_box;
          for (int a = 0; a < 3; ++a) {
            lo[a] = lo_in[a];
            if (std::fabs(box_in[a] - prev_box[a]) > 1e-12 ||
                std::fabs(tilt_in[a] - prev_tilt[a]) > 1e-12) {
              cell_changed = true;
            }
            box[a] = box_in[a];
            tilt[a] = tilt_in[a];
            prev_box[a] = box_in[a];
            prev_tilt[a] = tilt_in[a];
          }
          have_prev_box = true;
          sync_cell();
          if (cell_changed || check_need_rebuild()) {
            rebuild_neighbors();
            ++rebuilds_ref;
          }
          evaluate(/*need_e=*/true, need_v, pe_out, vir_out);
          f_out = f;
        };
        auto traj_cb = [&](int64_t st_idx, double pe_now) {
          if (traj) {
            traj->write_frame(st_idx, 0.0, pe_now, lo, box, pbc, species_names, atom_species,
                              x.data(), nullptr, tilt);
          }
        };
        std::vector<double> x_opt = x;
        double lo_opt[3] = {lo[0], lo[1], lo[2]};
        double box_opt[3] = {box[0], box[1], box[2]};
        double tilt_opt[3] = {tilt[0], tilt[1], tilt[2]};
        run_general_minimize(n_atoms, inv_mass.data(), x_opt, lo_opt, box_opt, tilt_opt, stage,
                             mcfg, sname, "cpu", eval_cb, traj_cb, res);
        x = x_opt;
        for (int a = 0; a < 3; ++a) {
          lo[a] = lo_opt[a];
          box[a] = box_opt[a];
          tilt[a] = tilt_opt[a];
        }
        sync_cell();
        rebuild_neighbors();
        std::fill(v.begin(), v.end(), 0.0);
        return;
      }
      const double fmax_tol = (stage.fmax_ev_ang > 0.0) ? stage.fmax_ev_ang : 0.05;
      const double max_step = (stage.max_step_ang > 0.0) ? stage.max_step_ang : 0.10;
      double dt_ps = ((stage.dt_fs > 0.0) ? stage.dt_fs : 1.0) * 1e-3;
      const double dt_max_ps = 10.0 * dt_ps, dt_min_ps = 1e-3 * dt_ps;
      const double alpha_start = 0.25, f_inc = 1.10, f_dec = 0.50, f_alpha = 0.99;
      double alpha = alpha_start;
      const double inv_m_fire = kCpuFtm2v / 12.0;
      int n_pos = 0;

      std::fill(v.begin(), v.end(), 0.0);
      rebuild_neighbors();
      double pe = 0.0, vir6[6] = {};
      evaluate(/*need_e=*/true, /*need_v=*/(stage.compute_virial != 0), pe, vir6);
      double P = 0.0, v2 = 0.0, f2 = 0.0, fmax = 0.0;
      compute_fire_metrics(P, v2, f2, fmax);

      const auto t0 = std::chrono::steady_clock::now();
      int64_t rebuilds = 0, done_steps = 0;
      bool converged = (fmax <= fmax_tol);

      for (int64_t st = 1; st <= stage.steps && !converged; ++st) {
        compute_fire_metrics(P, v2, f2, fmax);
        if (fmax <= fmax_tol) {
          converged = true;
          break;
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
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int32_t i = 0; i < n_atoms; ++i) {
          if (inv_mass[i] <= 0.0) continue;
          double vx = c_v * v[3 * i + 0] + (c_f + half_acc) * f[3 * i + 0];
          double vy = c_v * v[3 * i + 1] + (c_f + half_acc) * f[3 * i + 1];
          double vz = c_v * v[3 * i + 2] + (c_f + half_acc) * f[3 * i + 2];
          double dx = dt_ps * vx, dy = dt_ps * vy, dz = dt_ps * vz;
          const double dr = std::sqrt(dx * dx + dy * dy + dz * dz);
          if (dr > max_step) {
            const double sc = max_step / dr;
            dx *= sc;
            dy *= sc;
            dz *= sc;
            vx *= sc;
            vy *= sc;
            vz *= sc;
          }
          x[3 * i + 0] += dx;
          x[3 * i + 1] += dy;
          x[3 * i + 2] += dz;
          v[3 * i + 0] = vx;
          v[3 * i + 1] = vy;
          v[3 * i + 2] = vz;
        }

        if (check_need_rebuild()) {
          rebuild_neighbors();
          ++rebuilds;
        }
        const bool need_log =
            (stage.thermo_every > 0 && (st % stage.thermo_every == 0 || st == stage.steps)) ||
            (traj && (st % stage.traj_every == 0));
        evaluate(need_log, false, pe, nullptr);
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int32_t i = 0; i < n_atoms; ++i) {
          if (inv_mass[i] <= 0.0) continue;
          v[3 * i + 0] += half_acc * f[3 * i + 0];
          v[3 * i + 1] += half_acc * f[3 * i + 1];
          v[3 * i + 2] += half_acc * f[3 * i + 2];
        }
        done_steps = st;
        if (traj && (st % stage.traj_every == 0)) {
          traj->write_frame(st, 0.0, pe, lo, box, pbc, species_names, atom_species, x.data(),
                            nullptr, tilt);
        }
        if (prog.should_report(st, stage.steps)) {
          const double elapsed_s =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          if (prog.emit_no_throw(sname.c_str(), st, stage.steps, elapsed_s, 0.0)) {
            // Clear fictitious FIRE velocities before aborting so subsequent MD sees zero v.
            std::fill(v.begin(), v.end(), 0.0);
            throw ProgressAbortedError();
          }
        }
      }

      evaluate(true, stage.compute_virial != 0, pe, vir6);
      compute_fire_metrics(P, v2, f2, fmax);
      if (fmax <= fmax_tol) converged = true;
      std::fill(v.begin(), v.end(), 0.0);
      const double wall_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (prog.enabled() && done_steps > 0 && done_steps < stage.steps &&
          (done_steps % prog.every_steps != 0)) {
        prog.emit(sname.c_str(), done_steps, stage.steps, wall_s, 0.0, /*is_final=*/true);
      }
      if (verbose) {
        std::printf("[gmd:cpu:%s] FIRE %s in %lld steps (%.4f s, %d threads): PotEng %.10f eV | Fmax %.6f eV/A\n",
                    sname.c_str(), converged ? "CONVERGED" : "finished",
                    static_cast<long long>(done_steps), wall_s, num_threads, pe, fmax);
        std::fflush(stdout);
      }
      res.steps_completed = done_steps;
      res.rebuilds = rebuilds;
      res.wall_seconds = wall_s;
      res.ms_per_step = (done_steps > 0) ? (wall_s * 1000.0 / done_steps) : 0.0;
      res.final_pe_ev = pe;
      res.final_fmax_ev_ang = fmax;
      res.final_volume_ang3 = box[0] * box[1] * box[2];
      res.converged = converged ? 1 : 0;
      for (int c = 0; c < 6; ++c) res.virial6_ev[c] = vir6[c];
      for (int a = 0; a < 3; ++a) {
        res.final_box_ang[a] = box[a];
        res.final_tilt_ang[a] = tilt[a];
      }
      return;
    }

    // Mode B: OpenMP Multi-Core Molecular Dynamics
    if (has_constraints()) project_initial_positions();
    if (stage.init_temp_k == 0.0) init_maxwell_boltzmann(0.0, seed);
    else if (stage.init_temp_k > 0.0) init_maxwell_boltzmann(stage.init_temp_k, seed);
    else if (has_constraints()) apply_velocity_constraints();

    const bool use_csvr = (ens == "csvr" || ens == "nvt_csvr" || ens == "nvt" ||
                           ens == "npt" || ens == "npt_crescale");
    const bool use_langevin = (ens == "langevin" || ens == "nvt_langevin");
    const bool use_npt = (ens == "npt" || ens == "npt_crescale");
    const double dt_fs = (stage.dt_fs > 0.0) ? stage.dt_fs : 0.5;
    const double dt_ps = dt_fs * 1e-3;
    const double temp_k = (stage.temp_k >= 0.0) ? stage.temp_k : 300.0;
    const double tau_fs = (stage.tau_fs > 0.0) ? stage.tau_fs : 100.0;
    const double tau_p_fs = (stage.tau_p_fs > 0.0) ? stage.tau_p_fs : 1000.0;
    const double beta_t =
        (stage.compressibility_bar_inv > 0.0) ? stage.compressibility_bar_inv : 4.5e-5;

    rebuild_neighbors();
    double pe0 = 0.0, vir6[6] = {};
    const bool want_vir0 = (stage.compute_virial != 0) || use_npt;
    evaluate(true, want_vir0, pe0, vir6);
    double ke6_0[6] = {};
    compute_ke_tensor6(ke6_0);
    const double ke0 = 0.5 * (ke6_0[0] + ke6_0[1] + ke6_0[2]);
    const double temp0 = 2.0 * ke0 / (static_cast<double>(ndof) * kCpuBoltzEv);
    const double vol0 = cell.volume();
    double press6_bar[6] = {};
    double press_bar = 0.0;
    if (want_vir0) {
      const double conv0 = kCpuEvAng3ToBar / vol0;
      for (int c = 0; c < 6; ++c) press6_bar[c] = (ke6_0[c] + vir6[c]) * conv0;
      press_bar = (press6_bar[0] + press6_bar[1] + press6_bar[2]) / 3.0;
    }

    if (stage.steps == 0 && stage.warmup == 0) {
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
        res.final_box_ang[a] = box[a];
        res.final_tilt_ang[a] = tilt[a];
      }
      return;
    }

    std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ULL);
    std::normal_distribution<double> std_norm(0.0, 1.0);
    const double half_dt_ftm2v = 0.5 * dt_ps * kCpuFtm2v;
    const double dt_over_tau = (tau_fs > 0.0) ? (dt_fs / tau_fs) : 0.0;
    const double lang_c1 = use_langevin ? std::exp(-dt_over_tau) : 1.0;
    const double lang_c2_base =
        use_langevin
            ? std::sqrt(std::max(0.0, 1.0 - lang_c1 * lang_c1) * kCpuBoltzEv * temp_k / kCpuMvv2e)
            : 0.0;
    const double target_ke = 0.5 * static_cast<double>(ndof) * kCpuBoltzEv * temp_k;

    int64_t rebuild_count = 0, prod_thermo_samples = 0;
    double prod_etot_min = 1e300, prod_etot_max = -1e300;
    double last_pe = pe0, last_ke = ke0, last_temp = temp0;
    auto t_warmup_start = std::chrono::steady_clock::now();
    auto t_prod_start = t_warmup_start;

    const int64_t total_steps = stage.warmup + stage.steps;
    const int64_t baro_every =
        use_npt ? compute_crescale_baro_every(stage.check_every, check_every, dt_fs, tau_p_fs,
                                              total_steps)
                : check_every;
    double eff_half_skin = 0.5 * skin;
    bool force_rebuild_next = false;

    for (int64_t step = 1; step <= total_steps; ++step) {
      if (step == stage.warmup + 1) {
        rebuild_count = 0;
        t_prod_start = std::chrono::steady_clock::now();
      }
      const bool in_prod = (step > stage.warmup);
      const int64_t prod_step = in_prod ? (step - stage.warmup) : 0;
      const bool need_thermo =
          ((stage.thermo_every > 0) &&
           ((in_prod && (prod_step % stage.thermo_every == 0 || prod_step == stage.steps)) ||
            (!in_prod && step == stage.warmup))) ||
          (in_prod && prod_step == stage.steps);
      const bool need_traj = (traj != nullptr) && in_prod && (prod_step % stage.traj_every == 0);
      const bool need_baro = use_npt && (step % baro_every == 0);
      const bool need_e = need_thermo || need_traj;
      const bool need_v = (need_thermo && stage.compute_virial != 0) || need_baro;

      if (has_constraints()) x_prev = x;

      #pragma omp parallel for num_threads(num_threads) schedule(static)
      for (int32_t i = 0; i < n_atoms; ++i) {
        const double im = inv_mass[i];
        if (im <= 0.0) continue;
        const double vx = v[3 * i + 0] + half_dt_ftm2v * im * f[3 * i + 0];
        const double vy = v[3 * i + 1] + half_dt_ftm2v * im * f[3 * i + 1];
        const double vz = v[3 * i + 2] + half_dt_ftm2v * im * f[3 * i + 2];
        v[3 * i + 0] = vx;
        v[3 * i + 1] = vy;
        v[3 * i + 2] = vz;
        x[3 * i + 0] += dt_ps * vx;
        x[3 * i + 1] += dt_ps * vy;
        x[3 * i + 2] += dt_ps * vz;
      }

      if (has_constraints()) {
        apply_position_constraints(/*update_vel=*/true, dt_ps, need_v);
      }

      if ((skin <= 0.0) || force_rebuild_next ||
          (step % check_every == 0 && check_need_rebuild(eff_half_skin))) {
        rebuild_neighbors();
        eff_half_skin = 0.5 * skin;
        force_rebuild_next = false;
        ++rebuild_count;
      }

      double pe = 0.0;
      evaluate(need_e, need_v, pe, vir6);
      if (need_v && has_constraints()) {
        for (int c = 0; c < 6; ++c) vir6[c] += cons_vir6[c];
      }

      #pragma omp parallel for num_threads(num_threads) schedule(static)
      for (int32_t i = 0; i < n_atoms; ++i) {
        const double im = inv_mass[i];
        if (im <= 0.0) continue;
        v[3 * i + 0] += half_dt_ftm2v * im * f[3 * i + 0];
        v[3 * i + 1] += half_dt_ftm2v * im * f[3 * i + 1];
        v[3 * i + 2] += half_dt_ftm2v * im * f[3 * i + 2];
      }

      if (has_constraints()) apply_velocity_constraints();

      if (use_langevin) {
        const uint64_t s_step = seed ^ (static_cast<uint64_t>(step) * 0x517cc1b727220a95ULL);
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int32_t i = 0; i < n_atoms; ++i) {
          if (inv_mass[i] <= 0.0) continue;
          const uint64_t base = s_step ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL);
          const double u1 = host_u01(host_splitmix64(base + 1));
          const double u2 = host_u01(host_splitmix64(base + 2));
          const double u3 = host_u01(host_splitmix64(base + 3));
          const double u4 = host_u01(host_splitmix64(base + 4));
          const double r1 = std::sqrt(-2.0 * std::log(u1));
          const double r2 = std::sqrt(-2.0 * std::log(u3));
          const double g0 = r1 * std::cos(2.0 * kCpuPi * u2);
          const double g1 = r1 * std::sin(2.0 * kCpuPi * u2);
          const double g2 = r2 * std::cos(2.0 * kCpuPi * u4);
          const double sd = lang_c2_base * std::sqrt(inv_mass[i]);
          v[3 * i + 0] = lang_c1 * v[3 * i + 0] + sd * g0;
          v[3 * i + 1] = lang_c1 * v[3 * i + 1] + sd * g1;
          v[3 * i + 2] = lang_c1 * v[3 * i + 2] + sd * g2;
        }
        if (has_constraints()) apply_velocity_constraints();
      } else if (use_csvr) {
        const double alpha = host_bussi_alpha(compute_ke(), target_ke, ndof, dt_over_tau, rng);
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int32_t k = 0; k < 3 * n_atoms; ++k) v[k] *= alpha;
      }

      if (need_baro) {
        double ke6_now[6] = {};
        compute_ke_tensor6(ke6_now);
        const double dt_baro_fs = dt_fs * static_cast<double>(baro_every);
        const CRescaleStep bstep = compute_crescale_step(
            cell, ke6_now, vir6, stage, temp_k, dt_baro_fs, tau_p_fs, beta_t, rng);
        sync_arrays_from_cell();
        press_bar = bstep.press_iso_bar;
        for (int c = 0; c < 6; ++c) press6_bar[c] = bstep.press6_bar[c];
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int32_t i = 0; i < n_atoms; ++i) {
          const double rx = x[3 * i + 0] - lo[0];
          const double ry = x[3 * i + 1] - lo[1];
          const double rz = x[3 * i + 2] - lo[2];
          x[3 * i + 0] = lo[0] + bstep.m00 * rx + bstep.m01 * ry + bstep.m02 * rz;
          x[3 * i + 1] = lo[1] + bstep.m11 * ry + bstep.m12 * rz;
          x[3 * i + 2] = lo[2] + bstep.m22 * rz;
          const double vx = v[3 * i + 0], vy = v[3 * i + 1], vz = v[3 * i + 2];
          v[3 * i + 0] = bstep.im00 * vx;
          v[3 * i + 1] = bstep.im10 * vx + bstep.im11 * vy;
          v[3 * i + 2] = bstep.im20 * vx + bstep.im21 * vy + bstep.im22 * vz;
        }
        if (has_constraints()) {
          project_initial_positions();
          apply_velocity_constraints();
        }
        bool img_grew = false;
        const double cell_delta = compute_cell_shift_delta(img_grew);
        eff_half_skin = std::max(0.0, 0.5 * (skin - cell_delta));
        if (skin <= 0.0 || bstep.tilt_flipped || img_grew || cell_delta >= 0.55 * skin ||
            check_need_rebuild(eff_half_skin)) {
          force_rebuild_next = true;
        }
      }

      if (need_traj) {
        traj->write_frame(prod_step, static_cast<double>(prod_step) * dt_fs, pe, lo, box, pbc,
                          species_names, atom_species, x.data(), v.data(), tilt);
      }
      if (need_thermo) {
        double ke6[6] = {};
        compute_ke_tensor6(ke6);
        const double ke = 0.5 * (ke6[0] + ke6[1] + ke6[2]);
        const double etot = pe + ke;
        const double temp = 2.0 * ke / (static_cast<double>(ndof) * kCpuBoltzEv);
        last_pe = pe;
        last_ke = ke;
        last_temp = temp;
        if (need_v) {
          const double vol = cell.volume();
          const double conv = kCpuEvAng3ToBar / vol;
          for (int c = 0; c < 6; ++c) press6_bar[c] = (ke6[c] + vir6[c]) * conv;
          press_bar = (press6_bar[0] + press6_bar[1] + press6_bar[2]) / 3.0;
        }
        if (in_prod) {
          prod_etot_min = std::min(prod_etot_min, etot);
          prod_etot_max = std::max(prod_etot_max, etot);
          ++prod_thermo_samples;
        }
      }
      if (prog.enabled()) {
        const char* st_lbl = in_prod ? prod_stage_name.c_str() : "warmup";
        const int64_t st_cur = in_prod ? prod_step : step;
        const int64_t st_tot = in_prod ? stage.steps : stage.warmup;
        if (prog.should_report(st_cur, st_tot)) {
          const auto now = std::chrono::steady_clock::now();
          const double elapsed_s = std::chrono::duration<double>(
              now - (in_prod ? t_prod_start : t_warmup_start)).count();
          prog.emit(st_lbl, st_cur, st_tot, elapsed_s, dt_fs);
        }
      }
    }

    if (stage.dump_forces_path && stage.dump_forces_path[0]) {
      std::ofstream ofs(stage.dump_forces_path);
      ofs << std::setprecision(16);
      for (int32_t i = 0; i < n_atoms; ++i) {
        ofs << atom_ids[i] << " " << f[3 * i + 0] << " " << f[3 * i + 1] << " " << f[3 * i + 2]
            << "\n";
      }
    }

    const double wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prod_start).count();
    const double ms_step = (stage.steps > 0) ? (wall_s * 1000.0 / stage.steps) : 0.0;
    const double ns_day =
        (wall_s > 0.0 && stage.steps > 0)
            ? (static_cast<double>(stage.steps) * dt_fs * 1e-6 * 86400.0 / wall_s)
            : 0.0;
    const double drift_mev =
        (prod_thermo_samples >= 2) ? ((prod_etot_max - prod_etot_min) / n_real * 1000.0) : 0.0;

    if (verbose) {
      std::printf(
          "[gmd:cpu:%d-threads] %.4f ns/day | %.4f ms/step | wall=%.4f s | steps=%lld | "
          "rebuilds=%lld | NVE_drift=%.6f meV/atom\n",
          num_threads, ns_day, ms_step, wall_s, static_cast<long long>(stage.steps),
          static_cast<long long>(rebuild_count), drift_mev);
      std::fflush(stdout);
    }

    res.steps_completed = stage.steps;
    res.rebuilds = rebuild_count;
    res.wall_seconds = wall_s;
    res.ms_per_step = ms_step;
    res.ns_per_day = ns_day;
    res.final_pe_ev = last_pe;
    res.final_ke_ev = last_ke;
    res.final_temp_k = last_temp;
    res.final_press_bar = press_bar;
    res.final_volume_ang3 = cell.volume();
    res.nve_drift_mev_per_atom = drift_mev;
    for (int c = 0; c < 6; ++c) {
      res.virial6_ev[c] = vir6[c];
      res.final_press6_bar[c] = press6_bar[c];
    }
    for (int a = 0; a < 3; ++a) {
      res.final_box_ang[a] = box[a];
      res.final_tilt_ang[a] = tilt[a];
    }
  }
};

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_CPU_ENGINE_HPP
