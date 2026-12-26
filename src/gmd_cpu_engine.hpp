// SPDX-License-Identifier: MIT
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
#include <string>
#include <vector>

#include "generativemd/gmd_c_api.h"
#include "gmd_formats.hpp"

namespace gmd {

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
  int32_t pbc[3] = {1, 1, 1};
  double skin = 1.0;

  std::vector<std::string> species_names;
  std::vector<int32_t> atom_species;
  std::vector<int32_t> atom_ids;
  std::vector<double> mass;
  std::vector<double> inv_mass;
  std::vector<double> x;
  std::vector<double> x_hold;
  std::vector<double> v;
  std::vector<double> f;

  // Topology & classical/DMFF force-field tables
  std::vector<int32_t> bond_atoms;
  std::vector<double> bond_params;
  std::vector<int32_t> angle_atoms;
  std::vector<double> angle_params;
  std::vector<int32_t> dih_atoms;
  std::vector<double> dih_params;

  bool enable_nonbonded = false;
  int32_t coul_method = 0;  // 0 = DSF, 1 = Ewald/PME
  int32_t disp_lrc = 0;
  double nb_rcut = 10.0;
  double coul_alpha = 0.20;
  int32_t comb_rule = 0;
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

  static inline void host_mic(double ax, double ay, double az,
                              double bx, double by, double bz,
                              const double box[3], const int32_t pbc[3],
                              double& dx, double& dy, double& dz) {
    dx = bx - ax;
    dy = by - ay;
    dz = bz - az;
    if (pbc[0] && box[0] > 0.0) dx -= box[0] * std::nearbyint(dx / box[0]);
    if (pbc[1] && box[1] > 0.0) dy -= box[1] * std::nearbyint(dy / box[1]);
    if (pbc[2] && box[2] > 0.0) dz -= box[2] * std::nearbyint(dz / box[2]);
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
    #pragma omp parallel for num_threads(num_threads) schedule(static)
    for (int32_t i = 0; i < n_atoms; ++i) {
      for (int a = 0; a < 3; ++a) {
        if (pbc[a] && box[a] > 0.0) {
          x[3 * i + a] -= box[a] * std::floor((x[3 * i + a] - lo[a]) / box[a]);
          if (x[3 * i + a] >= lo[a] + box[a]) x[3 * i + a] -= box[a];
        }
        x_hold[3 * i + a] = x[3 * i + a];
      }
    }
    place_virtual_sites();

    if (!enable_nonbonded) {
      nlist_row_ptr.assign(n_atoms + 1, 0);
      nlist_edges.clear();
      return;
    }

    const double r_list = nb_rcut + skin;
    const double r_list2 = (r_list + 1e-3) * (r_list + 1e-3);
    int32_t n_img[3] = {0, 0, 0};
    int32_t nc[3] = {1, 1, 1};
    double inv_h[3] = {};
    for (int a = 0; a < 3; ++a) {
      if (pbc[a]) n_img[a] = std::max(1, static_cast<int32_t>(std::ceil((r_list + 1e-6) / box[a])));
      nc[a] = std::max(1, static_cast<int32_t>(std::floor(box[a] / std::max(r_list, 1.0))));
      inv_h[a] = static_cast<double>(nc[a]) / box[a];
    }

    const int32_t ncells = nc[0] * nc[1] * nc[2];
    std::vector<int32_t> head(ncells, -1), next(n_atoms, -1), atom_cid(n_atoms, 0);
    for (int32_t i = 0; i < n_atoms; ++i) {
      int32_t cx = std::clamp(static_cast<int32_t>(std::floor((x[3 * i + 0] - lo[0]) * inv_h[0])), 0, nc[0] - 1);
      int32_t cy = std::clamp(static_cast<int32_t>(std::floor((x[3 * i + 1] - lo[1]) * inv_h[1])), 0, nc[1] - 1);
      int32_t cz = std::clamp(static_cast<int32_t>(std::floor((x[3 * i + 2] - lo[2]) * inv_h[2])), 0, nc[2] - 1);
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
              int32_t ncid = (cz * nc[1] + cy) * nc[0] + cx;
              for (int32_t j = head[ncid]; j >= 0; j = next[j]) {
                if (j == i && sx == 0 && sy == 0 && sz == 0) continue;
                const double rx = (x[3 * j + 0] + sx * box[0]) - xi;
                const double ry = (x[3 * j + 1] + sy * box[1]) - yi;
                const double rz = (x[3 * j + 2] + sz * box[2]) - zi;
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
              for (int32_t j = 0; j < n_atoms; ++j) {
                if (j == i && sx == 0 && sy == 0 && sz == 0) continue;
                const double rx = (x[3 * j + 0] + sx * box[0]) - xi;
                const double ry = (x[3 * j + 1] + sy * box[1]) - yi;
                const double rz = (x[3 * j + 2] + sz * box[2]) - zi;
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

  inline void lookup_lj(int32_t i, int32_t j, double& sig, double& eps) const {
    if (n_lj_types > 0) {
      const int32_t ti = atom_lj_type[i];
      const int32_t tj = atom_lj_type[j];
      const size_t idx = static_cast<size_t>(ti) * n_lj_types + tj;
      sig = lj_sig_tab[idx];
      eps = lj_eps_tab[idx];
    } else {
      sig = (comb_rule == 1) ? std::sqrt(sigma[i] * sigma[j]) : 0.5 * (sigma[i] + sigma[j]);
      eps = std::sqrt(epsilon[i] * epsilon[j]);
    }
  }

  void precompute_lrc_sums() {
    lrc_c6_sum = 0.0;
    lrc_c12_sum = 0.0;
    if (!disp_lrc || !enable_nonbonded) return;
    if (n_lj_types > 0) {
      std::vector<double> counts(n_lj_types, 0.0);
      for (int32_t i = 0; i < n_atoms; ++i) counts[atom_lj_type[i]] += 1.0;
      for (int32_t a = 0; a < n_lj_types; ++a) {
        for (int32_t b = 0; b < n_lj_types; ++b) {
          const double sig = lj_sig_tab[a * n_lj_types + b];
          const double eps = lj_eps_tab[a * n_lj_types + b];
          const double s6 = std::pow(sig, 6);
          const double w = counts[a] * counts[b];
          lrc_c6_sum += w * 4.0 * eps * s6;
          lrc_c12_sum += w * 4.0 * eps * s6 * s6;
        }
      }
      return;
    }
    // Group identical (sigma, epsilon) classes for exact O(K^2) multi-component LRC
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
        const double sig =
            (comb_rule == 1) ? std::sqrt(ca.sig * cb.sig) : (0.5 * (ca.sig + cb.sig));
        const double eps = std::sqrt(ca.eps * cb.eps);
        const double s6 = std::pow(sig, 6);
        const double w = ca.cnt * cb.cnt;
        lrc_c6_sum += w * 4.0 * eps * s6;
        lrc_c12_sum += w * 4.0 * eps * s6 * s6;
      }
    }
  }

  double compute_dispersion_lrc(double& vir_diag_add) const {
    vir_diag_add = 0.0;
    if (!disp_lrc || !enable_nonbonded || nb_rcut <= 0.0) return 0.0;
    const double vol = box[0] * box[1] * box[2];
    const double rc3 = nb_rcut * nb_rcut * nb_rcut;
    const double rc9 = rc3 * rc3 * rc3;
    const double e_lrc = (2.0 * kCpuPi / vol) * (lrc_c12_sum / (9.0 * rc9) - lrc_c6_sum / (3.0 * rc3));
    const double w_tot =
        (4.0 * kCpuPi / vol) * (2.0 * lrc_c12_sum / (9.0 * rc9) - lrc_c6_sum / (3.0 * rc3));
    vir_diag_add = w_tot / 3.0;
    return e_lrc;
  }

  // Exact OpenMP reciprocal Ewald sum for CPU PME/Ewald mode (`coul_method == 1`).
  void evaluate_cpu_ewald_reciprocal(double& pe_out, double vir6_out[6], bool need_v) {
    const double beta =
        (coul_alpha > 0.0) ? coul_alpha : (std::sqrt(-std::log(1e-5)) / std::max(nb_rcut, 4.0));
    const double vol = box[0] * box[1] * box[2];
    // K_max such that exp(-k^2 / (4*beta^2)) < 1e-6 -> k_max ~ 2 * beta * 3.8
    const double k_cut = 2.0 * beta * 3.8;
    const int32_t m0_max = std::max(1, static_cast<int32_t>(std::ceil(k_cut * box[0] / (2.0 * kCpuPi))));
    const int32_t m1_max = std::max(1, static_cast<int32_t>(std::ceil(k_cut * box[1] / (2.0 * kCpuPi))));
    const int32_t m2_max = std::max(1, static_cast<int32_t>(std::ceil(k_cut * box[2] / (2.0 * kCpuPi))));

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
          const double kx = (2.0 * kCpuPi / box[0]) * m0;
          const double ky = (2.0 * kCpuPi / box[1]) * m1;
          const double kz = (2.0 * kCpuPi / box[2]) * m2;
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
    const int32_t na = static_cast<int32_t>(angle_atoms.size() / 3);
    const int32_t nd = static_cast<int32_t>(dih_atoms.size() / 4);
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
          const double sr2 = sig * sig * ir2;
          const double sr6 = sr2 * sr2 * sr2, sr12 = sr6 * sr6;
          if (need_e) pe += 4.0 * eps * (sr12 - sr6);
          fr += 24.0 * eps * (2.0 * sr12 - sr6) * ir2;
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
            const double dx = (x[3 * j + 0] + ed.sx * box[0]) - xi;
            const double dy = (x[3 * j + 1] + ed.sy * box[1]) - yi;
            const double dz = (x[3 * j + 2] + ed.sz * box[2]) - zi;
            const double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 >= rc2 || r2 <= 1e-24) continue;

            const bool nearest =
                (!pbc[0] || std::fabs(dx) <= 0.5 * box[0] + 1e-6) &&
                (!pbc[1] || std::fabs(dy) <= 0.5 * box[1] + 1e-6) &&
                (!pbc[2] || std::fabs(dz) <= 0.5 * box[2] + 1e-6);
            if (nearest && std::binary_search(ex_row.begin(), ex_row.end(), j)) continue;

            const double r = std::sqrt(r2);
            const double ir = 1.0 / r, ir2 = ir * ir;
            double sig, eps;
            lookup_lj(i, j, sig, eps);

            double up = 0.0, fmr = 0.0;
            if (eps > 0.0 && sig > 0.0) {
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

    if (n_vsites > 0) {
      redistribute_virtual_site_forces(need_v ? vir6_loc : nullptr);
    }

    if (need_e) out_pe = pe;
    if (need_v && out_vir6) {
      for (int c = 0; c < 6; ++c) out_vir6[c] = vir6_loc[c];
    }
  }

  void init(const gmd_system_desc_t& sys, const gmd_potential_desc_t& pot, int32_t req_threads) {
    if (pot.n_models > 0) {
      throw std::runtime_error(
          "Compiled CUDA MLIP bundle (.so) requires backend='cuda'; CPU OpenMP engine supports "
          "classical and DMFF force-field topologies");
    }
    if (!pot.topology) {
      throw std::runtime_error("CPU OpenMP engine requires a non-null molecular topology");
    }
    n_atoms = sys.n_atoms;
    num_threads = std::max<int32_t>(1, req_threads > 0 ? req_threads : omp_get_max_threads());
    skin = (pot.skin_ang >= 0.0) ? pot.skin_ang : 1.0;
    for (int a = 0; a < 3; ++a) {
      lo[a] = sys.lo[a];
      box[a] = sys.box[a];
      pbc[a] = sys.pbc[a] ? 1 : 0;
      if (box[a] <= 0.0) throw std::runtime_error("System box dimensions must be positive");
    }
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

  bool check_need_rebuild() const {
    if (skin <= 0.0) return true;
    const double half_skin_sq = (0.5 * skin) * (0.5 * skin);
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
    const int64_t ndof = std::max<int64_t>(1, 3LL * n_real - 3LL);
    if (n_real > 1 && m_tot > 0.0) {
      for (int32_t i = 0; i < n_atoms; ++i) {
        if (mass[i] <= 0.0) continue;
        v[3 * i + 0] -= px / m_tot;
        v[3 * i + 1] -= py / m_tot;
        v[3 * i + 2] -= pz / m_tot;
      }
    }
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
    const bool verbose = (stage.verbose != 0);
    const int64_t check_every = std::max<int64_t>(1, stage.check_every > 0 ? stage.check_every : 5);
    const uint64_t seed = (stage.seed != 0) ? stage.seed : 12345ULL;
    const int32_t n_real = std::max<int32_t>(1, n_atoms - n_vsites);
    const int64_t ndof = std::max<int64_t>(1, 3LL * n_real - 3LL);

    std::unique_ptr<TrajectoryWriter> traj;
    if (stage.traj_path && stage.traj_path[0] && stage.traj_every > 0) {
      traj = std::make_unique<TrajectoryWriter>(
          stage.traj_path, n_atoms, stage.dt_fs > 0.0 ? stage.dt_fs : 0.5, stage.traj_append != 0);
    }

    // Mode A: OpenMP CPU FIRE 2.0 Minimization
    if (ens == "minimize" || ens == "min" || ens == "fire") {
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
          traj->write_frame(st, 0.0, pe, lo, box, pbc, species_names, atom_species, x.data(), nullptr);
        }
      }

      evaluate(true, stage.compute_virial != 0, pe, vir6);
      compute_fire_metrics(P, v2, f2, fmax);
      if (fmax <= fmax_tol) converged = true;
      std::fill(v.begin(), v.end(), 0.0);
      const double wall_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (verbose) {
        std::printf("[gmd:cpu:%s] FIRE %s in %lld steps (%.4f s, %d threads): PotEng %.10f eV | Fmax %.6f eV/A\n",
                    sname.c_str(), converged ? "CONVERGED" : "finished",
                    static_cast<long long>(done_steps), wall_s, num_threads, pe, fmax);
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
      return;
    }

    // Mode B: OpenMP Multi-Core Molecular Dynamics
    if (stage.init_temp_k == 0.0) init_maxwell_boltzmann(0.0, seed);
    else if (stage.init_temp_k > 0.0) init_maxwell_boltzmann(stage.init_temp_k, seed);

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
    const double ke0 = compute_ke();
    const double temp0 = 2.0 * ke0 / (static_cast<double>(ndof) * kCpuBoltzEv);
    const double vol0 = box[0] * box[1] * box[2];
    double press_bar =
        want_vir0 ? ((2.0 * ke0 + vir6[0] + vir6[1] + vir6[2]) / (3.0 * vol0) * kCpuEvAng3ToBar)
                  : 0.0;

    if (stage.steps == 0 && stage.warmup == 0) {
      res.final_pe_ev = pe0;
      res.final_ke_ev = ke0;
      res.final_temp_k = temp0;
      res.final_press_bar = press_bar;
      res.final_volume_ang3 = vol0;
      for (int c = 0; c < 6; ++c) res.virial6_ev[c] = vir6[c];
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
    auto t_prod_start = std::chrono::steady_clock::now();

    const int64_t total_steps = stage.warmup + stage.steps;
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
      const bool need_baro = use_npt && (step % check_every == 0);
      const bool need_e = need_thermo || need_traj;
      const bool need_v = (need_thermo && stage.compute_virial != 0) || need_baro;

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

      if ((skin <= 0.0) || (step % check_every == 0 && check_need_rebuild())) {
        rebuild_neighbors();
        ++rebuild_count;
      }

      double pe = 0.0;
      evaluate(need_e, need_v, pe, vir6);

      #pragma omp parallel for num_threads(num_threads) schedule(static)
      for (int32_t i = 0; i < n_atoms; ++i) {
        const double im = inv_mass[i];
        if (im <= 0.0) continue;
        v[3 * i + 0] += half_dt_ftm2v * im * f[3 * i + 0];
        v[3 * i + 1] += half_dt_ftm2v * im * f[3 * i + 1];
        v[3 * i + 2] += half_dt_ftm2v * im * f[3 * i + 2];
      }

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
      } else if (use_csvr) {
        const double alpha = host_bussi_alpha(compute_ke(), target_ke, ndof, dt_over_tau, rng);
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int32_t k = 0; k < 3 * n_atoms; ++k) v[k] *= alpha;
      }

      if (need_baro) {
        const double ke_now = compute_ke();
        const double vol = box[0] * box[1] * box[2];
        press_bar =
            (2.0 * ke_now + vir6[0] + vir6[1] + vir6[2]) / (3.0 * vol) * kCpuEvAng3ToBar;
        const double dt_baro_fs = dt_fs * static_cast<double>(check_every);
        const double kbt_bar_ang3 = kCpuBoltzEv * temp_k * kCpuEvAng3ToBar;
        const double dv_det =
            -(beta_t * dt_baro_fs / tau_p_fs) * vol * (stage.press_bar - press_bar);
        const double dv_stoch =
            std::sqrt(2.0 * kbt_bar_ang3 * beta_t * vol * dt_baro_fs / tau_p_fs) * std_norm(rng);
        const double mu = std::cbrt(std::clamp(1.0 + (dv_det + dv_stoch) / vol, 0.85, 1.15));
        for (int a = 0; a < 3; ++a) box[a] *= mu;
        const double inv_mu = 1.0 / mu;
        #pragma omp parallel for num_threads(num_threads) schedule(static)
        for (int32_t i = 0; i < n_atoms; ++i) {
          for (int a = 0; a < 3; ++a) {
            x[3 * i + a] = lo[a] + (x[3 * i + a] - lo[a]) * mu;
            v[3 * i + a] *= inv_mu;
          }
        }
        rebuild_neighbors();
        ++rebuild_count;
      }

      if (need_traj) {
        traj->write_frame(prod_step, static_cast<double>(prod_step) * dt_fs, pe, lo, box, pbc,
                          species_names, atom_species, x.data(), v.data());
      }
      if (need_thermo) {
        const double ke = compute_ke();
        const double etot = pe + ke;
        const double temp = 2.0 * ke / (static_cast<double>(ndof) * kCpuBoltzEv);
        last_pe = pe;
        last_ke = ke;
        last_temp = temp;
        if (need_v) {
          const double vol = box[0] * box[1] * box[2];
          press_bar =
              (2.0 * ke + vir6[0] + vir6[1] + vir6[2]) / (3.0 * vol) * kCpuEvAng3ToBar;
        }
        if (in_prod) {
          prod_etot_min = std::min(prod_etot_min, etot);
          prod_etot_max = std::max(prod_etot_max, etot);
          ++prod_thermo_samples;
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
    res.final_volume_ang3 = box[0] * box[1] * box[2];
    res.nve_drift_mev_per_atom = drift_mev;
    for (int c = 0; c < 6; ++c) res.virial6_ev[c] = vir6[c];
  }
};

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_CPU_ENGINE_HPP
