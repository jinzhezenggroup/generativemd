// SPDX-License-Identifier: GPL-3.0-or-later
// Unified Triclinic Simulation Cell (`GmdBox`) and Stochastic Cell-Rescaling (C-rescale)
// Barostat math shared across CPU (OpenMP), CUDA kernels, PME/Ewald, and I/O parsers.
//
// Convention (LAMMPS upper-triangular triclinic cell matrix H, columns = lattice vectors):
//   a = (lx, 0,  0 )
//   b = (xy, ly, 0 )
//   c = (xz, yz, lz)
//
//       [ lx  xy  xz ]             [ 1/lx  -xy/(lx*ly)  (xy*yz - xz*ly)/(lx*ly*lz) ]
//   H = [ 0   ly  yz ],    H^-1 =  [  0       1/ly            -yz/(ly*lz)          ]
//       [ 0   0   lz ]             [  0        0                  1/lz             ]
//
// When `is_triclinic == 0` (xy == xz == yz == 0), every operation dispatches to a zero-overhead
// orthorhombic fast path identical to the original axis-aligned box math.

#ifndef GENERATIVEMD_GMD_CELL_HPP
#define GENERATIVEMD_GMD_CELL_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>

#include "generativemd/gmd_c_api.h"

#ifdef __CUDACC__
#define GMD_HD __host__ __device__ __forceinline__
#else
#define GMD_HD inline
#endif

namespace gmd {

// Exact CODATA 2018 `metal` unit conversion constants shared across CPU and CUDA backends:
//   Length: Angstrom, Energy: eV, Force: eV/Angstrom, Mass: amu (g/mol),
//   Time: ps, Velocity: Angstrom/ps, Charge: elementary charge e.
constexpr double kMvv2e = 1.0364269656262174e-4;
constexpr double kFtm2v = 1.0 / kMvv2e;            // 9648.533212331002
constexpr double kBoltzEv = 8.617333262145179e-5;  // eV / K
constexpr double kCoulombEvAng = 14.39964547842567;
constexpr double kEvAng3ToBar = 1602176.634;       // 1 eV / A^3 in bar
constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoOverSqrtPi = 1.12837916709551257390;

struct GmdBox {
  double lo[3];
  double lx, ly, lz;
  double xy, xz, yz;
  double inv_lx, inv_ly, inv_lz;
  double hinv_xy, hinv_xz, hinv_yz;
  double h_perp[3];      // Perpendicular face-to-face heights h_a, h_b, h_c
  double r_voronoi_sq;   // (0.5 * min_{periodic} h_perp)^2 safe MIC radius squared
  int32_t pbc[3];
  int32_t is_triclinic;

  static inline GmdBox make(const double in_lo[3],
                            const double in_box[3],
                            const double in_tilt[3],
                            const int32_t in_pbc[3]) {
    GmdBox c{};
    for (int a = 0; a < 3; ++a) {
      c.lo[a] = in_lo ? in_lo[a] : 0.0;
      c.pbc[a] = (in_pbc && in_pbc[a]) ? 1 : 0;
    }
    c.lx = in_box[0];
    c.ly = in_box[1];
    c.lz = in_box[2];
    if (c.lx <= 0.0 || c.ly <= 0.0 || c.lz <= 0.0) {
      throw std::runtime_error("Simulation cell diagonal lengths (lx, ly, lz) must be positive");
    }
    c.xy = in_tilt ? in_tilt[0] : 0.0;
    c.xz = in_tilt ? in_tilt[1] : 0.0;
    c.yz = in_tilt ? in_tilt[2] : 0.0;
    c.refresh();
    return c;
  }

  static inline GmdBox ortho(const double in_lo[3],
                             const double in_box[3],
                             const int32_t in_pbc[3]) {
    const double zero_tilt[3] = {0.0, 0.0, 0.0};
    return make(in_lo, in_box, zero_tilt, in_pbc);
  }

  inline void refresh() {
    inv_lx = 1.0 / lx;
    inv_ly = 1.0 / ly;
    inv_lz = 1.0 / lz;
    is_triclinic =
        (std::fabs(xy) > 1e-12 || std::fabs(xz) > 1e-12 || std::fabs(yz) > 1e-12) ? 1 : 0;
    if (!is_triclinic) {
      xy = xz = yz = 0.0;
      hinv_xy = hinv_xz = hinv_yz = 0.0;
      h_perp[0] = lx;
      h_perp[1] = ly;
      h_perp[2] = lz;
    } else {
      hinv_xy = -xy * inv_lx * inv_ly;
      hinv_yz = -yz * inv_ly * inv_lz;
      hinv_xz = (xy * yz - xz * ly) * inv_lx * inv_ly * inv_lz;
      // Row norms of H^{-1} give exact reciprocal heights: h_k = 1 / ||(H^{-1})_{k,:}||.
      const double g0 = std::sqrt(inv_lx * inv_lx + hinv_xy * hinv_xy + hinv_xz * hinv_xz);
      const double g1 = std::sqrt(inv_ly * inv_ly + hinv_yz * hinv_yz);
      h_perp[0] = 1.0 / g0;
      h_perp[1] = 1.0 / g1;
      h_perp[2] = lz;
    }
    double h_min = 1e30;
    for (int a = 0; a < 3; ++a) {
      if (pbc[a]) h_min = std::min(h_min, h_perp[a]);
    }
    r_voronoi_sq = (h_min < 1e29) ? (0.25 * h_min * h_min - 1e-12) : 1e300;
  }

  GMD_HD double volume() const { return lx * ly * lz; }

  // Cartesian displacement -> fractional displacement: s = H^{-1} r
  GMD_HD void cart_to_frac(double rx, double ry, double rz,
                           double& sx, double& sy, double& sz) const {
    if (!is_triclinic) {
      sx = rx * inv_lx;
      sy = ry * inv_ly;
      sz = rz * inv_lz;
    } else {
      sz = rz * inv_lz;
      sy = ry * inv_ly + hinv_yz * rz;
      sx = rx * inv_lx + hinv_xy * ry + hinv_xz * rz;
    }
  }

  // Fractional displacement -> Cartesian displacement: r = H s
  GMD_HD void frac_to_cart(double sx, double sy, double sz,
                           double& rx, double& ry, double& rz) const {
    if (!is_triclinic) {
      rx = lx * sx;
      ry = ly * sy;
      rz = lz * sz;
    } else {
      rx = lx * sx + xy * sy + xz * sz;
      ry = ly * sy + yz * sz;
      rz = lz * sz;
    }
  }

  // Wrap Cartesian point into primary cell fractional domain [0, 1)^3 on periodic axes.
  GMD_HD void wrap_point(double& x, double& y, double& z) const {
    if (!is_triclinic) {
      if (pbc[0] && lx > 0.0) {
        x -= lx * floor((x - lo[0]) * inv_lx);
        if (x >= lo[0] + lx) x -= lx;
      }
      if (pbc[1] && ly > 0.0) {
        y -= ly * floor((y - lo[1]) * inv_ly);
        if (y >= lo[1] + ly) y -= ly;
      }
      if (pbc[2] && lz > 0.0) {
        z -= lz * floor((z - lo[2]) * inv_lz);
        if (z >= lo[2] + lz) z -= lz;
      }
      return;
    }
    double sx, sy, sz;
    cart_to_frac(x - lo[0], y - lo[1], z - lo[2], sx, sy, sz);
    if (pbc[0]) {
      sx -= floor(sx);
      if (sx >= 1.0) sx -= 1.0;
    }
    if (pbc[1]) {
      sy -= floor(sy);
      if (sy >= 1.0) sy -= 1.0;
    }
    if (pbc[2]) {
      sz -= floor(sz);
      if (sz >= 1.0) sz -= 1.0;
    }
    double rx, ry, rz;
    frac_to_cart(sx, sy, sz, rx, ry, rz);
    x = lo[0] + rx;
    y = lo[1] + ry;
    z = lo[2] + rz;
  }

  // Exact Euclidean minimum-image displacement dr = r_b - r_a.
  // Fast path: orthorhombic (3 lines) or triclinic inside the inscribed Voronoi sphere
  // (r^2 < (0.5 * min h_perp)^2); fallback: greedy lattice reduction over {-1, 0, +1}^3
  // so skewed hexagonal (60/120 deg) and sheared triclinic cells always return the true
  // shortest periodic image vector.
  GMD_HD void mic_delta(double ax, double ay, double az,
                        double bx, double by, double bz,
                        double& dx, double& dy, double& dz) const {
    dx = bx - ax;
    dy = by - ay;
    dz = bz - az;
    if (!is_triclinic) {
      if (pbc[0] && lx > 0.0) dx -= lx * nearbyint(dx * inv_lx);
      if (pbc[1] && ly > 0.0) dy -= ly * nearbyint(dy * inv_ly);
      if (pbc[2] && lz > 0.0) dz -= lz * nearbyint(dz * inv_lz);
      return;
    }
    double sx, sy, sz;
    cart_to_frac(dx, dy, dz, sx, sy, sz);
    if (pbc[0]) sx -= nearbyint(sx);
    if (pbc[1]) sy -= nearbyint(sy);
    if (pbc[2]) sz -= nearbyint(sz);
    frac_to_cart(sx, sy, sz, dx, dy, dz);

    double best_r2 = dx * dx + dy * dy + dz * dz;
    if (best_r2 < r_voronoi_sq) return;

    const int ix_lim = pbc[0] ? 1 : 0;
    const int iy_lim = pbc[1] ? 1 : 0;
    const int iz_lim = pbc[2] ? 1 : 0;
    for (int pass = 0; pass < 2; ++pass) {
      bool improved = false;
      const double cx = dx, cy = dy, cz = dz;
      for (int iz = -iz_lim; iz <= iz_lim; ++iz) {
        const double tz = static_cast<double>(iz);
        for (int iy = -iy_lim; iy <= iy_lim; ++iy) {
          const double ty = static_cast<double>(iy);
          const double cand_y = cy + ty * ly + tz * yz;
          const double cand_z = cz + tz * lz;
          const double yz2 = cand_y * cand_y + cand_z * cand_z;
          if (yz2 >= best_r2) continue;
          for (int ix = -ix_lim; ix <= ix_lim; ++ix) {
            if (ix == 0 && iy == 0 && iz == 0) continue;
            const double cand_x = cx + static_cast<double>(ix) * lx + ty * xy + tz * xz;
            const double r2 = cand_x * cand_x + yz2;
            if (r2 < best_r2 - 1e-14) {
              best_r2 = r2;
              dx = cand_x;
              dy = cand_y;
              dz = cand_z;
              improved = true;
            }
          }
        }
      }
      if (!improved) break;
    }
  }

  // Check whether a pair displacement (dx, dy, dz) corresponds to the minimum-image pair
  // (used to exclude intramolecular 1-2/1-3/1-4 pairs only on their true nearest image).
  GMD_HD bool is_nearest_image(double dx, double dy, double dz) const {
    if (!is_triclinic) {
      return (!pbc[0] || fabs(dx) <= 0.5 * lx + 1e-6) &&
             (!pbc[1] || fabs(dy) <= 0.5 * ly + 1e-6) &&
             (!pbc[2] || fabs(dz) <= 0.5 * lz + 1e-6);
    }
    double mdx, mdy, mdz;
    mic_delta(0.0, 0.0, 0.0, dx, dy, dz, mdx, mdy, mdz);
    return fabs(dx - mdx) < 1e-5 && fabs(dy - mdy) < 1e-5 && fabs(dz - mdz) < 1e-5;
  }

  // Exact Cartesian AABB enclosing all local + periodic ghost atoms within `r_list`.
  inline void ghost_aabb(double r_list, double out_min[3], double out_max[3]) const {
    const double pad = r_list + 1e-3;
    if (!is_triclinic) {
      out_min[0] = lo[0] - pad;
      out_min[1] = lo[1] - pad;
      out_min[2] = lo[2] - pad;
      out_max[0] = lo[0] + lx + pad;
      out_max[1] = lo[1] + ly + pad;
      out_max[2] = lo[2] + lz + pad;
      return;
    }
    // Every ghost accepted by fractional slab check satisfies s_k in [-d_k, 1 + d_k],
    // where d_k = pad / h_perp[k] on periodic axes (0 on non-periodic axes).
    const double d0 = pbc[0] ? (pad / h_perp[0]) : 0.0;
    const double d1 = pbc[1] ? (pad / h_perp[1]) : 0.0;
    const double d2 = pbc[2] ? (pad / h_perp[2]) : 0.0;
    const double s0_lo = -d0, s0_hi = 1.0 + d0;
    const double s1_lo = -d1, s1_hi = 1.0 + d1;
    const double s2_lo = -d2, s2_hi = 1.0 + d2;

    auto min_prod = [](double coeff, double a, double b) {
      return (coeff >= 0.0) ? (coeff * a) : (coeff * b);
    };
    auto max_prod = [](double coeff, double a, double b) {
      return (coeff >= 0.0) ? (coeff * b) : (coeff * a);
    };

    out_min[0] = lo[0] + min_prod(lx, s0_lo, s0_hi) + min_prod(xy, s1_lo, s1_hi) +
                 min_prod(xz, s2_lo, s2_hi) - (pbc[0] ? 1e-3 : pad);
    out_max[0] = lo[0] + max_prod(lx, s0_lo, s0_hi) + max_prod(xy, s1_lo, s1_hi) +
                 max_prod(xz, s2_lo, s2_hi) + (pbc[0] ? 1e-3 : pad);
    out_min[1] = lo[1] + min_prod(ly, s1_lo, s1_hi) + min_prod(yz, s2_lo, s2_hi) -
                 (pbc[1] ? 1e-3 : pad);
    out_max[1] = lo[1] + max_prod(ly, s1_lo, s1_hi) + max_prod(yz, s2_lo, s2_hi) +
                 (pbc[1] ? 1e-3 : pad);
    out_min[2] = lo[2] + min_prod(lz, s2_lo, s2_hi) - (pbc[2] ? 1e-3 : pad);
    out_max[2] = lo[2] + max_prod(lz, s2_lo, s2_hi) + (pbc[2] ? 1e-3 : pad);
  }

  // Lattice vector Euclidean lengths |a|, |b|, |c|.
  inline void lattice_lengths(double out_abc[3]) const {
    out_abc[0] = lx;
    out_abc[1] = std::sqrt(xy * xy + ly * ly);
    out_abc[2] = std::sqrt(xz * xz + yz * yz + lz * lz);
  }

  // Cosine of inter-axial angles for CHARMM/NAMD DCD unit cell record:
  //   [A, cos(gamma), B, cos(beta), cos(alpha), C]
  inline void dcd_cell6(double out6[6]) const {
    if (!is_triclinic) {
      out6[0] = lx;
      out6[1] = 0.0;
      out6[2] = ly;
      out6[3] = 0.0;
      out6[4] = 0.0;
      out6[5] = lz;
      return;
    }
    double abc[3];
    lattice_lengths(abc);
    const double cos_gamma = xy / std::max(abc[1], 1e-30);
    const double cos_beta = xz / std::max(abc[2], 1e-30);
    const double cos_alpha = (xy * xz + ly * yz) / std::max(abc[1] * abc[2], 1e-30);
    out6[0] = abc[0];
    out6[1] = cos_gamma;
    out6[2] = abc[1];
    out6[3] = cos_beta;
    out6[4] = cos_alpha;
    out6[5] = abc[2];
  }
};

// Canonicalize an arbitrary 3x3 row-vector lattice matrix A (rows = a, b, c) into the
// LAMMPS upper-triangular frame (rows = (lx,0,0), (xy,ly,0), (xz,yz,lz)) via proper rotation R.
// Returns `rotated = true` when R != I (and fills row-major R[3][3] so r' = R * r).
inline bool canonicalize_lattice_rows(double lat[3][3],
                                      double out_box[3],
                                      double out_tilt[3],
                                      double out_rot[3][3]) {
  // Default identity rotation
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) out_rot[i][j] = (i == j) ? 1.0 : 0.0;

  // Fast check: already in canonical LAMMPS form (a=(lx,0,0), b=(xy,ly,0), c=(xz,yz,lz), lx,ly,lz>0)
  if (lat[0][0] > 0.0 && lat[1][1] > 0.0 && lat[2][2] > 0.0 &&
      std::fabs(lat[0][1]) <= 1e-12 && std::fabs(lat[0][2]) <= 1e-12 &&
      std::fabs(lat[1][2]) <= 1e-12) {
    out_box[0] = lat[0][0];
    out_box[1] = lat[1][1];
    out_box[2] = lat[2][2];
    out_tilt[0] = (std::fabs(lat[1][0]) > 1e-12) ? lat[1][0] : 0.0;
    out_tilt[1] = (std::fabs(lat[2][0]) > 1e-12) ? lat[2][0] : 0.0;
    out_tilt[2] = (std::fabs(lat[2][1]) > 1e-12) ? lat[2][1] : 0.0;
    return false;
  }

  // Ensure right-handed lattice (det > 0) without altering chirality of atoms by flipping c if needed.
  auto cross3 = [](const double u[3], const double v[3], double w[3]) {
    w[0] = u[1] * v[2] - u[2] * v[1];
    w[1] = u[2] * v[0] - u[0] * v[2];
    w[2] = u[0] * v[1] - u[1] * v[0];
  };
  auto dot3 = [](const double u[3], const double v[3]) {
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  };
  double a[3] = {lat[0][0], lat[0][1], lat[0][2]};
  double b[3] = {lat[1][0], lat[1][1], lat[1][2]};
  double c[3] = {lat[2][0], lat[2][1], lat[2][2]};
  double ab[3];
  cross3(a, b, ab);
  const double det = dot3(ab, c);
  if (std::fabs(det) <= 1e-12) {
    throw std::runtime_error("Singular (zero-volume) 3x3 simulation cell matrix");
  }
  if (det < 0.0) {
    c[0] = -c[0];
    c[1] = -c[1];
    c[2] = -c[2];
  }

  const double na = std::sqrt(dot3(a, a));
  double e1[3] = {a[0] / na, a[1] / na, a[2] / na};
  const double b_dot_e1 = dot3(b, e1);
  double u2[3] = {b[0] - b_dot_e1 * e1[0], b[1] - b_dot_e1 * e1[1], b[2] - b_dot_e1 * e1[2]};
  const double nu2 = std::sqrt(dot3(u2, u2));
  if (nu2 <= 1e-12) throw std::runtime_error("Degenerate collinear a and b lattice vectors");
  double e2[3] = {u2[0] / nu2, u2[1] / nu2, u2[2] / nu2};
  double e3[3];
  cross3(e1, e2, e3);

  for (int k = 0; k < 3; ++k) {
    out_rot[0][k] = e1[k];
    out_rot[1][k] = e2[k];
    out_rot[2][k] = e3[k];
  }
  out_box[0] = na;
  out_box[1] = nu2;
  out_box[2] = dot3(c, e3);
  out_tilt[0] = b_dot_e1;
  out_tilt[1] = dot3(c, e1);
  out_tilt[2] = dot3(c, e2);
  if (std::fabs(out_tilt[0]) <= 1e-12) out_tilt[0] = 0.0;
  if (std::fabs(out_tilt[1]) <= 1e-12) out_tilt[1] = 0.0;
  if (std::fabs(out_tilt[2]) <= 1e-12) out_tilt[2] = 0.0;
  return true;
}

// Convert crystallographic cell parameters (a, b, c [A], alpha, beta, gamma [deg])
// into LAMMPS canonical upper-triangular (box[3], tilt[3]).
inline void cell_from_lengths_angles(double a, double b, double c,
                                     double alpha_deg, double beta_deg, double gamma_deg,
                                     double out_box[3], double out_tilt[3]) {
  constexpr double kD2R = 3.14159265358979323846 / 180.0;
  const double ca = (std::fabs(alpha_deg - 90.0) <= 1e-9) ? 0.0 : std::cos(alpha_deg * kD2R);
  const double cb = (std::fabs(beta_deg - 90.0) <= 1e-9) ? 0.0 : std::cos(beta_deg * kD2R);
  const double cg = (std::fabs(gamma_deg - 90.0) <= 1e-9) ? 0.0 : std::cos(gamma_deg * kD2R);
  const double sg = (std::fabs(gamma_deg - 90.0) <= 1e-9) ? 1.0 : std::sin(gamma_deg * kD2R);
  if (a <= 0.0 || b <= 0.0 || c <= 0.0 || sg <= 1e-12) {
    throw std::runtime_error("Invalid crystallographic cell parameters");
  }
  const double lx = a;
  const double xy = b * cg;
  const double ly = b * sg;
  const double xz = c * cb;
  const double yz = (b * c * ca - xy * xz) / ly;
  const double lz_sq = c * c - xz * xz - yz * yz;
  if (lz_sq <= 1e-12) {
    throw std::runtime_error("Invalid crystallographic cell angles (non-positive volume)");
  }
  out_box[0] = lx;
  out_box[1] = ly;
  out_box[2] = std::sqrt(lz_sq);
  out_tilt[0] = (std::fabs(xy) <= 1e-12) ? 0.0 : xy;
  out_tilt[1] = (std::fabs(xz) <= 1e-12) ? 0.0 : xz;
  out_tilt[2] = (std::fabs(yz) <= 1e-12) ? 0.0 : yz;
}

// ============================================================================
// Shared Stochastic Cell-Rescaling (C-rescale) Barostat Step
// (Bernetti & Bussi, J. Chem. Phys. 153, 114107 (2020); Del Tatto et al., 2022)
// ============================================================================
// Supports all 4 coupling modes (isotropic, semiisotropic + surface tension, anisotropic,
// triclinic) and outputs the exact upper-triangular scaling matrix mu (for H <- mu * H and
// r <- lo + mu * (r - lo)) and its inverse-transpose mu^{-T} (for canonical velocity scaling
// v <- mu^{-T} * v).
struct CRescaleStep {
  // Upper-triangular mu = [[m00, m01, m02], [0, m11, m12], [0, 0, m22]]
  double m00 = 1.0, m11 = 1.0, m22 = 1.0;
  double m01 = 0.0, m02 = 0.0, m12 = 0.0;
  // Lower-triangular mu^{-T} = [[im00, 0, 0], [im10, im11, 0], [im20, im21, im22]]
  double im00 = 1.0, im11 = 1.0, im22 = 1.0;
  double im10 = 0.0, im20 = 0.0, im21 = 0.0;
  double press6_bar[6] = {};
  double press_iso_bar = 0.0;
  bool tilt_flipped = false;
};

inline CRescaleStep compute_crescale_step(
    GmdBox& cell,
    const double ke_tensor6_ev[6],   // sum_i kMvv2e * m_i * v_a * v_b: {xx, yy, zz, xy, xz, yz}
    const double virial6_ev[6],      // {xx, yy, zz, xy, xz, yz} in eV
    const gmd_stage_desc_t& stage,
    double temp_k,
    double dt_baro_fs,
    double tau_p_fs,
    double beta_t,
    std::mt19937_64& rng) {
  CRescaleStep out{};
  const double vol = cell.volume();
  const double conv = kEvAng3ToBar / vol;
  for (int c = 0; c < 6; ++c) {
    out.press6_bar[c] = (ke_tensor6_ev[c] + virial6_ev[c]) * conv;
  }
  out.press_iso_bar = (out.press6_bar[0] + out.press6_bar[1] + out.press6_bar[2]) / 3.0;

  double p_tgt[6] = {stage.press_bar, stage.press_bar, stage.press_bar, 0.0, 0.0, 0.0};
  if (stage.has_press_tensor != 0) {
    for (int c = 0; c < 6; ++c) p_tgt[c] = stage.press_target6_bar[c];
  }

  std::normal_distribution<double> norm(0.0, 1.0);
  const double kbt_bar_ang3 = kBoltzEv * temp_k * kEvAng3ToBar;
  const double c_drift = (beta_t * dt_baro_fs) / tau_p_fs;
  const double c_noise_base = (kbt_bar_ang3 * beta_t * dt_baro_fs) / (vol * tau_p_fs);

  const int32_t mode = stage.barostat_mode;
  double eps_xx = 0.0, eps_yy = 0.0, eps_zz = 0.0;
  double eps_xy = 0.0, eps_xz = 0.0, eps_yz = 0.0;

  if (mode == GMD_BARO_SEMIISOTROPIC) {
    const double p_xy_inst = 0.5 * (out.press6_bar[0] + out.press6_bar[1]);
    const double p_z_inst = out.press6_bar[2];
    const double p_z_tgt = p_tgt[2];
    double p_xy_tgt = 0.5 * (p_tgt[0] + p_tgt[1]);
    if (stage.surface_tension_bar_ang != 0.0) {
      // Total box surface tension gamma = L_z * (P_zz - P_xy) -> P_xy_ref = P_zz_ref - gamma / L_z
      p_xy_tgt = p_z_tgt - stage.surface_tension_bar_ang / cell.lz;
    }
    const double d_xy = (c_drift / 3.0) * (p_xy_inst - p_xy_tgt) +
                        std::sqrt((1.0 / 3.0) * c_noise_base) * norm(rng);
    const double d_z = (c_drift / 3.0) * (p_z_inst - p_z_tgt) +
                       std::sqrt((2.0 / 3.0) * c_noise_base) * norm(rng);
    if (cell.pbc[0] && cell.pbc[1]) {
      eps_xx = eps_yy = std::clamp(d_xy, -0.05, 0.05);
    }
    if (cell.pbc[2]) {
      eps_zz = std::clamp(d_z, -0.05, 0.05);
    }
  } else if (mode == GMD_BARO_ANISOTROPIC) {
    const double s_noise = std::sqrt((2.0 / 3.0) * c_noise_base);
    if (cell.pbc[0]) {
      eps_xx = std::clamp((c_drift / 3.0) * (out.press6_bar[0] - p_tgt[0]) + s_noise * norm(rng),
                          -0.05, 0.05);
    }
    if (cell.pbc[1]) {
      eps_yy = std::clamp((c_drift / 3.0) * (out.press6_bar[1] - p_tgt[1]) + s_noise * norm(rng),
                          -0.05, 0.05);
    }
    if (cell.pbc[2]) {
      eps_zz = std::clamp((c_drift / 3.0) * (out.press6_bar[2] - p_tgt[2]) + s_noise * norm(rng),
                          -0.05, 0.05);
    }
  } else if (mode == GMD_BARO_TRICLINIC) {
    const double s_noise = std::sqrt((2.0 / 3.0) * c_noise_base);
    if (cell.pbc[0]) {
      eps_xx = std::clamp((c_drift / 3.0) * (out.press6_bar[0] - p_tgt[0]) + s_noise * norm(rng),
                          -0.05, 0.05);
    }
    if (cell.pbc[1]) {
      eps_yy = std::clamp((c_drift / 3.0) * (out.press6_bar[1] - p_tgt[1]) + s_noise * norm(rng),
                          -0.05, 0.05);
    }
    if (cell.pbc[2]) {
      eps_zz = std::clamp((c_drift / 3.0) * (out.press6_bar[2] - p_tgt[2]) + s_noise * norm(rng),
                          -0.05, 0.05);
    }
    if (cell.pbc[0] && cell.pbc[1]) {
      eps_xy = std::clamp((c_drift / 3.0) * (out.press6_bar[3] - p_tgt[3]) + s_noise * norm(rng),
                          -0.05, 0.05);
    }
    if (cell.pbc[0] && cell.pbc[2]) {
      eps_xz = std::clamp((c_drift / 3.0) * (out.press6_bar[4] - p_tgt[4]) + s_noise * norm(rng),
                          -0.05, 0.05);
    }
    if (cell.pbc[1] && cell.pbc[2]) {
      eps_yz = std::clamp((c_drift / 3.0) * (out.press6_bar[5] - p_tgt[5]) + s_noise * norm(rng),
                          -0.05, 0.05);
    }
  } else {
    // GMD_BARO_ISOTROPIC (default)
    const double p0_iso = (p_tgt[0] + p_tgt[1] + p_tgt[2]) / 3.0;
    const double dlnv =
        c_drift * (out.press_iso_bar - p0_iso) + std::sqrt(2.0 * c_noise_base) * norm(rng);
    const double eps = std::clamp(dlnv / 3.0, -0.05, 0.05);
    eps_xx = cell.pbc[0] ? eps : 0.0;
    eps_yy = cell.pbc[1] ? eps : 0.0;
    eps_zz = cell.pbc[2] ? eps : 0.0;
  }

  out.m00 = std::exp(eps_xx);
  out.m11 = std::exp(eps_yy);
  out.m22 = std::exp(eps_zz);
  out.m01 = eps_xy;
  out.m02 = eps_xz;
  out.m12 = eps_yz;

  // Closed-form inverse of upper-triangular mu; transpose is lower-triangular mu^{-T}.
  const double i00 = 1.0 / out.m00;
  const double i11 = 1.0 / out.m11;
  const double i22 = 1.0 / out.m22;
  const double i01 = -out.m01 * i00 * i11;
  const double i12 = -out.m12 * i11 * i22;
  const double i02 = (out.m01 * out.m12 - out.m02 * out.m11) * i00 * i11 * i22;
  out.im00 = i00;
  out.im11 = i11;
  out.im22 = i22;
  out.im10 = i01;
  out.im20 = i02;
  out.im21 = i12;

  // Apply H <- mu * H preserving upper-triangular structure.
  const double old_lx = cell.lx, old_ly = cell.ly, old_lz = cell.lz;
  const double old_xy = cell.xy, old_xz = cell.xz, old_yz = cell.yz;
  cell.lx = out.m00 * old_lx;
  cell.xy = out.m00 * old_xy + out.m01 * old_ly;
  cell.xz = out.m00 * old_xz + out.m01 * old_yz + out.m02 * old_lz;
  cell.ly = out.m11 * old_ly;
  cell.yz = out.m11 * old_yz + out.m12 * old_lz;
  cell.lz = out.m22 * old_lz;

  // Hysteresis lattice tilt-flipping in triclinic mode prevents runaway cell shear
  // while leaving the infinite periodic crystal lattice strictly invariant.
  if (mode == GMD_BARO_TRICLINIC) {
    if (cell.pbc[1] && cell.pbc[2] && std::fabs(cell.yz) > 0.55 * cell.ly) {
      const double k = std::nearbyint(cell.yz / cell.ly);
      cell.yz -= k * cell.ly;
      cell.xz -= k * cell.xy;
      out.tilt_flipped = true;
    }
    if (cell.pbc[0] && cell.pbc[2] && std::fabs(cell.xz) > 0.55 * cell.lx) {
      const double k = std::nearbyint(cell.xz / cell.lx);
      cell.xz -= k * cell.lx;
      out.tilt_flipped = true;
    }
    if (cell.pbc[0] && cell.pbc[1] && std::fabs(cell.xy) > 0.55 * cell.lx) {
      const double k = std::nearbyint(cell.xy / cell.lx);
      cell.xy -= k * cell.lx;
      out.tilt_flipped = true;
    }
  }

  cell.refresh();
  return out;
}

// Exact upper bound on periodic image shift change ||(H - H_ref) * s||_2 over all
// |s_a| <= n_img_ref[a]. Combined with unscaled x_hold coordinates, a neighbor list
// built at H_ref with cutoff (rcut + skin) remains strictly valid as long as every
// atom satisfies ||x_i - x_hold_i|| <= 0.5 * (skin - delta_cell) and no new image
// layer is required by a shrunk box.
inline double compute_box_shift_delta(const GmdBox& cur,
                                      const GmdBox& ref,
                                      const int32_t n_img_ref[3]) {
  const double n0 = static_cast<double>(std::max<int32_t>(0, n_img_ref[0]));
  const double n1 = static_cast<double>(std::max<int32_t>(0, n_img_ref[1]));
  const double n2 = static_cast<double>(std::max<int32_t>(0, n_img_ref[2]));
  const double d0 = std::fabs(cur.lx - ref.lx);
  if (!cur.is_triclinic && !ref.is_triclinic) {
    // Exact orthorhombic Euclidean bound: max_{|s_a|<=n_a} ||(H - H_ref) s||_2.
    const double sx = n0 * d0;
    const double sy = n1 * std::fabs(cur.ly - ref.ly);
    const double sz = n2 * std::fabs(cur.lz - ref.lz);
    return std::sqrt(sx * sx + sy * sy + sz * sz);
  }
  const double d1x = cur.xy - ref.xy;
  const double d1y = cur.ly - ref.ly;
  const double d1 = std::sqrt(d1x * d1x + d1y * d1y);
  const double d2x = cur.xz - ref.xz;
  const double d2y = cur.yz - ref.yz;
  const double d2z = cur.lz - ref.lz;
  const double d2 = std::sqrt(d2x * d2x + d2y * d2y + d2z * d2z);
  return n0 * d0 + n1 * d1 + n2 * d2;
}

// Choose C-rescale barostat coupling stride: strictly honor explicit user `check_every > 0`,
// otherwise amortize up to `max(eff_check_every, 10)` steps while guaranteeing
// `dt_baro <= tau_p / 25` and ensuring short stages (`total_steps < 10`) still couple.
inline int64_t compute_crescale_baro_every(int64_t user_check_every,
                                           int64_t eff_check_every,
                                           double dt_fs,
                                           double tau_p_fs,
                                           int64_t total_steps = 0) {
  if (user_check_every > 0) return user_check_every;
  int64_t target = std::max<int64_t>(eff_check_every, 10);
  if (total_steps > 0 && total_steps < target) {
    target = std::max<int64_t>(1, total_steps);
  }
  if (dt_fs <= 0.0 || tau_p_fs <= 0.0) return target;
  const double ratio = tau_p_fs / (25.0 * dt_fs);
  if (!std::isfinite(ratio) || ratio >= static_cast<double>(target)) return target;
  const int64_t max_safe = std::max<int64_t>(1, static_cast<int64_t>(std::floor(ratio)));
  return std::min<int64_t>(target, max_safe);
}

// Host Bussi-Donadio-Parrinello (2007) CSVR canonical velocity rescaling factor.
// Shared across CPU engine, single-GPU engine, multi-GPU DD, and distributed MPI DD.
inline double bussi_csvr_alpha(double ke,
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

}  // namespace gmd

#undef GMD_HD

#endif  // GENERATIVEMD_GMD_CELL_HPP
