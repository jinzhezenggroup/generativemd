// SPDX-License-Identifier: GPL-3.0-or-later
// Universal Collective-Variable DAG & Composable Enhanced-Sampling Engine (`gmd_enhanced.hpp`).
//
// PLUMED-inspired general architecture executed natively inside `libgmd_core.so` (zero per-step
// Python dispatch overhead) across both CUDA GPU and Multi-Core OpenMP CPU engines:
//   - Primitive CVs:
//       * `GMD_CV_DISTANCE`:     Minimum-image pair distance r_ij [Angstrom]
//       * `GMD_CV_ANGLE`:        Bond angle theta_ijk [radian]
//       * `GMD_CV_DIHEDRAL`:     Periodic torsion phi_ijkl [radian]
//       * `GMD_CV_COORDINATION`: Smooth rational switching coordination number S_AB
//       * `GMD_CV_COM_DISTANCE`: Mass-weighted center-of-mass distance |R_A - R_B| [Angstrom]
//       * `GMD_CV_GYRATION`:     Mass-weighted radius of gyration R_g [Angstrom]
//       * `GMD_CV_RMSD`:         Coutsias-Seok-Dill quaternion optimal-rotation Kabsch RMSD [A]
//   - Algebraic Macro-CVs:
//       * Arbitrary linear reaction coordinates `Xi_m = offset + sum_p w_{m,p} * xi_p`
//         (e.g. antisymmetric proton transfer `r_DH - r_AH`)
//   - Composable Bias Algorithms (arbitrarily stackable: e.g. WT-MetaD + Confining Walls):
//       * `GMD_BIAS_HARMONIC`:   1D..ND Static Umbrella or Moving Steered-MD Restraint + Work W(t)
//       * `GMD_BIAS_WALLS`:      1D..ND Lower + Upper half-harmonic confining walls
//       * `GMD_BIAS_METAD`:      1D..ND Standard & Well-Tempered Metadynamics (Barducci et al. 2008)
//       * `GMD_BIAS_OPES`:       1D..ND On-the-fly Probability Enhanced Sampling (Invernizzi 2020)
//       * `GMD_BIAS_ABF`:        1D Adaptive Biasing Force with Jacobian metric correction
//       * `GMD_BIAS_GAMD`:       CV-free Gaussian Accelerated MD potential boost (Miao et al. 2015)

#ifndef GENERATIVEMD_GMD_ENHANCED_HPP
#define GENERATIVEMD_GMD_ENHANCED_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "generativemd/gmd_c_api.h"
#include "gmd_comm.hpp"
#include "gmd_kernels.cuh"

namespace gmd {

namespace enh_detail {

inline void host_mic_delta(double ax, double ay, double az,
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

inline double wrap_diff(double d, bool periodic, double period) {
  if (!periodic || period <= 0.0) return d;
  return d - period * std::nearbyint(d / period);
}

// Exact 4x4 symmetric Jacobi eigensolver returning dominant unit quaternion q[4] of F.
inline void max_eigvec_sym4x4(double a[4][4], double q_out[4]) {
  double v[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
  for (int sweep = 0; sweep < 18; ++sweep) {
    double max_off = 0.0;
    int p = 0, q = 1;
    for (int i = 0; i < 4; ++i) {
      for (int j = i + 1; j < 4; ++j) {
        if (std::fabs(a[i][j]) > max_off) {
          max_off = std::fabs(a[i][j]);
          p = i;
          q = j;
        }
      }
    }
    if (max_off < 1e-15) break;
    const double tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
    const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                  : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
    const double c = 1.0 / std::sqrt(1.0 + t * t);
    const double s = t * c;
    const double app = a[p][p], aqq = a[q][q], apq = a[p][q];
    a[p][p] = app - t * apq;
    a[q][q] = aqq + t * apq;
    a[p][q] = a[q][p] = 0.0;
    for (int r = 0; r < 4; ++r) {
      if (r != p && r != q) {
        const double arp = a[r][p], arq = a[r][q];
        a[r][p] = a[p][r] = c * arp - s * arq;
        a[r][q] = a[q][r] = s * arp + c * arq;
      }
      const double vrp = v[r][p], vrq = v[r][q];
      v[r][p] = c * vrp - s * vrq;
      v[r][q] = s * vrp + c * vrq;
    }
  }
  int best = 0;
  for (int i = 1; i < 4; ++i) {
    if (a[i][i] > a[best][best]) best = i;
  }
  double norm = 0.0;
  for (int r = 0; r < 4; ++r) {
    q_out[r] = v[r][best];
    norm += q_out[r] * q_out[r];
  }
  const double inv_n = 1.0 / std::sqrt(std::max(norm, 1e-30));
  for (int r = 0; r < 4; ++r) q_out[r] *= inv_n;
}

}  // namespace enh_detail

struct CvPrimitive {
  int32_t kind = GMD_CV_DISTANCE;
  std::vector<int32_t> group_a;
  std::vector<int32_t> group_b;
  double r0_ang = 2.5;
  int32_t nn = 6;
  int32_t mm = 12;
  std::vector<double> ref_centered;  // [3 * group_a.size()] centered reference coords for RMSD

  // Evaluate primitive value, accumulate `scale * d(xi)/dx` into `grad_3n`, and return analytical
  // Laplacian `lap = sum_i nabla_i^2 xi` when available (used by ABF Jacobian curvature).
  double evaluate(int32_t n_atoms,
                  const double* x,
                  const double* mass,
                  const double box[3],
                  const int32_t pbc[3],
                  double scale,
                  double* grad_3n,
                  double& out_laplacian) const {
    (void)n_atoms;
    out_laplacian = 0.0;

    if (kind == GMD_CV_DISTANCE) {
      const int32_t a0 = group_a[0], a1 = group_a[1];
      double dx, dy, dz;
      enh_detail::host_mic_delta(x[3 * a0 + 0], x[3 * a0 + 1], x[3 * a0 + 2],
                                 x[3 * a1 + 0], x[3 * a1 + 1], x[3 * a1 + 2],
                                 box, pbc, dx, dy, dz);
      const double r = std::sqrt(std::max(dx * dx + dy * dy + dz * dz, 1e-30));
      out_laplacian = 4.0 / r;  // nabla_0^2 r + nabla_1^2 r = 2/r + 2/r = 4/r
      if (grad_3n && scale != 0.0) {
        const double c = scale / r;
        grad_3n[3 * a0 + 0] -= c * dx;
        grad_3n[3 * a0 + 1] -= c * dy;
        grad_3n[3 * a0 + 2] -= c * dz;
        grad_3n[3 * a1 + 0] += c * dx;
        grad_3n[3 * a1 + 1] += c * dy;
        grad_3n[3 * a1 + 2] += c * dz;
      }
      return r;
    }

    if (kind == GMD_CV_ANGLE) {
      const int32_t a0 = group_a[0], a1 = group_a[1], a2 = group_a[2];
      double ux, uy, uz, wx, wy, wz;
      enh_detail::host_mic_delta(x[3 * a1 + 0], x[3 * a1 + 1], x[3 * a1 + 2],
                                 x[3 * a0 + 0], x[3 * a0 + 1], x[3 * a0 + 2],
                                 box, pbc, ux, uy, uz);
      enh_detail::host_mic_delta(x[3 * a1 + 0], x[3 * a1 + 1], x[3 * a1 + 2],
                                 x[3 * a2 + 0], x[3 * a2 + 1], x[3 * a2 + 2],
                                 box, pbc, wx, wy, wz);
      const double iru = 1.0 / std::sqrt(std::max(ux * ux + uy * uy + uz * uz, 1e-30));
      const double irw = 1.0 / std::sqrt(std::max(wx * wx + wy * wy + wz * wz, 1e-30));
      const double c = std::clamp((ux * wx + uy * wy + uz * wz) * iru * irw, -1.0, 1.0);
      const double theta = std::acos(c);
      const double sin_t = std::max(std::sqrt(std::max(0.0, 1.0 - c * c)), 1e-12);
      // d(theta)/dx0 = -1/sin(t) * iru * (w*irw - c*u*iru)
      if (grad_3n && scale != 0.0) {
        const double pre = -scale / sin_t;
        const double g0x = pre * iru * (wx * irw - c * ux * iru);
        const double g0y = pre * iru * (wy * irw - c * uy * iru);
        const double g0z = pre * iru * (wz * irw - c * uz * iru);
        const double g2x = pre * irw * (ux * iru - c * wx * irw);
        const double g2y = pre * irw * (uy * iru - c * wy * irw);
        const double g2z = pre * irw * (uz * iru - c * wz * irw);
        grad_3n[3 * a0 + 0] += g0x;
        grad_3n[3 * a0 + 1] += g0y;
        grad_3n[3 * a0 + 2] += g0z;
        grad_3n[3 * a2 + 0] += g2x;
        grad_3n[3 * a2 + 1] += g2y;
        grad_3n[3 * a2 + 2] += g2z;
        grad_3n[3 * a1 + 0] -= (g0x + g2x);
        grad_3n[3 * a1 + 1] -= (g0y + g2y);
        grad_3n[3 * a1 + 2] -= (g0z + g2z);
      }
      return theta;
    }

    if (kind == GMD_CV_DIHEDRAL) {
      const int32_t a0 = group_a[0], a1 = group_a[1], a2 = group_a[2], a3 = group_a[3];
      double b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
      enh_detail::host_mic_delta(x[3 * a0 + 0], x[3 * a0 + 1], x[3 * a0 + 2],
                                 x[3 * a1 + 0], x[3 * a1 + 1], x[3 * a1 + 2],
                                 box, pbc, b1x, b1y, b1z);
      enh_detail::host_mic_delta(x[3 * a1 + 0], x[3 * a1 + 1], x[3 * a1 + 2],
                                 x[3 * a2 + 0], x[3 * a2 + 1], x[3 * a2 + 2],
                                 box, pbc, b2x, b2y, b2z);
      enh_detail::host_mic_delta(x[3 * a2 + 0], x[3 * a2 + 1], x[3 * a2 + 2],
                                 x[3 * a3 + 0], x[3 * a3 + 1], x[3 * a3 + 2],
                                 box, pbc, b3x, b3y, b3z);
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
      if (grad_3n && scale != 0.0) {
        const double sm = -b2_n / m_sq, sn = b2_n / n_sq;
        const double gix = sm * mx, giy = sm * my, giz = sm * mz;
        const double glx = sn * nx, gly = sn * ny, glz = sn * nz;
        const double c12 = (b1x * b2x + b1y * b2y + b1z * b2z) / b2_sq;
        const double c32 = (b3x * b2x + b3y * b2y + b3z * b2z) / b2_sq;
        const double gjx = -(1.0 + c12) * gix + c32 * glx;
        const double gjy = -(1.0 + c12) * giy + c32 * gly;
        const double gjz = -(1.0 + c12) * giz + c32 * glz;
        const double gkx = -(gix + gjx + glx);
        const double gky = -(giy + gjy + gly);
        const double gkz = -(giz + gjz + glz);
        grad_3n[3 * a0 + 0] += scale * gix;
        grad_3n[3 * a0 + 1] += scale * giy;
        grad_3n[3 * a0 + 2] += scale * giz;
        grad_3n[3 * a1 + 0] += scale * gjx;
        grad_3n[3 * a1 + 1] += scale * gjy;
        grad_3n[3 * a1 + 2] += scale * gjz;
        grad_3n[3 * a2 + 0] += scale * gkx;
        grad_3n[3 * a2 + 1] += scale * gky;
        grad_3n[3 * a2 + 2] += scale * gkz;
        grad_3n[3 * a3 + 0] += scale * glx;
        grad_3n[3 * a3 + 1] += scale * gly;
        grad_3n[3 * a3 + 2] += scale * glz;
      }
      return phi;
    }

    if (kind == GMD_CV_COORDINATION) {
      double cn_sum = 0.0;
      const double inv_r0 = 1.0 / std::max(r0_ang, 1e-6);
      const int n_exp = std::max(1, nn);
      const int m_exp = std::max(n_exp + 1, mm);
      for (int32_t ia : group_a) {
        for (int32_t jb : group_b) {
          if (ia == jb) continue;
          double dx, dy, dz;
          enh_detail::host_mic_delta(x[3 * ia + 0], x[3 * ia + 1], x[3 * ia + 2],
                                     x[3 * jb + 0], x[3 * jb + 1], x[3 * jb + 2],
                                     box, pbc, dx, dy, dz);
          const double r = std::sqrt(std::max(dx * dx + dy * dy + dz * dz, 1e-30));
          const double u = r * inv_r0;
          double s_val = 0.0, ds_dr = 0.0;
          if (std::fabs(u - 1.0) < 1e-5) {
            // Removable L'Hopital singularity at r == r0: s(1) = n/m, s'(1) = -n*(m-n)/(2*m*r0)
            const double nd = static_cast<double>(n_exp), md = static_cast<double>(m_exp);
            const double du = u - 1.0;
            s_val = (nd / md) * (1.0 - 0.5 * (md - nd) * du);
            ds_dr = -(nd * (md - nd) / (2.0 * md)) * inv_r0;
          } else {
            const double un = std::pow(u, n_exp);
            const double um = std::pow(u, m_exp);
            const double num = 1.0 - un;
            const double den = 1.0 - um;
            s_val = num / den;
            const double dnum_du = -static_cast<double>(n_exp) * std::pow(u, n_exp - 1);
            const double dden_du = -static_cast<double>(m_exp) * std::pow(u, m_exp - 1);
            ds_dr = ((dnum_du * den - num * dden_du) / (den * den)) * inv_r0;
          }
          cn_sum += s_val;
          if (grad_3n && scale != 0.0) {
            const double c = scale * ds_dr / r;
            grad_3n[3 * ia + 0] -= c * dx;
            grad_3n[3 * ia + 1] -= c * dy;
            grad_3n[3 * ia + 2] -= c * dz;
            grad_3n[3 * jb + 0] += c * dx;
            grad_3n[3 * jb + 1] += c * dy;
            grad_3n[3 * jb + 2] += c * dz;
          }
        }
      }
      return cn_sum;
    }

    if (kind == GMD_CV_COM_DISTANCE) {
      double ca[3] = {}, cb[3] = {}, ma = 0.0, mb = 0.0;
      for (int32_t ia : group_a) {
        const double m = std::max(mass[ia], 1e-12);
        ma += m;
        ca[0] += m * x[3 * ia + 0];
        ca[1] += m * x[3 * ia + 1];
        ca[2] += m * x[3 * ia + 2];
      }
      for (int32_t jb : group_b) {
        const double m = std::max(mass[jb], 1e-12);
        mb += m;
        cb[0] += m * x[3 * jb + 0];
        cb[1] += m * x[3 * jb + 1];
        cb[2] += m * x[3 * jb + 2];
      }
      for (int a = 0; a < 3; ++a) {
        ca[a] /= ma;
        cb[a] /= mb;
      }
      double dx, dy, dz;
      enh_detail::host_mic_delta(ca[0], ca[1], ca[2], cb[0], cb[1], cb[2], box, pbc, dx, dy, dz);
      const double r = std::sqrt(std::max(dx * dx + dy * dy + dz * dz, 1e-30));
      if (grad_3n && scale != 0.0) {
        for (int32_t ia : group_a) {
          const double w = (std::max(mass[ia], 1e-12) / ma) * (scale / r);
          grad_3n[3 * ia + 0] -= w * dx;
          grad_3n[3 * ia + 1] -= w * dy;
          grad_3n[3 * ia + 2] -= w * dz;
        }
        for (int32_t jb : group_b) {
          const double w = (std::max(mass[jb], 1e-12) / mb) * (scale / r);
          grad_3n[3 * jb + 0] += w * dx;
          grad_3n[3 * jb + 1] += w * dy;
          grad_3n[3 * jb + 2] += w * dz;
        }
      }
      return r;
    }

    if (kind == GMD_CV_GYRATION) {
      double com[3] = {}, mtot = 0.0;
      for (int32_t ia : group_a) {
        const double m = std::max(mass[ia], 1e-12);
        mtot += m;
        com[0] += m * x[3 * ia + 0];
        com[1] += m * x[3 * ia + 1];
        com[2] += m * x[3 * ia + 2];
      }
      for (int a = 0; a < 3; ++a) com[a] /= mtot;
      double rg2 = 0.0;
      for (int32_t ia : group_a) {
        const double m = std::max(mass[ia], 1e-12);
        const double dx = x[3 * ia + 0] - com[0];
        const double dy = x[3 * ia + 1] - com[1];
        const double dz = x[3 * ia + 2] - com[2];
        rg2 += m * (dx * dx + dy * dy + dz * dz);
      }
      rg2 /= mtot;
      const double rg = std::sqrt(std::max(rg2, 1e-30));
      if (grad_3n && scale != 0.0) {
        for (int32_t ia : group_a) {
          const double c = scale * std::max(mass[ia], 1e-12) / (mtot * rg);
          grad_3n[3 * ia + 0] += c * (x[3 * ia + 0] - com[0]);
          grad_3n[3 * ia + 1] += c * (x[3 * ia + 1] - com[1]);
          grad_3n[3 * ia + 2] += c * (x[3 * ia + 2] - com[2]);
        }
      }
      return rg;
    }

    if (kind == GMD_CV_RMSD) {
      const size_t M = group_a.size();
      if (M == 0) return 0.0;
      std::vector<double> xc(3 * M);
      double cx = 0.0, cy = 0.0, cz = 0.0;
      for (size_t k = 0; k < M; ++k) {
        const int32_t ia = group_a[k];
        cx += x[3 * ia + 0];
        cy += x[3 * ia + 1];
        cz += x[3 * ia + 2];
      }
      cx /= static_cast<double>(M);
      cy /= static_cast<double>(M);
      cz /= static_cast<double>(M);

      double R[3][3] = {};
      for (size_t k = 0; k < M; ++k) {
        const int32_t ia = group_a[k];
        xc[3 * k + 0] = x[3 * ia + 0] - cx;
        xc[3 * k + 1] = x[3 * ia + 1] - cy;
        xc[3 * k + 2] = x[3 * ia + 2] - cz;
        for (int a = 0; a < 3; ++a) {
          for (int b = 0; b < 3; ++b) {
            R[a][b] += xc[3 * k + a] * ref_centered[3 * k + b];
          }
        }
      }

      // Coutsias-Seok-Dill 4x4 quaternion alignment matrix F
      double F[4][4] = {
          {R[0][0] + R[1][1] + R[2][2], R[1][2] - R[2][1], R[2][0] - R[0][2], R[0][1] - R[1][0]},
          {R[1][2] - R[2][1], R[0][0] - R[1][1] - R[2][2], R[0][1] + R[1][0], R[0][2] + R[2][0]},
          {R[2][0] - R[0][2], R[0][1] + R[1][0], -R[0][0] + R[1][1] - R[2][2], R[1][2] + R[2][1]},
          {R[0][1] - R[1][0], R[0][2] + R[2][0], R[1][2] + R[2][1], -R[0][0] - R[1][1] + R[2][2]},
      };
      double q[4] = {1.0, 0.0, 0.0, 0.0};
      enh_detail::max_eigvec_sym4x4(F, q);
      const double q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
      const double U[3][3] = {
          {q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2.0 * (q1 * q2 - q0 * q3),
           2.0 * (q1 * q3 + q0 * q2)},
          {2.0 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3,
           2.0 * (q2 * q3 - q0 * q1)},
          {2.0 * (q1 * q3 - q0 * q2), 2.0 * (q2 * q3 + q0 * q1),
           q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3},
      };

      double sq_sum = 0.0;
      std::vector<double> diff(3 * M);
      for (size_t k = 0; k < M; ++k) {
        const double ry0 = ref_centered[3 * k + 0], ry1 = ref_centered[3 * k + 1],
                     ry2 = ref_centered[3 * k + 2];
        const double uy0 = U[0][0] * ry0 + U[0][1] * ry1 + U[0][2] * ry2;
        const double uy1 = U[1][0] * ry0 + U[1][1] * ry1 + U[1][2] * ry2;
        const double uy2 = U[2][0] * ry0 + U[2][1] * ry1 + U[2][2] * ry2;
        diff[3 * k + 0] = xc[3 * k + 0] - uy0;
        diff[3 * k + 1] = xc[3 * k + 1] - uy1;
        diff[3 * k + 2] = xc[3 * k + 2] - uy2;
        sq_sum += diff[3 * k + 0] * diff[3 * k + 0] + diff[3 * k + 1] * diff[3 * k + 1] +
                  diff[3 * k + 2] * diff[3 * k + 2];
      }
      const double rmsd = std::sqrt(std::max(sq_sum / static_cast<double>(M), 1e-28));
      if (grad_3n && scale != 0.0 && rmsd > 1e-13) {
        const double pre = scale / (static_cast<double>(M) * rmsd);
        for (size_t k = 0; k < M; ++k) {
          const int32_t ia = group_a[k];
          grad_3n[3 * ia + 0] += pre * diff[3 * k + 0];
          grad_3n[3 * ia + 1] += pre * diff[3 * k + 1];
          grad_3n[3 * ia + 2] += pre * diff[3 * k + 2];
        }
      }
      return rmsd;
    }

    return 0.0;
  }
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

  // MetaD / WT-MetaD / OPES kernel list
  std::vector<double> sigma;
  double height_ev = 0.01;
  double bias_factor = 10.0;
  double barrier_ev = 0.50;
  int64_t pace_steps = 100;
  std::vector<double> kernel_centers;  // [n_kernels * D]
  std::vector<double> kernel_heights;  // [n_kernels] (heights for MetaD, weights w_k for OPES)
  double opes_sum_weights = 0.0;
  double opes_zed = 1.0;

  // ABF 1D accumulator (+ pending local delta for Multi-Walker periodic synchronization)
  double grid_min = 0.0;
  double grid_max = 5.0;
  int32_t grid_bins = 50;
  int32_t full_samples = 100;
  std::vector<int64_t> abf_counts;
  std::vector<double> abf_force_sum;
  std::vector<int64_t> abf_pending_counts;
  std::vector<double> abf_pending_force_sum;

  // GaMD potential-boost statistics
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
  std::vector<std::vector<double>> cv_grads;  // [n_macro_cvs][3 * n_atoms]
  std::vector<double> total_bias_f_3n;
  double cumulative_work_ev = 0.0;

  void init(int32_t n_at, double temp_k, const gmd_enhanced_desc_t& desc) {
    n_atoms = n_at;
    kbt_ev = std::max(kBoltzEv * std::max(temp_k, 1.0), 1e-8);

    std::vector<uint8_t> touched(n_atoms, 0);
    prims.resize(desc.n_primitives);
    for (int32_t p = 0; p < desc.n_primitives; ++p) {
      const auto& src = desc.primitives[p];
      auto& dst = prims[p];
      dst.kind = src.kind;
      dst.r0_ang = (src.r0_ang > 0.0) ? src.r0_ang : 2.5;
      dst.nn = (src.nn_power > 0) ? src.nn_power : 6;
      dst.mm = (src.mm_power > 0) ? src.mm_power : 12;
      if (src.n_group_a > 0 && src.group_a) {
        dst.group_a.assign(src.group_a, src.group_a + src.n_group_a);
        for (int32_t idx : dst.group_a) {
          if (idx < 0 || idx >= n_atoms) throw std::runtime_error("CV group_a atom index out of range");
          touched[idx] = 1;
        }
      }
      if (src.n_group_b > 0 && src.group_b) {
        dst.group_b.assign(src.group_b, src.group_b + src.n_group_b);
        for (int32_t idx : dst.group_b) {
          if (idx < 0 || idx >= n_atoms) throw std::runtime_error("CV group_b atom index out of range");
          touched[idx] = 1;
        }
      }
      if (dst.kind == GMD_CV_RMSD) {
        if (!src.ref_positions || dst.group_a.empty()) {
          throw std::runtime_error("GMD_CV_RMSD requires non-null ref_positions");
        }
        const size_t M = dst.group_a.size();
        dst.ref_centered.assign(src.ref_positions, src.ref_positions + 3 * M);
        double cx = 0.0, cy = 0.0, cz = 0.0;
        for (size_t k = 0; k < M; ++k) {
          cx += dst.ref_centered[3 * k + 0];
          cy += dst.ref_centered[3 * k + 1];
          cz += dst.ref_centered[3 * k + 2];
        }
        cx /= static_cast<double>(M);
        cy /= static_cast<double>(M);
        cz /= static_cast<double>(M);
        for (size_t k = 0; k < M; ++k) {
          dst.ref_centered[3 * k + 0] -= cx;
          dst.ref_centered[3 * k + 1] -= cy;
          dst.ref_centered[3 * k + 2] -= cz;
        }
      }
    }

    active_atoms.clear();
    for (int32_t i = 0; i < n_atoms; ++i) {
      if (touched[i]) active_atoms.push_back(i);
    }

    macro_cvs.resize(desc.n_macro_cvs);
    for (int32_t m = 0; m < desc.n_macro_cvs; ++m) {
      const auto& src = desc.macro_cvs[m];
      auto& dst = macro_cvs[m];
      dst.prim_indices.assign(src.prim_indices, src.prim_indices + src.n_terms);
      dst.weights.assign(src.weights, src.weights + src.n_terms);
      dst.offset = src.offset;
      dst.is_periodic = (src.is_periodic != 0);
      dst.period = (src.period > 0.0) ? src.period : (2.0 * kPi);
    }

    biases.resize(desc.n_biases);
    for (int32_t b = 0; b < desc.n_biases; ++b) {
      const auto& src = desc.biases[b];
      auto& dst = biases[b];
      dst.kind = src.kind;
      const int32_t D = src.n_cvs;
      if (D > 0 && src.cv_indices) dst.cv_indices.assign(src.cv_indices, src.cv_indices + D);
      if (D > 0 && src.k_spring) dst.k_spring.assign(src.k_spring, src.k_spring + D);
      if (D > 0 && src.target_start) dst.target_start.assign(src.target_start, src.target_start + D);
      if (D > 0 && src.target_end) dst.target_end.assign(src.target_end, src.target_end + D);
      if (D > 0 && src.lower_wall) dst.lower_wall.assign(src.lower_wall, src.lower_wall + D);
      if (D > 0 && src.upper_wall) dst.upper_wall.assign(src.upper_wall, src.upper_wall + D);
      if (D > 0 && src.sigma) dst.sigma.assign(src.sigma, src.sigma + D);
      dst.height_ev = src.height_ev;
      dst.bias_factor = src.bias_factor;
      dst.barrier_ev = (src.barrier_ev > 0.0) ? src.barrier_ev : (10.0 * kbt_ev);
      dst.pace_steps = std::max<int64_t>(1, src.pace_steps > 0 ? src.pace_steps : 100);
      dst.grid_min = src.grid_min;
      dst.grid_max = src.grid_max;
      dst.grid_bins = std::max<int32_t>(4, src.grid_bins > 0 ? src.grid_bins : 50);
      dst.full_samples = std::max<int32_t>(1, src.full_samples > 0 ? src.full_samples : 100);
      if (dst.kind == GMD_BIAS_ABF) {
        has_abf = true;
        dst.abf_counts.assign(dst.grid_bins, 0);
        dst.abf_force_sum.assign(dst.grid_bins, 0.0);
        dst.abf_pending_counts.assign(dst.grid_bins, 0);
        dst.abf_pending_force_sum.assign(dst.grid_bins, 0.0);
      }
      if (dst.kind == GMD_BIAS_GAMD) {
        need_potential_energy_every_step = true;
        dst.sigma0_ev = (src.sigma0_ev > 0.0) ? src.sigma0_ev : (6.0 * kbt_ev);
        dst.search_steps = std::max<int64_t>(10, src.search_steps);
      }
    }

    prim_vals.assign(prims.size(), 0.0);
    prim_laps.assign(prims.size(), 0.0);
    cv_vals.assign(macro_cvs.size(), 0.0);
    cv_grads.assign(macro_cvs.size(), std::vector<double>(static_cast<size_t>(n_atoms) * 3, 0.0));
    total_bias_f_3n.assign(static_cast<size_t>(n_atoms) * 3, 0.0);
  }

  // Evaluate CVs and biases at current step; outputs total bias energy `out_v_bias_ev`,
  // global force multiplier `out_force_scale` (for GaMD), and sparse bias forces `total_bias_f_3n`.
  void evaluate_step(int64_t step,
                     bool in_prod,
                     int64_t prod_step,
                     int64_t total_prod_steps,
                     double sys_pe_ev,
                     const double* x,
                     const double* sys_f,
                     const double* mass,
                     const double box[3],
                     const int32_t pbc[3],
                     double& out_v_bias_ev,
                     double& out_force_scale) {
    out_v_bias_ev = 0.0;
    out_force_scale = 1.0;
    for (int32_t ia : active_atoms) {
      total_bias_f_3n[3 * ia + 0] = 0.0;
      total_bias_f_3n[3 * ia + 1] = 0.0;
      total_bias_f_3n[3 * ia + 2] = 0.0;
    }

    // 1. Evaluate Macro-CVs and their sparse atomic gradients d(Xi_m)/dx
    for (size_t m = 0; m < macro_cvs.size(); ++m) {
      auto& gvec = cv_grads[m];
      for (int32_t ia : active_atoms) {
        gvec[3 * ia + 0] = 0.0;
        gvec[3 * ia + 1] = 0.0;
        gvec[3 * ia + 2] = 0.0;
      }
      double val = macro_cvs[m].offset;
      for (size_t t = 0; t < macro_cvs[m].prim_indices.size(); ++t) {
        const int32_t pid = macro_cvs[m].prim_indices[t];
        const double w = macro_cvs[m].weights[t];
        double lap = 0.0;
        const double pv = prims[pid].evaluate(n_atoms, x, mass, box, pbc, w, gvec.data(), lap);
        prim_vals[pid] = pv;
        prim_laps[pid] = lap;
        val += w * pv;
      }
      cv_vals[m] = val;
    }

    // 2. Evaluate all active Bias instances and accumulate chain-rule forces -dV/dXi * grad(Xi)
    for (auto& b : biases) {
      const size_t D = b.cv_indices.size();

      if (b.kind == GMD_BIAS_HARMONIC) {
        const double frac =
            (in_prod && total_prod_steps > 0)
                ? (static_cast<double>(prod_step) / static_cast<double>(total_prod_steps))
                : 0.0;
        const double d_frac =
            (in_prod && total_prod_steps > 0) ? (1.0 / static_cast<double>(total_prod_steps)) : 0.0;
        for (size_t d = 0; d < D; ++d) {
          const int32_t cid = b.cv_indices[d];
          const auto& mc = macro_cvs[cid];
          const double tgt = b.target_start[d] + frac * (b.target_end[d] - b.target_start[d]);
          const double d_tgt = d_frac * (b.target_end[d] - b.target_start[d]);
          const double dxi = enh_detail::wrap_diff(cv_vals[cid] - tgt, mc.is_periodic, mc.period);
          const double k = b.k_spring[d];
          out_v_bias_ev += 0.5 * k * dxi * dxi;
          const double dv_dxi = k * dxi;
          cumulative_work_ev -= dv_dxi * d_tgt;
          const auto& gvec = cv_grads[cid];
          for (int32_t ia : active_atoms) {
            total_bias_f_3n[3 * ia + 0] -= dv_dxi * gvec[3 * ia + 0];
            total_bias_f_3n[3 * ia + 1] -= dv_dxi * gvec[3 * ia + 1];
            total_bias_f_3n[3 * ia + 2] -= dv_dxi * gvec[3 * ia + 2];
          }
        }
      } else if (b.kind == GMD_BIAS_WALLS) {
        for (size_t d = 0; d < D; ++d) {
          const int32_t cid = b.cv_indices[d];
          const double xi = cv_vals[cid];
          const double k = b.k_spring[d];
          double dv_dxi = 0.0;
          if (!b.lower_wall.empty() && xi < b.lower_wall[d]) {
            const double diff = xi - b.lower_wall[d];
            out_v_bias_ev += 0.5 * k * diff * diff;
            dv_dxi += k * diff;
          }
          if (!b.upper_wall.empty() && xi > b.upper_wall[d]) {
            const double diff = xi - b.upper_wall[d];
            out_v_bias_ev += 0.5 * k * diff * diff;
            dv_dxi += k * diff;
          }
          if (dv_dxi != 0.0) {
            const auto& gvec = cv_grads[cid];
            for (int32_t ia : active_atoms) {
              total_bias_f_3n[3 * ia + 0] -= dv_dxi * gvec[3 * ia + 0];
              total_bias_f_3n[3 * ia + 1] -= dv_dxi * gvec[3 * ia + 1];
              total_bias_f_3n[3 * ia + 2] -= dv_dxi * gvec[3 * ia + 2];
            }
          }
        }
      } else if (b.kind == GMD_BIAS_METAD) {
        const size_t n_hills = b.kernel_heights.size();
        double v_meta = 0.0;
        std::vector<double> dv_dxi(D, 0.0);
        for (size_t h = 0; h < n_hills; ++h) {
          double arg = 0.0;
          double d_vec[8] = {};
          for (size_t d = 0; d < D; ++d) {
            const int32_t cid = b.cv_indices[d];
            const auto& mc = macro_cvs[cid];
            const double diff = enh_detail::wrap_diff(
                cv_vals[cid] - b.kernel_centers[h * D + d], mc.is_periodic, mc.period);
            const double inv_s = 1.0 / b.sigma[d];
            if (d < 8) d_vec[d] = diff * inv_s * inv_s;
            arg += 0.5 * (diff * inv_s) * (diff * inv_s);
          }
          if (arg < 32.0) {
            const double g_val = b.kernel_heights[h] * std::exp(-arg);
            v_meta += g_val;
            for (size_t d = 0; d < D; ++d) {
              const int32_t cid = b.cv_indices[d];
              const auto& mc = macro_cvs[cid];
              const double diff =
                  (d < 8) ? d_vec[d]
                          : (enh_detail::wrap_diff(cv_vals[cid] - b.kernel_centers[h * D + d],
                                                   mc.is_periodic, mc.period) /
                             (b.sigma[d] * b.sigma[d]));
              dv_dxi[d] -= g_val * diff;
            }
          }
        }

        // Deposit new Gaussian hill(s) on `pace_steps` during production (supports Multi-Walker!)
        if (in_prod && prod_step > 0 && (prod_step % b.pace_steps == 0)) {
          double h_now = b.height_ev;
          if (b.bias_factor > 1.0) {
            const double kbt_dt = kbt_ev * (b.bias_factor - 1.0);
            h_now *= std::exp(-v_meta / kbt_dt);
          }
          if (walker_comm && walker_comm->size() > 1) {
            const int32_t W = walker_comm->size();
            std::vector<double> my_pkt(D + 1);
            for (size_t d = 0; d < D; ++d) my_pkt[d] = cv_vals[b.cv_indices[d]];
            my_pkt[D] = h_now;
            std::vector<double> all_pkts(static_cast<size_t>(W) * (D + 1));
            walker_comm->allgather_raw(my_pkt.data(), (D + 1) * sizeof(double), all_pkts.data());
            for (int32_t w = 0; w < W; ++w) {
              const double* p = all_pkts.data() + static_cast<size_t>(w) * (D + 1);
              for (size_t d = 0; d < D; ++d) b.kernel_centers.push_back(p[d]);
              b.kernel_heights.push_back(p[D]);
              if (w == walker_comm->rank()) v_meta += p[D];
            }
          } else {
            for (size_t d = 0; d < D; ++d) {
              b.kernel_centers.push_back(cv_vals[b.cv_indices[d]]);
            }
            b.kernel_heights.push_back(h_now);
            v_meta += h_now;
          }
        }

        out_v_bias_ev += v_meta;
        for (size_t d = 0; d < D; ++d) {
          const int32_t cid = b.cv_indices[d];
          const auto& gvec = cv_grads[cid];
          for (int32_t ia : active_atoms) {
            total_bias_f_3n[3 * ia + 0] -= dv_dxi[d] * gvec[3 * ia + 0];
            total_bias_f_3n[3 * ia + 1] -= dv_dxi[d] * gvec[3 * ia + 1];
            total_bias_f_3n[3 * ia + 2] -= dv_dxi[d] * gvec[3 * ia + 2];
          }
        }
      } else if (b.kind == GMD_BIAS_OPES) {
        // Invernizzi & Parrinello (2020) On-the-fly Probability Enhanced Sampling:
        //   V(s) = (1 - 1/gamma) * k_B * T * ln( P(s) / Z + eps )
        const double gamma =
            (b.bias_factor > 1.0) ? b.bias_factor : std::max(2.0, b.barrier_ev / kbt_ev);
        const double pref = (1.0 - 1.0 / gamma) * kbt_ev;
        const double eps_reg = std::exp(-b.barrier_ev / std::max(pref, 1e-8));

        double norm_g = 1.0;
        for (size_t d = 0; d < D; ++d) {
          norm_g *= 1.0 / (std::sqrt(2.0 * kPi) * b.sigma[d]);
        }

        const size_t n_ker = b.kernel_heights.size();
        double v_opes = 0.0;
        std::vector<double> dv_dxi(D, 0.0);

        if (n_ker > 0 && b.opes_sum_weights > 0.0) {
          double p_sum = 0.0;
          std::vector<double> dp_dxi(D, 0.0);
          for (size_t h = 0; h < n_ker; ++h) {
            double arg = 0.0;
            for (size_t d = 0; d < D; ++d) {
              const int32_t cid = b.cv_indices[d];
              const auto& mc = macro_cvs[cid];
              const double diff = enh_detail::wrap_diff(
                  cv_vals[cid] - b.kernel_centers[h * D + d], mc.is_periodic, mc.period);
              arg += 0.5 * (diff / b.sigma[d]) * (diff / b.sigma[d]);
            }
            if (arg < 32.0) {
              const double g = b.kernel_heights[h] * norm_g * std::exp(-arg);
              p_sum += g;
              for (size_t d = 0; d < D; ++d) {
                const int32_t cid = b.cv_indices[d];
                const auto& mc = macro_cvs[cid];
                const double diff = enh_detail::wrap_diff(
                    cv_vals[cid] - b.kernel_centers[h * D + d], mc.is_periodic, mc.period);
                dp_dxi[d] -= g * diff / (b.sigma[d] * b.sigma[d]);
              }
            }
          }
          const double inv_w_z = 1.0 / (b.opes_sum_weights * std::max(b.opes_zed, 1e-12));
          const double prob_over_z = p_sum * inv_w_z;
          const double denom = prob_over_z + eps_reg;
          v_opes = pref * std::log(std::max(denom, 1e-300));
          for (size_t d = 0; d < D; ++d) {
            dv_dxi[d] = pref * (dp_dxi[d] * inv_w_z) / denom;
          }
        }

        if (in_prod && prod_step > 0 && (prod_step % b.pace_steps == 0)) {
          const double w_k = std::exp(std::min(v_opes / kbt_ev, 50.0));
          if (walker_comm && walker_comm->size() > 1) {
            const int32_t W = walker_comm->size();
            std::vector<double> my_pkt(D + 1);
            for (size_t d = 0; d < D; ++d) my_pkt[d] = cv_vals[b.cv_indices[d]];
            my_pkt[D] = w_k;
            std::vector<double> all_pkts(static_cast<size_t>(W) * (D + 1));
            walker_comm->allgather_raw(my_pkt.data(), (D + 1) * sizeof(double), all_pkts.data());
            for (int32_t w = 0; w < W; ++w) {
              const double* p = all_pkts.data() + static_cast<size_t>(w) * (D + 1);
              for (size_t d = 0; d < D; ++d) b.kernel_centers.push_back(p[d]);
              b.kernel_heights.push_back(p[D]);
              b.opes_sum_weights += p[D];
            }
          } else {
            for (size_t d = 0; d < D; ++d) {
              b.kernel_centers.push_back(cv_vals[b.cv_indices[d]]);
            }
            b.kernel_heights.push_back(w_k);
            b.opes_sum_weights += w_k;
          }
          // Update normalization Z_n = (1 / N_ker) * sum_{m=1..N_ker} P_n(s_m)
          const size_t nk_now = b.kernel_heights.size();
          double z_acc = 0.0;
          for (size_t m = 0; m < nk_now; ++m) {
            double pm = 0.0;
            for (size_t h = 0; h < nk_now; ++h) {
              double arg = 0.0;
              for (size_t d = 0; d < D; ++d) {
                const int32_t cid = b.cv_indices[d];
                const auto& mc = macro_cvs[cid];
                const double diff = enh_detail::wrap_diff(
                    b.kernel_centers[m * D + d] - b.kernel_centers[h * D + d],
                    mc.is_periodic, mc.period);
                arg += 0.5 * (diff / b.sigma[d]) * (diff / b.sigma[d]);
              }
              if (arg < 32.0) pm += b.kernel_heights[h] * norm_g * std::exp(-arg);
            }
            z_acc += pm / b.opes_sum_weights;
          }
          b.opes_zed = std::max(z_acc / static_cast<double>(nk_now), 1e-12);
        }

        out_v_bias_ev += v_opes;
        for (size_t d = 0; d < D; ++d) {
          const int32_t cid = b.cv_indices[d];
          const auto& gvec = cv_grads[cid];
          for (int32_t ia : active_atoms) {
            total_bias_f_3n[3 * ia + 0] -= dv_dxi[d] * gvec[3 * ia + 0];
            total_bias_f_3n[3 * ia + 1] -= dv_dxi[d] * gvec[3 * ia + 1];
            total_bias_f_3n[3 * ia + 2] -= dv_dxi[d] * gvec[3 * ia + 2];
          }
        }
      } else if (b.kind == GMD_BIAS_ABF && D >= 1) {
        const int32_t cid = b.cv_indices[0];
        const double xi = cv_vals[cid];
        const auto& gvec = cv_grads[cid];
        const double dx_bin = (b.grid_max - b.grid_min) / static_cast<double>(b.grid_bins);
        if (xi >= b.grid_min && xi < b.grid_max && dx_bin > 0.0) {
          const int32_t bin = std::clamp(
              static_cast<int32_t>(std::floor((xi - b.grid_min) / dx_bin)), 0, b.grid_bins - 1);

          // Generalized thermodynamic force along Xi:
          //   F_Xi = -dF(Xi)/dXi = (grad(Xi) . F_sys + k_B*T * nabla^2 Xi) / |grad(Xi)|^2
          if (sys_f != nullptr && in_prod) {
            double g2 = 0.0, g_dot_f = 0.0;
            for (int32_t ia : active_atoms) {
              const double gx = gvec[3 * ia + 0], gy = gvec[3 * ia + 1], gz = gvec[3 * ia + 2];
              g2 += gx * gx + gy * gy + gz * gz;
              g_dot_f += gx * sys_f[3 * ia + 0] + gy * sys_f[3 * ia + 1] + gz * sys_f[3 * ia + 2];
            }
            double lap_xi = 0.0;
            for (size_t t = 0; t < macro_cvs[cid].prim_indices.size(); ++t) {
              lap_xi += macro_cvs[cid].weights[t] * prim_laps[macro_cvs[cid].prim_indices[t]];
            }
            if (g2 > 1e-20) {
              const double f_inst = (g_dot_f + kbt_ev * lap_xi) / g2;
              b.abf_counts[bin] += 1;
              b.abf_force_sum[bin] += f_inst;
              if (walker_comm && walker_comm->size() > 1) {
                b.abf_pending_counts[bin] += 1;
                b.abf_pending_force_sum[bin] += f_inst;
              }
            }
          }
          if (walker_comm && walker_comm->size() > 1 && in_prod && prod_step > 0 &&
              (prod_step % b.pace_steps == 0)) {
            sync_single_abf_bias(b);
          }

          if (b.abf_counts[bin] > 0) {
            const double mean_f =
                b.abf_force_sum[bin] / static_cast<double>(b.abf_counts[bin]);
            const double ramp = std::min(
                1.0, static_cast<double>(b.abf_counts[bin]) / static_cast<double>(b.full_samples));
            // Apply opposing force -ramp * <F_Xi>: since F_bias = -dV_bias/dXi * grad(Xi),
            // setting -dV_bias/dXi = -ramp * mean_f cancels the thermodynamic mean force!
            const double f_bias_xi = -ramp * mean_f;
            for (int32_t ia : active_atoms) {
              total_bias_f_3n[3 * ia + 0] += f_bias_xi * gvec[3 * ia + 0];
              total_bias_f_3n[3 * ia + 1] += f_bias_xi * gvec[3 * ia + 1];
              total_bias_f_3n[3 * ia + 2] += f_bias_xi * gvec[3 * ia + 2];
            }
          }
        }
      } else if (b.kind == GMD_BIAS_GAMD) {
        if (step <= b.search_steps) {
          b.gamd_n += 1;
          b.gamd_u_min = std::min(b.gamd_u_min, sys_pe_ev);
          b.gamd_u_max = std::max(b.gamd_u_max, sys_pe_ev);
          b.gamd_u_sum += sys_pe_ev;
          b.gamd_u_sq_sum += sys_pe_ev * sys_pe_ev;
          if (step == b.search_steps) {
            if (walker_comm && walker_comm->size() > 1) {
              int64_t gn = 0;
              walker_comm->allreduce_sum_i64(&b.gamd_n, &gn, 1);
              b.gamd_n = gn;
              double sums_loc[2] = {b.gamd_u_sum, b.gamd_u_sq_sum};
              double sums_glob[2] = {};
              walker_comm->allreduce_sum_f64(sums_loc, sums_glob, 2);
              b.gamd_u_sum = sums_glob[0];
              b.gamd_u_sq_sum = sums_glob[1];
              double ext_loc[2] = {-b.gamd_u_min, b.gamd_u_max};
              double ext_glob[2] = {};
              walker_comm->allreduce_max_f64(ext_loc, ext_glob, 2);
              b.gamd_u_min = -ext_glob[0];
              b.gamd_u_max = ext_glob[1];
            }
            if (b.gamd_n >= 2 && b.gamd_u_max > b.gamd_u_min + 1e-9) {
              const double u_avg = b.gamd_u_sum / static_cast<double>(b.gamd_n);
              const double var_u = std::max(
                  1e-16, b.gamd_u_sq_sum / static_cast<double>(b.gamd_n) - u_avg * u_avg);
              const double sig_u = std::sqrt(var_u);
              const double span = b.gamd_u_max - b.gamd_u_min;
              const double gap = std::max(b.gamd_u_max - u_avg, 1e-8);
              const double k0 = std::min(1.0, (b.sigma0_ev / sig_u) * (span / gap));
              b.gamd_e_thresh = b.gamd_u_max;
              b.gamd_k = k0 / span;
              b.gamd_active = (b.gamd_k > 0.0);
            }
          }
        } else if (b.gamd_active && sys_pe_ev < b.gamd_e_thresh) {
          const double du = b.gamd_e_thresh - sys_pe_ev;
          out_v_bias_ev += 0.5 * b.gamd_k * du * du;
          // U_eff = U_0 + 0.5 * k * (E - U_0)^2 => F_eff = (1 - k * (E - U_0)) * F_0
          out_force_scale *= std::max(0.0, 1.0 - b.gamd_k * du);
        }
      }
    }
  }

  void sync_single_abf_bias(BiasInstance& b) {
    if (!walker_comm || walker_comm->size() <= 1 || b.kind != GMD_BIAS_ABF) return;
    const int32_t nb = b.grid_bins;
    for (int32_t k = 0; k < nb; ++k) {
      b.abf_counts[k] -= b.abf_pending_counts[k];
      b.abf_force_sum[k] -= b.abf_pending_force_sum[k];
    }
    std::vector<int64_t> glob_c(nb, 0);
    std::vector<double> glob_f(nb, 0.0);
    walker_comm->allreduce_sum_i64(b.abf_pending_counts.data(), glob_c.data(), nb);
    walker_comm->allreduce_sum_f64(b.abf_pending_force_sum.data(), glob_f.data(), nb);
    for (int32_t k = 0; k < nb; ++k) {
      b.abf_counts[k] += glob_c[k];
      b.abf_force_sum[k] += glob_f[k];
      b.abf_pending_counts[k] = 0;
      b.abf_pending_force_sum[k] = 0.0;
    }
  }

  void sync_all_multi_walker_abf() {
    if (!walker_comm || walker_comm->size() <= 1) return;
    for (auto& b : biases) {
      if (b.kind == GMD_BIAS_ABF) sync_single_abf_bias(b);
    }
  }
};

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_ENHANCED_HPP
