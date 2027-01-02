// SPDX-License-Identifier: GPL-3.0-or-later
// Native QM/MM electrostatic-embedding declarations (compile firewall for CUDA TUs).

#ifndef GENERATIVEMD_GMD_QMMM_HPP
#define GENERATIVEMD_GMD_QMMM_HPP

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "generativemd/gmd_c_api.h"
#include "gmd_cell.hpp"

namespace gmd {
namespace qmmm {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kSqrtPi = 1.7724538509055160272981674833411;
constexpr double kBohrToAng = 0.529177210903;
constexpr double kHartreeToEv = 27.211386245988;
constexpr double kCoulombEvAng = kHartreeToEv * kBohrToAng;  // 14.39964547842567 eV*A/e^2
constexpr double kHartreeBohrToEvAng = kHartreeToEv / kBohrToAng;
constexpr double kKelvinToHartree = 3.166808578545117e-6;

class DirectEwald {
 public:
  using CellMatrix = std::array<double, 9>;

  bool setup(const CellMatrix& cell, double alpha, const std::array<int, 3>& kmax, int ksqmax);
  int32_t num_k() const noexcept { return static_cast<int32_t>(kx_.size()); }
  const std::vector<double>& kx() const noexcept { return kx_; }
  const std::vector<double>& ky() const noexcept { return ky_; }
  const std::vector<double>& kz() const noexcept { return kz_; }
  const std::vector<double>& two_coeff() const noexcept { return two_coeff_; }

  void response(const std::vector<double>& x, std::vector<double>& matrix) const;
  void add_force(const std::vector<double>& x,
                 const std::vector<double>& q,
                 std::vector<double>& force) const;
  static void add_erf_pair_force(const double* ri, const double* rj,
                                 double qi, double qj, double alpha,
                                 double* fi, double* fj);

 private:
  double alpha_ = 0.0;
  double volume_ = 0.0;
  std::vector<double> kx_, ky_, kz_, two_coeff_;
  bool has_cache_ = false;
  CellMatrix cached_cell_{};
  double cached_alpha_ = 0.0;
  std::array<int, 3> cached_kmax_{};
  int cached_ksqmax_ = 0;
};

struct QmEvalOutput {
  double energy_hartree = 0.0;
  std::vector<double> qm_forces_ha_bohr;
  std::vector<double> mm_forces_ha_bohr;
  std::vector<double> scf_charges;
};

class XtbloomDriver;
class GenerativeQcDriver;
struct GenerativeQcBatchSessionImpl;

struct BatchQmInput {
  const std::vector<int32_t>* qm_z = nullptr;
  const std::vector<double>* qm_xyz_ang = nullptr;
  const std::vector<double>* mm_xyz_ang = nullptr;
  const std::vector<double>* mm_charges = nullptr;
  const std::vector<double>* shift_ha = nullptr;
  const std::vector<double>* resp_ha = nullptr;
  int32_t charge = 0;
  uint32_t multiplicity = 1u;
};

class GenerativeQcBatchSession {
 public:
  GenerativeQcBatchSession(const GenerativeQcDriver& drv,
                           const std::vector<BatchQmInput>& init_items);
  ~GenerativeQcBatchSession();

  GenerativeQcBatchSession(const GenerativeQcBatchSession&) = delete;
  GenerativeQcBatchSession& operator=(const GenerativeQcBatchSession&) = delete;

  void eval(const std::vector<BatchQmInput>& items, std::vector<QmEvalOutput>& outputs);

 private:
  std::unique_ptr<GenerativeQcBatchSessionImpl> impl_;
};

struct LinkAtomState {
  int32_t qm_local_pos = -1;
  int32_t qm_sys_idx = -1;
  int32_t mm_sys_idx = -1;
  double u_vec[3] = {0.0, 0.0, 0.0};
  double r_qm_mm = 0.0;
  double alpha = 0.0;
};

struct QmmmEvalResult {
  double energy_ev = 0.0;
  std::vector<int32_t> force_atom_indices;
  std::vector<double> force_xyz_ev_ang;
  std::vector<double> qm_all_xyz_ang;
  std::vector<double> qm_scf_charges;
};

class QmmmManager {
 public:
  QmmmManager();
  ~QmmmManager();
  QmmmManager(const QmmmManager&) = delete;
  QmmmManager& operator=(const QmmmManager&) = delete;

  bool active = false;
  bool periodic = false;
  int32_t n_qm = 0;
  int32_t n_links = 0;
  int32_t n_qm_total = 0;
  double cutoff_ang = -1.0;
  double image_alpha_override = -1.0;
  std::array<int, 3> image_kmax = {8, 8, 8};
  int image_ksqmax = 64;
  bool link_use_scale = false;
  double link_distance = 1.09;
  double link_scale = 0.723;
  int32_t link_z = 1;

  std::vector<int32_t> qm_atoms;
  std::vector<int32_t> qm_all_z;
  std::vector<uint8_t> is_qm_or_link_mm;
  std::vector<LinkAtomState> links;

  void init(const gmd_qmmm_desc_t& desc, int32_t nlocal, const std::vector<double>& h_q,
            bool engine_is_cuda, int32_t default_device_id);

  void build_qm_and_link_coords(const GmdBox& cell,
                                const std::vector<double>& h_x,
                                std::vector<double>& out_qm_all_x);

  QmmmEvalResult evaluate(const GmdBox& cell,
                          int32_t nlocal,
                          const std::vector<double>& h_x,
                          const std::vector<double>& h_q,
                          const std::vector<double>& qm_all_x,
                          const std::vector<double>& pme_phi_ev,
                          const std::vector<double>& pme_efield_ev_ang,
                          double pme_beta,
                          double pme_total_q_mm);

  QmEvalOutput eval_qm_only(const std::vector<double>& qm_all_x,
                            const std::vector<double>& mm_xyz_ang,
                            const std::vector<double>& mm_charges,
                            const std::vector<double>& shift_ha,
                            const std::vector<double>& resp_ha);

  bool supports_gqc_batch() const noexcept;
  const GenerativeQcDriver* gqc_driver() const noexcept;
  uint32_t gqc_carrier() const noexcept;
  bool gqc_use_cuda() const noexcept;
  int32_t gqc_charge() const noexcept;
  uint32_t gqc_multiplicity() const noexcept;

  DirectEwald ewald_cache;

 private:
  bool use_gqc_ = false;
  std::unique_ptr<XtbloomDriver> xtb_driver_;
  std::unique_ptr<GenerativeQcDriver> gqc_driver_;
};

}  // namespace qmmm
}  // namespace gmd

#endif  // GENERATIVEMD_GMD_QMMM_HPP
