// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef GENERATIVEMD_GMD_DD_POTENTIAL_HPP
#define GENERATIVEMD_GMD_DD_POTENTIAL_HPP

#include <stdexcept>

#include "generativemd/gmd_c_api.h"

namespace gmd {

// Both spatial engines load whole-system models at unit scale and a well-defined subset of
// classical topology terms. Validate direct C callers as well as Python front ends before
// loading plugins or initializing devices so unsupported terms are never silently dropped.
inline void validate_dd_potential(const gmd_potential_desc_t& pot, bool is_slab_dd = false) {
  if (pot.qmmm) {
    throw std::runtime_error("Spatial domain decomposition does not support QM/MM embedding");
  }
  if (pot.n_models > 0 && !pot.models) {
    throw std::runtime_error("Missing model descriptors for spatial domain decomposition");
  }
  for (int32_t i = 0; i < pot.n_models; ++i) {
    const auto& model = pot.models[i];
    if (model.has_scale && model.scale != 1.0) {
      throw std::runtime_error("Spatial domain decomposition requires unit model scale");
    }
    if (model.dprc_mode) {
      throw std::runtime_error("Spatial domain decomposition does not support DPRc");
    }
    if (model.n_active_atoms > 0) {
      throw std::runtime_error("Spatial domain decomposition does not support atom subsets");
    }
  }
  if (pot.topology) {
    const auto& tp = *pot.topology;
    if (tp.n_constraints > 0 || tp.n_settle > 0) {
      throw std::runtime_error(
          "Spatial domain decomposition does not support holonomic bond constraints "
          "(SHAKE/RATTLE) or SETTLE rigid water; use the single-system Simulation engine.");
    }
    if (tp.n_vsites > 0) {
      throw std::runtime_error(
          "Spatial domain decomposition does not support virtual sites; "
          "use the single-system Simulation engine.");
    }
    if (tp.n_dihedrals > 0 || tp.n_urey_bradley > 0 || tp.n_impropers > 0 || tp.n_cmaps > 0 ||
        tp.n_quartic_bonds > 0 || tp.n_bond_angle_cross > 0 || tp.lj_form != 0) {
      throw std::runtime_error(
          "Spatial domain decomposition does not support dihedrals, CHARMM "
          "(Urey-Bradley/improper/CMAP), or Class-II topology terms; "
          "use the single-system Simulation engine.");
    }
    if (is_slab_dd && (tp.n_angles > 0 || tp.n_pairs14 > 0)) {
      throw std::runtime_error(
          "Slab domain decomposition does not support angle or 1-4 pair terms; "
          "use the single-system Simulation or DistributedSimulation engine.");
    }
  }
}

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_DD_POTENTIAL_HPP
