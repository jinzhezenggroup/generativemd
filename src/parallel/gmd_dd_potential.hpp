// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef GENERATIVEMD_GMD_DD_POTENTIAL_HPP
#define GENERATIVEMD_GMD_DD_POTENTIAL_HPP

#include <stdexcept>

#include "generativemd/gmd_c_api.h"

namespace gmd {

// Both spatial engines load whole-system models at unit scale. Validate
// direct C callers as well as the Python front ends before loading plugins.
inline void validate_dd_potential(const gmd_potential_desc_t& pot) {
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
}

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_DD_POTENTIAL_HPP
