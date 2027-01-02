// SPDX-License-Identifier: GPL-3.0-or-later
// Shared internal C++ helpers across libgmd_core translation units.

#ifndef GENERATIVEMD_GMD_INTERNAL_HPP
#define GENERATIVEMD_GMD_INTERNAL_HPP

#include <string>

namespace gmd {

// Thread-local error slot returned by gmd_engine_last_error(nullptr) and
// gmd_pimd_last_error(nullptr), shared across C++ and CUDA translation units.
std::string& last_global_error();

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_INTERNAL_HPP
