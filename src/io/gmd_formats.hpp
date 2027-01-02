// SPDX-License-Identifier: GPL-3.0-or-later
// Native zero-dependency C++17 structure, topology, and trajectory I/O declarations.

#ifndef GENERATIVEMD_GMD_FORMATS_HPP
#define GENERATIVEMD_GMD_FORMATS_HPP

#include <cctype>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "generativemd/gmd_c_api.h"
#include "../engine/gmd_cell.hpp"

namespace gmd {

constexpr double kKcalMolToEv = 0.04336410424180094;   // 1 / 23.06054783061903
constexpr double kKjMolToEv = 0.010364269656262174;    // 1 / 96.48533212331002
constexpr double kAmberChargeScale = 18.2223;
constexpr double kAmberTimeToPs = 1.0 / 20.455;
constexpr double kDegToRad = 3.14159265358979323846 / 180.0;

struct ElementEntry {
  int z;
  const char* sym;
  double mass;
};

const std::vector<ElementEntry>& periodic_table();
double element_mass(const std::string& sym);
std::string symbol_from_z(int z);
std::string symbol_from_mass(double m);

// Host-side unified system + topology container convertible to gmd_system_desc_t / gmd_topology_desc_t.
struct SystemData {
  int32_t n_atoms = 0;
  std::vector<std::string> species_names;
  std::vector<int32_t> atom_species;  // [n_atoms] in [0..species_names.size()-1]
  std::vector<double> masses;         // [n_atoms] amu
  std::vector<double> positions;      // [3 * n_atoms] Angstrom
  std::vector<double> velocities;     // [3 * n_atoms] Angstrom/ps (empty if absent)
  std::vector<int32_t> atom_ids;      // [n_atoms] 1-based
  double lo[3] = {0.0, 0.0, 0.0};
  double box[3] = {100.0, 100.0, 100.0};
  double tilt[3] = {0.0, 0.0, 0.0};
  int32_t pbc[3] = {1, 1, 1};

  // Optional molecular topology & classical nonbonded terms
  bool has_topology = false;
  std::vector<int32_t> bond_atoms;       // [2 * n_bonds]
  std::vector<double> bond_params;       // [2 * n_bonds]: k (eV/A^2), r0 (A)
  std::vector<int32_t> angle_atoms;      // [3 * n_angles]
  std::vector<double> angle_params;      // [2 * n_angles]: k (eV/rad^2), theta0 (rad)
  std::vector<int32_t> dihedral_atoms;   // [4 * n_dihedrals]
  std::vector<double> dihedral_params;   // [3 * n_dihedrals]: k (eV), n, phase (rad)

  bool enable_nonbonded = false;
  double nb_rcut_ang = 10.0;
  double coul_alpha = 0.20;
  int32_t comb_rule = GMD_COMB_RULE_LORENTZ_BERTHELOT;
  int32_t lj_form = GMD_LJ_12_6;
  std::vector<double> charges;           // [n_atoms] e
  std::vector<double> sigma;             // [n_atoms] A
  std::vector<double> epsilon;           // [n_atoms] eV
  std::vector<int32_t> excl_pairs;       // [2 * n_exclusions]
  std::vector<int32_t> pairs14_atoms;    // [2 * n_pairs14]
  std::vector<double> pairs14_scales;    // [2 * n_pairs14]

  // CHARMM Urey-Bradley, Harmonic Impropers, CMAP, NBFix, and Holonomic Rigid Constraints
  std::vector<int32_t> ub_atoms;         // [2 * n_ub]
  std::vector<double> ub_params;         // [2 * n_ub]: k (eV/A^2), r0 (A)
  std::vector<int32_t> improper_atoms;   // [4 * n_impropers]
  std::vector<double> improper_params;   // [2 * n_impropers]: k (eV/rad^2), psi0 (rad)
  int32_t n_cmap_tables = 0;
  int32_t cmap_grid_dim = 0;
  std::vector<int32_t> cmap_atoms;       // [9 * n_cmaps]
  std::vector<double> cmap_tables;       // [n_cmap_tables * cmap_grid_dim * cmap_grid_dim] eV
  int32_t n_lj_types = 0;
  std::vector<int32_t> atom_lj_types;    // [n_atoms] 0-based LJ type indices (when NBFix active)
  std::vector<double> lj_sigma_table;    // [n_lj_types * n_lj_types] A
  std::vector<double> lj_epsilon_table;  // [n_lj_types * n_lj_types] eV
  std::vector<int32_t> settle_atoms;     // [3 * n_settle]: (O, H1, H2)
  std::vector<double> settle_params;     // [2 * n_settle]: (r_OH, r_HH)
  std::vector<int32_t> constraint_atoms; // [2 * n_constraints]: (i, j)
  std::vector<double> constraint_dists;  // [n_constraints]: d_ij (A)

  int32_t intern_species(const std::string& sym) {
    for (size_t i = 0; i < species_names.size(); ++i) {
      if (species_names[i] == sym) return static_cast<int32_t>(i);
    }
    species_names.push_back(sym);
    return static_cast<int32_t>(species_names.size() - 1);
  }
};

namespace fmt_detail {

inline std::string trim_ws(const std::string& s) {
  const auto a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return "";
  const auto b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

inline std::string to_lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

inline bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

}  // namespace fmt_detail

SystemData read_extxyz(const std::string& path);
SystemData read_poscar(const std::string& path);
SystemData read_lammps_data(const std::string& path,
                            const std::vector<std::string>& explicit_elements = {},
                            const std::string& lammps_units = "metal");
SystemData read_gromacs(const std::string& gro_path, const std::string& top_path = "");
SystemData read_amber(const std::string& prmtop_path, const std::string& inpcrd_path);
SystemData load_system_auto(const std::string& path,
                            const std::string& topology_path = "",
                            const std::vector<std::string>& elements = {},
                            const std::string& format_hint = "");

class TrajectoryWriter {
 public:
  TrajectoryWriter(const std::string& path, int32_t n_atoms, double dt_fs, bool append);

  void write_frame(int64_t step,
                   double time_fs,
                   double pe_ev,
                   const double lo[3],
                   const double box[3],
                   const int32_t pbc[3],
                   const std::vector<std::string>& species_names,
                   const std::vector<int32_t>& atom_species,
                   const double* positions,
                   const double* velocities,
                   const double tilt[3] = nullptr);

 private:
  template <typename T>
  void write_pod(const T& v) {
    fs_.write(reinterpret_cast<const char*>(&v), sizeof(T));
  }

  void write_dcd_header();
  void write_dcd_frame(const GmdBox& cell, const double* positions);

  std::string path_;
  int32_t n_atoms_ = 0;
  int32_t n_frames_ = 0;
  double dt_fs_ = 0.5;
  bool is_dcd_ = false;
  std::ofstream fs_;
  std::vector<float> x_buf_, y_buf_, z_buf_;
};

// Convert flexible water springs to analytical SETTLE and X-H / covalent bonds to RATTLE.
void apply_topology_constraints(SystemData& sys, const std::string& mode_raw);

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_FORMATS_HPP
