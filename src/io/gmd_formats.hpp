// SPDX-License-Identifier: GPL-3.0-or-later
// Native zero-dependency C++17 structure, topology, and trajectory I/O for GenerativeMD.
//
// Supports:
//   - Extended XYZ / plain XYZ (`model.xyz`, GPUMD & ASE standard)
//   - VASP POSCAR / CONTCAR (Direct & Cartesian, VASP5 species)
//   - LAMMPS `.data` (`atomic`, `charge`, `molecular`, `full` + Masses/Velocities/Bonds/Angles/Dihedrals)
//   - GROMACS `.gro` + `.top` (`[ defaults ]`, `[ atomtypes ]`, `[ moleculetype ]`, `[ atoms ]`,
//     `[ bonds ]`, `[ angles ]`, `[ dihedrals ]`, `[ pairs ]`, `[ exclusions ]`, `[ molecules ]`)
//   - AMBER7 `prmtop` + `inpcrd` / `.rst7` (exact `q/18.2223`, `3*idx` pointers, negative dihedral
//     1-4/improper flags, `SCEE`/`SCNB`, `LENNARD_JONES_ACOEF/BCOEF` -> sigma/epsilon)
//   - Multi-frame `.extxyz` and binary CHARMM/NAMD/VMD/MDAnalysis `.dcd` trajectory writers

#ifndef GENERATIVEMD_GMD_FORMATS_HPP
#define GENERATIVEMD_GMD_FORMATS_HPP

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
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

inline const std::vector<ElementEntry>& periodic_table() {
  static const std::vector<ElementEntry> tbl = {
      {1, "H", 1.008},     {2, "He", 4.0026},   {3, "Li", 6.94},     {4, "Be", 9.0122},
      {5, "B", 10.81},     {6, "C", 12.011},    {7, "N", 14.007},    {8, "O", 15.999},
      {9, "F", 18.998},    {10, "Ne", 20.180},  {11, "Na", 22.990},  {12, "Mg", 24.305},
      {13, "Al", 26.982},  {14, "Si", 28.085},  {15, "P", 30.974},   {16, "S", 32.06},
      {17, "Cl", 35.45},   {18, "Ar", 39.948},  {19, "K", 39.098},   {20, "Ca", 40.078},
      {21, "Sc", 44.956},  {22, "Ti", 47.867},  {23, "V", 50.942},   {24, "Cr", 51.996},
      {25, "Mn", 54.938},  {26, "Fe", 55.845},  {27, "Co", 58.933},  {28, "Ni", 58.693},
      {29, "Cu", 63.546},  {30, "Zn", 65.38},   {31, "Ga", 69.723},  {32, "Ge", 72.630},
      {33, "As", 74.922},  {34, "Se", 78.971},  {35, "Br", 79.904},  {36, "Kr", 83.798},
      {37, "Rb", 85.468},  {38, "Sr", 87.62},   {39, "Y", 88.906},   {40, "Zr", 91.224},
      {41, "Nb", 92.906},  {42, "Mo", 95.95},   {43, "Tc", 98.0},    {44, "Ru", 101.07},
      {45, "Rh", 102.91},  {46, "Pd", 106.42},  {47, "Ag", 107.87},  {48, "Cd", 112.41},
      {49, "In", 114.82},  {50, "Sn", 118.71},  {51, "Sb", 121.76},  {52, "Te", 127.60},
      {53, "I", 126.90},   {54, "Xe", 131.29},  {55, "Cs", 132.91},  {56, "Ba", 137.33},
      {57, "La", 138.91},  {58, "Ce", 140.12},  {72, "Hf", 178.49},  {73, "Ta", 180.95},
      {74, "W", 183.84},   {75, "Re", 186.21},  {76, "Os", 190.23},  {77, "Ir", 192.22},
      {78, "Pt", 195.08},  {79, "Au", 196.97},  {80, "Hg", 200.59},  {81, "Tl", 204.38},
      {82, "Pb", 207.2},   {83, "Bi", 208.98},
  };
  return tbl;
}

inline double element_mass(const std::string& sym) {
  for (const auto& e : periodic_table()) {
    if (sym == e.sym) return e.mass;
  }
  return 12.011;
}

inline std::string symbol_from_z(int z) {
  for (const auto& e : periodic_table()) {
    if (e.z == z) return e.sym;
  }
  return "X";
}

inline std::string symbol_from_mass(double m) {
  if (m <= 0.0) return "X";
  double best_diff = 1e30;
  std::string best = "X";
  for (const auto& e : periodic_table()) {
    double d = std::fabs(e.mass - m);
    if (d < best_diff) {
      best_diff = d;
      best = e.sym;
    }
  }
  return (best_diff < 1.5) ? best : "X";
}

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

inline std::string strip_hash_or_semi(const std::string& line, char c1 = '#', char c2 = '\0') {
  size_t cut = std::string::npos;
  for (size_t i = 0; i < line.size(); ++i) {
    if (line[i] == c1 || (c2 != '\0' && line[i] == c2)) {
      cut = i;
      break;
    }
  }
  return trim_ws(cut == std::string::npos ? line : line.substr(0, cut));
}

inline std::string to_lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

inline bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

// Build 1-2/1-3/1-4 exclusion pairs (up to `nrexcl` bond hops) and optionally auto-generate
// 1-4 pairs from a bond graph over [atom_begin, atom_end).
inline void build_graph_exclusions(
    int32_t atom_begin,
    int32_t atom_end,
    int nrexcl,
    bool gen_pairs14,
    double fudge_lj,
    double fudge_qq,
    const std::vector<std::pair<int32_t, int32_t>>& local_bonds,
    std::set<std::pair<int32_t, int32_t>>& excl_set,
    std::map<std::pair<int32_t, int32_t>, std::pair<double, double>>& p14_map) {
  if (nrexcl <= 0 || atom_end <= atom_begin) return;
  const int32_t n = atom_end - atom_begin;
  std::vector<std::vector<int32_t>> adj(n);
  for (const auto& bp : local_bonds) {
    int32_t u = bp.first - atom_begin;
    int32_t v = bp.second - atom_begin;
    if (u >= 0 && u < n && v >= 0 && v < n && u != v) {
      adj[u].push_back(v);
      adj[v].push_back(u);
    }
  }
  std::vector<int> dist(n, -1);
  for (int32_t src = 0; src < n; ++src) {
    std::fill(dist.begin(), dist.end(), -1);
    std::queue<int32_t> q;
    dist[src] = 0;
    q.push(src);
    while (!q.empty()) {
      int32_t u = q.front();
      q.pop();
      if (dist[u] >= nrexcl) continue;
      for (int32_t v : adj[u]) {
        if (dist[v] == -1) {
          dist[v] = dist[u] + 1;
          q.push(v);
          if (src < v) {
            std::pair<int32_t, int32_t> key{atom_begin + src, atom_begin + v};
            excl_set.insert(key);
            if (gen_pairs14 && dist[v] == 3 && p14_map.find(key) == p14_map.end()) {
              p14_map[key] = {fudge_lj, fudge_qq};
            }
          }
        }
      }
    }
  }
}

}  // namespace fmt_detail

// ============================================================================
// 1. Extended XYZ / GPUMD `model.xyz` Reader
// ============================================================================
inline SystemData read_extxyz(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("Failed to open XYZ file: " + path);

  std::string line1, comment;
  if (!std::getline(ifs, line1) || !std::getline(ifs, comment)) {
    throw std::runtime_error("Invalid XYZ header in: " + path);
  }
  SystemData sys;
  sys.n_atoms = std::stoi(fmt_detail::trim_ws(line1));
  if (sys.n_atoms <= 0) throw std::runtime_error("Non-positive atom count in XYZ: " + path);

  // Parse Extended XYZ key=value attributes on comment line (`Lattice="..."`, `Properties=...`, `pbc="..."`).
  bool got_box = false;
  auto extract_attr = [&](const std::string& key_ci) -> std::string {
    std::string low = fmt_detail::to_lower(comment);
    std::string k = fmt_detail::to_lower(key_ci) + "=";
    size_t pos = low.find(k);
    if (pos == std::string::npos) return "";
    size_t v0 = pos + k.size();
    if (v0 < comment.size() && (comment[v0] == '"' || comment[v0] == '\'')) {
      char q = comment[v0];
      size_t v1 = comment.find(q, v0 + 1);
      if (v1 != std::string::npos) return comment.substr(v0 + 1, v1 - v0 - 1);
    }
    size_t v1 = comment.find_first_of(" \t\r\n", v0);
    return comment.substr(v0, v1 == std::string::npos ? std::string::npos : (v1 - v0));
  };

  std::string lat_str = extract_attr("lattice");
  double rot_mat[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  bool need_rot = false;
  if (!lat_str.empty()) {
    std::istringstream ls(lat_str);
    double m[9] = {};
    int cnt = 0;
    while (cnt < 9 && (ls >> m[cnt])) ++cnt;
    if (cnt == 9) {
      double lat[3][3] = {
          {m[0], m[1], m[2]},
          {m[3], m[4], m[5]},
          {m[6], m[7], m[8]},
      };
      need_rot = canonicalize_lattice_rows(lat, sys.box, sys.tilt, rot_mat);
      got_box = true;
    }
  }
  std::string orig_str = extract_attr("origin");
  if (!orig_str.empty()) {
    std::istringstream os(orig_str);
    os >> sys.lo[0] >> sys.lo[1] >> sys.lo[2];
  }
  std::string pbc_str = extract_attr("pbc");
  if (!pbc_str.empty()) {
    std::istringstream ps(pbc_str);
    for (int a = 0; a < 3; ++a) {
      std::string tok;
      if (ps >> tok) {
        char c = static_cast<char>(std::toupper(static_cast<unsigned char>(tok[0])));
        sys.pbc[a] = (c == 'T' || c == '1') ? 1 : 0;
      }
    }
  }

  // Parse Properties=species:S:1:pos:R:3[:mass:R:1][:vel:R:3] column offsets.
  int col_species = 0, col_pos = 1, col_vel = -1, col_mass = -1;
  std::string prop_str = extract_attr("properties");
  if (!prop_str.empty()) {
    std::vector<std::string> parts;
    std::istringstream ps(prop_str);
    std::string item;
    while (std::getline(ps, item, ':')) parts.push_back(item);
    int cur = 0;
    col_species = -1;
    col_pos = -1;
    for (size_t i = 0; i + 2 < parts.size(); i += 3) {
      std::string nm = fmt_detail::to_lower(parts[i]);
      int width = std::stoi(parts[i + 2]);
      if (nm == "species" || nm == "symbol" || nm == "type") col_species = cur;
      else if (nm == "pos" || nm == "positions") col_pos = cur;
      else if (nm == "vel" || nm == "velocities" || nm == "velo") col_vel = cur;
      else if (nm == "mass" || nm == "masses") col_mass = cur;
      cur += width;
    }
    if (col_species < 0 || col_pos < 0) {
      col_species = 0;
      col_pos = 1;
    }
  }

  sys.atom_species.resize(sys.n_atoms);
  sys.masses.resize(sys.n_atoms);
  sys.positions.resize(static_cast<size_t>(sys.n_atoms) * 3);
  sys.atom_ids.resize(sys.n_atoms);
  if (col_vel >= 0) sys.velocities.assign(static_cast<size_t>(sys.n_atoms) * 3, 0.0);

  double min_c[3] = {1e30, 1e30, 1e30}, max_c[3] = {-1e30, -1e30, -1e30};
  std::string row;
  for (int32_t i = 0; i < sys.n_atoms; ++i) {
    if (!std::getline(ifs, row)) {
      throw std::runtime_error("Unexpected EOF at atom " + std::to_string(i) + " in " + path);
    }
    std::istringstream rs(row);
    std::vector<std::string> toks;
    std::string w;
    while (rs >> w) toks.push_back(w);
    if (static_cast<int>(toks.size()) < std::max(col_species + 1, col_pos + 3)) {
      throw std::runtime_error("Malformed XYZ atom line in " + path + ": " + row);
    }
    const std::string& sym = toks[col_species];
    sys.atom_species[i] = sys.intern_species(sym);
    sys.masses[i] = (col_mass >= 0 && col_mass < static_cast<int>(toks.size()))
                        ? std::stod(toks[col_mass])
                        : element_mass(sym);
    sys.atom_ids[i] = i + 1;
    for (int a = 0; a < 3; ++a) {
      double x = std::stod(toks[col_pos + a]);
      sys.positions[3 * i + a] = x;
      min_c[a] = std::min(min_c[a], x);
      max_c[a] = std::max(max_c[a], x);
    }
    if (col_vel >= 0 && col_vel + 2 < static_cast<int>(toks.size())) {
      // Note: GPUMD / ASE extxyz velocities: default Angstrom/ps (or convert if needed).
      for (int a = 0; a < 3; ++a) sys.velocities[3 * i + a] = std::stod(toks[col_vel + a]);
    }
  }

  if (need_rot) {
    auto apply_rot3 = [&](double v[3]) {
      const double x0 = v[0], y0 = v[1], z0 = v[2];
      v[0] = rot_mat[0][0] * x0 + rot_mat[0][1] * y0 + rot_mat[0][2] * z0;
      v[1] = rot_mat[1][0] * x0 + rot_mat[1][1] * y0 + rot_mat[1][2] * z0;
      v[2] = rot_mat[2][0] * x0 + rot_mat[2][1] * y0 + rot_mat[2][2] * z0;
    };
    apply_rot3(sys.lo);
    for (int32_t i = 0; i < sys.n_atoms; ++i) {
      apply_rot3(&sys.positions[3 * i]);
      if (!sys.velocities.empty()) apply_rot3(&sys.velocities[3 * i]);
    }
  }

  if (!got_box) {
    // Plain non-periodic XYZ molecule: place inside generous padded non-periodic box.
    sys.pbc[0] = sys.pbc[1] = sys.pbc[2] = 0;
    for (int a = 0; a < 3; ++a) {
      sys.lo[a] = min_c[a] - 25.0;
      sys.box[a] = std::max(50.0, (max_c[a] - min_c[a]) + 50.0);
    }
  }
  return sys;
}

// ============================================================================
// 2. VASP POSCAR / CONTCAR Reader
// ============================================================================
inline SystemData read_poscar(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("Failed to open POSCAR: " + path);

  auto next_line = [&]() -> std::string {
    std::string l;
    if (!std::getline(ifs, l)) throw std::runtime_error("Unexpected EOF in POSCAR: " + path);
    return fmt_detail::trim_ws(l);
  };

  (void)next_line();  // comment line
  double scale = std::stod(next_line());
  double lat[3][3] = {};
  for (int r = 0; r < 3; ++r) {
    std::istringstream ls(next_line());
    ls >> lat[r][0] >> lat[r][1] >> lat[r][2];
  }
  if (scale < 0.0) {
    const double det =
        lat[0][0] * (lat[1][1] * lat[2][2] - lat[1][2] * lat[2][1]) -
        lat[0][1] * (lat[1][0] * lat[2][2] - lat[1][2] * lat[2][0]) +
        lat[0][2] * (lat[1][0] * lat[2][1] - lat[1][1] * lat[2][0]);
    const double vol = std::fabs(det);
    if (vol <= 1e-12) throw std::runtime_error("Singular lattice matrix in POSCAR: " + path);
    scale = std::cbrt(-scale / vol);
  }
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) lat[r][c] *= scale;

  SystemData sys;
  double rot_mat[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const bool need_rot = canonicalize_lattice_rows(lat, sys.box, sys.tilt, rot_mat);

  std::string line6 = next_line();
  std::istringstream s6(line6);
  std::vector<std::string> tok6;
  std::string w;
  while (s6 >> w) tok6.push_back(w);
  if (tok6.empty()) throw std::runtime_error("Empty species/counts line in POSCAR: " + path);

  std::vector<std::string> syms;
  std::vector<int32_t> counts;
  if (std::isalpha(static_cast<unsigned char>(tok6[0][0]))) {
    syms = tok6;
    std::istringstream s7(next_line());
    int32_t c = 0;
    while (s7 >> c) counts.push_back(c);
  } else {
    throw std::runtime_error("VASP4 POSCAR without element names line requires VASP5 element names");
  }
  if (syms.size() != counts.size()) {
    throw std::runtime_error("POSCAR species/count mismatch in: " + path);
  }

  std::string mode = next_line();
  if (!mode.empty() && (mode[0] == 'S' || mode[0] == 's')) {
    mode = next_line();  // skip Selective dynamics
  }
  const bool is_direct = (!mode.empty() && (mode[0] == 'D' || mode[0] == 'd'));

  int32_t total = 0;
  for (int32_t c : counts) total += c;
  sys.n_atoms = total;
  sys.atom_species.resize(total);
  sys.masses.resize(total);
  sys.positions.resize(static_cast<size_t>(total) * 3);
  sys.atom_ids.resize(total);

  int32_t idx = 0;
  for (size_t s = 0; s < syms.size(); ++s) {
    const int32_t sp = sys.intern_species(syms[s]);
    const double m = element_mass(syms[s]);
    for (int32_t k = 0; k < counts[s]; ++k) {
      std::istringstream cs(next_line());
      double c0 = 0.0, c1 = 0.0, c2 = 0.0;
      if (!(cs >> c0 >> c1 >> c2)) {
        throw std::runtime_error("Malformed coordinate line in POSCAR: " + path);
      }
      sys.atom_species[idx] = sp;
      sys.masses[idx] = m;
      sys.atom_ids[idx] = idx + 1;
      if (is_direct) {
        sys.positions[3 * idx + 0] =
            c0 * sys.box[0] + c1 * sys.tilt[0] + c2 * sys.tilt[1];
        sys.positions[3 * idx + 1] =
            c1 * sys.box[1] + c2 * sys.tilt[2];
        sys.positions[3 * idx + 2] = c2 * sys.box[2];
      } else {
        double x0 = c0 * scale, y0 = c1 * scale, z0 = c2 * scale;
        if (need_rot) {
          sys.positions[3 * idx + 0] =
              rot_mat[0][0] * x0 + rot_mat[0][1] * y0 + rot_mat[0][2] * z0;
          sys.positions[3 * idx + 1] =
              rot_mat[1][0] * x0 + rot_mat[1][1] * y0 + rot_mat[1][2] * z0;
          sys.positions[3 * idx + 2] =
              rot_mat[2][0] * x0 + rot_mat[2][1] * y0 + rot_mat[2][2] * z0;
        } else {
          sys.positions[3 * idx + 0] = x0;
          sys.positions[3 * idx + 1] = y0;
          sys.positions[3 * idx + 2] = z0;
        }
      }
      ++idx;
    }
  }
  return sys;
}

// ============================================================================
// 3. LAMMPS `.data` Reader (atomic / charge / molecular / full + topology)
// ============================================================================
inline SystemData read_lammps_data(
    const std::string& path,
    const std::vector<std::string>& explicit_elements = {},
    const std::string& lammps_units = "metal") {
  std::ifstream ifs(path);
  if (!ifs) throw std::runtime_error("Failed to open LAMMPS data file: " + path);

  const double e_scale = (lammps_units == "real") ? kKcalMolToEv : 1.0;
  const double v_scale = (lammps_units == "real") ? 1000.0 : 1.0;  // A/fs -> A/ps

  std::string raw_line;
  if (!std::getline(ifs, raw_line)) throw std::runtime_error("Empty LAMMPS data file: " + path);

  SystemData sys;
  int32_t n_types = 0, n_bond_types = 0, n_angle_types = 0, n_dih_types = 0;
  double hi[3] = {0.0, 0.0, 0.0};
  std::vector<double> type_mass;
  std::vector<std::string> type_label;
  std::vector<std::pair<double, double>> pair_coeffs;   // (eps_eV, sig_A)
  std::vector<std::pair<double, double>> bond_coeffs;   // (k_gmd, r0)
  std::vector<std::pair<double, double>> angle_coeffs;  // (k_gmd, theta0_rad)
  struct DihCoeff {
    double k = 0.0, n = 1.0, phase = 0.0;
  };
  std::vector<DihCoeff> dih_coeffs;

  struct AtomRec {
    int32_t id = 0, type = 0;
    double q = 0.0, x = 0.0, y = 0.0, z = 0.0;
  };
  struct VelRec {
    int32_t id = 0;
    double vx = 0.0, vy = 0.0, vz = 0.0;
  };
  struct BondRec {
    int32_t type = 0, i = 0, j = 0;
  };
  struct AngleRec {
    int32_t type = 0, i = 0, j = 0, k = 0;
  };
  struct DihRec {
    int32_t type = 0, i = 0, j = 0, k = 0, l = 0;
  };

  std::vector<AtomRec> atoms;
  std::vector<VelRec> vels;
  std::vector<BondRec> bonds;
  std::vector<AngleRec> angles;
  std::vector<DihRec> dihs;

  std::string section;
  std::string atom_style_hint = "atomic";

  while (std::getline(ifs, raw_line)) {
    std::string trimmed = fmt_detail::strip_hash_or_semi(raw_line, '#');
    if (trimmed.empty()) continue;

    if (trimmed == "Masses" || trimmed == "Atoms" || trimmed == "Velocities" ||
        trimmed == "Bonds" || trimmed == "Angles" || trimmed == "Dihedrals" ||
        trimmed == "Impropers" || trimmed == "Pair Coeffs" || trimmed == "Bond Coeffs" ||
        trimmed == "Angle Coeffs" || trimmed == "Dihedral Coeffs" ||
        trimmed == "Improper Coeffs") {
      section = trimmed;
      if (section == "Atoms") {
        const auto h = raw_line.find('#');
        if (h != std::string::npos) {
          std::istringstream hs(raw_line.substr(h + 1));
          std::string hint;
          if (hs >> hint) atom_style_hint = hint;
        }
      }
      continue;
    }

    if (section.empty()) {
      std::istringstream iss(trimmed);
      std::vector<std::string> tok;
      std::string w;
      while (iss >> w) tok.push_back(w);
      if (tok.size() == 2 && tok[1] == "atoms") {
        sys.n_atoms = std::stoi(tok[0]);
      } else if (tok.size() == 3 && tok[1] == "atom" && tok[2] == "types") {
        n_types = std::stoi(tok[0]);
        type_mass.assign(n_types + 1, 1.0);
        type_label.assign(n_types + 1, "");
        pair_coeffs.assign(n_types + 1, {0.0, 0.0});
      } else if (tok.size() == 3 && tok[1] == "bond" && tok[2] == "types") {
        n_bond_types = std::stoi(tok[0]);
        bond_coeffs.assign(n_bond_types + 1, {0.0, 0.0});
      } else if (tok.size() == 3 && tok[1] == "angle" && tok[2] == "types") {
        n_angle_types = std::stoi(tok[0]);
        angle_coeffs.assign(n_angle_types + 1, {0.0, 0.0});
      } else if (tok.size() == 3 && tok[1] == "dihedral" && tok[2] == "types") {
        n_dih_types = std::stoi(tok[0]);
        dih_coeffs.assign(n_dih_types + 1, {});
      } else if (tok.size() == 4 && tok[2] == "xlo" && tok[3] == "xhi") {
        sys.lo[0] = std::stod(tok[0]);
        hi[0] = std::stod(tok[1]);
      } else if (tok.size() == 4 && tok[2] == "ylo" && tok[3] == "yhi") {
        sys.lo[1] = std::stod(tok[0]);
        hi[1] = std::stod(tok[1]);
      } else if (tok.size() == 4 && tok[2] == "zlo" && tok[3] == "zhi") {
        sys.lo[2] = std::stod(tok[0]);
        hi[2] = std::stod(tok[1]);
      } else if (tok.size() == 6 && tok[3] == "xy" && tok[4] == "xz" && tok[5] == "yz") {
        sys.tilt[0] = std::stod(tok[0]);
        sys.tilt[1] = std::stod(tok[1]);
        sys.tilt[2] = std::stod(tok[2]);
      }
    } else if (section == "Masses") {
      std::istringstream iss(trimmed);
      int32_t t = 0;
      double m = 0.0;
      if (iss >> t >> m) {
        if (t >= 1 && t <= n_types) {
          type_mass[t] = m;
          const auto h = raw_line.find('#');
          if (h != std::string::npos) {
            std::istringstream hs(raw_line.substr(h + 1));
            std::string lbl;
            if (hs >> lbl && lbl.size() <= 2 && std::isalpha(static_cast<unsigned char>(lbl[0]))) {
              type_label[t] = lbl;
            }
          }
        }
      }
    } else if (section == "Pair Coeffs") {
      std::istringstream iss(trimmed);
      int32_t t = 0;
      double eps = 0.0, sig = 0.0;
      if ((iss >> t >> eps >> sig) && t >= 1 && t <= n_types) {
        pair_coeffs[t] = {eps * e_scale, sig};
      }
    } else if (section == "Bond Coeffs") {
      // LAMMPS harmonic bond: E = K * (r - r0)^2 -> k_gmd = 2 * K
      std::istringstream iss(trimmed);
      int32_t t = 0;
      double k = 0.0, r0 = 0.0;
      if ((iss >> t >> k >> r0) && t >= 1 && t <= n_bond_types) {
        bond_coeffs[t] = {2.0 * k * e_scale, r0};
      }
    } else if (section == "Angle Coeffs") {
      // LAMMPS harmonic angle: E = K * (theta - theta0)^2 -> k_gmd = 2 * K, theta0 in deg
      std::istringstream iss(trimmed);
      int32_t t = 0;
      double k = 0.0, th0_deg = 0.0;
      if ((iss >> t >> k >> th0_deg) && t >= 1 && t <= n_angle_types) {
        angle_coeffs[t] = {2.0 * k * e_scale, th0_deg * kDegToRad};
      }
    } else if (section == "Dihedral Coeffs") {
      // LAMMPS harmonic/charmm dihedral: K [d / n] ... (supports `id K d n` harmonic or `id K n phi0`)
      std::istringstream iss(trimmed);
      int32_t t = 0;
      double k = 0.0, a2 = 0.0, a3 = 0.0;
      if ((iss >> t >> k >> a2 >> a3) && t >= 1 && t <= n_dih_types) {
        if ((a2 == 1.0 || a2 == -1.0) && (a3 >= 1.0 && a3 <= 6.0 && std::floor(a3) == a3)) {
          // LAMMPS `dihedral_style harmonic`: E = K * (1 + d * cos(n * phi))
          dih_coeffs[t] = {k * e_scale, a3, (a2 < 0.0) ? 3.14159265358979323846 : 0.0};
        } else {
          // `dihedral_style charmm`: id K n d(deg) [weight]
          dih_coeffs[t] = {k * e_scale, a2, a3 * kDegToRad};
        }
      }
    } else if (section == "Atoms") {
      std::istringstream iss(trimmed);
      AtomRec r;
      if (atom_style_hint == "charge") {
        if (!(iss >> r.id >> r.type >> r.q >> r.x >> r.y >> r.z)) {
          throw std::runtime_error("Failed to parse Atoms (charge) line: " + trimmed);
        }
      } else if (atom_style_hint == "full") {
        int32_t mol = 0;
        if (!(iss >> r.id >> mol >> r.type >> r.q >> r.x >> r.y >> r.z)) {
          throw std::runtime_error("Failed to parse Atoms (full) line: " + trimmed);
        }
      } else if (atom_style_hint == "molecular") {
        int32_t mol = 0;
        if (!(iss >> r.id >> mol >> r.type >> r.x >> r.y >> r.z)) {
          throw std::runtime_error("Failed to parse Atoms (molecular) line: " + trimmed);
        }
      } else {
        if (!(iss >> r.id >> r.type >> r.x >> r.y >> r.z)) {
          throw std::runtime_error("Failed to parse Atoms (atomic) line: " + trimmed);
        }
      }
      atoms.push_back(r);
    } else if (section == "Velocities") {
      std::istringstream iss(trimmed);
      VelRec v;
      if (iss >> v.id >> v.vx >> v.vy >> v.vz) vels.push_back(v);
    } else if (section == "Bonds") {
      std::istringstream iss(trimmed);
      int32_t bid = 0;
      BondRec b;
      if (iss >> bid >> b.type >> b.i >> b.j) bonds.push_back(b);
    } else if (section == "Angles") {
      std::istringstream iss(trimmed);
      int32_t aid = 0;
      AngleRec a;
      if (iss >> aid >> a.type >> a.i >> a.j >> a.k) angles.push_back(a);
    } else if (section == "Dihedrals") {
      std::istringstream iss(trimmed);
      int32_t did = 0;
      DihRec d;
      if (iss >> did >> d.type >> d.i >> d.j >> d.k >> d.l) dihs.push_back(d);
    }
  }

  if (sys.n_atoms <= 0 || static_cast<int32_t>(atoms.size()) != sys.n_atoms) {
    throw std::runtime_error("Atom count mismatch in " + path);
  }
  for (int a = 0; a < 3; ++a) {
    sys.box[a] = hi[a] - sys.lo[a];
    if (sys.box[a] <= 0.0) throw std::runtime_error("Invalid box length in " + path);
  }

  if (!explicit_elements.empty() && static_cast<int32_t>(explicit_elements.size()) != n_types) {
    throw std::runtime_error("elements count (" + std::to_string(explicit_elements.size()) +
                             ") != LAMMPS atom types (" + std::to_string(n_types) + ")");
  }

  // Register species in 1..n_types order so type t maps deterministically.
  std::vector<int32_t> lmp_to_sp(n_types + 1, 0);
  for (int32_t t = 1; t <= n_types; ++t) {
    std::string sym;
    if (!explicit_elements.empty()) sym = explicit_elements[t - 1];
    else if (!type_label[t].empty()) sym = type_label[t];
    else sym = symbol_from_mass(type_mass[t]);
    if (sym == "X") sym = "T" + std::to_string(t);
    lmp_to_sp[t] = sys.intern_species(sym);
  }

  std::sort(atoms.begin(), atoms.end(),
            [](const AtomRec& a, const AtomRec& b) { return a.id < b.id; });
  std::map<int32_t, int32_t> id_to_idx;
  sys.atom_ids.resize(sys.n_atoms);
  sys.atom_species.resize(sys.n_atoms);
  sys.masses.resize(sys.n_atoms);
  sys.positions.resize(static_cast<size_t>(sys.n_atoms) * 3);
  sys.charges.resize(sys.n_atoms, 0.0);
  sys.sigma.resize(sys.n_atoms, 0.0);
  sys.epsilon.resize(sys.n_atoms, 0.0);

  bool any_nb = false;
  for (int32_t i = 0; i < sys.n_atoms; ++i) {
    id_to_idx[atoms[i].id] = i;
    sys.atom_ids[i] = atoms[i].id;
    sys.atom_species[i] = lmp_to_sp[atoms[i].type];
    sys.masses[i] = type_mass[atoms[i].type];
    sys.positions[3 * i + 0] = atoms[i].x;
    sys.positions[3 * i + 1] = atoms[i].y;
    sys.positions[3 * i + 2] = atoms[i].z;
    sys.charges[i] = atoms[i].q;
    sys.epsilon[i] = pair_coeffs[atoms[i].type].first;
    sys.sigma[i] = pair_coeffs[atoms[i].type].second;
    if (sys.epsilon[i] > 0.0 || std::fabs(sys.charges[i]) > 0.0) any_nb = true;
  }

  if (static_cast<int32_t>(vels.size()) == sys.n_atoms) {
    std::sort(vels.begin(), vels.end(),
              [](const VelRec& a, const VelRec& b) { return a.id < b.id; });
    sys.velocities.resize(static_cast<size_t>(sys.n_atoms) * 3);
    for (int32_t i = 0; i < sys.n_atoms; ++i) {
      sys.velocities[3 * i + 0] = vels[i].vx * v_scale;
      sys.velocities[3 * i + 1] = vels[i].vy * v_scale;
      sys.velocities[3 * i + 2] = vels[i].vz * v_scale;
    }
  }

  std::vector<std::pair<int32_t, int32_t>> bond_edges;
  for (const auto& b : bonds) {
    if (b.type >= 1 && b.type <= n_bond_types) {
      int32_t u = id_to_idx.at(b.i), v = id_to_idx.at(b.j);
      sys.bond_atoms.push_back(u);
      sys.bond_atoms.push_back(v);
      sys.bond_params.push_back(bond_coeffs[b.type].first);
      sys.bond_params.push_back(bond_coeffs[b.type].second);
      bond_edges.emplace_back(u, v);
      sys.has_topology = true;
    }
  }
  for (const auto& a : angles) {
    if (a.type >= 1 && a.type <= n_angle_types) {
      sys.angle_atoms.push_back(id_to_idx.at(a.i));
      sys.angle_atoms.push_back(id_to_idx.at(a.j));
      sys.angle_atoms.push_back(id_to_idx.at(a.k));
      sys.angle_params.push_back(angle_coeffs[a.type].first);
      sys.angle_params.push_back(angle_coeffs[a.type].second);
      sys.has_topology = true;
    }
  }
  for (const auto& d : dihs) {
    if (d.type >= 1 && d.type <= n_dih_types) {
      sys.dihedral_atoms.push_back(id_to_idx.at(d.i));
      sys.dihedral_atoms.push_back(id_to_idx.at(d.j));
      sys.dihedral_atoms.push_back(id_to_idx.at(d.k));
      sys.dihedral_atoms.push_back(id_to_idx.at(d.l));
      sys.dihedral_params.push_back(dih_coeffs[d.type].k);
      sys.dihedral_params.push_back(dih_coeffs[d.type].n);
      sys.dihedral_params.push_back(dih_coeffs[d.type].phase);
      sys.has_topology = true;
    }
  }
  if (any_nb && !bond_coeffs.empty()) {
    sys.enable_nonbonded = true;
    sys.has_topology = true;
    std::set<std::pair<int32_t, int32_t>> excl_set;
    std::map<std::pair<int32_t, int32_t>, std::pair<double, double>> p14_map;
    fmt_detail::build_graph_exclusions(0, sys.n_atoms, 3, /*gen_pairs14=*/false, 0.0, 0.0,
                                       bond_edges, excl_set, p14_map);
    for (const auto& pr : excl_set) {
      sys.excl_pairs.push_back(pr.first);
      sys.excl_pairs.push_back(pr.second);
    }
  }
  return sys;
}

// ============================================================================
// 4. GROMACS `.gro` + optional `.top` Reader
// ============================================================================
inline SystemData read_gromacs(const std::string& gro_path, const std::string& top_path = "") {
  std::ifstream ifs(gro_path);
  if (!ifs) throw std::runtime_error("Failed to open GROMACS .gro file: " + gro_path);

  std::string title, nat_line;
  if (!std::getline(ifs, title) || !std::getline(ifs, nat_line)) {
    throw std::runtime_error("Invalid .gro header in: " + gro_path);
  }
  SystemData sys;
  sys.n_atoms = std::stoi(fmt_detail::trim_ws(nat_line));
  if (sys.n_atoms <= 0) throw std::runtime_error("Non-positive atom count in .gro: " + gro_path);

  sys.atom_species.resize(sys.n_atoms);
  sys.masses.resize(sys.n_atoms);
  sys.positions.resize(static_cast<size_t>(sys.n_atoms) * 3);
  sys.atom_ids.resize(sys.n_atoms);
  std::vector<double> tmp_vel(static_cast<size_t>(sys.n_atoms) * 3, 0.0);
  bool has_vel = false;

  for (int32_t i = 0; i < sys.n_atoms; ++i) {
    std::string line;
    if (!std::getline(ifs, line) || line.size() < 44) {
      throw std::runtime_error("Malformed .gro atom line at atom " + std::to_string(i));
    }
    // GROMACS fixed columns: [10..15) atom name, [20..28) x(nm), [28..36) y(nm), [36..44) z(nm)
    std::string aname = fmt_detail::trim_ws(line.substr(10, 5));
    // Infer chemical symbol from leading letters of atom name (e.g. "OW" -> "O", "HW1" -> "H", "CA" -> "C")
    std::string sym;
    if (!aname.empty() && std::isalpha(static_cast<unsigned char>(aname[0]))) {
      sym.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(aname[0]))));
      if (aname.size() >= 2 && std::islower(static_cast<unsigned char>(aname[1]))) {
        sym.push_back(aname[1]);
      }
    } else {
      sym = "C";
    }
    sys.atom_species[i] = sys.intern_species(sym);
    sys.masses[i] = element_mass(sym);
    sys.atom_ids[i] = i + 1;

    // Coordinates in nm -> Angstrom (* 10.0)
    sys.positions[3 * i + 0] = std::stod(line.substr(20, 8)) * 10.0;
    sys.positions[3 * i + 1] = std::stod(line.substr(28, 8)) * 10.0;
    sys.positions[3 * i + 2] = std::stod(line.substr(36, 8)) * 10.0;

    if (line.size() >= 68) {
      std::string vs = fmt_detail::trim_ws(line.substr(44));
      std::istringstream vss(vs);
      double vx = 0.0, vy = 0.0, vz = 0.0;
      if (vss >> vx >> vy >> vz) {
        // nm/ps -> Angstrom/ps (* 10.0)
        tmp_vel[3 * i + 0] = vx * 10.0;
        tmp_vel[3 * i + 1] = vy * 10.0;
        tmp_vel[3 * i + 2] = vz * 10.0;
        has_vel = true;
      }
    }
  }
  if (has_vel) sys.velocities = std::move(tmp_vel);

  std::string box_line;
  if (!std::getline(ifs, box_line)) throw std::runtime_error("Missing box line in .gro: " + gro_path);
  {
    std::istringstream bs(box_line);
    std::vector<double> bv;
    double v = 0.0;
    while (bs >> v) bv.push_back(v);
    if (bv.size() < 3) throw std::runtime_error("Invalid box line in .gro: " + gro_path);
    if (bv.size() >= 9) {
      // GROMACS .gro box order: v1x v2y v3z v1y v1z v2x v2z v3x v3y (nm -> Angstrom)
      double lat[3][3] = {
          {bv[0] * 10.0, bv[3] * 10.0, bv[4] * 10.0},
          {bv[5] * 10.0, bv[1] * 10.0, bv[6] * 10.0},
          {bv[7] * 10.0, bv[8] * 10.0, bv[2] * 10.0},
      };
      double rot_mat[3][3] = {};
      if (canonicalize_lattice_rows(lat, sys.box, sys.tilt, rot_mat)) {
        for (int32_t i = 0; i < sys.n_atoms; ++i) {
          const double x0 = sys.positions[3 * i + 0];
          const double y0 = sys.positions[3 * i + 1];
          const double z0 = sys.positions[3 * i + 2];
          sys.positions[3 * i + 0] =
              rot_mat[0][0] * x0 + rot_mat[0][1] * y0 + rot_mat[0][2] * z0;
          sys.positions[3 * i + 1] =
              rot_mat[1][0] * x0 + rot_mat[1][1] * y0 + rot_mat[1][2] * z0;
          sys.positions[3 * i + 2] =
              rot_mat[2][0] * x0 + rot_mat[2][1] * y0 + rot_mat[2][2] * z0;
          if (!sys.velocities.empty()) {
            const double vx0 = sys.velocities[3 * i + 0];
            const double vy0 = sys.velocities[3 * i + 1];
            const double vz0 = sys.velocities[3 * i + 2];
            sys.velocities[3 * i + 0] =
                rot_mat[0][0] * vx0 + rot_mat[0][1] * vy0 + rot_mat[0][2] * vz0;
            sys.velocities[3 * i + 1] =
                rot_mat[1][0] * vx0 + rot_mat[1][1] * vy0 + rot_mat[1][2] * vz0;
            sys.velocities[3 * i + 2] =
                rot_mat[2][0] * vx0 + rot_mat[2][1] * vy0 + rot_mat[2][2] * vz0;
          }
        }
      }
    } else {
      sys.box[0] = bv[0] * 10.0;
      sys.box[1] = bv[1] * 10.0;
      sys.box[2] = bv[2] * 10.0;
    }
  }

  if (top_path.empty()) return sys;

  // Parse GROMACS `.top` topology file.
  std::ifstream tfs(top_path);
  if (!tfs) throw std::runtime_error("Failed to open GROMACS .top file: " + top_path);

  struct AtomTypeDef {
    double mass = 12.011;
    double sigma_ang = 0.0;
    double eps_ev = 0.0;
  };
  struct MolAtom {
    std::string type;
    double q = 0.0;
    double mass = -1.0;
  };
  struct MolBond {
    int32_t i, j;
    double k_ev_a2, r0_a;
  };
  struct MolAngle {
    int32_t i, j, k;
    double k_ev_rad2, th0_rad;
  };
  struct MolDih {
    int32_t i, j, k, l;
    double k_ev, mult, phase_rad;
  };
  struct MolImp {
    int32_t i, j, k, l;
    double k_ev_rad2, psi0_rad;
  };
  struct MolSettle {
    int32_t ow;
    double doh_a, dhh_a;
  };
  struct MolType {
    int nrexcl = 3;
    std::vector<MolAtom> atoms;
    std::vector<MolBond> bonds;
    std::vector<MolBond> ub_bonds;
    std::vector<MolAngle> angles;
    std::vector<MolDih> dihs;
    std::vector<MolImp> impropers;
    std::vector<MolSettle> settles;
    std::vector<std::pair<int32_t, int32_t>> pairs14;
    std::vector<std::pair<int32_t, int32_t>> extra_excl;
  };

  int comb_rule_gmx = 2;
  bool gen_pairs = true;
  double fudge_lj = 0.5, fudge_qq = 0.8333333333333334;
  std::map<std::string, AtomTypeDef> atypes;
  std::map<std::string, MolType> moltypes;
  std::vector<std::pair<std::string, int32_t>> mol_instances;
  std::string sec;
  MolType* cur_mol = nullptr;

  std::string raw;
  while (std::getline(tfs, raw)) {
    std::string clean = fmt_detail::strip_hash_or_semi(raw, ';', '#');
    if (clean.empty()) continue;
    if (clean.front() == '[' && clean.back() == ']') {
      sec = fmt_detail::to_lower(fmt_detail::trim_ws(clean.substr(1, clean.size() - 2)));
      continue;
    }
    std::istringstream ls(clean);
    if (sec == "defaults") {
      int nbfunc = 1;
      std::string gp = "yes";
      ls >> nbfunc >> comb_rule_gmx >> gp >> fudge_lj >> fudge_qq;
      gen_pairs = (fmt_detail::to_lower(gp) == "yes");
    } else if (sec == "atomtypes") {
      // Supports both `name mass charge ptype sigma eps` and `name atnum mass charge ptype sigma eps`
      std::vector<std::string> tok;
      std::string w;
      while (ls >> w) tok.push_back(w);
      if (tok.size() >= 6) {
        size_t n = tok.size();
        double eps_kj = std::stod(tok[n - 1]);
        double sig_nm = std::stod(tok[n - 2]);
        // ptype is tok[n - 3], charge is tok[n - 4], mass is tok[n - 5]
        double mass = std::stod(tok[n - 5]);
        AtomTypeDef ad;
        ad.mass = mass;
        if (comb_rule_gmx == 1) {
          // C6, C12 in kJ/mol*nm^6 and kJ/mol*nm^12
          double c6 = sig_nm, c12 = eps_kj;
          if (c6 > 0.0 && c12 > 0.0) {
            ad.sigma_ang = std::pow(c12 / c6, 1.0 / 6.0) * 10.0;
            ad.eps_ev = (c6 * c6 / (4.0 * c12)) * kKjMolToEv;
          }
        } else {
          ad.sigma_ang = sig_nm * 10.0;
          ad.eps_ev = eps_kj * kKjMolToEv;
        }
        atypes[tok[0]] = ad;
      }
    } else if (sec == "moleculetype") {
      std::string mname;
      int nrex = 3;
      if (ls >> mname >> nrex) {
        cur_mol = &moltypes[mname];
        cur_mol->nrexcl = nrex;
      }
    } else if (sec == "atoms" && cur_mol) {
      int nr = 0, resnr = 0, cgnr = 0;
      std::string tp, resn, atomn;
      double q = 0.0, m = -1.0;
      if (ls >> nr >> tp >> resnr >> resn >> atomn >> cgnr >> q) {
        if (!(ls >> m)) m = -1.0;
        cur_mol->atoms.push_back({tp, q, m});
      }
    } else if (sec == "bonds" && cur_mol) {
      int32_t i = 0, j = 0, fn = 1;
      double b0_nm = 0.0, kb_kj_nm2 = 0.0;
      if (ls >> i >> j >> fn >> b0_nm >> kb_kj_nm2) {
        cur_mol->bonds.push_back({i - 1, j - 1, kb_kj_nm2 * kKjMolToEv / 100.0, b0_nm * 10.0});
      }
    } else if (sec == "angles" && cur_mol) {
      int32_t i = 0, j = 0, k = 0, fn = 1;
      double th0_deg = 0.0, kth_kj = 0.0;
      if (ls >> i >> j >> k >> fn >> th0_deg >> kth_kj) {
        cur_mol->angles.push_back({i - 1, j - 1, k - 1, kth_kj * kKjMolToEv, th0_deg * kDegToRad});
        if (fn == 5) {
          double rub_nm = 0.0, kub_kj_nm2 = 0.0;
          if (ls >> rub_nm >> kub_kj_nm2 && kub_kj_nm2 > 0.0) {
            cur_mol->ub_bonds.push_back(
                {i - 1, k - 1, kub_kj_nm2 * kKjMolToEv / 100.0, rub_nm * 10.0});
          }
        }
      }
    } else if (sec == "settles" && cur_mol) {
      int32_t ow = 0, fn = 1;
      double doh_nm = 0.0, dhh_nm = 0.0;
      if (ls >> ow >> fn >> doh_nm >> dhh_nm && doh_nm > 0.0 && dhh_nm > 0.0) {
        cur_mol->settles.push_back({ow - 1, doh_nm * 10.0, dhh_nm * 10.0});
      }
    } else if (sec == "dihedrals" && cur_mol) {
      int32_t i = 0, j = 0, k = 0, l = 0, fn = 1;
      if (ls >> i >> j >> k >> l >> fn) {
        if (fn == 2) {
          double psi0_deg = 0.0, kpsi_kj = 0.0;
          if (ls >> psi0_deg >> kpsi_kj) {
            cur_mol->impropers.push_back(
                {i - 1, j - 1, k - 1, l - 1, kpsi_kj * kKjMolToEv, psi0_deg * kDegToRad});
          }
        } else if (fn == 1 || fn == 4 || fn == 9) {
          double phi0_deg = 0.0, kd_kj = 0.0, mult = 1.0;
          if (ls >> phi0_deg >> kd_kj >> mult) {
            cur_mol->dihs.push_back(
                {i - 1, j - 1, k - 1, l - 1, kd_kj * kKjMolToEv, mult, phi0_deg * kDegToRad});
          }
        } else if (fn == 3) {
          // Ryckaert-Bellemans V_RB(phi_gmx) = sum_{m=0}^5 C_m cos^m(psi), psi = phi - pi
          // Convert exact powers of cos(phi) into periodic cosine terms E = k * (1 + cos(n*phi - phase))
          // up to irrelevant constant energy offset, or exact Fourier terms:
          double c[6] = {};
          for (int m = 0; m < 6; ++m) ls >> c[m];
          // In IUPAC cis=0 convention: cos(psi) = -cos(phi).
          // Let x = cos(phi): V(phi) = c0 - c1*x + c2*x^2 - c3*x^3 + c4*x^4 - c5*x^5
          // Using Chebyshev identities:
          //   x = cos(phi)
          //   x^2 = (1 + cos(2phi))/2
          //   x^3 = (3cos(phi) + cos(3phi))/4
          //   x^4 = (3 + 4cos(2phi) + cos(4phi))/8
          //   x^5 = (10cos(phi) + 5cos(3phi) + cos(5phi))/16
          const double f1 = -c[1] - 0.75 * c[3] - 0.625 * c[5];
          const double f2 = 0.5 * c[2] + 0.5 * c[4];
          const double f3 = -0.25 * c[3] - 0.3125 * c[5];
          const double f4 = 0.125 * c[4];
          const double f5 = -0.0625 * c[5];
          const double fs[6] = {0.0, f1, f2, f3, f4, f5};
          for (int n = 1; n <= 5; ++n) {
            if (std::fabs(fs[n]) > 1e-12) {
              const double k_ev = std::fabs(fs[n]) * kKjMolToEv;
              const double ph = (fs[n] >= 0.0) ? 0.0 : 3.14159265358979323846;
              cur_mol->dihs.push_back({i - 1, j - 1, k - 1, l - 1, k_ev, static_cast<double>(n), ph});
            }
          }
        }
      }
    } else if (sec == "pairs" && cur_mol) {
      int32_t i = 0, j = 0, fn = 1;
      if (ls >> i >> j >> fn) {
        cur_mol->pairs14.emplace_back(std::min(i - 1, j - 1), std::max(i - 1, j - 1));
      }
    } else if (sec == "exclusions" && cur_mol) {
      int32_t i = 0, j = 0;
      if (ls >> i) {
        while (ls >> j) {
          if (i != j) {
            cur_mol->extra_excl.emplace_back(std::min(i - 1, j - 1), std::max(i - 1, j - 1));
          }
        }
      }
    } else if (sec == "molecules") {
      std::string mname;
      int32_t count = 0;
      if (ls >> mname >> count && count > 0) mol_instances.emplace_back(mname, count);
    }
  }

  // Instantiate molecules across the system.
  sys.comb_rule = (comb_rule_gmx == 3) ? GMD_COMB_RULE_GEOMETRIC : GMD_COMB_RULE_LORENTZ_BERTHELOT;
  sys.charges.assign(sys.n_atoms, 0.0);
  sys.sigma.assign(sys.n_atoms, 0.0);
  sys.epsilon.assign(sys.n_atoms, 0.0);
  sys.has_topology = true;
  sys.enable_nonbonded = true;

  std::set<std::pair<int32_t, int32_t>> excl_set;
  std::map<std::pair<int32_t, int32_t>, std::pair<double, double>> p14_map;

  int32_t offset = 0;
  for (const auto& inst : mol_instances) {
    const auto it = moltypes.find(inst.first);
    if (it == moltypes.end()) {
      throw std::runtime_error("Undefined moleculetype '" + inst.first + "' in " + top_path);
    }
    const MolType& mt = it->second;
    const int32_t nat_m = static_cast<int32_t>(mt.atoms.size());
    for (int32_t rep = 0; rep < inst.second; ++rep) {
      if (offset + nat_m > sys.n_atoms) {
        throw std::runtime_error("GROMACS [ molecules ] atom count exceeds .gro atom count");
      }
      for (int32_t a = 0; a < nat_m; ++a) {
        const auto& ma = mt.atoms[a];
        const auto at_it = atypes.find(ma.type);
        if (at_it != atypes.end()) {
          sys.masses[offset + a] = (ma.mass > 0.0) ? ma.mass : at_it->second.mass;
          sys.sigma[offset + a] = at_it->second.sigma_ang;
          sys.epsilon[offset + a] = at_it->second.eps_ev;
        } else if (ma.mass > 0.0) {
          sys.masses[offset + a] = ma.mass;
        }
        sys.charges[offset + a] = ma.q;
        std::string sym = symbol_from_mass(sys.masses[offset + a]);
        if (sym != "X") sys.atom_species[offset + a] = sys.intern_species(sym);
      }

      std::vector<std::pair<int32_t, int32_t>> local_bonds;
      for (const auto& b : mt.bonds) {
        sys.bond_atoms.push_back(offset + b.i);
        sys.bond_atoms.push_back(offset + b.j);
        sys.bond_params.push_back(b.k_ev_a2);
        sys.bond_params.push_back(b.r0_a);
        local_bonds.emplace_back(offset + b.i, offset + b.j);
      }
      for (const auto& ag : mt.angles) {
        sys.angle_atoms.push_back(offset + ag.i);
        sys.angle_atoms.push_back(offset + ag.j);
        sys.angle_atoms.push_back(offset + ag.k);
        sys.angle_params.push_back(ag.k_ev_rad2);
        sys.angle_params.push_back(ag.th0_rad);
      }
      for (const auto& dh : mt.dihs) {
        sys.dihedral_atoms.push_back(offset + dh.i);
        sys.dihedral_atoms.push_back(offset + dh.j);
        sys.dihedral_atoms.push_back(offset + dh.k);
        sys.dihedral_atoms.push_back(offset + dh.l);
        sys.dihedral_params.push_back(dh.k_ev);
        sys.dihedral_params.push_back(dh.mult);
        sys.dihedral_params.push_back(dh.phase_rad);
      }
      for (const auto& ub : mt.ub_bonds) {
        sys.ub_atoms.push_back(offset + ub.i);
        sys.ub_atoms.push_back(offset + ub.j);
        sys.ub_params.push_back(ub.k_ev_a2);
        sys.ub_params.push_back(ub.r0_a);
      }
      for (const auto& imp : mt.impropers) {
        sys.improper_atoms.push_back(offset + imp.i);
        sys.improper_atoms.push_back(offset + imp.j);
        sys.improper_atoms.push_back(offset + imp.k);
        sys.improper_atoms.push_back(offset + imp.l);
        sys.improper_params.push_back(imp.k_ev_rad2);
        sys.improper_params.push_back(imp.psi0_rad);
      }
      for (const auto& st : mt.settles) {
        const int32_t ow = offset + st.ow;
        const int32_t h1 = ow + 1, h2 = ow + 2;
        if (h2 < offset + nat_m) {
          sys.settle_atoms.push_back(ow);
          sys.settle_atoms.push_back(h1);
          sys.settle_atoms.push_back(h2);
          sys.settle_params.push_back(st.doh_a);
          sys.settle_params.push_back(st.dhh_a);
          excl_set.insert({std::min(ow, h1), std::max(ow, h1)});
          excl_set.insert({std::min(ow, h2), std::max(ow, h2)});
          excl_set.insert({std::min(h1, h2), std::max(h1, h2)});
        }
      }
      for (const auto& p : mt.pairs14) {
        std::pair<int32_t, int32_t> key{offset + p.first, offset + p.second};
        excl_set.insert(key);
        p14_map[key] = {fudge_lj, fudge_qq};
      }
      for (const auto& ex : mt.extra_excl) {
        excl_set.insert({offset + ex.first, offset + ex.second});
      }
      fmt_detail::build_graph_exclusions(offset, offset + nat_m, mt.nrexcl,
                                         gen_pairs && mt.pairs14.empty(), fudge_lj, fudge_qq,
                                         local_bonds, excl_set, p14_map);
      offset += nat_m;
    }
  }
  if (offset != sys.n_atoms) {
    throw std::runtime_error("GROMACS [ molecules ] total atoms (" + std::to_string(offset) +
                             ") != .gro atoms (" + std::to_string(sys.n_atoms) + ")");
  }

  for (const auto& ex : excl_set) {
    sys.excl_pairs.push_back(ex.first);
    sys.excl_pairs.push_back(ex.second);
  }
  for (const auto& kv : p14_map) {
    sys.pairs14_atoms.push_back(kv.first.first);
    sys.pairs14_atoms.push_back(kv.first.second);
    sys.pairs14_scales.push_back(kv.second.first);
    sys.pairs14_scales.push_back(kv.second.second);
  }
  return sys;
}

// ============================================================================
// 5. AMBER7 `prmtop` + `inpcrd` / `.rst7` Reader
// ============================================================================
inline SystemData read_amber(const std::string& prmtop_path, const std::string& inpcrd_path) {
  std::ifstream pfs(prmtop_path);
  if (!pfs) throw std::runtime_error("Failed to open AMBER prmtop: " + prmtop_path);

  std::map<std::string, std::vector<std::string>> sections;
  std::string cur_flag;
  int fixed_width = 0;
  std::string line;
  while (std::getline(pfs, line)) {
    if (line.rfind("%VERSION", 0) == 0 || line.rfind("%COMMENT", 0) == 0) continue;
    if (line.rfind("%FLAG", 0) == 0) {
      cur_flag = fmt_detail::trim_ws(line.substr(5));
      fixed_width = 0;
      continue;
    }
    if (line.rfind("%FORMAT", 0) == 0) {
      // Check e.g. %FORMAT(20a4) fixed-width string records (which may lack spaces!)
      std::string f = fmt_detail::to_lower(line);
      auto a_pos = f.find('a');
      auto r_pos = f.find(')');
      if (a_pos != std::string::npos && r_pos != std::string::npos && r_pos > a_pos + 1) {
        try {
          fixed_width = std::stoi(f.substr(a_pos + 1, r_pos - a_pos - 1));
        } catch (...) {
          fixed_width = 0;
        }
      }
      continue;
    }
    if (cur_flag.empty()) continue;
    auto& dst = sections[cur_flag];
    if (fixed_width > 0) {
      std::string clean = line;
      while (!clean.empty() && (clean.back() == '\r' || clean.back() == '\n')) clean.pop_back();
      for (size_t pos = 0; pos < clean.size(); pos += static_cast<size_t>(fixed_width)) {
        std::string item = fmt_detail::trim_ws(clean.substr(pos, fixed_width));
        if (!item.empty()) dst.push_back(item);
      }
    } else {
      std::istringstream iss(line);
      std::string tok;
      while (iss >> tok) dst.push_back(tok);
    }
  }

  auto get_ints = [&](const std::string& flag) -> std::vector<int32_t> {
    std::vector<int32_t> out;
    auto it = sections.find(flag);
    if (it != sections.end()) {
      out.reserve(it->second.size());
      for (const auto& s : it->second) out.push_back(std::stoi(s));
    }
    return out;
  };
  auto get_dbls = [&](const std::string& flag) -> std::vector<double> {
    std::vector<double> out;
    auto it = sections.find(flag);
    if (it != sections.end()) {
      out.reserve(it->second.size());
      for (const auto& s : it->second) {
        std::string t = s;
        for (char& c : t) {
          if (c == 'D' || c == 'd') c = 'E';
        }
        out.push_back(std::stod(t));
      }
    }
    return out;
  };

  auto ptrs = get_ints("POINTERS");
  if (ptrs.size() < 16) throw std::runtime_error("Invalid POINTERS in AMBER prmtop: " + prmtop_path);
  const int32_t natom = ptrs[0];
  const int32_t ntypes = ptrs[1];

  SystemData sys;
  sys.n_atoms = natom;
  sys.has_topology = true;
  sys.enable_nonbonded = true;
  sys.comb_rule = GMD_COMB_RULE_LORENTZ_BERTHELOT;

  auto masses = get_dbls("MASS");
  auto charges = get_dbls("CHARGE");
  auto atnums = get_ints("ATOMIC_NUMBER");
  auto atidx = get_ints("ATOM_TYPE_INDEX");
  auto nbidx = get_ints("NONBONDED_PARM_INDEX");
  auto lj_a = get_dbls("LENNARD_JONES_ACOEF");
  auto lj_b = get_dbls("LENNARD_JONES_BCOEF");

  sys.masses.assign(natom, 12.011);
  sys.charges.assign(natom, 0.0);
  sys.atom_species.resize(natom);
  sys.atom_ids.resize(natom);
  sys.sigma.assign(natom, 0.0);
  sys.epsilon.assign(natom, 0.0);

  // Extract full (ntypes x ntypes) (sigma, epsilon) matrix from LENNARD_JONES_ACOEF/BCOEF,
  // enabling pair-specific NBFix overrides whenever any off-diagonal pair deviates from LB.
  std::vector<double> type_sig(ntypes + 1, 0.0), type_eps(ntypes + 1, 0.0);
  std::vector<double> lj_sig_mat(static_cast<size_t>(ntypes) * ntypes, 0.0);
  std::vector<double> lj_eps_mat(static_cast<size_t>(ntypes) * ntypes, 0.0);
  for (int32_t t1 = 1; t1 <= ntypes; ++t1) {
    for (int32_t t2 = 1; t2 <= ntypes; ++t2) {
      const int32_t flat = (t1 - 1) * ntypes + (t2 - 1);
      if (flat < static_cast<int32_t>(nbidx.size())) {
        const int32_t pidx = nbidx[flat];
        if (pidx > 0 && pidx <= static_cast<int32_t>(lj_a.size()) &&
            pidx <= static_cast<int32_t>(lj_b.size())) {
          const double A = lj_a[pidx - 1];
          const double B = lj_b[pidx - 1];
          if (A > 0.0 && B > 0.0) {
            const double sig_ij = std::pow(A / B, 1.0 / 6.0);
            const double eps_ij = (B * B / (4.0 * A)) * kKcalMolToEv;
            lj_sig_mat[static_cast<size_t>(t1 - 1) * ntypes + (t2 - 1)] = sig_ij;
            lj_eps_mat[static_cast<size_t>(t1 - 1) * ntypes + (t2 - 1)] = eps_ij;
            if (t1 == t2) {
              type_sig[t1] = sig_ij;
              type_eps[t1] = eps_ij;
            }
          }
        }
      }
    }
  }
  bool has_nbfix = false;
  for (int32_t t1 = 0; t1 < ntypes && !has_nbfix; ++t1) {
    for (int32_t t2 = t1 + 1; t2 < ntypes; ++t2) {
      const double s_lb = 0.5 * (type_sig[t1 + 1] + type_sig[t2 + 1]);
      const double e_lb =
          std::sqrt(std::max(type_eps[t1 + 1], 0.0) * std::max(type_eps[t2 + 1], 0.0));
      const size_t idx = static_cast<size_t>(t1) * ntypes + t2;
      if (std::fabs(lj_sig_mat[idx] - s_lb) > 1e-8 * std::max(1.0, s_lb) ||
          std::fabs(lj_eps_mat[idx] - e_lb) > 1e-8 * std::max(1.0, e_lb)) {
        has_nbfix = true;
        break;
      }
    }
  }
  std::vector<int32_t> atom_lj_types(natom, 0);

  for (int32_t i = 0; i < natom; ++i) {
    sys.atom_ids[i] = i + 1;
    if (i < static_cast<int32_t>(masses.size())) sys.masses[i] = masses[i];
    if (i < static_cast<int32_t>(charges.size())) sys.charges[i] = charges[i] / kAmberChargeScale;
    std::string sym = (i < static_cast<int32_t>(atnums.size()) && atnums[i] > 0)
                          ? symbol_from_z(atnums[i])
                          : symbol_from_mass(sys.masses[i]);
    if (sym == "X") sym = "C";
    sys.atom_species[i] = sys.intern_species(sym);
    if (i < static_cast<int32_t>(atidx.size()) && atidx[i] >= 1 && atidx[i] <= ntypes) {
      sys.sigma[i] = type_sig[atidx[i]];
      sys.epsilon[i] = type_eps[atidx[i]];
      atom_lj_types[i] = atidx[i] - 1;
    }
  }
  if (has_nbfix && ntypes > 0) {
    sys.n_lj_types = ntypes;
    sys.atom_lj_types = std::move(atom_lj_types);
    sys.lj_sigma_table = std::move(lj_sig_mat);
    sys.lj_epsilon_table = std::move(lj_eps_mat);
  }

  // Bonds (AMBER E = K * (r - r0)^2 -> k_gmd = 2 * K * kcal2eV; atom pointers are 3 * idx)
  auto b_k = get_dbls("BOND_FORCE_CONSTANT");
  auto b_r0 = get_dbls("BOND_EQUIL_VALUE");
  for (const char* sec_b : {"BONDS_INC_HYDROGEN", "BONDS_WITHOUT_HYDROGEN"}) {
    auto rec = get_ints(sec_b);
    for (size_t m = 0; m + 2 < rec.size(); m += 3) {
      int32_t i = rec[m] / 3, j = rec[m + 1] / 3, ic = rec[m + 2] - 1;
      if (ic >= 0 && ic < static_cast<int32_t>(b_k.size())) {
        sys.bond_atoms.push_back(i);
        sys.bond_atoms.push_back(j);
        sys.bond_params.push_back(2.0 * b_k[ic] * kKcalMolToEv);
        sys.bond_params.push_back(b_r0[ic]);
      }
    }
  }

  // Angles (AMBER E = K * (theta - theta0)^2 -> k_gmd = 2 * K * kcal2eV; theta0 already in radians!)
  auto a_k = get_dbls("ANGLE_FORCE_CONSTANT");
  auto a_th0 = get_dbls("ANGLE_EQUIL_VALUE");
  for (const char* sec_a : {"ANGLES_INC_HYDROGEN", "ANGLES_WITHOUT_HYDROGEN"}) {
    auto rec = get_ints(sec_a);
    for (size_t m = 0; m + 3 < rec.size(); m += 4) {
      int32_t i = rec[m] / 3, j = rec[m + 1] / 3, k = rec[m + 2] / 3, ic = rec[m + 3] - 1;
      if (ic >= 0 && ic < static_cast<int32_t>(a_k.size())) {
        sys.angle_atoms.push_back(i);
        sys.angle_atoms.push_back(j);
        sys.angle_atoms.push_back(k);
        sys.angle_params.push_back(2.0 * a_k[ic] * kKcalMolToEv);
        sys.angle_params.push_back(a_th0[ic]);
      }
    }
  }

  // Dihedrals + AMBER explicit 1-4 pairs (k_raw >= 0 && l_raw >= 0 contributes a 1-4 pair!)
  auto d_k = get_dbls("DIHEDRAL_FORCE_CONSTANT");
  auto d_per = get_dbls("DIHEDRAL_PERIODICITY");
  auto d_ph = get_dbls("DIHEDRAL_PHASE");
  auto scee_vec = get_dbls("SCEE_SCALE_FACTOR");
  auto scnb_vec = get_dbls("SCNB_SCALE_FACTOR");

  std::set<std::pair<int32_t, int32_t>> excl_set;
  std::map<std::pair<int32_t, int32_t>, std::pair<double, double>> p14_map;

  for (const char* sec_d : {"DIHEDRALS_INC_HYDROGEN", "DIHEDRALS_WITHOUT_HYDROGEN"}) {
    auto rec = get_ints(sec_d);
    for (size_t m = 0; m + 4 < rec.size(); m += 5) {
      int32_t i = rec[m] / 3;
      int32_t j = rec[m + 1] / 3;
      int32_t k_raw = rec[m + 2];
      int32_t l_raw = rec[m + 3];
      int32_t k = std::abs(k_raw) / 3;
      int32_t l = std::abs(l_raw) / 3;
      int32_t ic = rec[m + 4] - 1;
      if (ic >= 0 && ic < static_cast<int32_t>(d_k.size())) {
        sys.dihedral_atoms.push_back(i);
        sys.dihedral_atoms.push_back(j);
        sys.dihedral_atoms.push_back(k);
        sys.dihedral_atoms.push_back(l);
        sys.dihedral_params.push_back(d_k[ic] * kKcalMolToEv);
        sys.dihedral_params.push_back(std::fabs(d_per[ic]));
        sys.dihedral_params.push_back(d_ph[ic]);

        if (k_raw >= 0 && l_raw >= 0 && i != l) {
          const double scee =
              (ic < static_cast<int32_t>(scee_vec.size()) && scee_vec[ic] != 0.0) ? scee_vec[ic]
                                                                                  : 1.2;
          const double scnb =
              (ic < static_cast<int32_t>(scnb_vec.size()) && scnb_vec[ic] != 0.0) ? scnb_vec[ic]
                                                                                  : 2.0;
          std::pair<int32_t, int32_t> key{std::min(i, l), std::max(i, l)};
          excl_set.insert(key);
          p14_map[key] = {1.0 / scnb, 1.0 / scee};
        }
      }
    }
  }

  // AMBER excluded-atom list (includes 1-2, 1-3, and 1-4 partners; 0 is dummy sentinel for isolated atoms)
  auto n_excl = get_ints("NUMBER_EXCLUDED_ATOMS");
  auto excl_list = get_ints("EXCLUDED_ATOMS_LIST");
  int32_t ptr = 0;
  for (int32_t i = 0; i < natom && i < static_cast<int32_t>(n_excl.size()); ++i) {
    int32_t cnt = n_excl[i];
    for (int32_t c = 0; c < cnt && ptr < static_cast<int32_t>(excl_list.size()); ++c, ++ptr) {
      int32_t j1 = excl_list[ptr];
      if (j1 > 0) {
        int32_t j = j1 - 1;
        if (i != j) excl_set.insert({std::min(i, j), std::max(i, j)});
      }
    }
  }

  for (const auto& ex : excl_set) {
    sys.excl_pairs.push_back(ex.first);
    sys.excl_pairs.push_back(ex.second);
  }
  for (const auto& kv : p14_map) {
    sys.pairs14_atoms.push_back(kv.first.first);
    sys.pairs14_atoms.push_back(kv.first.second);
    sys.pairs14_scales.push_back(kv.second.first);
    sys.pairs14_scales.push_back(kv.second.second);
  }

  // Optional Chamber Urey-Bradley & harmonic impropers (1-based indices)
  {
    auto ub_rec = get_ints("CHARMM_UREY_BRADLEY");
    auto ub_k = get_dbls("CHARMM_UREY_BRADLEY_FORCE_CONSTANT");
    auto ub_r0 = get_dbls("CHARMM_UREY_BRADLEY_EQUIL_VALUE");
    for (size_t m = 0; m + 2 < ub_rec.size(); m += 3) {
      int32_t iu = ub_rec[m] - 1, ku = ub_rec[m + 1] - 1, icu = ub_rec[m + 2] - 1;
      if (icu >= 0 && icu < static_cast<int32_t>(ub_k.size()) &&
          icu < static_cast<int32_t>(ub_r0.size())) {
        sys.ub_atoms.push_back(iu);
        sys.ub_atoms.push_back(ku);
        sys.ub_params.push_back(2.0 * ub_k[icu] * kKcalMolToEv);
        sys.ub_params.push_back(ub_r0[icu]);
      }
    }
    auto imp_rec = get_ints("CHARMM_IMPROPERS");
    auto imp_k = get_dbls("CHARMM_IMPROPER_FORCE_CONSTANT");
    auto imp_ph = get_dbls("CHARMM_IMPROPER_PHASE");
    for (size_t m = 0; m + 4 < imp_rec.size(); m += 5) {
      int32_t i0 = imp_rec[m] - 1, j0 = imp_rec[m + 1] - 1, k0 = imp_rec[m + 2] - 1,
              l0 = imp_rec[m + 3] - 1, icm = imp_rec[m + 4] - 1;
      if (icm >= 0 && icm < static_cast<int32_t>(imp_k.size()) &&
          icm < static_cast<int32_t>(imp_ph.size())) {
        sys.improper_atoms.push_back(i0);
        sys.improper_atoms.push_back(j0);
        sys.improper_atoms.push_back(k0);
        sys.improper_atoms.push_back(l0);
        sys.improper_params.push_back(2.0 * imp_k[icm] * kKcalMolToEv);
        sys.improper_params.push_back(imp_ph[icm]);
      }
    }
  }

  // Optional AMBER ff19SB (`CMAP_*`) or Chamber (`CHARMM_CMAP_*`) 2D backbone CMAP grids
  {
    std::string cmap_prefix;
    if (sections.count("CHARMM_CMAP_COUNT")) {
      cmap_prefix = "CHARMM_CMAP_";
    } else if (sections.count("CMAP_COUNT")) {
      cmap_prefix = "CMAP_";
    }
    if (!cmap_prefix.empty()) {
      auto cmap_cnt = get_ints(cmap_prefix + "COUNT");
      auto cmap_res = get_ints(cmap_prefix + "RESOLUTION");
      auto cmap_idx = get_ints(cmap_prefix + "INDEX");
      int32_t n_tabs = (cmap_cnt.size() >= 2) ? cmap_cnt[1] : static_cast<int32_t>(cmap_res.size());
      if (n_tabs > 0 && static_cast<int32_t>(cmap_res.size()) >= n_tabs) {
        const int32_t gdim = cmap_res[0];
        for (int32_t t = 1; t < n_tabs; ++t) {
          if (cmap_res[t] != gdim) {
            throw std::runtime_error("AMBER prmtop CMAP tables must share uniform grid resolution");
          }
        }
        sys.n_cmap_tables = n_tabs;
        sys.cmap_grid_dim = gdim;
        sys.cmap_tables.reserve(static_cast<size_t>(n_tabs) * gdim * gdim);
        for (int32_t t = 1; t <= n_tabs; ++t) {
          char buf[16];
          std::snprintf(buf, sizeof(buf), "%02d", t);
          std::string key_pad = cmap_prefix + "PARAMETER_" + buf;
          std::string key_raw = cmap_prefix + "PARAMETER_" + std::to_string(t);
          auto vals_t = get_dbls(sections.count(key_pad) ? key_pad : key_raw);
          if (static_cast<int32_t>(vals_t.size()) != gdim * gdim) {
            throw std::runtime_error("AMBER prmtop " + key_pad + " size mismatch");
          }
          for (double v : vals_t) sys.cmap_tables.push_back(v * kKcalMolToEv);
        }
        for (size_t m = 0; m + 5 < cmap_idx.size(); m += 6) {
          int32_t a1 = cmap_idx[m] - 1, a2 = cmap_idx[m + 1] - 1, a3 = cmap_idx[m + 2] - 1,
                  a4 = cmap_idx[m + 3] - 1, a5 = cmap_idx[m + 4] - 1, mid = cmap_idx[m + 5] - 1;
          if (mid >= 0 && mid < n_tabs) {
            sys.cmap_atoms.insert(sys.cmap_atoms.end(), {a1, a2, a3, a4, a2, a3, a4, a5, mid});
          }
        }
      }
    }
  }

  // Read AMBER ASCII inpcrd / rst7 coordinates (+ optional velocities + optional periodic box)
  std::ifstream cfs(inpcrd_path);
  if (!cfs) throw std::runtime_error("Failed to open AMBER inpcrd: " + inpcrd_path);
  std::string title, hdr;
  if (!std::getline(cfs, title) || !std::getline(cfs, hdr)) {
    throw std::runtime_error("Invalid AMBER inpcrd header: " + inpcrd_path);
  }
  int32_t crd_natom = 0;
  {
    std::istringstream hs(hdr);
    hs >> crd_natom;
  }
  if (crd_natom != natom) {
    throw std::runtime_error("AMBER inpcrd atom count (" + std::to_string(crd_natom) +
                             ") != prmtop (" + std::to_string(natom) + ")");
  }
  std::vector<double> vals;
  vals.reserve(static_cast<size_t>(natom) * 6 + 6);
  double val = 0.0;
  while (cfs >> val) vals.push_back(val);
  if (static_cast<int32_t>(vals.size()) < 3 * natom) {
    throw std::runtime_error("Truncated coordinates in AMBER inpcrd: " + inpcrd_path);
  }

  sys.positions.assign(vals.begin(), vals.begin() + 3 * natom);
  size_t rem = vals.size() - static_cast<size_t>(3 * natom);
  if (rem >= static_cast<size_t>(3 * natom)) {
    sys.velocities.resize(static_cast<size_t>(3 * natom));
    for (int32_t k = 0; k < 3 * natom; ++k) {
      sys.velocities[k] = vals[3 * natom + k] * 20.455;
    }
    rem -= static_cast<size_t>(3 * natom);
  }
  if (rem >= 3) {
    size_t boff = vals.size() - rem;
    if (rem >= 6) {
      cell_from_lengths_angles(vals[boff + 0], vals[boff + 1], vals[boff + 2],
                               vals[boff + 3], vals[boff + 4], vals[boff + 5],
                               sys.box, sys.tilt);
    } else {
      sys.box[0] = vals[boff + 0];
      sys.box[1] = vals[boff + 1];
      sys.box[2] = vals[boff + 2];
    }
    sys.pbc[0] = sys.pbc[1] = sys.pbc[2] = 1;
  } else {
    // Non-periodic vacuum AMBER system
    double min_c[3] = {1e30, 1e30, 1e30}, max_c[3] = {-1e30, -1e30, -1e30};
    for (int32_t i = 0; i < natom; ++i) {
      for (int a = 0; a < 3; ++a) {
        min_c[a] = std::min(min_c[a], sys.positions[3 * i + a]);
        max_c[a] = std::max(max_c[a], sys.positions[3 * i + a]);
      }
    }
    sys.pbc[0] = sys.pbc[1] = sys.pbc[2] = 0;
    for (int a = 0; a < 3; ++a) {
      sys.lo[a] = min_c[a] - 25.0;
      sys.box[a] = std::max(50.0, (max_c[a] - min_c[a]) + 50.0);
    }
  }
  return sys;
}

// Auto-detecting unified structure + topology loader.
inline SystemData load_system_auto(
    const std::string& path,
    const std::string& topology_path = "",
    const std::vector<std::string>& elements = {},
    const std::string& format_hint = "") {
  std::string fmt = fmt_detail::to_lower(format_hint);
  std::string low = fmt_detail::to_lower(path);
  std::string base = low;
  auto slash = base.find_last_of("/\\");
  if (slash != std::string::npos) base = base.substr(slash + 1);

  if (fmt.empty()) {
    if (fmt_detail::ends_with(low, ".xyz") || fmt_detail::ends_with(low, ".extxyz")) fmt = "extxyz";
    else if (fmt_detail::ends_with(low, ".gro")) fmt = "gromacs";
    else if (fmt_detail::ends_with(low, ".prmtop") || fmt_detail::ends_with(low, ".parm7"))
      fmt = "amber_prmtop";
    else if (fmt_detail::ends_with(low, ".inpcrd") || fmt_detail::ends_with(low, ".rst7") ||
             fmt_detail::ends_with(low, ".crd"))
      fmt = "amber_crd";
    else if (base == "poscar" || base == "contcar" || fmt_detail::ends_with(low, ".vasp") ||
             fmt_detail::ends_with(low, ".poscar"))
      fmt = "poscar";
    else
      fmt = "lammps_data";
  }

  if (fmt == "extxyz" || fmt == "xyz") return read_extxyz(path);
  if (fmt == "poscar" || fmt == "vasp") return read_poscar(path);
  if (fmt == "gromacs" || fmt == "gro") return read_gromacs(path, topology_path);
  if (fmt == "amber_prmtop") {
    if (topology_path.empty()) {
      throw std::runtime_error("AMBER prmtop requires coordinates path (`coordinates` / `topology`)");
    }
    return read_amber(path, topology_path);
  }
  if (fmt == "amber_crd" || fmt == "amber") {
    if (topology_path.empty()) {
      throw std::runtime_error("AMBER inpcrd requires prmtop topology path (`topology`)");
    }
    return read_amber(topology_path, path);
  }
  return read_lammps_data(path, elements);
}

// ============================================================================
// 6. Trajectory Writers (.extxyz and binary CHARMM/NAMD/VMD .dcd)
// ============================================================================
class TrajectoryWriter {
 public:
  TrajectoryWriter(const std::string& path, int32_t n_atoms, double dt_fs, bool append)
      : path_(path), n_atoms_(n_atoms), dt_fs_(dt_fs) {
    is_dcd_ = fmt_detail::ends_with(fmt_detail::to_lower(path), ".dcd");
    if (is_dcd_) {
      fs_.open(path, std::ios::binary | std::ios::out | std::ios::trunc);
      if (!fs_) throw std::runtime_error("Failed to open DCD trajectory for writing: " + path);
      write_dcd_header();
    } else {
      fs_.open(path, append ? (std::ios::out | std::ios::app) : (std::ios::out | std::ios::trunc));
      if (!fs_) throw std::runtime_error("Failed to open XYZ trajectory for writing: " + path);
      fs_ << std::setprecision(10);
    }
  }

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
                   const double tilt[3] = nullptr) {
    const double xy = tilt ? tilt[0] : 0.0;
    const double xz = tilt ? tilt[1] : 0.0;
    const double yz = tilt ? tilt[2] : 0.0;
    if (is_dcd_) {
      const double t3[3] = {xy, xz, yz};
      write_dcd_frame(GmdBox::make(lo, box, t3, pbc), positions);
    } else {
      fs_ << n_atoms_ << "\n";
      fs_ << "Lattice=\"" << box[0] << " 0.0 0.0 " << xy << " " << box[1] << " 0.0 " << xz << " "
          << yz << " " << box[2] << "\" Origin=\"" << lo[0] << " " << lo[1] << " " << lo[2]
          << "\" pbc=\"" << (pbc[0] ? "T" : "F") << " " << (pbc[1] ? "T" : "F") << " "
          << (pbc[2] ? "T" : "F") << "\" Properties=species:S:1:pos:R:3"
          << (velocities ? ":vel:R:3" : "")
          << " energy=" << pe_ev << " step=" << step << " time_fs=" << time_fs << "\n";
      for (int32_t i = 0; i < n_atoms_; ++i) {
        fs_ << species_names[atom_species[i]] << " " << positions[3 * i + 0] << " "
            << positions[3 * i + 1] << " " << positions[3 * i + 2];
        if (velocities) {
          fs_ << " " << velocities[3 * i + 0] << " " << velocities[3 * i + 1] << " "
              << velocities[3 * i + 2];
        }
        fs_ << "\n";
      }
      fs_.flush();
    }
  }

 private:
  template <typename T>
  void write_pod(const T& v) {
    fs_.write(reinterpret_cast<const char*>(&v), sizeof(T));
  }

  void write_dcd_header() {
    // Standard 32-bit little-endian CHARMM/NAMD DCD header with unit-cell flag.
    const int32_t blk1 = 84;
    write_pod(blk1);
    fs_.write("CORD", 4);
    int32_t icntrl[20] = {};
    icntrl[0] = 0;       // NSET (updated dynamically on each frame)
    icntrl[1] = 0;       // ISTART
    icntrl[2] = 1;       // NSAVC
    icntrl[3] = 0;       // NSTEP
    const float delta = static_cast<float>(dt_fs_ * 1e-3 * 20.455);  // AKMA time units
    std::memcpy(&icntrl[9], &delta, sizeof(float));
    icntrl[10] = 1;      // Has crystal unit cell record per frame
    icntrl[19] = 24;     // CHARMM version 24
    fs_.write(reinterpret_cast<const char*>(icntrl), sizeof(icntrl));
    write_pod(blk1);

    const int32_t blk2 = 84;
    write_pod(blk2);
    const int32_t ntitle = 1;
    write_pod(ntitle);
    char title_buf[80] = {};
    std::snprintf(title_buf, sizeof(title_buf), "Created by GenerativeMD (gmd)");
    fs_.write(title_buf, 80);
    write_pod(blk2);

    const int32_t blk3 = 4;
    write_pod(blk3);
    write_pod(n_atoms_);
    write_pod(blk3);
    x_buf_.resize(n_atoms_);
    y_buf_.resize(n_atoms_);
    z_buf_.resize(n_atoms_);
  }

  void write_dcd_frame(const GmdBox& cell, const double* positions) {
    // 1. Unit cell record: 6 float64 [A, cos(gamma), B, cos(beta), cos(alpha), C] (48 bytes)
    const int32_t cell_blk = 48;
    double cell6[6] = {};
    cell.dcd_cell6(cell6);
    write_pod(cell_blk);
    fs_.write(reinterpret_cast<const char*>(cell6), sizeof(cell6));
    write_pod(cell_blk);

    // 2. X, Y, Z float32 coordinate blocks
    for (int32_t i = 0; i < n_atoms_; ++i) {
      x_buf_[i] = static_cast<float>(positions[3 * i + 0]);
      y_buf_[i] = static_cast<float>(positions[3 * i + 1]);
      z_buf_[i] = static_cast<float>(positions[3 * i + 2]);
    }
    const int32_t cblk = n_atoms_ * static_cast<int32_t>(sizeof(float));
    for (const auto* buf : {&x_buf_, &y_buf_, &z_buf_}) {
      write_pod(cblk);
      fs_.write(reinterpret_cast<const char*>(buf->data()), cblk);
      write_pod(cblk);
    }

    // 3. Patch NSET & NSTEP in header at byte offsets 8 and 20
    ++n_frames_;
    const auto end_pos = fs_.tellp();
    fs_.seekp(8);
    write_pod(n_frames_);
    fs_.seekp(20);
    write_pod(n_frames_);
    fs_.seekp(end_pos);
    fs_.flush();
  }

  std::string path_;
  int32_t n_atoms_ = 0;
  int32_t n_frames_ = 0;
  double dt_fs_ = 0.5;
  bool is_dcd_ = false;
  std::ofstream fs_;
  std::vector<float> x_buf_, y_buf_, z_buf_;
};

// Convert flexible water springs to analytical SETTLE and X-H / covalent bonds to RATTLE.
inline void apply_topology_constraints(SystemData& sys, const std::string& mode_raw) {
  const std::string mode = fmt_detail::to_lower(fmt_detail::trim_ws(mode_raw));
  if (mode.empty() || mode == "none" || mode == "false" || !sys.has_topology) return;
  const bool do_water = (mode == "water" || mode == "settle" || mode == "h-bonds" ||
                         mode == "hbonds" || mode == "all-bonds" || mode == "allbonds");
  const bool do_hbonds =
      (mode == "h-bonds" || mode == "hbonds" || mode == "all-bonds" || mode == "allbonds");
  const bool do_all = (mode == "all-bonds" || mode == "allbonds");
  if (!do_water && !do_hbonds && !do_all) {
    throw std::runtime_error("Unknown constraint mode '" + mode_raw +
                             "' (expected 'none', 'water', 'h-bonds', or 'all-bonds')");
  }

  auto is_h = [&](int32_t idx) -> bool {
    const std::string& sym = sys.species_names[sys.atom_species[idx]];
    return sym == "H" || sym == "D" || (sys.masses[idx] >= 0.5 && sys.masses[idx] <= 3.5);
  };
  auto is_o = [&](int32_t idx) -> bool {
    const std::string& sym = sys.species_names[sys.atom_species[idx]];
    return sym == "O" || (sys.masses[idx] >= 14.5 && sys.masses[idx] <= 18.5);
  };

  const int32_t nb = static_cast<int32_t>(sys.bond_atoms.size() / 2);
  const int32_t na = static_cast<int32_t>(sys.angle_atoms.size() / 3);
  std::vector<std::vector<std::pair<int32_t, double>>> adj(sys.n_atoms);
  for (int32_t b = 0; b < nb; ++b) {
    const int32_t i = sys.bond_atoms[2 * b + 0], j = sys.bond_atoms[2 * b + 1];
    const double r0 = sys.bond_params[2 * b + 1];
    adj[i].emplace_back(j, r0);
    adj[j].emplace_back(i, r0);
  }

  std::vector<uint8_t> in_settle(sys.n_atoms, 0);
  for (size_t k = 0; k < sys.settle_atoms.size(); ++k) in_settle[sys.settle_atoms[k]] = 1;

  if (do_water) {
    std::map<std::array<int32_t, 3>, double> angle_th0;
    for (int32_t a = 0; a < na; ++a) {
      int32_t i = sys.angle_atoms[3 * a + 0], j = sys.angle_atoms[3 * a + 1],
              k = sys.angle_atoms[3 * a + 2];
      if (i > k) std::swap(i, k);
      angle_th0[{i, j, k}] = sys.angle_params[2 * a + 1];
    }

    for (int32_t o = 0; o < sys.n_atoms; ++o) {
      if (in_settle[o] || !is_o(o) || adj[o].size() != 2) continue;
      int32_t h1 = adj[o][0].first, h2 = adj[o][1].first;
      double r_oh1 = adj[o][0].second, r_oh2 = adj[o][1].second;
      if (h1 == h2 || in_settle[h1] || in_settle[h2] || !is_h(h1) || !is_h(h2)) continue;
      if (std::fabs(r_oh1 - r_oh2) > 1e-3) continue;
      // Check H1 and H2 only bond within {O, H1, H2}
      bool ok = true;
      double r_hh_bond = -1.0;
      for (const auto& nb1 : adj[h1]) {
        if (nb1.first == h2) r_hh_bond = nb1.second;
        else if (nb1.first != o) ok = false;
      }
      for (const auto& nb2 : adj[h2]) {
        if (nb2.first != o && nb2.first != h1) ok = false;
      }
      if (!ok) continue;

      if (h1 > h2) std::swap(h1, h2);
      const double r_oh = 0.5 * (r_oh1 + r_oh2);
      double r_hh = r_hh_bond;
      if (r_hh <= 0.0) {
        auto it = angle_th0.find({h1, o, h2});
        if (it == angle_th0.end()) continue;
        r_hh = 2.0 * r_oh * std::sin(0.5 * it->second);
      }
      sys.settle_atoms.push_back(o);
      sys.settle_atoms.push_back(h1);
      sys.settle_atoms.push_back(h2);
      sys.settle_params.push_back(r_oh);
      sys.settle_params.push_back(r_hh);
      in_settle[o] = in_settle[h1] = in_settle[h2] = 1;
    }
  }

  // Filter out internal springs belonging to SETTLE waters or converted to RATTLE constraints.
  std::vector<int32_t> new_b_at;
  std::vector<double> new_b_pr;
  for (int32_t b = 0; b < nb; ++b) {
    const int32_t i = sys.bond_atoms[2 * b + 0], j = sys.bond_atoms[2 * b + 1];
    const double kb = sys.bond_params[2 * b + 0], r0 = sys.bond_params[2 * b + 1];
    if (in_settle[i] && in_settle[j]) continue;
    const bool constrain_this =
        (sys.masses[i] > 0.0 && sys.masses[j] > 0.0) &&
        (do_all || (do_hbonds && (is_h(i) || is_h(j))));
    if (constrain_this) {
      sys.constraint_atoms.push_back(i);
      sys.constraint_atoms.push_back(j);
      sys.constraint_dists.push_back(r0);
    } else {
      new_b_at.push_back(i);
      new_b_at.push_back(j);
      new_b_pr.push_back(kb);
      new_b_pr.push_back(r0);
    }
  }
  sys.bond_atoms.swap(new_b_at);
  sys.bond_params.swap(new_b_pr);

  std::vector<int32_t> new_a_at;
  std::vector<double> new_a_pr;
  for (int32_t a = 0; a < na; ++a) {
    const int32_t i = sys.angle_atoms[3 * a + 0], j = sys.angle_atoms[3 * a + 1],
                  k = sys.angle_atoms[3 * a + 2];
    if (in_settle[i] && in_settle[j] && in_settle[k]) continue;
    new_a_at.push_back(i);
    new_a_at.push_back(j);
    new_a_at.push_back(k);
    new_a_pr.push_back(sys.angle_params[2 * a + 0]);
    new_a_pr.push_back(sys.angle_params[2 * a + 1]);
  }
  sys.angle_atoms.swap(new_a_at);
  sys.angle_params.swap(new_a_pr);
}

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_FORMATS_HPP
