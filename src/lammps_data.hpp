// SPDX-License-Identifier: MIT
// Lightweight LAMMPS .data reader for orthogonal periodic atomic systems.

#ifndef GQC_MD_LAMMPS_DATA_HPP
#define GQC_MD_LAMMPS_DATA_HPP

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gqc_md {

struct LammpsSystem {
  int32_t n_atoms = 0;
  int32_t n_types = 0;
  double lo[3] = {0.0, 0.0, 0.0};
  double hi[3] = {0.0, 0.0, 0.0};
  double box[3] = {0.0, 0.0, 0.0};

  // Indexed by 1-based LAMMPS atom type [1..n_types]
  std::vector<double> type_mass;

  // Sorted by 1-based LAMMPS atom id -> dense [0..n_atoms-1]
  std::vector<int32_t> atom_ids;
  std::vector<int32_t> lmp_types;  // 1-based LAMMPS type
  std::vector<double> positions;   // [3 * n_atoms] in Angstrom
  std::vector<double> velocities;  // [3 * n_atoms] in Angstrom/ps (if present)
  bool has_velocities = false;
};

inline std::string trim_comment_and_ws(const std::string& line) {
  const auto hash_pos = line.find('#');
  std::string s = (hash_pos == std::string::npos) ? line : line.substr(0, hash_pos);
  const auto first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return "";
  const auto last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1);
}

inline LammpsSystem read_lammps_data(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) {
    throw std::runtime_error("Failed to open LAMMPS data file: " + path);
  }

  LammpsSystem sys;
  std::string raw_line;
  // First line is always a header comment in LAMMPS data format.
  if (!std::getline(ifs, raw_line)) {
    throw std::runtime_error("Empty LAMMPS data file: " + path);
  }

  std::string section;
  std::string atom_style_hint = "atomic";
  struct AtomRec {
    int32_t id = 0;
    int32_t type = 0;
    double x = 0.0, y = 0.0, z = 0.0;
  };
  struct VelRec {
    int32_t id = 0;
    double vx = 0.0, vy = 0.0, vz = 0.0;
  };
  std::vector<AtomRec> atoms;
  std::vector<VelRec> vels;

  while (std::getline(ifs, raw_line)) {
    // Capture `# atomic` / `# charge` / `# full` hint on the Atoms section line.
    std::string trimmed = trim_comment_and_ws(raw_line);
    if (trimmed.empty()) continue;

    if (trimmed == "Masses" || trimmed == "Atoms" || trimmed == "Velocities" ||
        trimmed == "Bonds" || trimmed == "Angles" || trimmed == "Dihedrals" ||
        trimmed == "Impropers" || trimmed == "Pair Coeffs") {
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
        sys.n_types = std::stoi(tok[0]);
        sys.type_mass.assign(static_cast<size_t>(sys.n_types + 1), 1.0);
      } else if (tok.size() == 4 && tok[2] == "xlo" && tok[3] == "xhi") {
        sys.lo[0] = std::stod(tok[0]);
        sys.hi[0] = std::stod(tok[1]);
      } else if (tok.size() == 4 && tok[2] == "ylo" && tok[3] == "yhi") {
        sys.lo[1] = std::stod(tok[0]);
        sys.hi[1] = std::stod(tok[1]);
      } else if (tok.size() == 4 && tok[2] == "zlo" && tok[3] == "zhi") {
        sys.lo[2] = std::stod(tok[0]);
        sys.hi[2] = std::stod(tok[1]);
      } else if (tok.size() == 6 && tok[3] == "xy" && tok[4] == "xz" && tok[5] == "yz") {
        double xy = std::stod(tok[0]), xz = std::stod(tok[1]), yz = std::stod(tok[2]);
        if (xy != 0.0 || xz != 0.0 || yz != 0.0) {
          throw std::runtime_error("Non-orthogonal triclinic boxes are not yet supported by gqc-md");
        }
      }
    } else if (section == "Masses") {
      std::istringstream iss(trimmed);
      int32_t t = 0;
      double m = 0.0;
      if (iss >> t >> m) {
        if (t >= 1 && t <= sys.n_types) sys.type_mass[static_cast<size_t>(t)] = m;
      }
    } else if (section == "Atoms") {
      std::istringstream iss(trimmed);
      AtomRec r;
      if (atom_style_hint == "charge") {
        double q = 0.0;
        if (!(iss >> r.id >> r.type >> q >> r.x >> r.y >> r.z)) {
          throw std::runtime_error("Failed to parse Atoms (charge) line: " + trimmed);
        }
      } else if (atom_style_hint == "full") {
        int32_t mol = 0;
        double q = 0.0;
        if (!(iss >> r.id >> mol >> r.type >> q >> r.x >> r.y >> r.z)) {
          throw std::runtime_error("Failed to parse Atoms (full) line: " + trimmed);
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
      if (iss >> v.id >> v.vx >> v.vy >> v.vz) {
        vels.push_back(v);
      }
    }
  }

  if (sys.n_atoms <= 0 || static_cast<int32_t>(atoms.size()) != sys.n_atoms) {
    throw std::runtime_error("Atom count mismatch in " + path + ": header=" +
                             std::to_string(sys.n_atoms) +
                             " parsed=" + std::to_string(atoms.size()));
  }
  for (int a = 0; a < 3; ++a) {
    sys.box[a] = sys.hi[a] - sys.lo[a];
    if (sys.box[a] <= 0.0) {
      throw std::runtime_error("Invalid box length in " + path);
    }
  }

  std::sort(atoms.begin(), atoms.end(), [](const AtomRec& a, const AtomRec& b) {
    return a.id < b.id;
  });

  sys.atom_ids.resize(sys.n_atoms);
  sys.lmp_types.resize(sys.n_atoms);
  sys.positions.resize(static_cast<size_t>(sys.n_atoms) * 3);
  for (int32_t i = 0; i < sys.n_atoms; ++i) {
    sys.atom_ids[i] = atoms[i].id;
    sys.lmp_types[i] = atoms[i].type;
    sys.positions[3 * i + 0] = atoms[i].x;
    sys.positions[3 * i + 1] = atoms[i].y;
    sys.positions[3 * i + 2] = atoms[i].z;
  }

  if (static_cast<int32_t>(vels.size()) == sys.n_atoms) {
    std::sort(vels.begin(), vels.end(), [](const VelRec& a, const VelRec& b) {
      return a.id < b.id;
    });
    sys.velocities.resize(static_cast<size_t>(sys.n_atoms) * 3);
    for (int32_t i = 0; i < sys.n_atoms; ++i) {
      sys.velocities[3 * i + 0] = vels[i].vx;
      sys.velocities[3 * i + 1] = vels[i].vy;
      sys.velocities[3 * i + 2] = vels[i].vz;
    }
    sys.has_velocities = true;
  }
  return sys;
}

}  // namespace gqc_md

#endif  // GQC_MD_LAMMPS_DATA_HPP
