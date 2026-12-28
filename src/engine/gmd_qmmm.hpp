// SPDX-License-Identifier: GPL-3.0-or-later
// Native Zero-Dependency QM/MM Electrostatic-Embedding Engine for GenerativeMD.
//
// Implements:
//   - Open-boundary (non-periodic) and APCE Periodic Boundary Condition (PBC)
//     QM/MM electrostatic embedding with variational periodic charge coupling
//     (PME reciprocal MM potential/field + direct-Ewald QM-QM image response +
//     exact real-space erf(beta*r)/r subtraction + PME QM-on-MM reaction forces).
//   - Covalent QM-MM link-atom placement (fixed distance or scale factor) with
//     exact analytical Jacobian force projection onto (QM frontier, MM host).
//   - Lazy dlopen drivers for external native QM engines (`xtbloom` for
//     GFN2-xTB / GFN1-xTB and `GenerativeQC` for HF / DFT including MolSSI BSE
//     JSON basis sets and GPU density fitting), keeping zero DT_NEEDED
//     dependencies in `libgmd_core.so`.
//
// Units:
//   - GenerativeMD internal: Angstrom, eV, elementary charge e.
//   - QM engines (`xtbloom`, `GenerativeQC`): Bohr, Hartree, Hartree/Bohr (forces = -dE/dR).

#ifndef GENERATIVEMD_GMD_QMMM_HPP
#define GENERATIVEMD_GMD_QMMM_HPP

#include "generativemd/gmd_c_api.h"
#include "gmd_cell.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace gmd {
namespace qmmm {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kSqrtPi = 1.7724538509055160272981674833411;
constexpr double kBohrToAng = 0.529177210903;
constexpr double kHartreeToEv = 27.211386245988;
constexpr double kCoulombEvAng = kHartreeToEv * kBohrToAng;  // 14.39964547842567 eV*A/e^2
constexpr double kHartreeBohrToEvAng = kHartreeToEv / kBohrToAng;
constexpr double kKelvinToHartree = 3.166808578545117e-6;

inline std::string to_lower_str(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

// Minimum-image displacement from (x1, y1, z1) to (x2, y2, z2) using GmdBox (ortho or triclinic).
inline void mic_delta(double x1, double y1, double z1,
                      double x2, double y2, double z2,
                      const GmdBox& cell,
                      double& dx, double& dy, double& dz) {
  dx = x2 - x1;
  dy = y2 - y1;
  dz = z2 - z1;
  if (!cell.pbc[0] && !cell.pbc[1] && !cell.pbc[2]) return;
  double sx, sy, sz;
  cell.cart_to_frac(dx, dy, dz, sx, sy, sz);
  if (cell.pbc[0]) sx -= std::nearbyint(sx);
  if (cell.pbc[1]) sy -= std::nearbyint(sy);
  if (cell.pbc[2]) sz -= std::nearbyint(sz);
  cell.frac_to_cart(sx, sy, sz, dx, dy, dz);
}

inline bool ends_with_ci(const std::string& s, const std::string& suffix) {
  if (s.size() < suffix.size()) return false;
  const std::size_t off = s.size() - suffix.size();
  for (std::size_t i = 0; i < suffix.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
        std::tolower(static_cast<unsigned char>(suffix[i]))) {
      return false;
    }
  }
  return true;
}

// ============================================================================
// 1. Direct-Ewald Periodic QM-QM Image Response A_{IJ} & Erf Pair Correction
// ============================================================================
class DirectEwald {
 public:
  using CellMatrix = std::array<double, 9>;  // column-major lattice vectors H = [a, b, c] in Angstrom (row-major 3x3)

  // Populate or reuse cached k-vectors. Returns true when k-vectors were rebuilt
  // (e.g. first call or NPT box change) so GPU callers know to re-upload them.
  bool setup(const CellMatrix& cell, double alpha, const std::array<int, 3>& kmax, int ksqmax) {
    if (has_cache_ && cell == cached_cell_ && alpha == cached_alpha_ &&
        kmax == cached_kmax_ && ksqmax == cached_ksqmax_) {
      return false;
    }
    alpha_ = alpha;
    kx_.clear();
    ky_.clear();
    kz_.clear();
    two_coeff_.clear();

    const double det =
        cell[0] * (cell[4] * cell[8] - cell[5] * cell[7]) -
        cell[1] * (cell[3] * cell[8] - cell[5] * cell[6]) +
        cell[2] * (cell[3] * cell[7] - cell[4] * cell[6]);
    volume_ = det;
    if (alpha <= 0.0 || volume_ <= 0.0 || ksqmax <= 0) {
      throw std::invalid_argument("DirectEwald: invalid alpha, cell volume, or ksqmax");
    }

    const double inv[9] = {
        (cell[4] * cell[8] - cell[5] * cell[7]) / det,
        (cell[2] * cell[7] - cell[1] * cell[8]) / det,
        (cell[1] * cell[5] - cell[2] * cell[4]) / det,
        (cell[5] * cell[6] - cell[3] * cell[8]) / det,
        (cell[0] * cell[8] - cell[2] * cell[6]) / det,
        (cell[2] * cell[3] - cell[0] * cell[5]) / det,
        (cell[3] * cell[7] - cell[4] * cell[6]) / det,
        (cell[1] * cell[6] - cell[0] * cell[7]) / det,
        (cell[0] * cell[4] - cell[1] * cell[3]) / det,
    };

    for (int ix = 0; ix <= kmax[0]; ++ix) {
      const int iylo = (ix == 0) ? 0 : -kmax[1];
      for (int iy = iylo; iy <= kmax[1]; ++iy) {
        const int izlo = (ix == 0 && iy == 0) ? 1 : -kmax[2];
        for (int iz = izlo; iz <= kmax[2]; ++iz) {
          const int isq = ix * ix + iy * iy + iz * iz;
          if (isq == 0 || isq > ksqmax) continue;
          const double ik[3] = {static_cast<double>(ix), static_cast<double>(iy),
                                static_cast<double>(iz)};
          const double k0 = 2.0 * kPi * (inv[0] * ik[0] + inv[3] * ik[1] + inv[6] * ik[2]);
          const double k1 = 2.0 * kPi * (inv[1] * ik[0] + inv[4] * ik[1] + inv[7] * ik[2]);
          const double k2 = 2.0 * kPi * (inv[2] * ik[0] + inv[5] * ik[1] + inv[8] * ik[2]);
          const double ksq = k0 * k0 + k1 * k1 + k2 * k2;
          const double coeff = (4.0 * kPi / volume_) * std::exp(-ksq / (4.0 * alpha * alpha)) / ksq;
          kx_.push_back(k0);
          ky_.push_back(k1);
          kz_.push_back(k2);
          two_coeff_.push_back(2.0 * coeff);
        }
      }
    }
    if (kx_.empty()) {
      throw std::invalid_argument("DirectEwald: empty k-vector set");
    }
    cached_cell_ = cell;
    cached_alpha_ = alpha;
    cached_kmax_ = kmax;
    cached_ksqmax_ = ksqmax;
    has_cache_ = true;
    return true;
  }

  int32_t num_k() const noexcept { return static_cast<int32_t>(kx_.size()); }
  const std::vector<double>& kx() const noexcept { return kx_; }
  const std::vector<double>& ky() const noexcept { return ky_; }
  const std::vector<double>& kz() const noexcept { return kz_; }
  const std::vector<double>& two_coeff() const noexcept { return two_coeff_; }

  // Compute symmetric QM-QM periodic image response matrix A_{IJ} [1/Angstrom]
  // excluding primary-cell 1/r (which is already inside the molecular QM Hamiltonian).
  void response(const std::vector<double>& x, std::vector<double>& matrix) const {
    const int n = static_cast<int>(x.size() / 3);
    matrix.assign(static_cast<std::size_t>(n) * n, -kPi / (alpha_ * alpha_ * volume_));

    // O(N_k * N_QM) trigonometric factorization of cos(k . (r_I - r_J)).
    std::vector<double> c_vec(n), s_vec(n);
    const std::size_t nk = kx_.size();
    for (std::size_t k = 0; k < nk; ++k) {
      const double two_c = two_coeff_[k];
      const double k0 = kx_[k], k1 = ky_[k], k2 = kz_[k];
      for (int i = 0; i < n; ++i) {
        const double ph = k0 * x[3 * i] + k1 * x[3 * i + 1] + k2 * x[3 * i + 2];
        c_vec[i] = std::cos(ph);
        s_vec[i] = std::sin(ph);
      }
      for (int i = 0; i < n; ++i) {
        const double ci = two_c * c_vec[i];
        const double si = two_c * s_vec[i];
        double* row = matrix.data() + static_cast<std::size_t>(i) * n;
        for (int j = 0; j <= i; ++j) {
          row[j] += ci * c_vec[j] + si * s_vec[j];
        }
      }
    }

    for (int i = 0; i < n; ++i) {
      matrix[static_cast<std::size_t>(i) * n + i] -= 2.0 * alpha_ / kSqrtPi;
      for (int j = 0; j < i; ++j) {
        const double dx = x[3 * i] - x[3 * j];
        const double dy = x[3 * i + 1] - x[3 * j + 1];
        const double dz = x[3 * i + 2] - x[3 * j + 2];
        const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (r <= 1e-12) throw std::invalid_argument("DirectEwald: coincident QM atoms");
        const double val = matrix[static_cast<std::size_t>(i) * n + j] - std::erf(alpha_ * r) / r;
        matrix[static_cast<std::size_t>(i) * n + j] = val;
        matrix[static_cast<std::size_t>(j) * n + i] = val;
      }
    }
  }

  // Accumulate periodic QM-QM image force -d/dR [0.5 * q^T A q] [e^2 / Angstrom^2].
  // Multiply result by kCoulombEvAng to obtain eV/Angstrom.
  void add_force(const std::vector<double>& x, const std::vector<double>& q,
                 std::vector<double>& force) const {
    const int n = static_cast<int>(q.size());
    if (force.size() != x.size()) force.assign(x.size(), 0.0);

    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < i; ++j) {
        add_erf_pair_force(&x[3 * i], &x[3 * j], q[i], q[j], alpha_, &force[3 * i], &force[3 * j]);
      }
    }

    std::vector<double> c_vec(n), s_vec(n);
    const std::size_t nk = kx_.size();
    for (std::size_t k = 0; k < nk; ++k) {
      const double k0 = kx_[k], k1 = ky_[k], k2 = kz_[k];
      const double two_c = two_coeff_[k];
      double sc = 0.0, ss = 0.0;
      for (int i = 0; i < n; ++i) {
        const double ph = k0 * x[3 * i] + k1 * x[3 * i + 1] + k2 * x[3 * i + 2];
        const double ci = std::cos(ph);
        const double si = std::sin(ph);
        c_vec[i] = ci;
        s_vec[i] = si;
        sc += q[i] * ci;
        ss += q[i] * si;
      }
      for (int i = 0; i < n; ++i) {
        const double s = two_c * q[i] * (s_vec[i] * sc - c_vec[i] * ss);
        force[3 * i + 0] += s * k0;
        force[3 * i + 1] += s * k1;
        force[3 * i + 2] += s * k2;
      }
    }
  }

  // Exact analytical pair force for U(r) = -q_i * q_j * erf(alpha * r) / r [e^2 / Angstrom^2].
  static void add_erf_pair_force(const double* xi, const double* xj, double qi, double qj,
                                 double alpha, double* fi, double* fj) {
    const double dx = xi[0] - xj[0];
    const double dy = xi[1] - xj[1];
    const double dz = xi[2] - xj[2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r = std::sqrt(r2);
    if (r <= 1e-12) return;
    const double ar = alpha * r;
    const double pref =
        qi * qj * ((2.0 * alpha / kSqrtPi) * std::exp(-ar * ar) / r2 - std::erf(ar) / (r2 * r));
    fi[0] += pref * dx;
    fi[1] += pref * dy;
    fi[2] += pref * dz;
    fj[0] -= pref * dx;
    fj[1] -= pref * dy;
    fj[2] -= pref * dz;
  }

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

// ============================================================================
// 2. Self-Contained MolSSI BSE JSON Basis Loader (for GenerativeQC custom bases)
// ============================================================================
namespace bse {

struct JsonValue {
  using Array = std::vector<JsonValue>;
  using Object = std::unordered_map<std::string, JsonValue>;
  std::variant<std::nullptr_t, bool, double, std::string, std::unique_ptr<Array>,
               std::unique_ptr<Object>>
      data{nullptr};

  bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
  bool is_number() const { return std::holds_alternative<double>(data); }
  bool is_string() const { return std::holds_alternative<std::string>(data); }
  bool is_array() const { return std::holds_alternative<std::unique_ptr<Array>>(data); }
  bool is_object() const { return std::holds_alternative<std::unique_ptr<Object>>(data); }

  double as_number(const char* ctx) const {
    if (!is_number()) throw std::runtime_error(std::string("BSE JSON expected number for ") + ctx);
    return std::get<double>(data);
  }
  const std::string& as_string(const char* ctx) const {
    if (!is_string()) throw std::runtime_error(std::string("BSE JSON expected string for ") + ctx);
    return std::get<std::string>(data);
  }
  const Array& as_array(const char* ctx) const {
    if (!is_array()) throw std::runtime_error(std::string("BSE JSON expected array for ") + ctx);
    return *std::get<std::unique_ptr<Array>>(data);
  }
  const Object& as_object(const char* ctx) const {
    if (!is_object()) throw std::runtime_error(std::string("BSE JSON expected object for ") + ctx);
    return *std::get<std::unique_ptr<Object>>(data);
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& s) : s_(s) {}
  JsonValue parse() {
    skip_ws();
    JsonValue v = parse_value();
    skip_ws();
    if (pos_ != s_.size()) throw std::runtime_error("BSE JSON unexpected trailing chars");
    return v;
  }

 private:
  const std::string& s_;
  std::size_t pos_ = 0;

  void skip_ws() {
    while (pos_ < s_.size() &&
           (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
      ++pos_;
    }
  }
  char peek() const {
    if (pos_ >= s_.size()) throw std::runtime_error("BSE JSON unexpected EOF");
    return s_[pos_];
  }
  JsonValue parse_value() {
    skip_ws();
    const char c = peek();
    if (c == '{') return parse_object();
    if (c == '[') return parse_array();
    if (c == '"') {
      JsonValue v;
      v.data = parse_string();
      return v;
    }
    if (c == 't' || c == 'f') return parse_bool();
    if (c == 'n') return parse_null();
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
    throw std::runtime_error("BSE JSON unexpected token");
  }
  JsonValue parse_object() {
    ++pos_;
    auto obj = std::make_unique<JsonValue::Object>();
    skip_ws();
    if (peek() == '}') {
      ++pos_;
      JsonValue v;
      v.data = std::move(obj);
      return v;
    }
    while (true) {
      skip_ws();
      if (peek() != '"') throw std::runtime_error("BSE JSON expected key string");
      std::string key = parse_string();
      skip_ws();
      if (peek() != ':') throw std::runtime_error("BSE JSON expected ':'");
      ++pos_;
      JsonValue val = parse_value();
      obj->emplace(std::move(key), std::move(val));
      skip_ws();
      const char sep = peek();
      if (sep == '}') {
        ++pos_;
        break;
      }
      if (sep != ',') throw std::runtime_error("BSE JSON expected ',' or '}'");
      ++pos_;
    }
    JsonValue v;
    v.data = std::move(obj);
    return v;
  }
  JsonValue parse_array() {
    ++pos_;
    auto arr = std::make_unique<JsonValue::Array>();
    skip_ws();
    if (peek() == ']') {
      ++pos_;
      JsonValue v;
      v.data = std::move(arr);
      return v;
    }
    while (true) {
      arr->push_back(parse_value());
      skip_ws();
      const char sep = peek();
      if (sep == ']') {
        ++pos_;
        break;
      }
      if (sep != ',') throw std::runtime_error("BSE JSON expected ',' or ']'");
      ++pos_;
    }
    JsonValue v;
    v.data = std::move(arr);
    return v;
  }
  std::string parse_string() {
    ++pos_;
    std::string out;
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') return out;
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= s_.size()) throw std::runtime_error("BSE JSON truncated escape");
      const char esc = s_[pos_++];
      switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          if (pos_ + 4 > s_.size()) throw std::runtime_error("BSE JSON truncated \\u");
          pos_ += 4;
          out.push_back('?');
          break;
        }
        default: throw std::runtime_error("BSE JSON invalid escape");
      }
    }
    throw std::runtime_error("BSE JSON unterminated string");
  }
  JsonValue parse_bool() {
    if (s_.compare(pos_, 4, "true") == 0) {
      pos_ += 4;
      JsonValue v;
      v.data = true;
      return v;
    }
    if (s_.compare(pos_, 5, "false") == 0) {
      pos_ += 5;
      JsonValue v;
      v.data = false;
      return v;
    }
    throw std::runtime_error("BSE JSON invalid bool");
  }
  JsonValue parse_null() {
    if (s_.compare(pos_, 4, "null") == 0) {
      pos_ += 4;
      return JsonValue{};
    }
    throw std::runtime_error("BSE JSON invalid null");
  }
  JsonValue parse_number() {
    const std::size_t start = pos_;
    if (s_[pos_] == '-') ++pos_;
    while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    if (pos_ < s_.size() && s_[pos_] == '.') {
      ++pos_;
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    }
    const std::string tok = s_.substr(start, pos_ - start);
    char* end = nullptr;
    const double val = std::strtod(tok.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(val)) {
      throw std::runtime_error("BSE JSON invalid number: " + tok);
    }
    JsonValue v;
    v.data = val;
    return v;
  }
};

inline double parse_real(const JsonValue& v, const char* ctx) {
  if (v.is_number()) return v.as_number(ctx);
  if (v.is_string()) {
    std::string raw = v.as_string(ctx);
    for (char& c : raw) {
      if (c == 'D' || c == 'd') c = 'e';
    }
    char* end = nullptr;
    const double val = std::strtod(raw.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(val)) {
      throw std::runtime_error("BSE JSON invalid float: " + raw);
    }
    return val;
  }
  throw std::runtime_error(std::string("BSE JSON expected real for ") + ctx);
}

inline int parse_int(const JsonValue& v, const char* ctx) {
  const double d = parse_real(v, ctx);
  return static_cast<int>(std::rint(d));
}

inline bool is_bse_path(const std::string& spec) {
  if (spec.empty()) return false;
  return ends_with_ci(spec, ".json") || spec.find('/') != std::string::npos ||
         spec.find('\\') != std::string::npos;
}

struct Shell {
  uint32_t angular_momentum = 0;
  std::vector<double> exponents;
  std::vector<std::vector<double>> coefficients;
};

struct EcpTerm {
  uint32_t angular_momentum = 0;
  uint32_t power = 0;
  double exponent = 0.0;
  double coefficient = 0.0;
};

struct Element {
  int32_t atomic_number = 0;
  int32_t ecp_core_electrons = 0;
  std::vector<Shell> shells;
  std::vector<EcpTerm> ecp_terms;
};

class BasisSet {
 public:
  std::string name;
  std::unordered_map<int32_t, Element> elements;

  static BasisSet load_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) throw std::runtime_error("Cannot open BSE basis JSON: " + path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string json_text = oss.str();
    JsonParser parser(json_text);
    const JsonValue root = parser.parse();
    const auto& obj = root.as_object("root");

    BasisSet out;
    if (auto it = obj.find("name"); it != obj.end() && it->second.is_string()) {
      out.name = it->second.as_string("name");
    } else {
      out.name = path;
    }
    const auto& elems = obj.at("elements").as_object("elements");
    for (const auto& [z_key, elem_val] : elems) {
      const int32_t z = static_cast<int32_t>(std::strtol(z_key.c_str(), nullptr, 10));
      const auto& eobj = elem_val.as_object("element");
      Element elem;
      elem.atomic_number = z;
      for (const auto& sv : eobj.at("electron_shells").as_array("electron_shells")) {
        const auto& so = sv.as_object("electron_shell");
        std::vector<uint32_t> ams;
        for (const auto& a : so.at("angular_momentum").as_array("am")) {
          ams.push_back(static_cast<uint32_t>(parse_int(a, "am")));
        }
        std::vector<double> exps;
        for (const auto& e : so.at("exponents").as_array("exp")) {
          exps.push_back(parse_real(e, "exp"));
        }
        std::vector<std::vector<double>> rows;
        for (const auto& rv : so.at("coefficients").as_array("coef")) {
          std::vector<double> row;
          for (const auto& c : rv.as_array("coef_row")) row.push_back(parse_real(c, "coef"));
          rows.push_back(std::move(row));
        }
        if (ams.size() == 1) {
          Shell sh;
          sh.angular_momentum = ams[0];
          sh.exponents = std::move(exps);
          sh.coefficients = std::move(rows);
          elem.shells.push_back(std::move(sh));
        } else {
          for (std::size_t k = 0; k < ams.size(); ++k) {
            Shell sh;
            sh.angular_momentum = ams[k];
            sh.exponents = exps;
            sh.coefficients.push_back(std::move(rows[k]));
            elem.shells.push_back(std::move(sh));
          }
        }
      }
      if (auto it = eobj.find("ecp_electrons"); it != eobj.end() && !it->second.is_null()) {
        elem.ecp_core_electrons = parse_int(it->second, "ecp_electrons");
      }
      if (auto it = eobj.find("ecp_potentials"); it != eobj.end() && !it->second.is_null()) {
        for (const auto& pv : it->second.as_array("ecp_potentials")) {
          const auto& po = pv.as_object("ecp_potential");
          const uint32_t l =
              static_cast<uint32_t>(parse_int(po.at("angular_momentum").as_array("ecp_am")[0], "am"));
          const auto& re = po.at("r_exponents").as_array("r_exponents");
          const auto& ge = po.at("gaussian_exponents").as_array("gaussian_exponents");
          const auto& cr = po.at("coefficients").as_array("ecp_c")[0].as_array("ecp_c0");
          for (std::size_t k = 0; k < re.size(); ++k) {
            EcpTerm t;
            t.angular_momentum = l;
            t.power = static_cast<uint32_t>(parse_int(re[k], "r_exp"));
            t.exponent = parse_real(ge[k], "g_exp");
            t.coefficient = parse_real(cr[k], "ecp_c");
            elem.ecp_terms.push_back(t);
          }
        }
      }
      out.elements.emplace(z, std::move(elem));
    }
    return out;
  }
};

}  // namespace bse

// ============================================================================
// 3. Common QM Evaluation Result (Atomic Units: Hartree, Hartree/Bohr, e)
// ============================================================================
struct QmEvalOutput {
  double energy_hartree = 0.0;
  std::vector<double> qm_forces_ha_bohr;   // [3 * nqm_total] = -dE/dR_QM
  std::vector<double> mm_forces_ha_bohr;   // [3 * nmm] = -dE/dR_MM
  std::vector<double> scf_charges;         // [nqm_total]
};

// ============================================================================
// 4. Lazy dlopen xtbloom Driver (Exact ABI-v1/v2 Layout, Zero Link Dependency)
// ============================================================================
namespace xtb_abi {
constexpr uint32_t kApiVersion = 1u;
constexpr int32_t kStatusSuccess = 0;
constexpr int32_t kBackendAuto = 0;
constexpr int32_t kBackendCpu = 1;
constexpr int32_t kBackendCuda = 2;
constexpr int32_t kMemHost = 0;
constexpr int32_t kModelGfn1 = 1;
constexpr int32_t kModelGfn2 = 2;
constexpr int32_t kModelRxn = 3;
constexpr uint32_t kFlagEnergy = 1u << 0;
constexpr uint32_t kFlagForces = 1u << 1;
constexpr uint32_t kFlagCharges = 1u << 2;
constexpr uint32_t kFlagPointForces = 1u << 3;
constexpr int32_t kSccFresh = 1;
constexpr int32_t kSccWarm = 2;

struct Context;
struct Plan;

struct ContextOptions {
  uint32_t struct_size;
  uint32_t api_version;
  int32_t backend;
  int32_t device_id;
  int32_t cpu_threads;
  uint32_t reserved;
  void* stream;
};

struct ConstBuffer {
  const void* data;
  size_t size_bytes;
  int32_t memory_space;
  uint32_t reserved;
};

struct Buffer {
  void* data;
  size_t size_bytes;
  int32_t memory_space;
  uint32_t reserved;
};

struct BatchV2 {
  uint32_t struct_size;
  uint32_t api_version;
  int64_t batch_size;
  int64_t total_atoms;
  int64_t total_point_charges;
  int64_t total_charge_response_elements;
  ConstBuffer atom_offsets;
  ConstBuffer atomic_numbers;
  ConstBuffer positions;
  ConstBuffer molecular_charges;
  ConstBuffer unpaired_electrons;
  ConstBuffer point_charge_offsets;
  ConstBuffer point_charge_positions;
  ConstBuffer point_charge_values;
  ConstBuffer point_charge_gammas;
  ConstBuffer atomic_potential_shifts;
  ConstBuffer charge_response_offsets;
  ConstBuffer charge_response_matrix;
  ConstBuffer spin_channels;
};

struct ComputeOptionsV2 {
  uint32_t struct_size;
  uint32_t api_version;
  int32_t model;
  uint32_t flags;
  int32_t max_scc_iterations;
  uint32_t reserved;
  double charge_tolerance;
  double energy_tolerance;
  double electronic_temperature;
  int32_t scc_start_mode;
  uint32_t reserved_v2;
};

struct BatchResultV1 {
  uint32_t struct_size;
  uint32_t api_version;
  uint32_t flags;
  uint32_t reserved;
  Buffer energies;
  Buffer forces;
  Buffer atomic_charges;
  Buffer point_charge_forces;
  Buffer scc_iterations;
  Buffer scc_converged;
  Buffer per_system_status;
};

using ContextCreateFn = int32_t (*)(const ContextOptions*, Context**);
using ContextDestroyFn = void (*)(Context*);
using ComputeFn = int32_t (*)(Context*, const BatchV2*, const ComputeOptionsV2*, BatchResultV1*);
using PlanCreateFn = int32_t (*)(Context*, const BatchV2*, const ComputeOptionsV2*, Plan**);
using PlanDestroyFn = void (*)(Plan*);
using PlanComputeFn = int32_t (*)(Plan*, const BatchV2*, const ComputeOptionsV2*, BatchResultV1*);
using StatusStringFn = const char* (*)(int32_t);
using LastErrorFn = const char* (*)();
}  // namespace xtb_abi

class XtbloomDriver {
 public:
  ~XtbloomDriver() { close(); }

  void init(const std::string& lib_path,
            const std::string& method,
            const std::string& backend,
            int32_t device_id,
            int32_t charge,
            int32_t multiplicity,
            double etemp_k,
            int32_t max_iter,
            double etol,
            double dtol,
            double mm_hardness) {
    close();
    charge_ = static_cast<double>(charge);
    unpaired_ = std::max<int32_t>(0, multiplicity - 1);
    etemp_ha_ = ((etemp_k > 0.0) ? etemp_k : 300.0) * kKelvinToHartree;
    max_iter_ = (max_iter > 0) ? max_iter : 250;
    etol_ = (etol > 0.0) ? etol : 1e-8;
    qtol_ = (dtol > 0.0) ? dtol : 1e-8;
    mm_hardness_ = mm_hardness;

    const std::string mlow = to_lower_str(method);
    if (mlow == "gfn1" || mlow == "gfn1-xtb") {
      model_id_ = xtb_abi::kModelGfn1;
    } else if (mlow == "rxn" || mlow == "rxn-xtb") {
      model_id_ = xtb_abi::kModelRxn;
    } else {
      model_id_ = xtb_abi::kModelGfn2;
    }

    std::vector<std::string> candidates;
    if (!lib_path.empty()) candidates.push_back(lib_path);
    if (const char* env = std::getenv("GMD_XTBLOOM_LIB"); env && env[0]) {
      candidates.emplace_back(env);
    }
    candidates.emplace_back("libxtbloom.so");
    candidates.emplace_back("libxtbloom.so.0");

    std::string last_dl_err;
    for (const auto& p : candidates) {
      dl_ = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (dl_) break;
      if (const char* e = dlerror()) last_dl_err = e;
    }
    if (!dl_) {
      throw std::runtime_error("QM/MM xtbloom: failed to dlopen libxtbloom.so (" + last_dl_err +
                               "). Pass qmmm.lib_path or set GMD_XTBLOOM_LIB.");
    }

    ctx_create_ = reinterpret_cast<xtb_abi::ContextCreateFn>(dlsym(dl_, "xtbloom_context_create"));
    ctx_destroy_ =
        reinterpret_cast<xtb_abi::ContextDestroyFn>(dlsym(dl_, "xtbloom_context_destroy"));
    compute_ = reinterpret_cast<xtb_abi::ComputeFn>(dlsym(dl_, "xtbloom_compute"));
    plan_create_ = reinterpret_cast<xtb_abi::PlanCreateFn>(dlsym(dl_, "xtbloom_plan_create"));
    plan_destroy_ = reinterpret_cast<xtb_abi::PlanDestroyFn>(dlsym(dl_, "xtbloom_plan_destroy"));
    plan_compute_ = reinterpret_cast<xtb_abi::PlanComputeFn>(dlsym(dl_, "xtbloom_plan_compute"));
    status_str_ = reinterpret_cast<xtb_abi::StatusStringFn>(dlsym(dl_, "xtbloom_status_string"));
    last_err_ = reinterpret_cast<xtb_abi::LastErrorFn>(dlsym(dl_, "xtbloom_get_last_error"));
    if (!ctx_create_ || !ctx_destroy_ || !compute_) {
      close();
      throw std::runtime_error("QM/MM xtbloom: missing required xtbloom_* symbols");
    }

    xtb_abi::ContextOptions opts{};
    opts.struct_size = sizeof(opts);
    opts.api_version = xtb_abi::kApiVersion;
    const std::string blow = to_lower_str(backend);
    if (blow == "cpu") {
      opts.backend = xtb_abi::kBackendCpu;
      is_cuda_ = false;
    } else if (blow == "cuda" || blow == "gpu") {
      opts.backend = xtb_abi::kBackendCuda;
      is_cuda_ = true;
    } else {
      opts.backend = xtb_abi::kBackendAuto;
      is_cuda_ = true;
    }
    opts.device_id = device_id;
    opts.cpu_threads = 1;
    opts.stream = nullptr;

    const int32_t st = ctx_create_(&opts, &ctx_);
    if (st != xtb_abi::kStatusSuccess || !ctx_) {
      const std::string detail = last_err_ && last_err_() ? last_err_() : "";
      close();
      throw std::runtime_error("xtbloom_context_create failed: " + detail);
    }
  }

  QmEvalOutput eval(const std::vector<int32_t>& qm_z,
                    const std::vector<double>& qm_xyz_bohr,
                    const std::vector<double>& mm_xyz_bohr,
                    const std::vector<double>& mm_charges,
                    const std::vector<double>& shift_ha,
                    const std::vector<double>& resp_ha) const {
    const int64_t nqm = static_cast<int64_t>(qm_z.size());
    const int64_t nmm_real = static_cast<int64_t>(mm_charges.size());
    // Pad point-charge buffer to a stable monotonic bucket capacity using zero-charge
    // dummy slots far away so xtbloom's CUDA backend reuses its cached plan every step
    // instead of rebuilding its GPU arena whenever one MM atom crosses cutoff_ang.
    int64_t nmm = nmm_real;
    if (nmm_real > 0) {
      if (nmm_real > pc_slot_cap_) {
        pc_slot_cap_ = ((nmm_real + 255) / 256) * 256 + 128;
      }
      nmm = pc_slot_cap_;
    }
    const int64_t atom_offsets[2] = {0, nqm};
    const double mol_charges[1] = {charge_};
    const int32_t unpaired[1] = {unpaired_};
    const int32_t spin_ch[1] = {unpaired_ > 0 ? 2 : 1};  // 1=restricted, 2=unrestricted
    const int64_t pc_offsets[2] = {0, nmm};
    const int64_t resp_offsets[2] = {0, resp_ha.empty() ? 0 : (nqm * nqm)};

    std::vector<double> pc_xyz_pad;
    std::vector<double> pc_q_pad;
    std::vector<double> pc_gammas;
    if (nmm > 0) {
      pc_xyz_pad.assign(static_cast<std::size_t>(3 * nmm), 1000.0);
      pc_q_pad.assign(static_cast<std::size_t>(nmm), 0.0);
      std::memcpy(pc_xyz_pad.data(), mm_xyz_bohr.data(),
                  static_cast<std::size_t>(3 * nmm_real) * sizeof(double));
      std::memcpy(pc_q_pad.data(), mm_charges.data(),
                  static_cast<std::size_t>(nmm_real) * sizeof(double));
      // Match libxTB / lammps-dprc legacy convention: mm_hardness <= 0 uses the model's
      // hydrogen chemical hardness (GFN2: 0.405771 Ha, GFN1: 0.470099 Ha) for every site.
      const double default_gamma = (model_id_ == xtb_abi::kModelGfn1) ? 0.470099 : 0.405771;
      const double gamma_val = (mm_hardness_ > 1.0e-6) ? mm_hardness_ : default_gamma;
      pc_gammas.assign(static_cast<std::size_t>(nmm), gamma_val);
    }

    auto make_cbuf = [](const void* ptr, size_t bytes) -> xtb_abi::ConstBuffer {
      return xtb_abi::ConstBuffer{ptr, bytes, xtb_abi::kMemHost, 0u};
    };
    auto make_buf = [](void* ptr, size_t bytes) -> xtb_abi::Buffer {
      return xtb_abi::Buffer{ptr, bytes, xtb_abi::kMemHost, 0u};
    };

    xtb_abi::BatchV2 batch{};
    batch.struct_size = sizeof(batch);
    batch.api_version = xtb_abi::kApiVersion;
    batch.batch_size = 1;
    batch.total_atoms = nqm;
    batch.total_point_charges = nmm;
    batch.total_charge_response_elements = resp_ha.empty() ? 0 : (nqm * nqm);
    batch.atom_offsets = make_cbuf(atom_offsets, sizeof(atom_offsets));
    batch.atomic_numbers = make_cbuf(qm_z.data(), static_cast<size_t>(nqm) * sizeof(int32_t));
    batch.positions = make_cbuf(qm_xyz_bohr.data(), static_cast<size_t>(nqm) * 3 * sizeof(double));
    batch.molecular_charges = make_cbuf(mol_charges, sizeof(mol_charges));
    batch.unpaired_electrons = make_cbuf(unpaired, sizeof(unpaired));
    if (nmm > 0) {
      batch.point_charge_offsets = make_cbuf(pc_offsets, sizeof(pc_offsets));
      batch.point_charge_positions =
          make_cbuf(pc_xyz_pad.data(), static_cast<size_t>(nmm) * 3 * sizeof(double));
      batch.point_charge_values =
          make_cbuf(pc_q_pad.data(), static_cast<size_t>(nmm) * sizeof(double));
      batch.point_charge_gammas =
          make_cbuf(pc_gammas.data(), static_cast<size_t>(nmm) * sizeof(double));
    }
    if (!shift_ha.empty()) {
      batch.atomic_potential_shifts =
          make_cbuf(shift_ha.data(), static_cast<size_t>(nqm) * sizeof(double));
    }
    if (!resp_ha.empty()) {
      batch.charge_response_offsets = make_cbuf(resp_offsets, sizeof(resp_offsets));
      batch.charge_response_matrix =
          make_cbuf(resp_ha.data(), static_cast<size_t>(nqm * nqm) * sizeof(double));
    }
    batch.spin_channels = make_cbuf(spin_ch, sizeof(spin_ch));

    xtb_abi::ComputeOptionsV2 opts{};
    opts.struct_size = sizeof(opts);
    opts.api_version = xtb_abi::kApiVersion;
    opts.model = model_id_;
    opts.flags = xtb_abi::kFlagEnergy | xtb_abi::kFlagForces | xtb_abi::kFlagCharges |
                 (nmm > 0 ? xtb_abi::kFlagPointForces : 0u);
    opts.max_scc_iterations = max_iter_;
    opts.charge_tolerance = qtol_;
    opts.energy_tolerance = etol_;
    opts.electronic_temperature = etemp_ha_;
    opts.scc_start_mode = xtb_abi::kSccFresh;

    QmEvalOutput out;
    out.qm_forces_ha_bohr.assign(static_cast<std::size_t>(3 * nqm), 0.0);
    out.scf_charges.assign(static_cast<std::size_t>(nqm), 0.0);
    if (nmm > 0) out.mm_forces_ha_bohr.assign(static_cast<std::size_t>(3 * nmm), 0.0);

    double energy_arr[1] = {0.0};
    int32_t scc_iter[1] = {0};
    uint8_t scc_conv[1] = {0};
    int32_t per_st[1] = {0};

    xtb_abi::BatchResultV1 res{};
    res.struct_size = sizeof(res);
    res.api_version = xtb_abi::kApiVersion;
    res.energies = make_buf(energy_arr, sizeof(energy_arr));
    res.forces = make_buf(out.qm_forces_ha_bohr.data(),
                          out.qm_forces_ha_bohr.size() * sizeof(double));
    res.atomic_charges = make_buf(out.scf_charges.data(), out.scf_charges.size() * sizeof(double));
    if (nmm > 0) {
      res.point_charge_forces =
          make_buf(out.mm_forces_ha_bohr.data(), out.mm_forces_ha_bohr.size() * sizeof(double));
    }
    res.scc_iterations = make_buf(scc_iter, sizeof(scc_iter));
    res.scc_converged = make_buf(scc_conv, sizeof(scc_conv));
    res.per_system_status = make_buf(per_st, sizeof(per_st));

    // Reuse a fixed-topology xtbloom_plan_t across MD steps (avoiding per-step CUDA arena
    // reconstruction) and use warm-start SCC when the previous step converged cleanly.
    const bool has_shift = !shift_ha.empty();
    const bool has_resp = !resp_ha.empty();
    int32_t st = xtb_abi::kStatusSuccess;
    if (!is_cuda_ && plan_create_ && plan_compute_ && plan_destroy_) {
      if (!plan_ || plan_nqm_ != nqm || plan_nmm_ != nmm || plan_has_shift_ != has_shift ||
          plan_has_resp_ != has_resp) {
        if (plan_) {
          plan_destroy_(plan_);
          plan_ = nullptr;
        }
        have_warm_ = false;
        opts.scc_start_mode = xtb_abi::kSccFresh;
        st = plan_create_(ctx_, &batch, &opts, &plan_);
        if (st != xtb_abi::kStatusSuccess || !plan_) {
          plan_ = nullptr;
          const std::string d = (last_err_ && last_err_()) ? last_err_() : "";
          throw std::runtime_error("xtbloom_plan_create failed (status=" + std::to_string(st) +
                                   "): " + d);
        }
        plan_nqm_ = nqm;
        plan_nmm_ = nmm;
        plan_has_shift_ = has_shift;
        plan_has_resp_ = has_resp;
      }
      opts.scc_start_mode = have_warm_ ? xtb_abi::kSccWarm : xtb_abi::kSccFresh;
      st = plan_compute_(plan_, &batch, &opts, &res);
      if (have_warm_ &&
          (st != xtb_abi::kStatusSuccess || per_st[0] != xtb_abi::kStatusSuccess ||
           scc_conv[0] == 0)) {
        // Automatic single fallback to FRESH SCC if warm start failed after a large jump.
        have_warm_ = false;
        opts.scc_start_mode = xtb_abi::kSccFresh;
        st = plan_compute_(plan_, &batch, &opts, &res);
      }
      have_warm_ = (st == xtb_abi::kStatusSuccess && per_st[0] == xtb_abi::kStatusSuccess &&
                    scc_conv[0] != 0);
    } else {
      st = compute_(ctx_, &batch, &opts, &res);
    }
    if (st != xtb_abi::kStatusSuccess || per_st[0] != xtb_abi::kStatusSuccess || scc_conv[0] == 0) {
      std::ostringstream oss;
      oss << "xtbloom_compute failed (status=" << st << ", sys_status=" << per_st[0]
          << ", converged=" << static_cast<int>(scc_conv[0]) << ")";
      if (last_err_) {
        if (const char* d = last_err_(); d && d[0]) oss << ": " << d;
      }
      throw std::runtime_error(oss.str());
    }
    out.energy_hartree = energy_arr[0];
    if (nmm > nmm_real) {
      out.mm_forces_ha_bohr.resize(static_cast<std::size_t>(3 * nmm_real));
    }
    return out;
  }

  void close() {
    pc_slot_cap_ = 0;
    have_warm_ = false;
    plan_nqm_ = 0;
    plan_nmm_ = 0;
    if (plan_ && plan_destroy_) plan_destroy_(plan_);
    plan_ = nullptr;
    if (ctx_ && ctx_destroy_) ctx_destroy_(ctx_);
    ctx_ = nullptr;
    if (dl_) dlclose(dl_);
    dl_ = nullptr;
  }

 private:
  void* dl_ = nullptr;
  xtb_abi::Context* ctx_ = nullptr;
  mutable xtb_abi::Plan* plan_ = nullptr;
  xtb_abi::ContextCreateFn ctx_create_ = nullptr;
  xtb_abi::ContextDestroyFn ctx_destroy_ = nullptr;
  xtb_abi::ComputeFn compute_ = nullptr;
  xtb_abi::PlanCreateFn plan_create_ = nullptr;
  xtb_abi::PlanDestroyFn plan_destroy_ = nullptr;
  xtb_abi::PlanComputeFn plan_compute_ = nullptr;
  xtb_abi::StatusStringFn status_str_ = nullptr;
  xtb_abi::LastErrorFn last_err_ = nullptr;

  int32_t model_id_ = xtb_abi::kModelGfn2;
  double charge_ = 0.0;
  int32_t unpaired_ = 0;
  double etemp_ha_ = 300.0 * kKelvinToHartree;
  int32_t max_iter_ = 250;
  double etol_ = 1e-8;
  double qtol_ = 1e-8;
  double mm_hardness_ = 0.0;
  mutable int64_t pc_slot_cap_ = 0;
  mutable int64_t plan_nqm_ = 0;
  mutable int64_t plan_nmm_ = 0;
  mutable bool plan_has_shift_ = false;
  mutable bool plan_has_resp_ = false;
  mutable bool have_warm_ = false;
  bool is_cuda_ = false;
};

// ============================================================================
// 5. Lazy dlopen GenerativeQC Driver (Exact C ABI v0/v1, Zero Link Dependency)
// ============================================================================
namespace gqc_abi {
constexpr uint32_t kAbiVersion = 0u;
constexpr int32_t kStatusSuccess = 0;
constexpr int32_t kBackendCpu = 0;
constexpr int32_t kBackendCuda = 1;
constexpr int32_t kBasisSpherical = 1;
constexpr int32_t kDfNone = 0;
constexpr int32_t kDfCpu = 1;
constexpr int32_t kDfCuda = 2;
constexpr int32_t kDfAuto = 3;
constexpr int32_t kPrecFp64 = 0;
constexpr int32_t kPrecAuto = 1;
constexpr int32_t kGuessMinao = 3;
constexpr int32_t kGuessHuckel = 5;
constexpr uint32_t kAuxRoleScf = 3u;

constexpr int32_t kMethodRhf = 1;
constexpr int32_t kMethodUhf = 2;
constexpr int32_t kMethodLdaRks = 6;
constexpr int32_t kMethodPbeRks = 7;
constexpr int32_t kMethodLdaUks = 8;
constexpr int32_t kMethodPbeUks = 9;
constexpr int32_t kMethodR2scanRks = 10;
constexpr int32_t kMethodR2scanUks = 11;
constexpr int32_t kMethodGfn2Xtb = 15;
constexpr int32_t kMethodPbeD4Rks = 18;
constexpr int32_t kMethodGfn1Xtb = 23;

struct Context;
struct System;
struct Calculation;
struct Batch;
struct KsOptions;
struct HostResources;

constexpr uint32_t kBatchEnableWarmStarts = 1u << 0;

struct ContextDesc {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t device_id;
  int32_t backend;
};

struct Atom {
  int32_t atomic_number;
  double x, y, z;
};

struct BuiltinBasisDescV1 {
  uint32_t struct_size, abi_version;
  const char* name;
  uint64_t name_count;
  const Atom* atoms;
  uint64_t atom_count;
  int32_t representation;
  int32_t charge;
  uint32_t multiplicity, reserved;
  uint64_t maximum_expansion_bytes;
  const char* expected_pack_checksum;
  uint64_t expected_pack_checksum_count;
};

struct SystemDesc {
  uint32_t struct_size;
  uint32_t abi_version;
  const Atom* atoms;
  uint32_t atom_count;
  const void* shells;
  uint32_t shell_count;
  const void* primitives;
  uint32_t primitive_count;
  int32_t charge;
  uint32_t multiplicity;
  int32_t basis_representation;
};

struct BasisShellTplV1 {
  uint32_t angular_momentum;
  uint32_t exponent_offset;
  uint32_t primitive_count;
  uint32_t coefficient_offset;
  uint32_t contraction_count;
};

struct BasisEcpTplV1 {
  uint32_t angular_momentum;
  uint32_t power;
  double exponent;
  double coefficient;
};

struct BasisElemTplV1 {
  int32_t atomic_number;
  int32_t ecp_core_electrons;
  uint32_t shell_offset;
  uint32_t shell_count;
  uint32_t ecp_term_offset;
  uint32_t ecp_term_count;
};

struct BasisTplDescV1 {
  uint32_t struct_size;
  uint32_t abi_version;
  const BasisElemTplV1* elements;
  uint32_t element_count;
  const BasisShellTplV1* shells;
  uint32_t shell_count;
  const double* exponents;
  uint32_t exponent_count;
  const double* coefficients;
  uint32_t coefficient_count;
  const BasisEcpTplV1* ecp_terms;
  uint32_t ecp_term_count;
};

struct ExternalElectrostaticsDescV1 {
  uint32_t struct_size;
  uint32_t abi_version;
  const double* point_xyz_bohr;
  const double* point_charges;
  size_t point_count;
  const double* periodic_mm_shift_hartree;
  const double* periodic_image_response_hartree;
};

struct QmmmResultDescV1 {
  uint32_t struct_size;
  uint32_t abi_version;
  double* point_forces_hartree_bohr;
  size_t point_force_capacity;
  size_t point_force_count;
  double* mulliken_charges;
  size_t mulliken_charge_capacity;
  size_t mulliken_charge_count;
};

struct NamedKsDesc {
  uint32_t struct_size;
  uint32_t abi_version;
  const char* name;
  const char* identity;
  uint64_t dispersion_maximum_bytes;
  uint64_t cpu_packed_eri_maximum_bytes;
  uint64_t cpu_df_host_maximum_bytes;
  uint32_t cpu_df_host_properties;
  uint32_t reserved;
  const HostResources* host_resources;
  uint64_t cpu_shell_eri_cache_maximum_bytes;
};

struct InitialGuessOptions {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t kind;
  uint32_t max_iterations;
  uint32_t diis_history;
  double energy_tolerance;
  double density_tolerance;
  uint64_t maximum_numeric_bytes;
  uint32_t radial_points;
  uint32_t angular_polar;
  uint32_t angular_azimuth;
};

struct MethodDesc {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t method;
  uint32_t max_iterations;
  uint32_t diis_history;
  double energy_tolerance;
  double density_tolerance;
  double screening_tolerance;
  int32_t density_fitting_mode;
  const System* density_fitting_auxiliary_basis;
  double density_fitting_relative_threshold;
  uint64_t density_fitting_memory_budget_bytes;
  int32_t precision_mode;
  uint64_t correlation_memory_budget_bytes;
  double mp2_denominator_threshold;
  const KsOptions* ks_options;
  uint32_t ccsd_max_iterations;
  uint32_t ccsd_diis_history;
  double ccsd_energy_tolerance;
  double ccsd_residual_tolerance;
  double ccsd_denominator_threshold;
  double ccsd_damping;
  double ccsd_level_shift;
  uint32_t ccsd_frozen_core;
  const InitialGuessOptions* initial_guess;
};

struct ResultDesc {
  uint32_t struct_size;
  uint32_t abi_version;
  double energy;
  double* forces;
  uint32_t force_count;
  uint32_t iterations;
  double energy_change;
  double density_rms;
  int32_t converged;
  int32_t executed_backend;
};

struct BatchInputDesc {
  uint32_t struct_size;
  uint32_t abi_version;
  const double* coordinates;
  uint32_t coordinate_count;
};

struct BatchItemResultDesc {
  uint32_t struct_size;
  uint32_t abi_version;
  int32_t status;
  double energy;
  double* forces;
  uint32_t force_count;
  uint32_t iterations;
  double energy_change;
  double density_rms;
  int32_t converged;
  int32_t executed_backend;
  uint32_t bucket_id;
  int32_t warm_start_used;
  int32_t warm_start_fallback;
};

using CtxCreateFn = int32_t (*)(const ContextDesc*, Context**);
using CtxDestroyFn = void (*)(Context*);
using CtxLastDetailFn = const char* (*)(const Context*);
using SysCreateFn = int32_t (*)(Context*, const SystemDesc*, System**);
using SysCreateBuiltinFn = int32_t (*)(Context*, const BuiltinBasisDescV1*, System**);
using SysCreateBuiltinAuxFn =
    int32_t (*)(Context*, const BuiltinBasisDescV1*, uint32_t, System**);
using SysCreateTplFn =
    int32_t (*)(Context*, const SystemDesc*, const BasisTplDescV1*, System**);
using SysCreateTplAuxFn =
    int32_t (*)(Context*, const SystemDesc*, const BasisTplDescV1*, uint32_t, System**);
using SysCreateNamedKsFn =
    int32_t (*)(Context*, const SystemDesc*, const NamedKsDesc*, System**);
using SysSetExtElecFn =
    int32_t (*)(Context*, System*, const ExternalElectrostaticsDescV1*);
using SysDestroyFn = void (*)(System*);
using CalcPrepareFn = int32_t (*)(Context*, const System*, const MethodDesc*, Calculation**);
using CalcPrepareNamedKsFn =
    int32_t (*)(Context*, const System*, const MethodDesc*, const NamedKsDesc*, Calculation**);
using CalcExecuteFn = int32_t (*)(Calculation*, ResultDesc*);
using CalcGetQmmmFn = int32_t (*)(const Calculation*, QmmmResultDescV1*);
using CalcDestroyFn = void (*)(Calculation*);
using BatchPrepareFn =
    int32_t (*)(Context*, const System* const*, uint32_t, const MethodDesc*, uint32_t, Batch**);
using BatchSetExtElecFn =
    int32_t (*)(Batch*, uint32_t, const ExternalElectrostaticsDescV1*);
using BatchExecuteFn =
    int32_t (*)(Batch*, const BatchInputDesc*, uint32_t, BatchItemResultDesc*, uint32_t);
using BatchGetQmmmFn = int32_t (*)(const Batch*, uint32_t, QmmmResultDescV1*);
using BatchDestroyFn = void (*)(Batch*);
}  // namespace gqc_abi

class GenerativeQcBatchSession;

class GenerativeQcDriver {
 public:
  ~GenerativeQcDriver() { close(); }

  void init(const std::string& lib_path,
            const std::string& method,
            const std::string& basis,
            const std::string& aux_basis,
            const std::string& df_mode,
            const std::string& precision,
            const std::string& initial_guess,
            const std::string& backend,
            int32_t device_id,
            int32_t charge,
            int32_t multiplicity,
            int32_t max_iter,
            double etol,
            double dtol) {
    close();
    basis_ = basis.empty() ? "def2-svp" : basis;
    aux_basis_ = aux_basis;
    charge_ = charge;
    multiplicity_ = static_cast<uint32_t>(std::max<int32_t>(1, multiplicity));
    max_iter_ = static_cast<uint32_t>(max_iter > 0 ? max_iter : 128);
    etol_ = (etol > 0.0) ? etol : 1e-9;
    dtol_ = (dtol > 0.0) ? dtol : 1e-8;

    const std::string blow = to_lower_str(backend);
    use_cuda_ = (blow != "cpu");

    const std::string dflow = to_lower_str(df_mode);
    if (dflow == "cpu") df_mode_ = gqc_abi::kDfCpu;
    else if (dflow == "cuda" || dflow == "gpu") df_mode_ = gqc_abi::kDfCuda;
    else if (dflow == "auto") df_mode_ = gqc_abi::kDfAuto;
    else df_mode_ = aux_basis_.empty() ? gqc_abi::kDfNone : gqc_abi::kDfAuto;

    const std::string plow = to_lower_str(precision);
    prec_mode_ = (plow == "auto") ? gqc_abi::kPrecAuto : gqc_abi::kPrecFp64;

    const std::string glow = to_lower_str(initial_guess);
    if (glow == "huckel") guess_kind_ = gqc_abi::kGuessHuckel;
    else if (glow == "minao") guess_kind_ = gqc_abi::kGuessMinao;
    else guess_kind_ = 0;

    resolve_method(method, multiplicity_);

    if (is_xtb_) {
      // Semiempirical GFN-xTB uses its intrinsic minimal basis and FP64 SCC without Gaussian DF.
      basis_.clear();
      aux_basis_.clear();
      df_mode_ = gqc_abi::kDfNone;
      prec_mode_ = gqc_abi::kPrecFp64;
      guess_kind_ = 0;
    } else {
      if (bse::is_bse_path(basis_)) custom_basis_ = bse::BasisSet::load_file(basis_);
      if (bse::is_bse_path(aux_basis_)) custom_aux_basis_ = bse::BasisSet::load_file(aux_basis_);
    }

    std::vector<std::string> candidates;
    if (!lib_path.empty()) candidates.push_back(lib_path);
    if (const char* env = std::getenv("GMD_GENERATIVEQC_LIB"); env && env[0]) {
      candidates.emplace_back(env);
    }
    candidates.emplace_back("libgenerativeqc.so");
    candidates.emplace_back("libgenerativeqc.so.0");

    std::string last_dl_err;
    for (const auto& p : candidates) {
      dl_ = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (dl_) break;
      if (const char* e = dlerror()) last_dl_err = e;
    }
    if (!dl_) {
      throw std::runtime_error("QM/MM GenerativeQC: failed to dlopen libgenerativeqc.so (" +
                               last_dl_err + "). Pass qmmm.lib_path or set GMD_GENERATIVEQC_LIB.");
    }

    auto load_sym = [&](const char* name) -> void* {
      void* s = dlsym(dl_, name);
      if (!s) {
        close();
        throw std::runtime_error(std::string("QM/MM GenerativeQC: missing symbol ") + name);
      }
      return s;
    };
    ctx_create_ = reinterpret_cast<gqc_abi::CtxCreateFn>(load_sym("generativeqc_context_create"));
    ctx_destroy_ =
        reinterpret_cast<gqc_abi::CtxDestroyFn>(load_sym("generativeqc_context_destroy"));
    ctx_detail_ = reinterpret_cast<gqc_abi::CtxLastDetailFn>(
        load_sym("generativeqc_context_get_last_detail"));
    sys_create_ = reinterpret_cast<gqc_abi::SysCreateFn>(load_sym("generativeqc_system_create"));
    sys_builtin_ = reinterpret_cast<gqc_abi::SysCreateBuiltinFn>(
        load_sym("generativeqc_system_create_builtin_basis_v1"));
    sys_builtin_aux_ = reinterpret_cast<gqc_abi::SysCreateBuiltinAuxFn>(
        load_sym("generativeqc_system_create_builtin_auxiliary_v1"));
    sys_tpl_ = reinterpret_cast<gqc_abi::SysCreateTplFn>(
        load_sym("generativeqc_system_create_basis_template_v1"));
    sys_tpl_aux_ = reinterpret_cast<gqc_abi::SysCreateTplAuxFn>(
        load_sym("generativeqc_system_create_basis_template_auxiliary_v1"));
    sys_named_ks_ = reinterpret_cast<gqc_abi::SysCreateNamedKsFn>(
        load_sym("generativeqc_system_create_named_ks_v1"));
    sys_set_ext_ = reinterpret_cast<gqc_abi::SysSetExtElecFn>(
        load_sym("generativeqc_system_set_external_electrostatics_v1"));
    sys_destroy_ = reinterpret_cast<gqc_abi::SysDestroyFn>(load_sym("generativeqc_system_destroy"));
    calc_prep_ =
        reinterpret_cast<gqc_abi::CalcPrepareFn>(load_sym("generativeqc_calculation_prepare"));
    calc_prep_named_ = reinterpret_cast<gqc_abi::CalcPrepareNamedKsFn>(
        load_sym("generativeqc_calculation_prepare_named_ks_v1"));
    calc_exec_ =
        reinterpret_cast<gqc_abi::CalcExecuteFn>(load_sym("generativeqc_calculation_execute"));
    calc_qmmm_ = reinterpret_cast<gqc_abi::CalcGetQmmmFn>(
        load_sym("generativeqc_calculation_get_qmmm_result_v1"));
    calc_destroy_ =
        reinterpret_cast<gqc_abi::CalcDestroyFn>(load_sym("generativeqc_calculation_destroy"));

    gqc_abi::ContextDesc cd{};
    cd.struct_size = sizeof(cd);
    cd.abi_version = gqc_abi::kAbiVersion;
    cd.device_id = device_id;
    cd.backend = use_cuda_ ? gqc_abi::kBackendCuda : gqc_abi::kBackendCpu;
    const int32_t st = ctx_create_(&cd, &ctx_);
    if (st != gqc_abi::kStatusSuccess || !ctx_) {
      const std::string detail = (ctx_ && ctx_detail_ && ctx_detail_(ctx_)) ? ctx_detail_(ctx_) : "";
      close();
      throw std::runtime_error("generativeqc_context_create failed: " + detail);
    }
  }

  QmEvalOutput eval(const std::vector<int32_t>& qm_z,
                    const std::vector<double>& qm_xyz_bohr,
                    const std::vector<double>& mm_xyz_bohr,
                    const std::vector<double>& mm_charges,
                    const std::vector<double>& shift_ha,
                    const std::vector<double>& resp_ha) const {
    const std::size_t nqm = qm_z.size();
    const std::size_t nmm = mm_charges.size();
    std::vector<gqc_abi::Atom> atoms(nqm);
    for (std::size_t i = 0; i < nqm; ++i) {
      atoms[i].atomic_number = qm_z[i];
      atoms[i].x = qm_xyz_bohr[3 * i + 0];
      atoms[i].y = qm_xyz_bohr[3 * i + 1];
      atoms[i].z = qm_xyz_bohr[3 * i + 2];
    }

    gqc_abi::System* sys = nullptr;
    gqc_abi::System* aux_sys = nullptr;
    gqc_abi::Calculation* calc = nullptr;
    struct Guard {
      gqc_abi::CalcDestroyFn cd;
      gqc_abi::SysDestroyFn sd;
      gqc_abi::Calculation** c;
      gqc_abi::System** a;
      gqc_abi::System** s;
      ~Guard() {
        if (*c && cd) cd(*c);
        if (*a && sd) sd(*a);
        if (*s && sd) sd(*s);
      }
    } guard{calc_destroy_, sys_destroy_, &calc, &aux_sys, &sys};

    auto check_st = [&](const char* what, int32_t st) {
      if (st != gqc_abi::kStatusSuccess) {
        std::ostringstream oss;
        oss << "GenerativeQC " << what << " failed (status=" << st << ")";
        if (ctx_ && ctx_detail_) {
          if (const char* d = ctx_detail_(ctx_); d && d[0]) oss << ": " << d;
        }
        throw std::runtime_error(oss.str());
      }
    };

    struct MaterializedTpl {
      std::vector<gqc_abi::BasisElemTplV1> elems;
      std::vector<gqc_abi::BasisShellTplV1> shells;
      std::vector<double> exps;
      std::vector<double> coefs;
      std::vector<gqc_abi::BasisEcpTplV1> ecps;
      gqc_abi::BasisTplDescV1 desc() const {
        gqc_abi::BasisTplDescV1 d{};
        d.struct_size = sizeof(d);
        d.abi_version = gqc_abi::kAbiVersion;
        d.elements = elems.empty() ? nullptr : elems.data();
        d.element_count = static_cast<uint32_t>(elems.size());
        d.shells = shells.empty() ? nullptr : shells.data();
        d.shell_count = static_cast<uint32_t>(shells.size());
        d.exponents = exps.empty() ? nullptr : exps.data();
        d.exponent_count = static_cast<uint32_t>(exps.size());
        d.coefficients = coefs.empty() ? nullptr : coefs.data();
        d.coefficient_count = static_cast<uint32_t>(coefs.size());
        d.ecp_terms = ecps.empty() ? nullptr : ecps.data();
        d.ecp_term_count = static_cast<uint32_t>(ecps.size());
        return d;
      }
    };

    auto materialize = [&](const bse::BasisSet& bs) -> MaterializedTpl {
      std::vector<int32_t> uz = qm_z;
      std::sort(uz.begin(), uz.end());
      uz.erase(std::unique(uz.begin(), uz.end()), uz.end());
      MaterializedTpl tpl;
      for (int32_t z : uz) {
        auto it = bs.elements.find(z);
        if (it == bs.elements.end()) {
          throw std::runtime_error("BSE basis '" + bs.name + "' missing Z=" + std::to_string(z));
        }
        const auto& el = it->second;
        const uint32_t sh_off = static_cast<uint32_t>(tpl.shells.size());
        for (const auto& sh : el.shells) {
          const uint32_t eo = static_cast<uint32_t>(tpl.exps.size());
          const uint32_t co = static_cast<uint32_t>(tpl.coefs.size());
          tpl.exps.insert(tpl.exps.end(), sh.exponents.begin(), sh.exponents.end());
          for (const auto& row : sh.coefficients) {
            tpl.coefs.insert(tpl.coefs.end(), row.begin(), row.end());
          }
          gqc_abi::BasisShellTplV1 st{};
          st.angular_momentum = sh.angular_momentum;
          st.exponent_offset = eo;
          st.primitive_count = static_cast<uint32_t>(sh.exponents.size());
          st.coefficient_offset = co;
          st.contraction_count = static_cast<uint32_t>(sh.coefficients.size());
          tpl.shells.push_back(st);
        }
        const uint32_t ecp_off = static_cast<uint32_t>(tpl.ecps.size());
        for (const auto& et : el.ecp_terms) {
          tpl.ecps.push_back({et.angular_momentum, et.power, et.exponent, et.coefficient});
        }
        gqc_abi::BasisElemTplV1 etpl{};
        etpl.atomic_number = el.atomic_number;
        etpl.ecp_core_electrons = el.ecp_core_electrons;
        etpl.shell_offset = sh_off;
        etpl.shell_count = static_cast<uint32_t>(tpl.shells.size() - sh_off);
        etpl.ecp_term_offset = ecp_off;
        etpl.ecp_term_count = static_cast<uint32_t>(tpl.ecps.size() - ecp_off);
        tpl.elems.push_back(etpl);
      }
      return tpl;
    };

    const std::string basis_low = to_lower_str(basis_);
    const bool use_bound = !custom_basis_.has_value() && is_named_ks_ &&
                           (basis_low.empty() || basis_low == "auto" || basis_low == "bound" ||
                            basis_low == "default");

    gqc_abi::SystemDesc sdesc{};
    sdesc.struct_size = sizeof(sdesc);
    sdesc.abi_version = gqc_abi::kAbiVersion;
    sdesc.atoms = atoms.data();
    sdesc.atom_count = static_cast<uint32_t>(nqm);
    sdesc.charge = charge_;
    sdesc.multiplicity = multiplicity_;
    sdesc.basis_representation = gqc_abi::kBasisSpherical;

    gqc_abi::BuiltinBasisDescV1 bdesc{};
    bdesc.struct_size = sizeof(bdesc);
    bdesc.abi_version = gqc_abi::kAbiVersion;
    bdesc.name = basis_.c_str();
    bdesc.name_count = basis_.size();
    bdesc.atoms = atoms.data();
    bdesc.atom_count = nqm;
    bdesc.representation = gqc_abi::kBasisSpherical;
    bdesc.charge = charge_;
    bdesc.multiplicity = multiplicity_;

    if (is_xtb_) {
      check_st("system_create", sys_create_(ctx_, &sdesc, &sys));
    } else if (custom_basis_.has_value()) {
      const auto tpl = materialize(*custom_basis_);
      const auto tdesc = tpl.desc();
      check_st("system_create_basis_template_v1", sys_tpl_(ctx_, &sdesc, &tdesc, &sys));
    } else if (use_bound) {
      gqc_abi::NamedKsDesc nd{};
      nd.struct_size = sizeof(nd);
      nd.abi_version = gqc_abi::kAbiVersion;
      nd.name = named_ks_name_.c_str();
      nd.dispersion_maximum_bytes = 256ULL << 20;
      check_st("system_create_named_ks_v1", sys_named_ks_(ctx_, &sdesc, &nd, &sys));
    } else {
      check_st("system_create_builtin_basis_v1", sys_builtin_(ctx_, &bdesc, &sys));
    }

    const bool has_ext = (nmm > 0) || !shift_ha.empty() || !resp_ha.empty();
    if (has_ext) {
      gqc_abi::ExternalElectrostaticsDescV1 ed{};
      ed.struct_size = sizeof(ed);
      ed.abi_version = gqc_abi::kAbiVersion;
      ed.point_xyz_bohr = (nmm > 0) ? mm_xyz_bohr.data() : nullptr;
      ed.point_charges = (nmm > 0) ? mm_charges.data() : nullptr;
      ed.point_count = nmm;
      ed.periodic_mm_shift_hartree = shift_ha.empty() ? nullptr : shift_ha.data();
      ed.periodic_image_response_hartree = resp_ha.empty() ? nullptr : resp_ha.data();
      check_st("system_set_external_electrostatics_v1", sys_set_ext_(ctx_, sys, &ed));
    }

    if (!aux_basis_.empty()) {
      const bool is_hf = (carrier_ == gqc_abi::kMethodRhf || carrier_ == gqc_abi::kMethodUhf);
      const bool use_role =
          use_cuda_ && (df_mode_ == gqc_abi::kDfCuda || df_mode_ == gqc_abi::kDfAuto) &&
          (is_hf || is_named_ks_);
      if (custom_aux_basis_.has_value()) {
        const auto atpl = materialize(*custom_aux_basis_);
        const auto atdesc = atpl.desc();
        if (use_role) {
          check_st("system_create_basis_template_auxiliary_v1",
                   sys_tpl_aux_(ctx_, &sdesc, &atdesc, gqc_abi::kAuxRoleScf, &aux_sys));
        } else {
          check_st("system_create_basis_template_v1(aux)",
                   sys_tpl_(ctx_, &sdesc, &atdesc, &aux_sys));
        }
      } else {
        gqc_abi::BuiltinBasisDescV1 adesc = bdesc;
        adesc.name = aux_basis_.c_str();
        adesc.name_count = aux_basis_.size();
        if (use_role) {
          check_st("system_create_builtin_auxiliary_v1",
                   sys_builtin_aux_(ctx_, &adesc, gqc_abi::kAuxRoleScf, &aux_sys));
        } else {
          check_st("system_create_builtin_basis_v1(aux)",
                   sys_builtin_(ctx_, &adesc, &aux_sys));
        }
      }
    }

    gqc_abi::MethodDesc md{};
    md.struct_size = sizeof(md);
    md.abi_version = gqc_abi::kAbiVersion;
    md.method = carrier_;
    md.max_iterations = max_iter_;
    md.diis_history = 8u;
    md.energy_tolerance = etol_;
    md.density_tolerance = dtol_;
    md.screening_tolerance = 1e-12;
    md.precision_mode = prec_mode_;
    gqc_abi::InitialGuessOptions ig{};
    if (guess_kind_ != 0) {
      ig.struct_size = sizeof(ig);
      ig.abi_version = gqc_abi::kAbiVersion;
      ig.kind = guess_kind_;
      md.initial_guess = &ig;
    }
    if (aux_sys) {
      md.density_fitting_auxiliary_basis = aux_sys;
      md.density_fitting_relative_threshold = 1e-10;
      md.density_fitting_mode =
          (df_mode_ == gqc_abi::kDfNone) ? gqc_abi::kDfAuto : df_mode_;
    } else {
      md.density_fitting_mode = df_mode_;
    }

    if (is_named_ks_) {
      gqc_abi::NamedKsDesc nd{};
      nd.struct_size = sizeof(nd);
      nd.abi_version = gqc_abi::kAbiVersion;
      nd.name = named_ks_name_.c_str();
      nd.dispersion_maximum_bytes = 256ULL << 20;
      check_st("calculation_prepare_named_ks_v1", calc_prep_named_(ctx_, sys, &md, &nd, &calc));
    } else {
      check_st("calculation_prepare", calc_prep_(ctx_, sys, &md, &calc));
    }

    QmEvalOutput out;
    out.qm_forces_ha_bohr.assign(3 * nqm, 0.0);
    out.scf_charges.assign(nqm, 0.0);
    if (nmm > 0) out.mm_forces_ha_bohr.assign(3 * nmm, 0.0);

    gqc_abi::ResultDesc rd{};
    rd.struct_size = sizeof(rd);
    rd.abi_version = gqc_abi::kAbiVersion;
    rd.forces = out.qm_forces_ha_bohr.data();
    rd.force_count = static_cast<uint32_t>(out.qm_forces_ha_bohr.size());
    check_st("calculation_execute", calc_exec_(calc, &rd));
    if (rd.converged == 0) {
      throw std::runtime_error("GenerativeQC SCF did not converge");
    }
    out.energy_hartree = rd.energy;

    if (has_ext) {
      gqc_abi::QmmmResultDescV1 qd{};
      qd.struct_size = sizeof(qd);
      qd.abi_version = gqc_abi::kAbiVersion;
      if (nmm > 0) {
        qd.point_forces_hartree_bohr = out.mm_forces_ha_bohr.data();
        qd.point_force_capacity = out.mm_forces_ha_bohr.size();
      }
      qd.mulliken_charges = out.scf_charges.data();
      qd.mulliken_charge_capacity = out.scf_charges.size();
      check_st("calculation_get_qmmm_result_v1", calc_qmmm_(calc, &qd));
    }
    return out;
  }

  bool is_xtb() const noexcept { return is_xtb_; }
  int32_t carrier() const noexcept { return carrier_; }
  bool use_cuda() const noexcept { return use_cuda_; }
  int32_t charge() const noexcept { return charge_; }
  uint32_t multiplicity() const noexcept { return multiplicity_; }

  void close() {
    if (ctx_ && ctx_destroy_) ctx_destroy_(ctx_);
    ctx_ = nullptr;
    if (dl_) dlclose(dl_);
    dl_ = nullptr;
  }

 private:
  friend class GenerativeQcBatchSession;
  void resolve_method(const std::string& raw, uint32_t mult) {
    const std::string low = to_lower_str(raw.empty() ? "pbe" : raw);
    const bool open = mult > 1u;
    is_named_ks_ = false;
    is_xtb_ = false;
    named_ks_name_.clear();
    if (low == "gfn2" || low == "gfn2-xtb" || low == "gfn2_xtb") {
      carrier_ = gqc_abi::kMethodGfn2Xtb;
      is_xtb_ = true;
      return;
    }
    if (low == "gfn1" || low == "gfn1-xtb" || low == "gfn1_xtb") {
      carrier_ = gqc_abi::kMethodGfn1Xtb;
      is_xtb_ = true;
      return;
    }
    if (low == "rhf") { carrier_ = gqc_abi::kMethodRhf; return; }
    if (low == "uhf") { carrier_ = gqc_abi::kMethodUhf; return; }
    if (low == "hf") { carrier_ = open ? gqc_abi::kMethodUhf : gqc_abi::kMethodRhf; return; }
    if (low == "lda" || low == "lda-rks") {
      carrier_ = open ? gqc_abi::kMethodLdaUks : gqc_abi::kMethodLdaRks;
      return;
    }
    if (low == "lda-uks") { carrier_ = gqc_abi::kMethodLdaUks; return; }
    if (low == "pbe" || low == "pbe-rks") {
      carrier_ = open ? gqc_abi::kMethodPbeUks : gqc_abi::kMethodPbeRks;
      return;
    }
    if (low == "pbe-uks") { carrier_ = gqc_abi::kMethodPbeUks; return; }
    if (low == "r2scan" || low == "r2scan-rks") {
      carrier_ = open ? gqc_abi::kMethodR2scanUks : gqc_abi::kMethodR2scanRks;
      return;
    }
    if (low == "r2scan-uks") { carrier_ = gqc_abi::kMethodR2scanUks; return; }
    if (low == "pbe-d4" || low == "pbe-d4-rks") { carrier_ = gqc_abi::kMethodPbeD4Rks; return; }

    is_named_ks_ = true;
    named_ks_name_ = low;
    bool named_open = open;
    if (named_ks_name_.size() >= 4 &&
        named_ks_name_.compare(named_ks_name_.size() - 4, 4, "-uks") == 0) {
      named_open = true;
    } else if (named_ks_name_.size() >= 4 &&
               named_ks_name_.compare(named_ks_name_.size() - 4, 4, "-rks") == 0) {
      named_open = false;
    } else {
      named_ks_name_ += (open ? "-uks" : "-rks");
    }
    carrier_ = named_open ? gqc_abi::kMethodPbeUks : gqc_abi::kMethodPbeRks;
  }

  void* dl_ = nullptr;
  gqc_abi::Context* ctx_ = nullptr;
  gqc_abi::CtxCreateFn ctx_create_ = nullptr;
  gqc_abi::CtxDestroyFn ctx_destroy_ = nullptr;
  gqc_abi::CtxLastDetailFn ctx_detail_ = nullptr;
  gqc_abi::SysCreateFn sys_create_ = nullptr;
  gqc_abi::SysCreateBuiltinFn sys_builtin_ = nullptr;
  gqc_abi::SysCreateBuiltinAuxFn sys_builtin_aux_ = nullptr;
  gqc_abi::SysCreateTplFn sys_tpl_ = nullptr;
  gqc_abi::SysCreateTplAuxFn sys_tpl_aux_ = nullptr;
  gqc_abi::SysCreateNamedKsFn sys_named_ks_ = nullptr;
  gqc_abi::SysSetExtElecFn sys_set_ext_ = nullptr;
  gqc_abi::SysDestroyFn sys_destroy_ = nullptr;
  gqc_abi::CalcPrepareFn calc_prep_ = nullptr;
  gqc_abi::CalcPrepareNamedKsFn calc_prep_named_ = nullptr;
  gqc_abi::CalcExecuteFn calc_exec_ = nullptr;
  gqc_abi::CalcGetQmmmFn calc_qmmm_ = nullptr;
  gqc_abi::CalcDestroyFn calc_destroy_ = nullptr;

  std::string basis_;
  std::string aux_basis_;
  std::optional<bse::BasisSet> custom_basis_;
  std::optional<bse::BasisSet> custom_aux_basis_;
  int32_t carrier_ = gqc_abi::kMethodPbeRks;
  bool is_named_ks_ = false;
  bool is_xtb_ = false;
  std::string named_ks_name_;
  bool use_cuda_ = true;
  int32_t df_mode_ = gqc_abi::kDfNone;
  int32_t prec_mode_ = gqc_abi::kPrecFp64;
  int32_t guess_kind_ = 0;
  int32_t charge_ = 0;
  uint32_t multiplicity_ = 1u;
  uint32_t max_iter_ = 128u;
  double etol_ = 1e-9;
  double dtol_ = 1e-8;
};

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

// Persistent multi-window GenerativeQC GFN2-xTB QM/MM batch session (warm-started across MD steps).
class GenerativeQcBatchSession {
 public:
  GenerativeQcBatchSession(const GenerativeQcDriver& drv, const std::vector<BatchQmInput>& init_items)
      : drv_(drv), n_items_(init_items.size()) {
    if (!drv_.dl_ || !drv_.ctx_ || !drv_.is_xtb_) {
      throw std::runtime_error(
          "Batched QM/MM requires engine='generativeqc' with semiempirical GFN2-xTB");
    }
    if (n_items_ == 0) {
      throw std::runtime_error("GenerativeQcBatchSession requires at least one window");
    }
    auto load_sym = [&](const char* name) -> void* {
      void* s = dlsym(drv_.dl_, name);
      if (!s) {
        throw std::runtime_error(
            std::string("QM/MM batched execution requires GenerativeQC symbol ") + name);
      }
      return s;
    };
    batch_prep_ = reinterpret_cast<gqc_abi::BatchPrepareFn>(load_sym("generativeqc_batch_prepare"));
    batch_set_ext_ = reinterpret_cast<gqc_abi::BatchSetExtElecFn>(
        load_sym("generativeqc_batch_set_external_electrostatics_v1"));
    batch_exec_ = reinterpret_cast<gqc_abi::BatchExecuteFn>(load_sym("generativeqc_batch_execute"));
    batch_qmmm_ = reinterpret_cast<gqc_abi::BatchGetQmmmFn>(
        load_sym("generativeqc_batch_get_qmmm_result_v1"));
    batch_destroy_ =
        reinterpret_cast<gqc_abi::BatchDestroyFn>(load_sym("generativeqc_batch_destroy"));

    std::vector<gqc_abi::System*> sys_handles(n_items_, nullptr);
    struct SysGuard {
      gqc_abi::SysDestroyFn fn;
      std::vector<gqc_abi::System*>& v;
      ~SysGuard() {
        for (auto* s : v) {
          if (s && fn) fn(s);
        }
      }
    } guard{drv_.sys_destroy_, sys_handles};

    for (std::size_t b = 0; b < n_items_; ++b) {
      const auto& item = init_items[b];
      const std::size_t nqm = item.qm_z->size();
      std::vector<gqc_abi::Atom> atoms(nqm);
      for (std::size_t i = 0; i < nqm; ++i) {
        atoms[i].atomic_number = (*item.qm_z)[i];
        atoms[i].x = (*item.qm_xyz_ang)[3 * i + 0] / kBohrToAng;
        atoms[i].y = (*item.qm_xyz_ang)[3 * i + 1] / kBohrToAng;
        atoms[i].z = (*item.qm_xyz_ang)[3 * i + 2] / kBohrToAng;
      }
      gqc_abi::SystemDesc sdesc{};
      sdesc.struct_size = sizeof(sdesc);
      sdesc.abi_version = gqc_abi::kAbiVersion;
      sdesc.atoms = atoms.data();
      sdesc.atom_count = static_cast<uint32_t>(nqm);
      sdesc.charge = item.charge;
      sdesc.multiplicity = item.multiplicity;
      sdesc.basis_representation = gqc_abi::kBasisSpherical;
      check_st("system_create", drv_.sys_create_(drv_.ctx_, &sdesc, &sys_handles[b]));

      const std::size_t nmm = item.mm_charges ? item.mm_charges->size() : 0u;
      const bool has_ext = (nmm > 0) || (item.shift_ha && !item.shift_ha->empty()) ||
                           (item.resp_ha && !item.resp_ha->empty());
      if (has_ext) {
        std::vector<double> mm_bohr(3 * nmm);
        for (std::size_t k = 0; k < 3 * nmm; ++k) mm_bohr[k] = (*item.mm_xyz_ang)[k] / kBohrToAng;
        gqc_abi::ExternalElectrostaticsDescV1 ed{};
        ed.struct_size = sizeof(ed);
        ed.abi_version = gqc_abi::kAbiVersion;
        ed.point_xyz_bohr = (nmm > 0) ? mm_bohr.data() : nullptr;
        ed.point_charges = (nmm > 0) ? item.mm_charges->data() : nullptr;
        ed.point_count = nmm;
        ed.periodic_mm_shift_hartree =
            (item.shift_ha && !item.shift_ha->empty()) ? item.shift_ha->data() : nullptr;
        ed.periodic_image_response_hartree =
            (item.resp_ha && !item.resp_ha->empty()) ? item.resp_ha->data() : nullptr;
        check_st("system_set_external_electrostatics_v1",
                 drv_.sys_set_ext_(drv_.ctx_, sys_handles[b], &ed));
      }
    }

    gqc_abi::MethodDesc md{};
    md.struct_size = sizeof(md);
    md.abi_version = gqc_abi::kAbiVersion;
    md.method = drv_.carrier_;
    md.max_iterations = drv_.max_iter_;
    md.diis_history = 8u;
    md.energy_tolerance = drv_.etol_;
    md.density_tolerance = drv_.dtol_;
    md.screening_tolerance = 1e-12;
    md.density_fitting_mode = gqc_abi::kDfNone;
    md.precision_mode = gqc_abi::kPrecFp64;

    check_st("batch_prepare",
             batch_prep_(drv_.ctx_, sys_handles.data(), static_cast<uint32_t>(n_items_), &md,
                         gqc_abi::kBatchEnableWarmStarts, &batch_));
  }

  ~GenerativeQcBatchSession() {
    if (batch_ && batch_destroy_) batch_destroy_(batch_);
    batch_ = nullptr;
  }

  GenerativeQcBatchSession(const GenerativeQcBatchSession&) = delete;
  GenerativeQcBatchSession& operator=(const GenerativeQcBatchSession&) = delete;

  void eval(const std::vector<BatchQmInput>& items, std::vector<QmEvalOutput>& outputs) {
    if (items.size() != n_items_) {
      throw std::runtime_error("GenerativeQcBatchSession::eval item count mismatch");
    }
    outputs.resize(n_items_);
    qm_bohr_buf_.resize(n_items_);
    std::vector<gqc_abi::BatchInputDesc> b_inputs(n_items_);
    std::vector<gqc_abi::BatchItemResultDesc> b_results(n_items_);
    std::vector<uint8_t> has_ext_vec(n_items_, 0u);

    for (std::size_t b = 0; b < n_items_; ++b) {
      const auto& item = items[b];
      const std::size_t nqm = item.qm_z->size();
      const std::size_t nmm = item.mm_charges ? item.mm_charges->size() : 0u;

      auto& qxyz = qm_bohr_buf_[b];
      qxyz.resize(3 * nqm);
      for (std::size_t k = 0; k < 3 * nqm; ++k) qxyz[k] = (*item.qm_xyz_ang)[k] / kBohrToAng;

      const bool has_ext = (nmm > 0) || (item.shift_ha && !item.shift_ha->empty()) ||
                           (item.resp_ha && !item.resp_ha->empty());
      has_ext_vec[b] = has_ext ? 1u : 0u;
      if (has_ext) {
        mm_bohr_scratch_.resize(3 * nmm);
        for (std::size_t k = 0; k < 3 * nmm; ++k) {
          mm_bohr_scratch_[k] = (*item.mm_xyz_ang)[k] / kBohrToAng;
        }
        gqc_abi::ExternalElectrostaticsDescV1 ed{};
        ed.struct_size = sizeof(ed);
        ed.abi_version = gqc_abi::kAbiVersion;
        ed.point_xyz_bohr = (nmm > 0) ? mm_bohr_scratch_.data() : nullptr;
        ed.point_charges = (nmm > 0) ? item.mm_charges->data() : nullptr;
        ed.point_count = nmm;
        ed.periodic_mm_shift_hartree =
            (item.shift_ha && !item.shift_ha->empty()) ? item.shift_ha->data() : nullptr;
        ed.periodic_image_response_hartree =
            (item.resp_ha && !item.resp_ha->empty()) ? item.resp_ha->data() : nullptr;
        check_st("batch_set_external_electrostatics_v1",
                 batch_set_ext_(batch_, static_cast<uint32_t>(b), &ed));
      } else {
        check_st("batch_set_external_electrostatics_v1(clear)",
                 batch_set_ext_(batch_, static_cast<uint32_t>(b), nullptr));
      }

      auto& out = outputs[b];
      out.qm_forces_ha_bohr.assign(3 * nqm, 0.0);
      out.scf_charges.assign(nqm, 0.0);
      out.mm_forces_ha_bohr.assign(3 * nmm, 0.0);

      b_inputs[b] = {};
      b_inputs[b].struct_size = sizeof(b_inputs[b]);
      b_inputs[b].abi_version = gqc_abi::kAbiVersion;
      b_inputs[b].coordinates = qxyz.data();
      b_inputs[b].coordinate_count = static_cast<uint32_t>(qxyz.size());

      b_results[b] = {};
      b_results[b].struct_size = sizeof(b_results[b]);
      b_results[b].abi_version = gqc_abi::kAbiVersion;
      b_results[b].forces = out.qm_forces_ha_bohr.data();
      b_results[b].force_count = static_cast<uint32_t>(out.qm_forces_ha_bohr.size());
    }

    check_st("batch_execute",
             batch_exec_(batch_, b_inputs.data(), static_cast<uint32_t>(n_items_),
                         b_results.data(), static_cast<uint32_t>(n_items_)));

    for (std::size_t b = 0; b < n_items_; ++b) {
      if (b_results[b].status != gqc_abi::kStatusSuccess || b_results[b].converged == 0) {
        std::ostringstream oss;
        oss << "GenerativeQC batch window " << b << " failed (status=" << b_results[b].status
            << ", converged=" << b_results[b].converged << ")";
        if (drv_.ctx_ && drv_.ctx_detail_) {
          if (const char* d = drv_.ctx_detail_(drv_.ctx_); d && d[0]) oss << ": " << d;
        }
        throw std::runtime_error(oss.str());
      }
      outputs[b].energy_hartree = b_results[b].energy;
      if (has_ext_vec[b]) {
        const std::size_t nmm = items[b].mm_charges ? items[b].mm_charges->size() : 0u;
        gqc_abi::QmmmResultDescV1 qd{};
        qd.struct_size = sizeof(qd);
        qd.abi_version = gqc_abi::kAbiVersion;
        if (nmm > 0) {
          qd.point_forces_hartree_bohr = outputs[b].mm_forces_ha_bohr.data();
          qd.point_force_capacity = outputs[b].mm_forces_ha_bohr.size();
        }
        qd.mulliken_charges = outputs[b].scf_charges.data();
        qd.mulliken_charge_capacity = outputs[b].scf_charges.size();
        check_st("batch_get_qmmm_result_v1",
                 batch_qmmm_(batch_, static_cast<uint32_t>(b), &qd));
      }
    }
  }

 private:
  void check_st(const char* what, int32_t st) const {
    if (st != gqc_abi::kStatusSuccess) {
      std::ostringstream oss;
      oss << "GenerativeQC " << what << " failed (status=" << st << ")";
      if (drv_.ctx_ && drv_.ctx_detail_) {
        if (const char* d = drv_.ctx_detail_(drv_.ctx_); d && d[0]) oss << ": " << d;
      }
      throw std::runtime_error(oss.str());
    }
  }

  const GenerativeQcDriver& drv_;
  std::size_t n_items_ = 0;
  gqc_abi::Batch* batch_ = nullptr;
  gqc_abi::BatchPrepareFn batch_prep_ = nullptr;
  gqc_abi::BatchSetExtElecFn batch_set_ext_ = nullptr;
  gqc_abi::BatchExecuteFn batch_exec_ = nullptr;
  gqc_abi::BatchGetQmmmFn batch_qmmm_ = nullptr;
  gqc_abi::BatchDestroyFn batch_destroy_ = nullptr;
  std::vector<std::vector<double>> qm_bohr_buf_;
  std::vector<double> mm_bohr_scratch_;
};

// ============================================================================
// 6. Unified QM/MM Manager (Host Coordination for Both CUDA & CPU Engines)
// ============================================================================
struct LinkAtomState {
  int32_t qm_local_pos = -1;  // index into qm_atoms [0..n_qm-1]
  int32_t qm_sys_idx = -1;    // 0-based system atom index
  int32_t mm_sys_idx = -1;    // 0-based system atom index
  double u_vec[3] = {0.0, 0.0, 0.0};
  double r_qm_mm = 0.0;
  double alpha = 0.0;
};

struct QmmmEvalResult {
  double energy_ev = 0.0;
  std::vector<int32_t> force_atom_indices;  // 0-based system indices receiving QM/MM forces
  std::vector<double> force_xyz_ev_ang;     // [3 * force_atom_indices.size()]
  std::vector<double> qm_all_xyz_ang;       // [3 * nqm_total] unwrapped coordinates
  std::vector<double> qm_scf_charges;       // [nqm_total] SCF charges for PME reaction field
};

class QmmmManager {
 public:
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
            bool engine_is_cuda, int32_t default_device_id) {
    if (desc.n_qm_atoms <= 0 || !desc.qm_atoms || !desc.qm_atomic_numbers) {
      throw std::runtime_error("gmd_qmmm_desc_t requires n_qm_atoms > 0, qm_atoms, qm_atomic_numbers");
    }
    active = true;
    periodic = (desc.periodic != 0);
    n_qm = desc.n_qm_atoms;
    n_links = std::max<int32_t>(0, desc.n_links);
    n_qm_total = n_qm + n_links;
    cutoff_ang = desc.cutoff_ang;
    image_alpha_override = desc.image_alpha;
    if (desc.image_kmax[0] > 0 && desc.image_kmax[1] > 0 && desc.image_kmax[2] > 0) {
      image_kmax = {desc.image_kmax[0], desc.image_kmax[1], desc.image_kmax[2]};
    }
    if (desc.image_ksqmax > 0) image_ksqmax = desc.image_ksqmax;
    link_use_scale = (desc.link_use_scale != 0);
    link_distance = (desc.link_distance > 0.0) ? desc.link_distance : 1.09;
    link_scale = (desc.link_scale > 0.0 && desc.link_scale < 1.0) ? desc.link_scale : 0.723;
    link_z = (desc.link_atomic_number > 0) ? desc.link_atomic_number : 1;

    qm_atoms.assign(desc.qm_atoms, desc.qm_atoms + n_qm);
    qm_all_z.assign(desc.qm_atomic_numbers, desc.qm_atomic_numbers + n_qm);
    is_qm_or_link_mm.assign(static_cast<std::size_t>(nlocal), 0u);
    std::unordered_map<int32_t, int32_t> sys_to_qm;
    for (int32_t i = 0; i < n_qm; ++i) {
      const int32_t idx = qm_atoms[i];
      if (idx < 0 || idx >= nlocal) throw std::runtime_error("QM atom index out of range");
      if (is_qm_or_link_mm[idx]) throw std::runtime_error("Duplicate QM atom index");
      is_qm_or_link_mm[idx] = 1u;
      sys_to_qm[idx] = i;
      if (!h_q.empty() && std::fabs(h_q[idx]) > 1e-12) {
        throw std::runtime_error(
            "QM atom " + std::to_string(idx) +
            " must have zero classical MM charge (q_MM == 0) in topology");
      }
    }

    links.clear();
    if (n_links > 0) {
      if (!desc.link_qm_atoms || !desc.link_mm_atoms) {
        throw std::runtime_error("gmd_qmmm_desc_t with n_links > 0 requires link_qm/mm_atoms");
      }
      links.resize(static_cast<std::size_t>(n_links));
      for (int32_t l = 0; l < n_links; ++l) {
        const int32_t q_idx = desc.link_qm_atoms[l];
        const int32_t m_idx = desc.link_mm_atoms[l];
        auto it = sys_to_qm.find(q_idx);
        if (it == sys_to_qm.end()) {
          throw std::runtime_error("Link QM atom is not in qm_atoms");
        }
        if (m_idx < 0 || m_idx >= nlocal || is_qm_or_link_mm[m_idx]) {
          throw std::runtime_error("Invalid or duplicate Link MM host atom index");
        }
        if (!h_q.empty() && std::fabs(h_q[m_idx]) > 1e-12) {
          throw std::runtime_error(
              "Link MM host atom " + std::to_string(m_idx) +
              " must have zero classical MM charge (q_MM == 0) in topology");
        }
        is_qm_or_link_mm[m_idx] = 1u;
        links[l].qm_local_pos = it->second;
        links[l].qm_sys_idx = q_idx;
        links[l].mm_sys_idx = m_idx;
        qm_all_z.push_back(link_z);
      }
    }

    const std::string eng_low = to_lower_str(desc.engine ? desc.engine : "xtbloom");
    const std::string lib_p = desc.lib_path ? desc.lib_path : "";
    const std::string method = desc.method ? desc.method : "";
    const std::string backend =
        (desc.backend && desc.backend[0]) ? desc.backend : (engine_is_cuda ? "cuda" : "cpu");
    const int32_t dev_id = (desc.device_id >= 0) ? desc.device_id : default_device_id;

    if (eng_low == "xtbloom" || eng_low == "xtb") {
      use_gqc_ = false;
      xtb_driver_ = std::make_unique<XtbloomDriver>();
      xtb_driver_->init(lib_p, method.empty() ? "gfn2-xtb" : method, backend, dev_id, desc.charge,
                        desc.multiplicity > 0 ? desc.multiplicity : 1, desc.etemp_k,
                        desc.max_iterations, desc.energy_tol, desc.density_tol, desc.mm_hardness);
    } else if (eng_low == "generativeqc" || eng_low == "gqc") {
      use_gqc_ = true;
      gqc_driver_ = std::make_unique<GenerativeQcDriver>();
      gqc_driver_->init(lib_p, method.empty() ? "pbe" : method, desc.basis ? desc.basis : "",
                        desc.aux_basis ? desc.aux_basis : "", desc.df_mode ? desc.df_mode : "",
                        desc.precision ? desc.precision : "",
                        desc.initial_guess ? desc.initial_guess : "", backend, dev_id, desc.charge,
                        desc.multiplicity > 0 ? desc.multiplicity : 1, desc.max_iterations,
                        desc.energy_tol, desc.density_tol);
    } else {
      throw std::runtime_error("Unknown QM/MM engine '" + eng_low +
                               "' (expected 'xtbloom' or 'generativeqc')");
    }
  }

  // Step A: Unwrap QM atoms around qm_atoms[0] and place Link-H virtual atoms.
  // Writes unwrapped [3 * n_qm_total] into `out_qm_all_x`.
  void build_qm_and_link_coords(const GmdBox& cell, const std::vector<double>& h_x,
                                std::vector<double>& out_qm_all_x) {
    out_qm_all_x.resize(static_cast<std::size_t>(3 * n_qm_total));
    const int32_t a0 = qm_atoms[0];
    const double x0 = h_x[3 * a0 + 0];
    const double y0 = h_x[3 * a0 + 1];
    const double z0 = h_x[3 * a0 + 2];
    out_qm_all_x[0] = x0;
    out_qm_all_x[1] = y0;
    out_qm_all_x[2] = z0;

    for (int32_t i = 1; i < n_qm; ++i) {
      const int32_t idx = qm_atoms[i];
      double dx, dy, dz;
      mic_delta(x0, y0, z0, h_x[3 * idx + 0], h_x[3 * idx + 1], h_x[3 * idx + 2], cell, dx, dy, dz);
      out_qm_all_x[3 * i + 0] = x0 + dx;
      out_qm_all_x[3 * i + 1] = y0 + dy;
      out_qm_all_x[3 * i + 2] = z0 + dz;
    }

    for (int32_t l = 0; l < n_links; ++l) {
      auto& lk = links[l];
      const int32_t qi = lk.qm_local_pos;
      const int32_t qs = lk.qm_sys_idx;
      const int32_t ms = lk.mm_sys_idx;
      double dx, dy, dz;
      mic_delta(h_x[3 * qs + 0], h_x[3 * qs + 1], h_x[3 * qs + 2],
                h_x[3 * ms + 0], h_x[3 * ms + 1], h_x[3 * ms + 2], cell, dx, dy, dz);
      const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
      if (r <= 1e-8) throw std::runtime_error("QM/MM coincident QM-MM link pair");
      lk.u_vec[0] = dx;
      lk.u_vec[1] = dy;
      lk.u_vec[2] = dz;
      lk.r_qm_mm = r;
      lk.alpha = link_use_scale ? link_scale : (link_distance / r);
      const int32_t dst = n_qm + l;
      out_qm_all_x[3 * dst + 0] = out_qm_all_x[3 * qi + 0] + lk.alpha * dx;
      out_qm_all_x[3 * dst + 1] = out_qm_all_x[3 * qi + 1] + lk.alpha * dy;
      out_qm_all_x[3 * dst + 2] = out_qm_all_x[3 * qi + 2] + lk.alpha * dz;
    }
  }

  // Step B: Solve QM SCF + assemble energy & direct/erf/image/link forces in eV & eV/A.
  // When `periodic == true`, caller passes `pme_phi_ev[nqm_total]` = Phi_MM^rec(r_I) [eV/e],
  // `pme_efield_ev_ang[3*nqm_total]` = -grad Phi_MM^rec(r_I) [eV/(e*A)], `pme_beta` [1/A],
  // and `pme_total_q_mm` = sum_{j in MM} q_j.
  QmmmEvalResult evaluate(const GmdBox& cell,
                          int32_t nlocal,
                          const std::vector<double>& h_x,
                          const std::vector<double>& h_q,
                          const std::vector<double>& qm_all_x,
                          const std::vector<double>& pme_phi_ev,
                          const std::vector<double>& pme_efield_ev_ang,
                          double pme_beta,
                          double pme_total_q_mm) {
    // 1. Gather near-MM point charges (unwrapped continuously around qm_atoms[0]).
    const bool use_cut = (cutoff_ang > 0.0);
    const double cut2 = cutoff_ang * cutoff_ang;
    const int32_t a0 = qm_atoms[0];
    const double x0 = h_x[3 * a0 + 0];
    const double y0 = h_x[3 * a0 + 1];
    const double z0 = h_x[3 * a0 + 2];

    std::vector<int32_t> mm_idx;
    std::vector<double> mm_xyz_ang;
    std::vector<double> mm_charges;
    mm_idx.reserve(1024);
    mm_xyz_ang.reserve(3072);
    mm_charges.reserve(1024);

    if (!h_q.empty()) {
      for (int32_t j = 0; j < nlocal; ++j) {
        if (is_qm_or_link_mm[j]) continue;
        const double qj = h_q[j];
        if (qj == 0.0) continue;

        double dx0, dy0, dz0;
        mic_delta(x0, y0, z0, h_x[3 * j + 0], h_x[3 * j + 1], h_x[3 * j + 2], cell, dx0, dy0, dz0);
        const double px = x0 + dx0;
        const double py = y0 + dy0;
        const double pz = z0 + dz0;

        bool selected = !use_cut;
        if (use_cut) {
          for (int32_t i = 0; i < n_qm_total; ++i) {
            double rx, ry, rz;
            mic_delta(qm_all_x[3 * i + 0], qm_all_x[3 * i + 1], qm_all_x[3 * i + 2],
                      h_x[3 * j + 0], h_x[3 * j + 1], h_x[3 * j + 2], cell, rx, ry, rz);
            if (rx * rx + ry * ry + rz * rz < cut2) {
              selected = true;
              break;
            }
          }
        }
        if (!selected) continue;

        mm_idx.push_back(j);
        mm_xyz_ang.push_back(px);
        mm_xyz_ang.push_back(py);
        mm_xyz_ang.push_back(pz);
        mm_charges.push_back(qj);
      }
    }

    const int32_t nmm = static_cast<int32_t>(mm_idx.size());

    // 2. Build APCE periodic MM shift b_I [Ha/e] and direct-Ewald QM-QM image response A_{IJ} [Ha/e^2].
    std::vector<double> shift_ha;
    std::vector<double> resp_ha;

    if (periodic) {
      if (pme_phi_ev.size() != static_cast<std::size_t>(n_qm_total) ||
          pme_efield_ev_ang.size() != static_cast<std::size_t>(3 * n_qm_total)) {
        throw std::runtime_error("Periodic QM/MM requires PME reciprocal potential and E-field");
      }
      const double vol = cell.volume();
      const double bg_ev = -(kPi * kCoulombEvAng * pme_total_q_mm) / (pme_beta * pme_beta * vol);
      shift_ha.resize(static_cast<std::size_t>(n_qm_total));
      for (int32_t i = 0; i < n_qm_total; ++i) {
        double bi_ev = pme_phi_ev[i] + bg_ev;
        for (int32_t j = 0; j < nmm; ++j) {
          const double dx = qm_all_x[3 * i + 0] - mm_xyz_ang[3 * j + 0];
          const double dy = qm_all_x[3 * i + 1] - mm_xyz_ang[3 * j + 1];
          const double dz = qm_all_x[3 * i + 2] - mm_xyz_ang[3 * j + 2];
          const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
          if (r > 1e-12) {
            bi_ev -= kCoulombEvAng * mm_charges[j] * std::erf(pme_beta * r) / r;
          }
        }
        shift_ha[i] = bi_ev / kHartreeToEv;
      }

      const double img_alpha =
          (image_alpha_override > 0.0) ? image_alpha_override : (10.0 / std::cbrt(vol));
      // Upper-triangular direct-cell matrix H (columns are a, b, c) matching DirectEwald::setup.
      const DirectEwald::CellMatrix cmat = {cell.lx, cell.xy, cell.xz,
                                            0.0,     cell.ly, cell.yz,
                                            0.0,     0.0,     cell.lz};
      ewald_cache.setup(cmat, img_alpha, image_kmax, image_ksqmax);
      ewald_cache.response(qm_all_x, resp_ha);
      for (double& v : resp_ha) v *= kBohrToAng;
    }

    // 3. Convert coordinates to Bohr and evaluate external QM engine.
    const QmEvalOutput qout = eval_qm_only(qm_all_x, mm_xyz_ang, mm_charges, shift_ha, resp_ha);

    // 4. Assemble forces in eV/A.
    std::vector<double> f_qm_all(static_cast<std::size_t>(3 * n_qm_total), 0.0);
    std::vector<double> f_mm_near(static_cast<std::size_t>(3 * nmm), 0.0);
    for (std::size_t k = 0; k < f_qm_all.size(); ++k) {
      f_qm_all[k] = qout.qm_forces_ha_bohr[k] * kHartreeBohrToEvAng;
    }
    for (std::size_t k = 0; k < f_mm_near.size(); ++k) {
      f_mm_near[k] = qout.mm_forces_ha_bohr[k] * kHartreeBohrToEvAng;
    }

    if (periodic) {
      // 4a. PME reciprocal MM-on-QM force: F_I += q_I * E_MM^rec(r_I) [eV/A].
      for (int32_t i = 0; i < n_qm_total; ++i) {
        const double qi = qout.scf_charges[i];
        f_qm_all[3 * i + 0] += qi * pme_efield_ev_ang[3 * i + 0];
        f_qm_all[3 * i + 1] += qi * pme_efield_ev_ang[3 * i + 1];
        f_qm_all[3 * i + 2] += qi * pme_efield_ev_ang[3 * i + 2];
      }

      // 4b. Direct-Ewald periodic QM-QM image force.
      std::vector<double> f_img(static_cast<std::size_t>(3 * n_qm_total), 0.0);
      ewald_cache.add_force(qm_all_x, qout.scf_charges, f_img);
      for (std::size_t k = 0; k < f_img.size(); ++k) {
        f_qm_all[k] += kCoulombEvAng * f_img[k];
      }

      // 4c. Real-space erf(beta * r) / r subtraction force between QM(+Link) and near-MM.
      for (int32_t i = 0; i < n_qm_total; ++i) {
        const double qi = qout.scf_charges[i];
        for (int32_t j = 0; j < nmm; ++j) {
          double fi[3] = {0.0, 0.0, 0.0};
          double fj[3] = {0.0, 0.0, 0.0};
          DirectEwald::add_erf_pair_force(&qm_all_x[3 * i], &mm_xyz_ang[3 * j], qi, mm_charges[j],
                                          pme_beta, fi, fj);
          for (int d = 0; d < 3; ++d) {
            f_qm_all[3 * i + d] += kCoulombEvAng * fi[d];
            f_mm_near[3 * j + d] += kCoulombEvAng * fj[d];
          }
        }
      }
    }

    // 5. Project Link-H forces via exact analytical Jacobian onto (QM frontier, MM host)
    //    and pack compact scatter list (real QM + Link MM hosts + near MM).
    QmmmEvalResult res;
    res.energy_ev = qout.energy_hartree * kHartreeToEv;
    res.qm_all_xyz_ang = qm_all_x;
    res.qm_scf_charges = qout.scf_charges;

    std::vector<double> f_link_mm(static_cast<std::size_t>(3 * n_links), 0.0);
    for (int32_t l = 0; l < n_links; ++l) {
      const auto& lk = links[l];
      const double* fl = &f_qm_all[3 * (n_qm + l)];
      double fm[3], fq[3];
      if (link_use_scale) {
        for (int d = 0; d < 3; ++d) {
          fm[d] = lk.alpha * fl[d];
          fq[d] = fl[d] - fm[d];
        }
      } else {
        const double inv_r = 1.0 / lk.r_qm_mm;
        const double ux = lk.u_vec[0] * inv_r;
        const double uy = lk.u_vec[1] * inv_r;
        const double uz = lk.u_vec[2] * inv_r;
        const double dot = fl[0] * ux + fl[1] * uy + fl[2] * uz;
        fm[0] = lk.alpha * (fl[0] - dot * ux);
        fm[1] = lk.alpha * (fl[1] - dot * uy);
        fm[2] = lk.alpha * (fl[2] - dot * uz);
        fq[0] = fl[0] - fm[0];
        fq[1] = fl[1] - fm[1];
        fq[2] = fl[2] - fm[2];
      }
      for (int d = 0; d < 3; ++d) {
        f_qm_all[3 * lk.qm_local_pos + d] += fq[d];
        f_link_mm[3 * l + d] = fm[d];
      }
    }

    const int32_t n_scatter = n_qm + n_links + nmm;
    res.force_atom_indices.reserve(static_cast<std::size_t>(n_scatter));
    res.force_xyz_ev_ang.reserve(static_cast<std::size_t>(3 * n_scatter));
    for (int32_t i = 0; i < n_qm; ++i) {
      res.force_atom_indices.push_back(qm_atoms[i]);
      res.force_xyz_ev_ang.push_back(f_qm_all[3 * i + 0]);
      res.force_xyz_ev_ang.push_back(f_qm_all[3 * i + 1]);
      res.force_xyz_ev_ang.push_back(f_qm_all[3 * i + 2]);
    }
    for (int32_t l = 0; l < n_links; ++l) {
      res.force_atom_indices.push_back(links[l].mm_sys_idx);
      res.force_xyz_ev_ang.push_back(f_link_mm[3 * l + 0]);
      res.force_xyz_ev_ang.push_back(f_link_mm[3 * l + 1]);
      res.force_xyz_ev_ang.push_back(f_link_mm[3 * l + 2]);
    }
    for (int32_t j = 0; j < nmm; ++j) {
      res.force_atom_indices.push_back(mm_idx[j]);
      res.force_xyz_ev_ang.push_back(f_mm_near[3 * j + 0]);
      res.force_xyz_ev_ang.push_back(f_mm_near[3 * j + 1]);
      res.force_xyz_ev_ang.push_back(f_mm_near[3 * j + 2]);
    }
    return res;
  }

  // Evaluate only the external QM engine given pre-assembled Angstrom coordinates
  // and Hartree periodic APCE arrays (used by the GPU-resident APCE path).
  QmEvalOutput eval_qm_only(const std::vector<double>& qm_all_x,
                            const std::vector<double>& mm_xyz_ang,
                            const std::vector<double>& mm_charges,
                            const std::vector<double>& shift_ha,
                            const std::vector<double>& resp_ha) {
    std::vector<double> qm_xyz_bohr(qm_all_x.size());
    for (std::size_t k = 0; k < qm_all_x.size(); ++k) qm_xyz_bohr[k] = qm_all_x[k] / kBohrToAng;
    std::vector<double> mm_xyz_bohr(mm_xyz_ang.size());
    for (std::size_t k = 0; k < mm_xyz_ang.size(); ++k) mm_xyz_bohr[k] = mm_xyz_ang[k] / kBohrToAng;
    return use_gqc_ ? gqc_driver_->eval(qm_all_z, qm_xyz_bohr, mm_xyz_bohr, mm_charges, shift_ha,
                                        resp_ha)
                    : xtb_driver_->eval(qm_all_z, qm_xyz_bohr, mm_xyz_bohr, mm_charges, shift_ha,
                                        resp_ha);
  }

  bool supports_gqc_batch() const noexcept {
    return use_gqc_ && gqc_driver_ != nullptr &&
           gqc_driver_->carrier() == gqc_abi::kMethodGfn2Xtb;
  }
  const GenerativeQcDriver* gqc_driver() const noexcept {
    return use_gqc_ ? gqc_driver_.get() : nullptr;
  }

  DirectEwald ewald_cache;

 private:
  bool use_gqc_ = false;
  std::unique_ptr<XtbloomDriver> xtb_driver_;
  std::unique_ptr<GenerativeQcDriver> gqc_driver_;
};

}  // namespace qmmm
}  // namespace gmd

#endif  // GENERATIVEMD_GMD_QMMM_HPP
