// SPDX-License-Identifier: GPL-3.0-or-later
// Self-contained, zero-dependency C++17 TOML subset parser for GenerativeMD (`gmd.toml`).
//
// Supports:
//   - `[table]` and `[[array_of_tables]]` (specifically `[system]`, `[potential]`, `[[stage]]`)
//   - Key-value pairs: strings ("..." / '...'), integers, floats, booleans,
//     1D arrays `[a, b, c]`, and 1-level inline tables `{ file = "traj.dcd", every = 100 }`
//   - `#` comments outside quotes and multi-line arrays

#ifndef GENERATIVEMD_GMD_TOML_HPP
#define GENERATIVEMD_GMD_TOML_HPP

#include <cctype>
#include <cstdint>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gmd {

struct TomlValue {
  enum Kind { kNull, kString, kInt, kFloat, kBool, kArray, kInlineTable } kind = kNull;
  std::string s;
  int64_t i = 0;
  double f = 0.0;
  bool b = false;
  std::vector<TomlValue> arr;
  std::map<std::string, TomlValue> tbl;

  std::string as_string(const std::string& def = "") const {
    return (kind == kString) ? s : def;
  }
  int64_t as_int(int64_t def = 0) const {
    if (kind == kInt) return i;
    if (kind == kFloat) return static_cast<int64_t>(f);
    return def;
  }
  double as_float(double def = 0.0) const {
    if (kind == kFloat) return f;
    if (kind == kInt) return static_cast<double>(i);
    return def;
  }
  bool as_bool(bool def = false) const {
    return (kind == kBool) ? b : def;
  }
};

using TomlTable = std::map<std::string, TomlValue>;

struct TomlDocument {
  std::map<std::string, TomlTable> tables;
  std::map<std::string, std::vector<TomlTable>> table_arrays;
};

namespace detail {

inline std::string strip_comment(const std::string& line) {
  bool in_dq = false;
  bool in_sq = false;
  bool esc = false;
  for (size_t k = 0; k < line.size(); ++k) {
    char c = line[k];
    if (esc) {
      esc = false;
      continue;
    }
    if (in_dq && c == '\\') {
      esc = true;
      continue;
    }
    if (!in_sq && c == '"') in_dq = !in_dq;
    else if (!in_dq && c == '\'') in_sq = !in_sq;
    else if (!in_dq && !in_sq && c == '#') return line.substr(0, k);
  }
  return line;
}

inline std::string trim(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

inline std::vector<std::string> split_top_level(const std::string& inner, char sep) {
  std::vector<std::string> parts;
  bool in_dq = false, in_sq = false, esc = false;
  int depth_br = 0, depth_cb = 0;
  size_t start = 0;
  for (size_t k = 0; k < inner.size(); ++k) {
    char c = inner[k];
    if (esc) {
      esc = false;
      continue;
    }
    if (in_dq && c == '\\') {
      esc = true;
      continue;
    }
    if (!in_sq && c == '"') in_dq = !in_dq;
    else if (!in_dq && c == '\'') in_sq = !in_sq;
    else if (!in_dq && !in_sq) {
      if (c == '[') ++depth_br;
      else if (c == ']') --depth_br;
      else if (c == '{') ++depth_cb;
      else if (c == '}') --depth_cb;
      else if (c == sep && depth_br == 0 && depth_cb == 0) {
        std::string tok = trim(inner.substr(start, k - start));
        if (!tok.empty()) parts.push_back(tok);
        start = k + 1;
      }
    }
  }
  std::string tail = trim(inner.substr(start));
  if (!tail.empty()) parts.push_back(tail);
  return parts;
}

inline TomlValue parse_value(const std::string& raw, int line_no);

inline std::pair<std::string, TomlValue> parse_kv(const std::string& stmt, int line_no) {
  bool in_dq = false, in_sq = false;
  size_t eq = std::string::npos;
  for (size_t k = 0; k < stmt.size(); ++k) {
    char c = stmt[k];
    if (!in_sq && c == '"') in_dq = !in_dq;
    else if (!in_dq && c == '\'') in_sq = !in_sq;
    else if (!in_dq && !in_sq && c == '=') {
      eq = k;
      break;
    }
  }
  if (eq == std::string::npos) {
    throw std::runtime_error("TOML syntax error at line " + std::to_string(line_no) +
                             ": missing '=' in '" + stmt + "'");
  }
  std::string key = trim(stmt.substr(0, eq));
  if (key.size() >= 2 && ((key.front() == '"' && key.back() == '"') ||
                          (key.front() == '\'' && key.back() == '\''))) {
    key = key.substr(1, key.size() - 2);
  }
  if (key.empty()) {
    throw std::runtime_error("TOML syntax error at line " + std::to_string(line_no) +
                             ": empty key");
  }
  std::string val_str = trim(stmt.substr(eq + 1));
  return {key, parse_value(val_str, line_no)};
}

inline TomlValue parse_value(const std::string& raw, int line_no) {
  std::string v = trim(raw);
  if (v.empty()) {
    throw std::runtime_error("TOML syntax error at line " + std::to_string(line_no) +
                             ": empty value");
  }
  TomlValue out;
  if (v.size() >= 2 && v.front() == '"' && v.back() == '"') {
    out.kind = TomlValue::kString;
    std::string res;
    res.reserve(v.size() - 2);
    for (size_t k = 1; k + 1 < v.size(); ++k) {
      if (v[k] == '\\' && k + 2 < v.size()) {
        ++k;
        if (v[k] == 'n') res.push_back('\n');
        else if (v[k] == 't') res.push_back('\t');
        else if (v[k] == 'r') res.push_back('\r');
        else res.push_back(v[k]);
      } else {
        res.push_back(v[k]);
      }
    }
    out.s = res;
    return out;
  }
  if (v.size() >= 2 && v.front() == '\'' && v.back() == '\'') {
    out.kind = TomlValue::kString;
    out.s = v.substr(1, v.size() - 2);
    return out;
  }
  if (v == "true" || v == "false") {
    out.kind = TomlValue::kBool;
    out.b = (v == "true");
    return out;
  }
  if (v.front() == '[' && v.back() == ']') {
    out.kind = TomlValue::kArray;
    for (const auto& elem : split_top_level(v.substr(1, v.size() - 2), ',')) {
      out.arr.push_back(parse_value(elem, line_no));
    }
    return out;
  }
  if (v.front() == '{' && v.back() == '}') {
    out.kind = TomlValue::kInlineTable;
    for (const auto& entry : split_top_level(v.substr(1, v.size() - 2), ',')) {
      auto kv = parse_kv(entry, line_no);
      out.tbl[kv.first] = kv.second;
    }
    return out;
  }
  // Numeric literal: strip TOML '_' digit separators (e.g. 500_000).
  std::string num;
  num.reserve(v.size());
  for (char c : v) {
    if (c != '_') num.push_back(c);
  }
  const bool is_float =
      (num.find('.') != std::string::npos || num.find('e') != std::string::npos ||
       num.find('E') != std::string::npos);
  try {
    size_t idx = 0;
    if (is_float) {
      double d = std::stod(num, &idx);
      if (idx != num.size()) throw std::invalid_argument("trailing");
      out.kind = TomlValue::kFloat;
      out.f = d;
      return out;
    } else {
      long long iv = std::stoll(num, &idx, 0);
      if (idx != num.size()) throw std::invalid_argument("trailing");
      out.kind = TomlValue::kInt;
      out.i = static_cast<int64_t>(iv);
      return out;
    }
  } catch (const std::exception&) {
    throw std::runtime_error("TOML syntax error at line " + std::to_string(line_no) +
                             ": invalid value '" + v + "'");
  }
}

inline int bracket_balance(const std::string& s) {
  bool in_dq = false, in_sq = false, esc = false;
  int bal = 0;
  for (char c : s) {
    if (esc) {
      esc = false;
      continue;
    }
    if (in_dq && c == '\\') {
      esc = true;
      continue;
    }
    if (!in_sq && c == '"') in_dq = !in_dq;
    else if (!in_dq && c == '\'') in_sq = !in_sq;
    else if (!in_dq && !in_sq) {
      if (c == '[' || c == '{') ++bal;
      else if (c == ']' || c == '}') --bal;
    }
  }
  return bal;
}

}  // namespace detail

inline TomlDocument parse_toml_string(const std::string& text) {
  TomlDocument doc;
  TomlTable* current = &doc.tables["root"];
  std::istringstream iss(text);
  std::string raw_line;
  std::string pending;
  int line_no = 0;
  int pending_line = 0;

  while (std::getline(iss, raw_line)) {
    ++line_no;
    std::string clean = detail::trim(detail::strip_comment(raw_line));
    if (clean.empty()) continue;

    if (!pending.empty()) {
      pending += " " + clean;
      if (detail::bracket_balance(pending) <= 0) {
        auto kv = detail::parse_kv(pending, pending_line);
        (*current)[kv.first] = kv.second;
        pending.clear();
      }
      continue;
    }

    if (clean.size() >= 4 && clean.substr(0, 2) == "[[" &&
        clean.substr(clean.size() - 2) == "]]") {
      std::string sec = detail::trim(clean.substr(2, clean.size() - 4));
      auto& vec = doc.table_arrays[sec];
      vec.emplace_back();
      current = &vec.back();
      continue;
    }
    if (clean.size() >= 2 && clean.front() == '[' && clean.back() == ']') {
      std::string sec = detail::trim(clean.substr(1, clean.size() - 2));
      current = &doc.tables[sec];
      continue;
    }

    if (detail::bracket_balance(clean) > 0) {
      pending = clean;
      pending_line = line_no;
      continue;
    }
    auto kv = detail::parse_kv(clean, line_no);
    (*current)[kv.first] = kv.second;
  }

  if (!pending.empty()) {
    throw std::runtime_error("TOML syntax error at line " + std::to_string(pending_line) +
                             ": unclosed bracket or brace");
  }
  return doc;
}

inline TomlDocument parse_toml_file(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) {
    throw std::runtime_error("Failed to open TOML file: " + path);
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return parse_toml_string(oss.str());
}

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_TOML_HPP
