// SPDX-License-Identifier: GPL-3.0-or-later
// RAII POSIX Dynamic Shared-Library Wrapper (`gmd::dev::DynamicLibrary`).
//
// Centralizes all `<dlfcn.h>` (`dlopen`, `dlsym`, `dlclose`, `dlerror`, `RTLD_*`)
// interactions inside `src/runtime/` so host engine, parallel, and QM/MM modules
// never manipulate raw `void*` library handles or leak libraries on exceptions.
//
// Ownership and teardown invariant:
//   Holders that pair a `DynamicLibrary` with opaque C ABI handles created by
//   symbols from that library MUST declare `DynamicLibrary` BEFORE those handles
//   and explicitly destroy the C ABI handles before calling `dl.close()` (so
//   destructor code inside the shared library remains mapped during teardown).

#ifndef GENERATIVEMD_GMD_DYNAMIC_LIBRARY_HPP
#define GENERATIVEMD_GMD_DYNAMIC_LIBRARY_HPP

#include <dlfcn.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gmd::dev {

// Binding and visibility mode for opening shared libraries.
enum class DlOpenMode : uint32_t {
  NowLocal = 0,    // RTLD_NOW | RTLD_LOCAL (default for plugins, MLIPs, QM drivers)
  LazyGlobal = 1,  // RTLD_LAZY | RTLD_GLOBAL (process-wide runtime libs like cuFFT/hipFFT)
};

// Move-only RAII wrapper around a POSIX dynamic shared-library handle (`void*`).
class DynamicLibrary {
 public:
  DynamicLibrary() noexcept = default;
  ~DynamicLibrary() noexcept { close(); }

  DynamicLibrary(const DynamicLibrary&) = delete;
  DynamicLibrary& operator=(const DynamicLibrary&) = delete;

  DynamicLibrary(DynamicLibrary&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}

  DynamicLibrary& operator=(DynamicLibrary&& other) noexcept {
    if (this != &other) {
      close();
      handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
  }

  // Open `path` using `mode`. Closes any previously held handle first.
  // On failure, returns `false` and writes the `dlerror()` message into `err_out` if provided.
  bool open(const char* path,
            DlOpenMode mode = DlOpenMode::NowLocal,
            std::string* err_out = nullptr) noexcept {
    close();
    if (!path || !path[0]) {
      set_error(err_out, "empty shared library path");
      return false;
    }
    // Clear any stale error from an earlier dlfcn call before attempting dlopen.
    (void)::dlerror();
    handle_ = ::dlopen(path, to_dlopen_flags(mode));
    if (!handle_) {
      const char* err = ::dlerror();
      set_error(err_out, (err && err[0]) ? err : "unknown dlopen error");
      return false;
    }
    return true;
  }

  bool open(const std::string& path,
            DlOpenMode mode = DlOpenMode::NowLocal,
            std::string* err_out = nullptr) noexcept {
    return open(path.c_str(), mode, err_out);
  }

  // Open `path` or throw `std::runtime_error` with contextual diagnostics.
  static DynamicLibrary open_or_throw(const char* path,
                                      DlOpenMode mode = DlOpenMode::NowLocal,
                                      const char* context = nullptr) {
    DynamicLibrary lib;
    std::string err;
    if (!lib.open(path, mode, &err)) {
      std::string msg;
      if (context && context[0]) {
        msg = std::string(context) + " ('" + (path ? path : "<null>") + "'): " + err;
      } else {
        msg = std::string("Failed to open shared library '") + (path ? path : "<null>") +
              "': " + err;
      }
      throw std::runtime_error(msg);
    }
    return lib;
  }

  static DynamicLibrary open_or_throw(const std::string& path,
                                      DlOpenMode mode = DlOpenMode::NowLocal,
                                      const char* context = nullptr) {
    return open_or_throw(path.c_str(), mode, context);
  }

  // Probe candidate library paths in order and return the first successfully opened handle.
  // Preserves `dlerror()` from each failed attempt into `last_err` (if non-null).
  static DynamicLibrary open_first(const std::vector<std::string>& candidates,
                                   DlOpenMode mode = DlOpenMode::NowLocal,
                                   std::string* last_err = nullptr) noexcept {
    DynamicLibrary lib;
    for (const auto& cand : candidates) {
      std::string err;
      if (lib.open(cand.c_str(), mode, last_err ? &err : nullptr)) {
        return lib;
      }
      if (last_err && !err.empty()) {
        set_error(last_err, err.c_str());
      }
    }
    return lib;
  }

  // Idempotently close the underlying handle if open.
  void close() noexcept {
    if (handle_ != nullptr) {
      ::dlclose(handle_);
      handle_ = nullptr;
    }
  }

  // Detach ownership and return the raw handle WITHOUT calling `dlclose()`.
  // Intended for process-lifetime singletons (e.g., cuFFT / hipFFT) where calling
  // `dlclose()` during static destruction can deadlock with GPU runtime teardown.
  void* release() noexcept { return std::exchange(handle_, nullptr); }

  bool is_open() const noexcept { return handle_ != nullptr; }
  explicit operator bool() const noexcept { return is_open(); }
  void* native_handle() const noexcept { return handle_; }

  // Look up an optional symbol in this library (returns nullptr if closed or not found).
  void* raw_symbol(const char* name) const noexcept {
    if (!handle_ || !name || !name[0]) return nullptr;
    return ::dlsym(handle_, name);
  }

  template <typename Fn>
  Fn symbol(const char* name) const noexcept {
    return reinterpret_cast<Fn>(raw_symbol(name));
  }

  // Look up a required symbol in this library, throwing `std::runtime_error` if missing.
  template <typename Fn>
  Fn require_symbol(const char* name, const char* context = nullptr) const {
    void* sym = raw_symbol(name);
    if (!sym) {
      const char* sname = (name && name[0]) ? name : "<null>";
      if (context && context[0]) {
        throw std::runtime_error(std::string(context) + ": missing symbol " + sname);
      }
      throw std::runtime_error(std::string("Missing required dynamic symbol: ") + sname);
    }
    return reinterpret_cast<Fn>(sym);
  }

  // Look up a symbol already loaded in the current process (`RTLD_DEFAULT`).
  static void* raw_process_symbol(const char* name) noexcept {
    if (!name || !name[0]) return nullptr;
    return ::dlsym(RTLD_DEFAULT, name);
  }

  template <typename Fn>
  static Fn process_symbol(const char* name) noexcept {
    return reinterpret_cast<Fn>(raw_process_symbol(name));
  }

 private:
  static int to_dlopen_flags(DlOpenMode mode) noexcept {
    switch (mode) {
      case DlOpenMode::LazyGlobal:
        return RTLD_LAZY | RTLD_GLOBAL;
      case DlOpenMode::NowLocal:
      default:
        return RTLD_NOW | RTLD_LOCAL;
    }
  }

  static void set_error(std::string* out, const char* msg) noexcept {
    if (!out) return;
    try {
      *out = msg ? msg : "";
    } catch (...) {
      // Never allow std::string allocation failure to terminate a noexcept loader path.
    }
  }

  void* handle_ = nullptr;
};

}  // namespace gmd::dev

#endif  // GENERATIVEMD_GMD_DYNAMIC_LIBRARY_HPP
