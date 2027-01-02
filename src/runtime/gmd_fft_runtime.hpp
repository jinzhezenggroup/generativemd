// SPDX-License-Identifier: GPL-3.0-or-later
// Hardware-Agnostic 3D Real-to-Complex / Complex-to-Real FFT Runtime (`gmd::dev::Fft3dPlan`).
//
// Isolates vendor FFT loading and execution (lazily dlopen'd cuFFT under CUDA,
// lazily dlopen'd hipFFT under AMD ROCm HIP, extensible to VkFFT / PocketFFT
// without changing `gmd_pme.hpp`).

#ifndef GENERATIVEMD_GMD_FFT_RUNTIME_HPP
#define GENERATIVEMD_GMD_FFT_RUNTIME_HPP

#include "gmd_device_runtime.hpp"
#include "gmd_dynamic_library.hpp"

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef GMD_HAS_CUDA
#include <cufft.h>
#elif defined(GMD_HAS_HIP)
#include <hipfft/hipfft.h>
#endif

namespace gmd::dev {

#ifdef GMD_HAS_CUDA

using Complex64 = cufftDoubleComplex;
using Complex32 = cufftComplex;

// Lazily resolved cuFFT C API symbols via dlopen so libgmd_core.so has ZERO hard DT_NEEDED
// dependency on libcufft.so and loads cleanly on CPU-only hosts (or GPU hosts without cuFFT
// until GPU Smooth PME is explicitly requested).
struct CufftApi {
  using Plan3dFn = cufftResult (*)(cufftHandle*, int, int, int, cufftType);
  using SetStreamFn = cufftResult (*)(cufftHandle, cudaStream_t);
  using ExecD2ZFn = cufftResult (*)(cufftHandle, cufftDoubleReal*, cufftDoubleComplex*);
  using ExecZ2DFn = cufftResult (*)(cufftHandle, cufftDoubleComplex*, cufftDoubleReal*);
  using ExecR2CFn = cufftResult (*)(cufftHandle, cufftReal*, cufftComplex*);
  using ExecC2RFn = cufftResult (*)(cufftHandle, cufftComplex*, cufftReal*);
  using DestroyFn = cufftResult (*)(cufftHandle);

  void* handle = nullptr;
  Plan3dFn plan3d = nullptr;
  SetStreamFn set_stream = nullptr;
  ExecD2ZFn exec_d2z = nullptr;
  ExecZ2DFn exec_z2d = nullptr;
  ExecR2CFn exec_r2c = nullptr;
  ExecC2RFn exec_c2r = nullptr;
  DestroyFn destroy = nullptr;
};

inline const CufftApi& load_cufft_api() {
  static const CufftApi api = []() -> CufftApi {
    CufftApi a{};
    auto bind_process = [&]() -> bool {
      a.plan3d = DynamicLibrary::process_symbol<CufftApi::Plan3dFn>("cufftPlan3d");
      a.set_stream = DynamicLibrary::process_symbol<CufftApi::SetStreamFn>("cufftSetStream");
      a.exec_d2z = DynamicLibrary::process_symbol<CufftApi::ExecD2ZFn>("cufftExecD2Z");
      a.exec_z2d = DynamicLibrary::process_symbol<CufftApi::ExecZ2DFn>("cufftExecZ2D");
      a.exec_r2c = DynamicLibrary::process_symbol<CufftApi::ExecR2CFn>("cufftExecR2C");
      a.exec_c2r = DynamicLibrary::process_symbol<CufftApi::ExecC2RFn>("cufftExecC2R");
      a.destroy = DynamicLibrary::process_symbol<CufftApi::DestroyFn>("cufftDestroy");
      return a.plan3d && a.set_stream && a.exec_d2z && a.exec_z2d && a.destroy;
    };
    auto bind_lib = [&](const DynamicLibrary& lib) -> bool {
      a.plan3d = lib.symbol<CufftApi::Plan3dFn>("cufftPlan3d");
      a.set_stream = lib.symbol<CufftApi::SetStreamFn>("cufftSetStream");
      a.exec_d2z = lib.symbol<CufftApi::ExecD2ZFn>("cufftExecD2Z");
      a.exec_z2d = lib.symbol<CufftApi::ExecZ2DFn>("cufftExecZ2D");
      a.exec_r2c = lib.symbol<CufftApi::ExecR2CFn>("cufftExecR2C");
      a.exec_c2r = lib.symbol<CufftApi::ExecC2RFn>("cufftExecC2R");
      a.destroy = lib.symbol<CufftApi::DestroyFn>("cufftDestroy");
      return a.plan3d && a.set_stream && a.exec_d2z && a.exec_z2d && a.destroy;
    };

    // 1. Reuse already-loaded libcufft (e.g. preloaded by Python from `nvidia-cufft-cu12`).
    if (bind_process()) return a;

    std::vector<std::string> candidates;
    if (const char* env = std::getenv("GMD_CUFFT_LIB"); env && env[0]) {
      candidates.emplace_back(env);
    }
    candidates.emplace_back("libcufft.so.11");
    candidates.emplace_back("libcufft.so.12");
    candidates.emplace_back("libcufft.so");
    for (const char* env_cuda : {"CUDA_HOME", "CUDA_PATH"}) {
      if (const char* root = std::getenv(env_cuda); root && root[0]) {
        candidates.emplace_back(std::string(root) + "/lib64/libcufft.so.11");
        candidates.emplace_back(std::string(root) + "/lib64/libcufft.so.12");
        candidates.emplace_back(std::string(root) + "/lib64/libcufft.so");
      }
    }
    candidates.emplace_back("/usr/local/cuda/lib64/libcufft.so.11");
    candidates.emplace_back("/usr/local/cuda/lib64/libcufft.so.12");
    candidates.emplace_back("/usr/local/cuda/lib64/libcufft.so");

    for (const auto& name : candidates) {
      DynamicLibrary lib;
      if (lib.open(name, DlOpenMode::LazyGlobal)) {
        if (bind_lib(lib)) {
          // Intentionally detach for process lifetime so static teardown never dlcloses cuFFT.
          a.handle = lib.release();
          return a;
        }
      }
    }
    return CufftApi{};
  }();

  if (!api.plan3d) {
    throw std::runtime_error(
        "GPU Smooth PME requires libcufft, which could not be loaded via dlopen. "
        "Install it with `pip install \"generativemd[cuda]\"` (provides nvidia-cufft-cu12), "
        "set GMD_CUFFT_LIB=/path/to/libcufft.so.11, or add the CUDA Toolkit lib64 directory "
        "to LD_LIBRARY_PATH.");
  }
  return api;
}

// Reusable 3D R2C / C2R device FFT plan pair (FP32 or FP64).
struct Fft3dPlan {
  cufftHandle plan_fwd = 0;
  cufftHandle plan_inv = 0;
  bool ready_ = false;
  bool fp32_ = false;

  bool ready() const noexcept { return ready_; }
  bool is_fp32() const noexcept { return fp32_; }

  // Return true when the active FFT backend supports single-precision R2C/C2R plans.
  static bool supports_fp32() {
    const auto& api = load_cufft_api();
    return api.exec_r2c != nullptr && api.exec_c2r != nullptr;
  }

  void init(int32_t k0, int32_t k1, int32_t k2, bool use_fp32, StreamHandle stream) {
    destroy();
    const auto& api = load_cufft_api();
    fp32_ = use_fp32;
    const cufftType fwd_t = use_fp32 ? CUFFT_R2C : CUFFT_D2Z;
    const cufftType inv_t = use_fp32 ? CUFFT_C2R : CUFFT_Z2D;
    if (api.plan3d(&plan_fwd, k0, k1, k2, fwd_t) != CUFFT_SUCCESS ||
        api.plan3d(&plan_inv, k0, k1, k2, inv_t) != CUFFT_SUCCESS) {
      throw std::runtime_error(use_fp32 ? "Fft3dPlan::init (FP32) failed"
                                        : "Fft3dPlan::init (FP64) failed");
    }
    set_stream(stream);
    ready_ = true;
  }

  void set_stream(StreamHandle stream) const {
    const auto& api = load_cufft_api();
    api.set_stream(plan_fwd, stream);
    api.set_stream(plan_inv, stream);
  }

  void exec_r2c_fp64(double* d_real, Complex64* d_cplx, const char* what = "exec_r2c_fp64") const {
    const auto& api = load_cufft_api();
    if (api.exec_d2z(plan_fwd, d_real, d_cplx) != CUFFT_SUCCESS) {
      throw std::runtime_error(std::string("3D FFT error in ") + what);
    }
  }

  void exec_c2r_fp64(Complex64* d_cplx, double* d_real, const char* what = "exec_c2r_fp64") const {
    const auto& api = load_cufft_api();
    if (api.exec_z2d(plan_inv, d_cplx, d_real) != CUFFT_SUCCESS) {
      throw std::runtime_error(std::string("3D FFT error in ") + what);
    }
  }

  void exec_r2c_fp32(float* d_real, Complex32* d_cplx, const char* what = "exec_r2c_fp32") const {
    const auto& api = load_cufft_api();
    if (api.exec_r2c(plan_fwd, d_real, d_cplx) != CUFFT_SUCCESS) {
      throw std::runtime_error(std::string("3D FFT error in ") + what);
    }
  }

  void exec_c2r_fp32(Complex32* d_cplx, float* d_real, const char* what = "exec_c2r_fp32") const {
    const auto& api = load_cufft_api();
    if (api.exec_c2r(plan_inv, d_cplx, d_real) != CUFFT_SUCCESS) {
      throw std::runtime_error(std::string("3D FFT error in ") + what);
    }
  }

  void destroy() noexcept {
    if (ready_) {
      const auto& api = load_cufft_api();
      (void)api.destroy(plan_fwd);
      (void)api.destroy(plan_inv);
      plan_fwd = 0;
      plan_inv = 0;
      ready_ = false;
      fp32_ = false;
    }
  }
};

#elif defined(GMD_HAS_HIP)

using Complex64 = hipfftDoubleComplex;
using Complex32 = hipfftComplex;

// Lazily resolved hipFFT C API symbols via dlopen so libgmd_core.so has ZERO hard DT_NEEDED
// dependency on libhipfft.so and loads cleanly even when ROCm FFT libraries are optional.
struct HipfftApi {
  using Plan3dFn = hipfftResult (*)(hipfftHandle*, int, int, int, hipfftType);
  using SetStreamFn = hipfftResult (*)(hipfftHandle, hipStream_t);
  using ExecD2ZFn = hipfftResult (*)(hipfftHandle, hipfftDoubleReal*, hipfftDoubleComplex*);
  using ExecZ2DFn = hipfftResult (*)(hipfftHandle, hipfftDoubleComplex*, hipfftDoubleReal*);
  using ExecR2CFn = hipfftResult (*)(hipfftHandle, hipfftReal*, hipfftComplex*);
  using ExecC2RFn = hipfftResult (*)(hipfftHandle, hipfftComplex*, hipfftReal*);
  using DestroyFn = hipfftResult (*)(hipfftHandle);

  void* handle = nullptr;
  Plan3dFn plan3d = nullptr;
  SetStreamFn set_stream = nullptr;
  ExecD2ZFn exec_d2z = nullptr;
  ExecZ2DFn exec_z2d = nullptr;
  ExecR2CFn exec_r2c = nullptr;
  ExecC2RFn exec_c2r = nullptr;
  DestroyFn destroy = nullptr;
};

inline const HipfftApi& load_hipfft_api() {
  static const HipfftApi api = []() -> HipfftApi {
    HipfftApi a{};
    auto bind_process = [&]() -> bool {
      a.plan3d = DynamicLibrary::process_symbol<HipfftApi::Plan3dFn>("hipfftPlan3d");
      a.set_stream = DynamicLibrary::process_symbol<HipfftApi::SetStreamFn>("hipfftSetStream");
      a.exec_d2z = DynamicLibrary::process_symbol<HipfftApi::ExecD2ZFn>("hipfftExecD2Z");
      a.exec_z2d = DynamicLibrary::process_symbol<HipfftApi::ExecZ2DFn>("hipfftExecZ2D");
      a.exec_r2c = DynamicLibrary::process_symbol<HipfftApi::ExecR2CFn>("hipfftExecR2C");
      a.exec_c2r = DynamicLibrary::process_symbol<HipfftApi::ExecC2RFn>("hipfftExecC2R");
      a.destroy = DynamicLibrary::process_symbol<HipfftApi::DestroyFn>("hipfftDestroy");
      return a.plan3d && a.set_stream && a.exec_d2z && a.exec_z2d && a.destroy;
    };
    auto bind_lib = [&](const DynamicLibrary& lib) -> bool {
      a.plan3d = lib.symbol<HipfftApi::Plan3dFn>("hipfftPlan3d");
      a.set_stream = lib.symbol<HipfftApi::SetStreamFn>("hipfftSetStream");
      a.exec_d2z = lib.symbol<HipfftApi::ExecD2ZFn>("hipfftExecD2Z");
      a.exec_z2d = lib.symbol<HipfftApi::ExecZ2DFn>("hipfftExecZ2D");
      a.exec_r2c = lib.symbol<HipfftApi::ExecR2CFn>("hipfftExecR2C");
      a.exec_c2r = lib.symbol<HipfftApi::ExecC2RFn>("hipfftExecC2R");
      a.destroy = lib.symbol<HipfftApi::DestroyFn>("hipfftDestroy");
      return a.plan3d && a.set_stream && a.exec_d2z && a.exec_z2d && a.destroy;
    };

    if (bind_process()) return a;

    std::vector<std::string> candidates;
    if (const char* env = std::getenv("GMD_HIPFFT_LIB"); env && env[0]) {
      candidates.emplace_back(env);
    }
    candidates.emplace_back("libhipfft.so.0");
    candidates.emplace_back("libhipfft.so");
    for (const char* env_rocm : {"ROCM_PATH", "HIP_PATH"}) {
      if (const char* root = std::getenv(env_rocm); root && root[0]) {
        candidates.emplace_back(std::string(root) + "/lib/libhipfft.so.0");
        candidates.emplace_back(std::string(root) + "/lib/libhipfft.so");
      }
    }
    candidates.emplace_back("/opt/rocm/lib/libhipfft.so.0");
    candidates.emplace_back("/opt/rocm/lib/libhipfft.so");

    for (const auto& name : candidates) {
      DynamicLibrary lib;
      if (lib.open(name, DlOpenMode::LazyGlobal)) {
        if (bind_lib(lib)) {
          // Intentionally detach for process lifetime so static teardown never dlcloses hipFFT.
          a.handle = lib.release();
          return a;
        }
      }
    }
    return HipfftApi{};
  }();

  if (!api.plan3d) {
    throw std::runtime_error(
        "GPU Smooth PME on HIP requires libhipfft, which could not be loaded via dlopen. "
        "Install hipfft from ROCm, set GMD_HIPFFT_LIB=/path/to/libhipfft.so, or add "
        "$ROCM_PATH/lib to LD_LIBRARY_PATH.");
  }
  return api;
}

struct Fft3dPlan {
  hipfftHandle plan_fwd = nullptr;
  hipfftHandle plan_inv = nullptr;
  bool ready_ = false;
  bool fp32_ = false;

  bool ready() const noexcept { return ready_; }
  bool is_fp32() const noexcept { return fp32_; }

  static bool supports_fp32() {
    const auto& api = load_hipfft_api();
    return api.exec_r2c != nullptr && api.exec_c2r != nullptr;
  }

  void init(int32_t k0, int32_t k1, int32_t k2, bool use_fp32, StreamHandle stream) {
    destroy();
    const auto& api = load_hipfft_api();
    fp32_ = use_fp32;
    const hipfftType fwd_t = use_fp32 ? HIPFFT_R2C : HIPFFT_D2Z;
    const hipfftType inv_t = use_fp32 ? HIPFFT_C2R : HIPFFT_Z2D;
    if (api.plan3d(&plan_fwd, k0, k1, k2, fwd_t) != HIPFFT_SUCCESS ||
        api.plan3d(&plan_inv, k0, k1, k2, inv_t) != HIPFFT_SUCCESS) {
      throw std::runtime_error(use_fp32 ? "Fft3dPlan::init (HIP FP32) failed"
                                        : "Fft3dPlan::init (HIP FP64) failed");
    }
    set_stream(stream);
    ready_ = true;
  }

  void set_stream(StreamHandle stream) const {
    const auto& api = load_hipfft_api();
    api.set_stream(plan_fwd, stream);
    api.set_stream(plan_inv, stream);
  }

  void exec_r2c_fp64(double* d_real, Complex64* d_cplx, const char* what = "exec_r2c_fp64") const {
    const auto& api = load_hipfft_api();
    if (api.exec_d2z(plan_fwd, d_real, d_cplx) != HIPFFT_SUCCESS) {
      throw std::runtime_error(std::string("3D HIP FFT error in ") + what);
    }
  }

  void exec_c2r_fp64(Complex64* d_cplx, double* d_real, const char* what = "exec_c2r_fp64") const {
    const auto& api = load_hipfft_api();
    if (api.exec_z2d(plan_inv, d_cplx, d_real) != HIPFFT_SUCCESS) {
      throw std::runtime_error(std::string("3D HIP FFT error in ") + what);
    }
  }

  void exec_r2c_fp32(float* d_real, Complex32* d_cplx, const char* what = "exec_r2c_fp32") const {
    const auto& api = load_hipfft_api();
    if (api.exec_r2c(plan_fwd, d_real, d_cplx) != HIPFFT_SUCCESS) {
      throw std::runtime_error(std::string("3D HIP FFT error in ") + what);
    }
  }

  void exec_c2r_fp32(Complex32* d_cplx, float* d_real, const char* what = "exec_c2r_fp32") const {
    const auto& api = load_hipfft_api();
    if (api.exec_c2r(plan_inv, d_cplx, d_real) != HIPFFT_SUCCESS) {
      throw std::runtime_error(std::string("3D HIP FFT error in ") + what);
    }
  }

  void destroy() noexcept {
    if (ready_) {
      const auto& api = load_hipfft_api();
      (void)api.destroy(plan_fwd);
      (void)api.destroy(plan_inv);
      plan_fwd = nullptr;
      plan_inv = nullptr;
      ready_ = false;
      fp32_ = false;
    }
  }
};

#else

struct Complex64 {
  double x;
  double y;
};
struct Complex32 {
  float x;
  float y;
};

struct Fft3dPlan {
  bool ready() const noexcept { return false; }
  bool is_fp32() const noexcept { return false; }
  static bool supports_fp32() noexcept { return false; }
  void init(int32_t, int32_t, int32_t, bool, StreamHandle) {
    throw std::runtime_error("Device 3D FFT plan unavailable in CPU-only build");
  }
  void set_stream(StreamHandle) const {}
  void destroy() noexcept {}
};

#endif  // GMD_HAS_CUDA / GMD_HAS_HIP

}  // namespace gmd::dev

#endif  // GENERATIVEMD_GMD_FFT_RUNTIME_HPP
