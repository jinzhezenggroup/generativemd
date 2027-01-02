// SPDX-License-Identifier: GPL-3.0-or-later
// Hardware-Agnostic Device Runtime Abstraction Layer (`gmd::dev`) for GenerativeMD.
//
// Centralizes all device memory, pinned host memory, stream/event synchronization,
// execution graph capture, peer transfers, device diagnostics, and parallel device
// scan/radix-sort primitives behind a zero-overhead, statically dispatched C++17 API.
//
// Under `GMD_HAS_CUDA`, maps directly to CUDA Runtime + CUB (zero indirection overhead).
// Under `GMD_HAS_HIP`, maps directly to AMD ROCm HIP Runtime + hipCUB.
// Under CPU-only builds (`!GMD_HAS_CUDA && !GMD_HAS_HIP`), provides functional C++17 host
// fallbacks so engine code and standalone HAL tests compile and run cleanly without any GPU SDK.

#ifndef GENERATIVEMD_GMD_DEVICE_RUNTIME_HPP
#define GENERATIVEMD_GMD_DEVICE_RUNTIME_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(GMD_HAS_CUDA) && defined(GMD_HAS_HIP)
#error "GenerativeMD: GMD_HAS_CUDA and GMD_HAS_HIP cannot both be enabled in the same build."
#endif

#ifdef GMD_HAS_CUDA
#include <cuda_runtime.h>
#ifdef __CUDACC__
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#endif
#elif defined(GMD_HAS_HIP)
#include <hip/hip_runtime.h>
#ifdef __HIPCC__
#include <hipcub/device/device_radix_sort.hpp>
#include <hipcub/device/device_scan.hpp>
#endif
#endif

namespace gmd::dev {

enum class BackendKind : int32_t {
  Cpu = 0,
  Cuda = 1,
  Hip = 2,
};

#ifdef GMD_HAS_CUDA
inline constexpr BackendKind kActiveBackend = BackendKind::Cuda;
inline constexpr bool kHasGpuBackend = true;
using StreamHandle = cudaStream_t;
using EventHandle = cudaEvent_t;
using StatusCode = cudaError_t;
inline constexpr StatusCode kStatusOk = cudaSuccess;
#elif defined(GMD_HAS_HIP)
inline constexpr BackendKind kActiveBackend = BackendKind::Hip;
inline constexpr bool kHasGpuBackend = true;
using StreamHandle = hipStream_t;
using EventHandle = hipEvent_t;
using StatusCode = hipError_t;
inline constexpr StatusCode kStatusOk = hipSuccess;
#else
inline constexpr BackendKind kActiveBackend = BackendKind::Cpu;
inline constexpr bool kHasGpuBackend = false;
using StreamHandle = void*;
using EventHandle = void*;
using StatusCode = int32_t;
inline constexpr StatusCode kStatusOk = 0;
#endif

inline constexpr const char* backend_name() noexcept {
  if constexpr (kActiveBackend == BackendKind::Cuda) {
    return "cuda";
  } else if constexpr (kActiveBackend == BackendKind::Hip) {
    return "hip";
  } else {
    return "cpu";
  }
}

struct MemoryInfo {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
};

// ----------------------------------------------------------------------------
// Error handling & device discovery / diagnostics
// ----------------------------------------------------------------------------

inline void check_status(StatusCode st, const char* what) {
#ifdef GMD_HAS_CUDA
  if (st != cudaSuccess) {
    throw std::runtime_error(std::string("Device runtime error in ") +
                             (what ? what : "operation") + ": " + cudaGetErrorString(st));
  }
#elif defined(GMD_HAS_HIP)
  if (st != hipSuccess) {
    throw std::runtime_error(std::string("Device runtime error in ") +
                             (what ? what : "operation") + ": " + hipGetErrorString(st));
  }
#else
  if (st != 0) {
    throw std::runtime_error(std::string("Device runtime error in ") +
                             (what ? what : "operation") + " (code=" + std::to_string(st) + ")");
  }
#endif
}

inline void check_status_at(StatusCode st, const char* ctx, const char* file, int line) {
#ifdef GMD_HAS_CUDA
  if (st != cudaSuccess) {
    throw std::runtime_error(std::string("Device runtime error in ") + (ctx ? ctx : "operation") +
                             " at " + file + ":" + std::to_string(line) + ": " +
                             cudaGetErrorString(st));
  }
#elif defined(GMD_HAS_HIP)
  if (st != hipSuccess) {
    throw std::runtime_error(std::string("Device runtime error in ") + (ctx ? ctx : "operation") +
                             " at " + file + ":" + std::to_string(line) + ": " +
                             hipGetErrorString(st));
  }
#else
  if (st != 0) {
    throw std::runtime_error(std::string("Device runtime error in ") + (ctx ? ctx : "operation") +
                             " at " + file + ":" + std::to_string(line));
  }
#endif
}

inline void clear_last_error() noexcept {
#ifdef GMD_HAS_CUDA
  (void)cudaGetLastError();
#elif defined(GMD_HAS_HIP)
  (void)hipGetLastError();
#endif
}

inline void check_last_error(const char* what) {
#ifdef GMD_HAS_CUDA
  check_status(cudaGetLastError(), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipGetLastError(), what);
#else
  (void)what;
#endif
}

// Return a formatted string describing any pending sticky device error (empty if none).
inline std::string last_error_string() {
#ifdef GMD_HAS_CUDA
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return std::string(cudaGetErrorName(err)) + " (" + cudaGetErrorString(err) + ")";
  }
#elif defined(GMD_HAS_HIP)
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    return std::string(hipGetErrorName(err)) + " (" + hipGetErrorString(err) + ")";
  }
#endif
  return {};
}

// Query free/total device memory; returns true when supported by the active backend.
inline bool query_memory_info(MemoryInfo& out) noexcept {
  out = MemoryInfo{};
#ifdef GMD_HAS_CUDA
  size_t free_b = 0;
  size_t total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
    out.free_bytes = free_b;
    out.total_bytes = total_b;
    return true;
  }
#elif defined(GMD_HAS_HIP)
  size_t free_b = 0;
  size_t total_b = 0;
  if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
    out.free_bytes = free_b;
    out.total_bytes = total_b;
    return true;
  }
#endif
  return false;
}

// Return the number of visible accelerator devices (0 on CPU-only or driverless hosts).
inline int32_t device_count() noexcept {
#ifdef GMD_HAS_CUDA
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 0) {
    clear_last_error();
    return 0;
  }
  return static_cast<int32_t>(count);
#elif defined(GMD_HAS_HIP)
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count < 0) {
    clear_last_error();
    return 0;
  }
  return static_cast<int32_t>(count);
#else
  return 0;
#endif
}

inline void set_device(int32_t device_id, const char* what = "set_device") {
#ifdef GMD_HAS_CUDA
  check_status(cudaSetDevice(device_id), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipSetDevice(device_id), what);
#else
  (void)device_id;
  (void)what;
#endif
}

// Best-effort device selector for cleanup/destructor paths (never throws).
inline void set_device_nothrow(int32_t device_id) noexcept {
#ifdef GMD_HAS_CUDA
  (void)cudaSetDevice(device_id);
#elif defined(GMD_HAS_HIP)
  (void)hipSetDevice(device_id);
#else
  (void)device_id;
#endif
}

// Enable direct peer-to-peer access from `dev_i` to `dev_j` when supported by hardware.
inline bool enable_peer_access(int32_t dev_i, int32_t dev_j) noexcept {
#ifdef GMD_HAS_CUDA
  if (dev_i == dev_j) return false;
  int can_access = 0;
  if (cudaDeviceCanAccessPeer(&can_access, dev_i, dev_j) == cudaSuccess && can_access) {
    (void)cudaSetDevice(dev_i);
    const cudaError_t err = cudaDeviceEnablePeerAccess(dev_j, 0);
    if (err == cudaSuccess) return true;
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
      clear_last_error();
      return true;
    }
    clear_last_error();
  }
#elif defined(GMD_HAS_HIP)
  if (dev_i == dev_j) return false;
  int can_access = 0;
  if (hipDeviceCanAccessPeer(&can_access, dev_i, dev_j) == hipSuccess && can_access) {
    (void)hipSetDevice(dev_i);
    const hipError_t err = hipDeviceEnablePeerAccess(dev_j, 0);
    if (err == hipSuccess) return true;
    if (err == hipErrorPeerAccessAlreadyEnabled) {
      clear_last_error();
      return true;
    }
    clear_last_error();
  }
#else
  (void)dev_i;
  (void)dev_j;
#endif
  return false;
}

// ----------------------------------------------------------------------------
// Device & pinned host memory allocation / deallocation
// ----------------------------------------------------------------------------

inline void alloc_bytes(void*& p, size_t bytes, const char* what = "alloc_bytes") {
  p = nullptr;
  if (bytes == 0) return;
#ifdef GMD_HAS_CUDA
  check_status(cudaMalloc(&p, bytes), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipMalloc(&p, bytes), what);
#else
  p = std::malloc(bytes);
  if (!p) {
    throw std::runtime_error(std::string("Host allocation failed in ") +
                             (what ? what : "alloc_bytes"));
  }
#endif
}

template <typename T>
inline void alloc_dev(T*& p, size_t count, const char* what = "alloc_dev") {
  p = nullptr;
  if (count == 0) return;
#ifdef GMD_HAS_CUDA
  check_status(cudaMalloc(&p, count * sizeof(T)), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipMalloc(&p, count * sizeof(T)), what);
#else
  p = static_cast<T*>(std::malloc(count * sizeof(T)));
  if (!p) {
    throw std::runtime_error(std::string("Host allocation failed in ") +
                             (what ? what : "alloc_dev"));
  }
#endif
}

template <typename T>
inline void alloc_pinned(T*& p, size_t count, const char* what = "alloc_pinned") {
  p = nullptr;
  if (count == 0) return;
#ifdef GMD_HAS_CUDA
  check_status(cudaHostAlloc(&p, count * sizeof(T), cudaHostAllocDefault), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipHostMalloc(reinterpret_cast<void**>(&p), count * sizeof(T), hipHostMallocDefault),
               what);
#else
  p = static_cast<T*>(std::malloc(count * sizeof(T)));
  if (!p) {
    throw std::runtime_error(std::string("Host pinned allocation failed in ") +
                             (what ? what : "alloc_pinned"));
  }
#endif
}

template <typename T>
inline void free_dev(T*& p) noexcept {
  if (p) {
#ifdef GMD_HAS_CUDA
    (void)cudaFree(p);
#elif defined(GMD_HAS_HIP)
    (void)hipFree(p);
#else
    std::free(p);
#endif
    p = nullptr;
  }
}

template <typename... Ts>
inline void free_dev_all(Ts*&... ps) noexcept {
  (free_dev(ps), ...);
}

template <typename T>
inline void free_pinned(T*& p) noexcept {
  if (p) {
#ifdef GMD_HAS_CUDA
    (void)cudaFreeHost(p);
#elif defined(GMD_HAS_HIP)
    (void)hipHostFree(p);
#else
    std::free(p);
#endif
    p = nullptr;
  }
}

template <typename... Ts>
inline void free_pinned_all(Ts*&... ps) noexcept {
  (free_pinned(ps), ...);
}

template <typename T>
inline void realloc_dev(T*& p, size_t count, const char* what = "realloc_dev") {
  free_dev(p);
  if (count > 0) alloc_dev(p, count, what);
}

// ----------------------------------------------------------------------------
// Synchronous & asynchronous transfers and zeroing
// ----------------------------------------------------------------------------

template <typename T>
inline void copy_h2d_sync(T* dst, const T* src, size_t count, const char* what = "copy_h2d") {
  if (count == 0) return;
#ifdef GMD_HAS_CUDA
  check_status(cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyHostToDevice), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipMemcpy(dst, src, count * sizeof(T), hipMemcpyHostToDevice), what);
#else
  (void)what;
  std::memcpy(dst, src, count * sizeof(T));
#endif
}

template <typename T>
inline void copy_d2h_sync(T* dst, const T* src, size_t count, const char* what = "copy_d2h") {
  if (count == 0) return;
#ifdef GMD_HAS_CUDA
  check_status(cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyDeviceToHost), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipMemcpy(dst, src, count * sizeof(T), hipMemcpyDeviceToHost), what);
#else
  (void)what;
  std::memcpy(dst, src, count * sizeof(T));
#endif
}

template <typename T>
inline void copy_h2d_nothrow(T* dst, const T* src, size_t count) noexcept {
  if (count == 0 || dst == nullptr || src == nullptr) return;
#ifdef GMD_HAS_CUDA
  (void)cudaMemcpy(dst, src, count * sizeof(T), cudaMemcpyHostToDevice);
#elif defined(GMD_HAS_HIP)
  (void)hipMemcpy(dst, src, count * sizeof(T), hipMemcpyHostToDevice);
#else
  std::memcpy(dst, src, count * sizeof(T));
#endif
}

template <typename T>
inline void zero_sync(T* dst, size_t count, const char* what = "zero_sync") {
  if (count == 0 || dst == nullptr) return;
#ifdef GMD_HAS_CUDA
  check_status(cudaMemset(dst, 0, count * sizeof(T)), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipMemset(dst, 0, count * sizeof(T)), what);
#else
  (void)what;
  std::memset(dst, 0, count * sizeof(T));
#endif
}

template <typename T>
inline void upload_sync(T*& dst, const T* src, size_t count, const char* what = "upload_sync") {
  alloc_dev(dst, count, what);
  copy_h2d_sync(dst, src, count, what);
}

template <typename T>
inline void copy_h2d_async(T* dst,
                           const T* src,
                           size_t count,
                           StreamHandle stream,
                           const char* what = "copy_h2d_async") {
  if (count == 0) return;
#ifdef GMD_HAS_CUDA
  check_status(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyHostToDevice, stream), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipMemcpyAsync(dst, src, count * sizeof(T), hipMemcpyHostToDevice, stream), what);
#else
  (void)stream;
  (void)what;
  std::memcpy(dst, src, count * sizeof(T));
#endif
}

template <typename T>
inline void copy_d2h_async(T* dst,
                           const T* src,
                           size_t count,
                           StreamHandle stream,
                           const char* what = "copy_d2h_async") {
  if (count == 0) return;
#ifdef GMD_HAS_CUDA
  check_status(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyDeviceToHost, stream), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipMemcpyAsync(dst, src, count * sizeof(T), hipMemcpyDeviceToHost, stream), what);
#else
  (void)stream;
  (void)what;
  std::memcpy(dst, src, count * sizeof(T));
#endif
}

template <typename T>
inline void copy_d2d_async(T* dst,
                           const T* src,
                           size_t count,
                           StreamHandle stream,
                           const char* what = "copy_d2d_async") {
  if (count == 0) return;
#ifdef GMD_HAS_CUDA
  check_status(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyDeviceToDevice, stream), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipMemcpyAsync(dst, src, count * sizeof(T), hipMemcpyDeviceToDevice, stream), what);
#else
  (void)stream;
  (void)what;
  std::memcpy(dst, src, count * sizeof(T));
#endif
}

template <typename T>
inline void copy_peer_async(T* dst,
                            int32_t dst_dev,
                            const T* src,
                            int32_t src_dev,
                            size_t count,
                            StreamHandle stream,
                            const char* what = "copy_peer_async") {
  if (count == 0) return;
#ifdef GMD_HAS_CUDA
  if (dst_dev == src_dev) {
    copy_d2d_async(dst, src, count, stream, what);
  } else {
    check_status(cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, count * sizeof(T), stream), what);
  }
#elif defined(GMD_HAS_HIP)
  if (dst_dev == src_dev) {
    copy_d2d_async(dst, src, count, stream, what);
  } else {
    check_status(hipMemcpyPeerAsync(dst, dst_dev, src, src_dev, count * sizeof(T), stream), what);
  }
#else
  (void)dst_dev;
  (void)src_dev;
  (void)stream;
  (void)what;
  std::memcpy(dst, src, count * sizeof(T));
#endif
}

inline void zero_bytes_async(void* dst,
                             size_t bytes,
                             StreamHandle stream,
                             const char* what = "zero_bytes_async") {
  if (bytes == 0 || dst == nullptr) return;
#ifdef GMD_HAS_CUDA
  check_status(cudaMemsetAsync(dst, 0, bytes, stream), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipMemsetAsync(dst, 0, bytes, stream), what);
#else
  (void)stream;
  (void)what;
  std::memset(dst, 0, bytes);
#endif
}

template <typename T>
inline void zero_async(T* dst,
                       size_t count,
                       StreamHandle stream,
                       const char* what = "zero_async") {
  zero_bytes_async(dst, count * sizeof(T), stream, what);
}

// ----------------------------------------------------------------------------
// Streams, events, and execution graph capture
// ----------------------------------------------------------------------------

inline void create_stream(StreamHandle& s,
                          bool high_priority = false,
                          const char* what = "create_stream") {
#ifdef GMD_HAS_CUDA
  if (high_priority) {
    int lo_prio = 0;
    int hi_prio = 0;
    if (cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio) == cudaSuccess && hi_prio < lo_prio) {
      if (cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, hi_prio) == cudaSuccess) {
        return;
      }
      clear_last_error();
    }
  }
  check_status(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), what);
#elif defined(GMD_HAS_HIP)
  if (high_priority) {
    int lo_prio = 0;
    int hi_prio = 0;
    if (hipDeviceGetStreamPriorityRange(&lo_prio, &hi_prio) == hipSuccess && hi_prio < lo_prio) {
      if (hipStreamCreateWithPriority(&s, hipStreamNonBlocking, hi_prio) == hipSuccess) {
        return;
      }
      clear_last_error();
    }
  }
  check_status(hipStreamCreateWithFlags(&s, hipStreamNonBlocking), what);
#else
  (void)high_priority;
  (void)what;
  s = nullptr;
#endif
}

inline void destroy_stream(StreamHandle& s) noexcept {
#ifdef GMD_HAS_CUDA
  if (s) {
    (void)cudaStreamDestroy(s);
    s = nullptr;
  }
#elif defined(GMD_HAS_HIP)
  if (s) {
    (void)hipStreamDestroy(s);
    s = nullptr;
  }
#else
  s = nullptr;
#endif
}

template <typename... Ts>
inline void destroy_streams_all(Ts&... strms) noexcept {
  (destroy_stream(strms), ...);
}

inline void sync_stream(StreamHandle s, const char* what = "sync_stream") {
#ifdef GMD_HAS_CUDA
  check_status(cudaStreamSynchronize(s), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipStreamSynchronize(s), what);
#else
  (void)s;
  (void)what;
#endif
}

inline void create_event(EventHandle& ev, const char* what = "create_event") {
#ifdef GMD_HAS_CUDA
  check_status(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipEventCreateWithFlags(&ev, hipEventDisableTiming), what);
#else
  (void)what;
  ev = nullptr;
#endif
}

inline void destroy_event(EventHandle& ev) noexcept {
#ifdef GMD_HAS_CUDA
  if (ev) {
    (void)cudaEventDestroy(ev);
    ev = nullptr;
  }
#elif defined(GMD_HAS_HIP)
  if (ev) {
    (void)hipEventDestroy(ev);
    ev = nullptr;
  }
#else
  ev = nullptr;
#endif
}

template <typename... Ts>
inline void destroy_events_all(Ts&... evs) noexcept {
  (destroy_event(evs), ...);
}

inline void record_event(EventHandle ev, StreamHandle s, const char* what = "record_event") {
#ifdef GMD_HAS_CUDA
  check_status(cudaEventRecord(ev, s), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipEventRecord(ev, s), what);
#else
  (void)ev;
  (void)s;
  (void)what;
#endif
}

inline void stream_wait_event(StreamHandle s,
                              EventHandle ev,
                              const char* what = "stream_wait_event") {
#ifdef GMD_HAS_CUDA
  check_status(cudaStreamWaitEvent(s, ev, 0), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipStreamWaitEvent(s, ev, 0), what);
#else
  (void)s;
  (void)ev;
  (void)what;
#endif
}

// Non-blocking event poll: returns true when complete, false if still pending, throws on error.
inline bool event_query_ready(EventHandle ev, const char* what = "event_query_ready") {
#ifdef GMD_HAS_CUDA
  const cudaError_t q = cudaEventQuery(ev);
  if (q == cudaSuccess) return true;
  if (q == cudaErrorNotReady) return false;
  check_status(q, what);
  return false;
#elif defined(GMD_HAS_HIP)
  const hipError_t q = hipEventQuery(ev);
  if (q == hipSuccess) return true;
  if (q == hipErrorNotReady) return false;
  check_status(q, what);
  return false;
#else
  (void)ev;
  (void)what;
  return true;
#endif
}

inline void sync_event(EventHandle ev, const char* what = "sync_event") {
#ifdef GMD_HAS_CUDA
  check_status(cudaEventSynchronize(ev), what);
#elif defined(GMD_HAS_HIP)
  check_status(hipEventSynchronize(ev), what);
#else
  (void)ev;
  (void)what;
#endif
}

// Reusable captured device execution graph (CUDA Graph / HIP Graph; graceful no-op fallback on CPU).
// Supports topology-preserving in-place executable graph updates and exception-safe capture unwind.
struct CapturedGraph {
#ifdef GMD_HAS_CUDA
  cudaGraphExec_t exec = nullptr;
#elif defined(GMD_HAS_HIP)
  hipGraphExec_t exec = nullptr;
#else
  void* exec = nullptr;
#endif

  bool valid() const noexcept { return exec != nullptr; }

  void reset() noexcept {
#ifdef GMD_HAS_CUDA
    if (exec) {
      (void)cudaGraphExecDestroy(exec);
      exec = nullptr;
    }
#elif defined(GMD_HAS_HIP)
    if (exec) {
      (void)hipGraphExecDestroy(exec);
      exec = nullptr;
    }
#else
    exec = nullptr;
#endif
  }

  void launch(StreamHandle stream, const char* what = "graph_launch") const {
#ifdef GMD_HAS_CUDA
    check_status(cudaGraphLaunch(exec, stream), what);
#elif defined(GMD_HAS_HIP)
    check_status(hipGraphLaunch(exec, stream), what);
#else
    (void)stream;
    (void)what;
#endif
  }

  // Capture `fn()` on `stream`, updating an existing executable graph in-place when possible
  // or instantiating a fresh one. Returns true if the graph is ready to launch; on failure
  // cleans up capture state and returns false so callers can fall back to direct execution.
  template <typename Fn>
  bool capture_or_update(StreamHandle stream, Fn&& fn) {
#ifdef GMD_HAS_CUDA
    const cudaError_t beg_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (beg_err != cudaSuccess) {
      clear_last_error();
      return false;
    }
    try {
      fn();
    } catch (...) {
      cudaGraph_t bad_g = nullptr;
      (void)cudaStreamEndCapture(stream, &bad_g);
      if (bad_g) (void)cudaGraphDestroy(bad_g);
      clear_last_error();
      return false;
    }
    cudaGraph_t g = nullptr;
    const cudaError_t end_err = cudaStreamEndCapture(stream, &g);
    if (end_err == cudaSuccess && g != nullptr) {
      bool ready = false;
      if (exec != nullptr) {
        cudaGraphExecUpdateResultInfo upd_info{};
        if (cudaGraphExecUpdate(exec, g, &upd_info) == cudaSuccess &&
            upd_info.result == cudaGraphExecUpdateSuccess) {
          ready = true;
        } else {
          clear_last_error();
          reset();
        }
      }
      if (!ready) {
        if (cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
          ready = true;
        }
      }
      (void)cudaGraphDestroy(g);
      if (ready) return true;
    } else if (g != nullptr) {
      (void)cudaGraphDestroy(g);
    }
    clear_last_error();
    reset();
    return false;
#elif defined(GMD_HAS_HIP)
    const hipError_t beg_err = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
    if (beg_err != hipSuccess) {
      clear_last_error();
      return false;
    }
    try {
      fn();
    } catch (...) {
      hipGraph_t bad_g = nullptr;
      (void)hipStreamEndCapture(stream, &bad_g);
      if (bad_g) (void)hipGraphDestroy(bad_g);
      clear_last_error();
      return false;
    }
    hipGraph_t g = nullptr;
    const hipError_t end_err = hipStreamEndCapture(stream, &g);
    if (end_err == hipSuccess && g != nullptr) {
      bool ready = false;
      if (exec != nullptr) {
        hipGraphNode_t err_node = nullptr;
        hipGraphExecUpdateResult upd_res{};
        if (hipGraphExecUpdate(exec, g, &err_node, &upd_res) == hipSuccess &&
            upd_res == hipGraphExecUpdateSuccess) {
          ready = true;
        } else {
          clear_last_error();
          reset();
        }
      }
      if (!ready) {
        if (hipGraphInstantiate(&exec, g, nullptr, nullptr, 0) == hipSuccess && exec != nullptr) {
          ready = true;
        }
      }
      (void)hipGraphDestroy(g);
      if (ready) return true;
    } else if (g != nullptr) {
      (void)hipGraphDestroy(g);
    }
    clear_last_error();
    reset();
    return false;
#else
    (void)stream;
    (void)fn;
    return false;
#endif
  }
};

// ----------------------------------------------------------------------------
// Parallel device scan & radix-sort primitives (CUB on CUDA, hipCUB on HIP, C++17 on CPU)
// ----------------------------------------------------------------------------

#if (!defined(GMD_HAS_CUDA) && !defined(GMD_HAS_HIP)) || defined(__CUDACC__) || defined(__HIPCC__)

template <typename T>
inline size_t exclusive_sum_temp_bytes(int32_t n, const char* what = "exclusive_sum_temp_bytes") {
  if (n <= 0) return 0;
#ifdef GMD_HAS_CUDA
  size_t need = 0;
  check_status(cub::DeviceScan::ExclusiveSum(nullptr, need, static_cast<const T*>(nullptr),
                                             static_cast<T*>(nullptr), n),
               what);
  return need;
#elif defined(GMD_HAS_HIP)
  size_t need = 0;
  check_status(hipcub::DeviceScan::ExclusiveSum(nullptr, need, static_cast<const T*>(nullptr),
                                                static_cast<T*>(nullptr), n),
               what);
  return need;
#else
  (void)what;
  return 0;
#endif
}

template <typename T>
inline void exclusive_sum_async(void* d_tmp,
                                size_t& tmp_bytes,
                                const T* d_in,
                                T* d_out,
                                int32_t n,
                                StreamHandle stream,
                                const char* what = "exclusive_sum_async") {
  if (n <= 0) return;
#ifdef GMD_HAS_CUDA
  size_t tb = tmp_bytes;
  check_status(cub::DeviceScan::ExclusiveSum(d_tmp, tb, d_in, d_out, n, stream), what);
#elif defined(GMD_HAS_HIP)
  size_t tb = tmp_bytes;
  check_status(hipcub::DeviceScan::ExclusiveSum(d_tmp, tb, d_in, d_out, n, stream), what);
#else
  (void)d_tmp;
  (void)tmp_bytes;
  (void)stream;
  (void)what;
  T acc = T{0};
  for (int32_t i = 0; i < n; ++i) {
    const T v = d_in[i];
    d_out[i] = acc;
    acc += v;
  }
#endif
}

template <typename T>
inline size_t inclusive_sum_temp_bytes(int32_t n) {
  if (n <= 0) return 0;
#ifdef GMD_HAS_CUDA
  size_t need = 0;
  check_status(cub::DeviceScan::InclusiveSum(nullptr, need, static_cast<const T*>(nullptr),
                                             static_cast<T*>(nullptr), n),
               "inclusive_sum_temp_bytes");
  return need;
#elif defined(GMD_HAS_HIP)
  size_t need = 0;
  check_status(hipcub::DeviceScan::InclusiveSum(nullptr, need, static_cast<const T*>(nullptr),
                                                static_cast<T*>(nullptr), n),
               "inclusive_sum_temp_bytes");
  return need;
#else
  return 0;
#endif
}

template <typename T>
inline void inclusive_sum_async(void* d_tmp,
                                size_t& tmp_bytes,
                                const T* d_in,
                                T* d_out,
                                int32_t n,
                                StreamHandle stream,
                                const char* what = "inclusive_sum_async") {
  if (n <= 0) return;
#ifdef GMD_HAS_CUDA
  size_t tb = tmp_bytes;
  check_status(cub::DeviceScan::InclusiveSum(d_tmp, tb, d_in, d_out, n, stream), what);
#elif defined(GMD_HAS_HIP)
  size_t tb = tmp_bytes;
  check_status(hipcub::DeviceScan::InclusiveSum(d_tmp, tb, d_in, d_out, n, stream), what);
#else
  (void)d_tmp;
  (void)tmp_bytes;
  (void)stream;
  (void)what;
  T acc = T{0};
  for (int32_t i = 0; i < n; ++i) {
    acc += d_in[i];
    d_out[i] = acc;
  }
#endif
}

template <typename K, typename V>
inline size_t radix_sort_pairs_temp_bytes(int32_t n, int begin_bit = 0, int end_bit = sizeof(K) * 8) {
  if (n <= 0) return 0;
#ifdef GMD_HAS_CUDA
  size_t need = 0;
  check_status(cub::DeviceRadixSort::SortPairs(nullptr, need, static_cast<const K*>(nullptr),
                                               static_cast<K*>(nullptr),
                                               static_cast<const V*>(nullptr),
                                               static_cast<V*>(nullptr), n, begin_bit, end_bit),
               "radix_sort_pairs_temp_bytes");
  return need;
#elif defined(GMD_HAS_HIP)
  size_t need = 0;
  check_status(hipcub::DeviceRadixSort::SortPairs(nullptr, need, static_cast<const K*>(nullptr),
                                                  static_cast<K*>(nullptr),
                                                  static_cast<const V*>(nullptr),
                                                  static_cast<V*>(nullptr), n, begin_bit, end_bit),
               "radix_sort_pairs_temp_bytes");
  return need;
#else
  (void)begin_bit;
  (void)end_bit;
  return 0;
#endif
}

template <typename K, typename V>
inline void radix_sort_pairs_async(void* d_tmp,
                                   size_t& tmp_bytes,
                                   const K* d_keys_in,
                                   K* d_keys_out,
                                   const V* d_vals_in,
                                   V* d_vals_out,
                                   int32_t n,
                                   int begin_bit,
                                   int end_bit,
                                   StreamHandle stream,
                                   const char* what = "radix_sort_pairs_async") {
  if (n <= 0) return;
#ifdef GMD_HAS_CUDA
  size_t tb = tmp_bytes;
  check_status(cub::DeviceRadixSort::SortPairs(d_tmp, tb, d_keys_in, d_keys_out, d_vals_in,
                                               d_vals_out, n, begin_bit, end_bit, stream),
               what);
#elif defined(GMD_HAS_HIP)
  size_t tb = tmp_bytes;
  check_status(hipcub::DeviceRadixSort::SortPairs(d_tmp, tb, d_keys_in, d_keys_out, d_vals_in,
                                                  d_vals_out, n, begin_bit, end_bit, stream),
               what);
#else
  (void)d_tmp;
  (void)tmp_bytes;
  (void)stream;
  (void)what;
  std::vector<int32_t> order(static_cast<size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  const int width = end_bit - begin_bit;
  const uint64_t mask = (width >= 64) ? ~uint64_t{0} : ((uint64_t{1} << width) - 1ULL);
  auto key_bits = [begin_bit, mask](K k) -> uint64_t {
    return (static_cast<uint64_t>(k) >> begin_bit) & mask;
  };
  std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
    return key_bits(d_keys_in[a]) < key_bits(d_keys_in[b]);
  });
  std::vector<K> sorted_k(static_cast<size_t>(n));
  std::vector<V> sorted_v(static_cast<size_t>(n));
  for (int32_t i = 0; i < n; ++i) {
    sorted_k[i] = d_keys_in[order[i]];
    sorted_v[i] = d_vals_in[order[i]];
  }
  std::memcpy(d_keys_out, sorted_k.data(), static_cast<size_t>(n) * sizeof(K));
  std::memcpy(d_vals_out, sorted_v.data(), static_cast<size_t>(n) * sizeof(V));
#endif
}

#endif  // (!defined(GMD_HAS_CUDA) && !defined(GMD_HAS_HIP)) || defined(__CUDACC__) || defined(__HIPCC__)

// ----------------------------------------------------------------------------
// Portable device-side subgroup / virtual-warp primitives (CUDA 32-lane warp
// & AMD ROCm HIP 32/64-lane wavefront with explicit sub-group width).
// ----------------------------------------------------------------------------

#if defined(__CUDACC__) || defined(__HIPCC__)

template <typename T>
__device__ __forceinline__ T shfl_sync(unsigned mask, T val, int src_lane, int width = 32) {
#if defined(__HIP_DEVICE_COMPILE__)
  (void)mask;
  return __shfl(val, src_lane, width);
#else
  return __shfl_sync(mask, val, src_lane, width);
#endif
}

template <typename T>
__device__ __forceinline__ T shfl_down_sync(unsigned mask, T val, int delta, int width = 32) {
#if defined(__HIP_DEVICE_COMPILE__)
  (void)mask;
  return __shfl_down(val, delta, width);
#else
  return __shfl_down_sync(mask, val, delta, width);
#endif
}

template <typename T>
__device__ __forceinline__ T shfl_xor_sync(unsigned mask, T val, int lane_mask, int width = 32) {
#if defined(__HIP_DEVICE_COMPILE__)
  (void)mask;
  return __shfl_xor(val, lane_mask, width);
#else
  return __shfl_xor_sync(mask, val, lane_mask, width);
#endif
}

// 32-lane virtual-warp ballot: identical bit mask across 32-lane CUDA/RDNA3 and 64-lane CDNA.
__device__ __forceinline__ uint32_t warp32_ballot(bool pred) {
#if defined(__HIP_DEVICE_COMPILE__)
  const uint64_t full = __ballot(pred);
  const int base = (static_cast<int>(threadIdx.x) & (warpSize - 1)) & ~31;
  return static_cast<uint32_t>((full >> base) & 0xFFFFFFFFull);
#else
  return __ballot_sync(0xFFFFFFFFu, pred);
#endif
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace gmd::dev

#endif  // GENERATIVEMD_GMD_DEVICE_RUNTIME_HPP
