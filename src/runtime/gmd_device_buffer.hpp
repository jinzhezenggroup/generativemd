// SPDX-License-Identifier: GPL-3.0-or-later
// Header-only move-only RAII device and pinned-host buffer wrappers (`gmd::dev::DeviceBuffer`,
// `gmd::dev::PinnedHostBuffer`) built directly on the hardware-agnostic runtime HAL
// (`gmd_device_runtime.hpp`).
//
// Design goals:
//   - Zero-overhead ownership: stores only `(ptr_, size_, cap_, dev_id_)` and compiles down
//     to the exact same `alloc_dev`/`free_dev`/`copy_*`/`zero_async` HAL calls.
//   - Exception-safe and leak-free destruction, including multi-GPU device selection on free
//     when an explicit `dev_id >= 0` was bound at allocation time.
//   - Concise variadic helpers (`ensure_all_capacity`, `reset_all`) and scratch-buffer
//     overloads for scan/radix-sort primitives to eliminate manual pointer lifecycle boilerplate.

#ifndef GENERATIVEMD_GMD_DEVICE_BUFFER_HPP
#define GENERATIVEMD_GMD_DEVICE_BUFFER_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "gmd_device_runtime.hpp"

namespace gmd::dev {

// Move-only RAII owner for a typed contiguous device allocation (`T[cap_]`).
template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() noexcept = default;
  ~DeviceBuffer() noexcept { reset(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        size_(std::exchange(other.size_, 0)),
        cap_(std::exchange(other.cap_, 0)),
        dev_id_(std::exchange(other.dev_id_, -1)) {}

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = std::exchange(other.ptr_, nullptr);
      size_ = std::exchange(other.size_, 0);
      cap_ = std::exchange(other.cap_, 0);
      dev_id_ = std::exchange(other.dev_id_, -1);
    }
    return *this;
  }

  // Release any owned device memory (never throws; restores `dev_id_` if bound).
  void reset() noexcept {
    if (ptr_ != nullptr) {
      if (dev_id_ >= 0) set_device_nothrow(dev_id_);
      free_dev(ptr_);
    }
    size_ = 0;
    cap_ = 0;
    dev_id_ = -1;
  }

  // Ensure capacity is at least `n` elements (on `dev_id` if >= 0), updating `size_` to `n`.
  // Does not preserve previous contents on reallocation; keeps existing allocation when `n <= cap_`.
  void ensure_capacity(size_t n,
                       int32_t dev_id = -1,
                       const char* what = "DeviceBuffer::ensure_capacity") {
    const bool dev_changed = (dev_id >= 0 && ptr_ != nullptr && dev_id_ != dev_id);
    if (n > cap_ || dev_changed) {
      reset();
      if (n > 0) {
        if (dev_id >= 0) set_device(dev_id, what);
        alloc_dev(ptr_, n, what);
        cap_ = n;
        dev_id_ = dev_id;
      }
    }
    size_ = n;
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  size_t size() const noexcept { return size_; }
  size_t capacity() const noexcept { return cap_; }
  size_t bytes() const noexcept { return size_ * sizeof(T); }
  size_t capacity_bytes() const noexcept { return cap_ * sizeof(T); }
  bool empty() const noexcept { return size_ == 0; }
  int32_t device_id() const noexcept { return dev_id_; }
  explicit operator bool() const noexcept { return ptr_ != nullptr; }

  void zero_async(StreamHandle stream, const char* what = "DeviceBuffer::zero_async") {
    if (size_ > 0 && ptr_ != nullptr) dev::zero_async(ptr_, size_, stream, what);
  }

  void zero_async(size_t count,
                  StreamHandle stream,
                  const char* what = "DeviceBuffer::zero_async") {
    if (count > 0 && ptr_ != nullptr) dev::zero_async(ptr_, count, stream, what);
  }

  void zero_offset_async(size_t offset,
                         size_t count,
                         StreamHandle stream,
                         const char* what = "DeviceBuffer::zero_offset_async") {
    if (count > 0 && ptr_ != nullptr) dev::zero_async(ptr_ + offset, count, stream, what);
  }

  void upload_sync(const T* src,
                   size_t n,
                   int32_t dev_id = -1,
                   const char* what = "DeviceBuffer::upload_sync") {
    ensure_capacity(n, dev_id, what);
    if (n > 0) copy_h2d_sync(ptr_, src, n, what);
  }

  void upload_async(const T* src,
                    size_t n,
                    StreamHandle stream,
                    int32_t dev_id = -1,
                    const char* what = "DeviceBuffer::upload_async") {
    ensure_capacity(n, dev_id, what);
    if (n > 0) copy_h2d_async(ptr_, src, n, stream, what);
  }

  void download_sync(T* dst, size_t n, const char* what = "DeviceBuffer::download_sync") const {
    if (n > 0) copy_d2h_sync(dst, ptr_, n, what);
  }

  void download_async(T* dst,
                      size_t n,
                      StreamHandle stream,
                      const char* what = "DeviceBuffer::download_async") const {
    if (n > 0) copy_d2h_async(dst, ptr_, n, stream, what);
  }

  void copy_from_async(const DeviceBuffer<T>& src,
                       size_t count,
                       StreamHandle stream,
                       const char* what = "DeviceBuffer::copy_from_async") {
    if (count > 0) copy_d2d_async(ptr_, src.ptr_, count, stream, what);
  }

 private:
  T* ptr_ = nullptr;
  size_t size_ = 0;
  size_t cap_ = 0;
  int32_t dev_id_ = -1;
};

// Move-only RAII owner for page-locked (pinned) host memory (`T[cap_]`).
template <typename T>
class PinnedHostBuffer {
 public:
  PinnedHostBuffer() noexcept = default;
  ~PinnedHostBuffer() noexcept { reset(); }

  PinnedHostBuffer(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

  PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        size_(std::exchange(other.size_, 0)),
        cap_(std::exchange(other.cap_, 0)) {}

  PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = std::exchange(other.ptr_, nullptr);
      size_ = std::exchange(other.size_, 0);
      cap_ = std::exchange(other.cap_, 0);
    }
    return *this;
  }

  void reset() noexcept {
    if (ptr_ != nullptr) free_pinned(ptr_);
    size_ = 0;
    cap_ = 0;
  }

  void ensure_capacity(size_t n, const char* what = "PinnedHostBuffer::ensure_capacity") {
    if (n > cap_) {
      reset();
      if (n > 0) {
        alloc_pinned(ptr_, n, what);
        cap_ = n;
      }
    }
    size_ = n;
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  size_t size() const noexcept { return size_; }
  size_t capacity() const noexcept { return cap_; }
  bool empty() const noexcept { return size_ == 0; }
  explicit operator bool() const noexcept { return ptr_ != nullptr; }
  T& operator[](size_t i) noexcept { return ptr_[i]; }
  const T& operator[](size_t i) const noexcept { return ptr_[i]; }

 private:
  T* ptr_ = nullptr;
  size_t size_ = 0;
  size_t cap_ = 0;
};

// Geometric 1.25x + pad growth policy used by nonbonded/neighbor-list device workspaces.
inline size_t grown_capacity(size_t need, size_t pad) noexcept {
  return std::max(need + need / 4 + pad, pad);
}

template <typename... Bufs>
inline void ensure_all_capacity(size_t n, Bufs&... bufs) {
  (bufs.ensure_capacity(n), ...);
}

template <typename... Bufs>
inline void reset_all(Bufs&... bufs) noexcept {
  (bufs.reset(), ...);
}

// Grow a byte-typed device scratch buffer for CUB/hipCUB scan and radix-sort calls.
inline void ensure_scratch_bytes(DeviceBuffer<uint8_t>& buf,
                                 size_t req,
                                 const char* what = "DeviceBuffer::scratch") {
  if (req > buf.capacity()) {
    buf.ensure_capacity(std::max(req + 4096, static_cast<size_t>(65536)), -1, what);
  }
}

template <typename T>
inline void exclusive_sum_async(DeviceBuffer<uint8_t>& tmp,
                                const T* d_in,
                                T* d_out,
                                int32_t n,
                                StreamHandle stream,
                                const char* what = "exclusive_sum_async") {
  size_t tb = tmp.capacity_bytes();
  exclusive_sum_async(tmp.data(), tb, d_in, d_out, n, stream, what);
}

template <typename T>
inline void inclusive_sum_async(DeviceBuffer<uint8_t>& tmp,
                                const T* d_in,
                                T* d_out,
                                int32_t n,
                                StreamHandle stream,
                                const char* what = "inclusive_sum_async") {
  size_t tb = tmp.capacity_bytes();
  inclusive_sum_async(tmp.data(), tb, d_in, d_out, n, stream, what);
}

template <typename K, typename V>
inline void radix_sort_pairs_async(DeviceBuffer<uint8_t>& tmp,
                                   const K* d_keys_in,
                                   K* d_keys_out,
                                   const V* d_vals_in,
                                   V* d_vals_out,
                                   int32_t n,
                                   int begin_bit,
                                   int end_bit,
                                   StreamHandle stream,
                                   const char* what = "radix_sort_pairs_async") {
  size_t tb = tmp.capacity_bytes();
  radix_sort_pairs_async(tmp.data(), tb, d_keys_in, d_keys_out, d_vals_in, d_vals_out, n,
                         begin_bit, end_bit, stream, what);
}

}  // namespace gmd::dev

#endif  // GENERATIVEMD_GMD_DEVICE_BUFFER_HPP
