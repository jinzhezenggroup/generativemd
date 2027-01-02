// SPDX-License-Identifier: GPL-3.0-or-later
// Out-of-line GPU parallel scan & radix-sort primitives (CUB on CUDA, hipCUB on HIP).
//
// Compiled once by nvcc/hipcc when GMD_HAS_GPU=1 so all host engine/parallel translation
// units compile purely as standard C++17 without any device compiler dependency.

#include "gmd_device_runtime.hpp"

#ifdef GMD_HAS_CUDA
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#elif defined(GMD_HAS_HIP)
#include <hipcub/device/device_radix_sort.hpp>
#include <hipcub/device/device_scan.hpp>
#endif

namespace gmd::dev::detail {

size_t exclusive_sum_i32_temp_bytes(int32_t n, const char* what) {
  if (n <= 0) return 0;
#ifdef GMD_HAS_CUDA
  size_t need = 0;
  check_status(cub::DeviceScan::ExclusiveSum(nullptr, need, static_cast<const int32_t*>(nullptr),
                                             static_cast<int32_t*>(nullptr), n),
               what);
  return need;
#elif defined(GMD_HAS_HIP)
  size_t need = 0;
  check_status(
      hipcub::DeviceScan::ExclusiveSum(nullptr, need, static_cast<const int32_t*>(nullptr),
                                       static_cast<int32_t*>(nullptr), n),
      what);
  return need;
#else
  (void)what;
  return 0;
#endif
}

void exclusive_sum_i32_async(void* d_tmp,
                             size_t& tmp_bytes,
                             const int32_t* d_in,
                             int32_t* d_out,
                             int32_t n,
                             StreamHandle stream,
                             const char* what) {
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
  (void)d_in;
  (void)d_out;
  (void)stream;
  (void)what;
#endif
}

size_t inclusive_sum_i32_temp_bytes(int32_t n) {
  if (n <= 0) return 0;
#ifdef GMD_HAS_CUDA
  size_t need = 0;
  check_status(cub::DeviceScan::InclusiveSum(nullptr, need, static_cast<const int32_t*>(nullptr),
                                             static_cast<int32_t*>(nullptr), n),
               "inclusive_sum_temp_bytes");
  return need;
#elif defined(GMD_HAS_HIP)
  size_t need = 0;
  check_status(
      hipcub::DeviceScan::InclusiveSum(nullptr, need, static_cast<const int32_t*>(nullptr),
                                       static_cast<int32_t*>(nullptr), n),
      "inclusive_sum_temp_bytes");
  return need;
#else
  return 0;
#endif
}

void inclusive_sum_i32_async(void* d_tmp,
                             size_t& tmp_bytes,
                             const int32_t* d_in,
                             int32_t* d_out,
                             int32_t n,
                             StreamHandle stream,
                             const char* what) {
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
  (void)d_in;
  (void)d_out;
  (void)stream;
  (void)what;
#endif
}

size_t radix_sort_pairs_u32_i32_temp_bytes(int32_t n, int begin_bit, int end_bit) {
  if (n <= 0) return 0;
#ifdef GMD_HAS_CUDA
  size_t need = 0;
  check_status(cub::DeviceRadixSort::SortPairs(nullptr, need, static_cast<const uint32_t*>(nullptr),
                                               static_cast<uint32_t*>(nullptr),
                                               static_cast<const int32_t*>(nullptr),
                                               static_cast<int32_t*>(nullptr), n, begin_bit,
                                               end_bit),
               "radix_sort_pairs_temp_bytes");
  return need;
#elif defined(GMD_HAS_HIP)
  size_t need = 0;
  check_status(
      hipcub::DeviceRadixSort::SortPairs(nullptr, need, static_cast<const uint32_t*>(nullptr),
                                         static_cast<uint32_t*>(nullptr),
                                         static_cast<const int32_t*>(nullptr),
                                         static_cast<int32_t*>(nullptr), n, begin_bit, end_bit),
      "radix_sort_pairs_temp_bytes");
  return need;
#else
  (void)begin_bit;
  (void)end_bit;
  return 0;
#endif
}

void radix_sort_pairs_u32_i32_async(void* d_tmp,
                                    size_t& tmp_bytes,
                                    const uint32_t* d_keys_in,
                                    uint32_t* d_keys_out,
                                    const int32_t* d_vals_in,
                                    int32_t* d_vals_out,
                                    int32_t n,
                                    int begin_bit,
                                    int end_bit,
                                    StreamHandle stream,
                                    const char* what) {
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
  (void)d_keys_in;
  (void)d_keys_out;
  (void)d_vals_in;
  (void)d_vals_out;
  (void)begin_bit;
  (void)end_bit;
  (void)stream;
  (void)what;
#endif
}

}  // namespace gmd::dev::detail
