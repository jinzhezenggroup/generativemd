# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests and runtime-boundary audit for the `gmd::dev` Hardware Abstraction Layer."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
RUNTIME_DIR = SRC_DIR / "runtime"

_CPP_HAL_TEST_SRC = r"""
#include "gmd_device_runtime.hpp"
#include "gmd_dynamic_library.hpp"
#include "gmd_fft_runtime.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

int main() {
  using namespace gmd::dev;

  // 1. Backend identity & discovery on CPU-only compile.
  static_assert(kActiveBackend == BackendKind::Cpu, "Expected CPU HAL backend");
  assert(std::string(backend_name()) == "cpu");
  assert(device_count() == 0);
  assert(last_error_string().empty());
  MemoryInfo mem{};
  assert(!query_memory_info(mem));
  assert(!enable_peer_access(0, 1));
  set_device(0);
  set_device_nothrow(0);

  // 2. Streams, events, and CapturedGraph CPU no-op semantics.
  StreamHandle stream = nullptr;
  EventHandle ev = nullptr;
  create_stream(stream, /*high_priority=*/true);
  create_event(ev);
  record_event(ev, stream);
  stream_wait_event(stream, ev);
  assert(event_query_ready(ev));
  sync_event(ev);
  sync_stream(stream);

  CapturedGraph graph;
  assert(!graph.valid());
  bool ran_capture = false;
  assert(!graph.capture_or_update(stream, [&]() { ran_capture = true; }));
  assert(!ran_capture);
  assert(!graph.valid());
  graph.reset();

  // 3. Allocation, synchronous/asynchronous transfers, peer copy, zeroing.
  double* d_a = nullptr;
  double* d_b = nullptr;
  double* h_pin = nullptr;
  const std::vector<double> src = {1.25, -2.5, 3.75, 4.0};
  upload_sync(d_a, src.data(), src.size());
  alloc_dev(d_b, src.size());
  alloc_pinned(h_pin, src.size());

  copy_d2d_async(d_b, d_a, src.size(), stream);
  copy_d2h_async(h_pin, d_b, src.size(), stream);
  sync_stream(stream);
  for (size_t i = 0; i < src.size(); ++i) {
    assert(h_pin[i] == src[i]);
  }

  zero_sync(d_b, src.size());
  std::vector<double> check(src.size(), 99.0);
  copy_d2h_sync(check.data(), d_b, src.size());
  for (double v : check) assert(v == 0.0);

  copy_peer_async(d_b, 1, d_a, 0, src.size(), stream);
  copy_d2h_sync(check.data(), d_b, src.size());
  for (size_t i = 0; i < src.size(); ++i) assert(check[i] == src[i]);

  zero_async(d_a, src.size(), stream);
  copy_d2h_sync(check.data(), d_a, src.size());
  for (double v : check) assert(v == 0.0);

  copy_h2d_nothrow(d_a, src.data(), src.size());
  copy_d2h_sync(check.data(), d_a, src.size());
  for (size_t i = 0; i < src.size(); ++i) assert(check[i] == src[i]);

  free_dev_all(d_a, d_b);
  free_pinned_all(h_pin);
  assert(d_a == nullptr && d_b == nullptr && h_pin == nullptr);

  // 4. Exclusive & inclusive prefix sums.
  const std::vector<int32_t> counts = {3, 0, 5, 2, 1};
  std::vector<int32_t> excl(counts.size(), -1);
  std::vector<int32_t> incl(counts.size(), -1);
  size_t tmp_bytes = exclusive_sum_temp_bytes<int32_t>(static_cast<int32_t>(counts.size()));
  exclusive_sum_async(nullptr, tmp_bytes, counts.data(), excl.data(),
                      static_cast<int32_t>(counts.size()), stream);
  const std::vector<int32_t> want_excl = {0, 3, 3, 8, 10};
  assert(excl == want_excl);

  size_t incl_bytes = inclusive_sum_temp_bytes<int32_t>(static_cast<int32_t>(counts.size()));
  inclusive_sum_async(nullptr, incl_bytes, counts.data(), incl.data(),
                      static_cast<int32_t>(counts.size()), stream);
  const std::vector<int32_t> want_incl = {3, 3, 8, 10, 11};
  assert(incl == want_incl);

  // 5. Radix sort pairs (full key and partial bit-slice stability).
  // Keys differ in high bits (bits 4..7) while sharing/ordering on low 4 bits (0..4).
  const std::vector<uint32_t> keys_in = {0x32u, 0x11u, 0x22u, 0x40u, 0x01u};
  const std::vector<int32_t> vals_in = {10, 20, 30, 40, 50};
  std::vector<uint32_t> keys_out(keys_in.size(), 0u);
  std::vector<int32_t> vals_out(vals_in.size(), -1);
  size_t sort_bytes = radix_sort_pairs_temp_bytes<uint32_t, int32_t>(
      static_cast<int32_t>(keys_in.size()), 0, 4);
  radix_sort_pairs_async(nullptr, sort_bytes, keys_in.data(), keys_out.data(),
                         vals_in.data(), vals_out.data(),
                         static_cast<int32_t>(keys_in.size()), 0, 4, stream);
  // Low 4 bits: 0 (idx 3), 1 (idx 1 then idx 4 - stable!), 2 (idx 0 then idx 2 - stable!).
  const std::vector<int32_t> want_vals_low4 = {40, 20, 50, 10, 30};
  assert(vals_out == want_vals_low4);

  // Full 32-bit sort.
  radix_sort_pairs_async(nullptr, sort_bytes, keys_in.data(), keys_out.data(),
                         vals_in.data(), vals_out.data(),
                         static_cast<int32_t>(keys_in.size()), 0, 32, stream);
  const std::vector<int32_t> want_vals_full = {50, 20, 30, 10, 40};
  assert(vals_out == want_vals_full);

  // 6. FFT HAL header compiles cleanly on CPU-only builds and reports unavailable cleanly.
  Fft3dPlan fft;
  assert(!fft.ready());
  assert(!fft.supports_fp32());
  bool fft_threw = false;
  try {
    fft.init(8, 8, 8, false, stream);
  } catch (const std::runtime_error&) {
    fft_threw = true;
  }
  assert(fft_threw);
  fft.destroy();

  // 7. Move-only RAII DynamicLibrary checks (process_symbol, error propagation, move, close).
  static_assert(!std::is_copy_constructible_v<DynamicLibrary>, "DynamicLibrary must be move-only");
  static_assert(!std::is_copy_assignable_v<DynamicLibrary>, "DynamicLibrary must be move-only");
  static_assert(std::is_nothrow_move_constructible_v<DynamicLibrary>,
                "DynamicLibrary must be nothrow move-constructible");
  static_assert(std::is_nothrow_move_assignable_v<DynamicLibrary>,
                "DynamicLibrary must be nothrow move-assignable");
  DynamicLibrary empty_lib;
  assert(!empty_lib.is_open());
  assert(!static_cast<bool>(empty_lib));
  assert(empty_lib.native_handle() == nullptr);
  assert(empty_lib.raw_symbol("strlen") == nullptr);
  empty_lib.close();
  assert(empty_lib.release() == nullptr);

  using StrlenFn = size_t (*)(const char*);
  auto* fn_strlen = DynamicLibrary::process_symbol<StrlenFn>("strlen");
  assert(fn_strlen != nullptr);
  assert(fn_strlen("generativemd") == 12);

  std::string dl_err;
  assert(!empty_lib.open("/nonexistent/path/lib_does_not_exist_gmd.so", DlOpenMode::NowLocal,
                         &dl_err));
  assert(!dl_err.empty());

  std::string first_err;
  DynamicLibrary miss = DynamicLibrary::open_first(
      {"/nonexistent/a_gmd.so", "/nonexistent/b_gmd.so"}, DlOpenMode::NowLocal, &first_err);
  assert(!miss);
  assert(!first_err.empty());

  bool threw_open = false;
  try {
    (void)DynamicLibrary::open_or_throw("/nonexistent/c_gmd.so", DlOpenMode::NowLocal, "unit_test");
  } catch (const std::runtime_error& ex) {
    threw_open = (std::string(ex.what()).find("unit_test") != std::string::npos);
  }
  assert(threw_open);

  bool threw_sym = false;
  try {
    (void)empty_lib.require_symbol<StrlenFn>("missing_sym", "unit_test");
  } catch (const std::runtime_error& ex) {
    threw_sym = (std::string(ex.what()).find("missing_sym") != std::string::npos);
  }
  assert(threw_sym);

  DynamicLibrary moved_lib(std::move(miss));
  assert(!moved_lib);
  empty_lib = std::move(moved_lib);
  assert(!empty_lib);

  destroy_events_all(ev);
  destroy_streams_all(stream);
  return 0;
}
"""


def _strip_cpp_comments_and_strings(text: str) -> str:
    """Remove C/C++ comments and string literals so prose/diagnostics do not trigger audits."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', text)


def test_device_runtime_hal_cpu_cpp17_unit(tmp_path: Path) -> None:
    """Compile and execute standalone C++17 unit tests for `gmd::dev` without CUDA."""
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("No C++17 host compiler found")
        return

    src = tmp_path / "test_hal.cpp"
    exe = tmp_path / "test_hal"
    src.write_text(_CPP_HAL_TEST_SRC, encoding="utf-8")

    compile_cmd: list[str] = [
        cxx,
        "-std=c++17",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{RUNTIME_DIR}",
        str(src),
        "-ldl",
        "-o",
        str(exe),
    ]
    subprocess.run(compile_cmd, check=True, capture_output=True, text=True)
    subprocess.run([str(exe)], check=True, capture_output=True, text=True)


def test_vendor_runtime_apis_isolated_to_src_runtime() -> None:
    """Ensure vendor CUDA/HIP runtime, CUB/hipCUB, and cuFFT/hipFFT APIs stay in `src/runtime/`."""
    forbidden = re.compile(
        r"""
        \#\s*include\s*<\s*(?:cuda_runtime\.h|cub/|cufft\.h|hip/|hipcub/|hipfft/)
        | \b(?:cub|hipcub)::
        | \b(?:cufft|hipfft)[A-Za-z0-9_]*\b
        | \b__(?:shfl_sync|shfl_down_sync|shfl_up_sync|shfl_xor_sync
                |ballot_sync|any_sync|all_sync)\b
        | \b(?:cuda|hip)(?:Malloc|Free|FreeHost|HostAlloc|HostMalloc|HostFree
                  |Memcpy|MemcpyAsync|MemcpyPeerAsync
                  |Memset|MemsetAsync|MemGetInfo|SetDevice|GetDeviceCount
                  |DeviceCanAccessPeer|DeviceEnablePeerAccess|DeviceGetStreamPriorityRange
                  |StreamCreate|StreamCreateWithFlags|StreamCreateWithPriority
                  |StreamDestroy|StreamSynchronize|StreamWaitEvent|StreamBeginCapture
                  |StreamEndCapture|EventCreate|EventCreateWithFlags|EventDestroy
                  |EventRecord|EventQuery|EventSynchronize|GraphDestroy|GraphInstantiate
                  |GraphExecUpdate|GraphExecDestroy|GraphLaunch|GetLastError
                  |GetErrorString|GetErrorName|Stream_t|Event_t|Error_t|Graph_t
                  |GraphExec_t|Success)\b
        """,
        re.VERBOSE,
    )

    offenders: list[str] = []
    for path in sorted(SRC_DIR.rglob("*")):
        if not path.is_file() or path.suffix not in {
            ".h",
            ".hpp",
            ".cuh",
            ".c",
            ".cpp",
            ".cu",
        }:
            continue
        if RUNTIME_DIR in path.parents:
            continue
        cleaned = _strip_cpp_comments_and_strings(path.read_text(encoding="utf-8"))
        for lineno, line in enumerate(cleaned.splitlines(), start=1):
            match = forbidden.search(line)
            if match:
                rel = path.relative_to(ROOT)
                offenders.append(f"{rel}:{lineno}: {match.group(0)}")

    assert not offenders, (
        "Direct vendor CUDA/HIP/CUB/hipCUB/cuFFT/hipFFT runtime APIs must be routed through src/runtime/:\n"
        + "\n".join(offenders)
    )


def test_device_runtime_hal_declares_cuda_hip_and_cpu_backends() -> None:
    """Verify the HAL headers and primitives provide CUDA, AMD ROCm HIP, and CPU branches."""
    dev_hdr = (RUNTIME_DIR / "gmd_device_runtime.hpp").read_text(encoding="utf-8")
    prim_cu = (RUNTIME_DIR / "gmd_device_primitives.cu").read_text(encoding="utf-8")
    fft_hdr = (RUNTIME_DIR / "gmd_fft_runtime.hpp").read_text(encoding="utf-8")

    for tok in (
        "BackendKind::Cpu",
        "BackendKind::Cuda",
        "BackendKind::Hip",
        "GMD_HAS_GPU",
        "GMD_HAS_HIP",
        "Vec4f",
        "Vec4i",
        "<hip/hip_runtime.h>",
        "hipGraphExecUpdate",
    ):
        assert tok in dev_hdr, (
            f"Missing HIP/GPU HAL symbol {tok!r} in gmd_device_runtime.hpp"
        )

    for tok in (
        "hipcub::DeviceScan::ExclusiveSum",
        "hipcub::DeviceRadixSort::SortPairs",
    ):
        assert tok in prim_cu, (
            f"Missing hipCUB primitive {tok!r} in gmd_device_primitives.cu"
        )

    for tok in (
        "GMD_HAS_HIP",
        "<hipfft/hipfft.h>",
        "libhipfft.so",
        "hipfftPlan3d",
        "hipfftExecD2Z",
        "hipfftExecR2C",
    ):
        assert tok in fft_hdr, (
            f"Missing hipFFT HAL symbol {tok!r} in gmd_fft_runtime.hpp"
        )


def test_src_has_zero_handwritten_global_kernels() -> None:
    """Enforce ZERO hand-written ``__global__`` kernels or ``<<<`` launches under ``src/``."""
    offenders: list[str] = []
    for path in sorted(SRC_DIR.rglob("*")):
        if not path.is_file() or path.suffix not in {
            ".h",
            ".hpp",
            ".cuh",
            ".c",
            ".cpp",
            ".cu",
        }:
            continue
        cleaned = _strip_cpp_comments_and_strings(path.read_text(encoding="utf-8"))
        for lineno, line in enumerate(cleaned.splitlines(), start=1):
            if re.search(r"\b__global__\b|<<<", line):
                offenders.append(f"{path.relative_to(ROOT)}:{lineno}")
    assert not offenders, (
        "All GPU device kernels and launches in generativemd/src/ must be compiled via "
        "generative-compiler (0 hand-written __global__ kernels or <<< launches allowed):\n"
        + "\n".join(offenders)
    )


def test_host_engine_and_parallel_are_pure_cpp17() -> None:
    """Enforce that all host engine/parallel/sampling/io/cli sources are pure C++17.

    Device compilation under ``src/`` is restricted solely to ``src/runtime/``.
    All files outside ``src/runtime/`` must use ``.cpp``/``.hpp`` extensions,
    ``GMD_HAS_GPU`` (not ``GMD_HAS_CUDA``), and ``gmd::dev::Vec4f``/``Vec4i``
    (not raw CUDA ``float4``/``int4``).
    """
    bad_ext: list[str] = []
    bad_tokens: list[str] = []
    forbidden = re.compile(
        r"\b(GMD_HAS_CUDA|__CUDACC__|__HIPCC__|float4|int4|make_float4|make_int4)\b"
    )
    for path in sorted(SRC_DIR.rglob("*")):
        if not path.is_file() or RUNTIME_DIR in path.parents:
            continue
        if path.suffix in {".cu", ".cuh"}:
            bad_ext.append(str(path.relative_to(ROOT)))
        if path.suffix not in {".h", ".hpp", ".c", ".cpp"}:
            continue
        cleaned = _strip_cpp_comments_and_strings(path.read_text(encoding="utf-8"))
        for lineno, line in enumerate(cleaned.splitlines(), start=1):
            m = forbidden.search(line)
            if m:
                bad_tokens.append(f"{path.relative_to(ROOT)}:{lineno}: {m.group(0)}")
    assert not bad_ext, (
        "Only src/runtime/ may contain .cu/.cuh files; host code must be pure .cpp/.hpp:\n"
        + "\n".join(bad_ext)
    )
    assert not bad_tokens, (
        "Host code outside src/runtime/ must use GMD_HAS_GPU and gmd::dev::Vec4f/Vec4i:\n"
        + "\n".join(bad_tokens)
    )


def test_dlfcn_isolated_to_dynamic_library_header() -> None:
    """Enforce ZERO direct `<dlfcn.h>` or raw dlopen/dlsym/dlclose/dlerror outside `gmd_dynamic_library.hpp`."""
    dynlib_hdr = RUNTIME_DIR / "gmd_dynamic_library.hpp"
    assert dynlib_hdr.is_file(), f"Missing RAII dynamic library header: {dynlib_hdr}"

    forbidden = re.compile(
        r"""
        \#\s*include\s*<\s*dlfcn\.h\s*>
        | \b(?:dlopen|dlsym|dlclose|dlerror
              |RTLD_NOW|RTLD_LAZY|RTLD_LOCAL|RTLD_GLOBAL|RTLD_DEFAULT|RTLD_NEXT)\b
        """,
        re.VERBOSE,
    )

    offenders: list[str] = []
    for path in sorted(SRC_DIR.rglob("*")):
        if not path.is_file() or path.suffix not in {
            ".h",
            ".hpp",
            ".cuh",
            ".c",
            ".cpp",
            ".cu",
        }:
            continue
        if path.resolve() == dynlib_hdr.resolve():
            continue
        cleaned = _strip_cpp_comments_and_strings(path.read_text(encoding="utf-8"))
        for lineno, line in enumerate(cleaned.splitlines(), start=1):
            match = forbidden.search(line)
            if match:
                offenders.append(f"{path.relative_to(ROOT)}:{lineno}: {match.group(0)}")

    assert not offenders, (
        "All dynamic library loading under src/ must use gmd::dev::DynamicLibrary "
        "(src/runtime/gmd_dynamic_library.hpp):\n" + "\n".join(offenders)
    )
