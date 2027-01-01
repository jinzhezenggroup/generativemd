"""Native 3-tier ``.pt2`` / ``.pte`` inspection and zero-link-dependency Pure AOTI C++17 adapter.

Provides:
  1. :func:`inspect_pt2_file`: pure-stdlib inspection classifying any ``.pt2`` / ``.pte``
     archive into ExportedProgram (``models/model.json``), embedded DeePMD ``dpmodel``
     (``extra/model.json``), and/or precompiled AOTInductor (``data/aotinductor/model/*.wrapper.so``).
  2. :func:`build_aoti_pt2_bundle`: extracts a pure AOTInductor ``.pt2`` package and
     compiles & caches a lightweight C++17 adapter ``.so`` implementing GenerativeMD's
     ``mlip_cuda.h`` C ABI (``gqc_mlip_cuda_*``).

Design invariants:
  - **Zero required PyTorch/LibTorch build or install dependency**: the adapter compiles
    with plain ``g++ -O3 -std=c++17 -shared -fPIC`` using only PyTorch's stable C shim
    signatures (``aoti_torch_*``) and ``AOTInductorModelContainer*`` C ABI resolved via
    ``dlopen`` / ``dlsym`` at runtime.
  - **Zero ``nvcc`` required**: CUDA AOTI packages resolve ``libcudart.so`` and PyTorch's
    CUDA stream/device guard C shim dynamically at runtime via ``dlopen`` and run on the
    caller's ``cudaStream_t``.
  - **Safe archive extraction & atomic cache publishing**: rejects absolute paths,
    backslashes, ``..`` traversal, and untrusted ``AOTI_DEVICE_KEY`` strings, and publishes
    extracted files and compiled ``.so`` bundles atomically via ``os.replace``.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from ...core.compiler import PotentialBundle

_AOTI_ADAPTER_SCHEMA_VERSION = "aoti_v2"


@dataclass(frozen=True)
class Pt2FileInfo:
    """Lightweight classification of a ``.pt2`` / ``.pte`` ZIP archive."""

    path: str
    has_exported_program: bool
    has_aoti: bool
    has_deepmd_dpmodel: bool
    has_deepmd_metadata: bool
    model_json_entry: str | None = None
    aoti_wrapper_so_entry: str | None = None
    aoti_device_key: str | None = None
    deepmd_model_json_entry: str | None = None
    deepmd_metadata_entry: str | None = None
    extra_entries: dict[str, str] = field(default_factory=dict)

    @property
    def kind(self) -> str:
        if self.has_exported_program:
            return "exported_program"
        if self.has_deepmd_dpmodel and self.has_aoti:
            return "deepmd_pt2_hybrid"
        if self.has_deepmd_dpmodel:
            return "deepmd_dpmodel"
        if self.has_aoti:
            return "aoti"
        return "unknown"


def _find_entry_by_suffix(names: list[str], suffixes: tuple[str, ...]) -> str | None:
    matches = [
        n for n in names if any(n == suf or n.endswith("/" + suf) for suf in suffixes)
    ]
    return min(matches, key=len) if matches else None


def inspect_pt2_file(path: str | Path) -> Pt2FileInfo:
    """Inspect a ``.pt2`` / ``.pte`` ZIP archive using pure Python stdlib.

    Delegates to ``generative_compiler.pt2_export.inspect_pt2_archive`` when
    available, with a built-in pure-stdlib fallback for older compiler versions.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"PT2 archive not found: {p}")

    try:
        pt2_mod = importlib.import_module("generative_compiler.pt2_export")
        info = pt2_mod.inspect_pt2_archive(p)
        return Pt2FileInfo(
            path=info.path,
            has_exported_program=info.has_exported_program,
            has_aoti=info.has_aoti,
            has_deepmd_dpmodel=info.has_deepmd_dpmodel,
            has_deepmd_metadata=info.has_deepmd_metadata,
            model_json_entry=info.model_json_entry,
            aoti_wrapper_so_entry=info.aoti_wrapper_so_entry,
            aoti_device_key=info.aoti_device_key,
            deepmd_model_json_entry=info.deepmd_model_json_entry,
            deepmd_metadata_entry=info.deepmd_metadata_entry,
            extra_entries=dict(info.extra_entries),
        )
    except ImportError:
        pass

    if not zipfile.is_zipfile(p):
        raise ValueError(f"File is not a valid ZIP/PT2 archive: {p}")

    with zipfile.ZipFile(p, "r") as zf:
        names = zf.namelist()
        model_json_entry = _find_entry_by_suffix(
            names, ("models/model.json", "serialized_exported_program.json")
        )
        aoti_so_candidates = [
            n
            for n in names
            if "/data/aotinductor/" in f"/{n}" and n.endswith(".wrapper.so")
        ]
        if not aoti_so_candidates:
            aoti_so_candidates = [
                n
                for n in names
                if "/data/aotinductor/" in f"/{n}" and n.endswith(".so")
            ]
        aoti_wrapper_so_entry = (
            min(aoti_so_candidates, key=len) if aoti_so_candidates else None
        )
        aoti_device_key: str | None = None
        wmeta_candidates = [
            n
            for n in names
            if "/data/aotinductor/" in f"/{n}"
            and n.endswith(("wrapper_metadata.json", "metadata.json"))
        ]
        for wmeta in sorted(wmeta_candidates, key=len):
            try:
                wm = json.loads(zf.read(wmeta).decode("utf-8"))
                if isinstance(wm, dict) and "AOTI_DEVICE_KEY" in wm:
                    aoti_device_key = str(wm["AOTI_DEVICE_KEY"])
                    break
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue

        extra_entries: dict[str, str] = {}
        for n in names:
            if n.endswith("/"):
                continue
            for marker in ("/extra/", "/extra_files/"):
                if marker in f"/{n}":
                    rel = f"/{n}".split(marker, 1)[1]
                    if rel and rel not in extra_entries:
                        extra_entries[rel] = n
                    break

        return Pt2FileInfo(
            path=str(p),
            has_exported_program=model_json_entry is not None,
            has_aoti=aoti_wrapper_so_entry is not None,
            has_deepmd_dpmodel="model.json" in extra_entries,
            has_deepmd_metadata="metadata.json" in extra_entries,
            model_json_entry=model_json_entry,
            aoti_wrapper_so_entry=aoti_wrapper_so_entry,
            aoti_device_key=aoti_device_key,
            deepmd_model_json_entry=extra_entries.get("model.json"),
            deepmd_metadata_entry=extra_entries.get("metadata.json"),
            extra_entries=extra_entries,
        )


def _normalize_aoti_device_key(raw_key: str | None, pt2_path: Path) -> str:
    """Strictly allowlist ``AOTI_DEVICE_KEY`` to ``'cpu'`` or ``'cuda'``."""
    raw = (raw_key or "cpu").strip().lower()
    if raw == "cpu":
        return "cpu"
    if raw == "cuda":
        return "cuda"
    if raw.startswith("cuda:"):
        idx_s = raw.split(":", 1)[1]
        if idx_s.isdigit():
            return "cuda"
    raise ValueError(
        f"Unsupported AOTI_DEVICE_KEY {raw_key!r} in {pt2_path}; "
        "GenerativeMD's Pure AOTI adapter supports only 'cpu' and 'cuda' packages."
    )


def _find_libtorch_dir(explicit: str | Path | None = None) -> Path | None:
    """Locate user-installed ``libtorch`` shared-library directory without importing ``torch``."""
    candidates: list[Path] = []
    if explicit is not None:
        ep = Path(explicit).expanduser().resolve()
        candidates.append(ep / "lib" if (ep / "lib").is_dir() else ep)
    env_dir = os.environ.get("LIBTORCH_DIR") or os.environ.get("TORCH_LIB_DIR")
    if env_dir:
        ep = Path(env_dir).expanduser().resolve()
        candidates.append(ep / "lib" if (ep / "lib").is_dir() else ep)
    spec = importlib.util.find_spec("torch")
    if spec is not None and spec.origin:
        candidates.append(Path(spec.origin).resolve().parent / "lib")
    for cand in candidates:
        if (cand / "libtorch_cpu.so").is_file() or (cand / "libtorch.so").is_file():
            return cand
    return None


def _validate_zip_member(member: str) -> PurePosixPath:
    if not member or member.startswith("/") or "\\" in member:
        raise ValueError(f"Unsafe ZIP member path in PT2 archive: {member!r}")
    pp = PurePosixPath(member)
    if any(part in ("..", "", "/") for part in pp.parts):
        raise ValueError(f"Unsafe traversal in PT2 ZIP member: {member!r}")
    return pp


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write ``data`` to a PID/UUID-unique sibling temp file and rename atomically."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _extract_aoti_payload(
    pt2_path: Path, info: Pt2FileInfo, payload_dir: Path
) -> tuple[Path, Path, dict[str, Any]]:
    """Safely and atomically extract ``data/aotinductor/`` files and parse ``extra/metadata.json``."""
    if not info.has_aoti or info.aoti_wrapper_so_entry is None:
        raise ValueError(
            f"Archive {pt2_path} does not contain an AOTInductor wrapper .so"
        )
    if not info.has_deepmd_metadata or info.deepmd_metadata_entry is None:
        raise ValueError(
            f"Pure AOTI archive {pt2_path} is missing `extra/metadata.json` "
            "(rcut, type_map, sel, nnei, output_keys); cannot infer MLIP interface."
        )

    payload_dir.mkdir(parents=True, exist_ok=True)
    payload_root = payload_dir.resolve()
    with zipfile.ZipFile(pt2_path, "r") as zf:
        meta = json.loads(zf.read(info.deepmd_metadata_entry).decode("utf-8"))
        if not isinstance(meta, dict):
            raise TypeError(f"Malformed metadata.json in {pt2_path}")

        wrapper_rel = _validate_zip_member(info.aoti_wrapper_so_entry)
        aoti_dir_prefix = str(wrapper_rel.parent)
        for member in zf.namelist():
            if member.endswith("/"):
                continue
            pp = _validate_zip_member(member)
            if str(pp.parent) == aoti_dir_prefix or member.startswith(
                aoti_dir_prefix + "/"
            ):
                target = (payload_root / pp).resolve()
                if not str(target).startswith(str(payload_root) + os.sep):
                    raise ValueError(f"ZIP extraction escape detected for {member!r}")
                _atomic_write_bytes(target, zf.read(member))

    wrapper_so = (payload_root / wrapper_rel).resolve()
    cubin_dir = wrapper_so.parent
    if not wrapper_so.is_file():
        raise FileNotFoundError(f"Failed to extract AOTI wrapper .so from {pt2_path}")
    return wrapper_so, cubin_dir, meta


def _c_str(s: str) -> str:
    """Encode ``s`` as a valid C++17 UTF-8 string literal (safe for control chars & non-BMP Unicode)."""
    out: list[str] = ['"']
    for b in s.encode("utf-8"):
        if b == 0x22:  # '"'
            out.append('\\"')
        elif b == 0x5C:  # '\\'
            out.append("\\\\")
        elif 0x20 <= b <= 0x7E:
            out.append(chr(b))
        else:
            out.append(f"\\{b:03o}")
    out.append('"')
    return "".join(out)


def _emit_aoti_adapter_cpp(
    *,
    model_id: str,
    wrapper_so: Path,
    cubin_dir: Path,
    libtorch_dir: Path | None,
    device_key: str,
    rcut: float,
    type_map: list[str],
    sel: list[int],
    nnei: int,
    mixed_types: bool,
    has_message_passing: bool,
    dim_fparam: int,
    default_fparam: list[float],
    dim_chg_spin: int,
    default_chg_spin: list[float],
    pair_exclude_types: list[tuple[int, int]],
    output_keys: list[str],
) -> str:
    """Generate a self-contained C++17 AOTI adapter implementing ``mlip_cuda.h``."""
    is_cuda = device_key == "cuda"
    type_names_c = ", ".join(_c_str(t) for t in type_map)
    sel_c = ", ".join(str(int(s)) for s in sel)
    sel_offsets: list[int] = []
    acc = 0
    for s in sel:
        sel_offsets.append(acc)
        acc += int(s)
    sel_off_c = ", ".join(str(o) for o in sel_offsets)
    default_fp_c = (
        ", ".join(f"{float(v)!r}" for v in default_fparam) if default_fparam else "0.0"
    )
    default_cs_c = (
        ", ".join(f"{float(v)!r}" for v in default_chg_spin)
        if default_chg_spin
        else "0.0"
    )

    ntypes = len(type_map)
    excl_tbl = [1] * (ntypes * ntypes)
    for ti, tj in pair_exclude_types:
        if 0 <= ti < ntypes and 0 <= tj < ntypes:
            excl_tbl[ti * ntypes + tj] = 0
            excl_tbl[tj * ntypes + ti] = 0
    excl_tbl_c = ", ".join(str(v) for v in excl_tbl)

    idx_energy = output_keys.index("energy") if "energy" in output_keys else -1
    idx_energy_redu = (
        output_keys.index("energy_redu") if "energy_redu" in output_keys else -1
    )
    idx_force = (
        output_keys.index("energy_derv_r") if "energy_derv_r" in output_keys else -1
    )
    idx_virial = (
        output_keys.index("energy_derv_c_redu")
        if "energy_derv_c_redu" in output_keys
        else -1
    )

    expected_inputs = 4 + (1 if dim_fparam > 0 else 0) + (1 if dim_chg_spin > 0 else 0)

    return f"""// Auto-generated GenerativeMD Pure AOTInductor (.pt2) C ABI Adapter
// Zero link-time LibTorch dependency; loads libtorch + AOTI wrapper.so via dlopen.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

extern "C" {{

#define GQC_MLIP_CUDA_ABI_VERSION 1u

enum {{
  GQC_MLIP_CUDA_CAP_DEVICE_EVAL = 1u << 0,
  GQC_MLIP_CUDA_CAP_HOST_EVAL = 1u << 1,
  GQC_MLIP_CUDA_CAP_VIRIAL = 1u << 2,
  GQC_MLIP_CUDA_CAP_ATOM_ENERGY = 1u << 3,
  GQC_MLIP_CUDA_CAP_CUDA_GRAPH = 1u << 4,
  GQC_MLIP_CUDA_CAP_CHARGE_SPIN = 1u << 5,
  GQC_MLIP_CUDA_CAP_CELL_AUTO = 1u << 6,
  GQC_MLIP_CUDA_CAP_ATOM_VIRIAL = 1u << 7,
  GQC_MLIP_CUDA_CAP_ASYNC_EV = 1u << 8,
  GQC_MLIP_CUDA_CAP_NATIVE_CPU = 1u << 9
}};

enum {{
  GQC_MLIP_NLIST_LAYOUT_ROW_MAJOR = 0,
  GQC_MLIP_NLIST_LAYOUT_COL_MAJOR = 1,
  GQC_MLIP_NLIST_LAYOUT_CSR = 2,
  GQC_MLIP_NLIST_LAYOUT_CELL_AUTO = 3
}};

typedef struct gqc_mlip_cuda_info_t {{
  uint32_t abi_version;
  uint32_t capabilities;
  double rcut_angstrom;
  int32_t n_types;
  const char* const* type_names;
  const char* model_id;
  const char* architecture;
  const char* precision_mode;
  uint64_t weights_bytes;
  const char* weights_sha256;
}} gqc_mlip_cuda_info_t;

typedef struct gqc_mlip_cuda_nlist_view_t {{
  int32_t nlocal;
  int32_t nall;
  int32_t inum;
  const int32_t* d_ilist;
  const int32_t* d_numneigh;
  const int32_t* d_neighbors;
  const int32_t* d_row_ptr;
  int32_t neigh_stride;
  int32_t neigh_layout;
  int32_t neigh_mask;
  const void* d_x;
  int32_t x_is_f32;
  const int32_t* d_type;
  const int32_t* d_type_remap;
  int32_t type_remap_len;
  const void* d_tag;
  const int32_t* d_map_array;
  int32_t tag_size;
  int32_t map_tag_max;
  double coord_to_angstrom;
  double energy_from_ev;
  double force_from_ev_ang;
  double virial_from_ev;
  int32_t ago;
  int32_t compute_energy;
  int32_t compute_virial;
  int32_t newton_pair;
  double total_charge;
  double spin_multiplicity;
}} gqc_mlip_cuda_nlist_view_t;

typedef struct gqc_mlip_cuda_host_view_t {{
  int32_t nlocal;
  int32_t nall;
  int32_t inum;
  const int32_t* ilist;
  const int32_t* numneigh;
  const int32_t* const* firstneigh;
  int32_t neigh_mask;
  const double* x;
  const int32_t* type;
  const int32_t* ghost_owner;
  double coord_to_angstrom;
  double energy_from_ev;
  double force_from_ev_ang;
  double virial_from_ev;
  int32_t compute_energy;
  int32_t compute_virial;
  int32_t newton_pair;
  double total_charge;
  double spin_multiplicity;
}} gqc_mlip_cuda_host_view_t;

typedef struct gqc_mlip_cuda_context_t* gqc_mlip_cuda_handle_t;

}}  // extern "C"

namespace {{

constexpr bool kIsCuda = {"true" if is_cuda else "false"};
constexpr double kRcut = {float(rcut)!r};
constexpr int32_t kNTypes = {ntypes};
constexpr int32_t kNNei = {int(nnei)};
constexpr bool kMixedTypes = {"true" if mixed_types else "false"};
constexpr bool kHasMessagePassing = {"true" if has_message_passing else "false"};
constexpr int32_t kDimFparam = {int(dim_fparam)};
constexpr int32_t kDimChgSpin = {int(dim_chg_spin)};
constexpr bool kHasDefaultFparam = {"true" if bool(default_fparam) else "false"};
constexpr bool kHasDefaultChgSpin = {"true" if bool(default_chg_spin) else "false"};
constexpr int32_t kExpectedInputs = {expected_inputs};
constexpr int32_t kExpectedOutputs = {len(output_keys)};
constexpr int32_t kIdxEnergy = {idx_energy};
constexpr int32_t kIdxEnergyRedu = {idx_energy_redu};
constexpr int32_t kIdxForce = {idx_force};
constexpr int32_t kIdxVirial = {idx_virial};

static const char* kWrapperSoPath = {_c_str(str(wrapper_so))};
static const char* kCubinDir = {_c_str(str(cubin_dir))};
static const char* kLibTorchDir = {_c_str(str(libtorch_dir) if libtorch_dir else "")};
static const char* kModelId = {_c_str(model_id)};
static const char* kTypeNames[{ntypes}] = {{ {type_names_c} }};
static const int32_t kSel[{len(sel)}] = {{ {sel_c} }};
static const int32_t kSelOff[{len(sel_offsets)}] = {{ {sel_off_c} }};
static const double kDefaultFparam[{max(1, len(default_fparam))}] = {{ {default_fp_c} }};
static const double kDefaultChgSpin[{max(1, len(default_chg_spin))}] = {{ {default_cs_c} }};
static const int32_t kPairKeep[{ntypes * ntypes}] = {{ {excl_tbl_c} }};

using AOTIRuntimeError = int32_t;
using AOTITorchError = int32_t;
using AtenTensorHandle = void*;
using AOTInductorModelContainerHandle = void*;
using AOTInductorStreamHandle = void*;
using AOTIProxyExecutorHandle = void*;
using CUDAGuardHandle = void*;
using CUDAStreamGuardHandle = void*;

// Stable C shim function pointers resolved from libtorch_cpu.so / libtorch_cuda.so
using fn_i32_void = int32_t (*)();
using fn_grad_get = bool (*)();
using fn_grad_set = void (*)(bool);
using fn_create_from_blob = AOTITorchError (*)(
    void*, int64_t, const int64_t*, const int64_t*, int64_t, int32_t, int32_t, int32_t,
    AtenTensorHandle*);
using fn_empty_strided = AOTITorchError (*)(
    int64_t, const int64_t*, const int64_t*, int32_t, int32_t, int32_t, AtenTensorHandle*);
using fn_delete_tensor = AOTITorchError (*)(AtenTensorHandle);
using fn_get_data_ptr = AOTITorchError (*)(AtenTensorHandle, void**);
using fn_get_numel = AOTITorchError (*)(AtenTensorHandle, int64_t*);
using fn_get_dtype = AOTITorchError (*)(AtenTensorHandle, int32_t*);
using fn_get_device_type = AOTITorchError (*)(AtenTensorHandle, int32_t*);
using fn_is_contiguous = AOTITorchError (*)(AtenTensorHandle, bool*);
using fn_clone = AOTITorchError (*)(AtenTensorHandle, AtenTensorHandle*);
using fn_create_cuda_guard = AOTITorchError (*)(int32_t, CUDAGuardHandle*);
using fn_delete_cuda_guard = AOTITorchError (*)(CUDAGuardHandle);
using fn_create_cuda_stream_guard = AOTITorchError (*)(void*, int32_t, CUDAStreamGuardHandle*);
using fn_delete_cuda_stream_guard = AOTITorchError (*)(CUDAStreamGuardHandle);

// Stable AOTI container C ABI function pointers resolved from *.wrapper.so
using fn_container_create_dev = AOTIRuntimeError (*)(
    AOTInductorModelContainerHandle*, size_t, const char*, const char*);
using fn_container_delete = AOTIRuntimeError (*)(AOTInductorModelContainerHandle);
using fn_container_run = AOTIRuntimeError (*)(
    AOTInductorModelContainerHandle, AtenTensorHandle*, size_t, AtenTensorHandle*, size_t,
    AOTInductorStreamHandle, AOTIProxyExecutorHandle);
using fn_container_get_size = AOTIRuntimeError (*)(AOTInductorModelContainerHandle, size_t*);

// Minimal CUDA runtime symbols resolved dynamically from libcudart.so when kIsCuda is true.
using fn_cuda_memcpy_async = int (*)(void*, const void*, size_t, int, void*);
using fn_cuda_stream_sync = int (*)(void*);
using fn_cuda_get_device = int (*)(int*);
constexpr int kCudaMemcpyH2D = 1;
constexpr int kCudaMemcpyD2H = 2;

static thread_local std::string g_last_error;

static void set_error(const std::string& msg) {{
  g_last_error = msg;
}}

static inline double norm_scale(double v) {{
  return (v != 0.0) ? v : 1.0;
}}

static void* try_dlopen(const std::string& dir, const char* soname, int flags) {{
  if (!dir.empty()) {{
    std::string full = dir + "/" + soname;
    void* h = dlopen(full.c_str(), flags);
    if (h) return h;
    std::string full_lib = dir + "/lib/" + soname;
    h = dlopen(full_lib.c_str(), flags);
    if (h) return h;
  }}
  return dlopen(soname, flags);
}}

struct AotiRuntime {{
  fn_create_from_blob create_from_blob = nullptr;
  fn_empty_strided empty_strided = nullptr;
  fn_delete_tensor delete_tensor = nullptr;
  fn_get_data_ptr get_data_ptr = nullptr;
  fn_get_numel get_numel = nullptr;
  fn_get_dtype get_dtype = nullptr;
  fn_get_device_type get_device_type = nullptr;
  fn_is_contiguous is_contiguous = nullptr;
  fn_clone clone_tensor = nullptr;
  fn_grad_get grad_get = nullptr;
  fn_grad_set grad_set = nullptr;
  fn_create_cuda_guard create_cuda_guard = nullptr;
  fn_delete_cuda_guard delete_cuda_guard = nullptr;
  fn_create_cuda_stream_guard create_cuda_stream_guard = nullptr;
  fn_delete_cuda_stream_guard delete_cuda_stream_guard = nullptr;
  int32_t dev_cpu = 0;
  int32_t dev_cuda = 1;
  int32_t dt_f64 = 7;
  int32_t dt_f32 = 6;
  int32_t dt_i64 = 4;

  fn_cuda_memcpy_async cuda_memcpy_async = nullptr;
  fn_cuda_stream_sync cuda_stream_sync = nullptr;
  fn_cuda_get_device cuda_get_device = nullptr;

  bool loaded = false;
  std::string load_error;
  std::mutex init_mu;

  bool ensure_loaded() {{
    std::lock_guard<std::mutex> lk(init_mu);
    if (loaded) return true;

    std::string dir = kLibTorchDir;
    if (dir.empty()) {{
      if (const char* env = std::getenv("LIBTORCH_DIR")) dir = env;
    }}
    if (dir.empty()) {{
      if (const char* env = std::getenv("TORCH_LIB_DIR")) dir = env;
    }}

    const int gflags = RTLD_NOW | RTLD_GLOBAL;
    (void)try_dlopen(dir, "libtorch_global_deps.so", gflags);
    (void)try_dlopen(dir, "libc10.so", gflags);
    void* h_cpu = try_dlopen(dir, "libtorch_cpu.so", gflags);
    if (!h_cpu) {{
      const char* err = dlerror();
      load_error =
          std::string("Pure AOTInductor (.pt2) execution requires user-installed PyTorch/LibTorch "
                      "(`libtorch_cpu.so`), which could not be loaded (searched dir='") +
          dir + "' and LD_LIBRARY_PATH): " + (err ? err : "not found") +
          ". Install PyTorch (`pip install torch`) or set LIBTORCH_DIR.";
      return false;
    }}
    void* h_cuda = nullptr;
    if (kIsCuda) {{
      (void)try_dlopen(dir, "libc10_cuda.so", gflags);
      h_cuda = try_dlopen(dir, "libtorch_cuda.so", gflags);
      if (!h_cuda) {{
        const char* err = dlerror();
        load_error =
            std::string("CUDA AOTInductor (.pt2) execution requires CUDA-enabled PyTorch/LibTorch "
                        "(`libtorch_cuda.so`): ") +
            (err ? err : "not found");
        return false;
      }}
      void* h_cudart = dlopen("libcudart.so", RTLD_NOW | RTLD_LOCAL);
      if (!h_cudart) h_cudart = dlopen("libcudart.so.12", RTLD_NOW | RTLD_LOCAL);
      if (!h_cudart) h_cudart = dlopen("libcudart.so.13", RTLD_NOW | RTLD_LOCAL);
      auto lookup_rt = [&](const char* sym) -> void* {{
        void* p = h_cudart ? dlsym(h_cudart, sym) : nullptr;
        if (!p) p = dlsym(RTLD_DEFAULT, sym);
        return p;
      }};
      cuda_memcpy_async = reinterpret_cast<fn_cuda_memcpy_async>(lookup_rt("cudaMemcpyAsync"));
      cuda_stream_sync = reinterpret_cast<fn_cuda_stream_sync>(lookup_rt("cudaStreamSynchronize"));
      cuda_get_device = reinterpret_cast<fn_cuda_get_device>(lookup_rt("cudaGetDevice"));
      if (!cuda_memcpy_async || !cuda_stream_sync || !cuda_get_device) {{
        load_error = "Failed to resolve CUDA runtime symbols (cudaMemcpyAsync/cudaStreamSynchronize/cudaGetDevice)";
        return false;
      }}
    }}
    (void)try_dlopen(dir, "libtorch.so", gflags);

    auto req = [&](const char* sym) -> void* {{
      void* p = dlsym(h_cpu, sym);
      if (!p) p = dlsym(RTLD_DEFAULT, sym);
      if (!p) load_error = std::string("Missing AOTI C shim symbol in libtorch_cpu.so: ") + sym;
      return p;
    }};

    auto f_dev_cpu = reinterpret_cast<fn_i32_void>(req("aoti_torch_device_type_cpu"));
    auto f_dev_cuda = reinterpret_cast<fn_i32_void>(req("aoti_torch_device_type_cuda"));
    auto f_dt_f64 = reinterpret_cast<fn_i32_void>(req("aoti_torch_dtype_float64"));
    auto f_dt_f32 = reinterpret_cast<fn_i32_void>(req("aoti_torch_dtype_float32"));
    auto f_dt_i64 = reinterpret_cast<fn_i32_void>(req("aoti_torch_dtype_int64"));
    create_from_blob = reinterpret_cast<fn_create_from_blob>(req("aoti_torch_create_tensor_from_blob"));
    empty_strided = reinterpret_cast<fn_empty_strided>(req("aoti_torch_empty_strided"));
    delete_tensor = reinterpret_cast<fn_delete_tensor>(req("aoti_torch_delete_tensor_object"));
    get_data_ptr = reinterpret_cast<fn_get_data_ptr>(req("aoti_torch_get_data_ptr"));
    get_numel = reinterpret_cast<fn_get_numel>(req("aoti_torch_get_numel"));
    get_dtype = reinterpret_cast<fn_get_dtype>(req("aoti_torch_get_dtype"));
    get_device_type = reinterpret_cast<fn_get_device_type>(req("aoti_torch_get_device_type"));
    is_contiguous = reinterpret_cast<fn_is_contiguous>(dlsym(h_cpu, "aoti_torch_is_contiguous"));
    clone_tensor = reinterpret_cast<fn_clone>(dlsym(h_cpu, "aoti_torch_clone"));
    grad_get = reinterpret_cast<fn_grad_get>(dlsym(h_cpu, "aoti_torch_grad_mode_is_enabled"));
    grad_set = reinterpret_cast<fn_grad_set>(dlsym(h_cpu, "aoti_torch_grad_mode_set_enabled"));

    if (kIsCuda) {{
      auto lookup_cuda = [&](const char* sym) -> void* {{
        void* p = h_cuda ? dlsym(h_cuda, sym) : nullptr;
        if (!p) p = dlsym(RTLD_DEFAULT, sym);
        return p;
      }};
      create_cuda_guard = reinterpret_cast<fn_create_cuda_guard>(lookup_cuda("aoti_torch_create_cuda_guard"));
      delete_cuda_guard = reinterpret_cast<fn_delete_cuda_guard>(lookup_cuda("aoti_torch_delete_cuda_guard"));
      create_cuda_stream_guard = reinterpret_cast<fn_create_cuda_stream_guard>(lookup_cuda("aoti_torch_create_cuda_stream_guard"));
      delete_cuda_stream_guard = reinterpret_cast<fn_delete_cuda_stream_guard>(lookup_cuda("aoti_torch_delete_cuda_stream_guard"));
    }}

    if (!f_dev_cpu || !f_dev_cuda || !f_dt_f64 || !f_dt_f32 || !f_dt_i64 ||
        !create_from_blob || !empty_strided || !delete_tensor || !get_data_ptr ||
        !get_numel || !get_dtype || !get_device_type) {{
      return false;
    }}
    dev_cpu = f_dev_cpu();
    dev_cuda = f_dev_cuda();
    dt_f64 = f_dt_f64();
    dt_f32 = f_dt_f32();
    dt_i64 = f_dt_i64();
    loaded = true;
    return true;
  }}
}};

static AotiRuntime& runtime() {{
  static AotiRuntime* rt = new AotiRuntime();
  return *rt;
}}

struct GradModeOffGuard {{
  bool prev = false;
  bool active = false;
  GradModeOffGuard() {{
    auto& rt = runtime();
    if (rt.grad_get && rt.grad_set) {{
      prev = rt.grad_get();
      rt.grad_set(false);
      active = true;
    }}
  }}
  ~GradModeOffGuard() {{
    if (active) {{
      runtime().grad_set(prev);
    }}
  }}
}};

struct CudaDeviceAndStreamGuard {{
  CUDAGuardHandle dev_guard = nullptr;
  CUDAStreamGuardHandle stream_guard = nullptr;
  CudaDeviceAndStreamGuard(int32_t dev_idx, void* cuda_stream) {{
    if (!kIsCuda) return;
    auto& rt = runtime();
    if (rt.create_cuda_guard && rt.delete_cuda_guard) {{
      (void)rt.create_cuda_guard(dev_idx, &dev_guard);
    }}
    if (cuda_stream != nullptr && rt.create_cuda_stream_guard && rt.delete_cuda_stream_guard) {{
      (void)rt.create_cuda_stream_guard(cuda_stream, dev_idx, &stream_guard);
    }}
  }}
  ~CudaDeviceAndStreamGuard() {{
    auto& rt = runtime();
    if (stream_guard && rt.delete_cuda_stream_guard) {{
      rt.delete_cuda_stream_guard(stream_guard);
    }}
    if (dev_guard && rt.delete_cuda_guard) {{
      rt.delete_cuda_guard(dev_guard);
    }}
  }}
}};

struct ScopedTensorList {{
  std::vector<AtenTensorHandle> handles;
  explicit ScopedTensorList(size_t n = 0) : handles(n, nullptr) {{}}
  ~ScopedTensorList() {{
    auto& rt = runtime();
    for (auto h : handles) {{
      if (h != nullptr && rt.delete_tensor) {{
        rt.delete_tensor(h);
      }}
    }}
  }}
  void release_all() {{
    std::fill(handles.begin(), handles.end(), nullptr);
  }}
}};

struct NbrEntry {{
  double r2;
  int32_t j;
  int32_t tj;
}};

}}  // namespace

struct gqc_mlip_cuda_context_t {{
  void* wrapper_dl = nullptr;
  AOTInductorModelContainerHandle container = nullptr;
  fn_container_delete container_delete = nullptr;
  fn_container_run container_run = nullptr;
  int32_t cuda_dev_idx = 0;
  std::mutex eval_mu;
}};

namespace {{

static bool build_dense_inputs_host(
    int32_t nlocal,
    int32_t nall,
    const double* x,
    const int32_t* type,
    const int32_t* ghost_owner,
    const int32_t* row_ptr,
    const int32_t* col_idx,
    int32_t n_edges,
    const int32_t* ilist,
    const int32_t* numneigh,
    const int32_t* const* firstneigh,
    int32_t inum,
    int32_t neigh_mask,
    double coord_scale,
    double total_charge,
    double spin_multiplicity,
    std::vector<double>& coord_out,
    std::vector<int64_t>& atype_out,
    std::vector<int64_t>& nlist_out,
    std::vector<int64_t>& mapping_out,
    std::vector<int32_t>& fold_owner_out,
    std::vector<double>& fparam_out,
    std::vector<double>& chg_spin_out,
    std::string& err) {{
  if (nall < nlocal) {{
    err = "Invalid atom counts: nall (" + std::to_string(nall) + ") < nlocal (" +
          std::to_string(nlocal) + ")";
    return false;
  }}
  if (!x || !type) {{
    err = "Null coordinate or atom-type pointer in AOTI view";
    return false;
  }}
  const double cscale = norm_scale(coord_scale);
  coord_out.resize(static_cast<size_t>(nall) * 3);
  for (int32_t k = 0; k < nall * 3; ++k) {{
    coord_out[k] = x[k] * cscale;
  }}
  atype_out.resize(static_cast<size_t>(nall));
  mapping_out.resize(static_cast<size_t>(nall));
  fold_owner_out.resize(static_cast<size_t>(nall));
  for (int32_t k = 0; k < nall; ++k) {{
    const int32_t tk = type[k];
    if (tk < 0 || tk >= kNTypes) {{
      err = "Atom " + std::to_string(k) + " has out-of-range model type " +
            std::to_string(tk) + " (expected 0 <= type < " + std::to_string(kNTypes) + ")";
      return false;
    }}
    atype_out[k] = static_cast<int64_t>(tk);
    if (k < nlocal) {{
      mapping_out[k] = static_cast<int64_t>(k);
      fold_owner_out[k] = k;
    }} else {{
      const int32_t own = ghost_owner ? ghost_owner[k] : -1;
      if (own >= 0 && own < nlocal) {{
        mapping_out[k] = static_cast<int64_t>(own);
        fold_owner_out[k] = own;
      }} else {{
        if (kHasMessagePassing) {{
          err = "Message-passing AOTI .pt2 model requires valid local ghost_owner in [0, nlocal) "
                "for ghost atom " + std::to_string(k) + " (got " + std::to_string(own) +
                "); multi-rank remote ghosts require with-comm artifacts";
          return false;
        }}
        // Non-message-passing models ignore mapping; keep unfolded force on ghost index k.
        mapping_out[k] = 0;
        fold_owner_out[k] = -1;
      }}
    }}
  }}

  nlist_out.assign(static_cast<size_t>(nlocal) * static_cast<size_t>(kNNei), -1LL);
  const double rc2 = kRcut * kRcut;
  std::vector<NbrEntry> nbrs;
  std::vector<int32_t> type_counts(static_cast<size_t>(kNTypes), 0);

  auto fill_row = [&](int32_t i, const int32_t* js, int32_t n_j) -> bool {{
    if (i < 0 || i >= nlocal) return true;
    if (n_j <= 0 || !js) return true;
    const int32_t ti = type[i];
    const double xi = coord_out[3 * i + 0];
    const double yi = coord_out[3 * i + 1];
    const double zi = coord_out[3 * i + 2];
    nbrs.clear();
    nbrs.reserve(static_cast<size_t>(n_j));
    for (int32_t idx = 0; idx < n_j; ++idx) {{
      int32_t j = js[idx];
      if (neigh_mask != 0) j &= neigh_mask;
      if (j == i || j < 0 || j >= nall) continue;
      const int32_t tj = type[j];
      if (kPairKeep[ti * kNTypes + tj] == 0) continue;
      const double dx = coord_out[3 * j + 0] - xi;
      const double dy = coord_out[3 * j + 1] - yi;
      const double dz = coord_out[3 * j + 2] - zi;
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 > 0.0 && r2 < rc2) {{
        nbrs.push_back({{r2, j, tj}});
      }}
    }}
    std::sort(nbrs.begin(), nbrs.end(), [](const NbrEntry& a, const NbrEntry& b) {{
      if (a.r2 != b.r2) return a.r2 < b.r2;
      return a.j < b.j;
    }});

    int64_t* row = nlist_out.data() + static_cast<size_t>(i) * static_cast<size_t>(kNNei);
    if (kMixedTypes) {{
      if (static_cast<int32_t>(nbrs.size()) > kNNei) {{
        err = "AOTI neighbor list overflow: atom " + std::to_string(i) + " has " +
              std::to_string(nbrs.size()) + " neighbors within rcut, exceeding nnei=" +
              std::to_string(kNNei);
        return false;
      }}
      for (size_t k = 0; k < nbrs.size(); ++k) {{
        row[k] = static_cast<int64_t>(nbrs[k].j);
      }}
    }} else {{
      std::fill(type_counts.begin(), type_counts.end(), 0);
      for (const auto& nb : nbrs) {{
        const int32_t slot = type_counts[nb.tj]++;
        if (slot >= kSel[nb.tj]) {{
          err = "AOTI neighbor list overflow: atom " + std::to_string(i) + " has >" +
                std::to_string(kSel[nb.tj]) + " neighbors of type " + std::to_string(nb.tj);
          return false;
        }}
        row[kSelOff[nb.tj] + slot] = static_cast<int64_t>(nb.j);
      }}
    }}
    return true;
  }};

  if (row_ptr != nullptr && col_idx != nullptr) {{
    for (int32_t i = 0; i < nlocal; ++i) {{
      const int32_t beg = row_ptr[i];
      const int32_t end = row_ptr[i + 1];
      if (beg < 0 || end < beg || end > n_edges) {{
        err = "Invalid CSR row_ptr bounds for atom " + std::to_string(i);
        return false;
      }}
      if (!fill_row(i, col_idx + beg, end - beg)) return false;
    }}
  }} else if (firstneigh != nullptr && numneigh != nullptr) {{
    for (int32_t ii = 0; ii < inum; ++ii) {{
      const int32_t i = ilist ? ilist[ii] : ii;
      if (i < 0 || i >= nlocal) continue;
      if (!fill_row(i, firstneigh[i], numneigh[i])) return false;
    }}
  }}

  if (kDimFparam > 0) {{
    if (!kHasDefaultFparam) {{
      err = "AOTI model requires fparam (dim_fparam=" + std::to_string(kDimFparam) +
            ") and no default_fparam is present in metadata.json";
      return false;
    }}
    fparam_out.assign(kDefaultFparam, kDefaultFparam + kDimFparam);
  }}
  if (kDimChgSpin > 0) {{
    if (kHasDefaultChgSpin) {{
      chg_spin_out.assign(kDefaultChgSpin, kDefaultChgSpin + kDimChgSpin);
    }} else if (std::isfinite(spin_multiplicity) && spin_multiplicity > 0.0) {{
      chg_spin_out.assign(static_cast<size_t>(kDimChgSpin), 0.0);
    }} else {{
      err = "AOTI model requires charge_spin (dim_chg_spin=" + std::to_string(kDimChgSpin) +
            ") and neither default_chg_spin nor a valid spin_multiplicity > 0 was provided";
      return false;
    }}
    // Only override default charge/spin when caller explicitly supplies spin_multiplicity > 0
    // (zero-initialized nlist_view_t leaves spin_multiplicity == 0.0).
    if (std::isfinite(spin_multiplicity) && spin_multiplicity > 0.0) {{
      if (kDimChgSpin >= 1 && std::isfinite(total_charge)) chg_spin_out[0] = total_charge;
      if (kDimChgSpin >= 2) chg_spin_out[1] = spin_multiplicity;
    }}
  }}
  return true;
}}

static bool read_tensor_to_doubles_cpu(
    AtenTensorHandle h,
    std::vector<double>& out,
    void* cuda_stream,
    std::string& err) {{
  auto& rt = runtime();
  AtenTensorHandle src = h;
  AtenTensorHandle cloned = nullptr;
  if (rt.is_contiguous && rt.clone_tensor) {{
    bool contig = true;
    if (rt.is_contiguous(h, &contig) != 0) {{
      err = "aoti_torch_is_contiguous failed";
      return false;
    }}
    if (!contig) {{
      if (rt.clone_tensor(h, &cloned) != 0 || !cloned) {{
        err = "aoti_torch_clone failed for non-contiguous AOTI output";
        return false;
      }}
      src = cloned;
    }}
  }}
  auto cleanup = [&]() {{
    if (cloned && rt.delete_tensor) {{
      rt.delete_tensor(cloned);
      cloned = nullptr;
    }}
  }};

  void* ptr = nullptr;
  int64_t numel = 0;
  int32_t dt = -1;
  int32_t dev_type = -1;
  if (rt.get_data_ptr(src, &ptr) != 0 || rt.get_numel(src, &numel) != 0 ||
      rt.get_dtype(src, &dt) != 0 || rt.get_device_type(src, &dev_type) != 0) {{
    cleanup();
    err = "Failed to query AOTI output tensor metadata";
    return false;
  }}
  const bool is_cuda_tensor = (dev_type == rt.dev_cuda);
  if (dev_type != rt.dev_cpu && !is_cuda_tensor) {{
    cleanup();
    err = "Unsupported AOTI output tensor device type: " + std::to_string(dev_type);
    return false;
  }}
  out.resize(static_cast<size_t>(numel));
  if (numel == 0) {{
    cleanup();
    return true;
  }}
  if (dt == rt.dt_f64) {{
    if (is_cuda_tensor) {{
      if (!rt.cuda_memcpy_async || !rt.cuda_stream_sync ||
          rt.cuda_memcpy_async(out.data(), ptr, static_cast<size_t>(numel) * sizeof(double),
                               kCudaMemcpyD2H, cuda_stream) != 0 ||
          rt.cuda_stream_sync(cuda_stream) != 0) {{
        cleanup();
        err = "cudaMemcpyAsync D2H failed for float64 AOTI output";
        return false;
      }}
    }} else {{
      std::memcpy(out.data(), ptr, static_cast<size_t>(numel) * sizeof(double));
    }}
    cleanup();
    return true;
  }}
  if (dt == rt.dt_f32) {{
    std::vector<float> tmp(static_cast<size_t>(numel));
    if (is_cuda_tensor) {{
      if (!rt.cuda_memcpy_async || !rt.cuda_stream_sync ||
          rt.cuda_memcpy_async(tmp.data(), ptr, static_cast<size_t>(numel) * sizeof(float),
                               kCudaMemcpyD2H, cuda_stream) != 0 ||
          rt.cuda_stream_sync(cuda_stream) != 0) {{
        cleanup();
        err = "cudaMemcpyAsync D2H failed for float32 AOTI output";
        return false;
      }}
    }} else {{
      std::memcpy(tmp.data(), ptr, static_cast<size_t>(numel) * sizeof(float));
    }}
    for (int64_t i = 0; i < numel; ++i) {{
      out[static_cast<size_t>(i)] = static_cast<double>(tmp[static_cast<size_t>(i)]);
    }}
    cleanup();
    return true;
  }}
  cleanup();
  err = "Unsupported AOTI output tensor dtype code: " + std::to_string(dt);
  return false;
}}

static bool create_input_tensor(
    void* host_ptr,
    int64_t ndim,
    const int64_t* sizes,
    int32_t dtype,
    size_t elem_bytes,
    bool on_cuda,
    int32_t cuda_dev_idx,
    void* cuda_stream,
    AtenTensorHandle* out_h,
    std::string& err) {{
  auto& rt = runtime();
  *out_h = nullptr;
  int64_t strides[4] = {{1, 1, 1, 1}};
  int64_t numel = 1;
  for (int64_t d = ndim - 1; d >= 0; --d) {{
    strides[d] = numel;
    numel *= sizes[d];
  }}
  if (!on_cuda) {{
    if (rt.create_from_blob(host_ptr, ndim, sizes, strides, 0, dtype, rt.dev_cpu, 0, out_h) != 0) {{
      *out_h = nullptr;
      err = "aoti_torch_create_tensor_from_blob failed";
      return false;
    }}
    return true;
  }}
  if (rt.empty_strided(ndim, sizes, strides, dtype, rt.dev_cuda, cuda_dev_idx, out_h) != 0) {{
    *out_h = nullptr;
    err = "aoti_torch_empty_strided (CUDA) failed";
    return false;
  }}
  void* dev_ptr = nullptr;
  if (rt.get_data_ptr(*out_h, &dev_ptr) != 0) {{
    rt.delete_tensor(*out_h);
    *out_h = nullptr;
    err = "aoti_torch_get_data_ptr (CUDA) failed";
    return false;
  }}
  if (numel > 0) {{
    if (rt.cuda_memcpy_async(dev_ptr, host_ptr, static_cast<size_t>(numel) * elem_bytes,
                             kCudaMemcpyH2D, cuda_stream) != 0) {{
      rt.delete_tensor(*out_h);
      *out_h = nullptr;
      err = "cudaMemcpyAsync H2D failed for AOTI input";
      return false;
    }}
  }}
  return true;
}}

static bool run_aoti_core(
    gqc_mlip_cuda_context_t* ctx,
    int32_t nlocal,
    int32_t nall,
    std::vector<double>& coord_h,
    std::vector<int64_t>& atype_h,
    std::vector<int64_t>& nlist_h,
    std::vector<int64_t>& mapping_h,
    const std::vector<int32_t>& fold_owner_h,
    std::vector<double>& fparam_h,
    std::vector<double>& chg_spin_h,
    void* cuda_stream,
    std::vector<double>& f_all_out,
    bool& has_unfolded_ghosts,
    std::vector<double>& e_atom_out,
    double& etotal_out,
    double virial6_out[6],
    bool need_e_atom,
    bool need_e,
    bool need_v,
    std::string& err) {{
  auto& rt = runtime();
  GradModeOffGuard no_grad;
  CudaDeviceAndStreamGuard cuda_guard(ctx->cuda_dev_idx, cuda_stream);

  ScopedTensorList in_handles;
  in_handles.handles.reserve(static_cast<size_t>(kExpectedInputs));

  auto push_in = [&](void* ptr, int64_t ndim, const int64_t* sz, int32_t dt, size_t eb) -> bool {{
    AtenTensorHandle h = nullptr;
    if (!create_input_tensor(ptr, ndim, sz, dt, eb, kIsCuda, ctx->cuda_dev_idx, cuda_stream, &h, err)) {{
      return false;
    }}
    in_handles.handles.push_back(h);
    return true;
  }};

  const int64_t coord_sz[3] = {{1, static_cast<int64_t>(nall), 3}};
  const int64_t atype_sz[2] = {{1, static_cast<int64_t>(nall)}};
  const int64_t nlist_sz[3] = {{1, static_cast<int64_t>(nlocal), static_cast<int64_t>(kNNei)}};
  const int64_t map_sz[2] = {{1, static_cast<int64_t>(nall)}};

  if (!push_in(coord_h.data(), 3, coord_sz, rt.dt_f64, sizeof(double))) return false;
  if (!push_in(atype_h.data(), 2, atype_sz, rt.dt_i64, sizeof(int64_t))) return false;
  if (!push_in(nlist_h.data(), 3, nlist_sz, rt.dt_i64, sizeof(int64_t))) return false;
  if (!push_in(mapping_h.data(), 2, map_sz, rt.dt_i64, sizeof(int64_t))) return false;

  if (kDimFparam > 0) {{
    const int64_t fp_sz[2] = {{1, static_cast<int64_t>(kDimFparam)}};
    if (!push_in(fparam_h.data(), 2, fp_sz, rt.dt_f64, sizeof(double))) return false;
  }}
  if (kDimChgSpin > 0) {{
    const int64_t cs_sz[2] = {{1, static_cast<int64_t>(kDimChgSpin)}};
    if (!push_in(chg_spin_h.data(), 2, cs_sz, rt.dt_f64, sizeof(double))) return false;
  }}

  ScopedTensorList out_handles(static_cast<size_t>(kExpectedOutputs));
  // PyTorch's AOTInductorModelContainerRun steals input handles and zeroes each stolen slot;
  // only release all on rc == 0 so any un-stolen non-null handles are freed if Run fails early.
  const AOTIRuntimeError rc = ctx->container_run(
      ctx->container,
      in_handles.handles.data(),
      in_handles.handles.size(),
      out_handles.handles.data(),
      out_handles.handles.size(),
      kIsCuda ? cuda_stream : nullptr,
      nullptr);
  if (rc != 0) {{
    err = "AOTInductorModelContainerRun failed with error code " + std::to_string(rc);
    return false;
  }}
  in_handles.release_all();

  std::vector<double> buf;
  if (need_e) {{
    if (kIdxEnergyRedu >= 0) {{
      if (!read_tensor_to_doubles_cpu(out_handles.handles[kIdxEnergyRedu], buf, cuda_stream, err))
        return false;
      if (buf.size() < 1) {{
        err = "AOTI energy_redu output is empty";
        return false;
      }}
      etotal_out = buf[0];
    }} else if (kIdxEnergy >= 0) {{
      if (!read_tensor_to_doubles_cpu(out_handles.handles[kIdxEnergy], buf, cuda_stream, err))
        return false;
      if (static_cast<int32_t>(buf.size()) < nlocal) {{
        err = "AOTI energy output numel mismatch";
        return false;
      }}
      double s = 0.0;
      for (int32_t i = 0; i < nlocal; ++i) s += buf[static_cast<size_t>(i)];
      etotal_out = s;
    }}
  }}
  if (need_e_atom && kIdxEnergy >= 0) {{
    if (!read_tensor_to_doubles_cpu(out_handles.handles[kIdxEnergy], buf, cuda_stream, err))
      return false;
    if (static_cast<int32_t>(buf.size()) != nlocal) {{
      err = "AOTI atomic energy output numel (" + std::to_string(buf.size()) +
            ") != nlocal (" + std::to_string(nlocal) + ")";
      return false;
    }}
    e_atom_out = buf;
  }}
  has_unfolded_ghosts = false;
  if (kIdxForce >= 0) {{
    if (!read_tensor_to_doubles_cpu(out_handles.handles[kIdxForce], buf, cuda_stream, err))
      return false;
    const size_t expected_all = static_cast<size_t>(nall) * 3;
    const size_t expected_loc = static_cast<size_t>(nlocal) * 3;
    if (buf.size() != expected_all && buf.size() != expected_loc) {{
      err = "AOTI force output numel (" + std::to_string(buf.size()) +
            ") does not match nall*3 (" + std::to_string(expected_all) +
            ") or nlocal*3 (" + std::to_string(expected_loc) + ")";
      return false;
    }}
    f_all_out.assign(expected_all, 0.0);
    const int32_t nf_atoms = static_cast<int32_t>(buf.size() / 3);
    for (int32_t k = 0; k < nf_atoms; ++k) {{
      const int32_t own = fold_owner_h[static_cast<size_t>(k)];
      if (own >= 0 && own < nlocal) {{
        f_all_out[3 * own + 0] += buf[3 * k + 0];
        f_all_out[3 * own + 1] += buf[3 * k + 1];
        f_all_out[3 * own + 2] += buf[3 * k + 2];
      }} else {{
        // Remote ghost (e.g. spatial DD with d_map_array[tag] == -1): keep force on ghost slot k
        // so the caller's reverse halo communication can scatter it back to the owning rank.
        f_all_out[3 * k + 0] += buf[3 * k + 0];
        f_all_out[3 * k + 1] += buf[3 * k + 1];
        f_all_out[3 * k + 2] += buf[3 * k + 2];
        if (k >= nlocal) has_unfolded_ghosts = true;
      }}
    }}
  }}
  if (need_v && kIdxVirial >= 0) {{
    if (!read_tensor_to_doubles_cpu(out_handles.handles[kIdxVirial], buf, cuda_stream, err))
      return false;
    if (buf.size() < 9) {{
      err = "AOTI virial output numel (" + std::to_string(buf.size()) + ") < 9";
      return false;
    }}
    // 3x3 row-major virial -> 6-component symmetric Voigt [xx, yy, zz, xy, xz, yz].
    virial6_out[0] = buf[0];
    virial6_out[1] = buf[4];
    virial6_out[2] = buf[8];
    virial6_out[3] = 0.5 * (buf[1] + buf[3]);
    virial6_out[4] = 0.5 * (buf[2] + buf[6]);
    virial6_out[5] = 0.5 * (buf[5] + buf[7]);
  }}
  if (kIsCuda && rt.cuda_stream_sync && rt.cuda_stream_sync(cuda_stream) != 0) {{
    err = "cudaStreamSynchronize failed after AOTI execution";
    return false;
  }}
  return true;
}}

}}  // namespace

extern "C" {{

const gqc_mlip_cuda_info_t* gqc_mlip_cuda_get_info(void) {{
  static gqc_mlip_cuda_info_t info = {{
      GQC_MLIP_CUDA_ABI_VERSION,
      (kIsCuda ? (GQC_MLIP_CUDA_CAP_DEVICE_EVAL | GQC_MLIP_CUDA_CAP_HOST_EVAL)
               : (GQC_MLIP_CUDA_CAP_HOST_EVAL | GQC_MLIP_CUDA_CAP_NATIVE_CPU)) |
          ((kIdxVirial >= 0) ? GQC_MLIP_CUDA_CAP_VIRIAL : 0u) |
          ((kIdxEnergy >= 0) ? GQC_MLIP_CUDA_CAP_ATOM_ENERGY : 0u) |
          ((kDimChgSpin > 0) ? GQC_MLIP_CUDA_CAP_CHARGE_SPIN : 0u),
      kRcut,
      kNTypes,
      kTypeNames,
      kModelId,
      "deepmd-aoti",
      "aoti",
      0u,
      "",
  }};
  return &info;
}}

int32_t gqc_mlip_cuda_create(const char* /*weights_path*/, gqc_mlip_cuda_handle_t* out_handle) {{
  if (!out_handle) {{
    set_error("out_handle is null");
    return 1;
  }}
  *out_handle = nullptr;

  auto& rt = runtime();
  if (!rt.ensure_loaded()) {{
    set_error(rt.load_error);
    return 2;
  }}

  auto* ctx = new gqc_mlip_cuda_context_t();
  ctx->wrapper_dl = dlopen(kWrapperSoPath, RTLD_NOW | RTLD_LOCAL);
  if (!ctx->wrapper_dl) {{
    const char* derr = dlerror();
    set_error(std::string("Failed to dlopen AOTI wrapper library '") + kWrapperSoPath +
              "': " + (derr ? derr : "unknown error"));
    delete ctx;
    return 3;
  }}

  auto create_dev = reinterpret_cast<fn_container_create_dev>(
      dlsym(ctx->wrapper_dl, "AOTInductorModelContainerCreateWithDevice"));
  ctx->container_delete = reinterpret_cast<fn_container_delete>(
      dlsym(ctx->wrapper_dl, "AOTInductorModelContainerDelete"));
  ctx->container_run = reinterpret_cast<fn_container_run>(
      dlsym(ctx->wrapper_dl, "AOTInductorModelContainerRunSingleThreaded"));
  if (!ctx->container_run) {{
    ctx->container_run = reinterpret_cast<fn_container_run>(
        dlsym(ctx->wrapper_dl, "AOTInductorModelContainerRun"));
  }}
  auto get_nin = reinterpret_cast<fn_container_get_size>(
      dlsym(ctx->wrapper_dl, "AOTInductorModelContainerGetNumInputs"));
  auto get_nout = reinterpret_cast<fn_container_get_size>(
      dlsym(ctx->wrapper_dl, "AOTInductorModelContainerGetNumOutputs"));

  if (!create_dev || !ctx->container_delete || !ctx->container_run) {{
    set_error("AOTI wrapper .so is missing required AOTInductorModelContainer* symbols");
    dlclose(ctx->wrapper_dl);
    delete ctx;
    return 4;
  }}

  std::string dev_str = "cpu";
  if (kIsCuda) {{
    int dev_id = 0;
    if (rt.cuda_get_device(&dev_id) == 0 && dev_id >= 0) ctx->cuda_dev_idx = dev_id;
    dev_str = "cuda:" + std::to_string(ctx->cuda_dev_idx);
  }}
  const char* cubin_arg = (kIsCuda && kCubinDir[0] != '\\0') ? kCubinDir : nullptr;
  const AOTIRuntimeError crc = create_dev(&ctx->container, 1, dev_str.c_str(), cubin_arg);
  if (crc != 0 || !ctx->container) {{
    set_error("AOTInductorModelContainerCreateWithDevice('" + dev_str +
              "') failed with code " + std::to_string(crc));
    delete ctx;
    return 5;
  }}

  if (get_nin && get_nout) {{
    size_t nin = 0, nout = 0;
    get_nin(ctx->container, &nin);
    get_nout(ctx->container, &nout);
    if (static_cast<int32_t>(nin) != kExpectedInputs ||
        static_cast<int32_t>(nout) != kExpectedOutputs) {{
      set_error("AOTI container I/O arity mismatch: got (" + std::to_string(nin) + ", " +
                std::to_string(nout) + "), expected (" + std::to_string(kExpectedInputs) + ", " +
                std::to_string(kExpectedOutputs) + ")");
      ctx->container_delete(ctx->container);
      delete ctx;
      return 6;
    }}
  }}

  *out_handle = ctx;
  return 0;
}}

void gqc_mlip_cuda_destroy(gqc_mlip_cuda_handle_t handle) {{
  if (!handle) return;
  if (handle->container && handle->container_delete) {{
    handle->container_delete(handle->container);
    handle->container = nullptr;
  }}
  // Intentionally keep wrapper_dl resident after container initialization so
  // libtorch global static hooks cannot dangle on unload.
  delete handle;
}}

int32_t gqc_mlip_cuda_eval_host(
    gqc_mlip_cuda_handle_t handle,
    const gqc_mlip_cuda_host_view_t* view,
    double* h_f,
    double* h_e_atom,
    double* h_etotal,
    double* h_virial6) {{
  if (!handle || !view) {{
    set_error("Null handle or view in gqc_mlip_cuda_eval_host");
    return 1;
  }}
  std::lock_guard<std::mutex> lk(handle->eval_mu);
  if (view->nlocal <= 0) {{
    if (h_etotal) *h_etotal = 0.0;
    if (h_virial6) std::memset(h_virial6, 0, 6 * sizeof(double));
    return 0;
  }}

  std::vector<double> coord_h, fparam_h, chg_spin_h;
  std::vector<int64_t> atype_h, nlist_h, mapping_h;
  std::vector<int32_t> fold_owner_h;
  std::string err;
  if (!build_dense_inputs_host(
          view->nlocal, view->nall, view->x, view->type, view->ghost_owner,
          nullptr, nullptr, 0, view->ilist, view->numneigh, view->firstneigh, view->inum,
          view->neigh_mask, view->coord_to_angstrom, view->total_charge,
          view->spin_multiplicity, coord_h, atype_h, nlist_h, mapping_h, fold_owner_h,
          fparam_h, chg_spin_h, err)) {{
    set_error(err);
    return 2;
  }}

  std::vector<double> f_all, e_atom;
  bool has_unfolded_ghosts = false;
  double etot = 0.0;
  double vir6[6] = {{}};
  if (!run_aoti_core(
          handle, view->nlocal, view->nall, coord_h, atype_h, nlist_h, mapping_h,
          fold_owner_h, fparam_h, chg_spin_h, nullptr, f_all, has_unfolded_ghosts,
          e_atom, etot, vir6, h_e_atom != nullptr,
          h_etotal != nullptr && view->compute_energy != 0,
          h_virial6 != nullptr && view->compute_virial != 0, err)) {{
    set_error(err);
    return 3;
  }}

  const double e_scale = norm_scale(view->energy_from_ev);
  const double f_scale = norm_scale(view->force_from_ev_ang);
  const double v_scale = norm_scale(view->virial_from_ev);

  if (h_etotal && view->compute_energy != 0) *h_etotal = etot * e_scale;
  if (h_e_atom && !e_atom.empty()) {{
    for (int32_t i = 0; i < view->nlocal; ++i) {{
      h_e_atom[i] = e_atom[static_cast<size_t>(i)] * e_scale;
    }}
  }}
  if (h_f && !f_all.empty()) {{
    const int32_t nf_copy = has_unfolded_ghosts ? view->nall : view->nlocal;
    for (int32_t i = 0; i < nf_copy * 3; ++i) {{
      h_f[i] += f_all[static_cast<size_t>(i)] * f_scale;
    }}
  }}
  if (h_virial6 && view->compute_virial != 0) {{
    for (int c = 0; c < 6; ++c) h_virial6[c] = vir6[c] * v_scale;
  }}
  return 0;
}}

int32_t gqc_mlip_cuda_eval_device(
    gqc_mlip_cuda_handle_t handle,
    const gqc_mlip_cuda_nlist_view_t* view,
    double* d_f,
    double* d_e_atom,
    double* h_etotal,
    double* h_virial6,
    void* cuda_stream) {{
  if (!handle || !view) {{
    set_error("Null handle or view in gqc_mlip_cuda_eval_device");
    return 1;
  }}
  if (!kIsCuda) {{
    set_error(
        "This AOTInductor (.pt2) model was compiled for CPU (AOTI_DEVICE_KEY='cpu') and "
        "cannot run inside device='cuda' Simulation. Use Simulation(..., device='cpu') "
        "or re-freeze/compile for CUDA.");
    return 2;
  }}
  std::lock_guard<std::mutex> lk(handle->eval_mu);
  if (view->nlocal <= 0) {{
    if (h_etotal) *h_etotal = 0.0;
    if (h_virial6) std::memset(h_virial6, 0, 6 * sizeof(double));
    return 0;
  }}
  if (view->nall < view->nlocal || !view->d_x || !view->d_type) {{
    set_error("Invalid nall or null d_x/d_type pointer in gqc_mlip_cuda_eval_device");
    return 3;
  }}
  if (view->neigh_layout != GQC_MLIP_NLIST_LAYOUT_CSR || !view->d_row_ptr || !view->d_neighbors) {{
    set_error("CUDA AOTI adapter requires CSR device neighbor list");
    return 3;
  }}

  auto& rt = runtime();
  const int32_t nlocal = view->nlocal;
  const int32_t nall = view->nall;
  std::vector<double> h_x(static_cast<size_t>(nall) * 3);
  if (view->x_is_f32) {{
    std::vector<float> h_xf(static_cast<size_t>(nall) * 3);
    if (rt.cuda_memcpy_async(h_xf.data(), view->d_x, h_xf.size() * sizeof(float),
                             kCudaMemcpyD2H, cuda_stream) != 0 ||
        rt.cuda_stream_sync(cuda_stream) != 0) {{
      set_error("cudaMemcpyAsync D2H failed for d_x (f32)");
      return 4;
    }}
    for (size_t k = 0; k < h_xf.size(); ++k) h_x[k] = static_cast<double>(h_xf[k]);
  }} else {{
    if (rt.cuda_memcpy_async(h_x.data(), view->d_x, h_x.size() * sizeof(double),
                             kCudaMemcpyD2H, cuda_stream) != 0) {{
      set_error("cudaMemcpyAsync D2H failed for d_x");
      return 4;
    }}
  }}

  std::vector<int32_t> h_type(static_cast<size_t>(nall));
  std::vector<int32_t> h_row_ptr(static_cast<size_t>(nlocal) + 1);
  if (rt.cuda_memcpy_async(h_type.data(), view->d_type, h_type.size() * sizeof(int32_t),
                           kCudaMemcpyD2H, cuda_stream) != 0 ||
      rt.cuda_memcpy_async(h_row_ptr.data(), view->d_row_ptr, h_row_ptr.size() * sizeof(int32_t),
                           kCudaMemcpyD2H, cuda_stream) != 0 ||
      rt.cuda_stream_sync(cuda_stream) != 0) {{
    set_error("cudaMemcpyAsync D2H failed for d_type/d_row_ptr");
    return 4;
  }}

  if (view->d_type_remap && view->type_remap_len > 0) {{
    std::vector<int32_t> h_remap(static_cast<size_t>(view->type_remap_len));
    if (rt.cuda_memcpy_async(h_remap.data(), view->d_type_remap,
                             h_remap.size() * sizeof(int32_t), kCudaMemcpyD2H, cuda_stream) != 0 ||
        rt.cuda_stream_sync(cuda_stream) != 0) {{
      set_error("cudaMemcpyAsync D2H failed for d_type_remap");
      return 4;
    }}
    for (int32_t& t : h_type) {{
      t = (t >= 0 && t < view->type_remap_len) ? h_remap[static_cast<size_t>(t)] : -1;
    }}
  }}

  const int32_t n_edges = h_row_ptr[static_cast<size_t>(nlocal)];
  if (n_edges < 0) {{
    set_error("Negative CSR edge count in d_row_ptr");
    return 4;
  }}
  std::vector<int32_t> h_col_idx(static_cast<size_t>(n_edges));
  if (n_edges > 0) {{
    if (rt.cuda_memcpy_async(h_col_idx.data(), view->d_neighbors,
                             static_cast<size_t>(n_edges) * sizeof(int32_t),
                             kCudaMemcpyD2H, cuda_stream) != 0) {{
      set_error("cudaMemcpyAsync D2H failed for d_neighbors");
      return 4;
    }}
  }}

  // Resolve ghost_owner via d_map_array[d_tag[k]]; default unknown ghosts to -1 (never 0!).
  std::vector<int32_t> h_owner(static_cast<size_t>(nall), -1);
  for (int32_t i = 0; i < nlocal; ++i) h_owner[static_cast<size_t>(i)] = i;
  if (nall > nlocal && view->d_tag && view->d_map_array && view->map_tag_max > 0) {{
    std::vector<int32_t> h_map(static_cast<size_t>(view->map_tag_max) + 1);
    if (rt.cuda_memcpy_async(h_map.data(), view->d_map_array, h_map.size() * sizeof(int32_t),
                             kCudaMemcpyD2H, cuda_stream) != 0) {{
      set_error("cudaMemcpyAsync D2H failed for d_map_array");
      return 4;
    }}
    if (view->tag_size == 8) {{
      std::vector<int64_t> h_tag64(static_cast<size_t>(nall));
      if (rt.cuda_memcpy_async(h_tag64.data(), view->d_tag, h_tag64.size() * sizeof(int64_t),
                               kCudaMemcpyD2H, cuda_stream) != 0 ||
          rt.cuda_stream_sync(cuda_stream) != 0) {{
        set_error("cudaMemcpyAsync D2H failed for d_tag (i64)");
        return 4;
      }}
      for (int32_t k = nlocal; k < nall; ++k) {{
        const int64_t tg = h_tag64[static_cast<size_t>(k)];
        h_owner[static_cast<size_t>(k)] =
            (tg >= 0 && tg <= view->map_tag_max) ? h_map[static_cast<size_t>(tg)] : -1;
      }}
    }} else {{
      std::vector<int32_t> h_tag32(static_cast<size_t>(nall));
      if (rt.cuda_memcpy_async(h_tag32.data(), view->d_tag, h_tag32.size() * sizeof(int32_t),
                               kCudaMemcpyD2H, cuda_stream) != 0 ||
          rt.cuda_stream_sync(cuda_stream) != 0) {{
        set_error("cudaMemcpyAsync D2H failed for d_tag (i32)");
        return 4;
      }}
      for (int32_t k = nlocal; k < nall; ++k) {{
        const int32_t tg = h_tag32[static_cast<size_t>(k)];
        h_owner[static_cast<size_t>(k)] =
            (tg >= 0 && tg <= view->map_tag_max) ? h_map[static_cast<size_t>(tg)] : -1;
      }}
    }}
  }} else if (rt.cuda_stream_sync(cuda_stream) != 0) {{
    set_error("cudaStreamSynchronize failed after D2H neighbor copy");
    return 4;
  }}

  std::vector<double> coord_h, fparam_h, chg_spin_h;
  std::vector<int64_t> atype_h, nlist_h, mapping_h;
  std::vector<int32_t> fold_owner_h;
  std::string err;
  if (!build_dense_inputs_host(
          nlocal, nall, h_x.data(), h_type.data(), h_owner.data(),
          h_row_ptr.data(), h_col_idx.data(), n_edges, nullptr, nullptr, nullptr, nlocal,
          view->neigh_mask, view->coord_to_angstrom, view->total_charge,
          view->spin_multiplicity, coord_h, atype_h, nlist_h, mapping_h, fold_owner_h,
          fparam_h, chg_spin_h, err)) {{
    set_error(err);
    return 5;
  }}

  std::vector<double> f_all, e_atom;
  bool has_unfolded_ghosts = false;
  double etot = 0.0;
  double vir6[6] = {{}};
  if (!run_aoti_core(
          handle, nlocal, nall, coord_h, atype_h, nlist_h, mapping_h,
          fold_owner_h, fparam_h, chg_spin_h, cuda_stream, f_all, has_unfolded_ghosts,
          e_atom, etot, vir6, d_e_atom != nullptr,
          h_etotal != nullptr && view->compute_energy != 0,
          h_virial6 != nullptr && view->compute_virial != 0, err)) {{
    set_error(err);
    return 6;
  }}

  const double e_scale = norm_scale(view->energy_from_ev);
  const double f_scale = norm_scale(view->force_from_ev_ang);
  const double v_scale = norm_scale(view->virial_from_ev);

  if (h_etotal && view->compute_energy != 0) *h_etotal = etot * e_scale;
  if (h_virial6 && view->compute_virial != 0) {{
    for (int c = 0; c < 6; ++c) h_virial6[c] = vir6[c] * v_scale;
  }}
  if (d_f && !f_all.empty()) {{
    const size_t nf_copy = static_cast<size_t>(has_unfolded_ghosts ? nall : nlocal) * 3;
    std::vector<double> h_f_acc(nf_copy);
    if (rt.cuda_memcpy_async(h_f_acc.data(), d_f, nf_copy * sizeof(double),
                             kCudaMemcpyD2H, cuda_stream) != 0 ||
        rt.cuda_stream_sync(cuda_stream) != 0) {{
      set_error("cudaMemcpyAsync D2H failed for d_f accumulation");
      return 7;
    }}
    for (size_t k = 0; k < nf_copy; ++k) {{
      h_f_acc[k] += f_all[k] * f_scale;
    }}
    if (rt.cuda_memcpy_async(d_f, h_f_acc.data(), nf_copy * sizeof(double),
                             kCudaMemcpyH2D, cuda_stream) != 0 ||
        rt.cuda_stream_sync(cuda_stream) != 0) {{
      set_error("cudaMemcpyAsync H2D failed for d_f");
      return 7;
    }}
  }}
  if (d_e_atom && !e_atom.empty()) {{
    for (double& v : e_atom) v *= e_scale;
    if (rt.cuda_memcpy_async(d_e_atom, e_atom.data(), e_atom.size() * sizeof(double),
                             kCudaMemcpyH2D, cuda_stream) != 0 ||
        rt.cuda_stream_sync(cuda_stream) != 0) {{
      set_error("cudaMemcpyAsync H2D failed for d_e_atom");
      return 7;
    }}
  }}
  return 0;
}}

const char* gqc_mlip_cuda_last_error(gqc_mlip_cuda_handle_t /*handle*/) {{
  return g_last_error.c_str();
}}

}}  // extern "C"
"""


def build_aoti_pt2_bundle(
    pt2_path: str | Path,
    *,
    target: str | None = None,
    species: tuple[str, ...] | None = None,
    cache_dir: str | Path | None = None,
    libtorch_dir: str | Path | None = None,
    skin: float = 1.0,
    include_topology: bool = True,
    force_recompile: bool = False,
) -> PotentialBundle:
    """Build (or reuse cached) zero-link-dep C++17 AOTI adapter ``.so`` for a ``.pt2`` archive."""
    p = Path(pt2_path).resolve()
    info = inspect_pt2_file(p)
    if not info.has_aoti:
        raise ValueError(
            f"Archive {p} (kind={info.kind!r}) does not contain a compiled AOTInductor "
            "`data/aotinductor/model/*.wrapper.so` payload."
        )

    dev_key = _normalize_aoti_device_key(info.aoti_device_key, p)
    raw_target = (
        target if target is not None else (os.environ.get("GMD_COMPILE_TARGET") or None)
    )
    if raw_target is not None:
        req = str(raw_target).strip().lower()
        if req not in ("auto", "cpu", "cuda", "both", "universal"):
            raise ValueError(
                f"Unsupported compilation target {raw_target!r} for AOTI .pt2; "
                "expected 'auto', 'cpu', or 'cuda'."
            )
        if req in ("both", "universal"):
            raise ValueError(
                f"Pure AOTInductor archive {p} is precompiled for a single device "
                f"(AOTI_DEVICE_KEY={dev_key!r}) and cannot produce a universal target={raw_target!r} bundle. "
                f"Pass target={dev_key!r} or target='auto'."
            )
        if req == "cpu" and dev_key == "cuda":
            raise ValueError(
                f"Pure AOTInductor archive {p} was compiled for CUDA "
                f"(AOTI_DEVICE_KEY={dev_key!r}), which cannot run with target='cpu'. "
                "Pass target='cuda'/'auto' or re-freeze the .pt2 model on CPU."
            )
        if req == "cuda" and dev_key == "cpu":
            raise ValueError(
                f"Pure AOTInductor archive {p} was compiled for CPU "
                f"(AOTI_DEVICE_KEY={dev_key!r}), which cannot run with target='cuda'. "
                "Pass target='cpu'/'auto' (and Simulation(..., device='cpu')) or "
                "re-freeze the .pt2 model on CUDA."
            )

    resolved_libtorch = _find_libtorch_dir(libtorch_dir)
    st = p.stat()
    key_payload = json.dumps(
        {
            "schema": _AOTI_ADAPTER_SCHEMA_VERSION,
            "path": str(p),
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "device_key": dev_key,
            "libtorch_dir": str(resolved_libtorch) if resolved_libtorch else "",
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:16]
    root = Path(
        cache_dir
        or os.environ.get("GMD_CACHE_DIR")
        or (Path.home() / ".cache" / "generativemd")
    )
    out_dir = root / f"aoti_{dev_key}_{digest}"
    model_id = f"gmd_aoti_{digest}"
    cached_so = out_dir / f"{model_id}.so"

    if not force_recompile and cached_so.is_file():
        if species is not None and info.deepmd_metadata_entry is not None:
            with zipfile.ZipFile(p, "r") as zf:
                cached_meta = json.loads(
                    zf.read(info.deepmd_metadata_entry).decode("utf-8")
                )
            cached_tmap = tuple(str(t) for t in (cached_meta.get("type_map") or ()))
            if tuple(species) != cached_tmap:
                raise ValueError(
                    f"Pure AOTI archive {p} has fixed type_map={cached_tmap}; "
                    f"got incompatible species={tuple(species)}."
                )
        return PotentialBundle(
            so_paths=(cached_so.resolve(),),
            weights_paths=(None,),
            include_topology=include_topology,
            skin_ang=float(skin),
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    wrapper_so, cubin_dir, meta = _extract_aoti_payload(p, info, out_dir / "payload")

    lower_kind = str(meta.get("lower_input_kind", "dense")).strip().lower()
    if lower_kind not in ("", "dense"):
        raise NotImplementedError(
            f"Pure AOTI adapter currently supports dense-nlist .pt2 models "
            f"(got lower_input_kind={lower_kind!r} in {p}). "
            + (
                "This archive embeds `extra/model.json`; pass `backend='compiler'` "
                "with `deepmd-kit` installed to compile it natively."
                if info.has_deepmd_dpmodel
                else "Re-export with dense lower or `torch.export.save`."
            )
        )
    if meta.get("topologies"):
        raise NotImplementedError(
            f"Pure AOTI adapter does not yet support long-range topology models "
            f"(topologies={meta['topologies']!r}) in {p}."
        )
    if meta.get("is_spin", False):
        raise NotImplementedError(
            f"Pure AOTI adapter does not yet support magnetic spin models (is_spin=True) in {p}."
        )

    type_map = [str(t) for t in (meta.get("type_map") or ())]
    if not type_map:
        raise ValueError(f"Pure AOTI archive {p} has empty 'type_map' in metadata.json")
    if species is not None and tuple(species) != tuple(type_map):
        raise ValueError(
            f"Pure AOTI archive {p} has fixed type_map={tuple(type_map)}; "
            f"got incompatible species={tuple(species)}."
        )

    rcut = float(meta.get("rcut", 0.0))
    if not (rcut > 0.0):
        raise ValueError(
            f"Pure AOTI archive {p} has invalid rcut={rcut!r} in metadata.json"
        )

    sel = [int(s) for s in (meta.get("sel") or ())]
    if not sel or any(s < 0 for s in sel):
        raise ValueError(
            f"Pure AOTI archive {p} has invalid sel={sel!r} in metadata.json"
        )
    mixed_types = bool(meta.get("mixed_types", len(sel) == 1 and len(type_map) > 1))
    if not mixed_types and len(sel) < len(type_map):
        raise ValueError(
            f"Pure AOTI archive {p} has len(sel)={len(sel)} < len(type_map)={len(type_map)} "
            "for non-mixed-type model"
        )
    nnei = int(meta.get("nnei") or sum(sel))
    if nnei <= 0 or nnei < sum(sel):
        raise ValueError(
            f"Pure AOTI archive {p} has invalid nnei={nnei} for sel={sel} (sum={sum(sel)})"
        )

    dim_aparam = int(meta.get("dim_aparam", 0) or 0)
    if dim_aparam > 0:
        raise NotImplementedError(
            f"Pure AOTI adapter does not yet support atomic parameters (dim_aparam={dim_aparam}) in {p}."
        )

    dim_fparam = int(meta.get("dim_fparam", 0) or 0)
    default_fparam = [float(v) for v in (meta.get("default_fparam") or ())]
    if default_fparam and len(default_fparam) != dim_fparam:
        raise ValueError(
            f"Pure AOTI archive {p} has len(default_fparam)={len(default_fparam)} != dim_fparam={dim_fparam}"
        )

    dim_chg_spin = int(meta.get("dim_chg_spin", 0) or 0)
    default_chg_spin = [float(v) for v in (meta.get("default_chg_spin") or ())]
    if default_chg_spin and len(default_chg_spin) != dim_chg_spin:
        raise ValueError(
            f"Pure AOTI archive {p} has len(default_chg_spin)={len(default_chg_spin)} != dim_chg_spin={dim_chg_spin}"
        )

    pair_exclude = [
        (int(pair[0]), int(pair[1])) for pair in (meta.get("pair_exclude_types") or ())
    ]
    output_keys = [str(k) for k in (meta.get("output_keys") or ())]
    if not output_keys:
        raise ValueError(
            f"Pure AOTI archive {p} has empty 'output_keys' in metadata.json"
        )
    if "energy_derv_r" not in output_keys:
        raise ValueError(
            f"Pure AOTI archive {p} is missing required force output 'energy_derv_r' in output_keys={output_keys!r}"
        )
    if "energy_redu" not in output_keys and "energy" not in output_keys:
        raise ValueError(
            f"Pure AOTI archive {p} is missing required energy output ('energy_redu' or 'energy') "
            f"in output_keys={output_keys!r}"
        )

    has_message_passing = bool(meta.get("has_message_passing", False))

    cpp_src = _emit_aoti_adapter_cpp(
        model_id=model_id,
        wrapper_so=wrapper_so,
        cubin_dir=cubin_dir,
        libtorch_dir=resolved_libtorch,
        device_key=dev_key,
        rcut=rcut,
        type_map=type_map,
        sel=sel,
        nnei=nnei,
        mixed_types=mixed_types,
        has_message_passing=has_message_passing,
        dim_fparam=dim_fparam,
        default_fparam=default_fparam,
        dim_chg_spin=dim_chg_spin,
        default_chg_spin=default_chg_spin,
        pair_exclude_types=pair_exclude,
        output_keys=output_keys,
    )
    cpp_path = out_dir / f"{model_id}.cpp"
    _atomic_write_bytes(cpp_path, cpp_src.encode("utf-8"))

    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError(
            "Compiling the lightweight AOTInductor (.pt2) adapter requires a C++17 "
            "compiler (`g++` or `clang++`) on PATH."
        )
    ccache_bin = shutil.which("ccache")
    tmp_so = out_dir / f".{model_id}.{os.getpid()}.{uuid.uuid4().hex[:8]}.so"
    cmd: list[str] = []
    if ccache_bin:
        cmd.append(ccache_bin)
    cmd.extend(
        [
            cxx,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(cpp_path),
            "-o",
            str(tmp_so),
            "-ldl",
        ]
    )
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile Pure AOTI adapter for {p}:\n"
                f"Command: {' '.join(cmd)}\n{proc.stderr}"
            )
        os.replace(tmp_so, cached_so)
    except BaseException:
        tmp_so.unlink(missing_ok=True)
        raise

    return PotentialBundle(
        so_paths=(cached_so.resolve(),),
        weights_paths=(None,),
        include_topology=include_topology,
        skin_ang=float(skin),
    )
