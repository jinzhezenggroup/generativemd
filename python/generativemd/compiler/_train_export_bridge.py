"""C++/CUDA ABI bridge emitters and binary weight-container helpers for native MLIP training export."""

from __future__ import annotations

import hashlib
import struct
import typing

import numpy as np

# Binary container magics (8 bytes each).
TRAIN_WEIGHTS_MAGIC = b"GQC_MTW1"
WEIGHT_SNAPSHOT_MAGIC = b"GQC_MWS1"
TRAIN_WEIGHTS_HEADER_FMT = "<8sIIIIQQQQQQ"
TRAIN_WEIGHTS_HEADER_SIZE = struct.calcsize(TRAIN_WEIGHTS_HEADER_FMT)
WEIGHT_SNAPSHOT_HEADER_SIZE = 40  # 8s + I + I + Q + Q + Q


def _escape_c_str(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def fnv1a64(data: bytes) -> int:
    """Compute a deterministic 64-bit FNV-1a checksum matching the C++/CUDA runtime."""
    h = 0xCBF29CE484222325
    for byte in data:
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def compute_schema_hash(
    param_schema: typing.Sequence[dict[str, typing.Any]],
    float_dtype: str,
) -> int:
    """Compute a stable 64-bit schema fingerprint covering all trainable & frozen parameters."""
    parts = [f"dtype={float_dtype}"]
    for p in param_schema:
        shape_str = ",".join(str(int(d)) for d in p["shape"])
        parts.append(
            f"{int(p['param_id'])}:{p['name']}:{p['dtype']}:[{shape_str}]:"
            f"tr={int(p['is_trainable'])}:tg={int(p['tied_group_id'])}:"
            f"tt={int(p['tied_to_param_id'])}"
        )
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def pack_training_weights_container(
    *,
    param_schema: typing.Sequence[dict[str, typing.Any]],
    initial_param_values: typing.Mapping[str, np.ndarray],
    schema_hash: int,
    inf_blob: bytes,
    trn_blob: bytes,
    dh_blob: bytes,
) -> tuple[bytes, str]:
    """Pack initial parameter values and frozen sub-runtime blobs into one versioned container."""
    param_chunks: list[bytes] = []
    n_trainable = 0
    for p in param_schema:
        if p["is_trainable"]:
            n_trainable += 1
        name = str(p["name"])
        dt = np.dtype(str(p["dtype"]))
        shape = tuple(int(d) for d in p["shape"])
        arr = np.array(initial_param_values[name], dtype=dt, order="C", copy=False)
        if arr.shape != shape:
            raise ValueError(
                f"Initial value for parameter {name!r} has shape {arr.shape}, expected {shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                f"Initial value for parameter {name!r} contains non-finite entries"
            )
        raw = arr.tobytes(order="C")
        if len(raw) != int(p["nbytes"]):
            raise ValueError(
                f"Serialized byte size mismatch for parameter {name!r}: {len(raw)} vs {p['nbytes']}"
            )
        param_chunks.append(raw)

    all_params_raw = b"".join(param_chunks)
    payload = all_params_raw + inf_blob + trn_blob + dh_blob
    checksum = fnv1a64(payload)
    header = struct.pack(
        TRAIN_WEIGHTS_HEADER_FMT,
        TRAIN_WEIGHTS_MAGIC,
        1,  # format version
        len(param_schema),
        n_trainable,
        0,  # reserved
        schema_hash,
        len(all_params_raw),
        len(inf_blob),
        len(trn_blob),
        len(dh_blob),
        checksum,
    )
    container = header + payload
    return container, hashlib.sha256(container).hexdigest()


def _dtype_enum_expr(dtype_name: str) -> str:
    if dtype_name == "float32":
        return "GQC_MLIP_DTYPE_FP32"
    if dtype_name == "float64":
        return "GQC_MLIP_DTYPE_FP64"
    raise ValueError(f"Unsupported MLIP training float dtype: {dtype_name!r}")


def _c_real_type(dtype_name: str) -> str:
    if dtype_name == "float32":
        return "float"
    if dtype_name == "float64":
        return "double"
    raise ValueError(f"Unsupported MLIP training float dtype: {dtype_name!r}")


def _slot_of(mapping: typing.Mapping[str, typing.Any], key: str) -> int:
    return int(mapping[key]["slot"]) if key in mapping else -1


def _sym_index(symbols: typing.Sequence[str], name: str) -> int:
    return list(symbols).index(name) if name in symbols else -1


def _emit_param_table_cpp(
    param_schema: typing.Sequence[dict[str, typing.Any]],
    *,
    inf_dyn_in: typing.Mapping[str, typing.Any],
    trn_dyn_in: typing.Mapping[str, typing.Any],
    trn_outs: typing.Mapping[str, typing.Any],
    dh_dyn_in: typing.Mapping[str, typing.Any] | None,
    dh_outs: typing.Mapping[str, typing.Any] | None,
    grad_map: typing.Mapping[str, str],
    dh_grad_map: typing.Mapping[str, str] | None,
    grad_location_enum: str,
) -> tuple[str, str, int, int]:
    """Emit static C++ descriptor and slot-binding tables for all parameters."""
    desc_rows: list[str] = []
    bind_rows: list[str] = []
    param_offset = 0
    trainable_offset = 0
    for p in param_schema:
        pid = int(p["param_id"])
        name = str(p["name"])
        ndim = int(p["ndim"])
        shape = [int(d) for d in p["shape"]]
        padded_shape = shape + [0] * (8 - len(shape))
        shape_init = ", ".join(f"{d}LL" for d in padded_shape)
        numel = int(p["numel"])
        nbytes = int(p["nbytes"])
        dtype_expr = _dtype_enum_expr(str(p["dtype"]))
        is_tr = 1 if p["is_trainable"] else 0
        is_fr = 1 if p["is_frozen"] else 0
        scratch_bytes = nbytes * (2 if is_tr else 1)

        desc_rows.append(
            f"  {{ static_cast<uint32_t>(sizeof(gqc_mlip_param_desc_t)), {pid}, "
            f'"{_escape_c_str(name)}", {ndim}, {{ {shape_init} }}, '
            f"{numel}ULL, {nbytes}ULL, {dtype_expr}, GQC_MLIP_LAYOUT_ROW_MAJOR, "
            f"{int(p['tied_group_id'])}, {int(p['tied_to_param_id'])}, "
            f"{int(p['tie_use_count'])}, {is_tr}, {is_fr}, {grad_location_enum}, "
            f"{scratch_bytes}ULL }}"
        )

        inf_slot = _slot_of(inf_dyn_in, name) if is_tr else -1
        trn_slot = _slot_of(trn_dyn_in, name) if is_tr else -1
        grad_out_name = grad_map.get(name, "") if is_tr else ""
        trn_grad_slot = _slot_of(trn_outs, grad_out_name) if grad_out_name else -1
        dh_slot = _slot_of(dh_dyn_in, name) if (is_tr and dh_dyn_in is not None) else -1
        dh_grad_name = (
            dh_grad_map.get(name, "") if (is_tr and dh_grad_map is not None) else ""
        )
        dh_grad_slot = (
            _slot_of(dh_outs, dh_grad_name)
            if (dh_grad_name and dh_outs is not None)
            else -1
        )

        t_off = trainable_offset if is_tr else 0
        bind_rows.append(
            f"  {{ {param_offset}ULL, {t_off}ULL, {nbytes}ULL, {numel}ULL, "
            f"{inf_slot}, {trn_slot}, {trn_grad_slot}, {dh_slot}, {dh_grad_slot}, {is_tr} }}"
        )
        param_offset += nbytes
        if is_tr:
            trainable_offset += nbytes

    return ",\n".join(desc_rows), ",\n".join(bind_rows), param_offset, trainable_offset


def build_cuda_subruntime_exports(prefix: str) -> str:
    """Emit hidden extern \"C\" wrappers appended to a dynamic CUDA sub-module (.cu)."""
    return f"""
// === Hidden C linkage exports for multi-TU MLIP training CUDA library ({prefix}) ===
extern "C" {{

__attribute__((visibility("hidden"))) void* {prefix}rt_create() {{
  return {prefix}cuda_create();
}}

__attribute__((visibility("hidden"))) void {prefix}rt_destroy(void* ptr) {{
  {prefix}cuda_destroy(static_cast<{prefix}CudaContext*>(ptr));
}}

__attribute__((visibility("hidden"))) size_t {prefix}rt_weights_bytes() {{
  return {prefix}cuda_weights_bytes();
}}

__attribute__((visibility("hidden"))) int {prefix}rt_load_weights(
    void* ptr, const void* blob, size_t nbytes) {{
  return {prefix}cuda_load_weights(static_cast<{prefix}CudaContext*>(ptr), blob, nbytes);
}}

__attribute__((visibility("hidden"))) int {prefix}rt_prepare(
    void* ptr, const int64_t* sym_extents, int n_syms) {{
  return {prefix}cuda_prepare(static_cast<{prefix}CudaContext*>(ptr), sym_extents, n_syms);
}}

__attribute__((visibility("hidden"))) void* {prefix}rt_slot_ptr(void* ptr, int slot_id) {{
  return {prefix}cuda_slot_ptr(static_cast<{prefix}CudaContext*>(ptr), slot_id);
}}

__attribute__((visibility("hidden"))) size_t {prefix}rt_slot_bytes(void* ptr, int slot_id) {{
  return {prefix}cuda_slot_bytes(static_cast<{prefix}CudaContext*>(ptr), slot_id);
}}

__attribute__((visibility("hidden"))) int {prefix}rt_eval(void* ptr, void* stream) {{
  return {prefix}cuda_eval(
      static_cast<{prefix}CudaContext*>(ptr), static_cast<cudaStream_t>(stream), true, true);
}}

__attribute__((visibility("hidden"))) const void* {prefix}rt_dyn_arena(void* ptr) {{
  if (!ptr) return nullptr;
  return static_cast<{prefix}CudaContext*>(ptr)->dynamic_arena;
}}

__attribute__((visibility("hidden"))) uint64_t {prefix}rt_dyn_ver(void* ptr) {{
  if (!ptr) return 0ULL;
  return static_cast<{prefix}CudaContext*>(ptr)->dyn_offsets_ver;
}}

__attribute__((visibility("hidden"))) const void* {prefix}rt_static_arena(void* ptr) {{
  if (!ptr) return nullptr;
  return static_cast<{prefix}CudaContext*>(ptr)->static_arena;
}}

__attribute__((visibility("hidden"))) int {prefix}rt_last_error(void* ptr) {{
  return {prefix}cuda_last_error(static_cast<{prefix}CudaContext*>(ptr));
}}

}}  // extern "C"
"""


def _resolve_io_names(
    io_names: typing.Mapping[str, str] | None,
) -> dict[str, str]:
    defaults = {
        "edge_vec": "edge_vec",
        "d_edge_vec": "d_edge_vec",
        "dst_idx": "dst_idx",
        "src_idx": "src_idx",
        "dst_type": "dst_type",
        "e_ref": "e_ref",
        "f_ref": "f_ref",
        "inv_n": "inv_n",
        "w_e": "w_e",
        "w_f": "w_f",
        "hvp_ref": "hvp_ref",
        "w_h": "w_h",
    }
    if io_names:
        for k, v in io_names.items():
            if k in defaults:
                defaults[k] = str(v)
    return defaults


def build_train_cpu_bridge(
    *,
    model_id: str,
    architecture: str,
    precision_mode: str,
    float_dtype: str,
    param_schema: typing.Sequence[dict[str, typing.Any]],
    schema_hash: int,
    initial_weights_bytes: int,
    initial_weights_sha256: str,
    inf_manifest: dict[str, typing.Any],
    trn_manifest: dict[str, typing.Any],
    grad_map: typing.Mapping[str, str],
    dh_manifest: dict[str, typing.Any] | None = None,
    dh_grad_map: typing.Mapping[str, str] | None = None,
    io_names: typing.Mapping[str, str] | None = None,
) -> str:
    """Emit the standalone C++17 CPU implementation of ``mlip_train.h``."""
    names = _resolve_io_names(io_names)
    real_t = _c_real_type(float_dtype)
    dtype_enum = _dtype_enum_expr(float_dtype)
    has_dh = dh_manifest is not None

    inf_in = inf_manifest["dynamic_inputs"]
    inf_out = inf_manifest["outputs"]
    inf_syms = list(inf_manifest["symbols"])

    trn_in = trn_manifest["dynamic_inputs"]
    trn_out = trn_manifest["outputs"]
    trn_syms = list(trn_manifest["symbols"])

    dh_in = dh_manifest["dynamic_inputs"] if dh_manifest is not None else {}
    dh_out = dh_manifest["outputs"] if dh_manifest is not None else {}
    dh_syms = list(dh_manifest["symbols"]) if dh_manifest is not None else []

    dst_type_nm = names["dst_type"]
    has_dst_type = (dst_type_nm in inf_in) or (dst_type_nm in trn_in)
    dst_type_is_i32 = (
        dst_type_nm in inf_in and inf_in[dst_type_nm]["dtype"] == "int32"
    ) or (dst_type_nm in trn_in and trn_in[dst_type_nm]["dtype"] == "int32")

    desc_rows, bind_rows, all_params_bytes, trainable_bytes = _emit_param_table_cpp(
        param_schema,
        inf_dyn_in=inf_in,
        trn_dyn_in=trn_in,
        trn_outs=trn_out,
        dh_dyn_in=dh_in if has_dh else None,
        dh_outs=dh_out if has_dh else None,
        grad_map=grad_map,
        dh_grad_map=dh_grad_map,
        grad_location_enum="GQC_MLIP_MEM_HOST",
    )

    n_params = len(param_schema)
    n_trainable = sum(1 for p in param_schema if p["is_trainable"])
    n_frozen = n_params - n_trainable
    snapshot_bytes = WEIGHT_SNAPSHOT_HEADER_SIZE + trainable_bytes
    static_scratch_bytes = (
        int(inf_manifest.get("static_arena_bytes", 0))
        + int(trn_manifest.get("static_arena_bytes", 0))
        + (int(dh_manifest.get("static_arena_bytes", 0)) if dh_manifest else 0)
        + all_params_bytes
    )

    caps_flags = (
        "(GQC_MLIP_TRAIN_CAP_EF_TRAIN | GQC_MLIP_TRAIN_CAP_INFERENCE | "
        "GQC_MLIP_TRAIN_CAP_MUTABLE_WEIGHTS | GQC_MLIP_TRAIN_CAP_GRAD_OVERWRITE | "
        "GQC_MLIP_TRAIN_CAP_GRAD_ACCUMULATE | GQC_MLIP_TRAIN_CAP_WEIGHT_SERIALIZE | "
        "GQC_MLIP_TRAIN_CAP_CONTEXT_ISOLATION"
        + (" | GQC_MLIP_TRAIN_CAP_DIRECTIONAL_HESSIAN" if has_dh else "")
        + ")"
    )

    dh_decls = (
        """
extern "C" {
void* gqc_dh_model_create();
void gqc_dh_model_destroy(void*);
std::size_t gqc_dh_model_weights_bytes();
int gqc_dh_model_load_weights(void*, const unsigned char*, std::size_t);
int gqc_dh_model_prepare(void*, const std::int32_t*, std::size_t);
unsigned char* gqc_dh_model_slot_ptr(void*, std::size_t);
std::size_t gqc_dh_model_slot_bytes(void*, std::size_t);
int gqc_dh_model_run(void*);
}
"""
        if has_dh
        else ""
    )

    return f"""// Auto-generated Generative Compiler Native MLIP Training CPU C ABI Bridge.
// Zero Python / PyTorch / optimizer runtime dependencies.
#include <generative_compiler/c_api/mlip_train.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

extern "C" {{
void* gqc_inf_model_create();
void gqc_inf_model_destroy(void*);
std::size_t gqc_inf_model_weights_bytes();
int gqc_inf_model_load_weights(void*, const unsigned char*, std::size_t);
int gqc_inf_model_prepare(void*, const std::int32_t*, std::size_t);
unsigned char* gqc_inf_model_slot_ptr(void*, std::size_t);
std::size_t gqc_inf_model_slot_bytes(void*, std::size_t);
int gqc_inf_model_run(void*);

void* gqc_trn_model_create();
void gqc_trn_model_destroy(void*);
std::size_t gqc_trn_model_weights_bytes();
int gqc_trn_model_load_weights(void*, const unsigned char*, std::size_t);
int gqc_trn_model_prepare(void*, const std::int32_t*, std::size_t);
unsigned char* gqc_trn_model_slot_ptr(void*, std::size_t);
std::size_t gqc_trn_model_slot_bytes(void*, std::size_t);
int gqc_trn_model_run(void*);
}}
{dh_decls}

namespace {{

using Real = {real_t};

static constexpr int32_t kFloatDtype = {dtype_enum};
static constexpr int32_t kNumParams = {n_params};
static constexpr int32_t kNumTrainable = {n_trainable};
static constexpr int32_t kHasDstType = {1 if has_dst_type else 0};
static constexpr int32_t kDstTypeIsI32 = {1 if dst_type_is_i32 else 0};
static constexpr int32_t kHasDirectionalHessian = {1 if has_dh else 0};
static constexpr uint64_t kSchemaHash = {schema_hash}ULL;
static constexpr uint64_t kAllParamsBytes = {all_params_bytes}ULL;
static constexpr uint64_t kTrainableBytes = {trainable_bytes}ULL;
static constexpr uint64_t kSnapshotBytes = {snapshot_bytes}ULL;

// Symbol indices for each compiled sub-runtime.
static constexpr std::size_t kInfNumSyms = {len(inf_syms)}ULL;
static constexpr int kInfNSym = {_sym_index(inf_syms, "N")};
static constexpr int kInfESym = {_sym_index(inf_syms, "E")};
static constexpr std::size_t kTrnNumSyms = {len(trn_syms)}ULL;
static constexpr int kTrnNSym = {_sym_index(trn_syms, "N")};
static constexpr int kTrnESym = {_sym_index(trn_syms, "E")};
static constexpr std::size_t kDhNumSyms = {len(dh_syms)}ULL;
static constexpr int kDhNSym = {_sym_index(dh_syms, "N")};
static constexpr int kDhESym = {_sym_index(dh_syms, "E")};

// Public slot indices for inference sub-runtime.
static constexpr int kInfEdgeVecSlot = {_slot_of(inf_in, names["edge_vec"])};
static constexpr int kInfDstIdxSlot = {_slot_of(inf_in, names["dst_idx"])};
static constexpr int kInfSrcIdxSlot = {_slot_of(inf_in, names["src_idx"])};
static constexpr int kInfDstTypeSlot = {_slot_of(inf_in, names["dst_type"])};
static constexpr int kInfEnergySlot = {_slot_of(inf_out, "energy")};
static constexpr int kInfForcesSlot = {_slot_of(inf_out, "forces")};

// Public slot indices for E/F training sub-runtime.
static constexpr int kTrnEdgeVecSlot = {_slot_of(trn_in, names["edge_vec"])};
static constexpr int kTrnDstIdxSlot = {_slot_of(trn_in, names["dst_idx"])};
static constexpr int kTrnSrcIdxSlot = {_slot_of(trn_in, names["src_idx"])};
static constexpr int kTrnDstTypeSlot = {_slot_of(trn_in, names["dst_type"])};
static constexpr int kTrnERefSlot = {_slot_of(trn_in, names["e_ref"])};
static constexpr int kTrnFRefSlot = {_slot_of(trn_in, names["f_ref"])};
static constexpr int kTrnInvNSlot = {_slot_of(trn_in, names["inv_n"])};
static constexpr int kTrnWESlot = {_slot_of(trn_in, names["w_e"])};
static constexpr int kTrnWFSlot = {_slot_of(trn_in, names["w_f"])};
static constexpr int kTrnLossSlot = {_slot_of(trn_out, "loss")};
static constexpr int kTrnEnergySlot = {_slot_of(trn_out, "energy")};
static constexpr int kTrnForcesSlot = {_slot_of(trn_out, "forces")};

// Public slot indices for optional directional Hessian sub-runtime.
static constexpr int kDhEdgeVecSlot = {_slot_of(dh_in, names["edge_vec"])};
static constexpr int kDhDEdgeVecSlot = {_slot_of(dh_in, names["d_edge_vec"])};
static constexpr int kDhDstIdxSlot = {_slot_of(dh_in, names["dst_idx"])};
static constexpr int kDhSrcIdxSlot = {_slot_of(dh_in, names["src_idx"])};
static constexpr int kDhDstTypeSlot = {_slot_of(dh_in, names["dst_type"])};
static constexpr int kDhHvpRefSlot = {_slot_of(dh_in, names["hvp_ref"])};
static constexpr int kDhInvNSlot = {_slot_of(dh_in, names["inv_n"])};
static constexpr int kDhWHSlot = {_slot_of(dh_in, names["w_h"])};
static constexpr int kDhLossSlot = {_slot_of(dh_out, "loss_h")};

struct ParamBinding {{
  uint64_t all_offset;
  uint64_t trainable_offset;
  uint64_t nbytes;
  uint64_t numel;
  int inf_slot;
  int trn_slot;
  int trn_grad_slot;
  int dh_slot;
  int dh_grad_slot;
  int is_trainable;
}};

static const gqc_mlip_param_desc_t kParamDescs[{max(1, n_params)}] = {{
{desc_rows if desc_rows else "  {}"}
}};

static const ParamBinding kParamBindings[{max(1, n_params)}] = {{
{bind_rows if bind_rows else "  {0ULL, 0ULL, 0ULL, 0ULL, -1, -1, -1, -1, -1, 0}"}
}};

static const gqc_mlip_train_capabilities_t kCapabilities = {{
  static_cast<uint32_t>(sizeof(gqc_mlip_train_capabilities_t)),
  GQC_MLIP_TRAIN_ABI_VERSION,
  GQC_MLIP_TRAIN_BACKEND_CPU,
  {caps_flags},
  kFloatDtype,
  kNumParams,
  kNumTrainable,
  {n_frozen},
  kHasDstType,
  kHasDirectionalHessian,
  "{_escape_c_str(model_id)}",
  "{_escape_c_str(architecture)}",
  "{_escape_c_str(precision_mode)}",
  {initial_weights_bytes}ULL,
  "{_escape_c_str(initial_weights_sha256)}",
  kSnapshotBytes,
  {static_scratch_bytes}ULL
}};

static thread_local std::string g_last_error;

static uint64_t fnv1a64(const uint8_t* data, std::size_t n) {{
  uint64_t h = 0xCBF29CE484222325ULL;
  for (std::size_t i = 0; i < n; ++i) {{
    h ^= static_cast<uint64_t>(data[i]);
    h *= 0x100000001B3ULL;
  }}
  return h;
}}

static bool check_all_finite(const uint8_t* raw, uint64_t numel) {{
  const auto* vals = reinterpret_cast<const Real*>(raw);
  for (uint64_t i = 0; i < numel; ++i) {{
    if (!std::isfinite(vals[i])) return false;
  }}
  return true;
}}

template <typename T>
static void write_le(uint8_t* dst, T v) {{
  std::memcpy(dst, &v, sizeof(T));
}}

template <typename T>
static T read_le(const uint8_t* src) {{
  T v;
  std::memcpy(&v, src, sizeof(T));
  return v;
}}

static std::string resolve_default_weights_path() {{
#if defined(__unix__) || defined(__APPLE__)
  Dl_info info = {{}};
  if (dladdr(reinterpret_cast<const void*>(&gqc_mlip_train_get_capabilities), &info) != 0 &&
      info.dli_fname != nullptr) {{
    std::string so_path(info.dli_fname);
    const std::size_t dot = so_path.rfind('.');
    if (dot != std::string::npos) {{
      return so_path.substr(0, dot) + ".weights.bin";
    }}
    return so_path + ".weights.bin";
  }}
#endif
  return std::string("{_escape_c_str(model_id)}.weights.bin");
}}

static int set_error(gqc_mlip_train_context_t* ctx, int code, const std::string& msg);

}}  // namespace

struct gqc_mlip_train_context_t {{
  void* inf_ctx = nullptr;
  void* trn_ctx = nullptr;
  void* dh_ctx = nullptr;
  std::vector<uint8_t> all_params;
  std::vector<uint8_t> inf_blob;
  std::vector<uint8_t> trn_blob;
  std::vector<uint8_t> dh_blob;
  uint64_t weight_generation = 0;
  uint64_t inference_calls = 0;
  uint64_t train_step_calls = 0;
  uint64_t weight_updates = 0;
  uint64_t rejected_updates = 0;
  std::string last_error;
}};

namespace {{

static int set_error(gqc_mlip_train_context_t* ctx, int code, const std::string& msg) {{
  g_last_error = msg;
  if (ctx) ctx->last_error = msg;
  return code;
}}

static int sync_trainable_params_to_runtimes(
    gqc_mlip_train_context_t* ctx, const std::vector<uint8_t>& param_bytes) {{
  for (int32_t i = 0; i < kNumParams; ++i) {{
    const auto& b = kParamBindings[i];
    if (!b.is_trainable) continue;
    const uint8_t* src = param_bytes.data() + b.all_offset;
    if (b.inf_slot >= 0) {{
      unsigned char* dst = gqc_inf_model_slot_ptr(ctx->inf_ctx, static_cast<std::size_t>(b.inf_slot));
      if (!dst || gqc_inf_model_slot_bytes(ctx->inf_ctx, static_cast<std::size_t>(b.inf_slot)) != b.nbytes) {{
        return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, "Inference parameter slot mismatch");
      }}
      std::memcpy(dst, src, static_cast<std::size_t>(b.nbytes));
    }}
    if (b.trn_slot >= 0) {{
      unsigned char* dst = gqc_trn_model_slot_ptr(ctx->trn_ctx, static_cast<std::size_t>(b.trn_slot));
      if (!dst || gqc_trn_model_slot_bytes(ctx->trn_ctx, static_cast<std::size_t>(b.trn_slot)) != b.nbytes) {{
        return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, "Training parameter slot mismatch");
      }}
      std::memcpy(dst, src, static_cast<std::size_t>(b.nbytes));
    }}
    if (kHasDirectionalHessian && ctx->dh_ctx && b.dh_slot >= 0) {{
#if {1 if has_dh else 0}
      unsigned char* dst = gqc_dh_model_slot_ptr(ctx->dh_ctx, static_cast<std::size_t>(b.dh_slot));
      if (!dst || gqc_dh_model_slot_bytes(ctx->dh_ctx, static_cast<std::size_t>(b.dh_slot)) != b.nbytes) {{
        return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, "Directional Hessian parameter slot mismatch");
      }}
      std::memcpy(dst, src, static_cast<std::size_t>(b.nbytes));
#endif
    }}
  }}
  return GQC_MLIP_TRAIN_OK;
}}

static int copy_checked_slot(
    gqc_mlip_train_context_t* ctx,
    unsigned char* dst_ptr,
    std::size_t slot_bytes,
    const void* src,
    std::size_t expected_bytes,
    const char* label) {{
  if (expected_bytes == 0ULL) return GQC_MLIP_TRAIN_OK;
  if (!dst_ptr || slot_bytes != expected_bytes) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, std::string("Slot size mismatch for ") + label);
  }}
  std::memcpy(dst_ptr, src, expected_bytes);
  return GQC_MLIP_TRAIN_OK;
}}

static int copy_dst_type_to_slot(
    unsigned char* dst_ptr, std::size_t slot_bytes, const int64_t* dst_type, int32_t n_atoms) {{
  if (n_atoms <= 0) return GQC_MLIP_TRAIN_OK;
  if (!dst_ptr) return GQC_MLIP_TRAIN_ERR_RUNTIME;
  if (kDstTypeIsI32) {{
    if (slot_bytes != static_cast<std::size_t>(n_atoms) * sizeof(int32_t)) {{
      return GQC_MLIP_TRAIN_ERR_RUNTIME;
    }}
    auto* out = reinterpret_cast<int32_t*>(dst_ptr);
    for (int32_t i = 0; i < n_atoms; ++i) out[i] = static_cast<int32_t>(dst_type[i]);
  }} else {{
    if (slot_bytes != static_cast<std::size_t>(n_atoms) * sizeof(int64_t)) {{
      return GQC_MLIP_TRAIN_ERR_RUNTIME;
    }}
    std::memcpy(dst_ptr, dst_type, slot_bytes);
  }}
  return GQC_MLIP_TRAIN_OK;
}}

static int validate_batch(
    gqc_mlip_train_context_t* ctx, const gqc_mlip_train_edge_batch_t* batch) {{
  if (!batch) return set_error(ctx, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "batch is NULL");
  if (batch->struct_size != static_cast<uint32_t>(sizeof(gqc_mlip_train_edge_batch_t))) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "batch struct_size mismatch");
  }}
  if (batch->inputs_on_device != 0) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_UNSUPPORTED, "CPU backend requires host input pointers");
  }}
  if (batch->float_dtype != 0 && batch->float_dtype != kFloatDtype) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_DTYPE_MISMATCH, "batch float_dtype mismatch");
  }}
  if (batch->n_atoms <= 0 || batch->n_edges < 0) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Invalid n_atoms or n_edges");
  }}
  if (batch->n_edges > 0 && (!batch->edge_vec || !batch->dst_idx || !batch->src_idx)) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "edge_vec/dst_idx/src_idx required when n_edges > 0");
  }}
  if (kHasDstType && !batch->dst_type) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "dst_type is required by this model");
  }}
  for (int32_t e = 0; e < batch->n_edges; ++e) {{
    if (batch->dst_idx[e] < 0 || batch->dst_idx[e] >= batch->n_atoms ||
        batch->src_idx[e] < 0 || batch->src_idx[e] >= batch->n_atoms) {{
      return set_error(ctx, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Edge index out of range [0, n_atoms)");
    }}
  }}
  return GQC_MLIP_TRAIN_OK;
}}

static int init_subruntimes_from_blobs(gqc_mlip_train_context_t* ctx) {{
  ctx->inf_ctx = gqc_inf_model_create();
  ctx->trn_ctx = gqc_trn_model_create();
  if (!ctx->inf_ctx || !ctx->trn_ctx) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, "Failed to create CPU sub-runtime contexts");
  }}
  if (gqc_inf_model_weights_bytes() > 0ULL) {{
    if (gqc_inf_model_load_weights(ctx->inf_ctx, ctx->inf_blob.data(), ctx->inf_blob.size()) != 0) {{
      return set_error(ctx, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Failed to load inference frozen weights");
    }}
  }} else if (!ctx->inf_blob.empty()) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Unexpected non-empty inference weights blob");
  }}
  if (gqc_trn_model_weights_bytes() > 0ULL) {{
    if (gqc_trn_model_load_weights(ctx->trn_ctx, ctx->trn_blob.data(), ctx->trn_blob.size()) != 0) {{
      return set_error(ctx, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Failed to load training frozen weights");
    }}
  }} else if (!ctx->trn_blob.empty()) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Unexpected non-empty training weights blob");
  }}
#if {1 if has_dh else 0}
  ctx->dh_ctx = gqc_dh_model_create();
  if (!ctx->dh_ctx) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, "Failed to create directional Hessian CPU context");
  }}
  if (gqc_dh_model_weights_bytes() > 0ULL) {{
    if (gqc_dh_model_load_weights(ctx->dh_ctx, ctx->dh_blob.data(), ctx->dh_blob.size()) != 0) {{
      return set_error(ctx, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Failed to load directional Hessian frozen weights");
    }}
  }} else if (!ctx->dh_blob.empty()) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Unexpected non-empty directional Hessian weights blob");
  }}
#else
  if (!ctx->dh_blob.empty()) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Unexpected directional Hessian blob for non-DH library");
  }}
#endif
  return sync_trainable_params_to_runtimes(ctx, ctx->all_params);
}}

}}  // namespace

extern "C" {{

const gqc_mlip_train_capabilities_t* gqc_mlip_train_get_capabilities(void) {{
  return &kCapabilities;
}}

int32_t gqc_mlip_train_param_count(void) {{
  return kNumParams;
}}

int32_t gqc_mlip_train_param_desc(int32_t index, gqc_mlip_param_desc_t* out_desc) {{
  if (!out_desc) return set_error(nullptr, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "out_desc is NULL");
  if (index < 0 || index >= kNumParams) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_BAD_PARAM_ID, "param_desc index out of range");
  }}
  *out_desc = kParamDescs[index];
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_find_param(const char* name) {{
  if (!name) return -1;
  for (int32_t i = 0; i < kNumParams; ++i) {{
    if (std::strcmp(kParamDescs[i].name, name) == 0) return kParamDescs[i].param_id;
  }}
  return -1;
}}

int32_t gqc_mlip_train_create(const char* weights_path, gqc_mlip_train_handle_t* out_handle) {{
  if (!out_handle) return set_error(nullptr, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "out_handle is NULL");
  *out_handle = nullptr;

  const std::string path =
      (weights_path && weights_path[0] != '\\0') ? std::string(weights_path) : resolve_default_weights_path();
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_IO, "Unable to open weights container: " + path);
  }}
  const std::streamsize file_sz = ifs.tellg();
  if (file_sz < static_cast<std::streamsize>({TRAIN_WEIGHTS_HEADER_SIZE})) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weights container is truncated");
  }}
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> raw(static_cast<std::size_t>(file_sz));
  if (!ifs.read(reinterpret_cast<char*>(raw.data()), file_sz)) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_IO, "Failed reading weights container");
  }}

  if (std::memcmp(raw.data(), "GQC_MTW1", 8) != 0) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Invalid weights container magic");
  }}
  const uint32_t fmt_ver = read_le<uint32_t>(raw.data() + 8);
  const uint32_t n_params = read_le<uint32_t>(raw.data() + 12);
  const uint32_t n_trainable = read_le<uint32_t>(raw.data() + 16);
  const uint64_t schema_hash = read_le<uint64_t>(raw.data() + 24);
  const uint64_t all_p_bytes = read_le<uint64_t>(raw.data() + 32);
  const uint64_t inf_b_bytes = read_le<uint64_t>(raw.data() + 40);
  const uint64_t trn_b_bytes = read_le<uint64_t>(raw.data() + 48);
  const uint64_t dh_b_bytes = read_le<uint64_t>(raw.data() + 56);
  const uint64_t expected_cksum = read_le<uint64_t>(raw.data() + 64);

  if (fmt_ver != 1u || static_cast<int32_t>(n_params) != kNumParams ||
      static_cast<int32_t>(n_trainable) != kNumTrainable || schema_hash != kSchemaHash ||
      all_p_bytes != kAllParamsBytes) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weights container schema mismatch");
  }}
  uint64_t rem = static_cast<uint64_t>(raw.size()) - {TRAIN_WEIGHTS_HEADER_SIZE}ULL;
  if (all_p_bytes > rem) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weights container size mismatch");
  }}
  rem -= all_p_bytes;
  if (inf_b_bytes > rem) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weights container size mismatch");
  }}
  rem -= inf_b_bytes;
  if (trn_b_bytes > rem) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weights container size mismatch");
  }}
  rem -= trn_b_bytes;
  if (dh_b_bytes != rem) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weights container size mismatch");
  }}
  const uint64_t payload_bytes = static_cast<uint64_t>(raw.size()) - {TRAIN_WEIGHTS_HEADER_SIZE}ULL;
  const uint8_t* payload = raw.data() + {TRAIN_WEIGHTS_HEADER_SIZE};
  if (fnv1a64(payload, static_cast<std::size_t>(payload_bytes)) != expected_cksum) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weights container checksum mismatch");
  }}
  for (int32_t i = 0; i < kNumParams; ++i) {{
    const auto& b = kParamBindings[i];
    if (b.nbytes > 0ULL && !check_all_finite(payload + b.all_offset, b.numel)) {{
      return set_error(nullptr, GQC_MLIP_TRAIN_ERR_NON_FINITE, "Weights container contains non-finite parameter");
    }}
  }}

  auto* ctx = new gqc_mlip_train_context_t();
  std::size_t cur = 0;
  ctx->all_params.assign(payload + cur, payload + cur + static_cast<std::size_t>(all_p_bytes));
  cur += static_cast<std::size_t>(all_p_bytes);
  ctx->inf_blob.assign(payload + cur, payload + cur + static_cast<std::size_t>(inf_b_bytes));
  cur += static_cast<std::size_t>(inf_b_bytes);
  ctx->trn_blob.assign(payload + cur, payload + cur + static_cast<std::size_t>(trn_b_bytes));
  cur += static_cast<std::size_t>(trn_b_bytes);
  ctx->dh_blob.assign(payload + cur, payload + cur + static_cast<std::size_t>(dh_b_bytes));

  const int rc = init_subruntimes_from_blobs(ctx);
  if (rc != GQC_MLIP_TRAIN_OK) {{
    gqc_mlip_train_destroy(ctx);
    return rc;
  }}
  ctx->weight_generation = 1ULL;
  *out_handle = ctx;
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_clone(gqc_mlip_train_handle_t src_handle, gqc_mlip_train_handle_t* out_handle) {{
  if (!src_handle || !out_handle) {{
    return set_error(src_handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "src_handle or out_handle is NULL");
  }}
  *out_handle = nullptr;
  auto* dst = new gqc_mlip_train_context_t();
  dst->all_params = src_handle->all_params;
  dst->inf_blob = src_handle->inf_blob;
  dst->trn_blob = src_handle->trn_blob;
  dst->dh_blob = src_handle->dh_blob;
  const int rc = init_subruntimes_from_blobs(dst);
  if (rc != GQC_MLIP_TRAIN_OK) {{
    gqc_mlip_train_destroy(dst);
    return rc;
  }}
  dst->weight_generation = src_handle->weight_generation;
  *out_handle = dst;
  return GQC_MLIP_TRAIN_OK;
}}

void gqc_mlip_train_destroy(gqc_mlip_train_handle_t handle) {{
  if (!handle) return;
#if {1 if has_dh else 0}
  if (handle->dh_ctx) gqc_dh_model_destroy(handle->dh_ctx);
#endif
  if (handle->trn_ctx) gqc_trn_model_destroy(handle->trn_ctx);
  if (handle->inf_ctx) gqc_inf_model_destroy(handle->inf_ctx);
  delete handle;
}}

uint64_t gqc_mlip_train_weight_generation(gqc_mlip_train_handle_t handle) {{
  return handle ? handle->weight_generation : 0ULL;
}}

int32_t gqc_mlip_train_get_stats(gqc_mlip_train_handle_t handle, gqc_mlip_train_stats_t* out_stats) {{
  if (!handle || !out_stats) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "handle or out_stats is NULL");
  }}
  out_stats->struct_size = static_cast<uint32_t>(sizeof(gqc_mlip_train_stats_t));
  out_stats->weight_generation = handle->weight_generation;
  out_stats->inference_calls = handle->inference_calls;
  out_stats->train_step_calls = handle->train_step_calls;
  out_stats->weight_updates = handle->weight_updates;
  out_stats->rejected_updates = handle->rejected_updates;
  out_stats->cuda_graph_captures = 0ULL;
  out_stats->cuda_graph_replays = 0ULL;
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_eval_inference(
    gqc_mlip_train_handle_t handle,
    const gqc_mlip_train_edge_batch_t* batch,
    double* out_energy,
    void* out_forces,
    int32_t outputs_on_device,
    void* cuda_stream) {{
  (void)cuda_stream;
  if (!handle) return set_error(nullptr, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "handle is NULL");
  if (outputs_on_device != 0) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_UNSUPPORTED, "CPU backend requires host output pointers");
  }}
  const int vrc = validate_batch(handle, batch);
  if (vrc != GQC_MLIP_TRAIN_OK) return vrc;

  int32_t syms[{max(1, len(inf_syms))}] = {{}};
  if (kInfNSym >= 0) syms[kInfNSym] = batch->n_atoms;
  if (kInfESym >= 0) syms[kInfESym] = batch->n_edges;
  if (gqc_inf_model_prepare(handle->inf_ctx, syms, kInfNumSyms) != 0) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, "Inference prepare failed");
  }}

  if (kInfEdgeVecSlot >= 0 && batch->n_edges > 0) {{
    const int crc = copy_checked_slot(
        handle,
        gqc_inf_model_slot_ptr(handle->inf_ctx, static_cast<std::size_t>(kInfEdgeVecSlot)),
        gqc_inf_model_slot_bytes(handle->inf_ctx, static_cast<std::size_t>(kInfEdgeVecSlot)),
        batch->edge_vec,
        static_cast<std::size_t>(batch->n_edges) * 3ULL * sizeof(Real),
        "inf.edge_vec");
    if (crc != GQC_MLIP_TRAIN_OK) return crc;
  }}
  if (kInfDstIdxSlot >= 0 && batch->n_edges > 0) {{
    const int crc = copy_checked_slot(
        handle,
        gqc_inf_model_slot_ptr(handle->inf_ctx, static_cast<std::size_t>(kInfDstIdxSlot)),
        gqc_inf_model_slot_bytes(handle->inf_ctx, static_cast<std::size_t>(kInfDstIdxSlot)),
        batch->dst_idx,
        static_cast<std::size_t>(batch->n_edges) * sizeof(int64_t),
        "inf.dst_idx");
    if (crc != GQC_MLIP_TRAIN_OK) return crc;
  }}
  if (kInfSrcIdxSlot >= 0 && batch->n_edges > 0) {{
    const int crc = copy_checked_slot(
        handle,
        gqc_inf_model_slot_ptr(handle->inf_ctx, static_cast<std::size_t>(kInfSrcIdxSlot)),
        gqc_inf_model_slot_bytes(handle->inf_ctx, static_cast<std::size_t>(kInfSrcIdxSlot)),
        batch->src_idx,
        static_cast<std::size_t>(batch->n_edges) * sizeof(int64_t),
        "inf.src_idx");
    if (crc != GQC_MLIP_TRAIN_OK) return crc;
  }}
  if (kInfDstTypeSlot >= 0) {{
    unsigned char* p = gqc_inf_model_slot_ptr(handle->inf_ctx, static_cast<std::size_t>(kInfDstTypeSlot));
    const std::size_t nb = gqc_inf_model_slot_bytes(handle->inf_ctx, static_cast<std::size_t>(kInfDstTypeSlot));
    if (copy_dst_type_to_slot(p, nb, batch->dst_type, batch->n_atoms) != GQC_MLIP_TRAIN_OK) {{
      return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, "Failed to bind dst_type");
    }}
  }}

  const int rrc = gqc_inf_model_run(handle->inf_ctx);
  if (rrc != 0) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, "Inference evaluation failed");
  }}

  if (out_energy && kInfEnergySlot >= 0) {{
    Real ev = static_cast<Real>(0);
    std::memcpy(&ev, gqc_inf_model_slot_ptr(handle->inf_ctx, static_cast<std::size_t>(kInfEnergySlot)), sizeof(Real));
    *out_energy = static_cast<double>(ev);
  }}
  if (out_forces && kInfForcesSlot >= 0) {{
    const unsigned char* fp = gqc_inf_model_slot_ptr(handle->inf_ctx, static_cast<std::size_t>(kInfForcesSlot));
    std::memcpy(out_forces, fp, static_cast<std::size_t>(batch->n_atoms) * 3ULL * sizeof(Real));
  }}
  handle->inference_calls += 1ULL;
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_step_ef(
    gqc_mlip_train_handle_t handle,
    const gqc_mlip_train_edge_batch_t* batch,
    const gqc_mlip_train_step_config_t* config,
    const gqc_mlip_train_step_output_t* output,
    void* cuda_stream) {{
  (void)cuda_stream;
  if (!handle || !config || !output) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "handle/config/output is NULL");
  }}
  if (config->struct_size != static_cast<uint32_t>(sizeof(gqc_mlip_train_step_config_t))) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "config struct_size mismatch");
  }}
  if (output->struct_size != static_cast<uint32_t>(sizeof(gqc_mlip_train_step_output_t))) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "output struct_size mismatch");
  }}
  if (config->buffers_on_device != 0) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_UNSUPPORTED, "CPU backend requires host buffers");
  }}
  if (config->grad_mode != GQC_MLIP_GRAD_OVERWRITE && config->grad_mode != GQC_MLIP_GRAD_ACCUMULATE) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Invalid grad_mode");
  }}
  if (!config->f_ref) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "config->f_ref is NULL");
  }}
  const int vrc = validate_batch(handle, batch);
  if (vrc != GQC_MLIP_TRAIN_OK) return vrc;

  // Validate gradient output descriptors up front before running.
  std::vector<int32_t> target_pids;
  if (output->n_grads < 0) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Negative n_grads");
  }}
  if (output->n_grads > 0 && !output->grad_ptrs) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "grad_ptrs is NULL");
  }}
  if (output->grad_param_ids == nullptr) {{
    if (output->n_grads != kNumTrainable) {{
      return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "n_grads must match n_trainable_params when grad_param_ids is NULL");
    }}
    target_pids.resize(static_cast<std::size_t>(kNumTrainable));
    for (int32_t i = 0; i < kNumTrainable; ++i) {{
      if (!output->grad_ptrs[i]) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "NULL entry in grad_ptrs");
      }}
      target_pids[static_cast<std::size_t>(i)] = i;
    }}
  }} else {{
    std::vector<uint8_t> seen(static_cast<std::size_t>(kNumParams), 0);
    target_pids.reserve(static_cast<std::size_t>(output->n_grads));
    for (int32_t i = 0; i < output->n_grads; ++i) {{
      const int32_t pid = output->grad_param_ids[i];
      if (pid < 0 || pid >= kNumParams) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_BAD_PARAM_ID, "grad_param_ids entry out of range");
      }}
      if (!kParamBindings[pid].is_trainable) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_FROZEN_PARAM, "Cannot request gradient for frozen parameter");
      }}
      if (seen[static_cast<std::size_t>(pid)]) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Duplicate param_id in grad_param_ids");
      }}
      if (!output->grad_ptrs[i]) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "NULL entry in grad_ptrs");
      }}
      seen[static_cast<std::size_t>(pid)] = 1;
      target_pids.push_back(pid);
    }}
  }}

  const gqc_mlip_train_directional_hessian_t* dh = config->directional_hessian;
  if (dh != nullptr) {{
    if (dh->struct_size != static_cast<uint32_t>(sizeof(gqc_mlip_train_directional_hessian_t))) {{
      return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "directional_hessian struct_size mismatch");
    }}
    if (dh->n_directions < 0) {{
      return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "directional_hessian n_directions must be >= 0");
    }}
    if (dh->n_directions > 0) {{
      if (!kHasDirectionalHessian) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_UNSUPPORTED, "Library was exported without directional Hessian support");
      }}
      if (dh->inputs_on_device != 0) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_UNSUPPORTED, "CPU backend requires host directional Hessian inputs");
      }}
      if ((batch->n_edges > 0 && !dh->edge_tangents) || !dh->hvp_ref) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Invalid directional Hessian inputs");
      }}
    }}
  }}

  int32_t syms[{max(1, len(trn_syms))}] = {{}};
  if (kTrnNSym >= 0) syms[kTrnNSym] = batch->n_atoms;
  if (kTrnESym >= 0) syms[kTrnESym] = batch->n_edges;
  if (gqc_trn_model_prepare(handle->trn_ctx, syms, kTrnNumSyms) != 0) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, "Training prepare failed");
  }}

  const Real inv_n_val = static_cast<Real>(
      (config->inv_n > 0.0) ? config->inv_n : (1.0 / static_cast<double>(batch->n_atoms)));
  const Real e_ref_val = static_cast<Real>(config->e_ref);
  const Real w_e_val = static_cast<Real>(config->w_e);
  const Real w_f_val = static_cast<Real>(config->w_f);

  if (kTrnEdgeVecSlot >= 0 && batch->n_edges > 0) {{
    const int crc = copy_checked_slot(
        handle,
        gqc_trn_model_slot_ptr(handle->trn_ctx, static_cast<std::size_t>(kTrnEdgeVecSlot)),
        gqc_trn_model_slot_bytes(handle->trn_ctx, static_cast<std::size_t>(kTrnEdgeVecSlot)),
        batch->edge_vec,
        static_cast<std::size_t>(batch->n_edges) * 3ULL * sizeof(Real),
        "trn.edge_vec");
    if (crc != GQC_MLIP_TRAIN_OK) return crc;
  }}
  if (kTrnDstIdxSlot >= 0 && batch->n_edges > 0) {{
    const int crc = copy_checked_slot(
        handle,
        gqc_trn_model_slot_ptr(handle->trn_ctx, static_cast<std::size_t>(kTrnDstIdxSlot)),
        gqc_trn_model_slot_bytes(handle->trn_ctx, static_cast<std::size_t>(kTrnDstIdxSlot)),
        batch->dst_idx,
        static_cast<std::size_t>(batch->n_edges) * sizeof(int64_t),
        "trn.dst_idx");
    if (crc != GQC_MLIP_TRAIN_OK) return crc;
  }}
  if (kTrnSrcIdxSlot >= 0 && batch->n_edges > 0) {{
    const int crc = copy_checked_slot(
        handle,
        gqc_trn_model_slot_ptr(handle->trn_ctx, static_cast<std::size_t>(kTrnSrcIdxSlot)),
        gqc_trn_model_slot_bytes(handle->trn_ctx, static_cast<std::size_t>(kTrnSrcIdxSlot)),
        batch->src_idx,
        static_cast<std::size_t>(batch->n_edges) * sizeof(int64_t),
        "trn.src_idx");
    if (crc != GQC_MLIP_TRAIN_OK) return crc;
  }}
  if (kTrnDstTypeSlot >= 0) {{
    unsigned char* p = gqc_trn_model_slot_ptr(handle->trn_ctx, static_cast<std::size_t>(kTrnDstTypeSlot));
    const std::size_t nb = gqc_trn_model_slot_bytes(handle->trn_ctx, static_cast<std::size_t>(kTrnDstTypeSlot));
    if (copy_dst_type_to_slot(p, nb, batch->dst_type, batch->n_atoms) != GQC_MLIP_TRAIN_OK) {{
      return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, "Failed to bind dst_type");
    }}
  }}
  if (kTrnFRefSlot >= 0) {{
    const int crc = copy_checked_slot(
        handle,
        gqc_trn_model_slot_ptr(handle->trn_ctx, static_cast<std::size_t>(kTrnFRefSlot)),
        gqc_trn_model_slot_bytes(handle->trn_ctx, static_cast<std::size_t>(kTrnFRefSlot)),
        config->f_ref,
        static_cast<std::size_t>(batch->n_atoms) * 3ULL * sizeof(Real),
        "trn.f_ref");
    if (crc != GQC_MLIP_TRAIN_OK) return crc;
  }}
  if (kTrnERefSlot >= 0) {{
    std::memcpy(gqc_trn_model_slot_ptr(handle->trn_ctx, static_cast<std::size_t>(kTrnERefSlot)), &e_ref_val, sizeof(Real));
  }}
  if (kTrnInvNSlot >= 0) {{
    std::memcpy(gqc_trn_model_slot_ptr(handle->trn_ctx, static_cast<std::size_t>(kTrnInvNSlot)), &inv_n_val, sizeof(Real));
  }}
  if (kTrnWESlot >= 0) {{
    std::memcpy(gqc_trn_model_slot_ptr(handle->trn_ctx, static_cast<std::size_t>(kTrnWESlot)), &w_e_val, sizeof(Real));
  }}
  if (kTrnWFSlot >= 0) {{
    std::memcpy(gqc_trn_model_slot_ptr(handle->trn_ctx, static_cast<std::size_t>(kTrnWFSlot)), &w_f_val, sizeof(Real));
  }}

  if (gqc_trn_model_run(handle->trn_ctx) != 0) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, "Training forward/backward run failed");
  }}

  double total_loss = 0.0;
  if (kTrnLossSlot >= 0) {{
    Real lv = static_cast<Real>(0);
    std::memcpy(&lv, gqc_trn_model_slot_ptr(handle->trn_ctx, static_cast<std::size_t>(kTrnLossSlot)), sizeof(Real));
    total_loss = static_cast<double>(lv);
  }}
  if (output->out_energy && kTrnEnergySlot >= 0) {{
    Real ev = static_cast<Real>(0);
    std::memcpy(&ev, gqc_trn_model_slot_ptr(handle->trn_ctx, static_cast<std::size_t>(kTrnEnergySlot)), sizeof(Real));
    *output->out_energy = static_cast<double>(ev);
  }}
  if (output->out_forces && kTrnForcesSlot >= 0) {{
    std::memcpy(output->out_forces,
                gqc_trn_model_slot_ptr(handle->trn_ctx, static_cast<std::size_t>(kTrnForcesSlot)),
                static_cast<std::size_t>(batch->n_atoms) * 3ULL * sizeof(Real));
  }}

  for (std::size_t idx = 0; idx < target_pids.size(); ++idx) {{
    const int32_t pid = target_pids[idx];
    const auto& b = kParamBindings[pid];
    auto* dst = reinterpret_cast<Real*>(output->grad_ptrs[idx]);
    if (b.trn_grad_slot < 0) {{
      if (config->grad_mode == GQC_MLIP_GRAD_OVERWRITE) {{
        std::memset(dst, 0, static_cast<std::size_t>(b.nbytes));
      }}
      continue;
    }}
    const auto* src = reinterpret_cast<const Real*>(
        gqc_trn_model_slot_ptr(handle->trn_ctx, static_cast<std::size_t>(b.trn_grad_slot)));
    if (config->grad_mode == GQC_MLIP_GRAD_OVERWRITE) {{
      std::memcpy(dst, src, static_cast<std::size_t>(b.nbytes));
    }} else {{
      for (uint64_t j = 0; j < b.numel; ++j) dst[j] += src[j];
    }}
  }}

#if {1 if has_dh else 0}
  if (dh && dh->n_directions > 0 && dh->w_h != 0.0) {{
    int32_t dh_syms[{max(1, len(dh_syms))}] = {{}};
    if (kDhNSym >= 0) dh_syms[kDhNSym] = batch->n_atoms;
    if (kDhESym >= 0) dh_syms[kDhESym] = batch->n_edges;
    if (gqc_dh_model_prepare(handle->dh_ctx, dh_syms, kDhNumSyms) != 0) {{
      return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, "Directional Hessian prepare failed");
    }}
    if (kDhEdgeVecSlot >= 0 && batch->n_edges > 0) {{
      const int crc = copy_checked_slot(
          handle,
          gqc_dh_model_slot_ptr(handle->dh_ctx, static_cast<std::size_t>(kDhEdgeVecSlot)),
          gqc_dh_model_slot_bytes(handle->dh_ctx, static_cast<std::size_t>(kDhEdgeVecSlot)),
          batch->edge_vec,
          static_cast<std::size_t>(batch->n_edges) * 3ULL * sizeof(Real),
          "dh.edge_vec");
      if (crc != GQC_MLIP_TRAIN_OK) return crc;
    }}
    if (kDhDstIdxSlot >= 0 && batch->n_edges > 0) {{
      const int crc = copy_checked_slot(
          handle,
          gqc_dh_model_slot_ptr(handle->dh_ctx, static_cast<std::size_t>(kDhDstIdxSlot)),
          gqc_dh_model_slot_bytes(handle->dh_ctx, static_cast<std::size_t>(kDhDstIdxSlot)),
          batch->dst_idx,
          static_cast<std::size_t>(batch->n_edges) * sizeof(int64_t),
          "dh.dst_idx");
      if (crc != GQC_MLIP_TRAIN_OK) return crc;
    }}
    if (kDhSrcIdxSlot >= 0 && batch->n_edges > 0) {{
      const int crc = copy_checked_slot(
          handle,
          gqc_dh_model_slot_ptr(handle->dh_ctx, static_cast<std::size_t>(kDhSrcIdxSlot)),
          gqc_dh_model_slot_bytes(handle->dh_ctx, static_cast<std::size_t>(kDhSrcIdxSlot)),
          batch->src_idx,
          static_cast<std::size_t>(batch->n_edges) * sizeof(int64_t),
          "dh.src_idx");
      if (crc != GQC_MLIP_TRAIN_OK) return crc;
    }}
    if (kDhDstTypeSlot >= 0) {{
      unsigned char* p = gqc_dh_model_slot_ptr(handle->dh_ctx, static_cast<std::size_t>(kDhDstTypeSlot));
      const std::size_t nb = gqc_dh_model_slot_bytes(handle->dh_ctx, static_cast<std::size_t>(kDhDstTypeSlot));
      if (copy_dst_type_to_slot(p, nb, batch->dst_type, batch->n_atoms) != GQC_MLIP_TRAIN_OK) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, "Failed to bind directional Hessian dst_type");
      }}
    }}
    const Real w_h_dir = static_cast<Real>(dh->w_h / static_cast<double>(dh->n_directions));
    if (kDhInvNSlot >= 0) {{
      std::memcpy(gqc_dh_model_slot_ptr(handle->dh_ctx, static_cast<std::size_t>(kDhInvNSlot)), &inv_n_val, sizeof(Real));
    }}
    if (kDhWHSlot >= 0) {{
      std::memcpy(gqc_dh_model_slot_ptr(handle->dh_ctx, static_cast<std::size_t>(kDhWHSlot)), &w_h_dir, sizeof(Real));
    }}
    const std::size_t edge_stride = static_cast<std::size_t>(batch->n_edges) * 3ULL;
    const std::size_t atom_stride = static_cast<std::size_t>(batch->n_atoms) * 3ULL;
    const auto* tangents_base = reinterpret_cast<const Real*>(dh->edge_tangents);
    const auto* hvp_ref_base = reinterpret_cast<const Real*>(dh->hvp_ref);
    for (int32_t k = 0; k < dh->n_directions; ++k) {{
      if (kDhDEdgeVecSlot >= 0 && batch->n_edges > 0) {{
        const int crc = copy_checked_slot(
            handle,
            gqc_dh_model_slot_ptr(handle->dh_ctx, static_cast<std::size_t>(kDhDEdgeVecSlot)),
            gqc_dh_model_slot_bytes(handle->dh_ctx, static_cast<std::size_t>(kDhDEdgeVecSlot)),
            tangents_base + static_cast<std::size_t>(k) * edge_stride,
            edge_stride * sizeof(Real),
            "dh.d_edge_vec");
        if (crc != GQC_MLIP_TRAIN_OK) return crc;
      }}
      if (kDhHvpRefSlot >= 0) {{
        const int crc = copy_checked_slot(
            handle,
            gqc_dh_model_slot_ptr(handle->dh_ctx, static_cast<std::size_t>(kDhHvpRefSlot)),
            gqc_dh_model_slot_bytes(handle->dh_ctx, static_cast<std::size_t>(kDhHvpRefSlot)),
            hvp_ref_base + static_cast<std::size_t>(k) * atom_stride,
            atom_stride * sizeof(Real),
            "dh.hvp_ref");
        if (crc != GQC_MLIP_TRAIN_OK) return crc;
      }}
      if (gqc_dh_model_run(handle->dh_ctx) != 0) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, "Directional Hessian step failed");
      }}
      if (kDhLossSlot >= 0) {{
        Real lh = static_cast<Real>(0);
        std::memcpy(&lh, gqc_dh_model_slot_ptr(handle->dh_ctx, static_cast<std::size_t>(kDhLossSlot)), sizeof(Real));
        total_loss += static_cast<double>(lh);
      }}
      for (std::size_t idx = 0; idx < target_pids.size(); ++idx) {{
        const int32_t pid = target_pids[idx];
        const auto& b = kParamBindings[pid];
        if (b.dh_grad_slot < 0) continue;
        auto* dst = reinterpret_cast<Real*>(output->grad_ptrs[idx]);
        const auto* src = reinterpret_cast<const Real*>(
            gqc_dh_model_slot_ptr(handle->dh_ctx, static_cast<std::size_t>(b.dh_grad_slot)));
        for (uint64_t j = 0; j < b.numel; ++j) dst[j] += src[j];
      }}
    }}
  }}
#endif

  if (output->out_loss) *output->out_loss = total_loss;
  handle->train_step_calls += 1ULL;
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_get_param(
    gqc_mlip_train_handle_t handle,
    int32_t param_id,
    void* out_data,
    uint64_t out_nbytes,
    int32_t out_on_device,
    void* cuda_stream) {{
  (void)cuda_stream;
  if (!handle) return set_error(nullptr, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "handle is NULL");
  if (out_on_device != 0) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_UNSUPPORTED, "CPU backend requires host output buffer");
  }}
  if (param_id < 0 || param_id >= kNumParams) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_BAD_PARAM_ID, "param_id out of range");
  }}
  const auto& b = kParamBindings[param_id];
  if (out_nbytes != b.nbytes) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_SIZE_MISMATCH, "out_nbytes mismatch");
  }}
  if (b.nbytes > 0ULL && !out_data) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "out_data is NULL");
  }}
  if (b.nbytes > 0ULL) {{
    std::memcpy(out_data, handle->all_params.data() + b.all_offset, static_cast<std::size_t>(b.nbytes));
  }}
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_update_params(
    gqc_mlip_train_handle_t handle,
    const gqc_mlip_param_update_t* updates,
    int32_t n_updates,
    void* cuda_stream) {{
  (void)cuda_stream;
  if (!handle) return set_error(nullptr, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "handle is NULL");
  if (!updates || n_updates <= 0) {{
    handle->rejected_updates += 1ULL;
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "updates must be non-empty");
  }}

  // Phase 1: Validate EVERY entry before mutating any active weight.
  std::vector<uint8_t> seen(static_cast<std::size_t>(kNumParams), 0);
  std::vector<std::vector<uint8_t>> staged(static_cast<std::size_t>(n_updates));
  for (int32_t i = 0; i < n_updates; ++i) {{
    const auto& u = updates[i];
    if (u.struct_size != static_cast<uint32_t>(sizeof(gqc_mlip_param_update_t))) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Update struct_size mismatch");
    }}
    if (u.data_on_device != 0) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_UNSUPPORTED, "CPU backend requires host update data");
    }}
    if (u.param_id < 0 || u.param_id >= kNumParams) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_BAD_PARAM_ID, "Update param_id out of range");
    }}
    const auto& desc = kParamDescs[u.param_id];
    if (!desc.is_trainable) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_FROZEN_PARAM, "Cannot update frozen parameter");
    }}
    if (seen[static_cast<std::size_t>(u.param_id)]) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Duplicate param_id in update batch");
    }}
    seen[static_cast<std::size_t>(u.param_id)] = 1;
    if (u.dtype != desc.dtype) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_DTYPE_MISMATCH, "Update dtype mismatch");
    }}
    if (u.ndim != desc.ndim) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_SHAPE_MISMATCH, "Update ndim mismatch");
    }}
    if (desc.ndim > 0) {{
      if (!u.shape) {{
        handle->rejected_updates += 1ULL;
        return set_error(handle, GQC_MLIP_TRAIN_ERR_SHAPE_MISMATCH, "Update shape pointer is NULL");
      }}
      for (int32_t d = 0; d < desc.ndim; ++d) {{
        if (u.shape[d] != desc.shape[d]) {{
          handle->rejected_updates += 1ULL;
          return set_error(handle, GQC_MLIP_TRAIN_ERR_SHAPE_MISMATCH, "Update shape mismatch");
        }}
      }}
    }}
    if (u.nbytes != desc.nbytes) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_SIZE_MISMATCH, "Update nbytes mismatch");
    }}
    if (desc.nbytes > 0ULL && !u.data) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Update data pointer is NULL");
    }}
    staged[static_cast<std::size_t>(i)].resize(static_cast<std::size_t>(desc.nbytes));
    if (desc.nbytes > 0ULL) {{
      std::memcpy(staged[static_cast<std::size_t>(i)].data(), u.data, static_cast<std::size_t>(desc.nbytes));
      if (!check_all_finite(staged[static_cast<std::size_t>(i)].data(), desc.numel)) {{
        handle->rejected_updates += 1ULL;
        return set_error(handle, GQC_MLIP_TRAIN_ERR_NON_FINITE, "Rejected non-finite parameter value");
      }}
    }}
  }}

  // Phase 2: Atomic commit across a candidate parameter buffer and all sub-runtimes.
  std::vector<uint8_t> next_params = handle->all_params;
  for (int32_t i = 0; i < n_updates; ++i) {{
    const auto& b = kParamBindings[updates[i].param_id];
    if (b.nbytes > 0ULL) {{
      std::memcpy(next_params.data() + b.all_offset,
                  staged[static_cast<std::size_t>(i)].data(),
                  static_cast<std::size_t>(b.nbytes));
    }}
  }}
  const int sync_rc = sync_trainable_params_to_runtimes(handle, next_params);
  if (sync_rc != GQC_MLIP_TRAIN_OK) {{
    const std::string orig_err = handle->last_error;
    (void)sync_trainable_params_to_runtimes(handle, handle->all_params);
    handle->last_error = orig_err;
    g_last_error = orig_err;
    handle->rejected_updates += 1ULL;
    return sync_rc;
  }}
  handle->all_params = std::move(next_params);
  handle->weight_generation += 1ULL;
  handle->weight_updates += 1ULL;
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_export_weights_buffer(
    gqc_mlip_train_handle_t handle,
    void* out_buf,
    uint64_t buf_nbytes,
    uint64_t* out_written_bytes) {{
  if (!handle) return set_error(nullptr, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "handle is NULL");
  if (out_written_bytes) *out_written_bytes = kSnapshotBytes;
  if (!out_buf || buf_nbytes < kSnapshotBytes) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_BUFFER_TOO_SMALL, "Export buffer too small");
  }}
  auto* dst = reinterpret_cast<uint8_t*>(out_buf);
  std::memcpy(dst, "GQC_MWS1", 8);
  write_le<uint32_t>(dst + 8, 1u);
  write_le<uint32_t>(dst + 12, static_cast<uint32_t>(kNumTrainable));
  write_le<uint64_t>(dst + 16, kSchemaHash);
  write_le<uint64_t>(dst + 24, kTrainableBytes);
  uint8_t* payload = dst + {WEIGHT_SNAPSHOT_HEADER_SIZE};
  for (int32_t i = 0; i < kNumParams; ++i) {{
    const auto& b = kParamBindings[i];
    if (!b.is_trainable || b.nbytes == 0ULL) continue;
    std::memcpy(payload + b.trainable_offset,
                handle->all_params.data() + b.all_offset,
                static_cast<std::size_t>(b.nbytes));
  }}
  const uint64_t cksum = fnv1a64(payload, static_cast<std::size_t>(kTrainableBytes));
  write_le<uint64_t>(dst + 32, cksum);
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_load_weights_buffer(
    gqc_mlip_train_handle_t handle,
    const void* buf,
    uint64_t buf_nbytes,
    void* cuda_stream) {{
  (void)cuda_stream;
  if (!handle) return set_error(nullptr, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "handle is NULL");
  if (!buf || buf_nbytes != kSnapshotBytes) {{
    handle->rejected_updates += 1ULL;
    return set_error(handle, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weight snapshot buffer size mismatch");
  }}
  const auto* src = reinterpret_cast<const uint8_t*>(buf);
  if (std::memcmp(src, "GQC_MWS1", 8) != 0) {{
    handle->rejected_updates += 1ULL;
    return set_error(handle, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Invalid weight snapshot magic");
  }}
  const uint32_t ver = read_le<uint32_t>(src + 8);
  const uint32_t n_tr = read_le<uint32_t>(src + 12);
  const uint64_t shash = read_le<uint64_t>(src + 16);
  const uint64_t pbytes = read_le<uint64_t>(src + 24);
  const uint64_t cksum = read_le<uint64_t>(src + 32);
  if (ver != 1u || static_cast<int32_t>(n_tr) != kNumTrainable ||
      shash != kSchemaHash || pbytes != kTrainableBytes) {{
    handle->rejected_updates += 1ULL;
    return set_error(handle, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weight snapshot schema mismatch");
  }}
  const uint8_t* payload = src + {WEIGHT_SNAPSHOT_HEADER_SIZE};
  if (fnv1a64(payload, static_cast<std::size_t>(kTrainableBytes)) != cksum) {{
    handle->rejected_updates += 1ULL;
    return set_error(handle, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weight snapshot checksum mismatch");
  }}
  for (int32_t i = 0; i < kNumParams; ++i) {{
    const auto& b = kParamBindings[i];
    if (!b.is_trainable || b.nbytes == 0ULL) continue;
    if (!check_all_finite(payload + b.trainable_offset, b.numel)) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_NON_FINITE, "Weight snapshot contains non-finite values");
    }}
  }}
  std::vector<uint8_t> next_params = handle->all_params;
  for (int32_t i = 0; i < kNumParams; ++i) {{
    const auto& b = kParamBindings[i];
    if (!b.is_trainable || b.nbytes == 0ULL) continue;
    std::memcpy(next_params.data() + b.all_offset,
                payload + b.trainable_offset,
                static_cast<std::size_t>(b.nbytes));
  }}
  const int sync_rc = sync_trainable_params_to_runtimes(handle, next_params);
  if (sync_rc != GQC_MLIP_TRAIN_OK) {{
    const std::string orig_err = handle->last_error;
    (void)sync_trainable_params_to_runtimes(handle, handle->all_params);
    handle->last_error = orig_err;
    g_last_error = orig_err;
    handle->rejected_updates += 1ULL;
    return sync_rc;
  }}
  handle->all_params = std::move(next_params);
  handle->weight_generation += 1ULL;
  handle->weight_updates += 1ULL;
  return GQC_MLIP_TRAIN_OK;
}}

const char* gqc_mlip_train_last_error(gqc_mlip_train_handle_t handle) {{
  if (handle && !handle->last_error.empty()) return handle->last_error.c_str();
  return g_last_error.c_str();
}}

}}  // extern "C"
"""


def build_train_cuda_bridge(
    *,
    model_id: str,
    architecture: str,
    precision_mode: str,
    float_dtype: str,
    param_schema: typing.Sequence[dict[str, typing.Any]],
    schema_hash: int,
    initial_weights_bytes: int,
    initial_weights_sha256: str,
    inf_manifest: dict[str, typing.Any],
    trn_manifest: dict[str, typing.Any],
    grad_map: typing.Mapping[str, str],
    dh_manifest: dict[str, typing.Any] | None = None,
    dh_grad_map: typing.Mapping[str, str] | None = None,
    io_names: typing.Mapping[str, str] | None = None,
) -> str:
    """Emit the standalone CUDA C++17 implementation of ``mlip_train.h`` with CUDA Graph LRU caching."""
    names = _resolve_io_names(io_names)
    real_t = _c_real_type(float_dtype)
    dtype_enum = _dtype_enum_expr(float_dtype)
    has_dh = dh_manifest is not None

    inf_in = inf_manifest["dynamic_inputs"]
    inf_out = inf_manifest["outputs"]
    inf_syms = list(inf_manifest["symbol_order"])

    trn_in = trn_manifest["dynamic_inputs"]
    trn_out = trn_manifest["outputs"]
    trn_syms = list(trn_manifest["symbol_order"])

    dh_in = dh_manifest["dynamic_inputs"] if dh_manifest is not None else {}
    dh_out = dh_manifest["outputs"] if dh_manifest is not None else {}
    dh_syms = list(dh_manifest["symbol_order"]) if dh_manifest is not None else []

    dst_type_nm = names["dst_type"]
    has_dst_type = (dst_type_nm in inf_in) or (dst_type_nm in trn_in)
    dst_type_is_i32 = (
        dst_type_nm in inf_in and inf_in[dst_type_nm]["dtype"] == "int32"
    ) or (dst_type_nm in trn_in and trn_in[dst_type_nm]["dtype"] == "int32")

    desc_rows, bind_rows, all_params_bytes, trainable_bytes = _emit_param_table_cpp(
        param_schema,
        inf_dyn_in=inf_in,
        trn_dyn_in=trn_in,
        trn_outs=trn_out,
        dh_dyn_in=dh_in if has_dh else None,
        dh_outs=dh_out if has_dh else None,
        grad_map=grad_map,
        dh_grad_map=dh_grad_map,
        grad_location_enum="GQC_MLIP_MEM_DEVICE",
    )

    n_params = len(param_schema)
    n_trainable = sum(1 for p in param_schema if p["is_trainable"])
    n_frozen = n_params - n_trainable
    snapshot_bytes = WEIGHT_SNAPSHOT_HEADER_SIZE + trainable_bytes
    static_scratch_bytes = (
        int(inf_manifest.get("static_arena_bytes", 0))
        + int(trn_manifest.get("static_arena_bytes", 0))
        + (int(dh_manifest.get("static_arena_bytes", 0)) if dh_manifest else 0)
        + all_params_bytes
    )

    caps_flags = (
        "(GQC_MLIP_TRAIN_CAP_EF_TRAIN | GQC_MLIP_TRAIN_CAP_INFERENCE | "
        "GQC_MLIP_TRAIN_CAP_MUTABLE_WEIGHTS | GQC_MLIP_TRAIN_CAP_GRAD_OVERWRITE | "
        "GQC_MLIP_TRAIN_CAP_GRAD_ACCUMULATE | GQC_MLIP_TRAIN_CAP_CUDA_GRAPH | "
        "GQC_MLIP_TRAIN_CAP_WEIGHT_SERIALIZE | GQC_MLIP_TRAIN_CAP_CONTEXT_ISOLATION"
        + (" | GQC_MLIP_TRAIN_CAP_DIRECTIONAL_HESSIAN" if has_dh else "")
        + ")"
    )

    dh_decls = (
        """
extern "C" {
void* gqc_dh_rt_create();
void gqc_dh_rt_destroy(void*);
size_t gqc_dh_rt_weights_bytes();
int gqc_dh_rt_load_weights(void*, const void*, size_t);
int gqc_dh_rt_prepare(void*, const int64_t*, int);
void* gqc_dh_rt_slot_ptr(void*, int);
size_t gqc_dh_rt_slot_bytes(void*, int);
int gqc_dh_rt_eval(void*, void*);
const void* gqc_dh_rt_dyn_arena(void*);
uint64_t gqc_dh_rt_dyn_ver(void*);
const void* gqc_dh_rt_static_arena(void*);
int gqc_dh_rt_last_error(void*);
}
"""
        if has_dh
        else ""
    )

    return f"""// Auto-generated Generative Compiler Native MLIP Training CUDA C ABI Bridge.
// Zero Python / PyTorch / optimizer runtime dependencies.
#include <generative_compiler/c_api/mlip_train.h>

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

extern "C" {{
void* gqc_inf_rt_create();
void gqc_inf_rt_destroy(void*);
size_t gqc_inf_rt_weights_bytes();
int gqc_inf_rt_load_weights(void*, const void*, size_t);
int gqc_inf_rt_prepare(void*, const int64_t*, int);
void* gqc_inf_rt_slot_ptr(void*, int);
size_t gqc_inf_rt_slot_bytes(void*, int);
int gqc_inf_rt_eval(void*, void*);
const void* gqc_inf_rt_dyn_arena(void*);
uint64_t gqc_inf_rt_dyn_ver(void*);
const void* gqc_inf_rt_static_arena(void*);
int gqc_inf_rt_last_error(void*);

void* gqc_trn_rt_create();
void gqc_trn_rt_destroy(void*);
size_t gqc_trn_rt_weights_bytes();
int gqc_trn_rt_load_weights(void*, const void*, size_t);
int gqc_trn_rt_prepare(void*, const int64_t*, int);
void* gqc_trn_rt_slot_ptr(void*, int);
size_t gqc_trn_rt_slot_bytes(void*, int);
int gqc_trn_rt_eval(void*, void*);
const void* gqc_trn_rt_dyn_arena(void*);
uint64_t gqc_trn_rt_dyn_ver(void*);
const void* gqc_trn_rt_static_arena(void*);
int gqc_trn_rt_last_error(void*);
}}
{dh_decls}

namespace {{

using Real = {real_t};

static constexpr int32_t kFloatDtype = {dtype_enum};
static constexpr int32_t kNumParams = {n_params};
static constexpr int32_t kNumTrainable = {n_trainable};
static constexpr int32_t kHasDstType = {1 if has_dst_type else 0};
static constexpr int32_t kDstTypeIsI32 = {1 if dst_type_is_i32 else 0};
static constexpr int32_t kHasDirectionalHessian = {1 if has_dh else 0};
static constexpr uint64_t kSchemaHash = {schema_hash}ULL;
static constexpr uint64_t kAllParamsBytes = {all_params_bytes}ULL;
static constexpr uint64_t kTrainableBytes = {trainable_bytes}ULL;
static constexpr uint64_t kSnapshotBytes = {snapshot_bytes}ULL;

static constexpr int kInfNumSyms = {len(inf_syms)};
static constexpr int kInfNSym = {_sym_index(inf_syms, "N")};
static constexpr int kInfESym = {_sym_index(inf_syms, "E")};
static constexpr int kTrnNumSyms = {len(trn_syms)};
static constexpr int kTrnNSym = {_sym_index(trn_syms, "N")};
static constexpr int kTrnESym = {_sym_index(trn_syms, "E")};
static constexpr int kDhNumSyms = {len(dh_syms)};
static constexpr int kDhNSym = {_sym_index(dh_syms, "N")};
static constexpr int kDhESym = {_sym_index(dh_syms, "E")};

static constexpr int kInfEdgeVecSlot = {_slot_of(inf_in, names["edge_vec"])};
static constexpr int kInfDstIdxSlot = {_slot_of(inf_in, names["dst_idx"])};
static constexpr int kInfSrcIdxSlot = {_slot_of(inf_in, names["src_idx"])};
static constexpr int kInfDstTypeSlot = {_slot_of(inf_in, names["dst_type"])};
static constexpr int kInfEnergySlot = {_slot_of(inf_out, "energy")};
static constexpr int kInfForcesSlot = {_slot_of(inf_out, "forces")};

static constexpr int kTrnEdgeVecSlot = {_slot_of(trn_in, names["edge_vec"])};
static constexpr int kTrnDstIdxSlot = {_slot_of(trn_in, names["dst_idx"])};
static constexpr int kTrnSrcIdxSlot = {_slot_of(trn_in, names["src_idx"])};
static constexpr int kTrnDstTypeSlot = {_slot_of(trn_in, names["dst_type"])};
static constexpr int kTrnERefSlot = {_slot_of(trn_in, names["e_ref"])};
static constexpr int kTrnFRefSlot = {_slot_of(trn_in, names["f_ref"])};
static constexpr int kTrnInvNSlot = {_slot_of(trn_in, names["inv_n"])};
static constexpr int kTrnWESlot = {_slot_of(trn_in, names["w_e"])};
static constexpr int kTrnWFSlot = {_slot_of(trn_in, names["w_f"])};
static constexpr int kTrnLossSlot = {_slot_of(trn_out, "loss")};
static constexpr int kTrnEnergySlot = {_slot_of(trn_out, "energy")};
static constexpr int kTrnForcesSlot = {_slot_of(trn_out, "forces")};

static constexpr int kDhEdgeVecSlot = {_slot_of(dh_in, names["edge_vec"])};
static constexpr int kDhDEdgeVecSlot = {_slot_of(dh_in, names["d_edge_vec"])};
static constexpr int kDhDstIdxSlot = {_slot_of(dh_in, names["dst_idx"])};
static constexpr int kDhSrcIdxSlot = {_slot_of(dh_in, names["src_idx"])};
static constexpr int kDhDstTypeSlot = {_slot_of(dh_in, names["dst_type"])};
static constexpr int kDhHvpRefSlot = {_slot_of(dh_in, names["hvp_ref"])};
static constexpr int kDhInvNSlot = {_slot_of(dh_in, names["inv_n"])};
static constexpr int kDhWHSlot = {_slot_of(dh_in, names["w_h"])};
static constexpr int kDhLossSlot = {_slot_of(dh_out, "loss_h")};

__global__ void __launch_bounds__(256) gqc_train_add_vec_kernel(
    Real* __restrict__ dst, const Real* __restrict__ src, uint64_t n) {{
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] += src[idx];
}}

__global__ void __launch_bounds__(256) gqc_train_cast_i64_to_i32_kernel(
    int32_t* __restrict__ dst, const int64_t* __restrict__ src, int32_t n) {{
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = static_cast<int32_t>(src[idx]);
}}

struct ParamBinding {{
  uint64_t all_offset;
  uint64_t trainable_offset;
  uint64_t nbytes;
  uint64_t numel;
  int inf_slot;
  int trn_slot;
  int trn_grad_slot;
  int dh_slot;
  int dh_grad_slot;
  int is_trainable;
}};

struct GraphCacheEntry {{
  cudaGraphExec_t exec = nullptr;
  int32_t n_atoms = -1;
  int32_t n_edges = -1;
  const void* dyn_arena = nullptr;
  uint64_t dyn_ver = 0;
  const void* static_arena = nullptr;
  uint64_t lru_tick = 0;
}};

static const gqc_mlip_param_desc_t kParamDescs[{max(1, n_params)}] = {{
{desc_rows if desc_rows else "  {}"}
}};

static const ParamBinding kParamBindings[{max(1, n_params)}] = {{
{bind_rows if bind_rows else "  {0ULL, 0ULL, 0ULL, 0ULL, -1, -1, -1, -1, -1, 0}"}
}};

static const gqc_mlip_train_capabilities_t kCapabilities = {{
  static_cast<uint32_t>(sizeof(gqc_mlip_train_capabilities_t)),
  GQC_MLIP_TRAIN_ABI_VERSION,
  GQC_MLIP_TRAIN_BACKEND_CUDA,
  {caps_flags},
  kFloatDtype,
  kNumParams,
  kNumTrainable,
  {n_frozen},
  kHasDstType,
  kHasDirectionalHessian,
  "{_escape_c_str(model_id)}",
  "{_escape_c_str(architecture)}",
  "{_escape_c_str(precision_mode)}",
  {initial_weights_bytes}ULL,
  "{_escape_c_str(initial_weights_sha256)}",
  kSnapshotBytes,
  {static_scratch_bytes}ULL
}};

static thread_local std::string g_last_error;

static uint64_t fnv1a64(const uint8_t* data, std::size_t n) {{
  uint64_t h = 0xCBF29CE484222325ULL;
  for (std::size_t i = 0; i < n; ++i) {{
    h ^= static_cast<uint64_t>(data[i]);
    h *= 0x100000001B3ULL;
  }}
  return h;
}}

static bool check_all_finite(const uint8_t* raw, uint64_t numel) {{
  const auto* vals = reinterpret_cast<const Real*>(raw);
  for (uint64_t i = 0; i < numel; ++i) {{
    if (!std::isfinite(vals[i])) return false;
  }}
  return true;
}}

template <typename T>
static void write_le(uint8_t* dst, T v) {{
  std::memcpy(dst, &v, sizeof(T));
}}

template <typename T>
static T read_le(const uint8_t* src) {{
  T v;
  std::memcpy(&v, src, sizeof(T));
  return v;
}}

static std::string resolve_default_weights_path() {{
  Dl_info info = {{}};
  if (dladdr(reinterpret_cast<const void*>(&gqc_mlip_train_get_capabilities), &info) != 0 &&
      info.dli_fname != nullptr) {{
    std::string so_path(info.dli_fname);
    const std::size_t dot = so_path.rfind('.');
    if (dot != std::string::npos) {{
      return so_path.substr(0, dot) + ".weights.bin";
    }}
    return so_path + ".weights.bin";
  }}
  return std::string("{_escape_c_str(model_id)}.weights.bin");
}}

static int set_error(gqc_mlip_train_context_t* ctx, int code, const std::string& msg);

}}  // namespace

struct gqc_mlip_train_context_t {{
  static constexpr int kMaxGraphCache = 8;
  void* inf_ctx = nullptr;
  void* trn_ctx = nullptr;
  void* dh_ctx = nullptr;
  cudaStream_t own_stream = nullptr;
  std::vector<uint8_t> all_params;
  std::vector<uint8_t> inf_blob;
  std::vector<uint8_t> trn_blob;
  std::vector<uint8_t> dh_blob;
  std::vector<Real> host_grad_scratch;
  std::vector<int32_t> host_dst_type_i32;
  Real h_scalars[4] = {{}};
  Real h_dh_scalars[2] = {{}};
  Real h_loss_out = static_cast<Real>(0);
  Real h_energy_out = static_cast<Real>(0);
  Real h_dh_loss_out = static_cast<Real>(0);
  GraphCacheEntry inf_graphs[kMaxGraphCache];
  GraphCacheEntry trn_graphs[kMaxGraphCache];
  uint64_t graph_lru_clock = 0;
  bool inf_warmed = false;
  bool trn_warmed = false;
  uint64_t weight_generation = 0;
  uint64_t inference_calls = 0;
  uint64_t train_step_calls = 0;
  uint64_t weight_updates = 0;
  uint64_t rejected_updates = 0;
  uint64_t cuda_graph_captures = 0;
  uint64_t cuda_graph_replays = 0;
  std::string last_error;
}};

namespace {{

static int set_error(gqc_mlip_train_context_t* ctx, int code, const std::string& msg) {{
  g_last_error = msg;
  if (ctx) ctx->last_error = msg;
  return code;
}}

static cudaStream_t select_stream(gqc_mlip_train_context_t* ctx, void* cuda_stream) {{
  return cuda_stream ? static_cast<cudaStream_t>(cuda_stream) : ctx->own_stream;
}}

static void clear_graph_cache(GraphCacheEntry* entries, int count) {{
  for (int i = 0; i < count; ++i) {{
    if (entries[i].exec != nullptr) {{
      cudaGraphExecDestroy(entries[i].exec);
      entries[i].exec = nullptr;
    }}
    entries[i].n_atoms = -1;
    entries[i].n_edges = -1;
    entries[i].dyn_arena = nullptr;
    entries[i].dyn_ver = 0;
    entries[i].static_arena = nullptr;
    entries[i].lru_tick = 0;
  }}
}}

static int sync_trainable_params_to_runtimes(
    gqc_mlip_train_context_t* ctx, const std::vector<uint8_t>& param_bytes, cudaStream_t stream) {{
  for (int32_t i = 0; i < kNumParams; ++i) {{
    const auto& b = kParamBindings[i];
    if (!b.is_trainable || b.nbytes == 0ULL) continue;
    const uint8_t* src = param_bytes.data() + b.all_offset;
    if (b.inf_slot >= 0) {{
      void* dst = gqc_inf_rt_slot_ptr(ctx->inf_ctx, b.inf_slot);
      if (!dst || gqc_inf_rt_slot_bytes(ctx->inf_ctx, b.inf_slot) != b.nbytes) {{
        return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, "CUDA inference parameter slot mismatch");
      }}
      const cudaError_t cerr = cudaMemcpyAsync(
          dst, src, static_cast<size_t>(b.nbytes), cudaMemcpyHostToDevice, stream);
      if (cerr != cudaSuccess) {{
        return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
      }}
    }}
    if (b.trn_slot >= 0) {{
      void* dst = gqc_trn_rt_slot_ptr(ctx->trn_ctx, b.trn_slot);
      if (!dst || gqc_trn_rt_slot_bytes(ctx->trn_ctx, b.trn_slot) != b.nbytes) {{
        return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, "CUDA training parameter slot mismatch");
      }}
      const cudaError_t cerr = cudaMemcpyAsync(
          dst, src, static_cast<size_t>(b.nbytes), cudaMemcpyHostToDevice, stream);
      if (cerr != cudaSuccess) {{
        return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
      }}
    }}
    if (kHasDirectionalHessian && ctx->dh_ctx && b.dh_slot >= 0) {{
#if {1 if has_dh else 0}
      void* dst = gqc_dh_rt_slot_ptr(ctx->dh_ctx, b.dh_slot);
      if (!dst || gqc_dh_rt_slot_bytes(ctx->dh_ctx, b.dh_slot) != b.nbytes) {{
        return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, "CUDA directional Hessian parameter slot mismatch");
      }}
      const cudaError_t cerr = cudaMemcpyAsync(
          dst, src, static_cast<size_t>(b.nbytes), cudaMemcpyHostToDevice, stream);
      if (cerr != cudaSuccess) {{
        return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
      }}
#endif
    }}
  }}
  const cudaError_t serr = cudaStreamSynchronize(stream);
  if (serr != cudaSuccess) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(serr));
  }}
  return GQC_MLIP_TRAIN_OK;
}}

static int upload_checked_slot(
    gqc_mlip_train_context_t* ctx,
    void* dst_ptr,
    size_t slot_bytes,
    const void* src,
    size_t expected_bytes,
    cudaMemcpyKind kind,
    cudaStream_t stream,
    const char* label) {{
  if (expected_bytes == 0ULL) return GQC_MLIP_TRAIN_OK;
  if (!dst_ptr || slot_bytes != expected_bytes) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, std::string("CUDA slot size mismatch for ") + label);
  }}
  const cudaError_t cerr = cudaMemcpyAsync(dst_ptr, src, expected_bytes, kind, stream);
  if (cerr != cudaSuccess) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
  }}
  return GQC_MLIP_TRAIN_OK;
}}

static int upload_dst_type_slot(
    gqc_mlip_train_context_t* ctx,
    void* dst_ptr,
    size_t slot_bytes,
    const int64_t* dst_type,
    int32_t n_atoms,
    int32_t inputs_on_device,
    cudaStream_t stream) {{
  if (n_atoms <= 0) return GQC_MLIP_TRAIN_OK;
  if (!dst_ptr) return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, "NULL dst_type slot");
  if (kDstTypeIsI32) {{
    if (slot_bytes != static_cast<size_t>(n_atoms) * sizeof(int32_t)) {{
      return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, "dst_type slot size mismatch");
    }}
    if (inputs_on_device) {{
      const int blocks = (n_atoms + 255) / 256;
      gqc_train_cast_i64_to_i32_kernel<<<blocks, 256, 0, stream>>>(
          static_cast<int32_t*>(dst_ptr), dst_type, n_atoms);
      const cudaError_t kerr = cudaGetLastError();
      if (kerr != cudaSuccess) {{
        return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(kerr));
      }}
    }} else {{
      ctx->host_dst_type_i32.resize(static_cast<size_t>(n_atoms));
      for (int32_t i = 0; i < n_atoms; ++i) {{
        ctx->host_dst_type_i32[static_cast<size_t>(i)] = static_cast<int32_t>(dst_type[i]);
      }}
      const cudaError_t cerr = cudaMemcpyAsync(
          dst_ptr, ctx->host_dst_type_i32.data(), slot_bytes, cudaMemcpyHostToDevice, stream);
      if (cerr != cudaSuccess) {{
        return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
      }}
    }}
  }} else {{
    if (slot_bytes != static_cast<size_t>(n_atoms) * sizeof(int64_t)) {{
      return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, "dst_type slot size mismatch");
    }}
    const cudaMemcpyKind kind = inputs_on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    const cudaError_t cerr = cudaMemcpyAsync(dst_ptr, dst_type, slot_bytes, kind, stream);
    if (cerr != cudaSuccess) {{
      return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
    }}
  }}
  return GQC_MLIP_TRAIN_OK;
}}

static int validate_batch(
    gqc_mlip_train_context_t* ctx, const gqc_mlip_train_edge_batch_t* batch) {{
  if (!batch) return set_error(ctx, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "batch is NULL");
  if (batch->struct_size != static_cast<uint32_t>(sizeof(gqc_mlip_train_edge_batch_t))) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "batch struct_size mismatch");
  }}
  if (batch->float_dtype != 0 && batch->float_dtype != kFloatDtype) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_DTYPE_MISMATCH, "batch float_dtype mismatch");
  }}
  if (batch->n_atoms <= 0 || batch->n_edges < 0) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Invalid n_atoms or n_edges");
  }}
  if (batch->n_edges > 0 && (!batch->edge_vec || !batch->dst_idx || !batch->src_idx)) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "edge_vec/dst_idx/src_idx required when n_edges > 0");
  }}
  if (kHasDstType && !batch->dst_type) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "dst_type is required by this model");
  }}
  if (!batch->inputs_on_device) {{
    for (int32_t e = 0; e < batch->n_edges; ++e) {{
      if (batch->dst_idx[e] < 0 || batch->dst_idx[e] >= batch->n_atoms ||
          batch->src_idx[e] < 0 || batch->src_idx[e] >= batch->n_atoms) {{
        return set_error(ctx, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Edge index out of range [0, n_atoms)");
      }}
    }}
  }}
  return GQC_MLIP_TRAIN_OK;
}}

using EvalFn = int (*)(void*, void*);

static int run_with_graph_cache(
    gqc_mlip_train_context_t* ctx,
    void* rt_ctx,
    EvalFn eval_fn,
    GraphCacheEntry* cache,
    bool& warmed,
    int32_t n_atoms,
    int32_t n_edges,
    const void* dyn_arena,
    uint64_t dyn_ver,
    const void* static_arena,
    cudaStream_t stream) {{
  // Warm up cuBLAS once before attempting CUDA Graph capture.
  if (!warmed) {{
    if (eval_fn(rt_ctx, static_cast<void*>(stream)) != 0) {{
      return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, "CUDA warmup eval failed");
    }}
    const cudaError_t kerr = cudaGetLastError();
    if (kerr != cudaSuccess) {{
      return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(kerr));
    }}
    warmed = true;
    return GQC_MLIP_TRAIN_OK;
  }}

  int hit = -1;
  for (int i = 0; i < gqc_mlip_train_context_t::kMaxGraphCache; ++i) {{
    const auto& ge = cache[i];
    if (ge.exec != nullptr && ge.n_atoms == n_atoms && ge.n_edges == n_edges &&
        ge.dyn_arena == dyn_arena && ge.dyn_ver == dyn_ver &&
        ge.static_arena == static_arena) {{
      hit = i;
      break;
    }}
  }}
  if (hit >= 0) {{
    cache[hit].lru_tick = ++ctx->graph_lru_clock;
    const cudaError_t lerr = cudaGraphLaunch(cache[hit].exec, stream);
    if (lerr != cudaSuccess) {{
      return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(lerr));
    }}
    ctx->cuda_graph_replays += 1ULL;
    return GQC_MLIP_TRAIN_OK;
  }}

  // Select LRU slot for new graph capture.
  int slot = 0;
  uint64_t best_tick = UINT64_MAX;
  for (int i = 0; i < gqc_mlip_train_context_t::kMaxGraphCache; ++i) {{
    if (cache[i].exec == nullptr) {{
      slot = i;
      break;
    }}
    if (cache[i].lru_tick < best_tick) {{
      best_tick = cache[i].lru_tick;
      slot = i;
    }}
  }}
  if (cache[slot].exec != nullptr) {{
    cudaGraphExecDestroy(cache[slot].exec);
    cache[slot].exec = nullptr;
  }}

  cudaGraph_t graph = nullptr;
  const cudaError_t berr = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
  if (berr == cudaSuccess) {{
    const int erc = eval_fn(rt_ctx, static_cast<void*>(stream));
    const cudaError_t eerr = cudaStreamEndCapture(stream, &graph);
    if (erc == 0 && eerr == cudaSuccess && graph != nullptr) {{
      const cudaError_t ierr = cudaGraphInstantiate(&cache[slot].exec, graph, nullptr, nullptr, 0);
      cudaGraphDestroy(graph);
      if (ierr == cudaSuccess && cache[slot].exec != nullptr) {{
        cache[slot].n_atoms = n_atoms;
        cache[slot].n_edges = n_edges;
        cache[slot].dyn_arena = dyn_arena;
        cache[slot].dyn_ver = dyn_ver;
        cache[slot].static_arena = static_arena;
        cache[slot].lru_tick = ++ctx->graph_lru_clock;
        ctx->cuda_graph_captures += 1ULL;
        const cudaError_t lerr = cudaGraphLaunch(cache[slot].exec, stream);
        if (lerr != cudaSuccess) {{
          return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(lerr));
        }}
        return GQC_MLIP_TRAIN_OK;
      }}
    }} else if (graph != nullptr) {{
      cudaGraphDestroy(graph);
    }}
  }}

  // Clear any sticky error from a failed stream capture before eager fallback.
  (void)cudaGetLastError();
  // Fallback to eager launch if stream capture is unavailable on this stream.
  if (eval_fn(rt_ctx, static_cast<void*>(stream)) != 0) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, "CUDA eager eval failed");
  }}
  const cudaError_t kerr = cudaGetLastError();
  if (kerr != cudaSuccess) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(kerr));
  }}
  return GQC_MLIP_TRAIN_OK;
}}

static int init_subruntimes_from_blobs(gqc_mlip_train_context_t* ctx) {{
  const cudaError_t serr = cudaStreamCreateWithFlags(&ctx->own_stream, cudaStreamNonBlocking);
  if (serr != cudaSuccess) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(serr));
  }}
  ctx->inf_ctx = gqc_inf_rt_create();
  ctx->trn_ctx = gqc_trn_rt_create();
  if (!ctx->inf_ctx || !ctx->trn_ctx) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, "Failed to create CUDA sub-runtime contexts");
  }}
  if (gqc_inf_rt_load_weights(
          ctx->inf_ctx,
          ctx->inf_blob.empty() ? nullptr : ctx->inf_blob.data(),
          ctx->inf_blob.size()) != 0) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Failed to load CUDA inference frozen weights");
  }}
  if (gqc_trn_rt_load_weights(
          ctx->trn_ctx,
          ctx->trn_blob.empty() ? nullptr : ctx->trn_blob.data(),
          ctx->trn_blob.size()) != 0) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Failed to load CUDA training frozen weights");
  }}
#if {1 if has_dh else 0}
  ctx->dh_ctx = gqc_dh_rt_create();
  if (!ctx->dh_ctx) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_RUNTIME, "Failed to create CUDA directional Hessian context");
  }}
  if (gqc_dh_rt_load_weights(
          ctx->dh_ctx,
          ctx->dh_blob.empty() ? nullptr : ctx->dh_blob.data(),
          ctx->dh_blob.size()) != 0) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Failed to load CUDA directional Hessian frozen weights");
  }}
#else
  if (!ctx->dh_blob.empty()) {{
    return set_error(ctx, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Unexpected directional Hessian blob for non-DH library");
  }}
#endif
  return sync_trainable_params_to_runtimes(ctx, ctx->all_params, ctx->own_stream);
}}

}}  // namespace

extern "C" {{

const gqc_mlip_train_capabilities_t* gqc_mlip_train_get_capabilities(void) {{
  return &kCapabilities;
}}

int32_t gqc_mlip_train_param_count(void) {{
  return kNumParams;
}}

int32_t gqc_mlip_train_param_desc(int32_t index, gqc_mlip_param_desc_t* out_desc) {{
  if (!out_desc) return set_error(nullptr, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "out_desc is NULL");
  if (index < 0 || index >= kNumParams) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_BAD_PARAM_ID, "param_desc index out of range");
  }}
  *out_desc = kParamDescs[index];
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_find_param(const char* name) {{
  if (!name) return -1;
  for (int32_t i = 0; i < kNumParams; ++i) {{
    if (std::strcmp(kParamDescs[i].name, name) == 0) return kParamDescs[i].param_id;
  }}
  return -1;
}}

int32_t gqc_mlip_train_create(const char* weights_path, gqc_mlip_train_handle_t* out_handle) {{
  if (!out_handle) return set_error(nullptr, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "out_handle is NULL");
  *out_handle = nullptr;

  const std::string path =
      (weights_path && weights_path[0] != '\\0') ? std::string(weights_path) : resolve_default_weights_path();
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_IO, "Unable to open weights container: " + path);
  }}
  const std::streamsize file_sz = ifs.tellg();
  if (file_sz < static_cast<std::streamsize>({TRAIN_WEIGHTS_HEADER_SIZE})) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weights container is truncated");
  }}
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> raw(static_cast<std::size_t>(file_sz));
  if (!ifs.read(reinterpret_cast<char*>(raw.data()), file_sz)) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_IO, "Failed reading weights container");
  }}

  if (std::memcmp(raw.data(), "GQC_MTW1", 8) != 0) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Invalid weights container magic");
  }}
  const uint32_t fmt_ver = read_le<uint32_t>(raw.data() + 8);
  const uint32_t n_params = read_le<uint32_t>(raw.data() + 12);
  const uint32_t n_trainable = read_le<uint32_t>(raw.data() + 16);
  const uint64_t schema_hash = read_le<uint64_t>(raw.data() + 24);
  const uint64_t all_p_bytes = read_le<uint64_t>(raw.data() + 32);
  const uint64_t inf_b_bytes = read_le<uint64_t>(raw.data() + 40);
  const uint64_t trn_b_bytes = read_le<uint64_t>(raw.data() + 48);
  const uint64_t dh_b_bytes = read_le<uint64_t>(raw.data() + 56);
  const uint64_t expected_cksum = read_le<uint64_t>(raw.data() + 64);

  if (fmt_ver != 1u || static_cast<int32_t>(n_params) != kNumParams ||
      static_cast<int32_t>(n_trainable) != kNumTrainable || schema_hash != kSchemaHash ||
      all_p_bytes != kAllParamsBytes) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weights container schema mismatch");
  }}
  uint64_t rem = static_cast<uint64_t>(raw.size()) - {TRAIN_WEIGHTS_HEADER_SIZE}ULL;
  if (all_p_bytes > rem) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weights container size mismatch");
  }}
  rem -= all_p_bytes;
  if (inf_b_bytes > rem) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weights container size mismatch");
  }}
  rem -= inf_b_bytes;
  if (trn_b_bytes > rem) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weights container size mismatch");
  }}
  rem -= trn_b_bytes;
  if (dh_b_bytes != rem) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weights container size mismatch");
  }}
  const uint64_t payload_bytes = static_cast<uint64_t>(raw.size()) - {TRAIN_WEIGHTS_HEADER_SIZE}ULL;
  const uint8_t* payload = raw.data() + {TRAIN_WEIGHTS_HEADER_SIZE};
  if (fnv1a64(payload, static_cast<std::size_t>(payload_bytes)) != expected_cksum) {{
    return set_error(nullptr, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weights container checksum mismatch");
  }}
  for (int32_t i = 0; i < kNumParams; ++i) {{
    const auto& b = kParamBindings[i];
    if (b.nbytes > 0ULL && !check_all_finite(payload + b.all_offset, b.numel)) {{
      return set_error(nullptr, GQC_MLIP_TRAIN_ERR_NON_FINITE, "Weights container contains non-finite parameter");
    }}
  }}

  auto* ctx = new gqc_mlip_train_context_t();
  std::size_t cur = 0;
  ctx->all_params.assign(payload + cur, payload + cur + static_cast<std::size_t>(all_p_bytes));
  cur += static_cast<std::size_t>(all_p_bytes);
  ctx->inf_blob.assign(payload + cur, payload + cur + static_cast<std::size_t>(inf_b_bytes));
  cur += static_cast<std::size_t>(inf_b_bytes);
  ctx->trn_blob.assign(payload + cur, payload + cur + static_cast<std::size_t>(trn_b_bytes));
  cur += static_cast<std::size_t>(trn_b_bytes);
  ctx->dh_blob.assign(payload + cur, payload + cur + static_cast<std::size_t>(dh_b_bytes));

  const int rc = init_subruntimes_from_blobs(ctx);
  if (rc != GQC_MLIP_TRAIN_OK) {{
    gqc_mlip_train_destroy(ctx);
    return rc;
  }}
  ctx->weight_generation = 1ULL;
  *out_handle = ctx;
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_clone(gqc_mlip_train_handle_t src_handle, gqc_mlip_train_handle_t* out_handle) {{
  if (!src_handle || !out_handle) {{
    return set_error(src_handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "src_handle or out_handle is NULL");
  }}
  *out_handle = nullptr;
  auto* dst = new gqc_mlip_train_context_t();
  dst->all_params = src_handle->all_params;
  dst->inf_blob = src_handle->inf_blob;
  dst->trn_blob = src_handle->trn_blob;
  dst->dh_blob = src_handle->dh_blob;
  const int rc = init_subruntimes_from_blobs(dst);
  if (rc != GQC_MLIP_TRAIN_OK) {{
    gqc_mlip_train_destroy(dst);
    return rc;
  }}
  dst->weight_generation = src_handle->weight_generation;
  *out_handle = dst;
  return GQC_MLIP_TRAIN_OK;
}}

void gqc_mlip_train_destroy(gqc_mlip_train_handle_t handle) {{
  if (!handle) return;
  if (handle->own_stream) {{
    (void)cudaStreamSynchronize(handle->own_stream);
  }}
  clear_graph_cache(handle->inf_graphs, gqc_mlip_train_context_t::kMaxGraphCache);
  clear_graph_cache(handle->trn_graphs, gqc_mlip_train_context_t::kMaxGraphCache);
#if {1 if has_dh else 0}
  if (handle->dh_ctx) gqc_dh_rt_destroy(handle->dh_ctx);
#endif
  if (handle->trn_ctx) gqc_trn_rt_destroy(handle->trn_ctx);
  if (handle->inf_ctx) gqc_inf_rt_destroy(handle->inf_ctx);
  if (handle->own_stream) cudaStreamDestroy(handle->own_stream);
  delete handle;
}}

uint64_t gqc_mlip_train_weight_generation(gqc_mlip_train_handle_t handle) {{
  return handle ? handle->weight_generation : 0ULL;
}}

int32_t gqc_mlip_train_get_stats(gqc_mlip_train_handle_t handle, gqc_mlip_train_stats_t* out_stats) {{
  if (!handle || !out_stats) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "handle or out_stats is NULL");
  }}
  out_stats->struct_size = static_cast<uint32_t>(sizeof(gqc_mlip_train_stats_t));
  out_stats->weight_generation = handle->weight_generation;
  out_stats->inference_calls = handle->inference_calls;
  out_stats->train_step_calls = handle->train_step_calls;
  out_stats->weight_updates = handle->weight_updates;
  out_stats->rejected_updates = handle->rejected_updates;
  out_stats->cuda_graph_captures = handle->cuda_graph_captures;
  out_stats->cuda_graph_replays = handle->cuda_graph_replays;
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_eval_inference(
    gqc_mlip_train_handle_t handle,
    const gqc_mlip_train_edge_batch_t* batch,
    double* out_energy,
    void* out_forces,
    int32_t outputs_on_device,
    void* cuda_stream) {{
  if (!handle) return set_error(nullptr, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "handle is NULL");
  const int vrc = validate_batch(handle, batch);
  if (vrc != GQC_MLIP_TRAIN_OK) return vrc;

  cudaStream_t stream = select_stream(handle, cuda_stream);
  int64_t syms[{max(1, len(inf_syms))}] = {{}};
  if (kInfNSym >= 0) syms[kInfNSym] = static_cast<int64_t>(batch->n_atoms);
  if (kInfESym >= 0) syms[kInfESym] = static_cast<int64_t>(batch->n_edges);
  if (gqc_inf_rt_prepare(handle->inf_ctx, syms, kInfNumSyms) != 0) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, "CUDA inference prepare failed");
  }}

  const cudaMemcpyKind in_kind =
      batch->inputs_on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
  if (kInfEdgeVecSlot >= 0 && batch->n_edges > 0) {{
    const int urc = upload_checked_slot(
        handle,
        gqc_inf_rt_slot_ptr(handle->inf_ctx, kInfEdgeVecSlot),
        gqc_inf_rt_slot_bytes(handle->inf_ctx, kInfEdgeVecSlot),
        batch->edge_vec,
        static_cast<size_t>(batch->n_edges) * 3ULL * sizeof(Real),
        in_kind,
        stream,
        "inf.edge_vec");
    if (urc != GQC_MLIP_TRAIN_OK) return urc;
  }}
  if (kInfDstIdxSlot >= 0 && batch->n_edges > 0) {{
    const int urc = upload_checked_slot(
        handle,
        gqc_inf_rt_slot_ptr(handle->inf_ctx, kInfDstIdxSlot),
        gqc_inf_rt_slot_bytes(handle->inf_ctx, kInfDstIdxSlot),
        batch->dst_idx,
        static_cast<size_t>(batch->n_edges) * sizeof(int64_t),
        in_kind,
        stream,
        "inf.dst_idx");
    if (urc != GQC_MLIP_TRAIN_OK) return urc;
  }}
  if (kInfSrcIdxSlot >= 0 && batch->n_edges > 0) {{
    const int urc = upload_checked_slot(
        handle,
        gqc_inf_rt_slot_ptr(handle->inf_ctx, kInfSrcIdxSlot),
        gqc_inf_rt_slot_bytes(handle->inf_ctx, kInfSrcIdxSlot),
        batch->src_idx,
        static_cast<size_t>(batch->n_edges) * sizeof(int64_t),
        in_kind,
        stream,
        "inf.src_idx");
    if (urc != GQC_MLIP_TRAIN_OK) return urc;
  }}
  if (kInfDstTypeSlot >= 0) {{
    const int drc = upload_dst_type_slot(
        handle,
        gqc_inf_rt_slot_ptr(handle->inf_ctx, kInfDstTypeSlot),
        gqc_inf_rt_slot_bytes(handle->inf_ctx, kInfDstTypeSlot),
        batch->dst_type,
        batch->n_atoms,
        batch->inputs_on_device,
        stream);
    if (drc != GQC_MLIP_TRAIN_OK) return drc;
  }}

  const int erc = run_with_graph_cache(
      handle,
      handle->inf_ctx,
      &gqc_inf_rt_eval,
      handle->inf_graphs,
      handle->inf_warmed,
      batch->n_atoms,
      batch->n_edges,
      gqc_inf_rt_dyn_arena(handle->inf_ctx),
      gqc_inf_rt_dyn_ver(handle->inf_ctx),
      gqc_inf_rt_static_arena(handle->inf_ctx),
      stream);
  if (erc != GQC_MLIP_TRAIN_OK) return erc;

  bool need_sync = (!outputs_on_device);
  if (out_energy && kInfEnergySlot >= 0) {{
    need_sync = true;
    const cudaError_t cerr = cudaMemcpyAsync(
        &handle->h_energy_out,
        gqc_inf_rt_slot_ptr(handle->inf_ctx, kInfEnergySlot),
        sizeof(Real),
        cudaMemcpyDeviceToHost,
        stream);
    if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
  }}
  if (out_forces && kInfForcesSlot >= 0) {{
    const cudaMemcpyKind out_kind =
        outputs_on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
    const cudaError_t cerr = cudaMemcpyAsync(
        out_forces,
        gqc_inf_rt_slot_ptr(handle->inf_ctx, kInfForcesSlot),
        static_cast<size_t>(batch->n_atoms) * 3ULL * sizeof(Real),
        out_kind,
        stream);
    if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
  }}
  if (need_sync) {{
    const cudaError_t serr = cudaStreamSynchronize(stream);
    if (serr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(serr));
    if (out_energy && kInfEnergySlot >= 0) *out_energy = static_cast<double>(handle->h_energy_out);
  }}
  handle->inference_calls += 1ULL;
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_step_ef(
    gqc_mlip_train_handle_t handle,
    const gqc_mlip_train_edge_batch_t* batch,
    const gqc_mlip_train_step_config_t* config,
    const gqc_mlip_train_step_output_t* output,
    void* cuda_stream) {{
  if (!handle || !config || !output) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "handle/config/output is NULL");
  }}
  if (config->struct_size != static_cast<uint32_t>(sizeof(gqc_mlip_train_step_config_t))) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "config struct_size mismatch");
  }}
  if (output->struct_size != static_cast<uint32_t>(sizeof(gqc_mlip_train_step_output_t))) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "output struct_size mismatch");
  }}
  if (config->grad_mode != GQC_MLIP_GRAD_OVERWRITE && config->grad_mode != GQC_MLIP_GRAD_ACCUMULATE) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Invalid grad_mode");
  }}
  if (!config->f_ref) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "config->f_ref is NULL");
  }}
  const int vrc = validate_batch(handle, batch);
  if (vrc != GQC_MLIP_TRAIN_OK) return vrc;

  std::vector<int32_t> target_pids;
  if (output->n_grads < 0) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Negative n_grads");
  }}
  if (output->n_grads > 0 && !output->grad_ptrs) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "grad_ptrs is NULL");
  }}
  if (output->grad_param_ids == nullptr) {{
    if (output->n_grads != kNumTrainable) {{
      return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "n_grads must match n_trainable_params when grad_param_ids is NULL");
    }}
    target_pids.resize(static_cast<std::size_t>(kNumTrainable));
    for (int32_t i = 0; i < kNumTrainable; ++i) {{
      if (!output->grad_ptrs[i]) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "NULL entry in grad_ptrs");
      }}
      target_pids[static_cast<std::size_t>(i)] = i;
    }}
  }} else {{
    std::vector<uint8_t> seen(static_cast<std::size_t>(kNumParams), 0);
    target_pids.reserve(static_cast<std::size_t>(output->n_grads));
    for (int32_t i = 0; i < output->n_grads; ++i) {{
      const int32_t pid = output->grad_param_ids[i];
      if (pid < 0 || pid >= kNumParams) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_BAD_PARAM_ID, "grad_param_ids entry out of range");
      }}
      if (!kParamBindings[pid].is_trainable) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_FROZEN_PARAM, "Cannot request gradient for frozen parameter");
      }}
      if (seen[static_cast<std::size_t>(pid)]) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Duplicate param_id in grad_param_ids");
      }}
      if (!output->grad_ptrs[i]) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "NULL entry in grad_ptrs");
      }}
      seen[static_cast<std::size_t>(pid)] = 1;
      target_pids.push_back(pid);
    }}
  }}

  const gqc_mlip_train_directional_hessian_t* dh = config->directional_hessian;
  if (dh != nullptr) {{
    if (dh->struct_size != static_cast<uint32_t>(sizeof(gqc_mlip_train_directional_hessian_t))) {{
      return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "directional_hessian struct_size mismatch");
    }}
    if (dh->n_directions < 0) {{
      return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "directional_hessian n_directions must be >= 0");
    }}
    if (dh->n_directions > 0) {{
      if (!kHasDirectionalHessian) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_UNSUPPORTED, "Library was exported without directional Hessian support");
      }}
      if ((batch->n_edges > 0 && !dh->edge_tangents) || !dh->hvp_ref) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Invalid directional Hessian inputs");
      }}
    }}
  }}

  cudaStream_t stream = select_stream(handle, cuda_stream);
  int64_t syms[{max(1, len(trn_syms))}] = {{}};
  if (kTrnNSym >= 0) syms[kTrnNSym] = static_cast<int64_t>(batch->n_atoms);
  if (kTrnESym >= 0) syms[kTrnESym] = static_cast<int64_t>(batch->n_edges);
  if (gqc_trn_rt_prepare(handle->trn_ctx, syms, kTrnNumSyms) != 0) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, "CUDA training prepare failed");
  }}

  handle->h_scalars[0] = static_cast<Real>(config->e_ref);
  handle->h_scalars[1] = static_cast<Real>(
      (config->inv_n > 0.0) ? config->inv_n : (1.0 / static_cast<double>(batch->n_atoms)));
  handle->h_scalars[2] = static_cast<Real>(config->w_e);
  handle->h_scalars[3] = static_cast<Real>(config->w_f);

  const cudaMemcpyKind in_kind =
      batch->inputs_on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
  const cudaMemcpyKind buf_in_kind =
      config->buffers_on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;

  if (kTrnEdgeVecSlot >= 0 && batch->n_edges > 0) {{
    const int urc = upload_checked_slot(
        handle,
        gqc_trn_rt_slot_ptr(handle->trn_ctx, kTrnEdgeVecSlot),
        gqc_trn_rt_slot_bytes(handle->trn_ctx, kTrnEdgeVecSlot),
        batch->edge_vec,
        static_cast<size_t>(batch->n_edges) * 3ULL * sizeof(Real),
        in_kind,
        stream,
        "trn.edge_vec");
    if (urc != GQC_MLIP_TRAIN_OK) return urc;
  }}
  if (kTrnDstIdxSlot >= 0 && batch->n_edges > 0) {{
    const int urc = upload_checked_slot(
        handle,
        gqc_trn_rt_slot_ptr(handle->trn_ctx, kTrnDstIdxSlot),
        gqc_trn_rt_slot_bytes(handle->trn_ctx, kTrnDstIdxSlot),
        batch->dst_idx,
        static_cast<size_t>(batch->n_edges) * sizeof(int64_t),
        in_kind,
        stream,
        "trn.dst_idx");
    if (urc != GQC_MLIP_TRAIN_OK) return urc;
  }}
  if (kTrnSrcIdxSlot >= 0 && batch->n_edges > 0) {{
    const int urc = upload_checked_slot(
        handle,
        gqc_trn_rt_slot_ptr(handle->trn_ctx, kTrnSrcIdxSlot),
        gqc_trn_rt_slot_bytes(handle->trn_ctx, kTrnSrcIdxSlot),
        batch->src_idx,
        static_cast<size_t>(batch->n_edges) * sizeof(int64_t),
        in_kind,
        stream,
        "trn.src_idx");
    if (urc != GQC_MLIP_TRAIN_OK) return urc;
  }}
  if (kTrnDstTypeSlot >= 0) {{
    const int drc = upload_dst_type_slot(
        handle,
        gqc_trn_rt_slot_ptr(handle->trn_ctx, kTrnDstTypeSlot),
        gqc_trn_rt_slot_bytes(handle->trn_ctx, kTrnDstTypeSlot),
        batch->dst_type,
        batch->n_atoms,
        batch->inputs_on_device,
        stream);
    if (drc != GQC_MLIP_TRAIN_OK) return drc;
  }}
  if (kTrnFRefSlot >= 0) {{
    const int urc = upload_checked_slot(
        handle,
        gqc_trn_rt_slot_ptr(handle->trn_ctx, kTrnFRefSlot),
        gqc_trn_rt_slot_bytes(handle->trn_ctx, kTrnFRefSlot),
        config->f_ref,
        static_cast<size_t>(batch->n_atoms) * 3ULL * sizeof(Real),
        buf_in_kind,
        stream,
        "trn.f_ref");
    if (urc != GQC_MLIP_TRAIN_OK) return urc;
  }}
  if (kTrnERefSlot >= 0) {{
    const cudaError_t cerr = cudaMemcpyAsync(
        gqc_trn_rt_slot_ptr(handle->trn_ctx, kTrnERefSlot),
        &handle->h_scalars[0], sizeof(Real), cudaMemcpyHostToDevice, stream);
    if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
  }}
  if (kTrnInvNSlot >= 0) {{
    const cudaError_t cerr = cudaMemcpyAsync(
        gqc_trn_rt_slot_ptr(handle->trn_ctx, kTrnInvNSlot),
        &handle->h_scalars[1], sizeof(Real), cudaMemcpyHostToDevice, stream);
    if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
  }}
  if (kTrnWESlot >= 0) {{
    const cudaError_t cerr = cudaMemcpyAsync(
        gqc_trn_rt_slot_ptr(handle->trn_ctx, kTrnWESlot),
        &handle->h_scalars[2], sizeof(Real), cudaMemcpyHostToDevice, stream);
    if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
  }}
  if (kTrnWFSlot >= 0) {{
    const cudaError_t cerr = cudaMemcpyAsync(
        gqc_trn_rt_slot_ptr(handle->trn_ctx, kTrnWFSlot),
        &handle->h_scalars[3], sizeof(Real), cudaMemcpyHostToDevice, stream);
    if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
  }}

  const int erc = run_with_graph_cache(
      handle,
      handle->trn_ctx,
      &gqc_trn_rt_eval,
      handle->trn_graphs,
      handle->trn_warmed,
      batch->n_atoms,
      batch->n_edges,
      gqc_trn_rt_dyn_arena(handle->trn_ctx),
      gqc_trn_rt_dyn_ver(handle->trn_ctx),
      gqc_trn_rt_static_arena(handle->trn_ctx),
      stream);
  if (erc != GQC_MLIP_TRAIN_OK) return erc;

  bool need_sync = (!config->buffers_on_device) || (output->out_loss != nullptr) || (output->out_energy != nullptr);
  if (output->out_loss && kTrnLossSlot >= 0) {{
    const cudaError_t cerr = cudaMemcpyAsync(
        &handle->h_loss_out,
        gqc_trn_rt_slot_ptr(handle->trn_ctx, kTrnLossSlot),
        sizeof(Real),
        cudaMemcpyDeviceToHost,
        stream);
    if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
  }}
  if (output->out_energy && kTrnEnergySlot >= 0) {{
    const cudaError_t cerr = cudaMemcpyAsync(
        &handle->h_energy_out,
        gqc_trn_rt_slot_ptr(handle->trn_ctx, kTrnEnergySlot),
        sizeof(Real),
        cudaMemcpyDeviceToHost,
        stream);
    if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
  }}
  if (output->out_forces && kTrnForcesSlot >= 0) {{
    const cudaMemcpyKind out_kind =
        config->buffers_on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
    const cudaError_t cerr = cudaMemcpyAsync(
        output->out_forces,
        gqc_trn_rt_slot_ptr(handle->trn_ctx, kTrnForcesSlot),
        static_cast<size_t>(batch->n_atoms) * 3ULL * sizeof(Real),
        out_kind,
        stream);
    if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
  }}

  if (config->buffers_on_device) {{
    for (std::size_t idx = 0; idx < target_pids.size(); ++idx) {{
      const auto& b = kParamBindings[target_pids[idx]];
      void* dst = output->grad_ptrs[idx];
      if (b.trn_grad_slot < 0) {{
        if (config->grad_mode == GQC_MLIP_GRAD_OVERWRITE && b.nbytes > 0ULL) {{
          const cudaError_t merr = cudaMemsetAsync(dst, 0, static_cast<size_t>(b.nbytes), stream);
          if (merr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(merr));
        }}
        continue;
      }}
      const void* src = gqc_trn_rt_slot_ptr(handle->trn_ctx, b.trn_grad_slot);
      if (config->grad_mode == GQC_MLIP_GRAD_OVERWRITE) {{
        const cudaError_t cerr = cudaMemcpyAsync(
            dst, src, static_cast<size_t>(b.nbytes), cudaMemcpyDeviceToDevice, stream);
        if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
      }} else if (b.numel > 0ULL) {{
        const int blocks = static_cast<int>((b.numel + 255ULL) / 256ULL);
        gqc_train_add_vec_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<Real*>(dst), static_cast<const Real*>(src), b.numel);
        const cudaError_t kerr = cudaGetLastError();
        if (kerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(kerr));
      }}
    }}
  }} else {{
    // Host gradient buffers: stage into host scratch for ACCUMULATE or copy directly for OVERWRITE.
    if (config->grad_mode == GQC_MLIP_GRAD_OVERWRITE) {{
      for (std::size_t idx = 0; idx < target_pids.size(); ++idx) {{
        const auto& b = kParamBindings[target_pids[idx]];
        if (b.trn_grad_slot < 0) {{
          std::memset(output->grad_ptrs[idx], 0, static_cast<std::size_t>(b.nbytes));
          continue;
        }}
        const cudaError_t cerr = cudaMemcpyAsync(
            output->grad_ptrs[idx],
            gqc_trn_rt_slot_ptr(handle->trn_ctx, b.trn_grad_slot),
            static_cast<size_t>(b.nbytes),
            cudaMemcpyDeviceToHost,
            stream);
        if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
      }}
    }} else {{
      uint64_t total_numel = 0ULL;
      for (int32_t pid : target_pids) total_numel += kParamBindings[pid].numel;
      handle->host_grad_scratch.resize(static_cast<size_t>(total_numel));
      uint64_t off = 0ULL;
      for (std::size_t idx = 0; idx < target_pids.size(); ++idx) {{
        const auto& b = kParamBindings[target_pids[idx]];
        if (b.trn_grad_slot >= 0 && b.nbytes > 0ULL) {{
          const cudaError_t cerr = cudaMemcpyAsync(
              handle->host_grad_scratch.data() + off,
              gqc_trn_rt_slot_ptr(handle->trn_ctx, b.trn_grad_slot),
              static_cast<size_t>(b.nbytes),
              cudaMemcpyDeviceToHost,
              stream);
          if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
        }}
        off += b.numel;
      }}
      const cudaError_t serr = cudaStreamSynchronize(stream);
      if (serr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(serr));
      off = 0ULL;
      for (std::size_t idx = 0; idx < target_pids.size(); ++idx) {{
        const auto& b = kParamBindings[target_pids[idx]];
        if (b.trn_grad_slot >= 0) {{
          auto* dst = reinterpret_cast<Real*>(output->grad_ptrs[idx]);
          const Real* src = handle->host_grad_scratch.data() + off;
          for (uint64_t j = 0; j < b.numel; ++j) dst[j] += src[j];
        }}
        off += b.numel;
      }}
      need_sync = false;
    }}
  }}

  if (need_sync) {{
    const cudaError_t serr = cudaStreamSynchronize(stream);
    if (serr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(serr));
  }}

  double total_loss = (output->out_loss && kTrnLossSlot >= 0) ? static_cast<double>(handle->h_loss_out) : 0.0;
  if (output->out_energy && kTrnEnergySlot >= 0) {{
    *output->out_energy = static_cast<double>(handle->h_energy_out);
  }}

#if {1 if has_dh else 0}
  if (dh && dh->n_directions > 0 && dh->w_h != 0.0) {{
    int64_t dh_syms[{max(1, len(dh_syms))}] = {{}};
    if (kDhNSym >= 0) dh_syms[kDhNSym] = static_cast<int64_t>(batch->n_atoms);
    if (kDhESym >= 0) dh_syms[kDhESym] = static_cast<int64_t>(batch->n_edges);
    if (gqc_dh_rt_prepare(handle->dh_ctx, dh_syms, kDhNumSyms) != 0) {{
      return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, "CUDA directional Hessian prepare failed");
    }}
    if (kDhEdgeVecSlot >= 0 && batch->n_edges > 0) {{
      const int urc = upload_checked_slot(
          handle,
          gqc_dh_rt_slot_ptr(handle->dh_ctx, kDhEdgeVecSlot),
          gqc_dh_rt_slot_bytes(handle->dh_ctx, kDhEdgeVecSlot),
          batch->edge_vec,
          static_cast<size_t>(batch->n_edges) * 3ULL * sizeof(Real),
          in_kind,
          stream,
          "dh.edge_vec");
      if (urc != GQC_MLIP_TRAIN_OK) return urc;
    }}
    if (kDhDstIdxSlot >= 0 && batch->n_edges > 0) {{
      const int urc = upload_checked_slot(
          handle,
          gqc_dh_rt_slot_ptr(handle->dh_ctx, kDhDstIdxSlot),
          gqc_dh_rt_slot_bytes(handle->dh_ctx, kDhDstIdxSlot),
          batch->dst_idx,
          static_cast<size_t>(batch->n_edges) * sizeof(int64_t),
          in_kind,
          stream,
          "dh.dst_idx");
      if (urc != GQC_MLIP_TRAIN_OK) return urc;
    }}
    if (kDhSrcIdxSlot >= 0 && batch->n_edges > 0) {{
      const int urc = upload_checked_slot(
          handle,
          gqc_dh_rt_slot_ptr(handle->dh_ctx, kDhSrcIdxSlot),
          gqc_dh_rt_slot_bytes(handle->dh_ctx, kDhSrcIdxSlot),
          batch->src_idx,
          static_cast<size_t>(batch->n_edges) * sizeof(int64_t),
          in_kind,
          stream,
          "dh.src_idx");
      if (urc != GQC_MLIP_TRAIN_OK) return urc;
    }}
    if (kDhDstTypeSlot >= 0) {{
      const int drc = upload_dst_type_slot(
          handle, gqc_dh_rt_slot_ptr(handle->dh_ctx, kDhDstTypeSlot),
          gqc_dh_rt_slot_bytes(handle->dh_ctx, kDhDstTypeSlot),
          batch->dst_type, batch->n_atoms, batch->inputs_on_device, stream);
      if (drc != GQC_MLIP_TRAIN_OK) return drc;
    }}
    handle->h_dh_scalars[0] = handle->h_scalars[1];
    handle->h_dh_scalars[1] = static_cast<Real>(dh->w_h / static_cast<double>(dh->n_directions));
    if (kDhInvNSlot >= 0) {{
      const cudaError_t cerr = cudaMemcpyAsync(
          gqc_dh_rt_slot_ptr(handle->dh_ctx, kDhInvNSlot),
          &handle->h_dh_scalars[0], sizeof(Real), cudaMemcpyHostToDevice, stream);
      if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
    }}
    if (kDhWHSlot >= 0) {{
      const cudaError_t cerr = cudaMemcpyAsync(
          gqc_dh_rt_slot_ptr(handle->dh_ctx, kDhWHSlot),
          &handle->h_dh_scalars[1], sizeof(Real), cudaMemcpyHostToDevice, stream);
      if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
    }}
    const cudaMemcpyKind dh_kind = dh->inputs_on_device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    const size_t edge_stride = static_cast<size_t>(batch->n_edges) * 3ULL;
    const size_t atom_stride = static_cast<size_t>(batch->n_atoms) * 3ULL;
    const auto* tangents_base = reinterpret_cast<const Real*>(dh->edge_tangents);
    const auto* hvp_ref_base = reinterpret_cast<const Real*>(dh->hvp_ref);
    for (int32_t k = 0; k < dh->n_directions; ++k) {{
      if (kDhDEdgeVecSlot >= 0 && batch->n_edges > 0) {{
        const int urc = upload_checked_slot(
            handle,
            gqc_dh_rt_slot_ptr(handle->dh_ctx, kDhDEdgeVecSlot),
            gqc_dh_rt_slot_bytes(handle->dh_ctx, kDhDEdgeVecSlot),
            tangents_base + static_cast<size_t>(k) * edge_stride,
            edge_stride * sizeof(Real),
            dh_kind,
            stream,
            "dh.d_edge_vec");
        if (urc != GQC_MLIP_TRAIN_OK) return urc;
      }}
      if (kDhHvpRefSlot >= 0) {{
        const int urc = upload_checked_slot(
            handle,
            gqc_dh_rt_slot_ptr(handle->dh_ctx, kDhHvpRefSlot),
            gqc_dh_rt_slot_bytes(handle->dh_ctx, kDhHvpRefSlot),
            hvp_ref_base + static_cast<size_t>(k) * atom_stride,
            atom_stride * sizeof(Real),
            dh_kind,
            stream,
            "dh.hvp_ref");
        if (urc != GQC_MLIP_TRAIN_OK) return urc;
      }}
      if (gqc_dh_rt_eval(handle->dh_ctx, static_cast<void*>(stream)) != 0) {{
        return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, "CUDA directional Hessian eval failed");
      }}
      if (output->out_loss && kDhLossSlot >= 0) {{
        const cudaError_t cerr = cudaMemcpyAsync(
            &handle->h_dh_loss_out, gqc_dh_rt_slot_ptr(handle->dh_ctx, kDhLossSlot),
            sizeof(Real), cudaMemcpyDeviceToHost, stream);
        if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
      }}
      if (config->buffers_on_device) {{
        for (std::size_t idx = 0; idx < target_pids.size(); ++idx) {{
          const auto& b = kParamBindings[target_pids[idx]];
          if (b.dh_grad_slot < 0 || b.numel == 0ULL) continue;
          const int blocks = static_cast<int>((b.numel + 255ULL) / 256ULL);
          gqc_train_add_vec_kernel<<<blocks, 256, 0, stream>>>(
              static_cast<Real*>(output->grad_ptrs[idx]),
              static_cast<const Real*>(gqc_dh_rt_slot_ptr(handle->dh_ctx, b.dh_grad_slot)),
              b.numel);
          const cudaError_t kerr = cudaGetLastError();
          if (kerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(kerr));
        }}
        if (output->out_loss && kDhLossSlot >= 0) {{
          const cudaError_t serr = cudaStreamSynchronize(stream);
          if (serr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(serr));
          total_loss += static_cast<double>(handle->h_dh_loss_out);
        }}
      }} else {{
        uint64_t total_numel = 0ULL;
        for (int32_t pid : target_pids) total_numel += kParamBindings[pid].numel;
        handle->host_grad_scratch.resize(static_cast<size_t>(total_numel));
        uint64_t off = 0ULL;
        for (std::size_t idx = 0; idx < target_pids.size(); ++idx) {{
          const auto& b = kParamBindings[target_pids[idx]];
          if (b.dh_grad_slot >= 0 && b.nbytes > 0ULL) {{
            const cudaError_t cerr = cudaMemcpyAsync(
                handle->host_grad_scratch.data() + off,
                gqc_dh_rt_slot_ptr(handle->dh_ctx, b.dh_grad_slot),
                static_cast<size_t>(b.nbytes), cudaMemcpyDeviceToHost, stream);
            if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
          }}
          off += b.numel;
        }}
        const cudaError_t serr = cudaStreamSynchronize(stream);
        if (serr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(serr));
        if (output->out_loss && kDhLossSlot >= 0) total_loss += static_cast<double>(handle->h_dh_loss_out);
        off = 0ULL;
        for (std::size_t idx = 0; idx < target_pids.size(); ++idx) {{
          const auto& b = kParamBindings[target_pids[idx]];
          if (b.dh_grad_slot >= 0) {{
            auto* dst = reinterpret_cast<Real*>(output->grad_ptrs[idx]);
            const Real* src = handle->host_grad_scratch.data() + off;
            for (uint64_t j = 0; j < b.numel; ++j) dst[j] += src[j];
          }}
          off += b.numel;
        }}
      }}
    }}
  }}
#endif

  if (output->out_loss) *output->out_loss = total_loss;
  handle->train_step_calls += 1ULL;
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_get_param(
    gqc_mlip_train_handle_t handle,
    int32_t param_id,
    void* out_data,
    uint64_t out_nbytes,
    int32_t out_on_device,
    void* cuda_stream) {{
  if (!handle) return set_error(nullptr, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "handle is NULL");
  if (param_id < 0 || param_id >= kNumParams) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_BAD_PARAM_ID, "param_id out of range");
  }}
  const auto& b = kParamBindings[param_id];
  if (out_nbytes != b.nbytes) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_SIZE_MISMATCH, "out_nbytes mismatch");
  }}
  if (b.nbytes > 0ULL && !out_data) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "out_data is NULL");
  }}
  if (b.nbytes > 0ULL) {{
    if (out_on_device) {{
      cudaStream_t stream = select_stream(handle, cuda_stream);
      const cudaError_t cerr = cudaMemcpyAsync(
          out_data, handle->all_params.data() + b.all_offset,
          static_cast<size_t>(b.nbytes), cudaMemcpyHostToDevice, stream);
      if (cerr != cudaSuccess) return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
    }} else {{
      std::memcpy(out_data, handle->all_params.data() + b.all_offset, static_cast<size_t>(b.nbytes));
    }}
  }}
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_update_params(
    gqc_mlip_train_handle_t handle,
    const gqc_mlip_param_update_t* updates,
    int32_t n_updates,
    void* cuda_stream) {{
  if (!handle) return set_error(nullptr, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "handle is NULL");
  if (!updates || n_updates <= 0) {{
    handle->rejected_updates += 1ULL;
    return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "updates must be non-empty");
  }}

  cudaStream_t stream = select_stream(handle, cuda_stream);

  // Phase 1: Validate EVERY update entry before mutating active host/device weights.
  std::vector<uint8_t> seen(static_cast<std::size_t>(kNumParams), 0);
  std::vector<std::vector<uint8_t>> staged(static_cast<std::size_t>(n_updates));
  for (int32_t i = 0; i < n_updates; ++i) {{
    const auto& u = updates[i];
    if (u.struct_size != static_cast<uint32_t>(sizeof(gqc_mlip_param_update_t))) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Update struct_size mismatch");
    }}
    if (u.param_id < 0 || u.param_id >= kNumParams) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_BAD_PARAM_ID, "Update param_id out of range");
    }}
    const auto& desc = kParamDescs[u.param_id];
    if (!desc.is_trainable) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_FROZEN_PARAM, "Cannot update frozen parameter");
    }}
    if (seen[static_cast<std::size_t>(u.param_id)]) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Duplicate param_id in update batch");
    }}
    seen[static_cast<std::size_t>(u.param_id)] = 1;
    if (u.dtype != desc.dtype) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_DTYPE_MISMATCH, "Update dtype mismatch");
    }}
    if (u.ndim != desc.ndim) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_SHAPE_MISMATCH, "Update ndim mismatch");
    }}
    if (desc.ndim > 0) {{
      if (!u.shape) {{
        handle->rejected_updates += 1ULL;
        return set_error(handle, GQC_MLIP_TRAIN_ERR_SHAPE_MISMATCH, "Update shape pointer is NULL");
      }}
      for (int32_t d = 0; d < desc.ndim; ++d) {{
        if (u.shape[d] != desc.shape[d]) {{
          handle->rejected_updates += 1ULL;
          return set_error(handle, GQC_MLIP_TRAIN_ERR_SHAPE_MISMATCH, "Update shape mismatch");
        }}
      }}
    }}
    if (u.nbytes != desc.nbytes) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_SIZE_MISMATCH, "Update nbytes mismatch");
    }}
    if (desc.nbytes > 0ULL && !u.data) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "Update data pointer is NULL");
    }}
    staged[static_cast<std::size_t>(i)].resize(static_cast<std::size_t>(desc.nbytes));
    if (desc.nbytes > 0ULL) {{
      if (u.data_on_device) {{
        const cudaError_t cerr = cudaMemcpyAsync(
            staged[static_cast<std::size_t>(i)].data(), u.data,
            static_cast<size_t>(desc.nbytes), cudaMemcpyDeviceToHost, stream);
        if (cerr != cudaSuccess) {{
          handle->rejected_updates += 1ULL;
          return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(cerr));
        }}
        const cudaError_t serr = cudaStreamSynchronize(stream);
        if (serr != cudaSuccess) {{
          handle->rejected_updates += 1ULL;
          return set_error(handle, GQC_MLIP_TRAIN_ERR_RUNTIME, cudaGetErrorString(serr));
        }}
      }} else {{
        std::memcpy(staged[static_cast<std::size_t>(i)].data(), u.data, static_cast<std::size_t>(desc.nbytes));
      }}
      if (!check_all_finite(staged[static_cast<std::size_t>(i)].data(), desc.numel)) {{
        handle->rejected_updates += 1ULL;
        return set_error(handle, GQC_MLIP_TRAIN_ERR_NON_FINITE, "Rejected non-finite parameter value");
      }}
    }}
  }}

  // Phase 2: Atomic commit to candidate buffer + all sub-runtime device static_arena slots.
  std::vector<uint8_t> next_params = handle->all_params;
  for (int32_t i = 0; i < n_updates; ++i) {{
    const auto& b = kParamBindings[updates[i].param_id];
    if (b.nbytes > 0ULL) {{
      std::memcpy(next_params.data() + b.all_offset,
                  staged[static_cast<std::size_t>(i)].data(),
                  static_cast<std::size_t>(b.nbytes));
    }}
  }}
  const int sync_rc = sync_trainable_params_to_runtimes(handle, next_params, stream);
  if (sync_rc != GQC_MLIP_TRAIN_OK) {{
    const std::string orig_err = handle->last_error;
    (void)sync_trainable_params_to_runtimes(handle, handle->all_params, stream);
    handle->last_error = orig_err;
    g_last_error = orig_err;
    handle->rejected_updates += 1ULL;
    return sync_rc;
  }}
  handle->all_params = std::move(next_params);
  handle->weight_generation += 1ULL;
  handle->weight_updates += 1ULL;
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_export_weights_buffer(
    gqc_mlip_train_handle_t handle,
    void* out_buf,
    uint64_t buf_nbytes,
    uint64_t* out_written_bytes) {{
  if (!handle) return set_error(nullptr, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "handle is NULL");
  if (out_written_bytes) *out_written_bytes = kSnapshotBytes;
  if (!out_buf || buf_nbytes < kSnapshotBytes) {{
    return set_error(handle, GQC_MLIP_TRAIN_ERR_BUFFER_TOO_SMALL, "Export buffer too small");
  }}
  auto* dst = reinterpret_cast<uint8_t*>(out_buf);
  std::memcpy(dst, "GQC_MWS1", 8);
  write_le<uint32_t>(dst + 8, 1u);
  write_le<uint32_t>(dst + 12, static_cast<uint32_t>(kNumTrainable));
  write_le<uint64_t>(dst + 16, kSchemaHash);
  write_le<uint64_t>(dst + 24, kTrainableBytes);
  uint8_t* payload = dst + {WEIGHT_SNAPSHOT_HEADER_SIZE};
  for (int32_t i = 0; i < kNumParams; ++i) {{
    const auto& b = kParamBindings[i];
    if (!b.is_trainable || b.nbytes == 0ULL) continue;
    std::memcpy(payload + b.trainable_offset,
                handle->all_params.data() + b.all_offset,
                static_cast<std::size_t>(b.nbytes));
  }}
  const uint64_t cksum = fnv1a64(payload, static_cast<std::size_t>(kTrainableBytes));
  write_le<uint64_t>(dst + 32, cksum);
  return GQC_MLIP_TRAIN_OK;
}}

int32_t gqc_mlip_train_load_weights_buffer(
    gqc_mlip_train_handle_t handle,
    const void* buf,
    uint64_t buf_nbytes,
    void* cuda_stream) {{
  if (!handle) return set_error(nullptr, GQC_MLIP_TRAIN_ERR_INVALID_ARG, "handle is NULL");
  if (!buf || buf_nbytes != kSnapshotBytes) {{
    handle->rejected_updates += 1ULL;
    return set_error(handle, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weight snapshot buffer size mismatch");
  }}
  const auto* src = reinterpret_cast<const uint8_t*>(buf);
  if (std::memcmp(src, "GQC_MWS1", 8) != 0) {{
    handle->rejected_updates += 1ULL;
    return set_error(handle, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Invalid weight snapshot magic");
  }}
  const uint32_t ver = read_le<uint32_t>(src + 8);
  const uint32_t n_tr = read_le<uint32_t>(src + 12);
  const uint64_t shash = read_le<uint64_t>(src + 16);
  const uint64_t pbytes = read_le<uint64_t>(src + 24);
  const uint64_t cksum = read_le<uint64_t>(src + 32);
  if (ver != 1u || static_cast<int32_t>(n_tr) != kNumTrainable ||
      shash != kSchemaHash || pbytes != kTrainableBytes) {{
    handle->rejected_updates += 1ULL;
    return set_error(handle, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weight snapshot schema mismatch");
  }}
  const uint8_t* payload = src + {WEIGHT_SNAPSHOT_HEADER_SIZE};
  if (fnv1a64(payload, static_cast<std::size_t>(kTrainableBytes)) != cksum) {{
    handle->rejected_updates += 1ULL;
    return set_error(handle, GQC_MLIP_TRAIN_ERR_CORRUPT_WEIGHTS, "Weight snapshot checksum mismatch");
  }}
  for (int32_t i = 0; i < kNumParams; ++i) {{
    const auto& b = kParamBindings[i];
    if (!b.is_trainable || b.nbytes == 0ULL) continue;
    if (!check_all_finite(payload + b.trainable_offset, b.numel)) {{
      handle->rejected_updates += 1ULL;
      return set_error(handle, GQC_MLIP_TRAIN_ERR_NON_FINITE, "Weight snapshot contains non-finite values");
    }}
  }}
  std::vector<uint8_t> next_params = handle->all_params;
  for (int32_t i = 0; i < kNumParams; ++i) {{
    const auto& b = kParamBindings[i];
    if (!b.is_trainable || b.nbytes == 0ULL) continue;
    std::memcpy(next_params.data() + b.all_offset,
                payload + b.trainable_offset,
                static_cast<std::size_t>(b.nbytes));
  }}
  cudaStream_t stream = select_stream(handle, cuda_stream);
  const int sync_rc = sync_trainable_params_to_runtimes(handle, next_params, stream);
  if (sync_rc != GQC_MLIP_TRAIN_OK) {{
    const std::string orig_err = handle->last_error;
    (void)sync_trainable_params_to_runtimes(handle, handle->all_params, stream);
    handle->last_error = orig_err;
    g_last_error = orig_err;
    handle->rejected_updates += 1ULL;
    return sync_rc;
  }}
  handle->all_params = std::move(next_params);
  handle->weight_generation += 1ULL;
  handle->weight_updates += 1ULL;
  return GQC_MLIP_TRAIN_OK;
}}

const char* gqc_mlip_train_last_error(gqc_mlip_train_handle_t handle) {{
  if (handle && !handle->last_error.empty()) return handle->last_error.c_str();
  return g_last_error.c_str();
}}

}}  // extern "C"
"""
