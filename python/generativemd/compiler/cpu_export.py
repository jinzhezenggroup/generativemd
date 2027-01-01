"""Compile Array-API traced MLIPs to standalone zero-CUDA OpenMP C++17 shared libraries.

Bridges :mod:`generative_compiler.mlip.spec` (model-agnostic Array API -> TensorIR
tracing and pluggable frontends) and
:mod:`generative_compiler.tensor.cpu_resident_dynamic_emit` (dynamic C++17 AOT
emission) into a self-contained ``<model_id>.so`` + ``<model_id>.weights.bin``
exporting the exact same model-agnostic host C ABI declared in
``include/generative_compiler/c_api/mlip_cuda.h`` (``gqc_mlip_cuda_get_info``,
``gqc_mlip_cuda_create``, ``gqc_mlip_cuda_destroy``, ``gqc_mlip_cuda_eval_host``,
``gqc_mlip_cuda_last_error``).

Requires only a standard C++17 compiler (``g++`` / ``clang++``) — zero CUDA
toolkit, zero ``nvcc``, and zero Python/PyTorch/JAX runtime dependencies.
"""

from __future__ import annotations

import argparse
import importlib.resources
import json
import typing
from dataclasses import dataclass
from pathlib import Path

from generative_compiler.tensor.export import (
    CpuCompileOptions,
    cxx_supports_openmp,
    export_program,
    find_cxx_compiler,
)

from ._cuda_export_bridge import _escape_c_str
from .bridges import lammps_abi_bridge
from .spec import MlipModelSpec, load_and_trace_mlip

if typing.TYPE_CHECKING:
    from .array_api_trace import TracedMlipProgram

# Backwards-compatible internal helper aliases used by tests.
_find_cxx_compiler = find_cxx_compiler
_cxx_supports_openmp = cxx_supports_openmp


def _resolve_cpu_runtime_include_dir() -> Path:
    """Locate the directory containing ``cpu_resident_runtime.hpp``."""
    candidates: list[Path] = []
    try:
        assets_dir = Path(
            str(
                importlib.resources.files("generative_compiler").joinpath(
                    "assets/src/tensor"
                )
            )
        )
        candidates.append(assets_dir)
    except (ImportError, ModuleNotFoundError, OSError, TypeError):
        pass
    here = Path(__file__).resolve()
    for parent_idx in (3, 4):
        if parent_idx < len(here.parents):
            candidates.append(here.parents[parent_idx] / "src" / "tensor")
    for cand in candidates:
        if (cand / "cpu_resident_runtime.hpp").is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate cpu_resident_runtime.hpp in installed package assets "
        f"or repository checkout (searched: {[str(c) for c in candidates]})"
    )


def _mask_ctype_and_one(dtype: str) -> tuple[str, str]:
    if dtype == "bool":
        return "std::uint8_t", "1u"
    if dtype == "float64":
        return "double", "1.0"
    return "float", "1.0f"


def _build_mlip_cpu_bridge(
    spec: MlipModelSpec,
    core_manifest: dict[str, typing.Any],
    *,
    model_id: str,
    precision_mode: str,
    species: tuple[str, ...],
    weights_sha256: str,
    prefix: str = "gqc_",
    export_c_abi: bool = True,
) -> str:
    """Emit a pure C++17 host C ABI bridge matching ``mlip_cuda.h``.

    When ``export_c_abi`` is False, emits internal functions inside
    ``namespace {prefix}cpu_impl`` so :mod:`universal_export` can embed the
    native OpenMP CPU backend alongside a lazy-loaded CUDA payload inside a
    single universal ``.so`` without C symbol collisions.
    """
    dyn_in = core_manifest["dynamic_inputs"]
    outs = core_manifest["outputs"]
    sym_order = list(core_manifest["symbols"])
    is_dense_nlist = "extended_coord" in dyn_in and "coord_grad" in outs
    n_sid = sym_order.index("N") if "N" in sym_order else -1
    e_sid = sym_order.index("E") if "E" in sym_order else -1
    m_sid = sym_order.index("M") if "M" in sym_order else -1
    p_sid = sym_order.index("P") if "P" in sym_order else -1
    n_syms = len(sym_order)

    def _slot(mapping: dict[str, typing.Any], key: str) -> int:
        return int(mapping[key]["slot"]) if key in mapping else -1

    dst_type_slot = _slot(dyn_in, "dst_type")
    edge_vec_slot = _slot(dyn_in, "edge_vec")
    dst_idx_slot = _slot(dyn_in, "dst_idx")
    src_idx_slot = _slot(dyn_in, "src_idx")
    dst_type_e_slot = _slot(dyn_in, "dst_type_e")
    src_type_e_slot = _slot(dyn_in, "src_type_e")
    edge_mask_slot = _slot(dyn_in, "edge_mask")
    pair_q_slot = _slot(dyn_in, "pair_q")
    pair_k_slot = _slot(dyn_in, "pair_k")
    pair_dst_slot = _slot(dyn_in, "pair_dst")

    ext_coord_slot = _slot(dyn_in, "extended_coord")
    ext_atype_slot = _slot(dyn_in, "extended_atype")
    local_atype_slot = _slot(dyn_in, "local_atype")
    nlist_slot = _slot(dyn_in, "nlist")
    nlist_mask_slot = _slot(dyn_in, "nlist_mask")
    mapping_slot = _slot(dyn_in, "mapping")
    local_idx_slot = _slot(dyn_in, "local_idx")

    energy_slot = _slot(outs, "energy")
    atom_energy_slot = _slot(outs, "atom_energy")
    edge_grad_slot = _slot(outs, "edge_grad")
    coord_grad_slot = _slot(outs, "coord_grad")

    edge_vec_ctype = (
        "double"
        if ("edge_vec" in dyn_in and dyn_in["edge_vec"]["dtype"] == "float64")
        else "float"
    )
    edge_grad_ctype = (
        "double"
        if ("edge_grad" in outs and outs["edge_grad"]["dtype"] == "float64")
        else "float"
    )
    ext_coord_ctype = (
        "double"
        if (
            "extended_coord" in dyn_in
            and dyn_in["extended_coord"]["dtype"] == "float64"
        )
        else "float"
    )
    coord_grad_ctype = (
        "double"
        if ("coord_grad" in outs and outs["coord_grad"]["dtype"] == "float64")
        else "float"
    )
    energy_ctype = "double" if outs["energy"]["dtype"] == "float64" else "float"
    atom_energy_ctype = (
        "double"
        if ("atom_energy" in outs and outs["atom_energy"]["dtype"] == "float64")
        else "float"
    )
    edge_mask_ctype, edge_mask_one = _mask_ctype_and_one(
        str(dyn_in["edge_mask"]["dtype"]) if "edge_mask" in dyn_in else "float32"
    )
    nlist_mask_ctype, nlist_mask_one = _mask_ctype_and_one(
        str(dyn_in["nlist_mask"]["dtype"]) if "nlist_mask" in dyn_in else "bool"
    )

    nlist_sel = (
        [int(s) for s in spec.extra_metadata.get("nlist_sel", ())]
        if is_dense_nlist
        else []
    )
    nlist_mixed_types = (
        bool(spec.extra_metadata.get("nlist_mixed_types", False))
        if is_dense_nlist
        else False
    )
    nlist_sel_total = int(sum(nlist_sel))
    nlist_sel_offsets = [0]
    for s_val in nlist_sel:
        nlist_sel_offsets.append(nlist_sel_offsets[-1] + s_val)
    nlist_sel_offsets_c = ", ".join(str(v) for v in nlist_sel_offsets)

    rcut = float(spec.rcut)
    n_types = len(species)
    type_list_c = ", ".join(f'"{_escape_c_str(sym)}"' for sym in species)
    weights_bytes = int(core_manifest["weights_bin"]["nbytes"])
    caps = (
        "(GQC_MLIP_CUDA_CAP_HOST_EVAL | GQC_MLIP_CUDA_CAP_NATIVE_CPU | GQC_MLIP_CUDA_CAP_VIRIAL"
        + (" | GQC_MLIP_CUDA_CAP_ATOM_VIRIAL" if not is_dense_nlist else "")
        + (" | GQC_MLIP_CUDA_CAP_ATOM_ENERGY" if atom_energy_slot >= 0 else "")
        + ")"
    )
    ctx_type = "gqc_mlip_cuda_context_t" if export_c_abi else f"{prefix}cpu_context_t"
    handle_type = (
        "gqc_mlip_cuda_handle_t" if export_c_abi else f"{prefix}cpu_context_t*"
    )
    abi_open = 'extern "C" {' if export_c_abi else f"namespace {prefix}cpu_impl {{"
    abi_close = (
        '}  // extern "C"' if export_c_abi else f"}}  // namespace {prefix}cpu_impl"
    )
    fn_prefix = "gqc_mlip_cuda_" if export_c_abi else ""
    fn_qual = "" if export_c_abi else "static "
    device_stubs = (
        f"""
int32_t gqc_mlip_cuda_eval_device_ex(
    gqc_mlip_cuda_handle_t handle,
    const gqc_mlip_cuda_nlist_view_t* view,
    double* d_f,
    double* d_e_atom,
    double* h_etotal,
    double* h_virial6,
    double* d_atom_virial6,
    void* cuda_stream) {{
  (void)view; (void)d_f; (void)d_e_atom; (void)h_etotal; (void)h_virial6; (void)d_atom_virial6; (void)cuda_stream;
  const char* msg = "This MLIP bundle was compiled for CPU host execution only; use gqc_mlip_cuda_eval_host.";
  if (handle) handle->last_error = msg;
  g_{prefix}cpu_last_error = msg;
  return -100;
}}

int32_t gqc_mlip_cuda_eval_device(
    gqc_mlip_cuda_handle_t handle,
    const gqc_mlip_cuda_nlist_view_t* view,
    double* d_f,
    double* d_e_atom,
    double* h_etotal,
    double* h_virial6,
    void* cuda_stream) {{
  return gqc_mlip_cuda_eval_device_ex(handle, view, d_f, d_e_atom, h_etotal, h_virial6, nullptr, cuda_stream);
}}

int32_t gqc_mlip_cuda_eval_device_async(
    gqc_mlip_cuda_handle_t handle,
    const gqc_mlip_cuda_nlist_view_t* view,
    double* d_f,
    double* d_e_atom,
    double* d_ev7,
    int32_t ev7_accumulate,
    double* d_atom_virial6,
    void* cuda_stream) {{
  (void)view; (void)d_f; (void)d_e_atom; (void)d_ev7; (void)ev7_accumulate; (void)d_atom_virial6; (void)cuda_stream;
  const char* msg = "This MLIP bundle was compiled for CPU host execution only; use gqc_mlip_cuda_eval_host.";
  if (handle) handle->last_error = msg;
  g_{prefix}cpu_last_error = msg;
  return -100;
}}
"""
        if export_c_abi
        else ""
    )

    return f"""
// === GenerativeCompiler Model-Agnostic MLIP CPU Host C ABI Bridge ===
#include <generative_compiler/c_api/mlip_cuda.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

namespace {prefix}cpu_bridge {{

static constexpr double kRcut = {rcut:.17e};
static constexpr double kRcutSq = {rcut * rcut:.17e};
static constexpr int32_t kNTypes = {n_types};
static constexpr int kIsDenseNlist = {1 if is_dense_nlist else 0};
static constexpr int kNumSyms = {n_syms};
static constexpr int kNSymId = {n_sid};
static constexpr int kESymId = {e_sid};
static constexpr int kMSymId = {m_sid};
static constexpr int kPSymId = {p_sid};

static constexpr int kDstTypeSlot = {dst_type_slot};
static constexpr int kEdgeVecSlot = {edge_vec_slot};
static constexpr int kDstIdxSlot = {dst_idx_slot};
static constexpr int kSrcIdxSlot = {src_idx_slot};
static constexpr int kDstTypeESlot = {dst_type_e_slot};
static constexpr int kSrcTypeESlot = {src_type_e_slot};
static constexpr int kEdgeMaskSlot = {edge_mask_slot};
static constexpr int kPairQSlot = {pair_q_slot};
static constexpr int kPairKSlot = {pair_k_slot};
static constexpr int kPairDstSlot = {pair_dst_slot};

static constexpr int kExtCoordSlot = {ext_coord_slot};
static constexpr int kExtAtypeSlot = {ext_atype_slot};
static constexpr int kLocalAtypeSlot = {local_atype_slot};
static constexpr int kNlistSlot = {nlist_slot};
static constexpr int kNlistMaskSlot = {nlist_mask_slot};
static constexpr int kMappingSlot = {mapping_slot};
static constexpr int kLocalIdxSlot = {local_idx_slot};
static constexpr int32_t kNlistSelTotal = {nlist_sel_total};
static constexpr int kNlistMixedTypes = {1 if nlist_mixed_types else 0};
static constexpr int32_t kNlistSelCount = {max(1, len(nlist_sel))};
static constexpr int32_t kNlistSelOffsets[{len(nlist_sel_offsets)}] = {{ {nlist_sel_offsets_c} }};

static constexpr int kEnergySlot = {energy_slot};
static constexpr int kAtomEnergySlot = {atom_energy_slot};
static constexpr int kEdgeGradSlot = {edge_grad_slot};
static constexpr int kCoordGradSlot = {coord_grad_slot};

static const char* const kTypeNames[{max(1, n_types)}] = {{ {type_list_c if type_list_c else '""'} }};
static const gqc_mlip_cuda_info_t kModelInfo = {{
    GQC_MLIP_CUDA_ABI_VERSION,
    {caps},
    kRcut,
    kNTypes,
    kTypeNames,
    "{_escape_c_str(model_id)}",
    "{_escape_c_str(spec.architecture)}",
    "{_escape_c_str(precision_mode)}",
    {weights_bytes}ULL,
    "{_escape_c_str(weights_sha256)}"
}};

static std::string discover_default_weights_path() {{
#if defined(__unix__) || defined(__APPLE__)
  Dl_info dl_info = {{}};
  if (dladdr(reinterpret_cast<const void*>(&kModelInfo), &dl_info) != 0 && dl_info.dli_fname) {{
    std::string p(dl_info.dli_fname);
    const std::size_t slash = p.rfind('/');
    const std::size_t dot = p.rfind('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) p.resize(dot);
    p += ".weights.bin";
    return p;
  }}
#endif
  return "{_escape_c_str(model_id)}.weights.bin";
}}

}}  // namespace {prefix}cpu_bridge

struct {ctx_type} {{
  void* core = nullptr;
  std::string last_error;
  std::vector<int32_t> row_ptr;
  std::vector<int32_t> edge_i;
  std::vector<int32_t> edge_j;
  std::vector<double> edge_dx;
}};

static thread_local std::string g_{prefix}cpu_last_error;

{abi_open}

{fn_qual}const gqc_mlip_cuda_info_t* {fn_prefix}get_info(void) {{
  return &{prefix}cpu_bridge::kModelInfo;
}}

{fn_qual}int32_t {fn_prefix}create(const char* weights_path, {handle_type}* out_handle) {{
  if (!out_handle) {{
    g_{prefix}cpu_last_error = "out_handle is null";
    return -1;
  }}
  *out_handle = nullptr;
  auto* h = new (std::nothrow) {ctx_type}();
  if (!h) {{
    g_{prefix}cpu_last_error = "failed to allocate CPU MLIP handle";
    return -2;
  }}
  h->core = {prefix}model_create();
  if (!h->core) {{
    delete h;
    g_{prefix}cpu_last_error = "failed to initialize CPU resident model context";
    return -3;
  }}
  const std::size_t need_bytes = {prefix}model_weights_bytes();
  if (need_bytes > 0u) {{
    const std::string wpath =
        (weights_path && weights_path[0] != '\\0')
            ? std::string(weights_path)
            : {prefix}cpu_bridge::discover_default_weights_path();
    std::ifstream ifs(wpath, std::ios::binary | std::ios::ate);
    if (!ifs) {{
      g_{prefix}cpu_last_error = "failed to open MLIP weights file: " + wpath;
      {prefix}model_destroy(h->core);
      delete h;
      return -4;
    }}
    const std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    if (sz < 0 || static_cast<std::size_t>(sz) != need_bytes) {{
      g_{prefix}cpu_last_error = "MLIP weights file size mismatch: " + wpath;
      {prefix}model_destroy(h->core);
      delete h;
      return -5;
    }}
    std::vector<unsigned char> blob(need_bytes);
    if (!ifs.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(need_bytes))) {{
      g_{prefix}cpu_last_error = "failed to read MLIP weights file: " + wpath;
      {prefix}model_destroy(h->core);
      delete h;
      return -6;
    }}
    const int rc = {prefix}model_load_weights(h->core, blob.data(), blob.size());
    if (rc != 0) {{
      g_{prefix}cpu_last_error = "model_load_weights failed with code " + std::to_string(rc);
      {prefix}model_destroy(h->core);
      delete h;
      return rc;
    }}
  }}
  *out_handle = h;
  return 0;
}}

{fn_qual}void {fn_prefix}destroy({handle_type} handle) {{
  if (!handle) return;
  if (handle->core) {prefix}model_destroy(handle->core);
  delete handle;
}}
{device_stubs}
{fn_qual}int32_t {fn_prefix}eval_host_ex(
    {handle_type} h,
    const gqc_mlip_cuda_host_view_t* view,
    double* h_f,
    double* h_e_atom,
    double* h_etotal,
    double* h_virial6,
    double* h_atom_virial6) {{
  using namespace {prefix}cpu_bridge;
  if (!h || !h->core || !view) {{
    g_{prefix}cpu_last_error = "null handle or host view";
    return -1;
  }}
  const int32_t nlocal = view->nlocal;
  const int32_t nall = view->nall;
  if (nlocal <= 0) {{
    if (h_etotal) *h_etotal = 0.0;
    if (h_virial6) for (int k = 0; k < 6; ++k) h_virial6[k] = 0.0;
    return 0;
  }}
  if (nall < nlocal || !view->x || !view->type) {{
    h->last_error = "invalid nall/x/type in host view";
    return -2;
  }}
  const double coord_scale = (view->coord_to_angstrom > 0.0) ? view->coord_to_angstrom : 1.0;
  const double energy_scale = (view->energy_from_ev > 0.0) ? view->energy_from_ev : 1.0;
  const double force_scale = (view->force_from_ev_ang > 0.0) ? view->force_from_ev_ang : 1.0;
  const double virial_scale = (view->virial_from_ev > 0.0) ? view->virial_from_ev : 1.0;
  const auto fold_target = [&](int32_t idx) noexcept -> int32_t {{
    if (idx >= nlocal && view->ghost_owner) {{
      const int32_t owner = view->ghost_owner[idx];
      if (owner >= 0 && owner < nlocal) return owner;
    }}
    return idx;
  }};

  if constexpr (kIsDenseNlist != 0) {{
    // Dense neighbor-list MLIP path (e.g. se_e2_a, se_e2_r, se_e3, hybrid, etc.)
    if (h_atom_virial6 != nullptr) {{
      h->last_error = "per-atom virial requires relative edge displacements and is unsupported on dense-nlist models";
      return -9;
    }}
    std::int32_t sym_extents[{max(1, n_syms)}] = {{0}};
    if constexpr (kNSymId >= 0) sym_extents[kNSymId] = nlocal;
    if constexpr (kMSymId >= 0) sym_extents[kMSymId] = nall;
    const int prc = {prefix}model_prepare(h->core, sym_extents, static_cast<std::size_t>(kNumSyms));
    if (prc != 0) {{
      h->last_error = "model_prepare failed with code " + std::to_string(prc);
      return prc;
    }}
    if constexpr (kExtCoordSlot >= 0) {{
      auto* p_xc = reinterpret_cast<{ext_coord_ctype}*>({prefix}model_slot_ptr(h->core, kExtCoordSlot));
      for (int32_t k = 0; k < nall; ++k) {{
        p_xc[static_cast<std::size_t>(k) * 3u + 0u] = static_cast<{ext_coord_ctype}>(view->x[static_cast<std::size_t>(k) * 3u + 0u] * coord_scale);
        p_xc[static_cast<std::size_t>(k) * 3u + 1u] = static_cast<{ext_coord_ctype}>(view->x[static_cast<std::size_t>(k) * 3u + 1u] * coord_scale);
        p_xc[static_cast<std::size_t>(k) * 3u + 2u] = static_cast<{ext_coord_ctype}>(view->x[static_cast<std::size_t>(k) * 3u + 2u] * coord_scale);
      }}
    }}
    if constexpr (kExtAtypeSlot >= 0) {{
      auto* p_ea = reinterpret_cast<std::int64_t*>({prefix}model_slot_ptr(h->core, kExtAtypeSlot));
      for (int32_t k = 0; k < nall; ++k) p_ea[k] = static_cast<std::int64_t>(view->type[k]);
    }}
    if constexpr (kLocalAtypeSlot >= 0) {{
      auto* p_la = reinterpret_cast<std::int64_t*>({prefix}model_slot_ptr(h->core, kLocalAtypeSlot));
      for (int32_t i = 0; i < nlocal; ++i) p_la[i] = static_cast<std::int64_t>(view->type[i]);
    }}
    if constexpr (kLocalIdxSlot >= 0) {{
      auto* p_li = reinterpret_cast<std::int64_t*>({prefix}model_slot_ptr(h->core, kLocalIdxSlot));
      for (int32_t i = 0; i < nlocal; ++i) p_li[i] = static_cast<std::int64_t>(i);
    }}
    if constexpr (kMappingSlot >= 0) {{
      auto* p_mp = reinterpret_cast<std::int64_t*>({prefix}model_slot_ptr(h->core, kMappingSlot));
      for (int32_t k = 0; k < nall; ++k) {{
        int32_t owner = k;
        if (k >= nlocal) {{
          if (!view->ghost_owner) {{
            h->last_error = "ghost_owner is required when nall > nlocal for dense-nlist CPU MLIP";
            return -3;
          }}
          owner = view->ghost_owner[k];
          if (owner < 0 || owner >= nlocal) {{
            h->last_error = "ghost_owner out of range [0, nlocal)";
            return -3;
          }}
        }}
        p_mp[k] = static_cast<std::int64_t>(owner);
      }}
    }}
    if constexpr (kNlistSlot >= 0 || kNlistMaskSlot >= 0) {{
      std::int64_t* p_nl = (kNlistSlot >= 0)
          ? reinterpret_cast<std::int64_t*>({prefix}model_slot_ptr(h->core, kNlistSlot))
          : nullptr;
      {nlist_mask_ctype}* p_nm = (kNlistMaskSlot >= 0)
          ? reinterpret_cast<{nlist_mask_ctype}*>({prefix}model_slot_ptr(h->core, kNlistMaskSlot))
          : nullptr;
      const std::size_t total_slots = static_cast<std::size_t>(nlocal) * static_cast<std::size_t>(kNlistSelTotal);
      if (p_nl && total_slots > 0u) std::memset(p_nl, 0, total_slots * sizeof(std::int64_t));
      if (p_nm && total_slots > 0u) std::memset(p_nm, 0, total_slots * sizeof({nlist_mask_ctype}));
      std::vector<std::pair<double, int32_t>> nbrs;
      for (int32_t ii = 0; ii < view->inum; ++ii) {{
        const int32_t i = view->ilist ? view->ilist[ii] : ii;
        if (i < 0 || i >= nlocal) continue;
        const int32_t cnt = view->numneigh ? view->numneigh[i] : 0;
        const int32_t* jlist = view->firstneigh ? view->firstneigh[i] : nullptr;
        if (cnt <= 0 || !jlist) continue;
        const double xi = view->x[static_cast<std::size_t>(i) * 3u + 0u] * coord_scale;
        const double yi = view->x[static_cast<std::size_t>(i) * 3u + 1u] * coord_scale;
        const double zi = view->x[static_cast<std::size_t>(i) * 3u + 2u] * coord_scale;
        nbrs.clear();
        nbrs.reserve(static_cast<std::size_t>(cnt));
        for (int32_t jj = 0; jj < cnt; ++jj) {{
          const int32_t j = view->neigh_mask ? (jlist[jj] & view->neigh_mask) : jlist[jj];
          if (j < 0 || j >= nall) continue;
          const double dx = view->x[static_cast<std::size_t>(j) * 3u + 0u] * coord_scale - xi;
          const double dy = view->x[static_cast<std::size_t>(j) * 3u + 1u] * coord_scale - yi;
          const double dz = view->x[static_cast<std::size_t>(j) * 3u + 2u] * coord_scale - zi;
          const double r2 = dx * dx + dy * dy + dz * dz;
          if (r2 > 0.0 && r2 < kRcutSq) nbrs.emplace_back(r2, j);
        }}
        std::sort(nbrs.begin(), nbrs.end(),
                  [](const std::pair<double, int32_t>& a, const std::pair<double, int32_t>& b) {{
                    return a.first < b.first;
                  }});
        const std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(kNlistSelTotal);
        if constexpr (kNlistMixedTypes != 0) {{
          int32_t pos = 0;
          for (const auto& kv : nbrs) {{
            if (pos >= kNlistSelTotal) break;
            if (p_nl) p_nl[base + static_cast<std::size_t>(pos)] = static_cast<std::int64_t>(kv.second);
            if (p_nm) p_nm[base + static_cast<std::size_t>(pos)] = {nlist_mask_one};
            ++pos;
          }}
        }} else {{
          int32_t filled[kNlistSelCount] = {{0}};
          for (const auto& kv : nbrs) {{
            const int32_t j = kv.second;
            const int32_t tj = view->type[j];
            if (tj >= 0 && tj < kNlistSelCount) {{
              const int32_t pos = kNlistSelOffsets[tj] + filled[tj];
              if (pos < kNlistSelOffsets[tj + 1]) {{
                if (p_nl) p_nl[base + static_cast<std::size_t>(pos)] = static_cast<std::int64_t>(j);
                if (p_nm) p_nm[base + static_cast<std::size_t>(pos)] = {nlist_mask_one};
                ++filled[tj];
              }}
            }}
          }}
        }}
      }}
    }}
    const int rrc = {prefix}model_run(h->core);
    if (rrc != 0) {{
      h->last_error = "model_run failed with code " + std::to_string(rrc);
      return rrc;
    }}
    if (h_etotal) {{
      {energy_ctype} e_val = static_cast<{energy_ctype}>(0);
      std::memcpy(&e_val, {prefix}model_slot_ptr(h->core, kEnergySlot), sizeof({energy_ctype}));
      *h_etotal = static_cast<double>(e_val) * energy_scale;
    }}
    if (h_e_atom && kAtomEnergySlot >= 0) {{
      const auto* p_ae = reinterpret_cast<const {atom_energy_ctype}*>({prefix}model_slot_ptr(h->core, kAtomEnergySlot));
      for (int32_t i = 0; i < nlocal; ++i) {{
        h_e_atom[i] = static_cast<double>(p_ae[i]) * energy_scale;
      }}
    }}
    double v6[6] = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    if constexpr (kCoordGradSlot >= 0) {{
      const auto* p_cg = reinterpret_cast<const {coord_grad_ctype}*>({prefix}model_slot_ptr(h->core, kCoordGradSlot));
      for (int32_t k = 0; k < nall; ++k) {{
        const double fx = -static_cast<double>(p_cg[static_cast<std::size_t>(k) * 3u + 0u]);
        const double fy = -static_cast<double>(p_cg[static_cast<std::size_t>(k) * 3u + 1u]);
        const double fz = -static_cast<double>(p_cg[static_cast<std::size_t>(k) * 3u + 2u]);
        if (h_f) {{
          const int32_t dst_k = fold_target(k);
          h_f[static_cast<std::size_t>(dst_k) * 3u + 0u] += fx * force_scale;
          h_f[static_cast<std::size_t>(dst_k) * 3u + 1u] += fy * force_scale;
          h_f[static_cast<std::size_t>(dst_k) * 3u + 2u] += fz * force_scale;
        }}
        if (view->compute_virial && h_virial6) {{
          const double xk = view->x[static_cast<std::size_t>(k) * 3u + 0u] * coord_scale;
          const double yk = view->x[static_cast<std::size_t>(k) * 3u + 1u] * coord_scale;
          const double zk = view->x[static_cast<std::size_t>(k) * 3u + 2u] * coord_scale;
          v6[0] += xk * fx;
          v6[1] += yk * fy;
          v6[2] += zk * fz;
          v6[3] += 0.5 * (xk * fy + yk * fx);
          v6[4] += 0.5 * (xk * fz + zk * fx);
          v6[5] += 0.5 * (yk * fz + zk * fy);
        }}
      }}
    }}
    if (view->compute_virial && h_virial6) {{
      for (int c = 0; c < 6; ++c) h_virial6[c] = v6[c] * virial_scale;
    }}
    return 0;
  }} else {{
    // Edge-graph MLIP path (N, E [, P])
    h->row_ptr.assign(static_cast<std::size_t>(nlocal + 1), 0);
    h->edge_i.clear();
    h->edge_j.clear();
    h->edge_dx.clear();

    // Filter active r < rcut edges in canonical local-atom order so per-atom
    // edge slices [row_ptr[i], row_ptr[i+1]) are contiguous for pair_q/pair_k.
    std::vector<int32_t> atom_pos(static_cast<std::size_t>(nlocal), -1);
    for (int32_t ii = 0; ii < view->inum; ++ii) {{
      const int32_t i = view->ilist ? view->ilist[ii] : ii;
      if (i >= 0 && i < nlocal) atom_pos[static_cast<std::size_t>(i)] = ii;
    }}
    for (int32_t i = 0; i < nlocal; ++i) {{
      h->row_ptr[static_cast<std::size_t>(i)] = static_cast<int32_t>(h->edge_i.size());
      if (atom_pos[static_cast<std::size_t>(i)] < 0) continue;
      const int32_t cnt = view->numneigh ? view->numneigh[i] : 0;
      const int32_t* jlist = view->firstneigh ? view->firstneigh[i] : nullptr;
      if (cnt <= 0 || !jlist) continue;
      const double xi = view->x[static_cast<std::size_t>(i) * 3u + 0u] * coord_scale;
      const double yi = view->x[static_cast<std::size_t>(i) * 3u + 1u] * coord_scale;
      const double zi = view->x[static_cast<std::size_t>(i) * 3u + 2u] * coord_scale;
      for (int32_t jj = 0; jj < cnt; ++jj) {{
        const int32_t j = view->neigh_mask ? (jlist[jj] & view->neigh_mask) : jlist[jj];
        if (j < 0 || j >= nall) continue;
        const double dx = view->x[static_cast<std::size_t>(j) * 3u + 0u] * coord_scale - xi;
        const double dy = view->x[static_cast<std::size_t>(j) * 3u + 1u] * coord_scale - yi;
        const double dz = view->x[static_cast<std::size_t>(j) * 3u + 2u] * coord_scale - zi;
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 0.0 && r2 < kRcutSq) {{
          h->edge_i.push_back(i);
          h->edge_j.push_back(j);
          h->edge_dx.push_back(dx);
          h->edge_dx.push_back(dy);
          h->edge_dx.push_back(dz);
        }}
      }}
    }}
    if (h->edge_i.size() > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {{
      h->last_error = "active edge count exceeds int32_t limit";
      return -7;
    }}
    const int32_t n_edges = static_cast<int32_t>(h->edge_i.size());
    h->row_ptr[static_cast<std::size_t>(nlocal)] = n_edges;

    int32_t n_pairs = 0;
    if constexpr (kPSymId >= 0) {{
      std::int64_t p_acc = 0;
      for (int32_t i = 0; i < nlocal; ++i) {{
        const std::int64_t deg = h->row_ptr[static_cast<std::size_t>(i + 1)] - h->row_ptr[static_cast<std::size_t>(i)];
        p_acc += deg * deg;
        if (p_acc > static_cast<std::int64_t>(std::numeric_limits<int32_t>::max())) {{
          h->last_error = "active edge-pair count exceeds int32_t limit";
          return -7;
        }}
      }}
      n_pairs = static_cast<int32_t>(p_acc);
    }}

    std::int32_t sym_extents[{max(1, n_syms)}] = {{0}};
    if constexpr (kNSymId >= 0) sym_extents[kNSymId] = nlocal;
    if constexpr (kESymId >= 0) sym_extents[kESymId] = n_edges;
    if constexpr (kPSymId >= 0) sym_extents[kPSymId] = n_pairs;
    const int prc = {prefix}model_prepare(h->core, sym_extents, static_cast<std::size_t>(kNumSyms));
    if (prc != 0) {{
      h->last_error = "model_prepare failed with code " + std::to_string(prc);
      return prc;
    }}

    if constexpr (kDstTypeSlot >= 0) {{
      auto* p_dt = reinterpret_cast<std::int64_t*>({prefix}model_slot_ptr(h->core, kDstTypeSlot));
      for (int32_t i = 0; i < nlocal; ++i) p_dt[i] = static_cast<std::int64_t>(view->type[i]);
    }}
    if (n_edges > 0) {{
      if constexpr (kEdgeVecSlot >= 0) {{
        auto* p_ev = reinterpret_cast<{edge_vec_ctype}*>({prefix}model_slot_ptr(h->core, kEdgeVecSlot));
        for (int32_t e = 0; e < n_edges; ++e) {{
          p_ev[static_cast<std::size_t>(e) * 3u + 0u] = static_cast<{edge_vec_ctype}>(h->edge_dx[static_cast<std::size_t>(e) * 3u + 0u]);
          p_ev[static_cast<std::size_t>(e) * 3u + 1u] = static_cast<{edge_vec_ctype}>(h->edge_dx[static_cast<std::size_t>(e) * 3u + 1u]);
          p_ev[static_cast<std::size_t>(e) * 3u + 2u] = static_cast<{edge_vec_ctype}>(h->edge_dx[static_cast<std::size_t>(e) * 3u + 2u]);
        }}
      }}
      if constexpr (kDstIdxSlot >= 0) {{
        auto* p_di = reinterpret_cast<std::int64_t*>({prefix}model_slot_ptr(h->core, kDstIdxSlot));
        for (int32_t e = 0; e < n_edges; ++e) p_di[e] = static_cast<std::int64_t>(h->edge_i[static_cast<std::size_t>(e)]);
      }}
      if constexpr (kSrcIdxSlot >= 0) {{
        auto* p_si = reinterpret_cast<std::int64_t*>({prefix}model_slot_ptr(h->core, kSrcIdxSlot));
        for (int32_t e = 0; e < n_edges; ++e) {{
          int32_t j = h->edge_j[static_cast<std::size_t>(e)];
          if (j >= nlocal) {{
            if (!view->ghost_owner) {{
              h->last_error = "ghost_owner is required when nall > nlocal for edge-graph CPU MLIP";
              return -3;
            }}
            j = view->ghost_owner[j];
            if (j < 0 || j >= nlocal) {{
              h->last_error = "ghost_owner out of range [0, nlocal)";
              return -3;
            }}
          }}
          p_si[e] = static_cast<std::int64_t>(j);
        }}
      }}
      if constexpr (kDstTypeESlot >= 0) {{
        auto* p_dte = reinterpret_cast<std::int64_t*>({prefix}model_slot_ptr(h->core, kDstTypeESlot));
        for (int32_t e = 0; e < n_edges; ++e) p_dte[e] = static_cast<std::int64_t>(view->type[h->edge_i[static_cast<std::size_t>(e)]]);
      }}
      if constexpr (kSrcTypeESlot >= 0) {{
        auto* p_ste = reinterpret_cast<std::int64_t*>({prefix}model_slot_ptr(h->core, kSrcTypeESlot));
        for (int32_t e = 0; e < n_edges; ++e) p_ste[e] = static_cast<std::int64_t>(view->type[h->edge_j[static_cast<std::size_t>(e)]]);
      }}
      if constexpr (kEdgeMaskSlot >= 0) {{
        auto* p_em = reinterpret_cast<{edge_mask_ctype}*>({prefix}model_slot_ptr(h->core, kEdgeMaskSlot));
        for (int32_t e = 0; e < n_edges; ++e) p_em[e] = {edge_mask_one};
      }}
    }}
    if constexpr (kPSymId >= 0) {{
      if (n_pairs > 0) {{
        std::int64_t* p_pq = (kPairQSlot >= 0) ? reinterpret_cast<std::int64_t*>({prefix}model_slot_ptr(h->core, kPairQSlot)) : nullptr;
        std::int64_t* p_pk = (kPairKSlot >= 0) ? reinterpret_cast<std::int64_t*>({prefix}model_slot_ptr(h->core, kPairKSlot)) : nullptr;
        std::int64_t* p_pd = (kPairDstSlot >= 0) ? reinterpret_cast<std::int64_t*>({prefix}model_slot_ptr(h->core, kPairDstSlot)) : nullptr;
        std::size_t p_cur = 0;
        for (int32_t i = 0; i < nlocal; ++i) {{
          const int32_t eb = h->row_ptr[static_cast<std::size_t>(i)];
          const int32_t ee = h->row_ptr[static_cast<std::size_t>(i + 1)];
          for (int32_t a = eb; a < ee; ++a) {{
            for (int32_t b = eb; b < ee; ++b) {{
              if (p_pq) p_pq[p_cur] = static_cast<std::int64_t>(a);
              if (p_pk) p_pk[p_cur] = static_cast<std::int64_t>(b);
              if (p_pd) p_pd[p_cur] = static_cast<std::int64_t>(i);
              ++p_cur;
            }}
          }}
        }}
      }}
    }}

    const int rrc = {prefix}model_run(h->core);
    if (rrc != 0) {{
      h->last_error = "model_run failed with code " + std::to_string(rrc);
      return rrc;
    }}
    if (h_etotal) {{
      {energy_ctype} e_val = static_cast<{energy_ctype}>(0);
      std::memcpy(&e_val, {prefix}model_slot_ptr(h->core, kEnergySlot), sizeof({energy_ctype}));
      *h_etotal = static_cast<double>(e_val) * energy_scale;
    }}
    if (h_e_atom && kAtomEnergySlot >= 0) {{
      const auto* p_ae = reinterpret_cast<const {atom_energy_ctype}*>({prefix}model_slot_ptr(h->core, kAtomEnergySlot));
      for (int32_t i = 0; i < nlocal; ++i) {{
        h_e_atom[i] = static_cast<double>(p_ae[i]) * energy_scale;
      }}
    }}
    double v6[6] = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    if (n_edges > 0 && kEdgeGradSlot >= 0) {{
      const auto* p_eg = reinterpret_cast<const {edge_grad_ctype}*>({prefix}model_slot_ptr(h->core, kEdgeGradSlot));
      for (int32_t e = 0; e < n_edges; ++e) {{
        const int32_t i = h->edge_i[static_cast<std::size_t>(e)];
        const int32_t j = h->edge_j[static_cast<std::size_t>(e)];
        const double gx = static_cast<double>(p_eg[static_cast<std::size_t>(e) * 3u + 0u]);
        const double gy = static_cast<double>(p_eg[static_cast<std::size_t>(e) * 3u + 1u]);
        const double gz = static_cast<double>(p_eg[static_cast<std::size_t>(e) * 3u + 2u]);
        if (h_f) {{
          const int32_t dst_j = fold_target(j);
          h_f[static_cast<std::size_t>(i) * 3u + 0u] += gx * force_scale;
          h_f[static_cast<std::size_t>(i) * 3u + 1u] += gy * force_scale;
          h_f[static_cast<std::size_t>(i) * 3u + 2u] += gz * force_scale;
          h_f[static_cast<std::size_t>(dst_j) * 3u + 0u] -= gx * force_scale;
          h_f[static_cast<std::size_t>(dst_j) * 3u + 1u] -= gy * force_scale;
          h_f[static_cast<std::size_t>(dst_j) * 3u + 2u] -= gz * force_scale;
        }}
        if ((view->compute_virial && h_virial6) || h_atom_virial6) {{
          const double dx = h->edge_dx[static_cast<std::size_t>(e) * 3u + 0u];
          const double dy = h->edge_dx[static_cast<std::size_t>(e) * 3u + 1u];
          const double dz = h->edge_dx[static_cast<std::size_t>(e) * 3u + 2u];
          const double w0 = -dx * gx;
          const double w1 = -dy * gy;
          const double w2 = -dz * gz;
          const double w3 = -0.5 * (dx * gy + dy * gx);
          const double w4 = -0.5 * (dx * gz + dz * gx);
          const double w5 = -0.5 * (dy * gz + dz * gy);
          v6[0] += w0; v6[1] += w1; v6[2] += w2; v6[3] += w3; v6[4] += w4; v6[5] += w5;
          if (h_atom_virial6) {{
            const int32_t dst_j = fold_target(j);
            const std::size_t ib = static_cast<std::size_t>(i) * 6u;
            const std::size_t jb = static_cast<std::size_t>(dst_j) * 6u;
            const double s_half = 0.5 * virial_scale;
            h_atom_virial6[ib + 0u] += w0 * s_half;
            h_atom_virial6[ib + 1u] += w1 * s_half;
            h_atom_virial6[ib + 2u] += w2 * s_half;
            h_atom_virial6[ib + 3u] += w3 * s_half;
            h_atom_virial6[ib + 4u] += w4 * s_half;
            h_atom_virial6[ib + 5u] += w5 * s_half;
            h_atom_virial6[jb + 0u] += w0 * s_half;
            h_atom_virial6[jb + 1u] += w1 * s_half;
            h_atom_virial6[jb + 2u] += w2 * s_half;
            h_atom_virial6[jb + 3u] += w3 * s_half;
            h_atom_virial6[jb + 4u] += w4 * s_half;
            h_atom_virial6[jb + 5u] += w5 * s_half;
          }}
        }}
      }}
    }}
    if (view->compute_virial && h_virial6) {{
      for (int c = 0; c < 6; ++c) h_virial6[c] = v6[c] * virial_scale;
    }}
    return 0;
  }}
}}

{fn_qual}int32_t {fn_prefix}eval_host(
    {handle_type} h,
    const gqc_mlip_cuda_host_view_t* view,
    double* h_f,
    double* h_e_atom,
    double* h_etotal,
    double* h_virial6) {{
  return {fn_prefix}eval_host_ex(h, view, h_f, h_e_atom, h_etotal, h_virial6, nullptr);
}}

{fn_qual}const char* {fn_prefix}last_error({handle_type} handle) {{
  if (handle && !handle->last_error.empty()) return handle->last_error.c_str();
  return g_{prefix}cpu_last_error.c_str();
}}

{abi_close}
"""


@dataclass(frozen=True)
class MlipCpuArtifact:
    """Exported standalone OpenMP C++17 CPU MLIP library, external weights, and manifest."""

    out_dir: Path
    so_path: Path
    weights_path: Path
    cpp_path: Path
    manifest_path: Path
    manifest: dict[str, typing.Any]


def compile_mlip_cpu_bundle(
    traced: TracedMlipProgram,
    spec: MlipModelSpec,
    out_dir: str | Path,
    *,
    model_id: str,
    species: typing.Sequence[str] | None = None,
    precision_mode: str = "fp32",
    weight_storage_dtype: str = "float32",
    cxx: str | None = None,
    openmp: bool = True,
    strip_binary: bool = True,
    keep_cpp: bool = True,
) -> MlipCpuArtifact:
    """Compile any traced edge-graph or dense-nlist MLIP into a standalone CPU ``.so`` + ``.weights.bin``.

    Thin MLIP wrapper around :func:`generative_compiler.export_program` with
    :func:`~generative_compiler.mlip.bridges.lammps_abi_bridge`.
    """
    if precision_mode not in ("fp64", "fp32"):
        raise ValueError(
            f"CPU MLIP precision_mode must be 'fp64' or 'fp32', got {precision_mode!r}"
        )
    if precision_mode == "fp64" and weight_storage_dtype == "float32":
        weight_storage_dtype = "float64"
    bridge = lammps_abi_bridge(
        spec,
        model_id=model_id,
        species=species,
        precision_mode=precision_mode,
    )
    art = export_program(
        traced,
        out_dir,
        target="cpu",
        name=model_id,
        weight_storage_dtype=weight_storage_dtype,
        prefix="gqc_",
        bridge=bridge,
        cpu=CpuCompileOptions(
            cxx=cxx,
            openmp=openmp,
            strict_fp_contract=False,
            compiler_cache=None,
            strip_binary=strip_binary,
            keep_source=keep_cpp,
        ),
    )
    assert art.so_path is not None and art.weights_path is not None
    return MlipCpuArtifact(
        out_dir=art.out_dir,
        so_path=art.so_path,
        weights_path=art.weights_path,
        cpp_path=art.cpp_path
        if art.cpp_path is not None
        else art.out_dir / f"{model_id}.cpp",
        manifest_path=art.manifest_path,
        manifest=art.manifest,
    )


def export_mlip_cpu(
    source: str | Path,
    out_dir: str | Path,
    *,
    model_id: str,
    frontend: str = "auto",
    species: typing.Sequence[str] | None = None,
    precision_mode: str = "fp32",
    weight_storage_dtype: str = "float32",
    cxx: str | None = None,
    openmp: bool = True,
    **frontend_kwargs: typing.Any,
) -> MlipCpuArtifact:
    """Model-agnostic MLIP -> Array API -> TensorIR -> OpenMP C++17 CPU ``.so`` compiler."""
    if precision_mode not in ("fp64", "fp32"):
        raise ValueError(
            f"CPU MLIP precision_mode must be 'fp64' or 'fp32', got {precision_mode!r}"
        )
    if precision_mode == "fp64":
        if "edge_dtype" not in frontend_kwargs:
            frontend_kwargs["edge_dtype"] = "float64"
        if weight_storage_dtype == "float32":
            weight_storage_dtype = "float64"
    traced, spec = load_and_trace_mlip(
        source, frontend=frontend, species=species, **frontend_kwargs
    )
    return compile_mlip_cpu_bundle(
        traced,
        spec,
        out_dir,
        model_id=model_id,
        species=species,
        precision_mode=precision_mode,
        weight_storage_dtype=weight_storage_dtype,
        cxx=cxx,
        openmp=openmp,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", "--checkpoint", dest="source", required=True)
    parser.add_argument("--frontend", default="auto")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--species", nargs="+", default=None)
    parser.add_argument("--precision", choices=("fp64", "fp32"), default="fp32")
    parser.add_argument("--cxx", default=None)
    parser.add_argument("--no-openmp", action="store_true")
    args = parser.parse_args(argv)

    art = export_mlip_cpu(
        args.source,
        args.out_dir,
        model_id=args.model_id,
        frontend=args.frontend,
        species=args.species,
        precision_mode=args.precision,
        cxx=args.cxx,
        openmp=not args.no_openmp,
    )
    print(json.dumps(art.manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
