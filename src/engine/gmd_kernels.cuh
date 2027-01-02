// SPDX-License-Identifier: GPL-3.0-or-later
// GPU-resident MD host orchestration helpers and runtime bridges for GenerativeMD
// (zero hand-written `__global__` kernels; all device kernels are compiled at build
// time via `generative-compiler` into `gmd_lowir_ops.cuh`, `gmd_lowir_aux.cuh`,
// `gmd_lowir_spatial.cuh`, `gmd_fused_loops.cuh`, `gmd_indexed_kernels.cuh`,
// `gmd_spatial_pairs.cuh`, `gmd_particle_mesh.cuh`, `gmd_constraints.cuh`,
// `gmd_frame_pullback.cuh`, `gmd_periodic_spline2d.cuh`, and `gmd_dense_fourier.cuh`).

#ifndef GENERATIVEMD_GMD_KERNELS_CUH
#define GENERATIVEMD_GMD_KERNELS_CUH

#include <dlfcn.h>
#include <generativeqc/c_api/mlip_cuda.h>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "gmd_cell.hpp"
#include "gmd_device_runtime.hpp"
#include "gmd_lowir_aux.cuh"
#include "gmd_lowir_ops.cuh"
#include "gmd_lowir_spatial.cuh"

// Unpack a `gmd::GmdBox` into the hardware-agnostic scalar argument list consumed
// by `generative-compiler` `low_ir` kernels (zero C++ struct ABI coupling).
#define GMD_CELL_ARGS(c)                                                         \
  (c).lo[0], (c).lo[1], (c).lo[2], (c).lx, (c).ly, (c).lz, (c).xy, (c).xz,      \
      (c).yz, (c).inv_lx, (c).inv_ly, (c).inv_lz, (c).hinv_xy, (c).hinv_xz,      \
      (c).hinv_yz, (c).h_perp[0], (c).h_perp[1], (c).h_perp[2], (c).r_voronoi_sq,\
      (c).pbc[0], (c).pbc[1], (c).pbc[2], (c).is_triclinic

namespace gmd {

static_assert(offsetof(GmdBox, yz) - offsetof(GmdBox, lx) == 5 * sizeof(double),
              "GmdBox::lx..yz must be 6 contiguous doubles for device cell override");

// Forward lifecycle helpers into `gmd::` from the hardware-agnostic runtime layer `gmd::dev`.
using dev::alloc_dev;
using dev::destroy_events_all;
using dev::destroy_streams_all;
using dev::free_dev_all;
using dev::realloc_dev;

inline void check_cuda_call(dev::StatusCode e, const char* what) { dev::check_status(e, what); }
template <typename T>
inline void free_dev_ptr(T*& p) {
  dev::free_dev(p);
}
template <typename T>
inline void alloc_host(T*& p, size_t count, const char* what = "alloc_pinned") {
  dev::alloc_pinned(p, count, what);
}
template <typename... Ts>
inline void free_host_all(Ts*&... ps) {
  dev::free_pinned_all(ps...);
}
template <typename T>
inline void upload_dev(T*& p, const T* src, size_t count, const char* what = "upload_dev") {
  dev::upload_sync(p, src, count, what);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
// Minimum-image displacement helper still referenced by cluster/water NB headers until
// their remaining kernels migrate to `low_ir`.
__device__ __forceinline__ void mic_delta(
    double ax, double ay, double az,
    double bx, double by, double bz,
    const GmdBox& cell,
    double& dx, double& dy, double& dz) {
  cell.mic_delta(ax, ay, az, bx, by, bz, dx, dy, dz);
}

__device__ __forceinline__ bool image_in_slab(double u, double L, int s, double r_list) {
  if (s == 0) return true;
  if (s > 0) return (u + static_cast<double>(s - 1) * L) < r_list;
  return ((L - u) + static_cast<double>(-s - 1) * L) < r_list;
}
#endif

// Shared O(N) GPU 3D cell-list + warp-per-atom CSR neighbor list builder reused across
// single-GPU, multi-GPU DD, and distributed MPI DD engines.
template <typename EnsureEdgeCapFn>
inline int32_t build_gpu_csr_nlist(
    int32_t nlocal, int32_t nall,
    const double cell_origin[3], const double inv_cell_h[3], const int32_t nc[3],
    double r_list,
    const double* d_x,
    int32_t* d_atom_cell, int32_t* d_cell_counts, int32_t* d_cell_start,
    int32_t* d_cell_write, float4* d_cell_x4,
    int32_t* d_nlist_cnt, int32_t* d_row_ptr, int32_t*& d_col_idx,
    void* d_cub_tmp, size_t cub_tmp_bytes,
    int32_t* h_scalar_i32,
    EnsureEdgeCapFn&& ensure_edge_cap,
    dev::StreamHandle stream) {
  const int32_t ncells = nc[0] * nc[1] * nc[2];
  const uint32_t blk_all = static_cast<uint32_t>((nall + 255) / 256);
  dev::zero_async(d_cell_counts, static_cast<size_t>(ncells + 1), stream,
                  "nlist memset cell_counts");
  dev::check_status(
      compiled_spatial::launch_count_cells(
          nall, cell_origin[0], cell_origin[1], cell_origin[2],
          inv_cell_h[0], inv_cell_h[1], inv_cell_h[2],
          nc[0], nc[1], nc[2], d_x, d_atom_cell, d_cell_counts,
          blk_all, 256u, 0, stream),
      "nlist count_cells");

  dev::exclusive_sum_async(d_cub_tmp, cub_tmp_bytes, d_cell_counts, d_cell_start, ncells + 1,
                           stream, "nlist ExclusiveSum cells");
  dev::copy_d2d_async(d_cell_write, d_cell_start, static_cast<size_t>(ncells), stream,
                      "nlist copy cell_write");
  dev::check_status(
      compiled_spatial::launch_scatter_cells(
          nall, d_x, d_atom_cell, d_cell_write,
          reinterpret_cast<float*>(d_cell_x4), nullptr,
          blk_all, 256u, 0, stream),
      "nlist scatter_cells");

  const float r_csr_f = static_cast<float>(r_list) + 1e-3f;
  const float r_csr_sq_f = r_csr_f * r_csr_f;
  dev::zero_async(d_nlist_cnt + nlocal, 1, stream, "nlist memset sentinel");
  const float* d_cell_x4_f = reinterpret_cast<const float*>(d_cell_x4);
  auto launch_nlist = [&](auto fill_tag, int32_t* row_arg, int32_t* col_arg) {
    constexpr bool kFill = decltype(fill_tag)::value;
    if (nlocal <= 512) {
      if constexpr (kFill) {
        dev::check_status(
            compiled_spatial::launch_nlist_warp_1_fill(
                nlocal, nc[0], nc[1], nc[2], r_csr_sq_f,
                d_x, d_atom_cell, d_cell_start, d_cell_x4_f, row_arg, col_arg,
                static_cast<uint32_t>(nlocal), 32u, 0, stream),
            "nlist warp1_fill");
      } else {
        dev::check_status(
            compiled_spatial::launch_nlist_warp_1_count(
                nlocal, nc[0], nc[1], nc[2], r_csr_sq_f,
                d_x, d_atom_cell, d_cell_start, d_cell_x4_f, row_arg, col_arg,
                static_cast<uint32_t>(nlocal), 32u, 0, stream),
            "nlist warp1_count");
      }
    } else {
      const uint32_t grid4 = static_cast<uint32_t>((nlocal + 3) / 4);
      if constexpr (kFill) {
        dev::check_status(
            compiled_spatial::launch_nlist_warp_4_fill(
                nlocal, nc[0], nc[1], nc[2], r_csr_sq_f,
                d_x, d_atom_cell, d_cell_start, d_cell_x4_f, row_arg, col_arg,
                grid4, 128u, 0, stream),
            "nlist warp4_fill");
      } else {
        dev::check_status(
            compiled_spatial::launch_nlist_warp_4_count(
                nlocal, nc[0], nc[1], nc[2], r_csr_sq_f,
                d_x, d_atom_cell, d_cell_start, d_cell_x4_f, row_arg, col_arg,
                grid4, 128u, 0, stream),
            "nlist warp4_count");
      }
    }
  };
  launch_nlist(std::false_type{}, d_nlist_cnt, nullptr);

  dev::exclusive_sum_async(d_cub_tmp, cub_tmp_bytes, d_nlist_cnt, d_row_ptr, nlocal + 1, stream,
                           "nlist ExclusiveSum edges");
  dev::copy_d2h_async(h_scalar_i32, d_row_ptr + nlocal, 1, stream, "nlist D2H total_edges");
  dev::sync_stream(stream, "nlist sync");
  const int32_t total_edges = *h_scalar_i32;

  ensure_edge_cap(total_edges);
  if (total_edges > 0) {
    launch_nlist(std::true_type{}, d_row_ptr, d_col_idx);
  }
  return total_edges;
}

// Construct a populated `gqc_mlip_cuda_nlist_view_t` for CSR or CELL_AUTO evaluation.
inline gqc_mlip_cuda_nlist_view_t make_csr_nlist_view(
    int32_t nlocal, int32_t nall,
    const int32_t* d_row_ptr, const int32_t* d_col_idx, int32_t total_edges,
    const double* d_x, const int32_t* d_type,
    const int32_t* d_tag, const int32_t* d_map_array, int32_t map_tag_max,
    int32_t ago, bool compute_e, bool compute_v,
    bool use_cell_auto = false, double skin_ang = 0.0) {
  gqc_mlip_cuda_nlist_view_t nv{};
  nv.nlocal = nlocal;
  nv.nall = nall;
  nv.inum = nlocal;
  if (use_cell_auto) {
    nv.neigh_stride = static_cast<int32_t>(std::llround(std::max(0.0, skin_ang) * 1000.0));
    nv.neigh_layout = GQC_MLIP_NLIST_LAYOUT_CELL_AUTO;
  } else {
    nv.d_neighbors = d_col_idx;
    nv.d_row_ptr = d_row_ptr;
    nv.neigh_stride = total_edges;
    nv.neigh_layout = GQC_MLIP_NLIST_LAYOUT_CSR;
  }
  nv.d_x = d_x;
  nv.d_type = d_type;
  nv.d_tag = d_tag;
  nv.d_map_array = d_map_array;
  nv.tag_size = static_cast<int32_t>(sizeof(int32_t));
  nv.map_tag_max = map_tag_max;
  nv.coord_to_angstrom = 1.0;
  nv.energy_from_ev = 1.0;
  nv.force_from_ev_ang = 1.0;
  nv.virial_from_ev = 1.0;
  nv.ago = ago;
  nv.compute_energy = compute_e ? 1 : 0;
  nv.compute_virial = compute_v ? 1 : 0;
  nv.newton_pair = 0;
  return nv;
}

// Shared GQC MLIP CUDA `.so` loader (dlopen + dlsym + ABI verification + create).
// Cleans up `dl` and resets outputs before throwing on any failure.
inline void open_mlip_cuda_so(const char* so_path,
                              const char* weights_path,
                              void*& dl,
                              gqc_mlip_cuda_handle_t& handle,
                              const gqc_mlip_cuda_info_t*& info,
                              gqc_mlip_cuda_destroy_fn& destroy_fn,
                              gqc_mlip_cuda_eval_device_fn& eval_dev,
                              gqc_mlip_cuda_last_error_fn& last_err,
                              gqc_mlip_cuda_eval_device_async_fn* eval_dev_async = nullptr,
                              bool auto_weights_bin = false) {
  auto cleanup = [&]() {
    if (handle && destroy_fn) destroy_fn(handle);
    handle = nullptr;
    if (dl) dlclose(dl);
    dl = nullptr;
    info = nullptr;
    destroy_fn = nullptr;
    eval_dev = nullptr;
    last_err = nullptr;
    if (eval_dev_async) *eval_dev_async = nullptr;
  };
  dl = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!dl) {
    throw std::runtime_error(std::string("Failed to dlopen ") + so_path + ": " +
                             (dlerror() ? dlerror() : "unknown"));
  }
  auto get_info = reinterpret_cast<gqc_mlip_cuda_get_info_fn>(dlsym(dl, "gqc_mlip_cuda_get_info"));
  auto create_fn = reinterpret_cast<gqc_mlip_cuda_create_fn>(dlsym(dl, "gqc_mlip_cuda_create"));
  destroy_fn = reinterpret_cast<gqc_mlip_cuda_destroy_fn>(dlsym(dl, "gqc_mlip_cuda_destroy"));
  eval_dev = reinterpret_cast<gqc_mlip_cuda_eval_device_fn>(dlsym(dl, "gqc_mlip_cuda_eval_device"));
  if (eval_dev_async) {
    *eval_dev_async = reinterpret_cast<gqc_mlip_cuda_eval_device_async_fn>(
        dlsym(dl, "gqc_mlip_cuda_eval_device_async"));
  }
  last_err = reinterpret_cast<gqc_mlip_cuda_last_error_fn>(dlsym(dl, "gqc_mlip_cuda_last_error"));
  if (!get_info || !create_fn || !destroy_fn || !eval_dev) {
    cleanup();
    throw std::runtime_error(std::string("Shared library ") + so_path +
                             " is missing gqc_mlip_cuda_* ABI symbols");
  }
  info = get_info();
  if (!info || info->abi_version != GQC_MLIP_CUDA_ABI_VERSION) {
    cleanup();
    throw std::runtime_error(std::string("Incompatible GQC MLIP CUDA ABI in ") + so_path);
  }
  std::string wpath = (weights_path && weights_path[0]) ? std::string(weights_path) : std::string();
  if (wpath.empty() && auto_weights_bin) {
    std::string sp(so_path);
    if (sp.size() > 3 && sp.substr(sp.size() - 3) == ".so") {
      std::string cand = sp.substr(0, sp.size() - 3) + ".weights.bin";
      std::ifstream ifs(cand, std::ios::binary);
      if (ifs.good()) wpath = cand;
    }
  }
  if (create_fn(wpath.empty() ? nullptr : wpath.c_str(), &handle) != 0 || !handle) {
    std::string diag = last_err ? last_err(nullptr) : "unknown";
    cleanup();
    throw std::runtime_error(std::string("gqc_mlip_cuda_create failed for ") + so_path + ": " +
                             diag);
  }
}

// Map system species names to compiled model type indices.
inline std::vector<int32_t> map_species_to_model_types(
    const std::vector<std::string>& species_names,
    const gqc_mlip_cuda_info_t* info,
    const char* so_path,
    bool strict_t_ordinal) {
  const int32_t n_species = static_cast<int32_t>(species_names.size());
  std::vector<int32_t> mapping(n_species, 0);
  for (int32_t s = 0; s < n_species; ++s) {
    const std::string& sym = species_names[s];
    int found = -1;
    for (int32_t a = 0; a < info->n_types; ++a) {
      if (sym == info->type_names[a]) {
        found = a;
        break;
      }
    }
    if (found < 0 && s < info->n_types) {
      const bool allow_ordinal =
          !strict_t_ordinal ||
          (sym.size() >= 2 && sym[0] == 'T' && std::isdigit(static_cast<unsigned char>(sym[1])));
      if (allow_ordinal) found = s;
    }
    if (found < 0) {
      throw std::runtime_error("Element '" + sym + "' not found in model " +
                               (info->model_id ? info->model_id : so_path));
    }
    mapping[s] = found;
  }
  return mapping;
}

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_KERNELS_CUH
