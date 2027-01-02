// SPDX-License-Identifier: GPL-3.0-or-later
// Core GPU/CPU engine lifecycle, neighbor-list/constraint management, force evaluation,
// and engine construction (`gmd::engine_create_impl`).

#include "gmd_engine_internal.hpp"

#include "gmd_cpu_engine.hpp"
#include "gmd_formats.hpp"
#include "gmd_progress.hpp"

#ifdef GMD_HAS_GPU
#include "gmd_constraints.cuh"
#include "gmd_frame_pullback.cuh"
#include "gmd_fused_loops.cuh"
#include "gmd_indexed_kernels.cuh"
#include "gmd_kernels.hpp"
#include "gmd_periodic_spline2d.cuh"
#include "gmd_pme_excl.cuh"
#include "gmd_spatial_pairs.cuh"

#include <cctype>
#include <cstddef>

static_assert(
    offsetof(gmd::GmdBox, hinv_yz) - offsetof(gmd::GmdBox, lx) == 11 * sizeof(double) &&
        offsetof(gmd::GmdBox, inv_lx) - offsetof(gmd::GmdBox, lx) == 6 * sizeof(double),
    "GmdBox H/H^-1 fields must remain 12 contiguous doubles for compiler bonded kernels");
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gmd {

std::string& last_global_error() {
  thread_local std::string err;
  return err;
}

#ifdef GMD_HAS_GPU
void LoadedBundle::close() {
  gmd::dev::free_dev_all(
      d_sys_to_model, d_model_type, d_active_atoms, d_tmp_f, d_dprc_centers, d_dprc_center_x,
      d_dprc_is_center, d_dprc_types, d_dprc_count, d_halo_idx, d_halo_type, d_halo_x,
      d_halo_f, d_halo_tag, d_halo_map, d_halo_cnt, d_halo_row_ptr, d_halo_col_idx);
  cap_tmp_f = 0;
  cap_halo_edges = 0;
  if (sub_eng) {
    gmd_engine_destroy(sub_eng);
    sub_eng = nullptr;
  }
  // Destroy the C ABI model instance BEFORE closing the shared library that owns its code.
  if (handle && destroy_fn) destroy_fn(handle);
  handle = nullptr;
  dl.close();
}
#endif

}  // namespace gmd

gmd_engine_t::gmd_engine_t() = default;
gmd_engine_t::~gmd_engine_t() { destroy(); }

#ifdef GMD_HAS_GPU

void gmd_engine_t::update_box_grid() {
  sync_cell();
  const double r_list = ghost_rcut + skin;
  double aabb_min[3], aabb_max[3];
  cell.ghost_aabb(r_list, aabb_min, aabb_max);
  const double cell_rc = std::max(engine_csr_rcut + skin, 1.0);
  for (int a = 0; a < 3; ++a) {
    if (pbc[a] && ghost_rcut > 0.0) {
      n_img[a] = std::max(1, static_cast<int32_t>(std::ceil((r_list + 1e-6) / cell.h_perp[a])));
    } else {
      n_img[a] = 0;
    }
    cell_origin[a] = aabb_min[a];
    const double span = std::max(aabb_max[a] - aabb_min[a], 1e-3);
    nc[a] = std::max(1, static_cast<int32_t>(std::floor(span / cell_rc)));
    inv_cell_h[a] = static_cast<double>(nc[a]) / span;
  }
  const int32_t ncells = nc[0] * nc[1] * nc[2];
  if (need_engine_csr) {
    ensure_cell_cap(ncells);
    ensure_cub_cap(std::max(nlocal + 1, ncells + 1));
  } else {
    ensure_cub_cap(nlocal + 1);
  }
  grid_dirty = false;
}

void gmd_engine_t::snapshot_cell_hold() {
  cell_hold = cell;
  const double r_list = ghost_rcut + skin;
  const double r_list_w = water_nb.active ? (nb_rcut + 2.0 * water_nb.r_oh + skin) : 0.0;
  const double r_max = std::max(r_list, r_list_w);
  for (int a = 0; a < 3; ++a) {
    if (pbc[a] && r_max > 0.0) {
      const int32_t req =
          std::max<int32_t>(1, static_cast<int32_t>(std::ceil((r_max + 1e-6) / cell.h_perp[a])));
      n_img_hold[a] = std::max(n_img[a], req);
    } else {
      n_img_hold[a] = 0;
    }
  }
  has_cell_hold = true;
}

double gmd_engine_t::compute_cell_shift_delta(bool& image_count_grew) const {
  image_count_grew = false;
  if (!has_cell_hold) {
    image_count_grew = true;
    return 1e30;
  }
  const double r_list = ghost_rcut + skin;
  const double r_list_w = water_nb.active ? (nb_rcut + 2.0 * water_nb.r_oh + skin) : 0.0;
  const double r_max = std::max(r_list, r_list_w);
  for (int a = 0; a < 3; ++a) {
    if (pbc[a] && r_max > 0.0) {
      const int32_t req =
          std::max<int32_t>(1, static_cast<int32_t>(std::ceil((r_max + 1e-6) / cell.h_perp[a])));
      if (req > n_img_hold[a]) image_count_grew = true;
    }
  }
  return gmd::compute_box_shift_delta(cell, cell_hold, n_img_hold);
}

void gmd_engine_t::ensure_cub_cap(int32_t max_items) {
  const size_t need =
      gmd::dev::exclusive_sum_temp_bytes<int32_t>(max_items, "engine.exclusive_sum_bytes");
  if (need > cub_tmp_bytes) {
    cub_tmp_bytes = std::max<size_t>(need, 4096);
    gmd::dev::free_dev(d_cub_tmp);
    gmd::dev::alloc_bytes(d_cub_tmp, cub_tmp_bytes, "engine.cub_tmp");
  }
}

void gmd_engine_t::ensure_cell_cap(int32_t ncells) {
  if (ncells <= cap_cells) return;
  cap_cells = ncells + 64;
  const size_t c = static_cast<size_t>(cap_cells) + 1;
  gmd::realloc_dev(d_cell_counts, c, "cell_counts");
  gmd::realloc_dev(d_cell_start, c, "cell_start");
  gmd::realloc_dev(d_cell_write, c, "cell_write");
}

void gmd_engine_t::ensure_nall_cap(int32_t req_nall, bool preserve_local) {
  if (req_nall <= cap_nall) return;
  const int32_t new_cap = req_nall + req_nall / 4 + 256;
  const size_t n = static_cast<size_t>(new_cap);
  double *nx = nullptr, *nf = nullptr;
  int32_t *ntype = nullptr, *ntag = nullptr, *nac = nullptr;
  gmd::dev::Vec4f* ncx4 = nullptr;
  gmd::alloc_dev(nx, n * 3, "x");
  gmd::alloc_dev(nf, n * 3, "f");
  gmd::alloc_dev(ntype, n, "sys_type");
  gmd::alloc_dev(ntag, n, "tag");
  if (need_engine_csr) {
    gmd::alloc_dev(nac, n, "atom_cell");
    gmd::alloc_dev(ncx4, n, "cell_x4");
  }
  if (preserve_local && d_x) {
    gmd::dev::copy_d2d_async(nx, d_x, static_cast<size_t>(nlocal) * 3, stream, "engine.grow_x");
    gmd::dev::copy_d2d_async(ntype, d_sys_type, static_cast<size_t>(nlocal), stream,
                             "engine.grow_type");
    gmd::dev::copy_d2d_async(ntag, d_tag, static_cast<size_t>(nlocal), stream, "engine.grow_tag");
    gmd::dev::sync_stream(stream, "engine.grow_sync");
  }
  gmd::free_dev_all(d_x, d_f, d_sys_type, d_tag, d_atom_cell, d_cell_x4);
  d_x = nx;
  d_f = nf;
  d_sys_type = ntype;
  d_tag = ntag;
  d_atom_cell = nac;
  d_cell_x4 = ncx4;
  cap_nall = new_cap;

  if (!single_model_direct_types) {
    for (auto& m : models) {
      if (!m.has_subset) gmd::realloc_dev(m.d_model_type, n, "model_type");
    }
  }
}

void gmd_engine_t::ensure_ghost_cap(int32_t req_ghosts) {
  if (req_ghosts <= cap_ghosts) return;
  cap_ghosts = req_ghosts + req_ghosts / 4 + 256;
  gmd::realloc_dev(d_ghost_owner, static_cast<size_t>(cap_ghosts), "ghost_owner");
  gmd::realloc_dev(d_ghost_shift, static_cast<size_t>(cap_ghosts), "ghost_shift");
}

void gmd_engine_t::ensure_edge_cap(int32_t req_edges) {
  if (req_edges <= cap_edges) return;
  cap_edges = req_edges + req_edges / 4 + 1024;
  gmd::realloc_dev(d_col_idx, static_cast<size_t>(cap_edges), "col_idx");
}

void gmd_engine_t::rebuild_neighbors(bool solute_only) {
  invalidate_topo_graph();
  if (!solute_only && grid_dirty) {
    update_box_grid();
  } else {
    sync_cell();
  }
  const double r_list = ghost_rcut + skin;
  const int blk_n = (nlocal + 255) / 256;

  // Fast path for specialized W3-W3 + S-S + S-W decomposed classical SPFP engine:
  // molecule-coherent PBC wrapping keeps every water intact and avoids atom-level ghost halos.
  if (water_nb.active) {
    if (solute_only && water_nb.has_water_grid && n_vsites == 0 && models.empty() &&
        !qmmm.active && boxes_equal(water_nb.cached_w_cell, cell)) {
      water_nb.wrap_and_hold_solute_only(cell, d_x, d_x_hold, d_tag, stream);
      gmd::dev::zero_async(d_need_rebuild, 1, stream, "engine.zero_rb");
      nall = nlocal;
      if (water_nb.rebuild_solute_only(cell, nb_rcut, skin, d_x, d_q, cluster_nb.d_nb_atom_type,
                                       d_excl_row_ptr, d_excl_col_idx, h_scalar_i32, stream)) {
        total_edges = -1;
        neighbors_valid = true;
        return;
      }
    }
    water_nb.wrap_and_hold(cell, d_x, d_x_hold, d_tag, stream);
    gmd::dev::zero_async(d_need_rebuild, 1, stream, "engine.zero_rb");
    nall = nlocal;
    water_nb.rebuild(cell, nb_rcut, skin, d_x, d_q, cluster_nb.d_nb_atom_type, d_excl_row_ptr,
                     d_excl_col_idx, h_scalar_i32, stream);
    total_edges = -1;
    neighbors_valid = true;
    snapshot_cell_hold();
    return;
  }

  // 1. Wrap periodic coordinates & snapshot x_hold, then place virtual sites.
  GMD_CUDA_TRY(gmd::compiled_spatial::launch_wrap_and_hold(
      nlocal, GMD_CELL_ARGS(cell), d_x, d_x_hold, d_tag, nullptr,
      static_cast<uint32_t>(blk_n), 256u, 0, stream));
  if (n_vsites > 0) {
    const int32_t pmask = (cell.pbc[0] ? 1 : 0) | (cell.pbc[1] ? 2 : 0) | (cell.pbc[2] ? 4 : 0);
    GMD_CUDA_TRY(gmd::compiled_frames::launch_place_virtual_sites(
        n_vsites, /*update_hold=*/1, &cell.lx, &cell.inv_lx, pmask, nullptr, d_vsite_types,
        d_vsite_atoms, d_vsite_params, d_x, d_x_hold, stream));
  }
  gmd::dev::zero_async(d_need_rebuild, 1, stream, "engine.zero_rb");

  // 2. Build periodic ghost halo when PBC and cutoff > 0.
  int32_t nghost = 0;
  if (ghost_rcut > 0.0 && (n_img[0] > 0 || n_img[1] > 0 || n_img[2] > 0)) {
    gmd::dev::zero_async(d_ghost_counts + nlocal, 1, stream, "engine.zero_ghost_tail");
    GMD_CUDA_TRY(gmd::compiled_spatial::launch_ghosts_count(
        nlocal, GMD_CELL_ARGS(cell), n_img[0], n_img[1], n_img[2], r_list, d_x, nullptr, nullptr,
        d_ghost_counts, nullptr, nullptr, static_cast<uint32_t>(blk_n), 256u, 0, stream));

    size_t tmp_bytes = cub_tmp_bytes;
    gmd::dev::exclusive_sum_async(d_cub_tmp, tmp_bytes, d_ghost_counts, d_ghost_off, nlocal + 1,
                                  stream, "engine.ghost_scan");
    gmd::dev::copy_d2h_async(h_scalar_i32, d_ghost_off + nlocal, 1, stream, "engine.ghost_count");
    gmd::dev::sync_stream(stream, "engine.ghost_sync");
    nghost = *h_scalar_i32;

    nall = nlocal + nghost;
    ensure_nall_cap(nall, /*preserve_local=*/true);
    ensure_ghost_cap(nghost);

    if (nghost > 0) {
      GMD_CUDA_TRY(gmd::compiled_spatial::launch_ghosts_fill(
          nlocal, GMD_CELL_ARGS(cell), n_img[0], n_img[1], n_img[2], r_list, d_x, d_sys_type,
          d_tag, d_ghost_off, d_ghost_owner, reinterpret_cast<int32_t*>(d_ghost_shift),
          static_cast<uint32_t>(blk_n), 256u, 0, stream));
    }
  } else {
    nall = nlocal;
  }

  if (!single_model_direct_types && !models.empty()) {
    const int blk_all = (nall + 255) / 256;
    for (auto& m : models) {
      if (m.has_subset || m.dprc_mode) continue;
      GMD_CUDA_TRY(gmd::compiled_ops::launch_remap_model_types(
          nall, d_sys_type, m.d_sys_to_model, m.d_model_type, static_cast<uint32_t>(blk_all),
          256u, 0, stream));
    }
  }

  if (cluster_nb.active) {
    cluster_nb.rebuild(nlocal, nall, cell, nb_rcut + skin, d_x, d_tag, d_q, d_excl_row_ptr,
                       d_excl_col_idx, h_scalar_i32, stream);
  }

  if (!need_engine_csr) {
    total_edges = -1;
    neighbors_valid = true;
    snapshot_cell_hold();
    return;
  }

  // 3. Build engine O(N) 3D cell-list CSR neighbor list over [0..nall).
  total_edges = gmd::build_gpu_csr_nlist(
      nlocal, nall, cell_origin, inv_cell_h, nc, engine_csr_rcut + skin, d_x, d_atom_cell,
      d_cell_counts, d_cell_start, d_cell_write, d_cell_x4, d_nlist_cnt, d_row_ptr, d_col_idx,
      d_cub_tmp, cub_tmp_bytes, h_scalar_i32, [this](int32_t req) { ensure_edge_cap(req); },
      stream);
  neighbors_valid = true;
  snapshot_cell_hold();
}

gqc_mlip_cuda_nlist_view_t gmd_engine_t::make_view(const gmd::LoadedBundle& m, int32_t ago,
                                                   bool compute_e, bool compute_v) const {
  return gmd::make_csr_nlist_view(nlocal, nall, d_row_ptr, d_col_idx, total_edges, d_x,
                                  single_model_direct_types ? d_sys_type : m.d_model_type, d_tag,
                                  d_map_array, nlocal, ago, compute_e, compute_v, m.use_cell_auto,
                                  skin);
}

void gmd_engine_t::sync_vsites_and_ghosts_before_eval(const gmd::GmdBox* d_cell) {
  if (water_nb.active) {
    gmd::dev::zero_async(d_f, static_cast<size_t>(nlocal) * 3, stream, "engine.zero_f");
    return;
  }
  const gmd::GmdBox cell_arg = (d_cell != nullptr) ? gmd::GmdBox{} : cell;
  if (n_vsites > 0) {
    const double* cell_h6 = (d_cell != nullptr) ? nullptr : &cell.lx;
    const double* cell_hinv6 = (d_cell != nullptr) ? nullptr : &cell.inv_lx;
    const int32_t pmask = (cell.pbc[0] ? 1 : 0) | (cell.pbc[1] ? 2 : 0) | (cell.pbc[2] ? 4 : 0);
    const double* d_cell_h12 = (d_cell != nullptr) ? &d_cell->lx : nullptr;
    GMD_CUDA_TRY(gmd::compiled_frames::launch_place_virtual_sites(
        n_vsites, /*update_hold=*/0, cell_h6, cell_hinv6, pmask, d_cell_h12, d_vsite_types,
        d_vsite_atoms, d_vsite_params, d_x, nullptr, stream));
  }
  const int blk_all = (nall + 255) / 256;
  const double* d_cell_h6 = (d_cell != nullptr) ? &d_cell->lx : nullptr;
  GMD_CUDA_TRY(gmd::compiled_spatial::launch_update_ghosts_and_zero_f(
      nlocal, nall, cell_arg.lx, cell_arg.ly, cell_arg.lz, cell_arg.xy, cell_arg.xz, cell_arg.yz,
      d_ghost_owner, reinterpret_cast<const int32_t*>(d_ghost_shift), d_x, d_f, d_cell_h6,
      static_cast<uint32_t>(blk_all), 256u, 0, stream));
}

double gmd_engine_t::compute_dispersion_lrc(double& vir_diag_add) const {
  if (!disp_lrc || !enable_nonbonded || nb_rcut <= 0.0) {
    vir_diag_add = 0.0;
    return 0.0;
  }
  return gmd::compute_dispersion_lrc_from_sums(lj_form, nb_rcut, box[0] * box[1] * box[2],
                                               lrc_c6_sum, lrc_c12_sum, vir_diag_add);
}

bool gmd_engine_t::apply_position_constraints(bool update_vel,
                                              double dt_ps,
                                              bool need_v,
                                              const gmd::GmdBox* d_cell,
                                              bool fuse_skin_check,
                                              double half_skin_sq,
                                              const double* d_half_skin_sq) {
  if (!has_constraints()) return false;
  double* d_cvir = nullptr;
  if (need_v && update_vel && dt_ps > 0.0) {
    gmd::dev::zero_async(d_cons_vir6, 6, stream, "engine.zero_cons_vir6");
    d_cvir = d_cons_vir6;
  }
  const double* cell_h6 = (d_cell != nullptr) ? nullptr : &cell.lx;
  const double* cell_hinv6 = (d_cell != nullptr) ? nullptr : &cell.inv_lx;
  const double* d_cell_h12 = (d_cell != nullptr) ? &d_cell->lx : nullptr;
  const int32_t pbc_mask = (cell.pbc[0] ? 1 : 0) | (cell.pbc[1] ? 2 : 0) | (cell.pbc[2] ? 4 : 0);
  const double cons_stress_pref = 2.0 * gmd::kMvv2e;
  // When water_nb is active in SPFP mode, n_settle == water_nb.n_water and all local atoms
  // partition cleanly into water (O checked inside SETTLE, H skipped) + solute (checked on
  // bonded_stream right after RATTLE while SETTLE runs concurrently on main stream).
  const bool do_fused_skin = fuse_skin_check && nb_mixed_precision && water_nb.active &&
                             n_settle > 0 && water_nb.n_water == n_settle;
  const bool need_solute_skin = do_fused_skin && water_nb.n_solute > 0;
  const bool overlap_rattle =
      (n_settle > 0 && (n_clusters > 0 || need_solute_skin) && d_cvir == nullptr &&
       bonded_stream != nullptr);
  if (overlap_rattle) {
    gmd::dev::record_event(ev_pme_start, stream, "engine.rattle_start");
    gmd::dev::stream_wait_event(bonded_stream, ev_pme_start, "engine.rattle_wait");
  }
  if (n_settle > 0) {
    if (nb_mixed_precision) {
      GMD_CUDA_TRY(gmd::compiled_constraints::launch_rigid_triangle_pos_fp32_local_frame(
          n_settle, update_vel ? 1 : 0, dt_ps, cons_stress_pref, cell_h6, cell_hinv6, pbc_mask,
          d_cell_h12, d_settle_atoms, d_settle_params, d_mass, d_x_prev, d_x, d_v, d_cvir,
          do_fused_skin ? d_x_hold : nullptr, half_skin_sq, d_half_skin_sq,
          do_fused_skin ? d_need_rebuild : nullptr, 1, stream));
    } else {
      GMD_CUDA_TRY(gmd::compiled_constraints::launch_rigid_triangle_pos_fp64(
          n_settle, update_vel ? 1 : 0, dt_ps, cons_stress_pref, cell_h6, cell_hinv6, pbc_mask,
          d_cell_h12, d_settle_atoms, d_settle_params, d_mass, d_x_prev, d_x, d_v, d_cvir,
          nullptr, 0.0, nullptr, nullptr, 1, stream));
    }
  }
  gmd::dev::StreamHandle r_stream = overlap_rattle ? bonded_stream : stream;
  if (n_clusters > 0) {
    if (nb_mixed_precision) {
      GMD_CUDA_TRY(gmd::compiled_constraints::launch_distance_graph_pos_fp32_local_frame(
          n_clusters, update_vel ? 1 : 0, dt_ps, cons_stress_pref, 1e-5, 128, cell_h6, cell_hinv6,
          pbc_mask, d_cell_h12, d_cluster_ptr, d_cluster_atoms, d_cluster_dists, d_inv_mass,
          d_x_prev, d_x, d_v, d_cvir, r_stream));
    } else {
      GMD_CUDA_TRY(gmd::compiled_constraints::launch_distance_graph_pos_fp64(
          n_clusters, update_vel ? 1 : 0, dt_ps, cons_stress_pref, 1e-11, 128, cell_h6, cell_hinv6,
          pbc_mask, d_cell_h12, d_cluster_ptr, d_cluster_atoms, d_cluster_dists, d_inv_mass,
          d_x_prev, d_x, d_v, d_cvir, r_stream));
    }
  }
  if (need_solute_skin) {
    GMD_CUDA_TRY(gmd::compiled_ops::launch_check_skin_rebuild_subset(
        water_nb.n_solute, half_skin_sq, d_inv_mass, d_x_hold, d_x, d_need_rebuild, nullptr,
        d_half_skin_sq, water_nb.d_solute_atoms,
        static_cast<uint32_t>((water_nb.n_solute + 255) / 256), 256u, 0, r_stream));
  }
  if (overlap_rattle) {
    gmd::dev::record_event(ev_bonded_done, bonded_stream, "engine.rattle_done");
    gmd::dev::stream_wait_event(stream, ev_bonded_done, "engine.rattle_join");
  }
  return do_fused_skin;
}

void gmd_engine_t::apply_velocity_constraints(const gmd::GmdBox* d_cell) {
  if (!has_constraints()) return;
  const double* cell_h6 = (d_cell != nullptr) ? nullptr : &cell.lx;
  const double* cell_hinv6 = (d_cell != nullptr) ? nullptr : &cell.inv_lx;
  const double* d_cell_h12 = (d_cell != nullptr) ? &d_cell->lx : nullptr;
  const int32_t pbc_mask = (cell.pbc[0] ? 1 : 0) | (cell.pbc[1] ? 2 : 0) | (cell.pbc[2] ? 4 : 0);
  const bool overlap_rattle = (n_settle > 0 && n_clusters > 0 && bonded_stream != nullptr);
  if (overlap_rattle) {
    gmd::dev::record_event(ev_pme_start, stream, "engine.vel_rattle_start");
    gmd::dev::stream_wait_event(bonded_stream, ev_pme_start, "engine.vel_rattle_wait");
  }
  if (n_settle > 0) {
    if (nb_mixed_precision) {
      GMD_CUDA_TRY(gmd::compiled_constraints::launch_rigid_triangle_vel_fp32_local_frame(
          n_settle, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_settle_atoms, d_inv_mass, d_x,
          d_v, stream));
    } else {
      GMD_CUDA_TRY(gmd::compiled_constraints::launch_rigid_triangle_vel_fp64(
          n_settle, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_settle_atoms, d_inv_mass, d_x,
          d_v, stream));
    }
  }
  if (n_clusters > 0) {
    gmd::dev::StreamHandle r_stream = overlap_rattle ? bonded_stream : stream;
    if (nb_mixed_precision) {
      GMD_CUDA_TRY(gmd::compiled_constraints::launch_distance_graph_vel_fp32_local_frame(
          n_clusters, 1e-5, 128, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_cluster_ptr,
          d_cluster_atoms, d_cluster_dists, d_inv_mass, d_x, d_v, r_stream));
    } else {
      GMD_CUDA_TRY(gmd::compiled_constraints::launch_distance_graph_vel_fp64(
          n_clusters, 1e-11, 128, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_cluster_ptr,
          d_cluster_atoms, d_cluster_dists, d_inv_mass, d_x, d_v, r_stream));
    }
  }
  if (overlap_rattle) {
    gmd::dev::record_event(ev_bonded_done, bonded_stream, "engine.vel_rattle_done");
    gmd::dev::stream_wait_event(stream, ev_bonded_done, "engine.vel_rattle_join");
  }
}

void gmd_engine_t::project_initial_positions() {
  if (!has_constraints()) return;
  gmd::dev::copy_d2d_async(d_x_prev, d_x, static_cast<size_t>(nlocal) * 3, stream,
                           "engine.x_prev");
  apply_position_constraints(/*update_vel=*/false, 0.0, /*need_v=*/false);
  if (n_vsites > 0) {
    const int32_t pmask = (cell.pbc[0] ? 1 : 0) | (cell.pbc[1] ? 2 : 0) | (cell.pbc[2] ? 4 : 0);
    GMD_CUDA_TRY(gmd::compiled_frames::launch_place_virtual_sites(
        n_vsites, /*update_hold=*/0, &cell.lx, &cell.inv_lx, pmask, nullptr, d_vsite_types,
        d_vsite_atoms, d_vsite_params, d_x, nullptr, stream));
  }
}

void gmd_engine_t::evaluate_potential(int32_t ago, bool need_e, bool need_v, double* out_pe,
                                      double* out_vir6) {
  if (models.empty() && has_topology && !qmmm.active && ago > 0 && !need_e && !need_v &&
      !topo_steady_graph_disabled) {
    if (topo_steady_graph.valid() && !topo_steady_graph_dirty &&
        boxes_equal(topo_steady_graph_cell, cell)) {
      topo_steady_graph.launch(stream, "engine.steady_graph_launch");
      return;
    }
    const char* env_tg = std::getenv("GMD_TOPO_GRAPH");
    if (env_tg && (std::string(env_tg) == "0" || std::string(env_tg) == "false")) {
      topo_steady_graph_disabled = true;
    } else {
      double pe_cap = 0.0;
      double vir_cap[6] = {};
      double img_cap = 0.0;
      if (topo_steady_graph.capture_or_update(stream, [&]() {
            evaluate_potential_pre_qmmm(ago, false, false, pe_cap, vir_cap, img_cap);
            evaluate_potential_post_qmmm(false, false, nullptr, img_cap, pe_cap, vir_cap);
          })) {
        topo_steady_graph_cell = cell;
        topo_steady_graph_dirty = false;
        topo_steady_graph.launch(stream, "engine.steady_graph_launch");
        return;
      }
      destroy_topo_graph();
      topo_steady_graph_disabled = true;
    }
  }
  double pe_sum = 0.0;
  double vir_sum[6] = {};
  double img_alpha = 0.0;
  evaluate_potential_pre_qmmm(ago, need_e, need_v, pe_sum, vir_sum, img_alpha);
  if (qmmm.active) {
    const auto qout = qmmm.eval_qm_only(h_qmmm_qm_x, h_qmmm_mm_x, h_qmmm_mm_q, h_qmmm_shift_ha,
                                        h_qmmm_resp_ha);
    evaluate_potential_post_qmmm(need_e, need_v, &qout, img_alpha, pe_sum, vir_sum);
  } else {
    evaluate_potential_post_qmmm(need_e, need_v, nullptr, img_alpha, pe_sum, vir_sum);
  }
  if (out_pe) *out_pe = pe_sum;
  if (out_vir6) {
    for (int c = 0; c < 6; ++c) out_vir6[c] = vir_sum[c];
  }
}

void gmd_engine_t::evaluate_potential_async_ev(int32_t ago, bool need_e, bool need_v,
                                               double* d_ev7_accum, double& host_pe_out,
                                               double host_vir_out[6],
                                               bool* out_deferred_f32_merge) {
  double img_alpha = 0.0;
  evaluate_potential_pre_qmmm(ago, need_e, need_v, host_pe_out, host_vir_out, img_alpha,
                              d_ev7_accum, nullptr, out_deferred_f32_merge);
  if (qmmm.active) {
    const auto qout = qmmm.eval_qm_only(h_qmmm_qm_x, h_qmmm_mm_x, h_qmmm_mm_q, h_qmmm_shift_ha,
                                        h_qmmm_resp_ha);
    evaluate_potential_post_qmmm(need_e, need_v, &qout, img_alpha, host_pe_out, host_vir_out,
                                 d_ev7_accum);
  } else {
    evaluate_potential_post_qmmm(need_e, need_v, nullptr, img_alpha, host_pe_out, host_vir_out,
                                 d_ev7_accum);
  }
}

void gmd_engine_t::evaluate_potential_pre_qmmm(int32_t ago, bool need_e, bool need_v,
                                               double& pe_sum, double vir_sum[6],
                                               double& out_img_alpha, double* d_ev7_accum,
                                               const gmd::GmdBox* d_cell,
                                               bool* out_deferred_f32_merge) {
  if (out_deferred_f32_merge != nullptr) *out_deferred_f32_merge = false;
  pe_sum = 0.0;
  for (int c = 0; c < 6; ++c) vir_sum[c] = 0.0;
  out_img_alpha = 0.0;

  for (auto& m : models) {
    if (m.scale == 0.0) continue;
    double pe_m = 0.0;
    double vir_m[6] = {};
    if (m.dprc_mode) {
      gmd::evaluate_dprc_model_gpu(*this, m, need_e, need_v, pe_sum, vir_sum);
      continue;
    }
    if (m.has_subset && m.sub_eng) {
      auto* se = m.sub_eng;
      bool box_changed = false;
      for (int a = 0; a < 3; ++a) {
        if (se->lo[a] != lo[a] || se->box[a] != box[a] || se->tilt[a] != tilt[a]) {
          se->lo[a] = lo[a];
          se->box[a] = box[a];
          se->tilt[a] = tilt[a];
          box_changed = true;
        }
      }
      if (box_changed) {
        se->update_box_grid();
        se->neighbors_valid = false;
      }
      GMD_CUDA_TRY(gmd::compiled_ops::launch_gather_shifted_vec3(
          m.n_active, d_x, m.d_active_atoms, nullptr, 0.0, 0.0, 0.0, se->d_x,
          static_cast<uint32_t>((m.n_active + 127) / 128), 128u, 0, stream));
      int32_t sub_ago = ago;
      if (!se->neighbors_valid || ago == 0) {
        se->rebuild_neighbors();
        sub_ago = 0;
      }
      se->sync_vsites_and_ghosts_before_eval();
      se->evaluate_potential(sub_ago, need_e, need_v, need_e ? &pe_m : nullptr,
                             need_v ? vir_m : nullptr);
      GMD_CUDA_TRY(gmd::compiled_ops::launch_scatter_add_vec3_direct(
          m.n_active, m.scale, m.d_active_atoms, se->d_f, d_f,
          static_cast<uint32_t>((m.n_active + 127) / 128), 128u, 0, stream));
      if (need_e) pe_sum += m.scale * pe_m;
      if (need_v) {
        for (int c = 0; c < 6; ++c) vir_sum[c] += m.scale * vir_m[c];
      }
      continue;
    }
    if (m.scale < 0.0) {
      if (nall > m.cap_tmp_f) {
        m.cap_tmp_f = std::max(nall, 64);
        gmd::dev::realloc_dev(m.d_tmp_f, static_cast<size_t>(m.cap_tmp_f) * 3, "engine.tmp_f");
      }
      gmd::dev::zero_async(m.d_tmp_f, static_cast<size_t>(nall) * 3, stream, "engine.zero_tmp_f");
      auto nv = make_view(m, ago, need_e, need_v);
      if (d_ev7_accum != nullptr && (need_e || need_v) && m.eval_dev_async != nullptr) {
        const int32_t rc = m.eval_dev_async(m.handle, &nv, m.d_tmp_f, nullptr, d_mlip_ev7_tmp,
                                            /*ev7_accumulate=*/0, nullptr, stream);
        if (rc != 0) {
          const char* msg = m.last_err ? m.last_err(m.handle) : "unknown";
          throw std::runtime_error(gmd::format_mlip_cuda_eval_error(
              "gqc_mlip_cuda_eval_device_async", msg, m.info ? m.info->model_id : nullptr,
              m.info ? m.info->architecture : nullptr, m.info ? m.info->precision_mode : nullptr,
              nlocal, nall, m.use_cell_auto ? -1 : total_edges));
        }
        GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_add_forces(nlocal, m.scale, m.d_tmp_f, d_f,
                                                                  stream));
        const int32_t ev_beg = need_e ? 0 : 1;
        const int32_t ev_cnt = (need_v ? 7 : 1) - ev_beg;
        if (ev_cnt > 0) {
          GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_add_vec(
              ev_cnt, m.scale, d_mlip_ev7_tmp + ev_beg, d_ev7_accum + ev_beg, stream));
        }
      } else {
        const int32_t rc = m.eval_dev(m.handle, &nv, m.d_tmp_f, nullptr, need_e ? &pe_m : nullptr,
                                      need_v ? vir_m : nullptr, stream);
        if (rc != 0) {
          const char* msg = m.last_err ? m.last_err(m.handle) : "unknown";
          throw std::runtime_error(gmd::format_mlip_cuda_eval_error(
              "gqc_mlip_cuda_eval_device", msg, m.info ? m.info->model_id : nullptr,
              m.info ? m.info->architecture : nullptr, m.info ? m.info->precision_mode : nullptr,
              nlocal, nall, m.use_cell_auto ? -1 : total_edges));
        }
        GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_add_forces(nlocal, m.scale, m.d_tmp_f, d_f,
                                                                  stream));
        if (need_e) pe_sum += m.scale * pe_m;
        if (need_v) {
          for (int c = 0; c < 6; ++c) vir_sum[c] += m.scale * vir_m[c];
        }
      }
      continue;
    }
    auto nv = make_view(m, ago, need_e, need_v);
    nv.energy_from_ev = m.scale;
    nv.force_from_ev_ang = m.scale;
    nv.virial_from_ev = m.scale;
    if (d_ev7_accum != nullptr && (need_e || need_v) && m.eval_dev_async != nullptr) {
      const int32_t rc = m.eval_dev_async(m.handle, &nv, d_f, nullptr, d_ev7_accum,
                                          /*ev7_accumulate=*/1, nullptr, stream);
      if (rc != 0) {
        const char* msg = m.last_err ? m.last_err(m.handle) : "unknown";
        throw std::runtime_error(gmd::format_mlip_cuda_eval_error(
            "gqc_mlip_cuda_eval_device_async", msg, m.info ? m.info->model_id : nullptr,
            m.info ? m.info->architecture : nullptr, m.info ? m.info->precision_mode : nullptr,
            nlocal, nall, m.use_cell_auto ? -1 : total_edges));
      }
    } else {
      const int32_t rc = m.eval_dev(m.handle, &nv, d_f, nullptr, need_e ? &pe_m : nullptr,
                                    need_v ? vir_m : nullptr, stream);
      if (rc != 0) {
        const char* msg = m.last_err ? m.last_err(m.handle) : "unknown";
        throw std::runtime_error(gmd::format_mlip_cuda_eval_error(
            "gqc_mlip_cuda_eval_device", msg, m.info ? m.info->model_id : nullptr,
            m.info ? m.info->architecture : nullptr, m.info ? m.info->precision_mode : nullptr,
            nlocal, nall, m.use_cell_auto ? -1 : total_edges));
      }
      if (need_e) pe_sum += pe_m;
      if (need_v) {
        for (int c = 0; c < 6; ++c) vir_sum[c] += vir_m[c];
      }
    }
  }

  if (has_topology) {
    double* d_pe_ptr = nullptr;
    double* d_vir_ptr = nullptr;
    if (need_e || need_v) {
      double* ev7_target = (d_ev7_accum != nullptr) ? d_ev7_accum : d_topo_ev7;
      if (d_ev7_accum == nullptr) {
        gmd::dev::zero_async(d_topo_ev7, 7, stream, "engine.zero_topo_ev7");
      }
      if (need_e) d_pe_ptr = ev7_target;
      if (need_v) d_vir_ptr = ev7_target + 1;
    }

    // 3-way concurrent stream overlap in SPFP water-decomposed mode:
    //   - `stream`        : W3-W3 + S-S + S-W nonbonded (atomicAdd into d_f_f32)
    //   - `pme_stream`    : PME spread + R2C + conv + C2R + gather into d_f_pme_f32
    //   - `bonded_stream` : SPFP bonds/angles/dihedrals (atomicAdd into d_f_f32) +
    //                       other bonded terms/pairs14/PME excl_erf (atomicAdd into d_f)
    const bool overlap_bonded = enable_nonbonded && nlocal > 0 && nb_mixed_precision &&
                                water_nb.active && (bonded_stream != nullptr) && !qmmm.active;
    const bool overlap_pme = enable_nonbonded && nlocal > 0 && (coul_method == GMD_COUL_PME) &&
                             (pme_stream != nullptr) && !qmmm.active;
    const bool overlap_pme_gather_f32 = overlap_pme && overlap_bonded && pme.mixed_precision &&
                                        (pme.d_f_pme_f32 != nullptr) && (pme.cap_f_pme >= nlocal);
    const gmd::GmdBox cell_arg = (d_cell != nullptr) ? gmd::GmdBox{} : cell;
    gmd::dev::StreamHandle b_stream = overlap_bonded ? bonded_stream : stream;
    if (overlap_bonded) {
      gmd::dev::zero_async(cluster_nb.d_f_f32, static_cast<size_t>(nlocal) * 3, stream,
                           "engine.zero_f_f32");
    }
    const bool early_water_nb =
        overlap_bonded && enable_nonbonded && nlocal > 0 && nb_mixed_precision && water_nb.active;
    if (overlap_bonded || overlap_pme) {
      gmd::dev::record_event(ev_pme_start, stream, "engine.pme_start");
      if (early_water_nb) {
        const double alpha_eff = (coul_method == GMD_COUL_PME) ? pme.beta : coul_alpha;
        water_nb.evaluate(cluster_nb, coul_method, disp_lrc, nb_rcut, alpha_eff, cell_arg, d_x,
                          d_f, d_pe_ptr, d_vir_ptr, ago, stream, /*defer_add_f32=*/true, d_cell,
                          /*skip_memset_f32=*/true);
      }
      if (overlap_bonded) {
        gmd::dev::stream_wait_event(bonded_stream, ev_pme_start, "engine.bonded_wait_start");
      }
      if (overlap_pme) {
        gmd::dev::stream_wait_event(pme_stream, ev_pme_start, "engine.pme_wait_start");
        if (overlap_pme_gather_f32) {
          pme.eval_reciprocal_grid_and_gather_f32_phase(nlocal, cell_arg, d_x, d_q, d_pe_ptr,
                                                        d_vir_ptr, pme_stream, d_cell);
        } else {
          pme.eval_reciprocal_grid_phase(nlocal, cell_arg, d_x, d_q, d_pe_ptr, d_vir_ptr,
                                         pme_stream, d_cell);
        }
      }
    }

    const double* cell_h6 = (d_cell != nullptr) ? nullptr : &cell.lx;
    const double* cell_hinv6 = (d_cell != nullptr) ? nullptr : &cell.inv_lx;
    const double* d_cell_h12 = (d_cell != nullptr) ? &d_cell->lx : nullptr;
    const int32_t pbc_mask =
        (cell.pbc[0] ? 1 : 0) | (cell.pbc[1] ? 2 : 0) | (cell.pbc[2] ? 4 : 0);

    auto dispatch_bonded = [&](int32_t n_terms, const int32_t* d_atoms, const double* d_params,
                               auto fn_spfp, auto fn_fp64) {
      if (n_terms <= 0) return;
      if (overlap_bonded) {
        GMD_CUDA_TRY(fn_spfp(n_terms, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_atoms,
                             d_params, d_x, cluster_nb.d_f_f32, d_pe_ptr, d_vir_ptr, b_stream));
      } else {
        GMD_CUDA_TRY(fn_fp64(n_terms, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_atoms,
                             d_params, d_x, d_f, d_pe_ptr, d_vir_ptr, b_stream));
      }
    };
    namespace cs = gmd::compiled_stencils;
    dispatch_bonded(n_bonds, d_bond_atoms, d_bond_params,
                    cs::launch_harmonic_bond_fp32_accum_fp64, cs::launch_harmonic_bond_fp64);
    dispatch_bonded(n_angles, d_angle_atoms, d_angle_params,
                    cs::launch_harmonic_angle_fp32_accum_fp64, cs::launch_harmonic_angle_fp64);
    dispatch_bonded(n_dihedrals, d_dih_atoms, d_dih_params,
                    cs::launch_periodic_dihedral_fp32_accum_fp64,
                    cs::launch_periodic_dihedral_fp64);
    dispatch_bonded(n_urey_bradley, d_ub_atoms, d_ub_params,
                    cs::launch_harmonic_bond_fp32_accum_fp64, cs::launch_harmonic_bond_fp64);
    dispatch_bonded(n_impropers, d_imp_atoms, d_imp_params,
                    cs::launch_harmonic_improper_fp32_accum_fp64,
                    cs::launch_harmonic_improper_fp64);
    if (n_cmaps > 0 && cmap_grid_dim >= 4) {
      GMD_CUDA_TRY(gmd::compiled_spline2d::launch_cmap_spline_fp64(
          n_cmaps, cmap_grid_dim, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_cmap_atoms,
          d_cmap_tables, d_x, d_f, d_pe_ptr, d_vir_ptr, b_stream));
    }
    dispatch_bonded(n_quartic_bonds, d_qbond_atoms, d_qbond_params,
                    cs::launch_quartic_bond_fp32_accum_fp64, cs::launch_quartic_bond_fp64);
    dispatch_bonded(n_bond_angle_cross, d_ba_atoms, d_ba_params,
                    cs::launch_bond_angle_cross_fp32_accum_fp64,
                    cs::launch_bond_angle_cross_fp64);
    if (n_pairs14 > 0) {
      auto fn14 =
          (lj_form == GMD_LJ_9_6) ? cs::launch_pairs14_9_6_fp64 : cs::launch_pairs14_12_6_fp64;
      GMD_CUDA_TRY(fn14(n_pairs14, cell_h6, cell_hinv6, pbc_mask, d_cell_h12, d_p14_atoms,
                        d_p14_params, d_x, d_q, d_f, d_pe_ptr, d_vir_ptr, b_stream));
    }
    if (overlap_bonded && overlap_pme && coul_method == GMD_COUL_PME && n_excl_pairs_pme > 0 &&
        d_excl_pairs_pme != nullptr) {
      GMD_CUDA_TRY(gmd::compiled_pme_excl::launch_pme_excl_erf_fp32_accum_fp64(
          n_excl_pairs_pme, cell_h6, cell_hinv6, 7, d_cell_h12, d_excl_pairs_pme, nullptr, d_x,
          d_q, pme.beta, gmd::kCoulombEvAng, cluster_nb.d_f_f32, d_pe_ptr, d_vir_ptr, b_stream));
    }
    if (overlap_bonded) {
      gmd::dev::record_event(ev_bonded_done, bonded_stream, "engine.bonded_done");
    }
    if (enable_nonbonded && nlocal > 0) {
      const double alpha_eff = (coul_method == GMD_COUL_PME) ? pme.beta : coul_alpha;
      if (early_water_nb) {
        // Already launched immediately after ev_pme_start above to hide FFT host latency.
      } else if (nb_mixed_precision && water_nb.active) {
        water_nb.evaluate(cluster_nb, coul_method, disp_lrc, nb_rcut, alpha_eff, cell_arg, d_x,
                          d_f, d_pe_ptr, d_vir_ptr, ago, stream,
                          /*defer_add_f32=*/overlap_bonded, d_cell,
                          /*skip_memset_f32=*/overlap_bonded);
      } else if (nb_mixed_precision && cluster_nb.active) {
        cluster_nb.evaluate(lj_form, coul_method, disp_lrc, nb_rcut, alpha_eff, cell, d_x, d_f,
                            d_pe_ptr, d_vir_ptr, ago, stream);
      } else {
        double A_rc = 0.0, B_rc = 0.0;
        gmd::compute_dsf_shift_coeffs(coul_method, alpha_eff, nb_rcut, A_rc, B_rc);
        const double sf_flag = disp_lrc ? 0.0 : 1.0;
        namespace cp = gmd::compiled_pairs;
        auto fn_nb = nb_mixed_precision
                         ? ((lj_form == GMD_LJ_9_6) ? cp::launch_nb_csr_lj9_fp32_accum_fp64
                                                    : cp::launch_nb_csr_lj12_fp32_accum_fp64)
                         : ((lj_form == GMD_LJ_9_6) ? cp::launch_nb_csr_lj9_fp64
                                                    : cp::launch_nb_csr_lj12_fp64);
        GMD_CUDA_TRY(fn_nb(nlocal, nb_csr_n_types, cell_h6, cell_hinv6, pbc_mask, d_cell_h12,
                           nb_rcut, gmd::kCoulombEvAng, nb_rcut, alpha_eff, A_rc, B_rc, sf_flag,
                           d_row_ptr, d_col_idx, d_tag, d_excl_row_ptr, d_excl_col_idx,
                           d_nb_csr_type, d_nb_csr_tab4, d_q, d_x, d_f, d_pe_ptr, d_vir_ptr,
                           stream));
      }
      if (overlap_bonded && !overlap_pme_gather_f32) {
        gmd::dev::stream_wait_event(stream, ev_bonded_done, "engine.wait_bonded_done");
        if (nlocal > 0) {
          GMD_CUDA_TRY(
              gmd::compiled_loops::launch_merge_one_f32(nlocal, cluster_nb.d_f_f32, d_f, stream));
        }
      }
      if (coul_method == GMD_COUL_PME) {
        double pme_const_pe = 0.0;
        double pme_const_vir[6] = {};
        if (overlap_pme_gather_f32) {
          // Wait for bonded_stream (d_f) and pme_stream (d_f_pme_f32), then merge BOTH
          // direct NB and reciprocal PME FP32 force buffers into FP64 d_f in ONE pass.
          gmd::dev::record_event(ev_pme_done, pme_stream, "engine.pme_done");
          gmd::dev::stream_wait_event(stream, ev_bonded_done, "engine.wait_bonded_done");
          gmd::dev::stream_wait_event(stream, ev_pme_done, "engine.wait_pme_done");
          if (out_deferred_f32_merge != nullptr) {
            *out_deferred_f32_merge = true;
          } else if (nlocal > 0) {
            GMD_CUDA_TRY(gmd::compiled_loops::launch_merge_two_f32(
                nlocal, cluster_nb.d_f_f32, pme.d_f_pme_f32, d_f, stream));
          }
          pme.compute_const_offsets(cell, pme_const_pe, pme_const_vir);
        } else if (overlap_pme) {
          gmd::dev::record_event(ev_pme_done, pme_stream, "engine.pme_done");
          gmd::dev::stream_wait_event(stream, ev_pme_done, "engine.wait_pme_done");
          pme.eval_reciprocal_gather_phase(nlocal, cell, d_x, d_q,
                                           overlap_bonded ? 0 : n_excl_pairs_pme,
                                           overlap_bonded ? nullptr : d_excl_pairs_pme, d_f,
                                           d_pe_ptr, d_vir_ptr, pme_const_pe, pme_const_vir,
                                           stream, d_cell);
        } else {
          pme.eval_reciprocal(nlocal, cell, d_x, d_q, n_excl_pairs_pme, d_excl_pairs_pme, d_f,
                              d_pe_ptr, d_vir_ptr, pme_const_pe, pme_const_vir, stream, d_cell);
        }
        if (need_e) pe_sum += pme_const_pe;
        if (need_v) {
          for (int c = 0; c < 6; ++c) vir_sum[c] += pme_const_vir[c];
        }
      }
      if (disp_lrc) {
        double v_lrc = 0.0;
        const double e_lrc = compute_dispersion_lrc(v_lrc);
        if (need_e) pe_sum += e_lrc;
        if (need_v) {
          vir_sum[0] += v_lrc;
          vir_sum[1] += v_lrc;
          vir_sum[2] += v_lrc;
        }
      }
    }
    if (qmmm.active) {
      qmmm_prepare_gpu(out_img_alpha);
    }
  } else {
    if (qmmm.active) {
      qmmm_prepare_gpu(out_img_alpha);
    }
  }
}

void gmd_engine_t::evaluate_potential_post_qmmm(bool need_e, bool need_v,
                                                const gmd::qmmm::QmEvalOutput* qout,
                                                double img_alpha, double& pe_sum,
                                                double vir_sum[6], double* d_ev7_accum,
                                                const gmd::GmdBox* d_cell) {
  if (qmmm.active && qout != nullptr) {
    qmmm_apply_gpu(*qout, img_alpha, pe_sum);
  }
  if (n_vsites > 0) {
    double* ev7_target = (d_ev7_accum != nullptr) ? d_ev7_accum : d_topo_ev7;
    double* d_vir_ptr = (has_topology && need_v) ? (ev7_target + 1) : nullptr;
    const double* cell_h6 = (d_cell != nullptr) ? nullptr : &cell.lx;
    const double* cell_hinv6 = (d_cell != nullptr) ? nullptr : &cell.inv_lx;
    const int32_t pmask = (cell.pbc[0] ? 1 : 0) | (cell.pbc[1] ? 2 : 0) | (cell.pbc[2] ? 4 : 0);
    const double* d_cell_h12 = (d_cell != nullptr) ? &d_cell->lx : nullptr;
    GMD_CUDA_TRY(gmd::compiled_frames::launch_pullback_virtual_sites(
        n_vsites, cell_h6, cell_hinv6, pmask, d_cell_h12, d_vsite_types, d_vsite_atoms,
        d_vsite_params, d_x, d_f, d_vir_ptr, stream));
  }
  if (has_topology && (need_e || need_v) && d_ev7_accum == nullptr) {
    gmd::dev::copy_d2h_async(h_topo_ev7, d_topo_ev7, 7, stream, "engine.copy_topo_ev7");
    gmd::dev::sync_stream(stream, "engine.sync_topo_ev7");
    if (need_e) pe_sum += h_topo_ev7[0];
    if (need_v) {
      for (int c = 0; c < 6; ++c) vir_sum[c] += h_topo_ev7[1 + c];
    }
  }
}

#endif  // GMD_HAS_GPU

void gmd_engine_t::destroy() {
  cpu_eng.reset();
#ifdef GMD_HAS_GPU
  destroy_topo_graph();
  pme.destroy();
  water_nb.destroy();
  cluster_nb.destroy();
  gmd::destroy_events_all(ev_pme_start, ev_pme_done, ev_bonded_done);
  gmd::destroy_streams_all(pme_stream, bonded_stream);
  for (auto& m : models) m.close();
  models.clear();

  gmd::free_dev_all(
      d_v, d_x_hold, d_mass, d_inv_mass, d_map_array, d_ghost_counts, d_ghost_off, d_nlist_cnt,
      d_row_ptr, d_x, d_f, d_sys_type, d_tag, d_atom_cell, d_cell_x4, d_ghost_owner,
      d_ghost_shift, d_cell_counts, d_cell_start, d_cell_write, d_col_idx, d_bond_atoms,
      d_bond_params, d_angle_atoms, d_angle_params, d_dih_atoms, d_dih_params, d_ub_atoms,
      d_ub_params, d_imp_atoms, d_imp_params, d_cmap_atoms, d_cmap_tables, d_qbond_atoms,
      d_qbond_params, d_ba_atoms, d_ba_params, d_settle_atoms, d_settle_params, d_cluster_ptr,
      d_cluster_atoms, d_cluster_dists, d_x_prev, d_cons_vir6, d_q, d_sigma, d_epsilon,
      d_excl_row_ptr, d_excl_col_idx, d_excl_pairs_pme, d_nb_csr_type, d_nb_csr_tab4,
      d_vsite_types, d_vsite_atoms, d_vsite_params, d_p14_atoms, d_p14_params, d_cub_tmp,
      d_need_rebuild, d_ke, d_thermo_rng_step, d_csvr_alpha, d_ke6, d_topo_ev7, d_fire4,
      d_thermo_ev13, d_mlip_ev7_tmp, d_step_cell, d_qmmm_atoms, d_qmmm_is_qm_or_link,
      d_qmmm_link_qm_local, d_qmmm_link_qm_sys, d_qmmm_link_mm_sys, d_qmmm_link_u, d_qmmm_link_r,
      d_qmmm_link_alpha, d_qmmm_max_rad, d_qmmm_qm_x, d_qmmm_qm_q, d_qmmm_phi, d_qmmm_efield,
      d_qmmm_shift_ha, d_qmmm_resp_ha, d_qmmm_f_qm_ha, d_qmmm_f_qm_ev, d_qmmm_mm_count,
      d_qmmm_mm_idx, d_qmmm_mm_x, d_qmmm_mm_q, d_qmmm_f_mm_ha, d_qmmm_ewald_kx, d_qmmm_ewald_ky,
      d_qmmm_ewald_kz, d_qmmm_ewald_2c, d_qmmm_ewald_cos, d_qmmm_ewald_sin, d_qmmm_ewald_sc,
      d_qmmm_ewald_ss);
  nb_csr_n_types = cap_qmmm_f_mm = cap_qmmm_ewald_k = n_qmmm_ewald_k = 0;

  for (int k = 0; k < kThermoRingSlots; ++k) {
    gmd::destroy_events_all(thermo_ring[k].ev);
    thermo_ring[k].h_ev13 = nullptr;
  }
  gmd::free_host_all(h_qmmm_mm_count, h_thermo_ring_ev13, h_need_rebuild, h_ke, h_ke6,
                     h_scalar_i32, h_topo_ev7, h_fire4, h_cons_vir6);
  if (owns_stream) gmd::destroy_streams_all(stream);
  stream = nullptr;
#endif  // GMD_HAS_GPU
}

namespace gmd {

int32_t engine_create_impl(const gmd_system_desc_t* sys,
                           const gmd_potential_desc_t* pot,
                           const gmd_exec_options_t* opts,
                           gmd_engine_handle_t* out_handle) {
  if (!sys || !pot || !out_handle || sys->n_atoms <= 0) {
    gmd::last_global_error() = "Invalid arguments to gmd_engine_create_ex";
    return 1;
  }
  *out_handle = nullptr;
  auto eng = std::make_unique<gmd_engine_t>();

  try {
    std::string req_backend = "auto";
    int32_t req_threads = 0;
    int32_t req_dev = 0;
    if (opts) {
      if (opts->backend && opts->backend[0]) {
        req_backend = gmd::fmt_detail::to_lower(opts->backend);
      }
      req_threads = opts->num_threads;
      req_dev = opts->device_id;
    }

    if (pot->n_models > 0 && pot->models == nullptr) {
      throw std::runtime_error("pot->n_models > 0 but pot->models is null");
    }

    bool use_cpu = false;
#ifdef GMD_HAS_GPU
    // Probe whether any supplied MLIP .so is CPU-only (HOST_EVAL without DEVICE_EVAL)
    // so `backend="auto"` transparently dispatches CPU-compiled MLIPs to CpuEngine.
    bool any_cpu_only_mlip = false;
    std::string cpu_only_mlip_path;
    const bool explicit_cpu =
        (req_backend == "cpu" || req_backend == "omp" || req_backend == "openmp");
    if (!explicit_cpu) {
      for (int32_t m = 0; m < pot->n_models; ++m) {
        const char* so_p = pot->models[m].so_path;
        if (!so_p || !so_p[0]) continue;
        gmd::dev::DynamicLibrary probe_dl;
        if (probe_dl.open(so_p, gmd::dev::DlOpenMode::NowLocal)) {
          auto fn_info = probe_dl.symbol<gqc_mlip_cuda_get_info_fn>("gqc_mlip_cuda_get_info");
          if (fn_info) {
            const gqc_mlip_cuda_info_t* info = fn_info();
            if (info && (info->capabilities & GQC_MLIP_CUDA_CAP_HOST_EVAL) != 0u &&
                (info->capabilities & GQC_MLIP_CUDA_CAP_DEVICE_EVAL) == 0u) {
              any_cpu_only_mlip = true;
              cpu_only_mlip_path = so_p;
            }
          }
        }
        if (any_cpu_only_mlip) break;
      }
    }

    if (explicit_cpu) {
      use_cpu = true;
    } else if (req_backend == "cuda" || req_backend == "gpu") {
      if (any_cpu_only_mlip) {
        throw std::runtime_error(
            "MLIP bundle '" + cpu_only_mlip_path +
            "' was compiled for CPU host execution only; use device='cpu' (or recompile with "
            "target='cuda' or target='both')");
      }
      use_cpu = false;
    } else if (req_backend == "auto") {
      if (any_cpu_only_mlip) {
        if (pot->qmmm != nullptr) {
          throw std::runtime_error(
              "MLIP bundle '" + cpu_only_mlip_path +
              "' was compiled for CPU host execution only, which cannot be combined with "
              "GPU-only QM/MM embedding; recompile the MLIP with target='cuda' or target='both'.");
        }
        use_cpu = true;
      } else {
        if (gmd::dev::device_count() <= 0) {
          if (pot->qmmm == nullptr) {
            use_cpu = true;
          }
        }
      }
    } else {
      throw std::runtime_error("Unknown execution backend '" + req_backend +
                               "' (expected 'auto', 'cuda', or 'cpu')");
    }
#else
    (void)req_dev;
    if (req_backend == "cuda" || req_backend == "gpu") {
      throw std::runtime_error(kNoCudaBuildMsg);
    } else if (req_backend == "auto" || req_backend == "cpu" || req_backend == "omp" ||
               req_backend == "openmp") {
      use_cpu = true;
    } else {
      throw std::runtime_error("Unknown execution backend '" + req_backend +
                               "' (expected 'auto', 'cuda', or 'cpu')");
    }
#endif

    eng->nlocal = sys->n_atoms;
    if (use_cpu) {
      eng->backend_name = "cpu";
      eng->cpu_eng = std::make_unique<gmd::CpuEngine>();
      eng->cpu_eng->init(*sys, *pot, req_threads);
      *out_handle = eng.release();
      return 0;
    }

#ifdef GMD_HAS_GPU
    eng->backend_name = "cuda";
    eng->device_id = req_dev;
    gmd::dev::set_device(eng->device_id, "engine.create");
    eng->skin = (pot->skin_ang >= 0.0) ? pot->skin_ang : 1.0;
    for (int a = 0; a < 3; ++a) {
      eng->lo[a] = sys->lo[a];
      eng->box[a] = sys->box[a];
      eng->tilt[a] = sys->tilt[a];
      eng->pbc[a] = sys->pbc[a] ? 1 : 0;
      if (eng->box[a] <= 0.0) {
        throw std::runtime_error("System box dimensions must be positive");
      }
    }
    eng->sync_cell();

    eng->species_names.resize(sys->n_species);
    for (int32_t s = 0; s < sys->n_species; ++s) {
      eng->species_names[s] = sys->species_names[s] ? sys->species_names[s] : "";
    }
    eng->h_atom_species.assign(sys->atom_species, sys->atom_species + sys->n_atoms);
    eng->h_mass.assign(sys->masses, sys->masses + sys->n_atoms);
    if (sys->atom_ids) {
      eng->h_atom_ids.assign(sys->atom_ids, sys->atom_ids + sys->n_atoms);
    } else {
      eng->h_atom_ids.resize(sys->n_atoms);
      for (int32_t i = 0; i < sys->n_atoms; ++i) eng->h_atom_ids[i] = i + 1;
    }

    gmd::dev::create_stream(eng->stream, /*high_priority=*/false, "engine.stream");

    // 1. Load compiled GQC potential .so bundle(s) if any.
    double max_rcut = 0.0;
    double max_csr_rcut = 0.0;
    eng->need_engine_csr = false;
    eng->models.reserve(static_cast<size_t>(std::max<int32_t>(0, pot->n_models)));

    for (int32_t m = 0; m < pot->n_models; ++m) {
      const char* so_path = pot->models[m].so_path;
      if (!so_path || !so_path[0]) {
        throw std::runtime_error("Empty model so_path in gmd_potential_desc_t");
      }
      LoadedBundle lb;
      lb.scale = (pot->models[m].has_scale != 0) ? pot->models[m].scale : 1.0;

      // Active-atom subset hybrid path (pair_style hybrid / species-region / ONIOM ML-MM):
      // Spin up a compact sub-engine on the exact active subset sharing `eng->stream`.
      if (pot->models[m].dprc_mode == 0 && pot->models[m].n_active_atoms > 0 &&
          pot->models[m].active_atoms != nullptr) {
        const int32_t n_act = pot->models[m].n_active_atoms;
        std::vector<int32_t> act(pot->models[m].active_atoms,
                                 pot->models[m].active_atoms + n_act);
        std::vector<std::string> sub_sp_names;
        std::vector<int32_t> sys_sp_to_sub(sys->n_species, -1);
        std::vector<int32_t> sub_atom_sp(n_act);
        std::vector<double> sub_mass(n_act);
        std::vector<double> sub_pos(static_cast<size_t>(n_act) * 3);
        for (int32_t k = 0; k < n_act; ++k) {
          const int32_t idx = act[k];
          if (idx < 0 || idx >= eng->nlocal) {
            throw std::runtime_error("active_atoms index out of range in gmd_model_bundle_t");
          }
          const int32_t sp_i = eng->h_atom_species[idx];
          if (sys_sp_to_sub[sp_i] < 0) {
            sys_sp_to_sub[sp_i] = static_cast<int32_t>(sub_sp_names.size());
            sub_sp_names.push_back(eng->species_names[sp_i]);
          }
          sub_atom_sp[k] = sys_sp_to_sub[sp_i];
          sub_mass[k] = eng->h_mass[idx];
          sub_pos[3 * k + 0] = sys->positions[3 * idx + 0];
          sub_pos[3 * k + 1] = sys->positions[3 * idx + 1];
          sub_pos[3 * k + 2] = sys->positions[3 * idx + 2];
        }
        std::vector<const char*> sub_sp_cstr(sub_sp_names.size());
        for (size_t s = 0; s < sub_sp_names.size(); ++s) sub_sp_cstr[s] = sub_sp_names[s].c_str();

        gmd_system_desc_t sub_sys{};
        sub_sys.n_atoms = n_act;
        sub_sys.n_species = static_cast<int32_t>(sub_sp_cstr.size());
        sub_sys.species_names = sub_sp_cstr.data();
        sub_sys.atom_species = sub_atom_sp.data();
        sub_sys.masses = sub_mass.data();
        sub_sys.positions = sub_pos.data();
        for (int a = 0; a < 3; ++a) {
          sub_sys.lo[a] = eng->lo[a];
          sub_sys.box[a] = eng->box[a];
          sub_sys.tilt[a] = eng->tilt[a];
          sub_sys.pbc[a] = eng->pbc[a];
        }
        gmd_model_bundle_t sub_mb{};
        sub_mb.so_path = so_path;
        sub_mb.weights_path = pot->models[m].weights_path;
        gmd_potential_desc_t sub_pot{};
        sub_pot.n_models = 1;
        sub_pot.models = &sub_mb;
        sub_pot.skin_ang = eng->skin;
        gmd_exec_options_t sub_opts{};
        sub_opts.backend = "cuda";
        sub_opts.device_id = eng->device_id;

        if (gmd_engine_create_ex(&sub_sys, &sub_pot, &sub_opts, &lb.sub_eng) != 0 ||
            !lb.sub_eng) {
          throw std::runtime_error("Failed to create hybrid subset sub-engine: " +
                                   gmd::last_global_error());
        }
        gmd::dev::destroy_stream(lb.sub_eng->stream);
        lb.sub_eng->stream = eng->stream;
        lb.sub_eng->owns_stream = false;

        lb.has_subset = true;
        lb.n_active = n_act;
        gmd::dev::upload_sync(lb.d_active_atoms, act.data(), static_cast<size_t>(n_act),
                              "engine.active_atoms");
        eng->models.push_back(std::move(lb));
        continue;
      }

      gmd::open_mlip_cuda_so(so_path, pot->models[m].weights_path, lb.dl, lb.handle, lb.info,
                             lb.destroy_fn, lb.eval_dev, lb.last_err, &lb.eval_dev_async);

      if (pot->models[m].dprc_mode != 0) {
        struct LbGuard {
          LoadedBundle* b;
          bool committed = false;
          ~LbGuard() {
            if (!committed && b) b->close();
          }
        } lb_guard{&lb, false};
        gmd::init_dprc_bundle_gpu(*eng, lb, pot->models[m]);
        eng->models.push_back(std::move(lb));
        lb_guard.committed = true;
        continue;
      }

      // Map system species -> model type indices (fall back to ordinal if species names unspecified).
      try {
        lb.sys_to_model = gmd::map_species_to_model_types(eng->species_names, lb.info, so_path,
                                                          /*strict_t_ordinal=*/true);
      } catch (...) {
        lb.close();
        throw;
      }

      // Only use CELL_AUTO on 3D periodic boxes (its 3D cell builder assumes periodic box).
      const bool all_pbc = (eng->pbc[0] && eng->pbc[1] && eng->pbc[2]);
      lb.use_cell_auto = all_pbc && ((lb.info->capabilities & GQC_MLIP_CUDA_CAP_CELL_AUTO) != 0);
      max_rcut = std::max(max_rcut, lb.info->rcut_angstrom);
      if (!lb.use_cell_auto) {
        eng->need_engine_csr = true;
        max_csr_rcut = std::max(max_csr_rcut, lb.info->rcut_angstrom);
      }

      gmd::upload_dev(lb.d_sys_to_model, lb.sys_to_model.data(),
                      static_cast<size_t>(std::max(1, sys->n_species)));
      eng->models.push_back(std::move(lb));
    }

    // 2. Upload optional GPU molecular topology & nonbonded force field.
    if (pot->topology) {
      const auto& tp = *pot->topology;
      auto upload_term = [&](int32_t count, int32_t n_a, int32_t n_p, const int32_t* h_a,
                             const double* h_p, int32_t& dst_n, int32_t*& d_a, double*& d_p) {
        if (count <= 0 || !h_a || !h_p) return;
        dst_n = count;
        eng->has_topology = true;
        gmd::upload_dev(d_a, h_a, static_cast<size_t>(count) * n_a, "topo_atoms");
        gmd::upload_dev(d_p, h_p, static_cast<size_t>(count) * n_p, "topo_params");
      };
      upload_term(tp.n_bonds, 2, 2, tp.bond_atoms, tp.bond_params, eng->n_bonds, eng->d_bond_atoms,
                  eng->d_bond_params);
      upload_term(tp.n_angles, 3, 2, tp.angle_atoms, tp.angle_params, eng->n_angles,
                  eng->d_angle_atoms, eng->d_angle_params);
      upload_term(tp.n_dihedrals, 4, 3, tp.dihedral_atoms, tp.dihedral_params, eng->n_dihedrals,
                  eng->d_dih_atoms, eng->d_dih_params);
      upload_term(tp.n_urey_bradley, 2, 2, tp.ub_atoms, tp.ub_params, eng->n_urey_bradley,
                  eng->d_ub_atoms, eng->d_ub_params);
      upload_term(tp.n_impropers, 4, 2, tp.improper_atoms, tp.improper_params, eng->n_impropers,
                  eng->d_imp_atoms, eng->d_imp_params);
      if (tp.n_cmaps > 0 && tp.n_cmap_tables > 0 && tp.cmap_grid_dim >= 4 && tp.cmap_atoms &&
          tp.cmap_tables) {
        eng->n_cmaps = tp.n_cmaps;
        eng->cmap_grid_dim = tp.cmap_grid_dim;
        eng->has_topology = true;
        const size_t ntab =
            static_cast<size_t>(tp.n_cmap_tables) * tp.cmap_grid_dim * tp.cmap_grid_dim;
        gmd::upload_dev(eng->d_cmap_atoms, tp.cmap_atoms, static_cast<size_t>(tp.n_cmaps) * 9);
        gmd::upload_dev(eng->d_cmap_tables, tp.cmap_tables, ntab);
      }
      upload_term(tp.n_quartic_bonds, 2, 4, tp.qbond_atoms, tp.qbond_params, eng->n_quartic_bonds,
                  eng->d_qbond_atoms, eng->d_qbond_params);
      upload_term(tp.n_bond_angle_cross, 3, 5, tp.ba_atoms, tp.ba_params, eng->n_bond_angle_cross,
                  eng->d_ba_atoms, eng->d_ba_params);
      eng->lj_form = tp.lj_form;
      if (tp.enable_nonbonded || tp.n_pairs14 > 0) {
        eng->has_topology = true;
        std::vector<double> zeros(eng->nlocal, 0.0);
        eng->h_q.assign(tp.charges ? tp.charges : zeros.data(),
                        (tp.charges ? tp.charges : zeros.data()) + eng->nlocal);
        gmd::upload_dev(eng->d_q, eng->h_q.data(), static_cast<size_t>(eng->nlocal), "q");
        gmd::upload_dev(eng->d_sigma, tp.sigma ? tp.sigma : zeros.data(),
                        static_cast<size_t>(eng->nlocal), "sigma");
        gmd::upload_dev(eng->d_epsilon, tp.epsilon ? tp.epsilon : zeros.data(),
                        static_cast<size_t>(eng->nlocal), "epsilon");
        eng->comb_rule = tp.comb_rule;
        const char* nb_prec_env = std::getenv("GMD_NONBONDED_PRECISION");
        bool env_spfp = false;
        if (nb_prec_env != nullptr) {
          std::string s(nb_prec_env);
          for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
          env_spfp = (s == "spfp" || s == "mixed" || s == "fp32");
        }
        eng->nb_mixed_precision = (tp.mixed_precision != 0) || env_spfp;
      }
      if (tp.n_pairs14 > 0) {
        eng->n_pairs14 = tp.n_pairs14;
        std::vector<double> h_p14_params(static_cast<size_t>(tp.n_pairs14) * 3, 0.0);
        const bool has_lj_tab =
            (tp.n_lj_types > 0 && tp.atom_lj_types && tp.lj_sigma_table && tp.lj_epsilon_table);
        for (int32_t p = 0; p < tp.n_pairs14; ++p) {
          const int32_t i = tp.pairs14_atoms[2 * p + 0];
          const int32_t j = tp.pairs14_atoms[2 * p + 1];
          const double s_lj = tp.pairs14_scales[2 * p + 0];
          const double s_qq = tp.pairs14_scales[2 * p + 1];
          double sig = 0.0, eps = 0.0;
          if (has_lj_tab) {
            const size_t idx =
                static_cast<size_t>(tp.atom_lj_types[i]) * tp.n_lj_types + tp.atom_lj_types[j];
            sig = tp.lj_sigma_table[idx];
            eps = tp.lj_epsilon_table[idx];
          } else if (tp.sigma && tp.epsilon) {
            gmd::combine_lj_pair(tp.comb_rule, tp.sigma[i], tp.sigma[j], tp.epsilon[i],
                                 tp.epsilon[j], sig, eps);
          }
          eps *= s_lj;
          if (eps <= 0.0 || sig <= 0.0) {
            sig = 0.0;
            eps = 0.0;
          }
          h_p14_params[3 * p + 0] = sig;
          h_p14_params[3 * p + 1] = eps;
          h_p14_params[3 * p + 2] = s_qq * gmd::kCoulombEvAng;
        }
        gmd::upload_dev(eng->d_p14_atoms, tp.pairs14_atoms, static_cast<size_t>(tp.n_pairs14) * 2);
        gmd::upload_dev(eng->d_p14_params, h_p14_params.data(), h_p14_params.size());
      }
      if (tp.n_lj_types > 0 && tp.atom_lj_types && tp.lj_sigma_table && tp.lj_epsilon_table) {
        eng->n_lj_types = tp.n_lj_types;
        eng->has_topology = true;
      }
      if (tp.enable_nonbonded) {
        int32_t csr_T = 0;
        std::vector<int32_t> csr_types;
        std::vector<double> csr_tab4;
        if (gmd::build_nb_tab4_host(eng->nlocal, tp.lj_form, tp.comb_rule,
                                    (tp.nb_rcut_ang > 0.0) ? tp.nb_rcut_ang : 10.0, 1024,
                                    tp.n_lj_types, tp.atom_lj_types, tp.lj_sigma_table,
                                    tp.lj_epsilon_table, tp.sigma, tp.epsilon, csr_T, csr_types,
                                    csr_tab4)) {
          eng->nb_csr_n_types = csr_T;
          gmd::upload_dev(eng->d_nb_csr_type, csr_types.data(), csr_types.size());
          gmd::upload_dev(eng->d_nb_csr_tab4, csr_tab4.data(), csr_tab4.size());
        }
      }
      if (tp.n_vsites > 0 && tp.vsite_types && tp.vsite_atoms && tp.vsite_params) {
        eng->n_vsites = tp.n_vsites;
        eng->has_topology = true;
        gmd::upload_dev(eng->d_vsite_types, tp.vsite_types, static_cast<size_t>(tp.n_vsites));
        gmd::upload_dev(eng->d_vsite_atoms, tp.vsite_atoms, static_cast<size_t>(tp.n_vsites) * 4);
        gmd::upload_dev(eng->d_vsite_params, tp.vsite_params,
                        static_cast<size_t>(tp.n_vsites) * 2);
        for (int32_t s = 0; s < tp.n_vsites; ++s) {
          const int32_t iv = tp.vsite_atoms[4 * s + 0];
          if (iv >= 0 && iv < eng->nlocal) eng->h_mass[iv] = 0.0;
        }
      }
      std::vector<int32_t> ex_rp;
      std::vector<int32_t> ex_ci;
      if (tp.enable_nonbonded) {
        eng->enable_nonbonded = true;
        eng->coul_method = tp.coul_method;
        eng->pme_grid_spacing = (tp.pme_grid_spacing > 0.0) ? tp.pme_grid_spacing : 1.0;
        eng->disp_lrc = tp.disp_lrc;
        eng->nb_rcut = (tp.nb_rcut_ang > 0.0) ? tp.nb_rcut_ang : 10.0;
        eng->coul_alpha = (tp.coul_alpha >= 0.0) ? tp.coul_alpha : 0.20;
        max_rcut = std::max(max_rcut, eng->nb_rcut);

        // Enable Morton-sorted 8x8 cluster-pair tile nonbonded in SPFP mode unless disabled.
        bool allow_cluster_nb = eng->nb_mixed_precision;
        if (const char* cl_env = std::getenv("GMD_NB_CLUSTER"); cl_env && cl_env[0] == '0') {
          allow_cluster_nb = false;
        }
        if (allow_cluster_nb) {
          eng->cluster_nb.init_lj_table(eng->nlocal, eng->lj_form, eng->comb_rule, eng->nb_rcut,
                                        eng->n_lj_types,
                                        (eng->n_lj_types > 0) ? tp.atom_lj_types : nullptr,
                                        (eng->n_lj_types > 0) ? tp.lj_sigma_table : nullptr,
                                        (eng->n_lj_types > 0) ? tp.lj_epsilon_table : nullptr,
                                        tp.sigma, tp.epsilon);
        }
        if (!eng->cluster_nb.active) {
          eng->need_engine_csr = true;
          max_csr_rcut = std::max(max_csr_rcut, eng->nb_rcut);
        }

        if (eng->coul_method == GMD_COUL_PME) {
          std::vector<double> h_q_vec(eng->nlocal, 0.0);
          if (tp.charges) h_q_vec.assign(tp.charges, tp.charges + eng->nlocal);
          const bool use_spfp_pme = eng->nb_mixed_precision && (pot->qmmm == nullptr);
          gmd::dev::StreamHandle pme_s = eng->stream;
          if (use_spfp_pme) {
            const char* hp_env = std::getenv("GMD_PME_HI_PRIO");
            const bool pme_hi_prio = !(hp_env && hp_env[0] == '0');
            gmd::dev::create_stream(eng->pme_stream, pme_hi_prio, "engine.pme_stream");
            gmd::dev::create_event(eng->ev_pme_start, "engine.ev_pme_start");
            gmd::dev::create_event(eng->ev_pme_done, "engine.ev_pme_done");
            pme_s = eng->pme_stream;
          }
          eng->pme.init(eng->cell, eng->nb_rcut, tp.coul_alpha, eng->pme_grid_spacing, h_q_vec,
                        pme_s, use_spfp_pme);
          if (tp.n_exclusions > 0 && tp.excl_pairs) {
            eng->n_excl_pairs_pme = tp.n_exclusions;
            gmd::upload_dev(eng->d_excl_pairs_pme, tp.excl_pairs,
                            static_cast<size_t>(tp.n_exclusions) * 2, "excl_pairs_pme");
          }
        }

        if (eng->disp_lrc) {
          gmd::precompute_lj_lrc_sums(eng->nlocal, eng->lj_form, eng->comb_rule, eng->n_lj_types,
                                      (eng->n_lj_types > 0) ? tp.atom_lj_types : nullptr,
                                      (eng->n_lj_types > 0) ? tp.lj_sigma_table : nullptr,
                                      (eng->n_lj_types > 0) ? tp.lj_epsilon_table : nullptr,
                                      tp.sigma, tp.epsilon, eng->lrc_c6_sum, eng->lrc_c12_sum);
        }

        // Build symmetric sorted per-atom exclusion CSR.
        gmd::build_excl_csr_host(eng->nlocal, tp.n_exclusions, tp.excl_pairs, ex_rp, ex_ci);
        gmd::upload_dev(eng->d_excl_row_ptr, ex_rp.data(), ex_rp.size(), "excl_rp");
        if (!ex_ci.empty()) {
          gmd::upload_dev(eng->d_excl_col_idx, ex_ci.data(), ex_ci.size(), "excl_ci");
        }
      }

      // Upload holonomic rigid constraints (SETTLE + coupled-cluster RATTLE).
      std::vector<int32_t> h_settle_atoms;
      std::vector<double> h_settle_params;
      std::vector<int32_t> raw_cons_atoms;
      std::vector<double> raw_cons_dists;
      if (tp.n_settle > 0 && tp.settle_atoms && tp.settle_params) {
        for (int32_t s = 0; s < tp.n_settle; ++s) {
          const int32_t io = tp.settle_atoms[3 * s + 0];
          const int32_t ih1 = tp.settle_atoms[3 * s + 1];
          const int32_t ih2 = tp.settle_atoms[3 * s + 2];
          const double roh = tp.settle_params[2 * s + 0];
          const double rhh = tp.settle_params[2 * s + 1];
          if (std::fabs(eng->h_mass[ih1] - eng->h_mass[ih2]) <=
              1e-6 * std::max(1.0, eng->h_mass[ih1])) {
            h_settle_atoms.insert(h_settle_atoms.end(), {io, ih1, ih2});
            h_settle_params.insert(h_settle_params.end(), {roh, rhh});
            ++eng->n_settle;
          } else {
            raw_cons_atoms.insert(raw_cons_atoms.end(), {io, ih1, io, ih2, ih1, ih2});
            raw_cons_dists.insert(raw_cons_dists.end(), {roh, roh, rhh});
          }
        }
      }
      if (tp.n_constraints > 0 && tp.constraint_atoms && tp.constraint_dists) {
        raw_cons_atoms.insert(raw_cons_atoms.end(), tp.constraint_atoms,
                              tp.constraint_atoms + 2 * tp.n_constraints);
        raw_cons_dists.insert(raw_cons_dists.end(), tp.constraint_dists,
                              tp.constraint_dists + tp.n_constraints);
      }
      eng->n_constraints = static_cast<int32_t>(raw_cons_dists.size());
      if (eng->n_settle > 0) {
        eng->has_topology = true;
        gmd::upload_dev(eng->d_settle_atoms, h_settle_atoms.data(), h_settle_atoms.size());
        gmd::upload_dev(eng->d_settle_params, h_settle_params.data(), h_settle_params.size());
        if (eng->enable_nonbonded && eng->nb_mixed_precision && eng->cluster_nb.active &&
            eng->models.empty() && pot->qmmm == nullptr && !eng->need_engine_csr &&
            eng->n_vsites == 0) {
          if (eng->water_nb.try_init(eng->nlocal, eng->lj_form, eng->n_settle, h_settle_atoms,
                                     h_settle_params, eng->h_q, ex_rp, ex_ci, eng->cluster_nb)) {
            if (!eng->ev_pme_start) {
              gmd::dev::create_event(eng->ev_pme_start, "engine.ev_pme_start");
            }
            gmd::dev::create_stream(eng->bonded_stream, /*high_priority=*/false,
                                    "engine.bonded_stream");
            gmd::dev::create_event(eng->ev_bonded_done, "engine.ev_bonded_done");
          }
        }
      }
      if (eng->n_constraints > 0) {
        eng->has_topology = true;
        std::vector<int32_t> c_ptr, c_atoms;
        std::vector<double> c_dists;
        gmd::build_constraint_clusters(eng->nlocal, eng->n_constraints, raw_cons_atoms.data(),
                                       raw_cons_dists.data(), c_ptr, c_atoms, c_dists);
        eng->n_clusters = static_cast<int32_t>(c_ptr.size()) - 1;
        gmd::upload_dev(eng->d_cluster_ptr, c_ptr.data(), c_ptr.size());
        gmd::upload_dev(eng->d_cluster_atoms, c_atoms.data(), c_atoms.size());
        gmd::upload_dev(eng->d_cluster_dists, c_dists.data(), c_dists.size());
      }
      if (eng->has_constraints()) {
        gmd::alloc_dev(eng->d_x_prev, static_cast<size_t>(eng->nlocal) * 3);
        gmd::alloc_dev(eng->d_cons_vir6, 6);
        gmd::alloc_host(eng->h_cons_vir6, 6);
      }
    }

    if (pot->qmmm != nullptr) {
      gmd::init_qmmm_gpu(*eng, *pot->qmmm);
    }

    if (eng->models.empty() && !eng->has_topology && !eng->qmmm.active) {
      throw std::runtime_error(
          "Potential specification has neither compiled model .so, molecular topology, nor QM/MM");
    }

    eng->ghost_rcut = max_rcut;
    eng->engine_csr_rcut = max_csr_rcut;
    eng->single_model_direct_types =
        (eng->models.size() == 1 && !eng->models[0].has_subset && !eng->models[0].dprc_mode);

    // 3. Allocate local GPU buffers & upload initial coordinates/velocities/masses.
    const int32_t n = eng->nlocal;
    const size_t ns = static_cast<size_t>(n);
    gmd::alloc_dev(eng->d_v, ns * 3);
    gmd::alloc_dev(eng->d_x_hold, ns * 3);
    gmd::alloc_dev(eng->d_mass, ns);
    gmd::alloc_dev(eng->d_inv_mass, ns);
    gmd::alloc_dev(eng->d_map_array, ns + 1);
    gmd::alloc_dev(eng->d_ghost_counts, ns + 1);
    gmd::alloc_dev(eng->d_ghost_off, ns + 1);
    gmd::alloc_dev(eng->d_nlist_cnt, ns + 1);
    gmd::alloc_dev(eng->d_row_ptr, ns + 1);
    gmd::alloc_dev(eng->d_need_rebuild, 1);
    gmd::alloc_dev(eng->d_ke, 1);
    gmd::alloc_dev(eng->d_thermo_rng_step, 1);
    gmd::dev::zero_sync(eng->d_thermo_rng_step, 1, "engine.zero_rng_step");
    gmd::alloc_dev(eng->d_csvr_alpha, 1);
    gmd::alloc_dev(eng->d_ke6, 6);
    gmd::alloc_dev(eng->d_topo_ev7, 7);
    gmd::alloc_dev(eng->d_fire4, 4);
    gmd::alloc_dev(eng->d_thermo_ev13, 13);
    gmd::alloc_dev(eng->d_mlip_ev7_tmp, 7);
    gmd::alloc_dev(eng->d_step_cell, 1);
    gmd::alloc_host(eng->h_need_rebuild, 1);
    gmd::alloc_host(eng->h_ke, 1);
    gmd::alloc_host(eng->h_ke6, 6);
    gmd::alloc_host(eng->h_scalar_i32, 1);
    gmd::alloc_host(eng->h_topo_ev7, 7);
    gmd::alloc_host(eng->h_fire4, 4);
    gmd::alloc_host(eng->h_thermo_ring_ev13,
                    static_cast<size_t>(gmd_engine_t::kThermoRingSlots) * 13);
    for (int k = 0; k < gmd_engine_t::kThermoRingSlots; ++k) {
      eng->thermo_ring[k].h_ev13 = eng->h_thermo_ring_ev13 + k * 13;
      gmd::dev::create_event(eng->thermo_ring[k].ev, "engine.thermo_ev");
    }

    std::vector<double> h_inv_m(n);
    for (int32_t i = 0; i < n; ++i) {
      h_inv_m[i] = (eng->h_mass[i] > 0.0) ? (1.0 / eng->h_mass[i]) : 0.0;
    }
    std::vector<int32_t> h_map(n + 1, -1);
    for (int32_t t = 1; t <= n; ++t) h_map[t] = t - 1;

    gmd::dev::copy_h2d_sync(eng->d_mass, eng->h_mass.data(), ns, "engine.mass");
    gmd::dev::copy_h2d_sync(eng->d_inv_mass, h_inv_m.data(), ns, "engine.inv_mass");
    gmd::dev::copy_h2d_sync(eng->d_map_array, h_map.data(), ns + 1, "engine.map_array");

    if (sys->velocities) {
      gmd::dev::copy_h2d_sync(eng->d_v, sys->velocities, ns * 3, "engine.v");
    } else {
      gmd::dev::zero_sync(eng->d_v, ns * 3, "engine.zero_v");
    }

    eng->ensure_nall_cap(n * 2 + 256, /*preserve_local=*/false);
    gmd::dev::copy_h2d_sync(eng->d_x, sys->positions, ns * 3, "engine.x");

    std::vector<int32_t> init_types(n);
    if (eng->single_model_direct_types) {
      for (int32_t i = 0; i < n; ++i) {
        init_types[i] = eng->models[0].sys_to_model[eng->h_atom_species[i]];
      }
    } else {
      init_types = eng->h_atom_species;
    }
    gmd::dev::copy_h2d_sync(eng->d_sys_type, init_types.data(), ns, "engine.sys_type");

    eng->update_box_grid();
    *out_handle = eng.release();
    return 0;
#else
    throw std::runtime_error(kNoCudaBuildMsg);
#endif
  } catch (const std::exception& ex) {
    gmd::last_global_error() = ex.what();
    return 1;
  }
}

}  // namespace gmd
