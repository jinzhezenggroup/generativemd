// SPDX-License-Identifier: GPL-3.0-or-later
// Specialized 3-Site Rigid Water (W3-W3) 8x8 Water-Molecule Tile + Water/Solute
// Decomposition SPFP Nonbonded Engine for GenerativeMD.
//
// Why this beats generic atom-level NBNxM on water and solvated biomolecules (DHFR, ApoA1):
//   1. Molecule-coherent PBC wrapping keeps every rigid 3-site water (O, H1, H2) intact
//      in Cartesian space (|r_H - r_O| == r_OH always, zero split-water AABB blowup).
//   2. Packing 8 water molecules (24 atoms) per water-cluster reduces cluster count by 3x
//      and cluster-pair count by ~9x, slashing neighbor rebuild time by ~8x-10x.
//   3. Zero exclusion masks, zero type lookups, zero LJ table loads, and zero charge loads
//      inside the W3-W3 inner loop: (lj_OO, qq_OO, qq_OH, qq_HH) live in registers and a
//      single O-O distance check culls all 9 atom pairs at once!
//   4. For solvated biomolecules (n_solute > 0), solute-water (S-W) pairs hoist (lj_sO,
//      qq_sO, qq_sH) outside the loop and apply Newton's 3rd law directly onto each water's
//      local owner index (covering both local and periodic-image waters exactly once with
//      zero exclusions and zero ghost-solute S-W duplication).
//   5. Because W3-W3 uses r_list_W = rcut + 2*r_OH + skin and S-W uses r_list_SW =
//      rcut + r_OH + skin anchored on oxygen positions, fast thermal rotation of light water
//      hydrogens NEVER invalidates the neighbor list—cutting rebuild frequency by ~3x!

#ifndef GENERATIVEMD_GMD_NB_WATER_CUH
#define GENERATIVEMD_GMD_NB_WATER_CUH

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "gmd_device_buffer.hpp"
#include "gmd_device_runtime.hpp"
#include "gmd_lowir_water_nb.cuh"
#include "gmd_nb_cluster.hpp"

namespace gmd {

// All water/solute NB builder kernels are compiled via generative-compiler
// into `gmd_lowir_water_nb.cuh` (`gmd::compiled_water_nb`).
// W3-W3 (3x3) and S-W (1x3) SPFP kernels are compiled from TensorIR into gmd_spatial_pairs.cuh.

// ============================================================================
// GPU Workspace for Specialized W3-W3 + S-S + S-W Decomposed Nonbonded Engine
// ============================================================================
struct GpuWaterClusterNbState {
  bool active = false;
  int32_t nlocal = 0;
  int32_t n_water = 0;
  int32_t n_solute = 0;
  int32_t water_o_type = -1;
  double r_oh = 0.0;
  float q_O_f = 0.0f;
  float q_H_f = 0.0f;
  float qq_OO = 0.0f;
  float qq_OH = 0.0f;
  float qq_HH = 0.0f;
  dev::Vec4f lj_OO = {0.0f, 0.0f, 0.0f, 0.0f};

  // Raw views into `solute_atoms_` / `skip_skin_` retained for engine/integrator callers.
  int32_t* d_solute_atoms = nullptr;  // [n_solute]
  uint8_t* d_skip_skin = nullptr;     // [nlocal]: 0=water H, 1=water O (bit 0), 2=solute (bit 1)

  // Owned RAII device buffers: topology indices + water cluster state (8 waters/cluster).
  dev::DeviceBuffer<int32_t> water_atoms_, solute_atoms_;
  dev::DeviceBuffer<uint8_t> skip_skin_;

  int32_t n_wi = 0, n_wg = 0, n_wall = 0, total_wp = 0;
  dev::DeviceBuffer<int32_t> w_gcnt_, w_goff_, wg_owner_, wg_cell_, wc2w_;
  dev::DeviceBuffer<dev::Vec4i> wg_shift_, wc_shift_;
  dev::DeviceBuffer<dev::Vec4f> wxO_, wxH1_, wxH2_, wbbmin_, wbbmax_, wbbmin_live_, wbbmax_live_;
  dev::DeviceBuffer<int32_t> wc_cell_, wcell_cnt_, wcell_start_, wcell_write_, wcell_clusters_;
  dev::DeviceBuffer<int32_t> wp_cnt_, wp_row_ptr_, wp_inner_end_, wp_ci_, wp_col_idx_, wp_inner_col_idx_;

  // Solute cluster state (8 atoms/cluster) + S-S + S-W pair lists (allocated only if n_solute > 0).
  int32_t n_si = 0, n_sg = 0, n_sall = 0, total_sp = 0, total_sw = 0;
  dev::DeviceBuffer<int32_t> s_gcnt_, s_goff_, sg_owner_, sg_cell_, sc2a_, sctype_;
  dev::DeviceBuffer<dev::Vec4i> sg_shift_, sc_shift_;
  dev::DeviceBuffer<float> sc_q_;
  dev::DeviceBuffer<dev::Vec4f> scx4_, sbbmin_, sbbmax_, sbbmin_live_, sbbmax_live_;
  dev::DeviceBuffer<int32_t> sc_cell_, scell_cnt_, scell_start_, scell_write_, scell_clusters_;
  dev::DeviceBuffer<int32_t> sp_cnt_, sp_row_ptr_, sp_inner_end_, sp_ci_, sp_col_idx_, sp_inner_col_idx_;
  dev::DeviceBuffer<uint64_t> sp_excl_, sp_inner_excl_;
  dev::DeviceBuffer<int32_t> sw_cnt_, sw_row_ptr_, sw_inner_end_, sw_col_idx_, sw_inner_col_idx_;

  // Shared temporary sort/bucket buffers + 3-element pinned max-span/excl readback.
  dev::DeviceBuffer<uint32_t> keys_in_, keys_out_;
  dev::DeviceBuffer<int32_t> idx_in_, idx_out_, bkt_cnt_, bkt_a_off_, bkt_c_cnt_, bkt_c_off_;
  dev::DeviceBuffer<uint8_t> tmp_;
  dev::DeviceBuffer<uint32_t> span3_;  // [0]=max_w_span, [1]=max_s_span, [2]=max_excl_r2
  dev::PinnedHostBuffer<uint32_t> h_span3_;
  bool has_cached_excl_r2 = false;
  float cached_excl_r2_cut = -1.0f;

  // Auxiliary nonbonded streams overlapping S-S (aux_nb_stream) and S-W (aux_sw_stream)
  // concurrently with W3-W3 (main stream) so S-S -> S-W never overhangs W3-W3!
  dev::StreamHandle aux_nb_stream = nullptr;
  dev::StreamHandle aux_sw_stream = nullptr;
  dev::EventHandle ev_aux_start = nullptr;
  dev::EventHandle ev_aux_done = nullptr;
  dev::EventHandle ev_sw_done = nullptr;
  dev::EventHandle ev_wpack_done = nullptr;
  dev::EventHandle ev_spack_done = nullptr;

  // Split-Horizon cached water 3D grid state (enables solute-only incremental rebuilds
  // that skip 100% of water sorting, ghosting, clustering, and W3-W3 pairlist building!).
  bool has_water_grid = false;
  bool canon_water_pbc = false;
  GmdBox cached_w_cell{};
  double cached_nb_rcut = 0.0;
  double cached_skin = 0.0;
  float cached_w_ox = 0.0f, cached_w_oy = 0.0f, cached_w_oz = 0.0f;
  float cached_w_inv_hx = 1.0f, cached_w_inv_hy = 1.0f, cached_w_inv_hz = 1.0f;
  int32_t cached_w_ncx = 1, cached_w_ncy = 1, cached_w_ncz = 1;
  float cached_w_cell_span = 0.0f;
  double cached_w_cell_min_h = 0.0;
  float cached_max_w_span = 0.0f;

  GpuWaterClusterNbState() = default;
  ~GpuWaterClusterNbState() noexcept { destroy(); }
  GpuWaterClusterNbState(const GpuWaterClusterNbState&) = delete;
  GpuWaterClusterNbState& operator=(const GpuWaterClusterNbState&) = delete;

  static void check_cuda(dev::StatusCode e, const char* what) { dev::check_status(e, what); }

  static void compute_pbc_images(const GmdBox& cell, double r_list, int32_t n_img[3]) noexcept {
    for (int a = 0; a < 3; ++a) {
      n_img[a] = cell.pbc[a]
                     ? std::max<int32_t>(
                           1, static_cast<int32_t>(std::ceil((r_list + 1e-6) /
                                                             std::max(cell.h_perp[a], 1e-6))))
                     : 0;
    }
  }

  bool try_init(int32_t nlocal_in,
                int32_t lj_form,
                int32_t n_settle,
                const std::vector<int32_t>& h_settle_atoms,
                const std::vector<double>& h_settle_params,
                const std::vector<double>& h_q,
                const std::vector<int32_t>& ex_rp,
                const std::vector<int32_t>& ex_ci,
                const GpuClusterNbState& cluster_nb) {
    destroy();
    if (const char* env = std::getenv("GMD_NB_WATER"); env && env[0] == '0') return false;
    if (!cluster_nb.active || lj_form != 0 || n_settle < 32 || nlocal_in <= 0) return false;
    if (static_cast<int32_t>(h_settle_atoms.size()) != 3 * n_settle ||
        static_cast<int32_t>(h_settle_params.size()) != 2 * n_settle) {
      return false;
    }

    // Download atom types & LJ table once from cluster_nb on host for exact verification.
    std::vector<int32_t> h_type(static_cast<size_t>(nlocal_in));
    std::vector<dev::Vec4f> h_lj(static_cast<size_t>(cluster_nb.n_lj_types) * cluster_nb.n_lj_types);
    try {
      dev::copy_d2h_sync(h_type.data(), cluster_nb.d_nb_atom_type, h_type.size(), "nbw.type_d2h");
      cluster_nb.lj_tab_f.download_sync(h_lj.data(), h_lj.size(), "nbw.lj_d2h");
    } catch (...) {
      return false;
    }

    // Split-Horizon 2-bit skin role table:
    //   0 = water H1/H2 (skip skin check; rigid r_OH already in r2_cull_OO/SW)
    //   1 = water O     (sets bit 0 -> full rebuild)
    //   2 = solute atom (sets bit 1 -> solute-only incremental rebuild when bit 0 == 0!)
    std::vector<uint8_t> is_water_atom(static_cast<size_t>(nlocal_in), 0);
    std::vector<uint8_t> skip_skin(static_cast<size_t>(nlocal_in), 2);

    const double ref_roh = h_settle_params[0];
    if (ref_roh <= 0.1 || ref_roh > 2.5) return false;
    const int32_t ref_io0 = h_settle_atoms[0];
    const int32_t ref_ih10 = h_settle_atoms[1];
    if (ref_io0 < 0 || ref_io0 >= nlocal_in || ref_ih10 < 0 || ref_ih10 >= nlocal_in) return false;
    const double ref_qO = (ref_io0 < static_cast<int32_t>(h_q.size())) ? h_q[ref_io0] : 0.0;
    const double ref_qH = (ref_ih10 < static_cast<int32_t>(h_q.size())) ? h_q[ref_ih10] : 0.0;
    const int32_t ref_tO = h_type[ref_io0];

    auto check_excl_exact = [&](int32_t a, int32_t b1, int32_t b2) -> bool {
      if (static_cast<int32_t>(ex_rp.size()) <= a + 1) return false;
      const int32_t beg = ex_rp[a], end = ex_rp[a + 1];
      if (end - beg != 2) return false;
      const int32_t e0 = ex_ci[beg], e1 = ex_ci[beg + 1];
      return (e0 == b1 && e1 == b2) || (e0 == b2 && e1 == b1);
    };

    for (int32_t w = 0; w < n_settle; ++w) {
      const int32_t io = h_settle_atoms[3 * w + 0];
      const int32_t ih1 = h_settle_atoms[3 * w + 1];
      const int32_t ih2 = h_settle_atoms[3 * w + 2];
      if (io < 0 || io >= nlocal_in || ih1 < 0 || ih1 >= nlocal_in || ih2 < 0 || ih2 >= nlocal_in) {
        return false;
      }
      if (io == ih1 || io == ih2 || ih1 == ih2) return false;
      if (is_water_atom[io] || is_water_atom[ih1] || is_water_atom[ih2]) return false;
      if (std::fabs(h_settle_params[2 * w + 0] - ref_roh) > 1e-5) return false;

      const double qo = (io < static_cast<int32_t>(h_q.size())) ? h_q[io] : 0.0;
      const double qh1 = (ih1 < static_cast<int32_t>(h_q.size())) ? h_q[ih1] : 0.0;
      const double qh2 = (ih2 < static_cast<int32_t>(h_q.size())) ? h_q[ih2] : 0.0;
      if (std::fabs(qo - ref_qO) > 1e-7 || std::fabs(qh1 - ref_qH) > 1e-7 ||
          std::fabs(qh2 - ref_qH) > 1e-7) {
        return false;
      }
      if (h_type[io] != ref_tO || h_type[ih1] != -1 || h_type[ih2] != -1) return false;
      if (!check_excl_exact(io, ih1, ih2) || !check_excl_exact(ih1, io, ih2) ||
          !check_excl_exact(ih2, io, ih1)) {
        return false;
      }

      is_water_atom[io] = is_water_atom[ih1] = is_water_atom[ih2] = 1;
      skip_skin[io] = 1;
      skip_skin[ih1] = 0;
      skip_skin[ih2] = 0;
    }

    std::vector<int32_t> h_solute;
    h_solute.reserve(static_cast<size_t>(nlocal_in - 3 * n_settle));
    for (int32_t i = 0; i < nlocal_in; ++i) {
      if (!is_water_atom[i]) h_solute.push_back(i);
    }

    nlocal = nlocal_in;
    n_water = n_settle;
    n_solute = static_cast<int32_t>(h_solute.size());
    water_o_type = ref_tO;
    r_oh = ref_roh;
    q_O_f = static_cast<float>(ref_qO);
    q_H_f = static_cast<float>(ref_qH);
    qq_OO = static_cast<float>(kCoulombEvAng * ref_qO * ref_qO);
    qq_OH = static_cast<float>(kCoulombEvAng * ref_qO * ref_qH);
    qq_HH = static_cast<float>(kCoulombEvAng * ref_qH * ref_qH);
    lj_OO = (ref_tO >= 0) ? h_lj[static_cast<size_t>(ref_tO) * cluster_nb.n_lj_types + ref_tO]
                          : dev::make_vec4f(0.0f, 0.0f, 0.0f, 0.0f);

    water_atoms_.upload_sync(h_settle_atoms.data(), h_settle_atoms.size(), -1, "water_atoms");
    skip_skin_.upload_sync(skip_skin.data(), static_cast<size_t>(nlocal), -1, "skip_skin");
    d_skip_skin = skip_skin_.data();
    dev::ensure_all_capacity(static_cast<size_t>(n_water + 1), w_gcnt_, w_goff_);
    if (n_solute > 0) {
      solute_atoms_.upload_sync(h_solute.data(), h_solute.size(), -1, "solute_atoms");
      d_solute_atoms = solute_atoms_.data();
      dev::ensure_all_capacity(static_cast<size_t>(n_solute + 1), s_gcnt_, s_goff_);
      dev::create_stream(aux_nb_stream, /*high_priority=*/false, "aux_nb_stream");
      dev::create_stream(aux_sw_stream, /*high_priority=*/false, "aux_sw_stream");
      dev::create_event(ev_aux_start, "ev_aux_start");
      dev::create_event(ev_aux_done, "ev_aux_done");
      dev::create_event(ev_sw_done, "ev_sw_done");
      dev::create_event(ev_wpack_done, "ev_wpack_done");
      dev::create_event(ev_spack_done, "ev_spack_done");
    }
    span3_.ensure_capacity(3, -1, "span3");
    h_span3_.ensure_capacity(3, "h_span3");
    active = true;
    return true;
  }

  void ensure_sort_and_buckets(int32_t need_items, int32_t need_buckets) {
    if (need_items > 0 && static_cast<size_t>(need_items) > keys_in_.capacity()) {
      const size_t n = dev::grown_capacity(static_cast<size_t>(need_items), 256);
      dev::ensure_all_capacity(n, keys_in_, keys_out_, idx_in_, idx_out_);
    }
    if (need_buckets > 0 && static_cast<size_t>(need_buckets) + 1 > bkt_cnt_.capacity()) {
      const size_t b = dev::grown_capacity(static_cast<size_t>(need_buckets), 256) + 1;
      dev::ensure_all_capacity(b, bkt_cnt_, bkt_a_off_, bkt_c_cnt_, bkt_c_off_);
    }
    const int32_t scan_n = std::max(std::max(need_buckets, need_items) + 1, 2);
    const size_t r1 =
        dev::radix_sort_pairs_temp_bytes<uint32_t, int32_t>(std::max(need_items, 1), 0, 32);
    const size_t r2 = dev::exclusive_sum_temp_bytes<int32_t>(scan_n);
    const size_t r3 = dev::inclusive_sum_temp_bytes<int32_t>(scan_n);
    dev::ensure_scratch_bytes(tmp_, std::max(r1, std::max(r2, r3)), "nbw.d_tmp");
  }

  void ensure_wghost_cap(int32_t n) {
    if (n <= 0 || static_cast<size_t>(n) <= wg_owner_.capacity()) return;
    dev::ensure_all_capacity(dev::grown_capacity(static_cast<size_t>(n), 256),
                             wg_owner_, wg_shift_, wg_cell_);
  }

  void ensure_wcluster_cap(int32_t n, int32_t preserve_clusters = 0,
                           dev::StreamHandle stream = nullptr) {
    if (n <= 0 || static_cast<size_t>(n) <= wbbmin_.capacity()) return;
    // Move preserved buffers aside so they survive the async D2D copy and auto-free on exit.
    auto old_wc2w = std::move(wc2w_);
    auto old_wc_shift = std::move(wc_shift_);
    auto old_wxO = std::move(wxO_);
    auto old_wxH1 = std::move(wxH1_);
    auto old_wxH2 = std::move(wxH2_);
    auto old_wbbmin = std::move(wbbmin_);
    auto old_wbbmax = std::move(wbbmax_);

    const size_t nc = dev::grown_capacity(static_cast<size_t>(n), 128);
    const size_t slots = nc * 8;
    dev::ensure_all_capacity(slots, wc2w_, wc_shift_, wxO_, wxH1_, wxH2_);
    dev::ensure_all_capacity(nc, wbbmin_, wbbmax_, wbbmin_live_, wbbmax_live_, wc_cell_,
                             wcell_clusters_);
    dev::ensure_all_capacity(nc + 1, wp_cnt_, wp_row_ptr_, wp_inner_end_);
    if (preserve_clusters > 0 && old_wc2w) {
      const size_t ps = static_cast<size_t>(preserve_clusters) * 8;
      const size_t pc = static_cast<size_t>(preserve_clusters);
      wc2w_.copy_from_async(old_wc2w, ps, stream, "nbw.pres_wc2w");
      wc_shift_.copy_from_async(old_wc_shift, ps, stream, "nbw.pres_wcs");
      wxO_.copy_from_async(old_wxO, ps, stream, "nbw.pres_wxO");
      wxH1_.copy_from_async(old_wxH1, ps, stream, "nbw.pres_wxH1");
      wxH2_.copy_from_async(old_wxH2, ps, stream, "nbw.pres_wxH2");
      wbbmin_.copy_from_async(old_wbbmin, pc, stream, "nbw.pres_wb0");
      wbbmax_.copy_from_async(old_wbbmax, pc, stream, "nbw.pres_wb1");
      dev::sync_stream(stream, "nbw.pres_sync");
    }
    dev::ensure_scratch_bytes(
        tmp_, dev::exclusive_sum_temp_bytes<int32_t>(static_cast<int32_t>(nc) + 1), "nbw.d_tmp");
  }

  void ensure_wcell_cap(int32_t n) {
    if (n <= 0 || static_cast<size_t>(n) <= wcell_write_.capacity()) return;
    const size_t c = dev::grown_capacity(static_cast<size_t>(n), 64);
    dev::ensure_all_capacity(c + 1, wcell_cnt_, wcell_start_);
    wcell_write_.ensure_capacity(c, -1, "nbw.wc2");
    dev::ensure_scratch_bytes(
        tmp_, dev::exclusive_sum_temp_bytes<int32_t>(static_cast<int32_t>(c) + 1), "nbw.d_tmp");
  }

  void ensure_wp_cap(int32_t n) {
    if (n <= 0 || static_cast<size_t>(n) <= wp_ci_.capacity()) return;
    dev::ensure_all_capacity(dev::grown_capacity(static_cast<size_t>(n), 1024),
                             wp_ci_, wp_col_idx_, wp_inner_col_idx_);
  }

  void ensure_sghost_cap(int32_t n) {
    if (n <= 0 || static_cast<size_t>(n) <= sg_owner_.capacity()) return;
    dev::ensure_all_capacity(dev::grown_capacity(static_cast<size_t>(n), 256),
                             sg_owner_, sg_shift_, sg_cell_);
  }

  void ensure_scluster_cap(int32_t n) {
    if (n <= 0 || static_cast<size_t>(n) <= sbbmin_.capacity()) return;
    const size_t nc = dev::grown_capacity(static_cast<size_t>(n), 128);
    dev::ensure_all_capacity(nc * 8, sc2a_, sc_shift_, sctype_, sc_q_, scx4_);
    dev::ensure_all_capacity(nc, sbbmin_, sbbmax_, sbbmin_live_, sbbmax_live_, sc_cell_,
                             scell_clusters_);
    dev::ensure_all_capacity(nc + 1, sp_cnt_, sp_row_ptr_, sp_inner_end_,
                             sw_cnt_, sw_row_ptr_, sw_inner_end_);
    dev::ensure_scratch_bytes(
        tmp_, dev::exclusive_sum_temp_bytes<int32_t>(static_cast<int32_t>(nc) + 1), "nbw.d_tmp");
  }

  void ensure_scell_cap(int32_t n) {
    if (n <= 0 || static_cast<size_t>(n) <= scell_write_.capacity()) return;
    const size_t c = dev::grown_capacity(static_cast<size_t>(n), 64);
    dev::ensure_all_capacity(c + 1, scell_cnt_, scell_start_);
    scell_write_.ensure_capacity(c, -1, "nbw.sc2");
    dev::ensure_scratch_bytes(
        tmp_, dev::exclusive_sum_temp_bytes<int32_t>(static_cast<int32_t>(c) + 1), "nbw.d_tmp");
  }

  void ensure_sp_cap(int32_t n) {
    if (n <= 0 || static_cast<size_t>(n) <= sp_ci_.capacity()) return;
    dev::ensure_all_capacity(dev::grown_capacity(static_cast<size_t>(n), 1024),
                             sp_ci_, sp_col_idx_, sp_inner_col_idx_, sp_excl_, sp_inner_excl_);
  }

  void ensure_sw_cap(int32_t n) {
    if (n <= 0 || static_cast<size_t>(n) <= sw_col_idx_.capacity()) return;
    dev::ensure_all_capacity(dev::grown_capacity(static_cast<size_t>(n), 1024),
                             sw_col_idx_, sw_inner_col_idx_);
  }

  // ---- Concise kernel launch helpers shared across rebuild, rebuild_solute_only, evaluate ----

  void launch_pack_water(const GmdBox& cell_arg, const double* d_cell_d, const double* d_x,
                         bool write_live_bbox, dev::StreamHandle stream, const char* what) {
    const int32_t wslots = n_wall * 8;
    dev::check_status(
        compiled_water_nb::launch_pack_water_coords(
            wslots, n_wi * 8, cell_arg.lo[0], cell_arg.lo[1], cell_arg.lo[2],
            cell_arg.lx, cell_arg.ly, cell_arg.lz, cell_arg.xy, cell_arg.xz, cell_arg.yz,
            wc2w_.data(), reinterpret_cast<const int32_t*>(wc_shift_.data()), water_atoms_.data(),
            d_x, reinterpret_cast<float*>(wxO_.data()), reinterpret_cast<float*>(wxH1_.data()),
            reinterpret_cast<float*>(wxH2_.data()), d_cell_d,
            write_live_bbox ? reinterpret_cast<float*>(wbbmin_live_.data()) : nullptr,
            write_live_bbox ? reinterpret_cast<float*>(wbbmax_live_.data()) : nullptr,
            static_cast<uint32_t>((wslots + 255) / 256), 256u, 0, stream),
        what);
  }

  void launch_pack_solute(const GmdBox& cell_arg, const double* d_cell_d, const double* d_x,
                          bool write_live_bbox, dev::StreamHandle stream, const char* what) {
    const int32_t sslots = n_sall * 8;
    dev::check_status(
        compiled_water_nb::launch_pack_solute_coords(
            sslots, n_si * 8, cell_arg.lo[0], cell_arg.lo[1], cell_arg.lo[2],
            cell_arg.lx, cell_arg.ly, cell_arg.lz, cell_arg.xy, cell_arg.xz, cell_arg.yz,
            sc2a_.data(), reinterpret_cast<const int32_t*>(sc_shift_.data()), sc_q_.data(), d_x,
            reinterpret_cast<float*>(scx4_.data()), d_cell_d,
            write_live_bbox ? reinterpret_cast<float*>(sbbmin_live_.data()) : nullptr,
            write_live_bbox ? reinterpret_cast<float*>(sbbmax_live_.data()) : nullptr,
            static_cast<uint32_t>((sslots + 255) / 256), 256u, 0, stream),
        what);
  }

  static void launch_bbox(int32_t n_clusters, const int32_t* c2item, const dev::Vec4f* x0,
                          dev::Vec4f* bbmin, dev::Vec4f* bbmax, uint32_t* span_out,
                          const dev::Vec4f* x1, const dev::Vec4f* x2,
                          dev::StreamHandle stream, const char* what) {
    dev::check_status(
        compiled_cluster_nb::launch_compute_cluster_bbox(
            n_clusters, c2item, reinterpret_cast<const float*>(x0),
            reinterpret_cast<float*>(bbmin), reinterpret_cast<float*>(bbmax), span_out,
            reinterpret_cast<const float*>(x1), reinterpret_cast<const float*>(x2),
            static_cast<uint32_t>((n_clusters * 8 + 255) / 256), 256u, 0, stream),
        what);
  }

  void launch_sw_count(const GmdBox& cell, int32_t w_ncx, int32_t w_ncy, int32_t w_ncz,
                       float w_ox, float w_oy, float w_oz,
                       float w_inv_hx, float w_inv_hy, float w_inv_hz,
                       float r_list_SW_sq, dev::StreamHandle stream) {
    sw_cnt_.zero_offset_async(static_cast<size_t>(n_si), 1, stream, "nbw.zero_sw_sentinel");
    if (canon_water_pbc) {
      dev::check_status(
          compiled_water_nb::launch_canon_pairs_count_cross(
              n_si, GMD_CELL_ARGS(cell), w_ncx, w_ncy, w_ncz, r_list_SW_sq, nullptr,
              reinterpret_cast<const float*>(sbbmin_.data()),
              reinterpret_cast<const float*>(sbbmax_.data()),
              wcell_start_.data(), wcell_clusters_.data(),
              reinterpret_cast<const float*>(wbbmin_.data()),
              reinterpret_cast<const float*>(wbbmax_.data()),
              sw_cnt_.data(), nullptr, nullptr, static_cast<uint32_t>(n_si), 128u, 0, stream),
          "nbw.canon_sw_count");
    } else {
      dev::check_status(
          compiled_water_nb::launch_sw_pairs_count(
              n_si, w_ox, w_oy, w_oz, w_inv_hx, w_inv_hy, w_inv_hz,
              w_ncx, w_ncy, w_ncz, r_list_SW_sq,
              reinterpret_cast<const float*>(sbbmin_.data()),
              reinterpret_cast<const float*>(sbbmax_.data()),
              wcell_start_.data(), wcell_clusters_.data(),
              reinterpret_cast<const float*>(wbbmin_.data()),
              reinterpret_cast<const float*>(wbbmax_.data()),
              sw_cnt_.data(), nullptr, static_cast<uint32_t>(n_si), 128u, 0, stream),
          "nbw.sw_count");
    }
  }

  void launch_sw_fill(const GmdBox& cell, int32_t w_ncx, int32_t w_ncy, int32_t w_ncz,
                      float w_ox, float w_oy, float w_oz,
                      float w_inv_hx, float w_inv_hy, float w_inv_hz,
                      float r_list_SW_sq, dev::StreamHandle stream) {
    if (canon_water_pbc) {
      dev::check_status(
          compiled_water_nb::launch_canon_pairs_fill_cross(
              n_si, GMD_CELL_ARGS(cell), w_ncx, w_ncy, w_ncz, r_list_SW_sq, nullptr,
              reinterpret_cast<const float*>(sbbmin_.data()),
              reinterpret_cast<const float*>(sbbmax_.data()),
              wcell_start_.data(), wcell_clusters_.data(),
              reinterpret_cast<const float*>(wbbmin_.data()),
              reinterpret_cast<const float*>(wbbmax_.data()),
              sw_row_ptr_.data(), nullptr, sw_col_idx_.data(),
              static_cast<uint32_t>(n_si), 128u, 0, stream),
          "nbw.canon_sw_fill");
    } else {
      dev::check_status(
          compiled_water_nb::launch_sw_pairs_fill(
              n_si, w_ox, w_oy, w_oz, w_inv_hx, w_inv_hy, w_inv_hz,
              w_ncx, w_ncy, w_ncz, r_list_SW_sq,
              reinterpret_cast<const float*>(sbbmin_.data()),
              reinterpret_cast<const float*>(sbbmax_.data()),
              wcell_start_.data(), wcell_clusters_.data(),
              reinterpret_cast<const float*>(wbbmin_.data()),
              reinterpret_cast<const float*>(wbbmax_.data()),
              sw_row_ptr_.data(), sw_col_idx_.data(),
              static_cast<uint32_t>(n_si), 128u, 0, stream),
          "nbw.sw_fill");
    }
  }

  void launch_sp_fill_and_excl(const GmdBox& cell, int32_t s_ncx, int32_t s_ncy, int32_t s_ncz,
                               float r_list_S_sq, float max_excl_r2_cut, const double* d_x,
                               const int32_t* d_excl_row_ptr, const int32_t* d_excl_col_idx,
                               dev::StreamHandle stream) {
    dev::check_status(
        compiled_cluster_nb::launch_cluster_pairs_fill(
            n_si, s_ncx, s_ncy, s_ncz, r_list_S_sq,
            sc_cell_.data(), scell_start_.data(), scell_clusters_.data(),
            reinterpret_cast<const float*>(sbbmin_.data()),
            reinterpret_cast<const float*>(sbbmax_.data()),
            sp_row_ptr_.data(), sp_ci_.data(), sp_col_idx_.data(),
            static_cast<uint32_t>(n_si), 128u, 0, stream),
        "nbw.cluster_sp_fill");
    const int blk_ex = static_cast<int>((static_cast<int64_t>(total_sp) * 8 + 255) / 256);
    dev::check_status(
        compiled_cluster_nb::launch_build_cluster_excl_masks_shift(
            total_sp, GMD_CELL_ARGS(cell), max_excl_r2_cut, sp_ci_.data(), sp_col_idx_.data(),
            reinterpret_cast<const float*>(sbbmin_.data()),
            reinterpret_cast<const float*>(sbbmax_.data()),
            sc2a_.data(), nullptr, d_x, d_excl_row_ptr, d_excl_col_idx, sp_excl_.data(), n_si,
            reinterpret_cast<const int32_t*>(sc_shift_.data()),
            static_cast<uint32_t>(blk_ex), 256u, 0, stream),
        "nbw.excl_sp");
  }

  static void launch_prune_pairs(int32_t n_ci, float r2_prune,
                                 const int32_t* row_ptr, const int32_t* col_idx,
                                 const uint64_t* excl_in,
                                 const dev::Vec4f* bbmin_i, const dev::Vec4f* bbmax_i,
                                 const dev::Vec4f* bbmin_j, const dev::Vec4f* bbmax_j,
                                 int32_t* inner_col, uint64_t* inner_excl, int32_t* inner_end,
                                 int32_t canon_pbc, const GmdBox& cell_arg,
                                 const double* d_cell_h6, dev::StreamHandle stream,
                                 const char* what) {
    auto fn = (excl_in != nullptr) ? &compiled_water_nb::launch_prune_pairs_live_excl
                                   : &compiled_water_nb::launch_prune_pairs_live_noexcl;
    dev::check_status(
        fn(n_ci, r2_prune, row_ptr, col_idx, excl_in,
           reinterpret_cast<const float*>(bbmin_i), reinterpret_cast<const float*>(bbmax_i),
           reinterpret_cast<const float*>(bbmin_j), reinterpret_cast<const float*>(bbmax_j),
           inner_col, inner_excl, inner_end, canon_pbc,
           cell_arg.lx, cell_arg.ly, cell_arg.lz, cell_arg.xy, cell_arg.xz, cell_arg.yz,
           d_cell_h6, static_cast<uint32_t>((n_ci * 32 + 127) / 128), 128u, 0, stream),
        what);
  }

  void wrap_and_hold(const GmdBox& cell, double* d_x, double* d_x_hold, int32_t* d_tag,
                     dev::StreamHandle stream) const {
    if (n_water > 0) {
      dev::check_status(
          compiled_water_nb::launch_wrap_and_hold_waters(
              n_water, GMD_CELL_ARGS(cell), water_atoms_.data(), d_x, d_x_hold, d_tag,
              static_cast<uint32_t>((n_water + 255) / 256), 256u, 0, stream),
          "nbw.wrap_and_hold_waters");
    }
    wrap_and_hold_solute_only(cell, d_x, d_x_hold, d_tag, stream);
  }

  void wrap_and_hold_solute_only(const GmdBox& cell, double* d_x, double* d_x_hold, int32_t* d_tag,
                                 dev::StreamHandle stream) const {
    if (n_solute > 0) {
      dev::check_status(
          compiled_spatial::launch_wrap_and_hold(
              n_solute, GMD_CELL_ARGS(cell), d_x, d_x_hold, d_tag, solute_atoms_.data(),
              static_cast<uint32_t>((n_solute + 255) / 256), 256u, 0, stream),
          "nbw.wrap_and_hold_solute");
    }
  }

  void pack_coords(const GmdBox& cell,
                   const double* d_x,
                   dev::StreamHandle stream,
                   const GmdBox* d_cell = nullptr,
                   bool write_live_bbox = false) {
    const GmdBox cell_arg = (d_cell != nullptr) ? GmdBox{} : cell;
    const double* d_cell_d = (d_cell != nullptr) ? &d_cell->lo[0] : nullptr;
    if (n_wall > 0) {
      launch_pack_water(cell_arg, d_cell_d, d_x, write_live_bbox, stream, "nbw.pack_water_coords");
    }
    if (n_sall > 0) {
      launch_pack_solute(cell_arg, d_cell_d, d_x, write_live_bbox, stream, "nbw.pack_solute_coords");
    }
  }

  void plan_compact_col_z(int32_t n_items, int32_t stride, const int32_t* d_items,
                          const double loc_min[3], const double loc_span[3],
                          double col_w, double z_gap_cut,
                          const double* d_x, dev::StreamHandle stream) {
    const int32_t nx = std::max<int32_t>(1, std::min<int32_t>(255, static_cast<int32_t>(std::round(loc_span[0] / col_w))));
    const int32_t ny = std::max<int32_t>(1, std::min<int32_t>(255, static_cast<int32_t>(std::round(loc_span[1] / col_w))));
    int col_bits = 1;
    while ((1 << col_bits) < nx * ny && col_bits < 16) ++col_bits;
    const int end_bit = std::min(32, 16 + col_bits);
    const uint32_t blk_items = static_cast<uint32_t>((n_items + 255) / 256);
    dev::check_status(
        compiled_cluster_nb::launch_compute_col_z_keys(
            n_items, stride, loc_min[0], loc_min[1], loc_min[2],
            1.0 / loc_span[0], 1.0 / loc_span[1], 1.0 / loc_span[2],
            nx, ny, d_items, d_x, keys_in_.data(), idx_in_.data(), nullptr,
            blk_items, 256u, 0, stream),
        "nbw.compute_col_z_keys");
    dev::radix_sort_pairs_async(tmp_, keys_in_.data(), keys_out_.data(), idx_in_.data(),
                                idx_out_.data(), n_items, 0, end_bit, stream, "nbw.sort_col_z");
    dev::check_status(
        compiled_water_nb::launch_mark_col_z_segments(
            n_items, stride, z_gap_cut, keys_out_.data(), idx_out_.data(), d_items, d_x,
            bkt_cnt_.data(), blk_items, 256u, 0, stream),
        "nbw.mark_col_z_segments");
    int32_t* d_seg_id = reinterpret_cast<int32_t*>(keys_in_.data());
    dev::inclusive_sum_async(tmp_, bkt_cnt_.data(), d_seg_id, n_items, stream, "nbw.scan_seg_id");
    dev::check_status(
        compiled_water_nb::launch_write_seg_bounds(
            n_items, bkt_cnt_.data(), d_seg_id, bkt_a_off_.data(), blk_items, 256u, 0, stream),
        "nbw.write_seg_bounds");
    dev::check_status(
        compiled_ops::launch_counts_to_cluster_counts_from_bounds(
            n_items, bkt_a_off_.data(), bkt_c_cnt_.data(), d_seg_id,
            blk_items, 256u, 0, stream),
        "nbw.counts_to_clusters_bounds");
    bkt_c_cnt_.zero_offset_async(static_cast<size_t>(n_items), 1, stream, "nbw.zero_c_sentinel");
    dev::exclusive_sum_async(tmp_, bkt_c_cnt_.data(), bkt_c_off_.data(), n_items + 1, stream,
                             "nbw.scan_c_off");
  }

  void build_solute_clusters(const GmdBox& cell,
                             const int32_t n_img_S[3],
                             double r_list_S,
                             const double loc_min[3], const double loc_span[3],
                             const double s_aabb_min[3], const double s_span[3],
                             int32_t sgx, int32_t sgy, int32_t sgz,
                             const double* d_x, const double* d_q,
                             const int32_t* d_nb_atom_type,
                             int32_t* h_scalar_i32, dev::StreamHandle stream) {
    n_si = n_sg = n_sall = 0;
    if (n_solute <= 0) return;

    const int32_t sn_gcells = sgx * sgy * sgz;
    plan_compact_col_z(n_solute, 1, solute_atoms_.data(), loc_min, loc_span, 4.2, 4.5, d_x, stream);

    int32_t n_sghost = 0;
    if (n_img_S[0] > 0 || n_img_S[1] > 0 || n_img_S[2] > 0) {
      s_gcnt_.zero_offset_async(static_cast<size_t>(n_solute), 1, stream, "nbw.zero_sg_sentinel");
      dev::check_status(
          compiled_water_nb::launch_subset_ghosts_count(
              n_solute, 1, GMD_CELL_ARGS(cell), n_img_S[0], n_img_S[1], n_img_S[2], r_list_S,
              0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0,
              solute_atoms_.data(), d_x, s_gcnt_.data(), nullptr, nullptr, nullptr, nullptr,
              static_cast<uint32_t>((n_solute + 255) / 256), 256u, 0, stream),
          "nbw.subset_ghosts_count_sol");
      dev::exclusive_sum_async(tmp_, s_gcnt_.data(), s_goff_.data(), n_solute + 1, stream,
                               "nbw.scan_sgoff");
      dev::copy_d2h_async(h_scalar_i32, bkt_c_off_.data() + n_solute, 1, stream, "nbw.d2h_nsi");
      dev::copy_d2h_async(reinterpret_cast<int32_t*>(h_span3_.data()), s_goff_.data() + n_solute,
                          1, stream, "nbw.d2h_nsg");
      dev::sync_stream(stream, "nbw.sync_sol_counts");
      n_si = *h_scalar_i32;
      n_sghost = static_cast<int32_t>(h_span3_[0]);
    } else {
      dev::copy_d2h_async(h_scalar_i32, bkt_c_off_.data() + n_solute, 1, stream, "nbw.d2h_nsi");
      dev::sync_stream(stream, "nbw.sync_nsi");
      n_si = *h_scalar_i32;
    }

    if (n_sghost > 0) {
      ensure_sghost_cap(n_sghost);
      ensure_scell_cap(sn_gcells);
      scell_cnt_.zero_async(static_cast<size_t>(sn_gcells + 1), stream, "nbw.zero_scell");
      dev::check_status(
          compiled_water_nb::launch_subset_ghosts_fill(
              n_solute, 1, GMD_CELL_ARGS(cell), n_img_S[0], n_img_S[1], n_img_S[2], r_list_S,
              s_aabb_min[0], s_aabb_min[1], s_aabb_min[2],
              static_cast<double>(sgx) / s_span[0],
              static_cast<double>(sgy) / s_span[1],
              static_cast<double>(sgz) / s_span[2],
              sgx, sgy, sgz, solute_atoms_.data(), d_x, s_goff_.data(),
              sg_owner_.data(), reinterpret_cast<int32_t*>(sg_shift_.data()), sg_cell_.data(),
              scell_cnt_.data(), static_cast<uint32_t>((n_solute + 255) / 256), 256u, 0, stream),
          "nbw.subset_ghosts_fill_sol");
      dev::check_status(
          compiled_ops::launch_counts_to_cluster_counts_direct(
              sn_gcells, scell_cnt_.data(), bkt_c_cnt_.data(), nullptr,
              static_cast<uint32_t>((sn_gcells + 255) / 256), 256u, 0, stream),
          "nbw.counts_to_clusters_sgcell");
      bkt_c_cnt_.zero_offset_async(static_cast<size_t>(sn_gcells), 1, stream, "nbw.zero_sgc_sentinel");
      dev::exclusive_sum_async(tmp_, bkt_c_cnt_.data(), scell_start_.data(), sn_gcells + 1, stream,
                               "nbw.scan_scell");
      dev::copy_d2h_async(h_scalar_i32, scell_start_.data() + sn_gcells, 1, stream, "nbw.d2h_nsg_c");
      dev::sync_stream(stream, "nbw.sync_nsg_c");
      n_sg = *h_scalar_i32;
    }

    n_sall = n_si + n_sg;
    ensure_scluster_cap(n_sall);
    if (n_sall > 0) {
      dev::check_status(
          compiled_ops::launch_init_cluster_slots_empty(
              n_sall * 8, sc2a_.data(), nullptr, sctype_.data(), sc_q_.data(),
              reinterpret_cast<int32_t*>(sc_shift_.data()),
              static_cast<uint32_t>((n_sall * 8 + 255) / 256), 256u, 0, stream),
          "nbw.init_solute_slots");
    }
    int32_t* d_seg_id = reinterpret_cast<int32_t*>(keys_in_.data());
    dev::check_status(
        compiled_water_nb::launch_scatter_seg_clusters_solute(
            n_solute, solute_atoms_.data(), d_seg_id, idx_out_.data(), bkt_a_off_.data(),
            bkt_c_off_.data(), d_nb_atom_type, d_q, sc2a_.data(),
            reinterpret_cast<int32_t*>(sc_shift_.data()), sctype_.data(), sc_q_.data(),
            static_cast<uint32_t>((n_solute + 255) / 256), 256u, 0, stream),
        "nbw.scatter_seg_solute");
    if (n_sghost > 0) {
      scell_write_.zero_async(static_cast<size_t>(sn_gcells), stream, "nbw.zero_scwrite");
      dev::check_status(
          compiled_water_nb::launch_scatter_ghost_clusters_solute(
              n_sghost, n_si, sg_owner_.data(), reinterpret_cast<const int32_t*>(sg_shift_.data()),
              sg_cell_.data(), scell_write_.data(), scell_start_.data(), d_nb_atom_type, d_q,
              sc2a_.data(), reinterpret_cast<int32_t*>(sc_shift_.data()), sctype_.data(),
              sc_q_.data(), static_cast<uint32_t>((n_sghost + 255) / 256), 256u, 0, stream),
          "nbw.scatter_ghost_solute");
    }
  }

  void rebuild(const GmdBox& cell,
               double nb_rcut,
               double skin,
               const double* d_x,
               const double* d_q,
               const int32_t* d_nb_atom_type,
               const int32_t* d_excl_row_ptr,
               const int32_t* d_excl_col_idx,
               int32_t* h_scalar_i32,
               dev::StreamHandle stream) {
    const double r_list_W = nb_rcut + 2.0 * r_oh + skin;
    const double r_list_SW = nb_rcut + r_oh + skin;
    const double r_list_S = nb_rcut + skin;

    int32_t n_img_W[3], n_img_S[3];
    compute_pbc_images(cell, r_list_W, n_img_W);
    compute_pbc_images(cell, r_list_S, n_img_S);

    double loc_min[3], loc_span[3], w_aabb_min[3], w_span[3], s_aabb_min[3], s_span[3];
    compute_aabb_span(cell, 0.0, loc_min, loc_span);
    compute_aabb_span(cell, r_list_W, w_aabb_min, w_span);
    compute_aabb_span(cell, r_list_S, s_aabb_min, s_span);

    // Compact column-Z gap-split local clustering (~95-98% cluster fill, razor-tight ~6.2 A
    // water cubes / ~4.2 A solute cubes, zero cavity-bridging mega-clusters, zero atomics!).
    int32_t wg_dims[3], sg_dims[3];
    grid_dims_for_span(w_span, 6.5, 40, wg_dims);
    grid_dims_for_span(s_span, 4.3, 48, sg_dims);
    const int32_t wgx = wg_dims[0], wgy = wg_dims[1], wgz = wg_dims[2];
    const int32_t wn_gcells = wgx * wgy * wgz;
    const int32_t sgx = sg_dims[0], sgy = sg_dims[1], sgz = sg_dims[2];
    const int32_t sn_gcells = sgx * sgy * sgz;

    const int32_t max_items = std::max(n_water, n_solute);
    ensure_sort_and_buckets(max_items, std::max(max_items, std::max(wn_gcells, sn_gcells)));

    // --- 1. Local Water Clusters (compact column-Z gap-split, zero ghost clusters yet!) ---
    n_wi = n_wg = n_wall = 0;
    canon_water_pbc = false;
    if (n_water > 0) {
      plan_compact_col_z(n_water, 3, water_atoms_.data(), loc_min, loc_span, 6.2, 5.5, d_x, stream);
      dev::copy_d2h_async(h_scalar_i32, bkt_c_off_.data() + n_water, 1, stream, "nbw.d2h_nwi");
      dev::sync_stream(stream, "nbw.sync_nwi");
      n_wi = n_wall = *h_scalar_i32;
      ensure_wcluster_cap(n_wi);
      if (n_wi > 0) {
        dev::check_status(
            compiled_ops::launch_init_cluster_slots_empty(
                n_wi * 8, wc2w_.data(), nullptr, nullptr, nullptr,
                reinterpret_cast<int32_t*>(wc_shift_.data()),
                static_cast<uint32_t>((n_wi * 8 + 255) / 256), 256u, 0, stream),
            "nbw.init_water_slots");
        int32_t* d_seg_id = reinterpret_cast<int32_t*>(keys_in_.data());
        dev::check_status(
            compiled_water_nb::launch_scatter_seg_clusters_water(
                n_water, nullptr, d_seg_id, idx_out_.data(), bkt_a_off_.data(), bkt_c_off_.data(),
                nullptr, nullptr, wc2w_.data(), reinterpret_cast<int32_t*>(wc_shift_.data()),
                nullptr, nullptr, static_cast<uint32_t>((n_water + 255) / 256), 256u, 0, stream),
            "nbw.scatter_seg_water");
      }
    }

    // --- 2. Local + Ghost Solute Clusters (compact column-Z gap-split!) ---
    build_solute_clusters(cell, n_img_S, r_list_S, loc_min, loc_span, s_aabb_min, s_span,
                          sgx, sgy, sgz, d_x, d_q, d_nb_atom_type, h_scalar_i32, stream);

    // --- 3. Pack coordinates & compute cluster AABBs + spans + solute max_excl_r2 in ONE sync ---
    pack_coords(cell, d_x, stream);
    span3_.zero_async(3, stream, "nbw.zero_span3");
    if (n_wi > 0) {
      launch_bbox(n_wi, wc2w_.data(), wxO_.data(), wbbmin_.data(), wbbmax_.data(),
                  span3_.data() + 0, nullptr, nullptr, stream, "nbw.bbox_wi");
    }
    if (n_sall > 0) {
      launch_bbox(n_sall, sc2a_.data(), scx4_.data(), sbbmin_.data(), sbbmax_.data(),
                  span3_.data() + 1, nullptr, nullptr, stream, "nbw.bbox_sall");
      if (!has_cached_excl_r2 && d_excl_row_ptr != nullptr && d_excl_col_idx != nullptr) {
        dev::check_status(
            compiled_cluster_nb::launch_compute_max_excl_dist2(
                n_solute, GMD_CELL_ARGS(cell), d_x, d_excl_row_ptr, d_excl_col_idx,
                span3_.data() + 2, solute_atoms_.data(), nlocal,
                static_cast<uint32_t>((n_solute + 255) / 256), 256u, 0, stream),
            "nbw.max_excl_r2");
      }
    }
    span3_.download_async(h_span3_.data(), 3, stream, "nbw.d2h_span3");
    dev::sync_stream(stream, "nbw.sync_span3");

    float max_w_span = 0.0f, max_s_span = 0.0f, max_excl_r2 = 0.0f;
    std::memcpy(&max_w_span, h_span3_.data() + 0, sizeof(float));
    std::memcpy(&max_s_span, h_span3_.data() + 1, sizeof(float));
    if (!has_cached_excl_r2 && n_sall > 0) {
      std::memcpy(&max_excl_r2, h_span3_.data() + 2, sizeof(float));
      const float max_excl_pad = std::sqrt(max_excl_r2) + 2.0f;
      cached_excl_r2_cut =
          (d_excl_row_ptr != nullptr && d_excl_col_idx != nullptr)
              ? (max_excl_pad * max_excl_pad)
              : -1.0f;
      has_cached_excl_r2 = true;
    }
    const float max_excl_r2_cut = cached_excl_r2_cut;

    // Decide single-GPU canonical 13-direction periodic mode for water (zero ghost water clusters!):
    // Requires 3D periodic cell with perpendicular height >= 2 * (r_list_W + max_span + 0.1).
    const double w_cell_h_cand =
        std::max(r_list_W + static_cast<double>(std::max(max_w_span, max_s_span)) + 0.1, 1.0);
    bool use_canon_w = (n_wi > 0) && cell.pbc[0] && cell.pbc[1] && cell.pbc[2] &&
                       (n_img_W[0] <= 1 && n_img_W[1] <= 1 && n_img_W[2] <= 1);
    if (const char* env_c = std::getenv("GMD_WATER_CANON_PBC"); env_c && env_c[0] == '0') {
      use_canon_w = false;
    }
    int32_t cw_nc[3] = {1, 1, 1};
    if (use_canon_w) {
      for (int a = 0; a < 3; ++a) {
        cw_nc[a] = static_cast<int32_t>(std::floor(cell.h_perp[a] / w_cell_h_cand));
        if (cw_nc[a] < 2) use_canon_w = false;
      }
    }
    canon_water_pbc = use_canon_w;

    // Fallback for tiny boxes (< ~42 A) or open boundaries: build ghost water clusters as before.
    if (!canon_water_pbc && n_water > 0 && (n_img_W[0] > 0 || n_img_W[1] > 0 || n_img_W[2] > 0)) {
      w_gcnt_.zero_offset_async(static_cast<size_t>(n_water), 1, stream, "nbw.zero_wg_sentinel");
      dev::check_status(
          compiled_water_nb::launch_subset_ghosts_count(
              n_water, 3, GMD_CELL_ARGS(cell), n_img_W[0], n_img_W[1], n_img_W[2], r_list_W,
              0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0,
              water_atoms_.data(), d_x, w_gcnt_.data(), nullptr, nullptr, nullptr, nullptr,
              static_cast<uint32_t>((n_water + 255) / 256), 256u, 0, stream),
          "nbw.subset_ghosts_count_wat");
      dev::exclusive_sum_async(tmp_, w_gcnt_.data(), w_goff_.data(), n_water + 1, stream,
                               "nbw.scan_wgoff");
      dev::copy_d2h_async(h_scalar_i32, w_goff_.data() + n_water, 1, stream, "nbw.d2h_nwg");
      dev::sync_stream(stream, "nbw.sync_nwg");
      const int32_t n_wghost = *h_scalar_i32;
      if (n_wghost > 0) {
        ensure_wghost_cap(n_wghost);
        ensure_wcell_cap(wn_gcells);
        wcell_cnt_.zero_async(static_cast<size_t>(wn_gcells + 1), stream, "nbw.zero_wcell");
        dev::check_status(
            compiled_water_nb::launch_subset_ghosts_fill(
                n_water, 3, GMD_CELL_ARGS(cell), n_img_W[0], n_img_W[1], n_img_W[2], r_list_W,
                w_aabb_min[0], w_aabb_min[1], w_aabb_min[2],
                static_cast<double>(wgx) / w_span[0],
                static_cast<double>(wgy) / w_span[1],
                static_cast<double>(wgz) / w_span[2],
                wgx, wgy, wgz, water_atoms_.data(), d_x, w_goff_.data(),
                wg_owner_.data(), reinterpret_cast<int32_t*>(wg_shift_.data()), wg_cell_.data(),
                wcell_cnt_.data(), static_cast<uint32_t>((n_water + 255) / 256), 256u, 0, stream),
            "nbw.subset_ghosts_fill_wat");
        dev::check_status(
            compiled_ops::launch_counts_to_cluster_counts_direct(
                wn_gcells, wcell_cnt_.data(), bkt_c_cnt_.data(), nullptr,
                static_cast<uint32_t>((wn_gcells + 255) / 256), 256u, 0, stream),
            "nbw.counts_to_clusters_wgcell");
        bkt_c_cnt_.zero_offset_async(static_cast<size_t>(wn_gcells), 1, stream, "nbw.zero_wgc_sentinel");
        dev::exclusive_sum_async(tmp_, bkt_c_cnt_.data(), wcell_start_.data(), wn_gcells + 1,
                                 stream, "nbw.scan_wcell");
        dev::copy_d2h_async(h_scalar_i32, wcell_start_.data() + wn_gcells, 1, stream, "nbw.d2h_nwg_c");
        dev::sync_stream(stream, "nbw.sync_nwg_c");
        n_wg = *h_scalar_i32;
        n_wall = n_wi + n_wg;
        ensure_wcluster_cap(n_wall, n_wi, stream);
        dev::check_status(
            compiled_ops::launch_init_cluster_slots_empty(
                n_wg * 8, wc2w_.data() + n_wi * 8, nullptr, nullptr, nullptr,
                reinterpret_cast<int32_t*>(wc_shift_.data() + n_wi * 8),
                static_cast<uint32_t>((n_wg * 8 + 255) / 256), 256u, 0, stream),
            "nbw.init_wghost_slots");
        wcell_write_.zero_async(static_cast<size_t>(wn_gcells), stream, "nbw.zero_wcwrite");
        dev::check_status(
            compiled_water_nb::launch_scatter_ghost_clusters_water(
                n_wghost, n_wi, wg_owner_.data(), reinterpret_cast<const int32_t*>(wg_shift_.data()),
                wg_cell_.data(), wcell_write_.data(), wcell_start_.data(), nullptr, nullptr,
                wc2w_.data(), reinterpret_cast<int32_t*>(wc_shift_.data()), nullptr, nullptr,
                static_cast<uint32_t>((n_wghost + 255) / 256), 256u, 0, stream),
            "nbw.scatter_ghost_water");
        launch_pack_water(cell, nullptr, d_x, false, stream, "nbw.pack_water_ghost");
        span3_.zero_async(1, stream, "nbw.zero_wspan");
        launch_bbox(n_wall, wc2w_.data(), wxO_.data(), wbbmin_.data(), wbbmax_.data(),
                    span3_.data() + 0, nullptr, nullptr, stream, "nbw.bbox_wall");
        span3_.download_async(h_span3_.data(), 1, stream, "nbw.d2h_wspan");
        dev::sync_stream(stream, "nbw.sync_wspan");
        std::memcpy(&max_w_span, h_span3_.data() + 0, sizeof(float));
      }
    }

    // --- 4. Bin Water Clusters into 3D Grid (shared by W3-W3 AND S-W!) ---
    int32_t w_nc[3] = {1, 1, 1};
    float w_ox = 0.0f, w_oy = 0.0f, w_oz = 0.0f;
    float w_inv_hx = 1.0f, w_inv_hy = 1.0f, w_inv_hz = 1.0f;

    if (canon_water_pbc) {
      w_nc[0] = cw_nc[0];
      w_nc[1] = cw_nc[1];
      w_nc[2] = cw_nc[2];
      ensure_wcell_cap(w_nc[0] * w_nc[1] * w_nc[2]);
      bin_clusters_3d_gpu<true>(n_wi, w_nc[0], w_nc[1], w_nc[2], 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                wbbmin_.data(), wbbmax_.data(), wc_cell_.data(), wcell_cnt_.data(),
                                wcell_start_.data(), wcell_write_.data(), wcell_clusters_.data(),
                                tmp_, stream, cell);
    } else {
      const double w_cell_h =
          std::max(r_list_W + static_cast<double>(std::max(max_w_span, max_s_span)) + 0.05, 1.0);
      grid_dims_for_span(w_span, w_cell_h, 0, w_nc);
      ensure_wcell_cap(w_nc[0] * w_nc[1] * w_nc[2]);
      w_ox = static_cast<float>(w_aabb_min[0] - cell.lo[0]);
      w_oy = static_cast<float>(w_aabb_min[1] - cell.lo[1]);
      w_oz = static_cast<float>(w_aabb_min[2] - cell.lo[2]);
      w_inv_hx = static_cast<float>(static_cast<double>(w_nc[0]) / w_span[0]);
      w_inv_hy = static_cast<float>(static_cast<double>(w_nc[1]) / w_span[1]);
      w_inv_hz = static_cast<float>(static_cast<double>(w_nc[2]) / w_span[2]);
      bin_clusters_3d_gpu(n_wall, w_nc[0], w_nc[1], w_nc[2], w_ox, w_oy, w_oz,
                          w_inv_hx, w_inv_hy, w_inv_hz, wbbmin_.data(), wbbmax_.data(),
                          wc_cell_.data(), wcell_cnt_.data(), wcell_start_.data(),
                          wcell_write_.data(), wcell_clusters_.data(), tmp_, stream);
    }
    const int32_t w_ncx = w_nc[0], w_ncy = w_nc[1], w_ncz = w_nc[2];

    // --- 5. Count W3-W3, S-S, and S-W pairs concurrently across 3 streams, then scan & sync ---
    // Note: Only `aux_nb_stream` uses shared `tmp_` (for solute cell ExclusiveSum) during the
    // parallel count window; W3-W3 and S-W pair-counting kernels do not touch `tmp_`.
    const float r_list_W_sq = static_cast<float>((r_list_W + 1e-3) * (r_list_W + 1e-3));
    const float r_list_SW_sq = static_cast<float>((r_list_SW + 1e-3) * (r_list_SW + 1e-3));
    const float r_list_S_sq = static_cast<float>((r_list_S + 1e-3) * (r_list_S + 1e-3));

    int32_t s_nc[3] = {1, 1, 1};
    const bool overlap_rb = (n_wi > 0 && n_si > 0 && aux_nb_stream != nullptr && aux_sw_stream != nullptr);
    dev::StreamHandle ss_rb_stream = overlap_rb ? aux_nb_stream : stream;
    dev::StreamHandle sw_rb_stream = overlap_rb ? aux_sw_stream : stream;
    if (n_si > 0) {
      const double s_cell_h = std::max(r_list_S + static_cast<double>(max_s_span) + 0.05, 1.0);
      grid_dims_for_span(s_span, s_cell_h, 0, s_nc);
      ensure_scell_cap(s_nc[0] * s_nc[1] * s_nc[2]);
    }
    if (overlap_rb) {
      dev::record_event(ev_aux_start, stream, "nbw.rb_start");
      dev::stream_wait_event(ss_rb_stream, ev_aux_start, "nbw.rb_wait_ss");
      dev::stream_wait_event(sw_rb_stream, ev_aux_start, "nbw.rb_wait_sw");
    }

    if (n_wi > 0) {
      wp_cnt_.zero_offset_async(static_cast<size_t>(n_wi), 1, stream, "nbw.zero_wp_sentinel");
      if (canon_water_pbc) {
        dev::check_status(
            compiled_water_nb::launch_canon_pairs_count_self(
                n_wi, GMD_CELL_ARGS(cell), w_ncx, w_ncy, w_ncz, r_list_W_sq, wc_cell_.data(),
                reinterpret_cast<const float*>(wbbmin_.data()),
                reinterpret_cast<const float*>(wbbmax_.data()),
                wcell_start_.data(), wcell_clusters_.data(),
                reinterpret_cast<const float*>(wbbmin_.data()),
                reinterpret_cast<const float*>(wbbmax_.data()),
                wp_cnt_.data(), nullptr, nullptr, static_cast<uint32_t>(n_wi), 128u, 0, stream),
            "nbw.canon_wp_count");
      } else {
        dev::check_status(
            compiled_cluster_nb::launch_cluster_pairs_count(
                n_wi, w_ncx, w_ncy, w_ncz, r_list_W_sq,
                wc_cell_.data(), wcell_start_.data(), wcell_clusters_.data(),
                reinterpret_cast<const float*>(wbbmin_.data()),
                reinterpret_cast<const float*>(wbbmax_.data()),
                wp_cnt_.data(), nullptr, nullptr, static_cast<uint32_t>(n_wi), 128u, 0, stream),
            "nbw.cluster_wp_count");
      }
    }

    if (n_si > 0) {
      const float s_ox = static_cast<float>(s_aabb_min[0] - cell.lo[0]);
      const float s_oy = static_cast<float>(s_aabb_min[1] - cell.lo[1]);
      const float s_oz = static_cast<float>(s_aabb_min[2] - cell.lo[2]);
      const float s_inv_hx = static_cast<float>(static_cast<double>(s_nc[0]) / s_span[0]);
      const float s_inv_hy = static_cast<float>(static_cast<double>(s_nc[1]) / s_span[1]);
      const float s_inv_hz = static_cast<float>(static_cast<double>(s_nc[2]) / s_span[2]);

      bin_clusters_3d_gpu(n_sall, s_nc[0], s_nc[1], s_nc[2], s_ox, s_oy, s_oz,
                          s_inv_hx, s_inv_hy, s_inv_hz, sbbmin_.data(), sbbmax_.data(),
                          sc_cell_.data(), scell_cnt_.data(), scell_start_.data(),
                          scell_write_.data(), scell_clusters_.data(), tmp_, ss_rb_stream);

      sp_cnt_.zero_offset_async(static_cast<size_t>(n_si), 1, ss_rb_stream, "nbw.zero_sp_sentinel");
      dev::check_status(
          compiled_cluster_nb::launch_cluster_pairs_count(
              n_si, s_nc[0], s_nc[1], s_nc[2], r_list_S_sq,
              sc_cell_.data(), scell_start_.data(), scell_clusters_.data(),
              reinterpret_cast<const float*>(sbbmin_.data()),
              reinterpret_cast<const float*>(sbbmax_.data()),
              sp_cnt_.data(), nullptr, nullptr, static_cast<uint32_t>(n_si), 128u, 0, ss_rb_stream),
          "nbw.cluster_sp_count");

      launch_sw_count(cell, w_ncx, w_ncy, w_ncz, w_ox, w_oy, w_oz,
                      w_inv_hx, w_inv_hy, w_inv_hz, r_list_SW_sq, sw_rb_stream);
    }

    if (overlap_rb) {
      dev::record_event(ev_aux_done, ss_rb_stream, "nbw.rb_ss_done");
      dev::record_event(ev_sw_done, sw_rb_stream, "nbw.rb_sw_done");
      dev::stream_wait_event(stream, ev_aux_done, "nbw.rb_join_ss");
      dev::stream_wait_event(stream, ev_sw_done, "nbw.rb_join_sw");
    }

    if (n_wi > 0) dev::exclusive_sum_async(tmp_, wp_cnt_.data(), wp_row_ptr_.data(), n_wi + 1, stream, "nbw.scan_wp");
    if (n_si > 0) {
      dev::exclusive_sum_async(tmp_, sp_cnt_.data(), sp_row_ptr_.data(), n_si + 1, stream, "nbw.scan_sp");
      dev::exclusive_sum_async(tmp_, sw_cnt_.data(), sw_row_ptr_.data(), n_si + 1, stream, "nbw.scan_sw");
    }

    h_span3_[0] = h_span3_[1] = h_span3_[2] = 0;
    if (n_wi > 0) {
      dev::copy_d2h_async(reinterpret_cast<int32_t*>(h_span3_.data() + 0), wp_row_ptr_.data() + n_wi, 1, stream, "nbw.d2h_wp");
    }
    if (n_si > 0) {
      dev::copy_d2h_async(reinterpret_cast<int32_t*>(h_span3_.data() + 1), sp_row_ptr_.data() + n_si, 1, stream, "nbw.d2h_sp");
      dev::copy_d2h_async(reinterpret_cast<int32_t*>(h_span3_.data() + 2), sw_row_ptr_.data() + n_si, 1, stream, "nbw.d2h_sw");
    }
    dev::sync_stream(stream, "nbw.sync_counts");
    total_wp = static_cast<int32_t>(h_span3_[0]);
    total_sp = static_cast<int32_t>(h_span3_[1]);
    total_sw = static_cast<int32_t>(h_span3_[2]);

    // --- 6. Fill W3-W3, S-S (+ exclusions), and S-W pair lists 3-way concurrently ---
    if (total_wp > 0) ensure_wp_cap(total_wp);
    if (total_sp > 0) ensure_sp_cap(total_sp);
    if (total_sw > 0) ensure_sw_cap(total_sw);

    const bool overlap_fill =
        (total_wp > 0 && (total_sp > 0 || total_sw > 0) &&
         aux_nb_stream != nullptr && aux_sw_stream != nullptr);
    dev::StreamHandle ss_fill_stream = overlap_fill ? aux_nb_stream : stream;
    dev::StreamHandle sw_fill_stream = overlap_fill ? aux_sw_stream : stream;
    if (overlap_fill) {
      dev::record_event(ev_aux_start, stream, "nbw.fill_start");
      if (total_sp > 0) dev::stream_wait_event(ss_fill_stream, ev_aux_start, "nbw.fill_wait_ss");
      if (total_sw > 0) dev::stream_wait_event(sw_fill_stream, ev_aux_start, "nbw.fill_wait_sw");
    }

    if (total_wp > 0) {
      if (canon_water_pbc) {
        dev::check_status(
            compiled_water_nb::launch_canon_pairs_fill_self(
                n_wi, GMD_CELL_ARGS(cell), w_ncx, w_ncy, w_ncz, r_list_W_sq, wc_cell_.data(),
                reinterpret_cast<const float*>(wbbmin_.data()),
                reinterpret_cast<const float*>(wbbmax_.data()),
                wcell_start_.data(), wcell_clusters_.data(),
                reinterpret_cast<const float*>(wbbmin_.data()),
                reinterpret_cast<const float*>(wbbmax_.data()),
                wp_row_ptr_.data(), wp_ci_.data(), wp_col_idx_.data(),
                static_cast<uint32_t>(n_wi), 128u, 0, stream),
            "nbw.canon_wp_fill");
      } else {
        dev::check_status(
            compiled_cluster_nb::launch_cluster_pairs_fill(
                n_wi, w_ncx, w_ncy, w_ncz, r_list_W_sq,
                wc_cell_.data(), wcell_start_.data(), wcell_clusters_.data(),
                reinterpret_cast<const float*>(wbbmin_.data()),
                reinterpret_cast<const float*>(wbbmax_.data()),
                wp_row_ptr_.data(), wp_ci_.data(), wp_col_idx_.data(),
                static_cast<uint32_t>(n_wi), 128u, 0, stream),
            "nbw.cluster_wp_fill");
      }
    }
    if (total_sp > 0) {
      launch_sp_fill_and_excl(cell, s_nc[0], s_nc[1], s_nc[2], r_list_S_sq, max_excl_r2_cut,
                              d_x, d_excl_row_ptr, d_excl_col_idx, ss_fill_stream);
    }
    if (total_sw > 0) {
      launch_sw_fill(cell, w_ncx, w_ncy, w_ncz, w_ox, w_oy, w_oz,
                     w_inv_hx, w_inv_hy, w_inv_hz, r_list_SW_sq, sw_fill_stream);
    }
    if (overlap_fill) {
      if (total_sp > 0) {
        dev::record_event(ev_aux_done, ss_fill_stream, "nbw.fill_ss_done");
        dev::stream_wait_event(stream, ev_aux_done, "nbw.fill_join_ss");
      }
      if (total_sw > 0) {
        dev::record_event(ev_sw_done, sw_fill_stream, "nbw.fill_sw_done");
        dev::stream_wait_event(stream, ev_sw_done, "nbw.fill_join_sw");
      }
    }

    // Cache water 3D grid geometry for Split-Horizon solute-only incremental rebuilds!
    has_water_grid = (n_wall > 0);
    cached_w_cell = cell;
    cached_nb_rcut = nb_rcut;
    cached_skin = skin;
    cached_w_ox = w_ox;
    cached_w_oy = w_oy;
    cached_w_oz = w_oz;
    cached_w_inv_hx = w_inv_hx;
    cached_w_inv_hy = w_inv_hy;
    cached_w_inv_hz = w_inv_hz;
    cached_w_ncx = w_ncx;
    cached_w_ncy = w_ncy;
    cached_w_ncz = w_ncz;
    cached_w_cell_span = std::max(max_w_span, max_s_span);
    cached_max_w_span = max_w_span;
    const double* ref_extent = canon_water_pbc ? cell.h_perp : w_span;
    cached_w_cell_min_h = std::min({
        ref_extent[0] / static_cast<double>(std::max(w_ncx, 1)),
        ref_extent[1] / static_cast<double>(std::max(w_ncy, 1)),
        ref_extent[2] / static_cast<double>(std::max(w_ncz, 1)),
    });
  }

  // Split-Horizon Solute-Only Incremental Rebuild:
  // Triggered when ONLY solute atoms (typically light protein H) exceed half_skin while
  // all water O remain within half_skin of their frozen water bboxes (wbbmin_/wbbmax_).
  // Mathematical invariant: ||x_s(t) - x_s(t_sol)|| <= half_skin AND
  // ||x_w(t) - x_w(t_w)|| <= half_skin => ||dr_sw(t) - dr_sw(t_sol,t_w)|| <= skin!
  // Skips 100% of water ghosting, water clustering, water 3D grid, and W3-W3 pairlist!
  // Returns false if a safety condition requires falling back to a full rebuild.
  bool rebuild_solute_only(const GmdBox& cell,
                           double nb_rcut,
                           double skin,
                           const double* d_x,
                           const double* d_q,
                           const int32_t* d_nb_atom_type,
                           const int32_t* d_excl_row_ptr,
                           const int32_t* d_excl_col_idx,
                           int32_t* h_scalar_i32,
                           dev::StreamHandle stream) {
    if (!has_water_grid || n_solute <= 0 || nb_rcut != cached_nb_rcut || skin != cached_skin) {
      return false;
    }
    const double r_list_SW = nb_rcut + r_oh + skin;
    const double r_list_S = nb_rcut + skin;

    int32_t n_img_S[3], sg_dims[3];
    compute_pbc_images(cell, r_list_S, n_img_S);
    double loc_min[3], loc_span[3], s_aabb_min[3], s_span[3];
    compute_aabb_span(cell, 0.0, loc_min, loc_span);
    compute_aabb_span(cell, r_list_S, s_aabb_min, s_span);
    grid_dims_for_span(s_span, 4.3, 48, sg_dims);
    const int32_t sn_gcells = sg_dims[0] * sg_dims[1] * sg_dims[2];
    ensure_sort_and_buckets(n_solute, std::max(n_solute, sn_gcells));

    // 1. Rebuild local + ghost solute clusters only (compact column-Z gap-split).
    build_solute_clusters(cell, n_img_S, r_list_S, loc_min, loc_span, s_aabb_min, s_span,
                          sg_dims[0], sg_dims[1], sg_dims[2], d_x, d_q, d_nb_atom_type,
                          h_scalar_i32, stream);

    // 2. Pack solute coords (and refresh current water coords for ago==0 evaluation,
    //    WITHOUT modifying frozen water bboxes wbbmin_/wbbmax_!).
    pack_coords(cell, d_x, stream);
    span3_.zero_async(3, stream, "nbw.sol_zero_span3");
    if (n_sall > 0) {
      launch_bbox(n_sall, sc2a_.data(), scx4_.data(), sbbmin_.data(), sbbmax_.data(),
                  span3_.data() + 1, nullptr, nullptr, stream, "nbw.sol_bbox_sall");
    }
    span3_.download_async(h_span3_.data(), 3, stream, "nbw.sol_d2h_span3");
    dev::sync_stream(stream, "nbw.sol_sync_span3");
    float max_s_span = 0.0f;
    std::memcpy(&max_s_span, h_span3_.data() + 1, sizeof(float));
    const double need_sw_cell_h =
        r_list_SW + static_cast<double>(std::max(cached_max_w_span, max_s_span)) + 0.05;
    if (need_sw_cell_h > cached_w_cell_min_h) {
      return false;  // Solute span grew past cached water grid cell width -> full rebuild.
    }

    // 3. Rebuild ONLY S-S and S-W pairlists against cached water 3D grid!
    const float r_list_SW_sq = static_cast<float>((r_list_SW + 1e-3) * (r_list_SW + 1e-3));
    const float r_list_S_sq = static_cast<float>((r_list_S + 1e-3) * (r_list_S + 1e-3));
    int32_t s_nc[3] = {1, 1, 1};
    if (n_si > 0) {
      const double s_cell_h = std::max(r_list_S + static_cast<double>(max_s_span) + 0.05, 1.0);
      grid_dims_for_span(s_span, s_cell_h, 0, s_nc);
      ensure_scell_cap(s_nc[0] * s_nc[1] * s_nc[2]);

      const float s_ox = static_cast<float>(s_aabb_min[0] - cell.lo[0]);
      const float s_oy = static_cast<float>(s_aabb_min[1] - cell.lo[1]);
      const float s_oz = static_cast<float>(s_aabb_min[2] - cell.lo[2]);
      const float s_inv_hx = static_cast<float>(static_cast<double>(s_nc[0]) / s_span[0]);
      const float s_inv_hy = static_cast<float>(static_cast<double>(s_nc[1]) / s_span[1]);
      const float s_inv_hz = static_cast<float>(static_cast<double>(s_nc[2]) / s_span[2]);

      // Overlap S-W pair counting (aux_sw_stream) with solute cell grid + S-S counting (stream).
      const bool overlap_sol_rb = (aux_sw_stream != nullptr);
      dev::StreamHandle sw_sol_stream = overlap_sol_rb ? aux_sw_stream : stream;
      if (overlap_sol_rb) {
        dev::record_event(ev_aux_start, stream, "nbw.sol_rb_start");
        dev::stream_wait_event(sw_sol_stream, ev_aux_start, "nbw.sol_rb_wait");
      }

      launch_sw_count(cell, cached_w_ncx, cached_w_ncy, cached_w_ncz,
                      cached_w_ox, cached_w_oy, cached_w_oz,
                      cached_w_inv_hx, cached_w_inv_hy, cached_w_inv_hz,
                      r_list_SW_sq, sw_sol_stream);

      bin_clusters_3d_gpu(n_sall, s_nc[0], s_nc[1], s_nc[2], s_ox, s_oy, s_oz,
                          s_inv_hx, s_inv_hy, s_inv_hz, sbbmin_.data(), sbbmax_.data(),
                          sc_cell_.data(), scell_cnt_.data(), scell_start_.data(),
                          scell_write_.data(), scell_clusters_.data(), tmp_, stream);

      sp_cnt_.zero_offset_async(static_cast<size_t>(n_si), 1, stream, "nbw.sol_zero_sp");
      dev::check_status(
          compiled_cluster_nb::launch_cluster_pairs_count(
              n_si, s_nc[0], s_nc[1], s_nc[2], r_list_S_sq,
              sc_cell_.data(), scell_start_.data(), scell_clusters_.data(),
              reinterpret_cast<const float*>(sbbmin_.data()),
              reinterpret_cast<const float*>(sbbmax_.data()),
              sp_cnt_.data(), nullptr, nullptr, static_cast<uint32_t>(n_si), 128u, 0, stream),
          "nbw.sol_cluster_sp_count");
      dev::exclusive_sum_async(tmp_, sp_cnt_.data(), sp_row_ptr_.data(), n_si + 1, stream,
                               "nbw.sol_scan_sp");

      if (overlap_sol_rb) {
        dev::record_event(ev_sw_done, sw_sol_stream, "nbw.sol_sw_done");
        dev::stream_wait_event(stream, ev_sw_done, "nbw.sol_join_sw");
      }
      dev::exclusive_sum_async(tmp_, sw_cnt_.data(), sw_row_ptr_.data(), n_si + 1, stream,
                               "nbw.sol_scan_sw");
    }

    h_span3_[1] = h_span3_[2] = 0;
    if (n_si > 0) {
      dev::copy_d2h_async(reinterpret_cast<int32_t*>(h_span3_.data() + 1), sp_row_ptr_.data() + n_si, 1, stream, "nbw.sol_d2h_sp");
      dev::copy_d2h_async(reinterpret_cast<int32_t*>(h_span3_.data() + 2), sw_row_ptr_.data() + n_si, 1, stream, "nbw.sol_d2h_sw");
    }
    dev::sync_stream(stream, "nbw.sol_sync_counts");
    total_sp = static_cast<int32_t>(h_span3_[1]);
    total_sw = static_cast<int32_t>(h_span3_[2]);

    if (total_sp > 0) ensure_sp_cap(total_sp);
    if (total_sw > 0) ensure_sw_cap(total_sw);
    const bool overlap_sol_fill = (total_sp > 0 && total_sw > 0 && aux_sw_stream != nullptr);
    dev::StreamHandle sw_sfill_stream = overlap_sol_fill ? aux_sw_stream : stream;
    if (overlap_sol_fill) {
      dev::record_event(ev_aux_start, stream, "nbw.sol_fill_start");
      dev::stream_wait_event(sw_sfill_stream, ev_aux_start, "nbw.sol_fill_wait");
    }
    if (total_sp > 0) {
      launch_sp_fill_and_excl(cell, s_nc[0], s_nc[1], s_nc[2], r_list_S_sq, cached_excl_r2_cut,
                              d_x, d_excl_row_ptr, d_excl_col_idx, stream);
    }
    if (total_sw > 0) {
      launch_sw_fill(cell, cached_w_ncx, cached_w_ncy, cached_w_ncz,
                     cached_w_ox, cached_w_oy, cached_w_oz,
                     cached_w_inv_hx, cached_w_inv_hy, cached_w_inv_hz,
                     r_list_SW_sq, sw_sfill_stream);
    }
    if (overlap_sol_fill) {
      dev::record_event(ev_sw_done, sw_sfill_stream, "nbw.sol_fill_done");
      dev::stream_wait_event(stream, ev_sw_done, "nbw.sol_fill_join");
    }
    return true;
  }

  void evaluate(GpuClusterNbState& cluster_nb,
                int32_t coul_method,
                int32_t disp_lrc,
                double rcut_d,
                double alpha_d,
                const GmdBox& cell,
                const double* d_x,
                double* d_f,
                double* d_pe_ptr,
                double* d_vir_ptr,
                int32_t ago,
                dev::StreamHandle stream,
                bool defer_add_f32 = false,
                const GmdBox* d_cell = nullptr,
                bool skip_memset_f32 = false) {
    cluster_nb.ensure_ewald_g_tab(alpha_d, rcut_d, stream);

    const float rcut = static_cast<float>(rcut_d);
    const float alpha = static_cast<float>(alpha_d);
    const float r_cull_OO = static_cast<float>(rcut_d + 2.0 * r_oh + 0.05);
    const float r2_cull_OO = r_cull_OO * r_cull_OO;
    const float r_cull_SW = static_cast<float>(rcut_d + r_oh + 0.05);
    const float r2_cull_SW = r_cull_SW * r_cull_SW;

    double A_rc_d = 0.0, B_rc_d = 0.0;
    compute_dsf_shift_coeffs(coul_method, alpha_d, rcut_d, A_rc_d, B_rc_d);
    const float A_rc = static_cast<float>(A_rc_d);
    const float B_rc = static_cast<float>(B_rc_d);

    const int ev_mode = (d_pe_ptr != nullptr) ? 2 : ((d_vir_ptr != nullptr) ? 1 : 0);
    if (!skip_memset_f32) {
      dev::zero_async(cluster_nb.d_f_f32, static_cast<size_t>(nlocal) * 3, stream, "nbw.zero_f32");
    }

    // Overlap W3-W3 (stream), S-S (aux_nb_stream), and S-W (aux_sw_stream) 3-way concurrently,
    // overlap pack_water_coords + live all-atom water AABB (stream) with pack_solute_coords +
    // live solute AABB (aux_nb_stream), and prune all three outer pairlists in-place to `rcut`!
    static const bool enable_live_prune = []() {
      const char* v = std::getenv("GMD_LIVE_PRUNE");
      return !(v && v[0] == '0');
    }();
    const bool use_live_prune = enable_live_prune &&
                                ((n_wi > 0 && total_wp > 0) || (n_si > 0 && (total_sp > 0 || total_sw > 0)));
    const float r_prune = static_cast<float>(rcut_d) + 2e-3f;
    const float r2_prune = r_prune * r_prune;
    const GmdBox cell_arg_eval = (d_cell != nullptr) ? GmdBox{} : cell;

    const bool use_aux_ss = (n_wi > 0 && total_wp > 0 && n_si > 0 && total_sp > 0 &&
                             aux_nb_stream != nullptr);
    const bool use_aux_sw = (n_si > 0 && total_sw > 0 && aux_sw_stream != nullptr &&
                             ((n_wi > 0 && total_wp > 0) || total_sp > 0));
    dev::StreamHandle ss_stream = use_aux_ss ? aux_nb_stream : stream;
    dev::StreamHandle sw_stream = use_aux_sw ? aux_sw_stream : ss_stream;
    const bool split_pack = (ago > 0 && ss_stream != stream && n_wall > 0 && n_sall > 0 &&
                             ev_wpack_done != nullptr && ev_spack_done != nullptr);
    const double* d_cell_d_eval = (d_cell != nullptr) ? &d_cell->lo[0] : nullptr;
    const double* d_cell_h6_eval = (d_cell != nullptr) ? &d_cell->lx : nullptr;
    if (split_pack) {
      dev::record_event(ev_aux_start, stream, "ev_aux_start record");
      dev::stream_wait_event(ss_stream, ev_aux_start, "ev_aux_start wait ss");
      launch_pack_water(cell_arg_eval, d_cell_d_eval, d_x, use_live_prune, stream, "nbw.split_pack_water");
      launch_pack_solute(cell_arg_eval, d_cell_d_eval, d_x, use_live_prune, ss_stream, "nbw.split_pack_solute");
      if (n_si > 0 && total_sw > 0) {
        dev::record_event(ev_wpack_done, stream, "ev_wpack_done record");
        if (sw_stream != ss_stream) {
          dev::record_event(ev_spack_done, ss_stream, "ev_spack_done record");
          dev::stream_wait_event(sw_stream, ev_wpack_done, "ev_wpack_done wait sw");
          dev::stream_wait_event(sw_stream, ev_spack_done, "ev_spack_done wait sw");
        } else {
          dev::stream_wait_event(ss_stream, ev_wpack_done, "ev_wpack_done wait ss");
        }
      }
    } else {
      if (ago > 0) {
        pack_coords(cell, d_x, stream, d_cell, use_live_prune);
      } else if (use_live_prune) {
        if (n_wall > 0) {
          launch_bbox(n_wall, wc2w_.data(), wxO_.data(), wbbmin_live_.data(), wbbmax_live_.data(),
                      nullptr, wxH1_.data(), wxH2_.data(), stream, "nbw.live_bbox_water");
        }
        if (n_sall > 0) {
          launch_bbox(n_sall, sc2a_.data(), scx4_.data(), sbbmin_live_.data(), sbbmax_live_.data(),
                      nullptr, nullptr, nullptr, stream, "nbw.live_bbox_solute");
        }
      }
      if (ss_stream != stream || sw_stream != stream) {
        dev::record_event(ev_aux_start, stream, "ev_aux_start record");
        if (ss_stream != stream) dev::stream_wait_event(ss_stream, ev_aux_start, "ev_aux_start wait ss");
        if (sw_stream != stream && sw_stream != ss_stream) {
          dev::stream_wait_event(sw_stream, ev_aux_start, "ev_aux_start wait sw");
        }
      }
    }

    const int32_t* wp_col_use = wp_col_idx_.data();
    const int32_t* wp_end_use = nullptr;
    const int32_t* sp_col_use = sp_col_idx_.data();
    const uint64_t* sp_excl_use = sp_excl_.data();
    const int32_t* sp_end_use = nullptr;
    const int32_t* sw_col_use = sw_col_idx_.data();
    const int32_t* sw_end_use = nullptr;
    if (use_live_prune) {
      if (n_wi > 0 && total_wp > 0) {
        launch_prune_pairs(n_wi, r2_prune, wp_row_ptr_.data(), wp_col_idx_.data(), nullptr,
                           wbbmin_live_.data(), wbbmax_live_.data(),
                           wbbmin_live_.data(), wbbmax_live_.data(),
                           wp_inner_col_idx_.data(), nullptr, wp_inner_end_.data(),
                           canon_water_pbc ? 1 : 0, cell_arg_eval, d_cell_h6_eval, stream,
                           "nbw.prune_wp");
        wp_col_use = wp_inner_col_idx_.data();
        wp_end_use = wp_inner_end_.data();
      }
      if (n_si > 0 && total_sp > 0) {
        launch_prune_pairs(n_si, r2_prune, sp_row_ptr_.data(), sp_col_idx_.data(), sp_excl_.data(),
                           sbbmin_live_.data(), sbbmax_live_.data(),
                           sbbmin_live_.data(), sbbmax_live_.data(),
                           sp_inner_col_idx_.data(), sp_inner_excl_.data(), sp_inner_end_.data(),
                           0, cell_arg_eval, nullptr, ss_stream, "nbw.prune_sp");
        sp_col_use = sp_inner_col_idx_.data();
        sp_excl_use = sp_inner_excl_.data();
        sp_end_use = sp_inner_end_.data();
      }
      if (n_si > 0 && total_sw > 0) {
        launch_prune_pairs(n_si, r2_prune, sw_row_ptr_.data(), sw_col_idx_.data(), nullptr,
                           sbbmin_live_.data(), sbbmax_live_.data(),
                           wbbmin_live_.data(), wbbmax_live_.data(),
                           sw_inner_col_idx_.data(), nullptr, sw_inner_end_.data(),
                           canon_water_pbc ? 1 : 0, cell_arg_eval, d_cell_h6_eval, sw_stream,
                           "nbw.prune_sw");
        sw_col_use = sw_inner_col_idx_.data();
        sw_end_use = sw_inner_end_.data();
      }
    }

    auto read_ksplit_env = [](const char* name) -> int {
      const char* v = std::getenv(name);
      if (!v || !v[0]) return 0;
      const int k = std::atoi(v);
      return (k == 1 || k == 2 || k == 4 || k == 8) ? k : 0;
    };
    const int env_sk_w = read_ksplit_env("GMD_WATER_KSPLIT");
    const int env_sk_s = read_ksplit_env("GMD_SOLUTE_KSPLIT");
    const int env_sk_sw = read_ksplit_env("GMD_SW_KSPLIT");

    const int i_coul = (coul_method == 1) ? 1 : 0;
    const int i_lrc = disp_lrc ? 1 : 0;
    const double* cell_h6 = (d_cell != nullptr) ? nullptr : &cell.lx;
    const double* cell_hinv6 = (d_cell != nullptr) ? nullptr : &cell.inv_lx;
    const double* d_cell_h12 = (d_cell != nullptr) ? &d_cell->lx : nullptr;

    if (n_wi > 0 && total_wp > 0) {
      int sk_w = (n_solute == 0)
                     ? ((n_wi <= 4500) ? 8 : ((n_wi <= 9000) ? 4 : 2))
                     : ((n_wi <= 2400) ? 8 : ((n_wi <= 5000) ? 4 : ((n_wi <= 9000) ? 2 : 1)));
      if (env_sk_w > 0) sk_w = env_sk_w;
      using Launch3x3Fn = decltype(&compiled_pairs::launch_nb_3x3_dsf_sf);
      static constexpr Launch3x3Fn kLaunch3x3[2][2] = {
          {&compiled_pairs::launch_nb_3x3_dsf_sf, &compiled_pairs::launch_nb_3x3_dsf_lrc},
          {&compiled_pairs::launch_nb_3x3_pme_sf, &compiled_pairs::launch_nb_3x3_pme_lrc},
      };
      check_cuda(
          kLaunch3x3[i_coul][i_lrc](
              n_wi, lj_OO, qq_OO, qq_OH, qq_HH, cluster_nb.ewald_rat44,
              rcut, r2_cull_OO, rcut, alpha, A_rc, B_rc,
              wp_row_ptr_.data(), wp_col_use, wc2w_.data(), water_atoms_.data(),
              wxO_.data(), wxH1_.data(), wxH2_.data(), cluster_nb.d_f_f32, d_pe_ptr, d_vir_ptr,
              canon_water_pbc, cell_h6, cell_hinv6, d_cell_h12, wp_end_use,
              ev_mode, sk_w, stream),
          "launch_nb_3x3");
    }
    if (n_si > 0 && total_sp > 0) {
      int sk_s = (n_si <= 900) ? 8 : ((n_si <= 3600) ? 4 : ((n_si <= 7200) ? 2 : 1));
      if (env_sk_s > 0) sk_s = env_sk_s;
      if ((defer_add_f32 || ss_stream != stream) && sk_s < 2) sk_s = 2;
      check_cuda(
          launch_nb_1x1_dispatch(
              0, coul_method, disp_lrc, n_si, cluster_nb.n_lj_types, cluster_nb.lj_tab_f.data(),
              cluster_nb.ewald_rat44, rcut, static_cast<float>(kCoulombEvAng), rcut, alpha, A_rc,
              B_rc, sp_row_ptr_.data(), sp_col_use, sp_excl_use, sc2a_.data(), scx4_.data(),
              sctype_.data(), cluster_nb.d_f_f32, d_f, d_pe_ptr, d_vir_ptr, sp_end_use, ev_mode,
              sk_s, ss_stream),
          "launch_nb_1x1_ss");
    }
    if (n_si > 0 && total_sw > 0) {
      int sk_sw = (n_si <= 900) ? 8 : ((n_si <= 3600) ? 4 : ((n_si <= 7200) ? 2 : 1));
      if (env_sk_sw > 0) sk_sw = env_sk_sw;
      using Launch1x3Fn = decltype(&compiled_pairs::launch_nb_1x3_dsf_sf);
      static constexpr Launch1x3Fn kLaunch1x3[2][2] = {
          {&compiled_pairs::launch_nb_1x3_dsf_sf, &compiled_pairs::launch_nb_1x3_dsf_lrc},
          {&compiled_pairs::launch_nb_1x3_pme_sf, &compiled_pairs::launch_nb_1x3_pme_lrc},
      };
      check_cuda(
          kLaunch1x3[i_coul][i_lrc](
              n_si, cluster_nb.n_lj_types, water_o_type, q_O_f, q_H_f,
              static_cast<float>(kCoulombEvAng), cluster_nb.lj_tab_f.data(), cluster_nb.ewald_rat44,
              rcut, r2_cull_SW, rcut, alpha, A_rc, B_rc,
              sw_row_ptr_.data(), sw_col_use, sc2a_.data(), scx4_.data(), sctype_.data(),
              wc2w_.data(), water_atoms_.data(), wxO_.data(), wxH1_.data(), wxH2_.data(),
              cluster_nb.d_f_f32, d_pe_ptr, d_vir_ptr,
              canon_water_pbc, cell_h6, cell_hinv6, d_cell_h12, sw_end_use,
              ev_mode, sk_sw, sw_stream),
          "launch_nb_1x3");
    }

    if (ss_stream != stream) {
      dev::record_event(ev_aux_done, ss_stream, "ev_aux_done record");
      dev::stream_wait_event(stream, ev_aux_done, "ev_aux_done wait");
    }
    if (sw_stream != stream && sw_stream != ss_stream) {
      dev::record_event(ev_sw_done, sw_stream, "ev_sw_done record");
      dev::stream_wait_event(stream, ev_sw_done, "ev_sw_done wait");
    }

    if (!defer_add_f32 && nlocal > 0) {
      check_cuda(compiled_loops::launch_merge_one_f32(nlocal, cluster_nb.d_f_f32, d_f, stream),
                 "merge_one_f32");
    }
  }

  void destroy() noexcept {
    dev::reset_all(
        water_atoms_, solute_atoms_, skip_skin_, w_gcnt_, w_goff_, wg_owner_, wg_shift_, wg_cell_,
        wc2w_, wc_shift_, wxO_, wxH1_, wxH2_, wbbmin_, wbbmax_, wbbmin_live_, wbbmax_live_,
        wc_cell_, wcell_cnt_, wcell_start_, wcell_write_, wcell_clusters_, wp_cnt_, wp_row_ptr_,
        wp_inner_end_, wp_ci_, wp_col_idx_, wp_inner_col_idx_, s_gcnt_, s_goff_, sg_owner_,
        sg_shift_, sg_cell_, sc2a_, sc_shift_, sctype_, sc_q_, scx4_, sbbmin_, sbbmax_,
        sbbmin_live_, sbbmax_live_, sc_cell_, scell_cnt_, scell_start_, scell_write_,
        scell_clusters_, sp_cnt_, sp_row_ptr_, sp_inner_end_, sp_ci_, sp_col_idx_,
        sp_inner_col_idx_, sp_excl_, sp_inner_excl_, sw_cnt_, sw_row_ptr_, sw_inner_end_,
        sw_col_idx_, sw_inner_col_idx_, keys_in_, keys_out_, idx_in_, idx_out_, bkt_cnt_,
        bkt_a_off_, bkt_c_cnt_, bkt_c_off_, tmp_, span3_, h_span3_);
    d_solute_atoms = nullptr;
    d_skip_skin = nullptr;
    destroy_events_all(ev_aux_start, ev_aux_done, ev_sw_done, ev_wpack_done, ev_spack_done);
    destroy_streams_all(aux_nb_stream, aux_sw_stream);
    active = has_water_grid = canon_water_pbc = has_cached_excl_r2 = false;
    cached_excl_r2_cut = -1.0f;
    nlocal = n_water = n_solute = n_wi = n_wg = n_wall = total_wp = 0;
    n_si = n_sg = n_sall = total_sp = total_sw = 0;
  }
};

}  // namespace gmd

#endif  // GENERATIVEMD_GMD_NB_WATER_CUH
