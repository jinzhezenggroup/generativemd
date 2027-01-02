// SPDX-License-Identifier: GPL-3.0-or-later
// GPU DPRc center-group halo, GPU-resident APCE QM/MM electrostatic embedding,
// and multi-window batched GPU QM/MM evaluation & lockstep MD.

#include "gmd_engine_internal.hpp"

#ifdef GMD_HAS_GPU

#include "gmd_dense_fourier.cuh"
#include "gmd_formats.hpp"
#include "gmd_fused_loops.cuh"
#include "gmd_kernels.hpp"
#include "gmd_progress.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

void gmd_engine_t::qmmm_prepare_gpu(double& out_img_alpha) {
  const int32_t nqt = qmmm.n_qm_total;
  const int32_t use_cut = (qmmm.cutoff_ang > 0.0) ? 1 : 0;
  const double cut2 = qmmm.cutoff_ang * qmmm.cutoff_ang;
  const int32_t is_ortho = (cell.xy == 0.0 && cell.xz == 0.0 && cell.yz == 0.0) ? 1 : 0;

  // 1. Unwrap QM atoms + place Link-H virtual sites directly on GPU (zero full-box D2H copy).
  GMD_CUDA_TRY(gmd::compiled_aux::launch_qmmm_unwrap_qm_and_links(
      qmmm.n_qm, qmmm.n_links, qmmm.link_use_scale ? 1 : 0, qmmm.link_distance, qmmm.link_scale,
      GMD_CELL_ARGS(cell), d_x, d_qmmm_atoms, d_qmmm_link_qm_local, d_qmmm_link_qm_sys,
      d_qmmm_link_mm_sys, d_qmmm_qm_x, d_qmmm_link_u, d_qmmm_link_r, d_qmmm_link_alpha,
      d_qmmm_max_rad, 1u, 128u, 0, stream));

  // 2. Select near-MM point charges on GPU into compact unwrapped buffers.
  gmd::dev::zero_async(d_qmmm_mm_count, 1, stream, "qmmm.zero_mm_count");
  if (d_q != nullptr) {
    const size_t smem_bytes =
        (nqt <= 512) ? (static_cast<size_t>(3 * nqt) * sizeof(double)) : 0u;
    GMD_CUDA_TRY(gmd::compiled_aux::launch_qmmm_select_mm_halo(
        nlocal, nqt, use_cut, qmmm.cutoff_ang, cut2, is_ortho, GMD_CELL_ARGS(cell), d_x, d_q,
        d_qmmm_qm_x, d_qmmm_max_rad, d_qmmm_is_qm_or_link, d_qmmm_mm_count, d_qmmm_mm_idx,
        d_qmmm_mm_x, d_qmmm_mm_q, static_cast<uint32_t>((nlocal + 255) / 256), 256u, smem_bytes,
        stream));
  }

  // 3. If periodic APCE, compute PME potential/E-field, erf-subtracted b_I shifts,
  //    and DirectEwald QM-QM image response A_{IJ} entirely on GPU.
  double img_alpha = 0.0;
  if (qmmm.periodic) {
    if (!enable_nonbonded || coul_method != GMD_COUL_PME) {
      throw std::runtime_error(
          "Periodic QM/MM requires classical nonbonded topology with coul_method=PME");
    }
    const double vol = cell.volume();
    const double bg_ev =
        -(gmd::qmmm::kPi * gmd::qmmm::kCoulombEvAng * pme.total_q) / (pme.beta * pme.beta * vol);
    pme.eval_phi_and_efield_at_sites(nqt, cell, d_qmmm_qm_x, d_qmmm_phi, d_qmmm_efield, stream);
    GMD_CUDA_TRY(gmd::compiled_dense_fourier::launch_qmmm_apce_potential(
        nqt, d_qmmm_mm_count, 0, pme.beta, -gmd::qmmm::kCoulombEvAng, bg_ev,
        1.0 / gmd::qmmm::kHartreeToEv, d_qmmm_qm_x, d_qmmm_phi, d_qmmm_mm_x, d_qmmm_mm_q,
        d_qmmm_shift_ha, stream));

    img_alpha =
        (qmmm.image_alpha_override > 0.0) ? qmmm.image_alpha_override : (10.0 / std::cbrt(vol));
    const gmd::qmmm::DirectEwald::CellMatrix cmat = {cell.lx, cell.xy, cell.xz, 0.0,    cell.ly,
                                                     cell.yz, 0.0,     0.0,     cell.lz};
    const bool rebuilt =
        qmmm.ewald_cache.setup(cmat, img_alpha, qmmm.image_kmax, qmmm.image_ksqmax);
    const int32_t nk = qmmm.ewald_cache.num_k();
    if (rebuilt || nk != n_qmmm_ewald_k || d_qmmm_ewald_kx == nullptr) {
      if (nk > cap_qmmm_ewald_k) {
        gmd::dev::free_dev_all(d_qmmm_ewald_kx, d_qmmm_ewald_ky, d_qmmm_ewald_kz, d_qmmm_ewald_2c,
                               d_qmmm_ewald_cos, d_qmmm_ewald_sin, d_qmmm_ewald_sc,
                               d_qmmm_ewald_ss);
        cap_qmmm_ewald_k = 0;
        const size_t nks = static_cast<size_t>(nk);
        gmd::dev::alloc_dev(d_qmmm_ewald_kx, nks, "qmmm.ewald_kx");
        gmd::dev::alloc_dev(d_qmmm_ewald_ky, nks, "qmmm.ewald_ky");
        gmd::dev::alloc_dev(d_qmmm_ewald_kz, nks, "qmmm.ewald_kz");
        gmd::dev::alloc_dev(d_qmmm_ewald_2c, nks, "qmmm.ewald_2c");
        gmd::dev::alloc_dev(d_qmmm_ewald_cos, nks * nqt, "qmmm.ewald_cos");
        gmd::dev::alloc_dev(d_qmmm_ewald_sin, nks * nqt, "qmmm.ewald_sin");
        gmd::dev::alloc_dev(d_qmmm_ewald_sc, nks, "qmmm.ewald_sc");
        gmd::dev::alloc_dev(d_qmmm_ewald_ss, nks, "qmmm.ewald_ss");
        cap_qmmm_ewald_k = nk;
      }
      const size_t nks = static_cast<size_t>(nk);
      gmd::dev::copy_h2d_async(d_qmmm_ewald_kx, qmmm.ewald_cache.kx().data(), nks, stream,
                               "qmmm.ewald_kx");
      gmd::dev::copy_h2d_async(d_qmmm_ewald_ky, qmmm.ewald_cache.ky().data(), nks, stream,
                               "qmmm.ewald_ky");
      gmd::dev::copy_h2d_async(d_qmmm_ewald_kz, qmmm.ewald_cache.kz().data(), nks, stream,
                               "qmmm.ewald_kz");
      gmd::dev::copy_h2d_async(d_qmmm_ewald_2c, qmmm.ewald_cache.two_coeff().data(), nks, stream,
                               "qmmm.ewald_2c");
      n_qmmm_ewald_k = nk;
    }

    GMD_CUDA_TRY(gmd::compiled_dense_fourier::launch_qmmm_ewald_trig(
        n_qmmm_ewald_k, nqt, d_qmmm_ewald_kx, d_qmmm_ewald_ky, d_qmmm_ewald_kz, d_qmmm_qm_x,
        d_qmmm_ewald_cos, d_qmmm_ewald_sin, stream));

    const double bg_term = -gmd::qmmm::kPi / (img_alpha * img_alpha * vol);
    const double diag_shift = -2.0 * img_alpha / gmd::qmmm::kSqrtPi;
    GMD_CUDA_TRY(gmd::compiled_dense_fourier::launch_qmmm_ewald_gram(
        n_qmmm_ewald_k, nqt, img_alpha, bg_term, diag_shift, gmd::qmmm::kBohrToAng,
        d_qmmm_ewald_2c, d_qmmm_ewald_cos, d_qmmm_ewald_sin, d_qmmm_qm_x, d_qmmm_resp_ha, stream));
  }
  out_img_alpha = img_alpha;

  // 4. Compact D2H copy of ONLY QM coordinates, near-MM count, and periodic APCE arrays.
  h_qmmm_qm_x.resize(static_cast<size_t>(3 * nqt));
  gmd::dev::copy_d2h_async(h_qmmm_mm_count, d_qmmm_mm_count, 1, stream, "qmmm.mm_count");
  gmd::dev::copy_d2h_async(h_qmmm_qm_x.data(), d_qmmm_qm_x, static_cast<size_t>(3 * nqt), stream,
                           "qmmm.qm_x");
  if (qmmm.periodic) {
    h_qmmm_shift_ha.resize(static_cast<size_t>(nqt));
    h_qmmm_resp_ha.resize(static_cast<size_t>(nqt) * nqt);
    gmd::dev::copy_d2h_async(h_qmmm_shift_ha.data(), d_qmmm_shift_ha, static_cast<size_t>(nqt),
                             stream, "qmmm.shift_ha");
    gmd::dev::copy_d2h_async(h_qmmm_resp_ha.data(), d_qmmm_resp_ha,
                             static_cast<size_t>(nqt) * nqt, stream, "qmmm.resp_ha");
  } else {
    h_qmmm_shift_ha.clear();
    h_qmmm_resp_ha.clear();
  }
  gmd::dev::sync_stream(stream, "qmmm.prepare_sync");

  const int32_t nmm = *h_qmmm_mm_count;
  h_qmmm_mm_x.resize(static_cast<size_t>(3 * nmm));
  h_qmmm_mm_q.resize(static_cast<size_t>(nmm));
  if (nmm > 0) {
    gmd::dev::copy_d2h_async(h_qmmm_mm_x.data(), d_qmmm_mm_x, static_cast<size_t>(3 * nmm), stream,
                             "qmmm.mm_x");
    gmd::dev::copy_d2h_async(h_qmmm_mm_q.data(), d_qmmm_mm_q, static_cast<size_t>(nmm), stream,
                             "qmmm.mm_q");
    gmd::dev::sync_stream(stream, "qmmm.mm_sync");
  }
}

void gmd_engine_t::qmmm_apply_gpu(const gmd::qmmm::QmEvalOutput& qout,
                                  double img_alpha,
                                  double& pe_sum) {
  const int32_t nqt = qmmm.n_qm_total;
  const int32_t nmm = *h_qmmm_mm_count;
  pe_sum += qout.energy_hartree * gmd::qmmm::kHartreeToEv;

  // Upload compact QM/MM SCF forces + QM charges and assemble all periodic,
  // real-space erf, Link-H Jacobian, and PME reaction forces entirely on GPU.
  gmd::dev::copy_h2d_async(d_qmmm_f_qm_ha, qout.qm_forces_ha_bohr.data(),
                           static_cast<size_t>(3 * nqt), stream, "qmmm.f_qm_ha");
  if (qmmm.periodic) {
    gmd::dev::copy_h2d_async(d_qmmm_qm_q, qout.scf_charges.data(), static_cast<size_t>(nqt), stream,
                             "qmmm.qm_q");
    GMD_CUDA_TRY(gmd::compiled_dense_fourier::launch_qmmm_ewald_project(
        n_qmmm_ewald_k, nqt, d_qmmm_ewald_cos, d_qmmm_ewald_sin, d_qmmm_qm_q, d_qmmm_ewald_sc,
        d_qmmm_ewald_ss, stream));
  }

  GMD_CUDA_TRY(gmd::compiled_dense_fourier::launch_qmmm_ewald_grad(
      n_qmmm_ewald_k, nqt, qmmm.periodic ? 1 : 0, img_alpha, gmd::qmmm::kCoulombEvAng,
      gmd::qmmm::kHartreeBohrToEvAng, d_qmmm_qm_x, d_qmmm_qm_q, d_qmmm_f_qm_ha, d_qmmm_efield,
      d_qmmm_ewald_kx, d_qmmm_ewald_ky, d_qmmm_ewald_kz, d_qmmm_ewald_2c, d_qmmm_ewald_cos,
      d_qmmm_ewald_sin, d_qmmm_ewald_sc, d_qmmm_ewald_ss, d_qmmm_f_qm_ev, stream));
  if (qmmm.periodic) {
    GMD_CUDA_TRY(gmd::compiled_dense_fourier::launch_qmmm_apce_grad_a(
        nqt, d_qmmm_mm_count, 0, pme.beta, gmd::qmmm::kCoulombEvAng, d_qmmm_qm_x, d_qmmm_qm_q,
        d_qmmm_mm_x, d_qmmm_mm_q, d_qmmm_f_qm_ev, stream));
  }

  if (nmm > 0) {
    if (nmm > cap_qmmm_f_mm) {
      cap_qmmm_f_mm = 0;
      const int32_t new_cap = std::max(nmm + nmm / 4 + 64, 64);
      gmd::dev::realloc_dev(d_qmmm_f_mm_ha, static_cast<size_t>(new_cap) * 3, "qmmm.f_mm_ha");
      cap_qmmm_f_mm = new_cap;
    }
    gmd::dev::copy_h2d_async(d_qmmm_f_mm_ha, qout.mm_forces_ha_bohr.data(),
                             static_cast<size_t>(3 * nmm), stream, "qmmm.f_mm_ha");
    GMD_CUDA_TRY(gmd::compiled_dense_fourier::launch_qmmm_apce_grad_b_scatter(
        nmm, nqt, qmmm.periodic ? 1 : 0, qmmm.periodic ? pme.beta : 0.0, gmd::qmmm::kCoulombEvAng,
        gmd::qmmm::kHartreeBohrToEvAng, d_qmmm_qm_x, d_qmmm_qm_q, d_qmmm_mm_idx, d_qmmm_mm_x,
        d_qmmm_mm_q, d_qmmm_f_mm_ha, d_f, stream));
  }

  GMD_CUDA_TRY(gmd::compiled_aux::launch_qmmm_project_links_and_scatter_qm(
      qmmm.n_qm, qmmm.n_links, qmmm.link_use_scale ? 1 : 0, d_qmmm_atoms, d_qmmm_link_qm_local,
      d_qmmm_link_mm_sys, d_qmmm_link_u, d_qmmm_link_r, d_qmmm_link_alpha, d_qmmm_f_qm_ev, d_f, 1u,
      128u, 0, stream));

  if (qmmm.periodic) {
    pme.eval_qm_reaction_forces_on_mm(nqt, d_qmmm_qm_x, d_qmmm_qm_q, nlocal, cell, d_x, d_q, d_f,
                                      stream);
  }
}

namespace gmd {

void init_dprc_bundle_gpu(gmd_engine_t& eng,
                          LoadedBundle& lb,
                          const gmd_model_bundle_t& mb) {
  if (mb.n_active_atoms <= 0 || !mb.active_atoms) {
    throw std::runtime_error("dprc_mode=1 requires n_active_atoms > 0 (center_group)");
  }
  lb.dprc_mode = true;
  lb.dprc_n_center = mb.n_active_atoms;
  lb.dprc_env_cutoff = (mb.dprc_env_cutoff > 0.0) ? mb.dprc_env_cutoff : lb.info->rcut_angstrom;
  std::vector<int32_t> h_centers(mb.active_atoms, mb.active_atoms + lb.dprc_n_center);
  std::vector<uint8_t> h_is_c(eng.nlocal, 0u);
  for (int32_t idx : h_centers) {
    if (idx < 0 || idx >= eng.nlocal) {
      throw std::runtime_error("DPRc center_group atom index out of range");
    }
    h_is_c[idx] = 1u;
  }
  std::vector<int32_t> h_dt(eng.nlocal, -1);
  if (mb.dprc_atom_types != nullptr) {
    for (int32_t i = 0; i < eng.nlocal; ++i) {
      const int32_t t = mb.dprc_atom_types[i];
      if (t >= lb.info->n_types) {
        throw std::runtime_error("dprc_atom_types entry out of range for model");
      }
      h_dt[i] = t;
    }
  } else {
    for (int32_t i = 0; i < eng.nlocal; ++i) {
      const std::string& sym = eng.species_names[eng.h_atom_species[i]];
      int found = -1;
      for (int32_t a = 0; a < lb.info->n_types; ++a) {
        if (sym == lb.info->type_names[a]) {
          found = a;
          break;
        }
      }
      h_dt[i] = found;  // -1 skips virtual sites (e.g. TIP4P M-sites)
    }
  }
  const size_t nloc = static_cast<size_t>(eng.nlocal);
  gmd::upload_dev(lb.d_dprc_centers, h_centers.data(), static_cast<size_t>(lb.dprc_n_center));
  gmd::alloc_dev(lb.d_dprc_center_x, static_cast<size_t>(lb.dprc_n_center) * 3);
  gmd::upload_dev(lb.d_dprc_is_center, h_is_c.data(), nloc);
  gmd::upload_dev(lb.d_dprc_types, h_dt.data(), nloc);
  gmd::alloc_dev(lb.d_dprc_count, 1);
  gmd::alloc_dev(lb.d_halo_idx, nloc);
  gmd::alloc_dev(lb.d_halo_type, nloc);
  gmd::alloc_dev(lb.d_halo_x, nloc * 3);
  gmd::alloc_dev(lb.d_halo_f, nloc * 3);
  gmd::alloc_dev(lb.d_halo_tag, nloc);
  gmd::alloc_dev(lb.d_halo_map, nloc + 1);
  gmd::alloc_dev(lb.d_halo_cnt, nloc + 1);
  gmd::alloc_dev(lb.d_halo_row_ptr, nloc + 1);
  GMD_CUDA_TRY(gmd::compiled_ops::launch_dprc_init_identity_tags(
      eng.nlocal, lb.d_halo_tag, lb.d_halo_map, static_cast<uint32_t>((eng.nlocal + 255) / 256),
      256u, 0, eng.stream));
}

void init_qmmm_gpu(gmd_engine_t& eng, const gmd_qmmm_desc_t& qm_desc) {
  eng.qmmm.init(qm_desc, eng.nlocal, eng.h_q, /*engine_is_cuda=*/true, eng.device_id);
  if (eng.qmmm.periodic && (!eng.enable_nonbonded || eng.coul_method != GMD_COUL_PME)) {
    throw std::runtime_error(
        "Periodic QM/MM requires classical nonbonded topology with coul_method=PME");
  }
  const size_t nqt = static_cast<size_t>(eng.qmmm.n_qm_total);
  const size_t nqm = static_cast<size_t>(eng.qmmm.n_qm);
  const size_t nlk = static_cast<size_t>(eng.qmmm.n_links);
  const size_t nloc = static_cast<size_t>(eng.nlocal);
  gmd::upload_dev(eng.d_qmmm_atoms, eng.qmmm.qm_atoms.data(), nqm);
  gmd::upload_dev(eng.d_qmmm_is_qm_or_link, eng.qmmm.is_qm_or_link_mm.data(), nloc);
  if (nlk > 0) {
    std::vector<int32_t> lk_ql(nlk), lk_qs(nlk), lk_ms(nlk);
    for (size_t l = 0; l < nlk; ++l) {
      lk_ql[l] = eng.qmmm.links[l].qm_local_pos;
      lk_qs[l] = eng.qmmm.links[l].qm_sys_idx;
      lk_ms[l] = eng.qmmm.links[l].mm_sys_idx;
    }
    gmd::upload_dev(eng.d_qmmm_link_qm_local, lk_ql.data(), nlk);
    gmd::upload_dev(eng.d_qmmm_link_qm_sys, lk_qs.data(), nlk);
    gmd::upload_dev(eng.d_qmmm_link_mm_sys, lk_ms.data(), nlk);
    gmd::alloc_dev(eng.d_qmmm_link_u, 3 * nlk);
    gmd::alloc_dev(eng.d_qmmm_link_r, nlk);
    gmd::alloc_dev(eng.d_qmmm_link_alpha, nlk);
  }
  gmd::alloc_dev(eng.d_qmmm_max_rad, 1);
  gmd::alloc_dev(eng.d_qmmm_qm_x, 3 * nqt);
  gmd::alloc_dev(eng.d_qmmm_qm_q, nqt);
  gmd::alloc_dev(eng.d_qmmm_phi, nqt);
  gmd::alloc_dev(eng.d_qmmm_efield, 3 * nqt);
  gmd::alloc_dev(eng.d_qmmm_shift_ha, nqt);
  gmd::alloc_dev(eng.d_qmmm_resp_ha, nqt * nqt);
  gmd::alloc_dev(eng.d_qmmm_f_qm_ha, 3 * nqt);
  gmd::alloc_dev(eng.d_qmmm_f_qm_ev, 3 * nqt);
  gmd::alloc_dev(eng.d_qmmm_mm_count, 1);
  gmd::alloc_host(eng.h_qmmm_mm_count, 1);
  gmd::alloc_dev(eng.d_qmmm_mm_idx, nloc);
  gmd::alloc_dev(eng.d_qmmm_mm_x, 3 * nloc);
  gmd::alloc_dev(eng.d_qmmm_mm_q, nloc);
}

void evaluate_dprc_model_gpu(gmd_engine_t& eng,
                             LoadedBundle& m,
                             bool need_e,
                             bool need_v,
                             double& pe_sum,
                             double vir_sum[6]) {
  // Dynamic DPRc center_group halo: extract QM center + MM atoms within env_cutoff
  // unwrapped around center[0], build exact compact CSR, run AOT CUDA MLIP, scatter forces.
  gmd::dev::zero_async(m.d_dprc_count, 1, eng.stream, "dprc.zero_count");
  GMD_CUDA_TRY(gmd::compiled_aux::launch_dprc_unwrap_centers(
      m.dprc_n_center, GMD_CELL_ARGS(eng.cell), m.d_dprc_centers, eng.d_x, m.d_dprc_center_x,
      static_cast<uint32_t>((m.dprc_n_center + 63) / 64), 64u, 0, eng.stream));
  GMD_CUDA_TRY(gmd::compiled_aux::launch_dprc_select_halo(
      eng.nlocal, m.dprc_n_center, m.dprc_env_cutoff * m.dprc_env_cutoff, GMD_CELL_ARGS(eng.cell),
      eng.d_x, m.d_dprc_center_x, m.d_dprc_is_center, m.d_dprc_types, m.d_dprc_count, m.d_halo_idx,
      m.d_halo_type, m.d_halo_x, static_cast<uint32_t>((eng.nlocal + 255) / 256), 256u, 0,
      eng.stream));
  gmd::dev::copy_d2h_async(eng.h_scalar_i32, m.d_dprc_count, 1, eng.stream, "dprc.copy_count");
  gmd::dev::sync_stream(eng.stream, "dprc.sync_count");
  const int32_t nhalo = *eng.h_scalar_i32;
  if (nhalo <= 0) return;

  const double rc_m = m.info->rcut_angstrom + 1e-4;
  const double rc_m2 = rc_m * rc_m;
  const int blk_h = (nhalo + 127) / 128;
  gmd::dev::zero_async(m.d_halo_cnt + nhalo, 1, eng.stream, "dprc.zero_tail");
  GMD_CUDA_TRY(gmd::compiled_aux::launch_dprc_halo_csr_count(
      nhalo, rc_m2, m.d_halo_x, m.d_halo_cnt, nullptr, static_cast<uint32_t>(blk_h), 128u, 0,
      eng.stream));
  eng.ensure_cub_cap(nhalo + 1);
  size_t tmp_bytes = eng.cub_tmp_bytes;
  gmd::dev::exclusive_sum_async(eng.d_cub_tmp, tmp_bytes, m.d_halo_cnt, m.d_halo_row_ptr, nhalo + 1,
                                eng.stream, "dprc.scan");
  gmd::dev::copy_d2h_async(eng.h_scalar_i32, m.d_halo_row_ptr + nhalo, 1, eng.stream,
                           "dprc.copy_edges");
  gmd::dev::sync_stream(eng.stream, "dprc.sync_edges");
  const int32_t halo_edges = *eng.h_scalar_i32;
  if (halo_edges > m.cap_halo_edges) {
    m.cap_halo_edges = 0;
    const int32_t new_cap = std::max(halo_edges + halo_edges / 4 + 256, 256);
    gmd::dev::realloc_dev(m.d_halo_col_idx, static_cast<size_t>(new_cap), "dprc.col_idx");
    m.cap_halo_edges = new_cap;
  }
  if (halo_edges > 0) {
    GMD_CUDA_TRY(gmd::compiled_aux::launch_dprc_halo_csr_fill(
        nhalo, rc_m2, m.d_halo_x, m.d_halo_row_ptr, m.d_halo_col_idx, static_cast<uint32_t>(blk_h),
        128u, 0, eng.stream));
  }
  gmd::dev::zero_async(m.d_halo_f, static_cast<size_t>(nhalo) * 3, eng.stream, "dprc.zero_f");

  const auto nv = gmd::make_csr_nlist_view(nhalo, nhalo, m.d_halo_row_ptr, m.d_halo_col_idx,
                                           halo_edges, m.d_halo_x, m.d_halo_type, m.d_halo_tag,
                                           m.d_halo_map, nhalo, /*ago=*/0, need_e, need_v);

  // Synchronize `eng.stream` before calling `m.eval_dev` on the default stream (nullptr):
  // AOT-compiled DPRc libraries perform dynamic offset table H2D updates on the legacy
  // default stream, which does not implicitly order with non-blocking streams under
  // concurrent window saturation. Running DPRc on stream 0 guarantees strict ordering.
  gmd::dev::sync_stream(eng.stream, "dprc.pre_eval_sync");
  double pe_m = 0.0;
  double vir_m[6] = {};
  const int32_t rc = m.eval_dev(m.handle, &nv, m.d_halo_f, nullptr, need_e ? &pe_m : nullptr,
                                need_v ? vir_m : nullptr, nullptr);
  if (rc != 0) {
    const char* msg = m.last_err ? m.last_err(m.handle) : "unknown";
    throw std::runtime_error(gmd::format_mlip_cuda_eval_error(
        "DPRc gqc_mlip_cuda_eval_device", msg, m.info ? m.info->model_id : nullptr,
        m.info ? m.info->architecture : nullptr, m.info ? m.info->precision_mode : nullptr, nhalo,
        nhalo, -1));
  }
  gmd::dev::sync_stream(nullptr, "dprc.post_eval_sync");
  GMD_CUDA_TRY(gmd::compiled_ops::launch_scatter_add_vec3_direct(
      nhalo, m.scale, m.d_halo_idx, m.d_halo_f, eng.d_f, static_cast<uint32_t>(blk_h), 128u, 0,
      eng.stream));
  if (need_e) pe_sum += m.scale * pe_m;
  if (need_v) {
    for (int c = 0; c < 6; ++c) vir_sum[c] += m.scale * vir_m[c];
  }
}

int32_t batch_eval_qmmm_gpu(gmd_engine_handle_t* handles,
                            int32_t n_handles,
                            double* out_pe_ev,
                            double** out_forces_ev_ang) {
  try {
    const int32_t B = n_handles;
    const int32_t dev_id = handles[0] ? handles[0]->device_id : 0;
    const auto* ref_qm = handles[0] ? &handles[0]->qmmm : nullptr;
    for (int32_t b = 0; b < B; ++b) {
      if (!handles[b]) throw std::runtime_error("Null engine handle in batch_eval_qmmm");
      for (int32_t k = 0; k < b; ++k) {
        if (handles[k] == handles[b]) {
          throw std::runtime_error("Duplicate engine handle in batch_eval_qmmm");
        }
      }
      if (handles[b]->cpu_eng) {
        throw std::runtime_error("batch_eval_qmmm requires CUDA GPU engines");
      }
      if (!handles[b]->qmmm.active || !handles[b]->qmmm.supports_gqc_batch()) {
        throw std::runtime_error(
            "batch_eval_qmmm requires active GenerativeQC GFN2-xTB QM/MM on all windows");
      }
      if (handles[b]->device_id != dev_id) {
        throw std::runtime_error("All handles in batch_eval_qmmm must share one CUDA device");
      }
      const auto& b_qm = handles[b]->qmmm;
      if (!ref_qm || !ref_qm->gqc_driver() || !b_qm.gqc_driver() ||
          b_qm.gqc_carrier() != ref_qm->gqc_carrier() ||
          b_qm.gqc_use_cuda() != ref_qm->gqc_use_cuda()) {
        throw std::runtime_error(
            "All windows in batch_eval_qmmm must share the same QM method and backend");
      }
    }
    gmd::dev::set_device(dev_id, "batch_eval_qmmm");

    std::vector<double> pe_vec(B, 0.0);
    std::vector<std::array<double, 6>> vir_vec(B);
    std::vector<double> img_alpha_vec(B, 0.0);
    std::vector<gmd::qmmm::BatchQmInput> qm_inputs(B);

    for (int32_t b = 0; b < B; ++b) {
      auto* h = handles[b];
      h->rebuild_neighbors();
      gmd::dev::zero_async(h->d_f, static_cast<size_t>(h->nall) * 3, h->stream, "batch.zero_f");
      h->evaluate_potential_pre_qmmm(/*ago=*/0, /*need_e=*/true, /*need_v=*/false, pe_vec[b],
                                     vir_vec[b].data(), img_alpha_vec[b]);
      qm_inputs[b] = {&h->qmmm.qm_all_z,    &h->h_qmmm_qm_x,        &h->h_qmmm_mm_x,
                      &h->h_qmmm_mm_q,      &h->h_qmmm_shift_ha,    &h->h_qmmm_resp_ha,
                      h->qmmm.gqc_charge(), h->qmmm.gqc_multiplicity()};
    }

    gmd::qmmm::GenerativeQcBatchSession session(*handles[0]->qmmm.gqc_driver(), qm_inputs);
    std::vector<gmd::qmmm::QmEvalOutput> qm_outputs;
    session.eval(qm_inputs, qm_outputs);

    for (int32_t b = 0; b < B; ++b) {
      auto* h = handles[b];
      h->evaluate_potential_post_qmmm(/*need_e=*/true, /*need_v=*/false, &qm_outputs[b],
                                      img_alpha_vec[b], pe_vec[b], vir_vec[b].data());
      if (out_pe_ev) out_pe_ev[b] = pe_vec[b];
      if (out_forces_ev_ang && out_forces_ev_ang[b]) {
        gmd::dev::copy_d2h_async(out_forces_ev_ang[b], h->d_f, static_cast<size_t>(h->nlocal) * 3,
                                 h->stream, "batch.f");
      }
    }
    for (int32_t b = 0; b < B; ++b) {
      gmd::dev::sync_stream(handles[b]->stream, "batch.eval_sync");
    }
    return 0;
  } catch (const std::exception& ex) {
    gmd::last_global_error() = ex.what();
    if (handles && handles[0]) handles[0]->last_error = ex.what();
    return 1;
  }
}

int32_t batch_run_stage_qmmm_gpu(gmd_engine_handle_t* handles,
                                 int32_t n_handles,
                                 const gmd_stage_desc_t* stages,
                                 gmd_stage_result_t* out_results) {
  try {
    const int32_t B = n_handles;
    const int32_t dev_id = handles[0] ? handles[0]->device_id : 0;
    const auto* ref_qm = handles[0] ? &handles[0]->qmmm : nullptr;
    const std::string ens =
        gmd::fmt_detail::to_lower(stages[0].ensemble ? stages[0].ensemble : "nve");
    const bool use_nve = (ens == "nve");
    const bool use_csvr = (ens == "csvr" || ens == "nvt_csvr" || ens == "nvt");
    const bool use_langevin = (ens == "langevin" || ens == "nvt_langevin");
    if (!use_nve && !use_csvr && !use_langevin) {
      throw std::runtime_error(
          "batch_run_stage_qmmm supports only 'nve', 'nvt_langevin'/'langevin', and "
          "'nvt_csvr'/'csvr'/'nvt' ensembles (got '" +
          ens + "')");
    }
    const int64_t warmup = stages[0].warmup;
    const int64_t steps = stages[0].steps;
    const double dt_fs = (stages[0].dt_fs > 0.0) ? stages[0].dt_fs : 0.5;
    const int64_t check_every =
        std::max<int64_t>(1, stages[0].check_every > 0 ? stages[0].check_every : 5);
    const double dt_ps = dt_fs * 1e-3;
    const double half_dt_ftm2v = 0.5 * dt_ps * gmd::kFtm2v;

    for (int32_t b = 0; b < B; ++b) {
      if (!handles[b]) throw std::runtime_error("Null engine handle in batch_run_stage_qmmm");
      for (int32_t k = 0; k < b; ++k) {
        if (handles[k] == handles[b]) {
          throw std::runtime_error("Duplicate engine handle in batch_run_stage_qmmm");
        }
      }
      if (handles[b]->cpu_eng) {
        throw std::runtime_error("batch_run_stage_qmmm requires CUDA GPU engines");
      }
      if (!handles[b]->qmmm.active || !handles[b]->qmmm.supports_gqc_batch()) {
        throw std::runtime_error(
            "batch_run_stage_qmmm requires active GenerativeQC GFN2-xTB QM/MM on all windows");
      }
      if (handles[b]->device_id != dev_id) {
        throw std::runtime_error("All handles in batch_run_stage_qmmm must share one CUDA device");
      }
      const auto& b_qm = handles[b]->qmmm;
      if (!ref_qm || !ref_qm->gqc_driver() || !b_qm.gqc_driver() ||
          b_qm.gqc_carrier() != ref_qm->gqc_carrier() ||
          b_qm.gqc_use_cuda() != ref_qm->gqc_use_cuda()) {
        throw std::runtime_error(
            "All windows in batch_run_stage_qmmm must share the same QM method and backend");
      }
      const std::string ens_b =
          gmd::fmt_detail::to_lower(stages[b].ensemble ? stages[b].ensemble : "nve");
      const double dt_b = (stages[b].dt_fs > 0.0) ? stages[b].dt_fs : 0.5;
      const int64_t chk_b =
          std::max<int64_t>(1, stages[b].check_every > 0 ? stages[b].check_every : 5);
      if (stages[b].warmup != warmup || stages[b].steps != steps || ens_b != ens || dt_b != dt_fs ||
          chk_b != check_every) {
        throw std::runtime_error(
            "All windows in batch_run_stage_qmmm must share identical ensemble, dt_fs, "
            "check_every, warmup, and steps");
      }
    }
    gmd::dev::set_device(dev_id, "batch_run_stage_qmmm");

    struct WinState {
      gmd_engine_handle_t h = nullptr;
      uint64_t seed = 12345ULL;
      double temp_k = 300.0;
      double tau_fs = 100.0;
      double dt_over_tau = 0.0;
      double lang_c1 = 1.0;
      double lang_c2_base = 0.0;
      int64_t ndof = 1;
      double target_ke = 0.0;
      double half_skin_sq = 0.0;
      int blk_n = 1;
      int32_t ago = 0;
      int64_t rebuilds = 0;
      double pe = 0.0;
      double ke = 0.0;
      double temp = 0.0;
      double img_alpha = 0.0;
      double vir6[6] = {};
      double prod_etot_min = 1e300;
      double prod_etot_max = -1e300;
      int64_t prod_thermo_samples = 0;
      std::mt19937_64 rng;
      std::unique_ptr<gmd::TrajectoryWriter> traj;
      std::vector<double> h_traj_x, h_traj_v;
    };

    std::vector<WinState> ws(B);
    std::vector<gmd::qmmm::BatchQmInput> qm_inputs(B);
    std::vector<gmd::qmmm::QmEvalOutput> qm_outputs(B);

    // 1. Initialize per-window constraints, velocities, neighbors, and step-0 pre-QM/MM.
    for (int32_t b = 0; b < B; ++b) {
      auto& w = ws[b];
      auto* h = handles[b];
      w.h = h;
      w.seed = (stages[b].seed != 0) ? stages[b].seed
                                     : (12345ULL + static_cast<uint64_t>(b) * 7919ULL);
      w.temp_k = (stages[b].temp_k >= 0.0) ? stages[b].temp_k : 300.0;
      w.tau_fs = (stages[b].tau_fs > 0.0) ? stages[b].tau_fs : 100.0;
      w.dt_over_tau = (w.tau_fs > 0.0) ? (dt_fs / w.tau_fs) : 0.0;
      w.lang_c1 = use_langevin ? std::exp(-w.dt_over_tau) : 1.0;
      w.lang_c2_base = use_langevin
                           ? std::sqrt(std::max(0.0, 1.0 - w.lang_c1 * w.lang_c1) * gmd::kBoltzEv *
                                       w.temp_k / gmd::kMvv2e)
                           : 0.0;
      w.ndof = h->constrained_ndof();
      w.target_ke = 0.5 * static_cast<double>(w.ndof) * gmd::kBoltzEv * w.temp_k;
      w.half_skin_sq = (0.5 * h->skin) * (0.5 * h->skin);
      w.blk_n = (h->nlocal + 255) / 256;
      w.rng.seed(w.seed ^ 0x9e3779b97f4a7c15ULL);

      if (stages[b].traj_path && stages[b].traj_path[0] && stages[b].traj_every > 0) {
        w.traj = std::make_unique<gmd::TrajectoryWriter>(stages[b].traj_path, h->nlocal, dt_fs,
                                                         stages[b].traj_append != 0);
      }

      if (h->has_constraints()) h->project_initial_positions();
      if (stages[b].init_temp_k == 0.0) {
        h->init_maxwell_boltzmann(0.0, w.seed);
      } else if (stages[b].init_temp_k > 0.0) {
        h->init_maxwell_boltzmann(stages[b].init_temp_k, w.seed);
      } else if (h->has_constraints()) {
        h->apply_velocity_constraints();
      }

      h->rebuild_neighbors();
      gmd::dev::zero_async(h->d_f, static_cast<size_t>(h->nall) * 3, h->stream,
                           "batch.init_zero_f");
      h->evaluate_potential_pre_qmmm(/*ago=*/0, /*need_e=*/true, /*need_v=*/false, w.pe, w.vir6,
                                     w.img_alpha);
      qm_inputs[b] = {&h->qmmm.qm_all_z,    &h->h_qmmm_qm_x,        &h->h_qmmm_mm_x,
                      &h->h_qmmm_mm_q,      &h->h_qmmm_shift_ha,    &h->h_qmmm_resp_ha,
                      h->qmmm.gqc_charge(), h->qmmm.gqc_multiplicity()};
    }

    // Prepare ONE persistent warm-started GenerativeQC GFN2-xTB batch across all B windows.
    gmd::qmmm::GenerativeQcBatchSession session(*handles[0]->qmmm.gqc_driver(), qm_inputs);
    session.eval(qm_inputs, qm_outputs);

    for (int32_t b = 0; b < B; ++b) {
      auto& w = ws[b];
      w.h->evaluate_potential_post_qmmm(/*need_e=*/true, /*need_v=*/false, &qm_outputs[b],
                                        w.img_alpha, w.pe, w.vir6);
      w.ke = w.h->compute_ke_sync();
      w.temp = 2.0 * w.ke / (static_cast<double>(w.ndof) * gmd::kBoltzEv);
    }

    // 2. Lockstep Velocity-Verlet MD loop with ONE batched GPU QM/MM solve per step.
    auto t_prod_start = std::chrono::steady_clock::now();
    const int64_t total_steps = warmup + steps;
    for (int64_t step = 1; step <= total_steps; ++step) {
      if (step == warmup + 1) {
        for (int32_t b = 0; b < B; ++b) {
          gmd::dev::sync_stream(ws[b].h->stream, "batch.warmup_sync");
          ws[b].rebuilds = 0;
        }
        t_prod_start = std::chrono::steady_clock::now();
      }
      const bool in_prod = (step > warmup);
      const int64_t prod_step = in_prod ? (step - warmup) : 0;

      // Phase A+B+C1: Verlet half-step 1 + constraints + neighbor check + MM/PME/DPRc + APCE pre-stage.
      std::vector<uint8_t> need_thermo_v(B, 0u);
      std::vector<uint8_t> need_traj_v(B, 0u);
      std::vector<uint8_t> need_e_v(B, 0u);
      for (int32_t b = 0; b < B; ++b) {
        auto& w = ws[b];
        auto* h = w.h;
        const bool need_thermo =
            ((stages[b].thermo_every > 0) &&
             ((in_prod && (prod_step % stages[b].thermo_every == 0 || prod_step == steps)) ||
              (!in_prod && step == warmup))) ||
            (in_prod && prod_step == steps);
        const bool need_traj =
            (w.traj != nullptr) && in_prod && (prod_step % stages[b].traj_every == 0);
        const bool need_e = need_thermo || need_traj;
        need_thermo_v[b] = need_thermo ? 1u : 0u;
        need_traj_v[b] = need_traj ? 1u : 0u;
        need_e_v[b] = need_e ? 1u : 0u;

        const bool has_cons = h->has_constraints();
        if (has_cons) {
          gmd::dev::copy_d2d_async(h->d_x_prev, h->d_x, static_cast<size_t>(h->nlocal) * 3,
                                   h->stream, "batch.x_prev");
        }
        GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half1(
            h->nlocal, dt_ps, half_dt_ftm2v, w.half_skin_sq, nullptr, h->d_inv_mass, h->d_f,
            h->d_x_hold, h->d_x, h->d_v, nullptr, has_cons ? nullptr : h->d_need_rebuild, nullptr,
            h->stream));
        if (has_cons) {
          h->apply_position_constraints(/*update_vel=*/true, dt_ps, /*need_v=*/false);
          GMD_CUDA_TRY(gmd::compiled_ops::launch_check_skin_rebuild_dense(
              h->nlocal, w.half_skin_sq, h->d_inv_mass, h->d_x_hold, h->d_x, h->d_need_rebuild,
              nullptr, nullptr, nullptr, static_cast<uint32_t>(w.blk_n), 256u, 0, h->stream));
        }

        bool do_rebuild = false;
        if (h->skin <= 0.0) {
          do_rebuild = true;
        } else if (step % check_every == 0) {
          gmd::dev::copy_d2h_async(h->h_need_rebuild, h->d_need_rebuild, 1, h->stream,
                                   "batch.skin");
          gmd::dev::sync_stream(h->stream, "batch.skin_sync");
          do_rebuild = (*h->h_need_rebuild != 0);
        }

        if (do_rebuild) {
          h->rebuild_neighbors();
          gmd::dev::zero_async(h->d_f, static_cast<size_t>(h->nall) * 3, h->stream,
                               "batch.rb_zero_f");
          w.ago = 0;
          ++w.rebuilds;
        } else {
          h->sync_vsites_and_ghosts_before_eval();
          ++w.ago;
        }

        h->evaluate_potential_pre_qmmm(w.ago, need_e, /*need_v=*/false, w.pe, w.vir6, w.img_alpha);
      }

      // Phase C2: ONE batched GPU GFN2-xTB QM/MM solve across all B windows.
      session.eval(qm_inputs, qm_outputs);

      // Phase C3+D+E: Post-QM/MM + vsite projection + Verlet half-step 2 + thermostat.
      for (int32_t b = 0; b < B; ++b) {
        auto& w = ws[b];
        auto* h = w.h;
        const bool need_e = (need_e_v[b] != 0u);
        const bool need_thermo = (need_thermo_v[b] != 0u);
        const bool need_traj = (need_traj_v[b] != 0u);
        const bool has_cons = h->has_constraints();

        h->evaluate_potential_post_qmmm(need_e, /*need_v=*/false, &qm_outputs[b], w.img_alpha, w.pe,
                                        w.vir6);

        GMD_CUDA_TRY(gmd::compiled_loops::launch_verlet_half2(
            h->nlocal, half_dt_ftm2v, h->d_inv_mass, h->d_f, h->d_v, h->stream));
        if (has_cons) h->apply_velocity_constraints();

        if (use_langevin) {
          GMD_CUDA_TRY(gmd::compiled_loops::launch_langevin(
              h->nlocal, w.lang_c1, w.lang_c2_base,
              w.seed ^ (static_cast<uint64_t>(step) * 0x517cc1b727220a95ULL), nullptr,
              h->d_inv_mass, h->d_v, h->stream));
          if (has_cons) h->apply_velocity_constraints();
        } else if (use_csvr) {
          const double ke_now = h->compute_ke_sync();
          const double alpha =
              gmd::bussi_csvr_alpha(ke_now, w.target_ke, w.ndof, w.dt_over_tau, w.rng);
          GMD_CUDA_TRY(gmd::compiled_loops::launch_scale_velocities(h->nlocal, alpha, nullptr,
                                                                    h->d_v, h->stream));
        }

        if (need_traj) {
          if (w.h_traj_x.empty()) {
            w.h_traj_x.resize(static_cast<size_t>(h->nlocal) * 3);
            w.h_traj_v.resize(static_cast<size_t>(h->nlocal) * 3);
          }
          gmd::dev::copy_d2h_async(w.h_traj_x.data(), h->d_x, w.h_traj_x.size(), h->stream,
                                   "batch.traj_x");
          gmd::dev::copy_d2h_async(w.h_traj_v.data(), h->d_v, w.h_traj_v.size(), h->stream,
                                   "batch.traj_v");
          gmd::dev::sync_stream(h->stream, "batch.traj_sync");
          w.traj->write_frame(prod_step, static_cast<double>(prod_step) * dt_fs, w.pe, h->lo,
                              h->box, h->pbc, h->species_names, h->h_atom_species,
                              w.h_traj_x.data(), w.h_traj_v.data(), h->tilt);
        }

        if (need_thermo) {
          const double ke = h->compute_ke_sync();
          const double etot = w.pe + ke;
          w.ke = ke;
          w.temp = 2.0 * ke / (static_cast<double>(w.ndof) * gmd::kBoltzEv);
          if (in_prod) {
            w.prod_etot_min = std::min(w.prod_etot_min, etot);
            w.prod_etot_max = std::max(w.prod_etot_max, etot);
            ++w.prod_thermo_samples;
          }
        }
      }
    }

    for (int32_t b = 0; b < B; ++b) {
      gmd::dev::sync_stream(ws[b].h->stream, "batch.final_sync");
    }
    const double wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_prod_start).count();
    const double ms_step = (steps > 0) ? (wall_s * 1000.0 / static_cast<double>(steps)) : 0.0;
    const double ns_day =
        (wall_s > 0.0 && steps > 0)
            ? (static_cast<double>(steps) * dt_fs * 1e-6 * 86400.0 / wall_s)
            : 0.0;

    if (out_results) {
      for (int32_t b = 0; b < B; ++b) {
        auto& w = ws[b];
        auto* h = w.h;
        const int32_t n_real = std::max<int32_t>(1, h->nlocal - h->n_vsites);
        gmd_stage_result_t r{};
        r.steps_completed = steps;
        r.rebuilds = w.rebuilds;
        r.wall_seconds = wall_s;
        r.ms_per_step = ms_step;
        r.ns_per_day = ns_day;
        r.final_pe_ev = w.pe;
        r.final_ke_ev = w.ke;
        r.final_temp_k = w.temp;
        r.final_volume_ang3 = h->cell.volume();
        r.nve_drift_mev_per_atom =
            (w.prod_thermo_samples >= 2)
                ? ((w.prod_etot_max - w.prod_etot_min) / static_cast<double>(n_real) * 1000.0)
                : 0.0;
        for (int a = 0; a < 3; ++a) {
          r.final_box_ang[a] = h->box[a];
          r.final_tilt_ang[a] = h->tilt[a];
        }
        out_results[b] = r;
      }
    }
    return 0;
  } catch (const std::exception& ex) {
    gmd::last_global_error() = ex.what();
    if (handles && handles[0]) handles[0]->last_error = ex.what();
    return 1;
  }
}

}  // namespace gmd

#endif  // GMD_HAS_GPU
