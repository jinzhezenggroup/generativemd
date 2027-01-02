// SPDX-License-Identifier: GPL-3.0-or-later
// Declarative TOML workflow runner (`gmd_run_toml_file*`), compiled as pure C++17.

#include "generativemd/gmd_c_api.h"

#include "gmd_comm.hpp"
#include "gmd_formats.hpp"
#include "gmd_internal.hpp"
#include "gmd_toml.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string resolve_rel_path(const std::string& base_dir, const std::string& p) {
  if (p.empty() || p[0] == '/') return p;
  if (base_dir.empty()) return p;
  return base_dir + "/" + p;
}

}  // namespace

extern "C" {

int32_t gmd_run_toml_file(const char* toml_path, int32_t verbose) {
  return gmd_run_toml_file_dist(toml_path, nullptr, verbose);
}

int32_t gmd_run_toml_file_dist(const char* toml_path, gmd_comm_handle_t ext_comm, int32_t verbose) {
  if (!toml_path || !toml_path[0]) {
    gmd::last_global_error() = "Empty TOML config path";
    return 1;
  }
  try {
    const std::string tpath(toml_path);
    std::string base_dir;
    auto slash = tpath.find_last_of("/\\");
    if (slash != std::string::npos) base_dir = tpath.substr(0, slash);

    gmd::TomlDocument doc = gmd::parse_toml_file(tpath);
    const auto& sys_tbl = doc.tables["system"];
    const auto& pot_tbl = doc.tables["potential"];

    auto get_str = [&](const gmd::TomlTable& tb, std::initializer_list<const char*> keys,
                       const std::string& def = "") {
      for (const char* k : keys) {
        auto it = tb.find(k);
        if (it != tb.end() && it->second.kind == gmd::TomlValue::kString) return it->second.s;
      }
      return def;
    };

    std::string struct_file = get_str(sys_tbl, {"file", "structure", "data", "coordinates"});
    if (struct_file.empty()) {
      throw std::runtime_error("[system] in " + tpath + " must specify `file` or `structure`");
    }
    struct_file = resolve_rel_path(base_dir, struct_file);
    std::string topo_file = resolve_rel_path(base_dir, get_str(sys_tbl, {"topology", "top", "prmtop"}));
    std::string fmt_hint = get_str(sys_tbl, {"format"});

    std::vector<std::string> elems;
    if (auto it = sys_tbl.find("elements"); it != sys_tbl.end() &&
                                            it->second.kind == gmd::TomlValue::kArray) {
      for (const auto& v : it->second.arr) elems.push_back(v.as_string());
    }

    gmd::SystemData sdata = gmd::load_system_auto(struct_file, topo_file, elems, fmt_hint);
    if (auto it = sys_tbl.find("pbc"); it != sys_tbl.end()) {
      if (it->second.kind == gmd::TomlValue::kBool) {
        sdata.pbc[0] = sdata.pbc[1] = sdata.pbc[2] = it->second.b ? 1 : 0;
      } else if (it->second.kind == gmd::TomlValue::kArray && it->second.arr.size() == 3) {
        for (int a = 0; a < 3; ++a) sdata.pbc[a] = it->second.arr[a].as_bool(true) ? 1 : 0;
      }
    }
    if (auto it = sys_tbl.find("box");
        it != sys_tbl.end() && it->second.kind == gmd::TomlValue::kArray) {
      if (it->second.arr.size() == 3) {
        for (int a = 0; a < 3; ++a) sdata.box[a] = it->second.arr[a].as_float(sdata.box[a]);
      } else if (it->second.arr.size() == 6) {
        for (int a = 0; a < 3; ++a) sdata.box[a] = it->second.arr[a].as_float(sdata.box[a]);
        for (int a = 0; a < 3; ++a) sdata.tilt[a] = it->second.arr[3 + a].as_float(0.0);
      }
    }
    if (auto it = sys_tbl.find("tilt");
        it != sys_tbl.end() && it->second.kind == gmd::TomlValue::kArray &&
        it->second.arr.size() == 3) {
      for (int a = 0; a < 3; ++a) sdata.tilt[a] = it->second.arr[a].as_float(0.0);
    }
    if (auto it = sys_tbl.find("cell");
        it != sys_tbl.end() && it->second.kind == gmd::TomlValue::kArray &&
        it->second.arr.size() == 3) {
      double lat[3][3] = {};
      bool ok = true;
      for (int r = 0; r < 3; ++r) {
        if (it->second.arr[r].kind != gmd::TomlValue::kArray ||
            it->second.arr[r].arr.size() != 3) {
          ok = false;
          break;
        }
        for (int c = 0; c < 3; ++c) lat[r][c] = it->second.arr[r].arr[c].as_float(0.0);
      }
      if (ok) {
        double rot[3][3] = {};
        if (gmd::canonicalize_lattice_rows(lat, sdata.box, sdata.tilt, rot)) {
          auto apply_r = [&](double v[3]) {
            const double x0 = v[0], y0 = v[1], z0 = v[2];
            v[0] = rot[0][0] * x0 + rot[0][1] * y0 + rot[0][2] * z0;
            v[1] = rot[1][0] * x0 + rot[1][1] * y0 + rot[1][2] * z0;
            v[2] = rot[2][0] * x0 + rot[2][1] * y0 + rot[2][2] * z0;
          };
          apply_r(sdata.lo);
          for (int32_t i = 0; i < sdata.n_atoms; ++i) {
            apply_r(&sdata.positions[3 * i]);
            if (!sdata.velocities.empty()) apply_r(&sdata.velocities[3 * i]);
          }
        }
      }
    }

    // Build potential descriptor.
    std::vector<std::string> so_paths;
    std::string single_so = get_str(pot_tbl, {"bundle", "model", "so"});
    if (!single_so.empty()) so_paths.push_back(resolve_rel_path(base_dir, single_so));
    if (auto it = pot_tbl.find("models");
        it != pot_tbl.end() && it->second.kind == gmd::TomlValue::kArray) {
      for (const auto& v : it->second.arr) {
        if (!v.s.empty()) so_paths.push_back(resolve_rel_path(base_dir, v.s));
      }
    }
    std::string wpath = resolve_rel_path(base_dir, get_str(pot_tbl, {"weights"}));
    std::vector<gmd_model_bundle_t> c_models(so_paths.size());
    for (size_t m = 0; m < so_paths.size(); ++m) {
      c_models[m].so_path = so_paths[m].c_str();
      c_models[m].weights_path = (m == 0 && !wpath.empty()) ? wpath.c_str() : nullptr;
    }

    if (auto it = pot_tbl.find("nb_rcut"); it != pot_tbl.end()) {
      sdata.nb_rcut_ang = it->second.as_float(sdata.nb_rcut_ang);
    }
    if (auto it = pot_tbl.find("coul_alpha"); it != pot_tbl.end()) {
      sdata.coul_alpha = it->second.as_float(sdata.coul_alpha);
    }
    if (auto it = pot_tbl.find("nonbonded"); it != pot_tbl.end()) {
      sdata.enable_nonbonded = it->second.as_bool(sdata.enable_nonbonded);
    }
    const std::string cons_mode = get_str(pot_tbl, {"constraints", "constraint"}, "");
    if (!cons_mode.empty()) {
      gmd::apply_topology_constraints(sdata, cons_mode);
    }

    std::vector<const char*> sp_ptrs(sdata.species_names.size());
    for (size_t s = 0; s < sdata.species_names.size(); ++s) {
      sp_ptrs[s] = sdata.species_names[s].c_str();
    }
    gmd_system_desc_t c_sys{};
    c_sys.n_atoms = sdata.n_atoms;
    c_sys.n_species = static_cast<int32_t>(sp_ptrs.size());
    c_sys.species_names = sp_ptrs.data();
    c_sys.atom_species = sdata.atom_species.data();
    c_sys.masses = sdata.masses.data();
    c_sys.positions = sdata.positions.data();
    c_sys.velocities = sdata.velocities.empty() ? nullptr : sdata.velocities.data();
    c_sys.atom_ids = sdata.atom_ids.data();
    for (int a = 0; a < 3; ++a) {
      c_sys.lo[a] = sdata.lo[a];
      c_sys.box[a] = sdata.box[a];
      c_sys.tilt[a] = sdata.tilt[a];
      c_sys.pbc[a] = sdata.pbc[a];
    }

    gmd_topology_desc_t c_topo{};
    if (sdata.has_topology) {
      c_topo.n_bonds = static_cast<int32_t>(sdata.bond_atoms.size() / 2);
      c_topo.bond_atoms = sdata.bond_atoms.data();
      c_topo.bond_params = sdata.bond_params.data();
      c_topo.n_angles = static_cast<int32_t>(sdata.angle_atoms.size() / 3);
      c_topo.angle_atoms = sdata.angle_atoms.data();
      c_topo.angle_params = sdata.angle_params.data();
      c_topo.n_dihedrals = static_cast<int32_t>(sdata.dihedral_atoms.size() / 4);
      c_topo.dihedral_atoms = sdata.dihedral_atoms.data();
      c_topo.dihedral_params = sdata.dihedral_params.data();
      c_topo.enable_nonbonded = sdata.enable_nonbonded ? 1 : 0;
      c_topo.nb_rcut_ang = sdata.nb_rcut_ang;
      c_topo.coul_alpha = sdata.coul_alpha;
      c_topo.comb_rule = sdata.comb_rule;
      c_topo.charges = sdata.charges.empty() ? nullptr : sdata.charges.data();
      c_topo.sigma = sdata.sigma.empty() ? nullptr : sdata.sigma.data();
      c_topo.epsilon = sdata.epsilon.empty() ? nullptr : sdata.epsilon.data();
      c_topo.n_exclusions = static_cast<int32_t>(sdata.excl_pairs.size() / 2);
      c_topo.excl_pairs = sdata.excl_pairs.data();
      c_topo.n_pairs14 = static_cast<int32_t>(sdata.pairs14_atoms.size() / 2);
      c_topo.pairs14_atoms = sdata.pairs14_atoms.data();
      c_topo.pairs14_scales = sdata.pairs14_scales.data();
      std::string cm = gmd::fmt_detail::to_lower(get_str(pot_tbl, {"coul_method", "coulomb"}, "dsf"));
      c_topo.coul_method = (cm == "pme" || cm == "ewald") ? GMD_COUL_PME : GMD_COUL_DSF;
      if (auto it = pot_tbl.find("pme_grid_spacing"); it != pot_tbl.end()) {
        c_topo.pme_grid_spacing = it->second.as_float(1.0);
      }
      if (auto it = pot_tbl.find("disp_lrc"); it != pot_tbl.end()) {
        c_topo.disp_lrc = it->second.as_bool(false) ? 1 : 0;
      }
      const std::string ljf = gmd::fmt_detail::to_lower(get_str(pot_tbl, {"lj_form"}, "12-6"));
      c_topo.lj_form = (ljf == "9-6" || ljf == "9_6" || ljf == "class2") ? GMD_LJ_9_6 : GMD_LJ_12_6;
      const std::string crule = gmd::fmt_detail::to_lower(get_str(pot_tbl, {"comb_rule"}, ""));
      if (crule == "sixthpower" || crule == "sixth-power" || crule == "class2") {
        c_topo.comb_rule = GMD_COMB_RULE_SIXTHPOWER;
      } else if (crule == "geometric") {
        c_topo.comb_rule = GMD_COMB_RULE_GEOMETRIC;
      }
      c_topo.n_urey_bradley = static_cast<int32_t>(sdata.ub_atoms.size() / 2);
      c_topo.ub_atoms = sdata.ub_atoms.empty() ? nullptr : sdata.ub_atoms.data();
      c_topo.ub_params = sdata.ub_params.empty() ? nullptr : sdata.ub_params.data();
      c_topo.n_impropers = static_cast<int32_t>(sdata.improper_atoms.size() / 4);
      c_topo.improper_atoms = sdata.improper_atoms.empty() ? nullptr : sdata.improper_atoms.data();
      c_topo.improper_params =
          sdata.improper_params.empty() ? nullptr : sdata.improper_params.data();
      c_topo.n_cmaps = static_cast<int32_t>(sdata.cmap_atoms.size() / 9);
      c_topo.n_cmap_tables = sdata.n_cmap_tables;
      c_topo.cmap_grid_dim = sdata.cmap_grid_dim;
      c_topo.cmap_atoms = sdata.cmap_atoms.empty() ? nullptr : sdata.cmap_atoms.data();
      c_topo.cmap_tables = sdata.cmap_tables.empty() ? nullptr : sdata.cmap_tables.data();
      c_topo.n_lj_types = sdata.n_lj_types;
      c_topo.atom_lj_types = sdata.atom_lj_types.empty() ? nullptr : sdata.atom_lj_types.data();
      c_topo.lj_sigma_table = sdata.lj_sigma_table.empty() ? nullptr : sdata.lj_sigma_table.data();
      c_topo.lj_epsilon_table =
          sdata.lj_epsilon_table.empty() ? nullptr : sdata.lj_epsilon_table.data();
      c_topo.n_settle = static_cast<int32_t>(sdata.settle_atoms.size() / 3);
      c_topo.settle_atoms = sdata.settle_atoms.empty() ? nullptr : sdata.settle_atoms.data();
      c_topo.settle_params = sdata.settle_params.empty() ? nullptr : sdata.settle_params.data();
      c_topo.n_constraints = static_cast<int32_t>(sdata.constraint_dists.size());
      c_topo.constraint_atoms =
          sdata.constraint_atoms.empty() ? nullptr : sdata.constraint_atoms.data();
      c_topo.constraint_dists =
          sdata.constraint_dists.empty() ? nullptr : sdata.constraint_dists.data();
    }

    gmd_potential_desc_t c_pot{};
    c_pot.n_models = static_cast<int32_t>(c_models.size());
    c_pot.models = c_models.empty() ? nullptr : c_models.data();
    c_pot.topology = sdata.has_topology ? &c_topo : nullptr;
    c_pot.skin_ang = 1.0;
    if (auto it = pot_tbl.find("skin"); it != pot_tbl.end()) {
      c_pot.skin_ang = it->second.as_float(1.0);
    }

    const auto& exec_tbl = doc.tables["execution"];
    std::string dev_backend = get_str(exec_tbl, {"device", "backend"},
                                      get_str(sys_tbl, {"device", "backend"}, "auto"));
    int32_t num_threads = 0;
    if (auto it = exec_tbl.find("threads"); it != exec_tbl.end()) {
      num_threads = static_cast<int32_t>(it->second.as_int(0));
    } else if (auto it2 = sys_tbl.find("threads"); it2 != sys_tbl.end()) {
      num_threads = static_cast<int32_t>(it2->second.as_int(0));
    }
    std::vector<int32_t> gpu_ids;
    if (auto it = exec_tbl.find("gpus");
        it != exec_tbl.end() && it->second.kind == gmd::TomlValue::kArray) {
      for (const auto& v : it->second.arr) gpu_ids.push_back(static_cast<int32_t>(v.as_int(0)));
    }

    // Optional `[distributed]` / `[execution]` multi-node settings
    const auto& dist_tbl = doc.tables["distributed"];
    std::string dist_mode =
        get_str(dist_tbl, {"backend", "mode"}, get_str(exec_tbl, {"distributed"}, "auto"));
    int32_t dd_grid[3] = {0, 0, 0};
    if (auto it = dist_tbl.find("grid");
        it != dist_tbl.end() && it->second.kind == gmd::TomlValue::kArray &&
        it->second.arr.size() == 3) {
      for (int k = 0; k < 3; ++k) dd_grid[k] = static_cast<int32_t>(it->second.arr[k].as_int(0));
    } else if (auto it2 = exec_tbl.find("grid");
               it2 != exec_tbl.end() && it2->second.kind == gmd::TomlValue::kArray &&
               it2->second.arr.size() == 3) {
      for (int k = 0; k < 3; ++k) dd_grid[k] = static_cast<int32_t>(it2->second.arr[k].as_int(0));
    }
    int32_t halo_layers = 1;
    if (auto it = dist_tbl.find("halo_layers"); it != dist_tbl.end()) {
      halo_layers = static_cast<int32_t>(it->second.as_int(1));
    } else if (auto it2 = exec_tbl.find("halo_layers"); it2 != exec_tbl.end()) {
      halo_layers = static_cast<int32_t>(it2->second.as_int(1));
    }

    gmd_comm_handle_t owned_comm = nullptr;
    gmd_comm_handle_t active_comm = ext_comm;
    if (!active_comm) {
      gmd_comm_desc_t cd{};
      cd.backend = dist_mode.c_str();
      cd.rank = -1;
      cd.world_size = 0;
      cd.local_rank = -1;
      if (gmd_comm_create(&cd, &owned_comm) != 0) {
        throw std::runtime_error(gmd_comm_last_error(nullptr));
      }
      active_comm = owned_comm;
    }
    std::unique_ptr<gmd_comm_t, void (*)(gmd_comm_handle_t)> comm_guard(owned_comm,
                                                                        gmd_comm_destroy);
    const int32_t comm_size = gmd_comm_size(active_comm);
    const int32_t comm_rank = gmd_comm_rank(active_comm);
    if (comm_rank != 0) verbose = 0;

    bool has_non_pimd_stage = false;
    for (const auto& st_chk : doc.table_arrays["stage"]) {
      const std::string el =
          gmd::fmt_detail::to_lower(get_str(st_chk, {"ensemble", "mode"}, "nve"));
      if (el != "pimd" && el != "rpmd" && el != "trpmd" && el != "cmd") {
        has_non_pimd_stage = true;
        break;
      }
    }

    gmd_exec_options_t ex_opts{};
    ex_opts.backend = dev_backend.c_str();
    ex_opts.num_threads = num_threads;
    ex_opts.device_id =
        gpu_ids.empty() ? (comm_size > 1 ? gmd_comm_local_rank(active_comm) : 0)
                        : gpu_ids[gmd_comm_local_rank(active_comm) % gpu_ids.size()];

    gmd_engine_handle_t eng = nullptr;
    gmd_dd_engine_handle_t dd_eng = nullptr;
    gmd_dist_dd_handle_t dist_dd_eng = nullptr;
    if ((comm_size > 1 || dd_grid[0] > 0) && has_non_pimd_stage) {
      gmd_dist_dd_desc_t ddd{};
      ddd.backend = dev_backend.c_str();
      ddd.device_id =
          gpu_ids.empty() ? -1 : gpu_ids[gmd_comm_local_rank(active_comm) % gpu_ids.size()];
      ddd.num_threads = num_threads;
      ddd.grid[0] = dd_grid[0];
      ddd.grid[1] = dd_grid[1];
      ddd.grid[2] = dd_grid[2];
      ddd.halo_layers = halo_layers;
      if (gmd_dist_dd_create(&c_sys, &c_pot, active_comm, &ddd, &dist_dd_eng) != 0) {
        throw std::runtime_error(gmd_dist_dd_last_error(nullptr));
      }
    } else if (gpu_ids.size() >= 2 && comm_size <= 1) {
      if (gmd_dd_engine_create(&c_sys, &c_pot, static_cast<int32_t>(gpu_ids.size()),
                               gpu_ids.data(), &dd_eng) != 0) {
        throw std::runtime_error(gmd_dd_engine_last_error(nullptr));
      }
    } else if (has_non_pimd_stage) {
      if (gmd_engine_create_ex(&c_sys, &c_pot, &ex_opts, &eng) != 0) {
        throw std::runtime_error(gmd_engine_last_error(nullptr));
      }
    }
    std::unique_ptr<gmd_engine_t, void (*)(gmd_engine_handle_t)> guard(eng, gmd_engine_destroy);
    std::unique_ptr<gmd_dd_engine_t, void (*)(gmd_dd_engine_handle_t)> dd_guard(
        dd_eng, gmd_dd_engine_destroy);
    std::unique_ptr<gmd_dist_dd_t, void (*)(gmd_dist_dd_handle_t)> dist_dd_guard(
        dist_dd_eng, gmd_dist_dd_destroy);

    const auto& stages = doc.table_arrays["stage"];
    if (stages.empty()) {
      throw std::runtime_error("TOML config " + tpath + " contains no [[stage]] blocks");
    }

    bool first_md_stage = true;
    for (size_t idx = 0; idx < stages.size(); ++idx) {
      const auto& st = stages[idx];
      auto get_num = [&](std::initializer_list<const char*> keys, double def) {
        for (const char* k : keys) {
          auto it = st.find(k);
          if (it != st.end()) return it->second.as_float(def);
        }
        return def;
      };
      auto get_i64 = [&](std::initializer_list<const char*> keys, int64_t def) {
        for (const char* k : keys) {
          auto it = st.find(k);
          if (it != st.end()) return it->second.as_int(def);
        }
        return def;
      };

      std::string name = get_str(st, {"name"}, "stage_" + std::to_string(idx + 1));
      std::string ens = get_str(st, {"ensemble", "mode"}, "nve");
      std::string traj_file = get_str(st, {"traj", "traj_file"});
      int64_t traj_every = get_i64({"traj_every"}, 0);
      if (auto it = st.find("dump");
          it != st.end() && it->second.kind == gmd::TomlValue::kInlineTable) {
        auto fit = it->second.tbl.find("file");
        if (fit != it->second.tbl.end()) traj_file = fit->second.as_string();
        auto eit = it->second.tbl.find("every");
        if (eit != it->second.tbl.end()) traj_every = eit->second.as_int(100);
      }
      if (!traj_file.empty()) {
        traj_file = resolve_rel_path(base_dir, traj_file);
        if (traj_every <= 0) traj_every = 100;
      }
      std::string dump_f = resolve_rel_path(base_dir, get_str(st, {"dump_forces"}));

      gmd_stage_desc_t sd{};
      sd.name = name.c_str();
      sd.ensemble = ens.c_str();
      sd.steps = get_i64({"steps"}, 100);
      sd.warmup = get_i64({"warmup"}, 0);
      sd.dt_fs = get_num({"dt_fs", "dt"}, 0.5);
      sd.temp_k = get_num({"temp", "temp_k"}, 300.0);
      sd.tau_fs = get_num({"tau_fs", "tau"}, 100.0);

      // Default velocity initialization: first MD stage draws Maxwell-Boltzmann at temp_k
      // if input file had no velocities; subsequent stages preserve live GPU velocities!
      double default_init_t = -1.0;
      const std::string ens_low_min = gmd::fmt_detail::to_lower(ens);
      const bool is_min = (ens_low_min == "minimize" || ens_low_min == "min" ||
                           ens_low_min == "fire" || ens_low_min == "cg" ||
                           ens_low_min == "lbfgs" || ens_low_min == "l-bfgs" ||
                           ens_low_min == "minimize_cg" || ens_low_min == "minimize_lbfgs");
      if (!is_min && first_md_stage) {
        if (sdata.velocities.empty()) default_init_t = sd.temp_k;
        first_md_stage = false;
      }
      sd.init_temp_k = get_num({"init_temp", "init_temp_k"}, default_init_t);
      if (auto it = st.find("zero_vel"); it != st.end() && it->second.as_bool(false)) {
        sd.init_temp_k = 0.0;
      }
      sd.press_bar = get_num({"press_bar", "pressure"}, is_min ? 0.0 : 1.0);
      sd.barostat_mode = GMD_BARO_ISOTROPIC;
      {
        const std::string bmode =
            gmd::fmt_detail::to_lower(get_str(st, {"barostat_mode", "coupling"}, "isotropic"));
        if (bmode == "semiisotropic" || bmode == "semi-isotropic" || bmode == "semi") {
          sd.barostat_mode = GMD_BARO_SEMIISOTROPIC;
        } else if (bmode == "anisotropic" || bmode == "aniso") {
          sd.barostat_mode = GMD_BARO_ANISOTROPIC;
        } else if (bmode == "triclinic" || bmode == "tri") {
          sd.barostat_mode = GMD_BARO_TRICLINIC;
        }
      }
      for (const char* pk : {"pressure", "press_bar"}) {
        auto it = st.find(pk);
        if (it != st.end() && it->second.kind == gmd::TomlValue::kArray) {
          const auto& arr = it->second.arr;
          sd.has_press_tensor = 1;
          if (arr.size() == 2) {
            const double pxy = arr[0].as_float(1.0), pz = arr[1].as_float(1.0);
            sd.press_target6_bar[0] = pxy;
            sd.press_target6_bar[1] = pxy;
            sd.press_target6_bar[2] = pz;
            sd.press_bar = (2.0 * pxy + pz) / 3.0;
          } else if (arr.size() == 3) {
            for (int a = 0; a < 3; ++a) sd.press_target6_bar[a] = arr[a].as_float(1.0);
            sd.press_bar =
                (sd.press_target6_bar[0] + sd.press_target6_bar[1] + sd.press_target6_bar[2]) / 3.0;
          } else if (arr.size() == 6) {
            for (int a = 0; a < 6; ++a) sd.press_target6_bar[a] = arr[a].as_float(0.0);
            sd.press_bar =
                (sd.press_target6_bar[0] + sd.press_target6_bar[1] + sd.press_target6_bar[2]) / 3.0;
          }
          break;
        }
      }
      // Surface tension in TOML is specified in mN/m (1 mN/m = 100 bar*Angstrom).
      sd.surface_tension_bar_ang = get_num({"surface_tension"}, 0.0) * 100.0;
      sd.tau_p_fs = get_num({"tau_p_fs", "tau_p"}, 1000.0);
      sd.compressibility_bar_inv = get_num({"compressibility"}, 4.5e-5);
      sd.fmax_ev_ang = get_num({"fmax", "fmax_ev_ang"}, 0.05);
      sd.max_step_ang = get_num({"max_step"}, 0.10);
      const std::string min_style_s = get_str(st, {"min_style", "method"}, "");
      sd.min_style = min_style_s.empty() ? nullptr : min_style_s.c_str();
      sd.pmax_bar = get_num({"pmax_bar", "pmax"}, 1.0);
      sd.lbfgs_memory = static_cast<int32_t>(get_i64({"lbfgs_memory", "memory"}, 10));
      sd.relax_cell_couple = 0;
      if (auto it = st.find("relax_cell"); it != st.end()) {
        if (it->second.kind == gmd::TomlValue::kBool) {
          if (it->second.as_bool(false)) {
            sd.relax_cell_mask[0] = sd.relax_cell_mask[1] = sd.relax_cell_mask[2] = 1;
            sd.relax_cell_couple = 1;
          }
        } else if (it->second.kind == gmd::TomlValue::kString) {
          const std::string rc = gmd::fmt_detail::to_lower(it->second.as_string(""));
          if (rc.empty() || rc == "none" || rc == "false" || rc == "fixed") {
            // Fixed cell
          } else if (rc == "iso" || rc == "isotropic") {
            sd.relax_cell_mask[0] = sd.relax_cell_mask[1] = sd.relax_cell_mask[2] = 1;
            sd.relax_cell_couple = 1;
          } else if (rc == "aniso" || rc == "anisotropic") {
            sd.relax_cell_mask[0] = sd.relax_cell_mask[1] = sd.relax_cell_mask[2] = 1;
          } else if (rc == "xy") {
            sd.relax_cell_mask[0] = sd.relax_cell_mask[1] = 1;
            sd.relax_cell_couple = 2;
          } else if (rc == "z" || rc == "1d") {
            sd.relax_cell_mask[2] = 1;
          } else if (rc == "triclinic" || rc == "full") {
            for (int c = 0; c < 6; ++c) sd.relax_cell_mask[c] = 1;
          } else {
            throw std::runtime_error("Unknown TOML relax_cell preset '" + rc +
                                     "' (expected false, true, 'iso', 'aniso', 'xy', 'z', "
                                     "'triclinic', or a 3-/6-bool array)");
          }
        } else if (it->second.kind == gmd::TomlValue::kArray) {
          const auto& arr = it->second.arr;
          if (arr.size() != 3 && arr.size() != 6) {
            throw std::runtime_error("TOML relax_cell array must have length 3 or 6, got " +
                                     std::to_string(arr.size()));
          }
          for (size_t c = 0; c < arr.size(); ++c) {
            sd.relax_cell_mask[c] = arr[c].as_bool(false) ? 1 : 0;
          }
        } else {
          throw std::runtime_error("TOML relax_cell must be a bool, string preset, or 3-/6-bool array");
        }
      }
      {
        const std::string rc_c =
            gmd::fmt_detail::to_lower(get_str(st, {"relax_cell_couple", "couple"}, ""));
        if (rc_c == "iso" || rc_c == "isotropic") sd.relax_cell_couple = 1;
        else if (rc_c == "xy") sd.relax_cell_couple = 2;
        else if (rc_c == "aniso" || rc_c == "anisotropic" || rc_c == "none") sd.relax_cell_couple = 0;
        else if (!rc_c.empty()) {
          throw std::runtime_error("Unknown TOML relax_cell_couple '" + rc_c +
                                   "' (expected 'none', 'aniso', 'iso', or 'xy')");
        }
      }
      sd.seed = static_cast<uint64_t>(get_i64({"seed"}, 12345));
      sd.thermo_every = get_i64({"thermo_every", "thermo"}, 10);
      sd.check_every = get_i64({"check_every"}, 5);
      sd.compute_virial = 0;
      if (auto it = st.find("virial"); it != st.end() && it->second.as_bool(false)) {
        sd.compute_virial = 1;
      }
      sd.traj_path = traj_file.empty() ? nullptr : traj_file.c_str();
      sd.traj_every = traj_every;
      sd.traj_append = 0;
      sd.dump_forces_path = dump_f.empty() ? nullptr : dump_f.c_str();
      sd.verbose = verbose;
      sd.progress_every_steps = get_i64({"progress_every_steps", "progress_every"}, 0);

      if (gmd::fmt_detail::to_lower(ens) == "thermal_nemd" ||
          gmd::fmt_detail::to_lower(ens) == "nemd") {
        gmd_nemd_desc_t nd{};
        std::string ax_s = gmd::fmt_detail::to_lower(get_str(st, {"axis"}, "z"));
        nd.axis = (ax_s == "x") ? 0 : ((ax_s == "y") ? 1 : 2);
        std::string gm_s = gmd::fmt_detail::to_lower(get_str(st, {"geometry"}, "symmetric_periodic"));
        nd.geometry = (gm_s == "fixed_ends" || gm_s == "fixed")
                          ? GMD_NEMD_FIXED_ENDS
                          : GMD_NEMD_SYMMETRIC_PERIODIC;
        nd.dynamic_slabs = 0;
        if (auto it = st.find("dynamic_slabs"); it != st.end() && it->second.as_bool(false)) {
          nd.dynamic_slabs = 1;
        }
        nd.n_bins = static_cast<int32_t>(get_i64({"n_bins", "bins"}, 20));
        nd.bath_width_frac = get_num({"bath_width_frac", "bath_width"}, 0.10);
        nd.fix_width_frac = get_num({"fix_width_frac", "fix_width"}, 0.05);
        nd.temp_hot_k = get_num({"temp_hot", "temp_hot_k"}, 330.0);
        nd.temp_cold_k = get_num({"temp_cold", "temp_cold_k"}, 270.0);
        nd.tau_fs = get_num({"tau_fs", "tau"}, 50.0);
        nd.dt_fs = get_num({"dt_fs", "dt"}, 0.5);
        nd.warmup_steps = get_i64({"warmup", "warmup_steps"}, 0);
        nd.production_steps = get_i64({"steps", "production_steps"}, 1000);
        nd.sample_every = get_i64({"sample_every"}, 10);
        nd.check_every = get_i64({"check_every"}, 5);
        nd.seed = static_cast<uint64_t>(get_i64({"seed"}, 12345));
        nd.verbose = verbose;
        nd.progress_every_steps = get_i64({"progress_every_steps", "progress_every"}, 0);
        first_md_stage = false;

        std::vector<double> b_z(nd.n_bins), b_t(nd.n_bins), b_c(nd.n_bins);
        gmd_nemd_result_t nr{};
        if (gmd_engine_run_nemd(eng, &nd, b_z.data(), b_t.data(), b_c.data(),
                                nullptr, nullptr, nullptr, 0, &nr) != 0) {
          throw std::runtime_error(gmd_engine_last_error(eng));
        }
        continue;
      }

      const std::string ens_low = gmd::fmt_detail::to_lower(ens);
      if (ens_low == "pimd" || ens_low == "rpmd" || ens_low == "trpmd" || ens_low == "cmd") {
        // Sync latest positions from active engine into c_sys before starting ring-polymer stage
        std::vector<double> cur_xyz(static_cast<size_t>(sdata.n_atoms) * 3);
        if (dist_dd_eng) gmd_dist_dd_get_positions(dist_dd_eng, cur_xyz.data());
        else if (dd_eng) gmd_dd_engine_get_positions(dd_eng, cur_xyz.data());
        else if (eng) gmd_engine_get_positions(eng, cur_xyz.data());
        else std::memcpy(cur_xyz.data(), sdata.positions.data(), cur_xyz.size() * sizeof(double));
        c_sys.positions = cur_xyz.data();

        gmd_pimd_desc_t pd{};
        pd.n_beads = static_cast<int32_t>(get_i64({"n_beads", "beads"}, 16));
        pd.mode = (ens_low == "rpmd")
                      ? GMD_PIMD_RPMD
                      : ((ens_low == "trpmd")
                             ? GMD_PIMD_TRPMD
                             : ((ens_low == "cmd") ? GMD_PIMD_CMD : GMD_PIMD_THERMOSTATTED));
        pd.temp_k = sd.temp_k;
        pd.dt_fs = sd.dt_fs;
        pd.tau_centroid_fs = sd.tau_fs;
        pd.cmd_adiabatic_gamma = get_num({"cmd_gamma"}, 4.0);
        pd.pile_global_centroid = 1;
        pd.backend = dev_backend.c_str();
        pd.n_devices = static_cast<int32_t>(gpu_ids.size());
        pd.device_ids = gpu_ids.empty() ? nullptr : gpu_ids.data();
        pd.threads_per_bead = std::max(1, num_threads);
        pd.seed = sd.seed;

        gmd_pimd_handle_t pimd_h = nullptr;
        if (gmd_pimd_create_dist(&c_sys, &c_pot, &pd, (comm_size > 1 ? active_comm : nullptr),
                                 &pimd_h) != 0) {
          throw std::runtime_error(gmd_pimd_last_error(nullptr));
        }
        std::unique_ptr<gmd_pimd_t, void (*)(gmd_pimd_handle_t)> pimd_guard(
            pimd_h, gmd_pimd_destroy);
        gmd_pimd_result_t pr{};
        if (gmd_pimd_run(pimd_h, sd.warmup, sd.steps, std::max<int64_t>(1, sd.thermo_every),
                         sd.traj_path, sd.traj_every, nullptr, nullptr, nullptr,
                         nullptr, nullptr, nullptr, 0, verbose, &pr) != 0) {
          throw std::runtime_error(gmd_pimd_last_error(pimd_h));
        }
        gmd_pimd_get_centroid_positions(pimd_h, cur_xyz.data());
        if (dist_dd_eng) gmd_dist_dd_set_positions(dist_dd_eng, cur_xyz.data());
        else if (dd_eng) gmd_dd_engine_set_positions(dd_eng, cur_xyz.data());
        else if (eng) gmd_engine_set_positions(eng, cur_xyz.data());
        first_md_stage = false;
        continue;
      }

      gmd_stage_result_t sr{};
      if (dist_dd_eng) {
        if (gmd_dist_dd_run_stage(dist_dd_eng, &sd, &sr) != 0) {
          throw std::runtime_error(gmd_dist_dd_last_error(dist_dd_eng));
        }
      } else if (dd_eng) {
        if (gmd_dd_engine_run_stage(dd_eng, &sd, &sr) != 0) {
          throw std::runtime_error(gmd_dd_engine_last_error(dd_eng));
        }
      } else {
        if (gmd_engine_run_stage(eng, &sd, &sr) != 0) {
          throw std::runtime_error(gmd_engine_last_error(eng));
        }
      }
    }
    return 0;
  } catch (const std::exception& ex) {
    gmd::last_global_error() = ex.what();
    if (verbose) std::fprintf(stderr, "[gmd] Error: %s\n", ex.what());
    return 1;
  }
}

}  // extern "C"
