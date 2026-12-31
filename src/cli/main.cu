// SPDX-License-Identifier: GPL-3.0-or-later
// GenerativeMD (`gmd`) standalone HPC CLI.
//
// Supports two frontends over the exact same zero-dependency GPU-resident engine:
//   1. Declarative multi-stage TOML workflow:
//        gmd run sim.toml
//        gmd sim.toml
//   2. Direct command-line flags (with auto-format I/O):
//        gmd --model dpa4c_air_fp16.so --data water_1536.data --elements O,H --steps 500

#include "generativemd/gmd_c_api.h"
#include "gmd_formats.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
  std::printf(
      "GenerativeMD (gmd) - Compiler-Generated, GPU-Resident Molecular Dynamics\n\n"
      "Usage:\n"
      "  1) Declarative multi-stage TOML workflow (recommended for HPC batch runs):\n"
      "       %s run <config.toml>\n\n"
      "  2) Direct CLI run (supports .xyz/.extxyz, POSCAR, LAMMPS .data, GROMACS .gro/.top, AMBER .prmtop/.inpcrd):\n"
      "       %s [--model <model.so>] --data <structure> [options]\n\n"
      "Options:\n"
      "  --model <model.so>       Compiled GenerativeQC potential .so (optional if topology has FF)\n"
      "  --weights <file>         Optional weights .bin path (default: auto next to .so)\n"
      "  --data <file>            Structure file (.xyz, POSCAR, .data, .gro, .inpcrd)\n"
      "  --topology <file>        Optional topology file (GROMACS .top or AMBER .prmtop)\n"
      "  --elements <E1,E2,...>   Element symbols for LAMMPS atom types 1..N (e.g. O,H)\n"
      "  --ensemble <mode>        nve | nvt_csvr | nvt_langevin | npt_crescale | minimize\n"
      "  --thermostat <mode>      Alias: none (nve) | csvr | langevin\n"
      "  --steps <N>              Production MD / minimization steps (default: 100)\n"
      "  --warmup <W>             Warmup MD steps before timing (default: 0)\n"
      "  --dt <fs>                Timestep in fs (default: 0.5)\n"
      "  --skin <A>               Neighbor-list skin in Angstrom (default: 1.0)\n"
      "  --temp <K>               Target / initial temperature in K (default: 300.0)\n"
      "  --press <bar>            Target isotropic pressure in bar for npt_crescale (default: 1.0)\n"
      "  --tau <fs>               Thermostat relaxation time in fs (default: 100.0)\n"
      "  --fmax <eV/A>            FIRE minimization convergence threshold (default: 0.05)\n"
      "  --seed <S>               RNG seed (default: 12345)\n"
      "  --thermo <K>             Print thermo every K steps; 0 disables (default: 10)\n"
      "  --progress-every <K>     Print flushed progress/ETA every K steps; 0 disables (default: 0)\n"
      "  --check-every <K>        Check skin displacement every K steps (default: 5)\n"
      "  --traj <file>            Trajectory output (.extxyz, .xyz, or binary .dcd)\n"
      "  --traj-every <K>         Trajectory output stride in steps (default: 100)\n"
      "  --dump-forces <path>     Dump forces to text file (id fx fy fz)\n"
      "  --device <backend>       Execution backend: auto | cuda | cpu (default: auto)\n"
      "  --threads <N>            OpenMP CPU thread count when --device cpu (default: max cores)\n"
      "  --gpus <id0,id1,...>     Single-node multi-GPU DD device list (e.g. 0,1)\n"
      "  --dist <backend>         Multi-node distributed backend: auto | mpi | tcp | loopback\n"
      "  --dd-grid <Px,Py,Pz>     3D brick processor grid for distributed multi-node DD (default: auto)\n"
      "  --halo-layers <L>        Multi-hop ghost halo layers L (r_halo = L*rcut + skin, default: 1)\n"
      "  --pme                    Use Smooth Particle-Mesh Ewald (PME/Ewald) long-range Coulomb\n"
      "  --pme-spacing <A>        PME FFT mesh spacing in Angstrom (default: 1.0)\n"
      "  --disp-lrc               Enable analytical long-range LJ dispersion tail correction\n"
      "  --constraints <mode>     Rigid bond constraints: none | water | h-bonds | all-bonds\n"
      "  --virial                 Compute 6-component virial on thermo steps\n"
      "  --zero-vel               Initialize zero velocities\n",
      prog, prog);
}

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::istringstream iss(s);
  std::string item;
  while (std::getline(iss, item, ',')) {
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage(argv[0]);
    return 2;
  }

  std::string arg1 = argv[1];
  if (arg1 == "-h" || arg1 == "--help") {
    print_usage(argv[0]);
    return 0;
  }
  if (arg1 == "--version" || arg1 == "version") {
    std::printf("GenerativeMD (gmd) 0.2.1 (ABI v%u, CUDA=%s, MPI=%s)\n",
                gmd_api_version(), gmd_has_cuda() ? "enabled" : "cpu-only",
                gmd_comm_has_mpi() ? "enabled" : "tcp-only");
    return 0;
  }

  // Subcommand `gmd run sim.toml [--dist ...]` or direct `gmd sim.toml`
  if (arg1 == "run" ||
      (argc == 2 && gmd::fmt_detail::ends_with(gmd::fmt_detail::to_lower(arg1), ".toml"))) {
    const char* toml_file = nullptr;
    std::string dist_mode = "auto";
    if (arg1 == "run") {
      if (argc < 3) {
        std::fprintf(stderr, "Usage: %s run <config.toml> [--dist auto|mpi|tcp]\n", argv[0]);
        return 2;
      }
      toml_file = argv[2];
      for (int i = 3; i < argc; ++i) {
        if (std::string(argv[i]) == "--dist" && i + 1 < argc) dist_mode = argv[++i];
      }
    } else {
      toml_file = arg1.c_str();
    }
    gmd_comm_desc_t cd{};
    cd.backend = dist_mode.c_str();
    cd.rank = -1;
    cd.world_size = 0;
    cd.local_rank = -1;
    gmd_comm_handle_t comm = nullptr;
    if (gmd_comm_create(&cd, &comm) != 0) {
      std::fprintf(stderr, "[gmd] Distributed communicator init failed: %s\n",
                   gmd_comm_last_error(nullptr));
      return 1;
    }
    const int32_t rc =
        gmd_run_toml_file_dist(toml_file, comm, gmd_comm_rank(comm) == 0 ? 1 : 0);
    gmd_comm_destroy(comm);
    return rc;
  }

  // Direct flag-based CLI
  std::string model_so, weights_path, data_path, topo_path, traj_path, dump_forces;
  std::string ensemble;
  std::string thermostat = "none";
  std::string device_backend = "auto";
  std::string dist_backend = "auto";
  std::string constraints_mode;
  std::vector<std::string> elements;
  std::vector<int32_t> gpu_ids;
  int32_t dd_grid[3] = {0, 0, 0};
  int32_t halo_layers = 1;
  int32_t num_threads = 0;
  int64_t steps = 100, warmup = 0, thermo = 10, progress_every = 0, check_every = 5, traj_every = 100;
  double dt_fs = 0.5, skin = 1.0, temp_k = 300.0, press_bar = 1.0, tau_fs = 100.0, fmax = 0.05;
  double pme_spacing = 1.0;
  uint64_t seed = 12345;
  bool compute_virial = false, zero_vel = false, use_pme = false, disp_lrc = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need_val = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", name);
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model") model_so = need_val("--model");
    else if (a == "--weights") weights_path = need_val("--weights");
    else if (a == "--data" || a == "--structure") data_path = need_val(a.c_str());
    else if (a == "--topology" || a == "--top") topo_path = need_val(a.c_str());
    else if (a == "--elements") elements = split_csv(need_val("--elements"));
    else if (a == "--ensemble") ensemble = need_val("--ensemble");
    else if (a == "--thermostat") thermostat = need_val("--thermostat");
    else if (a == "--steps") steps = std::stoll(need_val("--steps"));
    else if (a == "--warmup") warmup = std::stoll(need_val("--warmup"));
    else if (a == "--dt") dt_fs = std::stod(need_val("--dt"));
    else if (a == "--skin") skin = std::stod(need_val("--skin"));
    else if (a == "--temp") temp_k = std::stod(need_val("--temp"));
    else if (a == "--press") press_bar = std::stod(need_val("--press"));
    else if (a == "--tau") tau_fs = std::stod(need_val("--tau"));
    else if (a == "--fmax") fmax = std::stod(need_val("--fmax"));
    else if (a == "--seed") seed = std::stoull(need_val("--seed"));
    else if (a == "--thermo") thermo = std::stoll(need_val("--thermo"));
    else if (a == "--progress-every" || a == "--progress-every-steps") progress_every = std::stoll(need_val(a.c_str()));
    else if (a == "--check-every") check_every = std::stoll(need_val("--check-every"));
    else if (a == "--traj") traj_path = need_val("--traj");
    else if (a == "--traj-every") traj_every = std::stoll(need_val("--traj-every"));
    else if (a == "--dump-forces") dump_forces = need_val("--dump-forces");
    else if (a == "--device") device_backend = need_val("--device");
    else if (a == "--threads") num_threads = std::stoi(need_val("--threads"));
    else if (a == "--gpus") {
      for (const auto& tok : split_csv(need_val("--gpus"))) gpu_ids.push_back(std::stoi(tok));
    }
    else if (a == "--dist") dist_backend = need_val("--dist");
    else if (a == "--dd-grid") {
      auto toks = split_csv(need_val("--dd-grid"));
      if (toks.size() != 3) {
        std::fprintf(stderr, "--dd-grid requires Px,Py,Pz (e.g. 2,2,1)\n");
        return 2;
      }
      for (int k = 0; k < 3; ++k) dd_grid[k] = std::stoi(toks[k]);
    }
    else if (a == "--halo-layers") halo_layers = std::stoi(need_val("--halo-layers"));
    else if (a == "--pme") use_pme = true;
    else if (a == "--pme-spacing") pme_spacing = std::stod(need_val("--pme-spacing"));
    else if (a == "--disp-lrc") disp_lrc = true;
    else if (a == "--constraints") constraints_mode = need_val("--constraints");
    else if (a == "--virial") compute_virial = true;
    else if (a == "--zero-vel") zero_vel = true;
    else {
      std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
      print_usage(argv[0]);
      return 2;
    }
  }

  if (data_path.empty()) {
    print_usage(argv[0]);
    return 2;
  }
  if (ensemble.empty()) {
    if (thermostat == "csvr") ensemble = "nvt_csvr";
    else if (thermostat == "langevin") ensemble = "nvt_langevin";
    else ensemble = "nve";
  }

  try {
    gmd::SystemData sdata = gmd::load_system_auto(data_path, topo_path, elements);
    if (!constraints_mode.empty()) {
      gmd::apply_topology_constraints(sdata, constraints_mode);
    }
    if (model_so.empty() && !sdata.has_topology) {
      std::fprintf(stderr, "Must specify --model <model.so> when input has no molecular force field\n");
      return 2;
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
      c_topo.coul_method = use_pme ? GMD_COUL_PME : GMD_COUL_DSF;
      c_topo.pme_grid_spacing = pme_spacing;
      c_topo.disp_lrc = disp_lrc ? 1 : 0;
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

    gmd_model_bundle_t mb{};
    mb.so_path = model_so.empty() ? nullptr : model_so.c_str();
    mb.weights_path = weights_path.empty() ? nullptr : weights_path.c_str();

    gmd_potential_desc_t c_pot{};
    c_pot.n_models = model_so.empty() ? 0 : 1;
    c_pot.models = model_so.empty() ? nullptr : &mb;
    c_pot.topology = sdata.has_topology ? &c_topo : nullptr;
    c_pot.skin_ang = skin;

    gmd_stage_desc_t sd{};
    sd.name = "cli";
    sd.ensemble = ensemble.c_str();
    sd.steps = steps;
    sd.warmup = warmup;
    sd.dt_fs = dt_fs;
    sd.temp_k = temp_k;
    sd.tau_fs = tau_fs;
    if (zero_vel) sd.init_temp_k = 0.0;
    else if (!sdata.velocities.empty()) sd.init_temp_k = -1.0;
    else sd.init_temp_k = temp_k;
    sd.press_bar = press_bar;
    sd.tau_p_fs = 1000.0;
    sd.compressibility_bar_inv = 4.5e-5;
    sd.fmax_ev_ang = fmax;
    sd.max_step_ang = 0.10;
    sd.seed = seed;
    sd.thermo_every = thermo;
    sd.progress_every_steps = progress_every;
    sd.check_every = check_every;
    sd.compute_virial = compute_virial ? 1 : 0;
    sd.traj_path = traj_path.empty() ? nullptr : traj_path.c_str();
    sd.traj_every = traj_every;
    sd.traj_append = 0;
    sd.dump_forces_path = dump_forces.empty() ? nullptr : dump_forces.c_str();
    sd.verbose = 1;

    // Check if running in multi-node / multi-process distributed mode (MPI or TCP WORLD_SIZE > 1)
    gmd_comm_desc_t cd{};
    cd.backend = dist_backend.c_str();
    cd.rank = -1;
    cd.world_size = 0;
    cd.local_rank = -1;
    gmd_comm_handle_t comm = nullptr;
    if (gmd_comm_create(&cd, &comm) != 0) {
      std::fprintf(stderr, "[gmd] Distributed communicator init failed: %s\n",
                   gmd_comm_last_error(nullptr));
      return 1;
    }
    std::unique_ptr<gmd_comm_t, void (*)(gmd_comm_handle_t)> comm_guard(comm, gmd_comm_destroy);

    if (gmd_comm_size(comm) > 1 || dd_grid[0] > 0) {
      sd.verbose = (gmd_comm_rank(comm) == 0) ? 1 : 0;
      gmd_dist_dd_desc_t ddd{};
      ddd.backend = device_backend.c_str();
      ddd.device_id = gpu_ids.empty() ? -1 : gpu_ids[gmd_comm_local_rank(comm) % gpu_ids.size()];
      ddd.num_threads = num_threads;
      ddd.grid[0] = dd_grid[0];
      ddd.grid[1] = dd_grid[1];
      ddd.grid[2] = dd_grid[2];
      ddd.halo_layers = halo_layers;

      gmd_dist_dd_handle_t dist_dd = nullptr;
      if (gmd_dist_dd_create(&c_sys, &c_pot, comm, &ddd, &dist_dd) != 0) {
        if (gmd_comm_rank(comm) == 0) {
          std::fprintf(stderr, "[gmd] Multi-Node 3D Brick DD init failed: %s\n",
                       gmd_dist_dd_last_error(nullptr));
        }
        return 1;
      }
      gmd_stage_result_t sr{};
      const int32_t rc = gmd_dist_dd_run_stage(dist_dd, &sd, &sr);
      if (rc != 0 && gmd_comm_rank(comm) == 0) {
        std::fprintf(stderr, "[gmd] Multi-Node 3D Brick DD run failed: %s\n",
                     gmd_dist_dd_last_error(dist_dd));
      }
      gmd_dist_dd_destroy(dist_dd);
      return rc;
    }

    if (gpu_ids.size() >= 2) {
      gmd_dd_engine_handle_t dd = nullptr;
      if (gmd_dd_engine_create(&c_sys, &c_pot, static_cast<int32_t>(gpu_ids.size()),
                               gpu_ids.data(), &dd) != 0) {
        std::fprintf(stderr, "[gmd] Multi-GPU DD init failed: %s\n", gmd_dd_engine_last_error(nullptr));
        return 1;
      }
      gmd_stage_result_t sr{};
      const int32_t rc = gmd_dd_engine_run_stage(dd, &sd, &sr);
      if (rc != 0) {
        std::fprintf(stderr, "[gmd] Multi-GPU DD run failed: %s\n", gmd_dd_engine_last_error(dd));
      }
      gmd_dd_engine_destroy(dd);
      return rc;
    }

    gmd_exec_options_t ex_opts{};
    ex_opts.backend = device_backend.c_str();
    ex_opts.num_threads = num_threads;
    ex_opts.device_id = gpu_ids.empty() ? 0 : gpu_ids[0];

    gmd_engine_handle_t eng = nullptr;
    if (gmd_engine_create_ex(&c_sys, &c_pot, &ex_opts, &eng) != 0) {
      std::fprintf(stderr, "[gmd] Initialization failed: %s\n", gmd_engine_last_error(nullptr));
      return 1;
    }

    gmd_stage_result_t sr{};
    const int32_t rc = gmd_engine_run_stage(eng, &sd, &sr);
    if (rc != 0) {
      std::fprintf(stderr, "[gmd] Run failed: %s\n", gmd_engine_last_error(eng));
    }
    gmd_engine_destroy(eng);
    return rc;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[gmd] Error: %s\n", ex.what());
    return 1;
  }
}
