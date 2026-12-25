// SPDX-License-Identifier: MIT
// gqc-md: Zero-dependency pure-CUDA GPU-resident molecular dynamics engine
// consuming ANY GenerativeQC-compiled MLIP shared library via <generativeqc/c_api/mlip_cuda.h>.
//
// Dependencies: libcudart + libdl only (ZERO Kokkos, ZERO LAMMPS, ZERO PyTorch, ZERO Python).

#include <generativeqc/c_api/mlip_cuda.h>
#include "gqc_md_kernels.cuh"
#include "lammps_data.hpp"

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                     \
  do {                                                                                       \
    cudaError_t _err = (call);                                                               \
    if (_err != cudaSuccess) {                                                               \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                  \
                   cudaGetErrorString(_err));                                                \
      std::exit(1);                                                                          \
    }                                                                                        \
  } while (0)

namespace {

struct Config {
  std::string model_so;
  std::string weights_path;
  std::string data_path;
  std::vector<std::string> elements;
  int64_t steps = 100;
  int64_t warmup = 0;
  double dt_fs = 0.5;
  double skin = 1.0;
  double temp_k = 300.0;
  uint64_t seed = 12345;
  std::string thermostat = "none";  // none | csvr | langevin
  double tau_fs = 100.0;
  int64_t thermo = 10;
  int64_t check_every = 5;
  std::string dump_forces;
  bool compute_virial = false;
  bool zero_init_vel = false;
};

void print_usage(const char* prog) {
  std::printf(
      "Usage: %s --model <model.so> --data <system.data> [options]\n"
      "Options:\n"
      "  --weights <file>         Optional weights .bin path (default: auto next to .so)\n"
      "  --elements <E1,E2,...>   Element symbols for LAMMPS atom types 1..N (e.g. O,H)\n"
      "  --steps <N>              Production MD steps (default: 100)\n"
      "  --warmup <W>             Warmup MD steps before timing (default: 0)\n"
      "  --dt <fs>                Timestep in fs (default: 0.5)\n"
      "  --skin <A>               Neighbor-list skin in Angstrom (default: 1.0)\n"
      "  --temp <K>               Initial / target temperature in K (default: 300.0)\n"
      "  --seed <S>               RNG seed (default: 12345)\n"
      "  --thermostat <mode>      none | csvr | langevin (default: none / NVE)\n"
      "  --tau <fs>               Thermostat relaxation time in fs (default: 100.0)\n"
      "  --thermo <K>             Print thermo every K steps; 0 disables (default: 10)\n"
      "  --check-every <K>        Check skin displacement every K steps (default: 5)\n"
      "  --dump-forces <path>     Dump step-0 forces to text file (id fx fy fz)\n"
      "  --virial                 Also compute global 6-component virial on thermo steps\n"
      "  --zero-vel               Initialize zero velocities (useful for step-0 checks)\n",
      prog);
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

Config parse_args(int argc, char** argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need_val = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", name);
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model") cfg.model_so = need_val("--model");
    else if (a == "--weights") cfg.weights_path = need_val("--weights");
    else if (a == "--data") cfg.data_path = need_val("--data");
    else if (a == "--elements") cfg.elements = split_csv(need_val("--elements"));
    else if (a == "--steps") cfg.steps = std::stoll(need_val("--steps"));
    else if (a == "--warmup") cfg.warmup = std::stoll(need_val("--warmup"));
    else if (a == "--dt") cfg.dt_fs = std::stod(need_val("--dt"));
    else if (a == "--skin") cfg.skin = std::stod(need_val("--skin"));
    else if (a == "--temp") cfg.temp_k = std::stod(need_val("--temp"));
    else if (a == "--seed") cfg.seed = std::stoull(need_val("--seed"));
    else if (a == "--thermostat") cfg.thermostat = need_val("--thermostat");
    else if (a == "--tau") cfg.tau_fs = std::stod(need_val("--tau"));
    else if (a == "--thermo") cfg.thermo = std::stoll(need_val("--thermo"));
    else if (a == "--check-every") cfg.check_every = std::stoll(need_val("--check-every"));
    else if (a == "--dump-forces") cfg.dump_forces = need_val("--dump-forces");
    else if (a == "--virial") cfg.compute_virial = true;
    else if (a == "--zero-vel") cfg.zero_init_vel = true;
    else if (a == "-h" || a == "--help") {
      print_usage(argv[0]);
      std::exit(0);
    } else {
      std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
      print_usage(argv[0]);
      std::exit(2);
    }
  }
  if (cfg.model_so.empty() || cfg.data_path.empty()) {
    print_usage(argv[0]);
    std::exit(2);
  }
  if (cfg.check_every < 1) cfg.check_every = 1;
  return cfg;
}

// GPU-resident simulation state and reusable scratch buffers (zero per-step allocations).
struct MDState {
  int32_t nlocal = 0;
  int32_t nall = 0;
  int32_t cap_nall = 0;
  int32_t cap_ghosts = 0;
  int32_t cap_cells = 0;
  int32_t cap_edges = 0;

  double lo[3] = {};
  double box[3] = {};
  double rcut = 0.0;
  double skin = 0.0;
  int32_t n_img[3] = {1, 1, 1};
  int32_t nc[3] = {1, 1, 1};
  double cell_origin[3] = {};
  double inv_cell_h[3] = {};

  // Local-only buffers [nlocal]
  double* d_v = nullptr;
  double* d_x_hold = nullptr;
  double* d_mass = nullptr;
  double* d_inv_mass = nullptr;
  int32_t* d_map_array = nullptr;    // [nlocal + 1]: identity map[t] = t - 1
  int32_t* d_ghost_counts = nullptr; // [nlocal + 1]
  int32_t* d_ghost_off = nullptr;    // [nlocal + 1]
  int32_t* d_nlist_cnt = nullptr;    // [nlocal + 1]
  int32_t* d_row_ptr = nullptr;      // [nlocal + 1]

  // Local + ghost buffers [cap_nall]
  double* d_x = nullptr;             // [3 * cap_nall]
  double* d_f = nullptr;             // [3 * cap_nall]
  int32_t* d_type = nullptr;         // [cap_nall] (model-indexed [0..n_types-1])
  int32_t* d_tag = nullptr;          // [cap_nall] (1-based local owner tag)
  int32_t* d_atom_cell = nullptr;    // [cap_nall]
  float4* d_cell_x4 = nullptr;       // [cap_nall]

  // Ghost-only metadata [cap_ghosts]
  int32_t* d_ghost_owner = nullptr;
  int4* d_ghost_shift = nullptr;

  // Cell-list buffers [cap_cells + 1]
  int32_t* d_cell_counts = nullptr;
  int32_t* d_cell_start = nullptr;
  int32_t* d_cell_write = nullptr;

  // CSR neighbor columns [cap_edges] (used only when model .so lacks CELL_AUTO)
  int32_t* d_col_idx = nullptr;
  int32_t total_edges = 0;
  bool use_cell_auto = false;

  // CUB ExclusiveSum temporary storage
  void* d_cub_tmp = nullptr;
  size_t cub_tmp_bytes = 0;

  // Device scalars + pinned host mirrors for low-latency async transfers
  int32_t* d_need_rebuild = nullptr;
  int32_t* h_need_rebuild = nullptr;
  double* d_ke = nullptr;
  double* h_ke = nullptr;
  int32_t* h_scalar_i32 = nullptr;

  cudaStream_t stream = nullptr;

  void init_local(const gqc_md::LammpsSystem& sys,
                  const std::vector<int32_t>& model_types,
                  const std::vector<double>& h_mass,
                  const std::vector<double>& h_vel,
                  double rcut_ang,
                  double skin_ang) {
    nlocal = sys.n_atoms;
    rcut = rcut_ang;
    skin = skin_ang;
    for (int a = 0; a < 3; ++a) {
      lo[a] = sys.lo[a];
      box[a] = sys.box[a];
      const double r_list = rcut + skin;
      n_img[a] = std::max(1, static_cast<int32_t>(std::ceil((r_list + 1e-6) / box[a])));
      const double pad = r_list + 1e-3;
      cell_origin[a] = lo[a] - pad;
      const double span = box[a] + 2.0 * pad;
      nc[a] = std::max(1, static_cast<int32_t>(std::floor(span / std::max(r_list, 1e-3))));
      inv_cell_h[a] = static_cast<double>(nc[a]) / span;
    }

    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    CUDA_CHECK(cudaMalloc(&d_v, static_cast<size_t>(nlocal) * 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_x_hold, static_cast<size_t>(nlocal) * 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_mass, static_cast<size_t>(nlocal) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_inv_mass, static_cast<size_t>(nlocal) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_map_array, static_cast<size_t>(nlocal + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ghost_counts, static_cast<size_t>(nlocal + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ghost_off, static_cast<size_t>(nlocal + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_nlist_cnt, static_cast<size_t>(nlocal + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_row_ptr, static_cast<size_t>(nlocal + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_need_rebuild, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ke, sizeof(double)));
    CUDA_CHECK(cudaHostAlloc(&h_need_rebuild, sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_ke, sizeof(double), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_scalar_i32, sizeof(int32_t), cudaHostAllocDefault));

    std::vector<double> h_inv_mass(nlocal);
    for (int32_t i = 0; i < nlocal; ++i) h_inv_mass[i] = 1.0 / h_mass[i];

    std::vector<int32_t> h_map(static_cast<size_t>(nlocal + 1), -1);
    for (int32_t t = 1; t <= nlocal; ++t) h_map[t] = t - 1;

    CUDA_CHECK(cudaMemcpy(d_v, h_vel.data(), static_cast<size_t>(nlocal) * 3 * sizeof(double),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mass, h_mass.data(), static_cast<size_t>(nlocal) * sizeof(double),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inv_mass, h_inv_mass.data(), static_cast<size_t>(nlocal) * sizeof(double),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_map_array, h_map.data(), static_cast<size_t>(nlocal + 1) * sizeof(int32_t),
                          cudaMemcpyHostToDevice));

    ensure_nall_cap(nlocal * 2 + 256, /*preserve_local=*/false);
    CUDA_CHECK(cudaMemcpy(d_x, sys.positions.data(), static_cast<size_t>(nlocal) * 3 * sizeof(double),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_type, model_types.data(), static_cast<size_t>(nlocal) * sizeof(int32_t),
                          cudaMemcpyHostToDevice));

    const int32_t ncells = nc[0] * nc[1] * nc[2];
    ensure_cell_cap(ncells);
    ensure_cub_cap(std::max(nlocal + 1, ncells + 1));
  }

  void ensure_cub_cap(int32_t max_items) {
    size_t need = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, need, static_cast<int32_t*>(nullptr),
                                             static_cast<int32_t*>(nullptr), max_items));
    if (need > cub_tmp_bytes) {
      if (d_cub_tmp) cudaFree(d_cub_tmp);
      cub_tmp_bytes = std::max<size_t>(need, 4096);
      CUDA_CHECK(cudaMalloc(&d_cub_tmp, cub_tmp_bytes));
    }
  }

  void ensure_cell_cap(int32_t ncells) {
    if (ncells <= cap_cells) return;
    if (d_cell_counts) cudaFree(d_cell_counts);
    if (d_cell_start) cudaFree(d_cell_start);
    if (d_cell_write) cudaFree(d_cell_write);
    cap_cells = ncells + 64;
    CUDA_CHECK(cudaMalloc(&d_cell_counts, static_cast<size_t>(cap_cells + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cell_start, static_cast<size_t>(cap_cells + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cell_write, static_cast<size_t>(cap_cells + 1) * sizeof(int32_t)));
  }

  void ensure_nall_cap(int32_t req_nall, bool preserve_local) {
    if (req_nall <= cap_nall) return;
    const int32_t new_cap = req_nall + req_nall / 4 + 256;
    double* nx = nullptr;
    double* nf = nullptr;
    int32_t* ntype = nullptr;
    int32_t* ntag = nullptr;
    int32_t* nac = nullptr;
    float4* ncx4 = nullptr;
    CUDA_CHECK(cudaMalloc(&nx, static_cast<size_t>(new_cap) * 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&nf, static_cast<size_t>(new_cap) * 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&ntype, static_cast<size_t>(new_cap) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&ntag, static_cast<size_t>(new_cap) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&nac, static_cast<size_t>(new_cap) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&ncx4, static_cast<size_t>(new_cap) * sizeof(float4)));
    if (preserve_local && d_x) {
      CUDA_CHECK(cudaMemcpyAsync(nx, d_x, static_cast<size_t>(nlocal) * 3 * sizeof(double),
                                 cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(ntype, d_type, static_cast<size_t>(nlocal) * sizeof(int32_t),
                                 cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(ntag, d_tag, static_cast<size_t>(nlocal) * sizeof(int32_t),
                                 cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (d_x) cudaFree(d_x);
    if (d_f) cudaFree(d_f);
    if (d_type) cudaFree(d_type);
    if (d_tag) cudaFree(d_tag);
    if (d_atom_cell) cudaFree(d_atom_cell);
    if (d_cell_x4) cudaFree(d_cell_x4);
    d_x = nx;
    d_f = nf;
    d_type = ntype;
    d_tag = ntag;
    d_atom_cell = nac;
    d_cell_x4 = ncx4;
    cap_nall = new_cap;
  }

  void ensure_ghost_cap(int32_t req_ghosts) {
    if (req_ghosts <= cap_ghosts) return;
    if (d_ghost_owner) cudaFree(d_ghost_owner);
    if (d_ghost_shift) cudaFree(d_ghost_shift);
    cap_ghosts = req_ghosts + req_ghosts / 4 + 256;
    CUDA_CHECK(cudaMalloc(&d_ghost_owner, static_cast<size_t>(cap_ghosts) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ghost_shift, static_cast<size_t>(cap_ghosts) * sizeof(int4)));
  }

  void ensure_edge_cap(int32_t req_edges) {
    if (req_edges <= cap_edges) return;
    if (d_col_idx) cudaFree(d_col_idx);
    cap_edges = req_edges + req_edges / 4 + 1024;
    CUDA_CHECK(cudaMalloc(&d_col_idx, static_cast<size_t>(cap_edges) * sizeof(int32_t)));
  }

  // Full GPU periodic wrap + ghost halo + O(N) cell-list CSR neighbor build.
  void rebuild_neighbors() {
    const double r_list = rcut + skin;
    const int blk_n = (nlocal + 255) / 256;

    // 1. Wrap local atoms into primary periodic box & snapshot x_hold.
    gqc_md::wrap_and_hold_kernel<<<blk_n, 256, 0, stream>>>(
        nlocal, box[0], box[1], box[2], lo[0], lo[1], lo[2], d_x, d_x_hold, d_tag);
    CUDA_CHECK(cudaMemsetAsync(d_need_rebuild, 0, sizeof(int32_t), stream));

    // 2. Two-pass GPU periodic ghost halo build.
    CUDA_CHECK(cudaMemsetAsync(d_ghost_counts + nlocal, 0, sizeof(int32_t), stream));
    gqc_md::count_ghosts_kernel<<<blk_n, 256, 0, stream>>>(
        nlocal, box[0], box[1], box[2], lo[0], lo[1], lo[2],
        n_img[0], n_img[1], n_img[2], r_list, d_x, d_ghost_counts);

    size_t tmp_bytes = cub_tmp_bytes;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        d_cub_tmp, tmp_bytes, d_ghost_counts, d_ghost_off, nlocal + 1, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_scalar_i32, d_ghost_off + nlocal, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const int32_t nghost = *h_scalar_i32;
    nall = nlocal + nghost;

    ensure_nall_cap(nall, /*preserve_local=*/true);
    ensure_ghost_cap(nghost);

    if (nghost > 0) {
      gqc_md::fill_ghosts_kernel<<<blk_n, 256, 0, stream>>>(
          nlocal, box[0], box[1], box[2], lo[0], lo[1], lo[2],
          n_img[0], n_img[1], n_img[2], r_list,
          d_x, d_type, d_tag, d_ghost_off, d_ghost_owner, d_ghost_shift);
    }

    if (use_cell_auto) {
      // Model runtime builds one-shot 3D cell-list -> 32-bucket radial CSR directly from d_x.
      total_edges = -1;
      return;
    }

    // 3. Counting-sort 3D cell list over all nall atoms.
    const int32_t ncells = nc[0] * nc[1] * nc[2];
    const int blk_all = (nall + 255) / 256;
    CUDA_CHECK(cudaMemsetAsync(d_cell_counts, 0, static_cast<size_t>(ncells + 1) * sizeof(int32_t),
                               stream));
    gqc_md::count_cells_kernel<<<blk_all, 256, 0, stream>>>(
        nall, cell_origin[0], cell_origin[1], cell_origin[2],
        inv_cell_h[0], inv_cell_h[1], inv_cell_h[2],
        nc[0], nc[1], nc[2], d_x, d_atom_cell, d_cell_counts);

    tmp_bytes = cub_tmp_bytes;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        d_cub_tmp, tmp_bytes, d_cell_counts, d_cell_start, ncells + 1, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_cell_write, d_cell_start,
                               static_cast<size_t>(ncells) * sizeof(int32_t),
                               cudaMemcpyDeviceToDevice, stream));
    gqc_md::scatter_cells_kernel<<<blk_all, 256, 0, stream>>>(
        nall, d_x, d_atom_cell, d_cell_write, d_cell_x4);

    // 4. 1-warp-per-atom two-pass CSR neighbor list build (r < r_list + 1e-3f safety pad).
    const float r_list_f = static_cast<float>(r_list) + 1e-3f;
    const float r_list_sq_f = r_list_f * r_list_f;
    CUDA_CHECK(cudaMemsetAsync(d_nlist_cnt + nlocal, 0, sizeof(int32_t), stream));
    if (nlocal <= 512) {
      gqc_md::count_nlist_warp_kernel<1><<<nlocal, 32, 0, stream>>>(
          nlocal, nc[0], nc[1], nc[2], r_list_sq_f,
          d_x, d_atom_cell, d_cell_start, d_cell_x4, d_nlist_cnt);
    } else {
      const int blk_w = (nlocal + 3) / 4;
      gqc_md::count_nlist_warp_kernel<4><<<blk_w, 128, 0, stream>>>(
          nlocal, nc[0], nc[1], nc[2], r_list_sq_f,
          d_x, d_atom_cell, d_cell_start, d_cell_x4, d_nlist_cnt);
    }

    tmp_bytes = cub_tmp_bytes;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        d_cub_tmp, tmp_bytes, d_nlist_cnt, d_row_ptr, nlocal + 1, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_scalar_i32, d_row_ptr + nlocal, sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    total_edges = *h_scalar_i32;

    ensure_edge_cap(total_edges);
    if (total_edges > 0) {
      if (nlocal <= 512) {
        gqc_md::fill_nlist_warp_kernel<1><<<nlocal, 32, 0, stream>>>(
            nlocal, nc[0], nc[1], nc[2], r_list_sq_f,
            d_x, d_atom_cell, d_cell_start, d_cell_x4, d_row_ptr, d_col_idx);
      } else {
        const int blk_w = (nlocal + 3) / 4;
        gqc_md::fill_nlist_warp_kernel<4><<<blk_w, 128, 0, stream>>>(
            nlocal, nc[0], nc[1], nc[2], r_list_sq_f,
            d_x, d_atom_cell, d_cell_start, d_cell_x4, d_row_ptr, d_col_idx);
      }
    }
  }

  gqc_mlip_cuda_nlist_view_t make_view(int32_t ago, bool compute_e, bool compute_v) const {
    gqc_mlip_cuda_nlist_view_t nv{};
    nv.nlocal = nlocal;
    nv.nall = nall;
    nv.inum = nlocal;
    nv.d_ilist = nullptr;
    nv.d_numneigh = nullptr;
    if (use_cell_auto) {
      nv.d_neighbors = nullptr;
      nv.d_row_ptr = nullptr;
      nv.neigh_stride = static_cast<int32_t>(std::llround(std::max(0.0, skin) * 1000.0));
      nv.neigh_layout = GQC_MLIP_NLIST_LAYOUT_CELL_AUTO;
    } else {
      nv.d_neighbors = d_col_idx;
      nv.d_row_ptr = d_row_ptr;
      nv.neigh_stride = total_edges;
      nv.neigh_layout = GQC_MLIP_NLIST_LAYOUT_CSR;
    }
    nv.neigh_mask = 0;
    nv.d_x = d_x;
    nv.x_is_f32 = 0;
    nv.d_type = d_type;
    nv.d_type_remap = nullptr;
    nv.type_remap_len = 0;
    nv.d_tag = d_tag;
    nv.d_map_array = d_map_array;
    nv.tag_size = static_cast<int32_t>(sizeof(int32_t));
    nv.map_tag_max = nlocal;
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

  double compute_ke_sync() {
    CUDA_CHECK(cudaMemsetAsync(d_ke, 0, sizeof(double), stream));
    const int blk = (nlocal + 255) / 256;
    gqc_md::kinetic_energy_kernel<<<blk, 256, 0, stream>>>(nlocal, d_mass, d_v, d_ke);
    CUDA_CHECK(cudaMemcpyAsync(h_ke, d_ke, sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return *h_ke;
  }

  void destroy() {
    if (d_v) cudaFree(d_v);
    if (d_x_hold) cudaFree(d_x_hold);
    if (d_mass) cudaFree(d_mass);
    if (d_inv_mass) cudaFree(d_inv_mass);
    if (d_map_array) cudaFree(d_map_array);
    if (d_ghost_counts) cudaFree(d_ghost_counts);
    if (d_ghost_off) cudaFree(d_ghost_off);
    if (d_nlist_cnt) cudaFree(d_nlist_cnt);
    if (d_row_ptr) cudaFree(d_row_ptr);
    if (d_x) cudaFree(d_x);
    if (d_f) cudaFree(d_f);
    if (d_type) cudaFree(d_type);
    if (d_tag) cudaFree(d_tag);
    if (d_atom_cell) cudaFree(d_atom_cell);
    if (d_cell_x4) cudaFree(d_cell_x4);
    if (d_ghost_owner) cudaFree(d_ghost_owner);
    if (d_ghost_shift) cudaFree(d_ghost_shift);
    if (d_cell_counts) cudaFree(d_cell_counts);
    if (d_cell_start) cudaFree(d_cell_start);
    if (d_cell_write) cudaFree(d_cell_write);
    if (d_col_idx) cudaFree(d_col_idx);
    if (d_cub_tmp) cudaFree(d_cub_tmp);
    if (d_need_rebuild) cudaFree(d_need_rebuild);
    if (d_ke) cudaFree(d_ke);
    if (h_need_rebuild) cudaFreeHost(h_need_rebuild);
    if (h_ke) cudaFreeHost(h_ke);
    if (h_scalar_i32) cudaFreeHost(h_scalar_i32);
    if (stream) cudaStreamDestroy(stream);
  }
};

// Exact Bussi-Donadio-Parrinello (2007) CSVR kinetic-energy rescaling factor.
double bussi_csvr_alpha(double ke, double ke_target, int64_t ndof, double dt_over_tau,
                        std::mt19937_64& rng) {
  if (ke <= 0.0 || dt_over_tau <= 0.0) return 1.0;
  const double c = std::exp(-dt_over_tau);
  std::normal_distribution<double> norm(0.0, 1.0);
  const double r1 = norm(rng);
  double r_sum_sq = 0.0;
  if (ndof > 1) {
    std::gamma_distribution<double> gam(0.5 * static_cast<double>(ndof - 1), 2.0);
    r_sum_sq = gam(rng);
  }
  const double factor = (1.0 - c) * ke_target / (static_cast<double>(ndof) * ke);
  const double ke_new_ratio =
      c + factor * (r1 * r1 + r_sum_sq) + 2.0 * r1 * std::sqrt(c * factor);
  return std::sqrt(std::max(ke_new_ratio, 1e-12));
}

}  // namespace

int main(int argc, char** argv) {
  Config cfg = parse_args(argc, argv);

  // 1. Dynamically load compiled GQC MLIP .so via public C ABI (zero model-specific code).
  void* dl = dlopen(cfg.model_so.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!dl) {
    std::fprintf(stderr, "Failed to dlopen %s: %s\n", cfg.model_so.c_str(),
                 dlerror() ? dlerror() : "unknown");
    return 1;
  }
  auto get_info = reinterpret_cast<gqc_mlip_cuda_get_info_fn>(dlsym(dl, "gqc_mlip_cuda_get_info"));
  auto create_fn = reinterpret_cast<gqc_mlip_cuda_create_fn>(dlsym(dl, "gqc_mlip_cuda_create"));
  auto destroy_fn = reinterpret_cast<gqc_mlip_cuda_destroy_fn>(dlsym(dl, "gqc_mlip_cuda_destroy"));
  auto eval_dev =
      reinterpret_cast<gqc_mlip_cuda_eval_device_fn>(dlsym(dl, "gqc_mlip_cuda_eval_device"));
  auto last_err =
      reinterpret_cast<gqc_mlip_cuda_last_error_fn>(dlsym(dl, "gqc_mlip_cuda_last_error"));
  if (!get_info || !create_fn || !destroy_fn || !eval_dev) {
    std::fprintf(stderr, "Shared library %s is missing gqc_mlip_cuda_* ABI symbols\n",
                 cfg.model_so.c_str());
    return 1;
  }

  const gqc_mlip_cuda_info_t* info = get_info();
  if (!info || info->abi_version != GQC_MLIP_CUDA_ABI_VERSION) {
    std::fprintf(stderr, "Incompatible GQC MLIP CUDA ABI version\n");
    return 1;
  }

  gqc_mlip_cuda_handle_t handle = nullptr;
  const char* wpath = cfg.weights_path.empty() ? nullptr : cfg.weights_path.c_str();
  if (create_fn(wpath, &handle) != 0 || !handle) {
    std::fprintf(stderr, "gqc_mlip_cuda_create failed: %s\n",
                 last_err ? last_err(nullptr) : "unknown");
    return 1;
  }

  // 2. Load LAMMPS .data system and map species to model type indices [0..n_types-1].
  gqc_md::LammpsSystem sys = gqc_md::read_lammps_data(cfg.data_path);
  std::vector<int32_t> lmp_to_model(static_cast<size_t>(sys.n_types + 1), -1);
  if (cfg.elements.empty()) {
    for (int t = 1; t <= sys.n_types; ++t) lmp_to_model[t] = t - 1;
  } else {
    if (static_cast<int32_t>(cfg.elements.size()) != sys.n_types) {
      std::fprintf(stderr, "--elements count (%zu) != atom types (%d)\n",
                   cfg.elements.size(), sys.n_types);
      return 1;
    }
    for (int t = 1; t <= sys.n_types; ++t) {
      int found = -1;
      for (int a = 0; a < info->n_types; ++a) {
        if (cfg.elements[t - 1] == info->type_names[a]) {
          found = a;
          break;
        }
      }
      if (found < 0) {
        std::fprintf(stderr, "Element '%s' not found in model type_names\n",
                     cfg.elements[t - 1].c_str());
        return 1;
      }
      lmp_to_model[t] = found;
    }
  }

  std::vector<int32_t> model_types(sys.n_atoms);
  std::vector<double> h_mass(sys.n_atoms);
  for (int32_t i = 0; i < sys.n_atoms; ++i) {
    const int32_t lt = sys.lmp_types[i];
    model_types[i] = lmp_to_model[lt];
    h_mass[i] = sys.type_mass[lt];
  }

  // 3. Initialize velocities (Maxwell-Boltzmann at target temperature with zero COM momentum).
  std::mt19937_64 rng(cfg.seed);
  std::vector<double> h_vel(static_cast<size_t>(sys.n_atoms) * 3, 0.0);
  const int64_t ndof = std::max<int64_t>(1, 3LL * sys.n_atoms - 3LL);
  if (sys.has_velocities && !cfg.zero_init_vel) {
    h_vel = sys.velocities;
  } else if (!cfg.zero_init_vel && cfg.temp_k > 0.0) {
    std::normal_distribution<double> norm(0.0, 1.0);
    double px = 0.0, py = 0.0, pz = 0.0, m_tot = 0.0;
    for (int32_t i = 0; i < sys.n_atoms; ++i) {
      const double sigma = std::sqrt(gqc_md::kBoltzEv * cfg.temp_k / (gqc_md::kMvv2e * h_mass[i]));
      h_vel[3 * i + 0] = sigma * norm(rng);
      h_vel[3 * i + 1] = sigma * norm(rng);
      h_vel[3 * i + 2] = sigma * norm(rng);
      px += h_mass[i] * h_vel[3 * i + 0];
      py += h_mass[i] * h_vel[3 * i + 1];
      pz += h_mass[i] * h_vel[3 * i + 2];
      m_tot += h_mass[i];
    }
    double ke = 0.0;
    for (int32_t i = 0; i < sys.n_atoms; ++i) {
      h_vel[3 * i + 0] -= px / m_tot;
      h_vel[3 * i + 1] -= py / m_tot;
      h_vel[3 * i + 2] -= pz / m_tot;
      const double v2 = h_vel[3 * i + 0] * h_vel[3 * i + 0] +
                        h_vel[3 * i + 1] * h_vel[3 * i + 1] +
                        h_vel[3 * i + 2] * h_vel[3 * i + 2];
      ke += 0.5 * gqc_md::kMvv2e * h_mass[i] * v2;
    }
    const double target_ke = 0.5 * static_cast<double>(ndof) * gqc_md::kBoltzEv * cfg.temp_k;
    if (ke > 0.0) {
      const double scale = std::sqrt(target_ke / ke);
      for (double& v : h_vel) v *= scale;
    }
  }

  // 4. Initialize GPU state and evaluate Step 0.
  MDState st;
  st.use_cell_auto = (info->capabilities & GQC_MLIP_CUDA_CAP_CELL_AUTO) != 0;
  st.init_local(sys, model_types, h_mass, h_vel, info->rcut_angstrom, cfg.skin);
  st.rebuild_neighbors();

  CUDA_CHECK(cudaMemsetAsync(st.d_f, 0, static_cast<size_t>(st.nall) * 3 * sizeof(double), st.stream));
  double pe0 = 0.0;
  double vir6[6] = {};
  {
    auto nv = st.make_view(/*ago=*/0, /*compute_e=*/true, /*compute_v=*/cfg.compute_virial);
    const int32_t rc = eval_dev(handle, &nv, st.d_f, nullptr, &pe0,
                                cfg.compute_virial ? vir6 : nullptr, st.stream);
    if (rc != 0) {
      std::fprintf(stderr, "eval_device failed at step 0: %s\n",
                   last_err ? last_err(handle) : "unknown");
      return 1;
    }
  }
  const double ke0 = st.compute_ke_sync();
  const double temp0 = 2.0 * ke0 / (static_cast<double>(ndof) * gqc_md::kBoltzEv);

  std::printf("[gqc-md] model=%s arch=%s prec=%s rcut=%.3f A skin=%.3f A\n",
              info->model_id ? info->model_id : "?",
              info->architecture ? info->architecture : "?",
              info->precision_mode ? info->precision_mode : "?",
              info->rcut_angstrom, cfg.skin);
  std::printf("[gqc-md] atoms=%d ghosts=%d edges=%d box=(%.4f, %.4f, %.4f) cells=(%d,%d,%d)\n",
              st.nlocal, st.nall - st.nlocal, st.total_edges,
              st.box[0], st.box[1], st.box[2], st.nc[0], st.nc[1], st.nc[2]);
  std::printf("Step %lld Temp %.6f PotEng %.10f KinEng %.10f TotEng %.10f\n",
              0LL, temp0, pe0, ke0, pe0 + ke0);

  // Optional step-0 force dump for bit-exact parity check against LAMMPS.
  if (!cfg.dump_forces.empty()) {
    std::vector<double> h_f(static_cast<size_t>(st.nlocal) * 3);
    CUDA_CHECK(cudaMemcpy(h_f.data(), st.d_f, static_cast<size_t>(st.nlocal) * 3 * sizeof(double),
                          cudaMemcpyDeviceToHost));
    std::ofstream ofs(cfg.dump_forces);
    ofs << std::setprecision(16);
    for (int32_t i = 0; i < st.nlocal; ++i) {
      ofs << sys.atom_ids[i] << " " << h_f[3 * i + 0] << " "
          << h_f[3 * i + 1] << " " << h_f[3 * i + 2] << "\n";
    }
  }

  if (cfg.steps == 0 && cfg.warmup == 0) {
    st.destroy();
    destroy_fn(handle);
    dlclose(dl);
    return 0;
  }

  // 5. Run warmup + timed production MD loop completely on GPU!
  const double dt_ps = cfg.dt_fs * 1e-3;
  const double half_dt_ftm2v = 0.5 * dt_ps * gqc_md::kFtm2v;
  const double half_skin_sq = (0.5 * cfg.skin) * (0.5 * cfg.skin);
  const int blk_n = (st.nlocal + 255) / 256;
  const bool use_csvr = (cfg.thermostat == "csvr");
  const bool use_langevin = (cfg.thermostat == "langevin");
  const double dt_over_tau = (cfg.tau_fs > 0.0) ? (cfg.dt_fs / cfg.tau_fs) : 0.0;
  const double lang_c1 = use_langevin ? std::exp(-dt_over_tau) : 1.0;
  const double lang_c2_base =
      use_langevin ? std::sqrt(std::max(0.0, 1.0 - lang_c1 * lang_c1) *
                               gqc_md::kBoltzEv * cfg.temp_k / gqc_md::kMvv2e)
                   : 0.0;
  const double target_ke = 0.5 * static_cast<double>(ndof) * gqc_md::kBoltzEv * cfg.temp_k;

  int32_t ago = 0;
  int64_t rebuild_count = 0;
  double prod_etot_min = 1e300;
  double prod_etot_max = -1e300;
  int64_t prod_thermo_samples = 0;
  std::chrono::steady_clock::time_point t_prod_start;

  const int64_t total_steps = cfg.warmup + cfg.steps;
  for (int64_t step = 1; step <= total_steps; ++step) {
    if (step == cfg.warmup + 1) {
      CUDA_CHECK(cudaStreamSynchronize(st.stream));
      rebuild_count = 0;
      t_prod_start = std::chrono::steady_clock::now();
    }

    const bool in_prod = (step > cfg.warmup);
    const int64_t prod_step = in_prod ? (step - cfg.warmup) : 0;
    const bool need_thermo =
        (cfg.thermo > 0) &&
        ((in_prod && (prod_step % cfg.thermo == 0 || prod_step == cfg.steps)) ||
         (!in_prod && step == cfg.warmup));

    // A. Velocity Verlet first half-step + inline skin trigger.
    gqc_md::verlet_half1_kernel<<<blk_n, 256, 0, st.stream>>>(
        st.nlocal, dt_ps, half_dt_ftm2v, half_skin_sq,
        st.d_inv_mass, st.d_f, st.d_x_hold, st.d_x, st.d_v, st.d_need_rebuild);

    // B. Neighbor-list rebuild check (amortized every check_every steps -> ZERO sync on other steps!).
    bool do_rebuild = false;
    if (cfg.skin <= 0.0) {
      do_rebuild = true;
    } else if (step % cfg.check_every == 0) {
      CUDA_CHECK(cudaMemcpyAsync(st.h_need_rebuild, st.d_need_rebuild, sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, st.stream));
      CUDA_CHECK(cudaStreamSynchronize(st.stream));
      do_rebuild = (*st.h_need_rebuild != 0);
    }

    if (do_rebuild) {
      st.rebuild_neighbors();
      CUDA_CHECK(cudaMemsetAsync(st.d_f, 0, static_cast<size_t>(st.nall) * 3 * sizeof(double),
                                 st.stream));
      ago = 0;
      ++rebuild_count;
    } else {
      const int blk_all = (st.nall + 255) / 256;
      gqc_md::update_ghosts_and_zero_f_kernel<<<blk_all, 256, 0, st.stream>>>(
          st.nlocal, st.nall, st.box[0], st.box[1], st.box[2],
          st.d_ghost_owner, st.d_ghost_shift, st.d_x, st.d_f);
      ++ago;
    }

    // C. Model force evaluation (single cudaGraphLaunch on ago > 0 with ZERO host sync!).
    double pe = 0.0;
    auto nv = st.make_view(ago, need_thermo, need_thermo && cfg.compute_virial);
    const int32_t rc = eval_dev(handle, &nv, st.d_f, nullptr,
                                need_thermo ? &pe : nullptr,
                                (need_thermo && cfg.compute_virial) ? vir6 : nullptr,
                                st.stream);
    if (rc != 0) {
      std::fprintf(stderr, "eval_device failed at step %lld: %s\n",
                   static_cast<long long>(step), last_err ? last_err(handle) : "unknown");
      return 1;
    }

    // D. Velocity Verlet second half-step.
    gqc_md::verlet_half2_kernel<<<blk_n, 256, 0, st.stream>>>(
        st.nlocal, half_dt_ftm2v, st.d_inv_mass, st.d_f, st.d_v);

    // E. Optional thermostat.
    if (use_langevin) {
      gqc_md::langevin_kernel<<<blk_n, 256, 0, st.stream>>>(
          st.nlocal, cfg.seed ^ (static_cast<uint64_t>(step) * 0x517cc1b727220a95ULL),
          lang_c1, lang_c2_base, st.d_inv_mass, st.d_v);
    } else if (use_csvr) {
      const double ke_now = st.compute_ke_sync();
      const double alpha = bussi_csvr_alpha(ke_now, target_ke, ndof, dt_over_tau, rng);
      gqc_md::scale_velocities_kernel<<<blk_n, 256, 0, st.stream>>>(st.nlocal, alpha, st.d_v);
    }

    // F. Optional thermo printout and NVE drift tracking.
    if (need_thermo) {
      const double ke = st.compute_ke_sync();
      const double etot = pe + ke;
      const double temp = 2.0 * ke / (static_cast<double>(ndof) * gqc_md::kBoltzEv);
      if (in_prod) {
        prod_etot_min = std::min(prod_etot_min, etot);
        prod_etot_max = std::max(prod_etot_max, etot);
        ++prod_thermo_samples;
      }
      std::printf("Step %lld Temp %.6f PotEng %.10f KinEng %.10f TotEng %.10f\n",
                  static_cast<long long>(step), temp, pe, ke, etot);
    }
  }

  CUDA_CHECK(cudaStreamSynchronize(st.stream));
  const auto t_prod_end = std::chrono::steady_clock::now();
  const double wall_s = std::chrono::duration<double>(t_prod_end - t_prod_start).count();
  const double ms_step = (cfg.steps > 0) ? (wall_s * 1000.0 / static_cast<double>(cfg.steps)) : 0.0;
  // ns/day = (dt_fs * 1e-6 ns/step) * (86400 s/day) / (s/step)
  const double ns_day = (wall_s > 0.0 && cfg.steps > 0)
                            ? (static_cast<double>(cfg.steps) * cfg.dt_fs * 1e-6 * 86400.0 / wall_s)
                            : 0.0;
  const double drift_mev_atom =
      (prod_thermo_samples >= 2)
          ? ((prod_etot_max - prod_etot_min) / static_cast<double>(st.nlocal) * 1000.0)
          : 0.0;

  std::printf(
      "Performance: %.4f ns/day | %.4f ms/step | wall=%.4f s | steps=%lld | rebuilds=%lld | "
      "NVE_drift=%.6f meV/atom\n",
      ns_day, ms_step, wall_s, static_cast<long long>(cfg.steps),
      static_cast<long long>(rebuild_count), drift_mev_atom);

  st.destroy();
  destroy_fn(handle);
  dlclose(dl);
  return 0;
}
