// SPDX-License-Identifier: GPL-3.0-or-later
// Multi-GPU and Multi-Node Distributed Communication & Spatial Domain Decomposition C API.

#ifndef GENERATIVEMD_GMD_PARALLEL_API_H
#define GENERATIVEMD_GMD_PARALLEL_API_H

#include "generativemd/gmd_types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Multi-GPU Spatial Domain Decomposition Engine (`gmd_dd_engine_*`)
// ============================================================================
// Spatial decomposition requires an orthorhombic cell, including for one domain.
int32_t gmd_dd_engine_create(const gmd_system_desc_t* sys,
                             const gmd_potential_desc_t* pot,
                             int32_t n_domains,
                             const int32_t* device_ids,  // nullable; [n_domains] CUDA device IDs
                             gmd_dd_engine_handle_t* out_handle);

void gmd_dd_engine_destroy(gmd_dd_engine_handle_t handle);

int32_t gmd_dd_engine_eval(gmd_dd_engine_handle_t handle,
                           double* out_pe_ev,
                           double* out_forces_ev_ang,
                           double* out_virial6_ev);

int32_t gmd_dd_engine_run_stage(gmd_dd_engine_handle_t handle,
                                const gmd_stage_desc_t* stage,
                                gmd_stage_result_t* out_result);

int32_t gmd_dd_engine_get_positions(gmd_dd_engine_handle_t handle, double* out_xyz);
int32_t gmd_dd_engine_set_positions(gmd_dd_engine_handle_t handle, const double* xyz);
int32_t gmd_dd_engine_get_velocities(gmd_dd_engine_handle_t handle, double* out_vel);
int32_t gmd_dd_engine_set_velocities(gmd_dd_engine_handle_t handle, const double* vel);
int32_t gmd_dd_engine_get_forces(gmd_dd_engine_handle_t handle, double* out_forces);
const char* gmd_dd_engine_last_error(gmd_dd_engine_handle_t handle);

// ============================================================================
// Multi-Node Distributed Communication Layer (`MPI` + Zero-Dependency `TCP`)
// & 2D Orthogonal Parallelism (`ReplicaGroup x SpatialGroup`)
// ============================================================================
typedef struct gmd_comm_desc_t {
  const char* backend;      // nullable/"auto" (MPI if active, TCP if WORLD_SIZE>1, else loopback),
                            // "mpi", "tcp", or "loopback"
  int32_t rank;             // <0: auto-detect from MPI or RANK / SLURM_PROCID / PMI_RANK
  int32_t world_size;       // <=0: auto-detect from MPI or WORLD_SIZE / SLURM_NTASKS / PMI_SIZE
  int32_t local_rank;       // <0: auto-detect from LOCAL_RANK / SLURM_LOCALID / OMPI_COMM_WORLD_LOCAL_RANK
  const char* master_addr;  // nullable; TCP rendezvous host/IP (defaults to MASTER_ADDR or "127.0.0.1")
  int32_t master_port;      // <=0: TCP rendezvous port (defaults to MASTER_PORT or 29500)
  int32_t timeout_sec;      // <=0: TCP bootstrap/socket timeout in seconds (default 60)
} gmd_comm_desc_t;

int32_t gmd_comm_has_mpi(void);

int32_t gmd_comm_create(const gmd_comm_desc_t* desc, gmd_comm_handle_t* out_comm);
void gmd_comm_destroy(gmd_comm_handle_t comm);

const char* gmd_comm_backend(gmd_comm_handle_t comm);
int32_t gmd_comm_rank(gmd_comm_handle_t comm);
int32_t gmd_comm_size(gmd_comm_handle_t comm);
int32_t gmd_comm_local_rank(gmd_comm_handle_t comm);

// Split `comm` into disjoint sub-communicators grouped by `color` and ordered by `key`
// (enables 2D `ReplicaGroup x SpatialGroup` decomposition across multi-node supercomputers).
int32_t gmd_comm_split(gmd_comm_handle_t comm,
                       int32_t color,
                       int32_t key,
                       gmd_comm_handle_t* out_sub);

int32_t gmd_comm_barrier(gmd_comm_handle_t comm);
int32_t gmd_comm_bcast_f64(gmd_comm_handle_t comm, double* buf, int64_t count, int32_t root);
int32_t gmd_comm_allreduce_sum_f64(gmd_comm_handle_t comm,
                                   const double* send_buf,
                                   double* recv_buf,
                                   int64_t count);
int32_t gmd_comm_allreduce_sum_i64(gmd_comm_handle_t comm,
                                   const int64_t* send_buf,
                                   int64_t* recv_buf,
                                   int64_t count);
int32_t gmd_comm_allreduce_max_f64(gmd_comm_handle_t comm,
                                   const double* send_buf,
                                   double* recv_buf,
                                   int64_t count);
int32_t gmd_comm_allgather_f64(gmd_comm_handle_t comm,
                               const double* send_buf,
                               int64_t count_per_rank,
                               double* recv_buf);
int32_t gmd_comm_sendrecv_f64(gmd_comm_handle_t comm,
                              const double* send_buf,
                              int64_t send_count,
                              int32_t dst_rank,
                              double* recv_buf,
                              int64_t recv_count,
                              int32_t src_rank,
                              int32_t tag);
const char* gmd_comm_last_error(gmd_comm_handle_t comm);

// ============================================================================
// Multi-Node 3D Brick Spatial Domain Decomposition Engine (`gmd_dist_dd_*`)
// ============================================================================
typedef struct gmd_dist_dd_desc_t {
  const char* backend;  // nullable/"auto" (CUDA if available else OpenMP CPU), "cuda", or "cpu"
  int32_t device_id;    // <0: auto-bind `local_rank % cuda_device_count`
  int32_t num_threads;  // <=0: OpenMP threads per rank (default omp_get_max_threads())
  int32_t grid[3];      // {Px, Py, Pz}; {0,0,0} auto-factorizes minimal-surface 3D brick grid
  int32_t halo_layers;  // <=0 defaults to 1; L>=1 sets ghost depth L*r_cut + skin (multi-hop GNNs)
} gmd_dist_dd_desc_t;

// Spatial decomposition requires an orthorhombic cell, including for one domain.
int32_t gmd_dist_dd_create(const gmd_system_desc_t* sys,
                           const gmd_potential_desc_t* pot,
                           gmd_comm_handle_t comm,
                           const gmd_dist_dd_desc_t* desc,
                           gmd_dist_dd_handle_t* out_handle);

void gmd_dist_dd_destroy(gmd_dist_dd_handle_t handle);

int32_t gmd_dist_dd_grid(gmd_dist_dd_handle_t handle,
                         int32_t out_grid[3],
                         int32_t out_coords[3]);

int32_t gmd_dist_dd_local_counts(gmd_dist_dd_handle_t handle,
                                 int32_t* out_nlocal,
                                 int32_t* out_nghost);

int32_t gmd_dist_dd_eval(gmd_dist_dd_handle_t handle,
                         double* out_pe_ev,
                         double* out_forces_ev_ang,  // nullable; [3 * n_atoms] gathered across ranks
                         double* out_virial6_ev);    // nullable; [6]

int32_t gmd_dist_dd_run_stage(gmd_dist_dd_handle_t handle,
                              const gmd_stage_desc_t* stage,
                              gmd_stage_result_t* out_result);

int32_t gmd_dist_dd_get_positions(gmd_dist_dd_handle_t handle, double* out_xyz);
int32_t gmd_dist_dd_set_positions(gmd_dist_dd_handle_t handle, const double* xyz);
int32_t gmd_dist_dd_get_velocities(gmd_dist_dd_handle_t handle, double* out_vel);
int32_t gmd_dist_dd_set_velocities(gmd_dist_dd_handle_t handle, const double* vel);
int32_t gmd_dist_dd_get_forces(gmd_dist_dd_handle_t handle, double* out_forces);
const char* gmd_dist_dd_last_error(gmd_dist_dd_handle_t handle);

#ifdef __cplusplus
}
#endif

#endif /* GENERATIVEMD_GMD_PARALLEL_API_H */
