#ifndef GENERATIVEQC_C_API_MLIP_CUDA_H
#define GENERATIVEQC_C_API_MLIP_CUDA_H

/*
 * Model-agnostic GenerativeQC Native CUDA MLIP C ABI (zero LibTorch).
 *
 * Every MLIP compiled by GenerativeQC's Array API -> TensorIR -> Dynamic CUDA
 * pipeline exports these C symbols from its standalone shared library (<model>.so).
 * External MD engines such as GenerativeMD or LAMMPS/Kokkos load any compiled model via
 * dlopen without model-specific headers or Python/PyTorch dependencies.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GQC_MLIP_CUDA_ABI_VERSION 1u

enum {
  GQC_MLIP_CUDA_CAP_DEVICE_EVAL = 1u << 0,
  GQC_MLIP_CUDA_CAP_HOST_EVAL = 1u << 1,
  GQC_MLIP_CUDA_CAP_VIRIAL = 1u << 2,
  GQC_MLIP_CUDA_CAP_ATOM_ENERGY = 1u << 3,
  GQC_MLIP_CUDA_CAP_CUDA_GRAPH = 1u << 4,
  GQC_MLIP_CUDA_CAP_CHARGE_SPIN = 1u << 5,
  GQC_MLIP_CUDA_CAP_CELL_AUTO = 1u << 6,
  GQC_MLIP_CUDA_CAP_ATOM_VIRIAL = 1u << 7,
  GQC_MLIP_CUDA_CAP_ASYNC_EV = 1u << 8,
  GQC_MLIP_CUDA_CAP_NATIVE_CPU = 1u << 9
};

enum {
  GQC_MLIP_NLIST_LAYOUT_ROW_MAJOR = 0,
  GQC_MLIP_NLIST_LAYOUT_COL_MAJOR = 1,
  GQC_MLIP_NLIST_LAYOUT_CSR = 2,
  GQC_MLIP_NLIST_LAYOUT_CELL_AUTO = 3
};

typedef struct gqc_mlip_cuda_info_t {
  uint32_t abi_version;
  uint32_t capabilities;
  double rcut_angstrom;
  int32_t n_types;
  const char* const* type_names;
  const char* model_id;
  const char* architecture;
  const char* precision_mode;
  uint64_t weights_bytes;
  const char* weights_sha256;
} gqc_mlip_cuda_info_t;

typedef struct gqc_mlip_cuda_nlist_view_t {
  int32_t nlocal;
  int32_t nall;
  int32_t inum;
  const int32_t* d_ilist;
  const int32_t* d_numneigh;
  const int32_t* d_neighbors;
  const int32_t* d_row_ptr;
  int32_t neigh_stride;
  int32_t neigh_layout;
  int32_t neigh_mask;
  const void* d_x;
  int32_t x_is_f32;
  const int32_t* d_type;
  const int32_t* d_type_remap;
  int32_t type_remap_len;
  const void* d_tag;
  const int32_t* d_map_array;
  int32_t tag_size;
  int32_t map_tag_max;
  double coord_to_angstrom;
  double energy_from_ev;
  double force_from_ev_ang;
  double virial_from_ev;
  int32_t ago;
  int32_t compute_energy;
  int32_t compute_virial;
  int32_t newton_pair;
  double total_charge;
  double spin_multiplicity;
} gqc_mlip_cuda_nlist_view_t;

typedef struct gqc_mlip_cuda_host_view_t {
  int32_t nlocal;
  int32_t nall;
  int32_t inum;
  const int32_t* ilist;
  const int32_t* numneigh;
  const int32_t* const* firstneigh;
  int32_t neigh_mask;
  const double* x;
  const int32_t* type;
  const int32_t* ghost_owner;
  double coord_to_angstrom;
  double energy_from_ev;
  double force_from_ev_ang;
  double virial_from_ev;
  int32_t compute_energy;
  int32_t compute_virial;
  int32_t newton_pair;
  double total_charge;
  double spin_multiplicity;
} gqc_mlip_cuda_host_view_t;

typedef struct gqc_mlip_cuda_context_t* gqc_mlip_cuda_handle_t;

const gqc_mlip_cuda_info_t* gqc_mlip_cuda_get_info(void);
int32_t gqc_mlip_cuda_create(const char* weights_path, gqc_mlip_cuda_handle_t* out_handle);
void gqc_mlip_cuda_destroy(gqc_mlip_cuda_handle_t handle);
int32_t gqc_mlip_cuda_eval_device(gqc_mlip_cuda_handle_t handle,
                                  const gqc_mlip_cuda_nlist_view_t* view, double* d_f,
                                  double* d_e_atom, double* h_etotal, double* h_virial6,
                                  void* cuda_stream);
int32_t gqc_mlip_cuda_eval_device_async(gqc_mlip_cuda_handle_t handle,
                                        const gqc_mlip_cuda_nlist_view_t* view, double* d_f,
                                        double* d_e_atom, double* d_ev7, int32_t ev7_accumulate,
                                        double* d_atom_virial6, void* cuda_stream);
int32_t gqc_mlip_cuda_eval_host(gqc_mlip_cuda_handle_t handle,
                                const gqc_mlip_cuda_host_view_t* view, double* h_f,
                                double* h_e_atom, double* h_etotal, double* h_virial6);
const char* gqc_mlip_cuda_last_error(gqc_mlip_cuda_handle_t handle);

typedef const gqc_mlip_cuda_info_t* (*gqc_mlip_cuda_get_info_fn)(void);
typedef int32_t (*gqc_mlip_cuda_create_fn)(const char*, gqc_mlip_cuda_handle_t*);
typedef void (*gqc_mlip_cuda_destroy_fn)(gqc_mlip_cuda_handle_t);
typedef int32_t (*gqc_mlip_cuda_eval_device_fn)(gqc_mlip_cuda_handle_t,
                                                const gqc_mlip_cuda_nlist_view_t*, double*, double*,
                                                double*, double*, void*);
typedef int32_t (*gqc_mlip_cuda_eval_device_async_fn)(gqc_mlip_cuda_handle_t,
                                                      const gqc_mlip_cuda_nlist_view_t*, double*,
                                                      double*, double*, int32_t, double*, void*);
typedef int32_t (*gqc_mlip_cuda_eval_host_fn)(gqc_mlip_cuda_handle_t,
                                              const gqc_mlip_cuda_host_view_t*, double*, double*,
                                              double*, double*);
typedef const char* (*gqc_mlip_cuda_last_error_fn)(gqc_mlip_cuda_handle_t);

#ifdef __cplusplus
}
#endif

#endif /* GENERATIVEQC_C_API_MLIP_CUDA_H */
