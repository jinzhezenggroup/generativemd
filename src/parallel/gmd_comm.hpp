// SPDX-License-Identifier: GPL-3.0-or-later
// Multi-node distributed communication declarations (MPI / TCP / Loopback).

#ifndef GENERATIVEMD_GMD_COMM_HPP
#define GENERATIVEMD_GMD_COMM_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gmd {

namespace comm_detail {
struct TcpMesh;
struct MpiState;
}  // namespace comm_detail

class CommBackend {
 public:
  enum class Kind { kLoopback = 0, kTcp = 1, kMpi = 2 };

  Kind kind = Kind::kLoopback;
  int32_t rank_ = 0;
  int32_t size_ = 1;
  int32_t local_rank_ = 0;
  std::string last_error;

  std::shared_ptr<comm_detail::TcpMesh> tcp_mesh_;
  std::vector<int32_t> sub_to_world_;
  std::unique_ptr<comm_detail::MpiState> mpi_;

  CommBackend();
  ~CommBackend();

  CommBackend(const CommBackend&) = delete;
  CommBackend& operator=(const CommBackend&) = delete;

  int32_t rank() const { return rank_; }
  int32_t size() const { return size_; }
  int32_t local_rank() const { return local_rank_; }
  const char* backend_name() const;

  static std::shared_ptr<CommBackend> create_loopback(int32_t local_rank = 0);
  static std::shared_ptr<CommBackend> create(const std::string& requested_backend,
                                             int32_t req_rank,
                                             int32_t req_world_size,
                                             int32_t req_local_rank,
                                             const std::string& req_master_addr,
                                             int32_t req_master_port,
                                             int32_t timeout_sec);

  std::shared_ptr<CommBackend> split(int32_t color, int32_t key);
  bool cuda_aware_mpi() const;

  void sendrecv_fixed(const void* send_buf,
                      size_t send_bytes,
                      int32_t dst_rank,
                      void* recv_buf,
                      size_t recv_bytes,
                      int32_t src_rank,
                      int32_t tag = 100) const;

  void sendrecv_var(const void* send_buf,
                    size_t send_bytes,
                    int32_t dst_rank,
                    std::vector<uint8_t>& recv_buf,
                    int32_t src_rank,
                    int32_t tag = 200) const;

  void allgather_raw(const void* send_buf, size_t bytes_per_rank, void* recv_buf) const;

  void allgatherv_bytes(const void* send_buf,
                        size_t send_bytes,
                        std::vector<uint8_t>& recv_all,
                        std::vector<size_t>& counts,
                        std::vector<size_t>& displs) const;

  void barrier() const;
  void bcast_raw(void* buf, size_t bytes, int32_t root = 0) const;
  void allreduce_sum_f64(const double* send_buf, double* recv_buf, size_t count) const;
  void allreduce_sum_i64(const int64_t* send_buf, int64_t* recv_buf, size_t count) const;
  void allreduce_max_i32(const int32_t* send_buf, int32_t* recv_buf, size_t count) const;
  void allreduce_max_f64(const double* send_buf, double* recv_buf, size_t count) const;
};

}  // namespace gmd

struct gmd_comm_t {
  std::shared_ptr<gmd::CommBackend> impl;
};

#endif  // GENERATIVEMD_GMD_COMM_HPP
