// SPDX-License-Identifier: GPL-3.0-or-later
// Multi-node distributed communication (MPI + TCP + Loopback) and `gmd_comm_*` C ABI
// implementation, compiled once as pure C++17 (no CUDA/nvcc dependency).

#include "generativemd/gmd_parallel_api.h"
#include "gmd_comm.hpp"
#include "gmd_dynamic_library.hpp"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
#include <mpi.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace gmd {

namespace comm_detail {

struct MpiState {
#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
  MPI_Comm comm = MPI_COMM_NULL;
  bool owns = false;
#endif
};


constexpr uint32_t kTcpMagic = 0x474D4443u;  // "GMDC"

#ifdef MSG_NOSIGNAL
constexpr int kSendNoSig = MSG_NOSIGNAL;
#else
constexpr int kSendNoSig = 0;
#endif

inline int32_t getenv_int(std::initializer_list<const char*> names, int32_t fallback) {
  for (const char* name : names) {
    const char* val = std::getenv(name);
    if (val && val[0] != '\0') {
      char* endp = nullptr;
      const long parsed = std::strtol(val, &endp, 10);
      if (endp != val) return static_cast<int32_t>(parsed);
    }
  }
  return fallback;
}

inline std::string getenv_str(std::initializer_list<const char*> names, const std::string& fallback) {
  for (const char* name : names) {
    const char* val = std::getenv(name);
    if (val && val[0] != '\0') return std::string(val);
  }
  return fallback;
}

inline bool mpi_env_detected() {
  return getenv_int({"PMI_SIZE", "OMPI_COMM_WORLD_SIZE", "MV2_COMM_WORLD_SIZE", "SLURM_NTASKS"},
                    0) > 1 ||
         std::getenv("PMI_RANK") != nullptr ||
         std::getenv("PMIX_RANK") != nullptr ||
         std::getenv("OMPI_COMM_WORLD_RANK") != nullptr;
}

inline void set_nodelay(int fd) {
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
}

inline void write_exact_blocking(int fd, const void* buf, size_t len, int timeout_ms) {
  const uint8_t* ptr = static_cast<const uint8_t*>(buf);
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::send(fd, ptr + off, len - off, kSendNoSig);
    if (n > 0) {
      off += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      struct pollfd pfd {};
      pfd.fd = fd;
      pfd.events = POLLOUT;
      int prc = ::poll(&pfd, 1, timeout_ms);
      if (prc <= 0) {
        throw std::runtime_error("TCP blocking write timed out");
      }
      continue;
    }
    throw std::runtime_error(std::string("TCP write failed: ") + std::strerror(errno));
  }
}

inline void read_exact_blocking(int fd, void* buf, size_t len, int timeout_ms) {
  uint8_t* ptr = static_cast<uint8_t*>(buf);
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::recv(fd, ptr + off, len - off, 0);
    if (n > 0) {
      off += static_cast<size_t>(n);
      continue;
    }
    if (n == 0) {
      throw std::runtime_error("TCP peer closed connection prematurely during bootstrap");
    }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      struct pollfd pfd {};
      pfd.fd = fd;
      pfd.events = POLLIN;
      int prc = ::poll(&pfd, 1, timeout_ms);
      if (prc <= 0) {
        throw std::runtime_error("TCP blocking read timed out");
      }
      continue;
    }
    throw std::runtime_error(std::string("TCP read failed: ") + std::strerror(errno));
  }
}

inline int connect_with_retry(const std::string& host, int32_t port, int timeout_sec) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(std::max(5, timeout_sec));
  std::string port_str = std::to_string(port);

  while (true) {
    struct addrinfo hints {};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    const int gai = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
    if (gai != 0 || !res) {
      throw std::runtime_error("Failed to resolve TCP host '" + host + ":" + port_str + "'");
    }

    int fd = -1;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
      fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
      if (fd < 0) continue;
      set_nodelay(fd);
      if (::connect(fd, p->ai_addr, p->ai_addrlen) == 0) {
        ::freeaddrinfo(res);
        return fd;
      }
      ::close(fd);
      fd = -1;
    }
    ::freeaddrinfo(res);

    if (std::chrono::steady_clock::now() >= deadline) {
      throw std::runtime_error("Timed out connecting to TCP peer " + host + ":" + port_str);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
}

inline int create_listen_socket(int32_t requested_port, int32_t backlog, int32_t& out_bound_port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    throw std::runtime_error(std::string("socket() failed: ") + std::strerror(errno));
  }
  int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

  struct sockaddr_in addr {};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_ANY);
  addr.sin_port = htons(static_cast<uint16_t>(requested_port > 0 ? requested_port : 0));

  if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error("bind(port=" + std::to_string(requested_port) +
                             ") failed: " + std::strerror(err));
  }
  if (::listen(fd, std::max(16, backlog)) != 0) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error(std::string("listen() failed: ") + std::strerror(err));
  }

  struct sockaddr_in bound {};
  socklen_t blen = sizeof(bound);
  if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&bound), &blen) != 0) {
    ::close(fd);
    throw std::runtime_error("getsockname() failed");
  }
  out_bound_port = static_cast<int32_t>(ntohs(bound.sin_port));
  return fd;
}

inline std::string local_ip_of_connected_socket(int fd) {
  struct sockaddr_in local_addr {};
  socklen_t len = sizeof(local_addr);
  if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&local_addr), &len) == 0) {
    char buf[INET_ADDRSTRLEN] = {};
    if (::inet_ntop(AF_INET, &local_addr.sin_addr, buf, sizeof(buf)) != nullptr) {
      return std::string(buf);
    }
  }
  return "127.0.0.1";
}

struct TcpFrameHeader {
  uint32_t magic;
  int32_t tag;
  uint64_t byte_len;
};

struct BootstrapHello {
  uint32_t magic;
  int32_t rank;
  int32_t p2p_port;
  char ip[64];
};

struct PeerEndpoint {
  int32_t p2p_port;
  char ip[64];
};

// Persistent full-mesh TCP socket pool shared across a root communicator and its `split()` children.
struct TcpMesh {
  int32_t world_rank = 0;
  int32_t world_size = 1;
  int32_t timeout_ms = 60000;
  std::vector<int> peer_fds;  // [world_size], -1 for self

  ~TcpMesh() {
    for (int fd : peer_fds) {
      if (fd >= 0) ::close(fd);
    }
    peer_fds.clear();
  }

  static std::shared_ptr<TcpMesh> bootstrap(int32_t rank,
                                            int32_t world_size,
                                            const std::string& master_addr,
                                            int32_t master_port,
                                            int32_t timeout_sec) {
    if (world_size <= 0 || rank < 0 || rank >= world_size) {
      throw std::runtime_error("Invalid TCP world_size/rank: rank=" + std::to_string(rank) +
                               " world_size=" + std::to_string(world_size));
    }
    auto mesh = std::make_shared<TcpMesh>();
    mesh->world_rank = rank;
    mesh->world_size = world_size;
    mesh->timeout_ms = std::max(5, timeout_sec) * 1000;
    mesh->peer_fds.assign(world_size, -1);
    if (world_size == 1) return mesh;

    // 1. Open rank-local ephemeral P2P listen socket before contacting rank 0.
    int32_t my_p2p_port = 0;
    int p2p_listen_fd = create_listen_socket(/*requested_port=*/0, world_size + 16, my_p2p_port);

    std::vector<PeerEndpoint> directory(world_size);
    try {
      if (rank == 0) {
        int32_t bound_master = 0;
        int master_listen_fd = -1;
        // Retry bind briefly in case an ephemeral test port just exited TIME_WAIT.
        const auto bind_deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(std::min(10, std::max(2, timeout_sec)));
        while (true) {
          try {
            master_listen_fd = create_listen_socket(master_port, world_size + 16, bound_master);
            break;
          } catch (...) {
            if (std::chrono::steady_clock::now() >= bind_deadline) throw;
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
          }
        }

        std::vector<int> ctrl_fds;
        ctrl_fds.reserve(world_size - 1);
        std::vector<bool> seen(world_size, false);
        seen[0] = true;
        std::string rank0_ip = master_addr;

        try {
          for (int32_t cnt = 1; cnt < world_size; ++cnt) {
            struct pollfd pfd {};
            pfd.fd = master_listen_fd;
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, mesh->timeout_ms) <= 0) {
              throw std::runtime_error("Timed out waiting for all TCP ranks to join master");
            }
            int cfd = ::accept(master_listen_fd, nullptr, nullptr);
            if (cfd < 0) {
              throw std::runtime_error(std::string("accept(master) failed: ") + std::strerror(errno));
            }
            set_nodelay(cfd);
            ctrl_fds.push_back(cfd);
            if (cnt == 1) {
              rank0_ip = local_ip_of_connected_socket(cfd);
            }

            BootstrapHello hello{};
            read_exact_blocking(cfd, &hello, sizeof(hello), mesh->timeout_ms);
            if (hello.magic != kTcpMagic || hello.rank <= 0 || hello.rank >= world_size ||
                seen[hello.rank]) {
              throw std::runtime_error("Invalid or duplicate rank handshake during TCP bootstrap");
            }
            seen[hello.rank] = true;
            directory[hello.rank].p2p_port = hello.p2p_port;
            std::memset(directory[hello.rank].ip, 0, sizeof(directory[hello.rank].ip));
            const size_t hlen = ::strnlen(hello.ip, sizeof(hello.ip));
            std::memcpy(directory[hello.rank].ip, hello.ip,
                        std::min(hlen, sizeof(directory[hello.rank].ip) - 1));
          }

          directory[0].p2p_port = my_p2p_port;
          std::memset(directory[0].ip, 0, sizeof(directory[0].ip));
          std::memcpy(directory[0].ip, rank0_ip.c_str(),
                      std::min(rank0_ip.size(), sizeof(directory[0].ip) - 1));

          for (int cfd : ctrl_fds) {
            write_exact_blocking(cfd, directory.data(),
                                 directory.size() * sizeof(PeerEndpoint), mesh->timeout_ms);
            ::close(cfd);
          }
          ctrl_fds.clear();
          ::close(master_listen_fd);
        } catch (...) {
          for (int cfd : ctrl_fds) ::close(cfd);
          if (master_listen_fd >= 0) ::close(master_listen_fd);
          throw;
        }
      } else {
        int cfd = connect_with_retry(master_addr, master_port, timeout_sec);
        try {
          const std::string my_ip = local_ip_of_connected_socket(cfd);
          BootstrapHello hello{};
          hello.magic = kTcpMagic;
          hello.rank = rank;
          hello.p2p_port = my_p2p_port;
          std::memcpy(hello.ip, my_ip.c_str(),
                      std::min(my_ip.size(), sizeof(hello.ip) - 1));
          write_exact_blocking(cfd, &hello, sizeof(hello), mesh->timeout_ms);
          read_exact_blocking(cfd, directory.data(),
                              directory.size() * sizeof(PeerEndpoint), mesh->timeout_ms);
          ::close(cfd);
        } catch (...) {
          ::close(cfd);
          throw;
        }
      }

      // 2. Establish persistent P2P mesh: lower rank connects to higher rank (`u < v`).
      for (int32_t v = rank + 1; v < world_size; ++v) {
        int pfd = connect_with_retry(directory[v].ip, directory[v].p2p_port, timeout_sec);
        uint32_t handshake[2] = {kTcpMagic, static_cast<uint32_t>(rank)};
        write_exact_blocking(pfd, handshake, sizeof(handshake), mesh->timeout_ms);
        mesh->peer_fds[v] = pfd;
      }
      for (int32_t cnt = 0; cnt < rank; ++cnt) {
        struct pollfd pfd {};
        pfd.fd = p2p_listen_fd;
        pfd.events = POLLIN;
        if (::poll(&pfd, 1, mesh->timeout_ms) <= 0) {
          throw std::runtime_error("Timed out accepting TCP P2P mesh socket");
        }
        int afd = ::accept(p2p_listen_fd, nullptr, nullptr);
        if (afd < 0) {
          throw std::runtime_error(std::string("accept(p2p) failed: ") + std::strerror(errno));
        }
        set_nodelay(afd);
        uint32_t handshake[2] = {};
        read_exact_blocking(afd, handshake, sizeof(handshake), mesh->timeout_ms);
        const int32_t peer_u = static_cast<int32_t>(handshake[1]);
        if (handshake[0] != kTcpMagic || peer_u < 0 || peer_u >= rank ||
            mesh->peer_fds[peer_u] >= 0) {
          ::close(afd);
          throw std::runtime_error("Invalid P2P handshake on TCP mesh");
        }
        mesh->peer_fds[peer_u] = afd;
      }
      ::close(p2p_listen_fd);
      return mesh;
    } catch (...) {
      if (p2p_listen_fd >= 0) ::close(p2p_listen_fd);
      throw;
    }
  }

  // Full-duplex deadlock-free framed P2P sendrecv using non-blocking sockets + `poll()`.
  // Handles `dst_world < 0` (no send), `src_world < 0` (no recv), `dst_world == src_world`
  // (same bidirectional socket!), and both fixed-length (`fixed_recv != nullptr`) and
  // variable-length (`dyn_recv != nullptr`) payloads in ONE single round-trip!
  void sendrecv_framed(int32_t dst_world,
                       const void* send_buf,
                       size_t send_bytes,
                       int32_t src_world,
                       void* fixed_recv,
                       size_t fixed_recv_bytes,
                       std::vector<uint8_t>* dyn_recv,
                       int32_t tag) const {
    if (dst_world == world_rank && src_world == world_rank) {
      if (dyn_recv) {
        dyn_recv->resize(send_bytes);
        if (send_bytes > 0) std::memcpy(dyn_recv->data(), send_buf, send_bytes);
      } else {
        if (send_bytes != fixed_recv_bytes) {
          throw std::runtime_error("Self sendrecv size mismatch");
        }
        if (send_bytes > 0) std::memcpy(fixed_recv, send_buf, send_bytes);
      }
      return;
    }

    const bool do_send = (dst_world >= 0 && dst_world != world_rank);
    const bool do_recv = (src_world >= 0 && src_world != world_rank);

    // Handle asymmetric self-copy if one side is self and the other is remote/none (rare)
    if (dst_world == world_rank || src_world == world_rank) {
      throw std::runtime_error("Asymmetric self/remote sendrecv is invalid");
    }

    const int fd_out = do_send ? peer_fds[dst_world] : -1;
    const int fd_in = do_recv ? peer_fds[src_world] : -1;

    TcpFrameHeader out_hdr{kTcpMagic, tag, static_cast<uint64_t>(send_bytes)};
    TcpFrameHeader in_hdr{};

    size_t tx_hdr_off = do_send ? 0 : sizeof(TcpFrameHeader);
    size_t tx_body_off = do_send ? 0 : send_bytes;
    size_t rx_hdr_off = do_recv ? 0 : sizeof(TcpFrameHeader);
    size_t rx_body_off = 0;
    size_t rx_body_total = 0;
    bool rx_hdr_parsed = !do_recv;
    uint8_t* rx_body_ptr = static_cast<uint8_t*>(fixed_recv);

    auto tx_done = [&]() {
      return tx_hdr_off >= sizeof(TcpFrameHeader) && tx_body_off >= send_bytes;
    };
    auto rx_done = [&]() { return rx_hdr_parsed && rx_body_off >= rx_body_total; };

    while (!tx_done() || !rx_done()) {
      bool made_progress = false;

      if (!tx_done()) {
        if (tx_hdr_off < sizeof(TcpFrameHeader)) {
          const uint8_t* p = reinterpret_cast<const uint8_t*>(&out_hdr) + tx_hdr_off;
          ssize_t n = ::send(fd_out, p, sizeof(TcpFrameHeader) - tx_hdr_off,
                             MSG_DONTWAIT | kSendNoSig);
          if (n > 0) {
            tx_hdr_off += static_cast<size_t>(n);
            made_progress = true;
          } else if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
            throw std::runtime_error(std::string("TCP P2P send(hdr) failed: ") + std::strerror(errno));
          }
        }
        if (tx_hdr_off >= sizeof(TcpFrameHeader) && tx_body_off < send_bytes) {
          const uint8_t* p = static_cast<const uint8_t*>(send_buf) + tx_body_off;
          ssize_t n = ::send(fd_out, p, send_bytes - tx_body_off, MSG_DONTWAIT | kSendNoSig);
          if (n > 0) {
            tx_body_off += static_cast<size_t>(n);
            made_progress = true;
          } else if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
            throw std::runtime_error(std::string("TCP P2P send(body) failed: ") + std::strerror(errno));
          }
        }
      }

      if (!rx_done()) {
        if (!rx_hdr_parsed) {
          uint8_t* p = reinterpret_cast<uint8_t*>(&in_hdr) + rx_hdr_off;
          ssize_t n = ::recv(fd_in, p, sizeof(TcpFrameHeader) - rx_hdr_off, MSG_DONTWAIT);
          if (n > 0) {
            rx_hdr_off += static_cast<size_t>(n);
            made_progress = true;
            if (rx_hdr_off >= sizeof(TcpFrameHeader)) {
              if (in_hdr.magic != kTcpMagic || in_hdr.tag != tag) {
                throw std::runtime_error("TCP P2P frame magic/tag mismatch (expected tag=" +
                                         std::to_string(tag) + ", got " +
                                         std::to_string(in_hdr.tag) + ")");
              }
              rx_body_total = static_cast<size_t>(in_hdr.byte_len);
              if (dyn_recv) {
                dyn_recv->resize(rx_body_total);
                rx_body_ptr = rx_body_total > 0 ? dyn_recv->data() : nullptr;
              } else {
                if (rx_body_total != fixed_recv_bytes) {
                  throw std::runtime_error("TCP P2P fixed payload size mismatch");
                }
                rx_body_ptr = static_cast<uint8_t*>(fixed_recv);
              }
              rx_hdr_parsed = true;
            }
          } else if (n == 0) {
            throw std::runtime_error("TCP peer closed P2P socket unexpectedly");
          } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
            throw std::runtime_error(std::string("TCP P2P recv(hdr) failed: ") + std::strerror(errno));
          }
        }
        if (rx_hdr_parsed && rx_body_off < rx_body_total) {
          ssize_t n = ::recv(fd_in, rx_body_ptr + rx_body_off, rx_body_total - rx_body_off,
                             MSG_DONTWAIT);
          if (n > 0) {
            rx_body_off += static_cast<size_t>(n);
            made_progress = true;
          } else if (n == 0) {
            throw std::runtime_error("TCP peer closed P2P socket mid-frame");
          } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
            throw std::runtime_error(std::string("TCP P2P recv(body) failed: ") + std::strerror(errno));
          }
        }
      }

      if (!made_progress && (!tx_done() || !rx_done())) {
        struct pollfd pfds[2] = {};
        nfds_t npfds = 0;
        if (!tx_done() && !rx_done() && fd_out == fd_in) {
          pfds[0].fd = fd_out;
          pfds[0].events = POLLIN | POLLOUT;
          npfds = 1;
        } else {
          if (!tx_done()) {
            pfds[npfds].fd = fd_out;
            pfds[npfds].events = POLLOUT;
            ++npfds;
          }
          if (!rx_done()) {
            pfds[npfds].fd = fd_in;
            pfds[npfds].events = POLLIN;
            ++npfds;
          }
        }
        int prc = ::poll(pfds, npfds, timeout_ms);
        if (prc == 0) {
          throw std::runtime_error("TCP P2P sendrecv timed out");
        }
        if (prc < 0 && errno != EINTR) {
          throw std::runtime_error(std::string("poll() failed: ") + std::strerror(errno));
        }
      }
    }
  }
};

#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
inline void ensure_mpi_initialized() {
  static std::once_flag s_mpi_once;
  std::call_once(s_mpi_once, []() {
    int inited = 0;
    MPI_Initialized(&inited);
    if (!inited) {
      int provided = 0;
      MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &provided);
      std::atexit([]() {
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) {
          MPI_Finalize();
        }
      });
    }
  });
}
#endif

}  // namespace comm_detail

CommBackend::CommBackend() : mpi_(std::make_unique<comm_detail::MpiState>()) {}

CommBackend::~CommBackend() {
#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
    if (mpi_->owns && mpi_->comm != MPI_COMM_NULL && mpi_->comm != MPI_COMM_WORLD) {
      int finalized = 0;
      MPI_Finalized(&finalized);
      if (!finalized) {
        MPI_Comm_free(&mpi_->comm);
      }
      mpi_->comm = MPI_COMM_NULL;
    }
#endif
  }

const char* CommBackend::backend_name() const {
    switch (kind) {
      case Kind::kMpi:
        return "mpi";
      case Kind::kTcp:
        return "tcp";
      default:
        return "loopback";
    }
  }

std::shared_ptr<CommBackend> CommBackend::create_loopback(int32_t local_rank) {
    auto c = std::make_shared<CommBackend>();
    c->kind = Kind::kLoopback;
    c->rank_ = 0;
    c->size_ = 1;
    c->local_rank_ = std::max(0, local_rank);
    return c;
  }

std::shared_ptr<CommBackend> CommBackend::create(const std::string& requested_backend,
                                             int32_t req_rank,
                                             int32_t req_world_size,
                                             int32_t req_local_rank,
                                             const std::string& req_master_addr,
                                             int32_t req_master_port,
                                             int32_t timeout_sec) {
    std::string mode = requested_backend.empty() ? "auto" : requested_backend;
    for (char& ch : mode) {
      if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }

    const int32_t env_world =
        comm_detail::getenv_int({"WORLD_SIZE", "GMD_WORLD_SIZE"}, 0);
    const int32_t env_rank =
        comm_detail::getenv_int({"RANK", "GMD_RANK", "SLURM_PROCID"}, -1);
    const int32_t env_lrank =
        comm_detail::getenv_int(
            {"LOCAL_RANK", "GMD_LOCAL_RANK", "SLURM_LOCALID",
             "OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID"},
            -1);

    if (mode == "auto") {
#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
      int mpi_already = 0;
      MPI_Initialized(&mpi_already);
      if (mpi_already || comm_detail::mpi_env_detected()) {
        mode = "mpi";
      } else
#endif
      if (req_world_size > 1 || env_world > 1) {
        mode = "tcp";
      } else {
        mode = "loopback";
      }
    }

    if (mode == "loopback" || mode == "single" || mode == "none") {
      const int32_t lr = (req_local_rank >= 0) ? req_local_rank : std::max(0, env_lrank);
      return create_loopback(lr);
    }

    if (mode == "mpi") {
#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
      comm_detail::ensure_mpi_initialized();
      auto c = std::make_shared<CommBackend>();
      c->kind = Kind::kMpi;
      MPI_Comm_dup(MPI_COMM_WORLD, &c->mpi_->comm);
      c->mpi_->owns = true;
      MPI_Comm_rank(c->mpi_->comm, &c->rank_);
      MPI_Comm_size(c->mpi_->comm, &c->size_);
      if (req_local_rank >= 0) {
        c->local_rank_ = req_local_rank;
      } else if (env_lrank >= 0) {
        c->local_rank_ = env_lrank;
      } else {
        MPI_Comm shm_comm = MPI_COMM_NULL;
        MPI_Comm_split_type(c->mpi_->comm, MPI_COMM_TYPE_SHARED, c->rank_, MPI_INFO_NULL, &shm_comm);
        MPI_Comm_rank(shm_comm, &c->local_rank_);
        MPI_Comm_free(&shm_comm);
      }
      return c;
#else
      throw std::runtime_error(
          "GenerativeMD was built without MPI support (GMD_HAS_MPI=0); use backend='tcp' or rebuild with MPI");
#endif
    }

    if (mode == "tcp") {
      const int32_t ws = (req_world_size > 0)
                             ? req_world_size
                             : comm_detail::getenv_int(
                                   {"WORLD_SIZE", "GMD_WORLD_SIZE", "SLURM_NTASKS"}, 1);
      const int32_t rk = (req_rank >= 0) ? req_rank : std::max(0, env_rank);
      const int32_t lr = (req_local_rank >= 0)
                             ? req_local_rank
                             : (env_lrank >= 0 ? env_lrank : rk);
      const std::string addr =
          !req_master_addr.empty()
              ? req_master_addr
              : comm_detail::getenv_str({"MASTER_ADDR", "GMD_MASTER_ADDR"}, "127.0.0.1");
      const int32_t port =
          (req_master_port > 0)
              ? req_master_port
              : comm_detail::getenv_int({"MASTER_PORT", "GMD_MASTER_PORT"}, 29500);
      if (ws == 1) return create_loopback(lr);

      auto c = std::make_shared<CommBackend>();
      c->kind = Kind::kTcp;
      c->rank_ = rk;
      c->size_ = ws;
      c->local_rank_ = lr;
      c->tcp_mesh_ =
          comm_detail::TcpMesh::bootstrap(rk, ws, addr, port, timeout_sec > 0 ? timeout_sec : 60);
      c->sub_to_world_.resize(ws);
      for (int32_t i = 0; i < ws; ++i) c->sub_to_world_[i] = i;
      return c;
    }

    throw std::runtime_error("Unknown distributed communication backend: " + requested_backend);
  }

std::shared_ptr<CommBackend> CommBackend::split(int32_t color, int32_t key) {
    if (size_ == 1 || kind == Kind::kLoopback) {
      return create_loopback(local_rank_);
    }

#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
    if (kind == Kind::kMpi) {
      auto sub = std::make_shared<CommBackend>();
      sub->kind = Kind::kMpi;
      sub->local_rank_ = local_rank_;
      MPI_Comm_split(mpi_->comm, color, key, &sub->mpi_->comm);
      sub->mpi_->owns = true;
      MPI_Comm_rank(sub->mpi_->comm, &sub->rank_);
      MPI_Comm_size(sub->mpi_->comm, &sub->size_);
      return sub;
    }
#endif

    // TCP sub-communicator split over shared persistent TcpMesh
    struct SplitEntry {
      int32_t color;
      int32_t key;
      int32_t old_rank;
      int32_t world_rank;
    };
    SplitEntry mine{color, key, rank_, sub_to_world_[rank_]};
    std::vector<SplitEntry> all(size_);
    allgather_raw(&mine, sizeof(SplitEntry), all.data());

    std::vector<SplitEntry> group;
    group.reserve(size_);
    for (const auto& e : all) {
      if (e.color == color) group.push_back(e);
    }
    std::sort(group.begin(), group.end(), [](const SplitEntry& a, const SplitEntry& b) {
      if (a.key != b.key) return a.key < b.key;
      return a.old_rank < b.old_rank;
    });

    auto sub = std::make_shared<CommBackend>();
    sub->kind = Kind::kTcp;
    sub->local_rank_ = local_rank_;
    sub->tcp_mesh_ = tcp_mesh_;
    sub->size_ = static_cast<int32_t>(group.size());
    sub->sub_to_world_.resize(sub->size_);
    for (int32_t i = 0; i < sub->size_; ++i) {
      sub->sub_to_world_[i] = group[i].world_rank;
      if (group[i].old_rank == rank_) sub->rank_ = i;
    }
    return sub;
  }

bool CommBackend::cuda_aware_mpi() const {
#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
    if (kind != Kind::kMpi) return false;
    static const bool supported = []() -> bool {
      if (const char* env = std::getenv("GMD_CUDA_AWARE_MPI")) {
        if (env[0] == '1' || env[0] == 't' || env[0] == 'T' || env[0] == 'y' || env[0] == 'Y') {
          return true;
        }
        if (env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N') {
          return false;
        }
      }
      // Runtime-probe OpenMPI (`MPIX_Query_cuda_support`) and MPICH (`MPIX_GPU_query_support`)
      // via DynamicLibrary::process_symbol so libgmd_core has zero link-time dependency on
      // vendor-specific MPIX symbols.
      using OmpiQueryFn = int (*)();
      if (auto* fn = gmd::dev::DynamicLibrary::process_symbol<OmpiQueryFn>(
              "MPIX_Query_cuda_support")) {
        if (fn() == 1) return true;
      }
      using MpichQueryFn = int (*)(int, int*);
      if (auto* fn = gmd::dev::DynamicLibrary::process_symbol<MpichQueryFn>(
              "MPIX_GPU_query_support")) {
        int flag = 0;
        if (fn(0 /* MPIX_GPU_SUPPORT_CUDA */, &flag) == MPI_SUCCESS && flag != 0) return true;
      }
      return false;
    }();
    return supported;
#else
    return false;
#endif
  }

void CommBackend::sendrecv_fixed(const void* send_buf,
                      size_t send_bytes,
                      int32_t dst_rank,
                      void* recv_buf,
                      size_t recv_bytes,
                      int32_t src_rank,
                      int32_t tag) const {
    if (dst_rank == rank_ && src_rank == rank_) {
      if (send_bytes != recv_bytes) {
        throw std::runtime_error("Self sendrecv_fixed byte count mismatch");
      }
      if (send_bytes > 0 && send_buf != recv_buf) {
        std::memcpy(recv_buf, send_buf, send_bytes);
      }
      return;
    }

#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
    if (kind == Kind::kMpi) {
      uint8_t dummy = 0;
      const void* sp = (send_bytes > 0 && send_buf) ? send_buf : &dummy;
      void* rp = (recv_bytes > 0 && recv_buf) ? recv_buf : &dummy;
      const int dst = (dst_rank >= 0) ? dst_rank : MPI_PROC_NULL;
      const int src = (src_rank >= 0) ? src_rank : MPI_PROC_NULL;
      MPI_Sendrecv(sp, static_cast<int>(send_bytes), MPI_BYTE, dst, tag,
                   rp, static_cast<int>(recv_bytes), MPI_BYTE, src, tag,
                   mpi_->comm, MPI_STATUS_IGNORE);
      return;
    }
#endif

    if (kind == Kind::kTcp) {
      const int32_t dst_w = (dst_rank >= 0) ? sub_to_world_[dst_rank] : -1;
      const int32_t src_w = (src_rank >= 0) ? sub_to_world_[src_rank] : -1;
      tcp_mesh_->sendrecv_framed(dst_w, send_buf, send_bytes, src_w,
                                 recv_buf, recv_bytes, nullptr, tag);
      return;
    }
  }

void CommBackend::sendrecv_var(const void* send_buf,
                    size_t send_bytes,
                    int32_t dst_rank,
                    std::vector<uint8_t>& recv_buf,
                    int32_t src_rank,
                    int32_t tag) const {
    if (dst_rank == rank_ && src_rank == rank_) {
      recv_buf.resize(send_bytes);
      if (send_bytes > 0) std::memcpy(recv_buf.data(), send_buf, send_bytes);
      return;
    }

#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
    if (kind == Kind::kMpi) {
      uint64_t send_len = static_cast<uint64_t>(send_bytes);
      uint64_t recv_len = 0;
      const int dst = (dst_rank >= 0) ? dst_rank : MPI_PROC_NULL;
      const int src = (src_rank >= 0) ? src_rank : MPI_PROC_NULL;
      MPI_Sendrecv(&send_len, 1, MPI_UINT64_T, dst, tag,
                   &recv_len, 1, MPI_UINT64_T, src, tag,
                   mpi_->comm, MPI_STATUS_IGNORE);
      recv_buf.resize(static_cast<size_t>(recv_len));
      if (send_len > 0 || recv_len > 0) {
        uint8_t dummy = 0;
        const void* sp = (send_len > 0 && send_buf) ? send_buf : &dummy;
        void* rp = (recv_len > 0) ? recv_buf.data() : &dummy;
        MPI_Sendrecv(sp, static_cast<int>(send_len), MPI_BYTE, dst, tag + 1,
                     rp, static_cast<int>(recv_len), MPI_BYTE, src, tag + 1,
                     mpi_->comm, MPI_STATUS_IGNORE);
      }
      return;
    }
#endif

    if (kind == Kind::kTcp) {
      const int32_t dst_w = (dst_rank >= 0) ? sub_to_world_[dst_rank] : -1;
      const int32_t src_w = (src_rank >= 0) ? sub_to_world_[src_rank] : -1;
      tcp_mesh_->sendrecv_framed(dst_w, send_buf, send_bytes, src_w,
                                 nullptr, 0, &recv_buf, tag);
      return;
    }
    recv_buf.clear();
  }

  // Ring allgather for fixed-size per-rank buffers (`bytes_per_rank * size_` total output).
void CommBackend::allgather_raw(const void* send_buf, size_t bytes_per_rank, void* recv_buf) const {
    if (bytes_per_rank == 0) return;
    if (size_ == 1 || kind == Kind::kLoopback) {
      if (send_buf != recv_buf) std::memcpy(recv_buf, send_buf, bytes_per_rank);
      return;
    }

#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
    if (kind == Kind::kMpi) {
      MPI_Allgather(send_buf, static_cast<int>(bytes_per_rank), MPI_BYTE,
                    recv_buf, static_cast<int>(bytes_per_rank), MPI_BYTE, mpi_->comm);
      return;
    }
#endif

    uint8_t* out = static_cast<uint8_t*>(recv_buf);
    std::memcpy(out + static_cast<size_t>(rank_) * bytes_per_rank, send_buf, bytes_per_rank);
    const int32_t next = (rank_ + 1) % size_;
    const int32_t prev = (rank_ - 1 + size_) % size_;
    for (int32_t step = 0; step < size_ - 1; ++step) {
      const int32_t send_slot = (rank_ - step + size_) % size_;
      const int32_t recv_slot = (rank_ - step - 1 + size_) % size_;
      sendrecv_fixed(out + static_cast<size_t>(send_slot) * bytes_per_rank, bytes_per_rank, next,
                     out + static_cast<size_t>(recv_slot) * bytes_per_rank, bytes_per_rank, prev,
                     300 + (step & 1023));
    }
  }

void CommBackend::allgatherv_bytes(const void* send_buf,
                        size_t send_bytes,
                        std::vector<uint8_t>& recv_all,
                        std::vector<size_t>& counts,
                        std::vector<size_t>& displs) const {
    counts.assign(size_, 0);
    displs.assign(size_, 0);
    if (size_ == 1 || kind == Kind::kLoopback) {
      counts[0] = send_bytes;
      recv_all.resize(send_bytes);
      if (send_bytes > 0 && send_buf) std::memcpy(recv_all.data(), send_buf, send_bytes);
      return;
    }

    uint64_t my_cnt = static_cast<uint64_t>(send_bytes);
    std::vector<uint64_t> all_cnts(size_, 0);
    allgather_raw(&my_cnt, sizeof(uint64_t), all_cnts.data());

    size_t total = 0;
    for (int32_t r = 0; r < size_; ++r) {
      counts[r] = static_cast<size_t>(all_cnts[r]);
      displs[r] = total;
      total += counts[r];
    }
    recv_all.resize(total);
    if (total == 0) return;

#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
    if (kind == Kind::kMpi) {
      std::vector<int> icnts(size_), idispls(size_);
      for (int32_t r = 0; r < size_; ++r) {
        icnts[r] = static_cast<int>(counts[r]);
        idispls[r] = static_cast<int>(displs[r]);
      }
      uint8_t dummy = 0;
      const void* sp = (send_bytes > 0 && send_buf) ? send_buf : &dummy;
      MPI_Allgatherv(sp, static_cast<int>(send_bytes), MPI_BYTE,
                     recv_all.data(), icnts.data(), idispls.data(), MPI_BYTE, mpi_->comm);
      return;
    }
#endif

    // Ring variable-length allgather across TCP mesh
    if (send_bytes > 0 && send_buf) {
      std::memcpy(recv_all.data() + displs[rank_], send_buf, send_bytes);
    }
    const int32_t next = (rank_ + 1) % size_;
    const int32_t prev = (rank_ - 1 + size_) % size_;
    for (int32_t step = 0; step < size_ - 1; ++step) {
      const int32_t send_slot = (rank_ - step + size_) % size_;
      const int32_t recv_slot = (rank_ - step - 1 + size_) % size_;
      sendrecv_fixed(recv_all.data() + displs[send_slot], counts[send_slot], next,
                     recv_all.data() + displs[recv_slot], counts[recv_slot], prev,
                     400 + (step & 1023));
    }
  }

void CommBackend::barrier() const {
    if (size_ <= 1 || kind == Kind::kLoopback) return;
#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
    if (kind == Kind::kMpi) {
      MPI_Barrier(mpi_->comm);
      return;
    }
#endif
    uint8_t tok = 1;
    std::vector<uint8_t> all(size_, 0);
    allgather_raw(&tok, 1, all.data());
  }

void CommBackend::bcast_raw(void* buf, size_t bytes, int32_t root) const {
    if (bytes == 0 || size_ <= 1 || kind == Kind::kLoopback) return;
#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
    if (kind == Kind::kMpi) {
      MPI_Bcast(buf, static_cast<int>(bytes), MPI_BYTE, root, mpi_->comm);
      return;
    }
#endif
    // Binomial tree broadcast rooted at `root`
    const int32_t rel_rank = (rank_ - root + size_) % size_;
    for (int32_t mask = 1; mask < size_; mask <<= 1) {
      if (rel_rank < mask) {
        const int32_t dst_rel = rel_rank + mask;
        if (dst_rel < size_) {
          const int32_t dst = (root + dst_rel) % size_;
          sendrecv_fixed(buf, bytes, dst, nullptr, 0, -1, 500 + mask);
        }
      } else if (rel_rank < (mask << 1)) {
        const int32_t src_rel = rel_rank - mask;
        const int32_t src = (root + src_rel) % size_;
        sendrecv_fixed(nullptr, 0, -1, buf, bytes, src, 500 + mask);
      }
    }
  }

void CommBackend::allreduce_sum_f64(const double* send_buf, double* recv_buf, size_t count) const {
    if (count == 0) return;
    if (size_ == 1 || kind == Kind::kLoopback) {
      if (send_buf != recv_buf) std::memcpy(recv_buf, send_buf, count * sizeof(double));
      return;
    }
#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
    if (kind == Kind::kMpi) {
      if (send_buf == recv_buf) {
        MPI_Allreduce(MPI_IN_PLACE, recv_buf, static_cast<int>(count), MPI_DOUBLE, MPI_SUM, mpi_->comm);
      } else {
        MPI_Allreduce(send_buf, recv_buf, static_cast<int>(count), MPI_DOUBLE, MPI_SUM, mpi_->comm);
      }
      return;
    }
#endif
    // Deterministic rank-ordered reduction across TCP ranks (bit-identical IEEE-754 sum!)
    std::vector<double> gathered(static_cast<size_t>(size_) * count);
    allgather_raw(send_buf, count * sizeof(double), gathered.data());
    for (size_t i = 0; i < count; ++i) {
      double acc = 0.0;
      for (int32_t r = 0; r < size_; ++r) acc += gathered[static_cast<size_t>(r) * count + i];
      recv_buf[i] = acc;
    }
  }

void CommBackend::allreduce_sum_i64(const int64_t* send_buf, int64_t* recv_buf, size_t count) const {
    if (count == 0) return;
    if (size_ == 1 || kind == Kind::kLoopback) {
      if (send_buf != recv_buf) std::memcpy(recv_buf, send_buf, count * sizeof(int64_t));
      return;
    }
#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
    if (kind == Kind::kMpi) {
      if (send_buf == recv_buf) {
        MPI_Allreduce(MPI_IN_PLACE, recv_buf, static_cast<int>(count), MPI_INT64_T, MPI_SUM, mpi_->comm);
      } else {
        MPI_Allreduce(send_buf, recv_buf, static_cast<int>(count), MPI_INT64_T, MPI_SUM, mpi_->comm);
      }
      return;
    }
#endif
    std::vector<int64_t> gathered(static_cast<size_t>(size_) * count);
    allgather_raw(send_buf, count * sizeof(int64_t), gathered.data());
    for (size_t i = 0; i < count; ++i) {
      int64_t acc = 0;
      for (int32_t r = 0; r < size_; ++r) acc += gathered[static_cast<size_t>(r) * count + i];
      recv_buf[i] = acc;
    }
  }

void CommBackend::allreduce_max_i32(const int32_t* send_buf, int32_t* recv_buf, size_t count) const {
    if (count == 0) return;
    if (size_ == 1 || kind == Kind::kLoopback) {
      if (send_buf != recv_buf) std::memcpy(recv_buf, send_buf, count * sizeof(int32_t));
      return;
    }
#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
    if (kind == Kind::kMpi) {
      if (send_buf == recv_buf) {
        MPI_Allreduce(MPI_IN_PLACE, recv_buf, static_cast<int>(count), MPI_INT32_T, MPI_MAX, mpi_->comm);
      } else {
        MPI_Allreduce(send_buf, recv_buf, static_cast<int>(count), MPI_INT32_T, MPI_MAX, mpi_->comm);
      }
      return;
    }
#endif
    std::vector<int32_t> gathered(static_cast<size_t>(size_) * count);
    allgather_raw(send_buf, count * sizeof(int32_t), gathered.data());
    for (size_t i = 0; i < count; ++i) {
      int32_t mx = gathered[i];
      for (int32_t r = 1; r < size_; ++r) {
        mx = std::max(mx, gathered[static_cast<size_t>(r) * count + i]);
      }
      recv_buf[i] = mx;
    }
  }

void CommBackend::allreduce_max_f64(const double* send_buf, double* recv_buf, size_t count) const {
    if (count == 0) return;
    if (size_ == 1 || kind == Kind::kLoopback) {
      if (send_buf != recv_buf) std::memcpy(recv_buf, send_buf, count * sizeof(double));
      return;
    }
#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
    if (kind == Kind::kMpi) {
      if (send_buf == recv_buf) {
        MPI_Allreduce(MPI_IN_PLACE, recv_buf, static_cast<int>(count), MPI_DOUBLE, MPI_MAX, mpi_->comm);
      } else {
        MPI_Allreduce(send_buf, recv_buf, static_cast<int>(count), MPI_DOUBLE, MPI_MAX, mpi_->comm);
      }
      return;
    }
#endif
    std::vector<double> gathered(static_cast<size_t>(size_) * count);
    allgather_raw(send_buf, count * sizeof(double), gathered.data());
    for (size_t i = 0; i < count; ++i) {
      double mx = gathered[i];
      for (int32_t r = 1; r < size_; ++r) {
        mx = std::max(mx, gathered[static_cast<size_t>(r) * count + i]);
      }
      recv_buf[i] = mx;
    }
  }
}  // namespace gmd

namespace {
thread_local std::string g_comm_last_error;
}  // namespace

// ============================================================================
// Public C ABI: `gmd_comm_*`
// ============================================================================
extern "C" {

int32_t gmd_comm_has_mpi(void) {
#if defined(GMD_HAS_MPI) && GMD_HAS_MPI
  return 1;
#else
  return 0;
#endif
}

int32_t gmd_comm_create(const gmd_comm_desc_t* desc, gmd_comm_handle_t* out_comm) {
  if (!out_comm) {
    g_comm_last_error = "out_comm is null";
    return 1;
  }
  *out_comm = nullptr;
  try {
    std::string backend = (desc && desc->backend) ? desc->backend : "auto";
    const int32_t rank = desc ? desc->rank : -1;
    const int32_t ws = desc ? desc->world_size : 0;
    const int32_t lr = desc ? desc->local_rank : -1;
    std::string addr = (desc && desc->master_addr) ? desc->master_addr : "";
    const int32_t port = desc ? desc->master_port : 0;
    const int32_t timeout = desc ? desc->timeout_sec : 60;

    auto impl = gmd::CommBackend::create(backend, rank, ws, lr, addr, port, timeout);
    auto* wrap = new gmd_comm_t{std::move(impl)};
    *out_comm = wrap;
    return 0;
  } catch (const std::exception& ex) {
    g_comm_last_error = ex.what();
    return 1;
  }
}

void gmd_comm_destroy(gmd_comm_handle_t comm) {
  delete comm;
}

const char* gmd_comm_backend(gmd_comm_handle_t comm) {
  return (comm && comm->impl) ? comm->impl->backend_name() : "none";
}

int32_t gmd_comm_rank(gmd_comm_handle_t comm) {
  return (comm && comm->impl) ? comm->impl->rank() : 0;
}

int32_t gmd_comm_size(gmd_comm_handle_t comm) {
  return (comm && comm->impl) ? comm->impl->size() : 1;
}

int32_t gmd_comm_local_rank(gmd_comm_handle_t comm) {
  return (comm && comm->impl) ? comm->impl->local_rank() : 0;
}

int32_t gmd_comm_split(gmd_comm_handle_t comm,
                       int32_t color,
                       int32_t key,
                       gmd_comm_handle_t* out_sub) {
  if (!comm || !comm->impl || !out_sub) return 1;
  *out_sub = nullptr;
  try {
    auto sub = comm->impl->split(color, key);
    *out_sub = new gmd_comm_t{std::move(sub)};
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_comm_barrier(gmd_comm_handle_t comm) {
  if (!comm || !comm->impl) return 1;
  try {
    comm->impl->barrier();
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_comm_bcast_f64(gmd_comm_handle_t comm, double* buf, int64_t count, int32_t root) {
  if (!comm || !comm->impl || (count > 0 && !buf)) return 1;
  try {
    comm->impl->bcast_raw(buf, static_cast<size_t>(std::max<int64_t>(0, count)) * sizeof(double),
                          root);
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_comm_allreduce_sum_f64(gmd_comm_handle_t comm,
                                   const double* send_buf,
                                   double* recv_buf,
                                   int64_t count) {
  if (!comm || !comm->impl || (count > 0 && (!send_buf || !recv_buf))) return 1;
  try {
    comm->impl->allreduce_sum_f64(send_buf, recv_buf,
                                  static_cast<size_t>(std::max<int64_t>(0, count)));
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_comm_allreduce_sum_i64(gmd_comm_handle_t comm,
                                   const int64_t* send_buf,
                                   int64_t* recv_buf,
                                   int64_t count) {
  if (!comm || !comm->impl || (count > 0 && (!send_buf || !recv_buf))) return 1;
  try {
    comm->impl->allreduce_sum_i64(send_buf, recv_buf,
                                  static_cast<size_t>(std::max<int64_t>(0, count)));
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_comm_allreduce_max_f64(gmd_comm_handle_t comm,
                                   const double* send_buf,
                                   double* recv_buf,
                                   int64_t count) {
  if (!comm || !comm->impl || (count > 0 && (!send_buf || !recv_buf))) return 1;
  try {
    comm->impl->allreduce_max_f64(send_buf, recv_buf,
                                  static_cast<size_t>(std::max<int64_t>(0, count)));
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_comm_allgather_f64(gmd_comm_handle_t comm,
                               const double* send_buf,
                               int64_t count_per_rank,
                               double* recv_buf) {
  if (!comm || !comm->impl || (count_per_rank > 0 && (!send_buf || !recv_buf))) return 1;
  try {
    comm->impl->allgather_raw(
        send_buf, static_cast<size_t>(std::max<int64_t>(0, count_per_rank)) * sizeof(double),
        recv_buf);
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

int32_t gmd_comm_sendrecv_f64(gmd_comm_handle_t comm,
                              const double* send_buf,
                              int64_t send_count,
                              int32_t dst_rank,
                              double* recv_buf,
                              int64_t recv_count,
                              int32_t src_rank,
                              int32_t tag) {
  if (!comm || !comm->impl) return 1;
  try {
    comm->impl->sendrecv_fixed(
        send_buf, static_cast<size_t>(std::max<int64_t>(0, send_count)) * sizeof(double), dst_rank,
        recv_buf, static_cast<size_t>(std::max<int64_t>(0, recv_count)) * sizeof(double), src_rank,
        tag);
    return 0;
  } catch (const std::exception& ex) {
    comm->impl->last_error = ex.what();
    return 1;
  }
}

const char* gmd_comm_last_error(gmd_comm_handle_t comm) {
  if (comm && comm->impl) return comm->impl->last_error.c_str();
  return g_comm_last_error.c_str();
}

}  // extern "C"
