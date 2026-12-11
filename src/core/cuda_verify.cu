#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

#include "bmn/bitboard32.cuh"
#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/piece_harness.hpp"
#include "bmn/watchdog.hpp"

namespace bmn::cuda_verify {

namespace detail {

template <typename T>
struct DeviceBuf {
    Watchdog* wd    = nullptr;
    T*        ptr   = nullptr;
    size_t    bytes = 0;

    DeviceBuf() = default;
    ~DeviceBuf() { reset(); }

    DeviceBuf(const DeviceBuf&)            = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;

    bool alloc(Watchdog& watchdog, size_t count) {
        reset();
        if (count == 0) return true;
        const size_t req = count * sizeof(T);
        const GuardCheckResult g = watchdog.check_vram_allocation(req);
        if (!g.ok) {
            std::fprintf(stderr, "[CUDA] VRAM guard rejected %zu bytes: %s\n", req, g.reason.c_str());
            return false;
        }
        const cudaError_t err = cudaMalloc(&ptr, req);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[CUDA] cudaMalloc(%zu) failed: %s\n", req, cudaGetErrorString(err));
            ptr = nullptr;
            return false;
        }
        wd    = &watchdog;
        bytes = req;
        wd->record_vram_alloc(req);
        return true;
    }

    void reset() {
        if (ptr != nullptr) {
            cudaFree(ptr);
            if (wd != nullptr) wd->record_vram_free(bytes);
            ptr   = nullptr;
            bytes = 0;
            wd    = nullptr;
        }
    }
};

struct CudaTimer {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop  = nullptr;

    CudaTimer() {
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
    }
    ~CudaTimer() {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
    }
    void begin() { cudaEventRecord(start); }
    bool end(float& ms) {
        cudaEventRecord(stop);
        const cudaError_t err = cudaEventSynchronize(stop);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[CUDA] kernel sync failed: %s\n", cudaGetErrorString(err));
            return false;
        }
        cudaEventElapsedTime(&ms, start, stop);
        return true;
    }
};

__global__ void __launch_bounds__(256, 6)
eval_pieces_32_kernel(const Pile32* __restrict__ in,
                      PiecePass32* __restrict__ out,
                      uint32_t n) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = eval_piece_32(in[idx]);
    }
}

__global__ void __launch_bounds__(128, 8)
eval_pieces_64_kernel(const Pile64* __restrict__ in,
                      PiecePass64* __restrict__ out,
                      uint32_t n) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = eval_piece_64(in[idx]);
    }
}

__global__ void __launch_bounds__(128, 8)
sim_games_64_kernel(const GameState64* __restrict__ in,
                    GameResult* __restrict__ out,
                    uint32_t n,
                    uint32_t fast_cutoff,
                    uint32_t max_tricks) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = simulate_game_64(in[idx], fast_cutoff, max_tricks);
    }
}

__global__ void __launch_bounds__(128, 8)
pack91_roundtrip_kernel(const GameState64* __restrict__ in,
                        GameState64* __restrict__ out,
                        State91* __restrict__ packed_out,
                        uint32_t n) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const GameState64 s = in[idx];
        const State91 p     = pack91(s);
        const uint8_t deck  = static_cast<uint8_t>(s.len[0] + s.len[1]);
        const uint8_t crts  = static_cast<uint8_t>((s.valBits[0] + s.valBits[1]) / 2u);
        packed_out[idx]     = p;
        out[idx]            = unpack91(p, deck, crts);
    }
}

bool check_launch(const char* name) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CUDA] %s launch failed: %s\n", name, cudaGetErrorString(err));
        return false;
    }
    return true;
}

} // namespace detail
using namespace detail;

bool run_pieces_32(Watchdog& wd,
                   const std::vector<Pile32>& in,
                   std::vector<PiecePass32>& out,
                   float& elapsed_ms) {
    elapsed_ms = 0.0f;
    const uint32_t n = static_cast<uint32_t>(in.size());
    out.resize(n);
    if (n == 0u) return true;

    DeviceBuf<Pile32> d_in;
    DeviceBuf<PiecePass32> d_out;
    if (!d_in.alloc(wd, n) || !d_out.alloc(wd, n)) return false;
    if (cudaMemcpy(d_in.ptr, in.data(), n * sizeof(Pile32), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    constexpr uint32_t kBlock = 256u;
    const uint32_t grid = (n + kBlock - 1u) / kBlock;
    CudaTimer timer;
    timer.begin();
    eval_pieces_32_kernel<<<grid, kBlock>>>(d_in.ptr, d_out.ptr, n);
    if (!check_launch("eval_pieces_32_kernel") || !timer.end(elapsed_ms)) return false;
    return cudaMemcpy(out.data(), d_out.ptr, n * sizeof(PiecePass32), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool run_pieces_64(Watchdog& wd,
                   const std::vector<Pile64>& in,
                   std::vector<PiecePass64>& out,
                   float& elapsed_ms) {
    elapsed_ms = 0.0f;
    const uint32_t n = static_cast<uint32_t>(in.size());
    out.resize(n);
    if (n == 0u) return true;

    DeviceBuf<Pile64> d_in;
    DeviceBuf<PiecePass64> d_out;
    if (!d_in.alloc(wd, n) || !d_out.alloc(wd, n)) return false;
    if (cudaMemcpy(d_in.ptr, in.data(), n * sizeof(Pile64), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    constexpr uint32_t kBlock = 128u;
    const uint32_t grid = (n + kBlock - 1u) / kBlock;
    CudaTimer timer;
    timer.begin();
    eval_pieces_64_kernel<<<grid, kBlock>>>(d_in.ptr, d_out.ptr, n);
    if (!check_launch("eval_pieces_64_kernel") || !timer.end(elapsed_ms)) return false;
    return cudaMemcpy(out.data(), d_out.ptr, n * sizeof(PiecePass64), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool run_games_64(Watchdog& wd,
                  const std::vector<GameState64>& in,
                  uint32_t fast_cutoff,
                  uint32_t max_tricks,
                  std::vector<GameResult>& out,
                  float& elapsed_ms) {
    elapsed_ms = 0.0f;
    const uint32_t n = static_cast<uint32_t>(in.size());
    out.resize(n);
    if (n == 0u) return true;

    DeviceBuf<GameState64> d_in;
    DeviceBuf<GameResult> d_out;
    if (!d_in.alloc(wd, n) || !d_out.alloc(wd, n)) return false;
    if (cudaMemcpy(d_in.ptr, in.data(), n * sizeof(GameState64), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    constexpr uint32_t kBlock = 128u;
    const uint32_t grid = (n + kBlock - 1u) / kBlock;
    CudaTimer timer;
    timer.begin();
    sim_games_64_kernel<<<grid, kBlock>>>(d_in.ptr, d_out.ptr, n, fast_cutoff, max_tricks);
    if (!check_launch("sim_games_64_kernel") || !timer.end(elapsed_ms)) return false;
    return cudaMemcpy(out.data(), d_out.ptr, n * sizeof(GameResult), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool run_pack91_roundtrip(Watchdog& wd,
                          const std::vector<GameState64>& in,
                          std::vector<GameState64>& out,
                          std::vector<State91>& packed_out,
                          float& elapsed_ms) {
    elapsed_ms = 0.0f;
    const uint32_t n = static_cast<uint32_t>(in.size());
    out.resize(n);
    packed_out.resize(n);
    if (n == 0u) return true;

    DeviceBuf<GameState64> d_in;
    DeviceBuf<GameState64> d_out;
    DeviceBuf<State91> d_pack;
    if (!d_in.alloc(wd, n) || !d_out.alloc(wd, n) || !d_pack.alloc(wd, n)) return false;
    if (cudaMemcpy(d_in.ptr, in.data(), n * sizeof(GameState64), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    constexpr uint32_t kBlock = 128u;
    const uint32_t grid = (n + kBlock - 1u) / kBlock;
    CudaTimer timer;
    timer.begin();
    pack91_roundtrip_kernel<<<grid, kBlock>>>(d_in.ptr, d_out.ptr, d_pack.ptr, n);
    if (!check_launch("pack91_roundtrip_kernel") || !timer.end(elapsed_ms)) return false;
    return cudaMemcpy(out.data(), d_out.ptr, n * sizeof(GameState64), cudaMemcpyDeviceToHost) == cudaSuccess
        && cudaMemcpy(packed_out.data(), d_pack.ptr, n * sizeof(State91), cudaMemcpyDeviceToHost) == cudaSuccess;
}

} // namespace bmn::cuda_verify
