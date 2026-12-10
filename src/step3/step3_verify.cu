#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/types.hpp"
#include "bmn/watchdog.hpp"

namespace bmn::step3 {

namespace detail {

constexpr uint32_t kBlockThreads  = 128u;
constexpr uint32_t kPersistBlocks = 24u * 8u; // 192 blocks = 768 warps = 24,576 threads (66.7%)
constexpr uint32_t kInitialSlice  = 65536u;
constexpr uint32_t kMinSlice      = 4096u;
constexpr uint32_t kMaxSlice      = 2097152u;
constexpr float    kTargetSliceMs = 420.0f; // Centered safely inside 250-750 ms WDDM TDR window

// Persistent dynamic work-stealing 52-card verifier (64-bit bitboard + T_fast=4096 + 91-bit Brent).
__global__ void __launch_bounds__(128, 8)
verify_batch_64_kernel(const GameState64* __restrict__ in,
                       GameResult* __restrict__ out,
                       uint32_t count,
                       uint32_t fast_cutoff,
                       uint32_t max_tricks,
                       unsigned int* __restrict__ d_cursor) {
    const uint32_t lane = threadIdx.x & 31u;
    while (true) {
        uint32_t base = 0u;
        if (lane == 0u) {
            base = atomicAdd(d_cursor, 32u);
        }
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (base >= count) break;
        const uint32_t idx = base + lane;
        if (idx < count) {
            out[idx] = simulate_game_64(in[idx], fast_cutoff, max_tricks);
        }
    }
}

template <typename T>
struct ScopedDeviceArray {
    Watchdog* wd    = nullptr;
    T*        ptr   = nullptr;
    size_t    bytes = 0;

    ~ScopedDeviceArray() { reset(); }

    bool alloc(Watchdog& watchdog, size_t count) {
        reset();
        const size_t req = count * sizeof(T);
        const GuardCheckResult g = watchdog.check_vram_allocation(req);
        if (!g.ok) {
            std::fprintf(stderr, "[Step3c] VRAM guard rejected %zu bytes: %s\n",
                         req, g.reason.c_str());
            return false;
        }
        const cudaError_t err = cudaMalloc(&ptr, req);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[Step3c] cudaMalloc(%zu) failed: %s\n",
                         req, cudaGetErrorString(err));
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

uint32_t adapt_slice_size(uint32_t current, float elapsed_ms) {
    if (elapsed_ms <= 1.0f) {
        return std::min(kMaxSlice, current * 4u);
    }
    const float ratio = std::clamp(kTargetSliceMs / elapsed_ms, 0.25f, 3.0f);
    const uint32_t next = static_cast<uint32_t>(static_cast<float>(current) * ratio);
    const uint32_t aligned = (next + 1023u) & ~1023u;
    return std::clamp(aligned, kMinSlice, kMaxSlice);
}

} // namespace detail

struct VerifyBatchStats {
    size_t   processed     = 0;
    uint32_t slices        = 0u;
    double   total_gpu_ms  = 0.0;
    float    max_slice_ms  = 0.0f;
    bool     thermal_abort = false;
};

// Verify an arbitrarily large batch of 52-card trick-boundary states on RTX 4060 SM 8.9
// in adaptive 250-750 ms WDDM TDR slices with NVML thermal/AC watchdog polling.
// Returns true if the full batch completed cleanly; false on CUDA/VRAM error or HARD_ABORT.
bool verify_games_gpu(Watchdog& wd,
                      const GameState64* states,
                      size_t total_count,
                      GameResult* results,
                      uint32_t fast_cutoff,
                      uint32_t max_tricks,
                      VerifyBatchStats* stats_out) {
    VerifyBatchStats stats{};
    if (total_count == 0) {
        if (stats_out) *stats_out = stats;
        return true;
    }
    if (states == nullptr || results == nullptr) return false;

    const uint32_t buf_cap = static_cast<uint32_t>(
        std::min<size_t>(total_count, detail::kMaxSlice));
    detail::ScopedDeviceArray<GameState64> d_in;
    detail::ScopedDeviceArray<GameResult> d_out;
    detail::ScopedDeviceArray<unsigned int> d_cursor;
    if (!d_in.alloc(wd, buf_cap) || !d_out.alloc(wd, buf_cap) || !d_cursor.alloc(wd, 1u)) {
        return false;
    }

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop  = nullptr;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    uint32_t slice = std::min(buf_cap, detail::kInitialSlice);
    size_t offset = 0;
    bool ok = true;

    while (offset < total_count) {
        if (wd.poll_telemetry(false, true) == ThermalAction::HARD_ABORT) {
            std::fprintf(stderr, "[Step3c] Watchdog HARD_ABORT at %zu/%zu: %s\n",
                         offset, total_count, wd.telemetry().status_note.c_str());
            stats.thermal_abort = true;
            ok = false;
            break;
        }
        const uint32_t n = static_cast<uint32_t>(
            std::min<size_t>(slice, total_count - offset));
        if (cudaMemcpy(d_in.ptr, states + offset, n * sizeof(GameState64),
                       cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemset(d_cursor.ptr, 0, sizeof(unsigned int)) != cudaSuccess) {
            std::fprintf(stderr, "[Step3c] H2D copy failed at offset %zu\n", offset);
            ok = false;
            break;
        }
        const uint32_t blocks = std::min(
            detail::kPersistBlocks, (n + detail::kBlockThreads - 1u) / detail::kBlockThreads);
        cudaEventRecord(ev_start);
        detail::verify_batch_64_kernel<<<blocks, detail::kBlockThreads>>>(
            d_in.ptr, d_out.ptr, n, fast_cutoff, max_tricks, d_cursor.ptr);
        const cudaError_t lerr = cudaGetLastError();
        cudaEventRecord(ev_stop);
        const cudaError_t serr = cudaEventSynchronize(ev_stop);
        if (lerr != cudaSuccess || serr != cudaSuccess) {
            std::fprintf(stderr, "[Step3c] Kernel failed: %s / %s\n",
                         cudaGetErrorString(lerr), cudaGetErrorString(serr));
            ok = false;
            break;
        }
        float slice_ms = 0.0f;
        cudaEventElapsedTime(&slice_ms, ev_start, ev_stop);
        if (cudaMemcpy(results + offset, d_out.ptr, n * sizeof(GameResult),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "[Step3c] D2H copy failed at offset %zu\n", offset);
            ok = false;
            break;
        }
        offset += n;
        stats.processed = offset;
        stats.slices += 1u;
        stats.total_gpu_ms += static_cast<double>(slice_ms);
        if (slice_ms > stats.max_slice_ms) stats.max_slice_ms = slice_ms;
        if (slice_ms >= static_cast<float>(limits::kTdrHardBoundMs)) {
            slice = detail::kMinSlice;
        } else {
            slice = std::min(buf_cap, detail::adapt_slice_size(n, slice_ms));
        }
    }

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    if (stats_out) *stats_out = stats;
    return ok;
}

bool verify_games_gpu_vec(Watchdog& wd,
                          const std::vector<GameState64>& states,
                          std::vector<GameResult>& results,
                          uint32_t fast_cutoff,
                          uint32_t max_tricks,
                          VerifyBatchStats* stats_out) {
    results.resize(states.size());
    return verify_games_gpu(wd, states.data(), states.size(), results.data(),
                            fast_cutoff, max_tricks, stats_out);
}

} // namespace bmn::step3
