#include <cuda_runtime.h>

#include <cstdint>

#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/types.hpp"

namespace bmn::nbhd {

inline constexpr uint32_t kMaxSwaps    = 672u; // C(52,2) - C(36,2) - 4*C(4,2)
inline constexpr uint32_t kNbhdBlocks  = 24u * 8u; // 192 blocks = 768 warps = 24,576 threads
inline constexpr uint32_t kNbhdThreads = 128u;
inline constexpr uint32_t kWarpsPerBlk = kNbhdThreads / 32u;

struct NbhdHit {
    uint64_t mask;
    uint32_t vals;
    uint32_t tricks;
    uint32_t turns;
    uint32_t pad;
};

struct NbhdLaunchCfg {
    uint64_t       base_mask;
    uint32_t       base_vals;
    uint32_t       num_swaps;
    const uint32_t* d_pairs;     // Packed (a | (b << 16)) with 0 <= a < b < num_swaps
    uint32_t       pair_count;
    uint32_t       min_tricks;
    uint32_t       hit_cap;
    uint32_t       fast_cutoff;
    uint32_t       max_tricks;
    unsigned int*  d_cursor;
    NbhdHit*       d_hits;
    uint32_t*      d_hit_count;
};

namespace detail {

__constant__ uint16_t c_swaps[kMaxSwaps]; // low byte = i, high byte = j (0 <= i < j < 52)

__device__ inline uint32_t move_val2(uint32_t vals, uint32_t rp, uint32_t rq) {
    if (rp == rq) return vals;
    const uint64_t v = vals;
    const uint32_t sp = rp * 2u, sq = rq * 2u;
    const uint64_t c = (v >> sp) & 3ULL;
    const uint64_t lo_p = (1ULL << sp) - 1ULL;
    const uint64_t rem = (v & lo_p) | ((v >> (sp + 2u)) << sp);
    const uint64_t lo_q = (1ULL << sq) - 1ULL;
    return static_cast<uint32_t>((rem & lo_q) | (c << sq) | ((rem & ~lo_q) << 2u));
}

// Apply sequential card transposition (i, j) directly on (mask, vals); 0-lmem, collision-safe,
// strictly preserves 26/26 split and exact (36-, 4J, 4Q, 4K, 4A) histogram even on overlaps.
__device__ inline void apply_swap_52(uint64_t& mask, uint32_t& vals, uint16_t packed) {
    const uint32_t i = packed & 0xFFu;
    const uint32_t j = (packed >> 8u) & 0xFFu;
    const uint32_t bi = static_cast<uint32_t>((mask >> i) & 1ULL);
    const uint32_t bj = static_cast<uint32_t>((mask >> j) & 1ULL);
    if ((bi | bj) == 0u) return;
    if ((bi & bj) != 0u) {
        const uint32_t sa = static_cast<uint32_t>(__popcll(mask & ((1ULL << i) - 1ULL))) * 2u;
        const uint32_t sb = static_cast<uint32_t>(__popcll(mask & ((1ULL << j) - 1ULL))) * 2u;
        const uint32_t diff = ((vals >> sa) ^ (vals >> sb)) & 3u;
        vals ^= (diff << sa) | (diff << sb);
        return;
    }
    const uint32_t src = bi ? i : j;
    const uint32_t dst = bi ? j : i;
    const uint32_t rp = static_cast<uint32_t>(__popcll(mask & ((1ULL << src) - 1ULL)));
    mask ^= (1ULL << src) | (1ULL << dst);
    const uint32_t rq = static_cast<uint32_t>(__popcll(mask & ((1ULL << dst) - 1ULL)));
    vals = move_val2(vals, rp, rq);
}

__device__ inline GameState64 unpack_26(uint64_t mask, uint32_t vals) {
    constexpr uint64_t kH = (1ULL << 26u) - 1ULL;
    const uint64_t m0 = mask & kH, m1 = mask >> 26u;
    const uint32_t vb0 = static_cast<uint32_t>(__popcll(m0)) * 2u;
    const uint64_t v = vals;
    GameState64 s{};
    s.mask[0] = m0; s.mask[1] = m1;
    s.vals[0] = v & ((1ULL << vb0) - 1ULL);
    s.vals[1] = v >> vb0;
    s.len[0] = 26u; s.len[1] = 26u;
    s.valBits[0] = static_cast<uint8_t>(vb0);
    s.valBits[1] = static_cast<uint8_t>(32u - vb0);
    s.active = 0u;
    return s;
}

__device__ inline void record_hit(const NbhdLaunchCfg& cfg, uint64_t m, uint32_t v,
                                  const GameResult& res) {
    if (res.status == GameStatus::FINITE && res.tricks >= cfg.min_tricks &&
        (m != cfg.base_mask || v != cfg.base_vals)) {
        const uint32_t slot = atomicAdd(cfg.d_hit_count, 1u);
        if (slot < cfg.hit_cap) {
            cfg.d_hits[slot] = NbhdHit{m, v, res.tricks, res.turns, 0u};
        }
    }
}

__device__ inline void load_swaps_smem(uint16_t s_swaps[kMaxSwaps], uint32_t n) {
    for (uint32_t i = threadIdx.x; i < n; i += kNbhdThreads) {
        s_swaps[i] = c_swaps[i];
    }
    __syncthreads();
}

// Exhaustive distance-2 scanner over packed swap pairs (a < b) using warp work-stealing.
__global__ void __launch_bounds__(128, 8)
nbhd_d2_kernel(NbhdLaunchCfg cfg) {
    __shared__ uint16_t s_swaps[kMaxSwaps];
    __shared__ uint64_t s_m[kNbhdThreads];
    __shared__ uint32_t s_v[kNbhdThreads];
    load_swaps_smem(s_swaps, cfg.num_swaps);

    const uint32_t lt = threadIdx.x, lane = lt & 31u;
    while (true) {
        uint32_t base = 0u;
        if (lane == 0u) base = atomicAdd(cfg.d_cursor, 32u);
        base = __shfl_sync(0xFFFFFFFFu, base, 0);
        if (base >= cfg.pair_count) break;
        const uint32_t idx = base + lane;
        if (idx < cfg.pair_count) {
            const uint32_t ab = cfg.d_pairs[idx];
            uint64_t m = cfg.base_mask;
            uint32_t v = cfg.base_vals;
            apply_swap_52(m, v, s_swaps[ab & 0xFFFFu]);
            apply_swap_52(m, v, s_swaps[ab >> 16u]);
            s_m[lt] = m;
            s_v[lt] = v;
            const GameResult res = simulate_game_64(unpack_26(m, v), cfg.fast_cutoff, cfg.max_tricks);
            record_hit(cfg, s_m[lt], s_v[lt], res);
        }
    }
}

// Exhaustive distance-3 scanner: each warp steals one (a < b) prefix pair, computes (m2, v2)
// once into shared memory, and fans all c in [b + 1, num_swaps) across its 32 lanes.
__global__ void __launch_bounds__(128, 8)
nbhd_d3_kernel(NbhdLaunchCfg cfg) {
    __shared__ uint16_t s_swaps[kMaxSwaps];
    __shared__ uint64_t s_m2[kWarpsPerBlk];
    __shared__ uint32_t s_v2[kWarpsPerBlk], s_b[kWarpsPerBlk];
    __shared__ uint64_t s_m3[kNbhdThreads];
    __shared__ uint32_t s_v3[kNbhdThreads], s_c[kNbhdThreads];
    load_swaps_smem(s_swaps, cfg.num_swaps);

    const uint32_t lt = threadIdx.x, lane = lt & 31u, warp = lt >> 5u;
    const uint32_t M = cfg.num_swaps;
    while (true) {
        uint32_t pidx = 0u;
        if (lane == 0u) {
            pidx = atomicAdd(cfg.d_cursor, 1u);
            if (pidx < cfg.pair_count) {
                const uint32_t ab = cfg.d_pairs[pidx];
                uint64_t m = cfg.base_mask;
                uint32_t v = cfg.base_vals;
                apply_swap_52(m, v, s_swaps[ab & 0xFFFFu]);
                apply_swap_52(m, v, s_swaps[ab >> 16u]);
                s_m2[warp] = m;
                s_v2[warp] = v;
                s_b[warp] = ab >> 16u;
            }
        }
        pidx = __shfl_sync(0xFFFFFFFFu, pidx, 0);
        if (pidx >= cfg.pair_count) break;
        __syncwarp();
        for (uint32_t c = s_b[warp] + 1u + lane; c < M; c += 32u) {
            s_c[lt] = c;
            uint64_t m = s_m2[warp];
            uint32_t v = s_v2[warp];
            apply_swap_52(m, v, s_swaps[c]);
            s_m3[lt] = m;
            s_v3[lt] = v;
            const GameResult res = simulate_game_64(unpack_26(m, v), cfg.fast_cutoff, cfg.max_tricks);
            record_hit(cfg, s_m3[lt], s_v3[lt], res);
            c = s_c[lt];
        }
        __syncwarp();
    }
}

template <typename Fn>
bool timed_run(const NbhdLaunchCfg& cfg, Fn&& fn, float& elapsed_ms) {
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaMemset(cfg.d_cursor, 0, sizeof(unsigned int));
    cudaMemset(cfg.d_hit_count, 0, sizeof(uint32_t));
    cudaEventRecord(e0);
    fn();
    const cudaError_t lerr = cudaGetLastError();
    cudaEventRecord(e1);
    const cudaError_t serr = cudaEventSynchronize(e1);
    if (lerr == cudaSuccess && serr == cudaSuccess) cudaEventElapsedTime(&elapsed_ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return lerr == cudaSuccess && serr == cudaSuccess;
}

} // namespace detail

bool upload_swaps(const uint16_t* swaps, uint32_t count) {
    if (count > kMaxSwaps) return false;
    return cudaMemcpyToSymbol(detail::c_swaps, swaps, count * sizeof(uint16_t)) == cudaSuccess;
}

bool launch_nbhd_d2(const NbhdLaunchCfg& cfg, float& elapsed_ms) {
    return detail::timed_run(cfg, [&]() {
        detail::nbhd_d2_kernel<<<kNbhdBlocks, kNbhdThreads>>>(cfg);
    }, elapsed_ms);
}

bool launch_nbhd_d3(const NbhdLaunchCfg& cfg, float& elapsed_ms) {
    return detail::timed_run(cfg, [&]() {
        detail::nbhd_d3_kernel<<<kNbhdBlocks, kNbhdThreads>>>(cfg);
    }, elapsed_ms);
}

} // namespace bmn::nbhd
