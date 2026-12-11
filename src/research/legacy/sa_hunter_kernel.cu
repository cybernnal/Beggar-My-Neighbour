#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/types.hpp"

namespace bmn::sa {

inline constexpr uint32_t kSaBlocks  = 24u * 8u; // 192 blocks = 768 warps = 24,576 chains (66.7%)
inline constexpr uint32_t kSaThreads = 128u;
inline constexpr uint32_t kSaChains  = kSaBlocks * kSaThreads;

struct SaChainState {
    uint64_t cur_mask;
    uint64_t best_mask;
    uint32_t cur_vals;
    uint32_t best_vals;
    uint32_t cur_tricks;
    uint32_t cur_turns;
    uint32_t best_tricks;
    uint32_t best_turns;
    uint32_t rng;
    float    temp;
    uint32_t stale_slices;
    uint32_t pad;
};

struct SaPeakHit {
    uint64_t mask;
    uint32_t vals;
    uint32_t tricks;
    uint32_t turns;
    uint32_t pad;
};

struct SaSliceCfg {
    SaChainState* d_chains;
    SaPeakHit*    d_peaks;
    uint32_t*     d_peak_count;
    uint32_t      peak_cap;
    uint32_t      steps_per_chain;
    uint32_t      export_min_tricks;
    uint32_t      fast_cutoff;
    uint32_t      max_tricks;
};

namespace detail {

__device__ inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}

__device__ inline GameState64 unpack_deal_26(uint64_t mask, uint32_t vals) {
    constexpr uint64_t kH = (1ULL << 26u) - 1ULL;
    const uint64_t m0 = mask & kH;
    const uint64_t m1 = mask >> 26u;
    const uint32_t vb0 = static_cast<uint32_t>(__popcll(m0)) * 2u;
    const uint64_t v = vals;
    GameState64 s{};
    s.mask[0]    = m0;
    s.mask[1]    = m1;
    s.vals[0]    = v & ((1ULL << vb0) - 1ULL);
    s.vals[1]    = v >> vb0;
    s.len[0]     = 26u;
    s.len[1]     = 26u;
    s.valBits[0] = static_cast<uint8_t>(vb0);
    s.valBits[1] = static_cast<uint8_t>(32u - vb0);
    s.active     = 0u;
    return s;
}

__device__ inline uint32_t swap_vals2(uint32_t vals, uint32_t& rng) {
    const uint32_t a = xorshift32(rng) & 15u;
    uint32_t b = xorshift32(rng) & 15u;
    if (a == b) b = (b + 1u) & 15u;
    const uint32_t sa = a * 2u, sb = b * 2u;
    const uint32_t diff = ((vals >> sa) ^ (vals >> sb)) & 3u;
    return vals ^ ((diff << sa) | (diff << sb));
}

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

__device__ inline uint32_t pick_nth_bit(uint64_t m, uint32_t k) {
    for (uint32_t i = 0u; i < k; ++i) m &= (m - 1ULL);
    return static_cast<uint32_t>(__ffsll(static_cast<long long>(m)) - 1);
}

__device__ inline uint32_t pick_set_bit(uint64_t mask, uint32_t& rng) {
    return pick_nth_bit(mask, xorshift32(rng) & 15u);
}

__device__ inline uint32_t pick_clear_bit(uint64_t mask, uint32_t& rng) {
    while (true) {
        const uint32_t q = xorshift32(rng) % 52u;
        if ((mask & (1ULL << q)) == 0ULL) return q;
    }
}

__device__ inline uint32_t pick_rear_clear_bit(uint64_t mask, uint32_t& rng) {
    while (true) {
        const uint32_t r = xorshift32(rng) & 31u;
        const uint32_t q = (r < 16u) ? (10u + r) : (20u + r); // P1[10..25] or P2[36..51]
        if ((mask & (1ULL << q)) == 0ULL) return q;
    }
}

__device__ inline void slide_court_local(uint64_t& mask, uint32_t& rng) {
    const uint32_t p = pick_set_bit(mask, rng);
    const uint32_t base = (p < 26u) ? 0u : 26u, off = p - base;
    for (uint32_t tries = 0u; tries < 6u; ++tries) {
        const uint32_t r = xorshift32(rng), step = 1u + (r & 3u);
        const uint32_t noff = (r & 4u) ? ((off + step) % 26u) : ((off + 26u - step) % 26u);
        const uint32_t q = base + noff;
        if ((mask & (1ULL << q)) == 0ULL) { mask ^= (1ULL << p) | (1ULL << q); return; }
    }
    mask ^= (1ULL << p) | (1ULL << pick_clear_bit(mask, rng));
}

// Within-hand 1-card insertion ("nudge"): removes card i and inserts at j (0-lmem, exact hist).
__device__ inline void nudge_in_hand(uint64_t& mask, uint32_t& vals, uint32_t& rng, bool rear_only) {
    constexpr uint64_t kH = (1ULL << 26u) - 1ULL;
    const uint32_t hand = xorshift32(rng) & 1u, base = hand ? 26u : 0u;
    const uint32_t lo = rear_only ? 10u : 0u, span = 26u - lo;
    const uint32_t i = lo + (xorshift32(rng) % span);
    uint32_t j = lo + (xorshift32(rng) % span);
    if (j == i) j = lo + ((i - lo + 1u) % span);
    const uint64_t hm = (mask >> base) & kH, bit_i = (hm >> i) & 1ULL;
    const uint64_t loi = (1ULL << i) - 1ULL, rem = (hm & loi) | ((hm >> (i + 1u)) << i);
    const uint64_t loj = (1ULL << j) - 1ULL;
    const uint64_t nhm = (rem & loj) | (bit_i << j) | ((rem & ~loj) << 1u);
    const uint32_t rp = static_cast<uint32_t>(__popcll(mask & ((1ULL << (base + i)) - 1ULL)));
    mask = hand ? ((mask & kH) | (nhm << 26u)) : (nhm | (mask & ~kH));
    if (bit_i != 0ULL) {
        vals = move_val2(vals, rp, static_cast<uint32_t>(__popcll(mask & ((1ULL << (base + j)) - 1ULL))));
    }
}

// Rear-half mutation restricted to P1[10..25] and P2[36..51] (preserves opening 0..9 timing).
__device__ inline void mutate_rear_half(uint64_t& mask, uint32_t& vals, uint32_t& rng) {
    constexpr uint64_t kRear = (((1ULL << 16u) - 1ULL) << 10u) | (((1ULL << 16u) - 1ULL) << 36u);
    const uint64_t rear_c = mask & kRear;
    const uint32_t rc = static_cast<uint32_t>(__popcll(rear_c));
    if (rc == 0u) { slide_court_local(mask, rng); return; }
    const uint32_t mode = xorshift32(rng) % 3u;
    const uint32_t ia = xorshift32(rng) % rc;
    const uint32_t p = pick_nth_bit(rear_c, ia);
    if (mode == 2u && rc >= 2u) {
        uint32_t ib = xorshift32(rng) % rc;
        if (ib == ia) ib = (ib + 1u) % rc;
        const uint32_t p2 = pick_nth_bit(rear_c, ib);
        const uint32_t sa = static_cast<uint32_t>(__popcll(mask & ((1ULL << p) - 1ULL))) * 2u;
        const uint32_t sb = static_cast<uint32_t>(__popcll(mask & ((1ULL << p2) - 1ULL))) * 2u;
        const uint32_t diff = ((vals >> sa) ^ (vals >> sb)) & 3u;
        vals ^= (diff << sa) | (diff << sb);
        return;
    }
    const uint32_t q = pick_rear_clear_bit(mask, rng);
    const uint32_t rp = static_cast<uint32_t>(__popcll(mask & ((1ULL << p) - 1ULL)));
    mask ^= (1ULL << p) | (1ULL << q);
    if (mode == 1u) {
        vals = move_val2(vals, rp, static_cast<uint32_t>(__popcll(mask & ((1ULL << q) - 1ULL))));
    }
}

__device__ inline void rotate_hand(uint64_t& mask, uint32_t& vals, uint32_t hand, uint32_t k) {
    constexpr uint64_t kH = (1ULL << 26u) - 1ULL;
    const uint64_t hm0 = mask & kH, hm1 = mask >> 26u;
    const uint32_t vb0 = static_cast<uint32_t>(__popcll(hm0)) * 2u, vb1 = 32u - vb0;
    const uint64_t hm = hand ? hm1 : hm0, lo_m = hm & ((1ULL << k) - 1ULL);
    const uint64_t rot_m = (hm >> k) | (lo_m << (26u - k));
    const uint32_t vb = hand ? vb1 : vb0, rvb = static_cast<uint32_t>(__popcll(lo_m)) * 2u;
    mask = hand ? (hm0 | (rot_m << 26u)) : (rot_m | (hm1 << 26u));
    if (rvb != 0u && rvb < vb) {
        const uint64_t v = vals, hv0 = v & ((1ULL << vb0) - 1ULL), hv1 = v >> vb0;
        const uint64_t hv = hand ? hv1 : hv0;
        const uint64_t rot_v = (hv >> rvb) | ((hv & ((1ULL << rvb) - 1ULL)) << (vb - rvb));
        vals = static_cast<uint32_t>(hand ? (hv0 | (rot_v << vb0)) : (rot_v | (hv1 << vb0)));
    }
}

// Histogram-exact, 0-lmem 26/26 deal mutation (preserves 36-, 4J, 4Q, 4K, 4A strictly).
__device__ inline void mutate_deal(uint64_t& mask, uint32_t& vals, uint32_t& rng) {
    const uint32_t sel = xorshift32(rng) & 31u;
    if (sel < 7u) {
        vals = swap_vals2(vals, rng);
    } else if (sel < 12u) {
        slide_court_local(mask, rng);
    } else if (sel < 18u) {
        nudge_in_hand(mask, vals, rng, sel >= 15u);
    } else if (sel < 25u) {
        mutate_rear_half(mask, vals, rng);
    } else if (sel < 28u) {
        mask ^= (1ULL << pick_set_bit(mask, rng)) | (1ULL << pick_clear_bit(mask, rng));
    } else if (sel < 30u) {
        const uint32_t p = pick_set_bit(mask, rng), q = pick_clear_bit(mask, rng);
        const uint32_t rp = static_cast<uint32_t>(__popcll(mask & ((1ULL << p) - 1ULL)));
        mask ^= (1ULL << p) | (1ULL << q);
        vals = move_val2(vals, rp, static_cast<uint32_t>(__popcll(mask & ((1ULL << q) - 1ULL))));
    } else if (sel == 30u) {
        const uint32_t r = xorshift32(rng);
        rotate_hand(mask, vals, r & 1u, 1u + (r % 3u));
    } else {
        vals = swap_vals2(vals, rng);
        nudge_in_hand(mask, vals, rng, false);
    }
}

// Bank-conflict-free SoA __shared__ holds cold chain state (5 KiB/block <= 40 KiB/SM at 8 blk/SM)
// across simulate_game_64 so BOTH Release and Debug (w/ device I1-I4 asserts) hit 0 lmem spills.
__global__ void __launch_bounds__(128, 8)
sa_step_kernel(SaSliceCfg cfg) {
    __shared__ uint64_t s_cM[kSaThreads], s_bM[kSaThreads];
    __shared__ uint32_t s_cV[kSaThreads], s_bV[kSaThreads], s_cT[kSaThreads], s_cN[kSaThreads];
    __shared__ uint32_t s_bT[kSaThreads], s_bN[kSaThreads], s_rng[kSaThreads];
    const uint32_t lt = threadIdx.x;
    const uint32_t tid = blockIdx.x * blockDim.x + lt;
    const SaChainState init_ch = cfg.d_chains[tid];
    s_cM[lt] = init_ch.cur_mask;  s_bM[lt] = init_ch.best_mask;
    s_cV[lt] = init_ch.cur_vals;  s_bV[lt] = init_ch.best_vals;
    s_cT[lt] = init_ch.cur_tricks; s_cN[lt] = init_ch.cur_turns;
    s_bT[lt] = init_ch.best_tricks; s_bN[lt] = init_ch.best_turns;
    s_rng[lt] = init_ch.rng;
    const float inv_t = 1.0f / init_ch.temp;
    uint32_t improved = 0u;

    for (uint32_t step = 0u; step < cfg.steps_per_chain; ++step) {
        uint64_t nM = s_cM[lt];
        uint32_t nV = s_cV[lt], rng = s_rng[lt];
        mutate_deal(nM, nV, rng);
        s_rng[lt] = rng;
        const GameResult res = simulate_game_64(unpack_deal_26(nM, nV), cfg.fast_cutoff, cfg.max_tricks);
        // Strictly reject infinite cycles and T_max truncations (score = 0).
        if (res.status != GameStatus::FINITE) continue;
        const uint32_t nT = res.tricks, nN = res.turns, cT = s_cT[lt], cN = s_cN[lt];
        bool accept = (nT > cT) || (nT == cT && nN >= cN);
        if (!accept) {
            const float diff = static_cast<float>(cT - nT) + static_cast<float>(cN > nN ? 0.1f : 0.0f);
            rng = s_rng[lt];
            const float u = static_cast<float>(xorshift32(rng) >> 8u) * (1.0f / 16777216.0f);
            s_rng[lt] = rng;
            accept = (u < expf(-diff * inv_t));
        }
        if (accept) {
            s_cM[lt] = nM; s_cV[lt] = nV; s_cT[lt] = nT; s_cN[lt] = nN;
            if (nT > s_bT[lt] || (nT == s_bT[lt] && nN > s_bN[lt])) {
                s_bM[lt] = nM; s_bV[lt] = nV; s_bT[lt] = nT; s_bN[lt] = nN;
                improved = 1u;
                if (nT >= cfg.export_min_tricks) {
                    const uint32_t slot = atomicAdd(cfg.d_peak_count, 1u);
                    if (slot < cfg.peak_cap) {
                        cfg.d_peaks[slot] = SaPeakHit{nM, nV, nT, nN, 0u};
                    }
                }
            }
        }
    }
    cfg.d_chains[tid].cur_mask = s_cM[lt];   cfg.d_chains[tid].cur_vals = s_cV[lt];
    cfg.d_chains[tid].cur_tricks = s_cT[lt]; cfg.d_chains[tid].cur_turns = s_cN[lt];
    cfg.d_chains[tid].best_mask = s_bM[lt];  cfg.d_chains[tid].best_vals = s_bV[lt];
    cfg.d_chains[tid].best_tricks = s_bT[lt]; cfg.d_chains[tid].best_turns = s_bN[lt];
    cfg.d_chains[tid].rng = s_rng[lt];
    cfg.d_chains[tid].stale_slices = improved ? 0u : (init_ch.stale_slices + 1u);
}

} // namespace detail

bool launch_sa_slice(const SaSliceCfg& cfg, float& elapsed_ms) {
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaMemset(cfg.d_peak_count, 0, sizeof(uint32_t));
    cudaEventRecord(e0);
    detail::sa_step_kernel<<<kSaBlocks, kSaThreads>>>(cfg);
    const cudaError_t lerr = cudaGetLastError();
    cudaEventRecord(e1);
    const cudaError_t serr = cudaEventSynchronize(e1);
    if (lerr == cudaSuccess && serr == cudaSuccess) cudaEventElapsedTime(&elapsed_ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return lerr == cudaSuccess && serr == cudaSuccess;
}

} // namespace bmn::sa
