#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include "bench_kernel.hpp"

// Turing (sm_75) supports max 1,024 threads/SM (4 blocks x 256); Ampere+ supports 1,536+ (6 x 256).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#define BMN_BENCH_MIN_BLKS 4
#else
#define BMN_BENCH_MIN_BLKS 6
#endif

namespace bmn::bench::detail {

inline constexpr uint32_t kWarpsPerBlk = kBenchBlockThreads / 32u;
inline constexpr uint32_t kDoneState   = 0x80000000u;
inline constexpr uint32_t kNeedState   = 0x40000000u;
inline constexpr uint32_t kSlowFlag    = 0x20000000u;
inline constexpr uint32_t kInitState   = kNeedState | kSlowFlag;
inline constexpr uint32_t kTricksMask  = 0x1FFFFFFFu;
inline constexpr uint32_t kP1ActiveBit = 0x80000000u;
inline constexpr uint32_t kTurnsMask   = 0x7FFFFFFFu;

struct StatsBuf { uint32_t w[4][kWarpsPerBlk], hist[kBenchHistBins]; };
__device__ __forceinline__ StatsBuf& get_stats_buf() { __shared__ StatsBuf s; return s; }

struct BenchSliceCfg {
    uint64_t *d_gen_mask, *d_gen_rng;
    uint32_t *d_gen_vals, *d_hit_count, *d_slow_count;
    unsigned long long *d_cursor, *d_evals_done, *d_stats; // d_stats[36]: fin,tr,tu,p1,hist[32]
    BenchHit *d_hits, *d_slow;
    uint64_t target_evals;
    uint32_t t_cut, fast_cutoff, hit_cap, slow_cap;
};

__device__ __forceinline__ uint32_t ctz64_raw(uint64_t x) { return static_cast<uint32_t>(__ffsll(static_cast<long long>(x))) - 1u; }
__device__ __forceinline__ uint64_t next_rng64(uint64_t& s) { s ^= s >> 12u; s ^= s << 25u; s ^= s >> 27u; return s * 0x2545F4914F6CDD1DULL; }

__device__ __forceinline__ void swap_roles(
    uint64_t& mA, uint32_t& vA, uint32_t& lA, uint32_t& vbA,
    uint64_t& mO, uint32_t& vO, uint32_t& lO, uint32_t& vbO) {
    uint64_t tm = mA; mA = mO; mO = tm; uint32_t tv = vA; vA = vO; vO = tv;
    uint32_t tl = lA; lA = lO; lO = tl; uint32_t tb = vbA; vbA = vbO; vbO = tb;
}

__device__ __forceinline__ uint32_t move_val2(uint32_t vals, uint32_t rp, uint32_t rq) {
    if (rp == rq) return vals;
    const uint64_t v = vals;
    const uint32_t sp = rp * 2u, sq = rq * 2u;
    const uint64_t c = (v >> sp) & 3ULL, lo_p = (1ULL << sp) - 1ULL;
    const uint64_t rem = (v & lo_p) | ((v >> (sp + 2u)) << sp), lo_q = (1ULL << sq) - 1ULL;
    return static_cast<uint32_t>((rem & lo_q) | (c << sq) | ((rem & ~lo_q) << 2u));
}

__device__ inline void apply_swap_52_ij(uint64_t& mask, uint32_t& vals, uint32_t i, uint32_t j) {
    const uint32_t bi = static_cast<uint32_t>((mask >> i) & 1ULL);
    const uint32_t bj = static_cast<uint32_t>((mask >> j) & 1ULL);
    if (i == j || (bi | bj) == 0u) return;
    if ((bi & bj) != 0u) {
        const uint32_t sa = static_cast<uint32_t>(__popcll(mask & ((1ULL << i) - 1ULL))) * 2u;
        const uint32_t sb = static_cast<uint32_t>(__popcll(mask & ((1ULL << j) - 1ULL))) * 2u;
        const uint32_t diff = ((vals >> sa) ^ (vals >> sb)) & 3u;
        vals ^= (diff << sa) | (diff << sb);
        return;
    }
    const uint32_t src = bi ? i : j, dst = bi ? j : i;
    const uint32_t rp = static_cast<uint32_t>(__popcll(mask & ((1ULL << src) - 1ULL)));
    mask ^= (1ULL << src) | (1ULL << dst);
    const uint32_t rq = static_cast<uint32_t>(__popcll(mask & ((1ULL << dst) - 1ULL)));
    vals = move_val2(vals, rp, rq);
}

// Doubly-stochastic Markov step on standard 26/26 deals: zero __fns, zero lmem, exact uniform pi.
__device__ inline void step_markov_deal(uint64_t& mask, uint32_t& vals, uint64_t& rng) {
    const uint32_t hrot = static_cast<uint32_t>(next_rng64(rng) >> 32u);
    const uint32_t s = 1u + (((hrot & 0xFFFFu) * 51u) >> 16u);
    const uint64_t loM = mask & ((1ULL << s) - 1ULL);
    mask = (mask >> s) | (loM << (52u - s));
    vals = __funnelshift_r(vals, vals, static_cast<uint32_t>(__popcll(loM)) * 2u);
    const uint32_t sa = ((hrot >> 16u) & 15u) * 2u, sb = ((hrot >> 20u) & 15u) * 2u;
    const uint32_t diff = ((vals >> sa) ^ (vals >> sb)) & 3u;
    vals ^= (diff << sa) | (diff << sb);
    #pragma unroll 1
    for (uint32_t k = 0u; k < 2u; ++k) {
        const uint32_t pk = static_cast<uint32_t>(next_rng64(rng) >> 32u);
        apply_swap_52_ij(mask, vals, ((pk & 0xFFFFu) * 52u) >> 16u, ((pk >> 16u) * 52u) >> 16u);
    }
}

// When kTrackP1 is true, bit 31 of `turns` tracks active_is_p1 (and p1_won at all 3 exits).
template <bool kTrackP1>
__device__ __forceinline__ bool step_trick_stage1(
    uint64_t& mA, uint32_t& vA, uint32_t& lA, uint32_t& vbA,
    uint64_t& mO, uint32_t& vO, uint32_t& lO, uint32_t& vbO, uint32_t& turns) {
    const uint32_t cA = ctz64_raw(mA), kA = (cA < lA) ? cA : lA;
    const uint32_t cO = ctz64_raw(mO), kO = (cO < lO) ? cO : lO;
    const uint32_t is_gt = static_cast<uint32_t>(kA > kO);
    const uint32_t m = is_gt ? kO : kA, shiftA = m + is_gt;
    mA >>= shiftA; lA -= shiftA;
    mO >>= m;      lO -= m;

    uint32_t lenC = 2u * m + is_gt;
    turns += lenC;
    if (is_gt != 0u) { swap_roles(mA, vA, lA, vbA, mO, vO, lO, vbO); if constexpr (kTrackP1) turns ^= kP1ActiveBit; }
    if (lA == 0u) { if constexpr (kTrackP1) turns ^= kP1ActiveBit; return false; }

    const uint32_t v0 = vA & 3u;
    mA >>= 1u; lA -= 1u; vA >>= 2u; vbA -= 2u;
    uint64_t maskC = 1ULL << lenC;
    lenC += 1u; turns += 1u;
    uint32_t valsC = v0, valBitsC = 2u, p = v0 + 1u;

    while (true) {
        const uint32_t z = ctz64_raw(mO);
        if (z < p) {
            const uint32_t dv = vO & 3u, step = z + 1u;
            mO >>= step; lO -= step; vO >>= 2u; vbO -= 2u;
            maskC |= (1ULL << (lenC + z));
            lenC += step; valsC |= (dv << valBitsC); valBitsC += 2u; turns += step;
            p = dv + 1u;
            swap_roles(mA, vA, lA, vbA, mO, vO, lO, vbO); if constexpr (kTrackP1) turns ^= kP1ActiveBit;
        } else {
            if (lO < p) { turns += lO; return false; }
            mO >>= p; lO -= p; lenC += p; turns += p;
            mA |= (maskC << lA);  lA  += lenC;
            vA |= (valsC << vbA); vbA += valBitsC;
            return true;
        }
    }
}

__device__ __forceinline__ void unpack_26_fast(
    uint64_t mask, uint32_t vals,
    uint64_t& mA, uint32_t& vA, uint32_t& lA, uint32_t& vbA,
    uint64_t& mO, uint32_t& vO, uint32_t& lO, uint32_t& vbO) {
    mA = mask & ((1ULL << 26u) - 1ULL); mO = mask >> 26u;
    vbA = static_cast<uint32_t>(__popcll(mA)) * 2u; vbO = 32u - vbA;
    const uint64_t v64 = vals;
    vA = static_cast<uint32_t>(v64 & ((1ULL << vbA) - 1ULL)); vO = static_cast<uint32_t>(v64 >> vbA);
    lA = 26u; lO = 26u;
}

__device__ __forceinline__ void emit_bench_hit(
    BenchHit* buf, uint32_t* counter, uint32_t cap,
    uint32_t mLo, uint32_t mHi, uint32_t vals,
    uint32_t tricks, uint32_t turns, uint32_t flags) {
    const uint32_t slot = atomicAdd(counter, 1u);
    if (slot < cap) buf[slot] = BenchHit{static_cast<uint64_t>(mLo) | (static_cast<uint64_t>(mHi) << 32u), vals, tricks, turns, flags};
}

template <bool kCollectStats>
__global__ void __launch_bounds__(kBenchBlockThreads, BMN_BENCH_MIN_BLKS)
bench_stream_kernel(BenchSliceCfg cfg) {
    __shared__ uint32_t s_rMLo[kWarpsPerBlk][64], s_rMHi[kWarpsPerBlk][64], s_rV[kWarpsPerBlk][64];
    __shared__ uint32_t s_oMLo[kBenchBlockThreads], s_oMHi[kBenchBlockThreads], s_oV[kBenchBlockThreads];

    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    const uint32_t gid = blockIdx.x * kBenchBlockThreads + tid;
    if constexpr (kCollectStats) {
        StatsBuf& s_st = get_stats_buf();
        if (tid < 32u) { s_st.hist[tid] = 0u; s_st.w[tid >> 3u][tid & 7u] = 0u; }
        __syncthreads();
    }

    uint64_t mA = 0ULL, mO = 0ULL;
    uint32_t vA = 0u, vO = 0u, lA = 0u, lO = 0u, vbA = 0u, vbO = 0u;
    uint32_t tricks = kCollectStats ? kInitState : kNeedState, turns = 0u, rstate = 0u, warp_evals = 0u;

    while (true) {
        const bool want = kCollectStats ? ((tricks & kNeedState) != 0u) : (tricks == kNeedState);
        const uint32_t need = __ballot_sync(0xFFFFFFFFu, want);
        if (need != 0u) {
            if constexpr (kCollectStats) {
                const bool is_fin = ((tricks & (kNeedState | kSlowFlag)) == kNeedState);
                const uint32_t fin_mask = __ballot_sync(0xFFFFFFFFu, is_fin);
                if (fin_mask != 0u) {
                    const uint32_t w_fin = static_cast<uint32_t>(__popc(fin_mask));
                    const uint32_t w_p1  = static_cast<uint32_t>(
                        __popc(__ballot_sync(0xFFFFFFFFu, is_fin && ((turns >> 31u) != 0u))));
                    uint32_t s_tr = is_fin ? (tricks & kTricksMask) : 0u;
                    uint32_t s_tu = is_fin ? (turns & kTurnsMask)   : 0u;
                    StatsBuf& s_st = get_stats_buf();
                    if (is_fin) atomicAdd(&s_st.hist[s_tr >= 310u ? 31u : (s_tr / 10u)], 1u);
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        s_tr += __shfl_down_sync(0xFFFFFFFFu, s_tr, off);
                        s_tu += __shfl_down_sync(0xFFFFFFFFu, s_tu, off);
                    }
                    if (lane == 0u) {
                        s_st.w[0][warp] += w_fin; s_st.w[1][warp] += s_tr;
                        s_st.w[2][warp] += s_tu;  s_st.w[3][warp] += w_p1;
                    }
                }
            }
            const uint32_t k = static_cast<uint32_t>(__popc(need));
            uint32_t rhead = rstate & 63u, rrem = (rstate >> 8u) & 63u, sgen = (rstate >> 16u) & 1u;
            if (rrem < k && sgen == 0u) {
                uint32_t claimed = 0u;
                if (lane == 0u) claimed = (atomicAdd(cfg.d_cursor, 32ULL) < cfg.target_evals) ? 1u : 0u;
                claimed = __shfl_sync(0xFFFFFFFFu, claimed, 0);
                if (claimed != 0u) {
                    uint64_t gm = cfg.d_gen_mask[gid], gr = cfg.d_gen_rng[gid]; uint32_t gv = cfg.d_gen_vals[gid];
                    step_markov_deal(gm, gv, gr);
                    cfg.d_gen_mask[gid] = gm; cfg.d_gen_vals[gid] = gv; cfg.d_gen_rng[gid] = gr;
                    const uint32_t wpos = (rhead + rrem + lane) & 63u;
                    s_rMLo[warp][wpos] = static_cast<uint32_t>(gm); s_rMHi[warp][wpos] = static_cast<uint32_t>(gm >> 32u); s_rV[warp][wpos] = gv;
                    rrem += 32u;
                } else { sgen = 1u; }
                __syncwarp();
            }
            if (want) {
                const uint32_t rank = static_cast<uint32_t>(__popc(need & ((1u << lane) - 1u)));
                if (rank < rrem) {
                    const uint32_t rpos = (rhead + rank) & 63u;
                    const uint32_t mLo = s_rMLo[warp][rpos], mHi = s_rMHi[warp][rpos], gv = s_rV[warp][rpos];
                    s_oMLo[tid] = mLo; s_oMHi[tid] = mHi; s_oV[tid] = gv;
                    unpack_26_fast(static_cast<uint64_t>(mLo) | (static_cast<uint64_t>(mHi) << 32u),
                                   gv, mA, vA, lA, vbA, mO, vO, lO, vbO);
                    tricks = 0u; turns = kCollectStats ? kP1ActiveBit : 0u;
                } else { tricks = kDoneState; }
            }
            const uint32_t take = (k < rrem) ? k : rrem;
            rhead = (rhead + take) & 63u; rrem -= take;
            rstate = rhead | (rrem << 8u) | (sgen << 16u);
            warp_evals += take;
            __syncwarp();
        }
        if (__all_sync(0xFFFFFFFFu, tricks == kDoneState)) break;
        if (tricks < kNeedState) {
            for (uint32_t q = 0u; q < kBenchQuantum; ++q) {
                if (!step_trick_stage1<kCollectStats>(mA, vA, lA, vbA, mO, vO, lO, vbO, turns)) {
                    if (tricks >= cfg.t_cut) {
                        emit_bench_hit(cfg.d_hits, cfg.d_hit_count, cfg.hit_cap, s_oMLo[tid], s_oMHi[tid],
                                       s_oV[tid], tricks, kCollectStats ? (turns & kTurnsMask) : turns, 0u);
                    }
                    tricks = kCollectStats ? (tricks | kNeedState) : kNeedState; break;
                }
                ++tricks;
                if (lO == 0u) {
                    if (tricks >= cfg.t_cut) {
                        emit_bench_hit(cfg.d_hits, cfg.d_hit_count, cfg.hit_cap, s_oMLo[tid], s_oMHi[tid],
                                       s_oV[tid], tricks, kCollectStats ? (turns & kTurnsMask) : turns, 0u);
                    }
                    tricks = kCollectStats ? (tricks | kNeedState) : kNeedState; break;
                }
                if (tricks >= cfg.fast_cutoff) {
                    emit_bench_hit(cfg.d_slow, cfg.d_slow_count, cfg.slow_cap, s_oMLo[tid], s_oMHi[tid],
                                   s_oV[tid], tricks, kCollectStats ? (turns & kTurnsMask) : turns, kBenchHitFlagSlow);
                    tricks = kCollectStats ? kInitState : kNeedState; break;
                }
            }
        }
    }
    if (lane == 0u && warp_evals > 0u) atomicAdd(cfg.d_evals_done, static_cast<unsigned long long>(warp_evals));
    if constexpr (kCollectStats) {
        __syncthreads();
        if (cfg.d_stats != nullptr) {
            const StatsBuf& s_st = get_stats_buf();
            if (tid < 4u) {
                uint64_t bsum = 0ULL;
                #pragma unroll
                for (uint32_t w = 0u; w < kWarpsPerBlk; ++w) bsum += s_st.w[tid][w];
                if (bsum > 0ULL) atomicAdd(&cfg.d_stats[tid], static_cast<unsigned long long>(bsum));
            }
            if (tid < kBenchHistBins) {
                const uint32_t h = s_st.hist[tid];
                if (h > 0u) atomicAdd(&cfg.d_stats[4u + tid], static_cast<unsigned long long>(h));
            }
        }
    }
}

__global__ void __launch_bounds__(kBenchBlockThreads, BMN_BENCH_MIN_BLKS)
bench_verify_kernel(const BenchVerifyCase* __restrict__ d_in,
                    BenchVerifyOut* __restrict__ d_out, uint32_t count, uint32_t fast_cutoff) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    uint64_t mA = 0ULL, mO = 0ULL;
    uint32_t vA = 0u, vO = 0u, lA = 0u, lO = 0u, vbA = 0u, vbO = 0u;
    unpack_26_fast(d_in[idx].mask, d_in[idx].vals, mA, vA, lA, vbA, mO, vO, lO, vbO);
    uint32_t tricks = 0u, turns = 0u, slow_flag = 0u;
    while (tricks < fast_cutoff) {
        if (!step_trick_stage1<false>(mA, vA, lA, vbA, mO, vO, lO, vbO, turns)) break;
        ++tricks;
        if (lO == 0u) break;
        if (tricks >= fast_cutoff) { slow_flag = 1u; break; }
    }
    d_out[idx] = BenchVerifyOut{tricks, turns, slow_flag, 0u};
}

} // namespace bmn::bench::detail
