#include <cuda_runtime.h>
#include <cstdint>
#include "spine_kernel.hpp"

namespace bmn::spine {
namespace detail {

inline constexpr uint32_t kNeedState = 0x40000000u;
inline constexpr uint32_t kDoneState = 0x80000000u;

__device__ __forceinline__ uint32_t ctz64_raw(uint64_t x) {
    return static_cast<uint32_t>(__ffsll(static_cast<long long>(x))) - 1u;
}

__device__ __forceinline__ uint64_t next_rng64(uint64_t& s) {
    s ^= s >> 12u; s ^= s << 25u; s ^= s >> 27u;
    return s * 0x2545F4914F6CDD1DULL;
}

__device__ __forceinline__ void swap_roles(
    uint64_t& mA, uint32_t& vA, uint32_t& lA, uint32_t& vbA,
    uint64_t& mO, uint32_t& vO, uint32_t& lO, uint32_t& vbO) {
    uint64_t tm = mA; mA = mO; mO = tm;
    uint32_t tv = vA; vA = vO; vO = tv;
    uint32_t tl = lA; lA = lO; lO = tl;
    uint32_t tb = vbA; vbA = vbO; vbO = tb;
}

__device__ __forceinline__ uint32_t move_val2(uint32_t vals, uint32_t rp, uint32_t rq) {
    if (rp == rq) return vals;
    const uint64_t v = vals;
    const uint32_t sp = rp * 2u, sq = rq * 2u;
    const uint64_t c = (v >> sp) & 3ULL, lo_p = (1ULL << sp) - 1ULL;
    const uint64_t rem = (v & lo_p) | ((v >> (sp + 2u)) << sp), lo_q = (1ULL << sq) - 1ULL;
    return static_cast<uint32_t>((rem & lo_q) | (c << sq) | ((rem & ~lo_q) << 2u));
}

// Collision-safe transposition (i, j) on standard 52-card (mask, vals); 0-lmem, exact bijection.
__device__ void apply_swap_52_ij(uint64_t& mask, uint32_t& vals, uint32_t i, uint32_t j) {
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

// Doubly-stochastic Markov step on Omega (26/26, 36-,4J,4Q,4K,4A):
// cyclic 52-card rotation s in [1..51] + 1 court-val swap + 2 transpositions (i,j) in [0..51]^2.
// Every factor is a bijection on Omega => exact doubly-stochastic kernel => exact uniform pi.
__device__ void step_markov_deal(uint64_t& mask, uint32_t& vals, uint64_t& rng) {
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

// Scalarized uint32_t-vals Stage-1 trick step (52 cards, 16 courts => vbA, vbO <= 30 at pickup).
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
    if (is_gt != 0u) swap_roles(mA, vA, lA, vbA, mO, vO, lO, vbO);
    if (lA == 0u) return false;

    const uint32_t v0 = vA & 3u;
    mA >>= 1u; lA -= 1u; vA >>= 2u; vbA -= 2u;
    uint64_t maskC = 1ULL << lenC;
    lenC += 1u;
    uint32_t valsC = v0, valBitsC = 2u, p = v0 + 1u;
    turns += 1u;

    while (true) {
        const uint32_t z = ctz64_raw(mO);
        if (z < p) {
            const uint32_t dv = vO & 3u, step = z + 1u;
            mO >>= step; lO -= step; vO >>= 2u; vbO -= 2u;
            maskC |= (1ULL << (lenC + z));
            lenC += step; valsC |= (dv << valBitsC); valBitsC += 2u; turns += step;
            p = dv + 1u;
            swap_roles(mA, vA, lA, vbA, mO, vO, lO, vbO);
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
    mA = mask & ((1ULL << 26u) - 1ULL);
    mO = mask >> 26u;
    vbA = static_cast<uint32_t>(__popcll(mA)) * 2u;
    vbO = 32u - vbA;
    const uint64_t v64 = vals;
    vA = static_cast<uint32_t>(v64 & ((1ULL << vbA) - 1ULL));
    vO = static_cast<uint32_t>(v64 >> vbA);
    lA = 26u; lO = 26u;
}

__device__ __forceinline__ void emit_spine_hit(
    GpuSpineHit* buf, uint32_t* counter, uint32_t cap,
    uint32_t mLo, uint32_t mHi, uint32_t vals,
    uint32_t tricks, uint32_t turns, uint32_t flags) {
    const uint32_t slot = atomicAdd(counter, 1u);
    if (slot < cap) {
        buf[slot] = GpuSpineHit{static_cast<uint64_t>(mLo) | (static_cast<uint64_t>(mHi) << 32u),
                                vals, tricks, turns, flags};
    }
}

// Persistent Q=8 warp-refill Stage-1 streamer with per-warp 64-slot __shared__ deal ring.
// Shared memory: 9,216 B/block (54 KiB/SM at 6 blocks/SM = 100% SM 8.9 occupancy).
__global__ void __launch_bounds__(kSpineBlockThreads, kSpineMinBlocks)
spine_stream_kernel(SpineSliceCfg cfg) {
    __shared__ uint32_t s_rMLo[kSpineWarpsPerBlk][64], s_rMHi[kSpineWarpsPerBlk][64];
    __shared__ uint32_t s_rV[kSpineWarpsPerBlk][64];
    __shared__ uint32_t s_oMLo[kSpineBlockThreads], s_oMHi[kSpineBlockThreads], s_oV[kSpineBlockThreads];

    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    const uint32_t gid = blockIdx.x * kSpineBlockThreads + tid;

    uint64_t mA = 0ULL, mO = 0ULL;
    uint32_t vA = 0u, vO = 0u, lA = 0u, lO = 0u, vbA = 0u, vbO = 0u;
    uint32_t tricks = kNeedState, turns = 0u, rstate = 0u, warp_evals = 0u;

    while (true) {
        const uint32_t need = __ballot_sync(0xFFFFFFFFu, tricks == kNeedState);
        if (need != 0u) {
            const uint32_t k = static_cast<uint32_t>(__popc(need));
            uint32_t rhead = rstate & 63u, rrem = (rstate >> 8u) & 63u, sgen = (rstate >> 16u) & 1u;
            if (rrem < k && sgen == 0u) {
                uint32_t claimed = 0u;
                if (lane == 0u) claimed = (atomicAdd(cfg.d_cursor, 32ULL) < cfg.target_evals) ? 1u : 0u;
                claimed = __shfl_sync(0xFFFFFFFFu, claimed, 0);
                if (claimed != 0u) {
                    uint64_t gm = cfg.d_gen_mask[gid], gr = cfg.d_gen_rng[gid];
                    uint32_t gv = cfg.d_gen_vals[gid];
                    step_markov_deal(gm, gv, gr);
                    cfg.d_gen_mask[gid] = gm; cfg.d_gen_vals[gid] = gv; cfg.d_gen_rng[gid] = gr;
                    const uint32_t wpos = (rhead + rrem + lane) & 63u;
                    s_rMLo[warp][wpos] = static_cast<uint32_t>(gm);
                    s_rMHi[warp][wpos] = static_cast<uint32_t>(gm >> 32u);
                    s_rV[warp][wpos]   = gv;
                    rrem += 32u;
                } else {
                    sgen = 1u;
                }
                __syncwarp();
            }
            if (tricks == kNeedState) {
                const uint32_t rank = static_cast<uint32_t>(__popc(need & ((1u << lane) - 1u)));
                if (rank < rrem) {
                    const uint32_t rpos = (rhead + rank) & 63u;
                    const uint32_t mLo = s_rMLo[warp][rpos], mHi = s_rMHi[warp][rpos], gv = s_rV[warp][rpos];
                    s_oMLo[tid] = mLo; s_oMHi[tid] = mHi; s_oV[tid] = gv;
                    unpack_26_fast(static_cast<uint64_t>(mLo) | (static_cast<uint64_t>(mHi) << 32u),
                                   gv, mA, vA, lA, vbA, mO, vO, lO, vbO);
                    tricks = 0u; turns = 0u;
                } else {
                    tricks = kDoneState;
                }
            }
            const uint32_t take = (k < rrem) ? k : rrem;
            rhead = (rhead + take) & 63u; rrem -= take;
            rstate = rhead | (rrem << 8u) | (sgen << 16u);
            warp_evals += take;
            __syncwarp();
        }
        if (__all_sync(0xFFFFFFFFu, tricks == kDoneState)) break;
        if (tricks < kNeedState) {
            for (uint32_t q = 0u; q < kSpineQuantum; ++q) {
                if (!step_trick_stage1(mA, vA, lA, vbA, mO, vO, lO, vbO, turns)) {
                    if (tricks >= cfg.t_cut) {
                        emit_spine_hit(cfg.d_hits, cfg.d_hit_count, cfg.hit_cap,
                                       s_oMLo[tid], s_oMHi[tid], s_oV[tid], tricks, turns, 0u);
                    }
                    tricks = kNeedState; break;
                }
                ++tricks;
                if (lO == 0u) {
                    if (tricks >= cfg.t_cut) {
                        emit_spine_hit(cfg.d_hits, cfg.d_hit_count, cfg.hit_cap,
                                       s_oMLo[tid], s_oMHi[tid], s_oV[tid], tricks, turns, 0u);
                    }
                    tricks = kNeedState; break;
                }
                if (tricks >= cfg.fast_cutoff) {
                    emit_spine_hit(cfg.d_slow, cfg.d_slow_count, cfg.slow_cap,
                                   s_oMLo[tid], s_oMHi[tid], s_oV[tid], tricks, turns, kHitFlagSlowStage2);
                    tricks = kNeedState; break;
                }
            }
        }
    }
    if (lane == 0u && warp_evals > 0u) {
        atomicAdd(cfg.d_evals_done, static_cast<unsigned long long>(warp_evals));
    }
}

__global__ void __launch_bounds__(kSpineBlockThreads, kSpineMinBlocks)
spine_verify_kernel(const SpineVerifyCase* __restrict__ d_in,
                    SpineVerifyOut* __restrict__ d_out, uint32_t count, uint32_t fast_cutoff) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    uint64_t mA = 0ULL, mO = 0ULL;
    uint32_t vA = 0u, vO = 0u, lA = 0u, lO = 0u, vbA = 0u, vbO = 0u;
    unpack_26_fast(d_in[idx].mask, d_in[idx].vals, mA, vA, lA, vbA, mO, vO, lO, vbO);
    uint32_t tricks = 0u, turns = 0u, slow_flag = 0u;
    while (tricks < fast_cutoff) {
        if (!step_trick_stage1(mA, vA, lA, vbA, mO, vO, lO, vbO, turns)) break;
        ++tricks;
        if (lO == 0u) break;
        if (tricks >= fast_cutoff) { slow_flag = 1u; break; }
    }
    d_out[idx] = SpineVerifyOut{tricks, turns, slow_flag, 0u};
}

} // namespace detail

uint32_t spine_persistent_threads() { return kSpineThreads; }
uint32_t spine_compiled_maxrreg()   { return BMN_SPINE_MAXRREG; }

int spine_active_blocks_per_sm() {
    cudaFuncSetAttribute(detail::spine_stream_kernel,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 60);
    int blocks = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, detail::spine_stream_kernel, static_cast<int>(kSpineBlockThreads), 0);
    return blocks;
}

bool launch_spine_slice(const SpineSliceCfg& cfg, float& elapsed_ms) {
    cudaFuncSetAttribute(detail::spine_stream_kernel,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 60);
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaEventCreate(&e0) != cudaSuccess ||
        cudaEventCreateWithFlags(&e1, cudaEventBlockingSync) != cudaSuccess) {
        if (e0) cudaEventDestroy(e0);
        if (e1) cudaEventDestroy(e1);
        return false;
    }
    cudaMemset(cfg.d_cursor, 0, sizeof(unsigned long long));
    cudaMemset(cfg.d_evals_done, 0, sizeof(unsigned long long));
    cudaMemset(cfg.d_hit_count, 0, sizeof(uint32_t));
    cudaMemset(cfg.d_slow_count, 0, sizeof(uint32_t));
    cudaEventRecord(e0);
    detail::spine_stream_kernel<<<kSpineBlocks, kSpineBlockThreads>>>(cfg);
    const cudaError_t lerr = cudaGetLastError();
    cudaEventRecord(e1);
    const cudaError_t serr = cudaEventSynchronize(e1);
    if (lerr == cudaSuccess && serr == cudaSuccess) cudaEventElapsedTime(&elapsed_ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return lerr == cudaSuccess && serr == cudaSuccess;
}

bool launch_spine_verify_batch(const SpineVerifyCase* d_in, SpineVerifyOut* d_out,
                               uint32_t count, uint32_t fast_cutoff) {
    if (count == 0u) return true;
    const uint32_t blocks = (count + kSpineBlockThreads - 1u) / kSpineBlockThreads;
    detail::spine_verify_kernel<<<blocks, kSpineBlockThreads>>>(d_in, d_out, count, fast_cutoff);
    return cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
}

} // namespace bmn::spine
