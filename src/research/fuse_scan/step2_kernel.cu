#include <cuda_runtime.h>

#include <cstdint>

#include "bmn/bitboard32.cuh"
#include "bmn/lehmer.cuh"
#include "bmn/lut625.cuh"

#ifndef BMN_STEP2_MAXRREG
#define BMN_STEP2_MAXRREG 40
#endif

#if BMN_STEP2_MAXRREG <= 40
#define BMN_STEP2_MIN_BLOCKS 6
#define BMN_STEP2_PERSIST_BLOCKS (24u * 6u) // 144 blocks = 1,152 warps = 36,864 threads (100%)
#else
#define BMN_STEP2_MIN_BLOCKS 5
#define BMN_STEP2_PERSIST_BLOCKS (24u * 5u) // 120 blocks = 960 warps = 30,720 threads (83.3%)
#endif

namespace bmn::step2 {

enum HitKind : uint8_t { HIT_FLYWHEEL = 1u, HIT_FUSE = 2u, HIT_LONG_WALK = 3u };

struct Step2Hit {
    uint32_t mask, vals, clean_tricks;
    uint16_t depth_k, crash_tricks;
    uint8_t  kind, crash_type;
    uint16_t pad;
};

inline constexpr uint32_t kEdgeTerminalBit = 0x80000000u;

struct WalkLaunchCfg {
    uint64_t  start_idx, slice_count, stride;
    uint32_t  max_depth;
    uint16_t  min_fuse_depth;
    uint32_t  min_fuse_tricks, hit_cap;
    uint64_t* d_memo_keys; // nullptr in Regime C; power-of-two table in Regime B (16 B/slot)
    uint64_t* d_memo_vals;
    uint32_t  memo_mask;
    unsigned long long* d_cursor;
    Step2Hit* d_hits;
    uint32_t* d_hit_count;
};

namespace detail {

__constant__ Lut625Entry     c_lut625[kLut625Entries];
__constant__ VmmLehmerParams c_lehmer;

__device__ inline uint32_t begin_pass_32(uint32_t mask, uint32_t vals, SuspendedPass32& st,
                                         uint32_t& outM, uint32_t& outV) {
    const uint32_t L = c_lehmer.len, vb = c_lehmer.total_vb;
    if (L >= kLutPrefixTotalLen) {
        return init_pass_lut_32(mask, vals, L, vb, c_lut625[lut625_index(mask, vals)], st, outM, outV);
    }
    st = SuspendedPass32{mask | (1u << L), vals, 1u, 0u, 0u, 0u,
                         pack_lens_32(L + 1u, vb + 2u, 2u, 2u, 0u, 0u, 0u), 0u};
    return 0u;
}

__device__ inline uint32_t step_one_trick_32(SuspendedPass32& st, uint32_t L,
                                             uint32_t& outM, uint32_t& outV) {
    const uint32_t act = (st.lens >> 30u) & 1u;
    const uint32_t lF = st.lens & 31u, vbF = (st.lens >> 5u) & 31u;
    const uint32_t l2 = (st.lens >> 10u) & 31u, vb2 = (st.lens >> 15u) & 31u;
    return step_normal_to_boundary_32(
        act, L, 0u,
        act ? st.m2 : st.mF, act ? st.v2 : st.vF, act ? l2 : lF, act ? vb2 : vbF,
        act ? st.mF : st.m2, act ? st.vF : st.v2, act ? lF : l2, act ? vbF : vb2,
        st, outM, outV);
}

__device__ inline uint64_t warp_claim(unsigned long long* d_cursor, uint32_t need, uint32_t lane) {
    const uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(need)) - 1);
    uint32_t lo = 0u, hi = 0u;
    if (lane == leader) {
        const unsigned long long b = atomicAdd(d_cursor, static_cast<unsigned long long>(__popc(need)));
        lo = static_cast<uint32_t>(b);
        hi = static_cast<uint32_t>(b >> 32u);
    }
    const uint64_t base = (static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, hi, leader)) << 32u)
                        | static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFu, lo, leader));
    return base + __popc(need & ((1u << lane) - 1u));
}

__device__ inline void store_regime_a_edge(uint32_t id, uint32_t rc, uint32_t pass_t,
                                           uint32_t outM, uint32_t outV,
                                           uint32_t* d_edge, uint16_t* d_tricks) {
    d_tricks[id] = static_cast<uint16_t>(pass_t);
    if (rc == 4u && (outM & 3u) == 0u) {
        d_edge[id] = static_cast<uint32_t>(rank_vmm_32(outM, outV, c_lehmer));
    } else if (rc == 4u) {
        d_edge[id] = kEdgeTerminalBit | (2u << 29u) | (1u << 28u) | (((outV & 3u) == 0u) ? 1u : 0u);
    } else {
        d_edge[id] = kEdgeTerminalBit | (rc << 29u) | (pass_t & 0xFFFFu);
    }
}

__device__ inline uint64_t memo_slot(uint64_t key, uint32_t mask) {
    key ^= key >> 33u;
    key *= 0xff51afd7ed558ccdULL;
    return (key ^ (key >> 33u)) & static_cast<uint64_t>(mask);
}

__device__ inline void memo_store_once(uint64_t* keys, uint64_t* vals, uint32_t mask,
                                       uint32_t pm, uint32_t pv, uint32_t status,
                                       uint32_t depth, uint32_t crash_t, uint32_t clean_t) {
    if (keys == nullptr || depth >= 0xFFFFu || crash_t >= 0xFFFu || clean_t >= 0x3FFFFFFFu) return;
    const uint64_t key = (static_cast<uint64_t>(pv) << 32u) | pm;
    auto* kptr = reinterpret_cast<unsigned long long*>(&keys[memo_slot(key, mask)]);
    if (atomicCAS(kptr, 0ULL, 1ULL) == 0ULL) {
        const uint64_t slot = memo_slot(key, mask);
        vals[slot] = static_cast<uint64_t>(depth) | (static_cast<uint64_t>(status & 3u) << 16u)
                   | (static_cast<uint64_t>(crash_t) << 18u) | (static_cast<uint64_t>(clean_t) << 30u);
        __threadfence();
        atomicExch(kptr, key | (1ULL << 63u));
    }
}

__device__ inline void emit_hit(const WalkLaunchCfg& cfg, uint32_t mask, uint32_t vals,
                                uint32_t clean_t, uint32_t depth_k, uint32_t crash_t,
                                uint8_t kind, uint8_t crash_type) {
    const uint32_t slot = atomicAdd(cfg.d_hit_count, 1u);
        if (slot < cfg.hit_cap) {
        cfg.d_hits[slot] = Step2Hit{mask, vals, clean_t,
            uint16_t(depth_k > 0xFFFFu ? 0xFFFFu : depth_k),
            uint16_t(crash_t > 0xFFFFu ? 0xFFFFu : crash_t), kind, crash_type, 0u};
    }
}

// Persistent warp-refill 1-pass evaluator for Regime A exhaustive functional graphs (16-trick quanta).
__global__ void __launch_bounds__(256, BMN_STEP2_MIN_BLOCKS)
regime_a_eval_kernel(uint64_t start_rank, uint32_t slice_count,
                     unsigned long long* __restrict__ d_cursor,
                     uint32_t* __restrict__ d_edge, uint16_t* __restrict__ d_tricks) {
    const uint32_t lane = threadIdx.x & 31u, L = c_lehmer.len;
    SuspendedPass32 st{};
    uint32_t id = 0u, state = 0u, outM = 0u, outV = 0u;
    while (true) {
        const uint32_t need = __ballot_sync(0xFFFFFFFFu, state == 0u);
        if (need != 0u) {
            const uint64_t wid = warp_claim(d_cursor, need, lane);
            if (state == 0u) {
                if (wid >= slice_count) { state = 2u; } else {
                    id = static_cast<uint32_t>(wid);
                    uint32_t m = 0u, v = 0u;
                    unrank_vmm_32(start_rank + id, c_lehmer, m, v);
                    const uint32_t rc = begin_pass_32(m, v, st, outM, outV);
                    if (rc == 0u) state = 1u;
                    else store_regime_a_edge(id, rc, st.passTricks, outM, outV, d_edge, d_tricks);
                }
            }
        }
        if (__all_sync(0xFFFFFFFFu, state == 2u)) break;
        if (state == 1u) {
            for (uint32_t q = 0u; q < kStep2QuantumTricks; ++q) {
                const uint32_t rc = step_one_trick_32(st, L, outM, outV);
                if (rc != 0u) {
                    store_regime_a_edge(id, rc, st.passTricks, outM, outV, d_edge, d_tricks);
                    state = 0u;
                    break;
                }
            }
        }
    }
}

// Persistent warp-refill Brent walk kernel (Regime B: d_memo_keys != nullptr; Regime C: nullptr).
// Cold per-thread state lives in bank-conflict-free SoA __shared__ (7 KiB/block <= 42 KiB/SM).
__global__ void __launch_bounds__(256, BMN_STEP2_MIN_BLOCKS)
walk_brent_kernel(WalkLaunchCfg cfg) {
    __shared__ uint32_t s_sM[256], s_sV[256], s_tM[256], s_tV[256], s_dl[256], s_ct[256], s_pw[256];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, L = c_lehmer.len;
    SuspendedPass32 st{};
    uint32_t state = 0u, outM = 0u, outV = 0u;

    auto finish_fuse = [&](uint32_t ctype, uint32_t d, uint32_t clean, uint32_t crash_t) {
        memo_store_once(cfg.d_memo_keys, cfg.d_memo_vals, cfg.memo_mask,
                        s_sM[tid], s_sV[tid], ctype, d, crash_t, clean);
        if (d >= cfg.min_fuse_depth || (d >= 2u && clean + crash_t >= cfg.min_fuse_tricks)) {
            emit_hit(cfg, s_sM[tid], s_sV[tid], clean, d, crash_t, HIT_FUSE, static_cast<uint8_t>(ctype));
        }
        state = 0u;
    };

    auto on_pass_done = [&](uint32_t rc) {
        while (rc != 0u) {
            uint32_t d = s_dl[tid] & 0xFFFFu, lam = s_dl[tid] >> 16u, clean = s_ct[tid];
            if (rc != 4u) { finish_fuse(rc, d, clean, st.passTricks); return; }
            ++d; clean += st.passTricks;
            if ((outM & 3u) != 0u) { finish_fuse(2u, d, clean, ((outV & 3u) == 0u) ? 1u : 0u); return; }
            ++lam;
            if (outM == s_tM[tid] && outV == s_tV[tid]) {
                memo_store_once(cfg.d_memo_keys, cfg.d_memo_vals, cfg.memo_mask, s_sM[tid], s_sV[tid], 0u, lam, 0u, 0u);
                emit_hit(cfg, outM, outV, clean, lam, 0u, HIT_FLYWHEEL, 0u);
                state = 0u; return;
            }
            if (cfg.d_memo_keys != nullptr) {
                const uint64_t key = (static_cast<uint64_t>(outV) << 32u) | outM, slot = memo_slot(key, cfg.memo_mask);
                if (atomicOr(reinterpret_cast<unsigned long long*>(&cfg.d_memo_keys[slot]), 0ULL) == (key | (1ULL << 63u))) {
                    __threadfence();
                    const uint64_t mv = cfg.d_memo_vals[slot];
                    const uint32_t ms = static_cast<uint32_t>((mv >> 16u) & 3u);
                    if (ms == 0u) {
                        memo_store_once(cfg.d_memo_keys, cfg.d_memo_vals, cfg.memo_mask, s_sM[tid], s_sV[tid], 0u, 0u, 0u, 0u);
                        state = 0u;
                    } else {
                        finish_fuse(ms, d + uint32_t(mv & 0xFFFFu), clean + uint32_t((mv >> 30u) & 0x3FFFFFFFu),
                                    uint32_t((mv >> 18u) & 0xFFFu));
                    }
                    return;
                }
            }
            if (d >= cfg.max_depth) {
                emit_hit(cfg, s_sM[tid], s_sV[tid], clean, d, 0u, HIT_LONG_WALK, 0u);
                state = 0u; return;
            }
            if (lam == s_pw[tid]) { s_tM[tid] = outM; s_tV[tid] = outV; s_pw[tid] <<= 1u; lam = 0u; }
            s_dl[tid] = d | (lam << 16u); s_ct[tid] = clean;
            rc = begin_pass_32(outM, outV, st, outM, outV);
        }
        state = 1u;
    };

    while (true) {
        const uint32_t need = __ballot_sync(0xFFFFFFFFu, state == 0u);
        if (need != 0u) {
            const uint64_t wid = warp_claim(cfg.d_cursor, need, lane);
            if (state == 0u) {
                if (wid >= cfg.slice_count) { state = 2u; } else {
                    const uint64_t seq = cfg.start_idx + wid;
                    const uint64_t rank = (cfg.stride == 1ULL)
                        ? ((seq >= c_lehmer.total_vmm) ? (seq - c_lehmer.total_vmm) : seq)
                        : mul_mod_u64(seq, cfg.stride, c_lehmer.total_vmm);
                    uint32_t m = 0u, v = 0u;
                    unrank_vmm_32(rank, c_lehmer, m, v);
                    s_sM[tid] = m; s_sV[tid] = v; s_tM[tid] = m; s_tV[tid] = v;
                    s_dl[tid] = 0u; s_ct[tid] = 0u; s_pw[tid] = 1u;
                    on_pass_done(begin_pass_32(m, v, st, outM, outV));
                }
            }
        }
        if (__all_sync(0xFFFFFFFFu, state == 2u)) break;
        if (state == 1u) {
            for (uint32_t q = 0u; q < kStep2QuantumTricks; ++q) {
                const uint32_t rc = step_one_trick_32(st, L, outM, outV);
                if (rc != 0u) { on_pass_done(rc); if (state != 1u) break; }
            }
        }
    }
}

template <typename Fn>
bool timed_launch(unsigned long long* d_cursor, Fn&& fn, float& elapsed_ms) {
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaMemset(d_cursor, 0, sizeof(unsigned long long));
    cudaEventRecord(ev0);
    fn();
    const cudaError_t lerr = cudaGetLastError();
    cudaEventRecord(ev1);
    const cudaError_t serr = cudaEventSynchronize(ev1);
    if (lerr == cudaSuccess && serr == cudaSuccess) cudaEventElapsedTime(&elapsed_ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return lerr == cudaSuccess && serr == cudaSuccess;
}
} // namespace detail
uint32_t persistent_warp_count() { return BMN_STEP2_PERSIST_BLOCKS * 8u; }
uint32_t compiled_maxrreg()      { return BMN_STEP2_MAXRREG; }
bool upload_lut625(const Lut625Entry t[kLut625Entries]) {
    return cudaMemcpyToSymbol(detail::c_lut625, t, kLut625Entries * sizeof(Lut625Entry)) == cudaSuccess;
}
bool upload_lehmer_params(const VmmLehmerParams& p) {
    return cudaMemcpyToSymbol(detail::c_lehmer, &p, sizeof(VmmLehmerParams)) == cudaSuccess;
}
bool launch_regime_a_slice(uint64_t s, uint32_t n, unsigned long long* cur,
                           uint32_t* edge, uint16_t* tricks, float& ms) {
    return detail::timed_launch(cur, [&]() {
        detail::regime_a_eval_kernel<<<BMN_STEP2_PERSIST_BLOCKS, 256u>>>(s, n, cur, edge, tricks);
    }, ms);
}
bool launch_walk_slice(const WalkLaunchCfg& cfg, float& ms) {
    return detail::timed_launch(cfg.d_cursor, [&]() {
        detail::walk_brent_kernel<<<BMN_STEP2_PERSIST_BLOCKS, 256u>>>(cfg);
    }, ms);
}

} // namespace bmn::step2
