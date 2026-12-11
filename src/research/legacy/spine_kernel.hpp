#pragma once

#include <cstdint>

namespace bmn::spine {

#ifndef BMN_SPINE_MAXRREG
#define BMN_SPINE_MAXRREG 40
#endif

#if BMN_SPINE_MAXRREG <= 40
inline constexpr uint32_t kSpineMinBlocks = 6u;
inline constexpr uint32_t kSpineBlocks    = 24u * 6u; // 144 blocks = 1,152 warps (100% SM 8.9 occ)
#else
inline constexpr uint32_t kSpineMinBlocks = 5u;
inline constexpr uint32_t kSpineBlocks    = 24u * 5u; // 120 blocks = 960 warps (83.3% SM 8.9 occ)
#endif

inline constexpr uint32_t kSpineBlockThreads = 256u;
inline constexpr uint32_t kSpineWarpsPerBlk  = kSpineBlockThreads / 32u;
inline constexpr uint32_t kSpineThreads      = kSpineBlocks * kSpineBlockThreads;
inline constexpr uint32_t kSpineQuantum      = 8u;
inline constexpr uint32_t kSpineFastCutoff   = 2048u;

inline constexpr uint32_t kHitFlagSlowStage2 = 1u;

struct GpuSpineHit {
    uint64_t mask;
    uint32_t vals;
    uint32_t tricks;
    uint32_t turns;
    uint32_t flags;
};

struct SpineSliceCfg {
    uint64_t*           d_gen_mask;   // [kSpineThreads] L2-resident SoA Markov state
    uint64_t*           d_gen_rng;    // [kSpineThreads] nonzero xorshift64* state
    uint32_t*           d_gen_vals;   // [kSpineThreads] packed 16x2-bit court values
    unsigned long long* d_cursor;     // dispatch counter (step 32 per warp batch)
    unsigned long long* d_evals_done; // exact count of games simulated to completion
    GpuSpineHit*        d_hits;       // finite deals with tricks >= t_cut
    uint32_t*           d_hit_count;
    GpuSpineHit*        d_slow;       // deals still alive at fast_cutoff (Stage-2 Brent)
    uint32_t*           d_slow_count;
    uint64_t            target_evals;
    uint32_t            t_cut;
    uint32_t            fast_cutoff;
    uint32_t            hit_cap;
    uint32_t            slow_cap;
};

struct SpineVerifyCase {
    uint64_t mask;
    uint32_t vals;
    uint32_t pad;
};

struct SpineVerifyOut {
    uint32_t tricks;
    uint32_t turns;
    uint32_t slow_flag; // 1 if still alive at fast_cutoff, 0 if finished finite
    uint32_t pad;
};

uint32_t spine_persistent_threads();
uint32_t spine_compiled_maxrreg();
int      spine_active_blocks_per_sm();

bool launch_spine_slice(const SpineSliceCfg& cfg, float& elapsed_ms);
bool launch_spine_verify_batch(const SpineVerifyCase* d_in,
                               SpineVerifyOut* d_out,
                               uint32_t count,
                               uint32_t fast_cutoff);

} // namespace bmn::spine
