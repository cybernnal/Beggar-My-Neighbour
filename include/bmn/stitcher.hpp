#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/catalog_fmt.hpp"
#include "bmn/types.hpp"

namespace bmn {

class Watchdog;

// Exact remaining card pools after subtracting P2="J-", P1 trailing "-", and m separator Jacks.
inline constexpr std::array<uint8_t, 5> kPoolM2 = {34u, 1u, 4u, 4u, 4u}; // sum = 47
inline constexpr std::array<uint8_t, 5> kPoolM3 = {34u, 0u, 4u, 4u, 4u}; // sum = 46

inline constexpr uint32_t kInvalidCatalogIdx = std::numeric_limits<uint32_t>::max();

enum class StitchKind : uint8_t {
    M2_FLY_FUSE      = 1u, // Delta_fly J Delta_fuse J -
    M3_DUAL_FLY      = 2u, // Delta_flyA J Delta_flyB J Delta_fuse J -
    M3_FLY_DUAL_FUSE = 3u  // Delta_fly J Delta_fuse1 J Delta_fuse2 J - (depth(fuse2) >= depth(fuse1))
};

struct StitchCandidate {
    StitchKind kind           = StitchKind::M2_FLY_FUSE;
    uint8_t    m_mode         = 2u;
    uint8_t    crash_type     = 0u; // 1, 2, or 3
    uint8_t    fly_max_p2_len = 2u; // Primary flywheel max trick-boundary len(P2)
    uint16_t   depth_k        = 0u;
    uint16_t   best_phase_a   = 0u;
    uint16_t   best_phase_b   = 0u;
    uint16_t   reserved       = 0u;
    uint32_t   pre_crash      = 0u; // Exact pre-crash tricks (incl. crash_tricks) at best phase
    uint32_t   idx_a          = kInvalidCatalogIdx; // Primary flywheel index
    uint32_t   idx_b          = kInvalidCatalogIdx; // Flywheel B (M3_DUAL_FLY) or Fuse 2 (M3_FLY_DUAL_FUSE)
    uint32_t   idx_fuse       = kInvalidCatalogIdx; // Crashing fuse index (depth_k)
};

struct StitchConfig {
    uint8_t  m_mode              = 0u; // 0 = both m=2 and m=3, 2 = m=2 only, 3 = m=3 only
    bool     enable_m3_dual_fuse = true;
    uint32_t min_pre_crash_c2    = kPreCrashMinCrash2;  // >= 1,165 for Crash #2
    uint32_t min_pre_crash_c13   = kPreCrashMinCrash13; // >= 950 for Crash #1 / #3
    size_t   max_candidates_c2   = 100000u;
    size_t   max_candidates_c13  = 100000u;
    uint32_t num_threads         = 0u; // 0 = recommended physical P-cores (clamped 1..8)
};

struct StitchStats {
    uint64_t m2_matches         = 0ULL;
    uint64_t m3_dual_fly_hits   = 0ULL;
    uint64_t m3_dual_fuse_hits  = 0ULL;
    uint64_t rejected_threshold = 0ULL;
    uint64_t rejected_delta3    = 0ULL; // m=3 secondary fuse failed depth >= k survival
    bool     aborted_ram        = false;
    uint32_t threads_used       = 1u;
};

inline bool hist_fits_pool(const uint8_t sub[5], const std::array<uint8_t, 5>& pool) {
    return sub[0] <= pool[0] && sub[1] <= pool[1] && sub[2] <= pool[2] &&
           sub[3] <= pool[3] && sub[4] <= pool[4];
}

inline std::array<uint8_t, 5> hist_subtract(const std::array<uint8_t, 5>& pool,
                                            const uint8_t sub[5]) {
    return {static_cast<uint8_t>(pool[0] - sub[0]),
            static_cast<uint8_t>(pool[1] - sub[1]),
            static_cast<uint8_t>(pool[2] - sub[2]),
            static_cast<uint8_t>(pool[3] - sub[3]),
            static_cast<uint8_t>(pool[4] - sub[4])};
}

// Compute starting phase in [0, C - 1] maximizing flywheel tricks over exactly `passes` passes.
uint32_t best_flywheel_phase(const FlywheelRecord& rec,
                             const PhaseEntry* phases,
                             uint32_t passes,
                             uint16_t& best_phase);

// Verify that `fuse` completes at least `k` clean local J- passes, writing their exact trick sum.
bool verify_fuse_survival_tricks(const FuseRecord& fuse, uint16_t k, uint32_t& out_tricks);

// Perform exact (36-, 4J, 4Q, 4K, 4A) multiset join over Flywheel and Fuse catalogs on P-cores.
std::vector<StitchCandidate> stitch_catalogs(const FlywheelCatalog& flywheels,
                                             const FuseCatalog& fuses,
                                             const StitchConfig& cfg = {},
                                             StitchStats* out_stats = nullptr,
                                             Watchdog* watchdog = nullptr);

// Assemble canonical 50/2 starting GameState64 (P1 = 50 cards ending in "J-", P2 = "J-", active = 0).
// Returns false if indices/phases are out of bounds or histogram != (36-, 4J, 4Q, 4K, 4A).
bool build_stitched_50_2_state(const FlywheelCatalog& flywheels,
                               const FuseCatalog& fuses,
                               const StitchCandidate& cand,
                               uint16_t phase_a,
                               uint16_t phase_b,
                               GameState64& out_state);

} // namespace bmn
