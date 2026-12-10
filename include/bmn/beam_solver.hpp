#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/catalog_fmt.hpp"
#include "bmn/stitcher.hpp"
#include "bmn/types.hpp"

namespace bmn {

class Watchdog;

// Stage A forward peak scan is mathematically impossible when L_fly <= 22 (max len(P2) <= L_fly + 2).
inline constexpr uint8_t kStageAMinFlyLen = 24u;

enum class SolvedStage : uint8_t {
    STAGE_A_PEAK = 1u,
    STAGE_B_PREV = 2u
};

struct SolvedCandidate {
    GameState64 state{};           // Canonical P1-to-move (active == 0) balanced 26/26 deal
    SolvedStage stage            = SolvedStage::STAGE_B_PREV;
    uint8_t     crash_type       = 0u;
    uint8_t     starter_swapped  = 0u; // 1 if starter == 2 (active == 1) required P1/P2 label swap
    uint8_t     reserved         = 0u;
    uint16_t    phase_a          = 0u;
    uint16_t    phase_b          = 0u;
    uint32_t    prev_depth       = 0u; // Backward Prev steps added (0 for Stage A)
    uint32_t    seed_tricks      = 0u; // Verified finite trick count of 50/2 seed
    uint32_t    expected_tricks  = 0u; // Exact inherited trick count (seed_tricks +/- offset)
    uint32_t    candidate_index  = 0u;
};

struct BeamConfig {
    uint32_t beam_width         = 4096u;
    uint32_t max_prev_depth     = 64u;
    uint32_t max_phase_b        = 0u; // 0 = explore all C_B phases of Flywheel B
    uint32_t min_record_tricks  = kRecordTargetTricks; // >= 1,165
    uint32_t max_hits_per_cand  = 4u;
    uint32_t max_total_hits     = 1024u;
    uint32_t num_threads        = 0u; // 0 = recommended physical P-cores (clamped 1..8)
    size_t   max_visited_seed   = 262144u;
    bool     use_stage_a        = true;
    bool     use_stage_b        = true;
    bool     use_post_pass0     = true; // Exposes f(Delta_fly^(p)) J - tail at bottom of P1
    bool     use_mid_pass_peak  = true; // Also seeds Prev from peak trick-boundary len(P2) in Pass 0
};

struct BeamStats {
    uint64_t seeds_checked_50_2     = 0ULL;
    uint64_t seeds_verified_finite  = 0ULL;
    uint64_t seeds_rejected_nonfin  = 0ULL;
    uint64_t seeds_skipped_short    = 0ULL;
    uint64_t stage_a_scans          = 0ULL;
    uint64_t stage_a_hits           = 0ULL;
    uint64_t stage_b_runs           = 0ULL;
    uint64_t prev_nodes_expanded    = 0ULL;
    uint64_t stage_b_hits           = 0ULL;
    uint64_t starter_swaps          = 0ULL;
    bool     aborted_ram            = false;
    uint32_t threads_used           = 1u;
};

// Optional custom 52-card verifier (e.g., Step 3c GPU batch callback). Defaults to simulate_game_64.
using SeedVerifyFn = std::function<GameResult(const GameState64&)>;

// Run Stage B Prev beam search strictly from an ALREADY verified finite trick-boundary seed.
// Immediately returns empty (0 expansions) if seed_result.status != GameStatus::FINITE.
std::vector<SolvedCandidate> run_prev_beam_from_verified_seed(const GameState64& verified_seed,
                                                              const GameResult& seed_result,
                                                              const BeamConfig& cfg,
                                                              uint64_t* nodes_expanded = nullptr);

// Solve stitched candidates across all C cyclic Flywheel phases pinned to host P-cores (6-8T).
// Enforces 50/2 Termination Inheritance verification strictly BEFORE any Stage A/B exploration.
std::vector<SolvedCandidate> solve_stitched_candidates(const FlywheelCatalog& flywheels,
                                                       const FuseCatalog& fuses,
                                                       const std::vector<StitchCandidate>& candidates,
                                                       const BeamConfig& cfg = {},
                                                       BeamStats* out_stats = nullptr,
                                                       Watchdog* watchdog = nullptr,
                                                       const SeedVerifyFn& verifier = {});

} // namespace bmn
