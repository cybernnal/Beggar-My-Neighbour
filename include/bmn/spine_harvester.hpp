#pragma once

#include <cstdint>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/types.hpp"

namespace bmn {

// Configuration for single-point S_8 / S_16 collision-free Prev spine harvesting.
struct SpineHarvestOptions {
    uint32_t entry_s1           = 8u;      // Default forward offset (tricks) before backward BFS
    uint32_t entry_s2           = 16u;     // Deeper offset for high-trick seeds (>= s2_threshold)
    uint32_t s2_threshold       = 400u;    // Input trick threshold to select entry_s2
    uint32_t max_nodes          = 200000u; // Per-deal safety cap against wide pathological trees
    uint32_t max_extra_depth    = 2048u;   // Hard depth cap beyond entry offset
    uint32_t tip_window         = 24u;     // Window below tip evaluated for max-turns record
    uint32_t turns_window_floor = 850u;    // Activate multi-depth tip_window once max_tricks >= this
};

struct SpineHit {
    GameState64 state{};
    uint32_t    tricks = 0u;
};

// Reusable per-worker buffers (zero per-deal heap allocations once warmed).
struct SpineWorkspace {
    std::vector<GameState64> layer_a;
    std::vector<GameState64> layer_b;
    std::vector<GameState64> depth_hits;
    std::vector<SpineHit>    tip_hits;

    void reserve_default() {
        if (layer_a.capacity() < 4096u)    layer_a.reserve(4096u);
        if (layer_b.capacity() < 4096u)    layer_b.reserve(4096u);
        if (depth_hits.capacity() < 256u)  depth_hits.reserve(256u);
        if (tip_hits.capacity() < 256u)    tip_hits.reserve(256u);
    }
};

struct SpineHarvestResult {
    GameState64 best_tricks_state{};
    GameResult  best_tricks_res{};
    GameState64 best_turns_state{};
    GameResult  best_turns_res{};
    uint32_t    input_tricks         = 0u;
    uint32_t    max_tree_depth       = 0u;
    uint32_t    nodes_expanded       = 0u;
    uint32_t    hits_26_found        = 0u;
    uint32_t    invariant_mismatches = 0u;
    uint8_t     entry_offset         = 0u;
    bool        truncated            = false;
    bool        valid_finite         = false;
};

// O(1) closed-form r-pruned 1-trick backward expansion (zero TrickSplit[64]/GameState64[64] buffers).
// - Appends every valid 1-trick predecessor with state_has_prev(pred) == true to out_next.
// - Appends every canonicalized (active == 0) 26/26 predecessor (INCLUDING Garden-of-Eden leaves
//   with state_has_prev(pred) == false) to out_hits_26.
// Note: A 26/26 predecessor that ALSO has state_has_prev(pred) == true is appended to BOTH
// out_hits_26 (canonicalized) and out_next (uncanonicalized, preserving exact Prev ancestry).
void expand_prev_fast(const GameState64& s,
                      std::vector<GameState64>& out_next,
                      std::vector<GameState64>& out_hits_26);

// Collision-free unbounded Prev BFS from trick-boundary state `seed` known to have `rem_tricks`
// remaining tricks until termination. Reuses `ws` with zero hash sets and zero per-depth sorts.
SpineHarvestResult harvest_spine_from_state(const GameState64& seed,
                                            uint32_t rem_tricks,
                                            const GameState64* fallback_26,
                                            uint32_t fallback_tricks,
                                            SpineWorkspace& ws,
                                            const SpineHarvestOptions& opts = {});

// Single-point S_8 (or S_16 when input_tricks >= s2_threshold) spine harvester for a 26/26 deal.
// If input_tricks == 0, computes it via simulate_game_64(start, T_fast, T_max).
// Advances `entry` tricks forward via step_trick_64, then runs collision-free Prev BFS to spine tip.
SpineHarvestResult harvest_spine_s8(const GameState64& start,
                                    uint32_t input_tricks,
                                    SpineWorkspace& ws,
                                    const SpineHarvestOptions& opts = {});

} // namespace bmn
