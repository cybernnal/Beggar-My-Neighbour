#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/catalog_fmt.hpp"

namespace bmn {

struct ReversePiecePreimage {
    Pile64   piece{};
    uint16_t pass_tricks = 0u;
};

struct ReversePieceOptions {
    bool     only_vmm      = false; // Restrict emitted preimages to V_{--} (leading "--")
    uint64_t max_nodes     = 200000ULL;
    size_t   max_preimages = 4096u;
};

struct ReversePieceStats {
    uint64_t nodes_visited = 0ULL;
    bool     truncated     = false;
};

struct FuseExtendOptions {
    uint16_t max_extra_depth     = 4u;
    bool     only_vmm            = true;  // Set false on final frontier to allow +1 V_+ depth
    bool     allow_final_vplus   = true;  // Include non-V_{--} roots as terminal depth+1 leaves
    uint64_t max_nodes_per_query = 100000ULL;
    size_t   max_preimages_node  = 512u;
    size_t   max_frontier_width  = 2048u;
    size_t   max_total_output    = 16384u;
};

// Enumerate exact preimages Delta such that local J- pass f(Delta) == delta_out (clean pass).
// Unwinds from (Front = "", Back = W' J -, P2 = J-, winner = P1) back to
// (Front = Delta J, Back = "", P2 = J-, starter = P1). Guaranteed acyclic (|Front| strictly grows).
ReversePieceStats invert_piece_pass(const Pile64& delta_out,
                                    std::vector<ReversePiecePreimage>& out,
                                    const ReversePieceOptions& opts = {});

// Selectively extend Regime C Fuse roots backward via bounded BFS over f^{-1}.
// Returns newly discovered deeper FuseRecords tagged with kFuseFlagFinvExt (roots not duplicated).
std::vector<FuseRecord> extend_fuse_roots_finv(const std::vector<FuseRecord>& roots,
                                               const FuseExtendOptions& opts = {});

} // namespace bmn
