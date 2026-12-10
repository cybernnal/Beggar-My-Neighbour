#include "bmn/reverse_piece.hpp"

#include <algorithm>
#include <cassert>
#include <unordered_set>

#include "bmn/piece_harness.hpp"
#include "bmn/prev_operator.hpp"

namespace bmn {
namespace {

struct ReverseCtx {
    uint8_t                            len = 0u;
    ReversePieceOptions                opts{};
    ReversePieceStats                  stats{};
    std::vector<ReversePiecePreimage>* out = nullptr;

    void dfs(const Pile64& front,
             const Pile64& back,
             const Pile64& p2,
             uint8_t active,
             uint16_t tricks) {
        if (opts.max_nodes > 0ULL && stats.nodes_visited >= opts.max_nodes) {
            stats.truncated = true;
            return;
        }
        if (out->size() >= opts.max_preimages) {
            stats.truncated = true;
            return;
        }
        ++stats.nodes_visited;

        if (back.len == 0u) {
            const bool p2_is_j_blank = (p2.len == 2u && p2.mask == 1ULL && p2.vals == 0ULL);
            if (active == 0u && p2_is_j_blank) {
                assert(front.len == static_cast<uint8_t>(len + 1u));
                assert(((front.mask >> len) & 1ULL) == 1ULL);
                assert(front.valBits >= 2u && ((front.vals >> (front.valBits - 2u)) & 3ULL) == 0ULL);

                Pile64 delta{};
                delta.len     = len;
                delta.mask    = front.mask & ((1ULL << len) - 1ULL);
                delta.valBits = static_cast<uint8_t>(front.valBits - 2u);
                delta.vals    = (delta.valBits == 0u)
                                    ? 0ULL
                                    : (front.vals & ((1ULL << delta.valBits) - 1ULL));
                assert_pile_invariants_64(delta.mask, delta.vals, delta.len, delta.valBits);

                if (!opts.only_vmm || is_vmm_piece_64(delta.mask, len)) {
                    out->push_back(ReversePiecePreimage{delta, tricks});
                }
                return;
            }
            // Lossless prune: with Back empty, active==0 has no suffix and active==1 strictly shrinks P2.
            if (active == 0u || p2.len <= 2u) return;
        }

        TrickSplit splits[kMaxPrevBranching];
        if (active == 0u) {
            const size_t n = enumerate_trick_splits(back, splits, kMaxPrevBranching);
            for (size_t i = 0u; i < n; ++i) {
                const TrickSplit& sp = splits[i];
                dfs(prepend_pile_64(sp.tw, front),
                    sp.w_rem,
                    prepend_pile_64(sp.tl, p2),
                    sp.starter_rel,
                    static_cast<uint16_t>(tricks + 1u));
                if (stats.truncated) return;
            }
        } else {
            const size_t n = enumerate_trick_splits(p2, splits, kMaxPrevBranching);
            for (size_t i = 0u; i < n; ++i) {
                const TrickSplit& sp = splits[i];
                dfs(prepend_pile_64(sp.tl, front),
                    back,
                    prepend_pile_64(sp.tw, sp.w_rem),
                    static_cast<uint8_t>(1u ^ sp.starter_rel),
                    static_cast<uint16_t>(tricks + 1u));
                if (stats.truncated) return;
            }
        }
    }
};

struct PieceKey {
    uint64_t mask = 0ULL;
    uint32_t vals = 0u;
    uint8_t  len  = 0u;

    bool operator==(const PieceKey& o) const {
        return mask == o.mask && vals == o.vals && len == o.len;
    }
};

struct PieceKeyHash {
    size_t operator()(const PieceKey& k) const {
        uint64_t h = k.mask ^ (static_cast<uint64_t>(k.vals) * 0x9E3779B97F4A7C15ULL);
        h ^= static_cast<uint64_t>(k.len) * 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 30u;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27u;
        return static_cast<size_t>(h);
    }
};

} // namespace

ReversePieceStats invert_piece_pass(const Pile64& delta_out,
                                    std::vector<ReversePiecePreimage>& out,
                                    const ReversePieceOptions& opts) {
    assert_pile_invariants_64(delta_out.mask, delta_out.vals, delta_out.len, delta_out.valBits);
    out.clear();
    ReversePieceStats empty_stats{};
    if (delta_out.len == 0u || delta_out.len > 60u || delta_out.valBits > 58u) {
        return empty_stats;
    }
    // Boundary Suffix Theorem: clean-pass output f(Delta) = -W' always starts with '-'.
    if (!starts_with_blank_64(delta_out.mask, delta_out.len)) {
        return empty_stats;
    }

    const uint8_t L      = delta_out.len;
    const uint8_t wp_len = static_cast<uint8_t>(L - 1u);

    Pile64 back{};
    back.mask    = (delta_out.mask >> 1u) | (1ULL << wp_len); // W' J -
    back.vals    = delta_out.vals;                            // Trailing J has val2 = 0
    back.len     = static_cast<uint8_t>(L + 1u);
    back.valBits = static_cast<uint8_t>(delta_out.valBits + 2u);

    Pile64 p2{};
    p2.mask    = 1ULL; // J-
    p2.vals    = 0ULL;
    p2.len     = 2u;
    p2.valBits = 2u;

    Pile64 front{};
    ReverseCtx ctx{L, opts, {}, &out};
    ctx.dfs(front, back, p2, 0u, 0u);
    return ctx.stats;
}

std::vector<FuseRecord> extend_fuse_roots_finv(const std::vector<FuseRecord>& roots,
                                               const FuseExtendOptions& opts) {
    std::vector<FuseRecord> extended;
    if (roots.empty() || opts.max_extra_depth == 0u || opts.max_total_output == 0u) {
        return extended;
    }

    std::unordered_set<PieceKey, PieceKeyHash> seen;
    seen.reserve(std::min<size_t>(opts.max_total_output * 2u, 65536u));

    std::vector<FuseRecord> frontier;
    frontier.reserve(roots.size());
    for (const FuseRecord& r : roots) {
        if (r.len == 0u || r.len > 47u || !starts_with_blank_64(r.mask, r.len)) continue;
        if (seen.insert(PieceKey{r.mask, r.vals, r.len}).second) {
            frontier.push_back(r);
        }
    }

    ReversePieceOptions qopts{};
    qopts.only_vmm      = opts.only_vmm && !opts.allow_final_vplus;
    qopts.max_nodes     = opts.max_nodes_per_query;
    qopts.max_preimages = opts.max_preimages_node;

    std::vector<ReversePiecePreimage> pre;
    for (uint16_t step = 0u; step < opts.max_extra_depth && !frontier.empty(); ++step) {
        std::vector<FuseRecord> next_frontier;
        for (const FuseRecord& cur : frontier) {
            if (cur.depth_k == 0xFFFFu) continue;
            const Pile64 cur_pile = piece_to_pile64(cur.mask, cur.vals, cur.len);
            invert_piece_pass(cur_pile, pre, qopts);
            for (const ReversePiecePreimage& item : pre) {
                if (item.piece.valBits > 32u) continue;
                const uint32_t vals32 = static_cast<uint32_t>(item.piece.vals);
                if (!seen.insert(PieceKey{item.piece.mask, vals32, item.piece.len}).second) {
                    continue;
                }
                const bool is_vmm = is_vmm_piece_64(item.piece.mask, item.piece.len);
                const PiecePass64 chk = eval_piece_64(item.piece);
                assert(chk.result.crash == CrashType::NONE);
                assert(chk.out_piece.mask == cur_pile.mask && chk.out_piece.vals == cur_pile.vals);
                assert(chk.result.tricks == item.pass_tricks);

                FuseRecord child = cur;
                child.mask         = item.piece.mask;
                child.vals         = vals32;
                child.depth_k      = static_cast<uint16_t>(cur.depth_k + 1u);
                child.clean_tricks = cur.clean_tricks + chk.result.tricks;
                child.clean_turns  = cur.clean_turns + chk.result.turns;
                child.flags        = static_cast<uint8_t>((is_vmm ? kFuseFlagVmm : 0u) | kFuseFlagFinvExt);

                extended.push_back(child);
                if (extended.size() >= opts.max_total_output) return extended;

                // Only V_{--} pieces can themselves lie in the image V_- for further extension.
                if (is_vmm && starts_with_blank_64(child.mask, child.len)) {
                    next_frontier.push_back(child);
                }
            }
        }

        if (next_frontier.size() > opts.max_frontier_width) {
            std::partial_sort(next_frontier.begin(),
                              next_frontier.begin() + static_cast<ptrdiff_t>(opts.max_frontier_width),
                              next_frontier.end(),
                              [](const FuseRecord& a, const FuseRecord& b) {
                                  if (a.depth_k != b.depth_k) return a.depth_k > b.depth_k;
                                  return (a.clean_tricks + a.crash_tricks) >
                                         (b.clean_tricks + b.crash_tricks);
                              });
            next_frontier.resize(opts.max_frontier_width);
        }
        frontier.swap(next_frontier);
    }

    return extended;
}

} // namespace bmn
