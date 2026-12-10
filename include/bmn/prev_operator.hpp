#pragma once

#include <cstddef>
#include <cstdint>

#include "bmn/bitboard64.hpp"
#include "bmn/types.hpp"

namespace bmn {

// Every valid 1-trick suffix T = W[cut .. m - 1] has a distinct cut index in [0, m - 1].
// With m <= 63 (m <= 52 in standard BMN), branching never exceeds 63.
inline constexpr size_t kMaxPrevBranching = 64u;

// Result of stripping one valid completed trick suffix T from winner's pile W.
struct TrickSplit {
    Pile64  tw;              // Winner's contributed cards (top = first played by winner)
    Pile64  tl;              // Loser's contributed cards (top = first played by loser)
    Pile64  w_rem;           // Remaining top prefix W[0 .. cut - 1] (may be empty if |T| == |W|)
    uint8_t starter_rel = 0; // 0 = trick winner started the trick, 1 = trick loser started
};

inline Pile64 prepend_pile_64(const Pile64& top, const Pile64& bot) {
    assert_pile_invariants_64(top.mask, top.vals, top.len, top.valBits);
    assert_pile_invariants_64(bot.mask, bot.vals, bot.len, bot.valBits);
    assert(static_cast<uint32_t>(top.len) + static_cast<uint32_t>(bot.len) <= 63u);
    assert(static_cast<uint32_t>(top.valBits) + static_cast<uint32_t>(bot.valBits) <= 62u);

    Pile64 out{};
    out.mask    = top.mask | (bot.mask << top.len);
    out.len     = static_cast<uint8_t>(top.len + bot.len);
    out.vals    = top.vals | (bot.vals << top.valBits);
    out.valBits = static_cast<uint8_t>(top.valBits + bot.valBits);
    assert_pile_invariants_64(out.mask, out.vals, out.len, out.valBits);
    return out;
}

inline Pile64 get_pile_64(const GameState64& s, uint8_t idx) {
    return Pile64{s.mask[idx], s.vals[idx], s.len[idx], s.valBits[idx]};
}

inline void set_pile_64(GameState64& s, uint8_t idx, const Pile64& p) {
    s.mask[idx]    = p.mask;
    s.vals[idx]    = p.vals;
    s.len[idx]     = p.len;
    s.valBits[idx] = p.valBits;
}

// Necessary and sufficient O(1) check that winner pile W admits >= 1 valid trick suffix T:
// m >= 2, maskW != 0, and trailing blanks (m - 1) - i_k == penalty(c_k).
inline bool pile_has_valid_trick_suffix(const Pile64& w) {
    if (w.len < 2u || w.mask == 0ULL) return false;
    const uint32_t ik      = 63u - lzcnt64_safe(w.mask);
    const uint32_t t_trail = static_cast<uint32_t>(w.len - 1u) - ik;
    const uint32_t pk      = static_cast<uint32_t>((w.vals >> (w.valBits - 2u)) & 3ULL) + 1u;
    return t_trail == pk;
}

// Exact O(1) 1-step dead-end filter for trick-boundary state s (active = trick winner).
inline bool state_has_prev(const GameState64& s) {
    const uint8_t w = s.active;
    return pile_has_valid_trick_suffix(get_pile_64(s, w));
}

// If a reached 26/26 state has P2 to move (active == 1 / "starter == 2"), swap P1 and P2 labels
// to produce an equivalent canonical P1-to-move (active == 0) starting deal.
inline GameState64 canonicalize_starter_p1(GameState64 s) {
    if (s.active == 1u) {
        swap_pile_regs(s.mask[0], s.vals[0], s.len[0], s.valBits[0],
                       s.mask[1], s.vals[1], s.len[1], s.valBits[1]);
        s.active = 0u;
    }
    return s;
}

// Enumerate every valid completed trick suffix split of winner pile W (including |T| == |W|).
// Writes at most max_out entries and returns the number written.
size_t enumerate_trick_splits(const Pile64& w, TrickSplit* out, size_t max_out = kMaxPrevBranching);

// Enumerate exact 1-trick predecessors of trick-boundary state s (s.active = trick winner).
// When filter_dead_ends is true, omits predecessors with len[1] != kHandSize and !state_has_prev.
// Note: inspects the full new active pile (handling |T| == |W| cleanly via T_winner).
size_t enumerate_prev_states(const GameState64& s,
                             GameState64* out,
                             size_t max_out = kMaxPrevBranching,
                             bool filter_dead_ends = false);

} // namespace bmn
