#include "bmn/prev_operator.hpp"

namespace bmn {
namespace {

inline void prepend_blanks_inplace(Pile64& p, uint32_t count) {
    if (count == 0u) return;
    p.mask <<= count;
    p.len = static_cast<uint8_t>(p.len + count);
}

inline void prepend_court_inplace(Pile64& p, uint32_t val2) {
    p.mask    = (p.mask << 1u) | 1ULL;
    p.len     = static_cast<uint8_t>(p.len + 1u);
    p.vals    = (p.vals << 2u) | static_cast<uint64_t>(val2);
    p.valBits = static_cast<uint8_t>(p.valBits + 2u);
}

inline uint64_t low_bits_mask(uint32_t width) {
    return (width == 0u) ? 0ULL : ((1ULL << width) - 1ULL);
}

} // namespace

size_t enumerate_trick_splits(const Pile64& w, TrickSplit* out, size_t max_out) {
    assert_pile_invariants_64(w.mask, w.vals, w.len, w.valBits);
    if (w.len < 2u || w.mask == 0ULL || max_out == 0u) return 0u;

    const uint32_t ik = 63u - lzcnt64_safe(w.mask);
    const uint32_t vk = static_cast<uint32_t>((w.vals >> (w.valBits - 2u)) & 3ULL);
    const uint32_t pk = vk + 1u;
    if (static_cast<uint32_t>(w.len - 1u) - ik != pk) return 0u;

    // Initialize suffix piles with c_k (owned by winner = 0) and pk trailing blanks (loser = 1).
    Pile64 tw{};
    tw.mask    = 1ULL;
    tw.vals    = static_cast<uint64_t>(vk);
    tw.len     = 1u;
    tw.valBits = 2u;

    Pile64 tl{};
    tl.len = static_cast<uint8_t>(pk);

    uint64_t rem_mask  = w.mask ^ (1ULL << ik);
    int32_t  cur_idx   = static_cast<int32_t>(ik);
    uint32_t cur_vb    = static_cast<uint32_t>(w.valBits - 2u);
    uint8_t  cur_owner = 0u; // 0 = winner, 1 = loser
    size_t   count     = 0u;

    while (true) {
        const int32_t  prev_idx  = (rem_mask != 0ULL)
                                       ? static_cast<int32_t>(63u - lzcnt64_safe(rem_mask))
                                       : -1;
        const uint32_t gap       = static_cast<uint32_t>(cur_idx - prev_idx - 1);
        const uint64_t wrem_vals = w.vals & low_bits_mask(cur_vb);

        // Every r in [0, gap] assigns r alternating normal-play blanks before c_j (incl. |T|==|W|).
        for (uint32_t r = 0u; r <= gap; ++r) {
            if (count >= max_out) return count;
            const uint32_t b_cur   = r >> 1u;
            const uint32_t b_other = (r + 1u) >> 1u;
            const uint32_t b_win   = (cur_owner == 0u) ? b_cur : b_other;
            const uint32_t b_los   = (cur_owner == 0u) ? b_other : b_cur;

            TrickSplit& sp = out[count++];
            sp.tw.mask     = tw.mask << b_win;
            sp.tw.vals     = tw.vals;
            sp.tw.len      = static_cast<uint8_t>(tw.len + b_win);
            sp.tw.valBits  = tw.valBits;

            sp.tl.mask     = tl.mask << b_los;
            sp.tl.vals     = tl.vals;
            sp.tl.len      = static_cast<uint8_t>(tl.len + b_los);
            sp.tl.valBits  = tl.valBits;

            // Bits strictly between prev_idx and cur_idx are all 0, so w_rem.mask is rem_mask.
            sp.w_rem.mask    = rem_mask;
            sp.w_rem.vals    = wrem_vals;
            sp.w_rem.len     = static_cast<uint8_t>(static_cast<uint32_t>(cur_idx) - r);
            sp.w_rem.valBits = static_cast<uint8_t>(cur_vb);

            sp.starter_rel = static_cast<uint8_t>(cur_owner ^ (r & 1u));

            assert_pile_invariants_64(sp.tw.mask, sp.tw.vals, sp.tw.len, sp.tw.valBits);
            assert_pile_invariants_64(sp.tl.mask, sp.tl.vals, sp.tl.len, sp.tl.valBits);
            assert_pile_invariants_64(sp.w_rem.mask, sp.w_rem.vals, sp.w_rem.len, sp.w_rem.valBits);
        }

        if (prev_idx < 0) break;
        const uint32_t v_prev = static_cast<uint32_t>((w.vals >> (cur_vb - 2u)) & 3ULL);
        const uint32_t p_prev = v_prev + 1u;
        if (gap >= p_prev) break;

        // c_j interrupted c_{j-1} after cur_owner played gap blanks.
        prepend_blanks_inplace((cur_owner == 0u) ? tw : tl, gap);
        cur_owner ^= 1u;
        prepend_court_inplace((cur_owner == 0u) ? tw : tl, v_prev);
        rem_mask ^= (1ULL << static_cast<uint32_t>(prev_idx));
        cur_idx = prev_idx;
        cur_vb -= 2u;
    }

    return count;
}

size_t enumerate_prev_states(const GameState64& s,
                             GameState64* out,
                             size_t max_out,
                             bool filter_dead_ends) {
    assert_state_invariants_64(s);
    if (max_out == 0u) return 0u;

    const uint8_t winner = s.active;
    const uint8_t loser  = static_cast<uint8_t>(winner ^ 1u);
    const Pile64  w      = get_pile_64(s, winner);
    const Pile64  l      = get_pile_64(s, loser);

    TrickSplit splits[kMaxPrevBranching];
    const size_t n_splits = enumerate_trick_splits(w, splits, kMaxPrevBranching);

    size_t written = 0u;
    for (size_t i = 0u; i < n_splits; ++i) {
        const TrickSplit& sp = splits[i];
        GameState64 pred{};
        set_pile_64(pred, winner, prepend_pile_64(sp.tw, sp.w_rem));
        set_pile_64(pred, loser, prepend_pile_64(sp.tl, l));
        pred.active = static_cast<uint8_t>(winner ^ sp.starter_rel);
        assert_state_invariants_64(pred);

        if (filter_dead_ends && (pred.len[0] != kHandSize || pred.len[1] != kHandSize) && !state_has_prev(pred)) {
            continue;
        }
        out[written++] = pred;
        if (written >= max_out) break;
    }
    return written;
}

} // namespace bmn
