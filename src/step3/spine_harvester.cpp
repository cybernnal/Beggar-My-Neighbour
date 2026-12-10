#include "bmn/spine_harvester.hpp"

#include <algorithm>
#include <cassert>

#include "bmn/cycle91.hpp"
#include "bmn/prev_operator.hpp"

namespace bmn {
namespace {

inline uint64_t low_bits_mask(uint32_t width) {
    return (width == 0u) ? 0ULL : ((1ULL << width) - 1ULL);
}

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

inline GameState64 build_pred_state(uint8_t winner, uint8_t loser, uint8_t cur_owner,
                                    const Pile64& tw, const Pile64& tl, const Pile64& l,
                                    uint64_t rem_mask, uint64_t wrem_vals,
                                    uint32_t cur_idx, uint32_t cur_vb, uint32_t r) {
    const uint32_t b_cur   = r >> 1u;
    const uint32_t b_other = (r + 1u) >> 1u;
    const uint32_t b_win   = (cur_owner == 0u) ? b_cur : b_other;
    const uint32_t b_los   = (cur_owner == 0u) ? b_other : b_cur;
    const uint8_t  tw_len  = static_cast<uint8_t>(tw.len + b_win);
    const uint8_t  tl_len  = static_cast<uint8_t>(tl.len + b_los);

    GameState64 pred{};
    pred.mask[winner]    = (tw.mask << b_win) | (rem_mask << tw_len);
    pred.vals[winner]    = tw.vals | (wrem_vals << tw.valBits);
    pred.len[winner]     = static_cast<uint8_t>(tw_len + static_cast<uint8_t>(cur_idx - r));
    pred.valBits[winner] = static_cast<uint8_t>(tw.valBits + cur_vb);

    pred.mask[loser]    = (tl.mask << b_los) | (l.mask << tl_len);
    pred.vals[loser]    = tl.vals | (l.vals << tl.valBits);
    pred.len[loser]     = static_cast<uint8_t>(tl_len + l.len);
    pred.valBits[loser] = static_cast<uint8_t>(tl.valBits + l.valBits);

    pred.active = static_cast<uint8_t>(winner ^ (cur_owner ^ (r & 1u)));
    assert_state_invariants_64(pred);
    return pred;
}

inline bool is_better_tricks(const GameResult& a, const GameResult& b) { return (a.tricks != b.tricks) ? (a.tricks > b.tricks) : (a.turns > b.turns); }
inline bool is_better_turns(const GameResult& a, const GameResult& b)  { return (a.turns != b.turns) ? (a.turns > b.turns) : (a.tricks > b.tricks); }
inline SpineHarvestResult make_nonfinite_result(const GameState64& canon, const GameResult& r) {
    SpineHarvestResult bad{};
    bad.best_tricks_state = canon; bad.best_tricks_res = r;
    bad.best_turns_state  = canon; bad.best_turns_res  = r;
    return bad;
}

} // namespace

void expand_prev_fast(const GameState64& s,
                      std::vector<GameState64>& out_next,
                      std::vector<GameState64>& out_hits_26) {
    assert_state_invariants_64(s);

    const uint8_t winner = s.active;
    const uint8_t loser  = static_cast<uint8_t>(winner ^ 1u);
    const Pile64  w      = get_pile_64(s, winner);
    const Pile64  l      = get_pile_64(s, loser);
    if (w.len < 2u || w.mask == 0ULL) return;

    const uint32_t ik = 63u - lzcnt64_safe(w.mask);
    const uint32_t vk = static_cast<uint32_t>((w.vals >> (w.valBits - 2u)) & 3ULL);
    const uint32_t pk = vk + 1u;
    if (static_cast<uint32_t>(w.len - 1u) - ik != pk) return;

    const uint32_t total_len    = static_cast<uint32_t>(w.len) + static_cast<uint32_t>(l.len);
    const bool     l_has_suffix = (l.mask != 0ULL) && pile_has_valid_trick_suffix(l);

    Pile64 tw{1ULL, static_cast<uint64_t>(vk), 1u, 2u};
    Pile64 tl{0ULL, 0ULL, static_cast<uint8_t>(pk), 0u};

    uint64_t rem_mask  = w.mask ^ (1ULL << ik);
    int32_t  cur_idx   = static_cast<int32_t>(ik);
    uint32_t cur_vb    = static_cast<uint32_t>(w.valBits - 2u);
    uint8_t  cur_owner = 0u;

    while (true) {
        const int32_t  prev_idx  = (rem_mask != 0ULL) ? static_cast<int32_t>(63u - lzcnt64_safe(rem_mask)) : -1;
        const uint32_t gap       = static_cast<uint32_t>(cur_idx - prev_idx - 1);
        const uint64_t wrem_vals = w.vals & low_bits_mask(cur_vb);

        // Condition B: O(1) r-independent check for starter_rel == 1 (pred.active == loser).
        bool loser_alive = false;
        if (l.mask != 0ULL) {
            loser_alive = l_has_suffix;
        } else if (tl.mask != 0ULL) {
            const uint32_t msb_tl = 63u - lzcnt64_safe(tl.mask);
            const uint32_t trail  = (static_cast<uint32_t>(tl.len - 1u) - msb_tl) + static_cast<uint32_t>(l.len);
            const uint32_t p_tl   = static_cast<uint32_t>((tl.vals >> (tl.valBits - 2u)) & 3ULL) + 1u;
            loser_alive = (trail == p_tl);
        }

        // Condition C: at most one r in [0, gap] satisfies starter_rel == 0 && state_has_prev(pred).
        const uint32_t v_prev   = (prev_idx >= 0) ? static_cast<uint32_t>((w.vals >> (cur_vb - 2u)) & 3ULL) : vk;
        const uint32_t p_target = v_prev + 1u;
        int32_t        r_win    = -1;
        if (gap >= p_target) {
            const uint32_t rw = gap - p_target;
            if ((cur_owner ^ (rw & 1u)) == 0u) r_win = static_cast<int32_t>(rw);
        }

        // Condition A: at most two r in [0, gap] yield a 26/26 split (L_new.len == 26).
        int32_t r26_a = -1, r26_b = -1;
        if (total_len == kDeckSize) {
            const int32_t need_los = static_cast<int32_t>(kHandSize) -
                                     (static_cast<int32_t>(tl.len) + static_cast<int32_t>(l.len));
            if (need_los >= 0) {
                const int32_t lo = (cur_owner == 0u) ? (2 * need_los - 1) : (2 * need_los);
                const int32_t g  = static_cast<int32_t>(gap);
                if (lo >= 0 && lo <= g) r26_a = lo;
                if (lo + 1 >= 0 && lo + 1 <= g) r26_b = lo + 1;
            }
        }

        auto emit_one = [&](uint32_t r, bool alive) {
            const GameState64 pred = build_pred_state(
                winner, loser, cur_owner, tw, tl, l,
                rem_mask, wrem_vals, static_cast<uint32_t>(cur_idx), cur_vb, r);
            assert(alive == state_has_prev(pred));
            if (pred.len[0] == kHandSize && pred.len[1] == kHandSize) {
                out_hits_26.push_back(canonicalize_starter_p1(pred));
            }
            if (alive) out_next.push_back(pred);
        };

        if (!loser_alive) {
            if (r_win >= 0) emit_one(static_cast<uint32_t>(r_win), true);
            if (r26_a >= 0 && r26_a != r_win) emit_one(static_cast<uint32_t>(r26_a), false);
            if (r26_b >= 0 && r26_b != r_win && r26_b != r26_a) emit_one(static_cast<uint32_t>(r26_b), false);
        } else {
            for (uint32_t r = static_cast<uint32_t>(cur_owner ^ 1u); r <= gap; r += 2u) emit_one(r, true);
            if (r_win >= 0) emit_one(static_cast<uint32_t>(r_win), true);
            if (r26_a >= 0 && r26_a != r_win && (static_cast<uint32_t>(r26_a) & 1u) == cur_owner)
                emit_one(static_cast<uint32_t>(r26_a), false);
            if (r26_b >= 0 && r26_b != r_win && (static_cast<uint32_t>(r26_b) & 1u) == cur_owner)
                emit_one(static_cast<uint32_t>(r26_b), false);
        }

        if (prev_idx < 0 || gap >= p_target) break;

        prepend_blanks_inplace((cur_owner == 0u) ? tw : tl, gap);
        cur_owner ^= 1u;
        prepend_court_inplace((cur_owner == 0u) ? tw : tl, v_prev);
        rem_mask ^= (1ULL << static_cast<uint32_t>(prev_idx));
        cur_idx = prev_idx;
        cur_vb -= 2u;
    }
}

SpineHarvestResult harvest_spine_from_state(const GameState64& seed,
                                            uint32_t rem_tricks,
                                            const GameState64* fallback_26,
                                            uint32_t fallback_tricks,
                                            SpineWorkspace& ws,
                                            const SpineHarvestOptions& opts) {
    SpineHarvestResult res{};
    res.valid_finite = true;
    ws.reserve_default();
    ws.layer_a.clear(); ws.layer_b.clear(); ws.depth_hits.clear(); ws.tip_hits.clear();
    ws.layer_a.push_back(seed);

    const uint32_t win_start = (opts.turns_window_floor > opts.tip_window)
                                   ? (opts.turns_window_floor - opts.tip_window) : 0u;
    uint32_t max_hit_tricks = 0u;

    for (uint32_t d = 1u; d <= opts.max_extra_depth && !ws.layer_a.empty(); ++d) {
        if (res.nodes_expanded >= opts.max_nodes) { res.truncated = true; break; }
        const size_t to_expand = std::min(ws.layer_a.size(),
                                          static_cast<size_t>(opts.max_nodes - res.nodes_expanded));
        if (to_expand < ws.layer_a.size()) res.truncated = true;

        ws.layer_b.clear();
        ws.depth_hits.clear();
        for (size_t i = 0u; i < to_expand; ++i) expand_prev_fast(ws.layer_a[i], ws.layer_b, ws.depth_hits);
        res.nodes_expanded += static_cast<uint32_t>(to_expand);

        const uint32_t total_t = rem_tricks + d;
        if (!ws.depth_hits.empty()) {
            res.hits_26_found += static_cast<uint32_t>(ws.depth_hits.size());
            res.max_tree_depth = d;
            if (total_t > max_hit_tricks) max_hit_tricks = total_t;

            if (total_t < win_start) {
                ws.tip_hits.clear();
            } else if (ws.tip_hits.size() > 64u && ws.tip_hits.front().tricks + opts.tip_window < total_t) {
                const uint32_t keep_floor = (total_t > opts.tip_window) ? (total_t - opts.tip_window) : 0u;
                size_t wr = 0u;
                for (size_t i = 0u; i < ws.tip_hits.size(); ++i) {
                    if (ws.tip_hits[i].tricks >= keep_floor) ws.tip_hits[wr++] = ws.tip_hits[i];
                }
                ws.tip_hits.resize(wr);
            }
            for (const GameState64& h : ws.depth_hits) ws.tip_hits.push_back(SpineHit{h, total_t});
        }

        if (res.truncated) break;
        if (!ws.layer_b.empty()) res.max_tree_depth = d;
        ws.layer_a.swap(ws.layer_b);
    }

    const uint32_t eval_floor = (max_hit_tricks >= opts.turns_window_floor && max_hit_tricks > opts.tip_window)
                                    ? (max_hit_tricks - opts.tip_window) : max_hit_tricks;
    bool have_best = false;
    auto eval_candidate = [&](const GameState64& st, uint32_t expected_t, bool check_expected) {
        const GameResult r = simulate_game_64(st, T_fast, T_max);
        if (r.status != GameStatus::FINITE || (check_expected && r.tricks != expected_t)) {
            ++res.invariant_mismatches;
            assert(false && "Spine harvester exact Prev invariant mismatch");
            return;
        }
        if (!have_best) {
            res.best_tricks_state = st; res.best_tricks_res = r;
            res.best_turns_state  = st; res.best_turns_res  = r;
            have_best = true;
            return;
        }
        if (is_better_tricks(r, res.best_tricks_res)) { res.best_tricks_state = st; res.best_tricks_res = r; }
        if (is_better_turns(r, res.best_turns_res))   { res.best_turns_state  = st; res.best_turns_res  = r; }
    };

    for (const SpineHit& h : ws.tip_hits) {
        if (h.tricks >= eval_floor) eval_candidate(h.state, h.tricks, true);
    }
    if (fallback_26 != nullptr && (!have_best || max_hit_tricks < fallback_tricks)) {
        eval_candidate(canonicalize_starter_p1(*fallback_26), fallback_tricks, false);
    }
    return res;
}

SpineHarvestResult harvest_spine_s8(const GameState64& start,
                                    uint32_t input_tricks,
                                    SpineWorkspace& ws,
                                    const SpineHarvestOptions& opts) {
    const GameState64 canon = canonicalize_starter_p1(start);
    uint32_t t_in = input_tricks;
    if (t_in == 0u) {
        const GameResult init_r = simulate_game_64(canon, T_fast, T_max);
        if (init_r.status != GameStatus::FINITE) return make_nonfinite_result(canon, init_r);
        t_in = init_r.tricks;
    }

    auto advance_exact = [&](uint32_t steps, GameState64& out_cur) -> bool {
        out_cur = canon;
        uint32_t turns = 0u;
        uint8_t win = 0xFFu;
        for (uint32_t i = 0u; i < steps; ++i) {
            if (out_cur.len[0] == 0u || out_cur.len[1] == 0u) return false;
            if (!step_trick_64(out_cur, turns, win)) return false;
        }
        return true;
    };

    uint32_t entry = std::min((t_in >= opts.s2_threshold) ? opts.entry_s2 : opts.entry_s1, t_in);
    GameState64 cur{};
    if (!advance_exact(entry, cur)) {
        const GameResult chk = simulate_game_64(canon, T_fast, T_max);
        if (chk.status != GameStatus::FINITE) return make_nonfinite_result(canon, chk);
        t_in  = chk.tricks;
        entry = std::min((t_in >= opts.s2_threshold) ? opts.entry_s2 : opts.entry_s1, t_in);
        advance_exact(entry, cur);
    }

    SpineHarvestOptions sub_opts = opts;
    sub_opts.max_extra_depth     = opts.max_extra_depth + entry;
    SpineHarvestResult res = harvest_spine_from_state(cur, t_in - entry, &canon, t_in, ws, sub_opts);
    res.input_tricks = t_in;
    res.entry_offset = static_cast<uint8_t>(entry);
    return res;
}

} // namespace bmn
