#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <unordered_set>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/prev_operator.hpp"
#include "bmn/types.hpp"

namespace bmn::booster {

struct State91Hash {
    size_t operator()(const State91& s) const {
        uint64_t h = s.lo ^ (static_cast<uint64_t>(s.hi) * 0x9E3779B97F4A7C15ULL);
        h ^= h >> 33u;
        h *= 0xFF51AFD7ED558CCDULL;
        return static_cast<size_t>(h ^ (h >> 33u));
    }
};

struct BoostConfig {
    uint32_t beam_width       = 4096u;
    uint32_t max_prev_depth   = 96u;
    uint32_t forward_window   = 24u;
    uint32_t max_rounds       = 20u;
    uint32_t near_peak_probes = 8u;
    uint32_t near_peak_margin = 60u;
    uint32_t min_input_tricks = 0u;
    uint32_t min_log_tricks   = kRecordTargetTricks; // > 1,164
    size_t   max_visited      = 262144u;
    uint32_t num_threads      = 0u; // 0 = recommended physical P-cores (clamped 1..8)
    bool     enable_nudge     = true;
};

struct PeakEntry {
    GameState64 state{}; // Canonical P1-to-move (active == 0) 26/26 deal
    GameResult  res{};
};

struct BoostOutcome {
    PeakEntry initial{};
    PeakEntry best_tricks{};
    PeakEntry best_turns{};
    uint64_t  sims_run       = 0ULL;
    uint64_t  prev_expanded  = 0ULL;
    uint64_t  cycles_skipped = 0ULL;
    uint32_t  rounds_used    = 0u;
    uint32_t  prev_jumps     = 0u;
    uint32_t  swap_steps     = 0u;
    uint32_t  nudge_steps    = 0u;
    bool      valid_finite   = false;
};

inline bool better_by_tricks(const GameResult& a, const GameResult& b) {
    return (a.tricks != b.tricks) ? (a.tricks > b.tricks) : (a.turns > b.turns);
}

inline bool better_by_turns(const GameResult& a, const GameResult& b) {
    return (a.turns != b.turns) ? (a.turns > b.turns) : (a.tricks > b.tricks);
}

inline void record_if_better(const GameState64& canon, const GameResult& r, BoostOutcome& out) {
    if (r.status != GameStatus::FINITE) return;
    if (better_by_tricks(r, out.best_tricks.res)) out.best_tricks = PeakEntry{canon, r};
    if (better_by_turns(r, out.best_turns.res))   out.best_turns  = PeakEntry{canon, r};
}

inline GameResult eval_finite(const GameState64& s, BoostOutcome& out) {
    ++out.sims_run;
    const GameResult r = simulate_game_64(s, T_fast, T_max);
    if (r.status == GameStatus::INFINITE_CYCLE) ++out.cycles_skipped;
    return r;
}

inline void state_to_deck(const GameState64& s, std::array<Card, kDeckSize>& deck) {
    decode_pile_64(get_pile_64(s, 0u), deck.data());
    decode_pile_64(get_pile_64(s, 1u), deck.data() + kHandSize);
}

inline GameState64 deck_to_state(const std::array<Card, kDeckSize>& deck) {
    return make_game_state_64(deck.data(), kHandSize, deck.data() + kHandSize, kHandSize, 0u);
}

inline int32_t score_node(const GameState64& s) {
    const int32_t p2   = static_cast<int32_t>(s.len[1]);
    const int32_t dist = std::abs(p2 - static_cast<int32_t>(kHandSize));
    const bool aligned = (p2 < static_cast<int32_t>(kHandSize) && s.active == 0u) ||
                         (p2 > static_cast<int32_t>(kHandSize) && s.active == 1u);
    return -dist * 16 + (aligned ? 6 : 0);
}

// Continuous Stage B Prev beam from an already verified FINITE state (Termination Inheritance).
// Unlike early-exit search, retains 26/26 hits in next_layer to climb deeper backward ancestors.
inline bool run_continuous_prev(const GameState64& seed,
                                uint32_t rem_tricks,
                                const BoostConfig& cfg,
                                BoostOutcome& out) {
    if (!state_has_prev(seed) || rem_tricks + cfg.max_prev_depth < out.best_tricks.res.tricks) {
        return false;
    }
    struct Node { GameState64 s; int32_t score; };
    std::unordered_set<State91, State91Hash> visited;
    visited.reserve(std::min<size_t>(cfg.max_visited, static_cast<size_t>(cfg.beam_width) * 4u));
    visited.insert(pack91(seed));

    std::vector<Node> layer{Node{seed, score_node(seed)}}, next_layer;
    GameState64 preds[kMaxPrevBranching];
    const GameResult start_best = out.best_tricks.res;
    bool improved = false;

    for (uint32_t depth = 1u; depth <= cfg.max_prev_depth && !layer.empty(); ++depth) {
        next_layer.clear();
        const uint32_t cand_tricks = rem_tricks + depth;
        for (const Node& node : layer) {
            ++out.prev_expanded;
            const size_t n = enumerate_prev_states(node.s, preds, kMaxPrevBranching, true);
            for (size_t i = 0u; i < n; ++i) {
                const GameState64& pred = preds[i];
                if (pred.len[0] == kHandSize && pred.len[1] == kHandSize) {
                    if (cand_tricks >= out.best_tricks.res.tricks) {
                        const GameState64 canon = canonicalize_starter_p1(pred);
                        const GameResult  r     = eval_finite(canon, out);
                        if (r.status == GameStatus::FINITE) {
                            if (better_by_tricks(r, start_best)) improved = true;
                            record_if_better(canon, r, out);
                        }
                    }
                    if (!state_has_prev(pred)) continue;
                }
                if (visited.size() >= cfg.max_visited || !visited.insert(pack91(pred)).second) {
                    continue;
                }
                next_layer.push_back(Node{pred, score_node(pred)});
            }
        }
        if (next_layer.size() > cfg.beam_width) {
            std::partial_sort(next_layer.begin(),
                              next_layer.begin() + static_cast<ptrdiff_t>(cfg.beam_width),
                              next_layer.end(),
                              [](const Node& a, const Node& b) { return a.score > b.score; });
            next_layer.resize(cfg.beam_width);
        }
        layer.swap(next_layer);
    }
    return improved;
}

inline bool prev_with_forward_slack(const PeakEntry& base, const BoostConfig& cfg, BoostOutcome& out) {
    bool improved = false;
    GameState64 cur = base.state;
    uint32_t turns = 0u;
    uint8_t w = 0xFFu;
    const uint32_t lim = std::min<uint32_t>(cfg.forward_window, base.res.tricks);
    for (uint32_t f = 0u; f <= lim; ++f) {
        const uint32_t rem = base.res.tricks - f;
        if (rem + cfg.max_prev_depth >= out.best_tricks.res.tricks) {
            if (run_continuous_prev(cur, rem, cfg, out)) improved = true;
        }
        if (f == lim || !step_trick_64(cur, turns, w)) break;
    }
    if (improved) ++out.prev_jumps;
    return improved;
}

// Exhaustive distinct 2-card swaps across all 52 cards (within-hand & balanced cross-hand)
// plus optional within-hand cyclic card insertion ("nudge"), preserving exact 26/26 multiset.
inline bool local_ascent_step(const PeakEntry& base,
                              const BoostConfig& cfg,
                              std::vector<PeakEntry>& near_peaks,
                              BoostOutcome& out) {
    std::array<Card, kDeckSize> deck{};
    state_to_deck(base.state, deck);
    const uint32_t floor_t = (base.res.tricks > cfg.near_peak_margin)
                                 ? (base.res.tricks - cfg.near_peak_margin) : 1u;
    PeakEntry best = base;
    bool used_nudge = false;
    near_peaks.clear();

    auto consider = [&](const std::array<Card, kDeckSize>& d, bool is_nudge) {
        const GameState64 cand = deck_to_state(d);
        const GameResult  r    = eval_finite(cand, out);
        if (r.status != GameStatus::FINITE) return;
        record_if_better(cand, r, out);
        if (better_by_tricks(r, best.res)) {
            best       = PeakEntry{cand, r};
            used_nudge = is_nudge;
        } else if (cfg.near_peak_probes > 0u && r.tricks >= floor_t &&
                   !(pack91(cand) == pack91(base.state))) {
            near_peaks.push_back(PeakEntry{cand, r});
        }
    };

    for (size_t i = 0u; i < kDeckSize; ++i) {
        for (size_t j = i + 1u; j < kDeckSize; ++j) {
            if (deck[i] == deck[j]) continue;
            std::swap(deck[i], deck[j]);
            consider(deck, false);
            std::swap(deck[i], deck[j]);
        }
    }
    if (cfg.enable_nudge) {
        for (size_t hand = 0u; hand < 2u; ++hand) {
            const size_t off = hand * kHandSize;
            for (size_t i = 0u; i < kHandSize; ++i) {
                for (size_t j = 0u; j < kHandSize; ++j) {
                    if (i == j || i + 1u == j || j + 1u == i) continue;
                    std::array<Card, kDeckSize> moved = deck;
                    const Card c = moved[off + i];
                    if (i < j) {
                        for (size_t k = i; k < j; ++k) moved[off + k] = moved[off + k + 1u];
                    } else {
                        for (size_t k = i; k > j; --k) moved[off + k] = moved[off + k - 1u];
                    }
                    moved[off + j] = c;
                    if (moved != deck) consider(moved, true);
                }
            }
        }
    }
    if (!better_by_tricks(best.res, base.res)) return false;
    if (used_nudge) ++out.nudge_steps; else ++out.swap_steps;
    return true;
}

inline BoostOutcome boost_single_peak(const GameState64& raw_state, const BoostConfig& cfg) {
    BoostOutcome out{};
    const GameState64 canon = canonicalize_starter_p1(raw_state);
    if (canon.len[0] != kHandSize || canon.len[1] != kHandSize) return out;
    // Mandatory Termination Inheritance check before any Prev expansion.
    const GameResult r0 = eval_finite(canon, out);
    if (r0.status != GameStatus::FINITE) return out;

    out.valid_finite = true;
    out.initial      = PeakEntry{canon, r0};
    out.best_tricks  = out.initial;
    out.best_turns   = out.initial;

    std::vector<PeakEntry> near_peaks;
    for (uint32_t round = 0u; round < cfg.max_rounds; ++round) {
        out.rounds_used = round + 1u;
        bool progress = false;
        while (local_ascent_step(out.best_tricks, cfg, near_peaks, out)) {
            progress = true;
        }
        if (prev_with_forward_slack(out.best_tricks, cfg, out)) {
            progress = true;
            continue;
        }
        if (cfg.near_peak_probes > 0u && !near_peaks.empty()) {
            std::sort(near_peaks.begin(), near_peaks.end(), [](const PeakEntry& a, const PeakEntry& b) {
                return better_by_tricks(a.res, b.res);
            });
            BoostConfig probe_cfg = cfg;
            probe_cfg.beam_width     = std::min<uint32_t>(cfg.beam_width, 1024u);
            probe_cfg.forward_window = std::min<uint32_t>(cfg.forward_window, 8u);
            probe_cfg.max_visited    = std::min<size_t>(cfg.max_visited, 65536u);
            std::unordered_set<State91, State91Hash> seen;
            uint32_t tried = 0u;
            for (const PeakEntry& np : near_peaks) {
                if (tried >= cfg.near_peak_probes) break;
                if (!seen.insert(pack91(np.state)).second) continue;
                ++tried;
                if (prev_with_forward_slack(np, probe_cfg, out)) {
                    progress = true;
                    break;
                }
            }
        }
        if (!progress) break;
    }
    return out;
}

} // namespace bmn::booster
