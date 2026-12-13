#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/pcore_affinity.hpp"
#include "bmn/prev_operator.hpp"
#include "bmn/types.hpp"
#include "bmn/watchdog.hpp"
#include "peak_booster.hpp"

namespace bmn::prev_build {

struct BuilderConfig {
    uint32_t beam_width     = 32768u;
    uint32_t max_depth      = 1400u;
    uint32_t pull_depth     = 1100u; // Ramp |len(P2) - 26| balance pull sharply from here
    uint32_t min_save       = 700u;
    uint32_t min_log_tricks = 950u;
    uint32_t seeds          = 16u;
    uint32_t pool_size      = 4096u; // Random rem=0 terminals pooled per batch
    uint32_t lookahead      = 2u;    // 1 = live children (d+2), 2 = grandchild sum (d+3)
    uint32_t lineage_period = 16u;   // Refresh diversity bucket every N depths
    uint32_t num_threads    = 0u;    // 0 = recommended physical P-cores (clamped 1..8)
    double   budget_sec     = 180.0;
    uint64_t rng_seed       = 202611010001ULL;
    size_t   out_max_peaks  = 1024u;
    bool     check_ram_guard = true;
};

struct BeamCand {
    State91  key{};
    int32_t  score   = 0;
    uint32_t lineage = 0u;
};

struct BuilderSeedBatch {
    std::string          label;
    uint32_t             base_tricks = 0u;
    std::vector<State91> roots;
};

struct RunStats {
    uint32_t max_depth_reached = 0u;
    uint32_t max_total_tricks  = 0u;
    uint64_t nodes_expanded    = 0ULL;
    uint64_t hits_26_seen      = 0ULL;
    bool     ram_aborted       = false;
};

inline uint64_t mix64(uint64_t x) {
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

inline std::array<Card, kDeckSize> standard_sorted_deck() {
    std::array<Card, kDeckSize> d{};
    size_t pos = 0u;
    for (uint32_t i = 0u; i < kCountBlank; ++i) d[pos++] = Card::BLANK;
    for (uint32_t i = 0u; i < kCountJ; ++i) { d[pos++] = Card::JACK; d[pos++] = Card::QUEEN; d[pos++] = Card::KING; d[pos++] = Card::ACE; }
    return d;
}

inline bool make_random_suffix_state(uint8_t len_p2, std::mt19937_64& rng, GameState64& out) {
    if (len_p2 > 46u) return false;
    const uint8_t len_p1 = static_cast<uint8_t>(kDeckSize - len_p2);
    auto deck = standard_sorted_deck();
    const size_t court_idx = kCountBlank + static_cast<size_t>(rng() % kTotalCourts);
    const Card ck = deck[court_idx];
    const uint8_t pk = card_penalty(ck);
    if (len_p1 < static_cast<uint8_t>(pk + 1u)) return false;

    std::vector<Card> pool;
    pool.reserve(kDeckSize - pk - 1u);
    uint8_t skipped_b = 0u;
    for (size_t i = 0u; i < kDeckSize; ++i) {
        if (i == court_idx) continue;
        if (deck[i] == Card::BLANK && skipped_b < pk) { ++skipped_b; continue; }
        pool.push_back(deck[i]);
    }
    std::shuffle(pool.begin(), pool.end(), rng);

    std::array<Card, kDeckSize> p1{}, p2{};
    const size_t prefix = static_cast<size_t>(len_p1 - pk - 1u);
    for (size_t i = 0u; i < prefix; ++i) p1[i] = pool[i];
    p1[prefix] = ck;
    for (uint8_t b = 0u; b < pk; ++b) p1[prefix + 1u + b] = Card::BLANK;
    for (uint8_t i = 0u; i < len_p2; ++i) p2[i] = pool[prefix + i];
    out = make_game_state_64(p1.data(), len_p1, p2.data(), len_p2, 0u);
    return state_has_prev(out);
}

// Extract verified 0-more-trick boundary state at the end of a finite 26/26 deal.
inline bool extract_terminal_zero(const GameState64& start, State91& out_key) {
    GameState64 cur = canonicalize_starter_p1(start);
    uint32_t turns = 0u, steps = 0u;
    uint8_t winner = 0xFFu;
    while (steps < T_max && cur.len[0] != 0u && cur.len[1] != 0u) {
        const GameState64 before = cur;
        if (!step_trick_64(cur, turns, winner)) { cur = before; break; }
        ++steps;
    }
    if (static_cast<uint32_t>(cur.len[0]) + static_cast<uint32_t>(cur.len[1]) != kDeckSize) return false;
    if (cur.len[0] == 0u) cur = canonicalize_starter_p1(cur);
    const GameResult chk = simulate_game_64(cur, T_fast, T_max);
    if (chk.status != GameStatus::FINITE || chk.tricks != 0u || !state_has_prev(cur)) return false;
    out_key = pack91(cur);
    return true;
}

inline int32_t count_live_children(const GameState64& s, GameState64* buf) {
    const size_t n = enumerate_prev_states(s, buf, kMaxPrevBranching, true);
    int32_t live = 0;
    for (size_t i = 0u; i < n; ++i) {
        if (buf[i].len[1] != kHandSize || state_has_prev(buf[i])) ++live;
    }
    return live;
}

inline int32_t score_candidate(const GameState64& pred, const State91& key, uint32_t total_tricks,
                               const BuilderConfig& cfg, uint64_t depth_salt,
                               int32_t& out_live_n1, bool& out_has_26_child) {
    GameState64 gc[kMaxPrevBranching], ggc[kMaxPrevBranching];
    const size_t n = enumerate_prev_states(pred, gc, kMaxPrevBranching, true);
    int32_t n1 = 0, n2 = 0;
    out_has_26_child = false;
    for (size_t i = 0u; i < n; ++i) {
        if (gc[i].len[0] == kHandSize && gc[i].len[1] == kHandSize) {
            out_has_26_child = true;
            if (!state_has_prev(gc[i])) continue;
        }
        ++n1;
        if (cfg.lookahead >= 2u && n2 < 48) n2 += count_live_children(gc[i], ggc);
    }
    out_live_n1 = n1;
    if (n1 == 0) return out_has_26_child ? ((total_tricks + 1u >= cfg.min_save) ? 500000 : 1) : -1000000;
    const int32_t p2 = static_cast<int32_t>(pred.len[1]);
    const int32_t dist = std::abs(p2 - static_cast<int32_t>(kHandSize));
    int32_t pull_w = 2;
    if (total_tricks >= cfg.pull_depth) {
        pull_w = 4 + static_cast<int32_t>(std::min<uint32_t>(total_tricks - cfg.pull_depth, 80u) / 4u);
    }
    const bool aligned = (p2 < static_cast<int32_t>(kHandSize) && pred.active == 0u) ||
                         (p2 > static_cast<int32_t>(kHandSize) && pred.active == 1u);
    const int32_t edge_pen = (total_tricks >= 12u && (p2 < 6 || p2 > 46)) ? 45 : 0;
    const int32_t jitter   = static_cast<int32_t>(mix64(key.lo ^ key.hi ^ depth_salt) & 31ULL);
    return std::min(n1, 10) * 28 + std::min(n2, 40) * 11 - dist * pull_w +
           (aligned ? (pull_w >= 8 ? 10 : 4) : 0) - edge_pen + jitter +
           (out_has_26_child && total_tricks + 1u >= cfg.min_save ? 500000 : 0);
}

template <typename HitCallback>
inline RunStats run_reverse_beam(const BuilderSeedBatch& batch,
                                 const BuilderConfig& cfg,
                                 const PCoreTopology& topo,
                                 uint32_t n_threads,
                                 Watchdog& wd,
                                 HitCallback&& on_depth_hits) {
    RunStats stats{};
    std::vector<BeamCand> layer;
    layer.reserve(batch.roots.size());
    for (uint32_t i = 0u; i < batch.roots.size(); ++i) {
        layer.push_back(BeamCand{batch.roots[i], 0, i});
    }
    std::vector<std::vector<BeamCand>> loc_next(n_threads);
    std::vector<std::vector<State91>>  loc_hits(n_threads);
    std::vector<BeamCand> merged;
    const uint32_t max_per_lin = std::max<uint32_t>(8u, cfg.beam_width / 256u);

    for (uint32_t d = 1u; d <= cfg.max_depth && !layer.empty(); ++d) {
        if (cfg.check_ram_guard && !wd.check_host_ram_usage().ok) { stats.ram_aborted = true; break; }
        const uint32_t total_t = batch.base_tricks + d;
        const bool refresh_lin = (cfg.lineage_period > 0u && ((d - 1u) % cfg.lineage_period) == 0u);
        const uint64_t salt    = mix64(cfg.rng_seed ^ (static_cast<uint64_t>(d) * 0x9E3779B97F4A7C15ULL));
        const size_t layer_n = layer.size();
        stats.nodes_expanded += layer_n;
        for (uint32_t t = 0u; t < n_threads; ++t) { loc_next[t].clear(); loc_hits[t].clear(); }

        std::atomic<size_t> cursor{0u};
        auto worker = [&](uint32_t tid) {
            pin_current_thread_to_pcore(topo, tid, n_threads);
            auto& out_n = loc_next[tid];
            auto& out_h = loc_hits[tid];
            GameState64 preds[kMaxPrevBranching];
            while (true) {
                const size_t beg = cursor.fetch_add(128u, std::memory_order_relaxed);
                if (beg >= layer_n) break;
                const size_t end = std::min(beg + 128u, layer_n);
                for (size_t idx = beg; idx < end; ++idx) {
                    const GameState64 st = unpack91(layer[idx].key, kDeckSize, kTotalCourts);
                    const uint32_t lin   = refresh_lin ? static_cast<uint32_t>(idx) : layer[idx].lineage;
                    const size_t np      = enumerate_prev_states(st, preds, kMaxPrevBranching, true);
                    for (size_t j = 0u; j < np; ++j) {
                        const GameState64& pr = preds[j];
                        if (pr.len[0] == kHandSize && pr.len[1] == kHandSize) {
                            out_h.push_back(pack91(canonicalize_starter_p1(pr)));
                            if (!state_has_prev(pr)) continue;
                        }
                        const State91 pk = pack91(pr);
                        int32_t live_n1 = 0;
                        bool has_26 = false;
                        const int32_t sc = score_candidate(pr, pk, total_t, cfg, salt, live_n1, has_26);
                        if (live_n1 > 0 || has_26) out_n.push_back(BeamCand{pk, sc, lin});
                    }
                }
            }
        };
        if (n_threads <= 1u || layer_n < 256u) {
            worker(0u);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(n_threads);
            for (uint32_t t = 0u; t < n_threads; ++t) pool.emplace_back(worker, t);
            for (auto& th : pool) th.join();
        }

        size_t sum_n = 0u, sum_h = 0u;
        for (uint32_t t = 0u; t < n_threads; ++t) { sum_n += loc_next[t].size(); sum_h += loc_hits[t].size(); }
        if (sum_h > 0u) {
            std::vector<State91> hits;
            hits.reserve(sum_h);
            for (uint32_t t = 0u; t < n_threads; ++t)
                hits.insert(hits.end(), loc_hits[t].begin(), loc_hits[t].end());
            std::sort(hits.begin(), hits.end(), [](const State91& a, const State91& b) {
                return (a.hi != b.hi) ? (a.hi < b.hi) : (a.lo < b.lo);
            });
            hits.erase(std::unique(hits.begin(), hits.end()), hits.end());
            stats.hits_26_seen += hits.size();
            stats.max_depth_reached = d;
            stats.max_total_tricks  = total_t;
            on_depth_hits(total_t, hits);
        }
        if (sum_n == 0u) break;
        stats.max_depth_reached = d;
        stats.max_total_tricks  = total_t;

        merged.clear();
        merged.reserve(sum_n);
        for (uint32_t t = 0u; t < n_threads; ++t) merged.insert(merged.end(), loc_next[t].begin(), loc_next[t].end());
        std::sort(merged.begin(), merged.end(), [](const BeamCand& a, const BeamCand& b) {
            if (a.key.hi != b.key.hi) return a.key.hi < b.key.hi;
            return (a.key.lo != b.key.lo) ? (a.key.lo < b.key.lo) : (a.score > b.score);
        });
        merged.erase(std::unique(merged.begin(), merged.end(),
                                 [](const BeamCand& a, const BeamCand& b) { return a.key == b.key; }),
                     merged.end());
        std::sort(merged.begin(), merged.end(),
                  [](const BeamCand& a, const BeamCand& b) { return a.score > b.score; });
        layer.clear();
        layer.reserve(std::min<size_t>(merged.size(), cfg.beam_width));
        std::unordered_map<uint32_t, uint32_t> lin_cnt;
        lin_cnt.reserve(1024u);
        for (const BeamCand& bc : merged) {
            if (++lin_cnt[bc.lineage] <= max_per_lin) {
                layer.push_back(bc);
                if (layer.size() >= cfg.beam_width) break;
            }
        }
        if (layer.size() < cfg.beam_width && layer.size() < merged.size()) {
            lin_cnt.clear();
            for (const BeamCand& bc : merged) {
                if (++lin_cnt[bc.lineage] > max_per_lin && layer.size() < cfg.beam_width) {
                    layer.push_back(bc);
                }
            }
        }
    }
    return stats;
}

} // namespace bmn::prev_build
