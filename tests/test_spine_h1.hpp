#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <utility>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/pcore_affinity.hpp"
#include "bmn/spine_harvester.hpp"
#include "prev_builder.hpp"

namespace bmn_test {

struct SplitMix64 {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
};

inline bmn::GameState64 random_deal_26(SplitMix64& rng) {
    auto deck = bmn::prev_build::standard_sorted_deck();
    for (size_t i = bmn::kDeckSize - 1u; i > 0u; --i) {
        const size_t j = static_cast<size_t>(rng.next() % (i + 1u));
        std::swap(deck[i], deck[j]);
    }
    return bmn::make_game_state_64(deck.data(), bmn::kHandSize,
                                   deck.data() + bmn::kHandSize, bmn::kHandSize, 0u);
}

struct H1BenchSummary {
    uint32_t deals       = 0u;
    uint32_t bad_deals   = 0u;
    uint32_t truncated   = 0u;
    uint32_t max_dt      = 0u;
    uint32_t max_t       = 0u;
    uint32_t max_turns   = 0u;
    double   mean_in     = 0.0;
    double   mean_out    = 0.0;
    double   mean_dt     = 0.0;
    double   p_ge100     = 0.0;
    double   p_ge200     = 0.0;
    double   mean_nodes  = 0.0;
    double   deals_per_s = 0.0;
    double   m_nodes_s   = 0.0;
};

inline H1BenchSummary run_h1_benchmark(uint32_t target_deals) {
    const auto topo = bmn::detect_pcore_topology();
    const uint32_t n_threads = std::min<uint32_t>(6u, std::max<uint32_t>(1u, topo.recommended_threads()));

    // Phase A: Generate `target_deals` independent random finite 26/26 deals with T >= 220.
    std::vector<std::vector<std::pair<bmn::GameState64, uint32_t>>> buckets(n_threads);
    const auto t_gen0 = std::chrono::steady_clock::now();
    std::atomic<uint32_t> found{0u};
    std::atomic<uint64_t> total_sampled{0ULL};
    {
        std::vector<std::thread> pool;
        for (uint32_t tid = 0u; tid < n_threads; ++tid) {
            pool.emplace_back([&, tid]() {
                bmn::pin_current_thread_to_pcore(topo, tid, n_threads);
                SplitMix64 rng{0x20261210ULL ^ (static_cast<uint64_t>(tid + 1u) * 0x9E3779B97F4A7C15ULL)};
                auto& out = buckets[tid];
                uint64_t local_samples = 0ULL;
                while (found.load(std::memory_order_relaxed) < target_deals) {
                    const bmn::GameState64 st = random_deal_26(rng);
                    ++local_samples;
                    const bmn::GameResult r = bmn::simulate_game_64(st, bmn::T_fast, bmn::T_max);
                    if (r.status == bmn::GameStatus::FINITE && r.tricks >= 220u) {
                        if (found.fetch_add(1u, std::memory_order_relaxed) < target_deals) {
                            out.push_back({st, r.tricks});
                        }
                    }
                }
                total_sampled.fetch_add(local_samples, std::memory_order_relaxed);
            });
        }
        for (auto& th : pool) th.join();
    }
    std::vector<std::pair<bmn::GameState64, uint32_t>> deals;
    deals.reserve(target_deals);
    for (const auto& b : buckets) {
        for (const auto& item : b) {
            if (deals.size() < target_deals) deals.push_back(item);
        }
    }
    const double gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();

    // Phase B: Harvest all `target_deals` spines across 6 pinned physical P-cores.
    std::atomic<size_t> cursor{0u};
    struct ThreadStats {
        uint64_t sum_in = 0ULL, sum_out = 0ULL, sum_dt = 0ULL, sum_nodes = 0ULL;
        uint32_t ge100 = 0u, ge200 = 0u, max_dt = 0u, max_t = 0u, max_turns = 0u;
        uint32_t trunc = 0u, bad = 0u;
    };
    std::vector<ThreadStats> tstats(n_threads);
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> pool;
        for (uint32_t tid = 0u; tid < n_threads; ++tid) {
            pool.emplace_back([&, tid]() {
                bmn::pin_current_thread_to_pcore(topo, tid, n_threads);
                bmn::SpineWorkspace ws;
                ws.reserve_default();
                bmn::SpineHarvestOptions opts{};
                auto& st = tstats[tid];
                while (true) {
                    const size_t beg = cursor.fetch_add(64u, std::memory_order_relaxed);
                    if (beg >= deals.size()) break;
                    const size_t end = std::min(beg + 64u, deals.size());
                    for (size_t i = beg; i < end; ++i) {
                        const auto r = bmn::harvest_spine_s8(deals[i].first, deals[i].second, ws, opts);
                        if (!r.valid_finite || r.invariant_mismatches != 0u ||
                            r.best_tricks_res.tricks < deals[i].second) {
                            ++st.bad;
                            continue;
                        }
                        const uint32_t dt = r.best_tricks_res.tricks - deals[i].second;
                        st.sum_in += deals[i].second;
                        st.sum_out += r.best_tricks_res.tricks;
                        st.sum_dt += dt;
                        st.sum_nodes += r.nodes_expanded;
                        if (dt >= 100u) ++st.ge100;
                        if (dt >= 200u) ++st.ge200;
                        if (dt > st.max_dt) st.max_dt = dt;
                        if (r.best_tricks_res.tricks > st.max_t) st.max_t = r.best_tricks_res.tricks;
                        if (r.best_turns_res.turns > st.max_turns) st.max_turns = r.best_turns_res.turns;
                        if (r.truncated) ++st.trunc;
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    ThreadStats tot{};
    for (const auto& s : tstats) {
        tot.sum_in += s.sum_in; tot.sum_out += s.sum_out;
        tot.sum_dt += s.sum_dt; tot.sum_nodes += s.sum_nodes;
        tot.ge100 += s.ge100; tot.ge200 += s.ge200;
        tot.max_dt = std::max(tot.max_dt, s.max_dt);
        tot.max_t = std::max(tot.max_t, s.max_t);
        tot.max_turns = std::max(tot.max_turns, s.max_turns);
        tot.trunc += s.trunc; tot.bad += s.bad;
    }

    const double n = static_cast<double>(deals.size());
    H1BenchSummary sum{};
    sum.deals       = static_cast<uint32_t>(deals.size());
    sum.bad_deals   = tot.bad;
    sum.truncated   = tot.trunc;
    sum.max_dt      = tot.max_dt;
    sum.max_t       = tot.max_t;
    sum.max_turns   = tot.max_turns;
    sum.mean_in     = static_cast<double>(tot.sum_in) / n;
    sum.mean_out    = static_cast<double>(tot.sum_out) / n;
    sum.mean_dt     = static_cast<double>(tot.sum_dt) / n;
    sum.p_ge100     = static_cast<double>(tot.ge100) / n;
    sum.p_ge200     = static_cast<double>(tot.ge200) / n;
    sum.mean_nodes  = static_cast<double>(tot.sum_nodes) / n;
    sum.deals_per_s = n / std::max(wall_s, 1e-9);
    sum.m_nodes_s   = (static_cast<double>(tot.sum_nodes) / 1e6) / std::max(wall_s, 1e-9);

    std::printf("[H1] N=%u pcores=%u (gen %.2fs, %llu samples) | mean_in=%.2f mean_out=%.2f "
                "mean_dT=%.2f P(dT>=100)=%.4f P(dT>=200)=%.4f max_dT=%u max_T=%u max_turns=%u | "
                "mean_nodes=%.1f trunc=%u | %.1f deals/s, %.2fM nodes/s (wall=%.3fs)\n",
                sum.deals, n_threads, gen_s, static_cast<unsigned long long>(total_sampled.load()),
                sum.mean_in, sum.mean_out, sum.mean_dt, sum.p_ge100, sum.p_ge200,
                sum.max_dt, sum.max_t, sum.max_turns, sum.mean_nodes, sum.truncated,
                sum.deals_per_s, sum.m_nodes_s, wall_s);
    return sum;
}

} // namespace bmn_test
