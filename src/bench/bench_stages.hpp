#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "bench_kernel.hpp"
#include "bench_types.hpp"
#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/ref_sim.hpp"
#include "bmn/spine_harvester.hpp"

namespace bmn::bench {

using BenchClock = std::chrono::steady_clock;
inline constexpr size_t   kHitQueueCap   = 262144u;
inline constexpr const char* kNesslerP1  = "---AJ--Q---------QAKQJJ-QK";
inline constexpr const char* kNesslerP2  = "-----A----KJ-K--------A---";
inline constexpr const char* kCasellaP1  = "---K---Q-KQAJ-----AAJ--J--";
inline constexpr const char* kCasellaP2  = "----------Q----KQ-J-----KA";

struct SplitMix64 {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
};

inline GameState64 random_deal_26(SplitMix64& rng) {
    std::array<Card, kDeckSize> d{};
    size_t p = 0u;
    for (uint32_t i = 0u; i < kCountBlank; ++i) d[p++] = Card::BLANK;
    for (uint32_t i = 0u; i < kCountJ; ++i) {
        d[p++] = Card::JACK; d[p++] = Card::QUEEN; d[p++] = Card::KING; d[p++] = Card::ACE;
    }
    for (size_t i = kDeckSize - 1u; i > 0u; --i) {
        std::swap(d[i], d[static_cast<size_t>(rng.next() % (i + 1u))]);
    }
    return make_game_state_64(d.data(), kHandSize, d.data() + kHandSize, kHandSize, 0u);
}

inline void pack_26(const GameState64& s, uint64_t& mask, uint32_t& vals) {
    mask = s.mask[0] | (s.mask[1] << kHandSize);
    vals = static_cast<uint32_t>(s.vals[0] | (s.vals[1] << s.valBits[0]));
}

inline GameState64 unpack_26(uint64_t mask, uint32_t vals) {
    GameState64 s{};
    s.mask[0]    = mask & ((1ULL << kHandSize) - 1ULL);
    s.mask[1]    = mask >> kHandSize;
    s.valBits[0] = static_cast<uint8_t>(popcount64(s.mask[0]) * 2u);
    s.valBits[1] = static_cast<uint8_t>(32u - s.valBits[0]);
    const uint64_t v64 = vals;
    s.vals[0] = v64 & ((1ULL << s.valBits[0]) - 1ULL);
    s.vals[1] = v64 >> s.valBits[0];
    s.len[0]  = kHandSize;
    s.len[1]  = kHandSize;
    return s;
}

inline void format_deal_strings(const GameState64& s, std::string& p1_out, std::string& p2_out) {
    std::vector<Card> c1(s.len[0]), c2(s.len[1]);
    decode_pile_64(Pile64{s.mask[0], s.vals[0], s.len[0], s.valBits[0]}, c1.data());
    decode_pile_64(Pile64{s.mask[1], s.vals[1], s.len[1], s.valBits[1]}, c2.data());
    p1_out = cards_to_string(c1);
    p2_out = cards_to_string(c2);
}

inline bool upload_fresh_seeds(BenchGpuCtx& ctx, uint64_t base_seed, std::string& err) {
    const uint32_t n = ctx.persistent_threads;
    std::vector<uint64_t> masks(n), rngs(n);
    std::vector<uint32_t> vals(n);
    SplitMix64 rng{base_seed};
    for (uint32_t i = 0u; i < n; ++i) {
        pack_26(random_deal_26(rng), masks[i], vals[i]);
        const uint64_t r = rng.next();
        rngs[i] = (r != 0ULL) ? r : 0x9E3779B97F4A7C15ULL;
    }
    return bench_gpu_upload_seeds(ctx, masks.data(), vals.data(), rngs.data(), err);
}

inline uint64_t next_safe_slice(uint64_t cur, float elapsed_ms) {
    return (elapsed_ms > 900.0f) ? std::max<uint64_t>(4000000ULL, cur / 2ULL)
                                 : adapt_bench_slice_evals(cur, elapsed_ms, 500.0f);
}

inline SelfTestResult run_stage1_selftest() {
    SelfTestResult r{};
    r.ran = true;
    constexpr uint32_t kRand = 1000u;
    std::vector<BenchVerifyCase> cases(2u + kRand);
    std::vector<GameState64> states(2u + kRand);
    std::vector<Card> np1, np2, cp1, cp2;
    parse_cards(kNesslerP1, np1); parse_cards(kNesslerP2, np2);
    parse_cards(kCasellaP1, cp1); parse_cards(kCasellaP2, cp2);
    states[0] = make_game_state_64(np1.data(), 26u, np2.data(), 26u, 0u);
    states[1] = make_game_state_64(cp1.data(), 26u, cp2.data(), 26u, 0u);
    SplitMix64 rng{0xB17E5AC720261210ULL};
    for (uint32_t i = 0u; i < kRand; ++i) states[2u + i] = random_deal_26(rng);
    for (size_t i = 0u; i < states.size(); ++i) { pack_26(states[i], cases[i].mask, cases[i].vals); cases[i].pad = 0u; }
    std::vector<BenchVerifyOut> out(cases.size());
    if (!bench_gpu_verify_batch(cases.data(), out.data(), static_cast<uint32_t>(cases.size()), kBenchFastCutoff, r.note)) {
        return r;
    }
    const auto n_ref = simulate_game_ref(np1, np2, 0u, T_max, 0u);
    const auto c_cpu = simulate_game_64(states[1], T_fast, T_max);
    r.nessler_ok = (out[0].slow_flag == 0u && out[0].tricks == 1164u && out[0].turns == 8344u &&
                    n_ref.status == GameStatus::FINITE && n_ref.tricks == 1164u && n_ref.turns == 8344u);
    r.casella_ok = (out[1].slow_flag == 1u && c_cpu.status == GameStatus::INFINITE_CYCLE && c_cpu.cycle_period == 62u);
    r.random_checked = kRand;
    for (uint32_t i = 0u; i < kRand; ++i) {
        const auto ref = simulate_game_64(states[2u + i], kBenchFastCutoff, kBenchFastCutoff);
        const uint32_t exp_slow = (ref.status == GameStatus::TRUNCATED_TMAX) ? 1u : 0u;
        const auto& got = out[2u + i];
        if (got.slow_flag != exp_slow || (exp_slow == 0u && (got.tricks != ref.tricks || got.turns != ref.turns))) {
            ++r.mismatches;
        }
    }
    r.passed = r.nessler_ok && r.casella_ok && (r.mismatches == 0u);
    return r;
}

inline GpuSoakResult run_stage2_raw(BenchGpuCtx& ctx, const NvmlDyn& nvml,
                                    bool is_desktop, double budget_sec, uint64_t& target_evals,
                                    uint32_t quantum = kBenchQuantum) {
    GpuSoakResult r{};
    r.ran = true;
    r.quantum = sanitize_quantum(quantum);
    if (!check_thermal_and_ac(nvml, r.nvml, is_desktop, true, r.soft_throttles, r.note)) {
        r.hard_abort = true; return r;
    }
    BenchSliceResult sl{};
    if (!bench_gpu_run_slice(ctx, target_evals, 99999u, kBenchFastCutoff, false, sl, r.note, false, r.quantum)) {
        r.hard_abort = true; return r;
    }
    target_evals = next_safe_slice(target_evals, sl.elapsed_ms);
    const auto t0 = BenchClock::now();
    uint32_t cur_slot = 0u, submitted = 0u;
    bool in_flight = false;
    auto collect_one = [&](uint32_t slot) -> bool {
        if (!bench_gpu_collect_slice(ctx, slot, sl, r.note)) { r.hard_abort = true; return false; }
        r.evals_done += sl.evals_done; ++r.slices;
        if (sl.stats_collected) accumulate_slice_stats(r.stats, sl.stats);
        r.max_slice_ms = std::max(r.max_slice_ms, sl.elapsed_ms);
        target_evals = next_safe_slice(target_evals, sl.elapsed_ms);
        return true;
    };
    while (true) {
        const bool want_more = (std::chrono::duration<double>(BenchClock::now() - t0).count() < budget_sec);
        if (!want_more) { if (in_flight) collect_one(cur_slot); break; }
        const uint32_t prev_soft = r.soft_throttles;
        if (!check_thermal_and_ac(nvml, r.nvml, is_desktop, false, r.soft_throttles, r.note)) {
            r.hard_abort = true; break;
        }
        if (r.soft_throttles > prev_soft && in_flight) {
            if (!collect_one(cur_slot)) break;
            in_flight = false; Sleep(150);
            if (std::chrono::duration<double>(BenchClock::now() - t0).count() >= budget_sec) break;
        }
        const uint32_t sub_slot = in_flight ? (cur_slot ^ 1u) : cur_slot;
        const bool sample_stats = ((submitted++ & 127u) == 0u);
        if (!bench_gpu_submit_slice(ctx, sub_slot, target_evals, 99999u, kBenchFastCutoff, false, r.note, sample_stats, r.quantum)) {
            r.hard_abort = true; break;
        }
        if (in_flight) { if (!collect_one(cur_slot)) break; cur_slot = sub_slot; }
        else           { in_flight = true; }
    }
    if (r.hard_abort) { std::string derr; bench_gpu_drain(ctx, derr); }
    r.wall_sec = std::chrono::duration<double>(BenchClock::now() - t0).count();
    r.raw_mps  = (r.wall_sec > 0.0) ? ((r.evals_done / 1.0e6) / r.wall_sec) : 0.0;
    return r;
}

inline CpuModeResult bench_cpu_mode(const std::vector<std::pair<GameState64, uint32_t>>& deals,
                                    uint32_t n_thr, const std::vector<uint32_t>& pin_ids) {
    CpuModeResult m{};
    m.ran = true;
    m.threads = std::max(1u, n_thr);
    uint64_t tot_nodes = 0ULL;
    const auto t0 = BenchClock::now();
    while (m.reps == 0u || (m.reps < 64u && std::chrono::duration<double>(BenchClock::now() - t0).count() < 1.5)) {
        std::atomic<size_t> cursor{0u};
        struct Local { uint64_t dt = 0ULL, nodes = 0ULL; uint32_t mt = 0u, mtr = 0u, mism = 0u; };
        std::vector<Local> loc(m.threads);
        std::vector<std::thread> pool;
        for (uint32_t t = 0u; t < m.threads; ++t) {
            pool.emplace_back([&, t]() {
                if (t < pin_ids.size()) pin_bench_thread(pin_ids[t]);
                SpineWorkspace ws;
                ws.reserve_default();
                auto& l = loc[t];
                while (true) {
                    const size_t b = cursor.fetch_add(64u, std::memory_order_relaxed);
                    if (b >= deals.size()) break;
                    const size_t e = std::min(b + 64u, deals.size());
                    for (size_t i = b; i < e; ++i) {
                        const auto hr = harvest_spine_s8(deals[i].first, deals[i].second, ws);
                        if (!hr.valid_finite || hr.invariant_mismatches != 0u) { ++l.mism; continue; }
                        l.dt += (hr.best_tricks_res.tricks - deals[i].second);
                        l.nodes += hr.nodes_expanded;
                        l.mt = std::max(l.mt, hr.best_tricks_res.tricks);
                        l.mtr = std::max(l.mtr, hr.best_turns_res.turns);
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        uint64_t pass_dt = 0ULL, pass_nodes = 0ULL;
        for (const auto& l : loc) {
            pass_dt += l.dt; pass_nodes += l.nodes; m.mismatches += l.mism;
            m.max_t = std::max(m.max_t, l.mt); m.max_turns = std::max(m.max_turns, l.mtr);
        }
        if (m.reps == 0u && !deals.empty()) {
            m.mean_dt = static_cast<double>(pass_dt) / deals.size();
            m.mean_nodes = static_cast<double>(pass_nodes) / deals.size();
        }
        tot_nodes += pass_nodes;
        ++m.reps;
    }
    m.wall_sec = std::chrono::duration<double>(BenchClock::now() - t0).count();
    m.deals_total = static_cast<uint32_t>(deals.size()) * m.reps;
    m.deals_per_s = (m.wall_sec > 0.0) ? (m.deals_total / m.wall_sec) : 0.0;
    m.m_nodes_s = (m.wall_sec > 0.0) ? ((tot_nodes / 1.0e6) / m.wall_sec) : 0.0;
    return m;
}

inline CpuBenchResult run_stage3_cpu(const CpuTopology& topo, uint32_t target_deals) {
    CpuBenchResult r{};
    r.ran = true;
    const uint32_t gen_t = std::max(1u, topo.phys_p_count);
    std::vector<std::vector<std::pair<GameState64, uint32_t>>> buckets(gen_t);
    std::atomic<uint32_t> found{0u};
    std::atomic<uint64_t> sampled{0ULL};
    const auto tg0 = BenchClock::now();
    {
        std::vector<std::thread> pool;
        for (uint32_t t = 0u; t < gen_t; ++t) {
            pool.emplace_back([&, t]() {
                if (t < topo.phys_p_ids.size()) pin_bench_thread(topo.phys_p_ids[t]);
                SplitMix64 rng{0xC0FFEE1320261210ULL ^ ((t + 1ULL) * 0x9E3779B97F4A7C15ULL)};
                uint64_t loc = 0ULL;
                while (!bench_stop_flag().load(std::memory_order_relaxed) &&
                       found.load(std::memory_order_relaxed) < target_deals) {
                    const auto st = random_deal_26(rng);
                    ++loc;
                    const auto gr = simulate_game_64(st, T_fast, T_max);
                    if (gr.status == GameStatus::FINITE && gr.tricks >= 220u &&
                        found.fetch_add(1u, std::memory_order_relaxed) < target_deals) {
                        buckets[t].push_back({st, gr.tricks});
                    }
                }
                sampled.fetch_add(loc, std::memory_order_relaxed);
            });
        }
        for (auto& th : pool) th.join();
    }
    std::vector<std::pair<GameState64, uint32_t>> deals;
    deals.reserve(target_deals);
    for (const auto& b : buckets) for (const auto& it : b) if (deals.size() < target_deals) deals.push_back(it);
    r.gen_sec = std::chrono::duration<double>(BenchClock::now() - tg0).count();
    r.seed_deals = static_cast<uint32_t>(deals.size());
    r.random_sampled = sampled.load();
    r.phys = bench_cpu_mode(deals, topo.phys_p_count, topo.phys_p_ids);
    r.rec_threads = r.phys.threads;
    r.rec_deals_s = r.phys.deals_per_s;
    if (topo.all_p_count > topo.phys_p_count) {
        r.smt = bench_cpu_mode(deals, topo.all_p_count, topo.all_p_ids);
        r.smt_ratio = (r.phys.deals_per_s > 0.0) ? (r.smt.deals_per_s / r.phys.deals_per_s) : 1.0;
        if (r.smt.deals_per_s > r.phys.deals_per_s * 1.03) {
            r.use_smt = true; r.rec_threads = r.smt.threads; r.rec_deals_s = r.smt.deals_per_s;
        }
    }
    return r;
}

} // namespace bmn::bench
