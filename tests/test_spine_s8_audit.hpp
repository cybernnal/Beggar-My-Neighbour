#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <unordered_set>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/pcore_affinity.hpp"
#include "bmn/prev_operator.hpp"
#include "bmn/spine_harvester.hpp"

namespace bmn_test {

struct AuditState91Hash {
    size_t operator()(const bmn::State91& k) const {
        return static_cast<size_t>(
            bmn::prev_build::mix64(k.lo ^ (static_cast<uint64_t>(k.hi) << 32u)));
    }
};

struct AuditLeaf {
    uint64_t lo;
    uint32_t hi;
    uint32_t expected_t;
};

struct S8AuditSummary {
    uint32_t deals          = 0u;
    uint32_t n_threads      = 0u;
    uint32_t bad_seeds      = 0u;
    uint32_t truncated      = 0u;
    uint64_t total_nodes    = 0ULL;
    uint64_t total_hits26   = 0ULL;
    uint64_t unique_26      = 0ULL;
    uint64_t leaves_checked = 0ULL;
    uint64_t leaves_passed  = 0ULL;
    uint64_t mismatches     = 0ULL;
};

inline uint32_t sorted_quantile(const std::vector<uint32_t>& v, double q) {
    if (v.empty()) return 0u;
    const size_t idx = std::min<size_t>(
        v.size() - 1u, static_cast<size_t>(q * static_cast<double>(v.size() - 1u) + 0.5));
    return v[idx];
}

// Statistical S_8 (S_16 at >= 400) audit over `target_deals` random finite 26/26 deals (T >= 260).
// Measures exact hits26/dT distributions, global cross-seed canonical 26/26 dedup, pinned timing,
// and performs 100% forward verification of every emitted 26/26 leaf via simulate_game_64.
inline S8AuditSummary run_s8_statistical_audit(uint32_t target_deals, uint32_t n_threads = 0u) {
    const auto topo = bmn::detect_pcore_topology();
    const uint32_t phys_p =
        std::max<uint32_t>(1u, static_cast<uint32_t>(topo.physical_pcore_ids.size()));
    if (n_threads == 0u) {
        n_threads = std::min<uint32_t>(phys_p, 6u);
    } else {
        const uint32_t max_t = std::max<uint32_t>(1u, topo.total_logical);
        n_threads = std::max<uint32_t>(1u, std::min<uint32_t>(n_threads, max_t));
    }

    uint64_t total_sampled = 0ULL;
    double gen_s = 0.0;
    const auto deals = generate_qualifying_deals(
        target_deals, 260u, n_threads, topo, 0x20261213ULL, total_sampled, gen_s);

    const size_t N = deals.size();
    std::vector<uint32_t> hits_per_seed(N, 0u);
    std::vector<uint32_t> dt_per_seed(N, 0u);
    std::vector<std::vector<AuditLeaf>> thread_leaves(n_threads);
    struct TAcc {
        uint64_t nodes = 0ULL, hits = 0ULL, sum_dt = 0ULL;
        uint32_t zero_dt = 0u, trunc = 0u, bad = 0u, s16 = 0u;
    };
    std::vector<TAcc> tacc(n_threads);
    std::atomic<size_t> cursor{0u};

    const auto t_harv0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> pool;
        for (uint32_t tid = 0u; tid < n_threads; ++tid) {
            pool.emplace_back([&, tid]() {
                bmn::pin_current_thread_to_pcore(topo, tid, n_threads);
                bmn::SpineWorkspace ws;
                ws.reserve_default();
                bmn::SpineHarvestOptions opts{};
                auto& leaves = thread_leaves[tid];
                leaves.reserve((N / n_threads + 128u) * 72u);
                auto& acc = tacc[tid];
                while (true) {
                    const size_t beg = cursor.fetch_add(64u, std::memory_order_relaxed);
                    if (beg >= N) break;
                    const size_t end = std::min(beg + 64u, N);
                    for (size_t i = beg; i < end; ++i) {
                        const uint32_t t_in = deals[i].second;
                        const uint32_t entry = std::min(
                            (t_in >= opts.s2_threshold) ? opts.entry_s2 : opts.entry_s1, t_in);
                        if (t_in >= opts.s2_threshold && entry == opts.entry_s2) ++acc.s16;

                        bmn::GameState64 cur = bmn::canonicalize_starter_p1(deals[i].first);
                        uint32_t dummy_turns = 0u;
                        uint8_t dummy_win = 0xFFu;
                        bool adv_ok = true;
                        for (uint32_t s = 0u; s < entry; ++s) {
                            if (cur.len[0] == 0u || cur.len[1] == 0u ||
                                !bmn::step_trick_64(cur, dummy_turns, dummy_win)) {
                                adv_ok = false;
                                break;
                            }
                        }
                        if (!adv_ok) {
                            ++acc.bad;
                            continue;
                        }

                        const uint32_t rem_tricks = t_in - entry;
                        const uint32_t max_d = opts.max_extra_depth + entry;
                        ws.layer_a.clear();
                        ws.layer_b.clear();
                        ws.layer_a.push_back(cur);
                        uint32_t nodes = 0u, hits = 0u, max_hit_t = t_in;
                        bool trunc = false;
                        for (uint32_t d = 1u; d <= max_d && !ws.layer_a.empty(); ++d) {
                            if (nodes >= opts.max_nodes) {
                                trunc = true;
                                break;
                            }
                            const size_t to_exp = std::min(
                                ws.layer_a.size(), static_cast<size_t>(opts.max_nodes - nodes));
                            if (to_exp < ws.layer_a.size()) trunc = true;
                            ws.layer_b.clear();
                            ws.depth_hits.clear();
                            for (size_t k = 0u; k < to_exp; ++k) {
                                bmn::expand_prev_fast(ws.layer_a[k], ws.layer_b, ws.depth_hits);
                            }
                            nodes += static_cast<uint32_t>(to_exp);
                            const uint32_t total_t = rem_tricks + d;
                            if (!ws.depth_hits.empty()) {
                                hits += static_cast<uint32_t>(ws.depth_hits.size());
                                if (total_t > max_hit_t) max_hit_t = total_t;
                                for (const bmn::GameState64& h : ws.depth_hits) {
                                    const bmn::State91 key = bmn::pack91(h);
                                    leaves.push_back(AuditLeaf{key.lo, key.hi, total_t});
                                }
                            }
                            if (trunc) break;
                            ws.layer_a.swap(ws.layer_b);
                        }
                        const uint32_t dt = max_hit_t - t_in;
                        hits_per_seed[i] = hits;
                        dt_per_seed[i]   = dt;
                        acc.nodes  += nodes;
                        acc.hits   += hits;
                        acc.sum_dt += dt;
                        if (dt == 0u) ++acc.zero_dt;
                        if (trunc) ++acc.trunc;
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    const double harv_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_harv0).count();

    // Exhaustive 100%-leaf forward verification across pinned P-cores.
    const auto t_ver0 = std::chrono::steady_clock::now();
    std::vector<uint64_t> t_chk(n_threads, 0ULL), t_pass(n_threads, 0ULL), t_mism(n_threads, 0ULL);
    {
        std::vector<std::thread> pool;
        for (uint32_t tid = 0u; tid < n_threads; ++tid) {
            pool.emplace_back([&, tid]() {
                bmn::pin_current_thread_to_pcore(topo, tid, n_threads);
                uint64_t chk = 0ULL, ok = 0ULL, mism = 0ULL;
                for (const AuditLeaf& lf : thread_leaves[tid]) {
                    ++chk;
                    const bmn::GameState64 st =
                        bmn::unpack91(bmn::State91{lf.lo, lf.hi}, bmn::kDeckSize, bmn::kTotalCourts);
                    const bmn::GameResult r = bmn::simulate_game_64(st, bmn::T_fast, bmn::T_max);
                    if (st.len[0] == bmn::kHandSize && st.len[1] == bmn::kHandSize &&
                        st.active == 0u && r.status == bmn::GameStatus::FINITE &&
                        r.tricks == lf.expected_t) {
                        ++ok;
                    } else {
                        ++mism;
                    }
                }
                t_chk[tid] = chk;
                t_pass[tid] = ok;
                t_mism[tid] = mism;
            });
        }
        for (auto& th : pool) th.join();
    }
    const double ver_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ver0).count();

    TAcc tot{};
    S8AuditSummary sum{};
    sum.deals = static_cast<uint32_t>(N);
    sum.n_threads = n_threads;
    for (uint32_t tid = 0u; tid < n_threads; ++tid) {
        tot.nodes += tacc[tid].nodes;
        tot.hits += tacc[tid].hits;
        tot.sum_dt += tacc[tid].sum_dt;
        tot.zero_dt += tacc[tid].zero_dt;
        tot.trunc += tacc[tid].trunc;
        tot.bad += tacc[tid].bad;
        tot.s16 += tacc[tid].s16;
        sum.leaves_checked += t_chk[tid];
        sum.leaves_passed += t_pass[tid];
        sum.mismatches += t_mism[tid];
    }
    sum.bad_seeds = tot.bad;
    sum.truncated = tot.trunc;
    sum.total_nodes = tot.nodes;
    sum.total_hits26 = tot.hits;

    const auto t_ded0 = std::chrono::steady_clock::now();
    std::unordered_set<bmn::State91, AuditState91Hash> unique_set;
    unique_set.reserve(static_cast<size_t>(tot.hits));
    for (const auto& lv : thread_leaves) {
        for (const AuditLeaf& lf : lv) {
            unique_set.insert(bmn::State91{lf.lo, lf.hi});
        }
    }
    sum.unique_26 = static_cast<uint64_t>(unique_set.size());
    const double ded_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ded0).count();

    std::sort(hits_per_seed.begin(), hits_per_seed.end());
    std::sort(dt_per_seed.begin(), dt_per_seed.end());
    const double dn = std::max(1.0, static_cast<double>(N));
    const double wall_us = (harv_s * 1e6) / dn;
    const double core_us = wall_us * static_cast<double>(n_threads);
    const double uniq_pct = (tot.hits > 0ULL)
                                ? (100.0 * static_cast<double>(sum.unique_26) / static_cast<double>(tot.hits))
                                : 100.0;
    const double dup_pct = 100.0 - uniq_pct;

    std::printf("[S8-AUDIT] N=%u (T>=260, s16=%u, pcores=%u, gen=%.2fs from %llu samples) trunc=%u bad=%u\n",
                sum.deals, tot.s16, n_threads, gen_s, static_cast<unsigned long long>(total_sampled),
                tot.trunc, tot.bad);
    std::printf("[S8-AUDIT] nodes=%llu (%.2f/seed) | hits26=%llu (%.2f/seed) | "
                "unique26=%llu (unique=%.4f%%, dup=%.4f%%, dedup=%.2fs)\n",
                static_cast<unsigned long long>(tot.nodes), static_cast<double>(tot.nodes) / dn,
                static_cast<unsigned long long>(tot.hits), static_cast<double>(tot.hits) / dn,
                static_cast<unsigned long long>(sum.unique_26), uniq_pct, dup_pct, ded_s);
    std::printf("[S8-AUDIT] zero_gain=%u (%.2f%%) | mean_dT=%.3f\n",
                tot.zero_dt, 100.0 * static_cast<double>(tot.zero_dt) / dn,
                static_cast<double>(tot.sum_dt) / dn);
    std::printf("[S8-AUDIT] hits26 quantiles: p0=%u p25=%u p50=%u p75=%u p90=%u p99=%u max=%u\n",
                sorted_quantile(hits_per_seed, 0.0), sorted_quantile(hits_per_seed, 0.25),
                sorted_quantile(hits_per_seed, 0.50), sorted_quantile(hits_per_seed, 0.75),
                sorted_quantile(hits_per_seed, 0.90), sorted_quantile(hits_per_seed, 0.99),
                hits_per_seed.empty() ? 0u : hits_per_seed.back());
    std::printf("[S8-AUDIT] dT quantiles:     p0=%u p25=%u p50=%u p75=%u p90=%u p99=%u max=%u\n",
                sorted_quantile(dt_per_seed, 0.0), sorted_quantile(dt_per_seed, 0.25),
                sorted_quantile(dt_per_seed, 0.50), sorted_quantile(dt_per_seed, 0.75),
                sorted_quantile(dt_per_seed, 0.90), sorted_quantile(dt_per_seed, 0.99),
                dt_per_seed.empty() ? 0u : dt_per_seed.back());
    std::printf("[S8-AUDIT] timing: pinned_wall=%.3fs | %.1f deals/s | wall=%.2f us/seed | core=%.2f us/seed\n",
                harv_s, dn / std::max(harv_s, 1e-9), wall_us, core_us);
    std::printf("[S8-AUDIT] 100%% leaf forward verify: checked=%llu passed=%llu mismatches=%llu (%.2fs)\n",
                static_cast<unsigned long long>(sum.leaves_checked),
                static_cast<unsigned long long>(sum.leaves_passed),
                static_cast<unsigned long long>(sum.mismatches), ver_s);
    return sum;
}

} // namespace bmn_test
