#include "bmn/beam_solver.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <thread>
#include <unordered_set>

#include "bmn/cycle91.hpp"
#include "bmn/pcore_affinity.hpp"
#include "bmn/prev_operator.hpp"
#include "bmn/watchdog.hpp"

namespace bmn {
namespace {

struct State91Hash {
    size_t operator()(const State91& s) const {
        uint64_t h = s.lo ^ (static_cast<uint64_t>(s.hi) * 0x9E3779B97F4A7C15ULL);
        h ^= h >> 33u;
        h *= 0xFF51AFD7ED558CCDULL;
        return static_cast<size_t>(h ^ (h >> 33u));
    }
};

struct BeamNode {
    GameState64 state{};
    int32_t     score = 0;
};

struct VerifiedSeed {
    GameState64 state{};
    uint32_t    rem_tricks = 0u;
};

inline int32_t score_prev_node(const GameState64& s) {
    const int32_t p2   = static_cast<int32_t>(s.len[1]);
    const int32_t dist = std::abs(p2 - static_cast<int32_t>(kHandSize));
    const bool aligned = (p2 < static_cast<int32_t>(kHandSize) && s.active == 0u) ||
                         (p2 > static_cast<int32_t>(kHandSize) && s.active == 1u);
    return -dist * 16 + (aligned ? 6 : 0);
}

inline SolvedCandidate make_hit(const GameState64& raw, SolvedStage stage, uint32_t prev_depth,
                                uint32_t seed_tricks, uint32_t expected_tricks) {
    SolvedCandidate sc{};
    sc.starter_swapped = (raw.active == 1u) ? 1u : 0u;
    sc.state = canonicalize_starter_p1(raw);
    sc.stage = stage; sc.prev_depth = prev_depth;
    sc.seed_tricks = seed_tricks; sc.expected_tricks = expected_tricks;
    return sc;
}

void run_prev_beam_internal(const GameState64& seed, uint32_t rem_tricks, const BeamConfig& cfg,
                            uint32_t limit_hits, std::vector<SolvedCandidate>& hits,
                            uint64_t& nodes_expanded) {
    if (limit_hits == 0u || rem_tricks + cfg.max_prev_depth < cfg.min_record_tricks) return;
    if (seed.len[0] == kHandSize && seed.len[1] == kHandSize) {
        if (rem_tricks >= cfg.min_record_tricks)
            hits.push_back(make_hit(seed, SolvedStage::STAGE_B_PREV, 0u, rem_tricks, rem_tricks));
        return;
    }
    if (!state_has_prev(seed)) return;

    std::unordered_set<State91, State91Hash> visited;
    visited.reserve(std::min<size_t>(cfg.max_visited_seed, static_cast<size_t>(cfg.beam_width) * 4u));
    visited.insert(pack91(seed));

    std::vector<BeamNode> layer{BeamNode{seed, score_prev_node(seed)}};
    std::vector<BeamNode> next_layer;
    GameState64 preds[kMaxPrevBranching];

    for (uint32_t depth = 1u; depth <= cfg.max_prev_depth && !layer.empty(); ++depth) {
        next_layer.clear();
        for (const BeamNode& node : layer) {
            ++nodes_expanded;
            const size_t n = enumerate_prev_states(node.state, preds, kMaxPrevBranching, true);
            for (size_t i = 0u; i < n; ++i) {
                const GameState64& pred = preds[i];
                if (pred.len[0] == kHandSize && pred.len[1] == kHandSize) {
                    if (rem_tricks + depth >= cfg.min_record_tricks) {
                        hits.push_back(make_hit(pred, SolvedStage::STAGE_B_PREV,
                                                depth, rem_tricks, rem_tricks + depth));
                        if (hits.size() >= limit_hits) return;
                    }
                    if (!state_has_prev(pred)) continue;
                }
                if (visited.size() >= cfg.max_visited_seed || !visited.insert(pack91(pred)).second) {
                    continue;
                }
                next_layer.push_back(BeamNode{pred, score_prev_node(pred)});
            }
        }
        if (next_layer.size() > cfg.beam_width) {
            std::partial_sort(next_layer.begin(),
                              next_layer.begin() + static_cast<ptrdiff_t>(cfg.beam_width),
                              next_layer.end(),
                              [](const BeamNode& a, const BeamNode& b) { return a.score > b.score; });
            next_layer.resize(cfg.beam_width);
        }
        layer.swap(next_layer);
    }
}

void add_unique_seed(std::vector<VerifiedSeed>& seeds, const GameState64& s, uint32_t rem_tricks) {
    if (!state_has_prev(s)) return;
    const State91 key = pack91(s);
    for (const VerifiedSeed& e : seeds) {
        if (pack91(e.state) == key) return;
    }
    seeds.push_back(VerifiedSeed{s, rem_tricks});
}

void process_phase(const FlywheelRecord& fly_a, uint16_t pass0_t, const StitchCandidate& cand,
                   uint32_t cand_idx, uint16_t pa, uint16_t pb, const GameState64& seed50,
                   const BeamConfig& cfg, const SeedVerifyFn& verifier,
                   BeamStats& stats, std::vector<SolvedCandidate>& out_hits) {
    // Mandatory 50/2 Termination Inheritance check strictly BEFORE Stage A/B search.
    ++stats.seeds_checked_50_2;
    const GameResult res = verifier ? verifier(seed50) : simulate_game_64(seed50, T_fast, T_max);
    if (res.status != GameStatus::FINITE) { ++stats.seeds_rejected_nonfin; return; }
    ++stats.seeds_verified_finite;

    const uint32_t t0 = res.tricks;
    if (t0 + cfg.max_prev_depth < cfg.min_record_tricks) { ++stats.seeds_skipped_short; return; }

    const bool can_stage_a = cfg.use_stage_a && (fly_a.len >= kStageAMinFlyLen);
    if (can_stage_a) ++stats.stage_a_scans;

    GameState64 cur = seed50, best_mid{}, post_pass{};
    uint8_t  best_p2 = 2u;
    uint32_t best_rem = 0u, post_rem = 0u, turns_acc = 0u;
    bool     have_mid = false, have_post = false;
    uint8_t  winner = 0xFFu;

    if (can_stage_a || (cfg.use_stage_b && (cfg.use_mid_pass_peak || cfg.use_post_pass0))) {
        for (uint32_t t = 1u; t <= pass0_t && t < t0; ++t) {
            if (!step_trick_64(cur, turns_acc, winner)) break;
            const uint32_t rem_t = t0 - t;
            if (can_stage_a && cur.len[0] == kHandSize && cur.len[1] == kHandSize &&
                rem_t >= cfg.min_record_tricks && out_hits.size() < cfg.max_hits_per_cand) {
                SolvedCandidate sc = make_hit(cur, SolvedStage::STAGE_A_PEAK, 0u, t0, rem_t);
                sc.crash_type = cand.crash_type; sc.phase_a = pa; sc.phase_b = pb;
                sc.candidate_index = cand_idx;
                out_hits.push_back(sc);
                ++stats.stage_a_hits;
                stats.starter_swaps += sc.starter_swapped;
            }
            if (t == pass0_t) {
                have_post = true; post_pass = cur; post_rem = rem_t;
            } else if (cfg.use_mid_pass_peak && cur.len[1] > best_p2 && state_has_prev(cur)) {
                have_mid = true; best_p2 = cur.len[1]; best_mid = cur; best_rem = rem_t;
            }
        }
    }
    if (!cfg.use_stage_b || out_hits.size() >= cfg.max_hits_per_cand) return;

    std::vector<VerifiedSeed> seeds;
    if (have_mid) add_unique_seed(seeds, best_mid, best_rem);
    if (cfg.use_post_pass0 && have_post) add_unique_seed(seeds, post_pass, post_rem);
    add_unique_seed(seeds, seed50, t0);

    std::vector<SolvedCandidate> local_hits;
    for (const VerifiedSeed& vs : seeds) {
        if (out_hits.size() >= cfg.max_hits_per_cand) break;
        local_hits.clear();
        ++stats.stage_b_runs;
        const uint32_t rem_cap = cfg.max_hits_per_cand - static_cast<uint32_t>(out_hits.size());
        run_prev_beam_internal(vs.state, vs.rem_tricks, cfg, rem_cap,
                               local_hits, stats.prev_nodes_expanded);
        for (SolvedCandidate& sc : local_hits) {
            sc.crash_type = cand.crash_type; sc.phase_a = pa; sc.phase_b = pb;
            sc.seed_tricks = t0; sc.candidate_index = cand_idx;
            stats.starter_swaps += sc.starter_swapped;
            ++stats.stage_b_hits;
            out_hits.push_back(sc);
        }
    }
}

void merge_stats(BeamStats& dst, const BeamStats& s) {
    dst.seeds_checked_50_2 += s.seeds_checked_50_2; dst.seeds_verified_finite += s.seeds_verified_finite;
    dst.seeds_rejected_nonfin += s.seeds_rejected_nonfin; dst.seeds_skipped_short += s.seeds_skipped_short;
    dst.stage_a_scans += s.stage_a_scans; dst.stage_a_hits += s.stage_a_hits;
    dst.stage_b_runs += s.stage_b_runs; dst.prev_nodes_expanded += s.prev_nodes_expanded;
    dst.stage_b_hits += s.stage_b_hits; dst.starter_swaps += s.starter_swaps;
}

} // namespace

std::vector<SolvedCandidate> run_prev_beam_from_verified_seed(const GameState64& verified_seed,
                                                              const GameResult& seed_result,
                                                              const BeamConfig& cfg,
                                                              uint64_t* nodes_expanded) {
    std::vector<SolvedCandidate> hits;
    uint64_t expanded = 0ULL;
    if (seed_result.status == GameStatus::FINITE) {
        run_prev_beam_internal(verified_seed, seed_result.tricks, cfg,
                               cfg.max_hits_per_cand, hits, expanded);
    }
    if (nodes_expanded != nullptr) *nodes_expanded = expanded;
    return hits;
}

std::vector<SolvedCandidate> solve_stitched_candidates(const FlywheelCatalog& flywheels,
                                                       const FuseCatalog& fuses,
                                                       const std::vector<StitchCandidate>& candidates,
                                                       const BeamConfig& cfg,
                                                       BeamStats* out_stats,
                                                       Watchdog* watchdog,
                                                       const SeedVerifyFn& verifier) {
    const PCoreTopology topo      = detect_pcore_topology();
    const uint32_t      n_threads = clamp_pcore_workers(topo, cfg.num_threads);
    std::atomic<size_t>   cursor{0u};
    std::atomic<uint32_t> total_found{0u};
    std::atomic<bool>     abort_ram{false};
    std::vector<BeamStats> local_stats(n_threads);
    std::vector<std::vector<SolvedCandidate>> local_hits(n_threads);

    auto worker = [&](uint32_t tid) {
        pin_current_thread_to_pcore(topo, tid, n_threads);
        std::vector<SolvedCandidate> cand_hits;
        while (!abort_ram.load(std::memory_order_relaxed) &&
               total_found.load(std::memory_order_relaxed) < cfg.max_total_hits) {
            const size_t idx = cursor.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= candidates.size()) break;
            if (tid == 0u && watchdog != nullptr && !watchdog->check_host_ram_usage().ok) {
                abort_ram.store(true, std::memory_order_relaxed);
                break;
            }
            const StitchCandidate& cand = candidates[idx];
            if (cand.idx_a >= flywheels.records.size()) continue;
            const FlywheelRecord& fly_a = flywheels.records[cand.idx_a];
            const uint16_t ca = fly_a.cycle_len;
            uint16_t cb = (cand.kind == StitchKind::M3_DUAL_FLY && cand.idx_b < flywheels.records.size())
                              ? flywheels.records[cand.idx_b].cycle_len
                              : 1u;
            if (cfg.max_phase_b > 0u && cb > cfg.max_phase_b) cb = static_cast<uint16_t>(cfg.max_phase_b);

            cand_hits.clear();
            for (uint16_t da = 0u; da < ca && cand_hits.size() < cfg.max_hits_per_cand; ++da) {
                const uint16_t pa = static_cast<uint16_t>((cand.best_phase_a + da) % ca);
                const uint16_t p0 = flywheels.phases[fly_a.phase_offset + pa].pass_tricks;
                for (uint16_t db = 0u; db < cb && cand_hits.size() < cfg.max_hits_per_cand; ++db) {
                    const uint16_t pb = (cb > 1u) ? static_cast<uint16_t>((cand.best_phase_b + db) % cb) : 0u;
                    GameState64 seed50{};
                    if (!build_stitched_50_2_state(flywheels, fuses, cand, pa, pb, seed50)) continue;
                    process_phase(fly_a, p0, cand, static_cast<uint32_t>(idx), pa, pb,
                                  seed50, cfg, verifier, local_stats[tid], cand_hits);
                }
            }
            if (!cand_hits.empty()) {
                total_found.fetch_add(static_cast<uint32_t>(cand_hits.size()), std::memory_order_relaxed);
                local_hits[tid].insert(local_hits[tid].end(), cand_hits.begin(), cand_hits.end());
            }
        }
    };

    if (n_threads <= 1u || candidates.size() <= 1u) {
        worker(0u);
    } else {
        std::vector<std::thread> pool;
        for (uint32_t t = 0u; t < n_threads; ++t) pool.emplace_back(worker, t);
        for (std::thread& th : pool) th.join();
    }

    BeamStats merged{};
    merged.threads_used = n_threads;
    merged.aborted_ram  = abort_ram.load(std::memory_order_relaxed);
    std::vector<SolvedCandidate> all_hits;
    for (uint32_t t = 0u; t < n_threads; ++t) {
        merge_stats(merged, local_stats[t]);
        all_hits.insert(all_hits.end(), local_hits[t].begin(), local_hits[t].end());
    }
    if (all_hits.size() > cfg.max_total_hits) all_hits.resize(cfg.max_total_hits);
    if (out_stats != nullptr) *out_stats = merged;
    return all_hits;
}

} // namespace bmn
