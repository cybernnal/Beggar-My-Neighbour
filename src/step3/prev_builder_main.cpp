#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "bmn/final_verify.hpp"
#include "bmn/pcore_affinity.hpp"
#include "bmn/ref_sim.hpp"
#include "bmn/watchdog.hpp"
#include "bmn/zstd_io.hpp"
#include "peak_booster_io.hpp"
#include "prev_builder.hpp"

namespace {

struct CliOpts {
    bmn::prev_build::BuilderConfig cfg{};
    std::string seed_file;
    std::string out_peaks = "logs/prev_builder_peaks.txt";
    std::string log_path  = "logs/verified_records.log";
};

void print_usage() {
    std::printf("Usage: bmn_prev_builder [--seeds 16] [--beam-width 32768] [--max-depth 1400] "
                "[--pull-depth 1100] [--lookahead 2] [--min-save 700] [--min-log-tricks 950] "
                "[--budget-sec 180] [--seed 202611010001] [--threads 6] "
                "[--seed-file logs/boosted_elite_w8.txt] "
                "[--out-peaks logs/prev_builder_peaks.txt] [--log logs/verified_records.log]\n");
}

bool parse_args(int argc, char** argv, CliOpts& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string f = argv[i];
        auto nx = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (f == "--seeds" && (v = nx()))               o.cfg.seeds = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--pool-size" && (v = nx()))      o.cfg.pool_size = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--beam-width" && (v = nx()))     o.cfg.beam_width = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--max-depth" && (v = nx()))      o.cfg.max_depth = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--pull-depth" && (v = nx()))     o.cfg.pull_depth = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--lookahead" && (v = nx()))      o.cfg.lookahead = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--min-save" && (v = nx()))       o.cfg.min_save = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--min-log-tricks" && (v = nx())) o.cfg.min_log_tricks = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--out-max-peaks" && (v = nx()))  o.cfg.out_max_peaks = static_cast<size_t>(std::stoull(v));
        else if (f == "--budget-sec" && (v = nx()))     o.cfg.budget_sec = std::stod(v);
        else if (f == "--seed" && (v = nx()))           o.cfg.rng_seed = std::stoull(v);
        else if (f == "--threads" && (v = nx()))        o.cfg.num_threads = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--seed-file" && (v = nx()))      o.seed_file = v;
        else if (f == "--out-peaks" && (v = nx()))      o.out_peaks = v;
        else if (f == "--log" && (v = nx()))            o.log_path = v;
        else return false;
    }
    return o.cfg.beam_width >= 16u && o.cfg.max_depth >= 1u;
}

bool flush_saved(const std::string& path,
                 std::vector<bmn::booster::PeakEntry>& saved,
                 size_t cap,
                 bmn::Watchdog& wd) {
    if (path.empty() || saved.empty()) return true;
    std::sort(saved.begin(), saved.end(), [](const auto& a, const auto& b) {
        return bmn::booster::better_by_tricks(a.res, b.res);
    });
    if (saved.size() > cap) saved.resize(cap);
    std::vector<bmn::booster::BoostOutcome> empty_out;
    bmn::booster::ArchiveSummary sum{};
    return bmn::booster::write_peaks_archive(path, saved, empty_out, cap, wd, sum);
}

std::vector<bmn::State91> extract_elite_terminals(const std::string& path) {
    std::vector<bmn::State91> out;
    if (path.empty()) return out;
    bmn::booster::State91Set seen_in, seen_term;
    std::vector<bmn::booster::PeakEntry> elites;
    bmn::booster::IngestStats st{};
    if (!bmn::booster::load_peaks_file(path, true, 0u, nullptr, seen_in, elites, st)) return out;
    for (const auto& e : elites) {
        bmn::State91 tk{};
        if (bmn::prev_build::extract_terminal_zero(e.state, tk) && seen_term.insert(tk).second) {
            out.push_back(tk);
        }
    }
    return out;
}

bmn::prev_build::BuilderSeedBatch build_batch(uint32_t run_idx,
                                              uint32_t pool_size,
                                              const std::vector<bmn::State91>& elite_terms,
                                              std::mt19937_64& rng) {
    using namespace bmn::prev_build;
    BuilderSeedBatch b{};
    auto add_rand_52_0 = [&](size_t count) {
        bmn::GameState64 st{};
        for (size_t k = 0u; k < count; ++k) {
            if (make_random_suffix_state(0u, rng, st)) b.roots.push_back(bmn::pack91(st));
        }
    };
    auto add_rand_low_p2_zero = [&](size_t count) {
        bmn::GameState64 st{};
        const size_t target = b.roots.size() + count;
        for (size_t tries = 0u; tries < count * 6u && b.roots.size() < target; ++tries) {
            const uint8_t l2 = static_cast<uint8_t>(1u + (rng() % 12u));
            if (!make_random_suffix_state(l2, rng, st)) continue;
            const bmn::GameResult r = bmn::simulate_game_64(st, bmn::T_fast, bmn::T_max);
            if (r.status == bmn::GameStatus::FINITE && r.tricks == 0u) {
                b.roots.push_back(bmn::pack91(st));
            }
        }
    };
    const size_t half = std::max<size_t>(64u, pool_size / 2u);
    if (run_idx == 0u) {
        b.label = "pool_52_0+elites+lowP2";
        b.roots.insert(b.roots.end(), elite_terms.begin(), elite_terms.end());
        add_rand_52_0(half);
        add_rand_low_p2_zero(half);
    } else if ((run_idx & 1u) == 1u) {
        b.label = "rand_52_0_pool";
        add_rand_52_0(pool_size);
    } else {
        b.label = "rand_mix_rem0";
        add_rand_52_0(half);
        add_rand_low_p2_zero(half);
    }
    return b;
}

} // namespace

int main(int argc, char** argv) {
    CliOpts opts{};
    if (!parse_args(argc, argv, opts)) {
        print_usage();
        return 2;
    }
    bmn::Watchdog wd;
    if (const auto r = wd.enforce_host_ram_cap(); !r.ok) {
        std::fprintf(stderr, "ABORT RAM cap: %s\n", r.reason.c_str());
        return 1;
    }
    if (const auto d = wd.check_disk_for_write(L".", 4096u); !d.ok) {
        std::fprintf(stderr, "ABORT disk guard: %s\n", d.reason.c_str());
        return 1;
    }

    const auto topo = bmn::detect_pcore_topology();
    const uint32_t nt = bmn::clamp_pcore_workers(topo, opts.cfg.num_threads);
    const auto elite_terms = extract_elite_terminals(opts.seed_file);
    std::printf("[prev_build] beam=%u max_depth=%u pull=%u lookahead=%u seeds=%u budget=%.0fs "
                "elite_terms=%zu min_save=%u min_log=%u phys_p=%zu excl_e=%zu workers=%u\n",
                opts.cfg.beam_width, opts.cfg.max_depth, opts.cfg.pull_depth, opts.cfg.lookahead,
                opts.cfg.seeds, opts.cfg.budget_sec, elite_terms.size(), opts.cfg.min_save,
                opts.cfg.min_log_tricks, topo.physical_pcore_ids.size(), topo.ecore_ids.size(), nt);
    std::fflush(stdout);

    std::mt19937_64 rng(opts.cfg.rng_seed);
    bmn::booster::State91Set saved_keys, logged_keys;
    std::vector<bmn::booster::PeakEntry> saved;
    bmn::booster::PeakEntry best_t{}, best_u{};
    uint64_t tot_nodes = 0ULL, tot_hits26 = 0ULL;
    uint32_t global_max_depth = 0u, global_max_tree_t = 0u, runs_done = 0u;
    int logged = 0, records = 0, mismatches = 0;
    bool ram_aborted = false;
    const auto t0 = std::chrono::steady_clock::now();

    for (uint32_t run = 0u; run < opts.cfg.seeds; ++run) {
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (opts.cfg.budget_sec > 0.0 && run > 0u && elapsed >= opts.cfg.budget_sec) break;

        opts.cfg.rng_seed = rng();
        const auto batch = build_batch(run, opts.cfg.pool_size, elite_terms, rng);
        const auto rt0 = std::chrono::steady_clock::now();
        uint32_t run_best_t = 0u, run_best_u = 0u;

        auto on_hits = [&](uint32_t expected_t, const std::vector<bmn::State91>& hits) {
            const bool interesting = (expected_t >= opts.cfg.min_save) || (expected_t >= best_t.res.tricks);
            const size_t check_cap = interesting ? hits.size() : std::min<size_t>(hits.size(), 4u);
            for (size_t i = 0u; i < check_cap; ++i) {
                const bmn::State91& key = hits[i];
                const bmn::GameState64 st = bmn::unpack91(key, bmn::kDeckSize, bmn::kTotalCourts);
                const bmn::GameResult r = bmn::simulate_game_64(st, bmn::T_fast, bmn::T_max);
                if (r.status != bmn::GameStatus::FINITE || r.tricks != expected_t) {
                    std::fprintf(stderr, "CRITICAL Prev invariant break: exp=%u got=%u st=%u\n",
                                 expected_t, r.tricks, static_cast<unsigned>(r.status));
                    ++mismatches;
                    continue;
                }
                if (r.tricks > run_best_t || (r.tricks == run_best_t && r.turns > run_best_u)) {
                    run_best_t = r.tricks; run_best_u = r.turns;
                }
                const bool new_best = bmn::booster::better_by_tricks(r, best_t.res);
                if (new_best) best_t = bmn::booster::PeakEntry{st, r};
                if (bmn::booster::better_by_turns(r, best_u.res)) best_u = bmn::booster::PeakEntry{st, r};
                if (r.tricks >= opts.cfg.min_save && saved_keys.insert(key).second) {
                    saved.push_back(bmn::booster::PeakEntry{st, r});
                }
                if (saved.size() >= opts.cfg.out_max_peaks * 4u) {
                    flush_saved(opts.out_peaks, saved, opts.cfg.out_max_peaks, wd);
                }
                const bool want_log = (r.tricks >= opts.cfg.min_log_tricks) ||
                                      (r.tricks > bmn::kNesslerTricks) || (r.turns > bmn::kNesslerTurns);
                if (want_log || (new_best && r.tricks >= 700u)) {
                    const auto vr = bmn::verify_record_state(st, false, bmn::T_max);
                    if (!vr.engines_matched || !vr.is_valid_finite_deal() || vr.ref_result.tricks != r.tricks) {
                        std::fprintf(stderr, "CRITICAL ref_sim mismatch at %u!\n", r.tricks);
                        ++mismatches;
                        continue;
                    }
                    const std::string tag = "prev_r" + std::to_string(run) + "_" + batch.label +
                                            "_b" + std::to_string(batch.base_tricks);
                    std::printf("  [HIT] %s\n", bmn::format_verified_record_line(vr, tag).c_str());
                    std::fflush(stdout);
                    if (want_log && logged_keys.insert(key).second) {
                        std::string err;
                        if (bmn::append_verified_record_log(opts.log_path, vr, tag, &wd, &err)) {
                            ++logged;
                            if (vr.is_record_candidate()) ++records;
                        } else {
                            std::fprintf(stderr, "ERROR logging: %s\n", err.c_str());
                        }
                    }
                }
            }
        };

        const auto rs = bmn::prev_build::run_reverse_beam(batch, opts.cfg, topo, nt, wd, on_hits);
        const double rsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - rt0).count();
        ++runs_done;
        tot_nodes += rs.nodes_expanded;
        tot_hits26 += rs.hits_26_seen;
        global_max_depth = std::max(global_max_depth, rs.max_depth_reached);
        global_max_tree_t = std::max(global_max_tree_t, rs.max_total_tricks);
        if (run < 10u || run_best_t >= 550u || rs.max_depth_reached >= 580u || (run % 25u) == 0u) {
            std::printf("[prev_build] run=%u (%s, roots=%zu, elapsed=%.1fs): max_d=%u "
                        "nodes=%llu (%.2fM/s) hits26=%llu best26=%u/%u wall=%.2fs\n",
                        run, batch.label.c_str(), batch.roots.size(),
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                        rs.max_depth_reached, static_cast<unsigned long long>(rs.nodes_expanded),
                        rsec > 0.0 ? (static_cast<double>(rs.nodes_expanded) / (rsec * 1e6)) : 0.0,
                        static_cast<unsigned long long>(rs.hits_26_seen), run_best_t, run_best_u, rsec);
            std::fflush(stdout);
        }
        if (run == 0u || run_best_t >= opts.cfg.min_save || (run % 50u) == 0u) {
            flush_saved(opts.out_peaks, saved, opts.cfg.out_max_peaks, wd);
        }
        if (rs.ram_aborted) { ram_aborted = true; break; }
    }

    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[prev_build] DONE runs=%u wall=%.2fs max_d=%u max_tree_T=%u nodes=%llu (%.2fM/s) "
                "hits26=%llu saved=%zu logged=%d records=%d mismatches=%d ram_abort=%d\n",
                runs_done, wall, global_max_depth, global_max_tree_t,
                static_cast<unsigned long long>(tot_nodes),
                wall > 0.0 ? (static_cast<double>(tot_nodes) / (wall * 1e6)) : 0.0,
                static_cast<unsigned long long>(tot_hits26), saved.size(),
                logged, records, mismatches, ram_aborted ? 1 : 0);
    if (best_t.res.tricks > 0u) {
        const auto vr = bmn::verify_record_state(best_t.state, false, bmn::T_max);
        std::printf("[prev_build] BEST_TRICKS: %s\n", bmn::format_verified_record_line(vr, "prev_best_t").c_str());
    }
    if (best_u.res.turns > best_t.res.turns) {
        const auto vr = bmn::verify_record_state(best_u.state, false, bmn::T_max);
        std::printf("[prev_build] BEST_TURNS:  %s\n", bmn::format_verified_record_line(vr, "prev_best_u").c_str());
    }
    return (mismatches == 0 && !ram_aborted) ? 0 : 1;
}
