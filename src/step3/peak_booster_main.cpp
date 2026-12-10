#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "bmn/final_verify.hpp"
#include "bmn/pcore_affinity.hpp"
#include "bmn/watchdog.hpp"
#include "peak_booster.hpp"
#include "peak_booster_io.hpp"

namespace {

void print_usage() {
    std::printf("Usage: bmn_peak_booster (--file <sa_peaks.txt> | --p1 <26> --p2 <26>) "
                "[--prev-boosted <boosted_peaks.txt>] [--out-peaks <boosted_peaks.txt>] "
                "[--out-max-peaks 1024] [--beam-width 8192] [--max-depth 128] [--fwd-window 32] "
                "[--max-rounds 20] [--near-probes 8] [--near-margin 60] [--no-nudge] "
                "[--min-input-tricks 0] [--min-log-tricks 1165] [--max-peaks 0] "
                "[--threads 0] [--log logs/verified_records.log]\n");
}

struct CliArgs {
    std::vector<std::string>  files;
    std::vector<std::string>  prev_files;
    std::string               p1;
    std::string               p2;
    std::string               log_path      = "logs/verified_records.log";
    std::string               out_peaks;
    size_t                    max_peaks     = 0u;
    size_t                    out_max_peaks = 1024u;
    bmn::booster::BoostConfig cfg{};
};

bool parse_args(int argc, char** argv, CliArgs& a) {
    a.cfg.beam_width     = 8192u;
    a.cfg.max_prev_depth = 128u;
    a.cfg.forward_window = 32u;
    for (int i = 1; i < argc; ++i) {
        const std::string f = argv[i];
        auto nx = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (f == "--file" && (v = nx()))                  a.files.emplace_back(v);
        else if (f == "--prev-boosted" && (v = nx()))     a.prev_files.emplace_back(v);
        else if (f == "--p1" && (v = nx()))               a.p1 = v;
        else if (f == "--p2" && (v = nx()))               a.p2 = v;
        else if (f == "--log" && (v = nx()))              a.log_path = v;
        else if (f == "--out-peaks" && (v = nx()))        a.out_peaks = v;
        else if (f == "--out-max-peaks" && (v = nx()))    a.out_max_peaks = static_cast<size_t>(std::stoull(v));
        else if (f == "--beam-width" && (v = nx()))       a.cfg.beam_width = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--max-depth" && (v = nx()))        a.cfg.max_prev_depth = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--fwd-window" && (v = nx()))       a.cfg.forward_window = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--max-rounds" && (v = nx()))       a.cfg.max_rounds = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--near-probes" && (v = nx()))      a.cfg.near_peak_probes = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--near-margin" && (v = nx()))      a.cfg.near_peak_margin = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--min-input-tricks" && (v = nx())) a.cfg.min_input_tricks = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--min-log-tricks" && (v = nx()))   a.cfg.min_log_tricks = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--max-visited" && (v = nx()))      a.cfg.max_visited = static_cast<size_t>(std::stoull(v));
        else if (f == "--max-peaks" && (v = nx()))        a.max_peaks = static_cast<size_t>(std::stoull(v));
        else if (f == "--threads" && (v = nx()))          a.cfg.num_threads = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--no-nudge")                       a.cfg.enable_nudge = false;
        else return false;
    }
    return !a.files.empty() || (!a.p1.empty() && !a.p2.empty());
}

} // namespace

int main(int argc, char** argv) {
    using namespace bmn::booster;
    CliArgs args{};
    if (!parse_args(argc, argv, args)) {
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

    // Load already-saturated elites (if provided) so incremental runs skip re-expanding them.
    State91Set prior_keys;
    std::vector<PeakEntry> prior_elites;
    IngestStats prior_stats{};
    for (const std::string& p : args.prev_files) {
        if (!load_peaks_file(p, true, 0u, nullptr, prior_keys, prior_elites, prior_stats)) return 1;
    }

    State91Set seen_in;
    std::vector<PeakEntry> seeds;
    IngestStats in_stats{};
    const State91Set* skip_ptr = prior_keys.empty() ? nullptr : &prior_keys;
    if (!args.p1.empty()) {
        ingest_peak_pair(args.p1, args.p2, args.cfg.min_input_tricks, skip_ptr, seen_in, seeds, in_stats);
    }
    for (const std::string& path : args.files) {
        if (!load_peaks_file(path, false, args.cfg.min_input_tricks, skip_ptr, seen_in, seeds, in_stats)) {
            return 1;
        }
    }
    std::sort(seeds.begin(), seeds.end(), [](const PeakEntry& a, const PeakEntry& b) {
        return better_by_tricks(a.res, b.res);
    });
    if (args.max_peaks > 0u && seeds.size() > args.max_peaks) seeds.resize(args.max_peaks);

    const auto topo = bmn::detect_pcore_topology();
    const uint32_t nt = bmn::clamp_pcore_workers(topo, args.cfg.num_threads);
    const uint32_t in_top = seeds.empty() ? 0u : seeds[0].res.tricks;
    std::printf("[booster] seeds=%zu (top_new=%u prior=%zu skip_prior=%zu inv=%zu nonfin=%zu short=%zu) "
                "phys_p=%zu excl_e=%zu workers=%u\n",
                seeds.size(), in_top, prior_elites.size(), in_stats.skipped_prior,
                in_stats.skipped_invalid, in_stats.skipped_nonfin, in_stats.skipped_short,
                topo.physical_pcore_ids.size(), topo.ecore_ids.size(), nt);

    const auto t_start = std::chrono::steady_clock::now();
    std::vector<BoostOutcome> outcomes(seeds.size());
    std::atomic<size_t> cursor{0u};
    std::atomic<bool> abort_ram{false};

    auto worker = [&](uint32_t tid) {
        bmn::pin_current_thread_to_pcore(topo, tid, nt);
        while (!abort_ram.load(std::memory_order_relaxed)) {
            const size_t i = cursor.fetch_add(1u, std::memory_order_relaxed);
            if (i >= seeds.size()) break;
            if (tid == 0u && !wd.check_host_ram_usage().ok) {
                abort_ram.store(true, std::memory_order_relaxed);
                break;
            }
            outcomes[i] = boost_single_peak(seeds[i].state, args.cfg);
        }
    };
    if (!seeds.empty()) {
        if (nt <= 1u || seeds.size() <= 1u) {
            worker(0u);
        } else {
            std::vector<std::thread> pool;
            for (uint32_t t = 0u; t < nt; ++t) pool.emplace_back(worker, t);
            for (auto& th : pool) th.join();
        }
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    uint64_t tot_sims = 0ULL, tot_prev = 0ULL, tot_cyc = 0ULL;
    uint32_t tot_swaps = 0u, tot_nudges = 0u, tot_jumps = 0u;
    std::vector<size_t> order;
    for (size_t i = 0u; i < outcomes.size(); ++i) {
        const BoostOutcome& o = outcomes[i];
        if (!o.valid_finite) continue;
        tot_sims += o.sims_run; tot_prev += o.prev_expanded; tot_cyc += o.cycles_skipped;
        tot_swaps += o.swap_steps; tot_nudges += o.nudge_steps; tot_jumps += o.prev_jumps;
        order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return better_by_tricks(outcomes[a].best_tricks.res, outcomes[b].best_tricks.res);
    });
    std::printf("[booster] done in %.2fs: sims=%llu prev_nodes=%llu cyc_skip=%llu "
                "steps(swap=%u nudge=%u prev_jump=%u) ram_abort=%d\n",
                sec, static_cast<unsigned long long>(tot_sims),
                static_cast<unsigned long long>(tot_prev),
                static_cast<unsigned long long>(tot_cyc),
                tot_swaps, tot_nudges, tot_jumps, abort_ram ? 1 : 0);

    State91Set logged_keys;
    int logged = 0, records = 0, mismatches = 0;
    for (size_t rank = 0u; rank < order.size(); ++rank) {
        const BoostOutcome& o = outcomes[order[rank]];
        const PeakEntry cands[2] = {o.best_tricks, o.best_turns};
        for (int k = 0; k < 2; ++k) {
            const PeakEntry& pe = cands[k];
            const bool want_log = (pe.res.tricks > bmn::kNesslerTricks) ||
                                  (pe.res.turns > bmn::kNesslerTurns) ||
                                  (pe.res.tricks >= args.cfg.min_log_tricks);
            const bool want_show = (k == 0 && rank < 10u);
            if (!want_log && !want_show) continue;
            const auto vr = bmn::verify_record_state(pe.state, false, bmn::T_max);
            if (!vr.engines_matched || !vr.is_valid_finite_deal() ||
                vr.ref_result.tricks != pe.res.tricks || vr.ref_result.turns != pe.res.turns) {
                std::fprintf(stderr, "CRITICAL verify mismatch!\n");
                ++mismatches;
                continue;
            }
            const std::string tag = "boost_" + std::to_string(o.initial.res.tricks) +
                                    "_to_" + std::to_string(vr.ref_result.tricks) +
                                    "_r" + std::to_string(o.rounds_used);
            if (want_show || vr.is_record_candidate()) {
                std::printf("  [%zu] %s\n", rank, bmn::format_verified_record_line(vr, tag).c_str());
            }
            if (want_log && logged_keys.insert(bmn::pack91(pe.state)).second) {
                std::string err;
                if (!bmn::append_verified_record_log(args.log_path, vr, tag, &wd, &err)) {
                    std::fprintf(stderr, "ERROR logging: %s\n", err.c_str());
                    return 1;
                }
                ++logged;
                if (vr.is_record_candidate()) ++records;
            }
        }
    }
    if (!args.out_peaks.empty()) {
        ArchiveSummary sum{};
        if (!write_peaks_archive(args.out_peaks, prior_elites, outcomes, args.out_max_peaks, wd, sum)) {
            return 1;
        }
        std::printf("[booster] Wrote %zu unique boosted peaks to %s (top=%u/%u)\n",
                    sum.written, args.out_peaks.c_str(), sum.top_tricks, sum.top_turns);
    }
    std::printf("[booster] Summary: verified_records=%d logged=%d mismatches=%d\n",
                records, logged, mismatches);
    return (mismatches == 0 && !abort_ram) ? 0 : 1;
}
