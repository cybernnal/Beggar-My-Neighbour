#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "bmn/final_verify.hpp"
#include "bmn/pcore_affinity.hpp"
#include "gpu_hunt_helpers.hpp"

namespace {

void print_usage() {
    std::printf("Usage: bmn_gpu_hunt --flywheels <cat[.zst]> --fuses <cat[.zst]> "
                "[--m-mode 0|2|3] [--min-pre 80] [--min-pre-c2 1165] [--max-cands 600000] "
                "[--max-seeds 8000000] [--batch-size 524288] [--max-phase-b 0] "
                "[--beam-width 8192] [--max-depth 80] [--min-record-tricks 1165] "
                "[--finv-depth 0] [--finv-top 50000] [--bridge-top 3] [--threads 0] "
                "[--log logs/verified_records.log]\n");
}

struct HuntArgs {
    std::vector<std::string> fw_paths;
    std::vector<std::string> fu_paths;
    std::string              log_path    = "logs/verified_records.log";
    bmn::StitchConfig        scfg{};
    bmn::BeamConfig          bcfg{};
    size_t                   max_seeds   = 8000000u;
    size_t                   batch_size  = 524288u;
    size_t                   finv_top    = 50000u;
    size_t                   bridge_top  = 3u;
    uint16_t                 finv_depth  = 0u;
    uint16_t                 max_phase_b = 0u;
};

bool parse_args(int argc, char** argv, HuntArgs& a) {
    a.scfg.min_pre_crash_c13  = 80u;
    a.scfg.max_candidates_c2  = 200000u;
    a.scfg.max_candidates_c13 = 600000u;
    a.bcfg.beam_width         = 8192u;
    a.bcfg.max_prev_depth     = 80u;
    a.bcfg.max_hits_per_cand  = 4u;
    for (int i = 1; i < argc; ++i) {
        const std::string f = argv[i];
        auto nx = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (f == "--flywheels" && (v = nx()))              a.fw_paths.emplace_back(v);
        else if (f == "--fuses" && (v = nx()))             a.fu_paths.emplace_back(v);
        else if (f == "--log" && (v = nx()))               a.log_path = v;
        else if (f == "--m-mode" && (v = nx()))            a.scfg.m_mode = static_cast<uint8_t>(std::stoul(v));
        else if (f == "--min-pre" && (v = nx()))           a.scfg.min_pre_crash_c13 = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--min-pre-c2" && (v = nx()))        a.scfg.min_pre_crash_c2 = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--max-cands" && (v = nx()))         a.scfg.max_candidates_c13 = static_cast<size_t>(std::stoull(v));
        else if (f == "--max-seeds" && (v = nx()))         a.max_seeds = static_cast<size_t>(std::stoull(v));
        else if (f == "--batch-size" && (v = nx()))        a.batch_size = std::max<size_t>(4096u, std::stoull(v));
        else if (f == "--max-phase-b" && (v = nx()))       a.max_phase_b = static_cast<uint16_t>(std::stoul(v));
        else if (f == "--beam-width" && (v = nx()))        a.bcfg.beam_width = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--max-depth" && (v = nx()))         a.bcfg.max_prev_depth = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--min-record-tricks" && (v = nx())) a.bcfg.min_record_tricks = static_cast<uint32_t>(std::stoul(v));
        else if (f == "--finv-depth" && (v = nx()))        a.finv_depth = static_cast<uint16_t>(std::stoul(v));
        else if (f == "--finv-top" && (v = nx()))          a.finv_top = static_cast<size_t>(std::stoull(v));
        else if (f == "--bridge-top" && (v = nx()))        a.bridge_top = static_cast<size_t>(std::stoull(v));
        else if (f == "--threads" && (v = nx()))           a.scfg.num_threads = a.bcfg.num_threads = static_cast<uint32_t>(std::stoul(v));
        else return false;
    }
    return !a.fw_paths.empty() && !a.fu_paths.empty();
}

} // namespace

int main(int argc, char** argv) {
    using namespace bmn::gpu_hunt;
    HuntArgs args{};
    if (!parse_args(argc, argv, args)) {
        print_usage();
        return 2;
    }

    bmn::Watchdog wd;
    if (const auto init = wd.initialize(L"."); !init.ok) {
        std::fprintf(stderr, "ABORT watchdog init: %s\n", init.reason.c_str());
        return 1;
    }
    std::printf("[gpu_hunt] GPU=%s SM=%d.%d freeVRAM=%.2fGiB\n", wd.gpu_info().name.c_str(),
                wd.gpu_info().sm_major, wd.gpu_info().sm_minor,
                static_cast<double>(wd.gpu_info().free_vram_bytes) / (1024.0 * 1024.0 * 1024.0));

    bmn::FlywheelCatalog fw;
    bmn::FuseCatalog fu;
    if (!load_catalogs(args.fw_paths, args.fu_paths, fw, fu, wd)) return 1;
    std::printf("[gpu_hunt] Loaded %zu flywheels (%zu phases) and %zu fuses\n",
                fw.records.size(), fw.phases.size(), fu.records.size());
    maybe_extend_fuses(fu, args.finv_depth, args.finv_top);

    bmn::StitchStats sstats{};
    const auto cands = bmn::stitch_catalogs(fw, fu, args.scfg, &sstats, &wd);
    std::printf("[gpu_hunt] stitched=%zu (m2=%llu m3_fly=%llu m3_fuse=%llu min_pre=%u min_c2=%u)\n",
                cands.size(), static_cast<unsigned long long>(sstats.m2_matches),
                static_cast<unsigned long long>(sstats.m3_dual_fly_hits),
                static_cast<unsigned long long>(sstats.m3_dual_fuse_hits),
                args.scfg.min_pre_crash_c13, args.scfg.min_pre_crash_c2);
    if (sstats.aborted_ram) {
        std::fprintf(stderr, "ABORT: RAM cap exceeded during stitching\n");
        return 1;
    }

    std::vector<bmn::GameState64> batch_st;
    std::vector<SeedMeta>         batch_meta;
    std::vector<bmn::GameResult>  batch_res;
    batch_st.reserve(args.batch_size);
    batch_meta.reserve(args.batch_size);

    uint64_t total_eval = 0ULL, n_fin = 0ULL, n_inf = 0ULL, n_trunc = 0ULL, total_slices = 0ULL;
    double total_gpu_ms = 0.0;
    float  max_slice_ms = 0.0f;
    bool   gpu_ok       = true;
    constexpr size_t kMaxHot = 4096u;
    std::array<uint64_t, 8> hist{};
    std::vector<RankedSeed> top10, hot_seeds;
    const uint32_t hot_floor = (args.bcfg.min_record_tricks > args.bcfg.max_prev_depth)
                                   ? (args.bcfg.min_record_tricks - args.bcfg.max_prev_depth) : 0u;

    auto flush = [&]() {
        if (batch_st.empty() || !gpu_ok) return;
        if (!wd.check_host_ram_usage().ok) { gpu_ok = false; return; }
        bmn::step3::VerifyBatchStats bst{};
        if (!bmn::step3::verify_games_gpu_vec(wd, batch_st, batch_res, bmn::T_fast, bmn::T_max, &bst)) {
            gpu_ok = false;
            return;
        }
        total_eval += bst.processed;
        total_slices += bst.slices;
        total_gpu_ms += bst.total_gpu_ms;
        max_slice_ms = std::max(max_slice_ms, bst.max_slice_ms);
        for (size_t i = 0u; i < batch_st.size(); ++i) {
            const bmn::GameResult& r = batch_res[i];
            if (r.status == bmn::GameStatus::FINITE) {
                ++n_fin;
                ++hist[trick_bucket(r.tricks)];
                const auto& c = cands[batch_meta[i].cand_idx];
                if (top10.size() < 10u || r.tricks > top10.back().res.tricks) {
                    top10.push_back(RankedSeed{batch_st[i], r, batch_meta[i], c.pre_crash, c.m_mode, c.crash_type});
                    std::sort(top10.begin(), top10.end(), rank_seed_better);
                    if (top10.size() > 10u) top10.resize(10u);
                }
                if (r.tricks >= hot_floor) {
                    hot_seeds.push_back(RankedSeed{batch_st[i], r, batch_meta[i], c.pre_crash, c.m_mode, c.crash_type});
                    if (hot_seeds.size() >= kMaxHot * 2u) {
                        std::partial_sort(hot_seeds.begin(), hot_seeds.begin() + static_cast<ptrdiff_t>(kMaxHot),
                                          hot_seeds.end(), rank_seed_better);
                        hot_seeds.resize(kMaxHot);
                    }
                }
            } else if (r.status == bmn::GameStatus::INFINITE_CYCLE) {
                ++n_inf;
            } else {
                ++n_trunc;
            }
        }
        const uint32_t max_t = top10.empty() ? 0u : top10[0].res.tricks;
        std::printf("[gpu_hunt] eval=%llu fin=%llu inf=%llu trunc=%llu maxT=%u hot=%zu maxSlice=%.1fms gpu=%uC\n",
                    static_cast<unsigned long long>(total_eval), static_cast<unsigned long long>(n_fin),
                    static_cast<unsigned long long>(n_inf), static_cast<unsigned long long>(n_trunc),
                    max_t, hot_seeds.size(), max_slice_ms, wd.telemetry().gpu_temp_c);
        std::fflush(stdout);
        batch_st.clear();
        batch_meta.clear();
    };

    for (uint32_t ci = 0u; ci < cands.size() && total_eval + batch_st.size() < args.max_seeds && gpu_ok; ++ci) {
        const auto& c  = cands[ci];
        const auto& fa = fw.records[c.idx_a];
        uint16_t cb = (c.kind == bmn::StitchKind::M3_DUAL_FLY) ? fw.records[c.idx_b].cycle_len : 1u;
        if (args.max_phase_b > 0u && cb > args.max_phase_b) cb = args.max_phase_b;
        for (uint16_t da = 0u; da < fa.cycle_len && total_eval + batch_st.size() < args.max_seeds; ++da) {
            const uint16_t pa = static_cast<uint16_t>((c.best_phase_a + da) % fa.cycle_len);
            for (uint16_t db = 0u; db < cb && total_eval + batch_st.size() < args.max_seeds; ++db) {
                const uint16_t pb = (cb > 1u) ? static_cast<uint16_t>((c.best_phase_b + db) % cb) : 0u;
                bmn::GameState64 st{};
                if (!bmn::build_stitched_50_2_state(fw, fu, c, pa, pb, st)) continue;
                batch_st.push_back(st);
                batch_meta.push_back(SeedMeta{ci, pa, pb});
                if (batch_st.size() >= args.batch_size) flush();
            }
        }
    }
    flush();

    const double rate = (total_gpu_ms > 0.0) ? (static_cast<double>(total_eval) / (total_gpu_ms * 1e-3)) : 0.0;
    std::printf("[gpu_hunt] GPU done: eval=%llu (%.2fM seeds/s, slices=%llu, gpu=%.2fs, maxSlice=%.1fms)\n"
                "[gpu_hunt] dist: <100=%llu 100-299=%llu 300-499=%llu 500-699=%llu 700-899=%llu "
                "900-1099=%llu 1100-1164=%llu >=1165=%llu inf=%llu trunc=%llu\n",
                static_cast<unsigned long long>(total_eval), rate * 1e-6,
                static_cast<unsigned long long>(total_slices), total_gpu_ms * 1e-3, max_slice_ms,
                static_cast<unsigned long long>(hist[0]), static_cast<unsigned long long>(hist[1]),
                static_cast<unsigned long long>(hist[2]), static_cast<unsigned long long>(hist[3]),
                static_cast<unsigned long long>(hist[4]), static_cast<unsigned long long>(hist[5]),
                static_cast<unsigned long long>(hist[6]), static_cast<unsigned long long>(hist[7]),
                static_cast<unsigned long long>(n_inf), static_cast<unsigned long long>(n_trunc));
    for (size_t i = 0u; i < top10.size(); ++i) {
        const auto& t = top10[i];
        std::printf("  top50_2[%zu]: tricks=%u turns=%u pre=%u m=%u c%u pa=%u pb=%u\n",
                    i, t.res.tricks, t.res.turns, t.pre_crash, t.m_mode, t.crash_type, t.meta.pa, t.meta.pb);
    }

    std::sort(hot_seeds.begin(), hot_seeds.end(), rank_seed_better);
    if (hot_seeds.size() > kMaxHot) hot_seeds.resize(kMaxHot);
    bmn::BeamConfig run_bcfg = args.bcfg;
    const bool diag_top = hot_seeds.empty() && args.bridge_top > 0u && !top10.empty();
    if (diag_top) {
        run_bcfg.min_record_tricks = 1u;
        const size_t k = std::min(args.bridge_top, top10.size());
        hot_seeds.assign(top10.begin(), top10.begin() + static_cast<ptrdiff_t>(k));
    }

    const auto topo = bmn::detect_pcore_topology();
    const uint32_t nt = bmn::clamp_pcore_workers(topo, run_bcfg.num_threads);
    std::vector<std::vector<bmn::SolvedCandidate>> loc(nt);
    std::atomic<size_t> cur_idx{0u};
    auto worker = [&](uint32_t tid) {
        bmn::pin_current_thread_to_pcore(topo, tid, nt);
        while (true) {
            const size_t i = cur_idx.fetch_add(1u, std::memory_order_relaxed);
            if (i >= hot_seeds.size()) break;
            const auto& rs = hot_seeds[i];
            const auto& c  = cands[rs.meta.cand_idx];
            const auto& fa = fw.records[c.idx_a];
            auto h = bridge_verified_seed(rs, static_cast<uint32_t>(i), fa,
                                          fw.phases[fa.phase_offset + rs.meta.pa].pass_tricks, run_bcfg);
            loc[tid].insert(loc[tid].end(), h.begin(), h.end());
        }
    };
    if (!hot_seeds.empty()) {
        std::vector<std::thread> pool;
        for (uint32_t t = 0u; t < nt; ++t) pool.emplace_back(worker, t);
        for (auto& th : pool) th.join();
    }

    int logged = 0, mismatches = 0;
    uint32_t best26_t = 0u, best26_u = 0u;
    std::string best26_line;
    for (const auto& v : loc) {
        for (const auto& sc : v) {
            const auto vr = bmn::verify_record_state(sc.state, false, bmn::T_max);
            if (!vr.engines_matched || !vr.is_valid_finite_deal() || vr.ref_result.tricks != sc.expected_tricks) {
                std::fprintf(stderr, "CRITICAL mismatch: exp=%u got=%u\n", sc.expected_tricks, vr.ref_result.tricks);
                ++mismatches;
                continue;
            }
            const std::string tag = (sc.stage == bmn::SolvedStage::STAGE_A_PEAK ? "gpuA" : "gpuB")
                + std::string("_c") + std::to_string(sc.crash_type) + "_p" + std::to_string(sc.phase_a)
                + "_d" + std::to_string(sc.prev_depth) + "_sw" + std::to_string(sc.starter_swapped);
            if (vr.ref_result.tricks > best26_t ||
                (vr.ref_result.tricks == best26_t && vr.ref_result.turns > best26_u)) {
                best26_t    = vr.ref_result.tricks;
                best26_u    = vr.ref_result.turns;
                best26_line = bmn::format_verified_record_line(vr, tag);
            }
            if (vr.is_record_candidate() || vr.ref_result.tricks >= args.bcfg.min_record_tricks) {
                std::printf("%s\n", bmn::format_verified_record_line(vr, tag).c_str());
                std::string err;
                if (!bmn::append_verified_record_log(args.log_path, vr, tag, &wd, &err)) {
                    std::fprintf(stderr, "ERROR logging: %s\n", err.c_str());
                    return 1;
                }
                ++logged;
            }
        }
    }
    if (!best26_line.empty()) std::printf("[gpu_hunt] best26: %s\n", best26_line.c_str());
    std::printf("[gpu_hunt] Bridge done: mode=%s seeds=%zu logged=%d best26=%u/%u mismatches=%d\n",
                diag_top ? "diag_top" : "hot", hot_seeds.size(), logged, best26_t, best26_u, mismatches);
    return (gpu_ok && mismatches == 0) ? 0 : 1;
}
