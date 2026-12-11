#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "bmn/beam_solver.hpp"
#include "bmn/catalog_fmt.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/final_verify.hpp"
#include "bmn/pcore_affinity.hpp"
#include "bmn/piece_harness.hpp"
#include "bmn/reverse_piece.hpp"
#include "bmn/stitcher.hpp"
#include "bmn/watchdog.hpp"
#include "bmn/zstd_io.hpp"

namespace {

bool read_catalog_bytes(const std::filesystem::path& path,
                        std::vector<uint8_t>& out,
                        std::string& err) {
    const bool is_zst = (path.extension() == ".zst");
    bmn::IoResult io = is_zst ? bmn::read_zstd_file(path, out) : bmn::read_raw_file(path, out);
    if (!io.ok) {
        err = io.error;
        return false;
    }
    return true;
}

bool load_flywheels(const std::vector<std::string>& paths,
                    bmn::FlywheelCatalog& merged,
                    bmn::Watchdog& wd) {
    std::vector<uint8_t> raw;
    std::string err;
    for (const std::string& p : paths) {
        if (!read_catalog_bytes(p, raw, err)) {
            std::fprintf(stderr, "ERROR reading flywheels %s: %s\n", p.c_str(), err.c_str());
            return false;
        }
        bmn::FlywheelCatalog part;
        if (!bmn::deserialize_flywheel_catalog(raw.data(), raw.size(), part, &err)) {
            std::fprintf(stderr, "ERROR parsing flywheels %s: %s\n", p.c_str(), err.c_str());
            return false;
        }
        const uint32_t base = static_cast<uint32_t>(merged.phases.size());
        for (bmn::FlywheelRecord r : part.records) {
            r.phase_offset += base;
            merged.records.push_back(r);
        }
        merged.phases.insert(merged.phases.end(), part.phases.begin(), part.phases.end());
        if (!wd.check_host_ram_usage().ok) {
            std::fprintf(stderr, "ABORT: host RAM ceiling exceeded while loading flywheels\n");
            return false;
        }
    }
    return true;
}

bool load_fuses(const std::vector<std::string>& paths, bmn::FuseCatalog& merged, bmn::Watchdog& wd) {
    std::vector<uint8_t> raw;
    std::string err;
    for (const std::string& p : paths) {
        if (!read_catalog_bytes(p, raw, err)) {
            std::fprintf(stderr, "ERROR reading fuses %s: %s\n", p.c_str(), err.c_str());
            return false;
        }
        bmn::FuseCatalog part;
        if (!bmn::deserialize_fuse_catalog(raw.data(), raw.size(), part, &err)) {
            std::fprintf(stderr, "ERROR parsing fuses %s: %s\n", p.c_str(), err.c_str());
            return false;
        }
        merged.records.insert(merged.records.end(), part.records.begin(), part.records.end());
        if (!wd.check_host_ram_usage().ok) {
            std::fprintf(stderr, "ABORT: host RAM ceiling exceeded while loading fuses\n");
            return false;
        }
    }
    return true;
}

void print_usage() {
    std::printf("Usage: bmn_record_hunter --flywheels <cat[.zst]> [--flywheels ...] "
                "--fuses <cat[.zst]> [--fuses ...] [--m-mode 0|2|3] [--threads N] "
                "[--beam-width N] [--max-depth D] [--min-crash2 1165] [--min-crash13 950] "
                "[--min-record-tricks 1165] [--finv-depth 0] [--finv-top 1000] "
                "[--log logs/verified_records.log]\n");
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> fw_paths, fu_paths;
    std::string log_path = "logs/verified_records.log";
    bmn::StitchConfig scfg{};
    bmn::BeamConfig   bcfg{};
    uint16_t finv_depth = 0u;
    size_t   finv_top   = 1000u;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : nullptr; };
        const char* val = nullptr;
        if (a == "--flywheels" && (val = next()))            fw_paths.emplace_back(val);
        else if (a == "--fuses" && (val = next()))           fu_paths.emplace_back(val);
        else if (a == "--log" && (val = next()))             log_path = val;
        else if (a == "--m-mode" && (val = next()))          scfg.m_mode = static_cast<uint8_t>(std::stoul(val));
        else if (a == "--threads" && (val = next()))         scfg.num_threads = bcfg.num_threads = static_cast<uint32_t>(std::stoul(val));
        else if (a == "--beam-width" && (val = next()))      bcfg.beam_width = static_cast<uint32_t>(std::stoul(val));
        else if (a == "--max-depth" && (val = next()))       bcfg.max_prev_depth = static_cast<uint32_t>(std::stoul(val));
        else if (a == "--min-crash2" && (val = next()))      scfg.min_pre_crash_c2 = static_cast<uint32_t>(std::stoul(val));
        else if (a == "--min-crash13" && (val = next()))     scfg.min_pre_crash_c13 = static_cast<uint32_t>(std::stoul(val));
        else if (a == "--min-record-tricks" && (val = next())) bcfg.min_record_tricks = static_cast<uint32_t>(std::stoul(val));
        else if (a == "--finv-depth" && (val = next()))      finv_depth = static_cast<uint16_t>(std::stoul(val));
        else if (a == "--finv-top" && (val = next()))        finv_top = static_cast<size_t>(std::stoull(val));
        else { print_usage(); return 2; }
    }
    if (fw_paths.empty() || fu_paths.empty()) {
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

    const bmn::PCoreTopology topo = bmn::detect_pcore_topology();
    const uint32_t workers = bmn::clamp_pcore_workers(topo, scfg.num_threads);
    std::printf("Topology: %zu physical P-cores (%zu logical), %zu E-cores excluded; using %u workers\n",
                topo.physical_pcore_ids.size(), topo.all_pcore_ids.size(),
                topo.ecore_ids.size(), workers);

    bmn::FlywheelCatalog flywheels;
    bmn::FuseCatalog     fuses;
    if (!load_flywheels(fw_paths, flywheels, wd) || !load_fuses(fu_paths, fuses, wd)) return 1;
    std::printf("Loaded %zu flywheels (%zu phases) and %zu fuses\n",
                flywheels.records.size(), flywheels.phases.size(), fuses.records.size());
    uint16_t max_k_pre = 0u;
    size_t   vminus_fuses = 0u;
    for (const auto& f : fuses.records) {
        max_k_pre = std::max(max_k_pre, f.depth_k);
        if (bmn::starts_with_blank_64(f.mask, f.len)) ++vminus_fuses;
    }
    if (!flywheels.records.empty()) {
        const auto best_fw = *std::max_element(
            flywheels.records.begin(), flywheels.records.end(),
            [](const bmn::FlywheelRecord& x, const bmn::FlywheelRecord& y) {
                return static_cast<uint64_t>(x.cycle_tricks) * y.cycle_len <
                       static_cast<uint64_t>(y.cycle_tricks) * x.cycle_len;
            });
        std::printf("Catalog stats: top_fw L=%u hist=(%u,%u,%u,%u,%u) C=%u T_cyc=%u (%.2f/pass) "
                    "maxP2=%u | fuse max_k=%u (V_-=%zu)\n",
                    best_fw.len, best_fw.hist[0], best_fw.hist[1], best_fw.hist[2],
                    best_fw.hist[3], best_fw.hist[4], best_fw.cycle_len, best_fw.cycle_tricks,
                    static_cast<double>(best_fw.cycle_tricks) / best_fw.cycle_len,
                    best_fw.max_p2_len, max_k_pre, vminus_fuses);
    }

    if (finv_depth > 0u && !fuses.records.empty()) {
        std::vector<bmn::FuseRecord> roots;
        roots.reserve(vminus_fuses);
        for (const auto& f : fuses.records) {
            if (bmn::starts_with_blank_64(f.mask, f.len)) roots.push_back(f);
        }
        if (roots.size() > finv_top) {
            std::partial_sort(roots.begin(), roots.begin() + static_cast<ptrdiff_t>(finv_top), roots.end(),
                              [](const bmn::FuseRecord& x, const bmn::FuseRecord& y) {
                                  if (x.depth_k != y.depth_k) return x.depth_k > y.depth_k;
                                  return (x.clean_tricks + x.crash_tricks) > (y.clean_tricks + y.crash_tricks);
                              });
            roots.resize(finv_top);
        }
        bmn::FuseExtendOptions fopts{};
        fopts.max_extra_depth  = finv_depth;
        fopts.max_total_output = 65536u;
        auto ext = bmn::extend_fuse_roots_finv(roots, fopts);
        uint16_t max_k_post = max_k_pre;
        for (const auto& e : ext) max_k_post = std::max(max_k_post, e.depth_k);
        std::printf("f^{-1} extension (depth +%u, %zu V_- roots) added %zu fuses (max_k %u -> %u)\n",
                    finv_depth, roots.size(), ext.size(), max_k_pre, max_k_post);
        fuses.records.insert(fuses.records.end(), ext.begin(), ext.end());
    }

    bmn::StitchStats sstats{};
    const auto stitched = bmn::stitch_catalogs(flywheels, fuses, scfg, &sstats, &wd);
    std::printf("Stitch: kept=%zu (m2=%llu m3_fly=%llu m3_fuse=%llu rej_thr=%llu rej_d3=%llu ram_abort=%d)\n",
                stitched.size(), static_cast<unsigned long long>(sstats.m2_matches),
                static_cast<unsigned long long>(sstats.m3_dual_fly_hits),
                static_cast<unsigned long long>(sstats.m3_dual_fuse_hits),
                static_cast<unsigned long long>(sstats.rejected_threshold),
                static_cast<unsigned long long>(sstats.rejected_delta3),
                sstats.aborted_ram ? 1 : 0);
    for (size_t i = 0u; i < std::min<size_t>(stitched.size(), 5u); ++i) {
        const auto& sc = stitched[i];
        const auto& fa = flywheels.records[sc.idx_a];
        const auto& fu = fuses.records[sc.idx_fuse];
        std::printf("  top[%zu]: m=%u kind=%u c%u k=%u pre=%u fa(L=%u,C=%u,%.1f) fu(L=%u,cln=%u,cr=%u)\n",
                    i, sc.m_mode, static_cast<unsigned>(sc.kind), sc.crash_type, sc.depth_k,
                    sc.pre_crash, fa.len, fa.cycle_len,
                    static_cast<double>(fa.cycle_tricks) / fa.cycle_len,
                    fu.len, fu.clean_tricks, fu.crash_tricks);
    }

    bmn::BeamStats bstats{};
    const auto solved = bmn::solve_stitched_candidates(flywheels, fuses, stitched, bcfg, &bstats, &wd);
    std::printf("Solve: hits=%zu seeds=%llu finite=%llu nonfin=%llu short=%llu stageA=%llu/%llu "
                "stageB_runs=%llu nodes=%llu stageB_hits=%llu swaps=%llu\n",
                solved.size(), static_cast<unsigned long long>(bstats.seeds_checked_50_2),
                static_cast<unsigned long long>(bstats.seeds_verified_finite),
                static_cast<unsigned long long>(bstats.seeds_rejected_nonfin),
                static_cast<unsigned long long>(bstats.seeds_skipped_short),
                static_cast<unsigned long long>(bstats.stage_a_hits),
                static_cast<unsigned long long>(bstats.stage_a_scans),
                static_cast<unsigned long long>(bstats.stage_b_runs),
                static_cast<unsigned long long>(bstats.prev_nodes_expanded),
                static_cast<unsigned long long>(bstats.stage_b_hits),
                static_cast<unsigned long long>(bstats.starter_swaps));

    int mismatches = 0;
    int logged     = 0;
    uint32_t best_tricks = 0u, best_turns = 0u;
    for (const bmn::SolvedCandidate& sc : solved) {
        const bmn::VerifiedRecord vr = bmn::verify_record_state(sc.state, false, bmn::T_max);
        if (!vr.engines_matched || !vr.is_valid_finite_deal() ||
            vr.ref_result.tricks != sc.expected_tricks) {
            std::fprintf(stderr, "CRITICAL verification mismatch: expected=%u got=%u (%s)\n",
                         sc.expected_tricks, vr.ref_result.tricks, vr.note.c_str());
            ++mismatches;
            continue;
        }
        best_tricks = std::max(best_tricks, vr.ref_result.tricks);
        best_turns  = std::max(best_turns, vr.ref_result.turns);
        if (vr.is_record_candidate() || vr.ref_result.tricks >= bcfg.min_record_tricks) {
            const std::string tag = (sc.stage == bmn::SolvedStage::STAGE_A_PEAK ? "stageA" : "stageB")
                                    + std::string("_c") + std::to_string(sc.crash_type)
                                    + "_p" + std::to_string(sc.phase_a)
                                    + "_d" + std::to_string(sc.prev_depth)
                                    + "_sw" + std::to_string(sc.starter_swapped);
            std::printf("%s\n", bmn::format_verified_record_line(vr, tag).c_str());
            std::string err;
            if (!bmn::append_verified_record_log(log_path, vr, tag, &wd, &err)) {
                std::fprintf(stderr, "ERROR logging record: %s\n", err.c_str());
                return 1;
            }
            ++logged;
        }
    }
    std::printf("Verified: logged=%d best_tricks=%u best_turns=%u mismatches=%d\n",
                logged, best_tricks, best_turns, mismatches);
    return (mismatches == 0 && !sstats.aborted_ram && !bstats.aborted_ram) ? 0 : 1;
}
