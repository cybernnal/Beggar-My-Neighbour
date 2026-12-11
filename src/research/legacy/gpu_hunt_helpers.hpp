#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "bmn/beam_solver.hpp"
#include "bmn/catalog_fmt.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/piece_harness.hpp"
#include "bmn/prev_operator.hpp"
#include "bmn/reverse_piece.hpp"
#include "bmn/stitcher.hpp"
#include "bmn/watchdog.hpp"
#include "bmn/zstd_io.hpp"

namespace bmn::step3 {

// Matches definition in src/step3/step3_verify.cu (bmn_step3_verify static library).
struct VerifyBatchStats {
    size_t   processed     = 0;
    uint32_t slices        = 0u;
    double   total_gpu_ms  = 0.0;
    float    max_slice_ms  = 0.0f;
    bool     thermal_abort = false;
};

bool verify_games_gpu_vec(Watchdog& wd,
                          const std::vector<GameState64>& states,
                          std::vector<GameResult>& results,
                          uint32_t fast_cutoff,
                          uint32_t max_tricks,
                          VerifyBatchStats* stats_out);

} // namespace bmn::step3

namespace bmn::gpu_hunt {

struct SeedMeta {
    uint32_t cand_idx = 0u;
    uint16_t pa       = 0u;
    uint16_t pb       = 0u;
};

struct RankedSeed {
    GameState64 state{};
    GameResult  res{};
    SeedMeta    meta{};
    uint32_t    pre_crash  = 0u;
    uint8_t     m_mode     = 0u;
    uint8_t     crash_type = 0u;
};

inline bool rank_seed_better(const RankedSeed& a, const RankedSeed& b) {
    return (a.res.tricks != b.res.tricks) ? (a.res.tricks > b.res.tricks) : (a.res.turns > b.res.turns);
}

inline size_t trick_bucket(uint32_t t) {
    static constexpr uint32_t kEdges[7] = {100u, 300u, 500u, 700u, 900u, 1100u, 1165u};
    for (size_t i = 0u; i < 7u; ++i) {
        if (t < kEdges[i]) return i;
    }
    return 7u;
}

inline bool read_catalog_auto(const std::filesystem::path& p, std::vector<uint8_t>& out) {
    const auto io = (p.extension() == ".zst") ? read_zstd_file(p, out) : read_raw_file(p, out);
    if (!io.ok) {
        std::fprintf(stderr, "ERROR reading %s: %s\n", p.string().c_str(), io.error.c_str());
    }
    return io.ok;
}

inline bool load_catalogs(const std::vector<std::string>& fw_paths,
                          const std::vector<std::string>& fu_paths,
                          FlywheelCatalog& fw,
                          FuseCatalog& fu,
                          Watchdog& wd) {
    std::vector<uint8_t> raw;
    std::string err;
    for (const std::string& p : fw_paths) {
        FlywheelCatalog part;
        if (!read_catalog_auto(p, raw) ||
            !deserialize_flywheel_catalog(raw.data(), raw.size(), part, &err)) {
            if (!err.empty()) std::fprintf(stderr, "ERROR %s: %s\n", p.c_str(), err.c_str());
            return false;
        }
        const uint32_t base = static_cast<uint32_t>(fw.phases.size());
        for (FlywheelRecord r : part.records) {
            r.phase_offset += base;
            fw.records.push_back(r);
        }
        fw.phases.insert(fw.phases.end(), part.phases.begin(), part.phases.end());
        if (!wd.check_host_ram_usage().ok) {
            std::fprintf(stderr, "ABORT: RAM cap exceeded loading flywheels\n");
            return false;
        }
    }
    for (const std::string& p : fu_paths) {
        FuseCatalog part;
        if (!read_catalog_auto(p, raw) ||
            !deserialize_fuse_catalog(raw.data(), raw.size(), part, &err)) {
            if (!err.empty()) std::fprintf(stderr, "ERROR %s: %s\n", p.c_str(), err.c_str());
            return false;
        }
        fu.records.insert(fu.records.end(), part.records.begin(), part.records.end());
        if (!wd.check_host_ram_usage().ok) {
            std::fprintf(stderr, "ABORT: RAM cap exceeded loading fuses\n");
            return false;
        }
    }
    return true;
}

inline void maybe_extend_fuses(FuseCatalog& fu, uint16_t finv_depth, size_t finv_top) {
    if (finv_depth == 0u || fu.records.empty()) return;
    std::vector<FuseRecord> roots;
    for (const FuseRecord& f : fu.records) {
        if (starts_with_blank_64(f.mask, f.len)) roots.push_back(f);
    }
    if (roots.size() > finv_top) {
        std::partial_sort(roots.begin(),
                          roots.begin() + static_cast<ptrdiff_t>(finv_top),
                          roots.end(),
                          [](const FuseRecord& x, const FuseRecord& y) {
                              if (x.depth_k != y.depth_k) return x.depth_k > y.depth_k;
                              return (x.clean_tricks + x.crash_tricks) >
                                     (y.clean_tricks + y.crash_tricks);
                          });
        roots.resize(finv_top);
    }
    FuseExtendOptions fo{};
    fo.max_extra_depth  = finv_depth;
    fo.max_total_output = 65536u;
    const auto ext = extend_fuse_roots_finv(roots, fo);
    std::printf("[gpu_hunt] f^-1 (+%u, %zu V_- roots) -> +%zu fuses\n",
                finv_depth, roots.size(), ext.size());
    fu.records.insert(fu.records.end(), ext.begin(), ext.end());
}

// Bridge a GPU-verified finite 50/2 seed to 26/26 using Stage A (L_fly >= 24) and Stage B Prev.
// Collects seed50, post-Pass-0 (exposing f(Delta_fly^(pa)) J - tail), and up to 4 mid-pass peaks.
inline std::vector<SolvedCandidate> bridge_verified_seed(const RankedSeed& rs,
                                                         uint32_t rs_idx,
                                                         const FlywheelRecord& fa,
                                                         uint16_t pass0_t,
                                                         const BeamConfig& bcfg) {
    std::vector<SolvedCandidate> out;
    if (rs.res.status != GameStatus::FINITE) return out;
    const uint32_t t0 = rs.res.tricks;
    const bool can_a  = bcfg.use_stage_a && (fa.len >= kStageAMinFlyLen);

    struct SubSeed { GameState64 st; uint32_t rem; uint8_t p2; };
    std::vector<SubSeed> mids;
    GameState64 cur = rs.state, post_pass{};
    uint32_t post_rem = 0u, turns = 0u;
    bool have_post = false;
    uint8_t w = 0xFFu;
    const uint32_t slack = (t0 + bcfg.max_prev_depth > bcfg.min_record_tricks)
                               ? (t0 + bcfg.max_prev_depth - bcfg.min_record_tricks) : 0u;
    const uint32_t direct_slack = (t0 > bcfg.min_record_tricks) ? (t0 - bcfg.min_record_tricks) : 0u;
    const uint32_t scan_limit = std::max<uint32_t>(
        pass0_t, std::min<uint32_t>(std::max<uint32_t>(std::max<uint32_t>(slack, direct_slack), 24u), 512u));

    for (uint32_t t = 1u; t <= scan_limit && t < t0; ++t) {
        if (!step_trick_64(cur, turns, w)) break;
        const uint32_t rem = t0 - t;
        const bool is_stage_a = can_a && (t <= pass0_t);
        if (cur.len[0] == kHandSize && cur.len[1] == kHandSize &&
            rem >= bcfg.min_record_tricks && out.size() < bcfg.max_hits_per_cand) {
            SolvedCandidate sc{};
            sc.starter_swapped = (cur.active == 1u) ? 1u : 0u;
            sc.state           = canonicalize_starter_p1(cur);
            sc.stage           = is_stage_a ? SolvedStage::STAGE_A_PEAK : SolvedStage::STAGE_B_PREV;
            sc.crash_type      = rs.crash_type;
            sc.phase_a         = rs.meta.pa;
            sc.phase_b         = rs.meta.pb;
            sc.seed_tricks     = t0;
            sc.expected_tricks = rem;
            sc.candidate_index = rs_idx;
            out.push_back(sc);
        }
        if (t == pass0_t) {
            have_post = true;
            post_pass = cur;
            post_rem  = rem;
        } else if (rem + bcfg.max_prev_depth >= bcfg.min_record_tricks && state_has_prev(cur)) {
            mids.push_back(SubSeed{cur, rem, cur.len[1]});
        }
    }
    std::sort(mids.begin(), mids.end(), [](const SubSeed& a, const SubSeed& b) {
        const int da = std::abs(static_cast<int>(a.p2) - static_cast<int>(kHandSize));
        const int db = std::abs(static_cast<int>(b.p2) - static_cast<int>(kHandSize));
        return (da != db) ? (da < db) : (a.rem > b.rem);
    });
    if (mids.size() > 6u) mids.resize(6u);

    std::vector<State91> tried;
    auto try_sub = [&](const GameState64& s, uint32_t rem) {
        if (out.size() >= bcfg.max_hits_per_cand || !state_has_prev(s)) return;
        const State91 k = pack91(s);
        if (std::find(tried.begin(), tried.end(), k) != tried.end()) return;
        tried.push_back(k);
        GameResult sr = rs.res;
        sr.tricks = rem;
        auto hits = run_prev_beam_from_verified_seed(s, sr, bcfg);
        for (SolvedCandidate& h : hits) {
            h.crash_type      = rs.crash_type;
            h.phase_a         = rs.meta.pa;
            h.phase_b         = rs.meta.pb;
            h.seed_tricks     = t0;
            h.candidate_index = rs_idx;
            out.push_back(h);
            if (out.size() >= bcfg.max_hits_per_cand) break;
        }
    };
    for (const SubSeed& ms : mids) try_sub(ms.st, ms.rem);
    if (have_post) try_sub(post_pass, post_rem);
    try_sub(rs.state, t0);
    return out;
}

} // namespace bmn::gpu_hunt
