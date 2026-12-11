#include "bmn/stitcher.hpp"
#include "stitcher_internal.hpp"

#include <atomic>
#include <cstring>
#include <thread>

#include "bmn/pcore_affinity.hpp"
#include "bmn/piece_harness.hpp"
#include "bmn/watchdog.hpp"

namespace bmn {
namespace {

using detail::BucketedResult;
using detail::HistGroup;
using detail::HistMap;
using detail::threshold_for_crash;

void add_to_group(std::vector<HistGroup>& groups, HistMap& map, const uint8_t hist[5], uint32_t idx) {
    const uint64_t key = pack_hist_key(hist);
    const auto it = map.find(key);
    if (it == map.end()) {
        map.emplace(key, groups.size());
        HistGroup g{};
        std::memcpy(g.hist, hist, 5u);
        g.key = key;
        g.indices.push_back(idx);
        groups.push_back(std::move(g));
    } else {
        groups[it->second].indices.push_back(idx);
    }
}

std::vector<HistGroup> group_fuses(const FuseCatalog& fuses,
                                   const std::array<uint8_t, 5>& pool,
                                   HistMap& index_map) {
    std::vector<HistGroup> groups;
    for (uint32_t i = 0u; i < fuses.records.size(); ++i) {
        const FuseRecord& f = fuses.records[i];
        if (!hist_fits_pool(f.hist, pool) || f.crash_type < 1u || f.crash_type > 3u) continue;
        add_to_group(groups, index_map, f.hist, i);
    }
    for (HistGroup& g : groups) {
        std::sort(g.indices.begin(), g.indices.end(), [&](uint32_t a, uint32_t b) {
            const FuseRecord& fa = fuses.records[a];
            const FuseRecord& fb = fuses.records[b];
            if (fa.depth_k != fb.depth_k) return fa.depth_k > fb.depth_k;
            return (fa.clean_tricks + fa.crash_tricks) > (fb.clean_tricks + fb.crash_tricks);
        });
    }
    return groups;
}

std::vector<HistGroup> group_flywheels(const FlywheelCatalog& flywheels,
                                       const std::array<uint8_t, 5>& pool) {
    std::vector<HistGroup> groups;
    HistMap index_map;
    for (uint32_t i = 0u; i < flywheels.records.size(); ++i) {
        const FlywheelRecord& r = flywheels.records[i];
        if (r.cycle_len == 0u || !hist_fits_pool(r.hist, pool)) continue;
        add_to_group(groups, index_map, r.hist, i);
    }
    return groups;
}

void run_m2_group(const FlywheelCatalog& fw,
                  const FuseCatalog& fu,
                  const HistGroup& fg,
                  const std::vector<HistGroup>& fuse_groups,
                  const HistMap& fuse_map,
                  const StitchConfig& cfg,
                  BucketedResult& out) {
    const auto comp = hist_subtract(kPoolM2, fg.hist);
    const auto it   = fuse_map.find(pack_hist_key(comp.data()));
    if (it == fuse_map.end()) return;
    const auto& f_indices = fuse_groups[it->second].indices;

    for (uint32_t ia : fg.indices) {
        const FlywheelRecord& ra = fw.records[ia];
        for (uint32_t ifu : f_indices) {
            const FuseRecord& rf     = fu.records[ifu];
            const uint32_t    passes = static_cast<uint32_t>(rf.depth_k) + 1u;
            const uint32_t    thresh = threshold_for_crash(rf.crash_type, cfg);
            const uint32_t    base_t = rf.clean_tricks + rf.crash_tricks;
            if (static_cast<uint64_t>(passes) * ra.max_pass_tricks + base_t < thresh) {
                ++out.stats.rejected_threshold;
                continue;
            }
            uint16_t best_pa = 0u;
            const uint32_t fly_t = best_flywheel_phase(ra, fw.phases.data(), passes, best_pa);
            const uint32_t total = fly_t + base_t;
            if (total < thresh) {
                ++out.stats.rejected_threshold;
                continue;
            }
            ++out.stats.m2_matches;
            out.push(StitchCandidate{StitchKind::M2_FLY_FUSE, 2u, rf.crash_type, ra.max_p2_len,
                                     rf.depth_k, best_pa, 0u, 0u, total, ia, kInvalidCatalogIdx, ifu},
                     cfg.max_candidates_c2, cfg.max_candidates_c13);
        }
    }
}

inline void append_pile_inplace(Pile64& dst, const Pile64& src) {
    dst.mask    |= (src.mask << dst.len);
    dst.len      = static_cast<uint8_t>(dst.len + src.len);
    dst.vals    |= (src.vals << dst.valBits);
    dst.valBits  = static_cast<uint8_t>(dst.valBits + src.valBits);
}

inline void append_jack_inplace(Pile64& dst) {
    dst.mask    |= (1ULL << dst.len);
    dst.len      = static_cast<uint8_t>(dst.len + 1u);
    dst.valBits  = static_cast<uint8_t>(dst.valBits + 2u); // J val2 == 00
}

} // namespace

uint32_t best_flywheel_phase(const FlywheelRecord& rec,
                             const PhaseEntry* phases,
                             uint32_t passes,
                             uint16_t& best_phase) {
    best_phase = 0u;
    const uint32_t c = rec.cycle_len;
    if (c == 0u || passes == 0u) return 0u;
    const uint32_t full_tricks = (passes / c) * rec.cycle_tricks;
    const uint32_t rem         = passes % c;
    if (rem == 0u) return full_tricks;

    const PhaseEntry* base = phases + rec.phase_offset;
    uint32_t win = 0u;
    for (uint32_t j = 0u; j < rem; ++j) win += base[j].pass_tricks;
    uint32_t best_win = win;
    for (uint32_t p = 1u; p < c; ++p) {
        win = win - base[p - 1u].pass_tricks + base[(p + rem - 1u) % c].pass_tricks;
        if (win > best_win) {
            best_win   = win;
            best_phase = static_cast<uint16_t>(p);
        }
    }
    return full_tricks + best_win;
}

bool verify_fuse_survival_tricks(const FuseRecord& fuse, uint16_t k, uint32_t& out_tricks) {
    out_tricks = 0u;
    if (fuse.depth_k < k) return false;
    Pile64 cur = piece_to_pile64(fuse.mask, fuse.vals, fuse.len);
    for (uint16_t r = 0u; r < k; ++r) {
        const PiecePass64 pass = eval_piece_64(cur);
        if (pass.result.crash != CrashType::NONE) return false;
        out_tricks += pass.result.tricks;
        cur = pass.out_piece;
    }
    return true;
}

std::vector<StitchCandidate> stitch_catalogs(const FlywheelCatalog& flywheels,
                                             const FuseCatalog& fuses,
                                             const StitchConfig& cfg,
                                             StitchStats* out_stats,
                                             Watchdog* watchdog) {
    const PCoreTopology topo      = detect_pcore_topology();
    const uint32_t      n_threads = clamp_pcore_workers(topo, cfg.num_threads);

    HistMap fuse_map_m2, fuse_map_m3;
    std::vector<HistGroup> fly_m2, fuse_m2, fly_m3, fuse_m3;
    if (cfg.m_mode == 0u || cfg.m_mode == 2u) {
        fly_m2  = group_flywheels(flywheels, kPoolM2);
        fuse_m2 = group_fuses(fuses, kPoolM2, fuse_map_m2);
    }
    if (cfg.m_mode == 0u || cfg.m_mode == 3u) {
        fly_m3  = group_flywheels(flywheels, kPoolM3);
        fuse_m3 = group_fuses(fuses, kPoolM3, fuse_map_m3);
    }

    const size_t total_jobs = fly_m2.size() + fly_m3.size();
    std::atomic<size_t> cursor{0u};
    std::atomic<bool>   abort_ram{false};
    std::vector<BucketedResult> locals(n_threads);

    auto worker = [&](uint32_t tid) {
        pin_current_thread_to_pcore(topo, tid, n_threads);
        BucketedResult& loc = locals[tid];
        while (!abort_ram.load(std::memory_order_relaxed)) {
            const size_t job = cursor.fetch_add(1u, std::memory_order_relaxed);
            if (job >= total_jobs) break;
            if (tid == 0u && watchdog != nullptr && (job & 15u) == 0u &&
                !watchdog->check_host_ram_usage().ok) {
                abort_ram.store(true, std::memory_order_relaxed);
                break;
            }
            if (job < fly_m2.size()) {
                run_m2_group(flywheels, fuses, fly_m2[job], fuse_m2, fuse_map_m2, cfg, loc);
            } else {
                detail::run_m3_group(flywheels, fuses, job - fly_m2.size(),
                                     fly_m3, fuse_m3, fuse_map_m3, cfg, loc);
            }
        }
    };

    if (n_threads <= 1u || total_jobs <= 1u) {
        worker(0u);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        for (uint32_t t = 0u; t < n_threads; ++t) pool.emplace_back(worker, t);
        for (std::thread& th : pool) th.join();
    }

    BucketedResult merged;
    merged.stats.threads_used = n_threads;
    merged.stats.aborted_ram  = abort_ram.load(std::memory_order_relaxed);
    for (BucketedResult& loc : locals) {
        merged.stats.m2_matches         += loc.stats.m2_matches;
        merged.stats.m3_dual_fly_hits   += loc.stats.m3_dual_fly_hits;
        merged.stats.m3_dual_fuse_hits  += loc.stats.m3_dual_fuse_hits;
        merged.stats.rejected_threshold += loc.stats.rejected_threshold;
        merged.stats.rejected_delta3    += loc.stats.rejected_delta3;
        merged.c2.insert(merged.c2.end(), loc.c2.begin(), loc.c2.end());
        merged.c13.insert(merged.c13.end(), loc.c13.begin(), loc.c13.end());
    }
    BucketedResult::trim_vec(merged.c2, cfg.max_candidates_c2);
    BucketedResult::trim_vec(merged.c13, cfg.max_candidates_c13);
    std::sort(merged.c2.begin(), merged.c2.end(), BucketedResult::rank_better);
    std::sort(merged.c13.begin(), merged.c13.end(), BucketedResult::rank_better);
    if (out_stats != nullptr) *out_stats = merged.stats;

    std::vector<StitchCandidate> result;
    result.reserve(merged.c2.size() + merged.c13.size());
    result.insert(result.end(), merged.c2.begin(), merged.c2.end());
    result.insert(result.end(), merged.c13.begin(), merged.c13.end());
    return result;
}

bool build_stitched_50_2_state(const FlywheelCatalog& flywheels,
                               const FuseCatalog& fuses,
                               const StitchCandidate& cand,
                               uint16_t phase_a,
                               uint16_t phase_b,
                               GameState64& out_state) {
    if (cand.idx_a >= flywheels.records.size() || cand.idx_fuse >= fuses.records.size()) return false;
    const FlywheelRecord& ra = flywheels.records[cand.idx_a];
    const FuseRecord&     rf = fuses.records[cand.idx_fuse];
    if (ra.cycle_len == 0u || phase_a >= ra.cycle_len) return false;

    const PhaseEntry& ea = flywheels.phases[ra.phase_offset + phase_a];
    Pile64 p1 = piece_to_pile64(ea.mask, ea.vals, ra.len);
    append_jack_inplace(p1);
    if (cand.kind == StitchKind::M2_FLY_FUSE) {
        append_pile_inplace(p1, piece_to_pile64(rf.mask, rf.vals, rf.len));
        append_jack_inplace(p1);
    } else if (cand.kind == StitchKind::M3_DUAL_FLY) {
        if (cand.idx_b >= flywheels.records.size()) return false;
        const FlywheelRecord& rb = flywheels.records[cand.idx_b];
        if (rb.cycle_len == 0u || phase_b >= rb.cycle_len) return false;
        const PhaseEntry& eb = flywheels.phases[rb.phase_offset + phase_b];
        append_pile_inplace(p1, piece_to_pile64(eb.mask, eb.vals, rb.len));
        append_jack_inplace(p1);
        append_pile_inplace(p1, piece_to_pile64(rf.mask, rf.vals, rf.len));
        append_jack_inplace(p1);
    } else {
        if (cand.idx_b >= fuses.records.size()) return false;
        const FuseRecord& rf2 = fuses.records[cand.idx_b];
        append_pile_inplace(p1, piece_to_pile64(rf.mask, rf.vals, rf.len));
        append_jack_inplace(p1);
        append_pile_inplace(p1, piece_to_pile64(rf2.mask, rf2.vals, rf2.len));
        append_jack_inplace(p1);
    }
    p1.len = static_cast<uint8_t>(p1.len + 1u); // Trailing '-'
    if (p1.len != 50u) return false;

    CardCounts total = piece_hist_64(p1.mask, p1.vals, p1.len);
    total.c[0] = static_cast<uint8_t>(total.c[0] + 1u);
    total.c[1] = static_cast<uint8_t>(total.c[1] + 1u);
    if (!total.is_full_deck()) return false;

    out_state = GameState64{{p1.mask, 1ULL}, {p1.vals, 0ULL}, {p1.len, 2u}, {p1.valBits, 2u}, 0u};
    assert_state_invariants_64(out_state);
    return true;
}

} // namespace bmn
