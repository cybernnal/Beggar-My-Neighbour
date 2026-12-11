#include "stitcher_internal.hpp"

namespace bmn::detail {
namespace {

void run_m3_dual_fly(const FlywheelCatalog& fw,
                     const FuseCatalog& fu,
                     size_t g1_idx,
                     const std::array<uint8_t, 5>& rem1,
                     const std::vector<HistGroup>& fly_groups,
                     const std::vector<HistGroup>& fuse_groups,
                     const HistMap& fuse_map,
                     const StitchConfig& cfg,
                     BucketedResult& out) {
    const HistGroup& g1 = fly_groups[g1_idx];
    for (size_t g2_idx = g1_idx; g2_idx < fly_groups.size(); ++g2_idx) {
        const HistGroup& g2 = fly_groups[g2_idx];
        if (!hist_fits_pool(g2.hist, rem1)) continue;
        const auto comp = hist_subtract(rem1, g2.hist);
        const auto it   = fuse_map.find(pack_hist_key(comp.data()));
        if (it == fuse_map.end()) continue;
        const auto& f_indices = fuse_groups[it->second].indices;

        for (size_t pa = 0u; pa < g1.indices.size(); ++pa) {
            const uint32_t ia       = g1.indices[pa];
            const size_t   pb_start = (g1_idx == g2_idx) ? pa : 0u;
            for (size_t pb = pb_start; pb < g2.indices.size(); ++pb) {
                const uint32_t ib = g2.indices[pb];
                // Place longer flywheel in slot A so L_flyA >= 24 enables Stage A peak scans.
                const uint32_t sa = (fw.records[ia].len >= fw.records[ib].len) ? ia : ib;
                const uint32_t sb = (sa == ia) ? ib : ia;
                const FlywheelRecord& ra = fw.records[sa];
                const FlywheelRecord& rb = fw.records[sb];
                const uint64_t sum_max =
                    static_cast<uint64_t>(ra.max_pass_tricks) + rb.max_pass_tricks;

                for (uint32_t ifu : f_indices) {
                    const FuseRecord& rf     = fu.records[ifu];
                    const uint32_t    passes = static_cast<uint32_t>(rf.depth_k) + 1u;
                    const uint32_t    thresh = threshold_for_crash(rf.crash_type, cfg);
                    const uint32_t    base_t = rf.clean_tricks + rf.crash_tricks;
                    if (static_cast<uint64_t>(passes) * sum_max + base_t < thresh) {
                        ++out.stats.rejected_threshold;
                        continue;
                    }
                    uint16_t best_pa = 0u;
                    uint16_t best_pb = 0u;
                    const uint32_t ta = best_flywheel_phase(ra, fw.phases.data(), passes, best_pa);
                    const uint32_t tb = best_flywheel_phase(rb, fw.phases.data(), passes, best_pb);
                    const uint32_t total = ta + tb + base_t;
                    if (total < thresh) {
                        ++out.stats.rejected_threshold;
                        continue;
                    }
                    ++out.stats.m3_dual_fly_hits;
                    out.push(StitchCandidate{StitchKind::M3_DUAL_FLY, 3u, rf.crash_type,
                                             ra.max_p2_len, rf.depth_k, best_pa, best_pb, 0u,
                                             total, sa, sb, ifu},
                             cfg.max_candidates_c2, cfg.max_candidates_c13);
                }
            }
        }
    }
}

void run_m3_dual_fuse(const FlywheelCatalog& fw,
                      const FuseCatalog& fu,
                      const HistGroup& g1,
                      const std::array<uint8_t, 5>& rem1,
                      const std::vector<HistGroup>& fuse_groups,
                      const HistMap& fuse_map,
                      const StitchConfig& cfg,
                      BucketedResult& out) {
    // Delta_3 executes every round and MUST be verified to survive >= depth(Fuse1) clean passes.
    for (const HistGroup& gf1 : fuse_groups) {
        if (!hist_fits_pool(gf1.hist, rem1)) continue;
        const auto comp = hist_subtract(rem1, gf1.hist);
        const auto it2  = fuse_map.find(pack_hist_key(comp.data()));
        if (it2 == fuse_map.end()) continue;
        const auto& f2_indices = fuse_groups[it2->second].indices;

        for (uint32_t ia : g1.indices) {
            const FlywheelRecord& ra = fw.records[ia];
            for (uint32_t if1 : gf1.indices) {
                const FuseRecord& rf1    = fu.records[if1];
                const uint32_t    passes = static_cast<uint32_t>(rf1.depth_k) + 1u;
                const uint32_t    thresh = threshold_for_crash(rf1.crash_type, cfg);
                const uint32_t    base_t = rf1.clean_tricks + rf1.crash_tricks;
                for (uint32_t if2 : f2_indices) {
                    const FuseRecord& rf2 = fu.records[if2];
                    if (rf2.depth_k < rf1.depth_k) {
                        ++out.stats.rejected_delta3;
                        break; // Bucket is sorted descending by depth_k
                    }
                    const uint64_t ub =
                        static_cast<uint64_t>(passes) * ra.max_pass_tricks + base_t + rf2.clean_tricks;
                    if (ub < thresh) {
                        ++out.stats.rejected_threshold;
                        continue;
                    }
                    uint32_t f2_tricks = 0u;
                    if (!verify_fuse_survival_tricks(rf2, rf1.depth_k, f2_tricks)) {
                        ++out.stats.rejected_delta3;
                        continue;
                    }
                    uint16_t best_pa = 0u;
                    const uint32_t ta = best_flywheel_phase(ra, fw.phases.data(), passes, best_pa);
                    const uint32_t total = ta + base_t + f2_tricks;
                    if (total < thresh) {
                        ++out.stats.rejected_threshold;
                        continue;
                    }
                    ++out.stats.m3_dual_fuse_hits;
                    out.push(StitchCandidate{StitchKind::M3_FLY_DUAL_FUSE, 3u, rf1.crash_type,
                                             ra.max_p2_len, rf1.depth_k, best_pa, 0u, 0u,
                                             total, ia, if2, if1},
                             cfg.max_candidates_c2, cfg.max_candidates_c13);
                }
            }
        }
    }
}

} // namespace

void run_m3_group(const FlywheelCatalog& fw,
                  const FuseCatalog& fu,
                  size_t g1_idx,
                  const std::vector<HistGroup>& fly_groups,
                  const std::vector<HistGroup>& fuse_groups,
                  const HistMap& fuse_map,
                  const StitchConfig& cfg,
                  BucketedResult& out) {
    const auto rem1 = hist_subtract(kPoolM3, fly_groups[g1_idx].hist);
    run_m3_dual_fly(fw, fu, g1_idx, rem1, fly_groups, fuse_groups, fuse_map, cfg, out);
    if (cfg.enable_m3_dual_fuse) {
        run_m3_dual_fuse(fw, fu, fly_groups[g1_idx], rem1, fuse_groups, fuse_map, cfg, out);
    }
}

} // namespace bmn::detail
