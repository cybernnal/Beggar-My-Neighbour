#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "bmn/stitcher.hpp"

namespace bmn::detail {

struct HistGroup {
    uint8_t               hist[5] = {};
    uint64_t              key     = 0ULL;
    std::vector<uint32_t> indices;
};

using HistMap = std::unordered_map<uint64_t, size_t>;

struct BucketedResult {
    std::vector<StitchCandidate> c2;
    std::vector<StitchCandidate> c13;
    StitchStats                  stats{};

    static bool rank_better(const StitchCandidate& a, const StitchCandidate& b) {
        if (a.pre_crash != b.pre_crash) return a.pre_crash > b.pre_crash;
        if (a.depth_k != b.depth_k) return a.depth_k > b.depth_k;
        return a.fly_max_p2_len > b.fly_max_p2_len;
    }

    static void trim_vec(std::vector<StitchCandidate>& v, size_t cap) {
        if (cap == 0u) {
            v.clear();
            return;
        }
        if (v.size() > cap) {
            std::partial_sort(v.begin(),
                              v.begin() + static_cast<ptrdiff_t>(cap),
                              v.end(),
                              rank_better);
            v.resize(cap);
        }
    }

    void push(const StitchCandidate& sc, size_t cap_c2, size_t cap_c13) {
        const bool is_c2 = (sc.crash_type == static_cast<uint8_t>(CrashType::CRASH_2));
        auto&      dst   = is_c2 ? c2 : c13;
        const size_t cap = is_c2 ? cap_c2 : cap_c13;
        if (cap == 0u) return;
        dst.push_back(sc);
        if (dst.size() >= cap * 2u && dst.size() >= 1024u) {
            trim_vec(dst, cap);
        }
    }
};

inline uint32_t threshold_for_crash(uint8_t crash_type, const StitchConfig& cfg) {
    return (crash_type == static_cast<uint8_t>(CrashType::CRASH_2))
               ? cfg.min_pre_crash_c2
               : cfg.min_pre_crash_c13;
}

void run_m3_group(const FlywheelCatalog& fw,
                  const FuseCatalog& fu,
                  size_t g1_idx,
                  const std::vector<HistGroup>& fly_groups,
                  const std::vector<HistGroup>& fuse_groups,
                  const HistMap& fuse_map,
                  const StitchConfig& cfg,
                  BucketedResult& out);

} // namespace bmn::detail
