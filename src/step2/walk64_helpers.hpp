#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "bmn/catalog_fmt.hpp"
#include "bmn/piece_harness.hpp"
#include "bmn/types.hpp"
#include "bmn/zstd_io.hpp"

namespace bmn::walk64 {

inline constexpr uint32_t kMaxCycleSave = 4096u;

struct PieceKey64 {
    uint64_t mask;
    uint32_t vals;
    uint8_t  len;
    bool operator==(const PieceKey64& o) const {
        return mask == o.mask && vals == o.vals && len == o.len;
    }
};

struct PieceKey64Hash {
    size_t operator()(const PieceKey64& k) const {
        uint64_t h = k.mask ^ (static_cast<uint64_t>(k.vals) * 0x9E3779B97F4A7C15ULL)
                   ^ (static_cast<uint64_t>(k.len) << 56u);
        h ^= h >> 33u;
        h *= 0xFF51AFD7ED558CCDULL;
        return static_cast<size_t>(h ^ (h >> 33u));
    }
};

using Key64Set = std::unordered_set<PieceKey64, PieceKey64Hash>;

inline uint32_t pack_base_vals(const CardCounts& h) {
    uint32_t v = 0u, vb = 0u;
    for (uint32_t c = 1u; c <= 4u; ++c) {
        for (uint8_t k = 0u; k < h.c[c]; ++k) {
            v |= ((c - 1u) << vb);
            vb += 2u;
        }
    }
    return v;
}

inline bool replay_fly_64(const CardCounts& h, uint64_t m, uint32_t v,
                          FlywheelRecord& rec, std::vector<PhaseEntry>& phases,
                          PieceKey64& canon) {
    const uint8_t L = h.total(), vb = static_cast<uint8_t>(h.courts() * 2u);
    std::unordered_map<PieceKey64, uint32_t, PieceKey64Hash> pos;
    std::vector<PhaseEntry> trail;
    std::vector<uint8_t> p2s;
    Pile64 cur{m, v, L, vb};
    for (uint32_t step = 0u; step < kMaxCycleSave * 2u; ++step) {
        const PieceKey64 k{cur.mask, static_cast<uint32_t>(cur.vals), L};
        if (const auto it = pos.find(k); it != pos.end()) {
            const uint32_t s = it->second, c = static_cast<uint32_t>(trail.size()) - s;
            if (c == 0u || c > kMaxCycleSave) return false;
            uint32_t best = 0u;
            for (uint32_t i = 1u; i < c; ++i) {
                const auto& a = trail[s + i];
                const auto& b = trail[s + best];
                if (a.mask < b.mask || (a.mask == b.mask && a.vals < b.vals)) best = i;
            }
            canon = PieceKey64{trail[s + best].mask, trail[s + best].vals, L};
            rec = FlywheelRecord{};
            std::memcpy(rec.hist, h.c, 5);
            rec.len = L;
            rec.cycle_len = static_cast<uint16_t>(c);
            rec.min_pass_tricks = 0xFFFFu;
            phases.clear();
            phases.reserve(c);
            for (uint32_t i = 0u; i < c; ++i) {
                const uint32_t idx = s + (best + i) % c;
                phases.push_back(trail[idx]);
                rec.cycle_tricks += trail[idx].pass_tricks;
                rec.cycle_turns  += trail[idx].pass_turns;
                rec.min_pass_tricks = std::min(rec.min_pass_tricks, trail[idx].pass_tricks);
                rec.max_pass_tricks = std::max(rec.max_pass_tricks, trail[idx].pass_tricks);
                rec.max_p2_len      = std::max(rec.max_p2_len, p2s[idx]);
            }
            return true;
        }
        pos.emplace(k, step);
        const PiecePass64 pp = eval_piece_64(cur);
        if (pp.result.crash != CrashType::NONE) return false;
        trail.push_back(PhaseEntry{cur.mask, static_cast<uint32_t>(cur.vals),
                                   static_cast<uint16_t>(std::min(pp.result.tricks, 65535u)),
                                   static_cast<uint16_t>(std::min(pp.result.turns, 65535u))});
        p2s.push_back(pp.max_p2_len);
        cur = pp.out_piece;
    }
    return false;
}

inline bool replay_fuse_64_full(const CardCounts& h, uint64_t m, uint32_t v, FuseRecord& out) {
    const uint8_t L = h.total(), vb = static_cast<uint8_t>(h.courts() * 2u);
    Pile64 cur{m, v, L, vb};
    uint32_t ct = 0u, cn = 0u;
    for (uint32_t d = 0u; d <= 65534u; ++d) {
        const PiecePass64 pp = eval_piece_64(cur);
        if (pp.result.crash != CrashType::NONE) {
            out = FuseRecord{};
            out.mask = m;
            out.vals = v;
            std::memcpy(out.hist, h.c, 5);
            out.len = L;
            out.crash_type = static_cast<uint8_t>(pp.result.crash);
            out.flags = is_vmm_piece_64(m, L) ? kFuseFlagVmm : 0u;
            out.depth_k = static_cast<uint16_t>(d);
            out.crash_tricks = static_cast<uint16_t>(std::min(pp.result.tricks, 65535u));
            out.clean_tricks = ct;
            out.clean_turns = cn;
            out.crash_turns = static_cast<uint16_t>(std::min(pp.result.turns, 65535u));
            return true;
        }
        ct += pp.result.tricks;
        cn += pp.result.turns;
        cur = pp.out_piece;
    }
    return false;
}

inline std::vector<std::pair<uint32_t, CardCounts>> load_and_rank_tuples(
    const std::filesystem::path& out_dir, bool merge_out, uint32_t min_len, uint32_t max_len,
    FlywheelCatalog& fc, FuseCatalog& uc, Key64Set& seen_fly, Key64Set& seen_fu) {
    std::unordered_map<uint64_t, uint32_t> comp_score;
    if (merge_out) {
        std::vector<uint8_t> fb, ub;
        if (read_zstd_file(out_dir / "flywheels.cat.zst", fb).ok &&
            deserialize_flywheel_catalog(fb.data(), fb.size(), fc)) {
            for (const auto& r : fc.records) {
                const auto& p0 = fc.phases[r.phase_offset];
                seen_fly.insert(PieceKey64{p0.mask, p0.vals, r.len});
                comp_score[pack_hist_key(r.hist)] += 10u + r.cycle_tricks / std::max<uint16_t>(1u, r.cycle_len);
            }
        }
        if (read_zstd_file(out_dir / "fuses.cat.zst", ub).ok &&
            deserialize_fuse_catalog(ub.data(), ub.size(), uc)) {
            for (const auto& f : uc.records) {
                seen_fu.insert(PieceKey64{f.mask, f.vals, f.len});
                auto& sc = comp_score[pack_hist_key(f.hist)];
                sc = std::max(sc, static_cast<uint32_t>(f.depth_k) * 50u + f.clean_tricks);
            }
        }
    }
    std::vector<std::pair<uint32_t, CardCounts>> tuples;
    for (uint8_t c1 = 0; c1 <= 1; ++c1)
    for (uint8_t c2 = 0; c2 <= 4; ++c2)
    for (uint8_t c3 = 0; c3 <= 4; ++c3)
    for (uint8_t c4 = 0; c4 <= 4; ++c4)
    for (uint8_t c0 = 2; c0 <= 32; ++c0) {
        const CardCounts cc{{c0, c1, c2, c3, c4}};
        const uint8_t L = cc.total(), crt = cc.courts();
        if (L < min_len || L > max_len || crt < 4u || crt > 13u) continue;
        const uint8_t comp[5] = {uint8_t(34u - c0), uint8_t(1u - c1), uint8_t(4u - c2),
                                 uint8_t(4u - c3), uint8_t(4u - c4)};
        if (comp[0] < 2u) continue;
        const auto it = comp_score.find(pack_hist_key(comp));
        const uint32_t sc = (it != comp_score.end() ? it->second : 0u) + crt * 8u + c4 * 4u + c3 * 2u;
        tuples.emplace_back(sc, cc);
    }
    std::sort(tuples.begin(), tuples.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    return tuples;
}

} // namespace bmn::walk64
