#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "bmn/catalog_fmt.hpp"
#include "bmn/lehmer.cuh"
#include "bmn/lut625.cuh"
#include "bmn/piece_harness.hpp"
#include "bmn/types.hpp"
#include "bmn/watchdog.hpp"
#include "bmn/zstd_io.hpp"

namespace bmn::step2 {

enum HitKind : uint8_t { HIT_FLYWHEEL = 1u, HIT_FUSE = 2u, HIT_LONG_WALK = 3u };

struct Step2Hit {
    uint32_t mask, vals, clean_tricks;
    uint16_t depth_k, crash_tricks;
    uint8_t  kind, crash_type;
    uint16_t pad;
};

inline constexpr uint32_t kEdgeTerminalBit = 0x80000000u;
inline constexpr uint32_t kMaxCycleSave    = 4096u;

struct WalkLaunchCfg {
    uint64_t  start_idx, slice_count, stride;
    uint32_t  max_depth;
    uint16_t  min_fuse_depth;
    uint32_t  min_fuse_tricks, hit_cap;
    uint64_t* d_memo_keys;
    uint64_t* d_memo_vals;
    uint32_t  memo_mask;
    unsigned long long* d_cursor;
    Step2Hit* d_hits;
    uint32_t* d_hit_count;
};

uint32_t persistent_warp_count();
uint32_t compiled_maxrreg();
bool upload_lut625(const Lut625Entry table[kLut625Entries]);
bool upload_lehmer_params(const VmmLehmerParams& params);
bool launch_regime_a_slice(uint64_t start_rank, uint32_t slice_count, unsigned long long* d_cursor,
                           uint32_t* d_edge, uint16_t* d_tricks, float& elapsed_ms);
bool launch_walk_slice(const WalkLaunchCfg& cfg, float& elapsed_ms);

struct FullFly {
    FlywheelRecord          rec;
    std::vector<PhaseEntry> phases;
};

struct TupleBucket {
    std::vector<FullFly>    flies;
    std::vector<FuseRecord> fuses2;
    std::vector<FuseRecord> fuses13;
};

using CatalogMap = std::unordered_map<uint64_t, TupleBucket>;

inline uint64_t piece_key32(uint32_t m, uint32_t v) {
    return (static_cast<uint64_t>(v) << 32u) | static_cast<uint64_t>(m);
}

// Re-verify a GPU flywheel hit with eval_piece_64, canonicalize phase[0], and populate all C phases.
inline bool replay_flywheel_64(const CardCounts& h, uint32_t m, uint32_t v,
                               FullFly& out, uint64_t& canon_key) {
    const uint8_t L = h.total();
    const uint8_t vb = static_cast<uint8_t>(h.courts() * 2u);
    std::unordered_map<uint64_t, uint32_t> pos;
    std::vector<PhaseEntry> trail;
    std::vector<uint8_t> p2s;
    Pile64 cur{m, v, L, vb};

    for (uint32_t step = 0u; step < kMaxCycleSave * 2u; ++step) {
        const uint64_t k = piece_key32(static_cast<uint32_t>(cur.mask), static_cast<uint32_t>(cur.vals));
        const auto it = pos.find(k);
        if (it != pos.end()) {
            const uint32_t s = it->second;
            const uint32_t c = static_cast<uint32_t>(trail.size()) - s;
            if (c == 0u || c > kMaxCycleSave) return false;
            uint32_t best = 0u;
            canon_key = piece_key32(static_cast<uint32_t>(trail[s].mask), trail[s].vals);
            for (uint32_t i = 1u; i < c; ++i) {
                const uint64_t ck = piece_key32(static_cast<uint32_t>(trail[s + i].mask), trail[s + i].vals);
                if (ck < canon_key) { canon_key = ck; best = i; }
            }
            out = FullFly{};
            std::memcpy(out.rec.hist, h.c, 5);
            out.rec.len = L;
            out.rec.cycle_len = static_cast<uint16_t>(c);
            out.rec.min_pass_tricks = 0xFFFFu;
            out.phases.reserve(c);
            for (uint32_t i = 0u; i < c; ++i) {
                const uint32_t idx = s + (best + i) % c;
                const PhaseEntry& pe = trail[idx];
                out.phases.push_back(pe);
                out.rec.cycle_tricks += pe.pass_tricks;
                out.rec.cycle_turns  += pe.pass_turns;
                out.rec.min_pass_tricks = std::min(out.rec.min_pass_tricks, pe.pass_tricks);
                out.rec.max_pass_tricks = std::max(out.rec.max_pass_tricks, pe.pass_tricks);
                out.rec.max_p2_len      = std::max(out.rec.max_p2_len, p2s[idx]);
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

// Re-verify a GPU fuse root with eval_piece_64 to collect exact depth, crash subtype, tricks & turns.
inline bool replay_fuse_64(const CardCounts& h, uint32_t m, uint32_t v,
                           uint32_t max_steps, FuseRecord& out) {
    const uint8_t L = h.total();
    const uint8_t vb = static_cast<uint8_t>(h.courts() * 2u);
    Pile64 cur{m, v, L, vb};
    uint32_t clean_t = 0u, clean_n = 0u;
    for (uint32_t d = 0u; d <= max_steps; ++d) {
        const PiecePass64 pp = eval_piece_64(cur);
        if (pp.result.crash != CrashType::NONE) {
            out = FuseRecord{};
            out.mask = m;
            out.vals = v;
            std::memcpy(out.hist, h.c, 5);
            out.len = L;
            out.crash_type = static_cast<uint8_t>(pp.result.crash);
            out.flags = is_vmm_piece_64(m, L) ? kFuseFlagVmm : 0u;
            out.depth_k = static_cast<uint16_t>(std::min(d, 65535u));
            out.crash_tricks = static_cast<uint16_t>(std::min(pp.result.tricks, 65535u));
            out.clean_tricks = clean_t;
            out.clean_turns = clean_n;
            out.crash_turns = static_cast<uint16_t>(std::min(pp.result.turns, 65535u));
            return true;
        }
        clean_t += pp.result.tricks;
        clean_n += pp.result.turns;
        cur = pp.out_piece;
    }
    return false;
}

inline void prune_bucket(TupleBucket& b, uint32_t top_fly, uint32_t top_fuse) {
    if (b.flies.size() > top_fly + 8u) {
        auto avg = [](const FullFly& f) {
            return static_cast<double>(f.rec.cycle_tricks) / std::max<uint16_t>(1u, f.rec.cycle_len);
        };
        std::sort(b.flies.begin(), b.flies.end(), [&](const FullFly& a, const FullFly& x) {
            return avg(a) > avg(x);
        });
        std::vector<FullFly> keep(b.flies.begin(), b.flies.begin() + top_fly);
        std::vector<FullFly> rest(b.flies.begin() + top_fly, b.flies.end());
        std::sort(rest.begin(), rest.end(), [&](const FullFly& a, const FullFly& x) {
            return a.rec.max_p2_len != x.rec.max_p2_len ? a.rec.max_p2_len > x.rec.max_p2_len
                                                        : a.rec.cycle_len > x.rec.cycle_len;
        });
        const size_t extra = std::min<size_t>(8u, rest.size());
        keep.insert(keep.end(), std::make_move_iterator(rest.begin()),
                    std::make_move_iterator(rest.begin() + extra));
        b.flies.swap(keep);
    }
    auto trim_f = [&](std::vector<FuseRecord>& v) {
        std::sort(v.begin(), v.end(), [](const FuseRecord& a, const FuseRecord& x) {
            return a.mask != x.mask ? a.mask < x.mask : a.vals < x.vals;
        });
        v.erase(std::unique(v.begin(), v.end(), [](const FuseRecord& a, const FuseRecord& x) {
            return a.mask == x.mask && a.vals == x.vals;
        }), v.end());
        if (v.size() <= top_fuse + 4u) return;
        std::sort(v.begin(), v.end(), [](const FuseRecord& a, const FuseRecord& x) {
            return a.depth_k != x.depth_k ? a.depth_k > x.depth_k
                : (a.clean_tricks + a.crash_tricks) > (x.clean_tricks + x.crash_tricks);
        });
        std::vector<FuseRecord> keep(v.begin(), v.begin() + top_fuse);
        std::sort(v.begin() + top_fuse, v.end(), [](const FuseRecord& a, const FuseRecord& x) {
            return (a.clean_tricks + a.crash_tricks) > (x.clean_tricks + x.crash_tricks);
        });
        keep.insert(keep.end(), v.begin() + top_fuse, v.begin() + top_fuse + 4u);
        v.swap(keep);
    };
    trim_f(b.fuses2);
    trim_f(b.fuses13);
}

inline bool save_catalogs(const std::filesystem::path& dir, const CatalogMap& db, Watchdog& wd) {
    FlywheelCatalog fc{};
    FuseCatalog uc{};
    for (const auto& [hk, b] : db) {
        (void)hk;
        for (const auto& f : b.flies) {
            FlywheelRecord r = f.rec;
            r.phase_offset = static_cast<uint32_t>(fc.phases.size());
            fc.records.push_back(r);
            fc.phases.insert(fc.phases.end(), f.phases.begin(), f.phases.end());
        }
        uc.records.insert(uc.records.end(), b.fuses2.begin(), b.fuses2.end());
        uc.records.insert(uc.records.end(), b.fuses13.begin(), b.fuses13.end());
    }
    const auto fb = serialize_flywheel_catalog(fc);
    const auto ub = serialize_fuse_catalog(uc);
    const auto r1 = write_zstd_atomic(dir / "flywheels.cat.zst", fb.data(), fb.size(), kDefaultZstdLevel, &wd);
    const auto r2 = write_zstd_atomic(dir / "fuses.cat.zst", ub.data(), ub.size(), kDefaultZstdLevel, &wd);
    if (!r1.ok || !r2.ok) {
        std::fprintf(stderr, "[Step2] Catalog write failed: %s / %s\n", r1.error.c_str(), r2.error.c_str());
        return false;
    }
    std::printf("[Step2] Saved %zu flywheels (%zu phases, %.2f MiB) & %zu fuses (%.2f MiB) -> %s\n",
                fc.records.size(), fc.phases.size(), r1.bytes_on_disk / 1048576.0,
                uc.records.size(), r2.bytes_on_disk / 1048576.0, dir.string().c_str());
    return true;
}

inline bool load_catalogs(const std::filesystem::path& dir, CatalogMap& db,
                          std::unordered_set<uint64_t>& seen_fly) {
    std::vector<uint8_t> fb, ub;
    FlywheelCatalog fc;
    FuseCatalog uc;
    if (!read_zstd_file(dir / "flywheels.cat.zst", fb).ok ||
        !deserialize_flywheel_catalog(fb.data(), fb.size(), fc)) return false;
    if (!read_zstd_file(dir / "fuses.cat.zst", ub).ok ||
        !deserialize_fuse_catalog(ub.data(), ub.size(), uc)) return false;
    for (const auto& r : fc.records) {
        FullFly ff{r, {fc.phases.begin() + r.phase_offset, fc.phases.begin() + r.phase_offset + r.cycle_len}};
        seen_fly.insert(piece_key32(static_cast<uint32_t>(ff.phases[0].mask), ff.phases[0].vals)
                        ^ (static_cast<uint64_t>(r.len) << 59u));
        db[pack_hist_key(r.hist)].flies.push_back(std::move(ff));
    }
    for (const auto& u : uc.records) {
        auto& dst = (u.crash_type == 2u) ? db[pack_hist_key(u.hist)].fuses2 : db[pack_hist_key(u.hist)].fuses13;
        dst.push_back(u);
    }
    return true;
}

// Generate prioritized m=3 (c1=0) and complement-paired m=2 (sum = 34-,1J,4Q,4K,4A) tuples.
inline std::vector<CardCounts> generate_tuples(uint64_t regime_a_max, uint32_t tier_mode) {
    std::vector<CardCounts> t0, t1, t2;
    for (uint8_t c1 = 0; c1 <= 1; ++c1)
    for (uint8_t c2 = 0; c2 <= 4; ++c2)
    for (uint8_t c3 = 0; c3 <= 4; ++c3)
    for (uint8_t c4 = 0; c4 <= 4; ++c4)
    for (uint8_t c0 = 2; c0 <= 29; ++c0) {
        const CardCounts cc{{c0, c1, c2, c3, c4}};
        const uint8_t L = cc.total(), crt = cc.courts();
        if (L > kStep2MaxLen32 || crt > (c1 ? 13u : 12u)) continue;
        const uint64_t n = make_vmm_lehmer_params(cc).total_vmm;
        if (n <= 100000ULL) t0.push_back(cc);
        else if (n <= regime_a_max && crt >= 2u) t1.push_back(cc);
        else if (L >= 18u && crt >= 4u) t2.push_back(cc);
    }
    auto dens = [](const CardCounts& c, double target) {
        return std::abs(static_cast<double>(c.courts()) / c.total() - target);
    };
    std::sort(t0.begin(), t0.end(), [](const auto& a, const auto& b) { return a.total() < b.total(); });
    std::sort(t1.begin(), t1.end(), [&](const auto& a, const auto& b) { return dens(a, 0.30) < dens(b, 0.30); });
    auto pen = [](const CardCounts& c) { return c.c[4] * 4 + c.c[3] * 3 + c.c[2] * 2 + c.c[1]; };
    std::sort(t2.begin(), t2.end(), [&](const auto& a, const auto& b) {
        return (tier_mode == 3u) ? (pen(a) != pen(b) ? pen(a) > pen(b) : a.total() > b.total())
                                 : (dens(a, 0.285) < dens(b, 0.285));
    });

    std::vector<CardCounts> out;
    std::unordered_set<uint64_t> used;
    auto push_if = [&](const CardCounts& cc) {
        const uint8_t L = cc.total();
        if (L < 2u || L > kStep2MaxLen32 || cc.c[0] < 2u || cc.c[0] > 34u || cc.c[1] > 1u ||
            cc.c[2] > 4u || cc.c[3] > 4u || cc.c[4] > 4u || cc.courts() > (cc.c[1] ? 13u : 12u)) return;
        if (used.insert(pack_hist_key(cc.c)).second) out.push_back(cc);
    };
    if (tier_mode == 0u || tier_mode == 1u) {
        for (const auto& c : t0) push_if(c);
        for (const auto& c : t1) push_if(c);
    }
    if (tier_mode == 0u || tier_mode >= 2u) {
        for (const auto& c : t2) {
            push_if(c);
            const CardCounts comp{{uint8_t(34u - c.c[0]), uint8_t(1u - c.c[1]), uint8_t(4u - c.c[2]),
                                   uint8_t(4u - c.c[3]), uint8_t(4u - c.c[4])}};
            push_if(comp);
        }
    }
    return out;
}

} // namespace bmn::step2
