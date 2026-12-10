#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/ref_sim.hpp"
#include "bmn/types.hpp"
#include "bmn/watchdog.hpp"
#include "bmn/zstd_io.hpp"

namespace bmn::sa {

inline constexpr uint32_t kSaChains   = 24u * 8u * 128u;
inline constexpr uint32_t kPeakCap    = 131072u;
inline constexpr size_t   kMaxArchive = 1024u;
inline constexpr float    kTargetMs   = 450.0f; // Inside 250-750 ms WDDM TDR window

struct SaChainState {
    uint64_t cur_mask, best_mask;
    uint32_t cur_vals, best_vals, cur_tricks, cur_turns, best_tricks, best_turns;
    uint32_t rng;
    float    temp;
    uint32_t stale_slices, pad;
};

struct SaPeakHit {
    uint64_t mask;
    uint32_t vals, tricks, turns, pad;
};

struct SaSliceCfg {
    SaChainState* d_chains;
    SaPeakHit*    d_peaks;
    uint32_t*     d_peak_count;
    uint32_t      peak_cap, steps_per_chain, export_min_tricks, fast_cutoff, max_tricks;
};

bool launch_sa_slice(const SaSliceCfg& cfg, float& elapsed_ms);

struct DealKey {
    uint64_t mask;
    uint32_t vals;
    bool operator==(const DealKey& o) const { return mask == o.mask && vals == o.vals; }
};

struct DealKeyHash {
    size_t operator()(const DealKey& k) const {
        uint64_t h = k.mask ^ (static_cast<uint64_t>(k.vals) * 0x9E3779B97F4A7C15ULL);
        h ^= h >> 33u;
        h *= 0xFF51AFD7ED558CCDULL;
        return static_cast<size_t>(h ^ (h >> 33u));
    }
};

using DealKeySet = std::unordered_set<DealKey, DealKeyHash>;

struct Deal26 {
    uint64_t mask   = 0ULL;
    uint32_t vals   = 0u;
    uint32_t tricks = 0u;
    uint32_t turns  = 0u;
};

struct SaCliCfg {
    std::filesystem::path out_path = "logs/sa_peaks.txt";
    std::string           seed_file;
    uint32_t              budget_sec   = 300u;
    uint32_t              export_min   = 750u;
    uint32_t              stale_limit  = 2u;
    uint32_t              reseed_pool  = 64u;
    uint32_t              seed_pct     = 50u;
    bool                  seed_pct_set = false;
    float                 t_min        = 0.2f;
    float                 t_max        = 14.0f;
    uint64_t              rng_seed     = 0xB4195A20260001ULL;
};

inline SaCliCfg parse_sa_cli(int argc, char** argv) {
    SaCliCfg cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nu = [&]() { return (i + 1 < argc) ? std::strtoull(argv[++i], nullptr, 10) : 0ULL; };
        if (a == "--out" && i + 1 < argc) cfg.out_path = argv[++i];
        else if (a == "--seed-file" && i + 1 < argc) cfg.seed_file = argv[++i];
        else if (a == "--budget-sec") cfg.budget_sec = static_cast<uint32_t>(nu());
        else if (a == "--min-tricks") cfg.export_min = static_cast<uint32_t>(nu());
        else if (a == "--stale-limit") cfg.stale_limit = static_cast<uint32_t>(nu());
        else if (a == "--reseed-pool") cfg.reseed_pool = std::max<uint32_t>(1u, static_cast<uint32_t>(nu()));
        else if (a == "--seed-pct") {
            cfg.seed_pct = std::min<uint32_t>(100u, static_cast<uint32_t>(nu()));
            cfg.seed_pct_set = true;
        } else if (a == "--t-min" && i + 1 < argc) cfg.t_min = std::strtof(argv[++i], nullptr);
        else if (a == "--t-max" && i + 1 < argc) cfg.t_max = std::strtof(argv[++i], nullptr);
        else if (a == "--seed") cfg.rng_seed = nu();
    }
    if (!cfg.seed_pct_set && cfg.seed_file.empty()) cfg.seed_pct = 50u;
    return cfg;
}

inline GameState64 host_unpack_26(uint64_t mask, uint32_t vals) {
    const uint64_t m0 = mask & ((1ULL << 26u) - 1ULL), m1 = mask >> 26u;
    const uint32_t vb0 = popcount64(m0) * 2u;
    GameState64 s{};
    s.mask[0]    = m0;
    s.mask[1]    = m1;
    s.vals[0]    = static_cast<uint64_t>(vals) & ((1ULL << vb0) - 1ULL);
    s.vals[1]    = static_cast<uint64_t>(vals) >> vb0;
    s.len[0]     = 26u;
    s.len[1]     = 26u;
    s.valBits[0] = static_cast<uint8_t>(vb0);
    s.valBits[1] = static_cast<uint8_t>(32u - vb0);
    return s;
}

inline bool host_valid_26(uint64_t mask, uint32_t vals) {
    if ((mask >> 52u) != 0ULL || popcount64(mask) != 16u) return false;
    uint32_t cnt[4] = {};
    for (uint32_t i = 0u; i < 16u; ++i) ++cnt[(vals >> (i * 2u)) & 3u];
    return cnt[0] == 4u && cnt[1] == 4u && cnt[2] == 4u && cnt[3] == 4u;
}

inline std::string format_hand_26(uint64_t m, uint64_t v) {
    std::string s(26, '-');
    for (uint32_t i = 0u; i < 26u; ++i) {
        if (((m >> i) & 1ULL) != 0ULL) {
            s[i] = card_to_char(card_from_val2(static_cast<uint8_t>(v & 3ULL)));
            v >>= 2u;
        }
    }
    return s;
}

inline std::string format_deal_26(const Deal26& d) {
    const GameState64 s = host_unpack_26(d.mask, d.vals);
    return format_hand_26(s.mask[0], s.vals[0]) + " " + format_hand_26(s.mask[1], s.vals[1]);
}

inline void random_deal_26(std::mt19937_64& rng, uint64_t& mask, uint32_t& vals) {
    std::vector<Card> d;
    d.reserve(52);
    d.insert(d.end(), 36, Card::BLANK);
    d.insert(d.end(), 4, Card::JACK);
    d.insert(d.end(), 4, Card::QUEEN);
    d.insert(d.end(), 4, Card::KING);
    d.insert(d.end(), 4, Card::ACE);
    std::shuffle(d.begin(), d.end(), rng);
    mask = 0ULL;
    vals = 0u;
    uint32_t vb = 0u;
    for (uint32_t i = 0u; i < 52u; ++i) {
        if (is_court(d[i])) {
            mask |= 1ULL << i;
            vals |= static_cast<uint32_t>(court_val2(d[i])) << vb;
            vb += 2u;
        }
    }
}

inline uint32_t pick_kick_count(std::mt19937_64& rng) {
    const uint32_t r = static_cast<uint32_t>(rng() % 10u);
    if (r < 4u) return 1u;
    if (r < 7u) return 2u;
    if (r < 9u) return 3u;
    return 4u;
}

// Histogram-exact host perturbation (court value swap, short local slide, or global bit slide).
inline void kick_deal_26(std::mt19937_64& rng, uint64_t& mask, uint32_t& vals, uint32_t kicks) {
    for (uint32_t k = 0u; k < kicks; ++k) {
        const uint32_t mode = static_cast<uint32_t>(rng() % 3u);
        if (mode == 0u) {
            const uint32_t a = static_cast<uint32_t>(rng() & 15ULL);
            const uint32_t b = static_cast<uint32_t>(rng() & 15ULL);
            const uint32_t sa = a * 2u, sb = b * 2u;
            const uint32_t diff = ((vals >> sa) ^ (vals >> sb)) & 3u;
            vals ^= (diff << sa) | (diff << sb);
        } else {
            uint32_t p = 0u, q = 0u;
            do { p = static_cast<uint32_t>(rng() % 52ULL); } while (((mask >> p) & 1ULL) == 0ULL);
            if (mode == 1u) {
                const uint32_t base = (p < 26u) ? 0u : 26u;
                const uint32_t off = p - base;
                bool found = false;
                for (int t = 0; t < 6; ++t) {
                    const uint64_t r = rng();
                    const uint32_t step = 1u + static_cast<uint32_t>(r & 3ULL);
                    const uint32_t noff = (r & 4ULL) ? ((off + step) % 26u) : ((off + 26u - step) % 26u);
                    q = base + noff;
                    if (((mask >> q) & 1ULL) == 0ULL) { found = true; break; }
                }
                if (!found) {
                    do { q = static_cast<uint32_t>(rng() % 52ULL); } while (((mask >> q) & 1ULL) != 0ULL);
                }
            } else {
                do { q = static_cast<uint32_t>(rng() % 52ULL); } while (((mask >> q) & 1ULL) != 0ULL);
            }
            mask ^= (1ULL << p) | (1ULL << q);
        }
    }
}

// Reject Reed Nessler's deal unconditionally to guarantee 100% independent discovery.
inline bool is_nessler_deal(const std::string& p1, const std::string& p2) {
    static constexpr const char* kN1 = "---AJ--Q---------QAKQJJ-QK";
    static constexpr const char* kN2 = "-----A----KJ-K--------A---";
    return (p1 == kN1 && p2 == kN2) || (p1 == kN2 && p2 == kN1);
}

inline bool parse_pair_26(const std::string& p1s, const std::string& p2s, Deal26& out) {
    if (is_nessler_deal(p1s, p2s)) return false;
    std::vector<Card> p1, p2;
    if (!parse_cards(p1s, p1) || !parse_cards(p2s, p2) || !validate_standard_deal(p1, p2, true)) {
        return false;
    }
    uint64_t mask = 0ULL;
    uint32_t vals = 0u, vb = 0u;
    for (uint32_t i = 0u; i < 26u; ++i) {
        if (is_court(p1[i])) {
            mask |= 1ULL << i;
            vals |= static_cast<uint32_t>(court_val2(p1[i])) << vb;
            vb += 2u;
        }
    }
    for (uint32_t i = 0u; i < 26u; ++i) {
        if (is_court(p2[i])) {
            mask |= 1ULL << (i + 26u);
            vals |= static_cast<uint32_t>(court_val2(p2[i])) << vb;
            vb += 2u;
        }
    }
    const GameResult r = simulate_game_64(host_unpack_26(mask, vals), T_fast, T_max);
    if (r.status != GameStatus::FINITE) return false;
    out = Deal26{mask, vals, r.tricks, r.turns};
    return true;
}

inline void load_seeds_dedup(const std::string& path, std::vector<Deal26>& seeds, DealKeySet& seed_keys) {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string p1s, p2s;
        Deal26 d;
        if ((iss >> p1s >> p2s) && parse_pair_26(p1s, p2s, d) &&
            seed_keys.insert(DealKey{d.mask, d.vals}).second) {
            seeds.push_back(d);
        }
    }
}

inline void sort_and_trim_archive(std::vector<Deal26>& archive) {
    std::sort(archive.begin(), archive.end(), [](const Deal26& a, const Deal26& b) {
        return a.tricks != b.tricks ? a.tricks > b.tricks : a.turns > b.turns;
    });
    if (archive.size() > kMaxArchive) archive.resize(kMaxArchive);
}

inline void save_peaks_atomic(const std::filesystem::path& path, const std::vector<Deal26>& archive,
                              uint64_t total_evals, Watchdog& wd) {
    std::ostringstream oss;
    oss << "# BMN Independent 26/26 SA Peaks (evals=" << total_evals
        << ", count=" << archive.size() << ")\n";
    for (const auto& d : archive) {
        oss << format_deal_26(d) << ' ' << d.tricks << ' ' << d.turns << '\n';
    }
    const std::string text = oss.str();
    atomic_write_file(path, text.data(), text.size(), &wd);
}

} // namespace bmn::sa
