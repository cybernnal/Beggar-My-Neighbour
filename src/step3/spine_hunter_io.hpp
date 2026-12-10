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

namespace bmn::spine {

inline constexpr uint32_t kHitCap       = 262144u; // 6.0 MiB pinned/device staging
inline constexpr uint32_t kSlowCap      = 4096u;   // 96 KiB Stage-2 (>= 2048) staging
inline constexpr size_t   kQueueCap     = 131072u; // 3.0 MiB bounded CPU queue
inline constexpr float    kTargetMs     = 450.0f;  // 250-750 ms WDDM TDR window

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

struct PeakDeal {
    uint64_t mask   = 0ULL;
    uint32_t vals   = 0u;
    uint32_t tricks = 0u;
    uint32_t turns  = 0u;
};

struct SpineCliCfg {
    std::filesystem::path out_peaks    = "logs/spine_peaks.txt";
    std::filesystem::path ckpt_path    = "checkpoints/spine_ckpt.txt";
    std::string           log_path     = "logs/verified_records.log";
    uint32_t              budget_sec   = 600u; // 0 = unlimited
    uint32_t              t_cut        = 260u;
    uint32_t              t_cut_min    = 240u;
    uint32_t              t_cut_max    = 300u;
    uint32_t              min_log      = 900u;
    uint32_t              max_peaks    = 1024u;
    uint32_t              threads      = 6u;
    uint32_t              fast_cutoff  = 2048u;
    uint32_t              status_sec   = 30u;
    uint32_t              ckpt_sec     = 60u;
    uint64_t              rng_seed     = 0x5914E20261201ULL;
    bool                  self_test    = false;
};

struct SpineCkpt {
    uint64_t    run_index     = 0ULL;
    uint64_t    rng_seed      = 0ULL;
    uint64_t    raw_evals     = 0ULL;
    uint64_t    s8_deals      = 0ULL;
    uint64_t    s8_nodes      = 0ULL;
    uint64_t    s8_hits26     = 0ULL;
    uint64_t    stage2_evals  = 0ULL;
    uint64_t    stage2_cycles = 0ULL;
    uint32_t    t_cut         = 260u;
    uint32_t    best_tricks   = 0u;
    uint32_t    best_turns    = 0u;
    std::string best_p1;
    std::string best_p2;
    bool        loaded        = false;
};

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

inline SpineCliCfg parse_spine_cli(int argc, char** argv) {
    SpineCliCfg c;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nu = [&]() { return (i + 1 < argc) ? std::strtoull(argv[++i], nullptr, 10) : 0ULL; };
        if (a == "--budget-sec") c.budget_sec = static_cast<uint32_t>(nu());
        else if (a == "--t-cut") c.t_cut = static_cast<uint32_t>(nu());
        else if (a == "--t-cut-min") c.t_cut_min = static_cast<uint32_t>(nu());
        else if (a == "--t-cut-max") c.t_cut_max = static_cast<uint32_t>(nu());
        else if (a == "--min-log-tricks") c.min_log = static_cast<uint32_t>(nu());
        else if (a == "--max-peaks") c.max_peaks = std::max<uint32_t>(16u, static_cast<uint32_t>(nu()));
        else if (a == "--threads") c.threads = static_cast<uint32_t>(nu());
        else if (a == "--fast-cutoff") c.fast_cutoff = std::max<uint32_t>(512u, static_cast<uint32_t>(nu()));
        else if (a == "--status-sec") c.status_sec = std::max<uint32_t>(5u, static_cast<uint32_t>(nu()));
        else if (a == "--ckpt-sec") c.ckpt_sec = std::max<uint32_t>(10u, static_cast<uint32_t>(nu()));
        else if (a == "--seed") c.rng_seed = nu();
        else if (a == "--out-peaks" && i + 1 < argc) c.out_peaks = argv[++i];
        else if (a == "--ckpt" && i + 1 < argc) c.ckpt_path = argv[++i];
        else if (a == "--log" && i + 1 < argc) c.log_path = argv[++i];
        else if (a == "--self-test") c.self_test = true;
    }
    if (c.t_cut_min > c.t_cut_max) std::swap(c.t_cut_min, c.t_cut_max);
    c.t_cut = std::max(c.t_cut_min, std::min(c.t_cut, c.t_cut_max));
    return c;
}

inline bool is_nessler_deal(const std::string& p1, const std::string& p2) {
    static constexpr const char* kN1 = "---AJ--Q---------QAKQJJ-QK";
    static constexpr const char* kN2 = "-----A----KJ-K--------A---";
    return (p1 == kN1 && p2 == kN2) || (p1 == kN2 && p2 == kN1);
}

inline GameState64 unpack_deal_26(uint64_t mask, uint32_t vals) {
    const uint64_t m0 = mask & ((1ULL << 26u) - 1ULL), m1 = mask >> 26u;
    const uint32_t vb0 = popcount64(m0) * 2u;
    GameState64 s{};
    s.mask[0] = m0; s.mask[1] = m1;
    s.vals[0] = static_cast<uint64_t>(vals) & ((1ULL << vb0) - 1ULL);
    s.vals[1] = static_cast<uint64_t>(vals) >> vb0;
    s.len[0] = 26u; s.len[1] = 26u;
    s.valBits[0] = static_cast<uint8_t>(vb0);
    s.valBits[1] = static_cast<uint8_t>(32u - vb0);
    s.active = 0u;
    return s;
}

inline bool pack_deal_26(const GameState64& s, uint64_t& mask, uint32_t& vals) {
    if (s.len[0] != 26u || s.len[1] != 26u || s.active != 0u) return false;
    if (static_cast<uint32_t>(s.valBits[0]) + static_cast<uint32_t>(s.valBits[1]) != 32u) return false;
    mask = s.mask[0] | (s.mask[1] << 26u);
    vals = static_cast<uint32_t>(s.vals[0] | (s.vals[1] << s.valBits[0]));
    return true;
}

inline bool valid_deal_26(uint64_t mask, uint32_t vals) {
    if ((mask >> 52u) != 0ULL || popcount64(mask) != 16u) return false;
    uint32_t cnt[4] = {};
    for (uint32_t i = 0u; i < 16u; ++i) ++cnt[(vals >> (i * 2u)) & 3u];
    return cnt[0] == 4u && cnt[1] == 4u && cnt[2] == 4u && cnt[3] == 4u;
}

inline std::string format_hand_26(uint64_t m, uint64_t v) {
    std::string out(26, '-');
    for (uint32_t i = 0u; i < 26u; ++i) {
        if (((m >> i) & 1ULL) != 0ULL) {
            out[i] = card_to_char(card_from_val2(static_cast<uint8_t>(v & 3ULL)));
            v >>= 2u;
        }
    }
    return out;
}

inline void format_pair_26(uint64_t mask, uint32_t vals, std::string& p1, std::string& p2) {
    const GameState64 s = unpack_deal_26(mask, vals);
    p1 = format_hand_26(s.mask[0], s.vals[0]);
    p2 = format_hand_26(s.mask[1], s.vals[1]);
}

inline bool encode_strings_26(const std::string& p1s, const std::string& p2s,
                              uint64_t& mask, uint32_t& vals, bool reject_nessler) {
    if (reject_nessler && is_nessler_deal(p1s, p2s)) return false;
    std::vector<Card> p1, p2;
    if (!parse_cards(p1s, p1) || !parse_cards(p2s, p2) || !validate_standard_deal(p1, p2, true)) {
        return false;
    }
    mask = 0ULL; vals = 0u;
    uint32_t vb = 0u;
    for (uint32_t i = 0u; i < 26u; ++i) {
        if (is_court(p1[i])) { mask |= 1ULL << i; vals |= static_cast<uint32_t>(court_val2(p1[i])) << vb; vb += 2u; }
    }
    for (uint32_t i = 0u; i < 26u; ++i) {
        if (is_court(p2[i])) { mask |= 1ULL << (i + 26u); vals |= static_cast<uint32_t>(court_val2(p2[i])) << vb; vb += 2u; }
    }
    return valid_deal_26(mask, vals);
}

inline void random_iid_deal_26(std::mt19937_64& rng, uint64_t& mask, uint32_t& vals) {
    Card deck[52];
    for (int i = 0; i < 36; ++i) deck[i] = Card::BLANK;
    for (int i = 0; i < 4; ++i) {
        deck[36 + i] = Card::JACK;  deck[40 + i] = Card::QUEEN;
        deck[44 + i] = Card::KING;  deck[48 + i] = Card::ACE;
    }
    while (true) {
        std::shuffle(deck, deck + 52, rng);
        mask = 0ULL; vals = 0u;
        uint32_t vb = 0u;
        for (uint32_t i = 0u; i < 52u; ++i) {
            if (is_court(deck[i])) {
                mask |= 1ULL << i;
                vals |= static_cast<uint32_t>(court_val2(deck[i])) << vb;
                vb += 2u;
            }
        }
        std::string p1, p2;
        format_pair_26(mask, vals, p1, p2);
        if (!is_nessler_deal(p1, p2)) return;
    }
}

inline SpineCkpt load_checkpoint(const std::filesystem::path& path) {
    SpineCkpt ck{};
    std::ifstream in(path);
    if (!in.is_open()) return ck;
    std::string line;
    while (std::getline(in, line)) {
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = line.substr(0, eq), v = line.substr(eq + 1);
        if (k == "run_index") ck.run_index = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "rng_seed") ck.rng_seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "raw_evals") ck.raw_evals = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "s8_deals") ck.s8_deals = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "s8_nodes") ck.s8_nodes = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "s8_hits26") ck.s8_hits26 = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "stage2_evals") ck.stage2_evals = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "stage2_cycles") ck.stage2_cycles = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "t_cut") ck.t_cut = static_cast<uint32_t>(std::strtoull(v.c_str(), nullptr, 10));
        else if (k == "best_tricks") ck.best_tricks = static_cast<uint32_t>(std::strtoull(v.c_str(), nullptr, 10));
        else if (k == "best_turns") ck.best_turns = static_cast<uint32_t>(std::strtoull(v.c_str(), nullptr, 10));
        else if (k == "best_p1") ck.best_p1 = v;
        else if (k == "best_p2") ck.best_p2 = v;
    }
    ck.loaded = (ck.run_index > 0ULL || ck.raw_evals > 0ULL);
    return ck;
}

inline bool save_checkpoint_atomic(const std::filesystem::path& path, const SpineCkpt& ck, Watchdog& wd) {
    std::ostringstream oss;
    oss << "version=1\n"
        << "run_index=" << ck.run_index << '\n'
        << "rng_seed=" << ck.rng_seed << '\n'
        << "raw_evals=" << ck.raw_evals << '\n'
        << "s8_deals=" << ck.s8_deals << '\n'
        << "s8_nodes=" << ck.s8_nodes << '\n'
        << "s8_hits26=" << ck.s8_hits26 << '\n'
        << "stage2_evals=" << ck.stage2_evals << '\n'
        << "stage2_cycles=" << ck.stage2_cycles << '\n'
        << "t_cut=" << ck.t_cut << '\n'
        << "best_tricks=" << ck.best_tricks << '\n'
        << "best_turns=" << ck.best_turns << '\n'
        << "best_p1=" << ck.best_p1 << '\n'
        << "best_p2=" << ck.best_p2 << '\n';
    const std::string text = oss.str();
    return atomic_write_file(path, text.data(), text.size(), &wd).ok;
}

inline void load_peaks_file(const std::filesystem::path& path, std::vector<PeakDeal>& archive,
                            DealKeySet& keys, uint32_t max_peaks) {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string p1s, p2s;
        uint32_t tr = 0u, tu = 0u;
        uint64_t m = 0ULL; uint32_t v = 0u;
        if ((iss >> p1s >> p2s >> tr >> tu) && encode_strings_26(p1s, p2s, m, v, true) &&
            keys.insert(DealKey{m, v}).second) {
            const GameResult r = simulate_game_64(unpack_deal_26(m, v), T_fast, T_max);
            if (r.status == GameStatus::FINITE) archive.push_back(PeakDeal{m, v, r.tricks, r.turns});
        }
    }
    std::sort(archive.begin(), archive.end(), [](const PeakDeal& a, const PeakDeal& b) {
        return a.tricks != b.tricks ? a.tricks > b.tricks : a.turns > b.turns;
    });
    if (archive.size() > max_peaks) archive.resize(max_peaks);
}

inline bool save_peaks_atomic(const std::filesystem::path& path, const std::vector<PeakDeal>& archive,
                              uint64_t raw_evals, uint64_t s8_deals, Watchdog& wd) {
    std::ostringstream oss;
    oss << "# BMN Spine Hunter Peaks (raw_evals=" << raw_evals
        << ", s8_deals=" << s8_deals << ", count=" << archive.size() << ")\n";
    std::string p1, p2;
    for (const auto& d : archive) {
        format_pair_26(d.mask, d.vals, p1, p2);
        oss << p1 << ' ' << p2 << ' ' << d.tricks << ' ' << d.turns << '\n';
    }
    const std::string text = oss.str();
    return atomic_write_file(path, text.data(), text.size(), &wd).ok;
}

} // namespace bmn::spine
