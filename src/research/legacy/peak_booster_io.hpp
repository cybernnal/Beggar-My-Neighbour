#pragma once

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "bmn/cycle91.hpp"
#include "bmn/prev_operator.hpp"
#include "bmn/ref_sim.hpp"
#include "bmn/watchdog.hpp"
#include "bmn/zstd_io.hpp"
#include "peak_booster.hpp"

namespace bmn::booster {

using State91Set = std::unordered_set<State91, State91Hash>;

struct ArchiveSummary {
    size_t   written    = 0u;
    uint32_t top_tricks = 0u;
    uint32_t top_turns  = 0u;
};

struct IngestStats {
    size_t skipped_prior   = 0u;
    size_t skipped_invalid = 0u;
    size_t skipped_nonfin  = 0u;
    size_t skipped_short   = 0u;
};

inline bool extract_kv(const std::string& line, const char* key, std::string& out) {
    const std::string prefix = std::string(key) + "=";
    const size_t pos = line.find(prefix);
    if (pos == std::string::npos) return false;
    const size_t start = pos + prefix.size();
    size_t end = start;
    while (end < line.size() && line[end] != ' ' && line[end] != '\t' &&
           line[end] != '\r' && line[end] != ',' && line[end] != ';') {
        ++end;
    }
    out = line.substr(start, end - start);
    return !out.empty();
}

inline bool parse_deal_26(const std::string& s1, const std::string& s2, GameState64& out) {
    std::vector<Card> p1, p2;
    if (!parse_cards(s1, p1) || !parse_cards(s2, p2)) return false;
    if (!validate_standard_deal(p1, p2, true)) return false;
    out = make_game_state_64(p1.data(), kHandSize, p2.data(), kHandSize, 0u);
    return true;
}

inline bool extract_pair_from_line(const std::string& line, std::string& s1, std::string& s2) {
    if (line.empty() || line[0] == '#') return false;
    if (extract_kv(line, "P1", s1) && extract_kv(line, "P2", s2)) return true;
    std::istringstream iss(line);
    return static_cast<bool>(iss >> s1 >> s2);
}

inline bool ingest_peak_pair(const std::string& s1,
                             const std::string& s2,
                             uint32_t min_tricks,
                             const State91Set* skip_keys,
                             State91Set& seen,
                             std::vector<PeakEntry>& out,
                             IngestStats& stats) {
    GameState64 st{};
    if (!parse_deal_26(s1, s2, st)) {
        ++stats.skipped_invalid;
        return false;
    }
    st = canonicalize_starter_p1(st);
    const State91 key = pack91(st);
    if (skip_keys != nullptr && skip_keys->find(key) != skip_keys->end()) {
        ++stats.skipped_prior;
        return false;
    }
    if (!seen.insert(key).second) return false;
    const GameResult r = simulate_game_64(st, T_fast, T_max);
    if (r.status != GameStatus::FINITE) {
        ++stats.skipped_nonfin;
        return false;
    }
    if (r.tricks < min_tricks) {
        ++stats.skipped_short;
        return false;
    }
    out.push_back(PeakEntry{st, r});
    return true;
}

inline bool load_peaks_file(const std::string& path,
                            bool allow_missing,
                            uint32_t min_tricks,
                            const State91Set* skip_keys,
                            State91Set& seen,
                            std::vector<PeakEntry>& out,
                            IngestStats& stats) {
    std::error_code ec;
    if (allow_missing && !std::filesystem::exists(path, ec)) return true;
    std::ifstream ifs(path);
    if (!ifs) {
        std::fprintf(stderr, "ERROR opening %s\n", path.c_str());
        return false;
    }
    std::string line, s1, s2;
    while (std::getline(ifs, line)) {
        if (!extract_pair_from_line(line, s1, s2)) continue;
        ingest_peak_pair(s1, s2, min_tricks, skip_keys, seen, out, stats);
    }
    return true;
}

// Merge prior saturated elites with newly boosted best_tricks & best_turns entries,
// deduplicate by canonical State91, sort descending by (tricks, turns), and write atomically.
inline bool write_peaks_archive(const std::string& path,
                                const std::vector<PeakEntry>& prior_elites,
                                const std::vector<BoostOutcome>& outcomes,
                                size_t cap,
                                Watchdog& wd,
                                ArchiveSummary& summary) {
    summary = ArchiveSummary{};
    State91Set seen;
    std::vector<PeakEntry> entries;
    entries.reserve(prior_elites.size() + outcomes.size() * 2u);

    auto add_entry = [&](const PeakEntry& pe) {
        if (pe.res.status != GameStatus::FINITE) return;
        const GameState64 canon = canonicalize_starter_p1(pe.state);
        if (seen.insert(pack91(canon)).second) {
            entries.push_back(PeakEntry{canon, pe.res});
        }
    };
    for (const BoostOutcome& o : outcomes) {
        if (!o.valid_finite) continue;
        add_entry(o.best_tricks);
        add_entry(o.best_turns);
    }
    for (const PeakEntry& pe : prior_elites) add_entry(pe);

    std::sort(entries.begin(), entries.end(), [](const PeakEntry& a, const PeakEntry& b) {
        return better_by_tricks(a.res, b.res);
    });
    if (cap > 0u && entries.size() > cap) entries.resize(cap);

    std::ostringstream oss;
    oss << "# BMN Boosted 26/26 Peaks (count=" << entries.size() << ")\n";
    std::vector<Card> c1(kHandSize), c2(kHandSize);
    for (const PeakEntry& pe : entries) {
        decode_pile_64(get_pile_64(pe.state, 0u), c1.data());
        decode_pile_64(get_pile_64(pe.state, 1u), c2.data());
        oss << cards_to_string(c1) << ' ' << cards_to_string(c2) << ' '
            << pe.res.tricks << ' ' << pe.res.turns << '\n';
    }
    const std::string buf = oss.str();
    const std::filesystem::path dst(path);
    std::error_code ec;
    if (dst.has_parent_path()) std::filesystem::create_directories(dst.parent_path(), ec);
    const IoResult io = atomic_write_file(dst, buf.data(), buf.size(), &wd);
    if (!io.ok) {
        std::fprintf(stderr, "ERROR writing out-peaks %s: %s\n", path.c_str(), io.error.c_str());
        return false;
    }
    summary.written = entries.size();
    if (!entries.empty()) {
        summary.top_tricks = entries[0].res.tricks;
        summary.top_turns  = entries[0].res.turns;
    }
    return true;
}

} // namespace bmn::booster
