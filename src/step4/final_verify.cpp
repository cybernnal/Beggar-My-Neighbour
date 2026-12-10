#include "bmn/final_verify.hpp"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#include "bmn/cycle91.hpp"
#include "bmn/prev_operator.hpp"
#include "bmn/ref_sim.hpp"
#include "bmn/watchdog.hpp"

namespace bmn {
namespace {

const char* status_to_str(GameStatus st) {
    switch (st) {
        case GameStatus::FINITE:         return "FINITE";
        case GameStatus::INFINITE_CYCLE: return "INFINITE_CYCLE";
        case GameStatus::TRUNCATED_TMAX: return "TRUNCATED_TMAX";
        case GameStatus::INVALID_DEAL:   return "INVALID_DEAL";
        default:                         return "UNKNOWN";
    }
}

std::string utc_timestamp_iso() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm utc_tm{};
#if defined(_WIN32)
    gmtime_s(&utc_tm, &tt);
#else
    gmtime_r(&tt, &utc_tm);
#endif
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                  utc_tm.tm_year + 1900, utc_tm.tm_mon + 1, utc_tm.tm_mday,
                  utc_tm.tm_hour, utc_tm.tm_min, utc_tm.tm_sec);
    return std::string(buf);
}

bool results_agree(const GameResult& a, const GameResult& b) {
    if (a.status != b.status || a.winner != b.winner) return false;
    if (a.status == GameStatus::FINITE) {
        return a.tricks == b.tricks && a.turns == b.turns;
    }
    if (a.status == GameStatus::INFINITE_CYCLE) {
        return a.cycle_period == b.cycle_period && a.cycle_period > 0u;
    }
    return a.tricks == b.tricks && a.turns == b.turns;
}

} // namespace

VerifiedRecord verify_record_strings(const std::string& p1_str,
                                     const std::string& p2_str,
                                     uint32_t max_tricks) {
    VerifiedRecord out{};
    out.p1 = p1_str;
    out.p2 = p2_str;

    std::vector<Card> p1, p2;
    if (!parse_cards(p1_str, p1) || !parse_cards(p2_str, p2)) {
        out.cpu64_result.status = GameStatus::INVALID_DEAL;
        out.ref_result.status   = GameStatus::INVALID_DEAL;
        out.note = "invalid card character";
        return out;
    }
    out.valid_syntax      = true;
    out.valid_split_26_26 = (p1.size() == kHandSize && p2.size() == kHandSize);

    const CardCounts c1 = count_cards(p1);
    const CardCounts c2 = count_cards(p2);
    for (int i = 0; i < 5; ++i) {
        out.counts.c[i] = static_cast<uint8_t>(c1.c[i] + c2.c[i]);
    }
    out.valid_histogram = out.counts.is_full_deck() && validate_standard_deal(p1, p2, true);

    if (!out.valid_split_26_26 || !out.valid_histogram) {
        out.cpu64_result.status = GameStatus::INVALID_DEAL;
        out.ref_result.status   = GameStatus::INVALID_DEAL;
        out.note = !out.valid_split_26_26 ? "hand split is not 26/26"
                                          : "histogram != (36-,4J,4Q,4K,4A)";
        return out;
    }

    const GameState64 state = make_game_state_64(p1.data(),
                                                 static_cast<uint8_t>(p1.size()),
                                                 p2.data(),
                                                 static_cast<uint8_t>(p2.size()),
                                                 0u);
    out.cpu64_result    = simulate_game_64(state, T_fast, max_tricks);
    out.ref_result      = simulate_game_ref(p1, p2, 0u, max_tricks, T_fast);
    out.engines_matched = results_agree(out.cpu64_result, out.ref_result);

    if (!out.engines_matched) {
        out.note = "CRITICAL: bitboard64 and ref_sim diverged";
        return out;
    }

    out.is_finite            = (out.ref_result.status == GameStatus::FINITE);
    out.beats_nessler_tricks = out.is_finite && (out.ref_result.tricks > kNesslerTricks);
    out.beats_nessler_turns  = out.is_finite && (out.ref_result.turns > kNesslerTurns);
    out.beats_nessler_both   = out.beats_nessler_tricks && out.beats_nessler_turns;
    out.note = out.beats_nessler_both     ? "WORLD_RECORD_TRICKS_AND_TURNS"
               : out.beats_nessler_tricks ? "RECORD_TRICKS"
               : out.beats_nessler_turns  ? "RECORD_TURNS"
               : out.is_finite            ? "VERIFIED_FINITE"
                                          : status_to_str(out.ref_result.status);
    return out;
}

VerifiedRecord verify_record_state(const GameState64& state,
                                   bool canonicalize_p1,
                                   uint32_t max_tricks) {
    const GameState64 s = canonicalize_p1 ? canonicalize_starter_p1(state) : state;
    if (s.len[0] > 63u || s.len[1] > 63u || s.active != 0u) {
        VerifiedRecord bad{};
        bad.cpu64_result.status = GameStatus::INVALID_DEAL;
        bad.ref_result.status   = GameStatus::INVALID_DEAL;
        bad.note = (s.active != 0u) ? "starting active player is not P1" : "invalid pile length";
        return bad;
    }
    std::vector<Card> p1(s.len[0]), p2(s.len[1]);
    decode_pile_64(get_pile_64(s, 0u), p1.data());
    decode_pile_64(get_pile_64(s, 1u), p2.data());
    return verify_record_strings(cards_to_string(p1), cards_to_string(p2), max_tricks);
}

std::string format_verified_record_line(const VerifiedRecord& rec, const std::string& tag) {
    std::ostringstream oss;
    oss << utc_timestamp_iso()
        << " status=" << status_to_str(rec.ref_result.status)
        << " verdict=" << rec.note
        << " tricks=" << rec.ref_result.tricks
        << " turns=" << rec.ref_result.turns
        << " period=" << rec.ref_result.cycle_period
        << " winner=" << static_cast<unsigned>(rec.ref_result.winner)
        << " split=" << rec.p1.size() << "/" << rec.p2.size()
        << " hist=" << static_cast<unsigned>(rec.counts.c[0]) << ","
        << static_cast<unsigned>(rec.counts.c[1]) << ","
        << static_cast<unsigned>(rec.counts.c[2]) << ","
        << static_cast<unsigned>(rec.counts.c[3]) << ","
        << static_cast<unsigned>(rec.counts.c[4])
        << " engine_match=" << (rec.engines_matched ? "EXACT" : "MISMATCH");
    if (!tag.empty()) oss << " tag=" << tag;
    oss << " P1=" << rec.p1 << " P2=" << rec.p2;
    return oss.str();
}

bool append_verified_record_log(const std::string& log_path,
                                const VerifiedRecord& rec,
                                const std::string& tag,
                                Watchdog* watchdog,
                                std::string* err) {
    namespace fs = std::filesystem;
    const std::string line = format_verified_record_line(rec, tag) + "\n";

    std::error_code ec;
    const fs::path target(log_path);
    const fs::path parent = target.has_parent_path() ? target.parent_path() : fs::current_path(ec);
    if (!parent.empty() && !fs::exists(parent, ec)) {
        fs::create_directories(parent, ec);
        if (ec) {
            if (err != nullptr) *err = "failed to create log directory: " + ec.message();
            return false;
        }
    }

    const std::wstring check_dir = parent.empty() ? L"." : parent.wstring();
    Watchdog local_wd;
    Watchdog* wd = (watchdog != nullptr) ? watchdog : &local_wd;
    const GuardCheckResult dg = wd->check_disk_for_write(check_dir, line.size());
    if (!dg.ok) {
        if (err != nullptr) *err = "disk guard blocked record write: " + dg.reason;
        return false;
    }

    std::ofstream ofs(target, std::ios::binary | std::ios::app);
    if (!ofs) {
        if (err != nullptr) *err = "failed to open record log: " + log_path;
        return false;
    }
    ofs.write(line.data(), static_cast<std::streamsize>(line.size()));
    ofs.flush();
    if (!ofs) {
        if (err != nullptr) *err = "failed writing record log: " + log_path;
        return false;
    }
    wd->record_disk_write(line.size());
    return true;
}

} // namespace bmn
