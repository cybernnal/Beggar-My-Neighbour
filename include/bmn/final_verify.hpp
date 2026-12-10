#pragma once

#include <cstdint>
#include <string>

#include "bmn/bitboard64.hpp"
#include "bmn/types.hpp"

namespace bmn {

class Watchdog;

struct VerifiedRecord {
    std::string p1;
    std::string p2;
    CardCounts  counts{};
    GameResult  cpu64_result{};
    GameResult  ref_result{};
    bool        valid_syntax         = false;
    bool        valid_split_26_26    = false;
    bool        valid_histogram      = false;
    bool        engines_matched      = false;
    bool        is_finite            = false;
    bool        beats_nessler_tricks = false; // finite && tricks > 1,164
    bool        beats_nessler_turns  = false; // finite && turns > 8,344
    bool        beats_nessler_both   = false; // tricks > 1,164 && turns > 8,344
    std::string note;

    bool is_valid_finite_deal() const {
        return valid_syntax && valid_split_26_26 && valid_histogram && engines_matched && is_finite;
    }

    bool is_record_candidate() const {
        return is_valid_finite_deal() && (beats_nessler_tricks || beats_nessler_turns);
    }
};

// Independently replay a 26/26 P1-to-move deal string pair on both the 64-bit split-bitboard engine
// (T_fast = 4,096 + 91-bit Brent up to max_tricks = 1,048,576) and byte-array ref_sim.
VerifiedRecord verify_record_strings(const std::string& p1_str,
                                     const std::string& p2_str,
                                     uint32_t max_tricks = T_max);

// Decode GameState64 (canonicalizing active == 1 -> P1-to-move if requested) and independently verify.
VerifiedRecord verify_record_state(const GameState64& state,
                                   bool canonicalize_p1 = true,
                                   uint32_t max_tricks = T_max);

// Format one clean, parseable record log line containing P1/P2, histogram, counts, and proof tag.
std::string format_verified_record_line(const VerifiedRecord& rec, const std::string& tag = "");

// Atomically guard free disk space (< 28 GB abort via Watchdog) and append a verified record line.
bool append_verified_record_log(const std::string& log_path,
                                const VerifiedRecord& rec,
                                const std::string& tag = "",
                                Watchdog* watchdog = nullptr,
                                std::string* err = nullptr);

} // namespace bmn
