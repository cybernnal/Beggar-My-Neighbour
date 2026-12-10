#pragma once

#include <cstdint>

#include "bmn/types.hpp"

namespace bmn::test_vectors {

struct GoldenDeal {
    const char* name;
    const char* p1;
    const char* p2;
    uint8_t     starting_active;
    bool        balanced_26;
    GameStatus  expected_status;
    uint32_t    expected_tricks;       // Exact for FINITE; 0 (ignored) for INFINITE_CYCLE
    uint32_t    expected_turns;        // Exact for FINITE; 0 (ignored) for INFINITE_CYCLE
    uint32_t    expected_cycle_period; // Exact for INFINITE_CYCLE; 0 for FINITE
};

// Golden Test 1: Reed Nessler (June 2022) finite world record (1,164 tricks / 8,344 cards).
inline constexpr GoldenDeal kNesslerDeal = {
    "Reed Nessler (2022) Record",
    "---AJ--Q---------QAKQJJ-QK",
    "-----A----KJ-K--------A---",
    0u,
    true,
    GameStatus::FINITE,
    1164u,
    8344u,
    0u
};

// Golden Test 2a: Casella et al. (2024/2025) published 26/26 non-terminating deal.
// First repeat at trick 66 / turn 474 (equal to trick 4 / turn 34) => 62-trick / 440-turn cycle.
inline constexpr GoldenDeal kCasellaDeal = {
    "Casella et al. (2024) 62-Trick Infinite Cycle",
    "---K---Q-KQAJ-----AAJ--J--",
    "----------Q----KQ-J-----KA",
    0u,
    true,
    GameStatus::INFINITE_CYCLE,
    0u,
    0u,
    62u
};

inline constexpr uint32_t kCasellaFirstRepeatTrick = 66u;
inline constexpr uint32_t kCasellaFirstRepeatTurn  = 474u;
inline constexpr uint32_t kCasellaTransientTrick   = 4u;
inline constexpr uint32_t kCasellaTransientTurn    = 34u;

// Golden Test 2b: Verified 52-card modular m=3 J- infinite deal constructed from 3 Flywheels:
//   d1 = "--" (C=1, T=2), d3 = "--------A-KAA" (C=2, sum_T=10),
//   d2 = "--------K---------Q-Q-K---Q-KAQ" (C=4, sum_T=34).
// lcm(1, 2, 4) = 4 rounds => 4*2 + 2*10 + 1*34 = 62-trick modular J- cycle.
inline constexpr GoldenDeal kModularJMinusDeal = {
    "Modular m=3 J- Triple-Flywheel Infinite Cycle (50/2)",
    "--J--------A-KAAJ--------K---------Q-Q-K---Q-KAQJ-",
    "J-",
    0u,
    false,
    GameStatus::INFINITE_CYCLE,
    0u,
    0u,
    62u
};

struct FlywheelVector {
    const char* name;
    const char* delta;
    uint32_t    cycle_len;
    uint32_t    cycle_tricks;
};

// Verified standalone Flywheels for local J- piece harness regression testing.
inline constexpr FlywheelVector kFlywheelPieces[] = {
    {"Trivial -- flywheel",      "--",                              1u, 2u},
    {"2K short flywheel",        "--K-K--",                         1u, 3u},
    {"4A flywheel",              "--A-----A-A--A",                  1u, 5u},
    {"4Q C=2 flywheel",          "--------Q-Q-Q-Q",                 2u, 10u},
    {"Casella d3 C=2 flywheel",  "--------A-KAA",                   2u, 10u},
    {"Casella d2 C=4 flywheel",  "--------K---------Q-Q-K---Q-KAQ", 4u, 34u}
};

struct EdgePieceVector {
    const char* name;
    const char* delta;
    CrashType   expected_crash;
    uint32_t    expected_tricks;
    uint32_t    expected_turns;
};

// Audited edge cases from GATE_VERIFICATION_SUMMARY.md & Research Analysis Part I-II.
inline constexpr EdgePieceVector kEdgePieces[] = {
    {"L=0 empty piece",        "",           CrashType::CRASH_1, 0u, 2u},
    {"L=1 single blank",       "-",          CrashType::CRASH_2, 1u, 4u},
    {"-J prefix crash2",       "-J----A",    CrashType::CRASH_2, 1u, 4u},
    {"-Q prefix crash2",       "-Q----K",    CrashType::CRASH_2, 0u, 4u},
    {"-K prefix crash2",       "-K----Q",    CrashType::CRASH_2, 0u, 4u},
    {"-A prefix crash2",       "-A----J",    CrashType::CRASH_2, 0u, 4u},
    {"-J exact trick1 crash2", "-J",         CrashType::CRASH_2, 1u, 4u},
    {"All courts JQKA",        "JQKA",       CrashType::CRASH_2, 0u, 4u}
};

struct EdgeGameVector {
    const char* name;
    const char* p1;
    const char* p2;
    uint8_t     starting_active;
    uint32_t    expected_tricks;
    uint32_t    expected_turns;
    uint8_t     expected_winner;
};

// Targeted games exercising asymmetric normal-play skip, empty-hand, and mid-penalty rules.
inline constexpr EdgeGameVector kEdgeGames[] = {
    {"Empty P1 immediate loss",         "",       "-J",     0u, 0u, 0u, 1u},
    {"Empty P2 immediate loss",         "-J",     "",       1u, 0u, 0u, 0u},
    {"Asym skip kAct>kOth P2 empties",  "---A",   "-",      0u, 0u, 3u, 0u},
    {"Asym skip kAct>kOth P2 court",    "---",    "-J",     0u, 1u, 5u, 1u},
    {"Asym skip kAct<kOth P1 empties",  "-",      "---A",   0u, 0u, 2u, 1u},
    {"Asym skip kAct==kOth both blank", "--",     "--",     0u, 0u, 4u, 1u},
    {"Mid-penalty lenDef < p (A vs 3)", "A",      "---",    0u, 0u, 4u, 0u},
    {"Exact penalty lenDef == p",       "A",      "----",   0u, 1u, 5u, 0u},
    {"Multi-interrupt J-Q-K-A",         "JK--",   "QA----", 0u, 0u, 6u, 1u}
};

} // namespace bmn::test_vectors
