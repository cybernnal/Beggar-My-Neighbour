#pragma once

#include <cassert>
#include <cstdint>

#include "bmn/bitboard64.hpp"
#include "bmn/types.hpp"

namespace bmn {

// Bijective 91-bit canonical trick-boundary state (lenC == 0, lenA + lenB <= 52, courts <= 16).
// Bit layout:
//   bits  0..51 (52b): M = maskA | (maskB << lenA)
//   bits 52..83 (32b): V = valsA | (valsB << valBitsA)
//   bits 84..89  (6b): lenA (0..52)
//   bit  90      (1b): active (0 or 1)
// Stored in 96 bits: lo = bits 0..63, hi = bits 64..90 (bits 27..31 of hi are 0).
struct State91 {
    uint64_t lo = 0ULL;
    uint32_t hi = 0u;

    BMN_HD constexpr bool operator==(const State91& o) const {
        return lo == o.lo && hi == o.hi;
    }

    BMN_HD constexpr bool operator!=(const State91& o) const {
        return lo != o.lo || hi != o.hi;
    }
};

BMN_HD inline State91 pack91(const GameState64& s) {
    assert_state_invariants_64(s);
    assert(static_cast<uint32_t>(s.len[0]) + static_cast<uint32_t>(s.len[1]) <= kDeckSize);
    assert(static_cast<uint32_t>(s.valBits[0]) + static_cast<uint32_t>(s.valBits[1]) <= 32u);

    const uint64_t M = s.mask[0] | (s.mask[1] << s.len[0]);
    const uint64_t V = s.vals[0] | (s.vals[1] << s.valBits[0]);

    State91 out;
    out.lo = M | ((V & 0xFFFULL) << 52u);
    out.hi = static_cast<uint32_t>(V >> 12u)
           | (static_cast<uint32_t>(s.len[0]) << 20u)
           | (static_cast<uint32_t>(s.active) << 26u);
    assert((out.hi >> 27u) == 0u);
    return out;
}

BMN_HD inline GameState64 unpack91(const State91& packed,
                                   uint8_t deck_size = static_cast<uint8_t>(kDeckSize),
                                   uint8_t total_courts = static_cast<uint8_t>(kTotalCourts)) {
    assert(deck_size <= kDeckSize);
    assert(total_courts <= kTotalCourts);
    assert((packed.hi >> 27u) == 0u);

    const uint8_t active = static_cast<uint8_t>((packed.hi >> 26u) & 1u);
    const uint8_t lenA   = static_cast<uint8_t>((packed.hi >> 20u) & 0x3Fu);
    assert(lenA <= deck_size);
    const uint8_t lenB   = static_cast<uint8_t>(deck_size - lenA);

    const uint64_t M = packed.lo & ((1ULL << 52u) - 1ULL);
    const uint64_t V = (packed.lo >> 52u)
                     | (static_cast<uint64_t>(packed.hi & 0xFFFFFu) << 12u);

    const uint64_t maskA = M & ((1ULL << lenA) - 1ULL);
    const uint64_t maskB = M >> lenA;

    const uint8_t valBitsA = static_cast<uint8_t>(2u * popcount64(maskA));
    const uint8_t valBitsB = static_cast<uint8_t>(2u * popcount64(maskB));
    assert(valBitsA + valBitsB == static_cast<uint8_t>(2u * total_courts));
    (void)total_courts;

    const uint64_t valsA = V & ((1ULL << valBitsA) - 1ULL);
    const uint64_t valsB = V >> valBitsA;

    GameState64 s;
    s.mask[0]    = maskA;
    s.mask[1]    = maskB;
    s.vals[0]    = valsA;
    s.vals[1]    = valsB;
    s.len[0]     = lenA;
    s.len[1]     = lenB;
    s.valBits[0] = valBitsA;
    s.valBits[1] = valBitsB;
    s.active     = active;
    assert_state_invariants_64(s);
    return s;
}

// Two-stage 64-bit simulator with T_fast fast path and 91-bit Brent cycle detection.
// Works on both host CPU and CUDA SM 8.9 (__host__ __device__).
// Requires total cards <= 52 and total court cards <= 16 when reaching Brent phase.
BMN_HD inline GameResult simulate_game_64(GameState64 s,
                                          uint32_t fast_cutoff = T_fast,
                                          uint32_t max_tricks = T_max) {
    assert_state_invariants_64(s);

    GameResult res;
    if (s.len[0] == 0u || s.len[1] == 0u) {
        res.tricks = 0u;
        res.turns  = 0u;
        res.winner = (s.len[0] == 0u) ? 1u : 0u;
        res.status = GameStatus::FINITE;
        return res;
    }

    uint32_t tricks = 0u;
    uint32_t turns  = 0u;
    uint8_t  winner = 0xFFu;

    // Stage 1: Zero-overhead fast path up to T_fast tricks.
    const uint32_t fast_end = (fast_cutoff < max_tricks) ? fast_cutoff : max_tricks;
    while (tricks < fast_end) {
        if (!step_trick_64(s, turns, winner)) {
            res.tricks = tricks;
            res.turns  = turns;
            res.winner = winner;
            res.status = GameStatus::FINITE;
            return res;
        }
        ++tricks;
        if (s.len[0] == 0u || s.len[1] == 0u) {
            res.tricks = tricks;
            res.turns  = turns;
            res.winner = s.active;
            res.status = GameStatus::FINITE;
            return res;
        }
    }

    if (tricks >= max_tricks) {
        res.tricks = tricks;
        res.turns  = turns;
        res.winner = 0xFFu;
        res.status = GameStatus::TRUNCATED_TMAX;
        return res;
    }

    // Stage 2: Brent's cycle detector over 91-bit trick-boundary snapshots up to T_max.
    State91  tortoise = pack91(s);
    uint32_t power    = 1u;
    uint32_t lam      = 0u;

    while (tricks < max_tricks) {
        if (!step_trick_64(s, turns, winner)) {
            res.tricks = tricks;
            res.turns  = turns;
            res.winner = winner;
            res.status = GameStatus::FINITE;
            return res;
        }
        ++tricks;
        if (s.len[0] == 0u || s.len[1] == 0u) {
            res.tricks = tricks;
            res.turns  = turns;
            res.winner = s.active;
            res.status = GameStatus::FINITE;
            return res;
        }
        ++lam;

        const State91 hare = pack91(s);
        if (hare == tortoise) {
            res.tricks       = tricks;
            res.turns        = turns;
            res.cycle_period = lam;
            res.winner       = 0xFFu;
            res.status       = GameStatus::INFINITE_CYCLE;
            return res;
        }
        if (lam == power) {
            tortoise = hare;
            power <<= 1u;
            lam = 0u;
        }
    }

    res.tricks = tricks;
    res.turns  = turns;
    res.winner = 0xFFu;
    res.status = GameStatus::TRUNCATED_TMAX;
    return res;
}

} // namespace bmn
