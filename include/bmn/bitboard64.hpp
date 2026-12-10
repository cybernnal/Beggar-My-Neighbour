#pragma once

#include <cassert>
#include <cstdint>

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#include <intrin.h>
#endif

#include "bmn/types.hpp"

namespace bmn {

// UB-free bitwise primitives usable on both host (x86-64 MSVC/GCC/Clang) and CUDA SM 8.9.
BMN_HD inline uint32_t ctz64_safe(uint64_t x) {
#if defined(__CUDA_ARCH__)
    uint32_t f = static_cast<uint32_t>(__ffsll(static_cast<long long>(x)) - 1);
    return (f < 64u) ? f : 64u;
#elif defined(_MSC_VER)
    return static_cast<uint32_t>(_tzcnt_u64(x));
#else
    return x ? static_cast<uint32_t>(__builtin_ctzll(x)) : 64u;
#endif
}

BMN_HD inline uint32_t lzcnt64_safe(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__clzll(static_cast<long long>(x)));
#elif defined(_MSC_VER)
    return static_cast<uint32_t>(__lzcnt64(x));
#else
    return x ? static_cast<uint32_t>(__builtin_clzll(x)) : 64u;
#endif
}

BMN_HD inline uint32_t popcount64(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__popcll(static_cast<unsigned long long>(x)));
#elif defined(_MSC_VER)
    return static_cast<uint32_t>(__popcnt64(x));
#else
    return static_cast<uint32_t>(__builtin_popcountll(x));
#endif
}

// Single pile in 64-bit split-bitboard format (LSB bit 0 = top / next card played).
struct Pile64 {
    uint64_t mask    = 0ULL;
    uint64_t vals    = 0ULL;
    uint8_t  len     = 0u;
    uint8_t  valBits = 0u;
};

// Two-player trick-boundary state (Center is empty between tricks).
struct GameState64 {
    uint64_t mask[2]    = {0ULL, 0ULL};
    uint64_t vals[2]    = {0ULL, 0ULL};
    uint8_t  len[2]     = {0u, 0u};
    uint8_t  valBits[2] = {0u, 0u};
    uint8_t  active     = 0u;
};

// Debug-build invariants I1-I4 (compiled out cleanly in Release when NDEBUG is defined).
BMN_HD inline void assert_pile_invariants_64(uint64_t mask,
                                             uint64_t vals,
                                             uint8_t len,
                                             uint8_t valBits) {
    (void)mask;
    (void)vals;
    (void)len;
    (void)valBits;
    assert(len <= 63u);
    assert((mask >> len) == 0ULL);            // I1: Clean upper mask
    assert(valBits == 2u * popcount64(mask)); // I2: Exact value width
    assert(valBits <= 62u);
    assert((vals >> valBits) == 0ULL);        // I3: Clean upper values
}

BMN_HD inline void assert_state_invariants_64(const GameState64& s) {
    assert(s.active <= 1u);
    assert_pile_invariants_64(s.mask[0], s.vals[0], s.len[0], s.valBits[0]);
    assert_pile_invariants_64(s.mask[1], s.vals[1], s.len[1], s.valBits[1]);
    // I4: Shift-safety capacity bounds
    assert(static_cast<uint32_t>(s.len[0]) + static_cast<uint32_t>(s.len[1]) <= 63u);
    assert(static_cast<uint32_t>(s.valBits[0]) + static_cast<uint32_t>(s.valBits[1]) <= 62u);
}

// Encode a Card array (index 0 = top of pile) into a 64-bit split-bitboard pile.
BMN_HD inline Pile64 encode_pile_64(const Card* cards, uint8_t len) {
    assert(len <= 63u);
    Pile64 p;
    p.len = len;
    for (uint8_t i = 0u; i < len; ++i) {
        if (is_court(cards[i])) {
            p.mask |= (1ULL << i);
            p.vals |= (static_cast<uint64_t>(court_val2(cards[i])) << p.valBits);
            p.valBits = static_cast<uint8_t>(p.valBits + 2u);
        }
    }
    assert_pile_invariants_64(p.mask, p.vals, p.len, p.valBits);
    return p;
}

// Decode a 64-bit split-bitboard pile into Card array (index 0 = top of pile).
BMN_HD inline void decode_pile_64(const Pile64& p, Card* out_cards) {
    assert_pile_invariants_64(p.mask, p.vals, p.len, p.valBits);
    uint64_t m = p.mask;
    uint64_t v = p.vals;
    for (uint8_t i = 0u; i < p.len; ++i) {
        if ((m & 1ULL) != 0ULL) {
            out_cards[i] = card_from_val2(static_cast<uint8_t>(v & 3ULL));
            v >>= 2u;
        } else {
            out_cards[i] = Card::BLANK;
        }
        m >>= 1u;
    }
}

BMN_HD inline GameState64 make_game_state_64(const Card* p1,
                                             uint8_t len1,
                                             const Card* p2,
                                             uint8_t len2,
                                             uint8_t starting_active = 0u) {
    Pile64 a = encode_pile_64(p1, len1);
    Pile64 b = encode_pile_64(p2, len2);
    GameState64 s;
    s.mask[0]    = a.mask;
    s.vals[0]    = a.vals;
    s.len[0]     = a.len;
    s.valBits[0] = a.valBits;
    s.mask[1]    = b.mask;
    s.vals[1]    = b.vals;
    s.len[1]     = b.len;
    s.valBits[1] = b.valBits;
    s.active     = starting_active;
    assert_state_invariants_64(s);
    return s;
}

BMN_HD inline void swap_pile_regs(uint64_t& m0, uint64_t& v0, uint8_t& l0, uint8_t& vb0,
                                  uint64_t& m1, uint64_t& v1, uint8_t& l1, uint8_t& vb1) {
    uint64_t tm = m0; m0 = m1; m1 = tm;
    uint64_t tv = v0; v0 = v1; v1 = tv;
    uint8_t  tl = l0; l0 = l1; l1 = tl;
    uint8_t  tb = vb0; vb0 = vb1; vb1 = tb;
}

// Execute one complete trick of BMN in pure scalar 64-bit registers (zero CUDA lmem).
// Returns true if trick completed (caller increments tricks and checks len[other]==0).
// Returns false if a player ran out of cards mid-trick (winner set; tricks NOT incremented).
BMN_HD inline bool step_trick_64(GameState64& s, uint32_t& turns, uint8_t& winner) {
    assert_state_invariants_64(s);

    uint8_t  act  = s.active;
    uint64_t mAct = (act == 0u) ? s.mask[0]    : s.mask[1];
    uint64_t vAct = (act == 0u) ? s.vals[0]    : s.vals[1];
    uint8_t  lAct = (act == 0u) ? s.len[0]     : s.len[1];
    uint8_t  vbA  = (act == 0u) ? s.valBits[0] : s.valBits[1];

    uint64_t mOth = (act == 0u) ? s.mask[1]    : s.mask[0];
    uint64_t vOth = (act == 0u) ? s.vals[1]    : s.vals[0];
    uint8_t  lOth = (act == 0u) ? s.len[1]     : s.len[0];
    uint8_t  vbO  = (act == 0u) ? s.valBits[1] : s.valBits[0];

    uint64_t maskC = 0ULL, valsC = 0ULL;
    uint8_t  lenC  = 0u,   valBitsC = 0u;

    // 1. Branchless asymmetric normal-play blank skip: is_gt = (kAct > kOth)
    const uint32_t cAct = ctz64_safe(mAct);
    const uint32_t kAct = (cAct < lAct) ? cAct : static_cast<uint32_t>(lAct);
    const uint32_t cOth = ctz64_safe(mOth);
    const uint32_t kOth = (cOth < lOth) ? cOth : static_cast<uint32_t>(lOth);

    const uint32_t is_gt    = static_cast<uint32_t>(kAct > kOth);
    const uint32_t m        = is_gt ? kOth : kAct;
    const uint32_t shiftAct = m + is_gt;

    mAct >>= shiftAct;
    lAct   = static_cast<uint8_t>(lAct - shiftAct);
    mOth >>= m;
    lOth   = static_cast<uint8_t>(lOth - m);

    const uint32_t blanks = 2u * m + is_gt;
    lenC   = static_cast<uint8_t>(lenC + blanks);
    turns += blanks;
    if (is_gt != 0u) {
        swap_pile_regs(mAct, vAct, lAct, vbA, mOth, vOth, lOth, vbO);
        act ^= 1u;
    }

    auto store_state = [&](uint8_t out_act) {
        if (out_act == 0u) {
            s.mask[0] = mAct; s.vals[0] = vAct; s.len[0] = lAct; s.valBits[0] = vbA;
            s.mask[1] = mOth; s.vals[1] = vOth; s.len[1] = lOth; s.valBits[1] = vbO;
        } else {
            s.mask[1] = mAct; s.vals[1] = vAct; s.len[1] = lAct; s.valBits[1] = vbA;
            s.mask[0] = mOth; s.vals[0] = vOth; s.len[0] = lOth; s.valBits[0] = vbO;
        }
        s.active = out_act;
    };

    // 2. Mandatory pre-penalty empty-hand check
    if (lAct == 0u) {
        store_state(act);
        winner = static_cast<uint8_t>(act ^ 1u);
        return false;
    }

    // 3. Initial court-card play transition onto Center (act = atk, oth = def)
    assert((mAct & 1ULL) == 1ULL && vbA >= 2u);
    const uint32_t v0 = static_cast<uint32_t>(vAct & 3ULL);
    mAct  >>= 1u;
    lAct    = static_cast<uint8_t>(lAct - 1u);
    vAct  >>= 2u;
    vbA     = static_cast<uint8_t>(vbA - 2u);

    maskC    |= (1ULL << lenC);
    lenC      = static_cast<uint8_t>(lenC + 1u);
    valsC    |= (static_cast<uint64_t>(v0) << valBitsC);
    valBitsC  = static_cast<uint8_t>(valBitsC + 2u);
    turns    += 1u;

    uint8_t p = static_cast<uint8_t>(v0 + 1u);

    // 4. Penalty resolution loop (mAct = attacker, mOth = defender)
    while (true) {
        const uint32_t z = ctz64_safe(mOth);
        if (z < static_cast<uint32_t>(p)) {
            assert(lOth >= z + 1u && vbO >= 2u);
            const uint32_t dv   = static_cast<uint32_t>(vOth & 3ULL);
            const uint32_t step = z + 1u;
            mOth >>= step;
            lOth   = static_cast<uint8_t>(lOth - step);
            vOth >>= 2u;
            vbO    = static_cast<uint8_t>(vbO - 2u);

            maskC    |= (1ULL << (static_cast<uint32_t>(lenC) + z));
            lenC      = static_cast<uint8_t>(lenC + step);
            valsC    |= (static_cast<uint64_t>(dv) << valBitsC);
            valBitsC  = static_cast<uint8_t>(valBitsC + 2u);
            turns    += step;

            p = static_cast<uint8_t>(dv + 1u);
            swap_pile_regs(mAct, vAct, lAct, vbA, mOth, vOth, lOth, vbO);
            act ^= 1u;
        } else {
            if (lOth < p) {
                turns += lOth;
                lenC   = static_cast<uint8_t>(lenC + lOth);
                lOth   = 0u;
                store_state(act);
                s.active = static_cast<uint8_t>(act ^ 1u);
                winner   = act;
                return false;
            }
            mOth  >>= p;
            lOth    = static_cast<uint8_t>(lOth - p);
            lenC    = static_cast<uint8_t>(lenC + p);
            turns  += p;

            mAct   |= (maskC << lAct);
            lAct    = static_cast<uint8_t>(lAct + lenC);
            vAct   |= (valsC << vbA);
            vbA     = static_cast<uint8_t>(vbA + valBitsC);
            store_state(act);
            assert_state_invariants_64(s);
            return true;
        }
    }
}

} // namespace bmn
