#pragma once

#include <cassert>
#include <cstdint>

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#include <intrin.h>
#endif

#include "bmn/types.hpp"

namespace bmn {

// UB-free 32-bit raw trailing-zero count.
// Returns 0xFFFFFFFFu when x == 0 so (z < p) for p <= 4 is safely false,
// and (z + 1u) is evaluated strictly inside if (z < p).
BMN_HD inline uint32_t ctz32_raw(uint32_t x) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__ffs(static_cast<int>(x))) - 1u;
#elif defined(_MSC_VER)
    return x ? static_cast<uint32_t>(_tzcnt_u32(x)) : 0xFFFFFFFFu;
#else
    return x ? static_cast<uint32_t>(__builtin_ctz(x)) : 0xFFFFFFFFu;
#endif
}

BMN_HD inline uint32_t popcount32(uint32_t x) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__popc(x));
#elif defined(_MSC_VER)
    return static_cast<uint32_t>(__popcnt(x));
#else
    return static_cast<uint32_t>(__builtin_popcount(x));
#endif
}

// Compressed 32-bit pile for Step 2 local J- passes (L <= 29, delta courts <= 14).
// LSB bit 0 = top of pile (next card played).
struct Pile32 {
    uint32_t mask    = 0u;
    uint32_t vals    = 0u;
    uint8_t  len     = 0u;
    uint8_t  valBits = 0u;
    uint16_t pad     = 0u;
};

struct PiecePass32 {
    PieceResult result;
    Pile32      out_piece;       // f(Delta) = -W' when result.crash == CrashType::NONE
    uint8_t     max_p2_len = 2u; // Peak trick-boundary len(P2) during pass
    uint8_t     pad[3]     = {0u, 0u, 0u};
};

// V_{--} prefix dominance helpers for compressed 32-bit pieces.
BMN_HD constexpr bool is_vmm_piece_32(uint32_t mask, uint32_t len) {
    return len >= kVmmPrefixLen && (mask & 3u) == 0u;
}

BMN_HD constexpr bool is_minus_court_crash2_32(uint32_t mask, uint32_t len) {
    return len >= 2u && (mask & 3u) == 2u;
}

// Debug-build invariants I1-I4 guarded against shift-by-32 UB at exact 32-bit capacity.
// Active on host Debug builds and on device when BMN_CUDA_DEVICE_ASSERTS is enabled.
BMN_HD inline void assert_pile_invariants_32(uint32_t mask,
                                             uint32_t vals,
                                             uint32_t len,
                                             uint32_t valBits) {
    (void)mask;
    (void)vals;
    (void)len;
    (void)valBits;
    assert(len <= 32u);
    assert(len == 32u || (mask >> len) == 0u);
    assert(valBits == 2u * popcount32(mask));
    assert(valBits <= 32u);
    assert(valBits == 32u || (vals >> valBits) == 0u);
}

BMN_HD inline Pile32 encode_pile_32(const Card* cards, uint8_t len) {
    assert(len <= kStep2MaxLen32);
    Pile32 p;
    p.len = len;
    for (uint8_t i = 0u; i < len; ++i) {
        if (is_court(cards[i])) {
            p.mask |= (1u << i);
            p.vals |= (static_cast<uint32_t>(court_val2(cards[i])) << p.valBits);
            p.valBits = static_cast<uint8_t>(p.valBits + 2u);
        }
    }
    assert(p.valBits <= 28u);
    assert_pile_invariants_32(p.mask, p.vals, p.len, p.valBits);
    return p;
}

BMN_HD inline void swap_pile_regs_32(uint32_t& m0, uint32_t& v0, uint32_t& l0, uint32_t& vb0,
                                     uint32_t& m1, uint32_t& v1, uint32_t& l1, uint32_t& vb1) {
    uint32_t tm = m0; m0 = m1; m1 = tm;
    uint32_t tv = v0; v0 = v1; v1 = tv;
    uint32_t tl = l0; l0 = l1; l1 = tl;
    uint32_t tb = vb0; vb0 = vb1; vb1 = tb;
}

// Shift-safe 32-bit local J- piece pass f(Delta) for L <= 29 and delta courts <= 14.
// Proof: L + 3 <= 32 cards and total courts <= 16 (32 value bits).
// Every pickup has lenC >= 2 (=> lenAtk <= 30 <= 31 < 32) and valBitsC >= 2 (=> valBitsAtk <= 30 < 32).
// Inside the loop lF >= 1 and l2 >= 1 force lF <= 30 < 32 and l2 <= 31 < 32.
BMN_HD inline PiecePass32 eval_piece_32(const Pile32& delta) {
    const uint32_t L = delta.len;
    assert_pile_invariants_32(delta.mask, delta.vals, L, delta.valBits);
    assert(L <= kStep2MaxLen32);
    assert(delta.valBits <= 28u);

    PiecePass32 out;
    uint32_t mF = delta.mask | (1u << L);
    uint32_t vF = delta.vals;
    uint32_t lF = L + 1u;
    uint32_t vbF = static_cast<uint32_t>(delta.valBits) + 2u;

    uint32_t m2 = 1u, v2 = 0u, l2 = 2u, vb2 = 2u;
    uint32_t mW = 0u, vW = 0u, lW = 0u, vbW = 0u;

    uint32_t active = 0u;
    uint32_t tricks = 0u;
    uint32_t turns  = 0u;
    uint32_t maxP2  = 2u;

    while (true) {
        assert_pile_invariants_32(mF, vF, lF, vbF);
        assert_pile_invariants_32(m2, v2, l2, vb2);
        assert_pile_invariants_32(mW, vW, lW, vbW);

        uint32_t act  = active;
        uint32_t mAct = (act == 0u) ? mF  : m2;
        uint32_t vAct = (act == 0u) ? vF  : v2;
        uint32_t lAct = (act == 0u) ? lF  : l2;
        uint32_t vbA  = (act == 0u) ? vbF : vb2;

        uint32_t mOth = (act == 0u) ? m2  : mF;
        uint32_t vOth = (act == 0u) ? v2  : vF;
        uint32_t lOth = (act == 0u) ? l2  : lF;
        uint32_t vbO  = (act == 0u) ? vb2 : vbF;

        // 1. Branchless asymmetric normal-play blank skip: is_gt = (kAct > kOth)
        const uint32_t cAct = ctz32_raw(mAct);
        const uint32_t kAct = (cAct < lAct) ? cAct : lAct;
        const uint32_t cOth = ctz32_raw(mOth);
        const uint32_t kOth = (cOth < lOth) ? cOth : lOth;

        const uint32_t is_gt    = static_cast<uint32_t>(kAct > kOth);
        const uint32_t m        = is_gt ? kOth : kAct;
        const uint32_t shiftAct = m + is_gt;

        mAct >>= shiftAct;
        lAct  -= shiftAct;
        mOth >>= m;
        lOth  -= m;

        uint32_t lenC  = 2u * m + is_gt;
        turns         += lenC;
        if (is_gt != 0u) {
            swap_pile_regs_32(mAct, vAct, lAct, vbA, mOth, vOth, lOth, vbO);
            act ^= 1u;
        }

        // 2. Mandatory pre-penalty empty-hand check
        if (lAct == 0u) {
            out.result.tricks = tricks;
            out.result.turns  = turns;
            out.result.crash  = (act == 0u) ? CrashType::CRASH_1 : CrashType::CRASH_2;
            out.max_p2_len    = static_cast<uint8_t>(maxP2);
            return out;
        }

        // 3. Initial court-card play transition (act = atk, oth = def)
        const uint32_t v0 = vAct & 3u;
        mAct >>= 1u;
        lAct  -= 1u;
        vAct >>= 2u;
        vbA   -= 2u;

        uint32_t maskC    = (1u << lenC);
        lenC             += 1u;
        uint32_t valsC    = v0;
        uint32_t valBitsC = 2u;
        turns            += 1u;
        uint32_t p        = v0 + 1u;

        // 4. Penalty resolution loop
        while (true) {
            const uint32_t z = ctz32_raw(mOth);
            if (z < p) {
                const uint32_t dv   = vOth & 3u;
                const uint32_t step = z + 1u;
                mOth >>= step;
                lOth  -= step;
                vOth >>= 2u;
                vbO   -= 2u;

                maskC    |= (1u << (lenC + z));
                lenC     += step;
                valsC    |= (dv << valBitsC);
                valBitsC += 2u;
                turns    += step;
                p         = dv + 1u;
                swap_pile_regs_32(mAct, vAct, lAct, vbA, mOth, vOth, lOth, vbO);
                act ^= 1u;
            } else {
                if (lOth < p) {
                    out.result.tricks = tricks;
                    out.result.turns  = turns + lOth;
                    out.result.crash  = (act == 1u) ? CrashType::CRASH_1 : CrashType::CRASH_2;
                    out.max_p2_len    = static_cast<uint8_t>(maxP2);
                    return out;
                }
                mOth  >>= p;
                lOth   -= p;
                lenC   += p;
                turns  += p;
                ++tricks;

                if (act == 0u) {
                    mF = mAct; vF = vAct; lF = lAct; vbF = vbA;
                    m2 = mOth; v2 = vOth; l2 = lOth; vb2 = vbO;
                    mW  |= (maskC << lW);
                    lW  += lenC;
                    vW  |= (valsC << vbW);
                    vbW += valBitsC;
                } else {
                    mF = mOth; vF = vOth; lF = lOth; vbF = vbO;
                    m2  = mAct | (maskC << lAct);
                    l2  = lAct + lenC;
                    v2  = vAct | (valsC << vbA);
                    vb2 = vbA + valBitsC;
                    if (l2 > maxP2) maxP2 = l2;
                }
                active = act;
                break;
            }
        }

        // 5. Trick boundary checks: Crash #2 (len(P2) == 0) has strict priority.
        if (l2 == 0u) {
            out.result.tricks = tricks;
            out.result.turns  = turns;
            out.result.crash  = CrashType::CRASH_2;
            out.max_p2_len    = static_cast<uint8_t>(maxP2);
            return out;
        }
        if (lF == 0u) {
            out.result.tricks = tricks;
            out.result.turns  = turns;
            out.max_p2_len    = static_cast<uint8_t>(maxP2);
            if (active == 0u && l2 == 2u && m2 == 1u && (v2 & 3u) == 0u) {
                const uint32_t outMask = (mW & ((1u << (L - 1u)) - 1u)) << 1u;
                const uint32_t outVb   = vbW - 2u;
                out.out_piece.mask     = outMask;
                out.out_piece.vals     = vW & ((1u << outVb) - 1u);
                out.out_piece.len      = static_cast<uint8_t>(L);
                out.out_piece.valBits  = static_cast<uint8_t>(outVb);
                assert_pile_invariants_32(out.out_piece.mask, out.out_piece.vals, L, outVb);
                out.result.crash       = CrashType::NONE;
                out.result.out_len     = static_cast<uint8_t>(L);
                out.result.is_vmm_out  = is_vmm_piece_32(outMask, L) ? 1u : 0u;
                return out;
            }
            out.result.crash = CrashType::CRASH_3;
            return out;
        }
    }
}

} // namespace bmn
