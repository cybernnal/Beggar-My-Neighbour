#pragma once

#include <cassert>
#include <cstdint>

#include "bmn/bitboard64.hpp"
#include "bmn/types.hpp"

namespace bmn {

// Output of a J- local piece pass f(Delta) on 64-bit split-bitboards.
// Valid for all L <= 60 and court_cards(Delta) <= 29 (total cards L+3 <= 63, courts <= 31).
struct PiecePass64 {
    PieceResult result;
    Pile64      out_piece;       // f(Delta) = -W' when result.crash == CrashType::NONE
    uint8_t     max_p2_len = 2u; // Peak len(P2) reached during pass (for Stage A check)
};

// V_{--} prefix dominance helpers (mandatory leading "--" for clean-passing graph nodes).
BMN_HD constexpr bool is_vmm_piece_64(uint64_t mask, uint8_t len) {
    return len >= kVmmPrefixLen && (mask & 3ULL) == 0ULL;
}

BMN_HD constexpr bool starts_with_blank_64(uint64_t mask, uint8_t len) {
    return len >= 1u && (mask & 1ULL) == 0ULL;
}

// Returns true iff piece starts with "- C" (guaranteed Crash #2 at r = 2).
BMN_HD constexpr bool is_minus_court_crash2_64(uint64_t mask, uint8_t len) {
    return len >= 2u && (mask & 3ULL) == 2ULL;
}

// Evaluate one local J- piece pass f(Delta) in pure scalar 64-bit registers (zero CUDA lmem).
// Initial state: Front = Delta J, Back = empty, P2 = J-, P1 (0) to move.
// Crash #2 (len(P2) == 0) has strict priority over Front-empty at trick boundaries.
BMN_HD inline PiecePass64 eval_piece_64(const Pile64& delta) {
    assert_pile_invariants_64(delta.mask, delta.vals, delta.len, delta.valBits);
    assert(delta.len <= 60u);
    assert(delta.valBits <= 58u); // delta courts <= 29 (+2 Jacks = 31 <= 31)

    PiecePass64 out;
    const uint8_t L = delta.len;

    // Front = Delta J (append J = court val 0 at index L); P2 = J-.
    uint64_t mF = delta.mask | (1ULL << L), vF = delta.vals;
    uint8_t  lF = static_cast<uint8_t>(L + 1u), vbF = static_cast<uint8_t>(delta.valBits + 2u);

    uint64_t m2 = 1ULL, v2 = 0ULL;
    uint8_t  l2 = 2u,   vb2 = 2u;

    uint64_t maskBack = 0ULL, valsBack = 0ULL;
    uint8_t  lenBack  = 0u,   valBitsBack = 0u;

    uint8_t  active = 0u;
    uint32_t tricks = 0u;
    uint32_t turns  = 0u;
    out.max_p2_len  = 2u;

    while (true) {
        assert_pile_invariants_64(mF, vF, lF, vbF);
        assert_pile_invariants_64(m2, v2, l2, vb2);
        assert_pile_invariants_64(maskBack, valsBack, lenBack, valBitsBack);

        uint8_t  act  = active;
        uint64_t mAct = (act == 0u) ? mF  : m2;
        uint64_t vAct = (act == 0u) ? vF  : v2;
        uint8_t  lAct = (act == 0u) ? lF  : l2;
        uint8_t  vbA  = (act == 0u) ? vbF : vb2;

        uint64_t mOth = (act == 0u) ? m2  : mF;
        uint64_t vOth = (act == 0u) ? v2  : vF;
        uint8_t  lOth = (act == 0u) ? l2  : lF;
        uint8_t  vbO  = (act == 0u) ? vb2 : vbF;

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

        // 2. Mandatory pre-penalty empty-hand check
        if (lAct == 0u) {
            out.result.tricks = tricks;
            out.result.turns  = turns;
            out.result.crash  = (act == 0u) ? CrashType::CRASH_1 : CrashType::CRASH_2;
            return out;
        }

        // 3. Initial court-card play transition (act = atk, oth = def)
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

        // 4. Penalty resolution loop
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
                    out.result.tricks = tricks;
                    out.result.turns  = turns;
                    out.result.crash  = (act == 1u) ? CrashType::CRASH_1 : CrashType::CRASH_2;
                    return out;
                }
                mOth  >>= p;
                lOth    = static_cast<uint8_t>(lOth - p);
                lenC    = static_cast<uint8_t>(lenC + p);
                turns  += p;
                ++tricks;

                if (act == 0u) {
                    mF = mAct; vF = vAct; lF = lAct; vbF = vbA;
                    m2 = mOth; v2 = vOth; l2 = lOth; vb2 = vbO;
                    maskBack    |= (maskC << lenBack);
                    lenBack      = static_cast<uint8_t>(lenBack + lenC);
                    valsBack    |= (valsC << valBitsBack);
                    valBitsBack  = static_cast<uint8_t>(valBitsBack + valBitsC);
                } else {
                    mF = mOth; vF = vOth; lF = lOth; vbF = vbO;
                    m2 = mAct | (maskC << lAct);
                    l2 = static_cast<uint8_t>(lAct + lenC);
                    v2 = vAct | (valsC << vbA);
                    vb2 = static_cast<uint8_t>(vbA + valBitsC);
                    if (l2 > out.max_p2_len) out.max_p2_len = l2;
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
            return out;
        }
        if (lF == 0u) {
            out.result.tricks = tricks;
            out.result.turns  = turns;
            const bool p2_is_j_blank = (l2 == 2u && m2 == 1ULL && (v2 & 3ULL) == 0ULL);
            if (active == 0u && p2_is_j_blank) {
                assert(L >= 1u && lenBack == static_cast<uint8_t>(L + 1u));
                assert(((maskBack >> (L - 1u)) & 1ULL) == 1ULL);
                assert(((maskBack >> L) & 1ULL) == 0ULL);
                assert(valBitsBack >= 2u && ((valsBack >> (valBitsBack - 2u)) & 3ULL) == 0ULL);

                const uint64_t maskWprime = maskBack & ((1ULL << (L - 1u)) - 1ULL);
                out.out_piece.mask    = maskWprime << 1u;
                out.out_piece.len     = L;
                out.out_piece.valBits = static_cast<uint8_t>(valBitsBack - 2u);
                out.out_piece.vals    = valsBack & ((1ULL << out.out_piece.valBits) - 1ULL);
                assert_pile_invariants_64(out.out_piece.mask, out.out_piece.vals,
                                          out.out_piece.len, out.out_piece.valBits);

                out.result.crash      = CrashType::NONE;
                out.result.out_len    = L;
                out.result.is_vmm_out = is_vmm_piece_64(out.out_piece.mask, L) ? 1u : 0u;
                return out;
            }
            out.result.crash = CrashType::CRASH_3;
            return out;
        }
    }
}

} // namespace bmn
