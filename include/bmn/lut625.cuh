#pragma once

#include <cassert>
#include <cstdint>

#include "bmn/bitboard32.cuh"
#include "bmn/types.hpp"

namespace bmn {

enum Lut625Status : uint32_t {
    LUT_NORMAL_P1  = 0u, // Front[0..5] exhausted; P1 to move in normal play with lC blanks
    LUT_PENALTY_P1 = 1u, // Front[0..5] exhausted; P2 attacking P1 with p_rem in [1, 4]
    LUT_CRASH_2    = 2u  // P2 emptied within Delta[0..5] (independent of Delta[6..L-1])
};

// 16-byte aligned prefix state for Delta[0..5] = "--" + d2 d3 d4 d5 (5^4 = 625 entries = 10,000 B).
struct alignas(16) Lut625Entry {
    uint32_t w0 = 0u; // m2:8 | mW:8 | mC:8 | status:2 | p_rem:3 | courts6:3
    uint32_t w1 = 0u; // v2:10 | vW:10 | vC:10 | pad:2
    uint32_t w2 = 0u; // l2:4 | lW:4 | lC:4 | vb2:4 | vbW:4 | vbC:4 | tricks:8
    uint32_t w3 = 0u; // turns:8 | maxP2:8 | pad:16

    BMN_HD uint32_t m2()     const { return w0 & 0xFFu; }
    BMN_HD uint32_t mW()     const { return (w0 >> 8u) & 0xFFu; }
    BMN_HD uint32_t mC()     const { return (w0 >> 16u) & 0xFFu; }
    BMN_HD uint32_t status() const { return (w0 >> 24u) & 3u; }
    BMN_HD uint32_t p_rem()  const { return (w0 >> 26u) & 7u; }
    BMN_HD uint32_t vb6()    const { return ((w0 >> 29u) & 7u) << 1u; }
    BMN_HD uint32_t v2()     const { return w1 & 0x3FFu; }
    BMN_HD uint32_t vW()     const { return (w1 >> 10u) & 0x3FFu; }
    BMN_HD uint32_t vC()     const { return (w1 >> 20u) & 0x3FFu; }
    BMN_HD uint32_t l2()     const { return w2 & 0xFu; }
    BMN_HD uint32_t lW()     const { return (w2 >> 4u) & 0xFu; }
    BMN_HD uint32_t lC()     const { return (w2 >> 8u) & 0xFu; }
    BMN_HD uint32_t vb2()    const { return (w2 >> 12u) & 0xFu; }
    BMN_HD uint32_t vbW()    const { return (w2 >> 16u) & 0xFu; }
    BMN_HD uint32_t vbC()    const { return (w2 >> 20u) & 0xFu; }
    BMN_HD uint32_t tricks() const { return (w2 >> 24u) & 0xFFu; }
    BMN_HD uint32_t turns()  const { return w3 & 0xFFu; }
    BMN_HD uint32_t maxP2()  const { return (w3 >> 8u) & 0xFFu; }
};
static_assert(sizeof(Lut625Entry) == 16u, "Lut625Entry must be 16 bytes");

// Branchless base-5 index for Delta[2..5] assuming Delta in V_{--} ((mask & 3u) == 0u).
BMN_HD inline uint32_t lut625_index(uint32_t mask, uint32_t vals) {
    uint32_t m = mask >> 2u, v = vals, idx = 0u;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t bit = m & 1u;
        idx = idx * 5u + (bit ? ((v & 3u) + 1u) : 0u);
        v >>= (bit << 1u);
        m >>= 1u;
    }
    return idx;
}

inline Lut625Entry pack_lut625_entry(uint32_t m2, uint32_t v2, uint32_t l2, uint32_t vb2,
                                     uint32_t mW, uint32_t vW, uint32_t lW, uint32_t vbW,
                                     uint32_t mC, uint32_t vC, uint32_t lC, uint32_t vbC,
                                     uint32_t status, uint32_t p_rem, uint32_t courts6,
                                     uint32_t tricks, uint32_t turns, uint32_t maxP2) {
    assert(m2 < 256u && mW < 256u && mC < 256u && status <= 2u && p_rem <= 4u && courts6 <= 4u);
    assert(v2 < 1024u && vW < 1024u && vC < 1024u);
    assert(l2 <= 8u && lW <= 8u && lC <= 8u && vb2 <= 10u && vbW <= 10u && vbC <= 10u);
    assert(tricks < 256u && turns < 256u && maxP2 < 256u);
    return Lut625Entry{
        m2 | (mW << 8u) | (mC << 16u) | (status << 24u) | (p_rem << 26u) | (courts6 << 29u),
        v2 | (vW << 10u) | (vC << 20u),
        l2 | (lW << 4u) | (lC << 8u) | (vb2 << 12u) | (vbW << 16u) | (vbC << 20u) | (tricks << 24u),
        turns | (maxP2 << 8u)
    };
}

// Host builder for all 625 prefixes Delta[0..5] = "--" + d2 d3 d4 d5 (no trailing separator J).
inline void build_lut625(Lut625Entry table[kLut625Entries]) {
    for (uint32_t idx = 0u; idx < kLut625Entries; ++idx) {
        uint32_t tmp = idx, d[4] = {};
        for (int i = 3; i >= 0; --i) { d[i] = tmp % 5u; tmp /= 5u; }
        uint32_t mF = 0u, vF = 0u, vbF = 0u, courts6 = 0u;
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (d[i] != 0u) {
                mF |= (1u << (i + 2u));
                vF |= ((d[i] - 1u) << vbF);
                vbF += 2u;
                ++courts6;
            }
        }
        uint32_t lF = 6u, m2 = 1u, v2 = 0u, l2 = 2u, vb2 = 2u;
        uint32_t mW = 0u, vW = 0u, lW = 0u, vbW = 0u;
        uint32_t active = 0u, tricks = 0u, turns = 0u, maxP2 = 2u;
        while (true) {
            uint32_t act = active;
            uint32_t mA = act ? m2 : mF, vA = act ? v2 : vF, lA = act ? l2 : lF, vbA = act ? vb2 : vbF;
            uint32_t mO = act ? mF : m2, vO = act ? vF : v2, lO = act ? lF : l2, vbO = act ? vbF : vb2;
            const uint32_t cA = ctz32_raw(mA), kA = (cA < lA) ? cA : lA;
            const uint32_t cO = ctz32_raw(mO), kO = (cO < lO) ? cO : lO;
            const uint32_t is_gt = static_cast<uint32_t>(kA > kO), m = is_gt ? kO : kA;
            mA >>= (m + is_gt); lA -= (m + is_gt);
            mO >>= m;           lO -= m;
            uint32_t lC = 2u * m + is_gt;
            turns += lC;
            if (is_gt) { swap_pile_regs_32(mA, vA, lA, vbA, mO, vO, lO, vbO); act ^= 1u; }
            if (lA == 0u) {
                const uint32_t st = act ? LUT_CRASH_2 : LUT_NORMAL_P1;
                table[idx] = pack_lut625_entry(act ? 0u : mO, act ? 0u : vO, act ? 0u : lO, act ? 0u : vbO,
                                               mW, vW, lW, vbW, 0u, 0u, lC, 0u, st, 0u, courts6,
                                               tricks, turns, maxP2);
                break;
            }
            const uint32_t v0 = vA & 3u;
            mA >>= 1u; lA -= 1u; vA >>= 2u; vbA -= 2u;
            uint32_t mC = (1u << lC), vC = v0, vbC = 2u, p = v0 + 1u;
            lC += 1u; turns += 1u;
            bool done = false;
            while (true) {
                const uint32_t z = ctz32_raw(mO);
                if (z < p) {
                    const uint32_t dv = vO & 3u, step = z + 1u;
                    mO >>= step; lO -= step; vO >>= 2u; vbO -= 2u;
                    mC |= (1u << (lC + z)); lC += step; vC |= (dv << vbC); vbC += 2u; turns += step;
                    p = dv + 1u;
                    swap_pile_regs_32(mA, vA, lA, vbA, mO, vO, lO, vbO);
                    act ^= 1u;
                } else if (lO < p) {
                    lC += lO; turns += lO;
                    table[idx] = pack_lut625_entry(act ? mA : 0u, act ? vA : 0u, act ? lA : 0u, act ? vbA : 0u,
                                                   mW, vW, lW, vbW, mC, vC, lC, vbC,
                                                   act ? LUT_PENALTY_P1 : LUT_CRASH_2, act ? (p - lO) : 0u,
                                                   courts6, tricks, turns, maxP2);
                    done = true;
                    break;
                } else {
                    mO >>= p; lO -= p; lC += p; turns += p; ++tricks;
                    if (act == 0u) {
                        mF = mA; vF = vA; lF = lA; vbF = vbA; m2 = mO; v2 = vO; l2 = lO; vb2 = vbO;
                        mW |= (mC << lW); lW += lC; vW |= (vC << vbW); vbW += vbC;
                    } else {
                        mF = mO; vF = vO; lF = lO; vbF = vbO;
                        m2 = mA | (mC << lA); l2 = lA + lC; v2 = vA | (vC << vbA); vb2 = vbA + vbC;
                        if (l2 > maxP2) maxP2 = l2;
                    }
                    active = act;
                    break;
                }
            }
            if (done) break;
            if (l2 == 0u || (lF == 0u && active == 0u)) {
                table[idx] = pack_lut625_entry(l2 ? m2 : 0u, l2 ? v2 : 0u, l2, l2 ? vb2 : 0u,
                                               mW, vW, lW, vbW, 0u, 0u, 0u, 0u,
                                               l2 ? LUT_NORMAL_P1 : LUT_CRASH_2, 0u, courts6,
                                               tricks, turns, maxP2);
                break;
            }
        }
    }
}

// Trick-boundary state between 16-trick quanta (8 uint32_t registers).
// Terminal checks (lO == 0 or lA == 0) execute BEFORE packing so lF,vbF,l2,vb2,lW,vbW <= 31 strictly.
struct SuspendedPass32 {
    uint32_t mF, vF, m2, v2, mW, vW;
    uint32_t lens; // lF:5 | vbF:5 | l2:5 | vb2:5 | lW:5 | vbW:5 | active:1 | unused:1
    uint32_t passTricks;
};

BMN_HD inline uint32_t pack_lens_32(uint32_t lF, uint32_t vbF, uint32_t l2, uint32_t vb2,
                                    uint32_t lW, uint32_t vbW, uint32_t active) {
    return lF | (vbF << 5u) | (l2 << 10u) | (vb2 << 15u) | (lW << 20u) | (vbW << 25u) | (active << 30u);
}

// Finish penalty loop and evaluate trick boundary BEFORE 5-bit packing (prevents L=29 32-card wrap).
// Returns: 0 = in-progress trick boundary, 1 = CRASH_1, 2 = CRASH_2, 3 = CRASH_3, 4 = CLEAN_PASS.
BMN_HD inline uint32_t finish_penalty_32(uint32_t act, uint32_t L,
                                         uint32_t mA, uint32_t vA, uint32_t lA, uint32_t vbA,
                                         uint32_t mO, uint32_t vO, uint32_t lO, uint32_t vbO,
                                         uint32_t mC, uint32_t vC, uint32_t lC, uint32_t vbC,
                                         uint32_t p, SuspendedPass32& st,
                                         uint32_t& outMask, uint32_t& outVals) {
    while (true) {
        const uint32_t z = ctz32_raw(mO);
        if (z < p) {
            const uint32_t dv = vO & 3u, step = z + 1u;
            mO >>= step; lO -= step; vO >>= 2u; vbO -= 2u;
            mC |= (1u << (lC + z)); lC += step; vC |= (dv << vbC); vbC += 2u;
            p = dv + 1u;
            swap_pile_regs_32(mA, vA, lA, vbA, mO, vO, lO, vbO);
            act ^= 1u;
        } else if (lO < p) {
            return act ? 1u : 2u;
        } else {
            mO >>= p; lO -= p; lC += p;
            st.passTricks += 1u;
            uint32_t lW = (st.lens >> 20u) & 31u, vbW = (st.lens >> 25u) & 31u;
            if (act == 0u) {
                if (lO == 0u) return 2u; // Crash #2 priority before packing
                const uint32_t nmW = st.mW | (mC << lW);
                const uint32_t nvW = st.vW | (vC << vbW);
                const uint32_t nvbW = vbW + vbC;
                if (lA == 0u) {
                    if (lO == 2u && mO == 1u && (vO & 3u) == 0u) {
                        const uint32_t outVb = nvbW - 2u;
                        outMask = (nmW & ((1u << (L - 1u)) - 1u)) << 1u;
                        outVals = nvW & ((1u << outVb) - 1u);
                        return 4u;
                    }
                    return 3u;
                }
                st.mF = mA; st.vF = vA; st.m2 = mO; st.v2 = vO;
                st.mW = nmW; st.vW = nvW;
                st.lens = pack_lens_32(lA, vbA, lO, vbO, lW + lC, nvbW, 0u);
            } else {
                if (lO == 0u) return 3u; // P2 won final trick (l2 >= 2) -> Crash #3 before packing
                st.mF = mO; st.vF = vO;
                st.m2 = mA | (mC << lA); st.v2 = vA | (vC << vbA);
                st.lens = pack_lens_32(lO, vbO, lA + lC, vbA + vbC, lW, vbW, 1u);
            }
            return 0u;
        }
    }
}

BMN_HD inline uint32_t step_normal_to_boundary_32(uint32_t act, uint32_t L, uint32_t initLC,
                                                  uint32_t mA, uint32_t vA, uint32_t lA, uint32_t vbA,
                                                  uint32_t mO, uint32_t vO, uint32_t lO, uint32_t vbO,
                                                  SuspendedPass32& st,
                                                  uint32_t& outMask, uint32_t& outVals) {
    const uint32_t cA = ctz32_raw(mA), kA = (cA < lA) ? cA : lA;
    const uint32_t cO = ctz32_raw(mO), kO = (cO < lO) ? cO : lO;
    const uint32_t is_gt = static_cast<uint32_t>(kA > kO), m = is_gt ? kO : kA;
    mA >>= (m + is_gt); lA -= (m + is_gt);
    mO >>= m;           lO -= m;
    const uint32_t lC = initLC + 2u * m + is_gt;
    if (is_gt) { swap_pile_regs_32(mA, vA, lA, vbA, mO, vO, lO, vbO); act ^= 1u; }
    if (lA == 0u) return act ? 2u : 1u;
    const uint32_t v0 = vA & 3u;
    mA >>= 1u; lA -= 1u; vA >>= 2u; vbA -= 2u;
    return finish_penalty_32(act, L, mA, vA, lA, vbA, mO, vO, lO, vbO,
                             1u << lC, v0, lC + 1u, 2u, v0 + 1u, st, outMask, outVals);
}

BMN_HD inline uint32_t init_pass_lut_32(uint32_t mask, uint32_t vals, uint32_t L, uint32_t totalVb,
                                        const Lut625Entry& e, SuspendedPass32& st,
                                        uint32_t& outMask, uint32_t& outVals) {
    st.passTricks = e.tricks();
    if (e.status() == LUT_CRASH_2) return 2u;
    const uint32_t vb6 = e.vb6();
    const uint32_t mF = (mask >> 6u) | (1u << (L - 6u)), vF = vals >> vb6;
    const uint32_t lF = L - 5u, vbF = totalVb - vb6 + 2u;
    st.mW = e.mW(); st.vW = e.vW();
    st.lens = pack_lens_32(0u, 0u, 0u, 0u, e.lW(), e.vbW(), 0u);
    if (e.status() == LUT_PENALTY_P1) {
        return finish_penalty_32(1u, L, e.m2(), e.v2(), e.l2(), e.vb2(), mF, vF, lF, vbF,
                                 e.mC(), e.vC(), e.lC(), e.vbC(), e.p_rem(), st, outMask, outVals);
    }
    return step_normal_to_boundary_32(0u, L, e.lC(), mF, vF, lF, vbF,
                                      e.m2(), e.v2(), e.l2(), e.vb2(), st, outMask, outVals);
}

} // namespace bmn
