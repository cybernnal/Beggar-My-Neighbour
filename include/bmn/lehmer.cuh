#pragma once

#include <cassert>
#include <cstdint>

#include "bmn/types.hpp"

namespace bmn {

// Exact division of x by d (1 <= d <= 29) when d is mathematically guaranteed to divide x.
// Uses x = q * (odd * 2^shift) => q = (x >> shift) * odd_inv_mod_2^64 (zero HW division).
struct ExactDiv64 {
    uint64_t odd_inv = 1ULL;
    uint8_t  shift   = 0u;
    uint8_t  pad[7]  = {};
};

constexpr uint64_t invert_odd_u64(uint64_t a) {
    uint64_t x = 1ULL;
    for (int i = 0; i < 6; ++i) {
        x *= (2ULL - a * x);
    }
    return x;
}

constexpr ExactDiv64 make_exact_div64(uint32_t d) {
    ExactDiv64 e{};
    if (d <= 1u) return e;
    uint8_t s = 0u;
    while ((d & 1u) == 0u) {
        d >>= 1u;
        ++s;
    }
    e.odd_inv = invert_odd_u64(static_cast<uint64_t>(d));
    e.shift   = s;
    return e;
}

// Constant-memory parameters for Lehmer ranking/unranking over V_{--} suffixes (len S = L - 2 <= 27).
struct VmmLehmerParams {
    uint64_t   total_vmm = 0ULL;
    ExactDiv64 div[30];
    uint8_t    hist[5]   = {}; // Full piece histogram [0]=-, [1]=J, [2]=Q, [3]=K, [4]=A
    uint8_t    rem[5]    = {}; // Suffix histogram after stripping leading "--"
    uint8_t    len       = 0u; // L in [2, 29]
    uint8_t    total_vb  = 0u; // 2 * (hist[1] + hist[2] + hist[3] + hist[4])
    uint8_t    suffix_len = 0u; // S = L - 2
    uint8_t    pad[3]    = {};
};

inline uint64_t multinomial_u64(const uint8_t counts[5]) {
    uint64_t binom[31][31] = {};
    for (uint32_t n = 0u; n <= 30u; ++n) {
        binom[n][0] = 1ULL;
        binom[n][n] = 1ULL;
        for (uint32_t k = 1u; k < n; ++k) {
            binom[n][k] = binom[n - 1u][k - 1u] + binom[n - 1u][k];
        }
    }
    uint32_t rem = 0u;
    for (int i = 0; i < 5; ++i) rem += counts[i];
    assert(rem <= 30u);
    uint64_t acc = 1ULL;
    for (int i = 0; i < 4; ++i) {
        const uint64_t b = binom[rem][counts[i]];
        assert(b == 0ULL || acc <= UINT64_MAX / b);
        acc *= b;
        rem -= counts[i];
    }
    return acc;
}

inline VmmLehmerParams make_vmm_lehmer_params(const CardCounts& hist) {
    VmmLehmerParams p{};
    const uint8_t L = hist.total();
    assert(L >= 2u && L <= kStep2MaxLen32);
    assert(hist.c[0] >= 2u);
    assert(hist.courts() <= 14u);
    for (int i = 0; i < 5; ++i) {
        p.hist[i] = hist.c[i];
        p.rem[i]  = hist.c[i];
    }
    p.rem[0]     = static_cast<uint8_t>(p.rem[0] - 2u);
    p.len        = L;
    p.suffix_len = static_cast<uint8_t>(L - 2u);
    p.total_vb   = static_cast<uint8_t>(hist.courts() * 2u);
    p.total_vmm  = multinomial_u64(p.rem);
    for (uint32_t d = 0u; d < 30u; ++d) {
        p.div[d] = make_exact_div64(d);
    }
    return p;
}

BMN_HD inline uint64_t div_exact_small(uint64_t x, const ExactDiv64& d) {
    return (x >> d.shift) * d.odd_inv;
}

// Unrank index rank in [0, p.total_vmm) into compressed 32-bit V_{--} piece (bits 0, 1 are 0).
BMN_HD inline void unrank_vmm_32(uint64_t rank,
                                 const VmmLehmerParams& p,
                                 uint32_t& out_mask,
                                 uint32_t& out_vals) {
    uint32_t r0 = p.rem[0], r1 = p.rem[1], r2 = p.rem[2], r3 = p.rem[3], r4 = p.rem[4];
    uint64_t total = p.total_vmm;
    uint32_t mask = 0u;
    uint32_t vals = 0u;
    uint32_t vb   = 0u;
    const uint32_t S = p.suffix_len;

    for (uint32_t i = 0u; i < S; ++i) {
        const ExactDiv64 d = p.div[S - i];
        uint64_t b = 0ULL;
        if (r0 != 0u) {
            b = div_exact_small(total * r0, d);
            if (rank < b) { --r0; total = b; continue; }
            rank -= b;
        }
        if (r1 != 0u) {
            b = div_exact_small(total * r1, d);
            if (rank < b) {
                --r1; total = b;
                mask |= (1u << (i + 2u));
                vb += 2u; // JACK value bits are 00
                continue;
            }
            rank -= b;
        }
        if (r2 != 0u) {
            b = div_exact_small(total * r2, d);
            if (rank < b) {
                --r2; total = b;
                mask |= (1u << (i + 2u));
                vals |= (1u << vb);
                vb += 2u;
                continue;
            }
            rank -= b;
        }
        if (r3 != 0u) {
            b = div_exact_small(total * r3, d);
            if (rank < b) {
                --r3; total = b;
                mask |= (1u << (i + 2u));
                vals |= (2u << vb);
                vb += 2u;
                continue;
            }
            rank -= b;
        }
        b = div_exact_small(total * r4, d);
        --r4;
        total = b;
        mask |= (1u << (i + 2u));
        vals |= (3u << vb);
        vb += 2u;
    }
    out_mask = mask;
    out_vals = vals;
}

// Inverse Lehmer ranking: map a V_{--} piece matching histogram p back to [0, p.total_vmm).
BMN_HD inline uint64_t rank_vmm_32(uint32_t mask, uint32_t vals, const VmmLehmerParams& p) {
    uint32_t r0 = p.rem[0], r1 = p.rem[1], r2 = p.rem[2], r3 = p.rem[3], r4 = p.rem[4];
    uint64_t total = p.total_vmm;
    uint64_t rank  = 0ULL;
    uint32_t m = mask >> 2u;
    uint32_t v = vals;
    const uint32_t S = p.suffix_len;

    for (uint32_t i = 0u; i < S; ++i) {
        const ExactDiv64 d = p.div[S - i];
        const uint32_t bit = m & 1u;
        const uint32_t card = bit ? ((v & 3u) + 1u) : 0u;
        v >>= (bit << 1u);
        m >>= 1u;

        if (card == 0u) {
            total = div_exact_small(total * r0, d);
            --r0;
        } else {
            if (r0 != 0u) rank += div_exact_small(total * r0, d);
            if (card == 1u) {
                total = div_exact_small(total * r1, d);
                --r1;
            } else {
                if (r1 != 0u) rank += div_exact_small(total * r1, d);
                if (card == 2u) {
                    total = div_exact_small(total * r2, d);
                    --r2;
                } else {
                    if (r2 != 0u) rank += div_exact_small(total * r2, d);
                    if (card == 3u) {
                        total = div_exact_small(total * r3, d);
                        --r3;
                    } else {
                        if (r3 != 0u) rank += div_exact_small(total * r3, d);
                        total = div_exact_small(total * r4, d);
                        --r4;
                    }
                }
            }
        }
    }
    return rank;
}

// Compute GCD on host to pick a coprime stride for collision-free stratified V_{--} walks.
inline uint64_t gcd_u64(uint64_t a, uint64_t b) {
    while (b != 0ULL) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline uint64_t choose_coprime_stride(uint64_t n) {
    if (n <= 2ULL) return 1ULL;
    // Golden-ratio fractional step near 0.6180339887 * n, adjusted until gcd(s, n) == 1.
    uint64_t s = static_cast<uint64_t>(static_cast<double>(n) * 0.6180339887498948482);
    if (s == 0ULL || s >= n) s = 1ULL;
    s |= 1ULL;
    while (s >= n || gcd_u64(s, n) != 1ULL) {
        s = (s + 2ULL) % n;
        if (s == 0ULL) s = 1ULL;
    }
    return s;
}

// Overflow-safe (a + b) % mod for a, b < mod, and modular stride index via 128-bit emulation.
BMN_HD inline uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t mod) {
    // mod <= 10^{14} for all BMN L <= 29 tuples; Russian peasant avoids overflow cleanly.
    uint64_t res = 0ULL;
    a %= mod;
    while (b != 0ULL) {
        if ((b & 1ULL) != 0ULL) {
            const uint64_t rem = mod - res;
            res = (a >= rem) ? (a - rem) : (res + a);
        }
        const uint64_t rem = mod - a;
        a = (a >= rem) ? (a - rem) : (a + a);
        b >>= 1u;
    }
    return res;
}

} // namespace bmn
