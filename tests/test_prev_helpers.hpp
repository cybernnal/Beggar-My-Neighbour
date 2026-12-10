#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/catalog_fmt.hpp"
#include "bmn/piece_harness.hpp"
#include "bmn/ref_sim.hpp"
#include "bmn/reverse_piece.hpp"

namespace bmn::test_util {

inline Pile64 pile_from_str(const std::string& s) {
    std::vector<Card> cards;
    const bool ok = parse_cards(s, cards);
    if (!ok) return Pile64{};
    return encode_pile_64(cards.data(), static_cast<uint8_t>(cards.size()));
}

inline std::string pile_to_str(const Pile64& p) {
    std::vector<Card> cards(p.len);
    decode_pile_64(p, cards.data());
    return cards_to_string(cards);
}

inline uint32_t add_synth_flywheel(FlywheelCatalog& cat,
                                   const std::string& p_str,
                                   const std::vector<uint16_t>& phase_tricks,
                                   uint8_t max_p2 = 4u) {
    const Pile64 p = pile_from_str(p_str);
    const CardCounts cc = piece_hist_64(p.mask, p.vals, p.len);
    FlywheelRecord r{};
    std::memcpy(r.hist, cc.c, 5u);
    r.len          = p.len;
    r.cycle_len    = static_cast<uint16_t>(phase_tricks.size());
    r.phase_offset = static_cast<uint32_t>(cat.phases.size());
    r.min_pass_tricks = 0xFFFFu;
    r.max_pass_tricks = 0u;
    r.max_p2_len      = max_p2;
    for (uint16_t t : phase_tricks) {
        r.cycle_tricks += t;
        r.cycle_turns  += static_cast<uint32_t>(t) * 4u;
        r.min_pass_tricks = std::min(r.min_pass_tricks, t);
        r.max_pass_tricks = std::max(r.max_pass_tricks, t);
        cat.phases.push_back(PhaseEntry{p.mask, static_cast<uint32_t>(p.vals), t,
                                        static_cast<uint16_t>(t * 4u)});
    }
    const uint32_t idx = static_cast<uint32_t>(cat.records.size());
    cat.records.push_back(r);
    return idx;
}

inline uint32_t add_synth_fuse(FuseCatalog& cat,
                               const std::string& p_str,
                               uint8_t crash_type,
                               uint16_t depth_k,
                               uint32_t clean_tricks,
                               uint16_t crash_tricks) {
    const Pile64 p = pile_from_str(p_str);
    const CardCounts cc = piece_hist_64(p.mask, p.vals, p.len);
    FuseRecord f{};
    f.mask         = p.mask;
    f.vals         = static_cast<uint32_t>(p.vals);
    std::memcpy(f.hist, cc.c, 5u);
    f.len          = p.len;
    f.crash_type   = crash_type;
    f.flags        = is_vmm_piece_64(p.mask, p.len) ? kFuseFlagVmm : 0u;
    f.depth_k      = depth_k;
    f.clean_tricks = clean_tricks;
    f.crash_tricks = crash_tricks;
    const uint32_t idx = static_cast<uint32_t>(cat.records.size());
    cat.records.push_back(f);
    return idx;
}

inline std::vector<Card> make_sorted_multiset(uint8_t n_b,
                                              uint8_t n_j,
                                              uint8_t n_q,
                                              uint8_t n_k,
                                              uint8_t n_a) {
    std::vector<Card> v;
    v.insert(v.end(), n_b, Card::BLANK);
    v.insert(v.end(), n_j, Card::JACK);
    v.insert(v.end(), n_q, Card::QUEEN);
    v.insert(v.end(), n_k, Card::KING);
    v.insert(v.end(), n_a, Card::ACE);
    return v;
}

inline bool next_card_perm(std::vector<Card>& v) {
    return std::next_permutation(v.begin(), v.end(), [](Card a, Card b) {
        return static_cast<uint8_t>(a) < static_cast<uint8_t>(b);
    });
}

inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

inline bool states_equal(const GameState64& a, const GameState64& b) {
    return a.active == b.active &&
           a.mask[0] == b.mask[0] && a.mask[1] == b.mask[1] &&
           a.vals[0] == b.vals[0] && a.vals[1] == b.vals[1] &&
           a.len[0] == b.len[0] && a.len[1] == b.len[1] &&
           a.valBits[0] == b.valBits[0] && a.valBits[1] == b.valBits[1];
}

inline bool state91_less(const State91& a, const State91& b) {
    return (a.hi != b.hi) ? (a.hi < b.hi) : (a.lo < b.lo);
}

inline bool verify_finv_extend_sample() {
    // Seed with a known clean-pass image in L=11 (8-,1J,1Q,1K) and extend depth via f^{-1}.
    std::vector<Card> ms = make_sorted_multiset(8u, 1u, 1u, 1u, 0u);
    std::vector<FuseRecord> roots;
    do {
        const Pile64 d = encode_pile_64(ms.data(), 11u);
        const PiecePass64 pp = eval_piece_64(d);
        if (pp.result.crash != CrashType::NONE && starts_with_blank_64(d.mask, 11u)) {
            const CardCounts cc = piece_hist_64(d.mask, d.vals, 11u);
            FuseRecord f{};
            f.mask = d.mask; f.vals = static_cast<uint32_t>(d.vals);
            std::memcpy(f.hist, cc.c, 5u);
            f.len = 11u; f.crash_type = static_cast<uint8_t>(pp.result.crash);
            f.depth_k = 0u; f.crash_tricks = static_cast<uint16_t>(pp.result.tricks);
            f.crash_turns = static_cast<uint16_t>(pp.result.turns);
            roots.push_back(f);
        }
    } while (next_card_perm(ms));
    FuseExtendOptions opts{};
    opts.max_extra_depth = 3u;
    const auto ext = extend_fuse_roots_finv(roots, opts);
    if (ext.empty()) return false;
    for (const FuseRecord& e : ext) {
        if ((e.flags & kFuseFlagFinvExt) == 0u || e.depth_k == 0u) return false;
        Pile64 cur = piece_to_pile64(e.mask, e.vals, e.len);
        uint32_t ct = 0u, cu = 0u;
        for (uint16_t r = 0u; r < e.depth_k; ++r) {
            const PiecePass64 step = eval_piece_64(cur);
            if (step.result.crash != CrashType::NONE) return false;
            ct += step.result.tricks; cu += step.result.turns; cur = step.out_piece;
        }
        const PiecePass64 fin = eval_piece_64(cur);
        if (static_cast<uint8_t>(fin.result.crash) != e.crash_type) return false;
        if (ct != e.clean_tricks || cu != e.clean_turns) return false;
    }
    return true;
}

} // namespace bmn::test_util
