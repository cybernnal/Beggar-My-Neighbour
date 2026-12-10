#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/piece_harness.hpp"
#include "bmn/ref_sim.hpp"
#include "test_vectors.hpp"

namespace {

using namespace bmn;
using namespace bmn::test_vectors;

#define BMN_CHECK(cond, msg)                                                   \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,     \
                         (msg));                                               \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

void test_bit_primitives() {
    BMN_CHECK(ctz64_safe(0ULL) == 64u, "ctz64_safe(0) == 64");
    BMN_CHECK(ctz64_safe(1ULL) == 0u, "ctz64_safe(1) == 0");
    BMN_CHECK(ctz64_safe(1ULL << 63u) == 63u, "ctz64_safe(MSB) == 63");
    BMN_CHECK(lzcnt64_safe(0ULL) == 64u, "lzcnt64_safe(0) == 64");
    BMN_CHECK(lzcnt64_safe(1ULL) == 63u, "lzcnt64_safe(1) == 63");
    BMN_CHECK(lzcnt64_safe(1ULL << 63u) == 0u, "lzcnt64_safe(MSB) == 0");
    BMN_CHECK(popcount64(0ULL) == 0u, "popcount64(0) == 0");
    BMN_CHECK(popcount64(0x000FFFFFFFFFFFFFULL) == 52u, "popcount64(52 bits) == 52");
}

void test_deck_validator() {
    std::vector<Card> p1, p2;
    BMN_CHECK(parse_cards(kNesslerDeal.p1, p1), "parse Nessler P1");
    BMN_CHECK(parse_cards(kNesslerDeal.p2, p2), "parse Nessler P2");
    BMN_CHECK(validate_standard_deal(p1, p2, true), "Nessler valid 26/26");

    std::vector<Card> bad;
    BMN_CHECK(!parse_cards("---X---", bad), "invalid char rejected");
    p1[0] = Card::ACE;
    BMN_CHECK(!validate_standard_deal(p1, p2, true), "corrupted histogram rejected");
}

void test_golden_deal(const GoldenDeal& d) {
    std::vector<Card> p1, p2;
    BMN_CHECK(parse_cards(d.p1, p1), d.name);
    BMN_CHECK(parse_cards(d.p2, p2), d.name);
    BMN_CHECK(validate_standard_deal(p1, p2, d.balanced_26), d.name);

    const GameResult ref_res = simulate_game_ref(p1, p2, d.starting_active, T_max, 0u);
    const GameState64 st = make_game_state_64(
        p1.data(), static_cast<uint8_t>(p1.size()),
        p2.data(), static_cast<uint8_t>(p2.size()), d.starting_active);
    const GameResult bb_res = simulate_game_64(st, T_fast, T_max);

    BMN_CHECK(ref_res.status == d.expected_status, "ref_sim status mismatch");
    BMN_CHECK(bb_res.status == d.expected_status, "bitboard64 status mismatch");

    if (d.expected_status == GameStatus::FINITE) {
        BMN_CHECK(ref_res.tricks == d.expected_tricks && bb_res.tricks == d.expected_tricks, d.name);
        BMN_CHECK(ref_res.turns == d.expected_turns && bb_res.turns == d.expected_turns, d.name);
        BMN_CHECK(ref_res.winner == bb_res.winner, "winner mismatch");
    } else if (d.expected_status == GameStatus::INFINITE_CYCLE) {
        BMN_CHECK(ref_res.cycle_period == d.expected_cycle_period, "ref period mismatch");
        BMN_CHECK(bb_res.cycle_period == d.expected_cycle_period, "bb period mismatch");
        BMN_CHECK(bb_res.winner == 0xFFu && ref_res.winner == 0xFFu, "infinite winner 0xFF");
    }
    std::printf("[PASS] %s (status=%u tricks=%u turns=%u period=%u)\n",
                d.name, static_cast<unsigned>(bb_res.status),
                bb_res.tricks, bb_res.turns, bb_res.cycle_period);
}

void test_casella_exact_474_turns() {
    std::vector<Card> p1, p2;
    BMN_CHECK(parse_cards(kCasellaDeal.p1, p1) && parse_cards(kCasellaDeal.p2, p2), "parse Casella");
    GameState64 st = make_game_state_64(p1.data(), 26u, p2.data(), 26u, 0u);

    std::map<std::pair<uint64_t, uint32_t>, std::pair<uint32_t, uint32_t>> seen;
    uint32_t tricks = 0u, turns = 0u;
    uint8_t winner = 0xFFu;
    State91 s0 = pack91(st);
    seen[{s0.lo, s0.hi}] = {0u, 0u};

    bool found = false;
    for (uint32_t step = 0u; step < 200u; ++step) {
        BMN_CHECK(step_trick_64(st, turns, winner), "Casella must not terminate");
        ++tricks;
        State91 s = pack91(st);
        auto it = seen.find({s.lo, s.hi});
        if (it != seen.end()) {
            BMN_CHECK(tricks == kCasellaFirstRepeatTrick, "Casella repeat trick == 66");
            BMN_CHECK(turns == kCasellaFirstRepeatTurn, "Casella repeat turn == 474");
            BMN_CHECK(it->second.first == kCasellaTransientTrick, "Casella transient trick == 4");
            BMN_CHECK(it->second.second == kCasellaTransientTurn, "Casella transient turn == 34");
            found = true;
            break;
        }
        seen[{s.lo, s.hi}] = {tricks, turns};
    }
    BMN_CHECK(found, "Casella first repeat not found");
    std::printf("[PASS] Casella exact repeat: trick 66 (turn 474) == trick 4 (turn 34), 62-trick cycle\n");
}

void test_flywheels_and_edge_cases() {
    for (const auto& fw : kFlywheelPieces) {
        std::vector<Card> delta;
        BMN_CHECK(parse_cards(fw.delta, delta), fw.name);
        Pile64 start = encode_pile_64(delta.data(), static_cast<uint8_t>(delta.size()));
        Pile64 cur = start;
        uint32_t sum_tricks = 0u;
        for (uint32_t step = 1u; step <= fw.cycle_len; ++step) {
            const PiecePass64 r = eval_piece_64(cur);
            BMN_CHECK(r.result.crash == CrashType::NONE, fw.name);
            sum_tricks += r.result.tricks;
            cur = r.out_piece;
            if (step < fw.cycle_len) {
                BMN_CHECK(cur.mask != start.mask || cur.vals != start.vals, "premature cycle");
            }
        }
        BMN_CHECK(cur.mask == start.mask && cur.vals == start.vals, fw.name);
        BMN_CHECK(sum_tricks == fw.cycle_tricks, fw.name);
    }

    for (const auto& ev : kEdgePieces) {
        std::vector<Card> delta;
        BMN_CHECK(parse_cards(ev.delta, delta), ev.name);
        const RefPiecePass ref_p = simulate_piece_ref(delta);
        const Pile64 pile = encode_pile_64(delta.data(), static_cast<uint8_t>(delta.size()));
        const PiecePass64 bb_p = eval_piece_64(pile);

        BMN_CHECK(ref_p.result.crash == ev.expected_crash && bb_p.result.crash == ev.expected_crash, ev.name);
        BMN_CHECK(ref_p.result.tricks == ev.expected_tricks && bb_p.result.tricks == ev.expected_tricks, ev.name);
        BMN_CHECK(ref_p.result.turns == ev.expected_turns && bb_p.result.turns == ev.expected_turns, ev.name);
        BMN_CHECK(ref_p.max_p2_len == bb_p.max_p2_len, ev.name);
    }

    // Stress I4 upper capacity bound: L = 60, 29 courts (total 63 cards, 31 courts).
    std::vector<Card> max_piece(60u, Card::BLANK);
    for (uint8_t c = 0u; c < 29u; ++c) max_piece[2u + c] = static_cast<Card>(1u + (c & 3u));
    const RefPiecePass max_ref = simulate_piece_ref(max_piece);
    const PiecePass64 max_bb = eval_piece_64(encode_pile_64(max_piece.data(), 60u));
    BMN_CHECK(max_bb.result.crash == max_ref.result.crash && max_bb.result.tricks == max_ref.result.tricks &&
              max_bb.result.turns == max_ref.result.turns, "L=60 29-court upper bound");

    for (const auto& eg : kEdgeGames) {
        std::vector<Card> p1, p2;
        BMN_CHECK(parse_cards(eg.p1, p1) && parse_cards(eg.p2, p2), eg.name);
        const GameResult ref_r = simulate_game_ref(p1, p2, eg.starting_active, 1024u, 0u);
        const GameState64 st = make_game_state_64(
            p1.data(), static_cast<uint8_t>(p1.size()),
            p2.data(), static_cast<uint8_t>(p2.size()), eg.starting_active);
        const GameResult bb_r = simulate_game_64(st, T_fast, 1024u);

        BMN_CHECK(ref_r.status == GameStatus::FINITE && bb_r.status == GameStatus::FINITE, eg.name);
        BMN_CHECK(ref_r.tricks == eg.expected_tricks && bb_r.tricks == eg.expected_tricks, eg.name);
        BMN_CHECK(ref_r.turns == eg.expected_turns && bb_r.turns == eg.expected_turns, eg.name);
        BMN_CHECK(ref_r.winner == eg.expected_winner && bb_r.winner == eg.expected_winner, eg.name);
    }
    std::printf("[PASS] Flywheels, L=60/29-court bound, and all edge-case pieces & games\n");
}

void test_pack91_bijectivity() {
    std::mt19937_64 rng(0xB399A123456789ABULL);
    std::vector<Card> deck;
    for (uint32_t i = 0; i < kCountBlank; ++i) deck.push_back(Card::BLANK);
    for (uint32_t i = 0; i < kCountJ; ++i) deck.push_back(Card::JACK);
    for (uint32_t i = 0; i < kCountQ; ++i) deck.push_back(Card::QUEEN);
    for (uint32_t i = 0; i < kCountK; ++i) deck.push_back(Card::KING);
    for (uint32_t i = 0; i < kCountA; ++i) deck.push_back(Card::ACE);

    const uint8_t splits[] = {0u, 1u, 2u, 25u, 26u, 27u, 50u, 51u, 52u};
    for (int iter = 0; iter < 5000; ++iter) {
        for (size_t i = deck.size() - 1u; i > 0u; --i) {
            std::swap(deck[i], deck[rng() % (i + 1u)]);
        }
        const uint8_t lenA = (iter < 90) ? splits[iter % 9] : static_cast<uint8_t>(rng() % 53u);
        const uint8_t lenB = static_cast<uint8_t>(kDeckSize - lenA);
        const uint8_t active = static_cast<uint8_t>(rng() & 1u);

        const GameState64 orig = make_game_state_64(deck.data(), lenA, deck.data() + lenA, lenB, active);
        const GameState64 back = unpack91(pack91(orig), kDeckSize, kTotalCourts);

        BMN_CHECK(back.mask[0] == orig.mask[0] && back.mask[1] == orig.mask[1], "pack91 mask");
        BMN_CHECK(back.vals[0] == orig.vals[0] && back.vals[1] == orig.vals[1], "pack91 vals");
        BMN_CHECK(back.len[0] == orig.len[0] && back.len[1] == orig.len[1], "pack91 len");
        BMN_CHECK(back.valBits[0] == orig.valBits[0] && back.valBits[1] == orig.valBits[1], "pack91 valBits");
        BMN_CHECK(back.active == orig.active, "pack91 active");
    }
    std::printf("[PASS] 91-bit pack/unpack bijectivity (5,000 random splits including 0/52)\n");
}

void test_100k_random_pieces() {
    std::mt19937_64 rng(0xC0FFEE20260001ULL);
    uint32_t clean_cnt = 0u, c1_cnt = 0u, c2_cnt = 0u, c3_cnt = 0u;
    std::vector<Card> delta;
    Card decoded[64];

    for (uint32_t i = 0u; i < 100000u; ++i) {
        const uint8_t L = static_cast<uint8_t>(rng() % 61u);
        const uint8_t max_courts = (L < 16u) ? L : 16u;
        const uint8_t n_courts = (max_courts == 0u) ? 0u : static_cast<uint8_t>(rng() % (max_courts + 1u));

        delta.assign(L, Card::BLANK);
        for (uint8_t c = 0u; c < n_courts; ++c) delta[c] = static_cast<Card>(1u + (rng() % 4u));
        for (uint8_t j = L; j > 1u; --j) std::swap(delta[j - 1u], delta[rng() % j]);

        const RefPiecePass ref_p = simulate_piece_ref(delta);
        const Pile64 pile = encode_pile_64(delta.data(), L);
        const PiecePass64 bb_p = eval_piece_64(pile);

        BMN_CHECK(bb_p.result.crash == ref_p.result.crash, "piece crash mismatch");
        BMN_CHECK(bb_p.result.tricks == ref_p.result.tricks, "piece tricks mismatch");
        BMN_CHECK(bb_p.result.turns == ref_p.result.turns, "piece turns mismatch");
        BMN_CHECK(bb_p.result.out_len == ref_p.result.out_len, "piece out_len mismatch");
        BMN_CHECK(bb_p.result.is_vmm_out == ref_p.result.is_vmm_out, "piece is_vmm_out mismatch");
        BMN_CHECK(bb_p.max_p2_len == ref_p.max_p2_len, "piece max_p2_len mismatch");

        if (ref_p.result.crash == CrashType::NONE) {
            ++clean_cnt;
            decode_pile_64(bb_p.out_piece, decoded);
            BMN_CHECK(bb_p.out_piece.len == ref_p.out_piece.size(), "out_piece len");
            for (uint8_t k = 0u; k < L; ++k) BMN_CHECK(decoded[k] == ref_p.out_piece[k], "out_piece card");
            BMN_CHECK(!is_minus_court_crash2_64(pile.mask, pile.len), "-C must never clean-pass");
        } else if (ref_p.result.crash == CrashType::CRASH_1) {
            ++c1_cnt;
        } else if (ref_p.result.crash == CrashType::CRASH_2) {
            ++c2_cnt;
        } else {
            ++c3_cnt;
        }
    }
    std::printf("[PASS] 100,000 randomized pieces bit-exact (clean=%u c1=%u c2=%u c3=%u)\n",
                clean_cnt, c1_cnt, c2_cnt, c3_cnt);
}

void test_random_full_games() {
    std::mt19937_64 rng(0x52DECA52DECA52ULL);
    std::vector<Card> deck;
    for (uint32_t i = 0; i < kCountBlank; ++i) deck.push_back(Card::BLANK);
    for (uint32_t i = 0; i < kCountJ; ++i) deck.push_back(Card::JACK);
    for (uint32_t i = 0; i < kCountQ; ++i) deck.push_back(Card::QUEEN);
    for (uint32_t i = 0; i < kCountK; ++i) deck.push_back(Card::KING);
    for (uint32_t i = 0; i < kCountA; ++i) deck.push_back(Card::ACE);

    for (int i = 0; i < 1000; ++i) {
        for (size_t j = deck.size() - 1u; j > 0u; --j) std::swap(deck[j], deck[rng() % (j + 1u)]);
        std::vector<Card> p1(deck.begin(), deck.begin() + 26);
        std::vector<Card> p2(deck.begin() + 26, deck.end());
        const uint8_t start_act = static_cast<uint8_t>(i & 1);

        const GameResult ref_r = simulate_game_ref(p1, p2, start_act, 10000u, 2048u);
        const GameState64 st = make_game_state_64(p1.data(), 26u, p2.data(), 26u, start_act);
        const GameResult bb_r = simulate_game_64(st, T_fast, 10000u);

        BMN_CHECK(bb_r.status == ref_r.status && bb_r.winner == ref_r.winner, "random 52-card status/win");
        if (ref_r.status == GameStatus::FINITE) {
            BMN_CHECK(bb_r.tricks == ref_r.tricks && bb_r.turns == ref_r.turns, "random 52-card counts");
        } else if (ref_r.status == GameStatus::INFINITE_CYCLE) {
            BMN_CHECK(bb_r.cycle_period == ref_r.cycle_period, "random 52-card period");
        }
    }
    std::printf("[PASS] 1,000 random 52-card full games bit-exact\n");
}

} // namespace

int main() {
    test_bit_primitives();
    test_deck_validator();
    test_golden_deal(kNesslerDeal);
    test_golden_deal(kCasellaDeal);
    test_casella_exact_474_turns();
    test_golden_deal(kModularJMinusDeal);
    test_flywheels_and_edge_cases();
    test_pack91_bijectivity();
    test_100k_random_pieces();
    test_random_full_games();
    std::printf("ALL STEP 1 CPU ENGINE TESTS PASSED!\n");
    return 0;
}
