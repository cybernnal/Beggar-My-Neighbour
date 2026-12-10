#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>

#include "bmn/bitboard32.cuh"
#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/piece_harness.hpp"
#include "bmn/ref_sim.hpp"
#include "bmn/watchdog.hpp"
#include "test_vectors.hpp"

namespace bmn::cuda_verify {
bool run_pieces_32(Watchdog& wd, const std::vector<Pile32>& in,
                   std::vector<PiecePass32>& out, float& elapsed_ms);
bool run_pieces_64(Watchdog& wd, const std::vector<Pile64>& in,
                   std::vector<PiecePass64>& out, float& elapsed_ms);
bool run_games_64(Watchdog& wd, const std::vector<GameState64>& in,
                  uint32_t fast_cutoff, uint32_t max_tricks,
                  std::vector<GameResult>& out, float& elapsed_ms);
bool run_pack91_roundtrip(Watchdog& wd, const std::vector<GameState64>& in,
                          std::vector<GameState64>& out, std::vector<State91>& packed_out,
                          float& elapsed_ms);
} // namespace bmn::cuda_verify

namespace {

using namespace bmn;

std::vector<Card> make_random_piece(std::mt19937_64& rng, uint8_t len, uint8_t courts) {
    std::vector<Card> deck(len, Card::BLANK);
    for (uint8_t i = 0u; i < courts; ++i) deck[i] = card_from_val2(static_cast<uint8_t>(rng() & 3ULL));
    std::shuffle(deck.begin(), deck.end(), rng);
    return deck;
}

std::vector<Card> make_standard_deck() {
    std::vector<Card> d;
    d.reserve(kDeckSize);
    d.insert(d.end(), kCountBlank, Card::BLANK);
    d.insert(d.end(), kCountJ, Card::JACK);
    d.insert(d.end(), kCountQ, Card::QUEEN);
    d.insert(d.end(), kCountK, Card::KING);
    d.insert(d.end(), kCountA, Card::ACE);
    return d;
}

Pile64 widen(const Pile32& p) { return Pile64{p.mask, p.vals, p.len, p.valBits}; }

bool match_piece(const PieceResult& got, const Pile64& out, uint8_t max_p2, const RefPiecePass& ref) {
    if (got.crash != ref.result.crash || got.tricks != ref.result.tricks ||
        got.turns != ref.result.turns || got.out_len != ref.result.out_len ||
        got.is_vmm_out != ref.result.is_vmm_out || max_p2 != ref.max_p2_len) {
        return false;
    }
    if (got.crash != CrashType::NONE) return true;
    const Pile64 rp = encode_pile_64(ref.out_piece.data(), static_cast<uint8_t>(ref.out_piece.size()));
    return out.mask == rp.mask && out.vals == rp.vals && out.len == rp.len && out.valBits == rp.valBits;
}

bool match_game(const GameResult& got, const GameResult& ref) {
    if (got.status != ref.status) return false;
    if (got.status == GameStatus::FINITE) {
        return got.tricks == ref.tricks && got.turns == ref.turns && got.winner == ref.winner;
    }
    if (got.status == GameStatus::INFINITE_CYCLE) {
        return got.cycle_period == ref.cycle_period && got.winner == 0xFFu;
    }
    return got.tricks == ref.tricks && got.turns == ref.turns;
}

bool test_golden_and_edge_games(Watchdog& wd) {
    const test_vectors::GoldenDeal goldens[] = {
        test_vectors::kNesslerDeal, test_vectors::kCasellaDeal, test_vectors::kModularJMinusDeal
    };
    std::vector<GameState64> states;
    std::vector<GameResult> refs;
    for (const auto& g : goldens) {
        std::vector<Card> p1, p2;
        if (!parse_cards(g.p1, p1) || !parse_cards(g.p2, p2)) return false;
        if (!validate_standard_deal(p1, p2, g.balanced_26)) return false;
        states.push_back(make_game_state_64(p1.data(), static_cast<uint8_t>(p1.size()),
                                            p2.data(), static_cast<uint8_t>(p2.size()), g.starting_active));
        refs.push_back(simulate_game_ref(p1, p2, g.starting_active, T_max, 0u));
    }
    for (const auto& e : test_vectors::kEdgeGames) {
        std::vector<Card> p1, p2;
        if (!parse_cards(e.p1, p1) || !parse_cards(e.p2, p2)) return false;
        states.push_back(make_game_state_64(p1.data(), static_cast<uint8_t>(p1.size()),
                                            p2.data(), static_cast<uint8_t>(p2.size()), e.starting_active));
        refs.push_back(simulate_game_ref(p1, p2, e.starting_active, T_max, 0u));
    }
    std::vector<GameResult> gpu_out;
    float ms = 0.0f;
    if (!cuda_verify::run_games_64(wd, states, T_fast, T_max, gpu_out, ms)) return false;
    if (ms >= static_cast<float>(limits::kTdrHardBoundMs)) return false;
    for (size_t i = 0; i < 3; ++i) {
        const auto& g = goldens[i];
        const auto& r = gpu_out[i];
        const bool ok_val = (g.expected_status == GameStatus::FINITE)
            ? (r.tricks == g.expected_tricks && r.turns == g.expected_turns)
            : (r.cycle_period == g.expected_cycle_period);
        if (!match_game(r, refs[i]) || r.status != g.expected_status || !ok_val) {
            std::fprintf(stderr, "FAIL golden GPU '%s' (got %u/%u p=%u)\n",
                         g.name, r.tricks, r.turns, r.cycle_period);
            return false;
        }
    }
    for (size_t i = 0; i < std::size(test_vectors::kEdgeGames); ++i) {
        const auto& e = test_vectors::kEdgeGames[i];
        const auto& r = gpu_out[3 + i];
        if (!match_game(r, refs[3 + i]) || r.tricks != e.expected_tricks ||
            r.turns != e.expected_turns || r.winner != e.expected_winner) {
            std::fprintf(stderr, "FAIL edge game GPU '%s'\n", e.name);
            return false;
        }
    }
    std::printf("[PASS] Golden deals (Nessler 1164/8344, Casella p=62, Modular p=62) + %zu edge games (%.3f ms)\n",
                std::size(test_vectors::kEdgeGames), ms);
    return true;
}

bool test_edge_and_flywheel_pieces(Watchdog& wd) {
    std::vector<Pile32> p32;
    std::vector<Pile64> p64;
    std::vector<RefPiecePass> refs;
    for (const auto& e : test_vectors::kEdgePieces) {
        std::vector<Card> d;
        if (!parse_cards(e.delta, d)) return false;
        const uint8_t len = static_cast<uint8_t>(d.size());
        p32.push_back(encode_pile_32(d.data(), len));
        p64.push_back(encode_pile_64(d.data(), len));
        refs.push_back(simulate_piece_ref(d));
    }
    std::vector<PiecePass32> out32;
    std::vector<PiecePass64> out64;
    float ms32 = 0.0f, ms64 = 0.0f;
    if (!cuda_verify::run_pieces_32(wd, p32, out32, ms32) ||
        !cuda_verify::run_pieces_64(wd, p64, out64, ms64)) return false;
    for (size_t i = 0; i < p32.size(); ++i) {
        const PiecePass32 h32 = eval_piece_32(p32[i]);
        if (!match_piece(out32[i].result, widen(out32[i].out_piece), out32[i].max_p2_len, refs[i]) ||
            !match_piece(h32.result, widen(h32.out_piece), h32.max_p2_len, refs[i]) ||
            !match_piece(out64[i].result, out64[i].out_piece, out64[i].max_p2_len, refs[i])) {
            std::fprintf(stderr, "FAIL edge piece '%s'\n", test_vectors::kEdgePieces[i].name);
            return false;
        }
    }
    for (const auto& fw : test_vectors::kFlywheelPieces) {
        std::vector<Card> d;
        if (!parse_cards(fw.delta, d)) return false;
        const uint8_t len = static_cast<uint8_t>(d.size());
        Pile64 cur64 = encode_pile_64(d.data(), len);
        const Pile64 start64 = cur64;
        Pile32 cur32 = (len <= kStep2MaxLen32) ? encode_pile_32(d.data(), len) : Pile32{};
        uint32_t sum_tricks = 0u;
        for (uint32_t step = 0u; step < fw.cycle_len; ++step) {
            std::vector<PiecePass64> r64;
            if (!cuda_verify::run_pieces_64(wd, {cur64}, r64, ms64) ||
                r64[0].result.crash != CrashType::NONE) return false;
            sum_tricks += r64[0].result.tricks;
            if (len <= kStep2MaxLen32) {
                std::vector<PiecePass32> r32;
                if (!cuda_verify::run_pieces_32(wd, {cur32}, r32, ms32) ||
                    r32[0].result.crash != CrashType::NONE ||
                    r32[0].result.tricks != r64[0].result.tricks ||
                    r32[0].out_piece.mask != r64[0].out_piece.mask ||
                    r32[0].out_piece.vals != r64[0].out_piece.vals) return false;
                cur32 = r32[0].out_piece;
            }
            cur64 = r64[0].out_piece;
        }
        if (cur64.mask != start64.mask || cur64.vals != start64.vals || sum_tricks != fw.cycle_tricks) {
            std::fprintf(stderr, "FAIL flywheel GPU '%s'\n", fw.name);
            return false;
        }
    }
    std::printf("[PASS] Edge pieces (%zu) + Flywheel orbits (%zu)\n",
                std::size(test_vectors::kEdgePieces), std::size(test_vectors::kFlywheelPieces));
    return true;
}

bool test_pack91_gpu(Watchdog& wd, std::mt19937_64& rng) {
    constexpr size_t kN = 5000u;
    std::vector<Card> deck = make_standard_deck();
    std::vector<GameState64> in, out;
    std::vector<State91> packed;
    in.reserve(kN);
    for (size_t i = 0; i < kN; ++i) {
        std::shuffle(deck.begin(), deck.end(), rng);
        const uint8_t lenA = (i == 0) ? 0u : (i == 1) ? static_cast<uint8_t>(kDeckSize)
                                                      : static_cast<uint8_t>(rng() % (kDeckSize + 1u));
        in.push_back(make_game_state_64(deck.data(), lenA, deck.data() + lenA,
                                        static_cast<uint8_t>(kDeckSize - lenA), static_cast<uint8_t>(rng() & 1ULL)));
    }
    float ms = 0.0f;
    if (!cuda_verify::run_pack91_roundtrip(wd, in, out, packed, ms)) return false;
    for (size_t i = 0; i < kN; ++i) {
        if (packed[i] != pack91(in[i]) || out[i].mask[0] != in[i].mask[0] ||
            out[i].mask[1] != in[i].mask[1] || out[i].vals[0] != in[i].vals[0] ||
            out[i].vals[1] != in[i].vals[1] || out[i].len[0] != in[i].len[0] ||
            out[i].len[1] != in[i].len[1] || out[i].active != in[i].active) {
            std::fprintf(stderr, "FAIL pack91 GPU round-trip idx=%zu\n", i);
            return false;
        }
    }
    std::printf("[PASS] 91-bit pack/unpack GPU round-trips: %zu (%.3f ms)\n", kN, ms);
    return true;
}

bool test_random_batches(Watchdog& wd, std::mt19937_64& rng) {
    constexpr size_t kRand = 100000u;
    std::vector<Pile32> in32;
    std::vector<Pile64> in64_a, in64_b;
    std::vector<RefPiecePass> ref_a, ref_b;
    in32.reserve(kRand + 1000u);
    in64_a.reserve(kRand + 1000u);
    ref_a.reserve(kRand + 1000u);
    for (size_t i = 0; i < kRand + 1000u; ++i) {
        const uint8_t len = (i < kRand) ? static_cast<uint8_t>(rng() % 30u) : 29u;
        const uint8_t courts = (i < kRand) ? static_cast<uint8_t>(rng() % (std::min<uint8_t>(len, 14u) + 1u)) : 14u;
        const auto d = make_random_piece(rng, len, courts);
        in32.push_back(encode_pile_32(d.data(), len));
        in64_a.push_back(encode_pile_64(d.data(), len));
        ref_a.push_back(simulate_piece_ref(d));
    }
    in64_b.reserve(kRand + 500u);
    ref_b.reserve(kRand + 500u);
    for (size_t i = 0; i < kRand + 500u; ++i) {
        const uint8_t len = (i < kRand) ? static_cast<uint8_t>(rng() % 61u) : 60u;
        const uint8_t courts = (i < kRand) ? static_cast<uint8_t>(rng() % (std::min<uint8_t>(len, 16u) + 1u)) : 29u;
        const auto d = make_random_piece(rng, len, courts);
        in64_b.push_back(encode_pile_64(d.data(), len));
        ref_b.push_back(simulate_piece_ref(d));
    }
    std::vector<PiecePass32> out32;
    std::vector<PiecePass64> out64_a, out64_b;
    float ms32 = 0.0f, ms64_a = 0.0f, ms64_b = 0.0f, ms_g = 0.0f;
    if (!cuda_verify::run_pieces_32(wd, in32, out32, ms32) ||
        !cuda_verify::run_pieces_64(wd, in64_a, out64_a, ms64_a) ||
        !cuda_verify::run_pieces_64(wd, in64_b, out64_b, ms64_b)) return false;
    for (size_t i = 0; i < in32.size(); ++i) {
        if (!match_piece(out32[i].result, widen(out32[i].out_piece), out32[i].max_p2_len, ref_a[i]) ||
            !match_piece(out64_a[i].result, out64_a[i].out_piece, out64_a[i].max_p2_len, ref_a[i])) {
            std::fprintf(stderr, "FAIL random piece L<=29 idx=%zu\n", i);
            return false;
        }
    }
    for (size_t i = 0; i < in64_b.size(); ++i) {
        if (!match_piece(out64_b[i].result, out64_b[i].out_piece, out64_b[i].max_p2_len, ref_b[i])) {
            std::fprintf(stderr, "FAIL random piece L<=60 idx=%zu\n", i);
            return false;
        }
    }
    constexpr size_t kGames = 1000u;
    std::vector<Card> deck = make_standard_deck();
    std::vector<GameState64> g_in;
    std::vector<GameResult> g_ref, g_out;
    for (size_t i = 0; i < kGames; ++i) {
        std::shuffle(deck.begin(), deck.end(), rng);
        g_in.push_back(make_game_state_64(deck.data(), kHandSize, deck.data() + kHandSize, kHandSize));
        g_ref.push_back(simulate_game_ref({deck.begin(), deck.begin() + kHandSize},
                                          {deck.begin() + kHandSize, deck.end()}, 0u, T_max, 0u));
    }
    if (!cuda_verify::run_games_64(wd, g_in, T_fast, T_max, g_out, ms_g)) return false;
    for (size_t i = 0; i < kGames; ++i) {
        if (!match_game(g_out[i], g_ref[i])) {
            std::fprintf(stderr, "FAIL random 52-card game idx=%zu\n", i);
            return false;
        }
    }
    std::printf("[PASS] 101k L<=29 (32b %.3f ms, 64b %.3f ms); 100.5k L<=60 (%.3f ms); 1k games (%.3f ms)\n",
                ms32, ms64_a, ms64_b, ms_g);
    return true;
}

} // namespace

int main() {
    Watchdog wd;
    const GuardCheckResult init = wd.initialize();
    if (!init.ok) {
        std::fprintf(stderr, "[FAIL] Watchdog initialize: %s\n", init.reason.c_str());
        return 1;
    }
    std::printf("[INFO] GPU %d: %s (SM %d.%d, PCI %s)\n", wd.gpu_info().device_id,
                wd.gpu_info().name.c_str(), wd.gpu_info().sm_major, wd.gpu_info().sm_minor,
                wd.gpu_info().pci_bus_id.c_str());
    std::mt19937_64 rng(0xB419C0DA20260001ULL);
    if (!test_golden_and_edge_games(wd) || !test_edge_and_flywheel_pieces(wd) ||
        !test_pack91_gpu(wd, rng) || !test_random_batches(wd, rng)) {
        return 1;
    }
    std::printf("[PASS] ALL STEP 1 CUDA TESTS PASSED.\n");
    return 0;
}
