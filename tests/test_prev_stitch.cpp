#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "bmn/beam_solver.hpp"
#include "bmn/bitboard64.hpp"
#include "bmn/catalog_fmt.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/final_verify.hpp"
#include "bmn/pcore_affinity.hpp"
#include "bmn/piece_harness.hpp"
#include "bmn/prev_operator.hpp"
#include "bmn/ref_sim.hpp"
#include "bmn/reverse_piece.hpp"
#include "bmn/stitcher.hpp"
#include "bmn/zstd_io.hpp"
#include "test_prev_helpers.hpp"
#include "test_vectors.hpp"

#define CHECK(cond) do { if (!(cond)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); std::exit(1); \
} } while (0)

namespace {

using namespace bmn;
using namespace bmn::test_util;

void test_pcore_affinity() {
    const PCoreTopology topo = detect_pcore_topology();
    std::printf("[pcore] logical=%u phys_p=%zu all_p=%zu ecores=%zu max_eff=%u rec=%u\n",
                topo.total_logical, topo.physical_pcore_ids.size(), topo.all_pcore_ids.size(),
                topo.ecore_ids.size(), topo.max_efficiency, topo.recommended_threads());
    CHECK(!topo.physical_pcore_ids.empty());
    CHECK(!topo.all_pcore_ids.empty());
    for (uint32_t pid : topo.all_pcore_ids) {
        CHECK(std::find(topo.ecore_ids.begin(), topo.ecore_ids.end(), pid) == topo.ecore_ids.end());
    }
    const uint32_t rec = clamp_pcore_workers(topo, 0u);
    CHECK(rec >= 1u && rec <= 8u);
    CHECK(pin_current_thread_to_pcore(topo, 0u, rec));
    CHECK(pin_current_thread_to_all_pcores(topo));
}

void test_prev_exhaustive_deck(uint8_t nb, uint8_t nj, uint8_t nq, uint8_t nk, uint8_t na) {
    std::vector<Card> deck = make_sorted_multiset(nb, nj, nq, nk, na);
    const uint8_t n = static_cast<uint8_t>(deck.size());
    auto cmp = [](const State91& a, const State91& b) { return state91_less(a, b); };
    std::map<State91, std::vector<State91>, decltype(cmp)> fwd_inv(cmp);
    std::vector<GameState64> all_states;

    do {
        for (uint8_t l1 = 1u; l1 < n; ++l1) {
            for (uint8_t act = 0u; act < 2u; ++act) {
                const GameState64 s = make_game_state_64(deck.data(), l1, deck.data() + l1,
                                                         static_cast<uint8_t>(n - l1), act);
                all_states.push_back(s);
                GameState64 nxt = s;
                uint32_t turns = 0u;
                uint8_t winner = 0xFFu;
                if (step_trick_64(nxt, turns, winner)) {
                    fwd_inv[pack91(nxt)].push_back(pack91(s));
                }
            }
        }
    } while (next_card_perm(deck));

    GameState64 preds[kMaxPrevBranching], filt[kMaxPrevBranching];
    uint64_t total_edges = 0ULL, full_strip = 0ULL;
    for (const GameState64& s : all_states) {
        const size_t cnt = enumerate_prev_states(s, preds, kMaxPrevBranching, false);
        CHECK(state_has_prev(s) == (cnt > 0u));
        std::vector<State91> got;
        got.reserve(cnt);
        for (size_t i = 0u; i < cnt; ++i) {
            got.push_back(pack91(preds[i]));
            GameState64 replay = preds[i];
            uint32_t turns = 0u; uint8_t winner = 0xFFu;
            CHECK(step_trick_64(replay, turns, winner) && states_equal(replay, s));
            CHECK(s.active == 0u ? (preds[i].len[1] > s.len[1]) : (preds[i].len[1] < s.len[1]));
        }
        std::sort(got.begin(), got.end(), state91_less);
        CHECK(std::adjacent_find(got.begin(), got.end()) == got.end());
        TrickSplit sp[kMaxPrevBranching];
        const size_t ns = enumerate_trick_splits(get_pile_64(s, s.active), sp);
        for (size_t i = 0u; i < ns; ++i) full_strip += (sp[i].w_rem.len == 0u) ? 1ULL : 0ULL;
        auto it = fwd_inv.find(pack91(s));
        if (it == fwd_inv.end()) CHECK(got.empty());
        else { std::sort(it->second.begin(), it->second.end(), state91_less); CHECK(got == it->second); }
        const size_t fcnt = enumerate_prev_states(s, filt, kMaxPrevBranching, true);
        size_t exp_f = 0u;
        for (size_t i = 0u; i < cnt; ++i)
            if (preds[i].len[1] == kHandSize || state_has_prev(preds[i])) ++exp_f;
        CHECK(fcnt == exp_f);
        total_edges += cnt;
    }
    CHECK(full_strip > 0ULL);
    std::printf("[prev] exhaustive (%u,%u,%u,%u,%u): states=%zu edges=%llu full_strip=%llu PASS\n",
                nb, nj, nq, nk, na, all_states.size(),
                static_cast<unsigned long long>(total_edges),
                static_cast<unsigned long long>(full_strip));
}

void test_prev_random_52_and_swap() {
    uint64_t rng = 0xB47C123498765431ULL;
    std::vector<Card> deck = make_sorted_multiset(36u, 4u, 4u, 4u, 4u);
    GameState64 preds[kMaxPrevBranching];
    uint64_t checked = 0ULL;
    for (int iter = 0; iter < 5000; ++iter) {
        for (size_t i = deck.size() - 1u; i > 0u; --i) {
            std::swap(deck[i], deck[splitmix64(rng) % (i + 1u)]);
        }
        const uint8_t l1  = static_cast<uint8_t>(1u + (splitmix64(rng) % 51u));
        const uint8_t act = static_cast<uint8_t>(splitmix64(rng) & 1u);
        const GameState64 s = make_game_state_64(deck.data(), l1, deck.data() + l1,
                                                 static_cast<uint8_t>(52u - l1), act);
        const size_t n = enumerate_prev_states(s, preds, kMaxPrevBranching, false);
        for (size_t i = 0u; i < n; ++i) {
            GameState64 rep = preds[i];
            uint32_t turns = 0u;
            uint8_t winner = 0xFFu;
            CHECK(step_trick_64(rep, turns, winner) && states_equal(rep, s));
            ++checked;
        }
    }
    // starter == 2 (active == 1) canonical swap invariance
    const Pile64 p1 = pile_from_str(test_vectors::kNesslerDeal.p1);
    const Pile64 p2 = pile_from_str(test_vectors::kNesslerDeal.p2);
    const GameState64 s_p2{{p2.mask, p1.mask}, {p2.vals, p1.vals}, {26u, 26u}, {p2.valBits, p1.valBits}, 1u};
    const GameState64 canon = canonicalize_starter_p1(s_p2);
    CHECK(canon.active == 0u);
    const GameResult r_raw = simulate_game_64(s_p2), r_canon = simulate_game_64(canon);
    CHECK(r_raw.tricks == kNesslerTricks && r_canon.tricks == kNesslerTricks);
    CHECK(r_raw.turns == kNesslerTurns && r_canon.turns == kNesslerTurns && r_canon.winner == (r_raw.winner ^ 1u));
    // Explicit |T| == |W| boundary case
    const Pile64 w_edge = pile_from_str("JQ--"), l_edge = pile_from_str("A-");
    const GameState64 edge{{w_edge.mask, l_edge.mask}, {w_edge.vals, l_edge.vals}, {4u, 2u}, {4u, 2u}, 0u};
    const size_t ne = enumerate_prev_states(edge, preds, kMaxPrevBranching, false);
    CHECK(ne == 2u);
    for (size_t i = 0u; i < ne; ++i) {
        GameState64 rep = preds[i]; uint32_t t = 0u; uint8_t w = 0xFFu;
        CHECK(step_trick_64(rep, t, w) && states_equal(rep, edge));
    }
    std::printf("[prev] 5000 random 52-card (%llu edges) + |T|==|W| + starter==2 swap PASS\n",
                static_cast<unsigned long long>(checked));
}

void test_reverse_piece_exhaustive(uint8_t nb, uint8_t nj, uint8_t nq, uint8_t nk, uint8_t na) {
    using Key = std::pair<uint64_t, uint64_t>;
    std::vector<Card> ms = make_sorted_multiset(nb, nj, nq, nk, na);
    const uint8_t L = static_cast<uint8_t>(ms.size());
    std::map<Key, std::vector<std::pair<Key, uint16_t>>> fwd;
    std::vector<Pile64> all;
    do {
        const Pile64 d = encode_pile_64(ms.data(), L);
        all.push_back(d);
        const PiecePass64 pp = eval_piece_64(d);
        if (pp.result.crash == CrashType::NONE) {
            fwd[{pp.out_piece.mask, pp.out_piece.vals}].push_back(
                {{d.mask, d.vals}, static_cast<uint16_t>(pp.result.tricks)});
        }
    } while (next_card_perm(ms));

    std::vector<ReversePiecePreimage> pre;
    uint64_t total_pre = 0ULL;
    for (const Pile64& target : all) {
        const ReversePieceStats st = invert_piece_pass(target, pre);
        CHECK(!st.truncated);
        std::vector<std::pair<Key, uint16_t>> got;
        for (const auto& item : pre) {
            got.push_back({{item.piece.mask, item.piece.vals}, item.pass_tricks});
        }
        std::sort(got.begin(), got.end());
        CHECK(std::adjacent_find(got.begin(), got.end()) == got.end());
        auto it = fwd.find({target.mask, target.vals});
        if (it == fwd.end()) CHECK(got.empty());
        else { std::sort(it->second.begin(), it->second.end()); CHECK(got == it->second); }
        total_pre += got.size();
    }
    std::printf("[f^-1] exhaustive L=%u (%u,%u,%u,%u,%u): pieces=%zu clean_preimages=%llu PASS\n",
                L, nb, nj, nq, nk, na, all.size(), static_cast<unsigned long long>(total_pre));
}

void test_catalog_stitch_beam_and_verify() {
    // Catalog round-trip (including zstd compression via bmn_zstd_io)
    FlywheelCatalog fw;
    FuseCatalog fu;
    const std::string fly24 = "----------------QQKKAA--"; // 18-,0J,2Q,2K,2A (len 24)
    const std::string fu23  = "----------------JQQKKAA";  // 16-,1J,2Q,2K,2A (len 23) -> pool (34,1,4,4,4)
    add_synth_flywheel(fw, fly24, {100u, 110u, 120u}, 26u);
    add_synth_fuse(fu, fu23, 2u, 9u, 50u, 5u);   // 10 passes = 3*330 + 120 = 1110 + 55 = 1165 (PASS C2)
    add_synth_fuse(fu, fu23, 2u, 9u, 49u, 5u);   // 1164 (REJECT C2)
    add_synth_fuse(fu, fu23, 1u, 7u, 110u, 10u); // 8 passes = 2*330 + 230 = 890 + 120 = 1010 (PASS C1)
    add_synth_fuse(fu, fu23, 3u, 7u, 49u, 10u);  // 949 (REJECT C3)

    const auto fw_bytes = serialize_flywheel_catalog(fw);
    FlywheelCatalog fw_rt;
    CHECK(deserialize_flywheel_catalog(fw_bytes.data(), fw_bytes.size(), fw_rt));
    CHECK(fw_rt.records.size() == 1u && fw_rt.phases.size() == 3u);
    uint16_t bp = 0u;
    CHECK(best_flywheel_phase(fw.records[0], fw.phases.data(), 10u, bp) == 1110u && bp == 2u);

    const auto tmp_zst = std::filesystem::temp_directory_path() / "bmn_test_fuse_cat.zst";
    const auto fu_bytes = serialize_fuse_catalog(fu);
    CHECK(write_zstd_atomic(tmp_zst, fu_bytes.data(), fu_bytes.size(), 4).ok);
    std::vector<uint8_t> dec_raw;
    CHECK(read_zstd_file(tmp_zst, dec_raw).ok);
    std::filesystem::remove(tmp_zst);
    FuseCatalog fu_rt;
    CHECK(deserialize_fuse_catalog(dec_raw.data(), dec_raw.size(), fu_rt) && fu_rt.records.size() == 4u);

    StitchStats ss{};
    const auto m2_cands = stitch_catalogs(fw, fu, StitchConfig{2u}, &ss);
    CHECK(m2_cands.size() == 2u && ss.m2_matches == 2u && ss.rejected_threshold == 2u);
    CHECK(m2_cands[0].crash_type == 2u && m2_cands[0].pre_crash == 1165u);
    CHECK(m2_cands[1].crash_type == 1u && m2_cands[1].pre_crash == 1010u);
    GameState64 st50{};
    CHECK(build_stitched_50_2_state(fw, fu, m2_cands[0], 0u, 0u, st50));
    CHECK(st50.len[0] == 50u && st50.len[1] == 2u && st50.active == 0u);

    // m = 3: Dual-Flywheel + Fuse & Delta_3 >= k survival enforcement + infinite 50/2 rejection
    FlywheelCatalog fw3;
    FuseCatalog fu3;
    add_synth_flywheel(fw3, "--", {1u});                                  // 2-,0J,0Q,0K,0A
    add_synth_flywheel(fw3, "--------A-KAA", {600u});                     // 9-,0J,0Q,1K,3A
    add_synth_fuse(fu3, "--------K---------Q-Q-K---Q-KAQ", 2u, 2u, 0u, 0u); // 23-,0J,4Q,3K,1A
    // Add short-lived filler fuse (starts with "-K" -> Crash #2 at r=2) with fake depth_k=5.
    add_synth_fuse(fu3, "-K-------A-AA", 2u, 5u, 2000u, 0u);
    StitchStats ss3{};
    StitchConfig cfg3{};
    cfg3.m_mode = 3u;
    const auto m3_cands = stitch_catalogs(fw3, fu3, cfg3, &ss3);
    CHECK(ss3.m3_dual_fly_hits == 1u && ss3.m3_dual_fuse_hits == 0u && ss3.rejected_delta3 >= 1u);

    // Modular m=3 J- infinite deal MUST be rejected by 50/2 Termination Inheritance BEFORE Prev.
    BeamStats bs{};
    const auto inf_hits = solve_stitched_candidates(fw3, fu3, m3_cands, BeamConfig{}, &bs);
    CHECK(inf_hits.empty() && bs.seeds_checked_50_2 == 1u && bs.seeds_rejected_nonfin == 1u);
    CHECK(bs.stage_a_scans == 0u && bs.stage_b_runs == 0u && bs.prev_nodes_expanded == 0ULL);

    // Stage B Prev bridge recovery on Reed Nessler stepped 3 tricks forward.
    const Pile64 np1 = pile_from_str(test_vectors::kNesslerDeal.p1);
    const Pile64 np2 = pile_from_str(test_vectors::kNesslerDeal.p2);
    GameState64 mid{{np1.mask, np2.mask}, {np1.vals, np2.vals}, {26u, 26u}, {np1.valBits, np2.valBits}, 0u};
    uint32_t dt = 0u, steps = 0u; uint8_t dw = 0xFFu;
    while (steps < 6u && (steps < 2u || mid.len[0] == 26u)) { CHECK(step_trick_64(mid, dt, dw)); ++steps; }
    CHECK(mid.len[0] != 26u);
    const GameResult mid_res = simulate_game_64(mid);
    CHECK(mid_res.status == GameStatus::FINITE && mid_res.tricks == kNesslerTricks - steps);
    BeamConfig ncfg{}; ncfg.max_prev_depth = steps; ncfg.min_record_tricks = kNesslerTricks; ncfg.beam_width = 512u;
    const auto rec_hits = run_prev_beam_from_verified_seed(mid, mid_res, ncfg);
    CHECK(!rec_hits.empty());
    const VerifiedRecord vr = verify_record_state(rec_hits[0].state, false, T_max);
    CHECK(vr.is_valid_finite_deal() && vr.ref_result.tricks == kNesslerTricks);

    // Non-finite seed directly passed to run_prev_beam_from_verified_seed must expand 0 nodes.
    const Pile64 cp1 = pile_from_str(test_vectors::kCasellaDeal.p1);
    const Pile64 cp2 = pile_from_str(test_vectors::kCasellaDeal.p2);
    const GameState64 cas{{cp1.mask, cp2.mask}, {cp1.vals, cp2.vals}, {26u, 26u}, {cp1.valBits, cp2.valBits}, 0u};
    uint64_t cas_exp = 99u;
    CHECK(run_prev_beam_from_verified_seed(cas, simulate_game_64(cas), BeamConfig{}, &cas_exp).empty());
    CHECK(cas_exp == 0ULL);

    // Step 4 independent verification checks
    const VerifiedRecord vn = verify_record_strings(test_vectors::kNesslerDeal.p1, test_vectors::kNesslerDeal.p2);
    CHECK(vn.is_valid_finite_deal() && vn.ref_result.tricks == 1164u && vn.ref_result.turns == 8344u && !vn.is_record_candidate());
    const VerifiedRecord vc = verify_record_strings(test_vectors::kCasellaDeal.p1, test_vectors::kCasellaDeal.p2);
    CHECK(vc.engines_matched && vc.ref_result.status == GameStatus::INFINITE_CYCLE && vc.ref_result.cycle_period == 62u);
    const std::string bad1 = std::string(test_vectors::kNesslerDeal.p1).substr(0, 25);
    const std::string bad2 = std::string(test_vectors::kNesslerDeal.p2) + "-";
    CHECK(!verify_record_strings(bad1, bad2).valid_split_26_26);
    std::printf("[step3/4] catalog+zstd + m2/m3 stitch + Delta3 + 50/2 reject + Prev Nessler + final_verify PASS\n");
}

} // namespace

int main() {
    test_pcore_affinity();
    test_prev_exhaustive_deck(4u, 1u, 1u, 0u, 0u);
    test_prev_exhaustive_deck(4u, 1u, 1u, 1u, 0u);
    test_prev_random_52_and_swap();
    test_reverse_piece_exhaustive(5u, 0u, 1u, 1u, 1u);
    test_reverse_piece_exhaustive(6u, 0u, 1u, 1u, 1u);
    test_reverse_piece_exhaustive(5u, 1u, 1u, 1u, 0u);
    test_reverse_piece_exhaustive(8u, 1u, 1u, 1u, 0u);
    CHECK(verify_finv_extend_sample());
    test_catalog_stitch_beam_and_verify();
    std::printf("ALL STEP 3/4 PREV, F^-1, STITCH, BEAM & FINAL_VERIFY TESTS PASSED.\n");
    return 0;
}
