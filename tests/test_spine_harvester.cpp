#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <utility>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/pcore_affinity.hpp"
#include "bmn/prev_operator.hpp"
#include "bmn/spine_harvester.hpp"
#include "bmn/types.hpp"
#include "bmn/watchdog.hpp"
#include "prev_builder.hpp"
#include "test_spine_h1.hpp"
#include "test_vectors.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

struct StateKey {
    uint64_t m0, v0, m1, v1;
    uint32_t meta;
    bool operator==(const StateKey& o) const {
        return m0 == o.m0 && v0 == o.v0 && m1 == o.m1 && v1 == o.v1 && meta == o.meta;
    }
    bool operator<(const StateKey& o) const {
        if (m0 != o.m0) return m0 < o.m0;
        if (v0 != o.v0) return v0 < o.v0;
        if (m1 != o.m1) return m1 < o.m1;
        if (v1 != o.v1) return v1 < o.v1;
        return meta < o.meta;
    }
};

StateKey key_of(const bmn::GameState64& s) {
    return StateKey{s.mask[0], s.vals[0], s.mask[1], s.vals[1],
                    static_cast<uint32_t>(s.len[0]) | (static_cast<uint32_t>(s.len[1]) << 8u) |
                        (static_cast<uint32_t>(s.valBits[0]) << 16u) |
                        (static_cast<uint32_t>(s.valBits[1]) << 24u) |
                        (static_cast<uint32_t>(s.active) << 31u)};
}

bmn::GameState64 parse_deal_26(const char* p1_str, const char* p2_str) {
    std::array<bmn::Card, bmn::kHandSize> p1{}, p2{};
    for (size_t i = 0u; i < bmn::kHandSize; ++i) {
        check(bmn::char_to_card(p1_str[i], p1[i]), "parse p1 card");
        check(bmn::char_to_card(p2_str[i], p2[i]), "parse p2 card");
    }
    return bmn::make_game_state_64(p1.data(), bmn::kHandSize, p2.data(), bmn::kHandSize, 0u);
}

void verify_expand_exact(const bmn::GameState64& s, const char* ctx) {
    bmn::GameState64 ref_buf[bmn::kMaxPrevBranching];
    const size_t n_ref = bmn::enumerate_prev_states(s, ref_buf, bmn::kMaxPrevBranching, true);
    std::vector<StateKey> ref_next, ref_hits;
    for (size_t i = 0u; i < n_ref; ++i) {
        const bmn::GameState64& pr = ref_buf[i];
        if (pr.len[0] == bmn::kHandSize && pr.len[1] == bmn::kHandSize) {
            ref_hits.push_back(key_of(bmn::canonicalize_starter_p1(pr)));
        }
        if (bmn::state_has_prev(pr)) ref_next.push_back(key_of(pr));
    }
    std::vector<bmn::GameState64> fast_next_s, fast_hits_s;
    bmn::expand_prev_fast(s, fast_next_s, fast_hits_s);
    std::vector<StateKey> fast_next, fast_hits;
    for (const auto& x : fast_next_s) fast_next.push_back(key_of(x));
    for (const auto& x : fast_hits_s) fast_hits.push_back(key_of(x));

    std::sort(ref_next.begin(), ref_next.end());
    std::sort(fast_next.begin(), fast_next.end());
    std::sort(ref_hits.begin(), ref_hits.end());
    std::sort(fast_hits.begin(), fast_hits.end());
    if (ref_next != fast_next || ref_hits != fast_hits) {
        std::fprintf(stderr, "[FAIL] expand_prev_fast mismatch (%s): next %zu vs %zu, hits %zu vs %zu\n",
                     ctx, fast_next.size(), ref_next.size(), fast_hits.size(), ref_hits.size());
        ++g_failures;
    }
}

void test_expand_prev_fast_equivalence() {
    std::array<bmn::Card, 7> tiny = {bmn::Card::BLANK, bmn::Card::BLANK, bmn::Card::BLANK,
                                     bmn::Card::BLANK, bmn::Card::JACK, bmn::Card::QUEEN, bmn::Card::KING};
    std::sort(tiny.begin(), tiny.end());
    size_t tiny_checked = 0u;
    do {
        for (uint8_t l1 = 0u; l1 <= 7u; ++l1) {
            for (uint8_t act = 0u; act <= 1u; ++act) {
                const bmn::GameState64 st = bmn::make_game_state_64(
                    tiny.data(), l1, tiny.data() + l1, static_cast<uint8_t>(7u - l1), act);
                verify_expand_exact(st, "tiny7");
                ++tiny_checked;
            }
        }
    } while (std::next_permutation(tiny.begin(), tiny.end()));

    bmn_test::SplitMix64 rng{0x123456789ABCDEF0ULL};
    size_t rand_checked = 0u;
    for (int i = 0; i < 1500 && rand_checked < 5000u; ++i) {
        bmn::GameState64 cur = bmn_test::random_deal_26(rng);
        uint32_t turns = 0u;
        uint8_t win = 0xFFu;
        for (int step = 0; step < 40 && rand_checked < 5000u; ++step) {
            if (!bmn::step_trick_64(cur, turns, win)) break;
            verify_expand_exact(cur, "rand52");
            ++rand_checked;
            if (cur.len[0] == 0u || cur.len[1] == 0u) break;
        }
    }
    check(rand_checked >= 5000u && tiny_checked > 1000u, "Equivalence check sample sizes");
    std::printf("[PASS] expand_prev_fast equivalence: tiny=%zu rand52=%zu\n", tiny_checked, rand_checked);
}

struct State91Hash {
    size_t operator()(const bmn::State91& k) const {
        return static_cast<size_t>(bmn::prev_build::mix64(k.lo ^ (static_cast<uint64_t>(k.hi) << 32u)));
    }
};

void verify_full_spine(const char* name, const bmn::GameState64& deal,
                       uint32_t exp_tricks, uint32_t exp_turns, bool test_s8_mid) {
    bmn::State91 term_key{};
    check(bmn::prev_build::extract_terminal_zero(deal, term_key), name);
    const bmn::GameState64 term = bmn::unpack91(term_key, bmn::kDeckSize, bmn::kTotalCourts);

    bmn::SpineWorkspace ws;
    bmn::SpineHarvestOptions opts{};
    opts.turns_window_floor = 0u;
    const bmn::SpineHarvestResult fast = bmn::harvest_spine_from_state(term, 0u, nullptr, 0u, ws, opts);

    std::vector<bmn::GameState64> ref_layer{term}, ref_next;
    std::unordered_set<bmn::State91, State91Hash> visited;
    visited.insert(bmn::pack91(term));
    uint32_t ref_nodes = 0u, ref_hits = 0u, collisions = 0u;
    std::vector<std::pair<bmn::GameState64, uint32_t>> tree_mid_26;
    bmn::GameState64 preds[bmn::kMaxPrevBranching];
    for (uint32_t d = 1u; d <= 2048u && !ref_layer.empty(); ++d) {
        ref_next.clear();
        ref_nodes += static_cast<uint32_t>(ref_layer.size());
        for (const auto& st : ref_layer) {
            const size_t np = bmn::enumerate_prev_states(st, preds, bmn::kMaxPrevBranching, true);
            for (size_t j = 0u; j < np; ++j) {
                const auto& pr = preds[j];
                if (pr.len[0] == bmn::kHandSize && pr.len[1] == bmn::kHandSize) {
                    ++ref_hits;
                    if (test_s8_mid && d >= 250u && d < exp_tricks) {
                        tree_mid_26.push_back({bmn::canonicalize_starter_p1(pr), d});
                    }
                }
                if (bmn::state_has_prev(pr)) {
                    if (!visited.insert(bmn::pack91(pr)).second) ++collisions;
                    ref_next.push_back(pr);
                }
            }
        }
        ref_layer.swap(ref_next);
    }

    check(collisions == 0u, "Zero diamond collisions on full spine");
    check(fast.invariant_mismatches == 0u, "Zero invariant mismatches");
    check(fast.nodes_expanded == ref_nodes, "Exact node count match");
    check(fast.hits_26_found == ref_hits, "Exact 26/26 hit count match");
    check(fast.best_tricks_res.tricks == exp_tricks && fast.best_tricks_res.turns == exp_turns,
          "Full spine exact peak tricks/turns");
    std::printf("[PASS] Spine %s: nodes=%u hits26=%u peak=%u/%u collisions=%u\n",
                name, fast.nodes_expanded, fast.hits_26_found,
                fast.best_tricks_res.tricks, fast.best_tricks_res.turns, collisions);

    if (test_s8_mid) {
        // 1. Every 26/26 state on the direct forward trajectory (rem >= 250) MUST recover peak 100%.
        bmn::GameState64 cur = deal;
        uint32_t turns = 0u, traj_tested = 0u, traj_rec = 0u;
        uint8_t win = 0xFFu;
        for (uint32_t k = 0u; k <= exp_tricks - 250u; ++k) {
            if (cur.len[0] == bmn::kHandSize && cur.len[1] == bmn::kHandSize) {
                const uint32_t rem = exp_tricks - k;
                const auto r = bmn::harvest_spine_s8(cur, rem, ws, opts);
                check(r.valid_finite && r.invariant_mismatches == 0u, "S_8 traj valid");
                ++traj_tested;
                if (r.best_tricks_res.tricks == exp_tricks && r.best_turns_res.turns == exp_turns) ++traj_rec;
            }
            if (!bmn::step_trick_64(cur, turns, win)) break;
        }
        check(traj_tested > 0u && traj_rec == traj_tested, "S_8 100% recovery along direct spine");

        // 2. Measure S_8/S_16 recovery rate across ALL d >= 250 26/26 deals on the full backward tree.
        uint32_t tree_tested = 0u, tree_rec = 0u;
        const size_t stride = std::max<size_t>(1u, tree_mid_26.size() / 64u);
        for (size_t i = 0u; i < tree_mid_26.size(); i += stride) {
            const auto r = bmn::harvest_spine_s8(tree_mid_26[i].first, tree_mid_26[i].second, ws, opts);
            check(r.valid_finite && r.invariant_mismatches == 0u, "S_8 tree mid valid");
            ++tree_tested;
            if (r.best_tricks_res.tricks == exp_tricks && r.best_turns_res.turns == exp_turns) ++tree_rec;
        }
        check(tree_tested > 0u && tree_rec * 2u >= tree_tested, "S_8 high recovery on full tree d>=250");
        std::printf("[PASS] S_8 recovery (%s): direct_traj=%u/%u (100%%), tree_d>=250=%u/%u (%.1f%%)\n",
                    name, traj_rec, traj_tested, tree_rec, tree_tested,
                    100.0 * static_cast<double>(tree_rec) / static_cast<double>(tree_tested));
    }
}

void test_prev_builder_goe_fix(const bmn::GameState64& our771) {
    bmn::State91 term_key{};
    check(bmn::prev_build::extract_terminal_zero(our771, term_key), "Our_771 terminal");
    bmn::prev_build::BuilderSeedBatch batch{"Our_771_term", 0u, {term_key}};
    bmn::prev_build::BuilderConfig cfg{};
    cfg.beam_width      = 256u;
    cfg.max_depth       = 800u;
    cfg.min_save        = 700u;
    cfg.check_ram_guard = false;
    bmn::Watchdog wd;
    const auto topo = bmn::detect_pcore_topology();
    uint32_t max_t = 0u, max_turns = 0u;
    bmn::prev_build::run_reverse_beam(
        batch, cfg, topo, 1u, wd,
        [&](uint32_t expected_t, const std::vector<bmn::State91>& hits) {
            if (expected_t < 750u) return;
            for (const auto& k : hits) {
                const auto st = bmn::unpack91(k, bmn::kDeckSize, bmn::kTotalCourts);
                const auto r  = bmn::simulate_game_64(st, bmn::T_fast, bmn::T_max);
                if (r.status == bmn::GameStatus::FINITE &&
                    (r.tricks > max_t || (r.tricks == max_t && r.turns > max_turns))) {
                    max_t = r.tricks;
                    max_turns = r.turns;
                }
            }
        });
    check(max_t == 771u && max_turns == 5618u, "prev_builder CRITICAL #1 GoE fix recovers Our_771");
    std::printf("[PASS] prev_builder GoE fix: recovered %u/%u from rem=0 terminal\n", max_t, max_turns);
}

} // namespace

int main(int argc, char** argv) {
#ifdef NDEBUG
    uint32_t h1_count = 10000u;
#else
    uint32_t h1_count = 200u;
#endif
    bool     run_s8_audit  = false;
    uint32_t audit_count   = 50000u;
    uint32_t audit_threads = 0u;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--h1-count") == 0 && i + 1 < argc) {
            h1_count = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--s8-audit") == 0) {
            run_s8_audit = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                audit_count = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            }
        } else if (std::strcmp(argv[i], "--audit-threads") == 0 && i + 1 < argc) {
            audit_threads = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        }
    }

    if (run_s8_audit) {
        const auto s8 = bmn_test::run_s8_statistical_audit(audit_count, audit_threads);
        check(s8.deals == audit_count && s8.bad_seeds == 0u, "S8 audit seed count clean");
        check(s8.leaves_checked == s8.total_hits26 && s8.leaves_passed == s8.leaves_checked &&
              s8.mismatches == 0u, "S8 audit 100% leaf forward verification");
        return (g_failures == 0) ? 0 : 1;
    }

    test_expand_prev_fast_equivalence();

    const auto our771  = parse_deal_26("K---KJKQ--------QAJ----J--", "---K-----J-Q--A--A--Q---A-");
    const auto our764  = parse_deal_26("--A--K-Q-J-QA------K----KJ", "----JJ--------Q--A--K--Q-A");
    const auto our748  = parse_deal_26("---AK-A----K--Q--J----K-JJ", "----J---AQQKQ-A-----------");
    const auto nessler = parse_deal_26(bmn::test_vectors::kNesslerDeal.p1, bmn::test_vectors::kNesslerDeal.p2);

    verify_full_spine("Our_771", our771, 771u, 5618u, true);
    verify_full_spine("Our_764", our764, 764u, 5603u, false);
    verify_full_spine("Our_748", our748, 748u, 5269u, false);
    verify_full_spine("Nessler_1164", nessler, 1164u, 8344u, true);

    test_prev_builder_goe_fix(our771);
    const auto h1 = bmn_test::run_h1_benchmark(h1_count);
    check(h1.bad_deals == 0u && h1.deals == h1_count, "H1 benchmark clean");

    if (g_failures > 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL SPINE HARVESTER TESTS PASSED.\n");
    return 0;
}
