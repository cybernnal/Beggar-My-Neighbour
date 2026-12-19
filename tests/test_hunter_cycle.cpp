#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/ref_sim.hpp"
#include "hunter_io.hpp"

namespace {

std::string read_and_remove(const char* path) {
    std::ifstream ifs(path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    ifs.close();
    std::remove(path);
    return ss.str();
}

bool has_pii(const std::string& txt) {
    char user_buf[128] = {};
    const DWORD ulen = GetEnvironmentVariableA("USERNAME", user_buf, static_cast<DWORD>(sizeof(user_buf)));
    if (ulen > 0u && txt.find(user_buf) != std::string::npos) return true;
    return txt.find("C:\\") != std::string::npos || txt.find("C:/") != std::string::npos;
}

} // namespace

int main() {
    // 1. Casella 62-trick infinite cycle alert check.
    const std::string p1_s = "---K---Q-KQAJ-----AAJ--J--";
    const std::string p2_s = "----------Q----KQ-J-----KA";
    std::vector<bmn::Card> c1, c2;
    if (!bmn::parse_cards(p1_s, c1) || !bmn::parse_cards(p2_s, c2)) return 1;
    const bmn::GameState64 st = bmn::make_game_state_64(c1.data(), 26u, c2.data(), 26u, 0u);
    const bmn::GameResult gr  = bmn::simulate_game_64(st, bmn::bench::kBenchFastCutoff, bmn::T_max);
    if (gr.status != bmn::GameStatus::INFINITE_CYCLE || gr.cycle_period != 62u) return 1;

    const char* cyc_tmp = "test_hunter_cycle_out.tmp";
    std::remove(cyc_tmp);
    const bool ok_cyc = bmn::hunter::write_infinite_cycle_alert(
        cyc_tmp, "W99", 0xCAFEBABE12345678ULL, st, gr, 12.5, 5000000000ULL, 64u, 34.5);
    const std::string cyc_txt = read_and_remove(cyc_tmp);
    if (!ok_cyc || has_pii(cyc_txt) ||
        cyc_txt.find("status=INFINITE_CYCLE") == std::string::npos ||
        cyc_txt.find("period=62") == std::string::npos ||
        cyc_txt.find("engine_match=EXACT") == std::string::npos ||
        cyc_txt.find("P1=" + p1_s) == std::string::npos ||
        cyc_txt.find("P2=" + p2_s) == std::string::npos ||
        cyc_txt.find("tool=https://github.com/cybernnal/Beggar-My-Neighbour") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] Casella cycle alert failed:\n%s\n", cyc_txt.c_str());
        return 1;
    }

    // 2. World-record / 1,000+ alert with origin_hit provenance check.
    const std::string np1_s = "---AJ--Q---------QAKQJJ-QK";
    const std::string np2_s = "-----A----KJ-K--------A---";
    std::vector<bmn::Card> n1, n2;
    if (!bmn::parse_cards(np1_s, n1) || !bmn::parse_cards(np2_s, n2)) return 1;
    const bmn::GameState64 nst = bmn::make_game_state_64(n1.data(), 26u, n2.data(), 26u, 0u);
    bmn::hunter::VerifiedDeal vd{};
    if (!bmn::hunter::verify_elite_deal(nst, vd) || vd.tricks != 1164u || vd.turns != 8344u) return 1;

    const char* wr_tmp = "test_hunter_wr_out.tmp";
    std::remove(wr_tmp);
    const bool ok_wr = bmn::hunter::write_world_record_alert(
        wr_tmp, "W99", 0x1122334455667788ULL, vd, 99.5, 42000000000ULL, &st, 1100u);
    const std::string wr_txt = read_and_remove(wr_tmp);
    if (!ok_wr || has_pii(wr_txt) ||
        wr_txt.find("gpu_origin_tricks=1100 prev_climb_dt=+64") == std::string::npos ||
        wr_txt.find("origin_p1=" + p1_s) == std::string::npos ||
        wr_txt.find("origin_p2=" + p2_s) == std::string::npos ||
        wr_txt.find("tool=https://github.com/cybernnal/Beggar-My-Neighbour") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] WR provenance alert failed:\n%s\n", wr_txt.c_str());
        return 1;
    }

    // 3. 500+ raw deep-tail stats: OLS recovery, save/load round-trip, legacy compat, snapshot fold.
    {
        using namespace bmn::hunter;
        HunterStats syn{};
        syn.worker_id      = "W99";
        syn.raw_tail_evals = 123456789012ULL;
        const double kTrueLam = 0.03484;
        const double kScale   = 1.0e9;
        for (uint32_t k = 0u; k < kRawTailBins; ++k) {
            const double t0 = static_cast<double>(kRawTailMinTricks + 10u * k);
            const uint64_t s0 = static_cast<uint64_t>(std::llround(kScale * std::exp(-kTrueLam * (t0 - 500.0))));
            const uint64_t s1 = (k + 1u < kRawTailBins)
                                    ? static_cast<uint64_t>(std::llround(kScale * std::exp(-kTrueLam * (t0 + 10.0 - 500.0))))
                                    : 0ULL;
            syn.raw_tail_hist[k] = s0 - s1;
        }
        const double est = estimate_gpu_deep_tail_lambda(syn.raw_tail_hist);
        if (std::fabs(est - kTrueLam) > 1e-6) {
            std::fprintf(stderr, "[FAIL] deep tail OLS mismatch: got %.6f expected %.6f\n", est, kTrueLam);
            return 1;
        }
        const char* st_tmp = "test_hunter_stats_500.tmp";
        std::remove(st_tmp);
        if (!save_hunter_stats(st_tmp, syn)) { std::fprintf(stderr, "[FAIL] save_hunter_stats failed\n"); return 1; }
        HunterStats loaded{};
        const bool ok_ld = load_hunter_stats(st_tmp, loaded);
        const std::string st_txt = read_and_remove(st_tmp);
        if (!ok_ld || has_pii(st_txt) || loaded.raw_tail_evals != syn.raw_tail_evals ||
            st_txt.find("gpu_deep_tail_lambda_hat=0.03484") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] deep tail stats round-trip failed\n");
            return 1;
        }
        for (uint32_t k = 0u; k < kRawTailBins; ++k) {
            if (loaded.raw_tail_hist[k] != syn.raw_tail_hist[k]) {
                std::fprintf(stderr, "[FAIL] raw_tail bin %u mismatch\n", k);
                return 1;
            }
        }
        // Legacy backward-compatibility check (no raw_tail_* keys) + snapshot slow_finite_900 fold.
        const char* leg_tmp = "test_hunter_stats_legacy.tmp";
        {
            std::ofstream ofs(leg_tmp, std::ios::trunc);
            ofs << "worker_id=W00\ngpu_finite_games=5000\ns8_deals=42\ns8_ge_500=7\n";
        }
        HunterStats leg{};
        const bool ok_leg = load_hunter_stats(leg_tmp, leg);
        std::remove(leg_tmp);
        if (!ok_leg || leg.gpu.finite_games != 5000ULL || leg.s8.deals != 42ULL || leg.s8.ge[2] != 7ULL ||
            leg.raw_tail_evals != 0ULL || estimate_gpu_deep_tail_lambda(leg.raw_tail_hist) != 0.0) {
            std::fprintf(stderr, "[FAIL] legacy hunter_stats compat failed\n");
            return 1;
        }
        HunterStats sess{};
        sess.raw_tail_evals = 999ULL;
        sess.add_raw_tail_hit(499u); // ignored (< 500)
        sess.add_raw_tail_hit(500u); // bin 0
        sess.add_raw_tail_hit(895u); // bin 39
        sess.add_raw_tail_hit(900u); // bin 40
        sess.add_raw_tail_hit(1400u); // bin 40 (clamped)
        AtomicHunterStats as8{};
        as8.slow_finite_900.fetch_add(2ULL, std::memory_order_relaxed);
        const HunterStats snap = make_stats_snapshot(leg, "W00", sess, as8);
        if (snap.raw_tail_evals != 999ULL || snap.raw_tail_hist[0] != 1ULL ||
            snap.raw_tail_hist[39] != 1ULL || snap.raw_tail_hist[40] != 4ULL) {
            std::fprintf(stderr, "[FAIL] make_stats_snapshot raw_tail fold failed\n");
            return 1;
        }
    }

    std::printf("[PASS] test_hunter_cycle: Casella p=62 + WR provenance + 500+ raw deep-tail stats verified EXACT, 0 PII.\n");
    return 0;
}
