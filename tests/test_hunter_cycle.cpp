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

    std::printf("[PASS] test_hunter_cycle: Casella p=62 + WR origin provenance verified EXACT, 0 PII.\n");
    return 0;
}
