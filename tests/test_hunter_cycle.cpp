#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/ref_sim.hpp"
#include "hunter_io.hpp"

int main() {
    const std::string p1_s = "---K---Q-KQAJ-----AAJ--J--";
    const std::string p2_s = "----------Q----KQ-J-----KA";
    std::vector<bmn::Card> c1, c2;
    if (!bmn::parse_cards(p1_s, c1) || !bmn::parse_cards(p2_s, c2)) {
        std::fprintf(stderr, "[FAIL] parse Casella deal\n");
        return 1;
    }
    const bmn::GameState64 st = bmn::make_game_state_64(c1.data(), 26u, c2.data(), 26u, 0u);
    const bmn::GameResult gr  = bmn::simulate_game_64(st, bmn::bench::kBenchFastCutoff, bmn::T_max);
    if (gr.status != bmn::GameStatus::INFINITE_CYCLE || gr.cycle_period != 62u) {
        std::fprintf(stderr, "[FAIL] expected INFINITE_CYCLE period=62, got status=%u period=%u\n",
                     static_cast<unsigned>(gr.status), gr.cycle_period);
        return 1;
    }

    const char* tmp_path = "test_hunter_cycle_out.tmp";
    std::remove(tmp_path);
    const bool ok = bmn::hunter::write_infinite_cycle_alert(
        tmp_path, "W99", 0xCAFEBABE12345678ULL, st, gr, 12.5, 5000000000ULL, 64u, 34.5);

    std::ifstream ifs(tmp_path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    ifs.close();
    std::remove(tmp_path);
    const std::string txt = ss.str();

    char user_buf[128] = {};
    const DWORD ulen = GetEnvironmentVariableA("USERNAME", user_buf, static_cast<DWORD>(sizeof(user_buf)));
    const bool has_user = (ulen > 0u && txt.find(user_buf) != std::string::npos);
    const bool has_path = (txt.find("C:\\") != std::string::npos || txt.find("C:/") != std::string::npos);

    const bool pass = ok && !has_user && !has_path &&
                      txt.find("status=INFINITE_CYCLE") != std::string::npos &&
                      txt.find("period=62") != std::string::npos &&
                      txt.find("engine_match=EXACT") != std::string::npos &&
                      txt.find("P1=" + p1_s) != std::string::npos &&
                      txt.find("P2=" + p2_s) != std::string::npos;
    if (!pass) {
        std::fprintf(stderr, "[FAIL] Casella cycle alert verification failed:\n%s\n", txt.c_str());
        return 1;
    }
    std::printf("[PASS] test_hunter_cycle: Casella 62-trick INFINITE_CYCLE alert verified EXACT, 0 PII.\n");
    return 0;
}
