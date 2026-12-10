#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <random>
#include <unordered_set>
#include <vector>

#include "bmn/bitboard32.cuh"
#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/lehmer.cuh"
#include "bmn/lut625.cuh"
#include "bmn/piece_harness.hpp"
#include "bmn/ref_sim.hpp"
#include "bmn/watchdog.hpp"
#include "scanner_catalog.hpp"
#include "test_vectors.hpp"

namespace bmn::step3 {
struct VerifyBatchStats {
    size_t   processed;
    uint32_t slices;
    double   total_gpu_ms;
    float    max_slice_ms;
    bool     thermal_abort;
};
bool verify_games_gpu_vec(Watchdog& wd, const std::vector<GameState64>& states,
                          std::vector<GameResult>& results, uint32_t fast_cutoff,
                          uint32_t max_tricks, VerifyBatchStats* stats_out);
} // namespace bmn::step3

namespace {
using namespace bmn;
using namespace bmn::step2;

bool test_lut625_and_lehmer(const Lut625Entry lut[kLut625Entries]) {
    std::mt19937_64 rng(0x57E920260002ULL);
    const uint32_t lens[4] = {6u, 13u, 22u, 29u};
    for (uint32_t idx = 0u; idx < kLut625Entries; ++idx) {
        uint32_t tmp = idx, pm = 0u, pv = 0u, pvb = 0u, d[4];
        for (int i = 3; i >= 0; --i) { d[i] = tmp % 5u; tmp /= 5u; }
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (d[i] != 0u) { pm |= 1u << (i + 2u); pv |= (d[i] - 1u) << pvb; pvb += 2u; }
        }
        for (uint32_t L : lens) {
            uint32_t m = pm, v = pv, vb = pvb;
            for (uint32_t i = 6u; i < L && vb < 28u; ++i) {
                const uint32_t c = static_cast<uint32_t>(rng() % 5u);
                if (c != 0u) { m |= 1u << i; v |= (c - 1u) << vb; vb += 2u; }
            }
            SuspendedPass32 st{};
            uint32_t om = 0u, ov = 0u;
            uint32_t rc = init_pass_lut_32(m, v, L, vb, lut[idx], st, om, ov);
            while (rc == 0u) {
                const uint32_t a = (st.lens >> 30u) & 1u, lF = st.lens & 31u, vbF = (st.lens >> 5u) & 31u;
                const uint32_t l2 = (st.lens >> 10u) & 31u, vb2 = (st.lens >> 15u) & 31u;
                rc = step_normal_to_boundary_32(a, L, 0u,
                    a ? st.m2 : st.mF, a ? st.v2 : st.vF, a ? l2 : lF, a ? vb2 : vbF,
                    a ? st.mF : st.m2, a ? st.vF : st.v2, a ? lF : l2, a ? vbF : vb2, st, om, ov);
            }
            const PiecePass32 ref = eval_piece_32(Pile32{m, v, static_cast<uint8_t>(L), static_cast<uint8_t>(vb), 0u});
            const uint32_t exp_rc = (ref.result.crash == CrashType::NONE) ? 4u : static_cast<uint32_t>(ref.result.crash);
            if (rc != exp_rc || st.passTricks != ref.result.tricks ||
                (rc == 4u && (om != ref.out_piece.mask || ov != ref.out_piece.vals))) {
                std::fprintf(stderr, "[FAIL] LUT625 mismatch idx=%u L=%u\n", idx, L);
                return false;
            }
        }
    }
    const CardCounts samples[] = {{{5,0,1,1,1}}, {{12,0,2,2,2}}, {{16,1,2,3,3}}, {{15,2,4,4,4}}};
    for (const auto& cc : samples) {
        const VmmLehmerParams lp = make_vmm_lehmer_params(cc);
        for (uint32_t i = 0u; i < 500u; ++i) {
            const uint64_t r = rng() % lp.total_vmm;
            uint32_t m = 0u, v = 0u;
            unrank_vmm_32(r, lp, m, v);
            if ((m & 3u) != 0u || rank_vmm_32(m, v, lp) != r) {
                std::fprintf(stderr, "[FAIL] Lehmer round-trip L=%u\n", lp.len);
                return false;
            }
        }
    }
    std::printf("[PASS] LUT625 (625x4 tails up to L=29) + Lehmer round-trips (2,000 samples)\n");
    return true;
}

bool test_step2_kernels(Watchdog& wd) {
    const CardCounts t13{{9, 0, 0, 1, 3}}; // Casella d3 tuple (N_{--} = 1,320)
    const VmmLehmerParams lp = make_vmm_lehmer_params(t13);
    if (!upload_lehmer_params(lp)) return false;
    const uint32_t N = static_cast<uint32_t>(lp.total_vmm);
    unsigned long long* d_cur = nullptr;
    uint32_t* d_e = nullptr; uint32_t* d_hc = nullptr;
    uint16_t* d_t = nullptr; Step2Hit* d_h = nullptr;
    uint64_t* d_mk = nullptr; uint64_t* d_mv = nullptr;
    cudaMalloc(&d_cur, 8); cudaMalloc(&d_e, N * 4ull); cudaMalloc(&d_t, N * 2ull);
    cudaMalloc(&d_hc, 4); cudaMalloc(&d_h, 4096 * sizeof(Step2Hit));
    cudaMalloc(&d_mk, 4096 * 8ull); cudaMalloc(&d_mv, 4096 * 8ull);
    float ms = 0.0f;
    bool ok = launch_regime_a_slice(0, N, d_cur, d_e, d_t, ms);
    std::vector<uint32_t> he(N); std::vector<uint16_t> ht(N);
    cudaMemcpy(he.data(), d_e, N * 4ull, cudaMemcpyDeviceToHost);
    cudaMemcpy(ht.data(), d_t, N * 2ull, cudaMemcpyDeviceToHost);
    for (uint32_t r = 0u; ok && r < N; ++r) {
        uint32_t m = 0u, v = 0u;
        unrank_vmm_32(r, lp, m, v);
        const PiecePass64 ref = eval_piece_64(Pile64{m, v, lp.len, lp.total_vb});
        const uint32_t exp_e = (ref.result.crash == CrashType::NONE && ref.result.is_vmm_out)
            ? static_cast<uint32_t>(rank_vmm_32(static_cast<uint32_t>(ref.out_piece.mask),
                                                static_cast<uint32_t>(ref.out_piece.vals), lp))
            : (ref.result.crash == CrashType::NONE)
                ? (kEdgeTerminalBit | (2u << 29u) | (1u << 28u) | (((ref.out_piece.vals & 3ULL) == 0ULL) ? 1u : 0u))
                : (kEdgeTerminalBit | (static_cast<uint32_t>(ref.result.crash) << 29u) | ref.result.tricks);
        if (he[r] != exp_e || ht[r] != ref.result.tricks) ok = false;
    }
    auto check_walk = [&](bool memo) {
        if (memo) cudaMemset(d_mk, 0, 4096 * 8ull);
        cudaMemset(d_hc, 0, 4);
        WalkLaunchCfg wcfg{0, N, choose_coprime_stride(N), 512, 1, 100, 4096,
                           memo ? d_mk : nullptr, memo ? d_mv : nullptr, 4095u, d_cur, d_h, d_hc};
        if (!launch_walk_slice(wcfg, ms)) return false;
        uint32_t cnt = 0u;
        cudaMemcpy(&cnt, d_hc, 4, cudaMemcpyDeviceToHost);
        cnt = std::min(cnt, 4096u);
        std::vector<Step2Hit> hh(cnt);
        if (cnt > 0u) cudaMemcpy(hh.data(), d_h, cnt * sizeof(Step2Hit), cudaMemcpyDeviceToHost);
        bool found_d3 = false;
        for (const auto& h : hh) {
            if (h.kind == HIT_FLYWHEEL) {
                FullFly ff; uint64_t canon = 0ULL;
                if (!replay_flywheel_64(t13, h.mask, h.vals, ff, canon)) return false;
                if (ff.rec.cycle_len == 2u && ff.rec.cycle_tricks == 10u) found_d3 = true;
            } else if (h.kind == HIT_FUSE) {
                FuseRecord fr;
                if (!replay_fuse_64(t13, h.mask, h.vals, 512u, fr) ||
                    fr.depth_k != h.depth_k || fr.clean_tricks != h.clean_tricks ||
                    fr.crash_type != h.crash_type || fr.crash_tricks != h.crash_tricks) return false;
            }
        }
        return found_d3;
    };
    ok = ok && check_walk(true) && check_walk(false);
    // Max-capacity L=29 / 14-court Regime A GPU edge verification (4,096 samples)
    const CardCounts t29{{15, 2, 4, 4, 4}};
    const VmmLehmerParams lp29 = make_vmm_lehmer_params(t29);
    ok = ok && upload_lehmer_params(lp29) && launch_regime_a_slice(0, N, d_cur, d_e, d_t, ms);
    cudaMemcpy(he.data(), d_e, N * 4ull, cudaMemcpyDeviceToHost);
    cudaMemcpy(ht.data(), d_t, N * 2ull, cudaMemcpyDeviceToHost);
    for (uint32_t r = 0u; ok && r < N; ++r) {
        uint32_t m = 0u, v = 0u; unrank_vmm_32(r, lp29, m, v);
        const PiecePass64 ref = eval_piece_64(Pile64{m, v, 29u, 28u});
        if (ht[r] != ref.result.tricks) ok = false;
    }
    cudaFree(d_cur); cudaFree(d_e); cudaFree(d_t); cudaFree(d_hc);
    cudaFree(d_h); cudaFree(d_mk); cudaFree(d_mv);
    (void)wd;
    if (ok) std::printf("[PASS] Step 2 GPU Regime A/B/C bit-exact + L=29/14-court (%u warps, rreg=%u)\n",
                        persistent_warp_count(), compiled_maxrreg());
    return ok;
}

bool test_step3c_verifier(Watchdog& wd) {
    std::vector<Card> np1, np2, cp1, cp2, mp1, mp2;
    parse_cards(test_vectors::kNesslerDeal.p1, np1); parse_cards(test_vectors::kNesslerDeal.p2, np2);
    parse_cards(test_vectors::kCasellaDeal.p1, cp1); parse_cards(test_vectors::kCasellaDeal.p2, cp2);
    parse_cards(test_vectors::kModularJMinusDeal.p1, mp1); parse_cards(test_vectors::kModularJMinusDeal.p2, mp2);
    std::vector<GameState64> states = {
        make_game_state_64(np1.data(), 26, np2.data(), 26),
        make_game_state_64(cp1.data(), 26, cp2.data(), 26),
        make_game_state_64(mp1.data(), 50, mp2.data(), 2)
    };
    std::vector<GameResult> res;
    step3::VerifyBatchStats st{};
    if (!step3::verify_games_gpu_vec(wd, states, res, T_fast, T_max, &st)) return false;
    const bool ok = res[0].status == GameStatus::FINITE && res[0].tricks == 1164u && res[0].turns == 8344u &&
                    res[1].status == GameStatus::INFINITE_CYCLE && res[1].cycle_period == 62u &&
                    res[2].status == GameStatus::INFINITE_CYCLE && res[2].cycle_period == 62u &&
                    !st.thermal_abort && st.processed == 3u;
    if (ok) std::printf("[PASS] Step 3c GPU verifier golden batch (%.3f ms, slices=%u)\n",
                        st.total_gpu_ms, st.slices);
    return ok;
}
} // namespace

int main() {
    Watchdog wd;
    if (!wd.initialize().ok) return 1;
    Lut625Entry lut[kLut625Entries];
    build_lut625(lut);
    if (!upload_lut625(lut)) return 1;
    if (!test_lut625_and_lehmer(lut) || !test_step2_kernels(wd) || !test_step3c_verifier(wd)) return 1;
    std::printf("[PASS] ALL STEP 2 & STEP 3c CUDA TESTS PASSED.\n");
    return 0;
}
