#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "bmn/watchdog.hpp"
#include "spine_hunter_io.hpp"
#include "spine_kernel.hpp"

namespace bmn::spine {

struct DeviceBuffers {
    uint64_t*           d_gen_mask   = nullptr;
    uint64_t*           d_gen_rng    = nullptr;
    uint32_t*           d_gen_vals   = nullptr;
    unsigned long long* d_cursor     = nullptr;
    unsigned long long* d_evals_done = nullptr;
    GpuSpineHit*        d_hits       = nullptr;
    uint32_t*           d_hit_count  = nullptr;
    GpuSpineHit*        d_slow       = nullptr;
    uint32_t*           d_slow_count = nullptr;
    GpuSpineHit*        h_hits       = nullptr;
    GpuSpineHit*        h_slow       = nullptr;
    uint64_t            vram_bytes   = 0ULL;
    uint64_t            pinned_bytes = 0ULL;

    bool allocate(Watchdog& wd) {
        const uint32_t nt = spine_persistent_threads();
        vram_bytes = static_cast<uint64_t>(nt) * (sizeof(uint64_t) * 2u + sizeof(uint32_t))
                   + sizeof(unsigned long long) * 2u + sizeof(uint32_t) * 2u
                   + (static_cast<uint64_t>(kHitCap) + kSlowCap) * sizeof(GpuSpineHit);
        pinned_bytes = (static_cast<uint64_t>(kHitCap) + kSlowCap) * sizeof(GpuSpineHit);
        const auto vg = wd.check_vram_allocation(vram_bytes);
        const auto pg = wd.check_pinned_allocation(pinned_bytes);
        if (!vg.ok || !pg.ok) {
            std::fprintf(stderr, "[SPINE] HARD_ABORT alloc guard: %s %s\n",
                         vg.reason.c_str(), pg.reason.c_str());
            return false;
        }
        const bool ok = cudaMalloc(&d_gen_mask, nt * sizeof(uint64_t)) == cudaSuccess
                     && cudaMalloc(&d_gen_rng, nt * sizeof(uint64_t)) == cudaSuccess
                     && cudaMalloc(&d_gen_vals, nt * sizeof(uint32_t)) == cudaSuccess
                     && cudaMalloc(&d_cursor, sizeof(unsigned long long)) == cudaSuccess
                     && cudaMalloc(&d_evals_done, sizeof(unsigned long long)) == cudaSuccess
                     && cudaMalloc(&d_hits, kHitCap * sizeof(GpuSpineHit)) == cudaSuccess
                     && cudaMalloc(&d_hit_count, sizeof(uint32_t)) == cudaSuccess
                     && cudaMalloc(&d_slow, kSlowCap * sizeof(GpuSpineHit)) == cudaSuccess
                     && cudaMalloc(&d_slow_count, sizeof(uint32_t)) == cudaSuccess
                     && cudaHostAlloc(&h_hits, kHitCap * sizeof(GpuSpineHit), cudaHostAllocDefault) == cudaSuccess
                     && cudaHostAlloc(&h_slow, kSlowCap * sizeof(GpuSpineHit), cudaHostAllocDefault) == cudaSuccess;
        if (!ok) { free_all(wd); return false; }
        wd.record_vram_alloc(vram_bytes);
        wd.record_pinned_alloc(pinned_bytes);
        return true;
    }

    void free_all(Watchdog& wd) {
        if (d_gen_mask)   cudaFree(d_gen_mask);
        if (d_gen_rng)    cudaFree(d_gen_rng);
        if (d_gen_vals)   cudaFree(d_gen_vals);
        if (d_cursor)     cudaFree(d_cursor);
        if (d_evals_done) cudaFree(d_evals_done);
        if (d_hits)       cudaFree(d_hits);
        if (d_hit_count)  cudaFree(d_hit_count);
        if (d_slow)       cudaFree(d_slow);
        if (d_slow_count) cudaFree(d_slow_count);
        if (h_hits)       cudaFreeHost(h_hits);
        if (h_slow)       cudaFreeHost(h_slow);
        d_gen_mask = d_gen_rng = nullptr; d_gen_vals = nullptr;
        d_cursor = d_evals_done = nullptr; d_hits = d_slow = nullptr;
        d_hit_count = d_slow_count = nullptr; h_hits = h_slow = nullptr;
        if (vram_bytes > 0ULL) { wd.record_vram_free(vram_bytes); vram_bytes = 0ULL; }
        if (pinned_bytes > 0ULL) { wd.record_pinned_free(pinned_bytes); pinned_bytes = 0ULL; }
    }
};

inline bool init_generator_states(DeviceBuffers& buf, uint64_t seed) {
    const uint32_t nt = spine_persistent_threads();
    std::vector<uint64_t> hm(nt), hr(nt);
    std::vector<uint32_t> hv(nt);
    std::mt19937_64 rng(seed);
    for (uint32_t i = 0u; i < nt; ++i) {
        random_iid_deal_26(rng, hm[i], hv[i]);
        const uint64_t s = splitmix64(seed ^ (static_cast<uint64_t>(i + 1u) * 0x9E3779B97F4A7C15ULL));
        hr[i] = (s != 0ULL) ? s : 0xD1B54A32D192ED03ULL;
    }
    return cudaMemcpy(buf.d_gen_mask, hm.data(), nt * sizeof(uint64_t), cudaMemcpyHostToDevice) == cudaSuccess
        && cudaMemcpy(buf.d_gen_rng, hr.data(), nt * sizeof(uint64_t), cudaMemcpyHostToDevice) == cudaSuccess
        && cudaMemcpy(buf.d_gen_vals, hv.data(), nt * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess;
}

inline int run_spine_self_test(DeviceBuffers& buf, uint64_t seed) {
    constexpr uint32_t kRandN = 10000u;
    std::vector<SpineVerifyCase> cases;
    cases.reserve(kRandN + 4u);
    auto add_str = [&](const char* p1, const char* p2) {
        uint64_t m = 0ULL; uint32_t v = 0u;
        if (!encode_strings_26(p1, p2, m, v, false)) return false;
        cases.push_back(SpineVerifyCase{m, v, 0u});
        return true;
    };
    if (!add_str("---AJ--Q---------QAKQJJ-QK", "-----A----KJ-K--------A---") ||
        !add_str("---K---Q-KQAJ-----AAJ--J--", "----------Q----KQ-J-----KA") ||
        !add_str("JJJJQQQQKKKKAAAA----------", "--------------------------") ||
        !add_str("--------------------------", "JJJJQQQQKKKKAAAA----------")) {
        std::fprintf(stderr, "[SPINE SELF-TEST] FAIL: golden encode error\n");
        return 1;
    }
    std::mt19937_64 rng(seed ^ 0x5E1F7E57ULL);
    for (uint32_t i = 0u; i < kRandN; ++i) {
        uint64_t m = 0ULL; uint32_t v = 0u;
        random_iid_deal_26(rng, m, v);
        cases.push_back(SpineVerifyCase{m, v, 0u});
    }

    SpineVerifyCase* d_in = nullptr; SpineVerifyOut* d_out = nullptr;
    const uint32_t n = static_cast<uint32_t>(cases.size());
    if (cudaMalloc(&d_in, n * sizeof(SpineVerifyCase)) != cudaSuccess ||
        cudaMalloc(&d_out, n * sizeof(SpineVerifyOut)) != cudaSuccess) {
        if (d_in) cudaFree(d_in);
        if (d_out) cudaFree(d_out);
        return 1;
    }
    cudaMemcpy(d_in, cases.data(), n * sizeof(SpineVerifyCase), cudaMemcpyHostToDevice);
    const bool bok = launch_spine_verify_batch(d_in, d_out, n, kSpineFastCutoff);
    std::vector<SpineVerifyOut> hout(n);
    cudaMemcpy(hout.data(), d_out, n * sizeof(SpineVerifyOut), cudaMemcpyDeviceToHost);
    cudaFree(d_in); cudaFree(d_out);
    if (!bok) return 1;

    uint32_t bad = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        const GameResult ref = simulate_game_64(unpack_deal_26(cases[i].mask, cases[i].vals),
                                                kSpineFastCutoff, kSpineFastCutoff);
        const uint32_t exp_slow = (ref.status == GameStatus::TRUNCATED_TMAX) ? 1u : 0u;
        if (hout[i].tricks != ref.tricks || hout[i].turns != ref.turns || hout[i].slow_flag != exp_slow) ++bad;
    }
    if (bad > 0u || hout[0].tricks != 1164u || hout[0].turns != 8344u || hout[1].slow_flag != 1u) {
        std::fprintf(stderr, "[SPINE SELF-TEST] FAIL: verify bad=%u nessler=%u/%u casella_slow=%u\n",
                     bad, hout[0].tricks, hout[0].turns, hout[1].slow_flag);
        return 1;
    }

    // Stream 262,144 Markov deals; verify all persisted generator states + every emitted hit.
    SpineSliceCfg sc{buf.d_gen_mask, buf.d_gen_rng, buf.d_gen_vals, buf.d_cursor, buf.d_evals_done,
                     buf.d_hits, buf.d_hit_count, buf.d_slow, buf.d_slow_count,
                     262144ULL, 120u, kSpineFastCutoff, kHitCap, kSlowCap};
    float ms = 0.0f;
    if (!launch_spine_slice(sc, ms)) return 1;
    unsigned long long done = 0ULL; uint32_t hc = 0u;
    cudaMemcpy(&done, buf.d_evals_done, sizeof(done), cudaMemcpyDeviceToHost);
    cudaMemcpy(&hc, buf.d_hit_count, sizeof(hc), cudaMemcpyDeviceToHost);
    const uint32_t ncopy = std::min(hc, kHitCap);
    if (ncopy > 0u) cudaMemcpy(buf.h_hits, buf.d_hits, ncopy * sizeof(GpuSpineHit), cudaMemcpyDeviceToHost);

    const uint32_t nt = spine_persistent_threads();
    std::vector<uint64_t> gm(nt), gr(nt); std::vector<uint32_t> gv(nt);
    cudaMemcpy(gm.data(), buf.d_gen_mask, nt * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(gr.data(), buf.d_gen_rng, nt * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(gv.data(), buf.d_gen_vals, nt * sizeof(uint32_t), cudaMemcpyDeviceToHost);

    uint32_t inv_gen = 0u, inv_hit = 0u;
    for (uint32_t i = 0u; i < nt; ++i) {
        if (!valid_deal_26(gm[i], gv[i]) || gr[i] == 0ULL) ++inv_gen;
    }
    for (uint32_t i = 0u; i < ncopy; ++i) {
        if (!valid_deal_26(buf.h_hits[i].mask, buf.h_hits[i].vals)) { ++inv_hit; continue; }
        const GameResult r = simulate_game_64(unpack_deal_26(buf.h_hits[i].mask, buf.h_hits[i].vals),
                                              kSpineFastCutoff, kSpineFastCutoff);
        if (r.status != GameStatus::FINITE || r.tricks != buf.h_hits[i].tricks ||
            r.turns != buf.h_hits[i].turns) ++inv_hit;
    }
    if (inv_gen > 0u || inv_hit > 0u || done < 262144ULL) {
        std::fprintf(stderr, "[SPINE SELF-TEST] FAIL: done=%llu inv_gen=%u inv_hit=%u\n",
                     done, inv_gen, inv_hit);
        return 1;
    }
    std::printf("[SPINE SELF-TEST] PASS: verify=%u (0 err, Nessler 1164/8344, Casella slow=1) "
                "stream=%llu hits=%u inv_gen=0 inv_hit=0 occ=%d blk/SM (%.2f ms)\n",
                n, done, ncopy, spine_active_blocks_per_sm(), ms);
    return 0;
}

} // namespace bmn::spine
