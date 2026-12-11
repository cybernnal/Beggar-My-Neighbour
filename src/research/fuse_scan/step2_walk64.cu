#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/piece_harness.hpp"
#include "bmn/types.hpp"
#include "bmn/watchdog.hpp"
#include "bmn/zstd_io.hpp"
#include "walk64_helpers.hpp"

namespace bmn::walk64 {

constexpr uint32_t kBlocks   = 24u * 8u; // 192 blocks = 768 warps = 24,576 threads
constexpr uint32_t kThreads  = 128u;
constexpr uint32_t kHitCap   = 262144u;
constexpr float    kTargetMs = 420.0f;

struct Hit64 {
    uint64_t mask;
    uint32_t vals, clean_tricks;
    uint16_t depth_k, crash_tricks;
    uint8_t  kind, crash_type;
    uint16_t pad;
};

struct Walk64Cfg {
    uint64_t  seed_base;
    uint32_t  base_vals;
    uint8_t   len, courts;
    uint16_t  min_fuse_depth;
    uint32_t  min_fuse_tricks, max_depth, walks_per_thread, hit_cap;
    Hit64*    d_hits;
    uint32_t* d_hit_count;
};

namespace detail {

__device__ inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

__device__ inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u;
    return s;
}

// Register-only uniform V_{--} piece sampler for L in [30, 45], courts <= 13 (zero lmem).
__device__ inline void sample_vmm_64(uint32_t& rng, uint32_t L, uint32_t courts,
                                     uint32_t base_vals, uint64_t& out_m, uint32_t& out_v) {
    uint64_t mask = 0ULL;
    const uint32_t span = L - 2u;
    for (uint32_t i = 0u; i < courts; ++i) {
        while (true) {
            const uint64_t bit = 1ULL << (2u + (xorshift32(rng) % span));
            if ((mask & bit) == 0ULL) { mask |= bit; break; }
        }
    }
    uint32_t vals = base_vals;
    for (uint32_t i = courts; i > 1u; --i) {
        const uint32_t j = xorshift32(rng) % i;
        const uint32_t si = (i - 1u) * 2u, sj = j * 2u;
        const uint32_t diff = ((vals >> si) ^ (vals >> sj)) & 3u;
        vals ^= (diff << si) | (diff << sj);
    }
    out_m = mask; out_v = vals;
}

__device__ inline void emit_hit64(const Walk64Cfg& cfg, uint64_t m, uint32_t v, uint32_t clean,
                                  uint32_t depth, uint32_t ct, uint8_t kind, uint8_t ctype) {
    const uint32_t slot = atomicAdd(cfg.d_hit_count, 1u);
    if (slot < cfg.hit_cap) {
        cfg.d_hits[slot] = Hit64{m, v, clean, static_cast<uint16_t>(min(depth, 65535u)),
                                 static_cast<uint16_t>(min(ct, 65535u)), kind, ctype, 0u};
    }
}

__global__ void __launch_bounds__(128, 8)
walk64_brent_kernel(Walk64Cfg cfg) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t sm = cfg.seed_base ^ (static_cast<uint64_t>(gid) * 0xD1B54A32D192ED03ULL);
    uint32_t rng = static_cast<uint32_t>(splitmix64(sm)) | 1u;
    const uint8_t L = cfg.len, vb = static_cast<uint8_t>(cfg.courts * 2u);

    for (uint32_t w = 0u; w < cfg.walks_per_thread; ++w) {
        uint64_t sM = 0ULL; uint32_t sV = 0u;
        sample_vmm_64(rng, L, cfg.courts, cfg.base_vals, sM, sV);
        uint64_t cM = sM, tM = sM;
        uint32_t cV = sV, tV = sV, depth = 0u, clean = 0u, power = 1u, lam = 0u;

        while (true) {
            const PiecePass64 pp = eval_piece_64(Pile64{cM, cV, L, vb});
            if (pp.result.crash != CrashType::NONE) {
                if (depth >= cfg.min_fuse_depth || (depth >= 2u && clean + pp.result.tricks >= cfg.min_fuse_tricks)) {
                    emit_hit64(cfg, sM, sV, clean, depth, pp.result.tricks, 2u, static_cast<uint8_t>(pp.result.crash));
                }
                break;
            }
            ++depth; clean += pp.result.tricks;
            cM = pp.out_piece.mask; cV = static_cast<uint32_t>(pp.out_piece.vals);
            if ((cM & 3ULL) != 0ULL) {
                const uint32_t ct = ((cV & 3u) == 0u) ? 1u : 0u;
                if (depth >= cfg.min_fuse_depth || (depth >= 2u && clean + ct >= cfg.min_fuse_tricks)) {
                    emit_hit64(cfg, sM, sV, clean, depth, ct, 2u, 2u);
                }
                break;
            }
            ++lam;
            if (cM == tM && cV == tV) { emit_hit64(cfg, cM, cV, clean, lam, 0u, 1u, 0u); break; }
            if (depth >= cfg.max_depth) { emit_hit64(cfg, sM, sV, clean, depth, 0u, 3u, 0u); break; }
            if (lam == power) { tM = cM; tV = cV; power <<= 1u; lam = 0u; }
        }
    }
}

} // namespace detail
} // namespace bmn::walk64

int main(int argc, char** argv) {
    using namespace bmn;
    using namespace bmn::walk64;
    std::filesystem::path out_dir = "catalogs";
    uint32_t budget_sec = 90u, min_len = 30u, max_len = 40u, min_ft = 85u, max_d = 2048u;
    uint16_t min_fd = 6u;
    uint64_t walks_per_tuple = 25000000ULL, seed = 0x5A6420260001ULL;
    bool merge_out = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nu = [&]() { return (i + 1 < argc) ? std::strtoull(argv[++i], nullptr, 10) : 0ULL; };
        if (a == "--merge-out") merge_out = true;
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--budget-sec") budget_sec = static_cast<uint32_t>(nu());
        else if (a == "--min-len") min_len = static_cast<uint32_t>(nu());
        else if (a == "--max-len") max_len = static_cast<uint32_t>(nu());
        else if (a == "--walks-per-tuple") walks_per_tuple = nu();
        else if (a == "--min-fuse-depth") min_fd = static_cast<uint16_t>(nu());
        else if (a == "--min-fuse-tricks") min_ft = static_cast<uint32_t>(nu());
        else if (a == "--seed") seed = nu();
    }
    Watchdog wd;
    if (const auto r = wd.initialize(); !r.ok) { std::fprintf(stderr, "[FAIL] %s\n", r.reason.c_str()); return 1; }
    FlywheelCatalog fc{}; FuseCatalog uc{};
    Key64Set seen_fly, seen_fu;
    const auto tuples = load_and_rank_tuples(out_dir, merge_out, min_len, max_len, fc, uc, seen_fly, seen_fu);

    Hit64* d_hits = nullptr; uint32_t* d_hc = nullptr;
    const size_t hbytes = kHitCap * sizeof(Hit64);
    if (!wd.check_vram_allocation(hbytes + 4u).ok || cudaMalloc(&d_hits, hbytes) != cudaSuccess ||
        cudaMalloc(&d_hc, 4u) != cudaSuccess) return 1;
    wd.record_vram_alloc(hbytes + 4u);
    std::vector<Hit64> hh(kHitCap);
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t total_walks = 0ULL; size_t added_fly = 0, added_fu = 0, done_t = 0;
    uint32_t wpt = 64u, best_k = 0u; double best_avg = 0.0; uint8_t best_p2 = 0u; float max_ms = 0.0f;
    for (size_t ti = 0; ti < tuples.size(); ++ti) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= budget_sec) break;
        const CardCounts& cc = tuples[ti].second;
        const uint32_t bvals = pack_base_vals(cc);
        uint64_t tw = 0ULL; uint32_t tup_fu = 0u;
        while (tw < walks_per_tuple) {
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= budget_sec) break;
            if (wd.poll_telemetry(false, true) == ThermalAction::HARD_ABORT) { ti = tuples.size(); break; }
            cudaMemset(d_hc, 0, 4u);
            const Walk64Cfg wcfg{seed++, bvals, cc.total(), cc.courts(), min_fd, min_ft, max_d, wpt, kHitCap, d_hits, d_hc};
            cudaEventRecord(e0);
            detail::walk64_brent_kernel<<<kBlocks, kThreads>>>(wcfg);
            cudaEventRecord(e1);
            if (cudaGetLastError() != cudaSuccess || cudaEventSynchronize(e1) != cudaSuccess) return 1;
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            max_ms = std::max(max_ms, ms);
            const uint64_t batch = uint64_t(kBlocks) * kThreads * wpt;
            tw += batch; total_walks += batch;
            const float ratio = (ms <= 1.0f) ? 4.0f : std::clamp(kTargetMs / ms, 0.25f, 2.5f);
            wpt = (ms >= limits::kTdrHardBoundMs) ? 16u : std::clamp(uint32_t(wpt * ratio), 16u, 4096u);
            uint32_t cnt = 0u; cudaMemcpy(&cnt, d_hc, 4u, cudaMemcpyDeviceToHost);
            cnt = std::min(cnt, kHitCap);
            if (cnt == 0u) continue;
            cudaMemcpy(hh.data(), d_hits, cnt * sizeof(Hit64), cudaMemcpyDeviceToHost);
            for (uint32_t i = 0u; i < cnt; ++i) {
                if (hh[i].kind != 2u) {
                    FlywheelRecord r; std::vector<PhaseEntry> ph; PieceKey64 ck{};
                    if (replay_fly_64(cc, hh[i].mask, hh[i].vals, r, ph, ck) && seen_fly.insert(ck).second) {
                        r.phase_offset = static_cast<uint32_t>(fc.phases.size());
                        fc.records.push_back(r); fc.phases.insert(fc.phases.end(), ph.begin(), ph.end());
                        ++added_fly; best_p2 = std::max(best_p2, r.max_p2_len);
                        best_avg = std::max(best_avg, double(r.cycle_tricks) / r.cycle_len);
                        continue;
                    }
                }
                FuseRecord fr; const PieceKey64 fk{hh[i].mask, hh[i].vals, cc.total()};
                if (tup_fu < 128u && seen_fu.insert(fk).second && replay_fuse_64_full(cc, hh[i].mask, hh[i].vals, fr)) {
                    uc.records.push_back(fr); ++added_fu; ++tup_fu;
                    best_k = std::max<uint32_t>(best_k, fr.depth_k);
                }
            }
        }
        ++done_t;
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaFree(d_hits); cudaFree(d_hc);
    wd.record_vram_free(hbytes + 4u);
    const auto fb = serialize_flywheel_catalog(fc), ub = serialize_fuse_catalog(uc);
    if (!write_zstd_atomic(out_dir / "flywheels.cat.zst", fb.data(), fb.size(), kDefaultZstdLevel, &wd).ok ||
        !write_zstd_atomic(out_dir / "fuses.cat.zst", ub.data(), ub.size(), kDefaultZstdLevel, &wd).ok) return 1;
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[Walk64] L=%u..%u tuples=%zu/%zu walks=%llu (%.2fM/s) +fly=%zu +fuse=%zu bestAvg=%.2f bestP2=%u bestK=%u maxSlice=%.1fms wall=%.1fs gpu=%uC\n",
                min_len, max_len, done_t, tuples.size(), static_cast<unsigned long long>(total_walks),
                wall > 0.0 ? (total_walks / 1e6) / wall : 0.0, added_fly, added_fu,
                best_avg, best_p2, best_k, max_ms, wall, wd.telemetry().gpu_temp_c);
    return 0;
}
