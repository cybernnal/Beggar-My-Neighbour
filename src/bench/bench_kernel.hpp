#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace bmn::bench {

inline constexpr uint32_t kBenchBlockThreads   = 256u;
inline constexpr uint32_t kBenchQuantum        = 4u;
inline constexpr uint32_t sanitize_quantum(uint32_t q) {
    return (q <= 2u) ? 2u : (q <= 4u) ? 4u : (q <= 6u) ? 6u : 8u;
}
inline constexpr uint32_t kBenchFastCutoff     = 2048u;
inline constexpr uint32_t kBenchHitFlagSlow    = 1u;
inline constexpr uint32_t kBenchDefaultHitCap  = 524288u; // 12 MiB/slot staging (safe through RTX 5090)
inline constexpr uint32_t kBenchDefaultSlowCap = 4096u;   // 96 KiB/slot Stage-2 (>= 2048) staging
inline constexpr uint32_t kBenchAsyncSlots     = 2u;      // Double-buffered 2-stream overlap (Async2)
inline constexpr uint32_t kBenchHistBins       = 52u;     // 0-9, 10-19, ..., 500-509, 510+
inline constexpr uint32_t kBenchStatsCount     = 4u + kBenchHistBins; // 56 x uint64_t (448 B)
inline constexpr uint64_t kBenchInitSliceEvals = 12000000ULL;
inline constexpr int      kBenchMinCudaDriver  = 13000;   // R580+ (CUDA 13.x minor version compat)

struct BenchGpuSummary {
    int         device_id        = -1;
    std::string name;
    std::string pci_bus_id; // Slot ID only (e.g. 0000:01:00.0) for NVML handle lookup; zero PII
    int         sm_major         = 0;
    int         sm_minor         = 0;
    int         sm_count         = 0;
    int         clock_khz        = 0;
    int         mem_clock_khz    = 0;
    int         mem_bus_bits     = 0;
    int         l2_cache_bytes   = 0;
    uint64_t    vram_total_bytes = 0ULL;
    uint64_t    vram_free_bytes  = 0ULL;
    bool        integrated       = false;
};

struct BenchGpuInfo {
    bool                         available            = false;
    bool                         minor_ver_compat     = false; // true when 13000 <= drv < runtime
    int                          driver_version       = 0;     // e.g. 13050 -> CUDA 13.5
    int                          runtime_version      = 0;
    int                          selected_device      = -1;
    BenchGpuSummary              selected{};
    std::vector<BenchGpuSummary> all_gpus;
    int                          carveout_pct         = 0;
    int                          active_blocks_per_sm = 0;
    int                          max_warps_per_sm     = 0;
    int                          kernel_regs          = 0;
    uint32_t                     kernel_shared_bytes  = 0u;
    uint32_t                     kernel_local_bytes   = 0u;
    uint32_t                     launch_blocks        = 0u;
    uint32_t                     persistent_threads   = 0u;
    std::string                  status_note;
    std::string                  error_msg;
};

struct BenchHit {
    uint64_t mask;
    uint32_t vals;
    uint32_t tricks;
    uint32_t turns;
    uint32_t flags;
};

struct BenchVerifyCase {
    uint64_t mask;
    uint32_t vals;
    uint32_t pad;
};

struct BenchVerifyOut {
    uint32_t tricks;
    uint32_t turns;
    uint32_t slow_flag;
    uint32_t pad;
};

struct BenchSliceStats {
    uint64_t finite_games           = 0ULL;
    uint64_t sum_tricks             = 0ULL;
    uint64_t sum_turns              = 0ULL;
    uint64_t p1_wins                = 0ULL;
    uint64_t hist[kBenchHistBins]   = {};
};
static_assert(sizeof(BenchSliceStats) == kBenchStatsCount * sizeof(uint64_t),
              "BenchSliceStats must match 56-word device stats buffer");

struct BenchSliceResult {
    uint64_t        evals_done      = 0ULL;
    uint32_t        raw_hits        = 0u;
    uint32_t        copied_hits     = 0u;
    uint32_t        raw_slow        = 0u;
    uint32_t        copied_slow     = 0u;
    uint32_t        t_cut           = 0u;
    float           elapsed_ms      = 0.0f;
    const BenchHit* hits            = nullptr; // Pinned host view valid until slot is resubmitted/destroyed
    const BenchHit* slow            = nullptr;
    bool            stats_collected = false;
    BenchSliceStats stats{};
};

struct BenchGpuImpl;

struct BenchGpuCtx {
    BenchGpuImpl* impl               = nullptr;
    uint32_t      launch_blocks      = 0u;
    uint32_t      persistent_threads = 0u;
    uint32_t      hit_cap            = 0u;
    uint32_t      slow_cap           = 0u;
    uint64_t      vram_bytes         = 0ULL;
    uint64_t      pinned_bytes       = 0ULL;
};

inline std::string format_cuda_ver(int ver) {
    if (ver <= 0) return "0.0";
    return std::to_string(ver / 1000) + "." + std::to_string((ver % 1000) / 10);
}

inline uint64_t adapt_bench_slice_evals(uint64_t cur_target, float last_ms, float target_ms = 500.0f) {
    if (last_ms <= 1.0f) return std::min<uint64_t>(800000000ULL, cur_target * 2ULL);
    const float ratio = std::max(0.5f, std::min(1.5f, target_ms / last_ms));
    const uint64_t next = static_cast<uint64_t>(static_cast<double>(cur_target) * ratio);
    return std::max<uint64_t>(4000000ULL, std::min<uint64_t>(800000000ULL, next));
}

std::string format_cuda_error(int cuda_err, const char* context);

// Probe CUDA 13.x driver compatibility (R580+ / >= 13000), enumerate devices, select the fastest
// discrete SM >= 7.5 GPU, configure carveout (60 -> retry 100 if active_blks < 6 on SM >= 8), and
// compute dynamic launch_blocks = sm_count * active_blocks_per_sm. Zero PII emitted.
BenchGpuInfo probe_and_select_gpu(const std::string& nvml_driver_ver = "");

bool bench_gpu_create(const BenchGpuInfo& info, uint32_t hit_cap, uint32_t slow_cap,
                      BenchGpuCtx& out, std::string& err);
void bench_gpu_destroy(BenchGpuCtx& ctx);

bool bench_gpu_upload_seeds(BenchGpuCtx& ctx, const uint64_t* mask, const uint32_t* vals,
                            const uint64_t* rng, std::string& err);
bool bench_gpu_readback_seeds(BenchGpuCtx& ctx, uint64_t* mask, uint32_t* vals,
                              uint64_t* rng, std::string& err);

// Double-buffered 2-stream async slice API (Async2):
//   submit(slot) launches on s_compute and pipelines SlotHdr D2H on s_copy;
//   collect(slot) syncs SlotHdr + optional hit/slow DMA on s_copy (overlapped with slot^1);
//   drain(ctx) synchronizes both streams (also enforced by upload_seeds, readback_seeds, destroy, run_slice).
bool bench_gpu_submit_slice(BenchGpuCtx& ctx, uint32_t slot, uint64_t target_evals, uint32_t t_cut,
                            uint32_t fast_cutoff, bool copy_hits, std::string& err,
                            bool collect_stats = false, uint32_t quantum = kBenchQuantum);
bool bench_gpu_collect_slice(BenchGpuCtx& ctx, uint32_t slot, BenchSliceResult& out, std::string& err);
bool bench_gpu_drain(BenchGpuCtx& ctx, std::string& err);

bool bench_gpu_run_slice(BenchGpuCtx& ctx, uint64_t target_evals, uint32_t t_cut,
                         uint32_t fast_cutoff, bool copy_hits, BenchSliceResult& out,
                         std::string& err, bool collect_stats = false,
                         uint32_t quantum = kBenchQuantum);

bool bench_gpu_verify_batch(const BenchVerifyCase* cases, BenchVerifyOut* results,
                            uint32_t count, uint32_t fast_cutoff, std::string& err);

} // namespace bmn::bench
