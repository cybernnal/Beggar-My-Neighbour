#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "sa_hunter_io.hpp"

namespace bmn::nbhd {
inline constexpr uint32_t kMaxSwaps = 672u;
struct NbhdHit { uint64_t mask; uint32_t vals, tricks, turns, pad; };
struct NbhdLaunchCfg {
    uint64_t        base_mask;
    uint32_t        base_vals, num_swaps;
    const uint32_t* d_pairs;
    uint32_t        pair_count, min_tricks, hit_cap, fast_cutoff, max_tricks;
    unsigned int*   d_cursor;
    NbhdHit*        d_hits;
    uint32_t*       d_hit_count;
};
bool upload_swaps(const uint16_t* swaps, uint32_t count);
bool launch_nbhd_d2(const NbhdLaunchCfg& cfg, float& elapsed_ms);
bool launch_nbhd_d3(const NbhdLaunchCfg& cfg, float& elapsed_ms);
} // namespace bmn::nbhd

namespace {

using namespace bmn;
using namespace bmn::sa;
using namespace bmn::nbhd;

constexpr uint32_t kHitCap       = 262144u;
constexpr float    kTargetSliceMs = 420.0f; // Inside 250-750 ms WDDM TDR window

struct NbhdCli {
    std::string           mode       = "d2";
    std::string           seed_file  = "logs/boosted_elite_w8.txt";
    std::filesystem::path out_path   = "logs/nbhd_d2.txt";
    uint32_t              skip_elites = 0u;
    uint32_t              max_elites = 0u; // 0 = all loaded
    uint32_t              min_tricks = 650u;
    uint32_t              max_peaks  = 8192u;
    uint32_t              budget_sec = 180u;
};

NbhdCli parse_cli(int argc, char** argv) {
    NbhdCli c;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nu = [&]() { return (i + 1 < argc) ? static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)) : 0u; };
        if (a == "--mode" && i + 1 < argc) c.mode = argv[++i];
        else if (a == "--seed-file" && i + 1 < argc) c.seed_file = argv[++i];
        else if (a == "--out" && i + 1 < argc) c.out_path = argv[++i];
        else if (a == "--skip-elites") c.skip_elites = nu();
        else if (a == "--max-elites") c.max_elites = nu();
        else if (a == "--min-tricks") c.min_tricks = nu();
        else if (a == "--max-peaks") c.max_peaks = std::max(1u, nu());
        else if (a == "--budget-sec") c.budget_sec = nu();
    }
    return c;
}

void build_distinct_swaps(const Deal26& d, std::vector<uint16_t>& swaps) {
    uint8_t deck[52] = {};
    uint32_t v = d.vals;
    for (uint32_t i = 0u; i < 52u; ++i) {
        if (((d.mask >> i) & 1ULL) != 0ULL) {
            deck[i] = static_cast<uint8_t>((v & 3u) + 1u);
            v >>= 2u;
        }
    }
    swaps.clear();
    swaps.reserve(kMaxSwaps);
    for (uint32_t i = 0u; i < 52u; ++i) {
        for (uint32_t j = i + 1u; j < 52u; ++j) {
            if (deck[i] != deck[j]) {
                swaps.push_back(static_cast<uint16_t>(i | (j << 8u)));
            }
        }
    }
}

void build_pair_table(uint32_t m, bool is_d3, std::vector<uint32_t>& pairs, std::vector<uint64_t>& pref_evals) {
    pairs.clear();
    pref_evals.clear();
    pref_evals.push_back(0ULL);
    const uint32_t b_end = is_d3 ? (m > 0u ? m - 1u : 0u) : m;
    for (uint32_t a = 0u; a < b_end; ++a) {
        for (uint32_t b = a + 1u; b < b_end; ++b) {
            pairs.push_back(a | (b << 16u));
            const uint64_t w = is_d3 ? static_cast<uint64_t>(m - 1u - b) : 1ULL;
            pref_evals.push_back(pref_evals.back() + w);
        }
    }
}

size_t find_slice_end(const std::vector<uint64_t>& pref, size_t start, uint64_t target_evals) {
    const uint64_t goal = pref[start] + target_evals;
    const auto it = std::lower_bound(pref.begin() + static_cast<ptrdiff_t>(start + 1u), pref.end(), goal);
    const size_t end = (it == pref.end()) ? (pref.size() - 1u) : static_cast<size_t>(it - pref.begin());
    return std::max(start + 1u, end);
}

void write_nbhd_results(const std::filesystem::path& path, const std::string& mode,
                        uint64_t evals, const std::vector<Deal26>& hits, Watchdog& wd) {
    std::ostringstream oss;
    oss << "# BMN Exact Neighborhood Scan (" << mode << ", evals=" << evals
        << ", count=" << hits.size() << ")\n";
    for (const auto& d : hits) {
        oss << format_deal_26(d) << ' ' << d.tricks << ' ' << d.turns << '\n';
    }
    const std::string text = oss.str();
    atomic_write_file(path, text.data(), text.size(), &wd);
}

} // namespace

int main(int argc, char** argv) {
    const NbhdCli cfg = parse_cli(argc, argv);
    const bool is_d3 = (cfg.mode == "d3");
    if (!is_d3 && cfg.mode != "d2") {
        std::fprintf(stderr, "[FAIL] --mode must be d2 or d3\n");
        return 1;
    }
    Watchdog wd;
    if (const auto r = wd.initialize(); !r.ok) {
        std::fprintf(stderr, "[FAIL] Watchdog: %s\n", r.reason.c_str());
        return 1;
    }
    std::vector<Deal26> elites;
    DealKeySet elite_keys;
    load_seeds_dedup(cfg.seed_file, elites, elite_keys);
    std::sort(elites.begin(), elites.end(), [](const Deal26& a, const Deal26& b) {
        return a.tricks != b.tricks ? a.tricks > b.tricks : a.turns > b.turns;
    });
    if (elites.empty() || cfg.skip_elites >= elites.size()) {
        std::fprintf(stderr, "[FAIL] No elites loaded from %s\n", cfg.seed_file.c_str());
        return 1;
    }
    const size_t start_e = cfg.skip_elites;
    const size_t end_e = (cfg.max_elites == 0u)
        ? elites.size() : std::min(elites.size(), start_e + cfg.max_elites);

    std::vector<uint32_t> pairs;
    std::vector<uint64_t> pref;
    build_pair_table(kMaxSwaps, is_d3, pairs, pref);

    uint32_t* d_pairs = nullptr;
    unsigned int* d_cursor = nullptr;
    NbhdHit* d_hits = nullptr;
    uint32_t* d_hcnt = nullptr;
    const size_t pbytes = pairs.size() * sizeof(uint32_t);
    const size_t hbytes = kHitCap * sizeof(NbhdHit);
    const size_t total_vram = pbytes + hbytes + 8u;
    if (!wd.check_vram_allocation(total_vram).ok ||
        cudaMalloc(&d_pairs, pbytes) != cudaSuccess ||
        cudaMalloc(&d_cursor, sizeof(unsigned int)) != cudaSuccess ||
        cudaMalloc(&d_hits, hbytes) != cudaSuccess ||
        cudaMalloc(&d_hcnt, sizeof(uint32_t)) != cudaSuccess) {
        std::fprintf(stderr, "[FAIL] CUDA allocation failed (%zu bytes)\n", total_vram);
        return 1;
    }
    wd.record_vram_alloc(total_vram);
    cudaMemcpy(d_pairs, pairs.data(), pbytes, cudaMemcpyHostToDevice);

    std::vector<NbhdHit> h_hits(kHitCap);
    std::vector<uint16_t> swaps;
    std::vector<Deal26> results;
    DealKeySet seen = elite_keys;

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t target_evals = is_d3 ? 12000000ULL : pref.back();
    uint64_t total_evals = 0ULL, raw_hits = 0ULL;
    uint32_t slices = 0u, peak_temp = wd.telemetry().gpu_temp_c, best_t = 0u, best_n = 0u;
    float max_ms = 0.0f;
    size_t done_elites = 0u;
    bool aborted = false;

    for (size_t ei = start_e; ei < end_e && !aborted; ++ei) {
        if (cfg.budget_sec > 0u &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= cfg.budget_sec) {
            break;
        }
        const Deal26& base = elites[ei];
        build_distinct_swaps(base, swaps);
        if (swaps.size() != kMaxSwaps || !upload_swaps(swaps.data(), static_cast<uint32_t>(swaps.size()))) {
            std::fprintf(stderr, "[FAIL] Unexpected swap count %zu at elite %zu\n", swaps.size(), ei);
            aborted = true;
            break;
        }
        size_t pos = 0u;
        bool elite_done = true;
        while (pos < pairs.size()) {
            if (cfg.budget_sec > 0u &&
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= cfg.budget_sec) {
                elite_done = false; aborted = true; break;
            }
            if (wd.poll_telemetry(false, true) == ThermalAction::HARD_ABORT) {
                elite_done = false; aborted = true; break;
            }
            peak_temp = std::max(peak_temp, wd.telemetry().gpu_temp_c);
            const size_t end = find_slice_end(pref, pos, target_evals);
            const uint32_t pcnt = static_cast<uint32_t>(end - pos);
            const NbhdLaunchCfg lcfg{base.mask, base.vals, static_cast<uint32_t>(swaps.size()),
                                     d_pairs + pos, pcnt, cfg.min_tricks, kHitCap, T_fast, T_max,
                                     d_cursor, d_hits, d_hcnt};
            float ms = 0.0f;
            const bool ok = is_d3 ? launch_nbhd_d3(lcfg, ms) : launch_nbhd_d2(lcfg, ms);
            if (!ok) { std::fprintf(stderr, "[FAIL] Kernel failed at elite %zu\n", ei); elite_done = false; aborted = true; break; }
            const uint64_t slice_evals = pref[end] - pref[pos];
            total_evals += slice_evals;
            max_ms = std::max(max_ms, ms);
            ++slices;

            uint32_t cnt = 0u;
            cudaMemcpy(&cnt, d_hcnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
            raw_hits += cnt;
            const uint32_t take = std::min(cnt, kHitCap);
            if (take > 0u) {
                cudaMemcpy(h_hits.data(), d_hits, take * sizeof(NbhdHit), cudaMemcpyDeviceToHost);
                for (uint32_t i = 0u; i < take; ++i) {
                    if (!host_valid_26(h_hits[i].mask, h_hits[i].vals)) continue;
                    if (!seen.insert(DealKey{h_hits[i].mask, h_hits[i].vals}).second) continue;
                    const GameResult gr = simulate_game_64(host_unpack_26(h_hits[i].mask, h_hits[i].vals), T_fast, T_max);
                    if (gr.status == GameStatus::FINITE && gr.tricks >= cfg.min_tricks) {
                        results.push_back(Deal26{h_hits[i].mask, h_hits[i].vals, gr.tricks, gr.turns});
                        if (gr.tricks > best_t || (gr.tricks == best_t && gr.turns > best_n)) {
                            best_t = gr.tricks; best_n = gr.turns;
                            std::printf("[NBHD:%s] elite#%zu (%u/%u) -> hit=%u/%u evals=%.2fM slice=%.1fms deal=%s\n",
                                        cfg.mode.c_str(), ei, base.tricks, base.turns, best_t, best_n,
                                        total_evals / 1e6, ms, format_deal_26(results.back()).c_str());
                            std::fflush(stdout);
                        }
                    }
                }
            }
            pos = end;
            if (is_d3) {
                const float ratio = (ms <= 1.0f) ? 3.0f : std::clamp(kTargetSliceMs / ms, 0.25f, 2.5f);
                target_evals = (ms >= limits::kTdrHardBoundMs)
                    ? 4000000ULL
                    : std::clamp(static_cast<uint64_t>(static_cast<double>(slice_evals) * ratio),
                                 4000000ULL, 60000000ULL);
            }
        }
        if (elite_done) ++done_elites;
    }

    std::sort(results.begin(), results.end(), [](const Deal26& a, const Deal26& b) {
        return a.tricks != b.tricks ? a.tricks > b.tricks : a.turns > b.turns;
    });
    if (results.size() > cfg.max_peaks) results.resize(cfg.max_peaks);
    write_nbhd_results(cfg.out_path, cfg.mode, total_evals, results, wd);

    cudaFree(d_pairs); cudaFree(d_cursor); cudaFree(d_hits); cudaFree(d_hcnt);
    wd.record_vram_free(total_vram);
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[NBHD] Done: mode=%s elites=%zu/%zu slices=%u evals=%llu (%.2fM/s) rawHits=%llu uniqueHits=%zu best=%u/%u maxSlice=%.1fms wall=%.2fs peakGpu=%uC\n",
                cfg.mode.c_str(), done_elites, end_e - start_e, slices,
                static_cast<unsigned long long>(total_evals),
                wall > 0.0 ? (total_evals / 1e6) / wall : 0.0,
                static_cast<unsigned long long>(raw_hits), results.size(),
                best_t, best_n, max_ms, wall, peak_temp);
    return 0;
}
