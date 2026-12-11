#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <vector>

#include "sa_hunter_io.hpp"

namespace {

using namespace bmn;
using namespace bmn::sa;

size_t pick_ranked_index(size_t total, uint32_t max_pool, std::mt19937_64& rng) {
    const size_t pool = std::min<size_t>(total, max_pool);
    const size_t r = static_cast<size_t>(rng() % pool);
    return (r * r) / pool;
}

void init_chains(const SaCliCfg& cfg, const std::vector<Deal26>& seeds,
                 std::mt19937_64& rng, std::vector<SaChainState>& chains) {
    chains.resize(kSaChains);
    const float log_ratio = std::log(cfg.t_max / std::max(0.05f, cfg.t_min));
    const uint32_t init_pct = (!cfg.seed_pct_set && cfg.seed_file.empty()) ? 6u : cfg.seed_pct;
    size_t seeded_idx = 0;

    for (uint32_t i = 0u; i < kSaChains; ++i) {
        uint64_t m = 0ULL;
        uint32_t v = 0u;
        if (!seeds.empty() && ((i % 100u) < init_pct)) {
            const size_t sidx = (seeded_idx < seeds.size())
                ? seeded_idx : pick_ranked_index(seeds.size(), cfg.reseed_pool, rng);
            const auto& sd = seeds[sidx];
            m = sd.mask;
            v = sd.vals;
            // Launch first copy of each elite unperturbed; kick remaining copies by 1..4 moves.
            if (seeded_idx >= seeds.size()) {
                kick_deal_26(rng, m, v, pick_kick_count(rng));
            }
            ++seeded_idx;
        } else {
            random_deal_26(rng, m, v);
        }
        const GameResult gr = simulate_game_64(host_unpack_26(m, v), T_fast, T_max);
        const uint32_t tr = (gr.status == GameStatus::FINITE) ? gr.tricks : 0u;
        const uint32_t tn = (gr.status == GameStatus::FINITE) ? gr.turns : 0u;
        const float frac = static_cast<float>(i & 255u) / 255.0f;
        chains[i] = SaChainState{m, m, v, v, tr, tn, tr, tn,
                                 static_cast<uint32_t>(rng()) | 1u,
                                 cfg.t_min * std::exp(frac * log_ratio), 0u, 0u};
    }
}

void reseed_stalled_chains(const SaCliCfg& cfg, const std::vector<Deal26>& archive,
                           std::mt19937_64& rng, std::vector<SaChainState>& chains) {
    for (uint32_t i = 0u; i < kSaChains; ++i) {
        if (chains[i].stale_slices < cfg.stale_limit) continue;
        uint64_t m = 0ULL;
        uint32_t v = 0u;
        if ((rng() % 100ULL) < cfg.seed_pct) {
            const auto& e = archive[pick_ranked_index(archive.size(), cfg.reseed_pool, rng)];
            m = e.mask;
            v = e.vals;
            kick_deal_26(rng, m, v, pick_kick_count(rng));
        } else {
            random_deal_26(rng, m, v);
        }
        const GameResult gr = simulate_game_64(host_unpack_26(m, v), T_fast, T_max);
        const uint32_t nt = (gr.status == GameStatus::FINITE) ? gr.tricks : 0u;
        const uint32_t nn = (gr.status == GameStatus::FINITE) ? gr.turns : 0u;
        chains[i].cur_mask = m;   chains[i].cur_vals = v;
        chains[i].cur_tricks = nt; chains[i].cur_turns = nn;
        chains[i].best_mask = m;  chains[i].best_vals = v;
        chains[i].best_tricks = nt; chains[i].best_turns = nn;
        chains[i].stale_slices = 0u;
    }
}

} // namespace

int main(int argc, char** argv) {
    const SaCliCfg cfg = parse_sa_cli(argc, argv);
    Watchdog wd;
    if (const auto r = wd.initialize(); !r.ok) {
        std::fprintf(stderr, "[FAIL] Watchdog: %s\n", r.reason.c_str());
        return 1;
    }

    std::mt19937_64 rng(cfg.rng_seed);
    std::vector<Deal26> seeds;
    DealKeySet seed_keys;
    if (!cfg.seed_file.empty()) load_seeds_dedup(cfg.seed_file, seeds, seed_keys);
    if (std::filesystem::exists(cfg.out_path)) load_seeds_dedup(cfg.out_path.string(), seeds, seed_keys);

    // Built-in independent Wave 4 fallback seeds (zero Nessler seeding).
    static constexpr const char* kWave4Seeds[][2] = {
        {"-Q-A-K---Q-------QAJ----J-", "-JK--AQ-K--J--------A-K---"},
        {"--Q--Q--A--J-----QA-K-Q-J-", "-A----A--KJKJ---------K---"}
    };
    for (const auto& pair : kWave4Seeds) {
        Deal26 d;
        if (parse_pair_26(pair[0], pair[1], d) && seed_keys.insert(DealKey{d.mask, d.vals}).second) {
            seeds.push_back(d);
        }
    }
    sort_and_trim_archive(seeds);

    std::vector<Deal26> archive;
    DealKeySet seen;
    for (const auto& s : seeds) {
        if (s.tricks >= cfg.export_min && seen.insert(DealKey{s.mask, s.vals}).second) {
            archive.push_back(s);
        }
    }
    sort_and_trim_archive(archive);

    std::printf("[SA] Init: seeds=%zu seed_pct=%u%% reseed_pool=%u init_archive=%zu top_seed=%u/%u min_tricks=%u T=[%.2f,%.2f]\n",
                seeds.size(), cfg.seed_pct, cfg.reseed_pool, archive.size(),
                seeds.empty() ? 0u : seeds[0].tricks, seeds.empty() ? 0u : seeds[0].turns,
                cfg.export_min, cfg.t_min, cfg.t_max);
    std::fflush(stdout);

    std::vector<SaChainState> chains;
    init_chains(cfg, seeds, rng, chains);

    SaChainState* d_ch = nullptr;
    SaPeakHit* d_pk = nullptr;
    uint32_t* d_pc = nullptr;
    const size_t cbytes = kSaChains * sizeof(SaChainState);
    const size_t pbytes = kPeakCap * sizeof(SaPeakHit);
    if (!wd.check_vram_allocation(cbytes + pbytes + 4u).ok ||
        cudaMalloc(&d_ch, cbytes) != cudaSuccess ||
        cudaMalloc(&d_pk, pbytes) != cudaSuccess ||
        cudaMalloc(&d_pc, 4u) != cudaSuccess) {
        std::fprintf(stderr, "[FAIL] CUDA allocation failed\n");
        return 1;
    }
    wd.record_vram_alloc(cbytes + pbytes + 4u);
    cudaMemcpy(d_ch, chains.data(), cbytes, cudaMemcpyHostToDevice);
    std::vector<SaPeakHit> h_pk(kPeakCap);

    const auto t0 = std::chrono::steady_clock::now();
    auto last_save = t0;
    uint32_t steps = 64u, slices = 0u;
    uint64_t total_evals = 0ULL;
    float max_ms = 0.0f;

    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < cfg.budget_sec) {
        if (wd.poll_telemetry(false, true) == ThermalAction::HARD_ABORT) break;
        const uint32_t dyn_min = (archive.size() >= kMaxArchive)
            ? std::max(cfg.export_min, archive.back().tricks + 1u)
            : cfg.export_min;
        const SaSliceCfg scfg{d_ch, d_pk, d_pc, kPeakCap, steps, dyn_min, T_fast, T_max};
        float ms = 0.0f;
        if (!launch_sa_slice(scfg, ms)) return 1;
        max_ms = std::max(max_ms, ms);
        ++slices;
        total_evals += static_cast<uint64_t>(kSaChains) * steps;

        uint32_t cnt = 0u;
        cudaMemcpy(&cnt, d_pc, 4u, cudaMemcpyDeviceToHost);
        cnt = std::min(cnt, kPeakCap);
        bool got_new_best = false;
        if (cnt > 0u) {
            cudaMemcpy(h_pk.data(), d_pk, cnt * sizeof(SaPeakHit), cudaMemcpyDeviceToHost);
            const uint32_t prev_top_t = archive.empty() ? 0u : archive[0].tricks;
            const uint32_t prev_top_n = archive.empty() ? 0u : archive[0].turns;
            for (uint32_t i = 0u; i < cnt; ++i) {
                if (!host_valid_26(h_pk[i].mask, h_pk[i].vals)) continue;
                if (!seen.insert(DealKey{h_pk[i].mask, h_pk[i].vals}).second) continue;
                const GameResult gr = simulate_game_64(host_unpack_26(h_pk[i].mask, h_pk[i].vals), T_fast, T_max);
                if (gr.status == GameStatus::FINITE && gr.tricks >= dyn_min) {
                    archive.push_back(Deal26{h_pk[i].mask, h_pk[i].vals, gr.tricks, gr.turns});
                }
            }
            sort_and_trim_archive(archive);
            if (!archive.empty() && (archive[0].tricks > prev_top_t ||
                (archive[0].tricks == prev_top_t && archive[0].turns > prev_top_n))) {
                got_new_best = true;
            }
        }
        if ((slices % 2u) == 0u && !archive.empty()) {
            cudaMemcpy(chains.data(), d_ch, cbytes, cudaMemcpyDeviceToHost);
            reseed_stalled_chains(cfg, archive, rng, chains);
            cudaMemcpy(d_ch, chains.data(), cbytes, cudaMemcpyHostToDevice);
        }
        const auto now = std::chrono::steady_clock::now();
        if (got_new_best || std::chrono::duration<double>(now - last_save).count() >= 15.0) {
            save_peaks_atomic(cfg.out_path, archive, total_evals, wd);
            last_save = now;
            if (got_new_best) {
                std::printf("[SA] t=%.1fs evals=%.2fM best=%u/%u floor=%u peaks=%zu slice=%.1fms gpu=%uC deal=%s\n",
                            std::chrono::duration<double>(now - t0).count(), total_evals / 1e6,
                            archive[0].tricks, archive[0].turns, archive.back().tricks,
                            archive.size(), ms, wd.telemetry().gpu_temp_c,
                            format_deal_26(archive[0]).c_str());
                std::fflush(stdout);
            }
        }
        const float ratio = (ms <= 1.0f) ? 3.0f : std::clamp(kTargetMs / ms, 0.3f, 2.0f);
        steps = (ms >= limits::kTdrHardBoundMs) ? 16u : std::clamp(static_cast<uint32_t>(steps * ratio), 16u, 1024u);
    }

    save_peaks_atomic(cfg.out_path, archive, total_evals, wd);
    cudaFree(d_ch);
    cudaFree(d_pk);
    cudaFree(d_pc);
    wd.record_vram_free(cbytes + pbytes + 4u);
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[SA] Done: chains=%u slices=%u evals=%llu (%.2fM/s) peaks=%zu best=%u/%u floor=%u maxSlice=%.1fms wall=%.1fs gpu=%uC\n",
                kSaChains, slices, static_cast<unsigned long long>(total_evals),
                wall > 0.0 ? (total_evals / 1e6) / wall : 0.0, archive.size(),
                archive.empty() ? 0u : archive[0].tricks, archive.empty() ? 0u : archive[0].turns,
                archive.empty() ? 0u : archive.back().tricks,
                max_ms, wall, wd.telemetry().gpu_temp_c);
    return 0;
}
