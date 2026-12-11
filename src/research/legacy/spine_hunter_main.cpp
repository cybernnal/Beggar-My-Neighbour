#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "bmn/pcore_affinity.hpp"
#include "bmn/watchdog.hpp"
#include "spine_hunter_io.hpp"
#include "spine_kernel.hpp"
#include "spine_selftest.hpp"
#include "spine_worker.hpp"

int main(int argc, char** argv) {
    using namespace bmn;
    using namespace bmn::spine;

    const SpineCliCfg cfg = parse_spine_cli(argc, argv);
    Watchdog wd;
    const auto init_res = wd.initialize();
    if (!init_res.ok) {
        std::fprintf(stderr, "[SPINE] HARD_ABORT Watchdog init failed: %s\n", init_res.reason.c_str());
        return 2;
    }
    DeviceBuffers buf;
    if (!buf.allocate(wd)) return 2;

    const SpineCkpt ckpt = cfg.self_test ? SpineCkpt{} : load_checkpoint(cfg.ckpt_path);
    const uint64_t run_index = ckpt.loaded ? (ckpt.run_index + 1ULL) : 1ULL;
    const uint64_t active_seed = ckpt.loaded
        ? splitmix64(ckpt.rng_seed ^ (run_index * 0x9E3779B97F4A7C15ULL)) : cfg.rng_seed;
    if (!init_generator_states(buf, active_seed)) {
        std::fprintf(stderr, "[SPINE] HARD_ABORT generator init failed\n");
        buf.free_all(wd);
        return 2;
    }
    if (cfg.self_test) {
        const int rc = run_spine_self_test(buf, active_seed);
        buf.free_all(wd);
        return rc;
    }

    std::vector<PeakDeal> archive;
    DealKeySet archive_keys;
    load_peaks_file(cfg.out_peaks, archive, archive_keys, cfg.max_peaks);
    const PCoreTopology topo = detect_pcore_topology();
    const uint32_t nthreads = clamp_pcore_workers(topo, cfg.threads);
    const int active_blks = spine_active_blocks_per_sm();

    std::printf("[SPINE] Start: GPU=%s SM%d.%d maxrreg=%u activeBlks/SM=%d (%u threads) "
                "P-cores=%u (E-excl=%zu) budget=%us t_cut=%u [%u..%u] min_log=%u seed=%llu\n",
                wd.gpu_info().name.c_str(), wd.gpu_info().sm_major, wd.gpu_info().sm_minor,
                spine_compiled_maxrreg(), active_blks, spine_persistent_threads(),
                nthreads, topo.ecore_ids.size(), cfg.budget_sec, cfg.t_cut,
                cfg.t_cut_min, cfg.t_cut_max, cfg.min_log,
                static_cast<unsigned long long>(active_seed));
    if (ckpt.loaded) {
        std::printf("[SPINE] Resumed ckpt=%s run=%llu prev_raw=%llu prev_s8=%llu prev_best=%u/%u peaks=%zu\n",
                    cfg.ckpt_path.string().c_str(), static_cast<unsigned long long>(run_index),
                    static_cast<unsigned long long>(ckpt.raw_evals),
                    static_cast<unsigned long long>(ckpt.s8_deals),
                    ckpt.best_tricks, ckpt.best_turns, archive.size());
    }
    std::fflush(stdout);

    SpinePool pool(cfg, wd, topo, nthreads, std::move(archive), std::move(archive_keys), ckpt);
    const auto t0 = std::chrono::steady_clock::now();
    auto last_status = t0, last_ckpt = t0;
    uint64_t target_evals = 60000000ULL, sess_raw_evals = 0ULL, slices = 0ULL;
    uint32_t t_cut = cfg.t_cut, low_streak = 0u, peak_gpu_c = 0u;
    float max_slice_ms = 0.0f;
    int exit_code = 0;

    while (true) {
        const auto now = std::chrono::steady_clock::now();
        const double wall = std::chrono::duration<double>(now - t0).count();
        if (cfg.budget_sec > 0u && wall >= static_cast<double>(cfg.budget_sec)) break;

        SpineSliceCfg sc{buf.d_gen_mask, buf.d_gen_rng, buf.d_gen_vals, buf.d_cursor, buf.d_evals_done,
                         buf.d_hits, buf.d_hit_count, buf.d_slow, buf.d_slow_count,
                         target_evals, t_cut, cfg.fast_cutoff, kHitCap, kSlowCap};
        float ms = 0.0f;
        if (!launch_spine_slice(sc, ms)) {
            std::fprintf(stderr, "[SPINE] GPU slice launch/sync error!\n");
            exit_code = 1;
            break;
        }
        ++slices;
        if (ms > max_slice_ms) max_slice_ms = ms;

        unsigned long long slice_evals = 0ULL;
        uint32_t raw_hits = 0u, raw_slow = 0u;
        cudaMemcpy(&slice_evals, buf.d_evals_done, sizeof(slice_evals), cudaMemcpyDeviceToHost);
        cudaMemcpy(&raw_hits, buf.d_hit_count, sizeof(raw_hits), cudaMemcpyDeviceToHost);
        cudaMemcpy(&raw_slow, buf.d_slow_count, sizeof(raw_slow), cudaMemcpyDeviceToHost);
        sess_raw_evals += slice_evals;

        if (raw_hits > kHitCap) std::fprintf(stderr, "[SPINE] WARN hit overflow %u > %u\n", raw_hits, kHitCap);
        if (raw_slow > kSlowCap) std::fprintf(stderr, "[SPINE] WARN slow overflow %u > %u\n", raw_slow, kSlowCap);
        const uint32_t nhits = std::min(raw_hits, kHitCap), nslow = std::min(raw_slow, kSlowCap);
        if (nhits > 0u) cudaMemcpy(buf.h_hits, buf.d_hits, nhits * sizeof(GpuSpineHit), cudaMemcpyDeviceToHost);
        if (nslow > 0u) cudaMemcpy(buf.h_slow, buf.d_slow, nslow * sizeof(GpuSpineHit), cudaMemcpyDeviceToHost);

        const ThermalAction act = wd.poll_telemetry(false, true);
        const uint32_t gpu_c = wd.telemetry().gpu_temp_c;
        if (gpu_c > peak_gpu_c) peak_gpu_c = gpu_c;
        pool.update_gpu_telemetry(ckpt.raw_evals + sess_raw_evals, max_slice_ms, gpu_c);

        uint64_t drop1 = 0ULL, drop2 = 0ULL;
        size_t qsize = pool.enqueue_batch(buf.h_slow, nslow, drop1);
        qsize = pool.enqueue_batch(buf.h_hits, nhits, drop2);

        const double fill = static_cast<double>(qsize) / static_cast<double>(kQueueCap);
        if (fill > 0.50 && t_cut < cfg.t_cut_max) { t_cut = std::min(cfg.t_cut_max, t_cut + 2u); low_streak = 0u; }
        else if (fill < 0.10 && t_cut > cfg.t_cut_min) {
            if (++low_streak >= 3u) { t_cut = std::max(cfg.t_cut_min, t_cut - 2u); low_streak = 0u; }
        } else { low_streak = 0u; }

        if (ms > 1.0f) {
            const float ratio = std::max(0.5f, std::min(1.5f, kTargetMs / ms));
            target_evals = std::max<uint64_t>(4000000ULL,
                std::min<uint64_t>(300000000ULL, static_cast<uint64_t>(static_cast<double>(target_evals) * ratio)));
        }

        if (act == ThermalAction::HARD_ABORT || ((slices & 15ULL) == 0ULL && !wd.check_host_ram_usage().ok)) {
            std::fprintf(stderr, "[SPINE] HARD_ABORT thermal/AC/RAM guard triggered (gpu=%uC note=%s)\n",
                         gpu_c, wd.telemetry().status_note.c_str());
            exit_code = 2;
            break;
        }

        const auto after = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(after - last_status).count() >= static_cast<double>(cfg.status_sec)) {
            const double w = std::max(0.001, std::chrono::duration<double>(after - t0).count());
            const double mps = static_cast<double>(sess_raw_evals) / (w * 1e6);
            const double g_mult = 1.0 + 0.032 * std::max(0.0, 1165.0 - static_cast<double>(t_cut));
            uint32_t btr = 0u, btu = 0u; std::string bp1, bp2;
            pool.snapshot_best(btr, btu, bp1, bp2);
            std::printf("[SPINE] wall=%.1fs raw=%llu (%.2fM/s) eff_est=%.2e t_cut=%u q=%zu "
                        "s8=%llu (%.2fMN/s) stg2=%llu cyc=%llu maxSlice=%.1fms gpu=%uC best=%u/%u P1=%s P2=%s\n",
                        w, static_cast<unsigned long long>(sess_raw_evals), mps,
                        static_cast<double>(sess_raw_evals) * g_mult, t_cut, qsize,
                        static_cast<unsigned long long>(pool.sess_s8_deals()),
                        static_cast<double>(pool.sess_s8_nodes()) / (w * 1e6),
                        static_cast<unsigned long long>(pool.sess_stage2_evals()),
                        static_cast<unsigned long long>(pool.sess_stage2_cycles()),
                        max_slice_ms, gpu_c, btr, btu, bp1.c_str(), bp2.c_str());
            std::fflush(stdout);
            last_status = after;
        }
        if (std::chrono::duration<double>(after - last_ckpt).count() >= static_cast<double>(cfg.ckpt_sec)) {
            pool.save_outputs_atomic(ckpt.raw_evals + sess_raw_evals, run_index, active_seed, t_cut);
            last_ckpt = after;
        }
    }

    pool.stop(exit_code == 0);
    pool.save_outputs_atomic(ckpt.raw_evals + sess_raw_evals, run_index, active_seed, t_cut);
    const double total_wall = std::max(0.001, std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count());
    const double g_mult = 1.0 + 0.032 * std::max(0.0, 1165.0 - static_cast<double>(t_cut));
    uint32_t btr = 0u, btu = 0u; std::string bp1, bp2;
    std::vector<PeakDeal> top5;
    pool.snapshot_best(btr, btu, bp1, bp2, &top5);
    std::printf("[SPINE] Done: wall=%.2fs slices=%llu sess_raw=%llu (%.2fM/s) cum_raw=%llu "
                "eff_est=%.2e t_cut=%u s8_deals=%llu s8_nodes=%llu (%.2fMN/s) hits26=%llu "
                "stg2=%llu cyc=%llu drop=%llu mism=%llu rec_log=%llu maxSlice=%.1fms peakGpu=%uC best=%u/%u\n",
                total_wall, static_cast<unsigned long long>(slices),
                static_cast<unsigned long long>(sess_raw_evals),
                static_cast<double>(sess_raw_evals) / (total_wall * 1e6),
                static_cast<unsigned long long>(ckpt.raw_evals + sess_raw_evals),
                static_cast<double>(sess_raw_evals) * g_mult, t_cut,
                static_cast<unsigned long long>(pool.sess_s8_deals()),
                static_cast<unsigned long long>(pool.sess_s8_nodes()),
                static_cast<double>(pool.sess_s8_nodes()) / (total_wall * 1e6),
                static_cast<unsigned long long>(pool.sess_s8_hits26()),
                static_cast<unsigned long long>(pool.sess_stage2_evals()),
                static_cast<unsigned long long>(pool.sess_stage2_cycles()),
                static_cast<unsigned long long>(pool.dropped_hits()),
                static_cast<unsigned long long>(pool.mismatches()),
                static_cast<unsigned long long>(pool.records_logged()),
                max_slice_ms, peak_gpu_c, btr, btu);
    for (size_t i = 0u; i < top5.size(); ++i) {
        std::string p1, p2;
        format_pair_26(top5[i].mask, top5[i].vals, p1, p2);
        std::printf("[SPINE TOP#%zu] %u/%u P1=%s P2=%s\n", i + 1u, top5[i].tricks, top5[i].turns, p1.c_str(), p2.c_str());
    }
    std::fflush(stdout);
    buf.free_all(wd);
    return exit_code;
}
