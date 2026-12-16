#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "bench_kernel.hpp"
#include "bench_report.hpp"
#include "bench_stages.hpp"
#include "bench_types.hpp"
#include "nvml_dyn.hpp"
#include "sys_probe.hpp"

namespace {

using namespace bmn::bench;

CombinedSoakResult run_stage4_combined(BenchGpuCtx& ctx, const NvmlDyn& nvml, const SysInfo& sys,
                                       const CpuBenchResult& cpu, uint32_t t_cut,
                                       double raw_mps_ref, double budget_sec, uint64_t target_evals,
                                       uint32_t quantum = kBenchQuantum) {
    CombinedSoakResult r{};
    r.ran = true;
    r.t_cut = t_cut;
    r.quantum = sanitize_quantum(quantum);
    r.cpu_threads = std::max(1u, cpu.rec_threads);
    r.use_smt = cpu.use_smt;
    const auto& pins = cpu.use_smt ? sys.topo.all_p_ids : sys.topo.phys_p_ids;

    std::mutex q_mtx, best_mtx;
    std::condition_variable q_cv;
    std::deque<BenchHit> queue;
    bool prod_done = false;
    std::atomic<uint64_t> a_deals{0ULL}, a_nodes{0ULL}, a_stg2{0ULL}, a_cyc{0ULL}, a_mism{0ULL};
    std::atomic<uint32_t> best_t_atomic{0u};
    bmn::GameState64 best_st{};

    std::vector<std::thread> workers;
    for (uint32_t t = 0u; t < r.cpu_threads; ++t) {
        workers.emplace_back([&, t]() {
            if (t < pins.size()) pin_bench_thread(pins[t]);
            bmn::SpineWorkspace ws;
            ws.reserve_default();
            std::array<BenchHit, 32> batch{};
            uint64_t ld = 0ULL, ln = 0ULL, ls = 0ULL, lc = 0ULL, lm = 0ULL;
            while (true) {
                size_t cnt = 0u;
                {
                    std::unique_lock<std::mutex> lk(q_mtx);
                    q_cv.wait(lk, [&]() { return !queue.empty() || prod_done; });
                    while (cnt < batch.size() && !queue.empty()) {
                        batch[cnt++] = queue.front();
                        queue.pop_front();
                    }
                    if (cnt == 0u && prod_done) break;
                }
                for (size_t i = 0u; i < cnt; ++i) {
                    const auto st = unpack_26(batch[i].mask, batch[i].vals);
                    uint32_t in_t = batch[i].tricks;
                    if ((batch[i].flags & kBenchHitFlagSlow) != 0u) {
                        ++ls;
                        const auto gr = bmn::simulate_game_64(st, kBenchFastCutoff, bmn::T_max);
                        if (gr.status == bmn::GameStatus::INFINITE_CYCLE) { ++lc; continue; }
                        if (gr.status != bmn::GameStatus::FINITE) continue;
                        in_t = gr.tricks;
                    }
                    const auto hr = bmn::harvest_spine_s8(st, in_t, ws);
                    ++ld;
                    ln += hr.nodes_expanded;
                    if (!hr.valid_finite || hr.invariant_mismatches != 0u) {
                        lm += std::max(1u, hr.invariant_mismatches);
                        continue;
                    }
                    const uint32_t bt = hr.best_tricks_res.tricks;
                    if (bt >= best_t_atomic.load(std::memory_order_relaxed)) {
                        std::lock_guard<std::mutex> blk(best_mtx);
                        if (bt > r.best_tricks || (bt == r.best_tricks && hr.best_tricks_res.turns > r.best_turns)) {
                            r.best_tricks = bt;
                            r.best_turns  = hr.best_tricks_res.turns;
                            best_st       = hr.best_tricks_state;
                            best_t_atomic.store(bt, std::memory_order_relaxed);
                        }
                    }
                }
            }
            a_deals += ld; a_nodes += ln; a_stg2 += ls; a_cyc += lc; a_mism += lm;
        });
    }

    const auto t0 = BenchClock::now();
    BenchSliceResult sl{};
    if (!check_thermal_and_ac(nvml, r.nvml, sys.is_desktop, true, r.soft_throttles, r.note)) {
        r.hard_abort = true;
    }
    while (!r.hard_abort && std::chrono::duration<double>(BenchClock::now() - t0).count() < budget_sec) {
        if (!check_thermal_and_ac(nvml, r.nvml, sys.is_desktop, false, r.soft_throttles, r.note) ||
            !bench_gpu_run_slice(ctx, target_evals, t_cut, kBenchFastCutoff, true, sl, r.note, false, r.quantum)) {
            r.hard_abort = true;
            break;
        }
        r.evals_done += sl.evals_done;
        ++r.slices;
        r.max_slice_ms = std::max(r.max_slice_ms, sl.elapsed_ms);
        r.dropped_hits += (sl.raw_slow - sl.copied_slow) + (sl.raw_hits - sl.copied_hits);
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            for (uint32_t i = 0u; i < sl.copied_slow; ++i) {
                if (queue.size() < kHitQueueCap) queue.push_back(sl.slow[i]); else ++r.dropped_hits;
            }
            for (uint32_t i = 0u; i < sl.copied_hits; ++i) {
                if (queue.size() < kHitQueueCap) queue.push_back(sl.hits[i]); else ++r.dropped_hits;
            }
        }
        q_cv.notify_all();
        target_evals = next_safe_slice(target_evals, sl.elapsed_ms);
    }
    r.wall_sec = std::chrono::duration<double>(BenchClock::now() - t0).count();
    {
        std::lock_guard<std::mutex> lk(q_mtx);
        prod_done = true;
    }
    q_cv.notify_all();
    for (auto& th : workers) th.join();

    r.raw_mps      = (r.wall_sec > 0.0) ? ((r.evals_done / 1.0e6) / r.wall_sec) : 0.0;
    r.droop_pct    = (raw_mps_ref > 0.0) ? (100.0 * (r.raw_mps - raw_mps_ref) / raw_mps_ref) : 0.0;
    r.s8_deals     = a_deals;
    r.s8_nodes     = a_nodes;
    r.stg2_checked = a_stg2;
    r.cycles_found = a_cyc;
    r.mismatches   = a_mism;
    if (r.best_tricks > 0u) format_deal_strings(best_st, r.best_p1, r.best_p2);
    return r;
}

// Isolated behind noinline so bitboard intrinsics cannot hoist ahead of main()'s CPUID ISA guard.
__declspec(noinline) int run_all_stages(BenchReportData& data, NvmlDyn& nvml,
                                        double gpu_sec, uint32_t cpu_deals, uint32_t quantum) {
    const uint32_t q = sanitize_quantum(quantum);
    data.quantum = q;
    std::printf("[Stage 0/4] Probing CPU, RAM, power, NVML & CUDA (Q=%u)...\n", q);
    std::fflush(stdout);
    data.gpu = probe_and_select_gpu(data.nvml_info.driver_version);
    if (data.gpu.available) {
        nvml.bind_device(data.gpu.selected.pci_bus_id.c_str());
        data.nvml_info = nvml.info();
    }
    const bool battery_block = (!data.sys.is_desktop && !data.sys.ac_online);
    const bool vram_low      = data.gpu.available && (data.gpu.selected.vram_free_bytes > 0ULL) &&
                               (data.gpu.selected.vram_free_bytes < kMinFreeVramBytes);
    const bool nvml_missing  = data.gpu.available && !data.nvml_info.available;
    const bool can_run_gpu   = data.gpu.available && !battery_block && !vram_low && !nvml_missing;
    if (!data.gpu.available)   data.fatal_note = data.gpu.error_msg;
    else if (battery_block)    data.fatal_note = "Laptop is on battery power; GPU tests skipped. Plug in AC power and re-run.";
    else if (vram_low)         data.fatal_note = "Free VRAM below 512 MiB; close GPU-heavy games/apps and re-run.";
    else if (nvml_missing)     data.fatal_note = "NVML thermal telemetry unavailable; GPU tests skipped for hardware safety.";

    BenchGpuCtx ctx{};
    bool ctx_ready = false;
    uint64_t target_evals = kBenchInitSliceEvals;
    if (can_run_gpu) {
        std::printf("[Stage 1/4] Running GPU bit-exact self-test (Nessler + Casella + 1,000 random)...\n");
        std::fflush(stdout);
        data.self_test = run_stage1_selftest();
        if (data.self_test.passed) {
            std::string err;
            ctx_ready = bench_gpu_create(data.gpu, kBenchDefaultHitCap, kBenchDefaultSlowCap, ctx, err) &&
                        upload_fresh_seeds(ctx, 0x202612130001ULL, err);
            if (!ctx_ready) { data.gpu_soak.note = err; data.combined.note = err; data.fatal_note = err; }
        } else {
            data.gpu_soak.note = "Skipped: Stage 1 self-test failed";
            data.combined.note = data.gpu_soak.note;
        }
    } else {
        data.self_test.note = data.fatal_note;
        data.gpu_soak.note  = data.fatal_note;
        data.combined.note  = data.fatal_note;
    }

    if (ctx_ready) {
        std::printf("[Stage 2/4] Running %.0fs raw GPU Q=%u stream on %s...\n",
                    gpu_sec, q, data.gpu.selected.name.c_str());
        std::fflush(stdout);
        data.gpu_soak = run_stage2_raw(ctx, nvml, data.sys.is_desktop, gpu_sec, target_evals, q);
    }

    std::printf("[Stage 3/4] Running CPU S_8 reverse-spine benchmark (%u deals, T >= 220)...\n", cpu_deals);
    std::fflush(stdout);
    data.cpu_bench = run_stage3_cpu(data.sys.topo, cpu_deals);
    data.proj_raw  = compute_projection(data.sys.is_desktop, data.gpu_soak.raw_mps, data.cpu_bench.rec_deals_s);

    if (ctx_ready && !data.gpu_soak.hard_abort && !bench_stop_flag().load(std::memory_order_relaxed)) {
        std::string err;
        if (upload_fresh_seeds(ctx, 0x202612130002ULL, err)) {
            std::printf("[Stage 4/4] Running %.0fs combined async GPU+CPU soak (T_cut=%u, %uT, Q=%u)...\n",
                        gpu_sec, data.proj_raw.t_cut, data.cpu_bench.rec_threads, q);
            std::fflush(stdout);
            data.combined  = run_stage4_combined(ctx, nvml, data.sys, data.cpu_bench, data.proj_raw.t_cut,
                                                 data.gpu_soak.raw_mps, gpu_sec, target_evals, q);
            data.proj_comb = compute_projection(data.sys.is_desktop, data.combined.raw_mps,
                                                data.cpu_bench.rec_deals_s, data.proj_raw.t_cut);
        } else {
            data.combined.note = err;
        }
    } else if (data.gpu_soak.hard_abort) {
        data.combined.note = "Skipped: Stage 2 aborted (" + data.gpu_soak.note + ")";
    }

    bench_gpu_destroy(ctx);
    return (can_run_gpu && !data.self_test.passed) ? 1 : 0;
}

BOOL WINAPI bench_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        bench_stop_flag().store(true, std::memory_order_relaxed);
        return TRUE;
    }
    return FALSE;
}

} // namespace

int main(int argc, char** argv) {
    SetConsoleCtrlHandler(bench_ctrl_handler, TRUE);
    double gpu_sec = 20.0;
    uint32_t cpu_deals = 10000u;
    uint32_t quantum = kBenchQuantum;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu-sec") == 0)   gpu_sec = std::max(1.0, std::atof(argv[++i]));
        else if (std::strcmp(argv[i], "--cpu-deals") == 0) cpu_deals = std::max(100u, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
        else if (std::strcmp(argv[i], "--quantum") == 0)   quantum = sanitize_quantum(static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
    }

    BenchReportData data{};
    data.quantum = quantum;
    data.sys = probe_system_info();
    NvmlDyn nvml;
    data.nvml_loaded = nvml.init();
    data.nvml_info   = nvml.info();

    int rc = 0;
    if (!data.sys.isa.bitboard_supported()) {
        data.isa_ok = false;
        data.fatal_note = "Unsupported CPU ISA: POPCNT, BMI1, and LZCNT (Haswell / Excavator or newer) are required.";
        std::fprintf(stderr, "[ERROR] %s\n", data.fatal_note.c_str());
        rc = 1;
    } else {
        rc = run_all_stages(data, nvml, gpu_sec, cpu_deals, quantum);
    }

    const std::string report = format_bench_report(data);
    std::printf("\n%s", report.c_str());
    if (!write_bench_report("bmn_bench_report.txt", report)) {
        std::fprintf(stderr, "[ERROR] Failed to write bmn_bench_report.txt\n");
        return 1;
    }
    return rc;
}
