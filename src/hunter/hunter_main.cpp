#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "bench_kernel.hpp"
#include "bench_report.hpp"
#include "bench_stages.hpp"
#include "bench_types.hpp"
#include "hunter_config.hpp"
#include "hunter_engine.hpp"
#include "hunter_io.hpp"
#include "nvml_dyn.hpp"
#include "sys_probe.hpp"

namespace {

using namespace bmn::hunter;

struct CliOverrides {
    bool        set_quiet   = false;
    bool        recalibrate = false;
    bool        bench_only  = false;
    bool        has_hours   = false;
    double      hours       = 0.0;
    double      max_sec     = 0.0;
    bool        has_wid     = false;
    std::string worker_id;
    bool        has_t_cut   = false;
    uint32_t    t_cut       = 0u;
    bool        has_threads = false;
    uint32_t    threads     = 0u;
    bool        has_quantum = false;
    uint32_t    quantum     = bmn::bench::kBenchQuantum;
};

std::atomic<bool> g_shutdown_done{false};

BOOL WINAPI hunter_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT ||
        ctrl_type == CTRL_CLOSE_EVENT || ctrl_type == CTRL_SHUTDOWN_EVENT) {
        bmn::bench::bench_stop_flag().store(true, std::memory_order_relaxed);
        if (ctrl_type == CTRL_CLOSE_EVENT || ctrl_type == CTRL_SHUTDOWN_EVENT) {
            for (int i = 0; i < 200 && !g_shutdown_done.load(std::memory_order_acquire); ++i) Sleep(20);
        }
        return TRUE;
    }
    return FALSE;
}

void parse_cli(int argc, char** argv, CliOverrides& o) {
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "--quiet") == 0)            o.set_quiet   = true;
        else if (std::strcmp(a, "--recalibrate") == 0) o.recalibrate = true;
        else if (std::strcmp(a, "--bench-only") == 0)  o.bench_only  = true;
        else if (std::strcmp(a, "--hours") == 0 && i + 1 < argc) {
            o.has_hours = true; o.hours = std::max(0.0, std::atof(argv[++i]));
        } else if (std::strcmp(a, "--max-sec") == 0 && i + 1 < argc) {
            o.max_sec = std::max(1.0, std::atof(argv[++i]));
        } else if (std::strcmp(a, "--worker-id") == 0 && i + 1 < argc) {
            o.has_wid = true; o.worker_id = sanitize_worker_id(argv[++i]);
        } else if (std::strcmp(a, "--t-cut") == 0 && i + 1 < argc) {
            o.has_t_cut = true;
            o.t_cut = std::max(220u, std::min(340u, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10))));
        } else if (std::strcmp(a, "--threads") == 0 && i + 1 < argc) {
            o.has_threads = true;
            o.threads = std::max(1u, std::min(32u, static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10))));
        } else if (std::strcmp(a, "--quantum") == 0 && i + 1 < argc) {
            o.has_quantum = true;
            o.quantum = bmn::bench::sanitize_quantum(static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10)));
        }
    }
}

bool run_auto_calibration(const bmn::bench::SysInfo& sys, const bmn::bench::BenchGpuInfo& gpu,
                          const bmn::bench::NvmlDyn& nvml, bmn::bench::BenchGpuCtx& ctx,
                          HunterConfig& cfg, const HunterConfig& file_cfg, std::string& err) {
    std::printf("[Calibration] First-run quick calibration (~20s, one-time)...\n");
    std::fflush(stdout);
    const uint32_t q = bmn::bench::sanitize_quantum(cfg.quantum);
    bmn::bench::BenchReportData rep{};
    rep.quantum = q; rep.gpu_soak.quantum = q;
    rep.sys = sys; rep.nvml_loaded = nvml.is_loaded(); rep.nvml_info = nvml.info(); rep.gpu = gpu;

    std::printf("[Calib 1/3] Bit-exact self-test (Nessler + Casella + 1,000 random)...\n");
    std::fflush(stdout);
    rep.self_test = bmn::bench::run_stage1_selftest();
    if (!rep.self_test.passed) {
        err = rep.self_test.note.empty() ? "Stage 1 bit-exact self-test failed" : rep.self_test.note;
        bmn::bench::write_bench_report(kBenchReportPath, bmn::bench::format_bench_report(rep));
        return false;
    }

    if (!bmn::bench::upload_fresh_seeds(ctx, generate_session_salt(), err)) return false;
    std::printf("[Calib 2/3] 10s raw GPU Q=%u stream on %s%s...\n",
                q, gpu.selected.name.c_str(), cfg.quiet_mode ? " [QUIET]" : "");
    std::fflush(stdout);
    rep.gpu_soak.ran = true;
    uint32_t cal_temp = 0u;
    double cal_pwr = 0.0;
    uint64_t target_evals = bmn::bench::kBenchInitSliceEvals;
    bmn::bench::BenchSliceResult sl{};
    if (!check_hunter_guards(nvml, rep.gpu_soak.nvml, sys.is_desktop, true, cfg,
                             rep.gpu_soak.soft_throttles, cal_temp, cal_pwr, rep.gpu_soak.note) ||
        !bmn::bench::bench_gpu_run_slice(ctx, target_evals, 99999u, bmn::bench::kBenchFastCutoff, false, sl, rep.gpu_soak.note, false, q)) {
        rep.gpu_soak.hard_abort = true;
    } else {
        target_evals = bmn::bench::next_safe_slice(target_evals, sl.elapsed_ms);
        const auto t0 = bmn::bench::BenchClock::now();
        while (std::chrono::duration<double>(bmn::bench::BenchClock::now() - t0).count() < 10.0) {
            if (!check_hunter_guards(nvml, rep.gpu_soak.nvml, sys.is_desktop, false, cfg,
                                     rep.gpu_soak.soft_throttles, cal_temp, cal_pwr, rep.gpu_soak.note) ||
                !bmn::bench::bench_gpu_run_slice(ctx, target_evals, 99999u, bmn::bench::kBenchFastCutoff, false, sl, rep.gpu_soak.note, false, q)) {
                rep.gpu_soak.hard_abort = true;
                break;
            }
            rep.gpu_soak.evals_done += sl.evals_done;
            ++rep.gpu_soak.slices;
            rep.gpu_soak.max_slice_ms = std::max(rep.gpu_soak.max_slice_ms, sl.elapsed_ms);
            target_evals = bmn::bench::next_safe_slice(target_evals, sl.elapsed_ms);
        }
        rep.gpu_soak.wall_sec = std::chrono::duration<double>(bmn::bench::BenchClock::now() - t0).count();
        rep.gpu_soak.raw_mps  = (rep.gpu_soak.wall_sec > 0.0) ? ((rep.gpu_soak.evals_done / 1.0e6) / rep.gpu_soak.wall_sec) : 0.0;
    }
    if (rep.gpu_soak.hard_abort || rep.gpu_soak.raw_mps <= 0.0) {
        err = rep.gpu_soak.note.empty() ? "Calibration GPU soak aborted" : rep.gpu_soak.note;
        bmn::bench::write_bench_report(kBenchReportPath, bmn::bench::format_bench_report(rep));
        return false;
    }

    std::printf("[Calib 3/3] CPU S_8 benchmark (5,000 T>=220 deals)...\n");
    std::fflush(stdout);
    auto topo_cal = sys.topo;
    // On homogeneous CPUs, compare phys_P vs all_P - 2 (leaving >= 2 logical threads for CUDA + OS).
    // On Intel Hybrid CPUs, use phys_P so E-cores handle OS + CUDA host sync cleanly.
    if (topo_cal.is_hybrid) {
        topo_cal.all_p_count = topo_cal.phys_p_count;
        topo_cal.all_p_ids   = topo_cal.phys_p_ids;
    } else if (topo_cal.all_p_count > topo_cal.phys_p_count + 2u) {
        topo_cal.all_p_count -= 2u;
        if (topo_cal.all_p_ids.size() > topo_cal.all_p_count) topo_cal.all_p_ids.resize(topo_cal.all_p_count);
    }
    rep.cpu_bench = bmn::bench::run_stage3_cpu(topo_cal, 5000u);
    if (bmn::bench::bench_stop_flag().load(std::memory_order_relaxed)) {
        err = "Stopped cleanly by user";
        return false;
    }

    const double u = sys.is_desktop ? 0.50 : 0.35;
    const double rate_260 = (rep.gpu_soak.raw_mps * 1.0e6) * 1.4546e-4;
    const double ratio = std::max(1.0e-9, rate_260 / (u * std::max(1.0, rep.cpu_bench.rec_deals_s)));
    const int t_even = static_cast<int>(std::llround((260.0 + std::log(ratio) / 0.034735) / 2.0)) * 2;
    cfg.t_cut      = static_cast<uint32_t>(std::max(240, std::min(320, t_even)));
    cfg.threads    = rep.cpu_bench.rec_threads;
    cfg.use_smt    = rep.cpu_bench.use_smt;
    cfg.calibrated = true;

    HunterConfig save_cfg = file_cfg; // Preserve file's max_hours, quiet_mode, and custom lower temp caps
    save_cfg.worker_id    = cfg.worker_id;
    save_cfg.calibrated   = true;
    save_cfg.t_cut        = cfg.t_cut;
    save_cfg.threads      = cfg.threads;
    save_cfg.use_smt      = cfg.use_smt;
    const auto base_lim   = bmn::bench::compute_thermal_limits(nvml.info(), sys.is_desktop);
    save_cfg.soft_temp_c  = std::min(save_cfg.soft_temp_c, base_lim.soft_c);
    save_cfg.hard_temp_c  = std::min(save_cfg.hard_temp_c, base_lim.hard_c);
    save_hunter_config("hunter_config.txt", save_cfg);

    rep.proj_raw = bmn::bench::compute_projection(sys.is_desktop, rep.gpu_soak.raw_mps, rep.cpu_bench.rec_deals_s, cfg.t_cut);
    rep.proj_raw.cpu_util_target = u;
    bmn::bench::write_bench_report(kBenchReportPath, bmn::bench::format_bench_report(rep));
    std::printf("[Calibration] Done! Saved hunter_config.txt & %s (t_cut=%u, threads=%u, smt=%d, raw=%.1f M/s, eff=%.2fe15/day)\n",
                kBenchReportPath, cfg.t_cut, cfg.threads, cfg.use_smt ? 1 : 0, rep.gpu_soak.raw_mps, rep.proj_raw.eff_per_day / 1.0e15);
    std::fflush(stdout);
    return true;
}

// Isolated behind noinline so bitboard intrinsics cannot hoist ahead of main()'s CPUID ISA guard.
__declspec(noinline) int run_hunter_app(const bmn::bench::SysInfo& sys, bmn::bench::NvmlDyn& nvml,
                                        HunterConfig& cfg, const HunterConfig& file_cfg, const CliOverrides& cli) {
    if (!sys.is_desktop && !sys.ac_online) {
        std::fprintf(stderr, "[SAFETY STOP] Laptop is on battery power. Plug in AC power and re-run.\n");
        return 2;
    }
    const auto gpu = bmn::bench::probe_and_select_gpu(nvml.info().driver_version);
    if (!gpu.available) {
        std::fprintf(stderr, "[ERROR] %s\n", gpu.error_msg.c_str());
        return 1;
    }
    nvml.bind_device(gpu.selected.pci_bus_id.c_str());
    if (!nvml.info().available) {
        std::fprintf(stderr, "[SAFETY STOP] NVML thermal sensor unavailable; cannot safely monitor GPU.\n");
        return 2;
    }
    if (gpu.selected.vram_free_bytes < bmn::bench::kMinFreeVramBytes) {
        std::fprintf(stderr, "[SAFETY STOP] Free VRAM is %.0f MiB (< 512 MiB required); close GPU apps and re-run.\n",
                     gpu.selected.vram_free_bytes / (1024.0 * 1024.0));
        return 2;
    }

    bmn::bench::BenchGpuCtx ctx{};
    std::string err;
    if (!bmn::bench::bench_gpu_create(gpu, bmn::bench::kBenchDefaultHitCap,
                                      bmn::bench::kBenchDefaultSlowCap, ctx, err)) {
        std::fprintf(stderr, "[ERROR] %s\n", err.c_str());
        return 1;
    }

    int rc = 0;
    if (!cfg.calibrated || cli.recalibrate || cli.bench_only) {
        if (!run_auto_calibration(sys, gpu, nvml, ctx, cfg, file_cfg, err)) {
            std::fprintf(stderr, "[ERROR] Calibration failed: %s\n", err.c_str());
            bmn::bench::bench_gpu_destroy(ctx);
            return 1;
        }
        if (cli.has_t_cut)   cfg.t_cut   = cli.t_cut;
        if (cli.has_threads) cfg.threads = cli.threads;
        if (cli.has_quantum) cfg.quantum = cli.quantum;
        if (cli.set_quiet)   cfg.quiet_mode = true;
    }
    if (!cli.bench_only) rc = run_hunter_loop(sys, gpu, nvml, ctx, cfg, cli.max_sec);

    bmn::bench::bench_gpu_destroy(ctx);
    return rc;
}

} // namespace

int main(int argc, char** argv) {
    SetConsoleCtrlHandler(hunter_ctrl_handler, TRUE);
    CliOverrides cli{};
    parse_cli(argc, argv, cli);

    const auto sys = bmn::bench::probe_system_info();
    bmn::bench::NvmlDyn nvml;
    nvml.init();

    if (!sys.isa.bitboard_supported()) {
        std::fprintf(stderr, "[ERROR] Unsupported CPU ISA: POPCNT, BMI1, and LZCNT are required.\n");
        g_shutdown_done.store(true, std::memory_order_release);
        return 1;
    }

    HunterConfig file_cfg{};
    file_cfg.hard_temp_c = sys.is_desktop ? 84u : 83u;
    load_hunter_config("hunter_config.txt", file_cfg);
    if (!cli.has_wid && is_auto_worker_id(file_cfg.worker_id)) {
        HunterCheckpoint prev_ck{};
        if (load_hunter_ckpt("hunter_ckpt.txt", prev_ck) && !is_auto_worker_id(prev_ck.worker_id)) {
            file_cfg.worker_id = prev_ck.worker_id;
        } else {
            file_cfg.worker_id = generate_random_worker_id();
        }
        save_hunter_config("hunter_config.txt", file_cfg);
    }
    HunterConfig cfg = file_cfg;
    if (cli.has_wid)     cfg.worker_id  = is_auto_worker_id(cli.worker_id) ? generate_random_worker_id() : cli.worker_id;
    if (cli.set_quiet)   cfg.quiet_mode = true;
    if (cli.has_hours)   cfg.max_hours  = cli.hours;
    if (cli.has_t_cut)   cfg.t_cut      = cli.t_cut;
    if (cli.has_threads) cfg.threads    = cli.threads;
    if (cli.has_quantum) cfg.quantum    = cli.quantum;
    if (cfg.quiet_mode) {
        cfg.soft_temp_c = std::min(cfg.soft_temp_c, 72u);
        cfg.hard_temp_c = std::min(cfg.hard_temp_c, 78u);
    }

    std::printf("======================================================================\n"
                "  Beggar-My-Neighbour (BMN) Offline Record Hunter (Worker %s | Q=%u)\n"
                "  Zero-PII | 0-Risk Thermal/AC/TDR Guards | Disjoint Hardware Seeding\n"
                "======================================================================\n",
                cfg.worker_id.c_str(), bmn::bench::sanitize_quantum(cfg.quantum));
    std::fflush(stdout);
    const int rc = run_hunter_app(sys, nvml, cfg, file_cfg, cli);
    g_shutdown_done.store(true, std::memory_order_release);
    return rc;
}
