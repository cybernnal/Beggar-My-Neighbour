#pragma once

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "bench_types.hpp"

namespace bmn::bench {

inline void appendf(std::string& out, const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n > 0) out.append(buf, static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(buf) - 1u))));
}

inline void append_nvml_line(std::string& out, const NvmlAccumulator& a, uint32_t soft,
                             bool abort_f, const std::string& note) {
    if (a.count == 0u) {
        appendf(out, "  Telemetry   : NVML unavailable (soft_throttle=%u, hard_abort=%s)\n",
                soft, abort_f ? "YES" : "NO");
    } else {
        char fan_buf[24];
        if (a.has_fan) std::snprintf(fan_buf, sizeof(fan_buf), "%u%%", a.fan_max_pct);
        else           std::snprintf(fan_buf, sizeof(fan_buf), "N/A");
        appendf(out, "  Telemetry   : temp=%.1fC avg / %uC peak | power=%.1fW avg / %.1fW peak | "
                     "clk=%.0f MHz GFX / %.0f MHz SM | fan_max=%s\n",
                a.avg_temp_c(), a.temp_peak, a.avg_power_w(), a.power_peak_mw / 1000.0,
                a.avg_gfx_mhz(), a.avg_sm_mhz(), fan_buf);
        appendf(out, "  Throttling  : %s (mask=0x%llX) | soft_throttle=%u | hard_abort=%s\n",
                format_throttle_reasons(a.throttle_or).c_str(),
                static_cast<unsigned long long>(a.throttle_or), soft, abort_f ? "YES" : "NO");
    }
    if (abort_f && !note.empty()) appendf(out, "  Abort Reason: %s\n", note.c_str());
}

// Strictly zero-PII report (no username, hostname, file paths, PCI bus ID, GPU UUID, or serials).
inline std::string format_bench_report(const BenchReportData& d) {
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const auto& s = d.sys;
    const auto& proj = d.proj_comb.valid ? d.proj_comb : d.proj_raw;
    const char* gpu_label = d.gpu.available ? d.gpu.selected.name.c_str()
                                            : (!d.nvml_info.gpu_name.empty() ? d.nvml_info.gpu_name.c_str() : "None");
    const char* drv_label = !d.nvml_info.driver_version.empty() ? d.nvml_info.driver_version.c_str() : "N/A";
    const double occ_pct  = (d.gpu.max_warps_per_sm > 0)
                                ? (100.0 * static_cast<double>(d.gpu.active_blocks_per_sm * 8) / d.gpu.max_warps_per_sm)
                                : 0.0;

    std::string out;
    out.reserve(4096u);
    out += "======================================================================\n";
    out += "  BMN Record Hunter - Friend Benchmark Report (Wave 13, Zero-PII)\n";
    out += "======================================================================\n";
    out += "DISCORD SUMMARY:\n```text\n";
    appendf(out, "GPU: %s (%s, drv %s, CUDA %s) | CPU: %s (%uP/%uT%s)\n",
            gpu_label, s.is_desktop ? "Desktop" : "Laptop", drv_label,
            format_cuda_ver(d.gpu.driver_version).c_str(), s.cpu_brand.c_str(),
            s.topo.phys_p_count, s.topo.all_p_count, s.topo.is_hybrid ? " +E" : "");
    const uint32_t q_active = d.gpu_soak.ran ? d.gpu_soak.quantum : d.quantum;
    appendf(out, "Raw: %.2f M/s (Q%u, occ %.0f%%, %uC peak, %.1fW) | CPU S8: %.1fk/s (%s %uT) | "
                 "Comb @T%u: %.2f M/s (droop %+.1f%%, drop %llu, mism %llu)\n",
            d.gpu_soak.raw_mps, q_active, occ_pct, d.gpu_soak.nvml.temp_peak, d.gpu_soak.nvml.avg_power_w(),
            d.cpu_bench.rec_deals_s / 1000.0, d.cpu_bench.use_smt ? "SMT" : "phys", d.cpu_bench.rec_threads,
            d.combined.ran ? d.combined.t_cut : proj.t_cut, d.combined.raw_mps, d.combined.droop_pct,
            static_cast<unsigned long long>(d.combined.dropped_hits),
            static_cast<unsigned long long>(d.combined.mismatches));
    if (proj.valid) {
        appendf(out, "Proj: %.2fe15 eff/day (G=%.1fx) | Nessler-eq: %.2f days solo / %.2f days w/ 1.04e15 ref\n",
                proj.eff_per_day / 1.0e15, proj.spine_gain, proj.days_solo, proj.days_with_ref);
    } else {
        appendf(out, "Proj: N/A (%s)\n", !d.fatal_note.empty() ? d.fatal_note.c_str() : "GPU soak skipped");
    }
    out += "```\n\n";
    if (!d.fatal_note.empty()) appendf(out, "[NOTICE] %s\n\n", d.fatal_note.c_str());

    out += "[Stage 0] Hardware & Driver Profile (Zero-PII)\n";
    appendf(out, "  OS          : Windows %u.%u.%u (64-bit)\n", s.os_major, s.os_minor, s.os_build);
    if (s.is_desktop) out += "  Power       : Desktop (AC, no battery)\n";
    else appendf(out, "  Power       : Laptop (%s, battery=%u%%)\n",
                 s.ac_online ? "AC Online" : "ON BATTERY", static_cast<unsigned>(s.battery_pct));
    appendf(out, "  CPU         : %s (%s)\n", s.cpu_brand.c_str(), s.cpu_vendor.c_str());
    appendf(out, "  Topology    : %s | logical=%u | phys_P=%u | all_P=%u | E-cores=%u\n",
            s.topo.is_hybrid ? "Intel Hybrid (P+E)" : "Homogeneous",
            s.topo.logical_count, s.topo.phys_p_count, s.topo.all_p_count, s.topo.ecore_count);
    appendf(out, "  CPU ISA     : POPCNT=%d BMI1=%d BMI2=%d LZCNT=%d AVX2=%d\n",
            s.isa.popcnt ? 1 : 0, s.isa.bmi1 ? 1 : 0, s.isa.bmi2 ? 1 : 0,
            s.isa.lzcnt ? 1 : 0, s.isa.avx2 ? 1 : 0);
    appendf(out, "  RAM / Disk  : %.1f GiB RAM (%.1f GiB avail) | %.1f / %.1f GiB free on bench volume\n",
            s.total_ram_bytes / kGiB, s.avail_ram_bytes / kGiB,
            s.free_disk_bytes / kGiB, s.total_disk_bytes / kGiB);
    appendf(out, "  NVML        : %s | driver=%s | model=%s\n",
            d.nvml_loaded ? "loaded" : "unavailable", drv_label,
            !d.nvml_info.gpu_name.empty() ? d.nvml_info.gpu_name.c_str() : "N/A");
    if (d.nvml_info.available) {
        const auto lim = compute_thermal_limits(d.nvml_info, s.is_desktop);
        char pwr_buf[64], rng_buf[32];
        if (d.nvml_info.power_limit_mw > 0u) std::snprintf(pwr_buf, sizeof(pwr_buf), "%.0fW", d.nvml_info.power_limit_mw / 1000.0);
        else                                 std::snprintf(pwr_buf, sizeof(pwr_buf), "N/A");
        if (d.nvml_info.power_cap_supported) std::snprintf(rng_buf, sizeof(rng_buf), "%.0f..%.0fW", d.nvml_info.power_min_mw / 1000.0, d.nvml_info.power_max_mw / 1000.0);
        else                                 std::snprintf(rng_buf, sizeof(rng_buf), "N/A");
        appendf(out, "  GPU Limits  : power=%s (def %.0fW, range %s) | temp_slow=%uC shut=%uC | max_clk=%u/%u/%u MHz\n",
                pwr_buf, d.nvml_info.power_default_mw / 1000.0, rng_buf,
                d.nvml_info.temp_slowdown_c, d.nvml_info.temp_shutdown_c,
                d.nvml_info.max_gfx_mhz, d.nvml_info.max_sm_mhz, d.nvml_info.max_mem_mhz);
        appendf(out, "  Safety Guard: read-only GPU | prelaunch<%uC | soft=%uC (150ms) | hard=%uC | HwThermal/PowerBrake abort | TDR<900ms\n",
                lim.prelaunch_max_c, lim.soft_c, lim.hard_c);
    }
    appendf(out, "  CUDA        : driver=%s | runtime=%s%s\n",
            format_cuda_ver(d.gpu.driver_version).c_str(), format_cuda_ver(d.gpu.runtime_version).c_str(),
            d.gpu.minor_ver_compat ? " (CUDA 13 Minor Version Compatibility active)" : "");
    if (d.gpu.available) {
        const auto& g = d.gpu.selected;
        appendf(out, "  Selected GPU: %s (%s) | SM %d.%d | %d SMs | clk=%d MHz | mem=%d MHz (%d-bit) | L2=%.2f MiB | VRAM=%.1f/%.1f GiB free\n",
                g.name.c_str(), g.integrated ? "integrated" : "discrete", g.sm_major, g.sm_minor, g.sm_count,
                g.clock_khz / 1000, g.mem_clock_khz / 1000, g.mem_bus_bits,
                g.l2_cache_bytes / (1024.0 * 1024.0), g.vram_free_bytes / kGiB, g.vram_total_bytes / kGiB);
        appendf(out, "  Launch Cfg  : carveout=%d%% | %d blks/SM (%.0f%% occ) | grid=%u blks (%u thr) | regs=%d smem=%uB lmem=%uB | Q=%u\n",
                d.gpu.carveout_pct, d.gpu.active_blocks_per_sm, occ_pct, d.gpu.launch_blocks,
                d.gpu.persistent_threads, d.gpu.kernel_regs, d.gpu.kernel_shared_bytes, d.gpu.kernel_local_bytes, d.quantum);
        if (d.gpu.all_gpus.size() > 1u) {
            appendf(out, "  All GPUs    : %zu detected", d.gpu.all_gpus.size());
            for (const auto& ag : d.gpu.all_gpus) {
                appendf(out, " [%s SM%d.%d %dSM]", ag.name.c_str(), ag.sm_major, ag.sm_minor, ag.sm_count);
            }
            out += "\n";
        }
    } else if (!d.gpu.error_msg.empty()) {
        appendf(out, "  GPU Status  : %s\n", d.gpu.error_msg.c_str());
    }

    out += "\n[Stage 1] Bit-Exact Self-Test\n";
    if (d.self_test.ran) {
        appendf(out, "  Result      : %s | Nessler(1164/8344)=%s | Casella(p=62)=%s | random=%u (mism=%u)\n",
                d.self_test.passed ? "PASS" : "FAIL", d.self_test.nessler_ok ? "OK" : "FAIL",
                d.self_test.casella_ok ? "OK" : "FAIL", d.self_test.random_checked, d.self_test.mismatches);
        if (!d.self_test.passed && !d.self_test.note.empty()) appendf(out, "  Error       : %s\n", d.self_test.note.c_str());
    } else {
        appendf(out, "  Result      : SKIPPED (%s)\n", d.self_test.note.c_str());
    }

    appendf(out, "\n[Stage 2] Raw GPU Q=%u Stream Benchmark\n", q_active);
    if (d.gpu_soak.ran) {
        appendf(out, "  Throughput  : %.2f M raw games/s (%llu evals, %u slices, %.2fs, maxSlice=%.1f ms)\n",
                d.gpu_soak.raw_mps, static_cast<unsigned long long>(d.gpu_soak.evals_done),
                d.gpu_soak.slices, d.gpu_soak.wall_sec, d.gpu_soak.max_slice_ms);
        if (d.gpu_soak.stats.finite_games > 0ULL) {
            const auto& gs = d.gpu_soak.stats;
            const double fg = static_cast<double>(gs.finite_games);
            appendf(out, "  Game Stats  : mean_tricks=%.3f | mean_turns=%.2f | p1_win=%.3f%% (n=%llu finite)\n",
                    gs.sum_tricks / fg, gs.sum_turns / fg, (100.0 * gs.p1_wins) / fg,
                    static_cast<unsigned long long>(gs.finite_games));
        }
        append_nvml_line(out, d.gpu_soak.nvml, d.gpu_soak.soft_throttles, d.gpu_soak.hard_abort, d.gpu_soak.note);
    } else {
        appendf(out, "  Result      : SKIPPED (%s)\n", d.gpu_soak.note.c_str());
    }

    out += "\n[Stage 3] CPU S_8 Reverse-Spine Benchmark (T >= 220)\n";
    if (d.cpu_bench.ran) {
        const auto& c = d.cpu_bench;
        appendf(out, "  Seed Pool   : %u deals (from %llu random deals in %.2fs, zero Nessler seeding)\n",
                c.seed_deals, static_cast<unsigned long long>(c.random_sampled), c.gen_sec);
        appendf(out, "  phys_P (%2uT): %.1f deals/s | %.2f M nodes/s | mean_dT=+%.2f | mean_nodes=%.1f | max=%u/%u | mism=%u (%ux)\n",
                c.phys.threads, c.phys.deals_per_s, c.phys.m_nodes_s, c.phys.mean_dt, c.phys.mean_nodes,
                c.phys.max_t, c.phys.max_turns, c.phys.mismatches, c.phys.reps);
        if (c.smt.ran) {
            appendf(out, "  all_P  (%2uT): %.1f deals/s | %.2f M nodes/s | smt_scaling=%.2fx | mism=%u (%ux)\n",
                    c.smt.threads, c.smt.deals_per_s, c.smt.m_nodes_s, c.smt_ratio, c.smt.mismatches, c.smt.reps);
        } else {
            out += "  all_P  (SMT): N/A (SMT off or equal to phys_P)\n";
        }
        appendf(out, "  Recommended : %s (%u threads, %.1f deals/s) | util_target=%.0f%% | auto T_cut*=%u\n",
                c.use_smt ? "all_P (SMT ON)" : "phys_P (1T/core)", c.rec_threads, c.rec_deals_s,
                d.proj_raw.cpu_util_target * 100.0, d.proj_raw.t_cut);
    } else {
        out += "  Result      : SKIPPED\n";
    }

    out += "\n[Stage 4] Combined Async GPU + CPU Soak\n";
    if (d.combined.ran) {
        const auto& k = d.combined;
        const double s8_dps = (k.wall_sec > 0.0) ? (k.s8_deals / k.wall_sec) : 0.0;
        const double s8_mns = (k.wall_sec > 0.0) ? ((k.s8_nodes / 1.0e6) / k.wall_sec) : 0.0;
        appendf(out, "  Throughput  : %.2f M raw games/s (droop %+.2f%% vs raw) @ T_cut=%u, %uT (%s), Q=%u\n",
                k.raw_mps, k.droop_pct, k.t_cut, k.cpu_threads, k.use_smt ? "SMT" : "phys", k.quantum);
        appendf(out, "  Work Done   : %llu raw evals (%u slices, %.2fs, maxSlice=%.1f ms)\n",
                static_cast<unsigned long long>(k.evals_done), k.slices, k.wall_sec, k.max_slice_ms);
        appendf(out, "  CPU Drain   : s8_deals=%llu (%.1fk/s) | s8_nodes=%llu (%.2f MN/s) | stg2=%llu cyc=%llu | drop=%llu mism=%llu\n",
                static_cast<unsigned long long>(k.s8_deals), s8_dps / 1000.0,
                static_cast<unsigned long long>(k.s8_nodes), s8_mns,
                static_cast<unsigned long long>(k.stg2_checked), static_cast<unsigned long long>(k.cycles_found),
                static_cast<unsigned long long>(k.dropped_hits), static_cast<unsigned long long>(k.mismatches));
        if (k.best_tricks > 0u) {
            appendf(out, "  Best Peak   : %u tricks / %u turns | P1=%s P2=%s\n",
                    k.best_tricks, k.best_turns, k.best_p1.c_str(), k.best_p2.c_str());
        }
        append_nvml_line(out, k.nvml, k.soft_throttles, k.hard_abort, k.note);
    } else {
        appendf(out, "  Result      : SKIPPED (%s)\n", d.combined.note.c_str());
    }

    if (proj.valid) {
        out += "\n[Recommendation & Overnight Projection]\n";
        appendf(out, "  Optimal Flag: --t-cut %u --threads %u (%s, target CPU util %.0f%%)\n",
                proj.t_cut, d.cpu_bench.rec_threads, d.cpu_bench.use_smt ? "SMT" : "phys_P",
                proj.cpu_util_target * 100.0);
        appendf(out, "  Spine Gain  : G = %.2fx (1 + 0.032 * (1165 - %u))\n", proj.spine_gain, proj.t_cut);
        appendf(out, "  Effective   : %.3e eff games/day (%.2f x 10^15 / day)\n",
                proj.eff_per_day, proj.eff_per_day / 1.0e15);
        appendf(out, "  Nessler-Eq  : %.2f days solo | %.2f days combined w/ 1.04e15/day reference PC\n",
                proj.days_solo, proj.days_with_ref);
    }
    out += "\n[Request Tailored Config / Report]\n"
           "  Submit this report at: https://github.com/cybernnal/Beggar-My-Neighbour/issues/new/choose\n";
    return out;
}

inline void ensure_parent_dir(const char* path) {
#if defined(_WIN32)
    if (path == nullptr) return;
    const std::string s(path);
    for (size_t i = 0u; i < s.size(); ++i) {
        if (s[i] == '/' || s[i] == '\\') {
            if (i == 0u || (i == 2u && s[1] == ':')) continue;
            const std::string sub = s.substr(0u, i);
            if (sub != "." && sub != "..") CreateDirectoryA(sub.c_str(), nullptr);
        }
    }
#else
    (void)path;
#endif
}

inline bool write_bench_report(const char* filename, const std::string& text) {
    ensure_parent_dir(filename);
    std::ofstream ofs(filename, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    return ofs.good();
}

} // namespace bmn::bench
