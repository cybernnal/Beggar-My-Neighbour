#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "bench_kernel.hpp"
#include "bench_report.hpp"
#include "bench_types.hpp"
#include "bmn/bitboard64.hpp"
#include "bmn/cycle91.hpp"
#include "bmn/prev_operator.hpp"
#include "bmn/ref_sim.hpp"
#include "hunter_config.hpp"
#include "hunter_stats.hpp"
#include "nvml_dyn.hpp"
#include "sys_probe.hpp"

namespace bmn::hunter {

inline constexpr uint32_t kMinPeakLogTricks = 900u;
inline constexpr uint32_t kAlertTricks      = 1000u;
inline constexpr uint32_t kWorldRecTricks   = 1164u;
inline constexpr uint32_t kWorldRecTurns    = 8344u;
inline constexpr const char* kRepoUrl       = "https://github.com/cybernnal/Beggar-My-Neighbour";
inline constexpr const char* kIssueUrl      = "https://github.com/cybernnal/Beggar-My-Neighbour/issues/new/choose";

struct StayAwakeGuard {
    StayAwakeGuard()  { SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED); }
    ~StayAwakeGuard() { SetThreadExecutionState(ES_CONTINUOUS); }
    StayAwakeGuard(const StayAwakeGuard&)            = delete;
    StayAwakeGuard& operator=(const StayAwakeGuard&) = delete;
};

struct VerifiedDeal {
    bool        ok     = false;
    uint32_t    tricks = 0u;
    uint32_t    turns  = 0u;
    uint8_t     winner = 0xFFu;
    std::string p1;
    std::string p2;
};

inline bench::ThermalLimits compute_hunter_limits(const bench::NvmlStaticInfo& info,
                                                  bool is_desktop, const HunterConfig& cfg) {
    bench::ThermalLimits lim = bench::compute_thermal_limits(info, is_desktop);
    lim.soft_c = std::min(lim.soft_c, cfg.soft_temp_c);
    lim.hard_c = std::min(lim.hard_c, cfg.hard_temp_c);
    if (cfg.quiet_mode) {
        lim.soft_c          = std::min(lim.soft_c, 72u);
        lim.hard_c          = std::min(lim.hard_c, 78u);
        lim.prelaunch_max_c = std::min(lim.prelaunch_max_c, 72u);
    } else {
        lim.prelaunch_max_c = std::min(lim.prelaunch_max_c, 78u);
    }
    if (lim.soft_c >= lim.hard_c) lim.soft_c = (lim.hard_c > 3u) ? (lim.hard_c - 3u) : 65u;
    lim.prelaunch_max_c = std::min(lim.prelaunch_max_c, lim.soft_c);
    return lim;
}

inline bool check_hunter_guards(const bench::NvmlDyn& nvml, bench::NvmlAccumulator& acc,
                                bool is_desktop, bool is_prelaunch, const HunterConfig& cfg,
                                uint32_t& soft_count, uint32_t& last_temp_c, double& last_power_w,
                                std::string& stop_reason) {
    if (bench::bench_stop_flag().load(std::memory_order_relaxed)) {
        stop_reason = "Stopped cleanly by user (Ctrl+C / window closed)";
        return false;
    }
    if (!is_desktop) {
        SYSTEM_POWER_STATUS pwr{};
        if (GetSystemPowerStatus(&pwr) && pwr.BatteryFlag != 128u && pwr.ACLineStatus == 0u) {
            stop_reason = "AC power disconnected; stopped safely";
            return false;
        }
    }
    if (!nvml.info().available) {
        stop_reason = "NVML thermal sensor unavailable; refused blind GPU run for safety";
        return false;
    }
    const auto smp = nvml.sample();
    if (!smp.temp_ok) {
        stop_reason = "NVML GPU temperature read failed; stopped safely";
        return false;
    }
    acc.add(smp);
    last_temp_c  = smp.temp_c;
    last_power_w = smp.power_mw / 1000.0;
    if ((smp.throttle_raw & bench::kHwFaultMask) != 0ULL) {
        stop_reason = "Hardware protection active (" +
                      bench::format_throttle_reasons(smp.throttle_raw & bench::kHwFaultMask) + ")";
        return false;
    }
    const auto lim = compute_hunter_limits(nvml.info(), is_desktop, cfg);
    if (is_prelaunch && smp.temp_c >= lim.prelaunch_max_c) {
        stop_reason = "GPU already warm (" + std::to_string(smp.temp_c) + "C >= " +
                      std::to_string(lim.prelaunch_max_c) + "C pre-launch limit); let cool and re-run";
        return false;
    }
    if (smp.temp_c >= lim.hard_c) {
        stop_reason = "Thermal hard-abort (" + std::to_string(smp.temp_c) + "C >= " + std::to_string(lim.hard_c) + "C)";
        return false;
    }
    if (smp.temp_c >= lim.soft_c) { ++soft_count; Sleep(150); }
    return true;
}

// Independent dual-engine (bitboard64 + byte-array ref_sim) + exact 52-card histogram verification.
inline bool verify_elite_deal(const GameState64& raw_st, VerifiedDeal& out) {
    out = VerifiedDeal{};
    const GameState64 st = canonicalize_starter_p1(raw_st);
    if (st.len[0] != kHandSize || st.len[1] != kHandSize) return false;
    std::vector<Card> c1(kHandSize), c2(kHandSize);
    decode_pile_64(Pile64{st.mask[0], st.vals[0], st.len[0], st.valBits[0]}, c1.data());
    decode_pile_64(Pile64{st.mask[1], st.vals[1], st.len[1], st.valBits[1]}, c2.data());
    if (!validate_standard_deal(c1, c2, true)) return false;

    const GameResult r64  = simulate_game_64(st, T_fast, T_max);
    const GameResult rref = simulate_game_ref(c1, c2, 0u, T_max, 0u);
    if (r64.status != GameStatus::FINITE || rref.status != GameStatus::FINITE) return false;
    if (r64.tricks != rref.tricks || r64.turns != rref.turns || r64.winner != rref.winner) return false;

    out.ok = true; out.tricks = rref.tricks; out.turns = rref.turns; out.winner = rref.winner;
    out.p1 = cards_to_string(c1); out.p2 = cards_to_string(c2);
    return true;
}

inline bool append_hunter_peak(const char* path, const std::string& worker_id, uint64_t salt,
                               const VerifiedDeal& vd, double wall_sec, uint64_t raw_evals,
                               uint32_t temp_c, double power_w) {
    if (!vd.ok) return false;
    ensure_parent_dir(path);
    std::ofstream ofs(path, std::ios::app);
    if (!ofs) return false;
    char line[512];
    std::snprintf(line, sizeof(line),
                  "worker=%s salt=%016llx tricks=%u turns=%u winner=%u P1=%s P2=%s "
                  "wall_s=%.1f raw=%llu temp_c=%u power_w=%.1f verify=EXACT\n",
                  sanitize_worker_id(worker_id).c_str(), static_cast<unsigned long long>(salt),
                  vd.tricks, vd.turns, static_cast<unsigned>(vd.winner),
                  vd.p1.c_str(), vd.p2.c_str(), wall_sec,
                  static_cast<unsigned long long>(raw_evals), temp_c, power_w);
    ofs << line;
    ofs.flush();
    return ofs.good();
}

inline bool write_world_record_alert(const char* path, const std::string& worker_id, uint64_t salt,
                                     const VerifiedDeal& vd, double wall_sec, uint64_t raw_evals,
                                     const GameState64* origin_hit = nullptr, uint32_t origin_tricks = 0u) {
    if (!vd.ok) return false;
    const bool beats_wr = (vd.tricks > kWorldRecTricks || vd.turns > kWorldRecTurns);
    const char* banner  = beats_wr ? "!!! WORLD RECORD CANDIDATE (BEATS 1,164 / 8,344) !!!"
                                   : "!!! 1,000+ TRICK ELITE CANDIDATE FOUND !!!";
    std::string orig_line;
    if (origin_hit != nullptr) {
        std::string op1, op2;
        bench::format_deal_strings(canonicalize_starter_p1(*origin_hit), op1, op2);
        const uint32_t s8_dt = (vd.tricks >= origin_tricks) ? (vd.tricks - origin_tricks) : 0u;
        bench::appendf(orig_line, "gpu_origin_tricks=%u prev_climb_dt=+%u origin_p1=%s origin_p2=%s\n",
                       origin_tricks, s8_dt, op1.c_str(), op2.c_str());
    }
    std::printf("\n======================================================================\n"
                "  %s\n  Verified EXACT: %u tricks / %u turns (winner=%u)\n  P1=%s\n  P2=%s\n%s  Saved to %s\n"
                "======================================================================\n\n",
                banner, vd.tricks, vd.turns, static_cast<unsigned>(vd.winner),
                vd.p1.c_str(), vd.p2.c_str(), orig_line.c_str(), path);
    std::fflush(stdout);
    ensure_parent_dir(path);
    std::ofstream ofs(path, std::ios::app);
    if (!ofs) return false;
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "======================================================================\n%s\n"
                  "worker=%s salt=%016llx verify=EXACT status=FINITE split=26/26 hist=36,4,4,4,4\n"
                  "tricks=%u turns=%u winner=%u wall_s=%.1f raw_evals=%llu\nP1=%s\nP2=%s\n%s"
                  "tool=%s report=%s\n======================================================================\n",
                  banner, sanitize_worker_id(worker_id).c_str(), static_cast<unsigned long long>(salt),
                  vd.tricks, vd.turns, static_cast<unsigned>(vd.winner), wall_sec,
                  static_cast<unsigned long long>(raw_evals), vd.p1.c_str(), vd.p2.c_str(),
                  orig_line.c_str(), kRepoUrl, kIssueUrl);
    ofs << buf; ofs.flush();
    return ofs.good();
}

inline bool write_infinite_cycle_alert(const char* filename, const std::string& worker_id,
                                       uint64_t salt, const GameState64& raw_st,
                                       const GameResult& gr, double wall_s, uint64_t raw_evals,
                                       uint32_t temp_c, double power_w) {
    const GameState64 st = canonicalize_starter_p1(raw_st);
    std::string p1 = "INVALID", p2 = "INVALID";
    bool valid_deck = false, exact = false;
    if (st.len[0] == kHandSize && st.len[1] == kHandSize) {
        std::vector<Card> c1(kHandSize), c2(kHandSize);
        decode_pile_64(Pile64{st.mask[0], st.vals[0], st.len[0], st.valBits[0]}, c1.data());
        decode_pile_64(Pile64{st.mask[1], st.vals[1], st.len[1], st.valBits[1]}, c2.data());
        p1 = cards_to_string(c1); p2 = cards_to_string(c2);
        valid_deck = validate_standard_deal(c1, c2, true);
        if (valid_deck) {
            const GameResult rref = simulate_game_ref(c1, c2, 0u, T_max, bench::kBenchFastCutoff);
            exact = (rref.status == gr.status) &&
                    (gr.status != GameStatus::INFINITE_CYCLE || rref.cycle_period == gr.cycle_period);
        }
    }
    const bool is_cyc    = (gr.status == GameStatus::INFINITE_CYCLE);
    const char* status_s = is_cyc ? "INFINITE_CYCLE" : "TRUNCATED_TMAX";
    const char* banner   = is_cyc ? "[!!! INFINITE CYCLE FOUND !!!]" : "[!!! TRUNCATED_TMAX ANOMALY !!!]";
    const char* match_s  = exact ? "EXACT" : "MISMATCH";
    std::printf("\n======================================================================\n"
                "  %s\n  status=%s period=%u tricks=%u turns=%u engine_match=%s\n  P1=%s\n  P2=%s\n  Saved to %s\n"
                "======================================================================\n\n",
                banner, status_s, gr.cycle_period, gr.tricks, gr.turns, match_s, p1.c_str(), p2.c_str(), filename);
    std::fflush(stdout);
    ensure_parent_dir(filename);
    std::ofstream ofs(filename, std::ios::app);
    if (!ofs) return false;
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "======================================================================\n%s\n"
                  "status=%s period=%u tricks=%u turns=%u worker=%s salt=%016llx "
                  "wall_s=%.1f raw=%llu temp_c=%u power_w=%.1f valid_deck=%d engine_match=%s\n"
                  "P1=%s\nP2=%s\ntool=%s report=%s\n======================================================================\n",
                  banner, status_s, gr.cycle_period, gr.tricks, gr.turns, sanitize_worker_id(worker_id).c_str(),
                  static_cast<unsigned long long>(salt), wall_s, static_cast<unsigned long long>(raw_evals),
                  temp_c, power_w, valid_deck ? 1 : 0, match_s, p1.c_str(), p2.c_str(), kRepoUrl, kIssueUrl);
    ofs << buf; ofs.flush();
    return ofs.good();
}

// Strictly zero-PII machine-parseable + Discord-ready summary (written atomically to reports/hunter_summary.txt).
inline bool write_hunter_summary(const char* path, const HunterCheckpoint& ck, const HunterStats& stats,
                                 const bench::SysInfo& sys, const bench::BenchGpuInfo& gpu,
                                 const bench::NvmlStaticInfo& nvml_info, const bench::NvmlAccumulator& acc,
                                 const HunterConfig& cfg, uint32_t active_t_cut, uint32_t active_threads,
                                 double sess_raw_mps, double sess_eff_per_day,
                                 uint64_t sess_s8_deals, uint64_t sess_dropped, uint64_t sess_mism,
                                 uint64_t sess_cycles, const std::string& stop_reason) {
    const double total_hours = ck.total_wall_sec / 3600.0;
    const double nessler_pct = 100.0 * (static_cast<double>(ck.total_eff_evals) / bench::kNesslerEffGames);
    const char*  gpu_name    = gpu.available ? gpu.selected.name.c_str()
                                             : (!nvml_info.gpu_name.empty() ? nvml_info.gpu_name.c_str() : "N/A");
    const char*  drv_ver     = !nvml_info.driver_version.empty() ? nvml_info.driver_version.c_str() : "N/A";
    const char*  best_p1     = ck.best_p1.empty() ? "N/A" : ck.best_p1.c_str();
    const char*  best_p2     = ck.best_p2.empty() ? "N/A" : ck.best_p2.c_str();

    std::string out;
    out.reserve(2048u);
    out += "# BMN Offline Fleet Summary (Zero-PII)\n";
    const uint32_t active_q = bench::sanitize_quantum(cfg.quantum);
    bench::appendf(out, "worker_id=%s\nrun_index=%llu\nsession_salt=%016llx\ngpu=%s\ndriver_version=%s\n"
                        "cpu_brand=%s\nform_factor=%s\nquiet_mode=%d\nt_cut=%u\nthreads=%u\nquantum=%u\n",
                   sanitize_worker_id(ck.worker_id).c_str(), static_cast<unsigned long long>(ck.run_index),
                   static_cast<unsigned long long>(ck.session_salt), gpu_name, drv_ver, sys.cpu_brand.c_str(),
                   sys.is_desktop ? "Desktop" : "Laptop", cfg.quiet_mode ? 1 : 0, active_t_cut, active_threads, active_q);
    bench::appendf(out, "total_wall_sec=%.2f\ntotal_hours=%.4f\ntotal_raw_evals=%llu\ntotal_eff_evals=%llu\n"
                        "nessler_eq_pct=%.4f\nsess_raw_mps=%.2f\nsess_eff_per_day=%.3e\nsess_s8_deals=%llu\n"
                        "sess_dropped=%llu\nsess_mismatches=%llu\nsess_cycles=%llu\navg_temp_c=%.1f\npeak_temp_c=%u\n"
                        "avg_power_w=%.1f\nthrottle_reasons=%s\n",
                   ck.total_wall_sec, total_hours, static_cast<unsigned long long>(ck.total_raw_evals),
                   static_cast<unsigned long long>(ck.total_eff_evals), nessler_pct, sess_raw_mps, sess_eff_per_day,
                   static_cast<unsigned long long>(sess_s8_deals), static_cast<unsigned long long>(sess_dropped),
                   static_cast<unsigned long long>(sess_mism), static_cast<unsigned long long>(sess_cycles),
                   acc.avg_temp_c(), acc.temp_peak, acc.avg_power_w(),
                   bench::format_throttle_reasons(acc.throttle_or).c_str());
    bench::appendf(out, "best=%u/%u\nbest_tricks=%u\nbest_turns=%u\nbest_p1=%s\nbest_p2=%s\n"
                        "gpu_mean_tricks=%.3f\ngpu_mean_turns=%.2f\ngpu_p1_win_pct=%.3f\n"
                        "milestones_500_to_1000=%llu/%llu/%llu/%llu/%llu/%llu\nstop_reason=%s\n\n",
                   ck.best_tricks, ck.best_turns, ck.best_tricks, ck.best_turns, best_p1, best_p2,
                   stats.gpu_mean_tricks(), stats.gpu_mean_turns(), stats.gpu_p1_win_pct(),
                   static_cast<unsigned long long>(stats.s8.ge[2]), static_cast<unsigned long long>(stats.s8.ge[3]),
                   static_cast<unsigned long long>(stats.s8.ge[4]), static_cast<unsigned long long>(stats.s8.ge[5]),
                   static_cast<unsigned long long>(stats.s8.ge[6]), static_cast<unsigned long long>(stats.s8.ge[7]),
                   stop_reason.empty() ? "Running" : stop_reason.c_str());

    out += "DISCORD SUMMARY:\n```text\n";
    bench::appendf(out, "[%s] %s | %s | %.2fh | %.2fB raw / %.2fe15 eff (%.2f%% Nessler-eq)\n",
                   sanitize_worker_id(ck.worker_id).c_str(), gpu_name, sys.cpu_brand.c_str(),
                   total_hours, static_cast<double>(ck.total_raw_evals) / 1.0e9,
                   static_cast<double>(ck.total_eff_evals) / 1.0e15, nessler_pct);
    bench::appendf(out, "Rate: %.1f M/s (%.2fe15/day @ T%u %uT Q%u%s) | %.1fC avg (%uC pk) %.0fW | drop=%llu mism=%llu\n",
                   sess_raw_mps, sess_eff_per_day / 1.0e15, active_t_cut, active_threads, active_q,
                   cfg.quiet_mode ? " QUIET" : "", acc.avg_temp_c(), acc.temp_peak, acc.avg_power_w(),
                   static_cast<unsigned long long>(sess_dropped), static_cast<unsigned long long>(sess_mism));
    bench::appendf(out, "Stats: avg %.2f tricks / %.1f turns (P1 %.2f%%) | 500+..1000+: %llu/%llu/%llu/%llu/%llu/%llu\n",
                   stats.gpu_mean_tricks(), stats.gpu_mean_turns(), stats.gpu_p1_win_pct(),
                   static_cast<unsigned long long>(stats.s8.ge[2]), static_cast<unsigned long long>(stats.s8.ge[3]),
                   static_cast<unsigned long long>(stats.s8.ge[4]), static_cast<unsigned long long>(stats.s8.ge[5]),
                   static_cast<unsigned long long>(stats.s8.ge[6]), static_cast<unsigned long long>(stats.s8.ge[7]));
    bench::appendf(out, "Best: %u tricks / %u turns | P1=%s P2=%s\n"
                        "Tool: github.com/cybernnal/Beggar-My-Neighbour (Report WRs/loops/stats via Issues)\n```\n",
                   ck.best_tricks, ck.best_turns, best_p1, best_p2);
    return atomic_write_text(path, out);
}

} // namespace bmn::hunter
