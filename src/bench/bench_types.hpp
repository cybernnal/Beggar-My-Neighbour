#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <string>

#include "bench_kernel.hpp"
#include "nvml_dyn.hpp"
#include "sys_probe.hpp"

namespace bmn::bench {

inline constexpr double kBaselineEffPerDay = 1.04e15; // Reference RTX 4060 Laptop (400M/s @ T_cut=260)
inline constexpr double kNesslerEffGames   = 3.5e15;  // Empirical median eff games to match 1,164
inline constexpr uint64_t kMinFreeVramBytes = 512ULL * 1024ULL * 1024ULL;

inline std::atomic<bool>& bench_stop_flag() {
    static std::atomic<bool> flag{false};
    return flag;
}

struct ThermalLimits {
    uint32_t prelaunch_max_c = 78u;
    uint32_t soft_c          = 80u;
    uint32_t hard_c          = 83u;
};

// VBIOS-aware conservative limits: strictly below NVIDIA's 83C target and VBIOS slowdown.
inline ThermalLimits compute_thermal_limits(const NvmlStaticInfo& info, bool is_desktop) {
    ThermalLimits l{};
    l.hard_c = is_desktop ? 84u : 83u;
    l.soft_c = 80u;
    l.prelaunch_max_c = 78u;
    if (info.temp_slowdown_c >= 75u && info.temp_slowdown_c <= 115u) {
        l.hard_c = std::min(l.hard_c, info.temp_slowdown_c - 6u);
        const uint32_t soft_cap = std::min(info.temp_slowdown_c - 10u, (l.hard_c > 3u) ? (l.hard_c - 3u) : 70u);
        l.soft_c = std::min(l.soft_c, soft_cap);
        l.prelaunch_max_c = std::min(l.prelaunch_max_c, (l.soft_c > 2u) ? (l.soft_c - 2u) : 68u);
    }
    return l;
}

inline constexpr uint64_t kHwFaultMask = 0x040ULL | 0x080ULL; // HwThermal | HwPowerBrake

inline bool check_thermal_and_ac(const NvmlDyn& nvml, NvmlAccumulator& acc,
                                 bool is_desktop, bool is_prelaunch,
                                 uint32_t& soft_count, std::string& abort_note) {
    if (bench_stop_flag().load(std::memory_order_relaxed)) {
        abort_note = "Stopped cleanly by user (Ctrl+C / window closed)";
        return false;
    }
    if (!is_desktop) {
        SYSTEM_POWER_STATUS pwr{};
        if (GetSystemPowerStatus(&pwr) && pwr.BatteryFlag != 128u && pwr.ACLineStatus == 0u) {
            abort_note = "AC power disconnected mid-benchmark";
            return false;
        }
    }
    if (!nvml.info().available) {
        abort_note = "Thermal sensor unavailable via NVML; GPU soak skipped for hardware safety";
        return false;
    }
    const auto smp = nvml.sample();
    if (!smp.temp_ok) {
        abort_note = "NVML GPU temperature read failed; GPU soak aborted for hardware safety";
        return false;
    }
    acc.add(smp);
    if ((smp.throttle_raw & kHwFaultMask) != 0ULL) {
        abort_note = "Hardware protection flag active (" + format_throttle_reasons(smp.throttle_raw & kHwFaultMask) + "); aborted safely";
        return false;
    }
    const ThermalLimits lim = compute_thermal_limits(nvml.info(), is_desktop);
    if (is_prelaunch && smp.temp_c >= lim.prelaunch_max_c) {
        abort_note = "GPU already warm at " + std::to_string(smp.temp_c) + "C (>= " +
                     std::to_string(lim.prelaunch_max_c) + "C pre-launch limit); close games/let cool and re-run";
        return false;
    }
    if (smp.temp_c >= lim.hard_c) {
        abort_note = "Thermal hard-abort (" + std::to_string(smp.temp_c) + "C >= " + std::to_string(lim.hard_c) + "C)";
        return false;
    }
    if (smp.temp_c >= lim.soft_c) { ++soft_count; Sleep(150); }
    return true;
}

struct SelfTestResult {
    bool        ran            = false;
    bool        passed         = false;
    bool        nessler_ok     = false;
    bool        casella_ok     = false;
    uint32_t    random_checked = 0u;
    uint32_t    mismatches     = 0u;
    std::string note;
};

struct GpuSoakResult {
    bool            ran            = false;
    bool            hard_abort     = false;
    uint32_t        quantum        = kBenchQuantum;
    double          wall_sec       = 0.0;
    uint32_t        slices         = 0u;
    uint64_t        evals_done     = 0ULL;
    double          raw_mps        = 0.0;
    float           max_slice_ms   = 0.0f;
    uint32_t        soft_throttles = 0u;
    NvmlAccumulator nvml{};
    BenchSliceStats stats{};
    std::string     note;
};

inline void accumulate_slice_stats(BenchSliceStats& dst, const BenchSliceStats& src) {
    dst.finite_games += src.finite_games;
    dst.sum_tricks   += src.sum_tricks;
    dst.sum_turns    += src.sum_turns;
    dst.p1_wins      += src.p1_wins;
    for (uint32_t i = 0u; i < kBenchHistBins; ++i) dst.hist[i] += src.hist[i];
}

struct CpuModeResult {
    bool     ran         = false;
    uint32_t threads     = 0u;
    uint32_t reps        = 0u;
    uint32_t deals_total = 0u;
    double   wall_sec    = 0.0;
    double   deals_per_s = 0.0;
    double   m_nodes_s   = 0.0;
    double   mean_dt     = 0.0;
    double   mean_nodes  = 0.0;
    uint32_t max_t       = 0u;
    uint32_t max_turns   = 0u;
    uint32_t mismatches  = 0u;
};

struct CpuBenchResult {
    bool          ran            = false;
    uint32_t      seed_deals     = 0u;
    uint64_t      random_sampled = 0ULL;
    double        gen_sec        = 0.0;
    CpuModeResult phys{};
    CpuModeResult smt{};
    bool          use_smt        = false;
    uint32_t      rec_threads    = 1u;
    double        rec_deals_s    = 0.0;
    double        smt_ratio      = 1.0;
};

struct CombinedSoakResult {
    bool            ran            = false;
    bool            hard_abort     = false;
    uint32_t        t_cut          = 260u;
    uint32_t        quantum        = kBenchQuantum;
    uint32_t        cpu_threads    = 0u;
    bool            use_smt        = false;
    double          wall_sec       = 0.0;
    uint32_t        slices         = 0u;
    uint64_t        evals_done     = 0ULL;
    double          raw_mps        = 0.0;
    double          droop_pct      = 0.0;
    uint64_t        s8_deals       = 0ULL;
    uint64_t        s8_nodes       = 0ULL;
    uint64_t        stg2_checked   = 0ULL;
    uint64_t        cycles_found   = 0ULL;
    uint64_t        dropped_hits   = 0ULL;
    uint64_t        mismatches     = 0ULL;
    uint32_t        best_tricks    = 0u;
    uint32_t        best_turns     = 0u;
    std::string     best_p1;
    std::string     best_p2;
    float           max_slice_ms   = 0.0f;
    uint32_t        soft_throttles = 0u;
    NvmlAccumulator nvml{};
    std::string     note;
};

struct ProjectionResult {
    bool     valid           = false;
    double   cpu_util_target = 0.35;
    uint32_t t_cut           = 260u;
    double   spine_gain      = 1.0;
    double   eff_per_day     = 0.0;
    double   days_solo       = 0.0;
    double   days_with_ref   = 0.0;
};

struct BenchReportData {
    SysInfo            sys{};
    NvmlStaticInfo     nvml_info{};
    bool               nvml_loaded = false;
    BenchGpuInfo       gpu{};
    bool               isa_ok      = true;
    uint32_t           quantum     = kBenchQuantum;
    SelfTestResult     self_test{};
    GpuSoakResult      gpu_soak{};
    CpuBenchResult     cpu_bench{};
    CombinedSoakResult combined{};
    ProjectionResult   proj_raw{};
    ProjectionResult   proj_comb{};
    std::string        fatal_note;
};

// Exact survival-anchored optimal T_cut sizing (P(T>=260) = 1.4546e-4, lambda = 0.034735).
inline ProjectionResult compute_projection(bool is_desktop, double raw_mps, double cpu_deals_s,
                                           uint32_t forced_t_cut = 0u) {
    ProjectionResult p{};
    p.cpu_util_target = is_desktop ? 0.60 : 0.35;
    if (raw_mps <= 0.0) return p;
    if (forced_t_cut > 0u) {
        p.t_cut = forced_t_cut;
    } else if (cpu_deals_s > 0.0) {
        const double rate_260 = (raw_mps * 1.0e6) * 1.4546e-4;
        const double ratio    = std::max(1.0e-9, rate_260 / (p.cpu_util_target * cpu_deals_s));
        const double t_exact  = 260.0 + std::log(ratio) / 0.034735;
        const int    t_even   = static_cast<int>(std::llround(t_exact / 2.0)) * 2;
        p.t_cut = static_cast<uint32_t>(std::max(220, std::min(320, t_even)));
    }
    p.spine_gain    = 1.0 + 0.032 * static_cast<double>(1165u - p.t_cut);
    p.eff_per_day   = (raw_mps * 1.0e6) * p.spine_gain * 86400.0;
    p.days_solo     = kNesslerEffGames / p.eff_per_day;
    p.days_with_ref = kNesslerEffGames / (p.eff_per_day + kBaselineEffPerDay);
    p.valid         = true;
    return p;
}

} // namespace bmn::bench
