#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cstdint>
#include <string>

namespace bmn::bench {

struct NvmlStaticInfo {
    bool        available           = false;
    std::string driver_version;
    std::string gpu_name;
    uint32_t    power_limit_mw      = 0u;
    uint32_t    power_default_mw    = 0u;
    uint32_t    power_min_mw        = 0u;
    uint32_t    power_max_mw        = 0u;
    bool        power_cap_supported = false;
    uint32_t    temp_slowdown_c     = 0u;
    uint32_t    temp_shutdown_c     = 0u;
    uint32_t    max_gfx_mhz         = 0u;
    uint32_t    max_sm_mhz          = 0u;
    uint32_t    max_mem_mhz         = 0u;
};

struct NvmlSample {
    bool     temp_ok      = false;
    uint32_t temp_c       = 0u;
    uint32_t power_mw     = 0u;
    uint32_t gfx_mhz      = 0u;
    uint32_t sm_mhz       = 0u;
    uint32_t mem_mhz      = 0u;
    uint32_t fan_pct      = 0u;
    bool     has_fan      = false;
    uint64_t throttle_raw = 0ULL;
};

struct NvmlAccumulator {
    uint32_t count         = 0u;
    uint64_t temp_sum      = 0ULL;
    uint32_t temp_peak     = 0u;
    uint64_t power_sum_mw  = 0ULL;
    uint32_t power_peak_mw = 0u;
    uint64_t gfx_sum_mhz   = 0ULL;
    uint32_t gfx_max_mhz   = 0u;
    uint64_t sm_sum_mhz    = 0ULL;
    uint32_t sm_max_mhz    = 0u;
    uint32_t fan_max_pct   = 0u;
    bool     has_fan       = false;
    uint64_t throttle_or   = 0ULL; // Bitwise OR across samples, excluding 0x001 (GpuIdle)

    void add(const NvmlSample& s) {
        ++count;
        temp_sum += s.temp_c;
        temp_peak = std::max(temp_peak, s.temp_c);
        power_sum_mw += s.power_mw;
        power_peak_mw = std::max(power_peak_mw, s.power_mw);
        gfx_sum_mhz += s.gfx_mhz;
        gfx_max_mhz = std::max(gfx_max_mhz, s.gfx_mhz);
        sm_sum_mhz += s.sm_mhz;
        sm_max_mhz = std::max(sm_max_mhz, s.sm_mhz);
        if (s.has_fan) {
            has_fan = true;
            fan_max_pct = std::max(fan_max_pct, s.fan_pct);
        }
        throttle_or |= (s.throttle_raw & ~0x1ULL);
    }

    double avg_temp_c()  const { return count ? static_cast<double>(temp_sum) / count : 0.0; }
    double avg_power_w() const { return count ? static_cast<double>(power_sum_mw) / (count * 1000.0) : 0.0; }
    double avg_gfx_mhz() const { return count ? static_cast<double>(gfx_sum_mhz) / count : 0.0; }
    double avg_sm_mhz()  const { return count ? static_cast<double>(sm_sum_mhz) / count : 0.0; }
};

inline std::string format_throttle_reasons(uint64_t mask) {
    struct Flag { uint64_t bit; const char* name; };
    static constexpr Flag kFlags[] = {
        {0x002ULL, "AppsClocks"},  {0x004ULL, "SwPowerCap"},
        {0x008ULL, "HwSlowdown"},  {0x010ULL, "SyncBoost"},
        {0x020ULL, "SwThermal"},   {0x040ULL, "HwThermal"},
        {0x080ULL, "HwPowerBrake"},{0x100ULL, "DisplayClock"},
        {0x200ULL, "BoardLimit"},  {0x400ULL, "Reliability"}
    };
    const uint64_t m = mask & ~0x1ULL;
    if (m == 0ULL) return "None";
    std::string out;
    for (const auto& f : kFlags) {
        if ((m & f.bit) != 0ULL) {
            if (!out.empty()) out += "|";
            out += f.name;
        }
    }
    return out.empty() ? "Other" : out;
}

class NvmlDyn {
public:
    NvmlDyn() = default;
    ~NvmlDyn() { shutdown(); }
    NvmlDyn(const NvmlDyn&)            = delete;
    NvmlDyn& operator=(const NvmlDyn&) = delete;

    bool init(const char* pci_bus_id = nullptr) {
        dll_ = LoadLibraryA("nvml.dll");
        if (!dll_) {
            char pf[MAX_PATH] = {};
            const DWORD n = GetEnvironmentVariableA("ProgramFiles", pf, MAX_PATH);
            if (n > 0 && n < MAX_PATH - 40) {
                std::string fallback = std::string(pf) + "\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                dll_ = LoadLibraryA(fallback.c_str());
            }
        }
        if (!dll_) return false;

        fn_init_ = load<FnInit>("nvmlInit_v2");
        if (!fn_init_) fn_init_ = load<FnInit>("nvmlInit");
        fn_shut_ = load<FnShut>("nvmlShutdown");
        if (!fn_init_ || !fn_shut_ || fn_init_() != 0) {
            shutdown();
            return false;
        }
        inited_ = true;

        fn_drv_        = load<FnStr>("nvmlSystemGetDriverVersion");
        fn_by_pci_     = load<FnByPci>("nvmlDeviceGetHandleByPciBusId_v2");
        fn_by_idx_     = load<FnByIdx>("nvmlDeviceGetHandleByIndex_v2");
        fn_name_       = load<FnDevStr>("nvmlDeviceGetName");
        fn_temp_       = load<FnDevU2>("nvmlDeviceGetTemperature");
        fn_temp_thr_   = load<FnDevU2>("nvmlDeviceGetTemperatureThreshold");
        fn_pwr_        = load<FnDevU1>("nvmlDeviceGetPowerUsage");
        fn_pwr_lim_    = load<FnDevU1>("nvmlDeviceGetPowerManagementLimit");
        fn_pwr_def_    = load<FnDevU1>("nvmlDeviceGetPowerManagementDefaultLimit");
        fn_pwr_constr_ = load<FnDevU2Out>("nvmlDeviceGetPowerManagementLimitConstraints");
        fn_clk_        = load<FnDevU2>("nvmlDeviceGetClockInfo");
        fn_max_clk_    = load<FnDevU2>("nvmlDeviceGetMaxClockInfo");
        fn_fan_        = load<FnDevU1>("nvmlDeviceGetFanSpeed");
        fn_thr_        = load<FnDevU64>("nvmlDeviceGetCurrentClocksEventReasons");
        if (!fn_thr_) fn_thr_ = load<FnDevU64>("nvmlDeviceGetCurrentClocksThrottleReasons");

        if (fn_drv_) {
            char buf[96] = {};
            if (fn_drv_(buf, static_cast<unsigned int>(sizeof(buf))) == 0) {
                info_.driver_version = buf;
            }
        }
        bind_device(pci_bus_id);
        return true;
    }

    bool bind_device(const char* pci_bus_id) {
        if (!inited_) return false;
        void* dev = nullptr;
        if (pci_bus_id && pci_bus_id[0] != '\0' && fn_by_pci_) {
            if (fn_by_pci_(pci_bus_id, &dev) != 0) dev = nullptr;
        }
        if (!dev && fn_by_idx_) {
            if (fn_by_idx_(0u, &dev) != 0) dev = nullptr;
        }
        if (!dev) return false;
        dev_ = dev;
        const std::string drv = info_.driver_version;
        info_ = NvmlStaticInfo{};
        info_.driver_version = drv;
        info_.available = true;
        if (fn_name_) {
            char nb[96] = {};
            if (fn_name_(dev_, nb, static_cast<unsigned int>(sizeof(nb))) == 0) info_.gpu_name = nb;
        }
        if (fn_pwr_lim_) fn_pwr_lim_(dev_, &info_.power_limit_mw);
        if (fn_pwr_def_) fn_pwr_def_(dev_, &info_.power_default_mw);
        if (fn_pwr_constr_) {
            unsigned int mn = 0, mx = 0;
            if (fn_pwr_constr_(dev_, &mn, &mx) == 0) {
                info_.power_min_mw = mn;
                info_.power_max_mw = mx;
                info_.power_cap_supported = true;
            }
        }
        if (fn_temp_thr_) {
            fn_temp_thr_(dev_, 0u, &info_.temp_shutdown_c);
            fn_temp_thr_(dev_, 1u, &info_.temp_slowdown_c);
        }
        if (fn_max_clk_) {
            fn_max_clk_(dev_, 0u, &info_.max_gfx_mhz);
            fn_max_clk_(dev_, 1u, &info_.max_sm_mhz);
            fn_max_clk_(dev_, 2u, &info_.max_mem_mhz);
        }
        return true;
    }

    NvmlSample sample() const {
        NvmlSample s{};
        if (!dev_) return s;
        if (fn_temp_ && fn_temp_(dev_, 0u, &s.temp_c) == 0 && s.temp_c > 0u && s.temp_c < 130u) {
            s.temp_ok = true;
        }
        if (fn_pwr_)  fn_pwr_(dev_, &s.power_mw);
        if (fn_clk_) {
            fn_clk_(dev_, 0u, &s.gfx_mhz);
            fn_clk_(dev_, 1u, &s.sm_mhz);
            fn_clk_(dev_, 2u, &s.mem_mhz);
        }
        if (fn_fan_) {
            unsigned int f = 0;
            if (fn_fan_(dev_, &f) == 0) {
                s.fan_pct = f;
                s.has_fan = true;
            }
        }
        if (fn_thr_) {
            unsigned long long r = 0ULL;
            if (fn_thr_(dev_, &r) == 0) s.throttle_raw = static_cast<uint64_t>(r);
        }
        return s;
    }

    const NvmlStaticInfo& info() const { return info_; }
    bool is_loaded() const { return inited_; }

    void shutdown() {
        if (inited_ && fn_shut_) fn_shut_();
        inited_ = false;
        dev_    = nullptr;
        if (dll_) {
            FreeLibrary(dll_);
            dll_ = nullptr;
        }
    }

private:
    using FnInit     = int (*)();
    using FnShut     = int (*)();
    using FnStr      = int (*)(char*, unsigned int);
    using FnByPci    = int (*)(const char*, void**);
    using FnByIdx    = int (*)(unsigned int, void**);
    using FnDevStr   = int (*)(void*, char*, unsigned int);
    using FnDevU1    = int (*)(void*, unsigned int*);
    using FnDevU2    = int (*)(void*, unsigned int, unsigned int*);
    using FnDevU2Out = int (*)(void*, unsigned int*, unsigned int*);
    using FnDevU64   = int (*)(void*, unsigned long long*);

    template <typename T>
    T load(const char* name) {
        return reinterpret_cast<T>(GetProcAddress(dll_, name));
    }

    HMODULE        dll_           = nullptr;
    bool           inited_        = false;
    void*          dev_           = nullptr;
    NvmlStaticInfo info_{};

    FnInit     fn_init_       = nullptr;
    FnShut     fn_shut_       = nullptr;
    FnStr      fn_drv_        = nullptr;
    FnByPci    fn_by_pci_     = nullptr;
    FnByIdx    fn_by_idx_     = nullptr;
    FnDevStr   fn_name_       = nullptr;
    FnDevU2    fn_temp_       = nullptr;
    FnDevU2    fn_temp_thr_   = nullptr;
    FnDevU1    fn_pwr_        = nullptr;
    FnDevU1    fn_pwr_lim_    = nullptr;
    FnDevU1    fn_pwr_def_    = nullptr;
    FnDevU2Out fn_pwr_constr_ = nullptr;
    FnDevU2    fn_clk_        = nullptr;
    FnDevU2    fn_max_clk_    = nullptr;
    FnDevU1    fn_fan_        = nullptr;
    FnDevU64   fn_thr_        = nullptr;
};

} // namespace bmn::bench
