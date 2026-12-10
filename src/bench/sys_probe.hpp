#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace bmn::bench {

inline constexpr uint32_t kMaxBenchThreads = 32u;

struct CpuIsaFlags {
    bool popcnt = false;
    bool avx2   = false;
    bool bmi1   = false;
    bool bmi2   = false;
    bool lzcnt  = false;

    bool bitboard_supported() const { return popcnt && bmi1 && lzcnt; }
};

struct CpuTopology {
    uint32_t              logical_count    = 0u;
    uint32_t              phys_p_count     = 0u;
    uint32_t              all_p_count      = 0u;
    uint32_t              ecore_count      = 0u;
    uint8_t               max_efficiency   = 0u;
    bool                  is_hybrid        = false;
    std::vector<uint32_t> phys_p_ids; // 1 logical ID per physical P-core (or all phys cores on AMD)
    std::vector<uint32_t> all_p_ids;  // All SMT IDs on P-cores (excluding E-cores on Intel Hybrid)
    std::vector<uint32_t> ecore_ids;
};

struct SysInfo {
    uint32_t    os_major        = 0u;
    uint32_t    os_minor        = 0u;
    uint32_t    os_build        = 0u;
    std::string cpu_vendor;
    std::string cpu_brand;
    CpuIsaFlags isa{};
    CpuTopology topo{};
    uint64_t    total_ram_bytes = 0ULL;
    uint64_t    avail_ram_bytes = 0ULL;
    uint64_t    free_disk_bytes = 0ULL;
    uint64_t    total_disk_bytes = 0ULL;
    bool        is_desktop      = false; // BatteryFlag == 128 (no battery)
    bool        ac_online       = false;
    uint8_t     battery_pct     = 255u;  // 255 = unknown/no battery
};

inline std::string trim_spaces(std::string s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\0')) s.pop_back();
    return s;
}

inline void probe_os_version(SysInfo& out) {
    struct RtlOsVerInfoW {
        ULONG dwOSVersionInfoSize;
        ULONG dwMajorVersion;
        ULONG dwMinorVersion;
        ULONG dwBuildNumber;
        ULONG dwPlatformId;
        WCHAR szCSDVersion[128];
    };
    using RtlGetVersionFn = LONG(WINAPI*)(RtlOsVerInfoW*);
    HMODULE ntdll = GetModuleHandleA("ntdll.dll");
    if (!ntdll) return;
    auto fn = reinterpret_cast<RtlGetVersionFn>(GetProcAddress(ntdll, "RtlGetVersion"));
    if (!fn) return;
    RtlOsVerInfoW vi{};
    vi.dwOSVersionInfoSize = sizeof(vi);
    if (fn(&vi) == 0) {
        out.os_major = static_cast<uint32_t>(vi.dwMajorVersion);
        out.os_minor = static_cast<uint32_t>(vi.dwMinorVersion);
        out.os_build = static_cast<uint32_t>(vi.dwBuildNumber);
    }
}

inline void probe_cpu_brand_and_isa(SysInfo& out) {
    int regs[4] = {};
    __cpuid(regs, 0);
    const int max_leaf = regs[0];
    char vendor[13] = {};
    std::memcpy(vendor + 0, &regs[1], 4);
    std::memcpy(vendor + 4, &regs[3], 4);
    std::memcpy(vendor + 8, &regs[2], 4);
    out.cpu_vendor = trim_spaces(vendor);

    if (max_leaf >= 1) {
        __cpuid(regs, 1);
        out.isa.popcnt = ((static_cast<uint32_t>(regs[2]) >> 23u) & 1u) != 0u;
    }
    if (max_leaf >= 7) {
        __cpuidex(regs, 7, 0);
        const uint32_t ebx = static_cast<uint32_t>(regs[1]);
        out.isa.bmi1 = ((ebx >> 3u) & 1u) != 0u;
        out.isa.avx2 = ((ebx >> 5u) & 1u) != 0u;
        out.isa.bmi2 = ((ebx >> 8u) & 1u) != 0u;
    }

    __cpuid(regs, static_cast<int>(0x80000000u));
    const uint32_t max_ext = static_cast<uint32_t>(regs[0]);
    if (max_ext >= 0x80000001u) {
        __cpuid(regs, static_cast<int>(0x80000001u));
        out.isa.lzcnt = ((static_cast<uint32_t>(regs[2]) >> 5u) & 1u) != 0u;
    }
    if (max_ext >= 0x80000004u) {
        char brand[49] = {};
        for (uint32_t i = 0u; i < 3u; ++i) {
            __cpuid(regs, static_cast<int>(0x80000002u + i));
            std::memcpy(brand + i * 16u, regs, 16u);
        }
        out.cpu_brand = trim_spaces(brand);
    }
}

inline CpuTopology probe_cpu_topology() {
    CpuTopology t{};
    ULONG len = 0;
    GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0);
    if (len == 0) {
        const uint32_t hw = std::max(1u, std::min(kMaxBenchThreads, std::thread::hardware_concurrency()));
        t.logical_count = hw;
        t.phys_p_count  = hw;
        t.all_p_count   = hw;
        return t;
    }

    std::vector<uint8_t> buf(len);
    if (!GetSystemCpuSetInformation(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data()),
                                    len, &len, GetCurrentProcess(), 0)) {
        const uint32_t hw = std::max(1u, std::min(kMaxBenchThreads, std::thread::hardware_concurrency()));
        t.logical_count = hw;
        t.phys_p_count  = hw;
        t.all_p_count   = hw;
        return t;
    }

    struct RawCpu {
        uint32_t id;
        uint16_t group;
        uint8_t  core;
        uint8_t  eff;
    };
    std::vector<RawCpu> cpus;
    size_t off = 0;
    while (off + sizeof(DWORD) * 2 <= len) {
        const auto* info = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buf.data() + off);
        if (info->Size == 0) break;
        if (info->Type == CpuSetInformation) {
            const auto& cs = info->CpuSet;
            cpus.push_back({static_cast<uint32_t>(cs.Id),
                            static_cast<uint16_t>(cs.Group),
                            static_cast<uint8_t>(cs.CoreIndex),
                            static_cast<uint8_t>(cs.EfficiencyClass)});
            if (cs.EfficiencyClass > t.max_efficiency) {
                t.max_efficiency = static_cast<uint8_t>(cs.EfficiencyClass);
            }
        }
        off += info->Size;
    }

    t.logical_count = static_cast<uint32_t>(cpus.size());
    t.is_hybrid     = (t.max_efficiency > 0u);

    std::set<std::pair<uint16_t, uint8_t>> seen_phys;
    for (const RawCpu& c : cpus) {
        if (!t.is_hybrid || c.eff == t.max_efficiency) {
            if (t.all_p_ids.size() < kMaxBenchThreads) {
                t.all_p_ids.push_back(c.id);
            }
            if (seen_phys.insert({c.group, c.core}).second &&
                t.phys_p_ids.size() < kMaxBenchThreads) {
                t.phys_p_ids.push_back(c.id);
            }
        } else {
            t.ecore_ids.push_back(c.id);
        }
    }

    t.phys_p_count = static_cast<uint32_t>(t.phys_p_ids.size());
    t.all_p_count  = static_cast<uint32_t>(t.all_p_ids.size());
    t.ecore_count  = static_cast<uint32_t>(t.ecore_ids.size());
    return t;
}

inline bool pin_bench_thread(uint32_t cpu_set_id) {
    if (cpu_set_id == 0u) return false;
    ULONG id = static_cast<ULONG>(cpu_set_id);
    return SetThreadSelectedCpuSets(GetCurrentThread(), &id, 1) != FALSE;
}

inline SysInfo probe_system_info() {
    SysInfo info{};
    probe_os_version(info);
    probe_cpu_brand_and_isa(info);
    info.topo = probe_cpu_topology();

    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (GlobalMemoryStatusEx(&mem)) {
        info.total_ram_bytes = static_cast<uint64_t>(mem.ullTotalPhys);
        info.avail_ram_bytes = static_cast<uint64_t>(mem.ullAvailPhys);
    }

    SYSTEM_POWER_STATUS pwr{};
    if (GetSystemPowerStatus(&pwr)) {
        info.is_desktop  = (pwr.BatteryFlag == 128u);
        info.ac_online   = info.is_desktop || (pwr.ACLineStatus == 1u);
        info.battery_pct = pwr.BatteryLifePercent;
    }

    ULARGE_INTEGER free_avail{}, total_b{}, total_free{};
    if (GetDiskFreeSpaceExW(L".", &free_avail, &total_b, &total_free)) {
        info.free_disk_bytes  = free_avail.QuadPart;
        info.total_disk_bytes = total_b.QuadPart;
    }
    return info;
}

} // namespace bmn::bench
