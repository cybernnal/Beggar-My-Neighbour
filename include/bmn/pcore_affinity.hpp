#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace bmn {

struct PCoreTopology {
    std::vector<uint32_t> physical_pcore_ids; // 1 logical CPU set ID per physical P-core
    std::vector<uint32_t> all_pcore_ids;      // All logical CPU set IDs on P-cores (excl. E-cores)
    std::vector<uint32_t> ecore_ids;          // Excluded lower-efficiency CPU set IDs
    uint8_t               max_efficiency = 0u;
    uint32_t              total_logical  = 0u;

    uint32_t recommended_threads() const {
        if (!physical_pcore_ids.empty()) {
            return static_cast<uint32_t>(std::min<size_t>(physical_pcore_ids.size(), 8u));
        }
        return 1u;
    }

    bool is_hybrid() const {
        return !ecore_ids.empty() && !all_pcore_ids.empty();
    }
};

inline PCoreTopology detect_pcore_topology() {
    PCoreTopology topo{};
#if defined(_WIN32)
    ULONG bytes = 0u;
    const HANDLE proc = GetCurrentProcess();
    GetSystemCpuSetInformation(nullptr, 0u, &bytes, proc, 0u);
    if (bytes == 0u) return topo;

    std::vector<uint8_t> buf(bytes);
    if (!GetSystemCpuSetInformation(
            reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data()), bytes, &bytes, proc, 0u)) {
        return topo;
    }

    struct Entry {
        uint32_t id;
        uint16_t group;
        uint8_t  core_index;
        uint8_t  efficiency;
    };
    std::vector<Entry> entries;
    ULONG offset = 0u;
    while (offset + sizeof(ULONG) <= bytes) {
        const auto* info =
            reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buf.data() + offset);
        if (info->Size == 0u || offset + info->Size > bytes) break;
        if (info->Type == CpuSetInformation) {
            const auto& cs = info->CpuSet;
            entries.push_back(Entry{cs.Id, cs.Group, cs.CoreIndex, cs.EfficiencyClass});
            if (cs.EfficiencyClass > topo.max_efficiency) {
                topo.max_efficiency = cs.EfficiencyClass;
            }
        }
        offset += info->Size;
    }

    topo.total_logical = static_cast<uint32_t>(entries.size());
    std::vector<std::pair<uint16_t, uint8_t>> seen_cores;
    for (const Entry& e : entries) {
        if (e.efficiency == topo.max_efficiency) {
            topo.all_pcore_ids.push_back(e.id);
            const std::pair<uint16_t, uint8_t> key{e.group, e.core_index};
            if (std::find(seen_cores.begin(), seen_cores.end(), key) == seen_cores.end()) {
                seen_cores.push_back(key);
                topo.physical_pcore_ids.push_back(e.id);
            }
        } else {
            topo.ecore_ids.push_back(e.id);
        }
    }
#endif
    return topo;
}

// Clamp requested host search workers to the recommended 1..8 range inside the P-core pool.
inline uint32_t clamp_pcore_workers(const PCoreTopology& topo, uint32_t requested = 0u) {
    const uint32_t max_p = topo.all_pcore_ids.empty()
                               ? 1u
                               : static_cast<uint32_t>(std::min<size_t>(topo.all_pcore_ids.size(), 8u));
    if (requested == 0u) return topo.recommended_threads();
    return std::max<uint32_t>(1u, std::min<uint32_t>(requested, max_p));
}

// Pin the calling thread strictly to P-core CPU set(s), excluding all E-cores.
// When total_threads <= physical P-core count (e.g. 6 on i7-13620H), binds each worker
// to its dedicated physical P-core to avoid SMT Port-1 tzcnt/lzcnt/popcnt contention.
inline bool pin_current_thread_to_pcore(const PCoreTopology& topo,
                                        uint32_t worker_index,
                                        uint32_t total_threads) {
#if defined(_WIN32)
    if (topo.all_pcore_ids.empty()) return false;
    const HANDLE th = GetCurrentThread();
    if (total_threads <= topo.physical_pcore_ids.size() &&
        worker_index < topo.physical_pcore_ids.size()) {
        ULONG id = topo.physical_pcore_ids[worker_index];
        return SetThreadSelectedCpuSets(th, &id, 1u) != FALSE;
    }
    return SetThreadSelectedCpuSets(
               th,
               reinterpret_cast<const ULONG*>(topo.all_pcore_ids.data()),
               static_cast<ULONG>(topo.all_pcore_ids.size())) != FALSE;
#else
    (void)topo;
    (void)worker_index;
    (void)total_threads;
    return false;
#endif
}

inline bool pin_current_thread_to_all_pcores(const PCoreTopology& topo) {
#if defined(_WIN32)
    if (topo.all_pcore_ids.empty()) return false;
    return SetThreadSelectedCpuSets(
               GetCurrentThread(),
               reinterpret_cast<const ULONG*>(topo.all_pcore_ids.data()),
               static_cast<ULONG>(topo.all_pcore_ids.size())) != FALSE;
#else
    (void)topo;
    return false;
#endif
}

} // namespace bmn
