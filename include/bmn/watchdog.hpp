#pragma once

#include "bmn/types.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <string>

namespace bmn {

enum class ThermalAction : uint8_t {
    OK            = 0,
    SOFT_THROTTLE = 1, // GPU >= 82C (sleep 75 ms) or CPU >= 90C
    HARD_ABORT    = 2  // GPU >= 87C or AC power lost
};

struct GpuDeviceInfo {
    int         device_id        = -1;
    std::string name;
    std::string pci_bus_id;
    int         sm_major         = 0;
    int         sm_minor         = 0;
    uint64_t    total_vram_bytes = 0;
    uint64_t    free_vram_bytes  = 0;
};

struct TelemetrySnapshot {
    uint32_t      gpu_temp_c          = 0;
    int32_t       cpu_temp_c          = -1; // -1 if unavailable
    uint32_t      gpu_power_mw        = 0;
    bool          power_cap_supported = false;
    bool          ac_online           = false;
    bool          nvml_active         = false;
    ThermalAction action              = ThermalAction::OK;
    std::string   status_note;
};

struct GuardCheckResult {
    bool        ok = false;
    std::string reason;
};

// Pure deterministic guardrail evaluators (unit-tested without hardware fault injection).
GuardCheckResult evaluate_vram_guard(uint64_t tracked_bytes,
                                     uint64_t request_bytes,
                                     uint64_t free_vram_bytes);

GuardCheckResult evaluate_pinned_guard(uint64_t tracked_bytes,
                                       uint64_t request_bytes);

GuardCheckResult evaluate_ram_guard(uint64_t current_usage_bytes,
                                    uint64_t total_phys_bytes);

GuardCheckResult evaluate_disk_guard(uint64_t free_disk_bytes,
                                     uint64_t tracked_bmn_bytes,
                                     uint64_t pending_write_bytes);

ThermalAction evaluate_thermal_policy(uint32_t gpu_temp_c,
                                      int32_t  cpu_temp_c,
                                      bool     ac_online);

class Watchdog {
public:
    Watchdog() = default;
    ~Watchdog();

    Watchdog(const Watchdog&)            = delete;
    Watchdog& operator=(const Watchdog&) = delete;

    // Step 0 full pre-flight: select RTX 4060 SM 8.9, enforce RAM cap, check AC, disk, NVML.
    GuardCheckResult initialize(const std::wstring& workspace_path = L".");

    // Explicit SM 8.9 GPU selection (never blindly assumes device 0).
    GuardCheckResult select_rtx4060_device();

    // Hardware safety checks.
    GuardCheckResult enforce_host_ram_cap();
    GuardCheckResult check_host_ram_usage() const;
    GuardCheckResult check_ac_power() const;
    GuardCheckResult check_vram_allocation(uint64_t request_bytes) const;
    GuardCheckResult check_pinned_allocation(uint64_t request_bytes) const;
    GuardCheckResult check_disk_for_write(const std::wstring& path,
                                          uint64_t pending_write_bytes) const;

    // Resource footprint accounting.
    void record_vram_alloc(uint64_t bytes)    { tracked_vram_bytes_ += bytes; }
    void record_vram_free(uint64_t bytes);
    void record_pinned_alloc(uint64_t bytes)  { tracked_pinned_bytes_ += bytes; }
    void record_pinned_free(uint64_t bytes);
    void record_disk_write(uint64_t bytes)    { tracked_disk_bytes_ += bytes; }
    void set_tracked_disk_bytes(uint64_t b)   { tracked_disk_bytes_ = b; }

    // NVML 2-second telemetry poller + optional 75 ms cool-down sleep on SOFT_THROTTLE.
    ThermalAction poll_telemetry(bool force = false, bool apply_cooldown = true);
    void set_cpu_temp_provider(std::function<int32_t()> provider);

    const GpuDeviceInfo&     gpu_info()  const { return gpu_info_; }
    const TelemetrySnapshot& telemetry() const { return last_telemetry_; }
    uint64_t tracked_vram_bytes()        const { return tracked_vram_bytes_; }
    uint64_t tracked_pinned_bytes()      const { return tracked_pinned_bytes_; }
    uint64_t tracked_disk_bytes()        const { return tracked_disk_bytes_; }

private:
    GuardCheckResult init_nvml();
    void             shutdown_nvml();

    GpuDeviceInfo     gpu_info_{};
    TelemetrySnapshot last_telemetry_{};

    void*    nvml_device_          = nullptr;
    bool     nvml_initialized_     = false;
    void*    job_handle_           = nullptr;

    uint64_t tracked_vram_bytes_   = 0;
    uint64_t tracked_pinned_bytes_ = 0;
    uint64_t tracked_disk_bytes_   = 0;

    std::function<int32_t()>              cpu_temp_provider_;
    std::chrono::steady_clock::time_point last_poll_time_{};
    bool                                  has_polled_ = false;
};

} // namespace bmn
