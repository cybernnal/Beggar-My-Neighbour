#include "bmn/watchdog.hpp"

#include <cuda_runtime.h>
#include <nvml.h>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>

#include <thread>

namespace bmn {

GuardCheckResult evaluate_vram_guard(uint64_t tracked_bytes,
                                     uint64_t request_bytes,
                                     uint64_t free_vram_bytes) {
    if (request_bytes > limits::kMaxVramBytes ||
        tracked_bytes > limits::kMaxVramBytes - request_bytes) {
        return {false, "VRAM cap exceeded (limit 6.5 GiB)"};
    }
    if (free_vram_bytes < request_bytes ||
        (free_vram_bytes - request_bytes) < limits::kMinFreeVramBytes) {
        return {false, "Remaining free VRAM below 700 MiB safety floor"};
    }
    return {true, "VRAM within Path B guardrails"};
}

GuardCheckResult evaluate_pinned_guard(uint64_t tracked_bytes, uint64_t request_bytes) {
    if (request_bytes > limits::kMaxPinnedHostBytes ||
        tracked_bytes > limits::kMaxPinnedHostBytes - request_bytes) {
        return {false, "Pinned host staging cap exceeded (limit 512 MiB)"};
    }
    return {true, "Pinned host memory within 512 MiB cap"};
}

static uint64_t effective_ram_cap(uint64_t total_phys_bytes) {
    return (total_phys_bytes >= limits::kMaxHostRamBytes) ? limits::kMaxHostRamBytes : (total_phys_bytes * 3ULL) / 4ULL;
}

GuardCheckResult evaluate_ram_guard(uint64_t current_usage_bytes, uint64_t total_phys_bytes) {
    if (total_phys_bytes < limits::kMinHostRamBytes) return {false, "System physical RAM below 4.0 GiB minimum"};
    if (current_usage_bytes > effective_ram_cap(total_phys_bytes)) {
        return {false, "Host RAM working set exceeded effective 8.0 GiB cap"};
    }
    return {true, "Host RAM within 8.0 GiB cap"};
}

GuardCheckResult evaluate_disk_guard(uint64_t free_disk_bytes,
                                     uint64_t tracked_bmn_bytes,
                                     uint64_t pending_write_bytes) {
    if (pending_write_bytes > limits::kMaxBmnDiskBytes ||
        tracked_bmn_bytes > limits::kMaxBmnDiskBytes - pending_write_bytes) {
        return {false, "BMN total disk footprint cap exceeded (limit 25 GB)"};
    }
    if (free_disk_bytes < pending_write_bytes ||
        (free_disk_bytes - pending_write_bytes) < limits::kMinFreeDiskBytes) {
        return {false, "Free disk space below 28 GB hard abort threshold"};
    }
    return {true, "Disk free space and BMN footprint within guardrails"};
}

ThermalAction evaluate_thermal_policy(uint32_t gpu_temp_c, int32_t cpu_temp_c, bool ac_online) {
    if (!ac_online || gpu_temp_c >= limits::kGpuHardAbortC) {
        return ThermalAction::HARD_ABORT;
    }
    if (gpu_temp_c >= limits::kGpuSoftThrottleC ||
        (cpu_temp_c >= 0 && static_cast<uint32_t>(cpu_temp_c) >= limits::kCpuSoftThrottleC)) {
        return ThermalAction::SOFT_THROTTLE;
    }
    return ThermalAction::OK;
}

Watchdog::~Watchdog() {
    shutdown_nvml();
    if (job_handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(job_handle_));
        job_handle_ = nullptr;
    }
}

void Watchdog::record_vram_free(uint64_t bytes) {
    tracked_vram_bytes_ = (bytes >= tracked_vram_bytes_) ? 0 : (tracked_vram_bytes_ - bytes);
}

void Watchdog::record_pinned_free(uint64_t bytes) {
    tracked_pinned_bytes_ = (bytes >= tracked_pinned_bytes_) ? 0 : (tracked_pinned_bytes_ - bytes);
}

void Watchdog::set_cpu_temp_provider(std::function<int32_t()> provider) {
    cpu_temp_provider_ = std::move(provider);
}

GuardCheckResult Watchdog::select_rtx4060_device() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        return {false, std::string("cudaGetDeviceCount failed: ") + cudaGetErrorString(err)};
    }
    int chosen = -1;
    cudaDeviceProp chosen_prop{};
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess && prop.major == 8 && prop.minor == 9) {
            if (chosen < 0 || std::string(prop.name).find("4060") != std::string::npos) {
                chosen = i;
                chosen_prop = prop;
            }
        }
    }
    if (chosen < 0) return {false, "No NVIDIA SM 8.9 (RTX 4060) CUDA device found"};

    err = cudaSetDevice(chosen);
    if (err != cudaSuccess) {
        return {false, std::string("cudaSetDevice failed: ") + cudaGetErrorString(err)};
    }
    size_t free_b = 0, total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) {
        return {false, std::string("cudaMemGetInfo failed: ") + cudaGetErrorString(err)};
    }
    char bus_id[32] = {};
    cudaDeviceGetPCIBusId(bus_id, static_cast<int>(sizeof(bus_id)), chosen);

    gpu_info_.device_id        = chosen;
    gpu_info_.name             = chosen_prop.name;
    gpu_info_.pci_bus_id       = bus_id;
    gpu_info_.sm_major         = chosen_prop.major;
    gpu_info_.sm_minor         = chosen_prop.minor;
    gpu_info_.total_vram_bytes = static_cast<uint64_t>(total_b);
    gpu_info_.free_vram_bytes  = static_cast<uint64_t>(free_b);
    return evaluate_vram_guard(tracked_vram_bytes_, 0, gpu_info_.free_vram_bytes);
}

GuardCheckResult Watchdog::enforce_host_ram_cap() {
    if (auto r = check_host_ram_usage(); !r.ok) return r;

    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    const uint64_t eff_cap = effective_ram_cap(
        GlobalMemoryStatusEx(&mem) ? static_cast<uint64_t>(mem.ullTotalPhys)
                                   : limits::kMaxHostRamBytes);

    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job != nullptr) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        info.ProcessMemoryLimit = static_cast<SIZE_T>(eff_cap);
        if (SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info, sizeof(info)) &&
            AssignProcessToJobObject(job, GetCurrentProcess())) {
            job_handle_ = job;
        } else {
            CloseHandle(job);
        }
    }
    SetProcessWorkingSetSizeEx(GetCurrentProcess(),
                               static_cast<SIZE_T>(64ULL * 1024ULL * 1024ULL),
                               static_cast<SIZE_T>(eff_cap),
                               QUOTA_LIMITS_HARDWS_MAX_DISABLE);
    return {true, "Host RAM 8.0 GiB guardrail armed"};
}

GuardCheckResult Watchdog::check_host_ram_usage() const {
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (!GlobalMemoryStatusEx(&mem)) return {false, "GlobalMemoryStatusEx failed"};

    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(),
                              reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),
                              sizeof(pmc))) {
        return {false, "GetProcessMemoryInfo failed"};
    }
    return evaluate_ram_guard(static_cast<uint64_t>(pmc.WorkingSetSize),
                              static_cast<uint64_t>(mem.ullTotalPhys));
}

GuardCheckResult Watchdog::check_ac_power() const {
    SYSTEM_POWER_STATUS pwr{};
    if (!GetSystemPowerStatus(&pwr)) return {false, "GetSystemPowerStatus failed"};
    if (pwr.ACLineStatus != 1) return {false, "AC power offline (mandatory for Path B GPU runs)"};
    return {true, "AC power online"};
}

GuardCheckResult Watchdog::check_vram_allocation(uint64_t request_bytes) const {
    size_t free_b = 0, total_b = 0;
    cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) {
        return {false, std::string("cudaMemGetInfo failed: ") + cudaGetErrorString(err)};
    }
    return evaluate_vram_guard(tracked_vram_bytes_, request_bytes, static_cast<uint64_t>(free_b));
}

GuardCheckResult Watchdog::check_pinned_allocation(uint64_t request_bytes) const {
    return evaluate_pinned_guard(tracked_pinned_bytes_, request_bytes);
}

GuardCheckResult Watchdog::check_disk_for_write(const std::wstring& path,
                                                uint64_t pending_write_bytes) const {
    ULARGE_INTEGER free_avail{}, total_bytes{}, total_free{};
    if (!GetDiskFreeSpaceExW(path.c_str(), &free_avail, &total_bytes, &total_free)) {
        return {false, "GetDiskFreeSpaceExW failed"};
    }
    return evaluate_disk_guard(free_avail.QuadPart, tracked_disk_bytes_, pending_write_bytes);
}

GuardCheckResult Watchdog::init_nvml() {
    nvmlReturn_t r = nvmlInit_v2();
    if (r != NVML_SUCCESS) {
        return {false, std::string("nvmlInit_v2 failed: ") + nvmlErrorString(r)};
    }
    nvml_initialized_ = true;

    nvmlDevice_t dev = nullptr;
    r = gpu_info_.pci_bus_id.empty()
            ? NVML_ERROR_INVALID_ARGUMENT
            : nvmlDeviceGetHandleByPciBusId_v2(gpu_info_.pci_bus_id.c_str(), &dev);
    if (r != NVML_SUCCESS) r = nvmlDeviceGetHandleByIndex_v2(0, &dev);
    if (r != NVML_SUCCESS) {
        return {false, std::string("nvmlDeviceGetHandle failed: ") + nvmlErrorString(r)};
    }
    nvml_device_ = dev;

    // Probe power limit; gracefully skip NVML_ERROR_NOT_SUPPORTED on 45W laptop VBIOS.
    unsigned int min_lim = 0, max_lim = 0;
    nvmlReturn_t pr = nvmlDeviceGetPowerManagementLimitConstraints(dev, &min_lim, &max_lim);
    if (pr == NVML_SUCCESS) {
        last_telemetry_.power_cap_supported = true;
        last_telemetry_.status_note = "NVML power cap supported";
    } else if (pr == NVML_ERROR_NOT_SUPPORTED || pr == NVML_ERROR_NO_PERMISSION) {
        last_telemetry_.power_cap_supported = false;
        last_telemetry_.status_note = "NVML power cap unsupported on 45W VBIOS (skipped gracefully)";
    } else {
        last_telemetry_.power_cap_supported = false;
        last_telemetry_.status_note = std::string("NVML power cap probe: ") + nvmlErrorString(pr);
    }
    last_telemetry_.nvml_active = true;
    return {true, last_telemetry_.status_note};
}

void Watchdog::shutdown_nvml() {
    if (nvml_initialized_) {
        nvmlShutdown();
        nvml_initialized_ = false;
        nvml_device_ = nullptr;
    }
}

ThermalAction Watchdog::poll_telemetry(bool force, bool apply_cooldown) {
    const auto now = std::chrono::steady_clock::now();
    bool need_refresh = force || !has_polled_;
    if (!need_refresh) {
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            now - last_poll_time_).count();
        need_refresh = (ms >= static_cast<long long>(limits::kNvmlPollIntervalMs));
    }
    if (need_refresh) {
        last_poll_time_ = now;
        has_polled_ = true;

        last_telemetry_.ac_online = check_ac_power().ok;
        if (nvml_device_ != nullptr) {
            auto dev = static_cast<nvmlDevice_t>(nvml_device_);
            unsigned int temp = 0, power_mw = 0;
#pragma warning(suppress : 4996)
            if (nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &temp) == NVML_SUCCESS) {
                last_telemetry_.gpu_temp_c = temp;
            }
            if (nvmlDeviceGetPowerUsage(dev, &power_mw) == NVML_SUCCESS) {
                last_telemetry_.gpu_power_mw = power_mw;
            }
        }
        last_telemetry_.cpu_temp_c = cpu_temp_provider_ ? cpu_temp_provider_() : -1;
        last_telemetry_.action = evaluate_thermal_policy(
            last_telemetry_.gpu_temp_c, last_telemetry_.cpu_temp_c, last_telemetry_.ac_online);
    }

    if (apply_cooldown && last_telemetry_.action == ThermalAction::SOFT_THROTTLE) {
        std::this_thread::sleep_for(std::chrono::milliseconds(limits::kGpuCooldownMs));
    }
    return last_telemetry_.action;
}

GuardCheckResult Watchdog::initialize(const std::wstring& workspace_path) {
    if (auto r = check_ac_power(); !r.ok) return r;
    if (auto r = enforce_host_ram_cap(); !r.ok) return r;
    if (auto r = check_disk_for_write(workspace_path, 0); !r.ok) return r;
    if (auto r = select_rtx4060_device(); !r.ok) return r;
    if (auto r = init_nvml(); !r.ok) return r;
    if (poll_telemetry(true, false) == ThermalAction::HARD_ABORT) {
        return {false, "Initial thermal/AC pre-flight triggered HARD_ABORT"};
    }
    return {true, "All Path B pre-flight guardrails PASSED"};
}

} // namespace bmn
