#include "bmn/types.hpp"
#include "bmn/watchdog.hpp"
#include "bmn/zstd_io.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

void test_vram_guard() {
    using namespace bmn;
    // Exact 6.5 GiB cap with >= 700 MiB remaining -> OK
    expect(evaluate_vram_guard(0, limits::kMaxVramBytes,
                               limits::kMaxVramBytes + limits::kMinFreeVramBytes).ok,
           "VRAM exact 6.5 GiB + 700 MiB free should pass");
    // 1 byte over 6.5 GiB cap -> FAIL
    expect(!evaluate_vram_guard(0, limits::kMaxVramBytes + 1ULL,
                                limits::kMaxVramBytes + limits::kMinFreeVramBytes + 1024ULL).ok,
           "VRAM 1 byte over 6.5 GiB should fail");
    // Remaining free VRAM 1 byte below 700 MiB -> FAIL
    expect(!evaluate_vram_guard(0, 1024ULL, 1024ULL + limits::kMinFreeVramBytes - 1ULL).ok,
           "VRAM remaining below 700 MiB should fail");
    // Overflow protection
    expect(!evaluate_vram_guard(limits::kMaxVramBytes, 1ULL, 10000000000ULL).ok,
           "VRAM tracked + request exceeding cap should fail");
}

void test_pinned_and_ram_guard() {
    using namespace bmn;
    expect(evaluate_pinned_guard(0, limits::kMaxPinnedHostBytes).ok,
           "Pinned exact 512 MiB should pass");
    expect(!evaluate_pinned_guard(limits::kMaxPinnedHostBytes, 1ULL).ok,
           "Pinned over 512 MiB should fail");

    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    expect(evaluate_ram_guard(limits::kMaxHostRamBytes, 32ULL * kGiB).ok,
           "RAM exact 8.0 GiB on 32 GiB should pass");
    expect(!evaluate_ram_guard(limits::kMaxHostRamBytes + 1ULL, 32ULL * kGiB).ok,
           "RAM over 8.0 GiB on 32 GiB should fail");

    constexpr uint64_t k7GiB = 7ULL * kGiB;
    constexpr uint64_t k7GiBCap = (k7GiB * 3ULL) / 4ULL;
    expect(evaluate_ram_guard(100ULL * 1024ULL * 1024ULL, k7GiB).ok,
           "RAM 100 MiB on 7 GiB VM should pass");
    expect(evaluate_ram_guard(k7GiBCap, k7GiB).ok,
           "RAM exact 75% cap on 7 GiB VM should pass");
    expect(!evaluate_ram_guard(k7GiBCap + 1ULL, k7GiB).ok,
           "RAM over 75% cap on 7 GiB VM should fail");
    expect(!evaluate_ram_guard(100ULL * 1024ULL * 1024ULL, limits::kMinHostRamBytes - 1ULL).ok,
           "System physical RAM below 4.0 GiB should fail");
}

void test_disk_guard() {
    using namespace bmn;
    expect(evaluate_disk_guard(limits::kMinFreeDiskBytes + 1000ULL, 0, 1000ULL).ok,
           "Disk exact 28 GB remaining after write should pass");
    expect(!evaluate_disk_guard(limits::kMinFreeDiskBytes + 999ULL, 0, 1000ULL).ok,
           "Disk below 28 GB remaining after write should fail");
    expect(evaluate_disk_guard(100000000000ULL, limits::kMaxBmnDiskBytes, 0).ok,
           "Disk exact 25 GB BMN footprint should pass");
    expect(!evaluate_disk_guard(100000000000ULL, limits::kMaxBmnDiskBytes, 1ULL).ok,
           "Disk over 25 GB BMN footprint should fail");
}

void test_thermal_policy() {
    using namespace bmn;
    expect(evaluate_thermal_policy(70, 75, true) == ThermalAction::OK,
           "Normal temps + AC online -> OK");
    expect(evaluate_thermal_policy(81, 89, true) == ThermalAction::OK,
           "GPU 81C + CPU 89C + AC online -> OK");
    expect(evaluate_thermal_policy(82, 70, true) == ThermalAction::SOFT_THROTTLE,
           "GPU 82C -> SOFT_THROTTLE");
    expect(evaluate_thermal_policy(86, 70, true) == ThermalAction::SOFT_THROTTLE,
           "GPU 86C -> SOFT_THROTTLE");
    expect(evaluate_thermal_policy(87, 70, true) == ThermalAction::HARD_ABORT,
           "GPU 87C -> HARD_ABORT");
    expect(evaluate_thermal_policy(65, 90, true) == ThermalAction::SOFT_THROTTLE,
           "CPU 90C -> SOFT_THROTTLE");
    expect(evaluate_thermal_policy(50, 50, false) == ThermalAction::HARD_ABORT,
           "AC offline -> HARD_ABORT");
}

void test_types_constants() {
    using namespace bmn;
    CardCounts full{{36, 4, 4, 4, 4}};
    expect(full.total() == 52 && full.courts() == 16 && full.is_full_deck(),
           "CardCounts full 52-card deck invariants");
    expect(static_cast<uint8_t>(Card::BLANK) == 0 &&
           static_cast<uint8_t>(Card::JACK) == 1 &&
           static_cast<uint8_t>(Card::QUEEN) == 2 &&
           static_cast<uint8_t>(Card::KING) == 3 &&
           static_cast<uint8_t>(Card::ACE) == 4,
           "Card enum encoding 0=-, 1=J, 2=Q, 3=K, 4=A");
    expect(T_fast == 4096u && T_max == 1048576u, "T_fast / T_max constants");
}

void test_live_watchdog() {
    bmn::Watchdog wd;
    auto res = wd.initialize(L".");
    expect(res.ok, "Live Watchdog::initialize() should pass on MSI laptop");
    if (!res.ok) {
        std::fprintf(stderr, "  initialize reason: %s\n", res.reason.c_str());
        return;
    }
    expect(wd.gpu_info().sm_major == 8 && wd.gpu_info().sm_minor == 9,
           "Detected GPU must be SM 8.9");
    expect(wd.telemetry().ac_online, "AC power must be online");
    expect(wd.telemetry().nvml_active, "NVML must be active");

    // Verify CPU temp hook triggers SOFT_THROTTLE without sleeping (apply_cooldown=false).
    wd.set_cpu_temp_provider([]() { return 91; });
    auto act = wd.poll_telemetry(true, false);
    expect(act == bmn::ThermalAction::SOFT_THROTTLE,
           "CPU >= 90C hook must return SOFT_THROTTLE");

    // Verify cached poll_telemetry(false, true) inside 2s window still applies 75 ms cooldown.
    const auto t0 = std::chrono::steady_clock::now();
    auto cached_act = wd.poll_telemetry(false, true);
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    expect(cached_act == bmn::ThermalAction::SOFT_THROTTLE,
           "Cached poll during SOFT_THROTTLE must preserve SOFT_THROTTLE");
    expect(elapsed_ms >= 60,
           "Cached poll_telemetry(false, true) must apply 75 ms cooldown per slice");
    wd.set_cpu_temp_provider(nullptr);
}

void test_zstd_atomic_io(bool skip_gpu) {
    using namespace bmn;
    namespace fs = std::filesystem;
    const fs::path tmp_path =
        (skip_gpu ? fs::current_path() : fs::temp_directory_path()) / "bmn_test_zstd_io.zst";

    // Build repetitive structured payload (simulating catalog records).
    std::vector<uint8_t> payload(65536u);
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 7u + (i >> 6)) & 0xFFu);
    }

    Watchdog wd;
    Watchdog* io_wd = &wd;
    if (skip_gpu) {
        std::error_code sp_ec;
        const auto sp = fs::space(tmp_path.parent_path(), sp_ec);
        if (!sp_ec && sp.available < limits::kMinFreeDiskBytes) {
            io_wd = nullptr;
        }
    }

    auto wr = write_zstd_atomic(tmp_path, payload.data(), payload.size(), 4, io_wd);
    expect(wr.ok, "write_zstd_atomic level 4 should succeed");
    expect(wr.bytes_on_disk > 0 && wr.bytes_on_disk < payload.size(),
           "zstd level 4 should compress structured payload");
    if (io_wd != nullptr) {
        expect(wd.tracked_disk_bytes() == wr.bytes_on_disk,
               "Watchdog should track compressed bytes written");
    }

    std::vector<uint8_t> decoded;
    auto rd = read_zstd_file(tmp_path, decoded);
    expect(rd.ok, "read_zstd_file should succeed");
    expect(decoded.size() == payload.size() &&
           std::memcmp(decoded.data(), payload.data(), payload.size()) == 0,
           "zstd round-trip must be bit-exact");

    // Atomic overwrite with empty payload.
    auto wr_empty = write_zstd_atomic(tmp_path, nullptr, 0, 3, io_wd);
    expect(wr_empty.ok, "write_zstd_atomic empty payload overwrite should succeed");
    decoded.assign(10, 0xAA);
    auto rd_empty = read_zstd_file(tmp_path, decoded);
    expect(rd_empty.ok && decoded.empty(), "empty zstd round-trip should yield 0 bytes");

    // Verify disk footprint guardrail blocks writes over 25 GB cap.
    wd.set_tracked_disk_bytes(limits::kMaxBmnDiskBytes);
    auto blocked = write_zstd_atomic(tmp_path, payload.data(), 1024, 4, &wd);
    expect(!blocked.ok, "write_zstd_atomic must abort when BMN 25 GB disk cap is reached");

    std::error_code ec;
    fs::remove(tmp_path, ec);
}

} // namespace

int main(int argc, char** argv) {
    bool skip_gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-gpu") == 0) {
            skip_gpu = true;
        }
    }

    test_vram_guard();
    test_pinned_and_ram_guard();
    test_disk_guard();
    test_thermal_policy();
    test_types_constants();
    if (!skip_gpu) {
        test_live_watchdog();
    }
    test_zstd_atomic_io(skip_gpu);

    if (g_failures == 0) {
        std::printf("[TEST_WATCHDOG] ALL TESTS PASSED%s.\n", skip_gpu ? " (--no-gpu)" : "");
        return 0;
    }
    std::fprintf(stderr, "[TEST_WATCHDOG] %d FAILURE(S).\n", g_failures);
    return 1;
}
