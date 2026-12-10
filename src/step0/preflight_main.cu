#include "bmn/types.hpp"
#include "bmn/watchdog.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

__global__ void __launch_bounds__(256, 6)
sm89_smoke_kernel(uint32_t* out, uint32_t n, uint32_t iters) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    uint32_t x = tid * 2654435761u + 0x9E3779B9u;
    for (uint32_t i = 0; i < iters; ++i) {
        // Exercise SM 8.9 INT32 + UB-free __ffs primitives used in BMN engines.
        const uint32_t tz = static_cast<uint32_t>(__ffs(static_cast<int>(x))) - 1u;
        x = (x ^ (x >> 13)) + (tz & 31u) + 1u;
        x ^= (x << 7);
    }
    out[tid] = x;
}

uint32_t host_smoke_ref(uint32_t tid, uint32_t iters) {
    uint32_t x = tid * 2654435761u + 0x9E3779B9u;
    for (uint32_t i = 0; i < iters; ++i) {
        uint32_t tz = 0xFFFFFFFFu;
        if (x != 0u) {
            uint32_t tmp = x;
            tz = 0u;
            while ((tmp & 1u) == 0u) {
                tmp >>= 1u;
                ++tz;
            }
        }
        x = (x ^ (x >> 13)) + (tz & 31u) + 1u;
        x ^= (x << 7);
    }
    return x;
}

} // namespace

int main() {
    bmn::Watchdog wd;
    auto init = wd.initialize(L".");
    if (!init.ok) {
        std::fprintf(stderr, "[PREFLIGHT] FAIL: %s\n", init.reason.c_str());
        return 1;
    }

    const auto& gpu = wd.gpu_info();
    const auto& tel = wd.telemetry();
    std::printf("[PREFLIGHT] GPU #%d: %s (SM %d.%d, PCI %s)\n",
                gpu.device_id, gpu.name.c_str(), gpu.sm_major, gpu.sm_minor,
                gpu.pci_bus_id.c_str());
    std::printf("[PREFLIGHT] VRAM: %.2f GiB free / %.2f GiB total\n",
                static_cast<double>(gpu.free_vram_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(gpu.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0));
    std::printf("[PREFLIGHT] NVML: temp=%u C, power=%.2f W, AC=%s (%s)\n",
                tel.gpu_temp_c,
                static_cast<double>(tel.gpu_power_mw) / 1000.0,
                tel.ac_online ? "ONLINE" : "OFFLINE",
                tel.status_note.c_str());

    constexpr uint32_t kN = 65536u;
    constexpr uint32_t kIters = 256u;
    const size_t bytes = static_cast<size_t>(kN) * sizeof(uint32_t);

    auto vram_ok = wd.check_vram_allocation(bytes);
    if (!vram_ok.ok) {
        std::fprintf(stderr, "[PREFLIGHT] VRAM guard FAIL: %s\n", vram_ok.reason.c_str());
        return 1;
    }

    uint32_t* d_out = nullptr;
    if (cudaMalloc(&d_out, bytes) != cudaSuccess) {
        std::fprintf(stderr, "[PREFLIGHT] cudaMalloc failed\n");
        return 1;
    }
    wd.record_vram_alloc(bytes);

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    const uint32_t block = 256u;
    const uint32_t grid  = (kN + block - 1u) / block;

    cudaEventRecord(ev_start);
    sm89_smoke_kernel<<<grid, block>>>(d_out, kN, kIters);
    cudaEventRecord(ev_stop);
    cudaError_t err = cudaEventSynchronize(ev_stop);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[PREFLIGHT] Kernel failed: %s\n", cudaGetErrorString(err));
        cudaFree(d_out);
        return 1;
    }

    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop);

    std::vector<uint32_t> h_out(kN, 0u);
    if (cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "[PREFLIGHT] cudaMemcpy failed\n");
        cudaFree(d_out);
        return 1;
    }

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaFree(d_out);
    wd.record_vram_free(bytes);

    for (uint32_t i = 0; i < kN; ++i) {
        const uint32_t expected = host_smoke_ref(i, kIters);
        if (h_out[i] != expected) {
            std::fprintf(stderr, "[PREFLIGHT] Mismatch at %u: got 0x%08X expected 0x%08X\n",
                         i, h_out[i], expected);
            return 1;
        }
    }

    if (elapsed_ms >= static_cast<float>(bmn::limits::kTdrSliceMaxMs)) {
        std::fprintf(stderr, "[PREFLIGHT] Smoke kernel %.3f ms exceeded TDR slice max %u ms\n",
                     elapsed_ms, bmn::limits::kTdrSliceMaxMs);
        return 1;
    }

    const auto post_act = wd.poll_telemetry(true, false);
    if (post_act == bmn::ThermalAction::HARD_ABORT) {
        std::fprintf(stderr, "[PREFLIGHT] Post-kernel telemetry triggered HARD_ABORT\n");
        return 1;
    }

    std::printf("[PREFLIGHT] SM 8.9 smoke kernel verified (%u threads, %.3f ms < %u ms TDR bound).\n",
                kN, elapsed_ms, bmn::limits::kTdrSliceMaxMs);
    std::printf("[PREFLIGHT] PASS.\n");
    return 0;
}
