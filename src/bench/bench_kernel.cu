#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <string>

#include "bench_kernel.hpp"
#include "bench_kernel_dev.cuh"

namespace bmn::bench {

struct BenchGpuImpl {
    uint64_t *d_gen_mask = nullptr, *d_gen_rng = nullptr;
    uint32_t *d_gen_vals = nullptr, *d_hit_count = nullptr, *d_slow_count = nullptr;
    unsigned long long *d_cursor = nullptr, *d_evals_done = nullptr, *d_stats = nullptr;
    BenchHit *d_hits = nullptr, *d_slow = nullptr, *h_hits = nullptr, *h_slow = nullptr;
    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
};

namespace {

int query_attr(cudaDeviceAttr attr, int dev) {
    int val = 0;
    return (cudaDeviceGetAttribute(&val, attr, dev) == cudaSuccess) ? val : 0;
}

bool is_better_gpu(const BenchGpuSummary& cand, const BenchGpuSummary& cur) {
    if (cand.integrated != cur.integrated) return !cand.integrated;
    const uint64_t sc = static_cast<uint64_t>(std::max(1, cand.sm_count)) * static_cast<uint64_t>(cand.clock_khz > 0 ? cand.clock_khz : 1000000);
    const uint64_t sb = static_cast<uint64_t>(std::max(1, cur.sm_count)) * static_cast<uint64_t>(cur.clock_khz > 0 ? cur.clock_khz : 1000000);
    if (sc != sb) return sc > sb;
    const int cc = cand.sm_major * 100 + cand.sm_minor, cb = cur.sm_major * 100 + cur.sm_minor;
    return (cc != cb) ? (cc > cb) : (cand.vram_total_bytes > cur.vram_total_bytes);
}

template <class Fn>
void for_each_stream_kernel(Fn&& fn) {
    fn(detail::bench_stream_kernel<false, 2u>); fn(detail::bench_stream_kernel<false, 4u>);
    fn(detail::bench_stream_kernel<false, 6u>); fn(detail::bench_stream_kernel<false, 8u>);
    fn(detail::bench_stream_kernel<true,  2u>); fn(detail::bench_stream_kernel<true,  4u>);
    fn(detail::bench_stream_kernel<true,  6u>); fn(detail::bench_stream_kernel<true,  8u>);
}

template <bool kStats>
void launch_stream_q(uint32_t blocks, const detail::BenchSliceCfg& cfg, uint32_t q) {
    switch (q) {
        case 2u: detail::bench_stream_kernel<kStats, 2u><<<blocks, kBenchBlockThreads>>>(cfg); break;
        case 4u: detail::bench_stream_kernel<kStats, 4u><<<blocks, kBenchBlockThreads>>>(cfg); break;
        case 6u: detail::bench_stream_kernel<kStats, 6u><<<blocks, kBenchBlockThreads>>>(cfg); break;
        default: detail::bench_stream_kernel<kStats, 8u><<<blocks, kBenchBlockThreads>>>(cfg); break;
    }
}

bool configure_occupancy(BenchGpuInfo& info, std::string& err) {
    cudaFuncAttributes fattr{};
    const cudaError_t aerr = cudaFuncGetAttributes(&fattr, detail::bench_stream_kernel<false, kBenchQuantum>);
    if (aerr != cudaSuccess) { err = format_cuda_error(static_cast<int>(aerr), "cudaFuncGetAttributes"); return false; }
    info.kernel_regs = fattr.numRegs;
    info.kernel_shared_bytes = static_cast<uint32_t>(fattr.sharedSizeBytes); info.kernel_local_bytes = static_cast<uint32_t>(fattr.localSizeBytes);
    auto set_carve = [](int pct) {
        for_each_stream_kernel([pct](auto k) { cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, pct); });
    };
    auto min_occ = [](int& min_b, cudaError_t& first_err) {
        min_b = 1000; first_err = cudaSuccess;
        for_each_stream_kernel([&](auto k) {
            int b = 0;
            const cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, k, static_cast<int>(kBenchBlockThreads), 0);
            if (e != cudaSuccess) { if (first_err == cudaSuccess) first_err = e; }
            else if (b < min_b) min_b = b;
        });
    };
    int carveout = 60, cur_min = 0; cudaError_t oerr = cudaSuccess;
    set_carve(carveout); min_occ(cur_min, oerr);
    if (oerr != cudaSuccess) { err = format_cuda_error(static_cast<int>(oerr), "cudaOccupancyMaxActiveBlocks"); return false; }
    if (cur_min < 6 && info.selected.sm_major >= 8) {
        int alt_min = 0; cudaError_t oerr2 = cudaSuccess;
        set_carve(cudaSharedmemCarveoutMaxShared); min_occ(alt_min, oerr2);
        if (oerr2 == cudaSuccess && alt_min > cur_min) { cur_min = alt_min; carveout = 100; }
        else { set_carve(60); }
    }
    info.carveout_pct = carveout; info.active_blocks_per_sm = std::max(1, cur_min);
    info.max_warps_per_sm = query_attr(cudaDevAttrMaxThreadsPerMultiProcessor, info.selected_device) / 32;
    info.launch_blocks = static_cast<uint32_t>(std::max(1, info.selected.sm_count)) * static_cast<uint32_t>(info.active_blocks_per_sm);
    info.persistent_threads = info.launch_blocks * kBenchBlockThreads;
    return true;
}

cudaError_t copy_seed_arrays(void* dm, void* dv, void* dr, const void* sm, const void* sv,
                             const void* sr, size_t nt, cudaMemcpyKind kind) {
    cudaError_t e = cudaMemcpy(dm, sm, nt * sizeof(uint64_t), kind);
    if (e == cudaSuccess) e = cudaMemcpy(dv, sv, nt * sizeof(uint32_t), kind);
    if (e == cudaSuccess) e = cudaMemcpy(dr, sr, nt * sizeof(uint64_t), kind);
    return e;
}

} // namespace

std::string format_cuda_error(int cuda_err, const char* context) {
    const auto code = static_cast<cudaError_t>(cuda_err);
    const std::string pfx = context ? (std::string(context) + ": ") : "";
    switch (cuda_err) {
        case 3:   return pfx + "CUDA driver initialization failed (code 3). Check GPU status or reboot.";
        case 35:  return pfx + "NVIDIA driver is too old for CUDA 13.x (code 35). Update to R580+ from nvidia.com/drivers.";
        case 209: return pfx + "No compatible CUDA kernel image for this GPU (code 209; requires SM 7.5+ Turing or newer).";
        case 222: return pfx + "Driver cannot JIT embedded PTX version (code 222). Update NVIDIA driver from nvidia.com/drivers.";
        case 702: return pfx + "GPU launch timed out (Windows WDDM TDR > 2.0 s, code 702). Close heavy GPU apps and re-run.";
        default: {
            const char* nm = cudaGetErrorName(code);
            const char* ds = cudaGetErrorString(code);
            return pfx + (nm ? nm : "cudaError") + " (code " + std::to_string(cuda_err) + "): " + (ds ? ds : "unknown");
        }
    }
}

BenchGpuInfo probe_and_select_gpu(const std::string& nvml_driver_ver) {
    BenchGpuInfo info{};
    cudaDriverGetVersion(&info.driver_version); cudaRuntimeGetVersion(&info.runtime_version);
    if (info.driver_version == 0) { info.error_msg = "No NVIDIA CUDA driver found (nvcuda.dll missing)."; return info; }
    if (info.driver_version < kBenchMinCudaDriver) {
        const std::string nv = nvml_driver_ver.empty() ? "unknown" : nvml_driver_ver;
        info.error_msg = "Installed NVIDIA driver (v" + nv + ", CUDA " + format_cuda_ver(info.driver_version)
                       + ") is below CUDA 13.x minimum (R580+ / CUDA 13.0+). Update from nvidia.com/drivers and re-run.";
        return info;
    }
    info.minor_ver_compat = (info.driver_version < info.runtime_version);
    info.status_note = info.minor_ver_compat
        ? ("CUDA 13 Minor Version Compatibility active (driver CUDA " + format_cuda_ver(info.driver_version)
           + ", runtime CUDA " + format_cuda_ver(info.runtime_version) + ").")
        : ("CUDA " + format_cuda_ver(info.driver_version) + " driver ready.");

    int count = 0;
    const cudaError_t cerr = cudaGetDeviceCount(&count);
    if (cerr != cudaSuccess) { info.error_msg = format_cuda_error(static_cast<int>(cerr), "cudaGetDeviceCount"); return info; }
    if (count <= 0) { info.error_msg = "No CUDA-capable NVIDIA GPUs detected."; return info; }

    int best_idx = -1;
    for (int d = 0; d < count; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
        BenchGpuSummary s{};
        s.device_id = d; s.name = prop.name;
        s.sm_major = query_attr(cudaDevAttrComputeCapabilityMajor, d); s.sm_minor = query_attr(cudaDevAttrComputeCapabilityMinor, d);
        s.sm_count = query_attr(cudaDevAttrMultiProcessorCount, d); s.clock_khz = query_attr(cudaDevAttrClockRate, d);
        s.mem_clock_khz = query_attr(cudaDevAttrMemoryClockRate, d); s.mem_bus_bits = query_attr(cudaDevAttrGlobalMemoryBusWidth, d);
        s.l2_cache_bytes = query_attr(cudaDevAttrL2CacheSize, d); s.vram_total_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
        s.integrated = (query_attr(cudaDevAttrIntegrated, d) != 0);
        char bus[32] = {};
        if (cudaDeviceGetPCIBusId(bus, sizeof(bus), d) == cudaSuccess) s.pci_bus_id = bus;
        info.all_gpus.push_back(s);
        if ((s.sm_major > 7 || (s.sm_major == 7 && s.sm_minor >= 5)) &&
            (best_idx < 0 || is_better_gpu(s, info.all_gpus[best_idx]))) {
            best_idx = static_cast<int>(info.all_gpus.size()) - 1;
        }
    }
    if (best_idx < 0) {
        info.error_msg = info.all_gpus.empty()
            ? "Unable to query properties of detected CUDA GPU(s)."
            : ("Found " + info.all_gpus.front().name + " (SM " + std::to_string(info.all_gpus.front().sm_major)
               + "." + std::to_string(info.all_gpus.front().sm_minor)
               + "), below minimum supported architecture SM 7.5 (Turing or newer).");
        return info;
    }
    info.selected = info.all_gpus[best_idx];
    info.selected_device = info.selected.device_id;
    const cudaError_t serr = cudaSetDevice(info.selected_device);
    if (serr != cudaSuccess) { info.error_msg = format_cuda_error(static_cast<int>(serr), "cudaSetDevice"); return info; }
    size_t free_b = 0u, tot_b = 0u;
    if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) { info.selected.vram_free_bytes = free_b; info.selected.vram_total_bytes = tot_b; }
    if (!configure_occupancy(info, info.error_msg)) return info;
    info.available = true;
    return info;
}

bool bench_gpu_create(const BenchGpuInfo& info, uint32_t hit_cap, uint32_t slow_cap,
                      BenchGpuCtx& out, std::string& err) {
    bench_gpu_destroy(out);
    if (!info.available || info.launch_blocks == 0u || info.persistent_threads == 0u) {
        err = info.error_msg.empty() ? "No valid CUDA GPU context available." : info.error_msg;
        return false;
    }
    auto* im = new BenchGpuImpl(); out.impl = im;
    out.launch_blocks = info.launch_blocks; out.persistent_threads = info.persistent_threads;
    out.hit_cap = std::max<uint32_t>(1024u, hit_cap); out.slow_cap = std::max<uint32_t>(64u, slow_cap);
    const size_t nt = out.persistent_threads;
    const cudaError_t errs[] = {
        cudaSetDevice(info.selected_device),
        cudaMalloc(&im->d_gen_mask, nt * sizeof(uint64_t)), cudaMalloc(&im->d_gen_rng, nt * sizeof(uint64_t)),
        cudaMalloc(&im->d_gen_vals, nt * sizeof(uint32_t)), cudaMalloc(&im->d_cursor, sizeof(unsigned long long)),
        cudaMalloc(&im->d_evals_done, sizeof(unsigned long long)),
        cudaMalloc(&im->d_stats, kBenchStatsCount * sizeof(unsigned long long)),
        cudaMalloc(&im->d_hits, out.hit_cap * sizeof(BenchHit)), cudaMalloc(&im->d_hit_count, sizeof(uint32_t)),
        cudaMalloc(&im->d_slow, out.slow_cap * sizeof(BenchHit)), cudaMalloc(&im->d_slow_count, sizeof(uint32_t)),
        cudaHostAlloc(&im->h_hits, out.hit_cap * sizeof(BenchHit), cudaHostAllocDefault),
        cudaHostAlloc(&im->h_slow, out.slow_cap * sizeof(BenchHit), cudaHostAllocDefault),
        cudaEventCreate(&im->ev_start), cudaEventCreateWithFlags(&im->ev_stop, cudaEventBlockingSync)
    };
    for (cudaError_t e : errs) {
        if (e != cudaSuccess) { err = format_cuda_error(static_cast<int>(e), "bench_gpu_create"); bench_gpu_destroy(out); return false; }
    }
    out.vram_bytes = static_cast<uint64_t>(nt) * (sizeof(uint64_t) * 2u + sizeof(uint32_t))
                   + sizeof(unsigned long long) * (2u + kBenchStatsCount) + sizeof(uint32_t) * 2u
                   + (static_cast<uint64_t>(out.hit_cap) + out.slow_cap) * sizeof(BenchHit);
    out.pinned_bytes = (static_cast<uint64_t>(out.hit_cap) + out.slow_cap) * sizeof(BenchHit);
    return true;
}

void bench_gpu_destroy(BenchGpuCtx& ctx) {
    if (!ctx.impl) return;
    BenchGpuImpl* im = ctx.impl;
    if (im->ev_start) cudaEventDestroy(im->ev_start); if (im->ev_stop) cudaEventDestroy(im->ev_stop);
    cudaFree(im->d_gen_mask); cudaFree(im->d_gen_rng);   cudaFree(im->d_gen_vals);
    cudaFree(im->d_cursor);   cudaFree(im->d_evals_done); cudaFree(im->d_stats);
    cudaFree(im->d_hits); cudaFree(im->d_hit_count); cudaFree(im->d_slow); cudaFree(im->d_slow_count);
    if (im->h_hits) cudaFreeHost(im->h_hits); if (im->h_slow) cudaFreeHost(im->h_slow);
    delete im; ctx = BenchGpuCtx{};
}

bool bench_gpu_upload_seeds(BenchGpuCtx& ctx, const uint64_t* mask, const uint32_t* vals,
                            const uint64_t* rng, std::string& err) {
    if (!ctx.impl) { err = "bench_gpu_upload_seeds: null context"; return false; }
    const cudaError_t e = copy_seed_arrays(ctx.impl->d_gen_mask, ctx.impl->d_gen_vals, ctx.impl->d_gen_rng,
                                           mask, vals, rng, ctx.persistent_threads, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { err = format_cuda_error(static_cast<int>(e), "upload_seeds"); return false; }
    return true;
}

bool bench_gpu_readback_seeds(const BenchGpuCtx& ctx, uint64_t* mask, uint32_t* vals,
                              uint64_t* rng, std::string& err) {
    if (!ctx.impl) { err = "bench_gpu_readback_seeds: null context"; return false; }
    const cudaError_t e = copy_seed_arrays(mask, vals, rng, ctx.impl->d_gen_mask, ctx.impl->d_gen_vals,
                                           ctx.impl->d_gen_rng, ctx.persistent_threads, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) { err = format_cuda_error(static_cast<int>(e), "readback_seeds"); return false; }
    return true;
}

bool bench_gpu_run_slice(BenchGpuCtx& ctx, uint64_t target_evals, uint32_t t_cut,
                         uint32_t fast_cutoff, bool copy_hits, BenchSliceResult& out,
                         std::string& err, bool collect_stats, uint32_t quantum) {
    out = BenchSliceResult{};
    if (!ctx.impl) { err = "bench_gpu_run_slice: null context"; return false; }
    BenchGpuImpl* im = ctx.impl;
    auto check = [&](cudaError_t ce, const char* op) {
        if (ce == cudaSuccess) return true;
        err = format_cuda_error(static_cast<int>(ce), op); out = BenchSliceResult{}; return false;
    };
    if (!check(cudaMemset(im->d_cursor, 0, sizeof(unsigned long long)), "memset cursor") ||
        !check(cudaMemset(im->d_evals_done, 0, sizeof(unsigned long long)), "memset evals") ||
        (collect_stats && !check(cudaMemset(im->d_stats, 0, kBenchStatsCount * sizeof(unsigned long long)), "memset stats")) ||
        !check(cudaMemset(im->d_hit_count, 0, sizeof(uint32_t)), "memset hit_count") ||
        !check(cudaMemset(im->d_slow_count, 0, sizeof(uint32_t)), "memset slow_count")) return false;
    const detail::BenchSliceCfg cfg{im->d_gen_mask, im->d_gen_rng, im->d_gen_vals, im->d_hit_count,
        im->d_slow_count, im->d_cursor, im->d_evals_done, collect_stats ? im->d_stats : nullptr,
        im->d_hits, im->d_slow, target_evals, t_cut, fast_cutoff, ctx.hit_cap, ctx.slow_cap};
    if (!check(cudaEventRecord(im->ev_start), "event start")) return false;
    const uint32_t q = sanitize_quantum(quantum);
    if (collect_stats) launch_stream_q<true>(ctx.launch_blocks, cfg, q);
    else               launch_stream_q<false>(ctx.launch_blocks, cfg, q);
    if (!check(cudaGetLastError(), "kernel launch") ||
        !check(cudaEventRecord(im->ev_stop), "event stop") ||
        !check(cudaEventSynchronize(im->ev_stop), "kernel sync") ||
        !check(cudaEventElapsedTime(&out.elapsed_ms, im->ev_start, im->ev_stop), "event elapsed")) return false;

    unsigned long long done = 0ULL;
    if (!check(cudaMemcpy(&done, im->d_evals_done, sizeof(done), cudaMemcpyDeviceToHost), "copy evals") ||
        (collect_stats && !check(cudaMemcpy(&out.stats, im->d_stats, sizeof(BenchSliceStats), cudaMemcpyDeviceToHost), "copy stats")) ||
        !check(cudaMemcpy(&out.raw_hits, im->d_hit_count, sizeof(uint32_t), cudaMemcpyDeviceToHost), "copy hit_count") ||
        !check(cudaMemcpy(&out.raw_slow, im->d_slow_count, sizeof(uint32_t), cudaMemcpyDeviceToHost), "copy slow_count")) return false;
    out.evals_done = static_cast<uint64_t>(done); out.stats_collected = collect_stats;
    if (copy_hits) {
        const uint32_t nh = std::min(out.raw_hits, ctx.hit_cap), ns = std::min(out.raw_slow, ctx.slow_cap);
        if ((nh > 0u && !check(cudaMemcpy(im->h_hits, im->d_hits, nh * sizeof(BenchHit), cudaMemcpyDeviceToHost), "copy hits")) ||
            (ns > 0u && !check(cudaMemcpy(im->h_slow, im->d_slow, ns * sizeof(BenchHit), cudaMemcpyDeviceToHost), "copy slow"))) return false;
        out.copied_hits = nh; out.copied_slow = ns; out.hits = im->h_hits; out.slow = im->h_slow;
    }
    return true;
}

bool bench_gpu_verify_batch(const BenchVerifyCase* cases, BenchVerifyOut* results,
                            uint32_t count, uint32_t fast_cutoff, std::string& err) {
    if (count == 0u) return true;
    BenchVerifyCase* d_in = nullptr; BenchVerifyOut* d_out = nullptr;
    cudaError_t e = cudaMalloc(&d_in, count * sizeof(BenchVerifyCase));
    if (e == cudaSuccess) e = cudaMalloc(&d_out, count * sizeof(BenchVerifyOut));
    if (e == cudaSuccess) e = cudaMemcpy(d_in, cases, count * sizeof(BenchVerifyCase), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) {
        detail::bench_verify_kernel<<<(count + kBenchBlockThreads - 1u) / kBenchBlockThreads, kBenchBlockThreads>>>(d_in, d_out, count, fast_cutoff);
        e = cudaGetLastError(); if (e == cudaSuccess) e = cudaDeviceSynchronize();
    }
    if (e == cudaSuccess) e = cudaMemcpy(results, d_out, count * sizeof(BenchVerifyOut), cudaMemcpyDeviceToHost);
    cudaFree(d_in); cudaFree(d_out);
    if (e != cudaSuccess) { err = format_cuda_error(static_cast<int>(e), "verify_batch"); return false; }
    return true;
}

} // namespace bmn::bench
