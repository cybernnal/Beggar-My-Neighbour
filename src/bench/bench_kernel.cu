#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "bench_kernel.hpp"
#include "bench_kernel_dev.cuh"

namespace bmn::bench {

struct SlotHdr { unsigned long long cursor, evals_done; uint32_t hit_count, slow_count; unsigned long long stats[kBenchStatsCount]; };
static_assert(sizeof(SlotHdr::stats) == sizeof(BenchSliceStats), "SlotHdr::stats must match BenchSliceStats");

struct BenchSlot {
    SlotHdr    *d_hdr = nullptr, *h_hdr = nullptr;
    BenchHit   *d_hits = nullptr, *d_slow = nullptr, *h_hits = nullptr, *h_slow = nullptr;
    cudaEvent_t ev_start = nullptr, ev_kdone = nullptr, ev_hdr_done = nullptr, ev_copy_done = nullptr;
    bool        in_flight = false, collect_stats = false, copy_hits = false, has_hdr_ev = false, has_copy_ev = false;
    uint32_t    t_cut = 0u;
};

struct BenchGpuImpl {
    uint64_t *d_gen_mask = nullptr, *d_gen_rng = nullptr; uint32_t *d_gen_vals = nullptr;
    cudaStream_t s_compute = nullptr, s_copy = nullptr;
    BenchSlot slots[kBenchAsyncSlots];
};

namespace {

int query_attr(cudaDeviceAttr attr, int dev) { int v = 0; return (cudaDeviceGetAttribute(&v, attr, dev) == cudaSuccess) ? v : 0; }
bool check_cu(cudaError_t ce, const char* op, std::string& err) {
    if (ce == cudaSuccess) return true;
    err = format_cuda_error(static_cast<int>(ce), op); return false;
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
void launch_stream_q(uint32_t blocks, cudaStream_t st, const detail::BenchSliceCfg& cfg, uint32_t q) {
    switch (q) {
        case 2u: detail::bench_stream_kernel<kStats, 2u><<<blocks, kBenchBlockThreads, 0, st>>>(cfg); break;
        case 4u: detail::bench_stream_kernel<kStats, 4u><<<blocks, kBenchBlockThreads, 0, st>>>(cfg); break;
        case 6u: detail::bench_stream_kernel<kStats, 6u><<<blocks, kBenchBlockThreads, 0, st>>>(cfg); break;
        default: detail::bench_stream_kernel<kStats, 8u><<<blocks, kBenchBlockThreads, 0, st>>>(cfg); break;
    }
}

bool configure_occupancy(BenchGpuInfo& info, std::string& err) {
    cudaFuncAttributes fattr{};
    if (!check_cu(cudaFuncGetAttributes(&fattr, detail::bench_stream_kernel<false, kBenchQuantum>), "cudaFuncGetAttributes", err)) return false;
    info.kernel_regs = fattr.numRegs;
    info.kernel_shared_bytes = static_cast<uint32_t>(fattr.sharedSizeBytes); info.kernel_local_bytes = static_cast<uint32_t>(fattr.localSizeBytes);
    auto set_carve = [](int pct) { for_each_stream_kernel([pct](auto k) { cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, pct); }); };
    auto min_occ = [](int& min_b, cudaError_t& first_err) {
        min_b = 1000; first_err = cudaSuccess;
        for_each_stream_kernel([&](auto k) {
            int b = 0; const cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, k, static_cast<int>(kBenchBlockThreads), 0);
            if (e != cudaSuccess) { if (first_err == cudaSuccess) first_err = e; } else if (b < min_b) min_b = b;
        });
    };
    int carveout = 60, cur_min = 0; cudaError_t oerr = cudaSuccess;
    set_carve(carveout); min_occ(cur_min, oerr);
    if (!check_cu(oerr, "cudaOccupancyMaxActiveBlocks", err)) return false;
    if (cur_min < 5 && info.selected.sm_major >= 8) {
        int alt_min = 0; cudaError_t oerr2 = cudaSuccess;
        set_carve(cudaSharedmemCarveoutMaxShared); min_occ(alt_min, oerr2);
        if (oerr2 == cudaSuccess && alt_min > cur_min) { cur_min = alt_min; carveout = 100; } else { set_carve(60); }
    }
    info.carveout_pct = carveout; info.active_blocks_per_sm = std::max(1, cur_min);
    info.max_warps_per_sm = query_attr(cudaDevAttrMaxThreadsPerMultiProcessor, info.selected_device) / 32;
    info.launch_blocks = static_cast<uint32_t>(std::max(1, info.selected.sm_count)) * static_cast<uint32_t>(info.active_blocks_per_sm);
    info.persistent_threads = info.launch_blocks * kBenchBlockThreads;
    return true;
}

cudaError_t copy_seed_arrays(void* dm, void* dv, void* dr, const void* sm, const void* sv, const void* sr, size_t nt, cudaMemcpyKind kind) {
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
            const char *nm = cudaGetErrorName(code), *ds = cudaGetErrorString(code);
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
        ? ("CUDA 13 Minor Version Compatibility active (driver CUDA " + format_cuda_ver(info.driver_version) + ", runtime CUDA " + format_cuda_ver(info.runtime_version) + ").")
        : ("CUDA " + format_cuda_ver(info.driver_version) + " driver ready.");
    int count = 0;
    if (!check_cu(cudaGetDeviceCount(&count), "cudaGetDeviceCount", info.error_msg)) return info;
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
        if ((s.sm_major > 7 || (s.sm_major == 7 && s.sm_minor >= 5)) && (best_idx < 0 || is_better_gpu(s, info.all_gpus[best_idx]))) best_idx = static_cast<int>(info.all_gpus.size()) - 1;
    }
    if (best_idx < 0) {
        info.error_msg = info.all_gpus.empty() ? "Unable to query properties of detected CUDA GPU(s)."
            : ("Found " + info.all_gpus.front().name + " (SM " + std::to_string(info.all_gpus.front().sm_major) + "." + std::to_string(info.all_gpus.front().sm_minor) + "), below minimum supported architecture SM 7.5 (Turing or newer).");
        return info;
    }
    info.selected = info.all_gpus[best_idx]; info.selected_device = info.selected.device_id;
    if (!check_cu(cudaSetDevice(info.selected_device), "cudaSetDevice", info.error_msg)) return info;
    size_t free_b = 0u, tot_b = 0u;
    if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) { info.selected.vram_free_bytes = free_b; info.selected.vram_total_bytes = tot_b; }
    if (!configure_occupancy(info, info.error_msg)) return info;
    info.available = true;
    return info;
}

bool bench_gpu_create(const BenchGpuInfo& info, uint32_t hit_cap, uint32_t slow_cap, BenchGpuCtx& out, std::string& err) {
    bench_gpu_destroy(out);
    if (!info.available || info.launch_blocks == 0u || info.persistent_threads == 0u) {
        err = info.error_msg.empty() ? "No valid CUDA GPU context available." : info.error_msg; return false;
    }
    auto* im = new BenchGpuImpl(); out.impl = im;
    out.launch_blocks = info.launch_blocks; out.persistent_threads = info.persistent_threads;
    out.hit_cap = std::max<uint32_t>(1024u, hit_cap); out.slow_cap = std::max<uint32_t>(64u, slow_cap);
    const size_t nt = out.persistent_threads;
    auto ok = [&](cudaError_t e) { if (check_cu(e, "bench_gpu_create", err)) return true; bench_gpu_destroy(out); return false; };
    if (!ok(cudaSetDevice(info.selected_device)) || !ok(cudaMalloc(&im->d_gen_mask, nt * sizeof(uint64_t))) ||
        !ok(cudaMalloc(&im->d_gen_rng, nt * sizeof(uint64_t))) || !ok(cudaMalloc(&im->d_gen_vals, nt * sizeof(uint32_t))) ||
        !ok(cudaStreamCreateWithFlags(&im->s_compute, cudaStreamNonBlocking)) || !ok(cudaStreamCreateWithFlags(&im->s_copy, cudaStreamNonBlocking))) return false;
    const unsigned int evf = cudaEventBlockingSync | cudaEventDisableTiming;
    for (uint32_t i = 0u; i < kBenchAsyncSlots; ++i) {
        auto& s = im->slots[i];
        if (!ok(cudaMalloc(&s.d_hdr, sizeof(SlotHdr))) || !ok(cudaHostAlloc(&s.h_hdr, sizeof(SlotHdr), cudaHostAllocDefault)) ||
            !ok(cudaMalloc(&s.d_hits, out.hit_cap * sizeof(BenchHit))) || !ok(cudaMalloc(&s.d_slow, out.slow_cap * sizeof(BenchHit))) ||
            !ok(cudaHostAlloc(&s.h_hits, out.hit_cap * sizeof(BenchHit), cudaHostAllocDefault)) || !ok(cudaHostAlloc(&s.h_slow, out.slow_cap * sizeof(BenchHit), cudaHostAllocDefault)) ||
            !ok(cudaEventCreate(&s.ev_start)) || !ok(cudaEventCreate(&s.ev_kdone)) ||
            !ok(cudaEventCreateWithFlags(&s.ev_hdr_done, evf)) || !ok(cudaEventCreateWithFlags(&s.ev_copy_done, evf))) return false;
    }
    const uint64_t slot_b = sizeof(SlotHdr) + (static_cast<uint64_t>(out.hit_cap) + out.slow_cap) * sizeof(BenchHit);
    out.vram_bytes = static_cast<uint64_t>(nt) * (sizeof(uint64_t) * 2u + sizeof(uint32_t)) + kBenchAsyncSlots * slot_b;
    out.pinned_bytes = kBenchAsyncSlots * slot_b;
    return true;
}

void bench_gpu_destroy(BenchGpuCtx& ctx) {
    if (!ctx.impl) return;
    BenchGpuImpl* im = ctx.impl;
    if (im->s_compute) cudaStreamSynchronize(im->s_compute); if (im->s_copy) cudaStreamSynchronize(im->s_copy);
    for (uint32_t i = 0u; i < kBenchAsyncSlots; ++i) {
        auto& s = im->slots[i];
        if (s.ev_start) cudaEventDestroy(s.ev_start); if (s.ev_kdone) cudaEventDestroy(s.ev_kdone);
        if (s.ev_hdr_done) cudaEventDestroy(s.ev_hdr_done); if (s.ev_copy_done) cudaEventDestroy(s.ev_copy_done);
        cudaFree(s.d_hdr); cudaFree(s.d_hits); cudaFree(s.d_slow);
        if (s.h_hdr) cudaFreeHost(s.h_hdr); if (s.h_hits) cudaFreeHost(s.h_hits); if (s.h_slow) cudaFreeHost(s.h_slow);
    }
    if (im->s_compute) cudaStreamDestroy(im->s_compute); if (im->s_copy) cudaStreamDestroy(im->s_copy);
    cudaFree(im->d_gen_mask); cudaFree(im->d_gen_rng); cudaFree(im->d_gen_vals);
    delete im; ctx = BenchGpuCtx{};
}

bool bench_gpu_drain(BenchGpuCtx& ctx, std::string& err) {
    if (!ctx.impl) { err = "bench_gpu_drain: null context"; return false; }
    BenchGpuImpl* im = ctx.impl;
    const cudaError_t e1 = cudaStreamSynchronize(im->s_compute), e2 = cudaStreamSynchronize(im->s_copy);
    for (uint32_t i = 0u; i < kBenchAsyncSlots; ++i) { im->slots[i].in_flight = false; im->slots[i].has_hdr_ev = false; im->slots[i].has_copy_ev = false; }
    return check_cu(e1, "drain compute", err) && check_cu(e2, "drain copy", err);
}

bool bench_gpu_upload_seeds(BenchGpuCtx& ctx, const uint64_t* mask, const uint32_t* vals, const uint64_t* rng, std::string& err) {
    return bench_gpu_drain(ctx, err) && check_cu(copy_seed_arrays(ctx.impl->d_gen_mask, ctx.impl->d_gen_vals, ctx.impl->d_gen_rng, mask, vals, rng, ctx.persistent_threads, cudaMemcpyHostToDevice), "upload_seeds", err);
}

bool bench_gpu_readback_seeds(BenchGpuCtx& ctx, uint64_t* mask, uint32_t* vals, uint64_t* rng, std::string& err) {
    return bench_gpu_drain(ctx, err) && check_cu(copy_seed_arrays(mask, vals, rng, ctx.impl->d_gen_mask, ctx.impl->d_gen_vals, ctx.impl->d_gen_rng, ctx.persistent_threads, cudaMemcpyDeviceToHost), "readback_seeds", err);
}

bool bench_gpu_submit_slice(BenchGpuCtx& ctx, uint32_t slot, uint64_t target_evals, uint32_t t_cut,
                            uint32_t fast_cutoff, bool copy_hits, std::string& err, bool collect_stats, uint32_t quantum) {
    if (!ctx.impl || slot >= kBenchAsyncSlots) { err = "bench_gpu_submit_slice: invalid context/slot"; return false; }
    BenchGpuImpl* im = ctx.impl; BenchSlot& s = im->slots[slot];
    if (s.in_flight) { err = "bench_gpu_submit_slice: slot already in flight"; return false; }
    if ((s.has_copy_ev || s.has_hdr_ev) && !check_cu(cudaStreamWaitEvent(im->s_compute, s.has_copy_ev ? s.ev_copy_done : s.ev_hdr_done, 0), "wait copy_done", err)) return false;
    if (!check_cu(cudaMemsetAsync(s.d_hdr, 0, sizeof(SlotHdr), im->s_compute), "memset hdr", err)) return false;
    const detail::BenchSliceCfg cfg{im->d_gen_mask, im->d_gen_rng, im->d_gen_vals, &s.d_hdr->hit_count, &s.d_hdr->slow_count,
        &s.d_hdr->cursor, &s.d_hdr->evals_done, collect_stats ? s.d_hdr->stats : nullptr, s.d_hits, s.d_slow,
        target_evals, t_cut, fast_cutoff, ctx.hit_cap, ctx.slow_cap};
    if (!check_cu(cudaEventRecord(s.ev_start, im->s_compute), "event start", err)) return false;
    const uint32_t q = sanitize_quantum(quantum);
    if (collect_stats) launch_stream_q<true>(ctx.launch_blocks, im->s_compute, cfg, q);
    else               launch_stream_q<false>(ctx.launch_blocks, im->s_compute, cfg, q);
    if (!check_cu(cudaGetLastError(), "kernel launch", err) || !check_cu(cudaEventRecord(s.ev_kdone, im->s_compute), "event kdone", err)) return false;
    const cudaError_t qe = cudaStreamQuery(im->s_compute); // Flush WDDM command buffer cleanly
    if (qe != cudaSuccess && qe != cudaErrorNotReady) return check_cu(qe, "flush compute", err);
    s.in_flight = true; s.collect_stats = collect_stats; s.copy_hits = copy_hits; s.t_cut = t_cut;
    return true;
}

bool bench_gpu_collect_slice(BenchGpuCtx& ctx, uint32_t slot, BenchSliceResult& out, std::string& err) {
    out = BenchSliceResult{};
    if (!ctx.impl || slot >= kBenchAsyncSlots) { err = "bench_gpu_collect_slice: invalid context/slot"; return false; }
    BenchGpuImpl* im = ctx.impl; BenchSlot& s = im->slots[slot];
    if (!s.in_flight) { err = "bench_gpu_collect_slice: slot not in flight"; return false; }
    s.in_flight = false;
    const size_t hdr_bytes = s.collect_stats ? sizeof(SlotHdr) : offsetof(SlotHdr, stats);
    if (!check_cu(cudaStreamWaitEvent(im->s_copy, s.ev_kdone, 0), "wait kdone", err) ||
        !check_cu(cudaMemcpyAsync(s.h_hdr, s.d_hdr, hdr_bytes, cudaMemcpyDeviceToHost, im->s_copy), "copy hdr", err) ||
        !check_cu(cudaEventRecord(s.ev_hdr_done, im->s_copy), "event hdr_done", err)) { out = BenchSliceResult{}; return false; }
    s.has_hdr_ev = true; s.has_copy_ev = false;
    if (!check_cu(cudaEventSynchronize(s.ev_hdr_done), "sync hdr_done", err) ||
        !check_cu(cudaEventElapsedTime(&out.elapsed_ms, s.ev_start, s.ev_kdone), "event elapsed", err)) { out = BenchSliceResult{}; return false; }
    out.evals_done = static_cast<uint64_t>(s.h_hdr->evals_done);
    out.raw_hits = s.h_hdr->hit_count; out.raw_slow = s.h_hdr->slow_count;
    out.t_cut = s.t_cut; out.stats_collected = s.collect_stats;
    if (s.collect_stats) std::memcpy(&out.stats, s.h_hdr->stats, sizeof(BenchSliceStats));
    if (s.copy_hits) {
        const uint32_t nh = std::min(out.raw_hits, ctx.hit_cap), ns = std::min(out.raw_slow, ctx.slow_cap);
        if ((nh > 0u && !check_cu(cudaMemcpyAsync(s.h_hits, s.d_hits, nh * sizeof(BenchHit), cudaMemcpyDeviceToHost, im->s_copy), "copy hits", err)) ||
            (ns > 0u && !check_cu(cudaMemcpyAsync(s.h_slow, s.d_slow, ns * sizeof(BenchHit), cudaMemcpyDeviceToHost, im->s_copy), "copy slow", err))) { out = BenchSliceResult{}; return false; }
        if (nh > 0u || ns > 0u) {
            if (!check_cu(cudaEventRecord(s.ev_copy_done, im->s_copy), "event copy_done", err) ||
                !check_cu(cudaEventSynchronize(s.ev_copy_done), "sync copy_done", err)) { out = BenchSliceResult{}; return false; }
            s.has_copy_ev = true;
        }
        out.copied_hits = nh; out.copied_slow = ns; out.hits = s.h_hits; out.slow = s.h_slow;
    }
    return true;
}

bool bench_gpu_run_slice(BenchGpuCtx& ctx, uint64_t target_evals, uint32_t t_cut, uint32_t fast_cutoff,
                         bool copy_hits, BenchSliceResult& out, std::string& err, bool collect_stats, uint32_t quantum) {
    out = BenchSliceResult{};
    return bench_gpu_drain(ctx, err) && bench_gpu_submit_slice(ctx, 0u, target_evals, t_cut, fast_cutoff, copy_hits, err, collect_stats, quantum) && bench_gpu_collect_slice(ctx, 0u, out, err);
}

bool bench_gpu_verify_batch(const BenchVerifyCase* cases, BenchVerifyOut* results, uint32_t count, uint32_t fast_cutoff, std::string& err) {
    if (count == 0u) return true;
    BenchVerifyCase* d_in = nullptr; BenchVerifyOut* d_out = nullptr;
    cudaError_t e = cudaMalloc(&d_in, count * sizeof(BenchVerifyCase));
    if (e == cudaSuccess) e = cudaMalloc(&d_out, count * sizeof(BenchVerifyOut));
    if (e == cudaSuccess) e = cudaMemcpy(d_in, cases, count * sizeof(BenchVerifyCase), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) { detail::bench_verify_kernel<<<(count + kBenchBlockThreads - 1u) / kBenchBlockThreads, kBenchBlockThreads>>>(d_in, d_out, count, fast_cutoff); e = cudaGetLastError(); if (e == cudaSuccess) e = cudaDeviceSynchronize(); }
    if (e == cudaSuccess) e = cudaMemcpy(results, d_out, count * sizeof(BenchVerifyOut), cudaMemcpyDeviceToHost);
    cudaFree(d_in); cudaFree(d_out); return check_cu(e, "verify_batch", err);
}

} // namespace bmn::bench
