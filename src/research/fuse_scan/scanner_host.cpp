#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_set>
#include <vector>

#include "scanner_catalog.hpp"

namespace {

using namespace bmn;
using namespace bmn::step2;
namespace fs = std::filesystem;

constexpr uint64_t kRegimeBMax = 10000000000ULL;
constexpr uint32_t kHitCap     = 524288u; // 10 MiB GPU hit staging buffer
constexpr float    kTargetMs   = 420.0f;  // Centered safely inside 250-750 ms WDDM TDR window

struct CliCfg {
    fs::path out_dir = "catalogs", ckpt_dir = "checkpoints";
    uint64_t regime_a_max = 4000000ULL, walk_cap = 4000000ULL, skip_a_below = 0ULL;
    uint32_t memo_mb = 256u, budget_sec = 120u, max_tuple_sec = 10u, tier_mode = 0u;
    uint32_t top_fly = 16u, top_fuse = 16u, min_fuse_tricks = 70u, max_depth = 2048u;
    uint16_t min_fuse_depth = 5u;
    bool     resume = false, merge_out = false, re_exhaust_a = false;
};

struct CkptMeta { uint32_t magic = 0x424D4E32u, next_tuple = 0u; uint64_t total_evals = 0ULL; };

template <typename T>
struct DevBuf {
    Watchdog* wd = nullptr; T* ptr = nullptr; size_t bytes = 0;
    ~DevBuf() { if (ptr) { cudaFree(ptr); if (wd) wd->record_vram_free(bytes); } }
    bool alloc(Watchdog& w, size_t n) {
        if (n == 0) return true;
        const size_t req = n * sizeof(T);
        const GuardCheckResult g = w.check_vram_allocation(req);
        if (!g.ok || cudaMalloc(&ptr, req) != cudaSuccess) {
            if (!g.ok) std::fprintf(stderr, "[Step2] VRAM rejected %zu B: %s\n", req, g.reason.c_str());
            ptr = nullptr; return false;
        }
        wd = &w; bytes = req; w.record_vram_alloc(req); return true;
    }
};

uint32_t adapt_slice(uint32_t cur, float ms, uint32_t lo, uint32_t hi) {
    if (ms >= static_cast<float>(limits::kTdrHardBoundMs)) return lo;
    const float ratio = (ms <= 1.0f) ? 4.0f : std::clamp(kTargetMs / ms, 0.25f, 3.0f);
    return std::clamp(static_cast<uint32_t>(static_cast<float>(cur) * ratio), lo, hi);
}

bool scan_regime_a(Watchdog& wd, const VmmLehmerParams& lp, const CardCounts& cc,
                   unsigned long long* d_cur, TupleBucket& bucket,
                   std::unordered_set<uint64_t>& seen_fly, const CliCfg& cfg,
                   float& max_ms, bool& aborted) {
    const uint32_t N = static_cast<uint32_t>(lp.total_vmm), cap = std::min(N, 16777216u);
    const GuardCheckResult rg = wd.check_host_ram_usage();
    if (!rg.ok || static_cast<uint64_t>(N) * 16ULL > limits::kMaxHostRamBytes / 2ULL) {
        std::fprintf(stderr, "[Step2] Host RAM guard blocked Regime A N=%u: %s\n", N, rg.reason.c_str());
        return false;
    }
    std::vector<uint32_t> edge(N); std::vector<uint16_t> tricks(N);
    DevBuf<uint32_t> d_edge; DevBuf<uint16_t> d_tr;
    if (!d_edge.alloc(wd, cap) || !d_tr.alloc(wd, cap)) return false;

    uint32_t slice = std::min(cap, 524288u);
    for (uint32_t off = 0u; off < N;) {
        if (wd.poll_telemetry(false, true) == ThermalAction::HARD_ABORT) { aborted = true; return true; }
        const uint32_t n = std::min({slice, N - off, cap});
        float ms = 0.0f;
        if (!launch_regime_a_slice(off, n, d_cur, d_edge.ptr, d_tr.ptr, ms)) return false;
        max_ms = std::max(max_ms, ms);
        cudaMemcpy(edge.data() + off, d_edge.ptr, n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(tricks.data() + off, d_tr.ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        off += n;
        slice = adapt_slice(n, ms, 65536u, cap);
    }

    std::vector<uint8_t> col(N, 0u), ctype(N, 0u);
    std::vector<uint16_t> dep(N, 0u), ctr(N, 0u);
    std::vector<uint32_t> cln(N, 0u), path, ord2, ord13;
    for (uint32_t s = 0u; s < N; ++s) {
        if (col[s] == 2u) continue;
        path.clear();
        uint32_t u = s;
        while (col[u] == 0u && (edge[u] & kEdgeTerminalBit) == 0u) {
            col[u] = 1u; path.push_back(u); u = edge[u];
        }
        uint8_t ct = 0u; uint16_t d = 0u, c_t = 0u; uint32_t cl = 0u;
        if ((edge[u] & kEdgeTerminalBit) != 0u) {
            ct = static_cast<uint8_t>((edge[u] >> 29u) & 3u);
            d = static_cast<uint16_t>((edge[u] >> 28u) & 1u);
            c_t = static_cast<uint16_t>(edge[u] & 0xFFFFu);
            cl = d ? tricks[u] : 0u;
            col[u] = 2u; ctype[u] = ct; dep[u] = d; ctr[u] = c_t; cln[u] = cl;
        } else if (col[u] == 1u) {
            uint32_t m = 0u, v = 0u;
            unrank_vmm_32(u, lp, m, v);
            FullFly ff; uint64_t canon = 0ULL;
            if (replay_flywheel_64(cc, m, v, ff, canon) &&
                seen_fly.insert(canon ^ (static_cast<uint64_t>(lp.len) << 59u)).second) {
                bucket.flies.push_back(std::move(ff));
            }
        } else {
            ct = ctype[u]; d = dep[u]; c_t = ctr[u]; cl = cln[u];
        }
        for (size_t i = path.size(); i-- > 0;) {
            const uint32_t x = path[i];
            col[x] = 2u; ctype[x] = ct;
            if (ct != 0u) { ++d; cl += tricks[x]; dep[x] = d; ctr[x] = c_t; cln[x] = cl; }
        }
    }

    const uint16_t min_d = (N <= 10000u) ? 1u : ((N <= 2000000u) ? 2u : cfg.min_fuse_depth);
    const uint32_t min_t = (N <= 2000000u) ? 14u : cfg.min_fuse_tricks;
    for (uint32_t i = 0u; i < N; ++i) {
        if (ctype[i] != 0u && (dep[i] >= min_d || cln[i] + ctr[i] >= min_t)) {
            ((ctype[i] == 2u) ? ord2 : ord13).push_back(i);
        }
    }
    auto collect_top = [&](std::vector<uint32_t>& ord, std::vector<FuseRecord>& dst) {
        std::unordered_set<uint64_t> seen_f;
        const size_t keep = std::min<size_t>(ord.size(), cfg.top_fuse + 8u);
        std::partial_sort(ord.begin(), ord.begin() + keep, ord.end(), [&](uint32_t a, uint32_t x) {
            return dep[a] != dep[x] ? dep[a] > dep[x] : (cln[a] + ctr[a]) > (cln[x] + ctr[x]);
        });
        for (size_t i = 0; i < keep; ++i) {
            uint32_t m = 0u, v = 0u; unrank_vmm_32(ord[i], lp, m, v);
            FuseRecord fr;
            if (seen_f.insert(piece_key32(m, v)).second && replay_fuse_64(cc, m, v, 65534u, fr)) {
                dst.push_back(fr);
            }
        }
    };
    collect_top(ord2, bucket.fuses2);
    collect_top(ord13, bucket.fuses13);
    prune_bucket(bucket, cfg.top_fly, cfg.top_fuse);
    return true;
}

bool scan_walks(Watchdog& wd, const VmmLehmerParams& lp, const CardCounts& cc, bool use_memo,
                uint64_t* d_mk, uint64_t* d_mv, uint32_t memo_mask, unsigned long long* d_cur,
                Step2Hit* d_hits, uint32_t* d_hcnt, std::vector<Step2Hit>& h_hits,
                TupleBucket& bucket, std::unordered_set<uint64_t>& seen_fly,
                const CliCfg& cfg, float& max_ms, uint64_t& evals, bool& aborted) {
    if (use_memo && d_mk != nullptr) {
        cudaMemset(d_mk, 0, (static_cast<size_t>(memo_mask) + 1u) * sizeof(uint64_t));
    }
    const uint64_t total = std::min(lp.total_vmm, cfg.walk_cap);
    const uint64_t stride = (total == lp.total_vmm) ? 1ULL : choose_coprime_stride(lp.total_vmm);
    uint32_t slice = static_cast<uint32_t>(std::min<uint64_t>(total, 1048576ULL));
    uint64_t chunk_id = 0ULL;
    std::unordered_set<uint64_t> seen_f;
    const auto ts = std::chrono::steady_clock::now();

    for (uint64_t off = 0ULL; off < total; ++chunk_id) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count() >= cfg.max_tuple_sec) break;
        if (wd.poll_telemetry(false, true) == ThermalAction::HARD_ABORT) { aborted = true; return true; }
        const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(slice, total - off));
        const uint64_t base_r = (stride == 1ULL) ? off : mul_mod_u64(chunk_id + 1ULL, stride, lp.total_vmm);
        cudaMemset(d_hcnt, 0, sizeof(uint32_t));
        const WalkLaunchCfg wcfg{base_r, n, 1ULL, cfg.max_depth, cfg.min_fuse_depth, cfg.min_fuse_tricks,
                                 kHitCap, use_memo ? d_mk : nullptr, use_memo ? d_mv : nullptr,
                                 memo_mask, d_cur, d_hits, d_hcnt};
        float ms = 0.0f;
        if (!launch_walk_slice(wcfg, ms)) return false;
        max_ms = std::max(max_ms, ms);
        uint32_t cnt = 0u;
        cudaMemcpy(&cnt, d_hcnt, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        cnt = std::min(cnt, kHitCap);
        if (cnt > 0u) {
            cudaMemcpy(h_hits.data(), d_hits, cnt * sizeof(Step2Hit), cudaMemcpyDeviceToHost);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const Step2Hit& h = h_hits[i];
                if (h.kind == HIT_FLYWHEEL || h.kind == HIT_LONG_WALK) {
                    FullFly ff; uint64_t canon = 0ULL;
                    if (replay_flywheel_64(cc, h.mask, h.vals, ff, canon) &&
                        seen_fly.insert(canon ^ (static_cast<uint64_t>(lp.len) << 59u)).second) {
                        bucket.flies.push_back(std::move(ff));
                        continue;
                    }
                }
                FuseRecord fr;
                if (seen_f.insert(piece_key32(h.mask, h.vals)).second &&
                    replay_fuse_64(cc, h.mask, h.vals, 65534u, fr)) {
                    ((fr.crash_type == 2u) ? bucket.fuses2 : bucket.fuses13).push_back(fr);
                }
            }
        }
        off += n; evals += n;
        slice = adapt_slice(n, ms, 262144u, 33554432u);
    }
    prune_bucket(bucket, cfg.top_fly, cfg.top_fuse);
    return true;
}

CliCfg parse_cli(int argc, char** argv) {
    CliCfg cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nu = [&]() { return (i + 1 < argc) ? std::strtoull(argv[++i], nullptr, 10) : 0ULL; };
        if (a == "--resume") cfg.resume = true;
        else if (a == "--merge-out") cfg.merge_out = true;
        else if (a == "--re-exhaust-a") cfg.re_exhaust_a = true;
        else if (a == "--skip-a-below") cfg.skip_a_below = nu();
        else if (a == "--out-dir" && i + 1 < argc) cfg.out_dir = argv[++i];
        else if (a == "--ckpt-dir" && i + 1 < argc) cfg.ckpt_dir = argv[++i];
        else if (a == "--regime-a-max") cfg.regime_a_max = nu();
        else if (a == "--walk-cap") cfg.walk_cap = nu();
        else if (a == "--memo-mb") cfg.memo_mb = static_cast<uint32_t>(nu());
        else if (a == "--budget-sec") cfg.budget_sec = static_cast<uint32_t>(nu());
        else if (a == "--max-tuple-sec") cfg.max_tuple_sec = static_cast<uint32_t>(nu());
        else if (a == "--tier") cfg.tier_mode = static_cast<uint32_t>(nu());
        else if (a == "--top-fly") cfg.top_fly = static_cast<uint32_t>(nu());
        else if (a == "--top-fuse") cfg.top_fuse = static_cast<uint32_t>(nu());
        else if (a == "--min-fuse-depth") cfg.min_fuse_depth = static_cast<uint16_t>(nu());
        else if (a == "--min-fuse-tricks") cfg.min_fuse_tricks = static_cast<uint32_t>(nu());
    }
    return cfg;
}

void write_ckpt(const CliCfg& cfg, const CatalogMap& db, const CkptMeta& meta, Watchdog& wd) {
    save_catalogs(cfg.ckpt_dir, db, wd);
    atomic_write_file(cfg.ckpt_dir / "step2_meta.bin", &meta, sizeof(meta), &wd);
}

} // namespace

int main(int argc, char** argv) {
    const CliCfg cfg = parse_cli(argc, argv);
    Watchdog wd;
    if (const auto init = wd.initialize(); !init.ok) { std::fprintf(stderr, "[FAIL] %s\n", init.reason.c_str()); return 1; }
    Lut625Entry lut[kLut625Entries]; build_lut625(lut);
    if (!upload_lut625(lut)) return 1;

    uint32_t memo_slots = 1u;
    const uint64_t target = (static_cast<uint64_t>(cfg.memo_mb) * 1048576ULL) / 16ULL;
    while ((static_cast<uint64_t>(memo_slots) << 1u) <= target && memo_slots < (1u << 27u)) memo_slots <<= 1u;
    DevBuf<uint64_t> d_mk, d_mv; DevBuf<unsigned long long> d_cur; DevBuf<Step2Hit> d_h; DevBuf<uint32_t> d_hc;
    if (!d_mk.alloc(wd, memo_slots) || !d_mv.alloc(wd, memo_slots) ||
        !d_cur.alloc(wd, 1u) || !d_h.alloc(wd, kHitCap) || !d_hc.alloc(wd, 1u)) return 1;

    std::vector<Step2Hit> h_hits(kHitCap);
    const auto tuples = generate_tuples(cfg.regime_a_max, cfg.tier_mode);
    CatalogMap db; std::unordered_set<uint64_t> seen_fly; CkptMeta meta{};
    if (cfg.merge_out) load_catalogs(cfg.out_dir, db, seen_fly);
    if (cfg.resume) {
        std::vector<uint8_t> raw;
        if (read_raw_file(cfg.ckpt_dir / "step2_meta.bin", raw).ok && raw.size() == sizeof(meta)) {
            std::memcpy(&meta, raw.data(), sizeof(meta)); load_catalogs(cfg.ckpt_dir, db, seen_fly);
        }
    }
    const auto t0 = std::chrono::steady_clock::now(); auto last_ckpt = t0;
    float max_ms = 0.0f; bool aborted = false; uint32_t regA = 0u, regB = 0u, regC = 0u;
    for (uint32_t ti = meta.next_tuple; ti < tuples.size(); ++ti) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= cfg.budget_sec) break;
        const CardCounts& cc = tuples[ti];
        const VmmLehmerParams lp = make_vmm_lehmer_params(cc);
        if (!upload_lehmer_params(lp)) return 1;
        auto& bucket = db[pack_hist_key(cc.c)];
        bool ok = false;
        if (lp.total_vmm <= cfg.regime_a_max) {
            const bool has_data = !bucket.flies.empty() || !bucket.fuses2.empty() || !bucket.fuses13.empty();
            if (cfg.merge_out && (lp.total_vmm <= cfg.skip_a_below || (!cfg.re_exhaust_a && has_data))) {
                meta.next_tuple = ti + 1u; continue;
            }
            ok = scan_regime_a(wd, lp, cc, d_cur.ptr, bucket, seen_fly, cfg, max_ms, aborted);
            if (ok && !aborted) { meta.total_evals += lp.total_vmm; ++regA; }
        } else {
            const bool is_b = (lp.total_vmm <= kRegimeBMax) && (cfg.memo_mb > 0u);
            ok = scan_walks(wd, lp, cc, is_b, d_mk.ptr, d_mv.ptr, memo_slots - 1u,
                            d_cur.ptr, d_h.ptr, d_hc.ptr, h_hits, bucket, seen_fly,
                            cfg, max_ms, meta.total_evals, aborted);
            if (ok && !aborted) { if (is_b) ++regB; else ++regC; }
        }
        if (!ok) return 1;
        if (aborted) { write_ckpt(cfg, db, meta, wd); return 2; }
        meta.next_tuple = ti + 1u;
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - last_ckpt).count() >= 25.0) {
            write_ckpt(cfg, db, meta, wd);
            last_ckpt = std::chrono::steady_clock::now();
        }
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    write_ckpt(cfg, db, meta, wd);
    if (!save_catalogs(cfg.out_dir, db, wd)) return 1;
    std::printf("[Step2] Done: tuples=%u/%zu (A=%u B=%u C=%u) evals=%llu (%.2fM/s) wall=%.1fs max_slice=%.1fms warps=%u rreg=%u gpu=%uC\n",
                meta.next_tuple, tuples.size(), regA, regB, regC,
                static_cast<unsigned long long>(meta.total_evals),
                wall > 0.0 ? (static_cast<double>(meta.total_evals) / 1e6) / wall : 0.0,
                wall, max_ms, persistent_warp_count(), compiled_maxrreg(), wd.telemetry().gpu_temp_c);
    return 0;
}
