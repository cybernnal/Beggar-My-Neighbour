#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "bench_kernel.hpp"
#include "bench_report.hpp"
#include "bench_types.hpp"
#include "bmn/spine_harvester.hpp"
#include "hunter_config.hpp"

namespace bmn::hunter {

inline constexpr uint32_t kGpuHistBins      = bench::kBenchHistBins;
inline constexpr uint32_t kMilestoneBuckets = 8u;  // 300, 400, 500, 600, 700, 800, 900, 1000
inline constexpr uint32_t kRawTailMinTricks = 500u;
inline constexpr uint32_t kRawTailBins      = 41u; // 500..509, ..., 890..899, 900+

struct S8BatchStats {
    uint64_t deals         = 0ULL;
    uint64_t nodes         = 0ULL;
    uint64_t hits26        = 0ULL;
    uint64_t sum_in        = 0ULL;
    uint64_t sum_out       = 0ULL;
    uint64_t sum_out_turns = 0ULL;
    uint64_t sum_dt        = 0ULL;
    uint64_t dt_ge_100     = 0ULL;
    uint64_t tail_p1_wins  = 0ULL;
    uint32_t max_dt        = 0u;
    uint64_t ge[kMilestoneBuckets] = {};

    void add_deal(uint32_t in_t, const SpineHarvestResult& hr) {
        ++deals; nodes += hr.nodes_expanded; hits26 += hr.hits_26_found;
        const uint32_t out_t = hr.best_tricks_res.tricks;
        const uint32_t dt    = (out_t >= in_t) ? (out_t - in_t) : 0u;
        sum_in += in_t; sum_out += out_t; sum_out_turns += hr.best_tricks_res.turns; sum_dt += dt;
        if (dt > max_dt) max_dt = dt;
        if (dt >= 100u) ++dt_ge_100;
        if (hr.best_tricks_res.winner == 0u) ++tail_p1_wins;
        if (out_t >= 300u) {
            const uint32_t top = std::min<uint32_t>(kMilestoneBuckets - 1u, (out_t - 300u) / 100u);
            for (uint32_t b = 0u; b <= top; ++b) ++ge[b];
        }
    }
};

struct AtomicHunterStats {
    std::atomic<uint64_t> deals{0ULL}, nodes{0ULL}, hits26{0ULL};
    std::atomic<uint64_t> sum_in{0ULL}, sum_out{0ULL}, sum_out_turns{0ULL};
    std::atomic<uint64_t> sum_dt{0ULL}, dt_ge_100{0ULL}, tail_p1_wins{0ULL};
    std::atomic<uint64_t> slow_finite_900{0ULL};
    std::atomic<uint32_t> max_dt{0u};
    std::array<std::atomic<uint64_t>, kMilestoneBuckets> ge{};

    AtomicHunterStats() { for (auto& g : ge) g.store(0ULL, std::memory_order_relaxed); }

    void flush_s8(const S8BatchStats& b) {
        if (b.deals == 0ULL) return;
        deals.fetch_add(b.deals, std::memory_order_relaxed);
        nodes.fetch_add(b.nodes, std::memory_order_relaxed);
        hits26.fetch_add(b.hits26, std::memory_order_relaxed);
        sum_in.fetch_add(b.sum_in, std::memory_order_relaxed);
        sum_out.fetch_add(b.sum_out, std::memory_order_relaxed);
        sum_out_turns.fetch_add(b.sum_out_turns, std::memory_order_relaxed);
        sum_dt.fetch_add(b.sum_dt, std::memory_order_relaxed);
        dt_ge_100.fetch_add(b.dt_ge_100, std::memory_order_relaxed);
        tail_p1_wins.fetch_add(b.tail_p1_wins, std::memory_order_relaxed);
        for (uint32_t i = 0u; i < kMilestoneBuckets; ++i) {
            if (b.ge[i] > 0ULL) ge[i].fetch_add(b.ge[i], std::memory_order_relaxed);
        }
        uint32_t cur = max_dt.load(std::memory_order_relaxed);
        while (b.max_dt > cur && !max_dt.compare_exchange_weak(cur, b.max_dt, std::memory_order_relaxed)) {}
    }

    S8BatchStats snapshot() const {
        S8BatchStats s{};
        s.deals         = deals.load(std::memory_order_relaxed);
        s.nodes         = nodes.load(std::memory_order_relaxed);
        s.hits26        = hits26.load(std::memory_order_relaxed);
        s.sum_in        = sum_in.load(std::memory_order_relaxed);
        s.sum_out       = sum_out.load(std::memory_order_relaxed);
        s.sum_out_turns = sum_out_turns.load(std::memory_order_relaxed);
        s.sum_dt        = sum_dt.load(std::memory_order_relaxed);
        s.dt_ge_100     = dt_ge_100.load(std::memory_order_relaxed);
        s.tail_p1_wins  = tail_p1_wins.load(std::memory_order_relaxed);
        s.max_dt        = max_dt.load(std::memory_order_relaxed);
        for (uint32_t i = 0u; i < kMilestoneBuckets; ++i) s.ge[i] = ge[i].load(std::memory_order_relaxed);
        return s;
    }
};

struct HunterStats {
    std::string            worker_id      = "W00";
    bench::BenchSliceStats gpu{};
    uint64_t               gpu_slow_deals = 0ULL;
    S8BatchStats           s8{};
    uint64_t               raw_tail_evals = 0ULL;
    uint64_t               raw_tail_hist[kRawTailBins] = {};

    void add_gpu_slice(const bench::BenchSliceStats& sl, uint64_t raw_slow) {
        bench::accumulate_slice_stats(gpu, sl); gpu_slow_deals += raw_slow;
    }
    void add_raw_tail_hit(uint32_t tricks) {
        if (tricks >= kRawTailMinTricks) ++raw_tail_hist[std::min<uint32_t>(kRawTailBins - 1u, (tricks - kRawTailMinTricks) / 10u)];
    }
    void add_raw_tail(uint64_t evals, const uint64_t hist[kRawTailBins]) {
        raw_tail_evals += evals;
        for (uint32_t i = 0u; i < kRawTailBins; ++i) raw_tail_hist[i] += hist[i];
    }

    void add_s8(const S8BatchStats& b) {
        s8.deals += b.deals; s8.nodes += b.nodes; s8.hits26 += b.hits26;
        s8.sum_in += b.sum_in; s8.sum_out += b.sum_out; s8.sum_out_turns += b.sum_out_turns;
        s8.sum_dt += b.sum_dt; s8.dt_ge_100 += b.dt_ge_100; s8.tail_p1_wins += b.tail_p1_wins;
        s8.max_dt = std::max(s8.max_dt, b.max_dt);
        for (uint32_t i = 0u; i < kMilestoneBuckets; ++i) s8.ge[i] += b.ge[i];
    }

    double gpu_mean_tricks() const { return gpu.finite_games ? static_cast<double>(gpu.sum_tricks) / gpu.finite_games : 0.0; }
    double gpu_mean_turns()  const { return gpu.finite_games ? static_cast<double>(gpu.sum_turns) / gpu.finite_games : 0.0; }
    double gpu_turns_per_t() const { return gpu.sum_tricks ? static_cast<double>(gpu.sum_turns) / gpu.sum_tricks : 0.0; }
    double gpu_p1_win_pct()  const { return gpu.finite_games ? (100.0 * gpu.p1_wins) / gpu.finite_games : 0.0; }
    double s8_mean_dt()      const { return s8.deals ? static_cast<double>(s8.sum_dt) / s8.deals : 0.0; }
    double s8_tail_p1_pct()  const { return s8.deals ? (100.0 * s8.tail_p1_wins) / s8.deals : 0.0; }
};

inline double ols_neg_slope(const double* xs, const double* ys, uint32_t n) {
    if (n < 2u) return 0.0;
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (uint32_t i = 0u; i < n; ++i) { sx += xs[i]; sy += ys[i]; sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i]; }
    const double den = static_cast<double>(n) * sxx - sx * sx;
    return (den > 1e-12) ? -((static_cast<double>(n) * sxy - sx * sy) / den) : 0.0;
}

// Empirical log-linear OLS lambda over survival S(t_k) = sum_{b=k}^{51} hist[b], t_k in [200, 300] (S >= 10).
// Exact for both 52-bin files and legacy 32-bin files (where hist[31]=310+ and hist[32..51]=0).
inline double estimate_gpu_lambda(const uint64_t hist[kGpuHistBins]) {
    double xs[12], ys[12];
    uint32_t n = 0u;
    uint64_t surv = 0ULL;
    for (uint32_t b = 31u; b < kGpuHistBins; ++b) surv += hist[b];
    for (int k = 30; k >= 20; --k) {
        surv += hist[k];
        if (surv >= 10ULL) { xs[n] = 10.0 * k; ys[n] = std::log(static_cast<double>(surv)); ++n; }
    }
    return ols_neg_slope(xs, ys, n);
}

// Empirical log-linear OLS lambda over deep-tail survival S(t_k) = sum_{b=k}^{51} hist[b], t_k in [320, 500] (S >= 10).
// Starts at bin 32 (t=320) so legacy pre-v1.1 310+ overflow counts in hist[31] cannot contaminate the tail fit.
inline double estimate_gpu_tail_lambda(const uint64_t hist[kGpuHistBins]) {
    double xs[20], ys[20];
    uint32_t n = 0u;
    uint64_t surv = hist[kGpuHistBins - 1u];
    for (int k = static_cast<int>(kGpuHistBins) - 2; k >= 32; --k) {
        surv += hist[k];
        if (surv >= 10ULL) { xs[n] = 10.0 * k; ys[n] = std::log(static_cast<double>(surv)); ++n; }
    }
    return ols_neg_slope(xs, ys, n);
}

// Empirical log-linear OLS lambda over unsampled 500+ raw deep-tail survival S(t_k) = sum_{b=k}^{40} hist[b],
// t_k = 500 + 10*k in [500, 890] (S >= 10; bin 40 holds 900+ including >= 2,048 finite slow deals).
inline double estimate_gpu_deep_tail_lambda(const uint64_t hist[kRawTailBins]) {
    double xs[kRawTailBins], ys[kRawTailBins];
    uint32_t n = 0u;
    uint64_t surv = hist[kRawTailBins - 1u];
    for (int k = static_cast<int>(kRawTailBins) - 2; k >= 0; --k) {
        surv += hist[k];
        if (surv >= 10ULL) { xs[n] = static_cast<double>(kRawTailMinTricks + 10u * static_cast<uint32_t>(k)); ys[n] = std::log(static_cast<double>(surv)); ++n; }
    }
    return ols_neg_slope(xs, ys, n);
}

// Empirical log-linear OLS lambda over S_8 milestone counts ge_300..ge_1000 (N >= 5).
inline double estimate_s8_lambda(const uint64_t ge[kMilestoneBuckets]) {
    double xs[kMilestoneBuckets], ys[kMilestoneBuckets];
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < kMilestoneBuckets; ++i) {
        if (ge[i] >= 5ULL) { xs[n] = 100.0 * (3u + i); ys[n] = std::log(static_cast<double>(ge[i])); ++n; }
    }
    return ols_neg_slope(xs, ys, n);
}

inline bool load_hunter_stats(const char* path, HunterStats& st) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = trim_ws(line.substr(0u, eq)), v = trim_ws(line.substr(eq + 1u));
        const uint64_t u64 = std::strtoull(v.c_str(), nullptr, 10);
        if (k == "worker_id")             st.worker_id       = sanitize_worker_id(v);
        else if (k == "gpu_finite_games") st.gpu.finite_games = u64;
        else if (k == "gpu_slow_deals")   st.gpu_slow_deals   = u64;
        else if (k == "gpu_sum_tricks")   st.gpu.sum_tricks   = u64;
        else if (k == "gpu_sum_turns")    st.gpu.sum_turns    = u64;
        else if (k == "gpu_p1_wins")      st.gpu.p1_wins      = u64;
        else if (k.rfind("gpu_hist_", 0u) == 0u) {
            const uint32_t idx = static_cast<uint32_t>(std::strtoul(k.c_str() + 9u, nullptr, 10));
            if (idx < kGpuHistBins) st.gpu.hist[idx] = u64;
        }
        else if (k == "s8_deals")         st.s8.deals         = u64;
        else if (k == "s8_nodes")         st.s8.nodes         = u64;
        else if (k == "s8_hits26")        st.s8.hits26        = u64;
        else if (k == "s8_sum_in")        st.s8.sum_in        = u64;
        else if (k == "s8_sum_out")       st.s8.sum_out       = u64;
        else if (k == "s8_sum_out_turns") st.s8.sum_out_turns = u64;
        else if (k == "s8_sum_dt")        st.s8.sum_dt        = u64;
        else if (k == "s8_max_dt")        st.s8.max_dt        = static_cast<uint32_t>(u64);
        else if (k == "s8_dt_ge_100")     st.s8.dt_ge_100     = u64;
        else if (k == "s8_tail_p1_wins")  st.s8.tail_p1_wins  = u64;
        else if (k.rfind("s8_ge_", 0u) == 0u) {
            const uint32_t thr = static_cast<uint32_t>(std::strtoul(k.c_str() + 6u, nullptr, 10));
            if (thr >= 300u && thr <= 1000u && (thr % 100u) == 0u) st.s8.ge[(thr - 300u) / 100u] = u64;
        }
        else if (k == "raw_tail_evals")   st.raw_tail_evals = u64;
        else if (k.rfind("raw_tail_", 0u) == 0u) {
            const uint32_t thr = static_cast<uint32_t>(std::strtoul(k.c_str() + 9u, nullptr, 10));
            if (thr >= kRawTailMinTricks && ((thr - kRawTailMinTricks) % 10u) == 0u) {
                const uint32_t idx = (thr - kRawTailMinTricks) / 10u;
                if (idx < kRawTailBins) st.raw_tail_hist[idx] = u64;
            }
        }
    }
    return true;
}

inline bool save_hunter_stats(const char* path, const HunterStats& st) {
    std::string out;
    out.reserve(4096u);
    out += "# BMN Open-Science Telemetry (Zero-PII)\n";
    bench::appendf(out, "worker_id=%s\ngpu_finite_games=%llu\ngpu_slow_deals=%llu\ngpu_sum_tricks=%llu\n"
                        "gpu_sum_turns=%llu\ngpu_p1_wins=%llu\ngpu_mean_tricks=%.4f\ngpu_mean_turns=%.4f\n"
                        "gpu_turns_per_trick=%.4f\ngpu_p1_win_pct=%.4f\ngpu_lambda_hat=%.6f\n"
                        "gpu_tail_lambda_hat=%.6f\n",
                   sanitize_worker_id(st.worker_id).c_str(),
                   static_cast<unsigned long long>(st.gpu.finite_games),
                   static_cast<unsigned long long>(st.gpu_slow_deals),
                   static_cast<unsigned long long>(st.gpu.sum_tricks),
                   static_cast<unsigned long long>(st.gpu.sum_turns),
                   static_cast<unsigned long long>(st.gpu.p1_wins),
                   st.gpu_mean_tricks(), st.gpu_mean_turns(), st.gpu_turns_per_t(),
                   st.gpu_p1_win_pct(), estimate_gpu_lambda(st.gpu.hist),
                   estimate_gpu_tail_lambda(st.gpu.hist));
    for (uint32_t i = 0u; i < kGpuHistBins; ++i) {
        bench::appendf(out, "gpu_hist_%u=%llu\n", i, static_cast<unsigned long long>(st.gpu.hist[i]));
    }
    bench::appendf(out, "s8_deals=%llu\ns8_nodes=%llu\ns8_hits26=%llu\ns8_sum_in=%llu\ns8_sum_out=%llu\n"
                        "s8_sum_out_turns=%llu\ns8_sum_dt=%llu\ns8_max_dt=%u\ns8_dt_ge_100=%llu\n"
                        "s8_tail_p1_wins=%llu\ns8_mean_dt=%.3f\ns8_tail_p1_win_pct=%.3f\ns8_lambda_hat=%.6f\n",
                   static_cast<unsigned long long>(st.s8.deals), static_cast<unsigned long long>(st.s8.nodes),
                   static_cast<unsigned long long>(st.s8.hits26), static_cast<unsigned long long>(st.s8.sum_in),
                   static_cast<unsigned long long>(st.s8.sum_out), static_cast<unsigned long long>(st.s8.sum_out_turns),
                   static_cast<unsigned long long>(st.s8.sum_dt), st.s8.max_dt,
                   static_cast<unsigned long long>(st.s8.dt_ge_100),
                   static_cast<unsigned long long>(st.s8.tail_p1_wins),
                   st.s8_mean_dt(), st.s8_tail_p1_pct(), estimate_s8_lambda(st.s8.ge));
    for (uint32_t i = 0u; i < kMilestoneBuckets; ++i) {
        bench::appendf(out, "s8_ge_%u=%llu\n", 300u + 100u * i, static_cast<unsigned long long>(st.s8.ge[i]));
    }
    bench::appendf(out, "raw_tail_evals=%llu\ngpu_deep_tail_lambda_hat=%.6f\n",
                   static_cast<unsigned long long>(st.raw_tail_evals),
                   estimate_gpu_deep_tail_lambda(st.raw_tail_hist));
    for (uint32_t i = 0u; i < kRawTailBins; ++i) {
        bench::appendf(out, "raw_tail_%u=%llu\n", kRawTailMinTricks + 10u * i,
                       static_cast<unsigned long long>(st.raw_tail_hist[i]));
    }
    return atomic_write_text(path, out);
}

inline HunterStats make_stats_snapshot(const HunterStats& base, const std::string& wid,
                                       const HunterStats& sess_gpu, const AtomicHunterStats& a_s8) {
    HunterStats snap = base;
    snap.worker_id = sanitize_worker_id(wid);
    snap.add_gpu_slice(sess_gpu.gpu, sess_gpu.gpu_slow_deals);
    snap.add_s8(a_s8.snapshot());
    snap.add_raw_tail(sess_gpu.raw_tail_evals, sess_gpu.raw_tail_hist);
    snap.raw_tail_hist[kRawTailBins - 1u] += a_s8.slow_finite_900.load(std::memory_order_relaxed);
    return snap;
}

} // namespace bmn::hunter
