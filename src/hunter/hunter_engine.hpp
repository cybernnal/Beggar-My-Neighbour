#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "bench_stages.hpp"
#include "hunter_io.hpp"

namespace bmn::hunter {

inline bool states_equal_64(const GameState64& a, const GameState64& b) {
    return a.mask[0] == b.mask[0] && a.mask[1] == b.mask[1] && a.vals[0] == b.vals[0] &&
           a.vals[1] == b.vals[1] && a.len[0] == b.len[0] && a.len[1] == b.len[1] && a.active == b.active;
}

inline uint32_t choose_hunter_threads(const bench::CpuTopology& topo, const HunterConfig& cfg,
                                      std::vector<uint32_t>& out_pins) {
    if (cfg.threads > 0u) {
        const auto& src = (cfg.use_smt || cfg.threads > topo.phys_p_ids.size()) ? topo.all_p_ids : topo.phys_p_ids;
        const uint32_t n = std::max(1u, std::min(cfg.threads, std::max(1u, topo.all_p_count)));
        out_pins.assign(src.begin(), src.begin() + std::min<size_t>(n, src.size()));
        return n;
    }
    if (!topo.is_hybrid && cfg.use_smt && topo.all_p_count > topo.phys_p_count + 2u) {
        const uint32_t n = topo.all_p_count - 2u; // Leave >=2 threads free for CUDA + OS
        out_pins.assign(topo.all_p_ids.begin(), topo.all_p_ids.begin() + std::min<size_t>(n, topo.all_p_ids.size()));
        return n;
    }
    out_pins = topo.phys_p_ids;
    return std::max(1u, topo.phys_p_count);
}

inline int run_hunter_loop(const bench::SysInfo& sys, const bench::BenchGpuInfo& gpu,
                           const bench::NvmlDyn& nvml, bench::BenchGpuCtx& ctx,
                           const HunterConfig& cfg, double max_sec_override) {
    StayAwakeGuard stay_awake;
    bench::NvmlAccumulator acc{};
    uint32_t soft_throttles = 0u, last_temp_c = 0u;
    double last_power_w = 0.0;
    std::string stop_reason, err;
    if (!check_hunter_guards(nvml, acc, sys.is_desktop, true, cfg, soft_throttles, last_temp_c, last_power_w, stop_reason)) {
        std::fprintf(stderr, "[SAFETY STOP] %s\n", stop_reason.c_str()); return 2;
    }

    HunterCheckpoint ck{};
    const bool had_ckpt = load_hunter_ckpt("hunter_ckpt.txt", ck);
    ck.worker_id = sanitize_worker_id(cfg.worker_id);
    HunterStats base_stats{}, sess_gpu_stats{};
    if (!load_hunter_stats(kStatsPath, base_stats)) load_hunter_stats("hunter_stats.txt", base_stats);
    AtomicHunterStats a_s8{};
    std::vector<uint64_t> masks, rngs;
    std::vector<uint32_t> vals, pins;
    const bool resumed = had_ckpt && ck.session_salt != 0ULL &&
                         load_gpu_state_bin("hunter_state.bin", ctx.persistent_threads, ck.session_salt, masks, vals, rngs);
    if (resumed) {
        ++ck.run_index;
        std::printf("[Resume] Loaded hunter_state.bin (worker=%s, run=%llu, prev_raw=%.2fB, best=%u/%u)\n",
                    ck.worker_id.c_str(), static_cast<unsigned long long>(ck.run_index),
                    static_cast<double>(ck.total_raw_evals) / 1.0e9, ck.best_tricks, ck.best_turns);
    } else {
        ck.session_salt = generate_session_salt();
        ck.run_index = had_ckpt ? (ck.run_index + 1ULL) : 1ULL;
        ck.persistent_threads = ctx.persistent_threads;
        fill_disjoint_gpu_seeds(ctx.persistent_threads, ck.worker_id, ck.session_salt, ck.run_index, masks, vals, rngs);
        std::printf("[Start] Fresh disjoint session (worker=%s, salt=%016llx, run=%llu)\n",
                    ck.worker_id.c_str(), static_cast<unsigned long long>(ck.session_salt),
                    static_cast<unsigned long long>(ck.run_index));
    }
    if (!bench::bench_gpu_upload_seeds(ctx, masks.data(), vals.data(), rngs.data(), err)) {
        std::fprintf(stderr, "[ERROR] %s\n", err.c_str()); return 1;
    }

    const uint32_t n_workers = choose_hunter_threads(sys.topo, cfg, pins);
    uint32_t cur_t_cut = cfg.t_cut;
    const uint32_t active_q = bench::sanitize_quantum(cfg.quantum);
    const double budget_sec = (max_sec_override > 0.0) ? max_sec_override : (cfg.max_hours * 3600.0);
    const auto lim = compute_hunter_limits(nvml.info(), sys.is_desktop, cfg);
    std::printf("[Hunt] GPU=%s | %uT (%s) | T_cut=%u | Q=%u | soft=%uC hard=%uC%s | budget=%s | Ctrl+C to stop & save\n",
                gpu.selected.name.c_str(), n_workers, cfg.use_smt ? "SMT" : "phys", cur_t_cut, active_q,
                lim.soft_c, lim.hard_c, cfg.quiet_mode ? " [QUIET]" : "",
                (budget_sec > 0.0) ? (std::to_string(static_cast<uint64_t>(budget_sec)) + "s").c_str() : "unlimited");
    std::fflush(stdout);

    std::mutex q_mtx, io_mtx;
    std::condition_variable q_cv;
    std::deque<bench::BenchHit> queue;
    bool prod_done = false;
    std::atomic<uint64_t> a_mism{0ULL}, a_cycles{0ULL}, a_raw_now{ck.total_raw_evals};
    std::atomic<uint32_t> a_best_t{ck.best_tricks}, a_best_turns{ck.best_turns}, a_temp_now{last_temp_c};
    std::atomic<uint32_t> a_pwr_mw{static_cast<uint32_t>(last_power_w * 1000.0)}, active_batches{0u};
    uint32_t best_turns_seen = ck.best_turns;
    const auto t_start = bench::BenchClock::now();
    const uint64_t base_raw = ck.total_raw_evals, base_eff = ck.total_eff_evals;
    const double base_wall = ck.total_wall_sec;

    std::vector<std::thread> workers;
    for (uint32_t t = 0u; t < n_workers; ++t) {
        workers.emplace_back([&, t]() {
            if (t < pins.size()) bench::pin_bench_thread(pins[t]);
            SpineWorkspace ws;
            ws.reserve_default();
            std::array<bench::BenchHit, 32> batch{};
            while (true) {
                size_t cnt = 0u;
                {
                    std::unique_lock<std::mutex> lk(q_mtx);
                    q_cv.wait(lk, [&]() { return !queue.empty() || prod_done; });
                    while (cnt < batch.size() && !queue.empty()) { batch[cnt++] = queue.front(); queue.pop_front(); }
                    if (cnt == 0u && prod_done) break;
                    if (cnt > 0u) active_batches.fetch_add(1u, std::memory_order_acq_rel);
                }
                S8BatchStats bs{};
                uint64_t lm = 0ULL;
                auto record_cand = [&](const GameState64& cand, const GameState64& origin_st, uint32_t origin_t) {
                    VerifiedDeal vd{};
                    if (!verify_elite_deal(cand, vd)) { ++lm; return; }
                    std::lock_guard<std::mutex> ilk(io_mtx);
                    const double w_now = base_wall + std::chrono::duration<double>(bench::BenchClock::now() - t_start).count();
                    const bool is_best_t = (vd.tricks > ck.best_tricks) || (vd.tricks == ck.best_tricks && vd.turns > ck.best_turns);
                    const bool is_best_u = (vd.turns > best_turns_seen);
                    if (is_best_u) { best_turns_seen = vd.turns; a_best_turns.store(best_turns_seen, std::memory_order_relaxed); }
                    if (is_best_t) {
                        ck.best_tricks = vd.tricks; ck.best_turns = vd.turns; ck.best_p1 = vd.p1; ck.best_p2 = vd.p2;
                        a_best_t.store(vd.tricks, std::memory_order_relaxed);
                        std::printf("[NEW BEST] %u tricks / %u turns (EXACT) | P1=%s P2=%s\n",
                                    vd.tricks, vd.turns, vd.p1.c_str(), vd.p2.c_str());
                        std::fflush(stdout);
                    }
                    if (vd.tricks >= kMinPeakLogTricks || is_best_t || is_best_u || vd.turns > kWorldRecTurns) {
                        append_hunter_peak(kPeaksPath, ck.worker_id, ck.session_salt, vd, w_now,
                                           a_raw_now.load(std::memory_order_relaxed), a_temp_now.load(std::memory_order_relaxed),
                                           a_pwr_mw.load(std::memory_order_relaxed) / 1000.0);
                    }
                    if (vd.tricks >= kAlertTricks || vd.tricks > kWorldRecTricks || vd.turns > kWorldRecTurns) {
                        write_world_record_alert(kWorldRecPath, ck.worker_id, ck.session_salt,
                                                 vd, w_now, a_raw_now.load(std::memory_order_relaxed), &origin_st, origin_t);
                    }
                };
                for (size_t i = 0u; i < cnt; ++i) {
                    const auto st = bench::unpack_26(batch[i].mask, batch[i].vals);
                    uint32_t in_t = batch[i].tricks;
                    if ((batch[i].flags & bench::kBenchHitFlagSlow) != 0u) {
                        const auto gr = simulate_game_64(st, bench::kBenchFastCutoff, T_max);
                        if (gr.status == GameStatus::INFINITE_CYCLE || gr.status == GameStatus::TRUNCATED_TMAX) {
                            a_cycles.fetch_add(1ULL, std::memory_order_relaxed);
                            std::lock_guard<std::mutex> ilk(io_mtx);
                            const double w_now = base_wall + std::chrono::duration<double>(bench::BenchClock::now() - t_start).count();
                            write_infinite_cycle_alert(kInfCyclePath, ck.worker_id, ck.session_salt, st, gr, w_now,
                                                       a_raw_now.load(std::memory_order_relaxed), a_temp_now.load(std::memory_order_relaxed),
                                                       a_pwr_mw.load(std::memory_order_relaxed) / 1000.0);
                            continue;
                        }
                        if (gr.status != GameStatus::FINITE) continue;
                        if (gr.tricks >= kRawTailMinTricks) a_s8.slow_finite_900.fetch_add(1ULL, std::memory_order_relaxed);
                        in_t = gr.tricks;
                    }
                    const auto hr = harvest_spine_s8(st, in_t, ws);
                    if (!hr.valid_finite || hr.invariant_mismatches != 0u) { lm += std::max(1u, hr.invariant_mismatches); continue; }
                    bs.add_deal(in_t, hr);
                    const uint32_t bt = hr.best_tricks_res.tricks, bu = hr.best_turns_res.turns;
                    if (bt >= kMinPeakLogTricks || bt >= a_best_t.load(std::memory_order_relaxed) ||
                        hr.best_tricks_res.turns > kWorldRecTurns || hr.best_tricks_res.turns > a_best_turns.load(std::memory_order_relaxed)) {
                        record_cand(hr.best_tricks_state, st, in_t);
                    }
                    if (!states_equal_64(hr.best_turns_state, hr.best_tricks_state) &&
                        (bu > kWorldRecTurns || bu > a_best_turns.load(std::memory_order_relaxed) || hr.best_turns_res.tricks >= kMinPeakLogTricks)) {
                        record_cand(hr.best_turns_state, st, in_t);
                    }
                }
                a_s8.flush_s8(bs);
                if (lm > 0ULL) a_mism.fetch_add(lm, std::memory_order_relaxed);
                if (cnt > 0u) active_batches.fetch_sub(1u, std::memory_order_acq_rel);
            }
        });
    }

    uint64_t target_evals = bench::kBenchInitSliceEvals, sess_raw = 0ULL, sess_dropped = 0ULL, slice_idx = 0ULL;
    uint32_t clean_slices = 0u, cur_slot = 0u;
    size_t q_depth = 0u;
    double sess_eff = 0.0;
    auto last_log = t_start, last_ckpt = t_start;
    bool gpu_err = false, in_flight = false;
    auto save_all = [&](const std::string& reason) {
        const double elapsed = std::chrono::duration<double>(bench::BenchClock::now() - t_start).count();
        const double raw_mps = (elapsed > 0.0) ? ((sess_raw / 1.0e6) / elapsed) : 0.0;
        const double eff_day = (elapsed > 0.0) ? ((sess_eff / elapsed) * 86400.0) : 0.0;
        if (!gpu_err && bench::bench_gpu_readback_seeds(ctx, masks.data(), vals.data(), rngs.data(), err)) {
            save_gpu_state_bin("hunter_state.bin", ck.session_salt, ck.run_index, masks, vals, rngs);
        } else if (gpu_err) {
            ck.session_salt = 0ULL; // Force fresh disjoint salt on next start (zero replay after CUDA error)
        }
        std::lock_guard<std::mutex> ilk(io_mtx);
        ck.total_raw_evals = base_raw + sess_raw; ck.total_eff_evals = base_eff + static_cast<uint64_t>(sess_eff); ck.total_wall_sec = base_wall + elapsed;
        save_hunter_ckpt("hunter_ckpt.txt", ck);
        const HunterStats snap = make_stats_snapshot(base_stats, ck.worker_id, sess_gpu_stats, a_s8);
        save_hunter_stats(kStatsPath, snap);
        write_hunter_summary(kSummaryPath, ck, snap, sys, gpu, nvml.info(), acc, cfg, cur_t_cut,
                             n_workers, raw_mps, eff_day, a_s8.deals.load(std::memory_order_relaxed),
                             sess_dropped, a_mism.load(), a_cycles.load(), reason);
    };

    bench::BenchSliceResult sl{};
    auto collect_one = [&](uint32_t slot) -> bool {
        if (!bench::bench_gpu_collect_slice(ctx, slot, sl, stop_reason)) { gpu_err = true; return false; }
        sess_raw += sl.evals_done;
        if (sl.stats_collected) sess_gpu_stats.add_gpu_slice(sl.stats, sl.raw_slow);
        a_raw_now.store(base_raw + sess_raw, std::memory_order_relaxed);
        const uint32_t sl_tcut = (sl.t_cut > 0u) ? sl.t_cut : cur_t_cut;
        sess_eff += static_cast<double>(sl.evals_done) * (1.0 + 0.032 * static_cast<double>(1165u - sl_tcut));
        uint64_t slice_drop = (sl.raw_slow - sl.copied_slow) + (sl.raw_hits - sl.copied_hits);
        const bool track_deep = (sl.raw_hits == sl.copied_hits && sl_tcut <= kRawTailMinTricks);
        if (track_deep) sess_gpu_stats.raw_tail_evals += sl.evals_done;
        size_t q_before = 0u;
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            q_before = queue.size();
            for (uint32_t i = 0u; i < sl.copied_slow; ++i) queue.push_front(sl.slow[i]);
            for (uint32_t i = 0u; i < sl.copied_hits; ++i) {
                if (track_deep && sl.hits[i].tricks >= kRawTailMinTricks) sess_gpu_stats.add_raw_tail_hit(sl.hits[i].tricks);
                if (sl.hits[i].tricks >= 700u) queue.push_front(sl.hits[i]);
                else if (queue.size() < bench::kHitQueueCap) queue.push_back(sl.hits[i]);
                else ++slice_drop;
            }
            q_depth = queue.size();
        }
        q_cv.notify_all();
        if (slice_drop > 0ULL) { sess_dropped += slice_drop; cur_t_cut = std::min(340u, cur_t_cut + 2u); clean_slices = 0u; }
        else if (cur_t_cut > cfg.t_cut && q_before == 0u) { if (++clean_slices >= 60u) { cur_t_cut = std::max(cfg.t_cut, cur_t_cut - 2u); clean_slices = 0u; } }
        else { clean_slices = 0u; }
        target_evals = bench::next_safe_slice(target_evals, sl.elapsed_ms);
        return true;
    };
    auto submit_one = [&](uint32_t slot) -> bool {
        const bool sample_stats = ((slice_idx++ & 127ULL) == 0ULL);
        if (bench::bench_gpu_submit_slice(ctx, slot, target_evals, cur_t_cut, bench::kBenchFastCutoff, true, stop_reason, sample_stats, active_q)) return true;
        gpu_err = true; return false;
    };

    while (true) {
        const auto now = bench::BenchClock::now();
        const double elapsed = std::chrono::duration<double>(now - t_start).count();
        if (budget_sec > 0.0 && elapsed >= budget_sec) { stop_reason = "Time budget reached"; break; }
        const uint32_t prev_soft = soft_throttles;
        if (!check_hunter_guards(nvml, acc, sys.is_desktop, false, cfg, soft_throttles, last_temp_c, last_power_w, stop_reason)) break;
        a_temp_now.store(last_temp_c, std::memory_order_relaxed);
        a_pwr_mw.store(static_cast<uint32_t>(last_power_w * 1000.0), std::memory_order_relaxed);
        if (soft_throttles > prev_soft && in_flight) {
            if (!collect_one(cur_slot)) break;
            in_flight = false; Sleep(150); continue;
        }
        if (in_flight && std::chrono::duration<double>(now - last_ckpt).count() >= 300.0) {
            if (!collect_one(cur_slot)) break;
            in_flight = false; last_ckpt = now;
            for (int w = 0; w < 20; ++w) {
                bool empty_q = false;
                { std::lock_guard<std::mutex> lk(q_mtx); empty_q = queue.empty(); }
                if (empty_q && active_batches.load(std::memory_order_acquire) == 0u) break;
                Sleep(10);
            }
            save_all("Running"); continue;
        }
        const uint32_t sub_slot = in_flight ? (cur_slot ^ 1u) : cur_slot;
        if (!submit_one(sub_slot)) break;
        if (in_flight) { if (!collect_one(cur_slot)) break; cur_slot = sub_slot; } else { in_flight = true; }
        if (std::chrono::duration<double>(now - last_log).count() >= 30.0) {
            last_log = now;
            const double raw_mps = (elapsed > 0.0) ? ((sess_raw / 1.0e6) / elapsed) : 0.0;
            const double eff_day = (elapsed > 0.0) ? ((sess_eff / elapsed) * 86400.0) : 0.0;
            std::printf("[%5.0fs] %.1fM/s (%.2fe15/d) | T%u q=%zu | s8=%llu | best=%u | %uC %.0fW | drop=%llu mism=%llu\n",
                        elapsed, raw_mps, eff_day / 1.0e15, cur_t_cut, q_depth,
                        static_cast<unsigned long long>(a_s8.deals.load(std::memory_order_relaxed)), a_best_t.load(),
                        last_temp_c, last_power_w, static_cast<unsigned long long>(sess_dropped),
                        static_cast<unsigned long long>(a_mism.load()));
            std::fflush(stdout);
        }
    }

    if (in_flight) { if (!gpu_err) collect_one(cur_slot); else { std::string derr; bench::bench_gpu_drain(ctx, derr); } }
    { std::lock_guard<std::mutex> lk(q_mtx); prod_done = true; }
    q_cv.notify_all();
    for (auto& th : workers) th.join();
    save_all(stop_reason);
    std::printf("[Exit] %s | Saved hunter_ckpt.txt, hunter_state.bin, %s, %s (best=%u/%u, cum_raw=%.2fB)\n",
                stop_reason.c_str(), kStatsPath, kSummaryPath, ck.best_tricks, ck.best_turns,
                static_cast<double>(ck.total_raw_evals) / 1.0e9);
    std::fflush(stdout); return gpu_err ? 1 : 0;
}

} // namespace bmn::hunter
