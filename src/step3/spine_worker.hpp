#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "bmn/final_verify.hpp"
#include "bmn/pcore_affinity.hpp"
#include "bmn/spine_harvester.hpp"
#include "spine_hunter_io.hpp"
#include "spine_kernel.hpp"

namespace bmn::spine {

class SpinePool {
public:
    SpinePool(const SpineCliCfg& cfg, Watchdog& wd, const PCoreTopology& topo,
              uint32_t num_threads, std::vector<PeakDeal> init_archive,
              DealKeySet init_keys, const SpineCkpt& ckpt)
        : cfg_(cfg), wd_(wd), topo_(topo), num_threads_(num_threads),
          queue_(kQueueCap), archive_(std::move(init_archive)),
          archive_keys_(std::move(init_keys)),
          prior_s8_deals_(ckpt.s8_deals), prior_s8_nodes_(ckpt.s8_nodes),
          prior_s8_hits26_(ckpt.s8_hits26), prior_stage2_evals_(ckpt.stage2_evals),
          prior_stage2_cycles_(ckpt.stage2_cycles) {
        for (const auto& d : archive_) {
            if (d.tricks >= cfg_.min_log || d.tricks > kNesslerTricks || d.turns > kNesslerTurns) {
                logged_keys_.insert(DealKey{d.mask, d.vals});
            }
        }
        if (!archive_.empty()) {
            best_tricks_ = archive_.front().tricks;
            best_turns_  = archive_.front().turns;
            format_pair_26(archive_.front().mask, archive_.front().vals, best_p1_, best_p2_);
            update_floor_locked();
        } else if (ckpt.best_tricks > 0u && !ckpt.best_p1.empty()) {
            best_tricks_ = ckpt.best_tricks; best_turns_ = ckpt.best_turns;
            best_p1_ = ckpt.best_p1; best_p2_ = ckpt.best_p2;
        }
        start_time_ = std::chrono::steady_clock::now();
        workers_.reserve(num_threads_);
        for (uint32_t w = 0u; w < num_threads_; ++w) workers_.emplace_back([this, w]() { worker_loop(w); });
    }

    ~SpinePool() { stop(false); }

    void update_gpu_telemetry(uint64_t total_raw, float max_slice_ms, uint32_t gpu_c) {
        total_raw_evals_.store(total_raw, std::memory_order_relaxed);
        max_slice_ms_x10_.store(static_cast<uint32_t>(max_slice_ms * 10.0f), std::memory_order_relaxed);
        last_gpu_c_.store(gpu_c, std::memory_order_relaxed);
    }

    size_t enqueue_batch(const GpuSpineHit* items, uint32_t count, uint64_t& dropped_out) {
        size_t qsize = 0u; uint64_t dropped = 0ULL;
        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            for (uint32_t i = 0u; i < count; ++i) {
                if (q_count_ < kQueueCap) {
                    queue_[q_tail_] = items[i];
                    q_tail_ = (q_tail_ + 1u) % kQueueCap;
                    ++q_count_;
                } else { ++dropped; }
            }
            qsize = q_count_;
        }
        if (dropped > 0ULL) dropped_hits_.fetch_add(dropped, std::memory_order_relaxed);
        dropped_out = dropped;
        if (count > dropped) q_cv_.notify_all();
        return qsize;
    }

    void stop(bool drain) {
        {
            std::lock_guard<std::mutex> lk(q_mtx_);
            if (stopped_) return;
            closing_ = true; drain_ = drain; stopped_ = true;
        }
        q_cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
        workers_.clear();
    }

    bool save_outputs_atomic(uint64_t total_raw, uint64_t run_idx, uint64_t seed, uint32_t t_cut) {
        std::vector<PeakDeal> snap;
        SpineCkpt ck{};
        {
            std::lock_guard<std::mutex> lk(arch_mtx_);
            snap = archive_;
            ck.best_tricks = best_tricks_; ck.best_turns = best_turns_;
            ck.best_p1 = best_p1_; ck.best_p2 = best_p2_;
        }
        ck.run_index = run_idx; ck.rng_seed = seed; ck.raw_evals = total_raw; ck.t_cut = t_cut;
        ck.s8_deals      = prior_s8_deals_ + sess_s8_deals_.load(std::memory_order_relaxed);
        ck.s8_nodes      = prior_s8_nodes_ + sess_s8_nodes_.load(std::memory_order_relaxed);
        ck.s8_hits26     = prior_s8_hits26_ + sess_s8_hits26_.load(std::memory_order_relaxed);
        ck.stage2_evals  = prior_stage2_evals_ + sess_stage2_evals_.load(std::memory_order_relaxed);
        ck.stage2_cycles = prior_stage2_cycles_ + sess_stage2_cycles_.load(std::memory_order_relaxed);
        std::lock_guard<std::mutex> io_lk(io_mtx_);
        return save_peaks_atomic(cfg_.out_peaks, snap, total_raw, ck.s8_deals, wd_)
            && save_checkpoint_atomic(cfg_.ckpt_path, ck, wd_);
    }

    void snapshot_best(uint32_t& tr, uint32_t& tu, std::string& p1, std::string& p2,
                       std::vector<PeakDeal>* top5 = nullptr) const {
        std::lock_guard<std::mutex> lk(arch_mtx_);
        tr = best_tricks_; tu = best_turns_; p1 = best_p1_; p2 = best_p2_;
        if (top5) {
            const size_t n = std::min<size_t>(5u, archive_.size());
            top5->assign(archive_.begin(), archive_.begin() + static_cast<ptrdiff_t>(n));
        }
    }

    uint64_t sess_s8_deals() const { return sess_s8_deals_.load(std::memory_order_relaxed); }
    uint64_t sess_s8_nodes() const { return sess_s8_nodes_.load(std::memory_order_relaxed); }
    uint64_t sess_s8_hits26() const { return sess_s8_hits26_.load(std::memory_order_relaxed); }
    uint64_t sess_stage2_evals() const { return sess_stage2_evals_.load(std::memory_order_relaxed); }
    uint64_t sess_stage2_cycles() const { return sess_stage2_cycles_.load(std::memory_order_relaxed); }
    uint64_t mismatches() const { return mismatches_.load(std::memory_order_relaxed); }
    uint64_t dropped_hits() const { return dropped_hits_.load(std::memory_order_relaxed); }
    uint64_t records_logged() const { return records_logged_.load(std::memory_order_relaxed); }

private:
    void update_floor_locked() {
        archive_floor_.store(archive_.size() < cfg_.max_peaks ? 0u : archive_.back().tricks,
                             std::memory_order_relaxed);
    }

    void record_candidate(const GameState64& st, const GameResult& r, const char* kind) {
        uint64_t mask = 0ULL; uint32_t vals = 0u;
        if (!pack_deal_26(st, mask, vals) || !valid_deal_26(mask, vals)) {
            mismatches_.fetch_add(1ULL, std::memory_order_relaxed);
            return;
        }
        const bool is_log = (r.tricks >= cfg_.min_log || r.tricks > kNesslerTricks || r.turns > kNesslerTurns);
        if (r.tricks < archive_floor_.load(std::memory_order_relaxed) && !is_log) return;

        bool new_best = false, do_log = false;
        {
            std::lock_guard<std::mutex> lk(arch_mtx_);
            const DealKey key{mask, vals};
            if (archive_.size() < cfg_.max_peaks || r.tricks > archive_.back().tricks ||
                (r.tricks == archive_.back().tricks && r.turns > archive_.back().turns)) {
                if (archive_keys_.insert(key).second) {
                    archive_.push_back(PeakDeal{mask, vals, r.tricks, r.turns});
                    std::sort(archive_.begin(), archive_.end(), [](const PeakDeal& a, const PeakDeal& b) {
                        return a.tricks != b.tricks ? a.tricks > b.tricks : a.turns > b.turns;
                    });
                    while (archive_.size() > cfg_.max_peaks) {
                        archive_keys_.erase(DealKey{archive_.back().mask, archive_.back().vals});
                        archive_.pop_back();
                    }
                    update_floor_locked();
                }
            }
            if (r.tricks > best_tricks_ || (r.tricks == best_tricks_ && r.turns > best_turns_)) {
                best_tricks_ = r.tricks; best_turns_ = r.turns;
                format_pair_26(mask, vals, best_p1_, best_p2_);
                new_best = true;
            }
            if (is_log && logged_keys_.insert(key).second) do_log = true;
        }
        if (!new_best && !do_log) return;

        const VerifiedRecord rec = verify_record_state(st, true, T_max);
        if (!rec.is_valid_finite_deal() || rec.cpu64_result.tricks != r.tricks ||
            rec.cpu64_result.turns != r.turns) {
            mismatches_.fetch_add(1ULL, std::memory_order_relaxed);
            return;
        }
        if (is_nessler_deal(rec.p1, rec.p2)) return;
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
        if (new_best) {
            std::lock_guard<std::mutex> io_lk(io_mtx_);
            std::printf("[SPINE NEW BEST] tricks=%u turns=%u wall=%.1fs raw=%llu kind=%s P1=%s P2=%s\n",
                        r.tricks, r.turns, wall,
                        static_cast<unsigned long long>(total_raw_evals_.load(std::memory_order_relaxed)),
                        kind, rec.p1.c_str(), rec.p2.c_str());
            std::fflush(stdout);
        }
        if (do_log) {
            std::ostringstream tag;
            tag << kind << "|raw=" << total_raw_evals_.load(std::memory_order_relaxed)
                << "|wall=" << static_cast<uint64_t>(wall) << "s|gpu="
                << last_gpu_c_.load(std::memory_order_relaxed) << "C|maxSlice="
                << (static_cast<double>(max_slice_ms_x10_.load(std::memory_order_relaxed)) * 0.1) << "ms";
            std::string err;
            std::lock_guard<std::mutex> io_lk(io_mtx_);
            if (append_verified_record_log(cfg_.log_path, rec, tag.str(), &wd_, &err)) {
                records_logged_.fetch_add(1ULL, std::memory_order_relaxed);
                std::printf("[SPINE %s] tricks=%u turns=%u P1=%s P2=%s\n",
                            rec.is_record_candidate() ? "WORLD_RECORD" : "MILESTONE",
                            rec.cpu64_result.tricks, rec.cpu64_result.turns,
                            rec.p1.c_str(), rec.p2.c_str());
                std::fflush(stdout);
            } else {
                std::fprintf(stderr, "[SPINE] Failed to append record log: %s\n", err.c_str());
            }
        }
    }

    void worker_loop(uint32_t wid) {
        pin_current_thread_to_pcore(topo_, wid, num_threads_);
        SpineWorkspace ws; ws.reserve_default();
        const SpineHarvestOptions opts{};
        std::vector<GpuSpineHit> batch; batch.reserve(64u);

        while (true) {
            batch.clear();
            {
                std::unique_lock<std::mutex> lk(q_mtx_);
                q_cv_.wait(lk, [this]() { return q_count_ > 0u || closing_; });
                if (closing_ && (!drain_ || q_count_ == 0u)) break;
                const size_t take = std::min<size_t>(64u, q_count_);
                for (size_t i = 0u; i < take; ++i) {
                    batch.push_back(queue_[q_head_]);
                    q_head_ = (q_head_ + 1u) % kQueueCap;
                    --q_count_;
                }
            }
            for (const GpuSpineHit& h : batch) {
                if (!valid_deal_26(h.mask, h.vals)) { mismatches_.fetch_add(1ULL, std::memory_order_relaxed); continue; }
                const GameState64 st = unpack_deal_26(h.mask, h.vals);
                if ((h.flags & kHitFlagSlowStage2) != 0u) {
                    const GameResult r = simulate_game_64(st, T_fast, T_max);
                    sess_stage2_evals_.fetch_add(1ULL, std::memory_order_relaxed);
                    if (r.status == GameStatus::INFINITE_CYCLE) {
                        sess_stage2_cycles_.fetch_add(1ULL, std::memory_order_relaxed);
                        std::string p1, p2; format_pair_26(h.mask, h.vals, p1, p2);
                        std::lock_guard<std::mutex> io_lk(io_mtx_);
                        std::printf("[SPINE STAGE2 CYCLE] period=%u P1=%s P2=%s\n", r.cycle_period, p1.c_str(), p2.c_str());
                        std::fflush(stdout);
                    } else if (r.status == GameStatus::FINITE) {
                        record_candidate(st, r, "stage2_finite");
                        const SpineHarvestResult hr = harvest_spine_s8(st, r.tricks, ws, opts);
                        if (hr.valid_finite) record_candidate(hr.best_tricks_state, hr.best_tricks_res, "stage2_s8");
                    }
                    continue;
                }
                const SpineHarvestResult hr = harvest_spine_s8(st, h.tricks, ws, opts);
                sess_s8_deals_.fetch_add(1ULL, std::memory_order_relaxed);
                sess_s8_nodes_.fetch_add(hr.nodes_expanded, std::memory_order_relaxed);
                sess_s8_hits26_.fetch_add(hr.hits_26_found, std::memory_order_relaxed);
                if (hr.invariant_mismatches > 0u) mismatches_.fetch_add(hr.invariant_mismatches, std::memory_order_relaxed);
                if (hr.valid_finite) {
                    record_candidate(hr.best_tricks_state, hr.best_tricks_res, "spine_s8");
                    if (hr.best_turns_res.turns > hr.best_tricks_res.turns || hr.best_turns_res.turns > kNesslerTurns) {
                        record_candidate(hr.best_turns_state, hr.best_turns_res, "spine_s8_turns");
                    }
                }
            }
        }
    }

    SpineCliCfg cfg_; Watchdog& wd_; PCoreTopology topo_; uint32_t num_threads_;
    std::vector<GpuSpineHit> queue_;
    size_t q_head_ = 0u, q_tail_ = 0u, q_count_ = 0u;
    bool closing_ = false, drain_ = false, stopped_ = false;
    mutable std::mutex q_mtx_, arch_mtx_; std::mutex io_mtx_;
    std::condition_variable q_cv_;
    std::vector<PeakDeal> archive_; DealKeySet archive_keys_, logged_keys_;
    uint32_t best_tricks_ = 0u, best_turns_ = 0u; std::string best_p1_, best_p2_;
    std::atomic<uint32_t> archive_floor_{0u};
    uint64_t prior_s8_deals_ = 0ULL, prior_s8_nodes_ = 0ULL, prior_s8_hits26_ = 0ULL;
    uint64_t prior_stage2_evals_ = 0ULL, prior_stage2_cycles_ = 0ULL;
    std::atomic<uint64_t> sess_s8_deals_{0ULL}, sess_s8_nodes_{0ULL}, sess_s8_hits26_{0ULL};
    std::atomic<uint64_t> sess_stage2_evals_{0ULL}, sess_stage2_cycles_{0ULL};
    std::atomic<uint64_t> mismatches_{0ULL}, dropped_hits_{0ULL}, records_logged_{0ULL}, total_raw_evals_{0ULL};
    std::atomic<uint32_t> max_slice_ms_x10_{0u}, last_gpu_c_{0u};
    std::chrono::steady_clock::time_point start_time_{};
    std::vector<std::thread> workers_;
};

} // namespace bmn::spine
