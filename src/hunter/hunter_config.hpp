#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "bench_stages.hpp"
#include "bmn/bitboard64.hpp"

namespace bmn::hunter {

inline constexpr uint32_t kStateBinMagic   = 0x424D4E53u; // "BMNS"
inline constexpr uint32_t kStateBinVersion = 1u;

inline constexpr const char* kSummaryPath     = "reports/hunter_summary.txt";
inline constexpr const char* kStatsPath       = "reports/hunter_stats.txt";
inline constexpr const char* kPeaksPath       = "reports/hunter_peaks.txt";
inline constexpr const char* kWorldRecPath    = "reports/WORLD_RECORD_CANDIDATE.txt";
inline constexpr const char* kInfCyclePath    = "reports/INFINITE_CYCLE_FOUND.txt";
inline constexpr const char* kBenchReportPath = "reports/bmn_bench_report.txt";

struct HunterConfig {
    std::string worker_id   = "AUTO";
    bool        calibrated  = false;
    uint32_t    t_cut       = 260u;
    uint32_t    threads     = 0u; // 0 = auto
    bool        use_smt     = false;
    bool        quiet_mode  = false;
    double      max_hours   = 0.0; // 0.0 = unlimited
    uint32_t    soft_temp_c = 80u;
    uint32_t    hard_temp_c = 84u;
    uint32_t    quantum     = bench::kBenchQuantum;
};

struct HunterCheckpoint {
    std::string worker_id          = "W00";
    uint64_t    session_salt       = 0ULL;
    uint64_t    run_index          = 0ULL;
    uint32_t    persistent_threads = 0u;
    uint64_t    total_raw_evals    = 0ULL;
    uint64_t    total_eff_evals    = 0ULL;
    double      total_wall_sec     = 0.0;
    uint32_t    best_tricks        = 0u;
    uint32_t    best_turns         = 0u;
    std::string best_p1;
    std::string best_p2;
};

struct StateBinHeader {
    uint32_t magic              = kStateBinMagic;
    uint32_t version            = kStateBinVersion;
    uint32_t persistent_threads = 0u;
    uint32_t reserved           = 0u;
    uint64_t session_salt       = 0ULL;
    uint64_t run_index          = 0ULL;
    uint64_t checksum           = 0ULL;
};

inline uint64_t mix64(uint64_t x) {
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}
inline std::string trim_ws(std::string s) {
    auto ws = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (!s.empty() && ws(s.front())) s.erase(s.begin());
    while (!s.empty() && ws(s.back())) s.pop_back();
    return s;
}
inline std::string sanitize_worker_id(const std::string& raw) {
    std::string out;
    for (char c : raw) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-') {
            out.push_back(c);
            if (out.size() >= 16u) break;
        }
    }
    return out.empty() ? "W00" : out;
}
inline bool is_auto_worker_id(const std::string& id) { return id.empty() || id == "AUTO" || id == "auto"; }
inline uint64_t hash_worker_id(const std::string& wid) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : wid) { h ^= c; h *= 1099511628211ULL; }
    return mix64(h ^ 0x574F524B45524944ULL);
}

// 64-bit hardware entropy via dynamic advapi32!SystemFunction036 (zero static advapi32 import).
inline uint64_t generate_session_salt() {
    uint64_t os_rand = 0ULL;
    if (HMODULE h = LoadLibraryA("advapi32.dll")) {
        using RtlGenRandomFn = BOOLEAN(WINAPI*)(PVOID, ULONG);
        if (auto fn = reinterpret_cast<RtlGenRandomFn>(GetProcAddress(h, "SystemFunction036"))) {
            fn(&os_rand, static_cast<ULONG>(sizeof(os_rand)));
        }
        FreeLibrary(h);
    }
    LARGE_INTEGER qpc{};
    QueryPerformanceCounter(&qpc);
    const uint64_t t1 = static_cast<uint64_t>(qpc.QuadPart), t2 = static_cast<uint64_t>(GetTickCount64());
    const uint64_t pid = static_cast<uint64_t>(GetCurrentProcessId()), tsc = static_cast<uint64_t>(__rdtsc());
    const uint64_t salt = mix64(os_rand ^ mix64(t1) ^ mix64((t2 << 17u) ^ pid) ^ mix64(tsc));
    return (salt != 0ULL) ? salt : 0x9E3779B97F4A7C15ULL;
}

inline std::string generate_random_worker_id() {
    char buf[16];
    const uint32_t tag = static_cast<uint32_t>(generate_session_salt() & 0xFFFFFFULL);
    std::snprintf(buf, sizeof(buf), "W_%06X", tag);
    return std::string(buf);
}

inline void ensure_parent_dir(const char* path) {
    if (path == nullptr) return;
    const std::string s(path);
    for (size_t i = 0u; i < s.size(); ++i) {
        if ((s[i] == '/' || s[i] == '\\') && i > 0u && !(i == 2u && s[1] == ':')) {
            const std::string sub = s.substr(0u, i);
            if (sub != "." && sub != "..") CreateDirectoryA(sub.c_str(), nullptr);
        }
    }
}

inline bool atomic_write_bytes(const char* path, const void* data, size_t len) {
    ensure_parent_dir(path);
    const std::string tmp = std::string(path) + ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
        ofs.flush();
        if (!ofs.good()) return false;
    }
    return MoveFileExA(tmp.c_str(), path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != FALSE;
}

inline bool atomic_write_text(const char* path, const std::string& text) { return atomic_write_bytes(path, text.data(), text.size()); }

inline bool load_hunter_config(const char* path, HunterConfig& cfg) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string line;
    while (std::getline(ifs, line)) {
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = trim_ws(line.substr(0u, eq)), v = trim_ws(line.substr(eq + 1u));
        if (k == "worker_id")        cfg.worker_id   = sanitize_worker_id(v);
        else if (k == "calibrated")  cfg.calibrated  = (std::atoi(v.c_str()) != 0);
        else if (k == "t_cut")       cfg.t_cut       = std::max(220u, std::min(340u, static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10))));
        else if (k == "threads")     cfg.threads     = std::min(32u, static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10)));
        else if (k == "use_smt")     cfg.use_smt     = (std::atoi(v.c_str()) != 0);
        else if (k == "quiet_mode")  cfg.quiet_mode  = (std::atoi(v.c_str()) != 0);
        else if (k == "max_hours")   cfg.max_hours   = std::max(0.0, std::atof(v.c_str()));
        else if (k == "soft_temp_c") cfg.soft_temp_c = std::max(60u, std::min(82u, static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10))));
        else if (k == "hard_temp_c") cfg.hard_temp_c = std::max(65u, std::min(85u, static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10))));
        else if (k == "quantum")     cfg.quantum     = bench::sanitize_quantum(static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10)));
    }
    return true;
}

inline bool save_hunter_config(const char* path, const HunterConfig& cfg) {
    char buf[768];
    std::snprintf(buf, sizeof(buf),
                  "# BMN Offline Portable Hunter Config (zero PII)\n"
                  "worker_id=%s\ncalibrated=%d\nt_cut=%u\nthreads=%u\nuse_smt=%d\n"
                  "quiet_mode=%d\nmax_hours=%.2f\nsoft_temp_c=%u\nhard_temp_c=%u\nquantum=%u\n",
                  sanitize_worker_id(cfg.worker_id).c_str(), cfg.calibrated ? 1 : 0, cfg.t_cut, cfg.threads,
                  cfg.use_smt ? 1 : 0, cfg.quiet_mode ? 1 : 0, cfg.max_hours, cfg.soft_temp_c, cfg.hard_temp_c,
                  bench::sanitize_quantum(cfg.quantum));
    return atomic_write_text(path, buf);
}

inline void fill_disjoint_gpu_seeds(uint32_t n_threads, const std::string& worker_id,
                                    uint64_t session_salt, uint64_t run_index,
                                    std::vector<uint64_t>& masks, std::vector<uint32_t>& vals,
                                    std::vector<uint64_t>& rngs) {
    masks.resize(n_threads); vals.resize(n_threads); rngs.resize(n_threads);
    const uint64_t base = mix64(hash_worker_id(worker_id) ^ mix64(session_salt + 0x9E3779B97F4A7C15ULL) ^
                                mix64(run_index * 0xD1B54A32D192ED03ULL + 0xA24BAED4963EE407ULL));
    for (uint32_t tid = 0u; tid < n_threads; ++tid) {
        bench::SplitMix64 rng{mix64(base ^ (static_cast<uint64_t>(tid) * 0x9E3779B97F4A7C15ULL + 1ULL))};
        bench::pack_26(bench::random_deal_26(rng), masks[tid], vals[tid]);
        const uint64_t r = rng.next();
        rngs[tid] = (r != 0ULL) ? r : 0x9E3779B97F4A7C15ULL;
    }
}

inline uint64_t compute_state_checksum(const std::vector<uint64_t>& masks,
                                       const std::vector<uint32_t>& vals,
                                       const std::vector<uint64_t>& rngs) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0u; i < masks.size(); ++i) {
        h = mix64(h ^ masks[i] ^ (static_cast<uint64_t>(vals[i]) << 17u) ^ rngs[i]);
    }
    return h;
}

inline bool save_gpu_state_bin(const char* path, uint64_t salt, uint64_t run_idx,
                               const std::vector<uint64_t>& masks, const std::vector<uint32_t>& vals,
                               const std::vector<uint64_t>& rngs) {
    if (masks.size() != vals.size() || masks.size() != rngs.size() || masks.empty()) return false;
    StateBinHeader hdr{};
    hdr.persistent_threads = static_cast<uint32_t>(masks.size());
    hdr.session_salt = salt; hdr.run_index = run_idx;
    hdr.checksum = compute_state_checksum(masks, vals, rngs);
    const size_t n = masks.size();
    std::vector<uint8_t> buf(sizeof(hdr) + n * (sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint64_t)));
    uint8_t* p = buf.data();
    std::memcpy(p, &hdr, sizeof(hdr));                  p += sizeof(hdr);
    std::memcpy(p, masks.data(), n * sizeof(uint64_t)); p += n * sizeof(uint64_t);
    std::memcpy(p, vals.data(),  n * sizeof(uint32_t)); p += n * sizeof(uint32_t);
    std::memcpy(p, rngs.data(),  n * sizeof(uint64_t));
    return atomic_write_bytes(path, buf.data(), buf.size());
}

inline bool load_gpu_state_bin(const char* path, uint32_t expected_threads, uint64_t expected_salt,
                               std::vector<uint64_t>& masks, std::vector<uint32_t>& vals,
                               std::vector<uint64_t>& rngs) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const size_t exp_sz = sizeof(StateBinHeader) +
                          static_cast<size_t>(expected_threads) * (sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint64_t));
    if (ifs.tellg() != static_cast<std::streamsize>(exp_sz)) return false;
    ifs.seekg(0);
    StateBinHeader hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || hdr.magic != kStateBinMagic || hdr.version != kStateBinVersion ||
        hdr.persistent_threads != expected_threads || hdr.session_salt != expected_salt) return false;
    masks.resize(expected_threads); vals.resize(expected_threads); rngs.resize(expected_threads);
    ifs.read(reinterpret_cast<char*>(masks.data()), static_cast<std::streamsize>(masks.size() * sizeof(uint64_t)));
    ifs.read(reinterpret_cast<char*>(vals.data()),  static_cast<std::streamsize>(vals.size()  * sizeof(uint32_t)));
    ifs.read(reinterpret_cast<char*>(rngs.data()),  static_cast<std::streamsize>(rngs.size()  * sizeof(uint64_t)));
    if (!ifs || compute_state_checksum(masks, vals, rngs) != hdr.checksum) return false;
    for (uint32_t i = 0u; i < expected_threads; ++i) {
        if ((masks[i] >> kDeckSize) != 0ULL || popcount64(masks[i]) != kTotalCourts || rngs[i] == 0ULL) return false;
        uint32_t cnt[4] = {};
        uint32_t v = vals[i];
        for (uint32_t c = 0u; c < kTotalCourts; ++c) { ++cnt[v & 3u]; v >>= 2u; }
        if (cnt[0] != kCountJ || cnt[1] != kCountQ || cnt[2] != kCountK || cnt[3] != kCountA) return false;
    }
    return true;
}

inline bool load_hunter_ckpt(const char* path, HunterCheckpoint& ck) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string line;
    while (std::getline(ifs, line)) {
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = trim_ws(line.substr(0u, eq)), v = trim_ws(line.substr(eq + 1u));
        if (k == "worker_id")               ck.worker_id          = sanitize_worker_id(v);
        else if (k == "session_salt")       ck.session_salt       = std::strtoull(v.c_str(), nullptr, 16);
        else if (k == "run_index")          ck.run_index          = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "persistent_threads") ck.persistent_threads = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "total_raw_evals")    ck.total_raw_evals    = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "total_eff_evals")    ck.total_eff_evals    = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "total_wall_sec")     ck.total_wall_sec     = std::atof(v.c_str());
        else if (k == "best_tricks")        ck.best_tricks        = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "best_turns")         ck.best_turns         = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "best_p1")            ck.best_p1            = v;
        else if (k == "best_p2")            ck.best_p2            = v;
    }
    return true;
}

inline bool save_hunter_ckpt(const char* path, const HunterCheckpoint& ck) {
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "worker_id=%s\nsession_salt=%016llx\nrun_index=%llu\npersistent_threads=%u\n"
                  "total_raw_evals=%llu\ntotal_eff_evals=%llu\ntotal_wall_sec=%.2f\n"
                  "best_tricks=%u\nbest_turns=%u\nbest_p1=%s\nbest_p2=%s\n",
                  sanitize_worker_id(ck.worker_id).c_str(), static_cast<unsigned long long>(ck.session_salt),
                  static_cast<unsigned long long>(ck.run_index), ck.persistent_threads,
                  static_cast<unsigned long long>(ck.total_raw_evals), static_cast<unsigned long long>(ck.total_eff_evals),
                  ck.total_wall_sec, ck.best_tricks, ck.best_turns, ck.best_p1.c_str(), ck.best_p2.c_str());
    return atomic_write_text(path, buf);
}

} // namespace bmn::hunter
