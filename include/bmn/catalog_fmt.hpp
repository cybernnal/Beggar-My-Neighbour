#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "bmn/bitboard64.hpp"
#include "bmn/types.hpp"

namespace bmn {

inline constexpr char     kCatalogMagic[8] = {'B', 'M', 'N', 'C', 'A', 'T', '0', '1'};
inline constexpr uint32_t kCatalogVersion  = 1u;

enum class CatalogKind : uint32_t {
    FLYWHEEL = 1u,
    FUSE     = 2u
};

inline constexpr uint8_t kFuseFlagVmm     = 1u << 0; // Piece starts with "--" (in V_{--})
inline constexpr uint8_t kFuseFlagFinvExt = 1u << 1; // Extended backward via selective f^{-1}

// Fixed 32-byte little-endian header for zstd-streamable Step 2 -> Step 3 catalogs.
struct CatalogHeader {
    char     magic[8]     = {'B', 'M', 'N', 'C', 'A', 'T', '0', '1'};
    uint32_t version      = kCatalogVersion;
    uint32_t kind         = 0u;
    uint32_t record_count = 0u;
    uint32_t phase_count  = 0u; // PhaseEntry count for FLYWHEEL; 0 for FUSE
    uint8_t  m_mode       = 0u; // 0 = mixed, 2 = m=2, 3 = m=3
    uint8_t  reserved[7]  = {};
};
static_assert(sizeof(CatalogHeader) == 32u, "CatalogHeader must be 32 bytes");
static_assert(std::is_trivially_copyable_v<CatalogHeader>, "CatalogHeader must be POD");

// One flywheel cycle entry (32 bytes); its C cyclic phases reside in PhaseEntry[phase_offset..+C).
// max_p2_len is the max trick-boundary len(P2) across all C phases (computed on host at export).
struct FlywheelRecord {
    uint8_t  hist[5]         = {}; // [0]=-, [1]=J, [2]=Q, [3]=K, [4]=A
    uint8_t  len             = 0u;
    uint16_t cycle_len       = 0u; // C >= 1
    uint32_t cycle_tricks    = 0u; // sum_{i=0}^{C-1} pass_tricks[i]
    uint32_t cycle_turns     = 0u; // sum_{i=0}^{C-1} pass_turns[i]
    uint32_t phase_offset    = 0u;
    uint16_t min_pass_tricks = 0u;
    uint16_t max_pass_tricks = 0u;
    uint8_t  max_p2_len      = 2u;
    uint8_t  reserved[7]     = {};
};
static_assert(sizeof(FlywheelRecord) == 32u, "FlywheelRecord must be 32 bytes");
static_assert(std::is_trivially_copyable_v<FlywheelRecord>, "FlywheelRecord must be POD");

// One cyclic phase Delta^(i) in cycle order: f(phase[i]) == phase[(i + 1) % C].
struct PhaseEntry {
    uint64_t mask        = 0ULL;
    uint32_t vals        = 0u;
    uint16_t pass_tricks = 0u;
    uint16_t pass_turns  = 0u;
};
static_assert(sizeof(PhaseEntry) == 16u, "PhaseEntry must be 16 bytes");
static_assert(std::is_trivially_copyable_v<PhaseEntry>, "PhaseEntry must be POD");

// One fuse root Delta^(0) surviving depth_k clean passes before crashing on pass depth_k + 1.
struct FuseRecord {
    uint64_t mask         = 0ULL;
    uint32_t vals         = 0u;
    uint8_t  hist[5]      = {}; // [0]=-, [1]=J, [2]=Q, [3]=K, [4]=A
    uint8_t  len          = 0u;
    uint8_t  crash_type   = 0u; // 1 = CRASH_1, 2 = CRASH_2, 3 = CRASH_3
    uint8_t  flags        = 0u; // kFuseFlagVmm | kFuseFlagFinvExt
    uint16_t depth_k      = 0u;
    uint16_t crash_tricks = 0u;
    uint32_t clean_tricks = 0u; // sum_{r=0}^{depth_k - 1} pass_tricks[r]
    uint32_t clean_turns  = 0u; // sum_{r=0}^{depth_k - 1} pass_turns[r]
    uint16_t crash_turns  = 0u;
    uint8_t  reserved[6]  = {};
};
static_assert(sizeof(FuseRecord) == 40u, "FuseRecord must be 40 bytes");
static_assert(std::is_trivially_copyable_v<FuseRecord>, "FuseRecord must be POD");

struct FlywheelCatalog {
    uint8_t                     m_mode = 0u;
    std::vector<FlywheelRecord> records;
    std::vector<PhaseEntry>     phases;
};

struct FuseCatalog {
    uint8_t                 m_mode = 0u;
    std::vector<FuseRecord> records;
};

inline constexpr uint64_t pack_hist_key(const uint8_t hist[5]) {
    return static_cast<uint64_t>(hist[0])
         | (static_cast<uint64_t>(hist[1]) << 8u)
         | (static_cast<uint64_t>(hist[2]) << 16u)
         | (static_cast<uint64_t>(hist[3]) << 24u)
         | (static_cast<uint64_t>(hist[4]) << 32u);
}

inline CardCounts piece_hist_64(uint64_t mask, uint64_t vals, uint8_t len) {
    CardCounts cc{};
    const uint32_t courts = popcount64(mask);
    cc.c[0] = static_cast<uint8_t>(len - courts);
    uint64_t v = vals;
    for (uint32_t i = 0u; i < courts; ++i) {
        cc.c[(v & 3ULL) + 1u]++;
        v >>= 2u;
    }
    return cc;
}

inline Pile64 piece_to_pile64(uint64_t mask, uint32_t vals, uint8_t len) {
    Pile64 p{};
    p.mask    = mask;
    p.vals    = static_cast<uint64_t>(vals);
    p.len     = len;
    p.valBits = static_cast<uint8_t>(2u * popcount64(mask));
    return p;
}

inline uint32_t flywheel_tricks_for_passes(const FlywheelRecord& rec,
                                           const PhaseEntry* phases,
                                           uint16_t start_phase,
                                           uint32_t passes) {
    const uint32_t c = rec.cycle_len;
    if (c == 0u || passes == 0u) return 0u;
    const uint32_t full = passes / c;
    const uint32_t rem  = passes % c;
    uint32_t total = full * rec.cycle_tricks;
    const PhaseEntry* base = phases + rec.phase_offset;
    for (uint32_t j = 0u; j < rem; ++j) {
        total += base[(static_cast<uint32_t>(start_phase) + j) % c].pass_tricks;
    }
    return total;
}

inline bool set_cat_err(std::string* err, const char* msg) {
    if (err != nullptr) *err = msg;
    return false;
}

inline std::vector<uint8_t> serialize_flywheel_catalog(const FlywheelCatalog& cat) {
    CatalogHeader hdr{};
    hdr.kind         = static_cast<uint32_t>(CatalogKind::FLYWHEEL);
    hdr.record_count = static_cast<uint32_t>(cat.records.size());
    hdr.phase_count  = static_cast<uint32_t>(cat.phases.size());
    hdr.m_mode       = cat.m_mode;

    const size_t rec_bytes   = cat.records.size() * sizeof(FlywheelRecord);
    const size_t phase_bytes = cat.phases.size() * sizeof(PhaseEntry);
    std::vector<uint8_t> buf(sizeof(CatalogHeader) + rec_bytes + phase_bytes);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    if (rec_bytes > 0u) {
        std::memcpy(buf.data() + sizeof(hdr), cat.records.data(), rec_bytes);
    }
    if (phase_bytes > 0u) {
        std::memcpy(buf.data() + sizeof(hdr) + rec_bytes, cat.phases.data(), phase_bytes);
    }
    return buf;
}

inline bool deserialize_flywheel_catalog(const uint8_t* data,
                                         size_t size,
                                         FlywheelCatalog& out,
                                         std::string* err = nullptr) {
    if (data == nullptr || size < sizeof(CatalogHeader)) {
        return set_cat_err(err, "flywheel catalog truncated header");
    }
    CatalogHeader hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (std::memcmp(hdr.magic, kCatalogMagic, sizeof(kCatalogMagic)) != 0) {
        return set_cat_err(err, "invalid catalog magic");
    }
    if (hdr.version != kCatalogVersion) {
        return set_cat_err(err, "unsupported catalog version");
    }
    if (hdr.kind != static_cast<uint32_t>(CatalogKind::FLYWHEEL)) {
        return set_cat_err(err, "catalog kind mismatch (expected FLYWHEEL)");
    }
    const uint64_t rec_bytes   = static_cast<uint64_t>(hdr.record_count) * sizeof(FlywheelRecord);
    const uint64_t phase_bytes = static_cast<uint64_t>(hdr.phase_count) * sizeof(PhaseEntry);
    const uint64_t expected    = sizeof(CatalogHeader) + rec_bytes + phase_bytes;
    if (expected != static_cast<uint64_t>(size)) {
        return set_cat_err(err, "flywheel catalog byte length mismatch");
    }
    out.m_mode = hdr.m_mode;
    out.records.resize(hdr.record_count);
    out.phases.resize(hdr.phase_count);
    if (rec_bytes > 0u) {
        std::memcpy(out.records.data(), data + sizeof(CatalogHeader), static_cast<size_t>(rec_bytes));
    }
    if (phase_bytes > 0u) {
        std::memcpy(out.phases.data(),
                    data + sizeof(CatalogHeader) + static_cast<size_t>(rec_bytes),
                    static_cast<size_t>(phase_bytes));
    }
    for (const FlywheelRecord& r : out.records) {
        const uint64_t end = static_cast<uint64_t>(r.phase_offset) + r.cycle_len;
        if (r.cycle_len == 0u || end > hdr.phase_count || r.len == 0u || r.len > 47u) {
            return set_cat_err(err, "invalid flywheel record bounds");
        }
    }
    return true;
}

inline std::vector<uint8_t> serialize_fuse_catalog(const FuseCatalog& cat) {
    CatalogHeader hdr{};
    hdr.kind         = static_cast<uint32_t>(CatalogKind::FUSE);
    hdr.record_count = static_cast<uint32_t>(cat.records.size());
    hdr.phase_count  = 0u;
    hdr.m_mode       = cat.m_mode;

    const size_t rec_bytes = cat.records.size() * sizeof(FuseRecord);
    std::vector<uint8_t> buf(sizeof(CatalogHeader) + rec_bytes);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    if (rec_bytes > 0u) {
        std::memcpy(buf.data() + sizeof(hdr), cat.records.data(), rec_bytes);
    }
    return buf;
}

inline bool deserialize_fuse_catalog(const uint8_t* data,
                                     size_t size,
                                     FuseCatalog& out,
                                     std::string* err = nullptr) {
    if (data == nullptr || size < sizeof(CatalogHeader)) {
        return set_cat_err(err, "fuse catalog truncated header");
    }
    CatalogHeader hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (std::memcmp(hdr.magic, kCatalogMagic, sizeof(kCatalogMagic)) != 0) {
        return set_cat_err(err, "invalid catalog magic");
    }
    if (hdr.version != kCatalogVersion) {
        return set_cat_err(err, "unsupported catalog version");
    }
    if (hdr.kind != static_cast<uint32_t>(CatalogKind::FUSE) || hdr.phase_count != 0u) {
        return set_cat_err(err, "catalog kind mismatch (expected FUSE)");
    }
    const uint64_t rec_bytes = static_cast<uint64_t>(hdr.record_count) * sizeof(FuseRecord);
    if (sizeof(CatalogHeader) + rec_bytes != static_cast<uint64_t>(size)) {
        return set_cat_err(err, "fuse catalog byte length mismatch");
    }
    out.m_mode = hdr.m_mode;
    out.records.resize(hdr.record_count);
    if (rec_bytes > 0u) {
        std::memcpy(out.records.data(), data + sizeof(CatalogHeader), static_cast<size_t>(rec_bytes));
    }
    for (const FuseRecord& f : out.records) {
        if (f.crash_type < 1u || f.crash_type > 3u || f.len == 0u || f.len > 47u) {
            return set_cat_err(err, "invalid fuse record metadata");
        }
    }
    return true;
}

} // namespace bmn
