#pragma once

#include "bmn/watchdog.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace bmn {

inline constexpr int kMinZstdLevel     = 1;
inline constexpr int kDefaultZstdLevel = 4; // Path B spec: zstd levels 3-6
inline constexpr int kMaxZstdLevel     = 19;

struct IoResult {
    bool        ok            = false;
    uint64_t    bytes_on_disk = 0;
    std::string error;
};

// Atomic write + rename (MoveFileExW MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH).
// If watchdog != nullptr, enforces < 28 GB free disk abort and <= 25 GB BMN footprint cap.
IoResult atomic_write_file(const std::filesystem::path& target,
                           const void* data,
                           size_t size,
                           Watchdog* watchdog = nullptr);

// Compress raw buffer with zstd (default level 4, spec 3-6) and atomically write+rename.
IoResult write_zstd_atomic(const std::filesystem::path& target,
                           const void* raw_data,
                           size_t raw_size,
                           int compression_level = kDefaultZstdLevel,
                           Watchdog* watchdog = nullptr);

// Decompress a .zst file into out_raw (supports both known-size and streamed frames).
IoResult read_zstd_file(const std::filesystem::path& source,
                        std::vector<uint8_t>& out_raw);

// Read an uncompressed file into out_raw.
IoResult read_raw_file(const std::filesystem::path& source,
                       std::vector<uint8_t>& out_raw);

// Convenience helpers for POD structs / vectors.
template <typename T>
IoResult write_zstd_vector_atomic(const std::filesystem::path& target,
                                  const std::vector<T>& items,
                                  int compression_level = kDefaultZstdLevel,
                                  Watchdog* watchdog = nullptr) {
    return write_zstd_atomic(target,
                             items.empty() ? nullptr : items.data(),
                             items.size() * sizeof(T),
                             compression_level,
                             watchdog);
}

} // namespace bmn
