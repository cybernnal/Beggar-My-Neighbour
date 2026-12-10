#include "bmn/zstd_io.hpp"

#include <zstd.h>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <fstream>
#include <system_error>

namespace bmn {

namespace {

std::wstring disk_check_dir(const std::filesystem::path& target) {
    std::filesystem::path dir = target.parent_path();
    if (dir.empty()) {
        dir = std::filesystem::current_path();
    }
    return dir.wstring();
}

} // namespace

IoResult atomic_write_file(const std::filesystem::path& target,
                           const void* data,
                           size_t size,
                           Watchdog* watchdog) {
    std::error_code ec;
    const auto parent = target.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            return {false, 0, "create_directories failed: " + ec.message()};
        }
    }

    if (watchdog != nullptr) {
        auto disk_ok = watchdog->check_disk_for_write(disk_check_dir(target), size);
        if (!disk_ok.ok) {
            return {false, 0, "Disk guardrail blocked write: " + disk_ok.reason};
        }
    }

    const DWORD pid = GetCurrentProcessId();
    std::filesystem::path tmp = target;
    tmp += ".tmp." + std::to_string(pid);

    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            return {false, 0, "Failed to open temp file for write: " + tmp.string()};
        }
        if (size > 0 && data != nullptr) {
            ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
        }
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp, ec);
            return {false, 0, "Failed writing temp file: " + tmp.string()};
        }
    }

    if (!MoveFileExW(tmp.wstring().c_str(),
                     target.wstring().c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD err = GetLastError();
        std::filesystem::remove(tmp, ec);
        return {false, 0, "MoveFileExW atomic rename failed (Win32 err=" + std::to_string(err) + ")"};
    }

    if (watchdog != nullptr) {
        watchdog->record_disk_write(size);
    }
    return {true, static_cast<uint64_t>(size), {}};
}

IoResult write_zstd_atomic(const std::filesystem::path& target,
                           const void* raw_data,
                           size_t raw_size,
                           int compression_level,
                           Watchdog* watchdog) {
    if (compression_level < kMinZstdLevel) compression_level = kMinZstdLevel;
    if (compression_level > kMaxZstdLevel) compression_level = kMaxZstdLevel;

    const size_t bound = ZSTD_compressBound(raw_size);
    std::vector<uint8_t> compressed(bound);

    const uint8_t dummy = 0;
    const void* src = (raw_size == 0) ? static_cast<const void*>(&dummy) : raw_data;
    const size_t csize = ZSTD_compress(compressed.data(), bound, src, raw_size, compression_level);
    if (ZSTD_isError(csize)) {
        return {false, 0, std::string("ZSTD_compress failed: ") + ZSTD_getErrorName(csize)};
    }

    return atomic_write_file(target, compressed.data(), csize, watchdog);
}

IoResult read_raw_file(const std::filesystem::path& source,
                       std::vector<uint8_t>& out_raw) {
    std::ifstream ifs(source, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return {false, 0, "Failed to open file for read: " + source.string()};
    }
    const std::streampos end_pos = ifs.tellg();
    if (end_pos < 0) {
        return {false, 0, "Failed to determine file size: " + source.string()};
    }
    const size_t sz = static_cast<size_t>(end_pos);
    out_raw.resize(sz);
    ifs.seekg(0, std::ios::beg);
    if (sz > 0) {
        ifs.read(reinterpret_cast<char*>(out_raw.data()), static_cast<std::streamsize>(sz));
        if (!ifs) {
            out_raw.clear();
            return {false, 0, "Failed reading file bytes: " + source.string()};
        }
    }
    return {true, static_cast<uint64_t>(sz), {}};
}

IoResult read_zstd_file(const std::filesystem::path& source,
                        std::vector<uint8_t>& out_raw) {
    std::vector<uint8_t> compressed;
    auto rd = read_raw_file(source, compressed);
    if (!rd.ok) {
        return rd;
    }

    const unsigned long long fsize = ZSTD_getFrameContentSize(compressed.data(), compressed.size());
    if (fsize == ZSTD_CONTENTSIZE_ERROR) {
        return {false, 0, "Not a valid zstd frame: " + source.string()};
    }

    if (fsize != ZSTD_CONTENTSIZE_UNKNOWN) {
        out_raw.resize(static_cast<size_t>(fsize));
        uint8_t dummy = 0;
        void* dst = out_raw.empty() ? static_cast<void*>(&dummy) : out_raw.data();
        const size_t dsize = ZSTD_decompress(dst, out_raw.size(),
                                             compressed.data(), compressed.size());
        if (ZSTD_isError(dsize)) {
            out_raw.clear();
            return {false, 0, std::string("ZSTD_decompress failed: ") + ZSTD_getErrorName(dsize)};
        }
        out_raw.resize(dsize);
        return {true, static_cast<uint64_t>(compressed.size()), {}};
    }

    // Streaming fallback for frames without embedded content size.
    ZSTD_DStream* dstream = ZSTD_createDStream();
    if (dstream == nullptr) {
        return {false, 0, "ZSTD_createDStream failed"};
    }
    const size_t init_res = ZSTD_initDStream(dstream);
    if (ZSTD_isError(init_res)) {
        ZSTD_freeDStream(dstream);
        return {false, 0, std::string("ZSTD_initDStream failed: ") + ZSTD_getErrorName(init_res)};
    }

    out_raw.clear();
    std::vector<uint8_t> chunk(ZSTD_DStreamOutSize());
    ZSTD_inBuffer in_buf{compressed.data(), compressed.size(), 0};
    while (in_buf.pos < in_buf.size) {
        ZSTD_outBuffer out_buf{chunk.data(), chunk.size(), 0};
        const size_t ret = ZSTD_decompressStream(dstream, &out_buf, &in_buf);
        if (ZSTD_isError(ret)) {
            ZSTD_freeDStream(dstream);
            out_raw.clear();
            return {false, 0, std::string("ZSTD_decompressStream failed: ") + ZSTD_getErrorName(ret)};
        }
        out_raw.insert(out_raw.end(), chunk.data(), chunk.data() + out_buf.pos);
    }
    ZSTD_freeDStream(dstream);
    return {true, static_cast<uint64_t>(compressed.size()), {}};
}

} // namespace bmn
