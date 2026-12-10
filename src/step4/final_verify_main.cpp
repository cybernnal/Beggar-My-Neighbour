#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "bmn/final_verify.hpp"
#include "bmn/watchdog.hpp"

namespace {

void print_usage() {
    std::printf("Usage: bmn_final_verify (--p1 <26> --p2 <26> | --file <pairs.txt>)"
                " [--log <out.log>] [--max-tricks <N>]\n");
}

bool extract_kv(const std::string& line, const char* key, std::string& out) {
    const std::string prefix = std::string(key) + "=";
    const size_t pos = line.find(prefix);
    if (pos == std::string::npos) return false;
    const size_t start = pos + prefix.size();
    size_t end = start;
    while (end < line.size() && line[end] != ' ' && line[end] != '\t' && line[end] != '\r') {
        ++end;
    }
    out = line.substr(start, end - start);
    return !out.empty();
}

} // namespace

int main(int argc, char** argv) {
    std::string p1, p2, file_path, log_path;
    uint32_t max_tricks = bmn::T_max;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--p1" && i + 1 < argc) {
            p1 = argv[++i];
        } else if (arg == "--p2" && i + 1 < argc) {
            p2 = argv[++i];
        } else if (arg == "--file" && i + 1 < argc) {
            file_path = argv[++i];
        } else if (arg == "--log" && i + 1 < argc) {
            log_path = argv[++i];
        } else if (arg == "--max-tricks" && i + 1 < argc) {
            max_tricks = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else {
            print_usage();
            return 2;
        }
    }

    bmn::Watchdog wd;
    const auto ram_res = wd.enforce_host_ram_cap();
    if (!ram_res.ok) {
        std::fprintf(stderr, "RAM cap warning: %s\n", ram_res.reason.c_str());
    }

    int mismatches = 0;
    int records    = 0;
    auto handle_pair = [&](const std::string& a, const std::string& b, const std::string& tag) {
        const bmn::VerifiedRecord vr = bmn::verify_record_strings(a, b, max_tricks);
        const std::string line = bmn::format_verified_record_line(vr, tag);
        std::printf("%s\n", line.c_str());
        if (vr.valid_syntax && vr.valid_split_26_26 && vr.valid_histogram && !vr.engines_matched) {
            ++mismatches;
        }
        if (vr.is_record_candidate()) ++records;
        if (!log_path.empty()) {
            std::string err;
            if (!bmn::append_verified_record_log(log_path, vr, tag, &wd, &err)) {
                std::fprintf(stderr, "ERROR: %s\n", err.c_str());
                ++mismatches;
            }
        }
    };

    if (!p1.empty() || !p2.empty()) {
        handle_pair(p1, p2, "cli");
    } else if (!file_path.empty()) {
        std::ifstream ifs(file_path);
        if (!ifs) {
            std::fprintf(stderr, "ERROR: cannot open %s\n", file_path.c_str());
            return 1;
        }
        std::string line;
        uint64_t idx = 0u;
        while (std::getline(ifs, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::string a, b;
            if (!extract_kv(line, "P1", a) || !extract_kv(line, "P2", b)) {
                std::istringstream iss(line);
                if (!(iss >> a >> b)) continue;
            }
            handle_pair(a, b, "line_" + std::to_string(++idx));
        }
    } else {
        print_usage();
        return 2;
    }

    std::printf("Summary: records=%d mismatches=%d\n", records, mismatches);
    return (mismatches == 0) ? 0 : 1;
}
