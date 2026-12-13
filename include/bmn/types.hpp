#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define BMN_HD __host__ __device__
#else
#define BMN_HD
#endif

namespace bmn {

// Canonical card encoding used across CPU, CUDA 32/64-bit, and catalogs.
enum class Card : uint8_t {
    BLANK = 0, // '-'
    JACK  = 1, // 'J' (penalty 1, 2-bit court val 0)
    QUEEN = 2, // 'Q' (penalty 2, 2-bit court val 1)
    KING  = 3, // 'K' (penalty 3, 2-bit court val 2)
    ACE   = 4  // 'A' (penalty 4, 2-bit court val 3)
};

BMN_HD constexpr uint8_t card_penalty(Card c) {
    return static_cast<uint8_t>(c);
}

BMN_HD constexpr bool is_court(Card c) {
    return c != Card::BLANK;
}

BMN_HD constexpr uint8_t court_val2(Card c) {
    return static_cast<uint8_t>(static_cast<uint8_t>(c) - 1u);
}

BMN_HD constexpr Card card_from_val2(uint8_t v2) {
    return static_cast<Card>(v2 + 1u);
}

BMN_HD constexpr char card_to_char(Card c) {
    switch (c) {
        case Card::BLANK: return '-';
        case Card::JACK:  return 'J';
        case Card::QUEEN: return 'Q';
        case Card::KING:  return 'K';
        case Card::ACE:   return 'A';
        default:          return '?';
    }
}

BMN_HD constexpr bool char_to_card(char ch, Card& out) {
    switch (ch) {
        case '-': out = Card::BLANK; return true;
        case 'J': out = Card::JACK;  return true;
        case 'Q': out = Card::QUEEN; return true;
        case 'K': out = Card::KING;  return true;
        case 'A': out = Card::ACE;   return true;
        default:  return false;
    }
}

// Standard 52-card BMN deck & Nessler record constants.
inline constexpr uint32_t kDeckSize            = 52u;
inline constexpr uint32_t kHandSize            = 26u;
inline constexpr uint32_t kCountBlank          = 36u;
inline constexpr uint32_t kCountJ              = 4u;
inline constexpr uint32_t kCountQ              = 4u;
inline constexpr uint32_t kCountK              = 4u;
inline constexpr uint32_t kCountA              = 4u;
inline constexpr uint32_t kTotalCourts         = 16u;

inline constexpr uint32_t kNesslerTricks       = 1164u;
inline constexpr uint32_t kNesslerTurns        = 8344u;
inline constexpr uint32_t kRecordTargetTricks  = 1165u;
inline constexpr uint32_t kPreCrashMinCrash2   = 1165u;
inline constexpr uint32_t kPreCrashMinCrash13  = 950u;

// Cycle detection bounds (Brent 91-bit trick-boundary verifier).
inline constexpr uint32_t T_fast               = 4096u;
inline constexpr uint32_t T_max                = 1048576u;

// Step 2 32-bit bitboard & V_{--} prefix dominance constants.
inline constexpr uint32_t kStep2MaxLen32       = 29u;
inline constexpr uint32_t kStep2QuantumTricks  = 16u;
inline constexpr uint32_t kVmmPrefixLen        = 2u;   // Mandatory leading "--"
inline constexpr uint32_t kVmmPrefixMask       = 0u;   // Both bit 0 and bit 1 are 0
inline constexpr uint32_t kLut625Entries       = 625u; // 5^4 for Delta[2..5]
inline constexpr uint32_t kLutPrefixTotalLen   = 6u;   // Delta[0..5]

enum class GameStatus : uint8_t {
    FINITE         = 0,
    INFINITE_CYCLE = 1,
    TRUNCATED_TMAX = 2,
    INVALID_DEAL   = 3
};

struct GameResult {
    uint32_t   tricks       = 0u;
    uint32_t   turns        = 0u;
    uint32_t   cycle_period = 0u;
    uint8_t    winner       = 0xFFu; // 0 = P1, 1 = P2, 0xFF = none/infinite
    GameStatus status       = GameStatus::FINITE;
    uint16_t   reserved     = 0u;
};

enum class CrashType : uint8_t {
    NONE    = 0, // Clean local pass: f(Delta) = -W'
    CRASH_1 = 1, // Barrier broken (type 1) -> chaotic 52-card endgame
    CRASH_2 = 2, // len(P2) == 0 -> 0 endgame tricks, provably finite
    CRASH_3 = 3  // Barrier broken (type 3) -> chaotic 52-card endgame
};

struct PieceResult {
    uint32_t  tricks       = 0u; // Pass tricks (or crash_tricks if crashed)
    uint32_t  turns        = 0u;
    uint8_t   out_len      = 0u; // Length of f(Delta) when crash == NONE
    CrashType crash        = CrashType::NONE;
    uint8_t   is_vmm_out   = 0u; // 1 if output piece starts with "--"
    uint8_t   reserved     = 0u;
};

struct CardCounts {
    uint8_t c[5] = {0u, 0u, 0u, 0u, 0u}; // [0]=-, [1]=J, [2]=Q, [3]=K, [4]=A

    BMN_HD constexpr uint8_t total() const {
        return static_cast<uint8_t>(c[0] + c[1] + c[2] + c[3] + c[4]);
    }

    BMN_HD constexpr uint8_t courts() const {
        return static_cast<uint8_t>(c[1] + c[2] + c[3] + c[4]);
    }

    BMN_HD constexpr bool is_full_deck() const {
        return c[0] == kCountBlank && c[1] == kCountJ &&
               c[2] == kCountQ && c[3] == kCountK && c[4] == kCountA;
    }
};

// Path B MSI laptop (RTX 4060 Laptop SM 8.9 + i7-13620H + 32 GB RAM) guardrails.
namespace limits {

inline constexpr uint64_t kMaxVramBytes       = 6979321856ULL;  // 6.5 GiB
inline constexpr uint64_t kMinFreeVramBytes   = 734003200ULL;   // 700 MiB
inline constexpr uint64_t kMaxPinnedHostBytes = 536870912ULL;   // 512 MiB
inline constexpr uint64_t kMaxHostRamBytes    = 8589934592ULL;  // 8.0 GiB
inline constexpr uint64_t kMinHostRamBytes    = 4294967296ULL;  // 4.0 GiB
inline constexpr uint64_t kMinFreeDiskBytes   = 28000000000ULL; // 28 GB
inline constexpr uint64_t kMaxBmnDiskBytes    = 25000000000ULL; // 25 GB

inline constexpr uint32_t kTdrSliceMinMs      = 250u;
inline constexpr uint32_t kTdrSliceMaxMs      = 750u;
inline constexpr uint32_t kTdrHardBoundMs     = 1500u;

inline constexpr uint32_t kGpuSoftThrottleC   = 82u;
inline constexpr uint32_t kGpuHardAbortC      = 87u;
inline constexpr uint32_t kGpuCooldownMs      = 75u;
inline constexpr uint32_t kCpuSoftThrottleC   = 90u;
inline constexpr uint32_t kNvmlPollIntervalMs = 2000u;

} // namespace limits

} // namespace bmn
