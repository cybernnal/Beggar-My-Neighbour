#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "bmn/types.hpp"

namespace bmn {

// Fixed-capacity circular queue for simple, ground-truth card-by-card simulation.
struct RefPile {
    static constexpr uint32_t kCap = 128u;
    static constexpr uint32_t kMask = kCap - 1u;

    Card    buf[kCap] = {};
    uint8_t head      = 0u;
    uint8_t len       = 0u;

    void clear() {
        head = 0u;
        len  = 0u;
    }

    bool empty() const { return len == 0u; }

    Card at(uint8_t i) const {
        return buf[(static_cast<uint32_t>(head) + i) & kMask];
    }

    void push_back(Card c) {
        buf[(static_cast<uint32_t>(head) + len) & kMask] = c;
        ++len;
    }

    Card pop_front() {
        Card c = buf[head];
        head = static_cast<uint8_t>((static_cast<uint32_t>(head) + 1u) & kMask);
        --len;
        return c;
    }

    void append_from(RefPile& src) {
        while (src.len > 0u) {
            push_back(src.pop_front());
        }
    }
};

struct RefPiecePass {
    PieceResult       result;
    std::vector<Card> out_piece; // f(Delta) = -W' when result.crash == CrashType::NONE
    uint8_t           max_p2_len = 2u;
};

// Parse string of '-', 'J', 'Q', 'K', 'A' into cards. Returns false on invalid char.
bool parse_cards(const std::string& text, std::vector<Card>& out);

// Convert card sequence back to '-', 'J', 'Q', 'K', 'A' string.
std::string cards_to_string(const std::vector<Card>& cards);

// Count card histogram [0]=-, [1]=J, [2]=Q, [3]=K, [4]=A.
CardCounts count_cards(const std::vector<Card>& cards);

// Validate exact standard 52-card histogram (36-, 4J, 4Q, 4K, 4A).
// If require_balanced_26 is true, also enforces p1.size() == 26 && p2.size() == 26.
bool validate_standard_deal(const std::vector<Card>& p1,
                            const std::vector<Card>& p2,
                            bool require_balanced_26 = true);

// Independent byte-array ground-truth full-game simulator with Brent cycle detection.
// Uses exact Nessler trick/turn counting conventions.
GameResult simulate_game_ref(const std::vector<Card>& p1,
                             const std::vector<Card>& p2,
                             uint8_t starting_active = 0u,
                             uint32_t max_tricks = T_max,
                             uint32_t fast_cutoff = 0u);

// Independent byte-array ground-truth J- local piece pass simulator for f(Delta).
RefPiecePass simulate_piece_ref(const std::vector<Card>& delta);

} // namespace bmn
