#include "bmn/ref_sim.hpp"

#include <cassert>
#include <cstring>

namespace bmn {

namespace {

struct RefBoundarySnap {
    uint8_t lenA   = 0u;
    uint8_t lenB   = 0u;
    uint8_t active = 0u;
    Card    cards[RefPile::kCap] = {};

    bool operator==(const RefBoundarySnap& o) const {
        if (lenA != o.lenA || lenB != o.lenB || active != o.active) return false;
        const uint32_t total = static_cast<uint32_t>(lenA) + static_cast<uint32_t>(lenB);
        return std::memcmp(cards, o.cards, total) == 0;
    }
};

RefBoundarySnap snapshot_hands(const RefPile hands[2], uint8_t active) {
    RefBoundarySnap s;
    s.lenA   = hands[0].len;
    s.lenB   = hands[1].len;
    s.active = active;
    for (uint8_t i = 0u; i < hands[0].len; ++i) s.cards[i] = hands[0].at(i);
    for (uint8_t i = 0u; i < hands[1].len; ++i) {
        s.cards[static_cast<uint32_t>(hands[0].len) + i] = hands[1].at(i);
    }
    return s;
}

bool is_p2_j_blank(const RefPile& p2) {
    return p2.len == 2u && p2.at(0u) == Card::JACK && p2.at(1u) == Card::BLANK;
}

// Single trick card-by-card helper shared by full-game and J- piece reference sims.
// Draws from draw[0], draw[1]; on trick completion appends center to win[atk].
// Returns true if trick completed (sets winner_out = atk); returns false if a player
// emptied mid-trick (sets empty_player_out to the player who failed to draw).
bool step_trick_ref(RefPile* draw[2],
                    RefPile* win[2],
                    RefPile& center,
                    uint8_t& active,
                    uint32_t& turns,
                    uint8_t& empty_player_out) {
    uint8_t atk = 0u, def = 0u, penalty = 0u;
    while (true) {
        if (draw[active]->empty()) {
            empty_player_out = active;
            return false;
        }
        const Card c = draw[active]->pop_front();
        center.push_back(c);
        ++turns;
        if (is_court(c)) {
            atk     = active;
            def     = static_cast<uint8_t>(active ^ 1u);
            penalty = card_penalty(c);
            break;
        }
        active ^= 1u;
    }

    while (true) {
        bool interrupted = false;
        for (uint8_t i = 0u; i < penalty; ++i) {
            if (draw[def]->empty()) {
                empty_player_out = def;
                return false;
            }
            const Card c = draw[def]->pop_front();
            center.push_back(c);
            ++turns;
            if (is_court(c)) {
                const uint8_t tmp = atk;
                atk         = def;
                def         = tmp;
                penalty     = card_penalty(c);
                interrupted = true;
                break;
            }
        }
        if (!interrupted) {
            win[atk]->append_from(center);
            active = atk;
            return true;
        }
    }
}

} // namespace

bool parse_cards(const std::string& text, std::vector<Card>& out) {
    out.clear();
    out.reserve(text.size());
    for (char ch : text) {
        Card c = Card::BLANK;
        if (!char_to_card(ch, c)) {
            out.clear();
            return false;
        }
        out.push_back(c);
    }
    return true;
}

std::string cards_to_string(const std::vector<Card>& cards) {
    std::string s;
    s.reserve(cards.size());
    for (Card c : cards) s.push_back(card_to_char(c));
    return s;
}

CardCounts count_cards(const std::vector<Card>& cards) {
    CardCounts cc;
    for (Card c : cards) {
        const uint8_t idx = static_cast<uint8_t>(c);
        assert(idx < 5u);
        ++cc.c[idx];
    }
    return cc;
}

bool validate_standard_deal(const std::vector<Card>& p1,
                            const std::vector<Card>& p2,
                            bool require_balanced_26) {
    if (p1.size() + p2.size() != kDeckSize) return false;
    if (require_balanced_26 && (p1.size() != kHandSize || p2.size() != kHandSize)) {
        return false;
    }
    const CardCounts a = count_cards(p1);
    const CardCounts b = count_cards(p2);
    CardCounts total;
    for (int i = 0; i < 5; ++i) total.c[i] = static_cast<uint8_t>(a.c[i] + b.c[i]);
    return total.is_full_deck();
}

GameResult simulate_game_ref(const std::vector<Card>& p1,
                             const std::vector<Card>& p2,
                             uint8_t starting_active,
                             uint32_t max_tricks,
                             uint32_t fast_cutoff) {
    GameResult res;
    if (p1.size() + p2.size() >= RefPile::kCap || starting_active > 1u) {
        res.status = GameStatus::INVALID_DEAL;
        return res;
    }

    RefPile hands[2];
    RefPile center;
    for (Card c : p1) hands[0].push_back(c);
    for (Card c : p2) hands[1].push_back(c);

    if (hands[0].empty() || hands[1].empty()) {
        res.winner = hands[0].empty() ? 1u : 0u;
        res.status = GameStatus::FINITE;
        return res;
    }

    RefPile* draw[2] = {&hands[0], &hands[1]};
    uint8_t  active  = starting_active;
    uint32_t tricks  = 0u;
    uint32_t turns   = 0u;

    bool            brent_active = (fast_cutoff == 0u);
    uint32_t        power        = 1u;
    uint32_t        lam          = 0u;
    RefBoundarySnap tortoise;
    if (brent_active) tortoise = snapshot_hands(hands, active);

    while (tricks < max_tricks) {
        uint8_t empty_player = 0u;
        if (!step_trick_ref(draw, draw, center, active, turns, empty_player)) {
            res.tricks = tricks;
            res.turns  = turns;
            res.winner = static_cast<uint8_t>(empty_player ^ 1u);
            res.status = GameStatus::FINITE;
            return res;
        }
        ++tricks;

        if (hands[active ^ 1u].empty()) {
            res.tricks = tricks;
            res.turns  = turns;
            res.winner = active;
            res.status = GameStatus::FINITE;
            return res;
        }

        if (!brent_active) {
            if (tricks >= fast_cutoff) {
                brent_active = true;
                tortoise     = snapshot_hands(hands, active);
                power        = 1u;
                lam          = 0u;
            }
        } else {
            ++lam;
            const RefBoundarySnap hare = snapshot_hands(hands, active);
            if (hare == tortoise) {
                res.tricks       = tricks;
                res.turns        = turns;
                res.cycle_period = lam;
                res.winner       = 0xFFu;
                res.status       = GameStatus::INFINITE_CYCLE;
                return res;
            }
            if (lam == power) {
                tortoise = hare;
                power <<= 1u;
                lam = 0u;
            }
        }
    }

    res.tricks = tricks;
    res.turns  = turns;
    res.winner = 0xFFu;
    res.status = GameStatus::TRUNCATED_TMAX;
    return res;
}

RefPiecePass simulate_piece_ref(const std::vector<Card>& delta) {
    RefPiecePass out;
    assert(delta.size() + 3u < RefPile::kCap);

    RefPile front, back, p2, center;
    for (Card c : delta) front.push_back(c);
    front.push_back(Card::JACK); // Front = Delta J
    p2.push_back(Card::JACK);
    p2.push_back(Card::BLANK);   // P2 = J-

    RefPile* draw[2] = {&front, &p2};
    RefPile* win[2]  = {&back, &p2};
    uint8_t  active  = 0u;
    uint32_t tricks  = 0u;
    uint32_t turns   = 0u;
    out.max_p2_len   = 2u;

    while (true) {
        uint8_t empty_player = 0u;
        if (!step_trick_ref(draw, win, center, active, turns, empty_player)) {
            out.result.tricks = tricks;
            out.result.turns  = turns;
            out.result.crash  = (empty_player == 0u) ? CrashType::CRASH_1 : CrashType::CRASH_2;
            return out;
        }
        ++tricks;
        if (active == 1u && p2.len > out.max_p2_len) out.max_p2_len = p2.len;

        // Crash #2 (len(P2) == 0) has priority over Front empty.
        if (p2.empty()) {
            out.result.tricks = tricks;
            out.result.turns  = turns;
            out.result.crash  = CrashType::CRASH_2;
            return out;
        }
        if (front.empty()) {
            out.result.tricks = tricks;
            out.result.turns  = turns;
            if (active == 0u && is_p2_j_blank(p2)) {
                const uint8_t L = static_cast<uint8_t>(delta.size());
                assert(L >= 1u && back.len == static_cast<uint8_t>(L + 1u));
                assert(back.at(static_cast<uint8_t>(L - 1u)) == Card::JACK);
                assert(back.at(L) == Card::BLANK);

                out.out_piece.clear();
                out.out_piece.reserve(L);
                out.out_piece.push_back(Card::BLANK);
                for (uint8_t i = 0u; i + 1u < L; ++i) out.out_piece.push_back(back.at(i));
                out.result.crash      = CrashType::NONE;
                out.result.out_len    = L;
                out.result.is_vmm_out = (L >= 2u && out.out_piece[1] == Card::BLANK) ? 1u : 0u;
                return out;
            }
            out.result.crash = CrashType::CRASH_3;
            return out;
        }
    }
}

} // namespace bmn
