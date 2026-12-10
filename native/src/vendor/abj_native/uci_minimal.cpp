#include "uci.h"
#include "movegen.h"
#include "tt.h"
#include <stdexcept>
namespace Stockfish {
std::string UCIEngine::square(Square s) {
    return std::string{char('a' + file_of(s)), char('0' + rank_of(s))};
}

std::string UCIEngine::move(Move m) {
    if (m == Move::none())
        return "(none)";

    if (m == Move::null())
        return "0000";

    Square from = m.from_sq();
    Square to   = m.to_sq();

    std::string move = square(from) + square(to);

    return move;
}

Move UCIEngine::to_move(const Position& pos, std::string str) {
    if (str.size() != 4)
        return Move::none();

    for (const auto& m : MoveList<LEGAL>(pos))
        if (str == move(m))
            return m;

    return Move::none();
}


void prefetch(const void*) {}
TTEntry* TranspositionTable::first_entry(Key) const { throw std::logic_error("TT forbidden in rule-only reference"); }
}
