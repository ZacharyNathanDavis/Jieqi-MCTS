constexpr std::string_view PieceToChar(" RACPNBK racpnbkXx");

struct ParsedHistoryMove {
    Move                 move = Move::none();
    std::optional<Piece> movedIdentity;
    std::optional<Piece> capturedIdentity;
};

Piece parse_history_identity(const Position& position,
                             char            token,
                             Color           expectedColor,
                             const char*     role) {
    const std::size_t idx = PieceToChar.find(token);
    if (idx == std::string_view::npos || idx == NO_PIECE || idx >= PIECE_NB)
        throw std::invalid_argument(std::string("invalid ") + role + " identity suffix");

    const Piece pc = Piece(idx);
    if (type_of(pc) < ROOK || type_of(pc) > BISHOP)
        throw std::invalid_argument(std::string("invalid ") + role + " identity suffix");
    if (color_of(pc) != expectedColor)
        throw std::invalid_argument(std::string("wrong color for ") + role + " identity suffix");
    if (position.rest_piece(pc) <= 0)
        throw std::invalid_argument(std::string(role) + " identity is absent from the pool");
    return pc;
}

ParsedHistoryMove parse_history_move(const Position& position, const std::string& token) {
    if (token.size() < 4 || token.size() > 6)
        throw std::invalid_argument(
          "history move must contain four coordinates and valid identities");

    ParsedHistoryMove parsed;
    parsed.move = UCIEngine::to_move(position, token.substr(0, 4));
    if (parsed.move == Move::none())
        throw std::invalid_argument("illegal or malformed move in position history");

    const bool movedDark = position.move_dark(parsed.move);
    const bool capturedDark =
      position.capture(parsed.move) && position.is_dark(parsed.move.to_sq());
    const Color mover = position.side_to_move();

    const std::size_t minimumSize = 4 + std::size_t(movedDark);
    const std::size_t maximumSize = minimumSize + std::size_t(capturedDark);
    if (token.size() < minimumSize || token.size() > maximumSize)
        throw std::invalid_argument("identity suffix does not match the hidden move/capture");

    std::size_t suffix = 4;
    if (movedDark)
        parsed.movedIdentity =
          parse_history_identity(position, token[suffix++], mover, "moved-dark");
    if (capturedDark && suffix < token.size())
        parsed.capturedIdentity =
          parse_history_identity(position, token[suffix++], ~mover, "captured-dark");

    return parsed;
}

void apply_history_move(Position&                position,
                        std::deque<StateInfo>&   states,
                        const ParsedHistoryMove& parsed) {
    states.emplace_back();
    position.do_move(parsed.move, states.back());
    if (parsed.movedIdentity)
        position.do_flip(parsed.move.to_sq(), *parsed.movedIdentity);
    if (parsed.capturedIdentity)
        position.remove_rest_piece(*parsed.capturedIdentity);
}

