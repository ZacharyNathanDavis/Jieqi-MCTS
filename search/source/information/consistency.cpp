// SPDX-License-Identifier: MIT
#include "consistency.h"

namespace jieqi {

static ConsistencyReport check_multiset(const Rules& rules,
                                        const InitialWorld& world) {
  for (int k = 0; k < 2; ++k) {
    Player p = k == 0 ? Player::RED : Player::BLACK;
    int counts[PT_COUNT] = {};
    int assigned = 0;
    for (int sq = 0; sq < N_SQ; ++sq) {
      PieceType t = world.t[k][sq];
      Position q = pos_from_index(sq);
      bool is_start = rules.fake_type(p, q) != PieceType::NONE &&
                      rules.fake_type(p, q) != PieceType::K;
      if (t != PieceType::NONE) {
        assigned++;
        if (!is_start)
          return {false, "world assigns type to non-start square " + q.uci()};
        if (t == PieceType::K)
          return {false, "dark pool must not contain king at " + q.uci()};
        counts[pidx(t)]++;
      }
    }
    if (assigned != rules.spec().dark_count_per_side)
      return {false, "assigned count != 15"};
    for (int t = 0; t < PT_COUNT; ++t)
      if (counts[t] != rules.spec().dark_pool[t])
        return {false, std::string("multiset mismatch for ") +
                           piece_id(static_cast<PieceType>(t))};
  }
  return {};
}

ConsistencyReport check_pins(const Rules& rules, const InitialWorld& world,
                             const BeliefState& belief) {
  ConsistencyReport mm = check_multiset(rules, world);
  if (!mm) return mm;
  for (int k = 0; k < 2; ++k) {
    Player p = k == 0 ? Player::RED : Player::BLACK;
    for (const auto& kv : belief.pins[k]) {
      const Pin& pin = kv.second;
      PieceType wt = world.at(p, pin.start);
      if (wt != pin.type)
        return {false, "pin mismatch at " + pin.start.uci() + " expected " +
                           piece_id(pin.type) + " world " + piece_id(wt)};
    }
    // 未知槽数量必须等于剩余多集总量
    int resid = 0;
    for (int t = 0; t < PT_COUNT; ++t) resid += belief.residual[k][t];
    if (resid != (int)belief.unknown[k].size())
      return {false, "residual/unknown slot count mismatch"};
    if (resid < 0) return {false, "negative residual (over-constrained)"};
  }
  return {};
}

ConsistencyReport is_consistent(const Rules& rules, const InitialWorld& world,
                                const BeliefState& belief,
                                ConsistencyLevel level) {
  ConsistencyReport r = check_pins(rules, world, belief);
  if (!r || level == ConsistencyLevel::PIN_MULTISET) return r;
  // FULL_REPLAY 需要观测中的着法序列；无观测时无法重放。
  return {false, "FULL_REPLAY requires an Observation"};
}

static bool same_public_record(const PublicRecord& a, const PublicRecord& b) {
  return a.ply == b.ply && a.side == b.side && a.from == b.from && a.to == b.to &&
         a.mover_dark == b.mover_dark && a.revealed_type == b.revealed_type &&
         a.cap.occurred == b.cap.occurred &&
         a.cap.target_dark == b.cap.target_dark &&
         a.cap.dark_type_public == b.cap.dark_type_public &&
         a.cap.at == b.cap.at && a.cap.revealed_type == b.cap.revealed_type;
}

ConsistencyReport is_consistent(const Rules& rules, const InitialWorld& world,
                                const Observation& obs, ConsistencyLevel level) {
  BeliefState belief = build_belief(rules, obs);
  ConsistencyReport r = check_pins(rules, world, belief);
  if (!r || level == ConsistencyLevel::PIN_MULTISET) return r;

  TrueState st(rules);
  st.init_from_world(world);
  for (const PublicRecord& exp : obs.public_history) {
    if (st.side_to_move() != exp.side)
      return {false, "replay side mismatch at ply " + std::to_string(exp.ply)};
    Move m(exp.from, exp.to);
    if (!rules.legal(st.board(), m, exp.side))
      return {false, "replay illegal move " + m.uci() + " at ply " +
                         std::to_string(exp.ply)};
    if (!st.apply(m, /*evaluate_terminal=*/false))
      return {false, "replay apply failed at ply " + std::to_string(exp.ply)};
    const PublicRecord& got = st.history().back();
    if (!same_public_record(got, exp))
      return {false, "replay public record mismatch at ply " +
                         std::to_string(exp.ply)};
  }
  st.reevaluate_terminal();
  // 棋盘视角编码一致
  for (int sq = 0; sq < N_SQ; ++sq) {
    Position q = pos_from_index(sq);
    if (cell_view_code(st.board().get(q)) != obs.cell[sq])
      return {false, "replay board view mismatch at " + q.uci()};
  }
  if (st.side_to_move() != obs.side_to_move || st.ply() != obs.ply ||
      st.result() != obs.result || st.public_hash() != obs.public_hash)
    return {false, "replay scalar mismatch"};
  // capturer_only 私有账一致
  const auto& priv = st.private_captures(obs.viewer);
  if (priv.size() != obs.my_private_captures.size())
    return {false, "replay private ledger size mismatch"};
  for (size_t i = 0; i < priv.size(); ++i) {
    const PrivateCapture& a = priv[i];
    const PrivateCapture& b = obs.my_private_captures[i];
    if (a.ply != b.ply || a.start_square != b.start_square ||
        a.type != b.type || a.owner != b.owner)
      return {false, "replay private ledger entry mismatch"};
  }
  return {};
}

}  // namespace jieqi
