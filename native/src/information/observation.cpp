// SPDX-License-Identifier: MIT
#include "observation.h"
#include <algorithm>
#include <cstdio>
#include <sstream>

namespace jieqi {

std::string observation_key(const Observation& o) {
  std::ostringstream s;
  s << idx(o.viewer) << ',' << int(o.policy) << ',' << o.ply << ','
    << idx(o.side_to_move) << ',' << int(o.result) << ',' << o.no_progress
    << ',' << o.public_hash << ',' << o.rule_summary.repetition_count
    << ',' << o.rule_summary.check_plies_counted << ';';
  for (int k = 0; k < 2; ++k)
    s << o.rule_summary.check_streak[k] << ','
      << o.rule_summary.check_piece_streak[k] << ','
      << o.rule_summary.check_distinct_pieces[k] << ','
      << o.rule_summary.chase_streak[k] << ';';
  for (int c : o.cell) s << c << ',';
  s << ';' << o.public_history.size() << ';';
  for (const auto& r : o.public_history) {
    s << r.ply << ',' << idx(r.side) << ',' << r.from.index() << ',' << r.to.index()
      << ',' << r.mover_dark << ',' << pidx(r.revealed_type) << ',' << r.uci << ','
      << r.cap.occurred << ',' << r.cap.target_dark << ',' << r.cap.dark_type_public
      << ',' << int(r.cap.at.row) << ',' << int(r.cap.at.col) << ','
      << pidx(r.cap.revealed_type) << ';';
  }
  s << o.my_private_captures.size() << ';';
  for (const auto& c : o.my_private_captures)
    s << c.ply << ',' << c.start_square.index() << ',' << pidx(c.type)
      << ',' << idx(c.owner) << ';';
  return s.str();
}

int cell_view_code(const Piece* p) {
  if (!p) return 0;
  if (!p->revealed) return 1 + idx(p->owner);  // 暗子：仅有“归属方未知块”
  return 3 + idx(p->owner) * PT_COUNT + pidx(p->type);
}

Observation build_observation_summary(const TrueState& s, Player viewer) {
  Observation o;
  o.viewer = viewer;
  o.policy = s.policy();
  o.ply = s.ply();
  o.side_to_move = s.side_to_move();
  o.result = s.result();
  o.no_progress = s.no_progress();
  o.public_hash = s.public_hash();
  o.rule_summary.repetition_count = s.repetition_count(s.public_hash());
  o.rule_summary.check_plies_counted = s.check_plies_counted();
  const RuleContext& ctx = s.rule_context();
  for (int k = 0; k < 2; ++k) {
    o.rule_summary.check_streak[k] = ctx.check_streak[k];
    o.rule_summary.chase_streak[k] =
        ctx.chase_active[k] ? ctx.chase_streak[k] : 0;
    std::vector<PieceId> distinct;
    for (const auto& move_checkers : ctx.check_moves[k]) {
      for (const PieceId& id : move_checkers)
        if (std::find(distinct.begin(), distinct.end(), id) == distinct.end())
          distinct.push_back(id);
    }
    o.rule_summary.check_distinct_pieces[k] = static_cast<int>(distinct.size());
    if (!ctx.check_moves[k].empty()) {
      for (const PieceId& id : ctx.check_moves[k].back()) {
        int run = 0;
        for (auto it = ctx.check_moves[k].rbegin();
             it != ctx.check_moves[k].rend(); ++it) {
          if (std::find(it->begin(), it->end(), id) == it->end()) break;
          ++run;
        }
        o.rule_summary.check_piece_streak[k] =
            std::max(o.rule_summary.check_piece_streak[k], run);
      }
    }
  }
  o.cell.fill(0);
  for (int sq = 0; sq < N_SQ; ++sq)
    o.cell[sq] = cell_view_code(s.board().get(pos_from_index(sq)));
  return o;
}

Observation build_observation(const TrueState& s, Player viewer) {
  Observation o = build_observation_summary(s, viewer);
  // PublicRecord 在 apply 时已按 policy 脱敏（非 public 策略下吃暗子型不入库）。
  o.public_history = s.history();
  o.my_private_captures = s.private_captures(viewer);
  return o;
}

bool Observation::operator==(const Observation& o) const {
  if (viewer != o.viewer || policy != o.policy || ply != o.ply ||
      side_to_move != o.side_to_move || result != o.result ||
      no_progress != o.no_progress || public_hash != o.public_hash || cell != o.cell ||
      rule_summary.repetition_count != o.rule_summary.repetition_count ||
      rule_summary.check_plies_counted != o.rule_summary.check_plies_counted ||
      rule_summary.check_streak != o.rule_summary.check_streak ||
      rule_summary.check_piece_streak != o.rule_summary.check_piece_streak ||
      rule_summary.check_distinct_pieces != o.rule_summary.check_distinct_pieces ||
      rule_summary.chase_streak != o.rule_summary.chase_streak)
    return false;
  if (public_history.size() != o.public_history.size()) return false;
  for (size_t i = 0; i < public_history.size(); ++i) {
    const PublicRecord& a = public_history[i];
    const PublicRecord& b = o.public_history[i];
    if (a.ply != b.ply || a.side != b.side || a.from != b.from || a.to != b.to ||
        a.mover_dark != b.mover_dark || a.revealed_type != b.revealed_type ||
        a.uci != b.uci)
      return false;
    const PublicCapture& x = a.cap, &y = b.cap;
    if (x.occurred != y.occurred || x.target_dark != y.target_dark ||
        x.dark_type_public != y.dark_type_public || x.at != y.at ||
        x.revealed_type != y.revealed_type)
      return false;
  }
  if (my_private_captures.size() != o.my_private_captures.size()) return false;
  for (size_t i = 0; i < my_private_captures.size(); ++i) {
    const PrivateCapture& a = my_private_captures[i];
    const PrivateCapture& b = o.my_private_captures[i];
    if (a.ply != b.ply || a.start_square != b.start_square ||
        a.type != b.type || a.owner != b.owner)
      return false;
  }
  return true;
}

std::string Observation::board_ansi() const {
  std::string out;
  char buf[16];
  for (int r = 0; r < ROWS; ++r) {
    for (int c = 0; c < COLS; ++c) {
      int code = cell[r * COLS + c];
      if (code == 0) std::snprintf(buf, sizeof(buf), " . ");
      else if (code <= 2) std::snprintf(buf, sizeof(buf), code == 1 ? " d " : " D ");
      else {
        int v = code - 3;
        Player ow = v / PT_COUNT == 0 ? Player::RED : Player::BLACK;
        PieceType t = static_cast<PieceType>(v % PT_COUNT);
        std::snprintf(buf, sizeof(buf), "%c%c ", ow == Player::RED ? 'r' : 'b',
                      piece_id(t));
      }
      out += buf;
    }
    out += '\n';
  }
  return out;
}

std::string assert_no_information_leak(const Observation& o) {
  // 1) 棋盘格：暗子编码只能是 1/2（无身份）。
  for (int sq = 0; sq < N_SQ; ++sq) {
    int code = o.cell[sq];
    if (code == 1 || code == 2 || code == 0) continue;
    if (code >= 3) continue;  // 明子带身份合法
    return "illegal cell code " + std::to_string(code);
  }
  // 2) 公开历史：吃暗子的真身只有在 public 策略下才允许出现。
  for (const PublicRecord& r : o.public_history) {
    if (r.cap.occurred && r.cap.target_dark) {
      if (o.policy != CapturePolicy::PUBLIC && r.cap.revealed_type != PieceType::NONE)
        return "dark-capture type leaked into public history at ply " +
               std::to_string(r.ply);
      if (o.policy == CapturePolicy::HIDDEN_FROM_ALL && r.cap.dark_type_public)
        return "dark_type_public set under hidden_from_all";
    }
  }
  // 3) 私有账只能包含 viewer 作为吃子方的记录（owner 为被吃方，任意）。
  for (const PrivateCapture& pc : o.my_private_captures) {
    if (o.policy != CapturePolicy::CAPTURER_ONLY)
      return "private capture ledger non-empty outside capturer_only";
    (void)pc;
  }
  return "";
}

}  // namespace jieqi
