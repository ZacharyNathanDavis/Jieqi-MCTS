// SPDX-License-Identifier: MIT
#include "rules.h"
#include <algorithm>
#include <stdexcept>
#include <cmath>

namespace jieqi {

Rules::Rules(RuleSpec spec,bool native_abj) : spec_(std::move(spec)),native_abj_(native_abj) {
  if(native_abj_){
    // Explicit CLI profile: base YAML supplies geometry and information rules.
    // No root/internal repetition score is installed as TrueState.result.
    spec_.spec_revision="abj-sky-search-20261019";spec_.rule_family="abj_sky_search_experimental";
    spec_.perpetual_enabled=spec_.perp_check_enabled=spec_.perp_chase_enabled=false;
    spec_.repetition_enabled=spec_.insufficient_material_enabled=spec_.move_limit_enabled=false;
    spec_.natural_enabled=true;spec_.natural_plies=80;
  }
  for (int t = 0; t < N_SQ; ++t) {
    fake_[0][t] = PieceType::NONE;
    fake_[1][t] = PieceType::NONE;
    palace_[0][t] = false;
    palace_[1][t] = false;
  }
  for (int k = 0; k < 2; ++k) {
    Player p = k == 0 ? Player::RED : Player::BLACK;
    sorted_layout_[k] = spec_.layout[k];
    std::sort(sorted_layout_[k].begin(), sorted_layout_[k].end(),
              [](const LayoutItem& a, const LayoutItem& b) {
                return a.pos.index() < b.pos.index();
              });
    for (const LayoutItem& it : spec_.layout[k]) {
      fake_[k][it.pos.index()] = it.fake;
      if (it.fake == PieceType::K) king_start_[k] = it.pos;
    }
    for (int r : spec_.palace_rows[k])
      for (int c : spec_.palace_cols) palace_[k][Position(r, c).index()] = true;
  }
}

Rules Rules::load(const std::string& yaml_path) {
  return Rules(load_rulespec_file(yaml_path));
}

void Rules::add_target(const Board& b, Player owner, Position to,
                       std::vector<Position>& out) const {
  if (!to.valid()) return;
  const Piece* q = b.get(to);
  if (!q || q->owner != owner) out.push_back(to);  // 空格或敌方
}

std::vector<Position> Rules::piece_pseudo(const Board& b, Position from) const {
  std::vector<Position> out;
  const Piece* pc = b.get(from);
  if (!pc) return out;
  Player owner = pc->owner;
  bool dark = !pc->revealed;
  PieceType eff = dark ? fake_type(owner, from) : pc->type;
  if (eff == PieceType::NONE || eff == PieceType::K && dark) return out;

  auto slide = [&](int dr, int dc, bool cannon) {
    bool screen = false;
    int r = from.row + dr, c = from.col + dc;
    while (Position(r, c).valid()) {
      const Piece* q = b.get(Position(r, c));
      if (!q) {
        if (!cannon || !screen) out.push_back(Position(r, c));  // 车/炮不吃时走空
      } else {
        if (!cannon) {
          if (q->owner != owner) out.push_back(Position(r, c));
          break;
        }
        if (!screen) {
          screen = true;  // 炮架（明暗皆可）
        } else {
          if (q->owner != owner) out.push_back(Position(r, c));  // 隔子吃
          break;
        }
      }
      r += dr; c += dc;
    }
  };

  switch (eff) {
    case PieceType::R:
      slide(-1, 0, false); slide(1, 0, false);
      slide(0, -1, false); slide(0, 1, false);
      break;
    case PieceType::C:
      slide(-1, 0, true); slide(1, 0, true);
      slide(0, -1, true); slide(0, 1, true);
      break;
    case PieceType::N: {
      static const int mv[8][2] = {{-2,-1},{-2,1},{2,-1},{2,1},
                                   {-1,-2},{-1,2},{1,-2},{1,2}};
      for (auto& m : mv) {
        Position to(from.row + m[0], from.col + m[1]);
        if (!to.valid()) continue;
        int lr = std::abs(m[0]) == 2 ? (m[0] > 0 ? 1 : -1) : 0;
        int lc = std::abs(m[1]) == 2 ? (m[1] > 0 ? 1 : -1) : 0;
        Position leg(from.row + lr, from.col + lc);
        if (!b.is_empty(leg)) continue;  // 蹩马腿（明暗皆阻）
        add_target(b, owner, to, out);
      }
    } break;
    case PieceType::B: {
      // 假相(暗)不可过河/限半场；明相解除地域限制；塞象眼始终生效
      bool area = dark ? spec_.fake_bishop_half : !spec_.r_bishop_half_relaxed;
      static const int mv[4][2] = {{-2,-2},{-2,2},{2,-2},{2,2}};
      for (auto& m : mv) {
        Position to(from.row + m[0], from.col + m[1]);
        if (!to.valid()) continue;
        Position eye(from.row + m[0] / 2, from.col + m[1] / 2);
        if (!b.is_empty(eye)) continue;  // 塞象眼
        if (area && !on_own_half(owner, to)) continue;
        add_target(b, owner, to, out);
      }
    } break;
    case PieceType::A: {
      bool palace = dark ? spec_.fake_advisor_palace : !spec_.r_advisor_palace_relaxed;
      static const int mv[4][2] = {{-1,-1},{-1,1},{1,-1},{1,1}};
      for (auto& m : mv) {
        Position to(from.row + m[0], from.col + m[1]);
        if (!to.valid()) continue;
        if (palace && !in_palace(owner, to)) continue;
        add_target(b, owner, to, out);
      }
    } break;
    case PieceType::K: {
      static const int mv[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
      for (auto& m : mv) {
        Position to(from.row + m[0], from.col + m[1]);
        if (!to.valid()) continue;
        if (!in_palace(owner, to)) continue;  // 将永在九宫
        add_target(b, owner, to, out);
      }
    } break;
    case PieceType::P: {
      int fwd = owner == Player::BLACK ? 1 : -1;
      bool cr = crossed_river(owner, from);
      int cand[3][2] = {{fwd,0},{0,-1},{0,1}};
      for (int k = 0; k < (cr ? 3 : 1); ++k) {
        Position to(from.row + cand[k][0], from.col + cand[k][1]);
        if (!to.valid()) continue;
        add_target(b, owner, to, out);
      }
    } break;
    default: break;
  }
  return out;
}

PieceType Rules::public_type(const Piece& pc) const {
  return pc.revealed ? pc.type : fake_type(pc.owner, pc.pos);
}

bool Rules::piece_attacks(const Board& b, const Piece& pc, Position target) const {
  if (!pc.present || !target.valid()) return false;
  const Piece* target_piece = b.get(target);
  if (target_piece && target_piece->owner == pc.owner) return false;
  const int dr = target.row - pc.pos.row;
  const int dc = target.col - pc.pos.col;
  const PieceType type = public_type(pc);
  if (type == PieceType::R || type == PieceType::C) {
    const bool orthogonal = (dr == 0) != (dc == 0);
    if (!orthogonal) return false;
    const int sr = dr == 0 ? 0 : (dr > 0 ? 1 : -1);
    const int sc = dc == 0 ? 0 : (dc > 0 ? 1 : -1);
    int screens = 0;
    for (int r = pc.pos.row + sr, c = pc.pos.col + sc;
         r != target.row || c != target.col; r += sr, c += sc) {
      if (!b.is_empty(Position(r, c))) ++screens;
    }
    if (type == PieceType::R) return screens == 0;
    return target_piece ? screens == 1 : screens == 0;
  }
  switch (type) {
    case PieceType::N: {
      const int adr = std::abs(dr), adc = std::abs(dc);
      if (!((adr == 2 && adc == 1) || (adr == 1 && adc == 2))) return false;
      const Position leg(pc.pos.row + (adr == 2 ? (dr > 0 ? 1 : -1) : 0),
                         pc.pos.col + (adc == 2 ? (dc > 0 ? 1 : -1) : 0));
      return b.is_empty(leg);
    }
    case PieceType::B:
      if (std::abs(dr) != 2 || std::abs(dc) != 2) return false;
      if ((pc.revealed ? !spec_.r_bishop_half_relaxed : spec_.fake_bishop_half) &&
          !on_own_half(pc.owner, target)) return false;
      return b.is_empty(Position(pc.pos.row + dr / 2, pc.pos.col + dc / 2));
    case PieceType::A: {
      if (std::abs(dr) != 1 || std::abs(dc) != 1) return false;
      const bool palace_bound = pc.revealed ? !spec_.r_advisor_palace_relaxed
                                            : spec_.fake_advisor_palace;
      return !palace_bound || in_palace(pc.owner, target);
    }
    case PieceType::K:
      if (std::abs(dr) + std::abs(dc) != 1) return false;
      return in_palace(pc.owner, target);
    case PieceType::P: {
      const int fwd = pc.owner == Player::BLACK ? 1 : -1;
      if (dr == fwd && dc == 0) return true;
      return crossed_river(pc.owner, pc.pos) && dr == 0 && std::abs(dc) == 1;
    }
    default:
      return false;
  }
}

bool Rules::attacked_by_revealed(const Board& b, Player by, Position target) const {
  for (const Piece& pc : b.cells()) {
    if (pc.present && pc.owner == by && pc.revealed &&
        piece_attacks(b, pc, target))
      return true;
  }
  return false;
}

bool Rules::flying_general(const Board& b) const {
  const Piece* rk = b.king_of(Player::RED);
  const Piece* bk = b.king_of(Player::BLACK);
  if (!rk || !bk) return false;
  if (rk->pos.col != bk->pos.col) return false;
  int c = rk->pos.col;
  int lo = std::min(rk->pos.row, bk->pos.row) + 1;
  int hi = std::max(rk->pos.row, bk->pos.row) - 1;
  for (int r = lo; r <= hi; ++r)
    if (!b.is_empty(Position(r, c))) return false;  // 任意子（含暗子）阻隔
  return true;
}

bool Rules::in_check(const Board& b, Player p) const {
  const Piece* k = b.king_of(p);
  if (!k) return true;  // 将已不在（被吃）视为“受击/终局”
  if (flying_general(b)) return true;
  if (spec_.dark_gives_check) {
    for (const Piece& pc : b.cells())
      if (pc.present && pc.owner != p && piece_attacks(b, pc, k->pos)) return true;
    return false;
  }
  return attacked_by_revealed(b, other(p), k->pos);
}

std::vector<PieceId> Rules::checking_pieces(const Board& after, Player side) const {
  std::vector<PieceId> out;
  const Piece* k = after.king_of(other(side));
  if (!k) return out;
  for (const Piece& pc : after.cells()) {
    if (pc.present && pc.owner == side && (pc.revealed || spec_.dark_gives_check) &&
        piece_attacks(after, pc, k->pos)) {
      // A face-down attacker's square is public; its actual PieceId is private.
      out.push_back(pc.revealed ? pc.id : PieceId{side, PieceType::NONE, pc.pos.index()});
    }
  }
  return out;
}

bool Rules::detect_chase(const Board& after, Player mover, const PieceId& moved,
                        PieceId& chaser, PieceId& target) const {
  if (!spec_.perp_chase_enabled) return false;
  const Piece* ch = nullptr;
  for (const Piece* pc : after.pieces())
    if (pc->present && pc->owner == mover && pc->id == moved) { ch = pc; break; }
  if (!ch || !ch->revealed) return false;
  bool exempt = false;
  for (PieceType e : spec_.chase_exempt) if (e == ch->type) exempt = true;
  if (exempt) return false;  // 卒/帅/士/象 可长捉
  double chv = spec_.value[static_cast<int>(ch->type)];
  const Piece* best = nullptr;
  for (Position to : piece_pseudo(after, ch->pos)) {
    const Piece* t = after.get(to);
    if (!t || t->owner == mover) continue;
    if (!t->revealed) continue;  // v0.1 不对暗子定义“捉”
    if (!spec_.perp_chase_target_non_king) {}
    if (t->type == PieceType::K) continue;
    if (spec_.value[static_cast<int>(t->type)] > chv + 1e-9) continue;
    if (!best || spec_.value[static_cast<int>(t->type)] >
                     spec_.value[static_cast<int>(best->type)] + 1e-9 ||
        (spec_.value[static_cast<int>(t->type)] ==
             spec_.value[static_cast<int>(best->type)] &&
         t->pos.index() < best->pos.index()))
      best = t;
  }
  if (!best) return false;
  chaser = ch->id;
  target = best->id;
  return true;
}

bool Rules::can_capture(const Board& b, const Piece& attacker, Position target) const {
  const Piece* victim = b.get(target);
  if (!victim || !piece_attacks(b, attacker, target)) return false;
  // Moving an attacker changes occupancy. Its hidden face cannot affect whether
  // enemy pieces then attack our king, and must not enter this public decision.
  Board taken = b;
  taken.remove(target);
  taken.move(attacker.pos, target);
  return !in_check(taken, attacker.owner);
}

bool Rules::counts_as_chase(const Board& b, const Piece& attacker, const Piece& target) const {
  const PieceType a = public_type(attacker);
  const PieceType t = public_type(target);
  if (a == PieceType::K || a == PieceType::P || t == PieceType::K ||
      (t == PieceType::P && !crossed_river(target.owner, target.pos))) return false;
  if (!can_capture(b, attacker, target.pos)) return false;
  if (a == t && can_capture(b, target, attacker.pos)) return false;
  if (((a == PieceType::N || a == PieceType::C) && t == PieceType::R) ||
      ((a == PieceType::A || a == PieceType::B) &&
       (t == PieceType::R || t == PieceType::N || t == PieceType::C))) return true;

  // Protection is a legal recapture after the attacker has taken the victim.
  // In particular, the original attacker's square no longer screens a cannon.
  Board taken = b;
  taken.remove(target.pos);
  taken.move(attacker.pos, target.pos);
  for (const Piece& defender : taken.cells()) {
    if (defender.present && defender.owner == target.owner &&
        can_capture(taken, defender, target.pos)) return false;
  }
  return true;
}

std::vector<Position> Rules::mistboard_chase_targets(const Board& before, const Board& after,
                                                     const Move& move, Player us) const {
  std::vector<Position> targets;
  for (const Piece& victim : after.cells()) {
    if (!victim.present || victim.owner == us || public_type(victim) == PieceType::K) continue;
    for (const Piece& attacker : after.cells()) {
      if (!attacker.present || attacker.owner != us ||
          !counts_as_chase(after, attacker, victim)) continue;
      // Compare the same physical attacker and victim on both boards. Moving
      // a screen or unpinning a piece can create a chase by a stationary piece.
      const Position old_square = attacker.pos == move.to ? move.from : attacker.pos;
      const Piece* previous = before.get(old_square);
      if (previous && counts_as_chase(before, *previous, *before.get(victim.pos))) continue;
      targets.push_back(victim.pos);
      break;
    }
  }
  return targets;
}

static bool contains_id(const std::vector<PieceId>& v, const PieceId& x) {
  for (const auto& y : v) if (y == x) return true;
  return false;
}

bool Rules::perpetual_forbidden(const Board& after, Player us, const PieceId& moved,
                               const RuleContext& ctx, bool& mutual_check,
                               bool& mutual_chase) const {
  mutual_check = mutual_chase = false;
  if (!spec_.perpetual_enabled) return false;
  int k = static_cast<int>(us), o = static_cast<int>(other(us));
  bool forbid = false;

  // ---- 长将 ----
  if (spec_.perp_check_enabled) {
    std::vector<PieceId> cps = checking_pieces(after, us);
    if (!cps.empty()) {
      auto projected = ctx.check_moves[k];
      projected.push_back(cps);
      int length = ctx.check_streak[k] > 0 ? ctx.check_streak[k] + 1 : 1;
      std::vector<PieceId> distinct;
      for (const auto& set : projected)
        for (const auto& id : set)
          if (!contains_id(distinct, id)) distinct.push_back(id);
      int D = static_cast<int>(distinct.size());
      int cap = D >= 3 ? spec_.perp_check_3 : D == 2 ? spec_.perp_check_2
                                                     : spec_.perp_check_1;
      bool viol = length > cap;
      // 任一将军子不得连续超过 per_piece_max
      for (const auto& id : cps) {
        int run = 1;
        for (auto it = ctx.check_moves[k].rbegin(); it != ctx.check_moves[k].rend();
             ++it) {
          if (contains_id(*it, id)) ++run; else break;
        }
        if (run > spec_.perp_piece_max) viol = true;
      }
      if (viol) {
        if (ctx.check_streak[o] >= 2) mutual_check = true;  // 双方相互长将
        else forbid = true;
      }
    }
  }

  // ---- 长捉 ----
  if (spec_.perp_chase_enabled) {
    PieceId ch, tg;
    if (detect_chase(after, us, moved, ch, tg)) {
      int proj = (ctx.chase_active[k] && ctx.chase_chaser[k] == ch &&
                  ctx.chase_target[k] == tg)
                     ? ctx.chase_streak[k] + 1
                     : 1;
      if (proj > spec_.perp_chase_rounds) {
        if (ctx.chase_active[o] && ctx.chase_streak[o] >= 2)
          mutual_chase = true;  // 双方相互长捉
        else forbid = true;
      }
    }
  }
  return forbid;
}

bool Rules::legal(const Board& before, const Move& m, Player us,
                  const RuleContext* ctx) const {
  const Piece* mover = before.get(m.from);
  if (!mover || mover->owner != us) return false;
  if (before.get(m.to) && before.get(m.to)->owner == us) return false;
  if(native_abj_ && ctx){
    if(!ctx->native_abj)throw std::runtime_error("missing native ABJ rule history");
    auto u=m.uci();u[1]=char('0'+9-m.from.row);u[3]=char('0'+9-m.to.row);
    return ctx->native_abj->allowed(u);
  }
  Board after = before;
  bool mover_dark = !mover->revealed;
  if (const Piece* tgt = after.get(m.to)) {
    (void)tgt;
    after.remove(m.to);
  }
  after.move(m.from, m.to);
  if (mover_dark) after.set_revealed(m.to, true);
  if (in_check(after, us)) return false;
  if (ctx && !spec_.is_mistboard() && !mover_dark && !before.get(m.to)) {
    bool mc = false, mch = false;
    if (perpetual_forbidden(after, us, mover->id, *ctx, mc, mch)) return false;
  }
  return true;
}

}  // namespace jieqi
