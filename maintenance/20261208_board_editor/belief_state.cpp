// SPDX-License-Identifier: MIT
#include "belief_state.h"
#include "setup_context.h"
#include <algorithm>
#include <cstdio>

namespace jieqi {

std::vector<Position> dark_start_squares(const Rules& r, Player p) {
  std::vector<Position> out;
  for (const LayoutItem& it : r.layout(p))
    if (it.fake != PieceType::K) out.push_back(it.pos);
  std::sort(out.begin(), out.end(),
            [](const Position& a, const Position& b) { return a < b; });
  return out;
}

bool owner_of_dark_start(const Rules& r, Position q, Player& owner) {
  if (r.fake_type(Player::RED, q) != PieceType::NONE &&
      r.fake_type(Player::RED, q) != PieceType::K) {
    owner = Player::RED;
    return true;
  }
  if (r.fake_type(Player::BLACK, q) != PieceType::NONE &&
      r.fake_type(Player::BLACK, q) != PieceType::K) {
    owner = Player::BLACK;
    return true;
  }
  return false;
}

void ingest_record(BeliefState& b, const Rules& r, const PublicRecord& rec,
                   PieceType privately_learned) {
  (void)r;
  // 1) 行棋暗子首步揭示 -> 公开钉型（start = from）
  if (rec.mover_dark) {
    Pin pin;
    pin.owner = rec.side;
    pin.start = rec.from;
    pin.type = rec.revealed_type;
    pin.source = PinSource::MOVER_REVEAL_PUBLIC;
    pin.ply = rec.ply;
    b.pins[idx(rec.side)][rec.from.index()] = pin;
  }
  // 2) 吃暗子
  if (rec.cap.occurred && rec.cap.target_dark) {
    Player victim = Player::RED;
    bool known_owner = owner_of_dark_start(r, rec.cap.at, victim);
    if (!known_owner) return;  // 理论上不可能
    if (rec.cap.dark_type_public) {
      Pin pin;
      pin.owner = victim;
      pin.start = rec.cap.at;
      pin.type = rec.cap.revealed_type;
      pin.source = PinSource::DARK_CAPTURE_PUBLIC;
      pin.ply = rec.ply;
      b.pins[idx(victim)][rec.cap.at.index()] = pin;
    } else if (privately_learned != PieceType::NONE &&
               b.policy == CapturePolicy::CAPTURER_ONLY && rec.side == b.viewer) {
      Pin pin;
      pin.owner = victim;
      pin.start = rec.cap.at;
      pin.type = privately_learned;
      pin.source = PinSource::DARK_CAPTURE_PRIVATE;
      pin.ply = rec.ply;
      b.pins[idx(victim)][rec.cap.at.index()] = pin;
    }
  }
  b.ply = rec.ply + 1;
}

void finalize_constraints(BeliefState& b, const Rules& r) {
  for (int k = 0; k < 2; ++k) {
    Player p = k == 0 ? Player::RED : Player::BLACK;
    b.start_squares[k] = ui_setup::context.active ? ui_setup::context.darks[k] : dark_start_squares(r, p);
    b.unknown[k].clear();
    for (int t = 0; t < PT_COUNT; ++t) b.residual[k][t] = ui_setup::context.active ? ui_setup::context.pool[k][t] : r.spec().dark_pool[t];
    for (const auto& kv : b.pins[k]) {
      const Pin& pin = kv.second;
      b.residual[k][pidx(pin.type)]--;
    }
    for (Position q : b.start_squares[k])
      if (b.pins[k].find(q.index()) == b.pins[k].end()) b.unknown[k].push_back(q);
  }
}

BeliefState build_belief(const Rules& r, const Observation& obs) {
  BeliefState b;
  b.viewer = obs.viewer;
  b.policy = obs.policy;
  b.ply = obs.ply;
  for (int k = 0; k < 2; ++k)
    for (int t = 0; t < PT_COUNT; ++t) b.residual[k][t] = 0;
  for (const PublicRecord& rec : obs.public_history) {
    PieceType priv = PieceType::NONE;
    if (rec.cap.occurred && rec.cap.target_dark && !rec.cap.dark_type_public &&
        obs.policy == CapturePolicy::CAPTURER_ONLY && rec.side == obs.viewer) {
      for (const PrivateCapture& pc : obs.my_private_captures)
        if (pc.ply == rec.ply && pc.start_square == rec.cap.at) {
          priv = pc.type;
          break;
        }
    }
    ingest_record(b, r, rec, priv);
  }
  finalize_constraints(b, r);
  b.ply = obs.ply;
  return b;
}

int pinned_count(const BeliefState& b) {
  int n = 0;
  for (int k = 0; k < 2; ++k) n += (int)b.pins[k].size();
  return n;
}
int residual_total(const BeliefState& b) {
  int n = 0;
  for (int k = 0; k < 2; ++k)
    for (int t = 0; t < PT_COUNT; ++t) n += b.residual[k][t];
  return n;
}

std::string dump_constraints(const BeliefState& b) {
  std::string s;
  char buf[128];
  const char* srcname[3] = {"pub-reveal", "pub-cap", "priv-cap"};
  for (int k = 0; k < 2; ++k) {
    std::snprintf(buf, sizeof(buf), " [%s] pins=%zu unknown=%zu residual=",
                  k == 0 ? "RED" : "BLACK", b.pins[k].size(),
                  b.unknown[k].size());
    s += buf;
    for (int t = 0; t < PT_COUNT; ++t)
      if (b.residual[k][t] > 0) {
        std::snprintf(buf, sizeof(buf), "%c%d ", piece_id(static_cast<PieceType>(t)),
                      b.residual[k][t]);
        s += buf;
      }
    s += '\n';
    for (const auto& kv : b.pins[k]) {
      const Pin& p = kv.second;
      std::snprintf(buf, sizeof(buf), "    %s=%c (%s,ply%d)\n",
                    p.start.uci().c_str(), piece_id(p.type),
                    srcname[(int)p.source], p.ply);
      s += buf;
    }
  }
  return s;
}

}  // namespace jieqi
