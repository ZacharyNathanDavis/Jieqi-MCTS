// SPDX-License-Identifier: MIT
#include "game.h"
#include "setup_context.h"
#include <algorithm>
#include <array>
#include <bitset>
#include <cctype>
#include <stdexcept>

namespace jieqi {

InitialWorld make_empty_world(uint64_t seed) {
  InitialWorld w;
  for (int k = 0; k < 2; ++k)
    for (int s = 0; s < N_SQ; ++s) w.t[k][s] = PieceType::NONE;
  w.seed = seed;
  return w;
}

void TrueState::place_from_world(const InitialWorld& world) {
  board_.clear();
  truth_ = world;
  history_.clear();
  history_.reserve(400);
  for (auto& v : private_captures_) v.clear();
  for (auto& v : private_captures_) v.reserve(32);
  truth_dark_captures_.clear();
  truth_dark_captures_.reserve(32);
  for (int k = 0; k < 2; ++k)
    for (int t = 0; t < PT_COUNT; ++t) captured_revealed_[k][t] = 0;
  rep_count_.clear();
  reversible_positions_.clear();
  cur_ = ui_setup::context.active ? ui_setup::context.side : Player::RED;
  ply_ = 0;
  no_progress_ = 0;
  check_plies_counted_ = 0;
  ctx_ = RuleContext{};
  for (auto& moves : ctx_.check_moves) moves.reserve(18);
  result_ = GameResult::ONGOING;
  rep_count_.reserve(512);

  int instance[2][PT_COUNT] = {};
  for (int k = 0; k < 2; ++k) {
    Player p = k == 0 ? Player::RED : Player::BLACK;
    if(ui_setup::context.active) {
      for(int sq=0;sq<N_SQ;++sq){const char c=ui_setup::context.cells[sq];
        if(c=='.'||ui_setup::owner(c)!=k)continue;
        Piece pc;pc.owner=p;pc.pos=pos_from_index(sq);pc.present=true;
        pc.revealed=c!='X'&&c!='x';pc.type=ui_setup::type_at(world,p,pc.pos);
        if(pc.type==PieceType::NONE||(!pc.revealed&&pc.type==PieceType::K))throw std::runtime_error("setup missing sampled identity");
        pc.id=PieceId{p,pc.type,instance[k][pidx(pc.type)]++};board_.place(pc);
      }
      continue;
    }
    for (const LayoutItem& it : rules_->sorted_layout(p)) {
      Piece pc;
      pc.owner = p;
      pc.pos = it.pos;
      pc.present = true;
      if (it.fake == PieceType::K) {
        pc.type = PieceType::K;
        pc.revealed = true;
      } else {
        PieceType real = world.at(p, it.pos);
        if (real == PieceType::NONE || real == PieceType::K)
          throw std::runtime_error("init: missing dark assignment at " +
                                   it.pos.uci());
        pc.type = real;
        pc.revealed = false;
      }
      int ii = instance[k][pidx(pc.type)]++;
      pc.id = PieceId{p, pc.type, ii};
      board_.place(pc);
    }
  }
  public_hash_ = compute_public_hash();
  rep_count_[public_hash_] = 1;
  if (spec().is_mistboard())
    reversible_positions_.push_back(public_hash_);
  if(rules_->native_abj())ctx_.native_abj=AbjRuleState::from_history(
    "xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX w R2A2C2P5N2B2r2a2c2p5n2b2 0 1");
}

void TrueState::init_random(uint64_t game_seed) {
  if(ui_setup::context.active){
    game_seed_=game_seed;InitialWorld w=make_empty_world(game_seed);
    for(int k=0;k<2;++k){auto side=k?Player::BLACK:Player::RED;std::vector<PieceType> pool;
      for(int t=0;t<PT_COUNT;++t)for(int n=0;n<ui_setup::context.pool[k][t];++n)pool.push_back(static_cast<PieceType>(t));
      Rng rng(splitmix64_const(game_seed ^ (k?0x424C4102ULL:0x52454401ULL)));rng.shuffle(pool);
      const auto& dark=ui_setup::context.darks[k];if(pool.size()!=dark.size())throw std::runtime_error("setup pool count");
      for(size_t i=0;i<pool.size();++i)w.set(side,dark[i],pool[i]);
    }
    place_from_world(w);return;
  }
  game_seed_ = game_seed;
  InitialWorld w = make_empty_world(game_seed);
  // 红/黑各用一条由 game_seed 派生的独立确定性洗牌流
  for (int k = 0; k < 2; ++k) {
    Player p = k == 0 ? Player::RED : Player::BLACK;
    uint64_t salt = k == 0 ? 0x52454401ULL : 0x424C4102ULL;  // "RED"/"BLA"
    Rng r(splitmix64_const(game_seed ^ salt));
    std::vector<Position> dark_pos;
    for (const LayoutItem& it : rules_->layout(p))
      if (it.fake != PieceType::K) dark_pos.push_back(it.pos);
    std::sort(dark_pos.begin(), dark_pos.end(),
              [](const Position& a, const Position& b) { return a < b; });
    std::vector<PieceType> pool;
    for (int t = 0; t < PT_COUNT; ++t)
      for (int n = 0; n < spec().dark_pool[t]; ++n)
        pool.push_back(static_cast<PieceType>(t));
    if (pool.size() != dark_pos.size())
      throw std::runtime_error("dark pool / position count mismatch");
    r.shuffle(pool);
    for (size_t i = 0; i < dark_pos.size(); ++i)
      w.set(p, dark_pos[i], pool[i]);
  }
  place_from_world(w);
}

void TrueState::init_from_world(const InitialWorld& world) {
  game_seed_ = world.seed;
  place_from_world(world);
}

namespace {

struct WorldIdentityMap {
  std::array<std::array<PieceId, N_SQ>, 2> by_start{};
  std::array<std::array<std::array<Position, 16>, PT_COUNT>, 2> start_by_id{};
};

WorldIdentityMap make_world_identity_map(const Rules& rules,
                                         const InitialWorld& world) {
  WorldIdentityMap map;
  for (auto& owner : map.start_by_id)
    for (auto& type : owner)
      type.fill(Position(-1, -1));
  std::array<std::array<int, PT_COUNT>, 2> instance{};
  for (int k = 0; k < 2; ++k) {
    const Player owner = k == 0 ? Player::RED : Player::BLACK;
    for (const LayoutItem& item : rules.sorted_layout(owner)) {
      const PieceType type = item.fake == PieceType::K
                                 ? PieceType::K
                                 : world.at(owner, item.pos);
      if (type == PieceType::NONE ||
          (item.fake != PieceType::K && type == PieceType::K))
        throw std::runtime_error("recondition: invalid sampled identity");
      const int slot = instance[k][pidx(type)]++;
      if (slot >= 16)
        throw std::runtime_error("recondition: identity instance overflow");
      const PieceId id{owner, type, slot};
      map.by_start[k][item.pos.index()] = id;
      map.start_by_id[k][pidx(type)][slot] = item.pos;
    }
  }
  return map;
}

Position identity_start(const WorldIdentityMap& map, const PieceId& id) {
  if (id.type == PieceType::NONE || id.instance < 0 || id.instance >= 16)
    throw std::runtime_error("recondition: invalid piece ID");
  const Position start = map.start_by_id[idx(id.owner)][pidx(id.type)][id.instance];
  if (!start.valid()) throw std::runtime_error("recondition: unknown piece ID");
  return start;
}

Player dark_start_owner(const Rules& rules, Position at) {
  for (Player owner : {Player::RED, Player::BLACK}) {
    const PieceType fake = rules.fake_type(owner, at);
    if (fake != PieceType::NONE && fake != PieceType::K) return owner;
  }
  throw std::runtime_error("recondition: capture square is not a dark start");
}

}  // namespace

void TrueState::recondition_hidden_world(const InitialWorld& world) {
  if(ui_setup::context.active){
    const auto records=history_;init_from_world(world);
    for(const auto& expected:records){
      if(cur_!=expected.side||!rules_->legal(board_,Move(expected.from,expected.to),cur_)||
         !apply(Move(expected.from,expected.to),false))throw std::runtime_error("setup sampled replay illegal");
      const auto& got=history_.back();
      if(got.mover_dark!=expected.mover_dark||got.revealed_type!=expected.revealed_type||
         got.cap.occurred!=expected.cap.occurred||got.cap.target_dark!=expected.cap.target_dark||
         got.cap.dark_type_public!=expected.cap.dark_type_public||got.cap.revealed_type!=expected.cap.revealed_type)
        throw std::runtime_error("setup sampled replay disagrees with public evidence");
    }
    reevaluate_terminal();return;
  }
  if (!rules_ || rules_->native_abj())
    throw std::runtime_error("recondition: unsupported rule profile");
  const WorldIdentityMap old_ids = make_world_identity_map(*rules_, truth_);
  const WorldIdentityMap new_ids = make_world_identity_map(*rules_, world);

  for (const PublicRecord& rec : history_) {
    if (rec.mover_dark && world.at(rec.side, rec.from) != rec.revealed_type)
      throw std::runtime_error("recondition: sampled world violates reveal pin");
    if (rec.cap.occurred && rec.cap.target_dark) {
      const Player victim = dark_start_owner(*rules_, rec.cap.at);
      const PieceType captured = world.at(victim, rec.cap.at);
      if (captured == PieceType::NONE || captured == PieceType::K ||
          (rec.cap.dark_type_public && captured != rec.cap.revealed_type))
        throw std::runtime_error("recondition: sampled world violates capture pin");
    }
  }

  for (int sq = 0; sq < N_SQ; ++sq) {
    Piece* piece = board_.get(pos_from_index(sq));
    if (!piece) continue;
    const Position start = identity_start(old_ids, piece->id);
    const PieceType sampled_type =
        rules_->fake_type(piece->owner, start) == PieceType::K
            ? PieceType::K
            : world.at(piece->owner, start);
    if (sampled_type == PieceType::NONE ||
        (piece->revealed && sampled_type != piece->type))
      throw std::runtime_error("recondition: sampled board identity mismatch");
    piece->type = sampled_type;
    piece->id = new_ids.by_start[idx(piece->owner)][start.index()];
  }

  auto remap_context_id = [&](PieceId& id) {
    const Position start = identity_start(old_ids, id);
    const PieceId replacement = new_ids.by_start[idx(id.owner)][start.index()];
    if (replacement.type != id.type)
      throw std::runtime_error("recondition: sampled rule identity mismatch");
    id = replacement;
  };
  for (auto& side_moves : ctx_.check_moves)
    for (auto& move_ids : side_moves)
      for (PieceId& id : move_ids) remap_context_id(id);
  for (int k = 0; k < 2; ++k) {
    if (ctx_.chase_active[k]) {
      remap_context_id(ctx_.chase_chaser[k]);
      remap_context_id(ctx_.chase_target[k]);
    }
  }

  for (auto& captures : private_captures_) captures.clear();
  truth_dark_captures_.clear();
  for (const PublicRecord& rec : history_) {
    if (!rec.cap.occurred || !rec.cap.target_dark) continue;
    const Player victim = dark_start_owner(*rules_, rec.cap.at);
    const PrivateCapture capture{rec.ply, rec.cap.at,
                                 world.at(victim, rec.cap.at), victim};
    truth_dark_captures_.push_back(capture);
    if (policy() == CapturePolicy::CAPTURER_ONLY)
      private_captures_[idx(rec.side)].push_back(capture);
  }
  truth_ = world;
  game_seed_ = world.seed;
}

uint64_t TrueState::compute_public_hash() const {
  uint64_t h = 0x9E3779B97F4A7C15ULL;
  for (int s = 0; s < N_SQ; ++s) {
    int code = 0;
    Position q = pos_from_index(s);
    if (const Piece* pc = board_.get(q)) {
      if (!pc->revealed) code = 1 + idx(pc->owner);
      else code = 3 + idx(pc->owner) * PT_COUNT + pidx(pc->type);
    }
    h = hash_combine(h, static_cast<uint64_t>(code));
  }
  h = hash_combine(h, static_cast<uint64_t>(idx(cur_)));
  return h;
}

int TrueState::repetition_count(uint64_t h) const {
  auto it = rep_count_.find(h);
  return it == rep_count_.end() ? 0 : it->second;
}

// This runs only when the current position reaches its configured occurrence threshold.
// Captures and reveals strictly reduce a public piece count, so neither can
// lie between equal boards. Quiet moves can therefore be unwound exactly
// from the end of the cycle without storing every historical board.
GameResult TrueState::mistboard_repetition_result() const {
  size_t span = 0;
  int matches = 1;
  for (size_t offset = 1; offset < reversible_positions_.size(); ++offset) {
    if (reversible_positions_[reversible_positions_.size() - 1 - offset] == public_hash_ &&
        ++matches == spec().repetition_threshold) {
      span = offset;
      break;
    }
  }
  if (!span || span > history_.size())
    throw std::logic_error("Missing Mistboard repetition history");

  const size_t start = history_.size() - span;
  bool every_check[2] = {true, true};
  bool any_check = false;
  Board board = board_;
  for (size_t i = history_.size(); i > start; --i) {
    const PublicRecord& rec = history_[i - 1];
    const bool check = rules_->in_check(board, other(rec.side));
    every_check[idx(rec.side)] &= check;
    any_check |= check;
    board.move(rec.to, rec.from);
  }
  auto unilateral_loss = [](bool red, bool black) {
    if (red == black) return GameResult::DRAW;
    return red ? GameResult::BLACK_WIN : GameResult::RED_WIN;
  };
  if (any_check) return unilateral_loss(every_check[0], every_check[1]);

  // Label a victim by its square at the beginning of this cycle. Two
  // identical pieces may exchange places, and the sampled true IDs of a
  // face-down piece may differ in another information-set particle.
  std::array<size_t, N_SQ> origin;
  for (size_t sq = 0; sq < origin.size(); ++sq) origin[sq] = sq;
  std::array<std::bitset<N_SQ>, 2> always_chased;
  for (auto& targets : always_chased) targets.set();
  for (size_t i = start; i < history_.size(); ++i) {
    const PublicRecord& rec = history_[i];
    const Move move(rec.from, rec.to);
    Board before = board;
    board.move(rec.from, rec.to);
    origin[rec.to.index()] = origin[rec.from.index()];
    auto& remaining = always_chased[idx(rec.side)];
    if (remaining.none()) continue;
    std::bitset<N_SQ> chased;
    for (const Position square : rules_->mistboard_chase_targets(before, board, move, rec.side))
      chased.set(origin[square.index()]);
    remaining &= chased;
    if (always_chased[0].none() && always_chased[1].none()) break;
  }
  return unilateral_loss(always_chased[0].any(), always_chased[1].any());
}

bool TrueState::apply_checked(const Move& m) {
  if(result_ != GameResult::ONGOING || !m.from.valid() || !m.to.valid())return false;
  MoveGenerator gen(*rules_);
  for(const auto& legal:gen.generate_legal(board_,cur_,&ctx_))
    if(legal==m)return apply(m);
  return false;
}

bool TrueState::apply(const Move& m, bool evaluate_terminal) {
  if (result_ != GameResult::ONGOING) return false;
  Piece* mover = board_.get(m.from);
  if (!mover || mover->owner != cur_) return false;
  if (m.to.valid() && board_.get(m.to) && board_.get(m.to)->owner == cur_)
    return false;

  Player mover_side = cur_;
  bool mover_dark = !mover->revealed;
  PieceType reveal_type = mover_dark ? mover->type : PieceType::NONE;
  PieceId mover_id = mover->id;
  const bool mistboard = spec().is_mistboard();
  bool was_in_check = !mistboard && rules_->in_check(board_, mover_side);

  PublicRecord rec;
  rec.ply = ply_;
  rec.side = cur_;
  rec.from = m.from;
  rec.to = m.to;
  rec.mover_dark = mover_dark;
  rec.revealed_type = reveal_type;
  rec.uci = m.uci();

  bool captured = false;
  bool king_captured = false;
  if (const Piece* tgt = board_.get(m.to)) {
    captured = true;
    rec.cap.occurred = true;
    rec.cap.at = m.to;
    if (tgt->revealed) {
      rec.cap.target_dark = false;
      rec.cap.revealed_type = tgt->type;
      captured_revealed_[idx(tgt->owner)][pidx(tgt->type)]++;
      if (tgt->type == PieceType::K) king_captured = true;
    } else {
      rec.cap.target_dark = true;
      PrivateCapture pc{ply_, m.to, tgt->type, tgt->owner};
      truth_dark_captures_.push_back(pc);
      switch (policy()) {
        case CapturePolicy::CAPTURER_ONLY:
          private_captures_[idx(cur_)].push_back(pc);
          rec.cap.dark_type_public = false;
          break;
        case CapturePolicy::HIDDEN_FROM_ALL:
          rec.cap.dark_type_public = false;
          break;
        case CapturePolicy::PUBLIC:
          rec.cap.dark_type_public = true;
          rec.cap.revealed_type = tgt->type;
          break;
      }
    }
    board_.remove(m.to);
  }

  board_.move(m.from, m.to);
  if (mover_dark) board_.set_revealed(m.to, true);
  history_.push_back(rec);

  ply_++;

  if (king_captured) {
    cur_ = other(cur_);  // All successor states use the next player's perspective.
    result_ = mover_side == Player::RED ? GameResult::RED_WIN
                                        : GameResult::BLACK_WIN;
    public_hash_ = compute_public_hash();
    return true;
  }

  if(rules_->native_abj()){
    if(!ctx_.native_abj)throw std::runtime_error("missing ABJ branch state");
    auto token=m.uci();token[1]=char('0'+9-m.from.row);token[3]=char('0'+9-m.to.row);
    if(mover_dark){char c=piece_id(reveal_type);token+=mover_side==Player::RED?c:char(std::tolower((unsigned char)c));}
    // Captured hidden identities are intentionally NOT given to this public rule state.
    ctx_.native_abj=ctx_.native_abj->fork(token);
    no_progress_=ctx_.native_abj->counter();cur_=other(cur_);public_hash_=compute_public_hash();
    rep_count_[public_hash_]++;
    if(evaluate_terminal)reevaluate_terminal();else check_draws();
    return true;
  }
  if (mistboard) {
    no_progress_ = captured ? 0 : no_progress_ + 1;
    cur_ = other(cur_);
    public_hash_ = compute_public_hash();
    if (captured || mover_dark) {
      rep_count_.clear();
      reversible_positions_.clear();
    }
    reversible_positions_.push_back(public_hash_);
    const int repetitions = ++rep_count_[public_hash_];
    // A repetition ruling can award a win. Resolve legal-move existence
    // first, even in deferred mode, so mate/stalemate always has priority.
    if (evaluate_terminal || repetitions >= spec().repetition_threshold) reevaluate_terminal();
    else check_draws();
    return true;
  }
  int k = idx(mover_side);
  bool zeroing = captured || mover_dark;  // 吃子或暗子首步翻开：清空进度与连续性

  // 相互长将/长捉在【提交前】投影判定（单方禁着已在 legal() 过滤，不会走到这里）。
  bool mutual_check = false, mutual_chase = false;
  if(!zeroing)rules_->perpetual_forbidden(board_, mover_side, mover_id, ctx_,
                              mutual_check, mutual_chase);

  if (zeroing) {
    ctx_.reset_zeroing();
    no_progress_ = 0;
    check_plies_counted_ = 0;
  } else {
    // 长将连续性
    std::vector<PieceId> cps = rules_->checking_pieces(board_, mover_side);
    if (!cps.empty()) {
      if (ctx_.check_streak[k] == 0) ctx_.check_moves[k].clear();
      ctx_.check_moves[k].push_back(cps);
      ctx_.check_streak[k]++;
    } else {
      ctx_.clear_check(k);
    }
    // 长捉连续性
    PieceId ch, tg;
    if (rules_->detect_chase(board_, mover_side, mover_id, ch, tg)) {
      if (!(ctx_.chase_active[k] && ctx_.chase_chaser[k] == ch &&
            ctx_.chase_target[k] == tg)) {
        ctx_.chase_streak[k] = 0;
        ctx_.chase_chaser[k] = ch;
        ctx_.chase_target[k] = tg;
      }
      ctx_.chase_streak[k]++;
      ctx_.chase_active[k] = true;
    } else {
      ctx_.clear_chase(k);
    }
    // 自然限招计数（天天）：将军着最多计入 40 plies；应将着不计数；闲着 +1。
    bool gives_check = !cps.empty();
    if (gives_check) {
      if (check_plies_counted_ < spec().natural_check_plies_cap) {
        no_progress_++;
        check_plies_counted_++;
      }
    } else if (was_in_check) {
      // 应将（且未反将）：不计数、不清空
    } else {
      no_progress_++;
    }
  }

  cur_ = other(cur_);
  public_hash_ = compute_public_hash();
  // Non-check/non-chase repetition only; pressure breaks the quiet suffix.
  const bool pressure=ctx_.check_streak[k]>0 || ctx_.chase_active[k];
  if(zeroing || pressure)rep_count_.clear();
  rep_count_[public_hash_]++;

  bool mutual = mutual_check || mutual_chase;

  if (evaluate_terminal) {
    MoveGenerator gen(*rules_);
    std::vector<Move> legal = gen.generate_legal(board_, cur_, &ctx_);
    if (legal.empty()) {
      // 将死或困毙（含因长将/长捉禁着而无棋可变）：轮到方负 → 行棋方胜
      finalize_terminal_from_legal(false);
      return true;
    }
    if (mutual) {
      result_ = GameResult::DRAW;  // 双方相互长将/长捉
      return true;
    }
    check_draws();
  } else {
    if (mutual) {
      result_ = GameResult::DRAW;
      return true;
    }
    check_draws();  // 轻量重放：只判和棋，将死/困毙留给 reevaluate_terminal
  }
  return true;
}

static int non_king_piece_count(const Board& b) {
  int n = 0;
  for (const Piece* pc : b.pieces())
    if (pc->present && pc->type != PieceType::K) ++n;
  return n;
}

bool TrueState::check_draws() {
  if(rules_->native_abj()){
    if(!ctx_.native_abj)throw std::runtime_error("missing ABJ natural counter");
    if(ctx_.native_abj->counter()>=80){result_=GameResult::DRAW;return true;}
    return false; // Cycles are search utilities, never physical terminal proof.
  }
  if (spec().is_mistboard()) {
    if (repetition_count(public_hash_) >= spec().repetition_threshold) {
      result_ = mistboard_repetition_result();
      return true;
    }
    if (no_progress_ >= spec().natural_plies) {
      result_ = GameResult::DRAW;
      return true;
    }
    return false;
  }
  if (spec().repetition_enabled &&
      rep_count_[public_hash_] >= spec().repetition_threshold) {
    result_ = GameResult::DRAW;
    return true;
  }
  if (spec().insufficient_material_enabled && spec().bare_kings_draw &&
      non_king_piece_count(board_) == 0) {
    result_ = GameResult::DRAW;
    return true;
  }
  if (spec().natural_enabled && no_progress_ >= spec().natural_plies) {
    result_ = GameResult::DRAW;
    return true;
  }
  if (spec().move_limit_enabled && ply_ >= spec().move_limit_plies) {
    result_ = GameResult::DRAW;
    return true;
  }
  return false;
}

bool TrueState::apply_lite(const Move& m) {
  if (spec().is_mistboard()) return apply(m);
  if(rules_->native_abj())throw std::runtime_error("ABJ history forbids apply_lite");
  if (result_ != GameResult::ONGOING) return false;
  Piece* mover = board_.get(m.from);
  if (!mover || mover->owner != cur_) return false;
  if (m.to.valid() && board_.get(m.to) && board_.get(m.to)->owner == cur_)
    return false;
  const Player mover_side = cur_;
  const bool mover_dark = !mover->revealed;
  bool king_captured = false;
  if (const Piece* tgt = board_.get(m.to)) {
    if (tgt->revealed && tgt->type == PieceType::K) king_captured = true;
    board_.remove(m.to);
  }
  board_.move(m.from, m.to);
  if (mover_dark) board_.set_revealed(m.to, true);
  ++ply_;
  cur_ = other(cur_);
  if (king_captured) {
    result_ = mover_side == Player::RED ? GameResult::RED_WIN
                                        : GameResult::BLACK_WIN;
  }
  return true;
}

void TrueState::reevaluate_terminal() {
  if (result_ == GameResult::RED_WIN || result_ == GameResult::BLACK_WIN) return;
  // Terminal detection needs existence, not a complete legal move list. Keep
  // the same pseudo-move order and full history-aware legality predicate.
  for (int row = 0; row < ROWS; ++row) {
    for (int col = 0; col < COLS; ++col) {
      const Position from(row, col);
      const Piece* piece = board_.get(from);
      if (!piece || piece->owner != cur_) continue;
      for (Position to : rules_->piece_pseudo(board_, from)) {
        if (rules_->legal(board_, Move(from, to), cur_, &ctx_)) {
          finalize_terminal_from_legal(true);
          return;
        }
      }
    }
  }
  // No legal move: preserve mate/stalemate priority over a deferred draw.
  finalize_terminal_from_legal(false);
}

void TrueState::finalize_terminal_from_legal(bool has_legal_moves) {
  if (result_ == GameResult::RED_WIN || result_ == GameResult::BLACK_WIN) return;
  if (!has_legal_moves) {
    Player mover = other(cur_);
    result_ = mover == Player::RED ? GameResult::RED_WIN : GameResult::BLACK_WIN;
    return;
  }
  // Preserve mutual-perpetual draws already determined during apply().
  if (result_ == GameResult::ONGOING) check_draws();
}

uint64_t random_play(const Rules& rules, TrueState& s, Rng& rng, int max_ply) {
  MoveGenerator gen(rules);
  while (s.result() == GameResult::ONGOING && s.ply() < max_ply) {
    std::vector<Move> legal =
        gen.generate_legal(s.board(), s.side_to_move(), &s.rule_context());
    if (legal.empty()) break;  // apply 会判定终局；防御
    const Move& m = legal[rng.below(legal.size())];
    if (!s.apply(m)) break;
  }
  return s.game_seed();
}

}  // namespace jieqi
