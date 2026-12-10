// SPDX-License-Identifier: MIT
// Step 9：BeliefNet 训练数据导出器（C++ 侧，复用已验证引擎，避免环境分叉）。
//   export_belief [rulespec.yaml] --games N --seed S --out FILE [--stride K] [--cap C]
//
// 每 stride plies 采一个节点，对红/黑两个视角各导出一条：
//   obs   uint8[31*90] （严格 Masked，绝不含对手暗子真身）
//   label uint8[90]    （对手暗格=真身类型 0..6，其余=255；仅训练 loss 使用）
// 二进制格式：magic "JQBN" + version/channels/H/W/n_records，其后定长记录。
#include "../core/game.h"
#include "../core/movegen.h"
#include "../core/rules.h"
#include "../core/rulespec.h"
#include "policy.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <array>
#include <string>
#include <vector>

using namespace jieqi;

static constexpr int CH = 31, H = 10, W = 9, SQ = H * W;

struct Rec {
  uint8_t viewer;
  uint32_t game_id;
  uint16_t ply;
  uint64_t seed;
  uint8_t obs[CH * SQ];
  uint8_t label[SQ];
};

// 计算 viewer 视角可知的【对手】暗子剩余多集（仅计数，不含位置真身）。
static std::array<int, PT_COUNT> opponent_hidden_pool(const TrueState& s,
                                                      Player viewer) {
  const RuleSpec& sp = s.spec();
  Player opp = other(viewer);
  std::array<int, PT_COUNT> rem{};
  for (int t = 0; t < PT_COUNT; ++t) rem[t] = sp.dark_pool[t];
  for (const Piece* pc : s.board().pieces()) {
    if (pc->owner != opp || !pc->revealed) continue;
    if (pc->type == PieceType::K) continue;  // 将开局明置，不在暗子池
    rem[pidx(pc->type)]--;
  }
  for (int t = 0; t < PT_COUNT; ++t)
    rem[t] -= s.captured_revealed()[idx(opp)][t];
  for (const PrivateCapture& pc : s.private_captures(viewer))
    if (pc.owner == opp) rem[pidx(pc.type)]--;
  return rem;
}

static int opponent_dark_count(const TrueState& s, Player viewer) {
  Player opp = other(viewer);
  int n = 0;
  for (const Piece* pc : s.board().pieces())
    if (pc->owner == opp && !pc->revealed) ++n;
  return n;
}

static bool build_rec(const TrueState& s, Player viewer, uint32_t gid, Rec& r) {
  std::memset(&r, 0, sizeof(r));
  for (int i = 0; i < SQ; ++i) r.label[i] = 255;
  r.viewer = static_cast<uint8_t>(idx(viewer));
  r.game_id = gid;
  r.ply = static_cast<uint16_t>(s.ply());
  r.seed = s.game_seed();

  for (const Piece* pc : s.board().pieces()) {
    int sq = pc->pos.index();
    if (pc->revealed)
      r.obs[idx(pc->owner) * PT_COUNT * SQ + pidx(pc->type) * SQ + sq] = 1;
    else
      r.obs[14 * SQ + sq] = 1;  // 暗子位置掩码（不区分真身）
  }
  // 15..21：对手暗子池先验（剩余计数，训练侧按总数归一化）
  std::array<int, PT_COUNT> rem = opponent_hidden_pool(s, viewer);
  for (int t = 0; t < PT_COUNT; ++t)
    for (int sq = 0; sq < SQ; ++sq) r.obs[(15 + t) * SQ + sq] = (uint8_t)rem[t];
  // 22：轮到 viewer 则 1
  if (s.side_to_move() == viewer)
    for (int sq = 0; sq < SQ; ++sq) r.obs[22 * SQ + sq] = 1;
  // 23..30：最近 4 手公开着法端点（最近优先）
  const auto& hist = s.history();
  for (int j = 0; j < 4; ++j) {
    int hi = (int)hist.size() - 1 - j;
    if (hi < 0) break;
    const PublicRecord& q = hist[hi];
    r.obs[(23 + 2 * j) * SQ + q.from.index()] = 1;
    r.obs[(24 + 2 * j) * SQ + q.to.index()] = 1;
  }
  // 标签：对手暗格真身（Truth，仅训练用）
  Player opp = other(viewer);
  int nl = 0;
  for (const Piece* pc : s.board().pieces())
    if (pc->owner == opp && !pc->revealed) {
      r.label[pc->pos.index()] = (uint8_t)pidx(pc->type);
      ++nl;
    }
  // 一致性自检：剩余池计数之和必须等于对手在盘暗子数
  int sum = 0;
  for (int t = 0; t < PT_COUNT; ++t) sum += rem[t];
  return nl > 0 && sum == nl;
}

int main(int argc, char** argv) {
  std::string spec_path = "rulespec.yaml", out_path = "belief_data.bin";
  std::string policy_name = "random";
  int games = 10000, stride = 4, cap = 40;
  double epsilon = 0.15, temperature = 1.0;
  uint64_t base_seed = 0x12345678;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&](const char* d) { return i + 1 < argc ? argv[++i] : d; };
    if (a == "--games") games = std::atoi(nx("10000"));
    else if (a == "--seed") base_seed = std::strtoull(nx("1"), nullptr, 0);
    else if (a == "--out") out_path = nx("belief_data.bin");
    else if (a == "--stride") stride = std::atoi(nx("4"));
    else if (a == "--cap") cap = std::atoi(nx("40"));
    else if (a == "--policy") policy_name = nx("random");
    else if (a == "--epsilon") epsilon = std::atof(nx("0.15"));
    else if (a == "--temperature") temperature = std::atof(nx("1.0"));
    else if (a.rfind("--", 0) != 0) spec_path = a;
  }
  bool heuristic = (policy_name == "heuristic");
  HeuristicConfig hcfg;
  hcfg.epsilon = epsilon;
  hcfg.temperature = temperature;

  Rules rules(load_rulespec_file(spec_path));
  MoveGenerator gen(rules);
  FILE* f = std::fopen(out_path.c_str(), "wb");
  if (!f) { std::fprintf(stderr, "cannot open %s\n", out_path.c_str()); return 2; }
  char magic[4] = {'J', 'Q', 'B', 'N'};
  uint32_t version = 1, ch = CH, hh = H, ww = W;
  uint64_t nrec = 0;
  std::fwrite(magic, 1, 4, f);
  std::fwrite(&version, 4, 1, f);
  std::fwrite(&ch, 4, 1, f);
  std::fwrite(&hh, 4, 1, f);
  std::fwrite(&ww, 4, 1, f);
  std::fwrite(&nrec, 8, 1, f);  // 占位，结束时回填

  long nodes = 0, skipped = 0;
  for (int g = 0; g < games; ++g) {
    uint64_t seed = base_seed + (uint64_t)g * 0x9E3779B1u;
    TrueState s(rules);
    s.init_random(seed);
    Rng rng(splitmix64_const(seed ^ 0x5EED));
    int emitted = 0, guard = 0;
    auto maybe_emit = [&](bool force_now) {
      if (!force_now) return;
      if (emitted >= cap) return;
      for (Player v : {Player::RED, Player::BLACK}) {
        if (opponent_dark_count(s, v) <= 0) { ++skipped; continue; }
        Rec r;
        if (build_rec(s, v, (uint32_t)g, r)) {
          std::fwrite(&r.seed, 8, 1, f);
          std::fwrite(&r.game_id, 4, 1, f);
          std::fwrite(&r.ply, 2, 1, f);
          std::fwrite(&r.viewer, 1, 1, f);  // 记录头共 15 字节
          std::fwrite(r.obs, sizeof(r.obs), 1, f);
          std::fwrite(r.label, sizeof(r.label), 1, f);
          ++nrec;
        } else {
          ++skipped;
        }
      }
      ++emitted;
    };
    while (s.result() == GameResult::ONGOING && guard++ < 600) {
      if (s.ply() > 0 && s.ply() % stride == 0) {
        maybe_emit(true);
        ++nodes;
      }
      Move m;
      if (heuristic) {
        m = choose_heuristic(rules, s, rng, hcfg);
        if (m.from == m.to && !s.board().get(m.from)) break;
      } else {
        auto legal = gen.generate_legal(s.board(), s.side_to_move(),
                                        &s.rule_context());
        if (legal.empty()) break;
        m = legal[rng.below(legal.size())];
      }
      if (!s.apply(m)) { std::fprintf(stderr, "bad apply seed=%llu\n",
                                      (unsigned long long)seed); return 1; }
    }
    if (g % 1000 == 0)
      std::fprintf(stderr, "game %d/%d records=%llu\n", g, games,
                   (unsigned long long)nrec);
  }
  std::fseek(f, 20, SEEK_SET);
  std::fwrite(&nrec, 8, 1, f);
  std::fclose(f);
  std::printf("games=%d records=%llu nodes=%ld skipped=%ld out=%s recsize=%d\n",
              games, (unsigned long long)nrec, nodes, skipped,
              out_path.c_str(), 15 + CH * SQ + SQ);
  return 0;
}
