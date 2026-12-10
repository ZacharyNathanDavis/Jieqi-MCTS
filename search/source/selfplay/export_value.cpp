// SPDX-License-Identifier: MIT
// Step 10：ValueNet 训练数据导出器（C++ 侧，复用已验证引擎）。
//   export_value [rulespec.yaml] --games N --seed S --out FILE
//                [--stride K] [--cap C] [--policy heuristic|random] [--epsilon E]
//
// 每个采样节点导出一个【具体世界 ConcreteWorld】（翻开/未翻棋子都用真身类型编码，
// 因为 ValueNet 评估的是采样后的具体棋盘）+ 最终胜负标签（该节点行棋方视角）。
//   obs uint8[15*90]（视角规范化：总是“行棋方视角”，自己棋子在下方）：
//     0..6   己方真身 one-hot（暗子也用真身，仅具体世界评估用）
//     7..13  对方真身 one-hot
//     14     暗子掩码（!revealed，不分敌我）
//   label float32：+1 该行棋方最终获胜 / -1 落败 / 0 和棋
// 二进制：magic "JQVN" + version/channels/H/W/n_records，其后定长记录。
#include "../core/game.h"
#include "../core/movegen.h"
#include "../core/rules.h"
#include "../core/rulespec.h"
#include "policy.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace jieqi;

static constexpr int CH = 15, H = 10, W = 9, SQ = H * W;
static constexpr int META = 16;          // seed8 gid4 ply2 side1 pad1
static constexpr int REC = META + 4 + CH * SQ;

struct Node {
  uint16_t ply;
  uint8_t side;
  std::vector<uint8_t> obs;
};

// 视角规范化：通道按“己方/对方”相对编码，黑方行棋时上下翻转使己方始终在下方。
static void encode_concrete(const TrueState& s, std::vector<uint8_t>& obs) {
  Player us = s.side_to_move();
  obs.assign(CH * SQ, 0);
  for (const Piece* pc : s.board().pieces()) {
    int row = us == Player::RED ? pc->pos.row : (H - 1 - pc->pos.row);
    int sq = row * W + pc->pos.col;
    int owner_rel = pc->owner == us ? 0 : 1;
    obs[(owner_rel * PT_COUNT + pidx(pc->type)) * SQ + sq] = 1;
    if (!pc->revealed) obs[14 * SQ + sq] = 1;
  }
}

int main(int argc, char** argv) {
  std::string spec_path = "rulespec.yaml", out_path = "value_data.bin";
  std::string policy_name = "heuristic";
  int games = 10000, stride = 4, cap = 30;
  double epsilon = 0.15, temperature = 1.0;
  uint64_t base_seed = 0x12345678;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&](const char* d) { return i + 1 < argc ? argv[++i] : d; };
    if (a == "--games") games = std::atoi(nx("10000"));
    else if (a == "--seed") base_seed = std::strtoull(nx("1"), nullptr, 0);
    else if (a == "--out") out_path = nx("value_data.bin");
    else if (a == "--stride") stride = std::atoi(nx("4"));
    else if (a == "--cap") cap = std::atoi(nx("30"));
    else if (a == "--policy") policy_name = nx("heuristic");
    else if (a == "--epsilon") epsilon = std::atof(nx("0.15"));
    else if (a == "--temperature") temperature = std::atof(nx("1.0"));
    else if (a.rfind("--", 0) != 0) spec_path = a;
  }
  bool heuristic = (policy_name == "heuristic");
  HeuristicConfig hcfg; hcfg.epsilon = epsilon; hcfg.temperature = temperature;

  Rules rules(load_rulespec_file(spec_path));
  MoveGenerator gen(rules);
  FILE* f = std::fopen(out_path.c_str(), "wb");
  if (!f) { std::fprintf(stderr, "cannot open %s\n", out_path.c_str()); return 2; }
  char magic[4] = {'J', 'Q', 'V', 'N'};
  uint32_t version = 1, ch = CH, hh = H, ww = W;
  uint64_t nrec = 0;
  std::fwrite(magic, 1, 4, f);
  for (uint32_t v : {version, ch, hh, ww}) std::fwrite(&v, 4, 1, f);
  std::fwrite(&nrec, 8, 1, f);

  long wins[3] = {0, 0, 0};
  for (int g = 0; g < games; ++g) {
    uint64_t seed = base_seed + (uint64_t)g * 0x9E3779B1u;
    TrueState s(rules);
    s.init_random(seed);
    Rng rng(splitmix64_const(seed ^ 0x5EED));
    std::vector<Node> nodes;
    int emitted = 0, guard = 0;
    while (s.result() == GameResult::ONGOING && guard++ < 600) {
      if (emitted < cap && (s.ply() == 0 || s.ply() % stride == 0)) {
        Node nd;
        nd.ply = (uint16_t)s.ply();
        nd.side = (uint8_t)idx(s.side_to_move());
        encode_concrete(s, nd.obs);
        nodes.push_back(std::move(nd));
        ++emitted;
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
    GameResult res = s.result();
    int winner = res == GameResult::RED_WIN ? 0
               : res == GameResult::BLACK_WIN ? 1 : 2;
    wins[winner]++;
    for (const Node& nd : nodes) {
      float label = 0.0f;
      if (winner < 2) label = (nd.side == winner) ? 1.0f : -1.0f;
      uint16_t ply = nd.ply; uint8_t side = nd.side, pad = 0;
      uint32_t gid = (uint32_t)g;
      std::fwrite(&seed, 8, 1, f);
      std::fwrite(&gid, 4, 1, f);
      std::fwrite(&ply, 2, 1, f);
      std::fwrite(&side, 1, 1, f);
      std::fwrite(&pad, 1, 1, f);
      std::fwrite(&label, 4, 1, f);
      std::fwrite(nd.obs.data(), 1, nd.obs.size(), f);
      ++nrec;
    }
    if (g % 1000 == 0)
      std::fprintf(stderr, "game %d/%d records=%llu\n", g, games,
                   (unsigned long long)nrec);
  }
  std::fseek(f, 20, SEEK_SET);
  std::fwrite(&nrec, 8, 1, f);
  std::fclose(f);
  std::printf("games=%d records=%llu RED=%d BLACK=%d DRAW=%d out=%s recsize=%d\n",
              games, (unsigned long long)nrec, wins[0], wins[1], wins[2],
              out_path.c_str(), REC);
  return 0;
}
