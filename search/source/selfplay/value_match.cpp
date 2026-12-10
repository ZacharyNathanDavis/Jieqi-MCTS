// SPDX-License-Identifier: MIT
// Step 10 棋力验证：价值贪心玩家（外部 NN，经 stdin/stdout 二进制桥推理）vs 随机玩家。
//   value_match rulespec.yaml --games N --value-side red|black --seed S [--epsilon E]
//
// 协议（标准输出/输入均为二进制，已置 _O_BINARY）：
//   轮到价值玩家时，对每条合法着法克隆局面并 apply，得到后续具体世界：
//     - 已终局：直接用精确胜负（我方胜=+1/负=-1/和=0），不送推理；
//     - 进行中：写入 int32 n，随后 n 个 uint8[16*90] 具体世界棋盘；
//     从 stdin 读回 n 个 float32（行棋方视角 V∈[-1,1]），换算成我方视角取 argmax。
//   所有日志走 stderr，stdout 仅承载协议。
#include "../core/game.h"
#include "../core/movegen.h"
#include "../core/rules.h"
#include "../core/rulespec.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif
#include <string>
#include <vector>

using namespace jieqi;
static constexpr int CH = 15, H = 10, W = 9, SQ = H * W;

// 视角规范化：总是按 tmp 当前行棋方视角，己方在下方，通道 0..6 己方 / 7..13 对方。
static void encode(const TrueState& s, uint8_t* o) {
  std::memset(o, 0, CH * SQ);
  Player us = s.side_to_move();
  for (const Piece* pc : s.board().pieces()) {
    int row = us == Player::RED ? pc->pos.row : (H - 1 - pc->pos.row);
    int sq = row * W + pc->pos.col;
    int owner_rel = pc->owner == us ? 0 : 1;
    o[(owner_rel * PT_COUNT + pidx(pc->type)) * SQ + sq] = 1;
    if (!pc->revealed) o[14 * SQ + sq] = 1;
  }
}

int main(int argc, char** argv) {
#if defined(_WIN32)
  _setmode(_fileno(stdout), _O_BINARY);
  _setmode(_fileno(stdin), _O_BINARY);
#endif
  std::string spec_path = "rulespec.yaml";
  int games = 100;
  uint64_t base_seed = 0xABCD;
  Player value_side = Player::RED;
  double epsilon = 0.0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&](const char* d) { return i + 1 < argc ? argv[++i] : d; };
    if (a == "--games") games = std::atoi(nx("100"));
    else if (a == "--seed") base_seed = std::strtoull(nx("1"), nullptr, 0);
    else if (a == "--epsilon") epsilon = std::atof(nx("0"));
    else if (a == "--value-side") {
      std::string v = nx("red");
      value_side = v == "black" ? Player::BLACK : Player::RED;
    } else if (a.rfind("--", 0) != 0) spec_path = a;
  }

  Rules rules(load_rulespec_file(spec_path));
  MoveGenerator gen(rules);
  long win = 0, loss = 0, draw = 0;
  for (int g = 0; g < games; ++g) {
    uint64_t seed = base_seed + (uint64_t)g * 0x9E3779B1u;
    TrueState s(rules);
    s.init_random(seed);
    Rng rng(splitmix64_const(seed ^ 0x77));
    int guard = 0;
    while (s.result() == GameResult::ONGOING && guard++ < 600) {
      Player us = s.side_to_move();
      auto legal = gen.generate_legal(s.board(), us, &s.rule_context());
      if (legal.empty()) break;
      Move chosen = legal[rng.below(legal.size())];

      if (us == value_side && (epsilon <= 0.0 || rng.next() % 100000 >=
                                            (size_t)(epsilon * 100000))) {
        std::vector<std::vector<uint8_t>> boards;
        std::vector<double> exact(legal.size(), 0.0);
        std::vector<char> is_exact(legal.size(), 0);
        for (size_t k = 0; k < legal.size(); ++k) {
          TrueState tmp = s;
          if (!tmp.apply(legal[k])) { std::fprintf(stderr, "bad tmp apply\n"); return 1; }
          GameResult r = tmp.result();
          if (r != GameResult::ONGOING) {
            is_exact[k] = 1;
            if (r == GameResult::DRAW) exact[k] = 0.0;
            else {
              Player winner = r == GameResult::RED_WIN ? Player::RED : Player::BLACK;
              exact[k] = winner == us ? 1.0 : -1.0;
            }
          } else {
            std::vector<uint8_t> b(CH * SQ, 0);
            encode(tmp, b.data());
            boards.push_back(std::move(b));
          }
        }
        std::vector<double> score(legal.size(), 0.0);
        for (size_t k = 0; k < legal.size(); ++k)
          if (is_exact[k]) score[k] = exact[k];
        if (!boards.empty()) {
          int32_t n = (int32_t)boards.size();
          std::fwrite(&n, sizeof(n), 1, stdout);
          for (auto& b : boards) std::fwrite(b.data(), 1, b.size(), stdout);
          std::fflush(stdout);
          std::vector<float> v(n);
          size_t got = std::fread(v.data(), sizeof(float), n, stdin);
          if ((int32_t)got != n) { std::fprintf(stderr, "bridge short read\n"); return 2; }
          size_t bi = 0;
          for (size_t k = 0; k < legal.size(); ++k) {
            if (is_exact[k]) continue;
            // 模型输出按“后续局面行棋方”视角；后续行棋方是对手，故取负号
            score[k] = -(double)v[bi++];
          }
        }
        size_t best = 0;
        for (size_t k = 1; k < score.size(); ++k)
          if (score[k] > score[best]) best = k;
        chosen = legal[best];
      }

      if (!s.apply(chosen)) { std::fprintf(stderr, "bad apply\n"); return 1; }
    }
    GameResult r = s.result();
    if (r == GameResult::DRAW) ++draw;
    else {
      Player winner = r == GameResult::RED_WIN ? Player::RED : Player::BLACK;
      if (winner == value_side) ++win; else ++loss;
    }
    if ((g + 1) % 20 == 0)
      std::fprintf(stderr, "game %d/%d  W=%ld L=%ld D=%ld\n", g + 1, games,
                   win, loss, draw);
  }
  std::fprintf(stderr, "VALUE_SIDE=%s games=%d WIN=%ld LOSS=%ld DRAW=%ld "
                       "winrate=%.3f\n",
               value_side == Player::RED ? "RED" : "BLACK", games, win, loss,
               draw, (double)win / games);
  return 0;
}
