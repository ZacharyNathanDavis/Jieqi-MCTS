// SPDX-License-Identifier: MIT
// Step 3：随机棋局生成 / 自检 CLI
//   generate.exe [rulespec.yaml] [--games N] [--seed S] [--maxply M] [--show 1]
#include "../core/game.h"
#include "../core/movegen.h"
#include "../core/rules.h"
#include "../core/rulespec.h"
#include "policy.h"
#include <cstdio>
#include <map>
#include <string>

using namespace jieqi;

int main(int argc, char** argv) {
  std::string spec = "rulespec.yaml";
  int games = 1000;
  uint64_t base_seed = 0x12345678;
  int maxply = 600;
  bool show = false;
  std::string policy_name = "random";
  double epsilon = 0.15;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&](const char* d) { return i + 1 < argc ? argv[++i] : d; };
    if (a == "--games") games = std::atoi(next("1000"));
    else if (a == "--seed") base_seed = std::strtoull(next("1"), nullptr, 0);
    else if (a == "--maxply") maxply = std::atoi(next("600"));
    else if (a == "--show") show = std::atoi(next("1")) != 0;
    else if (a == "--policy") policy_name = next("random");
    else if (a == "--epsilon") epsilon = std::atof(next("0.15"));
    else if (a.rfind("--", 0) != 0) spec = a;
  }
  bool heuristic = policy_name == "heuristic";
  HeuristicConfig hcfg;
  hcfg.epsilon = epsilon;

  Rules rules(load_rulespec_file(spec));
  MoveGenerator gen(rules);
  std::map<int, int> result_count;
  long total_ply = 0, total_cap = 0, total_darkcap = 0;
  int illegal_decided = 0;

  for (int g = 0; g < games; ++g) {
    uint64_t seed = base_seed + (uint64_t)g * 0x9E3779B1u;
    TrueState s(rules);
    s.init_random(seed);
    Rng rng(splitmix64_const(seed ^ 0x5EED));
    int guard = 0;
    while (s.result() == GameResult::ONGOING && guard++ < maxply) {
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
      if (!s.apply(m)) { fprintf(stderr, "illegal apply seed=%llu\n",
                                 (unsigned long long)seed); return 1; }
    }
    if (s.result() == GameResult::ONGOING) {
      fprintf(stderr, "game %d did not terminate by ply %d (seed=%llu)\n", g,
              maxply, (unsigned long long)seed);
      illegal_decided++;
    }
    result_count[static_cast<int>(s.result())]++;
    total_ply += s.ply();
    total_darkcap += (int)s.truth_dark_captures().size();
    for (const auto& rec : s.history()) if (rec.cap.occurred) total_cap++;

    if (show && g == 0) {
      std::printf("seed=0x%llx result=%d ply=%d darkcaps=%zu\n",
                  (unsigned long long)seed, (int)s.result(), s.ply(),
                  s.truth_dark_captures().size());
      for (size_t i = 0; i < s.history().size(); ++i) {
        const auto& r = s.history()[i];
        std::printf("%2zu %s %s%s%s\n", i + 1,
                    r.side == Player::RED ? "R" : "B", r.uci.c_str(),
                    r.mover_dark ? " [reveal]" : "",
                    r.cap.occurred ? (r.cap.target_dark ? " [cap dark]"
                                                        : " [cap]")
                                   : "");
      }
    }
  }

  std::printf("\n== random games=%d base_seed=0x%llx ==\n", games,
              (unsigned long long)base_seed);
  std::printf("RED_WIN=%d BLACK_WIN=%d DRAW=%d UNDECIDED=%d\n",
              result_count[(int)GameResult::RED_WIN],
              result_count[(int)GameResult::BLACK_WIN],
              result_count[(int)GameResult::DRAW], illegal_decided);
  std::printf("avg_ply=%.1f avg_capture=%.2f avg_darkcapture=%.2f\n",
              games ? total_ply / (double)games : 0.0,
              games ? total_cap / (double)games : 0.0,
              games ? total_darkcap / (double)games : 0.0);
  return illegal_decided == 0 ? 0 : 1;
}
