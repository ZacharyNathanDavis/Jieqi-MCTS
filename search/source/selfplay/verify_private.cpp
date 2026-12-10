// verify_private.cpp
//  单元验证：build_value_input 通道 15..21(空间化偷吃) 是否与
//  st.private_captures(viewer) 完全一致（点亮格=被吃暗子所在格、值=1）。
//  不依赖 ONNX；随机合法走子跑多局以积累偷吃事件。
#include <cstdio>
#include <random>
#include <vector>

#include "game.h"
#include "movegen.h"
#include "rules.h"
#include "rulespec.h"
#include "tensor_builder.h"
#include "types.h"

using namespace jieqi;

int main() {
  Rules rules(load_rulespec_file("rulespec.yaml"));
  MoveGenerator gen(rules);
  std::mt19937 rng(20260928u);

  long decision_points = 0;
  long caps_final = 0;
  int mismatches = 0;

  for (int gid = 0; gid < 40; ++gid) {
    TrueState st(rules);
    st.init_random(12345u + (unsigned)gid * 97u);
    while (st.result() == GameResult::ONGOING && st.ply() <= 200) {
      Player v = st.side_to_move();
      auto legal = gen.generate_legal(st.board(), v, &st.rule_context());
      if (legal.empty()) break;

      bool expect[PT_COUNT][VN_SQ] = {};
      for (const PrivateCapture& pc : st.private_captures(v)) {
        int row = v == Player::RED ? pc.start_square.row
                                   : (VN_H - 1 - pc.start_square.row);
        int sq = row * VN_W + pc.start_square.col;
        expect[pidx(pc.type)][sq] = true;
      }

      ValueInput in = build_value_input(st, v);
      for (int t = 0; t < PT_COUNT; ++t) {
        for (int s = 0; s < VN_SQ; ++s) {
          float val = in[(15 + t) * VN_SQ + s];
          bool got = (val != 0.0f);
          if (got != expect[t][s] || (got && val != 1.0f)) {
            ++mismatches;
            if (mismatches <= 10)
              std::printf(
                  "MISMATCH gid=%d ply=%d t=%d sq=%d got=%.2f expect=%d\n",
                  gid, st.ply(), t, s, val, (int)expect[t][s]);
          }
        }
      }
      ++decision_points;

      std::uniform_int_distribution<int> d(0, (int)legal.size() - 1);
      if (!st.apply(legal[d(rng)])) break;
    }
    caps_final += (long)st.private_captures(Player::RED).size() +
                  (long)st.private_captures(Player::BLACK).size();
  }

  std::printf("decision_points=%ld private_capture_events=%ld mismatches=%d\n",
              decision_points, caps_final, mismatches);
  std::printf("%s\n", mismatches == 0 ? "PASS_PRIVATE_SPATIAL" : "FAIL");
  return mismatches == 0 ? 0 : 1;
}
