// SPDX-License-Identifier: MIT
// Step 11.1/11.2 验收：ONNX C++ 推理数值对齐 + 视角规范化逐元素对齐 + batch 测速。
// 输出 build\onnx_check.bin（原始棋子 + C++张量 + C++输出），由
// nn/check_onnx_alignment.py 独立复算并比对。
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "game.h"
#include "rules.h"
#include "rulespec.h"
#include "types.h"
#include "onnx_evaluator.h"
#include "tensor_builder.h"

using namespace jieqi;

#pragma pack(push, 1)
struct Snap {
  int32_t npieces;
  uint8_t side;
};
struct PieceRaw {
  uint8_t row, col, owner, type, revealed;
};
#pragma pack(pop)

int main(int argc, char** argv) {
  std::string spec_path = argc > 1 ? argv[1] : "rulespec.yaml";
  std::string model = argc > 2 ? argv[2] : "build/value_net.onnx";
  uint64_t seed = argc > 3 ? std::strtoull(argv[3], nullptr, 0) : 0x12345678ULL;
  int threads = argc > 4 ? std::atoi(argv[4]) : 1;

  std::fprintf(stderr, "step1 loading spec...\n"); std::fflush(stderr);
  RuleSpec spec = load_rulespec_file(spec_path);
  std::fprintf(stderr, "step2 rules...\n"); std::fflush(stderr);
  Rules rules(spec);
  bool use_cuda = argc <= 5 || std::string(argv[5]) != "cpu";
  std::fprintf(stderr, "step3 construct evaluator (use_cuda=%d)...\n",
               use_cuda ? 1 : 0); std::fflush(stderr);
  OnnxEvaluator ev(model, threads, use_cuda);
  std::fprintf(stderr, "step4 evaluator done\n"); std::fflush(stderr);
  std::printf("cuda_ep=%d\n", ev.cuda_active() ? 1 : 0);

  std::fprintf(stderr, "step5 truestate...\n"); std::fflush(stderr);
  TrueState st(rules);
  st.init_random(seed);
  std::fprintf(stderr, "step6 init_random done\n"); std::fflush(stderr);
  Rng rng(seed ^ 0xABCDEF);
  MoveGenerator gen(rules);
  std::fprintf(stderr, "step7 generator done, entering loop\n"); std::fflush(stderr);

  std::vector<int> snaps = {1, 10, 25, 40, 60, 80, 100};
  std::vector<ValueInput> tensors;
  std::vector<float> cpp_vals;
  std::vector<std::vector<PieceRaw>> raws;
  std::vector<uint8_t> sides;

  size_t si = 0;
  while (st.result() == GameResult::ONGOING) {
    if (si < snaps.size() && st.ply() == snaps[si]) {
      std::fprintf(stderr, "  snap ply=%d build tensor...\n", (int)st.ply());
      std::fflush(stderr);
      ValueInput t = build_value_input(st, st.side_to_move());
      tensors.push_back(t);
      std::vector<PieceRaw> raw;
      for (const Piece* p : st.board().pieces())
        raw.push_back({(uint8_t)p->pos.row, (uint8_t)p->pos.col,
                       (uint8_t)idx(p->owner), (uint8_t)pidx(p->type),
                       (uint8_t)(p->revealed ? 1 : 0)});
      raws.push_back(raw);
      sides.push_back((uint8_t)idx(st.side_to_move()));
      std::vector<ValueInput> one{t};
      std::fprintf(stderr, "  predict...\n"); std::fflush(stderr);
      cpp_vals.push_back(ev.PredictBatch(one)[0]);
      std::fprintf(stderr, "  predict done\n"); std::fflush(stderr);
      ++si;
    }
    auto mv = gen.generate_legal(st.board(), st.side_to_move(),
                                 &st.rule_context());
    if (mv.empty()) break;
    st.apply(mv[rng.below(mv.size())]);
  }

  // ---- batch=32 测速（CPU EP）----
  std::vector<ValueInput> batch;
  for (int i = 0; i < 32; ++i) batch.push_back(tensors[i % tensors.size()]);
  constexpr int IT = 50;
  int64_t tot = 0;
  for (int it = 0; it < IT; ++it) {
    auto v = ev.PredictBatch(batch);
    (void)v;
    tot += ev.last_us();
  }
  double ms = tot / 1000.0 / IT;

  FILE* f = std::fopen("build/onnx_check.bin", "wb");
  if (!f) { std::perror("open"); return 2; }
  const char magic[4] = {'J', 'Q', 'C', 'K'};
  int32_t n = (int32_t)tensors.size();
  std::fwrite(magic, 1, 4, f);
  std::fwrite(&n, 4, 1, f);
  for (size_t i = 0; i < tensors.size(); ++i) {
    Snap hdr{(int32_t)raws[i].size(), sides[i]};
    std::fwrite(&hdr, sizeof(hdr), 1, f);
    std::fwrite(raws[i].data(), sizeof(PieceRaw), raws[i].size(), f);
    std::fwrite(tensors[i].data(), sizeof(float), VN_SIZE, f);
    std::fwrite(&cpp_vals[i], sizeof(float), 1, f);
  }
  std::fclose(f);

  std::printf("snapshots=%d  batch32 avg=%.3f ms over %d iters\n", n, ms, IT);
  for (size_t i = 0; i < tensors.size(); ++i)
    std::printf("  ply~%d side=%d cpp_value=%.6f\n", snaps[i],
                (int)sides[i], cpp_vals[i]);
  std::printf("wrote build/onnx_check.bin\n");
  return 0;
}
