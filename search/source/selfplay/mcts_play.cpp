// SPDX-License-Identifier: MIT
// Step 11.5：Belief-MCTS 自我对弈闭环 / 对战 / 数据累积。
//   mcts_play [rulespec.yaml] --model build/value_net.onnx
//             --games N --seed S
//             --red {mcts|random|heuristic|greedy} --black {...}
//             --worlds K --sims S --lambda L --temp T [--cpu]
//             [--out FILE.bin] [--append] [--stride K] [--cap C]
//   greedy = 纯 ValueNet 1-ply（oracle，读真身，仅作评测基线，非生产视角）
//   mcts   = 采样化 Belief-MCTS（所有叶子经 ConstrainedSampler，零信息泄露）
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "belief_mcts.h"
#include "game.h"
#include "movegen.h"
#include "onnx_evaluator.h"
#include "rules.h"
#include "rulespec.h"
#include "tensor_builder.h"
#include "../information/belief_state.h"
#include "types.h"
#include "policy.h"

using namespace jieqi;

static constexpr int CH = 15, H = 10, W = 9, SQ = 90;
static constexpr int META = 16;
static constexpr int REC = META + 4 + CH * SQ;  // obs 为 uint8 one-hot（与 export_value.cpp / value_dataset.py 一致）
static constexpr int HDR = 28;

enum class PlayerKind { MCTS, RANDOM, HEURISTIC, GREEDY };
static PlayerKind parse_kind(const std::string& s) {
  if (s == "mcts") return PlayerKind::MCTS;
  if (s == "random") return PlayerKind::RANDOM;
  if (s == "greedy") return PlayerKind::GREEDY;
  return PlayerKind::HEURISTIC;
}

// 公共 obs 张量（身份头输入）：明子按类型填 0..13，暗子只在通道 14 掩码；
// viewer 视角、己方在下。绝不填入暗子真身（否则身份头推理即作弊）。
static ValueInput build_public_input(const Observation& o) {
  ValueInput a;
  a.fill(0.0f);
  for (int sq = 0; sq < N_SQ; ++sq) {
    int code = o.cell[sq];
    if (code == 0) continue;
    Position q = pos_from_index(sq);
    int vr = o.viewer == Player::RED ? q.row : (VN_H - 1 - q.row);
    int vsq = vr * VN_W + q.col;
    if (code <= 2) {
      a[14 * VN_SQ + vsq] = 1.0f;
    } else {
      int v = code - 3;
      int owner = v / PT_COUNT, type = v % PT_COUNT;
      int owner_rel = owner == idx(o.viewer) ? 0 : 1;
      a[(owner_rel * PT_COUNT + type) * VN_SQ + vsq] = 1.0f;
    }
  }
  return a;
}

struct Rec {
  uint64_t seed;
  uint32_t gid;
  uint16_t ply;
  uint8_t side, pad = 0;
  float label;
  ValueInput obs;
};

// v6d RGSC：每个 MCTS 决策点记录 V_selected（根选中动作跨世界聚合均值、
// 行棋方视角）与公共 obs；终局后向后算 (V-z)^2 的累积均值 R。
struct RgPoint {
  uint16_t ply = 0;
  uint8_t side = 0, pad = 0;
  float vsel = 0.0f, z = 0.0f, r = 0.0f;
  uint8_t obs[CH * SQ];
  RgPoint() { std::memset(obs, 0, sizeof(obs)); }
};

int main(int argc, char** argv) {
  std::string spec = "rulespec.yaml", model = "build/value_net.onnx", out;
  std::string model2;
  int games = 20, seed = 0x12345678, stride = 4, cap = 30, max_ply = 0;
  std::string reds = "mcts", blacks = "mcts";
  MCTSConfig mc;
  double temp = 0.0, eps = 0.15;
  bool use_cuda = true, append = false;
  std::string id_model;
  bool red_id_bias = false, black_id_bias = false;
  int proposal_worlds = 0;
  std::string regret_out;
  std::string trace_out;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&](const char* d) { return i + 1 < argc ? argv[++i] : d; };
    if (a == "--model") model = nx(model.c_str());
    else if (a == "--model2") model2 = nx("");
    else if (a == "--games") games = std::atoi(nx("20"));
    else if (a == "--seed") seed = (int)std::strtoul(nx("0"), nullptr, 0);
    else if (a == "--red") reds = nx("mcts");
    else if (a == "--black") blacks = nx("mcts");
    else if (a == "--worlds") mc.worlds = std::atoi(nx("6"));
    else if (a == "--sims") mc.sims = std::atoi(nx("12"));
    else if (a == "--lambda") mc.lambda = std::atof(nx("0.5"));
    else if (a == "--cput") mc.c_puct = std::atof(nx("1.5"));
    else if (a == "--prior") mc.prior_beta = std::atof(nx("0"));
    else if (a == "--temp") temp = std::atof(nx("0"));
    else if (a == "--epsilon") eps = std::atof(nx("0.15"));
    else if (a == "--cpu") use_cuda = false;
    else if (a == "--out") out = nx("");
    else if (a == "--append") append = true;
    else if (a == "--stride") stride = std::atoi(nx("4"));
    else if (a == "--cap") cap = std::atoi(nx("30"));
    else if (a == "--max-ply") max_ply = std::atoi(nx("0"));
    else if (a == "--id-model") id_model = nx("");
    else if (a == "--red-id-bias") red_id_bias = true;
    else if (a == "--black-id-bias") black_id_bias = true;
    else if (a == "--proposal-worlds") proposal_worlds = std::atoi(nx("0"));
    else if (a == "--graph-chance") mc.graph_chance = true;
    else if (a == "--graph-depth") mc.graph_depth = std::atoi(nx("16"));
    else if (a == "--batch-rounds") mc.batch_rounds = std::atoi(nx("4"));
    else if (a == "--graph-recursive-q") mc.graph_recursive_q = true;
    else if (a == "--no-graph-recursive-q") mc.graph_recursive_q = false;
    else if (a == "--regret-out") regret_out = nx("");
    else if (a == "--trace-out") trace_out = nx("");
    else if (a.size() > 4 && a.substr(a.size() - 5) == ".yaml") spec = a;
  }
  mc.temperature = temp;
  mc.proposal_worlds = proposal_worlds;

  Rules rules(load_rulespec_file(spec));
  if (mc.sims <= 0 || mc.worlds <= 0 || mc.batch_rounds <= 0 || stride <= 0 || cap < 0) {
    std::fprintf(stderr, "[mcts_play] sims/worlds/batch-rounds/stride must be positive and cap nonnegative\n");
    return 2;
  }
  OnnxEvaluator ev(model, 1, use_cuda);
  std::fprintf(stderr, "[mcts_play] cuda_ep=%d worlds=%d sims=%d lambda=%.2f\n",
               ev.cuda_active() ? 1 : 0, mc.worlds, mc.sims, mc.lambda);
  BeliefSearch search(rules, ev, mc);
  // 可选：黑方使用第二个模型（冠军对砍用）；缺省时双方共用 --model
  std::unique_ptr<OnnxEvaluator> ev2;
  std::unique_ptr<BeliefSearch> search2;
  BeliefSearch* black_search = &search;
  if (!model2.empty()) {
    ev2 = std::make_unique<OnnxEvaluator>(model2, 1, use_cuda);
    search2 = std::make_unique<BeliefSearch>(rules, *ev2, mc);
    black_search = search2.get();
  }
  std::unique_ptr<IdModel> idmodel;
  if (!id_model.empty()) {
    idmodel = std::make_unique<IdModel>(id_model, use_cuda);
    std::fprintf(stderr,
                 "[mcts_play] id-model=%s red_bias=%d black_bias=%d proposal=%d\n",
                 id_model.c_str(), red_id_bias ? 1 : 0, black_id_bias ? 1 : 0,
                 proposal_worlds);
  }
  MoveGenerator gen(rules);

  FILE* f = nullptr;
  uint64_t total_rec = 0;
  if (!out.empty()) {
    if (append) {
      f = std::fopen(out.c_str(), "r+b");
      if (f) {
        char mg[4]; uint32_t v, c, hh, ww;
        if (std::fread(mg, 1, 4, f) != 4 ||
            std::memcmp(mg, "JQVN", 4) != 0 ||
            std::fread(&v, 4, 1, f) != 1 || std::fread(&c, 4, 1, f) != 1 ||
            std::fread(&hh, 4, 1, f) != 1 || std::fread(&ww, 4, 1, f) != 1 ||
            std::fread(&total_rec, 8, 1, f) != 1 || c != CH || hh != H ||
            ww != W) {
          std::fprintf(stderr, "[mcts_play] bad existing dataset header\n");
          return 2;
        }
        std::fseek(f, 0, SEEK_END);
        long expect = HDR + (long)total_rec * REC;
        if (std::ftell(f) != expect) {
          std::fprintf(stderr, "[mcts_play] dataset size mismatch\n");
          return 2;
        }
        std::fprintf(stderr, "[mcts_play] appending, existing records=%llu\n",
                     (unsigned long long)total_rec);
      }
    }
    if (!f) {
      f = std::fopen(out.c_str(), "w+b");
      if (!f) { std::perror("out"); return 2; }
      char mg[4] = {'J', 'Q', 'V', 'N'};
      uint32_t v = 1, c = CH, hh = H, ww = W;
      std::fwrite(mg, 1, 4, f);
      std::fwrite(&v, 4, 1, f); std::fwrite(&c, 4, 1, f);
      std::fwrite(&hh, 4, 1, f); std::fwrite(&ww, 4, 1, f);
      std::fwrite(&total_rec, 8, 1, f);
    }
  }

  FILE* rf = nullptr;
  uint64_t rg_total = 0;
  if (!regret_out.empty()) {
    rf = std::fopen(regret_out.c_str(), "w+b");
    if (!rf) { std::perror("regret-out"); return 2; }
    char rmg[4] = {'R', 'G', 'S', 'C'};
    uint32_t rv = 1;
    std::fwrite(rmg, 1, 4, rf);
    std::fwrite(&rv, 4, 1, rf);
    std::fwrite(&rg_total, 8, 1, rf);
  }

  FILE* tf = nullptr;
  if (!trace_out.empty()) {
    tf = std::fopen(trace_out.c_str(), "w");
    if (!tf) { std::perror("trace-out"); return 2; }
    std::fprintf(tf, "gid ply side from to vsel\n");
  }

  PlayerKind rk = parse_kind(reds), bk = parse_kind(blacks);
  int wr = 0, wb = 0, dr = 0, capped = 0;
  long long sum_ply = 0, nn_evals = 0;
  double game_ms = 0;
  HeuristicConfig hcfg;
  hcfg.epsilon = eps;

  for (int gid = 0; gid < games; ++gid) {
    uint64_t gseed = (uint64_t)seed + (uint64_t)gid * 0x9E3779B97F4A7C15ULL;
    TrueState st(rules);
    st.init_random(gseed);
    Rng rng(gseed ^ 0x55AA55AA);
    Rng hrng(gseed ^ 0x1234);
    std::vector<Rec> recs;
    std::vector<RgPoint> rgpts;
    int emitted = 0;
    auto t0 = std::chrono::steady_clock::now();

    while (st.result() == GameResult::ONGOING &&
           (!max_ply || st.ply() < max_ply)) {
      Player side = st.side_to_move();
      PlayerKind kind = side == Player::RED ? rk : bk;
      auto legal = gen.generate_legal(st.board(), side, &st.rule_context());
      if (legal.empty()) break;

      if (f && emitted < cap && (st.ply() == 0 || st.ply() % stride == 0)) {
        Rec r{};
        r.seed = gseed; r.gid = (uint32_t)gid; r.ply = (uint16_t)st.ply();
        r.side = (uint8_t)idx(side);
        r.obs = build_value_input(st, side);
        recs.push_back(r);
        ++emitted;
      }

      Move mv = legal[0];
      if (kind == PlayerKind::RANDOM) {
        mv = legal[rng.below(legal.size())];
      } else if (kind == PlayerKind::HEURISTIC) {
        mv = choose_heuristic(rules, st, hrng, hcfg);
      } else if (kind == PlayerKind::GREEDY) {
        std::vector<ValueInput> xs;
        std::vector<TrueState> kids;
        kids.reserve(legal.size());
        for (const Move& m : legal) {
          TrueState cs = st;
          cs.apply(m);
          kids.push_back(std::move(cs));
        }
        for (const TrueState& cs : kids)
          xs.push_back(build_value_input(cs, cs.side_to_move()));
        std::vector<float> v = ev.PredictBatch(xs);
        int best = 0; double bs = -1e9;
        for (size_t i = 0; i < v.size(); ++i) {
          double s = -(double)v[i];  // 换成行棋方视角
          double jitter = (rng.next() / (double)~0ULL) * 1e-6;
          if (s + jitter > bs) { bs = s + jitter; best = (int)i; }
        }
        mv = legal[best];
      } else {
        uint64_t dkey = splitmix64_const(gseed ^ (uint64_t)st.ply() *
                                        0x9E3779B97F4A7C15ULL);
        BeliefSearch& sref = side == Player::BLACK ? *black_search : search;
        IdBias ib;
        bool want = idmodel &&
                    ((side == Player::RED && red_id_bias) ||
                     (side == Player::BLACK && black_id_bias));
        if (want) {
          Observation pubobs = build_observation(st, side);
          ValueInput pin = build_public_input(pubobs);
          std::vector<float> ip = idmodel->InferId(pin);
          for (int t = 0; t < PT_COUNT; ++t)
            for (int r = 0; r < VN_H; ++r)
              for (int c = 0; c < VN_W; ++c)
                ib.grid[r * VN_W + c][t] = ip[t * VN_SQ + r * VN_W + c];
          ib.on = true;
        }
        std::vector<ActionStat> rg_dbg;
        mv = sref.choose_move(st, side, dkey, (rf || tf) ? &rg_dbg : nullptr,
                              ib.on ? &ib : nullptr);
        nn_evals += sref.last_nn_evals();
        if (rf || tf) {
          for (const ActionStat& as : rg_dbg) {
            if (as.move.from.index() == mv.from.index() &&
                as.move.to.index() == mv.to.index()) {
              if (tf)
                std::fprintf(tf, "%d %d %d %d %d %.5f\n", gid, st.ply(),
                             idx(side), mv.from.index(), mv.to.index(),
                             as.mean);
              if (rf) {
                RgPoint rp;
                rp.ply = (uint16_t)st.ply();
                rp.side = (uint8_t)idx(side);
                rp.vsel = (float)as.mean;
                Observation pob = build_observation(st, side);
                ValueInput pin = build_public_input(pob);
                for (int k = 0; k < CH * SQ; ++k)
                  rp.obs[k] = pin[k] != 0.0f ? 1 : 0;
                rgpts.push_back(rp);
              }
              break;
            }
          }
        }
      }
      if (!st.apply(mv)) break;
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    game_ms += ms;
    sum_ply += st.ply();
    GameResult res = st.result();
    // 外部 --max-ply 封顶时局面仍未终局：按和棋处理（标签 0、计入 DRAW），
    // 不得静默当作某方获胜（否则会产生大量错误标签）。
    bool is_capped = (res == GameResult::ONGOING);
    if (is_capped) {
      res = GameResult::DRAW;
      ++capped;
    }
    if (res == GameResult::RED_WIN) ++wr;
    else if (res == GameResult::BLACK_WIN) ++wb;
    else ++dr;

    if (f) {
      for (Rec& r : recs) {
        r.label = res == GameResult::DRAW
                      ? 0.0f
                      : ((idx(res == GameResult::RED_WIN ? Player::RED
                                                         : Player::BLACK) ==
                           (int)r.side)
                              ? 1.0f
                              : -1.0f);
        std::fwrite(&r.seed, 8, 1, f);
        std::fwrite(&r.gid, 4, 1, f);
        std::fwrite(&r.ply, 2, 1, f);
        std::fwrite(&r.side, 1, 1, f);
        std::fwrite(&r.pad, 1, 1, f);
        std::fwrite(&r.label, 4, 1, f);
        // obs 以 uint8 one-hot 落盘（ValueInput 为 0/1 float）
        uint8_t ob[CH * SQ];
        for (int k = 0; k < CH * SQ; ++k) ob[k] = r.obs[k] != 0.0f ? 1 : 0;
        std::fwrite(ob, 1, CH * SQ, f);
        ++total_rec;
      }
      std::fflush(f);
    }
    if (rf && !rgpts.empty()) {
      float zred = res == GameResult::DRAW
                       ? 0.0f
                       : (res == GameResult::RED_WIN ? 1.0f : -1.0f);
      std::vector<float> rr(rgpts.size());
      for (size_t i = 0; i < rgpts.size(); ++i) {
        float zs = rgpts[i].side == 0 ? zred : -zred;
        float d = rgpts[i].vsel - zs;
        rgpts[i].z = zs;
        rr[i] = d * d;
      }
      double cum = 0.0;
      int n = 0;
      for (int i = (int)rgpts.size() - 1; i >= 0; --i) {
        cum = (cum * n + rr[i]) / (n + 1);
        ++n;
        rgpts[i].r = (float)cum;
      }
      for (const RgPoint& rp : rgpts) {
        std::fwrite(&rp.ply, 2, 1, rf);
        std::fwrite(&rp.side, 1, 1, rf);
        std::fwrite(&rp.pad, 1, 1, rf);
        std::fwrite(&rp.vsel, 4, 1, rf);
        std::fwrite(&rp.z, 4, 1, rf);
        std::fwrite(&rp.r, 4, 1, rf);
        std::fwrite(rp.obs, 1, CH * SQ, rf);
        ++rg_total;
      }
      std::fflush(rf);
    }
    std::fprintf(stderr,
                 "game %d: res=%d ply=%d time=%.1fs | R%d B%d D%d | %.0f ms/game\n",
                 gid, (int)res, st.ply(), ms / 1000.0, wr, wb, dr,
                 game_ms / (gid + 1));
  }

  if (f) {
    std::fseek(f, 20, SEEK_SET);
    std::fwrite(&total_rec, 8, 1, f);
    std::fclose(f);
  }
  if (rf) {
    std::fseek(rf, 8, SEEK_SET);
    std::fwrite(&rg_total, 8, 1, rf);
    std::fclose(rf);
  }
  if (tf) std::fclose(tf);
  std::printf("RESULT games=%d RED=%d BLACK=%d DRAW=%d cap=%d avg_ply=%.1f "
              "avg_ms=%.0f nn_evals=%lld records=%llu\n",
              games, wr, wb, dr, capped, (double)sum_ply / games, game_ms / games,
              nn_evals, (unsigned long long)total_rec);
  return 0;
}
