// SPDX-License-Identifier: MIT
// 揭棋软性偏置（移植自 AB-JChess 的 src/reveal.*，GPL-3.0，见 docs/ABJChess设计剖析.md）
//
// 背景：榜单最强的开源揭棋引擎（AB-JChess，2515 C-Elo）**不做信念搜索**，
// 而是用普通 alpha-beta + 一组【软性偏置】。它的全部揭棋知识是：
//   ① 局势加成：4 个归一化特征的线性模型 {phase, pool, unknown, comeback}
//   ② 安静着法加成：{phase, safety, highValue, diversity, comeback}
//   ③ 暗子/安全着法：少归约、后裁剪、优排序
// 其中 ③ 在 MCTS 里是 ① ② 的自动结果（PUCT 直接吃 Q），故我们只需 ① ②。
//
// 与我们上次失败的对比（--open-pawn）：那是【硬性限制】（砍掉着法 ✗ 必坏），
// 这里是【软性偏置】（只改优先级 ✓）。
#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "../core/types.h"
#include "../core/game.h"   // TrueState

namespace jieqi {

// ---- 参数（系数可调；全 0 时整条路径关闭，零开销）----
struct RevealParams {
  int bonusBase = 0;
  int bonusPhase = 0;
  int bonusPool = 0;
  int bonusUnknown = 0;
  int bonusComeback = 0;

  int quietBase = 0;
  int quietPhase = 0;
  int quietSafety = 0;
  int quietHighValue = 0;
  int quietDiversity = 0;
  int quietComeback = 0;

  bool bonus_enabled() const {
    return bonusBase || bonusPhase || bonusPool || bonusUnknown || bonusComeback;
  }
  bool quiet_enabled() const {
    return quietBase || quietPhase || quietSafety || quietHighValue ||
           quietDiversity || quietComeback;
  }
  bool any() const { return bonus_enabled() || quiet_enabled(); }

  // 从 "k=v,k=v" 形式的字符串解析（便于命令行/自对弈脚本扫描系数）
  static RevealParams parse(const std::string& spec);
};

// ---- 特征（全部归一化到 [-1024, 1024]，与 AB-JChess 同口径）----
struct RevealFeatures {
  int phase = 0;     // 全场暗子数：1024=全暗，0=全明
  int pool = 0;      // 池中"高于兵的价值"占比（池子的含金量）
  int unknown = 0;   // 对手无法识别我的暗子数 → 我的信息优势
  int comeback = 0;  // 落后程度（领先为负）
};

enum class QuietSafety : std::int8_t { Safe, Contested, Loose };

struct QuietRevealFeatures {
  int phase = 0;
  int safety = 0;     // Safe:+1024 / Contested:0 / Loose:-1024
  int highValue = 0;  // 池中高价值子（车/炮/马）占比
  int diversity = 0;  // 池子的类型多样性（Simpson 指数式）
  int comeback = 0;   // 落后项（只在安全时生效）
};

// 计算局势特征（只需棋盘 + 行棋方 + 原始自评）
RevealFeatures make_reveal_features(const TrueState& st, Player us, int raw_eval);

// 安静着法安全性：走完后落点是否被敌方攻击、我方是否保护
QuietSafety reveal_quiet_safety(const TrueState& st, Player us, const Move& m);

// 该着法是否为"暗子安静着法"（暗子且非吃子）
bool is_quiet_dark_move(const TrueState& st, const Move& m);

QuietRevealFeatures make_quiet_reveal_features(const TrueState& st, Player us,
                                               QuietSafety safety, int raw_eval);

// 加成（clamp 与 AB-JChess 一致：局势 ±512、安静 ±192）
int reveal_bonus(const RevealParams& p, const RevealFeatures& f);
int reveal_quiet_bonus(const RevealParams& p, const QuietRevealFeatures& f);

}  // namespace jieqi
