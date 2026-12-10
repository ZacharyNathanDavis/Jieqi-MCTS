// SPDX-License-Identifier: MIT
// engine/fen_util.h —— 真实棋盘 FEN（所有暗子按真身翻开、池为空）。
//
// 用途（**仅离线数据生产/诊断**，不进入对局与推理路径）：
//   1. `jqtruefen` 命令：给老师（Pika）打价值蒸馏标签时，必须评【与训练输入同一张棋盘】。
//      `jqsample` 输出的训练输入张量是【真身填充】的，而 `jieqifen` 是 viewer 采样世界
//      （池来自另一个世界）——两者不是同一棋盘，直接用会给标签注入噪声。
//   2. `--dump-leaves` 导出搜索中评估过的叶子局面时，同样需要配套的真实棋盘 FEN。
//
// 注意：本函数会向调用方暴露真身，因此只能用于离线打标签/诊断。
#pragma once

#include <cctype>
#include <string>

#include "../core/game.h"
#include "../core/types.h"

namespace jieqi {

// pidx 顺序：R N C B A K P（与 Pika FEN 字母一致）；黑方用小写。
inline constexpr const char* kLetterUpper = "RNCBAKP";

inline std::string true_fen(const TrueState& st) {
  std::string fen;
  for (int r = 0; r < ROWS; ++r) {
    int empty = 0;
    for (int c = 0; c < COLS; ++c) {
      const Piece* p = st.board().get(Position(r, c));
      if (!p) { ++empty; continue; }
      if (empty) { fen += char('0' + empty); empty = 0; }
      bool red = p->owner == Player::RED;
      int pi = static_cast<int>(p->type);
      fen += red ? kLetterUpper[pi]
                 : (char)std::tolower((unsigned char)kLetterUpper[pi]);
    }
    if (empty) fen += char('0' + empty);
    if (r < ROWS - 1) fen += '/';
  }
  static const PieceType kOrder[6] = {PieceType::R, PieceType::A,
                                      PieceType::C, PieceType::P,
                                      PieceType::N, PieceType::B};
  // 注意：棋盘与"池"之间必须有空格（viewer_fen 就是这么写的）。
  // 少了这个空格会让 FEN 非法：曾导致 Pika 在 10~17% 的局面上直接崩溃，
  // 更糟的是其余局面可能被误解析后给出错误评分。
  fen += ' ';
  for (int owner = 0; owner < 2; ++owner) {
    for (PieceType t : kOrder) {
      char ch = kLetterUpper[static_cast<int>(t)];
      fen += (owner == 0) ? ch : (char)std::tolower((unsigned char)ch);
      fen += '0';  // 池为空：全部已翻开
    }
  }
  fen += st.side_to_move() == Player::RED ? " w " : " b ";
  fen += "- - 0 ";
  fen += std::to_string(1 + st.ply() / 2);
  return fen;
}

}  // namespace jieqi
