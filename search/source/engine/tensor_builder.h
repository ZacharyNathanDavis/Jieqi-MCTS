// SPDX-License-Identifier: MIT
// Step 11.2：C++ 侧视角规范化，必须与 nn/value_dataset.py 训练输入逐元素一致。
// 约定（见 selfplay/export_value.cpp）：
//   总是“viewer 视角、己方在下方”；viewer==BLACK 时上下翻转。
//   通道 0..6  己方真身（具体世界中暗子也用真身）
//   通道 7..13 对方真身
//   通道 14    暗子掩码（!revealed，不分敌我）
#pragma once

#include <array>
#include "../core/game.h"

namespace jieqi {

inline constexpr int VN_CH = 15;
inline constexpr int VN_H = 10;
inline constexpr int VN_W = 9;
inline constexpr int VN_SQ = VN_H * VN_W;
inline constexpr int VN_SIZE = VN_CH * VN_SQ;

using ValueInput = std::array<float, VN_SIZE>;

// 按 viewer 视角构造 ValueNet 输入（具体世界；暗子真身来自采样世界，不来自真实未翻身份）。
void build_value_input(const TrueState& st, Player viewer, float* out);
inline ValueInput build_value_input(const TrueState& st, Player viewer) {
  ValueInput a;
  a.fill(0.0f);
  build_value_input(st, viewer, a.data());
  return a;
}

}  // namespace jieqi
