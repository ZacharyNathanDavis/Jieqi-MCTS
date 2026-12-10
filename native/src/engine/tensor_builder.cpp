// SPDX-License-Identifier: MIT
#include "tensor_builder.h"
#include <cstring>

namespace jieqi {

void build_value_input(const TrueState& st, Player viewer, float* out) {
  std::memset(out, 0, sizeof(float) * VN_SIZE);
  for (const Piece* pc : st.board().pieces()) {
    int row = viewer == Player::RED ? pc->pos.row
                                    : (VN_H - 1 - pc->pos.row);
    int sq = row * VN_W + pc->pos.col;
    int owner_rel = pc->owner == viewer ? 0 : 1;
    int ch = owner_rel * PT_COUNT + pidx(pc->type);
    out[ch * VN_SQ + sq] = 1.0f;
    if (!pc->revealed) out[14 * VN_SQ + sq] = 1.0f;
  }
}

}  // namespace jieqi
