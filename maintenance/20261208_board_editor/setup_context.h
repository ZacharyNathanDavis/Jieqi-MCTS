#pragma once
#include <array>
#include <string>
#include <vector>
#include <stdexcept>
#include "C:/Users/64907/Desktop/新建文件夹 (14)/揭棋_第二组网络与搜索_20261019/maintenance/20261127_feedback_reuse/source/core/types.h"
namespace jieqi::ui_setup {
struct Context {
  bool active=false;
  std::array<char,N_SQ> cells{};
  std::array<std::array<int,PT_COUNT>,2> pool{};
  std::array<std::vector<Position>,2> darks;
  Player side=Player::RED;
};
// Process-local, public setup definition; no hidden assignment lives here.
// UCI commands are serial; context remains immutable during all search work.
inline Context context;
inline int owner(char c){return c>='A'&&c<='Z'?0:1;}
inline PieceType type_at(const InitialWorld& world,Player owner,Position start){
  const char c=context.cells[start.index()];
  return c=='X'||c=='x'?world.at(owner,start):piece_type_from_char(c);
}
}
