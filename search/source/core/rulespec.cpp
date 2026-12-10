// SPDX-License-Identifier: MIT
#include "rulespec.h"
#include <cctype>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace jieqi {
namespace {

// ---------------- 极简、确定性的 YAML 子集解析器 ----------------
// 支持：嵌套 block map；block list（元素为 flow map 或标量）；
// flow map {a: b, c: d}；flow list [1, 2, "x"]；引号/裸标量。
struct Node {
  enum Kind { EMPTY, SCALAR, MAP, LIST } kind = EMPTY;
  std::string scalar;
  std::vector<std::pair<std::string, Node>> map;
  std::vector<Node> list;
};

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("RuleSpec: " + m); }

std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return "";
  size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}
std::string unquote(const std::string& s) {
  std::string t = trim(s);
  if (t.size() >= 2 && ((t.front() == '"' && t.back() == '"') ||
                        (t.front() == '\'' && t.back() == '\'')))
    return t.substr(1, t.size() - 2);
  return t;
}

// 按顶层逗号切分（尊重引号与 {} [] 嵌套）
std::vector<std::string> split_flow(const std::string& s) {
  std::vector<std::string> out;
  int depth = 0;
  bool q = false;
  char qc = 0;
  std::string cur;
  for (char c : s) {
    if (q) {
      cur.push_back(c);
      if (c == qc) q = false;
      continue;
    }
    if (c == '"' || c == '\'') { q = true; qc = c; cur.push_back(c); continue; }
    if (c == '{' || c == '[' || c == '(') { ++depth; cur.push_back(c); continue; }
    if (c == '}' || c == ']' || c == ')') { --depth; cur.push_back(c); continue; }
    if (c == ',' && depth == 0) { out.push_back(trim(cur)); cur.clear(); continue; }
    cur.push_back(c);
  }
  if (trim(cur).size()) out.push_back(trim(cur));
  return out;
}

Node parse_value(const std::string& raw);

Node parse_flow_map(const std::string& body) {
  Node n;
  n.kind = Node::MAP;
  for (const auto& kv : split_flow(body)) {
    size_t colon = std::string::npos;
    bool q = false; char qc = 0;
    for (size_t i = 0; i < kv.size(); ++i) {
      char c = kv[i];
      if (q) { if (c == qc) q = false; continue; }
      if (c == '"' || c == '\'') { q = true; qc = c; }
      if (c == ':') { colon = i; break; }
    }
    if (colon == std::string::npos) fail("flow map missing ':' in {" + body + "}");
    std::string k = unquote(kv.substr(0, colon));
    std::string v = trim(kv.substr(colon + 1));
    n.map.emplace_back(k, v.empty() ? Node{} : parse_value(v));
  }
  return n;
}
Node parse_flow_list(const std::string& body) {
  Node n;
  n.kind = Node::LIST;
  for (const auto& it : split_flow(body)) {
    std::string t = trim(it);
    if (t.empty()) continue;
    n.list.push_back(parse_value(t));
  }
  return n;
}
Node parse_value(const std::string& raw) {
  std::string s = trim(raw);
  if (s.empty()) return Node{};
  if (s.front() == '{' && s.back() == '}')
    return parse_flow_map(s.substr(1, s.size() - 2));
  if (s.front() == '[' && s.back() == ']')
    return parse_flow_list(s.substr(1, s.size() - 2));
  Node n;
  n.kind = Node::SCALAR;
  n.scalar = unquote(s);
  return n;
}

struct Line { int indent; std::string text; };

std::string strip_comment(const std::string& s) {
  bool q = false; char qc = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    char c = s[i];
    if (q) { if (c == qc) q = false; continue; }
    if (c == '"' || c == '\'') { q = true; qc = c; continue; }
    if (c == '#') return s.substr(0, i);
  }
  return s;
}

Node parse_block(const std::vector<Line>& lines, size_t& i, int indent);

Node parse_block(const std::vector<Line>& lines, size_t& i, int indent) {
  if (i >= lines.size()) return Node{};
  bool is_list = lines[i].text.compare(0, 1, "-") == 0 &&
                 (lines[i].text.size() == 1 || lines[i].text[1] == ' ');
  if (is_list) {
    Node n; n.kind = Node::LIST;
    while (i < lines.size() && lines[i].indent == indent &&
           lines[i].text.compare(0, 1, "-") == 0 &&
           (lines[i].text.size() == 1 || lines[i].text[1] == ' ')) {
      std::string rest = lines[i].text.size() <= 1 ? "" : trim(lines[i].text.substr(1));
      ++i;
      if (rest.empty()) {
        if (i < lines.size() && lines[i].indent > indent)
          n.list.push_back(parse_block(lines, i, lines[i].indent));
        else
          n.list.push_back(Node{});
      } else if (rest.front() == '{') {
        n.list.push_back(parse_value(rest));
      } else if (rest.front() == '[') {
        n.list.push_back(parse_value(rest));
      } else if (rest.find(':') != std::string::npos) {
        // "- key: value" 形式：构造成单元素 map，并可能接续更深层字段
        Node item; item.kind = Node::MAP;
        size_t colon = rest.find(':');
        std::string k = unquote(rest.substr(0, colon));
        std::string v = trim(rest.substr(colon + 1));
        if (!v.empty()) item.map.emplace_back(k, parse_value(v));
        else {
          if (i < lines.size() && lines[i].indent > indent)
            item.map.emplace_back(k, parse_block(lines, i, lines[i].indent));
          else
            item.map.emplace_back(k, Node{});
        }
        // 接续同属该 list item、缩进更深的 key
        int child_indent = indent + 2;
        while (i < lines.size() && lines[i].indent >= child_indent &&
               lines[i].text.compare(0, 1, "-") != 0) {
          // 仅当能归入本 item（比 item 的键更深）时处理
          break;  // 本文件未使用该形态，保守不处理
        }
        n.list.push_back(item);
      } else {
        Node s; s.kind = Node::SCALAR; s.scalar = unquote(rest);
        n.list.push_back(s);
      }
    }
    return n;
  }

  Node n; n.kind = Node::MAP;
  while (i < lines.size() && lines[i].indent == indent &&
         !(lines[i].text.compare(0, 1, "-") == 0 &&
           (lines[i].text.size() == 1 || lines[i].text[1] == ' '))) {
    const std::string& t = lines[i].text;
    size_t colon = std::string::npos;
    bool q = false; char qc = 0;
    for (size_t k = 0; k < t.size(); ++k) {
      char c = t[k];
      if (q) { if (c == qc) q = false; continue; }
      if (c == '"' || c == '\'') { q = true; qc = c; }
      if (c == ':') {
        if (k + 1 == t.size() || t[k + 1] == ' ') { colon = k; break; }
      }
    }
    if (colon == std::string::npos) fail("map line missing ': ' -> " + t);
    std::string key = unquote(t.substr(0, colon));
    std::string val = trim(t.substr(colon + 1));
    ++i;
    if (!val.empty()) {
      n.map.emplace_back(key, parse_value(val));
    } else {
      if (i < lines.size() && lines[i].indent > indent)
        n.map.emplace_back(key, parse_block(lines, i, lines[i].indent));
      else
        n.map.emplace_back(key, Node{});
    }
  }
  return n;
}

// ---------------- 严格取值 ----------------
const Node* get(const Node& m, const std::string& key, const std::string& path) {
  if (m.kind != Node::MAP) fail(path + " should be a map");
  for (const auto& kv : m.map)
    if (kv.first == key) return &kv.second;
  fail("missing required key '" + key + "' at " + path);
}
bool has(const Node& m, const std::string& key) {
  for (const auto& kv : m.map)
    if (kv.first == key) return true;
  return false;
}
std::string as_str(const Node& n, const std::string& path = "") {
  if (n.kind != Node::SCALAR) fail(path + " should be scalar");
  return n.scalar;
}
int as_int(const Node& n, const std::string& path = "") {
  if (n.kind != Node::SCALAR) fail(path + " should be int");
  try { return std::stoi(n.scalar, nullptr, 0); }
  catch (...) { fail(path + " bad int: " + n.scalar); }
}
double as_double(const Node& n, const std::string& path = "") {
  if (n.kind != Node::SCALAR) fail(path + " should be number");
  try { return std::stod(n.scalar); }
  catch (...) { fail(path + " bad number: " + n.scalar); }
}
bool as_bool(const Node& n, const std::string& path = "") {
  if (n.kind != Node::SCALAR) fail(path + " should be bool");
  if (n.scalar == "true") return true;
  if (n.scalar == "false") return false;
  fail(path + " bad bool: " + n.scalar);
}
std::vector<std::string> as_strlist(const Node& n, const std::string& path) {
  if (n.kind != Node::LIST) fail(path + " should be list");
  std::vector<std::string> out;
  for (const Node& x : n.list) out.push_back(as_str(x, path + "[]"));
  return out;
}
std::array<int, PT_COUNT> parse_pool(const Node& n, const std::string& path) {
  if (n.kind != Node::MAP) fail(path + " pool should be map");
  std::array<int, PT_COUNT> p{};
  std::map<std::string, bool> seen;
  for (const auto& kv : n.map) {
    PieceType t = piece_type_from_char(kv.first[0]);
    p[pidx(t)] = as_int(kv.second, path + "." + kv.first);
    seen[kv.first] = true;
  }
  for (char c : {'R','N','C','B','A','K','P'})
    if (!seen[std::string(1, c)]) fail(path + " pool missing " + std::string(1, c));
  return p;
}

void check_exact_keys(const Node& m, std::initializer_list<const char*> keys,
                      const std::string& path) {
  for (const auto& kv : m.map) {
    bool ok = false;
    for (const char* k : keys) if (kv.first == k) { ok = true; break; }
    if (!ok) fail("unknown key '" + kv.first + "' at " + path);
  }
  for (const char* k : keys)
    if (!has(m, k)) fail(std::string("missing key '") + k + "' at " + path);
}

void read_mistboard_limits(const Node& root, RuleSpec& s) {
  const Node& repeated = *get(root, "repetition", "");
  check_exact_keys(repeated, {"threshold","result","hash_includes","hash_excludes"}, "repetition");
  s.repetition_threshold = as_int(*get(repeated, "threshold", "repetition"));
  s.repetition_result = as_str(*get(repeated, "result", "repetition"));
  s.rep_include = as_strlist(*get(repeated, "hash_includes", "repetition"), "hash_includes");
  s.rep_exclude = as_strlist(*get(repeated, "hash_excludes", "repetition"), "hash_excludes");
  if (s.repetition_threshold != 5 || s.repetition_result != "adjudicate_cycle" ||
      s.rep_include != std::vector<std::string>{"revealed_piece_positions", "revealed_piece_identities",
                                               "dark_piece_positions_as_unknown_blobs", "side_to_move"} ||
      s.rep_exclude != std::vector<std::string>{"dark_true_identities"})
    fail("active Mistboard profile requires five occurrences of the same public position and player to move");
  s.repetition_enabled = true;

  const Node& natural = *get(root, "natural_limit", "");
  check_exact_keys(natural, {"threshold_plies","reset_on"}, "natural_limit");
  s.natural_plies = as_int(*get(natural, "threshold_plies", "natural_limit"));
  s.no_progress_reset_on = as_strlist(*get(natural, "reset_on", "natural_limit"), "reset_on");
  if (s.natural_plies != 80 || s.no_progress_reset_on != std::vector<std::string>{"capture"})
    fail("Mistboard requires 80 consecutive half-moves without capture");
  s.natural_enabled = s.natural_answer_counts = s.natural_quiet_counts = true;

  const Node& perpetual = *get(root, "perpetual", "");
  check_exact_keys(perpetual, {"single_continuous_checker","no_checks_single_continuous_chaser",
                               "other_cycles"}, "perpetual");
  if (as_str(*get(perpetual, "single_continuous_checker", "perpetual")) != "checker_loses" ||
      as_str(*get(perpetual, "no_checks_single_continuous_chaser", "perpetual")) != "same_victim_chaser_loses" ||
      as_str(*get(perpetual, "other_cycles", "perpetual")) != "draw")
    fail("unsupported Mistboard repetition adjudication");
  s.perpetual_enabled = s.perp_check_enabled = s.perp_chase_enabled = true;
}

void read_tiantian_limits(const Node& root, RuleSpec& s) {
  {
    const Node& r = *get(root, "repetition", "");
    check_exact_keys(r, {"enabled","threshold","result","applies_when",
        "hash_includes","hash_excludes"}, "repetition");
    s.repetition_enabled = as_bool(*get(r,"enabled","rep"),"rep.en");
    s.repetition_threshold = as_int(*get(r,"threshold","rep"),"rep.thr");
    s.repetition_result = as_str(*get(r,"result","rep"),"rep.res");
    s.rep_include = as_strlist(*get(r,"hash_includes","rep"),"rep.inc");
    s.rep_exclude = as_strlist(*get(r,"hash_excludes","rep"),"rep.exc");
    if(s.repetition_result!="draw")fail("unsupported repetition result");
    if(as_str(*get(r,"applies_when","rep"),"rep.when")!="non_check_non_chase")fail("unsupported repetition scope");
    if (!s.repetition_enabled || s.repetition_threshold != 5)
      fail("repetition must be enabled with threshold 5 (tiantian)");
  }
  {
    const Node& n = *get(root, "natural_limit", "");
    check_exact_keys(n, {"enabled","threshold_plies","reset_on","check_rounds_cap",
        "check_plies_cap","answer_check_counts","quiet_move_counts"}, "natural_limit");
    s.natural_enabled = as_bool(*get(n,"enabled","nat"),"nat.en");
    s.natural_plies = as_int(*get(n,"threshold_plies","nat"),"nat.thr");
    s.no_progress_reset_on = as_strlist(*get(n,"reset_on","nat"),"nat.reset");
    s.natural_check_plies_cap = as_int(*get(n,"check_plies_cap","nat"),"nat.chk");
    s.natural_answer_counts = as_bool(*get(n,"answer_check_counts","nat"),"nat.ans");
    s.natural_quiet_counts = as_bool(*get(n,"quiet_move_counts","nat"),"nat.quiet");
    if(as_int(*get(n,"check_rounds_cap","nat"),"nat.rounds")!=20 ||
       s.no_progress_reset_on!=std::vector<std::string>{"capture","reveal_first_move"})fail("unsupported natural reset/check rounds");
    if (!s.natural_enabled || s.natural_plies != 120 ||
        s.natural_check_plies_cap != 40 || s.natural_answer_counts ||
        !s.natural_quiet_counts)
      fail("natural_limit must be 120 plies, check cap 40, answer not counted");
  }
  {
    const Node& im = *get(root, "insufficient_material", "");
    check_exact_keys(im, {"enabled","bare_kings_draw"}, "insufficient_material");
    s.insufficient_material_enabled = as_bool(*get(im,"enabled","im"),"im.en");
    s.bare_kings_draw = as_bool(*get(im,"bare_kings_draw","im"),"im.bare");
    if (!s.insufficient_material_enabled || !s.bare_kings_draw)
      fail("insufficient_material bare-kings draw must be enabled");
  }
  {
    const Node& m = *get(root, "move_limit", "");
    check_exact_keys(m, {"enabled","threshold_plies","result",
        "last_move_checkmate_or_stalemate_overrides"}, "move_limit");
    s.move_limit_enabled = as_bool(*get(m,"enabled","ml"),"ml.en");
    s.move_limit_plies = as_int(*get(m,"threshold_plies","ml"),"ml.thr");
    s.move_limit_result = as_str(*get(m,"result","ml"),"ml.res");
    s.move_limit_last_mate_overrides =
        as_bool(*get(m,"last_move_checkmate_or_stalemate_overrides","ml"),"ml.ov");
    if(s.move_limit_result!="draw" || !s.move_limit_last_mate_overrides)fail("unsupported move limit result/priority");
    if (!s.move_limit_enabled || s.move_limit_plies != 400)
      fail("move_limit must be 400 plies (tiantian)");
  }
  {
    const Node& p = *get(root, "perpetual", "");
    check_exact_keys(p, {"enabled","check","chase"}, "perpetual");
    s.perpetual_enabled = as_bool(*get(p,"enabled","perp"),"perp.en");
    const Node& c = *get(p,"check","perp");
    check_exact_keys(c, {"enabled","single_piece_rounds","two_piece_rounds",
        "three_plus_piece_rounds","per_piece_max_consecutive","one_side_violation",
        "mutual_violation"}, "perpetual.check");
    s.perp_check_enabled = as_bool(*get(c,"enabled","perp.check"),"pc.en");
    s.perp_check_1 = as_int(*get(c,"single_piece_rounds","pc"),"pc.1");
    s.perp_check_2 = as_int(*get(c,"two_piece_rounds","pc"),"pc.2");
    s.perp_check_3 = as_int(*get(c,"three_plus_piece_rounds","pc"),"pc.3");
    s.perp_piece_max = as_int(*get(c,"per_piece_max_consecutive","pc"),"pc.max");
    if (!s.perpetual_enabled || !s.perp_check_enabled || s.perp_check_1 != 6 ||
        s.perp_check_2 != 12 || s.perp_check_3 != 18 || s.perp_piece_max != 6)
      fail("perpetual check must be 6/12/18 with per-piece cap 6");
    const Node& ch = *get(p,"chase","perp");
    check_exact_keys(ch, {"enabled","max_rounds","exempt_chaser_types",
        "target_must_be_revealed","target_must_be_non_king","one_side_violation",
        "mutual_violation","note"}, "perpetual.chase");
    s.perp_chase_enabled = as_bool(*get(ch,"enabled","perp.chase"),"pch.en");
    s.perp_chase_rounds = as_int(*get(ch,"max_rounds","pch"),"pch.rounds");
    s.perp_chase_target_revealed =
        as_bool(*get(ch,"target_must_be_revealed","pch"),"pch.rev");
    s.perp_chase_target_non_king =
        as_bool(*get(ch,"target_must_be_non_king","pch"),"pch.nk");
    for (const std::string& e :
         as_strlist(*get(ch,"exempt_chaser_types","pch"),"pch.exempt"))
      s.chase_exempt.push_back(piece_type_from_char(e.empty() ? '?' : e[0]));
    if (!s.perp_chase_enabled || s.perp_chase_rounds != 6 ||
        !s.perp_chase_target_revealed || !s.perp_chase_target_non_king)
      fail("perpetual chase must be enabled, 6 rounds, revealed non-king target");
  }
}

RuleSpec build(const Node& root) {
  RuleSpec s;
  if (root.kind != Node::MAP) fail("root should be a map");

  {
    const Node& m = *get(root, "meta", "");
    check_exact_keys(m, {"game","game_name_cn","version","spec_revision","frozen",
                         "frozen_date","rule_family"}, "meta");
    s.game = as_str(*get(m,"game","meta"));
    s.game_name_cn = as_str(*get(m,"game_name_cn","meta"));
    s.version = as_str(*get(m,"version","meta"));
    s.spec_revision = as_str(*get(m,"spec_revision","meta"));
    s.frozen = as_bool(*get(m,"frozen","meta"));
    s.frozen_date = as_str(*get(m,"frozen_date","meta"));
    s.rule_family = as_str(*get(m,"rule_family","meta"));
    if (s.game != "jieqi") fail("meta.game must be jieqi");
    if (!s.frozen) fail("meta.frozen must be true");
    if (s.rule_family != "tiantian_jieqi" && !s.is_mistboard()) fail("unknown jieqi rule family");
  }
  const bool mistboard = s.is_mistboard();
  if (mistboard)
    check_exact_keys(root, {"meta","board","pieces","initial_setup","dark_piece_rules","revealed_piece_rules",
                            "capture_visibility","movement","check_rules","terminal_order","repetition",
                            "natural_limit","perpetual","rng","anti_cheat"}, "mistboard");
  {
    const Node& b = *get(root, "board", "");
    check_exact_keys(b, {"rows","cols","river_row","red_palace","black_palace"}, "board");
    s.rows = as_int(*get(b,"rows","board"));
    s.cols = as_int(*get(b,"cols","board"));
    s.river_row = as_int(*get(b,"river_row","board"));
    if (s.rows != ROWS || s.cols != COLS) fail("board dims must be 10x9");
    Player pls[2] = {Player::BLACK, Player::RED};
    const char* nm[2] = {"black_palace","red_palace"};
    for (int k = 0; k < 2; ++k) {
      const Node& pal = *get(b, nm[k], "board");
      std::vector<std::string> rr = as_strlist(*get(pal,"rows","board.palace"),"palace.rows");
      std::vector<std::string> cc = as_strlist(*get(pal,"cols","board.palace"),"palace.cols");
      if (rr.size()!=3 || cc.size()!=3) fail("palace rows/cols length 3");
      for (int j=0;j<3;++j) s.palace_rows[idx(pls[k])][j]=std::stoi(rr[j]);
      for (int j=0;j<3;++j) s.palace_cols[j]=std::stoi(cc[j]);
    }
  }
  {
    const Node& p = *get(root, "pieces", "");
    check_exact_keys(p, {"type_order","types"}, "pieces");
    std::vector<std::string> order = as_strlist(*get(p,"type_order","pieces"),"type_order");
    if (order.size() != PT_COUNT) fail("type_order length 7");
    for (auto& o : order) s.type_order.push_back(piece_type_from_char(o[0]));
    const Node& tl = *get(p,"types","pieces");
    if (tl.kind != Node::LIST || tl.list.size() != PT_COUNT) fail("types list len 7");
    for (const Node& it : tl.list) {
      std::string id = as_str(*get(it,"id","pieces.types"),"type.id");
      PieceType t = piece_type_from_char(id[0]);
      s.name_cn[pidx(t)] = as_str(*get(it,"name_cn","pieces.types"),"type.name_cn");
      s.value[pidx(t)] = as_double(*get(it,"value","pieces.types"),"type.value");
    }
  }
  {
    const Node& u = *get(root, "initial_setup", "");
    check_exact_keys(u, {"king_revealed_at_start","dark_count_per_side","identity_assignment",
                         "shuffle","standard_layout","full_pool","dark_pool"}, "initial_setup");
    s.king_revealed_at_start = as_bool(*get(u,"king_revealed_at_start","initial_setup"),"king_rev");
    s.dark_count_per_side = as_int(*get(u,"dark_count_per_side","initial_setup"),"dark_count");
    s.identity_assignment = as_str(*get(u,"identity_assignment","initial_setup"),"assign");
    const Node& sh = *get(u,"shuffle","initial_setup");
    s.shuffle_algorithm = as_str(*get(sh,"algorithm","shuffle"),"shuffle.algorithm");
    s.shuffle_rng = as_str(*get(sh,"rng","shuffle"),"shuffle.rng");
    s.shuffle_seed_source = as_str(*get(sh,"seed_source","shuffle"),"shuffle.seed_source");
    if (s.shuffle_algorithm != "fisher_yates") fail("shuffle.algorithm must be fisher_yates");
    if (s.shuffle_rng != "mt19937_64") fail("shuffle.rng must be mt19937_64");
    const Node& sl = *get(u,"standard_layout","initial_setup");
    const char* side[2] = {"black","red"};
    for (int k=0;k<2;++k) {
      Player pl = side[k]==std::string("red")?Player::RED:Player::BLACK;
      const Node& arr = *get(sl, side[k], "standard_layout");
      if (arr.kind != Node::LIST || arr.list.size() != 16)
        fail(std::string("standard_layout.")+side[k]+" must list 16 squares");
      for (const Node& it : arr.list) {
        int r = as_int(*get(it,"row","layout"),"layout.row");
        int c = as_int(*get(it,"col","layout"),"layout.col");
        std::string fk = as_str(*get(it,"fake","layout"),"layout.fake");
        s.layout[idx(pl)].push_back({Position(r,c), piece_type_from_char(fk[0])});
      }
    }
    s.full_pool = parse_pool(*get(u,"full_pool","initial_setup"),"full_pool");
    s.dark_pool = parse_pool(*get(u,"dark_pool","initial_setup"),"dark_pool");
    int full_sum=0,dark_sum=0;
    for (int t=0;t<PT_COUNT;++t){full_sum+=s.full_pool[t]; dark_sum+=s.dark_pool[t];}
    if (full_sum != 16) fail("full_pool must sum 16");
    if (dark_sum != 15) fail("dark_pool must sum 15");
    if (s.dark_pool[pidx(PieceType::K)] != 0) fail("dark_pool king count must be 0");
    if (s.full_pool[pidx(PieceType::K)] != 1) fail("full_pool king count must be 1");
    if (s.dark_count_per_side != 15) fail("dark_count_per_side must be 15");
    if (!s.king_revealed_at_start) fail("king_revealed_at_start must be true (E1)");
  }
  {
    const Node& d = *get(root, "dark_piece_rules", "");
    check_exact_keys(d, {"dark_can_move","dark_first_move_uses","reveal_trigger",
        "in_place_uncover_action","uncover_consumes_turn","dark_gives_check",
        "dark_blocks_sliders","dark_can_be_cannon_screen","dark_can_be_captured",
        "can_move_opponent_dark"}, "dark_piece_rules");
    s.dark_can_move = as_bool(*get(d,"dark_can_move","dark"),"dark_can_move");
    s.dark_first_move_uses = as_str(*get(d,"dark_first_move_uses","dark"),"first_move_uses");
    s.reveal_trigger = as_str(*get(d,"reveal_trigger","dark"),"reveal_trigger");
    s.in_place_uncover = as_bool(*get(d,"in_place_uncover_action","dark"),"inplace");
    s.uncover_consumes_turn = as_bool(*get(d,"uncover_consumes_turn","dark"),"uncover_turn");
    s.dark_gives_check = as_bool(*get(d,"dark_gives_check","dark"),"dark_gives_check");
    s.dark_blocks_sliders = as_bool(*get(d,"dark_blocks_sliders","dark"),"dark_blocks");
    s.dark_screen = as_bool(*get(d,"dark_can_be_cannon_screen","dark"),"dark_screen");
    s.dark_capturable = as_bool(*get(d,"dark_can_be_captured","dark"),"dark_capturable");
    s.can_move_opponent_dark = as_bool(*get(d,"can_move_opponent_dark","dark"),"opp_dark");
    if (!s.dark_can_move) fail("dark_can_move must be true (E2)");
    if (s.in_place_uncover) fail("in_place_uncover_action must be false (E2)");
    if (s.dark_gives_check != mistboard) fail("dark_gives_check conflicts with rule family");
    if (mistboard && (s.dark_first_move_uses != "positional_fake_type" || s.reveal_trigger != "after_first_move" ||
                      s.uncover_consumes_turn || s.identity_assignment != "random_shuffle_within_side"))
      fail("unsupported Mistboard concealed piece setup or move rule");
    if (!s.dark_blocks_sliders || !s.dark_screen || !s.dark_capturable)
      fail("dark pieces must block/screen/be capturable");
    if (s.can_move_opponent_dark) fail("cannot move opponent dark");
  }
  {
    const Node& r = *get(root, "revealed_piece_rules", "");
    check_exact_keys(r, {"revealed_advisor","revealed_bishop",
        "fake_advisor_restricted_to_palace","fake_bishop_restricted_to_own_half"},
        "revealed_piece_rules");
    const Node& a = *get(r,"revealed_advisor","rev");
    s.r_advisor_palace_relaxed = !as_bool(*get(a,"restricted_to_palace","rev.adv"),"adv.palace");
    if (as_str(*get(a,"step","rev.adv"),"adv.step") != "diagonal_1") fail("advisor step");
    const Node& b = *get(r,"revealed_bishop","rev");
    s.r_bishop_eye = as_bool(*get(b,"eye_blocking","rev.b"),"bishop.eye");
    s.r_bishop_half_relaxed = !as_bool(*get(b,"restricted_to_own_half","rev.b"),"bishop.half");
    s.r_bishop_cross_river = as_bool(*get(b,"can_cross_river","rev.b"),"bishop.river");
    if (as_str(*get(b,"step","rev.b"),"bishop.step") != "diagonal_2") fail("bishop step");
    s.fake_advisor_palace = as_bool(*get(r,"fake_advisor_restricted_to_palace","rev"),"fakeA");
    s.fake_bishop_half = as_bool(*get(r,"fake_bishop_restricted_to_own_half","rev"),"fakeB");
    if (!s.r_advisor_palace_relaxed || !s.r_bishop_half_relaxed || !s.r_bishop_cross_river)
      fail("revealed advisor/bishop must be area-relaxed (E3)");
    if (!s.r_bishop_eye || !s.fake_advisor_palace || !s.fake_bishop_half)
      fail("bishop eye and fake A/B restrictions must hold (E3)");
  }
  {
    const Node& c = *get(root, "capture_visibility", "");
    check_exact_keys(c, {"policy","allowed","revealed_capture_is_public",
        "mover_reveal_is_public"}, "capture_visibility");
    std::string pol = as_str(*get(c,"policy","cap"),"policy");
    s.policy = capture_policy_from_str(pol);
    s.allowed_policy = as_strlist(*get(c,"allowed","cap"),"allowed");
    bool allowed=false; for (auto& a:s.allowed_policy) if (a==pol) allowed=true;
    if (!allowed) fail("policy not in allowed");
    if (mistboard && (s.policy != CapturePolicy::CAPTURER_ONLY ||
                     s.allowed_policy != std::vector<std::string>{"capturer_only"}))
      fail("only the capturer sees the captured Mistboard dark piece");
    s.revealed_capture_public = as_bool(*get(c,"revealed_capture_is_public","cap"),"revcap");
    s.mover_reveal_public = as_bool(*get(c,"mover_reveal_is_public","cap"),"moverrev");
    if (!s.revealed_capture_public || !s.mover_reveal_public) fail("public reveal/capture");
  }
  {
    const Node& m = *get(root, "movement", "");
    check_exact_keys(m, {"standard_xiangqi","rook","knight","cannon","bishop","advisor",
        "king","pawn"}, "movement");
    if (!as_bool(*get(m,"standard_xiangqi","movement"),"stdxq")) fail("standard xiangqi");
    s.rook_can_jump = as_bool(*get(*get(m,"rook","mv"),"can_jump","rook"),"rook.jump");
    s.knight_leg = as_bool(*get(*get(m,"knight","mv"),"blocked_by_leg","knight"),"knight.leg");
    const Node& cn = *get(m,"cannon","mv");
    s.cannon_screen = as_bool(*get(cn,"capture_requires_exactly_one_screen","cannon"),"cannon.screen");
    s.bishop_eye = as_bool(*get(*get(m,"bishop","mv"),"blocked_by_eye","bishop"),"bishop.eye");
    const Node& pa = *get(m,"pawn","mv");
    s.pawn_forward_before = as_bool(*get(pa,"forward_only_before_river","pawn"),"pawn.fwd");
    s.pawn_sideways_after = as_bool(*get(pa,"forward_or_sideways_after_river","pawn"),"pawn.side");
    s.pawn_never_back = as_bool(*get(pa,"never_backward","pawn"),"pawn.back");
    if (s.rook_can_jump) fail("rook cannot jump");
    if (!s.knight_leg||!s.cannon_screen||!s.bishop_eye) fail("knight/cannon/bishop flags");
    if (!s.pawn_forward_before||!s.pawn_sideways_after||!s.pawn_never_back) fail("pawn flags");
  }
  {
    const Node& c = *get(root, "check_rules", "");
    check_exact_keys(c, {"check_only_from_revealed","dark_pieces_cannot_check",
        "must_respond_to_check","checkmate_ends_game","stalemate_ends_game",
        "stalemate_result","flying_general"}, "check_rules");
    s.check_only_revealed = as_bool(*get(c,"check_only_from_revealed","check"),"cor");
    s.dark_cannot_check = as_bool(*get(c,"dark_pieces_cannot_check","check"),"dcc");
    s.must_respond = as_bool(*get(c,"must_respond_to_check","check"),"must");
    s.checkmate_ends = as_bool(*get(c,"checkmate_ends_game","check"),"mate");
    s.stalemate_ends = as_bool(*get(c,"stalemate_ends_game","check"),"stale");
    s.stalemate_result = as_str(*get(c,"stalemate_result","check"),"staleres");
    const Node& f = *get(c,"flying_general","check");
    s.flying_enabled = as_bool(*get(f,"enabled","fly"),"fly.en");
    s.both_kings_revealed = as_bool(*get(f,"both_kings_always_revealed","fly"),"fly.rev");
    s.flying_dark_blocks = as_bool(*get(f,"any_piece_blocks_including_dark","fly"),"fly.dark");
    s.flying_result = as_str(*get(f,"violation_result","fly"),"fly.res");
    if (s.check_only_revealed == mistboard || s.dark_cannot_check == mistboard || !s.must_respond || !s.checkmate_ends ||
        !s.stalemate_ends) fail("check rule flags");
    if (!s.flying_enabled||!s.flying_dark_blocks) fail("flying general flags");
    if (mistboard && (s.stalemate_result != "loss_for_side_to_move" || !s.both_kings_revealed ||
                      s.flying_result != "illegal_move"))
      fail("Mistboard requires revealed kings, stalemate loss and no facing kings");
  }
  {
    const Node& t = *get(root, "terminal_order", "");
    if (t.kind != Node::LIST) fail("terminal_order list");
    for (const Node& it : t.list)
      s.terminal_order.emplace_back(as_int(*get(it,"rank","term"),"term.rank"),
                                   as_str(*get(it,"test","term"),"term.test"));
    const std::vector<std::string> tests = mistboard
        ? std::vector<std::string>{"king_captured","checkmate","stalemate","repetition","natural_limit"}
        : std::vector<std::string>{"king_captured","checkmate","stalemate","mutual_perpetual","repetition","insufficient_material","natural_limit","move_limit"};
    const std::vector<std::string> results = mistboard
        ? std::vector<std::string>{"win_for_capturer","win_for_checkmating_player","loss_for_side_to_move","adjudicate_cycle","draw"}
        : std::vector<std::string>{"win_for_capturer","win_for_checkmating_player","loss_for_side_to_move","draw","draw","draw","draw","draw"};
    if(s.terminal_order.size()!=tests.size())fail("wrong number of terminal rules");
    for(size_t i=0;i<tests.size();++i){
      check_exact_keys(t.list[i],{"rank","test","result"},"terminal_order");
      if(s.terminal_order[i].first!=int(i+1) || s.terminal_order[i].second!=tests[i] ||
         as_str(*get(t.list[i],"result","term"),"term.result")!=results[i])
        fail("unsupported terminal order/result; execution order is fixed");
    }
  }
  if (mistboard) {
    read_mistboard_limits(root, s);
  } else {
    read_tiantian_limits(root, s);
  }
  {
    const Node& r = *get(root, "rng", "");
    std::string seed = as_str(*get(r,"default_game_seed","rng"),"seed");
    s.default_seed = std::stoull(seed, nullptr, 0);
    s.require_deterministic_seed = as_bool(*get(r,"require_deterministic_seed","rng"),"det");
    const Node& a = *get(root, "anti_cheat", "");
    s.ac_truth_only = as_bool(*get(a,"truth_only_in_true_state","ac"),"ac1");
    s.ac_obs_no_ref = as_bool(*get(a,"observation_no_truth_reference","ac"),"ac2");
    s.ac_belief_no_hidden = as_bool(*get(a,"belief_no_hidden_identity_access","ac"),"ac3");
    s.ac_sampler_no_truth = as_bool(*get(a,"sampler_no_truth_access","ac"),"ac4");
    s.ac_no_global = as_bool(*get(a,"no_global_hidden_identity","ac"),"ac5");
    s.ac_iface_sep = as_bool(*get(a,"production_debug_interface_separation","ac"),"ac6");
    if (!(s.ac_truth_only&&s.ac_obs_no_ref&&s.ac_belief_no_hidden&&s.ac_sampler_no_truth&&
          s.ac_no_global&&s.ac_iface_sep)) fail("anti_cheat flags must all be true");
  }
  return s;
}

Node parse_text(const std::string& text) {
  std::vector<Line> lines;
  std::istringstream in(text);
  std::string raw;
  while (std::getline(in, raw)) {
    std::string l = strip_comment(raw);
    // 去掉行首空白算缩进（仅空格）
    int indent = 0;
    size_t k = 0;
    while (k < l.size() && l[k] == ' ') { ++indent; ++k; }
    std::string body = trim(l.substr(k));
    if (body.empty()) continue;
    if (body[0] == '\t') fail("tabs not allowed in rulespec indentation");
    lines.push_back({indent, body});
  }
  if (lines.empty()) fail("empty rulespec");
  size_t i = 0;
  Node root = parse_block(lines, i, lines[0].indent);
  if (i != lines.size()) fail("unparsed trailing lines near: " + lines[i].text);
  return root;
}

}  // namespace

RuleSpec load_rulespec_string(const std::string& text) {
  return build(parse_text(text));
}
RuleSpec load_rulespec_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open " + path);
  std::ostringstream ss; ss << f.rdbuf();
  RuleSpec s = load_rulespec_string(ss.str());
  return s;
}

}  // namespace jieqi
