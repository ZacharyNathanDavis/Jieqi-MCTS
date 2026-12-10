"""Build isolated, opt-in CPU attribution probes; never change production files."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "search/experiments/cpu_search_audit_20261118"
SRC = ROOT / "search/source"
OBJECTS = ROOT / "search/formal_build_tensorrt_20261118"
BASELINE_SNAPSHOT = ROOT / "search/experiments/cpu_search_123_20261118/source_before/search/source"


def baseline_source(path):
    """Keep the original audit reproducible after its changes reach production."""
    snapshot = BASELINE_SNAPSHOT / path.relative_to(SRC)
    return (snapshot if snapshot.exists() else path).read_text(encoding="utf-8")

HEADER = r'''
#pragma once
#include <array>
#include <chrono>
#include <cstdio>
namespace cpu_audit {
enum Id { DecisionId, Run, Prepare, Observe, Belief, Key, Select, RecursiveQ,
          Invalidate, Queue, GetNode, Apply, Terminal, Movegen, Chase, Perpetual,
          PublicHash, Tensor, Network, Backup, Count };
inline constexpr const char* names[] = {"decision_other", "run_other", "prepare_wall",
 "observation", "belief", "info_key", "selection_other", "recursive_q",
 "q_invalidation", "queue_other", "get_node", "apply_other", "terminal_other",
 "movegen", "chase", "perpetual_other", "public_hash", "tensor", "network_host_and_gpu", "backup"};
using Clock = std::chrono::steady_clock;
struct Scope;
struct State {
 bool active = false;
 Scope* parent = nullptr;
 std::array<long long, Count> ns{}, calls{};
};
inline thread_local State state;
struct Scope {
 Id id; Scope* parent = nullptr; Clock::time_point started{};
 long long children = 0; bool active;
 explicit Scope(Id i): id(i), active(state.active) {
   if (!active) return;
   parent = state.parent; state.parent = this; started = Clock::now();
 }
 ~Scope() {
   if (!active) return;
   const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-started).count();
   state.ns[id] += ns-children; ++state.calls[id];
   if (parent) parent->children += ns;
   state.parent = parent;
 }
};
struct Decision {
 Clock::time_point started;
 Decision() { state = State{}; state.active = true; started = Clock::now(); }
 ~Decision() {
   const auto total = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-started).count();
   state.active = false;
   std::fprintf(stderr, "cpuaudit total_ns=%lld", static_cast<long long>(total));
   for (int i=0; i<Count; ++i)
     std::fprintf(stderr, " %s_ns=%lld %s_calls=%lld", names[i], state.ns[i], names[i], state.calls[i]);
   std::fprintf(stderr, "\n");
 }
};
}
'''


def replace(text, old, new, count=1):
    if text.count(old) != count:
        raise RuntimeError(f"expected {count} occurrences: {old[:100]!r}; found {text.count(old)}")
    return text.replace(old, new)


def scope(text, signature, category):
    return replace(text, signature, signature + f"\n    cpu_audit::Scope audit_scope(cpu_audit::{category});")


def absolute_includes(text, original):
    def fix(m):
        path = (original.parent / m[1]).resolve()
        return '#include "' + path.as_posix() + '"'
    return re.sub(r'^#include "([^"]+)"', fix, text, flags=re.M)


def build_profile():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cpu_audit.h").write_text(HEADER, encoding="utf-8")
    changes = {}
    p = SRC / "engine/is_mcts.cpp"
    s = baseline_source(p)
    # Only the graph implementation's run, not the legacy implementation.
    start = s.index("class GraphChanceImpl {")
    a, b = s[:start], s[start:]
    b = scope(b, "  std::vector<ActionStat> run(const TrueState& real, Player us, uint64_t key) {", "Run")
    b = replace(b, "      prepare_pool.run(batch_count, [&](size_t offset) {", "      { cpu_audit::Scope prepare_scope(cpu_audit::Prepare);\n      prepare_pool.run(batch_count, [&](size_t offset) {")
    b = replace(b, "      for (const auto& sample : prepared)", "      }\n      for (const auto& sample : prepared)")
    b = scope(b, "  void invalidate_recursive_q(const std::vector<GraphNode*>& changed) {", "Invalidate")
    b = scope(b, "                  int sampled_terminal_plies = 0) {", "Queue")
    b = scope(b, "  GraphNode* get_node(uint64_t key, Player side) {", "GetNode")
    b = scope(b, "  double recursive_node_value(GraphNode* node) {", "RecursiveQ")
    b = scope(b, "  GraphEdge* puct_descend(GraphNode& node, const std::vector<Move>& legal) {", "RecursiveQ")
    b = scope(b, "                     float leaf_value) {", "Backup")
    b = replace(b, "        auto nn_begin = std::chrono::steady_clock::now();", "        cpu_audit::Scope nn_scope(cpu_audit::Network);\n        auto nn_begin = std::chrono::steady_clock::now();")
    # A lambda avoids depending on the evaluator's concrete prediction type.
    b = replace(b, "      auto predictions = eval_.PredictJointBatch({input});", "      auto predictions = [&] { cpu_audit::Scope nn_scope(cpu_audit::Network);\n        return eval_.PredictJointBatch({input}); }();")
    s = a + b
    s = scope(s, "uint64_t graph_info_key(const Observation& obs, const BeliefState& belief) {", "Key")
    s = replace(s, "  std::vector<ActionStat> stats;\n  if (cfg_.graph_chance) {", "  cpu_audit::Decision audit_decision;\n  cpu_audit::Scope decision_scope(cpu_audit::DecisionId);\n  std::fprintf(stderr, \"cpusize pending=%zu node=%zu edge=%zu state=%zu\\n\", sizeof(PendingGraphLeaf), sizeof(GraphNode), sizeof(GraphEdge), sizeof(TrueState));\n  std::vector<ActionStat> stats;\n  if (cfg_.graph_chance) {")
    changes[p] = s
    signatures = {
        "core/game.cpp": [
            ("bool TrueState::apply(const Move& m, bool evaluate_terminal) {", "Apply"),
            ("void TrueState::reevaluate_terminal() {", "Terminal"),
            ("uint64_t TrueState::compute_public_hash() const {", "PublicHash")],
        "core/movegen.cpp": [("                                                const RuleContext* ctx) const {", "Movegen")],
        "information/observation.cpp": [("Observation build_observation(const TrueState& s, Player viewer) {", "Observe")],
        "information/belief_state.cpp": [("BeliefState build_belief(const Rules& r, const Observation& obs) {", "Belief")],
        "engine/network_input_v2.cpp": [],
    }
    for name, pairs in signatures.items():
        original = SRC / name
        text = baseline_source(original)
        for sig, category in pairs:
            text = scope(text, sig, category)
        if pairs:
            changes[original] = text
    # Whole chase and perpetual helpers are separated from general apply cost.
    original = SRC / "core/rules.cpp"
    text = original.read_text(encoding="utf-8")
    for func, category in [("detect_chase", "Chase"), ("perpetual_forbidden", "Perpetual")]:
        match = re.search(r"bool Rules::" + func + r"\([^\{]+\{", text)
        if not match:
            raise RuntimeError(func)
        text = scope(text, match[0], category)
    changes[original] = text
    inputs = []
    for original, text in changes.items():
        relative = original.relative_to(SRC)
        file = OUT / "profile_sources" / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text('#include "' + (OUT / 'cpu_audit.h').as_posix() + '"\n' + absolute_includes(text, original), encoding="utf-8")
        inputs.append((relative.parts[0] + "_" + relative.stem, file))
    make_build("profile", inputs)


def make_build(name, inputs):
    output = OUT / name
    output.mkdir(exist_ok=True)
    flags = '/std:c++20 /EHsc /O2 /utf-8 /W3 /nologo '
    flags += ' '.join('/I "' + str(SRC / d) + '"' for d in ['core', 'engine', 'information', 'vendor'])
    flags += ' /I "' + str(ROOT / 'search/third_party/onnxruntime/include') + '"'
    cmd = ['@echo off', 'setlocal', 'call "C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul', 'if errorlevel 1 exit /b 1']
    replaced = {obj for obj, _ in inputs}
    for obj, file in inputs:
        cmd.append(f'cl {flags} /c "{file}" /Fo:"{output / (obj + ".obj")}" || exit /b 1')
    objects = [output / (p.stem + '.obj') if p.stem in replaced else p for p in OBJECTS.glob('*.obj') if p.stem.startswith(('core_', 'engine_', 'information_'))]
    objects.append(OBJECTS / 'uci.obj')
    objects += [ROOT / 'search/third_party/abj_rule_reference' / (n + '.obj') for n in ['bitboard', 'position', 'movegen', 'uci_minimal']]
    objects.append(ROOT / 'search/third_party/onnxruntime/lib/onnxruntime_cuda.lib')
    cmd.append('cl /nologo ' + ' '.join('"' + str(p) + '"' for p in objects) + f' /Fe:"{output / "jieqi_root_policy.exe"}" || exit /b 1')
    script = output / 'build.cmd'
    script.write_text('\n'.join(cmd) + '\n', encoding='utf-8')
    result = subprocess.run(['cmd', '/c', str(script)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (output / 'build.log').write_bytes(result.stdout)
    if result.returncode:
        print(result.stdout.decode('utf-8', errors='replace'))
        raise RuntimeError(f'build failed {name}')
    print('built', name, flush=True)
    # Keep ORT beside the executable: Windows can otherwise resolve an older
    # onnxruntime.dll from the Python distribution before the task PATH.
    for dll in (ROOT / 'search/production_v2_20261114').glob('*.dll'):
        target = output / dll.name
        if not target.exists():
            os.link(dll, target)


def build_candidates():
    graph = baseline_source(SRC / 'engine/is_mcts.cpp')
    game = baseline_source(SRC / 'core/game.cpp')
    terminal_old = '''  MoveGenerator gen(*rules_);
  std::vector<Move> legal = gen.generate_legal(board_, cur_, &ctx_);
  finalize_terminal_from_legal(!legal.empty());'''
    terminal_new = '''  // Terminal detection only needs existence. Retain the exact same
  // pseudo-move order, legality predicate, rule context and terminal priority.
  bool found = false;
  for (int row = 0; row < ROWS && !found; ++row) {
    for (int col = 0; col < COLS && !found; ++col) {
      const Position from(row, col);
      const Piece* piece = board_.get(from);
      if (!piece || piece->owner != cur_) continue;
      for (Position to : rules_->piece_pseudo(board_, from)) {
        if (rules_->legal(board_, Move(from, to), cur_, &ctx_)) {
          found = true;
          break;
        }
      }
    }
  }
  finalize_terminal_from_legal(found);'''
    q_old = '''    auto found = memo.find(node);
    if (found != memo.end()) return found->second;
    if (!stack.insert(node).second) return fallback_node_q(*node);'''
    q_new = '''    auto found = memo.find(node);
    if (found != memo.end()) return found->second;
    // Cached results need neither an allocated stack entry nor a memo entry.
    // Still respect the original cycle fallback if this node is on the stack.
    if (node->recursive_q_cache_valid && stack.find(node) == stack.end()) {
      ++timing_.recursive_q_cache_hits;
      return node->recursive_q_cache;
    }
    if (!stack.insert(node).second) return fallback_node_q(*node);'''
    actor_old = '''          auto info_begin2 = std::chrono::steady_clock::now();
          Observation actor_obs = build_observation(state, state.side_to_move());
          BeliefState actor_belief = build_belief(rules_, actor_obs);
          timing_.info_us += elapsed_us(info_begin2);'''
    for name in ['early_terminal', 'qcache_fast', 'selection_once', 'no_actor', 'combined']:
        g, c = graph, game
        if name in ['early_terminal', 'combined']:
            c = replace(c, terminal_old, terminal_new)
        if name in ['qcache_fast', 'combined']:
            g = replace(g, q_old, q_new)
        if name in ['selection_once', 'combined']:
            g = replace(g, '  bool legal_policy_initialized = false;', '  bool legal_policy_initialized = false;\n  bool policy_edges_initialized = false;')
            g = replace(g, '          for (const Move& m : legal) {\n            auto it = node->edges.find(move_key(m));', '          if (!eval_.network_v2()) for (const Move& m : legal) {\n            auto it = node->edges.find(move_key(m));')
            g = replace(g, '            for (size_t i = 0; i < legal.size(); ++i) {', '            if (!node->policy_edges_initialized) {\n            for (size_t i = 0; i < legal.size(); ++i) {')
            # This first call belongs to the network-v2 branch; the second is legacy.
            target = '            edge = puct_descend(*node, legal);'
            pos = g.index(target, g.index('class GraphChanceImpl'))
            g = g[:pos] + '            node->policy_edges_initialized = true;\n            }\n' + g[pos:]
        if name in ['no_actor', 'combined']:
            g = replace(g, actor_old, '          // No actor belief is consumed here; selection uses cached observer policy.')
            g = replace(g, 'sample_outcome(state, actor_belief, edge->move, rng)', 'sample_outcome(state, edge->move, rng)')
            g = replace(g, 'sample_outcome(state, masked, *dark_quiet_move, outcome_rng)', 'sample_outcome(state, *dark_quiet_move, outcome_rng)')
            g = replace(g, 'sample_outcome(rollout, b, move, random)', 'sample_outcome(rollout, move, random)')
            g = replace(g, '                                  const BeliefState& belief, const Move& move,', '                                  const Move& move,')
            g = replace(g, '    (void)belief;\n', '')
        inputs = []
        for original, text in [(SRC / 'engine/is_mcts.cpp', g), (SRC / 'core/game.cpp', c)]:
            baseline = graph if original.name == 'is_mcts.cpp' else game
            if text == baseline:
                continue
            relative = original.relative_to(SRC)
            file = OUT / (name + '_sources') / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(absolute_includes(text, original), encoding='utf-8')
            inputs.append((relative.parts[0] + '_' + relative.stem, file))
        make_build(name, inputs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidates', action='store_true')
    if parser.parse_args().candidates:
        build_candidates()
    else:
        build_profile()
