#include "belief_mcts.h"
#include "game.h"
#include "is_mcts.h"
#include "onnx_evaluator.h"
#include "rulespec.h"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace jieqi;

Move parse_move(const std::string& text) {
  if (text.size() != 4) throw std::runtime_error("invalid workload move");
  return Move({9 - (text[1] - '0'), text[0] - 'a'}, {9 - (text[3] - '0'), text[2] - 'a'});
}

int main(int argc, char** argv) {
  try {
    if (argc != 9) throw std::runtime_error("usage: feedback_probe model rules workload sims mode movetime flags contracts");
    const std::string mode = argv[5];
    if(mode!="base" && mode!="service" && mode!="immediate" && mode!="pipeline" && mode!="reuse")
      throw std::invalid_argument("research mode");
    const Rules rules = Rules::load(argv[2]);
    const bool cpu=std::getenv("JIEQI_TEST_CPU") && std::string(std::getenv("JIEQI_TEST_CPU"))=="1";
    OnnxEvaluator evaluator(argv[1], 1, !cpu, true, cpu?0:32);
    evaluator.set_io_binding(!cpu);
    evaluator.warmup_joint_batch_shapes(32);
    if (!cpu && !evaluator.tensorrt_active()) throw std::runtime_error("TensorRT unavailable");
    MCTSConfig config;
    config.graph_chance = true;
    config.graph_depth = 16;
    config.graph_recursive_q = true;
    config.graph_contract_checks = std::stoi(argv[8]) != 0;
    config.graph_immediate_backup = mode=="immediate" || mode=="pipeline";
    config.graph_feedback_pipeline = mode=="pipeline";
    config.graph_reuse_evaluated = mode=="reuse";
    config.movetime_ms=std::stoi(argv[6]);
    config.batch_rounds = 32;
    config.worlds = 1;
    config.sims = std::stoi(argv[4]);
    config.temperature = 0.0;
    config.graph_release_policy_logits = true;
    config.graph_fast_q_cache = true;
    config.graph_observer_policy = true;
    config.graph_arena = true;
    const int flags = std::stoi(argv[7]);
    config.graph_history_text_cache = (flags & 1) != 0;
    config.graph_reuse_leaf_material = (flags & 2) != 0;
    if(mode=="pipeline" || mode=="service")evaluator.enable_cross_request_batching(32,0);
    const char* setting=std::getenv("JIEQI_QUALITY_MODE");
    const std::string quality=setting?setting:"off";
    config.graph_quality_diagnostics=quality!="off";
    config.graph_separate_policy_visits=std::getenv("JIEQI_SEPARATE_POLICY_VISITS") && std::string(std::getenv("JIEQI_SEPARATE_POLICY_VISITS"))=="1";
    config.graph_root_halving=std::getenv("JIEQI_ROOT_HALVING") && std::string(std::getenv("JIEQI_ROOT_HALVING"))=="1";
    config.graph_quality_verify=quality=="verify" || quality=="full" || quality=="safeverify" || quality=="safefull";
    config.graph_quality_final=quality=="full" || quality=="final" || quality=="safefull";
    if(quality=="safeverify" || quality=="safefull")config.graph_root_policy_temperature=1.1;
    if(quality=="explore" || quality=="verify" || quality=="full") {
      config.graph_root_policy_temperature=1.1;
      config.graph_quality_fpu_root=0.10;
      config.graph_quality_fpu_inner=0.20;
      config.graph_quality_cpuct_log=0.2;
    }
    if(quality=="flat11")config.graph_root_policy_temperature=1.1;
    if(quality=="flat12")config.graph_root_policy_temperature=1.2;
    if(const char* t=std::getenv("JIEQI_QUALITY_TRACE"))config.graph_quality_trace_every=std::atoi(t);
    IsMctsSearch search(rules, evaluator, config);
    TrueState warmup(rules);
    warmup.init_random(61234567);
    search.choose_move(warmup, warmup.side_to_move(), 9182441);

    std::ifstream workload(argv[3]);
    if (!workload) throw std::runtime_error("missing workload");
    std::cout << std::setprecision(17);
    std::string line;
    int index = 0, previous_game = -1;
    while (std::getline(workload, line)) {
      std::istringstream fields(line);
      int game = -1;
      uint64_t seed = 0, search_seed = 0;
      std::string moves;
      if (!(fields >> game >> seed >> search_seed)) throw std::runtime_error("invalid workload row");
      fields >> moves;
      TrueState state(rules);
      state.init_random(seed);
      std::istringstream sequence(moves);
      std::string move;
      while (std::getline(sequence, move, ','))
        if (!move.empty() && !state.apply_checked(parse_move(move))) throw std::runtime_error("illegal history");
      if (state.result() != GameResult::ONGOING) throw std::runtime_error("terminal workload position");
      // Both observers may share raw NN predictions only when all input bytes
      // match. Per-game clearing prevents stale data from another game/run.
      if (game != previous_game) search.clear_graph_context();
      previous_game = game;

      const uint64_t calls_before = evaluator.network_calls();
      std::vector<ActionStat> actions;
      const auto started = std::chrono::steady_clock::now();
      const Move chosen = search.choose_move(state, state.side_to_move(), search_seed, &actions);
      const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - started).count();
      const auto timing = search.last_graph_timing();

      if (!config.movetime_ms && timing.simulations != static_cast<uint64_t>(config.sims)) throw std::runtime_error("simulation budget mismatch");
      std::cout << "{\"index\":" << index << ",\"game\":" << game << ",\"ply\":" << state.ply()
                << ",\"search_seed\":" << search_seed << ",\"bestmove\":\"" << chosen.uci()
                << "\",\"elapsed_us\":" << elapsed << ",\"simulations\":" << timing.simulations
                << ",\"nn_evals\":" << search.last_nn_evals() << ",\"physical_calls\":" << evaluator.network_calls() - calls_before
                << ",\"reused_nodes\":" << timing.reused_nodes
                << ",\"reused_predictions\":" << timing.reused_predictions
                << ",\"discarded_visits\":" << timing.reused_root_visits_discarded
                << ",\"reuse_prepare_us\":" << timing.reuse_prepare_us
                << ",\"node_creates\":" << timing.node_creates
                << ",\"terminal_leaves\":" << timing.terminal_leaves
                << ",\"transposition_stops\":" << timing.transposition_stops
                << ",\"immediate_backups\":" << timing.immediate_backups
                << ",\"feedback_submissions\":" << timing.feedback_submissions
                << ",\"feedback_early\":" << timing.feedback_early
                << ",\"feedback_wait_us\":" << timing.feedback_wait_us
                << ",\"feedback_peak_pending\":" << timing.feedback_peak_pending
                << ",\"quality_audit_us\":" << timing.quality_audit_us
                << ",\"quality_checkpoints\":" << timing.quality_checkpoints
                << ",\"verification_simulations\":" << timing.quality_verification_simulations
                << ",\"reply_checks\":" << timing.quality_reply_checks
                << ",\"original_key\":" << timing.quality_original_move
                << ",\"final_key\":" << timing.quality_final_move
                << ",\"roots\":[";
      for (size_t i = 0; i < actions.size(); ++i) {
        if (i) std::cout << ',';
        const auto& action = actions[i];
        std::cout << "{\"move\":\"" << action.move.uci() << "\",\"visits\":" << action.visits
                  << ",\"mean\":" << action.mean << ",\"score\":" << action.score
                  << ",\"prior_raw\":" << action.quality_prior_raw << ",\"prior\":" << action.quality_prior_used
                  << ",\"radius\":" << action.quality_radius << ",\"ess\":" << action.quality_support
                  << ",\"source_count\":" << action.quality_sources
                  << ",\"nn_mass\":" << action.quality_nn_mass << ",\"terminal_mass\":" << action.quality_terminal_mass
                  << ",\"unresolved\":" << action.quality_unresolved_mass << ",\"chance_se\":" << action.quality_chance_se
                  << ",\"attributed_mean\":" << action.quality_attributed_mean << ",\"coherent\":" << (action.quality_coherent?"true":"false")
                  << ",\"child_u\":" << action.quality_child_u << ",\"distribution_stddev\":" << action.quality_distribution_stddev
                  << ",\"new_evals\":" << action.quality_evaluations << ",\"unique_evals\":" << action.quality_unique_evaluations
                  << ",\"transpositions\":" << action.quality_transpositions << ",\"verified\":" << action.quality_verified
                  << ",\"replies\":[";
        for(size_t j=0;j<action.opponent_replies.size();++j){const auto& reply=action.opponent_replies[j];
          if(j)std::cout<<',';std::cout<<"{\"move\":\""<<reply.move.uci()<<"\",\"samples\":"<<reply.samples<<'}';}
        std::cout<<"]}";
      }
      std::cout << "]}\n" << std::flush;
      ++index;
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "live_cache_probe failed: " << error.what() << '\n';
    return 1;
  }
}
