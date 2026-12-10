#include <iostream>
#include <string>

#include "C:/Users/64907/Desktop/新建文件夹 (14)/揭棋_第二组网络与搜索_20261019/maintenance/20261128_root_halving/source/core/rules.h"
#include "C:/Users/64907/Desktop/新建文件夹 (14)/揭棋_第二组网络与搜索_20261019/maintenance/20261128_root_halving/source/engine/onnx_evaluator.h"

namespace jieqi {
bool graph_chance_core_tests(const Rules& rules, OnnxEvaluator& evaluator,
                             std::string* error);
}

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: graph_chance_unit <model.onnx> <rulespec.yaml>\n";
    return 2;
  }
  try {
    jieqi::Rules rules = jieqi::Rules::load(argv[2]);
    jieqi::OnnxEvaluator evaluator(argv[1], 1, false);
    std::string error;
    if (!jieqi::graph_chance_core_tests(rules, evaluator, &error)) {
      std::cerr << error << '\n';
      return 1;
    }
    std::cout << "PASS graph-chance core contracts\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "graph unit test startup: " << ex.what() << '\n';
    return 1;
  }
}
