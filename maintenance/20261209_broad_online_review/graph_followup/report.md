# Graph transposition、回传与horizon：定向补查

2026-12-09。此处补“图搜索自身的统计合同”，不恢复任何实验。已有arXiv标题检索共7项，收取前6项；剩余1项未取，不把该查询称为完整检索。正文补读两篇，CrazyAra定向读2个源码文件；这是窄缺口补查。

## 可直接借鉴的结论

**共享节点的“状态相同”必须同时保证价值目标相同；图能缓存和复用，不会自动消除旧父边统计、剩余深度混合或不完整信息条件不同。** 建议把图的数值一致性，与私有信息条件合法性分成两项验证。下面文献只提供前者的参考。

### 1. Monte-Carlo Graph Search for AlphaZero

[2012.11045v1正文](https://arxiv.org/html/2012.11045v1)。实际检查§4、算法1/2、§4.1—4.3及前置说明。原文以chess/crazyhouse的完整Markov状态为基础，把步数计入transposition key，使每条边向前推进、构成DAG。**并不是任意有环信息图直接套同一回传。** §4.3明确承认历史型NN输入可能与Markov状态复用不完全一致，作者在其实验中未见重大问题，不等于证明所有历史省略安全。

原文区分节点值/访问与入边Q/访问：只更新走过的路径，可能使另一个父边保留旧Q，但选择时却使用共享子树的新信息；更新全部祖先则成本和副作用大。其解法是保持节点与入边的冗余统计，检测transposition边值与目标节点值的差，必要时回传有界的纠正值，不新增NN评估。**这是多父节点“旧边与新子树不一致”的工程参考，不是actor信息图可任意直接取负或共享条件价值的证明。** 论文实验收益也不能外推揭棋的一秒预算。

### 2. Graph-Based Stochastic Power-UCT

[2609.19956v2正文](https://arxiv.org/html/2609.19956v2)，2026-11-24版本，预印本；实际检查§3.1—3.2、§4相关定义/定理与Appendix A条件、D.2部分证明。不是本轮独立验证过所有证明的既定结论。

本文研究**单智能体折扣MDP**。核心索引 `(state,depth)` 将物理环境的循环展开为固定horizon的DAG；相同物理状态在不同剩余horizon保持独立价值目标。作者在明确参数及条件下给出根对有限horizon、指定边界evaluator目标的 `O(n^-1/2)` 误差界，**不是直接收敛到真实无限深最优值**。

关键条件含：`0<=gamma<1`、有限horizon/行动数/后继支持、有界非负奖励，以及固定state-depth-action查询的fresh i.i.d.条件模拟器。内部自适应估计不是简单假设独立；证明专门处理其全局访问计数和被选择的孩子误差。该估计器与探索bonus也不是我们现有PUCT的直接同名替代。

Full-state变体把不同depth合并，论文给出可能残留的cross-depth偏差；adaptive-horizon变体额外要求偏差项和随horizon增长的估计项都消失。**“预算大一些/深搜一些”本身不满足这个消失条件。** 对本项目可借鉴的是：审计每个共享节点是否混合了剩余深度、截断边界、不同NN输入或不同私有条件；不能把MDP收敛保证移植给双方私有信息、双方策略都在变化的actor图。

### 3. CrazyAra定向源码

仓库[QueensGambit/CrazyAra](https://github.com/QueensGambit/CrazyAra)，记录HEAD `bb3b5b65ba16200f743d68e3bb4da465732bc4ea`。

- 固定commit的[node.cpp](https://github.com/QueensGambit/CrazyAra/blob/bb3b5b65ba16200f743d68e3bb4da465732bc4ea/engine/src/node.cpp)已取到：`get_transposition_backup_value` 使用 `clamp(visits*(target-old)+target,LOSS,WIN)`；`is_transposition_verified` 检查NN结果可用、plies-from-null相同及当前无重复。这说明生产工程实现确实有单独的transposition纠正与复用前置检查。只看该文件不能证明全部循环/重复规则处理完备。
- [searchthread.cpp的master地址](https://github.com/QueensGambit/CrazyAra/blob/master/engine/src/searchthread.cpp)已取到：`nextNode->is_transposition()` 分支计算边的transposition Q，达到差异阈值时创建纠正回传，其他情况下继续下行；新节点、transposition、collision分别管理轨迹/批量回传。所阅是mutable master，确切证据为本地快照SHA `fabdb0fdbfccd2bebf247daf53604b6ce468f43a30a26f4b269cf4730cd2d8ec`。固定commit重取超时，不能声称它与上述HEAD逐字一致。

不将原论文公式/代码差异不经核对就复制进本项目；必须遵守本实现的Q朝向、虚拟损失、节点/边计数定义。本文中的“information leak”指图统计信息未传播，不等同于不完全信息博弈中的私有事实泄漏。

## 对本项目的具体审计入口

1. 用菱形DAG制造两个父节点共用孩子，固定全部叶值，检查通过一侧更新后另一侧Q何时变；显式量化缓存版本、依赖失效或延迟修正。本轮不启动该测试。
2. 用同物理状态不同剩余深度/边界值的极小循环例子，比较depth-key图与full-state图，分开horizon误差与共享统计误差。
3. 另做私有信息toy：共享actor策略可以合理，父条件价值却未必相同。增加depth不能修复这个条件问题，CrazyAra的Markov完整状态依据也不能替代它。

来源与原始字节在`sources.json`、`receipts.json`、`followup_receipt.json`、`code_receipt.json`；成功、超时与mutable版本均明确记录。未启动项目搜索、训练或GPU工作。
