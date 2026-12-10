# 网络与搜索：扩大联网研究后的判断

2026-12-09。接续[24项问题交接](../20261208_network_search_handoff/问题清单与联网研究交接.md)。本轮查论文原文、GitHub源码、作者讨论和官方后端文档，横向比较适用前提、反证及本项目已有实验；没有启动训练、GPU测试、引擎搜索、对砍或已停止的并行/融合工作。冻结基线仍以 `BASELINE.json` 为准。

**当前最有证据的方向是训练目标对部署P/V的干扰与旧技能保持；最需要先证明正确的是不同私有信息条件下共享价值的回传；最适合小成本筛查的是FPU和探索尺度。没有发现可直接保证一秒揭棋更强的现成算法。**

这不是“暗子头不准”一个原因。可用下面的链条组织诊断，但不能把整条链当作已经完成因果证明：

`监督来源/目标与旧能力变化 → P/V误差及低先验 → 一秒内反击发现与复核 → 机会/图价值传播 → 最终推荐`

后端吞吐与反馈延迟作用于整条链；若信息条件或目标语义不对，更快只能更快地产生同类偏差。

## 检索范围和可信度

| 分支 | 实际覆盖 | 阅读层级和边界 |
|---|---|---|
| [私有信息与价值回传](info_mcts/report.md) | ISMCTS、RIS-MCTS、POMCP/POMCPOW、CFR/MCCFR/VR-MCCFR、DeepStack、ReBeL、安全子博弈；16来源条目 | 10篇核心+1篇应用正文相关段落；5仓库中2源码、3 README；没有假称逐页读完附录 |
| [反击发现与根部推荐](search_selection/report.md) | FPU、simple regret、Asymmetric MCTS、Gumbel、Anytime SH、BAI、Implicit Minimax、Go-Exploit、lookahead pathology | 8篇论文相关全文、5个实现、1作者讨论；同项目来源有重叠，不是14份独立验证；Gumbel原论文未取到全文，机制依固定代码 |
| [训练目标与遗忘](training_research/report.md) | KataGo/Lc0、PPG、CLEAR、蒸馏/LwF、PCGrad/GradNorm/CAGrad及反证、HL-Gauss、PopArt、EfficientZero/ReZero | 15来源族；12篇正文，AlphaZero只元数据/摘要，GradNorm只摘要/第三方README，Lc0独立代码族；6仓库条目访问深度不同 |
| [后端与融合](backend/report.md) | FlashAttention、xFormers、FlexAttention、cuDNN、CUTLASS、KataGo、Lc0、TensorRT、ORT、cutechess | 10工程来源族，具名代码/文档/README；GitHub四组issue取回10/8/9/10条，只作发现线索 |
| [图搜索补查](graph_followup/report.md) | CrazyAra / Monte-Carlo Graph Search、随机图搜索与horizon | 两篇正文相关段落、CrazyAra两个源码文件及README；与信息集理论分开 |

检索跨GitHub repository/issue发现、官方raw/codeload、arXiv、OpenAlex、Crossref、Semantic Scholar。公开API限额、429、404、超时、验证页和重定向均留存；没有把失败等同“没有论文”。不把同一论文PDF/HTML/仓库重复计为理论成果。各分支 `sources.json` 保存URL、版本、阅读层级和适用边界；响应收据/原始字节用于复查。

这是扩大的专题调查，**尚非系统综述、没有穷尽GitHub，也没有完成所有最新论文的追踪**。计数不是质量保证；下面每条判断都需看其具体来源和本地反证。

## 1. 训练先拆接线，再谈复杂多任务优化

本地已确认 `refutation_policy` 对部署主策略 `o['policy']` 做CE，而非独立输出。完整10k步A/B仅关此项，根策略top1约+0.774个百分点，但根V MSE约差0.20%、WDL略差；它支持存在权衡，不支持“关闭即可修复所有估值”。

[KataGo辅助策略](https://github.com/lightvector/KataGo/blob/809189164a53404c506b44eeff2401046c8a5b6d/python/katago/train/metrics_pytorch.py)使用独立player/opponent输出通道。外部代码提供了一个更清楚的机制对照：直接争同一logits，与经共享主干间接干扰，是两件事。

建议先研究四臂：当前接线、关闭refutation、独立refutation头、独立头且阻断该任务对主干梯度。对照C/A定位输出竞争，D/C定位主干影响；D有效训练量变化必须报告。使用共同P/V指标和共同15项损失，不能拿不同定义的综合loss判断优劣。

[PCGrad](https://arxiv.org/html/2001.06782)、[CAGrad](https://arxiv.org/html/2110.14048)可以后置，但[多任务优化反证](https://arxiv.org/html/2209.11379)要求先把普通权重、学习率、衰减调好。梯度夹角不等于长期负迁移证明，梯度手术也修不了标签/视角错误。

**判据：** 独立输出是否恢复主策略且保持有价值的辅助学习？仅改善训练loss、没有改善持出根动作排序和同预算表现，则该方案不成立。

## 2. 旧技能保持与标签覆盖，比继续堆同类行更值得优先查

015好着先验旧3.746%→第2轮0.655%，去新增readout仍约0.694%；主干/原头交叉干预提示表征变化有作用。当前没有旧自弈回放或旧P/V锚定。已有45,191局与约6,061万行并不代表同等数量的独立局面；8局审计只有25/556根有多个安全有限候选Q，这个比例不能外推全量。

[CLEAR](https://arxiv.org/html/1811.11682)、[LwF](https://arxiv.org/html/1606.09282)、[PPG](https://proceedings.mlr.press/v139/cobbe21a.html)支持将旧分布覆盖、输出保持、辅助阶段隔离分开研究。只在新ABJ分布蒸馏旧网络，可能根本没覆盖旧技能；只回放旧数据也可能因目标定义变化而漂移。锚定旧网同时可能保留旧错误，权重不能凭直觉固定。

下一项应是“旧新混合回放 × 冻结P/V锚定”的受控对照，保留旧/新两个持出分布。小子集再分析优先补候选覆盖与新旧分歧，保存原标签；参照[KataGo自弈target重分析](https://github.com/lightvector/KataGo/blob/809189164a53404c506b44eeff2401046c8a5b6d/cpp/program/play.cpp)，避免只挑事后翻出强子或赢棋的幸运样本。

浅层标签并非已定罪：7训/1验删除depth0反使根V变差的反证保留。先给value标记teacher、预算、root/leaf、信息条件与终局来源，再区分“换loss”和“换目标”。sigmoid实数下可逆，问题是效用差距压缩、MSE梯度及有限精度；BCE/分类头不会自动使教师cp成为校准胜率。

## 3. 私有信息价值回传：优先做能证伪的小树，不直接重写整引擎

设红方不知道X、黑方私下知道X。同一固定合法策略下，红方 `E[G|I_R]` 与黑方 `E[-G|I_B]` 条件不同，不能直接逐点互取负；但在一致隐藏世界用真实终局G回传并取负完全合法。需要查的是“读到的这个共享值究竟条件于谁的信息”，不是否定零和收益符号。

[ISMCTS原文](https://doi.org/10.1109/TCIAIG.2012.2200894)本身没有声称解决全部non-locality；[RIS-MCTS](https://arxiv.org/html/1902.06075v2)明确承认重定式后不可能世界的结果可能污染根。因此“每到对手就重新抽库存”不能作为安全修补。

[DeepStack](https://arxiv.org/html/1701.01724v3)与[ReBeL](https://arxiv.org/html/2007.13544v2)强调range/public belief、私有信息状态价值向量和求解条件。它们不是现成的廉价标量V替换方案；官方ReBeL只发布Liar’s Dice代码。[POMCP](https://proceedings.neurips.cc/paper_files/paper/2010/file/edfbe1afcf9246bb0d40eb4d8027d90f-Paper.pdf)则是正确belief下单决策者POMDP，不能直接证明双方策略都在改变的揭棋搜索正确。

最小审计：为当前NN-V、recursive-Q、actual-return Q写明观察者、条件分布、策略、reach、剩余深度；在Kuhn/Leduc和仿暗吃小树上，用精确叶值比较一致世界actual-return、当前递归图Q、PIMC、sequence-form高精度解/有限迭代CFR。再换成粗条件叶值，分离语义偏差与网络误差。[OpenSpiel固定实现](https://github.com/google-deepmind/open_spiel/tree/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/algorithms)适合参考。

[CrazyAra图搜索论文](https://arxiv.org/html/2012.11045v1)和[定向代码](https://github.com/QueensGambit/CrazyAra/blob/bb3b5b65ba16200f743d68e3bb4da465732bc4ea/engine/src/node.cpp)另提供一个工程检查：共享孩子更新后，未经过的父边可能仍有旧Q，节点/边计数须分开；原实现用步数构DAG并维护transposition修正。较新[GS-Power-UCT预印本](https://arxiv.org/html/2609.19956v2)用`(state,depth)`分开不同剩余horizon，提醒全状态共享可能混目标。它的收敛条件是单智能体折扣MDP，不能给本项目现有PUCT或私有信息图背书；也不能由文献推断我们旧缓存失效已有bug。

**这是一项最高优先级正确性筛查，不是已发现代码bug，更不是已获准恢复信息集重构。** 19万旧节点Q重算零误差证明了那批算术一致，未证明上述条件目标正确。

## 4. 一秒搜索先查FPU和发现过程，不裸换maxQ

[KataGo作者讨论](https://github.com/lightvector/KataGo/issues/1046#issuecomment-2779212255)解释固定0初始化在整体负值局面可能过度乐观；[联合调cPUCT的要求](https://github.com/lightvector/KataGo/issues/1046#issuecomment-2779224057)同样重要。本项目源码有可选FPU，默认关闭；网页启动参数未启用，其他profile不能据此一概而论。已有raw-NN reduction也不同于KataGo的parent/NN混合。

这给出一个低成本候选：固定0、parent-relative、mixed FPU，区分根/内部并分别联合调cPUCT。按优势/均势/劣势、低先验唯一反击、翻子分层。reduction也可能压制低先验救命着，因此不能只看扩展边数减少。

必须记录Q/N/P时间轨迹、第一次发现强回复的时刻、完成复核时刻、真实边N/共享节点N/在途访问和机会身份覆盖。这样才能区分“没发现”“发现太晚”“发现但没验证”“验证后推荐不佳”。末态高Q仅55次不能单独完成归因。

[mctx固定代码](https://github.com/google-deepmind/mctx/tree/428bfb7e1c931715cd3d74f9c65e9991afd86df8/mctx/_src)比普通halving多missing-Q completion、Q scaling、内部选择和训练target机制；但它最终**仍只在最大访问集合内按Gumbel+logits+transformed-Q选**，唯一maxN必选。MiniZero最终规则又不同，不能概括成所有Gumbel都一样。旧halving3好11差的结果保留，不重包装为新算法。

完整Gumbel列为第二层机制研究，而非首选大改：先用固定小树和离线Q fixture验证缺失组件，别同时改变探索、回传、推荐再解释胜负。[Implicit Minimax](https://arxiv.org/html/1406.0486v4)可借鉴统计Q与启发式双通道，但作者报告了无收益域；若h也来自同一NN偏差，不一定提供互补信息。

## 5. 机会节点要降方差，但严格紧界暂不作为主攻方向

[VR-MCCFR](https://arxiv.org/html/1809.03057v1)的baseline/control-variate无偏性依赖明确的reach和采样修正；PUCT访问不是提议概率。把同世界配对、控制变量、按身份分层分配都叫“降方差”会掩盖目标和成本差别。

现有配对方差下降，但一秒区间太宽；短MCTS更接近参考，仍只有极少动作差值可判别。BAI/FSSS/Star1类保证也有固定树、叶分布或可靠界前提；网络Q±访问数公式没有自动成为真实游戏界。

先处理条件目标与系统性NN偏差，再研究固定策略、固定叶目标的控制变量残差；按 `p_i * sigma_i / sqrt(cost_i)` 分配只在相应固定目标方差模型下成立。所有探测必须计入同一1000ms、总≤10000预算，身份内世界变异也不能漏掉。理论推导和过去实验详见原交接引用，不把这轮文献当新的实测成功。

## 6. 后端有新的dense-bias参考，但没有“换库即提速”的结论

[Lc0 C++ CUTLASS](https://github.com/LeelaChessZero/lc0/blob/fd41ee6be74fb8715b60ac5cc34082d650cb856e/src/neural/backends/cuda/cutlass_kernels.cu)确实有逐B/H偏置指针与stride，贴近我们的动态关系bias；其64格硬编码和FP32不支持限制也明确。[xFormers CUTLASS](https://github.com/facebookresearch/xformers/blob/v0.0.28.post3/xformers/ops/fmha/cutlass.py)支持Tensor bias但有alignment条件；[FlexAttention](https://pytorch.org/blog/flexattention/)能表达score修改，但编译/部署链不同；cuDNN源码有Bias接口，具体90形状设备支持尚未证明。

FlashAttention标准CUDA文档中的ALiBi不能替代任意动态dense bias，experimental Triton能支持bias也不能当成熟Windows C++部署结论。我们已有12MHA、packed QKV、Graph；KataGo经验不能重复记账为新收益。

优先保存并比较快慢计划的precision/layout/tactic/reformat与完整block边界。已有单块快、整网慢，以及后续恢复MHA仍未通过速度/精度的记录保留。没有完整C++延迟、变输入数值和同时间有效搜索收益，就不启用。后续融合仍处于用户停止状态。

## 24项问题的覆盖与未解决部分

| 原问题 | 本轮得到的研究依据 | 仍未完成 |
|---|---|---|
| 1/24 验证与棋力闭环 | 多指标、普通留出、同N与同时间、按game/deal配对；分开筛查和强度门槛 | 新候选的独立整局赛；本轮没有新增棋力结果 |
| 2/7 监督冲突、辅助不进部署 | KataGo独立策略通道、PPG阶段隔离、MTO及反证 | 四臂全量对照，辅助蒸馏到主P/V的收益 |
| 3 旧技能漂移 | CLEAR/LwF/蒸馏；回放覆盖与新域anchor区别 | 旧新持出覆盖、anchor强度与保错风险 |
| 4/23 候选标签与独立样本 | 访问动作mask、来源权重、surprise再分析 | 全量多候选Q覆盖审计、新反击标签采集 |
| 5/6 深度混合与饱和 | 显式value类型、HL-Gauss/BCE/score头的边界 | 校准、目标与loss分离消融；浅标签根因未成立 |
| 8/9 输入摘要和容量 | public belief/range说明库存不等于充分历史；没有容量不足证据 | 相同棋盘摘要不同相关历史测试、同部署成本架构消融 |
| 10/11/12 图Q、私有条件、后验 | ISMCTS/RIS局限、POMCP前提、CFR/re-solving条件、图搜索补查 | 精确小树语义对照、历史/策略似然；不能先宣告bug |
| 13/14/15 低先验、推荐、探索 | FPU联合调参、mctx实际maxN约束、simple regret与调度 | 一秒Q/N轨迹、先发现/再验证因果拆分 |
| 16/18 机会估计与紧界 | 控制变量及reach修正、固定目标与真实游戏界区分 | 能在普通近等值中局一秒判别的紧界仍缺 |
| 17 战术深度 | Implicit Minimax互补与负例、lookahead pathology | 独立且便宜的反击信号；NNUE补深继续搁置 |
| 19/20 并行、batch与反馈 | Graph共享/失效、TRT完整调用与反馈成本 | 当前锁/队列/在途反馈的净效益；已停止实验不续跑 |
| 21/22 融合、bias、读出成本 | Lc0/xFormers dense-bias、cuDNN/Flex、TRT边界/精度 | 90格完整部署及融合唯一触发、真实端到端收益 |

## 建议顺序

1. **先做不依赖GPU的目标与语义审计**：小型私有信息博弈、每类值的条件/策略/reach/horizon、旧halving与mctx组件差异、标签来源与接线。
2. **训练优先独立refutation四臂，再查回放/anchor**：两者比立即扩大网络或再加多个辅助任务更贴近已有本地证据。
3. **搜索先小范围FPU×cPUCT与轨迹诊断**：保留原回传/机会期望/最终maxN，分层普通留出，测真实发现和验证成本。
4. **完整Gumbel、双通道反击和新后端作为后续研究**：先验证互补信息、算法合同与完整调用成本，不许靠额外预算赢对照。
5. **收益认定仍过相同时间预算的配对实战**：同模拟用于分离网络/选择机制，同时间用于部署；种子不是独立棋局，调参集不能兼最终测试集。没有过门槛不替换冻结基线。

以上是研究结论与可证伪的建议，本轮只交付文档、来源和复查记录，不自动执行这些实验。
