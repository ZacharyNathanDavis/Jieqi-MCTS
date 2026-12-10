# 搜索选择、低先验反击发现与根部推荐：联网扩展审查

访问日期：2026-12-09。范围：PUCT/FPU、simple regret/BAI、Gumbel/Sequential Halving、启发式反击信息与统计 Q 的分离。只研究和存档，没有启动训练、GPU、对局或本地引擎搜索。本文不构成新基线推广建议。

## 结论与优先级

1. **最直接匹配的外部证据是未访问边 Q=0 的 FPU 病理。** KataGo 作者明确解释：当已访问边整体为负时，固定 0 使新边不断显得乐观，可能浪费探索。但这只支持检查机制，不等于已经证明我们的问题由它造成。FPU 与 cPUCT 必须联合调参，根和内部可能需要不同参数。
2. **maxN 推荐本身不是明显错误。** LC0 正式实现也以访问数为主要推荐依据，并单独处理已证明的终局。高 Q、低 N 的边可能刚被发现、估值正在改变、尚未验证，或被低先验压制；把推荐直接改成 raw maxQ 会引入乐观选择偏差。应记录预算中各时刻的 Q/N/P 轨迹，区分“没发现”“发现但没复核”“已复核却推荐错误”。
3. **完整 Gumbel 不是给根部套一个淘汰赛。** mctx 官方代码把根部抽样、预算轮次、缺失 Q 补全、Q 缩放、内部选择、最终推荐及训练目标连在一起。最终推荐仍有最大访问数集合约束，只在该集合内按Gumbel+logits+transformed Q选，不能拿它为“高Q低N直接落子”背书。旧 halving、AR-BTS、动态 cPUCT 或 root reviewer 的混合/负结果应保留，不能包装为这些方法尚未尝试；也不能只凭普通 halving 失败宣布完整 Gumbel 已失败。
4. **对手反击可作为单独的选择信号，不能直接冒充可靠 Q。** Implicit Minimax 原论文的关键是均值 Q 与启发式 minimax 值分开存，只在选择中混合。论文明确承认没有证明其收益来自浅陷阱发现，部分域没有改善。因此适合作为受控机制审查，不适合声称一招解决战术。
5. **BAI 的置信界不能直接移植到我们递归神经图搜索。** 原论文假设固定 MIN/MAX 树、每个叶子固定 i.i.d. 采样分布；我们的叶集合、递归 Q、机会节点和共享图相关性不满足该合同。访问数不能直接解释成独立样本量，也不能直接提供 Star1 式严格界。

当前项目约束由主审计提供：1000 ms、约一万级模拟、batch32、PUCT + recursive-Q + maxN；既有 halving、AR-BTS、动态 cPUCT、根部复核原型已有混合/负结果。本子任务定向核对了 `search/source/engine/is_mcts.cpp:1674-1703` 与 `belief_mcts.h:159-160`：FPU分支默认false；关闭时未访问Q=0，启用时为raw NN（无NN时node.Q）减 `r sqrt(m)` 并clamp，尚非KataGo当前parent/NN混合。网页运行参数未启用的事实依据20261208交接文档；其他运行profile可开启，不能只凭头文件默认断言所有运行。还定向读取了20261128旧halving实现与失败报告，见下文。

## 1. FPU：最接近当前代码的一项修复候选

来源 S01、S02、S03。KataGo issue1046 中作者回应与代码相互印证。

若 selection 为 `Q(s,a) + c P(s,a) sqrt(N(s))/(1+N(s,a))`，未访问边没有真实 Q，需要 First Play Urgency。固定 0 的含义取决于真实 utility 零点；若 0 是中性值，在劣势位置它是非常乐观的初始化，在优势位置又可能偏悲观。

LC0 当前固定提交中，reduction 模式是（换算到父节点行动者视角后）父均值减 `r * sqrt(visited_policy_mass)`。KataGo 还实现：

```
m = 已访问至少一次的行动所占先验质量
lambda = min(1, m**alpha)
base = lambda * parent_mean + (1-lambda) * raw_NN_value
FPU = base - reduction_max * sqrt(m)
```

KataGo 用白方固定 utility 视角实现，因此实际代码的减/加号随行动者变化；不能逐字符复制而忽略我们的符号合同。根部与内部各有 FPU 参数。当前 KataGo 构造函数和 tuned/default 工厂值也不同，不能把一个构造函数数值叫作所有场景默认。

混合有具体动机：若 NN 认为位置很好，但第一条已探索分支是坏着，纯 parent_mean 会被首条坏边拉低；保留 raw NN 权重能够继续寻找替代。随更多先验质量被探索，再逐渐信任 parent_mean。反之，若局面整体已经很差，parent-relative FPU 避免把每条新边误当成中性救命着。

**边界：** FPU reduction 同样可能压制低先验的唯一反击；它不是“增广必胜策略”。必须按优势、均势、劣势，低先验好着，翻子与不翻子分层看影响。作者专门要求不同 FPU 方法各自联合优化 cPUCT，否则相对棋力比较不公平。我们的机会节点应继续按概率处理，不应把决策节点 FPU 当成结果概率或改写机会期望。

## 2. 根部探索与最终落子是两个不同目标

来源 S04、S05、S06、S16。Simple regret 是最终落子损失；搜索过程中“选择了多少次当时的好着”不是最终收益本身。但根部更需要 simple-regret 思维，不代表简单 argmaxQ 优于 maxN。

Tolpin/Shimony2012 的 SR+CR 只在根部采用纯探索思想，其后用 UCT；实验是 Bernoulli 多臂、两层 max-max 合成树、sailing 域。论文自己说缺乏完整可用的 MCTS VOI 理论，其 VOI 调度是粗略近似。该文不是现代神经 PUCT、机会图和揭棋的直接成功证据。

Asymmetric MCTS2016 在 max 与 min 节点使用不同 bandit 规则，关注非平稳/有偏回报。实验为 9x9 Go、9x9 NoGo、Othello，每个结果 2300 局，纯随机模拟，没有现代增强或神经网络。不能把“对手节点换规则”直接认定为我们已找到反击缺陷的修复。

LC0 在固定提交 `GetBestChildrenNoTemperature` 中，先区分终局胜负/表库，然后普通非终局按 N、Q、P 排序。OpenSpiel 基础实现也区分 solved outcome 与估计均值。**被证明的结果**与**网络认为高 Q**不能混成同一优先级。

因此针对“高 Q 只有 55 次访问”的第一步应是诊断：记录首次达到当前 Q 的时间、与 maxN 边的差值、其先验、已展开对手回复覆盖、翻子结果覆盖、真实边访问与共享节点访问、在途虚拟访问。最终截图只能显示末态，无法解释预算曾如何花掉。

## 3. 完整 Gumbel：能借鉴什么，不能声称什么

来源 S07、S08。原论文 OpenReview 页面收到验证页、PDF/API 403，本任务**未读到论文全文**；以下依据官方 mctx 的具名实现和独立 MiniZero 实现。不要把源码推断伪装成原论文实验证据。

mctx 固定提交明确标注 Full Gumbel MuZero，结构包括：

| 部分 | 官方实现 | 与普通根 halving 的差异 |
| --- | --- | --- |
| 根候选 | 固定 root Gumbel + prior logits，默认最多16个候选 | 候选抽样规则是算法的一部分 |
| 分配 | `get_sequence_of_considered_visits` 给定总模拟量构造轮次 | 不是剩多少时间随意淘汰 |
| 未访问 Q | `mixed_value = (raw_v + total_visits * prior_weighted_visited_Q)/(total_visits+1)` | 不能使用随意的0填补 |
| Q 变换 | 可重缩放到[0,1]，再乘 `(50+max_visits)*0.1` | Q 与 logits 的相对量纲非常关键 |
| 内部选择 | 最大化 `softmax(logits+completed_Q) - N/(1+sumN)` | 不再是标准 PUCT |
| 最终推荐 | 先限制在访问数等于全局最大N的动作集合，再取Gumbel + logits + transformed Q最高分 | 保留最大访问集合约束，用score破平局；不是任意低N边raw maxQ |
| 自对弈目标 | `softmax(prior_logits+completed_Q)` | 不是照抄 visit counts |

精确最终动作语义见 `mctx_policies.txt:213-222` 与 `mctx_mctx__src_seq_halving.py.txt:24-35`：先设 `n_max=max(visit_counts)`，再将所有 `N(a)!=n_max` 动作的score设为负无穷，因此 `a*=argmax_{a:N(a)=n_max}[G(a)+logit(a)+transformed_Q(a)]`（并屏蔽非法行动）。唯一maxN动作必选，score只在并列最大访问数动作中起作用。此前将其概括成“不按maxN”是遗漏该约束，已在本版纠正。MiniZero的 `decideActionNode()` 则对最终存活候选按score排序；它可交叉核对组件，但不能声称最终动作规则与mctx完全相同。

官方 README 的策略改善前提是 action values correctly evaluated。它不保证错误神经 Q 下改善。源码注明完美信息游戏评测可把 Gumbel scale 设0；这不是不完全信息揭棋的通用证明。`stochastic_muzero_policy` 是另一路径，不自动验证私有信息共享图的合法性。

对我们要警惕：固定1000 ms不能事先精确知道最终模拟量；batch32可能跨轮次在途；几乎相等的 Q 经 min-max 重缩放会放大微小误差；graph/chance 的目标值必须先与算法合同对齐。Anytime SH 处理任意打断，但没有自动处理这些偏差。

**与既有实验的关系：** 已读取 `maintenance/20261128_root_halving/source/engine/root_halving.h`、`design.md`、`README.md`：`reset()`强留先验第一着，其余logP+Gumbel无放回抽取，最多8候选；`advance()`按原recursive-Q排序，Q相同按prior/key，最终取front；内部仍PUCT。阶段确实有全部在途工作回传屏障，不能把它失败归咎未清理batch。报告新留出16位置各3种子，改变选择20次，普通exact可比14次为3好11差，因此未通过。它已明确承认不是完整Gumbel，未引用其保证。新增只应测试缺失机制的差分，而不是再宣传“尝试Gumbel”。在冻结网络上可先评估搜索推荐行为，不能因此宣称已经复现包含训练闭环的 Gumbel 学习收益。

## 4. Anytime SH 与 BAI：可用调度思想，不能借来严格界

来源 S09、S10。Anytime SH2024 用逐次扩大的 SH pass 允许随时停止；内部仍为 UCB1。实验十种 Ludii 棋类，每对代理150局（先后手各75），预算1000、5000、10000、20000、30000、40000、50000次，纯均匀随机 playout。低预算没有普遍优于普通固定 SH，跨游戏差异明显。论文也提到候选排名变化后前一阶段留下的分配欠账问题。因此仅凭“一秒硬时限”不足以断言它解决旧 halving 的退化。

BAI-MCTS2017 的严格合同是固定有限 MIN/MAX 树、每个叶子固定独立同分布 oracle（Bernoulli 或[0,1]有界）、目标为根部 epsilon-optimal、允许固定置信度停止。它用 UGapE/LUCB 选择 incumbent/challenger，并传播区间。三层三叉实验的 LUCB/UGapE 平均约1551/1584样本，基准约20730，是这类小固定树的结果，不是一秒神经搜索加速比。

我们的 recursive-Q 会随展开改变，边之间可能共享节点，机会结果与网络误差相关，N不等于固定分布独立观测数。除非先冻结目标/叶集合、验证概率模型和覆盖率，否则不能把 `Q ± sqrt(log N / n)` 当作可信界，更不能拿来 Star1 式安全剪枝。可以借 incumbent/challenger 的调度结构，但应叫启发式并实测误排率。

## 5. 双通道启发式：保留证据来源，避免覆盖统计 Q

来源 S11。Implicit Minimax2014：每个节点维护模拟统计 Q 与独立启发式 minimax 值 h，更新各自独立，在选择中用 `(1-alpha)*Q + alpha*h`。实验 Kalah、Breakthrough、Lines of Action，含1秒/5秒等预算；调参依赖域和评估函数。它使用启发式和 playout，不是我们同一个Transformer生成所有叶子后的现成保证。

最关键的反证在4.4节：作者没能构造出支持“它解决陷阱”的 Breakthrough 示例；LOA残局求解未加速；Chinese Checkers、Hearts 无显著改善。作者认为收益依赖短期/长期信息的互补，未来工作才建议用 Q-h 差异指导搜索。

对我们可提出受控新问题：**一个反击线的启发式分数，是否只值得改变下一批模拟去哪，而不值得覆盖主 Q？** 若当前recursive-Q本来已经是minimax式递归统计，必须先定义新 h 的信息来源，否则只是给同一NN误差加倍。低先验回复的合法棋/将军/直接吃子等cheap信号可用于调度；它们都不是新的精确胜率，翻子结果仍须概率汇总。仅做“对手层h”，并保留主Q与所有原始边计数，才有机会区分“信息互补”与“重复计算”。这与给每个根候选额外独立开一棵树的 root reviewer 及 NNUE补深不同。

训练方面，KataGo2019 的 opponent-policy auxiliary 是单独通道，用于正则化，不用于落子。不能据此证明我们的主policy共享refutation监督正确；也不能把去掉refutation后综合损失下降当作棋力提升，尤其当损失定义已经改变。

## 6. 训练分布与更多搜索并非同一件事

来源 S12、S13。Go-Exploit2023 维护 interesting-state archive，从中启动自对弈，产生更多独立 value targets，比较 Connect Four 与9x9 Go。它处理训练数据分布/效率，不是冻结网络下一秒该搜哪条根边的调度；如果失败恰在搜索内部少见局面，单纯根部再分配可能治不到值网泛化根因。

Lookahead Pathology2023 用人工 critical win-loss 树证明/实验说明 UCT 更多搜索可能更差；深度50，500个合成游戏实例，预算按10、100、1000、10000、100000量级比较，并探索更深树。它分析统计均值混合了次优后代的结构性偏差。它的理论充分条件要求极大探索常数，不可直接说我们的 cPUCT 满足；实验也不是神经PUCT私有信息图。其价值是提醒：不要把“更多N/更深”自动当成更准确 Q，应同时看首选错误率随预算的曲线。

## 三项须与旧尝试做机制差分的窄实验（仅提出，尚未运行）

### E1：FPU × cPUCT 的联合小对照

假设：固定0使劣势根/内部节点浪费大量新边探索，压缩真正候选的验证预算。冻结网络、graph/chance、batch32和原maxN推荐；只比较旧0、parent-relative、KataGo式mixed FPU。分别看root-only与interior-only，cPUCT对每种方法在小范围重调，reduction按我们的utility尺度设置，不照搬Go常数。

先用独立调参集选择参数，在未参与调参的普通中盘、劣势、低先验唯一反击和翻子局面上按1000 ms比较。日志包括新边探索占比、低先验正确回复首次发现时间、候选Q/N时序、最终推荐正确率、机会结果覆盖、同预算吞吐。若只减少探索却更晚发现唯一反击，应否定“喂满候选即改善”。它不是再跑一个动态cPUCT，而是控制FPU初始化合同后联合重调。

### E2：旧halving与完整Gumbel的缺失机制差分

代码审计已确认旧20261128原型没有missing-Q mix、Q scale或interior improved selection，最终对存活候选按原Q选；mctx则先限制在全局最大访问集合，再用Gumbel+logits+transformed Q破平局。旧原型已有严格batch phase accounting。仅对缺失项用小型固定树/冻结离线Q fixture，与mctx规则逐步对齐，先隔离“未访问Q填补”和“最大访问集合约束下的score破平局”；fixture必须覆盖唯一maxN、并列maxN、在非最大N边设置极高Q三类边界，最后一类不得被mctx规则选中。然后才对固定网络少量局面做组件差分，内部分配和输出规则变化必须写清，不能把多项同时更改的胜负归因给halving，也不能把maxN唯一的局面变化归因于最终score公式。

通过条件是相同预算下明显减少候选误淘汰，同时不靠deadline超时、额外NN调用或幸存者maxQ偏差。若原实现已具备这些机制则不重复。一次fixture/组件对齐也不等于复现原Gumbel论文学习系统。

### E3：保留Q的反击启发式通道

冻结主Q回传、机会期望与root maxN；只在已展开对手决策节点维护单独h和Q-h差异，作为下一批32个叶子调度优先级，严格限制替代的预算比例。h若与Q同源，先量化残差相关性；没有独立预测收益就不加通道。区分refutation监督和cheap tactical signal的来源；当前refutation监督共用主策略输出，新增独立输出须另列训练变化，不能假设现已有独立refutation head。不将这些信号混成已验证Q，也不独立启动root reviewer或NNUE扩深。

判别指标是已知反击回复的首次展开时间、完成验证时间、普通位置的预算损失以及最终动作错误率；同时做同样数据上随机重分配控制，分清“额外探索”还是“反击信号有信息”。只改善h自身分数而没改善验证和推荐即失败。严格界/安全剪枝不在此实验声称范围。

三项筛查后才考虑paired games，调参局面不能同时当最终证据。任何候选继续与冻结基线分离，不替换B20261119_epoch03_graphchance。

## 来源目录与检索边界

精读/核查的外部实质来源14项：8篇全文（KataGo、Tolpin、Asymmetric、Anytime SH、BAI、Implicit Minimax、Go-Exploit、Lookahead）、5个官方/独立仓库实现（KataGo、LC0、mctx、MiniZero、OpenSpiel）、1个作者技术讨论。它们不是14份独立棋力验证；KataGo同项目论文/代码/讨论相互补充，mctx/MiniZero也不是两个独立理论证明。另有本地源码、交接与旧原型失败记录作为匹配证据。

固定提交和每项read_level、局限见 `sources.json`。原始失败请求保留在 `fetch_attempts_initial.json`、`followup_sources.json`、`archive_sources.json`、`literature_api.json`、`arxiv_followup.json`、`final_followup_sources.json`、`primary_additions_sources.json`，正文存于同目录。README、源码、论文实质内容均已读取相关段落；未覆盖整仓库。

扩展检索跨 GitHub issue/repository discovery、官方仓库、arXiv标题/作者/关键词、Crossref/OpenAlex/Semantic Scholar。GitHub API共享速率限额后没有反复请求，用官方raw/codeload固定提交。Crossref部分429、Semantic Scholar429，OpenAlex多词查询无结果，均不能解释为不存在文献。OpenReview验证页/403、AAAI BotStopper伪200已识别，没作为全文证据。旧式2012 trap论文HTML404，仅其摘要可用，本报告不借它作具体证明。

这是一轮有明确机制范围的扩展审查，不是完整穷尽搜索。文献有正结果、负结果和理论假设均已保留；尚未发现能不经目标/假设审计就直接保证一秒揭棋私有信息图搜索更强的通用方法。
