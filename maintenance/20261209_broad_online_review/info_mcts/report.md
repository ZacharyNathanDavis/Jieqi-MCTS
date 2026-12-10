# 双方私有信息、信息集图与价值回传：扩大联网检索笔记

2026-12-09。只做联网原文/代码研究；未启动本项目搜索、训练或已停止实验。文件和原始响应仅写本目录。

**最重要结论：当前最该查的不是“暗子期望怎么算”这一条，而是每一个值的条件分布、行动者策略共享范围及到达权重。不能根据本次文献就宣称当前实现必错；必须先用小型可枚举私有信息游戏作语义对照。**

## 范围、覆盖与访问深度

本轮围绕六族横向检索：ISMCTS/SO/MO/MT，RIS-MCTS，POMCP/POMCPOW，CFR/MCCFR/VR-MCCFR，DeepStack/ReBeL，安全子博弈求解。`sources.json`共16项，不把同一论文的PDF、HTML和配套仓库计成多个理论成果；其中10个核心论文覆盖ISMCTS、RIS、POMCP、POMCPOW、CFR、MCCFR、VR-MCCFR、DeepStack、ReBeL、Safe Nested；另有1篇隐藏角色应用供横向边界比较。核心论文均实际取到正文，重点读定义、相关算法、保证与局限章节，**不声称逐页读完所有附录/证明**。OpenSpiel实际检查ISMCTS、CFR及outcome-sampling源码/测试；其余仓库README和代码访问层级逐项标明。

GitHub仓库关键词包括RIS-MCTS、ISMCTS imperfect information、Re-determinizing MCTS、Hanabi Goodman；论文检索包含Information Set Monte Carlo Tree Search、Re-determinizing ISMCTS、non-locality strategy fusion、public belief等。arXiv主题查询返回9条全取，其中7条是化学/天文“re-determination”误命中，只保留2条相关；第二组返回3条全取，只有VR-MCCFR作为主证据，其余新文未作算法结论。Crossref元数据确定2012 ISMCTS、2019 RIS-MCTS和2015 Emergent Bluffing DOI，题名匹配靠前5结果是检索，不是穷尽703833个宽泛匹配。此研究是扩大覆盖的专题检索，不是整个不完全信息搜索领域的系统综述。

失败/缺口：Semantic Scholar共享未认证连续429，OpenAlex早期返回结构未得到可用work条目，不能当“无论文”；GitHub core403后改raw和git ls-remote，未绕过额度；York作者站403，改WhiteRose作者PDF后取到ISMCTS；某些README/固定commit重取超时，BasicPOMCP/POMCPOW对应代码只以实际收到的master字节快照为证据；猜测pimc/VR-MCCFR路径404不算不存在。收据见本目录`*receipt.json`；早期探索中未落盘响应的调用另列`legacy_search_notes.json`，不纳入成功来源计数。

## 1．经典ISMCTS也没有声称解决完整非局部性

[S1 ISMCTS2012](https://doi.org/10.1109/TCIAIG.2012.2200894)，已读25页作者PDF的§IV、§VIII、附录算法及相关讨论。

- 信息集节点共享来自多个一致世界的证据，可减少逐世界分别最优造成的strategy fusion，并把预算集中于一棵/每玩家一棵树。
- 论文明确说nonlocality需要opponent modelling与belief distributions，超出该文范围。存在“根方知道、对手不知道”的信息时，普通MO-ISMCTS可能模拟一个知道根方私有事实的对手；作者也明确指出把自己的私有信息简单随机化并不够。
- 主算法是实际完整模拟奖励累积/访问均值与availability bookkeeping，不是本项目“每次重新读取共享孩子当前值”的递归Graph估计。
- 作者并不声称总比determinization强：Dou Di Zhu分支并集扩大可吞掉深搜收益；有些游戏策略融合影响弱。

**对我们意味着：** 同actor信息键是必要防护，不是后验和回传正确性的充分条件；完整历史键更精细也不自动解决范围/到达概率问题。先不要用“有信息集节点所以理论都对”或“有determinization所以必错”两个极端。

## 2．RIS-MCTS可减少根信息泄漏，但原算法有明确不可能结果回传缺陷

[S2 Goodman2019原文](https://arxiv.org/html/1902.06075v2) §IV/§VIII说明：当对手行动时从其自己信息集重新定式，避免把根知道的事实送入对手模型。在Hanabi的特殊可见性下效果强；40ms实现还用了规则缩动作空间和学到的叶函数，不是单靠重抽。

**关键负面证据：作者直接承认新世界可能与根信息集不兼容，从这些世界产生的“不可能游戏结果”又回传到根、污染统计；并推测这可能与更大预算时性能下降有关。RIS-MCTS没有以新方式解决non-locality，仍用根范围内均匀假设。**

因此建议“每到对方节点就随意重抽库存”不合格。本项目维护完整有限库存、真实揭子/暗吃、双方历史一致性，不能为了移除一个范围偏差而打破这些合同。社区仓库[git-pushz/hanabi-mcts](https://github.com/git-pushz/hanabi-mcts/tree/f7282cec99ede1946ca42633a462fe3088692218)只是配套实现参考，README明确Hanabi合作且非零和；未审计完整源码，不作移植推荐。

## 3．POMCP支持“根抽世界＋历史共享”，却不能直接证明双方私有信息博弈搜索正确

[S3 Silver/Veness2010](https://proceedings.neurips.cc/paper_files/paper/2010/file/edfbe1afcf9246bb0d40eb4d8027d90f-Paper.pdf)的模型是单决策者POMDP：每次从当前正确belief抽起始状态，generative simulator给状态/观察/奖励；节点键是行动-观察历史，实际回报均值回传。证明要求correct belief和对应有限horizon POMDP。

[BasicPOMCP所访问的master源码地址](https://github.com/JuliaPOMDP/BasicPOMCP.jl/blob/master/src/solver.jl)可见root `rand(b)`、`(ha,o)`后继、`R=r+discount*simulate`、增量均值与时间检查。此链接会漂移，确切证据是本地 `pomcp_basic_source.txt` 的 SHA256 `48ccc48cd0c7c15347a151346a76d61b61ecd60b2ba2a282369ac56488d989e6`。后来查得HEAD为 `a8c685243df54b7c6aad768a23be1fdc2ed6a779`，但固定commit重取超时，**未核实该HEAD源码与所阅master字节逐字相同**；HEAD只作仓库状态标记。

如果把揭棋对手固定成一个只依赖其私有历史的策略，我们可以把它视作环境的一部分，建立对应POMDP对照。但搜索同时在修改双方策略时，这个固定环境前提改变了，POMCP定理不能直接套。

[S4 POMCPOW](https://arxiv.org/html/1709.06196v6)指出连续观察下DPW可能将子belief塌缩到单粒子，需要有显式观察密度的加权粒子更新。这是有用的“先查belief退化”范例，**不是我们离散揭棋已经发生单粒子塌缩的证据**。不要仅看到POMCPOW名字就给本项目加DPW和密度权重。

## 4．DeepStack/ReBeL给出了正确条件化结构，但没有廉价的actor标量V替换方案

[S8 DeepStack](https://arxiv.org/html/1701.01724v3)：在当前公开状态，continual re-solving保留我方range和对手每私有手牌的counterfactual value向量。叶函数按双方range估值；范围不是“当前棋盘残余库存”同义词。

[S9 ReBeL](https://arxiv.org/html/2007.13544v2)：public belief state由公共观察与双方策略共同确定；用每私有infostate值向量作深度截断CFR叶函数，收敛结论对2人零和及相应误差/求解条件成立。文中PBS单标量的supergradient理论不意味着现有单actor标量V能直接替代向量。实际CFR-AVG优化还注明输入策略和输出策略不匹配，理论soundness没有自动成立。

[官方ReBeL仓库](https://github.com/facebookresearch/rebel/tree/7960a42750f3407ea9eb2c3333d4c2a7961f6df4)只发布Liar’s Dice实现；README说明每迭代需多次NN、精确递归策略难以显式评价。不能从其扑克超人结论推断揭棋一秒可部署。

[S10 Safe Nested](https://arxiv.org/html/1705.02955v3)用Coin Toss反例说明：只求解当前子树且忽略未到达私有历史，会使原本策略更可剥削；安全re-solving需要对手反事实替代值等约束。**“根以下深搜更准”与“整局策略安全改进”是不同问题。**

## 5．CFR/MCCFR值得作为小树精确对照，不能只把当前Q改名counterfactual

[S5 CFR2007](https://proceedings.neurips.cc/paper_files/paper/2007/file/08d98638c6fcd194a4b1e6992063e944-Paper.pdf)、[S6 MCCFR2009](https://mlanctot.info/files/papers/nips09mccfr.pdf)：更新需拆开每方和chance的reach；反事实权重剔除被更新方自身到达概率；平均策略也有自身reach权重。MCCFR重要性修正和非零支持使估计在期望上对应CFR。

[S11 OpenSpiel固定commit](https://github.com/google-deepmind/open_spiel/tree/4956843d7375e29a4c986425c66f897d7ac15340/open_spiel/python/algorithms)提供可审计小型实现：CFR `counterfactual_reach_prob=prod(other reach)`，ISMCTS按`current_player,information_state_string`键、真实chance概率与`returns[cur_player]`回传；可自定义root resampler。这个实现是语义基准，绝不是“maxQ或maxN任选都强”的证据。其evaluator接收完整state，调用者必须自己保证神经输入不泄漏。

[S7 VR-MCCFR2018](https://arxiv.org/html/1809.03057v1)：baseline/control-variate与正确采样修正可保持无偏，甚至递归bootstrap也可成立。这对我们的机会降方差有启发：应先定义固定目标与条件，才写 `baseline + weighted residual`。PUCT访问数不是提议概率，修改W也不会自动改变读取子图值的recursive-Q；不能把论文保证附到旧估计器上。

## 一个最小条件价值反例

设暗事件X∈{0,1}，公开历史相同；黑方通过私有捕获知道X，红方不知道。固定合法策略下的最终红方收益G=2X−1。若红方范围X各半，则其观察值 `V_R(I_R)=E[G|I_R]=0`。黑方在X=1条件下的效用为 `V_B(I_B^1)=E[−G|X=1]=−1`，明显不等于 `−V_R(I_R)=0`。

这只证明不同条件的标量不能无条件互取负，**不是证明零和取负本身错误**。如果模拟一直保留一致X，并在叶子用该次真实终局G回传，再在正确条件集合聚合，取负完全正确。风险发生在把较粗红方信息条件的共享V直接用作黑方更细条件的值，或把根范围内估出的对手策略当其整个信息范围策略时。

多一个不对称构造：红方有依其范围选择的后续a/b，黑方知道X；比较黑方根条件X=1下的Q与红方全部范围下的最优/访问策略。正确值需要固定同一红方 `σ(a|I_R)` 后按条件积分，不能为X=0和1分别给红方一个最优动作。这能测试strategy fusion。另构造公共行动能透露私有X的发送者博弈，硬库存约束不变但后验 `P(X|public action,σ)` 改变，可测试nonlocality/似然缺席。

## 对当前项目最可执行的三步，均先离线

1. **估计目标审计**：每种值记录 `(observer I, conditioning C, policy version σ, reach distribution μ, horizon d, source)`，当前recursive-Q、actual-return Q、网络V和强制根Q分别写出目标。记录不必进入在线热路径，可在小树/诊断导出计算。让相同数值接口不再掩盖条件不同。
2. **精确玩具基准**：用Kuhn/Leduc和一个仿揭棋私有暗吃小树，枚举完整隐藏状态和terminal，比较：A一致世界actual-return ISMCTS；B当前访问加权recursive-Q；C逐世界PIMC；D有限迭代CFR近似对照，以及sequence-form精确/高精度求解对照（检查求解器容差与残差，不能将有限迭代CFR当作精确均衡）。固定神经叶子为真正精确条件期望与故意粗条件期望两档，分离模型偏差、条件偏差、选择偏差。测试所有chance概率、同I选着一致性、不同根范围对同一对手I的影响。
3. **条件—策略拆分候选**：若B相对A在精确叶子条件下仍出现偏差，才讨论保留同actor共享policy、把父条件评估通道分开；不要立即全树重定式。全树条件记录可能爆炸，先量化每根条件数、平均复用及内存。若只想改善已知NN误差而toy语义一致，则优先训练和强反击发现，避免无收益的均衡架构重写。

成功判据不能只看“回传值更符合教师”：先在可枚举游戏复现精确目标，再看新普通留出同时间预算下能否改善。不能只用maxQ/maxN几处反转宣称修复。以上不是获准恢复线上信息集重构，所有停止状态保持。

## 源码可复用度排序

- **高：OpenSpiel**。小树和参考算法最好用；Apache2.0，commit已固定，源码/测试和不完全信息类型检查清楚。
- **中：BasicPOMCP、POMCPOW**。参考root sampling、history tree、粒子过滤和runtime计时，不直接拿单智能体定理给双方博弈背书。固定重取部分超时，保留原快照。
- **高理论成本、低即插即用：ReBeL**。先学PBS/range/vector-value合同；只发布Liars Dice，不是揭棋现成引擎。
- **仅作反例和研究：RIS Hanabi社区代码**。非作者官方，不建议先运行或复制完整重定式；理论弱点原文已明说。

所有来源URL、访问层级、版本、SHA、成功与失败分别记录于 `sources.json`、`repo_heads.json` 和各 receipt；不得将“取到正文”写成“证明我们适用”，也不得把原论文性能倍数外推本项目。
