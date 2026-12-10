# 训练目标、遗忘与价值表示：扩大联网调查

检索日期：2026-12-09。范围：棋类 P/V 训练、辅助目标冲突、旧技能保持、混合搜索深度标签、价值饱和和再分析。本文只作资料调查与实验设计，未运行训练、搜索或 GPU 测试，未改生产代码和冻结基线。

## 结论与项目证据边界

目前最值得查的是“训练目标与部署输出是否对齐，以及微调是否丢失旧技能”。文献支持把这些作为可检验机制，不能据此宣称已经找到本项目的唯一原因。

本项目已完成的完整 10,000 步 refutation A/B，去掉 refutation CE 后，实际根策略 top1 提高约 0.774 个百分点，但根价值 MSE 变差约 0.20%，WDL 准确率下降约 0.043 个百分点。因此它支持**主策略和 refutation 之间存在取舍**；不支持“去掉该项价值、策略、棋力都会改善”。A、B 的综合损失必须在共同 15 项上比较，直接拿不同定义的 weighted_loss 比大小没有意义。

7 训练局/1 验证局的小样本对照里，删除 depth0 主 V 标签后价值变差。这是有限规模的负结果：不能把它推广成浅层标签永远有益，也不能继续把“浅层标签是已确证根因”作为路线前提。8 局审计只有 25/556 个根包含多个候选 Q，主要缺少的是可比较动作的监督覆盖；增加高度相关的行数不等于增加相同数量的独立局面。

015 的好着先验从 3.746% 降至 0.655%，移除新 readout 仍不能恢复，这使旧技能遗忘/表示变化成为值得检查的机制。它不是由某个训练指标单独证明的因果链。当前网络是 RMSNorm，不能沿用旧分支的 BatchNorm running-stat 漂移解释。

上述本地实验结论来自本轮项目主审计提供的记录，本文没有重复执行实验。当前主要部署使用 P/V，训练辅助头提升不能自动解释为部署搜索提升。

## 1. 比梯度手术更先做：区分输出接线与共享表示干扰

KataGo 论文的辅助策略是“预测对手下一步”，通过**新增输出通道**训练。当前源码也把 player/opponent 的 policy logits 分开传入不同 loss。它并不是把对手应对着直接当作当前方主策略的第二个 CE 目标。见 [论文 §3.4](https://arxiv.org/html/1902.10565) 和 [固定版本 metrics_pytorch.py](https://github.com/lightvector/KataGo/blob/809189164a53404c506b44eeff2401046c8a5b6d/python/katago/train/metrics_pytorch.py)。这与我们 root policy 与 refutation_policy 都写入部署 `o['policy']` 的情况有直接可比之处，但还必须核对二者的输入局面、行棋方、坐标和合法着 mask。

两种机制需要拆开：

1. **输出目标冲突**：相同 logits 在相同/近似状态上被两个不同目标分布拉动。即使 trunk 足够大、梯度夹角良好，输出也可能只能学折中。
2. **共享表示干扰**：不同输出头通过共享 trunk 更新，影响其他任务。独立 head 只能消除第一种直接竞争，不能保证消除第二种。

最小四臂：A 当前 direct-refutation；B refutation 权重为零（已有 10k 结果）；C 同样 refutation 数据/权重，独立 refutation head，共享 trunk；D 独立 refutation head，refutation 对 trunk stop-gradient。C 对 A 定位直接输出接线，D 对 C 定位 refutation 对 trunk 的影响。D 有效训练任务更少，因此不是“等有效训练量”的天然公平臂，需显式报告。所有臂保持数据顺序、初始化、优化器、步数、batch、归一化和其余目标一致；另作等墙钟成本比较。

然后才值得用 [PCGrad](https://arxiv.org/html/2001.06782)、[GradNorm](https://proceedings.mlr.press/v80/chen18a.html)、[CAGrad](https://arxiv.org/html/2110.14048) 做第二层研究。PCGrad 修改负点积梯度，GradNorm 平衡梯度范数/学习速度，CAGrad 平衡平均目标与最坏局部改善。三者解决的问题不同，都不能修复错误标签、视角或语义混合。

先按主 P、主 V、refutation、其余辅助组审计梯度范数、加权贡献、cosine 和一次更新后的持出 P/V 变化，不必直接计算 16× 全部梯度。负 cosine 是局部信号，不是长期负迁移的证明；每任务梯度提取也有时间、显存成本。

反证来源 [Do Current Multi-Task Optimization Methods in Deep Learning Even Help?](https://arxiv.org/html/2209.11379) 表明，认真调学习率、权重衰减和 scalarization 的简单基线可与多种复杂方法竞争。其任务主要为翻译和视觉，并非棋力结论，但足以要求我们避免用很弱的固定权重基线“证明梯度手术有效”。

## 2. 旧技能保持：回放覆盖与输出锚定是两件事

[CLEAR](https://arxiv.org/html/1811.11682) 同时使用旧经验回放与对历史行为的约束；[Learning without Forgetting](https://arxiv.org/html/1606.09282) 在新数据上保留旧模型输出；[Policy Distillation](https://arxiv.org/html/1511.06295) 研究教师输出分布迁移。它们支持“旧分布覆盖 + P/V 保持”的组合思路，不能证明应永久服从旧网络。

仅在新的 ABJ 局面上对旧 P 做 KL，很可能没有覆盖 015 类旧技能。反过来，只回放旧样本也不能保证输出不会因目标定义变化而漂移。应保留旧分布与新分布两套持出集，按数据来源、翻子/非翻子、明子战术、局面阶段、好着先验变化分别记录结果。

建议受控比较：当前无 anchor；仅新分布 KL；旧/新混合回放；旧/新回放 + 冻结旧 P/V 教师 anchor。先小比例网格，而不是凭直觉指定一个固定比例。教师用微调前/阶段前快照，勿对正在更新的同一张网络自蒸馏。KL 的方向、temperature、合法着集合、P/V 单位和 loss 归一化必须写入实验配置。

旧教师可能持有我们正想修正的错误，因此保留约束应允许新数据证据越过旧偏好。成功标准是旧技能保持与新技能改善的取舍，以及相同搜索预算的对弈；不能要求新模型机械复制旧模型。

[PPG](https://proceedings.mlr.press/v139/cobbe21a.html) 的辅助阶段使用 `L_aux + beta * KL(pi_before_aux || pi_current)`，是另一种隔离思路：先保主策略，再在辅助阶段迁移表征。原论文是 PPO/Procgen 的 actor-critic，而本项目是离线搜索监督，不宜直接搬其完整算法；可借用阶段和锚定机制，单独做匹配对照。

## 3. 混合搜索深度：先定义标签，不能直接删 shallow

KataGo 的 playout-cap randomization 有明确动机：价值结果监督需要更多独立对局，策略监督受益于较深搜索。因此混合预算本身不是错误；关键是记录生成方式、区分训练目标和正确的权重/采样。[KataGo 论文 §3.1–3.2](https://arxiv.org/html/1902.10565) 同时使用 policy target pruning，防止强制探索 visits 原封不动污染训练策略。

Lc0 当前训练代码显式支持 `RESULT / BEST / PLAYED / ORIG / ROOT / ST` 多种 value type，按 head 和配置选择；WDL 交叉熵、分类 Q、value-error 均有独立实现。[训练配置](https://github.com/LeelaChessZero/lczero-training/blob/29300bd28564699106774581cd5c745e1ce4a4c6/proto/training_config.proto)；[loss 实现](https://github.com/LeelaChessZero/lczero-training/blob/29300bd28564699106774581cd5c745e1ce4a4c6/src/lczero_training/model/loss_function.py)。这说明可把不同语义显式分开；不是说该仓库每一种可配置项都已在当前生产训练中证明有效。

本项目应该给目标附上 teacher 版本、nodes/depth、root/leaf、视角、翻子库存信息、终局/截断、置信依据。先对固定局面离线比较 depth0 与高预算 teacher 的偏差方向，再考虑 separate shallow/deep head、按 teacher 质量调权或局部 reanalysis。单纯以深度判“可靠/不可靠”不够：搜索预算相同也可能因局面和机会分支覆盖不同而质量悬殊。

对局结果、搜索 Q、教师静态 cp、揭子后条件价值，分别估计不同随机量。把它们都映射进 [0,1] 不会自动使它们变成同一个期望收益。尤其揭子后知道身份的标签，必须对应揭子后输入，或在揭子前按正确条件概率汇总；不可将已见身份的 hindsight 信息无条件灌入揭子前 V。

## 4. 价值饱和：优化问题与目标尺度压缩分开

当前 `p = sigmoid(cp/430)` 把大 cp 差异映成很小的有界效用差异。sigmoid 在实数域严格单调且可逆，不能据此说 cp 信息在数学意义上丢失；实际的 clipping、舍入或有限精度才可能使不同 cp 无法区分。如果模型输出也用 sigmoid、目标用 MSE，logit 梯度含额外 `p(1-p)` 因子：`dL/dz = 2*(p-y)*p*(1-p)`。对相同软目标改为 BCE-with-logits 时梯度是 `p-y`。它可能缓解模型在边缘区的梯度变小，但换 BCE 或 categorical loss **不能自动消除目标尺度压缩、有限精度分辨和教师效用校准的问题**；这些需要分别验证。

[Stop Regressing / HL-Gauss](https://arxiv.org/html/2403.03950) 用分类和 Gaussian soft labels 提升噪声/非平稳价值目标的学习稳定性，证据来自深度 RL 任务；Lc0 也有 categorical Q 配置。可研究两层问题：相同 bounded target 下 MSE/BCE/categorical 的优化对照；另设 score/cp 辅助头，保留风险与尺度信息。分开实验能避免把目标变化与 loss 变化混为一谈。

score 头适合诊断或辅助，不应未经校准就直接替换机会节点的期望收益。通常 `sigmoid(E[cp]/430) != E[sigmoid(cp/430)]`，跨翻子身份应在定义一致的效用域按概率汇总。分布价值头也不自动提供认识不确定性或严格上下界；预测的结果分布含有局面本身的随机性。

[PopArt](https://arxiv.org/html/1809.04474) 是跨任务奖励尺度变化下保持输出的自适应归一化。本项目固定有界效用已经共享尺度，它主要对新增 score 头有参考价值；不能作为每个机会节点独立归一化评分或声称获得校准区间的理由。

校准要按局面/机会类型检查可靠性、Brier/log loss、预测与真实频率，保留 game/deal 层级的相关性。若验证标签只是旧搜索 Q，校准到 Q 只能说明拟合教师；要判断对真实期望收益的偏差，还需独立高质量参考或成对对弈，不能把 teacher agreement 等同真值。

## 5. 稀疏动作 Q：覆盖比增加同类样本重要

KataGo 当前 `loss_qvalues_samplewise` 仅对被访问动作提供目标，胜负 Q 分支按 `sqrt(visits)` 加权并按每局根内和归一化。源码中 score 分支在构造项和归约时各乘一次 `sqrtvisits`，不能概括成所有 Q 项都采用同一种 sqrt 加权。具体倍率是围棋代码细节，不应照搬成揭棋配置。

可借鉴的是记录每个候选动作的 visit 数、目标类型、参考预算和合法 mask，避免把零访问当作零收益。针对当前 root 多候选 Q 稀缺，优先补少量关键候选和翻子库存分支的可比监督；保存近最佳动作间的 gap、排序正确率、rare-good-move recall，而不是只看所有动作平均 MSE。

visits 只是一种搜索分配/噪声代理，受先验、探索和搜索策略影响，并非独立同分布样本数。低 visits 的高 Q 可能是噪声，也可能是低先验好着；简单按 visits 压低权重可能继续强化先验盲区。训练采样要保留无偏基础样本，再单独报告 disagreement/低覆盖补充集的收益。

## 6. 再分析：改进标签，不等于在线搜索加速

KataGo 当前自弈流程对 cheap search 的意外局面执行更完整搜索，替换训练 target/stats，并按 policy/value surprise 选取。`computeValueSurpriseByTurn` 注释还特意区分终局结果 surprise 与同时刻 search-value surprise，避免按事后幸运结果选择局面。[固定版本 play.cpp](https://github.com/lightvector/KataGo/blob/809189164a53404c506b44eeff2401046c8a5b6d/cpp/program/play.cpp)。

[EfficientZero](https://arxiv.org/html/2111.00210) 与 [ReZero](https://arxiv.org/html/2404.16364) 也说明 fresh targets/reanalysis 是独立研究方向。它们主要为 Atari/model-based MCTS，不能证明其学习到的环境模型或复用方式适用于隐藏棋子信息。再分析节省训练或改进 target 也不等于 1 秒内在线搜索更快。

本项目可保留均匀基础样本，再对“新旧策略分歧大、候选动作覆盖少、机会分支贡献不确定”的小子集重搜。选择规则应在结果揭晓前计算，或清楚标注 selection bias；不能只收录事后翻出强子、赢了对局的行动。保持旧标签快照，固定 reanalysis teacher，比对同一输入新旧 target，才能定位目标质量而非样本分布变化。

## 最值得优先做的三个实验

| 顺序 | 方案 | 区分的机制 | 最低必要对照 |
|---|---|---|---|
| 1 | refutation 独立 head + trunk 梯度隔离四臂 | 直接输出接线、共享表示影响、单纯去掉监督 | 当前、关闭、独立 head、独立 head+stopgrad；使用共同 P/V 指标 |
| 2 | 旧/新覆盖回放 × 冻结 P/V anchor | 新域蒸馏不足、旧分布遗忘、旧教师约束过强 | 无 anchor、新域 anchor、混合回放、混合+anchor；固定训练量 |
| 3 | 来源标记的价值目标 + 固定小子集 reanalysis | 标签语义/预算偏差、目标尺度压缩、loss 优化 | 不再只删 depth0；同目标换 loss 与换目标保持 loss 分开比较 |

三类都须用同一模型初始化、优化器状态、数据与顺序、随机性、训练步数、batch/microbatch、loss mask 和归一化。增加计算的方案同时报告等步数和等墙钟结果。至少保留新的独立 board/deal 持出集，战术锁定集只作筛查，相同时间预算的成对对弈才可支撑棋力结论。不要因 16 项总 loss 更低自动替换生产基线。

## 检索覆盖与限制

本支覆盖 15 个来源族：AlphaZero、KataGo、Lc0 training、PPG、CLEAR、Policy Distillation、LwF、PCGrad、GradNorm、CAGrad、多任务优化反证、HL-Gauss、PopArt、EfficientZero、ReZero。检索不只围绕支持某条路线的论文，也读取了反证与算法限制。

约 12 个有结果的 OpenAlex 标题定向检索，逐一查看每组返回的高位条目，再读取论文全文/摘要和代码；初始无有效解析返回的批量尝试不计入覆盖。多个 arXiv HTML 全文、两个会议摘要页、KataGo 当前固定版本训练/自弈源码、Lc0 固定版本源码压缩包、PCGrad 作者实现和 CAGrad 作者仓库已留档。GradNorm 的下载实现是第三方，不能称作者官方实现。AlphaZero 仅在元数据/摘要层面核对，未以其代码作具体结论。

GitHub 公共 API 额度用尽后，转 raw/codeload 获取固定版本；若干请求重置/超时已记录。失败请求不表示项目/论文不存在。这个范围足够形成多路线建议，**不是系统综述，也没有穷尽 GitHub 或所有最新论文**。

具体 URL、阅读层级、版本和结论边界见 `sources.json`；原始请求记录 `retrieval.json`，补充记录 `supplemental_receipts.json`，Lc0 归档记录 `lczero_receipt.json`。部分会议页精确请求 URL 在上下文压缩前未保留，补充记录只保留下载页面元数据给出的 PDF URL，未编造获取链接。所有引用与阅读结论应以固定版本和保存文件为准。
