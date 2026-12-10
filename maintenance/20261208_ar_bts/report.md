# AR-BTS一秒独立筛查结果

2026-12-08，按用户同意推进。24普通中局、独立发牌/红黑各12，3种子×4模式，共288根。主测与对照同第4轮快计划、1000ms内部截止、总真实模拟≤10000、单GPU进程。没有训练或整局比赛，冻结基线与生产保持。

**结论：本轮固定参数下未显示净质量收益，不建议启用。** 完整AR-BTS主推荐为6次≥100cp改善、10次退步，分别涉及4/5处独立局面；保持最大N的选择器对照也偏负面。样本和有限教师预算不能证明AR-BTS整个算法类别无效；本次未调参或作整局棋力验收。

## 结果

| 模式 | 模拟中位 | 配对模拟比 | 触顶/72 | 返回毫秒中位/最大 | 对原版主推荐评分 |
| --- | ---: | ---: | ---: | --- | --- |
| 原PUCT/递归Q/最大N | 10000 | 1.000 | 38 | 1000.5/1075.6 | {'same_move': 72} |
| PUCT/平均回报/最大N | 10000 | 1.000 | 65 | 960.1/1045.6 | {'same_move': 66, 'worse100': 2, 'excluded': 2, 'better100': 1, 'small': 1} |
| BTS/递归Q/最大Q | 10000 | 1.000 | 41 | 1004.8/1049.3 | {'same_move': 35, 'small': 10, 'better100': 7, 'excluded': 12, 'worse100': 8} |
| AR-BTS/平均回报/最大Q | 10000 | 1.000 | 62 | 967.2/1041.6 | {'same_move': 36, 'small': 8, 'better100': 6, 'worse100': 10, 'excluded': 12} |

评分为ABJ2双方动作各2097152节点、共同完成exact深度的候选−对照cp差，≥100cp分别记好/差；杀棋、原生大分、公开循环敏感、无共同有效深度单列excluded，不当0分。完整行动者观察/库存/时钟/历史已核对。三个种子不是三盘独立棋，不能用计数直接换胜率或Elo。

AR-BTS主推荐改变16/24位置；有≥100cp改善的独立位置4处、退步5处。未根据这些结果再调温度、先验权重或最终阈值。

## 分解对照

下表比较同一种回传与同一种最终规则下的选择器，或保持选择器/最终规则而改变回传。沿用同一批动作教师收据，无额外搜索；作为机制诊断，不作独立预注册显著性检验。

| 对比（后者−前者） | 评分 |
| --- | --- |
| selector_recursive_maxN | {'same_move': 44, 'small': 7, 'excluded': 11, 'worse100': 8, 'better100': 2} |
| selector_average_maxN | {'same_move': 49, 'small': 2, 'better100': 2, 'excluded': 10, 'worse100': 9} |
| selector_average_maxQ | {'same_move': 46, 'small': 8, 'better100': 7, 'excluded': 7, 'worse100': 4} |
| backup_PUCT_maxN | {'same_move': 66, 'worse100': 2, 'excluded': 2, 'better100': 1, 'small': 1} |
| backup_BTS_maxQ | {'same_move': 52, 'small': 3, 'worse100': 11, 'excluded': 3, 'better100': 3} |

每棵树两种最终推荐均保存，未制造/重分配访问数。主AR-BTS确实按最大平均Q选招，未仅将原PUCT换softmax后继续最大N。

同为平均回报且最大N时，BTS相对PUCT为2好9差；同为递归Q且最大N为2好8差，说明退步不能全归因于最终最大Q规则。同BTS和最大Q而将递归值换平均回报为3好11差。另一方面，同平均回报且最大Q时BTS相对PUCT为7好4差，显示因素之间有交互，不能从这批统计直接声称已定位唯一原因。

AR-BTS有17/72棵树的最大Q与最大N不同，最终所选动作最少23访问；这只是低样本推荐风险线索，不等于已证实错误来源。原PUCT主选动作最少1265访问。平均回报两组更常触及1万次上限，但配对N比中位均1；不能据此宣称固定预算外会获得相同比例提速。

## 适配与依据

[完整论文](https://arxiv.org/html/2404.07732v1)附录B.1式28—31：平均实际回报、衰减温度、最终argmax平均Q。D.5.1原Go奖励±100，温度初值1/epsilon.001/先验权重1；本实验保持±1，因此温度初值.01，未访问初值为居中log先验/100。官方代码使用1/sqrt(1+N)，本次一致；论文用1/sqrt(N)简写。

这是共享信息集Graph与batch32/虚拟损失适配，非原围棋实现逐位重现。BTS递归Q对照仍是本项目访问加权递归值，不是原BTS的Bellman动作max。原机会抽样分布、双方私有库存条件不变；不在每个隐藏世界独立选最佳着。假设、参数及官方代码取回范围见[README](README.md)。

使用已有W/N路径平均回报省去递归值更新/失效开销，但其目标包含早期较弱续行，也可能出现历史回报滞后。增多模拟、值更平滑、Q更高都不能单独说明选招更强。此版没有复现论文别名采样吞吐优化。

## 工程验收

- 2000随机策略独立长双精度参考/归一化/平移/正支撑、20万次抽样、温度衰减及原Graph合同通过。
- 4位置原off与部署exe固定1024根统计/落子一致；4位置平均值PUCT与部署exe对应关闭recursive-Q一致；两BTS模式4位置各重复固定1024完全一致。
- 全288根真实N守恒、停止0；594保护文件含574冻结文件前后SHA保持，完整输入/原棋谱身份一致。
- 同epoch04模型dcb04d96…、快计划067d857a…、12MHA。此前先验误差0.01106959超过旧0.01门槛的限制保留；按用户“都用快计划”用于实验，无生产晋升。

## 逐局面（3种子主推荐）

| 局面 | 原版 | AR-BTS | AR-BTS评分 |
| --- | --- | --- |
| bts_g10267_p50 | i0h0, i0h0, i0h0 | i0h0, i0h0, i0h0 | same_move:0, same_move:0, same_move:0 |
| bts_g10235_p30 | d0e1, d0e1, d0e1 | e2e3, e2e3, e2e3 | small:-27, small:-27, small:-27 |
| bts_g10169_p43 | f9e8, f9e8, f9e8 | a9a5, a9a5, a9a5 | better100:151, better100:151, better100:151 |
| bts_g10187_p35 | d9e8, d9e8, d9e8 | c6c5, d9e8, d9e8 | worse100:-232, same_move:0, same_move:0 |
| bts_g10166_p53 | f9e8, f9e8, f9e8 | e7e8, g6g5, e7e8 | excluded, excluded, excluded |
| bts_g10003_p46 | h0h5, h0h7, h0h5 | a0d0, h0h5, h0f0 | worse100:-178, worse100:-100, worse100:-357 |
| bts_g10280_p32 | f0e1, f0e1, f0e1 | h0f1, f0e1, f0e1 | small:3, same_move:0, same_move:0 |
| bts_g10039_p35 | a9b9, a9b9, a9b9 | a9b9, a9b9, a9b9 | same_move:0, same_move:0, same_move:0 |
| bts_g10056_p41 | f8e6, f8e6, f8e6 | i5h4, i5h6, c7e6 | excluded, excluded, excluded |
| bts_g10093_p70 | c5e6, c5e6, c5e6 | c5e6, c5e6, c5e6 | same_move:0, same_move:0, same_move:0 |
| bts_g10179_p42 | g2g3, i4h5, g2g3 | i4h5, g2g3, g2g3 | better100:114, worse100:-114, same_move:0 |
| bts_g10099_p38 | c0e2, c0e2, c0e2 | c0e2, c0e2, c0e2 | same_move:0, same_move:0, same_move:0 |
| bts_g10106_p34 | e0f0, b0c2, e0f0 | e0f0, e0f0, e0f0 | same_move:0, better100:665, same_move:0 |
| bts_g10232_p61 | g9e7, g9e7, g9e7 | g9e7, g9e7, d6c4 | same_move:0, same_move:0, better100:611 |
| bts_g10191_p47 | b7b2, b7b2, b7b2 | b7b2, b7b2, b7b2 | same_move:0, same_move:0, same_move:0 |
| bts_g9_p35 | g6g5, g6g5, g6g5 | g6g5, i0h0, a9b9 | same_move:0, worse100:-294, worse100:-188 |
| bts_g10089_p48 | f0e1, f0e1, f0e1 | f0e1, f0e1, f0e1 | same_move:0, same_move:0, same_move:0 |
| bts_g26_p37 | a9a6, a9a6, a9a6 | a9a6, a9a6, a9a6 | same_move:0, same_move:0, same_move:0 |
| bts_g10095_p66 | h8h9, h8h9, h8h9 | i7h6, e3e4, e3e4 | excluded, excluded, excluded |
| bts_g10078_p38 | d0e1, g8f7, g8f7 | g8f7, g8f7, g8f7 | small:-39, same_move:0, same_move:0 |
| bts_g10133_p44 | g5f5, g5f5, g5f5 | b0c2, b0c2, b0c2 | small:-75, small:-75, small:-75 |
| bts_g10108_p37 | d9e8, d9e8, d9e8 | g8g2, g8g2, g8g2 | worse100:-486, worse100:-486, worse100:-486 |
| bts_g10202_p49 | i9f9, i9f9, i9f9 | a5a8, a5a8, a5a8 | excluded, excluded, excluded |
| bts_g10142_p59 | f9e8, f9e8, f9e8 | f9e8, f9e8, f9e8 | same_move:0, same_move:0, same_move:0 |

所有逐根压缩日志、精确Q/N/先验/结果身份数、两种最终推荐、启动后端、教师强制日志/评分和对照拆解保留。此24位置是相对所列研究排除集的新发牌档案留出，不声称全项目从未出现；ABJ2/2M是有限预算代理，不能视作真实游戏Q。尚未跟踪关键反击首次出现时间，也未跑相同固定N质量主试验；不由本筛查外推整局棋力。
