# KataGo式FFN与归一化融合：独立实现和完整调用实测

2026-12-08，RTX3060 12GB、TensorRT10.4、同第4轮route权重、物理batch32/90token。结论：**单块能提速，本次插件接入没有整网收益，不接网页或生产。** 最终通过原精度门槛的候选完整C++调用2.9431ms，当前快计划2.5863ms，慢13.8%；12组一秒搜索配对N中位比0.9209。这不是棋力实验。

## 当前计划真实热点

精确载入FAST_RUNTIME指定的原计划（SHA `067d857ac0785913bad8a4cb7722ac5741f9a7d4bac772fda691feb6356099ff`），192层、12融合MHA；纯GPU CUDA Graph三轮中位约2.068ms。IProfiler累计6.113ms受同步/插桩扰动，不能当稳态延迟或直接预测加速。层名显示FFN分别执行gate矩阵乘、value矩阵乘＋SiLU/乘法、down矩阵乘；残差＋RMS已有Myelin融合。此次确认当前训练导出是separate FFN，不能用其他packed导出记录替代现状。

## 实现与匹配单块对照

fusion.cu借鉴KataGo的CUTLASS example45双GEMM与SwiGLU epilogue，输入tile共享、两个投影中间值不写全局显存。另写每token一warp的128通道RMS，始终FP32平方和/rsqrt；测试FP16与FP32 GEMM累计。FP32版投影转为half后在float计算SiLU/乘法，不与KataGo原FP16 epilogue逐位等价。plugins.cpp接独立TRT插件，原权重只转置存储，未训练/改结构/删除关系bias。

从精确checkpoint CPU前向捕获12层真实激活，取主干前/中/后3层测试。下表均为FP16输入输出、CUDA Graph，中位微秒；包含投影＋SwiGLU，未含down/全网边界。

| 层 | TRT分开投影 | TRT packed | 双GEMM FP16累计 | 双GEMM FP32累计 |
|---|---:|---:|---:|---:|
| b0_f0 | 49.4 | 36.4 | 27.4 | 34.8 |
| b2_f0 | 49.3 | 43.8 | 26.6 | 34.1 |
| b3_f2 | 48.4 | 36.8 | 23.4 | 31.7 |

FP32累计三层对FP32 GEMM再half投影参考的最大绝对误差均<0.01；该参考隔离累计误差，不是原FP32网络无损证明。RMS与残差RMS也独立核对有限值、FP32参考及half残差精确相同。最初FP32IO TRT与FP16IO自定义的结果保留blocks.json，但不用于上述公平比较；blocks_halfio.json才是匹配表。微基准不能外推整网。

## 完整图与数值合同

| 候选 | 融合MHA | 纯GPU中位ms | 原精度门槛 |
|---|---:|---:|---|
| dual32 | 11 | 2.677 | 未通过 |
| dual32_norm | 0 | 6.098 | 通过 |
| dual32_norm_v2 | 11 | 2.499 | 通过 |
| control | 12 | 2.143 | 未通过 |

原快计划约2.07ms；同直接TRT构建入口control约2.14ms且保留12MHA，说明插件损失不能全归构建入口。dual32只替换12FFN，首版规范输出类型HALF导致Float/Half图类型传播；norm首版甚至破坏全部MHA。v2改为弱类型网络规范FLOAT返回、supportsFormatCombination实际HALF，避免该类型传播，恢复11MHA；只在独立build_v2目录构建，旧失败二进制/计划保留。

最终dual32_norm_v2含12双GEMM＋24RMS插件；相同64真实观察行（两套32行fixture）、logical batch1/7/32/12/32/1变化输入Graph重放。合法mask来自其中32行。最终最大U误差0.00326419、合法概率误差0.00570376、合法argmax差0，原0.01/0.01/argmax0门槛通过，C++独立重放亦通过。当前用户指定快计划原最大先验误差0.01106959>0.01的限制仍记录，未放宽给新候选。

整网中至少1处MHA丢失、插件边界阻断Myelin和新增reformat可见，但没有逐项消融到可给各项损失分配精确比例。不能据此证明融合数学思路无效，也不能把单块更快称为整网提升。没有继续构建FP16累计整网，因为FP32版已显示边界问题且更低精度不能解决这些边界。

## 完整C++和搜索

cpp_full.py保留原ONNX/evaluator对象，只在新启动器注册独立插件，并把已经语义绑定的候选计划复制到独立cpp_cache对应键；该目录仅实验显式覆盖，不可作为普通模型缓存发布。变化输入重放先通过，再执行3组交替顺序完整C++调用，包含输入准备/H2D/Graph/策略收集/D2H/有限值检查。每次核对计划SHA未被ORT重建覆盖。

中位：当前2.5863ms，候选2.9431ms；候选三轮P90为3.3006/3.6155/3.6507ms，未达到稳定3ms要求。父引擎与仅注册插件启动器关闭反馈流水线后两根固定1024 N/Q/推荐完全一致；开启流水线有调度非确定性，不能要求逐位相同。

搜索沿用相同全部搜索对象/单主搜索核/8准备线程，共用各自固定计划，6普通中局红黑各3×2搜索seed×开关，共24根串行，内部1000ms/总N≤10000。12配对N中位比0.9209，约少7.9%；9组减少3组增加。样本小且同一秒也受CPU与图形状影响，该数字只表示本次吞吐观察，未作教师复核/对砍，不解释选着棋力。

## 复现和保护

工具：profile_current.py、prepare_blocks.py、probe_blocks.py --half-io、full_plan.py/launch_build.py、probe_full.py、cpp_full.py、search_probe.py。build.py默认构建v1，--v2单独构建v2，不能覆盖已绑定计划的DLL。依赖在D:/JieqiKatagoFusion20261208/dependencies，CUTLASS3.5.1与TRT10.4头文件下载档案及逐文件SHA绑定，不安装/升级全局软件；本机既有MATLAB内CUDA12.2和MSVC用于编译。第一次nvcc include/PATH/cudadevrt缺失已通过显式参数解决；全部日志保留。

verification.json核验601保护文件，包括574冻结基线、生产指针、当前权重/ONNX/计划、UI引擎及页面；网页busy/revision变化会等待或终止GPU子任务，本次始终revision8069。训练数据/棋谱/回滚未改。所属GPU测试已退出，网页原游戏/分析服务保留。0训练、0生产/冻结替换。
