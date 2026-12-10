# 推理融合、动态关系偏置与完整延迟：扩大联网核查

2026-12-09。本支只读联网资料和已有本地实验记录，没有编译、加载GPU、生成新计划、测速或恢复已停止任务。目标是筛选兼容方向，不是宣布某个后端更快。

**最有价值的新发现是 Lc0 的 C++ CUTLASS attention 路径确实接收逐 batch/逐 head 的加性 bias；这比只看 FlashAttention 名字更贴近本项目。但是其实现写死64格，不能直接搬来90格；更不能据接口兼容推断会快于当前12MHA计划。**

## 本项目真正需要的算子合同

当前网络不是无偏置的大语言模型注意力：90 token、4头、head_dim32、12个注意力单元，每层有随局面变化的 `[B,4,90,90]` 公开关系偏置；输入还经过2D RoPE。部署是Windows、RTX3060、固定物理batch32，TensorRT10.4/ORT1.20.2，已用FP16、packed QKV、CUDA Graph和异步输入输出。云端RTX5090训练速度不能代表本机后端收益。

目前完整C++固定32调用约2.5—2.6ms，纯GPU约2.0—2.1ms，数字来自已有配对记录，本轮未刷新。原插件FFN单块约快30—35%，整网却2.9431ms对2.5863ms，并出现12MHA降11；说明跨算子布局/精度/融合边界成本可能抵消局部收益。用户之后已停止后续融合工作，停止状态保持。本次没有拿未完成的后续目录当已完成收益。

来源与快照逐项见 `sources.json`，原始文件、响应URL、SHA和错误见本目录及 `*.receipt.json`。

## 可以比较的五条路径

| 路径 | 实际读到的支持 | 与本项目的距离 | 本次判断 |
|---|---|---|---|
| Dao-AILab FlashAttention标准CUDA接口 | FP16/BF16、Ampere及以后、head_dim32在支持范围；causal/window/ALiBi等指定偏置 | 所阅主接口没有任意动态dense bias参数；ALiBi不等于关系bias；Windows支持仍需验证 | 不能把名称相同当作直接替换 |
| FlashAttention仓库experimental Triton实现 | 明确支持attention bias和任意序列长度 | 作者明确实验性、部分head_dim race风险、与标准CUDA实现不是同一合同；本机Windows/C++桥接未验证 | 可读算法，不列首选生产方案 |
| xFormers v0.0.28.post3 CUTLASS | `SUPPORTED_ATTN_BIAS_TYPES`含`torch.Tensor`，有head_dim32测试项，支持CUDA/FP16 | bias stride/alignment须满足要求；90长度可能要扩底层stride再切片，不能随意padding改变softmax；Python运行栈及C++部署成本 | 适合做语义原型/参考，不保证整网更快 |
| Lc0 C++ CUTLASS | `attn_bias_ptr`及B/H/M stride，Sm80，FP16和编译开关下BF16；其FP32 wrapper明确抛不支持；实际棋类工程 | `num_queries/num_keys=64`和多处64 stride硬编码；必须通读内核支持检查，适配90与现有布局 | 最贴近C++ dense-bias参考，先查可适配性 |
| cuDNN frontend SDPA / PyTorch FlexAttention | v1.12头文件有Bias input；Flex用`score_mod(score,b,h,q,k)`表达动态偏置并编译融合 | cuDNN具体engine/版本/设备支持、90形状、Graph capture、额外reformat未知；Flex需torch.compile/Triton，不等同可直接装进TRT插件 | 备选参考与原型；没有本机性能证据 |

特别注意xFormers固定版和main版不同，不能用main当前实现概括旧环境所有后端。cuDNN“旧Attention文档URL”本次HTTP200却重定向到overview，**不是已取到算子支持矩阵**；相关结论只取固定源码，当前设备/版本支持留作待验证。

## 为什么KataGo经验不能直接变成我们倍数收益

[KataGo固定源码](https://github.com/lightvector/KataGo/tree/95923f577c95b7315f77ebec2ba6f13fa6f726ec/cpp/neuralnet)有注意力、SwiGLU/FFN、norm/残差与布局优化。我们已有12MHA融合与Graph，因此再宣称“加入FlashAttention/CUDA Graph可提升1.2—2倍”会重复记账。其attention入口没有本项目任意动态关系bias的完整合同。

KataGo的双GEMM加门控思路可以参考；本项目已有局部快、整体慢的直接反证。应该比较完整block输出布局、下游精度、reformat和MHA融合计数，而不是再拿独立FFN微基准决定替换。若为了适配fast kernel删除关系bias或换主干，那是网络行为和训练问题，必须另列实验，不能当作等价推理优化。

## TensorRT文档对“融合丢失”的实际帮助

[官方优化说明](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html)解释了layer/pointwise fusion、布局、批次和CUDA Graph；[精度说明](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/accuracy-considerations.html)明确FP16范围/ULP与混合精度取舍。它们说明排查维度，不能证明本项目12→0或12→11具体是哪条pattern失配。

现有同ONNX/甚至同ORT子图能建出不同融合计数的快慢计划，排除了“仅由网络拓扑不同”解释融合变化，应优先调查构建精度、布局和tactic；完整延迟还须控制设备负载、时钟与运行状态。目前没有定位唯一触发。因此下一次若获准继续，应保存ONNX、ORT子图、模型/权重、TRT/驱动、构建选项、timing cache、每层精度/format/tactic与engine inspector结果的联合指纹。目标是从可重复的最小差异解释融合变化，而不是相信改文件名、重复构建自然能得到可靠部署合同。

ORT的engine/timing cache和子图诊断选项有助复现，但它的官方页面随版本变化；本项目10.4/1.20.2只采用实际支持的选项，不照抄latest全部配置。自定义插件的边界即使数值等价，也可能多reformat、阻断融合、增加同步；插件选择必须比较整个调用链。

数值验收至少检查变输入重放、legal mask后的policy概率/argmax/value、根先验和同预算搜索分配。当前快计划合法先验最大误差约1.107个百分点，超过原1个百分点门槛，已获用户允许使用；这个限制保留，不能改写成“通过原精度线”。FP32累计也不自动恢复整个FP32网络，BF16也不天然更精确。

## 三步研究优先级，不是本轮执行计划

1. **先比较适配合同和完整图边界。** Lc0/CUTLASS与xFormers提供dense-bias实例；枚举90×90、H4、D32、batch32、stride、scale/bias顺序、FP32累计及输出布局。优先用现有中间张量验证等价，再考虑代码；本轮未做验证。
2. **精确定位已有融合失效。** 对快慢计划保存逐层差异，找最早precision/layout/tactic改变和新增reformat。一次只改一个边界，不同时换注意力、FFN、RMSNorm。
3. **以完整C++和1秒搜索判收益。** 分开kernel、block、纯GPU、含输入/策略收集的C++延迟，再看同时间有效NN、真实N、截止超时和配对选着。没有完整收益就不启用，即使单核快30%。

当前没有足够证据推荐换Transformer架构来解决后端问题，也没有根据要求增加CPU图线程。新后端的微基准收益和棋力收益是两个门槛。

## 检索覆盖和局限

覆盖10个工程项目/来源族：FlashAttention、xFormers、PyTorch/FlexAttention、cuDNN frontend、CUTLASS、KataGo、Lc0、TensorRT、ONNX Runtime、cutechess。cutechess只读README作配对评估工具参考，没有据此声称原生支持揭棋规则。代码深读仅限所存具名文件，没有审计整仓库。

GitHub四组issue查询分别命中11/8/9/49条，取回10/8/9/10条；`incomplete_results=false`不等于已取全所有页。只作发现线索，不把37条摘要当37份已验证解答。GitHub core限额、若干路径404/超时、latest页面重定向均保留。三组Crossref定向关键词返回高位条目未有效匹配目标论文，**没有把这些返回计作相关论文覆盖**；后端判断依据官方代码与文档。公开main字节快照保留SHA，不保证later HEAD与下载时完全相同；关键适配判断尽量用固定tag/commit。

本支是跨实现、带反例的扩展调查，仍不是穷尽GitHub或所有CUDA后端的性能排名。不存在本轮新GPU结果。
