# KataGo Transformer推理加速：官方实现与本项目适配

2026-12-08联网核对官方release、master源码和PR1282。源码固定在commit `95923f577c95b7315f77ebec2ba6f13fa6f726ec`，8个成功读取文件的URL/SHA保存在sources.json；release原文在releases.json，PR完整回执在pr1282.json。本次只读调研，未运行下载源码、GPU测速、构建、训练或更改当前界面/推理计划。

**结论：能借鉴，但已有优化不能重复计入收益。优先检查当前真实训练权重计划的FFN、RMSNorm及残差/布局小算子，再决定做插件或独立CUDA对照；不预设整体2倍提速。** 我们现在已经使用FP16、固定32、CUDA Graph、async IO、合并QKV、冻结RoPE/关系表、标准SDPA导出，并有12个TRT融合MHA。KataGo的自定义注意力不直接接受我们的逐层动态关系偏置，不能原样替换。

## 官方发布说明与精确代码

[v1.18.0](https://github.com/lightvector/KataGo/releases/tag/v1.18.0)明确列出批量/融合矩阵乘、custom flash attention、融合FFN、减少CPU/GPU同步，并报告其Transformer整体搜索在不同GPU上快1.2—2倍，新GPU收益较大。这是KataGo自身版本对比，模型/棋盘/GPU/原后端不同，不能转用为本项目提速预测。官方还建议实测每GPU两个NN server线程；这指推理服务并发，不是共写搜索图的4线程。

[v1.18.2](https://github.com/lightvector/KataGo/releases/tag/v1.18.2)建议NVIDIA Transformer使用新CUDA/cuDNN后端作比较，cuDNN>=9.8；强GPU上可能快于TRT，未声称普遍必胜。该版本新增的Turing(sm75)加速主要针对RTX20xx/T4，并非本机RTX3060的新能力。当前成功读取的master在该release之后，以下代码细节以固定master为准，避免混称某个release的逐项内容。

### 1. Tensor Core FlashAttention

[cudaflashmma.cuh](https://github.com/lightvector/KataGo/blob/95923f577c95b7315f77ebec2ba6f13fa6f726ec/cpp/neuralnet/cudaflashmma.cuh)使用mma.sync、共享内存K/V分块、寄存器Q和FP32在线softmax，减少显式S×S中间矩阵的全局内存读写；sm80+使用cp.async，sm75另有同步拷贝路径。支持head_dim32/64和FP16输入，QK/PV可选择FP16或FP32累计。

接口只有每位置mask `[B,S]`，没有逐头完整加性bias `[B,H,S,S]`。我们模型的90×90公开关系偏置随局面和层变化，语义必须保留；不能把关系偏置删掉只为了接内核。90token可由其尾部谓词思路处理、head32在形状范围内，但这只说明部分几何条件匹配，不证明原内核可直接正确执行我们的模型。90token相较围棋361token，S×S存储节省的绝对量也不同。

### 2. 融合FFN

[cudafusedffn.cu](https://github.com/lightvector/KataGo/blob/95923f577c95b7315f77ebec2ba6f13fa6f726ec/cpp/neuralnet/cudafusedffn.cu)基于CUTLASS dual-GEMM：两个投影共享输入tile，SwiGLU在epilogue中完成，`kStoreD0=false/kStoreD1=false`，中间投影不写回全局显存。源码记录在所测KataGo FFN形状上比其未融合的两次cuBLAS+SwiGLU序列快1.4—1.9倍；这是局部内核对比，不是整网或搜索提速。

我们已有单个packed up_gate线性投影，不能拿KataGo的“两次独立GEMM”作本项目现状。增量价值是把现packed投影之后的SiLU/乘法等临时张量进一步融合。当前NBT3内部128、FFN256、batch32×90=2880行，维度较规整，值得用真实权重作单块对照；需实际运行其shape/设备probe，不能只按整除关系宣布支持。RTX3060为sm86，满足CUDA/CUTLASS版本中的架构前提，但tile效率还取决于较小的K/N。

该FFN实现使用FP16累计。数学上保持网络功能不代表逐位数值等价，且我们的现有快计划已有先验精度边界问题。应把累计精度单独列为实验因素，保留FP32参考，验证真实局面下价值、合法策略分布、argmax和有限值；不直接接受换精度后的微基准收益。

### 3. 合并投影、布局、归一化与残差

[cudaandrocmbackend.inc](https://github.com/lightvector/KataGo/blob/95923f577c95b7315f77ebec2ba6f13fa6f726ec/cpp/neuralnet/cudaandrocmbackend.inc)将batch×棋盘token展平作矩阵乘，合并QKV，并让后续RoPE/attention按stride读取同一buffer内切片，减少重排和额外kernel。Transformer主干保持NHWC/BSHD。

同文件及[cudaandrocmhelpers.inc](https://github.com/lightvector/KataGo/blob/95923f577c95b7315f77ebec2ba6f13fa6f726ec/cpp/neuralnet/cudaandrocmhelpers.inc)有专用RMSNorm、RoPE、残差相加/归一化路径。CUDA与ROCm的具体融合不相同，例如代码中的部分GEMM epilogue/RMS融合只在HIP宏下启用，不把所有ROCm优化说成CUDA已采用。

我们已有[B,90,C]主干、合并QKV、常量RoPE和关系查表，[11月23日记录](../20261123_nbt_speed/README.md)、[11月26日记录](../20261126_nbt3_hotspots/README.md)保留其验证。新的可查热点是当前计划是否仍有多次独立Reduce/Mul/Add、类型转换和临时张量，而非再次宣称NHWC/QKV是新增优化。

### 4. CUDA Graph、缓冲与推理服务

KataGo按batch大小缓存计算图，第一次做scratch/库初始化，第二次再capture；缓存buffer稳定，避免推理热路径反复分配及设备级同步。小batch减少launch开销，官方源码不把大batch也默认说成显著受益。我们已经有固定32的CUDA Graph和异步流水线，新增方向可考虑真实logical batch1/8/16/32独立计划/图或双服务对照，但要把搜索反馈时延和GPU竞争一起测，不能只比GPU峰值吞吐。

KataGo的NN server并发并不等于搜索图多线程，也不等于给三个独立副图增加免费的网络计算。我们此前1主3复核总预算下没有净收益的证据保持。

## 当前项目的差异与建议顺序

当前runtime以ui/jieqi_ui.py和FAST_RUNTIME.json为准：第4轮网络、TRT10.4/ORT1.20.2历史构建、物理batch32、12融合MHA。本项目已有完整C++固定32约2.55ms的记录，非本次新测。快计划先验最大误差0.01106959超过原0.01门槛，按用户明确“都用快计划”保留；任何新后端仍需独立精度验收。

1. 对当前精确训练权重和已用快计划获取热点；分清稳态完整C++时延与扰动较大的层profile。旧随机网络上的FFN占比不能当当前占比。
2. 单独对照FFN投影＋SwiGLU、残差＋RMSNorm，保持原权重和输出合同，先核精度再测完整网络/搜索。独立插件或原生小模块均需核算与TRT切分造成的边界成本。
3. 若注意力仍占主要时间，再考虑支持完整动态关系bias、90token尾部和head32的专用内核/插件；已有12MHA，需证明比当前融合计划更快。
4. 将当前TRT与成熟的新CUDA/cuDNN路径作独立后端比较。升级到TRT10.16或cuDNN>=9.8只是候选环境，不原地更新生产库。不是仅把DLL升级就会自动获得KataGo专用FFN/attention。

固定32、完整传输/策略收集/有限值检查、变输入验证和相同1秒搜索均需纳入最后评估。我们本机GPU是RTX3060；之前云端5090是另一环境，后端计划和速度不能跨卡复用。

## 旧PR状态纠正

[PR1282](https://github.com/lightvector/KataGo/pull/1282)本次实时API返回closed、merged=false、merged_at=null（2026-11-30关闭）。旧本地记录中的“open未合并”是当时状态，不再当成当前状态；当前master包含哪些优化以上述固定源码为证据，不称它们由该PR已合并。其标题中的13%亦不作为本项目速度估计。

本次没有启动性能基准、训练、对砍或修改推理/搜索。所有外部源码只作参考快照；原有基线、权重、运行计划和失败证据保持。
