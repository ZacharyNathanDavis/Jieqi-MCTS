# 架构概览

**简体中文** | [English](en/architecture.md)

输入：行棋方观察18×10×9棋盘和20全局量，不输入裁判暗子真排列。
发布SP1：NBT3外宽256/内宽128、4组×3内块、4头×32、90token、RMSNorm、SwiGLU与学习2D RoPE，部署参数2,542,545。
每层包含动态逐头公开关系bias；不能将ALiBi/padding mask当等价替代。
后续路径读出增加走法路径上下文与4×32查询价值，部署参数2,631,252；该后续结构不用于本次发布权重。
训练包装含辅助头；在线主要消费P/V，16项训练改善不自动成为在线决策改善。

搜索：行动者信息集Graph/Chance、完整世界一致采样、PUCT、访问加权recursive-Q、最大真实N推荐。
SP1比赛预算1000ms、模拟保护上限10000000、深度16、batch32、root_recent=apply；不能混同后续UI的≤10000上限。
配套搜索来源在maintenance/20261130_enable_recent_root/source，结合build_identity.json核对；后续UI另有连续分析入口。
当前派生UI源码与search/source开发源码分开保留，并非相同构建；看代码地图与identity.json。
当前主搜索图使用单线程；局面准备线程与GPU服务另行工作。

估值U是当前搜索utility，不是校准胜率；访问数不是独立样本数。不同私有条件的V不直接互换。
详细问题和证据见docs索引；历史完整设计文档“搜索与网络架构设计_20261112.md”包含不同代次，不能全当当前配置。

公开可运行目标为native/src与CMakeLists.txt，使用发布SP1网络。runtime/engine.py校验模型、规则和引擎SHA，并选择CPU/CUDA/TensorRT；Windows构建记录在bin/windows-x64/build.json，源码来源及便携修改在native/source_provenance.json。
网页存档、重放种子和用户棋局留在.runtime；设备计划缓存不进入Git。

公开自训练链路使用同一便携引擎与发布NBT3结构。每盘先记录行棋方观察、完整合法动作和真实根访问数，再由独立无网络裁判从发牌种子完整重放。训练/验证按整局种子划分；P目标是归一化访问数，V默认是行棋方终局分数。训练checkpoint保留AdamW、RNG及batch游标；导出bundle记录新模型SHA，通过实际输入数值对照后才用于候选评测或网页。学习循环只产出候选，不改发布SP1或冻结基线。
