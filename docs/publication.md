# 发布范围

**简体中文** | [English](en/publication.md)

| 材料 | 位置 |
|---|---|
| SP1原始训练checkpoint与ONNX | models/sp1/；PUBLISHED_NETWORK.json记录身份。 |
| 可运行源码与Windows引擎 | native/src/、CMakeLists.txt、bin/windows-x64/；含源码、构建SHA与规则依赖。 |
| 安装与人机功能 | runtime/、tools/、ui/；[运行指南](runtime.md)说明CPU/GPU安装、分析与摆棋。 |
| 历史对局 | [records/](../records/README.md)；717局已终局记录，分别说明模型、成绩和协议限制。 |
| 研究与验证 | maintenance/；[研究状态](research-status.md)、原报告与[运行验收](../maintenance/20261210_public_runtime/README.md)。 |
| 自我对弈与训练 | learning/、tools/learning_cycle.py及[自训练指南](learning.md)；examples/提供真实小样例。 |
| 许可与署名 | [授权范围](../LICENSING.md)、[第三方说明](../THIRD_PARTY_NOTICES.md)、[贡献者与致谢](../CONTRIBUTORS.md)。 |

仓库不包含原训练库、其他历史模型、GPU运行库和设备TensorRT计划；包含6盘新生成的工程样例。Windows CPU/CUDA/TensorRT已有运行验收，完整自训练链路另见对应记录；Linux尚未实测。便携引擎与历史比赛程序分别记录身份，历史成绩不能直接归给新的构建。

部分历史源码与元数据中的个人路径已替换为通用占位符，修改前后SHA见 [公开副本修改清单](publication-redactions.json)。原历史哈希仍标识当时的原件；717局逐着棋谱保持原始字节。历史脚本供研究参考，当前运行入口以tools/play.py和运行指南为准。

早期传输压缩包与还原流程已退出当前发布内容。详细文件范围和SHA见根目录PUBLIC_REPOSITORY_MANIFEST.json。
