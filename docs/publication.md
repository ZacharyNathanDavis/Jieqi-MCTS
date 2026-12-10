# 发布范围

参考Yuan-Bai/jieqi-lab的代码+文档+配置+测试+研究状态组织方式，使用自己的源码和记录，没有复制其实现或宣称等价能力。
由于既有Python导入和证据链接依赖maintenance目录，先保留相关原路径，再用docs提供统一导航。
没有为整洁而重写算法、迁移原始训练数据或替换冻结基线。
最初手机发布包通过Actions校验和展开文件。现在直接维护源码，旧工作流与传输zip仅为首次导入历史；不要再运行旧还原流程覆盖新代码。
项目默认许可为GPL-3.0-or-later，既有MIT源码与第三方原许可保留；权重、文档与历史记录范围见根目录LICENSING.md和逐文件LICENSE_SCOPE.json。

## 本次发布材料与说明

| 材料 | 位置与说明 |
|---|---|
| 对砍jqe所用SP1原模型 | models/sp1/；PUBLISHED_NETWORK.json记录PT/ONNX身份，未发布后续第4轮权重。 |
| 可运行源码与Windows引擎 | native/src/、CMakeLists.txt、bin/windows-x64/；含对应源码、构建SHA、规则依赖及许可。 |
| 安装、CPU/GPU、对弈与分析 | [运行指南](runtime.md)；说明CUDA/TensorRT依赖、现场缓存、摆棋和本地存档。 |
| 历史对局 | [records/](../records/README.md)；717局已终局记录，分别说明事件、模型、成绩及协议限制。 |
| 研究结果与局限 | [研究状态](research-status.md)、原维护报告与[工程验收记录](../maintenance/20261210_public_runtime/README.md)；负结果和停止状态保留。 |
| 授权与署名 | [授权范围](../LICENSING.md)、[第三方说明](../THIRD_PARTY_NOTICES.md)、[贡献者与致谢](../CONTRIBUTORS.md)。 |

这是一份选定范围的公开研究仓库；[材料说明](artifacts.md)明确未收录的训练数据、其他权重、运行库与设备计划。Windows CPU/CUDA/TensorRT已有工程验收，Linux尚未实测；便携引擎不等于历史比赛exe，工程验收也不证明棋力提高。

GPT / Codex作为AI辅助贡献者参与的范围和维护者致谢已在贡献者文档公开，不代替上游原作者署名。
