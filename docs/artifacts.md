# 材料与身份

**简体中文** | [English](en/artifacts.md)

| 文件 | 用途 |
|---|---|
| PUBLISHED_NETWORK.json | 发布SP1的PT/ONNX身份与历史事件。 |
| bin/windows-x64/build.json | 当前便携引擎及对应源码SHA。 |
| native/source_provenance.json | 原生源码来源及便携修改。 |
| records/identity.json | 三个历史事件与逐局原始SHA。 |
| BASELINE.json | 历史冻结CNN身份；基线目录只有元数据。 |
| PRODUCTION.json及历史identity文件 | 原报告的版本证据，不用于启动当前公开版本。 |
| PUBLIC_REPOSITORY_MANIFEST.json | 当前发布文件及Git规范化字节SHA，不包含清单自身。 |
| docs/publication-redactions.json | 个人路径替换涉及的公开副本及原SHA。 |

默认发布模型为SP1。后续第4轮权重、训练数据、设备TensorRT计划、GPU运行库和用户个人存档不包含；运行库从官方依赖安装，设备计划在本机生成。

`examples/selfplay_smoke/`是新生成的6盘工程样例，不是原始训练库；`learning/`及tools下的自训练入口无需原训练库即可开始新一轮。输出写入被Git忽略的runs/或.runtime/，候选模型自带bundle.json身份。

历史报告可能引用未公开的大文件。当前原生目标可独立构建，但历史实验脚本不保证无需外部数据即可重跑。工程验收和历史棋力结果分别记录。

许可及第三方例外见 [LICENSING.md](../LICENSING.md)。
