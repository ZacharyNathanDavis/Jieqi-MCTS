# 授权范围 / Licensing

**简体中文** | [English](LICENSING.en.md)

自2026-12-10起，项目权利人授权下列规则适用于本仓库发布内容。

## 默认：GPL v3或更新版本

除下面明确列出的既有许可和第三方材料外，本项目原创代码、脚本、网页、配置、Markdown文档与原创研究报告采用 **GNU General Public License version 3 or any later version**，SPDX标识 **GPL-3.0-or-later**。完整条款在根目录 [LICENSE](LICENSE)。

本项目是自由软件；你可以依照自由软件基金会发布的GPL第3版或任何更新版本重新分发和修改。分发时须满足GPL的相应源码、许可与通知要求。本项目不提供担保；完整免责及条件以英文LICENSE为准。商业使用允许，公开分发修改版须遵守相同许可要求；GPL不要求将仅供私人使用的修改公开。

The project-owned material without an explicit exception is licensed under the GNU General Public License, version 3 or (at your option) any later version. See LICENSE for the complete terms. Copyright remains with the respective authors.

## 已有MIT与第三方例外

- 文件头已标记 `SPDX-License-Identifier: MIT` 的105个原源码保留MIT授权，未撤销既有许可，也未改写原证据源码。全文见 [LICENSES/MIT.txt](LICENSES/MIT.txt)；文件头和来源里的原版权通知仍须保留。
- `native/src/vendor/abj_native/`：AB-JChess、Pikafish、Stockfish衍生规则源码沿用GPL-3.0-or-later；保留AUTHORS、Copying.txt和原文件通知。其内jqe来源的MIT许可保留于LICENSE-jqe-MIT.txt。
- `native/vendor/onnxruntime/`：Microsoft的ORT头文件和导入库保持MIT，内嵌浮点转换例程保留Fabian Giesen许可。见该目录LICENSE、原文件头及 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 外部论文、项目、链接及在报告中引用的第三方表达仍由原权利人按原条件授权；本项目只对自己的说明、分析和修改授予许可。引用链接不表示其目标内容一并采用本项目许可。
- 许可证全文和原作者清单按各自原通知保留；不将本项目GPL声明套用于许可文本本身。

MIT组件可与GPL软件组合；组合后的原生引擎整体按GPL-3.0-or-later分发，MIT原许可通知仍须保留。独立MIT文件仍可按MIT单独复用。

## 发布模型和历史棋谱

`models/sp1/checkpoint.pt` 与 `models/sp1/network.onnx` 由项目权利人按 **GPL-3.0-or-later** 发布。原始PyTorch checkpoint是继续修改模型的可编辑格式，ONNX是其部署导出；两者字节和身份不因本次授权改变。相关网络与训练源码随仓库公开，训练数据不在此仓库；这项授权不表示已经提供完整训练重现数据。

`records/` 中本项目拥有权利的记录编排、注释和分析按GPL-3.0-or-later授权。落子、比分等纯事实不因本声明新增版权限制。对手程序、对手权重和外部平台资产未发布，也没有被本项目重新授权。

`learning/`、新流程脚本、测试和 `examples/selfplay_smoke/` 工程样例同样按项目默认GPL-3.0-or-later授权（仅及可受版权保护的项目材料；纯棋谱事实不新增限制）。样例是新生成的小规模验收数据，非原训练库。

`LICENSE_SCOPE.json` 记录逐文件适用范围；它是对上述范围和既有文件声明的索引。若文件内存在更具体的第三方通知，应同时保留并遵守，不能用默认许可删除它。
