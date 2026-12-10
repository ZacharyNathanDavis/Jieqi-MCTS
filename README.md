# 揭棋网络与搜索研究

研究揭棋神经网络、信息集Graph/Chance搜索和训练目标，也可以在本地与网络下棋、持续分析局面和摆棋。研究快照日期：2026-12-10。

默认网络是 **2026-11-30对砍jqe的NBT3 ABJ6 → SP1原权重**，ONNX `2dd2295d…`、PT `5d05aa1e…`。完整身份见 [PUBLISHED_NETWORK.json](PUBLISHED_NETWORK.json)。后续第4轮模型不作为发布网络。

## Windows直接玩

安装64位Python 3.11或3.12，下载并解压仓库，双击 **setup.cmd** 安装依赖，再双击 **play.cmd**。浏览器打开本地棋盘；不需要训练数据或编译器。

首次安装需要联网下载官方依赖。默认安装轻量CPU环境；有NVIDIA显卡可按 [GPU安装说明](docs/runtime.md) 启用CUDA或TensorRT。

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-play-cpu.txt
.venv\Scripts\python tools/play.py --device cpu
```

支持红黑选择、悔棋、历史分支、双方吃子展示、不限时分析和自定义摆棋。服务只监听 `127.0.0.1`，存档留在本机。分析中的Q是搜索估值，不是校准胜率。

## GPU与研究检查

CUDA/TensorRT使用独立环境，不能同时安装CPU/GPU两种ONNX Runtime。GPU详细依赖、设备选择、TensorRT首次缓存和源码构建见 [完整运行指南](docs/runtime.md)。

```powershell
python -m venv .venv-gpu
.venv-gpu\Scripts\python -m pip install -r requirements-gpu.txt
.venv-gpu\Scripts\python tools/play.py --device cuda
.venv-gpu\Scripts\python tools/verify.py --device cuda --runtime-only
```

PyTorch权重检查另用 `python tools/inspect_model.py --device cuda`；它是FP32前向检查，与原生MCTS及TensorRT后端分别验收。

本次Windows验收：独立无PyTorch的CPU安装、完整源码构建、PT/ONNX变输入对照、6项网络测试，以及RTX 3060上CUDA和TensorRT的对弈/分析/摆棋检查通过。见 [验收记录](maintenance/20261210_public_runtime/README.md)。这是工程可运行性检查，未新增棋力结论。

## 目录与阅读入口

| 位置 | 内容 |
|---|---|
| native/src/、CMakeLists.txt | 可独立构建的网页派生原生引擎及规则依赖 |
| bin/windows-x64/ | 对应Windows引擎和SHA构建记录 |
| runtime/、tools/、ui/ | CPU/GPU启动、校验、对弈、分析与摆棋 |
| models/sp1/ | 原始SP1 checkpoint与ONNX |
| search/source/、search/tools/ | 保留的开发搜索、网络与研究工具 |
| maintenance/ | 选入的研究代码、原始报告、负结果和维护证据 |
| records/ | 三个已结束事件的717局棋谱、身份与适用边界 |
| docs/ | 架构、代码地图、材料与研究状态 |

[架构](docs/architecture.md) · [代码地图](docs/code-map.md) · [研究状态](docs/research-status.md) · [24项问题](maintenance/20261208_network_search_handoff/问题清单与联网研究交接.md) · [联网研究](maintenance/20261209_broad_online_review/README.md) · [贡献方式](CONTRIBUTING.md)

主要问题包括训练目标干扰、旧技能保持、双方私有信息的条件价值、一秒预算下反击发现和动态关系bias推理。没有将某一项认定为所有错误的唯一根因。

## 版本、记录与许可

SP1历史对jqe已终局117局：51胜63负3和，44.87%得分；原300局计划被停止。另收录两组皮卡历史棋谱，具体版本和协议限制见 [records/README.md](records/README.md)。

便携引擎来自已有网页/摆棋源码，使用同一SP1网络，但不是历史对jqe可执行文件的字节副本；不能直接继承其棋力结果。冻结CNN基线只收录身份，原快照保持独立。训练数据、其他权重、GPU运行库和设备缓存不随仓库发布。

本项目默认采用 **GPL-3.0-or-later（GPL第3版或更新版本）**，包括原创代码、文档和发布模型。已有MIT源码及第三方组件保留原许可，组合原生引擎按GPL发布。见 [LICENSE](LICENSE)、[授权范围](LICENSING.md) 和 [第三方说明](THIRD_PARTY_NOTICES.md)。

## 贡献者与致谢

本项目由项目维护者组织，并有 **GPT / Codex（OpenAI）作为AI辅助贡献者** 参与研究讨论、实现、调试、验证和资料整理。感谢GPT / Codex的持续协助，以及上游项目与作者的工作。完整名单与说明见 [贡献者与致谢](CONTRIBUTORS.md)。
