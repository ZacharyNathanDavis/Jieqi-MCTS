# 揭棋网络与搜索研究 · Jieqi Network & Search

**简体中文** | [English](README.en.md)

揭棋（**Jieqi / Cờ Úp**）神经网络与信息集蒙特卡洛树搜索（**MCTS / Graph-Chance Search**）研究，提供已训练的Transformer模型、搜索源码、历史棋谱和实验报告。揭棋是带隐藏棋子信息的中国象棋变体（hidden-information Chinese chess / Xiangqi）。

- 人机对弈：选择红黑，支持悔棋、历史回看、分支和吃子展示。
- 局面分析：持续搜索、查看候选着Q/N，手动停止。
- 自定义摆棋：编辑明暗子、行棋方和双方暗子库存，支持FEN导入。
- 自训练流程：自我对弈、终局重放审计、断点训练、ONNX导出和换色配对评测。

**Python / C++ · PyTorch · ONNX Runtime · CUDA · TensorRT**

## 开始使用

Windows安装64位Python 3.11或3.12，下载并解压仓库，依次双击 **setup.cmd**、**play.cmd**。首次安装需要联网下载依赖；默认使用CPU。

也可在仓库目录运行：

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-play-cpu.txt
.venv\Scripts\python tools/play.py --device cpu
```

NVIDIA显卡用户可启用CUDA或TensorRT，详见 [安装与GPU指南](docs/runtime.md)。Windows CPU、CUDA和TensorRT已完成工程验收，Linux尚未实测。界面只监听本机，存档保存在本地；分析中的Q是搜索估值。

## 自我对弈与训练

安装CPU研究依赖 `python -m pip install -r requirements-research.txt`，或在独立GPU环境安装 `requirements-gpu.txt`。然后运行一轮：

```bash
python tools/learning_cycle.py --out runs/cycle01 --device cuda --train-device cuda --games 100 --workers 4 --epochs 5 --pairs 50
```

纯CPU机器将两个device参数都改为cpu。详细的分步命令、参数、停止/恢复及数据目标见 [自训练指南](docs/learning.md)。仓库附6盘真实小样例，可直接测试训练和导出；正式生产仍应使用足够的数据和评测预算。新模型输出为独立候选，不自动覆盖发布的SP1。

## 模型与研究

默认使用 **NBT3 ABJ6 → SP1**，即2026-11-30对jqe时使用的原模型。PT/ONNX位于 `models/sp1/`，身份见 [PUBLISHED_NETWORK.json](PUBLISHED_NETWORK.json)。当前便携引擎由网页/摆棋源码构建，与历史比赛程序的版本边界见 [材料说明](docs/artifacts.md)。

[历史记录](records/README.md) 包含717局已结束的实验对局。其中SP1对jqe为117局51胜63负3和，44.87%得分；各事件的模型、搜索和协议条件分别说明。工程可运行性检查不代表棋力提升。

- [中文文档](docs/README.md) · [English documentation](docs/en/README.md)
- [架构与代码地图](docs/README.md)
- [研究状态与待解决问题](docs/research-status.md)
- [实验与联网研究](maintenance/20261209_broad_online_review/README.md)
- [发布范围](docs/publication.md)
- [贡献方式](CONTRIBUTING.md)

## 局限

受限于算力，网络仅用小部分自弈数据训练。部分设计尚未做充分消融实验，其作用仍需独立评测。
## 许可与致谢

原创代码、文档和发布模型默认采用 **GPL-3.0-or-later**，已有MIT源码及第三方组件保留原许可。见 [LICENSE](LICENSE)、[授权范围](LICENSING.md) 和 [第三方说明](THIRD_PARTY_NOTICES.md)。

感谢 **GPT（AI辅助贡献者）** 在研究、实现、调试和资料整理中的协助，以及各上游项目与作者的工作。见 [贡献者与致谢](CONTRIBUTORS.md)。
