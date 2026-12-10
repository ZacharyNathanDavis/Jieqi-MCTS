# 揭棋网络与搜索研究

一个用于研究揭棋神经网络、信息集Graph/Chance搜索与训练目标的代码仓库。
包含当前研究实现、GPU/CPU网络检查入口、关键实验报告和待解决问题。研究暂缓，当前快照日期为2026-12-10。

## 快速开始

```bash
python -m pip install -r requirements.txt
python tools/inspect_model.py
# 强制GPU；CUDA不可用时明确报错
python tools/inspect_model.py --device cuda
# 仅用CPU检查
python tools/inspect_model.py --device cpu
python -m unittest discover -s search/tests -p test_nbt3_network.py
```

上述入口自动选择CUDA GPU，CUDA不可用时用CPU，加载同一份**NBT3 ABJ第6轮→自对弈第1轮（SP1）**训练权重，即2026-11-30对砍jqe使用的网络。输出会注明实际设备。
精确身份见[PUBLISHED_NETWORK.json](PUBLISHED_NETWORK.json)：ONNX `2dd2295d…`、PT `5d05aa1e…`。
不需要训练数据，也不进行训练；GPU模式需安装支持CUDA的PyTorch和NVIDIA驱动。
此入口是PyTorch FP32前向检查。原对砍使用CPU图搜索＋GPU TensorRT FP16/CUDA Graph，不能将此检查称作完整对砍后端。
完整对弈仍需原生引擎和运行库，见[运行边界](docs/quickstart.md)。

## 目录

| 位置 | 内容 |
|---|---|
| search/source/ | C++规则/观察、信息集、Graph/Chance搜索、网络输入和推理后端 |
| search/tools/ | 网络定义、导出、数据与研究工具 |
| search/tests/ | 选入的既有网络/推理合同测试 |
| maintenance/20261205_abj_route_training/ | 当前研究训练模型、16项loss、数据读取与续训逻辑 |
| maintenance/20261208_board_editor/ | 当前网页派生搜索、摆棋与观察处理源码 |
| ui/ | 人机对弈、摆棋与分析界面源码 |
| configs/ | 可阅读的研究参数摘要，不是可直接启动的完整生产配置 |
| models/sp1/ | 对砍jqe的原始训练checkpoint与ONNX |
| docs/ | 架构、当前状态、问题、阅读地图与贡献说明 |
| maintenance/ | 选入的原始研究记录与来源列表 |

保留部分历史路径以避免误改导入和证据引用；没有把不同版本源码拼成一套新的已验证搜索实现。

## 研究入口

- [当前状态与结论边界](docs/research-status.md)
- [网络与搜索架构](docs/architecture.md)
- [24项问题与已做实验](maintenance/20261208_network_search_handoff/问题清单与联网研究交接.md)
- [扩大联网研究结果](maintenance/20261209_broad_online_review/README.md)
- [代码阅读地图](docs/code-map.md)
- [如何提出改进与提交PR](CONTRIBUTING.md)

主要研究问题是训练目标对部署P/V的干扰、旧技能保持、双方私有信息的条件价值回传、
一秒预算下低先验反击发现，以及短序列动态关系bias推理。没有把其中任一项定为全部错误的唯一根因。

## 权重、数据与结果

包含选定SP1的PT/ONNX；不含后续第4轮权重、训练数据、运行库、可执行文件与完整原始实验，见[材料边界](docs/artifacts.md)。
SP1对jqe历史117局51胜63负3和，比赛已中止；不能称完成300局，也不把该结果归给后续第4轮网络。
第4轮相关代码/文档仅为后续研究历史，不是发布默认网络；冻结CNN基线也保持独立。
已有负结果和停止状态保留，暂无新候选的完整棋力晋升结论。

本仓库的公开发布不自动改变原文件权属或授予新的统一开源许可证；实际复用须核对源文件及依赖的许可。
代码可在线浏览和克隆；发布流程中的zip只是手机传输载体，展开后不是让读者只下载资料包。
