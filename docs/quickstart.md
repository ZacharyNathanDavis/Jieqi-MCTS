# 快速开始

Windows安装64位Python 3.11/3.12后，双击仓库根目录 `setup.cmd`，完成后双击 `play.cmd`。轻量CPU环境使用发布SP1网络进入网页对弈、持续分析和摆棋。

GPU、TensorRT、源码构建和验收命令详见 [完整运行指南](runtime.md)。Windows已实测；Linux构建入口已提供，尚未完成真实Linux验收。

仅研究训练权重时，在含PyTorch的环境安装 `requirements.txt`，运行：

```bash
python tools/inspect_model.py --device auto
python tools/inspect_model.py --device cpu
python tools/inspect_model.py --device cuda
python tools/check_onnx.py
python -m unittest discover -s search/tests -p test_nbt3_network.py
```

inspect_model核对SP1的SHA，先在CPU反序列化，再将模型与输入移到选定设备；输出实际设备。显式CUDA不可用时失败。PyTorch FP32前向、原生CUDA搜索与TensorRT FP16/CUDA Graph分别说明，不混用速度或棋力结论。

训练源码仅供研究，完整训练需要未公开外部V4数据与原身份条件；不使用随机标签伪造复现。
