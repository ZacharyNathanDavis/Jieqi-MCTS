# 快速检查与运行边界

在仓库根目录安装requirements.txt后运行：

```bash
python tools/inspect_model.py
python tools/inspect_model.py --device cuda
python tools/inspect_model.py --device cpu
python -m unittest discover -s search/tests -p test_nbt3_network.py
```

inspect_model核对PUBLISHED_NETWORK.json里的SHA，先在CPU反序列化自带SP1权重，再将模型及输入一起移到选定设备，前向计算在该设备执行。
默认`--device auto`：CUDA可用就用GPU，否则用CPU。`--device cuda`强制GPU且在CUDA不可用时明确失败，不静默回退。`--device cpu`明确用CPU。输出报告实际device、gpu、backend和张量形状；没有优化器更新。

如果`--device cuda`失败，请按[PyTorch官方安装选择器](https://pytorch.org/get-started/locally/)安装与本机兼容的CUDA版PyTorch，并安装NVIDIA驱动。安装requirements.txt本身不保证pip选择到GPU版wheel。
可以运行`python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`检查环境。

原对砍jqe使用CPU图搜索＋GPU TensorRT FP16/CUDA Graph。这里是PyTorch FP32模型检查，不计时、不进行MCTS，不复现TensorRT计划或实战吞吐。
本次入口改动只做CPU检查、自动回退和显式CUDA不可用检查；未启动新的GPU性能/棋力实验，GPU速度不作承诺。
选入的unittest是原有基础NBT3合同测试，不声称覆盖整个第4轮路径模型或C++搜索。

仓库包含选定SP1 checkpoint；完整后续训练仍需外部V4训练索引及原train.py身份/路径条件，不伪造标签。
UI源码包含本机外部路径，完整运行还需要原生引擎和ORT/TRT/CUDA。C++依赖/构建环境未打包，暂不承诺一条命令跨平台构建。
因此可直接做CPU网络研究、读训练/搜索实现与复核报告；不能把克隆仓库当作已经安装好人机对弈应用。
