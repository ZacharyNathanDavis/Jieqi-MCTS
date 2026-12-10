# 快速检查与运行边界

在仓库根目录安装requirements.txt后运行：

```bash
python tools/inspect_model.py
python -m unittest discover -s search/tests -p test_nbt3_network.py
```

inspect_model核对PUBLISHED_NETWORK.json里的SHA，然后在CPU加载自带SP1训练权重，输出参数和张量形状，不进行优化器更新。
选入的unittest是原有基础NBT3合同测试，不声称覆盖整个第4轮路径模型或C++搜索。

仓库包含选定SP1 checkpoint；完整后续训练仍需外部V4训练索引及原train.py身份/路径条件，不伪造标签。
UI源码包含本机外部路径，完整运行还需要原生引擎和ORT/TRT/CUDA。C++依赖/构建环境未打包，暂不承诺一条命令跨平台构建。
因此可直接做CPU网络研究、读训练/搜索实现与复核报告；不能把克隆仓库当作已经安装好人机对弈应用。
