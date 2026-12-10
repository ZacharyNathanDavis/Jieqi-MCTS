# 公开运行流程验收 · 2026-12-10

本次发布使用对砍jqe的NBT3 ABJ6→SP1原始PT/ONNX，未训练或改权重。新便携引擎来自既有网页/摆棋源码，非历史比赛exe的字节副本，不继承历史棋力结论。

| 检查 | 结果 | 证据 |
|---|---|---|
| Windows CMake/MSVC完整源码构建 | PASS | bin/windows-x64/build.json逐源文件和exe SHA |
| SP1 PT/ONNX变输入数值对照、6项NBT3测试 | PASS | full_cpu.txt |
| 独立轻量CPU环境，不安装PyTorch | PASS | clean_cpu.txt；ORT 1.20.1 |
| GPU PyTorch权重加载/前向 | PASS | pytorch_cuda.txt |
| CUDA原生引擎及网页接口 | PASS | cuda.txt；实际cuda_ep=1 |
| TensorRT FP16/CUDA Graph原生引擎及网页接口 | PASS | tensorrt.txt；实际tensorrt_ep=1 |
| 717局已终局历史棋谱数量/分数/逐局SHA | PASS | records/identity.json及tools/check_publication.py |
| 本地冻结基线574文件 | SHA一致 | 独立工作区维护记录；本仓库仅发布基线身份 |

运行环境：Windows x64、RTX 3060 12GiB、PyTorch 2.6.0+cu124、ORT GPU 1.20.2、TensorRT 10.4。详细命令/耗时见validation.json；耗时是验收总时长，不是棋力或速度基准。

每个后端串行检查：新局、合法人类落子、网络回应、悔棋、持续分析的实际更新和停止、自定义起点、无效摆棋保留原局，以及公开状态不泄漏seed/truth。操作不形成新的比赛结果。训练更新0，新对砍局0。

TensorRT先在这台GPU现场生成缓存，再复用本机缓存做完整入口检查。首次构建曾遇等待不足和缺少TensorRT库目录，已增加启动等待、错误细节、独立持久缓存与依赖说明。没有发布设备计划或本机DLL。

范围：Windows实测通过。Linux提供CMake入口但尚未真实验收；本次不宣称棋力提升，也不将有限接口检查当作全部规则证明。真实浏览器棋盘已在本机显示并完成点选/网络回应；服务默认只绑定127.0.0.1。
