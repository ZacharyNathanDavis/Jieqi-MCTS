# 安装、编译、对弈与分析

**简体中文** | [English](en/runtime.md)

运行流程默认使用发布的ABJ6→SP1原权重。新便携引擎包含原Graph/Chance及后续网页/摆棋协议，没有改权重；它是独立源码构建，不能冒称与历史对jqe的exe字节相同或继承全部棋力结论。

## Windows：最短CPU启动

安装Python 3.11或3.12（64位），解压/克隆后双击根目录 `setup.cmd`。它在仓库自己的`.venv`安装轻量CPU依赖，不改系统Python环境。然后双击`play.cmd`，浏览器打开本机界面。

仓库提供已由对应完整源码构建的`bin/windows-x64/jieqi_engine.exe`及SHA构建记录。ORT DLL来自你安装的官方wheel，启动器私下放到`.runtime`以避开Windows系统旧DLL冲突，不提交/复制作者本机DLL。

也可在命令行：

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-play-cpu.txt
.venv\Scripts\python tools/doctor.py --device cpu
.venv\Scripts\python tools/play.py --device cpu
```

CPU模式可以对弈和分析，速度不等同原GPU比赛。每步默认1秒为软预算；内存/收尾和当前模型耗时影响实际返回。

## CUDA与TensorRT

为GPU单独创建环境，勿将`onnxruntime`与`onnxruntime-gpu`装进同一环境。

```powershell
python -m venv .venv-gpu
.venv-gpu\Scripts\python -m pip install -r requirements-gpu.txt
.venv-gpu\Scripts\python tools/doctor.py --device cuda
.venv-gpu\Scripts\python tools/play.py --device cuda
```

需可用NVIDIA GPU、驱动、CUDA12/cuDNN9运行库；在支持CUDA的PyTorch环境里启动器会找`torch/lib`。按[PyTorch官方安装选择器](https://pytorch.org/get-started/locally/)选择CUDA wheel。`--device auto`在CUDA可用时选CUDA，否则CPU；显式`cuda`/`tensorrt`不接受静默CPU回退。

TensorRT还需安装与ORT1.20.2兼容的TensorRT10运行库（历史验证版本10.4），设置`JIEQI_TENSORRT_LIB`为含`nvinfer_10.dll`等DLL的目录；Linux用对应共享库目录。

```powershell
$env:JIEQI_TENSORRT_LIB='C:/path/to/TensorRT/lib'
.venv-gpu\Scripts\python tools/play.py --device tensorrt
```

首次为你的GPU和模型构建TRT计划，可能耗时数分钟；随后缓存位于`.runtime/tensorrt/<模型SHA>/`。不会下载或用作者机器的TRT计划。TensorRT FP16/Graph和CUDA FP32不是同一个后端，速度/先验数值也不能混称。

## 编译

安装CMake≥3.20和C++20编译器；Windows用Visual Studio2022 C++ Build Tools，Linux用g++。先安装对应ORT Python环境，再：

```bash
python tools/build_engine.py
python tools/verify.py --device cpu --runtime-only
```

构建完全读取`native/src`与带版本的ORT头文件，不依赖作者本机对象、绝对包含路径、D盘或外部ABJ源码。
规则依赖随源码提供并保留GPL/作者许可，见[第三方说明](../THIRD_PARTY_NOTICES.md)。Linux构建入口已提供，但尚未完成真实Linux验收。

## 使用

点击“开始新对局”选择执红/黑；点击棋子和高亮落点。分析模式持续累积同树，手动停止；可回看、分支、摆棋、悔棋和查看吃子。
当前使用SP1。界面只返回行棋方可观察信息，随机种子和暗子真排列留在本地`.runtime`，不进入Git。

`JIEQI_DATA_DIR`指定存档目录；`JIEQI_TRT_CACHE_DIR`可单独指定设备计划缓存根目录。服务只监听127.0.0.1。关闭终端停止服务；一个服务只用一个串行引擎，不启动多局采集。

命令行协议入口：`python tools/engine.py --device cpu`，支持uci/isready及jqcapabilities等研究命令。

使用自己训练的候选可运行 `python tools/play.py --bundle runs/candidate01/bundle.json --device cuda`。启动器验证候选SHA，界面显示候选身份；只有相同模型的存档会自动恢复。原发布SP1文件不改。

## 验收

`python tools/verify.py --device cpu`执行SP1身份、PT/ONNX changed-input对照、既有网络测试、网页后端工程smoke。
轻量环境无PyTorch时用`--runtime-only`；GPU环境可用`--device cuda --runtime-only`或`tensorrt`验证实际provider。
smoke只做短操作与停止，不做训练、不跑自弈或对砍，也不是棋力/吞吐基准。

完整学习链路另用 `python tools/verify_learning.py --out runs/verify01 --device cpu` 验收。它明确生成6盘低模拟工程样例、训练1轮、导出、执行1个换色配对并检查候选网页，因此需要一定时间；这是工程验证，不作棋力结论。
