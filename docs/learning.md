# 自我对弈、训练、导出与评测

**简体中文** | [English](en/learning.md)

公开SP1主流程无需作者本机目录、旧生产包或原训练库。以下命令在仓库根目录运行，所有生成数据和候选写入 `runs/`；默认模型和冻结基线保持原样。

## 安装

Python 3.11或3.12。CPU研究环境安装 `requirements-research.txt`；GPU环境安装 `requirements-gpu.txt`，不要同时安装CPU和GPU两种ONNX Runtime。CUDA版PyTorch与TensorRT的环境要求见 [运行指南](runtime.md)。

```bash
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests
python tools/audit_dataset.py --data examples/selfplay_smoke --replay
```

Windows自带可执行文件；Linux先安装CMake和C++20编译器并运行 `python tools/build_engine.py`。本次Windows CPU/CUDA实测；Linux结果以CI或你本机实际运行结果为准。

## 一条命令运行一轮

```bash
python tools/learning_cycle.py --out runs/cycle01 --device cuda --train-device cuda --games 100 --workers 4 --epochs 5 --pairs 50
```

CPU机器将两个device都设为cpu。此命令明确启动一次“采集→独立审计→训练→导出→换色配对评测”，运行完停止；不覆盖默认SP1，也不自动决定冠军。相同参数加 `--resume` 恢复未完成流程。首次使用可先运行下面分步命令，确认数据与硬件合适。

## 分步运行

```bash
# 双方每步1000ms，最多4盘并行；默认前8个半回合按真实根访问数抽样
python tools/selfplay.py --out runs/data01 --device cuda --games 100 --workers 4

# 校验压缩文件SHA、完整终局、观察、合法动作、访问总数及双方视角标签
python tools/audit_dataset.py --data runs/data01 --replay

# 从发布的SP1继续训练；按整局种子固定划分训练/验证集
python tools/train.py --data runs/data01 --out runs/train01 --device cuda --epochs 5 --batch-size 128 --microbatch 32

# 导出候选，核对多个真实输入与不同batch的PyTorch/ONNX数值
python tools/export_model.py --checkpoint runs/train01/best.pt --data runs/data01 --out runs/candidate01

# 同一暗子发牌分别执红/黑，与原SP1比较；每步相同1000ms预算
python tools/evaluate.py --candidate runs/candidate01/bundle.json --out runs/arena01 --device cuda --pairs 50

# 用候选与人下棋/分析，界面显示真实模型身份
python tools/play.py --bundle runs/candidate01/bundle.json --device cuda
```

下一轮使用自己的候选：给selfplay和train添加同一个 `--bundle runs/candidate01/bundle.json`；评测可用 `--baseline` 指定比较模型，省略则始终对原SP1。

## 状态、停止与恢复

```bash
python tools/run_control.py status --out runs/cycle01
python tools/run_control.py stop --out runs/cycle01
python tools/run_control.py clear-stop --out runs/cycle01
# 之后用原运行命令加 --resume
```

自对弈在安全边界停止；仅已终局且独立重放通过的游戏提交到训练集。未完成轨迹不标成和棋。训练在完整optimizer step后保存模型、AdamW状态、数据游标与RNG；原初始化、数据、划分及训练计划必须一致。`--max-steps`可用于验证断点，不改变总epoch计划。正式评测以完整终局计分，少于10个独立发牌对不生成置信区间。

## 数据与目标

每行包括260字节观察输入、完整合法动作集合、真实根访问计数、实际模拟量、所选着、搜索值和终局结果。输入不包含裁判暗子真排列；发牌种子仅用于本地重放，按其SHA固定分组。训练策略为合法动作上的归一化根访问数，价值默认是行棋方视角的终局分数。`--search-value-weight`可显式混合搜索值，默认0。

模型仍为发布的NBT3结构。这里是明确、可复现的SP1 P/V自训练流程，不将后续第4轮的16项辅助loss混进同一配置。旧ABJ教师、CNN及云端脚本保留在原路径用于研究，可能需要外部教师模型和历史数据；它们不作为此公开主流程的默认入口。

`examples/selfplay_smoke/`提供6盘真实小样例，无需先运行采集就能测试训练/导出。它只用了8次模拟上限，适合工程验证；正常生产使用默认完整一秒预算。小样例上的loss和短评测不是棋力证据。
