# 完整公开项目工程验收 · 2026-12-10

公开主流程为 `tools/selfplay.py → audit_dataset.py → train.py → export_model.py → evaluate.py`，一轮入口 `tools/learning_cycle.py`，使用指南在docs/learning.md。

本次在Windows/RTX3060完成：

- CUDA：2并行、6盘真实终局、489观察行；每盘独立无网络裁判完整重放。
- 全流程：整局划分3训练局/250行、3验证局/239行；实际反传与AdamW更新；候选ONNX真实变化输入核对；1个发牌交换红黑的2盘评测。
- CPU：另一完整6盘→训练→导出→2盘评测→候选网页流程通过。
- 断点：第1次优化后停止，再恢复至2轮8步，和不中断同样计划逐张量完全一致（最大差0）。
- 网页：原SP1及新候选的对弈、分析更新/停止、摆棋、无效局保留、隐藏真身不发送通过。
- 数据：10项回归覆盖终局要求、访问计数、行棋方标签、合法动作、整局划分、修改文件拒绝、计划身份、输出路径保护。

工程采集保持1000ms软时间预算，但为缩短验证额外设8次模拟上限。样例用于验证真实链路，不代表正式一秒搜索质量。训练与评测数目都很小，不作棋力改善或模型晋升结论。原SP1权重、原717盘记录和本地冻结基线不改。

examples/selfplay_smoke提供这6盘压缩样例，可直接复现数据检查、训练和导出。独立新轮次运行：

```bash
python tools/verify_learning.py --out runs/verification --device cpu
```

该命令会实际生成新数据、训练和评测。Linux构建入口可用，但本次没有Linux主机进行真实验收；不要把Windows验证等同于Linux验证。具体数值和范围在verification.json。
