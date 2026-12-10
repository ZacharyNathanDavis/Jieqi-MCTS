# 小型真实流程样例

6盘由发布SP1网络生成并经独立无网络裁判完整重放的终局，489个局面。3个训练局/250行，3个验证局/239行，按发牌种子固定划分。

每步保留1000ms软预算，但额外设置8次模拟上限以加快工程检查。此样例用于格式、断点、导出与流程演示，不能代表正常一秒搜索的标签质量或棋力。正式生产默认不设这个小上限。

数据是本次验收新生成的样例，不是原训练库。使用时：

```bash
python tools/audit_dataset.py --data examples/selfplay_smoke --replay
python tools/train.py --data examples/selfplay_smoke --out runs/example_train --device cpu --epochs 1 --batch-size 64 --microbatch 8
```
