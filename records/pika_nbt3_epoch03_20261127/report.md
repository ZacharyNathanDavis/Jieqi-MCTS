# NBT3 epoch03 + optimized feedback search vs PikaJieQi

300 games, 150 paired deals, 2 workers, both engines 1000ms.
Trained NBT3 checkpoint epoch03; TensorRT FP16/CUDA Graph/fixed32/GPU gather; feedback pipeline enabled.
Full game metadata and immutable model/engine/rules/opponent hashes are recorded in plan.json.
Current fifth-occurrence repetition and 80-ply no-capture rules; private observer FEN plus legal roots to Pika.
Each move checked by a separate CPU process; complete terminal replay required before scoring.
Simulation counts include transposition catch-up. Timed returns may exceed the soft one-second search deadline.
This is a combined network/search/rules evaluation, not an isolated architecture comparison.

<!-- FINAL_RESULTS -->

## 已完成结果

300局全部结束：我方241胜58负1和，得分率80.5%。150副换色配对全部完成，300局逐步CPU核对、终局重放和记录契约检查通过，无技术失败，运行前后文件哈希一致。

按完整发牌配对重采样的95%得分率区间约为76.0%～84.8%（20,000次bootstrap），仅描述本协议下的样本不确定性。

我方实际决策平均1015.43ms，中位1014.20ms；对手平均931.47ms，中位1000.14ms。我方模拟数平均9612.2、中位8160.0，范围4479～118176。

统计见`summary.json`及独立记录审计`analysis.json`。该结果不构成新旧搜索的直接强弱对照。
