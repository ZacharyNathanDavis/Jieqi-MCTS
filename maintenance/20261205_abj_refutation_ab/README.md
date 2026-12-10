# 全量数据：强反击策略监督的独立1万步A/B

依赖用户已安装、正在使用的原 `abj_route_training_20261205` 包及独立训练数据。不复制数据，不编辑原训练源文件，不替换原任务断点。A/B从同一个SP1和完整相同辅助头初始化出发。

## 手动运行

上传 `abj_refutation_ab_20261205.tar.gz` 到GPU实例 `/root/`，执行一行：

```bash
cd /root && tar -xzf abj_refutation_ab_20261205.tar.gz && python3 abj_refutation_ab_20261205/run_ab.py start
```

后台先等待原任务退出，再顺序运行A、B。看到 `WAITING_FOR_ORIGINAL` 表示原5轮仍在跑；此工具不会自动停止或恢复原任务。实验期间占用原训练的启动/执行锁，避免原任务被同时重启。关闭SSH不影响后台实验。

查询（一行）：

```bash
python3 /root/abj_refutation_ab_20261205/run_ab.py status
```

安全停止实验（一行，保存完整优化步，验证可稍后重跑）：

```bash
python3 /root/abj_refutation_ab_20261205/run_ab.py stop
```

续跑使用同一条start命令。已完整完成的A保留跳过，B从其原始断点续跑；全部完成后重复start只返回ALREADY_COMPLETE。

## 固定对照

- 数据：原45,191局快照，数据指纹 `610409926166b233d02afeca8c73ddafff698df13c25bd248e45931e8dbf3e71`；训练40,732局/54,608,402行，验证4459局/5,997,927行。
- 原包bundle指纹 `6e77dae3081ccdffd5b00f1842591163a5dbd7ca7680c066201b4322242a71bc`，每次启动校验包中全部文件及SP1 SHA。
- A为原16项目标；B仅在工作进程内把 `refutation_policy` 权重从0.01设为0。其余15项、原文件和原包SHA保持。
- 两组各10,000步，有效batch1024、micro512、12读取进程、主CPU线程15，CUDA BF16。原5轮266645步学习率计划、1000步warmup保持，不把总计划缩成1万步或重设余弦。
- 原数据按局/局内顺序和镜像保持，原学习率/AdamW/裁剪保持。初始完整状态摘要、首轮game顺序摘要、最终cursor/rows_seen及除该权重外的配置必须相同。
- 达到1万步后，额外完整验证5,997,927行，0优化更新。A/B均记录全部16项原始验证损失，并额外以共同15项及原16项的同一权重重算，避免由于B少算一项而虚假降低综合指标。

输出位于 `/root/autodl-tmp/abj_refutation_ab_20261205/`：

- `status.json`、`runner.log`及两组日志；status命令包含正在运行组的原训练进度。
- `A_original16/`、`B_no_refutation/` 各自的 `latest.pt`、`checkpoint_step010000.pt`、`network_step010000.pt`、`result.json`。
- `comparison.json`：相同数据、初始化/顺序/游标及唯一配置差异校验后的完整指标比较。

独立输出仅用于训练对照。验证损失不是棋力结论，实验不会自动启动对局、晋升或接入生产。原5轮结果仍应保留。

## 本地验收

`validate.py` 使用原V4真实标签的独立16行CPU夹具，实际测试后台等待原任务、原任务未被停止、A/B短程训练后完整验证、唯一损失差异、重复启动拒绝、推理输出一致、完整步中断后续跑以及原代码/数据SHA保持。CPU夹具隐藏测试模式与正式1万步GPU路径分离；不宣称已运行云端GPU全量对照。
