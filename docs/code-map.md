# 代码阅读地图

## 网络与训练

- search/tools/jieqi_nbt3_network.py：当前NBT3主干配置。
- search/tools/jieqi_nbt_transformer.py：公开关系bias、基础注意力/归一化实现。
- maintenance/20261202_nbt3_readout/model.py：动作/价值读出基础。
- maintenance/20261204_nbt3_route_readout/expanded_model.py：路径上下文和查询价值读出。
- maintenance/20261205_abj_route_training/train_model.py、losses.py、data.py、train.py：训练接线、16损失、mask/归一化、顺序/优化器。
- maintenance/20261201_abj_native_compact/：V4根标签、训练行读取、揭子/反击/短期监督。
- maintenance/20261129_aux_supervision/model.py：辅助头的上游依赖。

## 搜索与私有信息

- search/source/core/、information/、engine/：开发源码基础，输入/库存/观察、PUCT/graph/chance与后端。
- maintenance/20261208_board_editor/is_mcts.cpp：交接审计时网页所用派生搜索实现；结合identity.json核对版本。
- maintenance/20261208_board_editor/game.cpp、belief_state.cpp及setup*.inc/.h：自定义起点、历史/观察与私有暗吃。
- ui/jieqi_ui.py：当时实际搜索参数入口，仅作研究参考，依赖未收录二进制和外部模型。
- maintenance/20261128_root_halving/：旧根淘汰原型，必须连失败报告读，不能叫完整Gumbel。

## 证据和来源

- maintenance/20261208_network_search_handoff/：24项问题与边界。
- maintenance/20261209_broad_online_review/：总稿、五个分支、来源列表。
- 其余选入maintenance报告：训练因果、旧局面、条件价值、机会探测、紧界、复核/并行及融合负结果。
- 研究包清单.json：实际收录的原相对路径与SHA；原文提及但没列在清单的文件不在这个分享包。

源码为阅读用，不承诺已包含全部imports、构建依赖、数据和权重。没有新增棋力结果，不能因归档重启已停止实验。
