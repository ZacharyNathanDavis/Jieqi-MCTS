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
- ui/jieqi_ui.py：当前SP1网页会话、分析与本地存档，调用runtime/engine.py。
- native/src与CMakeLists.txt：独立便携引擎；source_provenance.json记录原件与修改。
- maintenance/20261128_root_halving/：旧根淘汰原型，必须连失败报告读，不能叫完整Gumbel。

## 证据和来源

- maintenance/20261208_network_search_handoff/：24项问题与边界。
- maintenance/20261209_broad_online_review/：总稿、五个分支、来源列表。
- 其余选入maintenance报告：训练因果、旧局面、条件价值、机会探测、紧界、复核/并行及融合负结果。
- PUBLIC_REPOSITORY_MANIFEST.json：当前收录文件和SHA；docs/publication-redactions.json记录个人路径替换。

native/src与运行入口按本次验收独立可运行；历史研究源码可能仍依赖外部数据/材料。实验结论应结合对应版本与原报告读取。
