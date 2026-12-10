# 外部材料与身份

本仓库只提交指定SP1 PT/ONNX，不提交其他模型、训练数据、DLL/SO/EXE、TensorRT计划、编译OBJ、原始大轨迹或个人棋局。
缺少大文件的原始证据链接不代表文件在作者本机被删除；全部本地原件保持。

- BASELINE.json：冻结基线指针；基线目录只收录身份与SHA清单，没有完整snapshot二进制。
- PUBLISHED_NETWORK.json：真正发布的SP1身份；模型文件在models/sp1/。
- PRODUCTION.json：独立生产身份，不等于当前研究网络。
- maintenance/20261207_chance_fast_plan/FAST_RUNTIME.json：后续第4轮的历史记录，不是本次发布网络；其权重不包含。
- maintenance/20261208_board_editor/identity.json：派生网页引擎源码身份。

需要复现实验时，请在Issue中指明目标版本、材料和预期复现，不要用随机权重替代训练结果后宣称复现棋力。
原训练库与全部实验数据不随这个研究仓库公开；本轮也没有自动上传外部D盘材料。
