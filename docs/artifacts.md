# 材料与身份

公开内容：选定SP1的PT/ONNX、便携原生引擎完整源码、Windows可执行文件与构建SHA、网页/启动工具、717局已结束的研究棋谱和选入原报告。

- PUBLISHED_NETWORK.json：SP1权重和历史比赛身份；models/sp1为原始模型字节。
- bin/windows-x64/build.json：便携引擎SHA及逐源文件SHA，区别于历史比赛exe。
- native/source_provenance.json：源码原件路径、原SHA和便携修改。
- records/identity.json：三个已结束事件及逐局原SHA，不含对手程序。
- BASELINE.json：冻结CNN身份；基线目录仅有元数据及清单，没有完整二进制快照。
- PRODUCTION.json、旧FAST_RUNTIME.json和历史identity.json：原报告版本证据，不是新公开运行入口。
- PUBLIC_REPOSITORY_MANIFEST.json：实际发布文件的Git规范化字节SHA，不包含清单自身及原手机传输文件。

不公开训练数据、其他模型、设备TensorRT计划、ORT/CUDA/TRT运行库、编译OBJ、全部大轨迹或用户个人棋局。.runtime和.venv*均忽略。运行库从官方依赖安装，设备缓存现场构建。

新原生exe链接GPL规则依赖，对应完整源码、构建方式与原许可已提供，见THIRD_PARTY_NOTICES.md。本项目原创代码、文档和SP1模型默认GPL-3.0-or-later，已有MIT文件与第三方材料保留其声明。完整范围见LICENSING.md。

缺少大文件的历史证据链接不代表本地原件被删除。提出复现时请注明版本和所需材料，勿将随机模型或本次工程smoke称为原棋力复现。
