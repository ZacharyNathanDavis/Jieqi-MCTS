# Publication scope

[简体中文](../publication.md) | **English**

| Material | Location |
|---|---|
| Original SP1 checkpoint and ONNX | `models/sp1/`; `PUBLISHED_NETWORK.json` records identity. |
| Runnable native source and Windows executable | `native/src/`, `CMakeLists.txt`, `bin/windows-x64/`; includes build hashes and rule dependencies. |
| Installation, play and analysis | `runtime/`, `tools/`, `ui/`; see [runtime guide](runtime.md). |
| Self-play and learning | `learning/`, `tools/learning_cycle.py`; see [learning guide](learning.md) and `examples/`. |
| Historical games | [records](../../records/README.en.md), with 717 terminal games and separate model/protocol limits. |
| Research and verification | `maintenance/`; see [research status](research-status.md) and the original reports. |
| Licensing and attribution | [Licensing](../../LICENSING.en.md), [third-party notices](../../THIRD_PARTY_NOTICES.md), [contributors](../../CONTRIBUTORS.en.md). |

The original training corpus, other historical models, GPU runtime libraries and device plans are excluded. Six new low-budget engineering example games are included. Windows CPU/CUDA learning and CPU/CUDA/TensorRT runtime checks passed; Linux is untested. Historical match results remain bound to their original model, executable and protocol.

Personal workstation path prefixes in some historical public copies were replaced with generic placeholders. Original/public hashes are listed in [publication-redactions.json](../publication-redactions.json). Original identity fields still refer to the original artifacts, and all 717 move-by-move game files retain their original bytes.

Historical scripts are research references; use the current `tools/` launchers and guides. The early phone-transfer archive and restore workflow were retired. Root manifests list the current publication and licensing scope.

The current guides have Chinese and English editions. Historical experiment reports remain mainly in their original Chinese to preserve the record.
