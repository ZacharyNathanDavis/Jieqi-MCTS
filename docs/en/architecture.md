# Architecture

[简体中文](../architecture.md) | **English**

## Network

The input is the side-to-move observation: **18 × 10 × 9 board planes** and **20 global features**. It excludes the referee's true hidden-piece arrangement.

The published SP1 is NBT3: outer width 256, inner width 128, four groups of three inner blocks, four attention heads of dimension 32, 90 board tokens, RMSNorm, SwiGLU and learned 2D RoPE. It has **2,542,545 inference parameters**. Every layer uses dynamic per-head public-relation bias; a generic padding mask or ALiBi is not an equivalent replacement.

The later route-readout architecture has 2,631,252 inference parameters and separate action-path/value-query readouts. Its weights are not the published default. Auxiliary training heads and losses do not automatically become online decision features.

## Search

Search uses actor information sets, consistent complete-world sampling, PUCT, shared Graph/Chance nodes and visit-weighted recursive Q. The original SP1 matches used a 1000 ms move budget, a 10,000,000-simulation safety ceiling, depth 16, batch 32 and `root_recent=apply`. The playable board has its separately documented 10,000-main-simulation cap.

The main search graph uses one thread; preparation threads and the GPU service do separate work. Q is a search utility, not calibrated win probability. Visits are correlated search counts, not independent samples, and values conditioned on different private information are not interchangeable.

`native/src` and `CMakeLists.txt` define the portable executable. `runtime/engine.py` checks model, rule and executable identities and selects CPU, CUDA or TensorRT. Source provenance is recorded in `native/source_provenance.json`; the Windows build identity is in `bin/windows-x64/build.json`. Development snapshots under `search/source` and historical maintenance directories remain separate identities.

## Learning and deployment

The public learning pipeline uses the same portable engine and published NBT3 structure. Every game records observer inputs, complete legal actions and true root visits, then a separate network-free referee replays the entire deal. The whole seed-defined deal stays in one train/validation partition.

P targets are normalized legal root visits; V defaults to the actor-relative terminal result. Training checkpoints retain AdamW state, RNG and the data cursor. Exported candidate bundles carry fresh hashes and must pass real-input PyTorch/ONNX parity checks before evaluation or board use. Candidates do not overwrite the original SP1 or frozen CNN baseline.

Local games, seeds and device plans stay in `.runtime` or `runs/` and are ignored by Git. The board serializes observable state to the browser, keeping referee-only hidden identities local.
