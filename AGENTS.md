# Research repository conventions

- Start at README.md and docs/README.md. Distinguish frozen CNN, development sources and epoch04 research UI.
- BASELINE.json identifies B20261119_epoch03_graphchance. This repository has metadata only; do not claim omitted artifacts are included or tested.
- Preserve original evidence and failed results; keep proposed algorithms separate from validated improvements.
- Only the explicitly selected historical SP1 PT/ONNX are published under models/sp1. Datasets, other weights, runtime libraries and personal game records stay outside Git.
- Do not automatically start training, GPU search or previously stopped experiments.
- Local self-play maximum is 4 concurrent games with 1000ms moves unless explicitly changed by the user.
