# Research repository conventions

- Start at README.md and docs/README.md. Distinguish frozen CNN, historical SP1 match binary, portable SP1 runtime and epoch04 research history.
- BASELINE.json identifies B20261119_epoch03_graphchance. This repository has metadata only; do not claim omitted artifacts are included or tested.
- Preserve original evidence and failed results; keep proposed algorithms separate from validated improvements.
- Only the explicitly selected historical SP1 PT/ONNX are published under models/sp1. Datasets, other weights, runtime libraries and personal game records stay outside Git. records/ contains selected closed research events only; the Windows executable must retain complete corresponding sources and license notices.
- Do not automatically start training, GPU search or previously stopped experiments.
- The public learning pipeline is under learning/ with tools/learning_cycle.py. Explicitly requested verification may run small real terminal self-play/training; record budgets and keep outputs in runs/ or .runtime/, never models/sp1 or a frozen baseline.
- Local self-play maximum is 4 concurrent games with 1000ms moves unless explicitly changed by the user.

- Default project license is GPL-3.0-or-later; preserve existing MIT SPDX headers and third-party notices. Keep LICENSE_SCOPE.json and PUBLIC_REPOSITORY_MANIFEST.json in sync when publishing. Do not alter frozen artifacts or historical source evidence just to add license headers.
