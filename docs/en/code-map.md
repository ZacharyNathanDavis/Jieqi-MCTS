# Code map

[简体中文](../code-map.md) | **English**

## Public runnable workflow

- `tools/play.py`, `ui/`: local human play, continuous analysis, position editing and saved history.
- `runtime/engine.py`: executable/model/rule identity checks, provider selection and native process protocol.
- `native/src/`, `CMakeLists.txt`: portable native engine; source provenance and build hashes are separate from historical match identities.
- `learning/`, `tools/selfplay.py`, `tools/audit_dataset.py`: terminal self-play, observer/root-visit records and independent replay.
- `tools/train.py`: published NBT3 P/V training with whole-deal holdouts and optimizer/cursor/RNG resume.
- `tools/export_model.py`, `tools/evaluate.py`: verified ONNX candidate bundles and same-deal, swapped-color evaluation.
- `tools/learning_cycle.py`, `tools/run_control.py`: explicit single-cycle orchestration, status and graceful stop.
- `examples/selfplay_smoke/`, `tests/`: genuine small terminal-game examples and data-contract regressions.

## Network and historical research

- `search/tools/jieqi_nbt3_network.py`: published NBT3 structure and pinned geometry action map.
- `search/tools/jieqi_nbt_transformer.py`: public-relation bias, attention, normalization and other shared building blocks.
- `maintenance/20261202_nbt3_readout/`, `maintenance/20261204_nbt3_route_readout/`: subsequent readout research.
- `maintenance/20261205_abj_route_training/`: historical route model, sixteen supervised losses, data loading and resume.
- `maintenance/20261201_abj_native_compact/`: historical ABJ root/branch labels and compact readers/collectors.
- `search/source/` and historical search snapshots: development source/evidence, distinct from the portable target.
- `docs/historical-dependencies.json`: restored cloud/rolling helper provenance; external teacher weights and datasets may still be required.

## Evidence

The original research handoff, literature review, negative results and engineering records remain under `maintenance/`. They are primarily Chinese. `PUBLIC_REPOSITORY_MANIFEST.json` lists the current public files and hashes; path-only publication edits are recorded in `docs/publication-redactions.json`.
