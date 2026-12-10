# Self-play, training, export and evaluation

[简体中文](../learning.md) | **English**

The public SP1 workflow starts from the included model. It does not require the author's production directory or original training corpus. Run commands from the repository root and write generated data/candidates to `runs/`.

## Install

Use Python 3.11 or 3.12. Install `requirements-research.txt` for CPU research, or `requirements-gpu.txt` in a separate GPU environment. Do not install CPU and GPU ONNX Runtime together. See [GPU requirements](runtime.md).

```bash
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests
python tools/audit_dataset.py --data examples/selfplay_smoke --replay
```

Windows includes a native executable. Linux requires CMake, a C++20 compiler and `python tools/build_engine.py`; Linux has not been acceptance-tested.

## Run one cycle

```bash
python tools/learning_cycle.py --out runs/cycle01 --device cuda --train-device cuda --games 100 --workers 4 --epochs 5 --pairs 50
```

For CPU, set both device options to `cpu`. This command runs collection → independent audit → training → export → color-swapped paired evaluation, then stops. It writes an independent candidate and does not automatically replace SP1 or choose a champion. Use the original options plus `--resume` to continue an interrupted cycle.

## Run stages separately

```bash
# One-second soft move budget, at most 4 concurrent games.
# During the first 8 half-moves, sample from actual root visits by default.
python tools/selfplay.py --out runs/data01 --device cuda --games 100 --workers 4

# Check SHA, terminal verdicts, observations, legality, visits and actor labels.
python tools/audit_dataset.py --data runs/data01 --replay

# Fine-tune the included SP1 using fixed whole-deal train/validation splits.
python tools/train.py --data runs/data01 --out runs/train01 --device cuda --epochs 5 --batch-size 128 --microbatch 32

# Export and compare PyTorch/ONNX on real changed inputs and batch sizes.
python tools/export_model.py --checkpoint runs/train01/best.pt --data runs/data01 --out runs/candidate01

# Same hidden deal twice, with the candidate playing each color.
python tools/evaluate.py --candidate runs/candidate01/bundle.json --out runs/arena01 --device cuda --pairs 50

# Play against, analyze with, or edit a position for the candidate.
python tools/play.py --bundle runs/candidate01/bundle.json --device cuda
```

For a later generation, pass the same `--bundle runs/candidate01/bundle.json` to self-play and training. Evaluation accepts `--baseline` to choose its opponent; omitting it always selects the original SP1.

## Status, stopping and resuming

```bash
python tools/run_control.py status --out runs/cycle01
python tools/run_control.py stop --out runs/cycle01
python tools/run_control.py clear-stop --out runs/cycle01
# Then repeat the original command with --resume.
```

Self-play commits only completed terminal games after an independent network-free referee replays them. Interrupted or truncated games are not assigned fabricated draw labels. The collector can stop and retain complete games for resumption.

Training checkpoints preserve model weights, AdamW state, batch cursor and RNG at completed optimizer steps. Resume requires the same initialization, dataset, split and training plan. `--max-steps` can be used to exercise resume without changing the planned epoch count.

Paired evaluation scores complete games only. Both colors use the same move budget. With fewer than ten independent deal pairs, the report omits a confidence interval. A tiny engineering match cannot establish strength or justify promotion.

## Data and targets

Each row contains a 260-byte observer input, complete legal-action support, actual root visit counts and simulation count, the played action, search utility and terminal result. The model input excludes the referee's true hidden-piece arrangement. Replay seeds are local metadata; a seed's SHA fixes the whole deal's training or validation membership.

The policy target normalizes the recorded visits over legal actions. The value target defaults to the terminal score in the side-to-move perspective. `--search-value-weight` explicitly mixes in the search value; its default is zero.

This pipeline trains the published NBT3 P/V architecture. The later route-readout model and its sixteen auxiliary losses remain separate historical research. Old ABJ-teacher, CNN and cloud scripts may still require external teacher weights and historical data; their imports are supplied for source completeness, and they are not the public default workflow.

## Example data and end-to-end check

`examples/selfplay_smoke/` contains six genuine terminal games (489 positions), independently replayed. Its additional eight-simulation ceiling keeps engineering tests short. Use the normal default one-second search budget when producing research data; the example is not representative of full-budget label quality.

```bash
python tools/verify_learning.py --out runs/verification --device cpu
```

This explicitly collects real games, trains and exports a candidate, evaluates one color-swapped pair and checks candidate play/analysis/setup. CPU and CUDA cycles passed on Windows; original evidence is in [the verification report](../../maintenance/20261210_complete_project/README.md).
