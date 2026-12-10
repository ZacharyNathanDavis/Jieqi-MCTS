# Jieqi Network & Search Research

[简体中文](README.md) | **English**

A **Jieqi AI** research project for hidden-information Chinese chess (Xiangqi, also known as **Cờ Úp**). It combines a Transformer policy/value network with information-set **Monte Carlo Tree Search (MCTS)** and **Graph/Chance search**, and includes trained PyTorch/ONNX models, self-play, training, match records and experiment reports.

- **Play against the network:** choose either color, undo moves, browse history, explore branches and inspect captured pieces.
- **Analyze positions:** continue searching the same tree, inspect candidate Q values and visit counts, and stop manually.
- **Edit positions:** place revealed or hidden pieces, set the side to move and hidden-piece inventories, and import FEN.
- **Run a learning cycle:** self-play → independent replay audit → resumable training → ONNX export → paired evaluation.

**Python / C++ · PyTorch · ONNX Runtime · CUDA · TensorRT**

## Start playing

On Windows, install 64-bit Python 3.11 or 3.12, download and extract the repository, then run **setup.cmd** followed by **play.cmd**. Initial setup downloads dependencies and uses the CPU by default. No training dataset or compiler is required for the supplied Windows executable.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-play-cpu.txt
.venv\Scripts\python tools/play.py --device cpu
```

NVIDIA users can select **CUDA** or **TensorRT**. See the [installation and GPU guide](docs/en/runtime.md). Windows CPU, CUDA and TensorRT operation has been checked; Linux has not been tested. The web server binds to localhost and stores games locally. Search Q is an evaluation, not a calibrated win probability.

## Self-play and training

For CPU research, install `requirements-research.txt`. In a separate GPU environment, install `requirements-gpu.txt`. Do not install the CPU and GPU ONNX Runtime packages together.

```bash
python tools/learning_cycle.py --out runs/cycle01 --device cuda --train-device cuda --games 100 --workers 4 --epochs 5 --pairs 50
```

For a CPU-only machine, change both device options to `cpu`. The [learning guide](docs/en/learning.md) covers individual stages, labels, status, stopping and resuming. Six real, low-budget example games are included for testing the workflow. New models are exported as independent candidates; the published SP1 model is preserved.

## Model and research

The default model is **NBT3 ABJ6 → SP1**, the original network used in the November 30, 2026 jqe matches. Its PyTorch checkpoint and ONNX export are in `models/sp1/`; exact hashes are in [PUBLISHED_NETWORK.json](PUBLISHED_NETWORK.json). The portable engine is built from the web/editor source snapshot. See [artifact identities](docs/en/artifacts.md) for the distinction from the historical match executable.

There are **717 completed historical games**. SP1's jqe event ended at 117 completed games: 51 wins, 63 losses and 3 draws, a **44.87% score**. Each event has its own model, search and protocol conditions. Read the [match-record notes](records/README.en.md) before comparing results. Engineering checks do not establish stronger play.

- [Documentation and architecture](docs/en/README.md)
- [Research status and open questions](docs/en/research-status.md)
- [Research reports and references](maintenance/20261209_broad_online_review/README.md) — original reports are primarily in Chinese.
- [Publication scope](docs/en/publication.md)
- [Contributing](CONTRIBUTING.en.md)

## Limitations

Compute resources limited the amount of self-play training. Several design choices still lack sufficient controlled ablations; their contributions require independent evaluation. CPU/CUDA learning-cycle checks use small datasets and low simulation limits, so their metrics are engineering evidence rather than a strength benchmark.

## License and acknowledgments

Original code, documentation and published models use **GPL-3.0-or-later** by default. Existing MIT source files and third-party components retain their licenses. See [LICENSE](LICENSE), [licensing scope](LICENSING.en.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

Thanks to **GPT, an AI-assisted contributor**, for help with research, implementation, debugging and documentation, and to the upstream projects and authors. See [contributors and acknowledgments](CONTRIBUTORS.en.md).
