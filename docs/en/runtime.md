# Installation, GPU, builds and play

[简体中文](../runtime.md) | **English**

The default model is the original published **ABJ6 → SP1**. The portable engine adds the existing web/editor protocol to a separately built source snapshot. Its binary identity is recorded independently from the historical jqe match executable.

## Windows CPU setup

Install 64-bit Python 3.11 or 3.12, extract or clone the repository, then run `setup.cmd`. It creates a local `.venv` with lightweight CPU dependencies. Run `play.cmd` to open the local board.

The supplied `bin/windows-x64/jieqi_engine.exe` has corresponding source and a SHA build record. ONNX Runtime DLLs come from the official installed package; the launcher stages them under `.runtime` to avoid conflicts with older system DLLs. Runtime DLLs are not distributed in Git.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-play-cpu.txt
.venv\Scripts\python tools/doctor.py --device cpu
.venv\Scripts\python tools/play.py --device cpu
```

CPU play and analysis work with the same network. Default moves have a one-second soft time budget; model execution and cleanup can extend the return time. CPU performance is different from the historical GPU matches.

## CUDA and TensorRT

Use a separate GPU environment. Install `onnxruntime-gpu` instead of `onnxruntime`; do not keep both in one environment.

```powershell
python -m venv .venv-gpu
.venv-gpu\Scripts\python -m pip install -r requirements-gpu.txt
.venv-gpu\Scripts\python tools/doctor.py --device cuda
.venv-gpu\Scripts\python tools/play.py --device cuda
```

CUDA requires a working NVIDIA GPU/driver plus CUDA 12 and cuDNN 9 runtime libraries. The launcher searches `torch/lib` in a CUDA-enabled PyTorch environment. Choose the appropriate wheel using the [official PyTorch installation guide](https://pytorch.org/get-started/locally/). Installing requirements alone does not guarantee a CUDA-enabled PyTorch wheel.

`--device auto` uses CUDA when available, otherwise CPU. Explicit `cuda` or `tensorrt` requires the requested provider and rejects silent CPU fallback.

TensorRT additionally requires TensorRT 10 libraries compatible with ORT 1.20.2; the locally checked version was 10.4. Set `JIEQI_TENSORRT_LIB` to the directory containing `nvinfer_10.dll` and the other TensorRT libraries. Linux uses the corresponding shared-library directory.

```powershell
$env:JIEQI_TENSORRT_LIB='C:/path/to/TensorRT/lib'
.venv-gpu\Scripts\python tools/play.py --device tensorrt
```

The first TensorRT startup builds a plan for your GPU and model and may take several minutes. Subsequent runs reuse `.runtime/tensorrt/<model SHA>/`. Author-machine plans are not downloaded or shipped. TensorRT FP16/CUDA Graph and CUDA FP32 are distinct backends with potentially different outputs and throughput.

## Build from source

Install CMake 3.20+ and a C++20 compiler: Visual Studio 2022 C++ Build Tools on Windows, or g++ on Linux. Install the desired ONNX Runtime Python package first.

```bash
python tools/build_engine.py
python tools/verify.py --device cpu --runtime-only
```

The target uses `native/src` and included ORT headers without author-machine objects or absolute include paths. Rule sources and their licenses are included; see [third-party notices](../../THIRD_PARTY_NOTICES.md). Windows has been checked. Linux build support is provided, but no real Linux acceptance run has been completed.

## Use the board

Open `http://127.0.0.1:8765/`. Choose red or black and click a piece followed by a highlighted destination. The board supports undo, history, branches, captured pieces, continuous analysis and custom positions. The current board controls are in Chinese; this guide explains their operation in English.

Analysis searches the same tree until manually stopped or a documented resource guard is reached. Use the position editor to place revealed/hidden pieces, set inventories and the side to move, or import FEN. Editor setups begin a new history.

The web interface receives observable information, while replay seeds and true hidden-piece identities remain local. `JIEQI_DATA_DIR` selects the save directory; `JIEQI_TRT_CACHE_DIR` selects the plan-cache root. The server binds only to localhost. Close the terminal to stop it.

Run a trained candidate with:

```bash
python tools/play.py --bundle runs/candidate01/bundle.json --device cuda
```

The launcher checks the model hashes and the board shows its actual identity. Only saves from the same model are automatically restored. For an interactive UCI shell use `python tools/engine.py --device cpu`, optionally adding `--bundle`.

## Verification

`python tools/verify.py --device cpu` checks SP1 identity, changed-input PyTorch/ONNX parity, existing network tests and web API operations. Use `--runtime-only` in the lightweight environment without PyTorch. GPU runtime checks accept `--device cuda` or `--device tensorrt`.

The separate learning check runs real collection, training and evaluation:

```bash
python tools/verify_learning.py --out runs/verify01 --device cpu
```

It generates six low-simulation engineering games, trains one epoch, exports a model, plays one color-swapped deal pair and checks the candidate board. This takes time and is not a playing-strength benchmark. See the [learning guide](learning.md).
