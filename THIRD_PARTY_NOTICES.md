# Third-party notices

The default license for project-owned material is GPL-3.0-or-later; see LICENSE and LICENSING.md. Existing file-level MIT grants and third-party notices remain in force.

## AB-JChess / Pikafish / Stockfish rule sources

Location: native/src/vendor/abj_native/. Copyright belongs to the original authors named in the file headers and AUTHORS. The rule engine is derived from AB-JChess, Pikafish and Stockfish and is distributed under GPL version 3 or any later version. Preserve Copying.txt, AUTHORS and all source notices. Original upstream-derived files have not been relicensed under a different license.

The included jqe-derived MIT notice is LICENSE-jqe-MIT.txt, Copyright (c) 2026 Devin O'Keefe. Preserve it for the applicable portions; including it does not make the GPL rule engine MIT.

The native executable links these GPL rule components and is distributed as a whole under GPL-3.0-or-later. Its complete corresponding native sources and build instructions are provided through native/src, CMakeLists.txt and tools/build_engine.py. The source/binary identity is recorded in bin/windows-x64/build.json; historical match executables remain a separate identity.

## ONNX Runtime

Location: native/vendor/onnxruntime/. API headers and Windows import library for ORT 1.20, Copyright (c) Microsoft Corporation, MIT License. Exact text is in native/vendor/onnxruntime/LICENSE. Upstream: https://github.com/microsoft/onnxruntime/tree/v1.20.2 . The header onnxruntime_float16.h also retains the original Fabian Giesen (2016) conversion-routine permission and disclaimer; do not remove those notices.

The actual runtime comes from the separately installed official package. ORT, PyTorch, Flask, NumPy, CUDA and TensorRT runtime packages are not vendored by this repository and retain their respective licenses. CUDA/TensorRT installation does not imply that their runtime libraries are licensed under this project's GPL.

## Existing project MIT files and research references

Source files already carrying SPDX-License-Identifier: MIT retain that grant; see LICENSES/MIT.txt and LICENSE_SCOPE.json. Native sources were assembled from the original feedback/editor snapshots, with exact provenance in native/source_provenance.json.

References and quotations in historical reports retain their attribution and original ownership. A bibliography or URL does not grant a license to the linked work. The project license covers the project's own analysis and writing.
