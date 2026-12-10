# Third-party sources

The native rule engine contains the included AB-JChess/Stockfish-derived sources under GPL-3.0-or-later; see native/src/vendor/abj_native/Copying.txt and original source notices. It is compiled into the published executable, which is subject to those GPL terms. Complete corresponding sources and build instructions for this native target are included. Other source files retain their existing MIT or other notices; no new blanket license is assigned to unmarked research files.

ONNX Runtime 1.20 API headers and Windows import library: Microsoft, MIT License, https://github.com/microsoft/onnxruntime/tree/v1.20.2 . Actual runtime comes from the separately installed official Python package; it is not vendored. The Windows import library only describes ORT DLL symbols.

Repository native/src is assembled from the previously validated feedback/editor snapshots. Native source provenance (SHA and exact portability edits) is in native/source_provenance.json. This build adds no search algorithm or training result. Historical jqe match binary identity remains separate.
