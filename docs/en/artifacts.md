# Artifacts and identities

[简体中文](../artifacts.md) | **English**

| Path | Purpose |
|---|---|
| `PUBLISHED_NETWORK.json` | Original SP1 PT/ONNX hashes and historical match identity. |
| `bin/windows-x64/build.json` | Current portable executable and source hashes. |
| `native/source_provenance.json` | Original source locations, hashes and portability edits. |
| `records/identity.json` | Three completed historical events and per-game original hashes. |
| `BASELINE.json` | Frozen historical CNN identity; the public baseline directory contains metadata only. |
| `PRODUCTION.json` and historical identity files | Original report evidence, not the public launcher configuration. |
| `PUBLIC_REPOSITORY_MANIFEST.json` | Published Git-normalized file bytes and SHA256, excluding itself. |
| `docs/publication-redactions.json` | Public copies whose personal path prefixes were replaced. |

SP1 is the published default model. Other historical weights, the original training corpus, device TensorRT plans, GPU runtime libraries and personal user saves are not included. Runtime dependencies come from official packages; plans are generated locally.

`examples/selfplay_smoke/` contains six newly generated engineering games, not the original training corpus. `learning/` and the current tools can begin a new cycle without that corpus. Outputs go to ignored `runs/` or `.runtime/` directories; exported candidates carry their own `bundle.json` identity.

Historical reports may reference large unpublished artifacts. The current native target and SP1 learning workflow are runnable entry points; old experiment scripts can still require external teacher models and datasets. Engineering verification and playing-strength evidence are documented separately.

See [licensing scope](../../LICENSING.en.md) for project grants and upstream exceptions.
