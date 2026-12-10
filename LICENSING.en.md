# Licensing scope

[简体中文](LICENSING.md) | **English**

Effective December 10, 2026, project-owned original code, scripts, web files, configurations, documentation, research reports and published SP1 models are licensed by the project rightsholder under the **GNU General Public License, version 3 or, at your option, any later version**: **GPL-3.0-or-later**. The complete terms are in [LICENSE](LICENSE). Copyright remains with the respective authors.

The software is distributed without warranty under the terms of the GPL. Commercial use is allowed. Distribution of modified covered work must satisfy the applicable license obligations, including corresponding source and notices. The GPL does not require publishing modifications kept for private use. The full license text controls.

## Existing grants and upstream material

- The 105 original source files with `SPDX-License-Identifier: MIT` retain that grant. See [LICENSES/MIT.txt](LICENSES/MIT.txt), file headers and original attribution. Existing permissive grants have not been withdrawn.
- `native/src/vendor/abj_native/` retains the AB-JChess/Pikafish/Stockfish GPL-3.0-or-later terms, AUTHORS, Copying.txt and file notices. Included jqe-derived MIT portions retain `LICENSE-jqe-MIT.txt`.
- `native/vendor/onnxruntime/` retains Microsoft's MIT terms and nested Fabian Giesen conversion-routine notice. See [third-party notices](THIRD_PARTY_NOTICES.md).
- Referenced papers, linked projects and quoted third-party material retain their original ownership and conditions. This project licenses its own analysis and modifications; a reference is not a relicensing of the linked work.
- License texts and author lists retain their own copying/attribution notices.

MIT components may be combined with GPL software. The combined native executable is distributed under GPL-3.0-or-later, with MIT attribution retained. Independently reusable MIT files remain available under MIT.

## Model and game records

`models/sp1/checkpoint.pt` and `models/sp1/network.onnx` are licensed by the project rightsholder under GPL-3.0-or-later. The original PyTorch checkpoint is the editable model format and ONNX is its deployment export. Licensing did not modify their bytes or identities. Related model/training code is public, but the original training corpus is not included; this grant does not imply a fully reproducible original training dataset.

Project-owned arrangement, annotations and analysis in `records/` and the new `examples/selfplay_smoke/` follow the default GPL grant. Uncopyrightable move/score facts gain no additional copyright restriction. Opponent programs, opponent weights and external platform assets have not been distributed or relicensed.

`learning/`, workflow scripts and tests follow the project default. `LICENSE_SCOPE.json` indexes the applicable file-level scope. More specific upstream notices must be retained and observed alongside this index.
