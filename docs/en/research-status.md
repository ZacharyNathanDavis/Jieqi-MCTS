# Research status

[简体中文](../research-status.md) | **English**

The public snapshot is dated **December 10, 2026**. Windows CPU, CUDA and TensorRT play/analysis/editor operation has been checked. Small complete CPU and CUDA learning cycles also passed: actual self-play, independent replay, gradient updates, resume, ONNX export and candidate matches. These are engineering checks and do not establish improved playing strength.

The default model is the original **NBT3 ABJ6 → SP1** from the November 30 jqe event. The frozen CNN baseline, `B20261119_epoch03_graphchance`, is a separate historical identity. Later route-readout/epoch04 research code remains available, but those weights are not included or substituted for SP1.

The portable executable is independently built from the web/editor snapshot. Sharing the same network weights does not make it byte-identical to the historical match executable or transfer match results to the new build.

Open questions include interference between supervised targets, retention of earlier skills, conditional values under private information, FPU and low-prior tactical discovery, chance estimates, inference fusion and feedback latency. The refutation-target A/B experiment showed policy/value trade-offs; it did not establish one loss as the universal cause of evaluation errors.

Mixed or negative results from halving, AR-BTS, chance probes, independent review and local fusion are retained. Future changes should pass controlled tests, independent holdouts and paired matches at equal time budgets. Linux has not been acceptance-tested, and several designs still lack adequate ablation evidence.

See the original [research handoff](../../maintenance/20261208_network_search_handoff/问题清单与联网研究交接.md), [broader review](../../maintenance/20261209_broad_online_review/README.md) and [learning-cycle evidence](../../maintenance/20261210_complete_project/README.md), primarily in Chinese.
