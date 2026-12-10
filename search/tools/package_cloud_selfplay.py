#!/usr/bin/env python3
"""Build a compact, hash-manifested Linux cloud self-play upload package."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tarfile


ROOT = Path(__file__).resolve().parents[2]
BASELINE_ID = "B20261119_epoch03_graphchance"
BASELINE = ROOT / "baselines" / BASELINE_ID
PACKAGE_REVISION = "linux_mistboard_rep5_20261127"
ACTIVE_RULES = ROOT / "search/rules/mistboard.yaml"
RULE_OVERLAYS = (
    "core/game.cpp", "core/game.h", "core/rules.cpp", "core/rules.h",
    "core/rulespec.cpp", "core/rulespec.h",
    "engine/network_input_v2.cpp",
)
PRIOR_DATA = Path(r"E:\jieqi_graph_selfplay_combined_20261119")
TOOL_FILES = (
    "produce_graph_selfplay.py",
    "selfplay_runtime.py",
    "graph_runtime.py",
    "rule_runtime.py",
    "audit_graph_selfplay.py",
    "run_network_head_to_head.py",
    "snapshot_graph_selfplay.py",
    "merge_graph_selfplay_datasets.py",
    "train_graph_selfplay_candidate.py",
    "train_cnn_v2_candidate.py",
    "compact_cnn_dataset.py",
    "network_model_factory.py",
    "jieqi_hybrid_network.py",
    "jieqi_nbt_transformer.py",
    "jieqi_nbt3_network.py",
    "jieqi_action_map2550.json",
    "nbt_inference_export.py",
)
TEST_FILES = (
    "network_input_v2_test.cpp",
    "tensorrt_replay_test.cpp",
    "test_selfplay_sampling.py",
    "test_selfplay_runtime.py",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_file(source: Path, package: Path, relative: str) -> Path:
    if not source.is_file():
        raise FileNotFoundError(source)
    target = package / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return target


def copy_tree(source: Path, package: Path, relative: str) -> None:
    if not source.is_dir():
        raise FileNotFoundError(source)
    target = package / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path,
        default=ROOT / "cloud_upload" / "jieqi_mistboard_rep5_20261127",
    )
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--no-prior-data", action="store_true")
    args = parser.parse_args()

    package = args.out.resolve()
    archive = (args.archive or package.with_suffix(".tar.gz")).resolve()
    frozen_root = (ROOT / "baselines").resolve()
    if any(path == frozen_root or path.is_relative_to(frozen_root) for path in (package, archive)):
        parser.error("cloud package must be outside the frozen baselines directory")
    if package.exists() or archive.exists():
        parser.error("package directory or archive already exists; choose a new output path")

    pointer = json.loads((ROOT / "BASELINE.json").read_text(encoding="utf-8"))
    record = json.loads((BASELINE / "baseline.json").read_text(encoding="utf-8"))
    package.mkdir(parents=True)

    copy_file(ROOT / "BASELINE.json", package, "BASELINE.json")
    copy_file(BASELINE / "baseline.json", package, "baseline/baseline.json")
    copy_file(BASELINE / "SHA256SUMS.json", package, "baseline/SHA256SUMS.json")
    copy_file(BASELINE / "README.md", package, "baseline/README.md")
    copy_tree(BASELINE / "source_snapshot", package, "search/source")
    overlays = {}
    for name in RULE_OVERLAYS:
        source = ROOT / "search/source" / name
        target = package / "search/source" / name
        overlays[name] = {"frozen_sha256": sha256(target), "working_sha256": sha256(source)}
        target.chmod(0o644)
        shutil.copyfile(source, target)
    copy_tree(ROOT / "search/third_party/onnxruntime/include", package,
              "search/third_party/onnxruntime/include")
    copy_tree(ROOT / "search/third_party/abj_rule_reference/src", package,
              "search/third_party/abj_rule_reference/src")
    copy_file(ROOT / "search/third_party/abj_rule_reference/uci_minimal.cpp",
              package, "search/third_party/abj_rule_reference/uci_minimal.cpp")
    copy_tree(ROOT / "cloud", package, "cloud")

    for name in TOOL_FILES:
        copy_file(ROOT / "search/tools" / name, package, f"search/tools/{name}")
    for name in TEST_FILES:
        copy_file(ROOT / "search/tests" / name, package, f"search/tests/{name}")

    model = copy_file(
        BASELINE / "bundle/cnn128x6_lambda07_policy.onnx",
        package, "search/bundle/epoch03.onnx",
    )
    rules = copy_file(ACTIVE_RULES, package, "search/bundle/rulespec.yaml")
    legacy_rules = copy_file(BASELINE / "bundle/rulespec.yaml", package, "baseline/rulespec.yaml")
    checkpoint = copy_file(
        BASELINE / "training/epoch03.pt", package, "search/bundle/epoch03.pt")
    copy_file(BASELINE / "bundle/profile.json", package, "baseline/profile.json")
    copy_file(ROOT / "cloud/README.md", package, "README.md")
    copy_file(ROOT / "cloud/prior_data_README.md", package, "prior_data/README.md")
    copy_file(ROOT / "search/experiments/selfplay_quality_audit_20261120.json",
              package, "prior_data/quality_audit_20261120.json")

    if sha256(model) != pointer["network_sha256"]:
        raise ValueError("packaged model does not match BASELINE.json")
    if sha256(legacy_rules) != record["rulespec_sha256"]:
        raise ValueError("legacy rules differ from the training data provenance")
    if sha256(checkpoint) != record["network"]["checkpoint_sha256"]:
        raise ValueError("packaged checkpoint does not match the frozen baseline")

    # Adapt only the copied source. Ship the final adapted bytes in the hash
    # manifest so building the package does not invalidate its checksums.
    prepare_spec = importlib.util.spec_from_file_location(
        "jieqi_linux_prepare", ROOT / "cloud/prepare_linux_source.py")
    prepare_module = importlib.util.module_from_spec(prepare_spec)
    prepare_spec.loader.exec_module(prepare_module)
    source_adaptations = prepare_module.prepare_package(package)
    (package / "source_adaptations.json").write_text(
        json.dumps({"revision": PACKAGE_REVISION, "files": source_adaptations}, indent=2)
        + "\n", encoding="utf-8", newline="\n")

    prior_summary = None
    if not args.no_prior_data:
        plan = json.loads((PRIOR_DATA / "plan.json").read_text(encoding="utf-8"))
        prior_summary = json.loads((PRIOR_DATA / "summary.json").read_text(encoding="utf-8"))
        if (prior_summary.get("state") != "COMPLETE" or prior_summary.get("failures")
                or plan.get("model_sha256") != pointer["network_sha256"]
                or plan.get("rulespec_sha256") != record["rulespec_sha256"]):
            raise ValueError("prior self-play data is incomplete or incompatible")
        copy_tree(PRIOR_DATA, package, "prior_data/combined_1785")

    # Canonical text line endings are needed for bash and sha256sum on Linux.
    for path in sorted(package.rglob("*")):
        if path.is_file() and path.suffix.lower() in {
                ".py", ".sh", ".cpp", ".h", ".md", ".json"}:
            normalized = path.read_bytes().replace(b"\r\n", b"\n")
            path.chmod(0o644)
            path.write_bytes(normalized)
    if sha256(rules) != sha256(ACTIVE_RULES) or sha256(model) != pointer["network_sha256"]:
        raise ValueError("final package changed the active rules or model")
    for name, entry in overlays.items():
        entry["packaged_sha256"] = sha256(package / "search/source" / name)
    artifact_hashes = {
        path.relative_to(package).as_posix(): sha256(path)
        for path in sorted(package.rglob("*")) if path.is_file()
    }
    manifest = {
        "schema": "jieqi_cloud_selfplay_package_v1",
        "package_revision": PACKAGE_REVISION,
        "baseline_id": pointer["id"],
        "baseline_search_executable_sha256": pointer["search_sha256"],
        "model_sha256": pointer["network_sha256"],
        "rulespec_sha256": sha256(rules),
        "rule_family": "mistboard_jieqi",
        "baseline_rulespec_sha256": record["rulespec_sha256"],
        "checkpoint_sha256": record["network"]["checkpoint_sha256"],
        "source_tree": "frozen search, Mistboard rule sources and recorded Linux portability adaptations",
        "rule_overlays": overlays,
        "source_adaptations": "source_adaptations.json",
        "prior_data": ({"games": prior_summary["games"],
                        "positions": prior_summary["positions"],
                        "model_sha256": prior_summary["model_sha256"],
                        "rulespec_sha256": prior_summary["rulespec_sha256"]}
                       if prior_summary else None),
        "files": artifact_hashes,
    }
    manifest_path = package / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    sums = [f"{sha256(path)}  {path.relative_to(package).as_posix()}"
            for path in sorted(package.rglob("*")) if path.is_file()]
    (package / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")

    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz", compresslevel=6) as tar:
        tar.add(package, arcname=package.name)
    print(json.dumps({
        "package": str(package), "archive": str(archive),
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha256(archive),
        "files": len(sums) + 1,
        "baseline_id": pointer["id"],
        "model_sha256": pointer["network_sha256"],
        "prior_games": prior_summary["games"] if prior_summary else 0,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
