#!/usr/bin/env python3
"""Prepare a deterministic, whole-game 300k-record ABJ v3 training subset."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

from convert_abj_records_to_network_v2 import game_groups, validate_game
from convert_abj_records_to_network_v3 import (
    BOARD_CHANNELS,
    GLOBAL_DIM,
    HEADER_V2,
    RECORD_BYTES,
    write_group,
)
from validate_network_v3_dataset import validate


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def iter_source_groups(source_dir: Path, source_meta: dict):
    source_gid = 0
    for shard in source_meta["shards"]:
        path = source_dir / shard["path"]
        local_games = 0
        with path.open("rb") as source:
            for group in game_groups(source, shard["records"]):
                yield source_gid, group
                source_gid += 1
                local_games += 1
        if local_games != shard["games"]:
            raise ValueError(f"decoded game count mismatch in {path.name}")
    if source_gid != source_meta["completed_games"]:
        raise ValueError("source shard game total disagrees with the production manifest")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_dir", type=Path,
                        help="directory containing the manifest's audited 112-byte shards")
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--train-records", type=int, default=300_000)
    parser.add_argument("--sample-seed", type=int, default=20261114)
    parser.add_argument("--finalize-existing", action="store_true",
                        help="validate and finalize dataset_v3.bin after a prior conversion")
    parser.add_argument("--finalize-dataset-only", action="store_true",
                        help="recover the manifest after dataset validation already completed")
    args = parser.parse_args()
    if args.train_records < 1:
        parser.error("train-records must be positive")

    source_dir = args.source_dir.resolve()
    source_manifest = args.source_manifest.resolve()
    output_dir = args.output_dir.resolve()
    if not source_dir.is_dir() or not source_manifest.is_file():
        raise FileNotFoundError("source shard directory and manifest must exist")
    dataset = output_dir / "dataset_v3.bin"
    if output_dir.exists():
        if not (args.finalize_existing or args.finalize_dataset_only) or not dataset.is_file():
            raise FileExistsError(f"refusing to overwrite {output_dir}")
    elif args.finalize_existing or args.finalize_dataset_only:
        raise FileNotFoundError(f"cannot finalize missing dataset in {output_dir}")
    else:
        output_dir.mkdir(parents=True)

    source_meta = json.loads(source_manifest.read_text(encoding="utf-8"))
    if source_meta.get("status") != "COMPLETE":
        raise ValueError("source production manifest is not COMPLETE")
    if source_meta.get("completed_records", 0) <= 0:
        raise ValueError("source manifest has no completed records")
    raw_count = sum(shard["records"] for shard in source_meta["shards"])
    if raw_count != source_meta["completed_records"]:
        raise ValueError("shard record total disagrees with the production manifest")
    for shard in source_meta["shards"]:
        path = source_dir / shard["path"]
        if not path.is_file() or path.stat().st_size != shard["bytes"]:
            raise ValueError(f"missing or truncated production shard: {path}")
        if sha256(path) != shard["sha256"]:
            raise ValueError(f"production shard hash mismatch: {path}")

    started = time.perf_counter()
    if args.finalize_dataset_only:
        manifest_path = output_dir / "manifest.json"
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (previous.get("status") != "failed"
                or previous.get("source_manifest") != str(source_manifest)
                or previous.get("sample_seed") != args.sample_seed):
            raise ValueError("existing manifest is not a matching failed preparation run")
        validation = validate(dataset)
        if "train_records" in validation:
            raise AssertionError("validator unexpectedly returned a training split")
        from train_cnn_v2_candidate import open_dataset
        _, train_ids, val_ids, dataset_info = open_dataset(dataset)
        if (dataset_info["games"] != validation["games"]
                or dataset_info["records"] != validation["records"]):
            raise ValueError("training reader and dataset validator totals differ")
        if len(train_ids) < args.train_records:
            raise ValueError("whole-game split fell short of requested training records")
        previous.pop("error", None)
        previous.update({
            "status": "complete",
            "recovered_after_validation": True,
            "source_manifest_sha256": sha256(source_manifest),
            "source_shards": [
                {"path": shard["path"], "sha256": shard["sha256"],
                 "records": shard["records"]}
                for shard in source_meta["shards"]
            ],
            "games": validation["games"],
            "records": validation["records"],
            "train_records": len(train_ids),
            "validation_records": len(val_ids),
            "outcome_loss_draw_win": validation["outcome_loss_draw_win"],
            "dataset": str(dataset),
            "dataset_bytes": dataset.stat().st_size,
            "dataset_sha256": sha256(dataset),
            "validation": validation,
            "dataset_info": dataset_info,
            "selected_gids_sha256": None,
            "elapsed_seconds": time.perf_counter() - started,
        })
        save_json(manifest_path, previous)
        print(json.dumps({key: previous[key] for key in (
            "status", "games", "records", "train_records",
            "validation_records", "dataset_bytes", "elapsed_seconds",
        )}, ensure_ascii=True), flush=True)
        return 0

    manifest = {
        "status": "preparing",
        "source_shard_dir": str(source_dir),
        "source_manifest": str(source_manifest),
        "source_games": source_meta["completed_games"],
        "source_records": raw_count,
        "target_train_records": args.train_records,
        "sample_seed": args.sample_seed,
        "split": "selected games sorted by source gid; new gid % 10 == 0 is validation",
        "record_bytes": RECORD_BYTES,
    }
    receipt = output_dir / "manifest.json"
    save_json(receipt, manifest)
    started = time.perf_counter()
    try:
        lengths = []
        for gid, group in iter_source_groups(source_dir, source_meta):
            validate_game(group)
            lengths.append(len(group))
            if (gid + 1) % 10_000 == 0:
                print(json.dumps({"stage": "scan", "games": gid + 1}), flush=True)
        if len(lengths) != source_meta["completed_games"]:
            raise ValueError("decoded game count disagrees with the audited manifest")

        order = list(range(len(lengths)))
        random.Random(args.sample_seed).shuffle(order)
        selected = []
        train_count = 0
        validation_count = 0
        cursor = 0
        while train_count < args.train_records:
            take = max(1, min(32, len(order) - cursor))
            if take == 0:
                raise ValueError("source games cannot satisfy requested train-record count")
            selected.extend(order[cursor:cursor + take])
            cursor += take
            selected.sort()
            train_count = sum(
                lengths[source_gid]
                for new_gid, source_gid in enumerate(selected)
                if new_gid % 10 != 0
            )
            validation_count = sum(
                lengths[source_gid]
                for new_gid, source_gid in enumerate(selected)
                if new_gid % 10 == 0
            )
            if train_count < args.train_records and cursor == len(order):
                raise ValueError("all source games exhausted before reaching target")
        selected_set = set(selected)
        new_gid = {source_gid: index for index, source_gid in enumerate(selected)}
        selected_digest = hashlib.sha256(
            ",".join(map(str, selected)).encode("ascii")
        ).hexdigest()
        temporary = dataset.with_name(dataset.name + ".tmp")
        if args.finalize_existing:
            written_games = len(selected)
            written_records = sum(lengths[source_gid] for source_gid in selected)
            class_totals = None
        else:
            if temporary.exists():
                raise FileExistsError(f"refusing to overwrite {temporary}")
            written_games = 0
            written_records = 0
            class_totals = Counter()
            with temporary.open("w+b") as output:
                output.write(HEADER_V2.pack(
                    b"JQ2D", 3, BOARD_CHANNELS, 10, 9, GLOBAL_DIM, RECORD_BYTES,
                    0, source_meta["nodes"], source_meta["workers"],
                    source_meta["max_ply"], source_meta["seed_base"], 0,
                ))
                for source_gid, group in iter_source_groups(source_dir, source_meta):
                    if source_gid not in selected_set:
                        continue
                    stats = write_group(
                        output, group, new_gid[source_gid], source_meta["seed_base"]
                    )
                    class_totals.update(stats)
                    written_games += 1
                    written_records += len(group)
                    if written_games % 500 == 0:
                        print(json.dumps({"stage": "convert", "games": written_games,
                                          "records": written_records}), flush=True)
                output.seek(0)
                output.write(HEADER_V2.pack(
                    b"JQ2D", 3, BOARD_CHANNELS, 10, 9, GLOBAL_DIM, RECORD_BYTES,
                    written_games, source_meta["nodes"], source_meta["workers"],
                    source_meta["max_ply"], source_meta["seed_base"], written_records,
                ))
            temporary.replace(dataset)
        validation = validate(dataset)
        if validation["games"] != written_games or validation["records"] != written_records:
            raise ValueError("converted dataset validation totals mismatch")
        validation["train_records"] = train_count
        validation["validation_records"] = validation_count
        if train_count < args.train_records:
            raise ValueError("whole-game split fell short of requested training records")

        manifest.update({
            "status": "complete",
            "source_manifest_sha256": sha256(source_manifest),
            "source_shards": [
                {"path": shard["path"], "sha256": shard["sha256"],
                 "records": shard["records"]}
                for shard in source_meta["shards"]
            ],
            "selected_source_gids": selected,
            "selected_gids_sha256": selected_digest,
            "games": written_games,
            "records": written_records,
            "train_records": validation["train_records"],
            "validation_records": validation["validation_records"],
            "outcome_loss_draw_win": validation["outcome_loss_draw_win"],
            "dataset": str(dataset),
            "dataset_bytes": dataset.stat().st_size,
            "dataset_sha256": sha256(dataset),
            "validation": validation,
            "class_totals": dict(class_totals) if class_totals is not None else None,
            "elapsed_seconds": time.perf_counter() - started,
        })
        save_json(receipt, manifest)
        print(json.dumps({key: manifest[key] for key in (
            "status", "games", "records", "train_records",
            "validation_records", "dataset_bytes", "elapsed_seconds",
        )}, ensure_ascii=True), flush=True)
    except BaseException as exc:
        manifest.update({"status": "failed", "error": repr(exc),
                         "elapsed_seconds": time.perf_counter() - started})
        save_json(receipt, manifest)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
