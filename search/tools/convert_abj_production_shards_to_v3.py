#!/usr/bin/env python3
"""Convert every audited ABJ production shard into one observer-only JQ2D v3 file."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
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
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    source_dir = args.source_dir.resolve()
    source_manifest = args.source_manifest.resolve()
    output_dir = args.output_dir.resolve()
    if not source_dir.is_dir() or not source_manifest.is_file():
        raise FileNotFoundError("source shard directory and manifest must exist")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    output_dir.mkdir(parents=True)

    source_meta = json.loads(source_manifest.read_text(encoding="utf-8"))
    if source_meta.get("status") != "COMPLETE":
        raise ValueError("source production manifest is not COMPLETE")
    if sum(shard["records"] for shard in source_meta["shards"]) != source_meta["completed_records"]:
        raise ValueError("shard record total disagrees with the production manifest")
    for shard in source_meta["shards"]:
        path = source_dir / shard["path"]
        if not path.is_file() or path.stat().st_size != shard["bytes"]:
            raise ValueError(f"missing or truncated production shard: {path}")
        if sha256(path) != shard["sha256"]:
            raise ValueError(f"production shard hash mismatch: {path}")

    dataset = output_dir / "dataset_v3.bin"
    temporary = dataset.with_name(dataset.name + ".tmp")
    manifest_path = output_dir / "manifest.json"
    manifest = {
        "status": "converting",
        "source_shard_dir": str(source_dir),
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": sha256(source_manifest),
        "source_games": source_meta["completed_games"],
        "source_records": source_meta["completed_records"],
        "source_shards": [
            {"path": shard["path"], "sha256": shard["sha256"],
             "games": shard["games"], "records": shard["records"],
             "bytes": shard["bytes"]}
            for shard in source_meta["shards"]
        ],
        "record_bytes": RECORD_BYTES,
        "training_scope": "all production games and records; no holdout",
        "started_unix": time.time(),
    }
    save_json(manifest_path, manifest)
    started = time.perf_counter()
    try:
        scanned_games = 0
        scanned_records = 0
        for _, group in iter_source_groups(source_dir, source_meta):
            validate_game(group)
            scanned_games += 1
            scanned_records += len(group)
            if scanned_games % 10_000 == 0:
                print(json.dumps({"stage": "scan", "games": scanned_games,
                                  "records": scanned_records}), flush=True)
        if (scanned_games != source_meta["completed_games"]
                or scanned_records != source_meta["completed_records"]):
            raise ValueError("decoded source totals disagree with the production manifest")

        written_games = 0
        written_records = 0
        outcomes = Counter()
        with temporary.open("w+b") as output:
            output.write(HEADER_V2.pack(
                b"JQ2D", 3, BOARD_CHANNELS, 10, 9, GLOBAL_DIM, RECORD_BYTES,
                0, source_meta["nodes"], source_meta["workers"],
                source_meta["max_ply"], source_meta["seed_base"], 0,
            ))
            for gid, group in iter_source_groups(source_dir, source_meta):
                outcomes.update(write_group(output, group, gid, source_meta["seed_base"]))
                written_games += 1
                written_records += len(group)
                if written_games % 1_000 == 0:
                    print(json.dumps({"stage": "convert", "games": written_games,
                                      "records": written_records}), flush=True)
            output.seek(0)
            output.write(HEADER_V2.pack(
                b"JQ2D", 3, BOARD_CHANNELS, 10, 9, GLOBAL_DIM, RECORD_BYTES,
                written_games, source_meta["nodes"], source_meta["workers"],
                source_meta["max_ply"], source_meta["seed_base"], written_records,
            ))
        os.replace(temporary, dataset)
        validation = validate(dataset)
        if (validation["games"] != source_meta["completed_games"]
                or validation["records"] != source_meta["completed_records"]):
            raise ValueError("converted dataset totals disagree with the source production run")

        manifest.update({
            "status": "complete",
            "games": written_games,
            "records": written_records,
            "dataset": str(dataset),
            "dataset_bytes": dataset.stat().st_size,
            "dataset_sha256": sha256(dataset),
            "outcome_loss_draw_win": validation["outcome_loss_draw_win"],
            "validation": validation,
            "class_totals": dict(outcomes),
            "elapsed_seconds": time.perf_counter() - started,
            "finished_unix": time.time(),
        })
        save_json(manifest_path, manifest)
        print(json.dumps({key: manifest[key] for key in (
            "status", "games", "records", "dataset_bytes", "dataset_sha256",
            "elapsed_seconds",
        )}, ensure_ascii=True), flush=True)
    except BaseException as exc:
        temporary.unlink(missing_ok=True)
        manifest.update({"status": "failed", "error": repr(exc),
                         "elapsed_seconds": time.perf_counter() - started})
        save_json(manifest_path, manifest)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
