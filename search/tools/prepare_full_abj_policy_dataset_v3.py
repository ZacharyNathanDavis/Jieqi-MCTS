#!/usr/bin/env python3
"""Merge validated JQ2D v3 data with compressed ABJ policy production shards."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import time

from convert_abj_records_to_network_v2 import ABJ_RECORD, game_groups
from convert_abj_records_to_network_v3 import (
    BOARD_CHANNELS,
    GLOBAL_DIM,
    HEADER_V2,
    RECORD_BYTES,
    write_group,
)


HEADER = struct.Struct("<4s10IQQ")
META = struct.Struct("<QI HBB")
POLICY_RECORD_BYTES = 17
DEFAULT_BATCHES = (
    "20261115_1900",
    "20261115_2359",
    "20261116_1340",
    "20261116_1900",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_base(path: Path):
    with path.open("rb") as stream:
        raw = stream.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError("base dataset has a truncated header")
    values = HEADER.unpack(raw)
    (magic, version, channels, height, width, global_dim, record_bytes,
     games, nodes, workers, max_ply, seed, records) = values
    expected = HEADER.size + records * record_bytes
    if (magic != b"JQ2D" or version != 3 or channels != BOARD_CHANNELS
            or height != 10 or width != 9 or global_dim != GLOBAL_DIM
            or record_bytes != RECORD_BYTES or games <= 1 or records <= 1
            or path.stat().st_size != expected):
        raise ValueError(f"unsupported or invalid base dataset header: {values}")
    return {
        "games": games, "records": records, "nodes": nodes,
        "workers": workers, "max_ply": max_ply, "seed": seed,
        "bytes": expected,
    }


def compressed_bytes(path: Path, zstd: str) -> bytes:
    subprocess.run([zstd, "-t", "--quiet", str(path)], check=True)
    return subprocess.run(
        [zstd, "-d", "-c", "--quiet", str(path)],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ).stdout


def validate_policy(raw_records: bytes, policy: bytes, records: int,
                    max_candidates: int) -> Counter[int]:
    if len(raw_records) != records * ABJ_RECORD.size:
        raise ValueError("decompressed ABJ records have the wrong byte count")
    if len(policy) != records * POLICY_RECORD_BYTES:
        raise ValueError("decompressed policy sidecar has the wrong byte count")

    counts: Counter[int] = Counter()
    for index in range(records):
        record = ABJ_RECORD.unpack_from(raw_records, index * ABJ_RECORD.size)
        played_move = record[107]
        offset = index * POLICY_RECORD_BYTES
        count = policy[offset]
        if not 1 <= count <= max_candidates:
            raise ValueError(f"invalid policy candidate count at record {index}")
        moves = []
        for rank in range(count):
            move = struct.unpack_from("<H", policy, offset + 1 + rank * 4)[0]
            source = move & 0x7F
            target = (move >> 7) & 0x7F
            if source >= 90 or target >= 90 or source == target:
                raise ValueError(f"invalid policy candidate at record {index}")
            moves.append(move)
        if moves[0] != played_move or len(set(moves)) != count:
            raise ValueError(f"policy candidates disagree with ABJ move at record {index}")
        counts[count] += 1
    return counts


def read_batches(package_root: Path, batch_names: tuple[str, ...],
                 max_shards: int | None):
    pending = []
    manifests = []
    for name in batch_names:
        batch_dir = package_root / "abj_policy" / name
        status_path = batch_dir / "status.json"
        if not status_path.is_file():
            raise FileNotFoundError(f"missing production status: {status_path}")
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("status") not in ("COMPLETE", "FAILED"):
            raise ValueError(f"unsupported status for batch {name}: {status.get('status')}")
        shards = status.get("shards", [])
        if not shards:
            raise ValueError(f"batch {name} has no completed published shards")
        if (sum(shard["games"] for shard in shards) != status["completed_games"]
                or sum(shard["records"] for shard in shards) != status["completed_records"]):
            raise ValueError(f"completed totals disagree with shard list for {name}")
        manifests.append({
            "batch": name, "status": status["status"],
            "games": status["completed_games"],
            "records": status["completed_records"],
            "nodes": status["nodes"], "workers": status["workers"],
            "max_ply": status["max_ply"], "policy_topk": status["policy_topk"],
        })
        for shard in shards:
            pending.append((batch_dir, name, status, shard))
    if max_shards is not None:
        pending = pending[:max_shards]
    if not pending:
        raise ValueError("no published shards selected")
    return pending, manifests


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("package_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-dataset", type=Path)
    parser.add_argument("--batches", nargs="+", default=DEFAULT_BATCHES)
    parser.add_argument("--max-shards", type=int)
    parser.add_argument("--zstd", default="zstd")
    parser.add_argument("--reserve-gib", type=float, default=4.0)
    args = parser.parse_args()

    package_root = args.package_root.resolve()
    output = args.output.resolve()
    zstd = shutil.which(args.zstd)
    if not package_root.is_dir() or not zstd:
        raise FileNotFoundError("package root or zstd executable is unavailable")
    if output.exists() or output.with_name(output.name + ".tmp").exists():
        raise FileExistsError("output or temporary output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)

    pending, source_manifests = read_batches(
        package_root, tuple(args.batches), args.max_shards
    )
    base = load_base(args.base_dataset) if args.base_dataset else None
    if base:
        expected_config = (base["nodes"], base["workers"], base["max_ply"])
        for manifest in source_manifests:
            if (manifest["nodes"], manifest["workers"], manifest["max_ply"]) != expected_config:
                raise ValueError(f"training configuration differs for batch {manifest['batch']}")

    selected_games = sum(item[3]["games"] for item in pending)
    selected_records = sum(item[3]["records"] for item in pending)
    base_games = base["games"] if base else 0
    base_records = base["records"] if base else 0
    total_games = base_games + selected_games
    total_records = base_records + selected_records
    required_bytes = HEADER.size + total_records * RECORD_BYTES
    reserve_bytes = int(args.reserve_gib * (1024 ** 3))
    if shutil.disk_usage(output.parent).free < required_bytes + reserve_bytes:
        raise OSError("insufficient free space for merged v3 dataset and reserve")

    seed = base["seed"] if base else pending[0][2]["seed_base"]
    nodes = base["nodes"] if base else pending[0][2]["nodes"]
    workers = base["workers"] if base else pending[0][2]["workers"]
    max_ply = base["max_ply"] if base else pending[0][2]["max_ply"]
    temporary = output.with_name(output.name + ".tmp")
    summary = {
        "status": "converting", "package_root": str(package_root),
        "base_dataset": str(args.base_dataset.resolve()) if args.base_dataset else None,
        "base": base, "source_batches": source_manifests,
        "selected_shards": len(pending), "expected_games": total_games,
        "expected_records": total_records, "record_bytes": RECORD_BYTES,
        "policy_target": "played move; candidate ranking scores are validated but not treated as probabilities",
        "started_unix": time.time(),
    }
    summary_path = output.with_suffix(output.suffix + ".manifest.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    appended_games = 0
    appended_records = 0
    candidate_totals: Counter[int] = Counter()
    started = time.perf_counter()
    try:
        with temporary.open("w+b") as out:
            out.write(HEADER_V2.pack(
                b"JQ2D", 3, BOARD_CHANNELS, 10, 9, GLOBAL_DIM,
                RECORD_BYTES, 0, nodes, workers, max_ply, seed, 0,
            ))
            if args.base_dataset:
                with args.base_dataset.open("rb") as source:
                    source.seek(HEADER.size)
                    while block := source.read(8 * 1024 * 1024):
                        out.write(block)

            for shard_number, (batch_dir, batch_name, status, shard) in enumerate(pending, 1):
                raw_path = batch_dir / shard["raw_path"]
                policy_path = batch_dir / shard["policy_path"]
                if sha256(raw_path) != shard["raw_compressed_sha256"]:
                    raise ValueError(f"record shard hash mismatch: {raw_path}")
                if sha256(policy_path) != shard["policy_compressed_sha256"]:
                    raise ValueError(f"policy shard hash mismatch: {policy_path}")
                raw_data = compressed_bytes(raw_path, zstd)
                policy_data = compressed_bytes(policy_path, zstd)
                if len(raw_data) != shard["raw_bytes"] or len(policy_data) != shard["policy_bytes"]:
                    raise ValueError(f"decompressed byte count mismatch in {batch_name}/{shard['index']}")
                observed_candidates = validate_policy(
                    raw_data, policy_data, shard["records"], status["policy_topk"]
                )
                expected_candidates = Counter({
                    int(count): int(total)
                    for count, total in shard["policy_candidate_counts"].items()
                })
                if observed_candidates != expected_candidates:
                    raise ValueError(f"policy candidate totals mismatch in {batch_name}/{shard['index']}")

                group_count = 0
                shard_records = 0
                with io.BytesIO(raw_data) as source:
                    for group in game_groups(source, shard["records"]):
                        write_group(out, group, base_games + appended_games, seed)
                        appended_games += 1
                        shard_records += len(group)
                        group_count += 1
                if group_count != shard["games"] or shard_records != shard["records"]:
                    raise ValueError(f"decoded totals mismatch in {batch_name}/{shard['index']}")
                appended_records += shard_records
                candidate_totals.update(observed_candidates)
                print(json.dumps({
                    "stage": "convert", "shard": shard_number,
                    "total_shards": len(pending), "batch": batch_name,
                    "games": appended_games, "records": appended_records,
                }), flush=True)

            if appended_games != selected_games or appended_records != selected_records:
                raise ValueError("converted ABJ totals disagree with selected shard metadata")
            out.seek(0)
            out.write(HEADER_V2.pack(
                b"JQ2D", 3, BOARD_CHANNELS, 10, 9, GLOBAL_DIM,
                RECORD_BYTES, total_games, nodes, workers, max_ply,
                seed, total_records,
            ))

        if temporary.stat().st_size != required_bytes:
            raise ValueError("final merged dataset size does not match its header")
        temporary.replace(output)
        summary.update({
            "status": "complete", "games": total_games,
            "records": total_records, "dataset_bytes": output.stat().st_size,
            "dataset_sha256": sha256(output),
            "converted_abj_games": appended_games,
            "converted_abj_records": appended_records,
            "policy_candidate_counts": dict(candidate_totals),
            "elapsed_seconds": time.perf_counter() - started,
            "finished_unix": time.time(),
        })
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "status": summary["status"], "games": total_games,
            "records": total_records, "dataset_bytes": summary["dataset_bytes"],
            "dataset_sha256": summary["dataset_sha256"],
            "elapsed_seconds": summary["elapsed_seconds"],
        }), flush=True)
    except BaseException as exc:
        temporary.unlink(missing_ok=True)
        summary.update({"status": "failed", "error": repr(exc),
                        "elapsed_seconds": time.perf_counter() - started})
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
