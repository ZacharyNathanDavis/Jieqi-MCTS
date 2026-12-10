#!/usr/bin/env python3
"""Validate and combine uploaded legacy and policy shards into compact CNN input."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import time
import numpy as np
from compact_cnn_dataset import DTYPE, HEADER, compact, training
from prepare_full_abj_policy_dataset_v3 import (
    read_batches, load_base, sha256, compressed_bytes, validate_policy,
    game_groups, write_group,
)


def convert_shard(task):
    batch_dir, batch_name, status, shard, gid_start, seed, zstd, output = task
    raw_path, policy_path = batch_dir / shard["raw_path"], batch_dir / shard["policy_path"]
    if sha256(raw_path) != shard["raw_compressed_sha256"] or sha256(policy_path) != shard["policy_compressed_sha256"]:
        raise ValueError(f"compressed hash mismatch: {batch_name}/{shard['index']}")
    raw = compressed_bytes(raw_path, zstd)
    policy = compressed_bytes(policy_path, zstd)
    if hashlib.sha256(raw).hexdigest() != shard["raw_sha256"] or hashlib.sha256(policy).hexdigest() != shard["policy_sha256"]:
        raise ValueError("decompressed hash mismatch")
    counts = validate_policy(raw, policy, shard["records"], status["policy_topk"])
    if dict(counts) != {int(k): v for k, v in shard["policy_candidate_counts"].items()}:
        raise ValueError("candidate count mismatch")
    games, records = 0, 0
    with Path(output).open("wb") as out:
        for group in game_groups(io.BytesIO(raw), shard["records"]):
            buffer = io.BytesIO()
            write_group(buffer, group, gid_start + games, seed)
            rows = np.frombuffer(buffer.getvalue(), dtype=training.DTYPE)
            compact(rows).tofile(out)
            games += 1
            records += len(group)
    if (games, records) != (shard["games"], shard["records"]):
        raise ValueError("decoded game/record counts mismatch")
    return {"path": str(output), "games": games, "records": records, "candidates": dict(counts)}


def validate_compact(path, games, records, seed):
    rows = np.memmap(path, dtype=DTYPE, offset=HEADER.size, shape=(records,), mode="r")
    pg, pp, ps, po = -1, -1, -1, -1
    train_count = 0
    for start in range(0, records, 65536):
        b = rows[start:start + 65536]
        gids, ply, side, outcome = b["gid"], b["ply"], b["side"], b["outcome"]
        if np.any(b["seed"] != seed) or np.any(side > 1) or np.any(outcome > 2):
            raise ValueError("invalid compact metadata")
        if np.any(b["source"] >= 90) or np.any(b["target"] >= 90) or np.any(b["source"] == b["target"]):
            raise ValueError("invalid compact action")
        g = b["globals"]
        if not np.isfinite(g).all() or np.any(g < 0) or np.any(g > 1.00001):
            raise ValueError("invalid global features")
        if int(gids[0]) == pg:
            if int(ply[0]) != pp + 1 or int(side[0]) == ps or int(outcome[0]) != 2 - po:
                raise ValueError("invalid chunk continuation")
        elif int(gids[0]) != pg + 1 or ply[0] != 0:
            raise ValueError("invalid chunk game boundary")
        same = gids[1:] == gids[:-1]
        if (np.any(ply[1:][same] != ply[:-1][same] + 1)
                or np.any(side[1:][same] == side[:-1][same])
                or np.any(outcome[1:][same] != 2 - outcome[:-1][same])
                or np.any(gids[1:][~same] != gids[:-1][~same] + 1)
                or np.any(ply[1:][~same] != 0)):
            raise ValueError("invalid compact row sequence")
        pg, pp, ps, po = map(int, (gids[-1], ply[-1], side[-1], outcome[-1]))
        train_count += int(np.count_nonzero(gids % 10 != 0))
    if pg != games - 1:
        raise ValueError("compact game total mismatch")
    return {"train_records": train_count, "validation_records": records - train_count}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("package", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--zstd", required=True)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    base_path = args.package / "legacy_v3/dataset_v3.bin"
    base = load_base(base_path)
    manifest = json.loads((base_path.parent / "manifest.json").read_text())
    if sha256(base_path) != manifest["dataset_sha256"]:
        raise ValueError("legacy dataset hash mismatch")
    pending, sources = read_batches(args.package, (
        "20261115_1900", "20261115_2359", "20261116_1340", "20261116_1900"), None)
    for s in sources:
        if (s["nodes"], s["workers"], s["max_ply"]) != (base["nodes"], base["workers"], base["max_ply"]):
            raise ValueError("source configuration mismatch")
    total_games = base["games"] + sum(s[3]["games"] for s in pending)
    total_records = base["records"] + sum(s[3]["records"] for s in pending)
    stage = args.output.parent / (args.output.name + ".shards")
    stage.mkdir(exist_ok=False)
    tasks = []
    gid = base["games"]
    for i, item in enumerate(pending):
        tasks.append((*item, gid, base["seed"], args.zstd, stage / f"{i:04d}.bin"))
        gid += item[3]["games"]
    temp = args.output.with_suffix(".tmp")
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool, temp.open("wb") as out:
        out.write(HEADER.pack(b"JQCP", 1, 18, 10, 9, 20, DTYPE.itemsize,
                              total_games, base["nodes"], base["workers"], base["max_ply"], base["seed"], total_records))
        futures = [pool.submit(convert_shard, task) for task in tasks]
        base_rows = np.memmap(base_path, dtype=training.DTYPE, offset=HEADER.size,
                              shape=(base["records"],), mode="r")
        for start in range(0, len(base_rows), 8192):
            compact(base_rows[start:start + 8192]).tofile(out)
        del base_rows
        print(json.dumps({"stage": "legacy_converted", "records": base["records"]}), flush=True)
        counts = Counter()
        for i, f in enumerate(futures):
            result = f.result()
            path = Path(result["path"])
            with path.open("rb") as source:
                while block := source.read(4 * 1024 * 1024):
                    out.write(block)
            path.unlink()
            counts.update(result["candidates"])
            print(json.dumps({"stage": "shard_converted", "shard": i + 1, "shards": len(tasks),
                              "elapsed_seconds": time.monotonic() - started}), flush=True)
    if temp.stat().st_size != HEADER.size + total_records * DTYPE.itemsize:
        raise ValueError("compact file size mismatch")
    split = validate_compact(temp, total_games, total_records, base["seed"])
    os.replace(temp, args.output)
    stage.rmdir()
    summary = {"status": "complete", "games": total_games, "records": total_records,
               "record_bytes": DTYPE.itemsize, "dataset_bytes": args.output.stat().st_size,
               "dataset_sha256": sha256(args.output), "source_batches": sources,
               "base_sha256": manifest["dataset_sha256"], "split": split,
               "policy_target": "ABJ played move one-hot; top-K sidecars hash/alignment checked and retained in source",
               "elapsed_seconds": time.monotonic() - started}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
