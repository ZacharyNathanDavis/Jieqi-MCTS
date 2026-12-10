#!/usr/bin/env python3
"""Merge finalized Graph/Chance snapshots while preserving per-game provenance."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path


def atomic_json(path: Path, value: object) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_manifest(path: Path) -> tuple[dict, dict, list[Path], list[int]]:
    plan = json.loads((path / "plan.json").read_text(encoding="utf-8"))
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if plan.get("schema") != "jieqi_graph_selfplay_snapshot_v1":
        raise ValueError(f"not a finalized snapshot: {path}")
    if summary.get("state") != "COMPLETE" or summary.get("failures"):
        raise ValueError(f"snapshot is not complete and clean: {path}")
    if plan.get("model_sha256") != summary.get("model_sha256"):
        raise ValueError(f"model hash mismatch: {path}")
    if plan.get("rulespec_sha256") != summary.get("rulespec_sha256"):
        raise ValueError(f"rules hash mismatch: {path}")
    if plan.get("feature_encoding") != "180-byte-pack16-lsb-first + 20 little-endian float32 globals":
        raise ValueError(f"unsupported feature encoding: {path}")
    if plan.get("policy_target") != "root decision-edge visit counts over complete legal set":
        raise ValueError(f"unsupported policy target: {path}")

    paths = sorted(path.glob("game_*.jsonl.gz"))
    ids = [int(gid) for gid in plan.get("game_ids", [])]
    if len(paths) != int(summary["games"]) or len(ids) != len(paths) or len(set(ids)) != len(ids):
        raise ValueError(f"game manifest mismatch: {path}")
    observed = []
    for shard in paths:
        with gzip.open(shard, "rt", encoding="utf-8") as stream:
            header = json.loads(stream.readline())
        gid = int(header["gid"])
        if shard.name != f"game_{gid:06d}.jsonl.gz" or gid not in ids:
            raise ValueError(f"invalid shard identity: {shard}")
        if header.get("result") not in (1, 2, 3) or int(header.get("plies", 0)) < 1:
            raise ValueError(f"invalid terminal game header: {shard}")
        observed.append(gid)
    if set(observed) != set(ids):
        raise ValueError(f"incomplete game shards: {path}")
    return plan, summary, paths, ids


def rewrite_game(source: Path, destination: Path, old_gid: int, new_gid: int,
                 source_index: int) -> int:
    temp = destination.with_suffix(destination.suffix + ".tmp")
    count = 0
    with gzip.open(source, "rt", encoding="utf-8") as src, temp.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as dst:
            header = json.loads(next(src))
            if int(header["gid"]) != old_gid:
                raise ValueError(f"source gid changed while merging: {source}")
            header["gid"] = new_gid
            header["source_dataset_index"] = source_index
            header["source_game_id"] = old_gid
            dst.write((json.dumps(header, separators=(",", ":")) + "\n").encode())
            for line in src:
                row = json.loads(line)
                if int(row["gid"]) != old_gid or int(row["ply"]) != count:
                    raise ValueError(f"broken position sequence in {source}")
                row["gid"] = new_gid
                visits = row["visit_counts"]
                if (len(visits) != len(row["legal_actions"])
                        or sum(int(value) for value in visits) != int(row["root_visit_total"])):
                    raise ValueError(f"invalid visit target in {source}, ply {count}")
                dst.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
                count += 1
    os.replace(temp, destination)
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("datasets", nargs="+", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error(f"output already exists: {out}")

    sources = []
    common_model = common_rules = common_features = common_policy = None
    for source_path in args.datasets:
        path = source_path.resolve()
        plan, summary, paths, ids = source_manifest(path)
        if common_model is None:
            common_model, common_rules = plan["model_sha256"], plan["rulespec_sha256"]
            common_features, common_policy = plan["feature_encoding"], plan["policy_target"]
        if (plan["model_sha256"] != common_model or plan["rulespec_sha256"] != common_rules
                or plan["feature_encoding"] != common_features or plan["policy_target"] != common_policy):
            parser.error(f"incompatible self-play snapshot: {path}")
        sources.append((path, plan, summary, paths, ids))

    out.mkdir(parents=True)
    source_receipts = []
    game_ids = []
    positions = 0
    next_gid = 0
    engine_hashes = []
    for source_index, (path, plan, summary, paths, ids) in enumerate(sources):
        start_gid = next_gid
        shard_digest = hashlib.sha256()
        rows = 0
        by_gid = {}
        for shard in paths:
            with gzip.open(shard, "rt", encoding="utf-8") as stream:
                source_gid = int(json.loads(stream.readline())["gid"])
            by_gid[source_gid] = shard
        for source_gid in sorted(ids):
            shard = by_gid[source_gid]
            shard_digest.update(f"{source_gid}:".encode())
            shard_digest.update(sha256(shard).encode())
            rows += rewrite_game(shard, out / f"game_{next_gid:06d}.jsonl.gz",
                                 source_gid, next_gid, source_index)
            game_ids.append(next_gid)
            next_gid += 1
        positions += rows
        engine_hashes.append(plan.get("engine_sha256"))
        source_receipts.append({
            "path": str(path), "game_id_start": start_gid,
            "game_id_stop_exclusive": next_gid, "games": len(paths),
            "positions": rows, "model_sha256": plan["model_sha256"],
            "engine_sha256": plan.get("engine_sha256"),
            "rulespec_sha256": plan["rulespec_sha256"],
            "movetime_ms": int(plan.get("movetime_ms", 0)),
            "fixed_simulations": plan.get("simulations") if not plan.get("movetime_ms", 0) else None,
            "shard_manifest_sha256": shard_digest.hexdigest(),
        })

    if len(set(engine_hashes)) != 1:
        engine_sha = None
    else:
        engine_sha = engine_hashes[0]
    base = sources[0][1]
    plan = {
        "schema": "jieqi_graph_selfplay_snapshot_v1",
        "games": next_gid, "game_ids": game_ids,
        "snapshot_of": "mixed finalized Graph/Chance snapshots",
        "snapshot_stop_reason": "USER_REQUEST",
        "source_collection_state": "MIXED_FINALIZED_SNAPSHOTS",
        "model_sha256": common_model, "engine_sha256": engine_sha,
        "engine_hashes": engine_hashes, "rulespec_sha256": common_rules,
        "rulespec": base.get("rulespec"), "feature_encoding": common_features,
        "policy_target": common_policy,
        "worlds": base.get("worlds"), "graph_depth": base.get("graph_depth"),
        "batch_rounds": base.get("batch_rounds"),
        "graph_recursive_q": base.get("graph_recursive_q"),
        "budget_mode": "mixed; see sources",
        "movetime_ms": 0, "simulations": None, "fixed_simulations": None,
        "sources": source_receipts,
    }
    summary = {
        "state": "COMPLETE", "games": next_gid, "target_games": next_gid,
        "positions": positions, "failures": [], "stop_reason": "USER_REQUEST",
        "source_collection_state": "MIXED_FINALIZED_SNAPSHOTS",
        "model_sha256": common_model, "engine_sha256": engine_sha,
        "engine_hashes": engine_hashes, "rulespec_sha256": common_rules,
    }
    atomic_json(out / "plan.json", plan)
    atomic_json(out / "summary.json", summary)
    atomic_json(out / "status.json", summary)
    print(json.dumps({"dataset": str(out), "games": next_gid,
                      "positions": positions, "sources": source_receipts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
