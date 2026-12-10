"""Whole-game replay window with stable validation identities across generations."""
import gzip
import json
from pathlib import Path

from .common import atomic_json, digest, object_hash, read_json, available_ram


def game_identity(header):
    # Model/gid are intentionally excluded: the same hidden deal cannot move
    # between train and validation just because the champion or directory changes.
    return str(int(header["seed"]))


def budget_plan_for_game(plan, gid):
    """Resolve the schedule that was active when a completed game was played."""
    for transition in reversed(plan.get("simulation_budget_history", [])):
        if any(int(row["gid"]) == int(gid) for row in transition.get("completed_games", [])):
            return {**plan, **transition["from"]}
    return plan


def is_validation(identity, fraction):
    return int(object_hash(identity)[:16], 16) / 2**64 < fraction


def inventory(collection, expected_rules):
    collection = Path(collection)
    plan = read_json(collection / "plan.json")
    summary = read_json(collection / "summary.json")
    audit = read_json(collection / "quality_audit.json")
    if summary.get("state") != "COMPLETE" or summary.get("failures") or audit.get("errors"):
        raise ValueError(f"collection is not finalized and audited: {collection}")
    if plan.get("rulespec_sha256") != expected_rules or summary.get("rulespec_sha256") != expected_rules:
        raise ValueError("incompatible rules in replay collection")
    if plan.get("feature_encoding") != "180-byte-pack16-lsb-first + 20 little-endian float32 globals":
        raise ValueError("unsupported observation encoding")
    if plan.get("policy_target") != "root decision-edge visit counts over complete legal set":
        raise ValueError("unsupported policy target")
    for key in ("model_sha256", "engine_sha256", "rulespec_sha256"):
        if plan.get(key) != summary.get(key) or plan.get(key) != audit.get(key):
            raise ValueError(f"collection identity changed: {key}")
    shards = sorted(collection.glob("game_*.jsonl.gz"))
    if len(shards) != summary["games"] or len(shards) != plan["games"] or audit["valid_games"] != len(shards):
        raise ValueError("incomplete collection")
    rows = []
    for shard in shards:
        with gzip.open(shard, "rt", encoding="utf-8") as stream:
            header = json.loads(stream.readline())
        if header["result"] not in (1, 2, 3) or header["plies"] < 1:
            raise ValueError("nonterminal replay shard")
        rows.append({"path": str(shard.resolve()), "sha256": digest(shard),
                     "identity": game_identity(header), "plies": int(header["plies"]),
                     "model_sha256": plan["model_sha256"], "rulespec_sha256": expected_rules,
                     "plan_sha256": digest(collection / "plan.json")})
    return rows


def build_window(collections, out, fixed_validation_file, config, rules_hash):
    rows_by_round = [inventory(p, rules_hash) for p in collections]
    all_rows = [row for rows in rows_by_round for row in rows]
    # Duplicates from resumed/copied collections must not overweight a trajectory.
    unique = {}
    for row in all_rows:
        if row["identity"] in unique and unique[row["identity"]]["sha256"] != row["sha256"]:
            raise ValueError("duplicate hidden-deal seed across different games")
        unique[row["identity"]] = row
    fraction = config["validation_fraction"]
    fixed_validation_file = Path(fixed_validation_file)
    if fixed_validation_file.exists():
        fixed = read_json(fixed_validation_file)
        if fixed["rulespec_sha256"] != rules_hash or fixed["validation_fraction"] != fraction:
            raise ValueError("fixed validation identity/config changed")
        validation = fixed["games"]
    else:
        validation, count = [], 0
        # Establish the fixed screen from the first batch only; never add its games
        # to gradients. Later held-out games remain excluded and can be evaluated separately.
        for row in rows_by_round[0]:
            if is_validation(row["identity"], fraction) and count + row["plies"] <= config["max_validation_positions"]:
                validation.append(row)
                count += row["plies"]
        if len(validation) < 2:
            raise ValueError("need at least two naturally held-out games; increase games_per_round")
        fixed = {"schema": "jieqi_fixed_validation_v1", "rulespec_sha256": rules_hash,
                 "validation_fraction": fraction, "games": validation}
        atomic_json(fixed_validation_file, fixed)
    validation_ids = {row["identity"] for row in validation}
    # Decoded arrays + policy objects + Python overhead. Limit complete games,
    # with a container-aware RAM bound; never silently truncate individual games.
    ram_cap = max(0, int(available_ram() * 0.45 / 18000) - sum(r["plies"] for r in validation))
    cap = min(config["max_train_positions"], ram_cap)
    training, count = [], 0
    for row in reversed(list(unique.values())):
        if row["identity"] in validation_ids or is_validation(row["identity"], fraction):
            continue
        if count + row["plies"] <= cap:
            training.append(row)
            count += row["plies"]
    if len(training) < 8 or count < 100:
        raise ValueError("replay window too small; need >=8 training games and 100 positions")
    manifest = {"schema": "jieqi_replay_window_v1", "train": list(reversed(training)),
                "validation": validation, "train_positions": count,
                "validation_positions": sum(r["plies"] for r in validation),
                "rulespec_sha256": rules_hash, "effective_position_cap": cap,
                "validation_manifest_sha256": digest(fixed_validation_file),
                "sources": [str(Path(p).resolve()) for p in collections]}
    manifest["identity"] = object_hash(manifest)
    atomic_json(out, manifest)
    return manifest


def load_records(entries):
    import numpy as np
    from train_graph_selfplay_candidate import decode_features
    from selfplay_runtime import verify_search_budget
    records = []
    for gid, entry in enumerate(entries):
        shard = Path(entry["path"])
        if digest(shard) != entry["sha256"] or digest(shard.parent / "plan.json") != entry["plan_sha256"]:
            raise ValueError("immutable replay input changed")
        plan = read_json(shard.parent / "plan.json")
        game_plan = budget_plan_for_game(plan, int(Path(entry["path"]).name.split(".", 1)[0].split("_")[1]))
        with gzip.open(shard, "rt", encoding="utf-8") as stream:
            header = json.loads(stream.readline())
            if game_identity(header) != entry["identity"]:
                raise ValueError("hidden-deal identity changed")
            if int(header["gid"]) != int(Path(entry["path"]).name.split(".", 1)[0].split("_")[1]):
                raise ValueError("replay manifest game id changed")
            n = 0
            for n, line in enumerate(stream, 1):
                row = json.loads(line)
                side = row["side"]
                expected = 1 if header["result"] == 3 else 2 if header["result"] == side + 1 else 0
                legal = np.asarray(row["legal_actions"], dtype=np.int32)
                visits = np.asarray(row["visit_counts"], dtype=np.float32)
                if (row["ply"] != n - 1 or row["gid"] != header["gid"] or row["outcome"] != expected
                        or side not in (0, 1) or not len(legal) or len(set(legal.tolist())) != len(legal)
                        or visits.shape != legal.shape or np.any(legal < 0) or np.any(legal >= 8100)
                        or not np.isfinite(visits).all() or np.any(visits < 0) or np.any(visits != np.floor(visits))
                        or not -1 <= row["root_value"] <= 1 or row["chosen_action"] not in legal):
                    raise ValueError(f"invalid replay target: {shard}:{n}")
                if plan.get('budget_mode','').startswith('mixed'):
                    if int(row['simulations'])!=int(visits.sum()) or int(visits.sum())<=0:
                        raise ValueError('mixed historical search visits mismatch')
                else:
                    verify_search_budget(game_plan, int(row["simulations"]), int(visits.sum()), row['ply'])
                if int(row["root_visit_total"]) != int(visits.sum()):
                    raise ValueError("root visit total changed")
                records.append({"gid": gid, "side": side, "outcome": expected,
                                "features": decode_features(row["features_hex"]), "legal": legal,
                                "visits": visits, "root_value": float(row["root_value"])})
            if n != entry["plies"] or n != header["plies"]:
                raise ValueError("truncated replay game")
    return records
