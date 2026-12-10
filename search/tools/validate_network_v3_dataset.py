#!/usr/bin/env python3
"""Validate JQ2D v3 observer inputs and ABJ score/action targets."""
import argparse
import struct
from pathlib import Path

import numpy as np


HEADER = struct.Struct("<4s10IQQ")
META = struct.Struct("<QI HBB")
AUX = struct.Struct("<hBB")
BOARD_FLOATS = 18 * 10 * 9
GLOBAL_FLOATS = 20
INPUT_FLOATS = BOARD_FLOATS + GLOBAL_FLOATS
RECORD_BYTES = META.size + AUX.size + INPUT_FLOATS * 4
DTYPE = np.dtype([
    ("seed", "<u8"), ("gid", "<u4"), ("ply", "<u2"),
    ("side", "u1"), ("outcome", "u1"), ("score", "<i2"),
    ("source", "u1"), ("target", "u1"),
    ("features", "<f4", (INPUT_FLOATS,)),
], align=False)


def validate(path: Path, chunk_size: int = 4096) -> dict[str, object]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if DTYPE.itemsize != RECORD_BYTES:
        raise AssertionError(f"internal dtype mismatch: {DTYPE.itemsize} != {RECORD_BYTES}")
    with path.open("rb") as f:
        raw = f.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError("truncated JQ2D header")
    values = HEADER.unpack(raw)
    (magic, version, channels, height, width, global_dim, record_bytes,
     games, nodes, threads, max_ply, seed, count) = values
    if (magic != b"JQ2D" or version != 3 or channels != 18 or height != 10
            or width != 9 or global_dim != 20 or record_bytes != RECORD_BYTES
            or games <= 0 or nodes <= 0 or threads <= 0 or max_ply <= 0
            or count <= 0):
        raise ValueError(f"unsupported or invalid header: {values}")
    expected_bytes = HEADER.size + count * RECORD_BYTES
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"file size mismatch: expected {expected_bytes}, got {path.stat().st_size}")

    rows = np.memmap(path, mode="r", dtype=DTYPE, offset=HEADER.size, shape=(count,))
    outcomes = np.zeros(3, dtype=np.int64)
    min_score = 32767
    max_score = -32768
    previous_gid = -1
    previous_ply = -1
    previous_side = -1
    previous_outcome = -1
    for start in range(0, count, chunk_size):
        end = min(count, start + chunk_size)
        block = rows[start:end]
        if (np.any(block["seed"] != seed) or np.any(block["side"] > 1)
                or np.any(block["outcome"] > 2)
                or np.any(block["source"] >= 90) or np.any(block["target"] >= 90)
                or np.any(block["source"] == block["target"])):
            raise ValueError(f"metadata/action target invalid near record {start}")
        features = block["features"]
        if not np.isfinite(features).all():
            raise ValueError(f"non-finite input near record {start}")
        board = features[:, :BOARD_FLOATS].reshape(-1, 18, 10, 9)
        global_features = features[:, BOARD_FLOATS:]
        if not np.all((board[:, :16] == 0) | (board[:, :16] == 1)):
            raise ValueError(f"non-binary piece plane near record {start}")
        occupied = board[:, :16].sum(axis=1)
        if np.any(occupied > 1.00001):
            raise ValueError(f"overlapping piece planes near record {start}")
        rank_coordinates = np.linspace(-1, 1, 10, dtype=np.float32)[None, :, None]
        file_coordinates = np.linspace(-1, 1, 9, dtype=np.float32)[None, None, :]
        if (not np.allclose(board[:, 16], rank_coordinates, atol=1e-6, rtol=0)
                or not np.allclose(board[:, 17], file_coordinates, atol=1e-6, rtol=0)):
            raise ValueError(f"coordinate plane mismatch near record {start}")
        if (np.any(global_features < -1e-6) or np.any(global_features > 1.00001)):
            raise ValueError(f"global feature outside [0,1] near record {start}")
        material_weights = np.array([9, 4, 4.5, 2, 2, 0, 1], dtype=np.float32)
        inventory_weights = material_weights[[0, 1, 2, 3, 4, 6]]
        denominators = np.array([2, 2, 2, 2, 2, 5], dtype=np.float32)
        for owner in range(2):
            dark_count = board[:, 14 + owner].sum(axis=(1, 2))
            material = (board[:, owner * 7:owner * 7 + 7].sum(axis=(2, 3))
                        * material_weights).sum(axis=1)
            inventory = global_features[:, owner * 6:owner * 6 + 6] * denominators
            inventory_count = inventory.sum(axis=1)
            if (not np.allclose(inventory, np.rint(inventory), atol=1e-5, rtol=0)
                    or np.any(inventory_count + 1e-5 < dark_count)):
                raise ValueError(f"inventory count mismatch near record {start}")
            inventory_material = (inventory * inventory_weights).sum(axis=1)
            average_material = np.divide(
                inventory_material, inventory_count,
                out=np.zeros_like(inventory_material), where=inventory_count > 0,
            )
            for actual, expected in (
                (global_features[:, 14 + owner], dark_count / 15),
                (global_features[:, 16 + owner], material / 48),
                (global_features[:, 18 + owner],
                 (material + dark_count * average_material) / 48),
            ):
                if not np.allclose(actual, expected, atol=1e-5, rtol=0):
                    raise ValueError(f"material/dark summary mismatch near record {start}")
        expected_ply = np.minimum(block["ply"], 400).astype(np.float32) / 400
        if not np.allclose(global_features[:, 13], expected_ply, atol=1e-6, rtol=0):
            raise ValueError(f"ply feature mismatch near record {start}")
        outcomes += np.bincount(block["outcome"], minlength=3)
        if len(block):
            min_score = min(min_score, int(block["score"].min()))
            max_score = max(max_score, int(block["score"].max()))

    # Keep the row-order check exact; each game is a contiguous ABJ record group.
    for i in range(count):
        row = rows[i]
        gid, ply, side, outcome = int(row["gid"]), int(row["ply"]), int(row["side"]), int(row["outcome"])
        if gid >= games:
            raise ValueError(f"game id out of range at record {i}")
        if gid != previous_gid:
            if gid != previous_gid + 1 or ply != 0:
                raise ValueError(f"bad game boundary at record {i}")
            previous_gid, previous_ply = gid, -1
            previous_side, previous_outcome = -1, -1
        if ply != previous_ply + 1:
            raise ValueError(f"non-consecutive ply at record {i}")
        if previous_side >= 0:
            if side == previous_side:
                raise ValueError(f"side-to-move did not alternate at record {i}")
            expected_outcome = {0: 2, 1: 1, 2: 0}[previous_outcome]
            if outcome != expected_outcome:
                raise ValueError(f"WDL perspective mismatch at record {i}")
        previous_ply, previous_side, previous_outcome = ply, side, outcome
    if previous_gid != games - 1:
        raise ValueError(f"header says {games} games but ended at gid {previous_gid}")
    return {
        "version": version, "games": games, "records": count,
        "nodes": nodes, "threads": threads, "seed": seed,
        "record_bytes": RECORD_BYTES, "file_bytes": expected_bytes,
        "outcome_loss_draw_win": outcomes.tolist(),
        "score_min": min_score, "score_max": max_score,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--chunk-size", type=int, default=4096)
    args = parser.parse_args()
    print(validate(args.dataset, args.chunk_size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
