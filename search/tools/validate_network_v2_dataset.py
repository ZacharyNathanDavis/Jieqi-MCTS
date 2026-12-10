#!/usr/bin/env python3
"""Validate JQ2D observer-only value training shards."""
import argparse
import math
import struct
from collections import Counter
from pathlib import Path

HEADER_V1 = struct.Struct("<4s11IfQ")
HEADER_V2 = struct.Struct("<4s10IQQ")
RECORD_META = struct.Struct("<QI HBB")
BOARD_FLOATS = 18 * 10 * 9
GLOBAL_FLOATS = 20
RECORD_BYTES_V1 = RECORD_META.size + 4 * (BOARD_FLOATS + GLOBAL_FLOATS)
RECORD_BYTES_V2 = RECORD_BYTES_V1
MATERIAL_VALUES = (9.0, 4.0, 4.5, 2.0, 2.0, 0.0, 1.0)
INVENTORY_TYPES = (0, 1, 2, 3, 4, 6)
INVENTORY_DENOMS = (2.0, 2.0, 2.0, 2.0, 2.0, 5.0)
MATERIAL_CAP = 48.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path)
    args = ap.parse_args()
    size = args.dataset.stat().st_size
    with args.dataset.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8 or prefix[:4] != b"JQ2D":
            raise SystemExit("truncated or unsupported JQ2D header")
        version = struct.unpack_from("<I", prefix, 4)[0]
        if version == 1:
            raw = prefix + f.read(HEADER_V1.size - len(prefix))
            if len(raw) != HEADER_V1.size:
                raise SystemExit("truncated JQ2D v1 header")
            values = HEADER_V1.unpack(raw)
            (magic, version, channels, height, width, global_dim, policy,
             graph, worlds, sims, batch_rounds, flags, lam, records) = values
            if (channels != 18 or height != 10 or width != 9 or
                    global_dim != 20 or policy > 2 or graph not in (0, 1)):
                raise SystemExit(f"unsupported v1 header: {values}")
            header_size = HEADER_V1.size
            record_bytes = RECORD_BYTES_V1
            games = None
            producer = f"graph:{graph},worlds:{worlds},sims:{sims},batch:{batch_rounds},lambda:{lam:g}"
        elif version == 2:
            raw = prefix + f.read(HEADER_V2.size - len(prefix))
            if len(raw) != HEADER_V2.size:
                raise SystemExit("truncated JQ2D v2 header")
            values = HEADER_V2.unpack(raw)
            (magic, version, channels, height, width, global_dim, record_bytes,
             games, nodes, threads, max_ply, seed, records) = values
            if (channels != 18 or height != 10 or width != 9 or global_dim != 20
                    or record_bytes != RECORD_BYTES_V2 or games <= 0 or nodes <= 0
                    or threads <= 0 or max_ply <= 0):
                raise SystemExit(f"unsupported v2 header: {values}")
            header_size = HEADER_V2.size
            producer = f"ABJ,nodes:{nodes},threads:{threads},max_ply:{max_ply},seed:{seed}"
        else:
            raise SystemExit(f"unsupported JQ2D version {version}")
        expected = header_size + records * record_bytes
        if size != expected:
            raise SystemExit(f"file size mismatch: expected {expected}, got {size}")
        outcomes = Counter()
        game_ids = set()
        previous_gid = None
        previous_ply = -1
        previous_side = None
        previous_outcome = None
        for i in range(records):
            meta = f.read(RECORD_META.size)
            if len(meta) != RECORD_META.size:
                raise SystemExit(f"truncated metadata at record {i}")
            seed, gid, ply, side, outcome = RECORD_META.unpack(meta)
            payload = f.read(4 * (BOARD_FLOATS + GLOBAL_FLOATS))
            if len(payload) != 4 * (BOARD_FLOATS + GLOBAL_FLOATS):
                raise SystemExit(f"truncated tensors at record {i}")
            vals = struct.unpack("<" + "f" * (BOARD_FLOATS + GLOBAL_FLOATS), payload)
            if side > 1 or outcome > 2:
                raise SystemExit(f"bad side/outcome at record {i}")
            if version == 2:
                if seed != values[-2] or (games is not None and gid >= games):
                    raise SystemExit(f"bad seed or game id at record {i}")
                if gid != previous_gid:
                    if previous_gid is not None and gid <= previous_gid:
                        raise SystemExit(f"non-contiguous game id at record {i}")
                    if ply != 0:
                        raise SystemExit(f"game {gid} does not start at ply 0")
                    previous_gid = gid
                    previous_ply = -1
                    previous_side = None
                    previous_outcome = None
                if ply != previous_ply + 1:
                    raise SystemExit(f"non-consecutive ply at record {i}")
                if previous_side is not None:
                    if side == previous_side:
                        raise SystemExit(f"side-to-move did not alternate at record {i}")
                    expected_outcome = {0: 2, 1: 1, 2: 0}[previous_outcome]
                    if outcome != expected_outcome:
                        raise SystemExit(f"WDL perspective mismatch at record {i}")
                previous_ply = ply
                previous_side = side
                previous_outcome = outcome
                game_ids.add(gid)
            board = vals[:BOARD_FLOATS]
            global_features = vals[BOARD_FLOATS:]
            if not all(math.isfinite(x) for x in vals):
                raise SystemExit(f"non-finite tensor value at record {i}")
            for sq in range(90):
                occupied = sum(board[ch * 90 + sq] for ch in range(16))
                if occupied not in (0.0, 1.0):
                    raise SystemExit(f"overlapping piece planes at record {i}, square {sq}")
            if version == 2:
                material = [0.0, 0.0]
                dark = [0.0, 0.0]
                for owner in range(2):
                    for piece_type, value in enumerate(MATERIAL_VALUES):
                        if piece_type != 5:
                            material[owner] += value * sum(
                                board[(owner * 7 + piece_type) * 90:
                                      (owner * 7 + piece_type + 1) * 90]
                            )
                    dark[owner] = sum(board[(14 + owner) * 90:(15 + owner) * 90])
                    if abs(global_features[14 + owner] - dark[owner] / 15.0) > 1e-6:
                        raise SystemExit(f"dark-count summary mismatch at record {i}")
                    if abs(global_features[16 + owner] - material[owner] / MATERIAL_CAP) > 1e-6:
                        raise SystemExit(f"revealed-material summary mismatch at record {i}")
                    residual_total = 0.0
                    residual_value = 0.0
                    for slot, piece_type in enumerate(INVENTORY_TYPES):
                        count = global_features[owner * 6 + slot] * INVENTORY_DENOMS[slot]
                        residual_total += count
                        residual_value += count * MATERIAL_VALUES[piece_type]
                    expected_dark = dark[owner] * residual_value / residual_total if residual_total else 0.0
                    expected_total = (material[owner] + expected_dark) / MATERIAL_CAP
                    if abs(global_features[18 + owner] - expected_total) > 1e-5:
                        raise SystemExit(f"expected-material summary mismatch at record {i}")
                if abs(global_features[13] - min(ply, 400) / 400.0) > 1e-6:
                    raise SystemExit(f"ply feature mismatch at record {i}")
            if any(x < -1e-6 or x > 1.000001 for x in global_features):
                raise SystemExit(f"global feature out of range at record {i}")
            for row in range(10):
                expected_y = -1.0 + 2.0 * row / 9.0
                for col in range(9):
                    sq = row * 9 + col
                    expected_x = -1.0 + 2.0 * col / 8.0
                    if abs(board[16 * 90 + sq] - expected_y) > 1e-6:
                        raise SystemExit(f"bad rank coordinate at record {i}")
                    if abs(board[17 * 90 + sq] - expected_x) > 1e-6:
                        raise SystemExit(f"bad file coordinate at record {i}")
            outcomes[outcome] += 1
            game_ids.add(gid)
        if f.read(1):
            raise SystemExit("unexpected trailing bytes")
        if version == 2 and len(game_ids) != games:
            raise SystemExit(f"game count mismatch: expected {games}, got {len(game_ids)}")
    print(f"PASS JQ2D v{version}: records={records} games={len(game_ids)} "
          f"W/D/L={outcomes[2]}/{outcomes[1]}/{outcomes[0]} producer={producer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
