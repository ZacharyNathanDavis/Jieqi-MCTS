#!/usr/bin/env python3
"""Convert observer-only ABJ TrainRecords into the CNN v2 WDL dataset."""
import argparse
from collections import Counter
from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
from typing import BinaryIO, Iterator


ABJ_RECORD = struct.Struct("<90BB12bhbBHHB")
META = struct.Struct("<QI HBB")
HEADER_V2 = struct.Struct("<4s10IQQ")
BOARD_CHANNELS = 18
GLOBAL_DIM = 20
BOARD_SIZE = BOARD_CHANNELS * 90
INPUT_FLOATS = BOARD_SIZE + GLOBAL_DIM
RECORD_BYTES = META.size + INPUT_FLOATS * 4
MAX_PLY = 400
NO_PROGRESS_LIMIT = 120
DARK_COUNT = 15
MATERIAL_CAP = 48.0
URN_INITIAL = (2, 2, 2, 2, 2, 5)  # ABJ R,N,B,A,C,P
URN_TO_NET = (0, 1, 3, 4, 2, 6)  # CNN R,N,C,B,A,K,P
NET_INVENTORY_TYPES = (0, 1, 2, 3, 4, 6)
ABJ_TYPE_TO_NET = {1: 5, 2: 0, 3: 1, 4: 3, 5: 4, 6: 2, 7: 6}
MATERIAL_VALUE = {0: 9.0, 1: 4.0, 2: 4.5, 3: 2.0, 4: 2.0, 6: 1.0}


@dataclass(frozen=True)
class AbjRecord:
    board: tuple[int, ...]
    stm: int
    urn: tuple[int, ...]
    score: int
    result: int
    flags: int
    ply: int
    move: int
    no_capture: int


def decode_record(raw: bytes) -> AbjRecord:
    if len(raw) != ABJ_RECORD.size:
        raise ValueError(f"ABJ record must be {ABJ_RECORD.size} bytes")
    fields = ABJ_RECORD.unpack(raw)
    record = AbjRecord(
        board=tuple(fields[:90]),
        stm=fields[90],
        urn=tuple(fields[91:103]),
        score=fields[103],
        result=fields[104],
        flags=fields[105],
        ply=fields[106],
        move=fields[107],
        no_capture=fields[108],
    )
    validate_record(record)
    return record


def validate_record(record: AbjRecord) -> None:
    if record.stm not in (0, 1) or record.result not in (-1, 0, 1):
        raise ValueError("invalid ABJ side-to-move or result")
    if len(record.board) != 90 or len(record.urn) != 12:
        raise ValueError("invalid ABJ board or inventory size")
    for code in record.board:
        if code == 0:
            continue
        if (code >> 4) not in (0, 1) or (code & 15) not in range(1, 9):
            raise ValueError(f"invalid ABJ piece code {code}")
    for owner in range(2):
        for slot, initial in enumerate(URN_INITIAL):
            count = record.urn[owner * 6 + slot]
            if count < 0 or count > initial:
                raise ValueError("ABJ inventory count outside its initial pool")
    source = record.move & 0x7F
    target = (record.move >> 7) & 0x7F
    if source >= 90 or target >= 90 or source == target:
        raise ValueError("invalid ABJ recorded move")
    if bool(record.flags & 2) != (record.board[target] != 0):
        raise ValueError("ABJ capture flag disagrees with its observer board")
    if bool(record.flags & 4) != ((record.board[source] & 15) == 8):
        raise ValueError("ABJ reveal flag disagrees with its observer board")


def build_input(record: AbjRecord, no_progress: int) -> tuple[list[float], list[float], int]:
    board = [0.0] * BOARD_SIZE
    dark_count = [0, 0]
    revealed_material = [0.0, 0.0]
    residual = [[0] * 7 for _ in range(2)]
    for absolute_owner in range(2):
        relative_owner = 0 if absolute_owner == record.stm else 1
        for slot, net_type in enumerate(URN_TO_NET):
            count = record.urn[absolute_owner * 6 + slot]
            residual[relative_owner][net_type] = count

    for source_square, code in enumerate(record.board):
        if code == 0:
            continue
        absolute_owner = code >> 4
        relative_owner = 0 if absolute_owner == record.stm else 1
        source_row, col = divmod(source_square, 9)
        view_row = 9 - source_row if record.stm == 0 else source_row
        view_square = view_row * 9 + col
        piece_type = code & 15
        if piece_type == 8:
            board[(14 + relative_owner) * 90 + view_square] = 1.0
            dark_count[relative_owner] += 1
        else:
            net_type = ABJ_TYPE_TO_NET[piece_type]
            board[(relative_owner * 7 + net_type) * 90 + view_square] = 1.0
            if net_type != 5:
                revealed_material[relative_owner] += MATERIAL_VALUE[net_type]

    for row in range(10):
        y = -1.0 + 2.0 * row / 9.0
        for col in range(9):
            square = row * 9 + col
            board[16 * 90 + square] = y
            board[17 * 90 + square] = -1.0 + 2.0 * col / 8.0

    global_features = [0.0] * GLOBAL_DIM
    for owner in range(2):
        for slot, net_type in enumerate(NET_INVENTORY_TYPES):
            denominator = 5.0 if net_type == 6 else 2.0
            global_features[owner * 6 + slot] = residual[owner][net_type] / denominator

    global_features[12] = min(no_progress, NO_PROGRESS_LIMIT) / NO_PROGRESS_LIMIT
    global_features[13] = min(record.ply, MAX_PLY) / MAX_PLY
    for owner in range(2):
        residual_total = sum(residual[owner])
        residual_material = sum(
            residual[owner][piece_type] * MATERIAL_VALUE.get(piece_type, 0.0)
            for piece_type in range(7)
        )
        if dark_count[owner] > 0 and residual_total == 0:
            raise ValueError("dark pieces exist without residual inventory")
        expected_dark_material = (
            dark_count[owner] * residual_material / residual_total
            if residual_total else 0.0
        )
        global_features[14 + owner] = dark_count[owner] / DARK_COUNT
        global_features[16 + owner] = revealed_material[owner] / MATERIAL_CAP
        global_features[18 + owner] = (
            revealed_material[owner] + expected_dark_material
        ) / MATERIAL_CAP

    if any(not math.isfinite(value) or value < 0.0 or value > 1.000001
           for value in global_features):
        raise ValueError("generated global feature outside [0,1]")
    outcome = 1 if record.result == 0 else (2 if record.result > 0 else 0)
    return board, global_features, outcome


def game_groups(source: BinaryIO, count: int) -> Iterator[list[AbjRecord]]:
    current: list[AbjRecord] = []
    for index in range(count):
        raw = source.read(ABJ_RECORD.size)
        if len(raw) != ABJ_RECORD.size:
            raise ValueError(f"truncated ABJ record at index {index}")
        record = decode_record(raw)
        if record.ply == 0:
            if current:
                yield current
            current = [record]
        else:
            if not current:
                raise ValueError("first ABJ record must be ply 0; use random=0")
            expected_ply = current[-1].ply + 1
            if record.ply != expected_ply:
                raise ValueError(
                    f"ABJ game record gap: expected ply {expected_ply}, got {record.ply}"
                )
            current.append(record)
    if current:
        yield current
    if source.read(1):
        raise ValueError("unexpected trailing bytes in ABJ file")


def validate_game(group: list[AbjRecord]) -> tuple[int | None, int]:
    if not group or group[0].ply != 0:
        raise ValueError("empty or incomplete ABJ game")
    no_capture = 0
    no_progress = 0
    for index, record in enumerate(group):
        if index:
            previous = group[index - 1]
            if record.stm == previous.stm:
                raise ValueError("ABJ side-to-move did not alternate")
            winner = None if previous.result == 0 else (
                previous.stm if previous.result > 0 else 1 - previous.stm
            )
            expected = 0 if winner is None else (1 if record.stm == winner else -1)
            if record.result != expected:
                raise ValueError("ABJ terminal result changes within one game")
            previous_flags = previous.flags
            no_capture = 0 if previous_flags & 2 else min(no_capture + 1, 255)
            no_progress = 0 if previous_flags & (2 | 4) else no_progress + 1
        else:
            no_capture = 0
            no_progress = 0
        if record.no_capture != no_capture:
            raise ValueError(
                f"ABJ noCapture mismatch at ply {record.ply}: "
                f"record={record.no_capture}, replay={no_capture}"
            )
    winner = None if group[0].result == 0 else (
        group[0].stm if group[0].result > 0 else 1 - group[0].stm
    )
    return winner, no_progress


def write_group(out: BinaryIO, group: list[AbjRecord], gid: int,
                run_seed: int) -> Counter[str]:
    winner, _ = validate_game(group)
    no_progress = 0
    results: Counter[str] = Counter()
    if winner is None:
        results["draw"] += 1
    elif winner == 0:
        results["red"] += 1
    else:
        results["black"] += 1
    float_pack = struct.Struct(f"<{INPUT_FLOATS}f")
    for record in group:
        board, global_features, outcome = build_input(record, no_progress)
        out.write(META.pack(run_seed, gid, record.ply, record.stm, outcome))
        out.write(float_pack.pack(*(board + global_features)))
        no_progress = 0 if record.flags & (2 | 4) else no_progress + 1
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path, help="raw 112-byte ABJ self-play records")
    parser.add_argument("output", type=Path, help="new JQ2D v2 dataset path")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--max-ply", type=int, default=400)
    parser.add_argument("--expected-games", type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    size = args.records.stat().st_size
    if size % ABJ_RECORD.size:
        raise SystemExit(f"ABJ file size is not aligned to {ABJ_RECORD.size} bytes")
    raw_count = size // ABJ_RECORD.size
    temporary = args.output.with_name(args.output.name + ".tmp")
    if temporary.exists():
        raise SystemExit(f"refusing to overwrite {temporary}")

    stats: Counter[str] = Counter()
    record_count = 0
    game_count = 0
    try:
        with args.records.open("rb") as source, temporary.open("w+b") as out:
            out.write(HEADER_V2.pack(
                b"JQ2D", 2, BOARD_CHANNELS, 10, 9, GLOBAL_DIM, RECORD_BYTES,
                0, args.nodes, args.threads, args.max_ply, args.seed, 0,
            ))
            for group in game_groups(source, raw_count):
                if game_count > 0xFFFFFFFF:
                    raise ValueError("too many games for JQ2D v2")
                stats.update(write_group(out, group, game_count, args.seed))
                record_count += len(group)
                game_count += 1
            if args.expected_games is not None and game_count != args.expected_games:
                raise ValueError(
                    f"expected {args.expected_games} games, decoded {game_count}"
                )
            if game_count == 0:
                raise ValueError("ABJ dataset contains no games")
            out.seek(0)
            out.write(HEADER_V2.pack(
                b"JQ2D", 2, BOARD_CHANNELS, 10, 9, GLOBAL_DIM, RECORD_BYTES,
                game_count, args.nodes, args.threads, args.max_ply, args.seed,
                record_count,
            ))
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite {args.output}")
        os.rename(temporary, args.output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    print(
        f"JQ2D v2 games={game_count} records={record_count} "
        f"red={stats['red']} black={stats['black']} draw={stats['draw']} "
        f"nodes={args.nodes} threads={args.threads} output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
