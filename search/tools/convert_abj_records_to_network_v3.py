#!/usr/bin/env python3
"""Convert ABJ records to observer-only CNN samples with score and move labels."""
import argparse
from collections import Counter
import os
from pathlib import Path
import struct

from convert_abj_records_to_network_v2 import (
    ABJ_RECORD,
    BOARD_CHANNELS,
    GLOBAL_DIM,
    HEADER_V2,
    INPUT_FLOATS,
    META,
    build_input,
    game_groups,
    validate_game,
)


AUX = struct.Struct("<hBB")  # side-to-move score, view-space from, view-space to
FLOATS = struct.Struct(f"<{INPUT_FLOATS}f")
RECORD_BYTES = META.size + AUX.size + FLOATS.size


def view_square(square: int, side: int) -> int:
    row, col = divmod(square, 9)
    view_row = 9 - row if side == 0 else row
    return view_row * 9 + col


def view_action(record) -> tuple[int, int]:
    source = record.move & 0x7F
    target = (record.move >> 7) & 0x7F
    if not (0 <= source < 90 and 0 <= target < 90 and source != target):
        raise ValueError(f"invalid ABJ move {record.move} at ply {record.ply}")
    return view_square(source, record.stm), view_square(target, record.stm)


def write_group(out, group, gid: int, seed: int) -> Counter[str]:
    winner, _ = validate_game(group)
    results: Counter[str] = Counter()
    if winner is None:
        results["draw"] += 1
    elif winner == 0:
        results["red"] += 1
    else:
        results["black"] += 1

    no_progress = 0
    for record in group:
        board, global_features, outcome = build_input(record, no_progress)
        source, target = view_action(record)
        out.write(META.pack(seed, gid, record.ply, record.stm, outcome))
        out.write(AUX.pack(record.score, source, target))
        out.write(FLOATS.pack(*(board + global_features)))
        no_progress = 0 if record.flags & (2 | 4) else no_progress + 1
    return results


def convert_file(records_path: Path, output_path: Path, *, seed: int,
                 nodes: int, threads: int, max_ply: int,
                 expected_games: int | None = None) -> dict[str, int]:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    if not output_path.parent.exists():
        raise FileNotFoundError(f"output directory does not exist: {output_path.parent}")
    size = records_path.stat().st_size
    if size % ABJ_RECORD.size:
        raise ValueError(f"ABJ file size is not aligned to {ABJ_RECORD.size} bytes")
    raw_count = size // ABJ_RECORD.size
    temporary = output_path.with_name(output_path.name + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"refusing to overwrite {temporary}")

    stats: Counter[str] = Counter()
    record_count = 0
    game_count = 0
    try:
        with records_path.open("rb") as source, temporary.open("w+b") as out:
            out.write(HEADER_V2.pack(
                b"JQ2D", 3, BOARD_CHANNELS, 10, 9, GLOBAL_DIM, RECORD_BYTES,
                0, nodes, threads, max_ply, seed, 0,
            ))
            for group in game_groups(source, raw_count):
                stats.update(write_group(out, group, game_count, seed))
                record_count += len(group)
                game_count += 1
            if expected_games is not None and game_count != expected_games:
                raise ValueError(
                    f"expected {expected_games} games, decoded {game_count}"
                )
            if game_count == 0:
                raise ValueError("ABJ dataset contains no games")
            out.seek(0)
            out.write(HEADER_V2.pack(
                b"JQ2D", 3, BOARD_CHANNELS, 10, 9, GLOBAL_DIM, RECORD_BYTES,
                game_count, nodes, threads, max_ply, seed, record_count,
            ))
        os.rename(temporary, output_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    return {
        "games": game_count,
        "records": record_count,
        "red_wins": stats["red"],
        "black_wins": stats["black"],
        "draws": stats["draw"],
        "record_bytes": RECORD_BYTES,
        "file_bytes": output_path.stat().st_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--max-ply", type=int, default=400)
    parser.add_argument("--expected-games", type=int)
    args = parser.parse_args()
    summary = convert_file(
        args.records, args.output, seed=args.seed, nodes=args.nodes,
        threads=args.threads, max_ply=args.max_ply,
        expected_games=args.expected_games,
    )
    print(
        f"JQ2D v3 games={summary['games']} records={summary['records']} "
        f"red={summary['red_wins']} black={summary['black_wins']} "
        f"draw={summary['draws']} record_bytes={summary['record_bytes']} "
        f"file_bytes={summary['file_bytes']} output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
