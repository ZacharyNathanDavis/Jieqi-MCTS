"""Compare selected root moves with ABJ from one observer-history position."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time

from graph_runtime import UciProcess
from abj_teacher_runtime import teacher_paths, network_load_confirmed


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POSITIONS = ROOT / "search/experiments/abj_review_win_game017_20261114/history_2m/positions.json"
DEFAULT_ENGINE, DEFAULT_WEIGHTS = teacher_paths()
DEFAULT_MOVES = ("e1e0", "f0i0")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pool_counts(text):
    return dict(re.findall(r"([RACPNBracpnb])(\d+)", text))


def fen_signature(fen):
    parts = fen.split()
    if len(parts) != 5:
        raise ValueError(f"invalid ABJ FEN: {fen}")
    return parts[0], parts[1], pool_counts(parts[2])


def parse_search(lines):
    best_line = next((line for line in reversed(lines)
                      if line.startswith("bestmove ")), None)
    if best_line is None:
        raise RuntimeError("ABJ omitted bestmove")
    info = None
    for line in lines:
        match = re.search(r"^info depth (\d+).*? score (cp|mate) (-?\d+)", line)
        if not match:
            continue

        def number(name):
            value = re.search(r"\b" + name + r" (\d+)", line)
            return int(value[1]) if value else None

        info = {
            "depth": int(match[1]),
            "score_type": match[2],
            "score": int(match[3]),
            "bound": "lower" if "lowerbound" in line else
                     "upper" if "upperbound" in line else "exact",
            "nodes": number("nodes"),
            "time_ms": number("time"),
            "pv": line.split(" pv ", 1)[1].split() if " pv " in line else [],
        }
    return {"bestmove": best_line.split()[1], "info": info}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--positions", type=Path, default=DEFAULT_POSITIONS)
    parser.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--ply", type=int, default=69)
    parser.add_argument("--moves", default=",".join(DEFAULT_MOVES))
    parser.add_argument("--nodes", type=int, default=2097152)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    positions = json.loads(args.positions.resolve().read_text(encoding="utf-8"))
    pos = next((row for row in positions if row["ply"] == args.ply), None)
    if pos is None:
        raise ValueError(f"position ply {args.ply} not found")
    moves = [move.strip() for move in args.moves.split(",") if move.strip()]
    if not moves or len(set(moves)) != len(moves):
        raise ValueError("candidate moves must be nonempty and unique")
    for move in moves:
        if not re.fullmatch(r"[a-i][0-9][a-i][0-9]", move):
            raise ValueError(f"invalid candidate move: {move}")

    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = {
        "schema": "abj_root_candidate_comparison_v1",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "position": {"ply": args.ply, "side": pos["side"], "fen": pos["fen"],
                     "history_command": pos["history_command"]},
        "moves": moves,
        "nodes": args.nodes,
        "engine": str(args.engine.resolve()),
        "weights": str(args.weights.resolve()),
        "hashes": {"engine_sha256": sha256(args.engine.resolve()),
                   "weights_sha256": sha256(args.weights.resolve()),
                   "positions_sha256": sha256(args.positions.resolve())},
        "observer_only_input": True,
        "hidden_unrevealed_identities_supplied": False,
        "results": [],
    }
    for move in moves:
        process = UciProcess(args.engine.resolve(), cwd=args.engine.resolve().parent,
                             name=f"abj-root-{move}")
        started = time.monotonic()
        log = []
        try:
            options = process.command("uci", "uciok", timeout=60)
            for name, value in (("Threads", "1"), ("Hash", "32"),
                                ("EvalFile", str(args.weights.resolve())),
                                ("ChaseRule", "skyrule")):
                if not any(line.startswith(f"option name {name} ") for line in options):
                    raise RuntimeError(f"ABJ option missing: {name}")
                process.send(f"setoption name {name} value {value}")
            ready = process.command("isready", "readyok", timeout=90)
            if not network_load_confirmed(ready):
                raise RuntimeError(f"ABJ network load not confirmed: {ready}")
            process.send("ucinewgame")
            process.send(pos["history_command"])
            process.command("isready", "readyok", timeout=60)
            process.send("d")
            board = process.command("isready", "readyok", timeout=30)
            parsed_fen = next((line[4:] for line in board if line.startswith("fen ")), None)
            if parsed_fen is None or fen_signature(parsed_fen) != fen_signature(pos["fen"]):
                raise RuntimeError(f"ABJ observer position mismatch: {parsed_fen}")
            command = f"go nodes {args.nodes} searchmoves {move}"
            lines = process.command(command, "bestmove ", timeout=120)
            search = parse_search(lines)
            if search["info"] is None or search["bestmove"] != move:
                raise RuntimeError(f"ABJ did not honor forced move {move}: {search}")
            row = {"move": move, "abj_parsed_fen": parsed_fen, **search,
                   "seconds": time.monotonic() - started}
            result["results"].append(row)
            log.extend(["> " + pos["history_command"], *board,
                        "> " + command, *lines])
            (output / f"{move}.log").write_text("\n".join(log) + "\n", encoding="utf-8")
            (output / f"{move}.json").write_text(
                json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(row, ensure_ascii=False), flush=True)
        finally:
            process.close()
    result["complete"] = True
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (output / "report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"complete": True, "out": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
