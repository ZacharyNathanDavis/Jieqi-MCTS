"""Lossless storage for the 16 binary planes and deterministic coordinates."""
from pathlib import Path
import numpy as np
import torch
import train_cnn_v2_candidate as training

HEADER = training.HEADER
DTYPE = np.dtype(training.DTYPE.descr[:-1] + [
    ("pieces", "u1", (180,)), ("globals", "<f4", (20,)),
], align=False)
META_FIELDS = training.DTYPE.names[:-1]
COORDS = np.zeros((2, 10, 9), dtype=np.float32)
COORDS[0] = np.linspace(-1, 1, 10, dtype=np.float32)[:, None]
COORDS[1] = np.linspace(-1, 1, 9, dtype=np.float32)[None, :]


def compact(rows):
    features = rows["features"]
    pieces = features[:, :1440]
    if not np.all((pieces == 0) | (pieces == 1)):
        raise ValueError("piece planes must be binary")
    coords = features[:, 1440:1620].reshape(-1, 2, 10, 9)
    if not np.allclose(coords, COORDS, atol=1e-7, rtol=0):
        raise ValueError("coordinate planes are not canonical")
    out = np.empty(len(rows), dtype=DTYPE)
    for name in META_FIELDS:
        out[name] = rows[name]
    out["pieces"] = np.packbits(pieces.astype(np.uint8), axis=1, bitorder="little")
    out["globals"] = features[:, 1620:]
    return out


def features(block):
    out = np.empty((len(block), 1640), dtype=np.float32)
    out[:, :1440] = np.unpackbits(block["pieces"], axis=1, bitorder="little")
    out[:, 1440:1620] = COORDS.reshape(1, -1)
    out[:, 1620:] = block["globals"]
    return out


def open_dataset(path: Path):
    with path.open("rb") as stream:
        values = HEADER.unpack(stream.read(HEADER.size))
    magic, version, channels, height, width, global_dim, rb, games, nodes, threads, maxply, seed, count = values
    if (magic, version, channels, height, width, global_dim, rb) != (b"JQCP", 1, 18, 10, 9, 20, DTYPE.itemsize):
        raise ValueError(f"invalid compact dataset header: {values}")
    if games < 2 or count < 2 or path.stat().st_size != HEADER.size + count * rb:
        raise ValueError("compact dataset size mismatch")
    rows = np.memmap(path, mode="r", dtype=DTYPE, offset=HEADER.size, shape=(count,))
    train_ids = np.flatnonzero(rows["gid"] % 10 != 0)
    val_ids = np.flatnonzero(rows["gid"] % 10 == 0)
    return rows, train_ids, val_ids, {
        "games": games, "records": count, "nodes": nodes, "threads": threads,
        "seed": seed, "train_records": len(train_ids), "validation_records": len(val_ids),
        "split": "gid % 10 == 0 held out; complete games; legacy gid preserved",
        "storage": "lossless packed planes; float32 globals; deterministic coordinates",
    }


def load_batch(rows, indices, device):
    block = rows[indices]
    f = features(block)
    board = torch.from_numpy(f[:, :1620].reshape(-1, 18, 10, 9)).to(device)
    globals_ = torch.from_numpy(f[:, 1620:]).to(device)
    scores = torch.from_numpy(block["score"].astype(np.float32)).to(device)
    outcomes = torch.from_numpy(block["outcome"].astype(np.int64)).to(device)
    action = block["source"].astype(np.int64) * 90 + block["target"].astype(np.int64)
    return board, globals_, scores, outcomes, torch.from_numpy(action).to(device)
