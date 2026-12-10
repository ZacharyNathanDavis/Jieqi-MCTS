#!/usr/bin/env python3
"""Compare compact reconstruction to every field of a validated v3 sample file."""
import argparse
import json
from pathlib import Path
import numpy as np
from compact_cnn_dataset import DTYPE, HEADER, META_FIELDS, compact, features, training


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with args.source.open("rb") as f:
        header = list(HEADER.unpack(f.read(HEADER.size)))
    rows = np.memmap(args.source, mode="r", dtype=training.DTYPE,
                     offset=HEADER.size, shape=(header[-1],))
    header[0], header[1], header[6] = b"JQCP", 1, DTYPE.itemsize
    with args.output.open("wb") as f:
        f.write(HEADER.pack(*header))
        for start in range(0, len(rows), 4096):
            original = rows[start:start + 4096]
            packed = compact(original)
            if not np.array_equal(features(packed), original["features"]):
                raise AssertionError("feature round-trip is not bit-exact")
            for name in META_FIELDS:
                if not np.array_equal(original[name], packed[name]):
                    raise AssertionError(f"metadata changed: {name}")
            packed.tofile(f)
    print(json.dumps({"roundtrip": "bit_exact", "records": len(rows),
                      "source_bytes": args.source.stat().st_size,
                      "compact_bytes": args.output.stat().st_size}), flush=True)


if __name__ == "__main__":
    main()
