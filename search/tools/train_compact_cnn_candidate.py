#!/usr/bin/env python3
"""Use the existing CNN training algorithm with lossless compact input storage."""
import compact_cnn_dataset as compact
import train_cnn_v2_candidate as training

if __name__ == "__main__":
    training.open_dataset = compact.open_dataset
    training.load_batch = compact.load_batch
    raise SystemExit(training.main())
