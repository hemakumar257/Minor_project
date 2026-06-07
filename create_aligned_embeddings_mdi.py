#!/usr/bin/env python3
"""Create strict 1:1 aligned embeddings and MDI artifacts."""

import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


EMBEDDINGS_PATH = "data/processed/embeddings.npy"
COMBINED_METADATA_PATH = "data/processed/combined_metadata.json"
MDI_NPY_PATH = "results/mdi_scores.npy"
ALIGNED_EMBEDDINGS_PATH = "data/processed/aligned_embeddings.npy"
ALIGNED_MDI_CSV_PATH = "results/aligned_mdi.csv"
ALIGNMENT_REPORT_PATH = "results/alignment_report.json"


def build_dataset_ranges(metadata: Dict) -> List[Tuple[str, int, int]]:
    order = ["vitaldb", "synthetic", "ieee", "ppg_dalia", "wesad"]
    ranges = []
    start = 0
    for ds in order:
        count = int(metadata["datasets"][ds]["windows"])
        end = start + count
        ranges.append((ds, start, end))
        start = end
    return ranges


def dataset_for_index(idx: int, ranges: List[Tuple[str, int, int]]) -> str:
    for name, start, end in ranges:
        if start <= idx < end:
            return name
    raise ValueError(f"Index {idx} outside dataset ranges")


def source_index_for_global_idx(idx: int, ranges: List[Tuple[str, int, int]]) -> int:
    for _, start, end in ranges:
        if start <= idx < end:
            return idx - start
    raise ValueError(f"Index {idx} outside dataset ranges")


def main() -> int:
    if not os.path.exists(EMBEDDINGS_PATH):
        raise FileNotFoundError(f"Missing embeddings: {EMBEDDINGS_PATH}")
    if not os.path.exists(MDI_NPY_PATH):
        raise FileNotFoundError(f"Missing MDI scores: {MDI_NPY_PATH}")
    if not os.path.exists(COMBINED_METADATA_PATH):
        raise FileNotFoundError(f"Missing metadata: {COMBINED_METADATA_PATH}")

    embeddings = np.load(EMBEDDINGS_PATH)
    mdi_scores = np.load(MDI_NPY_PATH)
    with open(COMBINED_METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    if embeddings.ndim != 2:
        raise ValueError(f"Embeddings must be 2D, got {embeddings.shape}")
    if mdi_scores.ndim != 1:
        raise ValueError(f"MDI scores must be 1D, got {mdi_scores.shape}")
    if np.isnan(embeddings).any() or np.isinf(embeddings).any():
        raise ValueError("Embeddings contain invalid values")
    if np.isnan(mdi_scores).any() or np.isinf(mdi_scores).any():
        raise ValueError("MDI scores contain invalid values")
    if embeddings.shape[0] != mdi_scores.shape[0]:
        raise ValueError(
            f"Strict alignment failed: embeddings={embeddings.shape[0]} mdi={mdi_scores.shape[0]}"
        )
    if int(metadata["total_windows"]) != embeddings.shape[0]:
        raise ValueError(
            f"Metadata total_windows={metadata['total_windows']} does not match embeddings={embeddings.shape[0]}"
        )

    ranges = build_dataset_ranges(metadata)
    global_idx = np.arange(embeddings.shape[0], dtype=np.int64)
    datasets = [dataset_for_index(int(i), ranges) for i in global_idx]
    source_idx = [source_index_for_global_idx(int(i), ranges) for i in global_idx]

    aligned_df = pd.DataFrame(
        {
            "global_idx": global_idx,
            "dataset": datasets,
            "source_window_idx": source_idx,
            "mdi": mdi_scores.astype(np.float32),
        }
    )

    mdi_min = float(np.min(mdi_scores))
    mdi_max = float(np.max(mdi_scores))
    if mdi_max > mdi_min:
        aligned_df["mdi_norm"] = ((aligned_df["mdi"] - mdi_min) / (mdi_max - mdi_min)).astype(
            np.float32
        )
    else:
        aligned_df["mdi_norm"] = 0.0

    os.makedirs(os.path.dirname(ALIGNED_EMBEDDINGS_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(ALIGNED_MDI_CSV_PATH), exist_ok=True)
    np.save(ALIGNED_EMBEDDINGS_PATH, embeddings.astype(np.float32))
    aligned_df.to_csv(ALIGNED_MDI_CSV_PATH, index=False)

    report = {
        "aligned_samples": int(len(aligned_df)),
        "embeddings_shape": list(embeddings.shape),
        "mdi_shape": list(mdi_scores.shape),
        "datasets": metadata["datasets"],
        "checks": {
            "equal_lengths": True,
            "nan_embeddings": int(np.isnan(embeddings).sum()),
            "nan_mdi": int(np.isnan(mdi_scores).sum()),
            "unique_global_idx": bool(aligned_df["global_idx"].is_unique),
        },
        "artifacts": {
            "aligned_embeddings": ALIGNED_EMBEDDINGS_PATH,
            "aligned_mdi_csv": ALIGNED_MDI_CSV_PATH,
        },
    }
    with open(ALIGNMENT_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Saved {ALIGNED_EMBEDDINGS_PATH}")
    print(f"Saved {ALIGNED_MDI_CSV_PATH}")
    print(f"Saved {ALIGNMENT_REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
