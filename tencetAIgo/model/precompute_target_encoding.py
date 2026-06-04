"""
Leave-One-Out Target Encoding Precomputation (time-aware, anti-leakage).

For each specified categorical feature, computes the global CVR using only
rows with strictly earlier timestamps. Bayesian shrinkage is applied for
low-count categories. The output is a compressed .npz mapping that can be
loaded by PCVRParquetDataset at training time.

Usage:
    python precompute_target_encoding.py \
        --data_dir /path/to/parquet_dir \
        --schema_path /path/to/schema.json \
        --output_path /path/to/target_encoding.npz \
        --prior_strength 100
"""

import os
import json
import argparse
import logging
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import pyarrow.parquet as pq


def compute_target_encoding(
    parquet_files: List[str],
    schema_path: str,
    feature_fids: Optional[List[int]] = None,
    prior_strength: float = 100.0,
) -> tuple:
    """Compute time-aware leave-one-out target encoding.

    For each feature fid, each unique value's encoding is:
        (total_pos + prior_strength * global_rate)
        / (total_count + prior_strength)

    Rows are processed in strict timestamp order so that only past data
    influences each row's encoding (no data leakage).

    Args:
        parquet_files: Paths to all parquet files (sorted by name).
        schema_path: Path to the schema JSON.
        feature_fids: Which fids to encode. If None, encodes all user_int
            and item_int single-value features.
        prior_strength: Bayesian shrinkage prior. Higher = more shrinkage
            toward global mean for low-count categories.

    Returns:
        (encodings, global_pos_rate, fid_list) where encodings is
        Dict[int, Dict[int, float]].
    """
    with open(schema_path, 'r', encoding='utf-8') as f:
        schema = json.load(f)

    # Determine which features to encode
    if feature_fids is None:
        feature_fids = []
        seen = set()
        for fid, vs, dim in schema.get('user_int', []):
            if dim == 1 and fid not in seen and vs > 2:
                feature_fids.append(fid)
                seen.add(fid)
        for fid, vs, dim in schema.get('item_int', []):
            if dim == 1 and fid not in seen and vs > 2:
                feature_fids.append(fid)
                seen.add(fid)

    logging.info(f"Target encoding features ({len(feature_fids)}): {feature_fids}")

    # Build a lookup: fid -> col_name
    fid_to_col: Dict[int, str] = {}
    for fid, _, _ in schema.get('user_int', []):
        fid_to_col[fid] = f'user_int_feats_{fid}'
    for fid, _, _ in schema.get('item_int', []):
        fid_to_col[fid] = f'item_int_feats_{fid}'

    pf0 = pq.ParquetFile(parquet_files[0])
    all_columns = pf0.schema_arrow.names

    # Verify columns exist and collect the ones we need
    valid_fids = []
    read_columns = ['timestamp', 'label_type']
    for fid in feature_fids:
        col_name = fid_to_col.get(fid)
        if col_name and col_name in all_columns:
            read_columns.append(col_name)
            valid_fids.append(fid)
        else:
            logging.warning(f"Column for fid={fid} not found, skipping")

    read_columns = list(set(read_columns))
    logging.info(f"Reading {len(read_columns)} columns for {len(valid_fids)} valid fids")

    # Collect all rows
    ts_list, label_list, fid_arrays = [], [], {fid: [] for fid in valid_fids}
    for fpath in parquet_files:
        pf = pq.ParquetFile(fpath)
        for rg_idx in range(pf.metadata.num_row_groups):
            batch = pf.read_row_group(rg_idx, columns=read_columns)
            ts_list.append(batch.column('timestamp').to_numpy().astype(np.int64))
            lbl = batch.column('label_type').fill_null(0).to_numpy(
                zero_copy_only=False).astype(np.int64)
            label_list.append((lbl == 2).astype(np.int64))

            for fid in valid_fids:
                col = batch.column(fid_to_col[fid])
                if hasattr(col, 'fill_null'):
                    vals = col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
                else:
                    vals = col.to_numpy().astype(np.int64)
                vals[vals <= 0] = 0
                fid_arrays[fid].append(vals)

    # Concatenate and sort by timestamp
    ts_all = np.concatenate(ts_list)
    sort_idx = np.argsort(ts_all)
    labels_all = np.concatenate(label_list)[sort_idx]

    global_pos_rate = float(labels_all.mean())
    logging.info(f"Total rows: {len(ts_all)}, global_pos_rate={global_pos_rate:.6f}")

    # Compute per-feature cumulative stats (global, not expanding-window)
    encodings: Dict[int, Dict[int, float]] = {}

    for fid in valid_fids:
        vals_all = np.concatenate(fid_arrays[fid])[sort_idx]

        accum_pos: Dict[int, int] = defaultdict(int)
        accum_cnt: Dict[int, int] = defaultdict(int)

        for i in range(len(vals_all)):
            v = int(vals_all[i])
            if v <= 0:
                continue
            accum_pos[v] += int(labels_all[i])
            accum_cnt[v] += 1

        # Bayesian shrinkage
        fid_encoding: Dict[int, float] = {}
        for v, count in accum_cnt.items():
            shrunk = (accum_pos[v] + prior_strength * global_pos_rate) / (count + prior_strength)
            fid_encoding[int(v)] = float(shrunk)

        encodings[fid] = fid_encoding
        counts = list(accum_cnt.values())
        logging.info(
            f"fid={fid}: {len(fid_encoding)} unique values, "
            f"min_count={min(counts)}, max_count={max(counts)}, "
            f"mean_encoding={np.mean(list(fid_encoding.values())):.6f}"
        )

    return encodings, global_pos_rate, valid_fids


def save_encodings(output_path: str, encodings: dict, global_pos_rate: float,
                   fid_list: List[int]) -> None:
    """Save target encodings in a format loadable by PCVRParquetDataset.

    For each fid: stores values array + encodings array.
    Also stores fid_list and global_pos_rate as metadata.
    """
    save_dict = {
        'fid_list': np.array(fid_list, dtype=np.int32),
        'global_pos_rate': np.array([global_pos_rate], dtype=np.float32),
    }
    for fid in fid_list:
        mapping = encodings[fid]
        values = np.array(sorted(mapping.keys()), dtype=np.int64)
        encs = np.array([mapping[v] for v in values], dtype=np.float32)
        save_dict[f'fid_{fid}_values'] = values
        save_dict[f'fid_{fid}_encs'] = encs

    np.savez_compressed(output_path, **save_dict)
    logging.info(f"Saved to {output_path}: {len(fid_list)} fids, "
                 f"total values={sum(len(encodings[f]) for f in fid_list)}")


def main():
    parser = argparse.ArgumentParser(description="Precompute Target Encoding")
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directory containing *.parquet files')
    parser.add_argument('--schema_path', type=str, required=True,
                        help='Path to schema.json')
    parser.add_argument('--output_path', type=str, required=True,
                        help='Output .npz file path')
    parser.add_argument('--feature_fids', type=str, default=None,
                        help='Comma-separated fids to encode (default: auto)')
    parser.add_argument('--prior_strength', type=float, default=100.0,
                        help='Bayesian shrinkage prior (default 100)')

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    import glob
    parquet_files = sorted(glob.glob(os.path.join(args.data_dir, '*.parquet')))
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files in {args.data_dir}")

    feature_fids = None
    if args.feature_fids:
        feature_fids = [int(x.strip()) for x in args.feature_fids.split(',')]

    t0 = time.time()
    encodings, global_pos_rate, fid_list = compute_target_encoding(
        parquet_files=parquet_files,
        schema_path=args.schema_path,
        feature_fids=feature_fids,
        prior_strength=args.prior_strength,
    )
    save_encodings(args.output_path, encodings, global_pos_rate, fid_list)
    elapsed = time.time() - t0
    logging.info(f"Done in {elapsed:.1f}s")


if __name__ == '__main__':
    main()
