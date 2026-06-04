"""Utilities: early stopping, metrics, data loading, environment config."""
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from collections import defaultdict
import json
import warnings

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

def get_env(key, default=None):
    return os.environ.get(key, default)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def calculate_auc(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    valid = ~np.isnan(y_true) & ~np.isnan(y_pred)
    y_true, y_pred = y_true[valid], y_pred[valid]
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.5
    return roc_auc_score(y_true, y_pred)


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    def __init__(self, patience=5, mode="max", min_delta=1e-4, checkpoint_dir=None):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.checkpoint_dir = checkpoint_dir or get_env("TRAIN_CKPT_PATH", "./checkpoints")
        self.counter = 0
        self.best_score = -np.inf if mode == "max" else np.inf
        self.best_epoch = 0
        self.early_stop = False
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def __call__(self, score, model, optimizer_sparse, optimizer_dense, epoch):
        if (self.mode == "max" and score > self.best_score + self.min_delta) or \
           (self.mode == "min" and score < self.best_score - self.min_delta):
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            self.save_checkpoint(model, optimizer_sparse, optimizer_dense, epoch, score)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop

    def save_checkpoint(self, model, opt_s, opt_d, epoch, score):
        path = os.path.join(self.checkpoint_dir, "best_model.pt")
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_sparse": opt_s.state_dict() if opt_s else None,
            "optimizer_dense": opt_d.state_dict() if opt_d else None,
            "best_score": score,
        }, path)

    def load_checkpoint(self, model, opt_s=None, opt_d=None):
        path = os.path.join(self.checkpoint_dir, "best_model.pt")
        if not os.path.exists(path):
            return 0, 0.0
        ckpt = torch.load(path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        if opt_s and ckpt.get("optimizer_sparse"):
            opt_s.load_state_dict(ckpt["optimizer_sparse"])
        if opt_d and ckpt.get("optimizer_dense"):
            opt_d.load_state_dict(ckpt["optimizer_dense"])
        return ckpt.get("epoch", 0), ckpt.get("best_score", 0.0)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class CVRTabularDataset(Dataset):
    """Flexible tabular dataset for CVR prediction.

    Expects data as a dict of numpy arrays:
      - cat_features:  [N, C]   int64   categorical feature indices
      - num_features:  [N, Nf]  float32 numerical feature values
      - seq_features:  list of [N, L_s] int64 arrays (one per sequence domain)
      - meta_features: [N, M]   float32 meta-features
      - labels_ctr:    [N, 1]   float32 click labels
      - labels_cvr:    [N, 1]   float32 conversion labels (NaN for unclicked)
    """

    def __init__(self, data_dict):
        self.cat = torch.as_tensor(
            data_dict.get("cat_features", np.zeros((1, 0), dtype=np.int64)), dtype=torch.long)
        self.num = torch.as_tensor(
            data_dict.get("num_features", np.zeros((1, 0), dtype=np.float32)), dtype=torch.float32)
        self.meta = torch.as_tensor(
            data_dict.get("meta_features", np.zeros((1, 0), dtype=np.float32)), dtype=torch.float32)

        seq_list = data_dict.get("seq_features", [])
        self.seqs = [torch.as_tensor(s, dtype=torch.long) for s in seq_list]

        self.labels_ctr = torch.as_tensor(
            data_dict.get("labels_ctr", np.zeros((1, 1))), dtype=torch.float32)
        cvr_raw = data_dict.get("labels_cvr", np.zeros((1, 1)))
        self.labels_cvr = torch.as_tensor(cvr_raw, dtype=torch.float32)
        self.click_mask = (self.labels_ctr.squeeze(-1) > 0.5)

    def __len__(self):
        return self.labels_ctr.shape[0]

    def __getitem__(self, idx):
        return {
            "cat": self.cat[idx],
            "num": self.num[idx],
            "meta": self.meta[idx],
            "seqs": [s[idx] for s in self.seqs],
            "label_ctr": self.labels_ctr[idx],
            "label_cvr": self.labels_cvr[idx],
            "clicked": self.click_mask[idx],
        }


def collate_fn(batch):
    cat = torch.stack([b["cat"] for b in batch])
    num = torch.stack([b["num"] for b in batch])
    meta = torch.stack([b["meta"] for b in batch])
    label_ctr = torch.stack([b["label_ctr"] for b in batch])
    label_cvr = torch.stack([b["label_cvr"] for b in batch])
    clicked = torch.stack([b["clicked"] for b in batch])

    num_seq = len(batch[0]["seqs"])
    seqs = []
    for d in range(num_seq):
        seqs_d = [b["seqs"][d] for b in batch]
        seqs.append(torch.nn.utils.rnn.pad_sequence(seqs_d, batch_first=True, padding_value=0))

    return {
        "cat": cat, "num": num, "meta": meta,
        "seqs": seqs,
        "label_ctr": label_ctr, "label_cvr": label_cvr,
        "clicked": clicked,
    }


# ---------------------------------------------------------------------------
# Data loading — unified entry point
# ---------------------------------------------------------------------------

def build_dataloaders(data_dir, batch_size=1024, num_workers=0, val_ratio=0.1):
    """Build train/val/test dataloaders from disk.

    Detection order:
      1) Spark / Hive partition layout  (_SUCCESS + part-*.parquet)
      2) Single .npz / .parquet per split
      3) Subdirectory per split
      4) Synthetic fallback (random noise — only for local debugging)

    Returns: (train_loader, val_loader, test_loader, feature_config)
    """
    files_present = []
    if os.path.isdir(data_dir):
        try:
            files_present = sorted(os.listdir(data_dir))[:60]
        except Exception:
            pass
    print(f"[build_dataloaders] data_dir={data_dir}")
    print(f"[build_dataloaders] contents (first 60): {files_present}")

    # ── Spark partition layout ──
    has_success = "_SUCCESS" in files_present
    part_files = sorted([
        f for f in files_present
        if f.startswith("part-") and (f.endswith(".parquet") or f.endswith(".gz.parquet"))
    ])
    is_spark = has_success and len(part_files) > 0

    if is_spark:
        print(f"[build_dataloaders] Detected Spark partition layout ({len(part_files)} parts)")
        train_ds, val_ds, feature_config = _load_spark_partitions(
            data_dir, part_files, val_ratio, batch_size,
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  collate_fn=collate_fn, num_workers=num_workers, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                collate_fn=collate_fn, num_workers=num_workers)
        test_ds = CVRTabularDataset(_synthetic_dataset(100))
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                                 collate_fn=collate_fn, num_workers=num_workers)
        return train_loader, val_loader, test_loader, feature_config

    # ── Legacy single-file / npz paths ──
    def _find_split(prefix):
        for fmt, ext in [("npz", ".npz"), ("parquet", ".parquet")]:
            path = os.path.join(data_dir, f"{prefix}{ext}")
            if os.path.exists(path):
                return fmt, path
            sub = os.path.join(data_dir, prefix, f"{prefix}{ext}")
            if os.path.exists(sub):
                return fmt, sub
        for fn in files_present:
            if prefix in fn.lower():
                if fn.endswith(".npz"):
                    return "npz", os.path.join(data_dir, fn)
                if fn.endswith(".parquet") or fn.endswith(".gz.parquet"):
                    return "parquet", os.path.join(data_dir, fn)
        return None, None

    def _load_split(prefix, fallback_n):
        fmt, path = _find_split(prefix)
        if fmt == "npz":
            print(f"[build_dataloaders] Loading {prefix} from npz: {path}")
            data = dict(np.load(path, allow_pickle=True))
            data = _unpack_npz(data)
            return CVRTabularDataset(data)
        elif fmt == "parquet":
            print(f"[build_dataloaders] Loading {prefix} from parquet: {path}")
            import pandas as pd
            df = pd.read_parquet(path)
            _, data = _parquet_to_dict(df)
            return CVRTabularDataset(data)
        else:
            print(f"[build_dataloaders] No {prefix} file — synthetic fallback ({fallback_n})")
            return CVRTabularDataset(_synthetic_dataset(fallback_n))

    train_ds = _load_split("train", 50000)
    val_ds = _load_split("val", 10000)
    test_ds = _load_split("test", 10000)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=num_workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             collate_fn=collate_fn, num_workers=num_workers)

    feature_config = _infer_feature_config_from_batch(next(iter(train_loader)))
    return train_loader, val_loader, test_loader, feature_config


# ---------------------------------------------------------------------------
# Spark partition loader
# ---------------------------------------------------------------------------

def _load_spark_partitions(data_dir, part_files, val_ratio, batch_size):
    """Load Spark/Hive partition layout, auto-detect schema, split train/val."""
    import pandas as pd

    first_path = os.path.join(data_dir, part_files[0])
    print(f"[spark] Reading schema from {first_path}")
    sample_df = pd.read_parquet(first_path)
    print(f"[spark] Columns ({len(sample_df.columns)}): {list(sample_df.columns)[:30]}...")

    # Classify columns
    col_map = _classify_columns(sample_df)

    # Read all partitions
    print(f"[spark] Reading {len(part_files)} partitions ...")
    dfs = []
    for i, fn in enumerate(part_files):
        if i % 10 == 0:
            print(f"  partition {i}/{len(part_files)}")
        dfs.append(pd.read_parquet(os.path.join(data_dir, fn)))
    df = pd.concat(dfs, ignore_index=True)
    print(f"[spark] Total rows: {len(df):,}")

    # Shuffle & split
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    n_val = max(1, int(len(df) * val_ratio))
    df_train = df.iloc[n_val:]
    df_val = df.iloc[:n_val]
    print(f"[spark] Train: {len(df_train):,}  Val: {len(df_val):,}")

    # Build feature config from training data
    feature_config = {"cat_cardinalities": [], "num_n_features": len(col_map["num_cols"]),
                      "seq_vocab_sizes": []}
    for col in col_map["cat_cols"]:
        card = int(df_train[col].max()) + 2
        feature_config["cat_cardinalities"].append(max(card, 10))
    feature_config["seq_vocab_sizes"] = col_map.get("seq_vocabs",
                                                     [500] * len(col_map["seq_cols"]))

    print(f"[spark] Feature config: cat={len(feature_config['cat_cardinalities'])} "
          f"num={feature_config['num_n_features']} "
          f"seq={len(feature_config['seq_vocab_sizes'])}")

    _, train_data = _parquet_to_dict(df_train, col_map)
    _, val_data = _parquet_to_dict(df_val, col_map)

    return CVRTabularDataset(train_data), CVRTabularDataset(val_data), feature_config


# ---------------------------------------------------------------------------
# Column classifier
# ---------------------------------------------------------------------------

def _classify_columns(df):
    """Auto-classify DataFrame columns into cat / num / seq / meta / label."""
    cat_cols, num_cols, seq_cols, meta_cols = [], [], [], []
    label_click_col, label_cvr_col = None, None
    seq_vocabs = []

    def _contains_arrays(series, n_sample=100):
        """Check if any sampled value is a list or numpy ndarray."""
        sample = series.dropna().head(n_sample)
        if len(sample) == 0:
            return False
        return any(isinstance(v, (list, np.ndarray)) for v in sample)

    for col in df.columns:
        cl = col.lower()
        # Labels
        if cl in ("label_click", "click", "is_click", "label", "click_label"):
            label_click_col = col; continue
        if cl in ("label_cvr", "conversion", "is_conversion", "cvr", "cvr_label"):
            label_cvr_col = col; continue
        # Skip pure ID columns
        if cl in ("user_id", "item_id", "instance_id", "sample_id", "id", "uid", "iid"):
            continue
        # Meta
        if cl.startswith("meta_"):
            meta_cols.append(col); continue

        # Sequence detection – object dtype with array values
        if df[col].dtype == object and _contains_arrays(df[col]):
            seq_cols.append(col)
            # estimate vocab size from first 200 rows
            max_vals = set()
            for v in df[col].head(200):
                if isinstance(v, (list, np.ndarray)):
                    max_vals.update(int(x) for x in v if isinstance(x, (int, float, np.integer)))
                elif isinstance(v, (int, float, np.integer)):
                    max_vals.add(int(v))
            seq_vocabs.append(max(max_vals) + 100 if max_vals else 10000)
            continue

        # int → categorical ; float → numerical
        dtype = df[col].dtype
        if dtype in (np.int64, np.int32, np.int16, np.int8, "int64", "int32", "int16", "int8"):
            cat_cols.append(col)
        elif dtype in (np.float64, np.float32, np.float16, "float64", "float32", "float16"):
            num_cols.append(col)
        else:
            # Fallback for other dtypes: try nunique; if unhashable, treat as sequence
            try:
                n_unique = df[col].nunique()
            except TypeError:
                seq_cols.append(col)
                seq_vocabs.append(10000)
                continue
            if n_unique < 1000:
                cat_cols.append(col)
            else:
                num_cols.append(col)

    print(f"[classify] cat={len(cat_cols)} num={len(num_cols)} seq={len(seq_cols)} "
          f"meta={len(meta_cols)}  click_col={label_click_col}  cvr_col={label_cvr_col}")
    return {"cat_cols": cat_cols, "num_cols": num_cols, "seq_cols": seq_cols,
            "meta_cols": meta_cols, "seq_vocabs": seq_vocabs,
            "label_click_col": label_click_col, "label_cvr_col": label_cvr_col}


# ---------------------------------------------------------------------------
# parquet → dict converter
# ---------------------------------------------------------------------------

def _parquet_to_dict(df, col_map=None):
    """Convert a DataFrame to the dict format expected by CVRTabularDataset.

    Returns: (col_map, data_dict)
    """
    n = len(df)

    if col_map is not None:
        cat_cols = col_map["cat_cols"]
        num_cols = col_map["num_cols"]
        seq_cols = col_map["seq_cols"]
        meta_cols = col_map["meta_cols"]
        click_col = col_map.get("label_click_col")
        cvr_col = col_map.get("label_cvr_col")
    else:
        # Heuristic: column name prefixes
        cat_cols = [c for c in df.columns if c.startswith("cat_")]
        num_cols = [c for c in df.columns if c.startswith("num_")]
        seq_cols = [c for c in df.columns if c.startswith("seq_")]
        meta_cols = [c for c in df.columns if c.startswith("meta_")]
        click_col = next((c for c in df.columns if c in ("label_click", "click", "is_click")), None)
        cvr_col = next((c for c in df.columns if c in ("label_cvr", "conversion", "is_conversion")), None)
        col_map = {"cat_cols": cat_cols, "num_cols": num_cols, "seq_cols": seq_cols,
                   "meta_cols": meta_cols, "label_click_col": click_col, "label_cvr_col": cvr_col}

    data = {}

    data["cat_features"] = (
        df[cat_cols].fillna(0).values.astype(np.int64)
        if cat_cols else np.zeros((n, 0), dtype=np.int64))

    data["num_features"] = (
        df[num_cols].fillna(0).values.astype(np.float32)
        if num_cols else np.zeros((n, 0), dtype=np.float32))

    data["meta_features"] = (
        df[meta_cols].fillna(0).values.astype(np.float32)
        if meta_cols else np.zeros((n, 2), dtype=np.float32))

    # Sequence columns
    seq_list = []
    for sc in seq_cols:
        col_vals = df[sc].values
        if len(col_vals) > 0:
            sample_val = col_vals[0]
            if isinstance(sample_val, (list, np.ndarray)):
                max_len = max(
                    len(v) if isinstance(v, (list, np.ndarray)) else 1
                    for v in col_vals[:1000]
                )
                arr = np.zeros((n, max_len), dtype=np.int64)
                for i, v in enumerate(col_vals):
                    if isinstance(v, (list, np.ndarray)):
                        arr[i, :min(len(v), max_len)] = v[:max_len]
                    elif isinstance(v, (int, float, np.integer)):
                        arr[i, 0] = int(v)
                seq_list.append(arr)
            else:
                seq_list.append(col_vals.astype(np.int64).reshape(-1, 1))
        else:
            seq_list.append(np.zeros((n, 0), dtype=np.int64))
    data["seq_features"] = seq_list if seq_list else [np.zeros((n, 0), dtype=np.int64)]

    # Labels
    if click_col:
        data["labels_ctr"] = df[click_col].fillna(0).values.astype(np.float32).reshape(-1, 1)
    else:
        data["labels_ctr"] = np.zeros((n, 1), dtype=np.float32)

    if cvr_col:
        data["labels_cvr"] = df[cvr_col].values.astype(np.float32).reshape(-1, 1)
        if click_col:
            not_clicked = data["labels_ctr"].ravel() < 0.5
            data["labels_cvr"][not_clicked] = np.nan
    else:
        data["labels_cvr"] = np.full((n, 1), np.nan, dtype=np.float32)

    return col_map, data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _unpack_npz(data):
    if "seq_features" in data and isinstance(data["seq_features"], np.ndarray) \
       and data["seq_features"].dtype == object:
        data["seq_features"] = list(data["seq_features"])
    return data


def _synthetic_dataset(n_samples):
    """Random data for local testing only."""
    n_cat, n_num, n_meta, n_seqs, seq_len = 50, 20, 2, 4, 30
    cat_features = np.random.randint(0, 100, (n_samples, n_cat)).astype(np.int64)
    num_features = np.random.randn(n_samples, n_num).astype(np.float32)
    meta_features = np.random.rand(n_samples, n_meta).astype(np.float32)
    seq_features = [np.random.randint(0, 500, (n_samples, seq_len)).astype(np.int64) for _ in range(n_seqs)]

    click_logit = (
        np.random.randn(n_samples) * 0.5
        + num_features[:, 0] * 0.3 + meta_features[:, 0] * 0.2
    )
    click_prob = 1.0 / (1.0 + np.exp(-click_logit))
    click = (np.random.rand(n_samples) < click_prob).astype(np.float32)

    cvr_logit = (
        np.random.randn(n_samples) * 0.5
        + num_features[:, 1] * 0.4 + meta_features[:, 1] * 0.3
    )
    cvr_prob = 1.0 / (1.0 + np.exp(-cvr_logit))
    conversion = (np.random.rand(n_samples) < cvr_prob).astype(np.float32)
    conversion[click < 0.5] = np.nan

    return {
        "cat_features": cat_features,
        "num_features": num_features,
        "meta_features": meta_features,
        "seq_features": seq_features,
        "labels_ctr": click.reshape(-1, 1),
        "labels_cvr": conversion.reshape(-1, 1),
    }


def _infer_feature_config_from_batch(batch):
    n_cat = batch["cat"].shape[1] if batch["cat"].shape[1] > 0 else 50
    n_num = batch["num"].shape[1] if batch["num"].shape[1] > 0 else 20
    n_seq = len(batch["seqs"]) if batch["seqs"] else 4
    return {
        "cat_cardinalities": [100] * n_cat,
        "num_n_features": n_num,
        "seq_vocab_sizes": [500] * n_seq,
    }


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------

def save_predictions(user_ids, probs, output_path):
    preds = {}
    for uid, p in zip(user_ids, probs):
        preds[str(uid)] = float(p)
    result = {"predictions": preds}
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f)
    print(f"Predictions saved to {output_path}")