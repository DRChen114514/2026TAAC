"""Inference entry point for CVR prediction with ensemble support.

Reads model weights from MODEL_OUTPUT_PATH (env var), runs inference on test data,
and writes predictions as {"predictions": {"user_id": prob}} to EVAL_RESULT_PATH.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from utils import (
    get_env, set_seed, CVRTabularDataset, collate_fn, save_predictions,
    _unpack_npz, _parquet_to_dict,
)
from model import ESMM_NISE, create_model
from features import build_feature_config


# ---------------------------------------------------------------------------
# Ensemble Predictor
# ---------------------------------------------------------------------------

class EnsemblePredictor:
    """Weighted ensemble of multiple ESMM_NISE models.

    Each model may have a different d_model; predictions are combined via
    weighted averaging of probabilities.
    """

    def __init__(self, models: list[ESMM_NISE], weights: list[float]):
        assert len(models) == len(weights)
        self.models = models
        self.weights = weights
        self._normalize()

    def _normalize(self):
        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]

    def eval(self):
        for m in self.models:
            m.eval()

    def to(self, device: torch.device):
        for m in self.models:
            m.to(device)
        return self

    @torch.no_grad()
    def predict(self, batch: dict) -> dict:
        """Returns blended ctr_prob, cvr_prob, ctcvr_prob."""
        ctr_probs, cvr_probs, ctcvr_probs = [], [], []

        for m, w in zip(self.models, self.weights):
            out = m(batch)
            ctr_probs.append(out["ctr_prob"] * w)
            cvr_probs.append(out["cvr_prob"] * w)
            ctcvr_probs.append(out["ctcvr_prob"] * w)

        return {
            "ctr_prob": torch.stack(ctr_probs).sum(dim=0),
            "cvr_prob": torch.stack(cvr_probs).sum(dim=0),
            "ctcvr_prob": torch.stack(ctcvr_probs).sum(dim=0),
        }


# ---------------------------------------------------------------------------
# Single-model inference helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_single_model(model: ESMM_NISE, loader: DataLoader,
                     device: torch.device) -> tuple:
    """Run inference for a single model. Returns (user_ids, ctcvr_probs)."""
    model.eval()
    model.to(device)

    all_users = []
    all_ctcvr = []

    for batch in loader:
        user_ids = batch.pop("user_id", None)
        for k in ["cat", "num", "meta"]:
            if k in batch:
                batch[k] = batch[k].to(device)
        batch["seqs"] = [s.to(device) for s in batch.get("seqs", [])]
        batch["label_ctr"] = batch.get("label_ctr", torch.zeros(1))
        batch["label_cvr"] = batch.get("label_cvr", torch.zeros(1))
        batch["clicked"] = batch.get("clicked", torch.zeros(1, dtype=torch.bool))

        out = model(batch)
        ctcvr = out["ctcvr_prob"].cpu().numpy().ravel()

        if user_ids is not None:
            all_users.extend(user_ids.numpy().tolist())
        else:
            all_users.extend(range(len(all_users), len(all_users) + len(ctcvr)))

        all_ctcvr.append(ctcvr)

    return np.array(all_users), np.concatenate(all_ctcvr)


@torch.no_grad()
def run_ensemble(models: list[ESMM_NISE], weights: list[float],
                 loader: DataLoader, device: torch.device) -> tuple:
    """Run ensemble inference."""
    ensemble = EnsemblePredictor(models, weights)
    ensemble.eval()
    ensemble.to(device)

    all_users = []
    all_ctcvr = []

    for batch in loader:
        user_ids = batch.pop("user_id", None)
        for k in ["cat", "num", "meta"]:
            if k in batch:
                batch[k] = batch[k].to(device)
        batch["seqs"] = [s.to(device) for s in batch.get("seqs", [])]
        batch["label_ctr"] = batch.get("label_ctr", torch.zeros(1))
        batch["label_cvr"] = batch.get("label_cvr", torch.zeros(1))
        batch["clicked"] = batch.get("clicked", torch.zeros(1, dtype=torch.bool))

        out = ensemble.predict(batch)
        ctcvr = out["ctcvr_prob"].cpu().numpy().ravel()

        if user_ids is not None:
            all_users.extend(user_ids.numpy().tolist())
        else:
            all_users.extend(range(len(all_users), len(all_users) + len(ctcvr)))

        all_ctcvr.append(ctcvr)

    return np.array(all_users), np.concatenate(all_ctcvr)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_path: str, device: torch.device) -> tuple[ESMM_NISE, dict]:
    """Load a single model from checkpoint."""
    ckpt = torch.load(model_path, map_location=device)
    feature_config = ckpt.get("feature_config", {})
    d_model = ckpt.get("d_model", 128)

    model = create_model(feature_config, d_model=d_model)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    return model, feature_config


def load_models_for_inference(device: torch.device) -> tuple:
    """Load model(s) for inference.

    Checks MODEL_OUTPUT_PATH for a single model or an ensemble manifest.
    If MODEL_OUTPUT_PATH points to a directory, looks for an ensemble_manifest.pt.
    """
    model_path = get_env("MODEL_OUTPUT_PATH", "./models/final_model.pt")

    if not os.path.exists(model_path):
        # Try looking for ensemble manifest in checkpoint dir
        ckpt_dir = get_env("TRAIN_CKPT_PATH", "./checkpoints")
        manifest_path = os.path.join(ckpt_dir, "ensemble_manifest.pt")
        if os.path.exists(manifest_path):
            return _load_ensemble_from_manifest(manifest_path, device)

        print(f"[infer] Model path {model_path} not found — using untrained model")
        feature_config = {
            "cat_cardinalities": [100] * 50,
            "num_n_features": 20,
            "seq_vocab_sizes": [500] * 4,
        }
        model = create_model(feature_config, d_model=128)
        model.to(device)
        model.eval()
        return [model], [1.0], feature_config

    if os.path.isdir(model_path):
        # Directory: check for ensemble manifest
        manifest_path = os.path.join(model_path, "ensemble_manifest.pt")
        if os.path.exists(manifest_path):
            return _load_ensemble_from_manifest(manifest_path, device)
        # Otherwise, find the first .pt file
        pt_files = [f for f in os.listdir(model_path) if f.endswith(".pt")]
        if pt_files:
            model_path = os.path.join(model_path, pt_files[0])

    # Single model file
    model, fc = load_model(model_path, device)
    return [model], [1.0], fc


def _load_ensemble_from_manifest(manifest_path: str, device: torch.device):
    """Load ensemble from a manifest file."""
    manifest = torch.load(manifest_path, map_location=device)
    feature_config = manifest["feature_config"]
    weights = manifest["weights"]

    models = []
    for p, dm in zip(manifest["paths"], manifest["d_models"]):
        if os.path.exists(p):
            ckpt = torch.load(p, map_location=device)
            model = create_model(feature_config, d_model=dm)
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(device)
            model.eval()
            models.append(model)
        else:
            print(f"[infer] WARNING: model path {p} not found, skipping")
            # Adjust weights
            weights = [w for i, w in enumerate(weights) if os.path.exists(manifest["paths"][i])]

    if not models:
        print("[infer] No models loaded — falling back to untrained model")
        model = create_model(feature_config, d_model=128)
        model.to(device)
        model.eval()
        return [model], [1.0], feature_config

    return models, weights, feature_config


# ---------------------------------------------------------------------------
# Data loading for inference
# ---------------------------------------------------------------------------

def load_test_data(test_path: str, batch_size: int = 4096) -> DataLoader:
    """Load test data — auto-detects .npz or .parquet; falls back to synthetic."""
    if os.path.isdir(test_path):
        # Auto-detect in directory
        for fn in sorted(os.listdir(test_path)):
            full = os.path.join(test_path, fn)
            if fn.endswith(".npz"):
                test_path = full
                break
            if fn.endswith(".parquet"):
                test_path = full
                break

    if not os.path.exists(test_path) or os.path.isdir(test_path):
        print(f"[infer] Test data {test_path} not found — using synthetic data")
        n_samples = 1000
        data = {
            "cat_features": np.random.randint(0, 100, (n_samples, 50)).astype(np.int64),
            "num_features": np.random.randn(n_samples, 20).astype(np.float32),
            "meta_features": np.random.rand(n_samples, 2).astype(np.float32),
            "seq_features": [np.random.randint(1, 501, (n_samples, 30)).astype(np.int64) for _ in range(4)],
            "labels_ctr": np.zeros((n_samples, 1), dtype=np.float32),
            "labels_cvr": np.zeros((n_samples, 1), dtype=np.float32),
        }
    elif test_path.endswith(".npz"):
        raw = np.load(test_path, allow_pickle=True)
        data = _unpack_npz(dict(raw))
    elif test_path.endswith(".parquet"):
        import pandas as pd
        df = pd.read_parquet(test_path)
        data = _parquet_to_dict(df)
    else:
        raise ValueError(f"Unsupported test data format: {test_path}")

    dataset = CVRTabularDataset(data)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      collate_fn=collate_fn, num_workers=0)

# ---------------------------------------------------------------------------
# Main — parameterless entry point
# ---------------------------------------------------------------------------

def main():
    """Inference entry point.  No parameters — all config from environment."""
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Paths ---
    test_data_path = get_env("TEST_DATA_PATH", "./data/test.npz")
    output_path = get_env("EVAL_RESULT_PATH", "./predictions.json")
    batch_size = int(get_env("INFER_BATCH_SIZE", "4096"))

    # --- Load model(s) ---
    models, weights, feature_config = load_models_for_inference(device)

    # --- Load test data ---
    test_loader = load_test_data(test_data_path, batch_size=batch_size)

    print(f"[infer] Running inference with {len(models)} model(s) on {device}")

    # --- Predict ---
    if len(models) == 1:
        user_ids, ctcvr_probs = run_single_model(models[0], test_loader, device)
    else:
        user_ids, ctcvr_probs = run_ensemble(models, weights, test_loader, device)

    # --- Save ---
    save_predictions(user_ids, ctcvr_probs, output_path)
    print(f"[infer] Done — {len(user_ids)} predictions saved to {output_path}")


if __name__ == "__main__":
    main()
