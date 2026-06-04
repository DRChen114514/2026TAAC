"""Training pipeline: dual optimiser (Adagrad + AdamW), focal loss, knowledge
distillation, gradient clipping, periodic gradient reset, early stopping."""

import os
import sys
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from utils import (
    get_env, set_seed, AverageMeter, calculate_auc,
    EarlyStopping, build_dataloaders, save_predictions,
)
from model import ESMM_NISE, create_model, _focal_bce_loss


# ---------------------------------------------------------------------------
# Dual Optimizer
# ---------------------------------------------------------------------------

class DualOptimizer:
    """Heterogeneous optimizer: Adagrad for sparse embeddings, AdamW for dense."""

    def __init__(self, model: nn.Module,
                 lr_sparse: float = 0.01,
                 lr_dense: float = 1e-4,
                 weight_decay: float = 1e-4,
                 adagrad_eps: float = 1e-8,
                 adamw_betas: tuple = (0.9, 0.999)):
        sparse_params, dense_params = model.separate_param_groups()

        self.opt_sparse = torch.optim.Adagrad(
            sparse_params, lr=lr_sparse, eps=adagrad_eps
        ) if sparse_params else None

        self.opt_dense = torch.optim.AdamW(
            dense_params, lr=lr_dense,
            betas=adamw_betas, weight_decay=weight_decay,
        ) if dense_params else None

    def zero_grad(self):
        if self.opt_sparse:
            self.opt_sparse.zero_grad()
        if self.opt_dense:
            self.opt_dense.zero_grad()

    def step(self):
        if self.opt_sparse:
            self.opt_sparse.step()
        if self.opt_dense:
            self.opt_dense.step()

    def state_dict(self):
        return {
            "opt_sparse": self.opt_sparse.state_dict() if self.opt_sparse else None,
            "opt_dense": self.opt_dense.state_dict() if self.opt_dense else None,
        }

    def load_state_dict(self, d):
        if self.opt_sparse and d.get("opt_sparse"):
            self.opt_sparse.load_state_dict(d["opt_sparse"])
        if self.opt_dense and d.get("opt_dense"):
            self.opt_dense.load_state_dict(d["opt_dense"])

    def reset_sparse_state(self):
        """Periodic reset of Adagrad accumulator to prevent LR collapse."""
        if self.opt_sparse:
            for group in self.opt_sparse.param_groups:
                for p in group["params"]:
                    state = self.opt_sparse.state[p]
                    if "sum" in state:
                        state["sum"].zero_()


# ---------------------------------------------------------------------------
# Knowledge Distillation
# ---------------------------------------------------------------------------

class DistillationLoss(nn.Module):
    """KL-divergence distillation loss for teacher → student transfer.

    Temperature softens both distributions so the student can learn
    the teacher's uncertainty structure, not just the hard prediction.
    """

    def __init__(self, temperature: float = 4.0, alpha: float = 0.7):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha  # weight of task loss vs distillation loss

    def forward(self, student_logits: torch.Tensor,
                teacher_logits: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        # Task loss (hard labels)
        task_loss = F.binary_cross_entropy_with_logits(student_logits, targets)

        # Distillation loss (soft labels from teacher)
        s_log_prob = F.logsigmoid(student_logits / self.temperature)
        s_log_neg = F.logsigmoid(-student_logits / self.temperature)
        t_prob = torch.sigmoid(teacher_logits / self.temperature)
        t_neg = 1.0 - t_prob

        distill_loss = -(t_prob * s_log_prob + t_neg * s_log_neg).mean()
        distill_loss *= self.temperature ** 2

        return self.alpha * task_loss + (1.0 - self.alpha) * distill_loss


# ---------------------------------------------------------------------------
# Gradient management
# ---------------------------------------------------------------------------

def clip_gradients(model: nn.Module, max_norm: float = 5.0):
    """Clip gradient norm to prevent explosion."""
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)


def periodic_gradient_reset(optimizer: DualOptimizer, step: int,
                            reset_interval: int = 1000):
    """Periodically reset Adagrad accumulator to prevent learning-rate stall."""
    if step > 0 and step % reset_interval == 0:
        optimizer.reset_sparse_state()
        return True
    return False


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate(model: ESMM_NISE, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    all_ctr_true, all_ctr_pred = [], []
    all_cvr_true, all_cvr_pred = [], []
    all_ctcvr_true, all_ctcvr_pred = [], []
    total_loss = AverageMeter()

    for batch in loader:
        for k in ["cat", "num", "meta"]:
            if k in batch:
                batch[k] = batch[k].to(device)
        batch["seqs"] = [s.to(device) for s in batch.get("seqs", [])]
        batch["label_ctr"] = batch["label_ctr"].to(device)
        batch["label_cvr"] = batch["label_cvr"].to(device)
        batch["clicked"] = batch["clicked"].to(device)

        outputs = model(batch)
        loss_dict = model.compute_loss(outputs, batch)
        total_loss.update(loss_dict["loss"].item(), batch["label_ctr"].shape[0])

        # CTR metrics — all samples
        all_ctr_true.append(batch["label_ctr"].cpu().numpy())
        all_ctr_pred.append(outputs["ctr_prob"].cpu().numpy())

        # CVR metrics — clicked only
        clicked = batch["clicked"].cpu().numpy()
        cvr_true = batch["label_cvr"].cpu().numpy()
        cvr_pred = outputs["cvr_prob"].cpu().numpy()
        if clicked.sum() > 0:
            all_cvr_true.append(cvr_true[clicked])
            all_cvr_pred.append(cvr_pred[clicked])

        # CTCVR — all samples
        ctcvr_true = (batch["label_ctr"].cpu().numpy()
                      * np.nan_to_num(batch["label_cvr"].cpu().numpy(), nan=0.0))
        all_ctcvr_true.append(ctcvr_true)
        all_ctcvr_pred.append(outputs["ctcvr_prob"].cpu().numpy())

    results = {
        "loss": total_loss.avg,
        "ctr_auc": calculate_auc(np.concatenate(all_ctr_true), np.concatenate(all_ctr_pred)),
        "ctcvr_auc": calculate_auc(np.concatenate(all_ctcvr_true), np.concatenate(all_ctcvr_pred)),
    }

    if all_cvr_true:
        results["cvr_auc"] = calculate_auc(
            np.concatenate(all_cvr_true), np.concatenate(all_cvr_pred)
        )
    else:
        results["cvr_auc"] = 0.5

    model.train()
    return results


# ---------------------------------------------------------------------------
# Teacher model training (long window)
# ---------------------------------------------------------------------------

def train_teacher(data_dir: str, feature_config: dict, device: torch.device,
                  d_model: int = 256, epochs: int = 30, batch_size: int = 2048):
    """Train a teacher model with a larger d_model and longer training horizon."""
    train_loader, val_loader, _, fc = build_dataloaders(data_dir, batch_size=batch_size)
    feature_config = feature_config or fc

    model = create_model(feature_config, d_model=d_model, dropout=0.15)
    model.to(device)
    model.train()

    optimizer = DualOptimizer(model, lr_sparse=0.01, lr_dense=1e-4)
    early_stop = EarlyStopping(patience=5, mode="max",
                               checkpoint_dir=get_env("TRAIN_CKPT_PATH", "./checkpoints/teacher"))

    print(f"[Teacher] Training with d_model={d_model}, epochs={epochs}")
    for epoch in range(epochs):
        model.train()
        for step, batch in enumerate(train_loader):
            for k in ["cat", "num", "meta"]:
                if k in batch:
                    batch[k] = batch[k].to(device)
            batch["seqs"] = [s.to(device) for s in batch.get("seqs", [])]
            batch["label_ctr"] = batch["label_ctr"].to(device)
            batch["label_cvr"] = batch["label_cvr"].to(device)
            batch["clicked"] = batch["clicked"].to(device)

            optimizer.zero_grad()
            outputs = model(batch)
            loss_dict = model.compute_loss(outputs, batch)
            loss_dict["loss"].backward()
            clip_gradients(model)
            optimizer.step()

            if step % 200 == 0:
                print(f"  E{epoch} S{step} | loss={loss_dict['loss'].item():.4f} "
                      f"ctr={loss_dict['l_ctr']:.4f} ctcvr={loss_dict['l_ctcvr']:.4f} "
                      f"cvr={loss_dict['l_cvr']:.4f}")

        val_metrics = validate(model, val_loader, device)
        print(f"  [Teacher] Epoch {epoch} val | loss={val_metrics['loss']:.4f} "
              f"CTR_AUC={val_metrics['ctr_auc']:.4f} "
              f"CVR_AUC={val_metrics['cvr_auc']:.4f} "
              f"CTCVR_AUC={val_metrics['ctcvr_auc']:.4f}")

        if early_stop(val_metrics["ctcvr_auc"], model,
                      optimizer.opt_sparse, optimizer.opt_dense, epoch):
            print(f"  [Teacher] Early stopped at epoch {epoch}")
            break

    # Load best checkpoint
    early_stop.load_checkpoint(model)
    output_path = get_env("MODEL_OUTPUT_PATH", "./models/teacher.pt")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_config": feature_config,
        "d_model": d_model,
        "val_metrics": val_metrics,
    }, output_path)
    print(f"[Teacher] Saved to {output_path}")
    return model, output_path


# ---------------------------------------------------------------------------
# Student model training (with distillation)
# ---------------------------------------------------------------------------

def train_student(data_dir: str, feature_config: dict, device: torch.device,
                  teacher_model: ESMM_NISE | None = None,
                  teacher_path: str | None = None,
                  d_model: int = 128, epochs: int = 20,
                  batch_size: int = 2048,
                  distill_temp: float = 4.0, distill_alpha: float = 0.7,
                  grad_reset_interval: int = 1000):
    """Train a student model with optional knowledge distillation from teacher."""
    train_loader, val_loader, _, fc = build_dataloaders(data_dir, batch_size=batch_size)
    feature_config = feature_config or fc

    model = create_model(feature_config, d_model=d_model, dropout=0.2)
    model.to(device)
    model.train()

    # Load teacher if provided
    teacher = None
    if teacher_model is not None:
        teacher = teacher_model
    elif teacher_path and os.path.exists(teacher_path):
        ckpt = torch.load(teacher_path, map_location=device)
        teacher = create_model(feature_config, d_model=ckpt["d_model"])
        teacher.load_state_dict(ckpt["model_state_dict"])
        teacher.to(device)

    if teacher is not None:
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

    distiller = DistillationLoss(temperature=distill_temp, alpha=distill_alpha)
    optimizer = DualOptimizer(model, lr_sparse=0.01, lr_dense=1e-4)
    early_stop = EarlyStopping(patience=5, mode="max",
                               checkpoint_dir=get_env("TRAIN_CKPT_PATH", "./checkpoints/student"))

    print(f"[Student] Training with d_model={d_model}, epochs={epochs}, "
          f"distill={'on' if teacher else 'off'}")

    for epoch in range(epochs):
        model.train()
        epoch_loss = AverageMeter()

        for step, batch in enumerate(train_loader):
            for k in ["cat", "num", "meta"]:
                if k in batch:
                    batch[k] = batch[k].to(device)
            batch["seqs"] = [s.to(device) for s in batch.get("seqs", [])]
            batch["label_ctr"] = batch["label_ctr"].to(device)
            batch["label_cvr"] = batch["label_cvr"].to(device)
            batch["clicked"] = batch["clicked"].to(device)

            optimizer.zero_grad()

            outputs = model(batch)
            base_loss_dict = model.compute_loss(outputs, batch)
            loss = base_loss_dict["loss"]

            # Add distillation loss if teacher is available
            if teacher is not None:
                with torch.no_grad():
                    t_out = teacher(batch)
                # Distill CTR knowledge
                loss_d_ctr = distiller(outputs["ctr_logit"],
                                       t_out["ctr_logit"],
                                       batch["label_ctr"])
                # Distill CVR knowledge (only on clicked samples)
                clicked_idx = batch["clicked"].to(device)
                if clicked_idx.sum() > 1:
                    loss_d_cvr = distiller(
                        outputs["cvr_logit"][clicked_idx],
                        t_out["cvr_logit"][clicked_idx],
                        torch.nan_to_num(batch["label_cvr"], nan=0.0)[clicked_idx],
                    )
                    loss = loss + 0.5 * (loss_d_ctr + loss_d_cvr)

            loss.backward()
            clip_gradients(model)
            optimizer.step()

            # Periodic gradient reset for Adagrad
            global_step = epoch * len(train_loader) + step
            periodic_gradient_reset(optimizer, global_step, grad_reset_interval)

            epoch_loss.update(loss.item(), batch["label_ctr"].shape[0])

            if step % 200 == 0:
                print(f"  E{epoch} S{step} | loss={loss.item():.4f}")

        val_metrics = validate(model, val_loader, device)
        print(f"  [Student] Epoch {epoch} val | loss={val_metrics['loss']:.4f} "
              f"CTR_AUC={val_metrics['ctr_auc']:.4f} "
              f"CVR_AUC={val_metrics['cvr_auc']:.4f} "
              f"CTCVR_AUC={val_metrics['ctcvr_auc']:.4f}")

        if early_stop(val_metrics["ctcvr_auc"], model,
                      optimizer.opt_sparse, optimizer.opt_dense, epoch):
            print(f"  [Student] Early stopped at epoch {epoch}")
            break

    early_stop.load_checkpoint(model)
    output_path = get_env("MODEL_OUTPUT_PATH", "./models/student.pt")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_config": feature_config,
        "d_model": d_model,
        "val_metrics": val_metrics,
    }, output_path)
    print(f"[Student] Saved to {output_path}")
    return model, output_path


# ---------------------------------------------------------------------------
# Ensemble training (multiple models for final blending)
# ---------------------------------------------------------------------------

def train_ensemble(data_dir: str, feature_config: dict, device: torch.device,
                   d_model_list: list[int] | None = None,
                   epochs_per_model: int = 15,
                   batch_size: int = 2048):
    """Train multiple student models with different d_model sizes for ensemble.

    Returns a list of (model, auc_weight) tuples.
    """
    d_model_list = d_model_list or [64, 128, 192, 256]
    models = []

    # First, train a teacher with the largest d_model
    teacher_dim = max(d_model_list)
    teacher, teacher_path = train_teacher(
        data_dir, feature_config, device,
        d_model=teacher_dim, epochs=epochs_per_model + 5, batch_size=batch_size,
    )

    # Then train students with distillation
    for dm in d_model_list:
        student, student_path = train_student(
            data_dir, feature_config, device,
            teacher_model=teacher if dm != teacher_dim else None,
            teacher_path=None if dm != teacher_dim else teacher_path,
            d_model=dm, epochs=epochs_per_model, batch_size=batch_size,
            distill_temp=4.0, distill_alpha=0.7,
        )
        models.append((student, student_path, dm))

    # Assign weights based on validation AUC
    weights = []
    for model, _, dm in models:
        # Heuristic: slightly favor larger models, but keep all
        w = 0.7 + 0.3 * (dm / max(d_model_list))
        weights.append(w)
    total_w = sum(weights)
    weights = [w / total_w for w in weights]

    return list(zip(models, weights))


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- Paths from environment ---
    data_dir = get_env("TRAIN_DATA_PATH", "./data")
    ckpt_dir = get_env("TRAIN_CKPT_PATH", "./checkpoints")
    model_dir = get_env("MODEL_OUTPUT_PATH", "./models/final_model.pt")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(os.path.dirname(model_dir) or ".", exist_ok=True)

    # --- Infer feature config from data ---
    _, _, _, feature_config = build_dataloaders(data_dir, batch_size=32)

    # --- Determine training mode ---
    train_mode = get_env("TRAIN_MODE", "single")  # "single", "distill", "ensemble"

    if train_mode == "ensemble":
        print("Training ensemble (multiple d_model sizes)...")
        ensemble = train_ensemble(data_dir, feature_config, device)
        # Save ensemble manifest
        manifest_path = os.path.join(ckpt_dir, "ensemble_manifest.pt")
        manifest = {
            "paths": [p for _, p, _ in [e[0] for e in ensemble]],
            "weights": [w for _, w in ensemble],
            "d_models": [dm for _, _, dm in [e[0] for e in ensemble]],
            "feature_config": feature_config,
        }
        torch.save(manifest, manifest_path)
        print(f"Ensemble manifest saved to {manifest_path}")

    elif train_mode == "distill":
        print("Training with knowledge distillation...")
        teacher_path = get_env("TEACHER_MODEL_PATH", None)
        teacher = None
        if teacher_path and os.path.exists(teacher_path):
            ckpt = torch.load(teacher_path, map_location=device)
            teacher = create_model(feature_config, d_model=ckpt["d_model"])
            teacher.load_state_dict(ckpt["model_state_dict"])
            teacher.to(device)
            teacher.eval()
            for p in teacher.parameters():
                p.requires_grad = False

        train_student(data_dir, feature_config, device,
                      teacher_model=teacher, d_model=128, epochs=25)

    else:
        # Single model training
        print("Training single model...")
        model, _ = train_student(data_dir, feature_config, device,
                                 teacher_model=None, d_model=128, epochs=25)

    print("Training complete.")


if __name__ == "__main__":
    main()
