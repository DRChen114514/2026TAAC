"""
训练与评估逻辑: Pointwise 训练，BCE / Focal Loss，AUC / LogLoss 监控

核心功能:
  - ESMM 多任务损失: L = w_ctr*L_ctr + w_ctcvr*L_ctcvr + w_cvr*L_cvr
  - 支持 BCE 与 Focal Loss 切换
  - 实时监控 Binary AUC & LogLoss
  - TensorBoard 日志 (通过 TRAIN_TF_EVENTS_PATH)
  - Checkpoint 管理与保存
"""
import os
import time
import logging
import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from utils import (
    sigmoid_focal_loss,
    bce_loss,
    compute_auc,
    compute_logloss,
    EarlyStopping,
)
from model import PCVRHyFormer


class MetricTracker:
    """滑动平均指标追踪器。"""

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.reset()

    def reset(self):
        self.ctr_losses = []
        self.ctcvr_losses = []
        self.cvr_losses = []
        self.total_losses = []
        self.ctr_preds = []
        self.ctr_labels = []
        self.cvr_preds = []
        self.cvr_labels = []
        self.steps = 0

    def update(self, outputs: Dict, labels: Dict, loss_dict: Dict):
        self.steps += 1
        self.total_losses.append(loss_dict["total"].item())
        self.ctr_losses.append(loss_dict["ctr"].item())
        self.ctcvr_losses.append(loss_dict["ctcvr"].item())
        if loss_dict.get("cvr") is not None:
            self.cvr_losses.append(loss_dict["cvr"].item())

        self.ctr_preds.extend(outputs["ctr"].detach().cpu().numpy().flatten().tolist())
        self.ctr_labels.extend(labels["click"].detach().cpu().numpy().flatten().tolist())
        self.cvr_preds.extend(outputs["cvr"].detach().cpu().numpy().flatten().tolist())
        self.cvr_labels.extend(labels["conversion"].detach().cpu().numpy().flatten().tolist())

    def get_avg_loss(self) -> float:
        if not self.total_losses:
            return 0.0
        return np.mean(self.total_losses[-self.window_size:])

    def get_metrics(self) -> Dict[str, float]:
        if len(self.ctr_labels) < 2:
            return {}

        ctr_preds_arr = np.array(self.ctr_preds[-self.window_size * 1024:])
        ctr_labels_arr = np.array(self.ctr_labels[-self.window_size * 1024:])
        cvr_preds_arr = np.array(self.cvr_preds[-self.window_size * 1024:])
        cvr_labels_arr = np.array(self.cvr_labels[-self.window_size * 1024:])

        metrics = {
            "loss_total": np.mean(self.total_losses[-self.window_size:]),
            "loss_ctr": np.mean(self.ctr_losses[-self.window_size:]),
            "loss_ctcvr": np.mean(self.ctcvr_losses[-self.window_size:]),
        }
        if self.cvr_losses:
            metrics["loss_cvr"] = np.mean(self.cvr_losses[-self.window_size:])

        try:
            metrics["auc_ctr"] = compute_auc(ctr_labels_arr, ctr_preds_arr)
            metrics["logloss_ctr"] = compute_logloss(ctr_labels_arr, ctr_preds_arr)
        except Exception:
            metrics["auc_ctr"] = 0.5
            metrics["logloss_ctr"] = 1.0

        # CVR 指标仅在有点击样本时计算
        click_mask = np.array(self.ctr_labels) == 1
        if click_mask.sum() >= 2:
            cvr_preds_clicked = cvr_preds_arr[click_mask]
            cvr_labels_clicked = cvr_labels_arr[click_mask]
            try:
                metrics["auc_cvr"] = compute_auc(cvr_labels_clicked, cvr_preds_clicked)
                metrics["logloss_cvr"] = compute_logloss(cvr_labels_clicked, cvr_preds_clicked)
            except Exception:
                metrics["auc_cvr"] = 0.5
                metrics["logloss_cvr"] = 1.0

        return metrics


class Trainer:
    """
    PCVRHyFormer 训练器。

    ESMM 损失:
      - L_ctr:  在所有曝光样本上 loss(click_label, pCTR)
      - L_ctcvr: 在所有曝光样本上 loss(conversion_label, pCTR * pCVR)
      - L_cvr:  仅在点击样本上 loss(conversion_label, pCVR)
    """

    def __init__(
        self,
        model: PCVRHyFormer,
        device: torch.device,
        ckpt_dir: str,
        tf_log_dir: str,
        lr: float = 1e-3,
        task_weights: Optional[Dict[str, float]] = None,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        use_focal: bool = True,
        warmup_steps: int = 1000,
        gradient_clip_norm: float = 1.0,
    ):
        self.model = model.to(device)
        self.device = device
        self.ckpt_dir = ckpt_dir
        self.use_focal = use_focal
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.gradient_clip_norm = gradient_clip_norm
        self.warmup_steps = warmup_steps
        self.base_lr = lr

        # 任务权重
        self.task_weights = task_weights or {
            "ctr": 1.0,
            "ctcvr": 1.0,
            "cvr": 0.5,
        }

        # 优化器
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8
        )

        # TensorBoard
        os.makedirs(tf_log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=tf_log_dir)

        # 指标
        self.train_tracker = MetricTracker()
        self.global_step = 0
        self.best_auc = 0.0

    def _compute_esmm_loss(
        self, outputs: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """ESMM 多任务损失计算。"""
        p_ctr_logit = outputs["ctr_logit"]
        p_cvr_logit = outputs["cvr_logit"]
        p_ctcvr = outputs["ctcvr"]

        click_label = labels["click"]
        conv_label = labels["conversion"]

        loss_func = sigmoid_focal_loss if self.use_focal else bce_loss
        loss_kwargs = {"alpha": self.focal_alpha, "gamma": self.focal_gamma} if self.use_focal else {}

        # L_ctr: 全量样本
        loss_ctr = loss_func(p_ctr_logit, click_label, **loss_kwargs)

        # L_ctcvr: 全量样本，pCTCVR vs conversion_label
        # pCTCVR 已在 [0,1] 范围，需转 logit 或直接用 BCE 的 sigmoid 版本
        # 用 clamp 避免 log(0)
        p_ctcvr_clipped = torch.clamp(p_ctcvr, 1e-7, 1 - 1e-7)
        loss_ctcvr = nn.functional.binary_cross_entropy(
            p_ctcvr_clipped, conv_label, reduction="mean"
        )

        # L_cvr: 仅在点击样本上
        click_mask = (click_label > 0.5).squeeze(-1)
        if click_mask.sum() > 0:
            loss_cvr = loss_func(
                p_cvr_logit[click_mask],
                conv_label[click_mask],
                **loss_kwargs,
            )
        else:
            loss_cvr = torch.tensor(0.0, device=self.device)

        total = (
            self.task_weights["ctr"] * loss_ctr
            + self.task_weights["ctcvr"] * loss_ctcvr
            + self.task_weights["cvr"] * loss_cvr
        )

        return {
            "ctr": loss_ctr,
            "ctcvr": loss_ctcvr,
            "cvr": loss_cvr,
            "total": total,
        }, click_mask

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """单步训练。"""
        self.model.train()
        self.global_step += 1

        # 数据转移到设备
        user_feats = {k: v.to(self.device) for k, v in batch["user_feats"].items()}
        item_feats = {k: v.to(self.device) for k, v in batch["item_feats"].items()}
        seq_feats  = {k: v.to(self.device) for k, v in batch["seq_feats"].items()}
        seq_mask   = batch["seq_mask"].to(self.device)
        labels = {
            "click": batch["click_label"].to(self.device),
            "conversion": batch["conversion_label"].to(self.device),
        }

        # 学习率预热
        if self.global_step <= self.warmup_steps:
            lr = self.base_lr * (self.global_step / self.warmup_steps)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

        # 前向传播
        outputs = self.model(user_feats, item_feats, seq_feats, seq_mask)

        # 损失计算
        loss_dict, click_mask = self._compute_esmm_loss(outputs, labels)

        # 反向传播
        self.optimizer.zero_grad()
        loss_dict["total"].backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)
        self.optimizer.step()

        # 指标记录
        self.train_tracker.update(outputs, labels, loss_dict)

        # TensorBoard 日志 (每 100 步)
        if self.global_step % 100 == 0:
            self._log_to_tensorboard()

        return self.train_tracker.get_metrics()

    @torch.no_grad()
    def eval_step(self, dataloader: DataLoader) -> Dict[str, float]:
        """在验证/测试集上评估。"""
        self.model.eval()
        tracker = MetricTracker()

        for batch in dataloader:
            user_feats = {k: v.to(self.device) for k, v in batch["user_feats"].items()}
            item_feats = {k: v.to(self.device) for k, v in batch["item_feats"].items()}
            seq_feats  = {k: v.to(self.device) for k, v in batch["seq_feats"].items()}
            seq_mask   = batch["seq_mask"].to(self.device)
            labels = {
                "click": batch["click_label"].to(self.device),
                "conversion": batch["conversion_label"].to(self.device),
            }

            outputs = self.model(user_feats, item_feats, seq_feats, seq_mask)
            loss_dict, _ = self._compute_esmm_loss(outputs, labels)
            tracker.update(outputs, labels, loss_dict)

        return tracker.get_metrics()

    def save_checkpoint(self, metric_auc: float = 0.0) -> str:
        """保存检查点: global_step_<N>/model.pt"""
        step_dir = os.path.join(self.ckpt_dir, f"global_step_{self.global_step}")
        os.makedirs(step_dir, exist_ok=True)
        ckpt_path = os.path.join(step_dir, "model.pt")
        torch.save(
            {
                "global_step": self.global_step,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "config": self.model.config,
            },
            ckpt_path,
        )
        logging.info("Checkpoint saved: %s (auc=%.6f)", ckpt_path, metric_auc)

        # 更新最优模型
        if metric_auc > self.best_auc:
            self.best_auc = metric_auc
            best_path = os.path.join(self.ckpt_dir, "best_model.pt")
            torch.save(
                {
                    "global_step": self.global_step,
                    "model_state_dict": self.model.state_dict(),
                    "config": self.model.config,
                },
                best_path,
            )
            logging.info("Best model updated: %s (auc=%.6f)", best_path, self.best_auc)

        return ckpt_path

    def load_checkpoint(self, ckpt_path: str):
        """加载检查点。"""
        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.global_step = checkpoint.get("global_step", 0)
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logging.info("Checkpoint loaded: %s (step=%d)", ckpt_path, self.global_step)

    def _log_to_tensorboard(self):
        metrics = self.train_tracker.get_metrics()
        if not metrics:
            return
        for key, val in metrics.items():
            self.writer.add_scalar(f"train/{key}", val, self.global_step)
        # 学习率
        lr = self.optimizer.param_groups[0]["lr"]
        self.writer.add_scalar("train/learning_rate", lr, self.global_step)
