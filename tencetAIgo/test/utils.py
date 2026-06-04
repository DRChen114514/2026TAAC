"""
PCVRHyFormer 工程辅助工具
包含: set_seed, EarlyStopping, LogFormatter, sigmoid_focal_loss
"""
import os
import sys
import time
import random
import logging
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 实验可重复性
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """固定随机种子，确保实验可重复。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """早停机制：监控指定指标，patience 轮无提升则触发。"""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4,
                 mode: str = "max", verbose: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0

    def __call__(self, metric: float, epoch: int) -> bool:
        if self.mode == "max":
            score = metric
        else:
            score = -metric

        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.verbose:
                logging.info(
                    "EarlyStopping counter: %d / %d (best=%.6f @ epoch %d)",
                    self.counter, self.patience, self.best_score, self.best_epoch)
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        return self.early_stop


# ---------------------------------------------------------------------------
# 自定义损失函数
# ---------------------------------------------------------------------------

def sigmoid_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Focal Loss for binary classification.
    解决类别不平衡 / FNS 问题：降低易分样本权重，聚焦难分样本。

    Args:
        inputs: 模型 logits (B, 1) or (B,)
        targets: 真实标签 0/1
        alpha: 正样本加权系数
        gamma: 聚焦参数，越大越关注难分样本
        reduction: 'mean' | 'sum' | 'none'
    """
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p = torch.sigmoid(inputs)
    p_t = p * targets + (1 - p) * (1 - targets)
    focal_weight = (1 - p_t) ** gamma
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = alpha_t * focal_weight * ce_loss

    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    return loss


def bce_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """标准二元交叉熵损失包装器。"""
    return F.binary_cross_entropy_with_logits(inputs, targets, reduction=reduction)


# ---------------------------------------------------------------------------
# 日志格式化
# ---------------------------------------------------------------------------

class LogFormatter(logging.Formatter):
    """统一日志格式：[时间] [级别] 消息"""

    grey = "\x1b[38;21m"
    yellow = "\x1b[33;21m"
    red = "\x1b[31;21m"
    bold_red = "\x1b[31;1m"
    reset = "\x1b[0m"
    fmt = "[%(asctime)s] [%(levelname)s] %(message)s"

    FORMATS = {
        logging.DEBUG: grey + fmt + reset,
        logging.INFO: grey + fmt + reset,
        logging.WARNING: yellow + fmt + reset,
        logging.ERROR: red + fmt + reset,
        logging.CRITICAL: bold_red + fmt + reset,
    }

    def format(self, record):
        log_fmt = self.FORMATS.get(record.levelno, self.fmt)
        formatter = logging.Formatter(log_fmt, datefmt="%Y-%m-%d %H:%M:%S")
        return formatter.format(record)


def init_logging(level: int = logging.INFO) -> None:
    """初始化全局日志配置。"""
    logger = logging.getLogger()
    logger.setLevel(level)
    if logger.handlers:
        logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(LogFormatter())
    logger.addHandler(handler)


# ---------------------------------------------------------------------------
# 设备辅助
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    """返回可用设备 (CUDA > MPS > CPU)。"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# 指标计算
# ---------------------------------------------------------------------------

def compute_auc(labels: np.ndarray, preds: np.ndarray) -> float:
    """计算 Binary AUC (ROC)。"""
    from sklearn.metrics import roc_auc_score
    if len(np.unique(labels)) < 2:
        return 0.5
    return roc_auc_score(labels, preds)


def compute_logloss(labels: np.ndarray, preds: np.ndarray, eps: float = 1e-7) -> float:
    """计算 Binary LogLoss。"""
    preds = np.clip(preds, eps, 1 - eps)
    return -np.mean(labels * np.log(preds) + (1 - labels) * np.log(1 - preds))
