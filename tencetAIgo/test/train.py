"""
PCVRHyFormer 训练启动脚本

路径规范:
  - TRAIN_DATA_PATH:   训练数据路径 (Parquet)
  - TRAIN_CKPT_PATH:   模型保存路径 (检查点以 global_step_ 前缀子目录保存)
  - TRAIN_TF_EVENTS_PATH: TensorBoard 日志路径

检查点命名: global_step_<N>/model.pt
"""
import os
import sys
import json
import logging
import argparse
from datetime import datetime
from typing import Dict

import torch
from torch.utils.data import DataLoader

from utils import set_seed, init_logging, get_device, EarlyStopping
from model import PCVRHyFormer
from dataset import create_dataloader
from trainer import Trainer


CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ns_groups.json")


def parse_args():
    parser = argparse.ArgumentParser(description="PCVRHyFormer Training")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--eval_interval", type=int, default=1000,
                        help="每隔 N 步做一次验证")
    parser.add_argument("--save_interval", type=int, default=1000,
                        help="每隔 N 步保存一次检查点")
    parser.add_argument("--resume", type=str, default=None,
                        help="从指定检查点恢复训练")
    parser.add_argument("--config", type=str, default=CONFIG_PATH,
                        help="ns_groups.json 路径")
    return parser.parse_args()


def main():
    init_logging()

    # ---------- 环境变量读取 (必须) ----------
    train_data_path = os.environ.get("TRAIN_DATA_PATH")
    ckpt_dir = os.environ.get("TRAIN_CKPT_PATH")
    tf_log_dir = os.environ.get("TRAIN_TF_EVENTS_PATH")

    if train_data_path is None:
        logging.error("TRAIN_DATA_PATH environment variable is not set.")
        sys.exit(1)
    if ckpt_dir is None:
        logging.warning("TRAIN_CKPT_PATH not set, using default: ./checkpoints")
        ckpt_dir = "./checkpoints"
    if tf_log_dir is None:
        logging.warning("TRAIN_TF_EVENTS_PATH not set, using default: ./tf_logs")
        tf_log_dir = "./tf_logs"

    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(tf_log_dir, exist_ok=True)

    logging.info("=" * 60)
    logging.info("PCVRHyFormer Training")
    logging.info("  TRAIN_DATA_PATH:     %s", train_data_path)
    logging.info("  TRAIN_CKPT_PATH:     %s", ckpt_dir)
    logging.info("  TRAIN_TF_EVENTS_PATH: %s", tf_log_dir)
    logging.info("  ns_tokenizer_type:   %s", os.environ.get("ns_tokenizer_type", "rankmixer"))
    logging.info("=" * 60)

    # ---------- 参数 ----------
    args = parse_args()
    set_seed(args.seed)

    with open(args.config, "r", encoding="utf-8") as f:
        ns_config = json.load(f)

    batch_size = args.batch_size or ns_config["training"].get("batch_size", 1024)
    lr = args.lr or ns_config["training"].get("learning_rate", 0.001)
    epochs = args.epochs or ns_config["training"].get("epochs", 50)
    patience = ns_config["training"].get("early_stopping_patience", 5)
    warmup_steps = ns_config["training"].get("warmup_steps", 1000)
    focal_cfg = ns_config.get("focal_loss", {"alpha": 0.25, "gamma": 2.0})
    task_weights = ns_config.get("multi_task", {"ctr": 1.0, "ctcvr": 1.0, "cvr": 0.5})
    max_seq_len = ns_config.get("max_seq_len", 50)

    device = get_device()
    logging.info("Using device: %s", device)

    # ---------- 数据加载 ----------
    train_loader = create_dataloader(
        data_path=train_data_path,
        config_path=args.config,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        shuffle=True,
    )
    logging.info("Training data loaded: %d batches", len(train_loader))

    # ---------- 模型 ----------
    model = PCVRHyFormer(config=ns_config)
    logging.info("Model created: %s", type(model).__name__)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info("  Total params:     %d", total_params)
    logging.info("  Trainable params: %d", trainable_params)

    # ---------- 训练器 ----------
    trainer = Trainer(
        model=model,
        device=device,
        ckpt_dir=ckpt_dir,
        tf_log_dir=tf_log_dir,
        lr=lr,
        task_weights=task_weights,
        focal_alpha=focal_cfg["alpha"],
        focal_gamma=focal_cfg["gamma"],
        use_focal=True,
        warmup_steps=warmup_steps,
    )

    # ---------- 恢复训练 ----------
    start_epoch = 0
    if args.resume:
        trainer.load_checkpoint(args.resume)
        start_epoch = trainer.global_step // max(len(train_loader), 1)

    # ---------- 训练循环 ----------
    early_stopping = EarlyStopping(patience=patience, mode="max")
    total_batches = len(train_loader)

    logging.info("Starting training: epochs=%d, batch_size=%d, steps_per_epoch=%d",
                 epochs, batch_size, total_batches)

    for epoch in range(start_epoch, epochs):
        epoch_start = datetime.now()
        epoch_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            metrics = trainer.train_step(batch)
            epoch_loss += metrics.get("loss_total", 0.0)

            # 日志
            if trainer.global_step % 100 == 0:
                logging.info(
                    "[Epoch %d/%d] [Step %d/%d] loss=%.4f ctr_auc=%.4f",
                    epoch + 1, epochs, batch_idx + 1, total_batches,
                    metrics.get("loss_total", 0.0),
                    metrics.get("auc_ctr", 0.0),
                )

            # 验证
            if trainer.global_step % args.eval_interval == 0 and trainer.global_step > 0:
                eval_metrics = trainer.eval_step(train_loader)
                logging.info(
                    "[Eval @ step %d] ctr_auc=%.4f cvr_auc=%.4f loss=%.4f",
                    trainer.global_step,
                    eval_metrics.get("auc_ctr", 0.0),
                    eval_metrics.get("auc_cvr", 0.0),
                    eval_metrics.get("loss_total", 0.0),
                )
                # TensorBoard 记录验证指标
                for key, val in eval_metrics.items():
                    trainer.writer.add_scalar(f"eval/{key}", val, trainer.global_step)

                # 早停检查
                eval_auc = eval_metrics.get("auc_cvr", 0.0)
                if early_stopping(eval_auc, epoch + 1):
                    logging.info("Early stopping triggered at epoch %d", epoch + 1)
                    break

            # 保存检查点: global_step_<N>/model.pt
            if trainer.global_step % args.save_interval == 0 and trainer.global_step > 0:
                trainer.save_checkpoint(metric_auc=metrics.get("auc_ctr", 0.0))

        # Epoch 结束
        epoch_dur = (datetime.now() - epoch_start).total_seconds()
        avg_loss = epoch_loss / max(total_batches, 1)
        logging.info("[Epoch %d/%d] completed in %.1fs, avg_loss=%.4f",
                     epoch + 1, epochs, epoch_dur, avg_loss)

        # 每个 epoch 存一次检查点
        trainer.save_checkpoint(metric_auc=metrics.get("auc_ctr", 0.0))

        if early_stopping.early_stop:
            break

    # ---------- 训练完成 ----------
    final_path = trainer.save_checkpoint()
    logging.info("Training finished. Final checkpoint: %s", final_path)
    trainer.writer.close()


if __name__ == "__main__":
    main()
