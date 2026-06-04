"""
平台推理脚本

入口要求: def main(): 不接受任何参数
  - 自动从环境变量 EVAL_DATA_PATH 读取评估数据
  - 结果写入 EVAL_RESULT_PATH
  - 模型权重从 TRAIN_CKPT_PATH / best_model.pt 加载
"""
import os
import sys
import json
import logging
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils import init_logging, get_device
from model import PCVRHyFormer
from dataset import create_dataloader


CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ns_groups.json")


def load_model(device: torch.device) -> PCVRHyFormer:
    """加载模型与最优权重。"""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        ns_config = json.load(f)

    model = PCVRHyFormer(config=ns_config).to(device)

    # 权重搜索顺序: MODEL_PATH > TRAIN_CKPT_PATH/best_model.pt
    model_path = os.environ.get("MODEL_PATH")
    if not model_path:
        ckpt_dir = os.environ.get("TRAIN_CKPT_PATH", "./checkpoints")
        model_path = os.path.join(ckpt_dir, "best_model.pt")

    if not os.path.exists(model_path):
        logging.warning("best_model.pt not found at %s, searching for latest checkpoint...", model_path)
        ckpt_dir = os.path.dirname(model_path)
        if os.path.isdir(ckpt_dir):
            step_dirs = sorted([
                d for d in os.listdir(ckpt_dir)
                if d.startswith("global_step_") and os.path.isdir(os.path.join(ckpt_dir, d))
            ], key=lambda x: int(x.split("_")[-1]), reverse=True)
            if step_dirs:
                model_path = os.path.join(ckpt_dir, step_dirs[0], "model.pt")
                logging.info("Using checkpoint: %s", model_path)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No model checkpoint found. Searched: {model_path}")

    logging.info("Loading model from: %s", model_path)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def run_inference(
    model: PCVRHyFormer,
    dataloader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """
    执行推理，返回 (N, 3) 的预测矩阵:
      columns = [pCTR, pCVR, pCTCVR]
    """
    model.eval()
    all_preds = []

    for batch in dataloader:
        user_feats = {k: v.to(device) for k, v in batch["user_feats"].items()}
        item_feats = {k: v.to(device) for k, v in batch["item_feats"].items()}
        seq_feats  = {k: v.to(device) for k, v in batch["seq_feats"].items()}
        seq_mask   = batch["seq_mask"].to(device)

        outputs = model(user_feats, item_feats, seq_feats, seq_mask)

        preds = torch.cat([
            outputs["ctr"], outputs["cvr"], outputs["ctcvr"]
        ], dim=-1).cpu().numpy()
        all_preds.append(preds)

    return np.concatenate(all_preds, axis=0)


def main():
    """
    推理入口函数 (无参数)。

    环境变量:
      EVAL_DATA_PATH:  评估数据路径 (必需)
      EVAL_RESULT_PATH: 结果保存路径 (必需)
      TRAIN_CKPT_PATH:  模型检查点目录 (可选，默认 ./checkpoints)
      MODEL_PATH:       直接指定模型文件 (可选)
    """
    init_logging()

    eval_data_path = os.environ.get("EVAL_DATA_PATH")
    result_path = os.environ.get("EVAL_RESULT_PATH")

    if eval_data_path is None:
        logging.error("EVAL_DATA_PATH environment variable is not set.")
        sys.exit(1)
    if result_path is None:
        logging.error("EVAL_RESULT_PATH environment variable is not set.")
        sys.exit(1)

    logging.info("=" * 60)
    logging.info("PCVRHyFormer Inference")
    logging.info("  EVAL_DATA_PATH:  %s", eval_data_path)
    logging.info("  EVAL_RESULT_PATH: %s", result_path)
    logging.info("=" * 60)

    device = get_device()
    logging.info("Using device: %s", device)

    # 加载模型
    model = load_model(device)

    # 加载数据
    dataloader = create_dataloader(
        data_path=eval_data_path,
        config_path=CONFIG_PATH,
        batch_size=1024,
        shuffle=False,
        num_workers=0,
    )
    logging.info("Evaluation data loaded: %d batches", len(dataloader))

    # 推理
    predictions = run_inference(model, dataloader, device)
    logging.info("Inference completed: %d samples", len(predictions))

    # 保存结果
    os.makedirs(os.path.dirname(result_path) or ".", exist_ok=True)
    np.savetxt(
        result_path,
        predictions,
        fmt="%.6f",
        delimiter="\t",
        header="pCTR\tpCVR\tpCTCVR",
        comments="",
    )
    logging.info("Results saved to: %s (shape=%s)", result_path, predictions.shape)


if __name__ == "__main__":
    main()
