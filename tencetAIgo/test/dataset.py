"""
高性能数据流水线: 基于 PyArrow 和 Parquet 的高效迭代器

支持:
  - 多任务标签输出 (click + conversion)
  - 序列特征的对齐与 Padding
  - 特征组索引读取
  - 内存高效的大规模数据迭代
"""
import os
import json
import logging
from typing import Dict, List, Optional, Tuple, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset


# ============================================================================
# 配置解析
# ============================================================================

class FeatureSchema:
    """解析 ns_groups.json，建立 列名 → (组名, 组内索引) 的映射。"""

    def __init__(self, config: Dict):
        self.config = config
        self.groups = config["feature_groups"]

        # 列名 → 组名
        self.col_to_group: Dict[str, str] = {}
        # 组名 → 特征名列表
        self.group_features: Dict[str, List[str]] = {}
        # 用户 / 商品 / 序列组名
        self.user_groups = [k for k in self.groups if k.startswith("U")]
        self.item_groups = [k for k in self.groups if k.startswith("I")]
        self.seq_groups = [k for k in self.groups if k.startswith("S")]

        for group_name, cfg in self.groups.items():
            features = cfg["features"]
            self.group_features[group_name] = features
            for feat in features:
                self.col_to_group[feat] = group_name

    def get_group(self, col_name: str) -> str:
        return self.col_to_group.get(col_name, "")

    def get_feature_index(self, group_name: str, feat_name: str) -> int:
        return self.group_features[group_name].index(feat_name)


# ============================================================================
# Parquet 数据集
# ============================================================================

class CVRDataset(Dataset):
    """
    基于 PyArrow / Parquet 的高性能 CVR 数据集。

    输入 Parquet 需包含:
      - 用户侧列: user_id, gender, age_level, ... (对应 U1/U2/U3 特征)
      - 商品侧列: item_id, category_id, ... (对应 I1/I2 特征)
      - 序列列:   seq_item_id, seq_category_id, ... (对应 S1 特征)
                 序列列应为 list/array 类型，长度不固定
      - 标签列:   click_label (int 0/1), conversion_label (int 0/1)
    """

    def __init__(self, data_path: str, config_path: str, max_seq_len: int = 50):
        super().__init__()
        self.data_path = data_path
        self.max_seq_len = max_seq_len

        # 加载配置
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)
        self.schema = FeatureSchema(self.config)

        # 读取 Parquet 数据到内存
        self._load_data()

    def _load_data(self):
        """使用 PyArrow 读取 Parquet 文件。"""
        import pyarrow.parquet as pq

        logging.info("Loading Parquet data from: %s", self.data_path)
        table = pq.read_table(self.data_path)
        self.data = table.to_pandas()
        self._n_samples = len(self.data)
        logging.info("Loaded %d samples, %d columns", self._n_samples, len(self.data.columns))

        # 预建列索引
        self._all_columns = list(self.data.columns)

        # 区分普通列与序列列
        self._seq_features = set()
        for gname in self.schema.seq_groups:
            for fname in self.schema.group_features[gname]:
                self._seq_features.add(fname)

    def __len__(self) -> int:
        return self._n_samples

    def __getitem__(self, idx: int) -> Dict:
        row = self.data.iloc[idx]

        # 构建特征字典
        user_feats = {}
        item_feats = {}
        seq_feats = {}
        seq_len = 0

        for col in self._all_columns:
            val = row[col]
            gname = self.schema.get_group(col)

            if not gname:
                continue  # 跳过非特征列

            feat_idx = self.schema.get_feature_index(gname, col)

            if col in self._seq_features:
                # 序列特征
                if isinstance(val, (list, np.ndarray)):
                    seq_vals = list(val)[:self.max_seq_len]
                else:
                    seq_vals = [int(val)]
                seq_len = max(seq_len, len(seq_vals))
                if gname not in seq_feats:
                    seq_feats[gname] = {}
                seq_feats[gname][feat_idx] = np.array(seq_vals, dtype=np.int64)
            else:
                # 标量特征
                if gname.startswith("U"):
                    target = user_feats
                else:
                    target = item_feats
                if gname not in target:
                    target[gname] = [0] * len(self.schema.group_features[gname])
                target[gname][feat_idx] = int(val)

        # 处理序列 Padding
        processed_seq = {}
        seq_mask = np.zeros(self.max_seq_len, dtype=np.float32)
        if seq_len > 0:
            actual_len = min(seq_len, self.max_seq_len)
            seq_mask[:actual_len] = 1.0
            for gname in self.schema.seq_groups:
                n_feats = len(self.schema.group_features[gname])
                padded = np.zeros((self.max_seq_len, n_feats), dtype=np.int64)
                if gname in seq_feats:
                    for fidx, arr in seq_feats[gname].items():
                        padded[:len(arr), fidx] = arr[:self.max_seq_len]
                processed_seq[gname] = padded
        else:
            for gname in self.schema.seq_groups:
                n_feats = len(self.schema.group_features[gname])
                processed_seq[gname] = np.zeros((self.max_seq_len, n_feats), dtype=np.int64)

        # 标量特征转为 numpy
        processed_user = {}
        for gname in self.schema.user_groups:
            vals = user_feats.get(gname, [0] * len(self.schema.group_features[gname]))
            processed_user[gname] = np.array(vals, dtype=np.int64)

        processed_item = {}
        for gname in self.schema.item_groups:
            vals = item_feats.get(gname, [0] * len(self.schema.group_features[gname]))
            processed_item[gname] = np.array(vals, dtype=np.int64)

        # 标签
        click_label = float(row.get("click_label", 0))
        conversion_label = float(row.get("conversion_label", 0))

        return {
            "user_feats": processed_user,
            "item_feats": processed_item,
            "seq_feats": processed_seq,
            "seq_mask": seq_mask,
            "click_label": np.array([click_label], dtype=np.float32),
            "conversion_label": np.array([conversion_label], dtype=np.float32),
        }


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """自定义 collate：处理变长 dict-of-dict 结构。"""

    def _collate_feat_dict(feat_list: List[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
        if not feat_list:
            return {}
        result = {}
        for gname in feat_list[0].keys():
            result[gname] = torch.from_numpy(
                np.stack([f[gname] for f in feat_list])
            ).long()
        return result

    def _collate_seq_feat_dict(feat_list: List[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
        if not feat_list:
            return {}
        result = {}
        for gname in feat_list[0].keys():
            result[gname] = torch.from_numpy(
                np.stack([f[gname] for f in feat_list])
            ).long()
        return result

    user_feats = _collate_feat_dict([item["user_feats"] for item in batch])
    item_feats = _collate_feat_dict([item["item_feats"] for item in batch])
    seq_feats  = _collate_seq_feat_dict([item["seq_feats"] for item in batch])

    seq_mask = torch.from_numpy(np.stack([item["seq_mask"] for item in batch]))
    click_label = torch.from_numpy(np.stack([item["click_label"] for item in batch]))
    conversion_label = torch.from_numpy(np.stack([item["conversion_label"] for item in batch]))

    return {
        "user_feats": user_feats,
        "item_feats": item_feats,
        "seq_feats": seq_feats,
        "seq_mask": seq_mask,
        "click_label": click_label,
        "conversion_label": conversion_label,
    }


def create_dataloader(
    data_path: str,
    config_path: str,
    batch_size: int = 1024,
    max_seq_len: int = 50,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """工厂方法：创建用于训练/评估的 DataLoader。"""
    dataset = CVRDataset(
        data_path=data_path,
        config_path=config_path,
        max_seq_len=max_seq_len,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        drop_last=False,
    )
