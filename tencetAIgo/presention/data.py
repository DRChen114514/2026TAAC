# 安装所需库（如果尚未安装）
# pip install datasets pandas

from datasets import load_dataset
import pandas as pd

# 1. 加载数据集（会自动下载并缓存到 ~/.cache/huggingface/datasets/）
dataset = load_dataset("TAAC2026/data_sample_1000", split="train")  # 根据实际 split 名称调整

# 2. 转换为 pandas DataFrame
df = dataset.to_pandas()

# 3. 保存为 CSV 文件
df.to_csv("demo_1000.csv", index=False)
print("已保存为 demo_1000.csv")