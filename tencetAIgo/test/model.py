"""
PCVRHyFormer: 基于 Hybrid Transformer 的 CVR 预估模型

核心设计思想：
  - 利用 ESMM 框架在全曝光空间中建模，缓解 SSB 和 DS 问题
  - RoPE 旋转位置编码提升序列位置感知能力
  - 混合序列处理 (self-attn + cross-attn) 深度融合用户行为与商品特征
  - 增强特征交叉层 (DCN-V2) 捕获 user_int_feats 与 item_int_feats 的高阶交互
  - Focal Loss 缓解假阴性样本 (FNS) 问题
"""
import os
import math
import json
from typing import Dict, Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Rotary Positional Embedding (RoPE)
# ============================================================================

class RotaryPositionalEmbedding(nn.Module):
    """RoPE: 旋转位置编码，使 attention 能感知序列中的相对位置。"""

    def __init__(self, dim: int, max_seq_len: int = 512, base: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, dim)
        Returns:
            cos, sin: 各 (1, seq_len, dim) 用于 apply_rotary_pos_emb
        """
        seq_len = x.shape[1]
        t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, dim)
        return emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """将张量后半部分取反并与前半部分交换。"""
    x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """对 query 和 key 应用 RoPE。"""
    cos = cos.unsqueeze(0)  # (1, 1, seq_len, dim)
    sin = sin.unsqueeze(0)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# ============================================================================
# Token Mixer (ns_tokenizer_type support)
# ============================================================================

class TokenMixer(nn.Module):
    """特征 Token 混合器，支持 rankmixer 和 group 两种模式。"""

    def __init__(self, d_model: int, mode: str = "rankmixer"):
        super().__init__()
        self.mode = mode
        if mode == "rankmixer":
            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_model * 4),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(d_model * 4, d_model),
            )
            self.norm = nn.LayerNorm(d_model)
        else:
            self.proj = nn.Linear(d_model, d_model)
            self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "rankmixer":
            return self.norm(x + self.mlp(x))
        return self.norm(x + self.proj(x))


# ============================================================================
# 特征嵌入层
# ============================================================================

class FeatureGroupEmbedding(nn.Module):
    """单个特征组的嵌入层：对组内每个特征做 Embedding 后融合。"""

    def __init__(self, vocab_sizes: List[int], dim: int, d_model: int,
                 dropout: float = 0.1):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(vs, dim, padding_idx=0) for vs in vocab_sizes
        ])
        self.n_features = len(vocab_sizes)
        combined_dim = self.n_features * dim
        self.proj = nn.Sequential(
            nn.Linear(combined_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, n_features) int tensor
        Returns:
            (B, d_model)
        """
        embs = []
        for i, emb_layer in enumerate(self.embeddings):
            embs.append(emb_layer(x[:, i]))  # (B, dim)
        combined = torch.cat(embs, dim=-1)  # (B, n_features * dim)
        return self.proj(combined)


class FeatureEmbedding(nn.Module):
    """整体特征嵌入模块：处理所有特征组 (user / item / sequence)。"""

    def __init__(self, feature_groups: Dict, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.group_embeddings = nn.ModuleDict()
        self.group_names = {}

        for group_name, group_cfg in feature_groups.items():
            self.group_embeddings[group_name] = FeatureGroupEmbedding(
                vocab_sizes=group_cfg["vocab_sizes"],
                dim=group_cfg["dim"],
                d_model=d_model,
                dropout=dropout,
            )
            self.group_names[group_name] = group_cfg["features"]

    def forward(self, feats: Dict[str, torch.Tensor],
                group_ids: List[str]) -> torch.Tensor:
        """
        Args:
            feats: {group_name: (B, n_features)} or {(B, seq_len, n_features)} for seq
            group_ids: 要嵌入的组名列表
        Returns:
            (B, len(group_ids), d_model) or (B, seq_len, len(group_ids), d_model) for seq
        """
        outputs = []
        for gid in group_ids:
            out = self.group_embeddings[gid](feats[gid])
            outputs.append(out)
        return torch.stack(outputs, dim=1)  # (B, n_groups, d_model)


# ============================================================================
# Multi-Head Self-Attention with RoPE
# ============================================================================

class MultiHeadSelfAttention(nn.Module):
    """带 RoPE 的多头自注意力层。"""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
        cos: Optional[torch.Tensor] = None, sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, D = x.shape
        H, d = self.n_heads, self.d_head

        q = self.q_proj(x).view(B, S, H, d).permute(0, 2, 1, 3)  # (B, H, S, d)
        k = self.k_proj(x).view(B, S, H, d).permute(0, 2, 1, 3)
        v = self.v_proj(x).view(B, S, H, d).permute(0, 2, 1, 3)

        if cos is not None and sin is not None:
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        scale = math.sqrt(d)
        attn = (q @ k.transpose(-2, -1)) / scale  # (B, H, S, S)

        if mask is not None:
            # mask: (B, S) → (B, 1, 1, S)
            attn_mask = mask.unsqueeze(1).unsqueeze(2)
            attn = attn.masked_fill(attn_mask == 0, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = attn @ v  # (B, H, S, d)
        out = out.permute(0, 2, 1, 3).contiguous().view(B, S, D)
        return self.out_proj(out)


class CrossAttention(nn.Module):
    """Cross-Attention: sequence (query) attends to item features (key/value)。"""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, seq_emb: torch.Tensor, item_emb: torch.Tensor,
                seq_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, S, D = seq_emb.shape
        H, d = self.n_heads, self.d_head

        # item_emb: (B, D) → (B, 1, D) 作为 key/value
        item_kv = item_emb.unsqueeze(1)  # (B, 1, D)

        q = self.q_proj(seq_emb).view(B, S, H, d).permute(0, 2, 1, 3)  # (B, H, S, d)
        k = self.k_proj(item_kv).view(B, 1, H, d).permute(0, 2, 1, 3)  # (B, H, 1, d)
        v = self.v_proj(item_kv).view(B, 1, H, d).permute(0, 2, 1, 3)

        scale = math.sqrt(d)
        attn = (q @ k.transpose(-2, -1)) / scale  # (B, H, S, 1)

        if seq_mask is not None:
            attn_mask = seq_mask.unsqueeze(1).unsqueeze(-1)
            attn = attn.masked_fill(attn_mask == 0, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        out = attn @ v  # (B, H, S, d)
        out = out.permute(0, 2, 1, 3).contiguous().view(B, S, D)
        return self.norm(seq_emb + self.dropout(self.out_proj(out)))


# ============================================================================
# Sequence Encoder
# ============================================================================

class TransformerEncoderLayer(nn.Module):
    """单层 Transformer Encoder: Self-Attn + FFN，集成 RoPE。"""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                cos: Optional[torch.Tensor] = None,
                sin: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.norm1(x + self.self_attn(x, mask, cos, sin))
        x = self.norm2(x + self.ffn(x))
        return x


class HybridSequenceEncoder(nn.Module):
    """混合序列编码器：Self-Attention (RoPE) + Cross-Attention (item)"""

    def __init__(self, d_model: int, n_heads: int, n_layers: int,
                 dropout: float = 0.1):
        super().__init__()
        self.rope = RotaryPositionalEmbedding(d_model // n_heads)
        self.self_attn_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, dropout)
            for _ in range(n_layers)
        ])
        self.cross_attn = CrossAttention(d_model, n_heads, dropout)

    def forward(self, seq_emb: torch.Tensor, item_emb: torch.Tensor,
                seq_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        cos, sin = self.rope(seq_emb)
        x = seq_emb
        for layer in self.self_attn_layers:
            x = layer(x, seq_mask, cos, sin)
        x = self.cross_attn(x, item_emb, seq_mask)
        return x


# ============================================================================
# Attention Pooling
# ============================================================================

class AttentionPooling(nn.Module):
    """基于注意力的序列池化，将变长序列压缩为固定向量。"""

    def __init__(self, d_model: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, seq_emb: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            seq_emb: (B, seq_len, d_model)
            mask:    (B, seq_len) 1=valid, 0=pad
        Returns:
            (B, d_model)
        """
        scores = self.attn(seq_emb).squeeze(-1)  # (B, seq_len)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (B, seq_len, 1)
        return (seq_emb * weights).sum(dim=1)  # (B, d_model)


# ============================================================================
# 特征交叉层 (DCN-V2 style Cross Network)
# ============================================================================

class DCNCrossLayer(nn.Module):
    """DCN-V2 交叉层：x_{l+1} = x_0 ⊙ (W_l * x_l + b_l) + x_l"""

    def __init__(self, input_dim: int):
        super().__init__()
        self.linear_w = nn.Linear(input_dim, input_dim)
        self.linear_b = nn.Linear(input_dim, 1, bias=False)

    def forward(self, x: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        return x0 * (self.linear_w(x) + self.linear_b(x)) + x


class FeatureInteraction(nn.Module):
    """DCN-V2 特征交叉：显式特征交互 (Cross Network) + 隐式高阶交互 (DNN)。"""

    def __init__(self, input_dim: int, d_model: int, n_cross_layers: int = 3,
                 dnn_hidden: List[int] = None, dropout: float = 0.1):
        super().__init__()
        if dnn_hidden is None:
            dnn_hidden = [256, 128]

        # Cross Network
        self.cross_layers = nn.ModuleList([
            DCNCrossLayer(input_dim) for _ in range(n_cross_layers)
        ])

        # Deep Network
        dnn_layers = []
        prev_dim = input_dim
        for h_dim in dnn_hidden:
            dnn_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        self.dnn = nn.Sequential(*dnn_layers)

        # Fusion projection
        self.proj = nn.Linear(input_dim + dnn_hidden[-1], d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, user_emb: torch.Tensor, item_emb: torch.Tensor) -> torch.Tensor:
        x0 = torch.cat([user_emb, item_emb], dim=-1)  # (B, 2*d_model)

        # Cross Network
        x_cross = x0
        for layer in self.cross_layers:
            x_cross = layer(x_cross, x0)

        # Deep Network
        x_dnn = self.dnn(x0)

        # Combine
        x_out = torch.cat([x_cross, x_dnn], dim=-1)
        return self.norm(self.dropout(self.proj(x_out)))


# ============================================================================
# Task Tower
# ============================================================================

class TaskTower(nn.Module):
    """任务专用 MLP Tower (CTR / CVR)。"""

    def __init__(self, d_model: int, hidden_units: List[int] = None,
                 dropout: float = 0.1):
        super().__init__()
        if hidden_units is None:
            hidden_units = [64, 32]
        layers = []
        prev = d_model
        for hu in hidden_units:
            layers.extend([
                nn.Linear(prev, hu),
                nn.ReLU(),
                nn.BatchNorm1d(hu),
                nn.Dropout(dropout),
            ])
            prev = hu
        layers.append(nn.Linear(prev, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


# ============================================================================
# PCVRHyFormer - 主模型 (ESMM 框架)
# ============================================================================

class PCVRHyFormer(nn.Module):
    """
    PCVRHyFormer: 基于 Hybrid Transformer 的 CVR 预估模型

    ESMM 框架:
      - CTR  Tower: 在全部曝光样本上训练 pCTR
      - CVR  Tower: 在点击样本上训练 pCVR
      - CTCVR output: pCTR * pCVR，在全部曝光样本上训练

    通过全空间建模缓解 SSB，通过多任务学习缓解 DS。
    """

    def __init__(self, config_path: str = None, config: Dict = None):
        super().__init__()
        if config is None and config_path is not None:
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
        elif config is None:
            raise ValueError("Either config_path or config must be provided.")

        self.config = config
        feature_groups = config["feature_groups"]
        d_model = config["d_model"]
        n_heads = config["n_heads"]
        n_layers = config["n_transformer_layers"]
        dropout = config.get("dropout", 0.1)

        # 特征分类 (user / item / sequence)
        self.user_groups = [k for k in feature_groups if k.startswith("U")]
        self.item_groups = [k for k in feature_groups if k.startswith("I")]
        self.seq_groups  = [k for k in feature_groups if k.startswith("S")]

        # 嵌入层
        self.feature_embedding = FeatureEmbedding(feature_groups, d_model, dropout)

        # 用户/商品特征 Token Mixer
        tokenizer_mode = os.environ.get("ns_tokenizer_type", "rankmixer")
        self.user_mixer = TokenMixer(d_model, mode=tokenizer_mode)
        self.item_mixer = TokenMixer(d_model, mode=tokenizer_mode)

        # 序列编码器
        self.sequence_encoder = HybridSequenceEncoder(
            d_model, n_heads, n_layers, dropout
        )

        # 注意力池化
        self.seq_pooling = AttentionPooling(d_model)

        # 特征交叉 (DCN-V2)
        self.feature_interaction = FeatureInteraction(
            input_dim=d_model * 2, d_model=d_model,
            n_cross_layers=3, dropout=dropout
        )

        # 共享表示融合
        self.shared_fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

        # 任务塔
        self.ctr_tower = TaskTower(d_model, hidden_units=[64, 32], dropout=dropout)
        self.cvr_tower = TaskTower(d_model, hidden_units=[64, 32], dropout=dropout)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.02)

    def forward(
        self,
        user_feats: Dict[str, torch.Tensor],
        item_feats: Dict[str, torch.Tensor],
        seq_feats: Dict[str, torch.Tensor],
        seq_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            user_feats: {group_name: (B, n_features)}
            item_feats: {group_name: (B, n_features)}
            seq_feats:  {group_name: (B, seq_len, n_features)}
            seq_mask:   (B, seq_len) 1=valid, 0=pad
        Returns:
            {'ctr': (B,1), 'cvr': (B,1), 'ctcvr': (B,1)}
        """
        # 1. 特征嵌入
        user_emb = self.feature_embedding(user_feats, self.user_groups)
        item_emb = self.feature_embedding(item_feats, self.item_groups)
        seq_emb = self.feature_embedding(seq_feats, self.seq_groups)

        # user_emb/item_emb: (B, n_groups, d_model) → pool to (B, d_model)
        user_emb = user_emb.sum(dim=1)
        item_emb = item_emb.sum(dim=1)

        # seq_emb: (B, n_groups, seq_len, d_model) → (B, seq_len, d_model)
        seq_emb = seq_emb.sum(dim=1)

        # 2. Token Mixer
        user_emb = self.user_mixer(user_emb)
        item_emb = self.item_mixer(item_emb)

        # 3. 混合序列编码 (Self-Attn with RoPE + Cross-Attn with item)
        seq_encoded = self.sequence_encoder(seq_emb, item_emb, seq_mask)

        # 4. 序列池化
        seq_pooled = self.seq_pooling(seq_encoded, seq_mask)

        # 5. 特征交叉 (user × item)
        cross_feat = self.feature_interaction(user_emb, item_emb)

        # 6. 共享表示: 融合 [cross_feat | seq_pooled] → shared
        shared = self.shared_fusion(torch.cat([cross_feat, seq_pooled], dim=-1))

        # 7. 任务塔预测
        p_ctr_logit = self.ctr_tower(shared)
        p_cvr_logit = self.cvr_tower(shared)

        # 8. ESMM: CTCVR = CTR * CVR
        p_ctr = torch.sigmoid(p_ctr_logit)
        p_cvr = torch.sigmoid(p_cvr_logit)
        p_ctcvr = p_ctr * p_cvr

        return {
            "ctr_logit": p_ctr_logit,
            "cvr_logit": p_cvr_logit,
            "ctr": p_ctr,
            "cvr": p_cvr,
            "ctcvr": p_ctcvr,
        }
