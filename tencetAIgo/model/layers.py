"""HyFormer layers: RoPE, SwiGLU, Top-K attention, LongerEncoder."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Rotary Position Embedding (RoPE)
# ---------------------------------------------------------------------------

class RoPE(nn.Module):
    """Rotary Position Embedding — encodes position into attention via rotation.

    Applied to queries and keys before attention.  Supports a max sequence
    length and an optional `offset` for batched prefix / chunked inference.
    """

    def __init__(self, dim: int, max_len: int = 4096, theta: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_len = max_len
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, freqs)  # [max_len, dim//2]
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """x: [B, H, L, D_head] or [B, L, D] — applies rotary embedding in-place style."""
        seq_len = x.shape[-2]
        cos = self.cos_cached[offset: offset + seq_len].unsqueeze(0).unsqueeze(0)  # [1,1,L,D/2]
        sin = self.sin_cached[offset: offset + seq_len].unsqueeze(0).unsqueeze(0)

        x_rot = x[..., 0::2]  # even indices
        x_pass = x[..., 1::2]  # odd indices

        # Rotate:  (x0 + i*x1) * (cos + i*sin) = (x0*cos - x1*sin) + i*(x0*sin + x1*cos)
        x_out_even = x_rot * cos - x_pass * sin
        x_out_odd = x_rot * sin + x_pass * cos

        out = torch.stack([x_out_even, x_out_odd], dim=-1).flatten(-2)
        return out


# ---------------------------------------------------------------------------
# SwiGLU activation
# ---------------------------------------------------------------------------

class SwiGLU(nn.Module):
    """SwiGLU feed-forward block:  out = (x·W₁ ⊙ SiLU(x·W₂)) · W₃"""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.w1(x))
        up = self.w2(x)
        return self.dropout(self.w3(gate * up))


# ---------------------------------------------------------------------------
# Multi-Head Attention with RoPE + optional Top-K
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with RoPE and optional Top-K sparsification."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1,
                 use_topk: bool = False, top_k: int = 64):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.top_k = top_k
        self.use_topk = use_topk

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.rope = RoPE(self.head_dim)

    def _reshape(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, L, D_head]

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, _ = x.shape
        q = self._reshape(self.q_proj(x))
        k = self._reshape(self.k_proj(x))
        v = self._reshape(self.v_proj(x))

        # Apply RoPE to q, k
        q = self.rope(q)
        k = self.rope(k)

        scale = math.sqrt(self.head_dim)

        if self.use_topk and L > self.top_k:
            # Top-K sparse attention for long sequences
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) / scale  # [B, H, L, L]

            if mask is not None:
                attn_scores = attn_scores.masked_fill(~mask.unsqueeze(1).unsqueeze(1), float("-inf"))

            tk = min(self.top_k, L)
            topk_vals, topk_idx = torch.topk(attn_scores, k=tk, dim=-1)  # [B, H, L, K]
            attn_weights = F.softmax(topk_vals, dim=-1)
            attn_weights = attn_weights.nan_to_num(0.0)
            attn_weights = self.dropout(attn_weights)

            # Gather values for selected keys
            v_gathered = torch.gather(
                v.unsqueeze(3).expand(-1, -1, -1, L, -1),
                3,
                topk_idx.unsqueeze(-1).expand(-1, -1, -1, -1, self.head_dim),
            )
            out = torch.matmul(attn_weights.unsqueeze(-2), v_gathered).squeeze(-2)
        else:
            # Standard scaled dot-product attention
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) / scale

            if mask is not None:
                attn_scores = attn_scores.masked_fill(~mask.unsqueeze(1).unsqueeze(1), float("-inf"))

            attn_weights = F.softmax(attn_scores, dim=-1)
            attn_weights = attn_weights.nan_to_num(0.0)
            attn_weights = self.dropout(attn_weights)
            out = torch.matmul(attn_weights, v)

        # Reassemble heads
        out = out.transpose(1, 2).contiguous().view(B, L, self.dim)
        return self.out_proj(out)


# ---------------------------------------------------------------------------
# Transformer Encoder Layer (with pre-LN, RoPE, SwiGLU)
# ---------------------------------------------------------------------------

class TransformerEncoderLayer(nn.Module):
    """Single transformer encoder block with pre-LayerNorm, RoPE attention, SwiGLU FFN."""

    def __init__(self, dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1,
                 use_topk: bool = False, top_k: int = 64):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, dropout, use_topk, top_k)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = SwiGLU(dim, ff_dim, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.norm1(x), mask))
        x = x + self.ffn(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# HyFormer — hybrid transformer backbone
# ---------------------------------------------------------------------------

class HyFormer(nn.Module):
    """Hybrid Transformer backbone with LongerEncoder support.

    Early layers use standard full attention; deeper layers (beyond
    `topk_start_layer`) switch to Top-K sparse attention.
    """

    def __init__(self, dim: int, num_heads: int = 8, num_layers: int = 4,
                 ff_dim: int = 512, dropout: float = 0.1,
                 topk_start_layer: int | None = None, top_k: int = 64):
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        self.topk_start_layer = topk_start_layer if topk_start_layer is not None else num_layers  # default: no top-K

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            use_topk = i >= self.topk_start_layer
            self.layers.append(
                TransformerEncoderLayer(dim, num_heads, ff_dim, dropout, use_topk, top_k)
            )

        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask)
        return self.final_norm(x)


# ---------------------------------------------------------------------------
# LongerEncoder — explicit Top-K wrapper for very long sequences
# ---------------------------------------------------------------------------

class LongerEncoder(nn.Module):
    """Processes ultra-long sequences by selecting Top-K salient positions
    from an initial full-attention pass, then attending only on those."""

    def __init__(self, dim: int, num_heads: int = 8, num_layers: int = 2,
                 ff_dim: int = 512, top_k: int = 64, dropout: float = 0.1):
        super().__init__()
        self.top_k = top_k
        self.dim = dim
        # Lightweight scoring for position salience
        self.salience = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, 1),
        )
        self.encoder = HyFormer(dim, num_heads, num_layers, ff_dim, dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        if L <= self.top_k:
            return self.encoder(x, mask)

        # Score each position for salience
        scores = self.salience(x).squeeze(-1)  # [B, L]
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))

        tk = min(self.top_k, L)
        _, idx = torch.topk(scores, k=tk, dim=-1)  # [B, K]

        # Gather top-K positions
        idx_exp = idx.unsqueeze(-1).expand(-1, -1, D)
        x_compressed = torch.gather(x, 1, idx_exp)  # [B, K, D]

        # Build truncated mask
        if mask is not None:
            mask_compressed = torch.gather(mask.float(), 1, idx)
        else:
            mask_compressed = None

        return self.encoder(x_compressed, mask_compressed)
