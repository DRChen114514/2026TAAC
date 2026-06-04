"""Feature engineering: N-ary encoding, AME, sequence textification, meta-features."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from layers import HyFormer, LongerEncoder


# ---------------------------------------------------------------------------
# N-ary (Multi-base) Numerical Encoding
# ---------------------------------------------------------------------------

class NaryEncoder(nn.Module):
    """Encode numerical features in base-N to preserve ordinal relationships.

    A value v is decomposed into digits in base `base`:
        v = d_0 * base^0 + d_1 * base^1 + ... + d_{K-1} * base^{K-1}
    Each digit gets its own embedding, then all digit embeddings are summed.
    """

    def __init__(self, dim: int = 16, base: int = 5, max_digits: int = 4):
        super().__init__()
        self.dim = dim
        self.base = base
        self.max_digits = max_digits
        # base possible digit values (0..base-1) plus 1 for padding/masking
        self.embed = nn.Embedding(base + 1, dim, padding_idx=base)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, Nf] float values in [0, 1] — returns [B, Nf, dim]"""
        B, Nf = x.shape
        device = x.device

        # Scale to [0, base^max_digits - 1]
        max_val = self.base ** self.max_digits - 1
        x_scaled = (x * max_val).long().clamp(0, max_val)

        # Decompose into base-N digits
        digits = []
        remaining = x_scaled
        for _ in range(self.max_digits):
            digits.append(remaining % self.base)
            remaining = remaining // self.base
        # digits: list of [B, Nf], shape of each: [B, Nf]
        digits = torch.stack(digits, dim=2)  # [B, Nf, K]

        # Embed each digit and sum
        embeds = self.embed(digits)  # [B, Nf, K, dim]
        out = embeds.sum(dim=2)  # [B, Nf, dim]
        return out


# ---------------------------------------------------------------------------
# Asymmetric Multi-Embedding (AME)
# ---------------------------------------------------------------------------

class AME(nn.Module):
    """Asymmetric Multi-Embedding: assigns embedding dimensions per feature
    based on cardinality to prevent dimension collapse.

    Low-cardinality features get larger dims; high-cardinality get smaller dims.
      dim_i = d_min + (d_max - d_min) * (1 - log(c_i) / log(C_max)) ^ gamma
    """

    def __init__(self, cardinalities: list[int], d_min: int = 4, d_max: int = 64,
                 gamma: float = 1.5, padding_idx: int = 0):
        super().__init__()
        self.n_features = len(cardinalities)
        self.embed_dims = []
        # Reference cardinality: use a theoretical maximum well above the
        # observed range so typical features get moderate embedding dims.
        C_obs = max(cardinalities) if cardinalities else 100
        C_ref = max(C_obs * 20, 100_000)
        log_C_ref = math.log(C_ref)

        self.embeddings = nn.ModuleList()
        self.output_dim = 0
        for ci in cardinalities:
            if ci <= 1:
                dim_i = d_min
            else:
                ratio = math.log(ci) / log_C_ref
                dim_i = int(d_min + (d_max - d_min) * ((1.0 - ratio) ** gamma))
                dim_i = max(d_min, min(d_max, dim_i))
            self.embed_dims.append(dim_i)
            self.output_dim += dim_i
            self.embeddings.append(nn.Embedding(ci + 1, dim_i, padding_idx=padding_idx))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C] categorical indices — returns [B, C, total_dim] where total_dim varies per feature.

        Since dimensions differ, we do NOT concatenate per-feature dims but return
        a list of embeddings and a single summed/projected vector downstream.
        """
        B = x.shape[0]
        outs = []
        for i, emb in enumerate(self.embeddings):
            feat_i = x[:, i]  # [B]
            emb_i = emb(feat_i)  # [B, dim_i]
            outs.append(emb_i)
        # Pad each to d_max for batched processing
        d_max = max(self.embed_dims)
        padded = []
        masks = []
        for i, (o, d) in enumerate(zip(outs, self.embed_dims)):
            if d < d_max:
                pad = torch.zeros(B, d_max - d, device=o.device, dtype=o.dtype)
                o_padded = torch.cat([o, pad], dim=-1)
                mask = torch.cat([
                    torch.ones(B, d, device=o.device),
                    torch.zeros(B, d_max - d, device=o.device),
                ], dim=-1)
            else:
                o_padded = o
                mask = torch.ones(B, d, device=o.device)
            padded.append(o_padded.unsqueeze(1))
            masks.append(mask.unsqueeze(1))

        padded = torch.cat(padded, dim=1)  # [B, C, d_max]
        masks = torch.cat(masks, dim=1)  # [B, C, d_max]
        return padded, masks


# ---------------------------------------------------------------------------
# Sequence Textification
# ---------------------------------------------------------------------------

class SequenceTextualizer(nn.Module):
    """Treats click-ID sequences as NLP sentences: token embedding + HyFormer.

    Each sequence domain gets its own embedding table and optional
    domain-specific transformer encoder.
    """

    def __init__(self, vocab_sizes: list[int], d_model: int = 128,
                 num_heads: int = 4, num_layers: int = 2,
                 use_longer_encoder: bool = False, top_k: int = 64,
                 dropout: float = 0.1, padding_idx: int = 0):
        super().__init__()
        self.n_domains = len(vocab_sizes)
        self.d_model = d_model

        # Per-domain token embeddings
        self.token_embeds = nn.ModuleList([
            nn.Embedding(vs + 1, d_model, padding_idx=padding_idx)
            for vs in vocab_sizes
        ])

        # Shared transformer or per-domain — using shared with domain adapters
        self.transformer = HyFormer(
            d_model, num_heads, num_layers, d_model * 4, dropout
        ) if not use_longer_encoder else LongerEncoder(
            d_model, num_heads, num_layers, d_model * 4, top_k, dropout
        )

        # Per-domain attention pooling projections
        self.attn_pool = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_model // 4), nn.Tanh(), nn.Linear(d_model // 4, 1))
            for _ in range(self.n_domains)
        ])

    def forward(self, seqs: list[torch.Tensor]) -> torch.Tensor:
        """seqs: list of [B, L_d] tensors (one per domain) — returns [B, n_domains * d_model]"""
        domain_reprs = []
        for d, seq in enumerate(seqs):
            if seq.shape[1] == 0:
                # Empty domain — use zero representation
                domain_reprs.append(torch.zeros(seq.shape[0], self.d_model, device=seq.device))
                continue

            # Build padding mask
            mask = (seq != 0)  # [B, L]

            # Token embeddings
            x = self.token_embeds[d](seq)  # [B, L, d_model]

            # Transformer encode
            x = self.transformer(x, mask)  # [B, L, d_model]

            # Attention pooling over sequence positions
            scores = self.attn_pool[d](x)  # [B, L, 1]
            scores = scores.masked_fill(~mask.unsqueeze(-1), float("-inf"))
            weights = F.softmax(scores, dim=1).nan_to_num(0.0)  # [B, L, 1]
            domain_vec = (x * weights).sum(dim=1)  # [B, d_model]
            domain_reprs.append(domain_vec)

        return torch.cat(domain_reprs, dim=-1)  # [B, n_domains * d_model]


# ---------------------------------------------------------------------------
# Meta-Feature Predictor (LightGBM-backed age/gender estimation)
# ---------------------------------------------------------------------------

class MetaFeaturePredictor:
    """Lightweight LightGBM model to predict age+gender joint distribution,
    producing strong prior features for the main model.

    In production this is trained offline; the predicted probs are injected
    as meta_features in the dataset.  This class provides the training &
    inference interface so the full pipeline is self-contained.
    """

    def __init__(self, num_leaves: int = 31, learning_rate: float = 0.05,
                 n_estimators: int = 200, early_stopping_rounds: int = 20):
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.early_stopping_rounds = early_stopping_rounds
        self.models = {}  # target_name -> trained LGB model

    def fit(self, X: np.ndarray, y_age: np.ndarray, y_gender: np.ndarray,
            X_val: np.ndarray | None = None,
            y_age_val: np.ndarray | None = None,
            y_gender_val: np.ndarray | None = None):
        """Train two classifiers: age bucket and gender."""
        try:
            import lightgbm as lgb
        except ImportError:
            print("[MetaFeaturePredictor] lightgbm not installed — skipping fit")
            return

        for name, y, y_val in [
            ("age", y_age, y_age_val),
            ("gender", y_gender, y_gender_val),
        ]:
            if y_val is not None:
                callbacks = [lgb.early_stopping(self.early_stopping_rounds), lgb.log_evaluation(0)]
                model = lgb.LGBMClassifier(
                    num_leaves=self.num_leaves,
                    learning_rate=self.learning_rate,
                    n_estimators=self.n_estimators,
                    verbosity=-1,
                )
                model.fit(X, y, eval_set=[(X_val, y_val)], callbacks=callbacks)
            else:
                model = lgb.LGBMClassifier(
                    num_leaves=self.num_leaves,
                    learning_rate=self.learning_rate,
                    n_estimators=self.n_estimators,
                    verbosity=-1,
                )
                model.fit(X, y)
            self.models[name] = model

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns [N, 2] array with age_prob and gender_prob."""
        results = []
        for name in ["age", "gender"]:
            if name in self.models:
                proba = self.models[name].predict_proba(X)
                # For multi-class, take max probability as confidence
                if proba.shape[1] > 2:
                    proba = proba.max(axis=1, keepdims=True)
                else:
                    proba = proba[:, 1:2]  # positive-class probability
            else:
                proba = np.zeros((X.shape[0], 1), dtype=np.float32)
            results.append(proba)
        return np.concatenate(results, axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# Feature Processor — orchestrates all feature transformations
# ---------------------------------------------------------------------------

class FeatureProcessor(nn.Module):
    """Unified feature processing pipeline for the 117-feature specification."""

    def __init__(self,
                 cat_cardinalities: list[int],   # per-categorical-feature vocabulary sizes
                 num_n_features: int,            # number of numerical features
                 seq_vocab_sizes: list[int],     # per-domain sequence vocabulary sizes
                 d_model: int = 128,
                 nary_base: int = 5,
                 nary_max_digits: int = 4,
                 ame_d_min: int = 4,
                 ame_d_max: int = 64,
                 seq_num_heads: int = 4,
                 seq_num_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_cat = len(cat_cardinalities)
        self.n_num = num_n_features
        self.n_seq = len(seq_vocab_sizes)

        # Categorical: AME
        if cat_cardinalities:
            self.ame = AME(cat_cardinalities, d_min=ame_d_min, d_max=ame_d_max)
            # Use the AME's actual summed output dim, not d_max * count
            ame_total_dim = sum(self.ame.embed_dims)
            self.ame_proj = nn.Linear(ame_total_dim, d_model)
        else:
            self.ame = None
            self.ame_proj = None

        # Numerical: N-ary encoding
        if num_n_features > 0:
            self.nary = NaryEncoder(dim=16, base=nary_base, max_digits=nary_max_digits)
            self.nary_proj = nn.Linear(16 * num_n_features, d_model)
        else:
            self.nary = None
            self.nary_proj = None

        # Sequence: textualization via HyFormer
        if seq_vocab_sizes:
            self.seq_textualizer = SequenceTextualizer(
                seq_vocab_sizes, d_model=d_model,
                num_heads=seq_num_heads, num_layers=seq_num_layers,
                dropout=dropout,
            )
            self.seq_proj = nn.Linear(len(seq_vocab_sizes) * d_model, d_model)
        else:
            self.seq_textualizer = None
            self.seq_proj = None

        # Meta-feature projection
        self.meta_proj = nn.Linear(2, d_model)  # age_prob + gender_prob

        # Fusion: combine all modalities into one vector
        n_sources = sum([
            1 if self.ame else 0,
            1 if self.nary else 0,
            1 if self.seq_textualizer else 0,
            1,  # meta
        ])
        self.fusion = nn.Sequential(
            nn.Linear(d_model * n_sources, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, cat: torch.Tensor, num: torch.Tensor,
                seqs: list[torch.Tensor], meta: torch.Tensor) -> torch.Tensor:
        """Returns unified feature representation [B, d_model]."""
        parts = []

        if self.ame is not None and cat.shape[1] > 0:
            ame_out, ame_mask = self.ame(cat)  # [B, C, d_max], [B, C, d_max]
            ame_flat = ame_out.view(cat.shape[0], -1)  # [B, C * d_max]
            parts.append(self.ame_proj(ame_flat))

        if self.nary is not None and num.shape[1] > 0:
            nary_out = self.nary(num)  # [B, Nf, 16]
            nary_flat = nary_out.view(num.shape[0], -1)
            parts.append(self.nary_proj(nary_flat))

        if self.seq_textualizer is not None and len(seqs) > 0:
            seq_out = self.seq_textualizer(seqs)  # [B, n_seq * d_model]
            parts.append(self.seq_proj(seq_out))

        # Meta features are always present (default to zeros if missing)
        meta_out = self.meta_proj(meta)  # [B, d_model]
        parts.append(meta_out)

        fused = torch.cat(parts, dim=-1)  # [B, n_sources * d_model]
        return self.fusion(fused)


# ---------------------------------------------------------------------------
# Feature config builder — maps dataset structure to model config
# ---------------------------------------------------------------------------

def build_feature_config(data_sample: dict) -> dict:
    """Infer feature config from a data sample dict."""
    config = {
        "cat_cardinalities": [],
        "num_n_features": 0,
        "seq_vocab_sizes": [],
    }

    if "cat_features" in data_sample:
        cat = data_sample["cat_features"]
        config["num_n_features_cat"] = cat.shape[1] if isinstance(cat, np.ndarray) else len(cat)
        # Estimate cardinalities
        config["cat_cardinalities"] = [100] * config["num_n_features_cat"]

    if "num_features" in data_sample:
        num = data_sample["num_features"]
        config["num_n_features"] = num.shape[1] if isinstance(num, np.ndarray) else len(num)

    if "seq_features" in data_sample:
        seqs = data_sample["seq_features"]
        n_seqs = len(seqs) if isinstance(seqs, list) else seqs.shape[0]
        config["n_seq_domains"] = n_seqs
        config["seq_vocab_sizes"] = [500] * n_seqs

    return config
