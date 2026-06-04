"""ESMM + NISE model for full-space CVR estimation.

Architecture
------------
- Shared feature processor (AME + N-ary + Sequence Transformer + Meta feats)
- CTR tower:  p(click | impression)        — trained on all samples
- CVR tower:  p(conversion | click)        — trained on clicked + NISE pseudo-labels
- CTCVR:      pCTR * pCVR                  — trained on all samples (ESMM key insight)

NISE (Negative Instance Synthesis with Ensemble):
  Unclicked samples have no CVR label.  We synthesise a pseudo-label from the
  model's own (or an ensemble's) CVR prediction, weighted by a confidence term.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from features import FeatureProcessor


# ---------------------------------------------------------------------------
# MLP Tower
# ---------------------------------------------------------------------------

class MLPTower(nn.Module):
    """Standard MLP with residual connections and LayerNorm."""

    def __init__(self, in_dim: int, hidden_dims: list[int], dropout: float = 0.2):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # [B, 1] logits


# ---------------------------------------------------------------------------
# NISE Pseudo-Label Generator
# ---------------------------------------------------------------------------

class NISEPseudoLabeler:
    """Generates pseudo CVR labels for unclicked samples.

    Uses a running EMA of the model's CVR predictions (or ensemble blending)
    to produce soft pseudo-labels.  Optionally blends with a prior estimate.
    """

    def __init__(self, ema_decay: float = 0.99, warmup_steps: int = 2000,
                 pseudo_weight: float = 0.3):
        self.ema_decay = ema_decay
        self.warmup_steps = warmup_steps
        self.pseudo_weight = pseudo_weight
        self.global_cvr_ema = 0.05  # prior
        self.step = 0

    def update_ema(self, cvr_preds: torch.Tensor):
        batch_mean = cvr_preds.detach().mean().item()
        self.global_cvr_ema = (
            self.ema_decay * self.global_cvr_ema
            + (1.0 - self.ema_decay) * batch_mean
        )
        self.step += 1

    def get_pseudo_labels(self, cvr_preds: torch.Tensor) -> torch.Tensor:
        """Return pseudo-labels for unclicked samples.

        Early in training we use the global EMA (prior).  After warmup we blend
        the model's own prediction with the EMA.
        """
        if self.step < self.warmup_steps:
            # Use global prior early on
            pseudo = torch.full_like(cvr_preds, self.global_cvr_ema)
        else:
            # Blend model prediction with EMA for stability
            pseudo = (
                self.pseudo_weight * self.global_cvr_ema
                + (1.0 - self.pseudo_weight) * cvr_preds.detach()
            )
        return pseudo

    def state_dict(self) -> dict:
        return {
            "ema_decay": self.ema_decay,
            "warmup_steps": self.warmup_steps,
            "pseudo_weight": self.pseudo_weight,
            "global_cvr_ema": self.global_cvr_ema,
            "step": self.step,
        }

    def load_state_dict(self, d: dict):
        self.ema_decay = d["ema_decay"]
        self.warmup_steps = d["warmup_steps"]
        self.pseudo_weight = d["pseudo_weight"]
        self.global_cvr_ema = d["global_cvr_ema"]
        self.step = d["step"]


# ---------------------------------------------------------------------------
# ESMM + NISE Model
# ---------------------------------------------------------------------------

class ESMM_NISE(nn.Module):
    """Entire-Space Multi-Task Model with NISE for CVR estimation.

    Parameters
    ----------
    feature_config : dict
        Keys: cat_cardinalities, num_n_features, seq_vocab_sizes.
    d_model : int
        Hidden dimension for the shared representation.
    ctr_hidden : list[int]
        Hidden dims for the CTR tower MLP.
    cvr_hidden : list[int]
        Hidden dims for the CVR tower MLP.
    """

    def __init__(self,
                 feature_config: dict,
                 d_model: int = 128,
                 ctr_hidden: list[int] | None = None,
                 cvr_hidden: list[int] | None = None,
                 dropout: float = 0.2):
        super().__init__()
        self.d_model = d_model
        ctr_hidden = ctr_hidden or [256, 128]
        cvr_hidden = cvr_hidden or [256, 128]

        # Shared feature processor
        self.feature_processor = FeatureProcessor(
            cat_cardinalities=feature_config.get("cat_cardinalities", []),
            num_n_features=feature_config.get("num_n_features", 0),
            seq_vocab_sizes=feature_config.get("seq_vocab_sizes", []),
            d_model=d_model,
            dropout=dropout,
        )

        # Shared bottom — deep interaction after feature fusion
        self.shared_bottom = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )

        # Task towers
        self.ctr_tower = MLPTower(d_model, ctr_hidden, dropout)
        self.cvr_tower = MLPTower(d_model, cvr_hidden, dropout)

        # NISE state
        self.nise_labeler = NISEPseudoLabeler()

    def forward(self, batch: dict) -> dict:
        """Forward pass returning CTR, CVR, and CTCVR logits."""
        cat = batch.get("cat", torch.empty(1, 0))
        num = batch.get("num", torch.empty(1, 0))
        seqs = batch.get("seqs", [])
        meta = batch.get("meta", torch.zeros(cat.shape[0], 2, device=cat.device))

        # Place tensors on the same device as cat
        if num.device != cat.device:
            num = num.to(cat.device)
        if meta.device != cat.device:
            meta = meta.to(cat.device)
        seqs = [s.to(cat.device) for s in seqs]

        # Feature processing → shared representation
        shared = self.feature_processor(cat, num, seqs, meta)  # [B, d_model]
        shared = self.shared_bottom(shared)

        # Task logits
        ctr_logit = self.ctr_tower(shared)       # [B, 1]
        cvr_logit = self.cvr_tower(shared)        # [B, 1]

        # ESMM: pCTCVR = pCTR * pCVR (in probability space)
        ctr_prob = torch.sigmoid(ctr_logit)
        cvr_prob = torch.sigmoid(cvr_logit)
        ctcvr_prob = ctr_prob * cvr_prob
        # Convert back to logit space for consistent loss computation
        eps = 1e-7
        ctcvr_prob_clamped = ctcvr_prob.clamp(eps, 1.0 - eps)
        ctcvr_logit = torch.log(ctcvr_prob_clamped / (1.0 - ctcvr_prob_clamped))

        return {
            "ctr_logit": ctr_logit,
            "cvr_logit": cvr_logit,
            "ctcvr_logit": ctcvr_logit,
            "ctr_prob": ctr_prob,
            "cvr_prob": cvr_prob,
            "ctcvr_prob": ctcvr_prob,
            "shared": shared,
        }

    def compute_loss(self, outputs: dict, batch: dict,
                     focal_gamma: float = 2.0,
                     nise_weight: float = 0.3) -> dict:
        """Compute the full ESMM + NISE loss.

        L_total = L_ctr + L_ctcvr + nise_weight * L_cvr_nise

        L_ctr:    BCE on ALL impressions (click label)
        L_ctcvr:  BCE on ALL impressions (conversion label = click * cvr)
        L_cvr_nise: Focal loss on clicked samples (real) + pseudo-label loss on unclicked
        """
        ctr_logit = outputs["ctr_logit"]
        cvr_logit = outputs["cvr_logit"]
        ctcvr_logit = outputs["ctcvr_logit"]

        label_ctr = batch["label_ctr"]        # [B, 1]
        label_cvr = batch["label_cvr"]        # [B, 1]  (NaN for unclicked)
        clicked = batch["clicked"]            # [B] bool

        device = ctr_logit.device
        label_ctr = label_ctr.to(device)
        label_cvr = label_cvr.to(device)
        clicked = clicked.to(device)

        # ---- L_ctr: Binary cross-entropy on all impressions ----
        # Use focal loss for imbalance robustness
        l_ctr = _focal_bce_loss(ctr_logit, label_ctr, gamma=focal_gamma)

        # ---- L_ctcvr: ESMM loss on all impressions ----
        # y_ctcvr = click * conversion. For unclicked: y_ctcvr = 0.
        label_ctcvr = label_ctr * torch.nan_to_num(label_cvr, nan=0.0)
        l_ctcvr = _focal_bce_loss(ctcvr_logit, label_ctcvr, gamma=focal_gamma)

        # ---- L_cvr_nise: CVR loss with NISE pseudo-labels ----
        clicked_mask = clicked.float().unsqueeze(-1)       # [B, 1]
        unclicked_mask = 1.0 - clicked_mask

        # Real CVR loss — ONLY on clicked samples (observed labels)
        if clicked_mask.sum() > 0:
            cvr_real_loss = _focal_bce_loss(
                cvr_logit[clicked],
                torch.nan_to_num(label_cvr, nan=0.0)[clicked],
                gamma=focal_gamma,
            )
        else:
            cvr_real_loss = torch.tensor(0.0, device=device)

        # Pseudo-label loss on unclicked samples
        cvr_prob = outputs["cvr_prob"]
        pseudo_labels = self.nise_labeler.get_pseudo_labels(cvr_prob)
        # Only apply on unclicked; detach pseudo-labels (they are soft targets)
        cvr_pseudo_loss = (
            F.binary_cross_entropy(cvr_prob, pseudo_labels.detach(), reduction="none")
            * unclicked_mask
        ).sum() / max(unclicked_mask.sum(), 1.0)

        l_cvr = cvr_real_loss + nise_weight * cvr_pseudo_loss

        # Update NISE EMA from clicked samples' CVR predictions
        if clicked_mask.sum() > 0:
            self.nise_labeler.update_ema(cvr_prob[clicked])

        # ---- Total ----
        loss = l_ctr + l_ctcvr + l_cvr

        return {
            "loss": loss,
            "l_ctr": l_ctr.item(),
            "l_ctcvr": l_ctcvr.item(),
            "l_cvr": l_cvr.item(),
            "l_cvr_real": cvr_real_loss.item() if isinstance(cvr_real_loss, torch.Tensor) else cvr_real_loss,
            "l_cvr_pseudo": cvr_pseudo_loss.item(),
        }

    def separate_param_groups(self):
        """Split parameters into sparse (embeddings — Adagrad) and dense (FFN etc. — AdamW)."""
        sparse, dense = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "embed" in name or "token_emb" in name:
                sparse.append(param)
            else:
                dense.append(param)
        return sparse, dense


# ---------------------------------------------------------------------------
# Focal Binary Cross-Entropy
# ---------------------------------------------------------------------------

def _focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor,
                    gamma: float = 2.0, alpha: float = 0.75) -> torch.Tensor:
    """Focal loss for binary classification — down-weights easy examples."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    prob = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, prob, 1.0 - prob)
    focal_weight = (1.0 - pt) ** gamma
    # Alpha balancing: alpha for positive class, (1-alpha) for negative
    alpha_weight = torch.where(targets > 0.5, alpha, 1.0 - alpha)
    loss = alpha_weight * focal_weight * bce
    return loss.mean()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_model(feature_config: dict, d_model: int = 128, **kwargs) -> ESMM_NISE:
    """Convenience factory for ESMM_NISE."""
    return ESMM_NISE(feature_config=feature_config, d_model=d_model, **kwargs)
