"""
Pretraining losses for Pert2Mol encoder pretraining.

Two losses:
  1. supervised_contrastive_loss  — SupCon over drug labels (RNA encoder)
  2. soft_cross_modal_loss        — label-softened InfoNCE for pseudo-paired
                                    (RNA, image) pairs (both encoders)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Loss 1: Supervised Contrastive Loss (SupCon)
# ---------------------------------------------------------------------------

class SupervisedContrastiveLoss(nn.Module):
    """
    Supervised Contrastive Loss (Khosla et al., 2020).

    Positives: all samples in the batch sharing the same label.
    Negatives: all other samples in the batch.

    Used here to pull together RNA embeddings of the same drug
    (across cell lines and plates) and push apart different drugs.
    """

    def __init__(self, temperature: float = 0.07, base_temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: [B, D]  L2-normalised embeddings.
            labels:   [B]     integer drug IDs.
        Returns:
            Scalar SupCon loss.
        """
        device = features.device
        B = features.shape[0]

        if B < 2:
            return features.sum() * 0.0   # keeps graph alive

        features = F.normalize(features, dim=1)

        # Scaled cosine similarity [B, B]
        sim = torch.matmul(features, features.T) / self.temperature

        # Mask diagonal (self)
        eye = torch.eye(B, dtype=torch.bool, device=device)
        sim = sim.masked_fill(eye, float('-inf'))

        # Positive mask: same label, not self
        labels = labels.view(-1)
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye  # [B, B]

        has_pos = pos_mask.any(dim=1)
        if not has_pos.any():
            return features.sum() * 0.0

        log_probs = F.log_softmax(sim, dim=1)   # [B, B]

        # Mean log-prob over positives per anchor
        # Use torch.where to avoid -inf * 0.0 = NaN on the diagonal
        safe_log_probs = torch.where(pos_mask, log_probs, torch.zeros_like(log_probs))
        pos_log_probs = safe_log_probs.sum(dim=1)

        n_pos = pos_mask.float().sum(dim=1).clamp(min=1)
        mean_log_prob_pos = pos_log_probs / n_pos

        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        return loss[has_pos].mean()


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Functional wrapper around SupervisedContrastiveLoss."""
    return SupervisedContrastiveLoss(temperature=temperature)(features, labels)


# ---------------------------------------------------------------------------
# Loss 2: Soft Pseudo-Pair Cross-Modal Loss
# ---------------------------------------------------------------------------

def compute_soft_label_matrix(
    condition_labels: torch.Tensor,
    drug_labels: torch.Tensor,
    same_condition_weight: float = 1.0,
    same_drug_weight: float = 0.5,
) -> torch.Tensor:
    """
    Build a soft similarity target [B, B] for pseudo-paired RNA/image batches.

    Values:
        1.0  — same full condition (cell_line × drug × dose × time)
        0.5  — same drug, different cell line (or other condition mismatch)
        0.0  — different drug

    Soft labels prevent strict InfoNCE from penalising biologically-identical
    pairs that happen to appear in different rows of the batch.
    """
    same_cond = condition_labels.unsqueeze(0) == condition_labels.unsqueeze(1)
    same_drug = drug_labels.unsqueeze(0) == drug_labels.unsqueeze(1)

    soft = torch.zeros_like(same_cond, dtype=torch.float)
    soft[same_drug & ~same_cond] = same_drug_weight
    soft[same_cond] = same_condition_weight
    return soft


def soft_cross_modal_loss(
    rna_embeds: torch.Tensor,
    image_embeds: torch.Tensor,
    condition_labels: torch.Tensor,
    drug_labels: torch.Tensor,
    temperature: float = 0.1,
    same_condition_weight: float = 1.0,
    same_drug_weight: float = 0.5,
) -> torch.Tensor:
    """
    Soft label-smoothed bidirectional cross-modal InfoNCE.

    KL( softmax(cosine_sim / τ) || soft_target ) computed in both RNA→Image
    and Image→RNA directions, then averaged.

    Args:
        rna_embeds:       [B, D]  L2-normalised RNA embeddings.
        image_embeds:     [B, D]  L2-normalised image embeddings.
        condition_labels: [B]     condition IDs (cell×drug×dose×time integer).
        drug_labels:      [B]     drug IDs.
        temperature:      Logit divisor; warmer than SupCon to accommodate
                          noisy pseudo-pairing. Default 0.1.
    Returns:
        Scalar cross-modal alignment loss.
    """
    device = rna_embeds.device
    B = rna_embeds.shape[0]

    if B < 2:
        return rna_embeds.sum() * 0.0

    rna_embeds   = F.normalize(rna_embeds,   dim=1)
    image_embeds = F.normalize(image_embeds, dim=1)

    sim_ri = torch.matmul(rna_embeds, image_embeds.T) / temperature   # [B, B]
    sim_ir = sim_ri.T

    soft = compute_soft_label_matrix(
        condition_labels, drug_labels, same_condition_weight, same_drug_weight
    )   # [B, B]

    # Row-normalise to get valid target distributions
    soft_r = soft / (soft.sum(dim=1, keepdim=True) + 1e-8)
    soft_i = soft / (soft.sum(dim=0, keepdim=True) + 1e-8)

    loss_ri = F.kl_div(F.log_softmax(sim_ri, dim=1), soft_r,   reduction='batchmean')
    loss_ir = F.kl_div(F.log_softmax(sim_ir, dim=1), soft_i.T, reduction='batchmean')

    return (loss_ri + loss_ir) / 2
