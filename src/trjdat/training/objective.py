from __future__ import annotations
import torch.nn.functional as F


def classification_loss(logits, labels):
    return F.binary_cross_entropy_with_logits(logits, labels.float())


def combined_loss(clean_loss, adversarial_loss, lam: float = 1.0):
    """Eq. 9."""
    return clean_loss + lam * adversarial_loss
