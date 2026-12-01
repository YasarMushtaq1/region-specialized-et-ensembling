"""Soft ET subset TC subset WT hierarchy regularization."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def et_tc_hierarchy_loss(
    probabilities: torch.Tensor, epsilon: float = 1e-8
) -> torch.Tensor:
    """Mean per-case fraction of ET probability mass that violates ET subset TC."""
    if probabilities.ndim < 3 or probabilities.shape[1] != 3:
        raise ValueError("Expected batched ET, TC, WT probabilities")
    et = probabilities[:, 0:1].float()
    tc = probabilities[:, 1:2].float()
    violation = F.relu(et - tc)
    spatial_dimensions = tuple(range(1, violation.ndim))
    violating_mass = violation.sum(dim=spatial_dimensions)
    et_mass = et.sum(dim=spatial_dimensions)
    return (violating_mass / (et_mass + epsilon)).mean()


def et_tc_whole_volume_mean_loss(probabilities: torch.Tensor) -> torch.Tensor:
    """Deprecated run_001 formulation retained only for protocol auditability."""
    if probabilities.ndim < 3 or probabilities.shape[1] != 3:
        raise ValueError("Expected batched ET, TC, WT probabilities")
    et = probabilities[:, 0:1].float()
    tc = probabilities[:, 1:2].float()
    return F.relu(et - tc).mean()


def et_tc_violation_statistics(probabilities: torch.Tensor) -> dict[str, float | int]:
    """Return FP32 ET>TC diagnostic statistics without changing the loss."""
    if probabilities.ndim < 3 or probabilities.shape[1] != 3:
        raise ValueError("Expected batched ET, TC, WT probabilities")
    difference = probabilities[:, 0:1].float() - probabilities[:, 1:2].float()
    positive = F.relu(difference)
    mask = positive > 0
    count = int(mask.sum().detach().item())
    total = mask.numel()
    positive_sum = positive.sum()
    return {
        "violating_voxels": count,
        "total_voxels": total,
        "violating_fraction": count / total,
        "mean_positive_violation": (
            float((positive_sum / count).detach()) if count else 0.0
        ),
        "max_violation": float(positive.max().detach()),
        "normalized_violating_et_probability_mass": float(
            et_tc_hierarchy_loss(probabilities).detach()
        ),
    }


def hierarchy_consistency_loss(probabilities: torch.Tensor) -> torch.Tensor:
    """Average probability violation max(ET-TC,0) + max(TC-WT,0)."""
    if probabilities.ndim < 3 or probabilities.shape[1] != 3:
        raise ValueError("Expected batched ET, TC, WT probabilities")
    # Keep the reduction numerically stable when the surrounding forward pass
    # is autocast to FP16.
    et = probabilities[:, 0:1].float()
    tc = probabilities[:, 1:2].float()
    wt = probabilities[:, 2:3].float()
    return (F.relu(et - tc) + F.relu(tc - wt)).mean()
