"""Change-aware longitudinal ET consistency supervision."""

from __future__ import annotations

import torch


def change_aware_temporal_loss(
    probabilities_t1: torch.Tensor,
    probabilities_t2: torch.Tensor,
    targets_t1: torch.Tensor,
    targets_t2: torch.Tensor,
    *,
    epsilon: float = 1e-8,
    return_valid_count: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, int]:
    """Penalize ET disagreement only where ET ground truth is stable inside union WT."""
    for tensor in (probabilities_t1, probabilities_t2, targets_t1, targets_t2):
        if tensor.ndim < 3 or tensor.shape[1] != 3:
            raise ValueError("Expected batched ET, TC, WT tensors")
    et_t1 = targets_t1[:, 0:1] > 0.5
    et_t2 = targets_t2[:, 0:1] > 0.5
    tumor_roi = (targets_t1[:, 2:3] > 0.5) | (targets_t2[:, 2:3] > 0.5)
    stable = (et_t1 == et_t2) & tumor_roi
    # Accumulate over the full 3-D crop in FP32. Under AMP, an FP16 count can
    # overflow once the stable region exceeds 65,504 voxels.
    stable_weight = stable.to(dtype=torch.float32)
    numerator = (
        (probabilities_t1[:, 0:1] - probabilities_t2[:, 0:1]).abs().float()
        * stable_weight
    ).sum()
    valid_count_tensor = stable_weight.sum()
    loss = numerator / valid_count_tensor.clamp_min(epsilon)
    if return_valid_count:
        return loss, int(valid_count_tensor.detach().item())
    return loss
