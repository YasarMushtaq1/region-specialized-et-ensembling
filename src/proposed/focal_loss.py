"""B6 ET focal supervision restricted to a transformed WT-neighborhood ROI."""

from __future__ import annotations

import torch
import torch.nn.functional as functional

FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.5
WT_ROI_RADIUS = 5
WT_ROI_KERNEL_SIZE = 2 * WT_ROI_RADIUS + 1
FOCAL_EPSILON = 1e-8


def wt_dilated_roi(
    transformed_wt: torch.Tensor, radius: int = WT_ROI_RADIUS
) -> torch.Tensor:
    """Dilate an already spatially transformed WT mask by ``radius`` voxels."""
    if transformed_wt.ndim != 5 or transformed_wt.shape[1] != 1:
        raise ValueError("WT mask must have shape [B,1,D,H,W]")
    if radius < 0:
        raise ValueError("ROI radius must be non-negative")
    kernel = 2 * radius + 1
    pooled = functional.max_pool3d(
        transformed_wt.float(), kernel_size=kernel, stride=1, padding=radius
    )
    return (pooled > 0).float()


def binary_focal_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    gamma: float = FOCAL_GAMMA,
    alpha: float = FOCAL_ALPHA,
) -> torch.Tensor:
    """Stable symmetric binary focal BCE, returned voxelwise in FP32."""
    if logits.shape != target.shape:
        raise ValueError("Focal logits and target must have identical shapes")
    if gamma != FOCAL_GAMMA or alpha != FOCAL_ALPHA:
        raise ValueError("B6 freezes focal gamma=2 and symmetric alpha=0.5")
    # Disabling autocast here makes both BCE and the potentially large reduction
    # independent of the surrounding CUDA AMP context.
    device_type = logits.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        logits32 = logits.float()
        target32 = target.float()
        bce = functional.binary_cross_entropy_with_logits(
            logits32, target32, reduction="none"
        )
        probability_true_class = torch.exp(-bce)
        return alpha * (1.0 - probability_true_class).pow(gamma) * bce


def et_focal_loss(
    refined_et_logits: torch.Tensor,
    transformed_et: torch.Tensor,
    transformed_wt: torch.Tensor,
    *,
    gamma: float = FOCAL_GAMMA,
    alpha: float = FOCAL_ALPHA,
    radius: int = WT_ROI_RADIUS,
    epsilon: float = FOCAL_EPSILON,
) -> torch.Tensor:
    """Mean focal loss over the WT-dilated ROI, reduced per case in FP32."""
    roi = wt_dilated_roi(transformed_wt, radius=radius)
    focal = binary_focal_with_logits(
        refined_et_logits, transformed_et, gamma=gamma, alpha=alpha
    )
    with torch.autocast(device_type=refined_et_logits.device.type, enabled=False):
        masked = focal.float() * roi.float()
        numerator = masked.flatten(start_dim=1).sum(dim=1)
        denominator = roi.float().flatten(start_dim=1).sum(dim=1)
        return (numerator / (denominator + epsilon)).mean()


def focal_roi_statistics(
    transformed_et: torch.Tensor, transformed_wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-case ROI and ET voxel counts after spatial transformation."""
    roi = wt_dilated_roi(transformed_wt)
    return (
        roi.flatten(start_dim=1).sum(dim=1).float(),
        transformed_et.float().flatten(start_dim=1).sum(dim=1),
    )
